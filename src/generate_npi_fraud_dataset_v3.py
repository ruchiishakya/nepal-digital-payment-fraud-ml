"""
Synthetic mobile-payment fraud dataset generator (Nepal, NCHL-NPI / wallet style) -- v3

WHAT CHANGED FROM v2 (and why)
------------------------------
1. device_id is now an OPAQUE HASH. v2 named attacker devices "..._atk" and
   legit second phones "..._b" / "..._alt1", so a string match solved the task.
2. fraud_type (and other generator internals) moved OUT of the training CSV into
   a separate labels_debug CSV, so they cannot be used as features by accident.
3. No label-bearing categories. v2 tagged big legit transfers
   "rent_tuition_remittance", a category that could never be fraud. Now they are
   plain "p2p_transfer"; the tag lives only in the debug file. Fraud cash-out
   also hits ordinary merchants at small amounts (card-testing style).
4. More fraud SESSIONS. Sessions, not rows, are the real sample size. Default is
   50,000 rows at 1.0% fraud (~500 fraud rows, ~150 sessions).
5. Past-only graph features (is_new_receiver, receiver_distinct_senders_7d) and
   time-limited "mule campaigns" so mule fan-in exists and is learnable without
   peeking at labels or raw IDs.
6. Heavier-tailed user activity (most people transact rarely, a few a lot), and
   people mostly pay the same small set of contacts (Zipf-weighted).
7. BUG FIX: v2 computed sender_txn_count_1hr with an unstable sort that could
   misassign values between rows sharing a timestamp. Now computed per sender
   with searchsorted.

ALL PARAMETERS ARE ASSUMPTIONS. Nothing here is calibrated to real Nepali payment
data. "Realistic" means plausible by the author's priors, not validated.

Usage:
  python generate_npi_fraud_dataset_v3.py                 # 50k rows, seed 42
  python generate_npi_fraud_dataset_v3.py --rows 10000
  python generate_npi_fraud_dataset_v3.py --multi-seed 5  # variance across draws
"""

import argparse
import hashlib
import os
import warnings
from collections import defaultdict, deque

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------

SEED = 42
TARGET_TXNS = 50_000
# 1.0% is a deliberate compromise. Production mobile-payment fraud is far lower
# (think 0.01-0.1%), but at that rate a dataset this size has almost no fraud to
# learn from. At 50k rows, 1.0% gives ~500 fraud rows in ~150 sessions. If you
# ever deploy a model trained on this, recalibrate probabilities to the true
# base rate.
FRAUD_RATE = 0.010
START_DATE = pd.Timestamp("2026-06-01")
N_DAYS = 120

rng = np.random.default_rng(SEED)
DEVICE_SALT = SEED


def set_seed(seed):
    """Reset all randomness (and the device-hash salt) for a fresh draw."""
    global rng, DEVICE_SALT
    rng = np.random.default_rng(seed)
    DEVICE_SALT = seed


def device_hash(user_id, slot):
    """
    Opaque device identifier. The string reveals NOTHING about whether the
    device is the user's main phone, a second phone, or an attacker's phone --
    all look like 'dev_' + 10 hex characters. The model must infer "new device"
    from history (is_new_device), not from the name.
    """
    h = hashlib.sha1(f"{DEVICE_SALT}|{user_id}|{slot}".encode()).hexdigest()[:10]
    return f"dev_{h}"


# Cities weighted by ASSUMED digital-payment volume share (not sourced).
CITIES = {
    "Kathmandu": 0.30, "Lalitpur": 0.10, "Bhaktapur": 0.06, "Pokhara": 0.13,
    "Biratnagar": 0.09, "Birgunj": 0.07, "Butwal": 0.07, "Bharatpur": 0.06,
    "Dharan": 0.05, "Nepalgunj": 0.04, "Itahari": 0.03,
}
CITY_NAMES = list(CITIES)
CITY_PROBS = np.array(list(CITIES.values()))
CITY_PROBS = CITY_PROBS / CITY_PROBS.sum()

# Merchant categories with distinct PRICE POINTS (median NPR, log-spread).
# risk = attractiveness for laundering / cash-out.
MERCHANT_CATEGORIES = {
    "tea_snacks":   dict(median=90,   sigma=0.55, share=0.20, risk=0.2),
    "grocery":      dict(median=850,  sigma=0.70, share=0.18, risk=0.3),
    "restaurant":   dict(median=1100, sigma=0.65, share=0.12, risk=0.3),
    "pharmacy":     dict(median=520,  sigma=0.80, share=0.10, risk=0.2),
    "fuel":         dict(median=2000, sigma=0.45, share=0.09, risk=0.4),
    "mobile_topup": dict(median=200,  sigma=0.60, share=0.10, risk=2.5),
    "utility_bill": dict(median=1400, sigma=0.55, share=0.07, risk=0.3),
    "electronics":  dict(median=7500, sigma=0.85, share=0.05, risk=2.0),
    "gift_card":    dict(median=3000, sigma=0.70, share=0.03, risk=4.0),
    "clothing":     dict(median=2200, sigma=0.75, share=0.06, risk=0.6),
}


# ----------------------------------------------------------------------------
# SMALL HELPERS
# ----------------------------------------------------------------------------

def snap_to_round(amount):
    """
    People send Rs 500 or Rs 1000, not Rs 3607.26. ~45% of amounts get snapped
    to a 'nice' value; the ladder gets coarser as amounts grow.
    (45% is an assumption, not a measured figure.)
    """
    if rng.random() > 0.45:
        return round(float(amount), 2)
    if amount < 100:
        ladder = [10, 20, 25, 30, 40, 50, 60, 75, 80, 100]
    elif amount < 1_000:
        ladder = [100, 150, 200, 250, 300, 400, 500, 600, 700, 750, 800, 1000]
    elif amount < 10_000:
        ladder = list(range(1_000, 10_001, 500))
    else:
        ladder = list(range(10_000, 200_001, 5_000))
    ladder = np.array(ladder, dtype=float)
    return float(ladder[np.abs(ladder - amount).argmin()])


AMOUNT_CAP = 200_000   # ASSUMED per-transaction limit; check the real rail's caps


def finalize_amount(a):
    """Clip to [Rs 10, cap] then apply round-number snapping."""
    return round(snap_to_round(min(max(float(a), 10.0), AMOUNT_CAP)), 2)


def lognormal_amount(median, sigma):
    """Payment sizes are lognormal: many small, a few huge."""
    return float(np.exp(np.log(median) + rng.normal(0, sigma)))


def sample_hour(night_owl=False, fraud_shift=False):
    """
    Hour of day. Legit activity has morning/evening peaks and a small overnight
    floor. Fraud is shifted LATER but both curves overlap at every hour.
    """
    base = np.array([
        0.012, 0.008, 0.006, 0.005, 0.006, 0.012,
        0.025, 0.045, 0.060, 0.065, 0.060, 0.058,
        0.062, 0.058, 0.052, 0.050, 0.055, 0.068,
        0.078, 0.075, 0.062, 0.045, 0.028, 0.018,
    ])
    if night_owl:
        base = base + np.array([0.04] * 6 + [0.0] * 16 + [0.02] * 2)
    if fraud_shift:
        base = base * np.array([3.5] * 6 + [1.0] * 15 + [1.4, 2.2, 3.0])
    return int(rng.choice(24, p=base / base.sum()))


def sample_day_offset():
    """
    Calendar effects (all ASSUMED): payday bumps around the 1st and 15th,
    a Saturday dip (Nepal's weekend day), and a mild pre-festival ramp in late
    September as a placeholder (Dashain itself falls in October).
    """
    while True:
        day = int(rng.integers(0, N_DAYS))
        date = START_DATE + pd.Timedelta(days=day)
        weight = 1.0
        if date.day in (1, 2, 3, 15, 16):
            weight *= 1.9
        if date.weekday() == 5:
            weight *= 0.65
        if date.month == 9 and date.day >= 10:
            weight *= 1.0 + 0.04 * (date.day - 10)
        if rng.random() < weight / 2.5:
            return day


# ----------------------------------------------------------------------------
# STEP 1: users, merchants, contact lists
# ----------------------------------------------------------------------------

def build_users(n_users):
    """
    Behavioural fingerprint per user. Activity is heavy-tailed (lognormal,
    sigma 1.3): most people transact a few times, a few transact constantly.
    Spending is variable WITHIN a user (amount_sigma 0.75-1.6).
    """
    users = []
    for i in range(n_users):
        users.append(dict(
            user_id=f"user_{i:05d}",
            home_city=rng.choice(CITY_NAMES, p=CITY_PROBS),
            activity=float(np.exp(np.log(12) + rng.normal(0, 1.3))),
            amount_median=float(np.exp(np.log(600) + rng.normal(0, 0.75))),
            amount_sigma=float(rng.uniform(0.75, 1.6)),
            night_owl=bool(rng.random() < 0.10),
            # shopkeepers / topup agents: legitimately bursty
            burst_prone=bool(rng.random() < 0.05),
            # ~12% of users joined recently, so a young account is NOT a fraud tell
            account_age_days=(int(rng.gamma(1.3, 45)) + 2 if rng.random() < 0.12
                              else int(rng.gamma(2.0, 400)) + 5),
            travel_prop=float(rng.beta(1.2, 18)),
            phone_upgrade_day=(int(rng.integers(10, N_DAYS - 5))
                               if rng.random() < 0.12 else None),
            p2m_share=float(rng.beta(4, 3)),
        ))
    return pd.DataFrame(users).set_index("user_id")


def build_merchants(n_merchants):
    """Each merchant belongs to one category, hence one price point."""
    cats = list(MERCHANT_CATEGORIES)
    shares = np.array([MERCHANT_CATEGORIES[c]["share"] for c in cats])
    shares = shares / shares.sum()
    out = []
    for i in range(n_merchants):
        cat = rng.choice(cats, p=shares)
        spec = MERCHANT_CATEGORIES[cat]
        out.append(dict(
            merchant_id=f"merchant_{i:04d}",
            category=cat,
            city=rng.choice(CITY_NAMES, p=CITY_PROBS),
            median=spec["median"] * float(np.exp(rng.normal(0, 0.25))),
            sigma=spec["sigma"],
            risk=spec["risk"],
        ))
    return pd.DataFrame(out).set_index("merchant_id")


def build_contacts(users):
    """
    Real people pay the same handful of contacts again and again (family,
    landlord, friends), with a few favourites. Each user gets 2-40 contacts with
    Zipf-like weights. This makes 'is_new_receiver' a meaningful feature: for
    legit users it is usually 0 after the first payment to a contact.
    """
    ids = users.index.to_numpy()
    contacts = {}
    for uid in ids:
        k = int(np.clip(rng.lognormal(np.log(6), 0.6), 2, 40))
        c = rng.choice(ids, size=k, replace=False)
        c = c[c != uid]
        w = 1.0 / np.arange(1, len(c) + 1)
        contacts[uid] = (c, w / w.sum())
    return contacts


# ----------------------------------------------------------------------------
# STEP 2: legitimate transactions
# ----------------------------------------------------------------------------

def generate_legit(users, merchants, contacts, n_target):
    """
    Ordinary transactions, including the innocent-but-suspicious-looking cases
    that stop any single feature being a perfect fraud rule: legit bursts,
    legit travel, phone upgrades / reinstalls, legit big payments, night owls.
    """
    weights = users["activity"].to_numpy()
    weights = weights / weights.sum()
    counts = rng.multinomial(n_target, weights)

    rows = []
    merchant_ids = merchants.index.to_numpy()
    merchant_city = merchants["city"].to_dict()
    user_ids = users.index.to_numpy()

    for user_id, n in zip(users.index, counts):
        if n == 0:
            continue
        u = users.loc[user_id]
        c_ids, c_w = contacts[user_id]

        i = 0
        while i < n:
            # Bursts: shopkeeper-types sometimes fire 6-15 payments in an hour;
            # everyone occasionally does 3-7 (split bill, retry after failure).
            # Without legit bursts, high velocity would be a perfect fraud rule.
            if u["burst_prone"] and rng.random() < 0.30 and n - i >= 5:
                burst_size = min(int(rng.integers(6, 16)), n - i)
            elif rng.random() < 0.10 and n - i >= 3:
                burst_size = min(int(rng.integers(3, 8)), n - i)
            else:
                burst_size = 1

            day = sample_day_offset()
            hour = sample_hour(night_owl=bool(u["night_owl"]))
            minute = int(rng.integers(0, 60))
            base_ts = (START_DATE + pd.Timedelta(days=int(day))
                       + pd.Timedelta(hours=hour, minutes=minute))

            travelling = rng.random() < u["travel_prop"]
            city = (rng.choice(CITY_NAMES, p=CITY_PROBS) if travelling
                    else u["home_city"])

            upgrade = u["phone_upgrade_day"]
            if upgrade is not None and day >= upgrade:
                device = device_hash(user_id, "b")      # upgraded phone
            else:
                device = device_hash(user_id, "a")      # original phone
            # Reinstall / factory reset / borrowed phone: a legit reason to show
            # up on an unfamiliar device.
            if rng.random() < 0.012:
                device = device_hash(user_id, f"alt{int(rng.integers(1, 4))}")

            # Burst spacing: half are TIGHT (retry after a failed payment, paying
            # several bills back-to-back: gaps of ~2 min), half are LOOSE
            # (spread across the hour). Tight legit bursts mean "many txns in
            # quick succession" is not, by itself, a fraud giveaway.
            if burst_size > 1 and rng.random() < 0.5:
                offsets = np.cumsum(rng.exponential(2.0, burst_size)).astype(int)
            else:
                offsets = np.sort(rng.integers(0, 55, burst_size))

            for k in range(burst_size):
                ts = base_ts + pd.Timedelta(minutes=int(offsets[k]))
                legit_large = 0

                if rng.random() < u["p2m_share"]:
                    mid = rng.choice(merchant_ids)
                    m = merchants.loc[mid]
                    amount = lognormal_amount(m["median"], m["sigma"])
                    txn_type, receiver, category = "P2M", mid, m["category"]
                    city_k = merchant_city[mid] if rng.random() < 0.12 else city
                else:
                    amount = lognormal_amount(u["amount_median"],
                                              u["amount_sigma"])
                    if rng.random() < 0.88:
                        receiver = rng.choice(c_ids, p=c_w)   # usual contact
                    else:
                        receiver = rng.choice(user_ids)       # someone new
                        while receiver == user_id:
                            receiver = rng.choice(user_ids)
                    txn_type, category, city_k = "P2P", "p2p_transfer", city

                    # Legit big transfers (rent, tuition, remittance). They keep
                    # the plain 'p2p_transfer' label -- v2 tagged these
                    # separately, which leaked. The tag is debug-only now.
                    if rng.random() < 0.04:
                        amount = min(lognormal_amount(22_000, 0.60), 150_000)
                        legit_large = 1

                amount = finalize_amount(amount)
                rows.append(dict(
                    sender_id=user_id, receiver_id=receiver,
                    amount=amount, timestamp=ts,
                    transaction_type=txn_type, device_id=device,
                    location=city_k, merchant_category=category,
                    is_fraud=0, fraud_type="none", fraud_session=0,
                    mule_ring="", legit_large=legit_large,
                ))
            i += burst_size
    return rows


# ----------------------------------------------------------------------------
# STEP 3: fraud
# ----------------------------------------------------------------------------

def generate_fraud(users, merchants, n_fraud_target):
    """
    Three archetypes:
      ATO (account takeover)  - attacker on a NEW device, bursts of 4-12
                                transfers, often from another city.
      social engineering      - victim authorises on their OWN device, city and
                                hour; often a collect request. Nearly invisible
                                in metadata BY DESIGN.
      mule cash-out           - a mule account spends stolen funds at merchants,
                                mostly laundering-friendly categories, but ~20%
                                at ordinary merchants with small test amounts.

    BURNED MULES: each mule account gets ONE campaign window (7-21 days), takes
    money from a handful of victims, then is retired and never used again.
    Several mules overlap in time. This matters for two reasons:
      * fan-in is real (many distinct senders -> one receiver, briefly), and
      * a mule's identity does NOT carry across time, so a model cannot just
        memorise a fixed blacklist -- the leak that made the first v3 draw
        far too easy (12 permanent mules -> 0.70 PR-AUC).
    """
    user_ids = users.index.to_numpy()
    mule_set, windows = set(), {}

    def new_mule(day, exclude):
        while True:
            m = str(rng.choice(user_ids))
            if m not in mule_set and m != exclude:
                break
        mule_set.add(m)
        start = max(0, day - int(rng.integers(0, 4)))
        windows[m] = (start, start + int(rng.integers(7, 22)))
        # ~45% of mules are freshly opened accounts; the rest are long-standing
        # (compromised) accounts, so a young receiver is a hint, not a rule.
        if rng.random() < 0.45:
            users.loc[m, "account_age_days"] = int(rng.gamma(1.4, 30)) + 2
        return m

    def pick_mule(day, exclude):
        active = [m for m, (a, b) in windows.items() if a <= day <= b
                  and m != exclude]
        if not active or rng.random() < 0.30:
            return new_mule(day, exclude)
        return active[int(rng.integers(len(active)))]

    risky = merchants[merchants["risk"] >= 2.0].index.to_numpy()
    all_merchants = merchants.index.to_numpy()

    rows, session = [], 0
    while len(rows) < n_fraud_target:
        session += 1
        # Per-SESSION probabilities, tuned so fraud ROWS split roughly
        # 45% ATO / 35% social / 20% cash-out (sessions differ in length).
        kind = rng.choice(["ato", "social", "cashout"], p=[0.17, 0.68, 0.15])

        victim = str(rng.choice(user_ids))
        while victim in mule_set:
            victim = str(rng.choice(user_ids))
        u = users.loc[victim]
        day = int(rng.integers(0, N_DAYS))
        s_mule = pick_mule(day, exclude=victim)

        if kind == "ato":
            device = (device_hash(victim, "atk") if rng.random() < 0.92
                      else device_hash(victim, "a"))
            city = (rng.choice(CITY_NAMES, p=CITY_PROBS) if rng.random() < 0.70
                    else u["home_city"])
            hour = sample_hour(fraud_shift=True)
            base = (START_DATE + pd.Timedelta(days=day)
                    + pd.Timedelta(hours=hour, minutes=int(rng.integers(0, 60))))
            offset = 0
            for _ in range(int(rng.integers(4, 13))):
                offset += int(rng.integers(1, 5))       # minutes between txns
                amount = u["amount_median"] * float(np.exp(rng.normal(1.5, 1.1)))
                rows.append(dict(
                    sender_id=victim,
                    receiver_id=(s_mule if rng.random() < 0.75
                                 else str(rng.choice(user_ids))),
                    amount=finalize_amount(amount),
                    timestamp=base + pd.Timedelta(minutes=offset),
                    transaction_type="P2P", device_id=device, location=city,
                    merchant_category="p2p_transfer", is_fraud=1,
                    fraud_type="account_takeover", fraud_session=session,
                    mule_ring=s_mule, legit_large=0))

        elif kind == "social":
            device = device_hash(victim, "a")           # victim's own phone
            city = u["home_city"]                       # victim's own city
            for _ in range(int(rng.integers(1, 4))):
                hour = sample_hour(night_owl=bool(u["night_owl"]))
                ts = (START_DATE + pd.Timedelta(days=day)
                      + pd.Timedelta(hours=hour,
                                     minutes=int(rng.integers(0, 60))))
                amount = u["amount_median"] * float(np.exp(rng.normal(0.5, 1.0)))
                rows.append(dict(
                    sender_id=victim,
                    receiver_id=(s_mule if rng.random() < 0.85
                                 else str(rng.choice(user_ids))),
                    amount=finalize_amount(amount),
                    timestamp=ts, transaction_type="P2P", device_id=device,
                    location=city, merchant_category="p2p_transfer",
                    is_fraud=1, fraud_type="social_engineering",
                    fraud_session=session, mule_ring=s_mule, legit_large=0))

        else:  # cashout: sender is the mule itself
            device = device_hash(s_mule, "a")
            city = rng.choice(CITY_NAMES, p=CITY_PROBS)
            hour = sample_hour(fraud_shift=True)
            base = (START_DATE + pd.Timedelta(days=day)
                    + pd.Timedelta(hours=hour, minutes=int(rng.integers(0, 60))))
            for _ in range(int(rng.integers(2, 7))):
                ts = base + pd.Timedelta(minutes=int(rng.integers(0, 90)))
                if rng.random() < 0.20:
                    # card-testing style: small amounts at ordinary merchants
                    mid = rng.choice(all_merchants)
                    m = merchants.loc[mid]
                    amount = lognormal_amount(min(m["median"], 400) * 0.6, 0.6)
                else:
                    mid = rng.choice(risky)
                    m = merchants.loc[mid]
                    amount = lognormal_amount(m["median"] * 2.2, m["sigma"])
                rows.append(dict(
                    sender_id=s_mule, receiver_id=mid,
                    amount=finalize_amount(amount),
                    timestamp=ts, transaction_type="P2M", device_id=device,
                    location=city, merchant_category=m["category"],
                    is_fraud=1, fraud_type="mule_cashout",
                    fraud_session=session, mule_ring=s_mule, legit_large=0))

    return rows[:n_fraud_target], sorted(mule_set)


# ----------------------------------------------------------------------------
# STEP 4: derive behavioural features FROM THE LOG (never from the label)
# ----------------------------------------------------------------------------

def derive_features(df, users):
    """
    Every feature here is computed by walking the log in time order and using
    only PAST information. Nothing in this function reads is_fraud (except the
    two clearly-labelled simulated side effects at the bottom: failed status and
    collect-request flag, which are fraud *symptoms* by design).
    """
    # Real logs carry seconds; add them so timestamps are not all on :00.
    df["timestamp"] = df["timestamp"] + pd.to_timedelta(
        rng.integers(0, 60, size=len(df)), unit="s")
    # stable sort so ties keep a deterministic order
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    ts_sec = df["timestamp"].values.astype("datetime64[s]").astype(np.int64)

    # --- is_new_device / is_new_location: "have I seen this before?" ---------
    seen_dev = {uid: {device_hash(uid, "a")} for uid in users.index}
    seen_city = {uid: {users.loc[uid, "home_city"]} for uid in users.index}
    new_dev, new_loc = [], []
    for s, d, c in zip(df["sender_id"], df["device_id"], df["location"]):
        dh = seen_dev.setdefault(s, set())
        ch = seen_city.setdefault(s, set())
        new_dev.append(0 if d in dh else 1)
        new_loc.append(0 if c in ch else 1)
        dh.add(d)
        ch.add(c)
    df["is_new_device"] = new_dev
    df["is_new_location"] = new_loc

    # --- velocity: txns by this sender in the trailing 60 min (incl. this) ---
    vel = np.ones(len(df), dtype=int)
    for _, idx in df.groupby("sender_id").indices.items():
        t = ts_sec[idx]                                 # non-decreasing
        left = np.searchsorted(t, t - 3600, side="right")
        vel[idx] = np.arange(len(t)) - left + 1
    df["sender_txn_count_1hr"] = vel

    df["minutes_since_last_txn"] = (
        df.groupby("sender_id")["timestamp"].diff().dt.total_seconds() / 60
    ).round(1)

    # --- receiver-side features, PAST ONLY -----------------------------------
    WEEK = 7 * 24 * 3600
    pair_seen = set()
    win = defaultdict(deque)                            # receiver -> (t, sender)
    cnt = defaultdict(lambda: defaultdict(int))         # receiver -> sender -> n
    new_recv, fan7 = [], []
    for s, r, t in zip(df["sender_id"], df["receiver_id"], ts_sec):
        dq, c = win[r], cnt[r]
        while dq and dq[0][0] < t - WEEK:
            _, old = dq.popleft()
            c[old] -= 1
            if c[old] == 0:
                del c[old]
        fan7.append(len(c))                             # before adding this txn
        new_recv.append(0 if (s, r) in pair_seen else 1)
        pair_seen.add((s, r))
        dq.append((t, s))
        c[s] += 1
    df["is_new_receiver"] = new_recv
    df["receiver_distinct_senders_7d"] = fan7

    df["hour_of_day"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek

    # how unusual is this amount for THIS user? expanding median = past only
    running_med = (df.groupby("sender_id")["amount"]
                     .transform(lambda s: s.expanding().median().shift(1)))
    df["amount_vs_user_median"] = (df["amount"] /
                                   running_med.fillna(df["amount"])).round(3)

    age0 = users["account_age_days"].to_dict()
    days_in = (df["timestamp"] - START_DATE).dt.days
    df["sender_account_age_days"] = (
        df["sender_id"].map(age0).fillna(400).astype(int) + days_in)
    recv_age = {}
    for r in df["receiver_id"].unique():
        recv_age[r] = age0[r] if r in age0 else int(rng.gamma(2.0, 350)) + 5
    df["receiver_account_age_days"] = (
        df["receiver_id"].map(recv_age) + days_in).astype(int)

    # --- simulated fraud SYMPTOMS (the only place labels are read) -----------
    # Failed attempts are somewhat more common in fraud (wrong PIN, limit hit)
    # but legit failures vastly outnumber them in absolute terms.
    p_fail = np.where(df["is_fraud"] == 1, 0.22, 0.06)
    df["txn_status"] = np.where(rng.random(len(df)) < p_fail, "failed", "success")
    # Collect/pull requests exist for P2P only. Most are legit (landlords, split
    # bills); scams lean on them heavily.
    p_col = np.where(df["fraud_type"] == "social_engineering", 0.72, 0.05)
    p_col = np.where(df["transaction_type"] == "P2P", p_col, 0.0)
    df["is_collect_request"] = (rng.random(len(df)) < p_col).astype(int)

    df.insert(0, "transaction_id",
              [f"TXN{i:06d}" for i in range(1, len(df) + 1)])
    return df


PUBLIC_COLS = [
    "transaction_id", "sender_id", "receiver_id", "amount", "timestamp",
    "transaction_type", "merchant_category", "device_id", "location",
    "hour_of_day", "day_of_week", "is_new_device", "is_new_location",
    "sender_txn_count_1hr", "minutes_since_last_txn", "amount_vs_user_median",
    "sender_account_age_days", "receiver_account_age_days",
    "is_new_receiver", "receiver_distinct_senders_7d",
    "txn_status", "is_collect_request", "is_fraud",
]
DEBUG_COLS = ["transaction_id", "fraud_type", "fraud_session", "mule_ring",
              "legit_large"]


def build_dataset(seed, rows, fraud_rate):
    """Generate one full dataset (public columns + debug columns in one frame)."""
    set_seed(seed)
    n_users = max(300, rows // 17)
    n_merch = max(60, rows // 125)
    users = build_users(n_users)
    merchants = build_merchants(n_merch)
    contacts = build_contacts(users)
    n_fraud = int(rows * fraud_rate)
    legit = generate_legit(users, merchants, contacts, rows - n_fraud)
    fraud, _ = generate_fraud(users, merchants, n_fraud)
    return derive_features(pd.DataFrame(legit + fraud), users)


# ----------------------------------------------------------------------------
# STEP 5: audit
# ----------------------------------------------------------------------------

def model_matrix(df):
    """Features a sensible analyst would use. NO raw ids, NO device string."""
    X = df[["amount", "hour_of_day", "day_of_week", "is_new_device",
            "is_new_location", "sender_txn_count_1hr", "amount_vs_user_median",
            "sender_account_age_days", "receiver_account_age_days",
            "is_new_receiver", "receiver_distinct_senders_7d",
            "is_collect_request"]].copy()
    X["minutes_since_last_txn"] = df["minutes_since_last_txn"].fillna(99999)
    X["is_p2p"] = (df["transaction_type"] == "P2P").astype(int)
    X["failed"] = (df["txn_status"] == "failed").astype(int)
    X = pd.concat([X, pd.get_dummies(df["merchant_category"], prefix="cat")
                   .astype(int)], axis=1)
    return X


def eval_groups(df):
    """
    Group labels for cross-validation. Legit rows are grouped by sender. Fraud
    rows are grouped by MULE RING (all victims and cash-outs tied to one mule
    campaign stay in the same fold), so a model cannot learn a ring's account
    ages / fan-in pattern from one victim and be tested on another victim of
    the same mule. Uses the debug column mule_ring: evaluation only.
    """
    return np.where(df["is_fraud"] == 1, "ring_" + df["mule_ring"].astype(str),
                    df["sender_id"].astype(str))


def evaluate(df, n_repeats=3):
    """
    Returns (grouped-CV PR-AUCs, temporal-split stats). Both are the honest
    protocols: folds are split BY SENDER (so a compromised account's rows never
    straddle train/test) and the temporal split trains on the first 70% of time
    and tests on the last 30%.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

    X, y = model_matrix(df), df["is_fraud"]
    groups = eval_groups(df)
    grouped = []
    for s in range(n_repeats):
        rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                    class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=s)
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=s)
        grouped.append(cross_val_score(rf, X, y, groups=groups, cv=cv,
                                       scoring="average_precision").mean())

    cut = df["timestamp"].quantile(0.7)
    tr, te = (df["timestamp"] <= cut).to_numpy(), (df["timestamp"] > cut).to_numpy()
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                class_weight="balanced_subsample", n_jobs=-1,
                                random_state=0).fit(X[tr], y[tr])
    p = rf.predict_proba(X[te])[:, 1]
    yt = y[te].to_numpy()
    k = max(1, int(0.01 * len(yt)))                     # reviewer budget: top 1%
    top = np.argsort(-p)[:k]
    tr_rings = set(df.loc[tr & (y == 1).to_numpy(), "mule_ring"])
    te_f = df.loc[te & (y == 1).to_numpy(), "mule_ring"]
    temporal = dict(
        ring_reuse=float(te_f.isin(tr_rings).mean()) if len(te_f) else 0.0,
        ap=average_precision_score(yt, p), base=yt.mean(),
        fraud_rows=int(yt.sum()),
        sessions=int(df.loc[te & (y == 1).to_numpy(), "fraud_session"].nunique()),
        prec_top1=yt[top].mean(), rec_top1=yt[top].sum() / max(1, yt.sum()),
    )
    return grouped, temporal


def audit(df):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.tree import DecisionTreeClassifier

    n, nf = len(df), int(df["is_fraud"].sum())
    y = df["is_fraud"]
    sessions = df.loc[y == 1, "fraud_session"].nunique()
    print("=" * 74)
    print("LEAKAGE + REALISM AUDIT (v3)")
    print("=" * 74)
    print(f"\nRows {n:,} | fraud rows {nf} ({nf / n:.2%}) | fraud SESSIONS {sessions}")
    print(df[y == 1]["fraud_type"].value_counts().to_string())
    if sessions < 100:
        print("  WARNING: < 100 fraud sessions -- metrics will be very noisy.")

    # ---- 1. string / format leakage (the check v2's audit was missing) ------
    print("\n--- 1. String-format leakage ---")
    fmt_ok = df["device_id"].str.fullmatch(r"dev_[0-9a-f]{10}").all()
    print(f"  every device_id matches opaque pattern dev_<10 hex>: {fmt_ok}")
    print("  string-only model on the raw text, sender-grouped CV")
    print(f"  (PR-AUC should sit near the base rate {nf / n:.3f}):")
    for col in ["device_id", "sender_id"]:
        pipe = make_pipeline(
            TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3),
            LogisticRegression(max_iter=300, class_weight="balanced"))
        ap = cross_val_score(pipe, df[col], y, groups=df["sender_id"],
                             cv=StratifiedGroupKFold(5, shuffle=True,
                                                     random_state=0),
                             scoring="average_precision").mean()
        print(f"    {col:<10} PR-AUC {ap:.3f}   ({ap / (nf / n):.1f}x base)")

    # ---- 2. single-feature rules --------------------------------------------
    print("\n--- 2. Single-feature rules (want precision well below ~0.25) ---")
    rules = {
        "is_new_device == 1":            df.is_new_device == 1,
        "is_new_location == 1":          df.is_new_location == 1,
        "is_new_receiver == 1":          df.is_new_receiver == 1,
        "receiver_distinct_senders_7d>=3": df.receiver_distinct_senders_7d >= 3,
        "sender_txn_count_1hr >= 4":     df.sender_txn_count_1hr >= 4,
        "sender_txn_count_1hr >= 8":     df.sender_txn_count_1hr >= 8,
        "hour in 0-4":                   df.hour_of_day.between(0, 4),
        "is_collect_request == 1":       df.is_collect_request == 1,
        "txn_status == failed":          df.txn_status == "failed",
        "transaction_type == P2P":       df.transaction_type == "P2P",
        "amount_vs_user_median > 5":     df.amount_vs_user_median > 5,
        "receiver_account_age < 60d":    df.receiver_account_age_days < 60,
    }
    worst = 0.0
    for name, mask in rules.items():
        hits = int(mask.sum())
        tp = int((mask & (y == 1)).sum())
        prec = tp / hits if hits else 0.0
        worst = max(worst, prec)
        print(f"  {name:<34} fires {hits:6d}  prec {prec:.3f}  recall {tp / nf:.3f}")
    print(f"  -> worst single-rule precision: {worst:.3f}")

    best = (0, 0, 0)
    for q in np.arange(0.90, 0.9995, 0.002):
        t = df.amount.quantile(q)
        m = df.amount > t
        if m.sum() < 50:
            continue
        tp = int((m & (y == 1)).sum())
        if tp / m.sum() > best[0]:
            best = (tp / m.sum(), t, tp / nf)
    print(f"  best amount-threshold precision {best[0]:.3f} at > {best[1]:,.0f} "
          f"(recall {best[2]:.3f})")

    # ---- 3. categories -------------------------------------------------------
    print("\n--- 3. merchant_category vs fraud ---")
    tab = df.groupby("merchant_category").is_fraud.agg(["count", "sum"])
    tab["rate"] = (tab["sum"] / tab["count"]).round(4)
    print(tab.sort_values("count", ascending=False).to_string())
    print("  (categories with zero fraud are natural for most merchants; what "
          "matters is no\n   category exists ONLY for legit rows -- "
          "rent/tuition is now plain p2p_transfer)")

    # ---- 4. correlations -----------------------------------------------------
    print("\n--- 4. Correlation with is_fraud (|r| > 0.6 would be suspicious) ---")
    num = ["amount", "hour_of_day", "is_new_device", "is_new_location",
           "is_new_receiver", "receiver_distinct_senders_7d",
           "sender_txn_count_1hr", "amount_vs_user_median",
           "receiver_account_age_days", "is_collect_request"]
    print(df[num + ["is_fraud"]].corr()["is_fraud"].drop("is_fraud")
          .sort_values(key=abs, ascending=False).round(3).to_string())

    # ---- 5. structure ---------------------------------------------------------
    fr = df[y == 1]
    top = fr.receiver_id.value_counts()
    print("\n--- 5. Mule concentration ---")
    print(f"  {nf} fraud rows -> {fr.receiver_id.nunique()} distinct receivers; "
          f"top 10 absorb {top.head(10).sum() / nf:.1%}")

    c = df.sender_id.value_counts()
    k1 = max(1, int(0.01 * len(c)))
    print("\n--- 6. Realism ---")
    print(f"  round amounts (÷100): {(df.amount % 100 == 0).mean():.1%} | "
          f"(÷500): {(df.amount % 500 == 0).mean():.1%} | "
          f"under Rs 300: {(df.amount < 300).mean():.1%}")
    print(f"  median Rs {df.amount.median():,.0f} | p99 Rs {df.amount.quantile(.99):,.0f}")
    print(f"  txns/sender: median {c.median():.0f}, max {c.max()}, "
          f"senders<=3 txns {(c <= 3).mean():.1%}, "
          f"top 1% senders = {c.head(k1).sum() / n:.1%} of volume")
    valley = df.location.isin(["Kathmandu", "Lalitpur", "Bhaktapur"]).mean()
    print(f"  Kathmandu valley share {valley:.1%} (assumed ~46%, not sourced)")
    print(f"  P2P fraud max Rs {fr[fr.transaction_type == 'P2P'].amount.max():,.0f} "
          f"vs legit P2P max Rs "
          f"{df[(y == 0) & (df.transaction_type == 'P2P')].amount.max():,.0f}")
    by_week = fr.groupby(fr.timestamp.dt.isocalendar().week).size()
    print(f"  fraud rows per ISO week: min {by_week.min()}, max {by_week.max()}")

    # ---- 7. models -------------------------------------------------------------
    print("\n--- 7. Model ceiling (honest protocols only) ---")
    X = model_matrix(df)
    dt = cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=0), X,
                         y, groups=eval_groups(df),
                         cv=StratifiedGroupKFold(5, shuffle=True, random_state=0),
                         scoring="roc_auc").mean()
    print(f"  depth-3 tree ROC-AUC (ring/sender-grouped): {dt:.3f}  (v1 was 0.957)")
    grouped, tmp = evaluate(df)
    g = np.array(grouped)
    print(f"  RF PR-AUC, ring/sender-grouped CV x3: {g.mean():.3f} +/- {g.std():.3f}  "
          f"(base {nf / n:.3f}, lift {g.mean() / (nf / n):.1f}x)")
    print(f"  RF PR-AUC, TIME split (train first 70%, test last 30%): "
          f"{tmp['ap']:.3f}  (base {tmp['base']:.4f})")
    print(f"    test set holds {tmp['fraud_rows']} fraud rows in ~{tmp['sessions']} "
          f"sessions; {tmp['ring_reuse']:.0%} of them use a mule ring already "
          f"seen in train")
    print(f"    flag top 1% of test by score -> precision {tmp['prec_top1']:.2f}, "
          f"recall {tmp['rec_top1']:.2f}")
    if tmp["sessions"] < 30:
        print("    WARNING: fewer than 30 test sessions; treat as indicative only.")
    print("\n" + "=" * 74)


def multi_seed(k, rows, fraud_rate, base_seed):
    """Regenerate k independent datasets and report metric spread."""
    print(f"Regenerating {k} datasets ({rows:,} rows each)...")
    rg, ta, ts = [], [], []
    for i in range(k):
        d = build_dataset(base_seed + i, rows, fraud_rate)
        grouped, tmp = evaluate(d, n_repeats=1)
        rg.append(grouped[0]); ta.append(tmp["ap"]); ts.append(tmp["sessions"])
        print(f"  seed {base_seed + i}: grouped PR-AUC {grouped[0]:.3f} | "
              f"time-split PR-AUC {tmp['ap']:.3f} | test sessions {tmp['sessions']}")
    rg, ta = np.array(rg), np.array(ta)
    print(f"\n  grouped PR-AUC  : {rg.mean():.3f} +/- {rg.std():.3f}  "
          f"(range {rg.min():.3f}-{rg.max():.3f})")
    print(f"  time-split PR-AUC: {ta.mean():.3f} +/- {ta.std():.3f}  "
          f"(range {ta.min():.3f}-{ta.max():.3f})")


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=TARGET_TXNS)
    ap.add_argument("--fraud-rate", type=float, default=FRAUD_RATE)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--multi-seed", type=int, default=0,
                    help="regenerate K datasets and report metric spread")
    ap.add_argument("--no-audit", action="store_true")
    a = ap.parse_args()

    if a.multi_seed:
        multi_seed(a.multi_seed, a.rows, a.fraud_rate, a.seed)
        return

    df = build_dataset(a.seed, a.rows, a.fraud_rate)
    os.makedirs(a.out_dir, exist_ok=True)
    main_path = os.path.join(a.out_dir, "npi_nepal_transactions_v3.csv")
    dbg_path = os.path.join(a.out_dir, "npi_nepal_labels_debug.csv")
    df[PUBLIC_COLS].to_csv(main_path, index=False)
    df[DEBUG_COLS].to_csv(dbg_path, index=False)
    print(f"Wrote {main_path} ({len(df):,} rows, {len(PUBLIC_COLS)} cols)")
    print(f"Wrote {dbg_path}  (error analysis ONLY -- never use as features)\n")
    if not a.no_audit:
        audit(df)


if __name__ == "__main__":
    main()