\# Nepal Mobile-Payment Fraud Detection



Machine-learning pipeline to detect fraud in NPI-style mobile-payment

transactions in Nepal. \*\*Synthetic data.\*\*



\## Problem

<!-- 2-3 sentences: why fraud is rare (\~1%), why accuracy is misleading -->



\## Data

\- 50,000 transactions, 500 fraud (1%), 159 fraud sessions, Jun-Sep 2026

\- Three fraud types: account takeover, social engineering, mule cash-out

\- Synthetic: real NPI/eSewa/Khalti data is private. Generator: `src/generate\_npi\_fraud\_dataset\_v3.py`

\- Regenerate: `python src/generate\_npi\_fraud\_dataset\_v3.py --rows 50000 --out-dir data`



\## Method

<!-- time split, models, metrics -->



\## Results

| Model | PR-AUC | Recall @ top 1% | Precision @ top 1% |

|---|---|---|---|

| Trivial baseline (collect request) | TBD | TBD | TBD |

| Logistic Regression | TBD | TBD | TBD |

| XGBoost | TBD | TBD | TBD |

| Isolation Forest | TBD | TBD | TBD |



\## What I learned

<!-- fill at the end -->



\## Limitations

\- All parameters are assumptions. Labels are perfectly clean.

\- 1% fraud is far above real rates.



\## Future work

<!-- fill at the end -->

