# Regression references (verified outputs; do not edit)

Copies of the verified results produced BEFORE the code consolidation. After any refactoring, the new code must reproduce them exactly.

| Item | Content |
|---|---|
| `dataset_sha256.txt` | SHA-256 of `weekly_sales_forecasting.csv` (must never change) |
| `eligibility/` | The four eligibility outputs at cutoff 2026-12-28: 210 Eligible, 30 Not Eligible |
| `single_series_ST01_MS001/` | Back-test, metrics, baselines, holiday ablation, final Jan-Mar 2028 forecast and leakage-test results (LightGBM seasonal WAPE 14.856 %, seasonal-naive baseline 7.918 %) |

`python main.py test` compares fresh results with these files.
