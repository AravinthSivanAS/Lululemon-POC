# Model V1 reference (do not overwrite)

Frozen results of the first complete LightGBM batch: one independent LightGBM per Eligible Store x Master Style series,
no lag features, no stockout correction, no tuning, no hierarchy. Future experiments must write to a DIFFERENT folder
and be compared against these files.

## Configuration (config.py at the time of the run)
- Back-test origin 2025-09-29; validation 2026-10-05 .. 2026-12-28; final origin 2026-12-28; horizons 53..65
- Feasibility gate: MIN_ORIGIN_HISTORY_WEEKS=13, MIN_DISTINCT_TARGETS=20, MIN_ROWS_PER_HORIZON=10, EXPERIMENTAL_BELOW_TARGETS=52
- Eligibility: history > 78 wks, missing <= 10.0%, gap <= 4 wks, zeros <= 40.0%, product age >= 52 wks
- LightGBM: {'n_estimators': 150, 'learning_rate': 0.03, 'num_leaves': 4, 'max_depth': 3, 'min_child_samples': 20, 'reg_lambda': 5.0, 'colsample_bytree': 0.8, 'subsample': 0.8, 'subsample_freq': 1, 'random_state': 42, 'n_jobs': 1, 'verbose': -1}
- 11 features: horizon, roll_mean_4, roll_mean_13, roll_mean_52, roll_std_13, week_of_year, month, quarter, product_age_weeks, holiday_flag, holiday_code (level features divided by max(roll_mean_52, 1))
- Official model: LightGBM only. seasonal-naive and 52-week-mean columns are evaluation benchmarks only.

## How it was produced
`python main.py backtest --all-eligible` then `python main.py forecast --all-eligible` (Python 3.14.5, pandas 3.0.3, numpy 2.4.6, lightgbm 4.7.0).
Re-running reproduces the four data files byte for byte (verified). Git HEAD at the time: f365af1 plus the uncommitted enforcement/batch changes
(code checksums below identify the exact code).

## Headline results (195 back-tested series, 13 weeks each, all FULL_SEASON)
- Overall seasonal WAPE 26.01%, weekly WAPE 34.76%, MAE 11.50, RMSE 19.13, bias -3.06% (seasonal naive benchmark: 22.92%, 32.30%)
- Per-series seasonal WAPE: mean 34.27, median 21.13, p25 11.93, p75 38.50, p90 83.01, min 0.06, max 325.10
- 195 back-test models (all EXPERIMENTAL, 26 targets / 260 rows), 210 final models (200 STANDARD, 10 EXPERIMENTAL); 2,535 and 2,730 prediction rows
- 15 final-only series (MS018, MS027, MS030 x 5 stores): backtest_status = Not Available (recorded with reasons)
- Run time: back-test batch 37 s, final batch 74 s (about 0.19 s and 0.35 s per trained series)

## SHA-256 checksums
Dataset weekly_sales_forecasting.csv: 443ddbdef521827547737333427d5af439f7cca2b436a612beb0ec7cbbdb586f

Result files (this folder):
- backtest_predictions.csv: bfc5d4e4fb1f3ba50276ad19f2e11252e7dd21556e782c07299f8c1e7a8bdb21
- evaluation_metrics.csv: bff6f9d4d61f418604ce815272b0cb7f3fcb5d52f89ceb6a4f7aab36be3bae8d
- portfolio_metrics.csv: ca12a0fdfa22e9d8e2d6554ee80de2aa826cd69cf54d5a3dacae10d09e14f349
- future_forecasts.csv: 47305f4626e303824a5474937efaef401c163bb856b3ab2dc99fba189e9ddbc1
- series_execution_summary.csv: 948c7f997fc682f5ddf08b08f9fe9a384fb3f90928f1a2db24339283b51a5408

Code:
- main.py: 085f9faf8ced5543b6e103ac3e800d3d8279aeac58d30396862212219df3fc88
- config.py: a9bb5136d595b1a21afb589a07462d27acbf2b2a12d9c71912bfda6b616f841d
- eligibility.py: c60fa28b302d62bf40830591b9056b76e46d1e5b68f98ee43654571300679d78
- forecasting.py: c389e39d82255cf55e708d10eda719a9a2bb02558991555d8bda8c8eaf36d612
- evaluation.py: f31aacb91fc2e9a2149217e47574dbb11956bb179a550c9f68bd072da418cabd
