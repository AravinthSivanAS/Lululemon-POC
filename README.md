# Retail Pre-Season Demand Forecasting — Proof of Concept

> **All data in this project is synthetic.** No confidential lululemon data is used. Product names are illustrative and
> the hierarchy is not lululemon's real classification. All thresholds are proposed POC assumptions, not agreed client requirements.

## 1. What is this project?

**Goal:** predict how many units each store will sell, week by week, for a whole **season (13 weeks, about 3 months)**,
**12 months before** the season starts. For example: using sales up to the end of December 2026, forecast **January–March 2028**.
The forecast is meant to be refreshed every month.

**How the forecast is meant to work (project requirement):**

| Level | How it is forecast |
|---|---|
| Class and Subclass | Each gets its own forecast for every store (LightGBM) |
| Master Style (about 10 %) | Own LightGBM model, only if the style has enough history and stable demand ("eligible") |
| Master Style (about 90 %) | No model. Take the subclass forecast and split it by each style's share of past sales |
| Department and Division | Not modelled. Sum of the class forecasts |
| Reconciliation | A simple rule makes every level add up to the level above |

The model is **LightGBM** (a gradient-boosted decision-tree library). The main accuracy measure is **seasonal WAPE**
(see "Words used here").

## 2. The data (`weekly_sales_forecasting.csv`)

- **33,650 rows x 53 columns.** One row = one **week** x one **store** x one **master style**.
- **Weeks:** Mondays, 2024-01-08 to 2026-12-28 (156 weeks).
- **5 stores** x **48 master styles** = **240 time series** ("series").
- **Hierarchy:** 2 divisions > 4 departments > 8 classes > 16 subclasses > 48 master styles (3 styles per subclass).
- **History length differs:** 39 styles have all 156 weeks (195 series). 9 styles have less (9 to 130 weeks).
- **Missing sales:** 131 weeks (styles MS009, MS030, MS039) have no sales value at all. They cannot be recovered.
- **Column groups:** calendar and holidays, hierarchy ids and names, product lifecycle, store, sales and prices and plan,
  inventory and stockouts, promotions and events, keys and status.
- Full column list: `data_dictionary.md`. Checks on the data: `data_validation_report.md`.
- `core_product_flag` was removed on purpose (53 columns, not 54).
- **Never edit this file by hand.** It can be reproduced exactly from `generate_synthetic_data.py` (see section 6).

## 3. The workflow in simple language

1. **Create the data** (`generate_synthetic_data.py`). Done once.
2. **Eligibility** (`main.py`). For every series, check if it is good enough to model: enough history (more than 78 weeks),
   not too many missing weeks, not a very new product, not mostly zeros. A series must pass **all five** rules to be **Eligible**;
   if any rule fails it is **Not Eligible** and every reason is written down (see "Eligibility rules" below). There is no "Conditional" status any more.
3. **Back-test** (`backtest_single_series.py`). Test the method on the past, pretending it is September 2025:
   - **Training:** only data up to 2025-09-29 (91 weeks).
   - **Gap:** 2025-10-06 to 2026-09-28 (52 weeks). The model is **not allowed to see this**. It simulates the 12-month lead time.
   - **Validation:** forecast 2026-10-05 to 2026-12-28 (13 weeks), then compare with what really happened.
   - Also compare with a **simple baseline** (sales of the same week two years earlier). A model is only useful if it beats the baseline.
4. **Final forecast.** Train on everything up to 2026-12-28 and forecast **January–March 2028**. There are no real values to
   compare with, so this forecast is never scored.

### Eligibility rules (`main.py`, thresholds are configurable at the top of the file)

| # | Criterion | Eligible | Not Eligible |
|---|---|---|---|
| 1 | Historical duration (weeks from first to last record) | More than 78 weeks | 78 weeks or less |
| 2 | Missing sales (share of the weeks the product was on sale) | Up to 10 % | Above 10 % |
| 3 | Longest run of consecutive missing weeks | Up to 4 weeks | 5 or more weeks |
| 4 | Genuine zero sales (zero units, in stock, observed; share of observed in-stock weeks) | Up to 40 % | Above 40 % |
| 5 | Product age at the cutoff (from `launch_date`) | 52 weeks or more | Below 52 weeks |

- Exactly on a limit counts as passing (10 %, 4 weeks, 40 %, 52 weeks). Exactly 78 weeks of history fails.
- **Product classification** is a label, not a status: *New* (under 26 weeks), *Recently Established* (26 to under 52 weeks),
  *Established* (52 weeks or more). Only Established products pass criterion 5.
- Missing weeks, genuine zeros and stockout weeks are kept apart: a missing week is never a zero, and a stockout week is never counted as zero demand.
- If a measure cannot be calculated (for example no weeks on sale, or no in-stock weeks), the series is **Not Eligible** and the reason says so.
- Only data up to the cutoff date is used (default 2026-12-28), so the check can be repeated for any earlier date without future information.
- **Eligibility is separate from training feasibility.** Eligible only means the history looks usable; whether there are enough
  training weeks after the 12-month lead time is checked later, in the back-test.

**Why "leakage" matters:** if the model sees information that would not exist on the forecast date, the accuracy looks better than it really is.
The corrected script has 23 automatic tests for this.

## 4. Files

### Active (use these)
| File | Purpose |
|---|---|
| `main.py` | **Eligibility and classification.** Reads the CSV, checks 5 rules per series, writes the 4 eligibility CSVs. `--test` runs boundary tests. |
| `backtest_single_series.py` | **Official forecasting and evaluation script.** Single-origin back-test, baselines, metrics, leakage tests, final Jan–Mar 2028 forecast. Works for one series (`--series-id`) or all stores of one style (`--style`). |
| `generate_synthetic_data.py` | Creates the dataset and its two documents. Verified to reproduce the current CSV exactly. |
| `csv_to_excel.py` | Converts the CSV to `weekly_sales_forecasting.xlsx`. |
| `data_dictionary.md`, `data_validation_report.md` | Dataset documentation (generated). |

### Retired (do not use)
| File | Why |
|---|---|
| `forecast.py` | First design. It trained on the 52-week gap labels, so its scores are too optimistic. Kept for reference only. **Still imported by two other scripts.** |

### Needs correction (runs, but results are not reliable)
| File | Problem |
|---|---|
| `forecast_2028.py` | Superseded by `backtest_single_series.py`. Imported by `hierarchy_forecast.py`. |
| `hierarchy_forecast.py` | The only script that forecasts **all levels** (class, subclass, master style, department, division) with the share split and reconciliation. But it fills missing weeks using future values, writes zeros for the latest missing weeks, scores imputed weeks as actuals, uses an unusable `lag_104` feature and has no holiday feature. Needs a rebuild on the corrected workflow. |

### Not part of the forecasting
`src/lululemon/__init__.py`, `pyproject.toml`, `.python-version` and `.venv/` come from the `uv init` template and are unused.
`backup_v1/` ... `backup_v4_trimmed/` are older dataset copies (v3 equals the current CSV).

## 5. Inputs and outputs

**Input:** `weekly_sales_forecasting.csv` (read only).

| Output | Created by | Status |
|---|---|---|
| `outputs/series_eligibility.csv` (all 240 series, every metric and reason) | `main.py` | **Current, trusted** |
| `outputs/eligible_series.csv` (210), `outputs/not_eligible_series.csv` (30) | `main.py` | **Current, trusted** |
| `outputs/product_classification.csv` (48 styles) | `main.py` | **Current, trusted** |
| `outputs/single_series_ST01_MS001/` (back-test, metrics, baselines, leakage tests, holiday comparison, final forecast) | `backtest_single_series.py` | **Current, trusted for this one series** |
| `outputs/archive/` | older scripts and the previous three-status eligibility results (`eligibility_three_status_previous/`) | **Archived, do not use** (see `outputs/archive/README.md`) |

Running `--series-id` or `--style` creates a new folder under `outputs/` for that series or style.

## 6. How to run

Install the packages once: `pip install pandas numpy lightgbm xlsxwriter` (the project was run on Python 3.14.5; other versions were not tested).
Run everything from the project folder.

```
python main.py                                  # eligibility for all series (cutoff 2026-12-28)
python main.py --test                           # check the rule boundaries (78 weeks, 5 % missing, ...)
python backtest_single_series.py                # back-test + final forecast for ST01_MS001, with 23 tests
python backtest_single_series.py --series-id ST02_MS005   # one store x style
python backtest_single_series.py --style MS005            # all 5 stores of one master style, with pooled WAPE
python backtest_single_series.py --skip-tests             # faster, skips the leakage tests
python csv_to_excel.py                          # refresh the Excel copy (close the file in Excel first)
```

**Check that the generator still reproduces the dataset** (writes to a separate folder; does not touch the project CSV):
```
python generate_synthetic_data.py --out-dir some_empty_folder
```
and compare `weekly_sales_forecasting.csv` in that folder with the project one (same SHA-256 `443ddbde...586f`).
**Do not run `generate_synthetic_data.py` without `--out-dir`**: the default writes into the project folder and overwrites the CSV and docs
(with identical content today, but it is not worth the risk).

Look at a result: open `outputs/single_series_ST01_MS001/final_forecast_2028Q1.csv` (13 weekly rows) and
`evaluation_metrics.csv` (accuracy).

## 7. What can be trusted

**Trusted**
- The dataset (reproduced byte for byte from the generator) and its documents.
- The eligibility rules and results (boundary-tested, 64 checks): 210 Eligible and 30 Not Eligible at 2026-12-28. The 30 are 6 master styles x 5 stores
  (too little history, new or recently established products, or too many missing weeks).
- The method in `backtest_single_series.py`: single origin, 12-month lead time, no future information (23 tests pass).

**Not trusted**
- Everything in `outputs/archive/`.
- The old full-hierarchy forecast (class, subclass, department, division) in `outputs/archive/hierarchy_known_issues/`.
  It is the only complete forecast, but it should be used for orientation only.

**Trusted only as an example**
- The ST01_MS001 accuracy numbers. This is one series and one season. On the back-test, LightGBM (seasonal WAPE 14.9 %, with holiday features)
  was **worse** than the simple baseline (7.9 %).

## 8. Current limitations

- **Little data:** three years is short. After the 12-month lead time only about 26 distinct training weeks remain in the back-test
  (for a complete 156-week series). The model never sees a Q4 in training, so it cannot learn the holiday peak.
  The rows for one target week are copies of each other with different lead times, so they are **not independent**.
- **One series and one season** have been tested properly. LightGBM did not beat the baseline there.
- **Hierarchy not rebuilt** on the corrected workflow yet (class, subclass, share split, reconciliation, department and division).
- **Stockouts are not handled.** Sales in a stockout week are lower than real demand, and the model learns from them as they are.
- **Holiday feature** is added to the corrected script; promotions, prices and events are not used because they are unknown 12 months ahead.
- **"Own model per class and subclass"** may mean a separate model per series or one model per level. This has not been agreed (a pooled model has not been tested).
- **Pilot subclasses** for own master-style models (SC01, SC05) are placeholders. The client chooses them in week 1.
- Only the complete 156-week series can be back-tested at the 2025-09-29 origin. The shorter series (for example the 130-week ones) fall below the minimum of 20 distinct training weeks and are blocked. Passing the eligibility rule alone does not guarantee a usable model.
- Dependencies are not declared in `pyproject.toml`; only the system Python is used.
- `csv_to_excel.py` has no `if __name__ == "__main__"` guard: importing it (not just running it) rewrites the Excel file. Run it only on purpose, with the xlsx closed.

## 9. Words used here

| Word | Meaning |
|---|---|
| **Series** | One store x one master style over time (240 in total) |
| **Origin** | The date the forecast is made. The model may only use information up to this date |
| **Lead time / horizon** | How far ahead we forecast. Here 53 to 65 weeks (about 12 months) |
| **Seasonal WAPE** (main measure) | `abs(sum of actual 13 weeks - sum of forecast 13 weeks) / sum of actual x 100`. Smaller is better |
| **Weekly WAPE** | Same idea, but the errors are added week by week, so over- and under-forecasts do not cancel |
| **MAPE, MAE, RMSE, bias** | Other error measures. Bias shows if forecasts are too high (+) or too low (-) |
| **Baseline** | A very simple forecast the model must beat (here: the same week two years earlier) |
| **Leakage** | Using information that would not be known on the forecast date |
| **Eligible / Not Eligible** | Whether a series passes all five eligibility rules and may be modelled directly |
| **Experimental model** | A model trained on very few distinct weeks. Treat its results with care |

See `CONSOLIDATION_PLAN.md` for how the scripts are planned to be merged into one pipeline.
