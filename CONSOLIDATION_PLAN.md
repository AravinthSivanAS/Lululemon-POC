# Consolidation plan (proposal only, nothing in this plan has been carried out)

**Goal:** one official entry point, `main.py`, running one understandable pipeline with reusable functions for
eligibility, feature engineering, forecasting, evaluation and hierarchy.

## 1. What exists today

| Script | Role | Lines | Imports from |
|---|---|---|---|
| `main.py` | Eligibility (two statuses: Eligible / Not Eligible) and product classification (its own CLI) | 593 | none |
| `backtest_single_series.py` | Corrected back-test, baselines, metrics, leakage tests, final forecast, holiday calendar, style mode | 736 | `main` |
| `forecast.py` | Retired first design | 175 | `main` |
| `forecast_2028.py` | Superseded direct multi-horizon model | 123 | `main`, `forecast` |
| `hierarchy_forecast.py` | Hierarchy, share split, reconciliation (old data preparation) | 286 | `main`, `forecast`, `forecast_2028` |
| `generate_synthetic_data.py` | Dataset generator | about 1,260 | none |
| `csv_to_excel.py` | Excel copy | 19 | `generate_synthetic_data` |

### Dependencies that decide the order of archiving

| Archive candidate | Who still depends on it | What they use | Safe to archive when |
|---|---|---|---|
| `forecast.py` | `forecast_2028.py`, `hierarchy_forecast.py` | `LGB_PARAMS` (both), `metrics()` (`forecast_2028.py`) | After `hierarchy_forecast.py` and `forecast_2028.py` no longer import it |
| `forecast_2028.py` | `hierarchy_forecast.py` | `BACKTEST_ORIGIN`, `FINAL_ORIGIN`, `HORIZONS`, `FEATS` (includes the unusable `lag_104`), `make_rows()` | After the hierarchy is rebuilt on the corrected feature code |
| `hierarchy_forecast.py` | nothing | It is the only code for the share split, reconciliation, coherence check and node aggregation | Never discarded. Its logic is **moved into the new hierarchy functions**, after it has been corrected |

Nothing depends on `backtest_single_series.py` and it does not use `forecast.py`, `forecast_2028.py` or `hierarchy_forecast.py`.

**Important side effect:** every forecasting script runs `import main as elig` (`compute_eligibility`, `load_data`, `ELIGIBLE`,
`NOT_ELIGIBLE`, `OUTPUT_DIR`). Eligibility now has only two statuses (`ELIGIBLE`, `NOT_ELIGIBLE`); the `CONDITIONAL` name no longer exists. Once `main.py` becomes the new entry point, the archived scripts will no longer import.
That is acceptable only if they are archived as "reference, not runnable". The alternative, keeping an unchanged
`eligibility.py` that holds the current `main.py` code, keeps them runnable.

**Duplicated code to remove**

| Duplicate | Where |
|---|---|
| `LGB_PARAMS` (two different settings: 300 trees vs 150 trees) | `forecast.py`, `backtest_single_series.py` |
| `BACKTEST_ORIGIN`, `FINAL_ORIGIN`, `HORIZONS` | `forecast_2028.py`, `backtest_single_series.py` |
| Feature building | `make_rows()` and `create_features()` |
| Metrics | `forecast.metrics()` and `evaluate()` |
| Holiday and weekday rules | `generate_synthetic_data.py` and `backtest_single_series.py` |
| `OUTPUT_DIR` | `main.py`, `backtest_single_series.py` |

**Eligibility simplification (done before consolidation):** Conditional was removed. A series is Eligible only if it passes all five criteria
(history over 78 weeks; missing up to 10 %; gap up to 4 weeks; genuine zeros up to 40 %; product age 52 weeks or more); otherwise Not Eligible with all
failed criteria recorded. The only downstream edit was a printed Conditional count in the retired `forecast.py`. Training feasibility stays a separate
check (in the forecasting code), not part of eligibility. Consolidation moves this logic unchanged into `eligibility.py` and the thresholds into `config.py`.

## 2. Proposed target structure (recommended: few files, clear names)

```
main.py                 # the ONE entry point (small): command-line only, calls the modules below
config.py               # all settings in one place: dates/origins, horizons, thresholds, LightGBM parameters, paths
eligibility.py          # data loading + eligibility/classification (today's main.py logic, unchanged behaviour)
forecasting.py          # data preparation at an origin, features (incl. holidays), feasibility gate, train, predict, baselines
evaluation.py           # metrics (seasonal/weekly WAPE, MAPE, MAE, RMSE, bias), baseline comparison, leakage tests
hierarchy.py            # node aggregation, share split, reconciliation, coherence checks (corrected, after rebuild)
generate_synthetic_data.py, csv_to_excel.py     # unchanged, outside the forecasting pipeline
archive/                # retired scripts, kept for reference
```

`main.py` would offer sub-commands, for example:
`python main.py eligibility`, `python main.py backtest --series-id ST01_MS001`, `python main.py backtest --style MS005`,
`python main.py forecast ...`, `python main.py hierarchy`, `python main.py test`.

**Alternative:** put everything in a single `main.py` of about 1,800 lines. It gives the fewest files but is hard to read and review.
I recommend the small modules above (5 files) because each can be tested on its own.

## 3. Where each existing function would go

| New module | Moved from | Functions |
|---|---|---|
| `eligibility.py` | `main.py` | `load_data`, `apply_cutoff`, `build_weekly_calendar`, the five `check_*`/`classify_product`, `profile_series`, `determine_forecastability`, `compute_eligibility`, `save_outputs`, `print_summary`, `run_boundary_tests` |
| `forecasting.py` | `backtest_single_series.py` | `prepare_training_data`, `create_features`, `create_training_features`, `create_forecast_features`, `to_model_matrix`, `assess_feasibility`, `train_model`, `predict`, `baseline_forecasts`, `run_backtest`, `retrain_final`, `forecast_future`, holiday calendar functions |
| `evaluation.py` | `backtest_single_series.py` | `load_validation_actuals`, `evaluate`, `compare_with_baselines`, `pooled_wape`, `feature_importance`, `run_leakage_tests`, `run_final_tests` |
| `hierarchy.py` | `hierarchy_forecast.py` (after correction) | `node_series`, `scale_to_parent`, share split, `run_pipeline`, `coherence_check`, hierarchy table |
| `config.py` | several | origins, horizons, thresholds (unchanged values), `LGB_PARAMS` (one agreed setting), paths |

## 4. Step-by-step plan with checks

| Step | Work | Check before moving on |
|---|---|---|
| 0 | Commit the current working state to git (nothing is committed today except the first dataset commit) | Clean `git status` |
| 1 | Create `config.py` and `eligibility.py` by moving code from today's `main.py`, no behaviour change | `--test` passes (64 checks). The four eligibility CSVs (`series_eligibility`, `eligible_series`, `not_eligible_series`, `product_classification`) are identical to today's |
| 2 | Move the corrected forecasting and evaluation code out of `backtest_single_series.py` into `forecasting.py` and `evaluation.py` | ST01_MS001 outputs identical to the current folder (predictions, metrics, 23 tests pass) |
| 3 | Make `main.py` the CLI with sub-commands | Same commands give the same results as the old scripts |
| 4 | Rebuild the hierarchy on the corrected preparation (origin-only split, no zero-fill, raw-actual scoring, holiday feature, no `lag_104`) in `hierarchy.py` | Coherence check (0 difference), leakage tests extended to every level |
| 5 | Move `forecast.py`, `forecast_2028.py`, `hierarchy_forecast.py` and `backtest_single_series.py` to `archive/` (moved, not deleted) | Nothing outside `archive/` imports them |
| 6 | Update README, dependency list (`pyproject.toml`) and `.gitignore` (outputs, backups) | Fresh run from a clean checkout |

Steps 1 to 3 change only the organisation. Step 4 is real modelling work and needs its own approval.

## 5. Decisions needed from you

1. Structure: the 5-module layout above, or one big `main.py`?
2. Archived scripts: moved to `archive/` as "reference, not runnable", or kept runnable through an unchanged `eligibility.py`?
3. "Own model per class/subclass": separate model per series, or one model per level (not yet tested)? This changes `hierarchy.py`.
4. Which subclasses get own master-style models (placeholder today: SC01, SC05)?
5. One agreed set of LightGBM parameters (today there are two).
6. Git: commit now (step 0), and whether to ignore `outputs/` and the `backup_*` folders.


## Progress note (Steps 0-3 done, not yet committed)
- Created `config.py`, `eligibility.py`, `forecasting.py`, `evaluation.py`; `main.py` is now the CLI (`eligibility`, `backtest`, `forecast`, `test`).
- Deviation from the table above: `run_backtest` lives in `evaluation.py` (not `forecasting.py`) to avoid a circular import.
- `main.py` still re-exports `ELIGIBLE`, `NOT_ELIGIBLE`, `OUTPUT_DIR`, `compute_eligibility`, `load_data` for the legacy scripts; nothing is archived yet.
- Remaining: hierarchy.py (later approved stage), archive legacy scripts in dependency order, remove the shim.
