"""
config.py - every setting of the project in ONE place.

Change a number here and every module (eligibility, forecasting, evaluation) uses it.
All thresholds are proposed POC assumptions, not confirmed client requirements.
"""
from pathlib import Path

import pandas as pd

# =============================================================================
# Paths
# =============================================================================
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "weekly_sales_forecasting.csv"      # read-only input
OUTPUT_DIR = PROJECT_DIR / "outputs"                          # generated results (git-ignored)

# =============================================================================
# Eligibility (used by eligibility.py)
# =============================================================================
CUTOFF_DATE = "2026-12-28"          # analysis cutoff: only data on/before this date is used

# A series is Eligible only if it passes ALL five criteria; otherwise Not Eligible.
MIN_HISTORY_WEEKS = 78              # history must be MORE than this many weeks (78 or less -> Not Eligible)
MISSING_PCT_ELIGIBLE_MAX = 10.0     # missing sales %, up to and including this value passes
CONSEC_MISSING_ELIGIBLE_MAX = 4     # longest run of missing weeks, up to and including this passes (5+ fails)
ZERO_PCT_ELIGIBLE_MAX = 40.0        # genuine zero-sales %, up to and including this value passes
ESTABLISHED_PRODUCT_WEEKS = 52      # product age at/above this -> Established Product (passes); below -> fails

# Product CLASSIFICATION labels (not forecastability statuses):
#   age < NEW_PRODUCT_WEEKS                              -> New Product
#   NEW_PRODUCT_WEEKS <= age < ESTABLISHED_PRODUCT_WEEKS -> Recently Established Product
#   age >= ESTABLISHED_PRODUCT_WEEKS                     -> Established Product
NEW_PRODUCT_WEEKS = 26

ELIGIBLE = "Eligible"
NOT_ELIGIBLE = "Not Eligible"
NO_DATA_AT_ORIGIN = "No Data At Origin"   # series has no record on or before the forecast origin (not a third eligibility status)

# =============================================================================
# Forecasting and back-test (used by forecasting.py and evaluation.py)
# =============================================================================
# Single forecast origin: the model may only see data up to the origin.
BACKTEST_ORIGIN = pd.Timestamp("2025-09-29")     # last week whose actuals the back-test model may see
VAL_START = pd.Timestamp("2026-10-05")           # validation season = origin + 53 .. 65 weeks
VAL_END = pd.Timestamp("2026-12-28")
FINAL_ORIGIN = pd.Timestamp("2026-12-28")        # final model origin -> forecast Jan-Mar 2028
HORIZONS = list(range(53, 66))                   # 53..65 weeks ahead = 12-month lead, 13-week season

# Training feasibility (separate from eligibility; NOT the 52-target proposal, which would block complete-history series)
MIN_ORIGIN_HISTORY_WEEKS = 13      # a training row needs >= this many weeks of history at ITS origin
MIN_DISTINCT_TARGETS = 20          # fewer distinct training target weeks -> model is NOT trained
MIN_ROWS_PER_HORIZON = 10          # fewer usable rows for any single horizon -> model is NOT trained
EXPERIMENTAL_BELOW_TARGETS = 52    # trained, but labelled EXPERIMENTAL when below this many distinct targets

# Conservative LightGBM for a few hundred highly overlapping rows (do not tune)
LGB_PARAMS = dict(n_estimators=150, learning_rate=0.03, num_leaves=4, max_depth=3, min_child_samples=20,
                  reg_lambda=5.0, colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
                  random_state=42, n_jobs=1, verbose=-1)

# =============================================================================
# Hierarchy (used later by hierarchy.py; not implemented yet)
# =============================================================================
# Temporary placeholders: the client confirms the real pilot subclasses (about 10 % of subclasses) in week 1.
PILOT_SUBCLASSES = ["SC01", "SC05"]
