"""
main.py - Step 1: product classification and forecastability (eligibility) criteria.

What it does
------------
1. Loads weekly_sales_forecasting.csv (read-only, never modified).
2. Profiles every Store x Master Style time series.
3. Applies five eligibility criteria (history, missing data, consecutive missing weeks,
   product age, genuine zero sales). A series must pass ALL five to be Eligible; if any
   criterion fails it is Not Eligible and every failed criterion is recorded as a reason.
4. Writes the result CSVs to outputs/ and prints a summary.

Only data on or before the analysis cutoff date is used (no future information), so the
analysis can be repeated for any cutoff date:  python main.py --cutoff 2025-12-29

All thresholds below are proposed POC assumptions, not confirmed client requirements.
Passing the rules means "preliminary technical eligibility" only; real suitability must be
confirmed by backtesting.

Usage:
    python main.py                      # full run with the default cutoff
    python main.py --cutoff 2026-09-28  # different cutoff date
    python main.py --test               # run the threshold boundary tests only
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# 1. CONFIGURATION  (change thresholds here)
# =============================================================================
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "weekly_sales_forecasting.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"

CUTOFF_DATE = "2026-12-28"          # analysis cutoff: only data on/before this date is used

# Eligibility thresholds: a series is Eligible only if it passes ALL five; otherwise Not Eligible.
MIN_HISTORY_WEEKS = 78              # history must be MORE than this many weeks (78 or less -> Not Eligible)
MISSING_PCT_ELIGIBLE_MAX = 10.0     # missing sales %, up to and including this value passes
CONSEC_MISSING_ELIGIBLE_MAX = 4     # longest run of missing weeks, up to and including this passes (5+ fails)
ZERO_PCT_ELIGIBLE_MAX = 40.0        # genuine zero-sales %, up to and including this value passes
ESTABLISHED_PRODUCT_WEEKS = 52      # product age at/above this -> Established Product (passes); below -> fails

# Product CLASSIFICATION labels (not forecastability statuses):
#   age < NEW_PRODUCT_WEEKS                         -> New Product
#   NEW_PRODUCT_WEEKS <= age < ESTABLISHED_PRODUCT_WEEKS -> Recently Established Product
#   age >= ESTABLISHED_PRODUCT_WEEKS                -> Established Product
NEW_PRODUCT_WEEKS = 26

ELIGIBLE = "Eligible"
NOT_ELIGIBLE = "Not Eligible"

KEYS = ["store_id", "master_style_id"]   # one Store x Master Style combination = one time series
REQUIRED_COLUMNS = [
    "week_start_date", "store_id", "store_name", "division_name", "department_name", "class_name",
    "subclass_name", "master_style_id", "master_style_name", "launch_date", "eligibility_start_date",
    "eligibility_end_date", "product_eligible_flag", "units_sold", "stockout_flag",
]
DATE_COLUMNS = ["week_start_date", "launch_date", "eligibility_start_date", "eligibility_end_date",
                "store_open_date"]

CRITERIA_COLUMNS = ["history_eligibility", "missing_data_eligibility", "consecutive_missing_eligibility",
                    "product_classification_eligibility", "zero_sales_eligibility"]

SERIES_OUTPUT_COLUMNS = [
    "series_id", "store_id", "store_name", "division_name", "department_name", "class_name", "subclass_name",
    "master_style_id", "master_style_name", "launch_date", "first_available_week", "last_available_week",
    "history_weeks", "expected_eligible_weeks", "observed_sales_weeks", "missing_weeks", "missing_pct",
    "max_consecutive_missing_weeks", "in_stock_observed_weeks", "genuine_zero_sales_weeks", "zero_sales_pct",
    "stockout_weeks", "total_units_sold", "avg_weekly_sales", "std_weekly_sales", "coefficient_of_variation",
    "product_age_at_cutoff_weeks", "product_classification",
    "history_eligibility", "missing_data_eligibility", "consecutive_missing_eligibility",
    "product_classification_eligibility", "zero_sales_eligibility",
    "forecastability_status", "eligibility_reason", "recommended_action",
]

RECOMMENDED_ACTIONS = {
    ELIGIBLE: "Proceed to preprocessing and model testing (training feasibility is checked separately).",
    NOT_ELIGIBLE: "Exclude from direct LightGBM modelling.",
}


# =============================================================================
# 2. LOAD AND VALIDATE
# =============================================================================
def load_data(path=DATA_PATH, verbose=True):
    """Read the CSV, fix data types, sort, validate and print a short description."""
    df = pd.read_csv(path)

    # Check that every column we need is present
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Required columns missing from {path}: {missing_cols}")

    # Convert date columns; text that is not a valid date becomes NaT (handled explicitly later)
    for col in DATE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    if df["week_start_date"].isna().any():
        raise ValueError("week_start_date contains invalid / empty dates")

    df = df.sort_values(["store_id", "master_style_id", "week_start_date"]).reset_index(drop=True)

    # Each Week x Store x Master Style must appear only once
    n_dup = int(df.duplicated(["week_start_date", "store_id", "master_style_id"]).sum())
    if n_dup > 0:
        raise ValueError(f"{n_dup} duplicate Week x Store x Master Style records found")

    if verbose:
        weeks_per_series = df.groupby(KEYS).size()
        print("=" * 78)
        print("DATASET LOADED")
        print("=" * 78)
        print(f"File               : {path}")
        print(f"Shape              : {df.shape[0]:,} rows x {df.shape[1]} columns")
        print(f"Date range         : {df.week_start_date.min():%Y-%m-%d} to {df.week_start_date.max():%Y-%m-%d}")
        print(f"Stores             : {df.store_id.nunique()}")
        print(f"Master styles      : {df.master_style_id.nunique()}")
        print(f"Time series        : {weeks_per_series.shape[0]} (Store x Master Style)")
        print(f"Weeks per series   : {weeks_per_series.min()} to {weeks_per_series.max()}")
        print(f"Duplicate records  : {n_dup}")
        print(f"Invalid launch dates: {int(df['launch_date'].isna().sum())} rows")
    return df


def apply_cutoff(df, cutoff_date, verbose=True):
    """Keep only information that was available on the cutoff date (no future data)."""
    cutoff = pd.Timestamp(cutoff_date)
    out = df[df["week_start_date"] <= cutoff].copy()
    # A selling-window end date that lies after the cutoff is not yet known -> treat as open-ended
    out["eligibility_end_date"] = out["eligibility_end_date"].where(out["eligibility_end_date"] <= cutoff)
    if verbose:
        excluded_series = df.groupby(KEYS).ngroups - out.groupby(KEYS).ngroups
        print(f"\nCutoff date {cutoff:%Y-%m-%d}: using {len(out):,} of {len(df):,} rows "
              f"({len(df) - len(out):,} later rows ignored; {excluded_series} series have no data yet).")
    return out


# =============================================================================
# 3. HELPERS
# =============================================================================
def build_weekly_calendar(df):
    """
    Expand every series to one row per calendar week between its first and last record, then flag:
      record_present   - the weekly record exists in the data
      expected_eligible- the product should have had sales that week (eligible for sale)
      observed         - expected, record exists and units_sold is not NULL
      missing          - expected but no usable sales number (NULL units OR absent record)
    Weeks before the first record or outside the selling window are NOT expected -> never missing.
    """
    info = df.groupby(KEYS).agg(
        first_week=("week_start_date", "min"), last_week=("week_start_date", "max"),
        elig_start=("eligibility_start_date", "min"), elig_end=("eligibility_end_date", "max")).reset_index()
    if info.empty:
        return pd.DataFrame(columns=KEYS + ["week_start_date", "record_present", "expected_eligible",
                                            "observed", "missing", "units_sold", "stockout_flag"])
    parts = []
    for row in info.itertuples(index=False):
        weeks = pd.date_range(row.first_week, row.last_week, freq="7D")
        parts.append(pd.DataFrame({"store_id": row.store_id, "master_style_id": row.master_style_id,
                                   "week_start_date": weeks, "elig_start": row.elig_start,
                                   "elig_end": row.elig_end}))
    cal = pd.concat(parts, ignore_index=True)

    records = df[KEYS + ["week_start_date", "product_eligible_flag", "units_sold", "stockout_flag"]].copy()
    records["record_present"] = True
    cal = cal.merge(records, on=KEYS + ["week_start_date"], how="left")
    cal["record_present"] = cal["record_present"].notna()

    # For absent records we cannot read product_eligible_flag, so use the series selling window instead
    in_window = (cal["week_start_date"] >= cal["elig_start"]) & (
        cal["elig_end"].isna() | (cal["week_start_date"] + pd.Timedelta(days=6) <= cal["elig_end"]))
    cal["expected_eligible"] = np.where(cal["record_present"], cal["product_eligible_flag"].eq(1), in_window)
    cal["observed"] = cal["expected_eligible"] & cal["record_present"] & cal["units_sold"].notna()
    cal["missing"] = cal["expected_eligible"] & ~cal["observed"]
    return cal.sort_values(KEYS + ["week_start_date"]).reset_index(drop=True)


def label_by_upper_limit(values, eligible_max):
    """value <= eligible_max -> Eligible; above -> Not Eligible; undefined (NaN) -> Not Eligible (explicit)."""
    v = pd.Series(values, dtype="float64").round(6)  # rounding avoids float noise at exactly 10% / 40%
    return np.select([v.isna(), v <= eligible_max], [NOT_ELIGIBLE, ELIGIBLE], default=NOT_ELIGIBLE)


# =============================================================================
# 4. INDIVIDUAL CRITERIA
# =============================================================================
def check_history_eligibility(df):
    """Historical duration per series = calendar weeks from first to last record, inclusive."""
    out = df.groupby(KEYS).agg(first_available_week=("week_start_date", "min"),
                               last_available_week=("week_start_date", "max")).reset_index()
    out["history_weeks"] = (out["last_available_week"] - out["first_available_week"]).dt.days // 7 + 1
    # Rule: more than MIN_HISTORY_WEEKS -> Eligible, otherwise Not Eligible
    out["history_eligibility"] = np.where(out["history_weeks"] > MIN_HISTORY_WEEKS, ELIGIBLE, NOT_ELIGIBLE)
    return out


def check_missing_data_eligibility(df):
    """missing_pct = missing weeks / expected eligible weeks * 100 (NULL sales or absent weekly record)."""
    cal = build_weekly_calendar(df)
    out = cal.groupby(KEYS).agg(expected_eligible_weeks=("expected_eligible", "sum"),
                                observed_sales_weeks=("observed", "sum"),
                                missing_weeks=("missing", "sum")).reset_index()
    # 0 expected weeks -> NaN (explicit) instead of a division error or a misleading 0%
    out["missing_pct"] = out["missing_weeks"] / out["expected_eligible_weeks"].where(
        out["expected_eligible_weeks"] > 0) * 100
    out["missing_data_eligibility"] = label_by_upper_limit(out["missing_pct"], MISSING_PCT_ELIGIBLE_MAX)
    return out


def check_consecutive_missing_eligibility(df):
    """Longest run of consecutive missing weeks per series (absent records count, ineligible weeks do not)."""
    cal = build_weekly_calendar(df)
    # run_id goes up by 1 at every non-missing week, so all weeks of one gap share the same run_id
    cal["run_id"] = (~cal["missing"]).groupby([cal["store_id"], cal["master_style_id"]]).cumsum()
    gap_lengths = cal[cal["missing"]].groupby(KEYS + ["run_id"]).size()
    longest = gap_lengths.groupby(level=KEYS).max()
    out = cal[KEYS].drop_duplicates().set_index(KEYS)
    out["max_consecutive_missing_weeks"] = longest.reindex(out.index).fillna(0).astype(int)
    out = out.reset_index()
    out["consecutive_missing_eligibility"] = label_by_upper_limit(
        out["max_consecutive_missing_weeks"], CONSEC_MISSING_ELIGIBLE_MAX)
    return out


def classify_product(df, cutoff_date):
    """
    Classify every master style by PRODUCT AGE (launch_date -> cutoff), not by history length.
    A product launched 4 years ago with only 2 years of data is still an Established Product.
    """
    cutoff = pd.Timestamp(cutoff_date)
    styles = df.groupby("master_style_id").agg(master_style_name=("master_style_name", "first"),
                                               launch_date=("launch_date", "min"),
                                               n_launch_dates=("launch_date", "nunique")).reset_index()
    if (styles["n_launch_dates"] > 1).any():
        print("WARNING: some master styles have more than one launch_date; the earliest is used.")
    age_weeks = (cutoff - styles["launch_date"]).dt.days // 7           # NaN if launch_date is missing/invalid
    styles["product_age_at_cutoff_weeks"] = age_weeks.astype("Int64")

    conditions = [styles["launch_date"].isna(), age_weeks < 0,
                  age_weeks < NEW_PRODUCT_WEEKS, age_weeks < ESTABLISHED_PRODUCT_WEEKS]
    labels = ["Unknown Launch Date", "Not Yet Launched", "New Product", "Recently Established Product"]
    styles["product_classification"] = np.select(conditions, labels, default="Established Product")
    # Only Established products pass the product-age criterion; the three product classes are kept as labels.
    mapping = {"Established Product": ELIGIBLE, "Recently Established Product": NOT_ELIGIBLE,
               "New Product": NOT_ELIGIBLE, "Not Yet Launched": NOT_ELIGIBLE, "Unknown Launch Date": NOT_ELIGIBLE}
    styles["product_classification_eligibility"] = styles["product_classification"].map(mapping)
    return styles.drop(columns="n_launch_dates")


def check_zero_sales_eligibility(df):
    """
    Genuine zero = eligible week + sales observed + product in stock + units_sold == 0.
    The percentage uses observed, eligible, in-stock weeks as the denominator.
    Missing weeks and stockout weeks are excluded, so they never look like zero demand.
    """
    cal = build_weekly_calendar(df)
    cal["in_stock_observed"] = cal["observed"] & cal["stockout_flag"].eq(0)
    cal["genuine_zero"] = cal["in_stock_observed"] & cal["units_sold"].eq(0)
    out = cal.groupby(KEYS).agg(in_stock_observed_weeks=("in_stock_observed", "sum"),
                                genuine_zero_sales_weeks=("genuine_zero", "sum")).reset_index()
    # No valid in-stock weeks -> NaN (explicit) instead of a misleading 0%
    out["zero_sales_pct"] = out["genuine_zero_sales_weeks"] / out["in_stock_observed_weeks"].where(
        out["in_stock_observed_weeks"] > 0) * 100
    out["zero_sales_eligibility"] = label_by_upper_limit(out["zero_sales_pct"], ZERO_PCT_ELIGIBLE_MAX)
    return out


# =============================================================================
# 5. PROFILE AND FINAL DECISION
# =============================================================================
def profile_series(df):
    """Descriptive profile per series: names, launch date, stockout weeks and sales statistics."""
    base = df.groupby(KEYS).agg(
        store_name=("store_name", "first"), division_name=("division_name", "first"),
        department_name=("department_name", "first"), class_name=("class_name", "first"),
        subclass_name=("subclass_name", "first"), master_style_name=("master_style_name", "first"),
        launch_date=("launch_date", "min")).reset_index()
    base.insert(0, "series_id", base["store_id"] + "_" + base["master_style_id"])

    sold = df[(df["product_eligible_flag"] == 1) & df["units_sold"].notna()]
    stats = sold.groupby(KEYS)["units_sold"].agg(total_units_sold="sum", avg_weekly_sales="mean",
                                                 std_weekly_sales="std", n_obs="size").reset_index()
    stockouts = (df[(df["product_eligible_flag"] == 1) & (df["stockout_flag"] == 1)]
                 .groupby(KEYS).size().rename("stockout_weeks").reset_index())
    out = base.merge(stats, on=KEYS, how="left").merge(stockouts, on=KEYS, how="left")
    out["total_units_sold"] = out["total_units_sold"].fillna(0)
    out["stockout_weeks"] = out["stockout_weeks"].fillna(0).astype(int)
    # Coefficient of variation = std / mean (informational only, no threshold).
    # Left empty (NaN) when the mean is 0 or there are fewer than 2 observations.
    valid = (out["avg_weekly_sales"] > 0) & (out["n_obs"] >= 2)
    out["coefficient_of_variation"] = np.where(valid, out["std_weekly_sales"] / out["avg_weekly_sales"], np.nan)
    return out.drop(columns="n_obs")


CRITERION_LABELS = [("historical duration", "history_eligibility"), ("missing data", "missing_data_eligibility"),
                    ("consecutive missing weeks", "consecutive_missing_eligibility"),
                    ("product age", "product_classification_eligibility"), ("zero sales", "zero_sales_eligibility")]


def _failure_messages(r):
    """One sentence for EVERY criterion that failed (a series can fail several)."""
    msgs = []
    if r["history_eligibility"] != ELIGIBLE:
        msgs.append(f"historical duration of {r['history_weeks']} weeks is not more than {MIN_HISTORY_WEEKS} weeks")
    p = r["missing_pct"]
    if r["missing_data_eligibility"] != ELIGIBLE:
        msgs.append("there are no expected eligible weeks, so missing data cannot be measured" if pd.isna(p)
                    else f"missing data of {p:.1f}% exceeds {MISSING_PCT_ELIGIBLE_MAX:g}%")
    g = r["max_consecutive_missing_weeks"]
    if r["consecutive_missing_eligibility"] != ELIGIBLE:
        msgs.append(f"the longest missing gap of {g} weeks exceeds {CONSEC_MISSING_ELIGIBLE_MAX} weeks")
    if r["product_classification_eligibility"] != ELIGIBLE:
        cls, age = r["product_classification"], r["product_age_at_cutoff_weeks"]
        msgs.append({"Unknown Launch Date": "the launch date is missing or invalid",
                     "Not Yet Launched": "the product launches after the cutoff date"}.get(
            cls, f"it is a {cls.lower()} ({age} weeks old, below the {ESTABLISHED_PRODUCT_WEEKS} weeks required)"))
    p = r["zero_sales_pct"]
    if r["zero_sales_eligibility"] != ELIGIBLE:
        msgs.append("there are no valid in-stock observations, so zero sales cannot be measured" if pd.isna(p)
                    else f"genuine zero sales of {p:.1f}% exceed {ZERO_PCT_ELIGIBLE_MAX:g}%")
    return msgs


def _build_reason(r):
    msgs = _failure_messages(r)
    if not msgs:
        return "All five criteria passed."
    passed = [name for name, col in CRITERION_LABELS if r[col] == ELIGIBLE]
    text = "Not Eligible because " + "; ".join(msgs) + "."
    if passed:
        text += " Passed criteria: " + ", ".join(passed) + "."
    return text


def determine_forecastability(series):
    """Eligible only if ALL five criteria are Eligible; any failure -> Not Eligible (no other status exists)."""
    out = series.copy()
    allowed = {ELIGIBLE, NOT_ELIGIBLE}
    for col in CRITERIA_COLUMNS:            # undefined metrics must already be labelled explicitly, never left empty
        bad = ~out[col].isin(allowed)
        if bad.any():
            raise ValueError(f"{col} contains undefined / unexpected statuses: {out.loc[bad, col].unique().tolist()}")
    out["forecastability_status"] = np.where((out[CRITERIA_COLUMNS] == ELIGIBLE).all(axis=1), ELIGIBLE, NOT_ELIGIBLE)
    out["eligibility_reason"] = out.apply(_build_reason, axis=1)
    out["recommended_action"] = out["forecastability_status"].map(RECOMMENDED_ACTIONS)
    return out


def compute_eligibility(df_all, cutoff_date, verbose=True):
    """Run the whole eligibility pipeline for one cutoff date. Reused by forecast.py."""
    df = apply_cutoff(df_all, cutoff_date, verbose=verbose)
    series = profile_series(df)
    for result in (check_history_eligibility(df), check_missing_data_eligibility(df),
                   check_consecutive_missing_eligibility(df)):
        series = series.merge(result, on=KEYS, how="left")
    products = classify_product(df, cutoff_date)
    series = series.merge(products[["master_style_id", "product_age_at_cutoff_weeks", "product_classification",
                                    "product_classification_eligibility"]], on="master_style_id", how="left")
    series = series.merge(check_zero_sales_eligibility(df), on=KEYS, how="left")
    series = determine_forecastability(series)
    series = series[SERIES_OUTPUT_COLUMNS].sort_values(["store_id", "master_style_id"]).reset_index(drop=True)
    return series, products, df


# =============================================================================
# 6. OUTPUT AND SUMMARY
# =============================================================================
def save_outputs(series, products, output_dir=OUTPUT_DIR):
    """Write the four CSV files. The original dataset is never touched."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rounded = series.round({"missing_pct": 2, "zero_sales_pct": 2, "avg_weekly_sales": 2,
                            "std_weekly_sales": 2, "coefficient_of_variation": 3})
    rounded.to_csv(output_dir / "series_eligibility.csv", index=False)
    products[["master_style_id", "master_style_name", "launch_date", "product_age_at_cutoff_weeks",
              "product_classification"]].to_csv(output_dir / "product_classification.csv", index=False)
    for status, name in [(ELIGIBLE, "eligible_series.csv"), (NOT_ELIGIBLE, "not_eligible_series.csv")]:
        rounded[rounded["forecastability_status"] == status].to_csv(output_dir / name, index=False)
    print(f"\nSaved 4 files to {output_dir}")


def print_summary(df, series, products, cutoff_date):
    print("\n" + "=" * 78)
    print(f"ELIGIBILITY SUMMARY  (cutoff {pd.Timestamp(cutoff_date):%Y-%m-%d})")
    print("=" * 78)
    print(f"Total records     : {len(df):,}")
    print(f"Total stores      : {df.store_id.nunique()}")
    print(f"Total master styles: {df.master_style_id.nunique()}")
    print(f"Total time series : {len(series)}")
    print("\nHistorical duration distribution (series per history length):")
    print(series["history_weeks"].value_counts().sort_index(ascending=False)
          .rename_axis("history_weeks").rename("series").to_frame().T.to_string())
    print(f"\nSeries with more than {MIN_HISTORY_WEEKS} weeks of history : {(series.history_weeks > MIN_HISTORY_WEEKS).sum()}")
    print(f"Series with {MIN_HISTORY_WEEKS} weeks or less of history   : {(series.history_weeks <= MIN_HISTORY_WEEKS).sum()}")
    print(f"Series with missing sales observations   : {(series.missing_weeks > 0).sum()}")
    print("\nProduct classification (master styles; labels only, not forecastability statuses):")
    print(products["product_classification"].value_counts().to_string())
    print("\nFinal forecastability status (series):")
    print(series["forecastability_status"].value_counts().reindex([ELIGIBLE, NOT_ELIGIBLE]).fillna(0).astype(int).to_string())
    failed = series[CRITERIA_COLUMNS] == NOT_ELIGIBLE
    print("\nRejection reasons (a series can fail more than one criterion):")
    print(pd.DataFrame({"criterion": CRITERIA_COLUMNS, "series_failing": [int(failed[c].sum()) for c in CRITERIA_COLUMNS]})
          .to_string(index=False))
    print("Not Eligible series by number of failed criteria:",
          failed[failed.any(axis=1)].sum(axis=1).value_counts().sort_index().to_dict())
    print("\nExamples:")
    for status in [ELIGIBLE, NOT_ELIGIBLE]:
        sub = series[series["forecastability_status"] == status].head(3)
        print(f"\n  [{status}]")
        for r in sub.itertuples():
            print(f"   {r.series_id} | {r.master_style_name} @ {r.store_name} | history {r.history_weeks} wks | {r.eligibility_reason}")
    print("\nNote: passing these rules is preliminary technical eligibility only; training feasibility is checked "
          "separately and the model must still be validated by backtesting.")


# =============================================================================
# 7. BOUNDARY TESTS  (python main.py --test)
# =============================================================================
def _test_series(store, n_weeks, missing=(), dropped=(), zeros=(), stockouts=(), ineligible_first=0,
                 launch="2020-01-06", end="2026-12-28"):
    """Build one small synthetic series ending on `end`, used only for testing the rules."""
    weeks = pd.date_range(end=end, periods=n_weeks, freq="7D")
    rows = pd.DataFrame({
        "week_start_date": weeks, "store_id": store, "store_name": store, "division_name": "D",
        "department_name": "D", "class_name": "C", "subclass_name": "S", "master_style_id": "TEST",
        "master_style_name": "Test style", "launch_date": pd.Timestamp(launch),
        "eligibility_start_date": weeks[ineligible_first], "eligibility_end_date": pd.NaT,
        "product_eligible_flag": 1, "units_sold": 10.0, "stockout_flag": 0.0})
    rows.loc[list(zeros), "units_sold"] = 0.0
    rows.loc[list(stockouts), "stockout_flag"] = 1.0
    rows.loc[list(missing), "units_sold"] = np.nan
    if ineligible_first:
        rows.loc[:ineligible_first - 1, ["product_eligible_flag", "units_sold", "stockout_flag"]] = [0, np.nan, np.nan]
    return rows.drop(index=list(dropped))   # dropped = weekly records that are absent altogether


def run_boundary_tests():
    cases = {}   # store_id -> (rows, {column: expected value})
    for n, exp in [(78, NOT_ELIGIBLE), (79, ELIGIBLE)]:
        cases[f"hist_{n}"] = (_test_series(f"hist_{n}", n), {"history_eligibility": exp, "history_weeks": n})
    for k, exp in [(5, ELIGIBLE), (10, ELIGIBLE), (11, NOT_ELIGIBLE)]:                  # missing weeks out of 100
        idx = [5 + 8 * i for i in range(k)]                                   # spread out: no consecutive gaps
        cases[f"miss_{k}"] = (_test_series(f"miss_{k}", 100, missing=idx),
                              {"missing_data_eligibility": exp, "missing_weeks": k, "max_consecutive_missing_weeks": 1})
    for g, exp in [(3, ELIGIBLE), (4, ELIGIBLE), (5, NOT_ELIGIBLE)]:
        cases[f"gap_{g}"] = (_test_series(f"gap_{g}", 200, missing=range(50, 50 + g)),
                             {"consecutive_missing_eligibility": exp, "max_consecutive_missing_weeks": g})
    for k, exp in [(20, ELIGIBLE), (40, ELIGIBLE), (41, NOT_ELIGIBLE)]:               # zero weeks out of 100 in stock
        cases[f"zero_{k}"] = (_test_series(f"zero_{k}", 100, zeros=range(k)),
                              {"zero_sales_eligibility": exp, "genuine_zero_sales_weeks": k})
    cases["zero_in_stockout"] = (_test_series("zero_in_stockout", 100, zeros=range(30), stockouts=range(30)),
                                 {"genuine_zero_sales_weeks": 0, "in_stock_observed_weeks": 70})
    cases["no_in_stock"] = (_test_series("no_in_stock", 100, stockouts=range(100)),
                            {"zero_sales_eligibility": NOT_ELIGIBLE, "in_stock_observed_weeks": 0})
    cases["absent_rows"] = (_test_series("absent_rows", 100, dropped=[20, 21, 22]),
                            {"missing_weeks": 3, "expected_eligible_weeks": 100, "max_consecutive_missing_weeks": 3,
                             "consecutive_missing_eligibility": ELIGIBLE, "history_weeks": 100})
    cases["absent_rows_5"] = (_test_series("absent_rows_5", 100, dropped=[20, 21, 22, 23, 24]),
                              {"missing_weeks": 5, "max_consecutive_missing_weeks": 5,
                               "consecutive_missing_eligibility": NOT_ELIGIBLE})
    cases["ineligible_start"] = (_test_series("ineligible_start", 100, ineligible_first=10),
                                 {"expected_eligible_weeks": 90, "missing_weeks": 0})
    all_rows = pd.concat([c[0] for c in cases.values()], ignore_index=True)

    results = check_history_eligibility(all_rows)
    for part in (check_missing_data_eligibility(all_rows), check_consecutive_missing_eligibility(all_rows),
                 check_zero_sales_eligibility(all_rows)):
        results = results.merge(part, on=KEYS)
    results = results.set_index("store_id")
    failures = 0
    for name, (_, expected) in cases.items():
        for col, want in expected.items():
            got = results.loc[name, col]
            ok = (got == want)
            failures += 0 if ok else 1
            print(f"  {'PASS' if ok else 'FAIL'}  {name:18s} {col:34s} expected={want!s:13s} got={got!s}")

    # Product age: classification labels AND eligibility (25 / 26 / 51 / 52 weeks old, missing and future launch dates)
    cutoff = pd.Timestamp("2026-12-28")
    launches = {25: cutoff - pd.Timedelta(weeks=25), 26: cutoff - pd.Timedelta(weeks=26),
                51: cutoff - pd.Timedelta(weeks=51), 52: cutoff - pd.Timedelta(weeks=52)}
    expected_class = {25: ("New Product", NOT_ELIGIBLE), 26: ("Recently Established Product", NOT_ELIGIBLE),
                      51: ("Recently Established Product", NOT_ELIGIBLE), 52: ("Established Product", ELIGIBLE)}
    prod_rows = []
    for age, d in launches.items():
        r = _test_series(f"age_{age}", 3, launch=d)
        r["master_style_id"] = f"AGE{age}"
        prod_rows.append(r)
    for label, d in [("NOLAUNCH", pd.NaT), ("FUTURE", cutoff + pd.Timedelta(weeks=3))]:
        r = _test_series(label, 3)
        r["master_style_id"] = label
        r["launch_date"] = d
        prod_rows.append(r)
    prod = classify_product(pd.concat(prod_rows, ignore_index=True), cutoff).set_index("master_style_id")
    checks = [(f"AGE{a}", *expected_class[a]) for a in launches] + [
        ("NOLAUNCH", "Unknown Launch Date", NOT_ELIGIBLE), ("FUTURE", "Not Yet Launched", NOT_ELIGIBLE)]
    for sid_, want_cls, want_elig in checks:
        for col, want in (("product_classification", want_cls), ("product_classification_eligibility", want_elig)):
            got = prod.loc[sid_, col]
            ok = got == want
            failures += 0 if ok else 1
            print(f"  {'PASS' if ok else 'FAIL'}  {sid_:18s} {col:34s} expected={want:13s} got={got}")

    failures += _run_end_to_end_tests(cutoff)
    if failures:
        raise SystemExit(f"{failures} boundary test(s) FAILED")
    print("\nAll boundary tests passed.")


def _run_end_to_end_tests(cutoff):
    """Full pipeline (compute_eligibility) on synthetic series: final status, all rejection reasons, undefined metrics."""
    print("\n  End-to-end (final status and reasons):")
    cases = {}      # name -> (rows, expected status, [text that must appear in the reason])

    def add(name, rows, status, reason_has=()):
        rows = rows.copy()
        rows["master_style_id"] = name
        rows["master_style_name"] = name
        cases[name] = (rows, status, list(reason_has))

    add("all_pass", _test_series("S", 100), ELIGIBLE, ["All five criteria passed"])
    # every criterion exactly at its limit AT THE SAME TIME: history 100 (> 78), 10/100 missing incl. a 4-week gap,
    # 36 zeros out of 90 observed in-stock weeks (= 40.0 %), product age exactly 52 weeks
    add("all_at_limits", _test_series("S", 100, missing=[20, 21, 22, 23, 40, 48, 56, 64, 72, 80],
                                      zeros=list(range(0, 20)) + list(range(24, 40)),
                                      launch=cutoff - pd.Timedelta(weeks=52)), ELIGIBLE)
    add("fail_history_78", _test_series("S", 78), NOT_ELIGIBLE, ["historical duration of 78 weeks"])
    add("fail_missing_11pct", _test_series("S", 100, missing=[5 + 8 * i for i in range(11)]), NOT_ELIGIBLE,
        ["missing data of 11.0%"])
    add("fail_gap_5", _test_series("S", 200, missing=range(50, 55)), NOT_ELIGIBLE, ["longest missing gap of 5 weeks"])
    add("fail_zero_41pct", _test_series("S", 100, zeros=range(41)), NOT_ELIGIBLE, ["genuine zero sales of 41.0%"])
    add("fail_age_51", _test_series("S", 100, launch=cutoff - pd.Timedelta(weeks=51)), NOT_ELIGIBLE,
        ["recently established product (51 weeks old"])
    add("fail_age_25_new", _test_series("S", 100, launch=cutoff - pd.Timedelta(weeks=25)), NOT_ELIGIBLE,
        ["new product (25 weeks old"])
    # all five fail at once -> every reason must be recorded
    add("fail_all_five", _test_series("S", 60, missing=[10, 11, 12, 13, 14, 15, 30, 33, 36, 39, 42, 45],
                                      zeros=list(range(16, 22)) + list(range(46, 60)),     # 20 zeros / 48 in-stock weeks = 41.7 %
                                      launch=cutoff - pd.Timedelta(weeks=10)),
        NOT_ELIGIBLE, ["historical duration of 60 weeks", "missing data of 20.0%", "longest missing gap of 6 weeks",
                       "new product (10 weeks old", "genuine zero sales of"])
    # undefined metrics: no weeks the product was on sale -> missing % and zero % cannot be computed
    none_on_sale = _test_series("S", 100)
    none_on_sale[["product_eligible_flag", "units_sold", "stockout_flag"]] = [0, np.nan, np.nan]
    none_on_sale["eligibility_start_date"] = pd.Timestamp("2030-01-07")
    add("undefined_metrics", none_on_sale, NOT_ELIGIBLE, ["missing data cannot be measured", "zero sales cannot be measured"])
    add("all_in_stockout", _test_series("S", 100, stockouts=range(100)), NOT_ELIGIBLE, ["zero sales cannot be measured"])

    all_rows = pd.concat([c[0] for c in cases.values()], ignore_index=True)
    series, _, _ = compute_eligibility(all_rows, cutoff, verbose=False)
    series = series.set_index("master_style_id")
    failures = 0
    for name, (_, want_status, needles) in cases.items():
        r = series.loc[name]
        ok = r["forecastability_status"] == want_status and all(n in r["eligibility_reason"] for n in needles)
        failures += 0 if ok else 1
        print(f"  {'PASS' if ok else 'FAIL'}  {name:18s} status={r['forecastability_status']:12s} {r['eligibility_reason'][:100]}")
    only_two = set(series["forecastability_status"]) <= {ELIGIBLE, NOT_ELIGIBLE}
    no_cond = not series.astype(str).apply(lambda c: c.str.contains("Conditional")).any().any()
    for label, ok in [("only Eligible / Not Eligible statuses exist", only_two), ("no 'Conditional' text anywhere", no_cond)]:
        failures += 0 if ok else 1
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    return failures


# =============================================================================
# 8. MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Product classification and forecastability criteria")
    parser.add_argument("--cutoff", default=CUTOFF_DATE, help="analysis cutoff date (YYYY-MM-DD)")
    parser.add_argument("--data", default=str(DATA_PATH), help="path to the weekly sales CSV")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help="where to write the result CSVs")
    parser.add_argument("--test", action="store_true", help="run threshold boundary tests and exit")
    args = parser.parse_args()

    if args.test:
        print("Boundary tests:")
        run_boundary_tests()
        return

    df_all = load_data(args.data)                                         # 1. load + validate
    series, products, df = compute_eligibility(df_all, args.cutoff)       # 2-8. profile, criteria, final status
    save_outputs(series, products, args.output_dir)                       # 9. save
    print_summary(df, series, products, args.cutoff)                      # 10. summary


if __name__ == "__main__":
    main()
