"""
backtest_single_series.py - leakage-safe, single-origin LightGBM back-test + final forecast for ONE
Store x Master Style series (default: first Eligible complete-history series, ST01_MS001).

Official evaluation implementation (forecast.py is retired, kept for reference only).

Design (single forecast origin, ~12 months lead time, 13-week target season)
  Training history : 2024-01-08 .. 2025-09-29   (model sees only data up to the origin)
  Lead-time gap    : 2025-10-06 .. 2026-09-28   (52 weeks, NEVER used: no labels, no features)
  Validation season: 2026-10-05 .. 2026-12-28   (13 weeks = origin + 53 .. 65 weeks)
  Final model      : same code, origin 2026-12-28 -> forecast 2028-01-03 .. 2028-03-27

Stages (one function each)
  1 prepare_training_data      split raw data at the origin FIRST, label pre-launch / missing / observed
  2 create_training_features   direct multi-horizon rows; each row's features use only data <= target - h
  3 train_model                feasibility gate + conservative LightGBM
  4 predict                    13 predictions for the target season
  5 evaluate                   vs RAW actuals only (never imputed), seasonal WAPE primary
  6 compare_with_baselines     same origin, same weeks
  7 retrain_final              same procedure at the final origin
  8 forecast_future            13 future weekly forecasts (kept separate from back-test outputs)

Usage:  python backtest_single_series.py [--series-id ST01_MS001] [--skip-tests]
"""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import main as elig

# =============================================================================
# CONFIGURATION
# =============================================================================
BACKTEST_ORIGIN = pd.Timestamp("2025-09-29")     # last week whose actuals the back-test model may see
VAL_START = pd.Timestamp("2026-10-05")
VAL_END = pd.Timestamp("2026-12-28")
FINAL_ORIGIN = pd.Timestamp("2026-12-28")
HORIZONS = list(range(53, 66))                   # 53..65 weeks ahead = 12-month lead, 13-week season
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

# Training feasibility (all configurable; NOT the 52-target proposal, which would block complete-history series)
MIN_ORIGIN_HISTORY_WEEKS = 13      # a training row needs >= this many weeks of history at ITS origin
MIN_DISTINCT_TARGETS = 20          # fewer distinct training target weeks -> model is NOT trained
MIN_ROWS_PER_HORIZON = 10          # fewer usable rows for any single horizon -> model is NOT trained
EXPERIMENTAL_BELOW_TARGETS = 52    # trained, but labelled EXPERIMENTAL when below this many distinct targets

# Conservative LightGBM for a few hundred highly overlapping rows
LGB_PARAMS = dict(n_estimators=150, learning_rate=0.03, num_leaves=4, max_depth=3, min_child_samples=20,
                  reg_lambda=5.0, colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
                  random_state=42, n_jobs=1, verbose=-1)

# Feature documentation: name -> (calculation, availability at the forecast origin)
FEATURE_DOC = {
    "horizon": ("weeks between the feature origin and the target week (53..65)", "known by design"),
    "roll_mean_4": ("mean of observed sales in the 4 weeks ending at the origin / level scale", "origin or earlier"),
    "roll_mean_13": ("mean of observed sales in the 13 weeks ending at the origin / level scale", "origin or earlier"),
    "roll_mean_52": ("mean of observed sales in the 52 weeks ending at the origin / level scale", "origin or earlier"),
    "roll_std_13": ("std of observed sales in the 13 weeks ending at the origin / level scale", "origin or earlier"),
    "week_of_year": ("ISO week number of the TARGET week", "calendar, known in advance"),
    "month": ("month of the TARGET week", "calendar, known in advance"),
    "quarter": ("quarter of the TARGET week", "calendar, known in advance"),
    "product_age_weeks": ("(target week - launch_date) in weeks", "launch date is a known product attribute"),
}
FEATURE_DOC["holiday_flag"] = ("1 if the TARGET week contains one of the 11 holidays, else 0",
                               "holiday dates follow fixed calendar rules, known years ahead")
FEATURE_DOC["holiday_code"] = ("which holiday (1..11, 0 = none) falls in the TARGET week",
                               "holiday dates follow fixed calendar rules, known years ahead")
FEATURES_HOLIDAY = list(FEATURE_DOC)
FEATURES_BASE = [f for f in FEATURE_DOC if not f.startswith("holiday")]
MODEL_FEATURES = FEATURES_HOLIDAY                 # default feature set (holiday-aware)
SCALED = ["roll_mean_4", "roll_mean_13", "roll_mean_52", "roll_std_13"]
# 'level scale' = max(roll_mean_52 at the origin, 1). The target is modelled as sales / scale, so the model
# learns seasonality shape relative to the series level. Scale also uses origin-or-earlier data only.
# NOT used: lag features, same-week promotions/markdowns/price/revenue/inventory/stockouts/events, plan.


# =============================================================================
# HOLIDAY CALENDAR (rule based, so it also covers 2028; validated against the CSV in the tests)
# =============================================================================
HOLIDAY_NAMES = ["Valentine's Day", "Presidents' Day", "Mother's Day", "Memorial Day", "Father's Day",
                 "Independence Day", "Labor Day", "Thanksgiving / Black Friday", "Cyber Monday", "Christmas",
                 "New Year's Day"]


def _nth_weekday(year, month, weekday, n):
    """n-th (1..4) or last (n=-1) given weekday (Mon=0) of a month."""
    first = pd.Timestamp(year=year, month=month, day=1)
    if n > 0:
        return first + pd.Timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = first + pd.offsets.MonthEnd(0)
    return last - pd.Timedelta(days=(last.weekday() - weekday) % 7)


def holiday_dates(year):
    thanks = _nth_weekday(year, 11, 3, 4)
    return {"Valentine's Day": pd.Timestamp(year=year, month=2, day=14),
            "Presidents' Day": _nth_weekday(year, 2, 0, 3), "Mother's Day": _nth_weekday(year, 5, 6, 2),
            "Memorial Day": _nth_weekday(year, 5, 0, -1), "Father's Day": _nth_weekday(year, 6, 6, 3),
            "Independence Day": pd.Timestamp(year=year, month=7, day=4), "Labor Day": _nth_weekday(year, 9, 0, 1),
            "Thanksgiving / Black Friday": thanks, "Cyber Monday": thanks + pd.Timedelta(days=4),
            "Christmas": pd.Timestamp(year=year, month=12, day=25),
            "New Year's Day": pd.Timestamp(year=year, month=1, day=1)}


def build_holiday_calendar(years=range(2023, 2031)):
    """week_start (Monday) -> (holiday_flag, holiday_code). A holiday belongs to the week that contains it."""
    cal = {}
    for y in years:
        for name, d in holiday_dates(y).items():
            cal.setdefault(d - pd.Timedelta(days=d.weekday()), (1, HOLIDAY_NAMES.index(name) + 1))
    return cal


HOLIDAY_BY_WEEK = build_holiday_calendar()


# =============================================================================
# STAGE 1 - prepare training data at the forecast origin
# =============================================================================
def prepare_training_data(df, series_id, origin):
    """
    Split FIRST: keep only rows with week_start_date <= origin, then build the weekly frame.
    status: 'pre_launch' (before launch_date), 'missing' (on sale but no sales value), 'observed' (incl. real zeros).
    Missing weeks stay NaN: no interpolation, no zero-fill. y_model = sales only where status == 'observed'.
    """
    store, style = series_id.split("_", 1)
    s = df[(df.store_id == store) & (df.master_style_id == style)].sort_values("week_start_date")
    visible = s[s.week_start_date <= origin]                                   # <- split before any processing
    if visible.empty:
        raise ValueError(f"{series_id}: no data on or before {origin:%Y-%m-%d}")
    launch = visible["launch_date"].iloc[0]
    weeks = pd.date_range(visible.week_start_date.min(), origin, freq="7D")
    y_raw = visible.set_index("week_start_date")["units_sold"].reindex(weeks)
    status = pd.Series(np.where(weeks < launch, "pre_launch", np.where(y_raw.isna(), "missing", "observed")),
                       index=weeks)
    y = y_raw.where(status == "observed")
    frame = pd.DataFrame({"y_raw": y_raw, "status": status, "y": y})
    return {"series_id": series_id, "origin": origin, "launch": launch, "frame": frame}


# =============================================================================
# STAGE 2 - leakage-safe features
# =============================================================================
def create_features(y_hist, target_week, launch, h):
    """Features for ONE (target week, horizon). y_hist must end at the feature origin (target - h weeks)."""
    return {"horizon": h,
            "roll_mean_4": y_hist.iloc[-4:].mean(), "roll_mean_13": y_hist.iloc[-13:].mean(),
            "roll_mean_52": y_hist.iloc[-52:].mean(), "roll_std_13": y_hist.iloc[-13:].std(),
            "week_of_year": int(target_week.isocalendar().week), "month": target_week.month,
            "quarter": target_week.quarter, "product_age_weeks": (target_week - launch).days // 7,
            "holiday_flag": HOLIDAY_BY_WEEK.get(target_week, (0, 0))[0],
            "holiday_code": HOLIDAY_BY_WEEK.get(target_week, (0, 0))[1]}


def create_training_features(prep):
    """
    Direct multi-horizon training rows. For target week t (label known, t <= origin) and horizon h in 53..65,
    the features use only y up to week t-h. Rows whose feature origin has < MIN_ORIGIN_HISTORY_WEEKS of
    history are dropped. Note: the rows of one target week (13 horizons) are NOT independent observations.
    """
    y = prep["frame"]["y"]
    rows = []
    for h in HORIZONS:
        for t in range(len(y)):
            o = t - h
            if o < MIN_ORIGIN_HISTORY_WEEKS - 1 or np.isnan(y.iloc[t]):
                continue
            feats = create_features(y.iloc[:o + 1], y.index[t], prep["launch"], h)
            rows.append({"series_id": prep["series_id"], "model_origin": prep["origin"],
                         "feature_cutoff_week": y.index[o], "target_week": y.index[t],
                         **feats, "label_units": y.iloc[t]})
    return pd.DataFrame(rows)


def create_forecast_features(prep):
    """Features for the 13 target weeks, all built from data up to the origin only."""
    y, origin = prep["frame"]["y"], prep["origin"]
    rows = []
    for h in HORIZONS:
        target = origin + pd.Timedelta(weeks=h)
        rows.append({"series_id": prep["series_id"], "model_origin": origin, "feature_cutoff_week": origin,
                     "target_week": target, **create_features(y, target, prep["launch"], h)})
    return pd.DataFrame(rows)


def to_model_matrix(feat, features=None):
    """Divide level-type features by the origin level scale; return X and the scale."""
    scale = feat["roll_mean_52"].fillna(1.0).clip(lower=1.0)
    X = feat[features or MODEL_FEATURES].copy()
    X[SCALED] = X[SCALED].div(scale, axis=0)
    return X, scale


# =============================================================================
# STAGE 3 - feasibility gate + training
# =============================================================================
def assess_feasibility(prep, train):
    f = prep["frame"]
    obs_targets = f.index[(f["status"] == "observed")]
    unrestricted = int(sum(1 for t in range(len(f)) if f["status"].iloc[t] == "observed" and t - min(HORIZONS) >= 0))
    per_h = train.groupby("horizon").size().reindex(HORIZONS, fill_value=0) if len(train) else \
        pd.Series(0, index=HORIZONS)
    distinct = int(train["target_week"].nunique()) if len(train) else 0
    if len(train) == 0 or distinct < MIN_DISTINCT_TARGETS or per_h.min() < MIN_ROWS_PER_HORIZON:
        status = "BLOCKED"
    elif distinct < EXPERIMENTAL_BELOW_TARGETS:
        status = "EXPERIMENTAL"
    else:
        status = "STANDARD"
    return {"series_id": prep["series_id"], "model_origin": prep["origin"].date(),
            "history_weeks_at_origin": len(f), "observed_weeks": int((f["status"] == "observed").sum()),
            "missing_weeks": int((f["status"] == "missing").sum()),
            "pre_launch_weeks": int((f["status"] == "pre_launch").sum()),
            "distinct_targets_unrestricted(>=53 wks of history)": unrestricted,
            "min_origin_history_weeks": MIN_ORIGIN_HISTORY_WEEKS, "distinct_training_targets": distinct,
            "training_rows_expanded": len(train), "min_rows_any_horizon": int(per_h.min()),
            "max_rows_any_horizon": int(per_h.max()), "thresholds": f"targets>={MIN_DISTINCT_TARGETS}, rows/horizon>={MIN_ROWS_PER_HORIZON}",
            "status": status}, per_h


def train_model(train, feas, features=None):
    """Fit one LightGBM unless the feasibility gate blocks training."""
    if feas["status"] == "BLOCKED":
        return None
    X, scale = to_model_matrix(train, features)
    return lgb.LGBMRegressor(**LGB_PARAMS).fit(X, train["label_units"] / scale)


# =============================================================================
# STAGE 4 - predictions
# =============================================================================
def predict(model, fut, features=None):
    X, scale = to_model_matrix(fut, features)
    out = fut[["series_id", "model_origin", "target_week", "horizon"]].copy()
    out["lightgbm"] = np.clip(model.predict(X) * scale.values, 0, None)
    return out


def baseline_forecasts(prep, fut):
    """
    Baselines using only data up to the origin.
      seasonal_naive_104: sales of the same week two years before the target (the latest same-season data
                          that exists at a 53-65 week lead). If that week is missing/unavailable -> 52-week mean
                          (counted in baseline_fallback_weeks).
      mean_52           : mean of observed sales in the last 52 weeks at the origin (no seasonality).
    """
    y, origin = prep["frame"]["y"], prep["origin"]
    mean52 = y.iloc[-52:].mean()
    out = fut[["target_week"]].copy()
    ref_week = out["target_week"] - pd.Timedelta(weeks=104)
    assert (ref_week <= origin).all(), "baseline reference week would be after the origin"
    seasonal = ref_week.map(y.to_dict())            # NaN if outside the history or missing
    out["baseline_seasonal_naive_104"] = seasonal.fillna(mean52).values
    out["baseline_fallback_used"] = seasonal.isna().values
    out["baseline_mean_52"] = mean52
    return out


# =============================================================================
# STAGE 5 - evaluation on RAW actuals
# =============================================================================
def load_validation_actuals(df, series_id, targets):
    """Raw actual sales for the target weeks from the ORIGINAL data (NaN stays NaN; nothing imputed)."""
    store, style = series_id.split("_", 1)
    s = df[(df.store_id == store) & (df.master_style_id == style)].set_index("week_start_date")
    raw = s["units_sold"].reindex(pd.DatetimeIndex(targets))
    in_data = pd.DatetimeIndex(targets).isin(s.index)
    status = np.where(raw.notna(), "observed", np.where(in_data, "missing", "no_record"))
    return pd.DataFrame({"target_week": pd.DatetimeIndex(targets), "actual_units": raw.values,
                         "actual_status": status})


def evaluate(actual, pred):
    """
    Metrics on weeks with a genuine observed actual. Seasonal WAPE (primary) = |sum A - sum F| / sum A over the
    13-week season; it is labelled FULL_SEASON only when all 13 actuals exist, otherwise PARTIAL_SEASON.
    """
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    ok = ~np.isnan(a) & ~np.isnan(p)
    n_obs, n_total = int(ok.sum()), len(a)
    base = {"scope": "FULL_SEASON" if n_obs == n_total else "PARTIAL_SEASON", "weeks_evaluated": n_obs,
            "weeks_in_season": n_total, "coverage_%": 100 * n_obs / n_total, "missing_weeks": n_total - n_obs}
    if n_obs == 0:
        return {**base, **{k: np.nan for k in ["seasonal_WAPE_%", "weekly_WAPE_%", "MAPE_%", "MAE", "RMSE", "bias_%",
                                                "actual_season_total", "forecast_season_total", "mape_zero_actual_weeks"]}}
    a, p = a[ok], p[ok]
    err = p - a
    den = a.sum()
    pos = a > 0
    return {**base,
            "seasonal_WAPE_%": 100 * abs(err.sum()) / den if den > 0 else np.nan,
            "weekly_WAPE_%": 100 * np.abs(err).sum() / den if den > 0 else np.nan,
            "MAPE_%": 100 * np.mean(np.abs(err[pos]) / a[pos]) if pos.any() else np.nan,
            "MAE": np.abs(err).mean(), "RMSE": float(np.sqrt((err ** 2).mean())),
            "bias_%": 100 * err.sum() / den if den > 0 else np.nan,
            "actual_season_total": a.sum(), "forecast_season_total": p.sum(),
            "mape_zero_actual_weeks": int((~pos).sum())}


# =============================================================================
# STAGE 6 - baseline comparison; STAGES 7-8 - final model and future forecast
# =============================================================================
def compare_with_baselines(pred_table):
    rows = []
    for model in ("lightgbm", "baseline_seasonal_naive_104", "baseline_mean_52"):
        rows.append({"model": model, **evaluate(pred_table["actual_units"], pred_table[model])})
    m = pd.DataFrame(rows)
    ref = m.loc[m.model == "baseline_seasonal_naive_104", "seasonal_WAPE_%"].iloc[0]
    m["seasonal_WAPE_vs_seasonal_naive_pp"] = m["seasonal_WAPE_%"] - ref
    best = m.loc[m["seasonal_WAPE_%"].idxmin(), "model"]
    m["best_on_seasonal_WAPE"] = m["model"] == best
    return m


def run_backtest(df, series_id, features=None):
    """Stages 1-6 at the back-test origin. Works on any dataframe (used again by the leakage tests)."""
    prep = prepare_training_data(df, series_id, BACKTEST_ORIGIN)
    train = create_training_features(prep)
    feas, per_h = assess_feasibility(prep, train)
    model = train_model(train, feas, features)
    fut = create_forecast_features(prep)
    targets_ok = (fut["target_week"].min() == VAL_START) and (fut["target_week"].max() == VAL_END)
    out = {"prep": prep, "train": train, "feas": feas, "per_horizon": per_h, "model": model, "fut": fut,
           "targets_match_validation_season": targets_ok, "features": features or MODEL_FEATURES}
    if model is not None:
        pred = predict(model, fut, features)
        base = baseline_forecasts(prep, fut)
        val = load_validation_actuals(df, series_id, fut["target_week"])
        table = pred.merge(base, on="target_week").merge(val, on="target_week")
        out.update({"pred": pred, "table": table, "validation": val, "metrics": compare_with_baselines(table)})
    return out


def retrain_final(df, series_id, features=None):
    """Stage 7: same procedure, trained on everything up to the final origin."""
    prep = prepare_training_data(df, series_id, FINAL_ORIGIN)
    train = create_training_features(prep)
    feas, per_h = assess_feasibility(prep, train)
    return {"prep": prep, "train": train, "feas": feas, "per_horizon": per_h,
            "model": train_model(train, feas, features), "features": features or MODEL_FEATURES}


def forecast_future(final, series_id):
    """Stage 8: 13 weekly forecasts for Jan-Mar 2028. No actuals exist, so nothing is evaluated here."""
    fut = create_forecast_features(final["prep"])
    out = predict(final["model"], fut, final["features"]).merge(baseline_forecasts(final["prep"], fut), on="target_week")
    out["model_status"] = final["feas"]["status"]
    return out


def feature_importance(model, stage, features=None):
    imp = pd.DataFrame({"stage": stage, "feature": features or MODEL_FEATURES,
                        "gain": model.booster_.feature_importance("gain"),
                        "split_count": model.booster_.feature_importance("split")})
    imp["gain_share_%"] = 100 * imp["gain"] / imp["gain"].sum() if imp["gain"].sum() > 0 else 0.0
    return imp.sort_values("gain", ascending=False)


# =============================================================================
# LEAKAGE TESTS
# =============================================================================
def _corrupt_after(df, origin, seed=7):
    """Overwrite every numeric business column after the origin with garbage (and flip some NULLs)."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    cols = ["units_sold", "sales_revenue", "opening_inventory", "received_inventory", "closing_inventory",
            "stockout_flag", "stockout_days", "availability_pct", "promotion_flag", "markdown_flag",
            "discount_pct", "planned_sales_units", "selling_price"]
    m = d["week_start_date"] > origin
    for c in cols:
        d[c] = d[c].astype(float)
        d.loc[m, c] = rng.uniform(0, 5000, m.sum())
    return d


def run_leakage_tests(df, series_id, base):
    res = []

    def add(name, ok, detail=""):
        res.append({"test": name, "result": "PASS" if ok else "FAIL", "detail": detail})

    train, origin = base["train"], BACKTEST_ORIGIN
    # 1-2. label dates
    add("No training label after the forecast cutoff", train["target_week"].max() <= origin,
        f"latest training label week {train['target_week'].max():%Y-%m-%d} <= origin {origin:%Y-%m-%d}")
    val_targets = set(base["fut"]["target_week"])
    overlap = val_targets & set(train["target_week"])
    add("Training and validation target dates do not overlap", len(overlap) == 0,
        f"{len(overlap)} overlapping weeks; first validation week {min(val_targets):%Y-%m-%d} vs last training "
        f"label {train['target_week'].max():%Y-%m-%d}")
    add("Every training row's features end at least 53 weeks before its label",
        bool(((train["target_week"] - train["feature_cutoff_week"]).dt.days // 7 == train["horizon"]).all()
             and (train["horizon"] >= 53).all()), f"min horizon {int(train['horizon'].min())}")
    add("Lead-time gap weeks (2025-10-06..2026-09-28) never appear as training labels or feature cutoffs",
        not ((train["target_week"] > origin).any() or (train["feature_cutoff_week"] > origin).any()), "")

    # 3. corrupting everything after the origin must change nothing
    corrupted = _corrupt_after(df, origin)
    alt = run_backtest(corrupted, series_id)
    same_train = base["train"].equals(alt["train"])
    same_pred = np.allclose(base["pred"]["lightgbm"], alt["pred"]["lightgbm"], rtol=0, atol=0)
    same_imp = np.allclose(base["model"].booster_.feature_importance("gain"),
                           alt["model"].booster_.feature_importance("gain"), rtol=0, atol=0)
    same_base = np.allclose(base["table"]["baseline_seasonal_naive_104"], alt["table"]["baseline_seasonal_naive_104"])
    add("Changing ALL post-origin actuals/inventory/promo/plan data leaves training features unchanged", same_train)
    add("... leaves the trained model unchanged (feature gains identical)", same_imp)
    add("... leaves validation predictions unchanged (exact)", same_pred)
    add("... leaves baseline forecasts unchanged", same_base)
    add("... but validation ACTUALS do change (test really corrupted them)",
        not np.allclose(alt["validation"]["actual_units"].fillna(-1), base["validation"]["actual_units"].fillna(-1)))

    # 4. per-row feature-availability: recompute rows with everything after the feature cutoff destroyed
    y = base["prep"]["frame"]["y"]
    ok_rows = True
    for _, r in train.sample(min(30, len(train)), random_state=1).iterrows():
        y2 = y.copy()
        y2[y2.index > r["feature_cutoff_week"]] = 1e6
        hist = y2[y2.index <= r["feature_cutoff_week"]]
        f = create_features(hist, r["target_week"], base["prep"]["launch"], int(r["horizon"]))
        ok_rows &= all(np.isclose(f[k], r[k], equal_nan=True) for k in FEATURES_HOLIDAY)
    add("Sampled training rows recompute identically when everything after their own feature cutoff is destroyed",
        bool(ok_rows), "30 random rows")

    # 5. missing-data treatment: not interpolated, not zero-filled, unaffected by post-origin data
    store, style = series_id.split("_", 1)
    miss_weeks = pd.date_range(end=origin, periods=3, freq="7D")
    d1 = df.copy()
    sel = (d1.store_id == store) & (d1.master_style_id == style) & d1.week_start_date.isin(miss_weeks)
    d1.loc[sel, "units_sold"] = np.nan
    d2 = _corrupt_after(d1, origin, seed=11)
    p1, p2 = prepare_training_data(d1, series_id, origin), prepare_training_data(d2, series_id, origin)
    f1 = p1["frame"]
    add("Missing weeks at the origin stay NaN (no interpolation, no zero-fill) and are labelled 'missing'",
        bool(f1.loc[miss_weeks, "y"].isna().all() and (f1.loc[miss_weeks, "status"] == "missing").all()),
        f"{len(miss_weeks)} injected missing weeks")
    add("Missing-data treatment does not depend on post-origin observations", f1.equals(p2["frame"]))
    t1, t2 = create_training_features(p1), create_training_features(p2)
    add("Features built around missing weeks are identical regardless of post-origin data", t1.equals(t2))

    # 6. validation actuals unimputed
    d3 = df.copy()
    sel = (d3.store_id == store) & (d3.master_style_id == style) & (d3.week_start_date == pd.Timestamp("2026-11-09"))
    d3.loc[sel, "units_sold"] = np.nan
    v3 = load_validation_actuals(d3, series_id, base["fut"]["target_week"])
    tbl = base["table"].drop(columns=["actual_units", "actual_status"]).merge(v3, on="target_week")
    m3 = evaluate(tbl["actual_units"], tbl["lightgbm"])
    add("Validation actuals remain unimputed (a missing validation week stays NaN)",
        int(v3["actual_units"].isna().sum()) == 1 and (v3.loc[v3.target_week == "2026-11-09", "actual_status"] == "missing").all())
    add("Incomplete validation season is reported as PARTIAL_SEASON with 12/13 coverage",
        m3["scope"] == "PARTIAL_SEASON" and m3["weeks_evaluated"] == 12, f"coverage {m3['coverage_%']:.1f}%")

    # 6b. holiday calendar
    hol_csv = df[df.holiday_flag == 1].drop_duplicates("week_start_date").set_index("week_start_date")["holiday_name"]
    rng_weeks = pd.date_range("2024-01-08", "2026-12-28", freq="7D")
    cal_names = {w: HOLIDAY_NAMES[HOLIDAY_BY_WEEK[w][1] - 1] for w in rng_weeks if w in HOLIDAY_BY_WEEK}
    add("Rule-based holiday calendar equals the CSV holiday_name for all 33 holiday weeks (2024-2026), no extras",
        cal_names == hol_csv.to_dict(), f"{len(cal_names)} weeks calendar vs {len(hol_csv)} in CSV")
    f28 = {w: HOLIDAY_NAMES[HOLIDAY_BY_WEEK[w][1] - 1] for w in pd.date_range("2028-01-03", "2028-03-27", freq="7D")
           if w in HOLIDAY_BY_WEEK}
    add("2028 target weeks carry Valentine's Day (2028-02-14) and Presidents' Day (2028-02-21)",
        f28 == {pd.Timestamp("2028-02-14"): "Valentine's Day", pd.Timestamp("2028-02-21"): "Presidents' Day"}, str(f28))

    # 7. counts
    add("Exactly 13 validation forecasts", len(base["pred"]) == 13 and base["pred"]["lightgbm"].notna().all())
    add("Validation weeks are 2026-10-05 .. 2026-12-28", base["targets_match_validation_season"])

    # 8. metric correctness on a hand-checkable example
    m = evaluate([10, 0, 20], [12, 1, 15])
    exp = {"weekly_WAPE_%": 100 * 8 / 30, "seasonal_WAPE_%": 100 * 2 / 30, "MAPE_%": 100 * (0.2 + 0.25) / 2,
           "MAE": 8 / 3, "RMSE": float(np.sqrt(30 / 3)), "bias_%": 100 * -2 / 30}
    add("Metrics match hand calculation (WAPE, seasonal WAPE, MAPE excl. zero, MAE, RMSE, bias)",
        all(np.isclose(m[k], v) for k, v in exp.items()), f"{ {k: round(m[k], 3) for k in exp} }")
    z = evaluate([0, 0, 0], [1, 1, 1])
    add("Zero actual denominator gives NaN (no division error)",
        np.isnan(z["seasonal_WAPE_%"]) and np.isnan(z["weekly_WAPE_%"]) and np.isnan(z["MAPE_%"]))
    return pd.DataFrame(res)


def round_numeric(frame, n):
    """Round only the numeric columns (dates are left alone)."""
    out = frame.copy()
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(n)
    return out


def run_final_tests(final, future):
    res = [{"test": "Exactly 13 future forecasts, 2028-01-03 .. 2028-03-27",
            "result": "PASS" if len(future) == 13 and future.target_week.min() == pd.Timestamp("2028-01-03")
            and future.target_week.max() == pd.Timestamp("2028-03-27") else "FAIL", "detail": ""},
           {"test": "No final training label after the final origin",
            "result": "PASS" if final["train"]["target_week"].max() <= FINAL_ORIGIN else "FAIL", "detail": ""}]
    return pd.DataFrame(res)



# =============================================================================
# MASTER-STYLE MODE: every store of one master style, with pooled WAPE
# =============================================================================
def run_style(df, style):
    """Run the corrected workflow for all stores of one master style; return per-store and pooled results."""
    stores = sorted(df.loc[df.master_style_id == style, "store_id"].unique())
    if not stores:
        raise SystemExit(f"Unknown master style '{style}'. Use an ID from MS001 to MS048.")
    status, _, _ = elig.compute_eligibility(df, BACKTEST_ORIGIN, verbose=False)
    pred_rows, fut_rows, summary = [], [], []
    for store in stores:
        sid = f"{store}_{style}"
        bt = run_backtest(df, sid) if (status.series_id == sid).any() else {"model": None, "feas": {"status": "NO DATA AT ORIGIN"}}
        fin = None
        try:
            fin = retrain_final(df, sid)
        except ValueError:
            pass
        row = {"series_id": sid, "backtest_status": bt["feas"]["status"] if "feas" in bt else "n/a",
               "final_status": fin["feas"]["status"] if fin else "n/a"}
        if bt.get("model") is not None:
            t = bt["table"].copy()
            pred_rows.append(t)
            m = bt["metrics"].set_index("model")
            for name in ("lightgbm", "baseline_seasonal_naive_104"):
                row[f"{name}_seasonal_WAPE_%"] = m.loc[name, "seasonal_WAPE_%"]
                row[f"{name}_weekly_WAPE_%"] = m.loc[name, "weekly_WAPE_%"]
            row["scope"] = m.loc["lightgbm", "scope"]
        if fin is not None and fin["model"] is not None:
            f = forecast_future(fin, sid)
            fut_rows.append(f)
            row["forecast_2028Q1_lightgbm_total"] = f["lightgbm"].sum()
            row["forecast_2028Q1_baseline_total"] = f["baseline_seasonal_naive_104"].sum()
        summary.append(row)
    return (pd.DataFrame(summary), pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame(),
            pd.concat(fut_rows, ignore_index=True) if fut_rows else pd.DataFrame())


def pooled_wape(preds):
    """Pooled WAPE across the stores of a style. Seasonal: sum of |store season total error| / sum of actual totals
    (stores with all 13 actuals only). Weekly: sum of |weekly error| / sum of actuals (all observed weeks)."""
    rows = []
    for model in ("lightgbm", "baseline_seasonal_naive_104", "baseline_mean_52"):
        ok = preds.dropna(subset=["actual_units"])
        full = ok.groupby("series_id").filter(lambda g: len(g) == 13)
        tot = full.groupby("series_id")[["actual_units", model]].sum()
        rows.append({"model": model, "stores_in_seasonal_WAPE": tot.shape[0],
                     "seasonal_WAPE_%": 100 * (tot[model] - tot["actual_units"]).abs().sum() / tot["actual_units"].sum()
                     if len(tot) else np.nan,
                     "weekly_WAPE_%": 100 * (ok[model] - ok["actual_units"]).abs().sum() / ok["actual_units"].sum(),
                     "bias_%": 100 * (ok[model].sum() - ok["actual_units"].sum()) / ok["actual_units"].sum()})
    return pd.DataFrame(rows)


def style_mode(df, style):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    summary, preds, fut = run_style(df, style)
    name = df.loc[df.master_style_id == style, "master_style_name"].iloc[0]
    out_dir = OUTPUT_DIR / f"style_{style}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 100)
    print(f"MASTER STYLE {style}: {name}   (back-test origin {BACKTEST_ORIGIN:%Y-%m-%d} -> validation {VAL_START:%Y-%m-%d}..{VAL_END:%Y-%m-%d})")
    print("=" * 100)
    print("\nSTATUS PER STORE (BLOCKED = too little history to train; no forecast is produced for it)")
    print(summary[["series_id", "backtest_status", "final_status"]].to_string(index=False))
    if not preds.empty:
        w = pooled_wape(preds)
        print("\nWAPE % ON THE VALIDATION SEASON (Oct-Dec 2026), per store")
        cols = [c for c in summary.columns if c.endswith("WAPE_%")] + ["scope"]
        print(round_numeric(summary[["series_id"] + cols].dropna(subset=cols[:1]), 2).to_string(index=False))
        print("\nPOOLED WAPE % ACROSS STORES (seasonal WAPE = primary)")
        print(w.round(2).to_string(index=False))
        preds.to_csv(out_dir / "backtest_predictions.csv", index=False)
        w.round(3).to_csv(out_dir / "wape_pooled.csv", index=False)
    else:
        print("\nNo store could be back-tested at the 2025-09-29 origin (not enough history), so no WAPE is available.")
    if not fut.empty:
        wide = fut.pivot(index="target_week", columns="series_id", values="lightgbm")
        wide["ALL_STORES"] = wide.sum(axis=1)
        wide.loc["TOTAL"] = wide.sum()
        print("\nFORECAST Jan-Mar 2028, LightGBM weekly units per store (no actuals exist yet)")
        print(wide.round(0).to_string())
        fut.to_csv(out_dir / "forecast_2028Q1.csv", index=False)
    else:
        print("\nNo forecast: every store is BLOCKED by the training-feasibility gate for this style.")
    summary.round(3).to_csv(out_dir / "summary_per_store.csv", index=False)
    print(f"\nSaved in {out_dir}")


# =============================================================================
# MAIN
# =============================================================================
def select_series(df, requested=None):
    status, _, _ = elig.compute_eligibility(df, BACKTEST_ORIGIN, verbose=False)
    full = status[(status.forecastability_status == elig.ELIGIBLE) & (status.history_weeks == 91)]
    sid = requested or ("ST01_MS001" if "ST01_MS001" in set(full.series_id) else full.series_id.iloc[0])
    row = status[status.series_id == sid].iloc[0]
    return sid, row, len(full)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series-id")
    ap.add_argument("--style", help="master style ID (e.g. MS005): run every store of that style")
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)

    df = elig.load_data(verbose=False)
    style = args.style or (args.series_id if args.series_id and "_" not in args.series_id else None)
    if style:                                   # a bare style ID (MS005) means "all stores of that style"
        return style_mode(df, style.upper())
    if args.series_id and not (df.series_id == args.series_id).any():
        raise SystemExit(f"Unknown series '{args.series_id}'. Use <store>_<style>, e.g. ST02_MS005, or --style MS005.")
    sid, row, n_full = select_series(df, args.series_id)
    out_dir = OUTPUT_DIR / f"single_series_{sid}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print(f"SERIES {sid}: {row.master_style_name} @ {row.store_name}")
    print(f"Eligibility at the back-test origin {BACKTEST_ORIGIN:%Y-%m-%d}: {row.forecastability_status} "
          f"(history {row.history_weeks} weeks > 78; {n_full} complete-history series are Eligible at this origin)")
    print("=" * 100)
    print("DATES")
    print(f"  Training history : {BACKTEST_ORIGIN - pd.Timedelta(weeks=int(row.history_weeks) - 1):%Y-%m-%d} .. "
          f"{BACKTEST_ORIGIN:%Y-%m-%d}  ({int(row.history_weeks)} weeks)")
    print(f"  Lead-time gap    : {BACKTEST_ORIGIN + pd.Timedelta(weeks=1):%Y-%m-%d} .. "
          f"{VAL_START - pd.Timedelta(weeks=1):%Y-%m-%d}  (52 weeks, unused)")
    print(f"  Validation season: {VAL_START:%Y-%m-%d} .. {VAL_END:%Y-%m-%d}  (13 weeks, horizons 53..65)")

    # ---- back-test --------------------------------------------------------------------------------
    bt = run_backtest(df, sid)
    feas, per_h = bt["feas"], bt["per_horizon"]
    print("\nTRAINING FEASIBILITY (back-test)")
    for k, v in feas.items():
        print(f"  {k:55s}: {v}")
    print("  usable training rows per horizon:", {int(h): int(n) for h, n in per_h.items()})
    if feas["status"] == "EXPERIMENTAL":
        print("  *** MODEL LABELLED EXPERIMENTAL: few distinct targets, no Q4 in the training labels, and the 13 rows per "
              "target week are not independent observations. ***")
    if bt["model"] is None:
        raise SystemExit("Training blocked by the feasibility gate; nothing to evaluate.")

    t = bt["table"]
    show = round_numeric(t[["target_week", "horizon", "actual_units", "lightgbm", "baseline_seasonal_naive_104",
                            "baseline_mean_52", "actual_status"]], 1)
    print("\nBACK-TEST PREDICTIONS (origin 2025-09-29)")
    print(show.to_string(index=False))
    mt = bt["metrics"]
    cols = ["model", "scope", "weeks_evaluated", "seasonal_WAPE_%", "weekly_WAPE_%", "MAPE_%", "MAE", "RMSE", "bias_%",
            "actual_season_total", "forecast_season_total"]
    print("\nEVALUATION (raw actuals only; seasonal WAPE = primary)")
    print(mt[cols].round(2).to_string(index=False))
    best = mt.loc[mt.best_on_seasonal_WAPE, "model"].iloc[0]
    print(f"\nLowest seasonal WAPE: {best}.  LightGBM minus seasonal-naive baseline: "
          f"{mt.loc[mt.model == 'lightgbm', 'seasonal_WAPE_vs_seasonal_naive_pp'].iloc[0]:+.2f} pp")

    # ---- ablation: same origin/validation, with vs without the holiday features --------------------
    bt0 = run_backtest(df, sid, FEATURES_BASE)
    m0 = bt0["metrics"].set_index("model")
    ab = mt.set_index("model").loc[["lightgbm", "baseline_seasonal_naive_104", "baseline_mean_52"],
                                   ["seasonal_WAPE_%", "weekly_WAPE_%", "MAPE_%", "MAE", "RMSE", "bias_%"]].copy()
    ab.loc["lightgbm_without_holiday_features"] = m0.loc["lightgbm", ab.columns]
    ab = ab.rename(index={"lightgbm": "lightgbm_with_holiday_features"}).loc[
        ["lightgbm_with_holiday_features", "lightgbm_without_holiday_features",
         "baseline_seasonal_naive_104", "baseline_mean_52"]]
    print("\nHOLIDAY FEATURE ABLATION (same origin 2025-09-29, same 13 validation weeks)")
    print(ab.round(2).to_string())
    hol_weeks = bt["table"].merge(pd.DataFrame({"target_week": bt["fut"]["target_week"],
                                                "holiday_flag": bt["fut"]["holiday_flag"]}), on="target_week")
    print("  holiday weeks in the validation season:",
          [f"{w:%Y-%m-%d}={HOLIDAY_NAMES[HOLIDAY_BY_WEEK[w][1] - 1]}" for w in bt["fut"]["target_week"] if w in HOLIDAY_BY_WEEK])
    print("  holiday weeks in the back-test TRAINING targets:",
          sorted({HOLIDAY_NAMES[HOLIDAY_BY_WEEK[w][1] - 1] for w in bt["train"]["target_week"] if w in HOLIDAY_BY_WEEK}))
    ab.round(3).to_csv(out_dir / "holiday_ablation.csv")

    imp_bt = feature_importance(bt["model"], "backtest")
    print("\nFEATURE IMPORTANCE (back-test model)")
    print(imp_bt.round(2).to_string(index=False))

    # ---- final -----------------------------------------------------------------------------------
    final = retrain_final(df, sid)
    print("\nFINAL MODEL FEASIBILITY (origin 2026-12-28)")
    for k in ("history_weeks_at_origin", "distinct_training_targets", "training_rows_expanded", "min_rows_any_horizon", "status"):
        print(f"  {k:55s}: {final['feas'][k]}")
    future = forecast_future(final, sid)
    print("\nFUTURE FORECAST Jan-Mar 2028 (no actuals exist; not evaluated)")
    print(round_numeric(future[["target_week", "horizon", "lightgbm", "baseline_seasonal_naive_104",
                                "baseline_mean_52"]], 1).to_string(index=False))
    print(f"  season totals: LightGBM {future.lightgbm.sum():.0f} | seasonal-naive baseline "
          f"{future.baseline_seasonal_naive_104.sum():.0f} | model status {final['feas']['status']}")
    final0 = retrain_final(df, sid, FEATURES_BASE)
    fut0 = forecast_future(final0, sid)
    print(f"  without holiday features LightGBM season total: {fut0.lightgbm.sum():.0f}")
    pd.concat([future[["target_week", "lightgbm"]].rename(columns={"lightgbm": "with_holiday"}).set_index("target_week"),
               fut0[["target_week", "lightgbm"]].rename(columns={"lightgbm": "without_holiday"}).set_index("target_week")],
              axis=1).round(2).to_csv(out_dir / "final_forecast_holiday_comparison.csv")
    imp_fin = feature_importance(final["model"], "final")

    # ---- save outputs ----------------------------------------------------------------------------
    train_out = bt["train"].copy()
    train_out["level_scale"] = to_model_matrix(train_out)[1].values
    train_out.to_csv(out_dir / "training_dataset_backtest.csv", index=False)
    val_out = bt["validation"].copy()
    val_out.insert(0, "series_id", sid)
    val_out.insert(1, "model_origin", BACKTEST_ORIGIN)
    val_out["horizon"] = HORIZONS
    val_out.to_csv(out_dir / "validation_dataset_raw_actuals.csv", index=False)
    round_numeric(t, 3).to_csv(out_dir / "backtest_predictions.csv", index=False)
    mt.round(4).to_csv(out_dir / "evaluation_metrics.csv", index=False)
    mt[["model", "scope", "seasonal_WAPE_%", "weekly_WAPE_%", "seasonal_WAPE_vs_seasonal_naive_pp",
        "best_on_seasonal_WAPE"]].round(3).to_csv(out_dir / "baseline_comparison.csv", index=False)
    round_numeric(future, 3).to_csv(out_dir / "final_forecast_2028Q1.csv", index=False)
    pd.concat([imp_bt, imp_fin]).round(4).to_csv(out_dir / "feature_importance.csv", index=False)
    feas_rows = [{**bt["feas"], "stage": "backtest"}, {**final["feas"], "stage": "final"}]
    pd.DataFrame(feas_rows).to_csv(out_dir / "training_feasibility_summary.csv", index=False)
    pd.DataFrame(per_h.rename("backtest_rows").reset_index()).merge(
        final["per_horizon"].rename("final_rows").reset_index(), on="horizon").to_csv(
        out_dir / "training_rows_per_horizon.csv", index=False)
    pd.DataFrame([{"feature": k, "calculation": v[0], "available_at_origin": v[1]} for k, v in FEATURE_DOC.items()]
                 ).to_csv(out_dir / "feature_documentation.csv", index=False)

    # ---- leakage tests --------------------------------------------------------------------------
    if not args.skip_tests:
        tests = pd.concat([run_leakage_tests(df, sid, bt), run_final_tests(final, future)], ignore_index=True)
        tests.to_csv(out_dir / "leakage_test_results.csv", index=False)
        print("\nLEAKAGE AND CORRECTNESS TESTS")
        for r in tests.itertuples():
            print(f"  [{r.result}] {r.test}" + (f"  ({r.detail})" if r.detail else ""))
        print(f"\n  {int((tests.result == 'PASS').sum())} passed, {int((tests.result == 'FAIL').sum())} failed")
    print(f"\nOutputs saved in {out_dir}")


if __name__ == "__main__":
    main()
