"""
forecasting.py - features, feasibility gate, LightGBM training, prediction and baselines.

Moved unchanged from backtest_single_series.py (the verified, leakage-safe implementation).
Settings (origins, horizons, feasibility thresholds, LightGBM parameters) live in config.py.

Design (single forecast origin, ~12 months lead time, 13-week target season)
  Training history : data up to the origin only
  Lead-time gap    : 52 weeks, NEVER used (no labels, no features)
  Target season    : origin + 53 .. 65 weeks

Stages
  1 prepare_training_data      split raw data at the origin FIRST, label pre-launch / missing / observed
  2 create_training_features   direct multi-horizon rows; each row's features use only data <= target - h
  3 train_model                feasibility gate + conservative LightGBM
  4 predict                    13 predictions for the target season
  7 retrain_final              same procedure at the final origin
  8 forecast_future            13 future weekly forecasts
(evaluation, back-test and tests are in evaluation.py)
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from config import (BACKTEST_ORIGIN, ELIGIBLE, EXPERIMENTAL_BELOW_TARGETS, FINAL_ORIGIN, HORIZONS,  # noqa: F401
                    LGB_PARAMS, MIN_DISTINCT_TARGETS, MIN_ORIGIN_HISTORY_WEEKS, MIN_ROWS_PER_HORIZON)
from eligibility import SeriesRejected, compute_eligibility, eligibility_decision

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
# STAGES 7-8 - final model and future forecast
# =============================================================================
def ensure_eligible(df, series_id, origin, status=None):
    """
    STRICT ELIGIBILITY GATE. Recalculate eligibility AT the forecast origin (or reuse `status`, the table that
    compute_eligibility returned for that same origin) and raise SeriesRejected unless the series is Eligible.
    Eligibility is checked BEFORE, and separately from, training feasibility.
    """
    if status is None:
        status, _, _ = compute_eligibility(df, origin, verbose=False)
    decision, reason = eligibility_decision(status, series_id)
    if decision != ELIGIBLE:
        raise SeriesRejected(decision, f"{series_id} is {decision} at {origin:%Y-%m-%d}: {reason}")


def retrain_final(df, series_id, features=None, status=None):
    """Stage 7: same procedure, trained on everything up to the final origin. Only for series Eligible at that origin."""
    ensure_eligible(df, series_id, FINAL_ORIGIN, status)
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


def forecast_series(df, series_id, features=None, status=None):
    """Final model for ONE series at the final origin + its 13 future weekly forecasts (None if training is blocked)."""
    final = retrain_final(df, series_id, features, status)
    if final["model"] is None:
        return final, None
    return final, forecast_future(final, series_id)


# =============================================================================
# SERIES SELECTION
# =============================================================================
def select_series(df, requested=None):
    status, _, _ = compute_eligibility(df, BACKTEST_ORIGIN, verbose=False)
    full = status[(status.forecastability_status == ELIGIBLE) & (status.history_weeks == 91)]
    sid = requested or ("ST01_MS001" if "ST01_MS001" in set(full.series_id) else full.series_id.iloc[0])
    ensure_eligible(df, sid, BACKTEST_ORIGIN, status)        # unknown / no-data / Not Eligible -> SeriesRejected
    row = status[status.series_id == sid].iloc[0]
    return sid, row, len(full)
