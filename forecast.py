"""
RETIRED as the official evaluation implementation (kept for reference only): it trains on lead-time-gap labels
(up to 2026-09-28), so it does not follow the single-origin back-test design. Use backtest_single_series.py.

forecast.py - automated per-series LightGBM (Store x Master Style) with validation metrics.

Setup (3 years = 156 weeks, 2024-01-08 .. 2026-12-28)
  Training   : target weeks up to TRAIN_END (2026-09-28)
  Validation : last 13 weeks (2026-10-05 .. 2026-12-28) = one season
  Horizon    : 12 months ahead -> every feature is taken from >= 52 weeks BEFORE the target week.
Eligibility is evaluated at TRAIN_END, so validation weeks cannot influence which series are modelled.

Usage:
    python forecast.py                       # one default series
    python forecast.py --series-id ST01_MS001
    python forecast.py --all-eligible        # every Eligible series
    python forecast.py --leak-test           # proves validation actuals are not used by the model
"""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

import main as elig

TRAIN_END = pd.Timestamp("2026-09-28")
VAL_START = pd.Timestamp("2026-10-05")
VAL_END = pd.Timestamp("2026-12-28")
ORIGIN_GAP = 52          # weeks between the information date and the target week (12 months)
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=8, min_child_samples=5,
                  colsample_bytree=0.8, random_state=42, n_jobs=1, verbose=-1)
FEATURES = ["lag_52", "lag_104", "roll_mean_4", "roll_std_4", "roll_mean_13", "roll_std_13",
            "roll_mean_52", "roll_std_52", "week_of_year", "month", "quarter", "holiday_flag",
            "holiday_code", "product_age_weeks", "promo_lag_52", "markdown_lag_52", "discount_lag_52"]


def build_series_frame(df, series_id, holiday_codes):
    """One row per calendar week for a series with the target and 52-week-old features."""
    store, style = series_id.split("_", 1)
    s = df[(df.store_id == store) & (df.master_style_id == style)].set_index("week_start_date").sort_index()
    weeks = pd.date_range(s.index.min(), s.index.max(), freq="7D")
    s = s.reindex(weeks)
    y = s["units_sold"]
    f = pd.DataFrame(index=weeks)
    f["y"] = y
    f["planned"] = s["planned_sales_units"]
    f["lag_52"] = y.shift(52)
    f["lag_104"] = y.shift(104)
    for w in (4, 13, 52):                                   # windows ending at the origin (t - 52)
        f[f"roll_mean_{w}"] = y.rolling(w, min_periods=1).mean().shift(52)
        f[f"roll_std_{w}"] = y.rolling(w, min_periods=2).std().shift(52)
    f["week_of_year"] = weeks.isocalendar().week.astype(int).values
    f["month"] = weeks.month
    f["quarter"] = weeks.quarter
    f["holiday_flag"] = s["holiday_flag"].fillna(0)
    f["holiday_code"] = s["holiday_name"].map(holiday_codes).fillna(0)
    f["product_age_weeks"] = s["product_age_weeks"]
    f["promo_lag_52"] = s["promotion_flag"].shift(52)
    f["markdown_lag_52"] = s["markdown_flag"].shift(52)
    f["discount_lag_52"] = s["discount_pct"].shift(52)
    return f


def metrics(actual, pred):
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    err = p - a
    pos = a > 0
    return {"WAPE_%": 100 * np.abs(err).sum() / a.sum() if a.sum() > 0 else np.nan,
            "MAPE_%": 100 * np.mean(np.abs(err[pos]) / a[pos]) if pos.any() else np.nan,
            "MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean()),
            "bias_%": 100 * err.sum() / a.sum() if a.sum() > 0 else np.nan,
            "season_total_err_%": 100 * abs(err.sum()) / a.sum() if a.sum() > 0 else np.nan,
            "actual_total": a.sum(), "forecast_total": p.sum(), "mape_weeks_excluded": int((~pos).sum())}


def train_and_evaluate_series(df, series_id, holiday_codes, leak_garbage=False):
    """Train one LightGBM on one series and forecast the 13 validation weeks. Returns (table, metrics rows)."""
    orig = build_series_frame(df, series_id, holiday_codes)
    df_used = df
    if leak_garbage:       # leakage test: overwrite validation-week actuals in the INPUT data, rebuild everything
        df_used = df.copy()
        df_used.loc[df_used.week_start_date >= VAL_START, "units_sold"] = 99999.0
    f = build_series_frame(df_used, series_id, holiday_codes)
    # training rows: target week <= TRAIN_END, target known, at least 52 weeks of history before it
    train = f[(f.index <= TRAIN_END) & f["y"].notna() & (np.arange(len(f)) >= ORIGIN_GAP)]
    val = f[(f.index >= VAL_START) & (f.index <= VAL_END)].copy()
    val_actual = orig.loc[val.index, "y"]
    model = lgb.LGBMRegressor(**LGB_PARAMS).fit(train[FEATURES], train["y"])
    val["lightgbm"] = np.clip(model.predict(val[FEATURES]), 0, None)
    val["actual"] = val_actual
    val["seasonal_naive"] = val["lag_52"]
    val["plan"] = val["planned"]
    ok = val["actual"].notna()
    rows = []
    for name in ("lightgbm", "seasonal_naive", "plan"):
        m = ok & val[name].notna()
        rows.append({"series_id": series_id, "model": name, "train_rows": len(train), "val_weeks": int(m.sum()),
                     **metrics(val.loc[m, "actual"], val.loc[m, name])})
    table = val[["actual", "lightgbm", "seasonal_naive", "plan"]].reset_index(names="week_start_date")
    table.insert(0, "series_id", series_id)
    return table, rows


def pick_default_series(eligible):
    if "ST01_MS001" in set(eligible.series_id):
        return "ST01_MS001"
    return eligible.sort_values("total_units_sold", ascending=False).series_id.iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series-id")
    ap.add_argument("--all-eligible", action="store_true")
    ap.add_argument("--leak-test", action="store_true")
    args = ap.parse_args()

    df_all = elig.load_data(verbose=False)
    series, _, _ = elig.compute_eligibility(df_all, TRAIN_END, verbose=False)
    eligible = series[series.forecastability_status == elig.ELIGIBLE]
    print(f"Eligibility at training cutoff {TRAIN_END:%Y-%m-%d}: "
          f"{len(eligible)} Eligible / "
          f"{(series.forecastability_status == elig.NOT_ELIGIBLE).sum()} Not Eligible of {len(series)} series")

    names = sorted(df_all.holiday_name.dropna().unique())
    holiday_codes = {n: i + 1 for i, n in enumerate(names)}
    if args.all_eligible:
        ids = list(eligible.series_id)
    else:
        sid = args.series_id or pick_default_series(eligible)
        if sid not in set(eligible.series_id):
            print(f"WARNING: {sid} is not Eligible at the training cutoff; running anyway for inspection.")
        ids = [sid]

    if args.leak_test:
        t1, _ = train_and_evaluate_series(df_all, ids[0], holiday_codes)
        t2, _ = train_and_evaluate_series(df_all, ids[0], holiday_codes, leak_garbage=True)
        same = np.allclose(t1["lightgbm"], t2["lightgbm"])
        print(f"Leakage test on {ids[0]}: predictions identical after overwriting validation actuals -> {same}")
        raise SystemExit(0 if same else 1)

    tables, all_rows = [], []
    for sid in ids:
        t, r = train_and_evaluate_series(df_all, sid, holiday_codes)
        tables.append(t)
        all_rows += r
    forecasts = pd.concat(tables, ignore_index=True)
    mt = pd.DataFrame(all_rows)
    elig.OUTPUT_DIR.mkdir(exist_ok=True)
    forecasts.round({c: 2 for c in ["actual","lightgbm","seasonal_naive","plan"]}).to_csv(elig.OUTPUT_DIR / "model_validation_forecasts.csv", index=False)
    mt.round(3).to_csv(elig.OUTPUT_DIR / "model_metrics.csv", index=False)

    pd.set_option("display.width", 200)
    if len(ids) == 1:
        print(f"\nValidation weeks for {ids[0]} (train rows: {mt.train_rows.iloc[0]})")
        print(forecasts.drop(columns="series_id").round({c: 1 for c in ["actual","lightgbm","seasonal_naive","plan"]}).to_string(index=False))
        print("\nMetrics:")
        print(mt.drop(columns=["series_id", "train_rows"]).round(2).to_string(index=False))
    else:
        print(f"\nModelled {len(ids)} series. Median per-series metrics:")
        print(mt.groupby("model")[["WAPE_%", "MAPE_%", "MAE", "RMSE", "bias_%"]].median().round(2).to_string())
        print("\nAggregate (all series pooled) :")
        rows = []
        for name, g in forecasts.melt(id_vars=["series_id", "week_start_date", "actual"], var_name="model",
                                      value_name="pred").dropna().groupby("model"):
            tot = g.groupby("series_id")[["actual", "pred"]].sum()
            rows.append({"model": name, "weekly_WAPE_%": 100 * (g.actual - g.pred).abs().sum() / g.actual.sum(),
                         "seasonal_total_WAPE_%": 100 * (tot.actual - tot.pred).abs().sum() / tot.actual.sum(),
                         "bias_%": 100 * (g.pred.sum() - g.actual.sum()) / g.actual.sum()})
        print(pd.DataFrame(rows).round(2).to_string(index=False))
    print(f"\nSaved outputs/model_validation_forecasts.csv and outputs/model_metrics.csv")


if __name__ == "__main__":
    main()
