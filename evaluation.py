"""
evaluation.py - metrics, back-test, baseline comparison, leakage tests and report writers.

Moved unchanged from backtest_single_series.py. run_backtest lives here (not in forecasting.py) because it
needs the evaluation functions, and forecasting.py must not import evaluation.py (no circular import).
Output folders are now parameters (default: config.OUTPUT_DIR).
"""
import contextlib
import io
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import (BACKTEST_ORIGIN, CUTOFF_DATE, ELIGIBLE, FINAL_ORIGIN, HORIZONS, NO_DATA_AT_ORIGIN,  # noqa: F401
                    OUTPUT_DIR, PROJECT_DIR, VAL_END, VAL_START)
from eligibility import SeriesRejected, compute_eligibility, eligibility_decision, save_outputs
from forecasting import (FEATURE_DOC, FEATURES_BASE, FEATURES_HOLIDAY, HOLIDAY_BY_WEEK, HOLIDAY_NAMES,  # noqa: F401
                         MODEL_FEATURES, assess_feasibility, baseline_forecasts, create_features,
                         create_forecast_features, create_training_features, ensure_eligible, forecast_future,
                         forecast_series, prepare_training_data, predict, retrain_final, select_series,
                         to_model_matrix, train_model)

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
# STAGE 6 - baseline comparison and back-test (stages 7-8 are in forecasting.py)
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


def run_backtest(df, series_id, features=None, status=None):
    """Stages 1-6 at the back-test origin. Works on any dataframe (used again by the leakage tests).
    Only for series Eligible at the back-test origin (SeriesRejected otherwise); `status` = optional precomputed
    eligibility table for that origin."""
    ensure_eligible(df, series_id, BACKTEST_ORIGIN, status)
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
    status, _, _ = compute_eligibility(df, BACKTEST_ORIGIN, verbose=False)
    status_final, _, _ = compute_eligibility(df, FINAL_ORIGIN, verbose=False)
    pred_rows, fut_rows, summary = [], [], []
    for store in stores:
        sid = f"{store}_{style}"
        notes = []
        # STRICT ELIGIBILITY, recalculated at each origin: Not Eligible / no-data series never get a model
        dec_bt, why_bt = eligibility_decision(status, sid)
        if dec_bt == ELIGIBLE:
            bt = run_backtest(df, sid, status=status)
        else:
            bt = {"model": None, "feas": {"status": dec_bt.upper()}}          # NOT ELIGIBLE / NO DATA AT ORIGIN
            notes.append(f"back-test: {dec_bt} - {why_bt}")
        dec_fin, why_fin = eligibility_decision(status_final, sid)
        fin = None
        if dec_fin == ELIGIBLE:
            fin = retrain_final(df, sid, status=status_final)
        else:
            notes.append(f"final model: {dec_fin} - {why_fin}")
        row = {"series_id": sid, "backtest_status": bt["feas"]["status"],
               "final_status": fin["feas"]["status"] if fin else dec_fin.upper()}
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
        row["excluded_reason"] = " | ".join(notes)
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


def style_mode(df, style, output_dir=OUTPUT_DIR):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    summary, preds, fut = run_style(df, style)
    name = df.loc[df.master_style_id == style, "master_style_name"].iloc[0]
    out_dir = Path(output_dir) / f"style_{style}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 100)
    print(f"MASTER STYLE {style}: {name}   (back-test origin {BACKTEST_ORIGIN:%Y-%m-%d} -> validation {VAL_START:%Y-%m-%d}..{VAL_END:%Y-%m-%d})")
    print("=" * 100)
    print("\nSTATUS PER STORE (NOT ELIGIBLE / NO DATA AT ORIGIN = excluded before any model; "
          "BLOCKED = Eligible but too little history to train)")
    print(summary[["series_id", "backtest_status", "final_status"]].to_string(index=False))
    for r in summary[summary["excluded_reason"] != ""].itertuples():
        print(f"  excluded {r.series_id}: {r.excluded_reason}")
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
        print("\nNo store could be back-tested at the 2025-09-29 origin (not Eligible, no data, or not enough history), so no WAPE is available.")
    if not fut.empty:
        wide = fut.pivot(index="target_week", columns="series_id", values="lightgbm")
        wide["ALL_STORES"] = wide.sum(axis=1)
        wide.loc["TOTAL"] = wide.sum()
        print("\nFORECAST Jan-Mar 2028, LightGBM weekly units per store (no actuals exist yet)")
        print(wide.round(0).to_string())
        fut.to_csv(out_dir / "forecast_2028Q1.csv", index=False)
    else:
        print("\nNo forecast: no store of this style is both Eligible and trainable (see the status table above).")
    summary.round(3).to_csv(out_dir / "summary_per_store.csv", index=False)
    print(f"\nSaved in {out_dir}")


def run_single_series(df, series_id=None, output_dir=OUTPUT_DIR, skip_tests=False):
    """Full single-series report: back-test, ablation, final forecast, outputs, leakage tests (old main() body)."""
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    if series_id and not (df.series_id == series_id).any():
        raise SystemExit(f"Unknown series '{series_id}'. Use <store>_<style>, e.g. ST02_MS005, or --style MS005.")
    try:
        sid, row, n_full = select_series(df, series_id)          # strict: Eligible at the back-test origin
        ensure_eligible(df, sid, FINAL_ORIGIN)                   # ...and at the final origin (the final model is trained too)
    except SeriesRejected as e:
        raise SystemExit(f"Not modelled: {e}")
    out_dir = Path(output_dir) / f"single_series_{sid}"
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
    if not skip_tests:
        tests = pd.concat([run_leakage_tests(df, sid, bt), run_final_tests(final, future)], ignore_index=True)
        tests.to_csv(out_dir / "leakage_test_results.csv", index=False)
        print("\nLEAKAGE AND CORRECTNESS TESTS")
        for r in tests.itertuples():
            print(f"  [{r.result}] {r.test}" + (f"  ({r.detail})" if r.detail else ""))
        print(f"\n  {int((tests.result == 'PASS').sum())} passed, {int((tests.result == 'FAIL').sum())} failed")
    print(f"\nOutputs saved in {out_dir}")


# =============================================================================
# REGRESSION CHECK against the verified reference outputs (regression_reference/)
# =============================================================================
REFERENCE_DIR = PROJECT_DIR / "regression_reference"
REFERENCE_SERIES = "ST01_MS001"


def _compare_folder(new_dir, ref_dir):
    """Byte-for-byte comparison of every reference file; returns a list of (file, identical)."""
    return [(f.name, (Path(new_dir) / f.name).exists() and (Path(new_dir) / f.name).read_bytes() == f.read_bytes())
            for f in sorted(Path(ref_dir).glob("*.csv"))]


def check_regression(df):
    """Re-create the verified eligibility and ST01_MS001 outputs in a temp folder; compare with regression_reference/."""
    results = []
    quiet = contextlib.redirect_stdout(io.StringIO())
    with tempfile.TemporaryDirectory() as tmp, quiet:
        series, products, _ = compute_eligibility(df, CUTOFF_DATE, verbose=False)
        save_outputs(series, products, tmp)
        results += [("eligibility/" + n, ok) for n, ok in _compare_folder(tmp, REFERENCE_DIR / "eligibility")]
        run_single_series(df, REFERENCE_SERIES, output_dir=tmp)
        ref = REFERENCE_DIR / f"single_series_{REFERENCE_SERIES}"
        results += [(f"single_series_{REFERENCE_SERIES}/" + n, ok)
                    for n, ok in _compare_folder(Path(tmp) / f"single_series_{REFERENCE_SERIES}", ref)]
    return results


# =============================================================================
# BATCH: every Eligible series gets its OWN independent LightGBM model
#   python main.py backtest --all-eligible   (origin 2025-09-29)
#   python main.py forecast --all-eligible   (origin 2026-12-28)
# Eligibility is recalculated at each origin and enforced BEFORE the (separate) training-feasibility gate.
# One failing series is recorded and the batch continues. Outputs are consolidated in <output_dir>/batch/.
# =============================================================================
BATCH_DIR_NAME = "batch"
HIERARCHY_COLUMNS = ["store_id", "master_style_id", "store_name", "division_name", "department_name",
                     "class_name", "subclass_name", "master_style_name"]
BT_COLUMNS = ["bt_eligibility_status", "bt_eligibility_reason", "bt_feasibility_status", "bt_training_targets",
              "bt_training_rows", "bt_execution_status", "bt_scope", "bt_weeks_evaluated",
              "bt_lgbm_seasonal_WAPE_pct", "bt_lgbm_weekly_WAPE_pct", "bt_seconds", "bt_error"]
FINAL_COLUMNS = ["backtest_status", "backtest_unavailable_reason", "final_eligibility_status",
                 "final_eligibility_reason", "final_feasibility_status", "final_training_targets",
                 "final_training_rows", "final_execution_status", "final_model_status", "final_forecast_weeks",
                 "final_seconds", "final_error"]
EXECUTION_STATUSES = ["SUCCESS", "REJECTED_NOT_ELIGIBLE", "NO_DATA_AT_ORIGIN", "BLOCKED_FEASIBILITY", "FAILED"]
PRED_ID_COLUMNS = ["series_id"] + HIERARCHY_COLUMNS


def series_hierarchy(df):
    """series_id -> store and product hierarchy columns (static attributes of each series)."""
    h = df.groupby(["store_id", "master_style_id"], as_index=False).first()
    h["series_id"] = h["store_id"] + "_" + h["master_style_id"]
    return h.set_index("series_id")[HIERARCHY_COLUMNS]


def select_batch_ids(df, only=None):
    """All series in the data (sorted), or only the requested ones (unknown IDs stop the run with a clear message)."""
    ids = sorted(df["series_id"].unique())
    if only:
        wanted = {s.strip().upper() for s in only if s.strip()}
        unknown = sorted(wanted - set(ids))
        if unknown:
            raise SystemExit(f"Unknown series in --only: {unknown}. Use <store>_<style>, e.g. ST01_MS001.")
        ids = [s for s in ids if s in wanted]
    return ids


def _rejection_status(decision):
    return "NO_DATA_AT_ORIGIN" if decision == NO_DATA_AT_ORIGIN else "REJECTED_NOT_ELIGIBLE"


def validate_forecast_table(table, key="target_week", n_weeks=13):
    """Problems in a batch forecast / prediction table: duplicates, a series without exactly 13 weeks, NaN forecasts."""
    issues = []
    dup = int(table.duplicated(["series_id", key]).sum())
    if dup:
        issues.append(f"{dup} duplicate (series_id, {key}) records")
    counts = table.groupby("series_id").size()
    bad = counts[counts != n_weeks]
    if len(bad):
        issues.append(f"{len(bad)} series without exactly {n_weeks} weekly records: {bad.index.tolist()[:5]}")
    if table["lightgbm"].isna().any():
        issues.append("NaN LightGBM forecasts present")
    return issues


# ---- one series -------------------------------------------------------------------------------------
def backtest_one(df, sid, status_bt):
    """Back-test ONE series for the batch -> (summary fields, 13-row prediction table or None, metrics or None)."""
    decision, reason = eligibility_decision(status_bt, sid)
    out = {"bt_eligibility_status": decision, "bt_eligibility_reason": reason}
    if decision != ELIGIBLE:                                   # eligibility first: no feature building, no model
        out["bt_execution_status"] = _rejection_status(decision)
        return out, None, None
    bt = run_backtest(df, sid, status=status_bt)
    feas = bt["feas"]                                          # training feasibility: a SEPARATE check
    out.update(bt_feasibility_status=feas["status"], bt_training_targets=feas["distinct_training_targets"],
               bt_training_rows=feas["training_rows_expanded"])
    if bt["model"] is None:
        out["bt_execution_status"] = "BLOCKED_FEASIBILITY"
        return out, None, None
    table = bt["table"].assign(model_status=feas["status"])
    if len(table) != 13 or table["target_week"].duplicated().any():
        raise RuntimeError(f"expected 13 unique back-test weeks, got {len(table)}")
    m = bt["metrics"].set_index("model")
    out.update(bt_execution_status="SUCCESS", bt_scope=m.loc["lightgbm", "scope"],
               bt_weeks_evaluated=int(m.loc["lightgbm", "weeks_evaluated"]),
               bt_lgbm_seasonal_WAPE_pct=m.loc["lightgbm", "seasonal_WAPE_%"],
               bt_lgbm_weekly_WAPE_pct=m.loc["lightgbm", "weekly_WAPE_%"])
    return out, table, bt["metrics"]


def backtest_availability(df, sid, status_bt):
    """Could this series be back-tested at the historical origin? (eligibility + feasibility; trains nothing)"""
    decision, reason = eligibility_decision(status_bt, sid)
    if decision != ELIGIBLE:
        return {"backtest_status": "Not Available",
                "backtest_unavailable_reason": f"{decision} at {BACKTEST_ORIGIN:%Y-%m-%d}: {reason}"}
    prep = prepare_training_data(df, sid, BACKTEST_ORIGIN)
    feas, _ = assess_feasibility(prep, create_training_features(prep))
    if feas["status"] == "BLOCKED":
        return {"backtest_status": "Not Available",
                "backtest_unavailable_reason": f"training feasibility BLOCKED at {BACKTEST_ORIGIN:%Y-%m-%d} "
                                               f"({feas['distinct_training_targets']} distinct targets)"}
    return {"backtest_status": "Available", "backtest_unavailable_reason": ""}


def forecast_one(df, sid, status_final, status_bt):
    """Final model + 13 future forecasts for ONE series -> (summary fields, 13-row forecast table or None)."""
    decision, reason = eligibility_decision(status_final, sid)
    out = {"final_eligibility_status": decision, "final_eligibility_reason": reason}
    if decision != ELIGIBLE:
        out["final_execution_status"] = _rejection_status(decision)
        return out, None
    out.update(backtest_availability(df, sid, status_bt))
    final, future = forecast_series(df, sid, status=status_final)
    feas = final["feas"]
    out.update(final_feasibility_status=feas["status"], final_training_targets=feas["distinct_training_targets"],
               final_training_rows=feas["training_rows_expanded"])
    if future is None:
        out["final_execution_status"] = "BLOCKED_FEASIBILITY"
        return out, None
    if len(future) != 13 or future["target_week"].duplicated().any():
        raise RuntimeError(f"expected 13 unique forecast weeks, got {len(future)}")
    out.update(final_execution_status="SUCCESS", final_model_status=feas["status"], final_forecast_weeks=len(future))
    return out, future[["series_id", "model_origin", "target_week", "horizon", "lightgbm", "model_status"]]


def _run_loop(ids, work, stage):
    """Run `work(sid)` for every series. A failure is RECORDED and the loop continues with the next series."""
    rows, t_all = [], time.perf_counter()
    for i, sid in enumerate(ids, 1):
        t0 = time.perf_counter()
        try:
            fields = work(sid)
        except Exception as e:                                  # noqa: BLE001 - one bad series must not stop the batch
            fields = {f"{stage}_execution_status": "FAILED", f"{stage}_error": f"{type(e).__name__}: {e}"}
        fields[f"{stage}_seconds"] = round(time.perf_counter() - t0, 2)
        fields["series_id"] = sid
        rows.append(fields)
        print(f"  [{i:>3}/{len(ids)}] {sid:<12} {fields.get(f'{stage}_execution_status', '?'):<22}"
              f"{fields[f'{stage}_seconds']:>6.2f} s")
    print(f"  total {time.perf_counter() - t_all:.1f} s for {len(ids)} series")
    return rows


# ---- consolidated tables ------------------------------------------------------------------------------
def _with_ids(table, hier, sid):
    t = table.copy()
    for c in HIERARCHY_COLUMNS:
        t[c] = hier.loc[sid, c]
    return t


def batch_prediction_table(tables):
    cols = PRED_ID_COLUMNS + ["model_origin", "target_week", "horizon", "model_status", "lightgbm", "actual_units",
                              "actual_status", "baseline_seasonal_naive_104", "baseline_mean_52"]
    return pd.concat(tables, ignore_index=True)[cols] if tables else pd.DataFrame(columns=cols)


def batch_metric_table(parts):
    """One row per series x model. Only 'lightgbm' is the official model; the baselines are benchmarks only."""
    if not parts:
        return pd.DataFrame()
    m = pd.concat(parts, ignore_index=True).drop(columns=["best_on_seasonal_WAPE"])
    m["role"] = np.where(m["model"] == "lightgbm", "official_model", "benchmark_only")
    cols = [c for c in m.columns if c not in PRED_ID_COLUMNS]
    return m[PRED_ID_COLUMNS + ["role"] + [c for c in cols if c != "role"]]


def portfolio_metrics(preds):
    """
    Pooled accuracy over the evaluated series, for ALL series and by division, department and store.
    Seasonal WAPE = sum over series of |season-total error| / sum of season actuals, using ONLY series whose 13
    validation actuals all exist (partial seasons are excluded and counted). Weekly WAPE and bias use every observed week.
    """
    rows = []
    per_series = {}
    for sid, g in preds.dropna(subset=["actual_units"]).groupby("series_id"):
        if len(g) == 13:
            a = g["actual_units"].sum()
            per_series[sid] = {m: abs(g[m].sum() - a) / a * 100 if a > 0 else np.nan
                               for m in ("lightgbm", "baseline_seasonal_naive_104", "baseline_mean_52")}
    for level in ["ALL", "division_name", "department_name", "store_id"]:
        parts = [("ALL", preds)] if level == "ALL" else list(preds.groupby(level))
        for value, g in parts:
            w = pooled_wape(g)
            ids = set(g["series_id"])
            full = [s for s in ids if s in per_series]
            for r in w.to_dict("records"):
                better = sum(per_series[s]["lightgbm"] < per_series[s]["baseline_seasonal_naive_104"] for s in full) \
                    if r["model"] == "lightgbm" else np.nan
                rows.append({"group_level": level, "group_value": value, "model": r["model"],
                             "role": "official_model" if r["model"] == "lightgbm" else "benchmark_only",
                             "series_with_predictions": len(ids), "series_full_season": r["stores_in_seasonal_WAPE"],
                             "series_partial_excluded_from_seasonal": len(ids) - r["stores_in_seasonal_WAPE"],
                             "seasonal_WAPE_%": r["seasonal_WAPE_%"], "weekly_WAPE_%": r["weekly_WAPE_%"],
                             "bias_%": r["bias_%"], "series_lightgbm_beats_seasonal_naive": better})
    return pd.DataFrame(rows)


def write_summary(path, new_rows, owned_columns, hier):
    """
    One row per series. This command fills `owned_columns`; columns written earlier by the OTHER command
    (back-test vs final) are kept, so `backtest --all-eligible` and `forecast --all-eligible` share one file.
    """
    path = Path(path)
    new = pd.DataFrame(new_rows).set_index("series_id")
    for c in owned_columns:
        if c not in new:
            new[c] = None
    old = pd.read_csv(path).set_index("series_id") if path.exists() else pd.DataFrame()
    base = old.reindex(old.index.union(new.index)) if len(old) else pd.DataFrame(index=new.index)
    for c in owned_columns:
        base[c] = base[c].astype(object) if c in base else pd.Series(None, index=base.index, dtype=object)
    base.loc[new.index, owned_columns] = new[owned_columns].astype(object)
    for c in HIERARCHY_COLUMNS:
        base[c] = hier[c].reindex(base.index)
    ordered = HIERARCHY_COLUMNS + BT_COLUMNS + FINAL_COLUMNS
    out = base.reindex(columns=ordered).sort_index().reset_index()
    out.to_csv(path, index=False)
    return out


def _batch_dir(output_dir):
    d = Path(output_dir) / BATCH_DIR_NAME
    d.mkdir(parents=True, exist_ok=True)
    return d


def _print_status_counts(rows, stage):
    counts = pd.Series([r.get(f"{stage}_execution_status", "?") for r in rows]).value_counts()
    print("  execution status:", {k: int(v) for k, v in counts.items()})


# ---- the two batch commands -----------------------------------------------------------------------------
def run_batch_backtest(df, output_dir=OUTPUT_DIR, only=None):
    """Back-test every series that is Eligible at 2025-09-29 (one independent model each)."""
    ids = select_batch_ids(df, only)
    status_bt, _, _ = compute_eligibility(df, BACKTEST_ORIGIN, verbose=False)
    n_elig = int((status_bt.forecastability_status == ELIGIBLE).sum())
    print(f"BATCH BACK-TEST: origin {BACKTEST_ORIGIN:%Y-%m-%d}, validation {VAL_START:%Y-%m-%d}..{VAL_END:%Y-%m-%d}; "
          f"{n_elig} series Eligible at this origin; processing {len(ids)} series")
    hier = series_hierarchy(df)
    tables, metric_parts = [], []

    def work(sid):
        fields, table, metrics = backtest_one(df, sid, status_bt)
        if table is not None:
            tables.append(_with_ids(table, hier, sid))
            metric_parts.append(_with_ids(metrics, hier, sid).assign(series_id=sid))
        return fields

    rows = _run_loop(ids, work, "bt")
    preds, metrics = batch_prediction_table(tables), batch_metric_table(metric_parts)
    issues = validate_forecast_table(preds) if len(preds) else []
    port = portfolio_metrics(preds) if len(preds) else pd.DataFrame()
    out = _batch_dir(output_dir)
    round_numeric(preds, 3).to_csv(out / "backtest_predictions.csv", index=False)
    round_numeric(metrics, 4).to_csv(out / "evaluation_metrics.csv", index=False)
    round_numeric(port, 4).to_csv(out / "portfolio_metrics.csv", index=False)
    summary = write_summary(out / "series_execution_summary.csv", rows, BT_COLUMNS, hier)
    _print_status_counts(rows, "bt")
    if len(port):
        print("\nPORTFOLIO (series with all 13 validation actuals; seasonal WAPE = primary)")
        print(port[port.group_level == "ALL"][["model", "role", "series_full_season", "seasonal_WAPE_%", "weekly_WAPE_%",
                                              "bias_%", "series_lightgbm_beats_seasonal_naive"]].round(2).to_string(index=False))
    print(f"\nSaved 4 files in {out}")
    if issues:
        raise SystemExit("BATCH TABLE PROBLEMS: " + "; ".join(issues))
    return {"summary": summary, "predictions": preds, "metrics": metrics, "portfolio": port, "rows": rows}


def run_batch_forecast(df, output_dir=OUTPUT_DIR, only=None):
    """Final model + Jan-Mar 2028 forecast for every series that is Eligible at 2026-12-28."""
    ids = select_batch_ids(df, only)
    status_final, _, _ = compute_eligibility(df, FINAL_ORIGIN, verbose=False)
    status_bt, _, _ = compute_eligibility(df, BACKTEST_ORIGIN, verbose=False)
    n_elig = int((status_final.forecastability_status == ELIGIBLE).sum())
    print(f"BATCH FINAL FORECAST: origin {FINAL_ORIGIN:%Y-%m-%d}; {n_elig} series Eligible at this origin; "
          f"processing {len(ids)} series")
    hier = series_hierarchy(df)
    tables = []

    def work(sid):
        fields, future = forecast_one(df, sid, status_final, status_bt)
        if future is not None:
            tables.append(_with_ids(future, hier, sid))
        return fields

    rows = _run_loop(ids, work, "final")
    cols = PRED_ID_COLUMNS + ["model_origin", "target_week", "horizon", "model_status", "lightgbm"]
    future_all = pd.concat(tables, ignore_index=True)[cols] if tables else pd.DataFrame(columns=cols)
    issues = validate_forecast_table(future_all) if len(future_all) else []
    out = _batch_dir(output_dir)
    round_numeric(future_all, 3).to_csv(out / "future_forecasts.csv", index=False)
    summary = write_summary(out / "series_execution_summary.csv", rows, FINAL_COLUMNS, hier)
    _print_status_counts(rows, "final")
    ok = [r for r in rows if r.get("final_execution_status") == "SUCCESS"]
    print("  model status of the forecasts:", pd.Series([r["final_model_status"] for r in ok]).value_counts().to_dict())
    print("  back-test status of the forecast series:",
          pd.Series([r.get("backtest_status") for r in ok]).value_counts().to_dict())
    print(f"\nSaved 2 files in {out}")
    if issues:
        raise SystemExit("BATCH TABLE PROBLEMS: " + "; ".join(issues))
    return {"summary": summary, "forecasts": future_all, "rows": rows}


# =============================================================================
# TESTS for strict eligibility enforcement and the batch layer
# =============================================================================
def run_batch_tests(df):
    res = []

    def add(name, ok, detail=""):
        res.append({"test": name, "result": "PASS" if bool(ok) else "FAIL", "detail": detail})

    def rejects(fn, decision):
        try:
            fn()
        except SeriesRejected as e:
            return e.decision == decision
        return False

    quiet = contextlib.redirect_stdout(io.StringIO())
    mds009 = [f"ST0{i}_MS009" for i in range(1, 6)]

    # 1-2 Not Eligible series never reach a model (individual paths)
    add("All five MS009 series are rejected from individual final modelling (Not Eligible, gate would pass)",
        all(rejects(lambda s=s: retrain_final(df, s), "Not Eligible") for s in mds009), "ST01..ST05_MS009")
    add("MS009 rejected from individual final forecasting (forecast_series)",
        all(rejects(lambda s=s: forecast_series(df, s), "Not Eligible") for s in mds009))
    add("Not Eligible series rejected from individual back-testing", rejects(lambda: run_backtest(df, "ST01_MS009"), "Not Eligible"))
    prep = prepare_training_data(df, "ST01_MS009", FINAL_ORIGIN)
    gate = assess_feasibility(prep, create_training_features(prep))[0]["status"]
    add("Eligibility and training feasibility are separate checks (MS009 gate = %s, yet it is rejected)" % gate,
        gate != "BLOCKED", f"feasibility {gate}")
    # 3 style-level: MS009 gets no back-test and no final model
    with quiet:
        summ, preds, fut = run_style(df, "MS009")
    add("Style-level run: no MS009 store is back-tested or retrained (no predictions, no forecasts)",
        preds.empty and fut.empty and (summ["final_status"] == "NOT ELIGIBLE").all(), repr(summ["final_status"].tolist()))
    # 4 no data at the origin
    add("Series without data at the back-test origin: SeriesRejected(NO_DATA_AT_ORIGIN), no IndexError",
        rejects(lambda: run_backtest(df, "ST01_MS006"), NO_DATA_AT_ORIGIN) and rejects(lambda: select_series(df, "ST01_MS006"), NO_DATA_AT_ORIGIN))
    try:
        with quiet:
            run_single_series(df, "ST01_MS006", output_dir=tempfile.gettempdir())
        graceful = False
    except SystemExit as e:
        graceful = "No Data At Origin" in str(e)
    add("Single-series report for a no-data series ends with a clear message", graceful)
    st_bt, _, _ = compute_eligibility(df, BACKTEST_ORIGIN, verbose=False)
    f6, t6, _ = backtest_one(df, "ST01_MS006", st_bt)
    add("Batch records NO_DATA_AT_ORIGIN for it", f6["bt_execution_status"] == "NO_DATA_AT_ORIGIN" and t6 is None)

    # 5 training-feasibility failure: Eligible (80 weeks > 78) but only 15 distinct targets -> BLOCKED
    one = df[(df.series_id == "ST01_MS001")]
    short = one[one.week_start_date >= one.week_start_date.min() + pd.Timedelta(weeks=11)].copy()
    st_s, _, _ = compute_eligibility(short, BACKTEST_ORIGIN, verbose=False)
    f5, t5, _ = backtest_one(short, "ST01_MS001", st_s)
    add("Eligible series that fails the feasibility gate is recorded BLOCKED_FEASIBILITY and gets no model",
        f5["bt_eligibility_status"] == ELIGIBLE and f5["bt_execution_status"] == "BLOCKED_FEASIBILITY" and t5 is None,
        f"{f5.get('bt_training_targets')} distinct targets")

    # 6 batch continues after a failure
    real = run_backtest

    def flaky(d, sid, *a, **k):
        if sid == "ST02_MS005":
            raise RuntimeError("injected failure")
        return real(d, sid, *a, **k)

    ids = ["ST01_MS001", "ST02_MS005", "ST03_MS005", "ST01_MS009", "ST01_MS006"]
    with tempfile.TemporaryDirectory() as tmp, quiet:
        globals()["run_backtest"] = flaky
        try:
            r = run_batch_backtest(df, tmp, only=ids)
        finally:
            globals()["run_backtest"] = real
    stat = {x["series_id"]: x["bt_execution_status"] for x in r["rows"]}
    add("Batch continues after an individual failure (failure recorded with its message, others SUCCESS)",
        stat == {"ST01_MS001": "SUCCESS", "ST02_MS005": "FAILED", "ST03_MS005": "SUCCESS",
                 "ST01_MS009": "REJECTED_NOT_ELIGIBLE", "ST01_MS006": "NO_DATA_AT_ORIGIN"}
        and "injected failure" in str(r["summary"].set_index("series_id").loc["ST02_MS005", "bt_error"]), str(stat))
    add("Back-test summary accounts for every requested series", set(r["summary"]["series_id"]) == set(ids))
    add("Exactly 13 back-test predictions per successful series, no duplicates",
        validate_forecast_table(r["predictions"]) == [] and r["predictions"]["series_id"].nunique() == 2)

    # 7 batch forecast: 13 per series, no duplicates, rejected excluded, final-only series flagged, ST01_MS001 unchanged
    ids2 = ["ST01_MS001", "ST03_MS030", "ST01_MS009"]
    with tempfile.TemporaryDirectory() as tmp, quiet:
        r2 = run_batch_forecast(df, tmp, only=ids2)
    fc = r2["forecasts"]
    sm = r2["summary"].set_index("series_id")
    add("Exactly 13 forecasts per successfully trained series, no duplicate records",
        validate_forecast_table(fc) == [] and fc.groupby("series_id").size().eq(13).all(), str(fc.groupby("series_id").size().to_dict()))
    add("Not Eligible MS009 series gets no forecast and is recorded REJECTED_NOT_ELIGIBLE",
        "ST01_MS009" not in set(fc.series_id) and sm.loc["ST01_MS009", "final_execution_status"] == "REJECTED_NOT_ELIGIBLE")
    add("Final-only series records Backtest status 'Not Available', a reason, feasibility and model status",
        sm.loc["ST03_MS030", "backtest_status"] == "Not Available" and len(str(sm.loc["ST03_MS030", "backtest_unavailable_reason"])) > 10
        and sm.loc["ST03_MS030", "final_model_status"] in ("STANDARD", "EXPERIMENTAL")
        and sm.loc["ST03_MS030", "final_feasibility_status"] == sm.loc["ST03_MS030", "final_model_status"],
        f"{sm.loc['ST03_MS030', 'final_model_status']}: {sm.loc['ST03_MS030', 'backtest_unavailable_reason'][:60]}")
    ref = pd.read_csv(PROJECT_DIR / "regression_reference" / "single_series_ST01_MS001" / "final_forecast_2028Q1.csv")
    mine = fc[fc.series_id == "ST01_MS001"].round(3).sort_values("target_week")
    add("Batch forecast for ST01_MS001 equals the verified single-series forecast",
        np.allclose(mine["lightgbm"].values, ref["lightgbm"].values, rtol=0, atol=1e-9))

    # 8 portfolio metrics on a hand-checkable table
    def mk(sid, actual, fc_, weeks=13, store="ST01", div="Men"):
        return pd.DataFrame({"series_id": sid, "store_id": store, "division_name": div, "department_name": "D",
                             "target_week": pd.date_range("2026-10-05", periods=13, freq="7D"),
                             "actual_units": [actual] * weeks + [np.nan] * (13 - weeks),
                             "lightgbm": fc_, "baseline_seasonal_naive_104": actual, "baseline_mean_52": actual})
    syn = pd.concat([mk("A", 10, 12), mk("B", 20, 15), mk("C", 10, 100, weeks=12)], ignore_index=True)
    pm = portfolio_metrics(syn)
    row = pm[(pm.group_level == "ALL") & (pm.model == "lightgbm")].iloc[0]
    exp_seasonal = 100 * (26 + 65) / (130 + 260)                                    # C (partial) excluded
    exp_weekly = 100 * (13 * 2 + 13 * 5 + 12 * 90) / (130 + 260 + 120)              # all observed weeks
    add("Portfolio seasonal WAPE uses complete series only (23.33%), weekly WAPE all observed weeks",
        np.isclose(row["seasonal_WAPE_%"], exp_seasonal) and np.isclose(row["weekly_WAPE_%"], exp_weekly)
        and row["series_full_season"] == 2 and row["series_partial_excluded_from_seasonal"] == 1,
        f"seasonal {row['seasonal_WAPE_%']:.2f} (expected {exp_seasonal:.2f}), weekly {row['weekly_WAPE_%']:.2f} (expected {exp_weekly:.2f})")
    # 9 duplicates are detected
    dupl = pd.concat([fc, fc.iloc[[0]]], ignore_index=True)
    add("Duplicate forecast records are detected", len(validate_forecast_table(dupl)) >= 1 and validate_forecast_table(fc) == [])
    return pd.DataFrame(res)
