"""
evaluation.py - metrics, back-test, baseline comparison, leakage tests and report writers.

Moved unchanged from backtest_single_series.py. run_backtest lives here (not in forecasting.py) because it
needs the evaluation functions, and forecasting.py must not import evaluation.py (no circular import).
Output folders are now parameters (default: config.OUTPUT_DIR).
"""
import contextlib
import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from config import (BACKTEST_ORIGIN, CUTOFF_DATE, FINAL_ORIGIN, HORIZONS, OUTPUT_DIR, PROJECT_DIR,  # noqa: F401
                    VAL_END, VAL_START)
from eligibility import compute_eligibility, save_outputs
from forecasting import (FEATURE_DOC, FEATURES_BASE, FEATURES_HOLIDAY, HOLIDAY_BY_WEEK, HOLIDAY_NAMES,  # noqa: F401
                         MODEL_FEATURES, assess_feasibility, baseline_forecasts, create_features,
                         create_forecast_features, create_training_features, forecast_future,
                         prepare_training_data, predict, retrain_final, select_series, to_model_matrix,
                         train_model)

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


def run_single_series(df, series_id=None, output_dir=OUTPUT_DIR, skip_tests=False):
    """Full single-series report: back-test, ablation, final forecast, outputs, leakage tests (old main() body)."""
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    if series_id and not (df.series_id == series_id).any():
        raise SystemExit(f"Unknown series '{series_id}'. Use <store>_<style>, e.g. ST02_MS005, or --style MS005.")
    sid, row, n_full = select_series(df, series_id)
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
