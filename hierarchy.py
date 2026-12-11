"""
hierarchy.py - LightGBM forecasting above the master-style level (class, subclass, department, division).

Design (reuses the corrected modules; forecasting.py / evaluation.py / eligibility.py are NOT modified):
  * Historical sales are aggregated to Store x Node x Week from the master-style rows. The aggregated table has the
    SAME schema the single-series pipeline already understands (node id in `master_style_id`), so the existing
    eligibility, feature, feasibility, LightGBM, back-test and evaluation functions run on it unchanged.
  * Class and subclass: one separate LightGBM per Store x Node (8x5 = 40 and 16x5 = 80 candidates).
  * Department and division: NO model. Forecast = sum of the class forecasts (department) and of the department
    forecasts (division), per store and target week, with completeness tracking.
  * Scope and completeness (per store, node, week):
        expected child   = master style whose selling window includes the week (launched, product_eligible_flag = 1)
        observed child   = expected child with a non-NULL units_sold record
        complete week    = observed children == expected children
    A week with a missing child is INCOMPLETE: its aggregate is NOT treated as an actual (units_sold = NaN, the partial
    sum is kept in `units_partial_sum` for inspection). Missing is never turned into zero.
  * Business scope vs technical forecastability: a master style that is individually Not Eligible stays in every
    aggregate (its sales are real). Only the selling window (pre-launch / outside the eligibility dates / flag 0)
    removes a style-week from the aggregate. In this dataset no style-week is outside business scope except pre-launch.
  * Origin purity: the node table for an origin only contains master styles LAUNCHED on or before that origin
    (scope = what the business knew then). Actuals of styles launched later are reported separately
    (`actual_units_all_scope`) and are never used for training or for the primary metrics.
"""
import contextlib
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import BACKTEST_ORIGIN, ELIGIBLE, FINAL_ORIGIN, HORIZONS, OUTPUT_DIR, VAL_END, VAL_START
from eligibility import SeriesRejected, compute_eligibility
from forecasting import MODEL_FEATURES
from evaluation import (_corrupt_after, _run_loop, backtest_one, forecast_one, round_numeric, run_backtest,
                        validate_forecast_table)

HIER_DIR_NAME = "hierarchy"
MODEL_LEVELS = ["class", "subclass"]
ROLLUP_LEVELS = ["department", "division"]
ALL_LEVELS = MODEL_LEVELS + ROLLUP_LEVELS
MODELS = ["lightgbm", "baseline_seasonal_naive_104", "baseline_mean_52"]

# level -> (id column, name column, parent levels from the node upward)
LEVEL_SPEC = {
    "subclass": ("subclass_id", "subclass_name", ["class", "department", "division"]),
    "class": ("class_id", "class_name", ["department", "division"]),
    "department": ("department_id", "department_name", ["division"]),
    "division": ("division_id", "division_name", []),
}
NAME_COLUMNS = ["division_name", "department_name", "class_name", "subclass_name"]
CHILD_LEVEL = {"department": "class", "division": "department"}          # roll-up children
ID_COLUMNS = ["level", "node_id", "node_name", "store_id", "store_name"]


# =============================================================================
# 1. NODE ATTRIBUTES AND AGGREGATION
# =============================================================================
def node_info(df, level):
    """node_id -> name and parent ids/names (static hierarchy attributes)."""
    id_c, name_c, parents = LEVEL_SPEC[level]
    cols = [id_c, name_c] + [c for p in parents for c in LEVEL_SPEC[p][:2]]
    info = df[cols].drop_duplicates().rename(columns={id_c: "node_id", name_c: "node_name"})
    if info["node_id"].duplicated().any():
        raise ValueError(f"{level}: a node id maps to more than one parent/name")
    return info.set_index("node_id").sort_index()


def style_scope_table(df, scope_origin):
    """One row per Store x master style launched on/before scope_origin, with its selling window and hierarchy."""
    keys = ["store_id", "master_style_id"]
    hier = ["division_id", "department_id", "class_id", "subclass_id"]
    st = df.groupby(keys).agg(launch=("launch_date", "min"), elig_start=("eligibility_start_date", "min"),
                              elig_end=("eligibility_end_date", "max"), **{h: (h, "first") for h in hier}).reset_index()
    return st[st["launch"] <= scope_origin].reset_index(drop=True)


def style_week_calendar(df, scope_origin):
    """Store x style x week with `expected` (in selling window, record not flagged ineligible) and `observed`."""
    st = style_scope_table(df, scope_origin)
    weeks = pd.DataFrame({"week_start_date": pd.date_range(df.week_start_date.min(), df.week_start_date.max(), freq="7D")})
    cal = st.merge(weeks, how="cross")
    rec = df[["store_id", "master_style_id", "week_start_date", "product_eligible_flag", "units_sold"]].copy()
    rec["record_present"] = True
    cal = cal.merge(rec, on=["store_id", "master_style_id", "week_start_date"], how="left")
    cal["record_present"] = cal["record_present"].notna()
    in_window = (cal.week_start_date >= cal.elig_start) & (
        cal.elig_end.isna() | (cal.week_start_date + pd.Timedelta(days=6) <= cal.elig_end))
    cal["expected"] = in_window & ~(cal.record_present & cal.product_eligible_flag.eq(0))
    cal["observed"] = cal.expected & cal.record_present & cal.units_sold.notna()
    cal["units_obs"] = cal.units_sold.where(cal.observed)
    return cal


def build_node_frame(df, level, scope_origin):
    """
    Store x Node x Week table for the products launched on/before `scope_origin`, in the schema the existing
    pipeline expects (node id in `master_style_id`). units_sold is the COMPLETE-week sum, NaN otherwise.
    """
    id_c = LEVEL_SPEC[level][0]
    cal = style_week_calendar(df, scope_origin)
    g = cal[cal.expected].groupby(["store_id", id_c, "week_start_date"]).agg(
        expected_children=("expected", "sum"), observed_children=("observed", "sum"),
        units_partial_sum=("units_obs", "sum")).reset_index()
    g["completeness_pct"] = 100 * g.observed_children / g.expected_children
    g["agg_status"] = np.where(g.observed_children == g.expected_children, "COMPLETE", "INCOMPLETE")
    g["units_sold"] = g.units_partial_sum.where(g.agg_status == "COMPLETE")
    launch = cal[cal.expected].groupby(["store_id", id_c]).launch.min().rename("launch_date").reset_index()
    g = g.merge(launch, on=["store_id", id_c])
    info = node_info(df, level)
    stores = df[["store_id", "store_name"]].drop_duplicates()
    g = g.merge(stores, on="store_id").rename(columns={id_c: "master_style_id"})
    g["master_style_name"] = g["master_style_id"].map(info["node_name"])
    g[LEVEL_SPEC[level][1]] = g["master_style_name"]        # the node's own name column
    for p in LEVEL_SPEC[level][2]:                          # parent names; levels below the node stay "-"
        g[LEVEL_SPEC[p][1]] = g["master_style_id"].map(info[LEVEL_SPEC[p][1]])
    for c in NAME_COLUMNS:
        if c not in g:
            g[c] = "-"
    g["series_id"] = g["store_id"] + "_" + g["master_style_id"]
    g["eligibility_start_date"] = g["launch_date"]
    g["eligibility_end_date"] = pd.NaT
    g["product_eligible_flag"] = 1                          # every row here is an in-scope node-week
    g["stockout_flag"] = 0                                  # stockouts are not defined for an aggregate
    return g.sort_values(["series_id", "week_start_date"]).reset_index(drop=True)


def historical_table(df, level):
    """historical_sales.csv: full history with children counts / completeness; back-test-scope actuals alongside."""
    final = build_node_frame(df, level, FINAL_ORIGIN)
    bt = build_node_frame(df, level, BACKTEST_ORIGIN)[["series_id", "week_start_date", "expected_children",
                                                       "observed_children", "units_sold"]]
    bt = bt.rename(columns={"expected_children": "expected_children_bt_scope", "units_sold": "units_sold_bt_scope",
                            "observed_children": "observed_children_bt_scope"})
    h = final.merge(bt, on=["series_id", "week_start_date"], how="left")
    h["level"] = level
    h = h.rename(columns={"master_style_id": "node_id", "master_style_name": "node_name"})
    cols = ["level", "node_id", "node_name", "store_id", "store_name", "series_id"] + \
           [c for c in NAME_COLUMNS if c in h] + ["week_start_date", "launch_date", "expected_children",
           "observed_children", "completeness_pct", "agg_status", "units_sold", "units_partial_sum",
           "expected_children_bt_scope", "observed_children_bt_scope", "units_sold_bt_scope"]
    return h[cols]


# =============================================================================
# 2. IDENTIFIERS FOR OUTPUT TABLES
# =============================================================================
def node_series_table(df, level):
    """series_id -> id columns for forecast tables (level, node, store, parents)."""
    info = node_info(df, level)
    stores = df[["store_id", "store_name"]].drop_duplicates()
    rows = stores.merge(info.reset_index(), how="cross")
    rows["series_id"] = rows.store_id + "_" + rows.node_id
    rows["level"] = level
    parents = [c for p in LEVEL_SPEC[level][2] for c in LEVEL_SPEC[p][:2]]
    return rows.set_index("series_id")[ID_COLUMNS + parents]


def with_ids(table, ids):
    t = table.merge(ids.reset_index(), on="series_id", how="left")
    lead = ["series_id"] + [c for c in ids.columns]
    return t[lead + [c for c in t.columns if c not in lead]]


# =============================================================================
# 3. MODEL LEVELS (class, subclass): one LightGBM per Store x Node
# =============================================================================
def run_model_level(df, level, only=None):
    """Back-test (origin 2025-09-29) and final forecast (origin 2026-12-28) for every Store x Node at `level`."""
    t0 = time.perf_counter()
    ids = node_series_table(df, level)
    node_bt = build_node_frame(df, level, BACKTEST_ORIGIN)
    node_final = build_node_frame(df, level, FINAL_ORIGIN)
    with contextlib.redirect_stdout(io.StringIO()):
        status_bt, _, _ = compute_eligibility(node_bt, BACKTEST_ORIGIN, verbose=False)
        status_final, _, _ = compute_eligibility(node_final, FINAL_ORIGIN, verbose=False)
    wanted = sorted(ids.index)
    if only:
        sel = {s.strip().upper() for s in only}
        wanted = [s for s in wanted if s in sel]
    print(f"\n=== {level.upper()}: {len(ids)} candidates | Eligible at {BACKTEST_ORIGIN:%Y-%m-%d}: "
          f"{int((status_bt.forecastability_status == ELIGIBLE).sum())} | at {FINAL_ORIGIN:%Y-%m-%d}: "
          f"{int((status_final.forecastability_status == ELIGIBLE).sum())} | processing {len(wanted)}")
    bt_tables, bt_metrics, fc_tables = [], [], []

    def bt_work(sid):
        fields, table, metrics = backtest_one(node_bt, sid, status_bt)
        if table is not None:
            bt_tables.append(table)
            bt_metrics.append(metrics.assign(series_id=sid))
        return fields

    def fc_work(sid):
        fields, future = forecast_one(node_final, sid, status_final, status_bt)
        if future is not None:
            fc_tables.append(future)
        return fields

    print(" back-test:")
    bt_rows = _run_loop(wanted, bt_work, "bt")
    print(" final forecast:")
    fc_rows = _run_loop(wanted, fc_work, "final")

    pred = pd.concat(bt_tables, ignore_index=True) if bt_tables else pd.DataFrame()
    if len(pred):
        pred = add_actual_scope_columns(pred, node_bt, node_final)
        pred = with_ids(pred, ids)
    metrics = pd.concat(bt_metrics, ignore_index=True) if bt_metrics else pd.DataFrame()
    if len(metrics):
        metrics = with_ids(metrics.drop(columns=["best_on_seasonal_WAPE"]), ids)
        metrics.insert(len(ID_COLUMNS) + 1, "role", np.where(metrics.model == "lightgbm", "official_model", "benchmark_only"))
    future = pd.concat(fc_tables, ignore_index=True) if fc_tables else pd.DataFrame()
    if len(future):
        future = with_ids(future, ids)
    summary = execution_summary(ids, bt_rows, fc_rows, node_bt, node_final, df, level)
    return {"level": level, "ids": ids, "node_bt": node_bt, "node_final": node_final, "status_bt": status_bt,
            "status_final": status_final, "predictions": pred, "metrics": metrics, "future": future,
            "summary": summary, "seconds": time.perf_counter() - t0}


def add_actual_scope_columns(pred, node_bt, node_final):
    """Actual completeness (primary actual = products known at the origin) and the all-launched-products actual."""
    a = node_bt[["series_id", "week_start_date", "expected_children", "observed_children"]].rename(
        columns={"week_start_date": "target_week", "expected_children": "actual_children_expected",
                 "observed_children": "actual_children_observed"})
    b = node_final[["series_id", "week_start_date", "units_sold"]].rename(
        columns={"week_start_date": "target_week", "units_sold": "actual_units_all_scope"})
    return pred.merge(a, on=["series_id", "target_week"], how="left").merge(b, on=["series_id", "target_week"], how="left")


def execution_summary(ids, bt_rows, fc_rows, node_bt, node_final, df, level):
    s = pd.DataFrame(bt_rows).merge(pd.DataFrame(fc_rows), on="series_id", how="outer")
    out = ids.reset_index().merge(s, on="series_id", how="inner")
    out["children_at_final_origin"] = out.series_id.map(
        node_final.groupby("series_id").expected_children.last())
    out["children_at_backtest_origin"] = out.series_id.map(
        node_bt[node_bt.week_start_date <= BACKTEST_ORIGIN].groupby("series_id").expected_children.last())
    inc = node_bt[node_bt.week_start_date <= BACKTEST_ORIGIN].groupby("series_id").agg_status.apply(lambda x: (x != "COMPLETE").sum())
    out["incomplete_weeks_at_backtest_origin"] = out.series_id.map(inc)
    return out


# =============================================================================
# 4. ROLL-UP LEVELS (department, division): sums of child forecasts, no model
# =============================================================================
def rollup(child_pred, df, parent_level, value_cols, key_cols):
    """
    Sum child forecasts into the parent for every store and target week. A parent-week is COMPLETE only if every
    child node has a forecast for that store and week; otherwise it is flagged INCOMPLETE (the sum is then
    over the available children only and is NOT evaluated or presented as a full forecast).
    """
    child_level = CHILD_LEVEL[parent_level]
    p_id = LEVEL_SPEC[parent_level][0]
    c_id = LEVEL_SPEC[child_level][0]
    expected = df[[p_id, c_id]].drop_duplicates().groupby(p_id)[c_id].nunique().rename("children_expected")
    c = child_pred[child_pred["rollup_complete"]] if "rollup_complete" in child_pred else child_pred
    parent_map = df[[c_id, p_id]].drop_duplicates().set_index(c_id)[p_id]
    c = c.assign(node_parent=c["node_id"].map(parent_map))
    g = c.groupby(["store_id", "node_parent"] + key_cols, as_index=False).agg(
        children_available=("node_id", "nunique"), **{v: (v, lambda x: x.sum(min_count=1)) for v in value_cols})
    g = g.rename(columns={"node_parent": "node_id"})
    g["children_expected"] = g.node_id.map(expected)
    g["completeness_pct"] = 100 * g.children_available / g.children_expected
    g["rollup_complete"] = g.children_available == g.children_expected
    return g


def build_rollups(model_result_class, df, stage, node_frames):
    """
    stage 'bt'  : class predictions (+baselines) -> department -> division, with the matching actuals.
    stage 'final': class future forecasts -> department -> division.
    Returns {'department': table, 'division': table}.
    """
    cls = model_result_class["predictions"] if stage == "bt" else model_result_class["future"]
    out = {}
    if cls is None or len(cls) == 0:
        return {lvl: pd.DataFrame() for lvl in ROLLUP_LEVELS}
    values = MODELS if stage == "bt" else ["lightgbm"]
    keys = ["model_origin", "target_week", "horizon"]
    child = cls.assign(rollup_complete=True)
    for lvl in ROLLUP_LEVELS:
        r = rollup(child, df, lvl, values, keys)
        info = node_info(df, lvl)
        stores = df[["store_id", "store_name"]].drop_duplicates()
        r = r.merge(stores, on="store_id")
        r["level"] = lvl
        r["node_name"] = r.node_id.map(info.node_name)
        r["series_id"] = r.store_id + "_" + r.node_id
        for p in LEVEL_SPEC[lvl][2]:
            r[LEVEL_SPEC[p][0]] = r.node_id.map(info[LEVEL_SPEC[p][0]])
            r[LEVEL_SPEC[p][1]] = r.node_id.map(info[LEVEL_SPEC[p][1]])
        if stage == "bt":
            actual = node_frames[lvl][["series_id", "week_start_date", "units_sold", "expected_children",
                                       "observed_children"]].rename(columns={
                "week_start_date": "target_week", "units_sold": "actual_units",
                "expected_children": "actual_children_expected", "observed_children": "actual_children_observed"})
            r = r.merge(actual, on=["series_id", "target_week"], how="left")
            r["actual_status"] = np.where(r.actual_units.notna(), "observed", "incomplete_or_missing")
        r["rollup_status"] = np.where(r.rollup_complete, "COMPLETE", "INCOMPLETE")
        # an INCOMPLETE roll-up is not a forecast of the whole node: keep the partial sum visible but out of evaluation
        child = r.copy()
        out[lvl] = r
    return out


def rollup_metrics(preds):
    """Per-series metrics for a roll-up level (complete roll-ups with an observed actual only)."""
    from evaluation import compare_with_baselines
    rows = []
    ok = preds[preds.rollup_complete]
    for sid, g in ok.groupby("series_id"):
        g = g.sort_values("target_week")
        m = compare_with_baselines(g.assign(actual_units=g.actual_units))
        m["series_id"] = sid
        rows.append(m)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["series_id", "model"])


def rollup_summary(level, ids, bt_roll, fc_roll):
    out = ids.reset_index()
    def stat(r, name):
        if r is None or not len(r):
            return pd.DataFrame(columns=["series_id"])
        g = r.groupby("series_id").agg(**{f"{name}_weeks": ("target_week", "nunique"),
                                         f"{name}_complete_weeks": ("rollup_complete", "sum"),
                                         f"{name}_min_completeness_pct": ("completeness_pct", "min"),
                                         f"{name}_children_expected": ("children_expected", "max")}).reset_index()
        return g
    out = out.merge(stat(bt_roll, "bt"), on="series_id", how="left").merge(stat(fc_roll, "final"), on="series_id", how="left")
    for n in ("bt", "final"):
        out[f"{n}_execution_status"] = np.where(out.get(f"{n}_complete_weeks", pd.Series(0, index=out.index)).fillna(0) == len(HORIZONS),
                                                "SUCCESS_ROLLUP_COMPLETE", "INCOMPLETE_ROLLUP")
    return out


# =============================================================================
# 5. EVALUATION AT LEVEL (pooled from actuals and forecasts at that level)
# =============================================================================
def pooled_metrics(preds, model):
    """Pooled over all series/weeks at a level: never an average of lower-level WAPEs."""
    ok = preds.dropna(subset=["actual_units", model])
    if ok.empty:
        return {}
    full = ok.groupby("series_id").filter(lambda g: len(g) == len(HORIZONS))
    seas = full.groupby("series_id")[["actual_units", model]].sum()
    a, f = ok["actual_units"].to_numpy(float), ok[model].to_numpy(float)
    err, pos = f - a, a > 0
    return {"series_with_predictions": preds.series_id.nunique(), "series_full_season": len(seas),
            "prediction_rows_evaluated": len(ok), "seasonal_WAPE_%": 100 * (seas[model] - seas.actual_units).abs().sum() / seas.actual_units.sum()
            if len(seas) and seas.actual_units.sum() > 0 else np.nan,
            "weekly_WAPE_%": 100 * np.abs(err).sum() / a.sum(), "MAPE_%": 100 * np.mean(np.abs(err[pos]) / a[pos]),
            "MAE": np.abs(err).mean(), "RMSE": float(np.sqrt((err ** 2).mean())), "bias_%": 100 * err.sum() / a.sum(),
            "actual_season_total": a.sum(), "forecast_season_total": f.sum()}


def accuracy_summary(level_preds, master_path=None):
    """hierarchy_accuracy_summary.csv: one row per level x model. `level_preds` = {level: prediction table}."""
    rows = []
    items = list(level_preds.items())
    if master_path is not None and Path(master_path).exists():
        m = pd.read_csv(master_path, parse_dates=["target_week"])
        items = [("master_style", m)] + items
    for level, p in items:
        if p is None or not len(p):
            continue
        p = p[p["rollup_complete"]] if "rollup_complete" in p else p
        for model in MODELS:
            r = pooled_metrics(p, model)
            if r:
                rows.append({"level": level, "model": model, "role": "official_model" if model == "lightgbm" else "benchmark_only", **r})
    return pd.DataFrame(rows)


# =============================================================================
# 6. HIERARCHY CONSISTENCY (measured, never corrected)
# =============================================================================
def style_forecast_tables(batch_dir):
    """Read-only: the V1 master-style forecasts (back-test and future)."""
    bt = pd.read_csv(Path(batch_dir) / "backtest_predictions.csv", parse_dates=["target_week"])
    fc = pd.read_csv(Path(batch_dir) / "future_forecasts.csv", parse_dates=["target_week"])
    return bt, fc


def consistency_detail(direct, children, parent_id_col, expected_children, comparison, stage):
    """direct: node forecasts (store, node_id, target_week, lightgbm); children: lower-level forecasts with parent col."""
    c = children.groupby(["store_id", parent_id_col, "target_week"], as_index=False).agg(
        children_sum=("lightgbm", "sum"), children_available=("lightgbm", "size"))
    c = c.rename(columns={parent_id_col: "node_id"})
    d = direct[["store_id", "node_id", "node_name", "target_week", "lightgbm"]].rename(columns={"lightgbm": "direct_forecast"})
    m = d.merge(c, on=["store_id", "node_id", "target_week"], how="left")
    m["children_available"] = m.children_available.fillna(0).astype(int)
    m["children_expected"] = m.apply(lambda r: expected_children(r.store_id, r.node_id, r.target_week), axis=1)
    m["children_complete"] = m.children_available == m.children_expected
    m["difference"] = m.direct_forecast - m.children_sum
    m["difference_pct_of_direct"] = 100 * m.difference / m.direct_forecast.where(m.direct_forecast > 0)
    m.insert(0, "comparison", comparison)
    m.insert(1, "stage", stage)
    return m


def consistency_report(df, class_res, sub_res, batch_dir):
    """Class vs sum of subclasses, class vs sum of master styles, subclass vs sum of master styles."""
    bt_styles, fc_styles = style_forecast_tables(batch_dir)
    hier = df[["master_style_id", "subclass_id", "class_id"]].drop_duplicates().set_index("master_style_id")
    n_sub_per_class = df[["class_id", "subclass_id"]].drop_duplicates().groupby("class_id").size()
    styles_per = {"class": df[["class_id", "master_style_id"]].drop_duplicates().groupby("class_id").size(),
                  "subclass": df[["subclass_id", "master_style_id"]].drop_duplicates().groupby("subclass_id").size()}
    launch = df.groupby("master_style_id").launch_date.min()
    rows = []
    for stage, cpred, spred, sty, origin in (("backtest", class_res["predictions"], sub_res["predictions"], bt_styles, BACKTEST_ORIGIN),
                                             ("future", class_res["future"], sub_res["future"], fc_styles, FINAL_ORIGIN)):
        if not len(cpred) or not len(spred):
            continue
        known = [s for s in launch.index if launch[s] <= origin]       # styles in scope at that origin
        spc = df[df.master_style_id.isin(known)][["class_id", "master_style_id"]].drop_duplicates().groupby("class_id").size()
        sps = df[df.master_style_id.isin(known)][["subclass_id", "master_style_id"]].drop_duplicates().groupby("subclass_id").size()
        sub = spred.assign(class_id=spred.node_id.map(df[["subclass_id", "class_id"]].drop_duplicates().set_index("subclass_id").class_id))
        sty = sty.assign(subclass_id=sty.master_style_id.map(hier.subclass_id), class_id=sty.master_style_id.map(hier.class_id))
        rows.append(consistency_detail(cpred, sub, "class_id", lambda s, n, w: n_sub_per_class[n], "class_vs_subclasses", stage))
        rows.append(consistency_detail(cpred, sty, "class_id", lambda s, n, w, spc=spc: spc[n], "class_vs_master_styles", stage))
        rows.append(consistency_detail(spred, sty, "subclass_id", lambda s, n, w, sps=sps: sps[n], "subclass_vs_master_styles", stage))
    detail = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    summ = []
    for (comp, stage, complete), g in (detail.assign(children_complete=detail.children_complete)
                                       .groupby(["comparison", "stage", "children_complete"])):
        g = g.dropna(subset=["children_sum"])
        if g.empty:
            continue
        summ.append({"comparison": comp, "stage": stage, "all_children_forecast": bool(complete), "node_weeks": len(g),
                     "direct_total": g.direct_forecast.sum(), "children_total": g.children_sum.sum(),
                     "net_difference_%_of_direct": 100 * g.difference.sum() / g.direct_forecast.sum(),
                     "mean_abs_weekly_difference_%": 100 * g.difference.abs().sum() / g.direct_forecast.sum()})
    return detail, pd.DataFrame(summ)


# =============================================================================
# 7. DRIVER AND OUTPUT FILES
# =============================================================================
def _write(frame, path, nd=3):
    path.parent.mkdir(parents=True, exist_ok=True)
    round_numeric(frame, nd).to_csv(path, index=False)


def run_hierarchy(df, levels, output_dir=OUTPUT_DIR, only=None, batch_dir=None):
    """Run the requested hierarchy levels. Department/division need class results (computed in memory)."""
    t0 = time.perf_counter()
    root = Path(output_dir) / HIER_DIR_NAME
    levels = ALL_LEVELS if "all" in levels else levels
    results, level_preds = {}, {}
    need_class = any(l in levels for l in ["class", "department", "division"])
    need_sub = "subclass" in levels
    if need_class:
        results["class"] = run_model_level(df, "class", only)
    if need_sub:
        results["subclass"] = run_model_level(df, "subclass", only)
    for lvl in MODEL_LEVELS:
        if lvl in results and lvl in levels:
            r, d = results[lvl], root / lvl
            _write(historical_table(df, lvl), d / "historical_sales.csv")
            _write(r["predictions"], d / "backtest_predictions.csv")
            _write(r["metrics"], d / "evaluation_metrics.csv", 4)
            _write(r["future"], d / "future_forecasts.csv")
            _write(r["summary"], d / "execution_summary.csv")
            level_preds[lvl] = r["predictions"]
    if any(l in levels for l in ROLLUP_LEVELS):
        frames = {l: build_node_frame(df, l, BACKTEST_ORIGIN) for l in ROLLUP_LEVELS}
        bt_roll = build_rollups(results["class"], df, "bt", frames)
        fc_roll = build_rollups(results["class"], df, "final", frames)
        for lvl in ROLLUP_LEVELS:
            if lvl not in levels:
                continue
            d = root / lvl
            ids = node_series_table(df, lvl)
            b, f = bt_roll[lvl], fc_roll[lvl]
            _write(historical_table(df, lvl), d / "historical_sales.csv")
            id_cols = ["series_id", "level", "node_id", "node_name", "store_id", "store_name"] + \
                      [LEVEL_SPEC[p][i] for p in LEVEL_SPEC[lvl][2] for i in (1,)]
            bt_cols = id_cols + ["model_origin", "target_week", "horizon", "rollup_status", "children_expected",
                                 "children_available", "completeness_pct", "lightgbm", "actual_units", "actual_status",
                                 "actual_children_expected", "actual_children_observed",
                                 "baseline_seasonal_naive_104", "baseline_mean_52"]
            _write(b[bt_cols] if len(b) else b, d / "backtest_predictions.csv")
            _write(rollup_metrics(b).merge(ids.reset_index(), on="series_id") if len(b) else b, d / "evaluation_metrics.csv", 4)
            _write(f[id_cols + ["model_origin", "target_week", "horizon", "rollup_status", "children_expected",
                                "children_available", "completeness_pct", "lightgbm"]] if len(f) else f, d / "future_forecasts.csv")
            _write(rollup_summary(lvl, ids, b, f), d / "execution_summary.csv")
            level_preds[lvl] = b
            results[lvl] = {"predictions": b, "future": f, "ids": ids}
    bdir = batch_dir or (Path(OUTPUT_DIR) / "batch")
    acc = accuracy_summary(level_preds, Path(bdir) / "backtest_predictions.csv")
    _write(acc, root / "hierarchy_accuracy_summary.csv", 4)
    if "class" in results and "subclass" in results and (Path(bdir) / "backtest_predictions.csv").exists():
        detail, csum = consistency_report(df, results["class"], results["subclass"], bdir)
        _write(detail, root / "hierarchy_consistency_detail.csv")
        _write(csum, root / "hierarchy_consistency_summary.csv", 3)
        results["consistency_summary"] = csum
    results["accuracy"] = acc
    results["seconds"] = time.perf_counter() - t0
    print(f"\nSaved hierarchy outputs in {root}  ({results['seconds']:.1f} s)")
    return results


# =============================================================================
# 8. TESTS
# =============================================================================
def run_hierarchy_tests(df):
    """Aggregation correctness, completeness, scope, leakage, eligibility enforcement and roll-up exactness."""
    res = []

    def add(name, ok, detail=""):
        res.append({"test": name, "result": "PASS" if bool(ok) else "FAIL", "detail": detail})

    quiet = contextlib.redirect_stdout(io.StringIO())
    final = {l: build_node_frame(df, l, FINAL_ORIGIN) for l in ALL_LEVELS}
    bt = {l: build_node_frame(df, l, BACKTEST_ORIGIN) for l in ALL_LEVELS}

    # 1. complete aggregate weeks equal an independent sum of the master-style rows
    for lvl in ALL_LEVELS:
        id_c = LEVEL_SPEC[lvl][0]
        ref = df.groupby(["store_id", id_c, "week_start_date"]).units_sold.sum().rename("ref")
        n = final[lvl][final[lvl].agg_status == "COMPLETE"].merge(
            ref.reset_index().rename(columns={id_c: "master_style_id"}), on=["store_id", "master_style_id", "week_start_date"])
        add(f"{lvl}: COMPLETE weeks equal the independent sum of master-style rows", (n.units_sold == n.ref).all() and len(n) > 0,
            f"{len(n)} node-weeks")
    # 2. missing is never zero: every INCOMPLETE week has NaN units; no COMPLETE week contains a NULL child
    for lvl in ALL_LEVELS:
        n = final[lvl]
        add(f"{lvl}: INCOMPLETE weeks have NaN units (missing is never zero-filled)",
            n.loc[n.agg_status != "COMPLETE", "units_sold"].isna().all() and (n.units_sold.notna() == (n.agg_status == "COMPLETE")).all(),
            f"{int((n.agg_status != 'COMPLETE').sum())} incomplete node-weeks")
    nulls = df[df.units_sold.isna()][["store_id", "class_id", "week_start_date"]].drop_duplicates()
    hit = final["class"].merge(nulls.rename(columns={"class_id": "master_style_id"}), on=["store_id", "master_style_id", "week_start_date"])
    add("class: every master-style NULL week makes its class-week INCOMPLETE", (hit.agg_status == "INCOMPLETE").all() and len(hit) > 0, f"{len(hit)} class-weeks")
    # 3. data-start gap: styles launched earlier but with no records are expected, so those class-weeks are INCOMPLETE
    cal = style_week_calendar(df, FINAL_ORIGIN)
    absent = cal[cal.expected & ~cal.record_present][["store_id", "class_id", "week_start_date"]].drop_duplicates()
    hit = final["class"].merge(absent.rename(columns={"class_id": "master_style_id"}), on=["store_id", "master_style_id", "week_start_date"])
    add("class: weeks with an expected child but NO record are INCOMPLETE", (hit.agg_status == "INCOMPLETE").all() and len(hit) > 0, f"{len(hit)} class-weeks")
    # 4. pre-launch exclusion and origin scope: MS042 launches 2026-10-05, after the back-test origin
    cls42 = df[df.master_style_id == "MS042"].class_id.iloc[0]
    f, b = final["class"], bt["class"]
    fa = f[(f.series_id == f"ST01_{cls42}") & (f.week_start_date == "2026-09-28")].expected_children.iloc[0]
    fb = f[(f.series_id == f"ST01_{cls42}") & (f.week_start_date == "2026-10-05")].expected_children.iloc[0]
    ba = b[(b.series_id == f"ST01_{cls42}") & (b.week_start_date == "2026-10-05")].expected_children.iloc[0]
    add("pre-launch style excluded before launch and from the back-test scope (MS042)", fb == fa + 1 and ba == fa, f"expected children {fa} -> {fb}; back-test scope {ba}")
    # 5. business scope vs technical forecastability: individually Not Eligible styles stay in the aggregate
    cls9 = df[df.master_style_id == "MS009"].class_id.iloc[0]
    n_styles = df[df.class_id == cls9].master_style_id.nunique()
    last = f[(f.series_id == f"ST01_{cls9}")].expected_children.iloc[-1]
    add("individually Not Eligible styles (MS009) remain in their class aggregate", last == n_styles, f"{last} of {n_styles} styles expected")
    # 6. node tables for an origin do not depend on anything after the origin
    bad = _corrupt_after(df, BACKTEST_ORIGIN)
    for lvl in MODEL_LEVELS:
        a = build_node_frame(df, lvl, BACKTEST_ORIGIN)
        c = build_node_frame(bad, lvl, BACKTEST_ORIGIN)
        a, c = a[a.week_start_date <= BACKTEST_ORIGIN], c[c.week_start_date <= BACKTEST_ORIGIN]
        add(f"{lvl}: node table up to the origin is unchanged when later data are corrupted",
            a[["series_id", "week_start_date", "expected_children", "observed_children"]].equals(
                c[["series_id", "week_start_date", "expected_children", "observed_children"]]) and
            np.allclose(a.units_sold.fillna(-1), c.units_sold.fillna(-1)), f"{len(a)} node-weeks")
        fb = final[lvl][final[lvl].week_start_date <= BACKTEST_ORIGIN]
        add(f"{lvl}: final-scope history up to the back-test origin equals back-test-scope history",
            np.allclose(a.units_sold.fillna(-1).to_numpy(), fb.units_sold.fillna(-1).to_numpy()) and len(a) == len(fb))
    # 7. predictions and eligibility use no later data: clean vs corrupted data, same models
    with quiet:
        clean = {l: run_model_level(df, l, only=[f"ST01_{'CL01' if l == 'class' else 'SC01'}"]) for l in MODEL_LEVELS}
        dirty = {l: run_model_level(bad, l, only=[f"ST01_{'CL01' if l == 'class' else 'SC01'}"]) for l in MODEL_LEVELS}
    for lvl in MODEL_LEVELS:
        p1, p2 = clean[lvl]["predictions"], dirty[lvl]["predictions"]
        add(f"{lvl}: back-test predictions identical when data after the origin are corrupted",
            len(p1) == 13 and np.array_equal(p1.lightgbm.to_numpy(), p2.lightgbm.to_numpy()))
        t1, t2 = clean[lvl]["future"], dirty[lvl]["future"]
        add(f"{lvl}: 13 final forecasts, unique weeks, Jan-Mar 2028, none negative or NaN",
            len(t1) == 13 and t1.target_week.is_unique and t1.target_week.min() == pd.Timestamp("2028-01-03")
            and t1.target_week.max() == pd.Timestamp("2028-03-27") and (t1.lightgbm >= 0).all() and t1.lightgbm.notna().all())
        p = p1
        add(f"{lvl}: back-test targets are the validation season and horizons are 53..65",
            p.target_week.min() == VAL_START and p.target_week.max() == VAL_END and sorted(p.horizon) == HORIZONS)
        add(f"{lvl}: model origin is 2025-09-29 and the model uses the 11 existing features",
            (p.model_origin == BACKTEST_ORIGIN).all() and len(MODEL_FEATURES) == 11)
    # 8. strict eligibility at aggregate level
    ids = node_series_table(df, "class")
    node_bt, status = bt["class"], None
    with quiet:
        status, _, _ = compute_eligibility(node_bt, BACKTEST_ORIGIN, verbose=False)
    try:
        run_backtest(node_bt, "ST01_CL02", status=status)
        ok = False
    except SeriesRejected as e:
        ok = e.decision == "Not Eligible"
    add("class ST01_CL02 (36% incomplete weeks, 26-week gap) is rejected before any model is built", ok)
    f1, t1, _ = backtest_one(node_bt, "ST01_CL99", status)
    add("unknown aggregate node is rejected gracefully (no data at origin)", f1["bt_execution_status"] == "NO_DATA_AT_ORIGIN")
    # 9. roll-up exactness and completeness tracking (synthetic class forecasts)
    rng = np.random.default_rng(3)
    weeks = pd.date_range(VAL_START, periods=13, freq="7D")
    cls_ids = node_series_table(df, "class").reset_index()
    fake = cls_ids.merge(pd.DataFrame({"target_week": weeks, "horizon": HORIZONS, "model_origin": BACKTEST_ORIGIN}), how="cross")
    for m in MODELS:
        fake[m] = rng.uniform(10, 500, len(fake))
    frames = {l: bt[l] for l in ROLLUP_LEVELS}
    roll = build_rollups({"predictions": fake, "future": fake}, df, "bt", frames)
    exact_dept = True
    cl = fake.assign(dept=fake.node_id.map(df[["class_id", "department_id"]].drop_duplicates().set_index("class_id").department_id))
    ref = cl.groupby(["store_id", "dept", "target_week"]).lightgbm.sum()
    d = roll["department"].set_index(["store_id", "node_id", "target_week"]).lightgbm
    exact_dept = np.allclose(d.sort_index().to_numpy(), ref.sort_index().to_numpy(), atol=1e-9)
    add("department forecast = sum of its class forecasts (every store and week)", exact_dept and roll["department"].rollup_complete.all(),
        f"{len(d)} department-weeks")
    cl["div"] = cl.node_id.map(df[["class_id", "division_id"]].drop_duplicates().set_index("class_id").division_id)
    ref = cl.groupby(["store_id", "div", "target_week"]).lightgbm.sum().sort_index()
    v = roll["division"].set_index(["store_id", "node_id", "target_week"]).lightgbm.sort_index()
    add("division forecast = sum of its department forecasts = sum of its class forecasts", np.allclose(v.to_numpy(), ref.to_numpy(), atol=1e-9)
        and roll["division"].rollup_complete.all(), f"{len(v)} division-weeks")
    short = fake[~((fake.store_id == "ST01") & (fake.node_id == "CL02"))]
    r2 = build_rollups({"predictions": short, "future": short}, df, "bt", frames)
    dp = r2["department"]
    dv = r2["division"]
    inc = dp[(dp.store_id == "ST01") & (dp.node_id == "DP01")]
    div_inc = dv[(dv.store_id == "ST01") & (dv.node_id == "DV01")]
    other = dp[(dp.store_id == "ST02") & (dp.node_id == "DP01")]
    add("a missing class forecast marks its department and division INCOMPLETE (other stores unaffected)",
        (~inc.rollup_complete).all() and (inc.children_available == inc.children_expected - 1).all() and (~div_inc.rollup_complete).all()
        and other.rollup_complete.all(), f"DP01 completeness {inc.completeness_pct.iloc[0]:.0f}%")
    # 10. pooled metrics reproduce the preserved Model V1 portfolio numbers
    v1 = Path(OUTPUT_DIR) / "batch" / "backtest_predictions.csv"
    if v1.exists():
        m = pd.read_csv(v1, parse_dates=["target_week"])
        r = pooled_metrics(m, "lightgbm")
        add("pooled-metrics function reproduces Model V1 (seasonal WAPE 26.01 / weekly 34.76 / bias -3.06)",
            abs(r["seasonal_WAPE_%"] - 26.01) < 0.01 and abs(r["weekly_WAPE_%"] - 34.76) < 0.01 and abs(r["bias_%"] + 3.06) < 0.01)
    return pd.DataFrame(res)
