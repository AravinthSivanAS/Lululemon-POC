"""
hierarchy_forecast.py - hierarchical pre-season forecast (contract requirement), per US store.

Forecast : weekly units per store for one season (13 weeks), produced 12+ months ahead.
Origin   : last observed week (2026-12-28) -> Jan-Mar 2028 (53..65 weeks ahead).

Method by level
  Class, Subclass : every node gets its OWN LightGBM model, for every store.
  Master style    : (a) styles inside the PILOT subclasses (~10 % of subclasses, picked by the client in week 1)
                        get their own model IF the series is forecastable (Eligible per main.py criteria);
                    (b) all other styles (and non-qualifying ones in pilot subclasses) = subclass forecast x
                        style share of the last 52 weeks of sales (simple arithmetic, no ML).
  Department, Division : not modelled; sum of class forecasts.
  Reconciliation (heuristic, class forecasts are the anchor):
        1. subclass forecasts of a class are scaled so they add up to the class forecast
        2. style forecasts of a subclass are scaled so they add up to the (reconciled) subclass forecast
        3. department / division = sum of classes  -> all levels add up exactly.

Usage:
    python hierarchy_forecast.py              # back-test (origin 2025-09-29) + final forecast (origin 2026-12-28)
    python hierarchy_forecast.py --no-backtest
"""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

import main as elig
from forecast import LGB_PARAMS
from forecast_2028 import BACKTEST_ORIGIN, FEATS, FINAL_ORIGIN, HORIZONS, make_rows

# ---- configuration -----------------------------------------------------------------------------
PILOT_SUBCLASSES = ["SC01", "SC05"]   # POC stand-in for the ~10 % of subclasses lululemon picks in week 1
SHARE_WINDOW_WEEKS = 52               # style share = share of the last 52 weeks of sales in its subclass
RATIO_TARGET = True                   # model sales relative to the 52-week level at the origin (stabler)
LEVELS = ["division_id", "department_id", "class_id", "subclass_id", "master_style_id"]


# ---- data preparation -----------------------------------------------------------------------------
def build_panel(df):
    """Weekly units per Store x Style (wide). Unrecoverable missing weeks inside a style's life are
    linearly interpolated so aggregates are not understated; weeks before launch count as 0."""
    wide = df.pivot(index="week_start_date", columns=["store_id", "master_style_id"], values="units_sold")
    raw_mask = wide.notna()
    filled = wide.interpolate(limit_area="inside").fillna(0.0)
    return filled, raw_mask


def hierarchy_table(df):
    return df.drop_duplicates("master_style_id")[["master_style_id"] + LEVELS[:-1]].set_index("master_style_id")


def node_series(panel, hier, level):
    """Sum the style columns of the panel to the requested level -> columns (store_id, node_id)."""
    cols = panel.columns.to_frame(index=False)
    cols["node"] = cols["master_style_id"].map(hier[level]) if level != "master_style_id" else cols["master_style_id"]
    agg = panel.T.groupby([cols["store_id"].values, cols["node"].values]).sum().T
    agg.columns.names = ["store_id", "node_id"]
    return agg


# ---- one LightGBM per node ------------------------------------------------------------------------
def fit_forecast_node(y_all, origin):
    """Direct multi-horizon LightGBM for ONE series; returns the 13 forecasts for origin+53..65 weeks."""
    weeks = pd.date_range(y_all.index.min(), origin + pd.Timedelta(weeks=max(HORIZONS)), freq="7D")
    y = y_all.reindex(weeks).where(weeks <= origin)
    nz = y[y > 0]
    launch = nz.index.min() if len(nz) else y.index.min()
    known = np.where(y.notna().values)[0]
    train = pd.concat([make_rows(weeks, y, launch, known, h) for h in HORIZONS], ignore_index=True)
    train["y"] = y.values[train["pos"]]
    o_pos = int(np.where(weeks == origin)[0][0])
    fut = pd.concat([make_rows(weeks, y, launch, [o_pos + h], h) for h in HORIZONS], ignore_index=True)
    if RATIO_TARGET:
        scale_cols = ["roll_mean_4", "roll_mean_13", "roll_mean_52", "roll_std_13", "lag_104"]
        for d in (train, fut):
            d["scale"] = d["roll_mean_52"] + 1.0
            d[scale_cols] = d[scale_cols].div(d["scale"], axis=0)
        train["y"] = train["y"] / train["scale"]
    model = lgb.LGBMRegressor(**LGB_PARAMS).fit(train[FEATS], train["y"])
    pred = model.predict(fut[FEATS])
    if RATIO_TARGET:
        pred = pred * fut["scale"].values
    return pd.Series(np.clip(pred, 0, None), index=weeks[fut["pos"].values])


def model_level(panel_level, origin, label):
    """Own model for every (store, node) column of an aggregated panel -> long frame."""
    rows = []
    for (store, node), y in panel_level.items():
        fc = fit_forecast_node(y[y.index <= origin], origin)
        rows.append(pd.DataFrame({"store_id": store, "node_id": node, "week_start_date": fc.index,
                                  "forecast": fc.values}))
    out = pd.concat(rows, ignore_index=True)
    out["method"] = label
    return out


# ---- reconciliation -------------------------------------------------------------------------------
def scale_to_parent(children, parent, child_parent_map):
    """Scale child forecasts so the children of each parent add up to the parent forecast (store x week)."""
    c = children.copy()
    c["parent_id"] = c["node_id"].map(child_parent_map)
    p = parent[["store_id", "node_id", "week_start_date", "forecast"]].rename(
        columns={"node_id": "parent_id", "forecast": "parent_fc"})
    c = c.merge(p, on=["store_id", "parent_id", "week_start_date"], how="left")
    c["child_sum"] = c.groupby(["store_id", "parent_id", "week_start_date"])["forecast"].transform("sum")
    n = c.groupby(["store_id", "parent_id", "week_start_date"])["forecast"].transform("size")
    c["raw_forecast"] = c["forecast"]
    c["forecast"] = np.where(c["child_sum"] > 0, c["forecast"] * c["parent_fc"] / c["child_sum"],
                             c["parent_fc"] / n)
    return c.drop(columns=["parent_fc", "child_sum"])


def run_pipeline(df, panel, hier, origin, verbose=True):
    series_status, _, _ = elig.compute_eligibility(df, origin, verbose=False)
    eligible_ids = set(series_status.loc[series_status.forecastability_status == elig.ELIGIBLE, "series_id"])
    hist = panel[panel.index <= origin]

    class_raw = model_level(node_series(hist, hier, "class_id"), origin, "class model")
    sub_raw = model_level(node_series(hist, hier, "subclass_id"), origin, "subclass model")
    sub_to_class = hier.drop_duplicates("subclass_id").set_index("subclass_id")["class_id"].to_dict()
    sub_rec = scale_to_parent(sub_raw, class_raw, sub_to_class)
    sub_rec["method"] = "subclass model, reconciled to class"

    # style share of subclass over the last 52 weeks (per store)
    last = hist.iloc[-SHARE_WINDOW_WEEKS:].sum()
    share = last.rename("units").reset_index()
    share["subclass_id"] = share["master_style_id"].map(hier["subclass_id"])
    share["share"] = share["units"] / share.groupby(["store_id", "subclass_id"])["units"].transform("sum")
    share["share"] = share["share"].fillna(1 / 3)

    # (a) own models for forecastable styles in pilot subclasses
    pilot_styles = hier.index[hier["subclass_id"].isin(PILOT_SUBCLASSES)]
    own = []
    for store in panel.columns.get_level_values(0).unique():
        for style in pilot_styles:
            if f"{store}_{style}" in eligible_ids:
                fc = fit_forecast_node(hist[(store, style)], origin)
                own.append(pd.DataFrame({"store_id": store, "node_id": style, "week_start_date": fc.index,
                                         "own_forecast": fc.values}))
    own = pd.concat(own, ignore_index=True) if own else pd.DataFrame(
        columns=["store_id", "node_id", "week_start_date", "own_forecast"])

    # (b) disaggregation for every other style, then (c) scale each subclass's styles to the subclass total
    st = share.rename(columns={"master_style_id": "node_id"})[["store_id", "node_id", "subclass_id", "share"]]
    st = st.merge(sub_rec[["store_id", "node_id", "week_start_date", "forecast"]]
                  .rename(columns={"node_id": "subclass_id", "forecast": "sub_fc"}), on=["store_id", "subclass_id"])
    st["forecast"] = st["sub_fc"] * st["share"]
    st = st.merge(own, on=["store_id", "node_id", "week_start_date"], how="left")
    st["method"] = np.where(st["own_forecast"].notna(), "style model, reconciled to subclass",
                            "subclass forecast x historical share")
    st["forecast"] = st["own_forecast"].fillna(st["forecast"])
    style_map = hier["subclass_id"].to_dict()
    st = scale_to_parent(st[["store_id", "node_id", "week_start_date", "forecast", "method"]],
                         sub_rec, style_map)

    # department / division = sum of class forecasts
    cls = class_raw.copy()
    cls["method"] = "class model (anchor)"
    cls_map = hier.drop_duplicates("class_id").set_index("class_id")
    out = {"class_id": cls, "subclass_id": sub_rec, "master_style_id": st}
    for lvl in ("department_id", "division_id"):
        c = cls.copy()
        c["node_id"] = c["node_id"].map(cls_map[lvl])
        out[lvl] = c.groupby(["store_id", "node_id", "week_start_date"], as_index=False)["forecast"].sum()
        out[lvl]["method"] = "sum of class forecasts"
    if verbose:
        n_own = own.groupby(["store_id", "node_id"]).ngroups
        print(f"  origin {origin:%Y-%m-%d}: {len(class_raw.groupby(['store_id','node_id']))} class models, "
              f"{len(sub_raw.groupby(['store_id','node_id']))} subclass models, {n_own} style models "
              f"(pilot subclasses {PILOT_SUBCLASSES}); other styles disaggregated.")
    return out


# ---- evaluation -----------------------------------------------------------------------------------
def wape(a, f):
    return 100 * np.abs(a - f).sum() / a.sum() if a.sum() > 0 else np.nan


def evaluate(out, panel, raw_mask, hier, origin):
    """Compare forecasts with actuals of the 13 target weeks; benchmark = sales 104 weeks earlier."""
    rows = []
    for level, fc in out.items():
        act = node_series(panel, hier, level).stack(["store_id", "node_id"]).rename("actual").reset_index()
        naive = node_series(panel.shift(104), hier, level).stack(["store_id", "node_id"]).rename("naive") \
            .reset_index()
        m = fc.merge(act, on=["store_id", "node_id", "week_start_date"]).merge(
            naive, on=["store_id", "node_id", "week_start_date"], how="left")
        if level == "master_style_id":     # score only weeks with a real (non-missing) sales value
            obs = raw_mask.stack(["store_id", "master_style_id"]).rename("obs").reset_index().rename(
                columns={"master_style_id": "node_id"})
            m = m.merge(obs, on=["store_id", "node_id", "week_start_date"], how="left")
            m = m[m["obs"].fillna(False).astype(bool)]
        m = m[m["naive"].notna()]
        groups = [(level, m)]
        if level == "master_style_id":
            pm = m["node_id"].map(hier["subclass_id"]).isin(PILOT_SUBCLASSES)
            groups = [("style: own model", m[m["method"].str.startswith("style model")]),
                      ("style: disaggregated", m[m["method"].str.startswith("subclass forecast")])]
        for name, g in groups:
            if g.empty:
                continue
            tot = g.groupby(["store_id", "node_id"])[["actual", "forecast", "naive"]].sum()
            rows.append({"level": name, "series": tot.shape[0],
                         "weekly_WAPE_% forecast": wape(g.actual, g.forecast),
                         "weekly_WAPE_% naive_104": wape(g.actual, g.naive),
                         "season_WAPE_% forecast": wape(tot.actual, tot.forecast),
                         "season_WAPE_% naive_104": wape(tot.actual, tot.naive),
                         "bias_% forecast": 100 * (g.forecast.sum() - g.actual.sum()) / g.actual.sum()})
    return pd.DataFrame(rows)


def coherence_check(out, hier):
    """Return the largest absolute difference between a parent and the sum of its children."""
    cls = out["class_id"].set_index(["store_id", "node_id", "week_start_date"])["forecast"]
    checks = {}
    s = out["subclass_id"].assign(parent=lambda d: d["node_id"].map(hier.drop_duplicates("subclass_id")
                                  .set_index("subclass_id")["class_id"]))
    checks["subclass -> class"] = (s.groupby(["store_id", "parent", "week_start_date"])["forecast"].sum()
                                   .rename_axis(["store_id", "node_id", "week_start_date"]) - cls).abs().max()
    sub = out["subclass_id"].set_index(["store_id", "node_id", "week_start_date"])["forecast"]
    t = out["master_style_id"].assign(parent=lambda d: d["node_id"].map(hier["subclass_id"]))
    checks["style -> subclass"] = (t.groupby(["store_id", "parent", "week_start_date"])["forecast"].sum()
                                   .rename_axis(["store_id", "node_id", "week_start_date"]) - sub).abs().max()
    for lvl, child in (("department_id", "class_id"), ("division_id", "department_id")):
        parent_of = hier.drop_duplicates("class_id").set_index("class_id")[lvl] if child == "class_id" else \
            hier.drop_duplicates("department_id").set_index("department_id")["division_id"]
        c = out[child].assign(parent=lambda d: d["node_id"].map(parent_of))
        got = c.groupby(["store_id", "parent", "week_start_date"])["forecast"].sum() \
            .rename_axis(["store_id", "node_id", "week_start_date"])
        want = out[lvl].set_index(["store_id", "node_id", "week_start_date"])["forecast"]
        checks[f"{child[:-3]} -> {lvl[:-3]}"] = (got - want).abs().max()
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-backtest", action="store_true")
    ap.add_argument("--show-style", default="MS001")
    args = ap.parse_args()
    pd.set_option("display.width", 220)

    df = elig.load_data(verbose=False)
    panel, raw_mask = build_panel(df)
    hier = hierarchy_table(df)

    if not args.no_backtest:
        print("BACK-TEST: origin 2025-09-29 -> Oct-Dec 2026 (53-65 weeks ahead), data after the origin hidden")
        out = run_pipeline(df, panel, hier, BACKTEST_ORIGIN)
        res = evaluate(out, panel, raw_mask, hier, BACKTEST_ORIGIN)
        print(res.round(1).to_string(index=False))
        elig.OUTPUT_DIR.mkdir(exist_ok=True)
        res.round(2).to_csv(elig.OUTPUT_DIR / "hierarchy_backtest_metrics.csv", index=False)

    print(f"\nFINAL FORECAST: origin {FINAL_ORIGIN:%Y-%m-%d} -> Jan-Mar 2028")
    out = run_pipeline(df, panel, hier, FINAL_ORIGIN)
    print("Coherence (max |parent - sum of children|, units):",
          {k: round(float(v), 6) for k, v in coherence_check(out, hier).items()})

    parts = []
    for level, f in out.items():
        g = f[["store_id", "node_id", "week_start_date", "forecast", "method"]].copy()
        g.insert(0, "level", level.replace("_id", ""))
        parts.append(g)
    allf = pd.concat(parts, ignore_index=True)
    allf["forecast"] = allf["forecast"].round(2)
    allf.to_csv(elig.OUTPUT_DIR / "hierarchy_forecast_2028Q1.csv", index=False)

    s = out["master_style_id"]
    sty = s[s.node_id == args.show_style]
    print(f"\n{args.show_style} ({sty.method.iloc[0]}) weekly units by store:")
    wide = sty.pivot(index="week_start_date", columns="store_id", values="forecast")
    wide["ALL_STORES"] = wide.sum(axis=1)
    wide.loc["TOTAL"] = wide.sum()
    print(wide.round(0).to_string())
    print("\nSeason total (Jan-Mar 2028) by level, all stores:")
    for level, f in out.items():
        print(f"  {level.replace('_id',''):10s} nodes={f.node_id.nunique():3d}  total units={f.forecast.sum():10.0f}")
    print("\nSaved outputs/hierarchy_forecast_2028Q1.csv" + ("" if args.no_backtest else
          " and outputs/hierarchy_backtest_metrics.csv"))


if __name__ == "__main__":
    main()
