"""
forecast_2028.py - forecast weekly sales per store for ONE master style, 12+ months ahead.

Target : Jan-Mar 2028 (13 weeks, Mondays 2028-01-03 .. 2028-03-27)
Origin : 2026-12-28 (last observed week) -> target weeks are 53..65 weeks ahead.
Model  : one LightGBM per Store x Master Style (direct multi-horizon: horizon h is a feature).
         Training rows = (target week t with known sales, horizon h in 53..65, features known at t-h).
Features (all knowable at the origin, or pure calendar of the target week):
         recent level at origin (rolling mean 4/13/52, std 13), horizon, week_of_year, month, quarter,
         product age at target, sales 104 weeks before target (NaN if not available).
NOT used: promotions, price, inventory, events, holidays (unknown for 2028).
Back-test: same procedure with origin 2025-09-29, forecasting Oct-Dec 2026 (also 53..65 weeks ahead),
         compared with seasonal naive (sales 104 weeks earlier).

Usage: python forecast_2028.py [--style MS001]
"""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

import main as elig
from forecast import LGB_PARAMS, metrics

FINAL_ORIGIN = pd.Timestamp("2026-12-28")
BACKTEST_ORIGIN = pd.Timestamp("2025-09-29")
HORIZONS = range(53, 66)                       # 53..65 weeks ahead = one 13-week season
FEATS = ["horizon", "roll_mean_4", "roll_mean_13", "roll_mean_52", "roll_std_13", "week_of_year",
         "month", "quarter", "product_age_weeks", "lag_104"]


def series_arrays(df, store, style, end_date):
    """Weekly sales for one series, extended with empty future weeks up to end_date."""
    s = df[(df.store_id == store) & (df.master_style_id == style)].set_index("week_start_date").sort_index()
    weeks = pd.date_range(s.index.min(), end_date, freq="7D")
    y = s["units_sold"].reindex(weeks)
    launch = s["launch_date"].iloc[0]
    return weeks, y, launch


def make_rows(weeks, y, launch, target_pos, h):
    """Feature rows for target positions `target_pos` using information at origin = target - h."""
    o = np.asarray(target_pos) - h
    ok = o >= 0
    t, o = np.asarray(target_pos)[ok], o[ok]
    r4, r13, r52 = (y.rolling(w, min_periods=1).mean().values for w in (4, 13, 52))
    sd13 = y.rolling(13, min_periods=2).std().values
    yv = y.values
    lag104 = np.where(t - 104 >= 0, yv[np.clip(t - 104, 0, None)], np.nan)
    wk = weeks[t]
    return pd.DataFrame({"pos": t, "horizon": h, "roll_mean_4": r4[o], "roll_mean_13": r13[o],
                         "roll_mean_52": r52[o], "roll_std_13": sd13[o],
                         "week_of_year": wk.isocalendar().week.astype(int).values, "month": wk.month,
                         "quarter": wk.quarter, "product_age_weeks": ((wk - launch).days // 7).values,
                         "lag_104": lag104})


def fit_and_forecast(df, store, style, origin):
    """Fit on labels known at `origin`; forecast origin+53 .. origin+65 weeks."""
    end = origin + pd.Timedelta(weeks=max(HORIZONS))
    weeks, y, launch = series_arrays(df, store, style, end)
    y = y.where(y.index <= origin)                                   # nothing after the origin is visible
    o_pos = int(np.where(weeks == origin)[0][0])
    known = np.where(y.notna().values)[0]
    train = pd.concat([make_rows(weeks, y, launch, known, h) for h in HORIZONS], ignore_index=True)
    train["y"] = y.values[train["pos"]]
    model = lgb.LGBMRegressor(**LGB_PARAMS).fit(train[FEATS], train["y"])
    fut = pd.concat([make_rows(weeks, y, launch, [o_pos + h], h) for h in HORIZONS], ignore_index=True)
    pred = np.clip(model.predict(fut[FEATS]), 0, None)
    out = pd.DataFrame({"week_start_date": weeks[fut["pos"].values], "forecast": pred,
                        "seasonal_naive_104": fut["lag_104"].values})
    return out, len(train), int(len(known))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", default="MS001")
    args = ap.parse_args()
    df = elig.load_data(verbose=False)
    series, _, _ = elig.compute_eligibility(df, FINAL_ORIGIN, verbose=False)
    sub = series[series.master_style_id == args.style]
    print(f"Master style {args.style}: {sub.master_style_name.iloc[0]}")
    print(sub[["series_id", "store_name", "history_weeks", "product_classification", "forecastability_status"]]
          .to_string(index=False))

    actual = df.pivot(index="week_start_date", columns=["store_id", "master_style_id"], values="units_sold")
    bt_rows, finals = [], []
    for store in sub.store_id:
        bt, _, _ = fit_and_forecast(df, store, args.style, BACKTEST_ORIGIN)
        bt["actual"] = actual[(store, args.style)].reindex(bt.week_start_date).values
        ok = bt.actual.notna() & bt.seasonal_naive_104.notna()
        for name in ("forecast", "seasonal_naive_104"):
            bt_rows.append({"store_id": store, "model": name, **metrics(bt.loc[ok, "actual"], bt.loc[ok, name])})
        fin, n_train, n_obs = fit_and_forecast(df, store, args.style, FINAL_ORIGIN)
        fin.insert(0, "store_id", store)
        fin.insert(1, "master_style_id", args.style)
        fin["train_rows"] = n_train
        finals.append(fin)

    pd.set_option("display.width", 200)
    bt = pd.DataFrame(bt_rows)
    print("\nBACK-TEST (origin 2025-09-29 -> Oct-Dec 2026, 53-65 weeks ahead)")
    print(bt[["store_id", "model", "WAPE_%", "MAPE_%", "MAE", "bias_%", "season_total_err_%"]].round(1).to_string(index=False))
    tot = bt.groupby("model")[["actual_total", "forecast_total"]].sum()
    tot["WAPE_%_of_store_totals"] = 100 * (bt.assign(e=(bt.forecast_total - bt.actual_total).abs()).groupby("model").e.sum()) / tot.actual_total
    print("\nAll stores combined (seasonal-total error by store, summed):")
    print(tot.round(1).to_string())

    fin = pd.concat(finals, ignore_index=True)
    fin["forecast"] = fin["forecast"].round(1)
    elig.OUTPUT_DIR.mkdir(exist_ok=True)
    fin.drop(columns="seasonal_naive_104").to_csv(elig.OUTPUT_DIR / f"forecast_2028Q1_{args.style}.csv", index=False)
    wide = fin.pivot(index="week_start_date", columns="store_id", values="forecast")
    wide["ALL_STORES"] = wide.sum(axis=1)
    wide.loc["TOTAL Jan-Mar 2028"] = wide.sum()
    print(f"\nFORECAST weekly units, {args.style}, Jan-Mar 2028 (origin 2026-12-28)")
    print(wide.round(0).to_string())
    print(f"\nSaved outputs/forecast_2028Q1_{args.style}.csv")


if __name__ == "__main__":
    main()
