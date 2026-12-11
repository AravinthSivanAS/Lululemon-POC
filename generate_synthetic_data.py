#!/usr/bin/env python3
"""
Synthetic weekly retail sales dataset generator (forecasting POC).

Produces, in the output directory (default: the folder containing this script):
    weekly_sales_forecasting.csv   - flat dataset, grain = Week x Store x Master Style
                                     (each series = its most recent N Monday weeks, all ending 2026-12-28)
    data_dictionary.md             - column documentation + assumptions
    data_validation_report.md      - validation / quality report

Everything is synthetic. Product names are illustrative and the hierarchy is NOT
lululemon's real internal classification. No confidential data is used.

Design notes
------------
* Sales are generated ONLY at master-style level; higher levels are aggregations.
* Independent random streams (numpy SeedSequence.spawn) are used for structure,
  promotions, demand, planning, inventory and missing data.  The business plan
  (planned_sales_*) is built from the stream "plan" and from planner-visible
  information only; it never reads realised demand.
* No lag / rolling features are produced here (feature engineering comes later).
* No forecasting model, eligibility thresholds or stockout demand correction
  are implemented here.

Usage:  python generate_synthetic_data.py [--out-dir DIR] [--seed N]
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20260101
END_DATE = pd.Timestamp("2026-12-28")  # last Monday of Dec 2026: common final week of EVERY series
N_WEEKS = 156
START = END_DATE - pd.Timedelta(weeks=N_WEEKS - 1)  # first week of the longest (3-year) series
assert END_DATE.weekday() == 0 and START.weekday() == 0
# History length (weeks per store) of the 9 limited-history styles (1-based style numbers); all others have 156.
HIST_WEEKS = {9: 130, 30: 130, 27: 104, 18: 104, 39: 78, 45: 52, 6: 26, 42: 13, 21: 9}
CSV_NAME = "weekly_sales_forecasting.csv"
FAR = np.datetime64("2100-01-01", "D").astype(np.int64)  # "no end date" sentinel (calc only)


def d2i(x) -> int:
    """Date-like -> integer days since 1970-01-01."""
    return int(np.datetime64(pd.Timestamp(x).date(), "D").astype(np.int64))


# ----------------------------------------------------------------------------
# Hierarchy definition (synthetic)
# ----------------------------------------------------------------------------
DIVISIONS = ["Women", "Men"]
DEPARTMENTS = [("Women's Apparel", 0), ("Women's Accessories", 0),
               ("Men's Apparel", 1), ("Men's Accessories", 1)]
CLASSES = [("Women's Bottoms", 0), ("Women's Tops", 0), ("Women's Outerwear", 0),
           ("Women's Bags & Headwear", 1),
           ("Men's Bottoms", 2), ("Men's Tops", 2), ("Men's Outerwear", 2),
           ("Men's Bags & Socks", 3)]
SUBCLASSES = [("Leggings", 0), ("Women's Shorts", 0),
              ("Sports Bras", 1), ("Women's Tank Tops", 1),
              ("Women's Jackets", 2), ("Women's Hoodies & Pullovers", 2),
              ("Women's Bags", 3), ("Women's Headwear", 3),
              ("Joggers", 4), ("Men's Shorts", 4),
              ("Men's T-Shirts", 5), ("Men's Long Sleeve Shirts", 5),
              ("Men's Jackets", 6), ("Men's Hoodies & Pullovers", 6),
              ("Men's Bags", 7), ("Men's Socks", 7)]


def S(name, price, base, season, amp, core, var, launch=None, end=None,
      g=0.0, gstart=None):
    return dict(name=name, price=price, base=base, season=season, amp=amp, core=core,
                var=var, launch=launch, end=end, g=g, gstart=gstart)


# 48 master styles, 3 per subclass, in subclass order.
#  base  = units / week at a store with demand factor 1.0 (before seasonality etc.)
#  season: summer | winter | gift | flat ; amp = peak-to-mean seasonal amplitude
#  var   : stable | normal | variable | intermittent  (demand-noise scenario)
#  launch: None -> established (random launch 2019-2023); end = last selling Sunday
#  g     : annual log-growth (trend), starting at gstart (None -> start of history)
STYLES = [
    S("Align High-Rise Pant", 98, 38, "winter", .12, 1, "stable"),
    S("Wunder Train High-Rise Tight", 98, 32, "winter", .10, 1, "stable"),
    S("Fast and Free High-Rise Tight", 128, 18, "flat", 0, 1, "normal", g=.35),
    S("Hotty Hot High-Rise Short", 68, 26, "summer", .60, 1, "normal"),
    S("Speed Up Mid-Rise Short", 68, 15, "summer", .55, 1, "normal"),
    S("Trail Mix Lightweight Short", 58, 5, "summer", .60, 0, "normal", launch="start"),
    S("Energy Longline Bra", 68, 30, "winter", .08, 1, "stable"),
    S("Flow Y Nulu Bra", 58, 22, "winter", .08, 1, "stable"),
    S("Free to Be Serene Bra", 52, 8, "flat", 0, 0, "variable"),
    S("Swiftly Tech Tank", 58, 28, "summer", .45, 1, "stable"),
    S("Love Racerback Tank", 48, 14, "summer", .50, 1, "normal", g=-.35, gstart="2025-03-03"),
    S("Cool Racerback Tank", 48, 3.5, "summer", .70, 1, "normal"),
    S("Define Jacket", 128, 20, "winter", .50, 1, "stable"),
    S("Cross Chill Wind Jacket", 148, 9, "winter", .70, 1, "normal"),
    S("Down For It All Puffer Jacket", 268, 7, "winter", .90, 1, "normal"),
    S("Scuba Oversized Half-Zip", 108, 24, "winter", .35, 1, "stable"),
    S("Softstreme Zip-Up Hoodie", 118, 12, "winter", .30, 1, "normal"),
    S("Cityverse Crew Pullover", 98, 6, "winter", .30, 0, "variable", launch="start"),
    S("Everywhere Belt Bag", 38, 25, "gift", .60, 1, "stable", g=.30),
    S("City Adventurer Backpack", 128, 6, "gift", .35, 1, "normal"),
    S("Mini Crossbody Pouch", 48, 4, "gift", .50, 0, "variable", launch="start"),
    S("Fast Paced Running Cap", 38, 14, "summer", .25, 1, "stable"),
    S("Cozy Knit Beanie", 34, 5.0, "winter", .80, 1, "normal"),
    S("Textured Ponytail Cap", 38, 3.0, "summer", .30, 1, "normal"),
    S("Surge Jogger", 128, 30, "winter", .20, 1, "stable"),
    S("Everyday Tapered Jogger", 118, 16, "winter", .20, 1, "normal"),
    S("Soft Jersey Tapered Pant", 108, 6, "flat", 0, 0, "normal", launch="2022-06-06"),
    S("Pace Breaker Short", 68, 36, "summer", .60, 1, "stable"),
    S("License to Train Short", 68, 20, "summer", .55, 1, "normal", g=-.25, gstart="2025-06-02"),
    S("Zeroed In Linerless Short", 74, 4, "summer", .60, 0, "normal"),
    S("Metal Vent Tech Tee", 78, 32, "summer", .30, 1, "stable", g=.20),
    S("Fundamental Tee", 58, 18, "winter", .10, 1, "stable"),
    S("Always In Motion Tee", 58, 10, "summer", .30, 1, "normal"),
    S("Metal Vent Tech Long Sleeve", 88, 14, "winter", .30, 1, "normal", g=-.30, gstart="2025-09-01"),
    S("Soft Jersey Long Sleeve", 78, 12, "winter", .25, 1, "normal"),
    S("License to Train Long Sleeve", 78, 8, "winter", .30, 1, "normal"),
    S("Cross Chill Jacket", 148, 12, "winter", .70, 1, "normal"),
    S("Outpace Down Jacket", 238, 5, "winter", .90, 1, "normal"),
    S("Navigator Anorak", 168, 7, "winter", .50, 0, "normal", launch="2023-03-06"),
    S("Steady State Hoodie", 118, 20, "winter", .35, 1, "stable"),
    S("Textured Fleece Half-Zip", 118, 9, "winter", .40, 1, "normal"),
    S("Scuba Full-Zip Hoodie", 118, 6, "winter", .35, 0, "variable", launch="start"),
    S("Command the Day Backpack", 128, 10, "gift", .25, 1, "stable"),
    S("Everywhere Belt Bag Large", 48, 18, "gift", .50, 1, "normal", g=.25),
    S("Sleeve Duffle Bag", 118, 0.6, "flat", 0, 0, "intermittent", launch="start"),
    S("Daily Stride Crew Sock 3-Pack", 28, 40, "gift", .30, 1, "stable", g=.15),
    S("Power Stride Ankle Sock", 18, 22, "summer", .20, 1, "stable"),
    S("Wool Blend Hiking Sock", 24, 3.0, "winter", .50, 1, "normal"),
]
assert len(STYLES) == 48

PRICE_INCREASE_STYLES = [1, 4, 10, 13, 16, 25, 28, 31, 40, 46]  # 1-based, +6% on PRICE_INCREASE_DATE
PRICE_INCREASE_DATE = "2025-07-07"

# ----------------------------------------------------------------------------
# Stores (synthetic names; real US cities)
# ----------------------------------------------------------------------------
STORES = [
    # id, name, city, state, region, type, sqft, open_date, demand_factor, summer_clim, winter_clim, annual_growth
    ("ST01", "New York Flagship", "New York", "NY", "Northeast", "Flagship", 11500, "2018-03-05", 1.45, 1.10, 1.10, .08),
    ("ST02", "Los Angeles Westside", "Los Angeles", "CA", "West", "Mall", 4600, "2019-10-07", 1.12, 0.80, 0.50, .03),
    ("ST03", "Chicago Downtown", "Chicago", "IL", "Midwest", "Street", 6200, "2019-03-04", 1.05, 1.15, 1.25, .03),
    ("ST04", "Miami Beachside", "Miami", "FL", "South", "Mall", 4100, "2021-10-04", 0.85, 0.50, 0.30, .06),
    ("ST05", "Seattle Lakefront", "Seattle", "WA", "West", "Lifestyle Center", 5000, "2022-03-07", 0.92, 0.90, 0.95, .03),
]

# Store-level eligibility exceptions are not used in this version (every store starts a series on the same week).
LATE_STORE_INTRO: list = []
RESTRICTED_SALE: list = []

# Internal style-level demand parameter (1 = continuity style, 0 = seasonal/fashion/limited). It drives the demand
# model and the validation sanity checks only; it is NOT exported as a column.
STYLE_CORE = {f"MS{i + 1:03d}": st["core"] for i, st in enumerate(STYLES)}

# 39 complete-history styles = every style not listed in HIST_WEEKS (all established core products).
COMPLETE_STYLES = [m1 for m1 in range(1, 49) if m1 not in HIST_WEEKS]
assert len(COMPLETE_STYLES) == 39 and sorted(HIST_WEEKS.values()) == [9, 13, 26, 52, 78, 104, 104, 130, 130]
for _m1 in COMPLETE_STYLES:
    _st = STYLES[_m1 - 1]
    assert _st["core"] == 1 and _st["launch"] is None and _st["end"] is None
for _m1 in HIST_WEEKS:
    assert STYLES[_m1 - 1]["core"] == 0

# Missing sales (all UNRECOVERABLE) only in a designated subset of limited-history series.
#   rate  = share of weeks that are randomly missing (jittered +-40% per series)
#   gaps  = list of (number of gaps, (min length, max length)) consecutive-missing episodes per series
#   stores = store ids affected (None = all five)
MISSING_PLAN = {
    9: dict(rate=.06, gaps=[(1, (3, 6))], stores=None),                      # 130 weeks
    30: dict(rate=.05, gaps=[], stores=["ST01", "ST02", "ST03"]),            # 130 weeks, random only
    39: dict(rate=.05, gaps=[(1, (3, 5))], stores=None),                     # 78 weeks
}
MIN_MISSING_PER_SERIES = 3
N_PRONE_COMPLETE = 12   # stockout-prone series among complete-history styles
N_PRONE_LIMITED = 3     # stockout-prone series among established limited-history styles

# one-off events: (name, start Monday, per-week multipliers, store ids|None, 1-based styles|None, subclass idx|None)
EVENTS = [
    ("Winter Storm Closure", "2025-01-20", [0.55], ["ST03"], None, None),
    ("Hurricane Closure", "2024-10-07", [0.35], ["ST04"], None, None),
    ("NYC Marathon Pop-Up", "2024-10-28", [1.35], ["ST01"], None, [0, 1, 2, 3, 8, 9, 10, 11]),
    ("Store Remodel", "2025-08-04", [0.60, 0.60], ["ST02"], None, None),
    ("Ambassador Drop", "2025-04-14", [1.5], None, [1], None),
    ("Heat Wave", "2025-07-21", [1.25], ["ST01"], None, [1, 3, 9, 10]),
    ("Brand Anniversary Event", "2026-03-02", [1.10], None, None, None),
    ("Limited Collab Drop", "2026-04-13", [1.4], None, [28, 31], None),
    ("Local Run Club Launch", "2026-05-04", [1.25, 1.15], ["ST05"], None, [1, 3, 9, 10]),
]

# ----------------------------------------------------------------------------
# Promotions / markdowns
# ----------------------------------------------------------------------------
PROMO_TYPES = [None, "Member Exclusive Offer", "Seasonal Promotion", "Bundle & Save",
               "Free Gift With Purchase", "Holiday Gift Event"]
PROMO_LIFT = np.array([1.0, 1.08, 1.12, 1.10, 1.10, 1.12])
PROMO_DISC = {1: [10, 15], 2: [15, 20, 25], 3: [10, 15, 20], 4: [0], 5: [10, 15]}
PRICE_ELASTICITY = 1.25
EOL_MARKDOWN = [50, 50, 40, 40, 30, 30, 20, 20]  # index = weeks remaining after the week (0 = last)

# ----------------------------------------------------------------------------
# Calendar & holidays
# ----------------------------------------------------------------------------
HOLIDAY_MULT = {"New Year's Day": 0.95, "Valentine's Day": 1.04, "Presidents' Day": 1.15,
                "Mother's Day": 1.05, "Memorial Day": 1.20, "Father's Day": 1.05,
                "Independence Day": 0.93, "Labor Day": 1.18,
                "Thanksgiving / Black Friday": 1.65, "Cyber Monday": 1.20, "Christmas": 1.40}
HOLIDAY_PROMO_BOOST = {"Presidents' Day": .25, "Memorial Day": .30, "Independence Day": .25,
                       "Labor Day": .30, "Thanksgiving / Black Friday": .45, "Cyber Monday": .35,
                       "Christmas": .30}


def nth_weekday(year, month, weekday, n):
    if n > 0:
        d = pd.Timestamp(year, month, 1)
        return d + pd.Timedelta(days=(weekday - d.weekday()) % 7 + 7 * (n - 1))
    d = pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0)
    return d - pd.Timedelta(days=(d.weekday() - weekday) % 7)


def holiday_dates(year):
    thanks = nth_weekday(year, 11, 3, 4)
    return {"New Year's Day": pd.Timestamp(year, 1, 1), "Valentine's Day": pd.Timestamp(year, 2, 14),
            "Presidents' Day": nth_weekday(year, 2, 0, 3), "Mother's Day": nth_weekday(year, 5, 6, 2),
            "Memorial Day": nth_weekday(year, 5, 0, -1), "Father's Day": nth_weekday(year, 6, 6, 3),
            "Independence Day": pd.Timestamp(year, 7, 4), "Labor Day": nth_weekday(year, 9, 0, 1),
            "Thanksgiving / Black Friday": thanks, "Cyber Monday": thanks + pd.Timedelta(days=4),
            "Christmas": pd.Timestamp(year, 12, 25)}


def build_calendar() -> tuple[pd.DataFrame, list[list[str]]]:
    ws = pd.date_range(START, periods=N_WEEKS, freq="7D")
    assert (ws.weekday == 0).all()
    hol: dict[pd.Timestamp, list[str]] = {}
    for y in range(ws[0].year, ws[-1].year + 2):
        for name, d in holiday_dates(y).items():
            hol.setdefault(d - pd.Timedelta(days=d.weekday()), []).append(name)
    names = [hol.get(w, []) for w in ws]
    season_map = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                  6: "Summer", 7: "Summer", 8: "Summer", 9: "Fall", 10: "Fall", 11: "Fall"}
    cal = pd.DataFrame({
        "week_start_date": ws, "year": ws.year, "month": ws.month,
        "week_of_year": ws.isocalendar().week.values.astype(int), "quarter": ws.quarter,
        "season": [season_map[m] for m in ws.month],
        "holiday_flag": [int(bool(n)) for n in names],
        "holiday_name": [" / ".join(n) if n else None for n in names]})
    return cal, names


def circ(doy, peak):
    return np.cos(2 * np.pi * (doy - peak) / 365.25)


def gauss_circ(doy, centre, width):
    d = np.abs(doy - centre)
    d = np.minimum(d, 365.25 - d)
    return np.exp(-0.5 * (d / width) ** 2)


# ----------------------------------------------------------------------------
# Core generator
# ----------------------------------------------------------------------------
def generate(seed: int = SEED, return_truth: bool = False):
    r_struct, r_promo, r_dem, r_plan, r_inv, r_miss = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]
    cal, hol_names = build_calendar()
    W, Sn, M = N_WEEKS, len(STORES), len(STYLES)
    wsd = cal["week_start_date"].values.astype("datetime64[D]").astype(np.int64)  # (W,)
    mid_doy = (cal["week_start_date"] + pd.Timedelta(days=3)).dt.dayofyear.values.astype(float)
    t_weeks = np.arange(W, dtype=float)

    # ---- hierarchy tables --------------------------------------------------
    sc_of = np.arange(M) // 3
    cl_of_sc = np.array([c for _, c in SUBCLASSES])
    dp_of_cl = np.array([d for _, d in CLASSES])
    dv_of_dp = np.array([d for _, d in DEPARTMENTS])
    cl_of = cl_of_sc[sc_of]
    dp_of = dp_of_cl[cl_of]
    dv_of = dv_of_dp[dp_of]
    core = np.array([s["core"] for s in STYLES])
    price0 = np.array([s["price"] for s in STYLES], dtype=float)
    base = np.array([s["base"] for s in STYLES], dtype=float)

    # ---- product dates -----------------------------------------------------
    hist_weeks = np.array([HIST_WEEKS.get(m1 + 1, N_WEEKS) for m1 in range(M)])
    hist_start = np.array([d2i(END_DATE - pd.Timedelta(weeks=int(n) - 1)) for n in hist_weeks], dtype=np.int64)
    est_start = pd.Timestamp("2019-01-07")
    launch = np.zeros(M, dtype=np.int64)
    for m, s in enumerate(STYLES):
        if s["launch"] is None:
            launch[m] = d2i(est_start + pd.Timedelta(days=7 * int(r_struct.integers(0, 260))))
        elif s["launch"] == "start":
            launch[m] = hist_start[m]  # new launch: first sales week is the first record
        else:
            assert pd.Timestamp(s["launch"]).weekday() == 0
            launch[m] = d2i(s["launch"])
    has_end = np.array([s["end"] is not None for s in STYLES])
    end_g = np.array([d2i(s["end"]) if s["end"] else FAR for s in STYLES], dtype=np.int64)
    for s in STYLES:
        if s["end"]:
            assert pd.Timestamp(s["end"]).weekday() == 6
    g_arr = np.array([s["g"] for s in STYLES])
    gstart_w = np.array([(d2i(s["gstart"]) - wsd[0]) / 7 if s["gstart"] else 0.0 for s in STYLES])
    decl_start = np.array([d2i(s["gstart"]) if (s["gstart"] and s["g"] < 0) else FAR for s in STYLES],
                          dtype=np.int64)

    # ---- store arrays ------------------------------------------------------
    sid = [s[0] for s in STORES]
    s_idx = {k: i for i, k in enumerate(sid)}
    open_d = np.array([d2i(s[7]) for s in STORES], dtype=np.int64)
    for s in STORES:
        assert pd.Timestamp(s[7]).weekday() == 0
    s_factor = np.array([s[8] for s in STORES])
    clim = {"summer": np.array([s[9] for s in STORES]), "winter": np.array([s[10] for s in STORES]),
            "gift": np.array([1.1, 1.0, 1.0, 1.0, 1.0])}
    s_growth = np.array([s[11] for s in STORES])

    # ---- eligibility windows (Store x Style) -------------------------------
    delay = np.zeros((Sn, M), dtype=np.int64)  # all stores start a series in the same week
    in_window = launch > wsd[0]
    es = np.where(launch[None, :] >= open_d[:, None],
                  launch[None, :] + 7 * delay * in_window[None, :], open_d[:, None]).astype(np.int64)
    ee = np.where(has_end[None, :], end_g[None, :], FAR).astype(np.int64)
    ee = np.broadcast_to(ee, (Sn, M)).copy()
    late_pair = np.zeros((Sn, M), bool)
    for m1, st, dte in LATE_STORE_INTRO:
        assert pd.Timestamp(dte).weekday() == 0
        es[s_idx[st], m1 - 1] = d2i(dte)
        late_pair[s_idx[st], m1 - 1] = True
    for m1, st, dte in RESTRICTED_SALE:
        assert pd.Timestamp(dte).weekday() == 6
        ee[s_idx[st], m1 - 1] = d2i(dte)
    ws3 = wsd[:, None, None]
    elig = (ws3 >= np.maximum(es, hist_start[None, :])[None]) & (ws3 + 6 <= ee[None])  # (W,S,M)
    assert (elig.sum(0) == hist_weeks[None, :]).all() and (es <= hist_start[None, :]).all()
    assert (launch[hist_weeks == N_WEEKS] < wsd[0]).all()
    store_open = ws3 >= open_d[None, :, None]
    assert not (elig & ~store_open).any()
    elig_weeks = elig.sum(0)
    series_has_end = ee < FAR

    # ---- special-series selections -----------------------------------------
    pool_c = [(si_, m_ - 1) for si_ in range(Sn) for m_ in COMPLETE_STYLES]
    pool_l = [(si_, m_ - 1) for si_ in range(Sn) for m_ in HIST_WEEKS if launch[m_ - 1] < hist_start[m_ - 1]]
    prone = ([pool_c[i] for i in r_struct.choice(len(pool_c), N_PRONE_COMPLETE, replace=False)]
             + [pool_l[i] for i in r_struct.choice(len(pool_l), N_PRONE_LIMITED, replace=False)])
    prone_mask = np.zeros((Sn, M), bool)
    disrupt = np.zeros((W, Sn, M), bool)
    for s, m in prone:
        prone_mask[s, m] = True
        el_idx = np.where(elig[:, s, m])[0]
        for _ in range(int(r_struct.integers(1, 3))):
            L = int(r_struct.integers(3, 7))
            w0 = int(r_struct.integers(el_idx[10], el_idx[-1] - L))
            disrupt[w0:w0 + L, s, m] = True

    # ---- missing sales observations (all UNRECOVERABLE) -------------------------------
    miss = np.zeros((W, Sn, M), bool)
    for m1, plan in MISSING_PLAN.items():
        m = m1 - 1
        stores_ = range(Sn) if plan["stores"] is None else [s_idx[x] for x in plan["stores"]]
        for s in stores_:
            el_idx = np.where(elig[:, s, m])[0]
            body = el_idx[1:]
            rate = plan["rate"] * r_miss.uniform(.6, 1.4)
            miss[body[r_miss.random(len(body)) < rate], s, m] = True
            for n_gaps, (lo, hi) in plan["gaps"]:
                for _ in range(n_gaps):
                    L = int(r_miss.integers(lo, hi + 1))
                    w0 = int(r_miss.integers(el_idx[0] + 4, el_idx[-1] - L))
                    miss[w0:w0 + L, s, m] = True
            while miss[:, s, m].sum() < MIN_MISSING_PER_SERIES:
                miss[int(r_miss.choice(body)), s, m] = True
    miss &= elig

    # ---- lifecycle / age ---------------------------------------------------
    age_w = np.floor_divide(wsd[:, None] - launch[None, :], 7)  # (W,M)
    a = np.maximum(age_w, 0).astype(float)
    life = np.where(core[None, :] == 1, 1 - 0.45 * np.exp(-a / 6),
                    (1 + 0.6 * np.exp(-a / 4)) * np.clip(np.exp(-0.003 * np.maximum(a - 26, 0)), 0.45, 1))
    weeks_rem = np.floor_divide(ee[None] - (ws3 + 6), 7)  # (W,S,M) weeks left after this week
    eol_fade = np.where(series_has_end[None] & (weeks_rem >= 0) & (weeks_rem < 26),
                        0.5 + 0.5 * weeks_rem / 26, 1.0)
    ks = (ws3 - es[None]) / 7.0
    newness = np.where(late_pair[None] & (ks >= 0), 1 - 0.4 * np.exp(-ks / 5), 1.0)
    wk_open = (wsd[:, None] - open_d[None, :]) / 7.0  # (W,S)
    s_mat = np.where((open_d[None, :] > wsd[0]) & (wk_open >= 0),
                     0.65 + 0.35 * (1 - np.exp(-wk_open / 20)), 1.0)

    # ---- affinities, seasonality, holidays --------------------------------
    aff_sc = np.exp(r_struct.normal(0, .18, (Sn, 16)))
    aff_st = np.exp(r_struct.normal(0, .10, (Sn, M)))
    phase_shift = r_struct.normal(0, 10, M)
    amp_eff = np.array([s["amp"] for s in STYLES]) * (1 + 0.10 * r_struct.standard_normal(M))
    seas = np.ones((W, Sn, M))
    for m, st in enumerate(STYLES):
        typ = st["season"]
        if typ == "flat" or st["amp"] == 0:
            continue
        doy = mid_doy - phase_shift[m]
        if typ == "summer":
            shape = circ(doy, 200)
        elif typ == "winter":
            shape = circ(doy, 350)
        else:
            shape = gauss_circ(doy, 340, 30) - 0.2
        for s in range(Sn):
            seas[:, s, m] = np.clip(1 + amp_eff[m] * clim[typ][s] * shape, 0.05, None)
    general = 1 + 0.05 * circ(mid_doy, 355) + 0.10 * gauss_circ(mid_doy, 15, 12)  # (W,)
    h_w = np.ones(W)
    h_m = np.ones(W)
    for w, names in enumerate(hol_names):
        for n in names:
            h_w[w] *= HOLIDAY_MULT[n] * (1.12 if n == "Mother's Day" else 1.0)
            h_m[w] *= HOLIDAY_MULT[n] * (1.12 if n == "Father's Day" else 1.0)
    hol = np.where((dv_of == 0)[None, :], h_w[:, None], h_m[:, None])  # (W,M)

    # ---- trends -------------------------------------------------------------
    def style_trend(shift=0):
        tw = np.maximum(t_weeks - shift, 0)
        return np.exp(g_arr[None, :] * np.maximum(0, (tw[:, None] - gstart_w[None, :])) / 52.0)

    trend_a = np.clip(style_trend(0), .3, 3.0)[:, None, :] * np.exp(s_growth[None, :, None] * (t_weeks / 52.0)[:, None, None])
    trend_p = np.clip(style_trend(13), .3, 3.0)[:, None, :] * np.exp(s_growth[None, :, None] * (t_weeks / 52.0)[:, None, None])

    mu_common = (base[None, None, :] * s_factor[None, :, None] * aff_sc[:, sc_of][None] * aff_st[None]
                 * seas * general[:, None, None] * hol[:, None, :] * life[:, None, :]
                 * s_mat[:, :, None] * newness * eol_fade)

    # ---- promotions -------------------------------------------------------
    p_type = np.zeros((W, Sn, M), np.int8)
    p_disc = np.zeros((W, Sn, M))
    boost = np.zeros(W)
    for w, names in enumerate(hol_names):
        boost[w] = sum(HOLIDAY_PROMO_BOOST.get(n, 0) for n in names)
    p_week = np.clip(0.04 + boost, 0, 0.6)
    for sc in range(16):
        styles = [3 * sc, 3 * sc + 1, 3 * sc + 2]
        w = 0
        while w < W:
            if r_promo.random() < p_week[w]:
                dur = 1 if r_promo.random() < 0.7 else 2
                if mid_doy[w] >= 320 and r_promo.random() < 0.5:
                    typ = 5
                else:
                    typ = int(r_promo.choice([1, 2, 3, 4], p=[.3, .3, .2, .2]))
                disc = float(r_promo.choice(PROMO_DISC[typ]))
                incl = [r_promo.random() < (0.55 if core[m] else 0.9) for m in styles]
                part = r_promo.random(Sn) < 0.92
                for k in range(dur):
                    if w + k >= W:
                        break
                    for m, inc in zip(styles, incl):
                        if inc:
                            for s in range(Sn):
                                if part[s] and p_type[w + k, s, m] == 0:
                                    p_type[w + k, s, m] = typ
                                    p_disc[w + k, s, m] = disc
                w += dur + 1
            else:
                w += 1
    p_type[~elig] = 0
    p_disc[~elig] = 0
    known_promo = r_promo.random((W, Sn, M)) < 0.92  # share of promotions already in the plan

    # ---- markdowns ----------------------------------------------------------
    md = np.zeros((W, Sn, M))
    year_of = cal["year"].values
    for m, st in enumerate(STYLES):
        typ = st["season"]
        lo_hi = {"winter": (45, 75, 105), "summer": (230, 260, 290)}.get(typ)
        if lo_hi:
            v1, v2 = (25, 35) if core[m] == 0 else (15, 20)
            for y in (2024, 2025, 2026):
                if r_promo.random() < (0.85 if core[m] == 0 else 0.5):
                    part = r_promo.random(Sn) < 0.9
                    for w in np.where(year_of == y)[0]:
                        if age_w[w, m] < 20:
                            continue
                        d = mid_doy[w]
                        v = v1 if lo_hi[0] <= d < lo_hi[1] else (v2 if lo_hi[1] <= d <= lo_hi[2] else 0)
                        if v:
                            md[w, part, m] = np.maximum(md[w, part, m], v)
    for s in range(Sn):  # random spot markdowns (frequent on non-core / declining styles, rare on core)
        for m in range(M):
            slow = core[m] == 0 or g_arr[m] < 0
            w = 0
            while w < W:
                if age_w[w, m] >= 20 and r_promo.random() < (0.012 if slow else 0.004):
                    L = int(r_promo.integers(2, 5))
                    v = float(r_promo.choice([20, 30] if slow else [10, 15, 20]))
                    md[w:w + L, s, m] = np.maximum(md[w:w + L, s, m], v)
                    w += L
                w += 1
    eol_arr = np.array(EOL_MARKDOWN, dtype=float)
    eol_mask = series_has_end[None] & (weeks_rem >= 0) & (weeks_rem <= 7)
    md = np.maximum(md, np.where(eol_mask, eol_arr[np.clip(weeks_rem, 0, 7)], 0))
    md[~elig] = 0

    def total_disc(pd_pct, md_pct):
        d = 1 - (1 - pd_pct / 100.0) * (1 - md_pct / 100.0)
        return np.round(np.minimum(d, 0.60) * 100, 1)

    disc_pct = total_disc(p_disc, md)  # percent, 1 decimal
    lift_a = PROMO_LIFT[p_type] * (1 - disc_pct / 100) ** (-PRICE_ELASTICITY)
    p_type_plan = np.where(known_promo, p_type, 0)
    p_disc_plan = np.where(known_promo, p_disc, 0)
    disc_plan = total_disc(p_disc_plan, md)
    lift_p = PROMO_LIFT[p_type_plan] * (1 - disc_plan / 100) ** (-PRICE_ELASTICITY)

    # ---- events -------------------------------------------------------------
    ev_mult = np.ones((W, Sn, M))
    ev_name = np.full((W, Sn, M), "", dtype=object)
    for name, start, mults, stores_, styles_, subcl in EVENTS:
        w0 = (d2i(start) - wsd[0]) // 7
        assert pd.Timestamp(start).weekday() == 0
        st_i = [s_idx[x] for x in stores_] if stores_ else list(range(Sn))
        if styles_ is not None:
            sty_i = [x - 1 for x in styles_]
        elif subcl is not None:
            sty_i = [m for m in range(M) if sc_of[m] in subcl]
        else:
            sty_i = list(range(M))
        for k, ml in enumerate(mults):
            w = w0 + k
            if 0 <= w < W:
                ev_mult[w][np.ix_(st_i, sty_i)] *= ml
                for s in st_i:
                    for m in sty_i:
                        ev_name[w, s, m] = name if not ev_name[w, s, m] else ev_name[w, s, m] + " / " + name
    ev_flag = (ev_name != "") & elig

    # ---- actual demand ------------------------------------------------------
    sigma = np.array([{"stable": .05, "normal": .12, "variable": .40, "intermittent": .20}[s["var"]]
                      for s in STYLES])
    rho = 0.35
    eps = r_dem.standard_normal((W, Sn, M))
    e = np.empty_like(eps)
    e[0] = eps[0]
    for t in range(1, W):
        e[t] = rho * e[t - 1] + np.sqrt(1 - rho ** 2) * eps[t]
    ln_noise = sigma[None, None, :] * e - 0.5 * sigma[None, None, :] ** 2
    is_var = np.array([s["var"] == "variable" for s in STYLES])
    spike = np.where((r_dem.random((W, Sn, M)) < 0.03) & is_var[None, None, :], 1.8, 1.0)
    mu_actual = mu_common * trend_a * lift_a * ev_mult
    demand = r_dem.poisson(mu_actual * np.exp(ln_noise) * spike)  # (W,S,M) latent true demand

    # ---- business plan (uses planner-visible info only; never the realised demand) ----
    bias = np.exp(r_plan.normal(0, .10, (Sn, M)))
    plan_float = mu_common * trend_p * lift_p * bias[None]
    plan_units = np.maximum(np.round(plan_float * np.exp(r_plan.normal(0, .08, (W, Sn, M)))), 0).astype(np.int64)

    # ---- regular price over time ---------------------------------------------
    up = np.zeros(M, bool)
    for m1 in PRICE_INCREASE_STYLES:
        up[m1 - 1] = True
    reg = np.where(up[None, :] & (wsd[:, None] >= d2i(PRICE_INCREASE_DATE)),
                   np.round(price0[None, :] * 1.06), price0[None, :])  # (W,M)
    reg3 = np.broadcast_to(reg[:, None, :], (W, Sn, M))
    sell = np.round(reg3 * (1 - disc_pct / 100.0), 2)
    plan_rev = np.round(plan_units * reg3 * (1 - disc_plan / 100.0), 2)

    # ---- inventory simulation ----------------------------------------------------
    is_new = launch >= hist_start  # new launches start with empty stock; established products start with stock
    cover = r_inv.uniform(2.2, 3.5, (Sn, M))
    cover = np.where(core[None, :] == 0, r_inv.uniform(1.8, 2.8, (Sn, M)), cover)
    cover = np.where(prone_mask, 1.1, cover)
    pack = np.where(base >= 15, 6, np.where(base >= 5, 3, 1))[None, :]
    minstock = np.where(base < 5, 3, 0)[None, :]
    stop_recv = series_has_end[None] & (weeks_rem <= 5)
    opening = np.zeros((W, Sn, M), np.int64)
    received = np.zeros_like(opening)
    sold = np.zeros_like(opening)
    closing = np.zeros_like(opening)
    sdays = np.zeros_like(opening)
    prev_close = np.zeros((Sn, M), np.int64)
    prev_el = np.zeros((Sn, M), bool)
    for t in range(W):
        el = elig[t]
        first = el & ~prev_el
        newl = first & is_new[None, :]
        target = np.maximum(minstock, np.ceil(cover * plan_float[t])).astype(np.int64)
        op = np.where(prev_el & el, prev_close, 0)
        op = np.where(first & ~is_new[None, :], target, op)
        need = np.maximum(target - op, 0) * np.exp(r_inv.normal(0, .15, (Sn, M)))  # noisy order quantity
        need = np.where(newl, np.ceil(target * 1.6), need)
        rc = (np.ceil(need / pack) * pack).astype(np.int64)
        delayed = r_inv.random((Sn, M)) < 0.04
        rc = np.where(delayed & ~newl, 0, rc)
        rc = np.where(disrupt[t], 0, rc)
        rc = np.where(stop_recv[t] & ~newl, 0, rc)
        # a missing-sales week always has a positive receipt, so (opening - closing) never equals units sold
        rc = np.where(miss[t], np.maximum(rc, pack * r_inv.integers(1, 4, (Sn, M))), rc)
        rc = np.where(el, rc, 0)
        avail = op + rc
        d = demand[t]
        sl = np.minimum(d, avail)
        with np.errstate(divide="ignore", invalid="ignore"):
            sd = np.where(avail == 0, 7, np.where(d > avail, 7 - np.floor(7 * avail / np.where(d == 0, 1, d)), 0))
        opening[t], received[t], sold[t] = np.where(el, op, 0), rc, np.where(el, sl, 0)
        closing[t] = np.where(el, avail - sl, 0)
        sdays[t] = np.where(el, sd, 0).astype(np.int64)
        prev_close = np.where(el, avail - sl, 0)
        prev_el = el


    # ---- assemble flat frame --------------------------------------------------------
    wi, si, mi = [x.ravel() for x in np.meshgrid(np.arange(W), np.arange(Sn), np.arange(M), indexing="ij")]
    fl = lambda a: a.ravel()  # noqa: E731
    el_f, miss_f = fl(elig), fl(miss)
    obs_f = el_f & ~miss_f
    inv_ok = el_f & ~miss_f  # inventory / stockout fields are NULL on (unrecoverable) missing weeks
    not_open = fl(~store_open | np.zeros((W, Sn, M), bool))

    def dstr(arr_days, mask=None):
        s = pd.Series(pd.to_datetime(arr_days, unit="D")).dt.strftime("%Y-%m-%d")
        if mask is not None:
            s = s.where(mask)
        return s.values

    def nz(arr, mask, dtype="Int64"):
        return pd.array(np.where(mask, arr, 0), dtype="Int64") if False else \
            pd.Series(arr).where(mask).astype(dtype).values

    # lifecycle status (product level; weeks x style)
    st_arr = np.full((W, M), "Mature", dtype=object)
    st_arr[age_w < 26] = "Active"
    dec = (has_end[None, :] & (wsd[:, None] + 6 > (end_g[None, :] - 182))) | (wsd[:, None] >= decl_start[None, :])
    st_arr[dec] = "Declining"
    st_arr[has_end[None, :] & (wsd[:, None] > end_g[None, :])] = "Discontinued"
    st_arr[age_w < 0] = "Pre-launch"

    status = np.select([not_open, ~el_f, miss_f], ["Store Not Open", "Not Eligible", "Missing"], "Observed")
    ids = lambda p, n, w: [f"{p}{i + 1:0{w}d}" for i in range(n)]  # noqa: E731
    dv_id, dp_id, cl_id, sc_id, ms_id = ids("DV", 2, 2), ids("DP", 4, 2), ids("CL", 8, 2), ids("SC", 16, 2), ids("MS", 48, 3)
    A = np.array
    hol_df = cal.iloc[wi]
    units_f = fl(sold)

    df = pd.DataFrame({
        "week_start_date": cal["week_start_date"].dt.strftime("%Y-%m-%d").values[wi],
        "year": hol_df["year"].values, "month": hol_df["month"].values,
        "week_of_year": hol_df["week_of_year"].values, "quarter": hol_df["quarter"].values,
        "season": hol_df["season"].values, "holiday_flag": hol_df["holiday_flag"].values,
        "holiday_name": hol_df["holiday_name"].values,
        "division_id": A(dv_id)[dv_of[mi]], "division_name": A(DIVISIONS)[dv_of[mi]],
        "department_id": A(dp_id)[dp_of[mi]], "department_name": A([d for d, _ in DEPARTMENTS])[dp_of[mi]],
        "class_id": A(cl_id)[cl_of[mi]], "class_name": A([c for c, _ in CLASSES])[cl_of[mi]],
        "subclass_id": A(sc_id)[sc_of[mi]], "subclass_name": A([c for c, _ in SUBCLASSES])[sc_of[mi]],
        "master_style_id": A(ms_id)[mi], "master_style_name": A([s["name"] for s in STYLES])[mi],
        "launch_date": dstr(launch[mi]),
        "product_age_weeks": nz(age_w[wi, mi], age_w[wi, mi] >= 0),
        "lifecycle_status": st_arr[wi, mi],
        "eligibility_start_date": dstr(es[si, mi]),
        "eligibility_end_date": dstr(ee[si, mi], ee[si, mi] < FAR),
        "product_eligible_flag": el_f.astype(int),
        "store_id": A(sid)[si], "store_name": A([s[1] for s in STORES])[si],
        "city": A([s[2] for s in STORES])[si], "state": A([s[3] for s in STORES])[si],
        "region": A([s[4] for s in STORES])[si], "store_type": A([s[5] for s in STORES])[si],
        "store_size_sqft": A([s[6] for s in STORES])[si],
        "store_open_date": dstr(open_d[si]),
        "units_sold": nz(units_f, obs_f),
        "regular_price": fl(reg3).astype(float),
        "selling_price": pd.Series(fl(sell)).where(el_f).values,
        "sales_revenue": pd.Series(np.round(units_f * fl(sell), 2)).where(obs_f).values,
        "planned_sales_units": nz(fl(plan_units), el_f),
        "planned_sales_revenue": pd.Series(fl(plan_rev)).where(el_f).values,
        "opening_inventory": nz(fl(opening), inv_ok),
        "received_inventory": nz(fl(received), inv_ok),
        "closing_inventory": nz(fl(closing), inv_ok),
        "stockout_flag": nz((fl(sdays) > 0).astype(int), inv_ok),
        "stockout_days": nz(fl(sdays), inv_ok),
        "availability_pct": pd.Series(np.round((7 - fl(sdays)) / 7 * 100, 2)).where(inv_ok).values,
        "promotion_flag": (fl(p_type) > 0).astype(int),
        "promotion_type": A(PROMO_TYPES, dtype=object)[fl(p_type)],
        "markdown_flag": (fl(md) > 0).astype(int),
        "discount_pct": pd.Series(fl(disc_pct)).where(el_f).values,
        "event_flag": fl(ev_flag).astype(int),
        "event_name": pd.Series(fl(ev_name)).where(fl(ev_flag)).values,
        "series_id": A([f"{sid[s]}_{ms_id[m]}" for s in range(Sn) for m in range(M)])[si * M + mi],
        "missing_data_flag": miss_f.astype(int),
        "data_status": status,
    })
    df["_true_units"] = units_f  # latent truth, only returned in memory for validation; never written to the CSV
    df = df[el_f].sort_values(["store_id", "master_style_id", "week_start_date"], kind="stable").reset_index(drop=True)
    out = df[[c[0] for c in COLUMNS]]
    return (out, df["_true_units"].copy()) if return_truth else out


# ----------------------------------------------------------------------------
# Column catalogue (drives data_dictionary.md)
# ----------------------------------------------------------------------------
COLUMNS = [
    # name, dtype, group, description, values / notes
    ("week_start_date", "date (YYYY-MM-DD)", "A. Time & calendar", "Monday that starts the week (Mon-Sun). Each series is its most recent N consecutive weeks.", "Mondays from 2024-01-08 to 2026-12-28; every series ends on 2026-12-28."),
    ("year", "int", "A. Time & calendar", "Calendar year of week_start_date.", "2024-2026."),
    ("month", "int", "A. Time & calendar", "Calendar month of week_start_date.", "1-12."),
    ("week_of_year", "int", "A. Time & calendar", "ISO-8601 week number of week_start_date.", "1-53. Note: 2024-12-30 is ISO week 1 although `year` = 2024."),
    ("quarter", "int", "A. Time & calendar", "Calendar quarter of week_start_date.", "1-4."),
    ("season", "string", "A. Time & calendar", "Meteorological season from the month of week_start_date.", "Winter (Dec-Feb), Spring (Mar-May), Summer (Jun-Aug), Fall (Sep-Nov)."),
    ("holiday_flag", "int", "A. Time & calendar", "1 if the Mon-Sun week contains a modelled US holiday/retail event.", "0/1."),
    ("holiday_name", "string, nullable", "A. Time & calendar", "Holiday name(s) in that week; several joined with ' / '.", "New Year's Day, Valentine's Day, Presidents' Day, Mother's Day, Memorial Day, Father's Day, Independence Day, Labor Day, Thanksgiving / Black Friday, Cyber Monday, Christmas. Null if none."),
    ("division_id", "string", "B. Product hierarchy", "Unique division identifier.", "DV01-DV02."),
    ("division_name", "string", "B. Product hierarchy", "Division name.", "Women, Men."),
    ("department_id", "string", "B. Product hierarchy", "Unique department identifier.", "DP01-DP04."),
    ("department_name", "string", "B. Product hierarchy", "Department name.", "Women's Apparel, Women's Accessories, Men's Apparel, Men's Accessories."),
    ("class_id", "string", "B. Product hierarchy", "Unique class identifier.", "CL01-CL08."),
    ("class_name", "string", "B. Product hierarchy", "Class name (unique).", "e.g. Women's Bottoms, Men's Outerwear."),
    ("subclass_id", "string", "B. Product hierarchy", "Unique subclass identifier.", "SC01-SC16."),
    ("subclass_name", "string", "B. Product hierarchy", "Subclass name (unique).", "e.g. Leggings, Men's Shorts, Women's Jackets."),
    ("master_style_id", "string", "B. Product hierarchy", "Unique master-style identifier.", "MS001-MS048."),
    ("master_style_name", "string", "B. Product hierarchy", "Illustrative master-style name (synthetic).", "48 names, 3 per subclass."),
    ("launch_date", "date", "C. Product attributes & lifecycle", "Original (global) product launch Monday. Constant per style. Equals the first record date for new launches; earlier for established products with limited data.", "2019-2026."),
    ("product_age_weeks", "int, nullable", "C. Product attributes & lifecycle", "Whole weeks between launch_date and week_start_date (age as of that week, not today).", ">= 0."),
    ("lifecycle_status", "string", "C. Product attributes & lifecycle", "Product-level lifecycle stage in that week (same for all stores).", "Active (age < 26 wks); Mature; Declining (styles in sustained decline). Pre-launch and Discontinued are defined but do not occur: series only contain weeks inside the selling window."),
    ("eligibility_start_date", "date", "C. Product attributes & lifecycle", "First date the style may be sold in this store: max(launch_date, store opening). Never later than the series' first record.", "Constant per Store x Style."),
    ("eligibility_end_date", "date, nullable", "C. Product attributes & lifecycle", "Last selling day (Sunday) in this store. Null = open-ended (still sold).", "NULL for every series in this version (all series end on the common final date)."),
    ("product_eligible_flag", "int", "C. Product attributes & lifecycle", "1 if the store is open and the whole week lies inside the eligibility window.", "0/1."),
    ("store_id", "string", "D. Store attributes", "Unique store identifier.", "ST01-ST05."),
    ("store_name", "string", "D. Store attributes", "Synthetic store name.", ""),
    ("city", "string", "D. Store attributes", "Store city.", "New York, Los Angeles, Chicago, Miami, Seattle."),
    ("state", "string", "D. Store attributes", "US state (2-letter).", "NY, CA, IL, FL, WA."),
    ("region", "string", "D. Store attributes", "Geographic region.", "Northeast, West, Midwest, South."),
    ("store_type", "string", "D. Store attributes", "Physical store format.", "Flagship, Mall, Street, Lifestyle Center."),
    ("store_size_sqft", "int", "D. Store attributes", "Store size in square feet.", ""),
    ("store_open_date", "date", "D. Store attributes", "Store opening date (all five stores opened before the history window).", ""),
    ("units_sold", "int, nullable", "E. Sales & pricing", "Recorded weekly units sold - the primary forecasting target. NULL on Missing weeks. 0 = genuine zero (if stockout_flag = 0). Capped by inventory when stockout_flag = 1.", ">= 0."),
    ("regular_price", "float (USD)", "E. Sales & pricing", "Regular list price in effect that week (a few styles take a +6% increase on 2025-07-07). Populated on every row (product attribute).", ""),
    ("selling_price", "float (USD), nullable", "E. Sales & pricing", "Average effective selling price = regular_price x (1 - discount_pct/100), rounded to cents. Populated whenever the product is eligible (also for Missing weeks); null otherwise.", "<= regular_price."),
    ("sales_revenue", "float (USD), nullable", "E. Sales & pricing", "units_sold x selling_price (rounded to cents). Null whenever units_sold is null.", ""),
    ("planned_sales_units", "int, nullable", "E. Sales & pricing", "Business plan for weekly units, built from planner-visible information only (never from realised sales). Provided for every eligible week, including Missing weeks; null when not eligible.", ">= 0."),
    ("planned_sales_revenue", "float (USD), nullable", "E. Sales & pricing", "planned_sales_units x regular_price x (1 - planned discount).", ""),
    ("opening_inventory", "int, nullable", "F. Inventory & availability", "On-hand units at the start of the week. Equals the previous week's closing_inventory (0 for the first eligible week of a launch). NULL on Missing weeks.", ">= 0."),
    ("received_inventory", "int, nullable", "F. Inventory & availability", "Units received during the week (available to sell that week). NULL on Missing weeks.", ">= 0."),
    ("closing_inventory", "int, nullable", "F. Inventory & availability", "opening + received - units sold. NULL on Missing weeks.", ">= 0."),
    ("stockout_flag", "int, nullable", "F. Inventory & availability", "1 if demand exceeded available stock (or stock was zero) so sales were constrained.", "0/1; NULL on Missing weeks."),
    ("stockout_days", "int, nullable", "F. Inventory & availability", "Days of the week the product was unavailable. If demand D > available A: 7 - floor(7*A/D); 7 if A = 0.", "0-7; NULL on Missing weeks."),
    ("availability_pct", "float, nullable", "F. Inventory & availability", "(7 - stockout_days) / 7 x 100.", "0-100; NULL on Missing weeks."),
    ("promotion_flag", "int", "G. Promotions, markdowns & events", "1 if a promotion was active (0 on non-eligible rows).", "0/1."),
    ("promotion_type", "string, nullable", "G. Promotions, markdowns & events", "Promotion type.", "Member Exclusive Offer, Seasonal Promotion, Bundle & Save, Free Gift With Purchase (no price cut), Holiday Gift Event."),
    ("markdown_flag", "int", "G. Promotions, markdowns & events", "1 if a markdown was active (clearance, end-of-life staging, spot markdown).", "0/1."),
    ("discount_pct", "float, nullable", "G. Promotions, markdowns & events", "Effective % reduction vs regular price (promo and markdown combine multiplicatively, capped at 60%).", "0-60; null when not eligible."),
    ("event_flag", "int", "G. Promotions, markdowns & events", "1 if a one-off event affected the store/style that week (eligible rows only).", "0/1."),
    ("event_name", "string, nullable", "G. Promotions, markdowns & events", "One-off event name(s).", "Winter Storm Closure, Hurricane Closure, NYC Marathon Pop-Up, Store Remodel, Ambassador Drop, Heat Wave, Brand Anniversary Event, Limited Collab Drop, Local Run Club Launch."),
    ("series_id", "string", "H. Data quality & series", "Store x Master Style key: `<store_id>_<master_style_id>`.", "240 series."),
    ("missing_data_flag", "int", "H. Data quality & series", "1 if the sales observation is unavailable (units_sold NULL). All missing weeks are unrecoverable.", "0/1."),
    ("data_status", "string", "H. Data quality & series", "Row status.", "Observed; Missing (sales, revenue, inventory and stockout fields all NULL). Not Eligible and Store Not Open are defined but unused in this version."),
]
INT_COLS = ["units_sold", "product_age_weeks", "planned_sales_units", "opening_inventory", "received_inventory",
            "closing_inventory", "stockout_flag", "stockout_days"]
DATE_COLS = ["week_start_date", "launch_date", "eligibility_start_date", "eligibility_end_date", "store_open_date"]


def write_csv(df: pd.DataFrame, path: Path) -> str:
    df.to_csv(path, index=False, na_rep="", float_format="%.2f", lineterminator="\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------
DUR_LABEL = {156: "3 years", 130: "2.5 years", 104: "2 years", 78: "1.5 years", 52: "1 year",
             26: "6 months", 13: "3 months", 9: "2 months"}
INV_FIELDS = ["opening_inventory", "received_inventory", "closing_inventory",
              "stockout_flag", "stockout_days", "availability_pct"]
EXPECTED_WEEKS = {f"MS{m1:03d}": HIST_WEEKS.get(m1, N_WEEKS) for m1 in range(1, 49)}
COMPLETE_IDS = {f"MS{m1:03d}" for m1 in COMPLETE_STYLES}
R_BAL1 = "closing != opening + received - units_sold (observed)"
R_BAL2 = "units_sold > opening + received"
R_FLOW = "Inventory flow break: opening != previous closing"
R_CAL = "Weekly calendar continuity: consecutive week_start_date gap != 7 days"
R_DUP = "Duplicate Week x Store x Master Style"


def md_table(df: pd.DataFrame) -> str:
    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
            return ""
        if isinstance(v, (float, np.floating)):
            return f"{int(v):,}" if float(v).is_integer() else f"{v:,.2f}"
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return str(v)
    out = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "|".join(["---"] * len(df.columns)) + "|"]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(out)


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={c: "Int64" for c in INT_COLS}, parse_dates=DATE_COLS)


def run_checks(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return a table of rule -> violating rows and a row-level union mask."""
    keys = ["week_start_date", "store_id", "master_style_id"]
    rules: list[tuple[str, pd.Series]] = []
    f = lambda s: s.fillna(False).astype(bool)  # noqa: E731
    st = df["data_status"]
    obs = st.eq("Observed")
    miss = st.eq("Missing")
    el = df["product_eligible_flag"].eq(1)
    n_na = df[INV_FIELDS].isna().sum(axis=1)

    rules.append((R_DUP, df.duplicated(keys, keep=False)))
    neg = pd.Series(False, index=df.index)
    for c in ["units_sold", "opening_inventory", "received_inventory", "closing_inventory",
              "planned_sales_units", "stockout_days", "regular_price"]:
        neg |= f(df[c] < 0)
    rules.append(("Negative sales / inventory / plan quantities", neg))
    rules.append(("selling_price > regular_price", f(df["selling_price"] > df["regular_price"] + 1e-9)))
    disc_calc = 100 * (df["regular_price"] - df["selling_price"]) / df["regular_price"]
    rules.append(("discount_pct inconsistent with prices (>0.05 pp)", f((disc_calc - df["discount_pct"]).abs() > 0.05)))
    rev_calc = (df["units_sold"].astype(float) * df["selling_price"]).round(2)
    rules.append(("sales_revenue != units_sold x selling_price", f((df["sales_revenue"] - rev_calc).abs() > 0.011)))
    rules.append(("stockout_days outside 0-7", f((df["stockout_days"] < 0) | (df["stockout_days"] > 7))))
    rules.append(("availability_pct outside 0-100 or != (7-days)/7", f(
        (df["availability_pct"] < 0) | (df["availability_pct"] > 100)
        | ((df["availability_pct"] - (7 - df["stockout_days"].astype(float)) / 7 * 100).abs() > 0.011))))
    avail = df["opening_inventory"] + df["received_inventory"]
    rules.append((R_BAL2, f(obs & (df["units_sold"] > avail))))
    rules.append((R_BAL1, f(obs & (df["closing_inventory"] != avail - df["units_sold"]))))
    d2 = df.sort_values(["series_id", "week_start_date"])
    prev_close = d2.groupby("series_id")["closing_inventory"].shift(1)
    brk = d2["opening_inventory"].notna() & prev_close.notna() & (d2["opening_inventory"] != prev_close)
    rules.append((R_FLOW, f(brk.reindex(df.index))))
    gap = d2.groupby("series_id")["week_start_date"].diff().dt.days
    rules.append((R_CAL, f((gap.notna() & gap.ne(7)).reindex(df.index))))
    rules.append(("Series does not end on 2026-12-28",
                  df.groupby("series_id")["week_start_date"].transform("max").ne(END_DATE)))
    rules.append(("Series row count != assigned history length",
                  df.groupby("series_id")["week_start_date"].transform("size").ne(df["master_style_id"].map(EXPECTED_WEEKS))))
    pre = (df["week_start_date"] < df["launch_date"]) | (df["week_start_date"] < df["eligibility_start_date"]) | (
        df["eligibility_end_date"].notna() & (df["week_start_date"] + pd.Timedelta(days=6) > df["eligibility_end_date"]))
    rules.append(("Record before launch / eligibility start (or after end)", f(pre)))
    age_calc = ((df["week_start_date"] - df["launch_date"]).dt.days // 7)
    rules.append(("product_age_weeks wrong (relative to historical week)", f(df["product_age_weeks"] != age_calc)))
    bad_status = (
        (obs & (df["units_sold"].isna() | df["missing_data_flag"].ne(0) | n_na.gt(0)))
        | (miss & (df["units_sold"].notna() | df["missing_data_flag"].ne(1)))
        | (st.isin(["Not Eligible", "Store Not Open"]) & (df["units_sold"].notna() | df["missing_data_flag"].ne(0)))
        | (st.isin(["Observed", "Missing"]) & df["product_eligible_flag"].ne(1)))
    rules.append(("data_status / missing flag / units_sold null-pattern inconsistent", f(bad_status)))
    rules.append(("Missing week keeps any inventory / stockout value or revenue (reconstructable)",
                  f(miss & (n_na.ne(len(INV_FIELDS)) | df["sales_revenue"].notna()))))
    rules.append(("Missing week zero-filled (units_sold = 0 while missing_data_flag = 1)", f(miss & df["units_sold"].eq(0))))
    ne = ~el
    rules.append(("Non-eligible rows carrying sales / inventory / plan values", f(ne & (
        df[["units_sold", "sales_revenue", "opening_inventory", "closing_inventory", "stockout_flag",
            "planned_sales_units", "selling_price"]].notna().any(axis=1)))))
    so = df["stockout_flag"].eq(1)
    rules.append(("Stockout inconsistent (flag vs days, closing != 0, units != available)", f(
        ((df["stockout_flag"].eq(1) != df["stockout_days"].gt(0)) & df["stockout_flag"].notna())
        | (obs & so & ((df["closing_inventory"] != 0) | (df["units_sold"] != avail))))))
    rules.append(("Plan missing on eligible week", f(el & df["planned_sales_units"].isna())))
    rules.append(("Promotion / markdown / discount flags inconsistent", f(
        (df["promotion_flag"].eq(1) != df["promotion_type"].notna())
        | (df["discount_pct"].gt(0) & df["promotion_flag"].eq(0) & df["markdown_flag"].eq(0))
        | ((df["promotion_type"].eq("Free Gift With Purchase") | df["promotion_flag"].eq(0)) & df["markdown_flag"].eq(0) & df["discount_pct"].gt(0)))))
    rules.append(("Calendar columns inconsistent with week_start_date", f(
        (df["year"] != df["week_start_date"].dt.year) | (df["month"] != df["week_start_date"].dt.month)
        | (df["quarter"] != df["week_start_date"].dt.quarter)
        | (df["week_of_year"] != df["week_start_date"].dt.isocalendar().week.astype(int))
        | (df["week_start_date"].dt.weekday != 0) | (df["holiday_flag"].eq(1) != df["holiday_name"].notna()))))
    for parent, child in [("division_id", "department_id"), ("department_id", "class_id"),
                          ("class_id", "subclass_id"), ("subclass_id", "master_style_id")]:
        rules.append((f"Hierarchy: {child} maps to >1 {parent}", df[child].map(df.groupby(child)[parent].nunique()).gt(1)))
    for lvl in ["division", "department", "class", "subclass", "master_style"]:
        n_id = df.groupby(f"{lvl}_id")[f"{lvl}_name"].nunique()
        n_nm = df.groupby(f"{lvl}_name")[f"{lvl}_id"].nunique()
        rules.append((f"Hierarchy: {lvl} id<->name not one-to-one",
                      df[f"{lvl}_id"].map(n_id).gt(1) | df[f"{lvl}_name"].map(n_nm).gt(1)))
    sc = ["store_name", "city", "state", "region", "store_type", "store_size_sqft", "store_open_date"]
    bad_store = pd.Series(False, index=df.index)
    for c in sc:
        bad_store |= df["store_id"].map(df.groupby("store_id")[c].nunique()).gt(1)
    rules.append(("Store attributes vary within store_id", bad_store))
    bad_prod = pd.Series(False, index=df.index)
    for c in ["launch_date"]:
        bad_prod |= df["master_style_id"].map(df.groupby("master_style_id")[c].nunique()).gt(1)
    rules.append(("Product attributes (launch_date) vary within style", bad_prod))
    cm = df["master_style_id"].isin(COMPLETE_IDS)
    cnt = df.groupby("series_id")["units_sold"].transform("count")
    rules.append(("Complete-history style series without 156 valid sales weeks", cm & cnt.ne(N_WEEKS)))
    rules.append(("Complete-history style not launched / store not open before history window",
                  cm & ((df["launch_date"] >= START) | (df["store_open_date"] >= START))))
    lag_like = [c for c in df.columns if re.search(r"(^|_)(lag|rolling|roll)(_|\d|$)", c.lower())]
    rules.append(("Lag / rolling feature columns present", pd.Series(bool(lag_like), index=df.index)))
    tab = pd.DataFrame({"Rule": [r[0] for r in rules], "Violating rows": [int(r[1].sum()) for r in rules]})
    union = pd.Series(False, index=df.index)
    for _, mk in rules:
        union |= mk.fillna(False).astype(bool)
    return tab, union


def series_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid, g in df.groupby("series_id", sort=False):
        status = g["data_status"].values
        u = g["units_sold"].astype(float).values
        obs = status == "Observed"
        miss = status == "Missing"
        so = g["stockout_flag"].fillna(0).astype(int).values == 1
        run = mx = 0
        for x in miss:
            run = run + 1 if x else 0
            mx = max(mx, run)
        clean = obs & ~so
        mean = u[clean].mean() if clean.any() else np.nan
        cv = u[clean].std() / mean if clean.any() and mean > 0 else np.nan
        seas = np.nan
        if clean.sum() >= 52 and mean >= 3:
            mm = pd.Series(u[clean]).groupby(g["month"].values[clean]).mean()
            seas = mm.max() / max(mm.min(), 0.1 * mm.mean())
        tr = np.nan
        if len(g) >= 104:
            a, b = np.nanmean(u[-52:]), np.nanmean(u[-104:-52])
            tr = a / b if b > 0 else np.nan
        n = len(g)
        rows.append(dict(series_id=sid, store_id=g["store_id"].iat[0], master_style_id=g["master_style_id"].iat[0],
                         core=STYLE_CORE[g["master_style_id"].iat[0]], weeks=n, obs_n=int(obs.sum()), miss_n=int(miss.sum()),
                         miss_rate=miss.sum() / n, max_miss_run=mx,
                         zero_n=int((obs & (u == 0) & ~so).sum()), zero_rate=(obs & (u == 0) & ~so).sum() / max(obs.sum(), 1),
                         so_n=int(so.sum()), so_rate=so.sum() / n, mean_units=mean, cv=cv, seas_ratio=seas,
                         trend_ratio=tr))
    return pd.DataFrame(rows).set_index("series_id")


SAMPLE_COLS = ["week_start_date", "series_id", "launch_date", "product_age_weeks", "lifecycle_status", "units_sold",
               "planned_sales_units", "data_status", "stockout_flag", "opening_inventory", "received_inventory",
               "closing_inventory", "promotion_flag", "markdown_flag", "discount_pct"]


def sample_rows(df, sid, kind, n=4):
    g = df[df["series_id"] == sid]
    if kind == "first_last":
        s = pd.concat([g.head(3), g.tail(2)])
    elif kind == "missing":
        i = int(np.where(g["data_status"].values == "Missing")[0][0])
        s = g.iloc[max(i - 2, 0): i + 4]
    elif kind == "zero":
        s = g[g["data_status"].eq("Observed") & g["units_sold"].eq(0) & g["stockout_flag"].eq(0)].head(n)
    elif kind == "stockout":
        s = g[g["stockout_flag"].eq(1)].head(n)
    else:
        s = g.head(n)
    s = s[SAMPLE_COLS].copy()
    s["week_start_date"] = s["week_start_date"].dt.strftime("%Y-%m-%d")
    s["launch_date"] = s["launch_date"].dt.strftime("%Y-%m-%d")
    return s


def build_report(df, sha, repro_ok, out_dir: Path, truth: pd.Series):
    tab, union = run_checks(df)
    viol = dict(zip(tab["Rule"], tab["Violating rows"]))
    m = series_metrics(df)
    n_series = df["series_id"].nunique()
    st = df["data_status"]
    obs = df[st.eq("Observed")]
    units = obs["units_sold"].astype(float)
    ms = df.drop_duplicates("master_style_id").set_index("master_style_id")
    sweeks = m.groupby("master_style_id")["weeks"].first()
    first_week = df.groupby("master_style_id")["week_start_date"].min()
    launch = ms["launch_date"]
    m["new_launch"] = m["master_style_id"].map(lambda x: launch[x] >= first_week[x])
    complete_series = m[(m.weeks == N_WEEKS) & (m.miss_n == 0) & (m.obs_n == N_WEEKS)]
    complete_styles = sweeks[sweeks == N_WEEKS].index
    new_styles = [x for x in sweeks.index if launch[x] >= first_week[x]]
    recent6 = [x for x in sweeks.index if sweeks[x] <= 26]
    est_limited = [x for x in sweeks.index if sweeks[x] < N_WEEKS and launch[x] < first_week[x]]

    # ---- coverage summary table ----
    rows = []
    for wks in sorted(m["weeks"].unique(), reverse=True):
        sub = df[df["series_id"].map(m["weeks"]) == wks]
        rows.append((f"{DUR_LABEL.get(wks, str(wks) + ' weeks')} ({wks} wks)", f"{sub.week_start_date.min():%Y-%m-%d}",
                     f"{sub.week_start_date.max():%Y-%m-%d}", sub.master_style_id.nunique(), sub.store_id.nunique(),
                     sub.series_id.nunique(), len(sub), int(sub.units_sold.notna().sum()),
                     int(sub.data_status.eq("Missing").sum())))
    cov = pd.DataFrame(rows, columns=["Historical duration", "Starting date", "Ending date", "Master styles", "Stores",
                                      "Time series", "Weekly records", "Valid sales obs.", "Missing sales obs."])
    tot = pd.DataFrame([("Total", f"{df.week_start_date.min():%Y-%m-%d}", f"{df.week_start_date.max():%Y-%m-%d}",
                         int(cov["Master styles"].sum()), df.store_id.nunique(), int(cov["Time series"].sum()),
                         int(cov["Weekly records"].sum()), int(cov["Valid sales obs."].sum()),
                         int(cov["Missing sales obs."].sum()))], columns=cov.columns)
    cov_full = pd.concat([cov, tot], ignore_index=True)

    zero_n = int((obs["units_sold"].eq(0) & obs["stockout_flag"].eq(0)).sum())
    so_n = int(df["stockout_flag"].eq(1).sum())
    dist = units.describe(percentiles=[.25, .5, .75, .9, .95, .99])
    dist_df = pd.DataFrame({"Statistic": ["count", "mean", "std", "min", "25%", "50%", "75%", "90%", "95%", "99%", "max"],
                            "units_sold": [dist["count"], dist["mean"], dist["std"], dist["min"], dist["25%"], dist["50%"],
                                           dist["75%"], dist["90%"], dist["95%"], dist["99%"], dist["max"]]})
    bins = [-1, 0, 2, 5, 10, 20, 50, 100, 1e9]
    labs = ["0", "1-2", "3-5", "6-10", "11-20", "21-50", "51-100", ">100"]
    hist = pd.cut(units, bins, labels=labs).value_counts().reindex(labs).rename_axis("units_sold bucket").reset_index(name="Observed rows")
    hist["Share %"] = (hist["Observed rows"] / hist["Observed rows"].sum() * 100).round(1)
    by_dep = obs.groupby("department_name").agg(rows=("units_sold", "size"), mean_units=("units_sold", lambda x: x.astype(float).mean()),
                                                total_units=("units_sold", lambda x: x.astype(float).sum())).reset_index()
    by_store = obs.groupby("store_name").agg(rows=("units_sold", "size"), mean_units=("units_sold", lambda x: x.astype(float).mean())).reset_index()

    # ---- reconstruction test on missing weeks ----
    d2 = df.assign(truth=truth).sort_values(["series_id", "week_start_date"])
    prev_close = d2.groupby("series_id")["closing_inventory"].shift(1)
    next_open = d2.groupby("series_id")["opening_inventory"].shift(-1)
    mrow = d2["data_status"].eq("Missing")
    both = mrow & prev_close.notna() & next_open.notna()
    est = (prev_close - next_open).astype(float)
    exact_inv = int((both & (est == d2["truth"])).sum())
    exact_plan = int((mrow & (d2["planned_sales_units"].astype(float) == d2["truth"])).sum())
    exact_px = int((mrow & d2["sales_revenue"].notna()).sum())
    rec = pd.DataFrame([
        ("Missing weeks (data_status = Missing)", int(mrow.sum())),
        ("... with all 6 inventory / stockout fields and revenue NULL", int((mrow & d2[INV_FIELDS].isna().all(axis=1) & d2["sales_revenue"].isna()).sum())),
        ("... where both neighbouring weeks give opening/closing balances (best-case attack)", int(both.sum())),
        ("... of which units_sold exactly equals (previous closing - next opening)", exact_inv),
        ("... where units_sold equals planned_sales_units (coincidence only)", exact_plan),
        ("... with sales_revenue retained (would allow price-based recovery)", exact_px)], columns=["Reconstruction test", "Rows"])
    rec_note = ("`truth` is the true generated units, held in memory only (never written to the CSV). Missing weeks always receive a "
                "positive, noisy inventory receipt, so (previous closing - next opening) understates the true units; the receipt "
                "quantity of the missing week is NULL and cannot be recovered. Revenue is NULL, and the plan is generated "
                "independently with its own bias and noise.")

    # ---- pattern sanity ----
    clean = obs[obs["promotion_flag"].eq(0) & obs["markdown_flag"].eq(0) & obs["stockout_flag"].eq(0)
                & obs["holiday_flag"].eq(0) & obs["event_flag"].eq(0)].copy()
    clean["u"] = clean["units_sold"].astype(float)
    sn = clean[clean["subclass_name"].isin(["Women's Shorts", "Men's Shorts", "Women's Tank Tops", "Women's Jackets",
                                           "Men's Jackets", "Leggings", "Men's Socks", "Women's Bags"]) & clean["master_style_id"].map(STYLE_CORE).eq(1)]
    pv = sn.pivot_table(index="subclass_name", columns="season", values="u", aggfunc="mean")[["Winter", "Spring", "Summer", "Fall"]]
    pv["Summer / Winter"] = pv["Summer"] / pv["Winter"]
    pv = pv.reset_index()
    base_s = clean.groupby("series_id")["u"].mean()
    o2 = obs[obs["stockout_flag"].eq(0)].copy()
    o2["u"] = o2["units_sold"].astype(float)
    o2["rel"] = o2["u"] / o2["series_id"].map(base_s)
    o2 = o2[o2["series_id"].map(base_s) > 2]
    lift = pd.DataFrame({"Condition": ["Promotion active (no markdown)", "Markdown active", "No promo / markdown"],
                         "Mean units vs series baseline": [
                             o2[o2["promotion_flag"].eq(1) & o2["markdown_flag"].eq(0)]["rel"].mean(),
                             o2[o2["markdown_flag"].eq(1)]["rel"].mean(),
                             o2[o2["promotion_flag"].eq(0) & o2["markdown_flag"].eq(0)]["rel"].mean()]})
    hh = o2.groupby("holiday_name")["rel"].mean().sort_values(ascending=False).head(5).rename_axis("Holiday week").reset_index(name="Mean units vs baseline")
    wape_plan = (obs["units_sold"].astype(float) - obs["planned_sales_units"].astype(float)).abs().sum() / units.sum()
    bias_plan = (obs["planned_sales_units"].astype(float).sum() - units.sum()) / units.sum()
    corr = np.corrcoef(obs["units_sold"].astype(float), obs["planned_sales_units"].astype(float))[0, 1]
    cs = m.loc[complete_series.index]
    cs_so = int((cs.so_rate >= .05).sum())
    cs_zero = int((cs.zero_rate >= .20).sum())
    cs_stable = int((cs.cv <= .5).sum())

    # ---- scenarios ----
    sc = []

    def add(title, mask, order=None, note=""):
        ids_ = m.index[mask]
        ex = None
        if len(ids_):
            ex = ids_[0] if order is None else m.loc[ids_].sort_values(order[0], ascending=order[1]).index[0]
        sc.append((title, len(ids_), m.loc[ids_, "master_style_id"].nunique() if len(ids_) else 0, ex or "-", note))

    add("Complete 3-year history, no missing (156 valid weeks)", m.index.isin(complete_series.index), ("obs_n", False))
    add("Limited duration (< 156 weeks)", m.weeks < N_WEEKS, ("weeks", True))
    add("Established product with limited data (launched before its first record)", (m.weeks < N_WEEKS) & ~m.new_launch, ("weeks", False))
    add("Launched inside the history window (new launch)", m.new_launch, ("weeks", False))
    add("Recently launched (<= 26 weeks, < 6 months)", m.weeks <= 26, ("weeks", True))
    add("Stable weekly demand (CV <= 0.35, no zero weeks)", (m.cv <= .35) & (m.zero_n == 0) & (m.weeks >= 100), ("cv", True))
    add("Highly variable demand (CV >= 0.60)", (m.cv >= .60) & (m.mean_units >= 3), ("cv", False))
    add("Frequent genuine zero-sales weeks (>= 20% of observed weeks)", m.zero_rate >= .20, ("zero_rate", False))
    add("Missing sales observations (any)", m.miss_n > 0, ("miss_n", False))
    add("Consecutive missing weeks (gap >= 3 weeks)", m.max_miss_run >= 3, ("max_miss_run", False))
    add("Stockout periods (>= 5% of weeks)", m.so_rate >= .05, ("so_rate", False))
    add("Strong seasonality (peak/trough monthly mean >= 2.0)", m.seas_ratio >= 2.0, ("seas_ratio", False))
    add("Increasing / decreasing trend (last 52 wks vs prior 52 wks >= 1.2 or <= 0.8)", (m.trend_ratio >= 1.2) | (m.trend_ratio <= .8), ("trend_ratio", False))

    L = []
    ap = L.append
    ap("# Data Validation Report\n")
    ap(f"_Generated by `generate_synthetic_data.py` (seed {SEED}). Validation was run on the CSV file as written to disk._\n")
    ap("> **Synthetic data.** No confidential lululemon data is used. Product names are illustrative and the hierarchy is not lululemon's internal classification.\n")
    ap("## 1. Overall result\n")
    ap(f"* **Records violating any consistency rule: {int(union.sum()):,}** (rules checked: {len(tab)}).")
    ap(f"* Duplicate Week x Store x Master Style records: **{viol[R_DUP]:,}**.")
    ap(f"* Inventory balance violations (observed weeks, balance / availability / week-to-week flow): **{viol[R_BAL1] + viol[R_BAL2] + viol[R_FLOW]:,}**.")
    ap(f"* Weekly calendar continuity violations: **{viol[R_CAL]:,}**.")
    ap(f"* Reproducibility: two independent generations in the same run were identical: **{repro_ok}**. SHA-256 of the CSV: `{sha}`.\n")
    ap("## 2. Dataset structure\n")
    struct = pd.DataFrame([
        ("Total rows (expected 33,650)", len(df)), ("Total columns (expected 53)", df.shape[1]),
        ("Master styles (expected 48)", df.master_style_id.nunique()), ("Stores (expected 5)", df.store_id.nunique()),
        ("Store x Master Style series (expected 240)", n_series),
        ("Complete three-year series (expected 195)", len(complete_series)),
        ("Limited-history series (expected 45)", n_series - len(complete_series)),
        ("Divisions / departments / classes / subclasses", f"{df.division_id.nunique()} / {df.department_id.nunique()} / {df.class_id.nunique()} / {df.subclass_id.nunique()}"),
        ("Date range", f"{df.week_start_date.min():%Y-%m-%d} to {df.week_start_date.max():%Y-%m-%d}"),
        ("Distinct week_start_date values", df.week_start_date.nunique()),
        ("Complete-history / limited-history master styles", f"{len(COMPLETE_IDS)} / {df.master_style_id.nunique() - len(COMPLETE_IDS)}")],
        columns=["Metric", "Value"])
    ap(md_table(struct) + "\n")
    ap("### Row status\n")
    ap(md_table(st.value_counts().rename_axis("data_status").reset_index(name="Rows")) + "\n")
    ap("`Not Eligible` and `Store Not Open` are valid statuses but have no rows in this version: each series contains only its assigned history window, all stores opened before the first week, and every series ends on the common final date.\n")
    ap("## 3. Historical coverage summary\n")
    ap(md_table(cov_full) + "\n")
    ap("Every series ends on **2026-12-28**; its start date is `2026-12-28 - (weeks - 1) weeks`. Series are consecutive Mondays with no gaps and no rows before the start date.\n")
    ap(md_table(pd.DataFrame([
        ("Master styles with complete three-year history", f"{len(complete_styles)} of 48 ({len(complete_styles) / 48:.2%})"),
        ("Complete three-year series (156 valid sales weeks, no missing)", f"{len(complete_series)} of {n_series}"),
        ("Recently launched products (launched inside the history window)", f"{len(new_styles)} styles ({', '.join(sorted(new_styles))})"),
        ("... of which launched < 6 months before the end date", f"{len(recent6)} styles ({', '.join(sorted(recent6))})"),
        ("Established products with limited historical data", f"{len(est_limited)} styles ({', '.join(sorted(est_limited))})")],
        columns=["Metric", "Value"])) + "\n")
    ap("## 4. Observation counts\n")
    ev = pd.DataFrame([
        ("Missing sales observations (units_sold NULL, missing_data_flag = 1)", int(df.missing_data_flag.sum())),
        ("  series affected", int((m.miss_n > 0).sum())),
        ("  master styles affected", int(m[m.miss_n > 0].master_style_id.nunique())),
        ("Genuine zero-sales observations (observed, units = 0, no stockout)", zero_n),
        ("Stockout observations (stockout_flag = 1)", so_n),
        ("Observed rows with units_sold = 0 that are stockouts (not genuine zeros)", int((obs.units_sold.eq(0) & obs.stockout_flag.eq(1)).sum())),
        ("Promotion observations (promotion_flag = 1)", int(df.promotion_flag.sum())),
        ("Markdown observations (markdown_flag = 1)", int(df.markdown_flag.sum())),
        ("Rows with both promotion and markdown", int((df.promotion_flag.eq(1) & df.markdown_flag.eq(1)).sum())),
        ("Holiday-week rows", int(df.holiday_flag.sum())), ("Event rows (event_flag = 1)", int(df.event_flag.sum())),
        ("Complete three-year series with stockout weeks >= 5%", cs_so),
        ("Complete three-year series with genuine-zero weeks >= 20%", cs_zero),
        ("Complete three-year series with CV <= 0.50", cs_stable)],
        columns=["Metric", "Count"])
    ap(md_table(ev) + "\n")
    ap("Missing, genuine zero, stockout and short-history series are distinct: missing weeks have `units_sold` NULL and `missing_data_flag` = 1; genuine zeros are 0 with flag 0; stockouts keep the constrained units with `stockout_flag` = 1; short histories simply have fewer rows.\n")
    ap("## 5. Consistency rule results\n")
    ap(md_table(tab) + "\n")
    ap("## 6. Missing-data reconstruction test\n")
    ap(md_table(rec) + "\n")
    ap(rec_note + "\n")
    ap("## 7. Distribution of weekly sales (observed rows)\n")
    ap(md_table(dist_df) + "\n")
    ap(md_table(hist) + "\n")
    ap("Mean weekly units by department and store:\n")
    ap(md_table(by_dep) + "\n")
    ap(md_table(by_store) + "\n")
    ap("## 8. Demand-pattern sanity checks\n")
    ap("Mean weekly units by season for complete-history styles (non-promo, non-markdown, non-stockout, non-holiday, non-event weeks):\n")
    ap(md_table(pv) + "\n")
    ap("Promotion / markdown effect (units relative to the series' own non-promo baseline; series with baseline > 2 units):\n")
    ap(md_table(lift) + "\n")
    ap("Strongest holiday-week effects:\n")
    ap(md_table(hh) + "\n")
    ap(f"Business plan vs actual (observed rows): WAPE = {wape_plan:.1%}, bias (plan - actual)/actual = {bias_plan:+.1%}, correlation = {corr:.3f}. "
       "The plan uses planner-visible information only (seasonality, store profile, planned promos, 13-week-old trend) plus plan error; it never reads realised sales.\n")
    ap("## 9. Scenario coverage (measured from the generated data)\n")
    ap("These descriptive rules are **not** the final eligibility thresholds.\n")
    ap(md_table(pd.DataFrame(sc, columns=["Scenario", "Series", "Master styles", "Example series", "Note"])) + "\n")
    ap("## 10. Sample records\n")

    def show(title, sid, kind, note=""):
        ex = df[df.series_id == sid].iloc[0]
        ap(f"### {title}\n")
        ap(f"Series `{sid}` - {ex.master_style_name} @ {ex.store_name}; {int((df.series_id == sid).sum())} weekly records. {note}\n")
        ap(md_table(sample_rows(df, sid, kind)) + "\n")

    def first_series(style_no):
        return f"ST01_MS{style_no:03d}"

    show("Complete three-year series", first_series(1), "first_last", "First three and last two records.")
    show("Two-year series (established product launched 2022, data only for the last 104 weeks)", first_series(27), "first_last")
    show("Two-year series (new launch, 104 weeks)", first_series(18), "first_last")
    show("1.5-year series (established product launched 2023, last 78 weeks, with missing weeks)", first_series(39), "first_last")
    show("Two-month series (new launch, 9 weeks)", first_series(21), "first_last")
    ms_ex = m[(m.miss_n > 0) & (m.max_miss_run >= 3)].sort_values("max_miss_run", ascending=False).index[0]
    show("Series with missing sales observations", ms_ex, "missing", "Rows around the first missing week; inventory / stockout fields are NULL for missing weeks.")
    z = m[m.zero_rate >= .2].sort_values("zero_rate", ascending=False).index
    if len(z):
        show("Series with genuine zero-sales weeks", z[0], "zero")
    so_ex = m[m.so_rate >= .05].sort_values("so_rate", ascending=False).index
    if len(so_ex):
        show("Series with stockout weeks", so_ex[0], "stockout")
    ap("## 11. Notes\n")
    ap("* All missing sales weeks are unrecoverable by design (inventory, stockout and revenue fields are NULL); the earlier 'recoverable' variant has been removed.")
    ap("* `stockout_flag = 1` rows report the constrained sales actually observed; no demand correction is applied.")
    ap("* No lag, rolling or contribution features are present; these are for the feature-engineering step.")
    (out_dir / "data_validation_report.md").write_text("\n".join(L), encoding="utf-8")
    return tab, union, m


def write_dictionary(out_dir: Path):
    L = ["# Data Dictionary - `weekly_sales_forecasting.csv`\n",
         "Synthetic weekly retail sales for a forecasting proof of concept. **Grain: Week x Store x Master Style.** "
         "Each series holds only its assigned history: the most recent N consecutive Monday weeks ending on 2026-12-28 "
         "(33,650 rows = 39 styles x 5 stores x 156 weeks + 9 limited-history styles x 5 stores x 9-130 weeks). "
         "Null values are written as empty cells.\n",
         "> The data is entirely synthetic. Product names are illustrative; the hierarchy is not lululemon's internal classification.\n"]
    group = None
    for name, dtype, grp, desc, vals in COLUMNS:
        if grp != group:
            L += [f"\n## {grp}\n", "| Column | Type | Description | Possible values / notes |", "|---|---|---|---|"]
            group = grp
        L.append(f"| `{name}` | {dtype} | {desc} | {vals} |")
    L += ["\n## Row statuses (`data_status`)\n",
          "| Status | units_sold | missing_data_flag | inventory / stockout fields | Meaning |", "|---|---|---|---|---|",
          "| Observed | value (>= 0) | 0 | populated | Normal recorded week. 0 units with stockout_flag = 0 is a **genuine zero**. stockout_flag = 1 means recorded sales are inventory-constrained. |",
          "| Missing | NULL | 1 | all NULL | Sales observation unavailable and **unrecoverable** (revenue, opening / received / closing inventory, stockout flag / days and availability are NULL too). The week still has a row; calendar, hierarchy, store, price and plan fields stay populated. |",
          "| Not Eligible | NULL | 0 | NULL | Defined but not used in this version (series contain no rows outside their history). |",
          "| Store Not Open | NULL | 0 | NULL | Defined but not used in this version (all stores opened before the first week). |",
          "\n## Historical-duration design\n",
          "| Weeks per store | Master styles | Series | Rows | Start date | Notes |", "|---|---|---|---|---|---|"]
    for wks in sorted({*HIST_WEEKS.values(), N_WEEKS}, reverse=True):
        n_st = 39 if wks == N_WEEKS else sum(1 for v in HIST_WEEKS.values() if v == wks)
        L.append(f"| {wks} | {n_st} | {n_st * 5} | {n_st * 5 * wks:,} | {(END_DATE - pd.Timedelta(weeks=wks - 1)):%Y-%m-%d} | "
                 f"{'Established core, no missing sales' if wks == N_WEEKS else ''} |")
    L += ["\n## Generation parameters and assumptions\n",
          f"* **Seed**: {SEED} (numpy `SeedSequence`, six independent streams: structure, promotions, demand, plan, inventory, missing data). Re-running reproduces the file byte-for-byte.",
          f"* **Calendar**: every series ends on the common date **2026-12-28** (a Monday). A series with N weeks starts on `2026-12-28 - (N - 1) weeks`; the longest (156 weeks) starts on {START:%Y-%m-%d}. Holidays flag the Mon-Sun week containing the date (the final week contains New Year's Day 2027).",
          "* **Hierarchy**: 2 divisions > 4 departments > 8 classes > 16 subclasses > 48 master styles (3 per subclass); IDs, names and store IDs/names are unchanged from the previous version. Every subclass keeps at least two complete-history styles.",
          "* **Complete-history styles (39)**: established products launched before the history window, sold in all five stores for all 156 weeks, with **no missing sales** (195 series). They carry seasonality, trends, promotions, markdowns and 12 lean-inventory 'stockout-prone' series; genuine zeros occur only for a few low-volume seasonal styles.",
          "* **Limited-history styles (9)**: 130 weeks (styles 9, 30), 104 weeks (27 established since 2022; 18 new launch), 78 weeks (39 established since 2023), 52 weeks (45), 26 weeks (6), 13 weeks (42), 9 weeks (21). Established products (9, 30, 27, 39) have `launch_date` before their first record, so limited data does not imply a new product; new launches have `launch_date` = first record date.",
          "* **Eligibility**: `eligibility_start_date` = max(launch date, store opening) and is never later than the first record. `eligibility_end_date` is NULL for every series (no product is discontinued, since all series end on the common date).",
          "* **Stores**: New York Flagship, Los Angeles Westside, Chicago Downtown, Miami Beachside, Seattle Lakefront. All five opened before the history window, so Seattle's `store_open_date` is 2022-03-07 (changed from 2025-01-06 in the previous version) and the Seattle grand-opening event was removed.",
          "* **Demand model** (units per week, per series): `Poisson( base x store factor x store-by-subclass affinity x store-by-style affinity x seasonality x general annual index x holiday x lifecycle x trend x promo/markdown lift x event multiplier x noise )`. Noise is log-normal AR(1) (rho 0.35) with style-specific volatility; 'variable' styles also have occasional 1.8x spikes. The model runs on the full 156-week grid and rows outside a series' history window are simply not emitted.",
          "* **Seasonality**: summer, winter, gift/Q4 and flat profiles, damped/boosted by store climate; style phase and amplitude jittered. Some styles grow (+15% to +35%/yr) or decline (-25% to -35%/yr from a start date); new products ramp up after launch; some styles fade with age.",
          "* **Promotions**: generated per subclass-week (boosted around holiday weeks), 1-2 weeks long, ~92% store participation, price elasticity 1.25. ~8% of promotions are unknown to the plan.",
          "* **Markdowns**: seasonal clearance (15%-35%) and spot markdowns (frequent on slower-moving or declining styles, rare on others).",
          "* **Plan**: `planned_sales_*` uses planner-visible information only (style/store profile, seasonality, holidays, lifecycle, planned promotions/markdowns, 13-week-lagged trend) plus a persistent series bias (sd 10%) and weekly noise (sd 8%). It uses its own random stream and excludes events and realised noise.",
          "* **Inventory**: order-up-to replenishment from the plan with noisy order quantities (sd 15%), pack-size rounding, 4% delayed receipts and minimum presentation stock for slow sellers. Observed weeks satisfy closing = opening + received - units and opening = previous closing. 15 'stockout-prone' series (12 complete-history, 3 limited-history) run lean (1.1 weeks cover) with 1-2 supply disruptions of 3-6 weeks. Sales = min(demand, opening + received); stockout days = 7 - floor(7 x available / demand).",
          "* **Missing sales**: only styles 9, 39 (all stores) and 30 (New York, Los Angeles, Chicago) carry missing weeks: random single weeks plus consecutive gaps (9: one 3-6 week gap per store; 39: one 3-5 week gap per store; 30: random only). Every missing week is unrecoverable: units, revenue and all six inventory / stockout fields are NULL. Missing weeks are always given a positive, noisy receipt, so neither adjacent-week balances nor the inventory identity can recover the units. The latent true units are never written to the file.",
          "* **Removed column**: `core_product_flag` is not part of this version of the dataset (53 columns); product classification will be defined separately. The generator keeps an internal style-level parameter for demand modelling only; it is not exported.",
          "* **Not included on purpose**: lag features, rolling statistics, contribution percentages, demand correction, eligibility thresholds, imputation, and any model.\n"]
    (out_dir / "data_dictionary.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, truth = generate(args.seed, return_truth=True)
    repro = df.equals(generate(args.seed))
    sha = write_csv(df, out / CSV_NAME)
    write_dictionary(out)
    d = load_csv(out / CSV_NAME)
    tab, union, _ = build_report(d, sha, repro, out, truth)
    print(f"rows={len(d):,} cols={d.shape[1]} violations={int(union.sum())} reproducible={repro}")
    print(tab[tab["Violating rows"] > 0].to_string(index=False))


if __name__ == "__main__":
    main()
