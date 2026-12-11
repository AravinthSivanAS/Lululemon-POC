"""
main.py - the official command line for the project.

    python main.py eligibility [--cutoff 2026-12-28] [--output-dir DIR]
    python main.py backtest --series-id ST01_MS001 [--skip-tests] [--output-dir DIR]
    python main.py backtest --style MS005 [--output-dir DIR]
    python main.py backtest --all-eligible [--only ID,ID,...] [--output-dir DIR]
    python main.py forecast --series-id ST01_MS001 [--output-dir DIR]
    python main.py forecast --all-eligible [--only ID,ID,...] [--output-dir DIR]
    python main.py hierarchy --level all|class|subclass|department|division [--only IDs] [--output-dir DIR]
    python main.py test

Modules: config.py (settings), eligibility.py (criteria), forecasting.py (features + LightGBM),
evaluation.py (back-test, metrics, tests). The heavy modules are imported only when a command needs them.

Backward compatibility: legacy scripts (forecast.py, forecast_2028.py, hierarchy_forecast.py,
backtest_single_series.py) still do `import main as elig`, so the names below are re-exported.
"""
import argparse
import sys

from config import CUTOFF_DATE, DATA_PATH, ELIGIBLE, NOT_ELIGIBLE, OUTPUT_DIR  # noqa: F401
from eligibility import compute_eligibility, load_data  # noqa: F401  (used by the legacy scripts)


def cmd_eligibility(args):
    from eligibility import print_summary, save_outputs
    df_all = load_data(args.data)
    series, products, df = compute_eligibility(df_all, args.cutoff)
    save_outputs(series, products, args.output_dir)
    print_summary(df, series, products, args.cutoff)


def cmd_backtest(args):
    import evaluation
    df = load_data(verbose=False)
    if args.all_eligible:
        return evaluation.run_batch_backtest(df, args.output_dir, _only(args.only))
    if args.only:
        raise SystemExit("--only can only be used together with --all-eligible")
    if args.style:
        return evaluation.style_mode(df, args.style.upper(), args.output_dir)
    if "_" not in args.series_id:               # a bare style ID (MS005) means "all stores of that style"
        return evaluation.style_mode(df, args.series_id.upper(), args.output_dir)
    evaluation.run_single_series(df, args.series_id.upper(), args.output_dir, args.skip_tests)


def cmd_forecast(args):
    import pandas as pd
    from config import FINAL_ORIGIN
    from evaluation import round_numeric
    from eligibility import eligibility_decision
    from forecasting import forecast_series
    df = load_data(verbose=False)
    if args.all_eligible:
        import evaluation
        return evaluation.run_batch_forecast(df, args.output_dir, _only(args.only))
    if args.only:
        raise SystemExit("--only can only be used together with --all-eligible")
    sid = args.series_id.upper()
    if not (df.series_id == sid).any():
        raise SystemExit(f"Unknown series '{sid}'. Use <store>_<style>, e.g. ST01_MS001.")
    status, _, _ = compute_eligibility(df, FINAL_ORIGIN, verbose=False)
    decision, reason = eligibility_decision(status, sid)
    print(f"{sid}: eligibility at {FINAL_ORIGIN:%Y-%m-%d}: {decision}")
    if decision != ELIGIBLE:
        raise SystemExit(f"Not forecast: {reason}")
    final, future = forecast_series(df, sid, status=status)
    feas = final["feas"]
    print(f"Final model: status {feas['status']} | {feas['distinct_training_targets']} distinct targets | "
          f"{feas['training_rows_expanded']} training rows")
    if future is None:
        raise SystemExit("Training blocked by the feasibility gate; no forecast produced.")
    pd.set_option("display.width", 250)
    print(round_numeric(future[["target_week", "horizon", "lightgbm", "baseline_seasonal_naive_104",
                                "baseline_mean_52"]], 1).to_string(index=False))
    print(f"season totals: LightGBM {future.lightgbm.sum():.0f} | seasonal-naive baseline "
          f"{future.baseline_seasonal_naive_104.sum():.0f}")
    out_dir = args.output_dir / f"forecast_{sid}"
    out_dir.mkdir(parents=True, exist_ok=True)
    round_numeric(future, 3).to_csv(out_dir / "final_forecast_2028Q1.csv", index=False)
    print(f"Saved in {out_dir}")


def cmd_hierarchy(args):
    import hierarchy
    df = load_data(verbose=False)
    levels = [l.strip() for l in args.level.split(",")]
    bad = [l for l in levels if l not in hierarchy.ALL_LEVELS + ["all"]]
    if bad:
        raise SystemExit(f"Unknown level {bad}. Use all, class, subclass, department or division.")
    return hierarchy.run_hierarchy(df, levels, args.output_dir, _only(args.only))


def cmd_test(args):
    import pandas as pd
    import evaluation
    from eligibility import run_boundary_tests

    print("1. ELIGIBILITY BOUNDARY TESTS")
    run_boundary_tests()                         # exits non-zero by itself if a test fails

    print("\n2. LEAKAGE AND CORRECTNESS TESTS (ST01_MS001)")
    df = load_data(verbose=False)
    sid = evaluation.REFERENCE_SERIES
    bt = evaluation.run_backtest(df, sid)
    final = evaluation.retrain_final(df, sid)
    future = evaluation.forecast_future(final, sid)
    tests = pd.concat([evaluation.run_leakage_tests(df, sid, bt), evaluation.run_final_tests(final, future)],
                      ignore_index=True)
    for r in tests.itertuples():
        print(f"  [{r.result}] {r.test}")
    n_fail = int((tests.result == "FAIL").sum())
    print(f"  {int((tests.result == 'PASS').sum())} passed, {n_fail} failed")

    print("\n3. ELIGIBILITY ENFORCEMENT AND BATCH TESTS")
    batch_tests = evaluation.run_batch_tests(df)
    for r in batch_tests.itertuples():
        print(f"  [{r.result}] {r.test}" + (f"  ({r.detail})" if r.detail else ""))
    n_bfail = int((batch_tests.result == "FAIL").sum())
    print(f"  {int((batch_tests.result == 'PASS').sum())} passed, {n_bfail} failed")
    n_fail += n_bfail

    print("\n4. REGRESSION CHECK against regression_reference/ (byte-for-byte)")
    results = evaluation.check_regression(df)
    for name, ok in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    n_diff = sum(not ok for _, ok in results)
    print(f"  {len(results) - n_diff} identical, {n_diff} different")

    print("\n5. HIERARCHY TESTS (aggregation, completeness, leakage, enforcement, roll-ups)")
    import hierarchy
    htests = hierarchy.run_hierarchy_tests(df)
    for r in htests.itertuples():
        print(f"  [{r.result}] {r.test}" + (f"  ({r.detail})" if r.detail else ""))
    n_hfail = int((htests.result == "FAIL").sum())
    print(f"  {int((htests.result == 'PASS').sum())} passed, {n_hfail} failed")
    n_fail += n_hfail

    if n_fail or n_diff:
        raise SystemExit("TESTS FAILED")
    print("\nAll tests passed.")


def build_parser():
    ap = argparse.ArgumentParser(prog="main.py", description="Lululemon pre-season demand forecasting POC (synthetic data)")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("eligibility", help="apply the five eligibility criteria to all 240 series")
    p.add_argument("--cutoff", default=CUTOFF_DATE, help="analysis cutoff date (YYYY-MM-DD)")
    p.add_argument("--data", default=str(DATA_PATH), help="path to the weekly sales CSV")
    p.add_argument("--output-dir", type=_path, default=OUTPUT_DIR, help="where to write the result CSVs")
    p.set_defaults(func=cmd_eligibility)

    p = sub.add_parser("backtest", help="single-origin back-test of one series (or every store of one style)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--series-id", help="Store_Style, e.g. ST01_MS001")
    g.add_argument("--style", help="master style ID, e.g. MS005: every store of that style")
    g.add_argument("--all-eligible", action="store_true",
                   help="back-test every series that is Eligible at the back-test origin (consolidated files in <output-dir>/batch)")
    p.add_argument("--only", help="with --all-eligible: comma-separated series IDs to process (pilot runs)")
    p.add_argument("--skip-tests", action="store_true", help="skip the leakage tests (single series only)")
    p.add_argument("--output-dir", type=_path, default=OUTPUT_DIR, help="where to write the results")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("forecast", help="final model + 13-week forecast for ONE series (Jan-Mar 2028)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--series-id", help="Store_Style, e.g. ST01_MS001")
    g.add_argument("--all-eligible", action="store_true",
                   help="forecast every series that is Eligible at the final origin (consolidated files in <output-dir>/batch)")
    p.add_argument("--only", help="with --all-eligible: comma-separated series IDs to process (pilot runs)")
    p.add_argument("--output-dir", type=_path, default=OUTPUT_DIR, help="where to write the forecast")
    p.set_defaults(func=cmd_forecast)

    p = sub.add_parser("hierarchy", help="class/subclass LightGBM models + department/division roll-ups (outputs/hierarchy/)")
    p.add_argument("--level", default="all", help="all | class | subclass | department | division (comma-separated allowed)")
    p.add_argument("--only", help="comma-separated series IDs to model (pilot runs), e.g. ST01_CL01,ST01_SC01")
    p.add_argument("--output-dir", type=_path, default=OUTPUT_DIR, help="results go to <output-dir>/hierarchy/")
    p.set_defaults(func=cmd_hierarchy)

    p = sub.add_parser("test", help="eligibility tests + leakage tests + regression check against regression_reference/")
    p.set_defaults(func=cmd_test)
    return ap


def _only(text):
    return [s for s in text.split(",")] if text else None


def _path(text):
    from pathlib import Path
    return Path(text)


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
