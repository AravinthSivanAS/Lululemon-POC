"""Convert weekly_sales_forecasting.csv to an Excel workbook (same data, typed columns).

Run:  python csv_to_excel.py     (importing this file does NOT write anything)
"""
from pathlib import Path

import pandas as pd

from generate_synthetic_data import CSV_NAME, load_csv


def main():
    here = Path(__file__).resolve().parent
    out = here / CSV_NAME.replace(".csv", ".xlsx")
    df = load_csv(here / CSV_NAME)

    with pd.ExcelWriter(out, engine="xlsxwriter", datetime_format="yyyy-mm-dd") as xw:
        df.to_excel(xw, sheet_name="weekly_sales", index=False, na_rep="")
        ws, wb = xw.sheets["weekly_sales"], xw.book
        ws.freeze_panes(1, 0)
        ws.autofilter(0, 0, len(df), len(df.columns) - 1)
        ws.set_row(0, None, wb.add_format({"bold": True, "bg_color": "#D9E1F2", "border": 1}))
        for i, c in enumerate(df.columns):
            width = min(max(len(c), int(df[c].astype(str).str.len().fillna(0).quantile(0.95))) + 2, 32)
            ws.set_column(i, i, width)
    print(out, len(df), df.shape[1])


if __name__ == "__main__":
    main()
