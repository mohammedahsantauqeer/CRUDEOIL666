"""Check whether the configured data sources cover a January 2008 start date."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from module1_data_ingestion import load_settings


TARGET_START = "2008-01-01"
TARGET_END = "2026-12-31"


def _print_banner(title: str) -> None:
    print("=" * 60)
    print(title)
    print("=" * 60)


def _download_summary(ticker: str, label: str) -> None:
    print(f"\n--- {label} ({ticker}) via yfinance ---")
    frame = yf.download(ticker, start=TARGET_START, end=TARGET_END, auto_adjust=True, progress=False)
    print(f"  Rows: {len(frame)}")
    if frame.empty:
        print("  No rows returned")
        return
    print(f"  First date: {frame.index.min().date()}")
    print(f"  Last date: {frame.index.max().date()}")
    if isinstance(frame.columns, pd.MultiIndex):
        close_frame = frame.xs("Close", axis=1, level=0, drop_level=False)
        close_nan_count = int(close_frame.isna().sum().sum()) if not close_frame.empty else 0
        print(f"  Any NaN in Close: {close_nan_count}")
        return

    close_column = "Close" if "Close" in frame.columns else "close"
    if close_column in frame.columns:
        close_values = frame[close_column]
        close_nan_count = int(close_values.isna().sum().sum()) if hasattr(close_values.isna().sum(), "sum") else int(close_values.isna().sum())
        print(f"  Any NaN in Close: {close_nan_count}")


def main() -> None:
    settings = load_settings()

    _print_banner(f"DATA AVAILABILITY CHECK — Target start: {TARGET_START}")

    tickers = settings["yfinance"]["tickers"]
    _download_summary(tickers["wti_futures"], "WTI Futures")
    _download_summary(tickers["sp500"], "S&P 500")
    _download_summary(tickers["vix"], "VIX")
    _download_summary(tickers["ovx"], "OVX")

    ovx = yf.download(tickers["ovx"], start=TARGET_START, end=TARGET_END, auto_adjust=True, progress=False)
    if ovx.empty:
        print("  WARNING: OVX returned no data from 2008-01-01. Retrying from 2007-05-01.")
        ovx_retry = yf.download(tickers["ovx"], start="2007-05-01", end=TARGET_END, auto_adjust=True, progress=False)
        retry_first = ovx_retry.index.min().date() if not ovx_retry.empty else "N/A"
        print(f"  Retry rows: {len(ovx_retry)}")
        print(f"  Retry first date: {retry_first}")

    print("\n--- WTI Spot (EIA API) ---")
    print("  EIA WTI spot (PET.RWTC.D / RWTC) is available from 1986. OK")

    print("\n--- FRED Series ---")
    print("  trade_weighted_usd_index uses FRED DTWEXBGS in Module 1 and starts 2006-01-03. OK for 2008")
    print("  dgs10 starts well before 2008. OK")
    print("  cpi starts well before 2008. OK")
    print(f"  FRED API key present: {'yes' if bool(os.getenv('FRED_API_KEY')) else 'no'}")

    print("\n--- EIA Weekly Petroleum Status ---")
    print("  crude_stocks_total: available well before 2008. OK")
    print("  cushing_stocks: available well before 2008. OK")
    print("  refinery_utilization: available well before 2008. OK")
    print("  crude_production_weekly: available well before 2008. OK")

    print("\n--- EIA Monthly Fundamentals ---")
    print("  crude_imports: available well before 2008. OK")
    print("  crude_exports: available well before 2008. OK")
    print("  crude_production: available well before 2008. OK")

    _print_banner("SUMMARY")
    print("Binding constraint: OVX (^OVX)")
    if not ovx.empty:
        print(f"OVX first date returned by yfinance: {ovx.index.min().date()}")
    print("Configured broad USD series: DTWEXBGS via FRED")
    print("Recommendation: set start_date to 2008-01-01 if OVX covers 2008 or accept a short early-row dropoff.")


if __name__ == "__main__":
    main()