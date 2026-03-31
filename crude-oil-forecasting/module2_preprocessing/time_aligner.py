"""Align daily, weekly, and monthly raw tables onto a leakage-safe daily index."""

from __future__ import annotations

import pandas as pd

from module2_preprocessing.loader import RawDataBundle


DAILY_COLUMNS = ["wti_spot", "wti_futures_close", "ovx", "vix", "sp500_close", "usd_index"]
WEEKLY_COLUMNS = ["crude_stocks_total", "cushing_stocks", "refinery_utilization", "crude_production_weekly"]
MONTHLY_COLUMNS = ["crude_imports", "crude_exports", "cpi", "cpi_yoy"]
TREASURY_COLUMNS = ["dgs10"]


def _align_daily(source: pd.DataFrame, master_index: pd.DatetimeIndex, columns: list[str]) -> pd.DataFrame:
    aligned = source.reindex(master_index)[columns].shift(1)
    aligned.index = master_index
    return aligned


def _align_weekly(source: pd.DataFrame, master_index: pd.DatetimeIndex) -> pd.DataFrame:
    shifted = source.copy()
    shifted.index = shifted.index + pd.Timedelta(days=5)
    shifted = shifted.sort_index()
    aligned = shifted.reindex(master_index, method="ffill")
    return aligned[WEEKLY_COLUMNS]


def _align_monthly(source: pd.DataFrame, master_index: pd.DatetimeIndex) -> pd.DataFrame:
    shifted = source.copy()
    shifted["cpi_yoy"] = (shifted["cpi"] / shifted["cpi"].shift(12) - 1.0) * 100.0
    shifted.index = shifted.index + pd.DateOffset(months=2)
    shifted = shifted.sort_index()
    aligned = shifted.reindex(master_index, method="ffill")
    return aligned[MONTHLY_COLUMNS]


def align_to_daily(raw_data: RawDataBundle) -> pd.DataFrame:
    """Create one leakage-safe daily frame from the raw Module 1 tables."""
    master_index = raw_data.daily_prices["wti_spot"].dropna().index.copy()

    aligned_daily = _align_daily(raw_data.daily_prices, master_index, DAILY_COLUMNS)
    aligned_treasury = _align_daily(raw_data.treasury_yields, master_index, TREASURY_COLUMNS)
    aligned_weekly = _align_weekly(raw_data.weekly_petroleum, master_index)
    aligned_monthly = _align_monthly(raw_data.monthly_fundamentals, master_index)

    aligned = aligned_daily.join(aligned_treasury, how="left")
    aligned = aligned.join(aligned_weekly, how="left")
    aligned = aligned.join(aligned_monthly, how="left")
    aligned.index.name = "date"
    return aligned.sort_index()
