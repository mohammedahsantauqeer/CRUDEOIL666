"""Tests for the leakage-safe time alignment rules."""

from __future__ import annotations

import numpy as np
import pandas as pd

from module2_preprocessing.loader import RawDataBundle
from module2_preprocessing.time_aligner import align_to_daily


def _small_raw_bundle() -> RawDataBundle:
    daily_index = pd.bdate_range("2024-01-01", "2024-03-29", name="date")
    daily_positions = np.arange(len(daily_index), dtype=float)
    daily_prices = pd.DataFrame(
        {
            "wti_spot": 70.0 + daily_positions,
            "wti_futures_close": 69.5 + daily_positions,
            "ovx": 30.0 + daily_positions * 0.1,
            "vix": 18.0 + daily_positions * 0.05,
            "sp500_close": 4800.0 + daily_positions * 2.0,
            "usd_index": 101.0 + daily_positions * 0.02,
        },
        index=daily_index,
    )

    weekly_index = pd.DatetimeIndex(["2024-02-23", "2024-03-01", "2024-03-08", "2024-03-15"], name="week_ending")
    weekly_petroleum = pd.DataFrame(
        {
            "crude_stocks_total": [400000.0, 410000.0, 420000.0, 430000.0],
            "cushing_stocks": [30000.0, 30100.0, 30200.0, 30300.0],
            "refinery_utilization": [88.0, 89.0, 90.0, 91.0],
            "crude_production_weekly": [13000.0, 13100.0, 13200.0, 13300.0],
        },
        index=weekly_index,
    )

    monthly_index = pd.DatetimeIndex(pd.date_range("2023-01-01", "2024-03-01", freq="MS"), name="month")
    monthly_positions = np.arange(len(monthly_index), dtype=float)
    monthly_fundamentals = pd.DataFrame(
        {
            "crude_imports": 200000.0 + monthly_positions * 1000.0,
            "crude_exports": 150000.0 + monthly_positions * 800.0,
            "cpi": [100.0 + index for index in monthly_positions],
        },
        index=monthly_index,
    )
    monthly_fundamentals.loc[pd.Timestamp("2024-01-01"), "cpi"] = 112.0
    monthly_fundamentals.loc[pd.Timestamp("2023-01-01"), "cpi"] = 100.0

    treasury_yields = pd.DataFrame({"dgs10": 4.0 + daily_positions * 0.01}, index=daily_index)
    return RawDataBundle(daily_prices, weekly_petroleum, monthly_fundamentals, treasury_yields)


def test_daily_data_is_shifted_by_one_trading_day() -> None:
    aligned = align_to_daily(_small_raw_bundle())

    assert np.isclose(aligned.loc[pd.Timestamp("2024-03-11"), "wti_spot"], 119.0)


def test_weekly_data_only_appears_on_or_after_wednesday_release() -> None:
    aligned = align_to_daily(_small_raw_bundle())

    assert np.isclose(aligned.loc[pd.Timestamp("2024-03-11"), "crude_stocks_total"], 410000.0)
    assert np.isclose(aligned.loc[pd.Timestamp("2024-03-12"), "crude_stocks_total"], 410000.0)
    assert np.isclose(aligned.loc[pd.Timestamp("2024-03-13"), "crude_stocks_total"], 420000.0)


def test_monthly_data_is_lagged_by_two_months() -> None:
    aligned = align_to_daily(_small_raw_bundle())

    assert np.isclose(aligned.loc[pd.Timestamp("2024-02-29"), "crude_imports"], 211000.0)
    assert np.isclose(aligned.loc[pd.Timestamp("2024-03-01"), "crude_imports"], 212000.0)


def test_cpi_yoy_is_computed_before_forward_fill() -> None:
    aligned = align_to_daily(_small_raw_bundle())

    assert np.isclose(aligned.loc[pd.Timestamp("2024-03-01"), "cpi_yoy"], 12.0)
