"""Tests for the 20 engineered features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from module2_preprocessing.feature_engineer import FEATURE_COLUMNS, engineer_features


def _aligned_fixture() -> pd.DataFrame:
    index = pd.bdate_range("2024-01-01", periods=120, name="date")
    positions = np.arange(len(index), dtype=float)
    return pd.DataFrame(
        {
            "wti_spot": 70.0 + positions * 0.2,
            "wti_futures_close": 69.5 + positions * 0.19,
            "ovx": 30.0 + np.sin(positions / 8.0),
            "vix": 18.0 + np.cos(positions / 9.0),
            "sp500_close": 4800.0 + positions * 3.0,
            "usd_index": 101.0 + np.cos(positions / 11.0),
            "dgs10": 4.0 + np.sin(positions / 20.0) * 0.2,
            "crude_stocks_total": 430000.0 + np.repeat(np.arange(24) * 1000.0, 5)[: len(index)],
            "cushing_stocks": 30000.0 + np.repeat(np.arange(24) * 100.0, 5)[: len(index)],
            "refinery_utilization": 88.0 + np.repeat(np.arange(24) * 0.1, 5)[: len(index)],
            "crude_production_weekly": 13000.0 + np.repeat(np.arange(24) * 10.0, 5)[: len(index)],
            "crude_imports": 200000.0 + np.repeat(np.arange(6) * 2000.0, 20)[: len(index)],
            "crude_exports": 150000.0 + np.repeat(np.arange(6) * 1500.0, 20)[: len(index)],
            "cpi": 300.0 + np.repeat(np.arange(6) * 1.0, 20)[: len(index)],
            "cpi_yoy": 3.0 + np.repeat(np.arange(6) * 0.1, 20)[: len(index)],
        },
        index=index,
    )


def test_feature_formulas_match_expected_values() -> None:
    aligned = _aligned_fixture()
    features = engineer_features(aligned, refinery_capacity_kbpd=18400)
    row = pd.Timestamp("2024-03-25")

    expected_inventory_change = aligned.loc[row, "crude_stocks_total"] - aligned.shift(1).loc[row, "crude_stocks_total"]
    expected_days_of_supply = aligned.loc[row, "crude_stocks_total"] / ((aligned.loc[row, "refinery_utilization"] / 100.0) * 18400)
    expected_return_1d = np.log(aligned.loc[row, "wti_spot"] / aligned.shift(1).loc[row, "wti_spot"])
    sma50 = aligned.loc[:row, "wti_spot"].tail(50).mean()
    expected_price_vs_sma50 = aligned.loc[row, "wti_spot"] / sma50 - 1.0
    log_returns = np.log(aligned["wti_spot"] / aligned["wti_spot"].shift(1))
    expected_realized_vol = log_returns.loc[:row].tail(20).std() * np.sqrt(252.0)
    expected_real_rate = aligned.loc[row, "dgs10"] - aligned.loc[row, "cpi_yoy"]

    assert np.isclose(features.loc[row, "inventory_change_wow"], expected_inventory_change)
    assert np.isclose(features.loc[row, "days_of_supply"], expected_days_of_supply)
    assert np.isclose(features.loc[row, "log_return_1d"], expected_return_1d)
    assert np.isclose(features.loc[row, "price_vs_sma50"], expected_price_vs_sma50)
    assert np.isclose(features.loc[row, "realized_vol_20d"], expected_realized_vol)
    assert np.isclose(features.loc[row, "real_rate"], expected_real_rate)
    assert np.isclose(features.loc[pd.Timestamp("2024-01-01"), "month_sin"], 0.5)
    assert features.loc[pd.Timestamp("2024-01-01"), "day_of_week"] == 0


def test_feature_output_has_exact_columns_and_expected_nan_warmup() -> None:
    features = engineer_features(_aligned_fixture(), refinery_capacity_kbpd=18400)

    assert list(features.columns) == FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == 20
    assert features.iloc[60:].isna().sum().sum() == 0
