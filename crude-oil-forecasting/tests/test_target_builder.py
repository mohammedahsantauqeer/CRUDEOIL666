"""Tests for Module 2 target construction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from module2_preprocessing.target_builder import build_targets


def test_target_values_match_expected_log_returns() -> None:
    index = pd.bdate_range("2024-01-01", periods=5, name="date")
    raw_daily_prices = pd.DataFrame({"wti_spot": [100.0, 102.0, 101.0, 105.0, 103.0]}, index=index)

    targets = build_targets(raw_daily_prices, index)

    assert np.isclose(targets.iloc[0]["target_return_1d"], np.log(102.0 / 100.0))
    assert np.isclose(targets.iloc[3]["target_return_1d"], np.log(103.0 / 105.0))
    assert pd.isna(targets.iloc[-1]["target_return_1d"])
    assert targets.iloc[0]["target_direction_1d"] == 1
    assert targets.iloc[3]["target_direction_1d"] == 0
    assert pd.isna(targets.iloc[-1]["target_return_5d"])
    assert pd.isna(targets.iloc[-1]["target_direction_5d"])


def test_target_uses_raw_unshifted_prices_not_lagged_prices() -> None:
    index = pd.bdate_range("2024-01-01", periods=4, name="date")
    raw_daily_prices = pd.DataFrame({"wti_spot": [100.0, 150.0, 120.0, 90.0]}, index=index)
    shifted_prices = raw_daily_prices.shift(1)

    targets = build_targets(raw_daily_prices, index)
    wrong_target = np.log(shifted_prices["wti_spot"].shift(-1) / shifted_prices["wti_spot"])

    assert np.isclose(targets.iloc[0]["target_return_1d"], np.log(150.0 / 100.0))
    assert not np.isclose(targets.iloc[1]["target_return_1d"], wrong_target.iloc[1], equal_nan=True)
