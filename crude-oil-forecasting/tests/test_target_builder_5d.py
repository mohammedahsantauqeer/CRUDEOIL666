"""Additional tests for 5-day target construction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from module2_preprocessing.target_builder import build_targets


def test_5d_target_values() -> None:
    """Verify 5-day return is computed correctly."""
    index = pd.bdate_range("2024-01-01", periods=10, name="date")
    raw_daily_prices = pd.DataFrame(
        {"wti_spot": [100.0, 102.0, 101.0, 105.0, 103.0, 108.0, 104.0, 110.0, 107.0, 112.0]},
        index=index,
    )

    targets = build_targets(raw_daily_prices, index)

    assert abs(targets.iloc[0]["target_return_5d"] - np.log(108.0 / 100.0)) < 1e-10
    assert abs(targets.iloc[1]["target_return_5d"] - np.log(104.0 / 102.0)) < 1e-10
    assert abs(targets.iloc[4]["target_return_5d"] - np.log(112.0 / 103.0)) < 1e-10
    assert pd.isna(targets.iloc[5]["target_return_5d"])
    assert pd.isna(targets.iloc[9]["target_return_5d"])


def test_5d_target_direction() -> None:
    """Verify direction matches sign of 5-day return."""
    index = pd.bdate_range("2024-01-01", periods=10, name="date")
    raw_daily_prices = pd.DataFrame(
        {"wti_spot": [100.0, 102.0, 101.0, 105.0, 103.0, 108.0, 104.0, 110.0, 107.0, 112.0]},
        index=index,
    )

    targets = build_targets(raw_daily_prices, index)

    assert targets.iloc[0]["target_direction_5d"] == 1


def test_1d_targets_unchanged() -> None:
    """Verify adding 5-day targets did not change 1-day targets."""
    index = pd.bdate_range("2024-01-01", periods=10, name="date")
    raw_daily_prices = pd.DataFrame(
        {"wti_spot": [100.0, 102.0, 101.0, 105.0, 103.0, 108.0, 104.0, 110.0, 107.0, 112.0]},
        index=index,
    )

    targets = build_targets(raw_daily_prices, index)

    assert abs(targets.iloc[0]["target_return_1d"] - np.log(102.0 / 100.0)) < 1e-10
