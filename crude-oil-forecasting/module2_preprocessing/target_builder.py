"""Build the exact target variables for Module 2."""

from __future__ import annotations

import numpy as np
import pandas as pd


TARGET_COLUMNS = [
    "target_return_1d",
    "target_direction_1d",
    "target_return_5d",
    "target_direction_5d",
]


def _safe_log_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    valid = numerator.gt(0.0) & denominator.gt(0.0)
    result = pd.Series(np.nan, index=numerator.index, dtype="float64")
    result.loc[valid] = np.log(numerator.loc[valid] / denominator.loc[valid])
    return result


def build_targets(raw_daily_prices: pd.DataFrame, feature_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Build 1-day and 5-day return and direction targets from the unshifted raw WTI series."""
    raw_wti_spot = raw_daily_prices["wti_spot"].astype("float64")
    trading_wti_spot = raw_wti_spot.dropna()
    target_return_1d = _safe_log_ratio(raw_wti_spot.shift(-1), raw_wti_spot).rename("target_return_1d")
    target_return_5d = _safe_log_ratio(trading_wti_spot.shift(-5), trading_wti_spot).rename("target_return_5d")
    targets = pd.DataFrame(index=feature_index).join(pd.concat([target_return_1d, target_return_5d], axis=1), how="left")
    targets["target_direction_1d"] = pd.Series(
        np.where(targets["target_return_1d"].isna(), pd.NA, (targets["target_return_1d"] > 0).astype(int)),
        index=targets.index,
        dtype="Int64",
    )
    targets["target_direction_5d"] = pd.Series(
        np.where(targets["target_return_5d"].isna(), pd.NA, (targets["target_return_5d"] > 0).astype(int)),
        index=targets.index,
        dtype="Int64",
    )
    return targets[TARGET_COLUMNS]
