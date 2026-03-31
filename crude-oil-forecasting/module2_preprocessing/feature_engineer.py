"""Compute the exact 20 engineered features for Module 2."""

from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "inventory_change_wow",
    "cushing_change_wow",
    "days_of_supply",
    "refinery_utilization",
    "production_change_wow",
    "net_imports_change_mom",
    "log_return_1d",
    "log_return_5d",
    "price_vs_sma50",
    "realized_vol_20d",
    "vol_regime",
    "basis",
    "ovx",
    "usd_change_20d",
    "real_rate",
    "vix",
    "sp500_return_20d",
    "month_sin",
    "month_cos",
    "day_of_week",
]


def _safe_log_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    valid = numerator.gt(0.0) & denominator.gt(0.0)
    result = pd.Series(np.nan, index=numerator.index, dtype="float64")
    result.loc[valid] = np.log(numerator.loc[valid] / denominator.loc[valid])
    return result


def _latest_change_signal(series: pd.Series) -> pd.Series:
    """Carry forward the latest observed change so sparse macro updates stay informative daily."""
    change = series.diff(1)
    is_update = series.ne(series.shift(1))
    return change.where(is_update).ffill()


def engineer_features(aligned_data: pd.DataFrame, refinery_capacity_kbpd: float) -> pd.DataFrame:
    """Compute the 20 specified features from the aligned raw inputs."""
    features = pd.DataFrame(index=aligned_data.index)
    log_returns = _safe_log_ratio(aligned_data["wti_spot"], aligned_data["wti_spot"].shift(1))
    sma50 = aligned_data["wti_spot"].rolling(window=50).mean()
    vol_5d = log_returns.rolling(window=5).std()
    vol_20d = log_returns.rolling(window=20).std()
    net_imports = aligned_data["crude_imports"] - aligned_data["crude_exports"]

    features["inventory_change_wow"] = _latest_change_signal(aligned_data["crude_stocks_total"])
    features["cushing_change_wow"] = _latest_change_signal(aligned_data["cushing_stocks"])
    denominator = (aligned_data["refinery_utilization"] / 100.0) * refinery_capacity_kbpd
    features["days_of_supply"] = aligned_data["crude_stocks_total"] / denominator
    features["refinery_utilization"] = aligned_data["refinery_utilization"]
    features["production_change_wow"] = _latest_change_signal(aligned_data["crude_production_weekly"])
    features["net_imports_change_mom"] = _latest_change_signal(net_imports)
    features["log_return_1d"] = log_returns
    features["log_return_5d"] = _safe_log_ratio(aligned_data["wti_spot"], aligned_data["wti_spot"].shift(5))
    features["price_vs_sma50"] = aligned_data["wti_spot"] / sma50 - 1.0
    features["realized_vol_20d"] = vol_20d * np.sqrt(252.0)
    features["vol_regime"] = vol_5d / vol_20d
    features["basis"] = aligned_data["wti_spot"] - aligned_data["wti_futures_close"]
    features["ovx"] = aligned_data["ovx"]
    features["usd_change_20d"] = _safe_log_ratio(aligned_data["usd_index"], aligned_data["usd_index"].shift(20))
    features["real_rate"] = aligned_data["dgs10"] - aligned_data["cpi_yoy"]
    features["vix"] = aligned_data["vix"]
    features["sp500_return_20d"] = _safe_log_ratio(aligned_data["sp500_close"], aligned_data["sp500_close"].shift(20))
    features["month_sin"] = np.sin(2.0 * np.pi * features.index.month / 12.0)
    features["month_cos"] = np.cos(2.0 * np.pi * features.index.month / 12.0)
    features["day_of_week"] = features.index.dayofweek.astype("int64")
    return features[FEATURE_COLUMNS]
