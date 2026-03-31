"""Confidence-scoring and filtering analysis for Module 4."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from module4_risk.config import CONFIDENCE_QUINTILES, MIN_VOLATILITY, VOL_ANNUALIZATION_THRESHOLD, TRADING_DAYS_PER_YEAR


def _daily_vol_from_garch(garch_vol: pd.Series) -> pd.Series:
    median_scale = float(garch_vol.abs().median()) if not garch_vol.empty else 0.0
    if median_scale > VOL_ANNUALIZATION_THRESHOLD:
        return garch_vol / np.sqrt(TRADING_DAYS_PER_YEAR)
    return garch_vol


def compute_confidence_scores(predictions_df: pd.DataFrame, garch_df: pd.DataFrame) -> pd.DataFrame:
    """Merge predictions with GARCH volatility and compute confidence quintiles."""
    predictions = predictions_df.copy()
    garch = garch_df.copy()
    predictions["date"] = pd.to_datetime(predictions["date"])
    garch["date"] = pd.to_datetime(garch["date"])

    merged = predictions.merge(garch[["date", "garch_vol"]], on="date", how="inner")
    if merged.empty:
        raise ValueError("No overlapping rows between predictions and GARCH forecasts.")

    merged = merged.sort_values("date").reset_index(drop=True)
    merged["daily_vol"] = _daily_vol_from_garch(merged["garch_vol"].astype("float64")).clip(lower=MIN_VOLATILITY)
    merged["confidence_score"] = merged["predicted_return"].abs() / merged["daily_vol"]
    merged["prediction_correct"] = np.sign(merged["predicted_return"]).eq(np.sign(merged["actual_return"]))
    merged["squared_error"] = (merged["predicted_return"] - merged["actual_return"]) ** 2
    merged["strategy_log_return"] = np.sign(merged["predicted_return"]).replace(0.0, 0.0) * merged["actual_return"]
    merged["confidence_quintile"] = (
        pd.qcut(
            merged["confidence_score"].rank(method="first"),
            CONFIDENCE_QUINTILES,
            labels=list(range(1, CONFIDENCE_QUINTILES + 1)),
        )
        .astype("int64")
    )
    return merged


def analyze_quintiles(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize forecast quality by confidence quintile."""
    rows: list[dict[str, Any]] = []
    for quintile, group in scored_df.groupby("confidence_quintile", sort=True):
        rows.append(
            {
                "quintile": int(quintile),
                "n_predictions": int(len(group)),
                "mean_confidence": float(group["confidence_score"].mean()),
                "directional_accuracy": float(group["prediction_correct"].mean()),
                "mean_rmse": float(np.sqrt(group["squared_error"].mean())),
                "mean_actual_return": float(group["actual_return"].mean()),
                "mean_abs_predicted": float(group["predicted_return"].abs().mean()),
                "profit_if_traded": float(np.exp(group["strategy_log_return"].sum()) - 1.0),
            }
        )
    return pd.DataFrame(rows).sort_values("quintile").reset_index(drop=True)


def analyze_by_regime(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Optionally summarize confidence quintiles within low, medium, and high volatility regimes."""
    low_cut, high_cut = scored_df["daily_vol"].quantile([0.25, 0.75]).tolist()
    regime_labels = np.where(
        scored_df["daily_vol"] < low_cut,
        "low_vol",
        np.where(scored_df["daily_vol"] > high_cut, "high_vol", "medium_vol"),
    )
    enriched = scored_df.copy()
    enriched["vol_regime_bucket"] = regime_labels
    frames: list[pd.DataFrame] = []
    for regime, group in enriched.groupby("vol_regime_bucket"):
        summary = analyze_quintiles(group)
        summary.insert(0, "vol_regime", regime)
        frames.append(summary)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
