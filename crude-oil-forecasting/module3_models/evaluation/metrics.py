"""Metric functions for Module 3 model evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score


def compute_regression_metrics(actual: np.ndarray | pd.Series, predicted: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute the core regression metrics for a return forecast."""
    actual_array = np.asarray(actual, dtype="float64")
    predicted_array = np.asarray(predicted, dtype="float64")
    return {
        "RMSE": float(np.sqrt(mean_squared_error(actual_array, predicted_array))),
        "MAE": float(mean_absolute_error(actual_array, predicted_array)),
        "R2": float(r2_score(actual_array, predicted_array)),
        "Mean_Error": float(np.mean(predicted_array - actual_array)),
    }


def compute_direction_metrics(actual_returns: np.ndarray | pd.Series, predicted_returns: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute directional classification-style metrics from regression outputs."""
    actual_array = np.asarray(actual_returns, dtype="float64")
    predicted_array = np.asarray(predicted_returns, dtype="float64")
    actual_dir = (actual_array > 0.0).astype(int)
    predicted_dir = (predicted_array > 0.0).astype(int)
    return {
        "Directional_Accuracy": float(accuracy_score(actual_dir, predicted_dir)),
        "Precision_Up": float(precision_score(actual_dir, predicted_dir, pos_label=1, zero_division=0)),
        "Recall_Up": float(recall_score(actual_dir, predicted_dir, pos_label=1, zero_division=0)),
        "Precision_Down": float(precision_score(actual_dir, predicted_dir, pos_label=0, zero_division=0)),
        "Recall_Down": float(recall_score(actual_dir, predicted_dir, pos_label=0, zero_division=0)),
    }


def compute_all_metrics(
    actual: np.ndarray | pd.Series,
    predicted: np.ndarray | pd.Series,
    horizon_label: str = "1d",
) -> dict[str, float | str]:
    """Compute regression and direction metrics together with a horizon label."""
    metrics = compute_regression_metrics(actual, predicted)
    metrics.update(compute_direction_metrics(actual, predicted))
    metrics["horizon"] = horizon_label
    return metrics


def compute_volatility_metrics(predicted_vol: np.ndarray | pd.Series, actual_returns: np.ndarray | pd.Series) -> dict[str, float]:
    """Compare predicted volatility with trailing realized volatility."""
    predicted_series = pd.Series(np.asarray(predicted_vol, dtype="float64"))
    actual_series = pd.Series(np.asarray(actual_returns, dtype="float64"))
    realized_vol = actual_series.rolling(21).std() * np.sqrt(252.0)
    mask = realized_vol.notna() & predicted_series.notna()
    if not mask.any():
        return {"Vol_RMSE": float("nan"), "Vol_Correlation": float("nan"), "Vol_Mean_Bias": float("nan")}
    realized = realized_vol.loc[mask]
    predicted = predicted_series.loc[mask]
    return {
        "Vol_RMSE": float(np.sqrt(mean_squared_error(realized, predicted))),
        "Vol_Correlation": float(np.corrcoef(realized, predicted)[0, 1]),
        "Vol_Mean_Bias": float(np.mean(predicted - realized)),
    }


def diebold_mariano_test(errors_1: np.ndarray | pd.Series, errors_2: np.ndarray | pd.Series, horizon: int = 1) -> tuple[float, float]:
    """Test whether two forecast error series have significantly different accuracy."""
    first = np.asarray(errors_1, dtype="float64")
    second = np.asarray(errors_2, dtype="float64")
    differential = first**2 - second**2
    mean_differential = float(np.mean(differential))
    variance = float(np.var(differential, ddof=1)) / len(differential)
    if horizon > 1:
        variance *= horizon
    if variance <= 0.0:
        if np.isclose(mean_differential, 0.0):
            return 0.0, 1.0
        return float(np.sign(mean_differential) * np.inf), 0.0
    dm_statistic = mean_differential / np.sqrt(variance)
    p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(dm_statistic))))
    return float(dm_statistic), p_value
