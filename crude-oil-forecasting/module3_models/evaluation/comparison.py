"""Model comparison helpers for Module 3."""

from __future__ import annotations

import numpy as np
import pandas as pd

from module3_models.evaluation.metrics import compute_direction_metrics, compute_regression_metrics, compute_volatility_metrics, diebold_mariano_test


def build_model_comparison(predictions: pd.DataFrame) -> pd.DataFrame:
    """Create the aggregate model comparison table from concatenated test predictions."""
    rows: list[dict[str, float | str]] = []
    model_columns = {
        "XGBoost": "xgb_pred",
        "LSTM": "lstm_pred",
        "GARCH": "garch_mean",
        "Ensemble": "ensemble_pred",
    }
    for model_name, column in model_columns.items():
        metrics = compute_regression_metrics(predictions["actual_return"], predictions[column])
        metrics.update(compute_direction_metrics(predictions["actual_return"], predictions[column]))
        if model_name == "GARCH":
            metrics.update(compute_volatility_metrics(predictions["garch_vol"], predictions["actual_return"]))
        metrics["Model"] = model_name
        rows.append(metrics)
    return pd.DataFrame(rows).set_index("Model").sort_index()


def build_rolling_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute per-fold metrics for all supported models."""
    rows: list[dict[str, float | int | str]] = []
    for fold, fold_frame in predictions.groupby("fold"):
        row: dict[str, float | int | str] = {
            "fold": int(fold),
            "start_date": fold_frame["date"].min(),
            "end_date": fold_frame["date"].max(),
        }
        for label, column in {
            "xgb": "xgb_pred",
            "lstm": "lstm_pred",
            "garch": "garch_mean",
            "ensemble": "ensemble_pred",
        }.items():
            regression = compute_regression_metrics(fold_frame["actual_return"], fold_frame[column])
            direction = compute_direction_metrics(fold_frame["actual_return"], fold_frame[column])
            row[f"{label}_rmse"] = regression["RMSE"]
            row[f"{label}_mae"] = regression["MAE"]
            row[f"{label}_r2"] = regression["R2"]
            row[f"{label}_dir_acc"] = direction["Directional_Accuracy"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("fold").reset_index(drop=True)


def build_diebold_mariano_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Run the requested Diebold-Mariano forecast-comparison tests."""
    comparisons = [
        ("XGBoost", "GARCH", "xgb_pred", "garch_mean"),
        ("XGBoost", "LSTM", "xgb_pred", "lstm_pred"),
        ("Ensemble", "XGBoost", "ensemble_pred", "xgb_pred"),
        ("Ensemble", "GARCH", "ensemble_pred", "garch_mean"),
    ]
    rows = []
    actual = predictions["actual_return"].to_numpy(dtype="float64")
    for left_name, right_name, left_column, right_column in comparisons:
        left_errors = actual - predictions[left_column].to_numpy(dtype="float64")
        right_errors = actual - predictions[right_column].to_numpy(dtype="float64")
        dm_statistic, p_value = diebold_mariano_test(left_errors, right_errors)
        rows.append(
            {
                "left_model": left_name,
                "right_model": right_name,
                "dm_stat": dm_statistic,
                "p_value": p_value,
            }
        )
    return pd.DataFrame(rows)
