"""SHAP aggregation helpers for Module 3."""

from __future__ import annotations

import pandas as pd


def flatten_shap_values(date_index: pd.Index, X_test: pd.DataFrame, shap_values: pd.DataFrame | list | tuple) -> pd.DataFrame:
    """Convert fold-level SHAP values into the long-form storage format."""
    shap_frame = pd.DataFrame(shap_values, index=date_index, columns=X_test.columns)
    value_frame = X_test.copy()
    shap_long = shap_frame.stack().rename("shap_value").reset_index()
    value_long = value_frame.stack().rename("feature_value").reset_index()
    merged = shap_long.merge(value_long, on=["date", "level_1"], how="inner")
    merged = merged.rename(columns={"level_1": "feature_name"})
    return merged[["date", "feature_name", "shap_value", "feature_value"]]


def compute_shap_importance(shap_values_long: pd.DataFrame) -> pd.DataFrame:
    """Compute global SHAP importance rankings from long-form SHAP values."""
    importance = (
        shap_values_long.assign(abs_shap=shap_values_long["shap_value"].abs())
        .groupby("feature_name", as_index=False)["abs_shap"]
        .mean()
        .rename(columns={"abs_shap": "mean_abs_shap"})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance["rank"] = range(1, len(importance) + 1)
    return importance
