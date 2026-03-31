"""Tests for the Module 3 XGBoost forecaster."""

from __future__ import annotations

import numpy as np
import pandas as pd

from module3_models.models.xgboost_model import XGBoostForecaster


def _synthetic_regression_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame]:
    rng = np.random.default_rng(42)
    X_train = pd.DataFrame(rng.normal(size=(100, 5)), columns=[f"feature_{i}" for i in range(5)])
    coefficients = np.array([0.5, -0.2, 0.1, 0.3, -0.4])
    y_train = pd.Series(X_train.to_numpy() @ coefficients + rng.normal(scale=0.05, size=100), name="target")
    X_val = pd.DataFrame(rng.normal(size=(25, 5)), columns=X_train.columns)
    y_val = pd.Series(X_val.to_numpy() @ coefficients + rng.normal(scale=0.05, size=25), name="target")
    X_test = pd.DataFrame(rng.normal(size=(20, 5)), columns=X_train.columns)
    return X_train, y_train, X_val, y_val, X_test


def test_xgboost_model_fits_and_predicts() -> None:
    X_train, y_train, X_val, y_val, X_test = _synthetic_regression_data()
    forecaster = XGBoostForecaster(params={**XGBoostForecaster().params, "n_estimators": 50, "max_depth": 3})

    forecaster.fit(X_train, y_train, X_val, y_val)
    predictions = forecaster.predict(X_test)

    assert predictions.shape == (20,)
    assert np.isfinite(predictions).all()


def test_xgboost_feature_importance_returns_all_features() -> None:
    X_train, y_train, X_val, y_val, _ = _synthetic_regression_data()
    forecaster = XGBoostForecaster(params={**XGBoostForecaster().params, "n_estimators": 30, "max_depth": 3})

    forecaster.fit(X_train, y_train, X_val, y_val)
    importance = forecaster.get_feature_importance()

    assert importance.index.tolist() == X_train.columns.tolist()
    assert len(importance) == X_train.shape[1]
    assert np.isfinite(importance.to_numpy()).all()


def test_xgboost_shap_values_match_test_shape() -> None:
    X_train, y_train, X_val, y_val, X_test = _synthetic_regression_data()
    forecaster = XGBoostForecaster(params={**XGBoostForecaster().params, "n_estimators": 40, "max_depth": 3})

    forecaster.fit(X_train, y_train, X_val, y_val)
    shap_values = forecaster.get_shap_values(X_test)

    assert shap_values.shape == (len(X_test), X_test.shape[1])
    assert np.isfinite(shap_values).all()