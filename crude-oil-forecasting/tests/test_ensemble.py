"""Tests for the Module 3 ensemble forecaster."""

from __future__ import annotations

import numpy as np

from module3_models.models.ensemble import EnsembleForecaster


def test_ensemble_weights_sum_to_one_and_stay_in_bounds() -> None:
    actual = np.array([0.1, -0.1, 0.2, -0.2], dtype="float64")
    xgb_preds = np.array([0.1, -0.1, 0.18, -0.18], dtype="float64")
    lstm_preds = np.array([0.02, -0.03, 0.01, 0.0], dtype="float64")
    forecaster = EnsembleForecaster()

    xgb_weight, lstm_weight = forecaster.optimize_weights(xgb_preds, lstm_preds, actual)

    assert np.isclose(xgb_weight + lstm_weight, 1.0)
    assert 0.0 <= xgb_weight <= 1.0
    assert 0.0 <= lstm_weight <= 1.0


def test_ensemble_favors_perfect_model() -> None:
    actual = np.array([0.1, -0.2, 0.05, 0.3], dtype="float64")
    xgb_preds = actual.copy()
    lstm_preds = np.array([0.0, 0.0, 0.0, 0.0], dtype="float64")
    forecaster = EnsembleForecaster()

    xgb_weight, lstm_weight = forecaster.optimize_weights(xgb_preds, lstm_preds, actual)

    assert xgb_weight > 0.95
    assert lstm_weight < 0.05


def test_ensemble_prediction_is_weighted_average() -> None:
    xgb_preds = np.array([0.2, 0.1, -0.1], dtype="float64")
    lstm_preds = np.array([0.0, -0.1, 0.2], dtype="float64")
    forecaster = EnsembleForecaster(xgb_weight=0.75, lstm_weight=0.25)

    prediction = forecaster.predict(xgb_preds, lstm_preds)

    expected = 0.75 * xgb_preds + 0.25 * lstm_preds
    assert np.allclose(prediction, expected)