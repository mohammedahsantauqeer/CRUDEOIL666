"""Tests for Module 3 evaluation metrics."""

from __future__ import annotations

import numpy as np

from module3_models.evaluation.metrics import compute_direction_metrics, compute_regression_metrics, diebold_mariano_test


def test_rmse_and_mae_match_hand_calculation() -> None:
    actual = np.array([1.0, 2.0, 3.0], dtype="float64")
    predicted = np.array([1.0, 1.0, 5.0], dtype="float64")

    metrics = compute_regression_metrics(actual, predicted)

    assert np.isclose(metrics["RMSE"], np.sqrt(5.0 / 3.0))
    assert np.isclose(metrics["MAE"], 1.0)


def test_r2_is_one_for_perfect_predictions() -> None:
    actual = np.array([0.1, 0.2, 0.3], dtype="float64")
    metrics = compute_regression_metrics(actual, actual)

    assert np.isclose(metrics["R2"], 1.0)


def test_r2_is_zero_for_mean_prediction() -> None:
    actual = np.array([1.0, 2.0, 3.0, 4.0], dtype="float64")
    predicted = np.full_like(actual, actual.mean())
    metrics = compute_regression_metrics(actual, predicted)

    assert np.isclose(metrics["R2"], 0.0)


def test_directional_accuracy_is_one_when_signs_match() -> None:
    actual = np.array([0.1, -0.2, 0.3, -0.4], dtype="float64")
    predicted = np.array([0.5, -0.1, 0.1, -0.2], dtype="float64")
    metrics = compute_direction_metrics(actual, predicted)

    assert np.isclose(metrics["Directional_Accuracy"], 1.0)


def test_directional_accuracy_is_zero_when_signs_oppose() -> None:
    actual = np.array([0.1, -0.2, 0.3, -0.4], dtype="float64")
    predicted = -actual
    metrics = compute_direction_metrics(actual, predicted)

    assert np.isclose(metrics["Directional_Accuracy"], 0.0)


def test_diebold_mariano_detects_large_error_difference() -> None:
    errors_1 = np.array([0.1, 0.1, 0.1, 0.1, 0.1], dtype="float64")
    errors_2 = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype="float64")
    _, p_value = diebold_mariano_test(errors_1, errors_2)

    assert p_value < 0.05


def test_diebold_mariano_returns_non_significant_for_similar_errors() -> None:
    errors_1 = np.array([0.10, 0.11, 0.10, 0.12, 0.09, 0.11], dtype="float64")
    errors_2 = np.array([0.10, 0.10, 0.11, 0.11, 0.09, 0.10], dtype="float64")
    _, p_value = diebold_mariano_test(errors_1, errors_2)

    assert p_value > 0.05