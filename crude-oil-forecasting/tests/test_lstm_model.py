"""Tests for the Module 3 LSTM forecaster."""

from __future__ import annotations

import numpy as np
import pytest

from module3_models.models.lstm_model import LSTMForecaster, tf


pytestmark = pytest.mark.skipif(tf is None, reason="TensorFlow is not installed")


def _synthetic_sequence_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(70, 5)).astype("float64")
    y_train = (0.3 * X_train[:, 0] - 0.1 * X_train[:, 1] + 0.05 * X_train[:, 2]).astype("float64")
    X_val = rng.normal(size=(20, 5)).astype("float64")
    y_val = (0.3 * X_val[:, 0] - 0.1 * X_val[:, 1] + 0.05 * X_val[:, 2]).astype("float64")
    X_test = rng.normal(size=(20, 5)).astype("float64")
    y_test = (0.3 * X_test[:, 0] - 0.1 * X_test[:, 1] + 0.05 * X_test[:, 2]).astype("float64")
    return X_train, y_train, X_val, y_val, X_test, y_test


def test_create_sequences_returns_expected_shapes() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 5)).astype("float64")
    y = rng.normal(size=100).astype("float64")
    forecaster = LSTMForecaster(sequence_length=10)

    X_seq, y_seq = forecaster.create_sequences(X, y)

    assert X_seq.shape == (90, 10, 5)
    assert y_seq.shape == (90,)


def test_build_model_uses_expected_input_shape() -> None:
    forecaster = LSTMForecaster(sequence_length=10)

    model = forecaster.build_model(n_features=5, sequence_length=10)

    assert model.input_shape == (None, 10, 5)
    assert model.output_shape == (None, 1)


def test_lstm_trains_and_predicts_finite_values() -> None:
    X_train, y_train, X_val, y_val, X_test, y_test = _synthetic_sequence_data()
    forecaster = LSTMForecaster(sequence_length=10, epochs=5, batch_size=8)

    X_train_seq, y_train_seq = forecaster.create_sequences(X_train, y_train)
    X_val_seq, y_val_seq = forecaster.create_sequences(X_val, y_val)
    context_X, context_y = forecaster.create_test_sequences_with_context(X_train, y_train, X_test, y_test)

    forecaster.fit(X_train_seq, y_train_seq, X_val_seq, y_val_seq)
    predictions = forecaster.predict(context_X)

    assert predictions.shape == (20,)
    assert np.isfinite(predictions).all()
    assert forecaster.last_validation_loss is not None


def test_test_set_context_prepend_preserves_prediction_count() -> None:
    X_train, y_train, _, _, X_test, y_test = _synthetic_sequence_data()
    forecaster = LSTMForecaster(sequence_length=10)

    X_test_seq, y_test_seq = forecaster.create_test_sequences_with_context(X_train, y_train, X_test, y_test)

    assert X_test_seq.shape == (20, 10, 5)
    assert y_test_seq.shape == (20,)
