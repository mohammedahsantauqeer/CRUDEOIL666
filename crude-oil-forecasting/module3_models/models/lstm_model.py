"""LSTM forecasting model for Module 3."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:
    import tensorflow as tf
except ImportError:  # pragma: no cover - exercised only when TensorFlow is absent
    tf = None


@dataclass
class LSTMForecaster:
    """Train and use an LSTM return forecaster on scaled feature sequences."""

    sequence_length: int = 30
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.001
    random_seed: int = 42
    model: object | None = None
    history: object | None = None
    last_validation_loss: float | None = None
    callbacks: list[object] = field(default_factory=list)

    def build_model(self, n_features: int, sequence_length: int | None = None) -> object:
        """Build the configured Keras LSTM model."""
        if tf is None:
            raise ImportError("TensorFlow is required to build the LSTM model.")

        effective_sequence_length = sequence_length or self.sequence_length
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.random_seed)
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(effective_sequence_length, n_features)),
                tf.keras.layers.LSTM(32, return_sequences=True, dropout=0.1),
                tf.keras.layers.LSTM(16, return_sequences=False, dropout=0.1),
                tf.keras.layers.Dense(8, activation="relu"),
                tf.keras.layers.Dense(1, activation="linear"),
            ]
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate, clipnorm=1.0),
            loss=tf.keras.losses.Huber(),
        )
        self.model = model
        return model

    def create_sequences(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sequence_length: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transform 2D arrays into rolling LSTM sequences."""
        effective_sequence_length = sequence_length or self.sequence_length
        X_seq: list[np.ndarray] = []
        y_seq: list[float] = []
        for index in range(effective_sequence_length, len(X)):
            X_seq.append(X[index - effective_sequence_length:index])
            y_seq.append(y[index])
        return np.asarray(X_seq, dtype="float64"), np.asarray(y_seq, dtype="float64")

    def create_test_sequences_with_context(
        self,
        X_train_scaled: np.ndarray,
        y_train: np.ndarray,
        X_test_scaled: np.ndarray,
        y_test: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Create test sequences using the tail of the training data as context."""
        context_length = self.sequence_length
        combined_X = np.concatenate([X_train_scaled[-context_length:], X_test_scaled], axis=0)
        combined_y = np.concatenate([y_train[-context_length:], y_test], axis=0)
        return self.create_sequences(combined_X, combined_y, self.sequence_length)

    def fit(
        self,
        X_train_seq: np.ndarray,
        y_train_seq: np.ndarray,
        X_val_seq: np.ndarray,
        y_val_seq: np.ndarray,
    ) -> "LSTMForecaster":
        """Fit the LSTM model with early stopping and learning-rate reduction."""
        if tf is None:
            raise ImportError("TensorFlow is required to train the LSTM model.")
        if self.model is None:
            self.build_model(n_features=X_train_seq.shape[-1], sequence_length=X_train_seq.shape[1])

        self.callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=15,
                restore_best_weights=True,
                min_delta=1e-6,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=5,
                min_lr=1e-6,
            ),
        ]
        self.history = self.model.fit(
            X_train_seq,
            y_train_seq,
            validation_data=(X_val_seq, y_val_seq),
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=0,
            shuffle=False,
            callbacks=self.callbacks,
        )
        validation_losses = self.history.history.get("val_loss", [])
        self.last_validation_loss = float(min(validation_losses)) if validation_losses else None
        return self

    def predict(self, X_test_seq: np.ndarray) -> np.ndarray:
        """Return flattened predictions for test sequences."""
        if self.model is None:
            raise ValueError("LSTM model has not been fitted yet.")
        predictions = self.model.predict(X_test_seq, verbose=0)
        return np.asarray(predictions, dtype="float64").reshape(-1)
