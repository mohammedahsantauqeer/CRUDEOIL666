"""Weighted ensemble forecaster for Module 3."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar


@dataclass
class EnsembleForecaster:
    """Blend XGBoost and LSTM predictions using validation-optimized weights."""

    xgb_weight: float = 0.5
    lstm_weight: float = 0.5

    def optimize_weights(
        self,
        xgb_val_preds: np.ndarray,
        lstm_val_preds: np.ndarray,
        y_val: np.ndarray,
    ) -> tuple[float, float]:
        """Optimize the ensemble weight on the validation predictions only."""
        xgb_val = np.asarray(xgb_val_preds, dtype="float64")
        lstm_val = np.asarray(lstm_val_preds, dtype="float64")
        actual = np.asarray(y_val, dtype="float64")

        def loss(weight: float) -> float:
            blended = weight * xgb_val + (1.0 - weight) * lstm_val
            return float(np.mean((blended - actual) ** 2))

        xgb_only_loss = float(np.mean((xgb_val - actual) ** 2))
        result = minimize_scalar(loss, bounds=(0.5, 1.0), method="bounded")
        blended_loss = loss(float(result.x))

        if blended_loss >= xgb_only_loss:
            self.xgb_weight = 1.0
            self.lstm_weight = 0.0
            return self.xgb_weight, self.lstm_weight

        self.xgb_weight = float(result.x)
        self.lstm_weight = float(1.0 - result.x)
        return self.xgb_weight, self.lstm_weight

    def predict(self, xgb_preds: np.ndarray, lstm_preds: np.ndarray) -> np.ndarray:
        """Apply the learned blend weights to produce ensemble predictions."""
        xgb_array = np.asarray(xgb_preds, dtype="float64")
        lstm_array = np.asarray(lstm_preds, dtype="float64")
        return self.xgb_weight * xgb_array + self.lstm_weight * lstm_array
