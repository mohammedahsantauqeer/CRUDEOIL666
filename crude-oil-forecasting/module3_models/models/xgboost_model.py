"""XGBoost forecasting model for Module 3."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor


DEFAULT_PARAMS = {
    "objective": "reg:squarederror",
    "n_estimators": 500,
    "max_depth": 4,
    "learning_rate": 0.005,
    "subsample": 0.7,
    "colsample_bytree": 0.6,
    "min_child_weight": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "verbosity": 0,
    "early_stopping_rounds": 30,
}


@dataclass
class XGBoostForecaster:
    """Train, predict, and explain an XGBoost return forecaster."""

    params: dict[str, object] | None = field(default_factory=lambda: DEFAULT_PARAMS.copy())
    model: XGBRegressor | None = None
    best_iteration: int | None = None
    feature_names: list[str] = field(default_factory=list)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> "XGBoostForecaster":
        """Fit the XGBoost model with early stopping on the validation set."""
        self.feature_names = X_train.columns.tolist()
        resolved_params = (self.params or DEFAULT_PARAMS).copy()
        self.model = XGBRegressor(**resolved_params)
        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        self.best_iteration = getattr(self.model, "best_iteration", None)
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """Return predicted next-day returns for the provided test set."""
        if self.model is None:
            raise ValueError("XGBoost model has not been fitted yet.")
        predictions = self.model.predict(X_test)
        return np.asarray(predictions, dtype="float64")

    def get_shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """Compute exact SHAP values for a batch of feature rows."""
        if self.model is None:
            raise ValueError("XGBoost model has not been fitted yet.")
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X)
        return np.asarray(shap_values, dtype="float64")

    def get_feature_importance(self) -> pd.Series:
        """Return feature importance values aligned to the training feature names."""
        if self.model is None:
            raise ValueError("XGBoost model has not been fitted yet.")
        importance = pd.Series(self.model.feature_importances_, index=self.feature_names, dtype="float64")
        return importance.reindex(self.feature_names).fillna(0.0)

    def save_model(self, output_path: str | Path) -> Path:
        """Persist the fitted XGBoost model to disk."""
        if self.model is None:
            raise ValueError("XGBoost model has not been fitted yet.")
        resolved_path = Path(output_path)
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(resolved_path)
        return resolved_path
