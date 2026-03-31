"""Bounded rolling hyperparameter search for the Module 3 XGBoost model."""

from __future__ import annotations

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from module3_models.data_loader import load_feature_dataset
from module3_models.models.xgboost_model import XGBoostForecaster
from module3_models.rolling_window import generate_rolling_folds


BASE_PARAMS = {
    "objective": "reg:squarederror",
    "n_estimators": 500,
    "subsample": 0.7,
    "random_state": 42,
    "verbosity": 0,
    "early_stopping_rounds": 30,
}

GRID = {
    "max_depth": [2, 3, 4],
    "learning_rate": [0.005, 0.01, 0.02],
    "colsample_bytree": [0.5, 0.6, 0.8],
    "min_child_weight": [5, 10, 20],
}


def evaluate_params(params: dict[str, float], folds_to_use: int = 10) -> dict[str, float]:
    dataset = load_feature_dataset()
    folds = generate_rolling_folds(dataset.X, dataset.y)[:folds_to_use]
    rmses: list[float] = []

    for fold in folds:
        X_train = dataset.X.iloc[fold.train_start:fold.train_end]
        y_train = dataset.y.iloc[fold.train_start:fold.train_end]
        X_test = dataset.X.iloc[fold.test_start:fold.test_end]
        y_test = dataset.y.iloc[fold.test_start:fold.test_end]

        val_size = fold.validation_size
        X_train_fit = X_train.iloc[:-val_size]
        y_train_fit = y_train.iloc[:-val_size]
        X_val = X_train.iloc[-val_size:]
        y_val = y_train.iloc[-val_size:]

        model = XGBoostForecaster(params=params)
        model.fit(X_train_fit, y_train_fit, X_val, y_val)
        pred = model.predict(X_test)
        rmses.append(float(np.sqrt(np.mean((y_test.to_numpy(dtype="float64") - pred) ** 2))))

    return {
        **params,
        "avg_rmse": float(np.mean(rmses)),
        "std_rmse": float(np.std(rmses)),
    }


def main() -> None:
    rows: list[dict[str, float]] = []
    for values in product(*GRID.values()):
        candidate = BASE_PARAMS | dict(zip(GRID.keys(), values))
        result = evaluate_params(candidate)
        rows.append(result)
        print(result)

    results = pd.DataFrame(rows).sort_values(["avg_rmse", "std_rmse"]).reset_index(drop=True)
    print("\nTop 10 parameter sets:")
    print(results.head(10).to_string(index=False))


if __name__ == "__main__":
    main()