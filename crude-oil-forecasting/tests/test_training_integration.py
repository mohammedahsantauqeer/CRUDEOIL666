"""End-to-end integration test for the Module 3 training pipeline."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from module3_models.config import DIRECTION_COLUMN, FEATURE_COLUMNS, TARGET_COLUMN
from module3_models.data_loader import load_feature_dataset
from module3_models.rolling_window import run_rolling_training


def _write_synthetic_features_csv(tmp_path, rows: int = 250):
    index = pd.bdate_range("2021-01-01", periods=rows, name="date")
    positions = np.arange(rows, dtype="float64")
    frame = pd.DataFrame(index=index)
    for feature_number, column in enumerate(FEATURE_COLUMNS):
        frame[column] = np.sin(positions / (feature_number + 3.0)) + feature_number * 0.01 + positions * 0.0005
    target = 0.05 * frame["log_return_1d"] + 0.03 * frame["sp500_return_20d"] - 0.02 * frame["vix"] / 100.0
    frame[TARGET_COLUMN] = target.astype("float64")
    frame[DIRECTION_COLUMN] = (frame[TARGET_COLUMN] > 0.0).astype(int)
    frame["target_return_5d"] = (frame[TARGET_COLUMN] * 1.8).astype("float64")
    frame.loc[frame.index[-4:], "target_return_5d"] = np.nan
    frame["target_direction_5d"] = (frame["target_return_5d"] > 0.0).astype("Int64")
    frame.loc[frame["target_return_5d"].isna(), "target_direction_5d"] = pd.NA
    csv_path = tmp_path / "features.csv"
    frame.reset_index().to_csv(csv_path, index=False)
    return csv_path


def test_full_training_pipeline_runs_end_to_end(tmp_path) -> None:
    csv_path = _write_synthetic_features_csv(tmp_path)
    prediction_dir = tmp_path / "predictions"
    model_dir = tmp_path / "models"
    dataset = load_feature_dataset(csv_path=csv_path, expected_row_range=None)

    start = time.time()
    result = run_rolling_training(
        feature_dataset=dataset,
        train_window=100,
        test_window=25,
        step_size=25,
        validation_fraction=0.1,
        sequence_length=10,
        prediction_dir=prediction_dir,
        model_dir=model_dir,
        xgb_params={
            "objective": "reg:squarederror",
            "n_estimators": 20,
            "max_depth": 3,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 1,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "random_state": 42,
            "verbosity": 0,
            "early_stopping_rounds": 5,
        },
        lstm_epochs=3,
        lstm_batch_size=8,
        save_outputs=True,
    )
    runtime_seconds = time.time() - start

    assert runtime_seconds < 60.0
    assert not result.predictions.isna().any().any()
    assert set(result.model_comparison.index) == {"Ensemble", "GARCH", "LSTM", "XGBoost"}
    assert len(result.rolling_metrics) == len(result.folds)
    assert (prediction_dir / "xgboost_predictions.csv").exists()
    assert (prediction_dir / "lstm_predictions.csv").exists()
    assert (prediction_dir / "garch_predictions.csv").exists()
    assert (prediction_dir / "ensemble_predictions.csv").exists()
    assert (prediction_dir / "model_comparison.csv").exists()
    assert (prediction_dir / "rolling_metrics.csv").exists()
    assert (prediction_dir / "shap_values.csv").exists()
    assert (prediction_dir / "shap_importance.csv").exists()
    assert (model_dir / "xgboost_latest.json").exists()
    assert (model_dir / "lstm_latest.keras").exists()
    assert (model_dir / "garch_latest.pkl").exists()
    assert (model_dir / "scaler_latest.pkl").exists()
    assert (model_dir / "ensemble_weights.json").exists()

    xgb_dates = pd.read_csv(prediction_dir / "xgboost_predictions.csv")["date"]
    lstm_dates = pd.read_csv(prediction_dir / "lstm_predictions.csv")["date"]
    garch_dates = pd.read_csv(prediction_dir / "garch_predictions.csv")["date"]
    ensemble_dates = pd.read_csv(prediction_dir / "ensemble_predictions.csv")["date"]
    assert xgb_dates.tolist() == lstm_dates.tolist() == garch_dates.tolist() == ensemble_dates.tolist()


def test_full_training_pipeline_runs_for_5d_horizon(tmp_path) -> None:
    csv_path = _write_synthetic_features_csv(tmp_path)
    prediction_dir = tmp_path / "predictions_5d"
    model_dir = tmp_path / "models_5d"
    dataset = load_feature_dataset(
        csv_path=csv_path,
        expected_row_range=None,
        target_column="target_return_5d",
        direction_column="target_direction_5d",
    )

    result = run_rolling_training(
        feature_dataset=dataset,
        train_window=100,
        test_window=25,
        step_size=25,
        validation_fraction=0.1,
        sequence_length=10,
        prediction_dir=prediction_dir,
        model_dir=model_dir,
        xgb_params={
            "objective": "reg:squarederror",
            "n_estimators": 20,
            "max_depth": 3,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 1,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "random_state": 42,
            "verbosity": 0,
            "early_stopping_rounds": 5,
        },
        lstm_epochs=3,
        lstm_batch_size=8,
        save_outputs=True,
        horizon="5d",
    )

    assert not result.predictions.isna().any().any()
    assert result.prediction_dir == prediction_dir
    assert result.model_dir == model_dir
    assert (prediction_dir / "model_comparison.csv").exists()
    assert (model_dir / "ensemble_weights.json").exists()