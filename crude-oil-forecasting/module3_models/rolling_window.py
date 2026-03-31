"""Rolling-window orchestration for Module 3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from module1_data_ingestion import PROJECT_ROOT
from module1_data_ingestion.utils.logger import get_logger
from module3_models.config import DEFAULT_HORIZON, HORIZONS, LSTM_SEQUENCE_LENGTH, STEP_SIZE, TEST_WINDOW, TRAIN_WINDOW, VALIDATION_FRACTION
from module3_models.data_loader import FeatureDataset, load_feature_dataset
from module3_models.evaluation.comparison import build_diebold_mariano_table, build_model_comparison, build_rolling_metrics
from module3_models.evaluation.shap_analysis import compute_shap_importance, flatten_shap_values
from module3_models.models.ensemble import EnsembleForecaster
from module3_models.models.garch_model import GARCHForecaster
from module3_models.models.lstm_model import LSTMForecaster
from module3_models.models.xgboost_model import XGBoostForecaster


@dataclass(frozen=True)
class RollingFold:
    """One chronological rolling-window split."""

    fold: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    validation_size: int
    train_index: pd.DatetimeIndex
    test_index: pd.DatetimeIndex


@dataclass(frozen=True)
class RollingWindowResult:
    """Outputs of the Module 3 rolling-window training pipeline."""

    predictions: pd.DataFrame
    model_comparison: pd.DataFrame
    rolling_metrics: pd.DataFrame
    diebold_mariano: pd.DataFrame
    shap_values: pd.DataFrame
    shap_importance: pd.DataFrame
    prediction_dir: Path
    model_dir: Path
    folds: list[RollingFold]


def generate_rolling_folds(
    X: pd.DataFrame,
    y: pd.Series,
    train_window: int = TRAIN_WINDOW,
    test_window: int = TEST_WINDOW,
    step_size: int = STEP_SIZE,
    validation_fraction: float = VALIDATION_FRACTION,
) -> list[RollingFold]:
    """Create chronological rolling-window folds without leakage."""
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows.")
    if not isinstance(X.index, pd.DatetimeIndex) or not isinstance(y.index, pd.DatetimeIndex):
        raise ValueError("X and y must both use DatetimeIndex.")
    if not X.index.equals(y.index):
        raise ValueError("X and y must share the same index.")
    if train_window <= 0 or test_window <= 0 or step_size <= 0:
        raise ValueError("train_window, test_window, and step_size must be positive.")

    folds: list[RollingFold] = []
    fold_number = 0
    train_start = 0
    while True:
        train_end = train_start + train_window
        test_start = train_end
        test_end = test_start + test_window
        if test_end > len(X):
            break

        validation_size = max(1, int(train_window * validation_fraction))
        folds.append(
            RollingFold(
                fold=fold_number,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                validation_size=validation_size,
                train_index=X.index[train_start:train_end],
                test_index=X.index[test_start:test_end],
            )
        )
        fold_number += 1
        train_start += step_size

    return folds


def _prediction_views(predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "xgboost_predictions.csv": predictions[["date", "actual_return", "actual_direction", "xgb_pred", "fold"]].rename(columns={"xgb_pred": "predicted_return"}),
        "lstm_predictions.csv": predictions[["date", "actual_return", "actual_direction", "lstm_pred", "fold"]].rename(columns={"lstm_pred": "predicted_return"}),
        "garch_predictions.csv": predictions[["date", "actual_return", "actual_direction", "garch_mean", "garch_vol", "fold"]].rename(columns={"garch_mean": "predicted_mean"}),
        "ensemble_predictions.csv": predictions[["date", "actual_return", "actual_direction", "ensemble_pred", "xgb_weight", "lstm_weight", "fold"]].rename(columns={"ensemble_pred": "predicted_return"}),
    }


def _save_prediction_outputs(result: RollingWindowResult) -> None:
    result.prediction_dir.mkdir(parents=True, exist_ok=True)
    for file_name, frame in _prediction_views(result.predictions).items():
        frame.to_csv(result.prediction_dir / file_name, index=False)
    result.model_comparison.reset_index().to_csv(result.prediction_dir / "model_comparison.csv", index=False)
    result.rolling_metrics.to_csv(result.prediction_dir / "rolling_metrics.csv", index=False)
    result.shap_values.to_csv(result.prediction_dir / "shap_values.csv", index=False)
    result.shap_importance.to_csv(result.prediction_dir / "shap_importance.csv", index=False)
    result.diebold_mariano.to_csv(result.prediction_dir / "diebold_mariano.csv", index=False)


def _save_model_artifacts(
    xgb_model: XGBoostForecaster,
    lstm_model: LSTMForecaster,
    garch_model: GARCHForecaster,
    scaler: StandardScaler,
    ensemble: EnsembleForecaster,
    model_dir: Path,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    xgb_model.save_model(model_dir / "xgboost_latest.json")
    if lstm_model.model is not None:
        lstm_model.model.save(model_dir / "lstm_latest.keras")
    with (model_dir / "garch_latest.pkl").open("wb") as handle:
        pickle.dump(garch_model, handle)
    with (model_dir / "scaler_latest.pkl").open("wb") as handle:
        pickle.dump(scaler, handle)
    with (model_dir / "ensemble_weights.json").open("w", encoding="utf-8") as handle:
        json.dump({"xgb_weight": ensemble.xgb_weight, "lstm_weight": ensemble.lstm_weight}, handle, indent=2)


def run_rolling_training(
    feature_dataset: FeatureDataset | None = None,
    train_window: int = TRAIN_WINDOW,
    test_window: int = TEST_WINDOW,
    step_size: int = STEP_SIZE,
    validation_fraction: float = VALIDATION_FRACTION,
    sequence_length: int = LSTM_SEQUENCE_LENGTH,
    prediction_dir: Path | None = None,
    model_dir: Path | None = None,
    xgb_params: dict[str, object] | None = None,
    lstm_epochs: int = 100,
    lstm_batch_size: int = 32,
    save_outputs: bool = True,
    horizon: str = DEFAULT_HORIZON,
) -> RollingWindowResult:
    """Run the full rolling-window training, prediction, evaluation, and saving pipeline."""
    if horizon not in HORIZONS:
        raise ValueError(f"Unsupported horizon '{horizon}'. Expected one of {sorted(HORIZONS)}.")

    horizon_config = HORIZONS[horizon]
    dataset = feature_dataset or load_feature_dataset(
        target_column=horizon_config["target_column"],
        direction_column=horizon_config["direction_column"],
    )
    logger = get_logger("module3.rolling_window")
    valid_mask = dataset.y.notna()
    dataset = FeatureDataset(
        frame=dataset.frame.loc[valid_mask].copy(),
        X=dataset.X.loc[valid_mask].copy(),
        y=dataset.y.loc[valid_mask].copy(),
        direction=dataset.direction.loc[valid_mask].copy(),
        csv_path=dataset.csv_path,
    )
    resolved_prediction_dir = prediction_dir or (PROJECT_ROOT / Path(horizon_config["output_dir"]))
    resolved_model_dir = model_dir or (PROJECT_ROOT / Path(horizon_config["model_dir"]))

    folds = generate_rolling_folds(
        dataset.X,
        dataset.y,
        train_window=train_window,
        test_window=test_window,
        step_size=step_size,
        validation_fraction=validation_fraction,
    )
    if not folds:
        raise ValueError("No rolling-window folds could be generated for the provided dataset.")

    prediction_rows: list[pd.DataFrame] = []
    shap_rows: list[pd.DataFrame] = []
    final_xgb: XGBoostForecaster | None = None
    final_lstm: LSTMForecaster | None = None
    final_garch: GARCHForecaster | None = None
    final_scaler: StandardScaler | None = None
    final_ensemble: EnsembleForecaster | None = None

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

        scaler = StandardScaler()
        scaler.fit(X_train_fit)
        X_train_scaled = scaler.transform(X_train_fit)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
        target_scaler = StandardScaler()
        y_train_scaled = target_scaler.fit_transform(y_train_fit.to_numpy(dtype="float64").reshape(-1, 1)).reshape(-1)
        y_val_scaled = target_scaler.transform(y_val.to_numpy(dtype="float64").reshape(-1, 1)).reshape(-1)
        y_test_scaled = target_scaler.transform(y_test.to_numpy(dtype="float64").reshape(-1, 1)).reshape(-1)

        xgb_model = XGBoostForecaster(params=xgb_params.copy() if xgb_params is not None else None)
        xgb_model.fit(X_train_fit, y_train_fit, X_val, y_val)
        xgb_test_pred = xgb_model.predict(X_test)
        xgb_val_pred = xgb_model.predict(X_val)

        lstm_model = LSTMForecaster(sequence_length=sequence_length, epochs=lstm_epochs, batch_size=lstm_batch_size)
        X_train_seq, y_train_seq = lstm_model.create_sequences(X_train_scaled, y_train_scaled)
        X_val_seq, y_val_seq = lstm_model.create_test_sequences_with_context(
            X_train_scaled,
            y_train_scaled,
            X_val_scaled,
            y_val_scaled,
        )
        lstm_model.fit(X_train_seq, y_train_seq, X_val_seq, y_val_seq)
        X_test_seq, _ = lstm_model.create_test_sequences_with_context(
            X_train_scaled,
            y_train_scaled,
            X_test_scaled,
            y_test_scaled,
        )
        lstm_test_pred = target_scaler.inverse_transform(lstm_model.predict(X_test_seq).reshape(-1, 1)).reshape(-1)
        lstm_val_pred = target_scaler.inverse_transform(lstm_model.predict(X_val_seq).reshape(-1, 1)).reshape(-1)

        garch_model = GARCHForecaster().fit(y_train)
        garch_horizon = 1 if horizon == "1d" else 5
        garch_mean, garch_vol = garch_model.forecast(garch_horizon)
        if len(garch_mean) != test_window:
            garch_mean = np.full(test_window, garch_mean[-1], dtype="float64")
            garch_vol = np.full(test_window, garch_vol[-1], dtype="float64")

        ensemble = EnsembleForecaster()
        ensemble.optimize_weights(xgb_val_pred, lstm_val_pred, y_val.to_numpy(dtype="float64"))
        ensemble_pred = ensemble.predict(xgb_test_pred, lstm_test_pred)

        fold_frame = pd.DataFrame(
            {
                "date": X_test.index,
                "actual_return": y_test.to_numpy(dtype="float64"),
                "actual_direction": (y_test.to_numpy(dtype="float64") > 0.0).astype(int),
                "xgb_pred": xgb_test_pred,
                "lstm_pred": lstm_test_pred,
                "garch_mean": garch_mean,
                "garch_vol": garch_vol,
                "ensemble_pred": ensemble_pred,
                "xgb_weight": ensemble.xgb_weight,
                "lstm_weight": ensemble.lstm_weight,
                "fold": fold.fold,
            }
        )
        prediction_rows.append(fold_frame)
        shap_rows.append(flatten_shap_values(X_test.index, X_test, xgb_model.get_shap_values(X_test)))

        final_xgb = xgb_model
        final_lstm = lstm_model
        final_garch = garch_model
        final_scaler = scaler
        final_ensemble = ensemble
        logger.info(
            "Completed %s fold %s/%s: test_dates=%s to %s",
            horizon,
            fold.fold + 1,
            len(folds),
            X_test.index.min(),
            X_test.index.max(),
        )

    predictions = pd.concat(prediction_rows, ignore_index=True)
    shap_values = pd.concat(shap_rows, ignore_index=True)
    shap_importance = compute_shap_importance(shap_values)
    model_comparison = build_model_comparison(predictions)
    rolling_metrics = build_rolling_metrics(predictions)
    diebold_mariano = build_diebold_mariano_table(predictions)

    result = RollingWindowResult(
        predictions=predictions,
        model_comparison=model_comparison,
        rolling_metrics=rolling_metrics,
        diebold_mariano=diebold_mariano,
        shap_values=shap_values,
        shap_importance=shap_importance,
        prediction_dir=resolved_prediction_dir,
        model_dir=resolved_model_dir,
        folds=folds,
    )
    if save_outputs:
        _save_prediction_outputs(result)
        _save_model_artifacts(final_xgb, final_lstm, final_garch, final_scaler, final_ensemble, resolved_model_dir)
    return result
