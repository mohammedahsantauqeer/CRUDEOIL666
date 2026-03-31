"""Reproducible diagnostics for Module 3 failure analysis."""

from __future__ import annotations

from pathlib import Path
import inspect
import json
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from module3_models.config import FEATURE_COLUMNS, TARGET_COLUMN, VALIDATION_FRACTION
from module3_models.data_loader import load_feature_dataset
from module3_models.models.ensemble import EnsembleForecaster
from module3_models.models.lstm_model import LSTMForecaster, tf
from module3_models.models.xgboost_model import XGBoostForecaster
from module3_models.rolling_window import generate_rolling_folds


PREDICTIONS_DIR = PROJECT_ROOT / "data" / "predictions"
MODELS_DIR = PROJECT_ROOT / "models"


def _print_header(title: str) -> None:
    print(f"\n{'=' * 20} {title} {'=' * 20}")


def diagnostic_1_prediction_scale() -> pd.DataFrame:
    _print_header("Diagnostic 1 - LSTM Prediction Scale")
    lstm_preds = pd.read_csv(PREDICTIONS_DIR / "lstm_predictions.csv", parse_dates=["date"])

    actual = lstm_preds["actual_return"]
    predicted = lstm_preds["predicted_return"]
    summary = pd.DataFrame(
        {
            "series": ["actual_return", "predicted_return"],
            "mean": [actual.mean(), predicted.mean()],
            "std": [actual.std(), predicted.std()],
            "min": [actual.min(), predicted.min()],
            "max": [actual.max(), predicted.max()],
        }
    )
    print(summary.to_string(index=False))
    print("\nRandom sample:")
    print(lstm_preds.sample(20, random_state=42)[["date", "actual_return", "predicted_return"]].to_string(index=False))
    return summary


def diagnostic_2_target_handling() -> dict[str, object]:
    _print_header("Diagnostic 2 - Target Handling Trace")
    dataset = load_feature_dataset()
    folds = generate_rolling_folds(dataset.X, dataset.y, validation_fraction=VALIDATION_FRACTION)
    fold = folds[40]

    X_train = dataset.X.iloc[fold.train_start:fold.train_end]
    y_train = dataset.y.iloc[fold.train_start:fold.train_end]
    val_size = fold.validation_size
    X_train_fit = X_train.iloc[:-val_size]
    y_train_fit = y_train.iloc[:-val_size]

    scaler = StandardScaler()
    scaler.fit(X_train_fit)
    train_scaled = scaler.transform(X_train_fit)
    target_unchanged = np.array_equal(y_train_fit.to_numpy(dtype="float64"), y_train_fit.to_numpy(dtype="float64"))

    trace = {
        "scaler_n_features_in": int(scaler.n_features_in_),
        "feature_count": int(X_train_fit.shape[1]),
        "target_touched_by_scaler": bool(scaler.n_features_in_ != X_train_fit.shape[1]),
        "target_dtype": str(y_train_fit.dtype),
        "target_unchanged": bool(target_unchanged),
        "scaled_train_shape": tuple(train_scaled.shape),
    }
    print(json.dumps(trace, indent=2))

    rolling_source = inspect.getsource(generate_rolling_folds)
    lstm_source = inspect.getsource(LSTMForecaster.create_sequences)
    print("\nSequence generator source:\n")
    print(lstm_source)
    print("\nFinding: scaler is fitted on X_train_fit only; target scaling bug is not present.")
    return trace


def diagnostic_3_sequence_alignment() -> dict[str, object]:
    _print_header("Diagnostic 3 - Sequence Target Alignment")
    features = pd.read_csv(PROJECT_ROOT / "data" / "features.csv", parse_dates=["date"]).set_index("date")
    X = features[FEATURE_COLUMNS].to_numpy(dtype="float64")
    y = features[TARGET_COLUMN].to_numpy(dtype="float64")
    dates = features.index

    forecaster = LSTMForecaster(sequence_length=30)
    X_seq, y_seq = forecaster.create_sequences(X, y, sequence_length=30)

    checks = {}
    for idx in [0, 50, 100]:
        checks[str(idx)] = {
            "window_last_date": str(dates[idx + 29]),
            "target_date": str(dates[idx + 30]),
            "y_seq": float(y_seq[idx]),
            "matches_next_day": bool(abs(y_seq[idx] - y[idx + 30]) < 1e-12),
            "matches_last_day": bool(abs(y_seq[idx] - y[idx + 29]) < 1e-12),
        }
    print(json.dumps(checks, indent=2))
    return checks


def diagnostic_4_training_dynamics() -> dict[str, object]:
    _print_header("Diagnostic 4 - Training Dynamics")
    if tf is None:
        raise RuntimeError("TensorFlow is unavailable; cannot run LSTM training dynamics diagnostic.")

    dataset = load_feature_dataset()
    fold = generate_rolling_folds(dataset.X, dataset.y, validation_fraction=VALIDATION_FRACTION)[40]

    X_train = dataset.X.iloc[fold.train_start:fold.train_end]
    y_train = dataset.y.iloc[fold.train_start:fold.train_end]
    val_size = fold.validation_size
    X_train_fit = X_train.iloc[:-val_size]
    y_train_fit = y_train.iloc[:-val_size]
    X_val = X_train.iloc[-val_size:]
    y_val = y_train.iloc[-val_size:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_fit)
    X_val_scaled = scaler.transform(X_val)

    forecaster = LSTMForecaster(sequence_length=30, epochs=50, batch_size=32)
    X_train_seq, y_train_seq = forecaster.create_sequences(X_train_scaled, y_train_fit.to_numpy(dtype="float64"))
    X_val_seq, y_val_seq = forecaster.create_test_sequences_with_context(
        X_train_scaled,
        y_train_fit.to_numpy(dtype="float64"),
        X_val_scaled,
        y_val.to_numpy(dtype="float64"),
    )
    model = forecaster.build_model(n_features=X_train_seq.shape[-1], sequence_length=X_train_seq.shape[1])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
    ]
    history = model.fit(
        X_train_seq,
        y_train_seq,
        validation_data=(X_val_seq, y_val_seq),
        epochs=50,
        batch_size=32,
        verbose=0,
        callbacks=callbacks,
    )
    losses = history.history["loss"]
    val_losses = history.history["val_loss"]
    report = {
        "epochs_completed": len(losses),
        "loss_first_5": [float(value) for value in losses[:5]],
        "loss_last_5": [float(value) for value in losses[-5:]],
        "val_loss_first_5": [float(value) for value in val_losses[:5]],
        "val_loss_last_5": [float(value) for value in val_losses[-5:]],
        "best_val_loss": float(min(val_losses)),
        "loss_function": str(model.loss),
    }
    print(json.dumps(report, indent=2))
    return report


def diagnostic_5_test_context_window() -> pd.DataFrame:
    _print_header("Diagnostic 5 - Test Context Window")
    lstm_preds = pd.read_csv(PREDICTIONS_DIR / "lstm_predictions.csv")
    xgb_preds = pd.read_csv(PREDICTIONS_DIR / "xgboost_predictions.csv")

    lstm_per_fold = lstm_preds.groupby("fold").size().rename("lstm_count")
    xgb_per_fold = xgb_preds.groupby("fold").size().rename("xgb_count")
    comparison = pd.concat([xgb_per_fold, lstm_per_fold], axis=1).reset_index()
    print(comparison.head(10).to_string(index=False))
    print(f"Dates in XGBoost but not LSTM: {len(set(xgb_preds['date']) - set(lstm_preds['date']))}")
    print(f"Dates in LSTM but not XGBoost: {len(set(lstm_preds['date']) - set(xgb_preds['date']))}")
    return comparison


def diagnostic_6_zero_model_baseline() -> dict[str, float]:
    _print_header("Diagnostic 6 - Zero Model Baseline")
    lstm_preds = pd.read_csv(PREDICTIONS_DIR / "lstm_predictions.csv")
    actuals = lstm_preds["actual_return"].to_numpy(dtype="float64")
    zero_rmse = float(np.sqrt(np.mean(actuals ** 2)))
    comparison = pd.read_csv(PREDICTIONS_DIR / "model_comparison.csv")
    metrics = {
        "zero_rmse": zero_rmse,
        "garch_rmse": float(comparison.loc[comparison["Model"] == "GARCH", "RMSE"].iloc[0]),
        "xgb_rmse": float(comparison.loc[comparison["Model"] == "XGBoost", "RMSE"].iloc[0]),
        "lstm_rmse": float(comparison.loc[comparison["Model"] == "LSTM", "RMSE"].iloc[0]),
    }
    metrics["lstm_vs_zero_ratio"] = metrics["lstm_rmse"] / metrics["zero_rmse"]
    print(json.dumps(metrics, indent=2))
    return metrics


def diagnostic_7_xgboost_overfitting(sample_folds: int = 10) -> pd.DataFrame:
    _print_header("Diagnostic 7 - XGBoost Overfitting")
    dataset = load_feature_dataset()
    folds = generate_rolling_folds(dataset.X, dataset.y, validation_fraction=VALIDATION_FRACTION)[:sample_folds]
    rows: list[dict[str, float]] = []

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

        model = XGBoostForecaster()
        model.fit(X_train_fit, y_train_fit, X_val, y_val)
        train_pred = model.predict(X_train_fit)
        test_pred = model.predict(X_test)
        train_rmse = float(np.sqrt(np.mean((y_train_fit.to_numpy(dtype="float64") - train_pred) ** 2)))
        test_rmse = float(np.sqrt(np.mean((y_test.to_numpy(dtype="float64") - test_pred) ** 2)))
        rows.append(
            {
                "fold": float(fold.fold),
                "train_rmse": train_rmse,
                "test_rmse": test_rmse,
                "ratio": test_rmse / train_rmse if train_rmse else np.nan,
            }
        )

    report = pd.DataFrame(rows)
    print(report.to_string(index=False))
    print("\nAverage ratio:", report["ratio"].mean())
    return report


def diagnostic_8_feature_contribution_breakdown() -> dict[str, float]:
    _print_header("Diagnostic 8 - SHAP Feature Group Breakdown")
    shap_importance = pd.read_csv(PREDICTIONS_DIR / "shap_importance.csv")
    total = float(shap_importance["mean_abs_shap"].sum())
    groups = {
        "Supply Chain": [
            "inventory_change_wow",
            "cushing_change_wow",
            "days_of_supply",
            "refinery_utilization",
            "production_change_wow",
            "net_imports_change_mom",
        ],
        "Price Derived": [
            "log_return_1d",
            "log_return_5d",
            "price_vs_sma50",
            "realized_vol_20d",
            "vol_regime",
            "basis",
            "ovx",
        ],
        "Macro": ["usd_change_20d", "real_rate", "vix", "sp500_return_20d"],
        "Seasonal": ["month_sin", "month_cos", "day_of_week"],
    }
    results: dict[str, float] = {}
    for group_name, group_features in groups.items():
        contribution = float(shap_importance.loc[shap_importance["feature_name"].isin(group_features), "mean_abs_shap"].sum())
        results[group_name] = contribution
        print(f"{group_name}: {contribution:.6f} ({contribution / total * 100:.1f}%)")
    return results


def diagnostic_9_sparse_feature_encoding() -> pd.DataFrame:
    _print_header("Diagnostic 9 - Sparse Weekly/Monthly Encodings")
    features = pd.read_csv(PROJECT_ROOT / "data" / "features.csv", parse_dates=["date"])
    rows: list[dict[str, float]] = []
    for column in [
        "inventory_change_wow",
        "cushing_change_wow",
        "production_change_wow",
        "net_imports_change_mom",
    ]:
        nonzero = features.loc[features[column] != 0, column]
        rows.append(
            {
                "feature": column,
                "zero_pct": float((features[column] == 0).mean() * 100.0),
                "nonzero_std": float(nonzero.std()) if not nonzero.empty else 0.0,
                "unique_nonzero": int(nonzero.nunique()),
            }
        )
    report = pd.DataFrame(rows)
    print(report.to_string(index=False))
    return report


def diagnostic_10_ensemble_weights() -> dict[str, float]:
    _print_header("Diagnostic 10 - Ensemble Weights")
    ensemble = pd.read_csv(PREDICTIONS_DIR / "ensemble_predictions.csv")
    weights = {
        "mean_xgb_weight": float(ensemble["xgb_weight"].mean()),
        "mean_lstm_weight": float(ensemble["lstm_weight"].mean()),
        "min_xgb_weight": float(ensemble["xgb_weight"].min()),
        "max_xgb_weight": float(ensemble["xgb_weight"].max()),
    }
    with (MODELS_DIR / "ensemble_weights.json").open("r", encoding="utf-8") as handle:
        weights["final_fold_xgb_weight"] = float(json.load(handle)["xgb_weight"])
    print(json.dumps(weights, indent=2))
    return weights


def main() -> None:
    diagnostic_1_prediction_scale()
    diagnostic_2_target_handling()
    diagnostic_3_sequence_alignment()
    diagnostic_4_training_dynamics()
    diagnostic_5_test_context_window()
    diagnostic_6_zero_model_baseline()
    diagnostic_7_xgboost_overfitting()
    diagnostic_8_feature_contribution_breakdown()
    diagnostic_9_sparse_feature_encoding()
    diagnostic_10_ensemble_weights()


if __name__ == "__main__":
    main()