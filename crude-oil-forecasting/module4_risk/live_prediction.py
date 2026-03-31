"""Live prediction generation for Module 4 risk analytics."""

from __future__ import annotations

import json
import pickle
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model
import xgboost as xgb

from module4_risk.config import (
    DATABASE_PATH,
    FEATURES_CSV,
    INITIAL_CAPITAL,
    LIVE_HORIZON,
    LIVE_PREDICTION_CLAMP_MULTIPLIER,
    LIVE_TARGET_SCALER_VALIDATION_FRACTION,
    LIVE_TARGET_SCALER_WINDOW,
    LSTM_SEQUENCE_LENGTH,
    MC_NUM_SIMULATIONS,
    MC_RANDOM_SEED,
    MC_STUDENT_T_DF,
    MC_USE_STUDENT_T,
    MIN_VOLATILITY,
    MODELS_1D_DIR,
    MODELS_5D_DIR,
    PREDICTIONS_1D_DIR,
    PREDICTIONS_5D_DIR,
    RISK_OUTPUT_DIR,
    TRADING_DAYS_PER_YEAR,
    VAR_NOTIONAL,
    VOL_ANNUALIZATION_THRESHOLD,
)
from module4_risk.confidence_filter import compute_confidence_scores
from module4_risk.monte_carlo import compute_path_statistics, compute_terminal_distribution, simulate_paths
from module4_risk.var_calculator import monte_carlo_es, monte_carlo_var


def _target_column_for_horizon(horizon: str) -> str:
    return "target_return_5d" if horizon == "5d" else "target_return_1d"


def _paths_for_horizon(horizon: str) -> tuple[Path, Path]:
    if horizon == "5d":
        return MODELS_5D_DIR, PREDICTIONS_5D_DIR
    return MODELS_1D_DIR, PREDICTIONS_1D_DIR


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if not column.startswith("target_")]


def _load_current_price() -> tuple[str | None, float | None]:
    if not DATABASE_PATH.exists():
        return None, None
    connection = sqlite3.connect(str(DATABASE_PATH))
    try:
        row = connection.execute(
            """
            SELECT date, wti_spot
            FROM daily_prices
            WHERE wti_spot IS NOT NULL
            ORDER BY date DESC
            LIMIT 1
            """
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        return None, None
    return str(row[0]), float(row[1])


def _daily_vol_from_value(garch_vol: float) -> float:
    if abs(float(garch_vol)) > VOL_ANNUALIZATION_THRESHOLD:
        return float(garch_vol) / np.sqrt(TRADING_DAYS_PER_YEAR)
    return float(garch_vol)


def _fit_live_target_scaler(features: pd.DataFrame, target_column: str) -> StandardScaler | None:
    values = features[target_column].dropna().tail(LIVE_TARGET_SCALER_WINDOW)
    if len(values) < 10:
        return None
    validation_size = max(1, int(len(values) * LIVE_TARGET_SCALER_VALIDATION_FRACTION))
    fit_values = values.iloc[:-validation_size] if len(values) > validation_size else values
    scaler = StandardScaler()
    scaler.fit(fit_values.to_numpy(dtype="float64").reshape(-1, 1))
    return scaler


def fetch_latest_price() -> dict[str, Any] | None:
    """Fetch the most recent WTI futures close from yfinance."""
    try:
        import yfinance as yf

        data = yf.download("CL=F", period="5d", progress=False)
        if data.empty:
            return None

        close_column = data["Close"]
        if isinstance(close_column, pd.DataFrame):
            close_column = close_column.iloc[:, 0]

        close_price = close_column.iloc[-1]
        if pd.isna(close_price):
            return None

        last_timestamp = pd.Timestamp(data.index[-1])
        return {
            "price": float(close_price),
            "date": str(last_timestamp.date()),
            "source": "yfinance_live",
        }
    except Exception:
        return None


def generate_live_prediction(horizon: str = LIVE_HORIZON) -> dict[str, Any]:
    """Generate a live prediction, risk summary, and fan-chart statistics from saved models."""
    features = pd.read_csv(FEATURES_CSV, parse_dates=["date"]).set_index("date").sort_index()
    if features.empty:
        raise ValueError("features.csv is empty.")

    model_dir, prediction_dir = _paths_for_horizon(horizon)
    feature_cols = _feature_columns(features)
    latest_date = features.index[-1]
    latest_row = features.iloc[-1]
    current_price_date, current_price = _load_current_price()
    prediction_date = str(latest_date.date())
    if current_price is None:
        for candidate in ["wti_spot", "wti_futures_close"]:
            if candidate in latest_row.index and pd.notna(latest_row[candidate]):
                current_price = float(latest_row[candidate])
                current_price_date = prediction_date
                break

    fresh_price = fetch_latest_price()
    if fresh_price is not None:
        current_price = float(fresh_price["price"])
        current_price_date = str(fresh_price["date"])
        prediction_date = str(fresh_price["date"])
    elif current_price_date is not None:
        prediction_date = str(current_price_date)

    xgb_model = xgb.Booster()
    xgb_model.load_model(str(model_dir / "xgboost_latest.json"))
    lstm_model = load_model(model_dir / "lstm_latest.keras", compile=False)
    with (model_dir / "scaler_latest.pkl").open("rb") as handle:
        feature_scaler = pickle.load(handle)
    with (model_dir / "ensemble_weights.json").open("r", encoding="utf-8") as handle:
        weights = json.load(handle)

    xgb_features = latest_row[feature_cols].to_numpy(dtype="float64").reshape(1, -1)
    xgb_dmatrix = xgb.DMatrix(xgb_features, feature_names=feature_cols)
    xgb_pred = float(xgb_model.predict(xgb_dmatrix)[0])

    sequence_frame = features[feature_cols].tail(LSTM_SEQUENCE_LENGTH)
    if len(sequence_frame) < LSTM_SEQUENCE_LENGTH:
        raise ValueError(f"Need at least {LSTM_SEQUENCE_LENGTH} rows in features.csv for live LSTM input.")
    lstm_scaled = feature_scaler.transform(sequence_frame)
    lstm_input = lstm_scaled.reshape(1, LSTM_SEQUENCE_LENGTH, len(feature_cols))
    lstm_raw_pred = float(np.asarray(lstm_model.predict(lstm_input, verbose=0)).reshape(-1)[0])

    target_scaler = _fit_live_target_scaler(features, _target_column_for_horizon(horizon))
    if target_scaler is not None:
        lstm_pred = float(target_scaler.inverse_transform(np.array([[lstm_raw_pred]], dtype="float64"))[0, 0])
    else:
        lstm_pred = lstm_raw_pred

    garch_df = pd.read_csv(prediction_dir / "garch_predictions.csv", parse_dates=["date"])
    garch_vol = float(garch_df["garch_vol"].iloc[-1])
    daily_vol = max(_daily_vol_from_value(garch_vol), MIN_VOLATILITY)
    clamp_limit = LIVE_PREDICTION_CLAMP_MULTIPLIER * daily_vol
    if abs(lstm_pred) > clamp_limit:
        lstm_pred = float(np.sign(lstm_pred) * clamp_limit)

    xgb_weight = float(weights.get("xgb_weight", weights.get("xgb", 0.5)))
    lstm_weight = float(weights.get("lstm_weight", weights.get("lstm", 0.5)))
    ensemble_pred = xgb_weight * xgb_pred + lstm_weight * lstm_pred

    prediction_history = pd.read_csv(prediction_dir / "ensemble_predictions.csv", parse_dates=["date"])
    scored_history = compute_confidence_scores(prediction_history, garch_df)
    historical_median_confidence = float(scored_history["confidence_score"].median())
    confidence_score = float(abs(ensemble_pred) / daily_vol)

    horizon_days = 5 if horizon == "5d" else 1
    annualized_vol = daily_vol * np.sqrt(TRADING_DAYS_PER_YEAR)
    daily_drift = ensemble_pred / float(horizon_days)
    path_stats = None
    terminal = None
    if current_price is not None:
        paths = simulate_paths(
            current_price=current_price,
            predicted_return=daily_drift,
            predicted_vol_annual=annualized_vol,
            horizon_days=horizon_days,
            n_simulations=MC_NUM_SIMULATIONS,
            use_student_t=MC_USE_STUDENT_T,
            student_t_df=MC_STUDENT_T_DF,
            random_seed=MC_RANDOM_SEED,
        )
        path_stats = compute_path_statistics(paths)
        terminal = compute_terminal_distribution(paths)
        price_95_low = float(np.percentile(paths[:, -1], 5))
        price_95_high = float(np.percentile(paths[:, -1], 95))
        var_95 = monte_carlo_var(terminal["terminal_returns"], 0.95)
        var_99 = monte_carlo_var(terminal["terminal_returns"], 0.99)
        es_95 = monte_carlo_es(terminal["terminal_returns"], 0.95)
        prob_positive = terminal["prob_positive"]
        price_target = float(current_price * np.exp(ensemble_pred))
    else:
        price_95_low = None
        price_95_high = None
        var_95 = None
        var_99 = None
        es_95 = None
        prob_positive = None
        price_target = None

    output: dict[str, Any] = {
        "date": prediction_date,
        "price_date": current_price_date,
        "horizon": horizon,
        "predicted_direction": "UP" if ensemble_pred > 0 else "DOWN",
        "predicted_return": round(float(ensemble_pred), 6),
        "predicted_volatility": round(float(garch_vol), 6),
        "xgboost_return": round(float(xgb_pred), 6),
        "lstm_return": round(float(lstm_pred), 6),
        "ensemble_return": round(float(ensemble_pred), 6),
        "var_95_pct": None if var_95 is None else round(float(var_95), 6),
        "var_99_pct": None if var_99 is None else round(float(var_99), 6),
        "es_95_pct": None if es_95 is None else round(float(es_95), 6),
        "var_95_dollar": None if var_95 is None else round(float(var_95) * VAR_NOTIONAL, 2),
        "var_99_dollar": None if var_99 is None else round(float(var_99) * VAR_NOTIONAL, 2),
        "es_95_dollar": None if es_95 is None else round(float(es_95) * VAR_NOTIONAL, 2),
        "confidence_score": round(confidence_score, 4),
        "signal_quality": "ACT" if confidence_score >= historical_median_confidence else "HOLD",
        "current_price": None if current_price is None else round(float(current_price), 2),
        "price_target": None if price_target is None else round(price_target, 2),
        "price_95_low": None if price_95_low is None else round(price_95_low, 2),
        "price_95_high": None if price_95_high is None else round(price_95_high, 2),
        "models_agree_direction": bool(np.sign(xgb_pred) == np.sign(lstm_pred)),
        "prob_positive": None if prob_positive is None else round(float(prob_positive), 4),
        "xgb_weight": round(xgb_weight, 6),
        "lstm_weight": round(lstm_weight, 6),
    }

    if path_stats is not None:
        output["fan_chart_median_terminal"] = round(float(path_stats["median_price"].iloc[-1]), 2)

    RISK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (RISK_OUTPUT_DIR / "live_prediction.json").open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    return output
