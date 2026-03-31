"""Cached file loaders for dashboard data sources."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS_1D = PROJECT_ROOT / "data" / "predictions"
PREDICTIONS_5D = PROJECT_ROOT / "data" / "predictions_5d"
RISK_DIR = PROJECT_ROOT / "data" / "risk_analytics"
FEATURES_CSV = PROJECT_ROOT / "data" / "features.csv"


def _prediction_dir(horizon: str) -> Path:
    return PREDICTIONS_5D if horizon == "5d" else PREDICTIONS_1D


def _read_csv(path: Path, **kwargs: Any) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, **kwargs)
    except (OSError, pd.errors.ParserError, ValueError):
        return None


@st.cache_data(ttl=300)
def load_features() -> pd.DataFrame | None:
    return _read_csv(FEATURES_CSV, parse_dates=["date"])


@st.cache_data(ttl=300)
def load_predictions(horizon: str) -> dict[str, pd.DataFrame]:
    pred_dir = _prediction_dir(horizon)
    data: dict[str, pd.DataFrame] = {}
    for model in ["ensemble", "xgboost", "lstm", "garch"]:
        frame = _read_csv(pred_dir / f"{model}_predictions.csv", parse_dates=["date"])
        if frame is not None:
            data[model] = frame
    return data


@st.cache_data(ttl=300)
def load_model_comparison(horizon: str) -> pd.DataFrame | None:
    return _read_csv(_prediction_dir(horizon) / "model_comparison.csv")


@st.cache_data(ttl=300)
def load_rolling_metrics(horizon: str) -> pd.DataFrame | None:
    frame = _read_csv(_prediction_dir(horizon) / "rolling_metrics.csv")
    if frame is None:
        return None
    for column in ["start_date", "end_date", "date"]:
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")
    return frame


@st.cache_data(ttl=300)
def load_shap_importance(horizon: str) -> pd.DataFrame | None:
    return _read_csv(_prediction_dir(horizon) / "shap_importance.csv")


@st.cache_data(ttl=300)
def load_var_estimates(horizon: str) -> pd.DataFrame | None:
    return _read_csv(RISK_DIR / f"var_estimates_{horizon}.csv")


@st.cache_data(ttl=300)
def load_var_backtest(horizon: str) -> pd.DataFrame | None:
    return _read_csv(RISK_DIR / f"var_backtest_{horizon}.csv")


@st.cache_data(ttl=300)
def load_var_exceedance_detail(horizon: str) -> pd.DataFrame | None:
    return _read_csv(RISK_DIR / f"var_exceedance_detail_{horizon}.csv", parse_dates=["date"])


@st.cache_data(ttl=300)
def load_confidence_analysis(horizon: str) -> pd.DataFrame | None:
    return _read_csv(RISK_DIR / f"confidence_analysis_{horizon}.csv")


@st.cache_data(ttl=300)
def load_strategy_backtest(horizon: str) -> pd.DataFrame | None:
    return _read_csv(RISK_DIR / f"strategy_backtest_{horizon}.csv")


@st.cache_data(ttl=300)
def load_equity_curves() -> pd.DataFrame | None:
    return _read_csv(RISK_DIR / "strategy_equity_curves.csv", parse_dates=["date"])


@st.cache_data(ttl=300)
def load_monte_carlo_forward() -> pd.DataFrame | None:
    return _read_csv(RISK_DIR / "monte_carlo_forward.csv", parse_dates=["forecast_date"])


@st.cache_data(ttl=300)
def load_live_prediction() -> dict[str, Any] | None:
    path = RISK_DIR / "live_prediction.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None