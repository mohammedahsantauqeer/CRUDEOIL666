"""Smoke tests for Module 5 dashboard inputs."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def test_data_files_exist() -> None:
    """Verify all expected data files exist for the dashboard."""
    from module5_dashboard.utils.data_loader import FEATURES_CSV, PREDICTIONS_1D, PREDICTIONS_5D, RISK_DIR

    assert FEATURES_CSV.exists(), "features.csv missing"

    expected_prediction_files = [
        "ensemble_predictions.csv",
        "xgboost_predictions.csv",
        "lstm_predictions.csv",
        "garch_predictions.csv",
        "model_comparison.csv",
        "rolling_metrics.csv",
        "shap_importance.csv",
    ]
    for filename in expected_prediction_files:
        assert (PREDICTIONS_1D / filename).exists(), f"predictions/{filename} missing"
        assert (PREDICTIONS_5D / filename).exists(), f"predictions_5d/{filename} missing"

    expected_risk_files = [
        "var_estimates_1d.csv",
        "var_estimates_5d.csv",
        "var_backtest_1d.csv",
        "var_backtest_5d.csv",
        "var_exceedance_detail_1d.csv",
        "var_exceedance_detail_5d.csv",
        "confidence_analysis_1d.csv",
        "confidence_analysis_5d.csv",
        "strategy_backtest_1d.csv",
        "strategy_backtest_5d.csv",
        "strategy_equity_curves.csv",
        "monte_carlo_forward.csv",
        "live_prediction.json",
    ]
    for filename in expected_risk_files:
        assert (RISK_DIR / filename).exists(), f"risk_analytics/{filename} missing"


def test_live_prediction_json_valid() -> None:
    """Verify live prediction JSON has required fields."""
    from module5_dashboard.utils.data_loader import RISK_DIR

    with (RISK_DIR / "live_prediction.json").open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    required_fields = [
        "date",
        "horizon",
        "predicted_return",
        "predicted_direction",
        "var_95_pct",
        "var_99_pct",
        "confidence_score",
    ]
    for field in required_fields:
        assert field in data, f"Missing field: {field}"

    assert data["predicted_direction"] in ("UP", "DOWN")
    assert isinstance(data["predicted_return"], (int, float))