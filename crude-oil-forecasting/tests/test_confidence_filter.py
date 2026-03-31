from __future__ import annotations

import numpy as np
import pandas as pd

from module4_risk.confidence_filter import analyze_quintiles, compute_confidence_scores


def test_confidence_score_computation() -> None:
    predictions = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=5, freq="D"),
            "actual_return": [0.01, -0.01, 0.02, -0.02, 0.0],
            "predicted_return": [0.005, -0.004, 0.003, -0.002, 0.001],
        }
    )
    garch = pd.DataFrame(
        {
            "date": predictions["date"],
            "garch_vol": [0.02, 0.02, 0.02, 0.02, 0.02],
        }
    )
    scored = compute_confidence_scores(predictions, garch)
    assert abs(float(scored["confidence_score"].iloc[0]) - 0.25) < 1e-10


def test_quintile_assignment_balanced() -> None:
    n = 1000
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    predictions = pd.DataFrame(
        {
            "date": dates,
            "actual_return": np.random.default_rng(42).normal(0, 0.01, n),
            "predicted_return": np.linspace(0.001, 1.0, n),
        }
    )
    garch = pd.DataFrame({"date": dates, "garch_vol": np.full(n, 0.02)})
    scored = compute_confidence_scores(predictions, garch)
    counts = scored["confidence_quintile"].value_counts()
    assert all(counts >= 180)


def test_confidence_zero_vol_handled() -> None:
    predictions = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=5, freq="D"),
            "actual_return": [0.01, -0.01, 0.02, -0.02, 0.0],
            "predicted_return": [0.005, -0.004, 0.003, -0.002, 0.001],
        }
    )
    garch = pd.DataFrame({"date": predictions["date"], "garch_vol": np.zeros(5)})
    scored = compute_confidence_scores(predictions, garch)
    assert np.isfinite(scored["confidence_score"]).all()


def test_analyze_quintiles_outputs_rows() -> None:
    n = 50
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    predictions = pd.DataFrame(
        {
            "date": dates,
            "actual_return": np.random.default_rng(1).normal(0, 0.01, n),
            "predicted_return": np.linspace(0.001, 0.05, n),
        }
    )
    garch = pd.DataFrame({"date": dates, "garch_vol": np.full(n, 0.02)})
    scored = compute_confidence_scores(predictions, garch)
    summary = analyze_quintiles(scored)
    assert len(summary) == 5
