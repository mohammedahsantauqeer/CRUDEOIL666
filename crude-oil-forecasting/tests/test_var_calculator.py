from __future__ import annotations

import numpy as np

from module4_risk.var_calculator import (
    historical_var,
    kupiec_test,
    monte_carlo_var,
    parametric_es,
    parametric_var,
)


def test_parametric_var_95_normal() -> None:
    var_value = parametric_var(0.0, 0.02, 0.95, horizon_days=1)
    expected = abs(-0.02 * np.percentile(np.array([1.6448536269514722]), 100))
    assert abs(var_value - expected) < 1e-6


def test_parametric_var_99_higher_than_95() -> None:
    var_95 = parametric_var(0.0, 0.02, 0.95)
    var_99 = parametric_var(0.0, 0.02, 0.99)
    assert var_99 > var_95


def test_es_higher_than_var() -> None:
    var_value = parametric_var(0.0, 0.02, 0.95)
    es_value = parametric_es(0.0, 0.02, 0.95)
    assert es_value > var_value


def test_mc_var_consistent_with_parametric() -> None:
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0, 0.02, size=100_000)
    mc_var = monte_carlo_var(returns, 0.95)
    param_var = parametric_var(0.0, 0.02, 0.95)
    assert abs(mc_var - param_var) < 0.002


def test_historical_var_from_known_distribution() -> None:
    returns = np.array([-0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05])
    var_value = historical_var(returns, 0.95)
    assert 0.03 <= var_value <= 0.05


def test_kupiec_test_correct_coverage() -> None:
    result = kupiec_test(n_observations=1000, n_exceedances=50, confidence_level=0.95)
    assert result["p_value"] > 0.05


def test_kupiec_test_rejects_bad_coverage() -> None:
    result = kupiec_test(n_observations=1000, n_exceedances=150, confidence_level=0.95)
    assert result["p_value"] < 0.05
