from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis

from module4_risk.monte_carlo import simulate_paths


def test_simulate_paths_shape() -> None:
    paths = simulate_paths(
        current_price=70.0,
        predicted_return=0.001,
        predicted_vol_annual=0.30,
        horizon_days=5,
        n_simulations=100,
        use_student_t=False,
        student_t_df=5.0,
        random_seed=42,
    )
    assert paths.shape == (100, 6)


def test_simulate_paths_starts_at_current_price() -> None:
    paths = simulate_paths(70.0, 0.001, 0.30, 5, 100, False, 5.0, 42)
    assert np.all(paths[:, 0] == 70.0)


def test_simulate_paths_positive_prices() -> None:
    paths = simulate_paths(70.0, -0.05, 0.80, 21, 1000, True, 5.0, 42)
    assert np.all(paths > 0.0)


def test_simulate_paths_reproducible() -> None:
    first = simulate_paths(70.0, 0.001, 0.30, 5, 100, False, 5.0, 42)
    second = simulate_paths(70.0, 0.001, 0.30, 5, 100, False, 5.0, 42)
    assert np.allclose(first, second)


def test_simulate_paths_different_seeds() -> None:
    first = simulate_paths(70.0, 0.001, 0.30, 5, 100, False, 5.0, 42)
    second = simulate_paths(70.0, 0.001, 0.30, 5, 100, False, 5.0, 99)
    assert not np.allclose(first, second)


def test_mean_return_near_drift() -> None:
    paths = simulate_paths(70.0, 0.01, 0.30, 1, 100_000, False, 5.0, 42)
    terminal_returns = np.log(paths[:, -1] / paths[:, 0])
    daily_vol = 0.30 / np.sqrt(252)
    expected = 0.01 - 0.5 * daily_vol**2
    assert abs(float(terminal_returns.mean()) - expected) < 0.001


def test_student_t_fatter_tails() -> None:
    paths_normal = simulate_paths(70.0, 0.0, 0.30, 21, 50_000, False, 5.0, 42)
    paths_t = simulate_paths(70.0, 0.0, 0.30, 21, 50_000, True, 5.0, 42)
    returns_normal = np.log(paths_normal[:, -1] / paths_normal[:, 0])
    returns_t = np.log(paths_t[:, -1] / paths_t[:, 0])
    assert kurtosis(returns_t) > kurtosis(returns_normal)
