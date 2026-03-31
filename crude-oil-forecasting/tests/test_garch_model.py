"""Tests for the Module 3 GARCH forecaster."""

from __future__ import annotations

import numpy as np
import pandas as pd

from module3_models.models.garch_model import GARCHForecaster


def _clustered_returns(length: int = 500, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    shocks = rng.normal(size=length)
    sigma = np.empty(length, dtype="float64")
    sigma[0] = 0.01
    for index in range(1, length):
        sigma[index] = np.sqrt(0.000002 + 0.10 * shocks[index - 1] ** 2 + 0.85 * sigma[index - 1] ** 2)
    returns = shocks * sigma
    index = pd.bdate_range("2020-01-01", periods=length, name="date")
    return pd.Series(returns, index=index, name="returns")


def test_garch_fits_and_forecasts_positive_volatility() -> None:
    returns = _clustered_returns()
    forecaster = GARCHForecaster().fit(returns)

    mean_forecast, vol_forecast = forecaster.forecast(horizon=10)

    assert mean_forecast.shape == (10,)
    assert vol_forecast.shape == (10,)
    assert np.isfinite(mean_forecast).all()
    assert np.isfinite(vol_forecast).all()
    assert (vol_forecast > 0).all()


def test_garch_mean_forecast_is_near_zero_for_synthetic_returns() -> None:
    returns = _clustered_returns()
    forecaster = GARCHForecaster().fit(returns)

    mean_forecast, _ = forecaster.forecast(horizon=5)

    assert np.all(np.abs(mean_forecast) < 0.15)


def test_garch_handles_short_return_series() -> None:
    returns = _clustered_returns(length=50)
    forecaster = GARCHForecaster().fit(returns)

    mean_forecast, vol_forecast = forecaster.forecast(horizon=3)

    assert len(mean_forecast) == 3
    assert len(vol_forecast) == 3


def test_garch_fallback_handles_constant_returns() -> None:
    index = pd.bdate_range("2021-01-01", periods=60, name="date")
    returns = pd.Series(np.zeros(len(index), dtype="float64"), index=index, name="returns")
    forecaster = GARCHForecaster().fit(returns)

    mean_forecast, vol_forecast = forecaster.forecast(horizon=4)

    assert np.isfinite(mean_forecast).all()
    assert np.isfinite(vol_forecast).all()
    assert (vol_forecast >= 0).all()


def test_garch_conditional_volatility_series_is_available() -> None:
    returns = _clustered_returns()
    forecaster = GARCHForecaster().fit(returns)

    conditional_volatility = forecaster.get_conditional_volatility()

    assert isinstance(conditional_volatility, pd.Series)
    assert len(conditional_volatility) == len(returns)
    assert np.isfinite(conditional_volatility.to_numpy()).all()