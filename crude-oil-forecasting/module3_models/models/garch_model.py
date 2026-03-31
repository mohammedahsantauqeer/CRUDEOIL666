"""GARCH baseline forecaster for Module 3."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

from arch import arch_model
import numpy as np
import pandas as pd


@dataclass
class GARCHForecaster:
    """Fit a GARCH(1,1) model with an AR(1) mean specification."""

    result: object | None = None
    fallback_mean: float | None = None
    fallback_vol: float | None = None
    training_returns: pd.Series | None = None

    def fit(self, returns_series: pd.Series) -> "GARCHForecaster":
        """Fit the GARCH model or store fallback sample statistics on failure."""
        training_returns = pd.Series(returns_series, dtype="float64").dropna()
        self.training_returns = training_returns
        self.result = None
        self.fallback_mean = float(training_returns.mean()) if not training_returns.empty else 0.0
        self.fallback_vol = float(training_returns.std(ddof=1)) if len(training_returns) > 1 else 0.0

        try:
            scaled_returns = training_returns * 100.0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = arch_model(
                    scaled_returns,
                    vol="GARCH",
                    p=1,
                    q=1,
                    mean="AR",
                    lags=1,
                    dist="t",
                )
                self.result = model.fit(disp="off")
        except Exception:
            self.result = None
        return self

    def forecast(self, horizon: int) -> tuple[np.ndarray, np.ndarray]:
        """Forecast conditional mean and volatility for the requested horizon."""
        if horizon <= 0:
            raise ValueError("horizon must be positive.")

        if self.result is None:
            base_mean = self.fallback_mean or 0.0
            base_vol = max(self.fallback_vol or 0.0, 0.0)
            if horizon == 1:
                mean_forecast = np.full(1, base_mean, dtype="float64")
                vol_forecast = np.full(1, base_vol, dtype="float64")
            else:
                mean_forecast = np.full(horizon, base_mean * horizon, dtype="float64")
                annualized_vol = np.sqrt((base_vol**2) * horizon) * np.sqrt(252.0 / horizon)
                vol_forecast = np.full(horizon, annualized_vol, dtype="float64")
            return mean_forecast, vol_forecast

        forecast = self.result.forecast(horizon=horizon, reindex=False)
        mean_values = np.asarray(forecast.mean.iloc[-1], dtype="float64") / 100.0
        variance_values = np.asarray(forecast.variance.iloc[-1], dtype="float64") / 10000.0
        if horizon == 1:
            volatility_values = np.sqrt(np.maximum(variance_values, 0.0))
            return mean_values, volatility_values

        cumulative_mean = float(np.sum(mean_values[:horizon]))
        cumulative_variance = float(np.sum(np.maximum(variance_values[:horizon], 0.0)))
        annualized_volatility = np.sqrt(cumulative_variance) * np.sqrt(252.0 / horizon)
        mean_values = np.full(horizon, cumulative_mean, dtype="float64")
        volatility_values = np.full(horizon, annualized_volatility, dtype="float64")
        return mean_values, volatility_values

    def get_conditional_volatility(self) -> pd.Series:
        """Return the fitted conditional volatility series in decimal space."""
        if self.result is None:
            if self.training_returns is None:
                return pd.Series(dtype="float64")
            fallback = np.full(len(self.training_returns), self.fallback_vol or 0.0, dtype="float64")
            return pd.Series(fallback, index=self.training_returns.index, dtype="float64")
        conditional_vol = pd.Series(self.result.conditional_volatility, dtype="float64") / 100.0
        conditional_vol.index = self.training_returns.index if self.training_returns is not None else conditional_vol.index
        return conditional_vol.bfill().fillna(0.0)
