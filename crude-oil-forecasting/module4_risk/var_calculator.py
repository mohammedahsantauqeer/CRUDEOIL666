"""Value-at-Risk and Expected Shortfall utilities for Module 4."""

from __future__ import annotations

from math import erfc, sqrt
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, t

from module4_risk.config import MC_STUDENT_T_DF, VAR_CONFIDENCE_LEVELS, VAR_NOTIONAL


def parametric_var(
    predicted_return: float,
    predicted_vol_daily: float,
    confidence: float,
    horizon_days: int = 1,
    use_student_t: bool = False,
    student_t_df: float = MC_STUDENT_T_DF,
) -> float:
    """Compute positive VaR under a parametric Normal or Student-t return model."""
    horizon_mean = float(predicted_return) * horizon_days
    horizon_vol = float(predicted_vol_daily) * np.sqrt(horizon_days)
    if use_student_t:
        quantile = t.ppf(1.0 - confidence, student_t_df) / np.sqrt(student_t_df / (student_t_df - 2.0))
    else:
        quantile = norm.ppf(1.0 - confidence)
    return max(0.0, -(horizon_mean + horizon_vol * quantile))


def parametric_es(
    predicted_return: float,
    predicted_vol_daily: float,
    confidence: float,
    horizon_days: int = 1,
    use_student_t: bool = False,
    student_t_df: float = MC_STUDENT_T_DF,
) -> float:
    """Compute positive Expected Shortfall under a parametric Normal or Student-t return model."""
    alpha = 1.0 - confidence
    horizon_mean = float(predicted_return) * horizon_days
    horizon_vol = float(predicted_vol_daily) * np.sqrt(horizon_days)
    if use_student_t:
        raw_quantile = t.ppf(alpha, student_t_df)
        scale = np.sqrt(student_t_df / (student_t_df - 2.0))
        tail_multiplier = (
            (student_t_df + raw_quantile**2) / (student_t_df - 1.0)
            * t.pdf(raw_quantile, student_t_df)
            / (alpha * scale)
        )
        return max(0.0, -horizon_mean + horizon_vol * tail_multiplier)

    z = norm.ppf(alpha)
    tail_multiplier = norm.pdf(z) / alpha
    return max(0.0, -horizon_mean + horizon_vol * tail_multiplier)


def historical_var(historical_returns: np.ndarray | pd.Series, confidence: float) -> float:
    """Compute positive historical VaR from a series of realized returns."""
    returns = np.asarray(historical_returns, dtype="float64")
    return max(0.0, -float(np.percentile(returns, (1.0 - confidence) * 100.0)))


def historical_es(historical_returns: np.ndarray | pd.Series, confidence: float) -> float:
    """Compute positive historical Expected Shortfall from a series of realized returns."""
    returns = np.asarray(historical_returns, dtype="float64")
    var_value = historical_var(returns, confidence)
    tail = returns[returns < -var_value]
    if tail.size == 0:
        return var_value
    return max(0.0, -float(tail.mean()))


def monte_carlo_var(simulated_terminal_returns: np.ndarray | pd.Series, confidence: float) -> float:
    """Compute positive Monte Carlo VaR from simulated terminal returns."""
    returns = np.asarray(simulated_terminal_returns, dtype="float64")
    return max(0.0, -float(np.percentile(returns, (1.0 - confidence) * 100.0)))


def monte_carlo_es(simulated_terminal_returns: np.ndarray | pd.Series, confidence: float) -> float:
    """Compute positive Monte Carlo Expected Shortfall from simulated terminal returns."""
    returns = np.asarray(simulated_terminal_returns, dtype="float64")
    var_value = monte_carlo_var(returns, confidence)
    tail = returns[returns < -var_value]
    if tail.size == 0:
        return var_value
    return max(0.0, -float(tail.mean()))


def compute_all_var(
    predicted_return: float,
    predicted_vol_daily: float,
    historical_returns: np.ndarray | pd.Series,
    simulated_returns: np.ndarray | pd.Series,
    confidence_levels: list[float] | tuple[float, ...] = tuple(VAR_CONFIDENCE_LEVELS),
    horizon_days: int = 1,
    notional: float = VAR_NOTIONAL,
    student_t_df: float = MC_STUDENT_T_DF,
) -> pd.DataFrame:
    """Compute VaR and Expected Shortfall across parametric, historical, and Monte Carlo methods."""
    rows: list[dict[str, Any]] = []
    for confidence in confidence_levels:
        rows.append(
            {
                "method": "Parametric (Normal)",
                "confidence": confidence,
                "horizon_days": horizon_days,
                "var_pct": parametric_var(predicted_return, predicted_vol_daily, confidence, horizon_days=horizon_days),
                "es_pct": parametric_es(predicted_return, predicted_vol_daily, confidence, horizon_days=horizon_days),
            }
        )
        rows.append(
            {
                "method": "Parametric (Student-t)",
                "confidence": confidence,
                "horizon_days": horizon_days,
                "var_pct": parametric_var(
                    predicted_return,
                    predicted_vol_daily,
                    confidence,
                    horizon_days=horizon_days,
                    use_student_t=True,
                    student_t_df=student_t_df,
                ),
                "es_pct": parametric_es(
                    predicted_return,
                    predicted_vol_daily,
                    confidence,
                    horizon_days=horizon_days,
                    use_student_t=True,
                    student_t_df=student_t_df,
                ),
            }
        )
        rows.append(
            {
                "method": "Historical",
                "confidence": confidence,
                "horizon_days": horizon_days,
                "var_pct": historical_var(historical_returns, confidence),
                "es_pct": historical_es(historical_returns, confidence),
            }
        )
        rows.append(
            {
                "method": "Monte Carlo",
                "confidence": confidence,
                "horizon_days": horizon_days,
                "var_pct": monte_carlo_var(simulated_returns, confidence),
                "es_pct": monte_carlo_es(simulated_returns, confidence),
            }
        )

    table = pd.DataFrame(rows)
    table["var_dollar"] = table["var_pct"] * float(notional)
    table["es_dollar"] = table["es_pct"] * float(notional)
    return table[["method", "confidence", "horizon_days", "var_pct", "var_dollar", "es_pct", "es_dollar"]]


def kupiec_test(n_observations: int, n_exceedances: int, confidence_level: float) -> dict[str, float]:
    """Kupiec (1995) proportion-of-failures test for unconditional VaR coverage."""
    if n_observations <= 0:
        raise ValueError("n_observations must be positive.")
    p = 1.0 - confidence_level
    p_hat = n_exceedances / n_observations
    if p_hat in {0.0, 1.0}:
        return {"statistic": float("inf"), "p_value": 0.0}

    lr = -2.0 * (
        n_exceedances * np.log(p / p_hat)
        + (n_observations - n_exceedances) * np.log((1.0 - p) / (1.0 - p_hat))
    )
    lr = max(float(lr), 0.0)
    p_value = erfc(sqrt(lr / 2.0))
    return {"statistic": float(lr), "p_value": float(p_value)}


def backtest_var(
    retrospective_df: pd.DataFrame,
    confidence_levels: list[float] | tuple[float, ...] = tuple(VAR_CONFIDENCE_LEVELS),
) -> pd.DataFrame:
    """Backtest Monte Carlo VaR exceedance rates and Kupiec coverage for each confidence level."""
    rows: list[dict[str, Any]] = []
    total_days = len(retrospective_df)
    for confidence in confidence_levels:
        label = int(confidence * 100)
        exceedance_col = f"exceeded_{label}"
        exceedances = int(retrospective_df[exceedance_col].sum())
        expected_rate = 1.0 - confidence
        actual_rate = exceedances / total_days if total_days else 0.0
        diff = abs(actual_rate - expected_rate)
        if diff <= 0.015:
            status = "PASS"
        elif diff <= 0.03:
            status = "MARGINAL"
        else:
            status = "FAIL"
        kupiec = kupiec_test(total_days, exceedances, confidence)
        rows.append(
            {
                "confidence": confidence,
                "method": "Monte Carlo",
                "expected_exceedance_rate": expected_rate,
                "actual_exceedance_rate": actual_rate,
                "exceedance_count": exceedances,
                "total_days": total_days,
                "status": status,
                "kupiec_statistic": kupiec["statistic"],
                "kupiec_p_value": kupiec["p_value"],
            }
        )
    return pd.DataFrame(rows)
