"""Monte Carlo simulation utilities for Module 4 risk analytics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from module4_risk.config import (
    MC_HORIZONS,
    MC_NUM_SIMULATIONS,
    MC_RANDOM_SEED,
    MC_RETROSPECTIVE_SIMULATIONS,
    MC_STUDENT_T_DF,
    MC_USE_STUDENT_T,
    MIN_VOLATILITY,
    TRADING_DAYS_PER_YEAR,
    VOL_ANNUALIZATION_THRESHOLD,
)


def _normalize_student_t(draws: np.ndarray, student_t_df: float) -> np.ndarray:
    return draws / np.sqrt(student_t_df / (student_t_df - 2.0))


def _daily_vol_from_garch(garch_vol: pd.Series | float) -> pd.Series | float:
    if isinstance(garch_vol, pd.Series):
        median_scale = float(garch_vol.abs().median()) if not garch_vol.empty else 0.0
        if median_scale > VOL_ANNUALIZATION_THRESHOLD:
            return garch_vol / np.sqrt(TRADING_DAYS_PER_YEAR)
        return garch_vol
    if abs(float(garch_vol)) > VOL_ANNUALIZATION_THRESHOLD:
        return float(garch_vol) / np.sqrt(TRADING_DAYS_PER_YEAR)
    return float(garch_vol)


def simulate_terminal_returns(
    predicted_return_daily: float,
    predicted_vol_daily: float,
    horizon_days: int,
    n_simulations: int,
    use_student_t: bool,
    student_t_df: float,
    random_seed: int,
) -> np.ndarray:
    """Simulate terminal log returns directly for efficient VaR calculations."""
    rng = np.random.default_rng(random_seed)
    if use_student_t:
        shocks = _normalize_student_t(
            rng.standard_t(student_t_df, size=(n_simulations, horizon_days)),
            student_t_df,
        )
    else:
        shocks = rng.standard_normal(size=(n_simulations, horizon_days))

    daily_vol = max(float(predicted_vol_daily), MIN_VOLATILITY)
    daily_drift = float(predicted_return_daily)
    return (
        horizon_days * daily_drift
        - 0.5 * horizon_days * daily_vol**2
        + daily_vol * shocks.sum(axis=1)
    )


def simulate_paths(
    current_price: float,
    predicted_return: float,
    predicted_vol_annual: float,
    horizon_days: int,
    n_simulations: int,
    use_student_t: bool,
    student_t_df: float,
    random_seed: int,
) -> np.ndarray:
    """Simulate geometric-Brownian-motion price paths from daily drift and annualized volatility."""
    if current_price <= 0:
        raise ValueError("current_price must be positive.")
    if horizon_days <= 0 or n_simulations <= 0:
        raise ValueError("horizon_days and n_simulations must be positive.")

    daily_vol = max(predicted_vol_annual / np.sqrt(TRADING_DAYS_PER_YEAR), MIN_VOLATILITY)
    daily_drift = float(predicted_return)

    rng = np.random.default_rng(random_seed)
    if use_student_t:
        shocks = _normalize_student_t(rng.standard_t(student_t_df, size=(n_simulations, horizon_days)), student_t_df)
    else:
        shocks = rng.standard_normal(size=(n_simulations, horizon_days))

    log_steps = daily_drift - 0.5 * daily_vol**2 + daily_vol * shocks
    cumulative_log_returns = np.cumsum(log_steps, axis=1)

    paths = np.empty((n_simulations, horizon_days + 1), dtype="float64")
    paths[:, 0] = float(current_price)
    paths[:, 1:] = float(current_price) * np.exp(cumulative_log_returns)
    return paths


def compute_path_statistics(paths: np.ndarray) -> pd.DataFrame:
    """Compute percentile bands for a collection of simulated paths."""
    if paths.ndim != 2:
        raise ValueError("paths must be a 2D array.")

    stats = {
        "day": np.arange(paths.shape[1]),
        "mean_price": paths.mean(axis=0),
        "median_price": np.median(paths, axis=0),
        "p5_price": np.percentile(paths, 5, axis=0),
        "p10_price": np.percentile(paths, 10, axis=0),
        "p25_price": np.percentile(paths, 25, axis=0),
        "p75_price": np.percentile(paths, 75, axis=0),
        "p90_price": np.percentile(paths, 90, axis=0),
        "p95_price": np.percentile(paths, 95, axis=0),
    }
    return pd.DataFrame(stats)


def compute_terminal_distribution(paths: np.ndarray) -> dict[str, Any]:
    """Summarize the terminal price and return distribution for a path matrix."""
    if paths.ndim != 2:
        raise ValueError("paths must be a 2D array.")

    terminal_prices = paths[:, -1]
    terminal_returns = np.log(terminal_prices / paths[:, 0])
    return {
        "terminal_prices": terminal_prices,
        "terminal_returns": terminal_returns,
        "mean_return": float(np.mean(terminal_returns)),
        "median_return": float(np.median(terminal_returns)),
        "std_return": float(np.std(terminal_returns, ddof=1)),
        "skewness": float(skew(terminal_returns, bias=False)),
        "kurtosis": float(kurtosis(terminal_returns, fisher=True, bias=False)),
        "prob_positive": float(np.mean(terminal_returns > 0.0)),
    }


def _prepare_merged_predictions(predictions_df: pd.DataFrame, garch_df: pd.DataFrame) -> pd.DataFrame:
    left = predictions_df.copy()
    right = garch_df.copy()
    left["date"] = pd.to_datetime(left["date"])
    right["date"] = pd.to_datetime(right["date"])

    merged = left.merge(right[["date", "garch_vol"]], on="date", how="inner")
    if merged.empty:
        raise ValueError("No overlapping rows between predictions and GARCH forecasts.")
    merged = merged.sort_values("date").reset_index(drop=True)
    merged["garch_vol_daily"] = _daily_vol_from_garch(merged["garch_vol"]).clip(lower=MIN_VOLATILITY)
    return merged


def run_retrospective_simulation(
    predictions_df: pd.DataFrame,
    garch_df: pd.DataFrame,
    horizon_label: str,
    n_simulations: int = MC_RETROSPECTIVE_SIMULATIONS,
    use_student_t: bool = MC_USE_STUDENT_T,
    student_t_df: float = MC_STUDENT_T_DF,
    random_seed: int = MC_RANDOM_SEED,
) -> pd.DataFrame:
    """Run vectorized retrospective Monte Carlo VaR estimation on test-set predictions."""
    merged = _prepare_merged_predictions(predictions_df, garch_df)
    horizon_days = 5 if horizon_label == "5d" else 1
    daily_returns = merged["predicted_return"].astype("float64") / float(horizon_days)

    records: list[dict[str, Any]] = []
    for row_number, row in merged.iterrows():
        daily_vol = max(float(row["garch_vol_daily"]), MIN_VOLATILITY)
        drift = float(daily_returns.iloc[row_number])
        terminal_returns = simulate_terminal_returns(
            predicted_return_daily=drift,
            predicted_vol_daily=daily_vol,
            horizon_days=horizon_days,
            n_simulations=n_simulations,
            use_student_t=use_student_t,
            student_t_df=student_t_df,
            random_seed=random_seed + row_number,
        )
        var_95 = float(np.percentile(terminal_returns, 5))
        var_99 = float(np.percentile(terminal_returns, 1))

        records.append(
            {
                "date": row["date"],
                "horizon": horizon_label,
                "actual_return": float(row["actual_return"]),
                "predicted_return": float(row["predicted_return"]),
                "predicted_return_daily": drift,
                "predicted_vol": float(row["garch_vol"]),
                "predicted_vol_daily": daily_vol,
                "var_95_mc": var_95,
                "var_99_mc": var_99,
                "exceeded_95": bool(float(row["actual_return"]) < var_95),
                "exceeded_99": bool(float(row["actual_return"]) < var_99),
            }
        )

    return pd.DataFrame.from_records(records)


def run_forward_simulation(
    predictions_df: pd.DataFrame,
    garch_df: pd.DataFrame,
    current_price: float,
    horizon_label: str,
    simulation_horizons: list[int] | None = None,
    n_simulations: int = MC_NUM_SIMULATIONS,
    use_student_t: bool = MC_USE_STUDENT_T,
    student_t_df: float = MC_STUDENT_T_DF,
    random_seed: int = MC_RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run forward-looking Monte Carlo path simulations from the latest prediction."""
    merged = _prepare_merged_predictions(predictions_df, garch_df)
    latest = merged.iloc[-1]
    prediction_horizon_days = 5 if horizon_label == "5d" else 1
    daily_drift = float(latest["predicted_return"]) / float(prediction_horizon_days)
    daily_vol = max(float(latest["garch_vol_daily"]), MIN_VOLATILITY)
    annualized_vol = daily_vol * np.sqrt(TRADING_DAYS_PER_YEAR)
    horizons = simulation_horizons or MC_HORIZONS

    stats_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    for offset, simulation_horizon in enumerate(horizons):
        paths = simulate_paths(
            current_price=current_price,
            predicted_return=daily_drift,
            predicted_vol_annual=annualized_vol,
            horizon_days=simulation_horizon,
            n_simulations=n_simulations,
            use_student_t=use_student_t,
            student_t_df=student_t_df,
            random_seed=random_seed + offset,
        )
        path_stats = compute_path_statistics(paths)
        terminal = compute_terminal_distribution(paths)
        path_stats["model_horizon"] = horizon_label
        path_stats["simulation_horizon"] = simulation_horizon
        path_stats["forecast_date"] = latest["date"]
        path_stats["current_price"] = current_price
        stats_frames.append(path_stats)

        summary_rows.append(
            {
                "forecast_date": latest["date"],
                "model_horizon": horizon_label,
                "simulation_horizon": simulation_horizon,
                "current_price": current_price,
                "predicted_return": float(latest["predicted_return"]),
                "predicted_return_daily": daily_drift,
                "predicted_vol": float(latest["garch_vol"]),
                "predicted_vol_daily": daily_vol,
                "mean_return": terminal["mean_return"],
                "median_return": terminal["median_return"],
                "std_return": terminal["std_return"],
                "skewness": terminal["skewness"],
                "kurtosis": terminal["kurtosis"],
                "prob_positive": terminal["prob_positive"],
                "terminal_p5_price": float(np.percentile(terminal["terminal_prices"], 5)),
                "terminal_p50_price": float(np.percentile(terminal["terminal_prices"], 50)),
                "terminal_p95_price": float(np.percentile(terminal["terminal_prices"], 95)),
            }
        )

    return pd.concat(stats_frames, ignore_index=True), pd.DataFrame(summary_rows)
