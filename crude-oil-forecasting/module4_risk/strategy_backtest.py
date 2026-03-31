"""Strategy backtesting utilities for Module 4."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from module4_risk.config import (
    CONFIDENCE_ACTION_THRESHOLD,
    INITIAL_CAPITAL,
    RISK_FREE_RATE_ANNUAL,
    SLIPPAGE_PCT,
    TRANSACTION_COST_PCT,
    TRADING_DAYS_PER_YEAR,
)
from module4_risk.confidence_filter import compute_confidence_scores


def load_backtest_data(predictions_dir: str | Path, horizon: str) -> pd.DataFrame:
    """Load and align Module 3 prediction CSVs for one horizon."""
    prediction_path = Path(predictions_dir)
    ensemble = pd.read_csv(prediction_path / "ensemble_predictions.csv", parse_dates=["date"]).rename(
        columns={"predicted_return": "ensemble_predicted_return"}
    )
    xgb = pd.read_csv(prediction_path / "xgboost_predictions.csv", parse_dates=["date"]).rename(
        columns={"predicted_return": "xgb_predicted_return"}
    )
    lstm = pd.read_csv(prediction_path / "lstm_predictions.csv", parse_dates=["date"]).rename(
        columns={"predicted_return": "lstm_predicted_return"}
    )
    garch = pd.read_csv(prediction_path / "garch_predictions.csv", parse_dates=["date"]).rename(
        columns={"garch_vol": "garch_predicted_vol", "predicted_mean": "garch_predicted_mean"}
    )

    data = ensemble.merge(xgb[["date", "xgb_predicted_return"]], on="date", how="inner")
    data = data.merge(lstm[["date", "lstm_predicted_return"]], on="date", how="inner")
    data = data.merge(garch[["date", "garch_predicted_mean", "garch_predicted_vol"]], on="date", how="inner")
    if data.empty:
        raise ValueError(f"No aligned prediction rows found for horizon {horizon}.")

    scored = compute_confidence_scores(
        data.rename(columns={"ensemble_predicted_return": "predicted_return"}),
        garch.rename(columns={"garch_predicted_vol": "garch_vol"}),
    )
    data = data.merge(scored[["date", "confidence_score"]], on="date", how="left")
    data = data.sort_values("date").reset_index(drop=True)
    data["horizon"] = horizon
    return data


def strategy_buy_hold(predictions_df: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=predictions_df.index, dtype="float64")


def strategy_long_only(predictions_df: pd.DataFrame, return_col: str = "ensemble_predicted_return") -> pd.Series:
    return (predictions_df[return_col] > 0.0).astype("float64")


def strategy_long_short(predictions_df: pd.DataFrame, return_col: str = "ensemble_predicted_return") -> pd.Series:
    positions = np.sign(predictions_df[return_col]).astype("float64")
    positions = pd.Series(positions, index=predictions_df.index, dtype="float64")
    positions = positions.mask(positions == 0.0, 1.0)
    return positions


def strategy_filtered_long(
    predictions_df: pd.DataFrame,
    confidence_col: str = "confidence_score",
    return_col: str = "ensemble_predicted_return",
    threshold: float = CONFIDENCE_ACTION_THRESHOLD,
) -> pd.Series:
    conf_threshold = float(predictions_df[confidence_col].quantile(threshold))
    confident = predictions_df[confidence_col] >= conf_threshold
    bullish = predictions_df[return_col] > 0.0
    return (confident & bullish).astype("float64")


def strategy_filtered_long_short(
    predictions_df: pd.DataFrame,
    confidence_col: str = "confidence_score",
    return_col: str = "ensemble_predicted_return",
    threshold: float = CONFIDENCE_ACTION_THRESHOLD,
) -> pd.Series:
    conf_threshold = float(predictions_df[confidence_col].quantile(threshold))
    confident = predictions_df[confidence_col] >= conf_threshold
    direction = np.sign(predictions_df[return_col]).astype("float64")
    return pd.Series(np.where(confident, direction, 0.0), index=predictions_df.index, dtype="float64")


def compute_equity_curve(
    actual_returns: pd.Series,
    positions: pd.Series,
    transaction_cost: float,
    slippage: float,
    initial_capital: float,
) -> pd.DataFrame:
    """Compute strategy equity under log-return compounding with trading costs."""
    aligned_returns = pd.Series(actual_returns, dtype="float64").reset_index(drop=True)
    aligned_positions = pd.Series(positions, dtype="float64").reset_index(drop=True)
    if len(aligned_returns) != len(aligned_positions):
        raise ValueError("actual_returns and positions must have the same length.")

    strategy_return = aligned_positions * aligned_returns
    position_change = aligned_positions.diff().fillna(aligned_positions)
    trade_size = position_change.abs()
    cost = trade_size * float(transaction_cost + slippage)
    net_return = strategy_return - cost
    equity = float(initial_capital) * np.exp(net_return.cumsum())

    return pd.DataFrame(
        {
            "position": aligned_positions,
            "daily_return": strategy_return,
            "cost": cost,
            "net_return": net_return,
            "equity": equity,
        }
    )


def compute_performance_metrics(equity_curve_df: pd.DataFrame, risk_free_rate_annual: float) -> dict[str, float]:
    """Compute performance metrics for one equity curve."""
    daily_returns = equity_curve_df["net_return"].astype("float64")
    equity = equity_curve_df["equity"].astype("float64")
    n_days = int(len(daily_returns))
    if n_days == 0:
        raise ValueError("equity_curve_df must contain at least one row.")

    total_return = float(np.exp(daily_returns.sum()) - 1.0)
    annualized_return = float(np.exp(daily_returns.mean() * TRADING_DAYS_PER_YEAR) - 1.0)
    annualized_volatility = float(daily_returns.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if n_days > 1 else 0.0

    sharpe_ratio = (
        (annualized_return - risk_free_rate_annual) / annualized_volatility
        if annualized_volatility > 0.0
        else 0.0
    )
    downside_returns = daily_returns[daily_returns < 0.0]
    downside_vol = float(downside_returns.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(downside_returns) > 1 else 1e-10
    sortino_ratio = float((annualized_return - risk_free_rate_annual) / downside_vol)

    running_max = equity.cummax()
    drawdowns = (equity - running_max) / running_max
    max_drawdown = float(drawdowns.min())
    is_in_drawdown = drawdowns < 0.0
    drawdown_groups = (~is_in_drawdown).cumsum()
    drawdown_durations = is_in_drawdown.groupby(drawdown_groups).sum()
    max_drawdown_duration = int(drawdown_durations.max()) if len(drawdown_durations) else 0

    trading_days = daily_returns[equity_curve_df["position"] != 0.0]
    win_rate = float((trading_days > 0.0).mean()) if len(trading_days) else 0.0
    gains = float(trading_days[trading_days > 0.0].sum())
    losses = float(abs(trading_days[trading_days < 0.0].sum()))
    profit_factor = float(gains / losses) if losses > 0.0 else float("inf")

    position_changes = equity_curve_df["position"].diff().fillna(equity_curve_df["position"])
    total_trades = int((position_changes != 0.0).sum())
    total_costs = float(equity_curve_df["cost"].sum())
    traded_days = daily_returns[position_changes != 0.0]
    avg_trade_return = float(traded_days.mean()) if len(traded_days) else 0.0
    calmar_ratio = float(annualized_return / abs(max_drawdown)) if max_drawdown != 0.0 else float("inf")

    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": float(sharpe_ratio),
        "sortino_ratio": sortino_ratio,
        "max_drawdown": max_drawdown,
        "max_drawdown_duration": max_drawdown_duration,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "total_trades": total_trades,
        "total_costs": total_costs,
        "avg_trade_return": avg_trade_return,
        "calmar_ratio": calmar_ratio,
    }


def run_backtest(predictions_dir: str | Path, horizon: str, output_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all configured strategies on one horizon and persist results."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    data = load_backtest_data(predictions_dir, horizon)

    strategies = {
        "Buy & Hold": strategy_buy_hold(data),
        "Long-Only Signal": strategy_long_only(data),
        "Long-Short Signal": strategy_long_short(data),
        "Filtered Long-Only": strategy_filtered_long(data),
        "Filtered Long-Short": strategy_filtered_long_short(data),
    }

    results: list[dict[str, Any]] = []
    curve_frames: list[pd.DataFrame] = []

    for name, positions in strategies.items():
        curve = compute_equity_curve(
            data["actual_return"],
            positions,
            TRANSACTION_COST_PCT,
            SLIPPAGE_PCT,
            INITIAL_CAPITAL,
        )
        curve["date"] = data["date"].values
        curve["strategy"] = name
        curve["horizon"] = horizon
        curve["drawdown"] = (curve["equity"] - curve["equity"].cummax()) / curve["equity"].cummax()
        curve_frames.append(curve)

        metrics = compute_performance_metrics(curve, RISK_FREE_RATE_ANNUAL)
        metrics["strategy"] = name
        metrics["horizon"] = horizon
        results.append(metrics)

    results_df = pd.DataFrame(results).sort_values("strategy").reset_index(drop=True)
    results_df.to_csv(output_path / f"strategy_backtest_{horizon}.csv", index=False)

    combined_curves = pd.concat(curve_frames, ignore_index=True)
    equity_file = output_path / "strategy_equity_curves.csv"
    if equity_file.exists():
        existing = pd.read_csv(equity_file, parse_dates=["date"])
        existing = existing[existing["horizon"] != horizon]
        combined_curves = pd.concat([existing, combined_curves], ignore_index=True)
    combined_curves.to_csv(equity_file, index=False)

    return results_df, combined_curves
