from __future__ import annotations

import numpy as np
import pandas as pd

from module4_risk.strategy_backtest import compute_equity_curve, compute_performance_metrics


def test_buy_hold_matches_asset() -> None:
    returns = pd.Series([0.01, -0.02, 0.015, -0.005, 0.008])
    positions = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0])
    curve = compute_equity_curve(returns, positions, 0.0, 0.0, 100_000)
    expected_final = 100_000 * np.exp(returns.sum())
    assert abs(float(curve["equity"].iloc[-1]) - expected_final) < 0.01


def test_cash_position_zero_return() -> None:
    returns = pd.Series([0.01, -0.02, 0.015])
    positions = pd.Series([0.0, 0.0, 0.0])
    curve = compute_equity_curve(returns, positions, 0.0, 0.0, 100_000)
    assert float(curve["equity"].iloc[-1]) == 100_000


def test_transaction_costs_reduce_equity() -> None:
    returns = pd.Series([0.01, -0.02, 0.015, -0.005, 0.008])
    positions = pd.Series([1.0, -1.0, 1.0, -1.0, 1.0])
    no_cost = compute_equity_curve(returns, positions, 0.0, 0.0, 100_000)
    with_cost = compute_equity_curve(returns, positions, 0.0002, 0.0001, 100_000)
    assert float(with_cost["equity"].iloc[-1]) < float(no_cost["equity"].iloc[-1])


def test_short_position_inverts_return() -> None:
    returns = pd.Series([0.01])
    positions = pd.Series([-1.0])
    curve = compute_equity_curve(returns, positions, 0.0, 0.0, 100_000)
    expected = 100_000 * np.exp(-0.01)
    assert abs(float(curve["equity"].iloc[-1]) - expected) < 0.01


def test_max_drawdown_computation_reference() -> None:
    equity = pd.Series([100, 110, 105, 90, 95, 100])
    running_max = equity.cummax()
    drawdowns = (equity - running_max) / running_max
    assert abs(float(drawdowns.min()) - (-0.18181818)) < 0.001


def test_sharpe_ratio_sign() -> None:
    net_returns = pd.Series(np.full(252, 0.12 / 252))
    equity = 100_000 * np.exp(net_returns.cumsum())
    metrics = compute_performance_metrics(
        pd.DataFrame(
            {
                "net_return": net_returns,
                "equity": equity,
                "position": np.ones(252),
                "cost": np.zeros(252),
            }
        ),
        0.045,
    )
    assert metrics["sharpe_ratio"] > 0
