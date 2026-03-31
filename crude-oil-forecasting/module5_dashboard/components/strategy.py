"""Strategy backtest section."""

from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from module5_dashboard.utils.data_loader import load_equity_curves, load_strategy_backtest
from module5_dashboard.utils.theme import COLORS, apply_chart_layout

STRATEGY_COLORS = [COLORS["ensemble"], COLORS["green"], COLORS["red"], COLORS["blue"], COLORS["amber"]]


def render_equity_curves(curves_df: pd.DataFrame, horizon: str, date_range: tuple[date, date]) -> None:
    """Render strategy equity curves for the selected horizon and range."""
    filtered = curves_df.copy()
    filtered["date"] = pd.to_datetime(filtered["date"], errors="coerce")
    filtered = filtered[filtered.get("horizon") == horizon]
    mask = (filtered["date"].dt.date >= date_range[0]) & (filtered["date"].dt.date <= date_range[1])
    filtered = filtered[mask]
    if filtered.empty:
        st.info("No strategy equity points available for the selected date range.")
        return

    fig = go.Figure()
    for index, (strategy, frame) in enumerate(filtered.groupby("strategy")):
        fig.add_trace(
            go.Scatter(
                x=frame["date"],
                y=frame["equity"],
                mode="lines",
                name=strategy.upper(),
                line={"color": STRATEGY_COLORS[index % len(STRATEGY_COLORS)], "width": 1.6},
            )
        )
    fig.add_hline(y=100000, line_dash="dash", line_color=COLORS["muted"], opacity=0.5)
    apply_chart_layout(
        fig,
        xaxis={"title": "DATE", "gridcolor": COLORS["border"]},
        yaxis={"title": "PORTFOLIO VALUE ($)", "gridcolor": COLORS["border"], "tickprefix": "$"},
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)


def _format_strategy_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    percentage_columns = ["total_return", "annualized_return", "annualized_volatility", "max_drawdown", "win_rate", "avg_trade_return", "calmar_ratio"]
    for column in percentage_columns:
        if column in display.columns:
            display[column] = display[column].map(lambda value: round(float(value), 4))
    for column in ["sharpe_ratio", "sortino_ratio", "profit_factor", "total_costs"]:
        if column in display.columns:
            display[column] = display[column].map(lambda value: round(float(value), 4))
    return display.sort_values("sharpe_ratio", ascending=False) if "sharpe_ratio" in display.columns else display


def render_strategy(horizon: str, date_range: tuple[date, date]) -> None:
    """Render strategy backtest charts and metrics."""
    st.markdown("### STRATEGY BACKTEST")
    tab1, tab2 = st.tabs(["EQUITY CURVES", "METRICS"])

    with tab1:
        curves = load_equity_curves()
        if curves is None:
            st.info("Equity curve data not available.")
        elif not {"date", "equity", "strategy", "horizon"}.issubset(curves.columns):
            st.info(f"Equity curve schema not recognized. Available columns: {list(curves.columns)}")
        else:
            render_equity_curves(curves, horizon, date_range)

    with tab2:
        strat = load_strategy_backtest(horizon)
        if strat is None:
            st.info("Strategy backtest data not available.")
        else:
            st.dataframe(_format_strategy_metrics(strat), use_container_width=True, hide_index=True)