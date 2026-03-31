"""Value-at-risk dashboard section."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from module5_dashboard.utils.data_loader import load_var_backtest, load_var_estimates, load_var_exceedance_detail
from module5_dashboard.utils.theme import COLORS, apply_chart_layout


def _format_estimates(var_df: pd.DataFrame, position_size: int) -> pd.DataFrame:
    display_df = var_df.copy()
    display_df["Method"] = display_df.get("method", "N/A")
    display_df["Confidence"] = (display_df.get("confidence", 0.0) * 100).round(0).astype(int).astype(str) + "%"
    display_df["VaR (%)"] = display_df.get("var_pct", 0.0).map(lambda value: f"{value:.4%}")
    display_df["ES (%)"] = display_df.get("es_pct", 0.0).map(lambda value: f"{value:.4%}")
    display_df["VaR ($)"] = display_df.get("var_pct", 0.0).abs().mul(position_size).map(lambda value: f"${value:,.0f}")
    display_df["ES ($)"] = display_df.get("es_pct", 0.0).abs().mul(position_size).map(lambda value: f"${value:,.0f}")
    if "horizon_days" in display_df.columns:
        display_df["Risk Horizon"] = display_df["horizon_days"]
        columns = ["Method", "Confidence", "Risk Horizon", "VaR (%)", "VaR ($)", "ES (%)", "ES ($)"]
    else:
        columns = ["Method", "Confidence", "VaR (%)", "VaR ($)", "ES (%)", "ES ($)"]
    return display_df[columns]


def render_exceedance_chart(detail_df: pd.DataFrame, horizon: str) -> None:
    """Render returns with VaR exceedance markers."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=detail_df["date"],
            y=detail_df["actual_return"],
            mode="markers",
            marker={"size": 3, "color": COLORS["muted"], "opacity": 0.45},
            name="ACTUAL RETURN",
        )
    )

    exc_col = next((candidate for candidate in ["exceeded_95", "exceeded_95_mc"] if candidate in detail_df.columns), None)
    if exc_col is not None:
        exceeded = detail_df[detail_df[exc_col] == True]
        if not exceeded.empty:
            fig.add_trace(
                go.Scatter(
                    x=exceeded["date"],
                    y=exceeded["actual_return"],
                    mode="markers",
                    marker={"size": 6, "color": COLORS["red"]},
                    name="95% EXCEEDANCE",
                )
            )

    for candidate, label, color in [("var_95_mc", "95% MC VAR", COLORS["amber"]), ("var_99_mc", "99% MC VAR", COLORS["red"]), ("var_95", "95% VAR", COLORS["amber"]), ("var_99", "99% VAR", COLORS["red"] )]:
        if candidate in detail_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=detail_df["date"],
                    y=detail_df[candidate],
                    mode="lines",
                    line={"width": 1.2, "color": color, "dash": "dash"},
                    name=label,
                )
            )

    apply_chart_layout(
        fig,
        xaxis={"title": "DATE", "gridcolor": COLORS["border"]},
        yaxis={"title": f"RETURN ({horizon.upper()})", "gridcolor": COLORS["border"], "tickformat": ".2%"},
        height=420,
        margin={"l": 60, "r": 20, "t": 20, "b": 60},
    )
    st.plotly_chart(fig, use_container_width=True)


def render_risk_panel(horizon: str, position_size: int) -> None:
    """Render risk estimates and backtests."""
    st.markdown("### VALUE AT RISK")
    tab1, tab2 = st.tabs(["ESTIMATES", "BACKTEST"])

    with tab1:
        var_df = load_var_estimates(horizon)
        if var_df is None:
            st.info(f"VaR estimates not available for {horizon.upper()}.")
        else:
            st.dataframe(_format_estimates(var_df, position_size), use_container_width=True, hide_index=True)
            st.caption(f"POSITION SIZE: ${position_size:,.0f}  //  HORIZON: {horizon.upper()}")

    with tab2:
        bt_df = load_var_backtest(horizon)
        if bt_df is None:
            st.info(f"VaR backtest not available for {horizon.upper()}.")
            return
        display_df = bt_df.copy()
        if "expected_exceedance_rate" in display_df.columns:
            display_df["expected_exceedance_rate"] = display_df["expected_exceedance_rate"].map(lambda value: f"{value:.2%}")
        if "actual_exceedance_rate" in display_df.columns:
            display_df["actual_exceedance_rate"] = display_df["actual_exceedance_rate"].map(lambda value: f"{value:.2%}")
        if "kupiec_p_value" in display_df.columns:
            display_df["kupiec_p_value"] = display_df["kupiec_p_value"].map(lambda value: f"{value:.4g}")
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        detail = load_var_exceedance_detail(horizon)
        if detail is not None and {"date", "actual_return"}.issubset(detail.columns):
            render_exceedance_chart(detail, horizon)