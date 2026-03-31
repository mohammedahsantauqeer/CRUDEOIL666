"""Monte Carlo fan chart component."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from module5_dashboard.utils.data_loader import load_monte_carlo_forward
from module5_dashboard.utils.theme import COLORS, apply_chart_layout


@st.cache_data(ttl=300)
def run_fan_chart_simulation(
    current_price: float,
    predicted_return: float,
    predicted_vol: float,
    vol_multiplier: float,
    horizon: str,
    horizon_days: int = 21,
) -> pd.DataFrame | None:
    """Run a live-price Monte Carlo simulation for the fan chart."""
    try:
        from module4_risk.config import MC_NUM_SIMULATIONS, MC_RANDOM_SEED, MC_STUDENT_T_DF, MC_USE_STUDENT_T
        from module4_risk.monte_carlo import compute_path_statistics, simulate_paths
    except Exception:
        return None

    if current_price <= 0 or predicted_vol <= 0:
        return None

    forecast_horizon_days = 5 if horizon == "5d" else 1
    annualized_vol = predicted_vol if predicted_vol > 0.05 else predicted_vol * np.sqrt(252)
    stressed_vol = annualized_vol * float(vol_multiplier)
    daily_drift = predicted_return / float(forecast_horizon_days)

    paths = simulate_paths(
        current_price=current_price,
        predicted_return=daily_drift,
        predicted_vol_annual=stressed_vol,
        horizon_days=horizon_days,
        n_simulations=MC_NUM_SIMULATIONS,
        use_student_t=MC_USE_STUDENT_T,
        student_t_df=MC_STUDENT_T_DF,
        random_seed=MC_RANDOM_SEED,
    )
    frame = compute_path_statistics(paths)
    frame["model_horizon"] = horizon
    frame["simulation_horizon"] = horizon_days
    return frame


def render_fan_chart(live_data: dict | None, horizon: str, vol_multiplier: float) -> None:
    """Render the Monte Carlo price projection chart."""
    st.markdown("### PRICE PROJECTION — MONTE CARLO")
    if live_data is None:
        st.info("Monte Carlo data not available. Generate live risk outputs first.")
        return

    current_price_raw = live_data.get("current_price")
    fan_frame: pd.DataFrame | None = None
    if current_price_raw is not None:
        simulated = run_fan_chart_simulation(
            current_price=float(current_price_raw),
            predicted_return=float(live_data.get("predicted_return", 0.0) or 0.0),
            predicted_vol=float(live_data.get("predicted_volatility", 0.0) or 0.0),
            vol_multiplier=float(vol_multiplier),
            horizon=horizon,
        )
        if simulated is not None and not simulated.empty:
            fan_frame = simulated.sort_values("day")

    if fan_frame is None:
        mc_data = load_monte_carlo_forward()
        if mc_data is None:
            st.info("Monte Carlo data not available. Run Module 4 to generate it.")
            return

        base_frame = mc_data[mc_data.get("model_horizon") == horizon].copy()
        if base_frame.empty:
            st.info(f"Monte Carlo projection data not available for {horizon.upper()}.")
            return
        fan_horizon = int(base_frame["simulation_horizon"].max())
        fan_frame = base_frame[base_frame["simulation_horizon"] == fan_horizon].sort_values("day")
        if current_price_raw is None:
            st.info("Live price unavailable. Showing precomputed Monte Carlo projection.")

    if vol_multiplier != 1.0:
        st.caption(f"VOLATILITY STRESS: {vol_multiplier:.1f}x BASE")
    else:
        st.caption("BASE CASE VOLATILITY")

    fig = go.Figure()
    days = fan_frame["day"]

    for upper, lower, fill_color, name in [
        ("p95_price", "p5_price", "rgba(0, 200, 83, 0.08)", "5TH–95TH PERCENTILE"),
        ("p90_price", "p10_price", "rgba(0, 200, 83, 0.15)", "10TH–90TH PERCENTILE"),
        ("p75_price", "p25_price", "rgba(0, 200, 83, 0.25)", "25TH–75TH PERCENTILE"),
    ]:
        fig.add_trace(go.Scatter(x=days, y=fan_frame[upper], mode="lines", line={"width": 0}, showlegend=False))
        fig.add_trace(
            go.Scatter(
                x=days,
                y=fan_frame[lower],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=fill_color,
                name=name,
            )
        )

    fig.add_trace(
        go.Scatter(
            x=days,
            y=fan_frame["median_price"],
            mode="lines",
            line={"color": COLORS["green"], "width": 2},
            name="MEDIAN",
        )
    )

    current_price = float(current_price_raw if current_price_raw is not None else fan_frame["median_price"].iloc[0])
    fig.add_hline(
        y=current_price,
        line_dash="dash",
        line_color=COLORS["muted"],
        annotation_text=f"CURRENT: ${current_price:.2f}",
        annotation_position="bottom right",
        annotation_font_color=COLORS["muted"],
    )

    apply_chart_layout(
        fig,
        xaxis={"title": "TRADING DAYS FORWARD", "gridcolor": COLORS["border"], "zeroline": False},
        yaxis={"title": "PRICE ($)", "gridcolor": COLORS["border"], "zeroline": False, "tickprefix": "$"},
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)