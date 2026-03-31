"""Main Streamlit application for Module 5 dashboard."""

from __future__ import annotations

import os
import sys
from datetime import date, timedelta

import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from module5_dashboard.components.data_coverage import render_data_coverage
from module5_dashboard.components.fan_chart import render_fan_chart
from module5_dashboard.components.hero_card import render_hero
from module5_dashboard.components.model_performance import render_model_performance
from module5_dashboard.components.risk_panel import render_risk_panel
from module5_dashboard.components.shap_chart import render_shap
from module5_dashboard.components.strategy import render_strategy
from module5_dashboard.utils.data_loader import load_features, load_live_prediction
from module5_dashboard.utils.live_refresh import needs_refresh, refresh_live_prediction
from module5_dashboard.utils.theme import inject_custom_css


def _safe_date_range() -> tuple[date, date]:
    features = load_features()
    if features is not None and "date" in features.columns and not features.empty:
        min_date = features["date"].min().date()
        max_date = features["date"].max().date()
        return min_date, max_date
    fallback_end = date.today()
    return fallback_end - timedelta(days=365), fallback_end


def main() -> None:
    """Run the Streamlit dashboard."""
    st.set_page_config(
        page_title="Crude Oil Forecasting & Risk Analytics",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(inject_custom_css(), unsafe_allow_html=True)
    st.markdown("## CRUDE OIL FORECASTING & RISK ANALYTICS")

    min_date, max_date = _safe_date_range()
    with st.sidebar:
        st.markdown("### CONTROLS")
        horizon = st.radio(
            "FORECAST HORIZON",
            options=["1d", "5d"],
            index=1,
            format_func=lambda value: "1-DAY" if value == "1d" else "5-DAY",
        )
        st.markdown("---")
        position_size = st.number_input(
            "POSITION SIZE ($)",
            min_value=10_000,
            max_value=10_000_000,
            value=100_000,
            step=10_000,
            format="%d",
        )
        st.markdown("---")
        vol_multiplier = st.select_slider(
            "VOLATILITY STRESS TEST",
            options=[0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0],
            value=1.0,
            format_func=lambda value: f"{value:.1f}x (BASE)" if value == 1.0 else f"{value:.1f}x",
        )
        st.markdown("---")
        selected_models = st.multiselect(
            "MODELS",
            options=["GARCH", "XGBoost", "LSTM", "Ensemble"],
            default=["GARCH", "XGBoost", "LSTM", "Ensemble"],
        )
        st.markdown("---")
        date_range = st.slider("BACKTEST DATE RANGE", min_value=min_date, max_value=max_date, value=(min_date, max_date))

    live_data = load_live_prediction()
    stale_or_wrong_horizon = needs_refresh(live_data, horizon)
    if stale_or_wrong_horizon:
        with st.spinner("Refreshing forecast..."):
            fresh = refresh_live_prediction(horizon)
            if fresh is not None:
                live_data = fresh
            elif live_data is not None:
                st.warning(f"Live refresh unavailable. Showing forecast from {live_data.get('date', 'unknown')}.")
            else:
                st.warning("Live refresh unavailable. Existing forecast file not found.")

    render_hero(live_data, horizon, position_size)
    st.markdown("---")
    render_fan_chart(live_data, horizon, vol_multiplier)
    st.markdown("---")
    render_risk_panel(horizon, position_size)
    st.markdown("---")
    render_model_performance(horizon, selected_models or ["GARCH", "XGBoost", "LSTM", "Ensemble"], date_range)
    st.markdown("---")
    render_shap(horizon)
    st.markdown("---")
    render_strategy(horizon, date_range)
    st.markdown("---")
    render_data_coverage()


if __name__ == "__main__":
    main()