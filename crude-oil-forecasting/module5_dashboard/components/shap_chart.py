"""SHAP importance visualization."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from module5_dashboard.utils.data_loader import load_shap_importance
from module5_dashboard.utils.theme import COLORS, apply_chart_layout

SUPPLY_CHAIN_FEATURES = {
    "inventory_change_wow",
    "cushing_change_wow",
    "days_of_supply",
    "refinery_utilization",
    "production_change_wow",
    "net_imports_change_mom",
}


def render_shap(horizon: str) -> None:
    """Render SHAP importance for the selected horizon."""
    st.markdown("### FEATURE IMPORTANCE — SHAP")
    shap_df = load_shap_importance(horizon)
    if shap_df is None:
        st.info("SHAP importance data not available.")
        return

    value_col = next((candidate for candidate in ["mean_shap_value", "importance", "mean_abs_shap", "shap_importance"] if candidate in shap_df.columns), None)
    feature_col = next((candidate for candidate in ["feature", "feature_name"] if candidate in shap_df.columns), None)
    if value_col is None or feature_col is None:
        st.info(f"SHAP schema not recognized. Available columns: {list(shap_df.columns)}")
        return

    top = shap_df.sort_values(value_col, ascending=False).head(15).sort_values(value_col, ascending=True)
    colors = [COLORS["green"] if feature in SUPPLY_CHAIN_FEATURES else COLORS["blue"] for feature in top[feature_col]]

    fig = go.Figure(
        go.Bar(
            x=top[value_col],
            y=top[feature_col],
            orientation="h",
            marker_color=colors,
        )
    )
    apply_chart_layout(
        fig,
        xaxis={"title": "MEAN |SHAP VALUE|", "gridcolor": COLORS["border"]},
        yaxis={"gridcolor": COLORS["border"]},
        height=460,
        margin={"l": 180, "r": 20, "t": 20, "b": 60},
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("GREEN = SUPPLY-CHAIN FEATURES  //  BLUE = MARKET AND MACRO FEATURES")