"""Model comparison and rolling metrics section."""

from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from module5_dashboard.utils.data_loader import load_model_comparison, load_rolling_metrics
from module5_dashboard.utils.theme import COLORS, apply_chart_layout

MODEL_COLOR_MAP = {
    "garch": COLORS["garch"],
    "xgboost": COLORS["xgboost"],
    "lstm": COLORS["lstm"],
    "ensemble": COLORS["ensemble"],
}
DISPLAY_TO_KEY = {"GARCH": "garch", "XGBoost": "xgboost", "LSTM": "lstm", "Ensemble": "ensemble"}


def _normalize_model_name(value: str) -> str:
    return str(value).strip().lower().replace(" ", "")


def _summary_table(comp: pd.DataFrame, selected_models: list[str]) -> pd.DataFrame:
    model_col = "Model" if "Model" in comp.columns else "model"
    filtered = comp[comp[model_col].astype(str).str.lower().isin([DISPLAY_TO_KEY[item] for item in selected_models])].copy()
    for column in ["RMSE", "MAE", "R2", "Directional_Accuracy", "Precision_Up", "Recall_Up", "Precision_Down", "Recall_Down"]:
        if column in filtered.columns:
            filtered[column] = filtered[column].map(lambda value: round(float(value), 4))
    return filtered


def render_rolling_chart(rolling_df: pd.DataFrame, selected_models: list[str], date_range: tuple[date, date], metric_label: str) -> None:
    """Render wide rolling metrics by model."""
    metric_map = {"RMSE": "rmse", "DIRECTIONAL ACCURACY": "dir_acc", "MAE": "mae", "R2": "r2"}
    metric_suffix = metric_map[metric_label]
    date_col = "end_date" if "end_date" in rolling_df.columns else ("date" if "date" in rolling_df.columns else None)
    filtered = rolling_df.copy()
    if date_col is not None:
        filtered[date_col] = pd.to_datetime(filtered[date_col], errors="coerce")
        mask = (filtered[date_col].dt.date >= date_range[0]) & (filtered[date_col].dt.date <= date_range[1])
        filtered = filtered[mask]
    x_axis = filtered[date_col] if date_col is not None else filtered.index

    fig = go.Figure()
    for display_name in selected_models:
        model_key = DISPLAY_TO_KEY[display_name]
        column = f"{model_key}_{metric_suffix}"
        if column not in filtered.columns:
            continue
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=filtered[column],
                mode="lines",
                name=display_name.upper(),
                line={"color": MODEL_COLOR_MAP.get(model_key, COLORS["text"]), "width": 1.8},
            )
        )

    if not fig.data:
        st.info(f"Rolling metric column for {metric_label} not available.")
        return

    y_title = "DIRECTIONAL ACCURACY" if metric_suffix == "dir_acc" else metric_label
    y_axis = {"title": y_title, "gridcolor": COLORS["border"]}
    if metric_suffix == "dir_acc":
        y_axis["tickformat"] = ".0%"
    apply_chart_layout(fig, xaxis={"title": "DATE", "gridcolor": COLORS["border"]}, yaxis=y_axis, height=420)
    st.plotly_chart(fig, use_container_width=True)


def render_model_performance(horizon: str, selected_models: list[str], date_range: tuple[date, date]) -> None:
    """Render model summary and rolling-performance sections."""
    st.markdown("### MODEL PERFORMANCE")
    tab1, tab2 = st.tabs(["SUMMARY", "ROLLING PERFORMANCE"])

    with tab1:
        comp = load_model_comparison(horizon)
        if comp is None:
            st.info("Model comparison data not available.")
        else:
            filtered = _summary_table(comp, selected_models)
            st.dataframe(filtered, use_container_width=True, hide_index=True)

    with tab2:
        rolling = load_rolling_metrics(horizon)
        if rolling is None:
            st.info("Rolling metrics not available.")
        else:
            metric_label = st.selectbox("ROLLING METRIC", ["RMSE", "DIRECTIONAL ACCURACY", "MAE", "R2"], index=0, key=f"rolling_metric_{horizon}")
            render_rolling_chart(rolling, selected_models, date_range, metric_label)