"""System status footer component."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from module5_dashboard.utils.data_loader import load_features, load_predictions, load_rolling_metrics


def render_data_coverage() -> None:
    """Render overall system coverage and artifact counts."""
    st.markdown("### SYSTEM STATUS")
    features = load_features()
    preds = load_predictions("1d")
    rolling = load_rolling_metrics("1d")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if features is not None and "date" in features.columns and not features.empty:
            start = pd.to_datetime(features["date"]).min().date()
            end = pd.to_datetime(features["date"]).max().date()
            st.metric("DATA RANGE", f"{start} — {end}")
        else:
            st.metric("DATA RANGE", "N/A")

    with col2:
        st.metric("FEATURE ROWS", f"{len(features):,}" if features is not None else "N/A")

    with col3:
        ensemble = preds.get("ensemble") if preds else None
        st.metric("TEST PREDICTIONS", f"{len(ensemble):,}" if ensemble is not None else "N/A")

    with col4:
        if rolling is not None and "fold" in rolling.columns:
            st.metric("ROLLING FOLDS", f"{rolling['fold'].nunique()}")
        else:
            st.metric("ROLLING FOLDS", "N/A")

    st.caption("SOURCES: EIA, FRED, YAHOO FINANCE, CBOE  //  MODELS: GARCH, XGBOOST, LSTM, ENSEMBLE")