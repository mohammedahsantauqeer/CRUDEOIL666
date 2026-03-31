"""Live forecast summary cards."""

from __future__ import annotations

import streamlit as st


def render_hero(live_data: dict | None, horizon: str, position_size: int) -> None:
    """Render the current forecast hero section."""
    st.markdown("### CURRENT FORECAST")
    if live_data is None:
        st.info("No forecast data available. Run Module 4 with live prediction output enabled.")
        return

    forecast_date = live_data.get("date", "N/A")
    forecast_horizon = str(live_data.get("horizon", horizon)).upper()
    st.caption(f"AS OF {forecast_date}  //  {forecast_horizon} HORIZON")

    current_price = live_data.get("current_price")
    predicted_return = float(live_data.get("predicted_return", 0.0) or 0.0)
    price_target = live_data.get("price_target")
    var_95_pct = float(live_data.get("var_95_pct", 0.0) or 0.0)
    es_95_pct = float(live_data.get("es_95_pct", 0.0) or 0.0)
    prob_up = float(live_data.get("prob_positive", 0.0) or 0.0)
    confidence = float(live_data.get("confidence_score", 0.0) or 0.0)
    signal = str(live_data.get("signal_quality", "N/A"))
    agree = bool(live_data.get("models_agree_direction", False))

    var_dollar = abs(var_95_pct) * position_size
    es_dollar = abs(es_95_pct) * position_size

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("WTI SPOT", f"${current_price:.2f}" if current_price is not None else "N/A")
        st.metric(
            "PREDICTED RETURN",
            f"{predicted_return:+.4%}",
            delta="UP" if predicted_return > 0 else "DOWN",
            delta_color="normal" if predicted_return > 0 else "inverse",
        )
        st.metric("PRICE TARGET", f"${price_target:.2f}" if price_target is not None else "N/A")

    with col2:
        st.metric("VALUE AT RISK (95%)", f"${var_dollar:,.0f}")
        st.metric("EXPECTED SHORTFALL (95%)", f"${es_dollar:,.0f}")
        st.metric("P(POSITIVE RETURN)", f"{prob_up:.1%}")

    with col3:
        st.metric("CONFIDENCE SCORE", f"{confidence:.4f}")
        st.metric(
            "SIGNAL",
            signal,
            delta="ACTIVE" if signal == "ACT" else "INACTIVE",
            delta_color="normal" if signal == "ACT" else "off",
        )
        st.metric(
            "MODEL AGREEMENT",
            "AGREE" if agree else "DISAGREE",
            delta="ALIGNED" if agree else "DIVERGENT",
            delta_color="normal" if agree else "inverse",
        )

    low = live_data.get("price_95_low")
    high = live_data.get("price_95_high")
    if current_price is not None and low is not None and high is not None:
        st.caption(f"95% PRICE RANGE: ${low:.2f} — ${high:.2f}  //  POSITION SIZE: ${position_size:,.0f}")