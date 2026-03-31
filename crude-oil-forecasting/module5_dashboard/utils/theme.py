"""Styling helpers for the Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

COLORS: dict[str, str] = {
    "background": "#0a0e14",
    "panel": "#111820",
    "border": "#1e2a38",
    "text": "#c8cdd3",
    "muted": "#7a8694",
    "green": "#00c853",
    "red": "#ff1744",
    "amber": "#ffab00",
    "blue": "#2979ff",
    "garch": "#ffab00",
    "xgboost": "#00c853",
    "lstm": "#2979ff",
    "ensemble": "#c8cdd3",
}

CHART_LAYOUT: dict[str, Any] = {
    "template": "plotly_dark",
    "paper_bgcolor": COLORS["background"],
    "plot_bgcolor": COLORS["background"],
    "font": {"family": "monospace", "color": COLORS["text"]},
    "xaxis": {"gridcolor": COLORS["border"], "zeroline": False},
    "yaxis": {"gridcolor": COLORS["border"], "zeroline": False},
    "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "font": {"size": 10}},
    "margin": {"l": 60, "r": 20, "t": 40, "b": 60},
}


def inject_custom_css() -> str:
    """Inject terminal-style CSS overrides."""
    return """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 1.2rem;
        padding-left: 1.25rem;
        padding-right: 1.25rem;
        max-width: 100%;
    }

    html, body, [class*="css"], [data-testid="stAppViewContainer"], [data-testid="stMarkdownContainer"] {
        font-family: 'JetBrains Mono', 'Fira Code', 'Source Code Pro', 'Consolas', 'Monaco', monospace;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 400;
        color: #c8cdd3;
    }

    [data-testid="stMetricLabel"] {
        color: #7a8694;
        letter-spacing: 1px;
    }

    [data-testid="stMetricDelta"][data-delta-type="positive"] {
        color: #00c853;
    }

    [data-testid="stMetricDelta"][data-delta-type="negative"] {
        color: #ff1744;
    }

    [data-testid="stMetricDelta"][data-delta-type="off"] {
        color: #7a8694;
    }

    div[data-testid="metric-container"] {
        background-color: #111820;
        border: 1px solid #1e2a38;
        border-radius: 4px;
        padding: 12px 16px;
    }

    [data-testid="stDataFrame"] {
        font-family: monospace;
    }

    [data-testid="stDataFrame"] table {
        background-color: #111820;
    }

    [data-testid="stDataFrame"] th {
        background-color: #151f2b;
        color: #7a8694;
        text-transform: uppercase;
        letter-spacing: 1px;
        border-bottom: 1px solid #1e2a38;
    }

    [data-testid="stDataFrame"] td {
        border-bottom: 1px solid #1e2a38;
        color: #c8cdd3;
    }

    h1, h2, h3 {
        text-transform: uppercase;
        letter-spacing: 2px;
        font-weight: 400;
        color: #7a8694;
    }

    hr {
        border: none;
        border-top: 1px solid #00c853;
        opacity: 0.3;
        margin: 1.75rem 0;
    }

    [data-testid="stSidebar"] {
        background-color: #0d1117;
        border-right: 1px solid #1e2a38;
    }

    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] p {
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #7a8694;
    }

    input, select, .stSelectbox > div > div, .stMultiSelect > div > div {
        border-radius: 2px !important;
    }

    .stTabs [data-baseweb="tab"] {
        font-family: monospace;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .stTabs [aria-selected="true"] {
        border-bottom-color: #00c853;
    }
    </style>
    """


def apply_chart_layout(fig: go.Figure, **overrides: Any) -> go.Figure:
    """Apply a consistent terminal-style layout to a Plotly figure."""
    layout = {**CHART_LAYOUT, **overrides}
    fig.update_layout(**layout)
    return fig