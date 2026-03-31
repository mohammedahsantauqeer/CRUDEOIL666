"""Helpers for deciding when to refresh the live forecast."""

from __future__ import annotations

import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any


def _latest_valid_market_day(today: date) -> date:
    latest_valid = today
    while latest_valid.weekday() >= 5:
        latest_valid -= timedelta(days=1)
    return latest_valid


def needs_refresh(live_data: dict[str, Any] | None, horizon: str) -> bool:
    """Check if the live prediction is missing, stale, or for the wrong horizon."""
    if live_data is None:
        return True
    if live_data.get("horizon") != horizon:
        return True
    pred_date = live_data.get("date")
    if pred_date is None:
        return True
    try:
        prediction_day = datetime.strptime(str(pred_date), "%Y-%m-%d").date()
    except ValueError:
        return True
    latest_valid = _latest_valid_market_day(date.today())
    return prediction_day < latest_valid


def refresh_live_prediction(horizon: str) -> dict[str, Any] | None:
    """Regenerate the live prediction by calling Module 4's public API."""
    try:
        project_root = Path(__file__).resolve().parents[2]
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        from module4_risk.live_prediction import generate_live_prediction

        return generate_live_prediction(horizon=horizon)
    except Exception:
        return None