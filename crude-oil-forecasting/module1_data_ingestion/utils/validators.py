"""Data validation helpers for ingestion pipelines."""

from __future__ import annotations

from datetime import date, datetime
from typing import Iterable

import pandas as pd


def validate_iso_date(value: str, allow_future: bool = False) -> bool:
    """Validate that a string is an ISO date and optionally not in the future."""
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return False
    if allow_future:
        return True
    return parsed <= date.today()


def validate_price(value: float | int | None, minimum: float = 1.0, maximum: float = 500.0) -> bool:
    """Validate that a price-like numeric value falls within reasonable bounds."""
    if value is None or pd.isna(value):
        return True
    return minimum <= float(value) <= maximum


def validate_non_negative(value: float | int | None) -> bool:
    """Validate that a numeric value is non-negative when present."""
    if value is None or pd.isna(value):
        return True
    return float(value) >= 0.0


def ensure_columns(frame: pd.DataFrame, expected_columns: Iterable[str]) -> list[str]:
    """Return a list of missing expected columns from a DataFrame."""
    expected = set(expected_columns)
    return sorted(expected.difference(frame.columns))
