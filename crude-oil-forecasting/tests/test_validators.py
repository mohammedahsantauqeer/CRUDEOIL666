"""Tests for validation helpers."""

from __future__ import annotations

import pandas as pd

from module1_data_ingestion.utils.validators import (
    ensure_columns,
    validate_iso_date,
    validate_price,
)


def test_price_validation_rejects_negative_values() -> None:
    assert not validate_price(-1.0)


def test_price_validation_rejects_unreasonable_values() -> None:
    assert not validate_price(0.5)
    assert not validate_price(501.0)


def test_date_validation_rejects_future_dates() -> None:
    assert not validate_iso_date("2999-01-01")


def test_date_validation_rejects_malformed_dates() -> None:
    assert not validate_iso_date("2024/01/01")
    assert not validate_iso_date("not-a-date")


def test_completeness_check_identifies_missing_columns() -> None:
    frame = pd.DataFrame({"date": ["2024-01-01"], "wti_spot": [70.0]})
    missing = ensure_columns(frame, ["date", "wti_spot", "brent_spot"])
    assert missing == ["brent_spot"]