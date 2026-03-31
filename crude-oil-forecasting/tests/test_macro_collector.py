"""Tests for the FRED-backed macro collector."""

from __future__ import annotations

from unittest.mock import Mock

import pandas as pd
import pytest

from module1_data_ingestion.collectors.macro_collector import MacroCollector


def _fred_response(observations: list[dict[str, str]]) -> Mock:
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"observations": observations}
    return response


def test_fred_api_url_construction_is_correct() -> None:
    session = Mock()
    session.get.return_value = _fred_response([{"date": "2024-01-01", "value": "5.33"}])
    collector = MacroCollector("fred-key", "https://api.stlouisfed.org/series/observations", 0.0, session=session)

    collector.fetch("fed_funds_rate", "2024-01-01", "2024-01-31")

    call = session.get.call_args
    assert call.args[0] == "https://api.stlouisfed.org/fred/series/observations"
    assert call.kwargs["params"]["series_id"] == "FEDFUNDS"
    assert call.kwargs["params"]["file_type"] == "json"


def test_dot_missing_value_is_converted_to_nan() -> None:
    session = Mock()
    session.get.return_value = _fred_response([{"date": "2024-01-01", "value": "."}])
    collector = MacroCollector("fred-key", "https://api.stlouisfed.org/series/observations", 0.0, session=session)

    frame = collector.fetch("dgs10", "2024-01-01", "2024-01-31")

    assert pd.isna(frame.loc[0, "value"])


def test_response_parsing_creates_expected_dataframe() -> None:
    session = Mock()
    session.get.return_value = _fred_response([{"date": "2024-01-01", "value": "101.3"}])
    collector = MacroCollector("fred-key", "https://api.stlouisfed.org/series/observations", 0.0, session=session)

    frame = collector.fetch("trade_weighted_usd_index", "2024-01-01", "2024-01-31")

    assert list(frame.columns) == ["date", "value", "series_key", "source"]
    assert frame.loc[0, "series_key"] == "trade_weighted_usd_index"


def test_multiple_series_are_fetched_independently() -> None:
    session = Mock()
    session.get.side_effect = [
        _fred_response([{"date": "2024-01-01", "value": "5.33"}]),
        _fred_response([{"date": "2024-01-01", "value": "312.2"}]),
        _fred_response([{"date": "2024-01-01", "value": "4.08"}]),
        _fred_response([{"date": "2024-01-01", "value": "101.2"}]),
    ]
    collector = MacroCollector("fred-key", "https://api.stlouisfed.org/series/observations", 0.0, session=session)

    frames = collector.fetch_all("2024-01-01", "2024-01-31")

    assert set(frames) == {"fed_funds_rate", "dgs10", "cpi", "trade_weighted_usd_index"}
    assert all(not frame.empty for frame in frames.values())
