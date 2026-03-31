"""Tests for the EIA collector."""

from __future__ import annotations

from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from module1_data_ingestion.collectors.eia_collector import EIACollector


def _response_with_payload(payload: dict) -> Mock:
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = payload
    return response


def test_correct_url_construction_for_series() -> None:
    session = Mock()
    session.get.return_value = _response_with_payload({"response": {"data": []}})
    collector = EIACollector("key", "https://api.eia.gov/v2/", 0.0, session=session)

    collector.fetch("wti_spot", "2024-01-01", "2024-01-31")

    call = session.get.call_args
    assert call.args[0] == "https://api.eia.gov/v2/petroleum/pri/spt/data/"
    assert call.kwargs["params"]["facets[series][]"] == "RWTC"


def test_successful_response_parsing_returns_dataframe() -> None:
    payload = {
        "response": {
            "data": [
                {"period": "2024-01-02", "value": "70.5"},
                {"period": "2024-01-03", "value": "71.0"},
            ]
        }
    }
    session = Mock()
    session.get.return_value = _response_with_payload(payload)
    collector = EIACollector("key", "https://api.eia.gov/v2/", 0.0, session=session)

    frame = collector.fetch("wti_spot", "2024-01-01", "2024-01-31")

    assert list(frame.columns) == ["date", "value", "series_key", "source"]
    assert frame["value"].tolist() == [70.5, 71.0]
    assert frame["series_key"].unique().tolist() == ["wti_spot"]


def test_empty_api_response_returns_empty_dataframe(caplog: pytest.LogCaptureFixture) -> None:
    session = Mock()
    session.get.return_value = _response_with_payload({"response": {"data": []}})
    collector = EIACollector("key", "https://api.eia.gov/v2/", 0.0, session=session)

    frame = collector.fetch("wti_spot", "2024-01-01", "2024-01-31")

    assert frame.empty


def test_api_error_is_caught_and_logged() -> None:
    session = Mock()
    session.get.side_effect = requests.HTTPError("500 Server Error")
    collector = EIACollector("key", "https://api.eia.gov/v2/", 0.0, session=session)

    frame = collector.fetch("wti_spot", "2024-01-01", "2024-01-31")

    assert frame.empty
    assert collector.last_error is not None
    assert "500 Server Error" in collector.last_error


def test_missing_api_key_raises_meaningful_error() -> None:
    with pytest.raises(ValueError, match="EIA API key is missing"):
        EIACollector("", "https://api.eia.gov/v2/", 0.0)


def test_date_parameters_are_formatted_correctly() -> None:
    session = Mock()
    session.get.return_value = _response_with_payload({"response": {"data": []}})
    collector = EIACollector("key", "https://api.eia.gov/v2/", 0.0, session=session)

    collector.fetch("brent_spot", "2024-01-01", "2024-01-31")

    params = session.get.call_args.kwargs["params"]
    assert params["start"] == "2024-01-01"
    assert params["end"] == "2024-01-31"


def test_dot_and_null_values_are_handled() -> None:
    payload = {
        "response": {
            "data": [
                {"period": "2024-01-02", "value": "."},
                {"period": "2024-01-03", "value": None},
            ]
        }
    }
    session = Mock()
    session.get.return_value = _response_with_payload(payload)
    collector = EIACollector("key", "https://api.eia.gov/v2/", 0.0, session=session)

    frame = collector.fetch("wti_spot", "2024-01-01", "2024-01-31")

    assert pd.isna(frame.loc[0, "value"])
    assert pd.isna(frame.loc[1, "value"])
