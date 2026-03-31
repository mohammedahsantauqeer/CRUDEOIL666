"""Tests for the Yahoo Finance collector."""

from __future__ import annotations

import pandas as pd
import pytest

from module1_data_ingestion.collectors.futures_collector import FuturesCollector


def _market_frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "Open": [70.0, 71.0],
            "High": [72.0, 73.0],
            "Low": [69.0, 70.0],
            "Close": [71.0, 72.0],
            "Volume": [1000.0, 1200.0],
        },
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
    )
    frame.index.name = "Date"
    return frame


def _multiindex_market_frame() -> pd.DataFrame:
    columns = pd.MultiIndex.from_tuples(
        [
            ("Close", "CL=F"),
            ("High", "CL=F"),
            ("Low", "CL=F"),
            ("Open", "CL=F"),
            ("Volume", "CL=F"),
        ]
    )
    frame = pd.DataFrame(
        [[71.0, 72.0, 69.0, 70.0, 1000.0], [72.0, 73.0, 70.0, 71.0, 1200.0]],
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
        columns=columns,
    )
    frame.index.name = "Date"
    return frame


def test_yfinance_download_returns_expected_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "module1_data_ingestion.collectors.futures_collector.yf.download",
        lambda *args, **kwargs: _market_frame(),
    )
    collector = FuturesCollector({"wti_futures": "CL=F"})

    frame = collector.fetch("wti_futures", "CL=F", "2024-01-01", "2024-01-31")

    assert list(frame.columns) == ["date", "open", "high", "low", "close", "volume", "series_key", "source"]
    assert frame["close"].tolist() == [71.0, 72.0]


def test_empty_dataframe_response_is_handled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "module1_data_ingestion.collectors.futures_collector.yf.download",
        lambda *args, **kwargs: pd.DataFrame(),
    )
    collector = FuturesCollector({"ovx": "^OVX"})

    frame = collector.fetch("ovx", "^OVX", "2024-01-01", "2024-01-31")

    assert frame.empty


def test_multiple_tickers_are_fetched_separately(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "module1_data_ingestion.collectors.futures_collector.yf.download",
        lambda *args, **kwargs: _market_frame(),
    )
    collector = FuturesCollector({"wti_futures": "CL=F", "vix": "^VIX"})

    frames = collector.fetch_all("2024-01-01", "2024-01-31")

    assert set(frames) == {"wti_futures", "vix"}
    assert all(not frame.empty for frame in frames.values())


def test_date_range_is_respected(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, str] = {}

    def fake_download(*args, **kwargs):
        captured["start"] = kwargs["start"]
        captured["end"] = kwargs["end"]
        return _market_frame()

    monkeypatch.setattr("module1_data_ingestion.collectors.futures_collector.yf.download", fake_download)
    collector = FuturesCollector({"brent_futures": "BZ=F"})

    collector.fetch("brent_futures", "BZ=F", "2024-01-01", "2024-01-31")

    assert captured["start"] == "2024-01-01"
    assert captured["end"] == "2024-02-01"


def test_multiindex_yfinance_columns_are_flattened(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "module1_data_ingestion.collectors.futures_collector.yf.download",
        lambda *args, **kwargs: _multiindex_market_frame(),
    )
    collector = FuturesCollector({"wti_futures": "CL=F"})

    frame = collector.fetch("wti_futures", "CL=F", "2024-01-01", "2024-01-31")

    assert frame["close"].tolist() == [71.0, 72.0]
    assert frame["volume"].tolist() == [1000.0, 1200.0]
