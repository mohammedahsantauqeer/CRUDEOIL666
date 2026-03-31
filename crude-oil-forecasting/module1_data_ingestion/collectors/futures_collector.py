"""Collector for Yahoo Finance market data."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
import yfinance as yf

from module1_data_ingestion.utils.logger import get_logger


class FuturesCollector:
    """Fetch futures and market proxy series using yfinance."""

    def __init__(self, tickers: dict[str, str]) -> None:
        self.tickers = tickers
        self.logger = get_logger("collectors.futures")
        self.last_error: str | None = None

    def _normalize_frame(self, frame: pd.DataFrame, series_key: str) -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "series_key", "source"])
        normalized = frame.copy()
        if isinstance(normalized.columns, pd.MultiIndex):
            normalized.columns = [
                str(column[0]).lower() if str(column[0]).lower() != "price" else str(column[1]).lower()
                for column in normalized.columns.to_flat_index()
            ]
        else:
            normalized.columns = [str(column).lower() for column in normalized.columns]
        normalized = normalized.reset_index().rename(columns=str.lower)
        if "date" not in normalized.columns:
            normalized = normalized.rename(columns={normalized.columns[0]: "date"})
        normalized["date"] = pd.to_datetime(normalized["date"]).dt.strftime("%Y-%m-%d")
        normalized["series_key"] = series_key
        normalized["source"] = "yfinance"
        if "volume" not in normalized.columns:
            normalized["volume"] = pd.NA
        return normalized[["date", "open", "high", "low", "close", "volume", "series_key", "source"]]

    def fetch(self, series_key: str, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Fetch a single Yahoo Finance ticker over a date range."""
        self.last_error = None
        self.logger.info("Fetching Yahoo Finance ticker %s (%s)", series_key, ticker)
        end_exclusive = (pd.Timestamp(end_date) + timedelta(days=1)).strftime("%Y-%m-%d")
        try:
            frame = yf.download(
                ticker,
                start=start_date,
                end=end_exclusive,
                auto_adjust=True,
                progress=False,
            )
        except Exception as error:  # pragma: no cover - yfinance raises heterogeneous exceptions
            self.last_error = str(error)
            self.logger.error("Failed to fetch Yahoo Finance ticker %s: %s", ticker, error)
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "series_key", "source"])

        if frame.empty:
            self.logger.warning("Yahoo Finance ticker %s returned no data", ticker)
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "series_key", "source"])
        return self._normalize_frame(frame, series_key)

    def fetch_all(self, start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
        """Fetch all configured tickers and return a dictionary of normalized DataFrames."""
        return {
            series_key: self.fetch(series_key, ticker, start_date, end_date)
            for series_key, ticker in self.tickers.items()
        }
