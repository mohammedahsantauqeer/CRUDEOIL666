"""Collector facade for configured FRED macro series."""

from __future__ import annotations

import pandas as pd

from module1_data_ingestion.collectors.fred_collector import FredCollector


class MacroCollector:
    """Fetch configured macroeconomic series from FRED."""

    SERIES_MAP = {
        "fed_funds_rate": "FEDFUNDS",
        "dgs10": "DGS10",
        "cpi": "CPIAUCSL",
        "trade_weighted_usd_index": "DTWEXBGS",
    }

    def __init__(self, api_key: str, base_url: str, request_delay_seconds: float, session=None) -> None:
        self.fred = FredCollector(api_key, base_url, request_delay_seconds, session=session)
        self.last_error: str | None = None

    def fetch(self, series_key: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Fetch one configured macro series and rename its identifier column."""
        if series_key not in self.SERIES_MAP:
            raise KeyError(f"Unsupported macro series key: {series_key}")
        frame = self.fred.fetch(self.SERIES_MAP[series_key], start_date, end_date)
        self.last_error = self.fred.last_error
        if frame.empty:
            return pd.DataFrame(columns=["date", "value", "series_key", "source"])
        renamed = frame.rename(columns={"series_id": "series_key"}).copy()
        renamed["series_key"] = series_key
        return renamed[["date", "value", "series_key", "source"]]

    def fetch_all(self, start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
        """Fetch all configured macro series into a dictionary keyed by logical series name."""
        return {series_key: self.fetch(series_key, start_date, end_date) for series_key in self.SERIES_MAP}
