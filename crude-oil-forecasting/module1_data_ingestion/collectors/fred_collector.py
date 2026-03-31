"""Collector for the FRED API."""

from __future__ import annotations

from typing import Any

import pandas as pd
import requests

from module1_data_ingestion.utils.logger import get_logger
from module1_data_ingestion.utils.rate_limiter import RateLimiter


class FredCollector:
    """Fetch macroeconomic series from FRED."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        request_delay_seconds: float,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("FRED API key is missing. Populate FRED_API_KEY in .env.")
        self.api_key = api_key
        normalized_base_url = base_url.rstrip("/")
        if normalized_base_url.endswith("/series/observations") and "/fred/" not in normalized_base_url:
            normalized_base_url = normalized_base_url.replace(
                "https://api.stlouisfed.org/series/observations",
                "https://api.stlouisfed.org/fred/series/observations",
            )
        self.base_url = normalized_base_url
        self.session = session or requests.Session()
        self.rate_limiter = RateLimiter(request_delay_seconds)
        self.logger = get_logger("collectors.fred")
        self.last_error: str | None = None

    def _build_params(self, series_id: str, start_date: str, end_date: str) -> dict[str, str]:
        return {
            "api_key": self.api_key,
            "series_id": series_id,
            "file_type": "json",
            "observation_start": start_date,
            "observation_end": end_date,
        }

    def _parse_observations(self, observations: list[dict[str, Any]], series_id: str) -> pd.DataFrame:
        rows = []
        for observation in observations:
            raw_value = observation.get("value")
            if raw_value in {None, ".", ""}:
                value = pd.NA
            else:
                value = float(raw_value)
            rows.append(
                {
                    "date": observation["date"],
                    "value": value,
                    "series_id": series_id,
                    "source": "fred",
                }
            )
        return pd.DataFrame(rows, columns=["date", "value", "series_id", "source"])

    def fetch(self, series_id: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Fetch a FRED series and return a normalized DataFrame."""
        self.last_error = None
        self.logger.info("Fetching FRED series %s", series_id)
        try:
            self.rate_limiter.wait()
            response = self.session.get(
                self.base_url,
                params=self._build_params(series_id, start_date, end_date),
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()
            observations = payload.get("observations", [])
            if not observations:
                self.logger.warning("FRED series %s returned no observations", series_id)
                return pd.DataFrame(columns=["date", "value", "series_id", "source"])
            return self._parse_observations(observations, series_id)
        except (requests.RequestException, ValueError, TypeError) as error:
            self.last_error = str(error)
            self.logger.error("Failed to fetch FRED series %s: %s", series_id, error)
            return pd.DataFrame(columns=["date", "value", "series_id", "source"])

    def fetch_all(self, series_ids: list[str], start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
        """Fetch multiple FRED series into a dictionary keyed by series id."""
        return {series_id: self.fetch(series_id, start_date, end_date) for series_id in series_ids}
