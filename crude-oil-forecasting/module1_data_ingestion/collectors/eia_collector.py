"""Collector for EIA API v2 petroleum series."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import pandas as pd
import requests

from module1_data_ingestion.utils.logger import get_logger
from module1_data_ingestion.utils.rate_limiter import RateLimiter


@dataclass(frozen=True)
class EIASeriesConfig:
    """Static configuration for an individual EIA series."""

    endpoint: str
    frequency: str
    facets: dict[str, str]


class EIACollector:
    """Fetch crude oil market and petroleum fundamentals from the EIA API."""

    SERIES_MAP: dict[str, EIASeriesConfig] = {
        "wti_spot": EIASeriesConfig(
            endpoint="petroleum/pri/spt/data/",
            frequency="daily",
            facets={"series": "RWTC"},
        ),
        "brent_spot": EIASeriesConfig(
            endpoint="petroleum/pri/spt/data/",
            frequency="daily",
            facets={"series": "RBRTE"},
        ),
        "crude_stocks_total": EIASeriesConfig(
            endpoint="petroleum/stoc/wstk/data/",
            frequency="weekly",
            facets={"series": "WCESTUS1"},
        ),
        "cushing_stocks": EIASeriesConfig(
            endpoint="petroleum/stoc/wstk/data/",
            frequency="weekly",
            facets={"series": "W_EPC0_SAX_YCUOK_MBBL"},
        ),
        "crude_production": EIASeriesConfig(
            endpoint="petroleum/crd/crpdn/data/",
            frequency="monthly",
            facets={"series": "MCRFPUS2"},
        ),
        "crude_production_weekly": EIASeriesConfig(
            endpoint="petroleum/sum/sndw/data/",
            frequency="weekly",
            facets={"series": "WCRFPUS2"},
        ),
        "refinery_utilization": EIASeriesConfig(
            endpoint="petroleum/pnp/wiup/data/",
            frequency="weekly",
            facets={"series": "WPULEUS3"},
        ),
        "crude_imports": EIASeriesConfig(
            endpoint="petroleum/move/imp/data/",
            frequency="monthly",
            facets={"series": "MCRIMUS1"},
        ),
        "crude_exports": EIASeriesConfig(
            endpoint="petroleum/move/exp/data/",
            frequency="monthly",
            facets={"series": "MCREXUS1"},
        ),
    }

    def __init__(
        self,
        api_key: str,
        base_url: str,
        request_delay_seconds: float,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("EIA API key is missing. Populate EIA_API_KEY in .env.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/") + "/"
        self.session = session or requests.Session()
        self.rate_limiter = RateLimiter(request_delay_seconds)
        self.logger = get_logger("collectors.eia")
        self.last_error: str | None = None

    def _build_params(
        self,
        series_key: str,
        start_date: str,
        end_date: str,
        offset: int = 0,
        length: int = 5000,
    ) -> dict[str, Any]:
        config = self.SERIES_MAP[series_key]
        params: dict[str, Any] = {
            "api_key": self.api_key,
            "frequency": config.frequency,
            "data[0]": "value",
            "start": start_date,
            "end": end_date,
            "offset": offset,
            "length": length,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
        }
        for facet_name, facet_value in config.facets.items():
            params[f"facets[{facet_name}][]"] = facet_value
        return params

    def _build_url(self, series_key: str) -> str:
        return f"{self.base_url}{self.SERIES_MAP[series_key].endpoint}"

    def _year_chunks(self, start_date: str, end_date: str) -> list[tuple[str, str]]:
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        chunks: list[tuple[str, str]] = []
        current = start
        while current <= end:
            chunk_end = min(current + pd.offsets.QuarterEnd(0), end)
            if chunk_end < current:
                chunk_end = min(current + pd.DateOffset(months=3) - pd.Timedelta(days=1), end)
            chunks.append((current.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")))
            current = chunk_end + pd.Timedelta(days=1)
        return chunks

    def _normalize_period(self, raw_period: str, frequency: str) -> str | None:
        if not raw_period:
            return None
        normalized = raw_period
        if frequency == "monthly" and len(raw_period) == 7:
            normalized = f"{raw_period}-01"
        elif frequency == "monthly" and len(raw_period) == 4:
            normalized = f"{raw_period}-01-01"
        timestamp = pd.to_datetime(normalized, errors="coerce")
        if pd.isna(timestamp):
            return None
        return timestamp.strftime("%Y-%m-%d")

    def _parse_records(self, records: list[dict[str, Any]], series_key: str) -> pd.DataFrame:
        config = self.SERIES_MAP[series_key]
        parsed_rows: list[dict[str, Any]] = []
        for record in records:
            normalized_date = self._normalize_period(str(record.get("period", "")), config.frequency)
            if normalized_date is None:
                continue
            raw_value = record.get("value")
            if raw_value in {None, ".", ""}:
                value = pd.NA
            else:
                value = float(raw_value)
            parsed_rows.append(
                {
                    "date": normalized_date,
                    "value": value,
                    "series_key": series_key,
                    "source": "eia",
                }
            )
        return pd.DataFrame(parsed_rows, columns=["date", "value", "series_key", "source"])

    def fetch(self, series_key: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Fetch a single EIA series over a date range and return a normalized DataFrame."""
        if series_key not in self.SERIES_MAP:
            raise KeyError(f"Unsupported EIA series key: {series_key}")

        self.last_error = None
        frames: list[pd.DataFrame] = []
        chunk_errors: list[str] = []
        url = self._build_url(series_key)
        self.logger.info("Fetching EIA series %s from %s to %s", series_key, start_date, end_date)

        for chunk_start, chunk_end in self._year_chunks(start_date, end_date):
            chunk_loaded = False
            last_error: Exception | None = None
            for attempt in range(1, 4):
                try:
                    self.rate_limiter.wait()
                    response = self.session.get(
                        url,
                        params=self._build_params(series_key, chunk_start, chunk_end),
                        timeout=30,
                    )
                    response.raise_for_status()
                    payload = response.json()
                    records = payload.get("response", {}).get("data", [])
                    if not records:
                        self.logger.warning(
                            "EIA series %s returned no data for %s to %s",
                            series_key,
                            chunk_start,
                            chunk_end,
                        )
                    else:
                        frames.append(self._parse_records(records, series_key))
                    chunk_loaded = True
                    break
                except (requests.RequestException, ValueError, TypeError) as error:
                    last_error = error
                    if attempt == 3:
                        break
                    self.logger.warning(
                        "Retrying EIA series %s chunk %s to %s after attempt %s/3 error: %s",
                        series_key,
                        chunk_start,
                        chunk_end,
                        attempt,
                        error,
                    )
                    time.sleep(float(attempt * 2))
            if not chunk_loaded:
                error_message = str(last_error) if last_error is not None else "unknown EIA fetch error"
                chunk_errors.append(f"{chunk_start} to {chunk_end}: {error_message}")
                self.logger.error("Skipping failed EIA chunk for %s: %s", series_key, chunk_errors[-1])

        if not frames:
            if chunk_errors:
                self.last_error = "; ".join(chunk_errors[:3])
            return pd.DataFrame(columns=["date", "value", "series_key", "source"])

        combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date", "series_key"])
        if chunk_errors:
            self.last_error = "; ".join(chunk_errors[:3])
        return combined.sort_values("date").reset_index(drop=True)

    def fetch_all(self, start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
        """Fetch all configured EIA series and return them keyed by logical series name."""
        return {series_key: self.fetch(series_key, start_date, end_date) for series_key in self.SERIES_MAP}
