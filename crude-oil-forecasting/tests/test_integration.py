"""Integration tests for the full ingestion orchestration."""

from __future__ import annotations

import pandas as pd
import pytest

from module1_data_ingestion.run_ingestion import run_ingestion
from module1_data_ingestion.storage.database import DatabaseManager


class FakeEIACollector:
    SERIES_MAP = {
        "wti_spot": None,
        "brent_spot": None,
        "crude_stocks_total": None,
        "cushing_stocks": None,
        "refinery_utilization": None,
        "crude_production_weekly": None,
        "crude_production": None,
        "crude_imports": None,
        "crude_exports": None,
    }

    def __init__(self, *args, **kwargs) -> None:
        self.last_error = None

    def fetch(self, series_key: str, start_date: str, end_date: str) -> pd.DataFrame:
        mappings = {
            "wti_spot": [("2024-01-02", 70.0)],
            "brent_spot": [("2024-01-02", 75.0)],
            "crude_stocks_total": [("2024-01-05", 430000.0)],
            "cushing_stocks": [("2024-01-05", 28000.0)],
            "refinery_utilization": [("2024-01-05", 91.2)],
            "crude_production_weekly": [("2024-01-05", 13200.0)],
            "crude_production": [("2024-01-01", 13150.0)],
            "crude_imports": [("2024-01-01", 200000.0)],
            "crude_exports": [("2024-01-01", 150000.0)],
        }
        rows = mappings[series_key]
        return pd.DataFrame(rows, columns=["date", "value"]).assign(series_key=series_key, source="eia")


class FakeFuturesCollector:
    def __init__(self, *args, **kwargs) -> None:
        self.last_error = None

    def fetch(self, series_key: str, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date": ["2024-01-02"],
                "open": [70.0],
                "high": [72.0],
                "low": [69.0],
                "close": [71.0 if series_key == "wti_futures" else 76.0],
                "volume": [1000.0],
                "series_key": [series_key],
                "source": ["yfinance"],
            }
        )


class FakeMacroCollector:
    SERIES_MAP = {
        "fed_funds_rate": "FEDFUNDS",
        "dgs10": "DGS10",
        "cpi": "CPIAUCSL",
        "trade_weighted_usd_index": "DTWEXBGS",
    }

    def __init__(self, *args, **kwargs) -> None:
        self.last_error = None

    def fetch(self, series_key: str, start_date: str, end_date: str) -> pd.DataFrame:
        value_map = {
            "fed_funds_rate": 5.33,
            "cpi": 312.2,
            "dgs10": 4.08,
            "trade_weighted_usd_index": 101.2,
        }
        return pd.DataFrame(
            {
                "date": ["2024-01-01" if series_key in {"fed_funds_rate", "cpi"} else "2024-01-02"],
                "value": [value_map[series_key]],
                "series_key": [series_key],
                "source": ["fred"],
            }
        )


def test_full_pipeline_run_populates_tables_and_is_idempotent(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    db_path = tmp_path / "integration.db"
    monkeypatch.setattr(
        "module1_data_ingestion.run_ingestion.load_settings",
        lambda: {
            "data": {"start_date": "2024-01-01", "end_date": "2024-01-31"},
            "database": {"path": str(db_path)},
            "eia": {"base_url": "https://api.eia.gov/v2/", "request_delay_seconds": 0.0},
            "fred": {"base_url": "https://api.stlouisfed.org/fred/series/observations", "request_delay_seconds": 0.0},
            "yfinance": {
                "tickers": {
                    "wti_futures": "CL=F",
                    "brent_futures": "BZ=F",
                    "ovx": "^OVX",
                    "vix": "^VIX",
                    "sp500": "^GSPC",
                    "usd_index": "DX-Y.NYB",
                }
            },
            "logging": {"level": "INFO", "file": str(tmp_path / "integration.log")},
        },
    )
    monkeypatch.setattr("module1_data_ingestion.run_ingestion.EIACollector", FakeEIACollector)
    monkeypatch.setattr("module1_data_ingestion.run_ingestion.FuturesCollector", FakeFuturesCollector)
    monkeypatch.setattr("module1_data_ingestion.run_ingestion.MacroCollector", FakeMacroCollector)
    monkeypatch.setenv("EIA_API_KEY", "eia-key")
    monkeypatch.setenv("FRED_API_KEY", "fred-key")

    first_summary = run_ingestion()
    second_summary = run_ingestion()

    with DatabaseManager(str(db_path)) as database:
        daily_count = database.fetch_one("SELECT COUNT(*) AS count FROM daily_prices")["count"]
        weekly_count = database.fetch_one("SELECT COUNT(*) AS count FROM weekly_petroleum")["count"]
        monthly_count = database.fetch_one("SELECT COUNT(*) AS count FROM monthly_fundamentals")["count"]
        treasury_count = database.fetch_one("SELECT COUNT(*) AS count FROM treasury_yields")["count"]
        log_count = database.fetch_one("SELECT COUNT(*) AS count FROM ingestion_log")["count"]
        weekly_production_count = database.fetch_one(
            "SELECT COUNT(crude_production_weekly) AS count FROM weekly_petroleum"
        )["count"]

    assert first_summary["tables"]["daily_prices"]["net_new_rows"] >= 1
    assert daily_count == 1
    assert weekly_count == 1
    assert monthly_count == 1
    assert treasury_count == 1
    assert weekly_production_count == 1
    assert log_count == 38
    assert second_summary["tables"]["daily_prices"]["net_new_rows"] == 0
    assert second_summary["tables"]["weekly_petroleum"]["net_new_rows"] == 0
