"""Gated live smoke tests for the real ingestion pipeline."""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

import pytest
from dotenv import dotenv_values

from module1_data_ingestion import PROJECT_ROOT
from module1_data_ingestion.run_ingestion import run_ingestion


def _has_live_credentials() -> bool:
    values = dotenv_values(PROJECT_ROOT / ".env")
    return bool(values.get("EIA_API_KEY")) and bool(values.get("FRED_API_KEY"))


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1" or not _has_live_credentials(),
    reason="Set RUN_LIVE_TESTS=1 and provide EIA/FRED API keys to run live smoke tests.",
)


@pytest.mark.live
def test_live_pipeline_smoke_and_idempotency(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    end_date = date.today() - timedelta(days=3)
    start_date = (end_date - timedelta(days=120)).replace(day=1)
    db_path = tmp_path / "live_smoke.db"
    credentials = dotenv_values(PROJECT_ROOT / ".env")

    monkeypatch.setenv("EIA_API_KEY", str(credentials["EIA_API_KEY"]))
    monkeypatch.setenv("FRED_API_KEY", str(credentials["FRED_API_KEY"]))

    monkeypatch.setattr(
        "module1_data_ingestion.run_ingestion.load_settings",
        lambda: {
            "data": {
                "start_date": start_date.strftime("%Y-%m-%d"),
                "end_date": end_date.strftime("%Y-%m-%d"),
            },
            "database": {"path": str(db_path)},
            "eia": {"base_url": "https://api.eia.gov/v2/", "request_delay_seconds": 1.0},
            "fred": {
                "base_url": "https://api.stlouisfed.org/fred/series/observations",
                "request_delay_seconds": 0.5,
            },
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
            "logging": {"level": "INFO", "file": str(tmp_path / "live_smoke.log")},
        },
    )

    first_summary = run_ingestion()
    second_summary = run_ingestion()

    assert first_summary["tables"]["daily_prices"]["total_rows"] > 0
    assert first_summary["tables"]["weekly_petroleum"]["total_rows"] > 0
    assert first_summary["tables"]["monthly_fundamentals"]["total_rows"] > 0
    assert first_summary["tables"]["treasury_yields"]["total_rows"] > 0
    assert first_summary["series"]["crude_production_weekly"]["total_non_null"] > 0
    assert first_summary["series"]["fed_funds_rate"]["total_non_null"] > 0
    assert first_summary["series"]["dgs10"]["total_non_null"] > 0

    assert second_summary["tables"]["daily_prices"]["net_new_rows"] == 0
    assert second_summary["tables"]["weekly_petroleum"]["net_new_rows"] == 0
    assert second_summary["tables"]["monthly_fundamentals"]["net_new_rows"] == 0
    assert second_summary["tables"]["treasury_yields"]["net_new_rows"] == 0