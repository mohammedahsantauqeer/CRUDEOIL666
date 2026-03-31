"""Tests for the SQLite storage layer."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from module1_data_ingestion.storage.database import DatabaseManager


def _timestamp() -> str:
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def _daily_prices_frame(rows: int = 1, duplicate: bool = False) -> pd.DataFrame:
    dates = [f"2024-01-{index + 1:02d}" for index in range(rows)]
    frame = pd.DataFrame(
        {
            "date": dates,
            "wti_spot": [70.0 + index for index in range(rows)],
            "brent_spot": [75.0 + index for index in range(rows)],
            "wti_futures_close": [71.0 + index for index in range(rows)],
            "brent_futures_close": [76.0 + index for index in range(rows)],
            "wti_futures_volume": [1000.0 + index for index in range(rows)],
            "ovx": [30.0 + index for index in range(rows)],
            "vix": [18.0 + index for index in range(rows)],
            "sp500_close": [4800.0 + index for index in range(rows)],
            "usd_index": [102.0 + index for index in range(rows)],
            "created_at": [_timestamp()] * rows,
            "updated_at": [_timestamp()] * rows,
        }
    )
    if duplicate:
        frame.loc[0, "wti_spot"] = 99.0
    return frame


def _weekly_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "week_ending": ["2024-01-05"],
            "crude_stocks_total": [430000.0],
            "cushing_stocks": [28000.0],
            "refinery_utilization": [91.2],
            "crude_production_weekly": [13200.0],
            "created_at": [_timestamp()],
            "updated_at": [_timestamp()],
        }
    )


def _monthly_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "month": ["2024-01-01"],
            "crude_production": [13150.0],
            "crude_imports": [200000.0],
            "crude_exports": [150000.0],
            "fed_funds_rate": [5.33],
            "cpi": [312.2],
            "created_at": [_timestamp()],
            "updated_at": [_timestamp()],
        }
    )


def _treasury_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2024-01-05"],
            "dgs10": [4.08],
            "created_at": [_timestamp()],
        }
    )


def test_database_initialization_creates_tables() -> None:
    with DatabaseManager(":memory:") as database:
        database.initialize()
        tables = {
            row["name"]
            for row in database.fetch_all(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        }
    assert tables == {
        "daily_prices",
        "weekly_petroleum",
        "monthly_fundamentals",
        "treasury_yields",
        "ingestion_log",
    }


def test_insert_single_row_into_each_table() -> None:
    with DatabaseManager(":memory:") as database:
        database.initialize()
        assert database.upsert_dataframe("daily_prices", _daily_prices_frame()) == 1
        assert database.upsert_dataframe("weekly_petroleum", _weekly_frame()) == 1
        assert database.upsert_dataframe("monthly_fundamentals", _monthly_frame()) == 1
        assert database.upsert_dataframe("treasury_yields", _treasury_frame()) == 1

        assert database.fetch_one("SELECT COUNT(*) AS count FROM daily_prices")["count"] == 1
        assert database.fetch_one("SELECT COUNT(*) AS count FROM weekly_petroleum")["count"] == 1
        assert database.fetch_one("SELECT COUNT(*) AS count FROM monthly_fundamentals")["count"] == 1
        assert database.fetch_one("SELECT COUNT(*) AS count FROM treasury_yields")["count"] == 1


def test_duplicate_rows_upsert_instead_of_duplicate_insert() -> None:
    with DatabaseManager(":memory:") as database:
        database.initialize()
        database.upsert_dataframe("daily_prices", _daily_prices_frame())
        database.upsert_dataframe("daily_prices", _daily_prices_frame(duplicate=True))

        row = database.fetch_one("SELECT COUNT(*) AS count, wti_spot FROM daily_prices")
        assert row["count"] == 1
        assert row["wti_spot"] == 99.0


def test_upsert_preserves_existing_non_null_values_when_new_frame_has_nulls() -> None:
    with DatabaseManager(":memory:") as database:
        database.initialize()
        original = _daily_prices_frame()
        database.upsert_dataframe("daily_prices", original)

        partial_update = original.copy()
        partial_update.loc[0, "wti_spot"] = 88.0
        partial_update.loc[0, "wti_futures_close"] = None
        partial_update.loc[0, "wti_futures_volume"] = None
        database.upsert_dataframe("daily_prices", partial_update)

        row = database.fetch_one(
            "SELECT wti_spot, wti_futures_close, wti_futures_volume FROM daily_prices WHERE date = ?",
            ("2024-01-01",),
        )

    assert row["wti_spot"] == 88.0
    assert row["wti_futures_close"] == 71.0
    assert row["wti_futures_volume"] == 1000.0


def test_get_latest_date_returns_none_for_empty_table() -> None:
    with DatabaseManager(":memory:") as database:
        database.initialize()
        assert database.get_latest_date("daily_prices", "date") is None


def test_get_latest_date_returns_max_date_for_populated_table() -> None:
    with DatabaseManager(":memory:") as database:
        database.initialize()
        database.upsert_dataframe("daily_prices", _daily_prices_frame(rows=3))
        assert database.get_latest_date("daily_prices", "date") == "2024-01-03"


def test_bulk_insert_of_one_thousand_rows() -> None:
    with DatabaseManager(":memory:") as database:
        database.initialize()
        frame = _daily_prices_frame(rows=1000)
        inserted = database.upsert_dataframe("daily_prices", frame)
        count = database.fetch_one("SELECT COUNT(*) AS count FROM daily_prices")["count"]

    assert inserted == 1000
    assert count == 1000


def test_ingestion_log_records_written() -> None:
    with DatabaseManager(":memory:") as database:
        database.initialize()
        database.log_ingestion(
            source="eia",
            series_key="wti_spot",
            records_fetched=10,
            records_inserted=10,
            status="success",
        )
        row = database.fetch_one("SELECT * FROM ingestion_log")

    assert row["source"] == "eia"
    assert row["series_key"] == "wti_spot"
    assert row["status"] == "success"


def test_database_connection_closed_after_context_manager() -> None:
    database = DatabaseManager(":memory:")
    with database:
        database.initialize()

    assert database.connection is None
