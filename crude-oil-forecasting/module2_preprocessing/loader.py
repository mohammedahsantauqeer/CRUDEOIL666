"""Load raw Module 1 tables from SQLite for preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3

import pandas as pd

from module1_data_ingestion.utils.logger import get_logger


@dataclass(frozen=True)
class RawDataBundle:
    """Container for the four raw source tables used by Module 2."""

    daily_prices: pd.DataFrame
    weekly_petroleum: pd.DataFrame
    monthly_fundamentals: pd.DataFrame
    treasury_yields: pd.DataFrame


TABLE_SPECS = {
    "daily_prices": {
        "date_column": "date",
        "numeric_columns": [
            "wti_spot",
            "wti_futures_close",
            "ovx",
            "vix",
            "sp500_close",
            "usd_index",
        ],
    },
    "weekly_petroleum": {
        "date_column": "week_ending",
        "numeric_columns": [
            "crude_stocks_total",
            "cushing_stocks",
            "refinery_utilization",
            "crude_production_weekly",
        ],
    },
    "monthly_fundamentals": {
        "date_column": "month",
        "numeric_columns": ["crude_imports", "crude_exports", "cpi"],
    },
    "treasury_yields": {
        "date_column": "date",
        "numeric_columns": ["dgs10"],
    },
}


def _empty_frame(date_column: str, numeric_columns: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(columns=numeric_columns)
    frame.index = pd.DatetimeIndex([], name=date_column)
    return frame


def _load_table(connection: sqlite3.Connection, table_name: str) -> pd.DataFrame:
    logger = get_logger("module2.loader")
    date_column = TABLE_SPECS[table_name]["date_column"]
    numeric_columns = TABLE_SPECS[table_name]["numeric_columns"]

    try:
        frame = pd.read_sql_query(f"SELECT * FROM {table_name}", connection)
    except Exception as error:  # pragma: no cover - defensive path for invalid DBs
        raise RuntimeError(f"Failed to load table {table_name}: {error}") from error

    if frame.empty:
        logger.warning("Table %s is empty.", table_name)
        return _empty_frame(date_column, numeric_columns)

    frame[date_column] = pd.to_datetime(frame[date_column], errors="coerce")
    frame = frame.dropna(subset=[date_column]).copy()
    frame = frame.set_index(date_column).sort_index()

    if frame.index.has_duplicates:
        raise ValueError(f"Table {table_name} contains duplicate dates.")
    if not frame.index.is_monotonic_increasing:
        raise ValueError(f"Table {table_name} is not sorted by date ascending.")

    for column in numeric_columns:
        if column not in frame.columns:
            frame[column] = pd.Series(index=frame.index, dtype="float64")
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
        if frame[column].isna().all():
            logger.warning("Table %s column %s is entirely NULL.", table_name, column)

    logger.info(
        "Loaded %s: rows=%s date_range=%s to %s",
        table_name,
        len(frame),
        frame.index.min(),
        frame.index.max(),
    )
    return frame[numeric_columns]


def load_raw_tables(db_path: str | Path) -> RawDataBundle:
    """Load the four Module 1 source tables from SQLite with typed indices."""
    database_path = Path(db_path)
    with sqlite3.connect(database_path) as connection:
        daily_prices = _load_table(connection, "daily_prices")
        weekly_petroleum = _load_table(connection, "weekly_petroleum")
        monthly_fundamentals = _load_table(connection, "monthly_fundamentals")
        treasury_yields = _load_table(connection, "treasury_yields")

    if daily_prices.empty:
        raise ValueError("daily_prices is empty; Module 2 requires a non-empty master daily index.")

    return RawDataBundle(
        daily_prices=daily_prices,
        weekly_petroleum=weekly_petroleum,
        monthly_fundamentals=monthly_fundamentals,
        treasury_yields=treasury_yields,
    )
