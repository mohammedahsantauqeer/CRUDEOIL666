"""Tests for the Module 2 raw-data loader."""

from __future__ import annotations

import io
import logging
import sqlite3

import numpy as np
import pandas as pd

from module2_preprocessing.loader import load_raw_tables
from module1_data_ingestion.utils.logger import configure_logging
from tests.module2_test_utils import make_raw_bundle, write_raw_bundle_to_sqlite


def test_loader_returns_four_typed_dataframes(tmp_path) -> None:
    db_path = tmp_path / "loader.db"
    write_raw_bundle_to_sqlite(db_path, make_raw_bundle(business_days=40))

    raw = load_raw_tables(db_path)

    assert raw.daily_prices.shape[0] == 40
    assert raw.weekly_petroleum.shape[0] > 0
    assert raw.monthly_fundamentals.shape[0] > 0
    assert raw.treasury_yields.shape[0] == 40
    assert isinstance(raw.daily_prices.index, pd.DatetimeIndex)
    assert raw.daily_prices.index.is_monotonic_increasing
    assert raw.daily_prices["wti_spot"].dtype == np.float64


def test_loader_handles_empty_non_daily_table_without_crashing(tmp_path) -> None:
    db_path = tmp_path / "loader_empty.db"
    raw_bundle = make_raw_bundle(business_days=30)
    write_raw_bundle_to_sqlite(db_path, raw_bundle)
    with sqlite3.connect(db_path) as connection:
        empty_weekly = pd.DataFrame(columns=["week_ending", "crude_stocks_total", "cushing_stocks", "refinery_utilization", "crude_production_weekly", "created_at", "updated_at"])
        empty_weekly.to_sql("weekly_petroleum", connection, if_exists="replace", index=False)
        connection.commit()

    raw = load_raw_tables(db_path)

    assert raw.weekly_petroleum.empty
    assert raw.daily_prices.shape[0] == 30


def test_loader_logs_warning_for_entirely_null_column(tmp_path) -> None:
    db_path = tmp_path / "loader_null.db"
    raw_bundle = make_raw_bundle(business_days=25)
    raw_bundle.weekly_petroleum["cushing_stocks"] = np.nan
    write_raw_bundle_to_sqlite(db_path, raw_bundle)

    logger = configure_logging()
    stream_handler = next(handler for handler in logger.handlers if hasattr(handler, "stream"))
    original_stream = stream_handler.stream
    capture_stream = io.StringIO()
    stream_handler.stream = capture_stream
    try:
        load_raw_tables(db_path)
    finally:
        stream_handler.stream = original_stream

    assert "entirely NULL" in capture_stream.getvalue()
