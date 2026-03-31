"""Synthetic test data helpers for Module 2."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from module2_preprocessing.loader import RawDataBundle


def make_raw_bundle(start: str = "2015-01-01", business_days: int = 2900) -> RawDataBundle:
    """Create a realistic synthetic raw-data bundle for Module 2 tests."""
    daily_index = pd.bdate_range(start=start, periods=business_days, name="date")
    positions = np.arange(len(daily_index), dtype=float)

    daily_prices = pd.DataFrame(
        {
            "wti_spot": 62.0 + 0.015 * positions + 2.5 * np.sin(positions / 30.0),
            "wti_futures_close": 61.4 + 0.015 * positions + 2.2 * np.sin(positions / 30.0 + 0.05),
            "ovx": 30.0 + 3.0 * np.sin(positions / 40.0),
            "vix": 18.0 + 2.5 * np.cos(positions / 35.0),
            "sp500_close": 2800.0 + 1.8 * positions + 18.0 * np.sin(positions / 45.0),
            "usd_index": 100.0 + 1.2 * np.cos(positions / 50.0),
        },
        index=daily_index,
    )

    weekly_index = pd.date_range(
        daily_index.min() - pd.Timedelta(days=7),
        daily_index.max(),
        freq="W-FRI",
        name="week_ending",
    )
    weekly_positions = np.arange(len(weekly_index), dtype=float)
    weekly_petroleum = pd.DataFrame(
        {
            "crude_stocks_total": 430000.0 + 4000.0 * np.sin(weekly_positions / 5.0),
            "cushing_stocks": 30000.0 + 1200.0 * np.cos(weekly_positions / 6.0),
            "refinery_utilization": 88.0 + 4.0 * np.sin(weekly_positions / 8.0),
            "crude_production_weekly": 9800.0 + 8.0 * weekly_positions + 120.0 * np.sin(weekly_positions / 7.0),
        },
        index=weekly_index,
    )

    monthly_start = (daily_index.min() - pd.DateOffset(months=18)).replace(day=1)
    monthly_end = daily_index.max().replace(day=1)
    monthly_index = pd.date_range(monthly_start, monthly_end, freq="MS", name="month")
    monthly_positions = np.arange(len(monthly_index), dtype=float)
    monthly_fundamentals = pd.DataFrame(
        {
            "crude_imports": 195000.0 + 2500.0 * np.sin(monthly_positions / 3.0),
            "crude_exports": 120000.0 + 2200.0 * np.cos(monthly_positions / 4.0),
            "cpi": 235.0 + 0.45 * monthly_positions,
        },
        index=monthly_index,
    )

    treasury_yields = pd.DataFrame(
        {"dgs10": 2.5 + 0.35 * np.sin(positions / 55.0)},
        index=daily_index,
    )

    return RawDataBundle(
        daily_prices=daily_prices,
        weekly_petroleum=weekly_petroleum,
        monthly_fundamentals=monthly_fundamentals,
        treasury_yields=treasury_yields,
    )


def write_raw_bundle_to_sqlite(db_path: str | Path, raw_bundle: RawDataBundle) -> None:
    """Persist a synthetic raw bundle to SQLite with the Module 1 table names."""
    database_path = Path(db_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        daily = raw_bundle.daily_prices.reset_index()
        daily["created_at"] = "2026-01-01T00:00:00Z"
        daily["updated_at"] = "2026-01-01T00:00:00Z"
        daily.to_sql("daily_prices", connection, if_exists="replace", index=False)

        weekly = raw_bundle.weekly_petroleum.reset_index()
        weekly["created_at"] = "2026-01-01T00:00:00Z"
        weekly["updated_at"] = "2026-01-01T00:00:00Z"
        weekly.to_sql("weekly_petroleum", connection, if_exists="replace", index=False)

        monthly = raw_bundle.monthly_fundamentals.reset_index()
        monthly["created_at"] = "2026-01-01T00:00:00Z"
        monthly["updated_at"] = "2026-01-01T00:00:00Z"
        monthly.to_sql("monthly_fundamentals", connection, if_exists="replace", index=False)

        treasury = raw_bundle.treasury_yields.reset_index()
        treasury["created_at"] = "2026-01-01T00:00:00Z"
        treasury.to_sql("treasury_yields", connection, if_exists="replace", index=False)
        connection.commit()
