"""Integration tests for the full Module 2 dataset builder."""

from __future__ import annotations

import sqlite3

import pandas as pd

from module2_preprocessing.dataset_builder import build_dataset
from module2_preprocessing.feature_engineer import FEATURE_COLUMNS
from module2_preprocessing.target_builder import TARGET_COLUMNS
from tests.module2_test_utils import make_raw_bundle, write_raw_bundle_to_sqlite


def test_dataset_builder_saves_identical_csv_and_sqlite_outputs(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "module2.db"
    csv_path = tmp_path / "features.csv"
    write_raw_bundle_to_sqlite(db_path, make_raw_bundle())

    monkeypatch.setattr(
        "module2_preprocessing.dataset_builder.load_settings",
        lambda settings_path=None: {
            "database": {"path": str(db_path)},
            "preprocessing": {"refinery_capacity_kbpd": 18400, "output_csv": str(csv_path)},
        },
    )

    first_result = build_dataset()
    first_bytes = csv_path.read_bytes()
    second_result = build_dataset()
    second_bytes = csv_path.read_bytes()

    assert list(first_result.dataset.columns) == FEATURE_COLUMNS + TARGET_COLUMNS
    assert first_result.dataset.equals(second_result.dataset)
    assert first_bytes == second_bytes

    csv_dataset = pd.read_csv(csv_path, parse_dates=["date"]).set_index("date")
    with sqlite3.connect(db_path) as connection:
        sqlite_dataset = pd.read_sql_query(
            "SELECT date, inventory_change_wow, cushing_change_wow, days_of_supply, refinery_utilization, production_change_wow, net_imports_change_mom, log_return_1d, log_return_5d, price_vs_sma50, realized_vol_20d, vol_regime, basis, ovx, usd_change_20d, real_rate, vix, sp500_return_20d, month_sin, month_cos, day_of_week, target_return_1d, target_direction_1d, target_return_5d, target_direction_5d FROM features ORDER BY date",
            connection,
            parse_dates=["date"],
        ).set_index("date")

    pd.testing.assert_frame_equal(csv_dataset, sqlite_dataset, check_dtype=False)
    assert 2750 <= len(first_result.dataset) <= 2900
