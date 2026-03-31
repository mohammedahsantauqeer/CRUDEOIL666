"""End-to-end dataset assembly, validation, and storage for Module 2."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sqlite3
from typing import Any

import pandas as pd

from module1_data_ingestion import PROJECT_ROOT, load_settings
from module1_data_ingestion.utils.logger import get_logger
from module2_preprocessing.feature_engineer import FEATURE_COLUMNS, engineer_features
from module2_preprocessing.loader import RawDataBundle, load_raw_tables
from module2_preprocessing.target_builder import TARGET_COLUMNS, build_targets
from module2_preprocessing.time_aligner import align_to_daily
from module2_preprocessing.validator import ValidationReport, validate_dataset


@dataclass(frozen=True)
class DatasetBuildResult:
    """Final output container for Module 2."""

    dataset: pd.DataFrame
    validation_report: ValidationReport
    summary: dict[str, Any]
    csv_path: Path
    db_path: Path


def _build_summary(dataset: pd.DataFrame, validation_report: ValidationReport) -> dict[str, Any]:
    feature_statistics = {
        column: {
            "mean": float(dataset[column].mean()),
            "std": float(dataset[column].std()),
            "min": float(dataset[column].min()),
            "max": float(dataset[column].max()),
        }
        for column in FEATURE_COLUMNS
    }
    return {
        "date_range": (dataset.index.min(), dataset.index.max()),
        "row_count": len(dataset),
        "feature_count": len(FEATURE_COLUMNS),
        "target_count": len(TARGET_COLUMNS),
        "feature_statistics": feature_statistics,
        "validation": validation_report,
    }


def _ensure_features_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS features (
            date TEXT PRIMARY KEY,
            inventory_change_wow REAL,
            cushing_change_wow REAL,
            days_of_supply REAL,
            refinery_utilization REAL,
            production_change_wow REAL,
            net_imports_change_mom REAL,
            log_return_1d REAL,
            log_return_5d REAL,
            price_vs_sma50 REAL,
            realized_vol_20d REAL,
            vol_regime REAL,
            basis REAL,
            ovx REAL,
            usd_change_20d REAL,
            real_rate REAL,
            vix REAL,
            sp500_return_20d REAL,
            month_sin REAL,
            month_cos REAL,
            day_of_week INTEGER,
            target_return_1d REAL,
            target_direction_1d INTEGER,
            target_return_5d REAL,
            target_direction_5d INTEGER,
            created_at TEXT
        )
        """
    )
    existing_columns = {
        row[1]
        for row in connection.execute("PRAGMA table_info(features)").fetchall()
    }
    required_columns = {
        "target_return_5d": "ALTER TABLE features ADD COLUMN target_return_5d REAL",
        "target_direction_5d": "ALTER TABLE features ADD COLUMN target_direction_5d INTEGER",
    }
    for column_name, sql in required_columns.items():
        if column_name not in existing_columns:
            connection.execute(sql)
    connection.commit()


def _save_dataset_to_sqlite(dataset: pd.DataFrame, db_path: Path) -> None:
    timestamp = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    save_frame = dataset.reset_index().copy()
    save_frame["date"] = pd.to_datetime(save_frame["date"]).dt.strftime("%Y-%m-%d")
    save_frame["created_at"] = timestamp
    columns = list(save_frame.columns)
    update_columns = [column for column in columns if column != "date"]
    update_clause = ", ".join(
        [
            f"{column}=features.{column}" if column == "created_at" else f"{column}=excluded.{column}"
            for column in update_columns
        ]
    )
    placeholders = ", ".join("?" for _ in columns)
    sql = (
        f"INSERT INTO features ({', '.join(columns)}) VALUES ({placeholders}) "
        f"ON CONFLICT(date) DO UPDATE SET {update_clause}"
    )

    with sqlite3.connect(db_path) as connection:
        _ensure_features_table(connection)
        connection.executemany(sql, [tuple(row[column] for column in columns) for row in save_frame.to_dict(orient="records")])
        connection.commit()


def _save_dataset_to_csv(dataset: pd.DataFrame, csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(csv_path, index_label="date", float_format="%.10f")


def build_dataset(settings_path: Path | None = None) -> DatasetBuildResult:
    """Run the full Module 2 pipeline and persist the final dataset."""
    settings = load_settings(settings_path)
    logger = get_logger("module2.dataset_builder")
    db_path = PROJECT_ROOT / settings["database"]["path"]
    csv_path = PROJECT_ROOT / settings.get("preprocessing", {}).get("output_csv", "data/features.csv")
    refinery_capacity_kbpd = float(settings.get("preprocessing", {}).get("refinery_capacity_kbpd", 18400))

    raw_data = load_raw_tables(db_path)
    aligned_data = align_to_daily(raw_data)
    features = engineer_features(aligned_data, refinery_capacity_kbpd)
    targets = build_targets(raw_data.daily_prices, features.index)
    dataset = features.join(targets, how="left")
    dataset = dataset.dropna(subset=FEATURE_COLUMNS + ["target_return_1d"]).copy()
    dataset["target_direction_1d"] = dataset["target_direction_1d"].astype("int64")
    dataset["target_direction_5d"] = dataset["target_direction_5d"].astype("Int64")
    dataset["day_of_week"] = dataset["day_of_week"].astype("int64")

    expected_row_range = (max(1, int(len(aligned_data) * 0.8)), len(aligned_data))
    validation_report = validate_dataset(dataset, raw_data, aligned_data, expected_row_range=expected_row_range)
    if not validation_report.passed:
        failed_checks = [check.details for check in validation_report.checks.values() if not check.passed]
        raise ValueError(f"Module 2 validation failed: {'; '.join(failed_checks)}")

    _save_dataset_to_csv(dataset, csv_path)
    _save_dataset_to_sqlite(dataset, db_path)

    summary = _build_summary(dataset, validation_report)
    logger.info("Built supervised dataset: rows=%s date_range=%s to %s", len(dataset), dataset.index.min(), dataset.index.max())
    return DatasetBuildResult(
        dataset=dataset,
        validation_report=validation_report,
        summary=summary,
        csv_path=csv_path,
        db_path=db_path,
    )


def format_summary(result: DatasetBuildResult) -> str:
    """Render a human-readable pipeline summary."""
    lines = ["=== Module 2: Feature Engineering Complete ===", ""]
    lines.append(f"Date range: {result.dataset.index.min().date()} to {result.dataset.index.max().date()}")
    lines.append(f"Total rows: {len(result.dataset)}")
    lines.append(f"Features: {len(FEATURE_COLUMNS)}")
    lines.append("Targets: 4 (1-day return, 1-day direction, 5-day return, 5-day direction)")
    lines.append("")
    lines.append("Feature Statistics:")
    for column, stats in result.summary["feature_statistics"].items():
        lines.append(
            f"  {column:<22} mean: {stats['mean']:.4f} std: {stats['std']:.4f} min: {stats['min']:.4f} max: {stats['max']:.4f}"
        )
    lines.append("")
    lines.append("Validation Results:")
    for check in result.validation_report.checks.values():
        prefix = "OK" if check.passed else "FAIL"
        lines.append(f"  {prefix} {check.name}: {check.details}")
    lines.append("")
    lines.append(f"Saved to: {result.csv_path.relative_to(PROJECT_ROOT)} ({len(result.dataset)} rows x {len(FEATURE_COLUMNS) + len(TARGET_COLUMNS)} columns)")
    lines.append(f"Saved to: {result.db_path.relative_to(PROJECT_ROOT)} -> features table")
    return "\n".join(lines)
