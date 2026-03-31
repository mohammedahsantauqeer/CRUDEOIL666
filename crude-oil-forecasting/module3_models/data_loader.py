"""Feature dataset loading utilities for Module 3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from module1_data_ingestion import PROJECT_ROOT
from module1_data_ingestion.utils.logger import get_logger
from module3_models.config import DIRECTION_COLUMN, FEATURE_COLUMNS, TARGET_COLUMN


@dataclass(frozen=True)
class FeatureDataset:
    """Container for the validated Module 3 input dataset."""

    frame: pd.DataFrame
    X: pd.DataFrame
    y: pd.Series
    direction: pd.Series
    csv_path: Path


def load_feature_dataset(
    csv_path: Path | None = None,
    expected_row_range: tuple[int, int] | None = (2000, 5000),
    target_column: str = TARGET_COLUMN,
    direction_column: str = DIRECTION_COLUMN,
) -> FeatureDataset:
    """Load Module 2 features.csv and validate its shape and contents."""
    resolved_path = Path(csv_path) if csv_path is not None else PROJECT_ROOT / "data" / "features.csv"
    logger = get_logger("module3.data_loader")

    frame = pd.read_csv(resolved_path, parse_dates=["date"])
    if "date" not in frame.columns:
        raise ValueError("features.csv must contain a date column.")

    frame = frame.set_index("date").sort_index()
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("date index must be a DatetimeIndex.")
    if frame.index.has_duplicates:
        raise ValueError("features.csv contains duplicate dates.")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("features.csv must be sorted by date ascending.")

    missing_columns = [
        column
        for column in FEATURE_COLUMNS + [target_column, direction_column]
        if column not in frame.columns
    ]
    if missing_columns:
        raise ValueError(f"features.csv is missing required columns: {missing_columns}")

    X = frame[FEATURE_COLUMNS].copy()
    y = frame[target_column].copy()
    direction = frame[direction_column].copy()

    if X.shape[1] != 20:
        raise ValueError(f"Expected 20 feature columns, found {X.shape[1]}.")
    if X.isna().any().any():
        raise ValueError("NaN values detected in feature columns.")
    if y.notna().sum() == 0:
        raise ValueError(f"No valid values detected in {target_column}.")

    if expected_row_range is not None:
        minimum_rows, maximum_rows = expected_row_range
        if not minimum_rows <= len(frame) <= maximum_rows:
            raise ValueError(
                f"Row count {len(frame)} is outside expected range {expected_row_range}."
            )

    logger.info(
        "Loaded features dataset: rows=%s date_range=%s to %s target_mean=%.6f target_std=%.6f target_min=%.6f target_max=%.6f",
        len(frame),
        frame.index.min(),
        frame.index.max(),
        float(y.mean(skipna=True)),
        float(y.std(skipna=True)),
        float(y.min(skipna=True)),
        float(y.max(skipna=True)),
    )
    return FeatureDataset(frame=frame, X=X, y=y, direction=direction, csv_path=resolved_path)


def load_features(
    csv_path: Path | None = None,
    target_column: str = TARGET_COLUMN,
    direction_column: str = DIRECTION_COLUMN,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DatetimeIndex]:
    """Backwards-compatible tuple loader for feature matrix, targets, direction, and dates."""
    dataset = load_feature_dataset(
        csv_path=csv_path,
        expected_row_range=None,
        target_column=target_column,
        direction_column=direction_column,
    )
    return dataset.X, dataset.y, dataset.direction, dataset.frame.index
