"""Tests for Module 3 feature dataset loading."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from module3_models.config import DIRECTION_COLUMN, FEATURE_COLUMNS, TARGET_COLUMN
from module3_models.data_loader import FeatureDataset, load_feature_dataset


def _write_features_csv(tmp_path, rows: int = 100) -> tuple[pd.DataFrame, object]:
    index = pd.bdate_range("2021-01-01", periods=rows, name="date")
    values = np.arange(rows, dtype=float)
    frame = pd.DataFrame(index=index)
    for position, column in enumerate(FEATURE_COLUMNS):
        frame[column] = values + position
    frame[TARGET_COLUMN] = np.sin(values / 10.0)
    frame[DIRECTION_COLUMN] = (frame[TARGET_COLUMN] > 0).astype(int)
    frame["target_return_5d"] = frame[TARGET_COLUMN] * 2.0
    frame["target_direction_5d"] = (frame["target_return_5d"] > 0).astype(int)
    csv_path = tmp_path / "features.csv"
    frame.reset_index().to_csv(csv_path, index=False)
    return frame, csv_path


def test_loader_returns_feature_dataset_container(tmp_path) -> None:
    frame, csv_path = _write_features_csv(tmp_path)

    dataset = load_feature_dataset(csv_path=csv_path, expected_row_range=None)

    assert isinstance(dataset, FeatureDataset)
    assert dataset.X.shape == (100, 20)
    assert dataset.y.shape[0] == 100
    assert dataset.X.columns.tolist() == FEATURE_COLUMNS
    pd.testing.assert_index_equal(dataset.frame.index, frame.index)


def test_loader_raises_when_feature_column_missing(tmp_path) -> None:
    _, csv_path = _write_features_csv(tmp_path)
    frame = pd.read_csv(csv_path)
    frame = frame.drop(columns=[FEATURE_COLUMNS[-1]])
    frame.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_feature_dataset(csv_path=csv_path, expected_row_range=None)


def test_loader_raises_when_feature_contains_nan(tmp_path) -> None:
    _, csv_path = _write_features_csv(tmp_path)
    frame = pd.read_csv(csv_path)
    frame.loc[3, FEATURE_COLUMNS[0]] = np.nan
    frame.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="NaN values detected in feature columns"):
        load_feature_dataset(csv_path=csv_path, expected_row_range=None)


def test_loader_preserves_datetime_index_and_sorting(tmp_path) -> None:
    frame, csv_path = _write_features_csv(tmp_path)
    shuffled = frame.reset_index().sample(frac=1.0, random_state=42)
    shuffled.to_csv(csv_path, index=False)

    dataset = load_feature_dataset(csv_path=csv_path, expected_row_range=None)

    assert isinstance(dataset.X.index, pd.DatetimeIndex)
    assert dataset.X.index.is_monotonic_increasing
    assert dataset.X.index[0] == frame.index.min()
