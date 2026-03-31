"""Tests for Module 3 rolling-window split generation."""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import StandardScaler

from module3_models.rolling_window import generate_rolling_folds


def _synthetic_xy(rows: int = 200, features: int = 5) -> tuple[pd.DataFrame, pd.Series]:
    index = pd.bdate_range("2020-01-01", periods=rows, name="date")
    positions = pd.Series(range(rows), index=index, dtype="float64")
    X = pd.DataFrame(
        {
            f"feature_{column}": (positions + float(column)) * (1.0 + positions / 150.0)
            for column in range(features)
        },
        index=index,
    )
    y = pd.Series([float(position) / 100.0 for position in range(rows)], index=index, name="target")
    return X, y


def test_splitter_produces_expected_number_of_folds() -> None:
    X, y = _synthetic_xy()

    folds = generate_rolling_folds(X, y, train_window=100, test_window=20, step_size=20)

    assert len(folds) == 5


def test_splitter_has_no_train_test_overlap() -> None:
    X, y = _synthetic_xy()

    folds = generate_rolling_folds(X, y, train_window=100, test_window=20, step_size=20)

    for fold in folds:
        assert set(fold.train_index).isdisjoint(set(fold.test_index))


def test_each_fold_has_expected_train_and_test_lengths() -> None:
    X, y = _synthetic_xy()

    folds = generate_rolling_folds(X, y, train_window=100, test_window=20, step_size=20)

    for fold in folds:
        assert len(fold.train_index) == 100
        assert len(fold.test_index) == 20


def test_splitter_preserves_temporal_ordering() -> None:
    X, y = _synthetic_xy()

    folds = generate_rolling_folds(X, y, train_window=100, test_window=20, step_size=20)

    for fold in folds:
        assert fold.train_index[-1] < fold.test_index[0]


def test_scaler_statistics_differ_between_folds() -> None:
    X, y = _synthetic_xy()

    folds = generate_rolling_folds(X, y, train_window=100, test_window=20, step_size=20)
    first_scaler = StandardScaler().fit(X.iloc[folds[0].train_start:folds[0].train_end])
    second_scaler = StandardScaler().fit(X.iloc[folds[1].train_start:folds[1].train_end])

    assert not (first_scaler.mean_ == second_scaler.mean_).all()
    assert not (first_scaler.scale_ == second_scaler.scale_).all()