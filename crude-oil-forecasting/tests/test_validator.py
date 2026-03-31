"""Tests for Module 2 dataset validation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from module2_preprocessing.feature_engineer import FEATURE_COLUMNS, engineer_features
from module2_preprocessing.target_builder import build_targets
from module2_preprocessing.time_aligner import align_to_daily
from module2_preprocessing.validator import ValidationReport, validate_dataset
from tests.module2_test_utils import make_raw_bundle


def _valid_dataset_fixture() -> tuple[pd.DataFrame, object, pd.DataFrame]:
    raw_bundle = make_raw_bundle(start="2024-01-01", business_days=420)
    aligned = align_to_daily(raw_bundle)
    features = engineer_features(aligned, refinery_capacity_kbpd=18400)
    targets = build_targets(raw_bundle.daily_prices, features.index)
    dataset = features.join(targets).dropna(subset=FEATURE_COLUMNS + ["target_return_1d"]).copy()
    dataset["target_direction_1d"] = dataset["target_direction_1d"].astype("int64")
    return dataset, raw_bundle, aligned


def test_validator_passes_on_valid_dataset() -> None:
    dataset, raw_bundle, aligned = _valid_dataset_fixture()

    report = validate_dataset(dataset, raw_bundle, aligned, expected_row_range=(100, 500))

    assert isinstance(report, ValidationReport)
    assert report.passed


def test_validator_fails_when_feature_contains_nan() -> None:
    dataset, raw_bundle, aligned = _valid_dataset_fixture()
    dataset.loc[dataset.index[10], "ovx"] = np.nan

    report = validate_dataset(dataset, raw_bundle, aligned, expected_row_range=(100, 500))

    assert not report.checks["no_nan_in_features"].passed


def test_validator_catches_suspicious_feature_target_correlation() -> None:
    dataset, raw_bundle, aligned = _valid_dataset_fixture()
    dataset["basis"] = dataset["target_return_1d"]

    report = validate_dataset(dataset, raw_bundle, aligned, expected_row_range=(100, 500))

    assert not report.checks["feature_target_correlation_sanity"].passed


def test_validator_rejects_future_dates() -> None:
    dataset, raw_bundle, aligned = _valid_dataset_fixture()
    future_row = dataset.iloc[[-1]].copy()
    future_row.index = pd.DatetimeIndex([pd.Timestamp.today().normalize() + pd.Timedelta(days=10)], name="date")
    invalid = pd.concat([dataset, future_row]).sort_index()

    report = validate_dataset(invalid, raw_bundle, aligned, expected_row_range=(100, 600))

    assert not report.checks["date_continuity"].passed


def test_validator_catches_out_of_range_days_of_supply() -> None:
    dataset, raw_bundle, aligned = _valid_dataset_fixture()
    dataset.loc[dataset.index[5], "days_of_supply"] = 100.0

    report = validate_dataset(dataset, raw_bundle, aligned, expected_row_range=(100, 500))

    assert not report.checks["plausible_feature_ranges"].passed
