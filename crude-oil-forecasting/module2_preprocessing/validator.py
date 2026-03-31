"""Validation checks for the final supervised-learning dataset."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from module2_preprocessing.feature_engineer import FEATURE_COLUMNS
from module2_preprocessing.loader import RawDataBundle
from module2_preprocessing.target_builder import TARGET_COLUMNS, build_targets


TARGET_RETURN_COLUMNS = ["target_return_1d", "target_return_5d"]
TARGET_DIRECTION_COLUMNS = ["target_direction_1d", "target_direction_5d"]


@dataclass(frozen=True)
class ValidationCheck:
    """Structured result for one validation rule."""

    name: str
    passed: bool
    details: str


@dataclass(frozen=True)
class ValidationReport:
    """Structured validation report for the final dataset."""

    checks: dict[str, ValidationCheck]

    @property
    def passed(self) -> bool:
        """Return whether every validation check passed."""
        return all(check.passed for check in self.checks.values())


def _make_check(name: str, passed: bool, details: str) -> ValidationCheck:
    return ValidationCheck(name=name, passed=passed, details=details)


def _validate_daily_shift(dataset: pd.DataFrame, raw_data: RawDataBundle, aligned_data: pd.DataFrame) -> ValidationCheck:
    shifted_raw = raw_data.daily_prices["wti_spot"].shift(1)
    sample_dates = [date for date in dataset.index[:10] if date in shifted_raw.index]
    mismatches = []
    same_day_uses = []
    for sample_date in sample_dates:
        aligned_value = aligned_data.at[sample_date, "wti_spot"]
        shifted_value = shifted_raw.at[sample_date]
        same_day_value = raw_data.daily_prices.at[sample_date, "wti_spot"] if sample_date in raw_data.daily_prices.index else np.nan
        if pd.isna(aligned_value) or pd.isna(shifted_value) or not np.isclose(aligned_value, shifted_value, atol=1e-10):
            mismatches.append(str(sample_date.date()))
        if not pd.isna(same_day_value) and not np.isclose(same_day_value, shifted_value, atol=1e-10) and np.isclose(aligned_value, same_day_value, atol=1e-10):
            same_day_uses.append(str(sample_date.date()))
    passed = not mismatches and not same_day_uses
    details = "aligned daily inputs use previous-day closes" if passed else f"shift mismatches={mismatches}, same_day_uses={same_day_uses}"
    return _make_check("no_future_leakage_daily", passed, details)


def _validate_target_alignment(dataset: pd.DataFrame, raw_data: RawDataBundle) -> ValidationCheck:
    raw_wti = raw_data.daily_prices["wti_spot"].astype("float64")
    trading_wti = raw_wti.dropna()
    expected_targets: dict[str, pd.Series] = {}
    valid_1d = raw_wti.shift(-1).gt(0.0) & raw_wti.gt(0.0)
    expected_1d = pd.Series(np.nan, index=raw_wti.index, dtype="float64")
    expected_1d.loc[valid_1d] = np.log(raw_wti.shift(-1).loc[valid_1d] / raw_wti.loc[valid_1d])
    expected_targets["target_return_1d"] = expected_1d

    valid_5d = trading_wti.shift(-5).gt(0.0) & trading_wti.gt(0.0)
    expected_5d = pd.Series(np.nan, index=trading_wti.index, dtype="float64")
    expected_5d.loc[valid_5d] = np.log(trading_wti.shift(-5).loc[valid_5d] / trading_wti.loc[valid_5d])
    expected_targets["target_return_5d"] = expected_5d.reindex(raw_wti.index)

    sample_dates = [date for date in dataset.index[:10] if date in raw_wti.index]
    mismatches = []
    for sample_date in sample_dates:
        for column, expected in expected_targets.items():
            actual_value = dataset.at[sample_date, column]
            expected_value = expected.at[sample_date]
            if pd.isna(actual_value) and pd.isna(expected_value):
                continue
            if not np.isclose(actual_value, expected_value, atol=1e-10):
                mismatches.append(f"{sample_date.date()}:{column}")
    passed = not mismatches
    details = "targets use unshifted raw WTI prices" if passed else f"target mismatches={mismatches}"
    return _make_check("target_alignment", passed, details)


def _validate_weekly_release(raw_data: RawDataBundle, aligned_data: pd.DataFrame) -> ValidationCheck:
    weekly_series = raw_data.weekly_petroleum["crude_stocks_total"].dropna()
    for position in range(1, len(weekly_series)):
        week_ending = weekly_series.index[position]
        release_date = week_ending + pd.Timedelta(days=5)
        if release_date not in aligned_data.index or release_date.dayofweek != 2:
            continue
        previous_dates = aligned_data.index[aligned_data.index < release_date]
        monday = release_date - pd.Timedelta(days=2)
        tuesday = release_date - pd.Timedelta(days=1)
        if monday not in aligned_data.index or tuesday not in aligned_data.index:
            continue
        current_value = weekly_series.iloc[position]
        previous_value = weekly_series.iloc[position - 1]
        passed = (
            np.isclose(aligned_data.at[monday, "crude_stocks_total"], previous_value, atol=1e-10)
            and np.isclose(aligned_data.at[tuesday, "crude_stocks_total"], previous_value, atol=1e-10)
            and np.isclose(aligned_data.at[release_date, "crude_stocks_total"], current_value, atol=1e-10)
        )
        details = f"release_date={release_date.date()}" if passed else f"weekly leak detected at {release_date.date()}"
        return _make_check("weekly_release_lag", passed, details)
    return _make_check("weekly_release_lag", False, "no suitable Wednesday release date found for validation")


def _validate_monthly_lag(raw_data: RawDataBundle, aligned_data: pd.DataFrame) -> ValidationCheck:
    monthly_series = raw_data.monthly_fundamentals["crude_imports"].dropna()
    for position in range(1, len(monthly_series)):
        month = monthly_series.index[position]
        release_date = month + pd.DateOffset(months=2)
        release_candidates = aligned_data.index[aligned_data.index >= release_date]
        if release_candidates.empty:
            continue
        effective_release = release_candidates[0]
        previous_dates = aligned_data.index[aligned_data.index < effective_release]
        if previous_dates.empty:
            continue
        prior_trading_day = previous_dates[-1]
        current_value = monthly_series.iloc[position]
        previous_value = monthly_series.iloc[position - 1]
        passed = (
            np.isclose(aligned_data.at[prior_trading_day, "crude_imports"], previous_value, atol=1e-10)
            and np.isclose(aligned_data.at[effective_release, "crude_imports"], current_value, atol=1e-10)
        )
        details = f"release_date={effective_release.date()}" if passed else f"monthly leak detected at {effective_release.date()}"
        return _make_check("monthly_release_lag", passed, details)
    return _make_check("monthly_release_lag", False, "no suitable monthly release date found for validation")


def validate_dataset(
    dataset: pd.DataFrame,
    raw_data: RawDataBundle,
    aligned_data: pd.DataFrame,
    expected_row_range: tuple[int, int] = (2500, 2800),
    correlation_threshold: float = 0.999,
) -> ValidationReport:
    """Run the required validation checks over the final dataset."""
    missing_targets = [column for column in TARGET_COLUMNS if column not in dataset.columns]
    target_columns_present = _make_check(
        "target_columns_present",
        not missing_targets,
        "all target columns present" if not missing_targets else f"missing_targets={missing_targets}",
    )

    feature_na_count = int(dataset[FEATURE_COLUMNS].isna().sum().sum())
    no_feature_nan = _make_check(
        "no_nan_in_features",
        feature_na_count == 0,
        f"feature_nan_count={feature_na_count}",
    )

    target_nan_passed = True
    target_nan_details: list[str] = []
    expected_targets = build_targets(raw_data.daily_prices, dataset.index)
    if not dataset.empty:
        for column in TARGET_RETURN_COLUMNS:
            if column not in dataset.columns:
                continue
            expected_nan_mask = expected_targets[column].isna()
            actual_nan_mask = dataset[column].isna()
            mismatch_mask = expected_nan_mask != actual_nan_mask
            if bool(mismatch_mask.any()):
                target_nan_passed = False
                bad_dates = [str(date.date()) for date in dataset.index[mismatch_mask][:10]]
                target_nan_details.append(f"{column} nan_mismatch={bad_dates}")
        for column in TARGET_DIRECTION_COLUMNS:
            if column not in dataset.columns:
                continue
            paired_return = column.replace("direction", "return")
            mismatch_mask = dataset[column].isna() != dataset[paired_return].isna()
            if bool(mismatch_mask.any()):
                target_nan_passed = False
                bad_dates = [str(date.date()) for date in dataset.index[mismatch_mask][:10]]
                target_nan_details.append(f"{column} nan_mismatch={bad_dates}")
    target_nan_check = _make_check(
        "target_nan_policy",
        target_nan_passed,
        "target NaN placement is valid" if target_nan_passed else "; ".join(target_nan_details),
    )

    daily_shift = _validate_daily_shift(dataset, raw_data, aligned_data)
    target_alignment = _validate_target_alignment(dataset, raw_data)
    weekly_release = _validate_weekly_release(raw_data, aligned_data)
    monthly_release = _validate_monthly_lag(raw_data, aligned_data)

    ranges_passed = (
        dataset["days_of_supply"].between(15.0, 50.0).all()
        and dataset["refinery_utilization"].between(50.0, 100.0).all()
        and dataset["realized_vol_20d"].between(0.0, 3.5).all()
        and dataset["vol_regime"].between(0.0, 5.0).all()
        and dataset["log_return_1d"].between(-0.50, 0.50).all()
        and dataset["month_sin"].between(-1.0, 1.0).all()
        and dataset["month_cos"].between(-1.0, 1.0).all()
        and dataset["day_of_week"].isin([0, 1, 2, 3, 4]).all()
    )
    plausible_ranges = _make_check("plausible_feature_ranges", ranges_passed, "all checked feature ranges are plausible")

    row_count_passed = expected_row_range[0] <= len(dataset) <= expected_row_range[1]
    row_count = _make_check(
        "row_count_reasonable",
        row_count_passed,
        f"rows={len(dataset)} expected_range={expected_row_range}",
    )

    continuity = dataset.index.to_series().diff().dropna().dt.days
    no_future_dates = bool((dataset.index <= pd.Timestamp.today().normalize()).all())
    continuity_passed = continuity.le(45).all() and no_future_dates
    date_continuity = _make_check(
        "date_continuity",
        continuity_passed,
        f"max_gap_days={int(continuity.max()) if not continuity.empty else 0} no_future_dates={no_future_dates}",
    )

    suspicious: dict[str, float] = {}
    for target_column in TARGET_RETURN_COLUMNS:
        if target_column not in dataset.columns:
            continue
        correlations = dataset[FEATURE_COLUMNS].corrwith(dataset[target_column]).abs().fillna(0.0)
        for column, correlation in correlations.items():
            feature_values = dataset[column].to_numpy(dtype=float, copy=False)
            target_values = dataset[target_column].to_numpy(dtype=float, copy=False)
            same_values = np.isclose(feature_values, target_values, atol=1e-12, rtol=1e-9, equal_nan=False)
            if bool(same_values.all()) or correlation > correlation_threshold:
                suspicious[f"{column}::{target_column}"] = float(correlation)
    correlation_sanity = _make_check(
        "feature_target_correlation_sanity",
        not suspicious,
        "no suspicious correlations" if not suspicious else suspicious.__repr__(),
    )

    checks = {
        target_columns_present.name: target_columns_present,
        no_feature_nan.name: no_feature_nan,
        target_nan_check.name: target_nan_check,
        daily_shift.name: daily_shift,
        target_alignment.name: target_alignment,
        weekly_release.name: weekly_release,
        monthly_release.name: monthly_release,
        plausible_ranges.name: plausible_ranges,
        row_count.name: row_count,
        date_continuity.name: date_continuity,
        correlation_sanity.name: correlation_sanity,
    }
    return ValidationReport(checks=checks)
