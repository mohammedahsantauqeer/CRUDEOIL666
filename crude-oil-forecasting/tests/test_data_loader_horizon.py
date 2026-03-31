"""Additional horizon-aware tests for the Module 3 data loader."""

from __future__ import annotations

import pandas as pd

from module3_models.data_loader import load_features


def test_loader_default_is_1d() -> None:
    """Verify calling the tuple loader without target overrides uses the 1-day target."""
    _, y, _, _ = load_features()

    assert y.name == "target_return_1d"
    assert len(y) > 0


def test_loader_accepts_5d() -> None:
    """Verify the tuple loader can select the 5-day target columns."""
    _, y_5d, y_dir_5d, _ = load_features(
        target_column="target_return_5d",
        direction_column="target_direction_5d",
    )
    _, y_1d, _, _ = load_features()

    assert len(y_5d.dropna()) > 0
    assert y_dir_5d.name == "target_direction_5d"
    assert float(y_5d.dropna().std()) > float(y_1d.dropna().std())
