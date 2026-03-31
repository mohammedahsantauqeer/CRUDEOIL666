"""Tests for the horizon configuration registry."""

from __future__ import annotations

from module3_models.config import DEFAULT_HORIZON, HORIZONS


def test_horizon_config_has_both() -> None:
    """Verify both horizons are configured."""
    assert "1d" in HORIZONS
    assert "5d" in HORIZONS


def test_horizon_output_dirs_are_different() -> None:
    """Verify 1-day and 5-day runs do not write to the same locations."""
    assert HORIZONS["1d"]["output_dir"] != HORIZONS["5d"]["output_dir"]
    assert HORIZONS["1d"]["model_dir"] != HORIZONS["5d"]["model_dir"]


def test_default_horizon_is_1d() -> None:
    """Verify the default behavior remains the 1-day run."""
    assert DEFAULT_HORIZON == "1d"
