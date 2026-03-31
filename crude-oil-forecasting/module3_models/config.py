"""Module 3 configuration constants."""

from __future__ import annotations


TRAIN_WINDOW = 504
TEST_WINDOW = 21
STEP_SIZE = 21
LSTM_SEQUENCE_LENGTH = 30
VALIDATION_FRACTION = 0.1

FEATURE_COLUMNS = [
    "inventory_change_wow",
    "cushing_change_wow",
    "days_of_supply",
    "refinery_utilization",
    "production_change_wow",
    "net_imports_change_mom",
    "log_return_1d",
    "log_return_5d",
    "price_vs_sma50",
    "realized_vol_20d",
    "vol_regime",
    "basis",
    "ovx",
    "usd_change_20d",
    "real_rate",
    "vix",
    "sp500_return_20d",
    "month_sin",
    "month_cos",
    "day_of_week",
]

TARGET_COLUMN = "target_return_1d"
DIRECTION_COLUMN = "target_direction_1d"

HORIZONS = {
    "1d": {
        "target_column": TARGET_COLUMN,
        "direction_column": DIRECTION_COLUMN,
        "output_dir": "data/predictions",
        "model_dir": "models",
        "label": "1-Day",
    },
    "5d": {
        "target_column": "target_return_5d",
        "direction_column": "target_direction_5d",
        "output_dir": "data/predictions_5d",
        "model_dir": "models/models_5d",
        "label": "5-Day",
    },
}

DEFAULT_HORIZON = "1d"
