"""Module 1 data ingestion package."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent


def load_settings(settings_path: Path | None = None) -> dict[str, Any]:
    """Load project settings from YAML and environment variables from .env."""
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    resolved_path = settings_path or PROJECT_ROOT / "config" / "settings.yaml"
    with resolved_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}
