"""CLI entry point for Module 2 preprocessing."""

from __future__ import annotations

from module1_data_ingestion import load_settings
from module1_data_ingestion.utils.logger import configure_logging
from module2_preprocessing.dataset_builder import build_dataset, format_summary


def main() -> None:
    """Execute Module 2 preprocessing and print the pipeline summary."""
    settings = load_settings()
    configure_logging(settings["logging"]["level"], settings["logging"].get("file"))
    result = build_dataset()
    print(format_summary(result))


if __name__ == "__main__":
    main()
