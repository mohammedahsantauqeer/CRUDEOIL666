"""Database initialization script."""

from __future__ import annotations

from module1_data_ingestion import load_settings
from module1_data_ingestion.storage.database import DatabaseManager


def main(reset: bool = False) -> None:
    """Initialize or optionally reset the SQLite database."""
    settings = load_settings()
    db_path = settings["database"]["path"]
    with DatabaseManager(db_path) as database:
        if reset:
            database.reset_database()
        else:
            database.initialize()


if __name__ == "__main__":
    main()