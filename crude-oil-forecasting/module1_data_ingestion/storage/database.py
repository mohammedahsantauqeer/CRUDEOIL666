"""SQLite connection management and persistence helpers."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from module1_data_ingestion import PROJECT_ROOT


class DatabaseManager:
    """Context-managed SQLite database access for ingestion workloads."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self.connection: sqlite3.Connection | None = None

    def __enter__(self) -> "DatabaseManager":
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.db_path)
        self.connection.row_factory = sqlite3.Row
        return self

    def __exit__(self, exc_type: Any, exc: Any, exc_tb: Any) -> None:
        if self.connection is None:
            return
        try:
            if exc_type is None:
                self.connection.commit()
            else:
                self.connection.rollback()
        finally:
            self.connection.close()
            self.connection = None

    @property
    def conn(self) -> sqlite3.Connection:
        """Return the active SQLite connection."""
        if self.connection is None:
            raise RuntimeError("Database connection is not open.")
        return self.connection

    def initialize(self, schema_path: str | Path | None = None) -> None:
        """Initialize the database schema."""
        resolved_schema = Path(schema_path or PROJECT_ROOT / "module1_data_ingestion" / "storage" / "schema.sql")
        script = resolved_schema.read_text(encoding="utf-8")
        self.conn.executescript(script)
        self.conn.commit()

    def execute(self, query: str, parameters: Iterable[Any] | None = None) -> sqlite3.Cursor:
        """Execute a parameterized query and return the cursor."""
        cursor = self.conn.execute(query, tuple(parameters or ()))
        return cursor

    def fetch_one(self, query: str, parameters: Iterable[Any] | None = None) -> sqlite3.Row | None:
        """Fetch a single row for a parameterized query."""
        return self.execute(query, parameters).fetchone()

    def fetch_all(self, query: str, parameters: Iterable[Any] | None = None) -> list[sqlite3.Row]:
        """Fetch all rows for a parameterized query."""
        return self.execute(query, parameters).fetchall()

    def get_latest_date(self, table_name: str, date_column: str, value_column: str | None = None) -> str | None:
        """Return the latest date value from a table, optionally constrained to non-null values in one column."""
        query = f"SELECT MAX({date_column}) AS latest_date FROM {table_name}"
        parameters: list[Any] = []
        if value_column is not None:
            query += f" WHERE {value_column} IS NOT NULL"
        row = self.fetch_one(query, parameters)
        if row is None:
            return None
        return row["latest_date"]

    def get_earliest_date(self, table_name: str, date_column: str, value_column: str | None = None) -> str | None:
        """Return the earliest date value from a table, optionally constrained to non-null values in one column."""
        query = f"SELECT MIN({date_column}) AS earliest_date FROM {table_name}"
        parameters: list[Any] = []
        if value_column is not None:
            query += f" WHERE {value_column} IS NOT NULL"
        row = self.fetch_one(query, parameters)
        if row is None:
            return None
        return row["earliest_date"]

    def _get_conflict_column(self, table_name: str) -> str:
        """Return the primary key column used for upserts for supported tables."""
        mapping = {
            "daily_prices": "date",
            "weekly_petroleum": "week_ending",
            "monthly_fundamentals": "month",
            "treasury_yields": "date",
        }
        try:
            return mapping[table_name]
        except KeyError as error:
            raise ValueError(f"Unsupported table for upsert: {table_name}") from error

    def upsert_dataframe(self, table_name: str, frame: pd.DataFrame, chunk_size: int = 500) -> int:
        """Upsert rows from a DataFrame into a table using ON CONFLICT UPDATE."""
        if frame.empty:
            return 0

        records = frame.where(pd.notnull(frame), None).to_dict(orient="records")
        columns = list(frame.columns)
        placeholders = ", ".join("?" for _ in columns)
        conflict_column = self._get_conflict_column(table_name)
        update_columns = [column for column in columns if column not in {conflict_column, "created_at"}]
        update_clause_parts = []
        for column in update_columns:
            if column == "updated_at":
                update_clause_parts.append(f"{column}=excluded.{column}")
            else:
                update_clause_parts.append(f"{column}=COALESCE(excluded.{column}, {table_name}.{column})")
        update_clause = ", ".join(update_clause_parts)

        sql = (
            f"INSERT INTO {table_name} ({', '.join(columns)}) VALUES ({placeholders}) "
            f"ON CONFLICT({conflict_column}) DO UPDATE SET {update_clause}"
        )

        inserted = 0
        for start in range(0, len(records), chunk_size):
            chunk = records[start : start + chunk_size]
            values = [tuple(record[column] for column in columns) for record in chunk]
            self.conn.executemany(sql, values)
            inserted += len(chunk)
        self.conn.commit()
        return inserted

    def log_ingestion(
        self,
        source: str,
        series_key: str,
        records_fetched: int,
        records_inserted: int,
        status: str,
        error_message: str | None = None,
        run_timestamp: str | None = None,
    ) -> None:
        """Write an ingestion audit record."""
        timestamp = run_timestamp or datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        self.execute(
            """
            INSERT INTO ingestion_log (
                run_timestamp, source, series_key, records_fetched,
                records_inserted, status, error_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                source,
                series_key,
                records_fetched,
                records_inserted,
                status,
                error_message,
            ),
        )
        self.conn.commit()

    def reset_database(self, schema_path: str | Path | None = None) -> None:
        """Drop all known tables and reinitialize the schema."""
        for table_name in [
            "daily_prices",
            "weekly_petroleum",
            "monthly_fundamentals",
            "treasury_yields",
            "ingestion_log",
        ]:
            self.execute(f"DROP TABLE IF EXISTS {table_name}")
        self.conn.commit()
        self.initialize(schema_path=schema_path)
