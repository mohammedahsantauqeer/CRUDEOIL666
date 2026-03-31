"""Standalone resumable EIA historical backfill utility."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Iterable

import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from module1_data_ingestion import load_settings


TARGET_START = "2008-01-01"
CHUNK_MONTHS = 3
MAX_RETRIES = 5
INITIAL_BACKOFF = 30
BACKOFF_MULTIPLIER = 2
REQUEST_TIMEOUT = 90
DELAY_BETWEEN_CHUNKS = 5
DELAY_BETWEEN_SERIES = 15
BACKFILL_SOURCE = "eia_backfill"
COMPLETED_STATUSES = {"success", "empty", "already_present"}


@dataclass(frozen=True)
class BackfillSeriesConfig:
    endpoint: str
    frequency: str
    facets: dict[str, str]
    table: str
    date_column: str
    value_column: str


EIA_SERIES: dict[str, BackfillSeriesConfig] = {
    "wti_spot": BackfillSeriesConfig(
        endpoint="petroleum/pri/spt/data/",
        frequency="daily",
        facets={"series": "RWTC"},
        table="daily_prices",
        date_column="date",
        value_column="wti_spot",
    ),
    "brent_spot": BackfillSeriesConfig(
        endpoint="petroleum/pri/spt/data/",
        frequency="daily",
        facets={"series": "RBRTE"},
        table="daily_prices",
        date_column="date",
        value_column="brent_spot",
    ),
    "crude_stocks_total": BackfillSeriesConfig(
        endpoint="petroleum/stoc/wstk/data/",
        frequency="weekly",
        facets={"series": "WCESTUS1"},
        table="weekly_petroleum",
        date_column="week_ending",
        value_column="crude_stocks_total",
    ),
    "cushing_stocks": BackfillSeriesConfig(
        endpoint="petroleum/stoc/wstk/data/",
        frequency="weekly",
        facets={"series": "W_EPC0_SAX_YCUOK_MBBL"},
        table="weekly_petroleum",
        date_column="week_ending",
        value_column="cushing_stocks",
    ),
    "refinery_utilization": BackfillSeriesConfig(
        endpoint="petroleum/pnp/wiup/data/",
        frequency="weekly",
        facets={"series": "WPULEUS3"},
        table="weekly_petroleum",
        date_column="week_ending",
        value_column="refinery_utilization",
    ),
    "crude_production_weekly": BackfillSeriesConfig(
        endpoint="petroleum/sum/sndw/data/",
        frequency="weekly",
        facets={"series": "WCRFPUS2"},
        table="weekly_petroleum",
        date_column="week_ending",
        value_column="crude_production_weekly",
    ),
    "crude_production": BackfillSeriesConfig(
        endpoint="petroleum/crd/crpdn/data/",
        frequency="monthly",
        facets={"series": "MCRFPUS2"},
        table="monthly_fundamentals",
        date_column="month",
        value_column="crude_production",
    ),
    "crude_imports": BackfillSeriesConfig(
        endpoint="petroleum/move/imp/data/",
        frequency="monthly",
        facets={"series": "MCRIMUS1"},
        table="monthly_fundamentals",
        date_column="month",
        value_column="crude_imports",
    ),
    "crude_exports": BackfillSeriesConfig(
        endpoint="petroleum/move/exp/data/",
        frequency="monthly",
        facets={"series": "MCREXUS1"},
        table="monthly_fundamentals",
        date_column="month",
        value_column="crude_exports",
    ),
}


def utc_timestamp() -> str:
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--series",
        nargs="+",
        choices=sorted(EIA_SERIES),
        help="Restrict the run to one or more specific EIA series.",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Process at most this many pending chunks per series for smoke testing.",
    )
    parser.add_argument(
        "--no-delay",
        action="store_true",
        help="Disable chunk and series delays for a quick smoke test.",
    )
    return parser.parse_args()


def open_connection(db_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row
    return connection


def fetch_scalar(connection: sqlite3.Connection, query: str, parameters: Iterable[Any]) -> Any:
    row = connection.execute(query, tuple(parameters)).fetchone()
    if row is None:
        return None
    return row[0]


def get_earliest_date(connection: sqlite3.Connection, config: BackfillSeriesConfig) -> date | None:
    value = fetch_scalar(
        connection,
        f"SELECT MIN({config.date_column}) FROM {config.table} WHERE {config.value_column} IS NOT NULL",
        (),
    )
    if value is None:
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date()


def get_latest_date(connection: sqlite3.Connection, config: BackfillSeriesConfig) -> date | None:
    value = fetch_scalar(
        connection,
        f"SELECT MAX({config.date_column}) FROM {config.table} WHERE {config.value_column} IS NOT NULL",
        (),
    )
    if value is None:
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date()


def build_url(base_url: str, config: BackfillSeriesConfig) -> str:
    return base_url.rstrip("/") + "/" + config.endpoint


def build_params(
    api_key: str,
    config: BackfillSeriesConfig,
    start_date: date,
    end_date: date,
    offset: int = 0,
    length: int = 5000,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "api_key": api_key,
        "frequency": config.frequency,
        "data[0]": "value",
        "start": start_date.strftime("%Y-%m-%d"),
        "end": end_date.strftime("%Y-%m-%d"),
        "offset": offset,
        "length": length,
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
    }
    for facet_name, facet_value in config.facets.items():
        params[f"facets[{facet_name}][]"] = facet_value
    return params


def normalize_period(raw_period: str, frequency: str) -> str | None:
    if not raw_period:
        return None
    normalized = raw_period
    if frequency == "monthly" and len(raw_period) == 7:
        normalized = f"{raw_period}-01"
    elif frequency == "monthly" and len(raw_period) == 4:
        normalized = f"{raw_period}-01-01"
    timestamp = pd.to_datetime(normalized, errors="coerce")
    if pd.isna(timestamp):
        return None
    return timestamp.strftime("%Y-%m-%d")


def parse_records(records: list[dict[str, Any]], config: BackfillSeriesConfig) -> pd.DataFrame:
    parsed_rows: list[dict[str, Any]] = []
    for record in records:
        normalized_date = normalize_period(str(record.get("period", "")), config.frequency)
        if normalized_date is None:
            continue
        raw_value = record.get("value")
        if raw_value in {None, ".", ""}:
            value = pd.NA
        else:
            value = float(raw_value)
        parsed_rows.append({"date": normalized_date, "value": value})
    frame = pd.DataFrame(parsed_rows, columns=["date", "value"])
    if frame.empty:
        return frame
    return frame.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)


def generate_chunks(start_date: date, end_date: date, chunk_months: int = CHUNK_MONTHS) -> list[tuple[date, date]]:
    chunks: list[tuple[date, date]] = []
    start_ts = pd.Timestamp(start_date)
    current_end = pd.Timestamp(end_date)
    while current_end >= start_ts:
        current_start = current_end - pd.DateOffset(months=chunk_months) + pd.Timedelta(days=1)
        if current_start < start_ts:
            current_start = start_ts
        chunks.append((current_start.date(), current_end.date()))
        current_end = current_start - pd.Timedelta(days=1)
    return chunks


def chunk_log_key(series_name: str, chunk_start: date, chunk_end: date) -> str:
    return f"{series_name}|{chunk_start.isoformat()}|{chunk_end.isoformat()}"


def chunk_logged_complete(
    connection: sqlite3.Connection,
    series_name: str,
    chunk_start: date,
    chunk_end: date,
) -> bool:
    key = chunk_log_key(series_name, chunk_start, chunk_end)
    placeholders = ", ".join("?" for _ in COMPLETED_STATUSES)
    row = connection.execute(
        f"""
        SELECT 1
        FROM ingestion_log
        WHERE source = ? AND series_key = ? AND status IN ({placeholders})
        LIMIT 1
        """,
        (BACKFILL_SOURCE, key, *sorted(COMPLETED_STATUSES)),
    ).fetchone()
    return row is not None


def chunk_has_values(
    connection: sqlite3.Connection,
    config: BackfillSeriesConfig,
    chunk_start: date,
    chunk_end: date,
) -> int:
    count = fetch_scalar(
        connection,
        f"""
        SELECT COUNT({config.value_column})
        FROM {config.table}
        WHERE {config.value_column} IS NOT NULL
          AND {config.date_column} >= ?
          AND {config.date_column} <= ?
        """,
        (chunk_start.isoformat(), chunk_end.isoformat()),
    )
    return int(count or 0)


def expected_points(config: BackfillSeriesConfig, chunk_start: date, chunk_end: date) -> int:
    if config.frequency == "monthly":
        return len(pd.date_range(chunk_start, chunk_end, freq="MS"))
    if config.frequency == "weekly":
        return len(pd.date_range(chunk_start, chunk_end, freq="W-FRI"))
    if config.frequency == "daily":
        return len(pd.date_range(chunk_start, chunk_end, freq="B"))
    raise ValueError(f"Unsupported frequency: {config.frequency}")


def chunk_is_complete(
    connection: sqlite3.Connection,
    config: BackfillSeriesConfig,
    chunk_start: date,
    chunk_end: date,
) -> bool:
    present = chunk_has_values(connection, config, chunk_start, chunk_end)
    expected = expected_points(config, chunk_start, chunk_end)
    if expected == 0:
        return True
    if config.frequency == "daily":
        return present >= max(1, int(expected * 0.8))
    return present >= expected


def get_pending_chunks(connection: sqlite3.Connection, series_name: str, config: BackfillSeriesConfig) -> list[tuple[date, date]]:
    target_start = datetime.strptime(TARGET_START, "%Y-%m-%d").date()
    latest_existing = get_latest_date(connection, config) or date.today()
    if latest_existing < target_start:
        latest_existing = date.today()

    pending: list[tuple[date, date]] = []
    for chunk_start, chunk_end in generate_chunks(target_start, latest_existing):
        if chunk_logged_complete(connection, series_name, chunk_start, chunk_end):
            continue
        if chunk_is_complete(connection, config, chunk_start, chunk_end):
            continue
        pending.append((chunk_start, chunk_end))
    return pending


def fetch_chunk(
    session: requests.Session,
    api_key: str,
    base_url: str,
    series_name: str,
    config: BackfillSeriesConfig,
    start_date: date,
    end_date: date,
) -> pd.DataFrame | None:
    url = build_url(base_url, config)
    params = build_params(api_key, config, start_date, end_date)
    start_str = start_date.isoformat()
    end_str = end_date.isoformat()

    for retry in range(MAX_RETRIES):
        try:
            response = session.get(url, params=params, timeout=REQUEST_TIMEOUT)
            if response.status_code == 200:
                payload = response.json()
                records = payload.get("response", {}).get("data", [])
                if not records:
                    print(f"    empty response for {start_str} to {end_str}")
                    return pd.DataFrame(columns=["date", "value"])
                frame = parse_records(records, config)
                print(f"    fetched {len(frame)} rows for {start_str} to {end_str}")
                return frame

            if response.status_code in {429, 500, 502, 503, 504}:
                wait_seconds = INITIAL_BACKOFF * (BACKOFF_MULTIPLIER ** retry)
                print(
                    f"    HTTP {response.status_code} for {series_name} {start_str} to {end_str}; "
                    f"retry {retry + 1}/{MAX_RETRIES} in {wait_seconds}s"
                )
                time.sleep(wait_seconds)
                continue

            wait_seconds = INITIAL_BACKOFF * (BACKOFF_MULTIPLIER ** retry)
            print(
                f"    HTTP {response.status_code} for {series_name} {start_str} to {end_str}: "
                f"{response.text[:200]!r}; retry {retry + 1}/{MAX_RETRIES} in {wait_seconds}s"
            )
            time.sleep(wait_seconds)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as error:
            wait_seconds = INITIAL_BACKOFF * (BACKOFF_MULTIPLIER ** retry)
            print(
                f"    {type(error).__name__} for {series_name} {start_str} to {end_str}; "
                f"retry {retry + 1}/{MAX_RETRIES} in {wait_seconds}s"
            )
            time.sleep(wait_seconds)
        except (ValueError, TypeError, requests.RequestException) as error:
            wait_seconds = INITIAL_BACKOFF * (BACKOFF_MULTIPLIER ** retry)
            print(
                f"    {type(error).__name__} for {series_name} {start_str} to {end_str}: {error}; "
                f"retry {retry + 1}/{MAX_RETRIES} in {wait_seconds}s"
            )
            time.sleep(wait_seconds)

    print(f"    failed after {MAX_RETRIES} retries for {start_str} to {end_str}")
    return None


def write_chunk_to_db(connection: sqlite3.Connection, config: BackfillSeriesConfig, frame: pd.DataFrame) -> int:
    if frame.empty:
        return 0

    timestamp = utc_timestamp()
    rows_written = 0
    cursor = connection.cursor()

    for _, row in frame.iterrows():
        raw_date = row["date"]
        raw_value = row["value"]
        if raw_value is None or pd.isna(raw_value):
            continue

        existing = cursor.execute(
            f"SELECT 1 FROM {config.table} WHERE {config.date_column} = ?",
            (raw_date,),
        ).fetchone()
        if existing is not None:
            cursor.execute(
                f"UPDATE {config.table} SET {config.value_column} = ?, updated_at = ? WHERE {config.date_column} = ?",
                (float(raw_value), timestamp, raw_date),
            )
        else:
            cursor.execute(
                f"""
                INSERT INTO {config.table} ({config.date_column}, {config.value_column}, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (raw_date, float(raw_value), timestamp, timestamp),
            )
        rows_written += 1

    connection.commit()
    return rows_written


def log_chunk(
    connection: sqlite3.Connection,
    series_name: str,
    chunk_start: date,
    chunk_end: date,
    records_fetched: int,
    records_inserted: int,
    status: str,
    error_message: str | None = None,
) -> None:
    connection.execute(
        """
        INSERT INTO ingestion_log (
            run_timestamp, source, series_key, records_fetched,
            records_inserted, status, error_message
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            utc_timestamp(),
            BACKFILL_SOURCE,
            chunk_log_key(series_name, chunk_start, chunk_end),
            records_fetched,
            records_inserted,
            status,
            error_message,
        ),
    )
    connection.commit()


def resolve_api_key(settings: dict[str, Any]) -> str | None:
    return (
        settings.get("api_keys", {}).get("eia")
        or settings.get("eia", {}).get("api_key")
        or settings.get("eia_api_key")
        or os.environ.get("EIA_API_KEY")
    )


def verify_series(connection: sqlite3.Connection, series_name: str, config: BackfillSeriesConfig) -> tuple[date | None, int]:
    earliest = get_earliest_date(connection, config)
    remaining = len(get_pending_chunks(connection, series_name, config))
    return earliest, remaining


def run_backfill(
    db_path: Path,
    api_key: str,
    base_url: str,
    selected_series: list[str] | None = None,
    max_chunks: int | None = None,
    no_delay: bool = False,
) -> bool:
    series_names = selected_series or list(EIA_SERIES.keys())
    total_rows = 0
    failed_chunks: list[dict[str, str]] = []
    target_start = datetime.strptime(TARGET_START, "%Y-%m-%d").date()

    print("=" * 70)
    print("EIA HISTORICAL BACKFILL")
    print(f"target start: {TARGET_START}")
    print(f"database: {db_path}")
    print(f"chunk size: {CHUNK_MONTHS} months")
    print(f"max retries: {MAX_RETRIES}")
    print(f"selected series: {', '.join(series_names)}")
    if max_chunks is not None:
        print(f"max chunks per series: {max_chunks}")
    print("=" * 70)

    session = requests.Session()
    with open_connection(db_path) as connection:
        for index, series_name in enumerate(series_names, start=1):
            config = EIA_SERIES[series_name]
            earliest = get_earliest_date(connection, config)
            latest = get_latest_date(connection, config)
            pending_chunks = get_pending_chunks(connection, series_name, config)

            print()
            print("-" * 70)
            print(f"series {index}/{len(series_names)}: {series_name}")
            print(f"  table: {config.table}.{config.value_column}")
            print(f"  endpoint: {config.endpoint}")
            print(f"  earliest existing: {earliest}")
            print(f"  latest existing: {latest}")
            print(f"  pending chunks: {len(pending_chunks)}")

            if not pending_chunks:
                if earliest is not None and earliest <= target_start:
                    print(f"  already complete back to {TARGET_START}")
                else:
                    print("  no pending chunks detected")
                continue

            if max_chunks is not None:
                pending_chunks = pending_chunks[:max_chunks]
                print(f"  limited to first {len(pending_chunks)} pending chunks for this run")

            series_rows = 0
            for chunk_number, (chunk_start, chunk_end) in enumerate(pending_chunks, start=1):
                print(f"  chunk {chunk_number}/{len(pending_chunks)}: {chunk_start} to {chunk_end}")

                if chunk_logged_complete(connection, series_name, chunk_start, chunk_end):
                    print("    already logged as complete, skipping")
                    continue
                if chunk_is_complete(connection, config, chunk_start, chunk_end):
                    log_chunk(connection, series_name, chunk_start, chunk_end, 0, 0, "already_present")
                    print("    values already present, skipping")
                    continue

                frame = fetch_chunk(session, api_key, base_url, series_name, config, chunk_start, chunk_end)
                if frame is None:
                    failed_chunks.append(
                        {
                            "series": series_name,
                            "start": chunk_start.isoformat(),
                            "end": chunk_end.isoformat(),
                        }
                    )
                    log_chunk(
                        connection,
                        series_name,
                        chunk_start,
                        chunk_end,
                        0,
                        0,
                        "failed",
                        f"fetch failed after {MAX_RETRIES} retries",
                    )
                    print("    skipped after max retries; rerun later to retry this chunk")
                    continue

                if frame.empty:
                    log_chunk(connection, series_name, chunk_start, chunk_end, 0, 0, "empty")
                    print("    no rows returned for this chunk")
                else:
                    rows_written = write_chunk_to_db(connection, config, frame)
                    log_chunk(
                        connection,
                        series_name,
                        chunk_start,
                        chunk_end,
                        len(frame),
                        rows_written,
                        "success",
                    )
                    total_rows += rows_written
                    series_rows += rows_written
                    print(f"    wrote {rows_written} rows")

                if not no_delay:
                    time.sleep(DELAY_BETWEEN_CHUNKS)

            print(f"  series rows written this run: {series_rows}")
            if index < len(series_names) and not no_delay:
                print(f"  sleeping {DELAY_BETWEEN_SERIES}s before next series")
                time.sleep(DELAY_BETWEEN_SERIES)

        print()
        print("=" * 70)
        print("BACKFILL SUMMARY")
        print(f"rows written this run: {total_rows}")
        if failed_chunks:
            print(f"failed chunks: {len(failed_chunks)}")
            for failed in failed_chunks:
                print(f"  {failed['series']}: {failed['start']} to {failed['end']}")
            print("rerun this script to retry only the remaining missing chunks")
        else:
            print("no failed chunks in this run")

        print()
        print("VERIFICATION")
        all_complete = True
        for series_name in series_names:
            earliest, remaining = verify_series(connection, series_name, EIA_SERIES[series_name])
            status = "OK" if remaining == 0 else "PENDING"
            if remaining != 0:
                all_complete = False
            print(f"  {status:<7} {series_name:<24} earliest={earliest} remaining_chunks={remaining}")

    return all_complete and not failed_chunks


def main() -> int:
    args = parse_args()
    settings = load_settings(PROJECT_ROOT / "config" / "settings.yaml")
    api_key = resolve_api_key(settings)
    if not api_key:
        print("could not find EIA API key in settings or environment")
        return 1

    base_url = str(settings.get("eia", {}).get("base_url", "https://api.eia.gov/v2/"))
    db_path = PROJECT_ROOT / "data" / "crude_oil.db"
    if not db_path.exists():
        print(f"database not found: {db_path}")
        return 1

    success = run_backfill(
        db_path=db_path,
        api_key=api_key,
        base_url=base_url,
        selected_series=args.series,
        max_chunks=args.max_chunks,
        no_delay=args.no_delay,
    )
    if success:
        print()
        print("backfill utility completed with no pending chunks for the selected series")
        return 0
    print()
    print("backfill utility finished with remaining pending or failed chunks")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())