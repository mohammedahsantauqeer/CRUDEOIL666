"""Orchestrate end-to-end data ingestion for Module 1."""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd

from module1_data_ingestion import load_settings
from module1_data_ingestion.collectors.eia_collector import EIACollector
from module1_data_ingestion.collectors.futures_collector import FuturesCollector
from module1_data_ingestion.collectors.macro_collector import MacroCollector
from module1_data_ingestion.storage.database import DatabaseManager
from module1_data_ingestion.utils.logger import configure_logging, get_logger


TABLE_SPECS = {
    "daily_prices": {"date_column": "date"},
    "weekly_petroleum": {"date_column": "week_ending"},
    "monthly_fundamentals": {"date_column": "month"},
    "treasury_yields": {"date_column": "date"},
}

SERIES_SPECS = {
    "wti_spot": {"source": "eia", "table": "daily_prices", "date_column": "date", "value_column": "wti_spot", "frequency": "daily"},
    "brent_spot": {"source": "eia", "table": "daily_prices", "date_column": "date", "value_column": "brent_spot", "frequency": "daily"},
    "wti_futures": {"source": "yfinance", "table": "daily_prices", "date_column": "date", "value_column": "wti_futures_close", "frequency": "daily"},
    "brent_futures": {"source": "yfinance", "table": "daily_prices", "date_column": "date", "value_column": "brent_futures_close", "frequency": "daily"},
    "ovx": {"source": "yfinance", "table": "daily_prices", "date_column": "date", "value_column": "ovx", "frequency": "daily"},
    "vix": {"source": "yfinance", "table": "daily_prices", "date_column": "date", "value_column": "vix", "frequency": "daily"},
    "sp500": {"source": "yfinance", "table": "daily_prices", "date_column": "date", "value_column": "sp500_close", "frequency": "daily"},
    "usd_index": {"source": "yfinance", "table": "daily_prices", "date_column": "date", "value_column": "usd_index", "frequency": "daily"},
    "trade_weighted_usd_index": {"source": "fred", "table": "daily_prices", "date_column": "date", "value_column": "trade_weighted_usd_index", "frequency": "daily"},
    "crude_stocks_total": {"source": "eia", "table": "weekly_petroleum", "date_column": "week_ending", "value_column": "crude_stocks_total", "frequency": "weekly"},
    "cushing_stocks": {"source": "eia", "table": "weekly_petroleum", "date_column": "week_ending", "value_column": "cushing_stocks", "frequency": "weekly"},
    "refinery_utilization": {"source": "eia", "table": "weekly_petroleum", "date_column": "week_ending", "value_column": "refinery_utilization", "frequency": "weekly"},
    "crude_production_weekly": {"source": "eia", "table": "weekly_petroleum", "date_column": "week_ending", "value_column": "crude_production_weekly", "frequency": "weekly"},
    "crude_production": {"source": "eia", "table": "monthly_fundamentals", "date_column": "month", "value_column": "crude_production", "frequency": "monthly"},
    "crude_imports": {"source": "eia", "table": "monthly_fundamentals", "date_column": "month", "value_column": "crude_imports", "frequency": "monthly"},
    "crude_exports": {"source": "eia", "table": "monthly_fundamentals", "date_column": "month", "value_column": "crude_exports", "frequency": "monthly"},
    "fed_funds_rate": {"source": "fred", "table": "monthly_fundamentals", "date_column": "month", "value_column": "fed_funds_rate", "frequency": "monthly"},
    "cpi": {"source": "fred", "table": "monthly_fundamentals", "date_column": "month", "value_column": "cpi", "frequency": "monthly"},
    "dgs10": {"source": "fred", "table": "treasury_yields", "date_column": "date", "value_column": "dgs10", "frequency": "daily"},
}


def resolve_end_date(configured_end_date: str | None) -> str:
    """Resolve the configured end date while preventing future requests."""
    capped_today = date.today()
    if not configured_end_date:
        return capped_today.strftime("%Y-%m-%d")
    requested = datetime.strptime(configured_end_date, "%Y-%m-%d").date()
    return min(requested, capped_today).strftime("%Y-%m-%d")


def next_incremental_start(latest_date: str | None, configured_start: str, frequency: str) -> str:
    """Compute the next incremental fetch start date for a table frequency."""
    if latest_date is None:
        return configured_start
    latest = pd.Timestamp(latest_date)
    if frequency == "daily":
        next_date = latest + pd.Timedelta(days=1)
    elif frequency == "weekly":
        next_date = latest + pd.Timedelta(days=7)
    elif frequency == "monthly":
        next_date = latest + pd.offsets.MonthBegin(1)
    else:
        raise ValueError(f"Unsupported frequency: {frequency}")
    return next_date.strftime("%Y-%m-%d")


def should_fetch(start_date: str, end_date: str) -> bool:
    """Return whether a computed incremental date window is valid."""
    return pd.Timestamp(start_date) <= pd.Timestamp(end_date)


def previous_period_end(earliest_date: str, frequency: str) -> str:
    """Return the inclusive end date immediately before the first existing observation."""
    earliest = pd.Timestamp(earliest_date)
    if frequency in {"daily", "weekly", "monthly"}:
        return (earliest - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raise ValueError(f"Unsupported frequency: {frequency}")


def _table_row_count(database: DatabaseManager, table_name: str) -> int:
    row = database.fetch_one(f"SELECT COUNT(*) AS count FROM {table_name}")
    return int(row["count"] if row is not None else 0)


def _series_non_null_count(database: DatabaseManager, series_key: str) -> int:
    series_spec = SERIES_SPECS[series_key]
    row = database.fetch_one(
        f"SELECT COUNT({series_spec['value_column']}) AS count FROM {series_spec['table']}"
    )
    return int(row["count"] if row is not None else 0)


def _series_latest_non_null_date(database: DatabaseManager, series_key: str) -> str | None:
    series_spec = SERIES_SPECS[series_key]
    return database.get_latest_date(
        series_spec["table"],
        series_spec["date_column"],
        series_spec["value_column"],
    )


def _series_earliest_non_null_date(database: DatabaseManager, series_key: str) -> str | None:
    series_spec = SERIES_SPECS[series_key]
    return database.get_earliest_date(
        series_spec["table"],
        series_spec["date_column"],
        series_spec["value_column"],
    )


def _series_start_date(database: DatabaseManager, series_key: str, configured_start: str) -> str:
    series_spec = SERIES_SPECS[series_key]
    earliest_date = _series_earliest_non_null_date(database, series_key)
    if earliest_date is None or pd.Timestamp(configured_start) < pd.Timestamp(earliest_date):
        return configured_start
    latest_date = database.get_latest_date(
        series_spec["table"],
        series_spec["date_column"],
        series_spec["value_column"],
    )
    return next_incremental_start(latest_date, configured_start, series_spec["frequency"])


def _series_date_window(database: DatabaseManager, series_key: str, configured_start: str, configured_end: str) -> tuple[str, str]:
    """Return either an incremental forward window or the missing historical backfill window."""
    series_spec = SERIES_SPECS[series_key]
    earliest_date = _series_earliest_non_null_date(database, series_key)
    if earliest_date is not None and pd.Timestamp(configured_start) < pd.Timestamp(earliest_date):
        return configured_start, previous_period_end(earliest_date, series_spec["frequency"])
    return _series_start_date(database, series_key, configured_start), configured_end


def _build_summary(
    database: DatabaseManager,
    table_before_counts: dict[str, int],
    table_written_counts: dict[str, int],
    series_before_counts: dict[str, int],
    series_run_details: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    tables_summary: dict[str, dict[str, Any]] = {}
    for table_name, table_spec in TABLE_SPECS.items():
        total_rows = _table_row_count(database, table_name)
        tables_summary[table_name] = {
            "rows_written": table_written_counts.get(table_name, 0),
            "net_new_rows": total_rows - table_before_counts.get(table_name, 0),
            "total_rows": total_rows,
            "latest_date": database.get_latest_date(table_name, table_spec["date_column"]),
        }

    series_summary: dict[str, dict[str, Any]] = {}
    for series_key, series_spec in SERIES_SPECS.items():
        total_non_null = _series_non_null_count(database, series_key)
        run_detail = series_run_details.get(series_key, {})
        series_summary[series_key] = {
            "source": series_spec["source"],
            "status": run_detail.get("status", "unknown"),
            "rows_fetched": run_detail.get("rows_fetched", 0),
            "net_new_non_null": total_non_null - series_before_counts.get(series_key, 0),
            "total_non_null": total_non_null,
            "latest_non_null_date": _series_latest_non_null_date(database, series_key),
            "requested_start": run_detail.get("requested_start"),
            "requested_end": run_detail.get("requested_end"),
            "error": run_detail.get("error"),
        }
    return {"tables": tables_summary, "series": series_summary}


def _timestamp_now() -> str:
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def _with_timestamps(frame: pd.DataFrame, created_column: bool = True) -> pd.DataFrame:
    timestamp = _timestamp_now()
    enriched = frame.copy()
    if created_column and "created_at" not in enriched.columns:
        enriched["created_at"] = timestamp
    if "updated_at" not in enriched.columns:
        enriched["updated_at"] = timestamp
    return enriched


def _series_value_frame(frame: pd.DataFrame, value_column: str, date_column: str = "date") -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=[date_column, value_column])
    return frame[["date", "value"]].rename(columns={"date": date_column, "value": value_column})


def build_daily_prices_table(
    eia_frames: dict[str, pd.DataFrame],
    futures_frames: dict[str, pd.DataFrame],
    macro_frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Merge daily spot and futures series into the daily_prices table format."""
    pieces = [
        _series_value_frame(eia_frames.get("wti_spot", pd.DataFrame()), "wti_spot"),
        _series_value_frame(eia_frames.get("brent_spot", pd.DataFrame()), "brent_spot"),
        futures_frames.get("wti_futures", pd.DataFrame())[["date", "close", "volume"]]
        .rename(columns={"close": "wti_futures_close", "volume": "wti_futures_volume"})
        if not futures_frames.get("wti_futures", pd.DataFrame()).empty
        else pd.DataFrame(columns=["date", "wti_futures_close", "wti_futures_volume"]),
        futures_frames.get("brent_futures", pd.DataFrame())[["date", "close"]]
        .rename(columns={"close": "brent_futures_close"})
        if not futures_frames.get("brent_futures", pd.DataFrame()).empty
        else pd.DataFrame(columns=["date", "brent_futures_close"]),
        futures_frames.get("ovx", pd.DataFrame())[["date", "close"]].rename(columns={"close": "ovx"})
        if not futures_frames.get("ovx", pd.DataFrame()).empty
        else pd.DataFrame(columns=["date", "ovx"]),
        futures_frames.get("vix", pd.DataFrame())[["date", "close"]].rename(columns={"close": "vix"})
        if not futures_frames.get("vix", pd.DataFrame()).empty
        else pd.DataFrame(columns=["date", "vix"]),
        futures_frames.get("sp500", pd.DataFrame())[["date", "close"]].rename(columns={"close": "sp500_close"})
        if not futures_frames.get("sp500", pd.DataFrame()).empty
        else pd.DataFrame(columns=["date", "sp500_close"]),
        futures_frames.get("usd_index", pd.DataFrame())[["date", "close"]].rename(columns={"close": "usd_index"})
        if not futures_frames.get("usd_index", pd.DataFrame()).empty
        else pd.DataFrame(columns=["date", "usd_index"]),
        _series_value_frame(macro_frames.get("trade_weighted_usd_index", pd.DataFrame()), "trade_weighted_usd_index")
        if not macro_frames.get("trade_weighted_usd_index", pd.DataFrame()).empty
        else pd.DataFrame(columns=["date", "trade_weighted_usd_index"]),
    ]

    merged = pd.DataFrame(columns=["date"])
    for piece in pieces:
        if merged.empty:
            merged = piece.copy()
        else:
            merged = merged.merge(piece, on="date", how="outer")

    if merged.empty:
        return pd.DataFrame(
            columns=[
                "date",
                "wti_spot",
                "brent_spot",
                "wti_futures_close",
                "brent_futures_close",
                "wti_futures_volume",
                "ovx",
                "vix",
                "sp500_close",
                "usd_index",
                "trade_weighted_usd_index",
                "created_at",
                "updated_at",
            ]
        )

    ordered = merged.sort_values("date").reset_index(drop=True)
    return _with_timestamps(ordered)


def build_weekly_petroleum_table(eia_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge weekly EIA petroleum series into the weekly_petroleum table format."""
    merged = _series_value_frame(eia_frames.get("crude_stocks_total", pd.DataFrame()), "crude_stocks_total", "week_ending")
    pieces = [
        _series_value_frame(eia_frames.get("cushing_stocks", pd.DataFrame()), "cushing_stocks", "week_ending"),
        _series_value_frame(eia_frames.get("refinery_utilization", pd.DataFrame()), "refinery_utilization", "week_ending"),
    ]
    weekly_production = eia_frames.get("crude_production_weekly", pd.DataFrame())
    if not weekly_production.empty:
        pieces.append(_series_value_frame(weekly_production, "crude_production_weekly", "week_ending"))
    else:
        pieces.append(pd.DataFrame(columns=["week_ending", "crude_production_weekly"]))

    for piece in pieces:
        if merged.empty:
            merged = piece.copy()
        else:
            merged = merged.merge(piece, on="week_ending", how="outer")

    if merged.empty:
        return pd.DataFrame(
            columns=[
                "week_ending",
                "crude_stocks_total",
                "cushing_stocks",
                "refinery_utilization",
                "crude_production_weekly",
                "created_at",
                "updated_at",
            ]
        )
    return _with_timestamps(merged.sort_values("week_ending").reset_index(drop=True))


def build_monthly_fundamentals_table(eia_frames: dict[str, pd.DataFrame], macro_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge monthly petroleum fundamentals and macro data into one table."""
    pieces = [
        _series_value_frame(eia_frames.get("crude_production", pd.DataFrame()), "crude_production", "month"),
        _series_value_frame(eia_frames.get("crude_imports", pd.DataFrame()), "crude_imports", "month"),
        _series_value_frame(eia_frames.get("crude_exports", pd.DataFrame()), "crude_exports", "month"),
        _series_value_frame(macro_frames.get("fed_funds_rate", pd.DataFrame()), "fed_funds_rate", "month"),
        _series_value_frame(macro_frames.get("cpi", pd.DataFrame()), "cpi", "month"),
    ]
    merged = pd.DataFrame(columns=["month"])
    for piece in pieces:
        if merged.empty:
            merged = piece.copy()
        else:
            merged = merged.merge(piece, on="month", how="outer")
    if merged.empty:
        return pd.DataFrame(
            columns=[
                "month",
                "crude_production",
                "crude_imports",
                "crude_exports",
                "fed_funds_rate",
                "cpi",
                "created_at",
                "updated_at",
            ]
        )
    return _with_timestamps(merged.sort_values("month").reset_index(drop=True))


def build_treasury_yields_table(macro_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build the treasury_yields table format from the daily DGS10 series."""
    frame = _series_value_frame(macro_frames.get("dgs10", pd.DataFrame()), "dgs10")
    if frame.empty:
        return pd.DataFrame(columns=["date", "dgs10", "created_at"])
    enriched = frame.copy()
    enriched["created_at"] = _timestamp_now()
    return enriched.sort_values("date").reset_index(drop=True)


def _log_series_attempt(
    database: DatabaseManager,
    source: str,
    series_key: str,
    frame: pd.DataFrame,
    collector_error: str | None,
) -> None:
    database.log_ingestion(
        source=source,
        series_key=series_key,
        records_fetched=len(frame),
        records_inserted=0,
        status="failed" if collector_error else "success",
        error_message=collector_error,
    )


def _update_log_insert_count(database: DatabaseManager, source: str, series_key: str, inserted: int) -> None:
    database.execute(
        """
        UPDATE ingestion_log
        SET records_inserted = ?
        WHERE id = (
            SELECT id FROM ingestion_log
            WHERE source = ? AND series_key = ?
            ORDER BY id DESC LIMIT 1
        )
        """,
        (inserted, source, series_key),
    )
    database.conn.commit()


def run_ingestion() -> dict[str, Any]:
    """Execute the full ingestion pipeline and return detailed table and series summaries."""
    settings = load_settings()
    logger = configure_logging(settings["logging"]["level"], settings["logging"].get("file"))
    module_logger = get_logger("run_ingestion")
    start_date = settings["data"]["start_date"]
    end_date = resolve_end_date(settings["data"].get("end_date"))
    table_written_counts = {
        "daily_prices": 0,
        "weekly_petroleum": 0,
        "monthly_fundamentals": 0,
        "treasury_yields": 0,
    }

    with DatabaseManager(settings["database"]["path"]) as database:
        database.initialize()
        table_before_counts = {table_name: _table_row_count(database, table_name) for table_name in TABLE_SPECS}
        series_before_counts = {series_key: _series_non_null_count(database, series_key) for series_key in SERIES_SPECS}

        eia_frames: dict[str, pd.DataFrame] = {}
        futures_frames: dict[str, pd.DataFrame] = {}
        macro_frames: dict[str, pd.DataFrame] = {}
        series_run_details: dict[str, dict[str, Any]] = {}

        try:
            eia = EIACollector(
                api_key=os.getenv("EIA_API_KEY", ""),
                base_url=settings["eia"]["base_url"],
                request_delay_seconds=float(settings["eia"]["request_delay_seconds"]),
            )
            eia_date_ranges = {
                series_key: _series_date_window(database, series_key, start_date, end_date)
                for series_key in [
                    "wti_spot",
                    "brent_spot",
                    "crude_stocks_total",
                    "cushing_stocks",
                    "refinery_utilization",
                    "crude_production_weekly",
                    "crude_production",
                    "crude_imports",
                    "crude_exports",
                ]
            }
            for series_key, (series_start, series_end) in eia_date_ranges.items():
                collector_error = None
                if should_fetch(series_start, series_end):
                    frame = eia.fetch(series_key, series_start, series_end)
                    collector_error = eia.last_error
                    status = "failed" if collector_error else ("success" if not frame.empty else "no_data")
                else:
                    frame = pd.DataFrame(columns=["date", "value", "series_key", "source"])
                    status = "up_to_date"
                eia_frames[series_key] = frame
                series_run_details[series_key] = {
                    "source": "eia",
                    "status": status,
                    "rows_fetched": len(frame),
                    "requested_start": series_start,
                    "requested_end": series_end,
                    "error": collector_error,
                }
                _log_series_attempt(database, "eia", series_key, frame, collector_error)
        except ValueError as error:
            module_logger.error("EIA collector unavailable: %s", error)
            for series_key in EIACollector.SERIES_MAP:
                eia_frames[series_key] = pd.DataFrame(columns=["date", "value", "series_key", "source"])
                series_run_details[series_key] = {
                    "source": "eia",
                    "status": "failed",
                    "rows_fetched": 0,
                    "requested_start": start_date,
                    "requested_end": end_date,
                    "error": str(error),
                }
                _log_series_attempt(database, "eia", series_key, eia_frames[series_key], str(error))

        futures = FuturesCollector(settings["yfinance"]["tickers"])
        for series_key, ticker in settings["yfinance"]["tickers"].items():
            daily_start, daily_end = _series_date_window(database, series_key, start_date, end_date)

            collector_error = None
            if should_fetch(daily_start, daily_end):
                frame = futures.fetch(series_key, ticker, daily_start, daily_end)
                collector_error = futures.last_error
                status = "failed" if collector_error else ("success" if not frame.empty else "no_data")
            else:
                frame = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "series_key", "source"])
                status = "up_to_date"
            futures_frames[series_key] = frame
            series_run_details[series_key] = {
                "source": "yfinance",
                "status": status,
                "rows_fetched": len(frame),
                "requested_start": daily_start,
                "requested_end": daily_end,
                "error": collector_error,
            }
            _log_series_attempt(database, "yfinance", series_key, frame, collector_error)

        try:
            macro = MacroCollector(
                api_key=os.getenv("FRED_API_KEY", ""),
                base_url=settings["fred"]["base_url"],
                request_delay_seconds=float(settings["fred"]["request_delay_seconds"]),
            )
            macro_date_ranges = {
                series_key: _series_date_window(database, series_key, start_date, end_date)
                for series_key in ["fed_funds_rate", "cpi", "dgs10", "trade_weighted_usd_index"]
            }
            for series_key, (series_start, series_end) in macro_date_ranges.items():
                collector_error = None
                if should_fetch(series_start, series_end):
                    frame = macro.fetch(series_key, series_start, series_end)
                    collector_error = macro.last_error
                    status = "failed" if collector_error else ("success" if not frame.empty else "no_data")
                else:
                    frame = pd.DataFrame(columns=["date", "value", "series_key", "source"])
                    status = "up_to_date"
                macro_frames[series_key] = frame
                series_run_details[series_key] = {
                    "source": "fred",
                    "status": status,
                    "rows_fetched": len(frame),
                    "requested_start": series_start,
                    "requested_end": series_end,
                    "error": collector_error,
                }
                _log_series_attempt(database, "fred", series_key, frame, collector_error)
        except ValueError as error:
            module_logger.error("FRED collector unavailable: %s", error)
            for series_key in MacroCollector.SERIES_MAP:
                macro_frames[series_key] = pd.DataFrame(columns=["date", "value", "series_key", "source"])
                series_run_details[series_key] = {
                    "source": "fred",
                    "status": "failed",
                    "rows_fetched": 0,
                    "requested_start": start_date,
                    "requested_end": end_date,
                    "error": str(error),
                }
                _log_series_attempt(database, "fred", series_key, macro_frames[series_key], str(error))

        daily_prices = build_daily_prices_table(eia_frames, futures_frames, macro_frames)
        weekly_petroleum = build_weekly_petroleum_table(eia_frames)
        monthly_fundamentals = build_monthly_fundamentals_table(eia_frames, macro_frames)
        treasury_yields = build_treasury_yields_table(macro_frames)

        if not daily_prices.empty:
            table_written_counts["daily_prices"] = database.upsert_dataframe("daily_prices", daily_prices)
        if not weekly_petroleum.empty:
            table_written_counts["weekly_petroleum"] = database.upsert_dataframe("weekly_petroleum", weekly_petroleum)
        if not monthly_fundamentals.empty:
            table_written_counts["monthly_fundamentals"] = database.upsert_dataframe("monthly_fundamentals", monthly_fundamentals)
        if not treasury_yields.empty:
            table_written_counts["treasury_yields"] = database.upsert_dataframe("treasury_yields", treasury_yields)

        summary = _build_summary(
            database,
            table_before_counts,
            table_written_counts,
            series_before_counts,
            series_run_details,
        )
        for series_key, series_summary in summary["series"].items():
            _update_log_insert_count(database, series_summary["source"], series_key, series_summary["net_new_non_null"])

    logger.info("Ingestion summary: %s", summary["tables"])
    return summary


def main() -> None:
    """Run the ingestion pipeline and print a concise summary."""
    summary = run_ingestion()
    print("Module 1 ingestion complete")
    print("Tables:")
    for table_name, details in summary["tables"].items():
        print(
            f"{table_name}: rows_written={details['rows_written']}, "
            f"net_new_rows={details['net_new_rows']}, total_rows={details['total_rows']}, latest_date={details['latest_date']}"
        )
    print("Series:")
    for series_key, details in summary["series"].items():
        print(
            f"{series_key}: status={details['status']}, rows_fetched={details['rows_fetched']}, "
            f"net_new_non_null={details['net_new_non_null']}, total_non_null={details['total_non_null']}, "
            f"latest_non_null_date={details['latest_non_null_date']}"
        )


if __name__ == "__main__":
    main()