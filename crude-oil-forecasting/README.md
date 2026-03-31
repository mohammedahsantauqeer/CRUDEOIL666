# Crude Oil Forecasting

This repository contains a production-oriented crude oil forecasting data pipeline. Module 1 collects data from EIA, Yahoo Finance, and FRED, validates and normalizes the payloads, and stores them in SQLite. Module 2 builds a leakage-safe supervised learning dataset with exactly 20 engineered features and 2 prediction targets.

## What The Repository Does

### Module 1: Data Ingestion
- Fetches daily crude oil spot prices and petroleum fundamentals from EIA
- Fetches weekly U.S. crude oil production from the EIA Weekly Supply Estimates route
- Fetches daily futures and market proxy data from Yahoo Finance
- Fetches macroeconomic series from FRED
- Stores normalized raw data with upsert semantics in SQLite
- Tracks every collection attempt in an ingestion audit log
- Supports historical backfill from 2015 onward and incremental updates based on the latest stored date

### Module 2: Preprocessing And Feature Engineering
- Loads the four raw Module 1 source tables from SQLite
- Aligns daily, weekly, and monthly inputs onto a leakage-safe daily index
- Engineers exactly 20 model features and exactly 2 targets
- Validates leakage assumptions, feature ranges, row coverage, and suspicious target leakage
- Saves the final supervised dataset to both `data/features.csv` and the SQLite `features` table
- Includes a feature-analysis notebook for quick inspection

## Project Structure

- `config/settings.yaml`: Runtime configuration for dates, APIs, database path, and logging
- `module1_data_ingestion/collectors`: Source-specific collectors
- `module1_data_ingestion/storage`: SQL schema, database manager, and initialization script
- `module1_data_ingestion/utils`: Logging, validation, and rate limiting helpers
- `module1_data_ingestion/run_ingestion.py`: End-to-end orchestration entry point
- `module2_preprocessing`: Loader, aligner, feature engineering, target construction, validator, and dataset builder
- `tests`: Unit and integration coverage
- `notebooks/01_data_exploration.ipynb`: Quick database inspection notebook
- `notebooks/02_feature_analysis.ipynb`: Feature dataset inspection notebook

## Setup

1. Create or activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Populate `.env` with API keys:

```env
EIA_API_KEY=your_real_eia_api_key
FRED_API_KEY=your_real_fred_api_key
```

## Configuration

Default runtime configuration lives in `config/settings.yaml`.

- `data.start_date`: Earliest historical fetch date
- `data.end_date`: Optional end date; `null` means current date capped to today
- `database.path`: SQLite file location
- `eia.request_delay_seconds`: Conservative EIA throttle interval
- `fred.request_delay_seconds`: Conservative FRED throttle interval
- `yfinance.tickers`: All Yahoo Finance symbols used by the pipeline
- `preprocessing.refinery_capacity_kbpd`: Used to compute `days_of_supply`
- `preprocessing.output_csv`: Output path for the final supervised feature dataset

## Database Tables

- `daily_prices`: Spot prices, futures closes, volatility indices, S&P 500, Yahoo USD index, and FRED trade-weighted USD index
- `weekly_petroleum`: Weekly petroleum stocks, refinery utilization, and weekly U.S. crude production
- `monthly_fundamentals`: Monthly production, imports, exports, fed funds, and CPI
- `treasury_yields`: Daily 10-year treasury yield
- `ingestion_log`: Per-series audit log for every fetch attempt
- `features`: Final supervised learning dataset with 20 features, 2 targets, and persistent creation timestamps

## Running the Pipeline

Initialize the database if needed:

```bash
python -m module1_data_ingestion.storage.init_db
```

Run the full ingestion pipeline:

```bash
python -m module1_data_ingestion.run_ingestion
```

The pipeline will:

- initialize the schema if necessary
- determine incremental start dates from the existing database
- fetch source data in normalized DataFrames
- upsert merged table payloads into SQLite
- write ingestion audit entries for success and failure cases

Build the supervised learning dataset:

```bash
python -m module2_preprocessing.run_preprocessing
```

The preprocessing pipeline will:

- load the raw Module 1 tables from SQLite
- align raw inputs without look-ahead bias
- engineer the exact 20 requested features
- build the next-day return and direction targets from raw unshifted WTI prices
- validate the final dataset
- save `data/features.csv`
- upsert the `features` table in SQLite

## Testing

Run the full test suite:

```bash
pytest tests/ -v
```

The tests use mocked external responses by default so they are deterministic and do not require live API calls.

Run the gated live smoke test against real APIs:

```bash
RUN_LIVE_TESTS=1 pytest tests/test_live_smoke.py -v
```

The live smoke test:

- uses a temporary SQLite database
- requires valid EIA and FRED API keys in `.env`
- executes the pipeline twice to verify idempotency
- checks that the weekly crude production series is populated

## Notes

- EIA and FRED ingestion require valid API keys in `.env`.
- Yahoo Finance does not require an API key, but the service can return gaps or empty datasets for some tickers.
- Module 2 currently produces 2,335 validated live rows from 2016-03-01 through 2026-02-27 using the current database snapshot.
- The preprocessing pipeline uses valid WTI trading dates as the master daily index so rolling features are not broken by sparse holiday rows.
- Brief gaps remain around the historical negative-price episode and other missing aligned inputs; these rows are excluded from the supervised dataset by design.
- The richer CLI summary now prints per-table row counts plus per-series fetched counts and latest non-null dates after every run.
