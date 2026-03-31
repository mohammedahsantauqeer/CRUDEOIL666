CREATE TABLE IF NOT EXISTS daily_prices (
    date TEXT PRIMARY KEY,
    wti_spot REAL,
    brent_spot REAL,
    wti_futures_close REAL,
    brent_futures_close REAL,
    wti_futures_volume REAL,
    ovx REAL,
    vix REAL,
    sp500_close REAL,
    usd_index REAL,
    trade_weighted_usd_index REAL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS weekly_petroleum (
    week_ending TEXT PRIMARY KEY,
    crude_stocks_total REAL,
    cushing_stocks REAL,
    refinery_utilization REAL,
    crude_production_weekly REAL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS monthly_fundamentals (
    month TEXT PRIMARY KEY,
    crude_production REAL,
    crude_imports REAL,
    crude_exports REAL,
    fed_funds_rate REAL,
    cpi REAL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS treasury_yields (
    date TEXT PRIMARY KEY,
    dgs10 REAL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ingestion_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_timestamp TEXT NOT NULL,
    source TEXT NOT NULL,
    series_key TEXT NOT NULL,
    records_fetched INTEGER NOT NULL,
    records_inserted INTEGER NOT NULL,
    status TEXT NOT NULL,
    error_message TEXT
);
