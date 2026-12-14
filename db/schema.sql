-- SQLite schema for trading_bot_v2.
-- WAL is enabled on every connection by db/database.py (PRAGMA journal_mode=WAL).

CREATE TABLE IF NOT EXISTS daily_watchlist (
    date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    similarity_score REAL,
    backtest_score REAL,
    ai_verdict TEXT,
    allocated_capital REAL,
    selection_reason_json TEXT,
    optimized_params_json TEXT,
    PRIMARY KEY (date, symbol)
);

CREATE TABLE IF NOT EXISTS trades (
    trade_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL CHECK (mode IN ('backtest', 'paper', 'live')),
    date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    entry_time TEXT,
    entry_price REAL,
    entry_bid REAL,
    entry_ask REAL,
    exit_time TEXT,
    exit_price REAL,
    exit_reason TEXT,
    qty REAL,
    pnl_usd REAL,
    pnl_pct REAL,
    slippage_est REAL,
    params_snapshot_json TEXT
);

CREATE TABLE IF NOT EXISTS trade_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    price REAL,
    bid REAL,
    ask REAL,
    stop_price REAL,
    notes TEXT,
    FOREIGN KEY (trade_id) REFERENCES trades (trade_id)
);

CREATE TABLE IF NOT EXISTS daily_summary (
    date TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('backtest', 'paper', 'live')),
    total_pnl_usd REAL,
    total_pnl_pct REAL,
    win_rate REAL,
    trades_count INTEGER,
    status TEXT,
    PRIMARY KEY (date, mode)
);

CREATE TABLE IF NOT EXISTS learning_journal (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('backtest', 'paper', 'live')),
    trades_analyzed INTEGER,
    avg_latency_ms REAL,
    avg_slippage_pct REAL,
    sim_vs_live_pnl_diff_usd REAL,
    ai_postmortem_summary TEXT,
    parameter_adjustments_json TEXT,
    applied_automatically INTEGER NOT NULL DEFAULT 0 CHECK (applied_automatically IN (0, 1))
);

CREATE TABLE IF NOT EXISTS live_monitor_state (
    symbol TEXT PRIMARY KEY,
    updated_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS symbol_execution_stats (
    symbol TEXT PRIMARY KEY,
    total_live_trades INTEGER,
    avg_slippage_pct REAL,
    sim_to_live_drift_pct REAL,
    execution_reliability_score REAL,
    blacklisted_until TEXT
);

CREATE TABLE IF NOT EXISTS optimizer_walk_run (
    walk_id TEXT PRIMARY KEY,
    finished_at TEXT NOT NULL,
    replay_days_json TEXT NOT NULL,
    symbols_ranked INTEGER NOT NULL,
    symbols_walked INTEGER NOT NULL,
    trials INTEGER NOT NULL,
    settings_snapshot_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS optimizer_walk_day (
    walk_id TEXT NOT NULL,
    walk_rank INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    session_date TEXT NOT NULL,
    pnl_pct REAL,
    pnl_usd REAL,
    trade_count INTEGER NOT NULL DEFAULT 0,
    is_best_day INTEGER NOT NULL DEFAULT 0,
    kept INTEGER NOT NULL DEFAULT 0,
    reason TEXT NOT NULL DEFAULT '',
    session_status TEXT NOT NULL DEFAULT '',
    session_detail TEXT NOT NULL DEFAULT '',
    params_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (walk_id, symbol, session_date)
);
