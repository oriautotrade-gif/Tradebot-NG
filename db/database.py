"""SQLite connection in WAL mode. The database file matches *.db and stays untracked."""

from __future__ import annotations

import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "trading.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

TABLES = (
    "daily_watchlist",
    "trades",
    "trade_events",
    "daily_summary",
    "learning_journal",
    "live_monitor_state",
    "symbol_execution_stats",
    "optimizer_walk_run",
    "optimizer_walk_day",
)


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    # Autocommit so PRAGMA journal_mode=WAL is not wrapped in a transaction.
    conn = sqlite3.connect(path, isolation_level=None)
    conn.row_factory = sqlite3.Row
    mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
    if str(mode).lower() != "wal":
        conn.close()
        raise RuntimeError(f"SQLite journal_mode is {mode}")
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def table_names(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return {row[0] for row in rows}
