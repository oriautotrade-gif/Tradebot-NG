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
    _migrate_optimizer_walk(conn)
    _migrate_trades_sizing_equity(conn)
    return conn


def _migrate_trades_sizing_equity(conn: sqlite3.Connection) -> None:
    cols = {row[1] for row in conn.execute("PRAGMA table_info(trades)")}
    if cols and "entry_sizing_equity" not in cols:
        conn.execute("ALTER TABLE trades ADD COLUMN entry_sizing_equity REAL")


def _migrate_optimizer_walk(conn: sqlite3.Connection) -> None:
    cols = {row[1] for row in conn.execute("PRAGMA table_info(optimizer_walk_run)")}
    if cols and "settings_snapshot_json" not in cols:
        conn.execute(
            "ALTER TABLE optimizer_walk_run ADD COLUMN settings_snapshot_json TEXT NOT NULL DEFAULT '{}'"
        )
    day_cols = {row[1] for row in conn.execute("PRAGMA table_info(optimizer_walk_day)")}
    if day_cols and "session_status" not in day_cols:
        conn.execute(
            "ALTER TABLE optimizer_walk_day ADD COLUMN session_status TEXT NOT NULL DEFAULT ''"
        )
    if day_cols and "session_detail" not in day_cols:
        conn.execute(
            "ALTER TABLE optimizer_walk_day ADD COLUMN session_detail TEXT NOT NULL DEFAULT ''"
        )


def table_names(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return {row[0] for row in rows}
