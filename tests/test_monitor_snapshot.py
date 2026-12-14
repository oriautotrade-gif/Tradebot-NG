"""Live monitor snapshot stored in SQLite."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from db.database import TABLES, connect, table_names
from live_trader.monitor_snapshot import load_monitor_state

ET = ZoneInfo("America/New_York")


def test_live_monitor_table_is_in_schema(tmp_path: Path):
    conn = connect(tmp_path / "schema.db")
    try:
        names = table_names(conn)
        assert "live_monitor_state" in names
        assert "live_monitor_state" in TABLES
    finally:
        conn.close()


def test_load_monitor_state_orders_watchlist_and_handles_gaps(tmp_path: Path):
    db = tmp_path / "mon.db"
    conn = connect(db)
    day = datetime.now(ET).date().isoformat()
    conn.execute(
        """
        INSERT INTO daily_watchlist (date, symbol, similarity_score)
        VALUES (?, 'AAA', 1.0), (?, 'BBB', 2.0)
        """,
        (day, day),
    )
    payload = {
        "symbol": "BBB",
        "updated_at": f"{day}T12:00:00-05:00",
        "current": {"bid": 10.0},
        "entry": {"status": "Watching"},
        "exit": None,
    }
    conn.execute(
        """
        INSERT INTO live_monitor_state (symbol, updated_at, payload_json)
        VALUES ('BBB', ?, ?)
        """,
        (payload["updated_at"], json.dumps(payload)),
    )
    conn.close()
    out = load_monitor_state(db, ["AAA", "BBB"])
    assert out["feed_ok"] is False
    assert [row["symbol"] for row in out["symbols"]] == ["BBB"]
    out_full = load_monitor_state(db, ["BBB"])
    assert out_full["feed_ok"] is True
    assert load_monitor_state(db, [])["message"] == "No watchlist for today."