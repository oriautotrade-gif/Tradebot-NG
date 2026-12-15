"""Sticky-header win rate comes from DB closed trades, excluding phantom reconcile rows."""

from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from db.database import connect
from live_trader.trade_phantoms import summarize_win_rate
from tests.conftest import copy_example_settings
from web_dashboard.app import _win_rate_summary, create_app

ET = ZoneInfo("America/New_York")


def test_summarize_win_rate_excludes_missing_pnl_and_counts_breakeven_as_loss():
    rows = [
        {"pnl_usd": 10.0},
        {"pnl_usd": -5.0},
        {"pnl_usd": 0.0},
        {"pnl_usd": None},
    ]
    stats = summarize_win_rate(rows)
    assert stats == {"pct": 33, "wins": 1, "total": 3}


def test_status_win_rate_filters_phantoms(tmp_path):
    day = datetime.now(ET).date()
    db = tmp_path / "trading.db"
    conn = connect(db)
    exit_ts = day.isoformat() + "T15:00:00-05:00"
    try:
        conn.execute(
            """
            INSERT INTO trades (
                trade_id, mode, date, symbol, side, entry_time, entry_price, exit_time,
                qty, pnl_usd, slippage_est, params_snapshot_json, entry_sizing_equity
            ) VALUES (?, 'paper', ?, 'BE', 'long', ?, 100, ?, 10, 50, 0, '{}', 40000)
            """,
            ("BE-real", day.isoformat(), exit_ts, exit_ts),
        )
        conn.execute(
            """
            INSERT INTO trades (
                trade_id, mode, date, symbol, side, entry_time, entry_price, exit_time,
                qty, pnl_usd, slippage_est, params_snapshot_json, entry_sizing_equity
            ) VALUES (?, 'paper', ?, 'BE', 'long', ?, 100, ?, 5, 35, 0, ?, NULL)
            """,
            (
                "BE-2026-12-15-reconcile-x",
                day.isoformat(),
                exit_ts,
                exit_ts,
                json.dumps({"reconciled_entry": True}),
            ),
        )
        conn.execute(
            """
            INSERT INTO trades (
                trade_id, mode, date, symbol, side, entry_time, entry_price, exit_time,
                qty, pnl_usd, slippage_est, params_snapshot_json, entry_sizing_equity
            ) VALUES (?, 'paper', ?, 'NBIS', 'short', ?, 80, ?, 100, -20, 0, '{}', 40000)
            """,
            ("NBIS-loss", day.isoformat(), exit_ts, exit_ts),
        )
        conn.commit()
    finally:
        conn.close()

    summary = _win_rate_summary(db, day)
    assert summary["today"] == {"pct": 50, "wins": 1, "total": 2}

    settings_path = tmp_path / "settings.yaml"
    copy_example_settings(settings_path)
    app = create_app(
        settings_path=settings_path,
        db_path=db,
        environ={"DASHBOARD_PASSWORD": "pw"},
        halt_path=tmp_path / "halt",
        log_dir=tmp_path / "logs",
    )
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "pw"}).status_code == 200
    payload = client.get("/api/status").json()
    assert payload["win_rate_today"] == {"pct": 50, "wins": 1, "total": 2}