"""Daily headline PnL % is vs start-of-day equity, not sum of trade notionals."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from db.database import connect
from tests.conftest import copy_example_settings
from web_dashboard.app import _daily_pnl, create_app

ET = ZoneInfo("America/New_York")


def test_daily_pnl_percent_is_vs_start_equity_not_entry_notional(tmp_path):
    day = datetime.now(ET).date()
    conn = connect(tmp_path / "stats.db")
    # ~100k notional on one close -> ~-1% on notional, ~-2.4% on ~44k equity
    conn.execute(
        """
        INSERT INTO trades (
            trade_id, mode, date, symbol, side, entry_price, exit_time, qty, pnl_usd
        ) VALUES ('big', 'paper', ?, 'BE', 'short', 193.53, ?, 516, -1032.74)
        """,
        (day.isoformat(), day.isoformat() + "T15:55:00-05:00"),
    )
    conn.close()

    class Account:
        def get_account(self):
            return SimpleNamespace(cash="43196.38", equity="43196.38", buying_power="43196.38")

        def get_clock(self):
            return SimpleNamespace(is_open=False)

        def get_all_positions(self):
            return []

    target = tmp_path / "settings.yaml"
    copy_example_settings(target)
    app = create_app(
        settings_path=target,
        db_path=tmp_path / "stats.db",
        environ={"DASHBOARD_PASSWORD": "test-dashboard"},
        restarter=lambda: None,
        halt_path=tmp_path / "halt",
        cache_dirs=[tmp_path / "cache"],
        log_dir=tmp_path / "logs",
        account=Account(),
    )
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "test-dashboard"}).status_code == 200
    status = client.get("/api/status").json()
    assert status["daily_pnl_usd"] == -1032.74
    assert status["daily_pnl_pct_entry_notional"] is not None
    assert abs(status["daily_pnl_pct_entry_notional"] - (-1032.74 / (193.53 * 516) * 100)) < 0.01
    assert abs(status["daily_pnl_pct"] - (-1032.74 / 44229.12 * 100)) < 0.05
    assert status["daily_pnl_pct"] < -2.0
    assert abs(status["daily_pnl_pct_entry_notional"]) < abs(status["daily_pnl_pct"])


def test_daily_pnl_helper_without_equity_returns_no_percent(tmp_path):
    day = datetime.now(ET).date()
    conn = connect(tmp_path / "solo.db")
    conn.execute(
        """
        INSERT INTO trades (
            trade_id, mode, date, symbol, side, entry_price, exit_time, qty, pnl_usd
        ) VALUES ('t', 'paper', ?, 'X', 'long', 10, ?, 1, -1)
        """,
        (day.isoformat(), day.isoformat() + "T16:00:00-05:00"),
    )
    conn.close()
    total, pct, parts = _daily_pnl(tmp_path / "solo.db", day, app=None)
    assert total == -1.0
    assert pct is None
    assert parts["realized_pct_entry_notional"] == -10.0