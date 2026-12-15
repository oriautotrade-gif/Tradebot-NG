"""Regression: dashboard reconcile + engine entry must not double-count trades."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

from config.config_manager import load_settings, save_settings
from db.database import connect
from live_trader.broker_reconcile import reconcile_missed_entries, sync_open_trade_with_broker
from live_trader.symbol_trader import TraderState
from live_trader.trade_phantoms import collapse_phantom_reconcile_trades, filter_phantom_session_trades, summarize_win_rate
from tests.conftest import copy_example_settings


class FakePos:
    def __init__(self, symbol: str, qty: float, avg: float) -> None:
        self.symbol = symbol
        self.qty = str(qty)
        self.avg_entry_price = avg


class FakeBroker:
    def __init__(self, positions: list) -> None:
        self._positions = positions

    def get_all_positions(self):
        return list(self._positions)


def _settings(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    copy_example_settings(settings_path)
    settings = load_settings(settings_path)
    manual = settings.model_copy(
        update={
            "trading_mode": "manual",
            "manual_profile": settings.manual_profile.model_copy(
                update={"watchlist_symbols": ["AAOI"]},
            ),
        }
    )
    save_path = tmp_path / "manual.yaml"
    save_settings(manual, save_path, source="test")
    return load_settings(save_path)


def test_dashboard_namespace_does_not_adopt_partial_entry(tmp_path):
    """Dashboard reconcile no longer calls missed_entry adopt (engine owns entries)."""
    settings = _settings(tmp_path)
    db = tmp_path / "db" / "trading.db"
    db.parent.mkdir(parents=True)
    connect(db).close()
    from web_dashboard.app import _dashboard_reconcile_open_trades_impl
    from fastapi import FastAPI

    app = FastAPI()
    app.state.db_path = db
    app.state.log_dir = tmp_path
    app.state.settings_path = tmp_path / "manual.yaml"
    save_settings(settings, app.state.settings_path, source="test")
    broker = FakeBroker([FakePos("AAOI", 1147, 32.27)])
    app.state.broker = broker
    conn = connect(db)
    try:
        conn.execute(
            """
            INSERT INTO live_monitor_state (symbol, updated_at, payload_json)
            VALUES ('AAOI', ?, ?)
            """,
            (
                "2026-12-15T16:54:10+00:00",
                json.dumps({"engine_state": "ENTERING"}),
            ),
        )
        conn.commit()
    finally:
        conn.close()
    _dashboard_reconcile_open_trades_impl(app)
    conn = connect(db)
    try:
        n = conn.execute("SELECT COUNT(*) AS c FROM trades").fetchone()["c"]
    finally:
        conn.close()
    assert n == 0


def test_engine_reconcile_skips_when_monitor_entering(tmp_path):
    settings = _settings(tmp_path)
    db = tmp_path / "db" / "trading.db"
    db.parent.mkdir(parents=True)
    connect(db).close()
    conn = connect(db)
    try:
        conn.execute(
            """
            INSERT INTO live_monitor_state (symbol, updated_at, payload_json)
            VALUES ('AAOI', ?, ?)
            """,
            ("2026-12-15T16:54:10+00:00", json.dumps({"engine_state": "ENTERING"})),
        )
        conn.commit()
    finally:
        conn.close()
    trader = SimpleNamespace(
        symbol="AAOI",
        qty=1337.0,
        state=TraderState.IDLE,
        trade_id=None,
        side=None,
        entry_price=0.0,
        entry_time=None,
        _entry_sizing_equity=43_000.0,
        mode="paper",
        params=SimpleNamespace(__dict__={}),
    )
    engine = SimpleNamespace(
        db_path=db,
        log_dir=tmp_path,
        settings=settings,
        by_symbol={"AAOI": trader},
    )
    reconcile_missed_entries(FakeBroker([FakePos("AAOI", 1147, 32.27)]), engine, datetime(2026, 12, 15, 16, 54, 13, tzinfo=timezone.utc))
    conn = connect(db)
    try:
        assert conn.execute("SELECT trade_id FROM trades").fetchone() is None
    finally:
        conn.close()


def test_entry_fill_absorbs_reconcile_row_then_collapse_drops_closed_phantom(tmp_path):
    settings = _settings(tmp_path)
    db = tmp_path / "db" / "trading.db"
    db.parent.mkdir(parents=True)
    conn = connect(db)
    try:
        conn.execute(
            """
            INSERT INTO trades (
                trade_id, mode, date, symbol, side, entry_time, entry_price, qty, slippage_est,
                params_snapshot_json, entry_sizing_equity, exit_time, exit_price, exit_reason,
                pnl_usd, pnl_pct
            ) VALUES (?, 'paper', '2026-12-15', 'AAOI', 'long', ?, 32.27, 122, 0, ?, 43091.57,
                ?, 32.16, 'stop', -13.72, -0.35)
            """,
            (
                "AAOI-2026-12-15-reconcile-1",
                "2026-12-15T11:54:10-05:00",
                json.dumps({"reconciled_entry": True}),
                "2026-12-15T11:55:34-05:00",
            ),
        )
        conn.execute(
            """
            INSERT INTO trades (
                trade_id, mode, date, symbol, side, entry_time, entry_price, qty, slippage_est,
                params_snapshot_json, entry_sizing_equity, exit_time, exit_price, exit_reason,
                pnl_usd, pnl_pct
            ) VALUES (?, 'paper', '2026-12-15', 'AAOI', 'long', ?, 32.27, 1337, 0, '{}', 43091.57,
                ?, 32.16, 'stop', -150.41, -0.35)
            """,
            (
                "AAOI-2026-12-15-engine",
                "2026-12-15T11:54:16-05:00",
                "2026-12-15T11:55:34-05:00",
            ),
        )
        conn.commit()
    finally:
        conn.close()
    closed = [dict(r) for r in connect(db).execute("SELECT * FROM trades WHERE exit_time IS NOT NULL")]
    before = summarize_win_rate(closed)
    assert before["total"] == 2
    removed = collapse_phantom_reconcile_trades(db, log_dir=tmp_path)
    assert removed == 1
    closed = [dict(r) for r in connect(db).execute("SELECT * FROM trades WHERE exit_time IS NOT NULL")]
    after = summarize_win_rate(filter_phantom_session_trades(closed))
    assert after["total"] == 1
    assert float(closed[0]["pnl_usd"]) == -150.41


def test_sync_open_trade_never_downsizes_qty(tmp_path):
    settings = _settings(tmp_path)
    db = tmp_path / "db" / "trading.db"
    db.parent.mkdir(parents=True)
    conn = connect(db)
    try:
        conn.execute(
            """
            INSERT INTO trades (
                trade_id, mode, date, symbol, side, entry_time, entry_price, qty, slippage_est,
                entry_sizing_equity
            ) VALUES (?, 'paper', '2026-12-15', 'AAOI', 'long', ?, 32.27, 1337, 0, 43000)
            """,
            ("AAOI-open", "2026-12-15T16:54:20+00:00"),
        )
        conn.commit()
    finally:
        conn.close()
    trader = SimpleNamespace(symbol="AAOI", qty=1337.0, state=TraderState.IN_POSITION)
    changed = sync_open_trade_with_broker(
        db,
        "AAOI",
        FakePos("AAOI", 122, 32.27),
        trader=trader,
        engine=SimpleNamespace(risk=SimpleNamespace(equity=43_000.0)),
        log_dir=tmp_path,
    )
    assert changed is False, "partial broker qty during exit must not touch open row"
    conn = connect(db)
    try:
        qty = float(conn.execute("SELECT qty FROM trades WHERE trade_id='AAOI-open'").fetchone()["qty"])
    finally:
        conn.close()
    assert qty == 1337.0