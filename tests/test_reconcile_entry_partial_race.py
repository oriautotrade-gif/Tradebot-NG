"""Reconcile must not adopt a partial broker snapshot while the engine is entering."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

from config.config_manager import load_settings, save_settings
from db.database import connect
from live_trader.broker_reconcile import reconcile_missed_entries, sync_open_trade_with_broker
from live_trader.symbol_trader import TraderState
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


class FakeTrader:
    def __init__(self, symbol: str, qty: float, state: TraderState) -> None:
        self.symbol = symbol
        self.qty = qty
        self.state = state
        self.trade_id = None
        self.side = None
        self.entry_price = 0.0
        self.entry_time = None
        self._entry_sizing_equity = 43_000.0
        self.mode = "paper"


def _manual_settings(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    copy_example_settings(settings_path)
    settings = load_settings(settings_path)
    manual = settings.model_copy(
        update={
            "trading_mode": "manual",
            "manual_profile": settings.manual_profile.model_copy(
                update={"watchlist_symbols": ["NBIS"]},
            ),
        }
    )
    save_path = tmp_path / "manual.yaml"
    save_settings(manual, save_path, source="test")
    return load_settings(save_path)


def test_reconcile_skips_missed_entry_while_trader_entering(tmp_path):
    settings = _manual_settings(tmp_path)
    db = tmp_path / "db" / "trading.db"
    db.parent.mkdir(parents=True)
    connect(db).close()
    trader = FakeTrader("NBIS", 469.0, TraderState.ENTERING)
    broker = FakeBroker([FakePos("NBIS", -86, 86.92)])
    engine = SimpleNamespace(
        db_path=db,
        log_dir=tmp_path,
        settings=settings,
        by_symbol={"NBIS": trader},
    )
    now = datetime(2026, 12, 15, 16, 25, 8, tzinfo=timezone.utc)
    reconcile_missed_entries(broker, engine, now)
    conn = connect(db)
    try:
        row = conn.execute("SELECT trade_id FROM trades WHERE exit_time IS NULL").fetchone()
    finally:
        conn.close()
    assert row is None


def test_sync_open_trade_updates_stale_qty(tmp_path):
    settings = _manual_settings(tmp_path)
    db = tmp_path / "db" / "trading.db"
    db.parent.mkdir(parents=True)
    conn = connect(db)
    try:
        conn.execute(
            """
            INSERT INTO trades (
                trade_id, mode, date, symbol, side, entry_time, entry_price, qty, slippage_est
            ) VALUES (?, 'paper', '2026-12-15', 'NBIS', 'short', ?, 86.92, 86, 0)
            """,
            ("NBIS-reconcile-stale", "2026-12-15T16:25:08+00:00"),
        )
        conn.commit()
    finally:
        conn.close()
    trader = FakeTrader("NBIS", 86.0, TraderState.IN_POSITION)
    trader.trade_id = "NBIS-reconcile-stale"
    trader._entry_sizing_equity = 43_013.0
    changed = sync_open_trade_with_broker(
        db,
        "NBIS",
        FakePos("NBIS", -469, 86.928),
        trader=trader,
        engine=SimpleNamespace(risk=SimpleNamespace(equity=43_013.0)),
        log_dir=tmp_path,
    )
    assert changed is True
    conn = connect(db)
    try:
        row = conn.execute(
            "SELECT qty, entry_sizing_equity FROM trades WHERE trade_id = ?", ("NBIS-reconcile-stale",)
        ).fetchone()
    finally:
        conn.close()
    assert float(row["qty"]) == 469.0
    assert float(row["entry_sizing_equity"]) == 43_013.0
    assert trader.qty == 469.0


def test_reconcile_adopt_still_creates_row_without_trader(tmp_path):
    settings = _manual_settings(tmp_path)
    db = tmp_path / "db" / "trading.db"
    db.parent.mkdir(parents=True)
    connect(db).close()
    broker = FakeBroker([FakePos("NBIS", -100, 86.0)])
    engine = SimpleNamespace(
        db_path=db,
        log_dir=tmp_path,
        settings=settings,
        by_symbol={},
        risk=SimpleNamespace(equity=40_000.0),
    )
    now = datetime(2026, 12, 15, 15, 48, tzinfo=timezone.utc)
    reconcile_missed_entries(broker, engine, now)
    conn = connect(db)
    try:
        row = conn.execute(
            "SELECT qty, entry_sizing_equity, params_snapshot_json FROM trades"
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    assert float(row["qty"]) == 100.0
    assert float(row["entry_sizing_equity"]) == 40_000.0
    meta = json.loads(row["params_snapshot_json"])
    assert meta.get("reconciled_entry") is True