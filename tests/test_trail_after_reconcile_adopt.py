"""Trailing must work after broker adopt/reconcile, not only on a clean entry fill."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from live_trader.broker_reconcile import reconcile_missed_exits
from live_trader.symbol_trader import SymbolTrader, TradeParams, TraderState
from tests.test_phase4 import _trader


class FakeBroker:
    def __init__(self, positions: list | None = None) -> None:
        self._positions = list(positions or [])

    def get_all_positions(self):
        return list(self._positions)

    def get_orders(self, filter=None):
        return []


def test_adopted_position_trails_after_one_percent_gain(tmp_path):
    trader, broker, risk = _trader(
        tmp_path,
        initial_stop_offset_pct=0.30,
        trailing_step_pct=0.10,
        stop_update_delay_sec=0,
    )
    trader.state = TraderState.IN_POSITION
    trader.side = "long"
    trader.qty = 100.0
    trader.entry_price = 100.0
    trader.stop_price = 99.70
    trader.stop_order_id = "stop-1"
    trader.extreme = 0.0
    trader.steps_armed = 0

    pos = SimpleNamespace(qty="100", avg_entry_price="100.0", current_price="101.20", unrealized_pl=120.0)
    trader.apply_broker_position(pos)

    assert trader.steps_armed >= 10
    proposed = trader._proposed_trailing_stop()
    assert proposed is not None
    assert proposed >= 100.99

    trader.steps_armed = 0
    trader.extreme = 0.0
    now = datetime(2026, 12, 15, 16, 0, tzinfo=ZoneInfo("America/New_York"))
    trader.on_quote(101.20, 101.25, now)
    assert trader.steps_armed >= 10
    assert trader.pending_stop is not None
    assert float(trader.pending_stop) >= 100.99


def test_missed_exit_does_not_flatten_trader_while_broker_still_open(tmp_path):
    trader, broker, risk = _trader(tmp_path)
    trader.state = TraderState.ENTERING
    trader.side = "long"
    trader.trade_id = "BE-old"
    trader.qty = 234.0
    trader.entry_price = 181.19

    fake_broker = FakeBroker(
        [SimpleNamespace(symbol="BE", qty="234", avg_entry_price="181.19")]
    )
    engine = SimpleNamespace(by_symbol={"BE": trader}, log_dir=tmp_path, settings=None)
    db = tmp_path / "db" / "trading.db"
    db.parent.mkdir(parents=True)
    from db.database import connect

    conn = connect(db)
    conn.execute(
        """
        INSERT INTO trades (trade_id, mode, date, symbol, side, entry_time, entry_price, qty)
        VALUES ('BE-old', 'paper', '2026-12-15', 'BE', 'long', '2026-12-15T15:58:00+00:00', 181.19, 234)
        """
    )
    conn.commit()
    conn.close()
    engine.db_path = db

    reconcile_missed_exits(fake_broker, engine, datetime.now(timezone.utc))
    assert trader.state == TraderState.ENTERING