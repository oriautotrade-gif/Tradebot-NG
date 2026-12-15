"""Exit PnL must use DB entry/qty, not stale in-memory trader.qty from reconcile."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from db.database import connect
from live_trader.symbol_trader import SymbolTrader, TraderState, realized_pnl
from tests.test_phase4 import _trader


def test_realized_pnl_long():
    pnl, pct = realized_pnl("long", 181.194103, 183.566924, 234)
    assert abs(pnl - 555.24) < 0.1
    assert abs(pct - 1.3095) < 0.01


def test_on_exit_fill_uses_db_qty_not_memory(tmp_path: Path):
    trader, _broker, _risk = _trader(tmp_path, stop_update_delay_sec=0)
    db = trader.db_path
    assert db is not None
    trade_id = "BE-test-pnl"
    trader.trade_id = trade_id
    trader.state = TraderState.IN_POSITION
    trader.side = "long"
    trader.entry_price = 181.194103
    trader.qty = 18.0  # stale orphan/reconcile qty

    conn = connect(db)
    conn.execute(
        """
        INSERT INTO trades (
            trade_id, mode, date, symbol, side, entry_time, entry_price, qty
        ) VALUES (?, 'paper', '2026-12-15', 'BE', 'long', ?, 181.194103, 234)
        """,
        (trade_id, datetime.now(ZoneInfo("America/New_York")).isoformat()),
    )
    conn.commit()
    conn.close()

    now = datetime(2026, 12, 15, 11, 11, tzinfo=ZoneInfo("America/New_York"))
    trader._event = lambda *args, **kwargs: None  # noqa: SLF001
    trader.on_exit_fill(183.566924, 183.5, 183.6, now, "stop")

    conn = connect(db)
    row = conn.execute("SELECT pnl_usd, pnl_pct FROM trades WHERE trade_id = ?", (trade_id,)).fetchone()
    conn.close()
    assert row is not None
    assert abs(float(row["pnl_usd"]) - 555.24) < 0.1
    assert abs(float(row["pnl_pct"]) - 1.3095) < 0.02