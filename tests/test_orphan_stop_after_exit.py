"""Orphan reconcile stops must not fire after a flat exit."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from live_trader.broker_reconcile import ensure_initial_stop
from live_trader.symbol_trader import TraderState


def test_ensure_initial_stop_skips_when_broker_flat():
    trader = SimpleNamespace(
        state=TraderState.IN_POSITION,
        side="short",
        qty=220.0,
        symbol="BE",
        client=MagicMock(),
        bid=184.0,
        ask=184.1,
        params=SimpleNamespace(initial_stop_offset_pct=1.0),
        stop_order_id=None,
        log_dir=None,
    )
    trader.client.get_orders = MagicMock(return_value=[])
    with patch("live_trader.broker_reconcile.broker_position_qty", return_value=0.0):
        with patch("live_trader.broker_reconcile.cancel_misaligned_stop_orders"):
            assert ensure_initial_stop(trader, __import__("datetime").datetime.now(), None) is False