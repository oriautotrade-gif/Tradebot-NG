"""Broker stop detection for dashboard and monitor."""

from __future__ import annotations

from types import SimpleNamespace

from live_trader.live_positions import _pick_stop_orders, _stop_fields
from live_trader.monitor_snapshot import _exit_panel, _stop_state_for_symbol


class _Side:
    def __init__(self, value: str):
        self.value = value


def _order(*, side: str, stop_price: float, oid: str = "oid1", status: str = "accepted"):
    return SimpleNamespace(
        id=oid,
        side=_Side(side),
        stop_price=stop_price,
        type=SimpleNamespace(value="stop"),
        status=SimpleNamespace(value=status),
    )


def test_stop_fields_short_picks_buy_stop():
    orders = [
        _order(side="sell", stop_price=99.0),
        _order(side="buy", stop_price=85.45, oid="buy-stop"),
    ]
    price, oid, active, status = _stop_fields(orders, "short")
    assert active is True
    assert price == 85.45
    assert oid == "buy-stop"
    assert status == "accepted"


def test_stop_fields_no_broker_stop_is_not_active_even_with_engine_level():
    price, oid, active, status = _stop_fields([], "long")
    assert active is False
    assert price is None
    assert oid is None
    assert status is None


def test_exit_panel_warns_when_engine_stop_but_no_broker():
    from live_trader.symbol_trader import TraderState

    trader = SimpleNamespace(
        state=TraderState.IN_POSITION,
        side="short",
        qty=498.0,
        entry_price=85.03,
        stop_price=85.45,
        stop_order_id=None,
        params=SimpleNamespace(trailing_step_pct=1.0),
        steps_armed=0,
        pending_stop=None,
    )
    stop_state = {"stop_price": None, "stop_order_active": False, "stop_order_id": None}
    panel = _exit_panel(trader, __import__("datetime").datetime.now(), stop_state=stop_state)
    assert panel is not None
    assert "stop_warning" in panel
    assert "NO STOP ORDER at broker" in panel["stop_warning"]


def test_engine_db_path_accepts_live_engine_private_attr():
    from pathlib import Path

    from live_trader.broker_reconcile import _engine_db_path

    class FakeEngine:
        _db_path = Path("/tmp/trading.db")

    assert _engine_db_path(FakeEngine()) == Path("/tmp/trading.db")


def test_live_stops_for_symbol_does_not_fallback_to_wrong_side_for_long():
    from live_trader.broker_reconcile import live_stops_for_symbol

    class Client:
        def get_orders(self, filter=None):
            return [
                _order(side="buy", stop_price=182.1, oid="buy-only"),
            ]

    assert live_stops_for_symbol(Client(), "BE", "long") == []


def test_live_stops_for_symbol_prefers_buy_stop_for_short():
    from live_trader.broker_reconcile import live_stops_for_symbol

    class Client:
        def get_orders(self, filter=None):
            return [
                _order(side="sell", stop_price=99.0),
                _order(side="buy", stop_price=85.45, oid="buy-stop"),
            ]

    stops = live_stops_for_symbol(Client(), "NBIS", "short")
    assert len(stops) == 1
    assert float(stops[0].stop_price) == 85.45


def test_stop_state_for_symbol_side_filter():
    stops = {
        "NBIS": [
            _order(side="sell", stop_price=1.0),
            _order(side="buy", stop_price=85.45, oid="s1"),
        ]
    }
    state = _stop_state_for_symbol("NBIS", stops, side="short")
    assert state["stop_order_active"] is True
    assert state["stop_price"] == 85.45
    assert state["stop_order_id"] == "s1"