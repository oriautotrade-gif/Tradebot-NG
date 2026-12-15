"""Protective stop side/price guards and misaligned broker stops."""

from __future__ import annotations

from types import SimpleNamespace

from live_trader.broker_reconcile import _pick_stop_orders, cancel_misaligned_stop_orders, live_stops_for_symbol
from live_trader.live_positions import _stop_fields
from live_trader.stop_guard import (
    correct_protective_stop_price,
    prepare_stop_order_request,
    stop_triggers_in_wrong_direction,
)


class _Side:
    def __init__(self, value: str):
        self.value = value


def _stop_order(*, side: str, stop_price: float, oid: str = "1"):
    return SimpleNamespace(
        id=oid,
        side=_Side(side),
        stop_price=stop_price,
        type=SimpleNamespace(value="stop"),
        status=SimpleNamespace(value="new"),
    )


def test_long_stop_at_or_above_bid_is_wrong_direction():
    assert stop_triggers_in_wrong_direction("long", 182.1, bid=180.0, ask=180.05)
    fixed = correct_protective_stop_price("long", 182.1, bid=180.0, ask=180.05)
    assert fixed == 179.99


def test_short_stop_at_or_below_ask_is_wrong_direction():
    assert stop_triggers_in_wrong_direction("short", 85.0, bid=86.0, ask=86.1)
    fixed = correct_protective_stop_price("short", 85.0, bid=86.0, ask=86.1)
    assert fixed == 86.11


def test_prepare_stop_order_uses_sell_for_long():
    req = prepare_stop_order_request(
        position_side="long",
        qty=237,
        stop_price=182.1,
        bid=180.0,
        ask=180.1,
        symbol="BE",
        time_in_force=__import__("alpaca.trading.enums", fromlist=["TimeInForce"]).TimeInForce.DAY,
    )
    assert req is not None
    assert str(req.side.value).lower() == "sell"
    assert float(req.stop_price) < 180.0


def test_pick_stop_orders_never_falls_back_to_wrong_side():
    """Regression: BUY stop at 182.10 must not count as protection for a long."""
    orders = [_stop_order(side="buy", stop_price=182.1, oid="bad")]
    assert _pick_stop_orders(orders, "long") == []
    price, oid, active, _ = _stop_fields(orders, "long")
    assert active is False
    assert price is None


def test_live_stops_for_long_ignores_buy_stop():
    class Client:
        def get_orders(self, filter=None):
            return [_stop_order(side="buy", stop_price=182.1)]

    assert live_stops_for_symbol(Client(), "BE", "long") == []


def test_cancel_misaligned_stop_orders():
    canceled: list[str] = []

    class Client:
        def get_orders(self, filter=None):
            return [_stop_order(side="buy", stop_price=182.1, oid="bad-id")]

        def cancel_order_by_id(self, oid):
            canceled.append(str(oid))

    n = cancel_misaligned_stop_orders(Client(), "BE", "long", log_dir=None)
    assert n == 1
    assert canceled == ["bad-id"]


def test_be_incident_scenario_wrong_buy_stop_not_counted_as_protected():
    """Engine thought it was protected; long was exposed to wash-trade rejections."""
    broker_stops = [_stop_order(side="buy", stop_price=182.1, oid="aada6a9f")]
    aligned = _pick_stop_orders(broker_stops, "long")
    assert aligned == []
    _, _, active, _ = _stop_fields(broker_stops, "long")
    assert active is False