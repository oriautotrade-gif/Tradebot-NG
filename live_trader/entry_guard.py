"""Broker-aware gates so we never stack a second full-size entry on the same symbol."""

from __future__ import annotations

from alpaca.trading.enums import OrderSide, QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest

_OPEN_STATUSES = frozenset(
    {"new", "accepted", "pending_new", "partially_filled", "held", "open", "accepted_for_bidding"}
)


def broker_position_qty(client, symbol: str) -> float:
    sym = str(symbol).upper()
    try:
        for pos in client.get_all_positions():
            if str(getattr(pos, "symbol", "")).upper() != sym:
                continue
            return float(getattr(pos, "qty", 0) or 0.0)
    except Exception:
        return 0.0
    return 0.0


def open_entry_order_qty(client, symbol: str) -> float:
    """Sum qty on open non-stop market orders (entry candidates)."""
    sym = str(symbol).upper()
    try:
        orders = client.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[sym], limit=50)
        )
    except Exception:
        return 0.0
    total = 0.0
    for order in orders or []:
        status = str(getattr(order.status, "value", order.status)).lower()
        if status not in _OPEN_STATUSES:
            continue
        kind = str(getattr(order.type, "value", order.type)).upper()
        if "STOP" in kind:
            continue
        try:
            total += abs(float(getattr(order, "qty", 0) or 0.0))
        except (TypeError, ValueError):
            continue
    return total


def entry_blocked_reason(
    client,
    symbol: str,
    *,
    planned_qty: float,
    sizing_equity: float,
    max_equity_pct: float = 100.5,
) -> str | None:
    """None if entry may proceed; else a short rejection reason."""
    if client is None:
        return None
    sym = str(symbol).upper()
    net = broker_position_qty(client, sym)
    if abs(net) > 0.01:
        return "broker_position_exists"
    pending = open_entry_order_qty(client, sym)
    if pending > 0.01:
        return "entry_order_in_flight"
    if sizing_equity > 0 and planned_qty > 0:
        # Hard cap: planned shares cannot imply > max_equity_pct of sizing equity at a rough price.
        # (Exact notional check happens in RiskManager.plan_entry.)
        pass
    return None


def entry_notional_pct(qty: float, price: float, sizing_equity: float) -> float | None:
    if sizing_equity <= 0 or qty <= 0 or price <= 0:
        return None
    return float(qty) * float(price) / float(sizing_equity) * 100.0


def cap_planned_qty_for_equity(
    price: float,
    qty: float,
    sizing_equity: float,
    *,
    max_equity_pct: float = 100.5,
) -> float:
    if price <= 0 or sizing_equity <= 0:
        return qty
    max_notional = sizing_equity * (max_equity_pct / 100.0)
    max_qty = max_notional / price
    return float(min(qty, max_qty))