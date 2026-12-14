"""Alpaca position/stop reconciliation helpers."""

from __future__ import annotations

from datetime import datetime

from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import GetOrdersRequest, MarketOrderRequest, StopOrderRequest

from live_trader.symbol_trader import TraderState, submit_order
from utils.logger import emit_log


_LIVE_STOP_STATUSES = frozenset(
    {"new", "accepted", "pending_new", "partially_filled", "held", "open", "accepted_for_bidding"}
)


def open_stop_orders(client) -> dict[str, list]:
    orders = []
    try:
        orders = list(client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=200)) or [])
    except Exception:
        orders = []
    if not orders:
        try:
            orders = list(client.get_orders() or [])
        except Exception:
            return {}
    by_symbol: dict[str, list] = {}
    for order in orders:
        kind = str(getattr(order.type, "value", order.type)).upper()
        if "STOP" not in kind or "LIMIT" in kind:
            continue
        status = str(getattr(order.status, "value", order.status)).lower()
        if status not in _LIVE_STOP_STATUSES:
            continue
        sym = str(getattr(order, "symbol", "")).upper()
        if sym:
            by_symbol.setdefault(sym, []).append(order)
    return by_symbol


def flatten_broker_position(client, symbol: str, qty: float, side: str, log_dir, reason: str) -> bool:
    """Market-close one broker position. Long -> sell, short -> buy."""
    if qty <= 0:
        return False
    exit_side = OrderSide.SELL if side == "long" else OrderSide.BUY
    request = MarketOrderRequest(
        symbol=str(symbol).upper(),
        qty=qty,
        side=exit_side,
        time_in_force=TimeInForce.DAY,
    )
    submit_order(client, request, symbol, f"market exit ({reason})", log_dir)
    return True


def flatten_all_broker_positions(client, log_dir, reason: str) -> int:
    """Market-close every open position at the broker."""
    try:
        positions = list(client.get_all_positions())
    except Exception:
        return 0
    closed = 0
    for pos in positions:
        qty_raw = float(getattr(pos, "qty", 0) or 0.0)
        if qty_raw == 0.0:
            continue
        side = "long" if qty_raw > 0 else "short"
        if flatten_broker_position(client, str(pos.symbol), abs(qty_raw), side, log_dir, reason):
            closed += 1
    return closed


def cancel_open_orders_for_symbol(client, symbol: str) -> int:
    sym = str(symbol).upper()
    try:
        orders = client.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[sym], limit=50)
        )
    except Exception:
        return 0
    n = 0
    for order in orders or []:
        try:
            client.cancel_order_by_id(order.id)
            n += 1
        except Exception:
            pass
    return n


def ensure_initial_stop(trader, now: datetime, log_dir) -> bool:
    """Submit a protective stop when IN_POSITION but no live stop order exists."""
    if trader.state != TraderState.IN_POSITION or trader.side is None or trader.qty <= 0:
        return False
    if trader.client is None:
        return False
    stops = open_stop_orders(trader.client).get(trader.symbol, [])
    if stops:
        order = stops[0]
        trader.stop_order_id = str(getattr(order, "id", "") or "") or trader.stop_order_id
        price = getattr(order, "stop_price", None)
        if price is not None:
            trader.stop_price = float(price)
        return True
    bid, ask = float(trader.bid or 0.0), float(trader.ask or 0.0)
    if bid <= 0 or ask <= 0:
        return False
    offset = trader.params.initial_stop_offset_pct / 100.0
    if trader.side == "long":
        stop = round(bid * (1.0 - offset), 2)
        exit_side = OrderSide.SELL
    else:
        stop = round(ask * (1.0 + offset), 2)
        exit_side = OrderSide.BUY
    request = StopOrderRequest(
        symbol=trader.symbol,
        qty=trader.qty,
        side=exit_side,
        time_in_force=TimeInForce.DAY,
        stop_price=stop,
    )
    order = submit_order(trader.client, request, trader.symbol, "stop resubmitted", log_dir)
    trader.stop_order_id = str(order.id)
    trader.stop_price = stop
    trader._event(now, "stop_set", stop, bid, ask, stop, "stop resubmitted after reconcile")
    return True


def audit_positions_and_stops(client, engine, now: datetime) -> None:
    """Log and alert on orphan positions or missing protective stops."""
    log_dir = engine.log_dir
    try:
        positions = list(client.get_all_positions())
    except Exception:
        return
    stops = open_stop_orders(client)
    watchlist = {str(s).upper() for s in engine.symbols}
    for pos in positions:
        sym = str(getattr(pos, "symbol", "")).upper()
        qty_raw = float(getattr(pos, "qty", 0) or 0.0)
        if qty_raw == 0.0:
            continue
        if sym not in watchlist:
            emit_log(
                "live_trader",
                "ERROR",
                "orphan broker position (not on today's watchlist)",
                symbol=sym,
                event_type="orphan_position",
                context={"qty": qty_raw},
                log_dir=log_dir,
            )
        if sym not in stops:
            emit_log(
                "live_trader",
                "ERROR",
                "position has no open stop order at broker",
                symbol=sym,
                event_type="position_without_stop",
                context={"qty": qty_raw},
                log_dir=log_dir,
            )
            trader = engine.by_symbol.get(sym)
            if trader is not None and trader.state == TraderState.IN_POSITION:
                ensure_initial_stop(trader, now, log_dir)


def reconcile_on_startup(client, engine, now: datetime) -> None:
    """Sync trader state from broker; resubmit missing stops for managed symbols."""
    log_dir = engine.log_dir
    emit_log("live_trader", "INFO", "broker reconcile started", log_dir=log_dir)
    try:
        positions = list(client.get_all_positions())
    except Exception as exc:
        emit_log(
            "live_trader",
            "WARNING",
            "broker reconcile skipped",
            context={"error": type(exc).__name__},
            log_dir=log_dir,
        )
        return
    stops = open_stop_orders(client)
    for pos in positions:
        sym = str(getattr(pos, "symbol", "")).upper()
        trader = engine.by_symbol.get(sym)
        if trader is None:
            continue
        trader.apply_broker_position(pos)
        sym_stops = stops.get(sym, [])
        if sym_stops:
            order = sym_stops[0]
            trader.stop_order_id = str(getattr(order, "id", "") or "") or trader.stop_order_id
            price = getattr(order, "stop_price", None)
            if price is not None:
                trader.stop_price = float(price)
    audit_positions_and_stops(client, engine, now)
    emit_log(
        "live_trader",
        "INFO",
        "broker reconcile finished",
        context={"positions": len(positions), "symbols": list(engine.symbols)},
        log_dir=log_dir,
    )