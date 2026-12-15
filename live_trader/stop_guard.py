"""Validate protective stop prices and order sides before broker submit."""

from __future__ import annotations

from alpaca.trading.enums import OrderSide


def position_side_from_qty(qty_raw: float) -> str | None:
    if qty_raw > 0:
        return "long"
    if qty_raw < 0:
        return "short"
    return None


def exit_order_side_for_position(position_side: str | None) -> str | None:
    if position_side == "long":
        return "sell"
    if position_side == "short":
        return "buy"
    return None


def order_side_matches_position(position_side: str | None, order_side) -> bool:
    want = exit_order_side_for_position(position_side)
    if want is None:
        return True
    got = str(getattr(order_side, "value", order_side)).lower()
    return got == want


def stop_triggers_in_wrong_direction(position_side: str, stop_price: float, *, bid: float, ask: float) -> bool:
    """True when a stop-market would not protect the position (long stop at/above market, etc.)."""
    if position_side == "long":
        ref = bid if bid > 0 else ask
        return ref > 0 and stop_price >= ref
    if position_side == "short":
        ref = ask if ask > 0 else bid
        return ref > 0 and stop_price <= ref
    return False


def correct_protective_stop_price(
    position_side: str,
    stop_price: float,
    *,
    bid: float,
    ask: float,
    tick: float = 0.01,
) -> float | None:
    """Clamp stop to the valid side of the market; None if no usable quote."""
    if position_side == "long":
        ref = bid if bid > 0 else ask
        if ref <= 0:
            return None
        if stop_price >= ref:
            return round(ref - tick, 2)
        return stop_price
    if position_side == "short":
        ref = ask if ask > 0 else bid
        if ref <= 0:
            return None
        if stop_price <= ref:
            return round(ref + tick, 2)
        return stop_price
    return None


def prepare_stop_order_request(
    *,
    position_side: str,
    qty: float,
    stop_price: float,
    bid: float,
    ask: float,
    symbol: str,
    time_in_force,
    tick: float = 0.01,
):
    """Return a StopOrderRequest or None if quotes are missing / side invalid."""
    from alpaca.trading.requests import StopOrderRequest

    exit_side = exit_order_side_for_position(position_side)
    if exit_side is None or qty <= 0:
        return None
    corrected = correct_protective_stop_price(
        position_side, float(stop_price), bid=bid, ask=ask, tick=tick
    )
    if corrected is None:
        return None
    side = OrderSide.SELL if exit_side == "sell" else OrderSide.BUY
    return StopOrderRequest(
        symbol=str(symbol).upper(),
        qty=qty,
        side=side,
        time_in_force=time_in_force,
        stop_price=corrected,
    )