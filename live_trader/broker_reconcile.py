"""Alpaca position/stop reconciliation helpers."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import GetOrdersRequest, MarketOrderRequest, StopOrderRequest

from db.database import connect
from live_trader.symbol_trader import TraderState, submit_order
from utils.logger import emit_log


def _engine_db_path(engine) -> Path | None:
    """LiveEngine uses ``_db_path``; dashboard reconcile passes ``db_path`` on a namespace."""
    raw = getattr(engine, "db_path", None) or getattr(engine, "_db_path", None)
    if raw is None:
        return None
    return Path(raw)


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


def _pick_stop_orders(orders: list, side: str | None) -> list:
    if not orders or side not in ("long", "short"):
        return orders
    want = "sell" if side == "long" else "buy"
    matched = [o for o in orders if str(getattr(o.side, "value", o.side)).lower() == want]
    return matched or orders


def _filter_stop_orders(orders: list) -> list:
    out: list = []
    for order in orders or []:
        kind = str(getattr(order.type, "value", order.type)).upper()
        if "STOP" not in kind or "LIMIT" in kind:
            continue
        status = str(getattr(order.status, "value", order.status)).lower()
        if status not in _LIVE_STOP_STATUSES:
            continue
        out.append(order)
    return out


def live_stops_for_symbol(client, symbol: str, side: str | None = None) -> list:
    """Open protective stop orders for one symbol (symbol-scoped query, then side filter)."""
    sym = str(symbol).upper()
    orders: list = []
    try:
        orders = list(
            client.get_orders(
                filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[sym], limit=50)
            )
            or []
        )
    except Exception:
        orders = []
    stops = _pick_stop_orders(_filter_stop_orders(orders), side)
    if stops:
        return stops
    return _pick_stop_orders(_filter_stop_orders(open_stop_orders(client).get(sym, [])), side)


def _sync_stop_from_orders(trader, orders: list) -> bool:
    if not orders:
        return False
    order = orders[0]
    trader.stop_order_id = str(getattr(order, "id", "") or "") or trader.stop_order_id
    price = getattr(order, "stop_price", None)
    if price is not None:
        trader.stop_price = float(price)
    return True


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
    if trader.stop_order_id:
        try:
            order = trader.client.get_order_by_id(trader.stop_order_id)
            status = str(getattr(getattr(order, "status", ""), "value", order.status)).lower()
            if status in {"new", "accepted", "pending_new", "held", "partially_filled"}:
                price = getattr(order, "stop_price", None)
                if price is not None:
                    trader.stop_price = float(price)
                return True
        except Exception:
            pass
    stops = live_stops_for_symbol(trader.client, trader.symbol, trader.side)
    if not stops:
        time.sleep(0.4)
        stops = live_stops_for_symbol(trader.client, trader.symbol, trader.side)
    if _sync_stop_from_orders(trader, stops):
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
    stops = live_stops_for_symbol(trader.client, trader.symbol, trader.side)
    if _sync_stop_from_orders(trader, stops):
        emit_log(
            "live_trader",
            "INFO",
            "stop already at broker; skip resubmit",
            symbol=trader.symbol,
            event_type="stop_resubmit_skipped",
            log_dir=log_dir,
        )
        return True
    order = submit_order(trader.client, request, trader.symbol, "stop resubmitted", log_dir)
    trader.stop_order_id = str(order.id)
    trader.stop_price = stop
    trader._event(now, "stop_set", stop, bid, ask, stop, "stop resubmitted after reconcile")
    return True


def _order_time(order) -> datetime | None:
    for attr in ("filled_at", "submitted_at", "created_at"):
        raw = getattr(order, attr, None)
        if raw is None:
            continue
        if isinstance(raw, datetime):
            return raw
        if isinstance(raw, str):
            try:
                return datetime.fromisoformat(raw.replace("Z", "+00:00"))
            except ValueError:
                continue
    return None


def _latest_filled_exit_order(client, symbol: str, side: str, after: datetime | None = None):
    sym = str(symbol).upper()
    exit_side = "buy" if side == "short" else "sell"
    try:
        orders = list(
            client.get_orders(
                filter=GetOrdersRequest(status=QueryOrderStatus.CLOSED, symbols=[sym], limit=20)
            )
            or []
        )
    except Exception:
        return None
    for order in orders:
        status = str(getattr(order.status, "value", order.status)).lower()
        if status != "filled":
            continue
        if str(getattr(order.side, "value", order.side)).lower() != exit_side:
            continue
        kind = str(getattr(order.type, "value", order.type)).lower()
        if kind not in ("stop", "market") and "stop" not in kind:
            continue
        when = _order_time(order)
        if after is not None and when is not None and when < after:
            continue
        return order
    return None


def reconcile_missed_exits(client, engine, now: datetime) -> None:
    """Close DB trades when the broker is flat but we missed the fill event (e.g. during restart)."""
    db_path = _engine_db_path(engine)
    if db_path is None or not db_path.exists():
        return
    log_dir = getattr(engine, "log_dir", None)
    try:
        open_syms = {
            str(getattr(p, "symbol", "")).upper()
            for p in client.get_all_positions()
            if float(getattr(p, "qty", 0) or 0.0) != 0.0
        }
    except Exception:
        return
    conn = connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT trade_id, symbol, side, entry_price, qty, entry_time
            FROM trades
            WHERE exit_time IS NULL AND mode IN ('paper', 'live')
            """
        ).fetchall()
    finally:
        conn.close()
    for row in rows:
        sym = str(row["symbol"]).upper()
        if sym in open_syms:
            continue
        entry_when = None
        if row["entry_time"]:
            try:
                entry_when = datetime.fromisoformat(str(row["entry_time"]))
            except ValueError:
                entry_when = None
        order = _latest_filled_exit_order(client, sym, str(row["side"]), entry_when)
        if order is None:
            continue
        price = float(getattr(order, "filled_avg_price", 0) or 0.0)
        if price <= 0:
            continue
        filled_at = getattr(order, "filled_at", None) or now
        if isinstance(filled_at, str):
            filled_at = datetime.fromisoformat(filled_at.replace("Z", "+00:00"))
        kind = str(getattr(order.type, "value", order.type)).lower()
        reason = "stop" if "stop" in kind else "market"
        trader = engine.by_symbol.get(sym)
        if trader is not None and trader.trade_id == row["trade_id"]:
            trader.entry_price = float(row["entry_price"])
            trader.qty = float(row["qty"])
            trader.side = str(row["side"])
            trader.state = TraderState.IN_POSITION
            trader.on_exit_fill(price, price, price, filled_at, reason)
        else:
            entry = float(row["entry_price"])
            qty = float(row["qty"])
            side = str(row["side"])
            if side == "long":
                pnl_pct = (price - entry) / entry * 100.0
            else:
                pnl_pct = (entry - price) / entry * 100.0
            pnl_usd = pnl_pct / 100.0 * entry * qty
            conn = connect(db_path)
            try:
                conn.execute(
                    """
                    UPDATE trades
                    SET exit_time = ?, exit_price = ?, exit_reason = ?, pnl_usd = ?, pnl_pct = ?
                    WHERE trade_id = ?
                    """,
                    (filled_at.isoformat(), price, reason, pnl_usd, pnl_pct, row["trade_id"]),
                )
                conn.commit()
            finally:
                conn.close()
        emit_log(
            "live_trader",
            "INFO",
            "reconciled missed exit from broker",
            symbol=sym,
            event_type="missed_exit_reconciled",
            context={"trade_id": row["trade_id"], "exit_price": price, "reason": reason},
            log_dir=log_dir,
        )


def audit_positions_and_stops(client, engine, now: datetime) -> None:
    """Log and alert on orphan positions or missing protective stops."""
    log_dir = engine.log_dir
    try:
        positions = list(client.get_all_positions())
    except Exception:
        return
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
        side = "long" if qty_raw > 0 else "short"
        sym_stops = live_stops_for_symbol(client, sym, side)
        if not sym_stops:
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
        side = "long" if float(getattr(pos, "qty", 0) or 0) > 0 else "short"
        sym_stops = live_stops_for_symbol(client, sym, side)
        _sync_stop_from_orders(trader, sym_stops)
    reconcile_missed_exits(client, engine, now)
    audit_positions_and_stops(client, engine, now)
    emit_log(
        "live_trader",
        "INFO",
        "broker reconcile finished",
        context={"positions": len(positions), "symbols": list(engine.symbols)},
        log_dir=log_dir,
    )