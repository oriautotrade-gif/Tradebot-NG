"""Alpaca position/stop reconciliation helpers."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import GetOrdersRequest, LimitOrderRequest, MarketOrderRequest, StopOrderRequest

from db.database import connect
from live_trader.entry_guard import broker_position_qty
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


def _exit_order_side_for_position(side: str | None) -> str | None:
    from live_trader.stop_guard import exit_order_side_for_position

    return exit_order_side_for_position(side)


def _broker_position_side(pos) -> str:
    qty_raw = float(getattr(pos, "qty", 0) or 0.0)
    ps = getattr(pos, "side", None)
    if ps is not None:
        label = str(getattr(ps, "value", ps)).lower()
        if "short" in label and qty_raw != 0.0:
            return "short"
        if "long" in label and qty_raw != 0.0:
            return "long"
    return "long" if qty_raw > 0 else "short"


def _pick_stop_orders(orders: list, side: str | None) -> list:
    if not orders or side not in ("long", "short"):
        return orders
    want = _exit_order_side_for_position(side)
    return [o for o in orders if str(getattr(o.side, "value", o.side)).lower() == want]


def cancel_misaligned_stop_orders(client, symbol: str, position_side: str | None, *, log_dir=None) -> int:
    """Cancel open stop orders on the wrong exit side (e.g. BUY stop while long)."""
    want = _exit_order_side_for_position(position_side)
    if want is None:
        return 0
    sym = str(symbol).upper()
    try:
        orders = client.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[sym], limit=50)
        )
    except Exception:
        return 0
    n = 0
    for order in _filter_stop_orders(list(orders or [])):
        got = str(getattr(order.side, "value", order.side)).lower()
        if got == want:
            continue
        try:
            client.cancel_order_by_id(order.id)
            n += 1
            emit_log(
                "live_trader",
                "WARNING",
                "canceled misaligned stop order",
                symbol=sym,
                event_type="misaligned_stop_canceled",
                context={
                    "order_id": str(getattr(order, "id", "")),
                    "order_side": got,
                    "position_side": position_side,
                    "stop_price": getattr(order, "stop_price", None),
                },
                log_dir=log_dir,
            )
        except Exception:
            pass
    return n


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


def _order_status_value(order) -> str:
    return str(getattr(getattr(order, "status", ""), "value", order.status)).lower()


def _broker_clock_open(client) -> bool | None:
    try:
        return bool(client.get_clock().is_open)
    except Exception:
        return None


def _wait_order_done(client, order_id: str, *, timeout: float = 60.0):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = client.get_order_by_id(order_id)
        status = _order_status_value(last)
        if status in {"filled", "canceled", "cancelled", "expired", "rejected"}:
            return last
        time.sleep(0.25)
    return last


def flatten_broker_position(client, symbol: str, qty: float, side: str, log_dir, reason: str) -> bool:
    """Market-close one broker position. Long -> sell, short -> buy."""
    outcome = emergency_flatten_position(client, str(symbol).upper(), log_dir, reason, qty_hint=qty, side_hint=side)
    return bool(outcome.get("ok"))


def emergency_flatten_position(
    client,
    symbol: str,
    log_dir,
    reason: str,
    *,
    qty_hint: float | None = None,
    side_hint: str | None = None,
    wait_timeout: float = 75.0,
) -> dict[str, object]:
    """Flatten one symbol at the broker. Releases stop-held qty when needed; waits for fill."""
    sym = str(symbol).upper()
    result: dict[str, object] = {
        "symbol": sym,
        "ok": False,
        "qty": 0.0,
        "side": side_hint,
        "fill_price": None,
        "order_type": None,
        "error": None,
    }
    qty = float(qty_hint or 0.0)
    side = side_hint
    try:
        positions = [p for p in client.get_all_positions() if str(getattr(p, "symbol", "")).upper() == sym]
    except Exception as exc:
        result["error"] = type(exc).__name__
        return result
    if not positions:
        result["ok"] = True
        result["note"] = "already_flat"
        cancel_open_orders_for_symbol(client, sym)
        return result
    pos = positions[0]
    qty_raw = float(getattr(pos, "qty", 0) or 0.0)
    if qty_raw == 0.0:
        result["ok"] = True
        result["note"] = "already_flat"
        cancel_open_orders_for_symbol(client, sym)
        return result
    qty = abs(qty_raw)
    side = "long" if qty_raw > 0 else "short"
    result["qty"] = qty
    result["side"] = side
    exit_side = OrderSide.SELL if side == "long" else OrderSide.BUY
    market_open = _broker_clock_open(client)

    def _submit_market():
        request = MarketOrderRequest(
            symbol=sym,
            qty=qty,
            side=exit_side,
            time_in_force=TimeInForce.DAY,
        )
        return submit_order(client, request, sym, f"emergency exit ({reason})", log_dir)

    order = None
    order_type = "market"
    try:
        order = _submit_market()
    except Exception as exc:
        lowered = str(exc).lower()
        if "held_for_orders" in lowered or "40310000" in lowered:
            cancel_open_orders_for_symbol(client, sym)
            time.sleep(0.5)
            try:
                order = _submit_market()
            except Exception as retry_exc:
                result["error"] = type(retry_exc).__name__
                return result
        elif market_open is False:
            order = None
        else:
            result["error"] = type(exc).__name__
            return result

    if order is None and market_open is False:
        cancel_open_orders_for_symbol(client, sym)
        time.sleep(0.3)
        mkt = float(getattr(pos, "current_price", 0) or 0.0)
        if mkt <= 0:
            result["error"] = "no_quote"
            return result
        cushion = 1.02 if exit_side == OrderSide.BUY else 0.98
        limit_price = round(mkt * cushion, 2)
        try:
            order = client.submit_order(
                LimitOrderRequest(
                    symbol=sym,
                    qty=qty,
                    side=exit_side,
                    time_in_force=TimeInForce.DAY,
                    limit_price=limit_price,
                    extended_hours=True,
                )
            )
            order_type = "limit_extended"
        except Exception as exc:
            result["error"] = type(exc).__name__
            return result

    if order is None:
        result["error"] = "order_not_submitted"
        return result

    result["order_type"] = order_type
    order_id = str(getattr(order, "id", "") or "")
    if not order_id:
        result["error"] = "missing_order_id"
        return result
    final = _wait_order_done(client, order_id, timeout=wait_timeout)
    if final is None:
        result["error"] = "timeout"
    else:
        status = _order_status_value(final)
        if status == "filled":
            result["ok"] = True
            avg = getattr(final, "filled_avg_price", None)
            if avg is not None:
                result["fill_price"] = float(avg)
        else:
            result["error"] = status or "unknown"

    cancel_open_orders_for_symbol(client, sym)
    try:
        still = [p for p in client.get_all_positions() if str(getattr(p, "symbol", "")).upper() == sym]
        if not still:
            result["ok"] = True
    except Exception:
        pass
    return result


def emergency_flatten_all_positions(client, log_dir, reason: str) -> list[dict[str, object]]:
    try:
        positions = list(client.get_all_positions())
    except Exception:
        return []
    symbols: list[str] = []
    for pos in positions:
        qty_raw = float(getattr(pos, "qty", 0) or 0.0)
        if qty_raw != 0.0:
            symbols.append(str(getattr(pos, "symbol", "")).upper())
    outcomes: list[dict[str, object]] = []
    for sym in symbols:
        if sym:
            outcomes.append(emergency_flatten_position(client, sym, log_dir, reason))
    return outcomes


def flatten_all_broker_positions(client, log_dir, reason: str) -> int:
    """Market-close every open position at the broker."""
    outcomes = emergency_flatten_all_positions(client, log_dir, reason)
    return sum(1 for item in outcomes if item.get("ok"))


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
    broker_net = broker_position_qty(trader.client, trader.symbol)
    expected = trader.qty if trader.side == "long" else -trader.qty
    if abs(broker_net) < 0.01 or (broker_net > 0) != (expected > 0):
        emit_log(
            "live_trader",
            "WARNING",
            "skip stop: broker position does not match trader",
            symbol=trader.symbol,
            event_type="stop_skip_broker_mismatch",
            context={"broker_net": broker_net, "trader_side": trader.side, "trader_qty": trader.qty},
            log_dir=log_dir,
        )
        return False
    cancel_misaligned_stop_orders(
        trader.client, trader.symbol, trader.side, log_dir=log_dir
    )
    if trader.stop_order_id:
        try:
            order = trader.client.get_order_by_id(trader.stop_order_id)
            status = str(getattr(getattr(order, "status", ""), "value", order.status)).lower()
            if status in {"new", "accepted", "pending_new", "held", "partially_filled"}:
                from live_trader.stop_guard import order_side_matches_position, stop_triggers_in_wrong_direction

                if order_side_matches_position(trader.side, order.side):
                    price = getattr(order, "stop_price", None)
                    if price is not None:
                        sp = float(price)
                        bid, ask = float(trader.bid or 0.0), float(trader.ask or 0.0)
                        if not stop_triggers_in_wrong_direction(trader.side, sp, bid=bid, ask=ask):
                            trader.stop_price = sp
                            return True
                trader.stop_order_id = None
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
    else:
        stop = round(ask * (1.0 + offset), 2)
    from live_trader.stop_guard import prepare_stop_order_request

    request = prepare_stop_order_request(
        position_side=trader.side,
        qty=trader.qty,
        stop_price=stop,
        bid=bid,
        ask=ask,
        symbol=trader.symbol,
        time_in_force=TimeInForce.DAY,
    )
    if request is None:
        return False
    stop = float(request.stop_price)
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
        if after is not None and when is not None and when <= after:
            continue
        return order
    return None


def reconcile_missed_exits(client, engine, now: datetime) -> None:
    """Close DB trades when the broker is flat but we missed the fill event (e.g. during restart)."""
    from live_trader.trade_phantoms import _find_engine_sibling, is_phantom_partial_reconcile_row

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
            SELECT trade_id, symbol, side, entry_price, qty, entry_time, entry_sizing_equity,
                   params_snapshot_json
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
        if is_phantom_partial_reconcile_row(
            trade_id=str(row["trade_id"]),
            params_snapshot_json=row["params_snapshot_json"],
            entry_sizing_equity=row["entry_sizing_equity"],
        ):
            conn_chk = connect(db_path)
            try:
                siblings = [
                    dict(r)
                    for r in conn_chk.execute(
                        """
                        SELECT trade_id, symbol, qty, entry_time, entry_sizing_equity, params_snapshot_json
                        FROM trades
                        WHERE symbol = ? AND exit_time IS NULL AND mode IN ('paper', 'live')
                        """,
                        (sym,),
                    ).fetchall()
                ]
            finally:
                conn_chk.close()
            phantom = dict(row)
            if _find_engine_sibling(siblings + [phantom], phantom) is not None:
                conn = connect(db_path)
                try:
                    conn.execute("DELETE FROM trade_events WHERE trade_id = ?", (row["trade_id"],))
                    conn.execute("DELETE FROM trades WHERE trade_id = ?", (row["trade_id"],))
                    conn.commit()
                finally:
                    conn.close()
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
        if entry_when is not None and filled_at is not None:
            entry_cmp = entry_when if entry_when.tzinfo else entry_when.replace(tzinfo=timezone.utc)
            fill_cmp = filled_at if filled_at.tzinfo else filled_at.replace(tzinfo=timezone.utc)
            if fill_cmp <= entry_cmp:
                continue
        kind = str(getattr(order.type, "value", order.type)).lower()
        reason = "stop" if "stop" in kind else "market"
        trader = engine.by_symbol.get(sym)
        live_positions = _broker_positions_map(client)
        touch_trader = (
            trader is not None
            and trader.trade_id == row["trade_id"]
            and trader.state in {TraderState.IN_POSITION, TraderState.EXITING}
            and sym not in live_positions
        )
        entry = float(row["entry_price"])
        qty = float(row["qty"])
        side = str(row["side"])
        from live_trader.symbol_trader import realized_pnl

        pnl_usd, pnl_pct = realized_pnl(side, entry, price, qty)
        if touch_trader:
            trader.entry_price = entry
            trader.qty = qty
            trader.side = side
            trader.on_exit_fill(price, price, price, filled_at, reason, exit_qty=qty)
        else:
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


def cancel_all_open_orders(client) -> int:
    """Cancel every open order at the broker (stale stops/entries)."""
    try:
        orders = list(client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=200)) or [])
    except Exception:
        return 0
    cancelled = 0
    for order in orders or []:
        try:
            client.cancel_order_by_id(order.id)
            cancelled += 1
        except Exception:
            pass
    return cancelled


def _broker_positions_map(client) -> dict[str, object]:
    try:
        positions = list(client.get_all_positions())
    except Exception:
        return {}
    out: dict[str, object] = {}
    for pos in positions:
        sym = str(getattr(pos, "symbol", "")).upper()
        qty_raw = float(getattr(pos, "qty", 0) or 0.0)
        if sym and qty_raw != 0.0:
            out[sym] = pos
    return out


def _engine_manages_symbol(engine, symbol: str) -> bool:
    trader = engine.by_symbol.get(str(symbol).upper())
    if trader is None:
        return False
    return trader.state in {TraderState.ENTERING, TraderState.IN_POSITION, TraderState.EXITING}


def _entry_sizing_equity_for_adopt(engine, trader) -> float | None:
    if trader is not None:
        sizing = getattr(trader, "_entry_sizing_equity", None)
        if sizing is not None and float(sizing) > 0:
            return float(sizing)
    risk = getattr(engine, "risk", None)
    if risk is not None:
        for attr in ("equity", "start_equity"):
            val = getattr(risk, attr, None)
            if val is not None and float(val) > 0:
                return float(val)
    return None


def sync_open_trade_with_broker(
    db_path: Path,
    symbol: str,
    pos,
    *,
    trader=None,
    engine=None,
    log_dir=None,
) -> bool:
    """Align open DB trade qty/entry (and sizing equity when missing) with Alpaca."""
    sym = str(symbol).upper()
    qty_raw = float(getattr(pos, "qty", 0) or 0.0)
    if qty_raw == 0.0:
        return False
    qty = abs(qty_raw)
    entry = float(getattr(pos, "avg_entry_price", 0.0) or 0.0)
    conn = connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT trade_id, qty, entry_price, entry_sizing_equity
            FROM trades
            WHERE symbol = ? AND exit_time IS NULL AND mode IN ('paper', 'live')
            LIMIT 1
            """,
            (sym,),
        ).fetchone()
        if row is None:
            return False
        trade_id = row["trade_id"]
        old_qty = float(row["qty"] or 0.0)
        old_entry = float(row["entry_price"] or 0.0)
        sizing = row["entry_sizing_equity"]
        if engine is not None or trader is not None:
            adopt_eq = _entry_sizing_equity_for_adopt(engine, trader)
            if sizing is None and adopt_eq is not None:
                sizing = adopt_eq
        if qty < old_qty - 0.01:
            # Broker position can shrink mid-exit; never downsize the open trade row.
            qty = old_qty
        planned = float(getattr(trader, "qty", 0.0) or 0.0) if trader is not None else 0.0
        if planned > 0 and qty < planned * 0.95:
            return False
        qty_changed = abs(old_qty - qty) > 0.01
        entry_changed = entry > 0 and abs(old_entry - entry) > 0.0001
        sizing_changed = row["entry_sizing_equity"] is None and sizing is not None
        if not (qty_changed or entry_changed or sizing_changed):
            return False
        conn.execute(
            """
            UPDATE trades
            SET qty = ?, entry_price = ?, entry_sizing_equity = COALESCE(entry_sizing_equity, ?)
            WHERE trade_id = ?
            """,
            (qty, entry if entry > 0 else old_entry, sizing, trade_id),
        )
        conn.commit()
    finally:
        conn.close()
    if trader is not None:
        trader.qty = qty
        if entry > 0:
            trader.entry_price = entry
    emit_log(
        "live_trader",
        "INFO",
        "synced open trade row with broker",
        symbol=sym,
        event_type="open_trade_synced",
        context={"trade_id": trade_id, "qty": qty, "entry": entry},
        log_dir=log_dir,
    )
    return True


def _monitor_engine_state(db_path: Path, symbol: str) -> str | None:
    """Engine-published trader state from live_monitor_state (for reconcile guards)."""
    conn = connect(db_path)
    try:
        row = conn.execute(
            "SELECT payload_json FROM live_monitor_state WHERE symbol = ?",
            (str(symbol).upper(),),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    try:
        payload = json.loads(row["payload_json"])
    except json.JSONDecodeError:
        return None
    state = payload.get("engine_state")
    return str(state) if state else None


def reconcile_missed_entries(client, engine, now: datetime) -> None:
    """Create DB rows when Alpaca has a fill the trade stream did not persist."""
    db_path = _engine_db_path(engine)
    if db_path is None or not db_path.exists():
        return
    log_dir = getattr(engine, "log_dir", None)
    tz = ZoneInfo(getattr(engine.settings, "trading_hours").timezone)
    local = now.astimezone(tz) if now.tzinfo else now.replace(tzinfo=tz)
    by_symbol = getattr(engine, "by_symbol", None) or {}
    for sym, pos in _broker_positions_map(client).items():
        trader = by_symbol.get(sym)
        monitor_state = _monitor_engine_state(db_path, sym)
        if monitor_state in {"ENTERING", "EXITING"}:
            continue
        conn = connect(db_path)
        try:
            row = conn.execute(
                """
                SELECT trade_id FROM trades
                WHERE symbol = ? AND exit_time IS NULL AND mode IN ('paper', 'live')
                LIMIT 1
                """,
                (sym,),
            ).fetchone()
        finally:
            conn.close()
        if row is not None:
            sync_open_trade_with_broker(
                db_path,
                sym,
                pos,
                trader=trader,
                engine=engine,
                log_dir=log_dir,
            )
            continue
        if trader is not None and trader.state == TraderState.ENTERING:
            continue
        qty_raw = float(getattr(pos, "qty", 0) or 0.0)
        side = "long" if qty_raw > 0 else "short"
        qty = abs(qty_raw)
        entry = float(getattr(pos, "avg_entry_price", 0.0) or 0.0)
        planned = float(getattr(trader, "qty", 0.0) or 0.0) if trader is not None else 0.0
        if planned > 0 and qty < planned * 0.95:
            continue
        trade_id = (
            f"{sym}-{local.date().isoformat()}-reconcile-{int(time.time())}"
            if trader is None or not trader.trade_id
            else trader.trade_id
        )
        if trader is not None:
            trader.trade_id = trade_id
            trader.side = side
            trader.qty = qty
            if entry > 0:
                trader.entry_price = entry
            trader.entry_time = trader.entry_time or local
            trader.state = TraderState.IN_POSITION
        mode = (
            getattr(trader, "mode", None)
            if trader is not None
            else getattr(getattr(engine, "settings", None), "trading_environment", "paper")
        )
        mode = mode or "paper"
        params_json = "{}"
        if trader is not None:
            try:
                params_json = json.dumps(trader.params.__dict__, sort_keys=True)
            except Exception:
                params_json = "{}"
        else:
            settings = getattr(engine, "settings", None)
            db_path = _engine_db_path(engine)
            if settings is not None and db_path is not None:
                try:
                    params = _trade_params_for_symbol(settings, db_path, sym)
                    params_json = json.dumps(params.__dict__, sort_keys=True)
                except Exception:
                    params_json = "{}"
        try:
            payload = json.loads(params_json or "{}")
            if not isinstance(payload, dict):
                payload = {}
        except json.JSONDecodeError:
            payload = {}
        payload["reconciled_entry"] = True
        payload["reconciled_at"] = local.isoformat()
        params_json = json.dumps(payload, sort_keys=True)
        sizing_equity = _entry_sizing_equity_for_adopt(engine, trader)
        if sizing_equity is not None and entry > 0 and qty > 0:
            notional = qty * entry
            floor_eq = notional / 1.005
            if float(sizing_equity) < floor_eq:
                sizing_equity = floor_eq
        conn = connect(db_path)
        try:
            conn.execute(
                """
                INSERT INTO trades (
                    trade_id, mode, date, symbol, side, entry_time, entry_price,
                    qty, slippage_est, params_snapshot_json, entry_sizing_equity
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trade_id,
                    mode,
                    local.date().isoformat(),
                    sym,
                    side,
                    local.isoformat(),
                    entry,
                    qty,
                    0.0,
                    params_json,
                    sizing_equity,
                ),
            )
            conn.commit()
        finally:
            conn.close()
        emit_log(
            "live_trader",
            "INFO",
            "reconciled missed entry from broker",
            symbol=sym,
            event_type="missed_entry_reconciled",
            context={"trade_id": trade_id, "qty": qty, "side": side},
            log_dir=log_dir,
        )


def close_unmanaged_broker_positions(client, engine, now: datetime, reason: str = "orphan_close") -> list[dict]:
    """Market-close any Alpaca position the engine is not actively managing."""
    log_dir = getattr(engine, "log_dir", None)
    outcomes: list[dict] = []
    for sym in sorted(_broker_positions_map(client).keys()):
        if _engine_manages_symbol(engine, sym):
            continue
        emit_log(
            "live_trader",
            "ERROR",
            "closing unmanaged broker position",
            symbol=sym,
            event_type="orphan_position_closed",
            log_dir=log_dir,
        )
        outcomes.append(emergency_flatten_position(client, sym, log_dir, reason))
    return outcomes


def _trade_params_for_symbol(settings, db_path: Path, symbol: str):
    from config.mode_profiles import manual_mode, manual_trade_params_json
    from live_trader.symbol_trader import trade_params_for_engine

    sym = str(symbol).upper()
    if manual_mode(settings):
        return trade_params_for_engine(manual_trade_params_json(settings, sym), settings)
    conn = connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT optimized_params_json FROM daily_watchlist
            WHERE symbol = ? ORDER BY date DESC LIMIT 1
            """,
            (sym,),
        ).fetchone()
    finally:
        conn.close()
    if row is not None:
        return trade_params_for_engine(row["optimized_params_json"], settings)
    return trade_params_for_engine({}, settings)


def ensure_protective_stops_for_broker(client, engine, now: datetime) -> None:
    """Place DAY stop-market orders when Alpaca has a position but no open stop."""
    log_dir = getattr(engine, "log_dir", None)
    settings = getattr(engine, "settings", None)
    db_path = _engine_db_path(engine)
    if settings is None or db_path is None:
        return
    for sym, pos in _broker_positions_map(client).items():
        qty_raw = float(getattr(pos, "qty", 0) or 0.0)
        if qty_raw == 0.0:
            continue
        side = _broker_position_side(pos)
        cancel_misaligned_stop_orders(client, sym, side, log_dir=log_dir)
        open_stops = live_stops_for_symbol(client, sym, side)
        by_symbol = getattr(engine, "by_symbol", None) or {}
        trader = by_symbol.get(sym)
        if trader is not None and trader.state in {
            TraderState.IN_POSITION,
            TraderState.ENTERING,
        }:
            trader.side = side
            trader.qty = abs(qty_raw)
            if float(getattr(pos, "avg_entry_price", 0) or 0.0) > 0:
                trader.entry_price = float(getattr(pos, "avg_entry_price", 0) or 0.0)
            trader.state = TraderState.IN_POSITION
            mark = float(getattr(pos, "current_price", 0.0) or 0.0)
            if mark > 0:
                trader.bid = mark
                trader.ask = mark
            trader.sync_trail_state_from_quotes(float(trader.bid or 0.0), float(trader.ask or 0.0))
            if open_stops:
                _sync_stop_from_orders(trader, open_stops)
                bid = float(trader.bid or mark or 0.0)
                ask = float(trader.ask or mark or 0.0)
                trader._try_arm_trailing_stop(now)
            else:
                ensure_initial_stop(trader, now, log_dir)
                trader._try_arm_trailing_stop(now)
            continue
        if open_stops:
            continue
        conn_row = None
        conn = connect(db_path)
        try:
            conn_row = conn.execute(
                """
                SELECT trade_id FROM trades
                WHERE symbol = ? AND exit_time IS NULL AND mode IN ('paper', 'live')
                LIMIT 1
                """,
                (sym,),
            ).fetchone()
        finally:
            conn.close()
        if conn_row is None and (trader is None or trader.state not in {
            TraderState.IN_POSITION,
            TraderState.ENTERING,
        }):
            emit_log(
                "live_trader",
                "WARNING",
                "skip orphan protective stop (no open trade row and trader idle)",
                symbol=sym,
                event_type="orphan_stop_skipped",
                log_dir=log_dir,
            )
            continue
        qty = abs(qty_raw)
        entry = float(getattr(pos, "avg_entry_price", 0.0) or 0.0)
        if entry <= 0:
            continue
        params = _trade_params_for_symbol(settings, db_path, sym)
        mark = float(getattr(pos, "current_price", 0.0) or 0.0)
        bid = ask = mark
        offset = float(params.initial_stop_offset_pct) / 100.0
        if side == "long":
            seed = mark if mark > 0 else entry
            stop = round(seed * (1.0 - offset), 2)
        else:
            seed = mark if mark > 0 else entry
            stop = round(seed * (1.0 + offset), 2)
        from live_trader.stop_guard import prepare_stop_order_request

        request = prepare_stop_order_request(
            position_side=side,
            qty=qty,
            stop_price=stop,
            bid=bid,
            ask=ask,
            symbol=sym,
            time_in_force=TimeInForce.DAY,
        )
        if request is None:
            continue
        stop = float(request.stop_price)
        submit_order(client, request, sym, "protective stop on reconcile", log_dir)
        emit_log(
            "live_trader",
            "WARNING",
            "protective stop submitted from reconcile",
            symbol=sym,
            event_type="reconcile_stop_placed",
            context={"stop_price": stop, "qty": qty, "side": side},
            log_dir=log_dir,
        )


def reconcile_traders_with_broker(client, engine, now: datetime) -> None:
    """Alpaca is source of truth for open positions; sync traders and risk."""
    log_dir = getattr(engine, "log_dir", None)
    positions = _broker_positions_map(client)
    broker_syms = set(positions.keys())
    for trader in engine.traders:
        sym = trader.symbol
        if sym in broker_syms:
            trader.apply_broker_position(positions[sym])
            side = "long" if float(getattr(positions[sym], "qty", 0) or 0) > 0 else "short"
            stops = live_stops_for_symbol(client, sym, side)
            _sync_stop_from_orders(trader, stops)
            bid = float(trader.bid or 0.0)
            ask = float(trader.ask or 0.0)
            if bid > 0 and ask > 0:
                trader._try_arm_trailing_stop(now)
        elif trader.state in {TraderState.ENTERING, TraderState.IN_POSITION, TraderState.EXITING}:
            trader.clear_local_position()
    engine.risk.open_positions = len(broker_syms)
    reconcile_missed_entries(client, engine, now)
    reconcile_missed_exits(client, engine, now)
    from live_trader.trade_phantoms import collapse_phantom_reconcile_trades

    db_path = _engine_db_path(engine)
    if db_path is not None:
        collapse_phantom_reconcile_trades(db_path, log_dir=log_dir)
    ensure_protective_stops_for_broker(client, engine, now)
    close_unmanaged_broker_positions(client, engine, now)


def flatten_until_flat(
    client,
    engine,
    now: datetime,
    reason: str,
    *,
    interval_sec: float = 4.0,
    max_rounds: int = 25,
) -> tuple[int, str]:
    """Flatten every position; retry until Alpaca is flat. Cancel leftover orders last."""
    from live_trader.engine_status import write_engine_status

    log_dir = getattr(engine, "log_dir", None)
    closed = 0
    engine.risk.entries_halted = True
    engine.risk.trading_halted = True
    for trader in engine.traders:
        trader.halt()
    for _round in range(max_rounds):
        positions = _broker_positions_map(client)
        if not positions:
            cancel_all_open_orders(client)
            reconcile_traders_with_broker(client, engine, now)
            break
        for sym in sorted(positions.keys()):
            outcomes = [emergency_flatten_position(client, sym, log_dir, reason)]
            closed += sum(1 for item in outcomes if item.get("ok"))
        reconcile_traders_with_broker(client, engine, now)
        if not _broker_positions_map(client):
            cancel_all_open_orders(client)
            break
        if interval_sec > 0:
            time.sleep(interval_sec)
    remaining = len(_broker_positions_map(client))
    label = reason.replace("_", " ")
    if reason == "session_flat_1555":
        message = f"flattened at 15:55: {closed} closed"
        if remaining:
            message += f" ({remaining} still open — retrying)"
    elif reason == "day_open_cleanup":
        message = f"day-open cleanup: {closed} closed, {cancel_all_open_orders(client)} orders cancelled"
    else:
        message = f"{label}: {closed} closed"
    write_engine_status(
        getattr(engine, "_status_path", None),
        {
            "last_flatten": {
                "reason": reason,
                "message": message,
                "closed_count": closed,
                "remaining_positions": remaining,
                "at": now.isoformat(),
            }
        },
    )
    emit_log(
        "live_trader",
        "INFO",
        message,
        event_type="flatten_status",
        context={"reason": reason, "closed": closed, "remaining": remaining},
        log_dir=log_dir,
    )
    return closed, message


def day_opening_broker_cleanup(client, engine, now: datetime, label: str) -> str | None:
    """Before/at the open: no positions or stale orders should remain."""
    positions = _broker_positions_map(client)
    try:
        open_orders = list(
            client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=200)) or []
        )
    except Exception:
        open_orders = []
    if not positions and not open_orders:
        return None
    emit_log(
        "live_trader",
        "WARNING",
        "day-open broker cleanup starting",
        event_type="day_open_cleanup",
        context={"positions": list(positions.keys()), "open_orders": len(open_orders), "label": label},
        log_dir=getattr(engine, "log_dir", None),
    )
    closed, message = flatten_until_flat(client, engine, now, "day_open_cleanup", interval_sec=3.0, max_rounds=15)
    cancel_all_open_orders(client)
    return message or f"day-open cleanup ({label}): {closed} closed"


def audit_positions_and_stops(client, engine, now: datetime) -> None:
    """Log and alert on orphan positions or missing protective stops."""
    log_dir = engine.log_dir
    reconcile_traders_with_broker(client, engine, now)
    close_unmanaged_broker_positions(client, engine, now)
    for sym, pos in _broker_positions_map(client).items():
        qty_raw = float(getattr(pos, "qty", 0) or 0.0)
        watchlist = {str(s).upper() for s in engine.symbols}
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
    reconcile_traders_with_broker(client, engine, now)
    from live_trader.engine_status import write_engine_status
    import os

    status_path = getattr(engine, "_status_path", None)
    if status_path is not None:
        tiered = None
        try:
            tiered = str(getattr(engine.settings.manual_profile.trade_params, "dynamic_stop_mode", "off"))
        except Exception:
            tiered = None
        write_engine_status(
            status_path,
            {
                "engine_boot": {
                    "pid": os.getpid(),
                    "started_at": now.isoformat(),
                },
                "settings_reload": {
                    "applied_at": now.isoformat(),
                    "pending_restart": False,
                    "symbols": list(engine.symbols),
                    "trading_mode": engine.settings.trading_mode,
                    "dynamic_stop_mode": tiered,
                },
            },
        )
    emit_log(
        "live_trader",
        "INFO",
        "broker reconcile finished",
        context={"positions": len(positions), "symbols": list(engine.symbols)},
        log_dir=log_dir,
    )