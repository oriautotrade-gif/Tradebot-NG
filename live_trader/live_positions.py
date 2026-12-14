"""Open positions enriched for the dashboard (Alpaca + DB, no order changes)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from db.database import connect
from live_trader.param_policy import normalize_params_dict
from live_trader.symbol_trader import TradeParams, trade_params_for_engine


def fetch_open_positions(
    client,
    db_path: Path,
    settings,
    *,
    stop_orders_by_symbol: dict[str, list] | None = None,
) -> list[dict]:
    if client is None:
        return []
    try:
        positions = list(client.get_all_positions())
    except Exception:
        return []
    if stop_orders_by_symbol is None:
        stop_orders_by_symbol = _open_stop_orders(client)
    out: list[dict] = []
    for pos in positions:
        sym = str(getattr(pos, "symbol", "")).upper()
        if not sym:
            continue
        out.append(
            _enrich_position(
                pos,
                sym,
                db_path,
                settings,
                stop_orders_by_symbol.get(sym, []),
            )
        )
    return out


def _open_stop_orders(client) -> dict[str, list]:
    try:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        orders = client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=100))
    except Exception:
        try:
            orders = [o for o in client.get_orders() if str(getattr(o.status, "value", o.status)).lower() == "open"]
        except Exception:
            return {}
    by_symbol: dict[str, list] = {}
    for order in orders or []:
        order_type = str(getattr(order.type, "value", order.type)).upper()
        if "STOP" not in order_type:
            continue
        sym = str(getattr(order, "symbol", "")).upper()
        if sym:
            by_symbol.setdefault(sym, []).append(order)
    return by_symbol


def _enrich_position(pos, symbol: str, db_path: Path, settings, stop_orders: list) -> dict:
    qty_raw = float(getattr(pos, "qty", 0) or 0.0)
    side = "long" if qty_raw > 0 else "short"
    qty = abs(qty_raw)
    entry = float(getattr(pos, "avg_entry_price", 0.0) or 0.0)
    last = float(getattr(pos, "current_price", 0.0) or 0.0)
    upl = float(getattr(pos, "unrealized_pl", 0.0) or 0.0)
    upl_pct = float(getattr(pos, "unrealized_plpc", 0.0) or 0.0)
    if abs(upl_pct) <= 1.5:
        upl_pct_display = upl_pct * 100.0
    else:
        upl_pct_display = upl_pct

    trade_row, events_stop, params_meta, watch_meta = _db_context(db_path, symbol, settings)
    stop_price, stop_order_id, stop_active = _stop_fields(stop_orders, events_stop)

    params = params_meta.get("params_obj")
    next_trail = None
    trailing_step_pct = None
    if params is not None and entry > 0:
        trailing_step_pct = float(params.trailing_step_pct)
        step = trailing_step_pct / 100.0
        steps_armed = int(params_meta.get("steps_armed") or 0)
        n = steps_armed + 1
        if side == "long":
            next_trail = round(entry * (1 + n * step), 2)
        else:
            next_trail = round(entry * (1 - n * step), 2)

    opened = trade_row.get("entry_time") if trade_row else None
    trade_date = trade_row.get("date") if trade_row else None
    trade_id = trade_row.get("trade_id") if trade_row else None

    return {
        "symbol": symbol,
        "side": side,
        "qty": qty,
        "entry_price": entry,
        "last_price": last,
        "unrealized_pl_usd": upl,
        "unrealized_pl_pct": upl_pct_display,
        "stop_price": stop_price,
        "stop_order_active": stop_active,
        "stop_order_id": stop_order_id,
        "next_trail_trigger_price": next_trail,
        "trailing_step_pct": trailing_step_pct,
        "trade_id": trade_id,
        "trade_date": trade_date,
        "opened_at": opened,
        "carried_forward": bool(watch_meta.get("carried_forward")),
        "carried_forward_from": watch_meta.get("carried_forward_from"),
        "timeframe": params_meta.get("timeframe"),
        "timeframe_stored": params_meta.get("timeframe_stored"),
        "timeframe_adjusted": params_meta.get("timeframe_adjusted"),
        "timeframe_note": params_meta.get("timeframe_note"),
        "on_watchlist_today": watch_meta.get("on_watchlist_today", False),
        "engine_should_manage": watch_meta.get("on_watchlist_today", False),
    }


def _stop_fields(stop_orders: list, events_stop: float | None) -> tuple[float | None, str | None, bool]:
    if stop_orders:
        order = stop_orders[0]
        price = getattr(order, "stop_price", None)
        try:
            stop_price = float(price) if price is not None else None
        except (TypeError, ValueError):
            stop_price = None
        oid = str(getattr(order, "id", "") or "") or None
        return stop_price, oid, True
    if events_stop is not None and events_stop > 0:
        return float(events_stop), None, False
    return None, None, False


def _db_context(db_path: Path, symbol: str, settings):
    trade_row = None
    events_stop = None
    params_meta: dict = {}
    watch_meta: dict = {}
    if not db_path.exists():
        return trade_row, events_stop, params_meta, watch_meta
    conn = connect(db_path)
    try:
        trade_row = conn.execute(
            """
            SELECT trade_id, date, side, entry_time, entry_price, qty
            FROM trades
            WHERE symbol = ? AND exit_time IS NULL AND mode IN ('paper', 'live')
            ORDER BY entry_time DESC
            LIMIT 1
            """,
            (symbol,),
        ).fetchone()
        if trade_row is not None:
            trade_row = dict(trade_row)
            ev = conn.execute(
                """
                SELECT stop_price FROM trade_events
                WHERE trade_id = ? AND stop_price IS NOT NULL
                ORDER BY id DESC LIMIT 1
                """,
                (trade_row["trade_id"],),
            ).fetchone()
            if ev is not None:
                events_stop = float(ev["stop_price"])
        today = datetime.now(ZoneInfo(settings.trading_hours.timezone)).date().isoformat()
        wl = conn.execute(
            """
            SELECT optimized_params_json, selection_reason_json, date
            FROM daily_watchlist
            WHERE symbol = ?
            ORDER BY date DESC
            LIMIT 1
            """,
            (symbol,),
        ).fetchone()
        if wl is not None:
            raw = json.loads(wl["optimized_params_json"] or "{}")
            normalized, meta = normalize_params_dict(raw if isinstance(raw, dict) else {}, settings)
            params = trade_params_for_engine(normalized, settings)
            params_meta = {**meta, "params_obj": params, "steps_armed": 0}
            reason = json.loads(wl["selection_reason_json"] or "{}")
            watch_meta = {
                "carried_forward": bool(reason.get("carried_forward")),
                "carried_forward_from": reason.get("carried_forward_from"),
                "on_watchlist_today": str(wl["date"]) == today,
            }
    finally:
        conn.close()
    return trade_row, events_stop, params_meta, watch_meta