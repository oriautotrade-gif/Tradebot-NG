"""Live monitor payloads the engine writes and the dashboard reads unchanged."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from db.database import connect
from live_trader.param_policy import normalize_params_dict
from live_trader.risk_manager import RiskManager
from live_trader.symbol_trader import (
    TraderState,
    latest_bar_levels,
    move_exceeds,
    regular_minutes,
    spread_pct,
)
from live_trader.entry_trigger import evaluate_entry_side
from optimizer.simulator import SimParams, _within

MONITOR_STALE_SEC = 45


def publish_monitor_state(db_path: Path, risk: RiskManager, traders, now: datetime) -> None:
    """Write one row per symbol. WAL mode lets the dashboard read while the engine writes."""
    if db_path is None:
        return
    client = next((t.client for t in traders if getattr(t, "client", None)), None)
    stops = _open_stop_orders_map(client) if client is not None else {}
    for trader in traders:
        trader._stop_order_state = _stop_state_for_symbol(trader.symbol, stops, side=trader.side)
    payloads = [build_symbol_snapshot(trader, risk, now) for trader in traders]
    active = {item["symbol"] for item in payloads}
    conn = connect(db_path)
    try:
        if active:
            marks = ",".join("?" * len(active))
            conn.execute(
                f"DELETE FROM live_monitor_state WHERE symbol NOT IN ({marks})",
                tuple(active),
            )
        for item in payloads:
            conn.execute(
                """
                INSERT OR REPLACE INTO live_monitor_state (symbol, updated_at, payload_json)
                VALUES (?, ?, ?)
                """,
                (item["symbol"], item["updated_at"], json.dumps(item, separators=(",", ":"))),
            )
    finally:
        conn.close()


def load_monitor_state(db_path: Path, symbols: list[str]) -> dict:
    """Return {symbols: [...], feed_ok, message, newest_at}."""
    if not db_path.exists():
        return {"symbols": [], "feed_ok": False, "message": "Database not found.", "newest_at": None}
    if not symbols:
        return {
            "symbols": [],
            "feed_ok": False,
            "message": "No watchlist for today.",
            "newest_at": None,
        }
    conn = connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT symbol, updated_at, payload_json
            FROM live_monitor_state
            WHERE symbol IN ({})
            """.format(",".join("?" * len(symbols))),
            symbols,
        ).fetchall()
    finally:
        conn.close()
    by_symbol = {row["symbol"]: json.loads(row["payload_json"]) for row in rows}
    ordered = [by_symbol[sym] for sym in symbols if sym in by_symbol]
    newest = max((row["updated_at"] for row in rows), default=None)
    feed_ok = len(ordered) == len(symbols) and newest is not None
    if feed_ok and newest:
        try:
            stamp = datetime.fromisoformat(str(newest))
        except ValueError:
            stamp = None
        if stamp is not None:
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=ZoneInfo("America/New_York"))
            age = (datetime.now(stamp.tzinfo) - stamp).total_seconds()
            if age > MONITOR_STALE_SEC:
                feed_ok = False
    message = (
        "Live levels are updating from the engine."
        if feed_ok
        else (
            "The engine has not published fresh live levels for every watchlist symbol yet. "
            "The dashboard can still show quote-based levels while the engine catches up."
        )
    )
    return {"symbols": ordered, "feed_ok": feed_ok, "message": message, "newest_at": newest}


def build_dashboard_live_monitor(
    settings,
    environ: dict,
    db_path: Path,
    day,
    symbols: list[str],
    *,
    client=None,
) -> dict:
    """Quote- and bar-based monitor cards when engine snapshots are missing or stale."""
    from live_trader.engine import (
        PAPER_KEY,
        PAPER_SECRET,
        build_traders,
        load_watchlist,
        session_bars,
    )

    if not symbols:
        return {"symbols": [], "newest_at": None, "message": "No watchlist for today."}
    tz = ZoneInfo(settings.trading_hours.timezone)
    now = datetime.now(tz)
    conn = connect(db_path)
    try:
        rows = load_watchlist(conn, day, settings)
        row_map = {str(r["symbol"]).upper(): {**r, "entries_allowed": True} for r in rows}
    finally:
        conn.close()
    positions_by_symbol: dict[str, object] = {}
    if client is not None:
        try:
            for pos in client.get_all_positions():
                sym = str(getattr(pos, "symbol", "")).upper()
                if sym:
                    positions_by_symbol[sym] = pos
        except Exception:
            pass
    ordered_symbols = list(symbols)
    prepared_rows = [row_map[s] for s in ordered_symbols if s in row_map]
    if not prepared_rows:
        return {
            "symbols": [],
            "newest_at": None,
            "message": "Watchlist params are missing; run the optimizer or save a watchlist first.",
        }
    if client is None:
        from alpaca.trading.client import TradingClient

        key = str(environ.get(PAPER_KEY) or "").strip()
        secret = str(environ.get(PAPER_SECRET) or "").strip()
        paper = settings.trading_environment == "paper"
        client = TradingClient(api_key=key, secret_key=secret, paper=paper)
    try:
        account = client.get_account()
        equity = float(getattr(account, "equity", 0.0) or 0.0)
    except Exception:
        equity = 100_000.0
    risk = RiskManager(settings, equity if equity > 0 else 100_000.0)
    risk.open_positions = len(positions_by_symbol)
    watch_set = {str(s).upper() for s in symbols}
    stop_orders = _open_stop_orders_map(client)
    traders = build_traders(prepared_rows, settings, risk, client, db_path, None)
    bars = session_bars(environ, settings, [t.symbol for t in traders], now, client=None)
    quotes = _latest_quotes(environ, [t.symbol for t in traders])
    for trader in traders:
        trader.entries_allowed = trader.symbol in watch_set
        _attach_trader_monitor_meta(trader, db_path, settings, day, trader.symbol in watch_set)
        for bar in bars.get(trader.symbol, []):
            trader.note_bar(
                bar.timestamp,
                float(bar.high),
                float(bar.low),
                float(bar.volume),
                float(bar.open),
            )
        quote = quotes.get(trader.symbol)
        if quote is not None:
            bid, ask = quote
            trader.bid = bid
            trader.ask = ask
        pos = positions_by_symbol.get(trader.symbol)
        if pos is not None:
            trader.apply_broker_position(pos)
        from live_trader.broker_reconcile import live_stops_for_symbol

        sym_stops = live_stops_for_symbol(client, trader.symbol, trader.side)
        trader._stop_order_state = _stop_state_for_symbol(
            trader.symbol,
            {trader.symbol: sym_stops} if sym_stops else {},
            side=trader.side,
        )
    built = [build_symbol_snapshot(trader, risk, now) for trader in traders]
    by_symbol = {item["symbol"]: item for item in built}
    snapshots = [by_symbol[sym] for sym in ordered_symbols if sym in by_symbol]
    for item in snapshots:
        item["_source"] = "dashboard"
    newest = now.isoformat()
    parts = partition_monitor_symbols(snapshots, symbols, settings.max_daily_stocks)
    return {
        "symbols": snapshots,
        "newest_at": newest,
        "message": "Live quote levels from the dashboard (Alpaca quotes and today's bars).",
        **parts,
    }


def merge_monitor_symbol_lists(
    engine_cards: list[dict], fallback_cards: list[dict], watchlist: list[str]
) -> list[dict]:
    """Prefer engine snapshots per symbol; fill gaps from dashboard fallback."""
    by_engine = {str(c["symbol"]).upper(): c for c in engine_cards}
    by_fallback = {str(c["symbol"]).upper(): c for c in fallback_cards}
    merged: list[dict] = []
    for sym in watchlist:
        key = str(sym).upper()
        if key in by_engine:
            merged.append(by_engine[key])
        elif key in by_fallback:
            merged.append(by_fallback[key])
    return merged


def _open_stop_orders_map(client) -> dict[str, list]:
    from live_trader.live_positions import _open_stop_orders

    return _open_stop_orders(client)


def _stop_state_for_symbol(symbol: str, stop_orders: dict[str, list], *, side: str | None = None) -> dict:
    orders = stop_orders.get(str(symbol).upper(), [])
    if side in ("long", "short"):
        want = "sell" if side == "long" else "buy"
        orders = [
            o
            for o in orders
            if str(getattr(o.side, "value", o.side)).lower() == want
        ] or orders
    if orders:
        order = orders[0]
        price = getattr(order, "stop_price", None)
        try:
            stop_price = float(price) if price is not None else None
        except (TypeError, ValueError):
            stop_price = None
        return {
            "stop_price": stop_price,
            "stop_order_active": True,
            "stop_order_id": str(getattr(order, "id", "") or "") or None,
            "stop_order_status": str(getattr(order.status, "value", order.status)).lower(),
        }
    return {
        "stop_price": None,
        "stop_order_active": False,
        "stop_order_id": None,
        "stop_order_status": None,
    }


def _attach_trader_monitor_meta(trader, db_path: Path, settings, day, on_watchlist: bool) -> None:
    import json as _json

    trader._timeframe_meta = {}
    trader._watchlist_meta = {"on_watchlist_today": on_watchlist}
    if not db_path.exists():
        return
    conn = connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT optimized_params_json, selection_reason_json, date
            FROM daily_watchlist
            WHERE symbol = ?
            ORDER BY date DESC
            LIMIT 1
            """,
            (trader.symbol,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return
    raw = _json.loads(row["optimized_params_json"] or "{}")
    _, meta = normalize_params_dict(raw if isinstance(raw, dict) else {}, settings)
    trader._timeframe_meta = meta
    reason = _json.loads(row["selection_reason_json"] or "{}")
    trader._watchlist_meta = {
        "on_watchlist_today": on_watchlist and str(row["date"]) == day.isoformat(),
        "carried_forward": bool(reason.get("carried_forward")),
        "carried_forward_from": reason.get("carried_forward_from"),
    }


def _latest_params_json(db_path: Path, symbol: str) -> str | None:
    conn = connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT optimized_params_json FROM daily_watchlist
            WHERE symbol = ?
            ORDER BY date DESC
            LIMIT 1
            """,
            (symbol.upper(),),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    return row["optimized_params_json"]


def _latest_quotes(environ: dict, symbols: list[str]) -> dict[str, tuple[float, float]]:
    if not symbols:
        return {}
    from alpaca.data.enums import DataFeed
    from alpaca.data.historical.stock import StockHistoricalDataClient
    from alpaca.data.requests import StockLatestQuoteRequest

    from live_trader.engine import PAPER_KEY, PAPER_SECRET

    key = str(environ.get(PAPER_KEY) or "").strip()
    secret = str(environ.get(PAPER_SECRET) or "").strip()
    if not key or not secret:
        return {}
    client = StockHistoricalDataClient(key, secret)
    try:
        payload = client.get_stock_latest_quote(
            StockLatestQuoteRequest(symbol_or_symbols=list(symbols), feed=DataFeed.SIP)
        )
    except Exception:
        return {}
    data = getattr(payload, "data", payload) or {}
    out: dict[str, tuple[float, float]] = {}
    for symbol in symbols:
        quote = data.get(symbol)
        if quote is None:
            continue
        bid = float(getattr(quote, "bid_price", 0.0) or getattr(quote, "bid", 0.0) or 0.0)
        ask = float(getattr(quote, "ask_price", 0.0) or getattr(quote, "ask", 0.0) or 0.0)
        if bid > 0 and ask > 0:
            out[str(symbol).upper()] = (bid, ask)
    return out


def build_symbol_snapshot(trader, risk: RiskManager, now: datetime) -> dict:
    settings = trader.settings
    tz = ZoneInfo(settings.trading_hours.timezone)
    local = now.astimezone(tz) if now.tzinfo else now.replace(tzinfo=tz)
    bid = float(trader.bid or 0.0)
    ask = float(trader.ask or 0.0)
    mid = (bid + ask) / 2.0 if bid > 0 and ask > 0 else 0.0
    spread = spread_pct(bid, ask) if bid > 0 and ask > bid else None
    day_high, day_low = _session_range(trader._minutes, tz)
    params: SimParams = trader.params
    levels = _entry_levels(trader, bid, ask, now)
    entry = _entry_panel(trader, risk, bid, ask, now, levels, spread)
    if not getattr(trader, "entries_allowed", True):
        entry = {
            **entry,
            "status": "Carried open position",
            "detail": "Not on today's watchlist. Manage-only — no new entries.",
        }
    stop_state = getattr(trader, "_stop_order_state", None) or {}
    exit_ = _exit_panel(trader, local, stop_state=stop_state)
    on_watchlist = bool(getattr(trader, "entries_allowed", True))
    meta = getattr(trader, "_timeframe_meta", None) or {}
    meta_watch = getattr(trader, "_watchlist_meta", None) or {}
    return {
        "symbol": trader.symbol,
        "updated_at": now.astimezone(tz).isoformat(),
        "carried_forward": bool(meta_watch.get("carried_forward")),
        "carried_forward_from": meta_watch.get("carried_forward_from"),
        "current": {
            "bid": bid,
            "ask": ask,
            "last": mid,
            "spread_pct": spread,
            "day_high": day_high,
            "day_low": day_low,
            "day_open": float(trader.day_open or 0.0),
            "relative_volume": levels.get("rvol"),
            "min_relative_volume": float(params.min_rvol),
            "timeframe": str(params.timeframe),
            "timeframe_stored": meta.get("timeframe_stored"),
            "timeframe_adjusted": bool(meta.get("timeframe_adjusted")),
            "timeframe_note": meta.get("timeframe_note"),
        },
        "entry": entry,
        "exit": exit_,
        "engine_state": trader.state.value,
        "panel": "watchlist" if on_watchlist else "carried_position",
        "entries_allowed": on_watchlist,
    }


def partition_monitor_symbols(symbols: list[dict], watchlist: list[str], max_daily_stocks: int) -> dict:
    watch_set = {str(s).upper() for s in watchlist}
    watchlist_cards = [item for item in symbols if item.get("panel") == "watchlist" or item["symbol"] in watch_set]
    carried_cards = [item for item in symbols if item.get("panel") == "carried_position" or item["symbol"] not in watch_set]
    # If panel missing, split strictly by watchlist membership.
    if not any(item.get("panel") for item in symbols):
        watchlist_cards = [item for item in symbols if item["symbol"] in watch_set]
        carried_cards = [item for item in symbols if item["symbol"] not in watch_set]
    return {
        "watchlist_cards": watchlist_cards,
        "carried_cards": carried_cards,
        "watchlist_count": len(watchlist),
        "watchlist_max": int(max_daily_stocks),
    }


def _session_range(minutes, tz: ZoneInfo) -> tuple[float | None, float | None]:
    regular = regular_minutes(minutes, tz)
    if not regular:
        return None, None
    highs = [row[2] for row in regular]
    lows = [row[3] for row in regular]
    return max(highs), min(lows)


def _entry_levels(trader, bid: float, ask: float, now: datetime) -> dict:
    tz = ZoneInfo(trader.settings.trading_hours.timezone)
    prev_high = trader.prev_high
    prev_low = trader.prev_low
    rvol = trader.rvol
    if prev_high is None or prev_low is None or rvol is None:
        prev_high, prev_low, rvol = latest_bar_levels(trader._minutes, trader.params.timeframe, tz)
    return {
        "prev_high": prev_high,
        "prev_low": prev_low,
        "rvol": rvol,
        "day_open": float(trader.day_open or 0.0),
    }


def _entry_panel(trader, risk, bid, ask, now, levels, spread) -> dict:
    settings = trader.settings
    params = trader.params
    cap = float(trader.max_spread_pct)
    prev_high = levels.get("prev_high")
    prev_low = levels.get("prev_low")
    rvol = levels.get("rvol")
    day_open = levels.get("day_open") or 0.0
    mid = (bid + ask) / 2.0 if bid and ask else 0.0

    active_signal = evaluate_entry_side(
        trader._entry_break,
        now=now,
        timezone_name=settings.trading_hours.timezone,
        timeframe=params.timeframe,
        bid=bid,
        ask=ask,
        prev_high=prev_high,
        prev_low=prev_low,
        rvol=rvol,
        day_open=day_open,
        params=params,
    )
    long_checks = _side_checks(
        "long",
        bid,
        ask,
        prev_high,
        prev_low,
        rvol,
        day_open,
        params,
        spread,
        cap,
        active_signal=active_signal,
        tracker=trader._entry_break,
    )
    short_checks = _side_checks(
        "short",
        bid,
        ask,
        prev_high,
        prev_low,
        rvol,
        day_open,
        params,
        spread,
        cap,
        active_signal=active_signal,
        tracker=trader._entry_break,
    )

    status, detail = _entry_status_line(trader, risk, now, long_checks, short_checks, prev_high, prev_low, bid, ask)

    return {
        "long_trigger": prev_high,
        "short_trigger": prev_low,
        "spread_cap_pct": cap,
        "overextension_cap_pct": float(params.overextension_pct),
        "open_buffer_mins": int(params.open_buffer_mins),
        "long": long_checks,
        "short": short_checks,
        "status": status,
        "detail": detail,
        "trades_today": risk.trades_today,
        "max_trades_per_day": settings.max_trades_per_day,
        "open_positions": risk.open_positions,
        "max_concurrent_positions": settings.max_concurrent_positions,
    }


def _side_checks(
    side,
    bid,
    ask,
    prev_high,
    prev_low,
    rvol,
    day_open,
    params,
    spread,
    cap,
    *,
    active_signal: str | None = None,
    tracker=None,
) -> dict:
    items = []
    if prev_high is None or prev_low is None or day_open <= 0:
        items.append(_check("Levels ready", False, "Waiting for enough intraday bars."))
        return {"ready": False, "checks": items}
    if rvol is None:
        items.append(_check("Volume ratio", False, "Relative volume is not ready."))
        return {"ready": False, "checks": items}

    items.append(
        _check(
            "Volume ratio",
            float(rvol) >= params.min_rvol,
            f"Now {float(rvol):.2f}, need at least {params.min_rvol:.2f} versus recent bars.",
        )
    )
    items.append(
        _check(
            "Spread",
            spread is not None and spread <= cap,
            (
                f"Now {spread:.4f}%, cap {cap:.4f}%."
                if spread is not None
                else "Bid or ask missing."
            ),
        )
    )
    if side == "long":
        ph = float(prev_high)
        blocked = tracker is not None and tracker.long_blocked
        breakout = active_signal == "long" or (not blocked and bid > ph)
        if blocked and bid > ph and active_signal != "long":
            detail = (
                f"Bid {bid:.2f} is above prior high {ph:.2f}, but this candle already "
                "opened above or used its long break."
            )
        elif bid > ph:
            detail = f"Bid {bid:.2f} cleared prior high {ph:.2f} on the first cross this candle."
        else:
            detail = f"Need first bid cross above prior high {ph:.2f} (bid {bid:.2f} now)."
        items.append(_check("Breakout", breakout, detail))
        ext = _within(mid := (bid + ask) / 2.0, day_open, params.overextension_pct) and _within(
            mid, float(prev_low), params.overextension_pct
        )
        items.append(
            _check(
                "Overextension",
                ext,
                f"Mid ${mid:.2f} within {params.overextension_pct:.2f}% of open and prior low.",
            )
        )
    else:
        pl = float(prev_low)
        blocked = tracker is not None and tracker.short_blocked
        breakout = active_signal == "short" or (not blocked and ask < pl)
        if blocked and ask < pl and active_signal != "short":
            detail = (
                f"Ask {ask:.2f} is below prior low {pl:.2f}, but this candle already "
                "opened below or used its short break."
            )
        elif ask < pl:
            detail = f"Ask {ask:.2f} broke prior low {pl:.2f} on the first cross this candle."
        else:
            detail = f"Need first ask cross below prior low {pl:.2f} (ask {ask:.2f} now)."
        items.append(_check("Breakdown", breakout, detail))
        ext = _within(mid := (bid + ask) / 2.0, day_open, params.overextension_pct) and _within(
            mid, float(prev_high), params.overextension_pct
        )
        items.append(
            _check(
                "Overextension",
                ext,
                f"Mid ${mid:.2f} within {params.overextension_pct:.2f}% of open and prior high.",
            )
        )
    items.append(
        _check(
            "Combined signal",
            (side == "long" and active_signal == "long") or (side == "short" and active_signal == "short"),
            "All breakout rules pass together on this quote.",
        )
    )
    ready = all(item["pass"] for item in items)
    return {"ready": ready, "checks": items}


def _check(label: str, passed: bool, detail: str) -> dict:
    return {"label": label, "pass": passed, "detail": detail}


def _entry_status_line(trader, risk, now, long_checks, short_checks, prev_high, prev_low, bid, ask) -> tuple[str, str]:
    state = trader.state
    if state == TraderState.IN_POSITION:
        return "Position open", f"{trader.side} {trader.qty} shares working."
    if state in (TraderState.ENTERING, TraderState.EXITING):
        return state.value.replace("_", " ").title(), "Order in flight at the broker."
    if state == TraderState.HALTED:
        return "Trading halted", "Risk or schedule halted new entries."
    if risk.trading_halted:
        return "Trading halted", "Daily loss limit or session flatten engaged."
    if risk.entries_halted:
        return "Entries halted", "Profit target or flatten window."
    if risk.open_positions >= trader.settings.max_concurrent_positions:
        return "Concurrency full", "Another position is already open."
    if risk.trades_today >= trader.settings.max_trades_per_day:
        return "Daily trade limit reached", f"{risk.trades_today} of {trader.settings.max_trades_per_day} trades used."
    if trader._retry_after is not None and now < trader._retry_after:
        return "Broker backoff", "Waiting after a refused order."
    if not trader._entry_window(now):
        return "Outside entry window", "Entries allowed after the open buffer until 15:55 New York."
    if not trader.opening_bar_seen:
        return "Waiting for the open", "The first regular-session minute bar is required."
    if prev_high is None or prev_low is None:
        return "Building levels", "Not enough bars for the prior high and low yet."
    if long_checks["ready"]:
        return "Long setup ready", f"First bid cross above {float(prev_high):.2f} with rules passing."
    if short_checks["ready"]:
        return "Short setup ready", f"First ask cross below {float(prev_low):.2f} with rules passing."
    if trader._entry_break.long_blocked and bid and prev_high and bid > float(prev_high):
        return (
            "Long break used or skipped",
            f"Bid {bid:.2f} is above {float(prev_high):.2f} but this candle will not long again.",
        )
    if bid and prev_high and bid < float(prev_high):
        gap = float(prev_high) - bid
        return "Waiting for a long breakout", f"Need first bid cross above {float(prev_high):.2f} ({gap:.2f} below now)."
    if ask and prev_low and ask > float(prev_low):
        gap = ask - float(prev_low)
        return "Waiting for a short breakdown", f"Need ask below {float(prev_low):.2f} ({gap:.2f} above now)."
    if long_checks["checks"] and not long_checks["checks"][0]["pass"]:
        first = long_checks["checks"][0]
        return f"Blocked: {first['label']}", first["detail"]
    for item in long_checks["checks"] + short_checks["checks"]:
        if not item["pass"]:
            if item["label"] == "Spread":
                return "Blocked by spread", item["detail"]
            if item["label"] == "Volume ratio":
                return "Blocked by volume", item["detail"]
            if item["label"] == "Overextension":
                return "Blocked by overextension", item["detail"]
    return "Watching", "No entry signal on the latest quote."


def _exit_panel(trader, local: datetime, *, stop_state: dict | None = None) -> dict | None:
    if trader.state != TraderState.IN_POSITION:
        return None
    stop_state = stop_state or {}
    step = float(trader.params.trailing_step_pct) / 100.0
    next_trigger = None
    next_stop = None
    if trader.entry_price > 0 and step > 0:
        n = trader.steps_armed + 1
        if trader.side == "long":
            next_trigger = round(trader.entry_price * (1 + n * step), 2)
            next_stop = round(trader.entry_price * (1 + (n - 1) * step), 2) if n > 0 else trader.stop_price
        else:
            next_trigger = round(trader.entry_price * (1 - n * step), 2)
            next_stop = round(trader.entry_price * (1 - (n - 1) * step), 2) if n > 0 else trader.stop_price
    flat = local.replace(hour=15, minute=55, second=0, microsecond=0)
    broker_stop = stop_state.get("stop_price")
    stop_active = bool(stop_state.get("stop_order_active"))
    stop_price = float(broker_stop) if broker_stop is not None else float(trader.stop_price or 0.0)
    panel = {
        "side": trader.side,
        "qty": float(trader.qty or 0.0),
        "entry_price": float(trader.entry_price or 0.0),
        "stop_price": stop_price,
        "stop_order_active": stop_active,
        "stop_order_id": stop_state.get("stop_order_id"),
        "trailing_step_pct": float(trader.params.trailing_step_pct),
        "steps_armed": int(trader.steps_armed),
        "next_trail_trigger_price": next_trigger,
        "next_stop_after_step": next_stop,
        "session_flatten": flat.isoformat(),
        "pending_stop": trader.pending_stop,
    }
    upl = getattr(trader, "_monitor_unrealized_pl", None)
    upl_pct = getattr(trader, "_monitor_unrealized_plpc", None)
    if upl is not None:
        panel["unrealized_pl_usd"] = float(upl)
    if upl_pct is not None:
        panel["unrealized_pl_pct"] = float(upl_pct) * 100.0 if abs(float(upl_pct)) <= 1.5 else float(upl_pct)
    engine_stop = float(trader.stop_price or 0.0)
    has_broker = stop_active
    panel["stop_management"] = "broker_stop_market"
    if has_broker and stop_price > 0:
        oid = str(stop_state.get("stop_order_id") or "")
        suffix = oid[-8:] if len(oid) >= 8 else (oid or "—")
        st = stop_state.get("stop_order_status") or "accepted"
        panel["stop_status"] = f"Stop at broker: ${stop_price:.2f} ({suffix}, {st})"
    elif engine_stop > 0 and not has_broker:
        panel["stop_warning"] = (
            f"NO STOP ORDER at broker — engine level {engine_stop:.2f}; resubmit expected if position is open"
        )
    elif trader.pending_stop is not None:
        panel["stop_status"] = f"Stop trail pending @ {float(trader.pending_stop):.2f}"
    elif engine_stop <= 0 and not has_broker:
        panel["stop_warning"] = "NO STOP ORDER at broker"
    return panel