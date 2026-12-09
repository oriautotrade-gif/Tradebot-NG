"""Live monitor payloads the engine writes and the dashboard reads unchanged."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from db.database import connect
from live_trader.risk_manager import RiskManager
from live_trader.symbol_trader import (
    TraderState,
    latest_bar_levels,
    move_exceeds,
    regular_minutes,
    spread_pct,
)
from optimizer.simulator import SimParams, _signal, _within


def publish_monitor_state(db_path: Path, risk: RiskManager, traders, now: datetime) -> None:
    """Write one row per symbol. WAL mode lets the dashboard read while the engine writes."""
    if db_path is None:
        return
    payloads = [build_symbol_snapshot(trader, risk, now) for trader in traders]
    conn = connect(db_path)
    try:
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
    feed_ok = bool(ordered) and newest is not None
    message = (
        "Live levels are updating from the engine."
        if feed_ok
        else "The engine has not published live levels yet. Restart the engine after the market to turn this on."
    )
    return {"symbols": ordered, "feed_ok": feed_ok, "message": message, "newest_at": newest}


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
    exit_ = _exit_panel(trader, local)
    return {
        "symbol": trader.symbol,
        "updated_at": now.astimezone(tz).isoformat(),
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
        },
        "entry": entry,
        "exit": exit_,
        "engine_state": trader.state.value,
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

    long_checks = _side_checks("long", bid, ask, prev_high, prev_low, rvol, day_open, params, spread, cap)
    short_checks = _side_checks("short", bid, ask, prev_high, prev_low, rvol, day_open, params, spread, cap)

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


def _side_checks(side, bid, ask, prev_high, prev_low, rvol, day_open, params, spread, cap) -> dict:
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
        breakout = bid > float(prev_high)
        items.append(
            _check(
                "Breakout",
                breakout,
                f"Bid {bid:.2f} must clear prior high {float(prev_high):.2f}.",
            )
        )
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
        breakout = ask < float(prev_low)
        items.append(
            _check(
                "Breakdown",
                breakout,
                f"Ask {ask:.2f} must break below prior low {float(prev_low):.2f}.",
            )
        )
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
    signal = _signal(bid, ask, prev_high, prev_low, rvol, day_open, params)
    items.append(
        _check(
            "Combined signal",
            (side == "long" and signal == "long") or (side == "short" and signal == "short"),
            "All breakout rules pass together.",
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
        return "Long setup ready", f"Bid {bid:.2f} cleared {float(prev_high):.2f} with rules passing."
    if short_checks["ready"]:
        return "Short setup ready", f"Ask {ask:.2f} broke {float(prev_low):.2f} with rules passing."
    if bid and prev_high and bid < float(prev_high):
        gap = float(prev_high) - bid
        return "Waiting for a long breakout", f"Need bid above {float(prev_high):.2f} ({gap:.2f} below now)."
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


def _exit_panel(trader, local: datetime) -> dict | None:
    if trader.state != TraderState.IN_POSITION:
        return None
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
    return {
        "side": trader.side,
        "qty": float(trader.qty or 0.0),
        "entry_price": float(trader.entry_price or 0.0),
        "stop_price": float(trader.stop_price or 0.0),
        "trailing_step_pct": float(trader.params.trailing_step_pct),
        "steps_armed": int(trader.steps_armed),
        "next_trail_trigger_price": next_trigger,
        "next_stop_after_step": next_stop,
        "session_flatten": flat.isoformat(),
        "pending_stop": trader.pending_stop,
    }