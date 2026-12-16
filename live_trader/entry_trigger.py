"""First break of prior-bin high/low inside the current timeframe candle (tick entry)."""

from __future__ import annotations

from dataclasses import dataclass
from zoneinfo import ZoneInfo

import pandas as pd

SESSION_OPEN_MINUTE = 9 * 60 + 30
TIMEFRAME_WIDTH = {"3m": 3, "4m": 4, "5m": 5, "10m": 10, "rolling_5m": 5}


@dataclass
class FirstBreakTracker:
    candle_key: object | None = None
    long_blocked: bool = False
    short_blocked: bool = False
    last_bid: float | None = None
    last_ask: float | None = None


def candle_key(now, timeframe: str, tz: ZoneInfo) -> tuple:
    local = now.astimezone(tz) if now.tzinfo is not None else now.replace(tzinfo=tz)
    mod = local.hour * 60 + local.minute
    if timeframe == "rolling_5m":
        return (local.date(), "rolling", mod)
    width = TIMEFRAME_WIDTH.get(timeframe, 5)
    bin_id = (mod - SESSION_OPEN_MINUTE) // width
    return (local.date(), int(bin_id))


def _within(price: float, reference: float, limit_pct: float) -> bool:
    if reference <= 0:
        return False
    return abs(price - reference) / reference * 100.0 <= limit_pct


def _extension_ok(side: str, bid: float, ask: float, prev_high: float, prev_low: float, day_open: float, limit_pct: float) -> bool:
    mid = (bid + ask) / 2.0
    if side == "long":
        return _within(mid, day_open, limit_pct) and _within(mid, prev_low, limit_pct)
    return _within(mid, day_open, limit_pct) and _within(mid, prev_high, limit_pct)


def evaluate_entry_side(
    tracker: FirstBreakTracker,
    *,
    now,
    timezone_name: str,
    timeframe: str,
    bid: float,
    ask: float,
    prev_high,
    prev_low,
    rvol,
    day_open: float,
    params,
) -> str | None:
    """Long on first bid cross above prev_high; short on first ask cross below prev_low."""
    if pd.isna(prev_high) or pd.isna(prev_low) or day_open <= 0:
        return None
    if pd.isna(rvol) or float(rvol) < float(params.min_rvol):
        return None
    ph = float(prev_high)
    pl = float(prev_low)
    tz = ZoneInfo(timezone_name)
    key = candle_key(now, timeframe, tz)
    if tracker.candle_key != key:
        tracker.candle_key = key
        tracker.long_blocked = bid > ph
        tracker.short_blocked = ask < pl
        tracker.last_bid = bid
        tracker.last_ask = ask
        return None

    long_cross = not tracker.long_blocked and tracker.last_bid is not None and tracker.last_bid <= ph < bid
    short_cross = not tracker.short_blocked and tracker.last_ask is not None and tracker.last_ask >= pl > ask
    tracker.last_bid = bid
    tracker.last_ask = ask
    if long_cross and _extension_ok("long", bid, ask, ph, pl, day_open, float(params.overextension_pct)):
        tracker.long_blocked = True
        return "long"
    if short_cross and _extension_ok("short", bid, ask, ph, pl, day_open, float(params.overextension_pct)):
        tracker.short_blocked = True
        return "short"
    return None