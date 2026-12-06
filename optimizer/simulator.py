"""Intraday backtest over 1-minute bars and 1-second bid/ask snapshots.

Orders are market and stop-market only. One symbol is simulated at a time so the
2GB VPS never holds more than one session of quotes.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from config.config_manager import Settings

TIMEFRAMES = {"3m": 3, "4m": 4, "5m": 5, "10m": 10, "rolling_5m": 5}


@dataclass(frozen=True)
class SimParams:
    timeframe: str
    open_buffer_mins: int
    overextension_pct: float
    min_rvol: float
    initial_stop_offset_pct: float
    trailing_step_pct: float
    stop_update_delay_sec: int


@dataclass(frozen=True)
class SimPhysics:
    measured_latency_ms: int
    measured_slippage_pct: float
    stop_slippage_multiplier: float

    @classmethod
    def from_settings(cls, settings: Settings) -> SimPhysics:
        physics = settings.simulator_physics
        return cls(
            measured_latency_ms=physics.measured_latency_ms,
            measured_slippage_pct=physics.measured_slippage_pct,
            stop_slippage_multiplier=physics.stop_slippage_multiplier,
        )


@dataclass
class SimEvent:
    timestamp: datetime
    event_type: str
    price: float | None
    bid: float | None
    ask: float | None
    stop_price: float | None
    notes: str


@dataclass
class SimTrade:
    trade_id: str
    symbol: str
    day: date
    side: str
    entry_time: datetime
    entry_price: float
    entry_bid: float
    entry_ask: float
    exit_time: datetime | None = None
    exit_price: float | None = None
    exit_reason: str | None = None
    qty: float = 0.0
    pnl_usd: float = 0.0
    pnl_pct: float = 0.0
    slippage_est: float = 0.0
    params_snapshot: dict = field(default_factory=dict)
    events: list[SimEvent] = field(default_factory=list)


def simulate_symbol(
    bars: pd.DataFrame,
    quotes: pd.DataFrame,
    params: SimParams,
    physics: SimPhysics,
    settings: Settings,
    symbol: str,
    day: date,
    on_pulse=None,
) -> list[SimTrade]:
    """Replay one regular session. Returns closed trades only."""
    if params.timeframe not in TIMEFRAMES:
        raise ValueError(f"unsupported timeframe: {params.timeframe}")
    tz = ZoneInfo(settings.trading_hours.timezone)
    prepared_bars = _prepare(bars, tz)
    prepared_quotes = _prepare(quotes, tz)
    if prepared_bars.empty or prepared_quotes.empty:
        return []
    levels = _levels(prepared_bars, params.timeframe)
    day_open = float(prepared_bars.iloc[0]["open"])
    session_open = datetime(day.year, day.month, day.day, 9, 30, tzinfo=tz)
    session_close = datetime(day.year, day.month, day.day, 16, 0, tzinfo=tz)
    flat_at = datetime(day.year, day.month, day.day, 15, 55, tzinfo=tz)
    entry_after = session_open + timedelta(minutes=params.open_buffer_mins)
    latency = timedelta(milliseconds=physics.measured_latency_ms)
    slip = physics.measured_slippage_pct / 100.0
    stop_slip = slip * physics.stop_slippage_multiplier
    step = params.trailing_step_pct / 100.0
    offset = params.initial_stop_offset_pct / 100.0

    times = list(prepared_quotes["timestamp"])
    bids = prepared_quotes["bid"].to_numpy(dtype=float)
    asks = prepared_quotes["ask"].to_numpy(dtype=float)
    minutes = prepared_quotes["timestamp"].dt.floor("min")
    prev_high = minutes.map(levels["prev_high"]).to_numpy(dtype=float)
    prev_low = minutes.map(levels["prev_low"]).to_numpy(dtype=float)
    rvol = minutes.map(levels["rvol"]).to_numpy(dtype=float)

    trades: list[SimTrade] = []
    position: dict | None = None
    pending_entry: dict | None = None
    pending_exit: dict | None = None
    max_trades = settings.max_trades_per_day

    if on_pulse is not None:
        on_pulse()
    for index, now in enumerate(times):
        if on_pulse is not None and index % 4000 == 0:
            on_pulse()
        if now < session_open or now > session_close:
            continue
        bid = float(bids[index])
        ask = float(asks[index])
        if bid <= 0 or ask <= 0:
            continue

        position, pending_entry, opened_now = _fill_entry(
            position, pending_entry, now, bid, ask, slip, offset, settings, params, symbol, day, len(trades) + 1
        )
        if opened_now:
            continue

        position = _apply_stop_update(position, now, bid, ask)
        position, pending_exit, closed = _fill_exit(position, pending_exit, now, bid, ask, stop_slip)
        if closed:
            trades.append(closed)
            continue

        if position is not None and pending_exit is None and _stop_hit(position["side"], bid, ask, position["stop"]):
            pending_exit = {"time": now + latency, "reason": "stop", "slip": stop_slip}
            position, pending_exit, closed = _fill_exit(position, pending_exit, now, bid, ask, stop_slip)
            if closed:
                trades.append(closed)
                continue

        if position is not None and pending_exit is None and now < flat_at:
            _arm_trail(position, now, bid, ask, step)

        if position is not None and now >= flat_at and pending_exit is None:
            pending_exit = {"time": now, "reason": "session_flat_1555", "slip": slip}
            position, pending_exit, closed = _fill_exit(position, pending_exit, now, bid, ask, slip)
            if closed:
                trades.append(closed)
            continue

        if (
            position is None
            and pending_entry is None
            and len(trades) < max_trades
            and entry_after <= now < flat_at
        ):
            side = _signal(
                bid,
                ask,
                prev_high[index],
                prev_low[index],
                rvol[index],
                day_open,
                params,
            )
            if side:
                pending_entry = {"side": side, "time": now + latency}
                position, pending_entry, _opened = _fill_entry(
                    position,
                    pending_entry,
                    now,
                    bid,
                    ask,
                    slip,
                    offset,
                    settings,
                    params,
                    symbol,
                    day,
                    len(trades) + 1,
                )

    if position is not None:
        chosen = len(times) - 1
        for index, stamp in enumerate(times):
            if stamp >= flat_at:
                chosen = index
                break
        reason = "session_flat_1555" if times[chosen] >= flat_at else "session_close"
        _close_position(position, times[chosen], float(bids[chosen]), float(asks[chosen]), slip, reason)
        trades.append(_finish(position))
    return trades


def persist_backtest(conn, trades: list[SimTrade]) -> None:
    """Insert closed backtests and one row per stop move."""
    for trade in trades:
        if trade.exit_time is None:
            continue
        conn.execute("DELETE FROM trade_events WHERE trade_id = ?", (trade.trade_id,))
        conn.execute(
            """
            INSERT OR REPLACE INTO trades (
                trade_id, mode, date, symbol, side, entry_time, entry_price, entry_bid, entry_ask,
                exit_time, exit_price, exit_reason, qty, pnl_usd, pnl_pct, slippage_est, params_snapshot_json
            ) VALUES (?, 'backtest', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trade.trade_id,
                trade.day.isoformat(),
                trade.symbol,
                trade.side,
                _iso(trade.entry_time),
                trade.entry_price,
                trade.entry_bid,
                trade.entry_ask,
                _iso(trade.exit_time),
                trade.exit_price,
                trade.exit_reason,
                trade.qty,
                trade.pnl_usd,
                trade.pnl_pct,
                trade.slippage_est,
                json.dumps(trade.params_snapshot, sort_keys=True),
            ),
        )
        for event in trade.events:
            conn.execute(
                """
                INSERT INTO trade_events (
                    trade_id, timestamp, event_type, price, bid, ask, stop_price, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trade.trade_id,
                    _iso(event.timestamp),
                    event.event_type,
                    event.price,
                    event.bid,
                    event.ask,
                    event.stop_price,
                    event.notes,
                ),
            )


def _prepare(frame: pd.DataFrame, tz: ZoneInfo) -> pd.DataFrame:
    if frame.empty:
        return frame
    out = frame.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.tz_convert(tz)
    return out.sort_values("timestamp", kind="mergesort").reset_index(drop=True)


def _levels(bars: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    work = bars.drop_duplicates("timestamp", keep="last").copy()
    minute_of_day = work["timestamp"].dt.hour * 60 + work["timestamp"].dt.minute
    regular = minute_of_day >= (9 * 60 + 30)
    work = work.loc[regular].copy()
    if timeframe == "rolling_5m":
        work["prev_high"] = work["high"].rolling(5, min_periods=5).max().shift(1)
        work["prev_low"] = work["low"].rolling(5, min_periods=5).min().shift(1)
    else:
        width = TIMEFRAMES[timeframe]
        bin_id = (minute_of_day.loc[work.index] - (9 * 60 + 30)) // width
        work["bin_id"] = bin_id.to_numpy()
        grouped = work.groupby("bin_id", sort=True).agg(high=("high", "max"), low=("low", "min"))
        grouped["prev_high"] = grouped["high"].shift(1)
        grouped["prev_low"] = grouped["low"].shift(1)
        work = work.merge(grouped[["prev_high", "prev_low"]], left_on="bin_id", right_index=True, how="left")
    volumes = work["volume"].astype(float).tolist()
    rvol: list[float] = []
    history: list[float] = []
    for volume in volumes:
        if len(history) < 3 or statistics.median(history) <= 0:
            rvol.append(1.0)
        else:
            rvol.append(volume / statistics.median(history))
        history.append(volume)
    work["rvol"] = rvol
    work["rvol"] = work["rvol"].shift(1).fillna(1.0)
    work["minute"] = work["timestamp"].dt.floor("min")
    return work.drop_duplicates("minute", keep="last").set_index("minute")[["prev_high", "prev_low", "rvol"]]


def _signal(bid, ask, prev_high, prev_low, rvol, day_open, params: SimParams) -> str | None:
    if pd.isna(prev_high) or pd.isna(prev_low) or day_open <= 0:
        return None
    if pd.isna(rvol) or float(rvol) < params.min_rvol:
        return None
    mid = (bid + ask) / 2.0
    long_ext = _within(mid, day_open, params.overextension_pct) and _within(mid, float(prev_low), params.overextension_pct)
    short_ext = _within(mid, day_open, params.overextension_pct) and _within(mid, float(prev_high), params.overextension_pct)
    if bid > float(prev_high) and long_ext:
        return "long"
    if ask < float(prev_low) and short_ext:
        return "short"
    return None


def _within(price: float, reference: float, limit_pct: float) -> bool:
    if reference <= 0:
        return False
    return abs(price - reference) / reference * 100.0 <= limit_pct


def _open_position(side, now, bid, ask, slip, offset, settings: Settings, params: SimParams, symbol, day, number):
    if side == "long":
        entry = ask * (1.0 + slip)
        stop = bid * (1.0 - offset)
    else:
        entry = bid * (1.0 - slip)
        stop = ask * (1.0 + offset)
    qty = settings.min_position_value_usd / entry if entry > 0 else 0.0
    trade = SimTrade(
        trade_id=f"{symbol}-{day.isoformat()}-{number}",
        symbol=symbol,
        day=day,
        side=side,
        entry_time=now,
        entry_price=entry,
        entry_bid=bid,
        entry_ask=ask,
        qty=qty,
        slippage_est=abs(entry - (ask if side == "long" else bid)),
        params_snapshot={
            "timeframe": params.timeframe,
            "open_buffer_mins": params.open_buffer_mins,
            "overextension_pct": params.overextension_pct,
            "min_rvol": params.min_rvol,
            "initial_stop_offset_pct": params.initial_stop_offset_pct,
            "trailing_step_pct": params.trailing_step_pct,
            "stop_update_delay_sec": params.stop_update_delay_sec,
        },
    )
    trade.events.append(SimEvent(now, "entry", entry, bid, ask, None, side))
    trade.events.append(SimEvent(now, "stop_set", stop, bid, ask, stop, "initial stop"))
    return {
        "trade": trade,
        "side": side,
        "stop": stop,
        "entry": entry,
        "extreme": bid if side == "long" else ask,
        "steps_armed": 0,
        "pending_stop": None,
        "pending_stop_time": None,
        "events": trade.events,
    }


def _fill_entry(position, pending_entry, now, bid, ask, slip, offset, settings, params, symbol, day, number):
    if pending_entry is None or position is not None or now < pending_entry["time"]:
        return position, pending_entry, False
    opened = _open_position(pending_entry["side"], now, bid, ask, slip, offset, settings, params, symbol, day, number)
    return opened, None, True


def _apply_stop_update(position, now, bid, ask):
    if position is None or position.get("pending_stop_time") is None or now < position["pending_stop_time"]:
        return position
    new_stop = float(position["pending_stop"])
    if _stop_improves(position["side"], position["stop"], new_stop):
        position["stop"] = new_stop
        position["events"].append(SimEvent(now, "stop_update", new_stop, bid, ask, new_stop, "trailing stop applied"))
    position["pending_stop_time"] = None
    position["pending_stop"] = None
    return position


def _fill_exit(position, pending_exit, now, bid, ask, default_slip):
    if position is None or pending_exit is None or now < pending_exit["time"]:
        return position, pending_exit, None
    slip = pending_exit.get("slip", default_slip)
    _close_position(position, now, bid, ask, slip, pending_exit["reason"])
    return None, None, position["trade"]


def _arm_trail(position, now, bid, ask, step) -> None:
    if step <= 0:
        return
    if position["side"] == "long":
        position["extreme"] = max(position["extreme"], bid)
        gain = (position["extreme"] / position["entry"]) - 1.0
    else:
        position["extreme"] = min(position["extreme"], ask)
        gain = (position["entry"] / position["extreme"]) - 1.0 if position["extreme"] > 0 else 0.0
    steps = int(gain / step)
    if steps <= position["steps_armed"]:
        return
    position["steps_armed"] = steps
    moved = (steps - 1) * step
    if position["side"] == "long":
        proposed = position["entry"] * (1.0 + moved)
    else:
        proposed = position["entry"] * (1.0 - moved)
    if not _stop_improves(position["side"], position["stop"], proposed):
        return
    position["pending_stop"] = proposed
    if position["pending_stop_time"] is None:
        delay = int(position["trade"].params_snapshot["stop_update_delay_sec"])
        position["pending_stop_time"] = now + timedelta(seconds=delay)


def _stop_improves(side: str, current: float, proposed: float) -> bool:
    if side == "long":
        return proposed > current
    return proposed < current


def _stop_hit(side: str, bid: float, ask: float, stop: float) -> bool:
    if side == "long":
        return bid <= stop
    return ask >= stop


def _close_position(position, now, bid, ask, slip, reason: str) -> None:
    trade: SimTrade = position["trade"]
    if trade.side == "long":
        exit_price = bid * (1.0 - slip)
        trade.pnl_pct = (exit_price - trade.entry_price) / trade.entry_price * 100.0
    else:
        exit_price = ask * (1.0 + slip)
        trade.pnl_pct = (trade.entry_price - exit_price) / trade.entry_price * 100.0
    trade.exit_time = now
    trade.exit_price = exit_price
    trade.exit_reason = reason
    trade.pnl_usd = trade.pnl_pct / 100.0 * trade.entry_price * trade.qty
    trade.events.append(SimEvent(now, "exit", exit_price, bid, ask, position["stop"], reason))


def _finish(position) -> SimTrade:
    return position["trade"]


def _iso(value: datetime) -> str:
    return value.isoformat()
