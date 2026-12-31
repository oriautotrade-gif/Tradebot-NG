"""Intraday backtest over 1-minute bars and 1-second bid/ask snapshots.

Orders are market and stop-market only. The replay uses the live engine's own rules:
the spread cap, the overextension check, the shared RiskManager (one position at a
time, max_trades_per_day for the whole account), margin-aware size, cent stops that
are replaced after the update delay, re-entry after an exit, and the 15:55 flatten.
Every symbol of a session runs on one clock so those account limits apply across names.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config.config_manager import Settings
from live_trader.entry_trigger import FirstBreakTracker, evaluate_entry_side
from live_trader.risk_manager import RiskManager
from live_trader.symbol_trader import margin_ceiling, move_exceeds, spread_pct

TIMEFRAMES = {"3m": 3, "4m": 4, "5m": 5, "10m": 10, "rolling_5m": 5}
DEFAULT_SIM_EQUITY = 100_000.0
SESSION_OPEN_MINUTE = 9 * 60 + 30


@dataclass(frozen=True)
class SimParams:
    timeframe: str
    open_buffer_mins: int
    overextension_pct: float
    min_rvol: float
    initial_stop_offset_pct: float
    trailing_step_pct: float
    stop_update_delay_sec: int
    dynamic_stop_mode: str = "off"
    tier_full_profit_pct: float = 0.45
    min_stop_offset_pct: float = 0.08
    profit_lock_arm_pct: float = 0.7
    profit_lock_pct: float = 0.7


def sim_params_from_mapping(params: SimParams | dict) -> SimParams:
    """Build SimParams from a dict, ignoring optimizer metadata keys."""
    if isinstance(params, SimParams):
        return params
    fields = SimParams.__dataclass_fields__
    return SimParams(**{key: params[key] for key in fields if key in params})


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
class SimAccount:
    """The account as the live engine sees it at the open: equity and margin per symbol."""

    equity: float = DEFAULT_SIM_EQUITY
    margin: dict[str, dict[str, float] | None] = field(default_factory=dict)
    lookup: Callable[[str], dict[str, float] | None] | None = None

    def requirement(self, symbol: str) -> dict[str, float] | None:
        key = symbol.upper()
        if key not in self.margin and self.lookup is not None:
            self.margin[key] = self.lookup(key)
        return self.margin.get(key)


@dataclass(frozen=True)
class SessionLane:
    symbol: str
    bars: pd.DataFrame
    quotes: pd.DataFrame
    params: SimParams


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


@dataclass
class SimSession:
    """Closed trades in entry order, and for each symbol the minutes each live rejection reason fired."""

    trades: list[SimTrade]
    rejections: dict[str, dict[str, int]]


def simulate_symbol(
    bars: pd.DataFrame,
    quotes: pd.DataFrame,
    params: SimParams,
    physics: SimPhysics,
    settings: Settings,
    symbol: str,
    day: date,
    on_pulse=None,
    account: SimAccount | None = None,
) -> list[SimTrade]:
    """Replay one regular session for one symbol. Returns closed trades only."""
    lane = SessionLane(symbol, bars, quotes, params)
    return simulate_session([lane], physics, settings, day, account=account, on_pulse=on_pulse).trades


def simulate_session(
    lanes: list[SessionLane],
    physics: SimPhysics,
    settings: Settings,
    day: date,
    account: SimAccount | None = None,
    on_pulse=None,
) -> SimSession:
    """Replay one regular session for every lane on one clock with one shared RiskManager."""
    account = account or SimAccount()
    tz = ZoneInfo(settings.trading_hours.timezone)
    clock = _Clock(settings, physics, day, tz)
    risk = RiskManager(settings, account.equity)
    states = []
    for lane in lanes:
        if lane.params.timeframe not in TIMEFRAMES:
            raise ValueError(f"unsupported timeframe: {lane.params.timeframe}")
        state = _lane_state(lane, settings, tz, day)
        if state is not None:
            states.append(state)
    session = SimSession([], {})
    if on_pulse is not None:
        on_pulse()
    if not states:
        return session
    stamps = np.concatenate([state["ns"] for state in states])
    owners = np.concatenate([np.full(len(state["ns"]), number) for number, state in enumerate(states)])
    rows = np.concatenate([np.arange(len(state["ns"])) for state in states])
    order = np.lexsort((owners, stamps))
    flattened = False
    for step, position_in_order in enumerate(order):
        if on_pulse is not None and step % 4000 == 0:
            on_pulse()
        state = states[int(owners[position_in_order])]
        index = int(rows[position_in_order])
        now = state["times"][index]
        if now < clock.session_open or now > clock.session_close:
            continue
        bid = float(state["bids"][index])
        ask = float(state["asks"][index])
        if bid <= 0 or ask <= 0:
            continue
        if not flattened and now >= clock.flat_at:
            flattened = True
            risk.entries_halted = True
            risk.trading_halted = True
            for other in states:
                if other["position"] is not None and other["pending_exit"] is None:
                    other["pending_exit"] = {"time": now + clock.latency, "reason": "session_flat_1555", "slip": clock.slip}
        _step(state, now, bid, ask, index, clock, risk, account, settings, session)

    for state in states:
        if state["position"] is None:
            continue
        times = state["times"]
        chosen = len(times) - 1
        for index, stamp in enumerate(times):
            if stamp >= clock.flat_at:
                chosen = index
                break
        reason = "session_flat_1555" if times[chosen] >= clock.flat_at else "session_close"
        _close_position(state["position"], times[chosen], float(state["bids"][chosen]), float(state["asks"][chosen]), clock.slip, reason)
        _record_close(state, state["position"]["trade"], risk, session, settings=settings)
    session.trades.sort(key=lambda trade: trade.entry_time)
    session.rejections = {
        state["symbol"]: {reason: len(minutes) for reason, minutes in state["rejected"].items()}
        for state in states
        if state["rejected"]
    }
    return session


class _Clock:
    def __init__(self, settings: Settings, physics: SimPhysics, day: date, tz: ZoneInfo) -> None:
        self.session_open = datetime(day.year, day.month, day.day, 9, 30, tzinfo=tz)
        self.session_close = datetime(day.year, day.month, day.day, 16, 0, tzinfo=tz)
        self.flat_at = datetime(day.year, day.month, day.day, 15, 55, tzinfo=tz)
        self.latency = timedelta(milliseconds=physics.measured_latency_ms)
        self.slip = physics.measured_slippage_pct / 100.0
        self.stop_slip = self.slip * physics.stop_slippage_multiplier
        self.max_spread_pct = settings.target_dna_profile.max_spread_pct


def _lane_state(lane: SessionLane, settings: Settings, tz: ZoneInfo, day: date) -> dict | None:
    bars = _prepare(lane.bars, tz)
    quotes = _prepare(lane.quotes, tz)
    if bars.empty or quotes.empty:
        return None
    levels = _levels(bars, lane.params.timeframe)
    minute_of_day = bars["timestamp"].dt.hour * 60 + bars["timestamp"].dt.minute
    regular = bars.loc[minute_of_day >= SESSION_OPEN_MINUTE]
    first = regular.iloc[0] if not regular.empty else bars.iloc[0]
    minutes = quotes["timestamp"].dt.floor("min")
    session_open = datetime(day.year, day.month, day.day, 9, 30, tzinfo=tz)
    return {
        "symbol": lane.symbol.upper(),
        "params": lane.params,
        "day": day,
        "times": list(quotes["timestamp"]),
        "ns": quotes["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("int64"),
        "bids": quotes["bid"].to_numpy(dtype=float),
        "asks": quotes["ask"].to_numpy(dtype=float),
        "prev_high": minutes.map(levels["prev_high"]).to_numpy(dtype=float),
        "prev_low": minutes.map(levels["prev_low"]).to_numpy(dtype=float),
        "rvol": minutes.map(levels["rvol"]).to_numpy(dtype=float),
        "day_open": float(first["open"]),
        "opening_bar": int(first["timestamp"].hour * 60 + first["timestamp"].minute) == SESSION_OPEN_MINUTE,
        "entry_after": session_open + timedelta(minutes=lane.params.open_buffer_mins),
        "position": None,
        "pending_entry": None,
        "pending_exit": None,
        "count": 0,
        "rejected": {},
        "sym_day_trades": 0,
        "cooldown_until": None,
        "entry_break": FirstBreakTracker(),
    }


def _step(state, now, bid, ask, index, clock: _Clock, risk: RiskManager, account: SimAccount, settings, session) -> None:
    """One quote for one symbol, in the live order: fills, stop replace, stop trigger, trail, then entry."""
    pending_entry = state["pending_entry"]
    if pending_entry is not None and state["position"] is None and now >= pending_entry["time"]:
        state["position"] = _open_position(state, pending_entry, now, bid, ask, clock.slip)
        state["pending_entry"] = None
        state["sym_day_trades"] = int(state.get("sym_day_trades") or 0) + 1
        if risk.trading_halted:
            state["pending_exit"] = {"time": now + clock.latency, "reason": "session_flat_1555", "slip": clock.slip}
        return

    position = state["position"]
    if position is not None and not risk.trading_halted:
        _apply_stop_update(position, now, bid, ask)
    if _fill_exit(state, now, bid, ask, clock.stop_slip):
        _record_close(state, position["trade"], risk, session, settings=settings)
        return
    if position is not None and state["pending_exit"] is None and _stop_hit(position["side"], bid, ask, position["stop"]):
        state["pending_exit"] = {"time": now + clock.latency, "reason": "stop", "slip": clock.stop_slip}
        if _fill_exit(state, now, bid, ask, clock.stop_slip):
            _record_close(state, position["trade"], risk, session, settings=settings)
        return
    if position is not None:
        if state["pending_exit"] is None and not risk.trading_halted:
            _arm_trail(position, now, bid, ask, state["params"].trailing_step_pct / 100.0, clock.latency)
        return
    if pending_entry is not None or risk.entries_halted:
        return
    if not (state["entry_after"] <= now < clock.flat_at):
        return
    if not state["opening_bar"]:
        _reject(state, "no_opening_bar", now)
        return
    params: SimParams = state["params"]
    side = _signal(
        bid,
        ask,
        state["prev_high"][index],
        state["prev_low"][index],
        state["rvol"][index],
        state["day_open"],
        params,
        tracker=state["entry_break"],
        now=now,
        timezone_name=settings.trading_hours.timezone,
    )
    if side is None:
        return
    from optimizer.replay_whatif import replay_whatif

    whatif = replay_whatif(settings)
    if whatif is not None:
        cool = state.get("cooldown_until")
        if cool is not None and now < cool:
            _reject(state, "stop_cooldown", now)
            return
        if whatif.sides == "long" and side != "long":
            _reject(state, "side_filter", now)
            return
        if whatif.sides == "short" and side != "short":
            _reject(state, "side_filter", now)
            return
        start_m, end_m = whatif.entry_minute_bounds()
        if start_m is not None or end_m is not None:
            local = now.astimezone(ZoneInfo(settings.trading_hours.timezone))
            mod = local.hour * 60 + local.minute
            if start_m is not None and mod < start_m:
                _reject(state, "entry_window", now)
                return
            if end_m is not None and mod >= end_m:
                _reject(state, "entry_window", now)
                return
        cap = whatif.max_trades_per_symbol_per_day
        if cap is not None and int(state.get("sym_day_trades") or 0) >= int(cap):
            _reject(state, "max_trades_symbol_day", now)
            return
    if spread_pct(bid, ask) > clock.max_spread_pct:
        _reject(state, "spread", now)
        return
    if move_exceeds(bid, ask, state["day_open"], params.overextension_pct):
        _reject(state, "overextension", now)
        return
    requirement = account.requirement(state["symbol"])
    if side == "short" and requirement is not None and requirement.get("shortable") is False:
        _reject(state, "not_shortable", now)
        return
    plan = risk.plan_entry(ask if side == "long" else bid, risk.equity, margin_ceiling(side, requirement, risk.equity))
    if not plan.allowed:
        _reject(state, plan.reason, now)
        return
    risk.note_open()
    state["pending_entry"] = {"side": side, "time": now + clock.latency, "qty": plan.qty}
    if clock.latency <= timedelta(0):
        state["position"] = _open_position(state, state["pending_entry"], now, bid, ask, clock.slip)
        state["pending_entry"] = None


def _reject(state, reason: str, now: datetime) -> None:
    state["rejected"].setdefault(reason, set()).add(now.replace(second=0, microsecond=0))


def _record_close(state, trade: SimTrade, risk: RiskManager, session: SimSession, *, settings: Settings | None = None) -> None:
    session.trades.append(trade)
    risk.note_close()
    from optimizer.replay_whatif import replay_whatif

    whatif = replay_whatif(settings) if settings is not None else None
    if whatif is not None and trade.exit_reason == "stop" and whatif.stop_cooldown_min > 0 and trade.exit_time is not None:
        state["cooldown_until"] = trade.exit_time + timedelta(minutes=int(whatif.stop_cooldown_min))
    state["position"] = None
    state["pending_exit"] = None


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


def _signal(
    bid,
    ask,
    prev_high,
    prev_low,
    rvol,
    day_open,
    params: SimParams,
    *,
    tracker: FirstBreakTracker,
    now: datetime,
    timezone_name: str,
) -> str | None:
    return evaluate_entry_side(
        tracker,
        now=now,
        timezone_name=timezone_name,
        timeframe=params.timeframe,
        bid=bid,
        ask=ask,
        prev_high=prev_high,
        prev_low=prev_low,
        rvol=rvol,
        day_open=day_open,
        params=params,
    )


def _within(price: float, reference: float, limit_pct: float) -> bool:
    if reference <= 0:
        return False
    return abs(price - reference) / reference * 100.0 <= limit_pct


def _open_position(state, pending_entry, now, bid, ask, slip):
    """Fill the market entry and place the stop in cents from the quote the fill arrived on, as live does."""
    params: SimParams = state["params"]
    side = pending_entry["side"]
    offset = params.initial_stop_offset_pct / 100.0
    if side == "long":
        entry = ask * (1.0 + slip)
        stop = round(bid * (1.0 - offset), 2)
    else:
        entry = bid * (1.0 - slip)
        stop = round(ask * (1.0 + offset), 2)
    state["count"] += 1
    symbol = state["symbol"]
    day = state["day"]
    trade = SimTrade(
        trade_id=f"{symbol}-{day.isoformat()}-{state['count']}",
        symbol=symbol,
        day=day,
        side=side,
        entry_time=now,
        entry_price=entry,
        entry_bid=bid,
        entry_ask=ask,
        qty=float(pending_entry["qty"]),
        slippage_est=abs(entry - (ask if side == "long" else bid)),
        params_snapshot={
            "timeframe": params.timeframe,
            "open_buffer_mins": params.open_buffer_mins,
            "overextension_pct": params.overextension_pct,
            "min_rvol": params.min_rvol,
            "initial_stop_offset_pct": params.initial_stop_offset_pct,
            "trailing_step_pct": params.trailing_step_pct,
            "stop_update_delay_sec": params.stop_update_delay_sec,
            "dynamic_stop_mode": params.dynamic_stop_mode,
            "tier_full_profit_pct": params.tier_full_profit_pct,
            "min_stop_offset_pct": params.min_stop_offset_pct,
            "profit_lock_arm_pct": params.profit_lock_arm_pct,
            "profit_lock_pct": params.profit_lock_pct,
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
        "profit_lock_applied": False,
        "events": trade.events,
    }


def _apply_stop_update(position, now, bid, ask) -> None:
    """The replace lands after the update delay plus the broker round trip; the old stop works until then."""
    if position.get("pending_stop_time") is None or now < position["pending_stop_time"]:
        return
    new_stop = float(position["pending_stop"])
    position["stop"] = new_stop
    position["events"].append(SimEvent(now, "stop_update", new_stop, bid, ask, new_stop, "trailing stop applied"))
    position["pending_stop_time"] = None
    position["pending_stop"] = None


def _fill_exit(state, now, bid, ask, default_slip) -> bool:
    position = state["position"]
    pending_exit = state["pending_exit"]
    if position is None or pending_exit is None or now < pending_exit["time"]:
        return False
    _close_position(position, now, bid, ask, pending_exit.get("slip", default_slip), pending_exit["reason"])
    return True


def _arm_trail(position, now, bid, ask, step, latency: timedelta) -> None:
    """Live trailing: step + optional profit-tiered hybrid (mirrors SymbolTrader)."""
    from live_trader.dynamic_stop import propose_dynamic_stop, stop_improves

    side = position["side"]
    entry = float(position["entry"])
    if side == "long":
        position["extreme"] = max(position["extreme"], bid)
    else:
        position["extreme"] = min(position["extreme"], ask)
    snap = position["trade"].params_snapshot
    mode = str(snap.get("dynamic_stop_mode") or "off").lower()
    if step <= 0 and mode != "profit_lock":
        return
    if side == "long":
        gain = (position["extreme"] / entry) - 1.0
    else:
        gain = (entry / position["extreme"]) - 1.0 if position["extreme"] > 0 else 0.0
    steps = int(gain / step)
    step_increased = steps > position["steps_armed"]
    if steps > position["steps_armed"]:
        position["steps_armed"] = steps
    if mode == "profit_lock":
        from live_trader.dynamic_stop import favorable_gain_pct, propose_profit_lock_stop

        arm = float(snap.get("profit_lock_arm_pct", 0.7))
        if favorable_gain_pct(side, entry, float(position["extreme"])) < arm:
            return
        if position.get("profit_lock_applied"):
            return
        lock_stop = propose_profit_lock_stop(
            side, entry, float(snap.get("profit_lock_pct", 0.7))
        )
        if lock_stop is None:
            return
        position["profit_lock_applied"] = True
        if not stop_improves(side, position["stop"], lock_stop):
            return
        if abs(lock_stop - position["stop"]) < 0.005:
            return
        position["pending_stop"] = lock_stop
        if position["pending_stop_time"] is None:
            delay = int(snap["stop_update_delay_sec"])
            position["pending_stop_time"] = now + timedelta(seconds=delay) + latency
        return
    if step <= 0:
        return
    if mode == "off" and not step_increased:
        return
    proposed = propose_dynamic_stop(
        side,
        entry,
        float(position["extreme"]),
        int(position["steps_armed"]),
        snap,
    )
    if proposed is None:
        return
    if not stop_improves(side, position["stop"], proposed):
        return
    if abs(proposed - position["stop"]) < 0.005:
        return
    position["pending_stop"] = proposed
    if position["pending_stop_time"] is None:
        delay = int(snap["stop_update_delay_sec"])
        position["pending_stop_time"] = now + timedelta(seconds=delay) + latency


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


def _iso(value: datetime) -> str:
    return value.isoformat()
