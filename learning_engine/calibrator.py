"""Compare paper and live fills with the SIP cache and the simulator.

Call `run_calibration` every day at 16:05 America/New_York, after the close and
before the end-of-day report, or pass force=True to run on demand.
This module only reads parquet already on disk. It does not download a session
and it does not talk to the broker. No systemd unit is installed here.
"""

from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from config.config_manager import Settings, update_settings
from optimizer.simulator import SimParams, SimPhysics, simulate_symbol

CALIBRATE_CLOCK = time(16, 5)
EMA_ALPHA = 0.3
NEUTRAL_SCORE = 50.0
PENALTY_SCORE = 20.0
CONSISTENT_TRADES = 2
QUOTE_TOLERANCE = pd.Timedelta(seconds=1)
SIM_FIELDS = (
    "timeframe",
    "open_buffer_mins",
    "overextension_pct",
    "min_rvol",
    "initial_stop_offset_pct",
    "trailing_step_pct",
    "stop_update_delay_sec",
)


def learning_due(now: datetime, timezone_name: str = "America/New_York") -> bool:
    local = now.astimezone(ZoneInfo(timezone_name))
    return local.time() >= CALIBRATE_CLOCK


def add_trading_days(day: date, sessions: int) -> date:
    """Weekday sessions only. Holidays are not on a calendar here, so the broker stays out."""
    cursor = day
    added = 0
    while added < sessions:
        cursor += timedelta(days=1)
        if cursor.weekday() < 5:
            added += 1
    return cursor


def run_calibration(
    *,
    now: datetime,
    conn,
    settings: Settings,
    cache_dir: Path,
    settings_path: Path,
    force: bool = False,
) -> dict | None:
    """Recompute fill stats. Returns None when the clock has not reached 16:05."""
    from config.mode_profiles import log_manual_skip, manual_mode

    if manual_mode(settings):
        log_manual_skip("learning", entry="run_calibration")
        return None
    if not force and not learning_due(now, settings.trading_hours.timezone):
        return None
    comparisons = [_compare_trade(conn, trade, cache_dir, settings) for trade in _closed_trades(conn)]
    _update_symbol_stats(conn, comparisons, settings)
    physics_updated = _update_physics(conn, now, settings, settings_path, comparisons)
    return {"comparisons": comparisons, "physics_updated": physics_updated}


def _closed_trades(conn) -> list[dict]:
    rows = conn.execute(
        """
        SELECT trade_id, mode, date, symbol, side, entry_time, entry_price, entry_bid, entry_ask,
               exit_time, exit_price, exit_reason, qty, pnl_usd, params_snapshot_json
        FROM trades
        WHERE mode IN ('paper', 'live') AND exit_time IS NOT NULL
        ORDER BY date, symbol, trade_id
        """
    ).fetchall()
    return [dict(row) for row in rows]


def _compare_trade(conn, trade: dict, cache_dir: Path, settings: Settings) -> dict:
    day = date.fromisoformat(str(trade["date"]))
    bars, quotes = _read_cache(cache_dir, str(trade["symbol"]), day)
    cache_covered = bars is not None and quotes is not None and not bars.empty and not quotes.empty
    exit_bid, exit_ask = _exit_quotes(conn, trade["trade_id"])
    entry_bid, entry_ask = _quote_at(quotes, trade.get("entry_time"), trade.get("entry_bid"), trade.get("entry_ask"))
    if cache_covered:
        cached_exit_bid, cached_exit_ask = _quote_at(quotes, trade.get("exit_time"), exit_bid, exit_ask)
        exit_bid, exit_ask = cached_exit_bid, cached_exit_ask
    entry_slip = _slippage_pct(trade.get("side"), "entry", trade.get("entry_price"), entry_bid, entry_ask)
    exit_slip = _slippage_pct(trade.get("side"), "exit", trade.get("exit_price"), exit_bid, exit_ask)
    latency_ms = _latency_ms(_signal_time(conn, trade["trade_id"]), trade.get("entry_time"))
    params = _params(trade.get("params_snapshot_json"))
    sim = _simulate_match(bars, quotes, trade, params, settings, day) if cache_covered else None
    sim_slip = None if sim is None else sim.get("slippage_pct")
    if entry_slip is not None and sim_slip is not None:
        drift = entry_slip - sim_slip
    else:
        drift = entry_slip
    return {
        "trade_id": trade["trade_id"],
        "mode": trade["mode"],
        "date": str(trade["date"]),
        "symbol": str(trade["symbol"]),
        "side": trade.get("side"),
        "pnl_usd": trade.get("pnl_usd"),
        "entry_time": trade.get("entry_time"),
        "entry_price": trade.get("entry_price"),
        "entry_bid": entry_bid,
        "entry_ask": entry_ask,
        "exit_reason": trade.get("exit_reason"),
        "entry_slippage_pct": entry_slip,
        "exit_slippage_pct": exit_slip,
        "latency_ms": latency_ms,
        "params": params,
        "cache_covered": cache_covered,
        "sim_entry_price": None if sim is None else sim.get("entry_price"),
        "sim_pnl_usd": None if sim is None else sim.get("pnl_usd"),
        "sim_slippage_pct": sim_slip,
        "drift_pct": drift,
    }


def _read_cache(cache_dir: Path, symbol: str, day: date):
    folder = Path(cache_dir) / symbol.upper()
    bars_path = folder / f"{day.isoformat()}_bars.parquet"
    quotes_path = folder / f"{day.isoformat()}_quotes_1s.parquet"
    if not bars_path.exists() or not quotes_path.exists():
        return None, None
    return pd.read_parquet(bars_path), pd.read_parquet(quotes_path)


def _signal_time(conn, trade_id: str):
    row = conn.execute(
        """
        SELECT timestamp FROM trade_events
        WHERE trade_id = ? AND event_type = 'signal'
        ORDER BY timestamp
        LIMIT 1
        """,
        (trade_id,),
    ).fetchone()
    return None if row is None else row["timestamp"]


def _exit_quotes(conn, trade_id: str) -> tuple[float | None, float | None]:
    row = conn.execute(
        """
        SELECT bid, ask FROM trade_events
        WHERE trade_id = ? AND event_type = 'exit'
        ORDER BY timestamp DESC
        LIMIT 1
        """,
        (trade_id,),
    ).fetchone()
    if row is None:
        return None, None
    return row["bid"], row["ask"]


def _latency_ms(signal, fill) -> float | None:
    signal_stamp = _parse_time(signal)
    fill_stamp = _parse_time(fill)
    if signal_stamp is None or fill_stamp is None:
        return None
    elapsed = (fill_stamp - signal_stamp).total_seconds() * 1000.0
    if elapsed < 0:
        return None
    return elapsed


def _quote_at(quotes, stamp, fallback_bid, fallback_ask) -> tuple[float | None, float | None]:
    if quotes is None or getattr(quotes, "empty", True) or stamp is None:
        return _float_or_none(fallback_bid), _float_or_none(fallback_ask)
    if not {"timestamp", "bid", "ask"}.issubset(quotes.columns):
        return _float_or_none(fallback_bid), _float_or_none(fallback_ask)
    target = _parse_time(stamp)
    if target is None:
        return _float_or_none(fallback_bid), _float_or_none(fallback_ask)
    frame = quotes.loc[:, ["timestamp", "bid", "ask"]].dropna(subset=["bid", "ask"]).copy()
    if frame.empty:
        return _float_or_none(fallback_bid), _float_or_none(fallback_ask)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    frame = frame.sort_values("timestamp")
    left = pd.DataFrame({"timestamp": [target.as_unit("ns") if hasattr(target, "as_unit") else target]})
    left["timestamp"] = pd.to_datetime(left["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    merged = pd.merge_asof(left, frame, on="timestamp", direction="backward", tolerance=QUOTE_TOLERANCE)
    bid = merged["bid"].iloc[0]
    ask = merged["ask"].iloc[0]
    if pd.isna(bid) or pd.isna(ask):
        return _float_or_none(fallback_bid), _float_or_none(fallback_ask)
    return float(bid), float(ask)


def _slippage_pct(side, kind: str, fill, bid, ask) -> float | None:
    """Positive when the fill is worse than the expected bid or ask."""
    fill_price = _float_or_none(fill)
    bid_price = _float_or_none(bid)
    ask_price = _float_or_none(ask)
    if fill_price is None:
        return None
    long_side = str(side or "long") != "short"
    if kind == "entry":
        expected = ask_price if long_side else bid_price
    else:
        expected = bid_price if long_side else ask_price
    if expected is None or expected <= 0:
        return None
    if kind == "entry":
        raw = (fill_price - expected) if long_side else (expected - fill_price)
    else:
        raw = (expected - fill_price) if long_side else (fill_price - expected)
    return raw / expected * 100.0


def _params(raw) -> dict | None:
    if isinstance(raw, dict):
        loaded = raw
    elif isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError:
            return None
    else:
        return None
    if not isinstance(loaded, dict) or any(key not in loaded for key in SIM_FIELDS):
        return None
    return loaded


def _simulate_match(bars, quotes, trade: dict, params: dict | None, settings: Settings, day: date) -> dict | None:
    if params is None:
        return None
    try:
        sim_params = SimParams(
            timeframe=str(params["timeframe"]),
            open_buffer_mins=int(settings.open_buffer_mins),
            overextension_pct=float(params["overextension_pct"]),
            min_rvol=float(params["min_rvol"]),
            initial_stop_offset_pct=float(params["initial_stop_offset_pct"]),
            trailing_step_pct=float(params["trailing_step_pct"]),
            stop_update_delay_sec=int(params["stop_update_delay_sec"]),
        )
    except (TypeError, ValueError):
        return None
    simulated = simulate_symbol(
        bars,
        quotes,
        sim_params,
        SimPhysics.from_settings(settings),
        settings,
        str(trade["symbol"]),
        day,
    )
    if not simulated:
        return None
    fill_time = _parse_time(trade.get("entry_time"))
    same_side = [item for item in simulated if item.side == trade.get("side")] or list(simulated)
    if fill_time is None:
        chosen = same_side[0]
    else:
        chosen = min(
            same_side,
            key=lambda item: abs((_parse_time(item.entry_time) - fill_time).total_seconds()),
        )
    expected = chosen.entry_ask if chosen.side == "long" else chosen.entry_bid
    sim_slip = None
    if expected:
        sim_slip = abs(chosen.entry_price - expected) / expected * 100.0
    return {"entry_price": chosen.entry_price, "pnl_usd": chosen.pnl_usd, "slippage_pct": sim_slip}


def _update_symbol_stats(conn, comparisons: list[dict], settings: Settings) -> None:
    grouped: dict[str, list[dict]] = {}
    for row in comparisons:
        grouped.setdefault(row["symbol"], []).append(row)
    limit = settings.learning_settings.max_allowed_sim_vs_live_drift_pct
    penalize = settings.learning_settings.blacklist_poor_fill_symbols
    for symbol, rows in grouped.items():
        live = [row for row in rows if row["mode"] == "live"]
        sample = live or rows
        slips = [float(row["entry_slippage_pct"]) for row in sample if row["entry_slippage_pct"] is not None]
        drifts = [float(row["drift_pct"]) for row in sample if row["drift_pct"] is not None]
        average = None if not slips else sum(slips) / len(slips)
        drift = None if not drifts else sum(drifts) / len(drifts)
        existing = conn.execute(
            "SELECT execution_reliability_score, blacklisted_until FROM symbol_execution_stats WHERE symbol = ?",
            (symbol,),
        ).fetchone()
        previous = NEUTRAL_SCORE if existing is None or existing["execution_reliability_score"] is None else float(
            existing["execution_reliability_score"]
        )
        score = previous
        until = None
        live_slips = [float(row["entry_slippage_pct"]) for row in live if row["entry_slippage_pct"] is not None]
        live_average = None if not live_slips else sum(live_slips) / len(live_slips)
        if (
            penalize
            and live_average is not None
            and len(live_slips) >= CONSISTENT_TRADES
            and live_average > limit
        ):
            score = min(previous, PENALTY_SCORE)
            latest = max(date.fromisoformat(row["date"]) for row in live)
            until = add_trading_days(latest, 5).isoformat()
        conn.execute(
            """
            INSERT OR REPLACE INTO symbol_execution_stats (
                symbol, total_live_trades, avg_slippage_pct, sim_to_live_drift_pct,
                execution_reliability_score, blacklisted_until
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (symbol, len(live), average, drift, score, until),
        )


def _update_physics(conn, now: datetime, settings: Settings, settings_path: Path, comparisons: list[dict]) -> bool:
    if not settings.simulator_physics.auto_calibrate_physics:
        return False
    seen = _calibrated_ids(conn)
    fresh = [row for row in comparisons if row["trade_id"] not in seen and row["entry_slippage_pct"] is not None]
    if not fresh:
        return False
    physics = settings.simulator_physics
    latencies = [float(row["latency_ms"]) for row in fresh if row["latency_ms"] is not None]
    slips = [float(row["entry_slippage_pct"]) for row in fresh]
    latency_value = physics.measured_latency_ms
    if latencies:
        latency_value = int(round(_ema(physics.measured_latency_ms, sum(latencies) / len(latencies))))
    slip_value = _ema(physics.measured_slippage_pct, sum(slips) / len(slips))
    slip_value = max(0.0, slip_value)
    multiplier = physics.stop_slippage_multiplier
    stop_slips = [
        float(row["exit_slippage_pct"])
        for row in fresh
        if row.get("exit_reason") == "stop" and row["exit_slippage_pct"] is not None and row["entry_slippage_pct"]
    ]
    entry_for_stops = [
        float(row["entry_slippage_pct"])
        for row in fresh
        if row.get("exit_reason") == "stop" and row["exit_slippage_pct"] is not None and row["entry_slippage_pct"]
    ]
    if stop_slips and entry_for_stops:
        observed = (sum(stop_slips) / len(stop_slips)) / (sum(entry_for_stops) / len(entry_for_stops))
        if observed > 0:
            multiplier = _ema(physics.stop_slippage_multiplier, observed)
    updated_physics = physics.model_copy(
        update={
            "measured_latency_ms": max(0, latency_value),
            "measured_slippage_pct": slip_value,
            "stop_slippage_multiplier": multiplier,
        }
    )
    update_settings(
        settings_path,
        {"simulator_physics": updated_physics.model_dump()},
        source="learning_calibrator",
        actor="session_end",
    )
    local_day = now.astimezone(ZoneInfo(settings.trading_hours.timezone)).date()
    conn.execute(
        """
        INSERT INTO learning_journal (
            date, mode, trades_analyzed, avg_latency_ms, avg_slippage_pct,
            parameter_adjustments_json, applied_automatically
        ) VALUES (?, 'paper', ?, ?, ?, ?, 1)
        """,
        (
            local_day.isoformat(),
            len(fresh),
            None if not latencies else sum(latencies) / len(latencies),
            sum(slips) / len(slips),
            json.dumps({"kind": "calibration", "trade_ids": [row["trade_id"] for row in fresh]}, sort_keys=True),
        ),
    )
    return True


def _calibrated_ids(conn) -> set[str]:
    rows = conn.execute("SELECT parameter_adjustments_json FROM learning_journal").fetchall()
    found: set[str] = set()
    for row in rows:
        raw = row["parameter_adjustments_json"]
        if not raw:
            continue
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(loaded, dict) and loaded.get("kind") == "calibration":
            found.update(str(item) for item in loaded.get("trade_ids") or [])
    return found


def _ema(previous: float, observed: float, alpha: float = EMA_ALPHA) -> float:
    return (1.0 - alpha) * float(previous) + alpha * float(observed)


def _parse_time(value):
    if value is None:
        return None
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    stamp = stamp.tz_convert("UTC")
    if hasattr(stamp, "as_unit"):
        stamp = stamp.as_unit("ns")
    return stamp


def _float_or_none(value) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(number):
        return None
    return number
