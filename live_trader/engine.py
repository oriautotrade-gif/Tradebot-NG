"""Watchlist streams, heartbeat watchdog, and the paper/live switch.

`connect_broker` is the only place that builds Alpaca clients. Tests pass their
own factories and never open a socket. `run` is not called from tests.
"""

from __future__ import annotations

import json
import threading
import time as time_module
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from alpaca.data.enums import DataFeed
from alpaca.data.live.stock import StockDataStream
from alpaca.trading.client import TradingClient
from alpaca.trading.stream import TradingStream

from config.config_manager import DEFAULT_SETTINGS_PATH, Settings, load_settings
from live_trader.risk_manager import RiskManager
from db.database import connect
from live_trader.symbol_trader import (
    SymbolTrader,
    TradeParams,
    TraderState,
    params_from_json,
    trade_params_for_engine,
)
from utils.logger import emit_log

PAPER_KEY = "ALPACA_PAPER_API_KEY"
PAPER_SECRET = "ALPACA_PAPER_SECRET_KEY"
LIVE_KEY = "ALPACA_LIVE_API_KEY"
LIVE_SECRET = "ALPACA_LIVE_SECRET_KEY"
LIQUIDATE_AT = time(15, 55)
HALT_PATH = Path(__file__).resolve().parent.parent / "logs" / "halt"
_RUNTIME_RELOAD_SEC = 5.0
_PROTECTED_TRADER_STATES = frozenset(
    {TraderState.ENTERING, TraderState.IN_POSITION, TraderState.EXITING},
)


class LiveKeysMissing(RuntimeError):
    """Live mode was selected and the live key pair is empty."""


class HeartbeatWatchdog:
    """Pulse every 60s in the session. A silent socket longer than 60s is a stall."""

    def __init__(self, pulse_sec: float = 60.0, stall_sec: float = 60.0) -> None:
        self.pulse_sec = pulse_sec
        self.stall_sec = stall_sec
        self.started: datetime | None = None
        self.last_pulse: datetime | None = None
        self.last_tick: datetime | None = None

    def note_tick(self, now: datetime) -> None:
        self.last_tick = now

    def mark_pulse(self, now: datetime) -> None:
        self.last_pulse = now

    def pulse_due(self, now: datetime, market_open: bool) -> bool:
        if not market_open:
            return False
        if self.started is None:
            self.started = now
            return False
        anchor = self.last_pulse or self.started
        return (now - anchor).total_seconds() >= self.pulse_sec

    def stalled(self, now: datetime, market_open: bool) -> bool:
        if not market_open or self.last_tick is None:
            return False
        return (now - self.last_tick).total_seconds() > self.stall_sec


def in_market_hours(now: datetime, settings: Settings) -> bool:
    local = _local(now, settings)
    start = _clock(settings.trading_hours.start)
    end = _clock(settings.trading_hours.end)
    return start <= local.time() < end


def session_is_open(now: datetime, settings: Settings, clock=None) -> bool:
    """Weekends and a closed Alpaca clock stay idle. The configured window still applies."""
    local = _local(now, settings)
    if local.weekday() >= 5:
        return False
    if clock is not None and not bool(getattr(clock, "is_open", False)):
        return False
    return in_market_hours(now, settings)


def liquidation_due(now: datetime, settings: Settings) -> bool:
    """15:55 ET through the close. Open positions are flattened so nothing is held overnight."""
    local = _local(now, settings)
    if local.weekday() >= 5:
        return False
    return LIQUIDATE_AT <= local.time() < _clock(settings.trading_hours.end)


def halt_requested(path: Path | None = None) -> bool:
    return Path(path or HALT_PATH).exists()


def _local(now: datetime, settings: Settings) -> datetime:
    return now.astimezone(ZoneInfo(settings.trading_hours.timezone))


def connect_broker(
    settings: Settings,
    environ: dict,
    *,
    client_cls=TradingClient,
    data_cls=StockDataStream,
    trade_cls=TradingStream,
):
    """Build the trading client and the two websockets. Refuses an empty live pair."""
    key_name, secret_name = (LIVE_KEY, LIVE_SECRET) if settings.trading_environment == "live" else (PAPER_KEY, PAPER_SECRET)
    key = str(environ.get(key_name) or "").strip()
    secret = str(environ.get(secret_name) or "").strip()
    if settings.trading_environment == "live" and (not key or not secret):
        raise LiveKeysMissing("live keys are empty")
    if not key or not secret:
        raise LiveKeysMissing("paper keys are empty")
    paper = settings.trading_environment == "paper"
    client = client_cls(api_key=key, secret_key=secret, paper=paper)
    data_stream = data_cls(api_key=key, secret_key=secret, feed=DataFeed.SIP)
    trade_stream = trade_cls(api_key=key, secret_key=secret, paper=paper)
    return client, data_stream, trade_stream


def load_watchlist(conn, day, settings: Settings) -> list[dict]:
    from config.mode_profiles import manual_mode, manual_trade_params_json

    if manual_mode(settings):
        symbols = list(settings.manual_profile.watchlist_symbols[: settings.max_daily_stocks])
        if not symbols:
            return []
        return [
            {
                "symbol": symbol.upper(),
                "params": trade_params_for_engine(
                    manual_trade_params_json(settings, symbol.upper()),
                    settings,
                ),
                "similarity_score": None,
                "allocated_capital": None,
                "entries_allowed": True,
            }
            for symbol in symbols
        ]
    rows = conn.execute(
        """
        SELECT symbol, optimized_params_json, similarity_score, allocated_capital
        FROM daily_watchlist
        WHERE date = ?
        ORDER BY similarity_score DESC
        LIMIT ?
        """,
        (day.isoformat(), settings.max_daily_stocks),
    ).fetchall()
    loaded = []
    for row in rows:
        loaded.append(
            {
                "symbol": row["symbol"],
                "params": trade_params_for_engine(row["optimized_params_json"], settings),
                "similarity_score": row["similarity_score"],
                "allocated_capital": row["allocated_capital"],
                "entries_allowed": True,
            }
        )
    return loaded


class LiveEngine:
    def __init__(
        self,
        settings: Settings,
        risk: RiskManager,
        traders: list[SymbolTrader],
        data_stream,
        trade_stream,
        *,
        data_factory,
        trade_factory,
        log_dir: Path | None = None,
        symbols: list[str] | None = None,
        watchdog: HeartbeatWatchdog | None = None,
        clock_getter=None,
        halt_path: Path | None = None,
    ) -> None:
        self.settings = settings
        self.risk = risk
        self.traders = traders
        self.by_symbol = {trader.symbol: trader for trader in traders}
        self.data_stream = data_stream
        self.trade_stream = trade_stream
        self.data_factory = data_factory
        self.trade_factory = trade_factory
        self.log_dir = log_dir
        self.symbols = symbols if symbols is not None else [trader.symbol for trader in traders]
        self.watchdog = watchdog or HeartbeatWatchdog()
        self.clock_getter = clock_getter
        self.halt_path = halt_path
        self.reconnect_count = 0
        self._liquidated_on = None
        self.market_open = False
        self._seen_quotes: set[str] = set()
        self._seen_bars: set[str] = set()
        self._monitor_next: datetime | None = None
        self._stop_audit_next: datetime | None = None
        self._halt_flatten_next: datetime | None = None
        self._flatten_retry_next: datetime | None = None
        self._reconcile_next: datetime | None = None
        self._premarket_cleanup_day = None
        self._open_cleanup_day = None
        self._status_path: Path | None = None
        self._watchlist_day = None
        self._runtime_reload_next: datetime | None = None
        self._settings_mtime_ns: int | None = None
        self._watchlist_signature: tuple | None = None
        self._broker_client = None
        self._db_path: Path | None = None
        self._environ: dict | None = None
        self.streams_launched = False

    def bind_runtime(self, client, db_path: Path, environ: dict) -> None:
        self._broker_client = client
        self._db_path = Path(db_path)
        self._environ = environ
        self._status_path = Path(db_path).parent / "engine_status.json"

    def subscribe(self) -> None:
        if not self.symbols:
            emit_log(
                "live_trader",
                "ERROR",
                "engine cannot subscribe: watchlist has zero symbols",
                log_dir=self.log_dir,
            )
            return
        self.data_stream.subscribe_quotes(self.on_quote, *self.symbols)
        self.data_stream.subscribe_bars(self.on_bar, *self.symbols)
        self.trade_stream.subscribe_trade_updates(self.on_trade_update)
        emit_log(
            "live_trader",
            "INFO",
            "subscribed",
            context={"symbols": list(self.symbols)},
            log_dir=self.log_dir,
        )

    def _received_at(self) -> datetime:
        return datetime.now(ZoneInfo(self.settings.trading_hours.timezone))

    async def on_quote(self, quote) -> None:
        """Read the quote off the socket first. The broker clock is not called here."""
        self.watchdog.note_tick(self._received_at())
        symbol = str(getattr(quote, "symbol", "")).upper()
        now = getattr(quote, "timestamp", None) or self._received_at()
        trader = self.by_symbol.get(symbol)
        if trader is None:
            return
        bid = getattr(quote, "bid_price", None)
        ask = getattr(quote, "ask_price", None)
        if bid is None:
            bid = getattr(quote, "bid", None)
        if ask is None:
            ask = getattr(quote, "ask", None)
        if bid is None or ask is None:
            return
        trader.on_quote(float(bid), float(ask), now)
        if symbol not in self._seen_quotes:
            self._seen_quotes.add(symbol)
            emit_log("live_trader", "INFO", "quote", symbol=symbol, log_dir=self.log_dir)
        if self.market_open:
            trader.consider_entry(float(bid), float(ask), now)

    async def on_bar(self, bar) -> None:
        self.watchdog.note_tick(self._received_at())
        symbol = str(getattr(bar, "symbol", "")).upper()
        trader = self.by_symbol.get(symbol)
        if trader is None:
            return
        when = getattr(bar, "timestamp", None) or self._received_at()
        high = getattr(bar, "high", None)
        low = getattr(bar, "low", None)
        volume = getattr(bar, "volume", None)
        open_price = getattr(bar, "open", None)
        if None in (high, low, volume, open_price):
            return
        trader.note_bar(when, float(high), float(low), float(volume), float(open_price))
        if symbol not in self._seen_bars:
            self._seen_bars.add(symbol)
            emit_log("live_trader", "INFO", "bar", symbol=symbol, log_dir=self.log_dir)

    async def on_trade_update(self, update) -> None:
        """Hand fills and broker rejections to the trader that owns the order."""
        now = getattr(update, "timestamp", None)
        if now is not None:
            self.watchdog.note_tick(now)
        order = getattr(update, "order", None)
        if order is None:
            return
        symbol = str(getattr(order, "symbol", "")).upper()
        trader = self.by_symbol.get(symbol)
        if trader is None:
            return
        event = getattr(update, "event", "")
        event = str(getattr(event, "value", event))
        price = getattr(order, "filled_avg_price", None) or getattr(update, "price", None)
        filled_qty = getattr(order, "filled_qty", None)
        if filled_qty is not None:
            try:
                filled_qty = float(filled_qty)
            except (TypeError, ValueError):
                filled_qty = None
        tz = ZoneInfo(self.settings.trading_hours.timezone)
        local = now.astimezone(tz) if now is not None else self._received_at()
        order_id = str(getattr(order, "id", ""))
        try:
            replaces = getattr(order, "replaces", None)
            trader.on_order_update(
                event,
                order_id,
                float(price) if price is not None else None,
                local,
                replaces=str(replaces) if replaces else None,
                filled_qty=filled_qty,
            )
            if event == "fill" and price is not None and trader.state == TraderState.IN_POSITION:
                kind = str(getattr(getattr(order, "type", ""), "value", order.type)).lower()
                exit_side = "sell" if trader.side == "long" else "buy"
                order_side = str(getattr(getattr(order, "side", ""), "value", order.side)).lower()
                if "stop" in kind and order_side == exit_side and order_id != trader.stop_order_id:
                    trader.stop_order_id = order_id
                    trader.on_exit_fill(
                        float(price),
                        trader.bid,
                        trader.ask,
                        local,
                        "stop",
                        exit_qty=filled_qty,
                    )
        except Exception as exc:
            emit_log(
                "live_trader",
                "ERROR",
                "trade update failed",
                symbol=symbol,
                context={"error": type(exc).__name__, "event": event},
                log_dir=self.log_dir,
            )

    def backfill(self, bars_by_symbol: dict[str, list]) -> None:
        """Load today's earlier minute bars so a mid-session start sees the real open and volume."""
        for symbol, bars in bars_by_symbol.items():
            trader = self.by_symbol.get(str(symbol).upper())
            if trader is None:
                continue
            for bar in bars:
                trader.note_bar(bar.timestamp, float(bar.high), float(bar.low), float(bar.volume), float(bar.open))
            emit_log(
                "live_trader",
                "INFO",
                "backfill",
                symbol=trader.symbol,
                context={"bars": len(bars), "opening_bar": trader.opening_bar_seen},
                log_dir=self.log_dir,
            )

    def note_tick(self, now: datetime) -> None:
        self.watchdog.note_tick(now)

    def poll(self, now: datetime) -> None:
        self.market_open = self._session_open(now)
        market = self.market_open
        if halt_requested(self.halt_path):
            if self._halt_flatten_next is None or now >= self._halt_flatten_next:
                self._halt_flatten_next = now + timedelta(seconds=30)
                self.flatten_open(now, "emergency_stop")
        else:
            self._halt_flatten_next = None
        local_day = _local(now, self.settings).date()
        local_time = _local(now, self.settings).time()
        if self._broker_client is not None and local_day.weekday() < 5:
            if local_time < datetime.strptime("09:30", "%H:%M").time() and self._premarket_cleanup_day != local_day:
                from live_trader.broker_reconcile import day_opening_broker_cleanup

                day_opening_broker_cleanup(self._broker_client, self, now, "pre_open")
                self._premarket_cleanup_day = local_day
            elif (
                datetime.strptime("09:31", "%H:%M").time()
                <= local_time
                < datetime.strptime("09:36", "%H:%M").time()
                and self._open_cleanup_day != local_day
            ):
                from live_trader.broker_reconcile import day_opening_broker_cleanup

                day_opening_broker_cleanup(self._broker_client, self, now, "09:31")
                self._open_cleanup_day = local_day
        if market and liquidation_due(now, self.settings):
            self.risk.entries_halted = True
            self.risk.trading_halted = True
            if self._broker_client is not None and (
                self._flatten_retry_next is None or now >= self._flatten_retry_next
            ):
                from live_trader.broker_reconcile import _broker_positions_map, flatten_until_flat

                self._flatten_retry_next = now + timedelta(seconds=4)
                if _broker_positions_map(self._broker_client) or self._liquidated_on != local_day:
                    flatten_until_flat(
                        self._broker_client,
                        self,
                        now,
                        "session_flat_1555",
                        interval_sec=3.0,
                        max_rounds=8,
                    )
                    self._liquidated_on = local_day
        if self._broker_client is not None and (
            self._reconcile_next is None or now >= self._reconcile_next
        ):
            from live_trader.broker_reconcile import reconcile_traders_with_broker

            self._reconcile_next = now + timedelta(seconds=30)
            reconcile_traders_with_broker(self._broker_client, self, now)
        if market and self._broker_client is not None:
            if self._stop_audit_next is None or now >= self._stop_audit_next:
                from live_trader.broker_reconcile import audit_positions_and_stops

                self._stop_audit_next = now + timedelta(seconds=60)
                audit_positions_and_stops(self._broker_client, self, now)
        if self.watchdog.pulse_due(now, market):
            emit_log("live_trader", "INFO", "health pulse", log_dir=self.log_dir)
            self.watchdog.mark_pulse(now)
        if self.watchdog.stalled(now, market):
            emit_log(
                "live_trader",
                "WARNING",
                "[WATCHDOG_STALL] no market ticks",
                event_type="watchdog_stall",
                log_dir=self.log_dir,
            )
            self.reconnect()
            self.watchdog.note_tick(now)
        self._maybe_publish_monitor(now)
        self.maybe_refresh_watchlist(now)

    def maybe_refresh_watchlist(self, now: datetime) -> None:
        """Reload settings and today's watchlist without restarting (dashboard saves, optimizer)."""
        self.maybe_reload_runtime(now)

    def maybe_reload_runtime(self, now: datetime) -> None:
        if self._broker_client is None or self._db_path is None or self._environ is None:
            return
        if self._runtime_reload_next is not None and now < self._runtime_reload_next:
            return
        self._runtime_reload_next = now + timedelta(seconds=_RUNTIME_RELOAD_SEC)
        from live_trader.engine_status import write_engine_status

        try:
            mtime_ns = DEFAULT_SETTINGS_PATH.stat().st_mtime_ns
        except OSError:
            return
        try:
            fresh = load_settings(DEFAULT_SETTINGS_PATH)
        except Exception:
            return
        local_day = _local(now, fresh).date()
        conn = connect(self._db_path)
        try:
            rows = load_watchlist(conn, local_day, fresh)
        finally:
            conn.close()
        rows = self._merge_open_positions(rows, self._db_path)
        new_symbols = [str(row["symbol"]).upper() for row in rows]
        row_by = {str(row["symbol"]).upper(): row for row in rows}
        watch_sig = self._watchlist_signature_tuple(rows)
        symbols_changed = new_symbols != list(self.symbols)
        if not rows and not self.symbols:
            return
        if (
            mtime_ns == self._settings_mtime_ns
            and watch_sig == self._watchlist_signature
            and self._watchlist_day == local_day
        ):
            return

        if fresh.trading_mode != self.settings.trading_mode:
            write_engine_status(
                self._status_path,
                {
                    "settings_reload": {
                        "pending_restart": True,
                        "reason": "trading_mode",
                        "message": "Restart engine when flat to apply trading mode change.",
                    }
                },
            )
            return
        if fresh.trading_environment != self.settings.trading_environment:
            write_engine_status(
                self._status_path,
                {
                    "settings_reload": {
                        "pending_restart": True,
                        "reason": "trading_environment",
                        "message": "Restart engine to apply paper/live change.",
                    }
                },
            )
            return

        self._settings_mtime_ns = mtime_ns
        self._watchlist_signature = watch_sig
        self.settings = fresh
        self.risk.settings = fresh
        for trader in self.traders:
            trader.settings = fresh
            trader.mode = fresh.trading_environment
            trader.max_spread_pct = fresh.target_dna_profile.max_spread_pct
            row = row_by.get(trader.symbol)
            if row is None:
                if trader.state not in _PROTECTED_TRADER_STATES:
                    trader.entries_allowed = False
                continue
            trader.entries_allowed = bool(row.get("entries_allowed", True))
            if trader.state not in _PROTECTED_TRADER_STATES:
                raw = row["params"]
                trader.params = trade_params_for_engine(
                    raw if isinstance(raw, TradeParams) else json.dumps(raw),
                    fresh,
                )

        if not symbols_changed and new_symbols:
            self._watchlist_day = local_day
            write_engine_status(
                self._status_path,
                {
                    "settings_reload": {
                        "applied_at": now.isoformat(),
                        "pending_restart": False,
                        "symbols": list(self.symbols),
                        "trading_mode": fresh.trading_mode,
                    }
                },
            )
            return

        if not new_symbols:
            return

        preserved = dict(self.by_symbol)
        self.risk.open_positions = max(self.risk.open_positions, len(self._open_position_symbols()))
        self.traders = build_traders(
            rows,
            self.settings,
            self.risk,
            self._broker_client,
            self._db_path,
            self.log_dir,
        )
        self.by_symbol = {trader.symbol: trader for trader in self.traders}
        for symbol, trader in self.by_symbol.items():
            prev = preserved.get(symbol)
            if prev is not None and prev.state in _PROTECTED_TRADER_STATES:
                self._copy_trader_state(trader, prev)
                row = row_by.get(symbol)
                if row is not None:
                    trader.entries_allowed = bool(row.get("entries_allowed", True))
            else:
                pos = self._broker_position(symbol)
                if pos is not None:
                    trader.apply_broker_position(pos)
        self.symbols = new_symbols
        self._watchlist_day = local_day
        emit_log(
            "live_trader",
            "INFO",
            "watchlist reloaded",
            context={"symbols": list(self.symbols), "day": local_day.isoformat()},
            log_dir=self.log_dir,
        )
        write_engine_status(
            self._status_path,
            {
                "settings_reload": {
                    "applied_at": now.isoformat(),
                    "pending_restart": False,
                    "symbols": list(self.symbols),
                    "trading_mode": fresh.trading_mode,
                }
            },
        )
        if self.streams_launched:
            self.backfill(session_bars(self._environ, self.settings, self.symbols, now))
            self.reconnect()

    def _broker_position(self, symbol: str):
        client = self._broker_client
        if client is None:
            return None
        lookup = getattr(client, "get_open_position", None)
        if lookup is not None:
            try:
                return lookup(symbol)
            except Exception:
                return None
        try:
            for pos in client.get_all_positions():
                if str(getattr(pos, "symbol", "")).upper() == symbol.upper():
                    return pos
        except Exception:
            return None
        return None

    def _open_position_symbols(self) -> list[str]:
        client = self._broker_client
        if client is None:
            return []
        try:
            return [str(getattr(pos, "symbol", "")).upper() for pos in client.get_all_positions()]
        except Exception:
            return []

    @staticmethod
    def _watchlist_signature_tuple(rows: list[dict]) -> tuple:
        parts: list[tuple] = []
        for row in rows:
            sym = str(row["symbol"]).upper()
            raw = row["params"]
            if isinstance(raw, TradeParams):
                payload = tuple(sorted(raw.__dict__.items()))
            else:
                payload = json.dumps(raw, sort_keys=True) if not isinstance(raw, str) else raw
            parts.append((sym, payload, bool(row.get("entries_allowed", True))))
        return tuple(parts)

    def _merge_open_positions(self, rows: list[dict], conn_path: Path) -> list[dict]:
        seen = {str(row["symbol"]).upper() for row in rows}
        merged = list(rows)
        for symbol in self._open_position_symbols():
            if symbol in seen:
                continue
            conn = connect(conn_path)
            try:
                prior = conn.execute(
                    """
                    SELECT optimized_params_json, allocated_capital, similarity_score
                    FROM daily_watchlist
                    WHERE symbol = ?
                    ORDER BY date DESC
                    LIMIT 1
                    """,
                    (symbol,),
                ).fetchone()
            finally:
                conn.close()
            if prior is None:
                continue
            merged.append(
                {
                    "symbol": symbol,
                    "params": trade_params_for_engine(prior["optimized_params_json"], self.settings),
                    "similarity_score": prior["similarity_score"],
                    "allocated_capital": prior["allocated_capital"],
                    "entries_allowed": False,
                }
            )
            seen.add(symbol)
        return merged

    @staticmethod
    def _copy_trader_state(target: SymbolTrader, source: SymbolTrader) -> None:
        target.state = source.state
        target.side = source.side
        target.qty = source.qty
        target.entry_price = source.entry_price
        target.entry_bid = source.entry_bid
        target.entry_ask = source.entry_ask
        target.entry_time = source.entry_time
        target.stop_price = source.stop_price
        target.stop_order_id = source.stop_order_id
        target.trade_id = source.trade_id
        target.extreme = source.extreme
        target.steps_armed = source.steps_armed
        target.pending_stop = source.pending_stop
        target.bid = source.bid
        target.ask = source.ask
        target.day_open = source.day_open
        target.prev_high = source.prev_high
        target.prev_low = source.prev_low
        target.rvol = source.rvol
        target.opening_bar_seen = source.opening_bar_seen
        target._minutes = list(source._minutes)

    def _maybe_publish_monitor(self, now: datetime) -> None:
        if not self.market_open:
            return
        tz = ZoneInfo(self.settings.trading_hours.timezone)
        local = now.astimezone(tz) if now.tzinfo else now.replace(tzinfo=tz)
        if self._monitor_next is None or local >= self._monitor_next:
            self._monitor_next = local + timedelta(seconds=3)
            db_path = next((trader.db_path for trader in self.traders if trader.db_path), None)
            if db_path is None:
                return
            try:
                from live_trader.monitor_snapshot import publish_monitor_state

                publish_monitor_state(db_path, self.risk, self.traders, local)
            except Exception as exc:
                emit_log(
                    "live_trader",
                    "WARNING",
                    "live monitor publish failed",
                    context={"error": type(exc).__name__},
                    log_dir=self.log_dir,
                )

    def flatten_open(self, now: datetime, reason: str) -> int:
        """Market-close every open position and halt new entries. No limit orders."""
        from live_trader.broker_reconcile import flatten_until_flat

        self.risk.entries_halted = True
        self.risk.trading_halted = True
        for trader in self.traders:
            trader.halt()
        closed = 0
        if self._broker_client is not None:
            try:
                closed, _message = flatten_until_flat(
                    self._broker_client,
                    self,
                    now,
                    reason,
                    interval_sec=2.0,
                    max_rounds=15,
                )
            except Exception:
                pass
        emit_log(
            "live_trader",
            "INFO",
            "flatten open",
            context={"reason": reason, "closed_attempts": closed},
            log_dir=self.log_dir,
        )
        return closed

    def _session_open(self, now: datetime) -> bool:
        clock = None
        if self.clock_getter is not None:
            try:
                clock = self.clock_getter()
            except Exception:
                return False
        return session_is_open(now, self.settings, clock)

    def reconnect(self) -> None:
        for stream in (self.data_stream, self.trade_stream):
            stop = getattr(stream, "stop", None)
            if stop is not None:
                stop()
        self.data_stream = self.data_factory()
        self.trade_stream = self.trade_factory()
        self.subscribe()
        self._launch(self.data_stream)
        self._launch(self.trade_stream)
        self.reconnect_count += 1

    def _launch(self, stream) -> None:
        runner = getattr(stream, "run", None)
        if runner is None:
            return
        threading.Thread(target=runner, name="market-stream", daemon=True).start()

    def apply_equity(self, equity: float, now: datetime) -> None:
        snapshot = self.risk.mark(equity)
        if not snapshot.flatten:
            return
        for trader in self.traders:
            trader.flatten(trader.bid, trader.ask, now, snapshot.reason)
            if snapshot.halt_entries:
                trader.halt()

    def refresh_equity_for_entry(self, now: datetime) -> float:
        """Poll Alpaca equity before sizing; fall back to the last value the risk manager held."""
        fallback = float(self.risk.equity or self.risk.start_equity or 0.0)
        client = self._broker_client
        if client is None:
            return fallback if fallback > 0 else 0.0
        try:
            equity = _equity(client)
        except Exception:
            return fallback if fallback > 0 else 0.0
        self.apply_equity(equity, now)
        return float(self.risk.equity or equity)


def build_traders(rows: list[dict], settings: Settings, risk: RiskManager, client, db_path, log_dir) -> list[SymbolTrader]:
    traders = []
    for row in rows:
        raw = row["params"] if isinstance(row["params"], TradeParams) else row["params"]
        params = trade_params_for_engine(raw if isinstance(raw, TradeParams) else json.dumps(raw), settings)
        traders.append(
            SymbolTrader(
                row["symbol"],
                settings,
                risk,
                client,
                params,
                db_path=db_path,
                log_dir=log_dir,
                margin_requirement=margin_requirement(client, row["symbol"], log_dir),
                entries_allowed=bool(row.get("entries_allowed", True)),
            )
        )
    return traders


def margin_requirement(client, symbol: str, log_dir: Path | None = None) -> dict[str, float] | None:
    """Alpaca's initial margin per side as a fraction (1.0 means no leverage). Unknown means 1.0."""
    lookup = getattr(client, "get_asset", None)
    if lookup is None:
        return None
    try:
        asset = lookup(symbol)
    except Exception as exc:
        emit_log(
            "live_trader",
            "ERROR",
            "asset lookup failed",
            symbol=symbol,
            context={"error": type(exc).__name__},
            log_dir=log_dir,
        )
        return {"long": 1.0, "short": 1.0}
    fallback = getattr(asset, "maintenance_margin_requirement", None)
    result = {}
    for side, field in (("long", "margin_requirement_long"), ("short", "margin_requirement_short")):
        raw = getattr(asset, field, None)
        if raw in (None, ""):
            raw = fallback
        try:
            value = float(raw) / 100.0
        except (TypeError, ValueError):
            value = 1.0
        result[side] = value if value > 0 else 1.0
    emit_log("live_trader", "INFO", "margin requirement", symbol=symbol, context=result, log_dir=log_dir)
    return result


def _clock(value: str) -> time:
    hour, minute = value.split(":")
    return time(int(hour), int(minute))


def _equity(client) -> float:
    from live_trader.account_equity import read_account_equity

    return read_account_equity(client)


def session_bars(environ: dict, settings: Settings, symbols: list[str], now: datetime, client=None) -> dict[str, list]:
    """Today's regular-session minute bars so far. Empty when the engine starts before the open."""
    local = _local(now, settings)
    opened = local.replace(hour=9, minute=30, second=0, microsecond=0)
    if not symbols or local <= opened:
        return {}
    try:
        if client is None:
            from alpaca.data.historical.stock import StockHistoricalDataClient

            client = StockHistoricalDataClient(
                str(environ.get(PAPER_KEY) or "").strip(),
                str(environ.get(PAPER_SECRET) or "").strip(),
            )
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        bar_set = client.get_stock_bars(
            StockBarsRequest(
                symbol_or_symbols=list(symbols),
                timeframe=TimeFrame.Minute,
                start=opened,
                end=local,
                feed=DataFeed.SIP,
            )
        )
        data = getattr(bar_set, "data", bar_set) or {}
        return {str(symbol).upper(): list(bars) for symbol, bars in data.items()}
    except Exception as exc:
        emit_log("live_trader", "ERROR", "backfill failed", context={"error": type(exc).__name__})
        return {}


def serve() -> None:
    """Paper loop. Idle unless Alpaca's clock and the New York session both say open."""
    from dotenv import dotenv_values

    from config.config_manager import load_settings
    from db.database import DEFAULT_DB_PATH, connect
    from live_trader.engine_lock import EngineLock

    settings = load_settings()
    lock = EngineLock(DEFAULT_DB_PATH.parent / "engine.lock")
    if not lock.acquire():
        emit_log(
            "live_trader",
            "ERROR",
            "another engine process holds the lock; exiting",
            event_type="engine_lock_denied",
        )
        raise SystemExit(1)
    env_path = Path(__file__).resolve().parent.parent / ".env"
    environ = {key: value or "" for key, value in dotenv_values(env_path).items()}
    try:
        client, data_stream, trade_stream = connect_broker(settings, environ)
    except Exception as exc:
        emit_log("live_trader", "ERROR", "engine start failed", context={"error": type(exc).__name__})
        raise
    try:
        equity = _equity(client)
    except Exception:
        equity = 100_000.0
    risk = RiskManager(settings, equity)
    conn = connect(DEFAULT_DB_PATH)
    try:
        rows = load_watchlist(conn, datetime.now(ZoneInfo(settings.trading_hours.timezone)).date(), settings)
    finally:
        conn.close()
    if not rows:
        emit_log(
            "live_trader",
            "ERROR",
            "engine started with zero watchlist symbols for today",
            context={"day": datetime.now(ZoneInfo(settings.trading_hours.timezone)).date().isoformat()},
        )
    traders = build_traders(rows, settings, risk, client, DEFAULT_DB_PATH, None)
    engine = LiveEngine(
        settings,
        risk,
        traders,
        data_stream,
        trade_stream,
        data_factory=lambda: connect_broker(settings, environ)[1],
        trade_factory=lambda: connect_broker(settings, environ)[2],
        symbols=[row["symbol"] for row in rows],
        clock_getter=client.get_clock,
    )
    engine.bind_runtime(client, DEFAULT_DB_PATH, environ)
    engine._watchlist_day = (
        datetime.now(ZoneInfo(settings.trading_hours.timezone)).date() if rows else None
    )
    for trader in engine.traders:
        trader.bind_equity_refresh(engine.refresh_equity_for_entry)
    import os
    from live_trader.engine_status import write_engine_status

    boot_now = datetime.now(ZoneInfo(settings.trading_hours.timezone))
    if engine._status_path is not None:
        write_engine_status(
            engine._status_path,
            {
                "engine_boot": {
                    "pid": os.getpid(),
                    "started_at": boot_now.isoformat(),
                },
            },
        )
    from live_trader.broker_reconcile import reconcile_on_startup

    reconcile_on_startup(client, engine, boot_now)
    launched = False
    while True:
        now = datetime.now(ZoneInfo(settings.trading_hours.timezone))
        engine.poll(now)
        if not launched and engine._session_open(now) and not halt_requested():
            engine.backfill(session_bars(environ, settings, engine.symbols, now))
            engine.subscribe()
            engine._launch(engine.data_stream)
            engine._launch(engine.trade_stream)
            launched = True
            engine.streams_launched = True
        time_module.sleep(5)


if __name__ == "__main__":
    serve()
