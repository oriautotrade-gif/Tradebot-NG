"""One symbol: market entry, stop-market protection, delayed trailing replace."""

from __future__ import annotations

import asyncio
import json
import math
import statistics
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from zoneinfo import ZoneInfo

from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest, ReplaceOrderRequest, StopOrderRequest

from db.database import connect
from live_trader.entry_trigger import FirstBreakTracker, evaluate_entry_side
from live_trader.risk_manager import RiskManager
from utils.logger import emit_log


class TraderState(str, Enum):
    IDLE = "IDLE"
    ENTERING = "ENTERING"
    IN_POSITION = "IN_POSITION"
    EXITING = "EXITING"
    COOLDOWN = "COOLDOWN"
    HALTED = "HALTED"


@dataclass(frozen=True)
class TradeParams:
    timeframe: str = "5m"
    open_buffer_mins: int = 5
    overextension_pct: float = 5.0
    min_rvol: float = 0.8
    initial_stop_offset_pct: float = 0.30
    trailing_step_pct: float = 0.20
    stop_update_delay_sec: int = 2
    dynamic_stop_mode: str = "off"
    tier_full_profit_pct: float = 0.45
    min_stop_offset_pct: float = 0.08
    profit_lock_arm_pct: float = 0.7
    profit_lock_pct: float = 0.7


SESSION_OPEN_MINUTE = 9 * 60 + 30
# Alpaca checks a market order against the price at submit time, so a full-equity
# order needs room for the quote to move before it is accepted.
BUYING_POWER_BUFFER = 0.98
# Alpaca checks a market order at 3% above the quote (7 Dec 2026: a $100k NBIS buy was
# costed at $103,027.13), and a symbol with a 100% margin requirement gets only 1x equity.
MARKET_ORDER_BUFFER = 1.03
BROKER_RETRY_SEC = 60


def realized_pnl(side: str, entry: float, exit_price: float, qty: float) -> tuple[float, float]:
    """Dollar and percent PnL from entry/exit/qty (long/short)."""
    if qty <= 0 or entry <= 0:
        return 0.0, 0.0
    if side == "long":
        pnl_usd = (exit_price - entry) * qty
        pnl_pct = (exit_price - entry) / entry * 100.0
    else:
        pnl_usd = (entry - exit_price) * qty
        pnl_pct = (entry - exit_price) / entry * 100.0
    return pnl_usd, pnl_pct


def regular_minutes(
    bars: list[tuple[datetime, float, float, float, float]],
    tz: ZoneInfo,
) -> list[tuple[datetime, float, float, float, float]]:
    """Regular-session minute bars, oldest first, one per minute (the last one received wins)."""
    by_minute: dict[datetime, tuple[datetime, float, float, float, float]] = {}
    for stamp, open_price, high, low, volume in bars:
        local = stamp.astimezone(tz) if stamp.tzinfo is not None else stamp.replace(tzinfo=tz)
        local = local.replace(second=0, microsecond=0)
        if local.hour * 60 + local.minute < SESSION_OPEN_MINUTE:
            continue
        by_minute[local] = (local, float(open_price), float(high), float(low), float(volume))
    return [by_minute[key] for key in sorted(by_minute)]


def latest_bar_levels(
    bars: list[tuple[datetime, float, float, float, float]],
    timeframe: str,
    tz: ZoneInfo,
) -> tuple[float | None, float | None, float | None]:
    """Previous-bin high, previous-bin low, and rvol for quotes in the minute after the newest bar.

    These are the values the simulator's `_levels` gives that minute: rvol is the
    newest bar's volume over the median of the bars before it, rolling_5m uses the
    five newest bars, and the other timeframes use the newest bin before the
    quote's bin.
    """
    regular = regular_minutes(bars, tz)
    if not regular:
        return None, None, None
    history: list[float] = []
    rvol = 1.0
    for _local, _open, _high, _low, volume in regular:
        if len(history) < 3 or statistics.median(history) <= 0:
            rvol = 1.0
        else:
            rvol = volume / statistics.median(history)
        history.append(volume)
    if timeframe == "rolling_5m":
        if len(regular) < 5:
            return None, None, rvol
        recent = regular[-5:]
        return max(row[2] for row in recent), min(row[3] for row in recent), rvol
    width = {"3m": 3, "4m": 4, "5m": 5, "10m": 10}.get(timeframe, 5)
    bins: dict[int, tuple[float, float]] = {}
    for local, _open, high, low, _volume in regular:
        bin_id = (local.hour * 60 + local.minute - SESSION_OPEN_MINUTE) // width
        if bin_id in bins:
            prior_high, prior_low = bins[bin_id]
            bins[bin_id] = (max(prior_high, high), min(prior_low, low))
        else:
            bins[bin_id] = (high, low)
    newest = regular[-1][0]
    quote_bin = (newest.hour * 60 + newest.minute + 1 - SESSION_OPEN_MINUTE) // width
    earlier = [bin_id for bin_id in bins if bin_id < quote_bin]
    if not earlier:
        return None, None, rvol
    prev_high, prev_low = bins[max(earlier)]
    return prev_high, prev_low, rvol


def margin_ceiling(side: str, margin_requirement: dict[str, float] | None, equity: float) -> float:
    """The most Alpaca accepts for one market order on this side: equity × 0.98 / (1.03 × requirement)."""
    requirement = (margin_requirement or {}).get(side)
    if not requirement or requirement <= 0 or equity <= 0:
        return math.inf
    return equity * BUYING_POWER_BUFFER / (MARKET_ORDER_BUFFER * requirement)


def params_from_json(payload: str | None) -> TradeParams:
    raw = json.loads(payload or "{}")
    if not isinstance(raw, dict):
        raw = {}
    known = TradeParams.__dataclass_fields__
    return TradeParams(**{key: raw[key] for key in known if key in raw})


def trade_params_for_engine(payload: str | dict | TradeParams, settings) -> TradeParams:
    """Optimizer params plus DNA+risk fields that are not part of the search."""
    from config.mode_profiles import manual_mode
    from live_trader.param_policy import normalize_params_dict

    if manual_mode(settings):
        if isinstance(payload, TradeParams):
            raw = {key: getattr(payload, key) for key in TradeParams.__dataclass_fields__}
        elif isinstance(payload, dict):
            raw = dict(payload)
        else:
            raw = json.loads(payload or "{}")
            if not isinstance(raw, dict):
                raw = {}
        fields = TradeParams.__dataclass_fields__
        return TradeParams(**{key: raw[key] for key in fields if key in raw})

    meta_holder: dict = {}
    if isinstance(payload, TradeParams):
        base = payload
        effective_tf = base.timeframe
    elif isinstance(payload, dict):
        normalized, meta_holder = normalize_params_dict(payload, settings)
        base = TradeParams(
            **{key: normalized[key] for key in TradeParams.__dataclass_fields__ if key in normalized}
        )
        effective_tf = base.timeframe
    else:
        raw = params_from_json(payload if isinstance(payload, str) else json.dumps(payload))
        normalized, meta_holder = normalize_params_dict(
            {key: getattr(raw, key) for key in TradeParams.__dataclass_fields__},
            settings,
        )
        base = TradeParams(
            **{key: normalized[key] for key in TradeParams.__dataclass_fields__ if key in normalized}
        )
        effective_tf = base.timeframe
    buffer_mins = int(
        meta_holder.get("open_buffer_mins")
        or getattr(base, "open_buffer_mins", None)
        or settings.open_buffer_mins
    )
    return TradeParams(
        timeframe=effective_tf,
        open_buffer_mins=buffer_mins,
        overextension_pct=base.overextension_pct,
        min_rvol=base.min_rvol,
        initial_stop_offset_pct=base.initial_stop_offset_pct,
        trailing_step_pct=base.trailing_step_pct,
        stop_update_delay_sec=base.stop_update_delay_sec,
        dynamic_stop_mode=getattr(base, "dynamic_stop_mode", "off"),
        tier_full_profit_pct=getattr(base, "tier_full_profit_pct", 0.45),
        min_stop_offset_pct=getattr(base, "min_stop_offset_pct", 0.08),
        profit_lock_arm_pct=getattr(base, "profit_lock_arm_pct", 0.7),
        profit_lock_pct=getattr(base, "profit_lock_pct", 0.7),
    )


def spread_pct(bid: float, ask: float) -> float:
    mid = (bid + ask) / 2.0
    if mid <= 0 or ask < bid:
        return math.inf
    return (ask - bid) / mid * 100.0


def move_exceeds(bid: float, ask: float, day_open: float, limit_pct: float, swing: float | None = None) -> bool:
    mid = (bid + ask) / 2.0
    if day_open > 0 and abs(mid - day_open) / day_open * 100.0 > limit_pct:
        return True
    if swing is not None and swing > 0 and abs(mid - swing) / swing * 100.0 > limit_pct:
        return True
    return False


def submit_order(client, request, symbol: str, message: str, log_dir: Path | None):
    """Market and stop-market only. Limit and stop-limit never leave this process."""
    if type(request) not in (MarketOrderRequest, StopOrderRequest):
        raise TypeError("only market and stop-market orders are allowed")
    if request.time_in_force != TimeInForce.DAY:
        raise ValueError("time_in_force must be DAY")
    started = time.perf_counter()
    try:
        order = client.submit_order(request)
    except Exception as exc:
        emit_log(
            "orders",
            "ERROR",
            "broker rejected order",
            symbol=symbol,
            event_type="broker_api_rejection",
            context={
                "error": type(exc).__name__,
                "detail": str(exc)[:300],
                "side": str(getattr(request.side, "value", request.side)),
                "qty": request.qty,
            },
            log_dir=log_dir,
        )
        raise
    latency_ms = (time.perf_counter() - started) * 1000.0
    emit_log("orders", "INFO", message, symbol=symbol, latency_ms=latency_ms, log_dir=log_dir)
    return order


class SymbolTrader:
    def __init__(
        self,
        symbol: str,
        settings,
        risk: RiskManager,
        client,
        params: TradeParams,
        *,
        db_path: Path | None = None,
        log_dir: Path | None = None,
        max_spread_pct: float | None = None,
        margin_requirement: dict[str, float] | None = None,
        entries_allowed: bool = True,
    ) -> None:
        self.symbol = symbol.upper()
        self.entries_allowed = bool(entries_allowed)
        self.margin_requirement = dict(margin_requirement or {})
        self.settings = settings
        self.risk = risk
        self.client = client
        self.params = params
        self.db_path = db_path
        self.log_dir = log_dir
        self.max_spread_pct = (
            settings.target_dna_profile.max_spread_pct if max_spread_pct is None else max_spread_pct
        )
        self.mode = settings.trading_environment
        self.state = TraderState.IDLE
        self.side: str | None = None
        self.qty = 0.0
        self.entry_price = 0.0
        self.entry_bid = 0.0
        self.entry_ask = 0.0
        self.entry_time: datetime | None = None
        self.stop_price = 0.0
        self.stop_order_id: str | None = None
        self.trade_id: str | None = None
        self.extreme = 0.0
        self.steps_armed = 0
        self._profit_lock_applied = False
        self.pending_stop: float | None = None
        self._stop_task = None
        self._stop_generation = 0
        self._bg_loop: asyncio.AbstractEventLoop | None = None
        self.bid = 0.0
        self.ask = 0.0
        self.day_open = 0.0
        self.prev_high: float | None = None
        self.prev_low: float | None = None
        self.rvol: float | None = None
        self.opening_bar_seen = False
        self.entry_order_id: str | None = None
        self.exit_order_id: str | None = None
        self._exit_reason = "exit"
        self._retry_after: datetime | None = None
        self._last_rejection: dict[str, datetime] = {}
        self._minutes: list[tuple[datetime, float, float, float, float]] = []
        self._equity_refresh = None
        self._entry_sizing_equity: float | None = None
        self._entry_break = FirstBreakTracker()

    def bind_equity_refresh(self, callback) -> None:
        self._equity_refresh = callback

    def _equity_for_sizing(self, now: datetime) -> float:
        fallback = float(self.risk.equity or self.risk.start_equity or 0.0)
        if self._equity_refresh is None:
            return fallback
        try:
            refreshed = float(self._equity_refresh(now))
            if refreshed > 0:
                return refreshed
        except Exception:
            pass
        return fallback

    def request_entry(
        self,
        side: str,
        bid: float,
        ask: float,
        day_open: float,
        available_capital: float,
        now: datetime,
        swing: float | None = None,
    ) -> bool:
        self.bid = bid
        self.ask = ask
        self.day_open = day_open
        if self.state != TraderState.IDLE:
            return False
        if side not in ("long", "short"):
            raise ValueError("side must be long or short")
        if spread_pct(bid, ask) > self.max_spread_pct:
            self._reject("spread", now)
            return False
        if move_exceeds(bid, ask, day_open, self.params.overextension_pct, swing):
            self._reject("overextension", now)
            return False
        self._entry_sizing_equity = float(available_capital)
        plan = self.risk.plan_entry(
            ask if side == "long" else bid,
            available_capital,
            margin_ceiling(side, self.margin_requirement, self.available_cash()),
        )
        if not plan.allowed:
            self._reject(plan.reason, now)
            return False
        from live_trader.entry_guard import cap_planned_qty_for_equity, entry_blocked_reason

        plan_qty = cap_planned_qty_for_equity(
            ask if side == "long" else bid,
            plan.qty,
            float(available_capital),
        )
        if plan_qty < 1:
            self._reject("equity_cap", now)
            return False
        block = entry_blocked_reason(
            self.client,
            self.symbol,
            planned_qty=plan_qty,
            sizing_equity=float(available_capital),
        )
        if block:
            self._reject(block, now)
            return False
        order_side = OrderSide.BUY if side == "long" else OrderSide.SELL
        request = MarketOrderRequest(
            symbol=self.symbol,
            qty=plan_qty,
            side=order_side,
            time_in_force=TimeInForce.DAY,
        )
        try:
            order = submit_order(self.client, request, self.symbol, "market entry", self.log_dir)
        except Exception:
            self._retry_after = now + timedelta(seconds=BROKER_RETRY_SEC)
            self._reject("broker_rejected", now)
            return False
        self.risk.note_open()
        self.state = TraderState.ENTERING
        self.side = side
        self.qty = plan_qty
        self.entry_order_id = str(getattr(order, "id", "")) or None
        self._signal("entry signal", {"side": side, "qty": plan_qty})
        return True

    def available_cash(self) -> float:
        """Account equity at the open (cash while flat). Short proceeds would inflate Alpaca's cash field."""
        return float(getattr(self.risk, "equity", 0.0) or getattr(self.risk, "start_equity", 0.0) or 0.0)

    def on_order_update(
        self,
        event: str,
        order_id: str,
        price: float | None,
        now: datetime,
        replaces: str | None = None,
        *,
        filled_qty: float | None = None,
    ) -> None:
        """Route a broker order event to the entry, stop, or exit it belongs to."""
        if replaces and self.stop_order_id and replaces == self.stop_order_id:
            self.stop_order_id = order_id
        if event == "fill" and price is not None:
            if order_id == self.entry_order_id:
                if filled_qty is not None and filled_qty > 0:
                    self.qty = float(filled_qty)
                if self.state == TraderState.ENTERING:
                    self.on_entry_fill(price, self.bid, self.ask, now)
                elif self.state == TraderState.IN_POSITION and self.trade_id:
                    self._upgrade_reconciled_entry_fill(price, self.bid, self.ask, now)
            elif order_id == self.stop_order_id and self.state == TraderState.IN_POSITION:
                self.on_exit_fill(price, self.bid, self.ask, now, "stop", exit_qty=filled_qty)
            elif order_id == self.exit_order_id and self.state == TraderState.EXITING:
                self.on_exit_fill(price, self.bid, self.ask, now, self._exit_reason, exit_qty=filled_qty)
            return
        if event in ("rejected", "canceled", "expired") and order_id == self.stop_order_id:
            if self.state == TraderState.IN_POSITION:
                self.stop_order_id = None
                from live_trader.broker_reconcile import ensure_initial_stop

                ensure_initial_stop(self, now, self.log_dir)
            return
        if event in ("rejected", "canceled", "expired") and order_id == self.entry_order_id:
            if self.state == TraderState.ENTERING:
                self.state = TraderState.IDLE
                self.side = None
                self.qty = 0.0
                self.entry_order_id = None
                self.risk.note_close()
                self._retry_after = now + timedelta(seconds=BROKER_RETRY_SEC)
                self._reject(f"broker_{event}", now)

    def on_entry_fill(self, price: float, bid: float, ask: float, now: datetime) -> None:
        if self.state != TraderState.ENTERING or self.side is None:
            return
        from live_trader.broker_reconcile import cancel_misaligned_stop_orders
        from live_trader.stop_guard import prepare_stop_order_request

        if self.client is not None:
            cancel_misaligned_stop_orders(self.client, self.symbol, self.side, log_dir=self.log_dir)
        offset = self.params.initial_stop_offset_pct / 100.0
        if self.side == "long":
            stop = round(bid * (1.0 - offset), 2)
        else:
            stop = round(ask * (1.0 + offset), 2)
        request = prepare_stop_order_request(
            position_side=self.side,
            qty=self.qty,
            stop_price=stop,
            bid=bid,
            ask=ask,
            symbol=self.symbol,
            time_in_force=TimeInForce.DAY,
        )
        if request is None:
            self._reject("stop_quote_missing", now)
            return
        stop = float(request.stop_price)
        self.entry_price = price
        self.entry_bid = bid
        self.entry_ask = ask
        self.entry_time = now
        self.extreme = bid if self.side == "long" else ask
        self.steps_armed = 0
        self._profit_lock_applied = False
        self.trade_id = self._trade_id_for_entry_fill(now)
        self.state = TraderState.IN_POSITION
        if self._entry_sizing_equity and self.qty > 0:
            from live_trader.entry_guard import entry_notional_pct

            pct = entry_notional_pct(self.qty, price, float(self._entry_sizing_equity))
            if pct is not None and pct > 100.5:
                emit_log(
                    "live_trader",
                    "WARNING",
                    "entry fill notional above equity cap (slippage or duplicate stop)",
                    symbol=self.symbol,
                    event_type="entry_oversize_fill",
                    context={
                        "pct_of_equity": round(pct, 2),
                        "qty": self.qty,
                        "fill_price": price,
                        "sizing_equity": self._entry_sizing_equity,
                    },
                    log_dir=self.log_dir,
                )
        try:
            self._upsert_trade_on_entry(now)
            self._remove_superseded_reconcile_rows(keep_trade_id=self.trade_id)
            self._event(now, "entry", price, bid, ask, None, self.side)
        except Exception as exc:
            emit_log(
                "live_trader",
                "ERROR",
                "entry fill db write failed",
                symbol=self.symbol,
                event_type="entry_db_failed",
                context={"error": type(exc).__name__},
                log_dir=self.log_dir,
            )
        try:
            order = submit_order(self.client, request, self.symbol, "stop submitted", self.log_dir)
            self.stop_order_id = str(order.id)
            self.stop_price = stop
            self._event(now, "stop_set", stop, bid, ask, stop, "initial stop")
        except Exception as exc:
            emit_log(
                "live_trader",
                "ERROR",
                "initial stop submit failed after entry",
                symbol=self.symbol,
                event_type="stop_submit_failed",
                context={"error": type(exc).__name__, "intended_stop": stop},
                log_dir=self.log_dir,
            )
            from live_trader.broker_reconcile import ensure_initial_stop

            ensure_initial_stop(self, now, self.log_dir)
        emit_log("orders", "INFO", "entry fill", symbol=self.symbol, log_dir=self.log_dir)

    def _upgrade_reconciled_entry_fill(
        self, price: float, bid: float, ask: float, now: datetime
    ) -> None:
        """Entry stream arrived after a premature reconcile row captured a partial broker qty."""
        if self.side is None or not self.trade_id:
            return
        self.entry_price = price
        self.entry_bid = bid
        self.entry_ask = ask
        self.entry_time = self.entry_time or now
        self.extreme = bid if self.side == "long" else ask
        conn = self._connect()
        try:
            conn.execute(
                """
                UPDATE trades
                SET entry_price = ?, entry_bid = ?, entry_ask = ?, qty = ?,
                    entry_sizing_equity = COALESCE(entry_sizing_equity, ?)
                WHERE trade_id = ?
                """,
                (
                    self.entry_price,
                    self.entry_bid,
                    self.entry_ask,
                    self.qty,
                    self._entry_sizing_equity,
                    self.trade_id,
                ),
            )
            conn.commit()
        finally:
            conn.close()
        if not self.stop_order_id:
            from live_trader.broker_reconcile import ensure_initial_stop

            ensure_initial_stop(self, now, self.log_dir)
        emit_log(
            "live_trader",
            "INFO",
            "upgraded reconciled entry after fill",
            symbol=self.symbol,
            event_type="reconciled_entry_upgraded",
            context={"trade_id": self.trade_id, "qty": self.qty},
            log_dir=self.log_dir,
        )

    def clear_local_position(self, *, release_risk: bool = True) -> None:
        """Drop in-memory position state when Alpaca is flat."""
        was_open = self.state in {TraderState.ENTERING, TraderState.IN_POSITION, TraderState.EXITING}
        self.state = TraderState.COOLDOWN if not self.risk.entries_halted else TraderState.HALTED
        self.side = None
        self.qty = 0.0
        self.entry_price = 0.0
        self.entry_bid = 0.0
        self.entry_ask = 0.0
        self.entry_time = None
        self.stop_price = 0.0
        self.stop_order_id = None
        self.entry_order_id = None
        self.exit_order_id = None
        self.trade_id = None
        self.pending_stop = None
        self.steps_armed = 0
        self.extreme = 0.0
        self._profit_lock_applied = False
        if release_risk and was_open:
            self.risk.note_close()

    def sync_trail_state_from_quotes(self, bid: float, ask: float) -> None:
        """Re-seed extreme and steps_armed when adopting a broker position mid-trade."""
        if self.side is None or self.entry_price <= 0:
            return
        if str(self.params.dynamic_stop_mode or "off").lower() == "profit_lock":
            if self.side == "long" and bid > 0:
                self.extreme = max(self.extreme, bid) if self.extreme > 0 else bid
            elif ask > 0:
                self.extreme = min(self.extreme, ask) if self.extreme > 0 else ask
            return
        step = self.params.trailing_step_pct / 100.0
        if step <= 0:
            return
        if self.side == "long":
            seed = bid if bid > 0 else self.extreme
            if self.extreme <= 0:
                self.extreme = max(seed, self.entry_price)
            else:
                self.extreme = max(self.extreme, bid) if bid > 0 else self.extreme
            gain = self.extreme / self.entry_price - 1.0
        else:
            seed = ask if ask > 0 else self.extreme
            if self.extreme <= 0:
                self.extreme = min(seed, self.entry_price) if seed > 0 else self.entry_price
            else:
                self.extreme = min(self.extreme, ask) if ask > 0 else self.extreme
            gain = (self.entry_price / self.extreme - 1.0) if self.extreme > 0 else 0.0
        steps = int(gain / step)
        if steps > self.steps_armed:
            self.steps_armed = steps

    def _proposed_trailing_stop(self) -> float | None:
        from live_trader.dynamic_stop import propose_dynamic_stop

        if self.side is None or self.entry_price <= 0:
            return None
        return propose_dynamic_stop(
            self.side,
            self.entry_price,
            self.extreme,
            self.steps_armed,
            self.params.__dict__,
        )

    def _try_arm_trailing_stop(self, now: datetime) -> None:
        from live_trader.dynamic_stop import propose_profit_lock_stop, stop_improves

        if self.state != TraderState.IN_POSITION or self.entry_price <= 0 or self.side is None:
            return
        mode = str(self.params.dynamic_stop_mode or "off").lower()
        if mode == "profit_lock":
            if self._profit_lock_applied:
                return
            proposed = propose_profit_lock_stop(
                self.side,
                self.entry_price,
                self.params.profit_lock_pct,
            )
            if proposed is None:
                return
            from live_trader.dynamic_stop import favorable_gain_pct

            if favorable_gain_pct(self.side, self.entry_price, self.extreme) < self.params.profit_lock_arm_pct:
                return
            current = self.stop_price or (0.0 if self.side == "long" else float("inf"))
            if not stop_improves(self.side, current, proposed):
                self._profit_lock_applied = True
                return
            if self.stop_price and abs(proposed - self.stop_price) < 0.005:
                self._profit_lock_applied = True
                return
            self._profit_lock_applied = True
            self.pending_stop = proposed
            self._schedule_stop()
            return
        step = self.params.trailing_step_pct / 100.0
        if step <= 0:
            return
        if self.side == "long":
            gain = self.extreme / self.entry_price - 1.0
        else:
            gain = (self.entry_price / self.extreme - 1.0) if self.extreme > 0 else 0.0
        steps = int(gain / step)
        step_increased = steps > self.steps_armed
        if steps > self.steps_armed:
            self.steps_armed = steps
        if mode == "off" and not step_increased:
            return
        proposed = self._proposed_trailing_stop()
        if proposed is None:
            return
        current = self.stop_price or (0.0 if self.side == "long" else float("inf"))
        if not stop_improves(self.side, current, proposed):
            return
        if self.stop_price and abs(proposed - self.stop_price) < 0.005:
            return
        self.pending_stop = proposed
        self._schedule_stop()

    def apply_broker_position(self, position) -> None:
        """Mirror an open Alpaca position for monitor cards and in-flight stop management."""
        if self.state == TraderState.ENTERING:
            return
        qty = float(getattr(position, "qty", 0) or 0.0)
        if qty == 0.0:
            return
        self.side = "long" if qty > 0 else "short"
        self.qty = abs(qty)
        entry = float(getattr(position, "avg_entry_price", 0.0) or 0.0)
        if entry > 0:
            self.entry_price = entry
        mark = float(getattr(position, "current_price", 0.0) or 0.0)
        if mark > 0:
            self.bid = mark
            self.ask = mark
        upl = getattr(position, "unrealized_pl", None)
        upl_pct = getattr(position, "unrealized_plpc", None)
        if upl is not None:
            self._monitor_unrealized_pl = float(upl)
        if upl_pct is not None:
            self._monitor_unrealized_plpc = float(upl_pct)
        self.state = TraderState.IN_POSITION
        self.sync_trail_state_from_quotes(float(self.bid or 0.0), float(self.ask or 0.0))

    def note_bar(self, when: datetime, high: float, low: float, volume: float, open_price: float) -> None:
        """Store one completed minute bar and refresh the levels quotes are judged against.

        The day open is the open of the earliest regular-session bar, so bars loaded
        after a restart replace the open a later streamed bar would have implied.
        """
        tz = ZoneInfo(self.settings.trading_hours.timezone)
        self._minutes.append((when, float(open_price), float(high), float(low), float(volume)))
        regular = regular_minutes(self._minutes, tz)
        if regular:
            first = regular[0]
            if first[1] > 0:
                self.day_open = first[1]
            self.opening_bar_seen = first[0].hour * 60 + first[0].minute == SESSION_OPEN_MINUTE
        elif self.day_open <= 0 and open_price > 0:
            self.day_open = float(open_price)
        self.prev_high, self.prev_low, self.rvol = latest_bar_levels(self._minutes, self.params.timeframe, tz)

    def consider_entry(self, bid: float, ask: float, now: datetime) -> bool:
        """Ask for a paper entry when the simulator rules pass. Otherwise leave the book alone."""
        if not self.entries_allowed:
            return False
        if self.settings.trading_environment != "paper":
            return False
        if self.state == TraderState.COOLDOWN:
            # The simulator re-enters on the next quote after an exit; the daily trade cap,
            # the concurrency cap, and the loss and profit halts still apply.
            self.state = TraderState.IDLE
        if self.state != TraderState.IDLE:
            return False
        if not self._entry_window(now):
            return False
        if self._retry_after is not None and now < self._retry_after:
            return False
        if not self.opening_bar_seen:
            self._reject("no_opening_bar", now)
            return False
        if self.prev_high is None or self.prev_low is None or self.rvol is None or self.day_open <= 0:
            return False
        side = evaluate_entry_side(
            self._entry_break,
            now=now,
            timezone_name=self.settings.trading_hours.timezone,
            timeframe=self.params.timeframe,
            bid=bid,
            ask=ask,
            prev_high=self.prev_high,
            prev_low=self.prev_low,
            rvol=self.rvol,
            day_open=self.day_open,
            params=self.params,
        )
        if side is None:
            return False
        capital = self._equity_for_sizing(now)
        return self.request_entry(side, bid, ask, self.day_open, capital, now)

    def _entry_window(self, now: datetime) -> bool:
        tz = ZoneInfo(self.settings.trading_hours.timezone)
        local = now.astimezone(tz) if now.tzinfo is not None else now.replace(tzinfo=tz)
        if local.weekday() >= 5:
            return False
        hour, minute = str(self.settings.trading_hours.start).split(":")
        opened = local.replace(hour=int(hour), minute=int(minute), second=0, microsecond=0)
        start = opened + timedelta(minutes=int(self.params.open_buffer_mins))
        flat = local.replace(hour=15, minute=55, second=0, microsecond=0)
        return start <= local < flat

    def on_quote(self, bid: float, ask: float, now: datetime) -> None:
        self.bid = bid
        self.ask = ask
        if self.state != TraderState.IN_POSITION or self.entry_price <= 0:
            return
        if self.side == "long":
            self.extreme = max(self.extreme, bid) if self.extreme > 0 else bid
        else:
            self.extreme = min(self.extreme, ask) if self.extreme > 0 else ask
        self._try_arm_trailing_stop(now)

    def _schedule_stop(self) -> None:
        self._stop_generation += 1
        generation = self._stop_generation
        if self._stop_task is not None and not self._stop_task.done():
            self._stop_task.cancel()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = self._background_loop()
            self._stop_task = asyncio.run_coroutine_threadsafe(
                self._apply_stop_later(generation),
                loop,
            )
            return
        self._stop_task = loop.create_task(self._apply_stop_later(generation))

    def _background_loop(self) -> asyncio.AbstractEventLoop:
        if self._bg_loop is not None:
            return self._bg_loop
        loop = asyncio.new_event_loop()
        threading.Thread(target=loop.run_forever, name=f"stop-{self.symbol}", daemon=True).start()
        self._bg_loop = loop
        return loop

    def _sync_broker_stop_id(self) -> bool:
        if self.client is None or not self.stop_order_id:
            return False
        try:
            from live_trader.broker_reconcile import live_stops_for_symbol

            stops = live_stops_for_symbol(self.client, self.symbol, self.side)
        except Exception:
            stops = []
        if not stops:
            return False
        order = stops[0]
        self.stop_order_id = str(getattr(order, "id", "") or "") or self.stop_order_id
        price = getattr(order, "stop_price", None)
        if price is not None:
            self.stop_price = float(price)
        return True

    def _send_stop_replace(self, new_stop: float) -> bool:
        if not self.stop_order_id or self.side is None:
            return False
        from live_trader.stop_guard import correct_protective_stop_price, stop_triggers_in_wrong_direction

        bid, ask = float(self.bid or 0.0), float(self.ask or 0.0)
        if stop_triggers_in_wrong_direction(self.side, new_stop, bid=bid, ask=ask):
            corrected = correct_protective_stop_price(self.side, new_stop, bid=bid, ask=ask)
            if corrected is None:
                return False
            new_stop = corrected
        replacement = ReplaceOrderRequest(stop_price=new_stop, time_in_force=TimeInForce.DAY)
        started = time.perf_counter()
        replaced = None
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                replaced = self.client.replace_order_by_id(self.stop_order_id, replacement)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                detail = str(exc)
                if attempt == 0 and (
                    "already replaced" in detail.lower() or "42210000" in detail
                ):
                    if not self._sync_broker_stop_id():
                        break
                    continue
                break
        if last_error is not None or replaced is None:
            emit_log(
                "orders",
                "ERROR",
                "broker rejected stop update",
                symbol=self.symbol,
                event_type="broker_api_rejection",
                context={
                    "error": type(last_error).__name__ if last_error else "unknown",
                    "detail": str(last_error)[:300] if last_error else "",
                    "stop": new_stop,
                    "order_id": self.stop_order_id,
                },
                log_dir=self.log_dir,
            )
            return False
        new_id = str(getattr(replaced, "id", "") or "")
        if new_id:
            self.stop_order_id = new_id
        latency_ms = (time.perf_counter() - started) * 1000.0
        self.stop_price = new_stop
        emit_log(
            "orders",
            "INFO",
            "stop updated",
            symbol=self.symbol,
            latency_ms=latency_ms,
            log_dir=self.log_dir,
            context={"stop": new_stop, "order_id": self.stop_order_id},
        )
        self._event(
            datetime.now().astimezone(),
            "stop_update",
            new_stop,
            self.bid,
            self.ask,
            new_stop,
            "trailing stop",
        )
        return True

    async def _apply_stop_later(self, generation: int) -> None:
        delay = self.params.stop_update_delay_sec
        try:
            if delay > 0:
                await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        if generation != self._stop_generation:
            return
        if self.state != TraderState.IN_POSITION or self.pending_stop is None or self.risk.trading_halted:
            return
        new_stop = float(self.pending_stop)
        if self.stop_price and abs(new_stop - self.stop_price) < 0.005:
            self.pending_stop = None
            return
        if self._send_stop_replace(new_stop):
            if generation == self._stop_generation:
                self.pending_stop = None

    def flatten(self, bid: float, ask: float, now: datetime, reason: str) -> bool:
        if self.state not in (TraderState.ENTERING, TraderState.IN_POSITION):
            return False
        self.state = TraderState.EXITING
        if self.qty <= 0:
            return False
        exit_side = OrderSide.SELL if self.side == "long" else OrderSide.BUY
        request = MarketOrderRequest(
            symbol=self.symbol,
            qty=self.qty,
            side=exit_side,
            time_in_force=TimeInForce.DAY,
        )
        try:
            order = submit_order(self.client, request, self.symbol, "market exit", self.log_dir)
        except Exception:
            self.state = TraderState.IN_POSITION
            return False
        self.exit_order_id = str(getattr(order, "id", "")) or None
        if self.stop_order_id is not None:
            cancel = getattr(self.client, "cancel_order_by_id", None)
            if cancel is not None:
                try:
                    cancel(self.stop_order_id)
                except Exception as exc:
                    emit_log(
                        "orders",
                        "ERROR",
                        "broker rejected cancel",
                        symbol=self.symbol,
                        event_type="broker_api_rejection",
                        context={"error": type(exc).__name__},
                        log_dir=self.log_dir,
                    )
        self.bid = bid
        self.ask = ask
        self._exit_reason = reason
        return True

    def _load_trade_basis(self) -> tuple[float | None, float | None, str | None]:
        if self.trade_id is None:
            return None, None, None
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT entry_price, qty, side FROM trades WHERE trade_id = ?",
                (self.trade_id,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None, None, None
        return float(row["entry_price"]), float(row["qty"]), str(row["side"])

    def on_exit_fill(
        self,
        price: float,
        bid: float,
        ask: float,
        now: datetime,
        reason: str,
        *,
        exit_qty: float | None = None,
    ) -> None:
        if self.state not in (TraderState.IN_POSITION, TraderState.EXITING) or self.trade_id is None:
            return
        if self.client is not None:
            from live_trader.broker_reconcile import cancel_open_orders_for_symbol

            cancel_open_orders_for_symbol(self.client, self.symbol)
        db_entry, db_qty, db_side = self._load_trade_basis()
        entry = db_entry if db_entry and db_entry > 0 else self.entry_price
        qty = exit_qty if exit_qty and exit_qty > 0 else (db_qty if db_qty and db_qty > 0 else self.qty)
        side = db_side or self.side or "long"
        pnl_usd, pnl_pct = realized_pnl(side, entry, price, qty)
        self._update_exit(now, price, reason, pnl_usd, pnl_pct)
        self._event(now, "exit", price, bid, ask, self.stop_price, reason)
        emit_log("orders", "INFO", "exit fill", symbol=self.symbol, log_dir=self.log_dir, context={"reason": reason})
        self.risk.note_close()
        self.stop_order_id = None
        self.exit_order_id = None
        self.entry_order_id = None
        self.pending_stop = None
        self.steps_armed = 0
        self.state = TraderState.HALTED if self.risk.entries_halted else TraderState.COOLDOWN
        try:
            if self._equity_refresh is not None:
                self._equity_refresh(now)
        except Exception:
            pass

    def halt(self) -> None:
        if self.state in (TraderState.IDLE, TraderState.COOLDOWN):
            self.state = TraderState.HALTED

    def _signal(self, message: str, context: dict) -> None:
        emit_log("live_trader", "INFO", message, symbol=self.symbol, context=context, log_dir=self.log_dir)

    def _reject(self, reason: str, now: datetime) -> None:
        """Quotes arrive many times a second, so one line per reason per minute is logged."""
        minute = now.replace(second=0, microsecond=0)
        if self._last_rejection.get(reason) == minute:
            return
        self._last_rejection[reason] = minute
        self._signal("entry rejected", {"reason": reason})

    def _connect(self):
        return connect(self.db_path) if self.db_path is not None else connect()

    def _trade_id_for_entry_fill(self, now: datetime) -> str:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT trade_id FROM trades
                WHERE symbol = ? AND exit_time IS NULL AND mode IN ('paper', 'live')
                ORDER BY entry_time DESC LIMIT 1
                """,
                (self.symbol,),
            ).fetchone()
        finally:
            conn.close()
        if row is not None:
            return str(row["trade_id"])
        return f"{self.symbol}-{now.date().isoformat()}-{uuid.uuid4().hex[:8]}"

    def _upsert_trade_on_entry(self, now: datetime) -> None:
        slippage = abs(self.entry_price - (self.entry_ask if self.side == "long" else self.entry_bid))
        params_json = json.dumps(self.params.__dict__, sort_keys=True)
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT trade_id FROM trades WHERE trade_id = ?",
                (self.trade_id,),
            ).fetchone()
            if row is not None:
                conn.execute(
                    """
                    UPDATE trades
                    SET side = ?, entry_time = ?, entry_price = ?, entry_bid = ?, entry_ask = ?,
                        qty = ?, slippage_est = ?, params_snapshot_json = ?,
                        entry_sizing_equity = COALESCE(entry_sizing_equity, ?)
                    WHERE trade_id = ?
                    """,
                    (
                        self.side,
                        now.isoformat(),
                        self.entry_price,
                        self.entry_bid,
                        self.entry_ask,
                        self.qty,
                        slippage,
                        params_json,
                        self._entry_sizing_equity,
                        self.trade_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO trades (
                        trade_id, mode, date, symbol, side, entry_time, entry_price, entry_bid, entry_ask,
                        qty, slippage_est, params_snapshot_json, entry_sizing_equity
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.trade_id,
                        self.mode,
                        now.date().isoformat(),
                        self.symbol,
                        self.side,
                        now.isoformat(),
                        self.entry_price,
                        self.entry_bid,
                        self.entry_ask,
                        self.qty,
                        slippage,
                        params_json,
                        self._entry_sizing_equity,
                    ),
                )
            conn.commit()
        finally:
            conn.close()

    def _remove_superseded_reconcile_rows(self, *, keep_trade_id: str) -> None:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT trade_id FROM trades
                WHERE symbol = ? AND exit_time IS NULL AND mode IN ('paper', 'live')
                  AND trade_id != ? AND trade_id LIKE '%-reconcile-%'
                """,
                (self.symbol, keep_trade_id),
            ).fetchall()
            for row in rows:
                tid = row["trade_id"]
                conn.execute("DELETE FROM trade_events WHERE trade_id = ?", (tid,))
                conn.execute("DELETE FROM trades WHERE trade_id = ?", (tid,))
            if rows:
                conn.commit()
        finally:
            conn.close()

    def _update_exit(self, now: datetime, price: float, reason: str, pnl_usd: float, pnl_pct: float) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                UPDATE trades
                SET exit_time = ?, exit_price = ?, exit_reason = ?, pnl_usd = ?, pnl_pct = ?
                WHERE trade_id = ?
                """,
                (now.isoformat(), price, reason, pnl_usd, pnl_pct, self.trade_id),
            )
        finally:
            conn.close()

    def _event(self, now, event_type, price, bid, ask, stop_price, notes) -> None:
        if self.trade_id is None:
            return
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO trade_events (
                    trade_id, timestamp, event_type, price, bid, ask, stop_price, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (self.trade_id, now.isoformat(), event_type, price, bid, ask, stop_price, notes),
            )
        finally:
            conn.close()
