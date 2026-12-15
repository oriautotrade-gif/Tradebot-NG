"""Daily loss, profit target, and position-size gates. No broker calls."""

from __future__ import annotations

import math
from dataclasses import dataclass

from config.config_manager import Settings


@dataclass(frozen=True)
class RiskSnapshot:
    pnl_pct: float
    flatten: bool
    halt_entries: bool
    halt_trading: bool
    reason: str


@dataclass(frozen=True)
class EntryPlan:
    allowed: bool
    reason: str
    qty: float
    notional: float


class RiskManager:
    """One instance is shared by every symbol so the concurrency cap is global."""

    def __init__(self, settings: Settings, start_equity: float) -> None:
        if start_equity <= 0:
            raise ValueError("start_equity must be positive")
        self.settings = settings
        self.start_equity = float(start_equity)
        self.equity = float(start_equity)
        self.entries_halted = False
        self.trading_halted = False
        self.open_positions = 0
        self.trades_today = 0

    def mark(self, equity_now: float) -> RiskSnapshot:
        if equity_now > 0:
            self.equity = float(equity_now)
        pnl_pct = (float(equity_now) - self.start_equity) / self.start_equity * 100.0
        flatten = False
        reason = "ok"
        if pnl_pct >= self.settings.daily_profit_target_pct:
            self.entries_halted = True
            flatten = True
            reason = "profit_target"
        if pnl_pct <= -self.settings.max_daily_loss_pct:
            self.entries_halted = True
            self.trading_halted = True
            flatten = True
            reason = "max_daily_loss"
        return RiskSnapshot(
            pnl_pct=pnl_pct,
            flatten=flatten,
            halt_entries=self.entries_halted,
            halt_trading=self.trading_halted,
            reason=reason,
        )

    def allocation(self, available_capital: float) -> float:
        """With one concurrent slot, that symbol receives the full available capital."""
        capital = max(float(available_capital), 0.0)
        if self.settings.capital_allocation_mode == "dynamic_concurrent":
            return capital / self.settings.max_concurrent_positions
        return capital / self.settings.max_daily_stocks

    def plan_entry(self, price: float, available_capital: float, ceiling: float = math.inf) -> EntryPlan:
        """Size = available capital / slots, then no more than `ceiling` (the broker's margin cap)."""
        if self.trading_halted or self.entries_halted:
            return EntryPlan(False, "halted", 0.0, 0.0)
        if self.open_positions >= self.settings.max_concurrent_positions:
            return EntryPlan(False, "max_concurrent_positions", 0.0, 0.0)
        if self.trades_today >= self.settings.max_trades_per_day:
            return EntryPlan(False, "max_trades_per_day", 0.0, 0.0)
        if price <= 0:
            return EntryPlan(False, "price", 0.0, 0.0)
        notional = min(self.allocation(available_capital), max(float(ceiling), 0.0))
        equity_cap = float(self.equity) * 1.005 if self.equity > 0 else notional
        notional = min(notional, equity_cap)
        if notional < self.settings.min_position_value_usd:
            return EntryPlan(False, "min_position_value_usd", 0.0, notional)
        qty = math.floor(notional / price)
        if qty < 1 or qty * price < self.settings.min_position_value_usd:
            return EntryPlan(False, "min_position_value_usd", 0.0, notional)
        return EntryPlan(True, "ok", float(qty), notional)

    def note_open(self) -> None:
        self.open_positions += 1
        self.trades_today += 1

    def note_close(self) -> None:
        self.open_positions = max(0, self.open_positions - 1)
