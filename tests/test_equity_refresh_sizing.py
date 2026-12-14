"""Live equity refresh before entry sizing."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from config.config_manager import Settings
from live_trader.engine import LiveEngine
from live_trader.risk_manager import RiskManager
from live_trader.symbol_trader import SymbolTrader, TradeParams, margin_ceiling


class _Account:
    def __init__(self, equity: float):
        self.equity = equity


class _Client:
    def __init__(self, equity: float):
        self._equity = equity

    def get_account(self):
        return _Account(self._equity)


def _settings() -> Settings:
    return Settings.model_validate(
        {
            "trading_environment": "paper",
            "max_concurrent_positions": 1,
            "max_daily_stocks": 4,
            "capital_allocation_mode": "dynamic_concurrent",
            "min_position_value_usd": 2500,
            "max_daily_loss_pct": 1.5,
            "daily_profit_target_pct": 2.0,
            "max_trades_per_day": 12,
        }
    )


def test_refresh_equity_for_entry_updates_risk_from_alpaca():
    settings = _settings()
    risk = RiskManager(settings, 44_000.0)
    engine = LiveEngine(
        settings,
        risk,
        [],
        SimpleNamespace(),
        SimpleNamespace(),
        data_factory=lambda: SimpleNamespace(),
        trade_factory=lambda: SimpleNamespace(),
        symbols=[],
    )
    engine._broker_client = _Client(88_000.0)
    now = datetime.now(ZoneInfo("America/New_York"))
    out = engine.refresh_equity_for_entry(now)
    assert out == 88_000.0
    assert risk.equity == 88_000.0


def test_refresh_equity_falls_back_when_broker_fails():
    settings = _settings()
    risk = RiskManager(settings, 44_000.0)

    class BadClient:
        def get_account(self):
            raise RuntimeError("offline")

    engine = LiveEngine(
        settings,
        risk,
        [],
        SimpleNamespace(),
        SimpleNamespace(),
        data_factory=lambda: SimpleNamespace(),
        trade_factory=lambda: SimpleNamespace(),
        symbols=[],
    )
    engine._broker_client = BadClient()
    now = datetime.now(ZoneInfo("America/New_York"))
    assert engine.refresh_equity_for_entry(now) == 44_000.0


def test_consider_entry_path_doubles_qty_when_equity_doubles():
    settings = _settings()
    risk = RiskManager(settings, 44_000.0)
    trader = SymbolTrader(
        "NBIS",
        settings,
        risk,
        SimpleNamespace(),
        TradeParams(),
        margin_requirement={"long": 1.0, "short": 1.0},
    )
    seen = {"equity": 44_000.0}

    def refresh(_now: datetime) -> float:
        seen["equity"] = 88_000.0
        risk.mark(88_000.0)
        return 88_000.0

    trader.bind_equity_refresh(refresh)
    capital = trader._equity_for_sizing(datetime.now(ZoneInfo("America/New_York")))
    risk_old = RiskManager(settings, 44_000.0)
    risk_new = RiskManager(settings, 88_000.0)
    plan_old = risk_old.plan_entry(
        85.0, 44_000.0, margin_ceiling("short", trader.margin_requirement, 44_000.0)
    )
    plan_new = risk_new.plan_entry(
        85.0, capital, margin_ceiling("short", trader.margin_requirement, capital)
    )
    assert plan_old.qty < plan_new.qty
    assert plan_new.notional > plan_old.notional * 1.8