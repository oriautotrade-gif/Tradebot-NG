"""Carried symbols must not accept new entries."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from config.config_manager import Settings
from live_trader.risk_manager import RiskManager
from live_trader.symbol_trader import SymbolTrader, TradeParams


def _settings() -> Settings:
    return Settings.model_validate(
        {
            "trading_environment": "paper",
            "max_daily_stocks": 4,
            "max_concurrent_positions": 1,
            "max_trades_per_day": 10,
            "open_buffer_mins": 5,
            "optimizer_bounds": {"timeframe_options": ["5m"]},
            "target_dna_profile": {"max_spread_pct": 1.0},
            "trading_hours": {
                "timezone": "America/New_York",
                "start": "09:30",
                "end": "16:00",
            },
        }
    )


def test_carried_symbol_blocks_consider_entry():
    settings = _settings()
    risk = RiskManager(settings, 100_000.0)
    params = TradeParams(timeframe="5m")
    trader = SymbolTrader("IBIT", settings, risk, None, params, entries_allowed=False)
    trader.opening_bar_seen = True
    trader.day_open = 10.0
    trader.prev_high = 9.0
    trader.prev_low = 8.0
    trader.rvol = 2.0
    tz = ZoneInfo("America/New_York")
    now = datetime(2026, 12, 14, 10, 0, tzinfo=tz)
    assert trader.consider_entry(12.0, 12.1, now) is False


def test_normalize_timeframe_outside_bounds(tmp_path: Path):
    from live_trader.param_policy import normalize_timeframe

    settings = _settings()
    effective, stored, note = normalize_timeframe("rolling_5m", settings)
    assert effective == "5m"
    assert stored == "rolling_5m"
    assert note is not None