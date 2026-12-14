"""Trailing stop replace scheduling."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from live_trader.risk_manager import RiskManager
from live_trader.symbol_trader import SymbolTrader, TradeParams, TraderState


class _Broker:
    def __init__(self) -> None:
        self.replaced: list[tuple[str, float]] = []
        self._id = 0

    def replace_order_by_id(self, order_id, replacement):
        self._id += 1
        self.replaced.append((order_id, float(replacement.stop_price)))
        return SimpleNamespace(id=f"stop-{self._id}")

    def get_all_positions(self):
        return []


@pytest.fixture
def trader(tmp_path: Path):
    from config.config_manager import Settings

    settings = Settings()
    risk = RiskManager(settings, 100_000.0)
    broker = _Broker()
    t = SymbolTrader(
        "NBIS",
        settings,
        risk,
        broker,
        TradeParams(
            initial_stop_offset_pct=0.40,
            trailing_step_pct=0.20,
            stop_update_delay_sec=0,
        ),
        db_path=tmp_path / "t.db",
        log_dir=tmp_path,
    )
    return t, broker


def test_trailing_applies_latest_pending_after_fast_steps(trader):
    t, broker = trader
    t.state = TraderState.IN_POSITION
    t.side = "short"
    t.qty = 500.0
    t.entry_price = 85.33
    t.stop_price = 85.69
    t.stop_order_id = "orig-stop"
    t.extreme = 85.33
    t.steps_armed = 0
    ny = datetime(2026, 12, 14, 15, 50, tzinfo=ZoneInfo("America/New_York"))

    async def run():
        t.on_quote(84.90, 84.93, ny)  # step 1 -> pending 85.33
        await t._stop_task
        t.on_quote(84.70, 84.73, ny)  # more steps before cancel+reschedule
        await t._stop_task

    asyncio.run(run())
    assert broker.replaced, "expected at least one broker replace"
    assert broker.replaced[-1][1] < 85.69