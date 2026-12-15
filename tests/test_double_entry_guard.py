"""Duplicate full-size entries (twin engine or twin orders) must be blocked."""

from __future__ import annotations

import math
from types import SimpleNamespace

from live_trader.entry_guard import broker_position_qty, entry_blocked_reason, open_entry_order_qty
from live_trader.engine_lock import EngineLock
from live_trader.risk_manager import RiskManager
from config.config_manager import load_settings
from tests.conftest import copy_example_settings
from pathlib import Path


class FakePos:
    symbol: str
    qty: str

    def __init__(self, symbol: str, qty: float) -> None:
        self.symbol = symbol
        self.qty = str(qty)


class FakeOrder:
    def __init__(self, qty: float, *, stop: bool = False) -> None:
        self.qty = qty
        self.type = SimpleNamespace(value="stop" if stop else "market")
        self.status = SimpleNamespace(value="new")
        self.side = SimpleNamespace(value="buy")


class FakeClient:
    def __init__(self, positions=None, orders=None) -> None:
        self._positions = positions or []
        self._orders = orders or []

    def get_all_positions(self):
        return self._positions

    def get_orders(self, filter=None):
        return self._orders


def test_entry_blocked_when_broker_already_has_position():
    c = FakeClient([FakePos("BE", -474)])
    assert broker_position_qty(c, "BE") == -474
    assert entry_blocked_reason(c, "BE", planned_qty=237, sizing_equity=42_000) == "broker_position_exists"


def test_entry_blocked_when_entry_order_open():
    c = FakeClient([], [FakeOrder(237)])
    assert open_entry_order_qty(c, "BE") == 237
    assert entry_blocked_reason(c, "BE", planned_qty=237, sizing_equity=42_000) == "entry_order_in_flight"


def test_plan_entry_notional_capped_at_equity(tmp_path):
    settings_path = tmp_path / "s.yaml"
    copy_example_settings(settings_path)
    settings = load_settings(settings_path)
    risk = RiskManager(settings, start_equity=42_000.0)
    plan = risk.plan_entry(180.0, 84_000.0, ceiling=math.inf)
    assert plan.allowed
    assert plan.qty * 180.0 <= 42_000.0 * 1.005 + 1


def test_twin_duplicate_detector_finds_2x_pairs():
    from live_trader.trade_duplicates import find_twin_entry_duplicate_ids

    rows = [
        {
            "trade_id": "BE-big",
            "symbol": "BE",
            "side": "short",
            "qty": 474.0,
            "entry_price": 179.0,
            "entry_sizing_equity": 42_600.0,
            "entry_time": "2026-12-15T13:34:21-05:00",
        },
        {
            "trade_id": "BE-small",
            "symbol": "BE",
            "side": "short",
            "qty": 237.0,
            "entry_price": 179.0,
            "entry_sizing_equity": 42_600.0,
            "entry_time": "2026-12-15T13:34:25-05:00",
        },
    ]
    assert find_twin_entry_duplicate_ids(rows) == {"BE-small"}


def test_engine_lock_exclusive(tmp_path):
    path = tmp_path / "engine.lock"
    a = EngineLock(path)
    b = EngineLock(path)
    assert a.acquire() is True
    assert b.acquire() is False
    a.release()
    assert b.acquire() is True
    b.release()