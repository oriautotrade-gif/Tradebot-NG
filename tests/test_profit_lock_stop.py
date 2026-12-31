"""Profit-lock stop: hard stop at entry, one broker replace to lock profit."""

from __future__ import annotations

import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest, StopOrderRequest

from live_trader.dynamic_stop import propose_dynamic_stop, propose_profit_lock_stop
from live_trader.symbol_trader import TradeParams, TraderState
from tests.test_phase4 import _trader

DAY = datetime(2026, 12, 31, 10, 30, tzinfo=ZoneInfo("America/New_York"))


def test_propose_profit_lock_stop_long_short():
    assert propose_profit_lock_stop("long", 100.0, 0.7) == pytest.approx(100.70)
    assert propose_profit_lock_stop("short", 100.0, 0.7) == pytest.approx(99.30)


def test_dynamic_stop_profit_lock_waits_for_arm():
    params = TradeParams(
        dynamic_stop_mode="profit_lock",
        profit_lock_arm_pct=0.7,
        profit_lock_pct=0.7,
        trailing_step_pct=0.05,
    ).__dict__
    assert propose_dynamic_stop("long", 100.0, 100.5, 0, params) is None
    assert propose_dynamic_stop("long", 100.0, 100.71, 0, params) == pytest.approx(100.70)


def test_profit_lock_does_not_trail_above_lock():
    params = TradeParams(
        dynamic_stop_mode="profit_lock",
        profit_lock_arm_pct=0.7,
        profit_lock_pct=0.7,
        trailing_step_pct=0.10,
    ).__dict__
    # Armed: lock +0.7% from entry only; step trail must not lift stop further.
    proposed = propose_dynamic_stop("long", 100.0, 101.2, 12, params)
    assert proposed == pytest.approx(100.70)


def test_profit_lock_no_second_replace_after_lock(tmp_path):
    trader, broker, _risk = _trader(
        tmp_path,
        initial_stop_offset_pct=3.0,
        trailing_step_pct=0.10,
        dynamic_stop_mode="profit_lock",
        profit_lock_arm_pct=0.7,
        profit_lock_pct=0.7,
        stop_update_delay_sec=0,
    )
    assert trader.request_entry("long", 100.0, 100.02, 100.0, 100_000, DAY)
    trader.on_entry_fill(100.05, 100.0, 100.02, DAY)
    trader.on_quote(100.76, 100.78, DAY)
    time.sleep(0.3)
    locked = trader.stop_price
    assert locked == pytest.approx(100.75, rel=0.01)
    trader.on_quote(102.0, 102.02, DAY)
    time.sleep(0.3)
    assert trader.stop_price == locked
    assert trader.pending_stop is None
    assert trader._profit_lock_applied


def test_initial_stop_uses_offset_then_replace_on_arm(tmp_path):
    trader, broker, _risk = _trader(
        tmp_path,
        initial_stop_offset_pct=3.0,
        trailing_step_pct=0.05,
        dynamic_stop_mode="profit_lock",
        profit_lock_arm_pct=0.7,
        profit_lock_pct=0.7,
        stop_update_delay_sec=0,
    )
    assert trader.request_entry("long", 100.0, 100.02, 100.0, 100_000, DAY)
    trader.on_entry_fill(100.05, 100.0, 100.02, DAY)
    assert len(broker.submitted) == 2
    assert isinstance(broker.submitted[0], MarketOrderRequest)
    assert isinstance(broker.submitted[1], StopOrderRequest)
    assert broker.submitted[1].time_in_force == TimeInForce.DAY
    assert broker.submitted[1].stop_price == pytest.approx(97.0, rel=0.01)
    trader.on_quote(100.0, 100.02, DAY)
    assert trader.pending_stop is None
    trader.on_quote(100.76, 100.78, DAY)
    time.sleep(0.3)
    assert trader._profit_lock_applied
    assert trader.stop_price == pytest.approx(100.75, rel=0.01)