"""Profit-tiered dynamic stop (Design A)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from live_trader.dynamic_stop import (
    combine_hybrid_stop,
    effective_tier_offset_pct,
    propose_dynamic_stop,
    propose_tiered_stop_from_extreme,
    stop_improves,
)
from live_trader.symbol_trader import TradeParams, TraderState
from tests.test_phase4 import _trader


def _params(**kw) -> dict:
    base = TradeParams(**kw).__dict__
    return base


def test_effective_tier_offset_monotonic():
    initial = 0.30
    full = 0.45
    floor = 0.08
    at_zero = effective_tier_offset_pct(0.0, initial_stop_offset_pct=initial, tier_full_profit_pct=full, min_stop_offset_pct=floor)
    mid = effective_tier_offset_pct(0.225, initial_stop_offset_pct=initial, tier_full_profit_pct=full, min_stop_offset_pct=floor)
    at_full = effective_tier_offset_pct(0.45, initial_stop_offset_pct=initial, tier_full_profit_pct=full, min_stop_offset_pct=floor)
    assert at_zero == pytest.approx(0.30)
    assert at_full == pytest.approx(0.08)
    assert at_zero >= mid >= at_full


def test_hybrid_long_never_below_step():
    side = "long"
    step_stop = 181.00
    tier_stop = 180.50
    assert combine_hybrid_stop(side, step_stop, tier_stop) == step_stop


def test_hybrid_short_never_above_step():
    side = "short"
    step_stop = 181.00
    tier_stop = 181.50
    assert combine_hybrid_stop(side, step_stop, tier_stop) == step_stop


def test_never_loosen_stop_improves():
    assert stop_improves("long", 180.0, 181.0)
    assert not stop_improves("long", 181.0, 180.0)
    assert stop_improves("short", 181.0, 180.0)
    assert not stop_improves("short", 180.0, 181.0)


def test_tiered_short_symmetry():
    params = _params(
        dynamic_stop_mode="tiered",
        initial_stop_offset_pct=0.3,
        tier_full_profit_pct=0.45,
        min_stop_offset_pct=0.08,
    )
    long_stop = propose_tiered_stop_from_extreme("long", 100.0, 101.0, params)
    short_stop = propose_tiered_stop_from_extreme("short", 100.0, 99.0, params)
    assert long_stop is not None and short_stop is not None
    assert long_stop < 101.0
    assert short_stop > 99.0


def test_mode_off_matches_step_only():
    params = _params(trailing_step_pct=0.10, dynamic_stop_mode="off")
    # 1.2% gain → 12 steps → step stop at (12-1)*0.1% = 1.1%
    proposed = propose_dynamic_stop("long", 100.0, 101.2, 12, params)
    assert proposed == pytest.approx(101.1)


def test_tiered_can_exceed_step_when_tighter(tmp_path: Path):
    trader, _b, _r = _trader(
        tmp_path,
        trailing_step_pct=0.10,
        dynamic_stop_mode="tiered",
        tier_full_profit_pct=0.45,
        min_stop_offset_pct=0.08,
        initial_stop_offset_pct=0.30,
        stop_update_delay_sec=0,
    )
    trader.state = TraderState.IN_POSITION
    trader.side = "long"
    trader.entry_price = 100.0
    trader.stop_price = 99.0
    trader.extreme = 101.0
    trader.steps_armed = 5
    now = datetime(2026, 12, 15, 12, 0, tzinfo=ZoneInfo("America/New_York"))
    trader.on_quote(101.0, 101.02, now)
    assert trader.pending_stop is not None
    assert trader.pending_stop >= 100.4


def test_trail_state_after_reconcile_adopt_with_tiered(tmp_path: Path):
    trader, _b, _r = _trader(
        tmp_path,
        trailing_step_pct=0.10,
        dynamic_stop_mode="tiered",
        stop_update_delay_sec=0,
    )
    trader.state = TraderState.IN_POSITION
    trader.side = "long"
    trader.qty = 100.0
    trader.entry_price = 100.0
    trader.stop_price = 99.70
    trader.extreme = 0.0
    trader.steps_armed = 0
    from types import SimpleNamespace

    pos = SimpleNamespace(qty="100", avg_entry_price="100.0", current_price="101.20")
    trader.apply_broker_position(pos)
    assert trader.steps_armed >= 10
    now = datetime(2026, 12, 15, 12, 0, tzinfo=ZoneInfo("America/New_York"))
    trader.on_quote(101.20, 101.25, now)
    assert trader.pending_stop is not None
    assert float(trader.pending_stop) >= 100.99