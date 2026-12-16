"""First intra-candle break entry (bid/ask cross, not candle close)."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from live_trader.entry_trigger import FirstBreakTracker, evaluate_entry_side
from optimizer.simulator import SimParams, simulate_symbol
from tests.test_phase3 import (
    DAY,
    SETTINGS,
    _long_break_quotes,
    _params,
    _physics,
    _quotes,
    _session_bars,
)

ET = ZoneInfo("America/New_York")


def _et(hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(DAY.year, DAY.month, DAY.day, hour, minute, second, tzinfo=ET)


def _go(tracker: FirstBreakTracker, minute: int, second: int, bid: float, ask: float, **levels) -> str | None:
    ph = levels.get("ph", 100.0)
    pl = levels.get("pl", 99.0)
    return evaluate_entry_side(
        tracker,
        now=_et(9, 30) + timedelta(minutes=minute, seconds=second),
        timezone_name="America/New_York",
        timeframe="5m",
        bid=bid,
        ask=ask,
        prev_high=ph,
        prev_low=pl,
        rvol=levels.get("rvol", 1.0),
        day_open=levels.get("day_open", 100.0),
        params=SimParams(
            timeframe="5m",
            open_buffer_mins=5,
            overextension_pct=5.0,
            min_rvol=0.8,
            initial_stop_offset_pct=0.5,
            trailing_step_pct=0.1,
            stop_update_delay_sec=2,
        ),
    )


def test_first_bid_cross_enters_long():
    tracker = FirstBreakTracker()
    assert _go(tracker, 5, 0, 99.5, 99.55) is None
    assert _go(tracker, 5, 1, 100.25, 100.30) == "long"
    assert tracker.long_blocked is True


def test_already_above_prev_high_at_candle_open_does_not_enter():
    tracker = FirstBreakTracker()
    assert _go(tracker, 5, 0, 100.25, 100.30, ph=100.0) is None
    assert _go(tracker, 5, 1, 100.35, 100.40, ph=100.0) is None
    assert tracker.long_blocked is True


def test_second_cross_same_candle_does_not_enter_again():
    tracker = FirstBreakTracker()
    assert _go(tracker, 5, 0, 99.5, 99.55, ph=100.0) is None
    assert _go(tracker, 5, 1, 100.25, 100.30, ph=100.0) == "long"
    assert _go(tracker, 5, 2, 99.4, 99.45, ph=100.0) is None
    assert _go(tracker, 5, 3, 100.35, 100.40, ph=100.0) is None


def test_new_candle_resets_break_state():
    tracker = FirstBreakTracker()
    assert _go(tracker, 5, 0, 99.5, 99.55, ph=100.0) is None
    assert _go(tracker, 5, 1, 100.25, 100.30, ph=100.0) == "long"
    assert _go(tracker, 10, 0, 100.95, 101.0, ph=101.0) is None
    assert _go(tracker, 10, 1, 101.05, 101.10, ph=101.0) == "long"


def test_first_ask_cross_enters_short():
    tracker = FirstBreakTracker()
    assert _go(tracker, 5, 0, 99.85, 99.90, pl=99.8) is None
    assert _go(tracker, 5, 1, 99.75, 99.79, pl=99.8) == "short"


def test_simulator_skips_open_already_through_and_second_cross():
    already = _quotes([(5, 0, 100.25, 100.30), (5, 1, 100.35, 100.40)])
    assert simulate_symbol(_session_bars(), already, _params(), _physics(), SETTINGS, "NVDA", DAY) == []

    dip_recross = _quotes(
        [
            (5, 0, 99.5, 99.55),
            (5, 1, 100.25, 100.30),
            (5, 2, 99.0, 99.1),
            (5, 3, 99.0, 99.1),
            (5, 4, 100.35, 100.40),
            (5, 5, 100.35, 100.40),
        ]
    )
    assert len(simulate_symbol(_session_bars(), dip_recross, _params(), _physics(), SETTINGS, "NVDA", DAY)) == 1

    cross = _long_break_quotes((6, 0, 99.0, 99.1), (6, 1, 99.0, 99.1))
    assert len(simulate_symbol(_session_bars(), cross, _params(), _physics(), SETTINGS, "NVDA", DAY)) == 1