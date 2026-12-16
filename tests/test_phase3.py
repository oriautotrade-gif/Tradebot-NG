"""Simulator, cloud analyst, and the debug trainer. No orders."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import pytest

from config.config_manager import load_settings
from tests.conftest import copy_example_settings, load_example_settings
from db.database import connect
from data_engine.screener import ScreenHit
from optimizer.ai_analyst import Candidate, analyze, params_look_overfit
from optimizer.daily_trainer import DEBUG_TRIALS, run_trainer, walk_candidates
from optimizer.simulator import SimParams, SimPhysics, persist_backtest, simulate_symbol
from utils.logger import close_handlers

ET = ZoneInfo("America/New_York")
DAY = date(2026, 12, 3)
SETTINGS = load_example_settings()


def _trainer_settings(tmp_path: Path) -> Path:
    return copy_example_settings(tmp_path / "trainer-settings.yaml")


def _et(hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(DAY.year, DAY.month, DAY.day, hour, minute, second, tzinfo=ET)


def _bars(specs: list[tuple[int, float, float, float, float, float]]) -> pd.DataFrame:
    rows = []
    for offset, open_, high, low, close, volume in specs:
        rows.append(
            {
                "timestamp": _et(9, 30) + timedelta(minutes=offset),
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "vwap": close,
            }
        )
    return pd.DataFrame(rows)


def _quotes(specs: list[tuple[int, int, float, float]]) -> pd.DataFrame:
    rows = []
    for offset, second, bid, ask in specs:
        mid = (bid + ask) / 2.0
        rows.append(
            {
                "timestamp": _et(9, 30) + timedelta(minutes=offset, seconds=second),
                "bid": bid,
                "ask": ask,
                "bid_size": 100,
                "ask_size": 100,
                "mid_price": mid,
                "spread_pct": (ask - bid) / mid * 100.0,
            }
        )
    return pd.DataFrame(rows)


def _params(**overrides) -> SimParams:
    values = dict(
        timeframe="5m",
        open_buffer_mins=5,
        overextension_pct=5.0,
        min_rvol=0.8,
        initial_stop_offset_pct=0.5,
        trailing_step_pct=0.10,
        stop_update_delay_sec=2,
    )
    values.update(overrides)
    return SimParams(**values)


def _physics(**overrides) -> SimPhysics:
    values = dict(measured_latency_ms=1000, measured_slippage_pct=0.02, stop_slippage_multiplier=1.2)
    values.update(overrides)
    return SimPhysics(**values)


def _session_bars() -> pd.DataFrame:
    specs = []
    for offset in range(5):
        specs.append((offset, 100.0, 100.2, 99.8, 100.0, 1000.0))
    for offset in range(5, 10):
        specs.append((offset, 100.0, 101.0, 99.5, 100.5, 1000.0))
    return _bars(specs)


def _session_bars_two_bins() -> pd.DataFrame:
    specs = []
    for offset in range(5):
        specs.append((offset, 100.0, 100.2, 99.8, 100.0, 1000.0))
    for offset in range(5, 10):
        specs.append((offset, 100.0, 101.0, 99.5, 100.5, 1000.0))
    for offset in range(10, 15):
        specs.append((offset, 100.0, 102.0, 99.0, 101.0, 1000.0))
    return _bars(specs)


# Prior 5m bin high is 100.20; first long entry needs an intra-candle bid cross above that level.
def _long_break_quotes(*extra: tuple[int, int, float, float]) -> pd.DataFrame:
    rows = [
        (5, 0, 100.10, 100.15),
        (5, 1, 100.25, 100.30),
        (5, 2, 100.25, 100.30),
    ]
    rows.extend(extra)
    return _quotes(rows)


# Prior 5m bin low is 99.80; first short needs an intra-candle ask cross below that level.
def _short_break_quotes(*extra: tuple[int, int, float, float]) -> pd.DataFrame:
    rows = [
        (5, 0, 99.85, 99.90),
        (5, 1, 99.75, 99.79),
        (5, 2, 99.75, 99.79),
    ]
    rows.extend(extra)
    return _quotes(rows)


def test_long_breakout_fills_ask_plus_slippage_and_stops_on_bid():
    quotes = _long_break_quotes((6, 0, 99.00, 99.10), (6, 1, 99.00, 99.10))
    trades = simulate_symbol(_session_bars(), quotes, _params(), _physics(), SETTINGS, "NVDA", DAY)
    assert len(trades) == 1
    trade = trades[0]
    assert trade.side == "long"
    assert trade.exit_reason == "stop"
    assert abs(trade.entry_price - 100.30 * 1.0002) < 1e-6
    assert abs(trade.entry_bid - 100.25) < 1e-9
    assert abs(trade.exit_price - 99.0 * (1 - 0.0002 * 1.2)) < 1e-6
    assert pd.Timestamp(trade.entry_time) == pd.Timestamp(_et(9, 35, 2))
    kinds = [event.event_type for event in trade.events]
    assert kinds[0] == "entry"
    assert "stop_set" in kinds
    assert kinds[-1] == "exit"


def test_short_breakout_fills_bid_minus_slippage():
    quotes = _short_break_quotes((6, 0, 100.10, 100.35), (6, 1, 100.10, 100.35))
    trades = simulate_symbol(_session_bars(), quotes, _params(), _physics(), SETTINGS, "NVDA", DAY)
    assert len(trades) == 1
    trade = trades[0]
    assert trade.side == "short"
    assert abs(trade.entry_price - 99.75 * (1 - 0.0002)) < 1e-6  # bid at cross tick
    assert abs(trade.exit_price - 100.35 * (1 + 0.0002 * 1.2)) < 1e-6
    assert trade.exit_reason == "stop"


def test_open_trade_closes_at_1555_with_a_pnl():
    quotes = _long_break_quotes(
        (385, 0, 100.50, 100.55),
        (385, 1, 100.60, 100.65),
        (390, 0, 101.00, 101.05),
    )
    trades = simulate_symbol(_session_bars(), quotes, _params(), _physics(), SETTINGS, "BE", DAY)
    assert len(trades) == 1
    trade = trades[0]
    assert trade.exit_reason == "session_flat_1555"
    assert trade.exit_time == _et(15, 55, 1)
    assert abs(trade.exit_price - 100.60 * (1 - 0.0002)) < 1e-6
    assert trade.pnl_usd is not None
    assert trade.pnl_pct is not None
    assert trade.entry_time < trade.exit_time


def test_failed_names_stay_in_the_ranked_walk():
    from optimizer.daily_trainer import ranked_symbols

    order = ranked_symbols(
        [
            {"symbol": "PASS", "similarity": 70, "passed": True, "status": "pass"},
            {"symbol": "FAIL", "similarity": 90, "passed": False, "status": "fail"},
            {"symbol": "NONE", "similarity": None, "passed": False, "status": "fail"},
        ]
    )
    assert order == ["FAIL", "PASS"]


def test_open_buffer_and_overextension_block_entries():
    quotes = _long_break_quotes()
    assert simulate_symbol(_session_bars(), quotes, _params(open_buffer_mins=20), _physics(), SETTINGS, "NVDA", DAY) == []
    blocked = simulate_symbol(
        _session_bars(), quotes, _params(overextension_pct=0.2), _physics(), SETTINGS, "NVDA", DAY
    )
    assert blocked == []


def test_trailing_stop_waits_for_the_update_delay():
    quotes = _quotes(
        [
            (5, 0, 100.10, 100.11),
            (5, 1, 100.25, 100.26),
            (5, 2, 100.25, 100.26),
            (5, 3, 100.55, 100.56),
            (5, 4, 100.55, 100.56),
            (5, 5, 100.55, 100.56),
        ]
    )
    trades = simulate_symbol(
        _session_bars(),
        quotes,
        _params(),
        _physics(measured_latency_ms=0),
        SETTINGS,
        "NVDA",
        DAY,
    )
    assert len(trades) == 1
    updates = [event for event in trades[0].events if event.event_type == "stop_update"]
    assert len(updates) == 1
    assert pd.Timestamp(updates[0].timestamp) == pd.Timestamp(_et(9, 35, 5))
    assert updates[0].stop_price == 100.38
    initial = [event for event in trades[0].events if event.event_type == "stop_set"][0]
    assert initial.stop_price == round(100.25 * 0.995, 2)

    slow = _quotes(
        [
            (5, 0, 100.10, 100.11),
            (5, 1, 100.25, 100.26),
            (5, 2, 100.25, 100.26),
            (5, 3, 100.55, 100.56),
            (5, 5, 100.55, 100.56),
            (5, 6, 100.55, 100.56),
        ]
    )
    replaced = simulate_symbol(_session_bars(), slow, _params(), _physics(), SETTINGS, "NVDA", DAY)
    moves = [event for event in replaced[0].events if event.event_type == "stop_update"]
    assert [pd.Timestamp(event.timestamp) for event in moves] == [pd.Timestamp(_et(9, 35, 6))]


def _lane(symbol: str, quotes, **params):
    from optimizer.simulator import SessionLane

    return SessionLane(symbol, _session_bars(), quotes, _params(**params))


def test_live_spread_cap_rejects_entries_in_the_replay():
    from optimizer.simulator import simulate_session

    cap = SETTINGS.target_dna_profile.max_spread_pct
    wide_ask = round(100.40 * (1 + 2 * cap / 100.0) + 0.01, 2)
    quotes = _quotes(
        [
            (5, 0, 100.10, 100.15),
            (5, 1, 100.25, wide_ask),
            (5, 2, 100.25, 100.30),
            (5, 3, 100.25, 100.30),
        ]
    )
    session = simulate_session([_lane("NVDA", quotes)], _physics(), SETTINGS, DAY)
    assert session.rejections["NVDA"]["spread"] == 1
    assert session.trades == []


def test_a_symbol_re_enters_after_its_stop_like_live():
    quotes = _quotes(
        [
            (5, 0, 100.10, 100.15),
            (5, 1, 100.25, 100.30),
            (5, 2, 100.25, 100.30),
            (5, 3, 99.00, 99.10),
            (5, 4, 99.00, 99.10),
            (5, 5, 100.30, 100.35),
            (5, 6, 100.35, 100.40),
            (10, 0, 100.95, 101.00),
            (10, 1, 101.05, 101.10),
            (10, 2, 101.05, 101.10),
            (10, 3, 99.00, 99.10),
            (10, 4, 99.00, 99.10),
        ]
    )
    trades = simulate_symbol(_session_bars_two_bins(), quotes, _params(), _physics(), SETTINGS, "NVDA", DAY)
    assert [trade.exit_reason for trade in trades] == ["stop", "stop"]
    assert [trade.trade_id for trade in trades] == ["NVDA-2026-12-03-1", "NVDA-2026-12-03-2"]
    assert all(float(trade.qty).is_integer() for trade in trades)


def test_one_position_and_the_daily_trade_total_span_every_symbol():
    from optimizer.simulator import SessionLane, simulate_session

    first = _long_break_quotes((5, 10, 99.00, 99.10), (5, 11, 99.00, 99.10))
    second = _quotes(
        [
            (5, 2, 100.10, 100.15),
            (5, 8, 100.25, 100.30),
            (5, 9, 100.25, 100.30),
            (10, 0, 100.95, 101.00),
            (10, 1, 101.05, 101.10),
            (10, 2, 101.05, 101.10),
        ]
    )
    session = simulate_session(
        [_lane("AAA", first), SessionLane("BBB", _session_bars_two_bins(), second, _params())],
        _physics(),
        SETTINGS,
        DAY,
    )
    assert [trade.symbol for trade in session.trades] == ["AAA", "BBB"]
    assert session.rejections["BBB"] == {"max_concurrent_positions": 1}
    assert pd.Timestamp(session.trades[1].entry_time) == pd.Timestamp(_et(9, 40, 2))

    capped = SETTINGS.model_copy(update={"max_trades_per_day": 1})
    limited = simulate_session(
        [_lane("AAA", first), SessionLane("BBB", _session_bars_two_bins(), second, _params())],
        _physics(),
        capped,
        DAY,
    )
    assert [trade.symbol for trade in limited.trades] == ["AAA"]
    assert limited.rejections["BBB"]["max_trades_per_day"] == 1


def test_size_follows_live_equity_and_margin_rules():
    import math

    from optimizer.simulator import SimAccount

    quotes = _long_break_quotes((6, 0, 99.00, 99.10), (6, 1, 99.00, 99.10))
    equity = 44_026.01
    full = SimAccount(equity=equity, margin={"NVDA": {"long": 1.0, "short": 1.0}})
    trades = simulate_symbol(_session_bars(), quotes, _params(), _physics(), SETTINGS, "NVDA", DAY, account=full)
    assert trades[0].qty == math.floor(equity * 0.98 / 1.03 / 100.30)
    looked_up = []

    def lookup(symbol):
        looked_up.append(symbol)
        return {"long": 0.3, "short": 0.3}

    marginable = SimAccount(equity=equity, lookup=lookup)
    trades = simulate_symbol(_session_bars(), quotes, _params(), _physics(), SETTINGS, "NVDA", DAY, account=marginable)
    assert trades[0].qty == math.floor(equity / 100.30)
    assert looked_up == ["NVDA"]

    four = SETTINGS.model_copy(update={"max_concurrent_positions": 4})
    split = SimAccount(equity=equity, margin={"NVDA": {"long": 1.0, "short": 1.0}})
    trades = simulate_symbol(_session_bars(), quotes, _params(), _physics(), four, "NVDA", DAY, account=split)
    assert trades[0].qty == math.floor(equity / 4 / 100.30)

    from optimizer.simulator import SessionLane, simulate_session

    short_quotes = _short_break_quotes()
    blocked = SimAccount(equity=equity, margin={"SOXS": {"long": 1.0, "short": 1.0, "shortable": False}})
    session = simulate_session([SessionLane("SOXS", _session_bars(), short_quotes, _params())], _physics(), SETTINGS, DAY, account=blocked)
    assert session.trades == []
    assert session.rejections["SOXS"] == {"not_shortable": 1}


def test_backtest_rows_record_every_stop_move(tmp_path: Path):
    quotes = _long_break_quotes((6, 0, 99.00, 99.10), (6, 1, 99.00, 99.10))
    trades = simulate_symbol(_session_bars(), quotes, _params(), _physics(), SETTINGS, "NVDA", DAY)
    conn = connect(tmp_path / "phase3.db")
    try:
        persist_backtest(conn, trades)
        row = conn.execute("SELECT mode, symbol, side FROM trades").fetchone()
        assert row["mode"] == "backtest"
        assert row["symbol"] == "NVDA"
        events = conn.execute(
            "SELECT event_type FROM trade_events WHERE trade_id = ? ORDER BY id",
            (trades[0].trade_id,),
        ).fetchall()
    finally:
        conn.close()
    assert [event["event_type"] for event in events] == ["entry", "stop_set", "exit"]


def test_analyst_uses_openrouter_model_and_falls_back(tmp_path: Path):
    env = tmp_path / ".env"
    env.write_text("OPENROUTER_API_KEY=unit-test-key\n", encoding="utf-8")
    candidates = [
        Candidate("AAA", 90.0, "aaa", backtest_score=1.0),
        Candidate("BBB", 80.0, "bbb", backtest_score=2.0),
        Candidate("CCC", 70.0, "ccc", headlines=["CCC reports earnings after the close"]),
    ]

    def ok(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer unit-test-key"
        body = json.loads(request.content)
        assert body["model"] == SETTINGS.llm_model
        payload = {
            "selected": ["BBB", "AAA", "CCC"],
            "ai_verdict": "two names",
            "reasons": {"BBB": "cleaner", "AAA": "liquid"},
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": "```json\n" + json.dumps(payload) + "\n```"}}]})

    with httpx.Client(transport=httpx.MockTransport(ok)) as client:
        result = analyze(candidates, {"trials": 3}, SETTINGS, env_path=env, log_dir=tmp_path, client=client, max_symbols=4)
    close_handlers()
    assert result.source == "openrouter"
    assert result.selected == ["BBB", "AAA"]
    assert result.ai_verdict == "two names"
    assert (tmp_path / "optimizer.log").exists()

    def fail(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "down"})

    with httpx.Client(transport=httpx.MockTransport(fail)) as client:
        fallback = analyze(candidates, {"trials": 3}, SETTINGS, env_path=env, log_dir=tmp_path, client=client)
    close_handlers()
    assert fallback.source == "quantitative"
    assert fallback.selected == ["AAA", "BBB"]
    assert "CCC" not in fallback.selected

    def missing(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": None}}]})

    with httpx.Client(transport=httpx.MockTransport(missing)) as client:
        blank = analyze(candidates, {"trials": 3}, SETTINGS, env_path=env, log_dir=tmp_path, client=client)
    close_handlers()
    assert blank.source == "quantitative"
    assert blank.selected == ["AAA", "BBB"]
    assert blank.ai_verdict == "model text was missing"
    assert blank.reasons == {"AAA": "model text was missing", "BBB": "model text was missing"}
    assert "openrouter model text missing" in (tmp_path / "optimizer.log").read_text(encoding="utf-8")

    def listed(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "[{\"symbol\": \"AAA\"}]"}}]})

    with httpx.Client(transport=httpx.MockTransport(listed)) as client:
        array = analyze(candidates, {"trials": 3}, SETTINGS, env_path=env, log_dir=tmp_path, client=client)
    close_handlers()
    assert array.source == "quantitative"
    assert array.selected == ["AAA", "BBB"]


def test_event_risk_is_removed_and_bounds_are_flagged():
    disabled = SETTINGS.model_copy(update={"llm_enabled": False})
    risky = [Candidate("AAA", 99.0, "aaa", headlines=["FDA decision due Friday"])]
    empty = analyze(risky, {}, disabled)
    assert empty.selected == []
    edge = {
        "open_buffer_mins": 5,
        "overextension_pct": 1.5,
        "min_rvol": 0.8,
        "initial_stop_offset_pct": 0.15,
        "trailing_step_pct": 0.10,
        "stop_update_delay_sec": 2,
    }
    assert params_look_overfit(edge, SETTINGS)
    assert not params_look_overfit(
        {
            "open_buffer_mins": 12,
            "overextension_pct": 3.0,
            "min_rvol": 1.4,
            "initial_stop_offset_pct": 0.3,
            "trailing_step_pct": 0.2,
            "stop_update_delay_sec": 6,
        },
        SETTINGS,
    )


def test_objective_score_uses_best_day_and_penalizes_no_trades():
    from types import SimpleNamespace

    from optimizer.daily_trainer import OBJECTIVE_NO_TRADE_SCORE, _objective_score

    assert _objective_score([]) == OBJECTIVE_NO_TRADE_SCORE
    assert _objective_score(
        [SimpleNamespace(day=DAY, entry_price=None, qty=100.0, pnl_usd=1.0)]
    ) == OBJECTIVE_NO_TRADE_SCORE
    trades = [
        SimpleNamespace(day=date(2026, 12, 1), entry_price=100.0, qty=100.0, pnl_usd=20.0),
        SimpleNamespace(day=date(2026, 12, 2), entry_price=100.0, qty=100.0, pnl_usd=80.0),
    ]
    assert _objective_score(trades) == pytest.approx(0.8)


def test_optimize_picks_trial_with_highest_best_day(monkeypatch):
    from optimizer import daily_trainer as dt
    from optimizer.simulator import SessionLane, SimParams, SimSession, SimTrade

    day = DAY
    empty_pair = (pd.DataFrame(), pd.DataFrame())
    settings = SETTINGS

    monkeypatch.setattr(dt, "_load_pairs", lambda *args, **kwargs: {("AAA", day): empty_pair})

    def lanes(loaded, session_day, kept, candidates):
        symbol, params = candidates[0]
        return [SessionLane(symbol, empty_pair[0], empty_pair[1], params)]

    monkeypatch.setattr(dt, "_session_lanes", lanes)

    trail_options = [0.1, 0.6, 1.1]

    def suggest(trial, settings):
        tsp = float(trial.suggest_categorical("trailing_step_pct", trail_options))
        return SimParams(
            timeframe="5m",
            open_buffer_mins=int(settings.open_buffer_mins),
            overextension_pct=5.0,
            min_rvol=0.1,
            initial_stop_offset_pct=0.5,
            trailing_step_pct=tsp,
            stop_update_delay_sec=2,
        )

    monkeypatch.setattr(dt, "_suggest", suggest)

    best_by_step = {0.1: 0.4, 0.6: 1.1, 1.1: 0.55}

    def simulate(session_lanes, physics, sim_settings, session_day, account=None, on_pulse=None):
        step = round(session_lanes[0].params.trailing_step_pct, 2)
        pct = best_by_step[step]
        notional = 100.0 * 100.0
        trade = SimTrade(
            trade_id="AAA-1",
            symbol="AAA",
            day=session_day,
            side="long",
            entry_time=_et(10, 0),
            entry_price=100.0,
            entry_bid=100.0,
            entry_ask=100.0,
            exit_time=_et(11, 0),
            exit_price=100.0,
            qty=100.0,
            pnl_usd=notional * pct / 100.0,
            pnl_pct=pct,
        )
        return SimSession(trades=[trade], rejections={})

    monkeypatch.setattr(dt, "simulate_session", simulate)

    params, score = dt._optimize(
        Path("/tmp/unused"),
        {"AAA": {day}},
        ["AAA"],
        [day],
        settings,
        trials=3,
    )
    assert score == pytest.approx(1.1)
    assert params["trailing_step_pct"] == pytest.approx(0.6)
    assert params["optimizer_objective"] == dt.OPTIMIZER_OBJECTIVE
    assert params["trial_best_day_pct"] == pytest.approx(1.1)


def test_sim_params_from_mapping_ignores_optimizer_metadata():
    from optimizer.simulator import SimParams, sim_params_from_mapping

    raw = {
        "timeframe": "5m",
        "open_buffer_mins": 5,
        "overextension_pct": 2.0,
        "min_rvol": 1.1,
        "initial_stop_offset_pct": 0.3,
        "trailing_step_pct": 0.2,
        "stop_update_delay_sec": 5,
        "optimizer_objective": "best_day_pct",
        "trial_best_day_pct": 0.8,
        "walk_rank": 1,
    }
    params = sim_params_from_mapping(raw)
    assert isinstance(params, SimParams)
    assert params.timeframe == "5m"


def test_session_lanes_accepts_kept_params_with_optimizer_metadata(monkeypatch, tmp_path: Path):
    from datetime import date

    import pandas as pd

    from optimizer import daily_trainer as dt
    from optimizer.simulator import SimSession

    day = date(2026, 12, 3)
    bars = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-12-03 09:30", periods=3, freq="min", tz="America/New_York"),
            "open": [10.0, 10.0, 10.0],
            "high": [10.5, 10.5, 10.5],
            "low": [9.5, 9.5, 9.5],
            "close": [10.0, 10.0, 10.0],
            "volume": [1000, 1000, 1000],
        }
    )
    quotes = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-12-03 09:30", periods=3, freq="min", tz="America/New_York"),
            "bid": [9.99, 9.99, 9.99],
            "ask": [10.01, 10.01, 10.01],
        }
    )
    loaded = {("AAA", day): (bars, quotes), ("BBB", day): (bars, quotes)}
    kept_meta = {
        "timeframe": "5m",
        "open_buffer_mins": 5,
        "overextension_pct": 2.0,
        "min_rvol": 1.0,
        "initial_stop_offset_pct": 0.3,
        "trailing_step_pct": 0.2,
        "stop_update_delay_sec": 5,
        "optimizer_objective": "best_day_pct",
    }
    monkeypatch.setattr(dt, "simulate_session", lambda *_a, **_k: SimSession([], {}))
    lanes = dt._session_lanes(
        loaded,
        day,
        [("AAA", kept_meta)],
        [("BBB", kept_meta)],
    )
    assert lanes is not None
    assert len(lanes) == 2


def test_keep_rule_uses_the_best_day_not_the_pooled_replay():
    from datetime import date
    from types import SimpleNamespace

    from optimizer.daily_trainer import _best_day_pct, _notional_pct, clears_traded_pnl, walk_reason

    trades = [
        SimpleNamespace(day=date(2026, 12, 1), entry_price=100.0, qty=100.0, pnl_usd=20.0),
        SimpleNamespace(day=date(2026, 12, 2), entry_price=100.0, qty=10.0, pnl_usd=8.0),
    ]
    pooled = _notional_pct(trades)
    best = _best_day_pct(trades)
    assert pooled < 0.5
    assert best == pytest.approx(0.8)
    floor = 0.5
    assert clears_traded_pnl(best, floor)
    assert not clears_traded_pnl(pooled, floor)
    assert walk_reason(True, best, floor) == "Kept: best day was 0.80% of entry notional, at least 0.50%."
    mixed = [
        SimpleNamespace(day=date(2026, 12, 3), entry_price=100.0, qty=10.0, pnl_usd=15.0),
        SimpleNamespace(day=date(2026, 12, 3), entry_price=100.0, qty=10.0, pnl_usd=-7.0),
    ]
    assert _best_day_pct(mixed) == pytest.approx(0.4)
    assert walk_reason(False, 0.44, floor) == "Dropped: best day was 0.44% of entry notional, under 0.50%."
    assert walk_reason(False, None, floor) == (
        "Dropped: no closed trade, so the best day was not at least 0.50% of entry notional."
    )
    assert _best_day_pct([]) is None


def test_walk_keeps_going_until_enough_names_clear():
    seen: list[str] = []

    def evaluate(symbol: str) -> dict:
        seen.append(symbol)
        pnl = {"A": 0.1, "B": 0.8, "C": None, "D": 0.5, "E": 9.0}[symbol]
        return {"pct": pnl, "pnl_usd": pnl, "params": {"timeframe": "5m"}}

    kept, walk = walk_candidates(["A", "B", "C", "D", "E"], 2, evaluate, 0.5)
    assert kept == ["B", "D"]
    assert [step["symbol"] for step in walk] == ["A", "B", "C", "D"]
    assert [step["kept"] for step in walk] == [False, True, False, True]
    assert seen == ["A", "B", "C", "D"]


def test_walk_does_not_stop_after_the_first_four_names():
    seen: list[str] = []

    def evaluate(symbol: str) -> dict:
        seen.append(symbol)
        pnl = 0.8 if symbol in {"E", "F"} else 0.1
        return {"pct": pnl, "pnl_usd": pnl, "params": {"timeframe": "5m"}}

    kept, walk = walk_candidates(["A", "B", "C", "D", "E", "F"], 4, evaluate, 0.5)
    assert kept == ["E", "F"]
    assert [step["symbol"] for step in walk] == ["A", "B", "C", "D", "E", "F"]
    assert seen == ["A", "B", "C", "D", "E", "F"]


def test_unreached_note_says_why_the_walk_stopped():
    from optimizer.daily_trainer import annotate_pick_rows

    rows = [
        {"symbol": "A", "similarity": 90},
        {"symbol": "B", "similarity": 80},
        {"symbol": "C", "similarity": 70},
        {"symbol": "D", "similarity": None},
    ]
    walk = [
        {"symbol": "A", "kept": True, "reason": "Kept: best profit was 0.80% of entry notional, at least 0.5%", "pnl_pct": 0.8},
        {"symbol": "B", "kept": False, "reason": "Dropped: best profit was 0.10% of entry notional, under 0.5%.", "pnl_pct": 0.1},
    ]
    annotate_pick_rows(rows, walk, ["A", "B", "C", "E"], 4, 0.5)
    assert rows[0]["walk_note"].startswith("Kept:")
    assert rows[0]["selected"] is True
    assert rows[1]["walk_note"].startswith("Dropped:")
    assert rows[1]["selected"] is False
    assert rows[2]["walk_note"] == "Not reached. 4 names were already kept."
    assert rows[3]["walk_note"] == "Not reached. The ranked list ended before this name."
    short = [
        {"symbol": "A", "similarity": 90},
        {"symbol": "Z", "similarity": 10},
    ]
    annotate_pick_rows(short, walk[:1], ["A"], 4, 0.5)
    assert short[1]["walk_note"] == "Not reached. The ranked list ended before this name."


def test_missing_model_text_still_saves_the_watchlist(tmp_path: Path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("OPENROUTER_API_KEY=unit-test-key\n", encoding="utf-8")

    def missing(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "  "}}]})

    def walk(order, _limit, _evaluate, _floor):
        symbol = order[0]
        return [symbol], [{"symbol": symbol, "kept": True, "rank": 1, "pnl_pct": 1.0, "params": {"timeframe": "5m"}}]

    monkeypatch.setattr("optimizer.daily_trainer.walk_candidates", walk)
    cache = tmp_path / "cache"
    _write_symbol(cache, "AAA", adr_high=104.0)
    with httpx.Client(transport=httpx.MockTransport(missing)) as client:
        def analyst(candidates, optuna_metrics, settings, log_dir=None):
            return analyze(
                candidates,
                optuna_metrics,
                settings,
                env_path=env,
                log_dir=log_dir,
                client=client,
            )

        result = run_trainer(
            debug=True,
            cache_dir=cache,
            db_path=tmp_path / "trainer.db",
            log_dir=tmp_path / "logs",
            trials=1,
            analyst=analyst,
            settings_path=_trainer_settings(tmp_path),
        )
    close_handlers()
    assert result.symbols == ["AAA"]
    conn = connect(tmp_path / "trainer.db")
    try:
        row = conn.execute(
            "SELECT ai_verdict, selection_reason_json FROM daily_watchlist WHERE symbol = 'AAA'"
        ).fetchone()
    finally:
        conn.close()
    assert row["ai_verdict"] == "model text was missing"
    assert json.loads(row["selection_reason_json"])["text"] == "model text was missing"


def test_debug_trainer_uses_a_tiny_cached_search(tmp_path: Path):
    cache = tmp_path / "cache"
    _write_symbol(cache, "AAA", adr_high=104.0)
    _write_symbol(cache, "BBB", adr_high=108.0)
    result = run_trainer(
        debug=True,
        cache_dir=cache,
        db_path=tmp_path / "trainer.db",
        log_dir=tmp_path / "logs",
        trials=2,
        analyst=_fake_analyst,
        settings_path=_trainer_settings(tmp_path),
    )
    close_handlers()
    assert DEBUG_TRIALS == 3
    assert result.trials == 2
    assert result.days == 1
    assert {step["symbol"] for step in result.walk} == {"AAA", "BBB"}
    assert result.symbols == [step["symbol"] for step in result.walk if step["kept"]]
    conn = connect(tmp_path / "trainer.db")
    try:
        rows = conn.execute(
            "SELECT date, symbol, allocated_capital, ai_verdict, selection_reason_json FROM daily_watchlist ORDER BY date, symbol"
        ).fetchall()
        trades = conn.execute("SELECT mode, params_snapshot_json FROM trades").fetchall()
    finally:
        conn.close()
    by_date: dict[str, list[str]] = {}
    for row in rows:
        by_date.setdefault(row["date"], []).append(row["symbol"])
    if result.symbols:
        assert by_date
        for symbols in by_date.values():
            assert symbols == sorted(result.symbols)
    else:
        assert rows == []
    if rows:
        assert rows[0]["allocated_capital"] == 100_000.0
        assert rows[0]["ai_verdict"] == "cached rank"
        reason = json.loads(rows[0]["selection_reason_json"])
        assert reason["source"] == "quantitative"
    assert trades
    assert {row["mode"] for row in trades} == {"backtest"}
    assert all(json.loads(row["params_snapshot_json"]).get("walk_rank") for row in trades)


def test_watchlist_drops_names_the_walk_did_not_keep(tmp_path: Path):
    from optimizer.ai_analyst import AnalystResult
    from optimizer.daily_trainer import _save_watchlist

    db = tmp_path / "watch.db"
    conn = connect(db)
    conn.execute(
        """
        INSERT INTO daily_watchlist (
            date, symbol, similarity_score, backtest_score, ai_verdict,
            allocated_capital, selection_reason_json, optimized_params_json
        ) VALUES ('2026-12-06', 'DROPPED', 1, 0, 'old', 1, '{}', '{}'),
                 ('2026-12-06', 'BE', 1, 0, 'old', 1, '{}', '{}')
        """
    )
    conn.close()
    hit = ScreenHit("BE", 80.0, "score", _row_metrics("BE"))
    review = AnalystResult(["BE"], "kept", {"BE": "cleared 0.5%"}, "quantitative", 0.0)
    _save_watchlist(
        db,
        date(2026, 12, 6),
        ["BE"],
        [hit],
        {"BE": 1.2},
        {"timeframe": "5m"},
        review,
        SETTINGS,
    )
    conn = connect(db)
    try:
        symbols = [row["symbol"] for row in conn.execute("SELECT symbol FROM daily_watchlist ORDER BY symbol")]
    finally:
        conn.close()
    assert symbols == ["BE"]
    _save_watchlist(db, date(2026, 12, 6), [], [], {}, {}, None, SETTINGS)
    conn = connect(db)
    try:
        left = conn.execute("SELECT COUNT(*) AS n FROM daily_watchlist").fetchone()["n"]
    finally:
        conn.close()
    assert left == 1


def _row_metrics(symbol: str):
    from data_engine.metrics import SymbolWindowMetrics

    return SymbolWindowMetrics(symbol, 4.0, 0.4, 1_000_000_000, 0.02, 90, 110, 100)


def test_debug_trainer_screens_the_multi_day_dna_window(tmp_path: Path):
    """The latest session can miss a multi-day dollar-volume floor. The screen uses the window."""
    cache = tmp_path / "cache"
    _write_volume_day(cache, "BE", date(2026, 12, 2), 400_000.0)
    _write_volume_day(cache, "BE", date(2026, 12, 3), 100_000.0)
    result = run_trainer(
        debug=True,
        cache_dir=cache,
        db_path=tmp_path / "trainer.db",
        log_dir=tmp_path / "logs",
        trials=1,
        analyst=_fake_analyst,
        settings_path=_trainer_settings(tmp_path),
    )
    close_handlers()
    assert result.days == 1
    assert result.trials == 1
    assert [step["symbol"] for step in result.walk] == ["BE"]
    assert result.symbols == (["BE"] if result.walk[0]["kept"] else [])


def _write_volume_day(cache: Path, symbol: str, day: date, bar_volume: float) -> None:
    folder = cache / symbol
    folder.mkdir(parents=True, exist_ok=True)
    bars = []
    quotes = []
    for offset in range(30):
        bars.append(
            {
                "timestamp": datetime(day.year, day.month, day.day, 9, 30, tzinfo=ET) + timedelta(minutes=offset),
                "open": 100.0,
                "high": 104.0 if offset == 0 else 100.2,
                "low": 99.8,
                "close": 100.0,
                "volume": bar_volume,
                "vwap": 100.0,
            }
        )
        quotes.append(
            {
                "timestamp": datetime(day.year, day.month, day.day, 9, 30, tzinfo=ET) + timedelta(minutes=offset),
                "bid": 100.00,
                "ask": 100.02,
                "bid_size": 100,
                "ask_size": 100,
                "mid_price": 100.01,
                "spread_pct": 0.02,
            }
        )
    pd.DataFrame(bars).to_parquet(folder / f"{day.isoformat()}_bars.parquet")
    pd.DataFrame(quotes).to_parquet(folder / f"{day.isoformat()}_quotes_1s.parquet")


def _fake_analyst(candidates, optuna_metrics, settings, log_dir=None):
    from optimizer.ai_analyst import AnalystResult

    selected = [row.symbol for row in sorted(candidates, key=lambda row: -row.similarity_score)]
    selected = selected[: settings.max_daily_stocks]
    return AnalystResult(selected, "cached rank", {symbol: "score" for symbol in selected}, "quantitative", 0.0)


def _write_symbol(cache: Path, symbol: str, adr_high: float) -> None:
    folder = cache / symbol
    folder.mkdir(parents=True)
    bars = []
    quotes = []
    volumes: list[float] = []
    for offset in range(30):
        if offset < 5:
            high, low = 100.2, 99.8
        elif offset < 10:
            high, low = 101.0, 99.5
        else:
            high, low = 102.0, 99.0
        close = 100.0
        if offset < 3:
            volume = 1_000.0
        else:
            volume = float(pd.Series(volumes).median() * 3.0)
        volumes.append(volume)
        bars.append((offset, 100.0, high, low, close, volume * 20_000.0))
        if offset == 5:
            quotes.extend(
                [
                    (offset, 0, 100.10, 100.15),
                    (offset, 1, 100.25, 100.30),
                    (offset, 2, 100.25, 100.30),
                    (offset, 3, 99.00, 99.10),
                    (offset, 4, 99.00, 99.10),
                ]
            )
        elif offset < 6:
            quotes.append((offset, 0, 100.00, 100.02))
        else:
            quotes.append((offset, 0, 100.50, 100.52))
    _bars(bars).to_parquet(folder / f"{DAY.isoformat()}_bars.parquet")
    _quotes(quotes).to_parquet(folder / f"{DAY.isoformat()}_quotes_1s.parquet")


def test_premarket_restarts_the_engine_only_after_the_watchlist_is_saved():
    root = Path(__file__).resolve().parents[1]
    service = (root / "deploy" / "trading-premarket.service").read_text(encoding="utf-8")
    timer = (root / "deploy" / "trading-premarket.timer").read_text(encoding="utf-8")
    posts = [line.split("=", 1)[1] for line in service.splitlines() if line.startswith("ExecStartPost=")]
    assert "Type=oneshot" in service.splitlines()
    assert "ExecStart=/root/trading_bot_v2/.venv/bin/python -m optimizer.daily_trainer" in service.splitlines()
    assert posts == ["/usr/bin/systemctl restart trading-engine.service"]
    assert "ExecStartPost=" not in timer
    assert "OnCalendar=Mon..Fri *-*-* 08:45:00 America/New_York" in timer.splitlines()
    monday = datetime(2026, 12, 7, 8, 45, tzinfo=ZoneInfo("America/New_York"))
    israel = monday.astimezone(ZoneInfo("Asia/Jerusalem"))
    assert israel.strftime("%Y-%m-%d %H:%M") == "2026-12-07 15:45"
