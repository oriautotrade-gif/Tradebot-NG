"""Replay tape must exist before the optimizer walk."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from optimizer.daily_trainer import (
    _ensure_ranked_replay_tape,
    _missing_replay_days,
    run_trainer,
    walk_candidates,
)


def test_missing_replay_days_lists_gaps():
    catalog = {"ANT": {date(2026, 12, 4)}}
    days = [date(2026, 12, 4), date(2026, 12, 7)]
    assert _missing_replay_days(catalog, "ANT", days) == [date(2026, 12, 7)]


def test_prefetch_calls_ensure_per_symbol():
    engine = MagicMock()
    engine.retry_sleep = 0
    engine.session_for_day.side_effect = lambda day: MagicMock(day=day)
    engine.ensure.return_value = MagicMock(fetched=[], cached=[])
    engine.cached_dates.return_value = {date(2026, 12, 4), date(2026, 12, 7)}
    days = [date(2026, 12, 4), date(2026, 12, 7)]
    gaps = _ensure_ranked_replay_tape(engine, ["ANT", "SNDK"], days, None, None)
    assert gaps == {}
    assert engine.ensure.call_count == 2
    assert [call.args[0] for call in engine.ensure.call_args_list] == [["ANT"], ["SNDK"]]
    shared_sessions = engine.ensure.call_args_list[0].args[1]
    assert engine.ensure.call_args_list[1].args[1] is shared_sessions


def test_prefetch_records_gaps_when_quotes_stay_missing():
    engine = MagicMock()
    engine.retry_sleep = 0
    engine.session_for_day.side_effect = lambda day: MagicMock(day=day)
    engine.ensure.return_value = MagicMock(fetched=[], cached=[])
    engine.cached_dates.return_value = set()
    days = [date(2026, 12, 4)]
    gaps = _ensure_ranked_replay_tape(engine, ["ANT"], days, None, None)
    assert gaps == {"ANT": [date(2026, 12, 4)]}


def test_run_trainer_prefetches_before_walk(tmp_path: Path, monkeypatch):
    from data_engine import downloader as dl

    cache = tmp_path / "cache"
    cache.mkdir()
    db = tmp_path / "t.db"
    log = tmp_path / "logs"
    engine = MagicMock()
    engine.retry_sleep = 0
    engine.recent_sessions.return_value = [MagicMock(day=date(2026, 12, 9))]
    engine.session_for_day.side_effect = lambda day: MagicMock(day=day)
    engine.ensure.return_value = MagicMock(fetched=[], cached=[])
    engine.cached_dates.return_value = {date(2026, 12, 9)}

    monkeypatch.setattr(dl, "DataDownloader", lambda **_: engine)

    def fake_walk(order, _limit, evaluate, _floor):
        evaluate(order[0])
        return [], [{"symbol": order[0], "kept": False, "rank": 1, "pnl_pct": None, "params": {}, "trades": []}]

    monkeypatch.setattr("optimizer.daily_trainer.walk_candidates", fake_walk)
    monkeypatch.setattr(
        "optimizer.daily_trainer._cached_days",
        lambda _cache: {"ANT": {date(2026, 12, 9)}},
    )
    monkeypatch.setattr(
        "optimizer.daily_trainer._measure_window",
        lambda *_args, **_kw: [{"symbol": "ANT", "adr_pct": 1.0}],
    )
    monkeypatch.setattr(
        "optimizer.daily_trainer.assess_metrics",
        lambda measured, *_a, **_k: [
            type("Hit", (), {"symbol": "ANT", "similarity_score": 1.0, "breakdown": {}})()
        ],
    )
    monkeypatch.setattr("optimizer.daily_trainer._optimize", lambda *_a, **_k: ({}, 0.0))
    monkeypatch.setattr("optimizer.daily_trainer._closed_trades", lambda *_a, **_k: [])
    monkeypatch.setattr("optimizer.daily_trainer._persist_walk", lambda *_a, **_k: None)
    monkeypatch.setattr("optimizer.daily_trainer._save_watchlist", lambda *_a, **_k: None)

    run_trainer(
        debug=False,
        symbols=["ANT"],
        cache_dir=cache,
        db_path=db,
        log_dir=log,
        trials=1,
    )
    engine.ensure.assert_called_once()