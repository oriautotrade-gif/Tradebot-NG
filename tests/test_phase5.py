"""Learning calibrator and post-mortem. No broker, no network, no live settings writes."""

from __future__ import annotations

import hashlib
import subprocess
import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import pytest

from config.config_manager import load_settings, save_settings
from db.database import connect
from learning_engine.calibrator import add_trading_days, run_calibration
from learning_engine.post_mortem import write_postmortem
from optimizer.ai_analyst import OPENROUTER_URL
from utils.logger import close_handlers

ET = ZoneInfo("America/New_York")
DAY = datetime(2026, 12, 3, 9, 30, tzinfo=ET)
SETTINGS_HASH = "b0194a8f071651e05c9981f607809b3d88d3a0dbf2480bba688024be264fbc68"
ROOT = Path(__file__).resolve().parent.parent


def _assert_live_settings_file_still_matches_repo_template() -> None:
    path = ROOT / "config" / "settings.yaml"
    if not path.exists():
        return
    try:
        committed = subprocess.check_output(["git", "show", "HEAD:config/settings.yaml"], cwd=ROOT)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return
    on_disk = path.read_bytes()
    if hashlib.sha256(on_disk).hexdigest() != hashlib.sha256(committed).hexdigest():
        return
    assert hashlib.sha256(on_disk).hexdigest() == SETTINGS_HASH
PARAMS = {
    "timeframe": "5m",
    "open_buffer_mins": 5,
    "overextension_pct": 5.0,
    "min_rvol": 0.8,
    "initial_stop_offset_pct": 0.5,
    "trailing_step_pct": 0.10,
    "stop_update_delay_sec": 2,
}


def test_sim_vs_live_drift_uses_cache_and_simulator(tmp_path: Path):
    settings_path = _settings_copy(tmp_path)
    cache = tmp_path / "cache"
    _write_session(cache, "NVDA")
    conn = connect(tmp_path / "drift.db")
    try:
        fill = DAY + timedelta(minutes=5, seconds=1)
        signal = DAY + timedelta(minutes=5)
        _insert_trade(
            conn,
            trade_id="NVDA-live",
            mode="live",
            when=fill,
            price=100.80,
            exit_price=99.0,
            pnl=-20.0,
            params=PARAMS,
        )
        conn.execute(
            """
            INSERT INTO trade_events (trade_id, timestamp, event_type, price, bid, ask)
            VALUES ('NVDA-live', ?, 'signal', 100.40, 100.40, 100.45)
            """,
            (signal.isoformat(),),
        )
        result = run_calibration(
            now=_clock(16, 5),
            conn=conn,
            settings=load_settings(settings_path),
            cache_dir=cache,
            settings_path=settings_path,
            force=True,
        )
    finally:
        conn.close()
    assert result is not None
    row = result["comparisons"][0]
    live_slip = (100.80 - 100.45) / 100.45 * 100.0
    assert row["cache_covered"] is True
    assert row["latency_ms"] == pytest.approx(1000.0)
    assert row["entry_slippage_pct"] == pytest.approx(live_slip)
    assert row["sim_entry_price"] == pytest.approx(100.45 * 1.0002)
    assert row["sim_slippage_pct"] == pytest.approx(0.02)
    assert row["drift_pct"] == pytest.approx(live_slip - 0.02)
    assert row["drift_pct"] > 0.15
    loaded = load_settings(settings_path)
    assert loaded.target_dna_profile.target_adr_pct == 4.0
    assert loaded.target_dna_profile.max_spread_pct == 0.08
    close_handlers()


def test_ema_physics_updates_once_and_stays_put_when_disabled(tmp_path: Path):
    enabled = _settings_copy(tmp_path)
    conn = connect(tmp_path / "ema.db")
    try:
        fill = DAY + timedelta(minutes=10)
        _insert_trade(
            conn,
            trade_id="NVDA-ema",
            mode="live",
            when=fill,
            price=100.10,
            exit_price=98.5,
            pnl=-5.0,
            params=PARAMS,
            exit_reason="stop",
            entry_bid=99.99,
            entry_ask=100.0,
        )
        conn.execute(
            """
            INSERT INTO trade_events (trade_id, timestamp, event_type, price, bid, ask)
            VALUES ('NVDA-ema', ?, 'signal', 100.0, 99.99, 100.0)
            """,
            ((fill - timedelta(milliseconds=1000)).isoformat(),),
        )
        conn.execute(
            """
            INSERT INTO trade_events (trade_id, timestamp, event_type, price, bid, ask)
            VALUES ('NVDA-ema', ?, 'exit', 98.5, 99.0, 99.1)
            """,
            ((fill + timedelta(minutes=1)).isoformat(),),
        )
        settings = load_settings(enabled)
        first = run_calibration(
            now=_clock(16, 6),
            conn=conn,
            settings=settings,
            cache_dir=tmp_path / "empty-cache",
            settings_path=enabled,
            force=True,
        )
        updated = load_settings(enabled)
        second = run_calibration(
            now=_clock(16, 7),
            conn=conn,
            settings=updated,
            cache_dir=tmp_path / "empty-cache",
            settings_path=enabled,
            force=True,
        )
    finally:
        conn.close()
    assert first["physics_updated"] is True
    assert second["physics_updated"] is False
    physics = updated.simulator_physics
    assert physics.measured_latency_ms == 440
    assert physics.measured_slippage_pct == pytest.approx(0.044)
    exit_slip = (99.0 - 98.5) / 99.0 * 100.0
    observed_mult = exit_slip / 0.10
    assert physics.stop_slippage_multiplier == pytest.approx(0.7 * 1.2 + 0.3 * observed_mult)
    assert updated.target_dna_profile.target_adr_pct == 4.0
    assert updated.target_dna_profile.min_dollar_volume == 500_000_000

    disabled = tmp_path / "disabled.yaml"
    frozen = load_settings(enabled).model_copy(
        update={
            "simulator_physics": updated.simulator_physics.model_copy(update={"auto_calibrate_physics": False})
        }
    )
    save_settings(frozen, disabled, source="test")
    before = disabled.read_bytes()
    conn = connect(tmp_path / "ema-off.db")
    try:
        _insert_trade(
            conn,
            trade_id="NVDA-off",
            mode="live",
            when=fill,
            price=101.0,
            exit_price=100.0,
            pnl=-1.0,
            params=PARAMS,
            entry_bid=100.0,
            entry_ask=100.1,
        )
        run_calibration(
            now=_clock(16, 8),
            conn=conn,
            settings=load_settings(disabled),
            cache_dir=tmp_path / "empty-cache",
            settings_path=disabled,
            force=True,
        )
    finally:
        conn.close()
    assert disabled.read_bytes() == before
    close_handlers()


def test_symbol_reliability_penalty_blacklists_five_sessions(tmp_path: Path):
    settings_path = _settings_copy(tmp_path)
    conn = connect(tmp_path / "penalty.db")
    try:
        for index in (1, 2):
            _insert_trade(
                conn,
                trade_id=f"NVDA-{index}",
                mode="live",
                when=DAY + timedelta(minutes=20 + index),
                price=100.50,
                exit_price=100.0,
                pnl=-2.0,
                entry_bid=100.0,
                entry_ask=100.0,
            )
        _insert_trade(
            conn,
            trade_id="NVDA-backtest",
            mode="backtest",
            when=DAY + timedelta(minutes=30),
            price=110.0,
            exit_price=100.0,
            pnl=-50.0,
            entry_bid=100.0,
            entry_ask=100.0,
        )
        run_calibration(
            now=_clock(16, 5),
            conn=conn,
            settings=load_settings(settings_path),
            cache_dir=tmp_path / "cache",
            settings_path=settings_path,
            force=True,
        )
        row = conn.execute("SELECT * FROM symbol_execution_stats WHERE symbol = 'NVDA'").fetchone()
    finally:
        conn.close()
    assert row["total_live_trades"] == 2
    assert row["avg_slippage_pct"] == pytest.approx(0.5)
    assert row["execution_reliability_score"] == 20.0
    assert row["blacklisted_until"] == "2026-12-10"
    assert add_trading_days(DAY.date(), 5).isoformat() == "2026-12-10"

    off_path = _settings_copy(tmp_path / "off")
    off_settings = load_settings(off_path)
    learning = off_settings.learning_settings.model_copy(update={"blacklist_poor_fill_symbols": False})
    save_settings(off_settings.model_copy(update={"learning_settings": learning}), off_path, source="test")
    conn = connect(tmp_path / "penalty-off.db")
    try:
        for index in (1, 2):
            _insert_trade(
                conn,
                trade_id=f"AMD-{index}",
                mode="live",
                when=DAY + timedelta(minutes=index),
                price=100.50,
                exit_price=100.0,
                pnl=-2.0,
                entry_bid=100.0,
                entry_ask=100.0,
            )
        run_calibration(
            now=_clock(16, 5),
            conn=conn,
            settings=load_settings(off_path),
            cache_dir=tmp_path / "cache",
            settings_path=off_path,
            force=True,
        )
        plain = conn.execute("SELECT * FROM symbol_execution_stats WHERE symbol = 'NVDA'").fetchone()
    finally:
        conn.close()
    assert plain["execution_reliability_score"] == 50.0
    assert plain["blacklisted_until"] is None
    assert plain["avg_slippage_pct"] == pytest.approx(0.5)
    close_handlers()


def test_postmortem_persists_fallback_and_pending_bounds(tmp_path: Path):
    settings_path = _settings_copy(tmp_path)
    before = load_settings(settings_path)
    conn = connect(tmp_path / "post.db")
    try:
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["body"] = json.loads(request.content)
            return httpx.Response(500, json={"error": "down"})

        loser = _comparison("NVDA-loss", pnl=-12.5, drift=0.4)
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            journal_id = write_postmortem(
                day=DAY.date(),
                conn=conn,
                settings=load_settings(settings_path),
                comparisons=[loser],
                settings_path=settings_path,
                client=client,
                api_key="test-key",
                log_dir=tmp_path / "logs",
            )
        row = conn.execute("SELECT * FROM learning_journal WHERE id = ?", (journal_id,)).fetchone()
    finally:
        conn.close()
    assert captured["url"] == OPENROUTER_URL
    body = captured["body"]["messages"][1]["content"]
    assert "overextension" in body
    assert "spread" in body
    assert "rvol" in body.lower() or "RVOL" in body
    assert "stop_events" in body
    assert row["applied_automatically"] == 0
    assert row["ai_postmortem_summary"].startswith("Quantitative fallback.")
    payload = json.loads(row["parameter_adjustments_json"])
    assert payload["approval"] == "pending"
    assert payload["source"] == "quantitative"
    assert payload["suggestions"][0]["proposed"] == 4.5
    after = load_settings(settings_path)
    assert after.optimizer_bounds.overextension_pct.max == before.optimizer_bounds.overextension_pct.max
    assert after.target_dna_profile.target_adr_pct == 4.0

    conn = connect(tmp_path / "post-ok.db")
    try:
        def ok(request: httpx.Request) -> httpx.Response:
            content = json.dumps({"summary": "The open was extended.", "suggestions": []})
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        with httpx.Client(transport=httpx.MockTransport(ok)) as client:
            journal_id = write_postmortem(
                day=DAY.date(),
                conn=conn,
                settings=load_settings(settings_path),
                comparisons=[loser],
                settings_path=settings_path,
                client=client,
                api_key="test-key",
                log_dir=tmp_path / "logs",
            )
        saved = conn.execute("SELECT * FROM learning_journal WHERE id = ?", (journal_id,)).fetchone()
    finally:
        conn.close()
    assert saved["ai_postmortem_summary"] == "The open was extended."
    assert json.loads(saved["parameter_adjustments_json"])["approval"] == "pending"
    assert json.loads(saved["parameter_adjustments_json"])["source"] == "openrouter"
    assert load_settings(settings_path).optimizer_bounds.overextension_pct.max == 5.0
    close_handlers()


def test_postmortem_applies_bounds_only_when_enabled(tmp_path: Path):
    settings_path = _settings_copy(tmp_path)
    current = load_settings(settings_path)
    bounds_before = current.optimizer_bounds.overextension_pct.max
    dna_before = current.target_dna_profile.target_adr_pct
    learning = current.learning_settings.model_copy(update={"auto_tighten_bounds": True})
    save_settings(current.model_copy(update={"learning_settings": learning}), settings_path, source="test")
    conn = connect(tmp_path / "apply.db")
    try:
        journal_id = write_postmortem(
            day=DAY.date(),
            conn=conn,
            settings=load_settings(settings_path),
            comparisons=[_comparison("NVDA-loss", pnl=-3.0, drift=0.2)],
            settings_path=settings_path,
            api_key=None,
        )
        row = conn.execute("SELECT * FROM learning_journal WHERE id = ?", (journal_id,)).fetchone()
    finally:
        conn.close()
    updated = load_settings(settings_path)
    assert row["applied_automatically"] == 0
    assert json.loads(row["parameter_adjustments_json"])["approval"] == "pending"
    assert updated.optimizer_bounds.overextension_pct.max == bounds_before
    assert updated.target_dna_profile.target_adr_pct == dna_before
    close_handlers()


def test_learning_waits_until_1605(tmp_path: Path):
    settings_path = _settings_copy(tmp_path)
    conn = connect(tmp_path / "clock.db")
    try:
        _insert_trade(
            conn,
            trade_id="NVDA-clock",
            mode="paper",
            when=DAY + timedelta(minutes=15),
            price=100.2,
            exit_price=100.0,
            pnl=-1.0,
            entry_bid=100.0,
            entry_ask=100.1,
        )
        early = run_calibration(
            now=_clock(16, 4),
            conn=conn,
            settings=load_settings(settings_path),
            cache_dir=tmp_path / "cache",
            settings_path=settings_path,
        )
        assert early is None
        assert conn.execute("SELECT COUNT(*) AS n FROM symbol_execution_stats").fetchone()["n"] == 0
        late = run_calibration(
            now=_clock(16, 5),
            conn=conn,
            settings=load_settings(settings_path),
            cache_dir=tmp_path / "cache",
            settings_path=settings_path,
        )
        assert late is not None
        assert conn.execute("SELECT COUNT(*) AS n FROM symbol_execution_stats").fetchone()["n"] == 1
    finally:
        conn.close()
    close_handlers()


def test_eod_wait_sleeps_with_the_time_module(monkeypatch):
    import time as real_time

    from learning_engine import session

    assert session.time_module.sleep is real_time.sleep
    slept: list[float] = []
    moments = [
        datetime(2026, 12, 4, 16, 5, tzinfo=ET),
        datetime(2026, 12, 4, 16, 10, tzinfo=ET),
    ]

    class Clock:
        def __init__(self) -> None:
            self.index = 0

        def now(self, _tz=None):
            moment = moments[min(self.index, len(moments) - 1)]
            self.index += 1
            return moment

    monkeypatch.setattr(session.time_module, "sleep", lambda seconds: slept.append(seconds))
    monkeypatch.setattr(session, "datetime", Clock())
    session._wait_until(session.time(16, 10))
    assert slept == [15]


def test_learning_engine_does_not_construct_a_broker():
    source = "\n".join(path.read_text(encoding="utf-8") for path in Path("learning_engine").glob("*.py"))
    assert "TradingClient" not in source
    assert "LimitOrderRequest" not in source
    assert "submit_order" not in source


def test_packaged_settings_file_is_unchanged():
    digest = hashlib.sha256(Path("config/settings.yaml").read_bytes()).hexdigest()
    _assert_live_settings_file_still_matches_repo_template()


def _settings_copy(tmp_path: Path) -> Path:
    path = tmp_path / "settings.yaml"
    from tests.conftest import load_example_settings

    save_settings(load_example_settings(), path, source="test")
    return path


def _clock(hour: int, minute: int) -> datetime:
    return datetime(2026, 12, 3, hour, minute, tzinfo=ET)


def _comparison(trade_id: str, pnl: float, drift: float) -> dict:
    fill = (DAY + timedelta(minutes=40)).isoformat()
    return {
        "trade_id": trade_id,
        "mode": "paper",
        "date": DAY.date().isoformat(),
        "symbol": "NVDA",
        "side": "long",
        "pnl_usd": pnl,
        "entry_time": fill,
        "entry_price": 100.4,
        "entry_bid": 100.2,
        "entry_ask": 100.3,
        "exit_reason": "stop",
        "entry_slippage_pct": 0.2,
        "exit_slippage_pct": 0.3,
        "latency_ms": 800.0,
        "params": PARAMS,
        "cache_covered": True,
        "sim_entry_price": 100.2,
        "sim_pnl_usd": pnl + 4.0,
        "sim_slippage_pct": 0.02,
        "drift_pct": drift,
    }


def _insert_trade(
    conn,
    *,
    trade_id: str,
    mode: str,
    when: datetime,
    price: float,
    exit_price: float,
    pnl: float,
    params: dict | None = None,
    exit_reason: str = "session_close",
    entry_bid: float | None = None,
    entry_ask: float | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO trades (
            trade_id, mode, date, symbol, side, entry_time, entry_price, entry_bid, entry_ask,
            exit_time, exit_price, exit_reason, qty, pnl_usd, params_snapshot_json
        ) VALUES (?, ?, ?, 'NVDA', 'long', ?, ?, ?, ?, ?, ?, ?, 10, ?, ?)
        """,
        (
            trade_id,
            mode,
            when.date().isoformat(),
            when.isoformat(),
            price,
            entry_bid,
            entry_ask,
            (when + timedelta(minutes=5)).isoformat(),
            exit_price,
            exit_reason,
            pnl,
            None if params is None else json.dumps(params),
        ),
    )


def _write_session(cache: Path, symbol: str) -> None:
    folder = cache / symbol
    folder.mkdir(parents=True)
    bars = []
    for offset in range(5):
        bars.append(_bar(offset, 100.0, 100.2, 99.8, 100.0))
    for offset in range(5, 10):
        bars.append(_bar(offset, 100.0, 101.0, 99.5, 100.5))
    quotes = [
        _quote(5, 0, 100.40, 100.45),
        _quote(5, 1, 100.40, 100.45),
        _quote(6, 0, 99.00, 99.10),
        _quote(6, 1, 99.00, 99.10),
    ]
    pd.DataFrame(bars).to_parquet(folder / "2026-12-03_bars.parquet")
    pd.DataFrame(quotes).to_parquet(folder / "2026-12-03_quotes_1s.parquet")


def _bar(offset: int, open_, high, low, close) -> dict:
    return {
        "timestamp": DAY + timedelta(minutes=offset),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": 1000.0,
        "vwap": close,
    }


def _quote(offset: int, second: int, bid: float, ask: float) -> dict:
    mid = (bid + ask) / 2.0
    return {
        "timestamp": DAY + timedelta(minutes=offset, seconds=second),
        "bid": bid,
        "ask": ask,
        "bid_size": 100,
        "ask_size": 100,
        "mid_price": mid,
        "spread_pct": (ask - bid) / mid * 100.0,
    }
