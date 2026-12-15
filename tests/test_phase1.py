"""Phase 1: config, structured logs, and the SQLite schema."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from config.config_manager import Settings, load_settings, save_settings, update_settings
from db.database import DEFAULT_DB_PATH, TABLES, connect
from utils.log_auditor import ALERT_LOG_NAME, SLOW_EXECUTION_LATENCY_MS, should_aggregate
from utils.logger import (
    DAILY_RETENTION_DAYS,
    close_handlers,
    emit_log,
    format_line,
    get_handler,
)

ROOT = Path(__file__).resolve().parent.parent

EXPECTED_COLUMNS = {
    "daily_watchlist": [
        "date",
        "symbol",
        "similarity_score",
        "backtest_score",
        "ai_verdict",
        "allocated_capital",
        "selection_reason_json",
        "optimized_params_json",
    ],
    "trades": [
        "trade_id",
        "mode",
        "date",
        "symbol",
        "side",
        "entry_time",
        "entry_price",
        "entry_bid",
        "entry_ask",
        "exit_time",
        "exit_price",
        "exit_reason",
        "qty",
        "pnl_usd",
        "pnl_pct",
        "slippage_est",
        "params_snapshot_json",
        "entry_sizing_equity",
    ],
    "trade_events": [
        "id",
        "trade_id",
        "timestamp",
        "event_type",
        "price",
        "bid",
        "ask",
        "stop_price",
        "notes",
    ],
    "daily_summary": [
        "date",
        "mode",
        "total_pnl_usd",
        "total_pnl_pct",
        "win_rate",
        "trades_count",
        "status",
    ],
    "learning_journal": [
        "id",
        "date",
        "mode",
        "trades_analyzed",
        "avg_latency_ms",
        "avg_slippage_pct",
        "sim_vs_live_pnl_diff_usd",
        "ai_postmortem_summary",
        "parameter_adjustments_json",
        "applied_automatically",
    ],
    "live_monitor_state": [
        "symbol",
        "updated_at",
        "payload_json",
    ],
    "symbol_execution_stats": [
        "symbol",
        "total_live_trades",
        "avg_slippage_pct",
        "sim_to_live_drift_pct",
        "execution_reliability_score",
        "blacklisted_until",
    ],
    "optimizer_walk_run": [
        "walk_id",
        "finished_at",
        "replay_days_json",
        "symbols_ranked",
        "symbols_walked",
        "trials",
        "settings_snapshot_json",
    ],
    "optimizer_walk_day": [
        "walk_id",
        "walk_rank",
        "symbol",
        "session_date",
        "pnl_pct",
        "pnl_usd",
        "trade_count",
        "is_best_day",
        "kept",
        "reason",
        "session_status",
        "session_detail",
        "params_json",
    ],
}


@pytest.fixture(autouse=True)
def _close_log_handlers():
    close_handlers()
    yield
    close_handlers()


def test_repo_settings_match_defaults(tmp_path: Path):
    from tests.conftest import EXAMPLE_SETTINGS_PATH

    path = tmp_path / "settings.yaml"
    shutil.copy(EXAMPLE_SETTINGS_PATH, path)
    loaded = load_settings(path)
    assert loaded == Settings()
    assert loaded.trading_environment == "paper"
    assert loaded.llm_provider == "openrouter"
    assert loaded.llm_model == "deepseek/deepseek-v4.1-flash"
    assert loaded.llm_enabled is True
    assert loaded.daily_profit_target_pct == 2.0
    assert loaded.max_daily_loss_pct == 1.5
    assert loaded.max_trade_loss_pct == 0.6
    assert loaded.max_trades_per_day == 12
    assert loaded.min_position_value_usd == 2500
    assert loaded.max_daily_stocks == 4
    assert loaded.max_concurrent_positions == 1
    assert loaded.capital_allocation_mode == "dynamic_concurrent"
    assert loaded.trading_hours.start == "09:30"
    assert loaded.trading_hours.end == "16:00"
    assert loaded.trading_hours.timezone == "America/New_York"
    assert loaded.reference_symbols == ["NVDA", "TSLA", "AMD", "META"]
    dna = loaded.target_dna_profile
    assert dna.calibrated_at is None
    assert dna.calibrated_from_symbols == []
    assert dna.target_adr_pct == 4.0
    assert dna.target_intraday_5m_atr_pct == 0.45
    assert dna.min_dollar_volume == 500_000_000
    assert dna.max_spread_pct == 0.08
    assert dna.min_stock_price == 15.0
    assert dna.max_stock_price == 1000.0
    bounds = loaded.optimizer_bounds
    assert bounds.timeframe_options == ["3m", "4m", "5m", "10m", "rolling_5m"]
    assert loaded.open_buffer_mins == 5
    assert loaded.optimizer_trials == 12
    assert loaded.min_traded_pnl_pct == 0.5
    assert loaded.fallback_fill_watchlist is False
    assert (bounds.overextension_pct.min, bounds.overextension_pct.max) == (1.5, 5.0)
    assert (bounds.min_rvol.min, bounds.min_rvol.max) == (0.8, 2.5)
    assert (bounds.initial_stop_offset_pct.min, bounds.initial_stop_offset_pct.max) == (
        0.15,
        0.60,
    )
    assert (bounds.trailing_step_pct.min, bounds.trailing_step_pct.max) == (0.10, 0.40)
    assert (bounds.stop_update_delay_sec.min, bounds.stop_update_delay_sec.max) == (2, 12)
    physics = loaded.simulator_physics
    assert physics.measured_latency_ms == 200
    assert physics.measured_slippage_pct == 0.02
    assert physics.stop_slippage_multiplier == 1.2
    assert physics.auto_calibrate_physics is True
    learning = loaded.learning_settings
    assert learning.auto_tighten_bounds is False
    assert learning.blacklist_poor_fill_symbols is True
    assert learning.max_allowed_sim_vs_live_drift_pct == 0.15


def test_legacy_open_buffer_in_bounds_migrates_to_top_level():
    loaded = Settings.model_validate(
        {
            "optimizer_bounds": {
                "open_buffer_mins": {"min": 8, "max": 20},
                "timeframe_options": ["5m"],
            }
        }
    )
    assert loaded.open_buffer_mins == 8
    assert not hasattr(loaded.optimizer_bounds, "open_buffer_mins")


def test_validation_rejects_unknown_environment_and_bad_bounds():
    with pytest.raises(ValidationError):
        Settings.model_validate({"trading_environment": "demo"})
    with pytest.raises(ValidationError):
        Settings.model_validate(
            {"optimizer_bounds": {"overextension_pct": {"min": 10.0, "max": 1.0}}}
        )
    with pytest.raises(ValidationError):
        Settings.model_validate({"capital_allocation_mode": "equal"})
    with pytest.raises(ValidationError):
        Settings.model_validate({"optimizer_bounds": {"timeframe_options": ["1m"]}})


def test_atomic_write_roundtrip_and_failed_replace_keeps_original(tmp_path, monkeypatch):
    path = tmp_path / "settings.yaml"
    save_settings(Settings(), path)
    assert load_settings(path) == Settings()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw["trading_hours"]["start"] == "09:30"
    assert raw["trading_hours"]["end"] == "16:00"

    original = path.read_bytes()
    update_settings(path, {"trading_environment": "live"}, source="test")
    assert load_settings(path).trading_environment == "live"
    update_settings(path, {"trading_environment": "paper"}, source="test")

    def boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        save_settings(Settings(trading_environment="live"), path)
    assert path.read_bytes() == original
    assert list(tmp_path.glob("*.tmp")) == []

    with pytest.raises(ValidationError):
        update_settings(path, {"trading_environment": "demo"}, source="test")
    assert path.read_bytes() == original


def test_log_line_format_and_daily_retention(tmp_path):
    line = emit_log(
        "live_trader",
        "info",
        "heartbeat",
        symbol="NVDA",
        latency_ms=120,
        context={"ok": True},
        log_dir=tmp_path,
        timestamp="2026-12-04T04:00:00.000",
    )
    assert line.split(" | ") == [
        "2026-12-04T04:00:00.000",
        "INFO",
        "live_trader",
        "NVDA",
        "120",
        "heartbeat",
        json.dumps({"ok": True}, separators=(",", ":"), sort_keys=True),
    ]
    dedicated = (tmp_path / "live_trader.log").read_text(encoding="utf-8").splitlines()
    assert dedicated == [line]
    handler = get_handler(tmp_path / "live_trader.log")
    assert handler.when == "MIDNIGHT"
    assert handler.backupCount == DAILY_RETENTION_DAYS == 30
    assert not (tmp_path / ALERT_LOG_NAME).exists()


def test_alert_aggregation_rules(tmp_path):
    assert should_aggregate("INFO", latency_ms=500) is False
    assert should_aggregate("INFO", latency_ms=SLOW_EXECUTION_LATENCY_MS + 1) is True
    assert should_aggregate("WARNING") is True
    assert should_aggregate("INFO", event_type="broker_api_rejection") is True
    assert should_aggregate("INFO", event_type="watchdog_stall") is True

    stamp = "2026-12-04T04:01:00.000"
    emit_log(
        "orders",
        "INFO",
        "accepted",
        symbol="AMD",
        latency_ms=500,
        log_dir=tmp_path,
        timestamp=stamp,
    )
    rejection = emit_log(
        "orders",
        "INFO",
        "rejected by broker",
        symbol="AMD",
        event_type="broker_api_rejection",
        log_dir=tmp_path,
        timestamp=stamp,
    )
    stall = emit_log(
        "live_trader",
        "INFO",
        "watchdog stalled",
        symbol="TSLA",
        event_type="watchdog_stall",
        log_dir=tmp_path,
        timestamp=stamp,
    )
    error = emit_log(
        "optimizer",
        "ERROR",
        "search failed",
        symbol="META",
        log_dir=tmp_path,
        timestamp=stamp,
    )
    slow = emit_log(
        "learning",
        "INFO",
        "postmortem",
        symbol="NVDA",
        latency_ms=501,
        log_dir=tmp_path,
        timestamp=stamp,
    )

    alerts = (tmp_path / ALERT_LOG_NAME).read_text(encoding="utf-8").splitlines()
    assert rejection in alerts
    assert stall in alerts
    assert error in alerts
    assert any(
        line.split(" | ")[1] == "WARNING"
        and line.split(" | ")[4] == "501"
        and line.split(" | ")[5] == "slow execution"
        for line in alerts
    )
    assert slow not in alerts
    assert not any(line.split(" | ")[5] == "accepted" for line in alerts)
    assert (tmp_path / "orders.log").read_text(encoding="utf-8").count("rejected by broker") == 1
    assert (tmp_path / "learning.log").read_text(encoding="utf-8").splitlines() == [slow]
    alert_handler = get_handler(tmp_path / ALERT_LOG_NAME)
    assert alert_handler.backupCount == 30
    assert alert_handler.when == "MIDNIGHT"


def test_format_line_keeps_seven_fields():
    line = format_line(
        timestamp="2026-12-04T00:00:00.000",
        level="CRITICAL",
        module="optimizer",
        symbol="",
        latency_ms=None,
        message="line one\nline two",
        context={},
    )
    parts = line.split(" | ")
    assert len(parts) == 7
    assert parts[3] == "-"
    assert parts[4] == "-"
    assert "\n" not in line
    assert json.loads(parts[6]) == {}


def test_schema_wal_and_mode_check(tmp_path):
    db_path = tmp_path / "trading.db"
    conn = connect(db_path)
    try:
        assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert set(TABLES) <= set(EXPECTED_COLUMNS)
        names = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert set(TABLES) <= names
        for table, columns in EXPECTED_COLUMNS.items():
            found = [row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()]
            assert found == columns
        conn.execute(
            "INSERT INTO trades (trade_id, mode, date, symbol, side) VALUES (?, ?, ?, ?, ?)",
            ("t1", "paper", "2026-12-04", "NVDA", "buy"),
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO trades (trade_id, mode, date, symbol, side) VALUES (?, ?, ?, ?, ?)",
                ("t2", "demo", "2026-12-04", "NVDA", "buy"),
            )
    finally:
        conn.close()

    reopened = sqlite3.connect(db_path)
    try:
        assert str(reopened.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
    finally:
        reopened.close()


def test_default_database_path_is_gitignored():
    assert DEFAULT_DB_PATH.name == "trading.db"
    assert DEFAULT_DB_PATH.parent.name == "db"
    for relative in ("db/trading.db", "logs/live_trader.log", ".env", ".venv/"):
        ignored = subprocess.run(
            ["git", "check-ignore", "-q", relative],
            cwd=ROOT,
            check=False,
        )
        assert ignored.returncode == 0, relative
