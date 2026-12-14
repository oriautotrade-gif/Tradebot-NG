"""Settings must survive saves, restarts, and trainer runs."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from config.config_manager import (
    Settings,
    backup_settings_file,
    load_settings,
    restore_settings_from_latest_backup,
    save_settings,
    settings_backup_dir,
    settings_changelog_path,
    update_settings,
)


def test_single_timeframe_option_round_trip(tmp_path: Path):
    path = tmp_path / "settings.yaml"
    save_settings(Settings(), path, source="test", actor="unit")
    updated = update_settings(
        path,
        {"optimizer_bounds": {"timeframe_options": ["5m"]}},
        source="test",
        actor="unit",
    )
    assert updated.optimizer_bounds.timeframe_options == ["5m"]
    reloaded = load_settings(path)
    assert reloaded.optimizer_bounds.timeframe_options == ["5m"]


def test_optimizer_trials_sixty_round_trip(tmp_path: Path):
    path = tmp_path / "settings.yaml"
    save_settings(Settings(optimizer_trials=12), path, source="test", actor="unit")
    update_settings(path, {"optimizer_trials": 60}, source="dashboard", actor="user")
    assert load_settings(path).optimizer_trials == 60
    log = settings_changelog_path(path).read_text(encoding="utf-8")
    assert "dashboard" in log
    assert "optimizer_trials" in log


def test_trainer_run_does_not_write_settings(tmp_path: Path, monkeypatch):
    path = tmp_path / "settings.yaml"
    save_settings(Settings(optimizer_trials=60), path, source="test", actor="unit")
    calls: list[str] = []

    def track_save(*_args, **kwargs):
        calls.append(str(kwargs.get("source") or "save"))

    monkeypatch.setattr("config.config_manager.save_settings", track_save)
    monkeypatch.setattr(
        "optimizer.daily_trainer.load_settings",
        lambda *_a, **_k: load_settings(path),
    )
    monkeypatch.setattr("optimizer.daily_trainer._cached_days", lambda _c: {})
    with pytest.raises(RuntimeError, match="no cached"):
        from optimizer.daily_trainer import run_trainer

        run_trainer(debug=True, cache_dir=tmp_path / "cache", settings_path=path, log_dir=tmp_path / "logs")
    assert calls == []


def test_dashboard_session_survives_app_rebuild(tmp_path: Path):
    from fastapi.testclient import TestClient

    from web_dashboard.app import _session_valid, create_app

    path = tmp_path / "settings.yaml"
    save_settings(Settings(), path, source="test", actor="unit")
    env = {"DASHBOARD_PASSWORD": "unit-test-pass"}
    first = create_app(settings_path=path, environ=env)
    client = TestClient(first)
    login = client.post("/api/login", json={"password": "unit-test-pass"})
    assert login.status_code == 200
    cookie = login.cookies.get("dashboard_session")
    second = create_app(settings_path=path, environ=env)
    assert cookie
    assert _session_valid(second, cookie) is True


def test_dna_calibrator_cannot_change_user_owned_settings(tmp_path: Path):
    from data_engine.dna_calibrator import calibrate
    from config.config_manager import TargetDnaProfile

    path = tmp_path / "settings.yaml"
    save_settings(
        Settings(reference_symbols=["AAA"], simulation_days_per_stock=4, optimizer_trials=40),
        path,
        source="dashboard",
        actor="user",
    )

    class FakeEngine:
        def recent_sessions(self, count):
            from datetime import date

            return [type("S", (), {"day": date(2026, 12, 2)})()]

        def ensure(self, symbols, window):
            return None

        def load_bars(self, symbol, day):
            import pandas as pd

            return pd.DataFrame(
                {
                    "timestamp": pd.date_range("2026-12-02 09:30", periods=5, freq="min", tz="America/New_York"),
                    "open": [10.0] * 5,
                    "high": [10.5] * 5,
                    "low": [9.5] * 5,
                    "close": [10.0] * 5,
                    "volume": [1000] * 5,
                }
            )

        def load_quotes(self, symbol, day):
            import pandas as pd

            return pd.DataFrame(
                {
                    "timestamp": pd.date_range("2026-12-02 09:30", periods=5, freq="min", tz="America/New_York"),
                    "bid": [9.99] * 5,
                    "ask": [10.01] * 5,
                }
            )

    profile = TargetDnaProfile(
        calibrated_at="2026-12-14T00:00:00+00:00",
        calibrated_from_symbols=["BBB"],
        target_adr_pct=5.0,
        target_intraday_5m_atr_pct=0.5,
        min_dollar_volume=1_000_000,
        max_spread_pct=0.05,
        min_stock_price=10.0,
        max_stock_price=100.0,
    )
    from data_engine import dna_calibrator

    dna_calibrator._write_profile(path, load_settings(path), profile)
    loaded = load_settings(path)
    assert loaded.reference_symbols == ["AAA"]
    assert loaded.simulation_days_per_stock == 4
    assert loaded.optimizer_trials == 40
    assert loaded.target_dna_profile.calibrated_from_symbols == ["BBB"]


def test_learning_calibrator_only_updates_physics(tmp_path: Path):
    path = tmp_path / "settings.yaml"
    save_settings(
        Settings(simulation_days_per_stock=4, optimizer_trials=22),
        path,
        source="dashboard",
        actor="user",
    )
    before = load_settings(path)
    updated = before.model_copy(
        update={
            "simulator_physics": before.simulator_physics.model_copy(
                update={"measured_slippage_pct": 0.03}
            ),
            "simulation_days_per_stock": 99,
        }
    )
    from config.config_manager import _enforce_write_scope

    enforced = _enforce_write_scope(before, updated, "learning_calibrator")
    assert enforced.simulator_physics.measured_slippage_pct == 0.03
    assert enforced.simulation_days_per_stock == 4


def test_dashboard_save_creates_timestamped_backup(tmp_path: Path):
    path = tmp_path / "settings.yaml"
    save_settings(Settings(optimizer_trials=12), path, source="dashboard", actor="user")
    before = list(settings_backup_dir(path).glob("settings-*.yaml"))
    update_settings(path, {"optimizer_trials": 24}, source="dashboard", actor="user")
    after = list(settings_backup_dir(path).glob("settings-*.yaml"))
    assert len(after) == len(before) + 1
    assert load_settings(path).optimizer_trials == 24


def test_restore_settings_from_latest_backup(tmp_path: Path):
    path = tmp_path / "settings.yaml"
    save_settings(Settings(reference_symbols=["ZZZ"]), path, source="dashboard", actor="user")
    backup_settings_file(path)
    path.unlink()
    name = restore_settings_from_latest_backup(path)
    assert name is not None
    assert load_settings(path).reference_symbols == ["ZZZ"]


def test_dashboard_partial_bounds_patch_keeps_trials(tmp_path: Path):
    from fastapi.testclient import TestClient

    from web_dashboard.app import create_app

    path = tmp_path / "settings.yaml"
    save_settings(Settings(optimizer_trials=60), path, source="test", actor="unit")
    app = create_app(settings_path=path, environ={"DASHBOARD_PASSWORD": "pw"})
    client = TestClient(app)
    client.post("/api/login", json={"password": "pw"})
    response = client.post(
        "/api/settings",
        json={"optimizer_bounds": {"timeframe_options": ["5m"]}},
    )
    assert response.status_code == 200
    loaded = load_settings(path)
    assert loaded.optimizer_trials == 60
    assert loaded.optimizer_bounds.timeframe_options == ["5m"]