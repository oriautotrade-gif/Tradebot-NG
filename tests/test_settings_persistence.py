"""Settings must survive saves, restarts, and trainer runs."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from config.config_manager import Settings, load_settings, save_settings, settings_changelog_path, update_settings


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