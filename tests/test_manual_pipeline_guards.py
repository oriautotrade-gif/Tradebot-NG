"""Automatic picker/optimizer/premarket must not run while manual mode is active."""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from config.config_manager import ModeProfile, Settings, load_settings, save_settings
from data_engine.dna_calibrator import calibrate
from data_engine.screener import pick_stocks
from learning_engine.calibrator import run_calibration
from learning_engine import session as learning_session
from optimizer.daily_trainer import run_trainer
from web_dashboard.app import create_app


def test_run_trainer_skips_manual(tmp_path: Path, monkeypatch):
    path = tmp_path / "settings.yaml"
    save_settings(Settings(trading_mode="manual"), path, source="test", actor="unit")
    monkeypatch.setattr("optimizer.daily_trainer._cached_days", lambda _c: {})
    result = run_trainer(settings_path=path, cache_dir=tmp_path / "cache", log_dir=tmp_path / "logs")
    assert result.analyst_source == "manual_mode_skipped"
    assert result.symbols == []


def test_pick_stocks_returns_empty_in_manual(tmp_path: Path):
    settings = Settings(trading_mode="manual")
    rows = pick_stocks(settings, tmp_path / "cache")
    assert rows == []


def test_calibrate_raises_in_manual(tmp_path: Path):
    path = tmp_path / "settings.yaml"
    save_settings(Settings(trading_mode="manual"), path, source="test", actor="unit")
    with pytest.raises(RuntimeError, match="manual mode"):
        calibrate(path)


def test_run_calibration_returns_none_in_manual(tmp_path: Path):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    settings = Settings(trading_mode="manual")
    out = run_calibration(
        now=datetime.now(ZoneInfo("America/New_York")),
        conn=MagicMock(),
        settings=settings,
        cache_dir=tmp_path,
        settings_path=tmp_path / "s.yaml",
        force=True,
    )
    assert out is None


def test_learning_session_skips_learn_in_manual(tmp_path: Path, monkeypatch):
    path = tmp_path / "settings.yaml"
    save_settings(Settings(trading_mode="manual"), path, source="test", actor="unit")
    monkeypatch.setattr(learning_session, "load_settings", lambda: load_settings(path))
    calls = []

    def boom(**_kwargs):
        calls.append("calibration")
        raise AssertionError("should not run")

    monkeypatch.setattr(learning_session, "run_calibration", boom)
    learning_session._learn()
    assert calls == []


def test_dashboard_blocks_optimizer_and_learning(tmp_path: Path):
    target = tmp_path / "settings.yaml"
    shutil.copy(Path("config/settings.yaml.example"), target)
    save_settings(load_settings(target).model_copy(update={"trading_mode": "manual"}), target, source="test", actor="unit")
    app = create_app(
        settings_path=target,
        db_path=tmp_path / "dash.db",
        environ={"DASHBOARD_PASSWORD": "pw"},
        halt_path=tmp_path / "halt",
        log_dir=tmp_path / "logs",
    )
    client = TestClient(app)
    client.post("/api/login", json={"password": "pw"})
    assert client.post("/api/optimizer").status_code == 400
    assert client.post("/api/learning/2026-12-01").status_code == 400
    assert client.post("/api/dna/calibrate").status_code == 400
    assert client.post("/api/apply-lesson", json={"journal_id": 1}).status_code == 400


def test_post_settings_mode_switch_does_not_start_pipeline(tmp_path: Path, monkeypatch):
    target = tmp_path / "settings.yaml"
    shutil.copy(Path("config/settings.yaml.example"), target)
    app = create_app(
        settings_path=target,
        db_path=tmp_path / "dash.db",
        environ={"DASHBOARD_PASSWORD": "pw"},
        halt_path=tmp_path / "halt",
        log_dir=tmp_path / "logs",
    )
    started: list[str] = []
    real_start = None

    def capture_start(app_, kind, fn):
        started.append(kind)
        return "job-test"

    import web_dashboard.app as dash_app

    monkeypatch.setattr(dash_app, "_start_job", capture_start)
    monkeypatch.setattr(
        "optimizer.daily_trainer.run_trainer",
        lambda **_k: (_ for _ in ()).throw(AssertionError("run_trainer must not run")),
    )
    client = TestClient(app)
    client.post("/api/login", json={"password": "pw"})
    save_settings(load_settings(target).model_copy(update={"trading_mode": "manual"}), target, source="test", actor="unit")
    resp = client.post("/api/settings", json={"trading_mode": "manual"})
    assert resp.status_code == 200
    resp2 = client.post("/api/settings", json={"trading_mode": "automatic"})
    assert resp2.status_code == 200
    assert started == []