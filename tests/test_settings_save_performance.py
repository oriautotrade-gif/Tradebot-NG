"""Dashboard settings save must stay fast and defer heavy post-save work."""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from config.config_manager import load_settings
from web_dashboard.app import create_app


def _client(tmp_path: Path) -> TestClient:
    target = tmp_path / "settings.yaml"
    shutil.copy(Path("config/settings.yaml.example"), target)
    app = create_app(
        settings_path=target,
        db_path=tmp_path / "dash.db",
        environ={"DASHBOARD_PASSWORD": "pw"},
        halt_path=tmp_path / "halt",
        log_dir=tmp_path / "logs",
    )
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "pw"}).status_code == 200
    return client


def test_dashboard_save_completes_quickly_with_deferred_changelog(tmp_path: Path, monkeypatch):
    client = _client(tmp_path)
    path = tmp_path / "settings.yaml"
    body = client.get("/api/settings").json()
    body["manual_profile"]["trade_params"]["dynamic_stop_mode"] = "tiered"
    started = threading.Event()
    release = threading.Event()

    def slow_changelog(*_a, **_k):
        started.set()
        assert release.wait(timeout=5.0)

    monkeypatch.setattr("config.config_manager._append_settings_changelog", slow_changelog)

    t0 = time.perf_counter()
    response = client.post("/api/settings", json={**body, "editing_profile": "manual"})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    release.set()
    assert response.status_code == 200, response.text
    assert elapsed_ms < 2000.0, f"save took {elapsed_ms:.0f}ms"
    assert load_settings(path).manual_profile.trade_params.dynamic_stop_mode == "tiered"
    assert started.wait(timeout=2.0), "deferred changelog should run in background"