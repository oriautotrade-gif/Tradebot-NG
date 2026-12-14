"""Dashboard restart-engine endpoint (auth + injected restarter)."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from web_dashboard.app import create_app, _systemd_restart


class _AccountStub:
    def get_account(self):
        return type("A", (), {"cash": 1000.0, "equity": 2000.0, "buying_power": 500.0})()

    def get_clock(self):
        return type("C", (), {"is_open": True})()

    def get_all_positions(self):
        return [
            type("P", (), {"symbol": "NBIS", "side": type("S", (), {"value": "short"})(), "qty": "-492"})()
        ]


def _client(tmp_path: Path, *, restarter, account=None) -> TestClient:
    target = tmp_path / "settings.yaml"
    shutil.copy(Path("config/settings.yaml"), target)
    app = create_app(
        settings_path=target,
        db_path=tmp_path / "dash.db",
        environ={"DASHBOARD_PASSWORD": "pw"},
        restarter=restarter,
        halt_path=tmp_path / "halt",
        account=account,
        cache_dirs=[tmp_path / "cache"],
        log_dir=tmp_path / "logs",
    )
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "pw"}).status_code == 200
    return client


def test_restart_endpoint_requires_login(tmp_path: Path):
    target = tmp_path / "settings.yaml"
    shutil.copy(Path("config/settings.yaml"), target)
    app = create_app(
        settings_path=target,
        db_path=tmp_path / "dash.db",
        environ={"DASHBOARD_PASSWORD": "pw"},
        restarter=lambda: {"ok": True},
        halt_path=tmp_path / "halt",
    )
    client = TestClient(app)
    assert client.post("/api/engine/restart").status_code == 401


def test_restart_endpoint_calls_restarter_and_reports_open_positions(tmp_path: Path):
    calls: list[str] = []

    def restarter():
        calls.append("restart")
        return {"ok": True}

    client = _client(tmp_path, restarter=restarter, account=_AccountStub())
    body = client.post("/api/engine/restart").json()
    assert calls == ["restart"]
    assert body["ok"] is True
    assert body["open_position_count"] == 1
    assert body["open_positions"][0]["symbol"] == "NBIS"


def test_systemd_restart_surfaces_failure_without_shell():
    outcome = _systemd_restart("definitely-not-a-real-unit.service", timeout=5.0)
    assert outcome["ok"] is False
    assert outcome.get("error")