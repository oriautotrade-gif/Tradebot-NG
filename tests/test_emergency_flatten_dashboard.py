"""Emergency stop flattens via Alpaca client even when dashboard broker is unset."""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from web_dashboard import app as dashboard_app
from web_dashboard.app import create_app


class _StubBroker:
    def __init__(self) -> None:
        self.flatten_calls = 0

    def get_all_positions(self):
        return [SimpleNamespace(symbol="NBIS", qty="-500", current_price=85.5)]

    def get_clock(self):
        return SimpleNamespace(is_open=True)

    def get_order_by_id(self, _oid):
        return SimpleNamespace(status="filled", filled_avg_price=85.5)

    def get_orders(self, filter=None):  # noqa: A002
        return []

    def submit_order(self, _req):
        return SimpleNamespace(id="exit-1", status="filled")

    def cancel_order_by_id(self, _oid):
        return None


def test_emergency_stop_without_injected_broker_flattens(monkeypatch, tmp_path: Path):
    target = tmp_path / "settings.yaml"
    shutil.copy(Path("config/settings.yaml.example"), target)
    stub = _StubBroker()

    def _fake_connect(_settings, _environ):
        return stub, True, tmp_path / "logs"

    monkeypatch.setattr("live_trader.engine.connect_broker", _fake_connect)

    app = create_app(
        settings_path=target,
        db_path=tmp_path / "dash.db",
        environ={"DASHBOARD_PASSWORD": "pw"},
        halt_path=tmp_path / "halt",
        broker=None,
        log_dir=tmp_path / "logs",
    )
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "pw"}).status_code == 200
    body = client.post("/api/emergency-stop").json()
    assert body["halted"] is True
    assert body["closed"] == 1
    assert (tmp_path / "halt").exists()
    assert body["results"][0]["symbol"] == "NBIS"


def test_emergency_resume_clears_halt(tmp_path: Path):
    target = tmp_path / "settings.yaml"
    shutil.copy(Path("config/settings.yaml.example"), target)
    halt = tmp_path / "halt"
    halt.write_text("1\n", encoding="utf-8")
    app = create_app(
        settings_path=target,
        db_path=tmp_path / "dash.db",
        environ={"DASHBOARD_PASSWORD": "pw"},
        halt_path=halt,
        broker=None,
        log_dir=tmp_path / "logs",
    )
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "pw"}).status_code == 200
    body = client.post("/api/emergency-resume").json()
    assert body["resumed"] is True
    assert not halt.exists()