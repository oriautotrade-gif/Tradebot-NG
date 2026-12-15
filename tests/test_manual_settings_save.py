"""Manual profile and watchlist must persist through dashboard save + reload."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from config.config_manager import (
    ModeProfile,
    TradeParamValues,
    load_settings,
    save_settings,
    settings_changelog_path,
)
from config.config_manager import Settings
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


def test_dashboard_save_accepts_editing_profile_meta(tmp_path: Path):
    client = _client(tmp_path)
    path = tmp_path / "settings.yaml"
    body = load_settings(path).model_dump()
    body["trading_mode"] = "manual"
    body["manual_profile"] = ModeProfile(
        watchlist_symbols=["NVDA", "AMD"],
        trade_params=TradeParamValues(timeframe="3m", trailing_step_pct=0.15),
        max_daily_stocks=4,
    ).model_dump()
    response = client.post("/api/settings", json={**body, "editing_profile": "manual"})
    assert response.status_code == 200, response.text
    reloaded = load_settings(path)
    assert reloaded.manual_profile.watchlist_symbols == ["NVDA", "AMD"]
    assert reloaded.manual_profile.trade_params.timeframe == "3m"
    log = settings_changelog_path(path).read_text(encoding="utf-8")
    assert "dashboard" in log
    assert "watchlist_symbols" in log or "manual_profile" in log


def test_manual_watchlist_survives_get_after_save(tmp_path: Path):
    client = _client(tmp_path)
    path = tmp_path / "settings.yaml"
    save_settings(
        Settings(
            trading_mode="manual",
            manual_profile=ModeProfile(
                watchlist_symbols=["TSLA"],
                trade_params=TradeParamValues(timeframe="5m"),
            ),
        ),
        path,
        source="test",
        actor="unit",
    )
    payload = client.get("/api/settings").json()
    assert payload["manual_profile"]["watchlist_symbols"] == ["TSLA"]

    body = payload
    body["manual_profile"]["watchlist_symbols"] = ["TSLA", "META"]
    body["manual_profile"]["trade_params"]["trailing_step_pct"] = 0.22
    assert client.post("/api/settings", json={**body, "editing_profile": "manual"}).status_code == 200

    again = client.get("/api/settings").json()
    assert again["manual_profile"]["watchlist_symbols"] == ["TSLA", "META"]
    assert again["manual_profile"]["trade_params"]["trailing_step_pct"] == 0.22
    disk = load_settings(path)
    assert disk.manual_profile.watchlist_symbols == ["TSLA", "META"]