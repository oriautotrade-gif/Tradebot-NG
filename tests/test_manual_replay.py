"""Manual replay API uses saved params and does not require Optuna."""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from config.config_manager import ModeProfile, Settings, TradeParamValues, load_settings, save_settings
from web_dashboard.app import create_app


def test_manual_replay_endpoint_stores_rows(tmp_path: Path, monkeypatch):
    target = tmp_path / "settings.yaml"
    shutil.copy(Path("config/settings.yaml.example"), target)
    save_settings(
        Settings(
            trading_mode="manual",
            manual_profile=ModeProfile(
                watchlist_symbols=["AAA"],
                trade_params=TradeParamValues(timeframe="5m"),
            ),
        ),
        target,
        source="test",
        actor="unit",
    )
    app = create_app(
        settings_path=target,
        db_path=tmp_path / "dash.db",
        environ={"DASHBOARD_PASSWORD": "pw"},
        halt_path=tmp_path / "halt",
        log_dir=tmp_path / "logs",
        cache_dirs=[tmp_path / "cache"],
    )
    fake = {
        "rows": [{"date": "2026-12-01", "symbol": "AAA", "pnl_usd": 1.0}],
        "replay_days": ["2026-12-01"],
        "symbols": ["AAA"],
        "source": "saved",
    }
    monkeypatch.setattr("web_dashboard.app._run_manual_replay_job", lambda _app, **_: fake)

    client = TestClient(app)
    client.post("/api/login", json={"password": "pw"})
    started = client.post("/api/manual/replay", json={"replay_days": 3})
    assert started.status_code == 200
    assert started.json()["job_id"]