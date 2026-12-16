"""Live monitor and trades/today short TTL caches avoid stacked slow polls."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from datetime import datetime
from zoneinfo import ZoneInfo

from config.config_manager import load_settings
from web_dashboard.app import _live_monitor_payload, _trades_today_payload, create_app


def _app(tmp_path: Path):
    target = tmp_path / "settings.yaml"
    shutil.copy(Path("config/settings.yaml.example"), target)
    return create_app(
        settings_path=target,
        db_path=tmp_path / "dash.db",
        environ={"DASHBOARD_PASSWORD": "pw"},
        halt_path=tmp_path / "halt",
        log_dir=tmp_path / "logs",
    )


def test_live_monitor_payload_returns_cached_object_within_ttl(tmp_path: Path):
    app = _app(tmp_path)
    cached = {"feed_ok": True, "symbols": [], "watchlist": ["X"]}
    app.state.live_monitor_cache = (cached, time.monotonic())
    assert _live_monitor_payload(app) is cached


def test_trades_today_payload_returns_cached_object_within_ttl(tmp_path: Path):
    app = _app(tmp_path)
    settings = load_settings(app.state.settings_path)
    day = datetime.now(ZoneInfo(settings.trading_hours.timezone)).date().isoformat()
    cached = {"day": day, "rows": [], "open_rows": []}
    app.state.trades_today_cache = (cached, day, time.monotonic())
    assert _trades_today_payload(app) is cached