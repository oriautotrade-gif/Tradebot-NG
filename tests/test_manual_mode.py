"""Manual vs automatic trading mode."""

from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from config.config_manager import ModeProfile, Settings, finalize_settings, load_settings, save_settings
from config.mode_profiles import manual_mode, resolve_watchlist_symbols
from live_trader.engine import load_watchlist
from db.database import connect


def test_settings_migrates_profiles_from_flat_yaml(tmp_path: Path):
    path = tmp_path / "settings.yaml"
    shutil.copy(Path("config/settings.yaml.example"), path)
    settings = load_settings(path)
    assert settings.automatic_profile.max_daily_stocks >= 1
    assert settings.manual_profile.watchlist_symbols == []
    assert settings.trading_mode == "automatic"


def test_saving_one_profile_does_not_wipe_the_other(tmp_path: Path):
    path = tmp_path / "settings.yaml"
    base = finalize_settings(
        Settings(
            automatic_profile=ModeProfile(max_daily_stocks=4, reference_symbols=["AAA"]),
            manual_profile=ModeProfile(max_daily_stocks=2, watchlist_symbols=["ZZZ"]),
        )
    )
    save_settings(base, path, source="test", actor="unit")
    loaded = load_settings(path)
    patched = loaded.model_copy(
        update={
            "manual_profile": loaded.manual_profile.model_copy(
                update={"watchlist_symbols": ["IBM", "MSFT"]}
            )
        }
    )
    save_settings(patched, path, source="test", actor="unit")
    again = load_settings(path)
    assert again.automatic_profile.reference_symbols == ["AAA"]
    assert again.manual_profile.watchlist_symbols == ["IBM", "MSFT"]


def test_load_watchlist_manual_uses_settings_symbols(tmp_path: Path):
    path = tmp_path / "settings.yaml"
    settings = Settings(
        trading_mode="manual",
        manual_profile=ModeProfile(
            max_daily_stocks=2,
            watchlist_symbols=["AAPL", "MSFT"],
        ),
    )
    save_settings(settings, path, source="test", actor="unit")
    settings = load_settings(path)
    conn = connect(tmp_path / "x.db")
    try:
        rows = load_watchlist(conn, date.today(), settings)
    finally:
        conn.close()
    assert [r["symbol"] for r in rows] == ["AAPL", "MSFT"]
    assert manual_mode(settings)
    assert resolve_watchlist_symbols(settings) == ["AAPL", "MSFT"]


def test_manual_per_symbol_params_verbatim(tmp_path: Path):
    from config.config_manager import TradeParamValues
    from config.mode_profiles import manual_trade_params_payload
    from live_trader.symbol_trader import trade_params_for_engine

    settings = Settings(
        trading_mode="manual",
        manual_profile=ModeProfile(
            watchlist_symbols=["AAA", "BBB"],
            trade_params=TradeParamValues(timeframe="10m", trailing_step_pct=0.11),
            symbol_trade_params={"BBB": TradeParamValues(timeframe="3m", trailing_step_pct=0.33)},
        ),
    )
    default = trade_params_for_engine(manual_trade_params_payload(settings, "AAA"), settings)
    assert default.timeframe == "10m"
    assert default.trailing_step_pct == 0.11
    custom = trade_params_for_engine(manual_trade_params_payload(settings, "BBB"), settings)
    assert custom.timeframe == "3m"
    assert custom.trailing_step_pct == 0.33


def test_optimizer_endpoints_blocked_in_manual_mode(tmp_path: Path):
    from web_dashboard.app import create_app

    target = tmp_path / "settings.yaml"
    shutil.copy(Path("config/settings.yaml.example"), target)
    settings = load_settings(target)
    settings = settings.model_copy(update={"trading_mode": "manual"})
    save_settings(settings, target, source="test", actor="unit")
    app = create_app(
        settings_path=target,
        db_path=tmp_path / "dash.db",
        environ={"DASHBOARD_PASSWORD": "pw"},
        restarter=lambda: {"ok": True},
        halt_path=tmp_path / "halt",
        cache_dirs=[tmp_path / "cache"],
        log_dir=tmp_path / "logs",
    )
    client = TestClient(app)
    client.post("/api/login", json={"password": "pw"})
    assert client.post("/api/optimizer").status_code == 400
    assert client.post("/api/dna/pick").status_code == 400