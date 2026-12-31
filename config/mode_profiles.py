"""Automatic vs manual trading profiles and watchlist resolution."""

from __future__ import annotations

import json
from pathlib import Path

from config.config_manager import ModeProfile, Settings
from utils.logger import emit_log

MANUAL_SKIP_MESSAGE = "skipped: manual mode"


def active_profile(settings: Settings) -> ModeProfile:
    if settings.trading_mode == "manual":
        return settings.manual_profile
    return settings.automatic_profile


def manual_mode(settings: Settings) -> bool:
    return settings.trading_mode == "manual"


def log_manual_skip(component: str, *, log_dir: Path | None = None, **context: object) -> None:
    emit_log(
        component,
        "INFO",
        MANUAL_SKIP_MESSAGE,
        context={"pipeline": component, **context},
        log_dir=log_dir,
    )


def manual_params_for_symbol(settings: Settings, symbol: str) -> dict:
    """Per-symbol or profile-default trade params as a plain dict (simulator/engine)."""
    return manual_trade_params_payload(settings, symbol)


def manual_trade_params_payload(settings: Settings, symbol: str | None = None) -> dict:
    profile = settings.manual_profile
    sym = str(symbol or "").strip().upper()
    if sym and sym in profile.symbol_trade_params:
        payload = profile.symbol_trade_params[sym].model_dump()
    else:
        payload = profile.trade_params.model_dump()
    payload["open_buffer_mins"] = int(payload.get("open_buffer_mins", profile.trade_params.open_buffer_mins))
    if str(payload.get("dynamic_stop_mode", "")).lower() == "profit_lock":
        payload.setdefault("profit_lock_arm_pct", profile.trade_params.profit_lock_arm_pct)
        payload.setdefault("profit_lock_pct", profile.trade_params.profit_lock_pct)
    return payload


def manual_trade_params_json(settings: Settings, symbol: str | None = None) -> str:
    return json.dumps(manual_trade_params_payload(settings, symbol), separators=(",", ":"))


def resolve_watchlist_symbols(settings: Settings) -> list[str]:
    """Symbols the engine and dashboard should treat as today's watchlist."""
    if manual_mode(settings):
        profile = settings.manual_profile
        return list(profile.watchlist_symbols[: profile.max_daily_stocks])
    return []