"""Automatic vs manual trading profiles and watchlist resolution."""

from __future__ import annotations

import json

from config.config_manager import ModeProfile, Settings


def active_profile(settings: Settings) -> ModeProfile:
    if settings.trading_mode == "manual":
        return settings.manual_profile
    return settings.automatic_profile


def manual_mode(settings: Settings) -> bool:
    return settings.trading_mode == "manual"


def manual_trade_params_payload(settings: Settings, symbol: str | None = None) -> dict:
    profile = settings.manual_profile
    sym = str(symbol or "").strip().upper()
    if sym and sym in profile.symbol_trade_params:
        payload = profile.symbol_trade_params[sym].model_dump()
    else:
        payload = profile.trade_params.model_dump()
    payload["open_buffer_mins"] = int(payload.get("open_buffer_mins", profile.trade_params.open_buffer_mins))
    return payload


def manual_trade_params_json(settings: Settings, symbol: str | None = None) -> str:
    return json.dumps(manual_trade_params_payload(settings, symbol), separators=(",", ":"))


def resolve_watchlist_symbols(settings: Settings) -> list[str]:
    """Symbols the engine and dashboard should treat as today's watchlist."""
    if manual_mode(settings):
        profile = settings.manual_profile
        return list(profile.watchlist_symbols[: profile.max_daily_stocks])
    return []