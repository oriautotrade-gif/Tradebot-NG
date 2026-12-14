"""Normalize stored optimizer params against live settings bounds."""

from __future__ import annotations

from config.config_manager import Settings


def allowed_timeframes(settings: Settings) -> list[str]:
    opts = list(settings.optimizer_bounds.timeframe_options or [])
    return opts if opts else ["5m"]


def normalize_timeframe(requested: str | None, settings: Settings) -> tuple[str, str | None, str | None]:
    """Return (effective timeframe, stored value, adjustment note)."""
    allowed = allowed_timeframes(settings)
    raw = str(requested or "").strip() or allowed[0]
    if raw in allowed:
        return raw, raw, None
    fallback = allowed[0]
    note = f"Stored timeframe {raw!r} is outside selected options {allowed}; using {fallback} for live levels."
    return fallback, raw, note


def normalize_params_dict(payload: dict, settings: Settings) -> tuple[dict, dict]:
    """Return params with normalized timeframe and a small meta dict for the UI."""
    data = dict(payload)
    effective, stored, note = normalize_timeframe(data.get("timeframe"), settings)
    data["timeframe"] = effective
    meta = {
        "timeframe": effective,
        "timeframe_stored": stored,
        "timeframe_adjusted": stored != effective,
        "timeframe_note": note,
    }
    return data, meta