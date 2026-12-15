"""Replay manual watchlist symbols with fixed parameters — no picker or Optuna."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from config.config_manager import Settings, finalize_settings
from config.mode_profiles import manual_params_for_symbol
from optimizer.daily_trainer import (
    _cached_days,
    _notional_pct,
    _replay_symbol_days,
    _resolve_cache,
    _sim_account,
)
from optimizer.simulator import SimParams, sim_params_from_mapping
from utils.logger import emit_log


def _params_dict_for_symbol(settings: Settings, symbol: str, overrides: dict | None) -> dict:
    sym = str(symbol).upper()
    if overrides and sym in overrides:
        return dict(overrides[sym])
    return manual_params_for_symbol(settings, sym)


def run_manual_replay(
    settings: Settings,
    *,
    symbols: list[str],
    replay_days: int,
    cache_dir: Path | None = None,
    log_dir: Path | None = None,
    params_overrides: dict[str, dict] | None = None,
    source_label: str = "saved",
    on_progress=None,
) -> dict[str, object]:
    """Run cached-session replay for manual symbols. Does not write watchlist or optimize."""
    settings = finalize_settings(settings)
    symbols = [str(s).upper() for s in symbols if str(s).strip()]
    if not symbols:
        return {"rows": [], "replay_days": [], "symbols": [], "source": source_label}
    replay_days = max(1, int(replay_days))
    cache = Path(cache_dir) if cache_dir is not None else _resolve_cache(False)
    catalog = _cached_days(cache)
    all_days = sorted({day for days_for_symbol in catalog.values() for day in days_for_symbol})
    if not all_days:
        raise RuntimeError("no cached bars and quotes")
    days = all_days[-replay_days:]
    account = _sim_account(settings, False, log_dir)
    params_by_symbol = {
        sym: _params_dict_for_symbol(settings, sym, params_overrides) for sym in symbols
    }
    kept_order = list(symbols)
    rows: list[dict] = []
    total_steps = len(symbols)
    for index, symbol in enumerate(symbols):
        if on_progress is not None:
            on_progress(
                phase="manual_replay",
                symbol=symbol,
                day="",
                finished=index,
                total=total_steps,
            )
        peers = [(name, params_by_symbol[name]) for name in kept_order if name != symbol]
        closed, outcomes = _replay_symbol_days(
            cache,
            catalog,
            symbol,
            days,
            params_by_symbol[symbol],
            settings,
            kept=peers,
            account=account,
        )
        by_day: dict[str, list] = {}
        for trade in closed:
            by_day.setdefault(trade.day.isoformat(), []).append(trade)
        best_day: str | None = None
        best_pct: float | None = None
        for day in days:
            iso = day.isoformat()
            trades = by_day.get(iso, [])
            if not trades:
                continue
            pct = _notional_pct(trades)
            if pct is None:
                continue
            if best_pct is None or pct > best_pct:
                best_pct = pct
                best_day = iso
        params = sim_params_from_mapping(params_by_symbol[symbol])
        for day in days:
            iso = day.isoformat()
            trades = by_day.get(iso, [])
            outcome = next((item for item in outcomes if item.get("day") == iso), {})
            pnl_usd = round(sum(float(t.pnl_usd) for t in trades), 2) if trades else 0.0
            pnl_pct = _notional_pct(trades) if trades else None
            reason = str(outcome.get("detail") or outcome.get("status") or "")
            rows.append(_result_row(symbol, iso, params, pnl_usd, pnl_pct, len(trades), reason, iso == best_day, source_label))
    if on_progress is not None:
        on_progress(
            phase="manual_replay",
            symbol="",
            day="",
            finished=total_steps,
            total=total_steps,
        )
    emit_log(
        "optimizer",
        "INFO",
        "manual replay finished",
        context={
            "symbols": symbols,
            "days": len(days),
            "source": source_label,
            "rows": len(rows),
        },
        log_dir=log_dir,
    )
    return {
        "rows": rows,
        "replay_days": [day.isoformat() for day in days],
        "symbols": symbols,
        "source": source_label,
    }


def _result_row(
    symbol: str,
    day: str,
    params: SimParams,
    pnl_usd: float,
    pnl_pct: float | None,
    trade_count: int,
    reason: str,
    is_best_day: bool,
    source_label: str,
) -> dict:
    return {
        "date": day,
        "symbol": symbol,
        "pnl_usd": pnl_usd,
        "pnl_pct": pnl_pct,
        "trade_count": trade_count,
        "is_best_day": is_best_day,
        "kept": None,
        "reason": reason,
        "timeframe": params.timeframe,
        "open_buffer_mins": params.open_buffer_mins,
        "overextension_pct": params.overextension_pct,
        "min_rvol": params.min_rvol,
        "initial_stop_offset_pct": params.initial_stop_offset_pct,
        "trailing_step_pct": params.trailing_step_pct,
        "stop_update_delay_sec": params.stop_update_delay_sec,
        "optimizer_objective": "",
        "trial_best_day_pct": None,
        "replay_source": source_label,
    }


def symbols_and_params_from_settings(settings: Settings) -> tuple[list[str], dict[str, dict]]:
    profile = settings.manual_profile
    symbols = list(profile.watchlist_symbols[: profile.max_daily_stocks])
    overrides = {
        str(k).upper(): v.model_dump() if hasattr(v, "model_dump") else dict(v)
        for k, v in (profile.symbol_trade_params or {}).items()
    }
    return symbols, overrides