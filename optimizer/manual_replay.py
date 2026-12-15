"""Replay manual watchlist symbols with fixed parameters — no picker or Optuna."""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path

from config.config_manager import Settings, finalize_settings
from config.mode_profiles import manual_params_for_symbol
from data_engine.downloader import DataDownloader, PREFETCH_SYMBOL_TIMEOUT_SEC
from optimizer.daily_trainer import (
    _cached_days,
    _notional_pct,
    _replay_symbol_days,
    _resolve_cache,
    _sim_account,
)
from optimizer.simulator import SimParams, sim_params_from_mapping
from utils.logger import emit_log

TAPE_RETRIES = 2


def _params_dict_for_symbol(settings: Settings, symbol: str, overrides: dict | None) -> dict:
    sym = str(symbol).upper()
    base = manual_params_for_symbol(settings, sym)
    if overrides and sym in overrides:
        return {**base, **dict(overrides[sym])}
    return base


def _replay_sessions(engine: DataDownloader, replay_days: int) -> list[date]:
    return [session.day for session in engine.recent_sessions(replay_days)]


def _ensure_tape_for_manual_replay(
    engine: DataDownloader,
    symbols: list[str],
    days: list[date],
    *,
    log_dir: Path | None,
    on_progress=None,
) -> dict[tuple[str, str], dict[str, object]]:
    """Download missing bars and 1s SIP quotes; record per symbol/day status."""
    status: dict[tuple[str, str], dict[str, object]] = {}
    total = len(symbols) * len(days)
    finished = 0

    def tick(symbol: str, day: date, **extra: object) -> None:
        if on_progress is None:
            return
        on_progress(
            phase="download",
            symbol=symbol,
            day=day.isoformat(),
            finished=finished,
            total=total,
            **extra,
        )

    for symbol in symbols:
        name = symbol.upper()
        symbol_started = time.perf_counter()
        for day in days:
            iso = day.isoformat()
            key = (name, iso)
            had_bars = day in engine.cached_dates(name, "bars")
            had_quotes = day in engine.cached_dates(name, "quotes_1s")
            if had_bars and had_quotes:
                status[key] = {
                    "tape_status": "cached",
                    "tape_detail": "Minute bars and 1s SIP quotes already in cache.",
                    "ready": True,
                }
                finished += 1
                tick(name, day)
                continue

            last_error = ""
            if time.perf_counter() - symbol_started > PREFETCH_SYMBOL_TIMEOUT_SEC:
                last_error = f"Alpaca prefetch stopped: exceeded {PREFETCH_SYMBOL_TIMEOUT_SEC}s cap for {name}."
                emit_log(
                    "optimizer",
                    "ERROR",
                    "manual replay prefetch time cap",
                    symbol=name,
                    context={"day": iso, "cap_sec": PREFETCH_SYMBOL_TIMEOUT_SEC},
                    log_dir=log_dir,
                )
            else:
                for attempt in range(TAPE_RETRIES + 1):
                    try:
                        report = engine.ensure_symbol_day(name, day)
                        fetched = [f"{s}:{d.isoformat()}" for s, d in report.fetched]
                        cached = [f"{s}:{d.isoformat()}" for s, d in report.cached]
                        emit_log(
                            "optimizer",
                            "INFO",
                            "manual replay prefetch day",
                            symbol=name,
                            context={
                                "day": iso,
                                "fetched": fetched,
                                "cached": cached,
                                "attempt": attempt + 1,
                            },
                            log_dir=log_dir,
                        )
                        last_error = ""
                        break
                    except Exception as exc:
                        last_error = f"{type(exc).__name__}: {exc}"
                        emit_log(
                            "optimizer",
                            "ERROR",
                            "manual replay prefetch failed",
                            symbol=name,
                            context={"day": iso, "attempt": attempt + 1, "error": last_error},
                            log_dir=log_dir,
                        )
                        if attempt < TAPE_RETRIES:
                            time.sleep(engine.retry_sleep)

            has_bars = day in engine.cached_dates(name, "bars")
            has_quotes = day in engine.cached_dates(name, "quotes_1s")
            if has_bars and has_quotes:
                if had_bars and had_quotes:
                    tape_status = "cached"
                    detail = "Minute bars and 1s SIP quotes already in cache."
                else:
                    tape_status = "downloaded"
                    detail = "Downloaded minute bars and 1s SIP quotes from Alpaca."
                    if last_error:
                        detail += f" (Recovered after: {last_error})"
                status[key] = {"tape_status": tape_status, "tape_detail": detail, "ready": True}
            else:
                missing = []
                if not has_bars:
                    missing.append("minute bars")
                if not has_quotes:
                    missing.append("1s quotes")
                detail = last_error or f"Alpaca returned no {' and '.join(missing)} for {name} on {iso}."
                status[key] = {
                    "tape_status": "failed",
                    "tape_detail": detail,
                    "ready": False,
                }
            finished += 1
            tick(name, day)

    return status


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
    cache.mkdir(parents=True, exist_ok=True)

    def quote_chunk(sym: str, day: date, chunk: int, chunks: int) -> None:
        if on_progress is None:
            return
        on_progress(
            phase="download",
            symbol=sym,
            day=day.isoformat(),
            quote_chunk=chunk,
            quote_chunks=chunks,
        )

    engine = DataDownloader(cache_dir=cache, log_dir=log_dir, on_quote_chunk=quote_chunk)
    days = _replay_sessions(engine, replay_days)
    tape_by_day = _ensure_tape_for_manual_replay(
        engine,
        symbols,
        days,
        log_dir=log_dir,
        on_progress=on_progress,
    )
    catalog = _cached_days(cache)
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
        params = sim_params_from_mapping(params_by_symbol[symbol])
        sim_days: list[date] = []
        for day in days:
            iso = day.isoformat()
            tape = tape_by_day.get((symbol, iso), {})
            if not tape.get("ready"):
                rows.append(
                    _result_row(
                        symbol,
                        iso,
                        params,
                        0.0,
                        None,
                        0,
                        f"Simulation skipped — {tape.get('tape_detail', 'tape unavailable')}",
                        False,
                        source_label,
                        str(tape.get("tape_status") or "failed"),
                        str(tape.get("tape_detail") or ""),
                    )
                )
            else:
                sim_days.append(day)

        if not sim_days:
            continue

        peers = [(name, params_by_symbol[name]) for name in kept_order if name != symbol]
        closed, outcomes = _replay_symbol_days(
            cache,
            catalog,
            symbol,
            sim_days,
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
        for day in sim_days:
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

        for day in sim_days:
            iso = day.isoformat()
            trades = by_day.get(iso, [])
            outcome = next((item for item in outcomes if item.get("day") == iso), {})
            pnl_usd = round(sum(float(t.pnl_usd) for t in trades), 2) if trades else 0.0
            pnl_pct = _notional_pct(trades) if trades else None
            sim_reason = str(outcome.get("detail") or outcome.get("status") or "")
            tape = tape_by_day.get((symbol, iso), {})
            rows.append(
                _result_row(
                    symbol,
                    iso,
                    params,
                    pnl_usd,
                    pnl_pct,
                    len(trades),
                    sim_reason,
                    iso == best_day,
                    source_label,
                    str(tape.get("tape_status") or "ready"),
                    str(tape.get("tape_detail") or ""),
                )
            )

    rows.sort(key=lambda row: (row["date"], row["symbol"]))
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
        "tape_status": {f"{sym}:{day}": tape_by_day.get((sym, day), {}) for sym in symbols for day in [d.isoformat() for d in days]},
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
    tape_status: str = "",
    tape_detail: str = "",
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
        "tape_status": tape_status,
        "tape_detail": tape_detail,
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