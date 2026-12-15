"""Screener, a small Optuna search, then the cloud analyst.

--debug stays on parquet already on disk: a handful of trials, no quote download.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import optuna
import pandas as pd
from zoneinfo import ZoneInfo

from config.config_manager import DEFAULT_SETTINGS_PATH, Settings, load_settings
from data_engine.downloader import DEFAULT_CACHE_DIR, PREFETCH_SYMBOL_TIMEOUT_SEC
from data_engine.metrics import metrics_for_symbol
from data_engine.screener import (
    ScreenHit,
    _execution_stats,
    assess_metrics,
    pick_stocks,
    rank_metrics,
    selection_payload,
)
from db.database import DEFAULT_DB_PATH, connect
from optimizer.ai_analyst import Candidate, analyze, params_look_overfit
from optimizer.run_status import mark_idle, mark_running, write_status
from optimizer.simulator import (
    SessionLane,
    SimAccount,
    SimParams,
    SimPhysics,
    persist_backtest,
    sim_params_from_mapping,
    simulate_session,
)
from utils.logger import default_log_dir, emit_log

DEBUG_TRIALS = 3
DEBUG_SYMBOLS = 2
PAPER_NOTIONAL = 100_000.0
FALLBACK_CACHE = Path("/tmp/phase2_screener_cache")
OPTIMIZER_OBJECTIVE = "best_day_pct"
OBJECTIVE_NO_TRADE_SCORE = -1_000_000.0


@dataclass
class TrainResult:
    symbols: list[str]
    runtime_sec: float
    peak_rss_mb: float
    trials: int
    days: int
    analyst_source: str
    watchlist_date: str
    walk: list[dict] = field(default_factory=list)
    session: list[dict] = field(default_factory=list)


def simulation_day_count(settings: Settings, debug: bool) -> int:
    """Sessions replayed per stock. A debug run stays on the latest day."""
    if debug:
        return 1
    return max(1, int(settings.simulation_days_per_stock))


def clears_traded_pnl(pct: float | None, floor_pct: float) -> bool:
    """True when the best day's profit clears the configured notional percent floor."""
    return pct is not None and float(pct) >= float(floor_pct)


def walk_reason(kept: bool, pct: float | None, floor_pct: float) -> str:
    """One sentence for the results table and the pick table's Selected column."""
    floor = float(floor_pct)
    if kept:
        return f"Kept: best day was {float(pct):.2f}% of entry notional, at least {floor:.2f}%."
    if pct is None:
        return f"Dropped: no closed trade, so the best day was not at least {floor:.2f}% of entry notional."
    return f"Dropped: best day was {float(pct):.2f}% of entry notional, under {floor:.2f}%."


def ranked_symbols(rows: list[dict]) -> list[str]:
    """Every scored name, including a failed gate, best similarity first."""
    scored = [row for row in rows if row.get("similarity") is not None]
    scored.sort(key=lambda row: (-float(row["similarity"]), str(row.get("symbol") or "")))
    return [str(row["symbol"]) for row in scored]


def _missing_replay_days(catalog: dict[str, set[date]], symbol: str, days: list[date]) -> list[date]:
    have = catalog.get(symbol.upper(), set())
    return [day for day in days if day not in have]


def _report_quotes(on_progress, *, finished: int, total: int, symbol: str, day: date | None = None) -> None:
    if on_progress is None:
        return
    payload = {
        "phase": "quotes",
        "finished": finished,
        "total": total,
        "symbol": symbol,
        "day": day.isoformat() if day is not None else "",
    }
    on_progress(**payload)


def _ensure_ranked_replay_tape(
    engine,
    symbols: list[str],
    replay_days: list[date],
    log_dir: Path | None,
    on_progress,
    retries: int = 2,
) -> dict[str, list[date]]:
    """Download 1s quote tape for every ranked name before the optimizer walk."""
    gaps: dict[str, list[date]] = {}
    total = len(symbols) * len(replay_days)
    done = 0
    def _quote_chunk_progress(sym: str, day: date, chunk: int, chunks: int) -> None:
        _report_quotes(
            on_progress,
            finished=done,
            total=total,
            symbol=sym,
            day=day,
        )
        write_status(
            log_dir,
            running=True,
            phase="quotes",
            symbol=sym,
            day=day.isoformat(),
            quote_chunk=chunk,
            quote_chunks=chunks,
            stock_index=done,
            stock_total=total,
        )

    engine.on_quote_chunk = _quote_chunk_progress
    for symbol in symbols:
        name = symbol.upper()
        _report_quotes(on_progress, finished=done, total=total, symbol=name)
        symbol_started = time.perf_counter()
        last_error = ""
        for day in replay_days:
            if time.perf_counter() - symbol_started > PREFETCH_SYMBOL_TIMEOUT_SEC:
                last_error = f"prefetch capped at {PREFETCH_SYMBOL_TIMEOUT_SEC}s for {name}"
                emit_log(
                    "optimizer",
                    "ERROR",
                    "replay tape prefetch time cap — skipping remaining days",
                    symbol=name,
                    context={"day": day.isoformat(), "cap_sec": PREFETCH_SYMBOL_TIMEOUT_SEC},
                    log_dir=log_dir,
                )
                for skipped in replay_days[replay_days.index(day) :]:
                    gaps.setdefault(name, []).append(skipped)
                break
            for attempt in range(retries + 1):
                try:
                    report = engine.ensure_symbol_day(name, day)
                    emit_log(
                        "optimizer",
                        "INFO",
                        "replay tape prefetch day",
                        symbol=name,
                        context={
                            "day": day.isoformat(),
                            "fetched": [f"{s}:{d.isoformat()}" for s, d in report.fetched],
                            "cached": [f"{s}:{d.isoformat()}" for s, d in report.cached],
                            "attempt": attempt + 1,
                        },
                        log_dir=log_dir,
                    )
                    last_error = ""
                    break
                except Exception as exc:
                    last_error = str(exc)
                    emit_log(
                        "optimizer",
                        "ERROR",
                        "replay tape prefetch failed",
                        symbol=name,
                        context={"day": day.isoformat(), "attempt": attempt + 1, "error": last_error},
                        log_dir=log_dir,
                    )
                    if attempt < retries:
                        time.sleep(engine.retry_sleep)
            done += 1
            _report_quotes(on_progress, finished=done, total=total, symbol=name, day=day)
            if day not in engine.cached_dates(name, "quotes_1s"):
                gaps.setdefault(name, []).append(day)
                emit_log(
                    "optimizer",
                    "ERROR",
                    "no 1s quote data after prefetch",
                    symbol=name,
                    context={"day": day.isoformat(), "alpaca_error": last_error or "empty file"},
                    log_dir=log_dir,
                )
    if gaps:
        emit_log(
            "optimizer",
            "ERROR",
            "ranked symbols missing replay tape after prefetch",
            context={sym: [d.isoformat() for d in days] for sym, days in gaps.items()},
            log_dir=log_dir,
        )
    return gaps


def _apply_fallback_fill(walk: list[dict], keepers: list[str], settings: Settings) -> None:
    if not settings.fallback_fill_watchlist:
        return
    limit = max(1, int(settings.max_daily_stocks))
    if len(keepers) >= limit:
        return
    pool = [
        step
        for step in walk
        if not step.get("kept")
        and step.get("pnl_pct") is not None
        and not step.get("skip_reason")
    ]
    pool.sort(key=lambda row: (-float(row["pnl_pct"]), str(row.get("symbol") or "")))
    for step in pool:
        if len(keepers) >= limit:
            break
        symbol = str(step["symbol"])
        if symbol in keepers:
            continue
        step["kept"] = True
        step["reason"] = (
            f"Fallback fill: best day was {float(step['pnl_pct']):.2f}% of entry notional "
            f"(below {float(settings.min_traded_pnl_pct):.2f}% keep floor)."
        )
        step["fallback_fill"] = True
        keepers.append(symbol)


def walk_candidates(symbols: list[str], limit: int, evaluate, floor_pct: float) -> tuple[list[str], list[dict]]:
    """Optimize down the similarity list until `limit` names clear the keep floor, or the list ends."""
    kept: list[str] = []
    walk: list[dict] = []
    for symbol in symbols:
        if len(kept) >= limit:
            break
        outcome = evaluate(symbol) or {}
        pct = outcome.get("pct")
        ok = clears_traded_pnl(pct, floor_pct)
        walk.append(
            {
                "symbol": symbol,
                "rank": len(walk) + 1,
                "kept": ok,
                "reason": outcome.get("skip_reason") or walk_reason(ok, pct, floor_pct),
                "pnl_pct": pct,
                "pnl_usd": outcome.get("pnl_usd"),
                "params": dict(outcome.get("params") or {}),
                "trades": list(outcome.get("trades") or []),
            }
        )
        if ok:
            kept.append(symbol)
    return kept, walk


def annotate_pick_rows(
    rows: list[dict], walk: list[dict], kept: list[str], limit: int, floor_pct: float
) -> None:
    """Mark each pick row kept, dropped, or not reached.

    Not reached is only for a name the walk did not try: either max_daily_stocks
    were already kept, or the ranked list ended before that name.
    """
    by_symbol = {str(step["symbol"]): step for step in walk}
    kept_set = {str(symbol) for symbol in kept}
    filled = len(kept_set) >= max(1, int(limit))
    for row in rows:
        symbol = str(row.get("symbol") or "")
        step = by_symbol.get(symbol)
        if step is not None:
            row["selected"] = bool(step.get("kept")) and symbol in kept_set
            row["walk_note"] = step.get("reason") or walk_reason(
                bool(step.get("kept")), step.get("pnl_pct"), floor_pct
            )
            continue
        row["selected"] = False
        if filled and row.get("similarity") is not None:
            count = int(limit)
            row["walk_note"] = (
                "Not reached. 1 name was already kept."
                if count == 1
                else f"Not reached. {count} names were already kept."
            )
        else:
            row["walk_note"] = "Not reached. The ranked list ended before this name."


def run_trainer(
    *,
    debug: bool = False,
    settings_path: Path | None = None,
    cache_dir: Path | None = None,
    db_path: Path | None = None,
    log_dir: Path | None = None,
    trials: int | None = None,
    analyst=None,
    symbols: list[str] | None = None,
    on_progress=None,
    account: SimAccount | None = None,
) -> TrainResult:
    started = time.perf_counter()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    settings = load_settings(settings_path or DEFAULT_SETTINGS_PATH)
    if settings.trading_mode == "manual":
        from config.mode_profiles import log_manual_skip

        log_manual_skip("optimizer", log_dir=log_dir, entry="run_trainer")
        day = datetime.now(ZoneInfo(settings.trading_hours.timezone)).date().isoformat()
        return TrainResult(
            symbols=[],
            watchlist_date=day,
            runtime_sec=0.0,
            peak_rss_mb=0.0,
            trials=0,
            days=0,
            analyst_source="manual_mode_skipped",
            walk=[],
        )
    cache = Path(cache_dir) if cache_dir is not None else _resolve_cache(debug)
    explicit = None if symbols is None else [symbol.upper() for symbol in symbols]
    engine = None
    if explicit is None and not debug:
        from data_engine.downloader import DataDownloader

        engine = DataDownloader(
            cache_dir=cache,
            settings_path=settings_path or DEFAULT_SETTINGS_PATH,
            log_dir=log_dir,
        )
        picked = pick_stocks(
            settings,
            cache,
            universe_loader=lambda: _most_actives(log_dir),
            downloader=engine,
            db_path=Path(db_path) if db_path is not None else DEFAULT_DB_PATH,
        )
        explicit = ranked_symbols(picked)
    elif not debug:
        from data_engine.downloader import DataDownloader

        engine = DataDownloader(
            cache_dir=cache,
            settings_path=settings_path or DEFAULT_SETTINGS_PATH,
            log_dir=log_dir,
        )
    catalog = _cached_days(cache)
    if not catalog:
        raise RuntimeError("no cached bars and quotes")
    all_days = sorted({day for days_for_symbol in catalog.values() for day in days_for_symbol})
    # DNA floors come from a multi-day median. A one-day replay still has to be
    # screened on that window, or the latest session can miss its own profile.
    screen_count = max(1, int(settings.simulation_days_per_stock))
    screen_window = all_days[-screen_count:]
    day_count = simulation_day_count(settings, debug)
    if engine is not None:
        try:
            days = [session.day for session in engine.recent_sessions(day_count)]
        except RuntimeError:
            days = all_days[-day_count:]
    else:
        days = all_days[-day_count:]
    stats_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    stats = _execution_stats(stats_path) if stats_path.exists() else {}
    measured = _measure_window(cache, catalog, screen_window, explicit)
    assessed = assess_metrics(
        measured,
        settings.target_dna_profile,
        stats,
        today=screen_window[-1],
        reference_symbols=settings.reference_symbols,
    )
    if explicit is None:
        assessed.sort(key=lambda row: (-(row.similarity_score or 0.0), row.symbol))
        order = [row.symbol for row in assessed if row.similarity_score is not None]
    else:
        order = list(explicit)
    if not order:
        raise RuntimeError("no scored symbols")
    trial_count = trials if trials is not None else (DEBUG_TRIALS if debug else int(settings.optimizer_trials))
    stock_total = len(order)

    def emit_progress(**fields) -> None:
        phase = str(fields.pop("phase", "walk") or "walk")
        payload = {
            "running": True,
            "phase": phase,
            "symbol": str(fields.get("symbol") or ""),
            "stock_total": stock_total,
            "trial_total": trial_count,
        }
        if phase == "walk":
            finished = int(fields.get("finished") or 0)
            payload["stock_index"] = finished + (1 if payload["symbol"] else 0)
            payload["finished"] = finished
        elif phase == "quotes":
            payload["stock_index"] = int(fields.get("finished") or 0)
        if fields.get("trial"):
            payload["trial"] = int(fields["trial"])
        write_status(log_dir, **payload)
        if on_progress is not None:
            on_progress(phase=phase, **fields)

    if not debug:
        mark_running(
            log_dir,
            phase="starting",
            stock_total=stock_total,
            trial_total=trial_count,
            stock_index=0,
            trial=0,
        )
    replay_gaps: dict[str, list[date]] = {}
    if engine is not None and not debug:
        replay_gaps = _ensure_ranked_replay_tape(engine, order, days, log_dir, emit_progress)
        catalog = _cached_days(cache)
    keep_floor = float(settings.min_traded_pnl_pct)
    walk_id = str(time.time_ns())
    if account is None:
        account = _sim_account(settings, debug, log_dir)

    finished = {"count": 0}
    kept_params: list[tuple[str, dict]] = []

    def evaluate(symbol: str) -> dict:
        missing = replay_gaps.get(symbol.upper())
        if missing is None:
            missing = _missing_replay_days(catalog, symbol, days)
        if missing:
            reason = f"Skipped optimizer: missing 1s quote tape for {', '.join(d.isoformat() for d in missing)}."
            emit_log(
                "optimizer",
                "ERROR",
                "walk skipped missing replay tape",
                symbol=symbol.upper(),
                context={"missing_days": [d.isoformat() for d in missing]},
                log_dir=log_dir,
            )
            finished["count"] += 1
            return {
                "pct": None,
                "pnl_usd": 0.0,
                "params": {"optimizer_objective": OPTIMIZER_OBJECTIVE},
                "trades": [],
                "skip_reason": reason,
            }
        emit_progress(symbol=symbol, day=days[0].isoformat() if days else "", finished=finished["count"])
        params, _value = _optimize(
            cache,
            catalog,
            [symbol],
            days,
            settings,
            trial_count,
            on_day=lambda day: emit_progress(
                symbol=symbol,
                day=day.isoformat(),
                finished=finished["count"],
            ),
            on_trial=lambda number: write_status(
                log_dir,
                running=True,
                phase="walk",
                symbol=symbol,
                stock_index=finished["count"] + 1,
                stock_total=stock_total,
                trial=number,
                trial_total=trial_count,
            ),
            kept=list(kept_params),
            account=account,
        )
        closed, day_outcomes = _replay_symbol_days(
            cache, catalog, symbol, days, params, settings, kept=list(kept_params), account=account
        )
        finished["count"] += 1
        emit_progress(symbol=symbol, day=days[-1].isoformat() if days else "", finished=finished["count"])
        pct = _best_day_pct(closed)
        if clears_traded_pnl(pct, keep_floor):
            kept_params.append((symbol, params))
        return {
            "pct": pct,
            "pnl_usd": sum(float(trade.pnl_usd) for trade in closed),
            "params": params,
            "trades": closed,
            "day_outcomes": day_outcomes,
        }

    keepers, walk = walk_candidates(order, settings.max_daily_stocks, evaluate, keep_floor)
    _apply_fallback_fill(walk, keepers, settings)
    _persist_walk(
        db_path,
        days,
        walk,
        walk_id,
        ranked_count=len(order),
        trials=trial_count,
        floor_pct=keep_floor,
        settings=settings,
    )
    by_symbol = {row.symbol: row for row in assessed}
    screened = [_hit(by_symbol[symbol]) for symbol in keepers if symbol in by_symbol]
    keepers = [hit.symbol for hit in screened]
    params_by_symbol = {step["symbol"]: step["params"] for step in walk if step["kept"]}
    symbol_scores = {
        step["symbol"]: float(step["pnl_pct"])
        for step in walk
        if step["kept"] and step["pnl_pct"] is not None and step["symbol"] in set(keepers)
    }
    public_walk = [{key: value for key, value in step.items() if key != "trades"} for step in walk]
    session_summary = _watchlist_session(cache, catalog, keepers, params_by_symbol, days, settings, account, log_dir)
    watch_days = _watchlist_days(settings, days[-1])
    if keepers:
        headlines = {} if debug else _headlines(keepers, log_dir)
        saved_params = params_by_symbol.get(keepers[0], {})
        overfit = params_look_overfit(saved_params, settings) if saved_params else False
        candidates = [
            Candidate(
                symbol=hit.symbol,
                similarity_score=hit.similarity_score,
                breakdown=hit.breakdown,
                reliability=_reliability(stats.get(hit.symbol)),
                backtest_score=symbol_scores.get(hit.symbol),
                headlines=headlines.get(hit.symbol, []),
            )
            for hit in screened
        ]
        review = analyst(
            candidates,
            {
                "best_value": symbol_scores.get(keepers[0], 0.0),
                "trials": trial_count,
                "params": saved_params,
                "overfit": overfit,
            },
            settings,
            log_dir=log_dir,
        ) if analyst else analyze(
            candidates,
            {
                "best_value": symbol_scores.get(keepers[0], 0.0),
                "trials": trial_count,
                "params": saved_params,
                "overfit": overfit,
            },
            settings,
            log_dir=log_dir,
        )
        for watch_day in watch_days:
            _save_watchlist(
                db_path,
                watch_day,
                keepers,
                screened,
                symbol_scores,
                saved_params,
                review,
                settings,
                params_by_symbol=params_by_symbol,
                equity=account.equity,
            )
        analyst_source = review.source
    else:
        for watch_day in watch_days:
            _carry_forward_watchlist(db_path, watch_day, log_dir)
        analyst_source = "quantitative"
    runtime = time.perf_counter() - started
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if not debug:
        mark_idle(log_dir, keepers_count=len(keepers), stock_total=stock_total, trial_total=trial_count)
    return TrainResult(
        symbols=keepers,
        runtime_sec=runtime,
        peak_rss_mb=peak_kb / 1024.0,
        trials=trial_count,
        days=len(days),
        analyst_source=analyst_source,
        watchlist_date=days[-1].isoformat(),
        walk=public_walk,
        session=session_summary,
    )


def _measure_window(cache: Path, catalog: dict[str, set[date]], window: list[date], symbols: list[str] | None):
    allowed = None if symbols is None else {symbol.upper() for symbol in symbols}
    rows = []
    for symbol, symbol_days in sorted(catalog.items()):
        if allowed is not None and symbol.upper() not in allowed:
            continue
        present = [day for day in window if day in symbol_days]
        if not present:
            continue
        try:
            bars = []
            quotes = []
            for day in present:
                bar, quote = _read_pair(cache, symbol, day)
                bars.append(bar)
                quotes.append(quote)
            rows.append(metrics_for_symbol(symbol, bars, quotes))
        except (OSError, ValueError, KeyError):
            continue
    return rows


def _hit(row) -> ScreenHit:
    reason = ",".join(row.reasons) if row.reasons else "pass"
    return ScreenHit(row.symbol, float(row.similarity_score), reason, row.metrics)


def _settings_snapshot(settings: Settings) -> dict:
    return {
        "timeframe_options": list(settings.optimizer_bounds.timeframe_options),
        "optimizer_trials": int(settings.optimizer_trials),
        "simulation_days_per_stock": int(settings.simulation_days_per_stock),
        "open_buffer_mins": int(settings.open_buffer_mins),
    }


def _format_blocked_rejections(rejections: dict[str, int]) -> str:
    if not rejections:
        return ""
    ordered = sorted(rejections.items(), key=lambda item: (-int(item[1]), item[0]))
    return ", ".join(f"{reason} ({count} min)" for reason, count in ordered[:3])


def _day_outcome_text(status: str, detail: str) -> str:
    if status == "missing_tape":
        return "No bar or quote data for this session."
    if status == "blocked":
        return "Entry blocked: " + (detail or "filters rejected signals.")
    if status == "no_signal":
        return "No entry signal: " + (detail or "price never broke prior high/low with enough volume.")
    return ""


def _replay_symbol_days(
    cache,
    catalog,
    symbol: str,
    days,
    params_dict,
    settings: Settings,
    kept=None,
    account=None,
) -> tuple[list, list[dict]]:
    """Closed trades plus one outcome row per replay day (missing tape, blocked, no signal, or closed)."""
    physics = SimPhysics.from_settings(settings)
    kept = list(kept or [])
    symbol = symbol.upper()
    sim_params = sim_params_from_mapping(params_dict)
    loaded = _load_pairs(cache, catalog, [symbol, *[name for name, _ in kept]], days)
    closed: list = []
    outcomes: list[dict] = []
    for day in days:
        lanes = _session_lanes(loaded, day, kept, [(symbol, sim_params)])
        if lanes is None:
            outcomes.append(
                {
                    "day": day.isoformat(),
                    "status": "missing_tape",
                    "detail": "Missing cached bars or quotes for this symbol and day.",
                    "trade_count": 0,
                }
            )
            continue
        session = simulate_session(lanes, physics, settings, day, account=account)
        day_closed = [
            trade for trade in session.trades if trade.symbol == symbol and trade.exit_time is not None
        ]
        closed.extend(day_closed)
        if day_closed:
            outcomes.append(
                {
                    "day": day.isoformat(),
                    "status": "closed",
                    "detail": "",
                    "trade_count": len(day_closed),
                }
            )
            continue
        rejections = session.rejections.get(symbol, {})
        if rejections:
            detail = _format_blocked_rejections(rejections)
            outcomes.append(
                {
                    "day": day.isoformat(),
                    "status": "blocked",
                    "detail": detail,
                    "trade_count": 0,
                }
            )
            continue
        outcomes.append(
            {
                "day": day.isoformat(),
                "status": "no_signal",
                "detail": "No breakout passed min relative volume on this session.",
                "trade_count": 0,
            }
        )
    return closed, outcomes


def _closed_trades(cache, catalog, symbol: str, days, params_dict, settings: Settings, kept=None, account=None):
    """The candidate's closed trades when it runs beside the names already kept, as the live engine would run them."""
    closed, _outcomes = _replay_symbol_days(
        cache, catalog, symbol, days, params_dict, settings, kept=kept, account=account
    )
    return closed


def _session_lanes(loaded, day, kept, candidates) -> list[SessionLane] | None:
    """Kept names first, in watchlist order, then the candidates. None when no candidate has that day."""
    tried = [(symbol, params) for symbol, params in candidates if (symbol, day) in loaded]
    if not tried:
        return None
    lanes = []
    for symbol, params in kept:
        pair = loaded.get((symbol, day))
        if pair is not None:
            lanes.append(
                SessionLane(symbol, pair[0], pair[1], sim_params_from_mapping(params))
            )
    for symbol, params in tried:
        pair = loaded[(symbol, day)]
        lanes.append(SessionLane(symbol, pair[0], pair[1], sim_params_from_mapping(params)))
    return lanes


def _sim_account(settings: Settings, debug: bool, log_dir: Path | None) -> SimAccount:
    """Paper equity and each name's Alpaca margin, as the engine reads them at start. Debug stays offline."""
    if debug:
        return SimAccount(equity=PAPER_NOTIONAL)
    try:
        from alpaca.trading.client import TradingClient
        from dotenv import dotenv_values

        from live_trader.engine import margin_requirement

        env = dotenv_values(Path(__file__).resolve().parent.parent / ".env")
        key = (env.get("ALPACA_PAPER_API_KEY") or "").strip()
        secret = (env.get("ALPACA_PAPER_SECRET_KEY") or "").strip()
        if not key or not secret:
            raise RuntimeError("paper keys missing")
        client = TradingClient(api_key=key, secret_key=secret, paper=True)
        equity = float(client.get_account().equity)
        if equity <= 0:
            raise RuntimeError("account equity is empty")
        def lookup(symbol: str) -> dict:
            found = dict(margin_requirement(client, symbol, log_dir) or {"long": 1.0, "short": 1.0})
            try:
                found["shortable"] = bool(client.get_asset(symbol).shortable)
            except Exception:
                found["shortable"] = True
            return found

        return SimAccount(equity=equity, lookup=lookup)
    except Exception as exc:
        emit_log(
            "optimizer",
            "WARNING",
            "paper account unavailable for sizing",
            context={"error": type(exc).__name__},
            log_dir=log_dir,
        )
        return SimAccount(
            equity=PAPER_NOTIONAL,
            lookup=lambda _symbol: {"long": 1.0, "short": 1.0},
        )


def _watchlist_session(cache, catalog, keepers, params_by_symbol, days, settings: Settings, account, log_dir) -> list[dict]:
    """Every kept name together on each replayed day, the way the engine will run the watchlist."""
    if not keepers:
        return []
    physics = SimPhysics.from_settings(settings)
    lanes_params = []
    for symbol in keepers:
        try:
            lanes_params.append((symbol, sim_params_from_mapping(params_by_symbol[symbol])))
        except (KeyError, TypeError):
            continue
    loaded = _load_pairs(cache, catalog, [symbol for symbol, _ in lanes_params], days)
    summary = []
    for day in days:
        lanes = _session_lanes(loaded, day, [], lanes_params)
        if lanes is None:
            continue
        session = simulate_session(lanes, physics, settings, day, account=account)
        row = {
            "day": day.isoformat(),
            "trades": len(session.trades),
            "pnl_usd": round(sum(float(trade.pnl_usd) for trade in session.trades), 2),
            "by_symbol": {
                symbol: {
                    "trades": sum(1 for trade in session.trades if trade.symbol == symbol),
                    "pnl_usd": round(sum(float(trade.pnl_usd) for trade in session.trades if trade.symbol == symbol), 2),
                }
                for symbol, _ in lanes_params
            },
            "rejections": session.rejections,
        }
        summary.append(row)
        emit_log("optimizer", "INFO", "watchlist session replay", context=row, log_dir=log_dir)
    return summary


def _persist_walk(
    db_path,
    days: list[date],
    walk: list[dict],
    walk_id: str,
    *,
    ranked_count: int = 0,
    symbols_walked: int | None = None,
    trials: int = 0,
    floor_pct: float = 0.5,
    skip_trade_persist: bool = False,
    settings: Settings | None = None,
) -> None:
    """Store every replayed session day per walked symbol, including days with no fills."""
    conn = connect(db_path) if db_path is not None else connect()
    finished = datetime.now(ZoneInfo("UTC")).isoformat()
    snapshot_json = json.dumps(_settings_snapshot(settings), sort_keys=True) if settings else "{}"
    try:
        conn.execute(
            """
            INSERT OR REPLACE INTO optimizer_walk_run (
                walk_id, finished_at, replay_days_json, symbols_ranked, symbols_walked, trials,
                settings_snapshot_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                walk_id,
                finished,
                json.dumps([day.isoformat() for day in days]),
                int(ranked_count or len(walk)),
                int(symbols_walked if symbols_walked is not None else len(walk)),
                int(trials),
                snapshot_json,
            ),
        )
        for step in walk:
            snapshot = dict(step["params"])
            snapshot["walk_rank"] = step["rank"]
            snapshot["kept"] = bool(step["kept"])
            snapshot["walk_id"] = walk_id
            snapshot["reason"] = step.get("reason") or ""
            params_json = json.dumps(snapshot, sort_keys=True)
            by_day: dict[date, list] = {}
            for trade in step.get("trades") or []:
                by_day.setdefault(trade.day, []).append(trade)
            day_pcts: dict[date, float | None] = {}
            day_usd: dict[date, float] = {}
            for day in days:
                trades = by_day.get(day, [])
                day_pcts[day] = _notional_pct(trades) if trades else None
                day_usd[day] = sum(float(t.pnl_usd) for t in trades) if trades else 0.0
            best_pct: float | None = None
            for pct in day_pcts.values():
                if pct is None:
                    continue
                if best_pct is None or pct > best_pct:
                    best_pct = pct
            stock_reason = step.get("reason") or walk_reason(
                bool(step.get("kept")), step.get("pnl_pct"), floor_pct
            )
            outcomes_by_day = {
                str(item.get("day")): item for item in (step.get("day_outcomes") or [])
            }
            for day in days:
                day_trades = by_day.get(day, [])
                pct = day_pcts.get(day)
                is_best = (
                    best_pct is not None
                    and pct is not None
                    and abs(float(pct) - float(best_pct)) < 1e-9
                )
                outcome = outcomes_by_day.get(day.isoformat()) or {}
                session_status = str(outcome.get("status") or ("closed" if day_trades else "no_signal"))
                session_detail = str(outcome.get("detail") or "")
                if is_best:
                    day_reason = stock_reason
                else:
                    day_reason = _day_outcome_text(session_status, session_detail)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO optimizer_walk_day (
                        walk_id, walk_rank, symbol, session_date, pnl_pct, pnl_usd,
                        trade_count, is_best_day, kept, reason, session_status, session_detail,
                        params_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        walk_id,
                        int(step["rank"]),
                        str(step["symbol"]),
                        day.isoformat(),
                        pct,
                        day_usd.get(day, 0.0) if day_trades else None,
                        len(day_trades),
                        1 if is_best else 0,
                        1 if step.get("kept") else 0,
                        day_reason,
                        session_status,
                        session_detail,
                        params_json,
                    ),
                )
                if day_trades and not skip_trade_persist:
                    for trade in day_trades:
                        trade.params_snapshot = dict(snapshot)
                    persist_backtest(conn, day_trades)
        conn.commit()
    finally:
        conn.close()


def backfill_walk_day_grid_from_trades(
    db_path,
    walk_id: str,
    days: list[date],
    *,
    ranked_count: int = 0,
    symbols_walked: int = 0,
    trials: int = 0,
    floor_pct: float = 0.5,
    settings: Settings | None = None,
    refresh: bool = False,
) -> bool:
    """Rebuild optimizer_walk_day for an older run that only stored closed trades."""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    settings = settings or load_settings()
    conn = connect(path)
    try:
        if (
            not refresh
            and conn.execute(
                "SELECT 1 FROM optimizer_walk_day WHERE walk_id = ? LIMIT 1", (walk_id,)
            ).fetchone()
        ):
            return False
        if refresh:
            conn.execute("DELETE FROM optimizer_walk_day WHERE walk_id = ?", (walk_id,))
            conn.commit()
        trades = conn.execute(
            """
            SELECT date, symbol, entry_price, qty, pnl_usd, params_snapshot_json
            FROM trades
            WHERE mode = 'backtest' AND exit_time IS NOT NULL
              AND params_snapshot_json LIKE ?
            ORDER BY trade_id
            """,
            (f"%{walk_id}%",),
        ).fetchall()
    finally:
        conn.close()
    if not trades:
        return False
    from types import SimpleNamespace

    steps: dict[str, dict] = {}
    max_rank = 0
    for row in trades:
        snap = json.loads(row["params_snapshot_json"] or "{}")
        if str(snap.get("walk_id") or "") != walk_id:
            continue
        symbol = str(row["symbol"])
        rank = int(snap.get("walk_rank") or 0)
        max_rank = max(max_rank, rank)
        bucket = steps.get(symbol)
        if bucket is None:
            param_keys = (
                "timeframe",
                "open_buffer_mins",
                "overextension_pct",
                "min_rvol",
                "initial_stop_offset_pct",
                "trailing_step_pct",
                "stop_update_delay_sec",
                "optimizer_objective",
                "trial_best_day_pct",
            )
            bucket = {
                "symbol": symbol,
                "rank": rank,
                "kept": bool(snap.get("kept")),
                "reason": snap.get("reason") or "",
                "pnl_pct": None,
                "params": {key: snap[key] for key in param_keys if key in snap},
                "trades": [],
            }
            steps[symbol] = bucket
        day = date.fromisoformat(str(row["date"]))
        bucket["trades"].append(
            SimpleNamespace(
                day=day,
                pnl_usd=float(row["pnl_usd"] or 0.0),
                entry_price=row["entry_price"],
                qty=row["qty"],
            )
        )
    if not steps:
        return False
    walk = sorted(steps.values(), key=lambda step: int(step["rank"]))
    cache = _resolve_cache(False)
    catalog = _cached_days(cache)
    for step in walk:
        step["pnl_pct"] = _best_day_pct(step["trades"])
        _closed, step["day_outcomes"] = _replay_symbol_days(
            cache, catalog, step["symbol"], days, step["params"], settings
        )
    walked = int(symbols_walked or max_rank or len(walk))
    _persist_walk(
        path,
        days,
        walk,
        walk_id,
        ranked_count=int(ranked_count or walked),
        symbols_walked=walked,
        trials=trials,
        floor_pct=floor_pct,
        skip_trade_persist=True,
        settings=settings,
    )
    return True


def refresh_optimizer_walk_day_grid(db_path, walk_id: str, settings: Settings | None = None) -> bool:
    """Recompute day rows and outcome text for one stored walk."""
    settings = settings or load_settings()
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    conn = connect(path)
    try:
        row = conn.execute(
            "SELECT replay_days_json FROM optimizer_walk_run WHERE walk_id = ?", (walk_id,)
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        days = _replay_days_from_settings(settings)
        return backfill_walk_day_grid_from_trades(
            path,
            walk_id,
            days,
            ranked_count=0,
            symbols_walked=0,
            trials=int(settings.optimizer_trials),
            floor_pct=float(settings.min_traded_pnl_pct),
            settings=settings,
        )
    days = [date.fromisoformat(str(item)) for item in json.loads(row["replay_days_json"] or "[]")]
    conn = connect(path)
    try:
        meta = conn.execute(
            "SELECT symbols_ranked, symbols_walked, trials FROM optimizer_walk_run WHERE walk_id = ?",
            (walk_id,),
        ).fetchone()
    finally:
        conn.close()
    ranked = int(meta["symbols_ranked"]) if meta else 0
    walked = int(meta["symbols_walked"]) if meta else 0
    trial_count = int(meta["trials"]) if meta else int(settings.optimizer_trials)
    return backfill_walk_day_grid_from_trades(
        path,
        walk_id,
        days,
        ranked_count=ranked,
        symbols_walked=walked,
        trials=trial_count,
        floor_pct=float(settings.min_traded_pnl_pct),
        settings=settings,
        refresh=True,
    )


def _replay_days_from_settings(settings: Settings) -> list[date]:
    day_count = max(1, int(settings.simulation_days_per_stock))
    cache = _resolve_cache(False)
    catalog = _cached_days(cache)
    all_days = sorted({day for days_for_symbol in catalog.values() for day in days_for_symbol})
    try:
        from data_engine.downloader import DataDownloader

        engine = DataDownloader(settings_path=DEFAULT_SETTINGS_PATH)
        return [session.day for session in engine.recent_sessions(day_count)]
    except (RuntimeError, OSError, ValueError):
        return all_days[-day_count:] if all_days else []


def _notional_pct(trades) -> float | None:
    dollars = 0.0
    notional = 0.0
    if not trades:
        return None
    for trade in trades:
        if trade.entry_price is None or trade.qty is None:
            return None
        notional += float(trade.entry_price) * float(trade.qty)
        dollars += float(trade.pnl_usd)
    if notional == 0:
        return None
    return dollars / notional * 100.0


def _sim_only_params(params_dict: dict) -> dict:
    """Drop optimizer metadata keys before building SimParams."""
    fields = SimParams.__dataclass_fields__
    return {key: params_dict[key] for key in fields if key in params_dict}


def _objective_score(trades) -> float:
    """Trial score: best single-day PnL % of entry notional, or a large negative if no closes."""
    pct = _best_day_pct(trades)
    if pct is None:
        return OBJECTIVE_NO_TRADE_SCORE
    return float(pct)


def _best_day_pct(trades) -> float | None:
    """Highest daily profit as a percent of that day's entry notional."""
    if not trades:
        return None
    by_day: dict = {}
    for trade in trades:
        by_day.setdefault(trade.day, []).append(trade)
    best: float | None = None
    for day_trades in by_day.values():
        pct = _notional_pct(day_trades)
        if pct is None:
            continue
        if best is None or pct > best:
            best = pct
    return best


def _optimize(
    cache: Path,
    catalog: dict[str, set[date]],
    symbols: list[str],
    days: list[date],
    settings: Settings,
    trials: int,
    on_day=None,
    on_trial=None,
    kept=None,
    account: SimAccount | None = None,
):
    """Tune the candidates' parameters with the kept names trading beside them under one account."""
    physics = SimPhysics.from_settings(settings)
    kept = list(kept or [])
    loaded = _load_pairs(cache, catalog, [*symbols, *[name for name, _ in kept]], days)
    wanted = {symbol.upper() for symbol in symbols}

    def objective(trial: optuna.Trial) -> float:
        params = _suggest(trial, settings)
        trial_trades = []
        for day in days:
            for symbol in symbols:
                lanes = _session_lanes(loaded, day, kept, [(symbol, params)])
                if lanes is None:
                    continue
                if on_day is not None:
                    on_day(day)
                session = simulate_session(
                    lanes,
                    physics,
                    settings,
                    day,
                    account=account,
                    on_pulse=None if on_day is None else (lambda: on_day(day)),
                )
                trial_trades.extend(trade for trade in session.trades if trade.symbol in wanted)
        return _objective_score(trial_trades)

    def _trial_progress(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if on_trial is not None:
            on_trial(int(trial.number) + 1)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=7))
    callbacks = [_trial_progress] if on_trial is not None else []
    study.optimize(objective, n_trials=trials, n_jobs=1, show_progress_bar=False, callbacks=callbacks)
    best = _normalize_params(dict(study.best_params), settings)
    best["optimizer_objective"] = OPTIMIZER_OBJECTIVE
    best_score = float(study.best_value)
    if best_score <= OBJECTIVE_NO_TRADE_SCORE + 1.0:
        best["trial_best_day_pct"] = None
    else:
        best["trial_best_day_pct"] = best_score
    return best, best_score


def _load_pairs(cache: Path, catalog: dict[str, set[date]], symbols: list[str], days: list[date]):
    loaded = {}
    for symbol in symbols:
        for day in days:
            if day not in catalog.get(symbol, set()):
                continue
            loaded[(symbol, day)] = _read_pair(cache, symbol, day)
    return loaded


def _normalize_params(params_dict: dict, settings: Settings) -> dict:
    merged = dict(params_dict)
    merged["open_buffer_mins"] = int(settings.open_buffer_mins)
    return merged


def _suggest(trial: optuna.Trial, settings: Settings) -> SimParams:
    bounds = settings.optimizer_bounds
    return SimParams(
        timeframe=trial.suggest_categorical("timeframe", list(bounds.timeframe_options)),
        open_buffer_mins=int(settings.open_buffer_mins),
        overextension_pct=trial.suggest_float(
            "overextension_pct", bounds.overextension_pct.min, bounds.overextension_pct.max
        ),
        min_rvol=trial.suggest_float("min_rvol", bounds.min_rvol.min, bounds.min_rvol.max),
        initial_stop_offset_pct=trial.suggest_float(
            "initial_stop_offset_pct",
            bounds.initial_stop_offset_pct.min,
            bounds.initial_stop_offset_pct.max,
        ),
        trailing_step_pct=trial.suggest_float(
            "trailing_step_pct", bounds.trailing_step_pct.min, bounds.trailing_step_pct.max
        ),
        stop_update_delay_sec=trial.suggest_int(
            "stop_update_delay_sec", bounds.stop_update_delay_sec.min, bounds.stop_update_delay_sec.max
        ),
    )


def _most_actives(log_dir: Path | None) -> list[str]:
    """Liquid names for the premarket pool. A failure leaves the DNA references in place."""
    try:
        from data_engine.downloader import DataDownloader
        from data_engine.screener import load_liquid_universe, make_screener_client

        engine = DataDownloader(log_dir=log_dir)
        return load_liquid_universe(engine.trading_client, make_screener_client(engine))
    except Exception as exc:
        emit_log(
            "optimizer",
            "WARNING",
            "most actives unavailable",
            context={"error": type(exc).__name__},
            log_dir=log_dir,
        )
        return []


def _screen_cached(
    cache: Path,
    catalog: dict[str, set[date]],
    window: list[date],
    settings: Settings,
    stats: dict,
    required: list[date] | None = None,
    symbols: list[str] | None = None,
):
    """Score cached names on the DNA window. `required` is the days that will be replayed."""
    needed = set(required if required is not None else window)
    allowed = None if symbols is None else {symbol.upper() for symbol in symbols}
    as_of = window[-1] if window else date.today()
    rows = []
    for symbol, symbol_days in sorted(catalog.items()):
        if allowed is not None and symbol.upper() not in allowed:
            continue
        if needed and not (symbol_days & needed):
            continue
        present = [day for day in window if day in symbol_days]
        if not present:
            continue
        try:
            bars = []
            quotes = []
            for day in present:
                bar, quote = _read_pair(cache, symbol, day)
                bars.append(bar)
                quotes.append(quote)
            rows.append(metrics_for_symbol(symbol, bars, quotes))
        except (OSError, ValueError, KeyError):
            continue
    return rank_metrics(rows, settings.target_dna_profile, stats, today=as_of, limit=10)


def _reliability(stat) -> float | None:
    if stat is None or stat[0] is None:
        return None
    return float(stat[0])


def _headlines(symbols: list[str], log_dir: Path | None) -> dict[str, list[str]]:
    """Recent Alpaca headlines. Failures stay empty so the rank still finishes."""
    if not symbols:
        return {}
    try:
        from alpaca.data.historical.news import NewsClient
        from alpaca.data.requests import NewsRequest
        from dotenv import dotenv_values

        env = dotenv_values(Path(__file__).resolve().parent.parent / ".env")
        key = (env.get("ALPACA_PAPER_API_KEY") or "").strip()
        secret = (env.get("ALPACA_PAPER_SECRET_KEY") or "").strip()
        if not key or not secret:
            return {}
        client = NewsClient(key, secret)
        news = client.get_news(NewsRequest(symbols=",".join(symbols), limit=20, include_content=False))
        articles = news.data.get("news", []) if getattr(news, "data", None) else []
        grouped: dict[str, list[str]] = {symbol: [] for symbol in symbols}
        for article in articles:
            headline = str(getattr(article, "headline", "") or "")
            if not headline:
                continue
            mentioned = [name.upper() for name in (getattr(article, "symbols", None) or symbols)]
            for symbol in mentioned:
                if symbol in grouped and len(grouped[symbol]) < 5:
                    grouped[symbol].append(headline)
        return grouped
    except Exception as exc:
        emit_log("optimizer", "WARNING", "news headlines unavailable", context={"error": type(exc).__name__}, log_dir=log_dir)
        return {}


def _watchlist_days(settings: Settings, sim_day: date) -> list[date]:
    """The replay date and the New York date the engine reads."""
    today = datetime.now(ZoneInfo(settings.trading_hours.timezone)).date()
    days: list[date] = []
    for day in (sim_day, today):
        if day not in days:
            days.append(day)
    return days


def _report(callback, **fields) -> None:
    if callback is None:
        return
    try:
        callback(**fields)
    except Exception:
        return


def _carry_forward_watchlist(db_path, target_day: date, log_dir: Path | None) -> list[str]:
    """When the walk keeps no names, copy the newest prior day instead of clearing."""
    from config.config_manager import load_settings

    settings = load_settings()
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    conn = connect(path)
    copied: list[str] = []
    try:
        row = conn.execute(
            """
            SELECT date FROM daily_watchlist
            WHERE date < ?
            GROUP BY date
            ORDER BY date DESC
            LIMIT 1
            """,
            (target_day.isoformat(),),
        ).fetchone()
        if row is None:
            emit_log(
                "optimizer",
                "ERROR",
                "walk had zero keepers and no prior watchlist to carry forward",
                context={"target_day": target_day.isoformat()},
                log_dir=log_dir,
            )
            return []
        source = date.fromisoformat(str(row["date"]))
        if source == target_day:
            return []
        rows = conn.execute(
            """
            SELECT symbol, similarity_score, backtest_score, allocated_capital,
                   selection_reason_json, optimized_params_json
            FROM daily_watchlist
            WHERE date = ?
            ORDER BY similarity_score DESC
            """,
            (source.isoformat(),),
        ).fetchall()
        age_days = (target_day - source).days
        conn.execute("DELETE FROM daily_watchlist WHERE date = ?", (target_day.isoformat(),))
        for item in rows:
            from live_trader.param_policy import normalize_params_dict

            raw_params = json.loads(item["optimized_params_json"] or "{}")
            normalized_params, tf_meta = normalize_params_dict(
                raw_params if isinstance(raw_params, dict) else {},
                settings,
            )
            if tf_meta.get("timeframe_adjusted"):
                reason = json.loads(item["selection_reason_json"] or "{}")
                reason["timeframe_adjusted_on_carry"] = tf_meta
            else:
                reason = json.loads(item["selection_reason_json"] or "{}")
            reason["carried_forward"] = True
            reason["carried_forward_from"] = source.isoformat()
            reason["carried_forward_age_days"] = age_days
            reason["carried_forward_note"] = (
                f"Carried forward from {source.isoformat()} ({age_days} days old) "
                "because the walk had zero keepers."
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO daily_watchlist (
                    date, symbol, similarity_score, backtest_score, ai_verdict,
                    allocated_capital, selection_reason_json, optimized_params_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    target_day.isoformat(),
                    item["symbol"],
                    item["similarity_score"],
                    item["backtest_score"],
                    "carried_forward",
                    item["allocated_capital"],
                    json.dumps(reason, sort_keys=True),
                    json.dumps(normalized_params, sort_keys=True),
                ),
            )
            copied.append(str(item["symbol"]))
        conn.commit()
    finally:
        conn.close()
    emit_log(
        "optimizer",
        "ERROR",
        "zero keepers: watchlist carried forward from prior session",
        context={
            "target_day": target_day.isoformat(),
            "source_day": source.isoformat(),
            "age_days": age_days,
            "symbols": copied,
        },
        log_dir=log_dir,
    )
    return copied


def _save_watchlist(
    db_path,
    day: date,
    symbols,
    screened,
    scores,
    params,
    review,
    settings: Settings,
    params_by_symbol: dict | None = None,
    equity: float = PAPER_NOTIONAL,
) -> None:
    allocated = _allocation(settings, equity)
    by_symbol = {hit.symbol: hit for hit in screened}
    kept = [str(symbol) for symbol in symbols]
    conn = connect(db_path) if db_path is not None else connect()
    try:
        if kept:
            marks = ",".join("?" for _ in kept)
            conn.execute(
                f"DELETE FROM daily_watchlist WHERE date = ? AND symbol NOT IN ({marks})",
                (day.isoformat(), *kept),
            )
        for symbol in symbols:
            hit = by_symbol[symbol]
            reason = selection_payload(
                hit,
                settings.target_dna_profile,
                review.reasons.get(symbol, review.ai_verdict),
                review.source,
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO daily_watchlist (
                    date, symbol, similarity_score, backtest_score, ai_verdict,
                    allocated_capital, selection_reason_json, optimized_params_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    day.isoformat(),
                    symbol,
                    hit.similarity_score,
                    scores.get(symbol, 0.0),
                    review.ai_verdict,
                    allocated,
                    json.dumps(reason, sort_keys=True),
                    json.dumps((params_by_symbol or {}).get(symbol, params), sort_keys=True),
                ),
            )
    finally:
        conn.close()


def _allocation(settings: Settings, equity: float = PAPER_NOTIONAL) -> float:
    """The per-slot cash before the margin cap, as RiskManager.allocation computes it live."""
    if settings.capital_allocation_mode == "dynamic_concurrent":
        return equity / settings.max_concurrent_positions
    return equity / settings.max_daily_stocks


def _midpoint_params(settings: Settings) -> dict:
    bounds = settings.optimizer_bounds
    return {
        "timeframe": "5m",
        "open_buffer_mins": int(settings.open_buffer_mins),
        "overextension_pct": (bounds.overextension_pct.min + bounds.overextension_pct.max) / 2,
        "min_rvol": (bounds.min_rvol.min + bounds.min_rvol.max) / 2,
        "initial_stop_offset_pct": (bounds.initial_stop_offset_pct.min + bounds.initial_stop_offset_pct.max) / 2,
        "trailing_step_pct": (bounds.trailing_step_pct.min + bounds.trailing_step_pct.max) / 2,
        "stop_update_delay_sec": (bounds.stop_update_delay_sec.min + bounds.stop_update_delay_sec.max) // 2,
    }


def _cached_days(cache: Path) -> dict[str, set[date]]:
    found: dict[str, set[date]] = {}
    if not cache.exists():
        return found
    for symbol_dir in cache.iterdir():
        if not symbol_dir.is_dir():
            continue
        days = set()
        for bars in symbol_dir.glob("*_bars.parquet"):
            day = date.fromisoformat(bars.name[:10])
            quotes = symbol_dir / f"{day.isoformat()}_quotes_1s.parquet"
            if quotes.exists():
                days.add(day)
        if days:
            found[symbol_dir.name] = days
    return found


def _read_pair(cache: Path, symbol: str, day: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = cache / symbol
    bars = pd.read_parquet(folder / f"{day.isoformat()}_bars.parquet")
    quotes = pd.read_parquet(folder / f"{day.isoformat()}_quotes_1s.parquet")
    return bars, quotes


def _resolve_cache(debug: bool) -> Path:
    if any(DEFAULT_CACHE_DIR.glob("*/*_bars.parquet")):
        return DEFAULT_CACHE_DIR
    if debug and any(FALLBACK_CACHE.glob("*/*_bars.parquet")):
        return FALLBACK_CACHE
    return DEFAULT_CACHE_DIR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the daily watchlist from cached sessions.")
    parser.add_argument("--debug", action="store_true", help="Tiny search on cached parquet only.")
    args = parser.parse_args(argv)
    log_dir = default_log_dir()
    try:
        result = run_trainer(debug=args.debug, log_dir=log_dir)
    except Exception as exc:
        if not args.debug:
            mark_idle(log_dir, error=str(exc))
        raise
    print(f"symbols={','.join(result.symbols)}")
    print(f"watchlist_date={result.watchlist_date}")
    print(f"runtime_sec={result.runtime_sec:.2f}")
    print(f"peak_rss_mb={result.peak_rss_mb:.1f}")
    print(f"trials={result.trials}")
    print(f"days={result.days}")
    print(f"analyst={result.analyst_source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
