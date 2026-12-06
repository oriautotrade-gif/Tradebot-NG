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
from data_engine.downloader import DEFAULT_CACHE_DIR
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
from optimizer.simulator import SimParams, SimPhysics, persist_backtest, simulate_symbol
from utils.logger import emit_log

DEBUG_TRIALS = 3
DEBUG_SYMBOLS = 2
PAPER_NOTIONAL = 100_000.0
MIN_TRADED_PNL_PCT = 0.5
FALLBACK_CACHE = Path("/tmp/phase2_screener_cache")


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


def simulation_day_count(settings: Settings, debug: bool) -> int:
    """Sessions replayed per stock. A debug run stays on the latest day."""
    if debug:
        return 1
    return max(1, int(settings.simulation_days_per_stock))


def clears_traded_pnl(pct: float | None) -> bool:
    """True when the best day's profit is at least 0.5 percent of that day's entry notional."""
    return pct is not None and float(pct) >= MIN_TRADED_PNL_PCT


def walk_reason(kept: bool, pct: float | None) -> str:
    """One sentence for the results table and the pick table's Selected column."""
    if kept:
        return f"Kept: best day was {float(pct):.2f}% of entry notional, at least 0.5%."
    if pct is None:
        return "Dropped: no closed trade, so the best day was not at least 0.5% of entry notional."
    return f"Dropped: best day was {float(pct):.2f}% of entry notional, under 0.5%."


def ranked_symbols(rows: list[dict]) -> list[str]:
    """Every scored name, including a failed gate, best similarity first."""
    scored = [row for row in rows if row.get("similarity") is not None]
    scored.sort(key=lambda row: (-float(row["similarity"]), str(row.get("symbol") or "")))
    return [str(row["symbol"]) for row in scored]


def walk_candidates(symbols: list[str], limit: int, evaluate) -> tuple[list[str], list[dict]]:
    """Optimize down the similarity list until `limit` names have a best day of at least 0.5%, or the list ends."""
    kept: list[str] = []
    walk: list[dict] = []
    for symbol in symbols:
        if len(kept) >= limit:
            break
        outcome = evaluate(symbol) or {}
        pct = outcome.get("pct")
        ok = clears_traded_pnl(pct)
        walk.append(
            {
                "symbol": symbol,
                "rank": len(walk) + 1,
                "kept": ok,
                "reason": walk_reason(ok, pct),
                "pnl_pct": pct,
                "pnl_usd": outcome.get("pnl_usd"),
                "params": dict(outcome.get("params") or {}),
                "trades": list(outcome.get("trades") or []),
            }
        )
        if ok:
            kept.append(symbol)
    return kept, walk


def annotate_pick_rows(rows: list[dict], walk: list[dict], kept: list[str], limit: int) -> None:
    """Mark each pick row kept, dropped, or not reached.

    Not reached is only for a name the walk did not try: either four names were
    already kept, or the ranked list ended before that name.
    """
    by_symbol = {str(step["symbol"]): step for step in walk}
    kept_set = {str(symbol) for symbol in kept}
    filled = len(kept_set) >= max(1, int(limit))
    for row in rows:
        symbol = str(row.get("symbol") or "")
        step = by_symbol.get(symbol)
        if step is not None:
            row["selected"] = bool(step.get("kept")) and symbol in kept_set
            row["walk_note"] = step.get("reason") or walk_reason(bool(step.get("kept")), step.get("pnl_pct"))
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
) -> TrainResult:
    started = time.perf_counter()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    settings = load_settings(settings_path or DEFAULT_SETTINGS_PATH)
    cache = Path(cache_dir) if cache_dir is not None else _resolve_cache(debug)
    explicit = None if symbols is None else [symbol.upper() for symbol in symbols]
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
    catalog = _cached_days(cache)
    if not catalog:
        raise RuntimeError("no cached bars and quotes")
    all_days = sorted({day for days_for_symbol in catalog.values() for day in days_for_symbol})
    # DNA floors come from a multi-day median. A one-day replay still has to be
    # screened on that window, or the latest session can miss its own profile.
    screen_count = max(1, int(settings.simulation_days_per_stock))
    screen_window = all_days[-screen_count:]
    days = all_days[-simulation_day_count(settings, debug):]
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
    trial_count = trials if trials is not None else (DEBUG_TRIALS if debug else 12)
    walk_id = str(time.time_ns())

    finished = {"count": 0}

    def evaluate(symbol: str) -> dict:
        _report(on_progress, symbol=symbol, day=days[0].isoformat() if days else "", finished=finished["count"])
        params, _value = _optimize(
            cache,
            catalog,
            [symbol],
            days,
            settings,
            trial_count,
            on_day=lambda day: _report(
                on_progress,
                symbol=symbol,
                day=day.isoformat(),
                finished=finished["count"],
            ),
        )
        closed = _closed_trades(cache, catalog, symbol, days, params, settings)
        finished["count"] += 1
        _report(on_progress, symbol=symbol, day=days[-1].isoformat() if days else "", finished=finished["count"])
        return {
            "pct": _best_day_pct(closed),
            "pnl_usd": sum(float(trade.pnl_usd) for trade in closed),
            "params": params,
            "trades": closed,
        }

    keepers, walk = walk_candidates(order, settings.max_daily_stocks, evaluate)
    _persist_walk(db_path, days, walk, walk_id)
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
            )
        analyst_source = review.source
    else:
        for watch_day in watch_days:
            _save_watchlist(
                db_path,
                watch_day,
                [],
                [],
                {},
                {},
                None,
                settings,
            )
        analyst_source = "quantitative"
    runtime = time.perf_counter() - started
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return TrainResult(
        symbols=keepers,
        runtime_sec=runtime,
        peak_rss_mb=peak_kb / 1024.0,
        trials=trial_count,
        days=len(days),
        analyst_source=analyst_source,
        watchlist_date=days[-1].isoformat(),
        walk=public_walk,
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


def _closed_trades(cache, catalog, symbol: str, days, params_dict, settings: Settings):
    physics = SimPhysics.from_settings(settings)
    params = SimParams(**params_dict)
    loaded = _load_pairs(cache, catalog, [symbol], days)
    closed = []
    for day in days:
        pair = loaded.get((symbol, day))
        if pair is None:
            continue
        closed.extend(
            trade
            for trade in simulate_symbol(pair[0], pair[1], params, physics, settings, symbol, day)
            if trade.exit_time is not None
        )
    return closed


def _persist_walk(db_path, days: list[date], walk: list[dict], walk_id: str) -> None:
    """Closed trades only. A day with no fill is not stored as a blank row."""
    conn = connect(db_path) if db_path is not None else connect()
    try:
        for step in walk:
            snapshot = dict(step["params"])
            snapshot["walk_rank"] = step["rank"]
            snapshot["kept"] = bool(step["kept"])
            snapshot["walk_id"] = walk_id
            snapshot["reason"] = step.get("reason") or walk_reason(bool(step["kept"]), step.get("pnl_pct"))
            by_day: dict[date, list] = {}
            for trade in step.get("trades") or []:
                by_day.setdefault(trade.day, []).append(trade)
            ordered = list(days)
            for day in by_day:
                if day not in ordered:
                    ordered.append(day)
            for day in ordered:
                day_trades = by_day.get(day, [])
                if not day_trades:
                    continue
                for trade in day_trades:
                    trade.params_snapshot = dict(snapshot)
                persist_backtest(conn, day_trades)
    finally:
        conn.close()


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
):
    physics = SimPhysics.from_settings(settings)
    loaded = _load_pairs(cache, catalog, symbols, days)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest(trial, settings)
        scores: list[float] = []
        for (symbol, day), (bars, quotes) in loaded.items():
            if on_day is not None:
                on_day(day)
            trades = simulate_symbol(
                bars,
                quotes,
                params,
                physics,
                settings,
                symbol,
                day,
                on_pulse=None if on_day is None else (lambda: on_day(day)),
            )
            if trades:
                scores.append(sum(trade.pnl_pct for trade in trades) / len(trades))
        if not scores:
            return -0.01
        return float(sum(scores) / len(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=7))
    study.optimize(objective, n_trials=trials, n_jobs=1, show_progress_bar=False)
    return dict(study.best_params), float(study.best_value)


def _load_pairs(cache: Path, catalog: dict[str, set[date]], symbols: list[str], days: list[date]):
    loaded = {}
    for symbol in symbols:
        for day in days:
            if day not in catalog.get(symbol, set()):
                continue
            loaded[(symbol, day)] = _read_pair(cache, symbol, day)
    return loaded


def _suggest(trial: optuna.Trial, settings: Settings) -> SimParams:
    bounds = settings.optimizer_bounds
    return SimParams(
        timeframe=trial.suggest_categorical("timeframe", list(bounds.timeframe_options)),
        open_buffer_mins=trial.suggest_int(
            "open_buffer_mins", bounds.open_buffer_mins.min, bounds.open_buffer_mins.max
        ),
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
) -> None:
    allocated = _allocation(settings)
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
        else:
            conn.execute("DELETE FROM daily_watchlist WHERE date = ?", (day.isoformat(),))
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


def _allocation(settings: Settings) -> float:
    if settings.capital_allocation_mode == "dynamic_concurrent":
        return PAPER_NOTIONAL / settings.max_concurrent_positions
    return PAPER_NOTIONAL / settings.max_daily_stocks


def _midpoint_params(settings: Settings) -> dict:
    bounds = settings.optimizer_bounds
    return {
        "timeframe": "5m",
        "open_buffer_mins": (bounds.open_buffer_mins.min + bounds.open_buffer_mins.max) // 2,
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
    result = run_trainer(debug=args.debug)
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
