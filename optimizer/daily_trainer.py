"""Screener, a small Optuna search, then the cloud analyst.

--debug stays on parquet already on disk: a handful of trials, no quote download.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import optuna
import pandas as pd

from config.config_manager import DEFAULT_SETTINGS_PATH, Settings, load_settings
from data_engine.downloader import DEFAULT_CACHE_DIR
from data_engine.metrics import metrics_for_symbol
from data_engine.screener import _execution_stats, candidate_pool, rank_metrics, selection_payload
from db.database import DEFAULT_DB_PATH, connect
from optimizer.ai_analyst import Candidate, analyze, params_look_overfit
from optimizer.simulator import SimParams, SimPhysics, persist_backtest, simulate_symbol
from utils.logger import emit_log

DEBUG_TRIALS = 3
DEBUG_SYMBOLS = 2
PAPER_NOTIONAL = 100_000.0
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


def simulation_day_count(settings: Settings, debug: bool) -> int:
    """Sessions replayed per stock. A debug run stays on the latest day."""
    if debug:
        return 1
    return max(1, int(settings.simulation_days_per_stock))


def run_trainer(
    *,
    debug: bool = False,
    settings_path: Path | None = None,
    cache_dir: Path | None = None,
    db_path: Path | None = None,
    log_dir: Path | None = None,
    trials: int | None = None,
    analyst=None,
) -> TrainResult:
    started = time.perf_counter()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    settings = load_settings(settings_path or DEFAULT_SETTINGS_PATH)
    cache = Path(cache_dir) if cache_dir is not None else _resolve_cache(debug)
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
    # Premarket scores most-actives plus DNA references. A reference that misses a
    # floor stays out of this passer list, so it is not forced into the final four.
    pool = None if debug else candidate_pool(_most_actives(log_dir), settings.reference_symbols)
    screened = _screen_cached(
        cache, catalog, screen_window, settings, stats, required=days, symbols=pool
    )
    if not screened:
        raise RuntimeError("no cached symbol passed the DNA guardrails")
    search_symbols = [hit.symbol for hit in screened[: DEBUG_SYMBOLS if debug else len(screened)]]
    trial_count = trials if trials is not None else (DEBUG_TRIALS if debug else 12)
    best_params, best_value = _optimize(cache, catalog, search_symbols, days, settings, trial_count)
    overfit = params_look_overfit(best_params, settings)
    saved_params = _midpoint_params(settings) if overfit else best_params
    symbol_scores = _score_symbols(cache, catalog, search_symbols, days, saved_params, settings)
    _persist_backtests(db_path, cache, catalog, search_symbols, days, saved_params, settings)
    headlines = {} if debug else _headlines([hit.symbol for hit in screened], log_dir)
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
            "best_value": best_value,
            "trials": trial_count,
            "params": saved_params,
            "overfit": overfit,
        },
        settings,
        log_dir=log_dir,
    ) if analyst else analyze(
        candidates,
        {
            "best_value": best_value,
            "trials": trial_count,
            "params": saved_params,
            "overfit": overfit,
        },
        settings,
        log_dir=log_dir,
    )
    chosen = [symbol for symbol in review.selected if symbol in {hit.symbol for hit in screened}]
    chosen = chosen[: settings.max_daily_stocks]
    _save_watchlist(
        db_path,
        days[-1],
        chosen,
        screened,
        symbol_scores,
        saved_params,
        review,
        settings,
    )
    runtime = time.perf_counter() - started
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return TrainResult(
        symbols=chosen,
        runtime_sec=runtime,
        peak_rss_mb=peak_kb / 1024.0,
        trials=trial_count,
        days=len(days),
        analyst_source=review.source,
        watchlist_date=days[-1].isoformat(),
    )


def _optimize(cache: Path, catalog: dict[str, set[date]], symbols: list[str], days: list[date], settings: Settings, trials: int):
    physics = SimPhysics.from_settings(settings)
    loaded = _load_pairs(cache, catalog, symbols, days)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest(trial, settings)
        scores: list[float] = []
        for (symbol, day), (bars, quotes) in loaded.items():
            trades = simulate_symbol(bars, quotes, params, physics, settings, symbol, day)
            if trades:
                scores.append(sum(trade.pnl_pct for trade in trades) / len(trades))
        if not scores:
            return -0.01
        return float(sum(scores) / len(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=7))
    study.optimize(objective, n_trials=trials, n_jobs=1, show_progress_bar=False)
    return dict(study.best_params), float(study.best_value)


def _score_symbols(cache, catalog, symbols, days, params_dict, settings: Settings) -> dict[str, float]:
    physics = SimPhysics.from_settings(settings)
    params = SimParams(**params_dict)
    loaded = _load_pairs(cache, catalog, symbols, days)
    scores: dict[str, float] = {}
    for symbol in symbols:
        pnls = []
        for day in days:
            pair = loaded.get((symbol, day))
            if pair is None:
                continue
            trades = simulate_symbol(pair[0], pair[1], params, physics, settings, symbol, day)
            if trades:
                pnls.extend(trade.pnl_pct for trade in trades)
        scores[symbol] = float(sum(pnls) / len(pnls)) if pnls else 0.0
    return scores


def _persist_backtests(db_path, cache, catalog, symbols, days, params_dict, settings: Settings) -> None:
    physics = SimPhysics.from_settings(settings)
    params = SimParams(**params_dict)
    loaded = _load_pairs(cache, catalog, symbols, days)
    conn = connect(db_path) if db_path is not None else connect()
    try:
        for (symbol, day), (bars, quotes) in loaded.items():
            trades = simulate_symbol(bars, quotes, params, physics, settings, symbol, day)
            persist_backtest(conn, trades)
    finally:
        conn.close()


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


def _save_watchlist(db_path, day: date, symbols, screened, scores, params, review, settings: Settings) -> None:
    allocated = _allocation(settings)
    by_symbol = {hit.symbol: hit for hit in screened}
    conn = connect(db_path) if db_path is not None else connect()
    try:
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
                    json.dumps(params, sort_keys=True),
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
