"""Rank a capped liquid universe against the locked DNA profile."""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from zoneinfo import ZoneInfo

from alpaca.data.enums import MostActivesBy
from alpaca.data.historical.screener import ScreenerClient
from alpaca.data.requests import MostActivesRequest
from alpaca.trading.enums import AssetClass, AssetStatus
from alpaca.trading.requests import GetAssetsRequest

from config.config_manager import Settings, TargetDnaProfile
from data_engine.downloader import DataDownloader, Session
from data_engine.metrics import SymbolWindowMetrics, metrics_for_symbol

# Most-actives by share volume, then keep names that are active, tradable US equities.
# Cap the list so this 2GB VPS never walks the full listed universe.
UNIVERSE_CAP = 20
MOST_ACTIVES_POOL = 50
WEIGHTS = {
    "adr": 0.40,
    "atr": 0.35,
    "spread": 0.15,
    "dollar_volume": 0.10,
}
TOP_N = 10


@dataclass(frozen=True)
class ScreenHit:
    symbol: str
    similarity_score: float
    breakdown: str
    metrics: SymbolWindowMetrics


def make_screener_client(downloader: DataDownloader) -> ScreenerClient:
    return ScreenerClient(api_key=downloader._key, secret_key=downloader._secret)


def load_liquid_universe(trading_client, screener_client, cap: int = UNIVERSE_CAP) -> list[str]:
    """Active tradable US equities, ordered by Alpaca most-actives volume, capped."""
    actives = screener_client.get_most_actives(
        MostActivesRequest(top=MOST_ACTIVES_POOL, by=MostActivesBy.VOLUME)
    )
    assets = trading_client.get_all_assets(
        GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY)
    )
    allowed = {
        asset.symbol
        for asset in assets
        if asset.tradable and asset.status == AssetStatus.ACTIVE and asset.asset_class == AssetClass.US_EQUITY
    }
    chosen: list[str] = []
    for item in actives.most_actives:
        if item.symbol in allowed and item.symbol not in chosen:
            chosen.append(item.symbol)
        if len(chosen) >= cap:
            break
    return chosen


def screen(
    downloader: DataDownloader,
    settings: Settings,
    sessions: list[Session],
    *,
    symbols: list[str] | None = None,
    screener_client=None,
    db_path=None,
    today: date | None = None,
    limit: int = TOP_N,
) -> list[ScreenHit]:
    """Score `symbols` or the capped liquid universe against the locked profile only."""
    if not sessions:
        raise ValueError("screen needs at least one session")
    universe = symbols
    if universe is None:
        client = screener_client or ScreenerClient(
            downloader._key,
            downloader._secret,
        )
        universe = load_liquid_universe(downloader.trading_client, client)
        universe = candidate_pool(universe, settings.reference_symbols)
    stats = _execution_stats(db_path)
    as_of = today or _today(settings)
    profile = settings.target_dna_profile
    measured: list[SymbolWindowMetrics] = []
    for symbol in universe:
        name = symbol.upper()
        if _blacklisted(stats.get(name), as_of):
            continue
        downloader.ensure([name], sessions)
        bars = [downloader.load_bars(name, session.day) for session in sessions]
        quotes = [downloader.load_quotes(name, session.day) for session in sessions]
        measured.append(metrics_for_symbol(name, bars, quotes))
    return rank_metrics(measured, profile, stats, today=as_of, limit=limit)


def rank_metrics(
    rows: list[SymbolWindowMetrics],
    profile: TargetDnaProfile,
    stats: dict[str, tuple[float | None, date | None]] | None = None,
    *,
    today: date | None = None,
    limit: int = TOP_N,
) -> list[ScreenHit]:
    """Hard filters, then a weighted distance scored from 0 to 100. At most `limit` hits."""
    execution = stats or {}
    as_of = today or datetime.now(timezone_for(None)).date()
    gates = widen_source_gates(profile, rows)
    hits: list[ScreenHit] = []
    for row in rows:
        if _blacklisted(execution.get(row.symbol), as_of):
            continue
        if not _passes(row, gates):
            continue
        distance = _distance(row, profile)
        base = 100.0 * (1.0 - distance)
        adjustment = _reliability_adjustment(execution.get(row.symbol))
        score = min(100.0, max(0.0, base + adjustment))
        hits.append(
            ScreenHit(
                symbol=row.symbol,
                similarity_score=round(score, 4),
                breakdown=_breakdown(row, profile, score, adjustment),
                metrics=row,
            )
        )
    hits.sort(key=lambda hit: (-hit.similarity_score, hit.symbol))
    return hits[:limit]


SOURCE_GATE_TOLERANCE = 0.01


def widen_source_gates(
    profile: TargetDnaProfile,
    rows: list[SymbolWindowMetrics],
    reference_symbols: list[str] | None = None,
) -> TargetDnaProfile:
    """Widen hard gates to the DNA sources' own range, then a little further.

    The saved profile can sit at a median, which puts the lower source under the
    floor it helped create. Scoring targets stay on the saved profile. Only the
    spread cap, dollar-volume floor, and price band move, and only outward.
    """
    listed = list(reference_symbols or []) + list(profile.calibrated_from_symbols or [])
    names = {str(symbol).strip().upper() for symbol in listed if str(symbol).strip()}
    sources = [row for row in rows if row.symbol.upper() in names]
    if not sources:
        return profile
    tolerance = SOURCE_GATE_TOLERANCE
    volume_floor = min(
        int(profile.min_dollar_volume),
        int(math.floor(min(row.median_dollar_volume for row in sources) * (1.0 - tolerance))),
    )
    spread_cap = max(
        float(profile.max_spread_pct),
        max(row.average_spread_pct for row in sources) * (1.0 + tolerance),
    )
    price_min = min(
        float(profile.min_stock_price),
        min(row.min_price for row in sources) * (1.0 - tolerance),
        min(row.last_price for row in sources) * (1.0 - tolerance),
    )
    price_max = max(
        float(profile.max_stock_price),
        max(row.max_price for row in sources) * (1.0 + tolerance),
        max(row.last_price for row in sources) * (1.0 + tolerance),
    )
    if not 0 < price_min < price_max:
        price_min = float(profile.min_stock_price)
        price_max = float(profile.max_stock_price)
    return profile.model_copy(
        update={
            "min_dollar_volume": volume_floor,
            "max_spread_pct": spread_cap,
            "min_stock_price": price_min,
            "max_stock_price": price_max,
        }
    )


@dataclass(frozen=True)
class CandidateAssessment:
    symbol: str
    similarity_score: float | None
    passed: bool
    reasons: tuple[str, ...]
    metrics: SymbolWindowMetrics | None = None
    criteria: dict[str, dict] | None = None


def assess_metrics(
    rows: list[SymbolWindowMetrics],
    profile: TargetDnaProfile,
    stats: dict[str, tuple[float | None, date | None]] | None = None,
    *,
    today: date | None = None,
    reference_symbols: list[str] | None = None,
) -> list[CandidateAssessment]:
    """Score every measured name. Failures stay in the list, marked with the floor they missed."""
    execution = stats or {}
    as_of = today or datetime.now(timezone_for(None)).date()
    gates = widen_source_gates(profile, rows, reference_symbols)
    assessed: list[CandidateAssessment] = []
    for row in rows:
        blacklisted = _blacklisted(execution.get(row.symbol), as_of)
        reasons, criteria = _gate_criteria(row, gates, blacklisted=blacklisted)
        distance = _distance(row, profile)
        base = 100.0 * (1.0 - distance)
        adjustment = _reliability_adjustment(execution.get(row.symbol))
        score = min(100.0, max(0.0, base + adjustment))
        criteria = _with_similarity_criteria(criteria, profile, row, round(score, 4))
        assessed.append(
            CandidateAssessment(
                symbol=row.symbol,
                similarity_score=round(score, 4),
                passed=not reasons,
                reasons=tuple(reasons),
                metrics=row,
                criteria=criteria,
            )
        )
    assessed.sort(key=lambda row: (not row.passed, -(row.similarity_score or 0.0), row.symbol))
    return assessed


def _criterion(
    key: str,
    passed: bool | None,
    *,
    label: str,
    value,
    limit,
    detail: str,
    gate: bool = True,
) -> dict:
    """One screener rule, with the same pass or fail the UI should color from."""
    return {
        "key": key,
        "passed": passed,
        "gate": gate,
        "label": label,
        "value": value,
        "limit": limit,
        "detail": detail,
    }


def _gate_criteria(
    row: SymbolWindowMetrics,
    gates: TargetDnaProfile,
    *,
    blacklisted: bool,
) -> tuple[list[str], dict[str, dict]]:
    """Hard-gate pass or fail flags. Shared by assess_metrics and pick rows."""
    spread_ok = row.average_spread_pct <= gates.max_spread_pct
    volume_ok = row.median_dollar_volume >= gates.min_dollar_volume
    price_ok = gates.min_stock_price <= row.last_price <= gates.max_stock_price
    reasons: list[str] = []
    if blacklisted:
        reasons.append("blacklist")
    if not spread_ok:
        reasons.append("spread")
    if not volume_ok:
        reasons.append("dollar_volume")
    if not price_ok:
        reasons.append("price")
    price_limit = {"min": gates.min_stock_price, "max": gates.max_stock_price}
    criteria = {
        "blacklist": _criterion(
            "blacklist",
            not blacklisted,
            label="Blacklist",
            value=blacklisted,
            limit=False,
            detail=(
                "Blacklisted: this name is benched for poor fills."
                if blacklisted
                else "Not blacklisted."
            ),
        ),
        "spread": _criterion(
            "spread",
            spread_ok,
            label="Spread cap",
            value=row.average_spread_pct,
            limit=gates.max_spread_pct,
            detail=(
                f"Spread {row.average_spread_pct:.4f}% vs cap {gates.max_spread_pct:.4f}%."
                + ("" if spread_ok else " Over the maximum.")
            ),
        ),
        "dollar_volume": _criterion(
            "dollar_volume",
            volume_ok,
            label="Dollar-volume floor",
            value=row.median_dollar_volume,
            limit=gates.min_dollar_volume,
            detail=(
                f"Dollar volume {row.median_dollar_volume:,.0f} vs floor {gates.min_dollar_volume:,.0f}."
                + ("" if volume_ok else " Under the minimum.")
            ),
        ),
        "price": _criterion(
            "price",
            price_ok,
            label="Price band",
            value=row.last_price,
            limit=price_limit,
            detail=(
                f"Price {row.last_price:.2f} vs ${gates.min_stock_price:.2f}–${gates.max_stock_price:.2f}."
                + ("" if price_ok else " Outside the band.")
            ),
        ),
        "cache": _criterion(
            "cache",
            True,
            label="Cache",
            value=True,
            limit=True,
            detail="Bars and quotes were available to score this name.",
        ),
    }
    criteria["result"] = _result_criterion(reasons)
    return reasons, criteria


def _result_criterion(reasons: list[str] | tuple[str, ...]) -> dict:
    failed = list(reasons)
    ok = not failed
    detail = (
        "Passed the DNA floors."
        if ok
        else "Failed: " + (", ".join(failed) if failed else "DNA floor")
    )
    return _criterion(
        "result",
        ok,
        label="Result",
        value="pass" if ok else "fail",
        limit="pass",
        detail=detail,
    )


def _with_similarity_criteria(
    criteria: dict[str, dict],
    profile: TargetDnaProfile,
    row: SymbolWindowMetrics | None,
    similarity: float | None,
) -> dict[str, dict]:
    """ADR/ATR are similarity targets, not hard gates. Flags stay for tooltips only."""
    out = dict(criteria)
    if row is None:
        out["adr"] = _criterion(
            "adr",
            None,
            label="ADR target",
            value=None,
            limit=profile.target_adr_pct,
            detail=f"ADR target {profile.target_adr_pct:.2f}% (similarity only, not a hard gate).",
            gate=False,
        )
        out["atr"] = _criterion(
            "atr",
            None,
            label="5-minute ATR target",
            value=None,
            limit=profile.target_intraday_5m_atr_pct,
            detail=(
                f"5-minute ATR target {profile.target_intraday_5m_atr_pct:.2f}% "
                "(similarity only, not a hard gate)."
            ),
            gate=False,
        )
        out["similarity"] = _criterion(
            "similarity",
            None,
            label="Similarity",
            value=similarity,
            limit=None,
            detail="Similarity was not scored.",
            gate=False,
        )
        return out
    out["adr"] = _criterion(
        "adr",
        True,
        label="ADR target",
        value=row.adr_pct,
        limit=profile.target_adr_pct,
        detail=(
            f"ADR {row.adr_pct:.2f}% vs target {profile.target_adr_pct:.2f}% "
            "(similarity only, not a hard gate)."
        ),
        gate=False,
    )
    out["atr"] = _criterion(
        "atr",
        True,
        label="5-minute ATR target",
        value=row.atr_5m_pct,
        limit=profile.target_intraday_5m_atr_pct,
        detail=(
            f"5-minute ATR {row.atr_5m_pct:.2f}% vs target {profile.target_intraday_5m_atr_pct:.2f}% "
            "(similarity only, not a hard gate)."
        ),
        gate=False,
    )
    out["similarity"] = _criterion(
        "similarity",
        True,
        label="Similarity",
        value=similarity,
        limit=None,
        detail=f"Similarity {similarity:.1f} of 100 from the DNA distance score.",
        gate=False,
    )
    return out


def _missing_criteria(profile: TargetDnaProfile, reasons: tuple[str, ...]) -> dict[str, dict]:
    """Criteria for a name that could not be measured (usually a cache miss)."""
    price_limit = {"min": profile.min_stock_price, "max": profile.max_stock_price}
    cache_failed = "cache" in reasons
    criteria = {
        "blacklist": _criterion(
            "blacklist",
            True if "blacklist" not in reasons else False,
            label="Blacklist",
            value="blacklist" in reasons,
            limit=False,
            detail=(
                "Blacklisted: this name is benched for poor fills."
                if "blacklist" in reasons
                else "Not blacklisted."
            ),
        ),
        "spread": _criterion(
            "spread",
            None,
            label="Spread cap",
            value=None,
            limit=profile.max_spread_pct,
            detail=f"Spread cap {profile.max_spread_pct:.4f}%. No spread was measured.",
        ),
        "dollar_volume": _criterion(
            "dollar_volume",
            None,
            label="Dollar-volume floor",
            value=None,
            limit=profile.min_dollar_volume,
            detail=(
                f"Dollar-volume floor {profile.min_dollar_volume:,.0f}. "
                "No dollar volume was measured."
            ),
        ),
        "price": _criterion(
            "price",
            None,
            label="Price band",
            value=None,
            limit=price_limit,
            detail=(
                f"Price band ${profile.min_stock_price:.2f}–${profile.max_stock_price:.2f}. "
                "No price was measured."
            ),
        ),
        "cache": _criterion(
            "cache",
            not cache_failed,
            label="Cache",
            value=not cache_failed,
            limit=True,
            detail=(
                "Missing bars or quotes, so the name could not be scored."
                if cache_failed
                else "Bars and quotes were available to score this name."
            ),
        ),
    }
    criteria["result"] = _result_criterion(list(reasons))
    return _with_similarity_criteria(criteria, profile, None, None)


def apply_dna_references(rows: list[dict], reference_symbols: list[str]) -> list[dict]:
    """Label template stocks. Similarity and pass or fail stay what assess_metrics computed."""
    refs = {str(symbol).strip().upper() for symbol in reference_symbols if str(symbol).strip()}
    for row in rows:
        row["dna_reference"] = str(row.get("symbol") or "").upper() in refs
    return rows


def select_for_trading(rows: list[dict], limit: int | None = None) -> list[dict]:
    """Rank every scored name by similarity. The optimizer walks this order."""
    del limit
    ranked = sorted(
        rows,
        key=lambda row: (
            row.get("similarity") is None,
            -(float(row["similarity"]) if row.get("similarity") is not None else 0.0),
            str(row.get("symbol") or ""),
        ),
    )
    for row in ranked:
        row.setdefault("selected", False)
    return ranked


def pick_stocks(
    settings: Settings,
    cache_dir: Path,
    *,
    symbols: list[str] | None = None,
    universe_loader=None,
    downloader=None,
    sessions: list[Session] | None = None,
    stats: dict[str, tuple[float | None, date | None]] | None = None,
    db_path: Path | None = None,
    today: date | None = None,
    on_progress=None,
) -> list[dict]:
    """Score every most-active name and every DNA reference. No optimizer search.

    A name that already has `simulation_days_per_stock` cached sessions is read
    from disk. Any other name is fetched for that many sessions only: minute
    bars, plus one quote for the spread. The 1-second quote tape is left for
    the optimizer. Rows are ranked by similarity. The optimizer walks that
    order and keeps a name only when its best day clears 0.5%.
    """
    from config.mode_profiles import log_manual_skip, manual_mode

    if manual_mode(settings):
        log_manual_skip("optimizer", entry="pick_stocks")
        return []
    profile = settings.target_dna_profile
    day_count = max(1, int(settings.simulation_days_per_stock))
    catalog = _paired_days(Path(cache_dir))
    distinct = sorted({day for days in catalog.values() for day in days})
    names = _pick_names(symbols, universe_loader, catalog, settings.reference_symbols)
    execution = stats
    if execution is None and db_path is not None and Path(db_path).exists():
        try:
            execution = _execution_stats(db_path)
        except sqlite3.Error:
            execution = {}
    execution = execution or {}
    measured: list[SymbolWindowMetrics] = []
    missing: list[str] = []
    as_of = today or (distinct[-1] if distinct else _today(settings))
    window: list[Session] | None = None if sessions is None else list(sessions)[-day_count:]
    finished = 0
    for symbol in names:
        if on_progress is not None:
            try:
                on_progress(symbol=symbol, day="", finished=finished)
            except Exception:
                pass
        have = catalog.get(symbol, set())
        if len(have) >= day_count:
            use = sorted(have)[-day_count:]
            try:
                measured.append(_measure_cached(Path(cache_dir), symbol, use))
                as_of = use[-1]
            except (OSError, ValueError, KeyError):
                missing.append(symbol)
            finished += 1
            continue
        if window is None and downloader is not None:
            window = list(downloader.recent_sessions(day_count))[-day_count:]
        if window is None:
            missing.append(symbol)
            finished += 1
            continue
        needed = [session for session in window if session.day not in have]
        try:
            if needed:
                downloader.ensure_pick([symbol], needed)
            measured.append(_measure_cached(Path(cache_dir), symbol, [session.day for session in window]))
            as_of = window[-1].day
        except (OSError, ValueError, KeyError, RuntimeError):
            missing.append(symbol)
        finished += 1
    gates = widen_source_gates(profile, measured, settings.reference_symbols)
    rows = [
        _assessment_row(row, gates)
        for row in assess_metrics(
            measured,
            profile,
            execution,
            today=as_of,
            reference_symbols=settings.reference_symbols,
        )
    ]
    for symbol in missing:
        rows.append(_empty_row(symbol, gates, ("cache",)))
    return select_for_trading(
        apply_dna_references(rows, settings.reference_symbols),
        max(1, int(settings.max_daily_stocks)),
    )


def candidate_pool(actives: list[str], reference_symbols: list[str]) -> list[str]:
    """Most-actives first, then every locked DNA reference that was not already listed."""
    ordered: list[str] = []
    seen: set[str] = set()
    for symbol in list(actives) + list(reference_symbols):
        name = str(symbol).strip().upper()
        if not name or name in seen:
            continue
        seen.add(name)
        ordered.append(name)
    return ordered


def _pick_names(
    symbols: list[str] | None,
    universe_loader,
    catalog: dict[str, set[date]],
    reference_symbols: list[str],
) -> list[str]:
    if symbols is not None:
        return [symbol.upper() for symbol in symbols]
    actives: list[str] = []
    if universe_loader is not None:
        try:
            actives = [str(symbol).upper() for symbol in universe_loader() if symbol]
        except Exception:
            actives = []
    names = candidate_pool(actives, reference_symbols)
    return names or sorted(catalog)


def _assessment_row(row: CandidateAssessment, profile: TargetDnaProfile) -> dict:
    reasons = tuple(row.reasons)
    criteria = row.criteria or _missing_criteria(profile, reasons)
    payload = _empty_row(row.symbol, profile, reasons, criteria=criteria)
    payload["similarity"] = row.similarity_score
    payload["passed"] = row.passed
    payload["status"] = "pass" if row.passed else "fail"
    if "result" in payload["criteria"]:
        payload["criteria"]["result"] = _result_criterion(reasons)
    metrics = row.metrics
    if metrics is None:
        return payload
    payload.update(
        {
            "adr_pct": metrics.adr_pct,
            "atr_5m_pct": metrics.atr_5m_pct,
            "spread_pct": metrics.average_spread_pct,
            "dollar_volume": metrics.median_dollar_volume,
            "price": metrics.last_price,
        }
    )
    return payload


def _empty_row(
    symbol: str,
    profile: TargetDnaProfile,
    reasons: tuple[str, ...],
    *,
    criteria: dict[str, dict] | None = None,
) -> dict:
    return {
        "symbol": symbol,
        "similarity": None,
        "passed": False,
        "status": "fail",
        "fail_reasons": list(reasons),
        "criteria": criteria if criteria is not None else _missing_criteria(profile, reasons),
        "adr_pct": None,
        "adr_target": profile.target_adr_pct,
        "atr_5m_pct": None,
        "atr_target": profile.target_intraday_5m_atr_pct,
        "spread_pct": None,
        "spread_cap": profile.max_spread_pct,
        "dollar_volume": None,
        "dollar_volume_floor": profile.min_dollar_volume,
        "price": None,
        "price_min": profile.min_stock_price,
        "price_max": profile.max_stock_price,
        "selected": False,
    }


def _paired_days(cache: Path) -> dict[str, set[date]]:
    found: dict[str, set[date]] = {}
    if not cache.exists():
        return found
    for folder in cache.iterdir():
        if not folder.is_dir():
            continue
        days: set[date] = set()
        for bars in folder.glob("*_bars.parquet"):
            try:
                day = date.fromisoformat(bars.name[:10])
            except ValueError:
                continue
            stamp = day.isoformat()
            if (folder / f"{stamp}_quotes_1s.parquet").exists() or (
                folder / f"{stamp}_quotes_pick.parquet"
            ).exists():
                days.add(day)
        if days:
            found[folder.name.upper()] = days
    return found


def _measure_cached(cache: Path, symbol: str, days: list[date]) -> SymbolWindowMetrics:
    bars = []
    quotes = []
    folder = cache / symbol
    for day in days:
        stamp = day.isoformat()
        bars.append(pd.read_parquet(folder / f"{stamp}_bars.parquet"))
        tape = folder / f"{stamp}_quotes_1s.parquet"
        sample = folder / f"{stamp}_quotes_pick.parquet"
        quotes.append(pd.read_parquet(tape if tape.exists() else sample))
    return metrics_for_symbol(symbol, bars, quotes)


def timezone_for(name: str | None):
    return ZoneInfo(name or "America/New_York")


def _today(settings: Settings) -> date:
    return datetime.now(timezone_for(settings.trading_hours.timezone)).date()


def _passes(row: SymbolWindowMetrics, profile: TargetDnaProfile) -> bool:
    reasons, _criteria = _gate_criteria(row, profile, blacklisted=False)
    return not reasons


def _distance(row: SymbolWindowMetrics, profile: TargetDnaProfile) -> float:
    parts = {
        "adr": _normalized(row.adr_pct, profile.target_adr_pct),
        "atr": _normalized(row.atr_5m_pct, profile.target_intraday_5m_atr_pct),
        "spread": _normalized(row.average_spread_pct, profile.max_spread_pct),
        "dollar_volume": _normalized(
            math.log10(max(row.median_dollar_volume, 1.0)),
            math.log10(max(profile.min_dollar_volume, 1.0)),
        ),
    }
    return sum(WEIGHTS[name] * value for name, value in parts.items())


def _normalized(actual: float, target: float) -> float:
    scale = max(abs(target), 1e-9)
    return min(1.0, abs(actual - target) / scale)


def _reliability_adjustment(stat: tuple[float | None, date | None] | None) -> float:
    """Map execution_reliability_score onto about +/- 10 similarity points.

    Values from 0 to 1 are treated as fractions. Larger values are already 0-100.
    """
    if stat is None or stat[0] is None:
        return 0.0
    raw = float(stat[0])
    score = raw * 100.0 if 0.0 <= raw <= 1.0 else raw
    score = min(100.0, max(0.0, score))
    return (score - 50.0) * 0.2


def _blacklisted(stat: tuple[float | None, date | None] | None, today: date) -> bool:
    if stat is None or stat[1] is None:
        return False
    return stat[1] > today


def explain_selection(hit: ScreenHit, profile: TargetDnaProfile) -> str:
    """Plain reason a name cleared the hard DNA filters. Numbers come from the hit."""
    row = hit.metrics
    return (
        f"{hit.symbol} passed the DNA filters because the spread {row.average_spread_pct:.4f}% "
        f"is inside the {profile.max_spread_pct:.4f}% cap, dollar volume {row.median_dollar_volume:,.0f} "
        f"clears the {profile.min_dollar_volume:,.0f} minimum, and the price {row.last_price:.2f} "
        f"sits between {profile.min_stock_price:.2f} and {profile.max_stock_price:.2f}. "
        f"ADR is {row.adr_pct:.2f}% against the {profile.target_adr_pct:.2f}% target and "
        f"5-minute ATR is {row.atr_5m_pct:.2f}% against the {profile.target_intraday_5m_atr_pct:.2f}% target. "
        f"Similarity is {hit.similarity_score:.1f}."
    )


def selection_payload(hit: ScreenHit, profile: TargetDnaProfile, text: str, source: str) -> dict:
    """JSON stored on daily_watchlist so the EOD report can quote the DNA numbers."""
    row = hit.metrics
    return {
        "text": text,
        "source": source,
        "breakdown": hit.breakdown,
        "why": explain_selection(hit, profile),
        "metrics": {
            "adr_pct": row.adr_pct,
            "atr_5m_pct": row.atr_5m_pct,
            "spread_pct": row.average_spread_pct,
            "dollar_volume": row.median_dollar_volume,
            "price": row.last_price,
        },
    }


def _breakdown(row: SymbolWindowMetrics, profile: TargetDnaProfile, score: float, adjustment: float) -> str:
    sign = "+" if adjustment >= 0 else ""
    return (
        f"{row.symbol} similarity {score:.1f} | "
        f"ADR {row.adr_pct:.2f}% vs {profile.target_adr_pct:.2f}% | "
        f"5m ATR {row.atr_5m_pct:.2f}% vs {profile.target_intraday_5m_atr_pct:.2f}% | "
        f"spread {row.average_spread_pct:.4f}% vs max {profile.max_spread_pct:.4f}% | "
        f"dollar volume {row.median_dollar_volume:,.0f} vs min {profile.min_dollar_volume:,.0f} | "
        f"price {row.last_price:.2f} in [{profile.min_stock_price:.2f}, {profile.max_stock_price:.2f}] | "
        f"reliability {sign}{adjustment:.1f}"
    )


def _execution_stats(db_path) -> dict[str, tuple[float | None, date | None]]:
    if db_path is None:
        return {}
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT symbol, execution_reliability_score, blacklisted_until FROM symbol_execution_stats"
        ).fetchall()
    finally:
        conn.close()
    stats: dict[str, tuple[float | None, date | None]] = {}
    for symbol, score, until in rows:
        stats[str(symbol).upper()] = (score, _as_date(until))
    return stats


def _as_date(value) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    text = str(value)[:10]
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None
