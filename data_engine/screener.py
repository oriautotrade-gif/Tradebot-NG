"""Rank a capped liquid universe against the locked DNA profile."""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime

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
    hits: list[ScreenHit] = []
    for row in rows:
        if _blacklisted(execution.get(row.symbol), as_of):
            continue
        if not _passes(row, profile):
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


def timezone_for(name: str | None):
    return ZoneInfo(name or "America/New_York")


def _today(settings: Settings) -> date:
    return datetime.now(timezone_for(settings.trading_hours.timezone)).date()


def _passes(row: SymbolWindowMetrics, profile: TargetDnaProfile) -> bool:
    return (
        row.average_spread_pct <= profile.max_spread_pct
        and row.median_dollar_volume >= profile.min_dollar_volume
        and profile.min_stock_price <= row.last_price <= profile.max_stock_price
    )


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
