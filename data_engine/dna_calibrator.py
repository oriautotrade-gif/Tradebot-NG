"""Explicit DNA calibration. Importing this module does not download or write."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from config.config_manager import (
    DEFAULT_SETTINGS_PATH,
    Settings,
    TargetDnaProfile,
    load_settings,
    update_settings,
)
from data_engine.downloader import DataDownloader, Session
from data_engine.metrics import SymbolWindowMetrics, median, metrics_for_symbol

DEFAULT_DAYS = 10


@dataclass(frozen=True)
class CalibrationResult:
    per_stock: dict[str, SymbolWindowMetrics]
    profile: TargetDnaProfile


def aggregate_profile(rows: list[SymbolWindowMetrics], calibrated_at: str) -> TargetDnaProfile:
    if not rows:
        raise ValueError("calibration needs at least one symbol")
    return TargetDnaProfile(
        calibrated_at=calibrated_at,
        calibrated_from_symbols=[row.symbol for row in rows],
        target_adr_pct=median([row.adr_pct for row in rows]),
        target_intraday_5m_atr_pct=median([row.atr_5m_pct for row in rows]),
        min_dollar_volume=int(math.floor(median([row.median_dollar_volume for row in rows]))),
        max_spread_pct=median([row.average_spread_pct for row in rows]),
        min_stock_price=min(row.min_price for row in rows),
        max_stock_price=max(row.max_price for row in rows),
    )


def calibrate(
    settings_path: Path,
    *,
    days: int = DEFAULT_DAYS,
    symbols: list[str] | None = None,
    sessions: list[Session] | None = None,
    downloader: DataDownloader | None = None,
    calibrated_at: str | None = None,
) -> CalibrationResult:
    """Measure reference DNA and atomically replace target_dna_profile.

    This is not called by the daily runner. Pass an explicit settings path.
    """
    if days < 1:
        raise ValueError("days must be positive")
    engine = downloader or DataDownloader(settings_path=settings_path)
    settings = load_settings(settings_path)
    from config.mode_profiles import log_manual_skip, manual_mode

    if manual_mode(settings):
        log_manual_skip("optimizer", entry="calibrate")
        raise RuntimeError("skipped: manual mode")
    chosen = [symbol.upper() for symbol in (symbols or settings.reference_symbols)]
    window = sessions if sessions is not None else engine.recent_sessions(days)
    if len(window) < 1:
        raise ValueError("no sessions to calibrate")
    per_stock: dict[str, SymbolWindowMetrics] = {}
    for symbol in chosen:
        engine.ensure([symbol], window)
        bars = [engine.load_bars(symbol, session.day) for session in window]
        quotes = [engine.load_quotes(symbol, session.day) for session in window]
        per_stock[symbol] = metrics_for_symbol(symbol, bars, quotes)
    stamp = calibrated_at or datetime.now(timezone.utc).isoformat()
    profile = aggregate_profile(list(per_stock.values()), stamp)
    _write_profile(settings_path, settings, profile)
    return CalibrationResult(per_stock=per_stock, profile=profile)


def _write_profile(path: Path, settings: Settings, profile: TargetDnaProfile) -> None:
    auto = settings.automatic_profile.model_dump()
    auto["target_dna_profile"] = profile.model_dump()
    update_settings(
        path,
        {"automatic_profile": auto},
        source="dna_calibrator",
        actor="calibrate",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate target_dna_profile from reference symbols. Not part of the daily run."
    )
    parser.add_argument("--settings", default=str(DEFAULT_SETTINGS_PATH))
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS)
    parser.add_argument("--symbols", nargs="*")
    args = parser.parse_args(argv)
    result = calibrate(
        Path(args.settings),
        days=args.days,
        symbols=args.symbols,
    )
    profile = result.profile
    print(f"calibrated_at={profile.calibrated_at}")
    print(f"symbols={','.join(profile.calibrated_from_symbols)}")
    print(f"target_adr_pct={profile.target_adr_pct:.4f}")
    print(f"target_intraday_5m_atr_pct={profile.target_intraday_5m_atr_pct:.4f}")
    print(f"min_dollar_volume={profile.min_dollar_volume}")
    print(f"max_spread_pct={profile.max_spread_pct:.4f}")
    print(f"price={profile.min_stock_price:.2f}..{profile.max_stock_price:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
