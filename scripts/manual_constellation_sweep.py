#!/usr/bin/env python3
"""Wide replay-only parameter sweep for manual symbols (no settings writes)."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from dataclasses import asdict
from datetime import date
from pathlib import Path

from config.config_manager import Settings, load_settings
from data_engine.downloader import DataDownloader
from optimizer.daily_trainer import (
    _cached_days,
    _load_pairs,
    _session_lanes,
    _sim_account,
)
from optimizer.manual_replay import (
    _ensure_tape_for_manual_replay,
    _params_dict_for_symbol,
    _replay_sessions,
)
from optimizer.replay_whatif import ReplayWhatIf, attach_replay_whatif
from optimizer.simulator import SimPhysics, sim_params_from_mapping, simulate_session

SYMBOLS_DEFAULT = ["BE", "NBIS", "AAOI", "CRCL"]


def _metrics(trades: list) -> dict:
    closed = [t for t in trades if t.exit_time is not None]
    if not closed:
        return {
            "trades": 0,
            "pnl_usd": 0.0,
            "win_rate": None,
            "max_drawdown_usd": 0.0,
            "daily_pnl_std": 0.0,
            "worst_day_pnl": 0.0,
        }
    pnl = sum(float(t.pnl_usd) for t in closed)
    wins = sum(1 for t in closed if float(t.pnl_usd) > 0)
    by_day: dict[str, float] = defaultdict(float)
    for t in closed:
        by_day[t.day.isoformat()] += float(t.pnl_usd)
    daily = [by_day[d] for d in sorted(by_day)]
    peak = 0.0
    equity = 0.0
    max_dd = 0.0
    for t in sorted(closed, key=lambda x: (x.exit_time or x.entry_time)):
        equity += float(t.pnl_usd)
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
    return {
        "trades": len(closed),
        "pnl_usd": round(pnl, 2),
        "win_rate": round(wins / len(closed), 3),
        "max_drawdown_usd": round(max_dd, 2),
        "daily_pnl_std": round(statistics.pstdev(daily), 2) if len(daily) > 1 else 0.0,
        "worst_day_pnl": round(min(daily), 2) if daily else 0.0,
    }


def _by_symbol(trades: list) -> dict[str, dict]:
    out: dict[str, list] = defaultdict(list)
    for t in trades:
        out[t.symbol].append(t)
    return {sym: _metrics(out[sym]) for sym in sorted(out)}


def replay_watchlist(
    cache: Path,
    catalog,
    symbols: list[str],
    days: list[date],
    params_by_symbol: dict[str, dict],
    settings: Settings,
) -> list:
    physics = SimPhysics.from_settings(settings)
    loaded = _load_pairs(cache, catalog, symbols, days)
    account = _sim_account(settings, False, None)
    lanes_params = [(s, sim_params_from_mapping(params_by_symbol[s])) for s in symbols]
    trades: list = []
    for day in days:
        lanes = _session_lanes(loaded, day, [], lanes_params)
        if lanes is None:
            continue
        session = simulate_session(lanes, physics, settings, day, account=account)
        trades.extend(t for t in session.trades if t.exit_time is not None)
    return trades


def sample_trial(rng: random.Random) -> dict:
    windows = [
        (None, None),
        ("10:00", "15:30"),
        ("09:45", "12:30"),
        ("10:30", "14:00"),
    ]
    w = rng.choice(windows)
    return {
        "trade_params": {
            "initial_stop_offset_pct": rng.choice([0.10, 0.15, 0.20, 0.25, 0.30, 0.35]),
            "trailing_step_pct": rng.choice([0.10, 0.15, 0.20, 0.25]),
            "stop_update_delay_sec": rng.choice([1, 2, 3, 5]),
            "min_rvol": rng.choice([0.85, 1.0, 1.1, 1.2, 1.25, 1.35]),
            "overextension_pct": rng.choice([2.0, 2.5, 3.0, 3.5]),
            "timeframe": rng.choice(["3m", "5m", "10m"]),
            "open_buffer_mins": rng.choice([5, 10, 15]),
        },
        "max_trades_per_day": rng.choice([6, 8, 12, 20]),
        "whatif": {
            "stop_cooldown_min": rng.choice([0, 5, 10, 15, 30]),
            "max_trades_per_symbol_per_day": rng.choice([None, 3, 5, 8, 12]),
            "sides": rng.choice(["both", "both", "both", "long", "short"]),
            "entry_start_et": w[0],
            "entry_end_et": w[1],
        },
    }


def stability_score(oos: dict, is_: dict) -> float:
    gap = max(0.0, float(is_["pnl_usd"]) - float(oos["pnl_usd"]))
    return (
        float(oos["pnl_usd"])
        - 0.35 * gap
        - 1.5 * float(oos.get("daily_pnl_std") or 0)
        + 0.25 * float(oos.get("worst_day_pnl") or 0)
    )


def run_trial(
    base: Settings,
    symbols: list[str],
    cache: Path,
    catalog,
    days_is: list[date],
    days_oos: list[date],
    trial: dict,
) -> dict:
    whatif = ReplayWhatIf(**trial["whatif"])
    settings = attach_replay_whatif(
        base.model_copy(update={"max_trades_per_day": int(trial["max_trades_per_day"])}),
        whatif,
    )
    params_by = {
        s: {**_params_dict_for_symbol(base, s, None), **trial["trade_params"]} for s in symbols
    }
    is_trades = replay_watchlist(cache, catalog, symbols, days_is, params_by, settings)
    oos_trades = replay_watchlist(cache, catalog, symbols, days_oos, params_by, settings)
    is_m = _metrics(is_trades)
    oos_m = _metrics(oos_trades)
    return {
        "params": trial,
        "is": is_m,
        "oos": oos_m,
        "is_by_symbol": _by_symbol(is_trades),
        "oos_by_symbol": _by_symbol(oos_trades),
        "stability_score": round(stability_score(oos_m, is_m), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-days", type=int, default=10)
    parser.add_argument("--oos-days", type=int, default=3)
    parser.add_argument("--trials", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("logs/manual_constellation_sweep.json"))
    parser.add_argument("--cache", type=Path, default=Path("data_cache"))
    args = parser.parse_args()

    base = load_settings(Path("config/settings.yaml"))
    symbols = SYMBOLS_DEFAULT
    rng = random.Random(args.seed)
    cache = args.cache
    engine = DataDownloader(cache_dir=cache, log_dir=Path("logs"))
    days = _replay_sessions(engine, args.replay_days)
    if len(days) < args.oos_days + 3:
        raise SystemExit(f"Need at least {args.oos_days + 3} sessions, got {len(days)}")
    _ensure_tape_for_manual_replay(engine, symbols, days, log_dir=Path("logs"))
    catalog = _cached_days(cache)
    days_oos = days[-args.oos_days :]
    days_is = days[: -args.oos_days]

    fixed = [
        {
            "label": "baseline_saved",
            "trade_params": {},
            "max_trades_per_day": base.max_trades_per_day,
            "whatif": asdict(ReplayWhatIf()),
        },
        {
            "label": "stop0.30_rvol1.2",
            "trade_params": {"initial_stop_offset_pct": 0.30, "min_rvol": 1.2},
            "max_trades_per_day": base.max_trades_per_day,
            "whatif": asdict(ReplayWhatIf()),
        },
        {
            "label": "stop0.30_rvol1.2_trail0.15",
            "trade_params": {
                "initial_stop_offset_pct": 0.30,
                "min_rvol": 1.2,
                "trailing_step_pct": 0.15,
            },
            "max_trades_per_day": base.max_trades_per_day,
            "whatif": asdict(ReplayWhatIf()),
        },
        {
            "label": "stop0.30_rvol1.2_cool15_cap5",
            "trade_params": {"initial_stop_offset_pct": 0.30, "min_rvol": 1.2},
            "max_trades_per_day": base.max_trades_per_day,
            "whatif": asdict(
                ReplayWhatIf(stop_cooldown_min=15, max_trades_per_symbol_per_day=5)
            ),
        },
    ]
    results = []
    for item in fixed:
        trial = {
            "trade_params": item["trade_params"],
            "max_trades_per_day": item["max_trades_per_day"],
            "whatif": item["whatif"],
        }
        row = run_trial(base, symbols, cache, catalog, days_is, days_oos, trial)
        row["label"] = item["label"]
        results.append(row)

    for i in range(args.trials):
        trial = sample_trial(rng)
        row = run_trial(base, symbols, cache, catalog, days_is, days_oos, trial)
        row["label"] = f"random_{i}"
        results.append(row)

    ranked = sorted(results, key=lambda r: (r["stability_score"], r["oos"]["pnl_usd"]), reverse=True)
    payload = {
        "symbols": symbols,
        "all_sessions": [d.isoformat() for d in days],
        "in_sample_sessions": [d.isoformat() for d in days_is],
        "out_of_sample_sessions": [d.isoformat() for d in days_oos],
        "trial_count": len(results),
        "ranked_top20": ranked[:20],
        "baseline": next(r for r in results if r.get("label") == "baseline_saved"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "top5": [r["label"] for r in ranked[:5]]}))


if __name__ == "__main__":
    main()