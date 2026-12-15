#!/usr/bin/env python3
"""Compare trailing-stop policies via manual-replay tape (no live orders)."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.config_manager import load_settings, finalize_settings  # noqa: E402
from config.mode_profiles import manual_params_for_symbol, resolve_watchlist_symbols  # noqa: E402
from data_engine.downloader import DataDownloader  # noqa: E402
from optimizer.daily_trainer import (  # noqa: E402
    _cached_days,
    _replay_symbol_days,
    _resolve_cache,
    _sim_account,
)
from optimizer import simulator as sim  # noqa: E402


@dataclass
class PolicyResult:
    name: str
    trades: list = field(default_factory=list)
    peak_mfe_usd: list = field(default_factory=list)
    giveback_usd: list = field(default_factory=list)

    def summarize(self, start_equity: float) -> dict:
        if not self.trades:
            return {"name": self.name, "trades": 0}
        pnls = [float(t.pnl_usd or 0) for t in self.trades]
        wins = sum(1 for p in pnls if p > 0)
        equity = start_equity
        peak_eq = equity
        max_dd = 0.0
        for p in pnls:
            equity += p
            peak_eq = max(peak_eq, equity)
            max_dd = max(max_dd, peak_eq - equity)
        gb = self.giveback_usd
        return {
            "name": self.name,
            "trades": len(pnls),
            "pnl_usd": round(sum(pnls), 2),
            "max_drawdown_usd": round(max_dd, 2),
            "win_rate_pct": round(wins / len(pnls) * 100, 1),
            "avg_giveback_usd": round(sum(gb) / len(gb), 2) if gb else 0.0,
        }


_ORIG_ARM_TRAIL = sim._arm_trail


def _baseline_trail(position, now, bid, ask, step, latency):
    _ORIG_ARM_TRAIL(position, now, bid, ask, step, latency)


def _tiered_trail(
    position,
    now,
    bid,
    ask,
    latency,
    *,
    initial_offset_pct: float,
    floor_offset_pct: float,
    tier_profit_pct: float,
):
    """Profit-tiered: offset shrinks linearly to floor as MFE grows."""
    if position["side"] == "long":
        position["extreme"] = max(position["extreme"], bid)
        g = position["extreme"] / position["entry"] - 1.0
        g_pct = g * 100.0
    else:
        position["extreme"] = min(position["extreme"], ask)
        g = position["entry"] / position["extreme"] - 1.0 if position["extreme"] > 0 else 0.0
        g_pct = g * 100.0
    scale = max(0.0, 1.0 - g_pct / max(tier_profit_pct, 1e-6))
    d_eff = max(floor_offset_pct, initial_offset_pct * scale) / 100.0
    if position["side"] == "long":
        proposed = round(position["extreme"] * (1.0 - d_eff), 2)
    else:
        proposed = round(position["extreme"] * (1.0 + d_eff), 2)
    _maybe_pending_stop(position, now, bid, ask, proposed, latency)
    _track_mfe(position, bid, ask)


def _ratchet_trail(
    position,
    now,
    bid,
    ask,
    latency,
    *,
    initial_offset_pct: float,
    max_giveback_pct: float,
    lock_frac: float,
):
    """Lock a fraction of peak profit; stop never below entry + locked gain."""
    if position["side"] == "long":
        position["extreme"] = max(position["extreme"], bid)
        g = position["extreme"] / position["entry"] - 1.0
        g_pct = g * 100.0
        floor_stop = round(position["entry"] * (1.0 - initial_offset_pct / 100.0), 2)
        if g_pct <= 0:
            proposed = floor_stop
        else:
            locked_pct = max(0.0, g_pct * lock_frac - max_giveback_pct)
            proposed = round(position["entry"] * (1.0 + locked_pct / 100.0), 2)
            proposed = max(proposed, floor_stop)
    else:
        position["extreme"] = min(position["extreme"], ask)
        g = position["entry"] / position["extreme"] - 1.0 if position["extreme"] > 0 else 0.0
        g_pct = g * 100.0
        floor_stop = round(position["entry"] * (1.0 + initial_offset_pct / 100.0), 2)
        if g_pct <= 0:
            proposed = floor_stop
        else:
            locked_pct = max(0.0, g_pct * lock_frac - max_giveback_pct)
            proposed = round(position["entry"] * (1.0 - locked_pct / 100.0), 2)
            proposed = min(proposed, floor_stop) if floor_stop else proposed
    _maybe_pending_stop(position, now, bid, ask, proposed, latency)
    _track_mfe(position, bid, ask)


def _atr_trail(
    position,
    now,
    bid,
    ask,
    latency,
    *,
    initial_offset_pct: float,
    atr_mult: float,
    atr_pct: float,
    tighten_at_pct: float,
):
    """Distance = ATR% * mult, shrinks half distance once MFE exceeds tighten_at."""
    atr_frac = atr_pct / 100.0
    if position["side"] == "long":
        position["extreme"] = max(position["extreme"], bid)
        g_pct = (position["extreme"] / position["entry"] - 1.0) * 100.0
        dist = atr_mult * atr_frac
        if g_pct >= tighten_at_pct:
            dist *= 0.5
        dist = max(dist, initial_offset_pct / 100.0 * 0.25)
        proposed = round(position["extreme"] * (1.0 - dist), 2)
    else:
        position["extreme"] = min(position["extreme"], ask)
        g_pct = (position["entry"] / position["extreme"] - 1.0) * 100.0 if position["extreme"] > 0 else 0.0
        dist = atr_mult * atr_frac
        if g_pct >= tighten_at_pct:
            dist *= 0.5
        dist = max(dist, initial_offset_pct / 100.0 * 0.25)
        proposed = round(position["extreme"] * (1.0 + dist), 2)
    _maybe_pending_stop(position, now, bid, ask, proposed, latency)
    _track_mfe(position, bid, ask)


def _maybe_pending_stop(position, now, bid, ask, proposed, latency):
    if not sim._stop_improves(position["side"], position["stop"], proposed):
        return
    if abs(proposed - position["stop"]) < 0.005:
        return
    position["pending_stop"] = proposed
    if position["pending_stop_time"] is None:
        delay = int(position["trade"].params_snapshot["stop_update_delay_sec"])
        position["pending_stop_time"] = now + timedelta(seconds=delay) + latency


def _track_mfe(position, bid, ask):
    trade = position["trade"]
    qty = float(trade.qty or 0)
    if qty <= 0:
        return
    if position["side"] == "long":
        mfe = (position["extreme"] - trade.entry_price) * qty
    else:
        mfe = (trade.entry_price - position["extreme"]) * qty
    position["peak_mfe_usd"] = max(float(position.get("peak_mfe_usd") or 0.0), mfe)


def _patch_trail(policy_name: str, settings, params_map: dict):
    def hook(position, now, bid, ask, step, latency):
        p = position["trade"].params_snapshot
        initial = float(p["initial_stop_offset_pct"])
        if policy_name == "baseline":
            _baseline_trail(position, now, bid, ask, step, latency)
        elif policy_name == "tiered":
            _tiered_trail(
                position,
                now,
                bid,
                ask,
                latency,
                initial_offset_pct=initial,
                floor_offset_pct=0.08,
                tier_profit_pct=0.45,
            )
        elif policy_name == "ratchet":
            _ratchet_trail(
                position,
                now,
                bid,
                ask,
                latency,
                initial_offset_pct=initial,
                max_giveback_pct=0.12,
                lock_frac=0.55,
            )
        elif policy_name == "atr":
            atr_pct = float(settings.target_dna_profile.target_intraday_5m_atr_pct)
            _atr_trail(
                position,
                now,
                bid,
                ask,
                latency,
                initial_offset_pct=initial,
                atr_mult=2.2,
                atr_pct=atr_pct,
                tighten_at_pct=0.35,
            )
        _track_mfe(position, bid, ask)

    sim._arm_trail = hook  # type: ignore[assignment]


_orig_close = sim._close_position
_orig_record = sim._record_close
_GIVEBACK: list[float] = []


def _close_with_mfe(position, now, bid, ask, slip, reason):
    peak = float(position.get("peak_mfe_usd") or 0.0)
    _orig_close(position, now, bid, ask, slip, reason)
    position["trade"].__dict__["_peak_mfe_usd"] = peak


def _record_with_giveback(state, trade, risk, session, *, settings=None):
    peak = float((state.get("position") or {}).get("peak_mfe_usd") or trade.__dict__.get("_peak_mfe_usd") or 0.0)
    realized = float(trade.pnl_usd or 0.0)
    _GIVEBACK.append(max(0.0, peak - realized))
    _orig_record(state, trade, risk, session, settings=settings)


def main() -> None:
    settings = finalize_settings(load_settings(ROOT / "config" / "settings.yaml"))
    symbols = resolve_watchlist_symbols(settings)[:4]
    replay_days = 10
    cache = _resolve_cache(False)
    engine = DataDownloader(cache_dir=cache, log_dir=ROOT / "logs")
    days = [s.day for s in engine.recent_sessions(replay_days)]
    catalog = _cached_days(cache)
    policies = ["baseline", "tiered", "ratchet", "atr"]
    summaries = []
    sim._close_position = _close_with_mfe
    sim._record_close = _record_with_giveback  # type: ignore[assignment]
    orig_open = sim._open_position

    def open_with_mfe(*args, **kwargs):
        pos = orig_open(*args, **kwargs)
        pos["peak_mfe_usd"] = 0.0
        return pos

    sim._open_position = open_with_mfe  # type: ignore[assignment]

    for name in policies:
        global _GIVEBACK
        _GIVEBACK = []
        account = _sim_account(settings, False, None)
        _patch_trail(name, settings, {})
        kept = [(s, manual_params_for_symbol(settings, s)) for s in symbols]
        trades = []
        for symbol in symbols:
            params = manual_params_for_symbol(settings, symbol)
            peers = [(n, p) for n, p in kept if n != symbol]
            closed, _ = _replay_symbol_days(
                cache, catalog, symbol, days, params, settings, kept=peers, account=account
            )
            trades.extend(closed)
        pr = PolicyResult(name=name, trades=trades, giveback_usd=list(_GIVEBACK))
        summaries.append(pr.summarize(account.equity))
    print(json.dumps({"symbols": symbols, "days": [d.isoformat() for d in days], "results": summaries}, indent=2))


if __name__ == "__main__":
    main()