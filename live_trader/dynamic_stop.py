"""Profit-tiered and step trailing stop proposals (shared live + simulator)."""

from __future__ import annotations

from typing import Any, Mapping


def _param(params: Mapping[str, Any], key: str, default: Any) -> Any:
    return params.get(key, default)


def favorable_gain_pct(side: str, entry: float, extreme: float) -> float:
    if entry <= 0 or extreme <= 0:
        return 0.0
    if side == "long":
        return max(0.0, (extreme / entry - 1.0) * 100.0)
    return max(0.0, (entry / extreme - 1.0) * 100.0)


def effective_tier_offset_pct(
    g_pct: float,
    *,
    initial_stop_offset_pct: float,
    tier_full_profit_pct: float,
    min_stop_offset_pct: float,
) -> float:
    tier_full = max(float(tier_full_profit_pct), 1e-6)
    scale = max(0.0, 1.0 - g_pct / tier_full)
    floor = float(min_stop_offset_pct)
    initial = float(initial_stop_offset_pct)
    return max(floor, initial * scale)


def propose_step_trail_stop(
    side: str,
    entry: float,
    extreme: float,
    steps_armed: int,
    trailing_step_pct: float,
) -> float | None:
    step = float(trailing_step_pct) / 100.0
    if step <= 0 or entry <= 0 or steps_armed <= 0:
        return None
    moved = (steps_armed - 1) * step
    if side == "long":
        return round(entry * (1.0 + moved), 2)
    return round(entry * (1.0 - moved), 2)


def propose_tiered_stop_from_extreme(
    side: str,
    entry: float,
    extreme: float,
    params: Mapping[str, Any],
) -> float | None:
    if extreme <= 0 or entry <= 0:
        return None
    g_pct = favorable_gain_pct(side, entry, extreme)
    d_eff = effective_tier_offset_pct(
        g_pct,
        initial_stop_offset_pct=float(_param(params, "initial_stop_offset_pct", 0.3)),
        tier_full_profit_pct=float(_param(params, "tier_full_profit_pct", 0.45)),
        min_stop_offset_pct=float(_param(params, "min_stop_offset_pct", 0.08)),
    )
    frac = d_eff / 100.0
    if side == "long":
        return round(extreme * (1.0 - frac), 2)
    return round(extreme * (1.0 + frac), 2)


def combine_hybrid_stop(side: str, step_stop: float | None, tier_stop: float | None) -> float | None:
    if step_stop is None and tier_stop is None:
        return None
    if step_stop is None:
        return tier_stop
    if tier_stop is None:
        return step_stop
    if side == "long":
        return max(step_stop, tier_stop)
    return min(step_stop, tier_stop)


def stop_improves(side: str, current: float, proposed: float) -> bool:
    if side == "long":
        return proposed > current
    return proposed < current


def propose_profit_lock_stop(side: str, entry: float, lock_profit_pct: float) -> float | None:
    """Stop price that locks ``lock_profit_pct`` open profit from entry."""
    if entry <= 0:
        return None
    lock = float(lock_profit_pct) / 100.0
    if side == "long":
        return round(entry * (1.0 + lock), 2)
    return round(entry * (1.0 - lock), 2)


def propose_dynamic_stop(
    side: str,
    entry: float,
    extreme: float,
    steps_armed: int,
    params: Mapping[str, Any],
) -> float | None:
    """Hybrid tiered + step trail. Mode ``off`` uses step trail only."""
    mode = str(_param(params, "dynamic_stop_mode", "off") or "off").lower()
    if mode == "profit_lock":
        arm = float(_param(params, "profit_lock_arm_pct", 0.7))
        lock = float(_param(params, "profit_lock_pct", 0.7))
        if favorable_gain_pct(side, entry, extreme) < arm:
            return None
        lock_stop = propose_profit_lock_stop(side, entry, lock)
        step_stop = propose_step_trail_stop(
            side,
            entry,
            extreme,
            steps_armed,
            float(_param(params, "trailing_step_pct", 0.2)),
        )
        return combine_hybrid_stop(side, step_stop, lock_stop)
    step_stop = propose_step_trail_stop(
        side,
        entry,
        extreme,
        steps_armed,
        float(_param(params, "trailing_step_pct", 0.2)),
    )
    if mode != "tiered":
        return step_stop
    tier_stop = propose_tiered_stop_from_extreme(side, entry, extreme, params)
    return combine_hybrid_stop(side, step_stop, tier_stop)