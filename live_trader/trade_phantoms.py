"""Detect and remove partial reconcile rows that duplicate a real engine-sized trade."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from db.database import connect
from utils.logger import emit_log


def _params_dict(payload) -> dict:
    if not payload:
        return {}
    try:
        raw = json.loads(payload)
    except json.JSONDecodeError:
        return {}
    return raw if isinstance(raw, dict) else {}


def is_phantom_partial_reconcile_row(
    *,
    trade_id: str | None,
    params_snapshot_json: str | None = None,
    entry_sizing_equity,
    reconciled_entry: bool | None = None,
) -> bool:
    """True for dashboard reconcile adopts of a partial broker snapshot (not engine-sized)."""
    if entry_sizing_equity is not None and float(entry_sizing_equity) > 0:
        return False
    tid = str(trade_id or "")
    if "-reconcile-" not in tid:
        return False
    if reconciled_entry is None:
        meta = _params_dict(params_snapshot_json)
        reconciled_entry = meta.get("reconciled_entry")
        if reconciled_entry is None:
            return True
    return bool(reconciled_entry)


def _entry_epoch(entry_time) -> float | None:
    if not entry_time:
        return None
    try:
        when = datetime.fromisoformat(str(entry_time).replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.timestamp()


def _find_engine_sibling(
    rows: list[dict],
    phantom: dict,
    *,
    window_sec: float = 900.0,
    min_qty_ratio: float = 2.0,
) -> dict | None:
    sym = str(phantom.get("symbol", "")).upper()
    p_qty = float(phantom.get("qty") or 0.0)
    p_ts = _entry_epoch(phantom.get("entry_time"))
    best = None
    for row in rows:
        if str(row.get("symbol", "")).upper() != sym:
            continue
        if row.get("trade_id") == phantom.get("trade_id"):
            continue
        if is_phantom_partial_reconcile_row(
            trade_id=row.get("trade_id"),
            params_snapshot_json=row.get("params_snapshot_json"),
            entry_sizing_equity=row.get("entry_sizing_equity"),
        ):
            continue
        eq = row.get("entry_sizing_equity")
        if eq is None or float(eq) <= 0:
            continue
        qty = float(row.get("qty") or 0.0)
        if qty < p_qty * min_qty_ratio:
            continue
        ts = _entry_epoch(row.get("entry_time"))
        if p_ts is not None and ts is not None and abs(ts - p_ts) > window_sec:
            continue
        best = row
        break
    return best


def summarize_win_rate(rows: list[dict]) -> dict[str, int | float | None]:
    """Win = strictly positive ``pnl_usd``; breakeven and missing PnL excluded from denominator."""
    scored: list[dict] = []
    for row in rows:
        pnl = row.get("pnl_usd")
        if pnl is None:
            continue
        scored.append(row)
    total = len(scored)
    if total == 0:
        return {"pct": None, "wins": 0, "total": 0}
    wins = sum(1 for row in scored if float(row["pnl_usd"]) > 0)
    return {"pct": round(wins / total * 100.0), "wins": wins, "total": total}


def filter_phantom_session_trades(rows: list[dict]) -> list[dict]:
    """Drop phantom reconcile rows when a real sized trade exists for the same symbol."""
    phantoms = [
        r
        for r in rows
        if is_phantom_partial_reconcile_row(
            trade_id=r.get("trade_id"),
            entry_sizing_equity=r.get("entry_sizing_equity"),
        )
    ]
    if not phantoms:
        return rows
    drop_ids = set()
    for phantom in phantoms:
        if _find_engine_sibling(rows, phantom) is not None:
            drop_ids.add(phantom.get("trade_id"))
    if not drop_ids:
        return rows
    return [r for r in rows if r.get("trade_id") not in drop_ids]


def collapse_phantom_reconcile_trades(db_path: Path, *, log_dir=None) -> int:
    """Delete phantom reconcile rows superseded by an engine trade (same symbol, ~same time)."""
    if not db_path.exists():
        return 0
    conn = connect(db_path)
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT trade_id, symbol, qty, entry_time, entry_sizing_equity, params_snapshot_json
                FROM trades
                WHERE mode IN ('paper', 'live')
                """
            ).fetchall()
        ]
    finally:
        conn.close()
    removed = 0
    for phantom in rows:
        if not is_phantom_partial_reconcile_row(
            trade_id=phantom.get("trade_id"),
            params_snapshot_json=phantom.get("params_snapshot_json"),
            entry_sizing_equity=phantom.get("entry_sizing_equity"),
        ):
            continue
        if _find_engine_sibling(rows, phantom) is None:
            continue
        conn = connect(db_path)
        try:
            conn.execute("DELETE FROM trade_events WHERE trade_id = ?", (phantom["trade_id"],))
            conn.execute("DELETE FROM trades WHERE trade_id = ?", (phantom["trade_id"],))
            conn.commit()
        finally:
            conn.close()
        removed += 1
        emit_log(
            "live_trader",
            "INFO",
            "removed phantom reconcile trade row",
            symbol=str(phantom.get("symbol", "")),
            event_type="phantom_reconcile_removed",
            context={"trade_id": phantom["trade_id"], "qty": phantom.get("qty")},
            log_dir=log_dir,
        )
    return removed