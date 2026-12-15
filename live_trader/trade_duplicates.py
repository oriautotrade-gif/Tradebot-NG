"""Collapse duplicate closed trades from twin entry orders (same symbol, ~2x qty)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from db.database import connect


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


def find_twin_entry_duplicate_ids(rows: list[dict], *, window_sec: float = 180.0) -> set[str]:
    """Drop the smaller row when two same-side exits share an entry window and ~2:1 qty ratio."""
    drop: set[str] = set()
    by_sym: dict[str, list[dict]] = {}
    for row in rows:
        by_sym.setdefault(str(row.get("symbol", "")).upper(), []).append(row)
    for grp in by_sym.values():
        ordered = sorted(grp, key=lambda r: _entry_epoch(r.get("entry_time")) or 0.0)
        for i, a in enumerate(ordered):
            if a.get("trade_id") in drop:
                continue
            for b in ordered[i + 1 :]:
                if b.get("trade_id") in drop:
                    continue
                if str(a.get("side")) != str(b.get("side")):
                    continue
                ta, tb = _entry_epoch(a.get("entry_time")), _entry_epoch(b.get("entry_time"))
                if ta is None or tb is None or abs(ta - tb) > window_sec:
                    continue
                qa, qb = float(a.get("qty") or 0), float(b.get("qty") or 0)
                if qa <= 0 or qb <= 0:
                    continue
                ratio = max(qa, qb) / min(qa, qb)
                eq = float(a.get("entry_sizing_equity") or b.get("entry_sizing_equity") or 0)
                pa = float(a.get("entry_price") or 0)
                pb = float(b.get("entry_price") or 0)
                over_a = eq > 0 and pa > 0 and qa * pa > eq * 1.5
                over_b = eq > 0 and pb > 0 and qb * pb > eq * 1.5
                if ratio >= 1.75:
                    small = a if qa < qb else b
                    drop.add(str(small["trade_id"]))
                elif over_a and over_b and ta is not None and tb is not None:
                    later = b if tb >= ta else a
                    drop.add(str(later["trade_id"]))
    return drop


def remove_twin_entry_duplicate_trades(db_path: Path, *, date: str) -> list[str]:
    conn = connect(db_path)
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT trade_id, symbol, side, qty, entry_price, entry_sizing_equity, entry_time, exit_time
                FROM trades
                WHERE date = ? AND exit_time IS NOT NULL AND mode IN ('paper', 'live')
                """,
                (date,),
            ).fetchall()
        ]
    finally:
        conn.close()
    drop_ids = find_twin_entry_duplicate_ids(rows)
    removed: list[str] = []
    for tid in sorted(drop_ids):
        conn = connect(db_path)
        try:
            conn.execute("DELETE FROM trade_events WHERE trade_id = ?", (tid,))
            conn.execute("DELETE FROM trades WHERE trade_id = ?", (tid,))
            conn.commit()
        finally:
            conn.close()
        removed.append(tid)
    return removed