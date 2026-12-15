#!/usr/bin/env python3
"""Recompute closed-trade pnl_usd from entry/exit/qty and fix DB mismatches."""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from db.database import DEFAULT_DB_PATH, connect  # noqa: E402
from live_trader.symbol_trader import realized_pnl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=5)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    args = parser.parse_args()
    end = date.today()
    start = end - timedelta(days=max(args.days - 1, 0))
    conn = connect(args.db)
    try:
        rows = conn.execute(
            """
            SELECT trade_id, symbol, side, entry_price, exit_price, qty, pnl_usd, pnl_pct, date
            FROM trades
            WHERE exit_time IS NOT NULL
              AND mode IN ('paper', 'live')
              AND date >= ? AND date <= ?
            ORDER BY date, entry_time
            """,
            (start.isoformat(), end.isoformat()),
        ).fetchall()
    finally:
        conn.close()

    fixes: list[tuple] = []
    for row in rows:
        entry = float(row["entry_price"] or 0)
        exit_p = float(row["exit_price"] or 0)
        qty = float(row["qty"] or 0)
        if entry <= 0 or qty <= 0 or exit_p <= 0:
            continue
        pnl_usd, pnl_pct = realized_pnl(str(row["side"]), entry, exit_p, qty)
        stored = row["pnl_usd"]
        if stored is None or abs(float(stored) - pnl_usd) > 0.05:
            fixes.append(
                (
                    row["trade_id"],
                    row["symbol"],
                    row["date"],
                    float(stored) if stored is not None else None,
                    round(pnl_usd, 2),
                    round(pnl_pct, 4),
                )
            )

    print(f"window {start}..{end} closed trades {len(rows)} mismatches {len(fixes)}")
    for item in fixes:
        print(item)

    if args.apply and fixes:
        conn = connect(args.db)
        try:
            for trade_id, _sym, _d, _old, pnl_usd, pnl_pct in fixes:
                conn.execute(
                    "UPDATE trades SET pnl_usd = ?, pnl_pct = ? WHERE trade_id = ?",
                    (pnl_usd, pnl_pct, trade_id),
                )
            conn.commit()
        finally:
            conn.close()
        print(f"applied {len(fixes)} updates")


if __name__ == "__main__":
    main()