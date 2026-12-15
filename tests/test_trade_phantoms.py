from __future__ import annotations

import json

from db.database import connect
from live_trader.trade_phantoms import (
    collapse_phantom_reconcile_trades,
    filter_phantom_session_trades,
    is_phantom_partial_reconcile_row,
)


def test_phantom_detection():
    assert is_phantom_partial_reconcile_row(
        trade_id="BE-2026-12-15-reconcile-1",
        params_snapshot_json=json.dumps({"reconciled_entry": True}),
        entry_sizing_equity=None,
    )
    assert is_phantom_partial_reconcile_row(
        trade_id="AAOI-2026-12-15-reconcile-1797353653",
        params_snapshot_json=json.dumps({"reconciled_entry": True}),
        entry_sizing_equity=43_091.57,
    )
    assert not is_phantom_partial_reconcile_row(
        trade_id="BE-2026-12-15-abc",
        params_snapshot_json="{}",
        entry_sizing_equity=43_000.0,
    )


def test_filter_session_drops_phantom_when_engine_sibling_exists():
    rows = [
        {
            "trade_id": "BE-2026-12-15-reconcile-9",
            "symbol": "BE",
            "qty": 5.0,
            "entry_time": "2026-12-15T15:58:51+00:00",
            "entry_sizing_equity": 42_900.0,
        },
        {
            "trade_id": "BE-2026-12-15-3db137c4",
            "symbol": "BE",
            "qty": 234.0,
            "entry_time": "2026-12-15T15:58:56+00:00",
            "entry_sizing_equity": 42_958.69,
        },
    ]
    out = filter_phantom_session_trades(rows)
    assert len(out) == 1
    assert out[0]["trade_id"] == "BE-2026-12-15-3db137c4"


def test_collapse_removes_phantom_from_db(tmp_path):
    db = tmp_path / "trading.db"
    conn = connect(db)
    try:
        conn.execute(
            """
            INSERT INTO trades (
                trade_id, mode, date, symbol, side, entry_time, entry_price, qty, slippage_est,
                params_snapshot_json, entry_sizing_equity, exit_time, exit_price
            ) VALUES (?, 'paper', '2026-12-15', 'NBIS', 'short', ?, 86.9, 86, 0, ?, NULL, ?, 86.5)
            """,
            (
                "NBIS-2026-12-15-reconcile-x",
                "2026-12-15T16:25:07+00:00",
                json.dumps({"reconciled_entry": True}),
                "2026-12-15T16:28:04+00:00",
            ),
        )
        conn.execute(
            """
            INSERT INTO trades (
                trade_id, mode, date, symbol, side, entry_time, entry_price, qty, slippage_est,
                params_snapshot_json, entry_sizing_equity, exit_time, exit_price
            ) VALUES (?, 'paper', '2026-12-15', 'NBIS', 'short', ?, 86.68, 477, 0, '{}', 43437.86, ?, 86.5)
            """,
            (
                "NBIS-2026-12-15-real",
                "2026-12-15T16:16:09+00:00",
                "2026-12-15T16:28:04+00:00",
            ),
        )
        conn.commit()
    finally:
        conn.close()
    removed = collapse_phantom_reconcile_trades(db)
    assert removed == 1
    conn = connect(db)
    try:
        left = conn.execute("SELECT trade_id FROM trades").fetchall()
    finally:
        conn.close()
    assert [r["trade_id"] for r in left] == ["NBIS-2026-12-15-real"]