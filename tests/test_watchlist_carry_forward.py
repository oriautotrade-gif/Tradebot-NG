"""Zero-keeper walks must carry forward the last good watchlist."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from db.database import connect
from optimizer.daily_trainer import _carry_forward_watchlist, _save_watchlist
from config.config_manager import Settings


def test_zero_keepers_carry_forward(tmp_path: Path):
    db = tmp_path / "trading.db"
    conn = connect(db)
    conn.execute(
        """
        INSERT INTO daily_watchlist (
            date, symbol, similarity_score, backtest_score, ai_verdict,
            allocated_capital, selection_reason_json, optimized_params_json
        ) VALUES ('2026-12-08', 'IBIT', 70.0, 0.5, 'selected', 1000.0, '{}', '{}')
        """
    )
    conn.commit()
    conn.close()

    copied = _carry_forward_watchlist(db, date(2026, 12, 10), None)
    assert copied == ["IBIT"]
    conn = connect(db)
    row = conn.execute(
        "SELECT ai_verdict, selection_reason_json FROM daily_watchlist WHERE date='2026-12-10'"
    ).fetchone()
    conn.close()
    assert row["ai_verdict"] == "carried_forward"
    payload = json.loads(row["selection_reason_json"])
    assert payload["carried_forward"] is True
    assert payload["carried_forward_from"] == "2026-12-08"
    assert payload["carried_forward_age_days"] == 2


def test_save_watchlist_does_not_clear_when_symbols_empty(tmp_path: Path):
    db = tmp_path / "trading.db"
    conn = connect(db)
    conn.execute(
        """
        INSERT INTO daily_watchlist (
            date, symbol, similarity_score, backtest_score, ai_verdict,
            allocated_capital, selection_reason_json, optimized_params_json
        ) VALUES ('2026-12-10', 'IBIT', 1.0, 0.1, 'selected', 100.0, '{}', '{}')
        """
    )
    conn.commit()
    conn.close()
    settings = Settings()
    _save_watchlist(db, date(2026, 12, 10), [], [], {}, {}, None, settings)
    conn = connect(db)
    count = conn.execute("SELECT COUNT(*) FROM daily_watchlist WHERE date='2026-12-10'").fetchone()[0]
    conn.close()
    assert count == 1