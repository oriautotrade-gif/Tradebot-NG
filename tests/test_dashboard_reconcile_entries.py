"""Dashboard poll must backfill broker positions missing from trades."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from config.config_manager import load_settings
from db.database import connect
from live_trader.broker_reconcile import reconcile_missed_entries
from tests.conftest import copy_example_settings

ET = ZoneInfo("America/New_York")


class FakePos:
    def __init__(self, symbol: str, qty: float, avg: float) -> None:
        self.symbol = symbol
        self.qty = str(qty)
        self.avg_entry_price = avg


class FakeBroker:
    def __init__(self, positions: list) -> None:
        self._positions = positions

    def get_all_positions(self):
        return list(self._positions)


def test_reconcile_missed_entries_creates_db_row(tmp_path, monkeypatch):
    settings_path = tmp_path / "settings.yaml"
    copy_example_settings(settings_path)
    settings = load_settings(settings_path)
    manual = settings.model_copy(
        update={
            "trading_mode": "manual",
            "manual_profile": settings.manual_profile.model_copy(
                update={"watchlist_symbols": ["NBIS"]},
            ),
        }
    )
    save_path = tmp_path / "manual.yaml"
    from config.config_manager import save_settings

    save_settings(manual, save_path, source="test")
    settings = load_settings(save_path)

    db = tmp_path / "db" / "trading.db"
    db.parent.mkdir(parents=True)
    connect(db).close()

    broker = FakeBroker([FakePos("NBIS", 100, 86.0)])
    engine = SimpleNamespace(
        db_path=db,
        log_dir=tmp_path,
        settings=settings,
        by_symbol={},
    )
    now = datetime(2026, 12, 15, 15, 48, tzinfo=timezone.utc)
    reconcile_missed_entries(broker, engine, now)

    conn = connect(db)
    try:
        row = conn.execute(
            "SELECT trade_id, symbol, qty, exit_time, params_snapshot_json FROM trades"
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    assert row["symbol"] == "NBIS"
    assert row["exit_time"] is None
    assert float(row["qty"]) == 100.0
    meta = json.loads(row["params_snapshot_json"])
    assert meta.get("reconciled_entry") is True