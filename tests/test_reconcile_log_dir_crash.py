"""reconcile_traders_with_broker must not crash when collapsing phantoms."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from db.database import connect
from live_trader.broker_reconcile import reconcile_traders_with_broker


class FakeClient:
    def get_all_positions(self):
        return []

    def get_orders(self, *args, **kwargs):
        return []


def test_reconcile_traders_with_broker_uses_engine_log_dir(tmp_path):
    db = tmp_path / "trading.db"
    connect(db).close()
    engine = SimpleNamespace(
        traders=[],
        risk=SimpleNamespace(open_positions=0),
        by_symbol={},
        log_dir=tmp_path / "logs",
        _db_path=db,
        settings=SimpleNamespace(
            trading_mode="manual",
            trading_hours=SimpleNamespace(timezone="America/New_York"),
            trading_environment="paper",
            manual_profile=SimpleNamespace(
                trade_params=SimpleNamespace(dynamic_stop_mode="tiered")
            ),
        ),
        symbols=["BE"],
        _status_path=tmp_path / "engine_status.json",
    )
    now = datetime(2026, 12, 15, 16, 0, tzinfo=timezone.utc)
    reconcile_traders_with_broker(FakeClient(), engine, now)