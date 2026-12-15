"""Alpaca-first position sync and trades panel rows."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

from live_trader.broker_reconcile import reconcile_traders_with_broker
from live_trader.monitor_broker_overlay import sync_monitor_cards_with_broker
from live_trader.risk_manager import RiskManager
from live_trader.symbol_trader import TraderState, SymbolTrader, TradeParams
from web_dashboard.app import _merge_open_trade_rows

ET = ZoneInfo("America/New_York")


def _trader(sym: str, risk: RiskManager) -> SymbolTrader:
    settings = SimpleNamespace(
        trading_environment="paper",
        trading_hours=SimpleNamespace(timezone="America/New_York"),
        max_daily_loss_pct=3.0,
        max_trades_per_day=20,
        max_concurrent_positions=1,
        target_dna_profile=SimpleNamespace(max_spread_pct=0.5),
    )
    return SymbolTrader(
        sym,
        settings,
        risk,
        None,
        TradeParams(),
        db_path=None,
        log_dir=None,
        margin_requirement={"long": 0.3, "short": 0.3},
    )


def test_phantom_engine_position_cleared_when_alpaca_flat():
    risk = RiskManager(
        SimpleNamespace(
            max_daily_loss_pct=3.0,
            max_trades_per_day=20,
            max_concurrent_positions=1,
        ),
        100_000.0,
    )
    trader = _trader("CRCL", risk)
    trader.state = TraderState.IN_POSITION
    trader.side = "long"
    trader.qty = 100.0
    risk.open_positions = 1
    engine = SimpleNamespace(
        traders=[trader],
        by_symbol={"CRCL": trader},
        symbols=["CRCL"],
        settings=trader.settings,
        risk=risk,
        log_dir=None,
        _db_path=None,
        db_path=None,
    )
    client = MagicMock()
    client.get_all_positions.return_value = []
    reconcile_traders_with_broker(client, engine, datetime.now(ET))
    assert trader.state in {TraderState.COOLDOWN, TraderState.HALTED}
    assert risk.open_positions == 0


def test_monitor_overlay_clears_exit_without_broker_position():
    payload = {
        "symbols": [
            {
                "symbol": "CRCL",
                "engine_state": "IN_POSITION",
                "exit": {"side": "long", "qty": 10, "entry_price": 50.0, "stop_price": 49.0},
            }
        ]
    }
    sync_monitor_cards_with_broker(payload, [])
    assert payload["symbols"][0]["exit"] is None
    assert payload["symbols"][0]["engine_state"] == "IDLE"


def test_merge_open_trade_rows_prefers_broker():
    broker = [{"symbol": "BE", "trade_id": "broker-BE", "qty": 244, "broker_sourced": True}]
    db = [{"symbol": "BE", "trade_id": "db-old", "entry_price": 181.0}]
    merged = _merge_open_trade_rows(broker, db)
    assert len(merged) == 1
    assert merged[0]["trade_id"] == "broker-BE"
    assert merged[0]["entry_price"] == 181.0
    assert merged[0]["entry_amount_usd"] == 244 * 181.0