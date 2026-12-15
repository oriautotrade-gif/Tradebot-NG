"""Engine hot-reload of dashboard settings and manual watchlist without restart."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from config.config_manager import ModeProfile, Settings, save_settings, load_settings
from db.database import connect
from live_trader.engine import LiveEngine, build_traders, load_watchlist
from live_trader.risk_manager import RiskManager
from live_trader.symbol_trader import TradeParams, TraderState
from tests.conftest import load_example_settings

ET = ZoneInfo("America/New_York")
DAY = datetime(2026, 12, 4, 11, 0, tzinfo=ET)


def _engine(tmp_path: Path, settings: Settings) -> LiveEngine:
    settings_path = tmp_path / "settings.yaml"
    save_settings(settings, settings_path, source="test")
    db = tmp_path / "trading.db"
    conn = connect(db)
    conn.close()
    risk = RiskManager(settings, 100_000.0)
    rows = load_watchlist(connect(db), DAY.date(), settings)
    broker = SimpleNamespace(
        get_all_positions=lambda: [],
        get_open_position=lambda _s: (_ for _ in ()).throw(Exception()),
        get_asset=None,
    )

    class NoStream:
        def subscribe_quotes(self, *_a, **_k):
            return None

        def subscribe_bars(self, *_a, **_k):
            return None

        def subscribe_trade_updates(self, *_a, **_k):
            return None

    traders = build_traders(rows, settings, risk, broker, db, tmp_path)
    engine = LiveEngine(
        settings,
        risk,
        traders,
        NoStream(),
        NoStream(),
        data_factory=lambda: NoStream(),
        trade_factory=lambda: NoStream(),
        symbols=[r["symbol"] for r in rows],
        log_dir=tmp_path,
    )
    engine.bind_runtime(broker, db, {})
    engine.streams_launched = False
    engine._watchlist_day = DAY.date()
    return engine


def test_idle_trader_picks_up_manual_param_change(tmp_path: Path, monkeypatch):
    base = load_example_settings()
    manual = base.model_copy(
        update={
            "trading_mode": "manual",
            "manual_profile": base.manual_profile.model_copy(
                update={
                    "watchlist_symbols": ["NVDA"],
                    "trade_params": base.manual_profile.trade_params.model_copy(
                        update={"min_rvol": 1.0}
                    ),
                }
            ),
        }
    )
    settings_path = tmp_path / "settings.yaml"
    save_settings(manual, settings_path, source="test")
    monkeypatch.setattr("live_trader.engine.DEFAULT_SETTINGS_PATH", settings_path)
    monkeypatch.setattr("config.config_manager.DEFAULT_SETTINGS_PATH", settings_path)

    engine = _engine(tmp_path, manual)
    assert engine.traders[0].params.min_rvol == 1.0

    updated = manual.model_copy(
        update={
            "manual_profile": manual.manual_profile.model_copy(
                update={
                    "trade_params": manual.manual_profile.trade_params.model_copy(
                        update={"min_rvol": 2.5}
                    ),
                }
            ),
        }
    )
    save_settings(updated, settings_path, source="test")
    engine.maybe_reload_runtime(DAY)
    assert engine.traders[0].params.min_rvol == 2.5
    assert engine.risk.settings.max_trades_per_day == updated.max_trades_per_day


def test_open_position_keeps_stop_params(tmp_path: Path, monkeypatch):
    base = load_example_settings()
    manual = base.model_copy(
        update={
            "trading_mode": "manual",
            "manual_profile": base.manual_profile.model_copy(
                update={
                    "watchlist_symbols": ["NVDA"],
                    "trade_params": base.manual_profile.trade_params.model_copy(
                        update={"trailing_step_pct": 0.2}
                    ),
                }
            ),
        }
    )
    settings_path = tmp_path / "settings.yaml"
    save_settings(manual, settings_path, source="test")
    monkeypatch.setattr("live_trader.engine.DEFAULT_SETTINGS_PATH", settings_path)

    engine = _engine(tmp_path, manual)
    trader = engine.traders[0]
    trader.state = TraderState.IN_POSITION
    trader.params = TradeParams(
        **{**trader.params.__dict__, "trailing_step_pct": 0.2, "initial_stop_offset_pct": 0.3}
    )
    trader.stop_price = 99.0
    trader.entry_price = 100.0
    trader.qty = 5

    updated = manual.model_copy(
        update={
            "manual_profile": manual.manual_profile.model_copy(
                update={
                    "trade_params": manual.manual_profile.trade_params.model_copy(
                        update={"trailing_step_pct": 0.9, "initial_stop_offset_pct": 0.9}
                    ),
                }
            ),
        }
    )
    save_settings(updated, settings_path, source="test")
    engine.maybe_reload_runtime(DAY)
    assert trader.params.trailing_step_pct == 0.2
    assert trader.params.initial_stop_offset_pct == 0.3
    assert engine.risk.settings.max_daily_loss_pct == updated.max_daily_loss_pct


def test_open_position_keeps_dynamic_stop_params(tmp_path: Path, monkeypatch):
    base = load_example_settings()
    manual = base.model_copy(
        update={
            "trading_mode": "manual",
            "manual_profile": base.manual_profile.model_copy(
                update={
                    "watchlist_symbols": ["NVDA"],
                    "trade_params": base.manual_profile.trade_params.model_copy(
                        update={"dynamic_stop_mode": "tiered", "tier_full_profit_pct": 0.45}
                    ),
                }
            ),
        }
    )
    settings_path = tmp_path / "settings.yaml"
    save_settings(manual, settings_path, source="test")
    monkeypatch.setattr("live_trader.engine.DEFAULT_SETTINGS_PATH", settings_path)
    engine = _engine(tmp_path, manual)
    trader = engine.traders[0]
    trader.state = TraderState.IN_POSITION
    trader.params = TradeParams(
        **{
            **trader.params.__dict__,
            "dynamic_stop_mode": "tiered",
            "tier_full_profit_pct": 0.45,
            "min_stop_offset_pct": 0.08,
        }
    )
    updated = manual.model_copy(
        update={
            "manual_profile": manual.manual_profile.model_copy(
                update={
                    "trade_params": manual.manual_profile.trade_params.model_copy(
                        update={
                            "dynamic_stop_mode": "off",
                            "tier_full_profit_pct": 0.9,
                            "min_stop_offset_pct": 0.2,
                        }
                    ),
                }
            ),
        }
    )
    save_settings(updated, settings_path, source="test")
    engine.maybe_reload_runtime(DAY)
    assert trader.params.dynamic_stop_mode == "tiered"
    assert trader.params.tier_full_profit_pct == 0.45


def test_removed_watchlist_symbol_with_broker_position_stays(tmp_path: Path, monkeypatch):
    base = load_example_settings()
    manual = base.model_copy(
        update={
            "trading_mode": "manual",
            "manual_profile": base.manual_profile.model_copy(
                update={"watchlist_symbols": ["NVDA", "AMD"]},
            ),
        }
    )
    settings_path = tmp_path / "settings.yaml"
    save_settings(manual, settings_path, source="test")
    monkeypatch.setattr("live_trader.engine.DEFAULT_SETTINGS_PATH", settings_path)
    db = tmp_path / "trading.db"
    conn = connect(db)
    conn.execute(
        """
        INSERT INTO daily_watchlist (
            date, symbol, similarity_score, allocated_capital, optimized_params_json, selection_reason_json, ai_verdict
        ) VALUES ('2026-12-04', 'NVDA', 1, 1000, '{}', '{}', 'selected')
        """
    )
    conn.commit()
    conn.close()

    engine = _engine(tmp_path, manual)
    engine.traders[0].state = TraderState.IN_POSITION

    class BrokerPos:
        def get_all_positions(self):
            return [SimpleNamespace(symbol="NVDA", qty="10")]

        def get_open_position(self, symbol):
            return SimpleNamespace(symbol=symbol, qty="10")

        def get_asset(self, _s):
            return None

    engine._broker_client = BrokerPos()

    trimmed = manual.model_copy(
        update={
            "manual_profile": manual.manual_profile.model_copy(
                update={"watchlist_symbols": ["AMD"]},
            ),
        }
    )
    save_settings(trimmed, settings_path, source="test")
    engine.maybe_reload_runtime(DAY)
    assert "NVDA" in engine.by_symbol
    assert engine.by_symbol["NVDA"].state == TraderState.IN_POSITION
    assert engine.by_symbol["NVDA"].entries_allowed is False


def test_trading_mode_change_surfaces_pending_restart(tmp_path: Path, monkeypatch):
    auto = load_example_settings()
    settings_path = tmp_path / "settings.yaml"
    save_settings(auto, settings_path, source="test")
    monkeypatch.setattr("live_trader.engine.DEFAULT_SETTINGS_PATH", settings_path)

    manual_profile = auto.manual_profile.model_copy(update={"watchlist_symbols": ["NVDA"]})
    engine = _engine(
        tmp_path,
        auto.model_copy(
            update={
                "trading_mode": "automatic",
                "manual_profile": manual_profile,
            }
        ),
    )
    manual = auto.model_copy(update={"trading_mode": "manual", "manual_profile": manual_profile})
    save_settings(manual, settings_path, source="test")
    engine.maybe_reload_runtime(DAY)
    from live_trader.engine_status import read_engine_status

    status = read_engine_status(engine._status_path)
    assert status["settings_reload"]["pending_restart"] is True