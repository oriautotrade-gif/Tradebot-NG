"""Live engine with a mocked broker. No sockets and no real orders."""

from __future__ import annotations

import asyncio
import base64
import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import pytest
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest, ReplaceOrderRequest, StopOrderRequest

from config.config_manager import load_settings
from tests.conftest import load_example_settings
from db.database import connect
from live_trader.engine import HeartbeatWatchdog, LiveEngine, LiveKeysMissing, connect_broker, in_market_hours, load_watchlist
from live_trader.eod_reporter import RESEND_URL, build_html, deliver_eod, eod_ready, render_trade_png, send_report
from live_trader.risk_manager import RiskManager
from live_trader.symbol_trader import SymbolTrader, TradeParams, TraderState, submit_order
from utils.logger import close_handlers

ET = ZoneInfo("America/New_York")
DAY = datetime(2026, 12, 4, 10, 0, tzinfo=ET)
SETTINGS = load_example_settings()


class Broker:
    def __init__(self) -> None:
        self.submitted = []
        self.replaced = []
        self.cancelled = []
        self.positions = []
        self._n = 0

    def submit_order(self, request):
        self._n += 1
        self.submitted.append(request)
        if type(request) is MarketOrderRequest:
            self.positions = []
        return SimpleNamespace(
            id=f"00000000-0000-0000-0000-{self._n:012d}",
            status="filled",
            filled_avg_price=99.0,
            filled_at=DAY,
        )

    def replace_order_by_id(self, order_id, order_data):
        self.replaced.append((order_id, order_data))
        return SimpleNamespace(id=order_id)

    def cancel_order_by_id(self, order_id):
        self.cancelled.append(order_id)

    def get_all_positions(self):
        return list(self.positions)

    def get_clock(self):
        return SimpleNamespace(is_open=True)

    def get_orders(self, filter=None):  # noqa: A002
        return []

    def get_order_by_id(self, order_id):
        return SimpleNamespace(status="filled", filled_avg_price=99.0, filled_at=DAY)


class Stream:
    def __init__(self) -> None:
        self.quotes = ()
        self.bars = ()
        self.updates = None
        self.stopped = False

    def subscribe_quotes(self, handler, *symbols):
        self.quotes = symbols

    def subscribe_bars(self, handler, *symbols):
        self.bars = symbols

    def subscribe_trade_updates(self, handler):
        self.updates = handler

    def stop(self):
        self.stopped = True


def _trader(tmp_path: Path, risk: RiskManager | None = None, **params) -> tuple[SymbolTrader, Broker, RiskManager]:
    broker = Broker()
    manager = risk or RiskManager(SETTINGS, 100_000)
    trader = SymbolTrader(
        "NVDA",
        SETTINGS,
        manager,
        broker,
        TradeParams(**params),
        db_path=tmp_path / "phase4.db",
        log_dir=tmp_path,
    )
    return trader, broker, manager


def test_orders_are_market_and_stop_market_only(tmp_path: Path):
    trader, broker, _risk = _trader(tmp_path, initial_stop_offset_pct=0.30)
    assert trader.request_entry("long", 100.0, 100.02, 100.0, 100_000, DAY)
    trader.on_entry_fill(100.05, 100.0, 100.02, DAY)
    assert [type(order) for order in broker.submitted] == [MarketOrderRequest, StopOrderRequest]
    assert all(order.time_in_force == TimeInForce.DAY for order in broker.submitted)
    assert broker.submitted[0].side == OrderSide.BUY
    assert broker.submitted[1].side == OrderSide.SELL
    limited = LimitOrderRequest(
        symbol="NVDA",
        qty=1,
        side=OrderSide.BUY,
        time_in_force=TimeInForce.DAY,
        limit_price=100,
    )
    with pytest.raises(TypeError):
        submit_order(broker, limited, "NVDA", "nope", tmp_path)
    source = Path("live_trader/symbol_trader.py").read_text(encoding="utf-8")
    assert "LimitOrderRequest" not in source
    assert "StopLimitOrderRequest" not in source
    close_handlers()


def test_trailing_replace_is_async_and_trades_are_persisted(tmp_path: Path):
    trader, broker, _risk = _trader(tmp_path, initial_stop_offset_pct=0.30, trailing_step_pct=0.20, stop_update_delay_sec=0)

    async def scenario():
        trader.request_entry("long", 100.0, 100.02, 100.0, 100_000, DAY)
        trader.on_entry_fill(100.0, 100.0, 100.02, DAY)
        trader.on_quote(100.25, 100.27, DAY)
        assert broker.replaced == []
        await trader._stop_task

    asyncio.run(scenario())
    order_id, replacement = broker.replaced[0]
    assert order_id == trader.stop_order_id
    assert isinstance(replacement, ReplaceOrderRequest)
    assert replacement.stop_price == 100.0
    assert replacement.limit_price is None
    conn = connect(tmp_path / "phase4.db")
    try:
        trade = conn.execute("SELECT mode, symbol FROM trades").fetchone()
        events = [row["event_type"] for row in conn.execute("SELECT event_type FROM trade_events ORDER BY id")]
    finally:
        conn.close()
    assert trade["mode"] == "paper"
    assert trade["symbol"] == "NVDA"
    assert events[:2] == ["entry", "stop_set"]
    assert "stop_update" in events
    text = (tmp_path / "orders.log").read_text(encoding="utf-8")
    assert "market entry" in text
    assert "stop updated" in text
    close_handlers()


def test_spread_and_overextension_block_entry(tmp_path: Path):
    trader, broker, _risk = _trader(tmp_path, overextension_pct=5.0)
    assert trader.request_entry("long", 100.0, 100.20, 100.0, 100_000, DAY) is False
    assert trader.request_entry("long", 106.0, 106.02, 100.0, 100_000, DAY) is False
    assert broker.submitted == []
    assert trader.state.value == "IDLE"
    close_handlers()


def test_concurrency_cap_gives_the_one_slot_full_capital(tmp_path: Path):
    risk = RiskManager(SETTINGS, 100_000)
    first, broker, _risk = _trader(tmp_path, risk=risk)
    second = SymbolTrader("INTC", SETTINGS, risk, broker, TradeParams(), db_path=tmp_path / "phase4.db", log_dir=tmp_path)
    assert SETTINGS.max_concurrent_positions == 1
    assert first.request_entry("long", 100.0, 100.0, 100.0, 100_000, DAY)
    assert first.qty * 100.0 == 100_000
    assert second.request_entry("long", 50.0, 50.0, 50.0, 100_000, DAY) is False
    assert second.state.value == "IDLE"
    capped = RiskManager(SETTINGS, 100_000)
    capped.trades_today = SETTINGS.max_trades_per_day
    denied, quiet_day, _risk = _trader(tmp_path / "capped", risk=capped)
    assert denied.request_entry("long", 100.0, 100.0, 100.0, 100_000, DAY) is False
    assert quiet_day.submitted == []
    tiny = RiskManager(SETTINGS, 100_000)
    blocked, quiet, _risk = _trader(tmp_path / "tiny", risk=tiny)
    assert blocked.request_entry("long", 100.0, 100.0, 100.0, 1_000, DAY) is False
    assert quiet.submitted == []
    close_handlers()


def test_profit_target_flattens_and_locks_entries(tmp_path: Path):
    risk = RiskManager(SETTINGS, 100_000)
    held, broker, _risk = _trader(tmp_path, risk=risk)
    other = SymbolTrader("INTC", SETTINGS, risk, broker, TradeParams(), db_path=tmp_path / "phase4.db", log_dir=tmp_path)
    held.request_entry("long", 100.0, 100.0, 100.0, 100_000, DAY)
    held.on_entry_fill(100.0, 100.0, 100.0, DAY)
    engine = LiveEngine(
        SETTINGS,
        risk,
        [held, other],
        Stream(),
        Stream(),
        data_factory=Stream,
        trade_factory=Stream,
        log_dir=tmp_path,
    )
    engine.apply_equity(102_000, DAY)
    assert risk.entries_halted is True
    assert risk.trading_halted is False
    assert held.state.value == "EXITING"
    assert type(broker.submitted[-1]) is MarketOrderRequest
    assert broker.submitted[-1].side == OrderSide.SELL
    assert other.state.value == "HALTED"
    assert other.request_entry("long", 50.0, 50.0, 50.0, 100_000, DAY) is False
    loss = RiskManager(SETTINGS, 100_000)
    snapshot = loss.mark(98_500)
    assert snapshot.halt_trading is True
    assert snapshot.flatten is True
    assert snapshot.reason == "max_daily_loss"
    close_handlers()


def test_stream_handlers_are_coroutines_and_still_forward_quotes(tmp_path: Path):
    import inspect

    trader, broker, _risk = _trader(tmp_path)

    class Strict(Stream):
        def subscribe_quotes(self, handler, *symbols):
            if not inspect.iscoroutinefunction(handler):
                raise ValueError("handler must be a coroutine function")
            super().subscribe_quotes(handler, *symbols)

        def subscribe_bars(self, handler, *symbols):
            if not inspect.iscoroutinefunction(handler):
                raise ValueError("handler must be a coroutine function")
            super().subscribe_bars(handler, *symbols)

        def subscribe_trade_updates(self, handler):
            if not inspect.iscoroutinefunction(handler):
                raise ValueError("handler must be a coroutine function")
            super().subscribe_trade_updates(handler)

    data = Strict()
    trades = Strict()
    engine = LiveEngine(
        SETTINGS,
        RiskManager(SETTINGS, 100_000),
        [trader],
        data,
        trades,
        data_factory=Stream,
        trade_factory=Stream,
        log_dir=tmp_path,
        symbols=["NVDA"],
    )
    engine.subscribe()
    assert data.quotes == ("NVDA",)
    assert data.bars == ("NVDA",)
    assert inspect.iscoroutinefunction(trades.updates)
    quote = SimpleNamespace(symbol="NVDA", bid=101.0, ask=101.02, timestamp=DAY)
    asyncio.run(engine.on_quote(quote))
    assert trader.bid == 101.0
    assert trader.ask == 101.02
    assert broker.submitted == []
    priced = SimpleNamespace(symbol="NVDA", bid_price=102.0, ask_price=102.02, timestamp=DAY)
    asyncio.run(engine.on_quote(priced))
    assert trader.bid == 102.0
    assert trader.ask == 102.02
    assert broker.submitted == []
    asyncio.run(
        engine.on_bar(
            SimpleNamespace(symbol="NVDA", open=100.5, high=100.6, low=100.4, volume=100.0, timestamp=DAY)
        )
    )
    assert trader.day_open == 100.5
    asyncio.run(engine.on_trade_update(SimpleNamespace(timestamp=DAY)))
    close_handlers()


def _prime_minutes(trader: SymbolTrader) -> None:
    for hour, minute, high, low, volume in (
        (9, 30, 100.0, 99.0, 100.0),
        (9, 31, 100.0, 99.0, 100.0),
        (9, 32, 100.0, 99.0, 100.0),
        (9, 33, 100.0, 99.0, 100.0),
        (9, 35, 101.0, 99.0, 100.0),
    ):
        trader.note_bar(
            datetime(DAY.year, DAY.month, DAY.day, hour, minute, tzinfo=ET),
            high,
            low,
            volume,
            100.0,
        )


def test_quote_requests_entry_when_spread_extension_rvol_and_risk_pass(tmp_path: Path):
    trader, broker, _risk = _trader(tmp_path)
    _prime_minutes(trader)
    assert trader.day_open == 100.0
    assert trader.prev_high == 100.0
    assert trader.prev_low == 99.0
    assert trader.rvol == 1.0
    engine = LiveEngine(
        SETTINGS,
        _risk,
        [trader],
        Stream(),
        Stream(),
        data_factory=Stream,
        trade_factory=Stream,
        log_dir=tmp_path,
        symbols=["NVDA"],
    )
    engine.market_open = True

    def clock():
        raise RuntimeError("broker clock must stay off the quote path")

    engine.clock_getter = clock
    asyncio.run(engine.on_quote(SimpleNamespace(symbol="NVDA", bid_price=100.2, ask_price=100.22, timestamp=DAY)))
    assert engine.watchdog.last_tick is not None
    assert len(broker.submitted) == 1
    assert isinstance(broker.submitted[0], MarketOrderRequest)
    assert broker.submitted[0].side == OrderSide.BUY
    assert "entry signal" in (tmp_path / "live_trader.log").read_text(encoding="utf-8")
    wide = SimpleNamespace(symbol="NVDA", bid_price=100.2, ask_price=101.5, timestamp=DAY)
    second, quiet, _risk = _trader(tmp_path / "wide")
    _prime_minutes(second)
    blocked = LiveEngine(
        SETTINGS,
        _risk,
        [second],
        Stream(),
        Stream(),
        data_factory=Stream,
        trade_factory=Stream,
        log_dir=tmp_path / "wide",
        symbols=["NVDA"],
    )
    blocked.market_open = True
    asyncio.run(blocked.on_quote(wide))
    assert quiet.submitted == []
    assert "entry rejected" in (tmp_path / "wide" / "live_trader.log").read_text(encoding="utf-8")
    assert '"reason":"spread"' in (tmp_path / "wide" / "live_trader.log").read_text(encoding="utf-8")
    close_handlers()


def test_low_rvol_does_not_request_an_entry(tmp_path: Path):
    trader, broker, _risk = _trader(tmp_path, min_rvol=5.0)
    _prime_minutes(trader)
    engine = LiveEngine(
        SETTINGS,
        _risk,
        [trader],
        Stream(),
        Stream(),
        data_factory=Stream,
        trade_factory=Stream,
        log_dir=tmp_path,
        symbols=["NVDA"],
    )
    engine.market_open = True
    asyncio.run(engine.on_bar(SimpleNamespace(symbol="NVDA", timestamp=DAY, open=100.0, high=101.0, low=99.0, volume=100.0)))
    asyncio.run(engine.on_quote(SimpleNamespace(symbol="NVDA", bid_price=100.2, ask_price=100.22, timestamp=DAY)))
    assert broker.submitted == []
    assert engine.watchdog.last_tick is not None
    close_handlers()


def _session_bars(count: int) -> list[SimpleNamespace]:
    bars = []
    for index in range(count):
        stamp = datetime(DAY.year, DAY.month, DAY.day, 9, 30, tzinfo=ET) + timedelta(minutes=index)
        base = 100.0 + (index % 7) * 0.3 - (index % 3) * 0.2
        bars.append(
            SimpleNamespace(
                timestamp=stamp.astimezone(ZoneInfo("UTC")),
                open=base,
                high=base + 0.25 + (index % 4) * 0.05,
                low=base - 0.2 - (index % 5) * 0.03,
                volume=1000.0 + (index * 137) % 900,
            )
        )
    return bars


@pytest.mark.parametrize("timeframe", ["3m", "4m", "5m", "10m", "rolling_5m"])
def test_live_levels_match_the_simulator_for_every_minute(timeframe: str):
    from live_trader.symbol_trader import latest_bar_levels
    from optimizer.simulator import _levels

    bars = _session_bars(45)
    frame = pd.DataFrame(
        {
            "timestamp": [bar.timestamp.astimezone(ET) for bar in bars],
            "open": [bar.open for bar in bars],
            "high": [bar.high for bar in bars],
            "low": [bar.low for bar in bars],
            "volume": [bar.volume for bar in bars],
        }
    )
    expected = _levels(frame, timeframe)
    for count in range(1, len(bars)):
        seen = [(bar.timestamp, bar.open, bar.high, bar.low, bar.volume) for bar in bars[:count]]
        prev_high, prev_low, rvol = latest_bar_levels(seen, timeframe, ET)
        row = expected.loc[frame["timestamp"].iloc[count]]
        assert (prev_high is None) == pd.isna(row["prev_high"]), (timeframe, count)
        if prev_high is not None:
            assert prev_high == pytest.approx(row["prev_high"])
            assert prev_low == pytest.approx(row["prev_low"])
        assert rvol == pytest.approx(row["rvol"]), (timeframe, count)


def _engine_for(trader: SymbolTrader, risk: RiskManager, log_dir: Path) -> LiveEngine:
    engine = LiveEngine(
        SETTINGS,
        risk,
        [trader],
        Stream(),
        Stream(),
        data_factory=Stream,
        trade_factory=Stream,
        log_dir=log_dir,
        symbols=[trader.symbol],
    )
    engine.market_open = True
    return engine


def test_mid_session_start_waits_for_the_opening_bar(tmp_path: Path):
    trader, broker, risk = _trader(tmp_path)
    engine = _engine_for(trader, risk, tmp_path)
    late = [bar for bar in _session_bars(40) if bar.timestamp.astimezone(ET).minute >= 50]
    for bar in late:
        asyncio.run(engine.on_bar(SimpleNamespace(symbol="NVDA", **vars(bar))))
    assert trader.opening_bar_seen is False
    breakout = trader.prev_high + 0.05
    asyncio.run(engine.on_quote(SimpleNamespace(symbol="NVDA", bid_price=breakout, ask_price=breakout + 0.01, timestamp=late[-1].timestamp)))
    assert broker.submitted == []
    assert '"reason":"no_opening_bar"' in (tmp_path / "live_trader.log").read_text(encoding="utf-8")
    engine.backfill({"NVDA": _session_bars(40)})
    assert trader.opening_bar_seen is True
    assert trader.day_open == _session_bars(1)[0].open
    close_handlers()


def test_fills_set_the_stop_and_record_the_paper_trade(tmp_path: Path):
    trader, broker, risk = _trader(tmp_path, initial_stop_offset_pct=0.30)
    engine = _engine_for(trader, risk, tmp_path)
    trader.on_quote(100.0, 100.02, DAY)
    assert trader.request_entry("long", 100.0, 100.02, 100.0, 100_000, DAY)
    entry_id = trader.entry_order_id

    def update(event, order_id, price):
        order = SimpleNamespace(id=order_id, symbol="NVDA", filled_avg_price=price)
        return SimpleNamespace(event=event, order=order, timestamp=DAY.astimezone(ZoneInfo("UTC")), price=price)

    asyncio.run(engine.on_trade_update(update("new", entry_id, None)))
    assert trader.state.value == "ENTERING"
    asyncio.run(engine.on_trade_update(update("fill", entry_id, 100.03)))
    assert trader.state.value == "IN_POSITION"
    assert isinstance(broker.submitted[-1], StopOrderRequest)
    asyncio.run(engine.on_trade_update(update("fill", trader.stop_order_id, 99.7)))
    assert trader.state.value == "COOLDOWN"
    assert risk.open_positions == 0
    conn = connect(tmp_path / "phase4.db")
    try:
        row = conn.execute("SELECT mode, date, entry_price, exit_price, exit_reason FROM trades").fetchone()
    finally:
        conn.close()
    assert dict(row) == {
        "mode": "paper",
        "date": "2026-12-04",
        "entry_price": 100.03,
        "exit_price": 99.7,
        "exit_reason": "stop",
    }

    flat, flat_broker, flat_risk = _trader(tmp_path / "flat")
    flat_engine = _engine_for(flat, flat_risk, tmp_path / "flat")
    flat.on_quote(100.0, 100.02, DAY)
    assert flat.request_entry("short", 100.0, 100.02, 100.0, 100_000, DAY)
    asyncio.run(flat_engine.on_trade_update(update("fill", flat.entry_order_id, 100.0)))
    assert flat.state == TraderState.IN_POSITION
    flat.on_exit_fill(99.0, 100.0, 100.02, DAY, "session_flat_1555")
    conn = connect(tmp_path / "flat" / "phase4.db")
    try:
        closed = conn.execute("SELECT exit_reason, pnl_pct FROM trades").fetchone()
    finally:
        conn.close()
    assert closed["exit_reason"] == "session_flat_1555"
    assert closed["pnl_pct"] == pytest.approx(1.0)
    close_handlers()


def test_a_replaced_stop_fill_still_closes_the_trade(tmp_path: Path):
    class Replacing(Broker):
        def replace_order_by_id(self, order_id, order_data):
            self.replaced.append((order_id, order_data))
            self._n += 1
            return SimpleNamespace(id=f"replacement-{self._n}")

    risk = RiskManager(SETTINGS, 100_000)
    broker = Replacing()
    trader = SymbolTrader(
        "IBIT",
        SETTINGS,
        risk,
        broker,
        TradeParams(initial_stop_offset_pct=0.18, trailing_step_pct=0.3, stop_update_delay_sec=0),
        db_path=tmp_path / "phase4.db",
        log_dir=tmp_path,
    )
    engine = _engine_for(trader, risk, tmp_path)
    trader.on_quote(26.68, 26.69, DAY)
    assert trader.request_entry("short", 26.68, 26.69, 26.7, 43_000, DAY)

    def update(event, order, price=None):
        return SimpleNamespace(event=event, order=order, timestamp=DAY, price=price)

    entry = SimpleNamespace(id=trader.entry_order_id, symbol="IBIT", filled_avg_price=26.683158)
    asyncio.run(engine.on_trade_update(update("fill", entry, 26.683158)))
    first_stop = trader.stop_order_id

    async def trail():
        trader.on_quote(26.58, 26.59, DAY)
        await trader._stop_task

    asyncio.run(trail())
    assert broker.replaced[0][0] == first_stop
    assert trader.stop_order_id != first_stop
    old = SimpleNamespace(id=first_stop, symbol="IBIT", filled_avg_price=None)
    asyncio.run(engine.on_trade_update(update("replaced", old)))
    stop_fill = SimpleNamespace(id=trader.stop_order_id, symbol="IBIT", filled_avg_price=26.68, replaces=first_stop)
    asyncio.run(engine.on_trade_update(update("fill", stop_fill, 26.68)))
    assert trader.state.value == "COOLDOWN"
    assert risk.open_positions == 0
    conn = connect(tmp_path / "phase4.db")
    try:
        row = conn.execute("SELECT exit_price, exit_reason, pnl_usd FROM trades").fetchone()
    finally:
        conn.close()
    assert row["exit_reason"] == "stop"
    assert row["exit_price"] == 26.68
    assert row["pnl_usd"] == pytest.approx((26.683158 - 26.68) * trader.qty)

    late = SymbolTrader("IBIT", SETTINGS, RiskManager(SETTINGS, 100_000), Broker(), TradeParams(), db_path=tmp_path / "late.db", log_dir=tmp_path)
    late.stop_order_id = "stop-1"
    late.on_order_update("new", "stop-2", None, DAY, replaces="stop-1")
    assert late.stop_order_id == "stop-2"
    close_handlers()


def test_broker_rejection_backs_off_and_size_fits_the_account(tmp_path: Path):
    class Refusing(Broker):
        def submit_order(self, request):
            self.submitted.append(request)
            raise RuntimeError("insufficient buying power")

    risk = RiskManager(SETTINGS, 45_041.96)
    trader = SymbolTrader(
        "NVDA",
        SETTINGS,
        risk,
        Refusing(),
        TradeParams(),
        db_path=tmp_path / "phase4.db",
        log_dir=tmp_path,
    )
    assert trader.available_cash() == pytest.approx(45_041.96)
    _prime_minutes(trader)
    engine = _engine_for(trader, risk, tmp_path)
    for second in range(5):
        stamp = DAY + timedelta(seconds=second)
        asyncio.run(engine.on_quote(SimpleNamespace(symbol="NVDA", bid_price=100.2, ask_price=100.22, timestamp=stamp)))
    assert len(trader.client.submitted) == 1
    assert trader.client.submitted[0].qty * 100.22 <= 45_041.96
    assert trader.state.value == "IDLE"
    assert risk.open_positions == 0
    text = (tmp_path / "live_trader.log").read_text(encoding="utf-8")
    assert text.count('"reason":"broker_rejected"') == 1
    orders = (tmp_path / "orders.log").read_text(encoding="utf-8")
    assert '"detail":"insufficient buying power"' in orders
    assert '"side":"buy"' in orders
    close_handlers()


def test_repeated_rejections_log_once_per_minute(tmp_path: Path):
    risk = RiskManager(SETTINGS, 100_000)
    risk.open_positions = SETTINGS.max_concurrent_positions
    trader, broker, _risk = _trader(tmp_path, risk=risk)
    _prime_minutes(trader)
    engine = _engine_for(trader, risk, tmp_path)
    for second in range(30):
        stamp = DAY + timedelta(seconds=second)
        asyncio.run(engine.on_quote(SimpleNamespace(symbol="NVDA", bid_price=100.2, ask_price=100.22, timestamp=stamp)))
    asyncio.run(
        engine.on_quote(SimpleNamespace(symbol="NVDA", bid_price=100.2, ask_price=100.22, timestamp=DAY + timedelta(minutes=1)))
    )
    text = (tmp_path / "live_trader.log").read_text(encoding="utf-8")
    assert text.count('"reason":"max_concurrent_positions"') == 2
    assert broker.submitted == []
    close_handlers()


def test_alternating_rejection_reasons_still_log_once_per_minute(tmp_path: Path):
    risk = RiskManager(SETTINGS, 100_000)
    risk.open_positions = SETTINGS.max_concurrent_positions
    trader, broker, _risk = _trader(tmp_path, risk=risk)
    _prime_minutes(trader)
    engine = _engine_for(trader, risk, tmp_path)
    for second in range(30):
        ask = 101.5 if second % 2 else 100.22
        stamp = DAY + timedelta(seconds=second)
        asyncio.run(engine.on_quote(SimpleNamespace(symbol="NVDA", bid_price=100.2, ask_price=ask, timestamp=stamp)))
    text = (tmp_path / "live_trader.log").read_text(encoding="utf-8")
    assert text.count('"reason":"max_concurrent_positions"') == 1
    assert text.count('"reason":"spread"') == 1
    assert broker.submitted == []
    close_handlers()


def test_a_symbol_trades_again_after_its_stop_fills(tmp_path: Path):
    trader, broker, risk = _trader(tmp_path)
    _prime_minutes(trader)
    engine = _engine_for(trader, risk, tmp_path)

    def quote(stamp):
        asyncio.run(engine.on_quote(SimpleNamespace(symbol="NVDA", bid_price=100.2, ask_price=100.22, timestamp=stamp)))

    def fill(order_id, price, stamp):
        order = SimpleNamespace(id=order_id, symbol="NVDA", filled_avg_price=price)
        asyncio.run(engine.on_trade_update(SimpleNamespace(event="fill", order=order, timestamp=stamp, price=price)))

    quote(DAY)
    fill(trader.entry_order_id, 100.22, DAY)
    fill(trader.stop_order_id, 99.9, DAY + timedelta(seconds=5))
    assert trader.state.value == "COOLDOWN"
    quote(DAY + timedelta(seconds=6))
    entries = [order for order in broker.submitted if isinstance(order, MarketOrderRequest)]
    assert len(entries) == 2
    assert trader.state.value == "ENTERING"
    assert risk.trades_today == 2

    fill(trader.entry_order_id, 100.22, DAY + timedelta(seconds=7))
    risk.entries_halted = True
    fill(trader.stop_order_id, 99.9, DAY + timedelta(seconds=8))
    assert trader.state.value == "HALTED"
    quote(DAY + timedelta(seconds=9))
    assert len([order for order in broker.submitted if isinstance(order, MarketOrderRequest)]) == 2

    capped, capped_broker, capped_risk = _trader(tmp_path / "capped")
    _prime_minutes(capped)
    capped_risk.trades_today = SETTINGS.max_trades_per_day
    capped.state = capped.state.COOLDOWN
    capped_engine = _engine_for(capped, capped_risk, tmp_path / "capped")
    asyncio.run(capped_engine.on_quote(SimpleNamespace(symbol="NVDA", bid_price=100.2, ask_price=100.22, timestamp=DAY)))
    assert capped_broker.submitted == []
    assert '"reason":"max_trades_per_day"' in (tmp_path / "capped" / "live_trader.log").read_text(encoding="utf-8")
    close_handlers()


def test_a_full_margin_symbol_is_sized_inside_alpaca_buying_power(tmp_path: Path):
    from live_trader.engine import margin_requirement
    from live_trader.symbol_trader import MARKET_ORDER_BUFFER

    equity = 44_026.01
    full = SymbolTrader(
        "NBIS",
        SETTINGS,
        RiskManager(SETTINGS, equity),
        Broker(),
        TradeParams(),
        db_path=tmp_path / "phase4.db",
        log_dir=tmp_path,
        margin_requirement={"long": 1.0, "short": 1.0},
    )
    assert full.request_entry("long", 92.48, 92.54, 92.5, full.available_cash(), DAY)
    assert full.qty * 92.54 * MARKET_ORDER_BUFFER <= equity
    assert full.qty == 452

    marginable = SymbolTrader(
        "IBIT",
        SETTINGS,
        RiskManager(SETTINGS, equity),
        Broker(),
        TradeParams(),
        db_path=tmp_path / "phase4.db",
        log_dir=tmp_path,
        margin_requirement={"long": 0.3, "short": 0.3},
    )
    assert marginable.request_entry("short", 26.68, 26.69, 26.7, marginable.available_cash(), DAY)
    assert marginable.qty == 1650

    four = SETTINGS.model_copy(update={"max_concurrent_positions": 4})
    for symbol, requirement, side, bid, ask, qty in (
        ("IBIT", 0.3, "short", 26.68, 26.69, 412),
        ("NBIS", 1.0, "long", 92.48, 92.54, 118),
    ):
        slot = SymbolTrader(
            symbol,
            four,
            RiskManager(four, equity),
            Broker(),
            TradeParams(),
            db_path=tmp_path / "phase4.db",
            log_dir=tmp_path,
            margin_requirement={"long": requirement, "short": requirement},
        )
        assert slot.request_entry(side, bid, ask, (bid + ask) / 2, slot.available_cash(), DAY)
        assert slot.qty == qty

    class Assets:
        def get_asset(self, symbol):
            if symbol == "GONE":
                raise RuntimeError("asset not found")
            return SimpleNamespace(margin_requirement_long="100", margin_requirement_short="", maintenance_margin_requirement=100.0)

    assert margin_requirement(Assets(), "NBIS", tmp_path) == {"long": 1.0, "short": 1.0}
    assert margin_requirement(Assets(), "GONE", tmp_path) == {"long": 1.0, "short": 1.0}
    assert margin_requirement(Broker(), "NBIS", tmp_path) is None
    assert "asset lookup failed" in (tmp_path / "live_trader.log").read_text(encoding="utf-8")
    close_handlers()


def test_a_refused_stop_update_is_logged_and_keeps_the_live_stop(tmp_path: Path):
    class Refusing(Broker):
        def replace_order_by_id(self, order_id, order_data):
            raise RuntimeError('{"code":42210000,"message":"order already replaced"}')

    risk = RiskManager(SETTINGS, 100_000)
    trader = SymbolTrader(
        "IBIT",
        SETTINGS,
        risk,
        Refusing(),
        TradeParams(initial_stop_offset_pct=0.18, trailing_step_pct=0.3, stop_update_delay_sec=0),
        db_path=tmp_path / "phase4.db",
        log_dir=tmp_path,
    )
    trader.on_quote(26.68, 26.69, DAY)
    assert trader.request_entry("short", 26.68, 26.69, 26.7, 43_000, DAY)
    trader.on_entry_fill(26.68, 26.68, 26.69, DAY)
    first_stop = trader.stop_order_id
    stop_price = trader.stop_price

    async def trail():
        trader.on_quote(26.58, 26.59, DAY)
        await trader._stop_task

    asyncio.run(trail())
    assert trader.stop_order_id == first_stop
    assert trader.stop_price == stop_price
    assert trader.state.value == "IN_POSITION"
    orders = (tmp_path / "orders.log").read_text(encoding="utf-8")
    assert "broker rejected stop update" in orders
    assert "order already replaced" in orders
    close_handlers()


def test_session_bars_are_skipped_before_the_open():
    from live_trader.engine import session_bars

    class Data:
        def __init__(self) -> None:
            self.requests = []

        def get_stock_bars(self, request):
            self.requests.append(request)
            return SimpleNamespace(data={"NVDA": _session_bars(3)})

    data = Data()
    early = datetime(DAY.year, DAY.month, DAY.day, 9, 0, tzinfo=ET)
    assert session_bars({}, SETTINGS, ["NVDA"], early, client=data) == {}
    assert data.requests == []
    loaded = session_bars({}, SETTINGS, ["NVDA"], DAY, client=data)
    assert len(loaded["NVDA"]) == 3
    assert data.requests[0].feed == DataFeed.SIP


def test_watchdog_stall_reconnects_during_market_hours(tmp_path: Path):
    created = []

    def factory():
        stream = Stream()
        created.append(stream)
        return stream

    data = Stream()
    trades = Stream()
    engine = LiveEngine(
        SETTINGS,
        RiskManager(SETTINGS, 100_000),
        [],
        data,
        trades,
        data_factory=factory,
        trade_factory=factory,
        log_dir=tmp_path,
        symbols=["NVDA", "INTC"],
    )
    engine.subscribe()
    assert data.quotes == ("NVDA", "INTC")
    assert data.bars == ("NVDA", "INTC")
    assert trades.updates is not None
    start = DAY
    assert in_market_hours(start, SETTINGS) is True
    engine.note_tick(start)
    engine.poll(start)
    engine.poll(start + timedelta(seconds=61))
    alerts = (tmp_path / "errors_and_alerts.log").read_text(encoding="utf-8")
    assert "[WATCHDOG_STALL]" in alerts
    assert "watchdog_stall" in alerts
    assert engine.reconnect_count == 1
    assert data.stopped is True
    assert trades.stopped is True
    assert created[-2].quotes == ("NVDA", "INTC")
    evening = datetime(2026, 12, 4, 20, 0, tzinfo=ET)
    quiet = LiveEngine(
        SETTINGS,
        RiskManager(SETTINGS, 100_000),
        [],
        Stream(),
        Stream(),
        data_factory=factory,
        trade_factory=factory,
        log_dir=tmp_path / "night",
        symbols=["NVDA"],
    )
    quiet.note_tick(evening - timedelta(minutes=5))
    quiet.poll(evening)
    assert quiet.reconnect_count == 0
    pulse = (tmp_path / "live_trader.log").read_text(encoding="utf-8")
    assert "health pulse" in pulse
    close_handlers()


def test_paper_live_switch_refuses_empty_live_keys():
    class Recorder:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            Recorder.built.append(kwargs)

    Recorder.built = []
    paper = SETTINGS.model_copy(update={"trading_environment": "paper"})
    connect_broker(
        paper,
        {"ALPACA_PAPER_API_KEY": "paper-key", "ALPACA_PAPER_SECRET_KEY": "paper-secret"},
        client_cls=Recorder,
        data_cls=Recorder,
        trade_cls=Recorder,
    )
    assert Recorder.built[0]["paper"] is True
    assert Recorder.built[1]["feed"] == DataFeed.SIP
    assert Recorder.built[2]["paper"] is True

    class Boom:
        def __init__(self, **kwargs):
            raise AssertionError("broker client was constructed")

    live = SETTINGS.model_copy(update={"trading_environment": "live"})
    with pytest.raises(LiveKeysMissing, match="live keys are empty"):
        connect_broker(
            live,
            {"ALPACA_LIVE_API_KEY": "", "ALPACA_LIVE_SECRET_KEY": "   "},
            client_cls=Boom,
            data_cls=Boom,
            trade_cls=Boom,
        )
    Recorder.built.clear()
    connect_broker(
        live,
        {"ALPACA_LIVE_API_KEY": "live-key", "ALPACA_LIVE_SECRET_KEY": "live-secret"},
        client_cls=Recorder,
        data_cls=Recorder,
        trade_cls=Recorder,
    )
    assert Recorder.built[0]["paper"] is False
    assert Recorder.built[2]["paper"] is False


def test_watchlist_is_capped_and_eod_report_is_mocked(tmp_path: Path):
    conn = connect(tmp_path / "eod.db")
    try:
        for offset, symbol in enumerate(["NVDA", "INTC", "AMD", "META", "TSLA"]):
            conn.execute(
                """
                INSERT INTO daily_watchlist (
                    date, symbol, similarity_score, allocated_capital, optimized_params_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                ("2026-12-04", symbol, 90 - offset, 100000, json.dumps({"overextension_pct": 3})),
            )
        conn.execute(
            """
            INSERT INTO trades (
                trade_id, mode, date, symbol, side, entry_time, entry_price, exit_time, exit_price,
                qty, pnl_usd, pnl_pct
            ) VALUES ('NVDA-1', 'paper', '2026-12-04', 'NVDA', 'long', ?, 100, ?, 101, 10, 10, 1)
            """,
            (DAY.isoformat(), (DAY + timedelta(minutes=5)).isoformat()),
        )
        conn.execute(
            """
            INSERT INTO trades (
                trade_id, mode, date, symbol, side, entry_time, entry_price, exit_time, exit_price,
                qty, pnl_usd, pnl_pct
            ) VALUES ('NVDA-bt', 'backtest', '2026-12-04', 'NVDA', 'long', ?, 100, ?, 102, 10, 20, 2)
            """,
            (DAY.isoformat(), (DAY + timedelta(minutes=5)).isoformat()),
        )
        conn.execute(
            """
            INSERT INTO learning_journal (date, mode, ai_postmortem_summary)
            VALUES ('2026-12-04', 'paper', 'keep the stop wider')
            """
        )
        rows = load_watchlist(conn, DAY.date(), SETTINGS)
        assert [row["symbol"] for row in rows] == ["NVDA", "INTC", "AMD", "META"]
        assert len(rows) == SETTINGS.max_daily_stocks
        bars = _candles()
        trade = {
            "trade_id": "NVDA-1",
            "symbol": "NVDA",
            "entry_time": DAY,
            "entry_price": 100.0,
            "exit_time": DAY + timedelta(minutes=5),
            "exit_price": 101.0,
            "stops": [(DAY, 99.5), (DAY + timedelta(minutes=3), 100.2)],
        }
        chart = render_trade_png(bars, trade, tmp_path / "charts" / "NVDA-1.png")
        assert chart.read_bytes().startswith(b"\x89PNG")

        class Mail:
            sent = []
            logins = []

            def __init__(self, host, port):
                self.host = host
                self.port = port

            def login(self, user, password):
                Mail.logins.append((user, password))

            def send_message(self, message):
                Mail.sent.append(message)

            def quit(self):
                return None

        early = datetime(2026, 12, 4, 16, 9, tzinfo=ET)
        assert eod_ready(early) is False
        skipped = deliver_eod(
            now=early,
            day=DAY.date(),
            conn=conn,
            bars_by_symbol={"NVDA": bars},
            trades=[trade],
            watchlist=rows,
            log_text="[WATCHDOG_STALL] once\nbroker rejected order",
            chart_dir=tmp_path / "charts",
            smtp_config=_smtp(),
            smtp_factory=Mail,
            settings=SETTINGS,
            environ={},
        )
        assert skipped is None
        assert Mail.sent == []
        html = deliver_eod(
            now=datetime(2026, 12, 4, 16, 11, tzinfo=ET),
            day=DAY.date(),
            conn=conn,
            bars_by_symbol={"NVDA": bars},
            trades=[trade],
            watchlist=rows,
            log_text="[WATCHDOG_STALL] once\nbroker rejected order",
            chart_dir=tmp_path / "charts",
            smtp_config=_smtp(),
            smtp_factory=Mail,
            settings=SETTINGS,
            environ={},
        )
    finally:
        conn.close()
    assert html is not None
    assert "Reality audit" in html
    assert "Log health" in html
    assert "keep the stop wider" in html
    assert "NVDA" in html
    assert "stalls 2" in html or "stalls 1" in html
    assert len(Mail.sent) == 1
    assert Mail.logins == [("report@example.com", "test-pass")]
    payload = Mail.sent[0].as_string()
    assert "NVDA-1.png" in payload
    assert "test-pass" not in html
    preview = build_html(DAY.date(), rows, [], {"broker_errors": 0, "stalls": 0}, [])
    assert "Watchlist" in preview
    close_handlers()


def test_resend_is_used_when_the_key_is_set(tmp_path: Path):
    chart = tmp_path / "NVDA.png"
    chart.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0P\x0f\x00\x04\x85\x01\x80\x84\xa9\x8c!\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers["Authorization"]
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"id": "msg_test"})

    class Boom:
        def __init__(self, host, port):
            raise AssertionError("SMTP was used")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = send_report(
            "<h1>EOD</h1>",
            [chart],
            {"user": "smtp-user", "recipient": "trader@example.com"},
            Boom,
            subject="[SAMPLE] Trading bot end of day",
            environ={
                "RESEND_API_KEY": "re_test_key",
                "RESEND_FROM": "Breakout Bot <onboarding@resend.dev>",
            },
            http_client=client,
        )
    assert captured["url"] == RESEND_URL
    assert captured["auth"] == "Bearer re_test_key"
    body = captured["body"]
    assert body["from"] == "Breakout Bot <onboarding@resend.dev>"
    assert body["to"] == ["trader@example.com"]
    assert body["subject"].startswith("[SAMPLE]")
    assert body["html"] == "<h1>EOD</h1>"
    assert body["attachments"][0]["filename"] == "NVDA.png"
    assert body["attachments"][0]["content_id"] == "NVDA"
    assert body["attachments"][0]["content"]
    assert result["ok"] is True
    assert result["provider"] == "resend"
    assert result["status_code"] == 200


def test_resend_email_includes_pnl_percent_explanation_and_chart(tmp_path: Path):
    conn = connect(tmp_path / "rich.db")
    reason = {
        "text": "score",
        "source": "quantitative",
        "why": "NVDA passed the DNA filters because the spread is inside the cap.",
        "metrics": {
            "adr_pct": 4.14,
            "atr_5m_pct": 0.36,
            "spread_pct": 0.0151,
            "dollar_volume": 36158970896,
            "price": 150.66,
        },
    }
    try:
        conn.execute(
            """
            INSERT INTO daily_watchlist (
                date, symbol, similarity_score, allocated_capital, selection_reason_json
            ) VALUES (?, ?, ?, ?, ?)
            """,
            ("2026-12-04", "NVDA", 76.94, 100000, json.dumps(reason)),
        )
        conn.execute(
            """
            INSERT INTO trades (
                trade_id, mode, date, symbol, side, entry_time, entry_price, exit_time, exit_price,
                qty, pnl_usd
            ) VALUES ('NVDA-1', 'paper', '2026-12-04', 'NVDA', 'long', ?, 180.25, ?, 181.10, 50, 42.50)
            """,
            (DAY.isoformat(), (DAY + timedelta(minutes=5)).isoformat()),
        )
        conn.execute(
            """
            INSERT INTO trades (
                trade_id, mode, date, symbol, side, entry_time, entry_price, exit_time, exit_price,
                qty, pnl_usd
            ) VALUES ('INTC-1', 'paper', '2026-12-04', 'INTC', 'long', ?, 42.10, ?, 41.70, NULL, -80)
            """,
            (DAY.isoformat(), (DAY + timedelta(minutes=5)).isoformat()),
        )
        rows = load_watchlist(conn, DAY.date(), SETTINGS)
        bars = _candles()
        trade = {
            "trade_id": "NVDA-1",
            "symbol": "NVDA",
            "entry_time": DAY,
            "entry_price": 180.25,
            "exit_time": DAY + timedelta(minutes=5),
            "exit_price": 181.10,
            "stops": [(DAY, 179.8), (DAY + timedelta(minutes=3), 180.4)],
        }
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json={"id": "msg_test"})

        class Boom:
            def __init__(self, host, port):
                raise AssertionError("SMTP was used")

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            html = deliver_eod(
                now=datetime(2026, 12, 4, 16, 11, tzinfo=ET),
                day=DAY.date(),
                conn=conn,
                bars_by_symbol={"NVDA": bars},
                trades=[trade],
                watchlist=rows,
                log_text="[WATCHDOG_STALL] once",
                chart_dir=tmp_path / "charts",
                smtp_config=_smtp(),
                smtp_factory=Boom,
                settings=SETTINGS,
                subject="[SAMPLE] Trading bot end of day",
                environ={
                    "RESEND_API_KEY": "re_test_key",
                    "RESEND_FROM": "Breakout Bot <onboarding@resend.dev>",
                },
                http_client=client,
            )
    finally:
        conn.close()
    assert html is not None
    body = captured["body"]
    assert "0.47%" in body["html"]
    assert "passed the DNA filters" in body["html"]
    assert "qty missing" in body["html"]
    assert "4.14%" in body["html"]
    assert 'src="cid:' in body["html"]
    html_files = [item for item in body["attachments"] if item["filename"].endswith(".html")]
    assert len(html_files) == 1
    assert "content_id" not in html_files[0]
    decoded = base64.b64decode(html_files[0]["content"]).decode("utf-8")
    assert 'class="interactive-chart"' in decoded
    assert "lightweight-charts" in decoded
    assert "subscribeCrosshairMove" in decoded
    assert html_files[0]["content_type"] == "text/html; charset=utf-8"
    assert html_files[0]["filename"] == "eod-2026-12-04-interactive-report.html"
    assert decoded.startswith("<!DOCTYPE html>")
    assert "unpkg.com" not in decoded
    assert "Lightweight Charts" in decoded
    assert 'data-zoom="in"' in decoded and 'data-zoom="out"' in decoded
    assert '"open":{"from":' in decoded
    assert 'id="band-chart-NVDA-1"' in decoded
    assert "<td>NVDA</td><td>paper</td><td>1</td><td>+$42.50</td>" in body["html"]
    assert "Mail previews (Gmail included) show attached web pages as code" in body["html"]
    assert "0.47%" in decoded
    assert "passed the DNA filters" in decoded
    pngs = [item for item in body["attachments"] if item["filename"].endswith(".png")]
    assert pngs and pngs[0]["content_id"] and pngs[0]["content"]
    fallback = build_html(
        DAY.date(),
        [
            {
                "symbol": "INTC",
                "similarity_score": 75.56,
                "allocated_capital": 100000,
                "selection_reason_json": json.dumps(
                    {
                        "breakdown": (
                            "INTC similarity 75.6 | ADR 4.84% vs 4.00% | "
                            "5m ATR 0.50% vs 0.45% | spread 0.0201% vs max 0.0800% | "
                            "dollar volume 6,031,185,614 vs min 500,000,000 | price 63.18 in [15.00, 1000.00]"
                        )
                    }
                ),
            }
        ],
        [],
        {"broker_errors": 0, "stalls": 0},
        [],
    )
    assert "4.84%" in fallback
    assert "6,031,185,614" in fallback
    assert "passed the DNA filters" in fallback
    from data_engine.metrics import SymbolWindowMetrics
    from data_engine.screener import ScreenHit, selection_payload

    hit = ScreenHit(
        "NVDA",
        76.94,
        "NVDA similarity 76.9",
        SymbolWindowMetrics("NVDA", 4.14, 0.36, 36158970896, 0.0151, 150.0, 151.0, 150.66),
    )
    payload = selection_payload(hit, SETTINGS.target_dna_profile, "score", "quantitative")
    assert payload["source"] == "quantitative"
    assert payload["breakdown"] == "NVDA similarity 76.9"
    assert payload["metrics"]["spread_pct"] == 0.0151
    assert "passed the DNA filters" in payload["why"]
    close_handlers()


def test_bid_and_ask_lines_and_named_missing_quotes(tmp_path: Path):
    conn = connect(tmp_path / "quotes.db")
    try:
        bars = _candles()
        quotes = bars.loc[:, ["timestamp"]].copy()
        quotes["timestamp"] = quotes["timestamp"].astype("datetime64[us, UTC]")
        quotes["bid"] = 101.11
        quotes["ask"] = 101.22
        nvda = {
            "trade_id": "NVDA-1",
            "symbol": "NVDA",
            "entry_time": DAY,
            "entry_price": 100.0,
            "exit_time": DAY + timedelta(minutes=5),
            "exit_price": 100.5,
            "stops": [(DAY, 99.5)],
        }
        intc = {
            "trade_id": "INTC-1",
            "symbol": "INTC",
            "entry_time": DAY,
            "entry_price": 42.0,
            "exit_time": DAY + timedelta(minutes=5),
            "exit_price": 41.5,
            "stops": [(DAY, 41.4)],
        }
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json={"id": "msg_test"})

        class Boom:
            def __init__(self, host, port):
                raise AssertionError("SMTP was used")

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            html = deliver_eod(
                now=datetime(2026, 12, 4, 16, 11, tzinfo=ET),
                day=DAY.date(),
                conn=conn,
                bars_by_symbol={"NVDA": bars, "INTC": bars},
                trades=[nvda, intc],
                watchlist=[],
                log_text="",
                chart_dir=tmp_path / "charts",
                smtp_config=_smtp(),
                smtp_factory=Boom,
                settings=SETTINGS,
                subject="[SAMPLE] bid ask",
                environ={"RESEND_API_KEY": "re_test_key", "RESEND_FROM": "Breakout Bot <onboarding@resend.dev>"},
                http_client=client,
                quotes_by_symbol={"NVDA": quotes},
            )
    finally:
        conn.close()
    assert html is not None
    body = captured["body"]
    assert "INTC lacked quotes, so bid and ask were not drawn." in body["html"]
    assert "NVDA lacked quotes" not in body["html"]
    decoded = base64.b64decode(
        next(item["content"] for item in body["attachments"] if item["filename"].endswith(".html"))
    ).decode("utf-8")
    assert 'title: "bid"' in decoded
    assert 'title: "ask"' in decoded
    assert "101.11" in decoded
    assert "101.22" in decoded
    assert "INTC lacked quotes, so bid and ask were not drawn." in decoded
    pngs = [item for item in body["attachments"] if item["filename"].endswith(".png")]
    assert len(pngs) == 2
    assert all(base64.b64decode(item["content"]).startswith(b"\x89PNG") for item in pngs)
    close_handlers()


def test_watchdog_timer_thresholds():
    watchdog = HeartbeatWatchdog()
    start = DAY
    assert watchdog.pulse_due(start, True) is False
    assert watchdog.pulse_due(start + timedelta(seconds=60), True) is True
    watchdog.note_tick(start)
    assert watchdog.stalled(start + timedelta(seconds=60), True) is False
    assert watchdog.stalled(start + timedelta(seconds=61), True) is True
    assert watchdog.stalled(start + timedelta(seconds=120), False) is False


def test_report_explains_a_missing_chart_and_an_empty_audit(tmp_path: Path):
    html = build_html(
        DAY.date(),
        [],
        [],
        {"broker_errors": 0, "stalls": 0},
        [],
        images=[],
        quote_notes=["IBIT had no stored minute bars for this day, so its chart was not drawn."],
    )
    assert '<td colspan="4">No closed trades on 2026-12-04.</td>' in html
    assert "<h2>Chart notes</h2>" in html
    assert "IBIT had no stored minute bars" in html


def test_eod_downloads_the_closed_session_for_uncharted_trades(tmp_path: Path):
    from learning_engine import session as eod_session

    cache = tmp_path / "cache"
    (cache / "NVDA").mkdir(parents=True)
    for kind in ("bars", "quotes_1s"):
        (cache / "NVDA" / f"2026-12-04_{kind}.parquet").write_bytes(b"")
    calls = []

    class Downloader:
        def __init__(self, log_dir):
            calls.append(("init", log_dir))

        def recent_sessions(self, count, now):
            return [SimpleNamespace(day=DAY.date() - timedelta(days=1)), SimpleNamespace(day=DAY.date())][-count:]

        def ensure(self, symbols, sessions):
            calls.append(("ensure", symbols, [item.day for item in sessions]))

    original = eod_session._cache_roots
    eod_session._cache_roots = lambda: [cache]
    try:
        trades = [{"symbol": "NVDA"}, {"symbol": "IBIT"}, {"symbol": "IBIT"}]
        now = datetime(2026, 12, 4, 16, 10, tzinfo=ET)
        missing = eod_session._fetch_missing(trades, DAY.date(), now, Downloader, log_dir=tmp_path)
        assert missing == ["IBIT"]
        assert calls[-1] == ("ensure", ["IBIT"], [DAY.date()])

        class Broken(Downloader):
            def recent_sessions(self, count, now):
                raise RuntimeError("calendar down")

        assert eod_session._fetch_missing(trades, DAY.date(), now, Broken, log_dir=tmp_path) == ["IBIT"]
        assert "eod chart data download failed" in (tmp_path / "learning.log").read_text(encoding="utf-8")
        assert eod_session._fetch_missing([{"symbol": "NVDA"}], DAY.date(), now, Broken, log_dir=tmp_path) == []
    finally:
        eod_session._cache_roots = original
        close_handlers()


def _candles() -> pd.DataFrame:
    rows = []
    for minute in range(12):
        price = 100 + minute * 0.1
        rows.append(
            {
                "timestamp": DAY + timedelta(minutes=minute),
                "open": price,
                "high": price + 0.2,
                "low": price - 0.2,
                "close": price + 0.05,
                "volume": 1_000,
            }
        )
    return pd.DataFrame(rows)


def _smtp() -> dict:
    return {
        "host": "smtp.example.com",
        "port": 587,
        "user": "report@example.com",
        "password": "test-pass",
        "recipient": "ori@example.com",
    }
