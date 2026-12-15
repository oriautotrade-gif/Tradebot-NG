"""Dashboard settings, holiday idle, and the 15:55 flatten. The broker is mocked."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest
from fastapi.testclient import TestClient

from config.config_manager import load_settings
from tests.conftest import EXAMPLE_SETTINGS_PATH, copy_example_settings, load_example_settings
from db.database import connect
from live_trader.engine import LiveEngine, liquidation_due, session_is_open
from live_trader.risk_manager import RiskManager
from live_trader.symbol_trader import SymbolTrader, TradeParams, TraderState
from utils.logger import close_handlers
from optimizer.daily_trainer import simulation_day_count
from web_dashboard.app import create_app, pnl_percent

ET = ZoneInfo("America/New_York")
SETTINGS = load_example_settings()
SETTINGS_HASH = "b0194a8f071651e05c9981f607809b3d88d3a0dbf2480bba688024be264fbc68"
ROOT = Path(__file__).resolve().parent.parent
FRIDAY = datetime(2026, 12, 4, 10, 0, tzinfo=ET)


def _assert_live_settings_file_still_matches_repo_template() -> None:
    """VPS operators edit config/settings.yaml; only check when it still matches git HEAD."""
    path = ROOT / "config" / "settings.yaml"
    if not path.exists():
        return
    try:
        committed = subprocess.check_output(["git", "show", "HEAD:config/settings.yaml"], cwd=ROOT)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return
    on_disk = path.read_bytes()
    if hashlib.sha256(on_disk).hexdigest() != hashlib.sha256(committed).hexdigest():
        return
    assert hashlib.sha256(on_disk).hexdigest() == SETTINGS_HASH
FLAT_AT = datetime(2026, 12, 4, 15, 55, tzinfo=ET)


class Broker:
    def __init__(self, positions=None) -> None:
        self.submitted = []
        self.positions = list(positions or [])

    def submit_order(self, request):
        self.submitted.append(request)
        if type(request) is MarketOrderRequest:
            self.positions = []
        return SimpleNamespace(
            id="order-1",
            status="filled",
            filled_avg_price=100.0,
            filled_at=datetime.now(ET),
        )

    def list_positions(self):
        return self.positions

    def get_all_positions(self):
        return self.positions

    def get_clock(self):
        return SimpleNamespace(is_open=True)

    def get_order_by_id(self, _order_id):
        return SimpleNamespace(status="filled", filled_avg_price=10.0)

    def get_orders(self, filter=None):  # noqa: A002
        return []

    def cancel_order_by_id(self, _order_id):
        return None


class Stream:
    def subscribe_quotes(self, handler, *symbols):
        return None

    def subscribe_bars(self, handler, *symbols):
        return None

    def subscribe_trade_updates(self, handler):
        return None

    def stop(self):
        return None


def _client(tmp_path: Path, environ: dict, restarter, broker=None) -> TestClient:
    target = tmp_path / "settings.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    copy_example_settings(target)
    merged = dict(environ)
    merged.setdefault("DASHBOARD_PASSWORD", "test-dashboard")
    app = create_app(
        settings_path=target,
        db_path=tmp_path / "phase6.db",
        environ=merged,
        restarter=restarter,
        halt_path=tmp_path / "halt",
        broker=broker,
        cache_dirs=[tmp_path / "cache"],
        log_dir=tmp_path / "logs",
    )
    client = TestClient(app)
    assert client.post("/api/login", json={"password": merged["DASHBOARD_PASSWORD"]}).status_code == 200
    return client


def _held(tmp_path: Path):
    broker = Broker()
    risk = RiskManager(SETTINGS, 100_000)
    trader = SymbolTrader(
        "NVDA",
        SETTINGS,
        risk,
        broker,
        TradeParams(),
        db_path=tmp_path / "phase6.db",
        log_dir=tmp_path,
    )
    trader.state = TraderState.IN_POSITION
    trader.side = "long"
    trader.qty = 3
    trader.bid = 100.0
    trader.ask = 100.1
    return trader, broker, risk


def _engine(trader, risk, clock):
    return LiveEngine(
        SETTINGS,
        risk,
        [trader],
        Stream(),
        Stream(),
        data_factory=Stream,
        trade_factory=Stream,
        log_dir=trader.log_dir,
        clock_getter=clock,
    )


def test_password_gate_rejects_requests_without_a_session(tmp_path: Path):
    target = tmp_path / "settings.yaml"
    copy_example_settings(target)
    app = create_app(
        settings_path=target,
        db_path=tmp_path / "phase6.db",
        environ={"DASHBOARD_PASSWORD": "test-dashboard"},
        restarter=lambda: None,
        halt_path=tmp_path / "halt",
        cache_dirs=[tmp_path / "cache"],
        log_dir=tmp_path / "logs",
    )
    client = TestClient(app)
    page = client.get("/")
    assert page.status_code == 200
    assert 'id="login-form"' in page.text
    assert client.get("/api/status").status_code == 401
    assert client.post("/api/login", json={"password": "wrong"}).status_code == 401
    assert client.get("/api/status").status_code == 401
    assert client.post("/api/login", json={"password": "test-dashboard"}).status_code == 200
    assert client.get("/api/status").status_code == 200
    locked = TestClient(
        create_app(
            settings_path=target,
            db_path=tmp_path / "locked.db",
            environ={"DASHBOARD_PASSWORD": ""},
            restarter=lambda: None,
            halt_path=tmp_path / "halt-locked",
        )
    )
    assert locked.post("/api/login", json={"password": ""}).status_code == 401


def test_live_is_refused_when_keys_are_empty(tmp_path: Path):
    calls = []
    client = _client(tmp_path, {}, calls.append)
    body = client.get("/api/settings").json()
    for key in (
        "trading_environment",
        "llm_provider",
        "llm_model",
        "llm_enabled",
        "daily_profit_target_pct",
        "max_daily_loss_pct",
        "max_trade_loss_pct",
        "max_trades_per_day",
        "min_position_value_usd",
        "max_daily_stocks",
        "max_concurrent_positions",
        "capital_allocation_mode",
        "trading_hours",
        "reference_symbols",
        "target_dna_profile",
        "optimizer_bounds",
        "simulator_physics",
        "learning_settings",
    ):
        assert key in body
    before = (tmp_path / "settings.yaml").read_bytes()
    response = client.post("/api/settings", json={"trading_environment": "live"})
    assert response.status_code == 400
    assert response.json()["detail"] == "live keys are empty"
    assert (tmp_path / "settings.yaml").read_bytes() == before
    assert calls == []
    assert load_settings(tmp_path / "settings.yaml").trading_environment == "paper"
    page = client.get("/")
    assert page.status_code == 200
    for label in ("Live monitor", "Chart inspector", "DNA + risk", "Learning", "Logs", "Emergency Stop"):
        assert label in page.text
    _assert_live_settings_file_still_matches_repo_template()


def test_live_save_restarts_only_after_keys_exist(tmp_path: Path):
    calls = []
    client = _client(
        tmp_path,
        {"ALPACA_LIVE_API_KEY": "present", "ALPACA_LIVE_SECRET_KEY": "present"},
        lambda: calls.append("restart"),
    )
    response = client.post("/api/settings", json={"trading_environment": "live"})
    assert response.status_code == 200
    assert response.json()["restarted"] is True
    assert calls == ["restart"]
    assert load_settings(tmp_path / "settings.yaml").trading_environment == "live"
    _assert_live_settings_file_still_matches_repo_template()


def test_holiday_and_weekend_stay_idle(tmp_path: Path):
    closed = SimpleNamespace(is_open=False)
    assert session_is_open(FRIDAY, SETTINGS, closed) is False
    saturday = datetime(2026, 12, 5, 10, 0, tzinfo=ET)
    assert session_is_open(saturday, SETTINGS, SimpleNamespace(is_open=True)) is False
    trader, broker, risk = _held(tmp_path)
    engine = _engine(trader, risk, lambda: closed)
    engine.poll(FRIDAY)
    engine.poll(FLAT_AT)
    assert broker.submitted == []
    assert risk.trading_halted is False
    close_handlers()


def test_fifteen_fifty_five_flattens_with_a_market_order(tmp_path: Path):
    assert liquidation_due(FLAT_AT, SETTINGS) is True
    assert liquidation_due(datetime(2026, 12, 4, 15, 54, tzinfo=ET), SETTINGS) is False
    trader, broker, risk = _held(tmp_path)
    broker.positions = [SimpleNamespace(symbol="NVDA", qty="3")]
    engine = _engine(trader, risk, None)
    engine.bind_runtime(broker, trader.db_path, {})
    engine.poll(datetime(2026, 12, 4, 15, 54, tzinfo=ET))
    before_flat = len(broker.submitted)
    engine.poll(FLAT_AT)
    market_orders = [
        order for order in broker.submitted[before_flat:] if type(order) is MarketOrderRequest
    ]
    assert len(market_orders) >= 1
    order = market_orders[-1]
    assert type(order) is MarketOrderRequest
    assert order.side == OrderSide.SELL
    assert order.time_in_force == TimeInForce.DAY
    assert order.qty == 3
    assert risk.trading_halted is True
    engine.poll(datetime(2026, 12, 4, 15, 56, tzinfo=ET))
    assert not broker.positions
    close_handlers()


def test_emergency_stop_uses_a_market_order_only_for_a_position(tmp_path: Path):
    flat = Broker()
    quiet = _client(tmp_path / "flat", {}, lambda _value: None, broker=flat)
    quiet_body = quiet.post("/api/emergency-stop").json()
    assert quiet_body["halted"] is True and quiet_body["closed"] == 0
    assert flat.submitted == []
    held = Broker([SimpleNamespace(symbol="NVDA", qty="2")])
    client = _client(tmp_path / "held", {}, lambda _value: None, broker=held)
    body = client.post("/api/emergency-stop").json()
    assert body["halted"] is True and body["closed"] == 1
    order = held.submitted[0]
    assert type(order) is MarketOrderRequest
    assert order.side == OrderSide.SELL
    assert order.qty == 2
    assert order.time_in_force == TimeInForce.DAY


def test_chart_uses_the_snapshot_timeframe_and_stepped_stop(tmp_path: Path):
    cache = tmp_path / "cache" / "NVDA"
    cache.mkdir(parents=True)
    start = pd.Timestamp("2026-12-04 14:30", tz="UTC")
    pd.DataFrame(
        {
            "timestamp": pd.date_range(start, periods=6, freq="1min"),
            "open": [10, 11, 12, 13, 14, 15],
            "high": [11, 12, 13, 14, 15, 16],
            "low": [9, 10, 11, 12, 13, 14],
            "close": [10.5, 11.5, 12.5, 13.5, 14.5, 15.5],
            "volume": [100, 100, 100, 100, 100, 100],
        }
    ).to_parquet(cache / "2026-12-04_bars.parquet")
    pd.DataFrame(
        {
            "timestamp": pd.date_range(start, periods=4, freq="1s"),
            "bid": [10.0, 10.1, 10.2, 10.3],
            "ask": [10.2, 10.3, 10.4, 10.5],
        }
    ).to_parquet(cache / "2026-12-04_quotes_1s.parquet")
    conn = connect(tmp_path / "phase6.db")
    conn.execute(
        """
        INSERT INTO trades (
            trade_id, mode, date, symbol, side, entry_time, entry_price, exit_time, exit_price,
            qty, pnl_usd, params_snapshot_json
        ) VALUES (?, 'paper', '2026-12-04', 'NVDA', 'long', ?, 10.2, ?, 15.5, 1, 5.3, ?)
        """,
        ("t1", start.isoformat(), (start + pd.Timedelta(minutes=5)).isoformat(), '{"timeframe": "5m"}'),
    )
    conn.execute(
        "INSERT INTO trade_events (trade_id, timestamp, event_type, price, stop_price) VALUES (?, ?, 'stop_set', 10, 9.5)",
        ("t1", start.isoformat()),
    )
    conn.execute(
        "INSERT INTO trade_events (trade_id, timestamp, event_type, price, stop_price) VALUES (?, ?, 'stop_update', 11, 10.4)",
        ("t1", (start + pd.Timedelta(minutes=3)).isoformat()),
    )
    conn.close()
    client = _client(tmp_path, {}, lambda _value: None)
    payload = client.get("/api/chart-data", params={"trade_id": "t1"}).json()
    assert payload["timeframe"] == "5m"
    assert payload["auto_timeframe"] == "5m"
    assert payload["candles"]
    assert len(payload["candles"]) < 6
    assert payload["bid"] and payload["ask"]
    assert [point["value"] for point in payload["stops"]][:1] == [9.5]
    assert payload["stops"][-1]["value"] == 10.4
    assert len(payload["markers"]) == 2
    assert payload["open_window"] == {
        "start": int(start.timestamp()),
        "end": int((start + pd.Timedelta(minutes=5)).timestamp()),
    }
    override = client.get("/api/chart-data", params={"trade_id": "t1", "timeframe": "1m"}).json()
    assert override["timeframe"] == "1m"
    assert len(override["candles"]) == 6


def test_chart_fetches_a_missing_traded_session(tmp_path: Path):
    cache = tmp_path / "cache"
    conn = connect(tmp_path / "phase6.db")
    conn.execute(
        """
        INSERT INTO trades (
            trade_id, mode, date, symbol, side, entry_time, entry_price, exit_time, exit_price,
            qty, pnl_usd, params_snapshot_json
        ) VALUES (?, 'paper', '2026-12-09', 'IBIT', 'short', ?, 28.5, ?, 28.6, 100, -10, '{}')
        """,
        ("today-1", FRIDAY.isoformat(), FLAT_AT.isoformat()),
    )
    conn.close()
    calls = []

    class FakeDownloader:
        def __init__(self, _app) -> None:
            pass

        def ensure_symbol_day(self, symbol, day, now=None):
            calls.append((symbol, day))
            folder = cache / symbol
            folder.mkdir(parents=True, exist_ok=True)
            start = pd.Timestamp("2026-12-09 14:30", tz="UTC")
            pd.DataFrame(
                {
                    "timestamp": pd.date_range(start, periods=3, freq="1min"),
                    "open": [28.4, 28.5, 28.6],
                    "high": [28.5, 28.6, 28.7],
                    "low": [28.3, 28.4, 28.5],
                    "close": [28.45, 28.55, 28.65],
                    "volume": [100, 100, 100],
                }
            ).to_parquet(folder / "2026-12-09_bars.parquet")
            pd.DataFrame(
                {
                    "timestamp": pd.date_range(start, periods=2, freq="1s"),
                    "bid": [28.4, 28.5],
                    "ask": [28.42, 28.52],
                }
            ).to_parquet(folder / "2026-12-09_quotes_1s.parquet")
            return SimpleNamespace(cached=[], fetched=[(symbol, day)])

    target = tmp_path / "settings.yaml"
    copy_example_settings(target)
    app = create_app(
        settings_path=target,
        db_path=tmp_path / "phase6.db",
        environ={"DASHBOARD_PASSWORD": "test-dashboard"},
        restarter=lambda: None,
        cache_dirs=[cache],
        log_dir=tmp_path / "logs",
    )
    app.state.chart_downloader_factory = lambda _app: FakeDownloader(_app)
    client = TestClient(app)
    login = client.post("/api/login", json={"password": "test-dashboard"})
    assert login.status_code == 200
    payload = client.get("/api/chart-data", params={"trade_id": "today-1"}).json()
    assert calls == [("IBIT", date(2026, 12, 9))]
    assert payload["candles"]
    assert "no cached bars" not in payload["note"]


def test_header_shows_paper_cash_beside_daily_pnl(tmp_path: Path):
    class Account:
        def __init__(self) -> None:
            self.calls = 0

        def get_account(self):
            self.calls += 1
            return SimpleNamespace(cash="44022.98", equity="44022.98")

    account = Account()
    target = tmp_path / "settings.yaml"
    copy_example_settings(target)
    app = create_app(
        settings_path=target,
        db_path=tmp_path / "phase6.db",
        environ={"DASHBOARD_PASSWORD": "test-dashboard"},
        restarter=lambda: None,
        halt_path=tmp_path / "halt",
        cache_dirs=[tmp_path / "cache"],
        log_dir=tmp_path / "logs",
        account=account,
    )
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "test-dashboard"}).status_code == 200
    assert client.get("/api/status").json()["cash_usd"] == 44022.98
    assert client.get("/api/status").json()["cash_usd"] == 44022.98
    assert account.calls == 1
    page = client.get("/").text
    header = page.split("<header", 1)[1].split("</header>", 1)[0]
    assert header.index(">Daily PnL<") < header.index(">Cash<") < header.index('id="watchdog"')
    assert 'id="cash"' in header
    assert "status.cash_usd" in page
    keyless = _client(tmp_path / "keyless", {}, lambda: None)
    assert keyless.get("/api/status").json()["cash_usd"] is None


def test_header_status_lights_report_alpaca_engine_and_trading(tmp_path: Path):
    class Account:
        def __init__(self, positions) -> None:
            self.positions = positions

        def get_account(self):
            return SimpleNamespace(cash="44022.98")

        def get_clock(self):
            return SimpleNamespace(is_open=False)

        def get_all_positions(self):
            return self.positions

    class Down:
        def get_account(self):
            raise ConnectionError("alpaca down")

    def app_with(folder: str, account, probe):
        target = tmp_path / folder / "settings.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        copy_example_settings(target)
        app = create_app(
            settings_path=target,
            db_path=tmp_path / folder / "phase6.db",
            environ={"DASHBOARD_PASSWORD": "test-dashboard"},
            restarter=lambda: None,
            halt_path=tmp_path / folder / "halt",
            cache_dirs=[tmp_path / "cache"],
            log_dir=tmp_path / folder / "logs",
            account=account,
            engine_probe=probe,
        )
        client = TestClient(app)
        assert client.post("/api/login", json={"password": "test-dashboard"}).status_code == 200
        return client

    status = app_with("up", Account([]), lambda: "up").get("/api/status").json()
    assert status["alpaca"] == "connected"
    assert status["engine"] == "up"
    assert status["cash_usd"] == 44022.98
    assert status["trading"]["state"] == "Market closed"
    assert status["trading"]["can_place_orders"] is False

    def broken_probe():
        raise OSError("no systemctl")

    failed = app_with("down", Down(), broken_probe).get("/api/status")
    assert failed.status_code == 200
    payload = failed.json()
    assert payload["alpaca"] == "unavailable"
    assert payload["cash_usd"] is None
    assert payload["engine"] == "unavailable"
    assert payload["trading"]["state"] == "Engine down"

    page = app_with("page", Account([]), lambda: "up").get("/").text
    header = page.split("<header", 1)[1].split("</header>", 1)[0]
    order = [header.index(marker) for marker in (">Daily PnL<", ">Cash<", ">Alpaca<", ">Server<", ">Trading<", 'id="watchdog"')]
    assert order == sorted(order)
    assert "renderStatusLights(status)" in page
    assert 'class="sticky top-0' in page


def test_trading_state_covers_each_header_word():
    from web_dashboard.app import trading_state

    open_at = datetime(2026, 12, 8, 11, 0, tzinfo=ET)
    late = datetime(2026, 12, 8, 15, 57, tzinfo=ET)
    held = [{"symbol": "BE", "side": "short", "qty": 225.0}]

    def word(now=open_at, **changes):
        values = {"engine": "up", "halted": False, "market_open": True, "positions": [], "watchlist_count": 4}
        values.update(changes)
        return trading_state(now, SETTINGS, **values)

    assert word(engine="down")["state"] == "Engine down"
    assert word(halted=True)["state"] == "Halted"
    assert word(market_open=None)["state"] == "Unknown"
    assert word(market_open=False)["state"] == "Market closed"
    trading = word(positions=held)
    assert trading["state"] == "Trading"
    assert "BE short 225" in trading["detail"]
    assert word(now=late)["state"] == "Closing out"
    assert word(watchlist_count=0)["state"] == "No watchlist"
    flat = word()
    assert flat == {
        "state": "Flat",
        "can_place_orders": True,
        "in_window": True,
        "detail": "Inside the trading window with no open position. The engine enters when the rules pass.",
    }
    assert word(now=late)["in_window"] is False


def test_live_monitor_trades_are_todays_paper_trades_only(tmp_path: Path):
    day = datetime.now(ET).date().isoformat()
    conn = connect(tmp_path / "phase6.db")
    rows = (
        ("paper-today", "paper", day, "BE", "short", day + "T14:57:00-05:00", 193.53, day + "T15:55:00-05:00", 195.5, 516, -1016.52, "session_flat_1555"),
        ("backtest-today", "backtest", day, "NBIS", "long", day + "T10:00:00-05:00", 100.0, day + "T11:00:00-05:00", 101.0, 10, 10.0, "stop"),
        ("paper-old", "paper", "2026-12-01", "IBIT", "long", "2026-12-01T10:00:00-05:00", 30.0, None, None, 10, None, None),
    )
    for row in rows:
        conn.execute(
            """
            INSERT INTO trades (trade_id, mode, date, symbol, side, entry_time, entry_price, exit_time,
                                exit_price, qty, pnl_usd, exit_reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            row,
        )
    for stop in (194.37, 194.1):
        conn.execute(
            "INSERT INTO trade_events (trade_id, timestamp, event_type, stop_price) VALUES ('paper-today', ?, 'stop_set', ?)",
            (day + "T14:57:02-05:00", stop),
        )
    conn.close()
    client = _client(tmp_path, {}, lambda: None)
    payload = client.get("/api/trades/today").json()
    assert payload["day"] == day
    assert [row["trade_id"] for row in payload["rows"]] == ["paper-today"]
    trade = payload["rows"][0]
    assert trade["stop_price"] == 194.1
    assert trade["exit_reason"] == "session_flat_1555"
    assert trade["pnl_on_notional_pct"] == -1016.52 / (193.53 * 516) * 100.0
    assert abs(trade["entry_amount_usd"] - 516 * 193.53) < 1e-6
    assert abs(trade["exit_amount_usd"] - 516 * 195.5) < 1e-6
    page = client.get("/").text
    for label in ('"Opening amount"', '"Closing amount"', '"Bought back"', '"Sold"', '"Bought"'):
        assert label in page
    assert 'get("/api/trades/today")' in page
    assert "No paper trades today." in page
    assert "Backtests are only in the optimizer table." in page
    for label in ('"Symbol"', '"Side"', '"Qty"', '"Entry"', '"Exit"', '"Stop"', '"PnL $"', '"PnL %"', '"Time (New York)"', '"Why it closed"'):
        assert label in page
    assert "Closed at 15:55 New York" in page
    assert '["Mode", "paper, live, or backtest."]' not in page


def test_live_monitor_api_returns_engine_snapshots(tmp_path: Path):
    import json

    day = datetime.now(ET).date().isoformat()
    db = tmp_path / "phase6.db"
    conn = connect(db)
    conn.execute(
        "INSERT INTO daily_watchlist (date, symbol, similarity_score) VALUES (?, 'IBIT', 88.0)",
        (day,),
    )
    sample = {
        "symbol": "IBIT",
        "updated_at": f"{day}T15:00:00-05:00",
        "current": {"bid": 50.1, "ask": 50.2, "last": 50.15, "spread_pct": 0.02},
        "entry": {
            "status": "Waiting for a long breakout",
            "detail": "test",
            "long": {"checks": [{"label": "Spread", "pass": True, "detail": ""}]},
            "short": {"checks": []},
        },
        "exit": None,
        "engine_state": "cooldown",
    }
    conn.execute(
        """
        INSERT INTO live_monitor_state (symbol, updated_at, payload_json)
        VALUES ('IBIT', ?, ?)
        """,
        (sample["updated_at"], json.dumps(sample)),
    )
    conn.close()
    client = _client(tmp_path, {}, lambda: None)
    data = client.get("/api/live/monitor").json()
    assert data["day"] == day
    assert data["watchlist"] == ["IBIT"]
    assert data["feed_ok"] is True
    assert data["symbols"][0]["entry"]["status"] == "Waiting for a long breakout"
    page = client.get("/").text
    assert "Symbol live levels" in page
    assert "loadLiveMonitor" in page
    assert "distancePhrase" in page
    assert "to go long" in page


def test_pnl_percent_is_blank_without_qty_and_controls_have_titles(tmp_path: Path):
    assert pnl_percent(10, 50, 4) == 5.0
    assert pnl_percent(10, 50, None) is None
    assert pnl_percent(10, None, 4) is None
    day = datetime.now(ET).date().isoformat()
    conn = connect(tmp_path / "phase6.db")
    conn.execute(
        """
        INSERT INTO trades (trade_id, mode, date, symbol, side, entry_price, exit_time, qty, pnl_usd)
        VALUES ('sized', 'paper', ?, 'NVDA', 'long', 50, ?, 4, 10)
        """,
        (day, day + "T20:00:00+00:00"),
    )
    conn.execute(
        """
        INSERT INTO trades (trade_id, mode, date, symbol, side, entry_price, exit_time, qty, pnl_usd)
        VALUES ('bare', 'paper', ?, 'INTC', 'long', 20, ?, NULL, 3)
        """,
        (day, day + "T20:01:00+00:00"),
    )
    conn.close()
    client = _client(tmp_path, {}, lambda: None)
    status = client.get("/api/status").json()
    assert status["daily_pnl_usd"] == 13
    assert status["daily_pnl_pct"] is None
    rows = {row["trade_id"]: row for row in client.get("/api/trades").json()["rows"]}
    assert rows["sized"]["pnl_on_notional_pct"] == 5.0
    assert rows["bare"]["pnl_usd"] == 3
    assert rows["bare"]["pnl_on_notional_pct"] is None
    page = client.get("/").text
    for label in ("Emergency Stop", "PnL %", "Quantity is missing", "Daily PnL", "Live monitor", "DNA + risk"):
        assert label in page
    assert page.count("title=") >= 30
    assert 'title="Dashboard password' in page
    assert "Market-close every open position at Alpaca" in page


def test_simulation_days_default_to_ten_and_chart_uses_echarts(tmp_path: Path):
    from datetime import date as date_cls

    assert simulation_day_count(SETTINGS, debug=False) == 10
    assert simulation_day_count(SETTINGS, debug=True) == 1
    span = [date_cls(2026, 12, day) for day in range(1, 13)]
    assert len(span[-simulation_day_count(SETTINGS, False):]) == 10
    client = _client(tmp_path, {}, lambda: None)
    body = client.get("/api/settings").json()
    assert body["simulation_days_per_stock"] == 10
    saved = client.post("/api/settings", json={"simulation_days_per_stock": 7})
    assert saved.status_code == 200
    assert load_settings(tmp_path / "settings.yaml").simulation_days_per_stock == 7
    assert load_settings(tmp_path / "settings.yaml").trading_environment == "paper"
    page = client.get("/").text
    assert "echarts@5.5.1" in page
    assert "lightweight-charts" not in page
    assert "Strategy" in page
    for label in ("1m", "3m", "4m", "5m", "10m"):
        assert label in page
    for marker in ('id="zoom-in"', 'id="zoom-out"', 'id="zoom-reset"', "markArea", "dataZoom", "Trade open"):
        assert marker in page
    _assert_live_settings_file_still_matches_repo_template()


def test_every_enumerated_setting_is_a_combo_with_meanings(tmp_path: Path):
    import typing

    from pydantic import BaseModel

    from config.config_manager import ALLOWED_TIMEFRAMES, SETTING_CHOICES, Settings

    def literals(model, prefix=""):
        found = {}
        for name, info in model.model_fields.items():
            path = prefix + name
            annotation = info.annotation
            if typing.get_origin(annotation) is typing.Literal:
                found[path] = list(typing.get_args(annotation))
            elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
                found.update(literals(annotation, path + "."))
        return found

    expected = literals(Settings)
    expected.pop("automatic_profile.capital_allocation_mode", None)
    expected.pop("manual_profile.capital_allocation_mode", None)
    expected["optimizer_bounds.timeframe_options"] = list(ALLOWED_TIMEFRAMES)
    assert {path: list(meanings) for path, meanings in SETTING_CHOICES.items()} == expected
    for meanings in SETTING_CHOICES.values():
        assert all(text.strip() for text in meanings.values())

    client = _client(tmp_path, {}, lambda: None)
    choices = client.get("/api/settings/choices").json()
    mode = choices["capital_allocation_mode"]
    assert mode["multiple"] is False
    assert [item["value"] for item in mode["values"]] == ["dynamic_concurrent", "fixed_per_stock"]
    assert "max_concurrent_positions" in mode["values"][0]["help"]
    assert "max_daily_stocks" in mode["values"][1]["help"]
    assert choices["optimizer_bounds.timeframe_options"]["multiple"] is True
    page = client.get("/").text
    assert "/api/settings/choices" in page
    assert "choiceControl" in page
    assert "#settings-form select" in page


def test_optimizer_results_group_the_latest_backtest(tmp_path: Path):
    import json

    dropped = {
        "timeframe": "5m",
        "open_buffer_mins": 8,
        "overextension_pct": 2.5,
        "min_rvol": 1.2,
        "initial_stop_offset_pct": 0.4,
        "trailing_step_pct": 0.2,
        "stop_update_delay_sec": 5,
        "walk_rank": 1,
        "kept": False,
        "walk_id": "w2",
    }
    kept = dict(dropped)
    kept["open_buffer_mins"] = 11
    kept["walk_rank"] = 2
    kept["kept"] = True
    older = dict(kept)
    older["walk_id"] = "w1"
    older["walk_rank"] = 1
    older["open_buffer_mins"] = 3
    day = "2026-12-03"
    conn = connect(tmp_path / "phase6.db")
    conn.execute(
        """
        INSERT INTO trades (
            trade_id, mode, date, symbol, side, entry_price, exit_time, qty, pnl_usd, params_snapshot_json
        ) VALUES ('nbis-drop', 'backtest', ?, 'NBIS', 'long', 100, ?, 10, 2, ?)
        """,
        (day, day + "T20:00:00+00:00", json.dumps(dropped, sort_keys=True)),
    )
    conn.execute(
        """
        INSERT INTO trades (
            trade_id, mode, date, symbol, side, entry_price, exit_time, qty, pnl_usd, params_snapshot_json
        ) VALUES ('be-keep', 'backtest', ?, 'BE', 'long', 100, ?, 10, 50, ?)
        """,
        (day, day + "T20:01:00+00:00", json.dumps(kept, sort_keys=True)),
    )
    conn.execute(
        """
        INSERT INTO trades (
            trade_id, mode, date, symbol, side, entry_price, exit_time, qty, pnl_usd, params_snapshot_json
        ) VALUES ('old', 'backtest', '2026-12-02', 'AAA', 'long', 20, ?, 2, 9, ?)
        """,
        ("2026-12-02T20:00:00+00:00", json.dumps(older, sort_keys=True)),
    )
    conn.close()
    client = _client(tmp_path, {}, lambda: None)
    payload = client.get("/api/optimizer/results").json()
    assert payload["job"] is None
    assert [row["symbol"] for row in payload["rows"]] == ["NBIS", "BE"]
    assert payload["rows"][0]["kept"] is False
    assert payload["rows"][0]["pnl_usd"] == 2
    assert payload["rows"][0]["pnl_pct"] == 0.2
    assert payload["rows"][0]["open_buffer_mins"] == 8
    assert payload["rows"][1]["kept"] is True
    assert payload["rows"][1]["pnl_usd"] == 50
    assert payload["rows"][1]["pnl_pct"] == 5
    assert payload["rows"][1]["open_buffer_mins"] == 11
    assert payload["rows"][1]["stop_update_delay_sec"] == 5
    assert payload["rows"][0]["reason"].startswith("Dropped:")
    assert payload["rows"][1]["reason"].startswith("Kept:")
    pick = {row["symbol"]: row for row in client.get("/api/dna/pick").json()["rows"]}
    assert pick["NBIS"]["walk_note"].startswith("Dropped:")
    assert pick["NBIS"]["selected"] is False
    assert pick["BE"]["walk_note"].startswith("Kept:")
    assert pick["BE"]["selected"] is True
    page = client.get("/").text
    assert "Optimizer results" in page
    assert "Open buffer" in page
    assert "Stop delay" in page
    assert "Why" in page
    optimizer_js = page.split("function renderOptimizer", 1)[1].split("function formatElapsed", 1)[0]
    assert optimizer_js.index('["Why"') < optimizer_js.index('["Timeframe"')
    assert "DNA run" in page
    assert "How a name is picked" in page
    assert "DNA score" in page
    assert "names finished" in page
    assert "data-optimizer-bar" in page
    assert "stalled" in page
    assert "Hard gates" in page
    assert 'id="top-pane"' in page
    assert "sticky top-0" in page
    assert "same calculation" in page
    assert "text-rose-400" in page
    assert "pickCriterion" in page
    assert "row.criteria" in page
    assert "Failed criteria render in rose from the API flags." in page


def test_pick_table_shows_a_saved_drop_reason(tmp_path: Path):
    import json

    reason = "Dropped: best profit was -0.04% of entry notional, under 0.5%."
    conn = connect(tmp_path / "phase6.db")
    conn.execute(
        """
        INSERT INTO trades (
            trade_id, mode, date, symbol, side, exit_time, pnl_usd, params_snapshot_json
        ) VALUES (
            'be-drop', 'backtest', '2026-12-04', 'BE', 'long', '2026-12-04T21:00:00+00:00', -0.5, ?
        )
        """,
        (json.dumps({"walk_rank": 5, "walk_id": "walk-be", "kept": False, "reason": reason}),),
    )
    conn.execute(
        """
        INSERT INTO trades (
            trade_id, mode, date, symbol, side, exit_time, pnl_usd, params_snapshot_json
        ) VALUES (
            'soxl-keep', 'backtest', '2026-12-04', 'SOXL', 'long', '2026-12-04T21:00:00+00:00', 4, ?
        )
        """,
        (
            json.dumps(
                {
                    "walk_rank": 7,
                    "walk_id": "walk-be",
                    "kept": True,
                    "reason": "Kept: best profit was 0.83% of entry notional, at least 0.5%.",
                }
            ),
        ),
    )
    conn.close()
    client = _client(tmp_path, {}, lambda: None)
    rows = {row["symbol"]: row for row in client.get("/api/dna/pick").json()["rows"]}
    assert rows["BE"]["walk_note"] == reason
    assert rows["BE"]["selected"] is False
    assert rows["SOXL"]["selected"] is True
    results = {row["symbol"]: row for row in client.get("/api/optimizer/results").json()["rows"]}
    assert results["BE"]["reason"] == reason


def test_optimizer_lists_each_checked_day(tmp_path: Path):
    from datetime import date

    from optimizer.daily_trainer import _persist_walk

    params = {
        "timeframe": "5m",
        "open_buffer_mins": 8,
        "overextension_pct": 2.5,
        "min_rvol": 1.2,
        "initial_stop_offset_pct": 0.4,
        "trailing_step_pct": 0.2,
        "stop_update_delay_sec": 5,
    }
    day_good = date(2026, 12, 2)
    day_flat = date(2026, 12, 3)
    _persist_walk(
        tmp_path / "phase6.db",
        [day_good, day_flat],
        [
            {
                "symbol": "BE",
                "rank": 1,
                "kept": True,
                "pnl_pct": 1.2,
                "reason": "Kept: best profit was 1.20% of entry notional, at least 0.5%.",
                "params": params,
                "trades": [],
            }
        ],
        "walk-days",
        ranked_count=3,
        trials=5,
        floor_pct=0.5,
        skip_trade_persist=True,
    )
    client = _client(tmp_path, {}, lambda: None)
    payload = client.get("/api/optimizer/results").json()
    rows = payload["rows"]
    assert len(rows) == 2
    assert {row["date"] for row in rows} == {"2026-12-02", "2026-12-03"}
    assert all(row["symbol"] == "BE" for row in rows)
    assert payload["walk_summary"]["replay_day_count"] == 2
    assert payload["walk_summary"]["symbols_walked"] == 1
    assert payload["walk_summary"]["symbols_ranked"] == 3


def test_pick_stocks_route_accepts_post(tmp_path: Path, monkeypatch):
    import data_engine.screener as screener

    monkeypatch.setattr(
        screener,
        "pick_stocks",
        lambda *args, **kwargs: [
            {"symbol": "BE", "status": "pass", "passed": True, "similarity": 80.0},
            {"symbol": "NBIS", "status": "fail", "passed": False, "similarity": 20.0},
        ],
    )
    client = _client(tmp_path, {}, lambda: None)
    started = client.post("/api/dna/pick")
    assert started.status_code == 200
    body = started.json()
    assert body["state"] == "running"
    assert body["job_id"]
    page = client.get("/").text
    assert "Pick stocks" in page
    assert "/api/dna/pick" in page


def test_manual_optimizer_replays_the_saved_session_count(tmp_path: Path, monkeypatch):
    import time

    import data_engine.screener as screener
    import optimizer.daily_trainer as trainer

    captured = {}

    def fake_pick(*_args, **_kwargs):
        return [
            {"symbol": "BE", "similarity": 77.5, "status": "pass", "dna_reference": True, "passed": True},
            {"symbol": "EVRL", "similarity": None, "status": "fail", "fail_reasons": ["cache"], "dna_reference": False},
        ]

    def fake_run_trainer(**kwargs):
        captured.update(kwargs)
        return trainer.TrainResult(
            symbols=[],
            runtime_sec=0.0,
            peak_rss_mb=0.0,
            trials=12,
            days=4,
            analyst_source="quantitative",
            watchlist_date="2026-12-04",
            walk=[
                {
                    "symbol": "BE",
                    "kept": False,
                    "reason": "Dropped: no closed trade, so profit was not at least 0.5% of entry notional.",
                    "pnl_pct": None,
                    "params": {},
                }
            ],
        )

    monkeypatch.setattr(screener, "pick_stocks", fake_pick)
    monkeypatch.setattr(trainer, "run_trainer", fake_run_trainer)
    client = _client(tmp_path, {}, lambda: None)
    started = client.post("/api/optimizer")
    assert started.status_code == 200
    job_id = started.json()["job_id"]
    job = {"state": "running"}
    for _ in range(50):
        job = client.get("/api/jobs/" + job_id).json()
        if job["state"] != "running":
            break
        time.sleep(0.05)
    assert job["state"] == "done"
    assert captured["debug"] is False
    assert captured["symbols"] == ["BE"]
    rows = {row["symbol"]: row for row in client.get("/api/dna/pick").json()["rows"]}
    assert rows["BE"]["selected"] is False
    assert rows["BE"]["walk_note"].startswith("Dropped:")
    assert rows["EVRL"]["walk_note"] == "Not reached. The ranked list ended before this name."
    assert rows["EVRL"]["selected"] is False
    assert job["progress"]["total"] >= 1


def test_optimizer_sends_every_ranked_name(tmp_path: Path, monkeypatch):
    import time

    import data_engine.screener as screener
    import optimizer.daily_trainer as trainer

    names = ["NBIS", "IREN", "ANT", "SNDK", "BE", "PATH"]
    captured = {}

    def fake_pick(*_args, **_kwargs):
        return [{"symbol": name, "similarity": 90 - index, "status": "pass"} for index, name in enumerate(names)]

    def fake_run_trainer(**kwargs):
        captured["symbols"] = list(kwargs["symbols"])
        return trainer.TrainResult(
            symbols=[],
            runtime_sec=0.0,
            peak_rss_mb=0.0,
            trials=1,
            days=1,
            analyst_source="quantitative",
            watchlist_date="2026-12-04",
            walk=[],
        )

    monkeypatch.setattr(screener, "pick_stocks", fake_pick)
    monkeypatch.setattr(trainer, "run_trainer", fake_run_trainer)
    client = _client(tmp_path, {}, lambda: None)
    job_id = client.post("/api/optimizer").json()["job_id"]
    job = {"state": "running"}
    for _ in range(50):
        job = client.get("/api/jobs/" + job_id).json()
        if job["state"] != "running":
            break
        time.sleep(0.05)
    assert job["state"] == "done"
    assert captured["symbols"] == names
    assert job["progress"]["total"] >= len(names)


def test_quiet_optimizer_reads_stalled(tmp_path: Path):
    import time

    from web_dashboard.app import OPTIMIZER_STALL_SEC

    client = _client(tmp_path, {}, lambda: None)
    now = time.time()
    client.app.state.jobs["live"] = {
        "id": "live",
        "kind": "optimizer",
        "state": "running",
        "error": None,
        "result": None,
        "started_at": now - 400,
        "heartbeat_at": now - (OPTIMIZER_STALL_SEC + 5),
        "progress": {"phase": "walk", "symbol": "BE", "day": "2026-12-04", "finished": 2},
    }
    quiet = client.get("/api/jobs/live").json()
    assert quiet["state"] == "stalled"
    assert quiet["progress"]["symbol"] == "BE"
    assert quiet["progress"]["day"] == "2026-12-04"
    assert quiet["progress"]["finished"] == 2
    assert quiet["elapsed_sec"] >= 400
    client.app.state.jobs["live"]["heartbeat_at"] = time.time()
    fresh = client.get("/api/optimizer/results").json()["job"]
    assert fresh["state"] == "running"
    assert fresh["progress"]["symbol"] == "BE"
    assert fresh["elapsed_sec"] >= 400


def test_dna_risk_tab_fields_save_and_reload(tmp_path: Path):
    from config.config_manager import Settings

    client = _client(tmp_path, {}, lambda: None)
    base = Settings.model_validate(client.get("/api/settings").json())
    proposed = Settings.model_validate(
        {
            **base.model_dump(),
            "daily_profit_target_pct": 2.1,
            "max_daily_loss_pct": 1.6,
            "max_trade_loss_pct": 0.55,
            "max_trades_per_day": 11,
            "min_position_value_usd": 2600,
            "max_daily_stocks": 3,
            "max_concurrent_positions": 2,
            "open_buffer_mins": 7,
            "optimizer_trials": 14,
            "min_traded_pnl_pct": 0.55,
            "simulation_days_per_stock": 9,
            "reference_symbols": ["AAA", "BBB"],
            "target_dna_profile": {
                **base.target_dna_profile.model_dump(),
                "target_adr_pct": 4.5,
                "target_intraday_5m_atr_pct": 0.5,
                "min_dollar_volume": 400_000_000,
                "max_spread_pct": 0.09,
                "min_stock_price": 16.0,
                "max_stock_price": 900.0,
            },
            "optimizer_bounds": {
                **base.optimizer_bounds.model_dump(),
                "overextension_pct": {"min": 1.6, "max": 4.8},
                "min_rvol": {"min": 0.9, "max": 2.4},
                "initial_stop_offset_pct": {"min": 0.16, "max": 0.55},
                "trailing_step_pct": {"min": 0.11, "max": 0.35},
                "stop_update_delay_sec": {"min": 3, "max": 11},
            },
            "simulator_physics": {
                **base.simulator_physics.model_dump(),
                "measured_latency_ms": 210,
                "measured_slippage_pct": 0.021,
                "stop_slippage_multiplier": 1.3,
                "auto_calibrate_physics": False,
            },
            "learning_settings": {
                **base.learning_settings.model_dump(),
                "auto_tighten_bounds": True,
                "blacklist_poor_fill_symbols": False,
                "max_allowed_sim_vs_live_drift_pct": 0.2,
            },
        }
    ).model_dump()
    saved = client.post("/api/settings", json=proposed)
    assert saved.status_code == 200, saved.json()
    reloaded = load_settings(client.app.state.settings_path)
    assert reloaded.daily_profit_target_pct == 2.1
    assert reloaded.automatic_profile.daily_profit_target_pct == 2.1
    assert reloaded.simulator_physics.measured_latency_ms == 210
    assert "open_buffer_mins" not in reloaded.optimizer_bounds.model_dump()

    bad = dict(proposed)
    bad["optimizer_bounds"] = dict(proposed["optimizer_bounds"])
    bad["optimizer_bounds"]["overextension_pct"] = {"min": 9.0, "max": 1.0}
    refused = client.post("/api/settings", json=bad)
    assert refused.status_code == 422
    detail = refused.json()["detail"]
    assert isinstance(detail, list) and detail
