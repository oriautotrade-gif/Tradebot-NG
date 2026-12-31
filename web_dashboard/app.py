"""Dashboard API. Secrets stay in the environment and are never returned."""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import secrets
import subprocess
import threading
import time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import ValidationError

from config.config_manager import (
    DEFAULT_SETTINGS_PATH,
    MODE_PROFILE_FIELDS,
    Settings,
    load_settings,
    save_settings,
    setting_choices,
)
from config.mode_profiles import manual_mode, resolve_watchlist_symbols
from db.database import DEFAULT_DB_PATH, connect
from live_trader.engine import HALT_PATH, LIQUIDATE_AT, LIVE_KEY, LIVE_SECRET, PAPER_KEY, PAPER_SECRET, session_is_open

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
LOG_DIR = ROOT / "logs"
OPTIMIZER_STALL_SEC = 120
OPTIMIZER_QUOTES_STALL_SEC = 900
DASHBOARD_RECONCILE_MIN_SEC = 12.0
LIVE_MONITOR_CACHE_TTL_SEC = 2.5
TRADES_TODAY_CACHE_TTL_SEC = 1.5
LOG_NAMES = (
    "live_trader.log",
    "errors_and_alerts.log",
    "optimizer.log",
    "learning.log",
    "orders.log",
)
TIMEFRAME_MINUTES = {"1m": 1, "3m": 3, "4m": 4, "5m": 5, "10m": 10, "rolling_5m": 5}
SESSION_COOKIE = "dashboard_session"
SESSION_SALT = b"deal-machine-dashboard-v1"
SECRET_TOKENS = ("api_key", "secret", "bearer ", "re_", "password", "smtp_pass")


def create_app(
    *,
    settings_path: Path | None = None,
    db_path: Path | None = None,
    environ: dict | None = None,
    restarter=None,
    halt_path: Path | None = None,
    broker=None,
    cache_dirs: list[Path] | None = None,
    log_dir: Path | None = None,
    account=None,
    engine_probe=None,
) -> FastAPI:
    app = FastAPI(title="Deal Machine")
    app.state.settings_path = Path(settings_path) if settings_path is not None else DEFAULT_SETTINGS_PATH
    app.state.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    app.state.environ = environ
    app.state.restarter = restarter or _restart_engine
    app.state.halt_path = Path(halt_path) if halt_path is not None else HALT_PATH
    app.state.broker = broker
    app.state.account = account
    app.state.cash = (None, 0.0)
    app.state.engine_probe = engine_probe or _systemd_state
    app.state.cash_lock = threading.Lock()
    app.state.cache_dirs = cache_dirs if cache_dirs is not None else _default_caches()
    app.state.log_dir = Path(log_dir) if log_dir is not None else LOG_DIR
    app.state.jobs = {}
    app.state.job_lock = threading.Lock()
    app.state.pick_rows = []
    app.state.manual_replay = {"rows": [], "meta": {}}
    app.state.sessions = set()
    app.state.dashboard_reconcile_lock = threading.Lock()
    app.state.dashboard_reconcile_last_at = 0.0
    app.state.live_monitor_cache = None  # tuple[dict, float monotonic]
    app.state.trades_today_cache = None  # tuple[dict, str day, float monotonic]

    @app.middleware("http")
    async def password_gate(request: Request, call_next):
        if request.url.path == "/" and request.method == "GET":
            return await call_next(request)
        if request.url.path == "/api/login" and request.method == "POST":
            return await call_next(request)
        token = request.cookies.get(SESSION_COOKIE)
        if _session_valid(app, token):
            return await call_next(request)
        return JSONResponse(status_code=401, content={"detail": "login required"})

    @app.get("/")
    def index():
        return _dashboard_index_response()

    @app.post("/api/login")
    def login(body: dict, response: Response):
        supplied = str(body.get("password") or "")
        expected = _dashboard_password(app)
        if not expected or len(supplied) != len(expected) or not secrets.compare_digest(supplied, expected):
            raise HTTPException(status_code=401, detail="login required")
        token = _session_token(app)
        app.state.sessions.add(token)
        response.set_cookie(SESSION_COOKIE, token, httponly=True, samesite="lax", path="/")
        return {"ok": True}

    @app.get("/api/status")
    async def status():
        from starlette.concurrency import run_in_threadpool

        return await run_in_threadpool(_status_payload, app)

    @app.get("/api/settings")
    def get_settings():
        return load_settings(app.state.settings_path).model_dump()

    @app.get("/api/settings/choices")
    def get_setting_choices():
        return setting_choices()

    @app.post("/api/settings")
    async def post_settings(body: dict):
        from starlette.concurrency import run_in_threadpool

        from utils.logger import emit_log

        wall = time.perf_counter()
        timings: dict[str, float] = {}
        patch = dict(body) if isinstance(body, dict) else {}
        editing_profile = patch.pop("editing_profile", None)
        mirror_body = dict(patch)
        if editing_profile in {"automatic", "manual"}:
            mirror_body["editing_profile"] = editing_profile
        t0 = time.perf_counter()
        current = load_settings(app.state.settings_path)
        timings["load_current_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        t0 = time.perf_counter()
        proposed = _merge_settings(current, patch)
        timings["merge_validate_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        switching_live = proposed.trading_environment == "live" and current.trading_environment != "live"
        staying_live = proposed.trading_environment == "live"
        if staying_live and not _live_keys_present(_env(app)):
            raise HTTPException(status_code=400, detail="live keys are empty")
        t0 = time.perf_counter()
        proposed = _mirror_profile_edits(proposed, mirror_body)
        timings["mirror_profile_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        save_timings = await run_in_threadpool(
            save_settings,
            proposed,
            app.state.settings_path,
            source="dashboard",
            actor="user",
            before=current,
            defer_post_save=True,
            collect_timings=True,
        )
        if save_timings:
            timings.update(save_timings)
        restarted = False
        mode_changed = proposed.trading_mode != current.trading_mode
        if switching_live:
            await run_in_threadpool(app.state.restarter)
            restarted = True
        timings["handler_total_ms"] = round((time.perf_counter() - wall) * 1000.0, 2)
        try:
            emit_log(
                "dashboard",
                "INFO",
                "settings saved",
                event_type="settings_save_timings",
                context=timings,
                log_dir=app.state.log_dir,
            )
        except Exception:
            pass
        return {
            "ok": True,
            "trading_environment": proposed.trading_environment,
            "trading_mode": proposed.trading_mode,
            "restarted": restarted,
            "needs_engine_restart": mode_changed and not restarted,
        }

    @app.post("/api/dna/calibrate")
    def dna_calibrate():
        _require_automatic_trading(app, "DNA calibration")
        job_id = _start_job(app, "dna", lambda: _run_dna(app.state.settings_path))
        return {"job_id": job_id, "state": "running"}

    @app.post("/api/dna/pick")
    def dna_pick():
        _require_automatic_trading(app, "Stock pick")
        job_id = _start_job(app, "pick", lambda: _run_pick(app))
        return {"job_id": job_id, "state": "running"}

    @app.get("/api/dna/pick")
    def dna_pick_result():
        return {"job": _latest_job(app, "pick"), "rows": _pick_rows(app)}

    @app.post("/api/optimizer")
    def start_optimizer():
        _require_automatic_trading(app, "Optimizer")
        job_id = _start_job(app, "optimizer", lambda: _run_optimizer(app))
        return {"job_id": job_id, "state": "running"}

    @app.post("/api/manual/replay")
    def manual_replay_start(body: dict):
        settings = load_settings(app.state.settings_path)
        if not manual_mode(settings):
            raise HTTPException(status_code=400, detail="Manual replay is only available in manual mode")
        replay_days = body.get("replay_days")
        if replay_days is not None:
            try:
                replay_days = int(replay_days)
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=422, detail="replay_days must be an integer") from exc
        use_draft = bool(body.get("use_draft"))
        draft_profile = body.get("manual_profile") if use_draft else None
        replay_stop_mode = body.get("replay_dynamic_stop_mode")
        if replay_stop_mode is not None:
            replay_stop_mode = str(replay_stop_mode).strip().lower()
            if replay_stop_mode not in {"off", "tiered", "profit_lock"}:
                raise HTTPException(
                    status_code=422,
                    detail="replay_dynamic_stop_mode must be off, tiered, or profit_lock",
                )
        job_id = _start_job(
            app,
            "manual_replay",
            lambda: _run_manual_replay_job(
                app,
                replay_days=replay_days,
                draft_profile=draft_profile,
                replay_dynamic_stop_mode=replay_stop_mode,
            ),
        )
        return {"job_id": job_id, "state": "running"}

    @app.get("/api/manual/replay/results")
    def manual_replay_results():
        payload = dict(app.state.manual_replay or {"rows": [], "meta": {}})
        payload["job"] = _latest_job(app, "manual_replay")
        return payload

    @app.get("/api/optimizer/status")
    def optimizer_run_banner():
        return _optimizer_banner(app)

    @app.get("/api/optimizer/results")
    def optimizer_results():
        return _optimizer_results(app)

    @app.get("/api/optimizer/{job_id}")
    def optimizer_status(job_id: str):
        return _job(app, job_id)

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        return _job(app, job_id)

    @app.post("/api/learning/{day}")
    def learning_for_date(day: str):
        _require_automatic_trading(app, "Learning pass")
        try:
            parsed = date.fromisoformat(day)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="date must be YYYY-MM-DD") from exc
        try:
            return _run_learning(app, parsed)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=type(exc).__name__) from exc

    @app.post("/api/apply-lesson")
    def apply_lesson(body: dict):
        _require_automatic_trading(app, "Apply lesson to optimizer bounds")
        journal_id = body.get("journal_id")
        if not isinstance(journal_id, int):
            raise HTTPException(status_code=422, detail="journal_id must be an integer")
        try:
            return _apply_lesson(app, journal_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="journal entry was not found") from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=type(exc).__name__) from exc

    @app.post("/api/emergency-stop")
    def emergency_stop():
        path = app.state.halt_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("1\n", encoding="utf-8")
        results: list[dict[str, object]] = []
        errors: list[str] = []
        try:
            from live_trader.broker_reconcile import emergency_flatten_all_positions

            client = _resolve_trading_client(app)
            results = emergency_flatten_all_positions(client, app.state.log_dir, "dashboard_emergency_stop")
        except Exception as exc:
            errors.append(_public_error(exc))
        closed = sum(1 for row in results if row.get("ok"))
        return {"halted": True, "closed": closed, "results": results, "errors": errors}

    @app.post("/api/emergency-resume")
    def emergency_resume():
        path = app.state.halt_path
        removed = False
        if path.exists():
            path.unlink()
            removed = True
        return {"halted": path.exists(), "resumed": removed}

    @app.post("/api/engine/restart")
    def restart_engine():
        snapshot = _paper_snapshot(app)
        positions = list(snapshot.get("positions") or [])
        previous_pid = _systemd_main_pid(ENGINE_UNIT)
        outcome = _invoke_engine_restart(app, previous_pid=previous_pid)
        new_pid = outcome.get("new_pid") or _systemd_main_pid(ENGINE_UNIT)
        return {
            "ok": bool(outcome.get("ok")),
            "error": outcome.get("error"),
            "open_position_count": len(positions),
            "open_positions": positions,
            "engine": _engine_state(app),
            "previous_pid": previous_pid,
            "new_pid": new_pid,
            "pid_changed": bool(
                outcome.get("ok") and previous_pid and new_pid and previous_pid != new_pid
            ),
        }

    @app.get("/api/watchlist")
    def watchlist(day: str | None = None):
        return {"day": day, "rows": _watchlist(app.state.db_path, day)}

    @app.get("/api/trades")
    def trades(mode: str | None = None, day: str | None = None):
        if mode is not None and mode not in {"paper", "live", "backtest"}:
            raise HTTPException(status_code=422, detail="mode must be paper, live, or backtest")
        return {"rows": _trades(app.state.db_path, mode, day)}

    @app.get("/api/trades/today")
    async def trades_today():
        from starlette.concurrency import run_in_threadpool

        return await run_in_threadpool(_trades_today_payload, app)

    @app.get("/api/trades/open")
    def trades_open():
        return {"rows": _open_trades(app.state.db_path)}

    @app.get("/api/live/monitor")
    async def live_monitor():
        from starlette.concurrency import run_in_threadpool

        return await run_in_threadpool(_live_monitor_payload, app)

    @app.get("/api/live/positions")
    def live_positions():
        settings = load_settings(app.state.settings_path)
        try:
            environ = _env(app)
            broker = app.state.broker
            if broker is None:
                from live_trader.engine import connect_broker

                broker, _, _ = connect_broker(settings, environ)
            rows = fetch_open_positions(broker, app.state.db_path, settings)
        except Exception:
            rows = []
        return {"rows": rows}

    @app.get("/api/chart-data")
    def chart_data(trade_id: str, timeframe: str | None = None):
        return _chart_data(app, trade_id, timeframe)

    @app.get("/api/journal")
    def journal():
        return {"rows": _journal(app.state.db_path)}

    @app.get("/api/logs")
    def logs():
        tails = {}
        for name in LOG_NAMES:
            tails[name] = _tail(app.state.log_dir / name)
        return {"git": _git_meta(), "logs": tails}

    return app


def _dashboard_build_id() -> str:
    """Changes when index.html changes so browsers can detect stale cached HTML."""
    try:
        stat = (STATIC / "index.html").stat()
        return f"{int(stat.st_mtime)}-{stat.st_size}"
    except OSError:
        return "unknown"


def _dashboard_index_response() -> Response:
    path = STATIC / "index.html"
    build = _dashboard_build_id()
    raw = path.read_text(encoding="utf-8")
    if "<!-- dashboard-build:" in raw:
        lines = raw.split("\n", 2)
        if len(lines) >= 2 and lines[1].startswith("<!-- dashboard-build:"):
            lines[1] = f"<!-- dashboard-build: {build} -->"
            body = "\n".join(lines)
        else:
            body = raw.replace("<!-- dashboard-build: dev -->", f"<!-- dashboard-build: {build} -->", 1)
    else:
        body = raw
    headers = {
        "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
        "Pragma": "no-cache",
        "Expires": "0",
        "X-Dashboard-Build": build,
    }
    return Response(content=body, media_type="text/html; charset=utf-8", headers=headers)


def _env(app: FastAPI) -> dict:
    if app.state.environ is not None:
        return {key: value or "" for key, value in app.state.environ.items()}
    from dotenv import dotenv_values

    loaded = dotenv_values(ROOT / ".env")
    return {key: value or "" for key, value in loaded.items()}


CASH_TTL_SEC = 15.0
ENGINE_UNIT = "trading-engine.service"
_EMPTY_SNAPSHOT = {
    "cash_usd": None,
    "equity_usd": None,
    "buying_power_usd": None,
    "alpaca_connected": False,
    "market_open": None,
    "positions": None,
}


def _status_payload(app: FastAPI) -> dict:
    settings = load_settings(app.state.settings_path)
    now = datetime.now(ZoneInfo(settings.trading_hours.timezone))
    pnl, percent, pnl_parts = _daily_pnl(app.state.db_path, now.date(), app)
    win_rates = _win_rate_summary(app.state.db_path, now.date())
    halted = app.state.halt_path.exists()
    snapshot = _paper_snapshot(app)
    engine = _engine_state(app)
    try:
        if manual_mode(settings):
            listed = len(resolve_watchlist_symbols(settings))
            today_rows = _manual_watchlist_rows(settings)
        else:
            listed = _watchlist_count(app.state.db_path, now.date())
            today_rows = _watchlist(app.state.db_path, now.date().isoformat())
    except Exception:
        listed = 0
        today_rows = []
    alert = _dashboard_alert(engine, session_is_open(now, settings, None), _watchlist_alert(today_rows, settings))
    trading = trading_state(
        now,
        settings,
        engine=engine,
        halted=halted,
        market_open=snapshot["market_open"],
        positions=snapshot["positions"],
        watchlist_count=listed,
    )
    stale = bool(snapshot.get("alpaca_stale"))
    return {
        "trading_environment": settings.trading_environment,
        "daily_pnl_usd": pnl,
        "daily_pnl_pct": percent,
        "daily_start_equity_usd": pnl_parts.get("start_equity_usd"),
        "daily_pnl_pct_entry_notional": pnl_parts.get("realized_pct_entry_notional"),
        "daily_realized_usd": pnl_parts.get("realized_usd"),
        "daily_unrealized_usd": pnl_parts.get("unrealized_usd"),
        "win_rate_today": win_rates["today"],
        "win_rate_5d": win_rates["last_5_days"],
        "cash_usd": snapshot["cash_usd"],
        "equity_usd": snapshot.get("equity_usd"),
        "buying_power_usd": snapshot.get("buying_power_usd"),
        "alpaca": "connected" if snapshot["alpaca_connected"] else "unavailable",
        "alpaca_stale": stale,
        "engine": engine,
        "trading": trading,
        "watchdog": _watchdog(app.state.log_dir, halted),
        "halted": halted,
        "schedule_open": session_is_open(now, settings, None),
        "max_daily_loss_pct": settings.max_daily_loss_pct,
        "daily_profit_target_pct": settings.daily_profit_target_pct,
        "max_trades_per_day": settings.max_trades_per_day,
        "max_concurrent_positions": settings.max_concurrent_positions,
        "watchlist_count": listed,
        "alert_banner": alert,
        "open_positions": list(snapshot.get("positions") or []),
        "trading_mode": settings.trading_mode,
        "engine_ops": _engine_ops_status(app),
    }


def _paper_snapshot(app: FastAPI) -> dict:
    """Paper account cash, whether Alpaca answered, the market clock, and open positions.

    The header polls every 5 seconds, so one snapshot is reused for CASH_TTL_SEC to
    stay well inside Alpaca's request limit. Missing keys or a failed call leave the
    affected fields empty and never raise.
    """
    with app.state.cash_lock:
        snapshot, fetched_at = app.state.cash
        if snapshot is not None and fetched_at and time.monotonic() - fetched_at < CASH_TTL_SEC:
            return snapshot
        snapshot = dict(_EMPTY_SNAPSHOT)
        try:
            if app.state.account is None:
                environ = _env(app)
                key = str(environ.get(PAPER_KEY) or "").strip()
                secret = str(environ.get(PAPER_SECRET) or "").strip()
                if not key or not secret:
                    app.state.cash = (snapshot, time.monotonic())
                    return snapshot
                from alpaca.trading.client import TradingClient

                app.state.account = TradingClient(api_key=key, secret_key=secret, paper=True)
            client = app.state.account
            account = client.get_account()
            snapshot["cash_usd"] = float(getattr(account, "cash", 0) or 0)
            equity = getattr(account, "equity", None)
            buying = getattr(account, "buying_power", None)
            if equity is not None:
                snapshot["equity_usd"] = float(equity)
            if buying is not None:
                snapshot["buying_power_usd"] = float(buying)
            snapshot["alpaca_connected"] = True
            try:
                snapshot["market_open"] = bool(client.get_clock().is_open)
            except Exception:
                snapshot["market_open"] = None
            try:
                snapshot["positions"] = [
                    {
                        "symbol": str(position.symbol),
                        "side": str(getattr(position.side, "value", position.side)),
                        "qty": abs(float(position.qty)),
                    }
                    for position in client.get_all_positions()
                ]
            except Exception:
                snapshot["positions"] = None
        except Exception:
            prior, prior_at = app.state.cash
            if (
                isinstance(prior, dict)
                and prior.get("alpaca_connected")
                and prior_at
                and time.monotonic() - float(prior_at) < 120.0
            ):
                stale = dict(prior)
                stale["alpaca_stale"] = True
                return stale
            snapshot = dict(_EMPTY_SNAPSHOT)
            app.state.cash = (snapshot, time.monotonic())
            return snapshot
        snapshot.pop("alpaca_stale", None)
        app.state.cash = (snapshot, time.monotonic())
        return snapshot


def _systemd_main_pid(unit: str = ENGINE_UNIT) -> int | None:
    try:
        result = subprocess.run(
            ["systemctl", "show", unit, "-p", "MainPID", "--value"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        raw = (result.stdout or "").strip()
        pid = int(raw) if raw.isdigit() else 0
        return pid if pid > 0 else None
    except Exception:
        return None


def _systemd_state(unit: str = ENGINE_UNIT) -> str:
    try:
        result = subprocess.run(
            ["systemctl", "is-active", unit],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except Exception:
        return "unavailable"
    return "up" if result.stdout.strip() == "active" else "down"


def _engine_state(app: FastAPI) -> str:
    try:
        state = str(app.state.engine_probe())
    except Exception:
        return "unavailable"
    return state if state in ("up", "down") else "unavailable"


def _dashboard_alert(engine: str, schedule_open: bool, watchlist_alert: dict | None) -> dict | None:
    if engine == "down":
        msg = (
            "URGENT: Trading engine is DOWN"
            + (" during market hours" if schedule_open else "")
            + " — no new entries, trailing stops, or 15:55 flatten until it is running again."
        )
        return {"level": "error", "message": msg}
    return watchlist_alert


def _watchlist_alert(rows: list[dict], settings: Settings | None = None) -> dict | None:
    if not rows:
        if settings is not None:
            manual_syms = [str(s).upper() for s in (settings.manual_profile.watchlist_symbols or []) if str(s).strip()]
            if manual_syms and not manual_mode(settings):
                preview = ", ".join(manual_syms[:8])
                extra = f" (+{len(manual_syms) - 8} more)" if len(manual_syms) > 8 else ""
                return {
                    "level": "error",
                    "message": (
                        "Active mode is Automatic and today's optimizer watchlist is empty. "
                        f"Manual symbols are saved ({preview}{extra}) but the engine ignores them until "
                        "you set Active mode to Manual on DNA and parameters, click Save settings, "
                        "then Restart engine."
                    ),
                }
        return {
            "level": "error",
            "message": "No stocks on today's watchlist — the engine has nothing to trade.",
        }
    carried = []
    for row in rows:
        raw = row.get("selection_reason_json")
        if not raw:
            continue
        try:
            payload = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            continue
        if payload.get("carried_forward"):
            carried.append(
                f"{row.get('symbol')} from {payload.get('carried_forward_from')} "
                f"({payload.get('carried_forward_age_days', '?')}d old)"
            )
    if carried:
        return {
            "level": "warning",
            "message": "Watchlist carried forward: " + "; ".join(carried),
        }
    return None


def _watchlist_count(db_path: Path, day: date) -> int:
    if not db_path.exists():
        return 0
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT COUNT(*) AS n FROM daily_watchlist WHERE date = ?", (day.isoformat(),)).fetchone()
    finally:
        conn.close()
    return int(row["n"])


def trading_state(
    now: datetime,
    settings: Settings,
    *,
    engine: str,
    halted: bool,
    market_open: bool | None,
    positions: list[dict] | None,
    watchlist_count: int,
) -> dict:
    """One plain status for the header, and whether the engine can place orders right now."""
    local = now.astimezone(ZoneInfo(settings.trading_hours.timezone))
    start_hour, start_minute = (int(part) for part in settings.trading_hours.start.split(":"))
    opened = local.replace(hour=start_hour, minute=start_minute, second=0, microsecond=0)
    closing = local.replace(hour=LIQUIDATE_AT.hour, minute=LIQUIDATE_AT.minute, second=0, microsecond=0)
    in_window = bool(market_open) and local.weekday() < 5 and opened <= local < closing

    def state(name: str, can: bool, detail: str) -> dict:
        return {"state": name, "can_place_orders": can, "in_window": in_window, "detail": detail}

    if engine != "up":
        return state("Engine down", False, "The trading engine is not running, so it cannot place orders.")
    if halted:
        return state(
            "Halted",
            False,
            "Emergency stop is on (no new entries). Click Resume trading in the header when you are ready.",
        )
    if market_open is None:
        return state("Unknown", False, "Alpaca did not answer, so the market clock is unknown.")
    if not market_open:
        return state("Market closed", False, "Outside the trading window. No orders until the next open.")
    if positions:
        held = ", ".join(f"{row['symbol']} {row['side']} {row['qty']:g}" for row in positions)
        return state("Trading", True, f"In a position: {held}. The engine manages the stop and closes by 15:55 New York.")
    if not in_window:
        return state("Closing out", False, "After 15:55 New York. Positions are closed and no new entries are placed.")
    if watchlist_count == 0:
        return state("No watchlist", False, "No stocks are saved for today, so the engine has nothing to trade.")
    return state("Flat", True, "Inside the trading window with no open position. The engine enters when the rules pass.")


def _dashboard_password(app: FastAPI) -> str:
    return str(_env(app).get("DASHBOARD_PASSWORD") or "")


def _session_token(app: FastAPI) -> str:
    secret = _dashboard_password(app).encode()
    if not secret:
        return ""
    return hmac.new(secret, SESSION_SALT, hashlib.sha256).hexdigest()


def _session_valid(app: FastAPI, token: str | None) -> bool:
    if not token:
        return False
    expected = _session_token(app)
    if expected and secrets.compare_digest(token, expected):
        return True
    return token in app.state.sessions


def _live_keys_present(environ: dict) -> bool:
    return bool(str(environ.get(LIVE_KEY) or "").strip()) and bool(str(environ.get(LIVE_SECRET) or "").strip())


def _require_automatic_trading(app: FastAPI, label: str = "This action") -> None:
    settings = load_settings(app.state.settings_path)
    if settings.trading_mode == "manual":
        raise HTTPException(status_code=400, detail=f"{label} is disabled while manual mode is on")


def _manual_watchlist_rows(settings: Settings) -> list[dict]:
    return [
        {"symbol": symbol, "similarity_score": None, "manual": True}
        for symbol in resolve_watchlist_symbols(settings)
    ]


def _live_monitor_payload(app: FastAPI) -> dict:
    """Build live-monitor JSON; short TTL cache so 2s UI polls do not stack Alpaca work on one worker."""
    now = time.monotonic()
    cached = getattr(app.state, "live_monitor_cache", None)
    if isinstance(cached, tuple) and len(cached) == 2:
        payload, at = cached
        if isinstance(payload, dict) and (now - float(at)) < LIVE_MONITOR_CACHE_TTL_SEC:
            return payload

    settings = load_settings(app.state.settings_path)
    tz = ZoneInfo(settings.trading_hours.timezone)
    today = datetime.now(tz).date()
    day = today.isoformat()
    from live_trader.live_positions import fetch_open_positions
    from live_trader.monitor_snapshot import (
        build_dashboard_live_monitor,
        load_monitor_state,
        merge_monitor_symbol_lists,
        partition_monitor_symbols,
    )

    if manual_mode(settings):
        symbols = resolve_watchlist_symbols(settings)
    else:
        symbols = [row["symbol"] for row in _watchlist(app.state.db_path, day)]
    payload = load_monitor_state(app.state.db_path, symbols)
    payload["day"] = day
    payload["watchlist"] = symbols
    payload["watchlist_max"] = settings.max_daily_stocks
    payload["trading_mode"] = settings.trading_mode
    engine_cards = list(payload.get("symbols") or [])
    stale = not payload.get("feed_ok") or len(engine_cards) < len(symbols)
    if symbols and stale:
        environ = _env(app)
        broker = app.state.broker
        if broker is None:
            try:
                from live_trader.engine import connect_broker

                broker, _, _ = connect_broker(settings, environ)
                app.state.broker = broker
            except Exception:
                broker = None
        fb = build_dashboard_live_monitor(
            settings,
            environ,
            app.state.db_path,
            today,
            symbols,
            client=broker,
        )
        fb_cards = list(fb.get("symbols") or [])
        merged = merge_monitor_symbol_lists(engine_cards, fb_cards, symbols)
        if merged:
            payload["symbols"] = merged
            payload["feed_ok"] = len(merged) >= len(symbols)
            payload["newest_at"] = fb.get("newest_at") or payload.get("newest_at")
            if len(fb_cards) == len(symbols):
                payload["source"] = "dashboard"
                payload["message"] = fb.get("message")
            elif engine_cards and fb_cards:
                payload["source"] = "mixed"
                payload["message"] = (
                    "Engine snapshots warming up; quote-based levels shown for any missing symbols."
                )
            else:
                payload["source"] = "engine" if payload.get("feed_ok") and engine_cards else "dashboard"
                payload["message"] = payload.get("message") or fb.get("message")
    else:
        payload["source"] = "engine" if payload.get("feed_ok") else "none"
    parts = partition_monitor_symbols(
        payload.get("symbols") or [],
        symbols,
        settings.max_daily_stocks,
    )
    payload.update(parts)
    payload["carried_cards"] = []
    payload["watchlist_count"] = len(symbols)
    try:
        environ = _env(app)
        broker = app.state.broker
        if broker is None:
            from live_trader.engine import connect_broker

            broker, _, _ = connect_broker(settings, environ)
            app.state.broker = broker
        open_positions = fetch_open_positions(broker, app.state.db_path, settings)
        payload["open_positions"] = open_positions
        from live_trader.monitor_broker_overlay import sync_monitor_cards_with_broker

        sync_monitor_cards_with_broker(payload, open_positions)
    except Exception:
        payload["open_positions"] = []
    _dashboard_reconcile_open_trades(app)
    payload["engine_ops"] = _engine_ops_status(app)
    app.state.live_monitor_cache = (payload, now)
    return payload


def _trades_today_payload(app: FastAPI) -> dict:
    settings = load_settings(app.state.settings_path)
    day = datetime.now(ZoneInfo(settings.trading_hours.timezone)).date().isoformat()
    now = time.monotonic()
    cached = getattr(app.state, "trades_today_cache", None)
    if isinstance(cached, tuple) and len(cached) == 3:
        payload, cached_day, at = cached
        if cached_day == day and isinstance(payload, dict) and (now - float(at)) < TRADES_TODAY_CACHE_TTL_SEC:
            return payload
    _dashboard_reconcile_open_trades(app)
    open_rows = _broker_open_trade_rows(app, settings, day)
    db_open = _enrich_open_trades(app, _open_trades(app.state.db_path))
    open_rows = _merge_open_trade_rows(open_rows, db_open)
    payload = {
        "day": day,
        "rows": _session_trades(app.state.db_path, day),
        "open_rows": open_rows,
    }
    app.state.trades_today_cache = (payload, day, now)
    return payload


def _mirror_profile_edits(proposed: Settings, body: dict) -> Settings:
    """When the dashboard edits one profile bucket, keep the other profile untouched in YAML."""
    if not isinstance(body, dict):
        return proposed
    editing = body.get("editing_profile")
    if editing not in {"automatic", "manual"}:
        return proposed
    profile_key = f"{editing}_profile"
    incoming = body.get(profile_key)
    if isinstance(incoming, dict):
        data = proposed.model_dump()
        data[profile_key] = incoming
        return Settings.model_validate(data)
    return proposed


def _merge_settings(current: Settings, patch: dict) -> Settings:
    data = current.model_dump()
    for key, value in patch.items():
        if key not in data:
            raise HTTPException(status_code=422, detail=f"unknown setting: {key}")
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            merged = dict(data[key])
            merged.update(value)
            data[key] = merged
        else:
            data[key] = value
    try:
        return Settings.model_validate(data)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=json.loads(exc.json())) from exc


def _restart_engine(previous_pid: int | None = None) -> dict[str, object]:
    return _systemd_restart(ENGINE_UNIT, previous_pid=previous_pid)


def _invoke_engine_restart(app: FastAPI, *, previous_pid: int | None = None) -> dict[str, object]:
    restarter = app.state.restarter
    try:
        outcome = restarter(previous_pid=previous_pid)
    except TypeError:
        try:
            outcome = restarter()
        except Exception as exc:
            return {"ok": False, "error": type(exc).__name__}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__}
    if outcome is None:
        return {"ok": True}
    if isinstance(outcome, dict):
        return outcome
    return {"ok": bool(outcome)}


def _clear_stale_engine_lock(lock_path: Path) -> None:
    """Remove a stale lock file when the recorded PID is not a live engine process."""
    if not lock_path.exists():
        return
    try:
        raw = lock_path.read_text(encoding="utf-8").strip().splitlines()[0]
        pid = int(raw)
    except (OSError, ValueError, IndexError):
        return
    try:
        import os

        os.kill(pid, 0)
    except OSError:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def _systemd_restart(unit: str, *, timeout: float = 45.0, previous_pid: int | None = None) -> dict[str, object]:
    lock_path = Path(DEFAULT_DB_PATH).parent / "engine.lock"
    _clear_stale_engine_lock(lock_path)
    try:
        result = subprocess.run(
            ["systemctl", "restart", unit],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__}
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        if not detail:
            detail = f"systemctl exit {result.returncode}"
        return {"ok": False, "error": detail}
    deadline = time.monotonic() + 25.0
    new_pid: int | None = None
    while time.monotonic() < deadline:
        candidate = _systemd_main_pid(unit)
        if candidate and candidate != previous_pid:
            new_pid = candidate
            break
        time.sleep(0.4)
    new_pid = new_pid or _systemd_main_pid(unit)
    return {"ok": True, "new_pid": new_pid}


def _start_job(app: FastAPI, kind: str, fn) -> str:
    job_id = uuid.uuid4().hex[:12]
    now = time.time()
    job = {
        "id": job_id,
        "kind": kind,
        "state": "running",
        "error": None,
        "result": None,
        "started_at": now,
        "heartbeat_at": now,
        "progress": {"phase": kind, "symbol": "", "day": "", "finished": 0, "total": 0},
    }
    with app.state.job_lock:
        app.state.jobs[job_id] = job

    def run() -> None:
        app.state.current_job = job
        try:
            job["result"] = fn()
            job["state"] = "done"
            job["heartbeat_at"] = time.time()
        except Exception as exc:
            job["state"] = "failed"
            job["error"] = _public_error(exc)
            job["heartbeat_at"] = time.time()
        finally:
            if getattr(app.state, "current_job", None) is job:
                app.state.current_job = None

    threading.Thread(target=run, name=f"job-{kind}", daemon=True).start()
    return job_id


def _note_progress(app: FastAPI, **fields) -> None:
    job = getattr(app.state, "current_job", None)
    if job is None:
        return
    with app.state.job_lock:
        job["heartbeat_at"] = time.time()
        progress = dict(job.get("progress") or {})
        progress.update(fields)
        job["progress"] = progress


def _job_view(job: dict) -> dict:
    now = time.time()
    started = float(job.get("started_at") or now)
    heartbeat = float(job.get("heartbeat_at") or started)
    state = job["state"]
    stall_limit = OPTIMIZER_STALL_SEC
    progress = job.get("progress") or {}
    if str(progress.get("phase") or "") == "quotes":
        stall_limit = OPTIMIZER_QUOTES_STALL_SEC
    if state == "running" and now - heartbeat > stall_limit:
        state = "stalled"
    return {
        "id": job["id"],
        "kind": job["kind"],
        "state": state,
        "error": job["error"],
        "result": job["result"],
        "elapsed_sec": round(now - started, 1),
        "progress": dict(job.get("progress") or {}),
    }


def _job(app: FastAPI, job_id: str) -> dict:
    with app.state.job_lock:
        job = app.state.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job was not found")
    return _job_view(job)


def _run_dna(settings_path: Path) -> dict:
    from data_engine.dna_calibrator import calibrate

    settings = load_settings(settings_path)
    if manual_mode(settings):
        from config.mode_profiles import log_manual_skip

        log_manual_skip("optimizer", log_dir=None, entry="dna_calibrate_job")
        raise RuntimeError("skipped: manual mode")
    result = calibrate(settings_path)
    return {"symbols": list(result.profile.calibrated_from_symbols)}


def _market_engine(app: FastAPI, cache: Path):
    from data_engine.downloader import DataDownloader

    return DataDownloader(
        cache_dir=cache,
        settings_path=app.state.settings_path,
        log_dir=app.state.log_dir,
    )


def _run_pick(app: FastAPI) -> dict:
    from data_engine.screener import load_liquid_universe, make_screener_client, pick_stocks

    settings = load_settings(app.state.settings_path)
    if manual_mode(settings):
        from config.mode_profiles import log_manual_skip

        log_manual_skip("optimizer", log_dir=app.state.log_dir, entry="dna_pick_job")
        return {"rows": [], "selected": []}
    cache = _first_cache(app.state.cache_dirs)
    engine = _market_engine(app, cache)
    rows = pick_stocks(
        settings,
        cache,
        universe_loader=lambda: load_liquid_universe(engine.trading_client, make_screener_client(engine)),
        downloader=engine,
        db_path=app.state.db_path,
        on_progress=lambda **fields: _note_progress(app, phase="pick", **fields),
    )
    app.state.pick_rows = rows
    return {"rows": rows, "selected": [row["symbol"] for row in rows if row.get("selected")]}


def _run_optimizer(app: FastAPI) -> dict:
    from optimizer.daily_trainer import annotate_pick_rows, ranked_symbols, run_trainer

    cache = _first_cache(app.state.cache_dirs)
    settings = load_settings(app.state.settings_path)
    _note_progress(app, phase="pick", symbol="", day="", finished=0, total=0)
    rows = _run_pick(app)["rows"]
    order = ranked_symbols(rows)
    ranked = len(order)

    quote_slots = ranked * max(1, int(settings.simulation_days_per_stock))

    def on_trainer(**fields) -> None:
        phase = str(fields.pop("phase", "walk") or "walk")
        if phase == "walk" and "total" not in fields:
            fields["total"] = ranked
        if phase == "quotes" and "total" not in fields:
            fields["total"] = quote_slots
        _note_progress(app, phase=phase, **fields)

    _note_progress(app, phase="quotes", symbol="", day="", finished=0, total=quote_slots)
    result = run_trainer(
        debug=False,
        symbols=order,
        settings_path=app.state.settings_path,
        cache_dir=cache,
        db_path=app.state.db_path,
        log_dir=app.state.log_dir,
        on_progress=on_trainer,
    )
    annotate_pick_rows(
        rows,
        result.walk,
        list(result.symbols),
        settings.max_daily_stocks,
        float(settings.min_traded_pnl_pct),
    )
    app.state.pick_rows = rows
    return {"symbols": list(result.symbols), "watchlist_date": result.watchlist_date, "walk": result.walk}


def _run_manual_replay_job(
    app: FastAPI,
    *,
    replay_days: int | None,
    draft_profile: dict | None,
    replay_dynamic_stop_mode: str | None = None,
) -> dict:
    from config.config_manager import finalize_settings
    from optimizer.manual_replay import run_manual_replay, symbols_and_params_from_settings

    settings = load_settings(app.state.settings_path)
    if not manual_mode(settings):
        raise RuntimeError("manual replay requires manual mode")
    source = "saved"
    if draft_profile and isinstance(draft_profile, dict):
        merged = settings.model_dump()
        merged["manual_profile"] = {**merged.get("manual_profile", {}), **draft_profile}
        settings = finalize_settings(Settings.model_validate(merged))
        source = "unsaved_form"
    symbols, overrides = symbols_and_params_from_settings(settings)
    overrides = dict(overrides or {})
    if draft_profile:
        sym_params = draft_profile.get("symbol_trade_params") or {}
        if isinstance(sym_params, dict):
            for key, val in sym_params.items():
                if isinstance(val, dict):
                    overrides[str(key).upper()] = dict(val)
    if replay_dynamic_stop_mode:
        for sym in symbols:
            key = str(sym).upper()
            overrides.setdefault(key, {})
            overrides[key]["dynamic_stop_mode"] = replay_dynamic_stop_mode
    days = replay_days if replay_days is not None else int(settings.manual_profile.simulation_days_per_stock or 10)
    cache = _first_cache(app.state.cache_dirs)
    day_count = int(replay_days if replay_days is not None else settings.manual_profile.simulation_days_per_stock or 10)
    symbol_count = len(symbols)

    def on_replay(**fields) -> None:
        phase = fields.get("phase") or "manual_replay"
        if "total" not in fields:
            if phase == "download" and symbol_count:
                fields = {**fields, "total": symbol_count * max(1, day_count)}
            elif symbol_count:
                fields = {**fields, "total": symbol_count}
        fields.setdefault("phase", "manual_replay")
        _note_progress(app, **fields)

    result = run_manual_replay(
        settings,
        symbols=symbols,
        replay_days=days,
        cache_dir=cache,
        log_dir=app.state.log_dir,
        params_overrides=overrides,
        source_label=source,
        on_progress=on_replay,
    )
    app.state.manual_replay = {"rows": result["rows"], "meta": result}
    return result


def _run_learning(app: FastAPI, day: date) -> dict:
    from learning_engine.calibrator import run_calibration
    from learning_engine.post_mortem import write_postmortem

    settings = load_settings(app.state.settings_path)
    now = datetime.now(ZoneInfo(settings.trading_hours.timezone))
    conn = connect(app.state.db_path)
    try:
        cache = _first_cache(app.state.cache_dirs)
        result = run_calibration(
            now=now,
            conn=conn,
            settings=settings,
            cache_dir=cache,
            settings_path=app.state.settings_path,
            force=True,
        )
        comparisons = [] if result is None else list(result.get("comparisons") or [])
        journal_id = write_postmortem(
            day=day,
            conn=conn,
            settings=load_settings(app.state.settings_path),
            comparisons=comparisons,
            settings_path=app.state.settings_path,
            api_key="",
            log_dir=app.state.log_dir,
        )
    finally:
        conn.close()
    return {"journal_id": journal_id, "physics_updated": bool(result and result.get("physics_updated"))}


def _apply_lesson(app: FastAPI, journal_id: int) -> dict:
    from learning_engine.post_mortem import apply_bound_suggestions

    conn = connect(app.state.db_path)
    try:
        row = conn.execute("SELECT * FROM learning_journal WHERE id = ?", (journal_id,)).fetchone()
        if row is None:
            raise KeyError(journal_id)
        payload = json.loads(row["parameter_adjustments_json"] or "{}")
        suggestions = list(payload.get("suggestions") or [])
        settings = load_settings(app.state.settings_path)
        updated = apply_bound_suggestions(settings, suggestions)
        save_settings(updated, app.state.settings_path, source="dashboard", actor="apply_lesson")
        payload["approval"] = "applied"
        conn.execute(
            "UPDATE learning_journal SET applied_automatically = 1, parameter_adjustments_json = ? WHERE id = ?",
            (json.dumps(payload, sort_keys=True), journal_id),
        )
    finally:
        conn.close()
    return {"ok": True, "journal_id": journal_id}


def _resolve_trading_client(app: FastAPI):
    """Alpaca trading client for flatten/reconcile; works even when app.state.broker is unset."""
    broker = app.state.broker
    if broker is not None:
        return broker
    from live_trader.engine import connect_broker

    settings = load_settings(app.state.settings_path)
    client, _, _ = connect_broker(settings, _env(app))
    return client


_SECRET_MARKERS = ("api_key", "secret", "bearer", "password", "token")
_RESULT_FIELDS = (
    "timeframe",
    "open_buffer_mins",
    "overextension_pct",
    "min_rvol",
    "initial_stop_offset_pct",
    "trailing_step_pct",
    "stop_update_delay_sec",
    "dynamic_stop_mode",
    "tier_full_profit_pct",
    "min_stop_offset_pct",
)


def _public_error(exc: Exception) -> str:
    message = str(exc).strip().replace("\n", " ")
    lowered = message.lower()
    if not message or any(marker in lowered for marker in _SECRET_MARKERS):
        return type(exc).__name__
    if message == type(exc).__name__:
        return message
    return f"{type(exc).__name__}: {message[:240]}"


def _latest_walk_notes(db_path: Path) -> list[dict]:
    """One kept or dropped reason per symbol from the latest saved walk."""
    if not db_path.exists():
        return []
    conn = connect(db_path)
    try:
        trades = conn.execute(
            """
            SELECT symbol, params_snapshot_json
            FROM trades
            WHERE mode = 'backtest' AND exit_time IS NOT NULL
            """
        ).fetchall()
    finally:
        conn.close()
    walked = [(row, _load_json(row["params_snapshot_json"])) for row in trades]
    walked = [(row, snapshot) for row, snapshot in walked if snapshot.get("walk_rank") is not None]
    if not walked:
        return []
    latest = max(str(snapshot.get("walk_id") or "") for _row, snapshot in walked)
    notes: dict[str, dict] = {}
    for row, snapshot in walked:
        if str(snapshot.get("walk_id") or "") != latest:
            continue
        symbol = str(row["symbol"])
        rank = int(snapshot.get("walk_rank") or 0)
        current = notes.get(symbol)
        if current is not None and int(current["walk_rank"]) <= rank:
            continue
        kept = bool(snapshot.get("kept"))
        notes[symbol] = {
            "symbol": symbol,
            "walk_rank": rank,
            "selected": kept,
            "walk_note": snapshot.get("reason")
            or (
                "Kept: best day was at least 0.5% of entry notional."
                if kept
                else "Dropped: best day was under 0.5% of entry notional."
            ),
        }
    return [notes[symbol] for symbol in sorted(notes, key=lambda name: (notes[name]["walk_rank"], name))]


def _pick_rows(app: FastAPI) -> list[dict]:
    """Pick rows, with each walked name's kept or dropped reason filled from the last walk."""
    notes = {note["symbol"]: note for note in _latest_walk_notes(app.state.db_path)}
    rows = [dict(row) for row in app.state.pick_rows]
    if rows:
        for row in rows:
            note = notes.get(str(row.get("symbol") or ""))
            if note is None or row.get("walk_note"):
                continue
            row["walk_note"] = note["walk_note"]
            row["selected"] = note["selected"]
        return rows
    table = []
    for note in notes.values():
        table.append(
            {
                "symbol": note["symbol"],
                "similarity": None,
                "passed": None,
                "status": "",
                "fail_reasons": [],
                "selected": note["selected"],
                "walk_note": note["walk_note"],
            }
        )
    return table


def _optimizer_banner(app: FastAPI) -> dict:
    from optimizer.run_status import read_status

    settings = load_settings(app.state.settings_path)
    tz = ZoneInfo(settings.trading_hours.timezone)
    disk = read_status(app.state.log_dir)
    job = _latest_job(app, "optimizer")
    if disk.get("running"):
        stock = int(disk.get("stock_index") or disk.get("finished") or 0)
        stock_total = int(disk.get("stock_total") or disk.get("total") or 0)
        trial = int(disk.get("trial") or 0)
        trial_total = int(disk.get("trial_total") or settings.optimizer_trials)
        elapsed = float(disk.get("elapsed_sec") or 0)
        symbol = str(disk.get("symbol") or "")
        phase = str(disk.get("phase") or "optimizer")
        return {
            "running": True,
            "message": (
                f"Optimizer running: {phase} stock {stock}/{stock_total or '?'}, "
                f"trial {trial}/{trial_total}, elapsed {_format_elapsed(elapsed)}"
                + (f" ({symbol})" if symbol else "")
            ),
            "phase": phase,
            "symbol": symbol,
            "stock_index": stock,
            "stock_total": stock_total,
            "trial": trial,
            "trial_total": trial_total,
            "elapsed_sec": elapsed,
        }
    if job and job.get("state") in {"running", "stalled"}:
        progress = job.get("progress") or {}
        finished = int(progress.get("finished") or 0)
        total = int(progress.get("total") or 0)
        phase = str(progress.get("phase") or "optimizer")
        symbol = str(progress.get("symbol") or "")
        elapsed = float(job.get("elapsed_sec") or 0)
        return {
            "running": True,
            "message": (
                f"Optimizer running: {phase} stock {finished}/{total or '?'}, "
                f"elapsed {_format_elapsed(elapsed)}"
                + (f" ({symbol})" if symbol else "")
            ),
            "phase": phase,
            "symbol": symbol,
            "stock_index": finished,
            "stock_total": total,
            "trial": 0,
            "trial_total": int(settings.optimizer_trials),
            "elapsed_sec": elapsed,
        }
    finished_at = disk.get("finished_at")
    keepers = disk.get("keepers_count")
    if finished_at:
        moment = datetime.fromtimestamp(float(finished_at), tz=ZoneInfo("UTC")).astimezone(
            ZoneInfo("Asia/Jerusalem")
        )
        kept = int(keepers) if keepers is not None else 0
        return {
            "running": False,
            "message": (
                f"Idle, last run finished at {moment.strftime('%H:%M')} Israel, "
                f"result: {kept} stocks kept"
            ),
            "finished_at": moment.isoformat(),
            "keepers_count": kept,
        }
    return {"running": False, "message": "Idle, no optimizer run recorded yet."}


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    return f"{total // 60}m {total % 60}s"


def _optimizer_results(app: FastAPI) -> dict:
    settings = load_settings(app.state.settings_path)
    rows, summary = _optimizer_rows_with_summary(
        app.state.db_path, float(settings.min_traded_pnl_pct), settings
    )
    replay_n = summary.get("replay_day_count") if summary else None
    return {
        "job": _latest_job(app, "optimizer"),
        "banner": _optimizer_banner(app),
        "rows": rows,
        "walk_summary": summary,
        "replay_sessions": replay_n if replay_n is not None else int(settings.simulation_days_per_stock),
        "replay_setting": "simulation_days_per_stock",
        "keep_floor_pct": float(settings.min_traded_pnl_pct),
    }


def _latest_job(app: FastAPI, kind: str) -> dict | None:
    with app.state.job_lock:
        matches = [job for job in app.state.jobs.values() if job["kind"] == kind]
    if not matches:
        return None
    view = _job_view(matches[-1])
    view.pop("result", None)
    return view


def _walk_rows(chosen: list[tuple]) -> list[dict]:
    """Results in walk order, including names whose best profit missed 0.5%."""
    grouped: dict[tuple[int, str, str], dict] = {}
    order: list[tuple[int, str, str]] = []
    for row, snapshot in chosen:
        rank = int(snapshot.get("walk_rank") or 0)
        key = (rank, str(row["date"]), str(row["symbol"]))
        bucket = grouped.get(key)
        if bucket is None:
            bucket = {"rows": [], "params": snapshot}
            grouped[key] = bucket
            order.append(key)
        bucket["rows"].append(row)
    order.sort()
    table = []
    for key in order:
        bucket = grouped[key]
        dollars = 0.0
        notional = 0.0
        missing = False
        saw_pnl = False
        for row in bucket["rows"]:
            if row["pnl_usd"] is not None:
                dollars += float(row["pnl_usd"])
                saw_pnl = True
            if row["entry_price"] is None or row["qty"] is None:
                missing = True
                continue
            notional += float(row["entry_price"]) * float(row["qty"])
        percent = None if missing or notional == 0 or not saw_pnl else dollars / notional * 100.0
        params = bucket["params"] if isinstance(bucket["params"], dict) else {}
        item = {
            "date": key[1],
            "symbol": key[2],
            "pnl_usd": dollars if saw_pnl else None,
            "pnl_pct": percent,
            "kept": bool(params.get("kept")),
            "walk_rank": key[0],
            "reason": params.get("reason")
            or (
                "Kept: best day was at least 0.5% of entry notional."
                if params.get("kept")
                else "Dropped: best day was under 0.5% of entry notional."
            ),
        }
        for field in _RESULT_FIELDS:
            item[field] = params.get(field)
        item["optimizer_objective"] = params.get("optimizer_objective")
        item["trial_best_day_pct"] = params.get("trial_best_day_pct")
        table.append(item)
    return table


def _latest_walk_id(conn: sqlite3.Connection) -> str | None:
    run = conn.execute(
        "SELECT walk_id FROM optimizer_walk_run ORDER BY finished_at DESC LIMIT 1"
    ).fetchone()
    if run is not None:
        return str(run["walk_id"])
    row = conn.execute(
        """
        SELECT params_snapshot_json FROM trades
        WHERE mode = 'backtest' AND params_snapshot_json LIKE '%walk_id%'
        ORDER BY rowid DESC LIMIT 50
        """
    ).fetchall()
    ids = []
    for item in row:
        snap = _load_json(item["params_snapshot_json"])
        wid = str(snap.get("walk_id") or "")
        if wid:
            ids.append(wid)
    return max(ids) if ids else None


def _max_walk_rank(conn: sqlite3.Connection, walk_id: str) -> int:
    max_rank = 0
    rows = conn.execute(
        """
        SELECT params_snapshot_json FROM trades
        WHERE mode = 'backtest' AND params_snapshot_json LIKE ?
        """,
        (f"%{walk_id}%",),
    ).fetchall()
    for row in rows:
        snap = _load_json(row["params_snapshot_json"])
        if str(snap.get("walk_id") or "") != walk_id:
            continue
        max_rank = max(max_rank, int(snap.get("walk_rank") or 0))
    return max_rank


def _replay_days_for_backfill(settings) -> list[date]:
    from optimizer.daily_trainer import _cached_days, _resolve_cache

    day_count = max(1, int(settings.simulation_days_per_stock))
    cache = _resolve_cache(False)
    catalog = _cached_days(cache)
    all_days = sorted({day for days_for_symbol in catalog.values() for day in days_for_symbol})
    try:
        from data_engine.downloader import DataDownloader

        engine = DataDownloader(settings_path=DEFAULT_SETTINGS_PATH)
        return [session.day for session in engine.recent_sessions(day_count)]
    except (RuntimeError, OSError, ValueError):
        return all_days[-day_count:] if all_days else []


def _rows_from_optimizer_walk_day(conn: sqlite3.Connection, walk_id: str) -> list[dict]:
    rows = conn.execute(
        """
        SELECT walk_rank, symbol, session_date, pnl_pct, pnl_usd, trade_count,
               is_best_day, kept, reason, session_status, session_detail, params_json
        FROM optimizer_walk_day
        WHERE walk_id = ?
        ORDER BY walk_rank, symbol, session_date
        """,
        (walk_id,),
    ).fetchall()
    table: list[dict] = []
    for row in rows:
        params = _load_json(row["params_json"])
        item = {
            "date": str(row["session_date"]),
            "symbol": str(row["symbol"]),
            "pnl_usd": row["pnl_usd"],
            "pnl_pct": row["pnl_pct"],
            "kept": bool(row["kept"]),
            "walk_rank": int(row["walk_rank"]),
            "reason": str(row["reason"] or ""),
            "session_status": str(row["session_status"] or ""),
            "session_detail": str(row["session_detail"] or ""),
            "is_best_day": bool(row["is_best_day"]),
            "trade_count": int(row["trade_count"] or 0),
        }
        for field in _RESULT_FIELDS:
            item[field] = params.get(field)
        item["optimizer_objective"] = params.get("optimizer_objective")
        item["trial_best_day_pct"] = params.get("trial_best_day_pct")
        table.append(item)
    return table


def _optimizer_rows_with_summary(
    db_path: Path, floor_pct: float, settings
) -> tuple[list[dict], dict | None]:
    rows = _optimizer_rows(db_path, floor_pct, settings)
    if not db_path.exists():
        return rows, None
    conn = connect(db_path)
    try:
        walk_id = _latest_walk_id(conn)
        if not walk_id:
            return rows, None
        run = conn.execute(
            "SELECT * FROM optimizer_walk_run WHERE walk_id = ?", (walk_id,)
        ).fetchone()
        if run is None:
            return rows, None
        replay_days = json.loads(run["replay_days_json"] or "[]")
        snapshot = _load_json(run["settings_snapshot_json"] if "settings_snapshot_json" in run.keys() else "{}")
        stale = not snapshot.get("timeframe_options")
        return rows, {
            "walk_id": walk_id,
            "finished_at": str(run["finished_at"]),
            "symbols_ranked": int(run["symbols_ranked"]),
            "symbols_walked": int(run["symbols_walked"]),
            "trials": int(run["trials"]),
            "replay_days": replay_days,
            "replay_day_count": len(replay_days),
            "settings_snapshot": snapshot,
            "settings_snapshot_missing": stale,
        }
    finally:
        conn.close()


def _optimizer_rows(db_path: Path, floor_pct: float, settings: Settings | None = None) -> list[dict]:
    """One row per walked stock per replay session, including days with no trades."""
    from optimizer.daily_trainer import backfill_walk_day_grid_from_trades, clears_traded_pnl

    if not db_path.exists():
        return []
    conn = connect(db_path)
    try:
        walk_id = _latest_walk_id(conn)
        if walk_id:
            has_run = conn.execute(
                "SELECT 1 FROM optimizer_walk_run WHERE walk_id = ? LIMIT 1", (walk_id,)
            ).fetchone()
            if has_run is None:
                walk_id = None
        if walk_id:
            grid = conn.execute(
                "SELECT 1 FROM optimizer_walk_day WHERE walk_id = ? LIMIT 1", (walk_id,)
            ).fetchone()
            if grid is None and settings is not None:
                days = _replay_days_for_backfill(settings)
                walked = _max_walk_rank(conn, walk_id)
                if days and walked:
                    backfill_walk_day_grid_from_trades(
                        db_path,
                        walk_id,
                        days,
                        ranked_count=walked,
                        symbols_walked=walked,
                        trials=int(settings.optimizer_trials),
                        floor_pct=floor_pct,
                    )
            grid = conn.execute(
                "SELECT 1 FROM optimizer_walk_day WHERE walk_id = ? LIMIT 1", (walk_id,)
            ).fetchone()
            if grid is not None:
                stale_status = conn.execute(
                    """
                    SELECT 1 FROM optimizer_walk_day
                    WHERE walk_id = ? AND (session_status IS NULL OR session_status = '')
                    LIMIT 1
                    """,
                    (walk_id,),
                ).fetchone()
                if stale_status and settings is not None:
                    conn.close()
                    from optimizer.daily_trainer import refresh_optimizer_walk_day_grid

                    refresh_optimizer_walk_day_grid(db_path, walk_id, settings)
                    conn = connect(db_path)
                return _rows_from_optimizer_walk_day(conn, walk_id)
        watch = conn.execute(
            "SELECT optimized_params_json FROM daily_watchlist ORDER BY date DESC LIMIT 1"
        ).fetchone()
        trades = conn.execute(
            """
            SELECT date, symbol, entry_price, qty, pnl_usd, params_snapshot_json
            FROM trades
            WHERE mode = 'backtest' AND exit_time IS NOT NULL
            ORDER BY date, symbol, trade_id
            """
        ).fetchall()
    finally:
        conn.close()
    parsed = [(row, _load_json(row["params_snapshot_json"])) for row in trades]
    walked = [(row, snapshot) for row, snapshot in parsed if snapshot.get("walk_rank") is not None]
    if walked:
        latest = max(str(snapshot.get("walk_id") or "") for _row, snapshot in walked)
        chosen = [(row, snapshot) for row, snapshot in walked if str(snapshot.get("walk_id") or "") == latest]
        return _walk_rows(chosen)
    target = _load_json(watch["optimized_params_json"]) if watch is not None else None
    chosen = [(row, snapshot) for row, snapshot in parsed if target and _same_params(snapshot, target)]
    if not chosen and parsed:
        target = parsed[-1][1]
        chosen = [(row, snapshot) for row, snapshot in parsed if _same_params(snapshot, target)]
    symbol_dollars: dict[str, float] = {}
    symbol_notional: dict[str, float] = {}
    symbol_blocked: set[str] = set()
    for row, _snapshot in chosen:
        symbol = str(row["symbol"])
        if row["pnl_usd"] is None or row["entry_price"] is None or row["qty"] is None:
            symbol_blocked.add(symbol)
            continue
        symbol_dollars[symbol] = symbol_dollars.get(symbol, 0.0) + float(row["pnl_usd"])
        symbol_notional[symbol] = symbol_notional.get(symbol, 0.0) + float(row["entry_price"]) * float(row["qty"])
    cleared: set[str] = set()
    for symbol, dollars in symbol_dollars.items():
        if symbol in symbol_blocked:
            continue
        notional = symbol_notional.get(symbol, 0.0)
        percent = None if notional == 0 else dollars / notional * 100.0
        if clears_traded_pnl(percent, floor_pct):
            cleared.add(symbol)
    grouped: dict[tuple[str, str], dict] = {}
    order: list[tuple[str, str]] = []
    for row, snapshot in chosen:
        symbol = str(row["symbol"])
        if symbol not in cleared:
            continue
        key = (str(row["date"]), symbol)
        bucket = grouped.get(key)
        if bucket is None:
            bucket = {"rows": [], "params": snapshot}
            grouped[key] = bucket
            order.append(key)
        bucket["rows"].append(row)
    table = []
    for key in order:
        bucket = grouped[key]
        dollars = 0.0
        notional = 0.0
        missing = False
        saw_pnl = False
        for row in bucket["rows"]:
            if row["pnl_usd"] is not None:
                dollars += float(row["pnl_usd"])
                saw_pnl = True
            if row["entry_price"] is None or row["qty"] is None:
                missing = True
                continue
            notional += float(row["entry_price"]) * float(row["qty"])
        percent = None if missing or notional == 0 or not saw_pnl else dollars / notional * 100.0
        params = bucket["params"] if isinstance(bucket["params"], dict) else {}
        item = {
            "date": key[0],
            "symbol": key[1],
            "pnl_usd": dollars if saw_pnl else None,
            "pnl_pct": percent,
        }
        for field in _RESULT_FIELDS:
            item[field] = params.get(field)
        table.append(item)
    return table


def _load_json(raw) -> dict:
    if not raw:
        return {}
    try:
        loaded = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _same_params(left: dict, right: dict) -> bool:
    if not left or not right:
        return False
    for field in _RESULT_FIELDS:
        first = left.get(field)
        second = right.get(field)
        if isinstance(first, (int, float)) and isinstance(second, (int, float)) and not isinstance(first, bool):
            if abs(float(first) - float(second)) > 1e-9:
                return False
            continue
        if first != second:
            return False
    return True


def pnl_percent(pnl, entry, qty) -> float | None:
    """PnL as a percent of entry notional. Blank when qty or price is missing."""
    if pnl is None or entry is None or qty is None:
        return None
    notional = float(entry) * float(qty)
    if notional == 0:
        return None
    return float(pnl) / notional * 100.0


def _fetch_closed_trades_by_exit_days(db_path: Path, day_prefixes: list[str]) -> list[dict]:
    if not db_path.exists() or not day_prefixes:
        return []
    unique = sorted({str(d)[:10] for d in day_prefixes})
    placeholders = ",".join("?" * len(unique))
    conn = connect(db_path)
    try:
        rows = conn.execute(
            f"""
            SELECT trade_id, symbol, qty, entry_time, entry_sizing_equity,
                   params_snapshot_json, pnl_usd, exit_time
            FROM trades
            WHERE mode IN ('paper', 'live')
              AND exit_time IS NOT NULL
              AND substr(exit_time, 1, 10) IN ({placeholders})
            """,
            unique,
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


def _win_rate_summary(db_path: Path, today: date) -> dict[str, dict]:
    from live_trader.trade_phantoms import filter_phantom_session_trades, summarize_win_rate

    today_s = today.isoformat()
    prefixes = [(today - timedelta(days=offset)).isoformat() for offset in range(5)]
    rows = _fetch_closed_trades_by_exit_days(db_path, prefixes)
    filtered = filter_phantom_session_trades(rows)
    today_rows = [row for row in filtered if str(row.get("exit_time") or "")[:10] == today_s]
    return {
        "today": summarize_win_rate(today_rows),
        "last_5_days": summarize_win_rate(filtered),
    }


def _daily_pnl(db_path: Path, day: date, app: FastAPI | None = None) -> tuple[float, float | None, dict]:
    """Realized on NY exit date plus open unrealized from Alpaca."""
    realized_usd, entry_notional_pct = _realized_pnl_exit_day(db_path, day)
    unrealized_usd = _unrealized_pnl_alpaca(app) if app is not None else 0.0
    total = realized_usd + unrealized_usd
    parts: dict = {
        "realized_usd": realized_usd,
        "unrealized_usd": unrealized_usd,
        "realized_pct_entry_notional": entry_notional_pct,
        "start_equity_usd": None,
    }
    equity_now: float | None = None
    if app is not None:
        snap = _paper_snapshot(app)
        raw = snap.get("equity_usd")
        if raw is not None:
            try:
                equity_now = float(raw)
            except (TypeError, ValueError):
                equity_now = None
    if equity_now is not None and equity_now > 0:
        start_equity = equity_now - total
        parts["start_equity_usd"] = start_equity if start_equity > 0 else None
        if start_equity and start_equity > 0:
            return total, total / start_equity * 100.0, parts
    return total, None, parts


def _realized_pnl_exit_day(db_path: Path, day: date) -> tuple[float, float | None]:
    if not db_path.exists():
        return 0.0, None
    prefix = day.isoformat()
    conn = connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT pnl_usd, entry_price, qty, exit_time, date, symbol, exit_reason
            FROM trades
            WHERE mode IN ('paper', 'live')
              AND exit_time IS NOT NULL
              AND substr(exit_time, 1, 10) = ?
            ORDER BY exit_time DESC
            """,
            (prefix,),
        ).fetchall()
    finally:
        conn.close()
    dollars = 0.0
    notional = 0.0
    missing = False
    for row in rows:
        if row["pnl_usd"] is not None:
            dollars += float(row["pnl_usd"])
        if row["entry_price"] is None or row["qty"] is None:
            missing = True
            continue
        notional += float(row["entry_price"]) * float(row["qty"])
    if missing or notional == 0:
        return dollars, None
    return dollars, dollars / notional * 100.0


def _unrealized_pnl_alpaca(app: FastAPI) -> float:
    try:
        snapshot = _paper_snapshot(app)
        if not snapshot.get("alpaca_connected"):
            return 0.0
        settings = load_settings(app.state.settings_path)
        from live_trader.live_positions import fetch_open_positions

        broker = app.state.account
        if broker is None:
            return 0.0
        rows = fetch_open_positions(broker, app.state.db_path, settings)
        return sum(float(row.get("unrealized_pl_usd") or 0.0) for row in rows)
    except Exception:
        return 0.0


def _watchdog(log_dir: Path, halted: bool) -> str:
    if halted:
        return "halted"
    errors = log_dir / "errors_and_alerts.log"
    text = errors.read_text(encoding="utf-8", errors="replace") if errors.exists() else ""
    if any("[WATCHDOG_STALL]" in line for line in text.splitlines()[-40:]):
        return "stalled"
    return "ok"


def _watchlist(db_path: Path, day: str | None) -> list[dict]:
    if not db_path.exists():
        return []
    conn = connect(db_path)
    try:
        chosen = day
        if chosen is None:
            row = conn.execute("SELECT date FROM daily_watchlist ORDER BY date DESC LIMIT 1").fetchone()
            chosen = None if row is None else row["date"]
        if chosen is None:
            return []
        rows = conn.execute(
            """
            SELECT date, symbol, similarity_score, backtest_score, ai_verdict, allocated_capital, selection_reason_json
            FROM daily_watchlist
            WHERE date = ?
            ORDER BY similarity_score DESC
            """,
            (chosen,),
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


def _trades(db_path: Path, mode: str | None, day: str | None) -> list[dict]:
    if not db_path.exists():
        return []
    conn = connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT trade_id, mode, date, symbol, side, entry_time, entry_price, exit_time, exit_price,
                   qty, pnl_usd, pnl_pct, exit_reason, params_snapshot_json
            FROM trades
            WHERE (? IS NULL OR mode = ?) AND (? IS NULL OR date = ?)
            ORDER BY COALESCE(entry_time, date) DESC
            LIMIT 200
            """,
            (mode, mode, day, day),
        ).fetchall()
    finally:
        conn.close()
    loaded = []
    for row in rows:
        item = dict(row)
        item["pnl_on_notional_pct"] = pnl_percent(item.get("pnl_usd"), item.get("entry_price"), item.get("qty"))
        loaded.append(item)
    return loaded


def _dashboard_reconcile_open_trades(app: FastAPI, *, force: bool = False) -> None:
    """Alpaca truth: backfill open DB rows, close stale rows, place missing stops."""
    now = time.monotonic()
    last = float(getattr(app.state, "dashboard_reconcile_last_at", 0.0) or 0.0)
    lock = getattr(app.state, "dashboard_reconcile_lock", None)
    if not force and (now - last) < DASHBOARD_RECONCILE_MIN_SEC:
        return
    if lock is not None and not lock.acquire(blocking=False):
        return
    try:
        if lock is not None:
            app.state.dashboard_reconcile_last_at = now
        _dashboard_reconcile_open_trades_impl(app)
    finally:
        if lock is not None:
            lock.release()


def _dashboard_reconcile_open_trades_impl(app: FastAPI) -> None:
    """Drop superseded reconcile rows only — entry/exit adopt runs in the live engine."""
    try:
        from live_trader.trade_phantoms import collapse_phantom_reconcile_trades

        collapse_phantom_reconcile_trades(
            app.state.db_path,
            log_dir=getattr(app.state, "log_dir", None),
        )
    except Exception:
        pass


def _enrich_open_trades(app: FastAPI, rows: list[dict]) -> list[dict]:
    if not rows:
        return rows
    try:
        settings = load_settings(app.state.settings_path)
        from live_trader.live_positions import fetch_open_positions

        broker = app.state.broker
        if broker is None:
            from live_trader.engine import connect_broker

            broker, _, _ = connect_broker(settings, _env(app))
        live = {item["symbol"]: item for item in fetch_open_positions(broker, app.state.db_path, settings)}
    except Exception:
        live = {}
    enriched = []
    for row in rows:
        item = dict(row)
        sym = str(item.get("symbol", "")).upper()
        if sym not in live:
            continue
        pos = live[sym]
        if pos.get("qty") is not None:
            item["qty"] = pos.get("qty")
        if pos.get("entry_price") is not None:
            item["entry_price"] = pos.get("entry_price")
        item["entry_amount_usd"] = _fill_amount(item.get("qty"), item.get("entry_price"))
        item["last_price"] = pos.get("last_price")
        item["unrealized_pl_usd"] = pos.get("unrealized_pl_usd")
        item["unrealized_pl_pct"] = pos.get("unrealized_pl_pct")
        item["engine_stop_level"] = pos.get("engine_stop_level")
        if pos.get("stop_price") is not None:
            item["stop_price"] = pos.get("stop_price")
        item["stop_order_active"] = pos.get("stop_order_active")
        item["stop_order_id"] = pos.get("stop_order_id")
        item["stop_order_status"] = pos.get("stop_order_status")
        if item.get("stop_order_active") and item.get("stop_price"):
            oid = str(item.get("stop_order_id") or "")
            suffix = oid[-8:] if len(oid) >= 8 else (oid or "—")
            st = item.get("stop_order_status") or "accepted"
            item["stop_display"] = f"Stop at broker: ${float(item['stop_price']):.2f} ({suffix}, {st})"
        item["entry_pct_of_equity"] = _entry_pct_of_equity(item)
        enriched.append(item)
    return enriched


def _engine_ops_status(app: FastAPI) -> dict:
    from live_trader.engine_status import read_engine_status

    path = Path(app.state.db_path).parent / "engine_status.json"
    raw = read_engine_status(path)
    return {
        "last_flatten": raw.get("last_flatten"),
        "settings_reload": raw.get("settings_reload"),
        "updated_at": raw.get("updated_at"),
        "engine_boot": raw.get("engine_boot"),
    }


def _broker_open_trade_rows(app: FastAPI, settings, day: str) -> list[dict]:
    """Open positions from Alpaca (source of truth for the Trades panel)."""
    try:
        from live_trader.live_positions import fetch_open_positions

        broker = app.state.broker
        if broker is None:
            from live_trader.engine import connect_broker

            broker, _, _ = connect_broker(settings, _env(app))
        positions = fetch_open_positions(broker, app.state.db_path, settings)
    except Exception:
        return []
    rows: list[dict] = []
    for pos in positions:
        sym = str(pos.get("symbol", "")).upper()
        if not sym:
            continue
        rows.append(
            {
                "trade_id": pos.get("trade_id") or f"broker-{sym}",
                "mode": settings.trading_environment,
                "date": pos.get("trade_date") or day,
                "symbol": sym,
                "side": pos.get("side"),
                "entry_time": pos.get("opened_at"),
                "entry_price": pos.get("entry_price"),
                "qty": pos.get("qty"),
                "stop_price": pos.get("stop_price"),
                "last_price": pos.get("last_price"),
                "unrealized_pl_usd": pos.get("unrealized_pl_usd"),
                "unrealized_pl_pct": pos.get("unrealized_pl_pct"),
                "stop_order_active": pos.get("stop_order_active"),
                "stop_order_id": pos.get("stop_order_id"),
                "stop_order_status": pos.get("stop_order_status"),
                "broker_sourced": True,
            }
        )
    return rows


def _merge_open_trade_rows(broker_rows: list[dict], db_rows: list[dict]) -> list[dict]:
    by_sym = {str(r.get("symbol", "")).upper(): dict(r) for r in broker_rows}
    for row in db_rows:
        sym = str(row.get("symbol", "")).upper()
        if sym in by_sym:
            broker_row = by_sym[sym]
            merged = {**row, **broker_row}
            if broker_row.get("broker_sourced"):
                merged["trade_id"] = broker_row.get("trade_id") or merged.get("trade_id")
            merged["broker_sourced"] = True
            by_sym[sym] = merged
        else:
            by_sym[sym] = row
    merged = list(by_sym.values())
    for item in merged:
        item["entry_amount_usd"] = _fill_amount(item.get("qty"), item.get("entry_price"))
        item["entry_pct_of_equity"] = _entry_pct_of_equity(item)
    return merged


def _open_trades(db_path: Path) -> list[dict]:
    """Paper/live trades still open, including positions opened on prior session dates."""
    if not db_path.exists():
        return []
    conn = connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT t.trade_id, t.mode, t.date, t.symbol, t.side, t.entry_time, t.entry_price,
                   t.exit_time, t.qty, t.entry_sizing_equity, (
                       SELECT e.stop_price FROM trade_events e
                       WHERE e.trade_id = t.trade_id AND e.stop_price IS NOT NULL
                       ORDER BY e.id DESC LIMIT 1
                   ) AS stop_price
            FROM trades t
            WHERE t.exit_time IS NULL AND t.mode IN ('paper', 'live')
            ORDER BY t.entry_time DESC
            """
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


def _session_trades(db_path: Path, day: str) -> list[dict]:
    """One session's paper and live trades with the last stop price. Backtests stay on the optimizer table."""
    if not db_path.exists():
        return []
    conn = connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT t.trade_id, t.mode, t.date, t.symbol, t.side, t.entry_time, t.entry_price,
                   t.exit_time, t.exit_price, t.qty, t.pnl_usd, t.pnl_pct, t.exit_reason,
                   t.entry_sizing_equity,
                   (
                       SELECT e.stop_price FROM trade_events e
                       WHERE e.trade_id = t.trade_id AND e.stop_price IS NOT NULL
                       ORDER BY e.id DESC LIMIT 1
                   ) AS stop_price
            FROM trades t
            WHERE t.exit_time IS NOT NULL AND t.mode IN ('paper', 'live')
              AND substr(t.exit_time, 1, 10) = ?
            ORDER BY COALESCE(t.entry_time, t.date) DESC
            """,
            (day,),
        ).fetchall()
    finally:
        conn.close()
    loaded = []
    for row in rows:
        item = dict(row)
        item["pnl_on_notional_pct"] = pnl_percent(item.get("pnl_usd"), item.get("entry_price"), item.get("qty"))
        item["entry_amount_usd"] = _fill_amount(item.get("qty"), item.get("entry_price"))
        item["exit_amount_usd"] = _fill_amount(item.get("qty"), item.get("exit_price"))
        entry_day = str(item.get("date") or "")[:10]
        exit_day = str(item.get("exit_time") or "")[:10]
        if entry_day and exit_day and entry_day != exit_day:
            item["carried_close"] = True
            item["opened_on"] = entry_day
        item["entry_pct_of_equity"] = _entry_pct_of_equity(item)
        loaded.append(item)
    from live_trader.trade_phantoms import filter_phantom_session_trades

    return filter_phantom_session_trades(loaded)


def _entry_pct_of_equity(row: dict) -> float | None:
    eq = row.get("entry_sizing_equity")
    qty, price = row.get("qty"), row.get("entry_price")
    if eq is None or float(eq) <= 0 or qty is None or price is None:
        return None
    notional = float(qty) * float(price)
    return notional / float(eq) * 100.0


def _fill_amount(qty, price) -> float | None:
    """Shares times the unrounded fill price, so the two amounts differ by the real profit."""
    if qty is None or price is None:
        return None
    return float(qty) * float(price)


def _journal(db_path: Path) -> list[dict]:
    if not db_path.exists():
        return []
    conn = connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT id, date, mode, trades_analyzed, ai_postmortem_summary, parameter_adjustments_json, applied_automatically
            FROM learning_journal
            ORDER BY id DESC
            LIMIT 50
            """
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


def _chart_data(app: FastAPI, trade_id: str, timeframe: str | None) -> dict:
    conn = connect(app.state.db_path)
    try:
        trade = conn.execute("SELECT * FROM trades WHERE trade_id = ?", (trade_id,)).fetchone()
        events = []
        if trade is not None:
            events = conn.execute(
                """
                SELECT timestamp, event_type, price, stop_price
                FROM trade_events
                WHERE trade_id = ? AND stop_price IS NOT NULL
                ORDER BY timestamp, id
                """,
                (trade_id,),
            ).fetchall()
    finally:
        conn.close()
    if trade is None:
        raise HTTPException(status_code=404, detail="trade was not found")
    snapshot = {}
    try:
        snapshot = json.loads(trade["params_snapshot_json"] or "{}")
    except json.JSONDecodeError:
        snapshot = {}
    auto = str(snapshot.get("timeframe") or "1m")
    if auto not in TIMEFRAME_MINUTES:
        auto = "1m"
    chosen = auto if timeframe in (None, "", "auto") else str(timeframe)
    if chosen not in TIMEFRAME_MINUTES:
        raise HTTPException(status_code=422, detail="unsupported timeframe")
    symbol = str(trade["symbol"])
    day = str(trade["date"])
    _ensure_trade_session_cache(app, symbol, day)
    bars_path = _find_parquet(app.state.cache_dirs, symbol, day, "bars")
    quotes_path = _find_parquet(app.state.cache_dirs, symbol, day, "quotes_1s")
    note = ""
    candles: list[dict] = []
    volume: list[dict] = []
    bid: list[dict] = []
    ask: list[dict] = []
    if bars_path is None:
        note = f"{symbol} has no cached bars, so the chart is empty."
    else:
        frame = _ohlcv(pd.read_parquet(bars_path), TIMEFRAME_MINUTES[chosen])
        for stamp, row in frame.iterrows():
            unix = _unix(stamp)
            open_ = float(row["open"])
            close = float(row["close"])
            candles.append(
                {
                    "time": unix,
                    "open": open_,
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": close,
                }
            )
            volume.append(
                {
                    "time": unix,
                    "value": float(row.get("volume") or 0.0),
                    "color": "#26a69a" if close >= open_ else "#ef5350",
                }
            )
    if quotes_path is None:
        if not note:
            note = f"{symbol} lacked quotes, so bid and ask were not drawn."
    else:
        quotes = pd.read_parquet(quotes_path)
        quotes["timestamp"] = pd.to_datetime(quotes["timestamp"], utc=True).astype("datetime64[ns, UTC]")
        quotes = quotes.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
        for row in quotes.to_dict("records"):
            unix = _unix(row["timestamp"])
            if row.get("bid") is not None:
                bid.append({"time": unix, "value": float(row["bid"])})
            if row.get("ask") is not None:
                ask.append({"time": unix, "value": float(row["ask"])})
    stops = _stepped_stops(events, [item["time"] for item in candles])
    markers = []
    if trade["entry_time"] is not None and trade["entry_price"] is not None and candles:
        markers.append(
            {
                "time": _snap([item["time"] for item in candles], trade["entry_time"]),
                "position": "belowBar",
                "color": "#15803d",
                "shape": "arrowUp",
                "text": f"Entry {float(trade['entry_price']):.2f}",
            }
        )
    if trade["exit_time"] is not None and trade["exit_price"] is not None and candles:
        markers.append(
            {
                "time": _snap([item["time"] for item in candles], trade["exit_time"]),
                "position": "aboveBar",
                "color": "#b91c1c",
                "shape": "arrowDown",
                "text": f"Exit {float(trade['exit_price']):.2f}",
            }
        )
    return {
        "trade_id": trade_id,
        "symbol": symbol,
        "mode": trade["mode"],
        "timeframe": chosen,
        "auto_timeframe": auto,
        "note": note,
        "candles": candles,
        "volume": volume,
        "bid": bid,
        "ask": ask,
        "stops": stops,
        "markers": markers,
        "open_window": {"start": _unix_or_none(trade["entry_time"]), "end": _unix_or_none(trade["exit_time"])},
    }


def _unix_or_none(value) -> int | None:
    if value in (None, ""):
        return None
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return int(stamp.timestamp())


def _ohlcv(frame: pd.DataFrame, minutes: int) -> pd.DataFrame:
    work = frame.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    work = work.dropna(subset=["timestamp", "open", "high", "low", "close"])
    work = work.sort_values("timestamp").set_index("timestamp")
    if minutes > 1:
        work = (
            work.resample(f"{minutes}min", label="left", closed="left")
            .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum"))
            .dropna(subset=["open", "high", "low", "close"])
        )
    return work


def _stepped_stops(events, candle_times: list[int]) -> list[dict]:
    points = []
    for event in events:
        if event["stop_price"] is None:
            continue
        points.append((_unix(event["timestamp"]), float(event["stop_price"])))
    points.sort(key=lambda item: item[0])
    if not points:
        return []
    if not candle_times:
        return [{"time": stamp, "value": price} for stamp, price in points]
    out = []
    index = 0
    current = None
    for stamp in candle_times:
        while index < len(points) and points[index][0] <= stamp:
            current = points[index][1]
            index += 1
        if current is not None:
            out.append({"time": stamp, "value": current})
    if not out:
        out = [{"time": stamp, "value": price} for stamp, price in points]
    return out


def _snap(times: list[int], value) -> int:
    target = _unix(value)
    return min(times, key=lambda item: abs(item - target))


def _unix(value) -> int:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return int(stamp.timestamp())


def _ensure_trade_session_cache(app: FastAPI, symbol: str, day: str) -> None:
    """Pull one symbol-day into the cache when the chart needs it and the tape is missing."""
    if _find_parquet(app.state.cache_dirs, symbol, day, "bars") and _find_parquet(
        app.state.cache_dirs, symbol, day, "quotes_1s"
    ):
        return
    factory = getattr(app.state, "chart_downloader_factory", None)
    try:
        from datetime import date as date_cls

        if factory is None:
            from data_engine.downloader import DataDownloader

            root = _first_cache(app.state.cache_dirs)
            downloader = DataDownloader(cache_dir=root, settings_path=app.state.settings_path)
        else:
            downloader = factory(app)
        downloader.ensure_symbol_day(symbol, date_cls.fromisoformat(day))
    except Exception:
        return


def _find_parquet(cache_dirs, symbol: str, day: str, kind: str) -> Path | None:
    name = f"{day}_{kind}.parquet"
    for root in cache_dirs:
        path = Path(root) / symbol / name
        if path.exists():
            return path
    return None


def _default_caches() -> list[Path]:
    from data_engine.downloader import DEFAULT_CACHE_DIR

    return [DEFAULT_CACHE_DIR, Path("/tmp/phase2_screener_cache")]


def _first_cache(cache_dirs) -> Path:
    for root in cache_dirs:
        path = Path(root)
        if path.exists():
            return path
    return Path(cache_dirs[0]) if cache_dirs else ROOT / "data_cache"


def _tail(path: Path, limit: int = 80) -> list[str]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return [_safe_line(line) for line in lines[-limit:]]


def _safe_line(line: str) -> str:
    lowered = line.lower()
    if any(token in lowered for token in SECRET_TOKENS):
        return "[redacted]"
    return line


def _git_meta() -> dict:
    branch = _git_output(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    tag = _git_output(["git", "describe", "--tags", "--exact-match", "HEAD"])
    return {"branch": branch, "tag": tag}


def _git_output(argv: list[str]) -> str:
    try:
        completed = subprocess.run(argv, cwd=ROOT, check=True, capture_output=True, text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""
    return completed.stdout.strip()


app = create_app()
