"""Weekday close: learning at 16:05 ET, then the report at 16:10 ET.

The timer starts this module. It does not place orders.
"""

from __future__ import annotations

import time as time_module
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from dotenv import dotenv_values

from config.config_manager import DEFAULT_SETTINGS_PATH, load_settings
from db.database import connect
from learning_engine.calibrator import run_calibration
from learning_engine.post_mortem import write_postmortem
from live_trader.eod_reporter import deliver_eod
from utils.logger import emit_log

ROOT = Path(__file__).resolve().parent.parent
ET = ZoneInfo("America/New_York")
REPORT_AT = time(16, 10)


def main() -> int:
    try:
        _learn()
    except Exception as exc:
        emit_log("learning", "ERROR", "session learning failed", context={"error": type(exc).__name__})
    _wait_until(REPORT_AT)
    try:
        _report()
    except Exception as exc:
        emit_log("learning", "ERROR", "session report failed", context={"error": type(exc).__name__})
        return 1
    return 0


def _learn() -> None:
    settings = load_settings()
    from config.mode_profiles import log_manual_skip, manual_mode

    if manual_mode(settings):
        log_manual_skip("learning", log_dir=ROOT / "logs", entry="session_learn")
        return
    now = datetime.now(ET)
    conn = connect()
    try:
        result = run_calibration(
            now=now,
            conn=conn,
            settings=settings,
            cache_dir=_cache_dir(),
            settings_path=DEFAULT_SETTINGS_PATH,
            force=False,
        )
        comparisons = [] if result is None else list(result.get("comparisons") or [])
        write_postmortem(
            day=now.date(),
            conn=conn,
            settings=load_settings(),
            comparisons=comparisons,
            settings_path=DEFAULT_SETTINGS_PATH,
            api_key="",
            log_dir=ROOT / "logs",
        )
    finally:
        conn.close()


def _report() -> None:
    settings = load_settings()
    now = datetime.now(ET)
    day = now.date()
    env = {key: value or "" for key, value in dotenv_values(ROOT / ".env").items()}
    conn = connect()
    try:
        trades = _chart_trades(conn, day)
        _fetch_missing(trades, day, now)
        bars, quotes = _cached_frames(trades, day)
        log_path = ROOT / "logs" / "errors_and_alerts.log"
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        deliver_eod(
            now=now,
            day=day,
            conn=conn,
            bars_by_symbol=bars,
            trades=trades,
            watchlist=[],
            log_text=log_text,
            chart_dir=ROOT / "logs" / "eod",
            smtp_config=_smtp_config(env),
            smtp_factory=_smtp_disabled,
            settings=settings,
            environ=env,
        )
    finally:
        conn.close()


def _chart_trades(conn, day) -> list[dict]:
    rows = conn.execute(
        """
        SELECT trade_id, mode, date, symbol, side, qty, entry_time, entry_price, exit_time, exit_price,
               pnl_usd, exit_reason
        FROM trades
        WHERE date = ? AND mode IN ('paper', 'live') AND exit_time IS NOT NULL
        ORDER BY symbol, trade_id
        """,
        (day.isoformat(),),
    ).fetchall()
    trades = []
    for row in rows:
        trade = dict(row)
        events = conn.execute(
            """
            SELECT timestamp, stop_price FROM trade_events
            WHERE trade_id = ? AND stop_price IS NOT NULL
            ORDER BY timestamp, id
            """,
            (trade["trade_id"],),
        ).fetchall()
        trade["stops"] = [(event["timestamp"], event["stop_price"]) for event in events]
        trades.append(trade)
    return trades


def _fetch_missing(trades: list[dict], day, now: datetime, downloader_factory=None, log_dir: Path = ROOT / "logs") -> list[str]:
    """Download the day's minute bars and 1-second quotes for traded names the cache lacks.

    Nothing else downloads the session that just closed, so without this a traded
    name has no chart in the email. A failure is logged and the report still goes out.
    """
    roots = _cache_roots()
    missing = sorted(
        {
            trade["symbol"]
            for trade in trades
            if _find(roots, trade["symbol"], day.isoformat(), "bars") is None
            or _find(roots, trade["symbol"], day.isoformat(), "quotes_1s") is None
        }
    )
    if not missing:
        return []
    try:
        if downloader_factory is None:
            from data_engine.downloader import DataDownloader

            downloader_factory = DataDownloader
        downloader = downloader_factory(log_dir=log_dir)
        sessions = [session for session in downloader.recent_sessions(1, now) if session.day == day]
        if sessions:
            downloader.ensure(missing, sessions)
    except Exception as exc:
        emit_log(
            "learning",
            "WARNING",
            "eod chart data download failed",
            context={"error": type(exc).__name__, "symbols": missing},
            log_dir=log_dir,
        )
    return missing


def _cached_frames(trades: list[dict], day) -> tuple[dict, dict]:
    bars: dict = {}
    quotes: dict = {}
    roots = _cache_roots()
    for trade in trades:
        symbol = trade["symbol"]
        if symbol in bars:
            continue
        bars_path = _find(roots, symbol, day.isoformat(), "bars")
        if bars_path is not None:
            bars[symbol] = pd.read_parquet(bars_path)
        quotes_path = _find(roots, symbol, day.isoformat(), "quotes_1s")
        if quotes_path is not None:
            quotes[symbol] = pd.read_parquet(quotes_path)
    return bars, quotes


def _cache_dir() -> Path:
    roots = _cache_roots()
    return roots[0]


def _cache_roots() -> list[Path]:
    from data_engine.downloader import DEFAULT_CACHE_DIR

    roots = [DEFAULT_CACHE_DIR, Path("/tmp/phase2_screener_cache")]
    present = [path for path in roots if path.exists()]
    return present or roots


def _find(roots: list[Path], symbol: str, day: str, kind: str) -> Path | None:
    name = f"{day}_{kind}.parquet"
    for root in roots:
        path = root / symbol / name
        if path.exists():
            return path
    return None


def _smtp_config(env: dict) -> dict:
    port_text = str(env.get("SMTP_PORT") or "587")
    try:
        port = int(port_text)
    except ValueError:
        port = 587
    return {
        "host": env.get("SMTP_HOST") or "localhost",
        "port": port,
        "user": env.get("SMTP_USER") or "",
        "password": env.get("SMTP_PASS") or env.get("SMTP_PASSWORD") or "",
        "recipient": env.get("REPORT_RECIPIENT") or "",
    }


def _smtp_disabled(*_args, **_kwargs):
    raise RuntimeError("smtp is disabled")


def _wait_until(clock) -> None:
    while datetime.now(ET).time() < clock:
        time_module.sleep(15)


if __name__ == "__main__":
    raise SystemExit(main())
