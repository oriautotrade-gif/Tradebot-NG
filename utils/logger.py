"""Daily rotating logs with a fixed line format and alert aggregation."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

from utils.log_auditor import (
    ALERT_LOG_NAME,
    SLOW_EXECUTION,
    alert_lines,
    is_slow_execution,
)

DAILY_RETENTION_DAYS = 30
MODULE_LOGS = {
    "live_trader": "live_trader.log",
    "orders": "orders.log",
    "optimizer": "optimizer.log",
    "learning": "learning.log",
    "dashboard": "dashboard.log",
}
LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})

_handlers: dict[str, TimedRotatingFileHandler] = {}


def default_log_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "logs"


def format_line(
    *,
    timestamp: str,
    level: str,
    module: str,
    symbol: str,
    latency_ms: float | None,
    message: str,
    context: dict | None,
) -> str:
    symbol_field = _plain(symbol) or "-"
    if latency_ms is None:
        latency_field = "-"
    else:
        number = float(latency_ms)
        latency_field = str(int(number)) if number.is_integer() else str(number)
    context_json = json.dumps(context or {}, separators=(",", ":"), sort_keys=True, default=str)
    return (
        f"{timestamp} | {level} | {module} | {symbol_field} | {latency_field} | "
        f"{_plain(message)} | {context_json}"
    )


def emit_log(
    module: str,
    level: str,
    message: str,
    *,
    symbol: str = "",
    latency_ms: float | None = None,
    context: dict | None = None,
    event_type: str | None = None,
    log_dir: Path | None = None,
    timestamp: str | None = None,
) -> str:
    level_name = level.upper()
    if level_name not in LEVELS:
        raise ValueError(f"unknown level: {level}")
    if module not in MODULE_LOGS:
        raise ValueError(f"unknown module: {module}")
    ctx = dict(context or {})
    if event_type:
        ctx["event_type"] = event_type
    stamp = timestamp or datetime.now().isoformat(timespec="milliseconds")
    line = format_line(
        timestamp=stamp,
        level=level_name,
        module=module,
        symbol=symbol,
        latency_ms=latency_ms,
        message=message,
        context=ctx,
    )
    directory = Path(log_dir) if log_dir is not None else default_log_dir()
    _write(directory / MODULE_LOGS[module], line)
    slow_line = None
    if is_slow_execution(latency_ms):
        slow_line = format_line(
            timestamp=stamp,
            level="WARNING",
            module=module,
            symbol=symbol,
            latency_ms=latency_ms,
            message="slow execution",
            context={"event_type": SLOW_EXECUTION, "latency_ms": latency_ms},
        )
    for alert in alert_lines(
        line,
        level=level_name,
        latency_ms=latency_ms,
        event_type=event_type,
        slow_line=slow_line,
    ):
        _write(directory / ALERT_LOG_NAME, alert)
    return line


def get_handler(path: Path) -> TimedRotatingFileHandler:
    key = str(Path(path))
    handler = _handlers.get(key)
    if handler is not None:
        return handler
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = TimedRotatingFileHandler(
        key,
        when="midnight",
        interval=1,
        backupCount=DAILY_RETENTION_DAYS,
        encoding="utf-8",
        utc=False,
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    _handlers[key] = handler
    return handler


def close_handlers() -> None:
    for handler in _handlers.values():
        handler.close()
    _handlers.clear()


def _write(path: Path, line: str) -> None:
    handler = get_handler(path)
    record = logging.LogRecord(
        name="trading",
        level=logging.INFO,
        pathname=__file__,
        lineno=0,
        msg=line,
        args=(),
        exc_info=None,
    )
    handler.emit(record)
    handler.flush()


def _plain(value: str) -> str:
    return str(value).replace("\r", " ").replace("\n", " ").replace(" | ", " / ").strip()
