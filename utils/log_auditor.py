"""Decide which log lines also belong in errors_and_alerts.log."""

from __future__ import annotations

ALERT_LOG_NAME = "errors_and_alerts.log"
ALERT_LEVELS = frozenset({"WARNING", "ERROR", "CRITICAL"})
BROKER_API_REJECTION = "broker_api_rejection"
WATCHDOG_STALL = "watchdog_stall"
SLOW_EXECUTION = "slow_execution"
ALERT_EVENTS = frozenset({BROKER_API_REJECTION, WATCHDOG_STALL})
SLOW_EXECUTION_LATENCY_MS = 500


def is_slow_execution(latency_ms: float | None) -> bool:
    return latency_ms is not None and float(latency_ms) > SLOW_EXECUTION_LATENCY_MS


def should_aggregate(
    level: str,
    latency_ms: float | None = None,
    event_type: str | None = None,
) -> bool:
    if str(level).upper() in ALERT_LEVELS:
        return True
    if event_type in ALERT_EVENTS:
        return True
    return is_slow_execution(latency_ms)


def alert_lines(
    primary_line: str,
    *,
    level: str,
    latency_ms: float | None,
    event_type: str | None,
    slow_line: str | None,
) -> list[str]:
    """Lines to append to the aggregated alert log."""
    lines: list[str] = []
    if str(level).upper() in ALERT_LEVELS or event_type in ALERT_EVENTS:
        lines.append(primary_line)
    if slow_line and is_slow_execution(latency_ms):
        lines.append(slow_line)
    return lines
