"""Ask the cloud analyst about today's losers. A quantitative note is the fallback.

Bound changes are written only when auto_tighten_bounds is true. Otherwise the
suggestions stay in learning_journal as pending approval. There is no web UI.
"""

from __future__ import annotations

import json
import time
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from config.config_manager import Settings
from optimizer.ai_analyst import OPENROUTER_URL
from utils.logger import emit_log

def write_postmortem(
    *,
    day: date,
    conn,
    settings: Settings,
    comparisons: list[dict],
    settings_path: Path,
    client: httpx.Client | None = None,
    api_key: str | None = None,
    log_dir: Path | None = None,
) -> int:
    """Persist the day's note. Returns the learning_journal id."""
    examined = [row for row in comparisons if row.get("date") == day.isoformat() and row.get("mode") in {"paper", "live"}]
    losers = [row for row in examined if row.get("pnl_usd") is not None and float(row["pnl_usd"]) < 0]
    gaps = sorted(examined, key=lambda row: abs(float(row["drift_pct"] or 0.0)), reverse=True)[:5]
    features = [_features(conn, row, settings) for row in losers]
    gap_features = [_features(conn, row, settings) for row in gaps]
    suggestions = concrete_suggestions(settings, losers)
    summary, source = _ask_analyst(settings, features, gap_features, suggestions, client, api_key, log_dir)
    applied = False
    if settings.learning_settings.auto_tighten_bounds and suggestions:
        # Bound changes are user-owned; post-mortem only records suggestions for dashboard review.
        emit_log(
            "learning",
            "INFO",
            "post-mortem bound suggestions not auto-applied",
            context={"suggestions": suggestions, "auto_tighten_bounds": True},
            log_dir=log_dir,
        )
    mode = "live" if any(row.get("mode") == "live" for row in examined) else "paper"
    payload = {
        "kind": "postmortem",
        "approval": "applied" if applied else "pending",
        "source": source,
        "suggestions": suggestions,
        "features": features,
        "gaps": gap_features,
    }
    slips = [float(row["entry_slippage_pct"]) for row in examined if row.get("entry_slippage_pct") is not None]
    latencies = [float(row["latency_ms"]) for row in examined if row.get("latency_ms") is not None]
    pnl_gap = 0.0
    for row in examined:
        if row.get("pnl_usd") is not None and row.get("sim_pnl_usd") is not None:
            pnl_gap += float(row["pnl_usd"]) - float(row["sim_pnl_usd"])
    cursor = conn.execute(
        """
        INSERT INTO learning_journal (
            date, mode, trades_analyzed, avg_latency_ms, avg_slippage_pct, sim_vs_live_pnl_diff_usd,
            ai_postmortem_summary, parameter_adjustments_json, applied_automatically
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            day.isoformat(),
            mode,
            len(examined),
            None if not latencies else sum(latencies) / len(latencies),
            None if not slips else sum(slips) / len(slips),
            pnl_gap,
            summary,
            json.dumps(payload, sort_keys=True),
            1 if applied else 0,
        ),
    )
    return int(cursor.lastrowid)


def concrete_suggestions(settings: Settings, losers: list[dict]) -> list[dict]:
    """Tighten a bound the losers actually used. DNA targets are not touched."""
    bounds = settings.optimizer_bounds
    names = []
    for row in losers:
        params = row.get("params") or {}
        over = params.get("overextension_pct")
        if over is None:
            continue
        if float(over) >= float(bounds.overextension_pct.max) - 0.05:
            names.append(str(row.get("symbol") or ""))
    if not names:
        return []
    proposed = max(float(bounds.overextension_pct.min), float(bounds.overextension_pct.max) - 0.5)
    proposed = round(proposed, 4)
    if proposed >= float(bounds.overextension_pct.max):
        return []
    return [
        {
            "path": "optimizer_bounds.overextension_pct.max",
            "current": float(bounds.overextension_pct.max),
            "proposed": proposed,
            "reason": "losing trades sat on the overextension cap: " + ", ".join(names),
        }
    ]


def apply_bound_suggestions(settings: Settings, suggestions: list[dict]) -> Settings:
    data = settings.model_dump()
    for item in suggestions:
        path = str(item.get("path") or "")
        if not path.startswith("optimizer_bounds."):
            continue
        _assign(data, path, item.get("proposed"))
    return Settings.model_validate(data)


def _features(conn, row: dict, settings: Settings) -> dict:
    params = row.get("params") or {}
    bid = row.get("entry_bid")
    ask = row.get("entry_ask")
    spread = None
    if bid is not None and ask is not None:
        mid = (float(bid) + float(ask)) / 2.0
        if mid > 0:
            spread = (float(ask) - float(bid)) / mid * 100.0
    stops = conn.execute(
        """
        SELECT COUNT(*) AS n FROM trade_events
        WHERE trade_id = ? AND event_type IN ('stop_set', 'stop_update', 'exit')
        """,
        (row["trade_id"],),
    ).fetchone()
    return {
        "symbol": row.get("symbol"),
        "pnl_usd": row.get("pnl_usd"),
        "drift_pct": row.get("drift_pct"),
        "rvol": params.get("min_rvol"),
        "spread_pct": spread,
        "overextension_pct": params.get("overextension_pct"),
        "time_of_day": _clock(row.get("entry_time"), settings.trading_hours.timezone),
        "stop_events": 0 if stops is None else int(stops["n"]),
        "exit_reason": row.get("exit_reason"),
    }


def _ask_analyst(settings, features, gaps, suggestions, client, api_key, log_dir) -> tuple[str, str]:
    fallback = _quantitative_summary(features, gaps, suggestions)
    if not settings.llm_enabled:
        return fallback, "quantitative"
    key = "" if api_key is None else str(api_key).strip()
    if not key or client is None:
        return fallback, "quantitative"
    payload = {
        "model": settings.llm_model,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You review one intraday session. Explain the losing trades and the largest "
                    "sim-versus-live gaps using RVOL, spread, overextension, time of day, and stop events. "
                    "Return JSON with keys summary and suggestions. Suggestions may only tighten optimizer bounds."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"losers": features, "gaps": gaps, "bound_suggestions": suggestions},
                    default=str,
                ),
            },
        ],
    }
    started = time.perf_counter()
    try:
        response = client.post(OPENROUTER_URL, headers={"Authorization": f"Bearer {key}"}, json=payload)
        latency_ms = (time.perf_counter() - started) * 1000.0
        if response.status_code >= 400:
            emit_log(
                "learning",
                "WARNING",
                "openrouter postmortem http error",
                latency_ms=latency_ms,
                context={"status": response.status_code},
                log_dir=log_dir,
            )
            return fallback, "quantitative"
        content = response.json()["choices"][0]["message"]["content"]
        parsed = _parse_content(content)
        summary = str(parsed.get("summary") or "").strip()
        if not summary:
            return fallback, "quantitative"
        emit_log(
            "learning",
            "INFO",
            "openrouter postmortem",
            latency_ms=latency_ms,
            context={"status": response.status_code, "source": "openrouter"},
            log_dir=log_dir,
        )
        return summary, "openrouter"
    except (httpx.HTTPError, KeyError, TypeError, json.JSONDecodeError, ValueError):
        latency_ms = (time.perf_counter() - started) * 1000.0
        emit_log(
            "learning",
            "WARNING",
            "openrouter postmortem fallback",
            latency_ms=latency_ms,
            context={},
            log_dir=log_dir,
        )
        return fallback, "quantitative"


def _quantitative_summary(features: list[dict], gaps: list[dict], suggestions: list[dict]) -> str:
    if not features and not gaps:
        return "Quantitative fallback. No losing trades and no sim-vs-live gap."
    bits = ["Quantitative fallback."]
    for row in features:
        bits.append(
            f"{row.get('symbol')} lost {row.get('pnl_usd')} at {row.get('time_of_day')} "
            f"with spread {row.get('spread_pct')} RVOL threshold {row.get('rvol')} "
            f"overextension {row.get('overextension_pct')} and {row.get('stop_events')} stop events."
        )
    if gaps:
        worst = gaps[0]
        bits.append(f"Largest sim-vs-live gap is {worst.get('symbol')} at drift {worst.get('drift_pct')}.")
    if suggestions:
        item = suggestions[0]
        bits.append(f"Pending bound {item['path']} from {item['current']} to {item['proposed']}.")
    return " ".join(bits)


def _parse_content(content: str) -> dict:
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        text = text.rsplit("```", 1)[0]
    loaded = json.loads(text)
    if not isinstance(loaded, dict):
        raise ValueError("postmortem content must be an object")
    return loaded


def _assign(data: dict, path: str, value) -> None:
    node = data
    parts = path.split(".")
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value


def _clock(value, timezone_name: str) -> str | None:
    if value is None:
        return None
    stamp = datetime.fromisoformat(str(value))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=ZoneInfo("UTC"))
    return stamp.astimezone(ZoneInfo(timezone_name)).strftime("%H:%M")
