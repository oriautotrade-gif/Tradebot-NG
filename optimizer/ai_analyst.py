"""Cloud analyst. OpenRouter only; a quantitative rank is the fallback."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from dotenv import dotenv_values

from config.config_manager import Settings
from utils.logger import emit_log

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
EVENT_RISK = re.compile(r"earnings|guidance|fda|merger|acquisition|offering", re.I)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Candidate:
    symbol: str
    similarity_score: float
    breakdown: str
    reliability: float | None = None
    backtest_score: float | None = None
    headlines: list[str] = field(default_factory=list)


@dataclass
class AnalystResult:
    selected: list[str]
    ai_verdict: str
    reasons: dict[str, str]
    source: str
    latency_ms: float


def analyze(
    candidates: list[Candidate],
    optuna_metrics: dict,
    settings: Settings,
    *,
    env_path: Path | None = None,
    log_dir: Path | None = None,
    client: httpx.Client | None = None,
    max_symbols: int | None = None,
) -> AnalystResult:
    """Rank up to max_daily_stocks. Network errors fall back to the scores."""
    limit = settings.max_daily_stocks if max_symbols is None else max_symbols
    eligible = [row for row in candidates if not _has_event_risk(row)]
    if not eligible:
        return AnalystResult([], "quantitative", {}, "quantitative", 0.0)
    if not settings.llm_enabled:
        chosen = _quantitative(eligible, limit)
        return AnalystResult(chosen, "quantitative", {symbol: "score rank" for symbol in chosen}, "quantitative", 0.0)

    key = _api_key(env_path)
    if not key:
        chosen = _quantitative(eligible, limit)
        return AnalystResult(chosen, "quantitative", {symbol: "missing api key" for symbol in chosen}, "quantitative", 0.0)

    payload = {
        "model": settings.llm_model,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a risk filter for a small intraday book. "
                    "Drop earnings and other binary-event names. Drop a parameter set that sits on optimizer bounds. "
                    f"Return at most {limit} symbols as JSON with keys selected, ai_verdict, reasons."
                ),
            },
            {"role": "user", "content": json.dumps(_prompt_body(eligible, optuna_metrics, limit), default=str)},
        ],
    }
    started = time.perf_counter()
    own_client = client is None
    http = client or httpx.Client(timeout=30.0)
    try:
        response = http.post(
            OPENROUTER_URL,
            headers={"Authorization": f"Bearer {key}"},
            json=payload,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        if response.status_code >= 400:
            _log("WARNING", "openrouter http error", latency_ms, log_dir, {"status": response.status_code})
            chosen = _quantitative(eligible, limit)
            return AnalystResult(chosen, "quantitative", {symbol: "api error" for symbol in chosen}, "quantitative", latency_ms)
        body = response.json()
        content = body["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            _log("WARNING", "openrouter model text missing", latency_ms, log_dir, {"status": response.status_code})
            chosen = _quantitative(eligible, limit)
            missing = "model text was missing"
            return AnalystResult(chosen, missing, {symbol: missing for symbol in chosen}, "quantitative", latency_ms)
        parsed = _parse_content(content)
        if not isinstance(parsed, dict):
            raise TypeError("analyst payload was not an object")
        raw_selected = parsed.get("selected") or []
        if isinstance(raw_selected, str):
            raw_selected = [raw_selected]
        if not isinstance(raw_selected, list):
            raw_selected = []
        allowed = {row.symbol for row in eligible}
        selected = [symbol for symbol in raw_selected if symbol in allowed]
        selected = selected[:limit]
        if not selected:
            selected = _quantitative(eligible, limit)
            source = "quantitative"
            verdict = "quantitative"
        else:
            source = "openrouter"
            verdict = str(parsed.get("ai_verdict") or "selected")
        raw_reasons = parsed.get("reasons") or {}
        if not isinstance(raw_reasons, dict):
            raw_reasons = {}
        reasons = {symbol: str(raw_reasons.get(symbol, verdict)) for symbol in selected}
        _log("INFO", "openrouter analyst", latency_ms, log_dir, {"status": response.status_code, "source": source})
        return AnalystResult(selected, verdict, reasons, source, latency_ms)
    except (httpx.HTTPError, KeyError, TypeError, AttributeError, json.JSONDecodeError):
        latency_ms = (time.perf_counter() - started) * 1000.0
        _log("WARNING", "openrouter connection error", latency_ms, log_dir, {})
        chosen = _quantitative(eligible, limit)
        return AnalystResult(chosen, "quantitative", {symbol: "api fallback" for symbol in chosen}, "quantitative", latency_ms)
    finally:
        if own_client:
            http.close()


def params_look_overfit(params: dict, settings: Settings) -> bool:
    """True when most searched numbers sit on a configured bound."""
    bounds = settings.optimizer_bounds
    checks = [
        _on_edge(params.get("open_buffer_mins"), bounds.open_buffer_mins.min, bounds.open_buffer_mins.max),
        _on_edge(params.get("overextension_pct"), bounds.overextension_pct.min, bounds.overextension_pct.max),
        _on_edge(params.get("min_rvol"), bounds.min_rvol.min, bounds.min_rvol.max),
        _on_edge(params.get("initial_stop_offset_pct"), bounds.initial_stop_offset_pct.min, bounds.initial_stop_offset_pct.max),
        _on_edge(params.get("trailing_step_pct"), bounds.trailing_step_pct.min, bounds.trailing_step_pct.max),
        _on_edge(params.get("stop_update_delay_sec"), bounds.stop_update_delay_sec.min, bounds.stop_update_delay_sec.max),
    ]
    return sum(1 for item in checks if item) >= 4


def _quantitative(candidates: list[Candidate], limit: int) -> list[str]:
    ordered = sorted(
        candidates,
        key=lambda row: (-row.similarity_score, -(row.backtest_score or 0.0), row.symbol),
    )
    return [row.symbol for row in ordered[:limit]]


def _has_event_risk(row: Candidate) -> bool:
    return any(EVENT_RISK.search(headline or "") for headline in row.headlines)


def _prompt_body(candidates: list[Candidate], optuna_metrics: dict, limit: int) -> dict:
    return {
        "max_symbols": limit,
        "optuna": optuna_metrics,
        "candidates": [
            {
                "symbol": row.symbol,
                "similarity_score": row.similarity_score,
                "breakdown": row.breakdown,
                "reliability": row.reliability,
                "backtest_score": row.backtest_score,
                "headlines": row.headlines[:5],
            }
            for row in candidates
        ],
    }


def _parse_content(content: str) -> dict:
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        text = text.rsplit("```", 1)[0]
    return json.loads(text)


def _api_key(env_path: Path | None) -> str:
    env = dotenv_values(env_path or (PROJECT_ROOT / ".env"))
    return (env.get("OPENROUTER_API_KEY") or "").strip()


def _log(level: str, message: str, latency_ms: float, log_dir: Path | None, context: dict) -> None:
    emit_log("optimizer", level, message, latency_ms=latency_ms, context=context, log_dir=log_dir)


def _on_edge(value, low, high) -> bool:
    if value is None:
        return False
    number = float(value)
    span = max(abs(high - low), 1e-9)
    return abs(number - float(low)) <= span * 0.01 or abs(number - float(high)) <= span * 0.01
