"""After 16:10 ET, chart the day's trades and build the SMTP report.

Tests pass an SMTP factory. This module does not open a connection by itself.
"""

from __future__ import annotations

import base64
import math
from datetime import datetime, time
from email.message import EmailMessage
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
from dotenv import dotenv_values

from config.config_manager import Settings

RESEND_URL = "https://api.resend.com/emails"
DEFAULT_FROM = "onboarding@resend.dev"
PROJECT_ENV = Path(__file__).resolve().parent.parent / ".env"

EOD_CLOCK = time(16, 10)


def eod_ready(now: datetime, timezone_name: str = "America/New_York") -> bool:
    local = now.astimezone(ZoneInfo(timezone_name))
    return local.time() >= EOD_CLOCK


def render_trade_png(bars, trade: dict, path: Path) -> Path:
    """Candle chart with entry, exit, and the stepped stop. One file per trade."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import mplfinance as mpf
    import pandas as pd

    frame = bars.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.sort_values("timestamp").set_index("timestamp")
    ohlc = frame.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
    ohlc = ohlc[["Open", "High", "Low", "Close", "Volume"]]
    size = len(ohlc)
    entry = _series(size, _nearest(ohlc.index, trade["entry_time"]), trade["entry_price"])
    exit_ = _series(size, _nearest(ohlc.index, trade.get("exit_time")), trade.get("exit_price"))
    stop = _stepped(ohlc.index, trade.get("stops") or [(ohlc.index[0], trade["entry_price"])])
    plots = [
        mpf.make_addplot(entry, type="scatter", marker="^", color="green"),
        mpf.make_addplot(exit_, type="scatter", marker="v", color="red"),
        mpf.make_addplot(stop, color="darkorange"),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    mpf.plot(
        ohlc,
        type="candle",
        style="charles",
        addplot=plots,
        savefig=str(path),
        warn_too_much_data=size + 1,
        figsize=(8, 4),
    )
    return path


def reality_audit(conn, day) -> list[dict]:
    rows = conn.execute(
        """
        SELECT symbol, mode, SUM(pnl_usd) AS pnl_usd, COUNT(*) AS trades
        FROM trades
        WHERE date = ? AND exit_time IS NOT NULL
        GROUP BY symbol, mode
        ORDER BY symbol, mode
        """,
        (day.isoformat(),),
    ).fetchall()
    return [
        {"symbol": row["symbol"], "mode": row["mode"], "pnl_usd": row["pnl_usd"], "trades": row["trades"]}
        for row in rows
    ]


def log_health(text: str) -> dict:
    broker_errors = 0
    stalls = 0
    for line in text.splitlines():
        if "broker_api_rejection" in line or "broker rejected" in line:
            broker_errors += 1
        if "[WATCHDOG_STALL]" in line or "watchdog_stall" in line:
            stalls += 1
    return {"broker_errors": broker_errors, "stalls": stalls}


def journal_lessons(conn, day) -> list[str]:
    rows = conn.execute(
        "SELECT ai_postmortem_summary FROM learning_journal WHERE date = ? ORDER BY id",
        (day.isoformat(),),
    ).fetchall()
    return [str(row["ai_postmortem_summary"]) for row in rows if row["ai_postmortem_summary"]]


def build_html(day, watchlist: list[dict], audit: list[dict], health: dict, lessons: list[str]) -> str:
    rows = "".join(
        f"<tr><td>{_esc(item['symbol'])}</td><td>{_esc(item.get('similarity_score'))}</td>"
        f"<td>{_esc(item.get('allocated_capital'))}</td></tr>"
        for item in watchlist
    )
    audit_rows = "".join(
        f"<tr><td>{_esc(item['symbol'])}</td><td>{_esc(item['mode'])}</td><td>{_esc(item['pnl_usd'])}</td></tr>"
        for item in audit
    )
    lesson_items = "".join(f"<li>{_esc(lesson)}</li>" for lesson in lessons) or "<li>none</li>"
    return (
        f"<h1>EOD {day.isoformat()}</h1>"
        "<h2>Watchlist</h2>"
        f"<table><tr><th>Symbol</th><th>Similarity</th><th>Capital</th></tr>{rows}</table>"
        "<h2>Reality audit</h2>"
        f"<table><tr><th>Symbol</th><th>Mode</th><th>PnL</th></tr>{audit_rows}</table>"
        "<h2>Log health</h2>"
        f"<p>broker errors {health['broker_errors']}; stalls {health['stalls']}</p>"
        f"<h2>Lessons</h2><ul>{lesson_items}</ul>"
    )


def send_report(
    html: str,
    images: list[Path],
    smtp_config: dict,
    smtp_factory,
    *,
    subject: str = "Trading bot end of day",
    environ: dict | None = None,
    http_client: httpx.Client | None = None,
) -> dict:
    """Resend on port 443 when the key is set. SMTP is only the fallback."""
    env = _mail_env(environ)
    api_key = str(env.get("RESEND_API_KEY") or "").strip()
    if api_key:
        return _send_via_resend(html, images, smtp_config, subject, env, api_key, http_client)
    _send_via_smtp(html, images, smtp_config, smtp_factory, subject)
    return {"ok": True, "provider": "smtp", "status_code": None, "message_id": ""}


def _send_via_resend(html, images, smtp_config, subject, env, api_key, http_client) -> dict:
    sender = _resend_sender(env, str(smtp_config.get("user") or "").strip())
    payload = {
        "from": sender,
        "to": _recipients(smtp_config.get("recipient")),
        "subject": subject,
        "html": html,
    }
    attachments = []
    for image in images:
        attachments.append(
            {
                "filename": image.name,
                "content": base64.b64encode(image.read_bytes()).decode("ascii"),
                "content_id": image.stem,
            }
        )
    if attachments:
        payload["attachments"] = attachments
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if http_client is None:
        with httpx.Client(timeout=60.0) as client:
            response = client.post(RESEND_URL, headers=headers, json=payload)
    else:
        response = http_client.post(RESEND_URL, headers=headers, json=payload)
    if response.status_code >= 300:
        raise RuntimeError(f"Resend error {response.status_code}")
    message_id = ""
    try:
        message_id = str((response.json() or {}).get("id") or "")
    except (ValueError, TypeError):
        message_id = ""
    return {
        "ok": True,
        "provider": "resend",
        "status_code": response.status_code,
        "message_id": message_id,
    }


def _send_via_smtp(html, images, smtp_config, smtp_factory, subject) -> None:
    """Hand the message to the injected SMTP factory. The password is not logged."""
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = smtp_config.get("user") or "trading-bot@localhost"
    message["To"] = smtp_config["recipient"]
    message.set_content("End of day report")
    message.add_alternative(html, subtype="html")
    for image in images:
        message.add_attachment(image.read_bytes(), maintype="image", subtype="png", filename=image.name)
    smtp = smtp_factory(smtp_config["host"], int(smtp_config["port"]))
    try:
        user = smtp_config.get("user") or ""
        password = smtp_config.get("password") or ""
        if user:
            smtp.login(user, password)
        smtp.send_message(message)
    finally:
        quit_ = getattr(smtp, "quit", None)
        if quit_ is not None:
            quit_()


def deliver_eod(
    *,
    now: datetime,
    day,
    conn,
    bars_by_symbol: dict,
    trades: list[dict],
    watchlist: list[dict],
    log_text: str,
    chart_dir: Path,
    smtp_config: dict,
    smtp_factory,
    settings: Settings,
    subject: str = "Trading bot end of day",
    environ: dict | None = None,
    http_client: httpx.Client | None = None,
) -> str | None:
    if not eod_ready(now, settings.trading_hours.timezone):
        return None
    images = []
    for trade in trades:
        bars = bars_by_symbol.get(trade["symbol"])
        if bars is None or getattr(bars, "empty", False):
            continue
        images.append(render_trade_png(bars, trade, chart_dir / f"{trade['symbol']}-{trade['trade_id']}.png"))
    html = build_html(day, watchlist, reality_audit(conn, day), log_health(log_text), journal_lessons(conn, day))
    send_report(
        html,
        images,
        smtp_config,
        smtp_factory,
        subject=subject,
        environ=environ,
        http_client=http_client,
    )
    return html


def _mail_env(environ: dict | None) -> dict:
    if environ is not None:
        return environ
    loaded = dotenv_values(PROJECT_ENV)
    return {key: value or "" for key, value in loaded.items()}


def _resend_sender(env: dict, smtp_user: str) -> str:
    configured = str(env.get("RESEND_FROM") or "").strip()
    if configured:
        return configured
    if smtp_user:
        return smtp_user
    return DEFAULT_FROM


def _recipients(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part).strip() for part in value if str(part).strip()]


def _series(size: int, index: int | None, price) -> list[float]:
    values = [math.nan] * size
    if index is None or price is None:
        values[0] = math.nan
        return values
    values[index] = float(price)
    return values


def _stepped(index, stops: list[tuple]) -> list[float]:
    values = [math.nan] * len(index)
    if not stops:
        values[0] = math.nan
        return values
    ordered = sorted(stops, key=lambda item: item[0])
    cursor = 0
    current = math.nan
    for position, stamp in enumerate(index):
        while cursor < len(ordered) and _as_utc(ordered[cursor][0]) <= _as_utc(stamp):
            current = float(ordered[cursor][1])
            cursor += 1
        values[position] = current
    if all(math.isnan(value) for value in values):
        values[0] = float(ordered[0][1])
    return values


def _nearest(index, stamp) -> int | None:
    if stamp is None or len(index) == 0:
        return None
    target = _as_utc(stamp)
    best = min(range(len(index)), key=lambda position: abs((_as_utc(index[position]) - target).total_seconds()))
    return best


def _as_utc(value):
    import pandas as pd

    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC")


def _esc(value) -> str:
    text = "" if value is None else str(value)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
