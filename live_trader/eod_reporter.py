"""After 16:10 ET, chart the day's trades and send the report.

Resend is used when RESEND_API_KEY is set. Tests pass an SMTP factory for the
fallback. This module does not open a broker connection and does not download bars.
"""

from __future__ import annotations

import base64
import json
import math
import re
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
INTERACTIVE_NAME = "interactive-report.html"
# Inlined so the attachment renders from disk with no network; Apache 2.0, header kept.
CHART_LIBRARY = Path(__file__).resolve().parent / "vendor" / "lightweight-charts.standalone.production.js"
CHART_CDN = "https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js"

EOD_CLOCK = time(16, 10)
CHART_TIMEZONE = "America/New_York"

_BREAKDOWN_FIELDS = (
    ("adr_pct", re.compile(r"ADR\s+([0-9.]+)%")),
    ("atr_5m_pct", re.compile(r"5m ATR\s+([0-9.]+)%")),
    ("spread_pct", re.compile(r"spread\s+([0-9.]+)%")),
    ("dollar_volume", re.compile(r"dollar volume\s+([0-9,]+)")),
    ("price", re.compile(r"price\s+([0-9.]+)")),
)

_CHART_SCRIPT = """
(function () {
  if (typeof LightweightCharts === "undefined") return;
  var specs = __SPECS__;
  var nyClock = new Intl.DateTimeFormat("en-US", {
    timeZone: "America/New_York", hour: "2-digit", minute: "2-digit", hour12: false
  });
  function clock(time) {
    return nyClock.format(new Date(time * 1000));
  }
  specs.forEach(function (spec) {
    var el = document.getElementById(spec.id);
    var legend = document.getElementById("legend-" + spec.id);
    if (!el) return;
    var chart = LightweightCharts.createChart(el, {
      width: el.clientWidth || 900,
      height: 440,
      layout: { background: { color: "transparent" }, textColor: "#e2e8f0" },
      grid: { vertLines: { color: "#1e293b" }, horzLines: { color: "#1e293b" } },
      crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
      rightPriceScale: { borderColor: "#334155" },
      timeScale: { borderColor: "#334155", timeVisible: true, secondsVisible: false, tickMarkFormatter: clock },
      localization: { timeFormatter: clock },
      handleScroll: true,
      handleScale: true
    });
    var candles = chart.addCandlestickSeries({
      upColor: "#15803d",
      downColor: "#b91c1c",
      borderUpColor: "#15803d",
      borderDownColor: "#b91c1c",
      wickUpColor: "#15803d",
      wickDownColor: "#b91c1c"
    });
    candles.setData(spec.candles);
    candles.priceScale().applyOptions({ scaleMargins: { top: 0.08, bottom: 0.28 } });
    if (spec.markers && spec.markers.length) candles.setMarkers(spec.markers);
    var volume = chart.addHistogramSeries({
      priceFormat: { type: "volume" },
      priceScaleId: "volume"
    });
    volume.priceScale().applyOptions({ scaleMargins: { top: 0.78, bottom: 0 } });
    volume.setData(spec.volume);
    var stop = chart.addLineSeries({
      color: "#f59e0b",
      lineWidth: 2,
      title: "trailing stop",
      priceLineVisible: false,
      lastValueVisible: true
    });
    if (spec.stops && spec.stops.length) stop.setData(spec.stops);
    var bid = chart.addLineSeries({
      color: "#60a5fa",
      lineWidth: 2,
      title: "bid",
      priceLineVisible: false,
      lastValueVisible: true
    });
    var ask = chart.addLineSeries({
      color: "#c084fc",
      lineWidth: 2,
      title: "ask",
      priceLineVisible: false,
      lastValueVisible: true
    });
    if (spec.bid && spec.bid.length) bid.setData(spec.bid);
    if (spec.ask && spec.ask.length) ask.setData(spec.ask);
    chart.subscribeCrosshairMove(function (param) {
      if (!legend) return;
      if (!param || !param.time || !param.seriesData) {
        legend.textContent = "hover a candle";
        return;
      }
      var bar = param.seriesData.get(candles);
      var stopBar = param.seriesData.get(stop);
      var bidBar = param.seriesData.get(bid);
      var askBar = param.seriesData.get(ask);
      if (!bar) {
        legend.textContent = "hover a candle";
        return;
      }
      var text = "O " + bar.open + "  H " + bar.high + "  L " + bar.low + "  C " + bar.close;
      if (stopBar && stopBar.value !== undefined) text += "  stop " + stopBar.value;
      if (bidBar && bidBar.value !== undefined) text += "  bid " + bidBar.value;
      if (askBar && askBar.value !== undefined) text += "  ask " + askBar.value;
      legend.textContent = text;
    });
    var scale = chart.timeScale();
    var band = document.getElementById("band-" + spec.id);
    function placeBand() {
      if (!band || !spec.open) return;
      var first = scale.logicalToCoordinate(spec.open.from);
      var last = scale.logicalToCoordinate(spec.open.to);
      var next = scale.logicalToCoordinate(spec.open.to + 1);
      if (first === null || last === null) return;
      var half = next === null ? 0 : Math.abs(next - last) / 2;
      var plotWidth = el.clientWidth - chart.priceScale("right").width();
      var left = Math.max(first - half, 0);
      var right = Math.min(last + half, plotWidth);
      band.style.display = right > left ? "block" : "none";
      band.style.left = left + "px";
      band.style.width = Math.max(right - left, 0) + "px";
      band.style.bottom = scale.height() + "px";
    }
    scale.subscribeVisibleLogicalRangeChange(placeBand);
    scale.fitContent();
    placeBand();
    function zoom(factor) {
      var range = scale.getVisibleLogicalRange();
      if (!range) return;
      var middle = (range.from + range.to) / 2;
      var half = Math.max((range.to - range.from) * factor / 2, 3);
      scale.setVisibleLogicalRange({ from: middle - half, to: middle + half });
    }
    var buttons = document.querySelectorAll('[data-chart="' + spec.id + '"]');
    Array.prototype.forEach.call(buttons, function (button) {
      button.addEventListener("click", function () {
        var action = button.getAttribute("data-zoom");
        if (action === "in") zoom(0.5);
        else if (action === "out") zoom(2);
        else scale.fitContent();
      });
    });
  });
})();
"""


def eod_ready(now: datetime, timezone_name: str = "America/New_York") -> bool:
    local = now.astimezone(ZoneInfo(timezone_name))
    return local.time() >= EOD_CLOCK


def render_trade_png(bars, trade: dict, path: Path, quotes=None) -> Path:
    """Candles, volume, entry, exit, trailing stop, and bid/ask where quotes exist."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import mplfinance as mpf
    import pandas as pd
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    frame = bars.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.sort_values("timestamp").set_index("timestamp")
    ohlc = frame.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
    ohlc = ohlc[["Open", "High", "Low", "Close", "Volume"]]
    size = len(ohlc)
    entry_at = _nearest(ohlc.index, trade["entry_time"])
    exit_at = _nearest(ohlc.index, trade.get("exit_time"))
    entry = _series(size, entry_at, trade["entry_price"])
    exit_ = _series(size, exit_at, trade.get("exit_price"))
    stop = _stepped(ohlc.index, trade.get("stops") or [(ohlc.index[0], trade["entry_price"])], trade.get("exit_time"))
    bid_ask = _bid_ask_on_index(ohlc.index, quotes)
    ohlc.index = ohlc.index.tz_convert(CHART_TIMEZONE).tz_localize(None)
    plots = [
        mpf.make_addplot(entry, type="scatter", marker="^", markersize=90, color="green"),
        mpf.make_addplot(exit_, type="scatter", marker="v", markersize=90, color="red"),
        mpf.make_addplot(stop, color="darkorange", width=1.8),
    ]
    if bid_ask is not None:
        plots.append(mpf.make_addplot(bid_ask[0], color="#1d4ed8", width=1.6))
        plots.append(mpf.make_addplot(bid_ask[1], color="#7c3aed", width=1.6))
    title = (
        f"{trade.get('symbol', '')}   entry {_price_label(trade.get('entry_price'))}"
        f"   exit {_price_label(trade.get('exit_price'))}"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = mpf.plot(
        ohlc,
        type="candle",
        style="charles",
        volume=True,
        ylabel="Price",
        ylabel_lower="Volume",
        title=title,
        addplot=plots,
        returnfig=True,
        figsize=(10, 6.2),
        warn_too_much_data=size + 1,
        datetime_format="%H:%M",
        xlabel="New York time",
    )
    price_ax = axes[0]
    if entry_at is not None:
        last = exit_at if exit_at is not None else size - 1
        price_ax.axvspan(entry_at - 0.5, last + 0.5, color="#cbd5e1", alpha=0.35, zorder=0, lw=0)
    handles = [
        Patch(facecolor="#cbd5e1", alpha=0.6, label="trade open"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="green", markersize=9, label="entry"),
        Line2D([0], [0], marker="v", color="none", markerfacecolor="red", markersize=9, label="exit"),
        Line2D([0], [0], color="darkorange", lw=2, label="trailing stop"),
    ]
    if bid_ask is not None:
        handles.append(Line2D([0], [0], color="#1d4ed8", lw=2, label="bid"))
        handles.append(Line2D([0], [0], color="#7c3aed", lw=2, label="ask"))
    price_ax.legend(handles=handles, loc="upper left", framealpha=0.92, fontsize=8)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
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


def build_html(
    day,
    watchlist: list[dict],
    audit: list[dict],
    health: dict,
    lessons: list[str],
    trades: list[dict] | None = None,
    images: list[Path] | None = None,
    quote_notes: list[str] | None = None,
) -> str:
    shown = [_enrich(dict(item)) for item in watchlist]
    rows = "".join(_watchlist_row(item) for item in shown)
    audit_rows = "".join(
        f"<tr><td>{_esc(item['symbol'])}</td><td>{_esc(item['mode'])}</td><td>{_esc(item.get('trades'))}</td>"
        f"<td>{_esc('not stored' if item['pnl_usd'] is None else _money(item['pnl_usd']))}</td></tr>"
        for item in audit
    ) or f'<tr><td colspan="4">No closed trades on {_esc(day.isoformat())}.</td></tr>'
    lesson_items = "".join(f"<li>{_esc(lesson)}</li>" for lesson in lessons) or "<li>none</li>"
    parts = [
        f"<h1>EOD {day.isoformat()}</h1>",
        _trade_section(trades),
        "<h2>Watchlist</h2>",
        "<table><tr><th>Symbol</th><th>Similarity</th><th>Capital</th><th>ADR</th>"
        "<th>5m ATR</th><th>Spread</th><th>Dollar volume</th><th>Price</th><th>Why it passed</th></tr>"
        f"{rows}</table>",
    ]
    if images is not None:
        parts.append("<h2>Charts</h2>")
        parts.append(_image_html(images))
    if quote_notes:
        parts.append("<h2>Chart notes</h2>")
        parts.extend(f"<p>{_esc(note)}</p>" for note in quote_notes)
    parts.extend(
        [
            "<h2>Reality audit</h2>",
            f"<table><tr><th>Symbol</th><th>Mode</th><th>Trades</th><th>PnL</th></tr>{audit_rows}</table>",
            "<h2>Log health</h2>",
            f"<p>broker errors {health['broker_errors']}; stalls {health['stalls']}</p>",
            f"<h2>Lessons</h2><ul>{lesson_items}</ul>",
        ]
    )
    return "".join(parts)


def build_interactive_html(
    day,
    watchlist: list[dict],
    audit: list[dict],
    health: dict,
    lessons: list[str],
    trades: list[dict] | None,
    bars_by_symbol: dict,
    chart_trades: list[dict],
    quotes_by_symbol: dict | None = None,
    quote_notes: list[str] | None = None,
) -> str:
    """One self-contained browser file: the chart library is inlined, so it opens offline."""
    fragment = build_html(
        day, watchlist, audit, health, lessons, trades=trades, images=None, quote_notes=quote_notes
    )
    specs = _chart_specs(bars_by_symbol, chart_trades, quotes_by_symbol)
    blocks = []
    for spec in specs:
        chart_id = _esc(spec["id"])
        blocks.append(
            f"<h3>{_esc(spec['symbol'])}</h3>"
            '<div class="zoom">'
            f'<button type="button" data-chart="{chart_id}" data-zoom="in">Zoom in</button>'
            f'<button type="button" data-chart="{chart_id}" data-zoom="out">Zoom out</button>'
            f'<button type="button" data-chart="{chart_id}" data-zoom="reset">Reset zoom</button>'
            "</div>"
            '<div class="chart-wrap">'
            f'<div id="{chart_id}" class="interactive-chart"></div>'
            f'<div id="band-{chart_id}" class="open-band" title="Trade open"></div>'
            "</div>"
            f'<div id="legend-{_esc(spec["id"])}" class="ohlc-legend">hover a candle</div>'
        )
    if not blocks:
        blocks.append("<p>No candle data was stored for an interactive chart.</p>")
    payload = json.dumps(specs, separators=(",", ":")).replace("<", "\\u003c")
    script = _CHART_SCRIPT.replace("__SPECS__", payload)
    chart_html = "".join(blocks)
    return (
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>EOD {day.isoformat()}</title>"
        f"{_chart_library_tag()}"
        "<style>"
        "body{font-family:sans-serif;margin:24px;color:#0f172a;background:#f8fafc;}"
        "table{border-collapse:collapse;margin-bottom:16px;}"
        "td,th{border:1px solid #cbd5e1;padding:4px 8px;vertical-align:top;text-align:left;}"
        ".interactive-chart{height:440px;margin:8px 0 4px;}"
        ".zoom button{margin-right:6px;padding:4px 10px;}"
        ".chart-wrap{position:relative;isolation:isolate;background:#0f172a;}"
        ".open-band{position:absolute;top:0;z-index:0;display:none;pointer-events:none;"
        "background:rgba(226,232,240,0.14);border-left:1px solid rgba(226,232,240,0.35);"
        "border-right:1px solid rgba(226,232,240,0.35);}"
        ".ohlc-legend{font-family:ui-monospace,monospace;min-height:1.4em;margin:0 0 28px;color:#334155;}"
        "</style></head><body>"
        f"{fragment}"
        "<h2>Interactive charts</h2>"
        "<p>Scroll or use the zoom buttons, drag to pan, and hover for the crosshair, "
        "OHLC, the trailing stop, bid, and ask. The lighter band is the time the trade was open. "
        "The email itself keeps the PNG charts.</p>"
        f"{chart_html}"
        f"<script>{script}</script>"
        "</body></html>"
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
    extra_files: list[Path] | None = None,
) -> dict:
    """Resend on port 443 when the key is set. SMTP is only the fallback."""
    env = _mail_env(environ)
    api_key = str(env.get("RESEND_API_KEY") or "").strip()
    if api_key:
        return _send_via_resend(html, images, smtp_config, subject, env, api_key, http_client, extra_files)
    _send_via_smtp(html, images, smtp_config, smtp_factory, subject, extra_files)
    return {"ok": True, "provider": "smtp", "status_code": None, "message_id": ""}


def _send_via_resend(html, images, smtp_config, subject, env, api_key, http_client, extra_files) -> dict:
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
                "content_type": "image/png",
            }
        )
    for extra in extra_files or []:
        attachments.append(
            {
                "filename": _resend_attachment_filename(extra),
                "content": base64.b64encode(extra.read_bytes()).decode("ascii"),
                "content_type": _attachment_type(extra),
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


def _send_via_smtp(html, images, smtp_config, smtp_factory, subject, extra_files) -> None:
    """Hand the message to the injected SMTP factory. The password is not logged."""
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = smtp_config.get("user") or "trading-bot@localhost"
    message["To"] = smtp_config["recipient"]
    message.set_content("End of day report")
    message.add_alternative(html, subtype="html")
    for image in images:
        message.add_attachment(image.read_bytes(), maintype="image", subtype="png", filename=image.name)
    for extra in extra_files or []:
        filename = _resend_attachment_filename(extra)
        if _attachment_type(extra).startswith("text/html"):
            message.add_attachment(
                extra.read_bytes(),
                maintype="text",
                subtype="html",
                filename=filename,
                params={"charset": "utf-8"},
            )
        else:
            message.add_attachment(extra.read_bytes(), maintype="application", subtype="octet-stream", filename=filename)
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
    quotes_by_symbol: dict | None = None,
) -> str | None:
    if not eod_ready(now, settings.trading_hours.timezone):
        return None
    chart_dir.mkdir(parents=True, exist_ok=True)
    images = []
    for trade in trades:
        bars = bars_by_symbol.get(trade["symbol"])
        if bars is None or getattr(bars, "empty", False):
            continue
        quotes = (quotes_by_symbol or {}).get(trade["symbol"])
        images.append(
            render_trade_png(bars, trade, chart_dir / f"{trade['symbol']}-{trade['trade_id']}.png", quotes)
        )
    selected = _merge_watchlist(_watchlist_from_db(conn, day), watchlist)
    closed = _closed_trades(conn, day)
    audit = reality_audit(conn, day)
    health = log_health(log_text)
    lessons = journal_lessons(conn, day)
    notes = _quote_gap_notes(trades, bars_by_symbol, quotes_by_symbol)
    html = build_html(day, selected, audit, health, lessons, trades=closed, images=images, quote_notes=notes)
    interactive_body = build_interactive_html(
        day,
        selected,
        audit,
        health,
        lessons,
        closed,
        bars_by_symbol,
        trades,
        quotes_by_symbol,
        notes,
    )
    interactive = interactive_attachment_path(chart_dir, day)
    interactive.write_text(interactive_body, encoding="utf-8")
    (chart_dir / INTERACTIVE_NAME).write_text(interactive_body, encoding="utf-8")
    send_report(
        html,
        images,
        smtp_config,
        smtp_factory,
        subject=subject,
        environ=environ,
        http_client=http_client,
        extra_files=[interactive],
    )
    return html


def _attachment_type(path: Path) -> str:
    if path.suffix.lower() in (".html", ".htm"):
        return "text/html; charset=utf-8"
    return "application/octet-stream"


def _resend_attachment_filename(path: Path) -> str:
    return path.name


def interactive_attachment_path(chart_dir: Path, day) -> Path:
    """On-disk path used for the interactive attachment (dated filename)."""
    return chart_dir / f"eod-{day.isoformat()}-interactive-report.html"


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


def _watchlist_from_db(conn, day) -> list[dict]:
    rows = conn.execute(
        """
        SELECT symbol, similarity_score, allocated_capital, selection_reason_json
        FROM daily_watchlist
        WHERE date = ?
        ORDER BY similarity_score DESC
        """,
        (day.isoformat(),),
    ).fetchall()
    return [dict(row) for row in rows]


def _merge_watchlist(stored: list[dict], selected: list[dict]) -> list[dict]:
    by_symbol = {row["symbol"]: row for row in stored}
    if not selected:
        return stored
    merged = []
    for item in selected:
        base = dict(by_symbol.get(item.get("symbol"), {}))
        for key, value in item.items():
            if value is None:
                continue
            base[key] = value
        if item.get("symbol") in by_symbol and "selection_reason_json" not in item:
            base["selection_reason_json"] = by_symbol[item["symbol"]].get("selection_reason_json")
        base.setdefault("symbol", item.get("symbol"))
        merged.append(base)
    return merged


def _closed_trades(conn, day) -> list[dict]:
    rows = conn.execute(
        """
        SELECT trade_id, symbol, mode, side, qty, entry_price, exit_price, pnl_usd
        FROM trades
        WHERE date = ? AND exit_time IS NOT NULL
        ORDER BY symbol, trade_id
        """,
        (day.isoformat(),),
    ).fetchall()
    return [dict(row) for row in rows]


def _trade_section(trades: list[dict] | None) -> str:
    if trades is None:
        return ""
    if not trades:
        return "<h2>Closed trades</h2><p>none</p>"
    rows = "".join(_trade_row(trade) for trade in trades)
    return (
        "<h2>Closed trades</h2>"
        "<table><tr><th>Symbol</th><th>Mode</th><th>Side</th><th>Qty</th><th>Entry</th>"
        f"<th>Exit</th><th>PnL $</th><th>PnL %</th></tr>{rows}</table>"
        f"<p>{_esc(_day_line(trades))}</p>"
    )


def _trade_row(trade: dict) -> str:
    money, percent = _pnl_parts(trade)
    qty = trade.get("qty")
    qty_text = "qty missing" if qty is None else _esc(qty)
    return (
        f"<tr><td>{_esc(trade.get('symbol'))}</td><td>{_esc(trade.get('mode'))}</td>"
        f"<td>{_esc(trade.get('side'))}</td><td>{qty_text}</td>"
        f"<td>{_esc(_price_label(trade.get('entry_price')))}</td>"
        f"<td>{_esc(_price_label(trade.get('exit_price')))}</td>"
        f"<td>{_esc(money)}</td><td>{_esc(percent)}</td></tr>"
    )


def _pnl_parts(trade: dict) -> tuple[str, str]:
    pnl = trade.get("pnl_usd")
    money = "not stored" if pnl is None else _money(pnl)
    qty = trade.get("qty")
    entry = trade.get("entry_price")
    if qty is None:
        return money, "qty missing"
    if entry is None:
        return money, "entry price missing"
    notional = float(entry) * float(qty)
    if notional == 0 or pnl is None:
        return money, "not stored"
    return money, _pct(float(pnl) / notional * 100.0)


def _day_line(trades: list[dict]) -> str:
    book = [trade for trade in trades if str(trade.get("mode") or "") in {"paper", "live"}]
    if not book:
        return "Day PnL was not computed because no paper or live trade closed."
    if any(trade.get("pnl_usd") is None for trade in book):
        return "Day dollar PnL was not computed because a closed trade has no pnl_usd."
    total = sum(float(trade["pnl_usd"]) for trade in book)
    missing = [str(trade.get("symbol") or "unknown") for trade in book if trade.get("qty") is None]
    if missing:
        return (
            f"Day PnL {_money(total)}. "
            f"Day percent was not computed because qty is missing for {', '.join(missing)}."
        )
    missing_entry = [str(trade.get("symbol") or "unknown") for trade in book if trade.get("entry_price") is None]
    if missing_entry:
        return (
            f"Day PnL {_money(total)}. "
            f"Day percent was not computed because entry price is missing for {', '.join(missing_entry)}."
        )
    notional = sum(float(trade["entry_price"]) * float(trade["qty"]) for trade in book)
    if notional == 0:
        return f"Day PnL {_money(total)}. Day percent was not computed because entry notional is zero."
    percent = total / notional * 100.0
    return (
        f"Day PnL {_money(total)} ({_pct(percent)}). "
        "Percent is trade PnL divided by entry notional (price x qty)."
    )


def _watchlist_row(item: dict) -> str:
    metrics = item.get("metrics") or {}
    return (
        f"<tr><td>{_esc(item.get('symbol'))}</td>"
        f"<td>{_esc(_similarity(item.get('similarity_score')))}</td>"
        f"<td>{_esc(_capital(item.get('allocated_capital')))}</td>"
        f"<td>{_esc(_metric(metrics, 'adr_pct', 2, '%'))}</td>"
        f"<td>{_esc(_metric(metrics, 'atr_5m_pct', 2, '%'))}</td>"
        f"<td>{_esc(_metric(metrics, 'spread_pct', 4, '%'))}</td>"
        f"<td>{_esc(_metric(metrics, 'dollar_volume', 0, '', commas=True))}</td>"
        f"<td>{_esc(_metric(metrics, 'price', 2, '', commas=True))}</td>"
        f"<td>{_esc(item.get('why'))}</td></tr>"
    )


def _image_html(images: list[Path]) -> str:
    if not images:
        return "<p>No trade charts for this session.</p>"
    parts = []
    for image in images:
        alt = f"{image.stem} candles, volume, entry, exit, and trailing stop"
        parts.append(f'<p><img src="cid:{_esc(image.stem)}" alt="{_esc(alt)}"></p>')
    parts.append(
        "<p>PNG charts in this email show candles, volume, the entry, the exit, the trailing stop, "
        "and bid and ask where quotes were stored. The lighter band is the time the trade was open.</p>"
        "<p>The attached interactive report (.html) is a web page for zoom, pan, and hover. "
        "Mail previews (Gmail included) show attached web pages as code, so download it "
        "and open the saved file in a browser.</p>"
    )
    return "".join(parts)


def _enrich(item: dict) -> dict:
    parsed = _reason(item.get("selection_reason_json"))
    metrics = {}
    if isinstance(item.get("metrics"), dict):
        metrics.update(item["metrics"])
    stored = parsed.get("metrics")
    if isinstance(stored, dict):
        for key, value in stored.items():
            metrics.setdefault(key, value)
    if not _metrics_present(metrics) and parsed.get("breakdown"):
        metrics.update(_parse_breakdown(str(parsed["breakdown"])))
    why = item.get("why") or parsed.get("why") or _why_from_metrics(item.get("symbol"), metrics)
    item["metrics"] = metrics
    item["why"] = why
    return item


def _reason(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return loaded if isinstance(loaded, dict) else {}
    return {}


def _parse_breakdown(text: str) -> dict:
    found = {}
    for key, pattern in _BREAKDOWN_FIELDS:
        match = pattern.search(text)
        if match:
            found[key] = float(match.group(1).replace(",", ""))
    return found


def _metrics_present(metrics: dict) -> bool:
    return any(metrics.get(key) is not None for key, _pattern in _BREAKDOWN_FIELDS)


def _why_from_metrics(symbol, metrics: dict) -> str:
    name = symbol or "This name"
    if not _metrics_present(metrics):
        return f"{name}: DNA metrics were not stored."
    return (
        f"{name} passed the DNA filters. "
        f"ADR {_metric(metrics, 'adr_pct', 2, '%')}, "
        f"5-minute ATR {_metric(metrics, 'atr_5m_pct', 2, '%')}, "
        f"spread {_metric(metrics, 'spread_pct', 4, '%')}, "
        f"dollar volume {_metric(metrics, 'dollar_volume', 0, '', commas=True)}, "
        f"price {_metric(metrics, 'price', 2, '', commas=True)}."
    )


def _chart_specs(bars_by_symbol: dict, trades: list[dict], quotes_by_symbol: dict | None = None) -> list[dict]:
    import pandas as pd

    specs = []
    used: set[str] = set()
    for index, trade in enumerate(trades):
        bars = bars_by_symbol.get(trade.get("symbol"))
        if bars is None or getattr(bars, "empty", True):
            continue
        frame = bars.copy()
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        frame = frame.sort_values("timestamp")
        candles = []
        volume = []
        seen: set[int] = set()
        for row in frame.to_dict("records"):
            stamp = int(_as_utc(row["timestamp"]).timestamp())
            if stamp in seen:
                continue
            seen.add(stamp)
            open_ = float(row["open"])
            close = float(row["close"])
            candles.append(
                {
                    "time": stamp,
                    "open": open_,
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": close,
                }
            )
            volume.append(
                {
                    "time": stamp,
                    "value": float(row.get("volume") or 0),
                    "color": "#26a69a" if close >= open_ else "#ef5350",
                }
            )
        if not candles:
            continue
        stops = _stop_series(frame, trade)
        markers = []
        if trade.get("entry_time") is not None and trade.get("entry_price") is not None:
            markers.append(
                {
                    "time": _snap(candles, trade["entry_time"]),
                    "position": "belowBar",
                    "color": "#15803d",
                    "shape": "arrowUp",
                    "text": f"Entry {float(trade['entry_price']):.2f}",
                }
            )
        if trade.get("exit_time") is not None and trade.get("exit_price") is not None:
            markers.append(
                {
                    "time": _snap(candles, trade["exit_time"]),
                    "position": "aboveBar",
                    "color": "#b91c1c",
                    "shape": "arrowDown",
                    "text": f"Exit {float(trade['exit_price']):.2f}",
                }
            )
        markers.sort(key=lambda item: item["time"])
        bid_line, ask_line = _quote_series(frame["timestamp"], (quotes_by_symbol or {}).get(trade.get("symbol")))
        specs.append(
            {
                "id": _chart_id(trade, index, used),
                "symbol": str(trade.get("symbol") or ""),
                "candles": candles,
                "volume": volume,
                "stops": stops,
                "markers": markers,
                "open": _open_band(candles, trade),
                "bid": bid_line,
                "ask": ask_line,
            }
        )
    return specs


def _quote_gap_notes(trades: list[dict], bars_by_symbol: dict, quotes_by_symbol: dict | None) -> list[str]:
    notes = []
    seen: set[str] = set()
    for trade in trades:
        symbol = str(trade.get("symbol") or "")
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        bars = bars_by_symbol.get(symbol)
        if bars is None or getattr(bars, "empty", True) or "timestamp" not in bars.columns:
            notes.append(f"{symbol} had no stored minute bars for this day, so its chart was not drawn.")
            continue
        if _aligned_bid_ask(bars["timestamp"], (quotes_by_symbol or {}).get(symbol)) is None:
            notes.append(f"{symbol} lacked quotes, so bid and ask were not drawn.")
    return notes


def _bid_ask_on_index(index, quotes):
    return _aligned_bid_ask(list(index), quotes)


def _quote_series(stamps, quotes) -> tuple[list[dict], list[dict]]:
    aligned = _aligned_bid_ask(stamps, quotes)
    if aligned is None:
        return [], []
    bids, asks = aligned
    bid_line = []
    ask_line = []
    for stamp, bid, ask in zip(stamps, bids, asks):
        if isinstance(bid, float) and math.isnan(bid):
            continue
        unix = int(_as_utc(stamp).timestamp())
        point_bid = {"time": unix, "value": round(float(bid), 4)}
        point_ask = {"time": unix, "value": round(float(ask), 4)}
        if bid_line and bid_line[-1]["time"] == unix:
            bid_line[-1] = point_bid
            ask_line[-1] = point_ask
            continue
        bid_line.append(point_bid)
        ask_line.append(point_ask)
    return bid_line, ask_line


def _aligned_bid_ask(stamps, quotes):
    """Last quote at or before each bar, within 90 seconds. None when nothing lands."""
    import pandas as pd

    if quotes is None or getattr(quotes, "empty", True):
        return None
    if not {"timestamp", "bid", "ask"}.issubset(set(quotes.columns)):
        return None
    right = quotes.loc[:, ["timestamp", "bid", "ask"]].dropna(subset=["bid", "ask"]).copy()
    if right.empty:
        return None
    right["timestamp"] = pd.to_datetime(right["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    right = right.sort_values("timestamp")
    left = pd.DataFrame({"timestamp": pd.to_datetime(list(stamps), utc=True).astype("datetime64[ns, UTC]")})
    left["_order"] = range(len(left))
    merged = pd.merge_asof(
        left.sort_values("timestamp"),
        right,
        on="timestamp",
        direction="backward",
        tolerance=pd.Timedelta(seconds=90),
    ).sort_values("_order")
    bids: list[float] = []
    asks: list[float] = []
    found = False
    for bid, ask in zip(merged["bid"], merged["ask"]):
        if pd.isna(bid) or pd.isna(ask):
            bids.append(math.nan)
            asks.append(math.nan)
            continue
        bids.append(float(bid))
        asks.append(float(ask))
        found = True
    if not found:
        return None
    return bids, asks


def _stop_series(frame, trade: dict) -> list[dict]:
    points = trade.get("stops")
    if not points:
        if trade.get("entry_price") is None:
            return []
        points = [(frame["timestamp"].iloc[0], trade["entry_price"])]
    values = _stepped(frame["timestamp"], points, trade.get("exit_time"))
    stops = []
    for stamp, value in zip(frame["timestamp"], values):
        if isinstance(value, float) and math.isnan(value):
            continue
        unix = int(_as_utc(stamp).timestamp())
        if stops and stops[-1]["time"] == unix:
            stops[-1]["value"] = float(value)
            continue
        stops.append({"time": unix, "value": float(value)})
    return stops


def _chart_id(trade: dict, index: int, used: set[str]) -> str:
    raw = str(trade.get("trade_id") or trade.get("symbol") or index)
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in raw)
    base = f"chart-{cleaned or index}"
    candidate = base
    suffix = 2
    while candidate in used:
        candidate = f"{base}-{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _open_band(candles: list[dict], trade: dict) -> dict | None:
    """Candle positions of the entry and the exit (the last candle while the trade is open)."""
    if trade.get("entry_time") is None:
        return None
    times = [row["time"] for row in candles]
    start = times.index(_snap(candles, trade["entry_time"]))
    end = times.index(_snap(candles, trade["exit_time"])) if trade.get("exit_time") is not None else len(times) - 1
    return {"from": start, "to": max(start, end)}


def _chart_library_tag() -> str:
    try:
        source = CHART_LIBRARY.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(
            f"EOD interactive report requires vendored chart library at {CHART_LIBRARY}; "
            "deploy live_trader/vendor/lightweight-charts.standalone.production.js"
        ) from exc
    if "LightweightCharts" not in source and "lightweight-charts" not in source.lower():
        raise RuntimeError(f"Chart vendor at {CHART_LIBRARY} does not look like Lightweight Charts")
    return "<script>" + source.replace("</script", "<\\/script") + "</script>"


def _snap(candles: list[dict], stamp) -> int:
    target = int(_as_utc(stamp).timestamp())
    return min((row["time"] for row in candles), key=lambda item: abs(item - target))


def _series(size: int, index: int | None, price) -> list[float]:
    values = [math.nan] * size
    if index is None or price is None:
        values[0] = math.nan
        return values
    values[index] = float(price)
    return values


def _stepped(index, stops: list[tuple], until=None) -> list[float]:
    """The stop in force at each bar, ending at `until` (the exit). Stamps mix UTC offsets, so sort by instant."""
    values = [math.nan] * len(index)
    if not stops:
        values[0] = math.nan
        return values
    ordered = sorted(stops, key=lambda item: _as_utc(item[0]))
    end = _as_utc(until) if until is not None else None
    cursor = 0
    current = math.nan
    for position, stamp in enumerate(index):
        moment = _as_utc(stamp)
        while cursor < len(ordered) and _as_utc(ordered[cursor][0]) <= moment:
            current = float(ordered[cursor][1])
            cursor += 1
        values[position] = math.nan if end is not None and moment > end else current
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


def _money(value: float) -> str:
    number = float(value)
    sign = "+" if number > 0 else "-" if number < 0 else ""
    return f"{sign}${abs(number):,.2f}"


def _pct(value: float) -> str:
    number = float(value)
    sign = "+" if number > 0 else "-" if number < 0 else ""
    return f"{sign}{abs(number):.2f}%"


def _price_label(value) -> str:
    if value is None:
        return "not stored"
    return f"{float(value):,.2f}"


def _similarity(value) -> str:
    if value is None:
        return "not stored"
    return f"{float(value):.2f}"


def _capital(value) -> str:
    if value is None:
        return "not stored"
    return f"${float(value):,.0f}"


def _metric(metrics: dict, key: str, digits: int, suffix: str, commas: bool = False) -> str:
    if key not in metrics or metrics[key] is None:
        return "not stored"
    number = float(metrics[key])
    if commas and digits == 0:
        text = f"{number:,.0f}"
    elif commas:
        text = f"{number:,.{digits}f}"
    else:
        text = f"{number:.{digits}f}"
    return text + suffix


def _esc(value) -> str:
    text = "" if value is None else str(value)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
