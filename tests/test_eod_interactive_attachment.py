"""Guards for the self-contained EOD interactive HTML attachment."""

from __future__ import annotations

import base64
from datetime import date
from pathlib import Path

import pytest

from live_trader.eod_reporter import (
    CHART_LIBRARY,
    _attachment_type,
    _chart_library_tag,
    build_interactive_html,
    interactive_attachment_path,
)


def test_interactive_attachment_path_uses_dated_filename(tmp_path: Path):
    path = interactive_attachment_path(tmp_path, date(2026, 12, 16))
    assert path.name == "eod-2026-12-16-interactive-report.html"


def test_attachment_type_includes_charset():
    assert _attachment_type(Path("report.html")) == "text/html; charset=utf-8"


def test_chart_library_must_be_vendored():
    assert CHART_LIBRARY.is_file()
    tag = _chart_library_tag()
    assert "unpkg.com" not in tag
    assert "LightweightCharts" in tag or "lightweight-charts" in tag.lower()


def test_build_interactive_html_document(tmp_path: Path):
    health = {"broker_errors": 0, "stalls": 0}
    html = build_interactive_html(
        date(2026, 12, 16),
        [],
        [],
        health,
        [],
        [],
        {},
        [],
        {},
        [],
    )
    assert html.startswith("<!DOCTYPE html>")
    assert "unpkg.com" not in html
    assert "Lightweight Charts" in html
    out = tmp_path / "eod-2026-12-16-interactive-report.html"
    out.write_text(html, encoding="utf-8")
    roundtrip = base64.b64decode(base64.b64encode(out.read_bytes())).decode("utf-8")
    assert roundtrip == html