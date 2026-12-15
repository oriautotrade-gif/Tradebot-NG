"""Dashboard index HTML is not cached stale and exposes Restart engine."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from web_dashboard.app import create_app, _dashboard_index_response


def test_index_response_has_cache_headers_and_restart_button():
    response = _dashboard_index_response()
    html = response.body.decode("utf-8")
    assert "Restart engine" in html
    assert 'id="restart-engine"' in html
    assert 'id="equity"' in html
    assert 'id="win-rate"' in html
    assert 'id="cash"' not in html
    assert 'id="buying-power"' not in html
    assert response.headers.get("Cache-Control", "").startswith("no-store")
    assert response.headers.get("X-Dashboard-Build")


def test_index_route_serves_fresh_html(tmp_path: Path):
    target = tmp_path / "settings.yaml"
    shutil.copy(Path("config/settings.yaml.example"), target)
    app = create_app(
        settings_path=target,
        db_path=tmp_path / "dash.db",
        environ={"DASHBOARD_PASSWORD": "pw"},
        restarter=lambda: {"ok": True},
        halt_path=tmp_path / "halt",
    )
    client = TestClient(app)
    page = client.get("/")
    assert page.status_code == 200
    assert "Restart engine" in page.text
    assert 'id="equity"' in page.text
    assert 'id="cash"' not in page.text
    assert page.headers.get("X-Dashboard-Build")