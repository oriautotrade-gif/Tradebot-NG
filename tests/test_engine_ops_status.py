"""Dashboard must expose engine_boot for restart polling."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from web_dashboard.app import _engine_ops_status, create_app


def test_engine_ops_status_includes_engine_boot(tmp_path: Path):
    db_parent = tmp_path / "db"
    db_parent.mkdir()
    status_path = db_parent / "engine_status.json"
    status_path.write_text(
        json.dumps(
            {
                "updated_at": "2026-12-16T12:00:00+00:00",
                "engine_boot": {"pid": 12345, "started_at": "2026-12-16T12:00:00+00:00"},
            }
        ),
        encoding="utf-8",
    )
    target = tmp_path / "settings.yaml"
    shutil.copy(Path("config/settings.yaml.example"), target)
    app = create_app(settings_path=target, db_path=db_parent / "trading.db", halt_path=tmp_path / "halt")
    ops = _engine_ops_status(app)
    assert ops["engine_boot"]["pid"] == 12345