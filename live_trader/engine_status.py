"""Small JSON status file the engine writes and the dashboard reads."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

DEFAULT_STATUS_PATH = Path("data/engine_status.json")


def write_engine_status(path: Path | None, payload: dict) -> None:
    target = path or DEFAULT_STATUS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    prior = read_engine_status(path)
    prior.pop("updated_at", None)
    body = {"updated_at": datetime.now().astimezone().isoformat(), **prior, **payload}
    target.write_text(json.dumps(body, indent=2), encoding="utf-8")


def read_engine_status(path: Path | None) -> dict:
    target = path or DEFAULT_STATUS_PATH
    if not target.exists():
        return {}
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}