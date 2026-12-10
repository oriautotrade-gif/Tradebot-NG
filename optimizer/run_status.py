"""Atomic optimizer run status for the dashboard and CLI trainer."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from utils.logger import default_log_dir

STATUS_NAME = "optimizer-run-status.json"


def status_path(log_dir: Path | None = None) -> Path:
    base = Path(log_dir) if log_dir is not None else default_log_dir()
    return base / STATUS_NAME


def read_status(log_dir: Path | None = None) -> dict[str, Any]:
    path = status_path(log_dir)
    if not path.exists():
        return {"running": False}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"running": False}
    return payload if isinstance(payload, dict) else {"running": False}


def write_status(log_dir: Path | None = None, **fields: Any) -> None:
    path = status_path(log_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    current = read_status(log_dir)
    current.update(fields)
    if current.get("running"):
        started = float(current.get("started_at") or time.time())
        current["elapsed_sec"] = round(time.time() - started, 1)
    text = json.dumps(current, sort_keys=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def mark_running(log_dir: Path | None = None, **fields: Any) -> None:
    write_status(
        log_dir,
        running=True,
        started_at=time.time(),
        finished_at=None,
        error=None,
        **fields,
    )


def mark_idle(log_dir: Path | None = None, **fields: Any) -> None:
    write_status(log_dir, running=False, finished_at=time.time(), **fields)