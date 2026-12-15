"""Manual replay must run on real cache without unpacking errors."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.config_manager import ModeProfile, Settings, load_settings
from optimizer.manual_replay import run_manual_replay


@pytest.mark.skipif(
    not any(Path("data_cache").glob("*/*_bars.parquet")),
    reason="no session cache on this machine",
)
def test_manual_replay_runs_four_symbols_four_days():
    settings = load_settings(Path("config/settings.yaml"))
    if settings.trading_mode != "manual":
        settings = settings.model_copy(
            update={
                "trading_mode": "manual",
                "manual_profile": settings.manual_profile.model_copy(
                    update={"watchlist_symbols": ["BE", "NBIS", "AAOI", "CRCL"]}
                ),
            }
        )
    result = run_manual_replay(
        settings,
        symbols=["BE", "NBIS", "AAOI", "CRCL"],
        replay_days=4,
        cache_dir=Path("data_cache"),
        log_dir=Path("logs"),
    )
    assert len(result["symbols"]) == 4
    assert len(result["replay_days"]) == 4
    assert len(result["rows"]) == 16
    for row in result["rows"]:
        assert row.get("tape_status") in {"cached", "downloaded", "failed", "ready"}
        if row["tape_status"] == "failed":
            assert row.get("tape_detail")
    failed = [r for r in result["rows"] if r["tape_status"] == "failed"]
    assert not failed, failed