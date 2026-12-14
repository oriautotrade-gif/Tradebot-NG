"""Quote downloads should time out and report chunk progress."""

from __future__ import annotations

import time
from datetime import date, datetime, timezone
from unittest.mock import MagicMock

import pytest

from data_engine.downloader import DataDownloader, Session


def test_quote_call_times_out():
    engine = DataDownloader(data_client=MagicMock(), trading_client=MagicMock(), quote_request_timeout_sec=0.05)

    def slow():
        time.sleep(2)
        return {}

    with pytest.raises(RuntimeError, match="timed out"):
        engine._call("MUU", "quotes", slow)


def test_quote_chunk_callback_invoked():
    seen: list[tuple[str, date, int, int]] = []

    def on_chunk(symbol: str, day: date, chunk: int, total: int) -> None:
        seen.append((symbol, day, chunk, total))

    engine = DataDownloader(
        data_client=MagicMock(),
        trading_client=MagicMock(),
        on_quote_chunk=on_chunk,
    )
    engine.on_quote_chunk("MUU", date(2026, 12, 9), 1, 12)
    assert seen == [("MUU", date(2026, 12, 9), 1, 12)]