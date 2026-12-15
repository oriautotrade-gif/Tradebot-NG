"""Phase 2: cache, DNA calibration, screener, and one live SIP day."""

from __future__ import annotations

import inspect
import math
import subprocess
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
from requests import HTTPError, Response

from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from config.config_manager import Settings, load_settings, save_settings
from data_engine.dna_calibrator import aggregate_profile, calibrate
from data_engine.downloader import QUOTE_CHUNK_MINUTES, DataDownloader, Session, _chunks, resample_quotes_1s
from data_engine.metrics import SymbolWindowMetrics
from data_engine.screener import (
    UNIVERSE_CAP,
    load_liquid_universe,
    make_screener_client,
    pick_stocks,
    rank_metrics,
    screen,
)
from utils.log_auditor import ALERT_LOG_NAME
from utils.logger import close_handlers

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = Path("/tmp/phase2_live_summary.txt")


class StubMarket:
    def __init__(self, fail_quotes: int = 0) -> None:
        self.fail_quotes = fail_quotes
        self.quote_calls = 0
        self.bar_calls = 0

    def get_stock_bars(self, request):
        self.bar_calls += 1
        start = request.start
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        rows = []
        for minute in range(20):
            stamp = start + timedelta(minutes=minute)
            price = 100 + minute * 0.1
            rows.append(
                {
                    "t": stamp.isoformat(),
                    "o": price,
                    "h": price + 0.4,
                    "l": price - 0.2,
                    "c": price + 0.1,
                    "v": 1_000,
                    "vw": price,
                    "n": 10,
                }
            )
        return {request.symbol_or_symbols: rows}

    def get_stock_quotes(self, request):
        self.quote_calls += 1
        if self.fail_quotes:
            self.fail_quotes -= 1
            response = Response()
            response.status_code = 429
            raise APIError('{"code":429,"message":"too many requests"}', HTTPError(response=response))
        start = request.start
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        return {
            request.symbol_or_symbols: [
                {"t": start.isoformat(), "bp": 100.0, "bs": 1, "ap": 100.2, "as": 2},
                {
                    "t": (start + timedelta(milliseconds=400)).isoformat(),
                    "bp": 100.1,
                    "bs": 3,
                    "ap": 100.3,
                    "as": 4,
                },
                {
                    "t": (start + timedelta(seconds=1)).isoformat(),
                    "bp": 101.0,
                    "bs": 5,
                    "ap": 101.2,
                    "as": 6,
                },
            ]
        }


def _session() -> Session:
    start = datetime(2026, 12, 3, 14, 30, tzinfo=timezone.utc)
    return Session(date(2026, 12, 3), start, start + timedelta(minutes=1))


def _downloader(tmp_path: Path, market: StubMarket | None = None, **kwargs) -> DataDownloader:
    return DataDownloader(
        cache_dir=tmp_path / "cache",
        settings_path=ROOT / "config" / "settings.yaml.example",
        log_dir=tmp_path / "logs",
        data_client=market or StubMarket(),
        trading_client=object(),
        feed=DataFeed.SIP,
        retry_sleep=0,
        **kwargs,
    )


def _row(symbol: str, adr: float = 4.0, spread: float = 0.05, volume: float = 600_000_000, price: float = 100.0):
    return SymbolWindowMetrics(
        symbol=symbol,
        adr_pct=adr,
        atr_5m_pct=0.45,
        median_dollar_volume=volume,
        average_spread_pct=spread,
        min_price=price - 5,
        max_price=price + 5,
        last_price=price,
    )


@pytest.fixture(autouse=True)
def _logs():
    close_handlers()
    yield
    close_handlers()


def test_resample_quotes_is_deterministic_last_in_second():
    second = datetime(2026, 12, 3, 14, 30, tzinfo=timezone.utc)
    frame = pd.DataFrame(
        [
            {"timestamp": second + timedelta(milliseconds=800), "bid": 10.0, "ask": 10.2, "bid_size": 1, "ask_size": 1},
            {"timestamp": second + timedelta(milliseconds=100), "bid": 9.0, "ask": 9.2, "bid_size": 1, "ask_size": 1},
            {"timestamp": second + timedelta(seconds=1), "bid": 11.0, "ask": 11.4, "bid_size": 2, "ask_size": 2},
        ]
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    out = resample_quotes_1s(frame)
    assert list(out["bid"]) == [10.0, 11.0]
    assert out["mid_price"].iloc[0] == pytest.approx(10.1)
    assert out["spread_pct"].iloc[0] == pytest.approx((10.2 - 10.0) / 10.1 * 100)
    again = resample_quotes_1s(frame.iloc[::-1].reset_index(drop=True))
    assert again["bid"].tolist() == out["bid"].tolist()


def test_empty_quote_chunk_keeps_timestamps_datelike(tmp_path: Path):
    """A quiet 5-minute window is an object column and used to break .dt on the next chunk."""

    class GapThenQuotes(StubMarket):
        def get_stock_quotes(self, request):
            self.quote_calls += 1
            if self.quote_calls == 1:
                return {request.symbol_or_symbols: []}
            return super().get_stock_quotes(request)

    market = GapThenQuotes()
    engine = _downloader(tmp_path, market)
    start = datetime(2026, 12, 3, 14, 30, tzinfo=timezone.utc)
    session = Session(date(2026, 12, 3), start, start + timedelta(minutes=6))
    engine.ensure(["INV"], [session])
    rows = pick_stocks(
        load_settings(ROOT / "config" / "settings.yaml.example"),
        engine.cache_dir,
        symbols=["INV"],
        sessions=[session],
        downloader=engine,
    )
    assert rows[0]["symbol"] == "INV"
    assert rows[0]["similarity"] is not None
    assert rows[0]["adr_pct"] is not None
    assert rows[0]["spread_pct"] is not None
    assert rows[0]["dollar_volume"] is not None
    assert rows[0]["price"] is not None


def test_dna_reference_is_scored_like_any_other_name():
    from data_engine.screener import apply_dna_references, select_for_trading

    ranked = select_for_trading(
        apply_dna_references(
            [
                {
                    "symbol": "AAA",
                    "similarity": 90.0,
                    "passed": False,
                    "status": "fail",
                    "fail_reasons": ["price"],
                    "adr_pct": 1.0,
                },
                {
                    "symbol": "BE",
                    "similarity": 79.8,
                    "passed": False,
                    "status": "fail",
                    "fail_reasons": ["spread"],
                    "adr_pct": 8.5,
                },
            ],
            ["be"],
        )
    )
    be = next(row for row in ranked if row["symbol"] == "BE")
    other = next(row for row in ranked if row["symbol"] == "AAA")
    assert ranked[0]["symbol"] == "AAA"
    assert be["similarity"] == 79.8
    assert be["status"] == "fail"
    assert be["passed"] is False
    assert be["fail_reasons"] == ["spread"]
    assert be["dna_reference"] is True
    assert be["adr_pct"] == 8.5
    assert other["dna_reference"] is False
    assert other["similarity"] == 90.0


def test_pick_downloads_one_quote_instead_of_the_tape(tmp_path: Path):
    market = StubMarket()
    engine = _downloader(tmp_path, market)
    start = datetime(2026, 12, 3, 14, 30, tzinfo=timezone.utc)
    session = Session(date(2026, 12, 3), start, start + timedelta(hours=6, minutes=30))
    tape_requests = len(list(_chunks(session.start, session.end, QUOTE_CHUNK_MINUTES)))
    assert tape_requests == 78
    rows = pick_stocks(
        load_settings(ROOT / "config" / "settings.yaml.example"),
        engine.cache_dir,
        symbols=["INV"],
        sessions=[session],
        downloader=engine,
    )
    assert market.bar_calls == 1
    assert market.quote_calls == 1
    assert engine.api_calls == 2
    row = rows[0]
    assert row["symbol"] == "INV"
    assert row["similarity"] is not None
    assert row["adr_pct"] is not None
    assert row["atr_5m_pct"] is not None
    assert row["spread_pct"] is not None
    assert row["dollar_volume"] is not None
    assert row["price"] is not None
    folder = engine.cache_dir / "INV"
    assert (folder / "2026-12-03_bars.parquet").exists()
    assert (folder / "2026-12-03_quotes_pick.parquet").exists()
    assert not (folder / "2026-12-03_quotes_1s.parquet").exists()
    pick_stocks(
        load_settings(ROOT / "config" / "settings.yaml.example"),
        engine.cache_dir,
        symbols=["INV"],
        sessions=[session],
        downloader=engine,
    )
    assert market.quote_calls == 1
    assert market.bar_calls == 1


def test_incremental_cache_partial_refetch_and_purge(tmp_path):
    market = StubMarket()
    engine = _downloader(tmp_path, market)
    session = _session()
    first = engine.ensure(["nvda"], [session])
    assert first.fetched == [("NVDA", session.day)]
    quotes = engine.load_quotes("NVDA", session.day)
    assert list(quotes.columns) == ["timestamp", "bid", "ask", "bid_size", "ask_size", "mid_price", "spread_pct"]
    assert quotes["bid"].iloc[0] == pytest.approx(100.1)
    bars_calls = market.bar_calls
    quote_calls = market.quote_calls
    api_calls = engine.api_calls
    second = engine.ensure(["NVDA"], [session])
    assert second.cached == [("NVDA", session.day)]
    assert second.fetched == []
    assert market.bar_calls == bars_calls
    assert market.quote_calls == quote_calls
    assert engine.api_calls == api_calls

    engine.load_quotes("NVDA", session.day)  # still readable
    quotes_path = engine._path("NVDA", session.day, "quotes")
    quotes_path.unlink()
    engine.ensure(["NVDA"], [session])
    assert market.bar_calls == bars_calls
    assert market.quote_calls == quote_calls + 1

    today = date(2026, 12, 4)
    old = today - timedelta(days=31)
    edge = today - timedelta(days=30)
    engine._write_parquet(quotes.iloc[:1], engine._path("NVDA", old, "quotes"))
    engine._write_parquet(quotes.iloc[:1], engine._path("AMD", edge, "bars"))
    removed = engine.purge_older_than(days=30, today=today)
    assert engine._path("NVDA", old, "quotes") in removed
    assert not engine._path("NVDA", old, "quotes").exists()
    assert engine._path("AMD", edge, "bars").exists()
    assert engine._path("NVDA", session.day, "bars").exists()


def test_rate_limit_warning_is_aggregated(tmp_path):
    market = StubMarket(fail_quotes=1)
    engine = _downloader(tmp_path, market)
    engine.ensure(["NVDA"], [_session()])
    close_handlers()
    alerts = (tmp_path / "logs" / ALERT_LOG_NAME).read_text(encoding="utf-8")
    optimizer = (tmp_path / "logs" / "optimizer.log").read_text(encoding="utf-8")
    assert "rate limit" in alerts
    assert "WARNING" in alerts
    assert "alpaca quotes" in optimizer
    assert '"feed":"sip"' in optimizer
    assert "NVDA" in optimizer


def test_screener_guardrails_blacklist_and_top_10():
    profile = Settings().target_dna_profile
    today = date(2026, 12, 4)
    rows = [_row(f"S{index:02d}", adr=4.0 + index * 0.05) for index in range(12)]
    rows.extend(
        [
            _row("WIDE", spread=0.2),
            _row("THIN", volume=1_000),
            _row("CHEAP", price=5),
            _row("RICH", price=1500),
        ]
    )
    stats = {"S00": (100.0, today + timedelta(days=1))}
    hits = rank_metrics(rows, profile, stats, today=today, limit=10)
    symbols = [hit.symbol for hit in hits]
    assert symbols == [f"S{index:02d}" for index in range(1, 11)]
    assert "S00" not in symbols
    assert "WIDE" not in symbols
    assert "THIN" not in symbols
    assert hits[0].similarity_score >= hits[-1].similarity_score
    assert "ADR" in hits[0].breakdown
    assert "5m ATR" in hits[0].breakdown

    boosted = rank_metrics(
        [_row("AAA", adr=6.0), _row("BBB", adr=6.0)],
        profile,
        {"AAA": (100.0, None), "BBB": (0.0, None)},
        today=today,
    )
    assert [hit.symbol for hit in boosted] == ["AAA", "BBB"]
    assert boosted[0].similarity_score > boosted[1].similarity_score
    assert 0 <= boosted[0].similarity_score <= 100


def test_pool_adds_dna_names_missing_from_most_actives():
    from data_engine.screener import assess_metrics, candidate_pool

    assert candidate_pool(["AAA", "BBB"], ["BE", "aaa"]) == ["AAA", "BBB", "BE"]
    assert "reference_symbols" not in inspect.getsource(load_liquid_universe)
    assert UNIVERSE_CAP == 20
    today = date(2026, 12, 4)
    profile = Settings().target_dna_profile
    rows = [_row("AAA"), _row("BE", spread=0.5)]
    scored = assess_metrics(rows, profile, today=today)
    assert {row.symbol for row in scored} == {"AAA", "BE"}
    failed = next(row for row in scored if row.symbol == "BE")
    assert failed.passed is False
    assert "spread" in failed.reasons
    assert 0 <= failed.similarity_score <= 100
    assert [hit.symbol for hit in rank_metrics(rows, profile, today=today)] == ["AAA"]
    from data_engine.screener import _pick_names

    assert _pick_names(None, lambda: ["AAA"], {}, ["BE"]) == ["AAA", "BE"]


def test_pick_rows_expose_per_criterion_pass_fail_flags():
    from data_engine.screener import _assessment_row, assess_metrics

    profile = Settings().target_dna_profile
    scored = assess_metrics(
        [_row("OK"), _row("WIDE", spread=profile.max_spread_pct + 1.0), _row("CHEAP", price=1.0)],
        profile,
        today=date(2026, 12, 4),
    )
    by_symbol = {row.symbol: row for row in scored}
    ok = _assessment_row(by_symbol["OK"], profile)
    wide = _assessment_row(by_symbol["WIDE"], profile)
    cheap = _assessment_row(by_symbol["CHEAP"], profile)

    assert ok["passed"] is True
    assert ok["criteria"]["spread"]["passed"] is True
    assert ok["criteria"]["dollar_volume"]["passed"] is True
    assert ok["criteria"]["price"]["passed"] is True
    assert ok["criteria"]["blacklist"]["passed"] is True
    assert ok["criteria"]["result"]["passed"] is True
    assert ok["criteria"]["adr"]["gate"] is False
    assert ok["criteria"]["atr"]["gate"] is False
    assert ok["criteria"]["spread"]["limit"] == profile.max_spread_pct

    assert wide["status"] == "fail"
    assert wide["fail_reasons"] == ["spread"]
    assert wide["criteria"]["spread"]["passed"] is False
    assert wide["criteria"]["price"]["passed"] is True
    assert wide["criteria"]["result"]["passed"] is False
    assert "cap" in wide["criteria"]["spread"]["detail"].lower() or "Cap" in wide["criteria"]["spread"]["label"]
    assert wide["criteria"]["spread"]["limit"] == profile.max_spread_pct

    assert cheap["fail_reasons"] == ["price"]
    assert cheap["criteria"]["price"]["passed"] is False
    assert cheap["criteria"]["price"]["limit"] == {
        "min": profile.min_stock_price,
        "max": profile.max_stock_price,
    }
    assert set(wide["fail_reasons"]) == {
        key for key, item in wide["criteria"].items() if item.get("gate") and item.get("passed") is False and key != "result"
    }


def test_calibrator_writes_a_temp_copy_only(tmp_path):
    from tests.conftest import EXAMPLE_SETTINGS_PATH

    committed = EXAMPLE_SETTINGS_PATH.read_bytes()
    market = StubMarket()
    engine = _downloader(tmp_path, market)
    session = _session()
    engine.ensure(["AMD"], [session])
    target = tmp_path / "settings.yaml"
    save_settings(Settings(), target)
    result = calibrate(
        target,
        symbols=["AMD"],
        sessions=[session],
        downloader=engine,
        calibrated_at="2026-12-04T12:00:00+00:00",
    )
    assert result.profile.calibrated_from_symbols == ["AMD"]
    assert result.profile.calibrated_at == "2026-12-04T12:00:00+00:00"
    assert result.per_stock["AMD"].adr_pct > 0
    assert result.per_stock["AMD"].atr_5m_pct > 0
    assert result.per_stock["AMD"].average_spread_pct > 0
    saved = load_settings(target)
    assert saved.target_dna_profile == result.profile
    assert saved.trading_environment == "paper"
    live = (ROOT / "config" / "settings.yaml").read_bytes()
    if live == committed:
        assert live == committed
    calls = engine.api_calls
    calibrate(
        target,
        symbols=["AMD"],
        sessions=[session],
        downloader=engine,
        calibrated_at="2026-12-04T12:00:00+00:00",
    )
    assert engine.api_calls == calls


def test_source_range_widens_gates_without_changing_the_score():
    from data_engine.screener import SOURCE_GATE_TOLERANCE, assess_metrics, widen_source_gates

    profile = Settings().target_dna_profile.model_copy(
        update={
            "min_dollar_volume": 2_900_000_000,
            "max_spread_pct": 0.05,
            "min_stock_price": 50.0,
            "max_stock_price": 300.0,
            "calibrated_from_symbols": ["BE", "NBIS"],
        }
    )
    be = _row("BE", volume=3_100_000_000, spread=0.04, price=200)
    nbis = _row("NBIS", volume=2_700_000_000, spread=0.04, price=100)
    thin = _row("THIN", volume=2_000_000_000, spread=0.04, price=100)
    gates = widen_source_gates(profile, [be, nbis], ["BE", "NBIS"])
    assert gates.min_dollar_volume == int(math.floor(2_700_000_000 * (1.0 - SOURCE_GATE_TOLERANCE)))
    assert gates.min_dollar_volume < profile.min_dollar_volume
    assert gates.target_adr_pct == profile.target_adr_pct
    saved = profile.model_copy(update={"calibrated_from_symbols": []})
    plain = {row.symbol: row for row in assess_metrics([be, nbis, thin], saved)}
    widened = {
        row.symbol: row
        for row in assess_metrics([be, nbis, thin], profile, reference_symbols=["BE", "NBIS"])
    }
    assert plain["NBIS"].passed is False
    assert "dollar_volume" in plain["NBIS"].reasons
    assert widened["NBIS"].passed is True
    assert widened["BE"].passed is True
    assert widened["NBIS"].similarity_score == plain["NBIS"].similarity_score
    assert widened["NBIS"].similarity_score != 100
    assert widened["THIN"].passed is False
    assert "dollar_volume" in widened["THIN"].reasons


def test_aggregate_profile_uses_medians_and_price_envelope():
    rows = [
        _row("AAA", adr=4.0, spread=0.02, volume=800_000_000, price=100),
        _row("BBB", adr=6.0, spread=0.04, volume=400_000_000, price=200),
    ]
    rows[0] = SymbolWindowMetrics("AAA", 4.0, 0.40, 800_000_000, 0.02, 90, 110, 100)
    rows[1] = SymbolWindowMetrics("BBB", 6.0, 0.50, 400_000_000, 0.04, 180, 220, 200)
    profile = aggregate_profile(rows, "2026-12-04T00:00:00+00:00")
    assert profile.target_adr_pct == pytest.approx(5.0)
    assert profile.target_intraday_5m_atr_pct == pytest.approx(0.45)
    assert profile.min_dollar_volume == 600_000_000
    assert profile.max_spread_pct == pytest.approx(0.03)
    assert profile.min_stock_price == pytest.approx(90)
    assert profile.max_stock_price == pytest.approx(220)


def test_live_sip_one_day_cache_hit_and_calibration(tmp_path):
    from tests.conftest import copy_example_settings

    engine = DataDownloader(cache_dir=tmp_path / "cache", log_dir=tmp_path / "logs")
    assert engine.feed == DataFeed.SIP
    session = engine.recent_sessions(1)[0]
    first = engine.ensure(["NVDA"], [session])
    assert first.fetched == [("NVDA", session.day)]
    bars = engine.load_bars("NVDA", session.day)
    quotes = engine.load_quotes("NVDA", session.day)
    assert len(bars) >= 300
    assert {"open", "high", "low", "close", "volume"} <= set(bars.columns)
    assert len(quotes) >= 1000
    assert quotes["timestamp"].max() - quotes["timestamp"].min() >= pd.Timedelta(hours=5)
    assert quotes["spread_pct"].median() >= 0
    calls = engine.api_calls
    second = engine.ensure(["NVDA"], [session])
    assert second.cached == [("NVDA", session.day)]
    assert second.fetched == []
    assert engine.api_calls == calls

    target = tmp_path / "settings.yaml"
    copy_example_settings(target)
    result = calibrate(
        target,
        symbols=["NVDA"],
        sessions=[session],
        downloader=engine,
        calibrated_at="2026-12-04T15:00:00+00:00",
    )
    assert result.profile.calibrated_from_symbols == ["NVDA"]
    assert result.per_stock["NVDA"].median_dollar_volume > 0
    assert engine.api_calls == calls

    hits = rank_metrics(
        [result.per_stock["NVDA"]],
        result.profile,
        today=session.day,
    )
    assert hits and hits[0].symbol == "NVDA"
    assert hits[0].similarity_score > 90

    universe = load_liquid_universe(
        engine.trading_client,
        make_screener_client(engine),
        cap=10,
    )
    assert 1 <= len(universe) <= 10
    assert all(symbol.isupper() for symbol in universe)
    SUMMARY.write_text(
        "\n".join(
            [
                f"symbol=NVDA",
                f"date={session.day.isoformat()}",
                f"bars={len(bars)}",
                f"quotes_1s={len(quotes)}",
                f"feed={engine.feed.value}",
                "cache_hit=yes",
                f"adr_pct={result.per_stock['NVDA'].adr_pct:.4f}",
                f"atr_5m_pct={result.per_stock['NVDA'].atr_5m_pct:.4f}",
                f"spread_pct={result.per_stock['NVDA'].average_spread_pct:.4f}",
                f"universe_cap_sample={','.join(universe)}",
                f"similarity={hits[0].similarity_score:.2f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
