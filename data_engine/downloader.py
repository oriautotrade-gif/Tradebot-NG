"""SIP bar and quote cache. Quotes are reduced to one snapshot per second."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import dotenv_values
from zoneinfo import ZoneInfo

from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockQuotesRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetCalendarRequest

from config.config_manager import DEFAULT_SETTINGS_PATH, Settings, load_settings
from utils.logger import default_log_dir, emit_log

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data_cache"
CACHE_RETENTION_DAYS = 30
QUOTE_CHUNK_MINUTES = 5
QUOTE_REQUEST_TIMEOUT_SEC = 90.0
PREFETCH_SYMBOL_TIMEOUT_SEC = 12 * 60
BARS_SUFFIX = "_bars.parquet"
QUOTES_SUFFIX = "_quotes_1s.parquet"
PICK_QUOTES_SUFFIX = "_quotes_pick.parquet"
_KIND_SUFFIX = {
    "bars": BARS_SUFFIX,
    "quotes": QUOTES_SUFFIX,
    "quotes_1s": QUOTES_SUFFIX,
    "quotes_pick": PICK_QUOTES_SUFFIX,
}
QUOTE_COLUMNS = ["timestamp", "bid", "ask", "bid_size", "ask_size", "mid_price", "spread_pct"]
BAR_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "vwap", "trade_count"]


@dataclass(frozen=True)
class Session:
    day: date
    start: datetime
    end: datetime


@dataclass
class DownloadReport:
    fetched: list[tuple[str, date]] = field(default_factory=list)
    cached: list[tuple[str, date]] = field(default_factory=list)


def resolve_feed(name: str | None) -> DataFeed:
    token = (name or "sip").strip().lower()
    try:
        return DataFeed(token)
    except ValueError:
        return DataFeed.SIP


def resample_quotes_1s(frame: pd.DataFrame) -> pd.DataFrame:
    """Last quote inside each UTC second. Equal timestamps keep input order."""
    if frame.empty:
        return pd.DataFrame(columns=QUOTE_COLUMNS)
    ordered = frame.sort_values("timestamp", kind="mergesort")
    # An empty quote chunk is an object column. Concatenating it with real
    # timestamps drops the datetime dtype, and .dt then raises.
    ordered = ordered.assign(timestamp=pd.to_datetime(ordered["timestamp"], utc=True))
    seconds = ordered["timestamp"].dt.floor("s")
    last = ordered.assign(_second=seconds).groupby("_second", sort=True).tail(1)
    bid = last["bid"].astype(float)
    ask = last["ask"].astype(float)
    mid = (bid + ask) / 2.0
    spread = ((ask - bid) / mid * 100.0).where(mid > 0)
    out = pd.DataFrame(
        {
            "timestamp": last["_second"].to_numpy(),
            "bid": bid.to_numpy(),
            "ask": ask.to_numpy(),
            "bid_size": last["bid_size"].astype(float).to_numpy(),
            "ask_size": last["ask_size"].astype(float).to_numpy(),
            "mid_price": mid.to_numpy(),
            "spread_pct": spread.to_numpy(),
        }
    )
    return out.sort_values("timestamp", kind="mergesort").reset_index(drop=True)


class DataDownloader:
    """Paper-key historical client. Missing cache files are the only network reads."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        settings_path: Path | None = None,
        env_path: Path | None = None,
        log_dir: Path | None = None,
        data_client: object | None = None,
        trading_client: object | None = None,
        feed: DataFeed | None = None,
        retry_sleep: float = 1.0,
        on_quote_chunk: Callable[[str, date, int, int], None] | None = None,
        quote_request_timeout_sec: float = QUOTE_REQUEST_TIMEOUT_SEC,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        self.settings_path = Path(settings_path) if settings_path is not None else DEFAULT_SETTINGS_PATH
        self.settings: Settings = load_settings(self.settings_path)
        self.log_dir = Path(log_dir) if log_dir is not None else default_log_dir()
        self.retry_sleep = retry_sleep
        self.on_quote_chunk = on_quote_chunk
        self.quote_request_timeout_sec = quote_request_timeout_sec
        self.api_calls = 0
        self._key = ""
        self._secret = ""
        env_file = Path(env_path) if env_path is not None else PROJECT_ROOT / ".env"
        if data_client is None or trading_client is None or feed is None:
            env = dotenv_values(env_file)
            self._key = (env.get("ALPACA_PAPER_API_KEY") or "").strip()
            self._secret = (env.get("ALPACA_PAPER_SECRET_KEY") or "").strip()
            if not self._key or not self._secret:
                raise RuntimeError("paper Alpaca keys are missing")
            if feed is None:
                feed = resolve_feed(env.get("ALPACA_DATA_FEED"))
        self.feed = feed or DataFeed.SIP
        self.data_client = data_client or StockHistoricalDataClient(
            self._key,
            self._secret,
            raw_data=True,
        )
        self.trading_client = trading_client or TradingClient(self._key, self._secret, paper=True)

    def cached_dates(self, symbol: str, kind: str) -> set[date]:
        folder = self.cache_dir / symbol.upper()
        suffix = _KIND_SUFFIX[kind]
        if not folder.is_dir():
            return set()
        found: set[date] = set()
        for path in folder.glob(f"*{suffix}"):
            stamp = path.name[: -len(suffix)]
            try:
                found.add(date.fromisoformat(stamp))
            except ValueError:
                continue
        return found

    def ensure(self, symbols: list[str], sessions: list[Session]) -> DownloadReport:
        report = DownloadReport()
        for symbol in symbols:
            name = symbol.upper()
            for session in sessions:
                have_bars = session.day in self.cached_dates(name, "bars")
                have_quotes = session.day in self.cached_dates(name, "quotes_1s")
                if have_bars and have_quotes:
                    report.cached.append((name, session.day))
                    continue
                if not have_bars:
                    self._write_parquet(self._fetch_bars(name, session), self._path(name, session.day, "bars"))
                if not have_quotes:
                    self._write_parquet(self._fetch_quotes(name, session), self._path(name, session.day, "quotes"))
                report.fetched.append((name, session.day))
        return report

    def ensure_pick(self, symbols: list[str], sessions: list[Session]) -> DownloadReport:
        """Minute bars and one quote per session.

        The 1-second tape is left for the optimizer. A day that already has that
        tape is reused and not sampled again.
        """
        report = DownloadReport()
        for symbol in symbols:
            name = symbol.upper()
            for session in sessions:
                have_bars = session.day in self.cached_dates(name, "bars")
                have_tape = session.day in self.cached_dates(name, "quotes_1s")
                have_sample = session.day in self.cached_dates(name, "quotes_pick")
                if have_bars and (have_tape or have_sample):
                    report.cached.append((name, session.day))
                    continue
                if not have_bars:
                    self._write_parquet(self._fetch_bars(name, session), self._path(name, session.day, "bars"))
                if not have_tape and not have_sample:
                    self._write_parquet(
                        self._fetch_pick_quote(name, session),
                        self._path(name, session.day, "quotes_pick"),
                    )
                report.fetched.append((name, session.day))
        return report

    def load_bars(self, symbol: str, day: date) -> pd.DataFrame:
        return pd.read_parquet(self._path(symbol.upper(), day, "bars"))

    def load_quotes(self, symbol: str, day: date) -> pd.DataFrame:
        return pd.read_parquet(self._path(symbol.upper(), day, "quotes"))

    def session_for_day(self, day: date, now: datetime | None = None) -> Session:
        """Calendar open to close, or open through now when the session is still in progress."""
        tz = ZoneInfo(self.settings.trading_hours.timezone)
        moment = now or datetime.now(tz)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=tz)
        else:
            moment = moment.astimezone(tz)
        calendar = self._call(
            "CAL",
            "calendar",
            lambda: self.trading_client.get_calendar(GetCalendarRequest(start=day, end=day)),
        )
        if not calendar:
            raise RuntimeError(f"no calendar session for {day.isoformat()}")
        opened = calendar[0].open.replace(tzinfo=tz).astimezone(timezone.utc)
        closed = calendar[0].close.replace(tzinfo=tz).astimezone(timezone.utc)
        end = closed if moment.astimezone(tz).date() > day or moment >= calendar[0].close.replace(tzinfo=tz) else moment.astimezone(timezone.utc)
        if end <= opened:
            end = opened + timedelta(seconds=1)
        return Session(day, opened, end)

    def ensure_symbol_day(self, symbol: str, day: date, now: datetime | None = None) -> DownloadReport:
        """Minute bars and the 1-second quote tape for one symbol and session into the cache."""
        name = symbol.upper()
        have_bars = day in self.cached_dates(name, "bars")
        have_quotes = day in self.cached_dates(name, "quotes_1s")
        if have_bars and have_quotes:
            report = DownloadReport()
            report.cached.append((name, day))
            return report
        session = self.session_for_day(day, now)
        return self.ensure([name], [session])

    def recent_sessions(self, count: int, now: datetime | None = None) -> list[Session]:
        tz = ZoneInfo(self.settings.trading_hours.timezone)
        moment = now or datetime.now(tz)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=tz)
        start = moment.date() - timedelta(days=count * 3 + 14)
        calendar = self._call(
            "CAL",
            "calendar",
            lambda: self.trading_client.get_calendar(GetCalendarRequest(start=start, end=moment.date())),
        )
        sessions: list[Session] = []
        for day in calendar:
            opened = day.open.replace(tzinfo=tz)
            closed = day.close.replace(tzinfo=tz)
            if closed <= moment:
                sessions.append(
                    Session(day.date, opened.astimezone(timezone.utc), closed.astimezone(timezone.utc))
                )
        if len(sessions) < count:
            raise RuntimeError(f"found {len(sessions)} completed sessions, need {count}")
        return sessions[-count:]

    def purge_older_than(self, days: int = CACHE_RETENTION_DAYS, today: date | None = None) -> list[Path]:
        """Delete cached sessions whose filename date is older than `days`."""
        cutoff = (today or datetime.now(timezone.utc).date()) - timedelta(days=days)
        removed: list[Path] = []
        if not self.cache_dir.exists():
            return removed
        for path in self.cache_dir.glob("*/*.parquet"):
            stamp = _file_day(path.name)
            if stamp is not None and stamp < cutoff:
                path.unlink()
                removed.append(path)
        return removed

    def _fetch_bars(self, symbol: str, session: Session) -> pd.DataFrame:
        raw = self._call(
            symbol,
            "bars",
            lambda: self.data_client.get_stock_bars(
                StockBarsRequest(
                    symbol_or_symbols=symbol,
                    timeframe=TimeFrame.Minute,
                    start=session.start,
                    end=session.end,
                    feed=self.feed,
                )
            ),
        )
        frame = _bars_frame(raw.get(symbol, []))
        if frame.empty:
            raise RuntimeError(f"no bars returned for {symbol} {session.day.isoformat()}")
        return frame

    def _fetch_quotes(self, symbol: str, session: Session) -> pd.DataFrame:
        parts: list[pd.DataFrame] = []
        windows = list(_chunks(session.start, session.end, QUOTE_CHUNK_MINUTES))
        total = len(windows)
        for index, (start, end) in enumerate(windows, start=1):
            if self.on_quote_chunk is not None:
                try:
                    self.on_quote_chunk(symbol.upper(), session.day, index, total)
                except Exception:
                    pass
            raw = self._call(
                symbol,
                "quotes",
                lambda start=start, end=end: self.data_client.get_stock_quotes(
                    StockQuotesRequest(
                        symbol_or_symbols=symbol,
                        start=start,
                        end=end,
                        feed=self.feed,
                    )
                ),
            )
            part = resample_quotes_1s(_quotes_frame(raw.get(symbol, [])))
            parts.append(part)
            del raw
        if not parts:
            raise RuntimeError(f"no quote window for {symbol} {session.day.isoformat()}")
        combined = resample_quotes_1s(pd.concat(parts, ignore_index=True))
        if combined.empty:
            raise RuntimeError(f"no quotes returned for {symbol} {session.day.isoformat()}")
        return combined

    def _fetch_pick_quote(self, symbol: str, session: Session) -> pd.DataFrame:
        """One NBBO after the open. One request, not the session tape."""
        start = session.start + timedelta(minutes=15)
        if start >= session.end:
            start = session.start
        end = min(session.end, start + timedelta(minutes=1))
        if end <= start:
            end = start + timedelta(seconds=1)
        raw = self._call(
            symbol,
            "quotes",
            lambda: self.data_client.get_stock_quotes(
                StockQuotesRequest(
                    symbol_or_symbols=symbol,
                    start=start,
                    end=end,
                    limit=1,
                    feed=self.feed,
                )
            ),
        )
        frame = resample_quotes_1s(_quotes_frame(raw.get(symbol, [])))
        if frame.empty:
            raise RuntimeError(f"no pick quote for {symbol} {session.day.isoformat()}")
        return frame

    def _call(self, symbol: str, label: str, fn):
        delay = self.retry_sleep
        timeout = self.quote_request_timeout_sec if label == "quotes" else None
        for attempt in range(4):
            started = time.perf_counter()
            try:
                result = self._invoke(fn, timeout)
            except FuturesTimeoutError:
                latency_ms = (time.perf_counter() - started) * 1000
                if attempt < 3:
                    self._log(symbol, "WARNING", f"alpaca {label} request timed out", latency_ms)
                    time.sleep(delay)
                    delay *= 2
                    continue
                self._log(symbol, "ERROR", f"alpaca {label} request timed out", latency_ms)
                raise RuntimeError(f"alpaca {label} timed out after {self.quote_request_timeout_sec}s") from None
            except APIError as exc:
                latency_ms = (time.perf_counter() - started) * 1000
                status = exc.status_code
                if status in (429, 504) and attempt < 3:
                    self._log(symbol, "WARNING", f"alpaca {label} rate limit http {status}", latency_ms)
                    time.sleep(delay)
                    delay *= 2
                    continue
                self._log(symbol, "WARNING", f"alpaca {label} connection error http {status}", latency_ms)
                raise
            except (requests.ConnectionError, requests.Timeout) as exc:
                latency_ms = (time.perf_counter() - started) * 1000
                if attempt < 3:
                    self._log(symbol, "WARNING", f"alpaca {label} connection error", latency_ms)
                    time.sleep(delay)
                    delay *= 2
                    continue
                self._log(symbol, "WARNING", f"alpaca {label} connection error", latency_ms)
                raise
            else:
                latency_ms = (time.perf_counter() - started) * 1000
                self.api_calls += 1
                self._log(symbol, "INFO", f"alpaca {label}", latency_ms)
                return result
        raise RuntimeError(f"alpaca {label} retries exhausted")

    def _invoke(self, fn, timeout: float | None):
        if timeout is None or timeout <= 0:
            return fn()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(fn)
            return future.result(timeout=timeout)

    def _log(self, symbol: str, level: str, message: str, latency_ms: float) -> None:
        emit_log(
            "optimizer",
            level,
            message,
            symbol=symbol,
            latency_ms=latency_ms,
            context={"feed": self.feed.value},
            log_dir=self.log_dir,
        )

    def _path(self, symbol: str, day: date, kind: str) -> Path:
        return self.cache_dir / symbol / f"{day.isoformat()}{_KIND_SUFFIX[kind]}"

    @staticmethod
    def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        frame.to_parquet(temporary, index=False, compression="snappy")
        os.replace(temporary, path)


def _chunks(start: datetime, end: datetime, minutes: int):
    cursor = start
    step = timedelta(minutes=minutes)
    while cursor < end:
        nxt = min(cursor + step, end)
        yield cursor, nxt
        cursor = nxt


def _file_day(name: str) -> date | None:
    for suffix in (BARS_SUFFIX, QUOTES_SUFFIX, PICK_QUOTES_SUFFIX):
        if name.endswith(suffix):
            try:
                return date.fromisoformat(name[: -len(suffix)])
            except ValueError:
                return None
    return None


def _bars_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=BAR_COLUMNS)
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([row.get("t") for row in rows], utc=True, format="ISO8601"),
            "open": [row.get("o") for row in rows],
            "high": [row.get("h") for row in rows],
            "low": [row.get("l") for row in rows],
            "close": [row.get("c") for row in rows],
            "volume": [row.get("v") for row in rows],
            "vwap": [row.get("vw") for row in rows],
            "trade_count": [row.get("n") for row in rows],
        }
    )
    frame = frame.dropna(subset=["timestamp", "open", "high", "low", "close"])
    return frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True)


def _quotes_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["timestamp", "bid", "ask", "bid_size", "ask_size"])
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([row.get("t") for row in rows], utc=True, format="ISO8601"),
            "bid": [row.get("bp") for row in rows],
            "ask": [row.get("ap") for row in rows],
            "bid_size": [row.get("bs") for row in rows],
            "ask_size": [row.get("as") for row in rows],
        }
    )
    frame = frame.dropna(subset=["timestamp", "bid", "ask"])
    return frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
