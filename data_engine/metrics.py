"""Shared bar and quote metrics for the calibrator and the screener."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

import pandas as pd

ATR_PERIOD = 14


@dataclass(frozen=True)
class SymbolWindowMetrics:
    symbol: str
    adr_pct: float
    atr_5m_pct: float
    median_dollar_volume: float
    average_spread_pct: float
    min_price: float
    max_price: float
    last_price: float


def adr_pct(bars: pd.DataFrame) -> float:
    """Daily range as a percent of the last close."""
    close = float(bars["close"].iloc[-1])
    if close <= 0:
        raise ValueError("close must be positive")
    return (float(bars["high"].max()) - float(bars["low"].min())) / close * 100.0


def dollar_volume(bars: pd.DataFrame) -> float:
    price = bars["vwap"] if "vwap" in bars.columns else bars["close"]
    price = price.fillna(bars["close"])
    return float((price * bars["volume"]).sum())


def average_spread_pct(quotes: pd.DataFrame) -> float:
    values = quotes["spread_pct"].dropna()
    if values.empty:
        raise ValueError("quotes have no spread")
    return float(values.mean())


def five_minute_atr_pct(bars: pd.DataFrame) -> float:
    """Wilder ATR of 5-minute bars, as a percent of the last close.

    Bins start at the first bar so a 09:30 session stays aligned.
    With fewer than 14 complete bars, this falls back to the median true range.
    """
    frame = (
        bars.sort_values("timestamp", kind="mergesort")
        .drop_duplicates("timestamp", keep="last")
        .set_index("timestamp")
    )
    ohlc = (
        frame.resample("5min", origin="start")
        .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
        .dropna(subset=["open", "high", "low", "close"])
    )
    if ohlc.empty:
        raise ValueError("no 5-minute bars")
    previous = ohlc["close"].shift(1)
    true_range = pd.concat(
        [
            ohlc["high"] - ohlc["low"],
            (ohlc["high"] - previous).abs(),
            (ohlc["low"] - previous).abs(),
        ],
        axis=1,
    ).max(axis=1)
    true_range.iloc[0] = float(ohlc["high"].iloc[0] - ohlc["low"].iloc[0])
    close = float(ohlc["close"].iloc[-1])
    if close <= 0:
        raise ValueError("close must be positive")
    if len(true_range) < ATR_PERIOD:
        return float(true_range.median() / close * 100.0)
    atr = true_range.ewm(alpha=1 / ATR_PERIOD, adjust=False, min_periods=ATR_PERIOD).mean()
    return float(atr.iloc[-1] / close * 100.0)


def metrics_for_symbol(
    symbol: str,
    daily_bars: list[pd.DataFrame],
    daily_quotes: list[pd.DataFrame],
) -> SymbolWindowMetrics:
    if not daily_bars or not daily_quotes or len(daily_bars) != len(daily_quotes):
        raise ValueError(f"{symbol} needs paired bar and quote sessions")
    adrs = [adr_pct(bars) for bars in daily_bars]
    atrs = [five_minute_atr_pct(bars) for bars in daily_bars]
    volumes = [dollar_volume(bars) for bars in daily_bars]
    spreads = [average_spread_pct(quotes) for quotes in daily_quotes]
    last = daily_bars[-1].sort_values("timestamp", kind="mergesort")
    return SymbolWindowMetrics(
        symbol=symbol,
        adr_pct=float(statistics.median(adrs)),
        atr_5m_pct=float(statistics.median(atrs)),
        median_dollar_volume=float(statistics.median(volumes)),
        average_spread_pct=float(statistics.mean(spreads)),
        min_price=min(float(bars["low"].min()) for bars in daily_bars),
        max_price=max(float(bars["high"].max()) for bars in daily_bars),
        last_price=float(last["close"].iloc[-1]),
    )


def median(values: list[float]) -> float:
    return float(statistics.median(values))
