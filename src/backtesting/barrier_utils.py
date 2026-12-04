"""Shared barrier-checking utilities for triple-barrier exit strategy.

Provides a single source of truth for SL/TP barrier checking against
sub-bar candles, used by:
- PositionSimulator (walk-forward backtest)
- backfill_paper_trades.py (OOS validation)
- PositionManager (production executor)

SL takes priority over TP when both could trigger on the same sub-candle
(conservative assumption). Exit price is the barrier level, since
stop/limit orders fill at their set price.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd


@dataclass
class BarrierResult:
    """Result of a barrier hit on a sub-candle."""

    exit_reason: str  # "stop_loss" | "take_profit"
    exit_price: float
    exit_time: object  # pd.Timestamp, datetime, or None


# Lookup: sub-bar timeframe -> number of candles to fetch per parent bar
SUB_BAR_LIMITS: dict[str, int] = {
    "1m": 16,  # 16 * 1m = 16 minutes (for 5m primary bars)
    "5m": 16,  # 16 * 5m = 80 minutes
    "15m": 8,  # 8 * 15m = 120 minutes
    "30m": 4,  # 4 * 30m = 120 minutes
    "1h": 4,  # 4 * 1h = 4 hours (for 4h primary bars)
    "4h": 6,  # 6 * 4h = 24 hours (for 1d primary bars)
}


def check_barriers_on_candles(
    candles: Iterable[dict],
    sl_price: float,
    tp_price: float | None,
    is_long: bool,
) -> BarrierResult | None:
    """Check SL/TP barriers against an ordered sequence of sub-candles.

    Pure function with no I/O — all three simulation paths call this
    with their own data-fetching logic.

    SL takes priority when both could trigger on the same candle.
    Returns None if no barrier was hit.

    Args:
        candles: Iterable of dicts with keys: high, low, and optionally timestamp.
        sl_price: Stop-loss price level.
        tp_price: Take-profit price level (None to skip TP check).
        is_long: True for long positions, False for short.

    Returns:
        BarrierResult if a barrier was hit, None otherwise.
    """
    for candle in candles:
        high = float(candle["high"])
        low = float(candle["low"])
        ts = candle.get("timestamp")

        # Check SL first (conservative: SL takes priority over TP)
        if is_long and low <= sl_price:
            return BarrierResult("stop_loss", sl_price, ts)
        if not is_long and high >= sl_price:
            return BarrierResult("stop_loss", sl_price, ts)

        # Check TP (guard against None/zero)
        if tp_price is not None and tp_price > 0:
            if is_long and high >= tp_price:
                return BarrierResult("take_profit", tp_price, ts)
            if not is_long and low <= tp_price:
                return BarrierResult("take_profit", tp_price, ts)

    return None


def sub_bar_window_end(
    bar_start: pd.Timestamp,
    bar_seconds: int = 3600,
    sub_bar_seconds: int = 900,
) -> pd.Timestamp:
    """Upper bound for sub-candle selection within a parent bar.

    Excludes the final sub-candle whose close == next bar's open.
    For 1h bars + 15m sub-bars: 3600 - 900 = 2700s = 45 minutes.
    For 1h bars + 5m sub-bars:  3600 - 300 = 3300s = 55 minutes.

    Args:
        bar_start: Timestamp of the parent bar's open.
        bar_seconds: Duration of the parent bar in seconds (default: 3600 for 1h).
        sub_bar_seconds: Duration of sub-bar candles in seconds (default: 900 for 15m).

    Returns:
        Upper-bound timestamp for sub-candle selection (inclusive).
    """
    return bar_start + pd.Timedelta(seconds=bar_seconds - sub_bar_seconds)


# Map timeframe string to seconds
TIMEFRAME_SECONDS: dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}
