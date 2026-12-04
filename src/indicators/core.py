from __future__ import annotations

from typing import TypeAlias

import pandas as pd

SeriesInput: TypeAlias = pd.Series | pd.DataFrame


def _as_series(values: SeriesInput, name: str) -> pd.Series:
    if isinstance(values, pd.DataFrame):
        if len(values.columns) != 1:
            raise ValueError(f"{name} must be a single column")
        return values.iloc[:, 0]
    return values


def _true_range(high: SeriesInput, low: SeriesInput, close: SeriesInput) -> pd.Series:
    high_series = _as_series(high, "high")
    low_series = _as_series(low, "low")
    close_series = _as_series(close, "close")
    high_low = high_series - low_series
    high_close = (high_series - close_series.shift(1)).abs()
    low_close = (low_series - close_series.shift(1)).abs()
    return pd.Series(pd.concat([high_low, high_close, low_close], axis=1).max(axis=1), index=high_series.index)


def rsi_sma(close: SeriesInput, period: int = 14, *, min_periods: int | None = None) -> pd.Series:
    close_series = _as_series(close, "close")
    delta = close_series.diff()
    gain = pd.Series(delta.clip(lower=0), index=close_series.index)
    loss = pd.Series((-delta).clip(lower=0), index=close_series.index)
    window_min_periods = period if min_periods is None else min_periods
    avg_gain = pd.Series(gain.rolling(period, min_periods=window_min_periods).mean(), index=close_series.index)
    avg_loss = pd.Series(loss.rolling(period, min_periods=window_min_periods).mean(), index=close_series.index)
    total = avg_gain + avg_loss
    return (100 * avg_gain / total).mask(total.eq(0), 50.0)


def atr_sma(
    high: SeriesInput,
    low: SeriesInput,
    close: SeriesInput,
    period: int = 14,
    *,
    min_periods: int | None = None,
) -> pd.Series:
    high_series = _as_series(high, "high")
    window_min_periods = period if min_periods is None else min_periods
    return pd.Series(
        _true_range(high, low, close).rolling(period, min_periods=window_min_periods).mean(), index=high_series.index
    )


def rsi_wilder(close: SeriesInput, period: int = 14) -> pd.Series:
    close_series = _as_series(close, "close")
    delta = close_series.diff()
    gain = pd.Series(
        delta.where(delta > 0, 0).ewm(alpha=1 / period, min_periods=period).mean(), index=close_series.index
    )
    loss = pd.Series(
        (-delta.where(delta < 0, 0)).ewm(alpha=1 / period, min_periods=period).mean(), index=close_series.index
    )
    total = gain + loss
    return (100 * gain / total).mask(total.eq(0), 50.0)


def atr_wilder(high: SeriesInput, low: SeriesInput, close: SeriesInput, period: int = 14) -> pd.Series:
    high_series = _as_series(high, "high")
    return pd.Series(
        _true_range(high, low, close).ewm(alpha=1 / period, min_periods=period).mean(), index=high_series.index
    )
