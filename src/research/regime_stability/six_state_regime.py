"""Causal Pine-fidelity six-state market-regime labels."""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

_SMA_WINDOW: Final = 200
_SLOPE_BARS: Final = 10
_RV_WINDOW: Final = 20
_RV_MEDIAN_WINDOW: Final = 252
_MEDIAN_RANK_INDEX: Final = 125

# Leading bars whose causal label is undefined: regime_label silently defaults them
# to Chop/Lo-vol, so callers must mask positions < CAUSAL_WARMUP_BARS themselves.
CAUSAL_WARMUP_BARS: Final = max(_SMA_WINDOW + _SLOPE_BARS - 1, _RV_WINDOW + _RV_MEDIAN_WINDOW - 1)


def _nearest_rank_median(values: np.ndarray) -> float:
    """Return the Pine nearest-rank median of a complete 252-value window."""
    return float(np.partition(values, _MEDIAN_RANK_INDEX)[_MEDIAN_RANK_INDEX])


def regime_label(ohlcv: pd.DataFrame, *, bars_per_year: float = 365.0) -> pd.Series:
    """Return Pine-fidelity causal six-state labels from an OHLCV ``close`` column."""
    close = ohlcv["close"]
    sma = close.rolling(_SMA_WINDOW, min_periods=_SMA_WINDOW).mean()
    slope = sma - sma.shift(_SLOPE_BARS)

    trend_regime = pd.Series(2, index=ohlcv.index, dtype="int64")
    trend_regime[(close > sma) & (slope > 0)] = 0
    trend_regime[(close < sma) & (slope < 0)] = 1

    log_returns = np.log(close / close.shift(1))
    realized_volatility = log_returns.rolling(_RV_WINDOW, min_periods=_RV_WINDOW).std(ddof=0) * np.sqrt(bars_per_year)
    median_volatility = realized_volatility.rolling(_RV_MEDIAN_WINDOW, min_periods=_RV_MEDIAN_WINDOW).apply(
        _nearest_rank_median, raw=True
    )
    vol_regime = ((realized_volatility > median_volatility) & median_volatility.notna()).astype("int64")

    labels = trend_regime * 2 + vol_regime
    labels.name = "regime_label"
    return labels
