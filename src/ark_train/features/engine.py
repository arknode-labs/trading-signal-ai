"""Causal features computed per ticker on its UTC OHLCV series."""

import numpy as np
import pandas as pd

from src.indicators.core import atr_wilder, rsi_wilder


class ArkFeatureEngine:
    def generate_features(self, bars: pd.DataFrame) -> pd.DataFrame:
        close = bars["close"]
        volume = bars["volume"]
        mean = close.rolling(20).mean()
        fast = close.ewm(span=12, adjust=False, min_periods=12).mean()
        slow = close.ewm(span=26, adjust=False, min_periods=26).mean()
        return pd.DataFrame({
            "roc_5": close.pct_change(5),
            "roc_10": close.pct_change(10),
            "rsi_14": rsi_wilder(close),
            "macd_normalized": (fast - slow) / close,
            "volume_ratio": volume / volume.rolling(20).mean(),
            "volatility_10": close.pct_change().rolling(10).std(),
            "atr_14": atr_wilder(bars["high"], bars["low"], close),
            "bb_width": 4 * close.rolling(20).std() / mean,
        }, index=bars.index).replace([np.inf, -np.inf], np.nan).shift(1)
