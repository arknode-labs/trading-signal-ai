"""Decay weighting utilities extracted from walkforward_backtest_ark.py."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_decay_weights(entry_times: pd.Series, half_life_days: int = 365) -> np.ndarray:
    """Exponential decay: samples from half_life_days ago get 50% weight.

    Args:
        entry_times: Series of entry timestamps.
        half_life_days: Number of days for weight to decay to 50%.

    Returns:
        Array of weights in [0, 1], same length as entry_times.
    """
    max_time = entry_times.max()
    age_days = (max_time - entry_times).dt.total_seconds() / 86400
    decay_rate = np.log(2) / half_life_days
    weights = np.exp(-decay_rate * age_days)
    return np.asarray(weights)
