"""Rolling-validation helpers for TFT training.

Pure pandas/math helpers extracted so they can be unit-tested without
pulling in torch / pytorch-forecasting.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def min_rolling_val_bars(
    val_window: int,
    n_windows: int,
    encoder_length: int,
    prediction_length: int,
) -> int:
    """Minimum per-ticker bars required for rolling val N>1 to produce non-empty anchors.

    The earliest rolling anchor (k=1) lands at
        anchor_1 = max_time_idx - val_window + (val_window // n_windows)
    where max_time_idx is bounded below by the shortest-history ticker
    (see _build_rolling_val_datasets in train_tft_ark.py). If a ticker
    has fewer than `val_window - val_window/n_windows` bars, max_time_idx
    is driven negative and df_k = df[time_idx <= anchor_1] is empty,
    which crashes TimeSeriesDataSet.from_dataset with
    'cannot set a frame with no defined index and a scalar'.

    The extra `encoder_length + prediction_length` ensures each surviving
    ticker can actually form a predict sample at anchor_1.

    Returns 0 when n_windows <= 1 (classic single-anchor val; no filter needed).
    """
    if n_windows <= 1:
        return 0
    return val_window - (val_window // n_windows) + encoder_length + prediction_length


def filter_tickers_for_rolling_val(
    df: pd.DataFrame,
    val_window: int,
    n_windows: int,
    encoder_length: int,
    prediction_length: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Drop tickers with insufficient history for rolling-val N>1.

    Returns (filtered_df, dropped_ticker_list). When n_windows <= 1,
    returns df unchanged and an empty drop list.

    Assumes df has 'ticker' and 'time_idx' columns with time_idx being a
    per-ticker cumcount (0-indexed, monotonically increasing within group).
    """
    if n_windows <= 1:
        return df, []

    min_bars = min_rolling_val_bars(val_window, n_windows, encoder_length, prediction_length)
    # Use bar count (not max time_idx) because a ticker with N bars has
    # ticker_max = N-1; comparing against ticker_max would off-by-one drop
    # tickers that exactly meet the threshold.
    ticker_bars = df.groupby("ticker").size()
    keep = ticker_bars[ticker_bars >= min_bars].index.tolist()
    dropped = sorted(set(df["ticker"].unique()) - set(keep))
    if not dropped:
        return df, []
    return df[df["ticker"].isin(keep)].copy(), dropped
