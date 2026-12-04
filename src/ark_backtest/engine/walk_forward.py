"""
Walk-Forward Validator for time-series backtesting.

Provides three splitting modes:
- ``single_split``: Simple train/test split (e.g., 70/30).
- ``expanding``: Growing train window with fixed-size test windows.
- ``rolling``: Fixed-size sliding window for both train and test.

All modes apply an embargo gap between train and test to prevent leakage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from src.ark_backtest.config.base import WalkForwardConfig

logger = logging.getLogger(__name__)


@dataclass
class WalkForwardFold:
    """A single train/test fold from walk-forward splitting."""

    fold_idx: int
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


class WalkForwardValidator:
    """Per-ticker time-series splitter with embargo gap.

    Usage::

        validator = WalkForwardValidator(config)
        folds = validator.split(ohlcv_df)
        for fold in folds:
            model.train(fold.train_df)
            trades = model.predict(fold.test_df)
    """

    def __init__(self, config: WalkForwardConfig) -> None:
        self.config = config

    def split(self, df: pd.DataFrame) -> list[WalkForwardFold]:
        """Split a DataFrame into walk-forward folds.

        The DataFrame must be sorted by time. If the index is a
        DatetimeIndex, it's used directly; otherwise a ``timestamp``
        column is expected.

        Args:
            df: OHLCV DataFrame for a single ticker, sorted by time.

        Returns:
            List of WalkForwardFold objects.
        """
        n = len(df)
        if n < self.config.min_train_bars + self.config.gap_bars + 10:
            logger.warning(
                "Insufficient data for walk-forward: %d bars (need >= %d)",
                n,
                self.config.min_train_bars + self.config.gap_bars + 10,
            )
            return []

        mode = self.config.mode
        if mode == "single_split":
            return self._single_split(df)
        elif mode == "expanding":
            return self._expanding(df)
        elif mode == "rolling":
            return self._rolling(df)
        else:
            raise ValueError(f"Unknown walk-forward mode: {mode!r}")

    def _get_timestamps(self, df: pd.DataFrame) -> pd.Series:
        """Extract timestamps from DataFrame index or column."""
        if isinstance(df.index, pd.DatetimeIndex):
            return df.index.to_series()
        if "timestamp" in df.columns:
            return pd.to_datetime(df["timestamp"])
        raise ValueError("DataFrame must have a DatetimeIndex or 'timestamp' column")

    def _single_split(self, df: pd.DataFrame) -> list[WalkForwardFold]:
        """Simple train/test split with embargo gap."""
        n = len(df)
        gap = self.config.gap_bars
        split_idx = int(n * self.config.train_ratio)

        train_end_idx = split_idx
        test_start_idx = split_idx + gap

        if test_start_idx >= n:
            logger.warning("Gap exceeds available data after split")
            return []

        train_df = df.iloc[:train_end_idx]
        test_df = df.iloc[test_start_idx:]

        if len(train_df) < self.config.min_train_bars:
            logger.warning(
                "Training set too small: %d bars (min: %d)",
                len(train_df),
                self.config.min_train_bars,
            )
            return []

        ts = self._get_timestamps(df)

        return [
            WalkForwardFold(
                fold_idx=0,
                train_df=train_df,
                test_df=test_df,
                train_start=ts.iloc[0],
                train_end=ts.iloc[train_end_idx - 1],
                test_start=ts.iloc[test_start_idx],
                test_end=ts.iloc[-1],
            )
        ]

    def _expanding(self, df: pd.DataFrame) -> list[WalkForwardFold]:
        """Expanding-window walk-forward: train grows, test is fixed size."""
        n = len(df)
        gap = self.config.gap_bars
        n_splits = self.config.n_splits

        # Compute test window size: divide remaining data after min_train into n_splits
        available_for_test = n - self.config.min_train_bars - gap
        if available_for_test <= 0:
            logger.warning("Not enough data for expanding walk-forward")
            return []

        test_size = available_for_test // n_splits
        if test_size < 10:
            logger.warning("Test window too small: %d bars", test_size)
            return []

        ts = self._get_timestamps(df)
        folds = []

        for i in range(n_splits):
            # Test window: slides forward
            test_end_idx = n - (n_splits - 1 - i) * test_size
            test_start_idx = test_end_idx - test_size

            # Train: everything before test minus gap
            train_end_idx = test_start_idx - gap

            if train_end_idx < self.config.min_train_bars:
                continue

            train_df = df.iloc[:train_end_idx]
            test_df = df.iloc[test_start_idx:test_end_idx]

            folds.append(
                WalkForwardFold(
                    fold_idx=i,
                    train_df=train_df,
                    test_df=test_df,
                    train_start=ts.iloc[0],
                    train_end=ts.iloc[train_end_idx - 1],
                    test_start=ts.iloc[test_start_idx],
                    test_end=ts.iloc[test_end_idx - 1],
                )
            )

        logger.info("Expanding walk-forward: %d folds from %d bars", len(folds), n)
        return folds

    def _rolling(self, df: pd.DataFrame) -> list[WalkForwardFold]:
        """Rolling-window walk-forward: fixed-size train and test windows."""
        n = len(df)
        gap = self.config.gap_bars
        n_splits = self.config.n_splits

        # Train size is fixed at min_train_bars
        train_size = self.config.min_train_bars

        # Compute available space and test window size
        total_needed = train_size + gap
        remaining = n - total_needed
        if remaining <= 0:
            logger.warning("Not enough data for rolling walk-forward")
            return []

        test_size = remaining // n_splits
        if test_size < 10:
            logger.warning("Test window too small: %d bars", test_size)
            return []

        # Step size: how much the window slides per fold
        step = test_size

        ts = self._get_timestamps(df)
        folds = []

        for i in range(n_splits):
            train_start_idx = i * step
            train_end_idx = train_start_idx + train_size
            test_start_idx = train_end_idx + gap
            test_end_idx = test_start_idx + test_size

            if test_end_idx > n:
                break

            train_df = df.iloc[train_start_idx:train_end_idx]
            test_df = df.iloc[test_start_idx:test_end_idx]

            folds.append(
                WalkForwardFold(
                    fold_idx=i,
                    train_df=train_df,
                    test_df=test_df,
                    train_start=ts.iloc[train_start_idx],
                    train_end=ts.iloc[train_end_idx - 1],
                    test_start=ts.iloc[test_start_idx],
                    test_end=ts.iloc[test_end_idx - 1],
                )
            )

        logger.info("Rolling walk-forward: %d folds from %d bars", len(folds), n)
        return folds
