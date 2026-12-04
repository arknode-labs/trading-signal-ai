"""
ArkLabeler
Unified target label generation for ArkTrain.
"""

import logging

import numpy as np
import pandas as pd

from ..config.base import LabelConfig

logger = logging.getLogger(__name__)


class ArkLabeler:
    """
    Generates target labels for training.
    """

    def __init__(self, config: LabelConfig):
        """
        Initialize labeler.

        Args:
            config: LabelConfig object
        """
        self.config = config

    def generate_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate labels based on configuration.

        Args:
            df: DataFrame with 'close' price

        Returns:
            pd.DataFrame: DataFrame with 'label' column (and others if needed)
        """
        if self.config.method == "triple_barrier":
            return self._generate_triple_barrier(df)
        else:
            raise NotImplementedError(f"Labeling method {self.config.method} not implemented")

    def _generate_triple_barrier(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate Triple Barrier labels.
        """
        logger.info(f"Generating Triple Barrier labels (H={self.config.horizon}, V={self.config.volatility_window})...")

        # 1. Calculate Volatility
        # CRITICAL: Use per-period volatility (not annualized) for dynamic barriers
        # This matches the fix in train_tft.py (Session 228)
        vol = df["close"].pct_change().rolling(window=self.config.volatility_window).std()

        # 2. Apply Triple Barrier
        # We implement the logic here to be self-contained in ArkTrain
        # Robust implementation matching tft_preprocessing.py logic
        prices = df["close"]
        price_values = prices.values
        vol_values = vol.values

        # Prepare output
        out = pd.DataFrame(index=prices.index)
        labels = []

        index_len = len(prices)
        horizon = self.config.horizon
        barrier_width = self.config.barrier_width

        for i in range(index_len):
            # 1. Define Window
            current_idx = i
            end_idx = current_idx + horizon

            if end_idx >= index_len:
                labels.append(np.nan)
                continue

            # 2. Get Path (Start t+1 to t+horizon)
            # path is array of future prices
            path = price_values[current_idx + 1 : end_idx + 1]

            if len(path) == 0:
                labels.append(np.nan)
                continue

            current_price = price_values[current_idx]
            current_vol = vol_values[current_idx]

            if np.isnan(current_vol) or np.isnan(current_price):
                labels.append(np.nan)
                continue

            # 3. Dynamic Barriers
            upper_barrier = current_price * (1 + current_vol * barrier_width)
            lower_barrier = current_price * (1 - current_vol * barrier_width)

            # 4. Check First Touch
            # Create boolean masks
            hit_upper = path > upper_barrier
            hit_lower = path < lower_barrier

            # Get indices of hits
            # np.where returns tuple (array, )
            upper_indices = np.where(hit_upper)[0]
            lower_indices = np.where(hit_lower)[0]

            first_upper = upper_indices[0] if len(upper_indices) > 0 else None
            first_lower = lower_indices[0] if len(lower_indices) > 0 else None

            # Logic:
            # - If both hit, take the earliest
            # - If only one hit, take that one
            # - If neither, hit Vertical Barrier (0)

            label = 0  # Neutral default

            if first_upper is not None and first_lower is not None:
                if first_upper < first_lower:
                    label = 1  # Buy (Hit upper first)
                else:
                    label = -1  # Sell (Hit lower first)
            elif first_upper is not None:
                label = 1  # Buy
            elif first_lower is not None:
                label = -1  # Sell

            labels.append(label)

        out["label"] = labels
        return out
