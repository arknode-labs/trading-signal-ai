"""Lagged-momentum example strategy."""

from __future__ import annotations

import hashlib
import json

import pandas as pd

from src.ark_quant.cross_asset.contracts import MarketDataBatch, SignalStrategy
from src.ark_quant.cross_asset.strategy_params import (
    LaggedMomentumParams,
    strategy_digest_for_params,
)

_SIGNAL_COLUMNS = [
    "signal_id",
    "strategy_version",
    "instrument_id",
    "symbol",
    "asset_class",
    "venue",
    "event_time",
    "available_time",
    "direction",
    "target_weight",
    "confidence",
    "feature_value",
]


def lagged_return(close: pd.Series, lookback_bars: int) -> pd.Series:
    """At each decision timestamp, use closes through the preceding bar."""
    return close.pct_change(lookback_bars).shift(1)


class LaggedMomentumStrategy(SignalStrategy):
    """Long/cash (or long/short) momentum rule whose decision at *t* uses closes through *t-1*.

    This intentionally simple rule is a tracer bullet for the platform, not a
    claim of tradeable edge. With ``direction="long_short"`` a sufficiently
    negative lagged return opens a short (target_weight -1) instead of holding
    cash, which the simulator already prices via borrow/funding.
    """

    def __init__(
        self,
        *,
        strategy_version: str,
        lookback_bars: int = 8,
        entry_threshold: float = 0.0,
        direction: str = "long_cash",
    ) -> None:
        # Validate through the shared parameter model so the executable strategy
        # and the config-derived manifest agree on the exact canonical parameters.
        self._params = LaggedMomentumParams(
            strategy_version=strategy_version,
            lookback_bars=lookback_bars,
            entry_threshold=entry_threshold,
            direction=direction,
        )
        self.strategy_version = self._params.strategy_version
        self.lookback_bars = self._params.lookback_bars
        self.entry_threshold = float(self._params.entry_threshold)
        self.direction = self._params.direction

    @property
    def strategy_digest(self) -> str:
        return strategy_digest_for_params(self._params)

    def _point_in_time_features(self, frame: pd.DataFrame) -> pd.Series:
        """Calculate each decision from values knowable when that decision was emitted."""

        features = pd.Series(float("nan"), index=frame.index, dtype=float)
        for _, group in frame.groupby("instrument_id", sort=False):
            for row in group.itertuples():
                history = group.loc[
                    (group["event_time"] < row.event_time) & (group["available_time"] <= row.event_time),
                    "close_adjusted",
                ]
                if len(history) <= self.lookback_bars:
                    continue
                prior_close = float(history.iloc[-1])
                comparison_close = float(history.iloc[-(self.lookback_bars + 1)])
                features.at[row.Index] = prior_close / comparison_close - 1.0
        return features

    def _signal_id(self, row: pd.Series, *, snapshot_id: str, content_digest: str) -> str:
        feature_value = row["feature_value"]
        payload = {
            "asset_class": row["asset_class"],
            "available_time": row["available_time"].isoformat(),
            "confidence": float(row["confidence"]).hex(),
            "data_content_digest": content_digest,
            "direction": row["direction"],
            "entry_threshold": float(self.entry_threshold).hex(),
            "event_time": row["event_time"].isoformat(),
            "feature_value": None if pd.isna(feature_value) else float(feature_value).hex(),
            "instrument_id": row["instrument_id"],
            "lookback_bars": self.lookback_bars,
            "snapshot_id": snapshot_id,
            "strategy_version": self.strategy_version,
            "target_weight": float(row["target_weight"]).hex(),
            "venue": row["venue"],
        }
        encoded = json.dumps(
            payload,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
        return hashlib.sha256(encoded).hexdigest()[:24]

    def _target_weight(self, feature_value: float) -> float:
        if pd.isna(feature_value):
            return 0.0
        if feature_value > self.entry_threshold:
            return 1.0
        if self.direction == "long_short" and feature_value < -self.entry_threshold:
            return -1.0
        return 0.0

    def generate_signals(self, data: MarketDataBatch) -> pd.DataFrame:
        frame = data.frame.sort_values(["instrument_id", "event_time"]).reset_index(drop=True)
        frame["feature_value"] = self._point_in_time_features(frame)
        frame["target_weight"] = frame["feature_value"].map(self._target_weight)
        frame["direction"] = frame["target_weight"].map({1.0: "LONG", -1.0: "SHORT", 0.0: "HOLD"})
        frame["confidence"] = frame["feature_value"].abs().clip(upper=1.0).fillna(0.0)
        frame["strategy_version"] = self.strategy_version
        frame["signal_id"] = frame.apply(
            self._signal_id,
            axis=1,
            snapshot_id=data.snapshot_id,
            content_digest=data.content_digest,
        )
        return frame[_SIGNAL_COLUMNS].reset_index(drop=True)
