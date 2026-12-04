"""Local adapters for the cross-asset market-data seam."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from src.ark_quant.cross_asset.contracts import MarketDataBatch, MarketDataQuery, MarketDataSource

REQUIRED_BAR_COLUMNS = frozenset(
    {
        "instrument_id",
        "symbol",
        "asset_class",
        "venue",
        "event_time",
        "available_time",
        "session_id",
        "open_raw",
        "high_raw",
        "low_raw",
        "close_raw",
        "open_adjusted",
        "close_adjusted",
        "volume",
    }
)

PRICE_COLUMNS = (
    "open_raw",
    "high_raw",
    "low_raw",
    "close_raw",
    "open_adjusted",
    "close_adjusted",
)
NUMERIC_COLUMNS = (*PRICE_COLUMNS, "volume")


def _utc_timestamp(value: pd.Timestamp, field: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError(f"{field} must be timezone-aware")
    return timestamp.tz_convert("UTC")


def _utc_timestamp_column(series: pd.Series, field: str) -> pd.Series:
    """Normalize a timestamp column without silently treating naive values as UTC."""

    normalized: list[pd.Timestamp] = []
    for value in series:
        try:
            timestamp = pd.Timestamp(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} contains an invalid timestamp: {value!r}") from exc
        if pd.isna(timestamp):
            raise ValueError(f"{field} cannot contain missing timestamps")
        if timestamp.tzinfo is None:
            raise ValueError(f"{field} must be timezone-aware")
        normalized.append(timestamp.tz_convert("UTC"))
    return pd.Series(normalized, index=series.index, dtype="datetime64[ns, UTC]")


def _validate_numeric_bars(frame: pd.DataFrame) -> None:
    for column in NUMERIC_COLUMNS:
        if is_bool_dtype(frame[column].dtype) or not is_numeric_dtype(frame[column].dtype):
            raise ValueError(f"{column} must be numeric")

    values = frame.loc[:, NUMERIC_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("market bar numeric values must be finite")
    if (frame.loc[:, PRICE_COLUMNS] <= 0.0).any(axis=None):
        raise ValueError("market bar prices must be positive")
    if (frame["volume"] < 0.0).any():
        raise ValueError("market bar volume cannot be negative")

    invalid_ohlc = (
        (frame["low_raw"] > frame["high_raw"])
        | (frame["low_raw"] > frame["open_raw"])
        | (frame["low_raw"] > frame["close_raw"])
        | (frame["high_raw"] < frame["open_raw"])
        | (frame["high_raw"] < frame["close_raw"])
    )
    if invalid_ohlc.any():
        rows = frame.index[invalid_ohlc].tolist()
        raise ValueError(f"invalid raw OHLC relationship at rows {rows}")


class InMemoryMarketDataSource(MarketDataSource):
    """Hermetic adapter used by tests and the runnable worked example."""

    def __init__(self, frame: pd.DataFrame, *, snapshot_id: str) -> None:
        missing = REQUIRED_BAR_COLUMNS.difference(frame.columns)
        if missing:
            raise ValueError(f"market data is missing required columns: {sorted(missing)}")
        if not isinstance(snapshot_id, str) or not snapshot_id.strip():
            raise ValueError("snapshot_id must be non-empty")

        normalized = frame.copy()
        normalized["event_time"] = _utc_timestamp_column(normalized["event_time"], "event_time")
        normalized["available_time"] = _utc_timestamp_column(normalized["available_time"], "available_time")
        if (normalized["available_time"] < normalized["event_time"]).any():
            raise ValueError("available_time cannot precede event_time")
        _validate_numeric_bars(normalized)

        duplicate = normalized.duplicated(["instrument_id", "event_time"], keep=False)
        if duplicate.any():
            keys = normalized.loc[duplicate, ["instrument_id", "event_time"]].to_dict("records")
            raise ValueError(f"duplicate instrument/event-time bars: {keys}")

        self._frame = normalized.sort_values(["event_time", "instrument_id"]).reset_index(drop=True)
        self._snapshot_id = snapshot_id
        hashed_rows = pd.util.hash_pandas_object(self._frame, index=False).to_numpy().tobytes()
        hashed_schema = "|".join(self._frame.columns).encode()
        self._content_digest = hashlib.sha256(hashed_schema + hashed_rows).hexdigest()

    def load_bars(self, query: MarketDataQuery) -> MarketDataBatch:
        start = _utc_timestamp(query.start, "start")
        end = _utc_timestamp(query.end, "end")
        as_of = _utc_timestamp(query.as_of, "as_of")
        if not start < end:
            raise ValueError("query start must be before end")

        mask = (
            (self._frame["event_time"] >= start)
            & (self._frame["event_time"] < end)
            & (self._frame["available_time"] <= as_of)
        )
        if query.instrument_ids:
            mask &= self._frame["instrument_id"].isin(query.instrument_ids)

        result = self._frame.loc[mask].copy().reset_index(drop=True)
        return MarketDataBatch(
            frame=result,
            snapshot_id=self._snapshot_id,
            content_digest=self._content_digest,
            as_of=as_of,
        )
