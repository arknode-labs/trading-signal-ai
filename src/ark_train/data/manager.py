"""File-backed OHLCV loading for research."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..config.base import DataSourceConfig

logger = logging.getLogger(__name__)


class ArkDataManager:
    REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]

    def __init__(self, config: DataSourceConfig):
        self.config = config

    def load_data(self) -> pd.DataFrame:
        """Load ticker partitions from local Parquet, with a UTC timestamp index."""
        suffix = f"_{self.config.timeframe}.parquet"
        files = {
            path.name.removesuffix(suffix): path
            for path in sorted(self.config.source_dir.glob(f"*{suffix}"))
        }
        if self.config.tickers != "ALL":
            requested = self.config.tickers
            if isinstance(requested, str):
                requested = [ticker.strip() for ticker in requested.split(",")]
            missing = set(requested) - files.keys()
            if missing:
                raise FileNotFoundError(f"Missing Parquet bars for {', '.join(sorted(missing))}")
            files = {ticker: files[ticker] for ticker in dict.fromkeys(requested)}
        if not files:
            raise FileNotFoundError(f"No {suffix} files found in {self.config.source_dir}")

        start = pd.to_datetime(self.config.start_date, utc=True) if self.config.start_date else None
        end = pd.to_datetime(self.config.end_date, utc=True) if self.config.end_date else None
        frames = []
        for ticker, path in files.items():
            frame = self._load_single_file(path)
            if start is not None:
                frame = frame.loc[frame.index >= start]
            if end is not None:
                frame = frame.loc[frame.index < end + pd.Timedelta(days=1)]
            if frame.empty:
                raise ValueError(f"No OHLCV rows for {ticker} in the requested date range")
            frames.append(frame.assign(ticker=ticker))
        combined = pd.concat(frames)
        logger.info("Loaded %d bars from %d files", len(combined), len(files))
        return combined

    def _load_single_file(self, path: Path) -> pd.DataFrame:
        frame = pq.read_table(path, memory_map=True).to_pandas()
        if frame.index.name == "timestamp":
            frame = frame.reset_index()
        required = ["timestamp", *self.REQUIRED_COLUMNS]
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns {sorted(missing)}")
        frame = frame[required].copy()
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
        if frame["timestamp"].isna().any() or frame["timestamp"].duplicated().any():
            raise ValueError(f"{path.name} has missing or duplicate timestamps")
        for column in self.REQUIRED_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        if (
            not np.isfinite(frame[self.REQUIRED_COLUMNS]).all(axis=None)
            or (frame[["open", "high", "low", "close"]] <= 0).any(axis=None)
            or (frame["volume"] < 0).any()
            or (frame["high"] < frame[["open", "low", "close"]].max(axis=1)).any()
            or (frame["low"] > frame[["open", "close"]].min(axis=1)).any()
        ):
            raise ValueError(f"{path.name} has invalid OHLCV values")
        return frame.set_index("timestamp").sort_index()
