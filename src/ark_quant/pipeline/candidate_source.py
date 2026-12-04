"""Candidate inputs for walk-forward research."""

from abc import ABC, abstractmethod

import pandas as pd

from src.ark_quant.config.base import ArkQuantConfig, DataGenConfig
from src.ark_quant.cross_asset.strategy import lagged_return
from src.ark_quant.cross_asset.strategy_params import LaggedMomentumParams
from src.ark_train.config.base import DataSourceConfig
from src.ark_train.data.manager import ArkDataManager
from src.ark_train.features.engine import ArkFeatureEngine


class CandidateSource(ABC):
    @abstractmethod
    def build_candidates(self, config: ArkQuantConfig) -> pd.DataFrame:
        """Return a frame with trade times, realized outcomes and causal features."""


def momentum_candidates(bars: pd.DataFrame, ticker: str, config: DataGenConfig) -> pd.DataFrame:
    """Book independent fixed-horizon candidates at the next available open."""
    params = LaggedMomentumParams.model_validate({"strategy_version": "lagged-momentum@1", **config.strategy_params})
    if (config.sim_strategy != "D_fixed_exit" or config.entry_price_mode != "next_open"
            or config.sub_bar_timeframe is not None or config.horizon < 1):
        raise ValueError("Parquet candidates require D_fixed_exit, next_open, and a positive horizon")
    momentum = lagged_return(bars["close"], params.lookback_bars)
    features = ArkFeatureEngine().generate_features(bars)
    features["lagged_momentum"] = momentum
    times = bars.index.to_series()
    entry_price = bars["open"].shift(-1)
    exit_price = bars["open"].shift(-(config.horizon + 1))
    gross_pct = 100 * (exit_price / entry_price - 1)
    if params.direction == "long_short":
        direction = momentum.gt(params.entry_threshold).astype(int) - momentum.lt(-params.entry_threshold).astype(int)
    else:
        direction = momentum.gt(params.entry_threshold).astype(int)
    # Two sides pay fixed slippage. PnL is stored in percentage points.
    slippage_pct = 2 * config.fixed_slippage_bps / 100 if config.slippage_model == "fixed_bps" else 0.0
    pnl_pct = direction * gross_pct - config.fees_pct - slippage_pct
    candidates = features.assign(
        signal_time=times,
        ticker=ticker,
        entry_time=times.shift(-1),
        exit_time=times.shift(-(config.horizon + 1)),
        entry_price=entry_price,
        exit_price=exit_price,
        direction=direction.map({1: "Long", -1: "Short"}),
        direction_label=gross_pct.gt(0).astype(int),
        profitable_label=pnl_pct.gt(0).astype(int),
        pnl_pct=pnl_pct,
        confidence=momentum.abs(),
    )
    return candidates.dropna().reset_index(drop=True)


class ParquetCandidateSource(CandidateSource):
    def build_candidates(self, config: ArkQuantConfig) -> pd.DataFrame:
        data = config.data
        if data.source_dir is None:
            raise ValueError("data.source_dir must point to the directory of OHLCV Parquet files")
        bars = ArkDataManager(DataSourceConfig(
            source_dir=data.source_dir, tickers=data.tickers, timeframe=data.timeframe,
            start_date=data.start_date, end_date=data.end_date,
        )).load_data()
        return pd.concat([
            momentum_candidates(frame, ticker, data)
            for ticker, frame in bars.groupby("ticker")
        ], ignore_index=True)


class InMemoryCandidateSource(CandidateSource):
    def __init__(self, candidates: pd.DataFrame) -> None:
        self._candidates = candidates

    def build_candidates(self, config: ArkQuantConfig) -> pd.DataFrame:
        return self._candidates.copy()
