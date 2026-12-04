"""Core contracts for the cross-asset research scaffold.

The contracts intentionally carry both event time and availability time.  A
historical value is usable only after it was knowable, regardless of the date
the value describes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd


@dataclass(frozen=True)
class MarketDataQuery:
    """Point-in-time query for normalized market bars.

    ``start`` is inclusive and ``end`` is exclusive.  ``as_of`` is the latest
    information timestamp the caller is permitted to observe.
    """

    start: pd.Timestamp
    end: pd.Timestamp
    as_of: pd.Timestamp
    instrument_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class MarketDataBatch:
    """Immutable identity plus normalized rows returned by a data source."""

    frame: pd.DataFrame
    snapshot_id: str
    content_digest: str
    as_of: pd.Timestamp


class MarketDataSource(ABC):
    """Loads bitemporal, cross-asset bars through one small interface."""

    @abstractmethod
    def load_bars(self, query: MarketDataQuery) -> MarketDataBatch:
        """Return rows in event-time range that were knowable by ``as_of``."""


class SignalStrategy(ABC):
    """Transforms a point-in-time panel into typed signal rows.

    Required output columns are ``signal_id``, ``strategy_version``,
    ``instrument_id``, ``symbol``, ``asset_class``, ``venue``, ``event_time``,
    ``available_time``, ``direction``, ``target_weight``, ``confidence``, and
    ``feature_value``. Market identity columns are assertions only; the simulator
    verifies them against the authoritative market-data batch.
    """

    @property
    @abstractmethod
    def strategy_digest(self) -> str:
        """Return a digest derived from executable strategy identity and parameters."""

    @abstractmethod
    def generate_signals(self, data: MarketDataBatch) -> pd.DataFrame:
        """Return decisions without reading data available after each decision."""


InstrumentType = Literal["spot", "perpetual", "equity"]


class CostModel(ABC):
    """Prices costs against an exact instrument and verified execution venue."""

    @property
    @abstractmethod
    def policy_digest(self) -> str:
        """Return a digest derived from the actual configured cost assumptions."""

    @property
    @abstractmethod
    def stress_multiplier(self) -> float:
        """Return the multiplier applied to the base cost policy."""

    @abstractmethod
    def instrument_type(self, *, instrument_id: str, venue: str) -> InstrumentType:
        """Return the configured contract type after verifying identity and venue."""

    @abstractmethod
    def transaction_cost(self, *, instrument_id: str, venue: str, turnover: float) -> float:
        """Return one-period cost as a fraction of portfolio equity."""

    @abstractmethod
    def carry_cost(
        self,
        *,
        instrument_id: str,
        venue: str,
        exposure: float,
        holding_days: float,
        gross_exposure: float | None = None,
    ) -> float:
        """Return contract-valid funding, borrow, or margin cost for an exposure interval.

        ``gross_exposure`` is the standing portfolio gross during the interval; margin
        interest on cash-margin contracts accrues on max(gross - 1, 0). When omitted it
        defaults to the exposure's own magnitude (a lone position finances itself).
        """


@dataclass(frozen=True)
class BacktestResult:
    """Observable output of a backtest and the skill-versus-luck ledger."""

    signals: pd.DataFrame
    outcomes: pd.DataFrame
    portfolio_returns: pd.Series
    benchmark_returns: pd.Series
    data_snapshot_id: str
    data_content_digest: str = ""
    portfolio_ledger: pd.DataFrame = field(default_factory=pd.DataFrame)
    benchmark_ledger: pd.DataFrame = field(default_factory=pd.DataFrame)
    strategy_digest: str = ""
    simulator_digest: str = ""
    cost_policy_digest: str = ""
    cost_stress_multiplier: float = 1.0
    baseline_id: str = ""


class Backtester(ABC):
    """Runs a strategy through one chronological, cost-aware simulator."""

    @abstractmethod
    def run(
        self,
        *,
        data: MarketDataBatch,
        strategy: SignalStrategy,
        cost_model: CostModel,
    ) -> BacktestResult:
        """Return aligned portfolio/benchmark returns plus event-level evidence."""


@dataclass(frozen=True)
class MetricReport:
    """Typed canonical return-series metrics for one evidence bundle."""

    n_observations: int
    total_return: float
    cagr: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    benchmark_sharpe: float
    sharpe_delta: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n_observations": self.n_observations,
            "total_return": self.total_return,
            "cagr": self.cagr,
            "sharpe": self.sharpe,
            "sortino": self.sortino,
            "calmar": self.calmar,
            "max_drawdown": self.max_drawdown,
            "benchmark_sharpe": self.benchmark_sharpe,
            "sharpe_delta": self.sharpe_delta,
        }


class MetricCalculator(ABC):
    """Evaluates aligned portfolio returns rather than independent trades."""

    @abstractmethod
    def evaluate(self, result: BacktestResult) -> MetricReport:
        """Return Sharpe, Sortino, Calmar, drawdown, and baseline deltas."""
