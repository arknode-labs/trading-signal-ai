"""
ModelAdapter ABC — interface that all backtesting adapters must implement.

Each model type (XGBoost+Platt, Strategy V2, TFT, Portfolio) provides:
- ``load_models()``: Load artifacts from disk.
- ``generate_trades()``: Produce a standardized trades DataFrame.
- ``get_pop_columns()``: Return approach→PoP column mapping for comparison.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from src.ark_backtest.config.base import ArkBacktestConfig
from src.ark_backtest.costs import MonteCarloCostAssumptions
from src.backtesting.applied_costs import (
    AppliedCosts,
    AppliedCostsDivergence,
    hl_accessor_required,
    resolve_applied_costs,
)


class ModelAdapter(ABC):
    """Abstract base class for backtesting model adapters.

    Subclasses implement model-specific loading, prediction, and trade
    generation while the engine handles orchestration, walk-forward
    splitting, and metric computation.
    """

    def __init__(self, config: ArkBacktestConfig) -> None:
        self.config = config
        self._applied_costs: AppliedCosts | None = None

    @property
    def applied_costs(self) -> AppliedCosts | None:
        """What trade generation charged, or ``None`` before any policy was recorded."""
        return self._applied_costs

    def require_applied_costs(self) -> AppliedCosts:
        if self._applied_costs is None:
            raise RuntimeError(f"{type(self).__name__} did not establish applied-cost provenance")
        return self._applied_costs

    def require_applied_cost_assumptions(self) -> MonteCarloCostAssumptions:
        """The applied-cost record in the form a Monte Carlo envelope declares."""
        return MonteCarloCostAssumptions.from_applied_costs(self.require_applied_costs())

    def establish_cost_policy(self) -> None:
        """Declare the cost policy trade generation will apply, before it runs.

        Subclasses override this so a run that books no trades still carries provenance.
        The base refuses: an adapter that cannot say what it charges must not have an
        envelope built over its book.
        """
        raise RuntimeError(f"{type(self).__name__} cannot establish applied-cost provenance")

    def _record_applied_costs(self, costs: AppliedCosts) -> None:
        """Record what trade generation applied, or fail on divergence.

        Called twice per run: once by :meth:`establish_cost_policy` with the resolved
        policy generation is about to apply, then again with the record the simulator
        produced from its own closed book. A second, different record means the book was
        not generated under the declared policy, and the run fails rather than annotating
        an envelope with conditioning its returns never incurred.
        """
        # Validated on the way in so an unusable record is rejected where it is produced,
        # not later at report construction.
        applied = MonteCarloCostAssumptions.from_applied_costs(costs)
        if self._applied_costs is not None and self._applied_costs != costs:
            declared = MonteCarloCostAssumptions.from_applied_costs(self._applied_costs)
            # Keep every provenance contradiction under the engine's fatal boundary.
            raise AppliedCostsDivergence(
                f"{type(self).__name__} generated one source book with inconsistent applied-cost assumptions: "
                f"declared {declared.rendered_summary}, applied {applied.rendered_summary}"
            )
        self._applied_costs = costs

    def _planned_applied_costs(self) -> AppliedCosts:
        """Resolve what ``config.simulation`` will actually cost at trade generation.

        Adapters and this declaration use the same Hyperliquid accessor attachment
        predicate, so accessor availability -- and with it whether funding and impact
        pricing survive resolution -- is known before the first trade.
        """
        sim = self.config.simulation
        return resolve_applied_costs(
            fees_pct=sim.fees_pct,
            include_funding_costs=sim.include_funding_costs,
            slippage_model=sim.slippage_model,
            fixed_slippage_bps=sim.fixed_slippage_bps,
            has_hl_accessor=hl_accessor_required(
                include_funding_costs=sim.include_funding_costs,
                slippage_model=sim.slippage_model,
            ),
        )

    @abstractmethod
    def load_models(self, model_dir: Path) -> None:
        """Load model artifacts from disk.

        Args:
            model_dir: Directory containing trained model files.
        """

    @abstractmethod
    def generate_trades(self, ohlcv_df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Generate trades on the given OHLCV data.

        Must return a DataFrame with at least these columns:
            - ``ticker``: str
            - ``direction``: 'Long' or 'Short'
            - ``entry_time``: datetime
            - ``exit_time``: datetime
            - ``entry_price``: float
            - ``exit_price``: float
            - ``pnl_pct``: float
            - ``hold_hours``: float
            - ``exit_reason``: str

        Additional columns (e.g., PoP scores) may be added for
        approach comparison.

        Args:
            ohlcv_df: OHLCV DataFrame for a single ticker (test split).
            ticker: Ticker symbol.

        Returns:
            Trades DataFrame.
        """

    def prepare_fold(self, train_df: pd.DataFrame, test_df: pd.DataFrame, ticker: str) -> None:  # noqa: B027
        """Optional hook called before generate_trades() with fold context.

        Adapters that need training data for model selection (e.g., selecting
        the best metalabel model) should override this method.

        Args:
            train_df: Training OHLCV data for this fold.
            test_df: Test OHLCV data for this fold.
            ticker: Ticker symbol.
        """

    def get_pop_columns(self) -> dict[str, str | None]:
        """Return approach name → PoP column mapping for comparison.

        Default implementation returns an empty dict (no comparison).
        Override in adapters that produce multiple PoP columns.

        Returns:
            Dict mapping approach names to their PoP column in the
            trades DataFrame, or ``None`` for no-filter baseline.
        """
        return {}
