"""
Trade-level filtering backtest framework.

Provides ``TradeFilterBacktest`` for workflows where trades are generated
first (e.g. via StrategyEvaluator) and then filtered by probability-of-profit
(PoP) thresholds from metalabel models.

This pattern differs from ``VectorbtBacktest`` (boolean entry/exit signals)
and ``PositionSimulator`` (bar-by-bar processing). Here, trades already
exist as a DataFrame and are filtered by PoP score columns.

Session 229: Created to eliminate per-script metric duplication and
standardize the approach-comparison pattern used in V2 backtests.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from src.backtesting.metrics import (
    DEFAULT_PERIODS_PER_YEAR,
    _empty_quick_metrics,
    compute_quick_metrics,
)

logger = logging.getLogger(__name__)


@dataclass
class TradeFilterConfig:
    """Configuration for trade-level filtering backtests."""

    periods_per_year: float = DEFAULT_PERIODS_PER_YEAR
    initial_capital: float = 100.0


class TradeFilterBacktest:
    """Compare trade-filtering approaches across PoP thresholds.

    Usage::

        bt = TradeFilterBacktest(trades_df)
        bt.add_approach("v2_routed", pop_column="routed_pop")
        bt.add_approach("same_strategy", pop_column="same_pop")
        bt.add_approach("best_fixed", pop_column="example_probability")
        bt.add_approach("no_filter")  # baseline — no filtering

        results = bt.compare_approaches([0.50, 0.55, 0.60])
        # {"v2_routed_T0.50": {...}, "same_strategy_T0.50": {...}, "no_filter": {...}, ...}

    Args:
        trades_df: DataFrame with ``pnl_pct`` and one or more PoP columns.
        config: Optional configuration overrides.
    """

    def __init__(
        self,
        trades_df: pd.DataFrame,
        config: TradeFilterConfig | None = None,
    ):
        self.trades = trades_df
        self.config = config or TradeFilterConfig()
        self._approaches: dict[str, str | None] = {}

    def add_approach(self, name: str, pop_column: str | None = None) -> None:
        """Register a filtering approach.

        Args:
            name: Human-readable approach name (e.g. ``"v2_routed"``).
            pop_column: Column in ``trades_df`` with PoP scores to threshold.
                ``None`` means no filtering (baseline).
        """
        self._approaches[name] = pop_column

    def filter_trades(
        self,
        approach: str,
        threshold: float = 0.5,
    ) -> pd.DataFrame:
        """Apply a registered approach at a given threshold.

        Args:
            approach: Registered approach name.
            threshold: Minimum PoP score to keep a trade.

        Returns:
            Filtered trades DataFrame.

        Raises:
            KeyError: If approach has not been registered.
        """
        pop_col = self._approaches[approach]
        if pop_col is None:
            return self.trades
        if pop_col not in self.trades.columns:
            logger.warning("PoP column '%s' for approach '%s' not found in trades", pop_col, approach)
            return pd.DataFrame(columns=self.trades.columns)
        return self.trades[self.trades[pop_col] >= threshold]

    def compare_approaches(self, thresholds: list[float]) -> dict:
        """Run all registered approaches at every threshold.

        Baseline approaches (``pop_column=None``) appear once without a
        threshold suffix.  Filtered approaches appear once per threshold.

        Args:
            thresholds: List of PoP thresholds to evaluate.

        Returns:
            Dict mapping ``"{approach}_T{threshold:.2f}"`` (or just
            ``"{approach}"`` for baselines) to quick-metrics dicts.
        """
        ppy = self.config.periods_per_year
        results: dict[str, dict] = {}

        for name, pop_col in self._approaches.items():
            if pop_col is None:
                results[name] = compute_quick_metrics(self.trades, ppy)
            else:
                for t in thresholds:
                    filtered = self.filter_trades(name, t)
                    key = f"{name}_T{t:.2f}"
                    results[key] = compute_quick_metrics(filtered, ppy)

        return results

    @staticmethod
    def aggregate_results(
        ticker_trade_dfs: list[pd.DataFrame],
        approaches: dict[str, str | None],
        thresholds: list[float],
        periods_per_year: float = DEFAULT_PERIODS_PER_YEAR,
    ) -> dict:
        """Aggregate per-ticker results into global metrics.

        Combines actual per-trade returns across all tickers before computing
        metrics, avoiding the repeated-averages bug that suppresses variance.

        Args:
            ticker_trade_dfs: List of per-ticker trades DataFrames, each
                containing ``pnl_pct`` and the relevant PoP columns.
            approaches: Mapping of approach name to PoP column (or ``None``
                for no-filter baseline).
            thresholds: List of PoP thresholds.
            periods_per_year: Non-overlapping trade periods per year.

        Returns:
            Dict mapping result keys to quick-metrics dicts.
        """
        results: dict[str, dict] = {}

        for name, pop_col in approaches.items():
            if pop_col is None:
                # No-filter baseline: pool all trades
                all_returns = []
                for df in ticker_trade_dfs:
                    if df is not None and not df.empty:
                        all_returns.extend(df["pnl_pct"].values.tolist())
                if all_returns:
                    combined = pd.DataFrame({"pnl_pct": all_returns})
                    results[name] = compute_quick_metrics(combined, periods_per_year)
                else:
                    results[name] = _empty_quick_metrics()
            else:
                for t in thresholds:
                    key = f"{name}_T{t:.2f}"
                    all_returns = []
                    for df in ticker_trade_dfs:
                        if df is None or df.empty:
                            continue
                        if pop_col not in df.columns:
                            continue
                        filtered = df.loc[df[pop_col] >= t, "pnl_pct"]
                        all_returns.extend(filtered.values.tolist())
                    if all_returns:
                        combined = pd.DataFrame({"pnl_pct": all_returns})
                        results[key] = compute_quick_metrics(combined, periods_per_year)
                    else:
                        results[key] = _empty_quick_metrics()

        return results
