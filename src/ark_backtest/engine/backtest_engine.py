"""
ArkBacktestEngine — central orchestrator for the backtesting framework.

Coordinates data loading, walk-forward splitting, adapter-based trade
generation, metric computation, and report generation.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import pandas as pd

from src.ark_backtest.config.base import ArkBacktestConfig
from src.ark_backtest.engine.mtm import DenseMTMSeries, build_dense_mtm_series
from src.ark_backtest.engine.walk_forward import WalkForwardValidator
from src.backtesting.applied_costs import AppliedCostsError
from src.backtesting.metrics import compute_metrics

if TYPE_CHECKING:
    from src.ark_backtest.adapters.base import ModelAdapter
    from src.ark_backtest.report.generator import ReportGenerator

logger = logging.getLogger(__name__)


def _create_adapter(config: ArkBacktestConfig) -> ModelAdapter:
    from src.ark_backtest.adapters.momentum import MomentumAdapter

    return MomentumAdapter(config)


class ArkBacktestEngine:
    """Central backtesting orchestrator.

    Usage::

        config = ArkBacktestConfig.from_yaml("configs/backtest.yaml")
        engine = ArkBacktestEngine(config)
        results = engine.run()
    """

    def __init__(self, config: ArkBacktestConfig) -> None:
        self.config = config
        self.adapter = _create_adapter(config)
        self.walk_forward = WalkForwardValidator(config.walk_forward)
        self._report_generator: ReportGenerator | None = None

    @property
    def report_generator(self) -> ReportGenerator:
        if self._report_generator is None:
            from src.ark_backtest.report.generator import ReportGenerator

            self._report_generator = ReportGenerator(self.config)
        return self._report_generator

    def _load_ohlcv(self) -> dict[str, pd.DataFrame]:
        """Load OHLCV data for all tickers via ArkDataManager.

        Returns:
            Dict mapping ticker -> OHLCV DataFrame (each with DatetimeIndex).
        """
        from src.ark_train.config.base import DataSourceConfig
        from src.ark_train.data.manager import ArkDataManager

        data_cfg = self.config.data
        source_config = DataSourceConfig(
            source_dir=data_cfg.source_dir,
            timeframe=data_cfg.timeframe,
            tickers=data_cfg.tickers,
            start_date=data_cfg.start_date,
            end_date=data_cfg.end_date,
            source_type=data_cfg.source_type,
        )
        manager = ArkDataManager(source_config)
        combined_df = manager.load_data()

        # Split combined DataFrame (with 'ticker' column) into per-ticker dict
        ticker_data: dict[str, pd.DataFrame] = {}
        for ticker, group_df in combined_df.groupby("ticker"):
            ticker_data[str(ticker)] = group_df.drop(columns=["ticker"]).sort_index()

        logger.info(
            "Loaded OHLCV data for %d tickers: %s",
            len(ticker_data),
            list(ticker_data.keys()),
        )
        return ticker_data

    def run(self) -> dict[str, Any]:
        """Execute the full backtest pipeline.

        Steps:
            1. Load OHLCV data
            2. Load model artifacts via adapter
            3. For each walk-forward fold:
               a. Split data into train/test
               b. Generate trades on test set via adapter
               c. Compute metrics
            4. Aggregate results across folds and tickers
            5. Build the fold-labeled daily OOS MTM return series
            6. Generate reports

        Returns:
            Dict with keys ``config``, ``per_ticker``, ``per_fold``,
            ``aggregated``, ``comparison``,
            ``all_returns``, ``mtm_series``, ``monte_carlo``, ``elapsed_seconds``,
            and ``report_paths``. ``all_returns`` remains the per-trade PnL input
            used for statistical significance. ``mtm_series`` is the typed,
            fold-labeled daily portfolio-return contract, or ``None`` when no
            OOS fold was successfully evaluated. ``monte_carlo`` is the fold-aware
            MC risk report (#447), or ``None`` when disabled or no OOS series exists.
        """
        start_time = time.time()
        logger.info(
            "Starting ArkBacktest: project=%s, experiment=%s, model_type=%s",
            self.config.project_name,
            self.config.experiment_name,
            self.config.model.model_type,
        )

        # 1. Load data
        ticker_data = self._load_ohlcv()

        # 2. Load model artifacts
        self.adapter.load_models(self.config.model.model_dir)
        if self.config.analysis.monte_carlo.enabled:
            self.adapter.establish_cost_policy()

        # 3. Walk-forward per ticker
        all_fold_results: list[dict[str, Any]] = []
        per_ticker_results: dict[str, dict[str, Any]] = {}
        all_trades_dfs: list[pd.DataFrame] = []

        # Fold-labeled OOS trades and per-fold test spans feed the dense daily
        # mark-to-market series (issue #446): the Monte Carlo core (#445) needs a
        # dense portfolio path whose blocks respect walk-forward fold boundaries.
        labeled_trades_dfs: list[pd.DataFrame] = []
        fold_span_records: list[dict[str, Any]] = []

        ticker_test_years_map: dict[str, float] = {}

        for ticker, ohlcv_df in ticker_data.items():
            logger.info("Processing ticker: %s (%d bars)", ticker, len(ohlcv_df))
            folds = self.walk_forward.split(ohlcv_df)

            ticker_trades: list[pd.DataFrame] = []
            ticker_fold_results: list[dict[str, Any]] = []
            ticker_test_durations: list[float] = []

            for fold_idx, fold in enumerate(folds):
                logger.info(
                    "  Fold %d/%d: train=%d bars, test=%d bars",
                    fold_idx + 1,
                    len(folds),
                    len(fold.train_df),
                    len(fold.test_df),
                )

                # Notify adapter of fold context (for training-based model selection)
                self.adapter.prepare_fold(fold.train_df, fold.test_df, ticker)

                # Generate trades on test set (with error recovery)
                try:
                    trades_df = self.adapter.generate_trades(fold.test_df, ticker)
                # Guard the hierarchy root so future provenance contradictions stay fatal.
                except AppliedCostsError:
                    raise
                except Exception as e:
                    logger.error(
                        "  Fold %d/%d FAILED for %s: %s — skipping fold",
                        fold_idx + 1,
                        len(folds),
                        ticker,
                        e,
                    )
                    continue

                test_start = pd.Timestamp(fold.test_start)
                test_end = pd.Timestamp(fold.test_end)
                fold_span_records.append(
                    {
                        "fold_id": fold_idx,
                        "ticker": ticker,
                        "test_start": test_start,
                        "test_end": test_end,
                    }
                )

                if trades_df.empty:
                    logger.warning("  Fold %d: no trades generated for %s", fold_idx + 1, ticker)
                    continue

                test_years = max((test_end - test_start).total_seconds() / (365.25 * 86400), 0.01)
                ticker_test_durations.append(test_years)

                # Label this fold's OOS trades and record its test span so the
                # dense daily MTM series (#446) can bound blocks to fold windows
                # and assert no training-period rows leak in.
                labeled_fold_trades = trades_df.copy()
                labeled_fold_trades["fold_id"] = fold_idx
                labeled_trades_dfs.append(labeled_fold_trades)

                fold_metrics = compute_metrics(trades_df, test_years)
                fold_result = {
                    "ticker": ticker,
                    "fold": fold_idx,
                    "train_bars": len(fold.train_df),
                    "test_bars": len(fold.test_df),
                    "metrics": fold_metrics,
                }
                ticker_fold_results.append(fold_result)
                all_fold_results.append(fold_result)
                ticker_trades.append(trades_df)

            # Aggregate ticker-level results
            if ticker_trades:
                combined_trades = pd.concat(ticker_trades, ignore_index=True)
                all_trades_dfs.append(combined_trades)

                # Use sum of actual test fold durations (not total bars)
                ticker_years = max(sum(ticker_test_durations), 0.01)
                ticker_test_years_map[ticker] = ticker_years
                ticker_metrics = compute_metrics(combined_trades, ticker_years)
                ticker_result = {
                    "metrics": ticker_metrics,
                    "total_trades": len(combined_trades),
                    "folds": ticker_fold_results,
                }

                per_ticker_results[ticker] = ticker_result
            else:
                per_ticker_results[ticker] = {
                    "metrics": compute_metrics(pd.DataFrame(), 1.0),
                    "total_trades": 0,
                    "folds": [],
                }

        # 4. Aggregate across all tickers
        aggregated = self._aggregate_results(all_trades_dfs, ticker_test_years_map)

        # 5. Approach comparison (if enabled)
        comparison = {}
        if self.config.comparison.enabled and all_trades_dfs:
            comparison = self._run_comparison(all_trades_dfs)


        # 7. Generate reports
        elapsed = time.time() - start_time

        # Collect actual per-trade returns for statistical significance (DSR)
        all_returns = None
        if all_trades_dfs:
            combined_all = pd.concat(all_trades_dfs, ignore_index=True)
            if "pnl_pct" in combined_all.columns:
                all_returns = combined_all["pnl_pct"].values

        # Dense fold-labeled daily MTM portfolio-return series (#446): the typed
        # input the shared Monte Carlo core (#445) consumes. Distinct from the
        # per-trade ``all_returns`` above.
        mtm_series = self._build_mtm_series(labeled_trades_dfs, fold_span_records)

        # Fold-aware Monte Carlo risk envelope (#447): the observed backtest beside
        # a simulated path-risk distribution, drawn within fold boundaries. Only
        # runs when enabled and an OOS MTM series exists.
        monte_carlo = self._build_monte_carlo_report(mtm_series)

        results = {
            "config": self.config.to_dict(),
            "per_ticker": per_ticker_results,
            "per_fold": all_fold_results,
            "aggregated": aggregated,
            "comparison": comparison,
            "all_returns": all_returns,
            "mtm_series": mtm_series,
            "monte_carlo": monte_carlo,
            "elapsed_seconds": round(elapsed, 2),
        }

        report_paths = self.report_generator.generate(results)
        results["report_paths"] = report_paths

        logger.info(
            "Backtest complete in %.1fs: %d tickers, %d folds, %d total trades",
            elapsed,
            len(ticker_data),
            len(all_fold_results),
            sum(r.get("total_trades", 0) for r in per_ticker_results.values()),
        )
        return results

    def _build_mtm_series(
        self,
        labeled_trades_dfs: list[pd.DataFrame],
        fold_span_records: list[dict[str, Any]],
    ) -> DenseMTMSeries | None:
        """Build the dense fold-labeled daily MTM series from OOS folds.

        Returns ``None`` only when no OOS fold was successfully evaluated.
        Contract violations propagate so an invalid OOS path fails closed.
        """
        if not fold_span_records:
            return None
        labeled_trades = pd.concat(labeled_trades_dfs, ignore_index=True) if labeled_trades_dfs else pd.DataFrame()
        fold_spans = pd.DataFrame(fold_span_records)
        capital_base = self.config.portfolio.initial_capital if self.config.portfolio is not None else 1.0
        series = build_dense_mtm_series(labeled_trades, fold_spans, capital_base=capital_base)
        if series is not None:
            first, last = series.oos_span
            logger.info(
                "Dense MTM series: %d OOS days over %s..%s, folds=%s, terminal_nav=%.6f (reconciliation_err=%.2e)",
                len(series.frame),
                first.date(),
                last.date(),
                series.fold_ids,
                series.terminal_nav,
                series.reconciliation_error,
            )
        return series

    def _build_monte_carlo_report(self, mtm_series: DenseMTMSeries | None):
        """Build the fold-aware Monte Carlo risk report (#447) from the OOS MTM series.

        Returns ``None`` when the MC analysis is disabled or no OOS MTM series was
        produced. The envelope is conditional on the cost assumptions recorded by
        the adapter that generated the source book.
        """
        mc_config = self.config.analysis.monte_carlo
        if not mc_config.enabled or mtm_series is None:
            return None

        from src.ark_backtest.monte_carlo import build_mc_risk_report

        cost_assumptions = self.adapter.require_applied_cost_assumptions()
        report = build_mc_risk_report(mtm_series, mc_config, cost_assumptions=cost_assumptions)
        logger.info(
            "Monte Carlo risk report: status=%s, %d OOS days, %d folds, sampler=%s, primary_block=%dd",
            report.status,
            report.n_oos_days,
            report.n_folds,
            report.sampler,
            report.primary_block_length,
        )
        return report

    def _aggregate_results(
        self,
        all_trades_dfs: list[pd.DataFrame],
        ticker_test_years: dict[str, float],
    ) -> dict[str, Any]:
        """Aggregate all trades across tickers into global metrics."""
        if not all_trades_dfs:
            return compute_metrics(pd.DataFrame(), 1.0)

        combined = pd.concat(all_trades_dfs, ignore_index=True)
        # Use max test span across tickers (they run in parallel, not sequential)
        total_years = max(ticker_test_years.values()) if ticker_test_years else 0.01
        total_years = max(total_years, 0.01)
        return compute_metrics(combined, total_years)


    def _run_comparison(self, all_trades_dfs: list[pd.DataFrame]) -> dict[str, Any]:
        """Run approach comparison using TradeFilterBacktest."""
        from src.backtesting.trade_filter_backtest import TradeFilterBacktest

        comparison_cfg = self.config.comparison
        pop_columns = self.adapter.get_pop_columns()

        # Merge adapter-provided columns with config-provided ones
        approaches = {**pop_columns, **comparison_cfg.approaches}

        return TradeFilterBacktest.aggregate_results(
            all_trades_dfs,
            approaches,
            comparison_cfg.thresholds,
        )
