"""
ReportStep — prints walk-forward results and saves CSV outputs.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.ark_quant.config.base import ArkQuantConfig
from src.ark_quant.pipeline.step import PipelineContext, PipelineStep, StepResult

logger = logging.getLogger("ark_quant.steps.report")


class ReportStep(PipelineStep):
    """Print fold table, save summary CSV and OOS trades CSV."""

    @property
    def name(self) -> str:
        return "report"

    def execute(self, context: PipelineContext, config: ArkQuantConfig) -> StepResult:
        if not context.fold_results:
            return StepResult(success=False, message="No results to report")

        strategy_name = config.data.strategy_name
        per_direction = config.retraining.mode == "per_direction"
        use_regressor = config.retraining.use_regressor
        threshold = config.retraining.threshold

        # Print results table (raw-signal mode has no model columns)
        if config.model.enabled:
            self._print_fold_table(context.fold_results, strategy_name, per_direction, use_regressor, threshold, config)
        else:
            self._print_raw_table(context.fold_results, strategy_name, config)

        # Print combined metrics
        cm = context.combined_metrics
        print(
            f"COMBINED OOS TRADE METRICS:  Trades={cm['Count']}  "
            f"Return={cm['Return']:+.1%}  "
            f"CAGR={cm['CAGR']:.1%}  "
            f"Sharpe={cm['Sharpe']:.2f}  "
            f"Calmar={cm['Calmar']:.2f}  "
            f"WinRate={cm['WinRate']:.1%}  "
            f"MaxDD={cm['MaxDD']:.1%}"
        )
        print()

        # Save outputs
        out_dir = self._resolve_output_dir(config)

        summary_df = pd.DataFrame(context.fold_results)
        if config.reporting.run_label:
            suffix = f"_{config.reporting.run_label}"
        else:
            suffix = f"_h{config.data.horizon}"
        if config.data.barrier_width != 1.0:
            suffix += f"_bw{config.data.barrier_width}"

        summary_path = out_dir / f"wf_{strategy_name}{suffix}_summary.csv"
        summary_df.to_csv(summary_path, index=False)

        trades_path = out_dir / f"wf_{strategy_name}{suffix}_trades.csv"
        context.combined_trades.to_csv(trades_path, index=False)

        logger.info(f"Saved summary to {summary_path}")
        logger.info(f"Saved OOS trades to {trades_path}")

        # Save markdown report if configured
        if "markdown" in config.reporting.formats:
            from src.ark_quant.report.quant_report import QuantReportGenerator

            report_gen = QuantReportGenerator(output_dir=out_dir)
            md_parts = [f"# Walk-Forward Report: {strategy_name}\n"]
            md_parts.append(report_gen.fold_comparison_table(context.fold_results))
            md_parts.append("")
            if context.portfolio_metrics and config.engine == "canonical":
                metrics = context.portfolio_metrics
                md_parts.extend([
                    "## Canonical out-of-sample portfolio metrics",
                    "",
                    f"- Executed trades {metrics['Count']}",
                    f"- Total return {metrics['Return']:+.2%}",
                    f"- Maximum drawdown {metrics['MaxDD']:.2%}",
                    f"- Sharpe ratio {metrics['Sharpe']:.2f}",
                    "",
                ])
            if not context.combined_trades.empty:
                report_gen.save_equity_curve(
                    context.combined_trades,
                    filename=f"wf_{strategy_name}{suffix}_equity.json",
                )
            report_gen.save_markdown_report(
                "\n".join(md_parts),
                filename=f"wf_{strategy_name}{suffix}_report.md",
            )

        # Save portfolio outputs if present
        if context.portfolio_trades is not None:
            pf_cfg = config.portfolio
            pf_trades_path = out_dir / f"wf_{strategy_name}_portfolio_trades.csv"
            context.portfolio_trades.to_csv(pf_trades_path, index=False)
            logger.info(f"Saved portfolio trades to {pf_trades_path}")

            executed = context.portfolio_trades[context.portfolio_trades["portfolio_executed"]]
            if len(executed) > 0:
                eq_cols = ["entry_time", "equity_after"]
                if "exit_time" in executed.columns:
                    eq_cols.insert(1, "exit_time")
                eq_df = executed[eq_cols].copy()
                eq_df = eq_df.sort_values("entry_time")
                eq_path = out_dir / f"wf_{strategy_name}_equity_curve.csv"
                eq_df.to_csv(eq_path, index=False)
                logger.info(f"Saved equity curve to {eq_path}")

            # Print portfolio comparison
            self._print_portfolio_comparison(context, pf_cfg.initial_capital)

        context.metadata["output_dir"] = str(out_dir)
        return StepResult(success=True, message=f"Reports saved to {out_dir}")

    def _resolve_output_dir(self, config: ArkQuantConfig) -> Path:
        if config.reporting.output_dir:
            out_dir = Path(config.reporting.output_dir)
        else:
            out_dir = Path("outputs") / "walkforward"
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def _print_fold_table(
        self,
        fold_results: list[dict],
        strategy_name: str,
        per_direction: bool,
        use_regressor: bool,
        threshold: float,
        config: ArkQuantConfig,
    ) -> None:
        print(f"\nWalk-Forward Results: {strategy_name}")
        print(f"Threshold: {threshold}   Tickers: {config.data.tickers}")
        if use_regressor:
            print("Mode: REGRESSOR (XGBRegressor on pnl_pct_winsorized)")
        if per_direction:
            print("Mode: per-direction profitability (S269)")
        if config.retraining.half_life_days:
            print(f"Decay weighting: half_life={config.retraining.half_life_days} days")

        if per_direction and use_regressor:
            self._print_per_dir_regressor_table(fold_results)
        elif per_direction:
            self._print_per_dir_classifier_table(fold_results)
        elif use_regressor:
            self._print_unified_regressor_table(fold_results)
        else:
            self._print_unified_classifier_table(fold_results)

    def _print_raw_table(self, fold_results: list[dict], strategy_name: str, config: ArkQuantConfig) -> None:
        print(f"\nRaw-Signal Evaluation (NO model): {strategy_name}")
        print(f"Tickers: {config.data.tickers}   Timeframe: {config.data.timeframe}")
        print("NOTE: 'Period' rows are EVALUATION windows (regime stability), NOT retraining folds.")
        print("=" * 96)
        print(f"{'Period':<8} {'N':>7} {'IC':>7} {'Sharpe':>7} {'Calmar':>7} {'WinRate':>8} {'MaxDD':>8} {'Return':>8}")
        print("-" * 96)
        for r in fold_results:
            ic = r.get("IC", float("nan"))
            ic_str = f"{ic:.3f}" if not pd.isna(ic) else "N/A"
            print(
                f"{r['fold']:<8} {r['test_size']:>7} {ic_str:>7} "
                f"{r['Sharpe']:>7.2f} {r['Calmar']:>7.2f} {r['WinRate']:>8.1%} "
                f"{r['MaxDD']:>8.1%} {r['Return']:>8.1%}"
            )
        print("=" * 96)

    def _print_per_dir_regressor_table(self, fold_results: list[dict]) -> None:
        print("=" * 120)
        print(
            f"{'Fold':<8} {'TrainN':>7} {'TestN':>7} {'Filt':>6} "
            f"{'LongIC':>7} {'ShortIC':>8} {'LDirAcc':>8} {'SDirAcc':>8} "
            f"{'LongN':>6} {'ShortN':>7} "
            f"{'Sharpe':>7} {'WinRate':>8} {'MaxDD':>8} {'Return':>8}"
        )
        print("-" * 120)
        for r in fold_results:
            long_ic = (
                f"{r.get('long_ic', float('nan')):.3f}" if not np.isnan(r.get("long_ic", float("nan"))) else "  N/A"
            )
            short_ic = (
                f"{r.get('short_ic', float('nan')):.3f}" if not np.isnan(r.get("short_ic", float("nan"))) else "   N/A"
            )
            long_da = (
                f"{r.get('long_dir_acc', float('nan')):.1%}"
                if not np.isnan(r.get("long_dir_acc", float("nan")))
                else "  N/A"
            )
            short_da = (
                f"{r.get('short_dir_acc', float('nan')):.1%}"
                if not np.isnan(r.get("short_dir_acc", float("nan")))
                else "   N/A"
            )
            print(
                f"{r['fold']:<8} {r['train_size']:>7} {r['test_size']:>7} {r['filtered_size']:>6} "
                f"{long_ic:>7} {short_ic:>8} {long_da:>8} {short_da:>8} "
                f"{r.get('long_train_n', 0):>6} {r.get('short_train_n', 0):>7} "
                f"{r['Sharpe']:>7.2f} {r['WinRate']:>7.1%} {r['MaxDD']:>7.1%} "
                f"{r['Return']:>7.1%}"
            )
        print("=" * 120)

    def _print_per_dir_classifier_table(self, fold_results: list[dict]) -> None:
        print("=" * 110)
        print(
            f"{'Fold':<8} {'TrainN':>7} {'TestN':>7} {'Filt':>6} "
            f"{'LongAUC':>8} {'ShortAUC':>9} {'LongN':>6} {'ShortN':>7} "
            f"{'Sharpe':>7} {'WinRate':>8} {'MaxDD':>8} {'Return':>8}"
        )
        print("-" * 110)
        for r in fold_results:
            long_auc = f"{r['long_auc']:.3f}" if not np.isnan(r.get("long_auc", float("nan"))) else "  N/A"
            short_auc = f"{r['short_auc']:.3f}" if not np.isnan(r.get("short_auc", float("nan"))) else "   N/A"
            print(
                f"{r['fold']:<8} {r['train_size']:>7} {r['test_size']:>7} {r['filtered_size']:>6} "
                f"{long_auc:>8} {short_auc:>9} "
                f"{r.get('long_train_n', 0):>6} {r.get('short_train_n', 0):>7} "
                f"{r['Sharpe']:>7.2f} {r['WinRate']:>7.1%} {r['MaxDD']:>7.1%} "
                f"{r['Return']:>7.1%}"
            )
        print("=" * 110)

    def _print_unified_regressor_table(self, fold_results: list[dict]) -> None:
        print("=" * 105)
        print(
            f"{'Fold':<8} {'TrainN':>7} {'TestN':>7} {'Filt':>6} "
            f"{'DirIC':>7} {'DirAcc':>7} {'MetaAUC':>8} {'Sharpe':>7} {'WinRate':>8} {'MaxDD':>8} {'Return':>8}"
        )
        print("-" * 105)
        for r in fold_results:
            print(
                f"{r['fold']:<8} {r['train_size']:>7} {r['test_size']:>7} {r['filtered_size']:>6} "
                f"{r.get('dir_ic', 0):>7.3f} {r.get('dir_dir_acc', 0):>6.1%} "
                f"{r['meta_auc']:>8.3f} "
                f"{r['Sharpe']:>7.2f} {r['WinRate']:>7.1%} {r['MaxDD']:>7.1%} "
                f"{r['Return']:>7.1%}"
            )
        print("=" * 105)

    def _print_unified_classifier_table(self, fold_results: list[dict]) -> None:
        print("=" * 95)
        print(
            f"{'Fold':<8} {'TrainN':>7} {'TestN':>7} {'Filt':>6} "
            f"{'DirAUC':>7} {'MetaAUC':>8} {'Sharpe':>7} {'WinRate':>8} {'MaxDD':>8} {'Return':>8}"
        )
        print("-" * 95)
        for r in fold_results:
            print(
                f"{r['fold']:<8} {r['train_size']:>7} {r['test_size']:>7} {r['filtered_size']:>6} "
                f"{r['dir_auc']:>7.3f} {r['meta_auc']:>8.3f} "
                f"{r['Sharpe']:>7.2f} {r['WinRate']:>7.1%} {r['MaxDD']:>7.1%} "
                f"{r['Return']:>7.1%}"
            )
        print("=" * 95)

    def _print_portfolio_comparison(self, context: PipelineContext, initial_capital: float) -> None:
        pt = context.combined_metrics
        pf = context.portfolio_metrics
        if pf is None:
            return

        portfolio_trades = context.portfolio_trades
        executed = portfolio_trades[portfolio_trades["portfolio_executed"]]
        n_skipped = (~portfolio_trades["portfolio_executed"]).sum()
        final_equity = executed["equity_after"].iloc[-1] if len(executed) > 0 else initial_capital

        print("\n=== Portfolio vs Per-Ticker Comparison ===")
        print(f"{'':20s} {'Per-Ticker':>12s} {'Portfolio':>12s} {'Delta':>12s}")
        print("-" * 58)

        rows = [
            ("Sharpe Ratio", f"{pt['Sharpe']:.2f}", f"{pf['Sharpe']:.2f}", f"{pf['Sharpe'] - pt['Sharpe']:+.2f}"),
            (
                "Win Rate",
                f"{pt['WinRate']:.1%}",
                f"{pf['WinRate']:.1%}",
                f"{(pf['WinRate'] - pt['WinRate']) * 100:+.1f}%",
            ),
            ("Max Drawdown", f"{pt['MaxDD']:.1%}", f"{pf['MaxDD']:.1%}", f"{(pf['MaxDD'] - pt['MaxDD']) * 100:+.1f}%"),
            ("Return", f"{pt['Return']:.1%}", f"{pf['Return']:.1%}", f"{(pf['Return'] - pt['Return']) * 100:+.1f}%"),
            ("Total Trades", f"{pt['Count']}", f"{pf['Count']}", f"{pf['Count'] - pt['Count']:+d} (skipped)"),
            ("Skipped Entries", "0", f"{n_skipped}", f"+{n_skipped}"),
        ]

        for label, ptv, pfv, delta in rows:
            print(f"{label:20s} {ptv:>12s} {pfv:>12s} {delta:>12s}")

        print(f"\nFinal Equity: ${final_equity:,.2f}  (started ${initial_capital:,.0f})")
        print()
