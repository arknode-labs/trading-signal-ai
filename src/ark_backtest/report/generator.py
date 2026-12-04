"""
Report generator for ArkBacktest.

Produces reports in multiple formats:
- **JSON**: Machine-readable results dict.
- **Markdown**: Human-readable report with tables.
- **MLflow**: Log config, metrics, and artifacts to MLflow.

Reuses:
- ``BacktestResultStorage`` for persistent SQLite storage.
- ``format_significance_report`` for Deflated Sharpe Ratio analysis.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.ark_backtest.config.base import ArkBacktestConfig
from src.ark_backtest.engine.mtm import DenseMTMSeries
from src.ark_backtest.monte_carlo import MonteCarloRiskReport, write_monte_carlo_artifacts
from src.ark_backtest.monte_carlo.statistics import (
    LONGEST_LOSS_CLUSTER,
    MDDAR,
    SHARPE,
    TERMINAL_RETURN,
    TIME_UNDER_WATER,
)
from src.ark_backtest.report import templates

logger = logging.getLogger(__name__)


class ReportGenerator:
    """Generate backtest reports in JSON and Markdown."""

    def __init__(self, config: ArkBacktestConfig) -> None:
        self.config = config
        self.output_dir = Path(config.report.output_dir)

    def generate(self, results: dict[str, Any]) -> dict[str, str]:
        """Generate reports in all configured formats.

        Args:
            results: Full results dict from ArkBacktestEngine.run().

        Returns:
            Dict mapping format name to output file path.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        base_name = f"{self.config.experiment_name}_{timestamp}"

        report_paths: dict[str, str] = {}

        for fmt in self.config.report.formats:
            if fmt == "json":
                path = self._generate_json(results, base_name)
                report_paths["json"] = str(path)
            elif fmt == "markdown":
                path = self._generate_markdown(results, base_name)
                report_paths["markdown"] = str(path)

        # Immutable Monte Carlo artifact set (#447) beside the existing reports.
        monte_carlo = results.get("monte_carlo")
        if isinstance(monte_carlo, MonteCarloRiskReport):
            mc_paths = write_monte_carlo_artifacts(
                monte_carlo,
                self.output_dir,
                base_name,
            )
            report_paths.update({f"monte_carlo_{k}": v for k, v in mc_paths.items()})

        return report_paths

    def _generate_json(self, results: dict[str, Any], base_name: str) -> Path:
        """Write results as JSON."""
        path = self.output_dir / f"{base_name}.json"

        # Make results JSON-serializable
        serializable = _make_serializable(results)

        with open(path, "w") as f:
            json.dump(serializable, f, indent=2, default=str)

        logger.info("JSON report: %s", path)
        return path

    def _generate_markdown(self, results: dict[str, Any], base_name: str) -> Path:
        """Write results as Markdown report."""
        path = self.output_dir / f"{base_name}.md"
        lines: list[str] = []

        config = results.get("config", {})
        agg = results.get("aggregated", {})
        per_ticker = results.get("per_ticker", {})
        comparison = results.get("comparison", {})
        per_fold = results.get("per_fold", [])

        # Header
        lines.append(
            templates.REPORT_HEADER.format(
                experiment_name=self.config.experiment_name,
                project_name=self.config.project_name,
                model_type=config.get("model", {}).get("model_type", "unknown"),
                timestamp=datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
                elapsed_seconds=results.get("elapsed_seconds", 0),
            )
        )

        # Aggregated metrics
        pf = agg.get("profit_factor", 0)
        pf_str = f"{pf:.4f}" if pf != float("inf") else "inf"
        lines.append(
            templates.AGGREGATED_METRICS.format(
                total_trades=agg.get("total_trades", 0),
                win_rate=agg.get("win_rate", 0),
                avg_return_pct=agg.get("avg_return_pct", 0),
                total_return_pct=agg.get("total_return_pct", 0),
                compounded_return_pct=agg.get("compounded_return_pct", 0),
                sharpe_ratio=agg.get("sharpe_ratio", 0),
                max_drawdown_pct=agg.get("max_drawdown_pct", 0),
                profit_factor=pf_str,
                cagr_pct=agg.get("cagr_pct", 0),
                mar_ratio=agg.get("mar_ratio", 0),
                avg_hold_hours=agg.get("avg_hold_hours", 0),
            )
        )

        # Per-ticker table
        if per_ticker:
            lines.append(templates.PER_TICKER_HEADER)
            for ticker, data in sorted(per_ticker.items()):
                m = data.get("metrics", {})
                lines.append(
                    templates.PER_TICKER_ROW.format(
                        ticker=ticker,
                        trades=m.get("total_trades", 0),
                        win_rate=m.get("win_rate", 0),
                        avg_return=m.get("avg_return_pct", 0),
                        sharpe=m.get("sharpe_ratio", 0),
                        max_dd=m.get("max_drawdown_pct", 0),
                    )
                )

        # Approach comparison
        if comparison:
            lines.append(templates.COMPARISON_HEADER)
            for approach, m in sorted(comparison.items()):
                pf = m.get("profit_factor", 0)
                pf_str = f"{pf:.4f}" if pf != float("inf") else "inf"
                lines.append(
                    templates.COMPARISON_ROW.format(
                        approach=approach,
                        trades=m.get("trades", 0),
                        win_rate=m.get("win_rate", 0),
                        avg_return=m.get("avg_return", 0),
                        total_return=m.get("total_return", 0),
                        sharpe=m.get("sharpe", 0),
                        max_dd=m.get("max_dd", 0),
                        pf=pf_str,
                    )
                )

        # Walk-forward folds
        if per_fold:
            lines.append(templates.WALK_FORWARD_HEADER)
            for fold in per_fold:
                m = fold.get("metrics", {})
                lines.append(
                    templates.WALK_FORWARD_ROW.format(
                        fold=fold.get("fold", 0),
                        ticker=fold.get("ticker", ""),
                        train_bars=fold.get("train_bars", 0),
                        test_bars=fold.get("test_bars", 0),
                        trades=m.get("total_trades", 0),
                        win_rate=m.get("win_rate", 0),
                        sharpe=m.get("sharpe_ratio", 0),
                    )
                )

        # Statistical significance
        if self.config.report.include_statistical_significance and agg.get("total_trades", 0) > 0:
            sig_report = self._compute_significance(agg, results)
            if sig_report:
                lines.append(templates.SIGNIFICANCE_SECTION.format(significance_report=sig_report))

        # Monte Carlo risk envelope (#447)
        self._append_monte_carlo(lines, results, base_name)

        # Config
        try:
            config_yaml = yaml.dump(config, default_flow_style=False, sort_keys=False)
        except Exception:
            config_yaml = str(config)
        lines.append(templates.CONFIG_SECTION.format(config_yaml=config_yaml))

        with open(path, "w") as f:
            f.write("\n".join(lines))

        logger.info("Markdown report: %s", path)
        return path

    def _compute_significance(self, agg: dict[str, Any], results: dict[str, Any]) -> str | None:
        """Compute DSR significance report from aggregated metrics."""
        try:
            from src.backtesting.statistical_significance import (
                format_significance_report,
            )

            total_trades = agg.get("total_trades", 0)
            if total_trades < 10:
                return None

            sharpe = agg.get("sharpe_ratio", 0)
            num_trials = self.config.report.num_trials

            from src.backtesting.metrics import DEFAULT_PERIODS_PER_YEAR

            per_trade_sr = sharpe / np.sqrt(DEFAULT_PERIODS_PER_YEAR) if sharpe != 0 else 0

            # Use actual per-trade returns if available, fall back to approximation
            all_returns = results.get("all_returns")
            if all_returns is not None and len(all_returns) > 0:
                returns_arr = np.asarray(all_returns, dtype=float)
            else:
                avg_return = agg.get("avg_return_pct", 0)
                returns_arr = np.array([avg_return] * total_trades)

            return format_significance_report(
                observed_sharpe=per_trade_sr,
                num_trials=num_trials,
                sample_size=total_trades,
                returns=returns_arr,
                annualized_sharpe=sharpe,
            )
        except Exception as e:
            logger.warning("Failed to compute statistical significance: %s", e)
            return None

    def _append_monte_carlo(self, lines: list[str], results: dict[str, Any], base_name: str) -> None:
        """Append the fold-aware Monte Carlo risk envelope section (#447).

        Renders the observed backtest beside the simulated distribution at the
        preregistered primary block length, plus the cross-check and
        cost-conditioning framing. Full sensitivity lives in the CSV artifacts.
        """
        report = results.get("monte_carlo")
        if not isinstance(report, MonteCarloRiskReport):
            return
        mode = "pooled" if report.pooled_folds else "fold-aware"
        if report.status != "ok" or report.primary is None:
            lines.append(
                templates.MONTE_CARLO_UNAVAILABLE.format(
                    mode=mode,
                    reason=report.reason or "no simulated envelope",
                    cost_summary=report.cost_summary,
                    cost_conditioning=report.cost_conditioning_note,
                )
            )
            return

        primary = report.primary

        def _format_quantile_pairs(metric: str) -> tuple[str, str]:
            pairs = primary.quantiles[metric]
            labels = " / ".join(f"{q * 100:g}%" for q, _ in pairs)
            values = " / ".join(f"{value:.4f}" for _, value in pairs)
            return labels, values

        lines.append(
            templates.MONTE_CARLO_HEADER.format(
                sampler=report.sampler,
                n_replicates=report.n_replicates,
                n_oos_days=report.n_oos_days,
                n_folds=report.n_folds,
                primary_block_length=report.primary_block_length,
                mode=mode,
                fold_boundary_note=report.fold_boundary_note,
            )
        )

        display = [
            (MDDAR, "Max drawdown (MDDaR)"),
            (TERMINAL_RETURN, "Terminal return"),
            (TIME_UNDER_WATER, "Time under water"),
            (LONGEST_LOSS_CLUSTER, "Longest loss cluster (days)"),
            (SHARPE, "Sharpe (cross-check)"),
        ]
        for metric, label in display:
            quantiles, simulated = _format_quantile_pairs(metric)
            lines.append(
                templates.MONTE_CARLO_ROW.format(
                    metric=label,
                    observed=f"{report.observed.get(metric, 0.0):.4f}",
                    quantiles=quantiles,
                    simulated=simulated,
                )
            )

        nav_pairs = primary.quantiles[TERMINAL_RETURN]
        nav_quantiles = " / ".join(f"{q * 100:g}%" for q, _ in nav_pairs)
        nav_values = " / ".join(f"{report.capital_base * (1.0 + value):.2f}" for _, value in nav_pairs)
        lines.append(
            templates.MONTE_CARLO_TAIL.format(
                p_terminal_loss=primary.p_terminal_loss,
                nav_quantiles=nav_quantiles,
                nav_values=nav_values,
                nav_observed=report.observed_terminal_nav,
                capital_base=report.capital_base,
                mc_se_mdd=primary.standard_error.get(MDDAR, 0.0),
                cost_summary=report.cost_summary,
                cost_conditioning=report.cost_conditioning_note,
                block_grid="/".join(str(b) for b in report.block_lengths),
                sensitivity_csv=f"{base_name}_monte_carlo_sensitivity.csv",
                quantiles_csv=f"{base_name}_monte_carlo_quantiles.csv",
            )
        )



def _make_serializable(obj: Any) -> Any:
    """Recursively convert non-serializable types."""
    if isinstance(obj, DenseMTMSeries):
        # Dense daily MTM series (#446): emit its compact JSON contract.
        return obj.to_json_dict()
    if isinstance(obj, MonteCarloRiskReport):
        # Fold-aware MC risk report (#447): emit its report-friendly summary.
        return obj.to_summary_dict()
    if isinstance(obj, pd.DataFrame):
        return _make_serializable(obj.to_dict(orient="records"))
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_serializable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and np.isinf(obj):
        return "inf"
    return obj


def _flatten_dict(d: dict, prefix: str = "") -> dict[str, Any]:
    """Flatten a nested dict for MLflow param logging."""
    items: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
        if isinstance(v, dict):
            items.update(_flatten_dict(v, key))
        else:
            items[key] = v
    return items
