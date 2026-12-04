"""
AggregationStep — combines fold results into combined OOS metrics.

compute_trade_metrics lives in utils/metrics.py and is re-exported here
for backward compatibility.
"""

from __future__ import annotations

import logging

import pandas as pd

from src.ark_quant.config.base import ArkQuantConfig
from src.ark_quant.pipeline.step import PipelineContext, PipelineStep, StepResult
from src.ark_quant.utils.metrics import compute_trade_metrics

logger = logging.getLogger("ark_quant.steps.metrics")

# Re-export so existing `from src.ark_quant.steps.metrics import compute_trade_metrics` still works
__all__ = ["AggregationStep", "compute_trade_metrics"]


class AggregationStep(PipelineStep):
    """Combine per-fold results into overall OOS metrics."""

    @property
    def name(self) -> str:
        return "aggregation"

    def execute(self, context: PipelineContext, config: ArkQuantConfig) -> StepResult:
        if not context.fold_results:
            return StepResult(success=False, message="No valid folds to aggregate")

        if not context.fold_trades:
            return StepResult(success=False, message="No fold trades to aggregate")

        combined = pd.concat(context.fold_trades, ignore_index=True)
        context.combined_trades = combined
        context.combined_metrics = compute_trade_metrics(combined)

        logger.info(
            f"COMBINED OOS:  Trades={context.combined_metrics['Count']}  "
            f"Return={context.combined_metrics['Return']:+.1%}  "
            f"CAGR={context.combined_metrics['CAGR']:.1%}  "
            f"Sharpe={context.combined_metrics['Sharpe']:.2f}  "
            f"Calmar={context.combined_metrics['Calmar']:.2f}  "
            f"WinRate={context.combined_metrics['WinRate']:.1%}  "
            f"MaxDD={context.combined_metrics['MaxDD']:.1%}"
        )

        return StepResult(success=True, message=f"Aggregated {len(context.fold_results)} folds")
