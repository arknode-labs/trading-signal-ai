"""RawSignalEvaluationStep — evaluate a mechanical strategy's RAW rule signals
per period, training NO model.

Drop-in replacement for WalkForwardTrainingStep when ``model.enabled`` is False.
Partitions ``context.candidates`` into EVALUATION PERIODS (config.folds — which in
raw mode are NOT retraining windows). Every candidate in a period is kept (no model
filter). Populates ``fold_results``/``fold_trades`` exactly like the training step
so Aggregation/Portfolio/Report run unchanged.
"""

from __future__ import annotations

import logging

import pandas as pd

from src.ark_quant.config.base import ArkQuantConfig
from src.ark_quant.pipeline.step import PipelineContext, PipelineStep, StepResult
from src.ark_quant.utils.folds import build_fold_periods
from src.ark_quant.utils.metrics import compute_trade_metrics

logger = logging.getLogger("ark_quant.steps.raw_signals")


def _confidence_ic(df: pd.DataFrame) -> float:
    """Spearman rank IC of the rule's own ``confidence`` vs realized ``pnl_pct``.

    Returns nan when there are <2 trades, no ``confidence`` column, or `confidence`
    has zero variance (constant) — the last short-circuited via ``nunique() < 2`` so
    no scipy ConstantInputWarning is emitted.
    """
    if len(df) < 2 or "confidence" not in df.columns or df["confidence"].nunique() < 2:
        return float("nan")
    return float(df["confidence"].corr(df["pnl_pct"], method="spearman"))


class RawSignalEvaluationStep(PipelineStep):
    """Per-period evaluation of raw rule signals (no model)."""

    @property
    def name(self) -> str:
        return "raw_signal_evaluation"

    def execute(self, context: PipelineContext, config: ArkQuantConfig) -> StepResult:
        df = context.candidates
        if df.empty:
            return StepResult(success=False, message="No candidates to evaluate")

        # Surface the actual silent-FIFO case: a priority_col the candidates don't carry.
        if config.portfolio.enabled and config.portfolio.priority_col not in df.columns:
            logger.warning(
                f"Raw-signal mode: portfolio.priority_col={config.portfolio.priority_col!r} is not a "
                f"candidate column; portfolio will fall back to FIFO (entry_time) ordering. Ensure the "
                f"strategy emits a signal confidence (set priority_col='confidence')."
            )

        periods = build_fold_periods(config.folds)
        min_trades = config.folds.min_test_trades

        for label, start, end, is_sealed_holdout in periods:
            mask = (df["entry_time"] >= start) & (df["entry_time"] < end)
            period_df = df[mask].copy().reset_index(drop=True)

            if len(period_df) < min_trades:
                # #229: a starved evaluation period is a run-level error (it would
                # otherwise silently vanish from the pooled aggregates), unless the
                # operator opts back into skipping via folds.allow_fold_skip.
                detail = f"Period {label}: insufficient trades ({len(period_df)} < min_test_trades={min_trades})"
                if config.folds.allow_fold_skip:
                    logger.warning(f"{detail} — skipping (folds.allow_fold_skip=True)")
                    continue
                raise ValueError(f"{detail}. Set folds.allow_fold_skip=true to skip starved periods explicitly.")

            metrics = compute_trade_metrics(period_df)
            ic = _confidence_ic(period_df)
            fold_result = {
                "fold": label,
                "train_size": 0,  # raw mode: no training window
                "test_size": len(period_df),
                "filtered_size": len(period_df),  # no model filter -> all candidates kept
                "IC": ic,
                "is_sealed_holdout": is_sealed_holdout,
                **metrics,
            }
            context.fold_trades.append(period_df)
            context.fold_results.append(fold_result)

            logger.info(
                f"Period {label}: N={len(period_df)} IC={ic:.3f} "
                f"Sharpe={metrics['Sharpe']:.2f} Calmar={metrics['Calmar']:.2f} "
                f"WinRate={metrics['WinRate']:.1%} MaxDD={metrics['MaxDD']:.1%} "
                f"Return={metrics['Return']:+.1%}"
            )

        if not context.fold_results:
            return StepResult(success=False, message="No evaluation periods met min_test_trades")

        return StepResult(success=True, message=f"Evaluated {len(context.fold_results)} periods (raw signals)")
