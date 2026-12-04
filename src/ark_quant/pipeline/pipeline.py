"""
Pipeline orchestrator — runs ordered PipelineSteps with shared PipelineContext.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from src.ark_quant.config.base import ArkQuantConfig
from src.ark_quant.pipeline.step import PipelineContext, PipelineStep

logger = logging.getLogger("ark_quant.pipeline")


def _warn_ignored_retraining_fields(config: ArkQuantConfig) -> None:
    """Warn (do not crash) that ML-only settings are ignored in raw-signal mode."""
    r = config.retraining
    ignored: list[str] = []
    if r.use_regressor:
        ignored.append("retraining.use_regressor")
    if r.half_life_days is not None:
        ignored.append("retraining.half_life_days")

    logger.warning(
        "Raw-signal mode (model.enabled=false): no model is trained; retraining.* and "
        "threshold are ignored" + (f" (explicitly set: {', '.join(ignored)})" if ignored else "") + "."
    )


class Pipeline:
    """Ordered step orchestrator with shared context.

    Usage::

        pipeline = Pipeline.walkforward(config)
        result = pipeline.run()
    """

    def __init__(self, steps: list[PipelineStep], config: ArkQuantConfig) -> None:
        self.steps = steps
        self.config = config
        self.context = PipelineContext()

    def run(self) -> dict[str, Any]:
        """Execute all steps in order. Returns results dict."""
        logger.info(f"=== ArkQuant Pipeline: {self.config.experiment_name} ===")
        logger.info(f"Steps: {[s.name for s in self.steps]}")

        start = time.time()

        for step in self.steps:
            logger.info(f"\n--- Step: {step.name} ---")
            step_start = time.time()
            result = step.execute(self.context, self.config)
            elapsed = time.time() - step_start

            if not result.success:
                logger.error(f"Step {step.name} failed: {result.message}")
                return {
                    "success": False,
                    "failed_step": step.name,
                    "error": result.message,
                    "elapsed_seconds": time.time() - start,
                }

            logger.info(f"Step {step.name} completed in {elapsed:.1f}s")

        total = time.time() - start
        logger.info(f"\n=== Pipeline complete in {total:.1f}s ===")

        return {
            "success": True,
            "config": self.config.to_dict(),
            "fold_results": self.context.fold_results,
            "combined_metrics": self.context.combined_metrics,
            "portfolio_metrics": self.context.portfolio_metrics,
            "portfolio_metrics_baseline": self.context.portfolio_metrics_baseline,
            "metadata": self.context.metadata,
            "elapsed_seconds": total,
        }

    @classmethod
    def walkforward(cls, config: ArkQuantConfig) -> Pipeline:
        """Factory: standard walk-forward pipeline.

        Steps: data_generation → training → aggregation → portfolio → report.
        When ``config.model.enabled`` is False, delegates to ``raw_signals``.
        """
        if not config.model.enabled:
            return cls.raw_signals(config)

        from src.ark_quant.steps.data_generation import DataGenerationStep
        from src.ark_quant.steps.metrics import AggregationStep
        from src.ark_quant.steps.portfolio import PortfolioStep
        from src.ark_quant.steps.report import ReportStep
        from src.ark_quant.steps.training import WalkForwardTrainingStep

        steps: list[PipelineStep] = [
            DataGenerationStep(),
            WalkForwardTrainingStep(),
            AggregationStep(),
        ]

        if config.portfolio.enabled:
            steps.append(PortfolioStep())

        steps.append(ReportStep())

        return cls(steps, config)

    @classmethod
    def raw_signals(cls, config: ArkQuantConfig) -> Pipeline:
        """Factory: raw-signal (no-ML) pipeline.

        Steps: data_generation → raw_signal_evaluation → aggregation → portfolio → report.
        Trains ZERO models — evaluates the strategy's raw rule signals per EVALUATION
        PERIOD (config.folds are NOT retraining windows here).
        """
        from src.ark_quant.steps.data_generation import DataGenerationStep
        from src.ark_quant.steps.metrics import AggregationStep
        from src.ark_quant.steps.portfolio import PortfolioStep
        from src.ark_quant.steps.raw_signals import RawSignalEvaluationStep
        from src.ark_quant.steps.report import ReportStep

        _warn_ignored_retraining_fields(config)

        steps: list[PipelineStep] = [
            DataGenerationStep(),
            RawSignalEvaluationStep(),
            AggregationStep(),
        ]

        if config.portfolio.enabled:
            steps.append(PortfolioStep())

        steps.append(ReportStep())

        return cls(steps, config)
