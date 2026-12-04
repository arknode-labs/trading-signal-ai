"""
PipelineStep ABC, StepResult, and PipelineContext.

Defines the interface for composable pipeline steps in ark_quant.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class StepResult:
    """Result from a pipeline step execution."""

    success: bool = True
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)


class PipelineContext:
    """Shared mutable state passed between pipeline steps.

    Accumulates data as each step executes:
    - candidates: All generated candidate trades
    - fold_results: Per-fold metrics dicts
    - fold_trades: Per-fold filtered trades DataFrames
    - combined_trades: All OOS trades concatenated
    - combined_metrics: Aggregated metrics across all folds
    - portfolio_trades: Portfolio-simulated trades (optional)
    - portfolio_metrics: Portfolio-level metrics (optional)
    - metadata: Arbitrary key-value pairs for reporting
    """

    def __init__(self) -> None:
        self.candidates: pd.DataFrame = pd.DataFrame()
        self.fold_results: list[dict[str, Any]] = []
        self.fold_trades: list[pd.DataFrame] = []
        self.combined_trades: pd.DataFrame = pd.DataFrame()
        self.combined_metrics: dict[str, Any] = {}
        self.portfolio_trades: pd.DataFrame | None = None
        self.portfolio_metrics: dict[str, Any] | None = None
        # Overlay-OFF baseline metrics on the SAME OOS trades, set only when a drawdown
        # overlay is enabled (RC-2026-009) — the apples-to-apples reference for the
        # relative R2 grade (Calmar-lift). None for every non-overlay run.
        self.portfolio_metrics_baseline: dict[str, Any] | None = None
        self.metadata: dict[str, Any] = {}

        # Feature resolution (populated by DataGenerationStep)
        self.valid_dir_features: list[str] = []
        self.valid_meta_base: list[str] = []
        self.valid_prof_features: list[str] | dict[str, list[str]] = []
        self.resolved_feature_set: str = "unified"

    def assert_ready_for(self, step_name: str) -> None:
        """Assert the context holds the fields ``step_name`` requires.

        Opt-in diagnostic guard encoding the pipeline's implicit ordering
        constraints (e.g. AggregationStep needs candidates populated). Not
        called inside ``PipelineStep.execute`` by default — the steps report
        missing prerequisites as ``StepResult(success=False)`` for graceful
        fail-fast; this raises ``AssertionError`` instead and is meant for
        tests / explicit callers that want a hard precondition check.

        Args:
            step_name: The ``PipelineStep.name`` about to run.
        """
        if step_name in ("walkforward_training", "raw_signal_evaluation", "aggregation"):
            assert not self.candidates.empty, f"{step_name}: candidates not populated (run data_generation first)"
        if step_name == "aggregation":
            assert self.fold_trades, f"{step_name}: fold_trades empty (run training/raw_signal_evaluation first)"
        if step_name == "walkforward_training":
            assert self.valid_dir_features or self.valid_prof_features, (
                f"{step_name}: feature lists empty (data_generation feature resolution did not run)"
            )


class PipelineStep(ABC):
    """Abstract base class for pipeline steps."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Step name for logging."""

    @abstractmethod
    def execute(self, context: PipelineContext, config: Any) -> StepResult:
        """Execute this step, mutating context as needed.

        Args:
            context: Shared pipeline state.
            config: ArkQuantConfig instance.

        Returns:
            StepResult indicating success/failure.
        """
