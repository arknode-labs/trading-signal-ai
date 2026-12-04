"""Build candidates and select the public model features."""

import pandas as pd

from src.ark_quant.config.base import ArkQuantConfig
from src.ark_quant.pipeline.candidate_source import CandidateSource, ParquetCandidateSource
from src.ark_quant.pipeline.step import PipelineContext, PipelineStep, StepResult
from src.config.features import MOMENTUM_FEATURES


class DataGenerationStep(PipelineStep):
    def __init__(self, candidate_source: CandidateSource | None = None) -> None:
        self._candidate_source = candidate_source or ParquetCandidateSource()

    @property
    def name(self) -> str:
        return "data_generation"

    def execute(self, context: PipelineContext, config: ArkQuantConfig) -> StepResult:
        try:
            candidates = self._candidate_source.build_candidates(config)
        except (OSError, ValueError) as error:
            return StepResult(success=False, message=str(error))

        if candidates.empty:
            return StepResult(success=False, message="No trades generated")

        candidates["entry_time"] = pd.to_datetime(candidates["entry_time"], utc=True)
        # The training step fits winsorization bounds separately on each training fold.
        candidates = candidates.drop(columns=["pnl_pct_winsorized"], errors="ignore")
        context.candidates = candidates.sort_values("entry_time", kind="stable").reset_index(drop=True)

        if config.model.enabled:
            features = [name for name in MOMENTUM_FEATURES if name in candidates]
            if not features:
                return StepResult(success=False, message="No model features found")
            context.valid_dir_features = features
            context.valid_meta_base = features
            context.valid_prof_features = features
            context.resolved_feature_set = "momentum"

        return StepResult(success=True, message=f"Generated {len(candidates)} candidates")
