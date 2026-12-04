"""
WalkForwardTrainingStep — iterates folds, delegates to FoldTrainer.

Extracted from walkforward_backtest_ark.py run_walkforward() fold loop.
"""

from __future__ import annotations

import logging


from src.ark_quant.config.base import ArkQuantConfig
from src.ark_quant.pipeline.step import PipelineContext, PipelineStep, StepResult
from src.ark_quant.training.trainer import FoldTrainer
from src.ark_quant.utils.decay import compute_decay_weights
from src.ark_quant.utils.folds import (
    FoldPeriod,
    bar_timedelta,
    build_fold_periods,
    compute_label_end_times,
    compute_train_mask,
)
from src.ark_quant.utils.winsorize import apply_winsor_bounds, fit_winsor_bounds

logger = logging.getLogger("ark_quant.steps.training")


class WalkForwardTrainingStep(PipelineStep):
    """Per-fold walk-forward training with expanding window."""

    @property
    def name(self) -> str:
        return "walkforward_training"

    def execute(self, context: PipelineContext, config: ArkQuantConfig) -> StepResult:
        df = context.candidates
        if df.empty:
            return StepResult(success=False, message="No candidates to train on")

        # Note: config.retraining.nthread controls XGBoost's per-model thread count
        # via the nthread parameter in FoldTrainer. BLAS thread pools (OMP/MKL/OpenBLAS)
        # are sized at numpy import time and cannot be changed here. To limit BLAS threads,
        # set OMP_NUM_THREADS in the shell before invoking python -m src.ark_quant.
        if config.retraining.nthread:
            logger.info(f"XGBoost nthread={config.retraining.nthread} (BLAS threads unchanged — set env before import)")

        # Build fold periods
        fold_periods = self._build_fold_periods(config)

        # Create trainer
        trainer = FoldTrainer(
            use_regressor=config.retraining.use_regressor,
            gpu=config.retraining.gpu,
            seed=config.seed,
        )


        threshold = config.retraining.threshold
        per_direction = config.retraining.mode == "per_direction"

        # Leakage hardening (#229): purge the training window on each label's END
        # time (exit_time / sim horizon), not entry_time, so a label that resolves
        # inside the test window is excluded. `legacy_no_purge` restores the old
        # (leaky) entry_time mask and is loud about it.
        bar = bar_timedelta(config.data.timeframe)
        label_end_times = compute_label_end_times(df, config.data, bar)
        if config.folds.legacy_no_purge:
            logger.warning(
                "folds.legacy_no_purge=True: DEPRECATED pre-#229 training mask "
                "(entry_time < test_start) — labels resolving inside the test window "
                "WILL leak into training. Remove this flag to get the purged default."
            )
        else:
            logger.info(
                f"Label-end purge active: purge_bars={config.folds.purge_bars}, "
                f"embargo_bars={config.folds.embargo_bars} (bar={bar})"
            )

        for fold_label, test_start, test_end, is_sealed_holdout in fold_periods:
            train_mask = compute_train_mask(df["entry_time"], label_end_times, test_start, config.folds, bar)
            test_mask = (df["entry_time"] >= test_start) & (label_end_times < test_end)

            train_df = df[train_mask].copy()
            test_df = df[test_mask].copy()

            if len(train_df) < config.folds.min_train_trades:
                self._handle_starved_fold(config, fold_label, "training", len(train_df), config.folds.min_train_trades)
                continue
            if len(test_df) < config.folds.min_test_trades:
                self._handle_starved_fold(config, fold_label, "test", len(test_df), config.folds.min_test_trades)
                continue

            assert train_df["entry_time"].max() < test_df["entry_time"].min(), (
                f"Look-ahead detected! Train max={train_df['entry_time'].max()}, Test min={test_df['entry_time'].min()}"
            )

            logger.info(f"\n--- Fold {fold_label}: train={len(train_df)}, test={len(test_df)} ---")

            # Leakage hardening (#231): winsorization bounds for the regressor
            # target are fit on THIS fold's training slice only, then applied
            # (never refit) to both train and test. Fitting on the full
            # pre-split candidate frame (the pre-#231 behavior) let later
            # folds' PnL tails inform earlier folds' training clip bounds.
            winsor_bounds: tuple[float, float] | None = None
            if config.retraining.use_regressor:
                if "pnl_pct" not in train_df.columns:
                    raise ValueError(
                        f"Fold {fold_label}: retraining.use_regressor=True requires a 'pnl_pct' "
                        "column to fit winsorization bounds on the training slice"
                    )
                winsor_bounds = fit_winsor_bounds(train_df["pnl_pct"])
                train_df["pnl_pct_winsorized"] = apply_winsor_bounds(train_df["pnl_pct"], winsor_bounds)
                test_df["pnl_pct_winsorized"] = apply_winsor_bounds(test_df["pnl_pct"], winsor_bounds)
                logger.info(
                    f"  Fold {fold_label}: winsor bounds (train-fitted) = "
                    f"[{winsor_bounds[0]:.4f}, {winsor_bounds[1]:.4f}]"
                )

            # Compute decay weights
            train_weights = None
            if config.retraining.half_life_days:
                train_weights = compute_decay_weights(train_df["entry_time"], config.retraining.half_life_days)
                logger.info(
                    f"  Decay weights: half_life={config.retraining.half_life_days}d, "
                    f"min={train_weights.min():.4f}, max={train_weights.max():.4f}"
                )

            if per_direction:
                fold_result = trainer.train_per_direction_fold(
                    train_df,
                    test_df,
                    context.valid_prof_features,
                    threshold,
                    fold_label,
                    train_weights=train_weights,
                    save_dir=config.retraining.save_fold_models,
                    feature_set=context.resolved_feature_set,
                    strategy_name=config.data.strategy_name,
                    half_life_days=config.retraining.half_life_days,
                    threshold_mode=config.retraining.threshold_mode,
                    quantile_window_days=config.retraining.quantile_window_days,
                    quantile=config.retraining.quantile,
                    quantile_min_history=config.retraining.quantile_min_history,
                )
            else:
                fold_result = trainer.train_unified_fold(
                    train_df,
                    test_df,
                    context.valid_dir_features,
                    context.valid_meta_base,
                    threshold,
                    fold_label,
                    train_weights=train_weights,
                    save_fold_models=config.retraining.save_fold_models,
                )

            if fold_result is None:
                continue

            fold_result["is_sealed_holdout"] = is_sealed_holdout
            if winsor_bounds is not None:
                fold_result["winsor_bounds"] = {"lower": winsor_bounds[0], "upper": winsor_bounds[1]}
            filtered_trades = fold_result.pop("_filtered_trades")
            context.fold_trades.append(filtered_trades)
            context.fold_results.append(fold_result)

        if not context.fold_results:
            return StepResult(success=False, message="No valid folds completed")

        return StepResult(success=True, message=f"Trained {len(context.fold_results)} folds")

    @staticmethod
    def _handle_starved_fold(config: ArkQuantConfig, fold_label: str, kind: str, n: int, minimum: int) -> None:
        """Hard-fail (or, with the explicit escape hatch, warn+skip) a starved fold.

        Pre-#229 this was a silent ``continue`` so a fold with too few train/test
        trades vanished from the aggregates. Now it raises a run-level ValueError
        naming the fold, unless ``folds.allow_fold_skip=True`` opts back into skipping.
        """
        detail = f"Fold {fold_label}: insufficient {kind} data ({n} < min={minimum})"
        if config.folds.allow_fold_skip:
            logger.warning(f"{detail} — skipping (folds.allow_fold_skip=True)")
            return
        raise ValueError(f"{detail}. Set folds.allow_fold_skip=true to skip starved folds explicitly.")

    def _build_fold_periods(self, config: ArkQuantConfig) -> list[FoldPeriod]:
        """Build fold period tuples from config (shared with raw-signal mode)."""
        return build_fold_periods(config.folds)
