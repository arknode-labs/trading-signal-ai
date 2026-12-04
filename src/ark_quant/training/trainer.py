"""
FoldTrainer — per-fold XGBoost training logic extracted from walkforward_backtest_ark.py.

Supports classifier (direction_label) and regressor (pnl_pct_winsorized) modes,
per-direction profitability models, Platt calibration, and out-of-fold prediction.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit, train_test_split

from src.ark_train.config.base import XGBoostConfig
from src.config.features import (
    XGBOOST_DIRECTION_PARAMS,
    XGBOOST_DIRECTION_REGRESSOR_PARAMS,
    XGBOOST_NON_CONSTRUCTOR_KEYS,
)
from src.config.paths import DIRECTION_CALIBRATOR, DIRECTION_MODEL

logger = logging.getLogger("ark_quant.trainer")


def _trailing_quantile_cutoffs(
    test_combined: pd.DataFrame,
    window_days: int,
    quantile: float,
    min_history: int,
    warmup: pd.DataFrame | None = None,
) -> tuple[list[Any], dict[Any, float]]:
    """Causal trailing-quantile selection core — returns kept indices + cutoffs.

    Behavior-preserving extraction of the selection loop shared by
    ``trailing_quantile_filter`` (which needs only the kept indices) and the
    PRFS Lane R candidate dump (which also needs the per-row trailing cutoff).

    Returns:
        keep_idx: list of test_combined indices that clear their trailing cutoff
                  (identical to the prior ``trailing_quantile_filter`` selection).
        cutoffs: mapping from a *non-warmup, finite-prob* test_combined index to
                 the trailing-window quantile cutoff applied to that row. Rows
                 skipped for insufficient history (< min_history) are absent;
                 warmup rows and non-finite-prob rows are never included.
    """
    keep_idx: list[Any] = []
    cutoffs: dict[Any, float] = {}
    for direction, grp in test_combined.groupby("direction"):
        g = grp.sort_values("entry_time")
        if warmup is not None and not warmup.empty:
            w = warmup[warmup["direction"] == direction]
            if not w.empty:
                w = w[["entry_time", "direction", "prof_prob"]].copy()
                w["_warmup"] = True
                g = g.copy()
                g["_warmup"] = False
                g = pd.concat([w, g], ignore_index=False).sort_values("entry_time")
        if "_warmup" not in g.columns:
            g = g.copy()
            g["_warmup"] = False
        times = g["entry_time"].values
        probs = g["prof_prob"].to_numpy(dtype=float)
        is_warmup = g["_warmup"].to_numpy(dtype=bool)
        idx = g.index.to_numpy()
        start = 0
        for i in range(len(g)):
            if is_warmup[i] or not np.isfinite(probs[i]):
                continue
            lo = times[i] - np.timedelta64(window_days, "D")
            while times[start] < lo:
                start += 1
            hist = probs[start:i]
            hist = hist[np.isfinite(hist)]
            if len(hist) < min_history:
                continue
            cutoff = float(np.quantile(hist, quantile))
            cutoffs[idx[i]] = cutoff
            if probs[i] >= cutoff:
                keep_idx.append(idx[i])
    return keep_idx, cutoffs


def trailing_quantile_filter(
    test_combined: pd.DataFrame,
    window_days: int,
    quantile: float,
    min_history: int,
    warmup: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Causal trailing-quantile trade selection.

    Keeps trades whose ``prof_prob`` clears the *quantile* of same-direction
    predictions over the prior ``window_days``. Strictly causal: each trade is
    compared only against predictions made before its own ``entry_time`` (an
    executor can replicate this by keeping a trailing history of its own
    predictions). Trades arriving before ``min_history`` prior predictions
    exist are skipped. Non-finite prof_prob (unmodeled directions) never
    selects and never enters the history.

    ``warmup`` optionally seeds the trailing history (entry_time, direction,
    prof_prob rows strictly BEFORE the test period — e.g. the fold model's
    predictions on the tail of its own training window). Warmup rows are
    history only: they are never selected. Without warmup the first
    ``min_history`` candidates of every fold are unselectable, which starves
    short folds (monthly folds, partial years).
    """
    keep_idx, _ = _trailing_quantile_cutoffs(test_combined, window_days, quantile, min_history, warmup=warmup)
    if not keep_idx:
        return test_combined.iloc[0:0].copy()
    return test_combined.loc[keep_idx].sort_values("entry_time").copy()


# Columns written by the PRFS Lane R candidate dump (MC-2026-001 Phase 1).
PRFS_DUMP_COLUMNS = (
    "ticker",
    "entry_time",
    "direction",
    "prof_prob",
    "passed_gate",
    "threshold_at_entry",
    "fold_id",
    "seed",
)


def _dump_lane_r_candidates(
    dump_dir: str,
    test_combined: pd.DataFrame,
    keep_idx: list[Any],
    cutoffs: dict[Any, float],
    fold_label: str,
    seed: int,
) -> None:
    """Write the pre-filter candidate set for one fold x seed as a parquet (Lane R).

    Side-effect-only sink for the PRFS gate-precision analysis. One parquet per
    fold x seed under ``dump_dir`` containing the spec column set
    (``PRFS_DUMP_COLUMNS``). ``passed_gate`` is True iff the row cleared the
    trailing-quantile gate (index in ``keep_idx``); ``threshold_at_entry`` is the
    trailing-window cutoff applied to the row (NaN for rows skipped on
    insufficient history or unmodeled directions).

    Any failure is logged as a warning and swallowed so the dump can never break
    training.
    """
    try:
        out_dir = Path(dump_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        kept = set(keep_idx)
        dump = pd.DataFrame(
            {
                "ticker": test_combined["ticker"].to_numpy(),
                "entry_time": test_combined["entry_time"].to_numpy(),
                "direction": test_combined["direction"].to_numpy(),
                "prof_prob": test_combined["prof_prob"].to_numpy(dtype=float),
            },
            index=test_combined.index,
        )
        dump["passed_gate"] = [idx in kept for idx in test_combined.index]
        dump["threshold_at_entry"] = [cutoffs.get(idx, float("nan")) for idx in test_combined.index]
        dump["fold_id"] = fold_label
        dump["seed"] = seed
        dump = dump[list(PRFS_DUMP_COLUMNS)].reset_index(drop=True)

        out_path = out_dir / f"fold_{fold_label}_seed_{seed}.parquet"
        dump.to_parquet(out_path, index=False)
        logger.info(f"  PRFS Lane R dump: {len(dump)} candidates -> {out_path}")
    except Exception as e:
        # Dump must never break training (non-invasiveness rule).
        logger.warning(f"  PRFS Lane R dump failed (continuing): {e}")


class FoldTrainer:
    """Trains XGBoost models for a single walk-forward fold.

    Extracted from walkforward_backtest_ark.py to enable testing and reuse.
    """

    def __init__(
        self,
        xgb_params: XGBoostConfig | None = None,
        use_regressor: bool = False,
        gpu: bool = False,
        seed: int = 42,
    ) -> None:
        self.seed = seed
        if xgb_params is None:
            xgb_params = XGBoostConfig(
                max_depth=XGBOOST_DIRECTION_PARAMS["max_depth"],
                learning_rate=XGBOOST_DIRECTION_PARAMS["learning_rate"],
                n_estimators=XGBOOST_DIRECTION_PARAMS["n_estimators"],
                subsample=XGBOOST_DIRECTION_PARAMS["subsample"],
                colsample_bytree=XGBOOST_DIRECTION_PARAMS["colsample_bytree"],
                min_child_weight=XGBOOST_DIRECTION_PARAMS["min_child_weight"],
            )
        if gpu:
            xgb_params.device = "cuda"
            xgb_params.tree_method = "hist"

        self.xgb_params = xgb_params
        self.use_regressor = use_regressor

    # ── Classifier Training ──────────────────────────────────

    def train_classifier(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        label: str = "model",
        sample_weight: np.ndarray | None = None,
        cal_fraction: float = 0.2,
        min_split_rows: int = 20,
    ) -> tuple[Any, Any, float, dict[str, Any] | None]:
        """Train and Platt-calibrate an XGBoost classifier.

        Calibration uses a **nested holdout**: the chronological tail of the
        train partition (``cal_fraction`` of it) is withheld from the model
        fit and used only to fit the Platt (sigmoid) calibrator, so the
        calibrator never sees rows the model was trained on. This replaces
        the prior same-sample calibration (``model.fit(X_train, y_train)``
        then ``CalibratedClassifierCV(...).fit(X_train, y_train)`` again),
        which optimistically calibrated on the model's own training rows.

        Returns (calibrated_model, raw_model, val_auc, calibration_info).
        ``calibration_info`` is a dict recording the nested split
        (``n_fit``, ``n_cal``, ``cal_fraction``, ``method``) for the
        training report, or ``None`` if calibration did not run (single
        class, too little data to carve a holdout, or FrozenEstimator
        unavailable) — in that case the model is returned uncalibrated
        rather than falling back to same-sample calibration.
        Returns (None, None, 0.5, None) if training fails.
        """
        nan_count = int(X.isnull().values.sum())
        if nan_count > 0:
            nan_cols = X.columns[X.isnull().any()].tolist()
            logger.warning(f"  {label}: filled {nan_count} NaN values with 0 in columns: {nan_cols[:5]}")
            X = X.fillna(0)

        if len(y.unique()) < 2:
            logger.warning(f"  {label}: single class {y.unique()}, skipping")
            return None, None, 0.5, None

        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=False)

        # Nested calibration split: carve a chronological tail off the train
        # partition (never shuffled) for calibration ONLY. The model fits on
        # X_fit; X_cal is a held-out tail of train the model never saw.
        n_train = len(X_train)
        n_cal = round(n_train * cal_fraction)
        split_at = n_train - n_cal
        can_nest = n_cal >= min_split_rows and split_at >= min_split_rows
        if can_nest:
            X_fit, y_fit = X_train.iloc[:split_at], y_train.iloc[:split_at]
            X_cal, y_cal = X_train.iloc[split_at:], y_train.iloc[split_at:]
            if y_fit.nunique() < 2 or y_cal.nunique() < 2:
                can_nest = False
        if not can_nest:
            logger.warning(
                f"  {label}: train partition too small/imbalanced for a nested calibration "
                f"holdout (n_train={n_train}, cal_fraction={cal_fraction}); training WITHOUT "
                "Platt calibration rather than calibrating on the model's own fit sample."
            )
            X_fit, y_fit = X_train, y_train
            X_cal, y_cal = None, None
            split_at = n_train

        pos_ratio = y_fit.mean()
        scale_weight = (1 - pos_ratio) / pos_ratio if pos_ratio > 0 else 1.0

        nthread = int(os.environ.get("OMP_NUM_THREADS", 0)) or None
        model = xgb.XGBClassifier(
            n_estimators=self.xgb_params.n_estimators,
            max_depth=self.xgb_params.max_depth,
            learning_rate=self.xgb_params.learning_rate,
            subsample=self.xgb_params.subsample,
            colsample_bytree=self.xgb_params.colsample_bytree,
            min_child_weight=self.xgb_params.min_child_weight,
            objective=self.xgb_params.objective,
            eval_metric=self.xgb_params.eval_metric,
            tree_method=self.xgb_params.tree_method,
            scale_pos_weight=scale_weight,
            early_stopping_rounds=20,
            random_state=self.seed,
            device=self.xgb_params.device,
            nthread=nthread,
        )
        fit_kwargs: dict[str, Any] = {
            "eval_set": [(X_fit, y_fit), (X_val, y_val)],
            "verbose": False,
        }
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight[: len(X_fit)]
        model.fit(X_fit, y_fit, **fit_kwargs)

        preds = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, preds) if len(y_val.unique()) >= 2 else 0.5

        calibration_info: dict[str, Any] | None = None
        calibrated = model
        if X_cal is not None:
            # Platt calibration (requires scikit-learn >= 1.4 for FrozenEstimator)
            try:
                from sklearn.frozen import FrozenEstimator

                calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid", cv=5)
                calibrated.fit(X_cal, y_cal)
                calibration_info = {
                    "method": "nested_holdout",
                    "n_train": n_train,
                    "n_fit": len(X_fit),
                    "n_cal": len(X_cal),
                    "cal_fraction": cal_fraction,
                }
            except ImportError:
                logger.error(
                    f"  {label}: sklearn.frozen.FrozenEstimator not available (requires scikit-learn >= 1.4). "
                    "Using UNCALIBRATED model — threshold comparisons may be unreliable."
                )
                calibrated = model
            except Exception as e:
                logger.warning(f"  Platt calibration failed ({label}): {e}. Using uncalibrated model.")
                calibrated = model

        return calibrated, model, auc, calibration_info

    # ── Regressor Training ───────────────────────────────────

    def train_regressor(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        label: str = "model",
        sample_weight: np.ndarray | None = None,
        n_samples: int | None = None,
    ) -> tuple[Any, float, float, float]:
        """Train an XGBRegressor on continuous targets.

        Returns (model, val_rmse, val_ic, val_dir_acc).
        Returns (None, 0.0, 0.0, 0.5) if training fails.
        """
        nan_count = int(X.isnull().values.sum())
        if nan_count > 0:
            nan_cols = X.columns[X.isnull().any()].tolist()
            logger.warning(f"  {label}: filled {nan_count} NaN values with 0 in columns: {nan_cols[:5]}")
            X = X.fillna(0)

        params = {k: v for k, v in XGBOOST_DIRECTION_REGRESSOR_PARAMS.items() if k not in XGBOOST_NON_CONSTRUCTOR_KEYS}
        params["random_state"] = self.seed

        effective_n = n_samples if n_samples is not None else len(X)
        low_data_threshold = XGBOOST_DIRECTION_REGRESSOR_PARAMS.get("low_data_threshold", 5000)
        if effective_n < low_data_threshold:
            params["max_depth"] = XGBOOST_DIRECTION_REGRESSOR_PARAMS.get("low_data_max_depth", 3)
            params["min_child_weight"] = XGBOOST_DIRECTION_REGRESSOR_PARAMS.get("low_data_min_child_weight", 10)
            logger.info(
                f"  {label}: Low-data regularization (n={effective_n} < {low_data_threshold}): "
                f"max_depth={params['max_depth']}, min_child_weight={params['min_child_weight']}"
            )

        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=False)

        nthread = int(os.environ.get("OMP_NUM_THREADS", 0)) or None
        model = xgb.XGBRegressor(
            early_stopping_rounds=20,
            nthread=nthread,
            **params,
        )
        fit_kwargs: dict[str, Any] = {
            "eval_set": [(X_train, y_train), (X_val, y_val)],
            "verbose": False,
        }
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight[: len(X_train)]
        model.fit(X_train, y_train, **fit_kwargs)

        val_preds = model.predict(X_val)
        val_rmse = float(np.sqrt(np.mean((y_val - val_preds) ** 2)))
        val_ic, _ = spearmanr(y_val, val_preds)
        val_dir_acc = float(np.mean(np.sign(val_preds) == np.sign(y_val)))

        logger.info(f"  {label}: RMSE={val_rmse:.6f} IC={val_ic:.4f} DirAcc={val_dir_acc:.1%}")

        return model, val_rmse, float(val_ic), val_dir_acc

    # ── Out-of-Fold Predictions ──────────────────────────────

    def generate_oof_classifier(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_splits: int = 5,
        sample_weight: np.ndarray | None = None,
    ) -> np.ndarray:
        """Generate OOF classifier predictions via TimeSeriesSplit.

        Rows that precede the first split's test window (``TimeSeriesSplit``'s
        first chunk) never fall in any ``test_idx`` and therefore have no
        leakage-free prediction. Those rows are left ``NaN`` — they are
        NEVER backfilled from a later-trained fold model. (Previously they
        were backfilled from the *last* fold's model, whose training set
        includes those exact rows — i.e. an in-sample prediction masquerading
        as out-of-fold. Callers MUST exclude NaN rows from any downstream use
        of this array; see ``train_unified_fold``.)
        """
        tscv = TimeSeriesSplit(n_splits=n_splits)
        oof = np.full(len(X), np.nan)

        nthread = int(os.environ.get("OMP_NUM_THREADS", 0)) or None
        for train_idx, test_idx in tscv.split(X):
            fold_model = xgb.XGBClassifier(
                n_estimators=self.xgb_params.n_estimators,
                max_depth=self.xgb_params.max_depth,
                learning_rate=self.xgb_params.learning_rate,
                subsample=self.xgb_params.subsample,
                colsample_bytree=self.xgb_params.colsample_bytree,
                random_state=self.seed,
                nthread=nthread,
            )
            fit_kwargs: dict[str, Any] = {}
            if sample_weight is not None:
                fit_kwargs["sample_weight"] = sample_weight[train_idx]
            fold_model.fit(X.iloc[train_idx], y.iloc[train_idx], **fit_kwargs)
            oof[test_idx] = fold_model.predict_proba(X.iloc[test_idx])[:, 1]

        return oof

    def generate_oof_regressor(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_splits: int = 5,
        sample_weight: np.ndarray | None = None,
    ) -> np.ndarray:
        """Generate OOF regressor predictions via TimeSeriesSplit.

        Rows that precede the first split's test window are left ``NaN`` and
        are NEVER backfilled from a later-trained fold model — see
        ``generate_oof_classifier`` for the rationale. Callers MUST exclude
        NaN rows from any downstream use of this array.
        """
        tscv = TimeSeriesSplit(n_splits=n_splits)
        oof = np.full(len(X), np.nan)

        params = {k: v for k, v in XGBOOST_DIRECTION_REGRESSOR_PARAMS.items() if k not in XGBOOST_NON_CONSTRUCTOR_KEYS}
        params["random_state"] = self.seed
        nthread = int(os.environ.get("OMP_NUM_THREADS", 0)) or None

        for train_idx, test_idx in tscv.split(X):
            fold_model = xgb.XGBRegressor(nthread=nthread, **params)
            fit_kwargs: dict[str, Any] = {}
            if sample_weight is not None:
                fit_kwargs["sample_weight"] = sample_weight[train_idx]
            fold_model.fit(X.iloc[train_idx], y.iloc[train_idx], **fit_kwargs)
            oof[test_idx] = fold_model.predict(X.iloc[test_idx])

        return oof

    # ── Per-Direction Profitability Training ──────────────────

    def train_per_direction_fold(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        valid_dir_features: list[str] | dict[str, list[str]],
        meta_threshold: float,
        fold_label: str,
        train_weights: np.ndarray | None = None,
        condition_filter_fn: Any | None = None,
        save_dir: str | None = None,
        feature_set: str = "auto",
        strategy_name: str = "",
        half_life_days: int | None = None,
        threshold_mode: str = "absolute",
        quantile_window_days: int = 30,
        quantile: float = 0.90,
        quantile_min_history: int = 50,
    ) -> dict | None:
        """Train per-direction profitability models for a single WF fold.

        Args:
            train_df: Training data with features and labels.
            test_df: Test data for OOS evaluation.
            valid_dir_features: Feature list or dict {Long: [...], Short: [...]}.
            meta_threshold: Filter threshold on prof_prob.
            fold_label: Fold identifier for logging.
            train_weights: Optional decay weights for training.
            condition_filter_fn: Optional callable(df) -> filtered_df.
            save_dir: Save trained models (PerStrategyPredictor format).
            feature_set: Feature set name for metadata.
            strategy_name: Strategy name for metadata.
            half_life_days: Decay half-life for metadata.

        Returns:
            Fold result dict with metrics and '_filtered_trades', or None.
        """
        direction_models: dict[str, Any] = {}
        direction_metrics: dict[str, dict] = {}
        direction_counts: dict[str, int] = {}
        direction_feature_lists: dict[str, list[str]] = {}

        for dir_name in ("Long", "Short"):
            if isinstance(valid_dir_features, dict):
                dir_features = valid_dir_features[dir_name]
            else:
                dir_features = valid_dir_features
            direction_feature_lists[dir_name] = dir_features

            dir_mask = train_df["direction"] == dir_name
            dir_train = train_df[dir_mask]

            if len(dir_train) < 50:
                logger.warning(
                    f"  Fold {fold_label}: {dir_name} has only {len(dir_train)} "
                    f"training trades (< 50), skipping {dir_name} model"
                )
                continue

            dir_weights = None
            if train_weights is not None:
                dir_weights = train_weights[dir_mask.values]

            X_dir = dir_train[dir_features].fillna(0)

            if self.use_regressor:
                y_dir = dir_train["pnl_pct_winsorized"]
                dir_model, dir_rmse, dir_ic, dir_dir_acc = self.train_regressor(
                    X_dir,
                    y_dir,
                    label=f"{dir_name}-Reg-{fold_label}",
                    sample_weight=dir_weights,
                    n_samples=len(dir_train),
                )
                if dir_model is None:
                    logger.warning(f"  Fold {fold_label}: {dir_name} regressor training failed")
                    continue

                direction_models[dir_name] = dir_model
                direction_metrics[dir_name] = {
                    "ic": dir_ic,
                    "rmse": dir_rmse,
                    "dir_acc": dir_dir_acc,
                }
                direction_counts[dir_name] = len(dir_train)
                logger.info(
                    f"  {dir_name} Reg IC={dir_ic:.4f} RMSE={dir_rmse:.4f} "
                    f"DirAcc={dir_dir_acc:.1%}  "
                    f"(trained on {len(dir_train)} trades, {len(dir_features)} features)"
                )
            else:
                y_dir = dir_train["profitable_label"]
                dir_cal, _dir_raw, dir_auc, dir_cal_info = self.train_classifier(
                    X_dir,
                    y_dir,
                    label=f"{dir_name}-Prof-{fold_label}",
                    sample_weight=dir_weights,
                )
                if dir_cal is None:
                    logger.warning(f"  Fold {fold_label}: {dir_name} profitability training failed")
                    continue

                direction_models[dir_name] = dir_cal
                direction_metrics[dir_name] = {"auc": dir_auc, "calibration": dir_cal_info}
                direction_counts[dir_name] = len(dir_train)
                logger.info(
                    f"  {dir_name} Prof AUC (val): {dir_auc:.4f}  "
                    f"(trained on {len(dir_train)} trades, {len(dir_features)} features)"
                )

        if not direction_models:
            logger.warning(f"Fold {fold_label}: no per-direction models trained, skipping fold")
            return None

        # Save fold models (if requested)
        if save_dir:
            self._save_per_direction_models(
                save_dir,
                direction_models,
                direction_feature_lists,
                feature_set,
                strategy_name,
                half_life_days,
                fold_label,
            )

        # Predict on test fold per direction
        test_parts = []
        for dir_name, dir_model in direction_models.items():
            dir_test = test_df[test_df["direction"] == dir_name].copy()
            if dir_test.empty:
                continue
            dir_features = direction_feature_lists[dir_name]
            X_test = dir_test[dir_features].fillna(0)
            if self.use_regressor:
                dir_test["prof_prob"] = dir_model.predict(X_test)
            else:
                dir_test["prof_prob"] = dir_model.predict_proba(X_test)[:, 1]
            test_parts.append(dir_test)

        # Include unmodeled directions
        modeled_dirs = set(direction_models.keys())
        for dir_name in ("Long", "Short"):
            if dir_name not in modeled_dirs:
                unmodeled = test_df[test_df["direction"] == dir_name].copy()
                if not unmodeled.empty:
                    unmodeled["prof_prob"] = float("-inf") if self.use_regressor else 0.0
                    test_parts.append(unmodeled)
                    logger.info(f"  {dir_name}: no model, {len(unmodeled)} test trades will be skipped")

        if not test_parts:
            logger.warning(f"Fold {fold_label}: no test trades to predict on")
            return None

        test_combined = pd.concat(test_parts, ignore_index=True)

        # Filter: absolute threshold or causal trailing-quantile gate
        if threshold_mode == "trailing_quantile":
            # Seed the gate's trailing history with the fold model's predictions
            # on the tail of its own training window (strictly before the test
            # period — causal). Without this the first min_history candidates of
            # every fold are unselectable, which starves short (monthly) folds.
            # Note: train-tail predictions are in-sample, so the seeded quantile
            # skews slightly high — conservative, never lookahead.
            test_start = test_df["entry_time"].min()
            warmup_lo = test_start - pd.Timedelta(days=quantile_window_days)
            warmup_parts = []
            for dir_name, dir_model in direction_models.items():
                tail = train_df[(train_df["direction"] == dir_name) & (train_df["entry_time"] >= warmup_lo)].copy()
                if tail.empty:
                    continue
                X_tail = tail[direction_feature_lists[dir_name]].fillna(0)
                if self.use_regressor:
                    tail["prof_prob"] = dir_model.predict(X_tail)
                else:
                    tail["prof_prob"] = dir_model.predict_proba(X_tail)[:, 1]
                warmup_parts.append(tail[["entry_time", "direction", "prof_prob"]])
            warmup = pd.concat(warmup_parts, ignore_index=True) if warmup_parts else None
            if warmup is not None:
                logger.info(f"  Trailing-quantile warmup: {len(warmup)} train-tail predictions")
            keep_idx, cutoffs = _trailing_quantile_cutoffs(
                test_combined, quantile_window_days, quantile, quantile_min_history, warmup=warmup
            )
            if not keep_idx:
                filtered = test_combined.iloc[0:0].copy()
            else:
                filtered = test_combined.loc[keep_idx].sort_values("entry_time").copy()
            # PRFS Lane R candidate dump (MC-2026-001). Opt-in via PRFS_DUMP_DIR;
            # default OFF → byte-identical behavior. Side-effect write only; never
            # mutates filtered/fold_result/metrics. Failures are logged, not raised.
            dump_dir = os.environ.get("PRFS_DUMP_DIR")
            if dump_dir:
                _dump_lane_r_candidates(
                    dump_dir=dump_dir,
                    test_combined=test_combined,
                    keep_idx=keep_idx,
                    cutoffs=cutoffs,
                    fold_label=fold_label,
                    seed=self.seed,
                )
        else:
            filtered = test_combined[test_combined["prof_prob"] >= meta_threshold].copy()

        # Apply condition filter (if provided)
        if condition_filter_fn is not None:
            filtered = condition_filter_fn(filtered)

        # Compute metrics
        from src.ark_quant.utils.metrics import compute_trade_metrics

        metrics = compute_trade_metrics(filtered)

        # Build fold result
        long_m = direction_metrics.get("Long", {})
        short_m = direction_metrics.get("Short", {})

        fold_result = {
            "fold": fold_label,
            "train_size": len(train_df),
            "test_size": len(test_df),
            "filtered_size": len(filtered),
            "long_auc": long_m.get("auc", long_m.get("ic", float("nan"))),
            "short_auc": short_m.get("auc", short_m.get("ic", float("nan"))),
            "long_train_n": direction_counts.get("Long", 0),
            "short_train_n": direction_counts.get("Short", 0),
            "_filtered_trades": filtered,
            **metrics,
        }
        if self.use_regressor:
            fold_result["long_ic"] = long_m.get("ic", float("nan"))
            fold_result["short_ic"] = short_m.get("ic", float("nan"))
            fold_result["long_dir_acc"] = long_m.get("dir_acc", float("nan"))
            fold_result["short_dir_acc"] = short_m.get("dir_acc", float("nan"))
        else:
            fold_result["calibration"] = {
                "Long": long_m.get("calibration"),
                "Short": short_m.get("calibration"),
            }

        logger.info(f"  Filtered: {len(filtered)}/{len(test_combined)} trades (threshold={meta_threshold})")
        logger.info(f"  Sharpe={metrics['Sharpe']:.2f}  WinRate={metrics['WinRate']:.1%}  MaxDD={metrics['MaxDD']:.1%}")

        return fold_result

    # ── Unified Training (Direction + MetaLabel) ─────────────

    def train_unified_fold(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        valid_dir_features: list[str],
        valid_meta_base: list[str],
        meta_threshold: float,
        fold_label: str,
        train_weights: np.ndarray | None = None,
        condition_filter_fn: Any | None = None,
        save_fold_models: str | None = None,
    ) -> dict | None:
        """Train unified direction + metalabel models for a single WF fold.

        Returns fold result dict with metrics and '_filtered_trades', or None.
        """
        import joblib

        from src.config.paths import METALABEL_MODEL

        X_train_dir = train_df[valid_dir_features].fillna(0)

        if self.use_regressor:
            y_train_dir = train_df["pnl_pct_winsorized"]
            dir_model, dir_rmse, dir_ic, dir_dir_acc = self.train_regressor(
                X_train_dir,
                y_train_dir,
                label=f"Direction-Reg-{fold_label}",
                sample_weight=train_weights,
            )
            if dir_model is None:
                logger.warning(f"Fold {fold_label}: Direction regressor failed, skipping")
                return None
            dir_metric_val = dir_ic

            oof_preds = self.generate_oof_regressor(X_train_dir, y_train_dir, sample_weight=train_weights)
            dir_cal_info = None
        else:
            y_train_dir = train_df["direction_label"]
            dir_cal, _dir_raw, dir_auc, dir_cal_info = self.train_classifier(
                X_train_dir,
                y_train_dir,
                label=f"Direction-{fold_label}",
                sample_weight=train_weights,
            )
            if dir_cal is None:
                logger.warning(f"Fold {fold_label}: Direction training failed, skipping")
                return None

            logger.info(f"  Direction AUC (val): {dir_auc:.4f}")
            dir_metric_val = dir_auc

            oof_preds = self.generate_oof_classifier(X_train_dir, y_train_dir, sample_weight=train_weights)

        train_df = train_df.copy()
        train_df["base_confidence"] = oof_preds
        train_df["signal_direction"] = train_df["direction"].apply(
            lambda x: 1.0 if x == "Long" else -1.0,
        )

        # Rows preceding the first OOF fold's test window have no leakage-free
        # base_confidence (generate_oof_classifier/regressor leave them NaN and
        # never backfill from a later-trained fold model — see those methods).
        # Exclude them from MetaLabel training entirely rather than fillna(0),
        # which would silently feed a fabricated "zero confidence" value in.
        oof_valid_mask = train_df["base_confidence"].notna().to_numpy()
        n_oof_excluded = int((~oof_valid_mask).sum())
        if n_oof_excluded:
            logger.info(
                f"  Fold {fold_label}: excluding {n_oof_excluded}/{len(train_df)} MetaLabel training rows "
                "with no OOF base_confidence (first-fold warmup; never backfilled from a later fold)"
            )
        meta_train_df = train_df[oof_valid_mask]
        meta_weights = train_weights[oof_valid_mask] if train_weights is not None else None

        # Train MetaLabel
        meta_features = valid_meta_base + ["base_confidence", "signal_direction"]
        meta_features = [c for c in meta_features if c in train_df.columns]

        X_train_meta = meta_train_df[meta_features].fillna(0)
        y_train_meta = meta_train_df["profitable_label"]

        meta_cal, _meta_raw, meta_auc, meta_cal_info = self.train_classifier(
            X_train_meta,
            y_train_meta,
            label=f"MetaLabel-{fold_label}",
            sample_weight=meta_weights,
        )
        if meta_cal is None:
            logger.warning(f"Fold {fold_label}: MetaLabel training failed, skipping")
            return None

        logger.info(f"  MetaLabel AUC (val): {meta_auc:.4f}")

        # Save fold models
        if save_fold_models:
            fold_dir = Path(save_fold_models) / f"fold_{fold_label}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            if self.use_regressor:
                joblib.dump(dir_model, fold_dir / DIRECTION_MODEL)
            else:
                joblib.dump(dir_cal, fold_dir / DIRECTION_CALIBRATOR)
            joblib.dump(meta_cal, fold_dir / METALABEL_MODEL)
            feature_config = {
                "direction_features": valid_dir_features,
                "metalabel_features": meta_features,
                "direction_model_type": "regressor" if self.use_regressor else "classifier",
            }
            with open(fold_dir / "feature_config.json", "w") as f:
                json.dump(feature_config, f, indent=2)
            logger.info(f"  Saved fold models to {fold_dir}")

        # Predict on test fold
        test_df = test_df.copy()
        X_test_dir = test_df[valid_dir_features].fillna(0)

        if self.use_regressor:
            test_df["base_confidence"] = dir_model.predict(X_test_dir)
        else:
            test_df["base_confidence"] = dir_cal.predict_proba(X_test_dir)[:, 1]

        test_df["signal_direction"] = test_df["direction"].apply(
            lambda x: 1.0 if x == "Long" else -1.0,
        )

        X_test_meta = test_df[meta_features].fillna(0)
        test_df["meta_prob"] = meta_cal.predict_proba(X_test_meta)[:, 1]

        # Filter by threshold
        filtered = test_df[test_df["meta_prob"] >= meta_threshold].copy()

        if self.use_regressor:
            pos_return_mask = filtered["base_confidence"] >= 0
            n_before = len(filtered)
            filtered = filtered[pos_return_mask].copy()
            logger.info(f"  Regressor return filter: {len(filtered)}/{n_before} have positive predicted return")

        # Apply condition filter
        if condition_filter_fn is not None:
            filtered = condition_filter_fn(filtered)

        # Compute metrics
        from src.ark_quant.utils.metrics import compute_trade_metrics

        metrics = compute_trade_metrics(filtered)

        fold_result: dict[str, Any] = {
            "fold": fold_label,
            "train_size": len(train_df),
            "test_size": len(test_df),
            "filtered_size": len(filtered),
            "dir_auc": dir_metric_val,
            "meta_auc": meta_auc,
            "meta_train_n": len(meta_train_df),
            "meta_oof_excluded_n": n_oof_excluded,
            "calibration": {
                "direction": dir_cal_info,
                "metalabel": meta_cal_info,
            },
            "_filtered_trades": filtered,
            **metrics,
        }
        if self.use_regressor:
            fold_result["dir_rmse"] = dir_rmse
            fold_result["dir_ic"] = dir_ic
            fold_result["dir_dir_acc"] = dir_dir_acc

        logger.info(f"  Filtered: {len(filtered)}/{len(test_df)} trades (threshold={meta_threshold})")
        logger.info(f"  Sharpe={metrics['Sharpe']:.2f}  WinRate={metrics['WinRate']:.1%}  MaxDD={metrics['MaxDD']:.1%}")

        return fold_result

    # ── Internal Helpers ─────────────────────────────────────

    def _save_per_direction_models(
        self,
        save_dir: str,
        direction_models: dict[str, Any],
        direction_feature_lists: dict[str, list[str]],
        feature_set: str,
        strategy_name: str,
        half_life_days: int | None,
        fold_label: str,
    ) -> None:
        save_path = Path(save_dir)
        for dir_name, dir_model in direction_models.items():
            dir_subdir = save_path / dir_name.lower()
            dir_subdir.mkdir(parents=True, exist_ok=True)
            with open(dir_subdir / DIRECTION_MODEL, "wb") as f:
                pickle.dump(dir_model, f)
            feature_config = {
                "direction_features": direction_feature_lists[dir_name],
                "direction_model_type": "regressor" if self.use_regressor else "classifier",
                "feature_set": feature_set,
                "direction": dir_name,
                "strategy_name": strategy_name,
                "retrained_at": datetime.now().isoformat(),
                "half_life_days": half_life_days,
            }
            with open(dir_subdir / "feature_config.json", "w") as f:
                json.dump(feature_config, f, indent=2)

        parent_config = {
            "per_direction_mode": True,
            "direction_model_type": "regressor" if self.use_regressor else "classifier",
            "strategy_name": strategy_name,
            "retrained_at": datetime.now().isoformat(),
            "half_life_days": half_life_days,
            "directions": list(direction_models.keys()),
        }
        with open(save_path / "feature_config.json", "w") as f:
            json.dump(parent_config, f, indent=2)
        logger.info(f"  Saved per-direction models to {save_path} (fold {fold_label})")
