"""
Fold-fitted winsorization helpers (leakage surgery C, issue #231).

Winsorization bounds for the regressor target ``pnl_pct_winsorized`` must be
fit ONLY on a fold's TRAINING slice, never on the full multi-fold candidate
frame. Pre-#231, both ``ArkStrategyDataBuilder.build_dataset`` and
``DataGenerationStep`` computed the ``[0.01, 0.99]`` clip quantiles once over
ALL candidates before the walk-forward split existed — so every early fold's
training target was clipped using bounds informed by every LATER fold's PnL
distribution (a real leak: an unusually fat-tailed future fold could widen or
narrow the bounds an earlier fold trains against).

These are pure, DB-free helpers (mirrors ``src.ark_quant.utils.folds``'s
pattern) so the fit/apply split is unit-testable without a walk-forward run.
The transform is always fit on train and APPLIED to both train and test with
the train-fitted bounds — test rows never contribute to their own bounds.
"""

from __future__ import annotations

import pandas as pd

DEFAULT_LOWER_QUANTILE = 0.01
DEFAULT_UPPER_QUANTILE = 0.99


def fit_winsor_bounds(
    train_pnl: pd.Series,
    lower_q: float = DEFAULT_LOWER_QUANTILE,
    upper_q: float = DEFAULT_UPPER_QUANTILE,
) -> tuple[float, float]:
    """Fit ``(lower, upper)`` clip bounds from a TRAINING slice's ``pnl_pct`` only.

    Never call this with test-fold or full-dataset PnL — the whole point of a
    per-fold fit is that the bounds must be derivable from information a model
    trained at that fold's cutoff could actually have seen.
    """
    lower, upper = train_pnl.quantile([lower_q, upper_q])
    return float(lower), float(upper)


def apply_winsor_bounds(pnl: pd.Series, bounds: tuple[float, float]) -> pd.Series:
    """Clip ``pnl`` to previously train-fitted ``(lower, upper)`` bounds (never refit)."""
    lower, upper = bounds
    return pnl.clip(lower, upper)
