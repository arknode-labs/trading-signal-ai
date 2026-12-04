"""Path-risk statistics for the ArkBacktest Monte Carlo risk envelope (issue #447).

These reduce a synthetic daily portfolio-return *path* to the drawdown-family and
duration measures the Monte Carlo layer exists to produce -- the things
DSR/PBO/MRP do not give. The shared core (``src/monte_carlo``) already supplies
:func:`max_drawdown`, :func:`terminal_return`, and :func:`equal_weight_returns`;
this module adds the ArkBacktest-specific path measures (time under water, longest
loss cluster, annualized Sharpe) and the vectorized reduction of a whole
``(n_replicates, n_days)`` path matrix into the report envelope.

Everything here is pure NumPy so the reductions stay deterministic: a fixed matrix
in gives a byte-identical envelope out, which is what the determinism contract the
downstream #449 gates assert requires.
"""

from __future__ import annotations

import numpy as np

from src.monte_carlo.statistics import max_drawdown, terminal_return

# Canonical envelope metric names. Kept as constants so the report section,
# artifacts, and the future #449 gates bind to one spelling.
MDDAR = "max_drawdown"
TERMINAL_RETURN = "terminal_return"
TIME_UNDER_WATER = "time_under_water"
LONGEST_LOSS_CLUSTER = "longest_loss_cluster"
SHARPE = "sharpe"

ENVELOPE_METRIC_NAMES = (MDDAR, TERMINAL_RETURN, TIME_UNDER_WATER, LONGEST_LOSS_CLUSTER, SHARPE)


def _equity_and_peak(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compounded equity curve (with the unit starting point) and its running peak."""
    equity = np.concatenate(([1.0], np.cumprod(1.0 + returns)))
    running_peak = np.maximum.accumulate(equity)
    return equity, running_peak


def time_under_water(returns: np.ndarray) -> float:
    """Fraction of days spent below the prior equity high-water mark.

    A structural-zero day at a fresh peak is *not* underwater; a day whose mark
    leaves equity below the running peak is. Returned in ``[0, 1]``.
    """
    if len(returns) == 0:
        return 0.0
    equity, running_peak = _equity_and_peak(returns)
    # Drop the synthetic unit starting point; measure the marked days only.
    underwater = equity[1:] < running_peak[1:]
    return float(np.count_nonzero(underwater) / len(returns))


def longest_loss_cluster(returns: np.ndarray) -> float:
    """Longest run of consecutive underwater days (a peak-to-recovery drawdown span).

    Measured on the underwater indicator rather than the sign of daily returns so
    a shallow multi-day sag counts as one cluster even if a single day inside it
    ticks up without reclaiming the peak. Returned as a day count.
    """
    if len(returns) == 0:
        return 0.0
    equity, running_peak = _equity_and_peak(returns)
    underwater = equity[1:] < running_peak[1:]
    best = current = 0
    for wet in underwater:
        current = current + 1 if wet else 0
        if current > best:
            best = current
    return float(best)


def path_sharpe(returns: np.ndarray, periods_per_year: float) -> float:
    """Annualized Sharpe of a daily return path (0.0 for a degenerate flat path).

    This feeds the MC Sharpe interval, which the report labels a **cross-check** of
    PSR/DSR (review concern #6), never a second competing Sharpe number: DSR already
    adjusts for skew/kurtosis and AR(1). Rough agreement is expected; disagreement
    is a flag.
    """
    if len(returns) < 2:
        return 0.0
    std = float(np.std(returns, ddof=1))
    if std == 0.0 or not np.isfinite(std):
        return 0.0
    return float(np.mean(returns) / std * np.sqrt(periods_per_year))


def envelope_statistics(path: np.ndarray, periods_per_year: float) -> np.ndarray:
    """Reduce one daily return path to the canonical envelope vector.

    Aligned with :data:`ENVELOPE_METRIC_NAMES`.
    """
    return np.array(
        [
            max_drawdown(path),
            terminal_return(path),
            time_under_water(path),
            longest_loss_cluster(path),
            path_sharpe(path, periods_per_year),
        ],
        dtype=np.float64,
    )


def reduce_paths(paths: np.ndarray, periods_per_year: float) -> np.ndarray:
    """Reduce a ``(n_replicates, n_days)`` path matrix to ``(n_replicates, n_metrics)``.

    Rows keep their canonical replicate order so every downstream quantile/mean is
    a reduction of one fixed array -- byte-identical regardless of how the paths
    were produced (serial or parallel).
    """
    if paths.ndim != 2:
        raise ValueError("paths must be a 2D (n_replicates, n_days) matrix")
    out = np.empty((paths.shape[0], len(ENVELOPE_METRIC_NAMES)), dtype=np.float64)
    for i in range(paths.shape[0]):
        out[i] = envelope_statistics(paths[i], periods_per_year)
    return out
