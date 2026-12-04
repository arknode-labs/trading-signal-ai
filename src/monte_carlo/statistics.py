"""Reference path-risk statistics for the Monte Carlo core.

Pure-NumPy, module-level (hence picklable for the parallel engine) functions that
map a resampled ``(n_dates, n_tickers)`` returns matrix to a fixed-length vector of
scalars. They are the drawdown-family measures Monte Carlo path risk is *for* — the
things DSR/PBO/MRP do not give — and they double as the statistics the oracle and
determinism tests exercise. Adapters (#447/#448) may pass their own module-level
statistics; these are the shared, tested defaults.

The core imposes no portfolio weighting on the panel, so these reference
statistics collapse the cross-section with an explicit equal weight. A caller that
wants a different weighting supplies its own statistic.
"""

from __future__ import annotations

import numpy as np


def equal_weight_returns(resampled: np.ndarray) -> np.ndarray:
    """Collapse a ``(n_dates, n_tickers)`` matrix to an equal-weight portfolio series."""
    return resampled.mean(axis=1)


def max_drawdown(returns: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown of the compounded equity curve, as a fraction.

    Returned as a non-negative magnitude (``0.25`` means a 25% drawdown).
    For example, a ``[-0.5, 0.1]`` path has a maximum drawdown of ``0.5``.
    """
    equity = np.concatenate(([1.0], np.cumprod(1.0 + returns)))
    running_peak = np.maximum.accumulate(equity)
    drawdowns = equity / running_peak - 1.0
    return float(-drawdowns.min())


def terminal_return(returns: np.ndarray) -> float:
    """Total compounded return over the resampled path (``0.1`` means +10%)."""
    return float(np.prod(1.0 + returns) - 1.0)


# --- Statistic vector builders (the engine's ``statistic`` callable) -----------
# Each returns a fixed-length float vector aligned with the paired ``*_NAMES``.

DRAWDOWN_STATISTIC_NAMES = ("max_drawdown", "terminal_return")


def drawdown_statistics(resampled: np.ndarray) -> np.ndarray:
    """Equal-weight max drawdown and terminal return for one resampled path."""
    portfolio = equal_weight_returns(resampled)
    return np.array([max_drawdown(portfolio), terminal_return(portfolio)], dtype=np.float64)
