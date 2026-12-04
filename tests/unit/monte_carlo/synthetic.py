"""Synthetic return-generating processes with known dependence structure.

These are the oracles the stationary bootstrap is validated against: each has a
dependence property (serial correlation, volatility clustering, persistent regimes)
that a dependence-preserving block bootstrap must retain and an IID resample must
destroy. Every generator is deterministic in its ``rng`` for reproducible tests.
"""

from __future__ import annotations

import numpy as np


def ar1_returns(n: int, phi: float, rng: np.random.Generator, *, sigma: float = 0.01) -> np.ndarray:
    """AR(1) returns ``r_t = phi * r_{t-1} + eps_t`` with known lag-1 autocorrelation."""
    noise = rng.normal(0.0, sigma, size=n)
    series = np.empty(n, dtype=np.float64)
    series[0] = noise[0]
    for t in range(1, n):
        series[t] = phi * series[t - 1] + noise[t]
    return series


def garch_returns(
    n: int,
    rng: np.random.Generator,
    *,
    omega: float = 1e-6,
    alpha: float = 0.1,
    beta: float = 0.85,
) -> np.ndarray:
    """GARCH(1,1) returns with volatility clustering (dependence in squared returns)."""
    shocks = rng.standard_normal(n)
    variance = omega / max(1.0 - alpha - beta, 1e-6)
    series = np.empty(n, dtype=np.float64)
    for t in range(n):
        series[t] = np.sqrt(variance) * shocks[t]
        variance = omega + alpha * series[t] ** 2 + beta * variance
    return series


def regime_switch_returns(
    n: int,
    rng: np.random.Generator,
    *,
    enter_crash_probability: float = 0.008,
    exit_crash_probability: float = 0.2,
    calm: tuple[float, float] = (0.0012, 0.006),
    crash: tuple[float, float] = (-0.012, 0.02),
) -> np.ndarray:
    """Two-state (calm/crash) persistent-regime returns with fat drawdown tails.

    Transitions are asymmetric: crashes are *rare* to enter but *persist* once
    entered (dwell ~ ``1 / exit_crash_probability``), so the calm regime dominates
    and drift is positive on average. That is what makes contiguity matter — under
    IID resampling the rare crash days scatter and recover, so drawdowns stay
    shallow, while block resampling keeps crash runs intact and produces the deep,
    fat-tailed drawdowns the true process exhibits.
    """
    series = np.empty(n, dtype=np.float64)
    in_crash = False
    for t in range(n):
        if in_crash:
            if rng.random() < exit_crash_probability:
                in_crash = False
        elif rng.random() < enter_crash_probability:
            in_crash = True
        mean, sigma = crash if in_crash else calm
        series[t] = rng.normal(mean, sigma)
    return series


def lag1_autocorr(series: np.ndarray) -> float:
    """Lag-1 autocorrelation of a 1D series (NaN if the series is degenerate)."""
    centered = series - series.mean()
    denominator = float((centered**2).sum())
    if denominator == 0.0:
        return float("nan")
    return float((centered[:-1] * centered[1:]).sum() / denominator)
