"""Typed input and result contracts for the shared Monte Carlo core.

The input is a *dense daily returns panel*: one row per observation in ascending
date order, one or more tickers, and a ``(n_dates, n_tickers)`` matrix with no
non-finite cells. Gaps refer to missing cells, not skipped non-trading calendar
days. A bootstrap draw selects whole date rows, so every ticker on a sampled date
travels together (cross-sectional gather; tickers are never resampled
independently). This is the contract the adapters (#447/#448) and acceptance
gates (#449) consume; #446 supplies the ArkBacktest input.

The result is a canonically ordered ``(n_replicates, n_statistics)`` matrix plus
the identity (seed, input digest, algorithm version, sampler) needed to reproduce
and audit it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

CORE_ALGORITHM_VERSION = "mc-core/v1"


def _canonical_returns(values: np.ndarray) -> np.ndarray:
    """Return a C-contiguous float64 copy so byte digests are representation-stable."""
    array = np.array(values, dtype=np.float64, order="C", copy=True)
    if array.ndim != 2:
        raise ValueError("Returns must be a 2D (n_dates, n_tickers) array.")
    if not np.isfinite(array).all():
        raise ValueError("Returns panel must be dense and finite (no gaps or NaNs).")
    array.flags.writeable = False
    return array


@dataclass(frozen=True, slots=True)
class ReturnsPanel:
    """A finite daily returns panel with one row per ascending observation date.

    Dates need not be consecutive calendar days, so weekends and market holidays
    may be absent. Dense and gap-free means every stored date-ticker cell is finite.
    """

    dates: tuple[str, ...]
    tickers: tuple[str, ...]
    values: np.ndarray

    def __post_init__(self) -> None:
        canonical = _canonical_returns(self.values)
        if canonical.shape != (len(self.dates), len(self.tickers)):
            raise ValueError("Returns shape must be (len(dates), len(tickers)).")
        if len(self.dates) < 2:
            raise ValueError("A returns panel needs at least two dates to resample.")
        if len(self.tickers) == 0:
            raise ValueError("A returns panel needs at least one ticker.")
        if any(left >= right for left, right in zip(self.dates, self.dates[1:])):
            raise ValueError("Panel dates must be strictly increasing.")
        if len(set(self.tickers)) != len(self.tickers):
            raise ValueError("Panel tickers must be unique.")
        # Freeze a canonical copy so callers cannot mutate the array under us.
        object.__setattr__(self, "values", canonical)

    @classmethod
    def from_series(cls, dates: Sequence[str], returns: Sequence[float], *, ticker: str = "PORTFOLIO") -> ReturnsPanel:
        """Build a single-ticker panel from a 1D daily returns series."""
        column = np.asarray(returns, dtype=np.float64).reshape(-1, 1)
        return cls(dates=tuple(dates), tickers=(ticker,), values=column)

    @property
    def n_dates(self) -> int:
        return self.values.shape[0]

    @property
    def n_tickers(self) -> int:
        return self.values.shape[1]

    def resample(self, date_positions: np.ndarray) -> np.ndarray:
        """Gather whole date rows by position — the dense cross-sectional gather.

        Selecting row ``t`` takes every ticker's return on date ``t`` together, so
        portfolio correlation and common shocks survive the resample.
        """
        return self.values[date_positions]

    def digest(self) -> str:
        """Content hash of the panel (dates, tickers, returns) for reproducibility."""
        hasher = hashlib.sha256()
        hasher.update("\n".join(self.dates).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update("\n".join(self.tickers).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(self.values.tobytes())
        return hasher.hexdigest()


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """Canonically ordered bootstrap statistics plus their reproducibility identity."""

    statistic_names: tuple[str, ...]
    statistics: np.ndarray  # (n_replicates, n_statistics), float64, replicate order
    seed: int
    input_digest: str
    algorithm_version: str
    sampler: str
    n_replicates: int

    def __post_init__(self) -> None:
        canonical = np.array(self.statistics, dtype=np.float64, order="C", copy=True)
        if canonical.shape != (self.n_replicates, len(self.statistic_names)):
            raise ValueError("Statistics shape must be (n_replicates, n_statistic_names).")
        canonical.flags.writeable = False
        object.__setattr__(self, "statistics", canonical)

    def quantiles(self, qs: Sequence[float]) -> np.ndarray:
        """Per-statistic quantiles reduced from the canonically ordered matrix.

        Reducing the full ordered array in one call keeps the result independent of
        how replicates were scheduled, so serial and parallel runs agree bit-for-bit.
        """
        return np.quantile(self.statistics, np.asarray(qs, dtype=np.float64), axis=0)

    def digest(self) -> str:
        """Stable hash over identity and statistics bytes — the byte-identity anchor."""
        hasher = hashlib.sha256()
        for part in (self.input_digest, self.algorithm_version, self.sampler, str(self.seed)):
            hasher.update(part.encode("utf-8"))
            hasher.update(b"\x00")
        hasher.update("\n".join(self.statistic_names).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(np.ascontiguousarray(self.statistics, dtype=np.float64).tobytes())
        return hasher.hexdigest()
