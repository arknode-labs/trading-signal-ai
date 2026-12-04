"""Walk-forward period boundary logic, shared by the ML training step and the
raw-signal evaluation step so both split on identical boundaries.

In the ML walk-forward these are per-fold OOS *test* windows; in raw-signal mode
they are *evaluation periods* (there is no training window). The boundary math is
the same either way.

Leakage hardening (issue #229) also lives here: the timeframe -> bar-duration map,
per-row label-END derivation, and the purge+embargo training mask are pure helpers
so the training step's split is unit-testable without a DB or XGBoost.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import NamedTuple

import pandas as pd  # PANDAS_OK

from src.ark_quant.config.base import DataGenConfig, FoldConfig

# Bar duration per OHLCV timeframe. Explicit (not pd.Timedelta(tf)) so the "m"
# minute/month ambiguity can never bite. Mirrors the timeframes accepted by
# DataGenConfig.timeframe and the sub-bar map in candidate_source.py.
_TIMEFRAME_MINUTES: dict[str, int] = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "2h": 120,
    "4h": 240,
    "1d": 1440,
}


class FoldPeriod(NamedTuple):
    """A single walk-forward period.

    Backward-compatible with the old ``(label, start, end)`` 3-tuple for positional
    unpacking/indexing (``p[0]``/``p[1]``/``p[2]``); adds ``is_sealed_holdout`` as a
    fourth field for the sealed-holdout final fold (#229).
    """

    label: str
    start: pd.Timestamp
    end: pd.Timestamp
    is_sealed_holdout: bool = False


@dataclass(frozen=True, slots=True)
class CombinatorialPurgedFoldConfig:
    n_groups: int = 6
    n_test_groups: int = 2
    purge_bars: int = 6
    embargo_pct: float = 0.01


@dataclass(frozen=True, slots=True)
class FoldConfigurationError(ValueError):
    message: str

    def __str__(self) -> str:
        return self.message


class CombinatorialPurgedFold(NamedTuple):
    fold_id: int
    test_groups: tuple[int, ...]
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]


def _required_timestamp(value: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value, tz="UTC")
    if isinstance(timestamp, pd.Timestamp):
        return timestamp
    raise FoldConfigurationError(f"invalid timestamp {value!r}")


def build_combinatorial_purged_folds(
    n_observations: int,
    config: CombinatorialPurgedFoldConfig,
) -> list[CombinatorialPurgedFold]:
    if n_observations < config.n_groups:
        raise FoldConfigurationError("n_observations must be at least n_groups")
    if not 0 < config.n_test_groups < config.n_groups:
        raise FoldConfigurationError("n_test_groups must be between zero and n_groups")
    if config.purge_bars < 0 or not 0.0 <= config.embargo_pct < 1.0:
        raise FoldConfigurationError("purge and embargo must be non-negative")

    group_size, remainder = divmod(n_observations, config.n_groups)
    groups: list[tuple[int, ...]] = []
    start = 0
    for group_index in range(config.n_groups):
        size = group_size + (group_index < remainder)
        groups.append(tuple(range(start, start + size)))
        start += size

    embargo_bars = math.ceil(n_observations * config.embargo_pct)
    folds: list[CombinatorialPurgedFold] = []
    for fold_id, test_groups in enumerate(itertools.combinations(range(config.n_groups), config.n_test_groups)):
        test_indices = tuple(index for group in test_groups for index in groups[group])
        blocked = set(test_indices)
        for group in test_groups:
            block_start = groups[group][0]
            block_end = groups[group][-1]
            blocked.update(
                range(
                    max(0, block_start - config.purge_bars),
                    min(n_observations, block_end + config.purge_bars + 1),
                )
            )
            blocked.update(range(block_end + 1, min(n_observations, block_end + embargo_bars + 1)))
        train_indices = tuple(index for index in range(n_observations) if index not in blocked)
        folds.append(CombinatorialPurgedFold(fold_id, test_groups, train_indices, test_indices))
    return folds


def bar_timedelta(timeframe: str) -> pd.Timedelta:
    """Return one bar's duration for an OHLCV ``timeframe`` (e.g. '4h' -> 4 hours).

    Raises ``ValueError`` on an unknown timeframe rather than guessing, so a typo'd
    or newly-added timeframe surfaces at the purge/embargo boundary math instead of
    silently mis-sizing the embargo window.
    """
    if timeframe not in _TIMEFRAME_MINUTES:
        raise ValueError(
            f"Unknown timeframe {timeframe!r} for bar-duration lookup; known: {sorted(_TIMEFRAME_MINUTES)}"
        )
    duration = pd.Timedelta(minutes=_TIMEFRAME_MINUTES[timeframe])
    if isinstance(duration, pd.Timedelta):
        return duration
    raise ValueError(f"invalid duration for timeframe {timeframe!r}")


def build_fold_periods(fold_cfg: FoldConfig) -> list[FoldPeriod]:
    """Return ``FoldPeriod(label, start_inclusive, end_exclusive, is_sealed_holdout)``.

    ``months`` (YYYY-MM strings) overrides ``years`` when set, matching the ML path.
    When ``fold_cfg.sealed_holdout`` is True the LAST period is flagged
    ``is_sealed_holdout=True`` (all others False).
    """
    if fold_cfg.months:
        periods: list[FoldPeriod] = []
        for fm in fold_cfg.months:
            y, m = fm.strip().split("-")
            m = m.zfill(2)
            start = _required_timestamp(f"{y}-{m}-01")
            if int(m) == 12:
                end = _required_timestamp(f"{int(y) + 1}-01-01")
            else:
                end = _required_timestamp(f"{y}-{int(m) + 1:02d}-01")
            periods.append(FoldPeriod(fm, start, end))
    else:
        periods = [
            FoldPeriod(
                str(yr),
                _required_timestamp(f"{yr}-01-01"),
                _required_timestamp(f"{yr + 1}-01-01"),
            )
            for yr in fold_cfg.years
        ]

    if fold_cfg.sealed_holdout and periods:
        last = periods[-1]
        periods[-1] = last._replace(is_sealed_holdout=True)

    return periods


def compute_label_end_times(df: pd.DataFrame, data_cfg: DataGenConfig, bar: pd.Timedelta) -> pd.Series:
    """Per-row label END time = when the trade's outcome (label) becomes known.

    Prefers the realized ``exit_time`` column (the true label-resolution moment).
    Where ``exit_time`` is absent/NaT, falls back to the conservative sim-strategy
    horizon bound ``entry_time + horizon * bar`` (>= any real exit, so it can only
    over-purge, never under-purge). Returned Series is aligned to ``df.index``.
    """
    entry = pd.to_datetime(df["entry_time"], utc=True)
    horizon_end = entry + data_cfg.horizon * bar
    if "exit_time" in df.columns:
        exit_t = pd.to_datetime(df["exit_time"], utc=True)
        return exit_t.where(exit_t.notna(), horizon_end)
    return horizon_end


def compute_train_mask(
    entry_time: pd.Series,
    label_end_time: pd.Series,
    test_start: pd.Timestamp,
    fold_cfg: FoldConfig,
    bar: pd.Timedelta,
) -> pd.Series:
    """Boolean training mask for one fold (aligned to the input Series index).

    Default (safe, #229): a row trains only if its label END (plus ``purge_bars``
    padding) resolves before the embargoed cutoff ``test_start - embargo_bars*bar``.
    ``legacy_no_purge=True`` restores the pre-#229 leaky ``entry_time < test_start``
    mask.
    """
    if fold_cfg.legacy_no_purge:
        return entry_time < test_start
    cutoff = test_start - fold_cfg.embargo_bars * bar
    effective_label_end = label_end_time + fold_cfg.purge_bars * bar
    return effective_label_end < cutoff
