"""Conditional path-risk envelope around the sandbox's daily mark-to-market series.

Stationary bootstrap replicates are seeded by the input digest. The report
records the fees and assumptions embedded in that input. Short or invalid
series yield an unavailable envelope with a reason.
"""

from __future__ import annotations

from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd  # PANDAS_OK: the sealed MTM artifact is a canonical DataFrame

from src.monte_carlo import (
    CORE_ALGORITHM_VERSION,
    BootstrapResult,
    ReturnsPanel,
    SamplerKind,
    SamplerSpec,
    equal_weight_returns,
    max_drawdown,
    run_bootstrap,
    terminal_return,
)
from src.research_grading.mc_acceptance import (
    MDDAR_LEVELS,
    MIN_DENSE_OOS_DAYS,
    PINNED_BLOCK_GRID,
    PRIMARY_BLOCK_LENGTH,
    McPreregistration,
    evaluate_min_sample,
    mddar,
)

from .artifact_contract import MTM_DAILY_RETURN_COLUMNS
from .artifact_schema import (
    MonteCarloBlockSensitivity,
    MonteCarloEnvelope,
    MonteCarloObserved,
    MonteCarloQuantile,
    MonteCarloStatus,
)

# Adapter identity, distinct from the core's, so a sandbox MC change forces a fresh
# seed stream without touching the shared core's identity. V2 adds the Sharpe
# cross-check required by #450; sealed v1 envelopes remain readable through the schema.
SANDBOX_MC_VERSION: Final = "sandbox-mc/v2"

# --- Service-pinned settings. No submission input reaches any of these. ----------
SAMPLER_KIND: Final = SamplerKind.STATIONARY
N_REPLICATES: Final = 2_000
PERIODS_PER_YEAR: Final = 365.0
# Symmetric reporting band; the drawdown tail is additionally reported at MDDAR_LEVELS.
QUANTILE_LEVELS: Final[tuple[float, ...]] = (0.05, 0.50, 0.95)
MDDAR_95: Final = 0.95

# Statistics of one resampled path, in fractions. Percent conversion happens once, at
# the artifact boundary.
MAX_DRAWDOWN: Final = "max_drawdown"
TERMINAL_RETURN: Final = "terminal_return"
TIME_UNDER_WATER: Final = "time_under_water"
SHARPE: Final = "sharpe"
STATISTIC_NAMES: Final[tuple[str, ...]] = (MAX_DRAWDOWN, TERMINAL_RETURN, TIME_UNDER_WATER, SHARPE)
_ARTIFACT_STATISTIC: Final[dict[str, str]] = {
    MAX_DRAWDOWN: "max_drawdown_pct",
    TERMINAL_RETURN: "terminal_return_pct",
    TIME_UNDER_WATER: "time_under_water_pct",
    SHARPE: "sharpe",
}


class _InputRejected(Exception):
    """The MTM series cannot support an envelope; carries the fail-closed reason."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def time_under_water(returns: np.ndarray) -> float:
    """Fraction of days the compounded equity curve spent below its running peak."""
    equity = np.concatenate(([1.0], np.cumprod(1.0 + returns)))
    running_peak = np.maximum.accumulate(equity)
    return float(np.mean(equity[1:] < running_peak[1:]))


def path_sharpe(returns: np.ndarray) -> float:
    """Annualized daily-path Sharpe used only as a PSR/DSR cross-check.

    DSR already adjusts for skew, kurtosis, and AR(1) serial dependence. This
    bootstrap interval is therefore not a competing ratio: disagreement is a flag.
    """
    if len(returns) < 2:
        return 0.0
    std = float(np.std(returns, ddof=1))
    if std == 0.0 or not np.isfinite(std):
        return 0.0
    return float(np.mean(returns) / std * np.sqrt(PERIODS_PER_YEAR))


def path_statistics(resampled: np.ndarray) -> np.ndarray:
    """Path-risk vector for one resampled path, aligned with ``STATISTIC_NAMES``.

    Module-level (hence picklable) so the core's parallel engine can run it unchanged.
    """
    portfolio = equal_weight_returns(resampled)
    return np.array(
        [
            max_drawdown(portfolio),
            terminal_return(portfolio),
            time_under_water(portfolio),
            path_sharpe(portfolio),
        ],
        dtype=np.float64,
    )


def _panel(mtm_daily_returns: pd.DataFrame | None) -> ReturnsPanel:
    """Validate the sealed MTM series into a dense panel, or reject it fail-closed."""
    if mtm_daily_returns is None:
        raise _InputRejected("no mark-to-market series was produced for this run")
    if tuple(mtm_daily_returns.columns) != MTM_DAILY_RETURN_COLUMNS:
        raise _InputRejected("the mark-to-market series has an unexpected column layout")
    if mtm_daily_returns.empty:
        raise _InputRejected("the mark-to-market series is empty (no executed trades)")

    values = mtm_daily_returns["mtm_daily_return"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise _InputRejected("the mark-to-market series contains non-finite returns")

    labels = tuple(str(value) for value in mtm_daily_returns["date"])
    try:
        days = [date.fromisoformat(label) for label in labels]
    except ValueError as error:
        raise _InputRejected("the mark-to-market series has unparseable dates") from error
    if any(later - earlier != timedelta(days=1) for earlier, later in pairwise(days)):
        raise _InputRejected("the mark-to-market series is not a dense run of consecutive days")
    if len(values) < MIN_DENSE_OOS_DAYS:
        # Mirrors the #449 minimum-sample gate; asserted against it below once a panel exists.
        raise _InputRejected(
            f"unavailable: {len(values)} dense days < minimum {MIN_DENSE_OOS_DAYS} "
            "-- a drawdown tail cannot be estimated below the pinned floor"
        )
    if float(np.ptp(values)) == 0.0:
        raise _InputRejected("the mark-to-market series is degenerate (no day-to-day variation)")

    panel = ReturnsPanel.from_series(labels, values)
    gate = evaluate_min_sample(panel)
    if not gate.passed:  # pragma: no cover - the length check above already rejected
        raise _InputRejected(gate.reason)
    return panel


def read_sealed_series(path: Path) -> pd.DataFrame:
    """Read a sealed ``mtm_daily_returns.csv`` losslessly, for reproducing an envelope.

    ``float_precision="round_trip"`` is not optional: pandas' default CSV float parser
    truncates the last digits, and a truncated series is a *different* series - it hashes
    to a different digest, derives a different seed, and reproduces a different envelope.
    This is the supported way to recompute a sealed run's envelope from its artifacts.
    """
    return pd.read_csv(path, dtype={"date": str}, float_precision="round_trip")


def _unavailable(reason: str, *, n_dense_days: int = 0) -> MonteCarloEnvelope:
    return MonteCarloEnvelope(
        status=MonteCarloStatus.UNAVAILABLE,
        reason=reason,
        input="mtm_daily_returns.csv:mtm_daily_return",
        framing="single_sealed_window_screen",
        selective=False,
        algorithm_version=SANDBOX_MC_VERSION,
        core_algorithm_version=CORE_ALGORITHM_VERSION,
        sampler=SAMPLER_KIND.value,
        primary_block_length=PRIMARY_BLOCK_LENGTH,
        pinned_grid=PINNED_BLOCK_GRID,
        n_replicates=N_REPLICATES,
        quantile_levels=QUANTILE_LEVELS,
        mddar_levels=MDDAR_LEVELS,
        n_dense_days=n_dense_days,
        min_dense_days=MIN_DENSE_OOS_DAYS,
    )


def _bootstrap(panel: ReturnsPanel, block_length: int, *, max_workers: int | None = None) -> BootstrapResult:
    """Run the pinned bootstrap at one block length.

    The run identity folds in only the sealed input digest and the block length, so the
    envelope is reproducible from the sealed artifact alone and each block length draws
    its own independent stream.
    """
    return run_bootstrap(
        panel,
        sampler=SamplerSpec(SAMPLER_KIND, block_length),
        statistic=path_statistics,
        statistic_names=STATISTIC_NAMES,
        n_replicates=N_REPLICATES,
        run_identity=f"{panel.digest()}:block={block_length}",
        algorithm_version=SANDBOX_MC_VERSION,
        max_workers=max_workers,
    )


def _observed(panel: ReturnsPanel) -> MonteCarloObserved:
    vector = path_statistics(panel.values)
    return MonteCarloObserved(
        max_drawdown_pct=float(vector[0]) * 100.0,
        terminal_return_pct=float(vector[1]) * 100.0,
        time_under_water_pct=float(vector[2]) * 100.0,
        sharpe=float(vector[3]),
    )


def _artifact_value(name: str, value: float) -> float:
    return value if name == SHARPE else value * 100.0


def _quantiles(result: BootstrapResult, panel: ReturnsPanel) -> tuple[MonteCarloQuantile, ...]:
    """The primary view: a symmetric band per statistic plus the pinned drawdown tail."""
    band = result.quantiles(QUANTILE_LEVELS)
    rows = [
        MonteCarloQuantile(
            statistic=_ARTIFACT_STATISTIC[name],
            level=level,
            value=_artifact_value(name, float(band[row, column])),
        )
        for row, level in enumerate(QUANTILE_LEVELS)
        for column, name in enumerate(result.statistic_names)
    ]
    for level in MDDAR_LEVELS:
        if level in QUANTILE_LEVELS:
            continue
        quantile = mddar(result, level, panel=panel, statistic_name=MAX_DRAWDOWN)
        if quantile.value is None:  # pragma: no cover - the min-sample gate passed already
            raise _InputRejected(quantile.reason)
        rows.append(
            MonteCarloQuantile(
                statistic=_ARTIFACT_STATISTIC[MAX_DRAWDOWN],
                level=level,
                value=quantile.value * 100.0,
            )
        )
    return tuple(rows)


def _sensitivity(results: dict[int, BootstrapResult], panel: ReturnsPanel) -> tuple[MonteCarloBlockSensitivity, ...]:
    """Every pinned block length, reported - block dependence stays visible, never optimized."""
    rows: list[MonteCarloBlockSensitivity] = []
    for block_length in PINNED_BLOCK_GRID:
        result = results[block_length]
        column = result.statistic_names.index(MAX_DRAWDOWN)
        median = float(result.quantiles([0.5])[0, column])
        tail = mddar(result, MDDAR_95, panel=panel, statistic_name=MAX_DRAWDOWN)
        if tail.value is None:  # pragma: no cover - the min-sample gate passed already
            raise _InputRejected(tail.reason)
        rows.append(
            MonteCarloBlockSensitivity(
                block_length=block_length,
                median_max_drawdown_pct=median * 100.0,
                mddar_95_pct=tail.value * 100.0,
            )
        )
    return tuple(rows)


def preregistration(panel: ReturnsPanel) -> McPreregistration:
    """The sealed primary view for this run: pinned block grid + the window's own length.

    The bootstrap resamples exactly as many days as the sealed window holds, so the
    horizon is an input property rather than a choosable one.
    """
    return McPreregistration(primary_horizon_days=panel.n_dates)


def build_monte_carlo_envelope(
    mtm_daily_returns: pd.DataFrame | None,
    *,
    max_workers: int | None = None,
) -> MonteCarloEnvelope:
    """Build the advisory envelope for one sealed window, or an explicit unavailable state.

    ``max_workers`` exists for the determinism proof only: the core guarantees a
    byte-identical result across serial and parallel execution, and publication always
    takes the serial path.
    """
    try:
        panel = _panel(mtm_daily_returns)
        results = {block: _bootstrap(panel, block, max_workers=max_workers) for block in PINNED_BLOCK_GRID}
        primary = results[PRIMARY_BLOCK_LENGTH]
        quantiles = _quantiles(primary, panel)
        sensitivity = _sensitivity(results, panel)
    except _InputRejected as rejection:
        n_dense_days = 0 if mtm_daily_returns is None else len(mtm_daily_returns)
        return _unavailable(rejection.reason, n_dense_days=n_dense_days)

    prereg = preregistration(panel)
    return MonteCarloEnvelope(
        status=MonteCarloStatus.OK,
        reason=(
            f"single sealed-window screen over {panel.n_dates} dense mark-to-market days; "
            f"{N_REPLICATES} stationary-bootstrap paths per block length"
        ),
        input="mtm_daily_returns.csv:mtm_daily_return",
        framing="single_sealed_window_screen",
        selective=False,
        algorithm_version=SANDBOX_MC_VERSION,
        core_algorithm_version=CORE_ALGORITHM_VERSION,
        sampler=SAMPLER_KIND.value,
        primary_block_length=prereg.primary_block_length,
        pinned_grid=prereg.pinned_grid,
        n_replicates=N_REPLICATES,
        quantile_levels=QUANTILE_LEVELS,
        mddar_levels=MDDAR_LEVELS,
        n_dense_days=panel.n_dates,
        min_dense_days=MIN_DENSE_OOS_DAYS,
        primary_horizon_days=prereg.primary_horizon_days,
        input_digest=primary.input_digest,
        seed=f"{primary.seed:032x}",
        result_digest=primary.digest(),
        observed=_observed(panel),
        quantiles=quantiles,
        block_sensitivity=sensitivity,
    )
