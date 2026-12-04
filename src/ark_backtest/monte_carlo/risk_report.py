"""Fold-aware Monte Carlo risk envelope for ArkBacktest (issue #447).

Wires the shared Monte Carlo core (``src/monte_carlo``, #445) into ArkBacktest OOS
reports over the dense fold-labeled daily MTM series (#446). The envelope reports
the observed backtest **beside** a simulated risk distribution (MDDaR, P(terminal
loss), time under water, terminal-NAV / Sharpe quantiles, longest loss cluster, MC
standard error) so path risk is visible without blending it into any single score.

Fold-awareness
--------------
ArkBacktest has *real* walk-forward folds (``WalkForwardValidator``), so the
stationary bootstrap is drawn **within** each contiguous fold segment: the series
is cut at every ``fold_id`` change, each segment is bootstrapped independently via
the shared core, and the per-segment resampled paths are concatenated in date
order into a full synthetic path. A block therefore *cannot* cross a fold or
sealed-holdout boundary by construction -- the days on either side of a boundary
never live in the same panel. ``pooled_folds`` is the explicit opt-in that instead
bootstraps the whole series in one panel (blocks may cross boundaries); it exists
for a deliberate pooled analysis and is never the default. This gate is correct
*here* and is explicitly not carried to the sandbox (#448), which has no folds.

Determinism
-----------
Every bootstrap seed is hash-derived from a run identity that folds in the MC
seed, the sampler, the block length, the series digest, and the segment id, so the
same config reproduces byte-identical paths and a change in any input forces a
fresh, auditable stream. Reductions run over the fixed canonical path matrix, so
serial and parallel execution agree bit-for-bit -- the determinism the downstream
#449 gates assert.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.ark_backtest.config.base import MonteCarloConfig
from src.ark_backtest.costs import MonteCarloCostAssumptions
from src.ark_backtest.engine.mtm import DATE_COL, FOLD_ID_COL, RETURN_COL, DenseMTMSeries
from src.ark_backtest.monte_carlo.statistics import (
    ENVELOPE_METRIC_NAMES,
    LONGEST_LOSS_CLUSTER,
    MDDAR,
    TERMINAL_RETURN,
    envelope_statistics,
    reduce_paths,
)
from src.monte_carlo import (
    CORE_ALGORITHM_VERSION,
    ReturnsPanel,
    SamplerKind,
    SamplerSpec,
    equal_weight_returns,
    run_bootstrap,
)

# Adapter algorithm version -- distinct from the core's version so an ArkBacktest MC
# change forces a fresh seed stream without touching the shared core's identity.
ARK_BACKTEST_MC_VERSION = "arkbacktest-mc/v1"

# Metrics whose *upper* tail is the risk (report the pinned MDDaR upper quantiles);
# the rest report the symmetric terminal quantile band.
_UPPER_TAIL_METRICS = (MDDAR, LONGEST_LOSS_CLUSTER)

_SAMPLER_KINDS = {"stationary": SamplerKind.STATIONARY, "moving_block": SamplerKind.MOVING_BLOCK}


@dataclass(frozen=True)
class _FoldSegment:
    """One contiguous same-fold run of the dense OOS series."""

    fold_id: int
    dates: tuple[str, ...]
    returns: np.ndarray


@dataclass(frozen=True)
class BlockLengthEnvelope:
    """The simulated envelope at one mean block length."""

    block_length: int
    quantiles: dict[str, list[tuple[float, float]]]
    means: dict[str, float]
    standard_error: dict[str, float]
    p_terminal_loss: float
    segment_seeds: dict[int, int]
    path_digest: str
    _paths: np.ndarray | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class MonteCarloRiskReport:
    """The fold-aware MC risk report emitted beside the observed ArkBacktest run."""

    status: str  # "ok" | "unavailable"
    reason: str
    sampler: str
    seed: int
    n_replicates: int
    n_oos_days: int
    n_folds: int
    pooled_folds: bool
    primary_block_length: int
    block_lengths: tuple[int, ...]
    periods_per_year: float
    capital_base: float
    series_digest: str
    algorithm_version: str
    observed: dict[str, float]
    observed_terminal_nav: float
    mddar_quantiles: tuple[float, ...]
    terminal_quantiles: tuple[float, ...]
    cost_assumptions: MonteCarloCostAssumptions
    determinism_digest: str
    envelopes: dict[int, BlockLengthEnvelope] = field(default_factory=dict)

    @property
    def primary(self) -> BlockLengthEnvelope | None:
        return self.envelopes.get(self.primary_block_length)

    @property
    def fold_boundary_note(self) -> str:
        if self.pooled_folds:
            return (
                "Pooled cross-fold sampling was explicitly opted into, so bootstrap blocks may cross fold boundaries."
            )
        return (
            "Fold-aware: no bootstrap block crosses a fold or sealed-holdout boundary. "
            "Set analysis.monte_carlo.pooled_folds=true to opt into cross-fold pooling."
        )

    @property
    def cost_conditioning_note(self) -> str:
        return (
            "Every quantile is conditional on source-book cost/funding assumptions "
            f"({self.cost_assumptions.funding_basis}). "
            "MC cannot add cost realism absent from the input series (review concern #9)."
        )

    @property
    def cost_summary(self) -> str:
        return self.cost_assumptions.rendered_summary

    def _quantiles_for(self, metric: str) -> tuple[float, ...]:
        return self.mddar_quantiles if metric in _UPPER_TAIL_METRICS else self.terminal_quantiles

    def to_summary_dict(self) -> dict[str, Any]:
        """Report-friendly summary (``monte_carlo_summary.json``)."""
        summary: dict[str, Any] = {
            "schema": "arkbacktest.monte_carlo.v1",
            "status": self.status,
            "reason": self.reason,
            "algorithm_version": self.algorithm_version,
            "core_algorithm_version": CORE_ALGORITHM_VERSION,
            "sampler": self.sampler,
            "seed": self.seed,
            "n_replicates": self.n_replicates,
            "n_oos_days": self.n_oos_days,
            "n_folds": self.n_folds,
            "pooled_folds": self.pooled_folds,
            "fold_aware": not self.pooled_folds,
            "primary_block_length": self.primary_block_length,
            "block_lengths": list(self.block_lengths),
            "periods_per_year": self.periods_per_year,
            "capital_base": self.capital_base,
            "series_digest": self.series_digest,
            "determinism_digest": self.determinism_digest,
            "mddar_quantiles": list(self.mddar_quantiles),
            "terminal_quantiles": list(self.terminal_quantiles),
            "observed": self.observed,
            "observed_terminal_nav": self.observed_terminal_nav,
            "cost_assumptions": self.cost_assumptions.model_dump(mode="json"),
            "notes": {
                "sharpe": (
                    "MC Sharpe interval is a CROSS-CHECK of PSR/DSR, not a competing Sharpe number. "
                    "DSR already adjusts for skew/kurtosis and AR(1); rough agreement is expected, "
                    "disagreement is a flag (review concern #6)."
                ),
                "cost_conditioning": self.cost_conditioning_note,
                "fold_boundaries": self.fold_boundary_note,
            },
        }
        if self.status != "ok":
            return summary

        primary = self.primary
        summary["primary"] = self._envelope_summary(primary) if primary is not None else None
        summary["sensitivity"] = {
            str(block_length): self._envelope_summary(env) for block_length, env in sorted(self.envelopes.items())
        }
        return summary

    def _envelope_summary(self, env: BlockLengthEnvelope) -> dict[str, Any]:
        quantiles = {
            metric: [{"q": q, "value": value} for q, value in env.quantiles[metric]] for metric in ENVELOPE_METRIC_NAMES
        }
        # Terminal NAV band derives from the terminal-return quantiles.
        terminal_nav = [
            {"q": q, "value": self.capital_base * (1.0 + value)} for q, value in env.quantiles[TERMINAL_RETURN]
        ]
        return {
            "block_length": env.block_length,
            "p_terminal_loss": env.p_terminal_loss,
            "quantiles": quantiles,
            "terminal_nav_quantiles": terminal_nav,
            "means": env.means,
            "mc_standard_error": env.standard_error,
            "segment_seeds": {str(k): v for k, v in sorted(env.segment_seeds.items())},
            "path_digest": env.path_digest,
        }

    def quantiles_frame(self):
        """Primary-view per-metric quantiles beside the observed value (``monte_carlo_quantiles.csv``)."""
        import pandas as pd

        primary = self.primary
        rows: list[dict[str, Any]] = []
        if primary is not None:
            for metric in ENVELOPE_METRIC_NAMES:
                for q, value in primary.quantiles[metric]:
                    rows.append(
                        {
                            "metric": metric,
                            "block_length": primary.block_length,
                            "quantile": q,
                            "simulated": value,
                            "observed": self.observed.get(metric),
                        }
                    )
        return pd.DataFrame(rows, columns=["metric", "block_length", "quantile", "simulated", "observed"])

    def sensitivity_frame(self):
        """Per-block-length key metrics so block-length dependence is visible (``monte_carlo_sensitivity.csv``)."""
        import pandas as pd

        rows: list[dict[str, Any]] = []
        for block_length, env in sorted(self.envelopes.items()):
            row: dict[str, Any] = {
                "block_length": block_length,
                "is_primary": block_length == self.primary_block_length,
                "p_terminal_loss": env.p_terminal_loss,
            }
            for metric in ENVELOPE_METRIC_NAMES:
                for q, value in env.quantiles[metric]:
                    row[f"{metric}_q{round(q * 100):02d}"] = value
                row[f"{metric}_mean"] = env.means[metric]
                row[f"{metric}_mc_se"] = env.standard_error[metric]
            rows.append(row)
        return pd.DataFrame(rows)

    @property
    def has_debug_paths(self) -> bool:
        return bool(self.envelopes) and all(env._paths is not None for env in self.envelopes.values())

    def debug_arrays(self) -> dict[str, np.ndarray] | None:
        """Full synthetic path matrices per block length (optional ``monte_carlo_debug.npz``)."""
        if not self.has_debug_paths:
            return None
        arrays: dict[str, np.ndarray] = {"metric_names": np.array(ENVELOPE_METRIC_NAMES)}
        for block_length, env in sorted(self.envelopes.items()):
            paths = env._paths
            if paths is None:
                return None
            arrays[f"paths_block_{block_length}"] = paths
        return arrays


def _segments(series: DenseMTMSeries) -> list[_FoldSegment]:
    """Cut the dense OOS series into contiguous same-fold runs (the bootstrap panels).

    A new segment starts at every ``fold_id`` change. Because the #446 contract
    guarantees density within a fold, each segment's calendar days are consecutive,
    so a within-segment block never spans a boundary. This is what makes the
    fold-aware guarantee structural rather than a runtime filter.
    """
    frame = series.frame
    fold_ids = frame[FOLD_ID_COL].to_numpy()
    dates = frame[DATE_COL].astype("datetime64[ns]").astype(str).to_numpy()
    returns = frame[RETURN_COL].to_numpy(dtype=np.float64)

    segments: list[_FoldSegment] = []
    start = 0
    n = len(fold_ids)
    for i in range(1, n + 1):
        if i == n or fold_ids[i] != fold_ids[start]:
            segments.append(
                _FoldSegment(
                    fold_id=int(fold_ids[start]),
                    dates=tuple(dates[start:i]),
                    returns=returns[start:i].copy(),
                )
            )
            start = i
    return segments


def _sampler_spec(config: MonteCarloConfig, block_length: int) -> SamplerSpec:
    return SamplerSpec(kind=_SAMPLER_KINDS[config.sampler], block_length=block_length)


def _resample_segment_paths(
    segment_index: int,
    segment: _FoldSegment,
    sampler: SamplerSpec,
    base_identity: str,
    n_replicates: int,
    max_workers: int | None,
) -> tuple[np.ndarray, int]:
    """Return ``(n_replicates, len)`` resampled paths for one segment and its master seed.

    A length-1 segment has a single arrangement (any block draw returns its only
    day), so it is tiled deterministically -- no RNG, no violation of the panel's
    minimum-length contract.
    """
    values = segment.returns
    if len(values) < 2:
        return np.tile(values.reshape(1, -1), (n_replicates, 1)), 0

    panel = ReturnsPanel.from_series(segment.dates, values)
    run_identity = f"{base_identity}|segment={segment_index}|fold={segment.fold_id}"
    result = run_bootstrap(
        panel,
        sampler=sampler,
        statistic=equal_weight_returns,
        statistic_names=segment.dates,
        n_replicates=n_replicates,
        run_identity=run_identity,
        algorithm_version=ARK_BACKTEST_MC_VERSION,
        max_workers=max_workers,
    )
    return result.statistics, result.seed


def _composed_paths(
    series: DenseMTMSeries,
    segments: list[_FoldSegment],
    config: MonteCarloConfig,
    sampler: SamplerSpec,
    base_identity: str,
) -> tuple[np.ndarray, dict[int, int]]:
    """Build the ``(n_replicates, n_oos_days)`` synthetic path matrix and segment seeds.

    Fold-aware (default): concatenate each segment's independently resampled paths
    in date order. Pooled (opt-in): a single whole-series bootstrap whose blocks may
    cross fold boundaries.
    """
    n_replicates = config.n_replicates
    if config.pooled_folds:
        panel = ReturnsPanel.from_series(
            series.frame[DATE_COL].astype("datetime64[ns]").astype(str).tolist(),
            series.frame[RETURN_COL].to_numpy(dtype=np.float64),
        )
        result = run_bootstrap(
            panel,
            sampler=sampler,
            statistic=equal_weight_returns,
            statistic_names=tuple(series.frame[DATE_COL].astype("datetime64[ns]").astype(str).tolist()),
            n_replicates=n_replicates,
            run_identity=f"{base_identity}|pooled",
            algorithm_version=ARK_BACKTEST_MC_VERSION,
            max_workers=config.max_workers,
        )
        return result.statistics, {-1: result.seed}

    columns: list[np.ndarray] = []
    seeds: dict[int, int] = {}
    for index, segment in enumerate(segments):
        paths, seed = _resample_segment_paths(index, segment, sampler, base_identity, n_replicates, config.max_workers)
        columns.append(paths)
        seeds[index] = seed
    composed = np.hstack(columns)
    # The fold-aware guarantee: concatenated segment widths must reconstruct exactly
    # the dense OOS span, or segmentation dropped/duplicated a boundary day.
    expected = len(series.frame)
    if composed.shape[1] != expected:
        raise ValueError(
            f"composed path width {composed.shape[1]} != {expected} OOS days; fold segmentation is inconsistent"
        )
    return composed, seeds


def _path_digest(paths: np.ndarray) -> str:
    hasher = hashlib.sha256()
    hasher.update(np.ascontiguousarray(paths, dtype=np.float64).tobytes())
    return hasher.hexdigest()


def _quantile_pairs(column: np.ndarray, quantiles: tuple[float, ...]) -> list[tuple[float, float]]:
    values = np.quantile(column, np.asarray(quantiles, dtype=np.float64))
    return [(float(q), float(v)) for q, v in zip(quantiles, values)]


def _build_envelope(
    block_length: int,
    metrics: np.ndarray,
    path_digest: str,
    segment_seeds: dict[int, int],
    mddar_quantiles: tuple[float, ...],
    terminal_quantiles: tuple[float, ...],
    paths: np.ndarray | None,
) -> BlockLengthEnvelope:
    n = metrics.shape[0]
    quantiles: dict[str, list[tuple[float, float]]] = {}
    means: dict[str, float] = {}
    standard_error: dict[str, float] = {}
    for j, metric in enumerate(ENVELOPE_METRIC_NAMES):
        column = metrics[:, j]
        qs = mddar_quantiles if metric in _UPPER_TAIL_METRICS else terminal_quantiles
        quantiles[metric] = _quantile_pairs(column, qs)
        means[metric] = float(np.mean(column))
        std = float(np.std(column, ddof=1)) if n > 1 else 0.0
        standard_error[metric] = std / np.sqrt(n) if n > 0 else 0.0
    terminal_column = metrics[:, ENVELOPE_METRIC_NAMES.index(TERMINAL_RETURN)]
    p_terminal_loss = float(np.mean(terminal_column < 0.0))
    return BlockLengthEnvelope(
        block_length=block_length,
        quantiles=quantiles,
        means=means,
        standard_error=standard_error,
        p_terminal_loss=p_terminal_loss,
        segment_seeds=segment_seeds,
        path_digest=path_digest,
        _paths=paths,
    )


def _observed_metrics(series: DenseMTMSeries, periods_per_year: float) -> dict[str, float]:
    observed = envelope_statistics(series.frame[RETURN_COL].to_numpy(dtype=np.float64), periods_per_year)
    return {metric: float(observed[j]) for j, metric in enumerate(ENVELOPE_METRIC_NAMES)}


def build_mc_risk_report(
    series: DenseMTMSeries,
    config: MonteCarloConfig,
    *,
    cost_assumptions: MonteCarloCostAssumptions | dict[str, Any],
) -> MonteCarloRiskReport:
    """Build the fold-aware Monte Carlo risk report from the dense OOS MTM series.

    Args:
        series: The dense fold-labeled daily OOS MTM series (#446).
        config: The strict ``analysis.monte_carlo`` config (#447).
        cost_assumptions: Complete source-book cost/funding assumptions the
            envelope is conditional on (review concern #9).

    Returns:
        A :class:`MonteCarloRiskReport`. When the dense OOS span is shorter than
        ``config.min_oos_days`` the report is returned with ``status="unavailable"``
        and no simulated envelopes -- drawdown quantiles from a too-short series are
        meaningless (review concern #7). The observed metrics are always populated.
    """
    validated_cost_assumptions = MonteCarloCostAssumptions.model_validate(cost_assumptions)
    frame = series.frame
    n_oos_days = len(frame)
    segments = _segments(series)
    capital_base = float(series.capital_base)
    series_digest = ReturnsPanel.from_series(
        frame[DATE_COL].astype("datetime64[ns]").astype(str).tolist(),
        frame[RETURN_COL].to_numpy(dtype=np.float64),
    ).digest()

    observed = _observed_metrics(series, config.periods_per_year)
    observed_terminal_nav = capital_base * (1.0 + observed[TERMINAL_RETURN])

    base = MonteCarloRiskReport(
        status="ok",
        reason="",
        sampler=config.sampler,
        seed=config.seed,
        n_replicates=config.n_replicates,
        n_oos_days=n_oos_days,
        n_folds=len({seg.fold_id for seg in segments}),
        pooled_folds=config.pooled_folds,
        primary_block_length=config.primary_block_length,
        block_lengths=tuple(config.block_lengths),
        periods_per_year=config.periods_per_year,
        capital_base=capital_base,
        series_digest=series_digest,
        algorithm_version=ARK_BACKTEST_MC_VERSION,
        observed=observed,
        observed_terminal_nav=observed_terminal_nav,
        mddar_quantiles=tuple(config.mddar_quantiles),
        terminal_quantiles=tuple(config.terminal_quantiles),
        cost_assumptions=validated_cost_assumptions,
        determinism_digest="",
        envelopes={},
    )

    if n_oos_days < config.min_oos_days:
        reason = (
            f"dense OOS span has {n_oos_days} days < min_oos_days={config.min_oos_days}; "
            "drawdown quantiles are unavailable for a series this short"
        )
        return _replace(base, status="unavailable", reason=reason)

    envelopes: dict[int, BlockLengthEnvelope] = {}
    path_digests: list[str] = []
    for block_length in config.block_lengths:
        sampler = _sampler_spec(config, block_length)
        base_identity = (
            f"{ARK_BACKTEST_MC_VERSION}|seed={config.seed}|series={series_digest}|sampler={sampler.algorithm_tag}"
        )
        paths, segment_seeds = _composed_paths(series, segments, config, sampler, base_identity)
        metrics = reduce_paths(paths, config.periods_per_year)
        digest = _path_digest(paths)
        path_digests.append(f"{block_length}:{digest}")
        envelopes[block_length] = _build_envelope(
            block_length,
            metrics,
            digest,
            segment_seeds,
            tuple(config.mddar_quantiles),
            tuple(config.terminal_quantiles),
            paths if config.emit_debug_npz else None,
        )

    determinism_hasher = hashlib.sha256()
    for entry in sorted(path_digests):
        determinism_hasher.update(entry.encode("utf-8"))
        determinism_hasher.update(b"\x00")

    return _replace(base, envelopes=envelopes, determinism_digest=determinism_hasher.hexdigest())


def _replace(report: MonteCarloRiskReport, **changes: Any) -> MonteCarloRiskReport:
    """Frozen-dataclass replace helper (avoids importing dataclasses.replace at call sites)."""
    from dataclasses import replace

    return replace(report, **changes)
