"""Monte Carlo acceptance & anti-overfitting gates (issue #449).

These gates guard every Monte Carlo *risk-envelope* surface built on the shared MC
core (``src/monte_carlo``). They **complement** the DSR/PBO/MRP deflation gates in
``deflation_gates.py``; they do not replace or blend with them. DSR/PBO/MRP fight
*selection risk* (data snooping over a family of trials); these gates fight the
**new** selection surface a per-run MC envelope introduces (a researcher preferring
the trial with the prettiest downside fan) plus the calibration and minimum-sample
failure modes a bootstrap drawdown band can hide. See the second-opinion review's
concern #2 (multiple testing / family interaction) and concern #7 (calibration /
coverage + minimum sample).

Four gates, all **fail-closed**:

1. :func:`evaluate_family_interaction` -- any MC metric that could influence
   selection must carry a ``family_n`` accounting entry (mirroring the DSR
   trial-count discipline) or be explicitly declared non-selective. An uncounted
   selective metric fails the gate; this is enforced, not merely documented.
2. :func:`evaluate_coverage` (built from :func:`assess_band_coverage`) -- on
   synthetic oracles with a known drawdown law, empirical coverage of the 90/95/99
   MDDaR bands must match nominal within tolerance. This is a real coverage check,
   not the "more tail than IID" ordering check.
3. :func:`mddar` / :func:`evaluate_min_sample` -- below a pinned minimum count of
   dense OOS days, drawdown quantiles return an explicit *unavailable* rather than a
   meaningless number.
4. :func:`evaluate_preregistration` -- the single primary horizon/block length is
   preregistered in ``monte_carlo_summary.json``; the gate refuses a summary whose
   primary view drifts from the sealed preregistration, closing post-hoc
   horizon/threshold shopping.

:func:`politis_white_block_length` is a *diagnostic reference only* (concern #8): it
reports whether the pinned grid brackets the data-driven optimum, including an honest
``below_grid`` result for serially uncorrelated returns. It never selects a block
length -- pinning-and-reporting-all is deliberate, so the block-length dependence of
the tail statistics stays visible instead of being optimized away.

This module depends on the MC core (``src/monte_carlo``) but the core never depends
back; the dependency direction is acyclic. It is intentionally *not* re-exported from
``src.research_grading.__init__`` so importing the DSR/PBO/MRP gates does not pull the
MC core.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from src.monte_carlo.samplers import SamplerKind, SamplerSpec, draw_indices
from src.monte_carlo.statistics import max_drawdown
from src.monte_carlo.types import BootstrapResult, ReturnsPanel
from src.research_grading.deflation_gates import GateVerdict

# --- Preregistered primary view (mirrors the DSR trial-count preregistration) ----
# The single primary block length is the "primary view"; the full pinned grid is
# reported for sensitivity. Both are preregistered so no post-hoc block/horizon
# shopping is possible on the sealed path.
PRIMARY_BLOCK_LENGTH: int = 7
PINNED_BLOCK_GRID: tuple[int, ...] = (3, 7, 14, 30)

# --- Minimum-sample gate ---------------------------------------------------------
# Below this many dense OOS days, a max-drawdown tail quantile (e.g. MDDaR99) is
# meaningless -- a short exit-day-sparse series has too few peak-to-trough excursions
# to estimate a tail. Pinned, not caller-tunable, so it cannot be shopped downward.
MIN_DENSE_OOS_DAYS: int = 60

# --- Calibration / coverage gate -------------------------------------------------
MDDAR_LEVELS: tuple[float, ...] = (0.90, 0.95, 0.99)
# Tolerance on |empirical - nominal| coverage. Set to admit the stationary block
# bootstrap's documented mild drawdown conservatism (single-path quantile-estimation
# variance biases coverage a little below nominal by Jensen's inequality) while
# still failing a grossly miscalibrated envelope such as an IID (block-length-1)
# resample, whose coverage error on a dependent series is ~0.5.
COVERAGE_TOLERANCE: float = 0.13

# The acceptance gate is defined over this complete, pinned calibration suite.
# These are minimum evidence sizes rather than caller-tunable parameters: accepting
# smaller reports would make a nominal-looking result possible by construction.
REQUIRED_COVERAGE_ORACLES: tuple[str, ...] = ("ar1", "garch", "regime_switch")
COVERAGE_SAMPLER: SamplerSpec = SamplerSpec(SamplerKind.STATIONARY, 30)
MIN_COVERAGE_PATHS: int = 100
MIN_COVERAGE_PATH_LENGTH: int = 1200
MIN_COVERAGE_REPLICATES: int = 500
MIN_COVERAGE_TRUTH_PATHS: int = 2500

# Process-local capability attached only after ``assess_band_coverage`` has run a
# canonical oracle through the bootstrap measurement. Report fields remain useful
# diagnostics, but they are not accepted as proof that the measurement happened.
_COVERAGE_MEASUREMENT_PROVENANCE = object()

# The reference statistic column these gates read from a BootstrapResult.
DEFAULT_DRAWDOWN_STATISTIC: str = "max_drawdown"


# ====================================================================== 1. family
@dataclass(frozen=True, slots=True)
class McMetric:
    """A declared Monte Carlo metric and its selection-accounting status.

    ``selective`` answers "could this metric influence selection or ranking?". A
    selective metric MUST carry a ``family_n_entry`` (the ledger key it is counted
    under, mirroring a DSR trial). A metric with ``selective=False`` is an explicit
    non-selective declaration: it is descriptive only and kept out of any ranking,
    so it needs no entry.
    """

    name: str
    selective: bool
    family_n_entry: str | None = None


def evaluate_family_interaction(metrics: Sequence[McMetric], *, family_ledger: Collection[str]) -> GateVerdict:
    """Fail-closed multiple-testing / family-interaction gate.

    Passes iff every selection-influencing MC metric carries a ``family_n_entry``
    that is present in the authoritative family ledger. An uncounted selective
    metric -- the "pick the prettiest envelope" data-snooping channel -- fails.
    Non-selective metrics are allowed without an entry (explicit non-selective
    declaration).
    """
    ledger_entries = set(family_ledger)
    uncounted = [m.name for m in metrics if m.selective and m.family_n_entry is None]
    selective_entry_list = [m.family_n_entry for m in metrics if m.selective and m.family_n_entry is not None]
    selective_entries = set(selective_entry_list)
    duplicate_entries = sorted(entry for entry, count in Counter(selective_entry_list).items() if count > 1)
    missing_entries = sorted(entry for entry in selective_entries if entry not in ledger_entries)
    metrics_dict = {
        "n_metrics": len(metrics),
        "n_selective": sum(m.selective for m in metrics),
        "selective_entries": sorted(selective_entries),
        "family_n": len(ledger_entries),
        "uncounted_selective_metrics": uncounted,
        "duplicate_family_entries": duplicate_entries,
        "missing_family_entries": missing_entries,
    }
    if uncounted:
        return GateVerdict(
            "MC-FAMILY",
            False,
            f"{len(uncounted)} selective MC metric(s) without a family_n accounting entry: "
            f"{uncounted} -- an uncounted selection surface (data-snooping), fail-closed",
            metrics_dict,
        )
    if missing_entries:
        return GateVerdict(
            "MC-FAMILY",
            False,
            f"selective MC accounting entries are absent from the family ledger: "
            f"{missing_entries} -- selection accounting incomplete, fail-closed",
            metrics_dict,
        )
    if duplicate_entries:
        return GateVerdict(
            "MC-FAMILY",
            False,
            f"multiple selective MC metrics share family_n accounting entries: "
            f"{duplicate_entries} -- each selection surface requires an independent entry, "
            "fail-closed",
            metrics_dict,
        )
    return GateVerdict(
        "MC-FAMILY",
        True,
        f"all {metrics_dict['n_selective']} selective MC metric(s) counted against "
        f"family_n={metrics_dict['family_n']} (or declared non-selective)",
        metrics_dict,
    )


def _missing_primary_horizon() -> int:
    raise ValueError("primary_horizon_days must be explicitly sealed to a positive integer.")


# ============================================================= 4. preregistration
@dataclass(frozen=True, slots=True)
class McPreregistration:
    """The sealed primary view: single primary block length + the pinned grid.

    Mirrors DSR trial-count preregistration. The primary block length is the single
    "primary view"; the full pinned grid is reported for sensitivity. Both are frozen
    here so the sealed artifact records them and no post-hoc block/horizon shopping is
    possible.
    """

    primary_block_length: int = PRIMARY_BLOCK_LENGTH
    primary_horizon_days: int = field(default_factory=_missing_primary_horizon)
    pinned_grid: tuple[int, ...] = PINNED_BLOCK_GRID

    def __post_init__(self) -> None:
        if self.primary_block_length != PRIMARY_BLOCK_LENGTH:
            raise ValueError(f"primary_block_length must be the canonical value {PRIMARY_BLOCK_LENGTH}.")
        if self.pinned_grid != PINNED_BLOCK_GRID:
            raise ValueError(f"pinned_grid must be the canonical grid {PINNED_BLOCK_GRID}.")
        if type(self.primary_horizon_days) is not int or self.primary_horizon_days < 1:
            raise ValueError("primary_horizon_days must be a positive integer.")

    def summary(self) -> dict:
        """The preregistration block recorded in ``monte_carlo_summary.json``."""
        return {
            "primary_block_length": self.primary_block_length,
            "primary_horizon_days": self.primary_horizon_days,
            "pinned_grid": list(self.pinned_grid),
        }


def evaluate_preregistration(summary: Mapping, *, expected: McPreregistration) -> GateVerdict:
    """Fail-closed check that a ``monte_carlo_summary.json`` matches the sealed prereg.

    Refuses a summary whose primary block length, primary horizon, or pinned grid
    drifts from ``expected`` -- that drift is exactly the post-hoc horizon/threshold
    shopping the sealed path must forbid. Missing keys fail-closed.
    """
    expected_summary = expected.summary()
    missing = [key for key in expected_summary if key not in summary]
    if missing:
        return GateVerdict(
            "MC-PREREG",
            False,
            f"monte_carlo_summary is missing preregistration key(s) {missing} -- fail-closed",
            {"missing_keys": missing},
        )
    mismatches = {
        key: {"expected": expected_summary[key], "found": _normalize(summary[key])}
        for key in expected_summary
        if _normalize(summary[key]) != _normalize(expected_summary[key])
    }
    if mismatches:
        return GateVerdict(
            "MC-PREREG",
            False,
            f"monte_carlo_summary primary view drifts from sealed preregistration {list(mismatches)} "
            "-- possible post-hoc horizon/block shopping, fail-closed",
            {"mismatches": mismatches},
        )
    return GateVerdict(
        "MC-PREREG",
        True,
        f"primary view sealed: block={expected.primary_block_length}, "
        f"horizon={expected.primary_horizon_days}, grid={list(expected.pinned_grid)}",
        {"preregistration": expected_summary},
    )


def _normalize(value: object) -> object:
    """List/tuple-insensitive comparison so JSON round-tripping does not spuriously mismatch."""
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    return value


# ================================================================ 3. minimum sample
@dataclass(frozen=True, slots=True)
class DrawdownQuantile:
    """A drawdown quantile (e.g. MDDaR99) that is explicit about being unavailable.

    ``available`` is ``False`` and ``value`` is ``None`` when the source series has
    fewer than ``min_dense_days`` dense OOS days -- the gate returns an explicit
    "unavailable" rather than a meaningless tail number.
    """

    level: float
    value: float | None
    available: bool
    n_dense_days: int
    min_dense_days: int
    reason: str


def mddar(
    result: BootstrapResult,
    level: float,
    *,
    panel: ReturnsPanel,
    statistic_name: str = DEFAULT_DRAWDOWN_STATISTIC,
) -> DrawdownQuantile:
    """Maximum-Drawdown-at-Risk at ``level`` from a bootstrap result, min-sample gated.

    Returns an *unavailable* :class:`DrawdownQuantile` when the source panel has fewer
    than :data:`MIN_DENSE_OOS_DAYS` rows. The panel digest must match the bootstrap
    result, so callers cannot substitute an unrelated length for the data that
    produced the result.
    """
    if not 0.0 < level < 1.0:
        raise ValueError("MDDaR level must be strictly between 0 and 1.")
    if panel.digest() != result.input_digest:
        raise ValueError("ReturnsPanel digest does not match BootstrapResult input_digest.")
    n_dense_days = panel.n_dates
    if n_dense_days < MIN_DENSE_OOS_DAYS:
        return DrawdownQuantile(
            level=level,
            value=None,
            available=False,
            n_dense_days=int(n_dense_days),
            min_dense_days=MIN_DENSE_OOS_DAYS,
            reason=(
                f"unavailable: {n_dense_days} dense OOS days < minimum {MIN_DENSE_OOS_DAYS} "
                "-- drawdown tail quantile is meaningless below the pinned floor"
            ),
        )
    if statistic_name not in result.statistic_names:
        raise ValueError(f"BootstrapResult has no statistic {statistic_name!r}; available: {result.statistic_names}")
    column = result.statistic_names.index(statistic_name)
    value = float(result.quantiles([level])[0, column])
    return DrawdownQuantile(
        level=level,
        value=value,
        available=True,
        n_dense_days=int(n_dense_days),
        min_dense_days=MIN_DENSE_OOS_DAYS,
        reason=f"MDDaR{int(level * 100)}={value:.4f} over {result.n_replicates} replicates",
    )


def evaluate_min_sample(panel: ReturnsPanel) -> GateVerdict:
    """Gate uniform wrapper: passes iff the source series clears the dense-day floor."""
    n_dense_days = panel.n_dates
    passed = n_dense_days >= MIN_DENSE_OOS_DAYS
    return GateVerdict(
        "MC-MINSAMPLE",
        passed,
        f"{n_dense_days} dense OOS days {'>=' if passed else '<'} minimum {MIN_DENSE_OOS_DAYS}"
        + ("" if passed else " -- drawdown quantiles unavailable"),
        {"n_dense_days": int(n_dense_days), "min_dense_days": MIN_DENSE_OOS_DAYS},
    )


# ================================================================= 2. calibration
@dataclass(frozen=True, slots=True)
class CoverageReport:
    """Nominal-vs-empirical coverage of the MDDaR bands on a synthetic oracle."""

    nominal_levels: tuple[float, ...]
    empirical_coverage: tuple[float, ...]
    tolerance: float
    sampler: str
    n_paths: int
    path_length: int
    n_replicates: int
    truth_paths: int
    max_abs_error: float
    oracle: str = ""
    errors: tuple[float, ...] = field(default_factory=tuple)
    _measurement_provenance: object | None = field(default=None, init=False, repr=False, compare=False)


def _ar1_coverage_oracle(n: int, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, 0.01, size=n)
    series = np.empty(n, dtype=np.float64)
    series[0] = noise[0]
    for index in range(1, n):
        series[index] = 0.7 * series[index - 1] + noise[index]
    return series


def _garch_coverage_oracle(n: int, rng: np.random.Generator) -> np.ndarray:
    omega, alpha, beta = 1e-6, 0.1, 0.85
    shocks = rng.standard_normal(n)
    variance = omega / (1.0 - alpha - beta)
    series = np.empty(n, dtype=np.float64)
    for index in range(n):
        series[index] = np.sqrt(variance) * shocks[index]
        variance = omega + alpha * series[index] ** 2 + beta * variance
    return series


def _regime_switch_coverage_oracle(n: int, rng: np.random.Generator) -> np.ndarray:
    series = np.empty(n, dtype=np.float64)
    in_crash = False
    for index in range(n):
        if in_crash:
            if rng.random() < 0.125:
                in_crash = False
        elif rng.random() < 0.03:
            in_crash = True
        mean, sigma = (-0.008, 0.015) if in_crash else (0.0012, 0.006)
        series[index] = rng.normal(mean, sigma)
    return series


_COVERAGE_ORACLES: Mapping[str, Callable[[int, np.random.Generator], np.ndarray]] = {
    "ar1": _ar1_coverage_oracle,
    "garch": _garch_coverage_oracle,
    "regime_switch": _regime_switch_coverage_oracle,
}


def assess_band_coverage(
    oracle: str,
    *,
    sampler: SamplerSpec,
    n_paths: int,
    path_length: int,
    n_replicates: int,
    seed: int,
    truth_paths: int,
    nominal_levels: Sequence[float] = MDDAR_LEVELS,
    tolerance: float = COVERAGE_TOLERANCE,
) -> CoverageReport:
    """Measure empirical coverage of the MDDaR bands against a known drawdown law.

    ``oracle`` selects one of the pinned synthetic processes whose drawdown
    distribution is the *truth*. Callers cannot substitute a generator while keeping
    a canonical oracle label. The truth distribution is estimated once from
    ``truth_paths`` independent paths. For each of ``n_paths`` observed paths, the
    block bootstrap builds a drawdown distribution and its ``p``-quantile band
    (MDDaR_p); the empirical coverage of that band is the fraction of truth drawdowns
    at or below it. A perfectly calibrated bootstrap yields empirical coverage ``= p``.
    This is a genuine coverage check, not the "more tail than IID" ordering check.
    """
    levels = tuple(float(p) for p in nominal_levels)
    if not levels or any(not 0.0 < p < 1.0 for p in levels):
        raise ValueError("nominal_levels must be non-empty and strictly within (0, 1).")
    try:
        make_series = _COVERAGE_ORACLES[oracle]
    except KeyError as error:
        raise ValueError(f"oracle must be one of {REQUIRED_COVERAGE_ORACLES}; got {oracle!r}.") from error

    truth_rng = np.random.default_rng(seed + 0x7717)
    truth = np.sort(np.array([max_drawdown(make_series(path_length, truth_rng)) for _ in range(truth_paths)]))

    rng = np.random.default_rng(seed)
    coverage_sums = np.zeros(len(levels), dtype=np.float64)
    for _ in range(n_paths):
        observed = make_series(path_length, rng)
        draws = np.array(
            [max_drawdown(observed[draw_indices(sampler, observed.shape[0], rng)]) for _ in range(n_replicates)]
        )
        band = np.quantile(draws, levels)
        # Fraction of truth drawdowns covered (<=) by each band edge.
        covered = np.searchsorted(truth, band, side="right") / truth_paths
        coverage_sums += covered
    empirical = coverage_sums / n_paths
    errors = tuple(abs(float(empirical[i]) - levels[i]) for i in range(len(levels)))
    report = CoverageReport(
        oracle=oracle,
        nominal_levels=levels,
        empirical_coverage=tuple(float(x) for x in empirical),
        tolerance=float(tolerance),
        sampler=sampler.algorithm_tag,
        n_paths=int(n_paths),
        path_length=int(path_length),
        n_replicates=int(n_replicates),
        truth_paths=int(truth_paths),
        max_abs_error=max(errors),
        errors=errors,
    )
    object.__setattr__(report, "_measurement_provenance", _COVERAGE_MEASUREMENT_PROVENANCE)
    return report


def evaluate_coverage(reports: CoverageReport | Sequence[CoverageReport]) -> GateVerdict:
    """Fail-closed calibration gate over the complete canonical oracle suite."""
    report_list = [reports] if isinstance(reports, CoverageReport) else list(reports)
    contract_violations: list[str] = []
    oracle_names = [report.oracle for report in report_list]
    missing_oracles = sorted(set(REQUIRED_COVERAGE_ORACLES) - set(oracle_names))
    unexpected_oracles = sorted(set(oracle_names) - set(REQUIRED_COVERAGE_ORACLES))
    duplicate_oracles = sorted({oracle for oracle in oracle_names if oracle_names.count(oracle) > 1})
    if missing_oracles:
        contract_violations.append(f"missing required oracle(s) {missing_oracles}")
    if unexpected_oracles:
        contract_violations.append(f"unexpected oracle(s) {unexpected_oracles}")
    if duplicate_oracles:
        contract_violations.append(f"duplicate oracle report(s) {duplicate_oracles}")

    report_metrics = []
    max_errors = []
    minimum_counts = {
        "n_paths": MIN_COVERAGE_PATHS,
        "path_length": MIN_COVERAGE_PATH_LENGTH,
        "n_replicates": MIN_COVERAGE_REPLICATES,
        "truth_paths": MIN_COVERAGE_TRUTH_PATHS,
    }
    for report in report_list:
        prefix = f"{report.oracle or '<missing oracle>'}: "
        nominal = tuple(float(value) for value in report.nominal_levels)
        empirical = tuple(float(value) for value in report.empirical_coverage)
        vectors_equal_length = len(nominal) == len(empirical)
        vectors_finite = all(math.isfinite(value) for value in (*nominal, *empirical))
        vectors_in_range = all(0.0 <= value <= 1.0 for value in (*nominal, *empirical))
        errors = (
            tuple(abs(observed - expected) for expected, observed in zip(nominal, empirical))
            if vectors_equal_length and vectors_finite
            else ()
        )
        recomputed_max_abs_error = max(errors, default=math.inf)
        max_errors.append(recomputed_max_abs_error)
        evidence_counts = {
            "n_paths": report.n_paths,
            "path_length": report.path_length,
            "n_replicates": report.n_replicates,
            "truth_paths": report.truth_paths,
        }

        if report._measurement_provenance is not _COVERAGE_MEASUREMENT_PROVENANCE:
            contract_violations.append(prefix + "report was not produced by canonical coverage measurement")
        if not vectors_equal_length:
            contract_violations.append(prefix + "coverage vectors differ in length")
        if not vectors_finite:
            contract_violations.append(prefix + "coverage vectors contain non-finite values")
        if not vectors_in_range:
            contract_violations.append(prefix + "coverage vectors contain values outside [0, 1]")
        if nominal != MDDAR_LEVELS:
            contract_violations.append(prefix + f"nominal levels must equal {MDDAR_LEVELS}")
        if report.tolerance != COVERAGE_TOLERANCE:
            contract_violations.append(prefix + f"tolerance must equal {COVERAGE_TOLERANCE}")
        if report.sampler != COVERAGE_SAMPLER.algorithm_tag:
            contract_violations.append(prefix + f"sampler must equal {COVERAGE_SAMPLER.algorithm_tag!r}")
        for name, minimum in minimum_counts.items():
            value = evidence_counts[name]
            if type(value) is not int or value < minimum:
                contract_violations.append(prefix + f"{name} must be at least {minimum}")

        report_metrics.append(
            {
                "oracle": report.oracle,
                "nominal_levels": list(nominal),
                "empirical_coverage": list(empirical),
                "errors": list(errors),
                "max_abs_error": recomputed_max_abs_error,
                "reported_errors": list(report.errors),
                "reported_tolerance": report.tolerance,
                "reported_max_abs_error": report.max_abs_error,
                "sampler": report.sampler,
                **evidence_counts,
            }
        )

    max_abs_error = max(max_errors, default=math.inf)
    passed = not contract_violations and max_abs_error <= COVERAGE_TOLERANCE
    reason = (
        f"coverage suite violates canonical acceptance contract: {', '.join(contract_violations)} -- fail-closed"
        if contract_violations
        else f"max |empirical-nominal| coverage error={max_abs_error:.3f} "
        f"{'<=' if passed else '>'} tol {COVERAGE_TOLERANCE} across "
        f"{list(REQUIRED_COVERAGE_ORACLES)} using {COVERAGE_SAMPLER.algorithm_tag}"
    )
    return GateVerdict(
        "MC-COVERAGE",
        passed,
        reason,
        {
            "required_oracles": list(REQUIRED_COVERAGE_ORACLES),
            "missing_oracles": missing_oracles,
            "unexpected_oracles": unexpected_oracles,
            "duplicate_oracles": duplicate_oracles,
            "minimum_counts": minimum_counts,
            "tolerance": COVERAGE_TOLERANCE,
            "max_abs_error": max_abs_error,
            "reports": report_metrics,
        },
    )


# ============================================================ diagnostic: Politis-White
@dataclass(frozen=True, slots=True)
class BlockGridDiagnostic:
    """Reference check reporting whether the grid brackets the data-driven optimum.

    Diagnostic only -- it never selects a block length. Pinning-and-reporting the
    whole grid is deliberate (it keeps the tail statistics' block-length dependence
    visible); the Politis-White optimum is computed once per series purely to compare
    it with the grid bounds.
    """

    optimal_block_length: float
    grid: tuple[int, ...]
    brackets_optimum: bool
    below_grid: bool
    above_grid: bool


def politis_white_block_length(series: Sequence[float] | np.ndarray) -> float:
    """Politis & White (2004) automatic block length for the stationary bootstrap.

    Corrected per Patton, Politis & White (2009). Returns the data-driven *mean*
    block length, mirroring the ``arch`` reference implementation. Diagnostic only --
    never a selector. Falls back to ``sqrt(n)`` (clipped to the admissible max) when
    the long-run-variance estimate degenerates.
    """
    x = np.asarray(series, dtype=np.float64).reshape(-1)
    n = x.size
    if n < 4:
        return 1.0
    eps = x - x.mean()
    variance = float(np.sum(eps * eps) / n)
    b_max = float(math.ceil(min(3.0 * math.sqrt(n), n / 3.0)))
    if variance <= 0.0:  # constant series: no dependence to estimate
        return 1.0

    kn = max(5, math.ceil(math.log10(n)))
    m_max = math.ceil(math.sqrt(n)) + kn
    m_max = min(m_max, n - 1)
    autocov = np.array([float(np.sum(eps[k:] * eps[: n - k]) / n) for k in range(m_max + 1)])
    rho = autocov / autocov[0]

    # Smallest lag after which kn consecutive |rho| fall below the significance band.
    crit = 2.0 * math.sqrt(math.log10(n) / n)
    m = m_max
    for k in range(1, m_max - kn + 2):
        if np.all(np.abs(rho[k : k + kn]) < crit):
            m = k
            break
    m = max(m, 1)
    bandwidth = min(2 * m, m_max)

    lags = np.arange(-bandwidth, bandwidth + 1)
    scaled = np.abs(lags) / bandwidth
    flat_top = np.where(scaled <= 0.5, 1.0, np.where(scaled <= 1.0, 2.0 * (1.0 - scaled), 0.0))
    autocov_full = autocov[np.abs(lags)]
    g_hat = float(np.sum(flat_top * np.abs(lags) * autocov_full))
    lr_var = float(np.sum(flat_top * autocov_full))  # flat-top long-run variance estimate
    d_sb = 2.0 * lr_var * lr_var
    if d_sb <= 0.0 or g_hat == 0.0:
        return float(min(max(1.0, math.sqrt(n)), b_max))
    b_sb = ((2.0 * g_hat * g_hat) / d_sb) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    return float(min(max(b_sb, 1.0), b_max))


def diagnose_block_grid(
    series: Sequence[float] | np.ndarray, *, grid: Sequence[int] = PINNED_BLOCK_GRID
) -> BlockGridDiagnostic:
    """Compute the Politis-White optimum once and report whether ``grid`` brackets it."""
    grid_tuple = tuple(int(b) for b in grid)
    if not grid_tuple:
        raise ValueError("grid must be non-empty.")
    b_opt = politis_white_block_length(series)
    low, high = min(grid_tuple), max(grid_tuple)
    return BlockGridDiagnostic(
        optimal_block_length=b_opt,
        grid=grid_tuple,
        brackets_optimum=low <= b_opt <= high,
        below_grid=b_opt < low,
        above_grid=b_opt > high,
    )
