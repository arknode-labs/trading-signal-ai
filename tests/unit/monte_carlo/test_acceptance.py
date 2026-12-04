"""Acceptance-gate tests for the Monte Carlo anti-overfitting gates (issue #449).

The calibration/coverage tests reuse the same synthetic oracles the MC core is
validated against (``synthetic.py``): AR(1) serial correlation, GARCH volatility
clustering, and a persistent regime-switch crash law. Every stochastic test pins a
seed, so each assertion is deterministic (pass/fail is reproducible, never flaky).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.monte_carlo import (
    DRAWDOWN_STATISTIC_NAMES,
    ReturnsPanel,
    SamplerKind,
    SamplerSpec,
    drawdown_statistics,
    run_bootstrap,
)
from src.research_grading.mc_acceptance import (
    COVERAGE_TOLERANCE,
    MDDAR_LEVELS,
    MIN_COVERAGE_PATH_LENGTH,
    MIN_COVERAGE_PATHS,
    MIN_COVERAGE_REPLICATES,
    MIN_COVERAGE_TRUTH_PATHS,
    MIN_DENSE_OOS_DAYS,
    PINNED_BLOCK_GRID,
    PRIMARY_BLOCK_LENGTH,
    REQUIRED_COVERAGE_ORACLES,
    CoverageReport,
    McMetric,
    McPreregistration,
    assess_band_coverage,
    diagnose_block_grid,
    evaluate_coverage,
    evaluate_family_interaction,
    evaluate_min_sample,
    evaluate_preregistration,
    mddar,
    politis_white_block_length,
)

from .synthetic import ar1_returns, garch_returns, regime_switch_returns

# ------------------------------------------------------------- oracle definitions
# Block 30 (the pinned grid's max) calibrates all three drawdown laws; IID (block 1)
# grossly miscalibrates the dependent ones. Params chosen so the block bootstrap's
# empirical coverage lands within COVERAGE_TOLERANCE of nominal.
_BLOCK = SamplerSpec(SamplerKind.STATIONARY, 30)
_IID = SamplerSpec(SamplerKind.STATIONARY, 1)


def _ar1(n: int, rng: np.random.Generator) -> np.ndarray:
    return ar1_returns(n, phi=0.7, rng=rng, sigma=0.01)


def _garch(n: int, rng: np.random.Generator) -> np.ndarray:
    return garch_returns(n, rng)


def _regime(n: int, rng: np.random.Generator) -> np.ndarray:
    # Frequent, moderately persistent crashes: a block-capturable drawdown law.
    return regime_switch_returns(
        n, rng, enter_crash_probability=0.03, exit_crash_probability=0.125, crash=(-0.008, 0.015)
    )


# =================================================== 1. family-interaction gate
def test_family_gate_passes_when_selective_metrics_are_counted():
    metrics = [
        McMetric("MDDaR99", selective=True, family_n_entry="mc:mddar99"),
        McMetric("time_under_water", selective=False),
    ]
    verdict = evaluate_family_interaction(metrics, family_ledger={"baseline", "mc:mddar99"})
    assert verdict.passed is True
    assert verdict.metrics["n_selective"] == 1
    assert verdict.metrics["family_n"] == 2


def test_family_gate_fails_on_uncounted_selective_metric():
    # The "pick the prettiest envelope" data-snooping channel: a selective metric
    # with no family_n accounting entry.
    metrics = [McMetric("tightest_downside_fan", selective=True, family_n_entry=None)]
    verdict = evaluate_family_interaction(metrics, family_ledger={"baseline"})
    assert verdict.passed is False
    assert verdict.metrics["uncounted_selective_metrics"] == ["tightest_downside_fan"]


def test_family_gate_allows_non_selective_without_entry():
    metrics = [McMetric("descriptive_band", selective=False, family_n_entry=None)]
    assert evaluate_family_interaction(metrics, family_ledger=()).passed is True


def test_family_gate_fails_when_selective_entry_is_missing_from_ledger():
    metrics = [
        McMetric("MDDaR95", selective=True, family_n_entry="mc:mddar95"),
        McMetric("MDDaR99", selective=True, family_n_entry="mc:mddar99"),
    ]
    verdict = evaluate_family_interaction(metrics, family_ledger={"mc:mddar95"})
    assert verdict.passed is False
    assert verdict.metrics["missing_family_entries"] == ["mc:mddar99"]


def test_family_gate_fails_when_selective_metrics_share_ledger_entry():
    metrics = [
        McMetric("MDDaR90", selective=True, family_n_entry="mc:drawdown"),
        McMetric("MDDaR95", selective=True, family_n_entry="mc:drawdown"),
        McMetric("MDDaR99", selective=True, family_n_entry="mc:drawdown"),
    ]
    verdict = evaluate_family_interaction(metrics, family_ledger={"mc:drawdown"})
    assert verdict.passed is False
    assert verdict.metrics["duplicate_family_entries"] == ["mc:drawdown"]


# ===================================================== 4. preregistration gate
def test_preregistration_defaults_match_pinned_primary():
    prereg = McPreregistration(primary_horizon_days=7)
    assert prereg.primary_block_length == PRIMARY_BLOCK_LENGTH
    assert prereg.pinned_grid == PINNED_BLOCK_GRID


def test_preregistration_rejects_noncanonical_primary():
    with pytest.raises(ValueError, match="canonical value"):
        McPreregistration(primary_block_length=5, primary_horizon_days=7)


def test_preregistration_rejects_noncanonical_grid():
    with pytest.raises(ValueError, match="canonical grid"):
        McPreregistration(primary_horizon_days=7, pinned_grid=(3, 7, 14))


def test_preregistration_requires_positive_explicit_horizon():
    with pytest.raises(ValueError, match="explicitly sealed"):
        McPreregistration()
    with pytest.raises(ValueError, match="positive integer"):
        McPreregistration(primary_horizon_days=None)
    with pytest.raises(ValueError, match="positive integer"):
        McPreregistration(primary_horizon_days=0)


def test_preregistration_gate_passes_matching_summary():
    prereg = McPreregistration(primary_horizon_days=7)
    # A JSON round-trip turns the grid tuple into a list; the gate must tolerate that.
    summary = {
        "primary_block_length": 7,
        "primary_horizon_days": 7,
        "pinned_grid": [3, 7, 14, 30],
    }
    assert evaluate_preregistration(summary, expected=prereg).passed is True


def test_preregistration_gate_fails_on_horizon_shopping():
    prereg = McPreregistration(primary_horizon_days=7)
    shopped = {"primary_block_length": 30, "primary_horizon_days": 7, "pinned_grid": [3, 7, 14, 30]}
    verdict = evaluate_preregistration(shopped, expected=prereg)
    assert verdict.passed is False
    assert "primary_block_length" in verdict.metrics["mismatches"]


def test_preregistration_gate_fails_on_missing_key():
    prereg = McPreregistration(primary_horizon_days=7)
    verdict = evaluate_preregistration({"primary_block_length": 7}, expected=prereg)
    assert verdict.passed is False
    assert "primary_horizon_days" in verdict.metrics["missing_keys"]


# ======================================================== 3. minimum-sample gate
def _drawdown_result(n_days: int, seed_tag: str):
    rng = np.random.default_rng(0)
    series = _regime(n_days, rng)
    dates = tuple(f"2020-{d:05d}" for d in range(n_days))
    panel = ReturnsPanel.from_series(dates, series)
    result = run_bootstrap(
        panel,
        sampler=_BLOCK,
        statistic=drawdown_statistics,
        statistic_names=DRAWDOWN_STATISTIC_NAMES,
        n_replicates=200,
        run_identity=seed_tag,
    )
    return panel, result


def test_mddar_unavailable_below_minimum_dense_days():
    panel, result = _drawdown_result(MIN_DENSE_OOS_DAYS - 1, "min-sample-short")
    q = mddar(result, 0.99, panel=panel)
    assert q.available is False
    assert q.value is None
    assert "unavailable" in q.reason


def test_mddar_available_above_minimum_matches_result_quantile():
    n_days = MIN_DENSE_OOS_DAYS + 40
    panel, result = _drawdown_result(n_days, "min-sample")
    q = mddar(result, 0.99, panel=panel)
    assert q.available is True
    column = result.statistic_names.index("max_drawdown")
    expected = float(result.quantiles([0.99])[0, column])
    assert q.value == pytest.approx(expected)


def test_mddar_rejects_unknown_statistic():
    panel, result = _drawdown_result(MIN_DENSE_OOS_DAYS + 10, "min-sample")
    with pytest.raises(ValueError, match="no statistic"):
        mddar(result, 0.99, panel=panel, statistic_name="not_a_stat")


def test_mddar_rejects_out_of_range_level():
    panel, result = _drawdown_result(MIN_DENSE_OOS_DAYS + 10, "min-sample")
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        mddar(result, 1.0, panel=panel)


def test_mddar_rejects_panel_that_did_not_produce_result():
    panel, result = _drawdown_result(MIN_DENSE_OOS_DAYS + 10, "min-sample")
    other_panel = ReturnsPanel.from_series(panel.dates, panel.values[:, 0] + 0.001)
    with pytest.raises(ValueError, match="digest does not match"):
        mddar(result, 0.99, panel=other_panel)


def test_min_sample_gate_pass_and_fail():
    passing_panel = ReturnsPanel.from_series(
        tuple(f"2020-{day:05d}" for day in range(MIN_DENSE_OOS_DAYS)),
        np.zeros(MIN_DENSE_OOS_DAYS),
    )
    failing_panel = ReturnsPanel.from_series(
        tuple(f"2020-{day:05d}" for day in range(MIN_DENSE_OOS_DAYS - 1)),
        np.zeros(MIN_DENSE_OOS_DAYS - 1),
    )
    assert evaluate_min_sample(passing_panel).passed is True
    assert evaluate_min_sample(failing_panel).passed is False


# =========================================================== 2. calibration gate
@pytest.fixture(scope="module")
def calibrated_coverage_reports():
    return tuple(
        assess_band_coverage(
            oracle,
            sampler=_BLOCK,
            n_paths=MIN_COVERAGE_PATHS,
            path_length=MIN_COVERAGE_PATH_LENGTH,
            n_replicates=MIN_COVERAGE_REPLICATES,
            seed=5,
            truth_paths=MIN_COVERAGE_TRUTH_PATHS,
        )
        for oracle in REQUIRED_COVERAGE_ORACLES
    )


def _claimed_report(oracle: str, **overrides) -> CoverageReport:
    values = {
        "oracle": oracle,
        "nominal_levels": MDDAR_LEVELS,
        "empirical_coverage": MDDAR_LEVELS,
        "tolerance": COVERAGE_TOLERANCE,
        "sampler": _BLOCK.algorithm_tag,
        "n_paths": MIN_COVERAGE_PATHS,
        "path_length": MIN_COVERAGE_PATH_LENGTH,
        "n_replicates": MIN_COVERAGE_REPLICATES,
        "truth_paths": MIN_COVERAGE_TRUTH_PATHS,
        "max_abs_error": 0.0,
    }
    values.update(overrides)
    return CoverageReport(**values)


def _claimed_suite(**ar1_overrides) -> tuple[CoverageReport, ...]:
    return (
        _claimed_report("ar1", **ar1_overrides),
        _claimed_report("garch"),
        _claimed_report("regime_switch"),
    )


def test_coverage_gate_passes_on_calibrated_block_bootstrap(calibrated_coverage_reports):
    verdict = evaluate_coverage(calibrated_coverage_reports)
    assert verdict.passed is True, verdict.reason
    assert all(report.max_abs_error <= COVERAGE_TOLERANCE for report in calibrated_coverage_reports)


def test_coverage_gate_fails_a_miscalibrated_iid_envelope(calibrated_coverage_reports):
    # IID resampling destroys the AR(1) dependence, so its drawdown band grossly
    # under-covers -- a real coverage check, not merely "more tail than IID".
    report = assess_band_coverage(
        "ar1",
        sampler=_IID,
        n_paths=100,
        path_length=1200,
        n_replicates=500,
        seed=5,
        truth_paths=2500,
    )
    verdict = evaluate_coverage((report, *calibrated_coverage_reports[1:]))
    assert verdict.passed is False
    assert report.max_abs_error > COVERAGE_TOLERANCE


def test_coverage_gate_recomputes_error_instead_of_trusting_report():
    verdict = evaluate_coverage(_claimed_suite(empirical_coverage=(0.0, 0.0, 0.0), errors=(0.0, 0.0, 0.0)))
    assert verdict.passed is False
    assert verdict.metrics["max_abs_error"] == pytest.approx(0.99)


def test_coverage_gate_rejects_fabricated_canonical_suite():
    verdict = evaluate_coverage(_claimed_suite())
    assert verdict.passed is False
    assert "not produced by canonical coverage measurement" in verdict.reason


def test_coverage_assessment_rejects_unregistered_oracle():
    with pytest.raises(ValueError, match="oracle must be one of"):
        assess_band_coverage(
            "fabricated",
            sampler=_BLOCK,
            n_paths=1,
            path_length=1,
            n_replicates=1,
            seed=5,
            truth_paths=1,
        )


def test_coverage_gate_rejects_noncanonical_tolerance():
    verdict = evaluate_coverage(_claimed_suite(tolerance=1.0))
    assert verdict.passed is False
    assert "tolerance must equal" in verdict.reason


@pytest.mark.parametrize(
    ("nominal", "empirical"),
    [
        (MDDAR_LEVELS, (0.9, 0.95)),
        (MDDAR_LEVELS, (0.9, float("nan"), 0.99)),
        (MDDAR_LEVELS, (0.9, 0.95, 1.1)),
        ((0.8, 0.9, 0.95), (0.8, 0.9, 0.95)),
    ],
)
def test_coverage_gate_rejects_invalid_or_noncanonical_vectors(nominal, empirical):
    verdict = evaluate_coverage(_claimed_suite(nominal_levels=nominal, empirical_coverage=empirical))
    assert verdict.passed is False


def test_coverage_gate_rejects_insufficient_evidence_report():
    verdict = evaluate_coverage(
        _claimed_suite(
            sampler="fabricated:not-a-bootstrap",
            n_paths=1,
            path_length=1,
            n_replicates=1,
            truth_paths=1,
        )
    )
    assert verdict.passed is False
    assert "sampler must equal 'stationary:30'" in verdict.reason
    assert f"n_paths must be at least {MIN_COVERAGE_PATHS}" in verdict.reason


def test_coverage_gate_rejects_unproven_single_report():
    report = CoverageReport(
        nominal_levels=MDDAR_LEVELS,
        empirical_coverage=MDDAR_LEVELS,
        tolerance=COVERAGE_TOLERANCE,
        sampler="fabricated:not-a-bootstrap",
        n_paths=1,
        path_length=1,
        n_replicates=1,
        truth_paths=1,
        max_abs_error=0.0,
    )
    verdict = evaluate_coverage(report)
    assert verdict.passed is False
    assert verdict.metrics["missing_oracles"] == list(REQUIRED_COVERAGE_ORACLES)


def test_coverage_gate_requires_every_canonical_oracle():
    verdict = evaluate_coverage((_claimed_report("ar1"),))
    assert verdict.passed is False
    assert verdict.metrics["missing_oracles"] == ["garch", "regime_switch"]


# ============================================= diagnostic: Politis-White reference
def test_politis_white_brackets_grid_for_dependent_oracles():
    # AR(1) and the regime law have return-level dependence, so the data-driven
    # optimum sits inside the pinned grid -- confirming the grid brackets it.
    ar1_series = _ar1(2000, np.random.default_rng(0))
    regime_series = regime_switch_returns(
        2000,
        np.random.default_rng(0),
        enter_crash_probability=0.03,
        exit_crash_probability=0.125,
        crash=(-0.008, 0.015),
    )
    # ar1 phi=0.3 keeps the optimum comfortably mid-grid at this length.
    mild_ar1 = ar1_returns(2000, phi=0.3, rng=np.random.default_rng(0), sigma=0.01)
    assert diagnose_block_grid(mild_ar1).brackets_optimum is True
    assert diagnose_block_grid(regime_series).brackets_optimum is True
    # Stronger dependence pushes the optimum up but it stays a finite reference.
    assert politis_white_block_length(ar1_series) > PRIMARY_BLOCK_LENGTH


def test_politis_white_reports_optimum_below_grid_for_uncorrelated_returns():
    # GARCH returns are serially uncorrelated (dependence lives in squared returns),
    # so the mean's optimal block is ~1 -- below the grid. The diagnostic reports it
    # honestly rather than silently clamping; the grid is deliberately not tuned to
    # the mean (concern #8).
    garch_series = _garch(2000, np.random.default_rng(0))
    diagnostic = diagnose_block_grid(garch_series)
    assert diagnostic.below_grid is True
    assert diagnostic.brackets_optimum is False


def test_politis_white_degenerate_series_returns_unit_block():
    assert politis_white_block_length(np.zeros(500)) == 1.0
    assert politis_white_block_length([0.1, 0.2]) == 1.0
