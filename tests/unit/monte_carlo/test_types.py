"""Typed input/result contract tests for the Monte Carlo core."""

from __future__ import annotations

import numpy as np
import pytest

from src.monte_carlo.types import BootstrapResult, ReturnsPanel


def _panel() -> ReturnsPanel:
    dates = ("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04")
    values = np.array([[0.01, -0.02], [0.0, 0.03], [-0.01, 0.01], [0.02, -0.01]])
    return ReturnsPanel(dates=dates, tickers=("A", "B"), values=values)


def test_panel_reports_shape_and_resamples_whole_date_rows() -> None:
    panel = _panel()
    assert (panel.n_dates, panel.n_tickers) == (4, 2)

    # Resampling by date position selects entire cross-sectional rows.
    resampled = panel.resample(np.array([2, 2, 0]))
    assert resampled.shape == (3, 2)
    assert resampled[0].tolist() == [-0.01, 0.01]
    assert resampled[2].tolist() == [0.01, -0.02]


def test_from_series_builds_a_single_ticker_panel() -> None:
    panel = ReturnsPanel.from_series(["d1", "d2", "d3"], [0.01, -0.02, 0.03])
    assert panel.n_tickers == 1
    assert panel.tickers == ("PORTFOLIO",)
    assert panel.values.shape == (3, 1)


def test_panel_digest_is_content_addressed() -> None:
    panel = _panel()
    same = _panel()
    assert panel.digest() == same.digest()

    perturbed_values = panel.values.copy()
    perturbed_values[0, 0] += 1e-9
    perturbed = ReturnsPanel(dates=panel.dates, tickers=panel.tickers, values=perturbed_values)
    assert perturbed.digest() != panel.digest()


def test_panel_rejects_gaps_and_shape_and_duplicate_errors() -> None:
    with pytest.raises(ValueError, match="dense and finite"):
        ReturnsPanel.from_series(["d1", "d2", "d3"], [0.01, np.nan, 0.02])
    with pytest.raises(ValueError, match="shape"):
        ReturnsPanel(dates=("d1", "d2"), tickers=("A",), values=np.zeros((3, 1)))
    with pytest.raises(ValueError, match="strictly increasing"):
        ReturnsPanel(dates=("d1", "d1"), tickers=("A",), values=np.zeros((2, 1)))
    with pytest.raises(ValueError, match="strictly increasing"):
        ReturnsPanel(dates=("d2", "d1"), tickers=("A",), values=np.zeros((2, 1)))
    with pytest.raises(ValueError, match="at least two dates"):
        ReturnsPanel(dates=("d1",), tickers=("A",), values=np.zeros((1, 1)))
    with pytest.raises(ValueError, match="at least one ticker"):
        ReturnsPanel(dates=("d1", "d2"), tickers=(), values=np.zeros((2, 0)))


def test_panel_stores_a_canonical_immutable_copy() -> None:
    values = np.array([[0.01], [0.02], [0.03]], dtype=np.float64)
    original = values.copy()
    panel = ReturnsPanel(dates=("d1", "d2", "d3"), tickers=("A",), values=values)
    # Canonicalized to float64 and detached from the caller's array.
    assert panel.values.dtype == np.float64
    values[0, 0] = 99.0
    assert panel.values[0, 0] == original[0, 0]
    assert not panel.values.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        panel.values[0, 0] = 1.0


def test_bootstrap_result_quantiles_and_digest_are_deterministic() -> None:
    statistics = np.array([[0.1, 0.5], [0.2, 0.4], [0.3, 0.6], [0.15, 0.45]])
    result = BootstrapResult(
        statistic_names=("max_drawdown", "terminal_return"),
        statistics=statistics,
        seed=123,
        input_digest="abc",
        algorithm_version="mc-core/v1",
        sampler="stationary:5",
        n_replicates=4,
    )
    quantiles = result.quantiles([0.0, 0.5, 1.0])
    assert quantiles.shape == (3, 2)
    assert quantiles[0].tolist() == [0.1, 0.4]  # per-column minima
    assert quantiles[2].tolist() == [0.3, 0.6]  # per-column maxima
    statistics[0, 0] = 99.0
    assert result.statistics[0, 0] == 0.1
    assert not result.statistics.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        result.statistics[0, 0] = 1.0

    # The digest is stable and reacts to the statistics bytes.
    assert result.digest() == result.digest()
    mutated = BootstrapResult(
        statistic_names=result.statistic_names,
        statistics=statistics + 1e-9,
        seed=result.seed,
        input_digest=result.input_digest,
        algorithm_version=result.algorithm_version,
        sampler=result.sampler,
        n_replicates=result.n_replicates,
    )
    assert mutated.digest() != result.digest()


def test_bootstrap_result_rejects_mismatched_shape() -> None:
    with pytest.raises(ValueError, match="Statistics shape"):
        BootstrapResult(
            statistic_names=("a",),
            statistics=np.zeros((3, 2)),
            seed=1,
            input_digest="d",
            algorithm_version="v",
            sampler="s",
            n_replicates=3,
        )
