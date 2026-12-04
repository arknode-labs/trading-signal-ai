"""Synthetic-oracle tests for the stationary bootstrap.

Each oracle has a known dependence property that a dependence-preserving block
bootstrap must retain and an IID resample (mean block length 1) must destroy:

* AR(1)         -> serial correlation of returns
* GARCH(1,1)    -> volatility clustering (serial correlation of squared returns)
* regime-switch -> persistent crashes, i.e. a heavy maximum-drawdown tail

The regime-switch and AR(1) cases also check *calibration*: the block bootstrap's
drawdown band covers the realized / true drawdown, where IID under-covers.
"""

from __future__ import annotations

import numpy as np

from src.monte_carlo.samplers import stationary_indices
from src.monte_carlo.statistics import max_drawdown

from .synthetic import ar1_returns, garch_returns, lag1_autocorr, regime_switch_returns

_IID_BLOCK = 1  # mean block length 1 == IID resampling (the "no dependence" baseline)


def _resample(series: np.ndarray, mean_block_length: int, rng: np.random.Generator) -> np.ndarray:
    return series[stationary_indices(len(series), mean_block_length, rng)]


def _mean_statistic(series: np.ndarray, mean_block_length: int, statistic, *, replicates: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    return float(np.mean([statistic(_resample(series, mean_block_length, rng)) for _ in range(replicates)]))


def _drawdown_quantile(series: np.ndarray, mean_block_length: int, q: float, *, replicates: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    draws = [max_drawdown(_resample(series, mean_block_length, rng)) for _ in range(replicates)]
    return float(np.quantile(draws, q))


def test_ar1_serial_correlation_is_preserved_by_blocks_not_by_iid() -> None:
    # Given: a strongly autocorrelated AR(1) series.
    series = ar1_returns(1500, phi=0.7, rng=np.random.default_rng(0))

    # When: the lag-1 autocorrelation is measured after block and IID resampling.
    block_ac = _mean_statistic(series, 25, lag1_autocorr, replicates=400, seed=1)
    iid_ac = _mean_statistic(series, _IID_BLOCK, lag1_autocorr, replicates=400, seed=1)

    # Then: block resampling retains most of the dependence; IID destroys it.
    assert block_ac > 0.4
    assert abs(iid_ac) < 0.1
    assert block_ac > iid_ac + 0.3


def test_garch_volatility_clustering_is_preserved_by_blocks_not_by_iid() -> None:
    # Given: a GARCH(1,1) series with volatility clustering (dependence in squared returns).
    series = garch_returns(2500, rng=np.random.default_rng(0))

    def squared_autocorr(sample: np.ndarray) -> float:
        return lag1_autocorr(sample**2)

    block_clustering = _mean_statistic(series, 25, squared_autocorr, replicates=400, seed=2)
    iid_clustering = _mean_statistic(series, _IID_BLOCK, squared_autocorr, replicates=400, seed=2)

    # Then: block resampling retains clustering; IID washes it out.
    assert block_clustering > 0.03
    assert block_clustering > iid_clustering + 0.02
    assert abs(iid_clustering) < 0.03


def test_regime_switch_drawdown_tail_is_covered_by_blocks_not_by_iid() -> None:
    # Given: a Monte Carlo "truth" for the 95th-percentile max drawdown of the regime DGP.
    truth_rng = np.random.default_rng(10)
    truth = [max_drawdown(regime_switch_returns(600, rng=truth_rng)) for _ in range(400)]
    true_q95 = float(np.quantile(truth, 0.95))

    # And: one observed path from the same process.
    observed = regime_switch_returns(600, rng=np.random.default_rng(0))
    realized = max_drawdown(observed)

    block_low = _drawdown_quantile(observed, 8, 0.05, replicates=1200, seed=3)
    block_high = _drawdown_quantile(observed, 8, 0.95, replicates=1200, seed=3)
    iid_high = _drawdown_quantile(observed, _IID_BLOCK, 0.95, replicates=1200, seed=3)

    # Then: the block bootstrap's 90% band covers the observed realized drawdown...
    assert block_low <= realized <= block_high
    # ...its upper tail is materially heavier than IID's...
    assert block_high > iid_high * 1.15
    # ...and IID under-estimates the true tail while blocks track it (concern #7 calibration).
    assert iid_high < true_q95
    assert abs(block_high - true_q95) < abs(iid_high - true_q95)


def test_ar1_drawdown_quantile_is_better_calibrated_than_iid() -> None:
    # Given: a Monte Carlo "truth" for the 95th-percentile max drawdown of the AR(1) DGP.
    truth_rng = np.random.default_rng(10)
    truth_draws = [max_drawdown(ar1_returns(600, phi=0.6, rng=truth_rng, sigma=0.01)) for _ in range(400)]
    true_q95 = float(np.quantile(truth_draws, 0.95))

    # When: a single observed AR(1) path is bootstrapped with blocks vs IID.
    observed = ar1_returns(600, phi=0.6, rng=np.random.default_rng(11), sigma=0.01)
    block_q95 = _drawdown_quantile(observed, 20, 0.95, replicates=800, seed=4)
    iid_q95 = _drawdown_quantile(observed, _IID_BLOCK, 0.95, replicates=800, seed=4)

    # Then: the block estimate brackets the truth and is closer to it than the IID estimate.
    assert 0.5 * true_q95 <= block_q95 <= 1.8 * true_q95
    assert abs(block_q95 - true_q95) < abs(iid_q95 - true_q95)
