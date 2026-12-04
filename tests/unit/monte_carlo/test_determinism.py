"""Determinism gate: byte-identical output across serial and parallel execution.

The hard contract is that a pinned RNG is *not* enough — the reduction order must
be fixed too. These tests assert byte-identity between serial and real-process
runs, prove order-independence under shuffled completion, and check the seed is
hash-derived from run identity + algorithm version and stored in the result.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from src.monte_carlo.engine import _compute_statistic, run_bootstrap
from src.monte_carlo.samplers import SamplerKind, SamplerSpec
from src.monte_carlo.seeding import derive_seed, replicate_seed_sequences
from src.monte_carlo.statistics import DRAWDOWN_STATISTIC_NAMES, drawdown_statistics
from src.monte_carlo.types import CORE_ALGORITHM_VERSION, ReturnsPanel

_SPEC = SamplerSpec(SamplerKind.STATIONARY, 8)


def _panel(seed: int = 0, n_dates: int = 120, n_tickers: int = 3) -> ReturnsPanel:
    values = np.random.default_rng(seed).normal(0.0005, 0.02, size=(n_dates, n_tickers))
    dates = tuple(f"2024-{1 + i // 28:02d}-{1 + i % 28:02d}" for i in range(n_dates))
    return ReturnsPanel(dates=dates, tickers=tuple(f"T{i}" for i in range(n_tickers)), values=values)


def _run(panel: ReturnsPanel, *, run_identity: str = "run-alpha", max_workers: int | None = None):
    return run_bootstrap(
        panel,
        sampler=_SPEC,
        statistic=drawdown_statistics,
        statistic_names=DRAWDOWN_STATISTIC_NAMES,
        n_replicates=500,
        run_identity=run_identity,
        max_workers=max_workers,
    )


def test_serial_and_parallel_are_byte_identical() -> None:
    # Given: the same panel, seed identity, and sampler.
    panel = _panel()

    # When: run serially and across four worker processes.
    serial = _run(panel, max_workers=1)
    parallel = _run(panel, max_workers=4)

    # Then: the statistics matrix and its digest are bit-for-bit identical.
    assert serial.statistics.tobytes() == parallel.statistics.tobytes()
    assert serial.digest() == parallel.digest()


def test_reduction_order_is_fixed_under_shuffled_completion() -> None:
    # Given: the canonical serial result.
    panel = _panel(seed=1)
    reference = _run(panel, max_workers=1)

    # When: the same replicates are computed in a shuffled ("out of order") completion
    #       order and each written to its canonical row — the engine's placement rule.
    seed = derive_seed("run-alpha", CORE_ALGORITHM_VERSION)
    children = replicate_seed_sequences(seed, reference.n_replicates)
    shuffled = np.random.default_rng(99).permutation(reference.n_replicates)
    rebuilt = np.empty_like(reference.statistics)
    for index in shuffled:
        rebuilt[index] = _compute_statistic(panel.values, _SPEC, drawdown_statistics, 2, children[index])

    # Then: completion order does not perturb a single bit — nor the reduced quantiles.
    assert rebuilt.tobytes() == reference.statistics.tobytes()
    assert reference.quantiles([0.05, 0.5, 0.95]).tobytes() == np.quantile(rebuilt, [0.05, 0.5, 0.95], axis=0).tobytes()


def test_real_process_pool_is_exercised_and_agrees() -> None:
    # Guard: only assert the real-process path where a pool can actually be created.
    try:
        with ProcessPoolExecutor(max_workers=2):
            pass
    except (PermissionError, OSError):  # pragma: no cover - environment-dependent
        pytest.skip("process pools unavailable in this environment")

    panel = _panel(seed=2)
    assert _run(panel, max_workers=1).digest() == _run(panel, max_workers=2).digest()


def test_pool_oserror_falls_back_to_identical_serial_result(monkeypatch: pytest.MonkeyPatch) -> None:
    panel = _panel(seed=6)
    serial = _run(panel, max_workers=1)

    def unavailable_pool(*args, **kwargs):
        raise OSError("process resources unavailable")

    monkeypatch.setattr("src.monte_carlo.engine.ProcessPoolExecutor", unavailable_pool)
    fallback = _run(panel, max_workers=2)

    assert fallback.digest() == serial.digest()


def test_seed_is_hash_derived_from_identity_and_version_and_stored() -> None:
    panel = _panel(seed=3)
    result = _run(panel, run_identity="run-beta")

    # The stored seed is exactly the hash-derived master seed.
    assert result.seed == derive_seed("run-beta", CORE_ALGORITHM_VERSION)
    assert result.algorithm_version == CORE_ALGORITHM_VERSION
    assert result.input_digest == panel.digest()


def test_same_identity_reproduces_and_different_identity_diverges() -> None:
    panel = _panel(seed=4)

    # Same identity → byte-identical reproduction.
    assert _run(panel, run_identity="rid").digest() == _run(panel, run_identity="rid").digest()

    # Different run identity → different derived seed → different output.
    assert _run(panel, run_identity="rid-a").digest() != _run(panel, run_identity="rid-b").digest()


def test_derive_seed_is_collision_resistant_across_boundary() -> None:
    # Length-prefixed hashing means concatenation-ambiguous pairs do not collide.
    assert derive_seed("ab", "c") != derive_seed("a", "bc")


def test_both_samplers_run_deterministically_through_the_engine() -> None:
    panel = _panel(seed=5)
    for kind in (SamplerKind.MOVING_BLOCK, SamplerKind.STATIONARY):
        spec = SamplerSpec(kind, 8)
        first = run_bootstrap(
            panel,
            sampler=spec,
            statistic=drawdown_statistics,
            statistic_names=DRAWDOWN_STATISTIC_NAMES,
            n_replicates=200,
            run_identity="rid",
        )
        second = run_bootstrap(
            panel,
            sampler=spec,
            statistic=drawdown_statistics,
            statistic_names=DRAWDOWN_STATISTIC_NAMES,
            n_replicates=200,
            run_identity="rid",
        )
        assert first.digest() == second.digest()
        assert first.sampler == spec.algorithm_tag
