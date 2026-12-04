"""The deterministic bootstrap engine.

``run_bootstrap`` resamples a dense returns panel ``n_replicates`` times and reduces
each resampled path to a statistic vector. Its contract is byte-identity:

    same input digest + algorithm version + seed  ->  byte-identical result,
    across serial *and* parallel execution.

A pinned RNG stream alone does not buy this — floating-point reductions combined
across a varying number of parallel chunks are not bit-stable. Two things close the
gap: (1) replicate ``i`` draws from its own position-indexed seed sequence, so its
value does not depend on how work is chunked or in what order it completes; and
(2) every replicate's vector is written to its canonical row ``i`` before any
reduction, so the engine never combines partial per-chunk reductions. Serial and
parallel therefore fill the identical ``(n_replicates, n_statistics)`` matrix.
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Sequence
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np

from src.monte_carlo.samplers import SamplerSpec, draw_indices
from src.monte_carlo.seeding import derive_seed, replicate_seed_sequences
from src.monte_carlo.types import CORE_ALGORITHM_VERSION, BootstrapResult, ReturnsPanel

# A statistic maps a resampled (n_dates, n_tickers) matrix to a fixed-length vector.
# For parallel execution it must be picklable (i.e. a module-level function).
Statistic: TypeAlias = Callable[[np.ndarray], "np.ndarray | Sequence[float]"]


@dataclass(frozen=True, slots=True)
class _WorkerState:
    values: np.ndarray
    sampler: SamplerSpec
    statistic: Statistic
    width: int
    seed_sequences: list[np.random.SeedSequence]


# Set once per worker process by the pool initializer; never shared across processes.
_WORKER: _WorkerState | None = None


def _compute_statistic(
    values: np.ndarray,
    sampler: SamplerSpec,
    statistic: Statistic,
    width: int,
    seed_sequence: np.random.SeedSequence,
) -> np.ndarray:
    """Resample one path from ``seed_sequence`` and reduce it to a statistic vector."""
    rng = np.random.default_rng(seed_sequence)
    positions = draw_indices(sampler, values.shape[0], rng)
    resampled = values[positions]
    vector = np.asarray(statistic(resampled), dtype=np.float64).reshape(-1)
    if vector.shape[0] != width:
        raise ValueError(f"Statistic returned {vector.shape[0]} values; expected {width}.")
    return vector


def _init_worker(
    values: np.ndarray,
    sampler: SamplerSpec,
    statistic: Statistic,
    width: int,
    seed: int,
    n_replicates: int,
) -> None:
    global _WORKER
    # Re-spawn the identical children in-process: spawning is deterministic in (seed, i).
    seed_sequences = replicate_seed_sequences(seed, n_replicates)
    _WORKER = _WorkerState(values, sampler, statistic, width, seed_sequences)


def _run_replicate(index: int) -> tuple[int, np.ndarray]:
    state = _WORKER
    if state is None:  # pragma: no cover - defensive; initializer always runs first
        raise RuntimeError("Worker state was not initialized.")
    return index, _compute_statistic(
        state.values, state.sampler, state.statistic, state.width, state.seed_sequences[index]
    )


def _resolve_workers(max_workers: int | None, n_replicates: int) -> int:
    """Serial unless the caller opts into parallelism; never exceed replicates or cores."""
    if max_workers is None or max_workers <= 1:
        return 1
    available_cores = os.cpu_count() or 1
    return max(1, min(max_workers, n_replicates, available_cores))


def _chunksize(n_replicates: int, workers: int) -> int:
    return max(1, n_replicates // (workers * 4))


def _pool_context() -> multiprocessing.context.BaseContext:
    """Prefer a non-fork start method so a multi-threaded caller cannot deadlock.

    Bare ``fork`` in a multi-threaded process risks deadlocks (and is deprecated on
    Python 3.12+). ``forkserver`` avoids that; fall back to the platform default if
    it is unavailable so the engine still runs everywhere.
    """
    for method in ("forkserver", "spawn"):
        if method in multiprocessing.get_all_start_methods():
            return multiprocessing.get_context(method)
    return multiprocessing.get_context()


def run_bootstrap(
    panel: ReturnsPanel,
    *,
    sampler: SamplerSpec,
    statistic: Statistic,
    statistic_names: Sequence[str],
    n_replicates: int,
    run_identity: str,
    algorithm_version: str = CORE_ALGORITHM_VERSION,
    max_workers: int | None = None,
) -> BootstrapResult:
    """Run a deterministic block bootstrap over ``panel`` and reduce each path.

    The master seed is hash-derived from ``run_identity`` and ``algorithm_version``
    and stored in the result. Pass ``max_workers > 1`` to execute replicates across
    processes; the output is byte-identical to the serial run. If a process pool
    cannot be created (sandboxed semaphores) or a worker dies, execution falls back
    to the identical serial path.
    """
    if n_replicates < 1:
        raise ValueError("Replicate count must be positive.")
    names = tuple(statistic_names)
    if not names:
        raise ValueError("At least one statistic name is required.")

    seed = derive_seed(run_identity, algorithm_version)
    seed_sequences = replicate_seed_sequences(seed, n_replicates)
    values = panel.values
    width = len(names)
    statistics = np.empty((n_replicates, width), dtype=np.float64)

    workers = _resolve_workers(max_workers, n_replicates)
    if workers == 1:
        for index, seed_sequence in enumerate(seed_sequences):
            statistics[index] = _compute_statistic(values, sampler, statistic, width, seed_sequence)
    else:
        try:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=_pool_context(),
                initializer=_init_worker,
                initargs=(values, sampler, statistic, width, seed, n_replicates),
            ) as executor:
                for index, vector in executor.map(
                    _run_replicate, range(n_replicates), chunksize=_chunksize(n_replicates, workers)
                ):
                    statistics[index] = vector  # canonical placement, order-independent
        except (OSError, BrokenExecutor):
            # Recompute outside the pool try so statistic OSErrors still surface here.
            for index, seed_sequence in enumerate(seed_sequences):
                statistics[index] = _compute_statistic(values, sampler, statistic, width, seed_sequence)

    return BootstrapResult(
        statistic_names=names,
        statistics=statistics,
        seed=seed,
        input_digest=panel.digest(),
        algorithm_version=algorithm_version,
        sampler=sampler.algorithm_tag,
        n_replicates=n_replicates,
    )
