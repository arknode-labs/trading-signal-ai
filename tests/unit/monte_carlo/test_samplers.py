"""Sampler unit tests: moving-block parity baseline and stationary properties."""

from __future__ import annotations

import numpy as np
import pytest

from src.monte_carlo.samplers import (
    SamplerKind,
    SamplerSpec,
    draw_indices,
    moving_block_indices,
    stationary_indices,
)


def _golden_moving_block(n_timestamps: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Literal copy of the primitive as it lived in ``conditional_ic`` — the parity baseline."""
    block_size = min(block_size, n_timestamps)
    n_blocks = int(np.ceil(n_timestamps / block_size))
    starts = rng.integers(0, n_timestamps - block_size + 1, size=n_blocks)
    indices = (starts[:, None] + np.arange(block_size)).reshape(-1)
    return indices[:n_timestamps]


@pytest.mark.parametrize("n_timestamps", [2, 7, 50, 233])
@pytest.mark.parametrize("block_size", [1, 3, 8, 40])
@pytest.mark.parametrize("seed", [0, 1, 12345])
def test_moving_block_parity_with_extracted_primitive(n_timestamps: int, block_size: int, seed: int) -> None:
    # Given/When: the core sampler and the golden baseline draw from identically seeded streams.
    core = moving_block_indices(n_timestamps, block_size, np.random.default_rng(seed))
    golden = _golden_moving_block(n_timestamps, block_size, np.random.default_rng(seed))

    # Then: they are byte-identical — the extraction preserved behavior exactly.
    assert core.tobytes() == golden.tobytes()




@pytest.mark.parametrize("n_timestamps", [5, 60, 400])
@pytest.mark.parametrize("block_size", [1, 4, 17])
def test_moving_block_indices_are_length_and_range_correct(n_timestamps: int, block_size: int) -> None:
    # When: a moving-block index sequence is drawn.
    indices = moving_block_indices(n_timestamps, block_size, np.random.default_rng(3))

    # Then: it has exactly n positions, all in range.
    assert indices.shape == (n_timestamps,)
    assert indices.min() >= 0
    assert indices.max() < n_timestamps


@pytest.mark.parametrize("mean_block_length", [1, 5, 20, 60])
def test_stationary_indices_are_length_and_range_correct(mean_block_length: int) -> None:
    # When: a stationary index sequence is drawn.
    n = 500
    indices = stationary_indices(n, mean_block_length, np.random.default_rng(9))

    # Then: it resamples to the same length and stays inside the calendar.
    assert indices.shape == (n,)
    assert indices.min() >= 0
    assert indices.max() < n


def test_stationary_first_position_starts_a_fresh_block() -> None:
    # Then: position 0 is always a fresh uniform draw, never forced to 0.
    starts = [int(stationary_indices(80, 10, np.random.default_rng(seed))[0]) for seed in range(40)]
    assert len(set(starts)) > 1


def test_stationary_mean_block_length_matches_the_parameter() -> None:
    # Given: many long stationary draws with a requested mean block length.
    n, requested = 4000, 25
    rng = np.random.default_rng(11)
    total_blocks = 0
    total_positions = 0
    for _ in range(40):
        indices = stationary_indices(n, requested, rng)
        # A new block begins wherever the index is not the previous position + 1 (mod n).
        continues = indices[1:] == (indices[:-1] + 1) % n
        n_blocks = 1 + int((~continues).sum())
        total_blocks += n_blocks
        total_positions += n

    # Then: the empirical mean block length is within 20% of the requested mean.
    empirical_mean = total_positions / total_blocks
    assert requested * 0.8 <= empirical_mean <= requested * 1.2


def test_stationary_block_length_one_is_iid_resampling() -> None:
    # Given: mean block length 1 (restart probability 1) degenerates to IID resampling.
    n = 300
    rng = np.random.default_rng(4)
    indices = stationary_indices(n, 1, rng)

    # Then: essentially every step restarts, so serial correlation of positions is destroyed.
    continues = indices[1:] == (indices[:-1] + 1) % n
    assert continues.mean() < 0.05


def test_draw_indices_dispatches_by_kind() -> None:
    # Then: the dispatcher routes each kind to its sampler (matched by seeded stream).
    moving = draw_indices(SamplerSpec(SamplerKind.MOVING_BLOCK, 6), 40, np.random.default_rng(2))
    assert moving.tobytes() == moving_block_indices(40, 6, np.random.default_rng(2)).tobytes()
    stationary = draw_indices(SamplerSpec(SamplerKind.STATIONARY, 6), 40, np.random.default_rng(2))
    assert stationary.tobytes() == stationary_indices(40, 6, np.random.default_rng(2)).tobytes()


def test_sampler_spec_rejects_nonpositive_block_length() -> None:
    with pytest.raises(ValueError, match="block length"):
        SamplerSpec(SamplerKind.STATIONARY, 0)
