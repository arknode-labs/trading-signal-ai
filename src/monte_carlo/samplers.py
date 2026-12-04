"""Block-bootstrap index samplers for the shared Monte Carlo core.

Two dependence-preserving resamplers over calendar-date positions:

* :func:`moving_block_indices` draws fixed-length moving blocks.
* :func:`stationary_indices` draws geometric block lengths with circular wrap.

Both operate purely on integer position arrays (no pandas objects on the inner
loop) and are deterministic for a given :class:`numpy.random.Generator`.

References:
  Politis, D. N., & Romano, J. P. (1994). The Stationary Bootstrap.
  Journal of the American Statistical Association, 89(428), 1303-1313.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

MOVING_BLOCK_ALGORITHM = "moving_block"
STATIONARY_ALGORITHM = "stationary"


class SamplerKind(StrEnum):
    """Which block-bootstrap resampler to draw calendar-date positions from."""

    MOVING_BLOCK = MOVING_BLOCK_ALGORITHM
    STATIONARY = STATIONARY_ALGORITHM


@dataclass(frozen=True, slots=True)
class SamplerSpec:
    """A resampler choice plus its block-length parameter.

    ``block_length`` is the fixed block size for the moving-block sampler and the
    *mean* block length for the stationary sampler (whose block lengths are random
    geometric draws with that mean).
    """

    kind: SamplerKind
    block_length: int

    def __post_init__(self) -> None:
        if self.block_length < 1:
            raise ValueError("Sampler block length must be at least one position.")

    @property
    def algorithm_tag(self) -> str:
        """Stable identity fragment (kind + block length) for digests and artifacts."""
        return f"{self.kind.value}:{self.block_length}"


def moving_block_indices(n_timestamps: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample timestamp positions from contiguous moving blocks with replacement.

    Byte-identical to the primitive extracted from ``conditional_ic`` — blocks are
    a fixed ``block_size`` long, drawn with replacement, and the concatenation is
    truncated to exactly ``n_timestamps`` positions.
    """
    block_size = min(block_size, n_timestamps)
    n_blocks = int(np.ceil(n_timestamps / block_size))
    starts = rng.integers(0, n_timestamps - block_size + 1, size=n_blocks)
    indices = (starts[:, None] + np.arange(block_size)).reshape(-1)
    return indices[:n_timestamps]


def stationary_indices(n_timestamps: int, mean_block_length: float, rng: np.random.Generator) -> np.ndarray:
    """Sample positions via the Politis-Romano stationary bootstrap (circular wrap).

    Each position either continues the current block (probability ``1 - p``,
    stepping to the next circular position) or starts a fresh block at a uniformly
    random position (probability ``p``), where ``p = 1 / mean_block_length``. Block
    lengths are therefore geometric with mean ``mean_block_length``. The first
    position always starts a fresh block.

    The construction is vectorized but yields exactly the sequence a scalar loop
    would: within a block, ``index = (fresh_start + offset) mod n`` — modular
    integer arithmetic, so it is bit-for-bit reproducible.
    """
    if n_timestamps < 1:
        raise ValueError("Stationary bootstrap needs at least one position.")
    if mean_block_length < 1:
        raise ValueError("Mean block length must be at least one position.")
    restart_probability = 1.0 / float(mean_block_length)
    # Draw order is fixed (restarts, then fresh starts) so the stream is deterministic.
    restart = rng.random(n_timestamps) < restart_probability
    restart[0] = True
    fresh_starts = rng.integers(0, n_timestamps, size=n_timestamps)
    positions = np.arange(n_timestamps)
    block_start = np.maximum.accumulate(np.where(restart, positions, -1))
    within_block_offset = positions - block_start
    anchors = fresh_starts[block_start]
    return (anchors + within_block_offset) % n_timestamps


def draw_indices(spec: SamplerSpec, n_timestamps: int, rng: np.random.Generator) -> np.ndarray:
    """Dispatch to the resampler named by ``spec`` and return a length-``n`` index array."""
    if spec.kind is SamplerKind.MOVING_BLOCK:
        return moving_block_indices(n_timestamps, spec.block_length, rng)
    if spec.kind is SamplerKind.STATIONARY:
        return stationary_indices(n_timestamps, spec.block_length, rng)
    raise ValueError(f"Unknown sampler kind: {spec.kind!r}")  # pragma: no cover - exhaustive enum
