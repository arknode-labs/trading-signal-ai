"""Deterministic seed derivation and per-replicate RNG streams.

The master seed is hash-derived from the run's identity and the algorithm version
so that the same (run identity, algorithm version) always reproduces the same
bootstrap, and a change in either forces a fresh, independent stream. Per-replicate
streams are spawned from that seed with :class:`numpy.random.SeedSequence`, whose
children are reproducible and *position-indexed* — replicate ``i`` gets the same
stream regardless of how, or in what order, the replicates are executed. That
order-independence is what makes serial and parallel runs byte-identical.
"""

from __future__ import annotations

import hashlib

import numpy as np

# 128 bits of entropy is plenty to seed independent PCG64 streams without collision.
_SEED_BYTES = 16


def derive_seed(run_identity: str, algorithm_version: str) -> int:
    """Return the master seed hash-derived from run identity and algorithm version.

    Uses BLAKE2b over a delimited, length-prefixed encoding so that distinct
    ``(run_identity, algorithm_version)`` pairs cannot collide by concatenation
    (e.g. ``("ab", "c")`` and ``("a", "bc")`` map to different digests).
    """
    hasher = hashlib.blake2b(digest_size=_SEED_BYTES)
    for part in (run_identity, algorithm_version):
        encoded = part.encode("utf-8")
        hasher.update(len(encoded).to_bytes(8, "big"))
        hasher.update(encoded)
    return int.from_bytes(hasher.digest(), "big")


def replicate_seed_sequences(seed: int, n_replicates: int) -> list[np.random.SeedSequence]:
    """Spawn ``n_replicates`` independent, reproducible child seed sequences.

    Child ``i`` is deterministic in ``(seed, i)`` and independent of execution
    order, so a worker that computes replicate ``i`` produces the same draws
    whether it runs first, last, in-process, or in a subprocess.
    """
    if n_replicates < 1:
        raise ValueError("Replicate count must be positive.")
    return np.random.SeedSequence(seed).spawn(n_replicates)
