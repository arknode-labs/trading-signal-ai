"""Shared Monte Carlo core — a typed, deterministic block-bootstrap engine.

Framework-agnostic (pure NumPy/stdlib, no ArkBacktest or sandbox imports) so the
adapters, #447 (ArkBacktest) and #448 (sandbox), never grow separate bootstrap
implementations. Exposes the stationary and moving-block samplers, the
cross-sectional gather, a typed dense returns panel / bootstrap result, and a
byte-identical serial/parallel engine.

See ``src/monte_carlo/README.md`` for the design and the determinism contract.
"""

from src.monte_carlo.engine import Statistic, run_bootstrap
from src.monte_carlo.gather import gather_grouped, group_rows_by_date
from src.monte_carlo.samplers import (
    MOVING_BLOCK_ALGORITHM,
    STATIONARY_ALGORITHM,
    SamplerKind,
    SamplerSpec,
    draw_indices,
    moving_block_indices,
    stationary_indices,
)
from src.monte_carlo.seeding import derive_seed, replicate_seed_sequences
from src.monte_carlo.statistics import (
    DRAWDOWN_STATISTIC_NAMES,
    drawdown_statistics,
    equal_weight_returns,
    max_drawdown,
    terminal_return,
)
from src.monte_carlo.types import CORE_ALGORITHM_VERSION, BootstrapResult, ReturnsPanel

__all__ = [
    "CORE_ALGORITHM_VERSION",
    "DRAWDOWN_STATISTIC_NAMES",
    "MOVING_BLOCK_ALGORITHM",
    "STATIONARY_ALGORITHM",
    "BootstrapResult",
    "ReturnsPanel",
    "SamplerKind",
    "SamplerSpec",
    "Statistic",
    "derive_seed",
    "draw_indices",
    "drawdown_statistics",
    "equal_weight_returns",
    "gather_grouped",
    "group_rows_by_date",
    "max_drawdown",
    "moving_block_indices",
    "replicate_seed_sequences",
    "run_bootstrap",
    "stationary_indices",
    "terminal_return",
]
