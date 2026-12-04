"""Fold-aware Monte Carlo risk reports for ArkBacktest (issue #447).

The #447 adapter: it wires the shared, framework-agnostic Monte Carlo core
(``src/monte_carlo``, #445) into ArkBacktest OOS reports over the dense
fold-labeled daily MTM series (#446). It never reimplements sampling -- it
consumes the core's stationary/moving-block samplers, seeding, and typed panel --
and adds only the ArkBacktest-specific fold-awareness, path-risk statistics, and
report artifacts.

See ``risk_report.py`` for the fold-aware composition and the determinism
contract, and ``artifacts.py`` for the immutable artifact set written beside the
existing backtest reports.
"""

from src.ark_backtest.costs import MonteCarloCostAssumptions
from src.ark_backtest.monte_carlo.artifacts import write_monte_carlo_artifacts
from src.ark_backtest.monte_carlo.risk_report import (
    ARK_BACKTEST_MC_VERSION,
    BlockLengthEnvelope,
    MonteCarloRiskReport,
    build_mc_risk_report,
)

__all__ = [
    "ARK_BACKTEST_MC_VERSION",
    "BlockLengthEnvelope",
    "MonteCarloCostAssumptions",
    "MonteCarloRiskReport",
    "build_mc_risk_report",
    "write_monte_carlo_artifacts",
]
