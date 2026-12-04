"""Research promotion-gate package.

The package root exports the reusable R0-R4 statistical gates from the
exit/overfitting playbook §B:
  - DSR  (B1) Deflated Sharpe Ratio        -- Bailey & Lopez de Prado 2014, SSRN 2460551
  - PBO  (B2) Prob. of Backtest Overfitting -- CSCV, SSRN 2326253
  - MRP  (B5) Minimum Regime Performance    -- Alexander & Fabozzi 2026, arXiv:2604.08356

These complement the existing gates (Calmar>=1.0, cross-seed CoV<=50%, val_ic>=0.03,
end-date sweep, and src/deployment/recent_regime_gate.py). Each gate returns a
GateVerdict(passed, reason, metrics) so a grading coordinator can treat them uniformly.

Monte Carlo acceptance gates live in :mod:`src.research_grading.mc_acceptance` and
must be imported from that module directly. They are intentionally not re-exported
here, so importing the DSR/PBO/MRP surface does not load the Monte Carlo core.
"""

from src.research_grading.deflation_gates import (
    GateVerdict,
    cscv_pbo,
    deflated_sr_star,
    evaluate_dsr,
    evaluate_mrp,
    evaluate_pbo,
    psr,
)

__all__ = [
    "GateVerdict",
    "cscv_pbo",
    "deflated_sr_star",
    "evaluate_dsr",
    "evaluate_mrp",
    "evaluate_pbo",
    "psr",
]
