"""Applied-cost provenance for trade generation (#502).

A Monte Carlo envelope states the fee, slippage, and funding conditioning of the book
it was built from. That claim has to come from the code that actually charges those
costs, because configuration is not a statement about the source book:
:class:`~src.backtesting.position_simulator.PositionSimulator` charges no funding at all
when no Hyperliquid accessor is attached, and silently degrades ``hl_impact`` slippage to
the fixed-bps fallback in the same situation. A run configured for funded, impact-priced
execution can therefore produce a book that incurred neither.

:func:`resolve_applied_costs` performs that degradation once, in the order the simulator
performs it. Trade generation declares its policy through this function before the first
trade (so a run that books nothing still has provenance) and records the simulator's own
resolution after the last one; both sides are computed by identical logic, so an
inequality between them is a real divergence rather than a formatting difference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

SlippageModel = Literal["hl_impact", "fixed_bps", "none"]


class AppliedCostsError(RuntimeError):
    """A book's realized charges contradict the cost policy claimed for it."""


class AppliedCostsDivergence(AppliedCostsError):
    """Trade generation applied costs that differ from its declared policy."""


@dataclass(frozen=True, slots=True)
class AppliedCosts:
    """The fee, funding, and slippage treatment a book of trades actually incurred.

    ``fixed_slippage_bps`` is the per-side charge for ``fixed_bps`` and the
    staleness fallback retained by ``hl_impact``. It is ``0.0`` whenever no
    slippage was charged -- the configured value is meaningless once the model
    is ``none``, and carrying it would imply a cost the book never paid.
    """

    fees_pct: float
    include_funding_costs: bool
    slippage_model: SlippageModel
    fixed_slippage_bps: float

    @classmethod
    def none(cls) -> AppliedCosts:
        """The record for a generator that charges nothing at all."""
        return cls(
            fees_pct=0.0,
            include_funding_costs=False,
            slippage_model="none",
            fixed_slippage_bps=0.0,
        )

    @classmethod
    def from_simulator_config(cls, config: Any) -> AppliedCosts:
        """Resolve what a :class:`SimulatorConfig` will actually charge."""
        return resolve_applied_costs(
            fees_pct=config.fees_pct,
            include_funding_costs=config.include_funding_costs,
            slippage_model=config.slippage_model,
            fixed_slippage_bps=config.fixed_slippage_bps,
            has_hl_accessor=config.hl_accessor is not None,
        )


def hl_accessor_required(*, include_funding_costs: bool, slippage_model: str) -> bool:
    """Whether trade-generation adapters attach an HL accessor for these settings.

    Callers that build the accessor and callers that predict the resolved policy
    before trade generation must agree, so both ask this rather than repeating
    the attachment condition.
    """
    return bool(include_funding_costs) or slippage_model != "none"


def resolve_applied_costs(
    *,
    fees_pct: float,
    include_funding_costs: bool,
    slippage_model: str,
    fixed_slippage_bps: float,
    has_hl_accessor: bool,
) -> AppliedCosts:
    """Reduce configured cost settings to the charges the simulator will really make.

    Mirrors ``PositionSimulator._close_position`` and ``PositionSimulator._compute_slippage``:
    fees are always charged, funding only when an accessor can price it, ``hl_impact``
    without an accessor becomes the flat per-side fallback, and anything the simulator
    does not recognize charges nothing.
    """
    funding = bool(include_funding_costs) and has_hl_accessor
    if slippage_model == "hl_impact" and has_hl_accessor:
        # Impact spreads price each side; fixed_slippage_bps remains the staleness fallback.
        resolved_model: SlippageModel = "hl_impact"
        resolved_bps = float(fixed_slippage_bps)
    elif slippage_model == "fixed_bps" or slippage_model == "hl_impact":
        resolved_model = "fixed_bps"
        resolved_bps = float(fixed_slippage_bps)
    else:
        resolved_model = "none"
        resolved_bps = 0.0
    return AppliedCosts(
        fees_pct=float(fees_pct),
        include_funding_costs=funding,
        slippage_model=resolved_model,
        fixed_slippage_bps=resolved_bps,
    )
