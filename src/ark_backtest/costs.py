"""Applied source-book cost provenance for ArkBacktest."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from src.backtesting.applied_costs import AppliedCosts


class MonteCarloCostAssumptions(BaseModel):
    """Validated source-book assumptions inherited by every simulated path.

    Built from an :class:`~src.backtesting.applied_costs.AppliedCosts` record produced by
    trade generation, never from configuration: the simulator degrades funding and
    impact-priced slippage when it cannot honor them, so a configured value is not a
    statement about the book an envelope was drawn from (#502).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    fees_pct: Annotated[FiniteFloat, Field(ge=0.0)]
    include_funding_costs: bool
    slippage_model: Literal["hl_impact", "fixed_bps", "none"]
    fixed_slippage_bps: Annotated[FiniteFloat, Field(ge=0.0)]

    @classmethod
    def from_applied_costs(cls, costs: AppliedCosts) -> MonteCarloCostAssumptions:
        return cls(
            fees_pct=costs.fees_pct,
            include_funding_costs=costs.include_funding_costs,
            slippage_model=costs.slippage_model,
            fixed_slippage_bps=costs.fixed_slippage_bps,
        )

    @classmethod
    def no_costs(cls) -> MonteCarloCostAssumptions:
        return cls(
            fees_pct=0.0,
            include_funding_costs=False,
            slippage_model="none",
            fixed_slippage_bps=0.0,
        )

    @property
    def funding_basis(self) -> str:
        return "funding included" if self.include_funding_costs else "pre-funding"

    @property
    def rendered_summary(self) -> str:
        return (
            f"fees_pct={self.fees_pct:g}%, "
            f"include_funding_costs={str(self.include_funding_costs).lower()} ({self.funding_basis}), "
            f"slippage_model={self.slippage_model}, fixed_slippage_bps={self.fixed_slippage_bps:g}"
        )
