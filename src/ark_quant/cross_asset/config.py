"""Configuration and simulator bounds for the synthetic cross-asset example."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from src.ark_quant.cross_asset.strategy_params import LaggedMomentumParams

IMPLEMENTED_FILL_POLICIES = frozenset({"next_open"})
BARRIER_FILL_POLICIES = frozenset({"next_open_with_barriers"})
POLICY_MAX_GROSS_EXPOSURE = 1.0


class CrossAssetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: LaggedMomentumParams
    commission_bps_per_side: float = Field(ge=0)
    half_spread_bps: float = Field(ge=0)
    slippage_bps: float = Field(ge=0)
    max_instrument_weight: float = Field(gt=0, le=1)
    fill_policy: Literal["next_open"] = "next_open"

    @classmethod
    def from_yaml(cls, path: Path) -> "CrossAssetConfig":
        return cls.model_validate(yaml.safe_load(path.read_text()))
