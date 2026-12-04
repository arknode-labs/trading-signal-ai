"""
Sweep configuration for parameter sweeps over ArkQuant pipelines.

Supports grid (cartesian product) and list (zip) modes, post-hoc
threshold/sizing sweeps on pre-computed trades, and full pipeline re-runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class SweepAxis(BaseModel):
    """Single parameter axis for a sweep."""

    parameter: str = Field(
        ...,
        description="Dot-path parameter to sweep (e.g. 'retraining.threshold', 'portfolio.leverage')",
    )
    values: list[float | int | str] | None = Field(None, description="Explicit values to sweep")
    start: float | None = Field(None, description="Range start (alternative to values)")
    stop: float | None = Field(None, description="Range stop (inclusive)")
    step: float | None = Field(None, description="Range step size")

    def resolve_values(self) -> list[float | int | str]:
        """Return the list of values to sweep, resolving range if needed."""
        if self.values is not None:
            return self.values
        if self.start is not None and self.stop is not None and self.step is not None:
            import numpy as np

            return [round(v, 10) for v in np.arange(self.start, self.stop + self.step / 2, self.step).tolist()]
        raise ValueError(f"SweepAxis '{self.parameter}' must have either 'values' or 'start/stop/step'")


class SweepConfig(BaseModel):
    """Configuration for parameter sweeps.

    Load from YAML via ``SweepConfig.from_yaml(path)``.

    Example YAML::

        base: configs/research/walkforward_momentum.yaml
        experiment_name: threshold_sweep

        sweep:
          axes:
            - parameter: retraining.threshold
              values: [0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20]
          mode: grid
          parallel: 4
          metric: Sharpe
    """

    base: str = Field(..., description="Path to base ArkQuantConfig YAML")
    experiment_name: str = Field("sweep", description="Experiment name for outputs")
    axes: list[SweepAxis] = Field(..., description="Parameters to sweep")
    mode: Literal["grid", "list"] = Field(
        "grid",
        description="'grid' = cartesian product of all axes, 'list' = zip axes together",
    )
    parallel: int = Field(1, description="Max concurrent pipeline runs")
    metric: str = Field("Sharpe", description="Primary metric for ranking results")
    output_dir: str | None = Field(None, description="Output directory (default: outputs/sweep_{experiment_name})")

    # Post-hoc mode: load pre-computed trades and sweep locally
    post_hoc: bool = Field(
        False,
        description="If True, load trades from trades_path and sweep parameters locally without re-running pipeline",
    )
    trades_path: str | None = Field(None, description="Path to pre-computed trades CSV (required if post_hoc=True)")

    @classmethod
    def from_yaml(cls, path: str | Path) -> SweepConfig:
        """Load sweep configuration from a YAML file."""
        import yaml

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Sweep config not found: {path}")

        with open(path) as f:
            raw = yaml.safe_load(f)

        # Support nested 'sweep' key or flat structure
        if "sweep" in raw:
            sweep_data = raw.pop("sweep")
            raw.update(sweep_data)

        return cls(**raw)

    def generate_combinations(self) -> list[dict[str, Any]]:
        """Generate all parameter combinations based on mode.

        Returns list of dicts mapping parameter dot-paths to values.
        """
        resolved = [(axis.parameter, axis.resolve_values()) for axis in self.axes]

        if self.mode == "list":
            lengths = [len(vals) for _, vals in resolved]
            if len(set(lengths)) > 1:
                raise ValueError(f"List mode requires all axes to have same length, got {lengths}")
            return [{param: vals[i] for param, vals in resolved} for i in range(lengths[0])]

        # Grid mode: cartesian product
        import itertools

        params = [param for param, _ in resolved]
        value_lists = [vals for _, vals in resolved]
        return [dict(zip(params, combo)) for combo in itertools.product(*value_lists)]
