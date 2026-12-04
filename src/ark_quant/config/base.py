"""
ArkQuant Configuration Module

Pydantic models for YAML-driven walk-forward experiments.
Follows the same patterns as ark_backtest/config/base.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator


class _StrictBase(BaseModel):
    """Reject unknown YAML keys."""

    model_config = ConfigDict(extra="forbid")


class DataGenConfig(_StrictBase):
    """Settings for generating candidates from OHLCV bars."""

    strategy_name: Literal["lagged_momentum"] = Field(..., description="Strategy name (e.g. 'lagged_momentum')")
    tickers: str | list[str] = Field("ALL", description="Tickers list or 'ALL'")
    timeframe: str = Field("1h", description="OHLCV bar timeframe (e.g. '5m', '15m', '1h', '4h', '1d')")
    entry_price_mode: Literal["close", "next_open"] = Field("next_open", description="Entry price mode")
    sub_bar_timeframe: str | None = Field(
        None,
        description="Sub-bar timeframe for barrier checking (None = auto-select from timeframe)",
    )
    horizon: int = Field(6, ge=1, description="Max hold horizon in bars")
    barrier_width: float = Field(1.0, description="Barrier width multiplier")
    volatility_window: int = Field(24, description="Volatility window for barrier calc")
    chandelier_atr_period: int = Field(22, description="Wilder ATR lookback for F_chandelier trailing stop")
    chandelier_atr_mult: float = Field(3.0, description="ATR multiple for the F_chandelier trailing stop")
    fees_pct: float = Field(0.1, ge=0, description="Round-trip fees percentage")
    sim_strategy: Literal[
        "A_symmetric",
        "B_separate",
        "C_sl_only",
        "D_fixed_exit",
        "E_triple_barrier",
        "F_chandelier",
        "G_rule_exit",
    ] = "D_fixed_exit"
    include_funding_costs: Literal[False] = False
    slippage_model: Literal["fixed_bps", "none"] = "none"
    fixed_slippage_bps: float = Field(default=0.0, ge=0)
    source_dir: Path | None = None
    start_date: str | None = None
    end_date: str | None = Field(None, description="Inclusive last UTC date of OHLCV input")
    strategy_params: dict = Field(default_factory=dict)


class RetrainingConfig(_StrictBase):
    """Configuration for per-fold model retraining."""

    mode: Literal["per_direction", "unified"] = Field("per_direction", description="Training mode")
    use_regressor: bool = Field(False, description="Use XGBRegressor instead of XGBClassifier")
    threshold: float | None = Field(None, validate_default=True, description="Filter threshold (default: 0.05 regressor, 0.50 classifier)")
    threshold_mode: Literal["absolute", "trailing_quantile"] = Field(
        "absolute",
        description=(
            "Trade selection: 'absolute' (prof_prob >= threshold) or 'trailing_quantile' "
            "(prof_prob >= quantile of same-direction predictions over the prior window — causal)"
        ),
    )
    quantile_window_days: int = Field(30, description="Trailing window in days for trailing_quantile mode")
    quantile: float = Field(0.90, description="Quantile gate in trailing_quantile mode (0-1)")
    quantile_min_history: int = Field(
        50, description="Min trailing predictions before the trailing_quantile gate opens"
    )
    half_life_days: int | None = Field(None, description="Decay half-life in days (None = uniform weighting)")
    gpu: bool = Field(False, description="Use GPU for XGBoost")
    nthread: int | None = Field(None, description="Max threads per model (None = all cores)")
    save_fold_models: str | None = Field(None, description="Save trained fold models to this directory")

    @field_validator("threshold")
    @classmethod
    def resolve_threshold(cls, v, info: ValidationInfo):
        if v is None:
            return 0.05 if info.data.get("use_regressor") else 0.50
        return v


class ModelConfig(_StrictBase):
    """Top-level switch for the ML head.

    enabled=True (default) → standard walk-forward XGBoost retraining (unchanged).
    enabled=False          → raw-signal mode: NO model is trained. The mechanical
                             strategy's raw rule signals are evaluated per period
                             with triple-barrier exit + portfolio + HL costs. In
                             this mode `retraining.*` are
                             ignored (warned, not enforced).
    """

    enabled: bool = Field(True, description="Train an XGBoost head (True) or evaluate raw rule signals (False)")


class FoldConfig(_StrictBase):
    """Configuration for walk-forward fold periods.

    Leakage hardening (issue #229). By DEFAULT the training window is now purged
    on each label's END time (``exit_time`` / the sim-strategy horizon), so a
    training label that resolves inside the test window is excluded — the old
    ``entry_time < test_start`` mask let such labels leak. Two escape hatches keep
    the pre-#229 (unsafe) behavior, and both are explicit + loud:

    * ``legacy_no_purge=True``  -> revert to the ``entry_time < test_start`` mask
      (logs a DEPRECATION warning each run).
    * ``allow_fold_skip=True``  -> a fold below ``min_train_trades`` /
      ``min_test_trades`` is skipped (old behavior) instead of raising a
      run-level error that names the starved fold.

    A config that says nothing about these fields gets the NEW SAFE behavior
    (label-end purge, hard-fail on starved folds).
    """

    mode: Literal["yearly", "monthly"] = Field("yearly", description="Fold splitting mode")
    years: list[int] = Field(
        default_factory=lambda: [2023, 2024, 2025],
        description="Test years for yearly mode",
    )
    months: list[str] | None = Field(None, description="YYYY-MM strings for monthly mode (overrides years)")
    min_train_trades: int = Field(100, description="Minimum training trades per fold")
    min_test_trades: int = Field(10, description="Minimum test trades per fold")
    purge_bars: int = Field(
        0,
        ge=0,
        description=(
            "Extra bars of conservative padding added to each training label's END time "
            "before comparing against the (embargoed) test-window start. 0 (default) = purge "
            "on the raw label-end only. Bar duration is derived from ``data.timeframe``."
        ),
    )
    embargo_bars: int = Field(
        0,
        ge=0,
        description=(
            "Gap (in bars) enforced BEFORE the test window: a training label must end before "
            "``test_start - embargo_bars * bar``. 0 (default) = no embargo gap. Bar duration is "
            "derived from ``data.timeframe``."
        ),
    )
    legacy_no_purge: bool = Field(
        False,
        description=(
            "ESCAPE HATCH (DEPRECATED): revert to the pre-#229 leaky training mask "
            "``entry_time < test_start`` (no purge, no embargo). Logs a deprecation warning. "
            "The ONLY way to reproduce pre-#229 numbers; do not use for new research."
        ),
    )
    allow_fold_skip: bool = Field(
        False,
        description=(
            "ESCAPE HATCH: when True, a fold below min_train_trades/min_test_trades is skipped "
            "(pre-#229 behavior) instead of raising a run-level error. Default False so starved "
            "folds fail loudly and never silently vanish from the aggregates."
        ),
    )
    sealed_holdout: bool = Field(
        False,
        description=(
            "When True, the FINAL fold is flagged as a sealed holdout "
            "(``is_sealed_holdout=True`` on that period + in the fold outputs) so it can be "
            "excluded from any selection/tuning and inspected only once. Default False = no "
            "fold is sealed."
        ),
    )










class DrawdownOverlayConfig(_StrictBase):
    """Drawdown-modulation + restart overlay (RC-2026-009, arXiv:2303.02613).

    A path-dependent equity-curve-feedback overlay on portfolio sizing: per bar,
    exposure is scaled by a modulator M(d) of the running drawdown d=1-equity/peak,
    shrinking toward 0 as d approaches d_max (a soft drawdown cap). OFF by default
    (enabled=False) so existing arms are byte-for-byte unchanged. Operator freezes
    the params in the arm prereg (none are auto-tuned in this implementation).
    """

    enabled: bool = Field(False, description="Apply the drawdown-modulation overlay")
    d_max: float = Field(0.20, description="Max-drawdown cap; exposure -> 0 as d -> d_max")
    gamma: float = Field(1.0, description="Exposure gain on the modulator (frozen constant, not MC-optimized)")
    modulator: Literal["linear", "paper"] = Field(
        "linear",
        description=(
            "Modulator shape. 'linear' = normalized (d_max-d)/d_max (=1 at d=0, fair for a "
            "frozen gamma). 'paper' = raw gamma*(d_max-d)/(1-d) per arXiv:2303.02613 Eq.1 "
            "(=gamma*d_max at d=0; under-sizes unless gamma is calibrated)."
        ),
    )
    restart: bool = Field(True, description="Enable the peak-reset restart when d+epsilon>d_max")
    epsilon: float = Field(0.02, description="Restart trigger band below d_max (paper default d_max/10)")
    restart_gain_decay: float = Field(
        1.0,
        description=(
            "Per-restart re-engagement gain multiplier (paper's progressive caution). "
            "1.0 = no forgetting (each restart re-engages at full gain). <1.0 throttles "
            "successive restarts; a discrete port of the paper's alpha*e^(-k0/N)."
        ),
    )


class PortfolioSimConfig(_StrictBase):
    """Configuration for portfolio-level simulation."""

    enabled: bool = Field(False, description="Run portfolio simulation")
    max_positions: int = Field(10, description="Max concurrent positions")
    position_size_pct: float = Field(0.05, description="Position size as fraction of equity")
    initial_capital: float = Field(10000.0, description="Starting capital USD")
    leverage: float = Field(1.0, description="Leverage multiplier")
    priority_col: str = Field("prof_prob", description="Column for priority sorting when capacity-constrained")
    drawdown_overlay: DrawdownOverlayConfig = Field(default_factory=DrawdownOverlayConfig)


class ReportingConfig(_StrictBase):
    """Configuration for output and reporting."""

    output_dir: str | None = Field(None, description="Custom output directory (default: outputs/walkforward)")
    formats: list[Literal["csv", "json", "markdown"]] = Field(
        default_factory=lambda: ["csv"],
        description="Output formats",
    )
    run_label: str | None = Field(
        None,
        description=(
            "Optional run identifier embedded in output filenames "
            "(e.g. 'synthetic'). When set, replaces the default '_h{h}' "
            "suffix so concurrent arms of the same (strategy, tf, h) don't "
            "overwrite each other's trades.csv."
        ),
    )


class ArkQuantConfig(_StrictBase):
    """Root configuration for ArkQuant experiments.

    Composes all sub-configs into a single validated object.
    Load from YAML via ``ArkQuantConfig.from_yaml(path)``.
    """

    experiment_name: str = Field("walkforward", description="Experiment name for logging")
    engine: Literal["legacy", "canonical"] = Field(
        "canonical", description="Canonical exit-time or legacy entry-time portfolio metrics",
    )
    model: ModelConfig = Field(default_factory=ModelConfig)
    data: DataGenConfig
    retraining: RetrainingConfig = Field(default_factory=RetrainingConfig)
    folds: FoldConfig = Field(default_factory=FoldConfig)
    portfolio: PortfolioSimConfig = Field(default_factory=PortfolioSimConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)
    seed: int = Field(42, description="Random seed")

    @classmethod
    def from_yaml(cls, path: str | Path) -> ArkQuantConfig:
        """Load configuration from a YAML file."""
        import yaml

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path) as f:
            raw = yaml.safe_load(f)

        return cls(**raw)

    def to_dict(self) -> dict:
        """Serialize config to a JSON-compatible dict."""
        return self.model_dump(mode="json")
