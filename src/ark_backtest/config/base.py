"""
ArkBacktest Configuration Module
Defines Pydantic models for strict backtest configuration validation.

Mirrors the pattern from src/ark_train/config/base.py — nested BaseModel
composition with Field descriptions and validators.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator


class _StrictBase(BaseModel):
    """Private base applying ``extra='forbid'`` to every ark_backtest config
    model. Same rationale as ``ark_quant.config.base._StrictBase``: a typo'd
    YAML key (``barier_width``) should fail at load, not silently change
    results. See issue #159.
    """

    model_config = ConfigDict(extra="forbid")


class BacktestDataConfig(_StrictBase):
    """Configuration for backtest data loading."""

    source_type: Literal["parquet"] = Field("parquet", description="Data source type")
    source_dir: Path = Field(..., description="Directory containing raw parquet files")
    timeframe: str = Field("1h", description="OHLCV timeframe (e.g., '1h', '15m')")
    tickers: str | list[str] = Field("ALL", description="List of tickers or 'ALL'")
    start_date: str | None = Field(None, description="Start date filter (YYYY-MM-DD)")
    end_date: str | None = Field(None, description="End date filter (YYYY-MM-DD)")
    sub_bar_timeframe: str | None = Field(
        None, description="Sub-bar timeframe to load (e.g. '15m') for intra-bar barrier checks"
    )
    context_ticker: str = Field("BTCUSDT", description="Context ticker for regime data")

    @field_validator("source_dir")
    @classmethod
    def validate_source_dir(cls, v):
        if not v.exists():
            raise ValueError(f"Data source directory does not exist: {v}")
        return v


class WalkForwardConfig(_StrictBase):
    """Configuration for walk-forward validation."""

    mode: Literal["single_split", "expanding", "rolling"] = Field("single_split", description="Walk-forward mode")
    train_ratio: float = Field(0.7, description="Train/test split ratio (single_split mode)")
    n_splits: int = Field(5, description="Number of folds (expanding/rolling modes)")
    min_train_bars: int = Field(500, description="Minimum training bars per fold")
    gap_bars: int = Field(5, description="Embargo gap between train and test to prevent leakage")

    @field_validator("train_ratio")
    @classmethod
    def validate_train_ratio(cls, v):
        if not 0.1 <= v <= 0.95:
            raise ValueError(f"train_ratio must be between 0.1 and 0.95, got {v}")
        return v

    @field_validator("n_splits")
    @classmethod
    def validate_n_splits(cls, v):
        if v < 2:
            raise ValueError(f"n_splits must be >= 2, got {v}")
        return v


class SimulationConfig(_StrictBase):
    """Configuration for trade simulation."""

    exit_strategy: Literal["D_fixed_exit"] = "D_fixed_exit"
    exit_bars: int = Field(5, description="Fixed exit after N bars (D_fixed_exit only)")
    entry_threshold: float = Field(0.0, ge=0, description="Minimum absolute lagged return for entry")
    fees_pct: float = Field(0.06, description="Round-trip fees percentage (0.06 = 0.06%)")
    stop_loss_pct: float = Field(-2.0, description="Stop-loss percentage")
    take_profit_pct: float | None = Field(None, description="Take-profit percentage (None=disabled)")
    barrier_width: float = Field(1.0, description="Volatility multiplier for SL/TP barriers (E_triple_barrier only)")
    max_horizon_bars: int = Field(24, description="Vertical barrier timeout in bars (E_triple_barrier only)")
    volatility_window: int = Field(24, description="Rolling volatility window for barrier calc (E_triple_barrier only)")
    sub_bar_timeframe: str | None = Field(
        None, description="Sub-bar timeframe for intra-bar barrier checking (e.g. '15m')"
    )
    entry_price_mode: Literal["close", "next_open"] = Field(
        "next_open", description="Entry price: 'close' (signal bar) or 'next_open' (realistic execution)"
    )
    regime_filter_enabled: bool = Field(False, description="Enable BTC regime filter")
    regime_rally_threshold: float = Field(3.0, description="Block SHORTs when BTC > this %")
    regime_selloff_threshold: float = Field(-3.0, description="Block LONGs when BTC < this %")
    direction_filter: Literal["both", "long_only", "short_only"] = Field(
        "long_only", description="Direction filter for entries"
    )
    # Phase 2: Backtest realism (funding costs + slippage)
    include_funding_costs: Literal[False] = False
    slippage_model: Literal["fixed_bps", "none"] = Field(
        "none", description="Slippage model: 'hl_impact' (impact prices), 'fixed_bps', or 'none'"
    )
    fixed_slippage_bps: float = Field(
        5.0,
        description="Fixed slippage in basis points (used when slippage_model='fixed_bps' or as hl_impact fallback)",
    )


class ApproachComparisonConfig(_StrictBase):
    """Configuration for approach comparison (V2 multi-approach backtests)."""

    enabled: bool = Field(False, description="Enable multi-approach comparison")
    thresholds: list[float] = Field(
        default_factory=lambda: [0.50, 0.55, 0.60],
        description="PoP thresholds to evaluate",
    )
    approaches: dict[str, str | None] = Field(
        default_factory=dict,
        description="Mapping of approach name to PoP column (None=no filter baseline)",
    )


class PortfolioConfig(_StrictBase):
    """Configuration for portfolio-level backtesting (VectorBT wrapper)."""

    initial_capital: float = Field(500.0, description="Starting capital in USD")
    position_size_usd: float = Field(50.0, description="Fixed USD per position")
    leverage: float = Field(2.0, description="Leverage multiplier")
    max_concurrent_positions: int = Field(5, description="Maximum concurrent open positions")
    slippage: float = Field(0.001, description="Slippage fraction (0.001 = 0.1%)")
    reinvest_profits: bool = Field(True, description="Reinvest profits into new positions")


class ModelConfig(_StrictBase):
    """Settings for the public lagged momentum adapter."""

    model_type: Literal["lagged_momentum"] = "lagged_momentum"
    model_dir: Path = Path(".")
    lookback_bars: int = Field(default=8, gt=0)


class ReportConfig(_StrictBase):
    """Configuration for report generation."""

    output_dir: Path = Field(Path("results/backtests"), description="Directory for output reports")
    formats: list[Literal["json", "markdown"]] = Field(
        default_factory=lambda: ["json", "markdown"],
        description="Output report formats",
    )
    include_statistical_significance: bool = Field(True, description="Include Deflated Sharpe Ratio analysis")
    num_trials: int = Field(10, description="Number of strategy variations tried (for DSR correction)")


class MonteCarloConfig(_StrictBase):
    """Configuration for the fold-aware Monte Carlo risk envelope (issue #447).

    Wires the shared Monte Carlo core (``src/monte_carlo``, issue #445) into
    ArkBacktest OOS reports over the dense fold-labeled daily MTM series (#446).
    ``seed`` is part of the run identity that hash-derives every bootstrap seed,
    so it is captured in the config hash and any change forces a fresh, auditable
    stream. The stationary bootstrap is drawn **within** each walk-forward fold so
    no block crosses a fold or sealed-holdout boundary; ``pooled_folds`` is the
    explicit opt-in that relaxes that guard.
    """

    enabled: bool = Field(False, description="Emit the Monte Carlo risk envelope section and artifacts")
    n_replicates: int = Field(10_000, description="Bootstrap replicate paths per block length")
    sampler: Literal["stationary", "moving_block"] = Field(
        "stationary", description="Block-bootstrap sampler; stationary is the preregistered default"
    )
    block_lengths: list[int] = Field(
        default_factory=lambda: [3, 7, 14, 30],
        description="Pinned mean-block-length sensitivity grid (days)",
    )
    primary_block_length: int = Field(7, validate_default=True, description="Preregistered primary view; must appear in block_lengths")
    seed: int = Field(20260722, description="Master seed folded into the bootstrap run identity / config hash")
    mddar_quantiles: list[float] = Field(
        default_factory=lambda: [0.90, 0.95, 0.99],
        description="Max-drawdown-at-risk (MDDaR) upper-tail quantiles",
    )
    terminal_quantiles: list[float] = Field(
        default_factory=lambda: [0.05, 0.50, 0.95],
        description="Terminal NAV / return and Sharpe reporting quantiles",
    )
    periods_per_year: float = Field(
        365.0, description="Annualization factor for the daily MTM Sharpe cross-check (calendar-daily path)"
    )
    min_oos_days: int = Field(
        60, description="Minimum dense OOS days below which drawdown quantiles are reported 'unavailable'"
    )
    pooled_folds: bool = Field(
        False, description="Opt in to pooled cross-fold sampling (blocks may cross fold boundaries)"
    )
    max_workers: int | None = Field(
        None, description="Process pool size for the bootstrap; output is byte-identical to serial"
    )
    emit_debug_npz: bool = Field(
        False, description="Also write the optional full path matrices to monte_carlo_debug.npz"
    )

    @field_validator("n_replicates")
    @classmethod
    def validate_n_replicates(cls, v):
        if v < 100:
            raise ValueError(f"n_replicates must be >= 100 for meaningful quantiles, got {v}")
        return v

    @field_validator("block_lengths")
    @classmethod
    def validate_block_lengths(cls, v):
        if not v:
            raise ValueError("block_lengths must list at least one mean block length")
        if any(b < 1 for b in v):
            raise ValueError(f"block_lengths must be >= 1, got {v}")
        if len(set(v)) != len(v):
            raise ValueError(f"block_lengths must be unique, got {v}")
        return v

    @field_validator("primary_block_length")
    @classmethod
    def validate_primary_block_length(cls, v, info: ValidationInfo):
        grid = info.data.get("block_lengths")
        if grid is not None and v not in grid:
            raise ValueError(f"primary_block_length={v} must appear in block_lengths={grid}")
        return v

    @field_validator("mddar_quantiles", "terminal_quantiles")
    @classmethod
    def validate_quantiles(cls, v):
        if not v:
            raise ValueError("quantile list must not be empty")
        if any(not 0.0 < q < 1.0 for q in v):
            raise ValueError(f"quantiles must lie strictly in (0, 1), got {v}")
        return v

    @field_validator("min_oos_days")
    @classmethod
    def validate_min_oos_days(cls, v):
        if v < 2:
            raise ValueError(f"min_oos_days must be >= 2, got {v}")
        return v


class AnalysisConfig(_StrictBase):
    """Post-backtest analysis layers computed beside the observed results."""

    monte_carlo: MonteCarloConfig = Field(default_factory=MonteCarloConfig)


class ArkBacktestConfig(_StrictBase):
    """Root configuration for ArkBacktest.

    Composes all sub-configs into a single validated configuration object.
    Can be instantiated from a YAML file via ``ArkBacktestConfig.from_yaml()``.
    """

    project_name: str = Field(..., description="Project name for logging")
    experiment_name: str = Field(..., description="Experiment name for reports")
    data: BacktestDataConfig
    walk_forward: WalkForwardConfig = Field(default_factory=WalkForwardConfig)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    comparison: ApproachComparisonConfig = Field(default_factory=ApproachComparisonConfig)
    portfolio: PortfolioConfig | None = Field(
        None, description="Portfolio sizing for the risk report"
    )
    model: ModelConfig
    report: ReportConfig = Field(default_factory=ReportConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    seed: int = Field(42, description="Random seed")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ArkBacktestConfig":
        """Load configuration from a YAML file.

        Args:
            path: Path to YAML config file.

        Returns:
            Validated ArkBacktestConfig instance.
        """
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
