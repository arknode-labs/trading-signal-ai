"""
ArkTrain Configuration Module
Defines Pydantic models for strict configuration validation.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

class DataSourceConfig(BaseModel):
    """Configuration for local OHLCV Parquet files."""

    source_dir: Path
    source_type: Literal["parquet"] = "parquet"
    timeframe: str = "1h"
    tickers: str | list[str] = "ALL"
    start_date: str | None = None
    end_date: str | None = None

    @model_validator(mode="after")
    def validate_data_source(self):
        if not self.source_dir.is_dir():
            raise ValueError(f"Data source directory does not exist: {self.source_dir}")
        return self


class FeatureConfig(BaseModel):
    """Configuration for feature engineering."""

    preserve_warmup_rows: bool = Field(
        False,
        description="Keep leading indicator-NaN rows so raw strategies own their signal warm-up",
    )
    use_frac_diff: bool = Field(True, description="Apply fractional differentiation")
    frac_diff_d: float = Field(0.4, description="Differencing value for frac diff")
    use_cyclical_time: bool = Field(True, description="Add sin/cos time features")
    strategy_signals: bool = Field(True, description="Add strategy signals (e.g., RSI, MACD)")
    normalize: bool = Field(True, description="Apply standard scaling or group normalization")
    hl_feature_tier: Literal["none", "tier1", "tier2", "all"] = Field(
        "none", description="HL feature tier: 'none', 'tier1', 'tier2', 'all'"
    )


class LabelConfig(BaseModel):
    """Configuration for target generation."""

    method: str = Field("triple_barrier", description="Labeling method: 'triple_barrier', 'fixed_horizon'")
    horizon: int = Field(24, description="Prediction horizon in bars (must match max_horizon_bars in production)")
    volatility_window: int = Field(24, description="Window for volatility calculation (Triple Barrier)")
    barrier_width: float = Field(1.0, description="Multiplier for volatility barrier")
    profitable_threshold: float = Field(
        0.05, description="Min PnL% for MetaLabel profitability (covers RT fees + buffer)"
    )


class TrainingConfig(BaseModel):
    """Configuration for the training loop."""

    batch_size: int = Field(64, description="Batch size per device")
    max_epochs: int = Field(30, description="Maximum number of epochs")
    learning_rate: float = Field(0.03, description="Learning rate")
    num_workers: int = Field(4, description="Number of dataloader workers")
    accelerator: str = Field("auto", description="Device accelerator (gpu, cpu, auto)")
    devices: int | str | list[int] = Field("auto", description="Number of devices or 'auto'")


class XGBoostConfig(BaseModel):
    """Configuration for XGBoost models."""

    n_estimators: int = Field(200, description="Number of boosting rounds")
    max_depth: int = Field(4, description="Maximum tree depth")
    learning_rate: float = Field(0.03, description="Learning rate")
    subsample: float = Field(0.7, description="Subsample ratio of training instances")
    colsample_bytree: float = Field(0.7, description="Subsample ratio of columns")
    min_child_weight: int = Field(5, description="Minimum sum of instance weight in a child")
    objective: str = Field("binary:logistic", description="Learning objective")
    eval_metric: str = Field("auc", description="Evaluation metric")
    tree_method: str = Field("hist", description="Tree construction algorithm")
    device: str = Field("cpu", description="Device to run on (cpu, cuda)")
    scale_pos_weight: float | None = Field(None, description="Balance positive weights")


class ArkTrainConfig(BaseModel):
    """Root configuration for ArkTrain."""

    project_name: str = Field(..., description="Project name for logging")
    experiment_name: str = Field(..., description="Experiment name for reports")
    data: DataSourceConfig
    features: FeatureConfig
    labels: LabelConfig
    training: TrainingConfig

    # Strategy & XGBoost Configuration (Phase 7)
    strategies: list[str] | None = Field(None, description="List of strategies to train (e.g. ['lagged_momentum'])")
    xgboost_direction: XGBoostConfig | None = Field(None, description="XGBoost params for direction model")
    xgboost_metalabel: XGBoostConfig | None = Field(None, description="XGBoost params for metalabel model")
    feature_sets: dict[str, list[str]] | None = Field(None, description="Custom feature sets for models")

    seed: int = Field(42, description="Random seed")
