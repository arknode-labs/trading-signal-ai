from __future__ import annotations

from typing import TypedDict

from src.ark_quant.config.base import DataGenConfig


class EvaluatorConfig(TypedDict):
    use_position_simulator: bool
    sim_strategy: str
    barrier_width: float
    volatility_window: int
    chandelier_atr_period: int
    chandelier_atr_mult: float
    fees_pct: float
    max_hold_bars: int
    timeframe: str
    entry_price_mode: str
    include_funding_costs: bool
    slippage_model: str
    fixed_slippage_bps: float


def build_evaluator_config(config: DataGenConfig) -> EvaluatorConfig:
    return {
        "use_position_simulator": True,
        "sim_strategy": config.sim_strategy,
        "barrier_width": config.barrier_width,
        "volatility_window": config.volatility_window,
        "chandelier_atr_period": config.chandelier_atr_period,
        "chandelier_atr_mult": config.chandelier_atr_mult,
        "fees_pct": config.fees_pct,
        "max_hold_bars": config.horizon,
        "timeframe": config.timeframe,
        "entry_price_mode": config.entry_price_mode,
        "include_funding_costs": config.include_funding_costs,
        "slippage_model": config.slippage_model,
        "fixed_slippage_bps": config.fixed_slippage_bps,
    }
