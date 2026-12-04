"""Run the public momentum rule on a held-out OHLCV slice."""

from pathlib import Path

import pandas as pd

from src.ark_quant.config.base import DataGenConfig
from src.ark_quant.pipeline.candidate_source import momentum_candidates

from .base import ModelAdapter


class MomentumAdapter(ModelAdapter):
    def load_models(self, model_dir: Path) -> None:
        self.establish_cost_policy()

    def establish_cost_policy(self) -> None:
        self._record_applied_costs(self._planned_applied_costs())

    def generate_trades(self, ohlcv_df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        simulation = self.config.simulation
        candidates = momentum_candidates(ohlcv_df, ticker, DataGenConfig(
            strategy_name="lagged_momentum",
            strategy_params={
                "lookback_bars": self.config.model.lookback_bars,
                "entry_threshold": simulation.entry_threshold,
                "direction": "long_cash" if simulation.direction_filter == "long_only" else "long_short",
            },
            horizon=simulation.exit_bars,
            sim_strategy=simulation.exit_strategy,
            entry_price_mode=simulation.entry_price_mode,
            sub_bar_timeframe=simulation.sub_bar_timeframe,
            fees_pct=simulation.fees_pct,
            slippage_model=simulation.slippage_model,
            fixed_slippage_bps=simulation.fixed_slippage_bps,
        ))
        if simulation.direction_filter == "short_only":
            candidates = candidates[candidates["direction"].eq("Short")].copy()
        candidates["entry_bar_idx"] = ohlcv_df.index.get_indexer(candidates["entry_time"])
        candidates["exit_bar_idx"] = ohlcv_df.index.get_indexer(candidates["exit_time"])
        candidates["hold_hours"] = (candidates["exit_time"] - candidates["entry_time"]).dt.total_seconds() / 3600
        return candidates

    def get_pop_columns(self) -> dict[str, str | None]:
        return {"baseline": None}
