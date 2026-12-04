from src.strategies.base import StrategyBase
import pandas as pd


class LaggedMomentum(StrategyBase):
    name = "lagged_momentum"

    def generate_signals(self, bars, ticker):
        momentum = bars["close"].pct_change(self.params["lookback_bars"]).shift(1)
        selected = momentum > 0
        return pd.DataFrame({
            "timestamp": bars.index[selected],
            "ticker": ticker,
            "direction": "Long",
            "entry_price": bars.loc[selected, "close"],
            "confidence": 1.0,
        })

    def get_parameter_grid(self):
        return {}
