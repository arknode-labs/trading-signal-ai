"""Unified strategy backtest and characteristic analysis."""

import logging

import numpy as np

from src.backtesting.applied_costs import AppliedCosts

logger = logging.getLogger(__name__)


class StrategyEvaluator:
    """Runs a strategy through backtest and characteristic analysis."""

    def __init__(self, strategy=None, config=None):
        self.strategy = strategy
        self.config = config or {}
        self._applied_costs = None

    @property
    def applied_costs(self):
        """What the last simulation on this evaluator charged, or ``None`` before one ran.

        The two simulation paths charge very different things -- the realistic path runs
        ``PositionSimulator`` with fees, funding, and slippage, while the default path
        subtracts nothing from the raw price move -- so a Monte Carlo envelope built on
        these trades has to read the applied record rather than the evaluator config (#502).
        """
        return self._applied_costs

    def planned_applied_costs(self) -> AppliedCosts:
        """The costs a simulation with this config would charge, before one has run.

        Lets a caller establish provenance ahead of trade generation, so a run that books
        no trades still declares its cost policy. Derived from the same
        :meth:`_simulator_config` the simulation itself uses, so the declaration and the
        later record cannot disagree by construction.
        """
        if not self.config.get("use_position_simulator", False):
            return AppliedCosts.none()
        return AppliedCosts.from_simulator_config(self._simulator_config())



    def _simulator_config(self):
        """The ``SimulatorConfig`` the realistic path runs on.

        The single construction site, so :meth:`planned_applied_costs` reads exactly the
        settings the simulation will be handed rather than a second copy of the defaults.
        """
        from src.backtesting.position_simulator import SimulatorConfig

        return SimulatorConfig(
            strategy=self.config.get("sim_strategy", "C_sl_only"),
            entry_threshold=self.config.get("entry_threshold", 0.50),
            stop_loss_pct=self.config.get("stop_loss_pct", -3.0),
            take_profit_pct=self.config.get("take_profit_pct", None),
            fees_pct=self.config.get("fees_pct", 0.06),
            barrier_width=self.config.get("barrier_width", 1.0),
            max_horizon_bars=self.config.get("max_hold_bars", 24),
            chandelier_atr_mult=self.config.get("chandelier_atr_mult", 3.0),
            chandelier_atr_period=self.config.get("chandelier_atr_period", 22),
            timeframe=self.config.get("timeframe", "1h"),
            sub_bar_ohlcv=self.config.get("sub_bar_ohlcv"),
            sub_bar_timeframe=self.config.get("sub_bar_timeframe"),
            hl_accessor=self.config.get("hl_accessor"),
            include_funding_costs=self.config.get("include_funding_costs", False),
            slippage_model=self.config.get("slippage_model", "none"),
            fixed_slippage_bps=self.config.get("fixed_slippage_bps", 5.0),
        )

    def _simulate_trades_realistic(self, signals, df, ticker="BTCUSDT"):
        """Simulate trades using PositionSimulator with bar-by-bar loop."""
        import pandas as pd

        from src.backtesting.position_simulator import PositionSimulator

        atr_stop_mult = self.config.get("atr_stop_mult", None)

        sim_config = self._simulator_config()
        simulator = PositionSimulator(sim_config)
        # Declared before the empty-signal return so a run that books no trades still
        # carries provenance; re-read from the simulator once the book is closed below.
        self._applied_costs = simulator.applied_costs
        if signals.empty:
            return pd.DataFrame()
        max_hold_bars = self.config.get("max_hold_bars", 24)

        # Build signal lookup by bar index for O(1) access
        signal_lookup = {}
        next_open = self.config.get("entry_price_mode", "close") == "next_open"
        for _, sig in signals.iterrows():
            sig_idx = df.index.get_loc(sig["timestamp"])
            fill_idx = sig_idx + int(next_open)
            if fill_idx < len(df):
                signal_lookup[fill_idx] = sig

        entry_bar = None  # Track position entry for max_hold_bars
        is_triple_barrier = sim_config.strategy == "E_triple_barrier"
        is_chandelier = sim_config.strategy == "F_chandelier"
        is_rule_exit = sim_config.strategy == "G_rule_exit"
        barrier_width = self.config.get("barrier_width", 1.0)
        vol_window = self.config.get("volatility_window", 24)

        # F_chandelier reads a per-bar Wilder ATR from a precomputed column on df.
        # Recomputed every run (not cached-if-present): the ATR is keyed to
        # sim_config.chandelier_atr_period, so reusing a frame across a period
        # sweep must refresh it — otherwise the second run silently reuses the
        # first period's ATR. min_periods=period => NaN during warmup, which the
        # simulator treats as "no stop yet".
        if is_chandelier:
            _period = sim_config.chandelier_atr_period
            _h, _low, _c = df["high"], df["low"], df["close"]
            _tr = pd.concat([_h - _low, (_h - _c.shift()).abs(), (_low - _c.shift()).abs()], axis=1).max(axis=1)
            df["_chandelier_atr"] = _tr.ewm(alpha=1.0 / _period, adjust=False, min_periods=_period).mean()
            # Guard against silently running the first trades stop-free: ATR(period)
            # is NaN until `period` bars of warmup exist. If the earliest signal
            # falls inside that window the trailing stop never arms for those
            # trades (they can only time out) — warn so a thin-warmup df (e.g. a
            # window sliced to the first signal) doesn't masquerade as a valid
            # F_chandelier result. The scout pre-loads ~7mo of history to avoid this.
            if signal_lookup and min(signal_lookup) < _period:
                logger.warning(
                    "F_chandelier: first signal at bar %d < ATR warmup %d (%s) — early "
                    "trades run stop-free (timeout-only); ensure >= %d warmup bars precede it.",
                    min(signal_lookup),
                    _period,
                    ticker,
                    _period,
                )

        # Bar-by-bar simulation — ensures stop-losses checked EVERY bar
        for bar_idx in range(len(df)):
            ts = df.index[bar_idx]

            # Process signal at this bar (if any)
            if bar_idx in signal_lookup:
                sig = signal_lookup[bar_idx]

                # Entry price override: next_open uses open[T+1] instead of close[T]
                actual_entry_price = float(df.iloc[bar_idx]["open"]) if next_open else sig["entry_price"]
                decision_idx = bar_idx - int(next_open)

                # Dynamic ATR stop-loss (legacy strategies only; chandelier &
                # triple-barrier manage their own exits)
                if not is_triple_barrier and not is_chandelier and atr_stop_mult is not None:
                    atr_val = df.iloc[decision_idx].get("atr_14", 0)
                    if atr_val > 0 and actual_entry_price > 0:
                        dynamic_stop_pct = -(atr_stop_mult * atr_val / actual_entry_price * 100)
                        sim_config.stop_loss_pct = dynamic_stop_pct

                signal_dict = {
                    "ticker": sig["ticker"],
                    "direction": sig["direction"],
                    "platt_confidence": sig.get("confidence", 0.7),
                    "timestamp": ts,
                    "entry_price": actual_entry_price,
                    "entry_bar_idx": bar_idx,
                    "size_weight": sig.get("size_weight", 1.0),
                }

                # Compute per-position volatility barriers for E_triple_barrier
                # Use bar_idx (signal bar), not actual_entry_bar_idx — at entry
                # time (open of T+1), the T+1 close hasn't occurred yet.
                if is_triple_barrier:
                    vol = self._compute_entry_vol(df, decision_idx, vol_window)
                    ep = actual_entry_price
                    d = sig["direction"]
                    if d == "Long":
                        signal_dict["stop_loss_price"] = ep * (1 - vol * barrier_width)
                        signal_dict["take_profit_price"] = ep * (1 + vol * barrier_width)
                    else:
                        signal_dict["stop_loss_price"] = ep * (1 + vol * barrier_width)
                        signal_dict["take_profit_price"] = ep * (1 - vol * barrier_width)

                action = simulator.process_signal(signal_dict)
                if action in ("entered", "flipped"):
                    entry_bar = bar_idx

            # Check exits on every bar
            if is_triple_barrier:
                # check_triple_barrier_exits handles SL + TP + timeout
                simulator.check_triple_barrier_exits({ticker: df}, ts, bar_idx)
                if not simulator.positions.get(ticker):
                    entry_bar = None
            elif is_chandelier:
                # check_chandelier_exits handles the trailing stop + timeout
                simulator.check_chandelier_exits({ticker: df}, ts, bar_idx)
                if not simulator.positions.get(ticker):
                    entry_bar = None
            elif is_rule_exit:
                if not simulator.positions.get(ticker):
                    entry_bar = None
            else:
                # Legacy: global SL check + manual timeout
                if simulator.positions.get(ticker):
                    simulator.check_stop_losses({ticker: df}, ts)
                if entry_bar is not None and (bar_idx - entry_bar) >= max_hold_bars:
                    simulator.close_all_positions({ticker: float(df.iloc[bar_idx]["close"])}, ts)
                    entry_bar = None
                if not simulator.positions.get(ticker):
                    entry_bar = None

        # Close remaining open positions
        if len(df) > 0 and not is_rule_exit:
            simulator.close_all_positions({ticker: float(df.iloc[-1]["close"])}, df.index[-1])

        # Re-read once the book is closed: the property cross-checks the realized
        # funding and slippage charges against the policy claimed for them (#502).
        self._applied_costs = simulator.applied_costs

        trades_df = simulator.get_trades_df()
        if trades_df.empty:
            return trades_df
        enriched = []
        for _, trade in trades_df.iterrows():
            row = trade.to_dict()
            et = trade["entry_time"]
            enrich_fields = {
                "btc_24h_change": 0,
                "atr_14": 0,
                "adx": 0,
                "volume_ratio": 0,
                "bb_width": 0,
                "rsi_14": 0,
                "trend_5": 0,
                "trend_10": 0,
                "trend_20": 0,
                "range_position_20": 0,
                "volatility_change": 0,
                "btc_rsi_14": 0,
                "hmm_regime": "",
            }
            if et in df.index:
                ohlcv_row = df.loc[et]
                for field, default in enrich_fields.items():
                    row[field] = ohlcv_row.get(field, default)
            else:
                for field, default in enrich_fields.items():
                    row[field] = default
            enriched.append(row)
        return pd.DataFrame(enriched)

    def _compute_entry_vol(self, df, bar_idx: int, vol_window: int = 24) -> float:
        """Compute rolling volatility at entry bar (matching position_manager._compute_barriers)."""
        if bar_idx < 2:
            return 0.01  # fallback
        end = bar_idx + 1
        start = max(0, end - vol_window - 2)
        close = df.iloc[start:end]["close"]
        log_returns = np.log(close / close.shift(1)).dropna()
        if len(log_returns) >= vol_window:
            vol = log_returns.rolling(window=vol_window).std().iloc[-1]
        else:
            vol = log_returns.std()
        if np.isnan(vol) or vol == 0:
            return 0.01
        return float(vol)
