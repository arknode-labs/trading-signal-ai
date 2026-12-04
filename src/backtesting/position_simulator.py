"""
Position Management Simulator for strategy backtesting.

Simulates position management with configurable exit strategies:
- Strategy A: Symmetric Filtering (exit requires confidence >= threshold)
- Strategy B: Separate Thresholds (lower exit threshold)
- Strategy C: Stop-Loss Only (ignore opposite signals for exit)

Usage:
    from src.backtesting.position_simulator import PositionSimulator, SimulatorConfig

    config = SimulatorConfig(
        strategy='A_symmetric',
        entry_threshold=0.60,
        exit_threshold=0.60,
        stop_loss_pct=-2.0,
    )
    simulator = PositionSimulator(config)

    for signal in signals:
        simulator.process_signal(signal, ohlcv_bars)

    metrics = simulator.get_metrics()
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from src.backtesting.applied_costs import AppliedCosts, AppliedCostsError
from src.backtesting.barrier_utils import (
    TIMEFRAME_SECONDS,
    check_barriers_on_candles,
    sub_bar_window_end,
)

logger = logging.getLogger(__name__)


@dataclass
class SimulatorConfig:
    """Configuration for position simulator."""

    strategy: str  # 'A_symmetric', 'B_separate', 'C_sl_only', 'D_fixed_exit', 'E_triple_barrier', 'F_chandelier'
    entry_threshold: float = 0.60
    exit_threshold: float | None = None  # None for strategy C (stop-loss only)
    stop_loss_pct: float = -2.0  # -2% stop-loss
    take_profit_pct: float | None = None  # Optional take-profit
    fees_pct: float = 0.06  # 0.06% round-trip fees (Hyperliquid)
    exit_bars: int = 5  # Fixed exit after N bars (D_fixed_exit only)
    # Triple-barrier params (for E_triple_barrier)
    barrier_width: float = 1.0  # Volatility multiplier for SL/TP
    max_horizon_bars: int = 24  # Vertical barrier (timeout)
    # Chandelier trailing-exit params (for F_chandelier)
    chandelier_atr_mult: float = 3.0  # Stop = entry-side extreme -/+ mult * ATR
    chandelier_atr_period: int = 22  # Wilder ATR lookback for the trailing stop
    # Primary bar timeframe (parent bar for sub-bar window math)
    timeframe: str = "1h"
    # Sub-bar barrier checking (e.g. 15m candles within 1h bars)
    sub_bar_ohlcv: dict | None = None  # ticker -> DataFrame with sub-bar candles
    sub_bar_timeframe: str | None = None  # "15m", "30m", "5m"
    # Regime filter settings
    regime_filter_enabled: bool = False
    regime_rally_threshold: float = 3.0  # Block SHORTs when BTC > +3%
    regime_selloff_threshold: float = -3.0  # Block LONGs when BTC < -3%
    # Phase 2: Funding costs and slippage
    hl_accessor: Any = None  # HLDataAccessor instance (optional, avoids circular import)
    include_funding_costs: bool = False
    slippage_model: str = "none"  # "hl_impact", "fixed_bps", "none"
    fixed_slippage_bps: float = 5.0  # Fallback for fixed_bps or hl_impact staleness

    def __post_init__(self):
        """Set defaults based on strategy."""
        if self.strategy == "A_symmetric":
            if self.exit_threshold is None:
                self.exit_threshold = self.entry_threshold
        elif self.strategy == "B_separate":
            if self.exit_threshold is None:
                self.exit_threshold = self.entry_threshold - 0.10  # 10% lower
        elif self.strategy == "C_sl_only":
            self.exit_threshold = None  # No signal-based exit
        elif self.strategy == "D_fixed_exit":
            self.exit_threshold = None  # No signal-based exit
            self.stop_loss_pct = -999.0  # Effectively disabled
        elif self.strategy == "E_triple_barrier":
            self.exit_threshold = None  # No signal-based exit
            # SL/TP computed per-position from entry-time volatility
            self.stop_loss_pct = -999.0  # Global SL disabled (per-position dynamic)
        elif self.strategy == "F_chandelier":
            self.exit_threshold = None  # No signal-based exit
            # Stop is a per-bar ATR trailing level (ratcheted); no global SL / TP
            self.stop_loss_pct = -999.0  # Global SL disabled (chandelier stop is dynamic)
        elif self.strategy == "G_rule_exit":
            if self.exit_threshold is None:
                self.exit_threshold = self.entry_threshold - 0.10
            self.stop_loss_pct = -999.0


@dataclass
class Position:
    """Represents an open position."""

    ticker: str
    direction: str  # 'Long' or 'Short'
    entry_price: float
    entry_time: datetime
    entry_confidence: float
    stop_loss_price: float
    entry_bar_idx: int | None = None  # Bar index at entry (for D_fixed_exit / E_triple_barrier)
    take_profit_price: float | None = None  # For E_triple_barrier
    size_weight: float = 1.0  # per-trade conviction multiplier (B2); 1.0 = unweighted
    chandelier_extreme: float | None = None  # Running high (Long) / low (Short) since entry (F_chandelier)

    def calculate_pnl_pct(self, exit_price: float) -> float:
        """Calculate P&L percentage."""
        if self.direction == "Long":
            return ((exit_price - self.entry_price) / self.entry_price) * 100
        else:  # Short
            return ((self.entry_price - exit_price) / self.entry_price) * 100


@dataclass
class ClosedTrade:
    """Represents a closed trade."""

    ticker: str
    direction: str
    entry_price: float
    entry_time: datetime
    entry_confidence: float
    exit_price: float
    exit_time: datetime
    exit_reason: str  # 'opposite_signal', 'stop_loss', 'take_profit', 'timeout'
    pnl_pct: float
    hold_hours: float
    funding_cost_pct: float = 0.0  # Funding cost deducted (as %)
    slippage_pct: float = 0.0  # Slippage deducted (as %)
    size_weight: float = 1.0  # per-trade conviction multiplier carried from the signal (B2)


class PositionSimulator:
    """
    Simulates position management for one strategy.

    Tracks positions per ticker and applies the configured
    exit strategy (symmetric, separate thresholds, or SL-only).
    """

    def __init__(self, config: SimulatorConfig):
        """
        Initialize simulator with configuration.

        Args:
            config: SimulatorConfig with strategy parameters
        """
        self.config = config
        self.positions: dict[str, Position] = {}  # ticker -> Position
        self.closed_trades: list[ClosedTrade] = []

        # Exit counters for analysis
        self.exit_reasons: dict[str, int] = {
            "opposite_signal": 0,
            "stop_loss": 0,
            "take_profit": 0,
            "timeout": 0,
            "fixed_exit": 0,
            "chandelier_stop": 0,
        }

        # Regime filter state
        self.btc_24h_change: pd.Series | None = None
        self.regime_blocked_trades: int = 0

        logger.debug(
            f"PositionSimulator initialized: strategy={config.strategy}, "
            f"entry={config.entry_threshold}, exit={config.exit_threshold}, "
            f"regime_filter={config.regime_filter_enabled}"
        )

    @property
    def applied_costs(self) -> AppliedCosts:
        """The cost policy this simulator charged, cross-checked against its own book.

        Resolved rather than copied from the config: funding is skipped without an HL
        accessor and ``hl_impact`` degrades to the flat fallback, so the configured
        values can name costs no trade ever paid (#502). The closed trades are then
        checked against the resolution in the directions that admit a check -- a
        pre-funding or slippage-free claim is falsified by any nonzero charge -- so the
        record cannot drift from the book it describes.
        """
        costs = AppliedCosts.from_simulator_config(self.config)
        # Keep every provenance contradiction under the engine's fatal boundary.
        if not costs.include_funding_costs and any(t.funding_cost_pct for t in self.closed_trades):
            raise AppliedCostsError("funding was charged on a book recorded as pre-funding")
        if costs.slippage_model == "none" and any(t.slippage_pct for t in self.closed_trades):
            raise AppliedCostsError("slippage was charged on a book recorded as slippage-free")
        return costs

    def sub_bar_window(self, bar_start: pd.Timestamp) -> pd.Timestamp:
        """Upper bound for sub-candle selection within the configured parent bar.

        Audit 2026-06-09: this was hardcoded to a 3600s (1h) parent bar, so 30m
        backtests scanned a 45-minute window spilling into the next bar while
        the production paper engine scanned the correct 15-minute window.
        """
        bar_seconds = TIMEFRAME_SECONDS.get(self.config.timeframe, 3600)
        sub_bar_tf = self.config.sub_bar_timeframe or "15m"
        sub_seconds = TIMEFRAME_SECONDS.get(sub_bar_tf, 900)
        return sub_bar_window_end(bar_start, bar_seconds, sub_seconds)

    def set_btc_regime_data(self, btc_24h_change: pd.Series) -> None:
        """
        Set BTC 24h change data for regime filtering.

        Args:
            btc_24h_change: Series indexed by timestamp with 24h % change values
        """
        self.btc_24h_change = btc_24h_change
        logger.debug(f"Set BTC regime data: {len(btc_24h_change)} bars")

    def _get_regime(self, timestamp: datetime) -> tuple[float, str]:
        """
        Get BTC regime status at a given timestamp.

        Args:
            timestamp: The timestamp to check

        Returns:
            Tuple of (btc_24h_change, regime_status)
            regime_status is one of: 'RALLY', 'SELLOFF', 'NEUTRAL'
        """
        if self.btc_24h_change is None or not self.config.regime_filter_enabled:
            return 0.0, "NEUTRAL"

        try:
            # Convert timestamp to match index type if needed
            # pd.Timestamp uses .tz, datetime.datetime uses .tzinfo
            if hasattr(timestamp, "tz") and timestamp.tz is not None:
                ts = timestamp
            elif hasattr(timestamp, "tzinfo") and timestamp.tzinfo is not None:
                ts = pd.Timestamp(timestamp)
            else:
                ts = pd.Timestamp(timestamp, tz="UTC")

            if ts in self.btc_24h_change.index:
                btc_change = self.btc_24h_change.loc[ts]
            else:
                # Find nearest timestamp
                idx = self.btc_24h_change.index.get_indexer([ts], method="nearest")[0]
                if idx >= 0 and idx < len(self.btc_24h_change):
                    btc_change = self.btc_24h_change.iloc[idx]
                else:
                    return 0.0, "NEUTRAL"
        except Exception:
            return 0.0, "NEUTRAL"

        if btc_change > self.config.regime_rally_threshold:
            return float(btc_change), "RALLY"
        elif btc_change < self.config.regime_selloff_threshold:
            return float(btc_change), "SELLOFF"
        else:
            return float(btc_change), "NEUTRAL"

    def _calculate_stop_loss_price(self, entry_price: float, direction: str) -> float:
        """Calculate stop-loss price based on direction."""
        sl_multiplier = 1 + (self.config.stop_loss_pct / 100)
        if direction == "Long":
            return entry_price * sl_multiplier
        else:  # Short
            return entry_price * (2 - sl_multiplier)  # Inverse for short

    def _check_stop_loss_at_bar(self, position: Position, bar: dict[str, Any]) -> bool:
        """
        Check if stop-loss triggered at bar CLOSE (polling style).

        This matches production paper trading behavior where we check
        the close price at each bar, not intra-bar high/low.

        Args:
            position: Current position
            bar: OHLCV bar dict with 'close' key

        Returns:
            True if stop-loss triggered
        """
        close_price = bar["close"]
        pnl_pct = position.calculate_pnl_pct(close_price)
        return pnl_pct <= self.config.stop_loss_pct

    def _check_take_profit_at_bar(self, position: Position, bar: dict[str, Any]) -> bool:
        """Check if take-profit triggered at bar CLOSE."""
        if self.config.take_profit_pct is None:
            return False

        close_price = bar["close"]
        pnl_pct = position.calculate_pnl_pct(close_price)
        return pnl_pct >= self.config.take_profit_pct

    def _should_exit_on_signal(self, position: Position, signal: dict[str, Any]) -> tuple[bool, str]:
        """
        Determine if position should exit based on opposite signal.

        Applies strategy-specific logic:
        - A_symmetric: Exit only if opposite signal >= entry_threshold
        - B_separate: Exit if opposite signal >= exit_threshold (lower)
        - C_sl_only: Never exit on signals (rely on stop-loss)

        Args:
            position: Current position
            signal: Signal dict with 'direction', 'platt_confidence'

        Returns:
            Tuple of (should_exit, reason)
        """
        signal_direction = signal["direction"]
        signal_confidence = signal.get("platt_confidence", 0.0)

        # Check if this is an opposite signal
        is_opposite = (position.direction == "Long" and signal_direction == "Short") or (
            position.direction == "Short" and signal_direction == "Long"
        )

        if not is_opposite:
            return False, ""

        # Apply strategy-specific exit logic
        if self.config.strategy == "D_fixed_exit":
            # Strategy D: Never exit on signals (fixed bar exit only)
            return False, ""

        if self.config.strategy == "E_triple_barrier":
            # Strategy E: Never exit on signals (barrier exits only)
            return False, ""

        if self.config.strategy == "F_chandelier":
            # Strategy F: Never exit on signals (trailing-stop + timeout only)
            return False, ""

        if self.config.strategy == "C_sl_only":
            # Strategy C: Never exit on signals
            return False, ""

        if self.config.strategy == "A_symmetric":
            # Strategy A: Exit only if confidence >= entry threshold
            if signal_confidence >= self.config.entry_threshold:
                return True, "opposite_signal"
            return False, ""

        if self.config.strategy == "B_separate":
            # Strategy B: Exit if confidence >= exit threshold (lower)
            if signal_confidence >= self.config.exit_threshold:
                return True, "opposite_signal"
            return False, ""

        if self.config.strategy == "G_rule_exit":
            if signal_confidence >= self.config.exit_threshold:
                return True, "opposite_signal"
            return False, ""

        return False, ""

    def _should_enter_on_signal(self, signal: dict[str, Any]) -> tuple[bool, str]:
        """
        Determine if we should enter a new position on this signal.

        All strategies require confidence >= entry_threshold for entry.
        If regime filter is enabled, blocks entries against market trend.

        Args:
            signal: Signal dict with 'direction', 'platt_confidence', 'timestamp'

        Returns:
            Tuple of (should_enter, block_reason)
            block_reason is empty if should_enter is True
        """
        confidence = signal.get("platt_confidence", 0.0)
        if confidence < self.config.entry_threshold:
            return False, "below_threshold"

        # Check regime filter if enabled
        if self.config.regime_filter_enabled:
            direction = signal["direction"]
            timestamp = signal.get("timestamp")

            if timestamp is not None:
                btc_change, regime = self._get_regime(timestamp)

                # Block LONGs during SELLOFF
                if direction == "Long" and regime == "SELLOFF":
                    return False, f"regime_selloff (BTC {btc_change:.1f}%)"

                # Block SHORTs during RALLY
                if direction == "Short" and regime == "RALLY":
                    return False, f"regime_rally (BTC {btc_change:.1f}%)"

        return True, ""

    def _close_position(
        self,
        position: Position,
        exit_price: float,
        exit_time: datetime,
        exit_reason: str,
    ) -> ClosedTrade:
        """Close a position and record the trade."""
        pnl_pct = position.calculate_pnl_pct(exit_price)

        # Apply fees
        pnl_pct -= self.config.fees_pct

        # Apply funding costs (Phase 2)
        funding_cost_pct = 0.0
        if self.config.include_funding_costs and self.config.hl_accessor is not None:
            try:
                funding_cost_pct = self.config.hl_accessor.get_funding_cost_for_period(
                    position.ticker,
                    position.entry_time,
                    exit_time,
                    position.direction,
                )
            except Exception as e:
                logger.warning("Funding cost lookup failed for %s: %s", position.ticker, e)
        pnl_pct -= funding_cost_pct

        # Apply slippage (Phase 2)
        slippage_pct = self._compute_slippage(position, exit_price, exit_time)
        pnl_pct -= slippage_pct

        hold_hours = (exit_time - position.entry_time).total_seconds() / 3600

        trade = ClosedTrade(
            ticker=position.ticker,
            direction=position.direction,
            entry_price=position.entry_price,
            entry_time=position.entry_time,
            entry_confidence=position.entry_confidence,
            exit_price=exit_price,
            exit_time=exit_time,
            exit_reason=exit_reason,
            pnl_pct=pnl_pct,
            hold_hours=hold_hours,
            funding_cost_pct=funding_cost_pct,
            slippage_pct=slippage_pct,
            size_weight=position.size_weight,
        )

        self.closed_trades.append(trade)
        self.exit_reasons[exit_reason] += 1

        # Remove from open positions
        if position.ticker in self.positions:
            del self.positions[position.ticker]

        return trade

    def _compute_slippage(self, position: Position, exit_price: float, exit_time: datetime) -> float:
        """Compute slippage cost as percentage of entry price.

        For hl_impact: half-spread at entry as % of entry price + half-spread at exit as % of exit price.
        For fixed_bps: fixed_slippage_bps per side * 2 sides.
        """
        if self.config.slippage_model == "none":
            return 0.0

        if self.config.slippage_model == "fixed_bps":
            return (self.config.fixed_slippage_bps * 2) / 100  # bps to pct, both sides

        if self.config.slippage_model == "hl_impact":
            if self.config.hl_accessor is None:
                return (self.config.fixed_slippage_bps * 2) / 100

            try:
                entry_bid, entry_ask = self.config.hl_accessor.get_impact_spread(position.ticker, position.entry_time)
                exit_bid, exit_ask = self.config.hl_accessor.get_impact_spread(position.ticker, exit_time)
            except Exception as e:
                logger.warning("Slippage lookup failed for %s: %s", position.ticker, e)
                return (self.config.fixed_slippage_bps * 2) / 100

            if entry_bid is not None and entry_ask is not None:
                half_spread = (entry_ask - entry_bid) / 2
                entry_slippage_pct = (half_spread / position.entry_price) * 100
            else:
                entry_slippage_pct = self.config.fixed_slippage_bps / 100

            if exit_bid is not None and exit_ask is not None:
                half_spread = (exit_ask - exit_bid) / 2
                exit_slippage_pct = (half_spread / exit_price) * 100
            else:
                exit_slippage_pct = self.config.fixed_slippage_bps / 100

            return entry_slippage_pct + exit_slippage_pct

        return 0.0

    def _open_position(
        self,
        ticker: str,
        direction: str,
        entry_price: float,
        entry_time: datetime,
        entry_confidence: float,
        entry_bar_idx: int | None = None,
        stop_loss_price: float | None = None,
        take_profit_price: float | None = None,
        size_weight: float = 1.0,
    ) -> Position:
        """Open a new position.

        For E_triple_barrier, stop_loss_price and take_profit_price are
        passed per-position from the adapter (computed from entry-time volatility).
        For other strategies, stop_loss_price is computed from global config.
        """
        if stop_loss_price is None:
            stop_loss_price = self._calculate_stop_loss_price(entry_price, direction)

        position = Position(
            ticker=ticker,
            direction=direction,
            entry_price=entry_price,
            entry_time=entry_time,
            entry_confidence=entry_confidence,
            stop_loss_price=stop_loss_price,
            entry_bar_idx=entry_bar_idx,
            take_profit_price=take_profit_price,
            size_weight=size_weight,
        )

        self.positions[ticker] = position
        return position

    def process_signal(
        self,
        signal: dict[str, Any],
        ohlcv_bars: pd.DataFrame | None = None,
    ) -> str | None:
        """
        Process a signal under this strategy's rules.

        Args:
            signal: Dict with keys:
                - ticker: str
                - direction: 'Long' or 'Short'
                - platt_confidence: float
                - timestamp: datetime
                - entry_price: float
            ohlcv_bars: Optional DataFrame with OHLCV bars for SL checking.
                       If provided, checks SL at each bar close between
                       signal time and next signal.

        Returns:
            Action taken: 'entered', 'exited', 'flipped', or None
        """
        ticker = signal["ticker"]
        direction = signal["direction"]
        timestamp = signal["timestamp"]
        entry_price = signal["entry_price"]

        current_position = self.positions.get(ticker)
        action = None

        # First: Check if we should exit existing position
        if current_position is not None:
            should_exit, reason = self._should_exit_on_signal(current_position, signal)

            if should_exit:
                # Close position at signal's entry_price (next bar open)
                self._close_position(
                    current_position,
                    exit_price=entry_price,
                    exit_time=timestamp,
                    exit_reason=reason,
                )
                current_position = None
                action = "exited"

                if self.config.strategy == "G_rule_exit":
                    return action

        # Second: Check if we should enter a new position
        if current_position is None:
            should_enter, block_reason = self._should_enter_on_signal(signal)
            if should_enter:
                self._open_position(
                    ticker=ticker,
                    direction=direction,
                    entry_price=entry_price,
                    entry_time=timestamp,
                    entry_confidence=signal.get("platt_confidence", 0.0),
                    entry_bar_idx=signal.get("entry_bar_idx"),
                    stop_loss_price=signal.get("stop_loss_price"),
                    take_profit_price=signal.get("take_profit_price"),
                    size_weight=signal.get("size_weight", 1.0),
                )
                if action == "exited":
                    action = "flipped"
                else:
                    action = "entered"
            elif block_reason.startswith("regime_"):
                self.regime_blocked_trades += 1

        return action

    def check_stop_losses(
        self,
        ohlcv_data: dict[str, pd.DataFrame],
        current_time: datetime,
    ) -> list[ClosedTrade]:
        """
        Check stop-losses for all open positions.

        Should be called at each bar to simulate polling-style SL.

        Args:
            ohlcv_data: Dict mapping ticker -> OHLCV DataFrame
            current_time: Current bar timestamp

        Returns:
            List of trades closed by stop-loss
        """
        closed_by_sl = []

        for ticker, position in list(self.positions.items()):
            if ticker not in ohlcv_data:
                continue

            ohlcv_df = ohlcv_data[ticker]

            # Get the bar at current_time
            if "timestamp" in ohlcv_df.columns:
                bar_row = ohlcv_df[ohlcv_df["timestamp"] == current_time]
            else:
                bar_row = ohlcv_df.loc[[current_time]] if current_time in ohlcv_df.index else pd.DataFrame()

            if bar_row.empty:
                continue

            bar = bar_row.iloc[0].to_dict()

            # Check stop-loss
            if self._check_stop_loss_at_bar(position, bar):
                # Exit at close price (polling style)
                trade = self._close_position(
                    position,
                    exit_price=bar["close"],
                    exit_time=current_time,
                    exit_reason="stop_loss",
                )
                closed_by_sl.append(trade)

            # Check take-profit
            elif self._check_take_profit_at_bar(position, bar):
                trade = self._close_position(
                    position,
                    exit_price=bar["close"],
                    exit_time=current_time,
                    exit_reason="take_profit",
                )
                closed_by_sl.append(trade)

        return closed_by_sl

    def check_fixed_exits(
        self,
        ohlcv_data: dict[str, pd.DataFrame],
        current_time: datetime,
        current_bar_idx: int,
    ) -> list[ClosedTrade]:
        """
        Check fixed-bar exits for D_fixed_exit strategy.

        Closes positions where current_bar_idx - entry_bar_idx >= exit_bars.
        No-op for other strategies.

        Args:
            ohlcv_data: Dict mapping ticker -> OHLCV DataFrame
            current_time: Current bar timestamp
            current_bar_idx: Current bar positional index

        Returns:
            List of trades closed by fixed exit
        """
        if self.config.strategy != "D_fixed_exit":
            return []

        closed = []
        for ticker, position in list(self.positions.items()):
            if position.entry_bar_idx is None:
                continue

            bars_held = current_bar_idx - position.entry_bar_idx
            if bars_held >= self.config.exit_bars:
                # Get close price at current bar
                if ticker not in ohlcv_data:
                    continue

                ohlcv_df = ohlcv_data[ticker]
                if "timestamp" in ohlcv_df.columns:
                    bar_row = ohlcv_df[ohlcv_df["timestamp"] == current_time]
                else:
                    bar_row = ohlcv_df.loc[[current_time]] if current_time in ohlcv_df.index else pd.DataFrame()

                if bar_row.empty:
                    continue

                exit_price = float(bar_row.iloc[0]["close"])
                trade = self._close_position(
                    position,
                    exit_price=exit_price,
                    exit_time=current_time,
                    exit_reason="fixed_exit",
                )
                closed.append(trade)

        return closed

    def check_triple_barrier_exits(
        self,
        ohlcv_data: dict[str, pd.DataFrame],
        current_time: datetime,
        current_bar_idx: int,
    ) -> list[ClosedTrade]:
        """
        Check triple-barrier exits: SL, TP, or timeout.

        For E_triple_barrier strategy. Each position has per-position
        stop_loss_price and take_profit_price computed from entry-time
        rolling volatility.

        When sub_bar_ohlcv is configured, checks barriers against 15m (or other)
        sub-candle high/low instead of just the 1h close. SL takes priority over TP
        when both could hit in the same sub-candle (conservative assumption).
        Exit price is the barrier level (not the sub-candle close), since
        limit/stop orders fill at their set level.

        Args:
            ohlcv_data: Dict mapping ticker -> OHLCV DataFrame
            current_time: Current bar timestamp
            current_bar_idx: Current bar positional index

        Returns:
            List of trades closed by barrier hit
        """
        if self.config.strategy != "E_triple_barrier":
            return []

        closed = []
        ct = pd.Timestamp(current_time)

        for ticker, position in list(self.positions.items()):
            if ticker not in ohlcv_data:
                continue

            # Skip positions that haven't entered yet (entry_bar_idx > current_bar_idx)
            # This happens with next_open entry: position created at signal bar but
            # enters at the next bar's open.
            if position.entry_bar_idx is not None and current_bar_idx < position.entry_bar_idx:
                continue

            ohlcv_df = ohlcv_data[ticker]

            # Get the bar at current_time
            if "timestamp" in ohlcv_df.columns:
                bar_row = ohlcv_df[ohlcv_df["timestamp"] == current_time]
            else:
                bar_row = ohlcv_df.loc[[current_time]] if current_time in ohlcv_df.index else pd.DataFrame()

            if bar_row.empty:
                continue

            close_price = float(bar_row.iloc[0]["close"])
            is_long = position.direction == "Long"
            exit_reason = None
            exit_price = close_price
            exit_time = current_time

            # Sub-bar barrier checking: use 15m (or other) candles within this 1h bar
            if self.config.sub_bar_ohlcv is not None and ticker in self.config.sub_bar_ohlcv:
                sub_df = self.config.sub_bar_ohlcv[ticker]
                # Compute sub-bar window end using formula
                if hasattr(sub_df.index, "tz") and sub_df.index.tz is not None:
                    bar_start = ct.tz_localize(sub_df.index.tz) if ct.tz is None else ct
                else:
                    bar_start = ct
                sub_end = self.sub_bar_window(bar_start)
                sub_candles = sub_df.loc[bar_start:sub_end]

                # Convert to list of dicts for shared barrier checker
                candle_dicts = [
                    {"high": float(sc["high"]), "low": float(sc["low"]), "timestamp": sc_time}
                    for sc_time, sc in sub_candles.iterrows()
                ]
                result = check_barriers_on_candles(
                    candle_dicts,
                    sl_price=position.stop_loss_price,
                    tp_price=position.take_profit_price,
                    is_long=is_long,
                )
                if result is not None:
                    exit_reason = result.exit_reason
                    exit_price = result.exit_price
                    exit_time = result.exit_time if result.exit_time is not None else current_time
                else:
                    # Sub-bar check missed — check if close breached barrier
                    # (catches barriers hit in the last sub-candle window)
                    if (is_long and close_price <= position.stop_loss_price) or (
                        not is_long and close_price >= position.stop_loss_price
                    ):
                        exit_reason = "stop_loss"
                        exit_price = position.stop_loss_price
                    elif position.take_profit_price is not None:
                        if (is_long and close_price >= position.take_profit_price) or (
                            not is_long and close_price <= position.take_profit_price
                        ):
                            exit_reason = "take_profit"
                            exit_price = position.take_profit_price
            else:
                # Fallback: close-only check (no sub-bar data available)
                # Exit at barrier price (stop/limit orders fill at their set level)
                # 1. Check stop-loss
                if (is_long and close_price <= position.stop_loss_price) or (
                    not is_long and close_price >= position.stop_loss_price
                ):
                    exit_reason = "stop_loss"
                    exit_price = position.stop_loss_price

                # 2. Check take-profit
                if exit_reason is None and position.take_profit_price is not None:
                    if (is_long and close_price >= position.take_profit_price) or (
                        not is_long and close_price <= position.take_profit_price
                    ):
                        exit_reason = "take_profit"
                        exit_price = position.take_profit_price

            if exit_reason is not None:
                trade = self._close_position(position, exit_price, exit_time, exit_reason)
                closed.append(trade)
                continue

            # 3. Check timeout (vertical barrier) — always at 1h level
            if position.entry_bar_idx is not None:
                bars_held = current_bar_idx - position.entry_bar_idx
                if bars_held >= self.config.max_horizon_bars:
                    trade = self._close_position(position, close_price, current_time, "timeout")
                    closed.append(trade)

        return closed

    def check_chandelier_exits(
        self,
        ohlcv_data: dict[str, pd.DataFrame],
        current_time: datetime,
        current_bar_idx: int,
    ) -> list[ClosedTrade]:
        """Check ATR-Chandelier trailing-stop exits (+ vertical-barrier timeout).

        For F_chandelier. Per open position, the trailing stop active DURING a
        bar is the level fixed at the PRIOR bar's close: from the entry-side
        extreme (highest-high since entry for Long, lowest-low for Short)
        *through the prior bar* and the *prior bar's* ATR —
        ``extreme[b-1] -/+ mult * ATR[b-1]``. The stop is hit when this bar's low
        pierces it (Long) or high pierces it (Short); the extreme then ratchets
        with this bar for the next bar's stop. There is NO intrabar look-ahead
        (a bar cannot use its own not-yet-printed high to stop itself out),
        matching a realizable Chandelier / TradingView Pine ``strategy.exit``.
        See docs/design/2026-07-03-chandelier-tv-fidelity-RESULTS.md.

        Faithful-fill improvement over the scout re-exit (which fills *at* the
        stop): the fill respects **gap-through** — a bar that gaps past the stop
        fills at its open (worse than the stop), so ``fill = min(open, stop)``
        for a Long and ``max(open, stop)`` for a Short. This can only make the
        exit worse than the stop level, removing the scout's fill optimism.

        The ATR is read from a precomputed ``_chandelier_atr`` column on the
        driving frame (see ``StrategyEvaluator._simulate_trades_realistic``); the
        stop uses the PRIOR bar's ATR, and a NaN prior-bar ATR (warmup) is
        treated as "no stop yet" (only the extreme ratchets). Timeout uses the same
        ``max_horizon_bars`` vertical barrier as E_triple_barrier (exit at close),
        so E and F share timeout semantics and differ only in the price rule.

        Three design choices shape F's PnL (documented so a PnL delta is not
        mis-attributed to fills alone):
          1. Gap-through fills (above): the fill is never better than the stop.
          2. Timeout at `bars_held >= max_horizon_bars` (E_triple_barrier
             convention), so E and F share the vertical barrier exactly.
          3. Entry/seed bar: under `next_open` this sim enters at open[T+1] and
             seeds the extreme at high/low[T+1] (the real execution bar, matching
             the E_triple_barrier baseline it is A/B'd against).
        v1 works at parent-bar resolution (no sub-bar breach detection); sub-bar
        refinement is a follow-up.

        Args:
            ohlcv_data: Dict mapping ticker -> OHLCV DataFrame (with the
                ``_chandelier_atr`` column), positionally aligned to
                ``current_bar_idx``.
            current_time: Current bar timestamp.
            current_bar_idx: Current bar positional index.

        Returns:
            List of trades closed by chandelier stop or timeout this bar.
        """
        if self.config.strategy != "F_chandelier":
            return []

        closed = []
        mult = self.config.chandelier_atr_mult

        for ticker, position in list(self.positions.items()):
            if ticker not in ohlcv_data:
                continue

            # Skip positions that haven't entered yet (next_open: created at the
            # signal bar but enters at the next bar's open).
            if position.entry_bar_idx is not None and current_bar_idx < position.entry_bar_idx:
                continue

            ohlcv_df = ohlcv_data[ticker]
            if current_bar_idx >= len(ohlcv_df):
                continue

            bar = ohlcv_df.iloc[current_bar_idx]
            high = float(bar["high"])
            low = float(bar["low"])
            close_price = float(bar["close"])
            open_price = float(bar["open"])
            is_long = position.direction == "Long"

            # First bar of the position: seed the extreme, do not check the stop
            # (matches the scout, which seeds extreme=high/low at entry and
            # checks the trailing stop only from the next bar onward).
            if position.chandelier_extreme is None:
                position.chandelier_extreme = high if is_long else low
                continue

            # Trailing-stop timing (NO intrabar look-ahead): the stop active
            # DURING this bar is the level fixed at the PRIOR bar's close — from
            # the extreme-through-(b-1) (``chandelier_extreme`` as stored, before
            # this bar ratchets it) and the PRIOR bar's ATR. A bar cannot use its
            # own not-yet-printed high to stop itself out; this matches a
            # realizable Chandelier / TradingView Pine ``strategy.exit``. Using
            # this bar's high+ATR instead trailed one bar too tight and truncated
            # winners — see docs/design/2026-07-03-chandelier-tv-fidelity-RESULTS.md.
            prev_atr = (
                ohlcv_df.iloc[current_bar_idx - 1].get("_chandelier_atr")
                if current_bar_idx >= 1 and "_chandelier_atr" in ohlcv_df.columns
                else None
            )
            if prev_atr is not None and np.isfinite(prev_atr) and prev_atr > 0:
                if is_long:
                    stop = position.chandelier_extreme - mult * prev_atr
                    hit = low <= stop
                else:
                    stop = position.chandelier_extreme + mult * prev_atr
                    hit = high >= stop
                if hit:
                    # Gap-through fill: never better than the stop level.
                    exit_price = min(open_price, stop) if is_long else max(open_price, stop)
                    trade = self._close_position(position, exit_price, current_time, "chandelier_stop")
                    closed.append(trade)
                    continue

            # Ratchet the entry-side extreme with THIS bar for the NEXT bar's stop.
            if is_long:
                position.chandelier_extreme = max(position.chandelier_extreme, high)
            else:
                position.chandelier_extreme = min(position.chandelier_extreme, low)

            # Vertical barrier (timeout) — same semantics as E_triple_barrier.
            if position.entry_bar_idx is not None:
                bars_held = current_bar_idx - position.entry_bar_idx
                if bars_held >= self.config.max_horizon_bars:
                    trade = self._close_position(position, close_price, current_time, "timeout")
                    closed.append(trade)

        return closed

    def close_all_positions(
        self,
        final_prices: dict[str, float],
        final_time: datetime,
    ) -> None:
        """
        Close all remaining open positions at end of backtest.

        Args:
            final_prices: Dict mapping ticker -> final price
            final_time: Final timestamp
        """
        for ticker, position in list(self.positions.items()):
            if ticker in final_prices:
                self._close_position(
                    position,
                    exit_price=final_prices[ticker],
                    exit_time=final_time,
                    exit_reason="timeout",
                )

    def get_metrics(self) -> dict[str, Any]:
        """
        Calculate performance metrics from closed trades.

        Returns:
            Dict with metrics:
            - total_trades
            - win_rate
            - avg_return_pct
            - total_return_pct
            - compounded_return
            - sharpe_ratio
            - max_drawdown
            - avg_hold_hours
            - exit_breakdown
        """
        if not self.closed_trades:
            return {
                "total_trades": 0,
                "win_rate": 0.0,
                "avg_return_pct": 0.0,
                "total_return_pct": 0.0,
                "compounded_return": 0.0,
                "sharpe_ratio": 0.0,
                "max_drawdown": 0.0,
                "avg_hold_hours": 0.0,
                "exit_breakdown": self.exit_reasons.copy(),
                "regime_blocked_trades": self.regime_blocked_trades,
                "total_funding_drag": 0.0,
                "total_slippage_drag": 0.0,
            }

        # Extract returns
        returns = [t.pnl_pct for t in self.closed_trades]
        returns_series = pd.Series(returns)

        # Basic metrics
        total_trades = len(self.closed_trades)
        wins = sum(1 for r in returns if r > 0)
        win_rate = wins / total_trades

        avg_return = returns_series.mean()
        total_return = returns_series.sum()

        # Compounded return: product of (1 + r/100) - 1
        compounded = (returns_series / 100 + 1).prod() - 1

        # Sharpe ratio (assuming hourly returns, annualized)
        if returns_series.std() > 0:
            sharpe = (returns_series.mean() / returns_series.std()) * np.sqrt(252 * 24)
        else:
            sharpe = 0.0

        # Max drawdown (sequential)
        cumulative = (returns_series / 100 + 1).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        max_dd = drawdown.min() * 100  # As percentage

        # Average hold time
        hold_hours = [t.hold_hours for t in self.closed_trades]
        avg_hold = np.mean(hold_hours)

        total_funding_drag = sum(t.funding_cost_pct for t in self.closed_trades)
        total_slippage_drag = sum(t.slippage_pct for t in self.closed_trades)

        return {
            "total_trades": total_trades,
            "win_rate": win_rate,
            "avg_return_pct": float(avg_return),
            "total_return_pct": float(total_return),
            "compounded_return": float(compounded * 100),
            "sharpe_ratio": float(sharpe),
            "max_drawdown": float(max_dd),
            "avg_hold_hours": float(avg_hold),
            "exit_breakdown": self.exit_reasons.copy(),
            "regime_blocked_trades": self.regime_blocked_trades,
            "total_funding_drag": total_funding_drag,
            "total_slippage_drag": total_slippage_drag,
        }

    def get_trades_df(self) -> pd.DataFrame:
        """
        Get closed trades as DataFrame.

        Returns:
            DataFrame with trade details
        """
        if not self.closed_trades:
            return pd.DataFrame()

        records = [
            {
                "ticker": t.ticker,
                "direction": t.direction,
                "entry_price": t.entry_price,
                "entry_time": t.entry_time,
                "entry_confidence": t.entry_confidence,
                "exit_price": t.exit_price,
                "exit_time": t.exit_time,
                "exit_reason": t.exit_reason,
                "pnl_pct": t.pnl_pct,
                "hold_hours": t.hold_hours,
                "funding_cost_pct": t.funding_cost_pct,
                "slippage_pct": t.slippage_pct,
                "size_weight": t.size_weight,
            }
            for t in self.closed_trades
        ]

        return pd.DataFrame(records)

    def reset(self) -> None:
        """Reset simulator state for new backtest run."""
        self.positions.clear()
        self.closed_trades.clear()
        self.exit_reasons = {
            "opposite_signal": 0,
            "stop_loss": 0,
            "take_profit": 0,
            "timeout": 0,
            "fixed_exit": 0,
            "chandelier_stop": 0,
        }
        self.regime_blocked_trades = 0
