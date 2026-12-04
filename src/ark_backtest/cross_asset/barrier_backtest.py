"""Event-clock barrier-exit simulator for the canonical backtest package (issue #235).

``VectorBacktester`` (``backtest.py``) is a dense per-bar engine: every bar re-decides a
target weight and books that bar's forward return. It approximates an exit at a bar
boundary. Issue #235 needs the OTHER fill policy — intra-position barrier / trailing /
gap-through exits — so a position OPENS at a signal and is closed only when a protective
stop, take-profit, trailing stop, or holding-horizon fires. That is not a schema change;
it is engine work, and the design note (2026-07-09 s3.4) is explicit about the correct
build: *salvage the tested ``PositionSimulator`` exit mechanics and drive them from the
event clock* rather than rewrite them (the repo's 2026-07-03 one-bar chandelier-stop
look-ahead is exactly the bug class a rewrite would re-introduce).

``BarrierExitBacktester`` is that engine. It is a **sibling** of ``VectorBacktester``,
never a modification of it: the default ``next_open`` policy therefore keeps producing
byte-identical ledgers/digests (it runs unchanged code), and the six frozen no-daylight
tests / #263 leverage regressions are untouched. This engine is selected only by
``fill_policy="next_open_with_barriers"``.

What it does, and does not, do:

* **Exits are the salvaged ``PositionSimulator`` mechanics.** The engine imports
  ``PositionSimulator`` and calls its already-look-ahead-fixed
  ``check_triple_barrier_exits`` / ``check_chandelier_exits`` bar by bar. The
  decision-time information constraint (a bar may never use its own not-yet-printed
  high/low to stop itself) is inherited from that code, not re-implemented here — so the
  committed chandelier regression fixtures are the acceptance tests for the exit logic,
  and this engine's own tests assert the same lagged-stop semantics survive the
  event-clock driver. One engine-layer fill correction (earlier review review F3): the shared
  triple-barrier close-only fallback fills AT the barrier level even when the exit bar
  OPENS through it; this engine re-prices such exits at the gapped open (both directions),
  so gap-through fills hold uniformly across both barrier kinds. The shared simulator's
  own semantics are untouched for its other consumers.
* **One price basis, never mixed (earlier review review F2).** Barriers, ATR, exit prices, and
  the entry fill are all evaluated in the configured ``price_basis``; under ``adjusted``
  the missing high/low are derived through the per-bar close adjustment factor, validated
  against the panel's own adjusted open — an inconsistent panel FAILS CLOSED rather than
  booking phantom P&L across a split-adjustment gap.
* **No trade outcome is booked at entry.** An entry books only its execution-side
  transaction cost on the entry bar; the position's realized return lands on the row
  stamped at the *actual exit bar*, with carry accrued across the true holding interval.
* **Costs are per component, exactly as the vector engine prices them** — transaction
  cost on entry+exit turnover, and funding/borrow/margin carry over the holding interval
  through the same :class:`CostModel.carry_cost`, financed against the standing
  entry-cohort gross (the #245/#252 margin basis). That standing gross is not a mirror of
  the gate's reconstruction — it IS the gate's: the engine calls
  ``ResearchPromotionGate._carry_gross_by_event`` on its own assembled ledger (earlier review
  review F1), so all three attestation sources (entering, covering, terminal-instant
  extension) price the margin the gate will independently recompute. The emitted
  ``portfolio_ledger`` is in the same schema the promotion gate reconciles
  (``promotion.py`` ``_accounting_ledger_rejections``), so a barrier run's costs are
  gate-verifiable, not merely self-asserted.
* **Sparse / order-book microstructure stays out of scope** (issue #235 item 3). Each
  instrument's exits are driven independently over its own bar sequence — barrier exits
  are per-position and do not couple across instruments — and the trades are then pooled
  into a portfolio ledger whose margin basis is the reconstructed standing gross. There is
  no intra-bar order book and no sub-bar breach detection (v1 works at parent-bar
  resolution, matching the chandelier engine's documented v1 boundary).
* **The benchmark is the self-financed flat-cash baseline** (the ``book_executed_ledger``
  convention), so a barrier run's absolute Sharpe/Calmar are directly comparable to the
  ledger-replay reference. The risk-matched, gross-matched, free-financed benchmark is the
  dense ``VectorBacktester``'s construction (it needs a dense every-bar panel); it is not
  reconstructed here.

Digest: barrier runs get their own ``simulator_version`` and a ``simulator_digest`` that
binds the barrier parameters (kind/width/horizon/ATR), so evidence can never silently mix
fill semantics. Promotion-gate reconciliation of that digest against a barrier *config*
manifest is the gate-integration milestone (design note s3.4) and is deliberately not
wired here; this engine ships the honest, complete digest and the gate-reconcilable
accounting ledger.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.ark_quant.cross_asset.config import BARRIER_FILL_POLICIES, POLICY_MAX_GROSS_EXPOSURE
from src.ark_quant.cross_asset.contracts import (
    Backtester,
    BacktestResult,
    CostModel,
    MarketDataBatch,
    SignalStrategy,
)

# The engine identity string is shared with the dense engine on purpose: both are the
# canonical ``ark_backtest.cross_asset`` simulator, differentiated by fill policy +
# simulator_version + the barrier parameters (design note s3.4 — "each fill policy value
# maps to a distinct simulator_version and therefore a distinct simulator_digest").
_ENGINE_IDENTITY = "ark_backtest.cross_asset.BarrierExitBacktester"

_BARRIER_KINDS = {
    # Canonical barrier kind -> the PositionSimulator strategy code that realizes it.
    "triple_barrier": "E_triple_barrier",
    "chandelier": "F_chandelier",
}

_DIRECTION_TO_SIMULATOR = {"LONG": "Long", "SHORT": "Short"}


@dataclass(frozen=True)
class _Trade:
    """One realized round trip pooled from a per-instrument PositionSimulator run."""

    instrument_id: str
    symbol: str
    asset_class: str
    venue: str
    signal_id: str
    strategy_version: str
    direction: str  # canonical LONG / SHORT
    sign: float
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    price_return: float  # sign-adjusted fractional return, pre-cost
    holding_days: float
    feature_value: float
    exit_reason: str


def _wilder_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """Wilder ATR aligned to the driving frame (NaN through the warmup period).

    True range uses the PRIOR close; the ATR at bar *i* is knowable at *i*'s close and the
    barrier engine only ever consults the PRIOR bar's ATR for a stop active during the
    current bar, so there is no look-ahead in the level the exit mechanics read.
    """

    n = len(close)
    atr = np.full(n, np.nan, dtype=float)
    if n == 0:
        return atr
    tr = np.empty(n, dtype=float)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        prev_close = close[i - 1]
        tr[i] = max(high[i] - low[i], abs(high[i] - prev_close), abs(low[i] - prev_close))
    if n < period:
        return atr
    atr[period - 1] = float(np.mean(tr[:period]))
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    return atr


class BarrierExitBacktester(Backtester):
    """Drives PositionSimulator barrier/trailing exits from the event clock (issue #235)."""

    def __init__(
        self,
        *,
        price_basis: str = "adjusted",
        max_instrument_weight: float = 1.0,
        max_gross_exposure: float = 1.0,
        target_gross_exposure: float = 1.0,
        max_open_positions: int = 10_000,
        simulator_version: str = "cross-asset-barrier-v1",
        fill_policy: str = "next_open_with_barriers",
        barrier_kind: str = "triple_barrier",
        barrier_width: float = 2.0,
        max_holding_bars: int = 24,
        atr_period: int = 14,
        chandelier_atr_mult: float = 3.0,
    ) -> None:
        if price_basis not in {"raw", "adjusted"}:
            raise ValueError("price_basis must be 'raw' or 'adjusted'")
        if not 0 < max_instrument_weight <= 1:
            raise ValueError("max_instrument_weight must be in (0, 1]")
        # Same policy-owned ceiling the dense engine and the schema enforce.
        if not 0 < max_gross_exposure <= POLICY_MAX_GROSS_EXPOSURE:
            raise ValueError(f"max_gross_exposure must be in (0, {POLICY_MAX_GROSS_EXPOSURE}]")
        if not 1.0 <= target_gross_exposure <= POLICY_MAX_GROSS_EXPOSURE:
            raise ValueError(f"target_gross_exposure must be in [1.0, {POLICY_MAX_GROSS_EXPOSURE}]")
        if target_gross_exposure > 1.0 and target_gross_exposure > max_gross_exposure:
            raise ValueError(
                f"target_gross_exposure {target_gross_exposure} exceeds max_gross_exposure {max_gross_exposure}"
            )
        if max_open_positions < 1:
            raise ValueError("max_open_positions must be positive")
        if not simulator_version.strip():
            raise ValueError("simulator_version must be non-empty")
        # This engine is ONLY for barrier fill policies; next_open must stay on the dense
        # VectorBacktester so its digests/ledgers remain byte-identical (no shared code path
        # that could drift). Routing a next_open config here is a wiring error, not a run.
        if fill_policy not in BARRIER_FILL_POLICIES:
            raise ValueError(
                f"BarrierExitBacktester only serves barrier fill policies {sorted(BARRIER_FILL_POLICIES)}; "
                f"got {fill_policy!r} (next_open runs on VectorBacktester)"
            )
        if barrier_kind not in _BARRIER_KINDS:
            raise ValueError(f"barrier_kind must be one of {sorted(_BARRIER_KINDS)}; got {barrier_kind!r}")
        if not math.isfinite(barrier_width) or barrier_width <= 0:
            raise ValueError("barrier_width must be finite and positive")
        if max_holding_bars < 1:
            raise ValueError("max_holding_bars must be positive")
        if atr_period < 1:
            raise ValueError("atr_period must be positive")
        if not math.isfinite(chandelier_atr_mult) or chandelier_atr_mult <= 0:
            raise ValueError("chandelier_atr_mult must be finite and positive")

        self._price_basis = price_basis
        self._max_instrument_weight = float(max_instrument_weight)
        self._max_gross_exposure = float(max_gross_exposure)
        self._target_gross_exposure = float(target_gross_exposure)
        self._max_open_positions = int(max_open_positions)
        self._simulator_version = simulator_version
        self._fill_policy = fill_policy
        self._barrier_kind = barrier_kind
        self._barrier_width = float(barrier_width)
        self._max_holding_bars = int(max_holding_bars)
        self._atr_period = int(atr_period)
        self._chandelier_atr_mult = float(chandelier_atr_mult)

    @property
    def simulator_digest(self) -> str:
        payload = {
            "atr_period": self._atr_period,
            "barrier_kind": self._barrier_kind,
            "barrier_width": self._barrier_width,
            "chandelier_atr_mult": self._chandelier_atr_mult,
            "engine": _ENGINE_IDENTITY,
            "fill_policy": self._fill_policy,
            "max_gross_exposure": self._max_gross_exposure,
            "max_holding_bars": self._max_holding_bars,
            "max_instrument_weight": self._max_instrument_weight,
            "max_open_positions": self._max_open_positions,
            "price_basis": self._price_basis,
            "simulator_version": self._simulator_version,
            "target_gross_exposure": self._target_gross_exposure,
        }
        encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()

    # ------------------------------------------------------------------ run

    def run(
        self,
        *,
        data: MarketDataBatch,
        strategy: SignalStrategy,
        cost_model: CostModel,
    ) -> BacktestResult:
        signals = strategy.generate_signals(data)
        canonical_metadata = ("symbol", "asset_class", "venue", "available_time")
        required = {"signal_id", "strategy_version", "instrument_id", "event_time", "direction", "target_weight"}
        required |= set(canonical_metadata)
        missing = required.difference(signals.columns)
        if missing:
            raise ValueError(f"strategy output is missing columns: {sorted(missing)}")

        panel = data.frame.copy()
        for column in ("open_raw", "high_raw", "low_raw", "close_raw"):
            if column not in panel.columns:
                raise ValueError(f"barrier engine requires raw OHLC; missing {column!r}")
        panel["event_time"] = pd.to_datetime(panel["event_time"], utc=True)
        signals = signals.copy()
        signals["event_time"] = pd.to_datetime(signals["event_time"], utc=True)

        instrument_count = int(panel["instrument_id"].nunique())
        if instrument_count == 0:
            raise ValueError("backtest requires at least one instrument")
        # Candidate-side allocation, identical formula to the dense engine (design s3.3 /
        # issue #252): a fully-invested book of N names realizes gross ==
        # min(target_gross, N * max_instrument_weight); at target 1.0 it collapses to the
        # legacy min(1/N, cap). The per-instrument concentration cap still binds first.
        allocation_weight = min(self._target_gross_exposure / instrument_count, self._max_instrument_weight)

        feature_lookup = self._feature_lookup(signals)
        trades = self._collect_trades(signals, panel, feature_lookup)
        return self._book_portfolio(
            trades=trades,
            signals=signals,
            allocation_weight=allocation_weight,
            cost_model=cost_model,
            data=data,
            strategy=strategy,
        )

    # ------------------------------------------------------- exit mechanics

    @staticmethod
    def _feature_lookup(signals: pd.DataFrame) -> dict[tuple[str, pd.Timestamp], float]:
        if "feature_value" not in signals.columns:
            return {}
        return {
            (str(row.instrument_id), row.event_time): float(row.feature_value) if pd.notna(row.feature_value) else 0.0
            for row in signals.itertuples(index=False)
        }

    def _consistent_basis_frame(self, bars: pd.DataFrame, *, instrument_id: str) -> pd.DataFrame:
        """One instrument's OHLC driving frame, every column in ONE price basis (review F2).

        Mixing bases silently corrupts P&L: an adjusted-basis entry evaluated against raw
        barriers/ATR/exit prices books phantom trades across any split/dividend adjustment
        gap (reviewer repro: a flat instrument at 100 adjusted / 200 raw booked a fake
        take-profit on its entry bar). The rule is: barriers, ATR, exit prices, and the
        entry fill all live in ``self._price_basis``, never mixed.

        * ``raw``: the panel carries full raw OHLC — used directly.
        * ``adjusted``: the panel contract guarantees open/close_adjusted but not H/L. If
          ``high_adjusted``/``low_adjusted`` exist they are used; otherwise adjusted H/L are
          derived through the per-bar adjustment factor ``close_adjusted / close_raw``
          (corporate-action factors are per-bar constants). The derivation is validated
          against ``open_adjusted`` — if the panel's own adjusted open is inconsistent with
          that factor, the basis cannot be made consistent and the run FAILS CLOSED rather
          than booking mixed-basis fills.
        """

        index = pd.DatetimeIndex(bars["event_time"])
        if self._price_basis == "raw":
            return pd.DataFrame(
                {
                    "open": bars["open_raw"].to_numpy(dtype=float),
                    "high": bars["high_raw"].to_numpy(dtype=float),
                    "low": bars["low_raw"].to_numpy(dtype=float),
                    "close": bars["close_raw"].to_numpy(dtype=float),
                },
                index=index,
            )
        if {"high_adjusted", "low_adjusted"}.issubset(bars.columns):
            high = bars["high_adjusted"].to_numpy(dtype=float)
            low = bars["low_adjusted"].to_numpy(dtype=float)
        else:
            factor = bars["close_adjusted"].to_numpy(dtype=float) / bars["close_raw"].to_numpy(dtype=float)
            derived_open = bars["open_raw"].to_numpy(dtype=float) * factor
            if not np.allclose(bars["open_adjusted"].to_numpy(dtype=float), derived_open, rtol=1e-3, atol=1e-12):
                raise ValueError(
                    f"cannot derive a consistent adjusted high/low for {instrument_id!r}: the panel's "
                    "open_adjusted disagrees with the close-derived adjustment factor; supply "
                    "high_adjusted/low_adjusted columns or run with price_basis='raw' (fail-closed, "
                    "review F2 — the barrier engine never mixes price bases)"
                )
            high = bars["high_raw"].to_numpy(dtype=float) * factor
            low = bars["low_raw"].to_numpy(dtype=float) * factor
        return pd.DataFrame(
            {
                "open": bars["open_adjusted"].to_numpy(dtype=float),
                "high": high,
                "low": low,
                "close": bars["close_adjusted"].to_numpy(dtype=float),
            },
            index=index,
        )

    def _collect_trades(
        self,
        signals: pd.DataFrame,
        panel: pd.DataFrame,
        feature_lookup: dict[tuple[str, pd.Timestamp], float],
    ) -> list[_Trade]:
        # Import here so the module import graph stays free of the legacy simulator for any
        # caller that only touches the dense engine (keeps the optional-dep surface minimal).
        from src.backtesting.position_simulator import PositionSimulator, SimulatorConfig

        strategy_code = _BARRIER_KINDS[self._barrier_kind]

        trades: list[_Trade] = []
        signal_by_instrument = dict(iter(signals.groupby("instrument_id", sort=False)))
        for instrument_id, panel_group in panel.groupby("instrument_id", sort=False):
            bars = panel_group.sort_values("event_time").reset_index(drop=True)
            frame = self._consistent_basis_frame(bars, instrument_id=str(instrument_id))
            frame["_chandelier_atr"] = _wilder_atr(
                frame["high"].to_numpy(),
                frame["low"].to_numpy(),
                frame["close"].to_numpy(),
                self._atr_period,
            )
            event_times = list(frame.index)
            symbol = str(bars["symbol"].iloc[0])
            asset_class = str(bars["asset_class"].iloc[0])
            venue = str(bars["venue"].iloc[0])

            entries = self._entry_bars(signal_by_instrument.get(instrument_id), event_times)
            if not entries:
                continue

            config = SimulatorConfig(
                strategy=strategy_code,
                entry_threshold=0.0,
                barrier_width=self._barrier_width,
                max_horizon_bars=self._max_holding_bars,
                chandelier_atr_mult=self._chandelier_atr_mult,
                chandelier_atr_period=self._atr_period,
                fees_pct=0.0,  # costs are priced by the CostModel, not the legacy simulator
                slippage_model="none",
                include_funding_costs=False,
            )
            simulator = PositionSimulator(config)
            atr_values = frame["_chandelier_atr"].to_numpy(dtype=float)
            close_values = frame["close"].to_numpy(dtype=float)
            open_values = frame["open"].to_numpy(dtype=float)

            for bar_idx in range(len(frame)):
                current_time = event_times[bar_idx]
                entry = entries.get(bar_idx)
                if entry is not None:
                    sim_direction = _DIRECTION_TO_SIMULATOR[entry]
                    entry_price = float(open_values[bar_idx])
                    signal = {
                        "ticker": instrument_id,
                        "direction": sim_direction,
                        "platt_confidence": 1.0,
                        "timestamp": current_time,
                        "entry_price": entry_price,
                        "entry_bar_idx": bar_idx,
                    }
                    if strategy_code == "E_triple_barrier":
                        # Barrier levels fixed at entry from the PRIOR bar's ATR (knowable at
                        # entry, no look-ahead). Long: SL below / TP above; Short: inverse.
                        prior_atr = atr_values[bar_idx - 1] if bar_idx >= 1 else np.nan
                        if np.isfinite(prior_atr) and prior_atr > 0:
                            offset = self._barrier_width * float(prior_atr)
                            if sim_direction == "Long":
                                signal["stop_loss_price"] = entry_price - offset
                                signal["take_profit_price"] = entry_price + offset
                            else:
                                signal["stop_loss_price"] = entry_price + offset
                                signal["take_profit_price"] = entry_price - offset
                        else:
                            # No knowable volatility yet: horizon-only exit (SL/TP unreachable).
                            signal["stop_loss_price"] = 0.0 if sim_direction == "Long" else float("inf")
                            signal["take_profit_price"] = float("inf") if sim_direction == "Long" else 0.0
                    simulator.process_signal(signal)

                if strategy_code == "E_triple_barrier":
                    simulator.check_triple_barrier_exits({instrument_id: frame}, current_time, bar_idx)
                else:
                    simulator.check_chandelier_exits({instrument_id: frame}, current_time, bar_idx)

            # Any position still open at the horizon is liquidated at the final close
            # (terminal timeout), mirroring the dense engine's terminal liquidation so no
            # unrealized P&L silently vanishes with the instrument.
            if simulator.positions:
                simulator.close_all_positions({instrument_id: float(close_values[-1])}, event_times[-1])

            for closed in simulator.closed_trades:
                sign = 1.0 if closed.direction == "Long" else -1.0
                canonical_direction = "LONG" if sign > 0 else "SHORT"
                entry_ts = pd.Timestamp(closed.entry_time)
                exit_ts = pd.Timestamp(closed.exit_time)
                holding_days = (exit_ts - entry_ts).total_seconds() / 86_400.0
                price_return = float(closed.pnl_pct) / 100.0
                # Gap-through fill correction for the triple-barrier path (review F3). The
                # shared check_triple_barrier_exits close-only fallback fills AT the barrier
                # level, ignoring a bar that OPENS through it — an optimistic fill (entry 100,
                # SL 98, next open 90 booked -2% instead of ~-10%). The correction is applied
                # HERE, at the engine layer, so the shared simulator's semantics are unchanged
                # for its other consumers: if the exit bar opened through the barrier, the fill
                # is the gapped open, both directions (a stop through the open fills worse; a
                # limit through the open fills at the open's price improvement). fees_pct is 0
                # in this engine's SimulatorConfig, so pnl_pct is purely price-based and the
                # recomputation from prices is exact. Chandelier exits already gap-through
                # inside check_chandelier_exits and are not touched.
                if strategy_code == "E_triple_barrier" and closed.exit_reason in {"stop_loss", "take_profit"}:
                    barrier_level = float(closed.exit_price)
                    exit_bar_open = float(frame.at[exit_ts, "open"])
                    if closed.direction == "Long":
                        fill = (
                            min(exit_bar_open, barrier_level)
                            if closed.exit_reason == "stop_loss"
                            else max(exit_bar_open, barrier_level)
                        )
                        price_return = fill / float(closed.entry_price) - 1.0
                    else:
                        fill = (
                            max(exit_bar_open, barrier_level)
                            if closed.exit_reason == "stop_loss"
                            else min(exit_bar_open, barrier_level)
                        )
                        price_return = 1.0 - fill / float(closed.entry_price)
                trades.append(
                    _Trade(
                        instrument_id=str(instrument_id),
                        symbol=symbol,
                        asset_class=asset_class,
                        venue=venue,
                        signal_id=self._trade_signal_id(str(instrument_id), entry_ts),
                        strategy_version=str(bars.get("strategy_version", pd.Series(["barrier"])).iloc[0])
                        if "strategy_version" in bars
                        else "barrier",
                        direction=canonical_direction,
                        sign=sign,
                        entry_time=entry_ts,
                        exit_time=exit_ts,
                        price_return=price_return,
                        holding_days=holding_days,
                        feature_value=feature_lookup.get((str(instrument_id), entry_ts), 0.0),
                        exit_reason=str(closed.exit_reason),
                    )
                )
        return trades

    @staticmethod
    def _entry_bars(signal_group: pd.DataFrame | None, event_times: list[pd.Timestamp]) -> dict[int, str]:
        """Positional entry bars under the next_open convention.

        The strategy emits a dense target path (a held run of a nonzero target_weight
        between its own flat bars). Each 0 -> nonzero transition is one strategy-initiated
        entry DECISION; the engine drives the exit itself and ignores the strategy's
        baked-in exit. Under next_open the fill is the NEXT bar's open, so a decision at
        bar T enters at bar T+1.
        """

        if signal_group is None or signal_group.empty:
            return {}
        by_time = {
            row.event_time: float(row.target_weight)
            for row in signal_group.sort_values("event_time").itertuples(index=False)
        }
        entries: dict[int, str] = {}
        prev_sign = 0
        for idx, event_time in enumerate(event_times):
            weight = by_time.get(event_time, 0.0)
            sign = 0 if weight == 0.0 else (1 if weight > 0 else -1)
            if sign != 0 and prev_sign == 0:
                fill_idx = idx + 1  # next_open
                if fill_idx < len(event_times):
                    entries[fill_idx] = "LONG" if sign > 0 else "SHORT"
            prev_sign = sign
        return entries

    @staticmethod
    def _trade_signal_id(instrument_id: str, entry_time: pd.Timestamp) -> str:
        payload = f"barrier|{instrument_id}|{entry_time.isoformat()}"
        return hashlib.sha256(payload.encode()).hexdigest()[:24]

    # -------------------------------------------------------- portfolio book


    def _book_portfolio(
        self,
        *,
        trades: list[_Trade],
        signals: pd.DataFrame,
        allocation_weight: float,
        cost_model: CostModel,
        data: MarketDataBatch,
        strategy: SignalStrategy,
    ) -> BacktestResult:
        component_columns = [
            "ledger_id",
            "signal_id",
            "strategy_version",
            "instrument_id",
            "asset_class",
            "venue",
            "instrument_type",
            "event_time",
            "entry_event_time",
            "component",
            "direction",
            "target_weight",
            "turnover",
            "portfolio_exposure",
            "holding_days",
            "gross_return",
            "transaction_cost",
            "carry_cost",
            "net_return",
        ]
        # Pass 1 — assemble the ledger with carry pending (0.0). Margin carry needs the
        # standing gross per entry cohort, and that gross is reconstructed from the ledger
        # ITSELF by the gate's own algorithm (review F1), so the rows must exist first.
        rows: list[dict] = []
        outcome_rows: list[dict] = []
        for trade in trades:
            instrument_type = cost_model.instrument_type(instrument_id=trade.instrument_id, venue=trade.venue)
            exposure = trade.sign * allocation_weight
            transaction = cost_model.transaction_cost(
                instrument_id=trade.instrument_id, venue=trade.venue, turnover=allocation_weight
            )
            gross_return = allocation_weight * trade.price_return
            base = {
                "signal_id": trade.signal_id,
                "strategy_version": trade.strategy_version,
                "instrument_id": trade.instrument_id,
                "asset_class": trade.asset_class,
                "venue": trade.venue,
                "instrument_type": instrument_type,
                "entry_event_time": trade.entry_time,
                "direction": trade.direction,
                "target_weight": trade.sign,
            }
            # EXECUTION (entry): only the entry-side transaction cost is booked, at the
            # entry bar. No trade outcome is booked here.
            rows.append(
                {
                    **base,
                    "ledger_id": f"{trade.signal_id}:execution",
                    "component": "EXECUTION",
                    "event_time": trade.entry_time,
                    "turnover": allocation_weight,
                    "portfolio_exposure": exposure,
                    "holding_days": 0.0,
                    "gross_return": 0.0,
                    "transaction_cost": transaction,
                    "carry_cost": 0.0,
                    "net_return": -transaction,
                }
            )
            # REALIZATION (exit): the realized return lands on the actual exit bar, with the
            # closing transaction and (pass 2) the holding-interval carry.
            rows.append(
                {
                    **base,
                    "ledger_id": f"{trade.signal_id}:realization",
                    "component": "REALIZATION",
                    "event_time": trade.exit_time,
                    "turnover": allocation_weight,
                    "portfolio_exposure": exposure,
                    "holding_days": trade.holding_days,
                    "gross_return": gross_return,
                    "transaction_cost": transaction,
                    "carry_cost": 0.0,
                    "net_return": gross_return - transaction,
                }
            )
            outcome_rows.append(
                {
                    "signal_id": trade.signal_id,
                    "strategy_version": trade.strategy_version,
                    "instrument_id": trade.instrument_id,
                    "asset_class": trade.asset_class,
                    "venue": trade.venue,
                    "instrument_type": instrument_type,
                    "event_time": trade.exit_time,
                    "entry_event_time": trade.entry_time,
                    "direction": trade.direction,
                    "target_weight": trade.sign,
                    "feature_value": trade.feature_value,
                    "exit_reason": trade.exit_reason,
                    "allocation_weight": allocation_weight,
                    "standing_gross": 0.0,
                    "turnover": allocation_weight,
                    "portfolio_exposure": exposure,
                    "holding_days": trade.holding_days,
                    "gross_return": gross_return,
                    "transaction_cost": 2.0 * transaction,
                    "carry_cost": 0.0,
                    "net_return": gross_return - 2.0 * transaction,
                }
            )

        portfolio_ledger = (
            pd.DataFrame(rows, columns=component_columns).sort_values(["event_time", "ledger_id"], ignore_index=True)
            if rows
            else pd.DataFrame(columns=component_columns)
        )
        outcomes = (
            pd.DataFrame(outcome_rows).sort_values(["event_time", "signal_id"], ignore_index=True)
            if outcome_rows
            else pd.DataFrame()
        )

        if rows:
            # Pass 2 — standing gross from the gate's own reconstruction, then carry.
            gross_by_cohort = self._gate_standing_gross(portfolio_ledger)
            # Fail-closed leverage reconciliation (issue #252): a reconstructed standing gross
            # above the configured target is rejected here, before any evidence is booked —
            # the engine-side twin of the gate's realized-vs-target check, now on the SAME
            # reconstruction the gate will run.
            for cohort, standing in gross_by_cohort.items():
                if standing > self._target_gross_exposure + 1e-9:
                    raise ValueError(
                        f"reconstructed standing gross {standing:.6f} at {cohort.isoformat()} exceeds "
                        f"target_gross_exposure {self._target_gross_exposure}"
                    )
            carry_by_signal: dict[str, float] = {}
            standing_by_signal: dict[str, float] = {}
            realization_mask = portfolio_ledger["component"] == "REALIZATION"
            for idx in portfolio_ledger.index[realization_mask]:
                cohort = portfolio_ledger.at[idx, "entry_event_time"]
                standing = gross_by_cohort.get(cohort, abs(float(portfolio_ledger.at[idx, "portfolio_exposure"])))
                carry = cost_model.carry_cost(
                    instrument_id=str(portfolio_ledger.at[idx, "instrument_id"]),
                    venue=str(portfolio_ledger.at[idx, "venue"]),
                    exposure=float(portfolio_ledger.at[idx, "portfolio_exposure"]),
                    holding_days=float(portfolio_ledger.at[idx, "holding_days"]),
                    gross_exposure=standing,
                )
                portfolio_ledger.at[idx, "carry_cost"] = carry
                portfolio_ledger.at[idx, "net_return"] = (
                    float(portfolio_ledger.at[idx, "gross_return"])
                    - float(portfolio_ledger.at[idx, "transaction_cost"])
                    - carry
                )
                carry_by_signal[str(portfolio_ledger.at[idx, "signal_id"])] = carry
                standing_by_signal[str(portfolio_ledger.at[idx, "signal_id"])] = standing
            outcomes["carry_cost"] = outcomes["signal_id"].map(carry_by_signal).fillna(0.0)
            outcomes["standing_gross"] = outcomes["signal_id"].map(standing_by_signal).fillna(0.0)
            outcomes["net_return"] = outcomes["gross_return"] - outcomes["transaction_cost"] - outcomes["carry_cost"]

        if rows:
            event_index = pd.DatetimeIndex(sorted(portfolio_ledger["event_time"].unique()))
            portfolio_returns = (
                portfolio_ledger.groupby("event_time")["net_return"].sum().reindex(event_index, fill_value=0.0)
            )
        else:
            event_index = pd.DatetimeIndex([], tz="UTC")
            portfolio_returns = pd.Series(dtype="float64")
        portfolio_returns.name = "portfolio_return"
        # Self-financed flat-cash baseline (the book_executed_ledger convention): keeps a
        # barrier run's absolute metrics directly comparable to the ledger-replay reference.
        benchmark_returns = pd.Series(0.0, index=event_index, name="benchmark_return")

        return BacktestResult(
            signals=signals,
            outcomes=outcomes,
            portfolio_returns=portfolio_returns,
            benchmark_returns=benchmark_returns,
            data_snapshot_id=data.snapshot_id,
            data_content_digest=data.content_digest,
            portfolio_ledger=portfolio_ledger,
            benchmark_ledger=pd.DataFrame(),
            strategy_digest=strategy.strategy_digest,
            simulator_digest=self.simulator_digest,
            cost_policy_digest=cost_model.policy_digest,
            cost_stress_multiplier=cost_model.stress_multiplier,
            baseline_id="self_financed_cash",
        )
