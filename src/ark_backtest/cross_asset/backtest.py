"""Chronological reference backtester for the canonical backtest package."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

import pandas as pd

from src.ark_quant.cross_asset.config import IMPLEMENTED_FILL_POLICIES, POLICY_MAX_GROSS_EXPOSURE
from src.ark_quant.cross_asset.contracts import (
    Backtester,
    BacktestResult,
    CostModel,
    InstrumentType,
    MarketDataBatch,
    SignalStrategy,
)


@dataclass(frozen=True)
class InstrumentCosts:
    """Cost assumptions for one exact venue contract.

    Carry fields are contract constrained: funding exists only on perpetuals,
    while borrow exists only on equities. Invalid combinations fail at model
    construction instead of being silently charged to the wrong instrument.
    Margin interest is the financing cost of the leveraged (gross > 1) fraction
    on cash-margin contracts (spot/equity); perpetuals finance leverage through
    funding, so margin interest on a perpetual fails closed at construction.
    """

    venue: str
    instrument_type: InstrumentType
    commission_bps_per_side: float = 0.0
    half_spread_bps: float = 0.0
    slippage_bps: float = 0.0
    funding_bps_per_day: float = 0.0
    short_borrow_bps_annual: float = 0.0
    margin_interest_bps_annual: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.venue, str) or not self.venue.strip():
            raise ValueError("instrument cost venue must be non-empty")
        if self.instrument_type not in {"spot", "perpetual", "equity"}:
            raise ValueError(f"unsupported instrument_type {self.instrument_type!r}")
        values = (
            self.commission_bps_per_side,
            self.half_spread_bps,
            self.slippage_bps,
            self.funding_bps_per_day,
            self.short_borrow_bps_annual,
            self.margin_interest_bps_annual,
        )
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("cost assumptions must be finite and non-negative")
        if self.instrument_type != "perpetual" and self.funding_bps_per_day != 0.0:
            raise ValueError("funding is valid only for a perpetual instrument")
        if self.instrument_type != "equity" and self.short_borrow_bps_annual != 0.0:
            raise ValueError("borrow is valid only for an equity instrument")
        if self.instrument_type == "perpetual" and self.margin_interest_bps_annual != 0.0:
            raise ValueError("margin interest is valid only for a cash-margin (spot/equity) instrument")

    @property
    def one_way_bps(self) -> float:
        return self.commission_bps_per_side + self.half_spread_bps + self.slippage_bps


class InstrumentCostModel(CostModel):
    """Fail-closed cost adapter keyed by exact stable instrument ID."""

    def __init__(
        self,
        *,
        costs: dict[str, InstrumentCosts],
        stress_multiplier: float = 1.0,
    ) -> None:
        if not costs:
            raise ValueError("at least one instrument cost is required")
        if any(not isinstance(instrument_id, str) or not instrument_id.strip() for instrument_id in costs):
            raise ValueError("instrument cost keys must be non-empty stable IDs")
        if not math.isfinite(stress_multiplier) or stress_multiplier < 1.0:
            raise ValueError("cost stress_multiplier must be finite and >= 1")
        self._costs = dict(costs)
        self._stress_multiplier = float(stress_multiplier)

    @property
    def policy_digest(self) -> str:
        payload = {instrument_id: asdict(costs) for instrument_id, costs in sorted(self._costs.items())}
        encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()

    @property
    def stress_multiplier(self) -> float:
        return self._stress_multiplier

    def _resolve(self, *, instrument_id: str, venue: str) -> InstrumentCosts:
        if instrument_id not in self._costs:
            raise ValueError(f"missing cost model for instrument {instrument_id!r}")
        assumptions = self._costs[instrument_id]
        if venue != assumptions.venue:
            raise ValueError(
                f"venue mismatch for instrument {instrument_id!r}: data={venue!r}, costs={assumptions.venue!r}"
            )
        return assumptions

    def instrument_type(self, *, instrument_id: str, venue: str) -> InstrumentType:
        return self._resolve(instrument_id=instrument_id, venue=venue).instrument_type

    def transaction_cost(self, *, instrument_id: str, venue: str, turnover: float) -> float:
        assumptions = self._resolve(instrument_id=instrument_id, venue=venue)
        turnover_value = float(turnover)
        if not math.isfinite(turnover_value) or turnover_value < 0.0:
            raise ValueError("turnover must be finite and non-negative")
        return turnover_value * assumptions.one_way_bps / 10_000.0

    def carry_cost(
        self,
        *,
        instrument_id: str,
        venue: str,
        exposure: float,
        holding_days: float,
        gross_exposure: float | None = None,
        free_carry: bool = False,
    ) -> float:
        assumptions = self._resolve(instrument_id=instrument_id, venue=venue)
        exposure_value = float(exposure)
        holding_days_value = float(holding_days)
        if not math.isfinite(exposure_value):
            raise ValueError("exposure must be finite")
        if not math.isfinite(holding_days_value) or holding_days_value < 0.0:
            raise ValueError("holding_days must be finite and non-negative")
        # Free carry (issue #264): the risk-matched benchmark finances its gross-matched book
        # FULLY costlessly — funding and borrow, like margin (earlier review review F2), accrue to the
        # CANDIDATE book only. The benchmark's equal-split-among-active composition is
        # presence-based, so a funding/borrow-charging benchmark holds a REAL share of gross in
        # any leg the candidate holds at epsilon weight and pays REAL funding/borrow at that
        # leg's DECLARED rate — the carry analogue of the free-rebalance/free-financing rules
        # (a strategy author's declared-carry-rate edit vector: reviewer repro swung sharpe_delta
        # 2.664885 at gross 1 from one epsilon leg's funding_bps_per_day). A costlessly financed
        # benchmark is strictly HARDER to beat, so the delta floor only tightens (fail-closed,
        # same doctrine as earlier review free rebalance and earlier review free financing), and no declared
        # carry-rate edit can reach the paired delta through the benchmark's book. This zeroes
        # funding/borrow/margin all at once and subsumes the earlier review gross_exposure=1.0 margin
        # zeroing; the candidate book (free_carry=False, the strict default) is untouched.
        if free_carry:
            return 0.0
        # A lone position finances itself, so its gross basis defaults to its own
        # magnitude; the backtester supplies the portfolio gross so the borrowed
        # (gross > 1) fraction is attributed to each instrument by exposure share.
        gross_value = abs(exposure_value) if gross_exposure is None else float(gross_exposure)
        if not math.isfinite(gross_value) or gross_value < 0.0:
            raise ValueError("gross_exposure must be finite and non-negative")
        funding = abs(exposure_value) * holding_days_value * assumptions.funding_bps_per_day / 10_000.0
        borrow = (
            max(-exposure_value, 0.0) * holding_days_value / 365.25 * assumptions.short_borrow_bps_annual / 10_000.0
        )
        # Margin interest accrues on the leveraged fraction of the book, max(gross - 1, 0),
        # apportioned to this instrument by its share of gross. Perpetuals never reach
        # here with a non-zero rate (forbidden at construction) — they finance via funding.
        borrowed_fraction = max(gross_value - 1.0, 0.0)
        margin = 0.0
        if borrowed_fraction > 0.0 and gross_value > 0.0:
            exposure_share = abs(exposure_value) / gross_value
            margin = (
                borrowed_fraction
                * exposure_share
                * holding_days_value
                / 365.25
                * assumptions.margin_interest_bps_annual
                / 10_000.0
            )
        return funding + borrow + margin


class VectorBacktester(Backtester):
    """Dense-target reference simulator on a common realization-time clock.

    Every strategy must emit exactly one target row per input bar. Capital is
    allocated against the complete instrument universe, so a closed exchange
    does not implicitly redistribute its sleeve to a continuously traded asset.
    """

    def __init__(
        self,
        *,
        price_basis: str = "adjusted",
        max_instrument_weight: float = 1.0,
        max_gross_exposure: float = 1.0,
        target_gross_exposure: float = 1.0,
        max_open_positions: int = 10_000,
        simulator_version: str = "cross-asset-vector-v1",
        fill_policy: str = "next_open",
    ) -> None:
        if price_basis not in {"raw", "adjusted"}:
            raise ValueError("price_basis must be 'raw' or 'adjusted'")
        if not 0 < max_instrument_weight <= 1:
            raise ValueError("max_instrument_weight must be in (0, 1]")
        # Policy-owned ceiling (design §3.3): the backtester bound mirrors the schema's
        # POLICY_MAX_GROSS_EXPOSURE so a leveraged run above the code-versioned cap is
        # rejected at the same boundary the config schema rejects it.
        if not 0 < max_gross_exposure <= POLICY_MAX_GROSS_EXPOSURE:
            raise ValueError(f"max_gross_exposure must be in (0, {POLICY_MAX_GROSS_EXPOSURE}]")
        # Candidate-side leverage target (design §3.3, issue #252): the gross the book scales its
        # equal-weight allocation TOWARD. Default 1.0 is the unlevered book, where the allocation
        # formula collapses to the legacy `min(1/N, max_instrument_weight)` (byte-identical). The
        # engine bound mirrors the schema exactly (earlier review review F4): [1.0, POLICY_MAX] — a
        # sub-1 target (de-levering) is a different, undesigned semantics and is rejected at both
        # boundaries rather than silently accepted here only. A genuine leverage target (> 1) may
        # not exceed the policy CAP — the cap stays a pure ceiling an unlevered candidate is
        # invariant to (earlier review). At target 1.0 the cap may sit anywhere (incl. below 1.0), so
        # the cap comparison only constrains an actually-levered book.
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
        # Fill-policy enum plumbing (design §3.4, issue #227): the engine itself only
        # implements next_open today; the barrier/trailing engine is a separate
        # milestone. A config that selects a schema-valid but unimplemented fill
        # policy must fail loudly right here, at engine construction, rather than
        # silently running as if it were next_open.
        if fill_policy not in IMPLEMENTED_FILL_POLICIES:
            raise ValueError(
                f"fill_policy {fill_policy!r} has no implemented simulator engine yet "
                f"(implemented: {sorted(IMPLEMENTED_FILL_POLICIES)}); the barrier/trailing "
                "engine is a separate milestone (design note s3.4) and this is schema/digest "
                "plumbing only"
            )
        self._price_basis = price_basis
        self._open_column = f"open_{price_basis}"
        self._max_instrument_weight = float(max_instrument_weight)
        self._max_gross_exposure = float(max_gross_exposure)
        self._target_gross_exposure = float(target_gross_exposure)
        self._max_open_positions = int(max_open_positions)
        self._simulator_version = simulator_version
        self._fill_policy = fill_policy

    @property
    def simulator_digest(self) -> str:
        payload = {
            "engine": "ark_backtest.cross_asset.VectorBacktester",
            "fill_policy": self._fill_policy,
            "max_gross_exposure": self._max_gross_exposure,
            "max_instrument_weight": self._max_instrument_weight,
            "max_open_positions": self._max_open_positions,
            "price_basis": self._price_basis,
            "simulator_version": self._simulator_version,
            "target_gross_exposure": self._target_gross_exposure,
        }
        encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()

    def run(
        self,
        *,
        data: MarketDataBatch,
        strategy: SignalStrategy,
        cost_model: CostModel,
    ) -> BacktestResult:
        signals = strategy.generate_signals(data)
        canonical_metadata = ("symbol", "asset_class", "venue", "available_time")
        required_signal_columns = {
            "instrument_id",
            "event_time",
            *canonical_metadata,
        }
        missing_signal_columns = required_signal_columns.difference(signals.columns)
        if missing_signal_columns:
            raise ValueError(f"strategy output is missing columns: {sorted(missing_signal_columns)}")
        bars = data.frame[["instrument_id", "event_time", *canonical_metadata, self._open_column]].copy()
        bar_keys = pd.MultiIndex.from_frame(bars[["instrument_id", "event_time"]])
        signal_keys = pd.MultiIndex.from_frame(signals[["instrument_id", "event_time"]])
        if signal_keys.has_duplicates:
            raise ValueError("strategy emitted duplicate instrument/event-time targets")
        if len(signal_keys) != len(bar_keys) or set(signal_keys) != set(bar_keys):
            raise ValueError("strategy must emit exactly one dense target for every market bar")

        ledger = signals.merge(
            bars,
            on=["instrument_id", "event_time"],
            validate="one_to_one",
            suffixes=("_signal", "_market"),
        )
        for column in canonical_metadata:
            signal_column = f"{column}_signal"
            market_column = f"{column}_market"
            if not ledger[signal_column].equals(ledger[market_column]):
                raise ValueError(f"strategy {column} does not match authoritative market data")
            ledger[column] = ledger[market_column]
        ledger = ledger.drop(
            columns=[f"{column}_{source}" for column in canonical_metadata for source in ("signal", "market")]
        )
        ledger = ledger.sort_values(["instrument_id", "event_time"]).reset_index(drop=True)
        ledger = ledger.rename(columns={self._open_column: "execution_open"})
        try:
            target_weights = ledger["target_weight"].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("strategy target_weight values must be numeric") from exc
        if not pd.Series(target_weights).map(math.isfinite).all() or (abs(target_weights) > 1.0).any():
            raise ValueError("strategy target_weight values must be finite and in [-1, 1]")
        ledger["target_weight"] = target_weights

        instrument_count = int(ledger["instrument_id"].nunique())
        if instrument_count == 0:
            raise ValueError("backtest requires at least one instrument")
        # Candidate-side leverage (design §3.3, issue #252). The equal-weight base allocation is
        # 1/N; a leverage TARGET scales it toward `target_gross_exposure` so a fully-invested book
        # of N names realizes gross == min(target_gross_exposure, N * max_instrument_weight). At
        # the default target of 1.0 this collapses to `min(1/N, max_instrument_weight)` bit-for-bit
        # (the legacy formula) so every unlevered config produces byte-identical ledgers. The
        # per-instrument concentration cap (max_instrument_weight <= 1) still binds first, so a
        # single-name book can never exceed 1x (it stays intentionally un-passable, issue #252
        # design input 1) and leverage is a genuinely multi-instrument capability.
        allocation_weight = min(self._target_gross_exposure / instrument_count, self._max_instrument_weight)
        ledger["allocation_weight"] = allocation_weight

        grouped = ledger.groupby("instrument_id", sort=False)
        ledger["instrument_type"] = [
            cost_model.instrument_type(instrument_id=instrument_id, venue=venue)
            for instrument_id, venue in zip(
                ledger["instrument_id"],
                ledger["venue"],
                strict=True,
            )
        ]
        ledger["next_open"] = grouped["execution_open"].shift(-1)
        ledger["return_event_time"] = grouped["event_time"].shift(-1)
        ledger["prior_target_weight"] = grouped["target_weight"].shift(1).fillna(0.0)
        ledger["turnover"] = (ledger["target_weight"] - ledger["prior_target_weight"]).abs() * allocation_weight
        ledger["portfolio_exposure"] = ledger["target_weight"] * allocation_weight
        instrument_first_seen = ledger.groupby("instrument_id")["event_time"].min()
        instrument_last_seen = ledger.groupby("instrument_id")["event_time"].max()
        target_panel = (
            ledger.pivot(index="event_time", columns="instrument_id", values="target_weight").sort_index().ffill()
        )
        # ffill legitimately bridges an instrument's intra-life calendar gaps (a closed
        # equity session over a weekend), but a delisted instrument's weight must NOT
        # persist past its final observed bar: a vanished instrument holds nothing.
        for instrument_id in target_panel.columns:
            within_life = (target_panel.index >= instrument_first_seen[instrument_id]) & (
                target_panel.index <= instrument_last_seen[instrument_id]
            )
            target_panel.loc[~within_life, instrument_id] = 0.0
        target_panel = target_panel.fillna(0.0)
        gross_by_event = target_panel.abs().sum(axis=1) * allocation_weight
        # Standing portfolio gross during each holding interval, keyed by the entry bar.
        # Margin interest is financed against this gross (max(gross - 1, 0)); at a cap of
        # 1.0 it is structurally zero, but the plumbing carries through for the cap raise.
        ledger["event_gross"] = ledger["event_time"].map(gross_by_event).fillna(0.0)
        positions_by_event = (target_panel != 0.0).sum(axis=1)
        if (gross_by_event > self._max_gross_exposure + 1e-12).any():
            raise ValueError("strategy exceeds max_gross_exposure")
        # Fail-closed leverage reconciliation (issue #252): realized standing gross must reconcile
        # against the CONFIGURED leverage target — a book can never realize more gross than it
        # targeted. This holds by construction (allocation_weight <= target_gross_exposure / N,
        # so gross_by_event <= target_gross_exposure), but is asserted so a future allocation
        # change that silently over-levers fails closed here rather than shipping inflated
        # evidence, mirroring the holding_days identity guard. At the default target of 1.0 it is
        # equivalent to (but never looser than) the historical implicit gross <= 1 bound.
        if (gross_by_event > self._target_gross_exposure + 1e-12).any():
            raise ValueError("strategy exceeds target_gross_exposure")
        if (positions_by_event > self._max_open_positions).any():
            raise ValueError("strategy exceeds max_open_positions")
        ledger["gross_return"] = ledger["portfolio_exposure"] * (
            ledger["next_open"] / ledger["execution_open"] - 1.0
        ).fillna(0.0)
        holding_days = (ledger["return_event_time"] - ledger["event_time"]).dt.total_seconds().fillna(0.0) / 86_400.0
        ledger["holding_days"] = holding_days
        ledger["transaction_cost"] = [
            cost_model.transaction_cost(
                instrument_id=instrument_id,
                venue=venue,
                turnover=turnover,
            )
            for instrument_id, venue, turnover in zip(
                ledger["instrument_id"],
                ledger["venue"],
                ledger["turnover"],
                strict=True,
            )
        ]
        ledger["carry_cost"] = [
            cost_model.carry_cost(
                instrument_id=instrument_id,
                venue=venue,
                exposure=exposure,
                holding_days=days,
                gross_exposure=event_gross,
            )
            for instrument_id, venue, exposure, days, event_gross in zip(
                ledger["instrument_id"],
                ledger["venue"],
                ledger["portfolio_exposure"],
                holding_days,
                ledger["event_gross"],
                strict=True,
            )
        ]
        ledger["net_return"] = ledger["gross_return"] - ledger["transaction_cost"] - ledger["carry_cost"]

        event_index = pd.DatetimeIndex(sorted(ledger["event_time"].unique()))
        global_last_event = event_index[-1] if len(event_index) else None
        # An instrument whose final observed bar precedes the global horizon while it still
        # holds a position must be liquidated explicitly. Otherwise its terminal bar books a
        # fillna(0) forward return, the closing turnover is never charged, and the position's
        # P&L silently vanishes with the instrument.
        instrument_final_bar = ledger["event_time"] == ledger["instrument_id"].map(instrument_last_seen)
        terminal_mask = instrument_final_bar & (ledger["target_weight"] != 0.0)
        if global_last_event is not None:
            terminal_mask &= ledger["event_time"] < global_last_event
        else:
            terminal_mask &= False
        ledger["terminal_turnover"] = 0.0
        ledger.loc[terminal_mask, "terminal_turnover"] = (
            ledger.loc[terminal_mask, "target_weight"].abs() * allocation_weight
        )
        ledger["terminal_transaction_cost"] = 0.0
        if terminal_mask.any():
            ledger.loc[terminal_mask, "terminal_transaction_cost"] = [
                cost_model.transaction_cost(instrument_id=instrument_id, venue=venue, turnover=turnover)
                for instrument_id, venue, turnover in zip(
                    ledger.loc[terminal_mask, "instrument_id"],
                    ledger.loc[terminal_mask, "venue"],
                    ledger.loc[terminal_mask, "terminal_turnover"],
                    strict=True,
                )
            ]
        terminal_transaction_at_execution = ledger.groupby("event_time")["terminal_transaction_cost"].sum()

        gross_at_realization = ledger.groupby("return_event_time", dropna=True)["gross_return"].sum()
        carry_at_realization = ledger.groupby("return_event_time", dropna=True)["carry_cost"].sum()
        transaction_at_execution = ledger.groupby("event_time")["transaction_cost"].sum()
        portfolio_returns = (
            gross_at_realization.reindex(event_index, fill_value=0.0)
            - carry_at_realization.reindex(event_index, fill_value=0.0)
            - transaction_at_execution.reindex(event_index, fill_value=0.0)
            - terminal_transaction_at_execution.reindex(event_index, fill_value=0.0)
        )
        portfolio_returns.name = "portfolio_return"
        # Risk-matched baseline (design §3.3, reworked twice under earlier review review):
        # the benchmark targets the candidate's REALIZED gross exposure — never the
        # configured cap (round 1: cap-scaling let a config edit alone lever ONLY the
        # benchmark, charge it alone the margin-carry drag, and inflate the paired Sharpe
        # delta with a bit-identical candidate). The gross is allocated equally across the
        # candidate's standing ACTIVE names on the ffilled panel basis (round 2): splitting
        # it over the instruments WITH A BAR at each event concentrated the whole book onto
        # the 24/7 leg every weekend on mixed calendars and charged every re-split as real
        # turnover (57x transaction drag on honest buy-and-hold), and re-scaling every leg
        # with a churning gross let declared costs on a leg the candidate never trades bleed
        # into the delta. Equal-weight-among-active from the same delist-zeroed ffilled
        # target_panel that produces event_gross keeps every invariant at once: a constant
        # standing book yields ZERO post-entry benchmark turnover on any calendar, a leg the
        # candidate holds constant stays constant in the benchmark (its declared costs cancel
        # in the paired delta), gross never concentrates onto the trading subset, the delta
        # stays cap-knob-invariant, and a genuinely levered candidate (future engine
        # capability) still gets a benchmark financed against the SAME gross basis
        # (ledger["event_gross"]) the candidate's own carry uses. Instruments the candidate
        # holds at zero stay out of the benchmark book; each instrument keeps its weight
        # between its own bars. gross > 0 implies at least one active name, so the 0/0 case
        # (flat book) is the only NaN and maps to weight 0.
        benchmark_scale_by_event = (gross_by_event / positions_by_event).fillna(0.0)
        row_active = ledger["target_weight"] != 0.0
        benchmark_weight = ledger["event_time"].map(benchmark_scale_by_event).fillna(0.0).where(row_active, 0.0)
        benchmark_rows = benchmark_weight * (ledger["next_open"] / ledger["execution_open"] - 1.0).fillna(0.0)
        benchmark_gross = benchmark_rows.groupby(ledger["return_event_time"], dropna=True).sum()
        # Free rebalance (earlier review review round 3): the benchmark pays real transaction costs
        # at ENTRY (its first position in each instrument) and TERMINAL LIQUIDATION only; the
        # re-scaling turnover its gross-tracking induces between them is costless. Charging
        # "realistic" rebalance costs is what opens the declared-cost vector: whenever the
        # candidate re-sizes a leg PARTIALLY (N constant, gross moving — any vol-targeting
        # book), gross/N moves on every active leg, so a benchmark that pays for those trades
        # bleeds the declared costs of legs the candidate never touches into the paired delta
        # (reviewer repros: +1.816 delta from a declared-cost edit on an untraded leg; +0.25
        # organic bias at example-config costs). For a gate baseline the fail-closed choice is
        # the opposite: a costlessly-rebalancing benchmark is strictly HARDER to beat, so the
        # delta floor only tightens, and no declared-cost edit can reach the benchmark through
        # trades the candidate never made. The turnover column carries only the costed trades
        # (entry/terminal) so the promotion gate's cost recomputation stays exact.
        benchmark_active = benchmark_weight != 0.0
        benchmark_entry = benchmark_active & (
            benchmark_active.astype(int).groupby(ledger["instrument_id"]).cumsum() == 1
        )
        benchmark_turnover = benchmark_weight.abs().where(benchmark_entry, 0.0)
        benchmark_transaction_rows = [
            cost_model.transaction_cost(
                instrument_id=instrument_id,
                venue=venue,
                turnover=turnover,
            )
            for instrument_id, venue, turnover in zip(
                ledger["instrument_id"],
                ledger["venue"],
                benchmark_turnover,
                strict=True,
            )
        ]
        # Free carry (issue #264 — generalizes earlier review review F2 free financing from margin to
        # ALL carry): the benchmark finances its gross-matched book FULLY costlessly; funding,
        # borrow, AND margin interest are charged to the CANDIDATE book only. The benchmark's
        # equal-split-among-active composition is presence-based, so a carry-charging benchmark
        # holds a REAL share of gross in any leg the candidate holds at epsilon weight and pays
        # REAL funding/borrow at that leg's DECLARED rate — the funding/borrow analogue of the
        # earlier review round-2 declared-cost vector (earlier review zeroed only the margin term via
        # gross_exposure=1.0, so funding/borrow remained a declared-carry-rate edit vector:
        # reviewer repro swung sharpe_delta 2.664885 at gross 1 from one epsilon perp leg's
        # funding_bps_per_day, crossing the 0.20 floor). A costlessly financed benchmark is
        # strictly HARDER to beat, so the delta floor only tightens (fail-closed, same doctrine
        # as free rebalance and free financing), and no declared carry-rate edit can reach the
        # paired delta through the benchmark's book. free_carry=True zeroes funding/borrow/margin
        # all at once (subsuming the former gross_exposure=1.0 margin zeroing). A spot-only book
        # with zero funding/borrow/margin stays byte-identical; a perp/short book re-baselines
        # (funding/borrow was charged at every gross — disclosed, tighten-direction).
        benchmark_carry_rows = [
            cost_model.carry_cost(
                instrument_id=instrument_id,
                venue=venue,
                exposure=exposure,
                holding_days=days,
                free_carry=True,
            )
            for instrument_id, venue, exposure, days in zip(
                ledger["instrument_id"],
                ledger["venue"],
                benchmark_weight,
                holding_days,
                strict=True,
            )
        ]
        benchmark_transaction = (
            pd.Series(
                benchmark_transaction_rows,
                index=ledger.index,
            )
            .groupby(ledger["event_time"])
            .sum()
        )
        benchmark_carry = (
            pd.Series(
                benchmark_carry_rows,
                index=ledger.index,
            )
            .groupby(ledger["return_event_time"], dropna=True)
            .sum()
        )
        # The equal-weight baseline holds every instrument, so it too must liquidate a
        # delisted name at its final observed bar rather than silently drop its exposure.
        benchmark_terminal_mask = instrument_final_bar.copy()
        if global_last_event is not None:
            benchmark_terminal_mask &= ledger["event_time"] < global_last_event
        else:
            benchmark_terminal_mask &= False
        benchmark_terminal_rows = [
            cost_model.transaction_cost(instrument_id=instrument_id, venue=venue, turnover=weight)
            if is_terminal
            else 0.0
            for instrument_id, venue, weight, is_terminal in zip(
                ledger["instrument_id"],
                ledger["venue"],
                benchmark_weight,
                benchmark_terminal_mask,
                strict=True,
            )
        ]
        benchmark_terminal_transaction = (
            pd.Series(benchmark_terminal_rows, index=ledger.index).groupby(ledger["event_time"]).sum()
        )
        benchmark_returns = (
            benchmark_gross.reindex(event_index, fill_value=0.0)
            - benchmark_carry.reindex(event_index, fill_value=0.0)
            - benchmark_transaction.reindex(event_index, fill_value=0.0)
            - benchmark_terminal_transaction.reindex(event_index, fill_value=0.0)
        )
        benchmark_returns.name = "benchmark_return"

        component_columns = [
            "signal_id",
            "strategy_version",
            "instrument_id",
            "asset_class",
            "venue",
            "instrument_type",
            "direction",
            "target_weight",
        ]
        execution_components = ledger[component_columns + ["event_time", "turnover", "portfolio_exposure"]].copy()
        execution_components["ledger_id"] = execution_components["signal_id"] + ":execution"
        execution_components["component"] = "EXECUTION"
        # Entry cohort marker: execution legs open the interval at their own event time.
        execution_components["entry_event_time"] = execution_components["event_time"]
        execution_components["holding_days"] = 0.0
        execution_components["gross_return"] = 0.0
        execution_components["transaction_cost"] = ledger["transaction_cost"]
        execution_components["carry_cost"] = 0.0
        execution_components["net_return"] = -execution_components["transaction_cost"]

        realized = ledger["return_event_time"].notna()
        realization_components = ledger.loc[
            realized,
            component_columns + ["return_event_time", "portfolio_exposure", "holding_days"],
        ].copy()
        realization_components = realization_components.rename(columns={"return_event_time": "event_time"})
        realization_components["ledger_id"] = realization_components["signal_id"] + ":realization"
        realization_components["component"] = "REALIZATION"
        # Realization rows are stamped at EXIT time above, but margin is charged against
        # the book standing at ENTRY. Persist the entry cohort explicitly so the promotion
        # gate can reconstruct the entry-time gross instead of mis-grouping by exit time.
        realization_components["entry_event_time"] = ledger.loc[realized, "event_time"].to_numpy()
        realization_components["turnover"] = 0.0
        realization_components["gross_return"] = ledger.loc[realized, "gross_return"].to_numpy()
        realization_components["transaction_cost"] = 0.0
        realization_components["carry_cost"] = ledger.loc[realized, "carry_cost"].to_numpy()
        realization_components["net_return"] = (
            realization_components["gross_return"] - realization_components["carry_cost"]
        )
        terminal_components = ledger.loc[
            terminal_mask,
            component_columns + ["event_time"],
        ].copy()
        terminal_components["ledger_id"] = terminal_components["signal_id"] + ":terminal"
        terminal_components["component"] = "TERMINAL_LIQUIDATION"
        # A terminal liquidation closes at its own bar (holding_days == 0), so its entry
        # cohort is that same bar. Persisting entry_event_time on every row lets the gate
        # require the holding_days == event_time - entry_event_time identity uniformly.
        terminal_components["entry_event_time"] = terminal_components["event_time"]
        terminal_components["turnover"] = ledger.loc[terminal_mask, "terminal_turnover"].to_numpy()
        terminal_components["portfolio_exposure"] = 0.0
        terminal_components["holding_days"] = 0.0
        terminal_components["gross_return"] = 0.0
        terminal_components["transaction_cost"] = ledger.loc[terminal_mask, "terminal_transaction_cost"].to_numpy()
        terminal_components["carry_cost"] = 0.0
        terminal_components["net_return"] = -terminal_components["transaction_cost"]
        portfolio_ledger = pd.concat(
            [execution_components, realization_components, terminal_components],
            ignore_index=True,
        ).sort_values(["event_time", "ledger_id"], ignore_index=True)

        benchmark_base = ledger[component_columns + ["event_time"]].copy()
        benchmark_base["signal_id"] = [
            f"baseline:{instrument_id}:{event_time.isoformat()}"
            for instrument_id, event_time in zip(
                ledger["instrument_id"],
                ledger["event_time"],
                strict=True,
            )
        ]
        benchmark_base["strategy_version"] = "equal_weight_buy_and_hold"
        benchmark_base["direction"] = "LONG"
        # The benchmark's per-instrument book weight IS its target: equal-weight allocation
        # of the candidate's realized gross across the instruments present at each event.
        benchmark_base["target_weight"] = benchmark_weight.to_numpy()
        benchmark_execution = benchmark_base.copy()
        benchmark_execution["ledger_id"] = benchmark_execution["signal_id"] + ":execution"
        benchmark_execution["component"] = "EXECUTION"
        benchmark_execution["entry_event_time"] = benchmark_execution["event_time"]
        benchmark_execution["turnover"] = benchmark_turnover.to_numpy()
        benchmark_execution["portfolio_exposure"] = benchmark_weight.to_numpy()
        benchmark_execution["holding_days"] = 0.0
        benchmark_execution["gross_return"] = 0.0
        benchmark_execution["transaction_cost"] = benchmark_transaction_rows
        benchmark_execution["carry_cost"] = 0.0
        benchmark_execution["net_return"] = -benchmark_execution["transaction_cost"]

        benchmark_realization = benchmark_base.loc[realized].copy()
        benchmark_realization["entry_event_time"] = ledger.loc[realized, "event_time"].to_numpy()
        benchmark_realization["event_time"] = ledger.loc[realized, "return_event_time"].to_numpy()
        benchmark_realization["ledger_id"] = benchmark_realization["signal_id"] + ":realization"
        benchmark_realization["component"] = "REALIZATION"
        benchmark_realization["turnover"] = 0.0
        benchmark_realization["portfolio_exposure"] = benchmark_weight.loc[realized].to_numpy()
        benchmark_realization["holding_days"] = ledger.loc[realized, "holding_days"].to_numpy()
        benchmark_realization["gross_return"] = benchmark_rows.loc[realized].to_numpy()
        benchmark_realization["transaction_cost"] = 0.0
        benchmark_realization["carry_cost"] = pd.Series(benchmark_carry_rows).loc[realized].to_numpy()
        benchmark_realization["net_return"] = (
            benchmark_realization["gross_return"] - benchmark_realization["carry_cost"]
        )
        benchmark_terminal = benchmark_base.loc[benchmark_terminal_mask].copy()
        benchmark_terminal["ledger_id"] = benchmark_terminal["signal_id"] + ":terminal"
        benchmark_terminal["component"] = "TERMINAL_LIQUIDATION"
        benchmark_terminal["entry_event_time"] = benchmark_terminal["event_time"]
        benchmark_terminal["turnover"] = benchmark_weight.loc[benchmark_terminal_mask].to_numpy()
        benchmark_terminal["portfolio_exposure"] = 0.0
        benchmark_terminal["holding_days"] = 0.0
        benchmark_terminal["gross_return"] = 0.0
        benchmark_terminal["transaction_cost"] = (
            pd.Series(benchmark_terminal_rows).loc[benchmark_terminal_mask].to_numpy()
        )
        benchmark_terminal["carry_cost"] = 0.0
        benchmark_terminal["net_return"] = -benchmark_terminal["transaction_cost"]
        benchmark_ledger = pd.concat(
            [benchmark_execution, benchmark_realization, benchmark_terminal],
            ignore_index=True,
        ).sort_values(["event_time", "ledger_id"], ignore_index=True)

        observable = (ledger["target_weight"] != 0.0) | (ledger["turnover"] != 0.0)
        outcomes = ledger.loc[
            observable,
            [
                "signal_id",
                "strategy_version",
                "instrument_id",
                "asset_class",
                "venue",
                "instrument_type",
                "event_time",
                "direction",
                "target_weight",
                "feature_value",
                "return_event_time",
                "execution_open",
                "next_open",
                "allocation_weight",
                "turnover",
                "portfolio_exposure",
                "holding_days",
                "gross_return",
                "transaction_cost",
                "carry_cost",
                "net_return",
            ],
        ].reset_index(drop=True)

        return BacktestResult(
            signals=signals,
            outcomes=outcomes,
            portfolio_returns=portfolio_returns,
            benchmark_returns=benchmark_returns,
            data_snapshot_id=data.snapshot_id,
            data_content_digest=data.content_digest,
            portfolio_ledger=portfolio_ledger,
            benchmark_ledger=benchmark_ledger,
            strategy_digest=strategy.strategy_digest,
            simulator_digest=self.simulator_digest,
            cost_policy_digest=cost_model.policy_digest,
            cost_stress_multiplier=cost_model.stress_multiplier,
            baseline_id="equal_weight_buy_and_hold",
        )
