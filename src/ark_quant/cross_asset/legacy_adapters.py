"""Book executed trades on a shared event-time return grid."""

from __future__ import annotations

import warnings
from typing import Literal

import pandas as pd

from src.ark_quant.cross_asset.contracts import (
    BacktestResult,
)

CANONICAL_SIGNAL_COLUMNS = (
    "signal_id",
    "strategy_version",
    "instrument_id",
    "symbol",
    "asset_class",
    "venue",
    "event_time",
    "available_time",
    "direction",
    "target_weight",
    "confidence",
    "feature_value",
)

Booking = Literal["event", "entry"]




def _direction_sign(direction: object) -> float:
    text = str(direction).strip().lower()
    if text in {"long", "buy", "1", "1.0", "+1"}:
        return 1.0
    if text in {"short", "sell", "-1", "-1.0"}:
        return -1.0
    return 0.0






def book_executed_ledger(
    executed_trades: pd.DataFrame,
    *,
    initial_capital: float = 10_000.0,
    booking: Booking = "event",
    capital_base: Literal["fixed", "nav"] = "fixed",
    snapshot_id: str = "legacy-ledger",
    content_digest: str = "",
) -> BacktestResult:
    """Book a legacy executed-trades ledger into a canonical ``BacktestResult``.

    The ledger is the ``simulate_portfolio`` output: one row per executed trade
    with ``entry_time``, ``exit_time``, and ``pnl_usd``, summed per day on the
    booking timestamp:

    * ``booking="event"`` books each trade's P&L on its **exit** day — the
      event-time realization the Phase-2 cutover adopts (retiring the entry-time
      compounding at ``steps/portfolio.py`` L130-134).
    * ``booking="entry"`` books on the entry day — the legacy semantics, kept only
      to reproduce the dual-run's booking-isolation row.

    ``capital_base`` picks the denominator of the daily series:

    * ``"fixed"`` (default) divides each day's P&L by the constant
      ``initial_capital``. ``simulate_portfolio`` compounds its equity, so on a
      strongly compounding book these fractions are NOT bounded below by -1 and
      must not be re-compounded (issue #390's -275%/100%DD corruption).
    * ``"nav"`` divides each day's P&L by the prior day's event-booked NAV
      (``initial_capital + cumsum(daily P&L)``), so ``(1 + r).cumprod()`` exactly
      reproduces the NAV path and returns stay above -1. This is the canonical
      metrics / sandbox ``daily_returns.csv`` base. If the NAV path ever breaches
      zero mid-run (theoretically unreachable given the per-trade -10%-of-equity
      loss floor), the affected returns are floored at -0.9999 and a
      ``RuntimeWarning`` is emitted rather than ever yielding ``r <= -1``.

    The benchmark is a flat zero series (a self-financed cash baseline), aligned
    to the same daily index the canonical :class:`MetricCalculator` requires.
    """
    required = {"entry_time", "exit_time", "pnl_usd"}
    missing = required.difference(executed_trades.columns)
    if missing:
        raise ValueError(f"executed ledger is missing columns: {sorted(missing)}")

    ledger = executed_trades.copy()
    ledger["entry_time"] = pd.to_datetime(ledger["entry_time"], utc=True)
    ledger["exit_time"] = pd.to_datetime(ledger["exit_time"], utc=True)
    ledger = ledger.dropna(subset=["entry_time", "exit_time", "pnl_usd"]).sort_values("entry_time")

    if ledger.empty:
        empty = pd.Series(dtype="float64")
        return BacktestResult(
            signals=pd.DataFrame(),
            outcomes=pd.DataFrame(),
            portfolio_returns=empty,
            benchmark_returns=empty,
            data_snapshot_id=snapshot_id,
            data_content_digest=content_digest,
            portfolio_ledger=ledger,
        )

    when = ledger["exit_time"] if booking == "event" else ledger["entry_time"]
    start = ledger["entry_time"].min().floor("D")
    end = ledger["exit_time"].max().floor("D")
    grid = pd.date_range(start, end, freq="D", tz="UTC")
    if capital_base == "nav":
        daily_pnl = ledger["pnl_usd"].astype(float).groupby(when.dt.floor("D")).sum().reindex(grid, fill_value=0.0)
        nav_prev = (float(initial_capital) + daily_pnl.cumsum()).shift(1).fillna(float(initial_capital))
        returns = daily_pnl / nav_prev
        floored = (nav_prev <= 0.0) | (returns <= -1.0)
        if bool(floored.any()):
            warnings.warn(
                "canonical NAV breached zero mid-path; daily returns floored at -0.9999",
                RuntimeWarning,
                stacklevel=2,
            )
            returns = returns.mask(floored, -0.9999)
        digest = f"legacy-ledger-booking:{booking}:capital:nav"
    else:
        daily = (ledger["pnl_usd"].astype(float) / float(initial_capital)).groupby(when.dt.floor("D")).sum()
        returns = daily.reindex(grid, fill_value=0.0)
        digest = f"legacy-ledger-booking:{booking}"

    return BacktestResult(
        signals=pd.DataFrame(),
        outcomes=pd.DataFrame(),
        portfolio_returns=returns,
        benchmark_returns=pd.Series(0.0, index=grid),
        data_snapshot_id=snapshot_id,
        data_content_digest=content_digest,
        portfolio_ledger=ledger,
        simulator_digest=digest,
    )
