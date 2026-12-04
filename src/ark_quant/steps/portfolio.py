"""
PortfolioStep — portfolio-level simulation with position constraints.

Extracted from walkforward_backtest_ark.py simulate_portfolio() and
compute_portfolio_metrics().
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.ark_quant.config.base import ArkQuantConfig, DrawdownOverlayConfig
from src.ark_quant.pipeline.step import PipelineContext, PipelineStep, StepResult

logger = logging.getLogger("ark_quant.steps.portfolio")


def dd_modulation_factor(d: float, d_max: float, gamma: float, modulator: str) -> float:
    """Exposure scale in [0, 1] for a running drawdown ``d`` (RC-2026-009).

    ``linear`` (normalized): ``gamma*(d_max-d)/d_max`` — 1.0 at d=0, 0.0 at d>=d_max
    (fair for a frozen gamma — full base exposure when flat, throttling toward the cap).
    ``paper`` (arXiv:2303.02613 Eq.1, raw): ``gamma*(d_max-d)/(1-d)`` — equals
    ``gamma*d_max`` at d=0 (under-sizes unless gamma is calibrated). Both clipped to
    [0,1]; d>=d_max (or d_max<=0) returns 0.0.
    """
    if d_max <= 0.0 or d >= d_max:
        return 0.0
    if d < 0.0:
        d = 0.0
    if modulator == "paper":
        denom = 1.0 - d
        f = gamma * (d_max - d) / denom if denom > 0.0 else 0.0
    else:  # linear (normalized)
        f = gamma * (d_max - d) / d_max
    return min(max(f, 0.0), 1.0)


def simulate_portfolio(
    trades_df: pd.DataFrame,
    max_positions: int = 10,
    position_size_pct: float = 0.05,
    initial_capital: float = 10000.0,
    leverage: float = 2.0,
    priority_col: str = "prof_prob",
    drawdown_overlay: DrawdownOverlayConfig | None = None,
) -> pd.DataFrame:
    """Simulate portfolio-level execution with position constraints.

    Sorts trades by entry_time then priority_col descending.
    Tracks concurrent open positions and skips new entries when
    max_positions is reached.

    Returns copy of trades_df with added columns:
    portfolio_executed, position_size_usd, pnl_usd, equity_after.

    When ``drawdown_overlay`` is enabled (RC-2026-009), per-trade exposure is also
    scaled by a drawdown modulator (see ``dd_modulation_factor``) with an optional
    peak-reset restart, and two columns ``dd_modulation``/``dd_restart`` are added.
    Disabled (or None) => no modulation and no extra columns (byte-for-byte no-op).
    """
    ov = drawdown_overlay
    overlay_on = ov is not None and ov.enabled

    if trades_df.empty:
        empty = trades_df.copy()
        empty["portfolio_executed"] = pd.Series(dtype=bool)
        for col in ("position_size_usd", "pnl_usd", "equity_after"):
            empty[col] = pd.Series(dtype="float64")
        if overlay_on:
            empty["dd_modulation"] = pd.Series(dtype="float64")
            empty["dd_restart"] = pd.Series(dtype="bool")
        return empty

    sort_cols = ["entry_time"]
    ascending = [True]
    if priority_col in trades_df.columns:
        sort_cols.append(priority_col)
        ascending.append(False)
    trades = trades_df.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)

    equity = initial_capital
    peak = initial_capital  # high-water mark for the drawdown overlay
    restart_gain = 1.0  # re-engagement gain, decayed on each restart
    open_exits: list[pd.Timestamp] = []

    executed_flags = []
    position_sizes = []
    pnl_usds = []
    equity_afters = []
    dd_mods: list[float] = []
    dd_restarts: list[bool] = []

    for _, row in trades.iterrows():
        entry_time = row["entry_time"]
        exit_time = row.get("exit_time")

        if pd.isna(exit_time):
            exit_time = entry_time

        open_exits = [et for et in open_exits if et > entry_time]

        if len(open_exits) >= max_positions:
            executed_flags.append(False)
            position_sizes.append(0.0)
            pnl_usds.append(0.0)
            equity_afters.append(equity)
            if overlay_on:
                dd_mods.append(0.0)  # not taken -> no exposure
                dd_restarts.append(False)
            continue

        # A missing conviction weight has a multiplier of one.
        raw_w = row.get("size_weight", 1.0)
        weight = 1.0 if pd.isna(raw_w) else max(float(raw_w), 0.0)

        # Drawdown-modulation overlay (RC-2026-009): scale exposure by M(d) of the
        # running drawdown; off by default => mod=1.0 and behaviour is unchanged.
        mod = 1.0
        restarted = False
        if overlay_on:
            d = 1.0 - equity / peak if peak > 0.0 else 0.0
            mod = dd_modulation_factor(max(d, 0.0), ov.d_max, ov.gamma, ov.modulator) * restart_gain
            mod = min(max(mod, 0.0), 1.0)

        position_usd = equity * position_size_pct * leverage * weight * mod
        pnl_pct = row.get("pnl_pct", 0.0)
        pnl_usd = position_usd * (pnl_pct / 100.0)
        pnl_usd = max(pnl_usd, -position_usd)
        equity = max(equity + pnl_usd, 0.0)

        if overlay_on:
            peak = max(peak, equity)
            if ov.restart and peak > 0.0:
                d_after = 1.0 - equity / peak
                if d_after + ov.epsilon > ov.d_max:
                    peak = equity  # drop the high-water mark (d := 0), re-engage exposure
                    restart_gain *= ov.restart_gain_decay
                    restarted = True
            dd_mods.append(mod)
            dd_restarts.append(restarted)

        open_exits.append(exit_time)
        executed_flags.append(True)
        position_sizes.append(position_usd)
        pnl_usds.append(pnl_usd)
        equity_afters.append(equity)

    trades["portfolio_executed"] = np.array(executed_flags, dtype=bool)
    trades["position_size_usd"] = position_sizes
    trades["pnl_usd"] = pnl_usds
    trades["equity_after"] = equity_afters
    if overlay_on:
        trades["dd_modulation"] = dd_mods
        trades["dd_restart"] = np.array(dd_restarts, dtype=bool)

    return trades


def compute_portfolio_metrics(
    portfolio_trades: pd.DataFrame,
    initial_capital: float,
) -> dict:
    """Compute portfolio-level metrics from the simulated equity curve."""
    executed = portfolio_trades[portfolio_trades["portfolio_executed"]]

    if executed.empty:
        return {
            "Return": 0.0,
            "CAGR": 0.0,
            "Sharpe": 0.0,
            "Calmar": 0.0,
            "WinRate": 0.0,
            "MaxDD": 0.0,
            "Count": 0,
        }

    n = len(executed)
    equity_vals = executed["equity_after"].values
    win_rate = (executed["pnl_usd"] > 0).mean()

    final_equity = equity_vals[-1]
    total_return = final_equity / initial_capital - 1.0

    min_t = executed["entry_time"].min()
    max_t = executed["entry_time"].max()
    years = max((max_t - min_t).total_seconds() / (365.25 * 86400), 0.01)

    cagr = (final_equity / initial_capital) ** (1.0 / years) - 1.0 if final_equity > 0 else 0.0

    # Drawdown is measured from the INITIAL CAPITAL (the running peak exists before the
    # first trade), so an opening drawdown is captured rather than silently ignored — a
    # first-trade loss otherwise reports MaxDD 0.0. This matches simulate_portfolio's own
    # peak init (peak=initial_capital) so the drawdown-overlay cap gate measures the same
    # quantity the overlay actually enforces.
    dd_equity = np.concatenate([[initial_capital], equity_vals])
    peak = np.maximum.accumulate(dd_equity)
    dd = (dd_equity - peak) / np.where(peak > 0, peak, 1.0)
    max_dd = dd.min()

    equity_before = np.concatenate([[initial_capital], equity_vals[:-1]])
    trade_returns = executed["pnl_usd"].values / np.where(equity_before > 0, equity_before, 1.0)
    trades_per_year = n / years
    if len(trade_returns) > 1 and trade_returns.std() > 0:
        sharpe = (trade_returns.mean() / trade_returns.std()) * np.sqrt(trades_per_year)
    else:
        sharpe = 0.0

    calmar = cagr / abs(max_dd) if max_dd != 0 else 0.0

    return {
        "Return": total_return,
        "CAGR": cagr,
        "Sharpe": sharpe,
        "Calmar": calmar,
        "WinRate": win_rate,
        "MaxDD": max_dd,
        "Count": n,
    }




def canonical_portfolio_metrics(portfolio_trades: pd.DataFrame, initial_capital: float) -> dict:
    """Canonical (event-time) portfolio metrics.

    Books the SAME executed ledger ``simulate_portfolio`` produced — identical fills,
    identical costs — at **exit (event) time** through the cross-asset
    ``PortfolioMetricCalculator`` (retiring the entry-time compounding at
    ``compute_portfolio_metrics``/``simulate_portfolio`` L130-134). Returns the same
    dict keys the legacy path emits (so no consumer breaks) plus ``Sortino``.
    """
    from src.ark_backtest.cross_asset.metrics import PortfolioMetricCalculator
    from src.ark_quant.cross_asset.legacy_adapters import book_executed_ledger

    executed = portfolio_trades[portfolio_trades["portfolio_executed"]]
    if executed.empty:
        zero = {"Return": 0.0, "CAGR": 0.0, "Sharpe": 0.0, "Calmar": 0.0, "WinRate": 0.0, "MaxDD": 0.0, "Count": 0}
        zero["Sortino"] = 0.0
        return zero

    result = book_executed_ledger(executed, initial_capital=initial_capital, booking="event", capital_base="nav")
    report = PortfolioMetricCalculator().evaluate(result)
    win_rate = float((executed["pnl_usd"] > 0).mean())

    return {
        "Return": report.total_return,
        "CAGR": report.cagr,
        "Sharpe": report.sharpe,
        "Calmar": report.calmar,
        "WinRate": win_rate,
        "MaxDD": report.max_drawdown,
        "Sortino": report.sortino,
        "Count": len(executed),
        "Observations": report.n_observations,
    }


def _metrics_for_engine(engine: str, portfolio_trades: pd.DataFrame, initial_capital: float) -> dict:
    """Route portfolio metrics through the configured engine (issue #234)."""
    if engine == "canonical":
        return canonical_portfolio_metrics(portfolio_trades, initial_capital)
    return compute_portfolio_metrics(portfolio_trades, initial_capital)


class PortfolioStep(PipelineStep):
    """Run portfolio-level simulation on combined OOS trades."""

    @property
    def name(self) -> str:
        return "portfolio"

    def execute(self, context: PipelineContext, config: ArkQuantConfig) -> StepResult:
        if context.combined_trades.empty:
            return StepResult(success=False, message="No trades for portfolio simulation")

        pf_cfg = config.portfolio
        # Default to legacy when the config predates the engine flag (#234). Real
        # ArkQuantConfig always carries it; this keeps minimal test stubs working.
        engine = getattr(config, "engine", "legacy")

        portfolio_trades = simulate_portfolio(
            context.combined_trades,
            max_positions=pf_cfg.max_positions,
            position_size_pct=pf_cfg.position_size_pct,
            initial_capital=pf_cfg.initial_capital,
            leverage=pf_cfg.leverage,
            priority_col=pf_cfg.priority_col,
            drawdown_overlay=pf_cfg.drawdown_overlay,
        )

        portfolio_metrics = _metrics_for_engine(engine, portfolio_trades, pf_cfg.initial_capital)

        context.portfolio_trades = portfolio_trades
        context.portfolio_metrics = portfolio_metrics

        # defensive_overlay family (RC-2026-009): the relative R2 grade needs the SAME OOS
        # trades simulated WITHOUT the overlay as the apples-to-apples baseline. The overlay
        # only reshapes portfolio sizing, so this re-sims the (cheap) portfolio step rather
        # than re-running the walk-forward — and only when the overlay is on, so non-overlay
        # runs pay nothing and keep portfolio_metrics_baseline = None.
        if pf_cfg.drawdown_overlay.enabled:
            baseline_overlay = pf_cfg.drawdown_overlay.model_copy(update={"enabled": False})
            baseline_trades = simulate_portfolio(
                context.combined_trades,
                max_positions=pf_cfg.max_positions,
                position_size_pct=pf_cfg.position_size_pct,
                initial_capital=pf_cfg.initial_capital,
                leverage=pf_cfg.leverage,
                priority_col=pf_cfg.priority_col,
                drawdown_overlay=baseline_overlay,
            )
            context.portfolio_metrics_baseline = _metrics_for_engine(engine, baseline_trades, pf_cfg.initial_capital)

        executed = portfolio_trades[portfolio_trades["portfolio_executed"]]
        n_skipped = (~portfolio_trades["portfolio_executed"]).sum()

        logger.info(
            f"Portfolio simulation [{engine}]: {len(executed)} executed, {n_skipped} skipped  "
            f"Sharpe={portfolio_metrics['Sharpe']:.2f}  "
            f"Return={portfolio_metrics['Return']:+.1%}  "
            f"MaxDD={portfolio_metrics['MaxDD']:.1%}"
        )
        return StepResult(success=True, message=f"Portfolio: {len(executed)} trades executed")
