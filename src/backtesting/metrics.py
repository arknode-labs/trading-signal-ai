"""
Centralized backtest metric functions.

Single source of truth for equity curve, drawdown, CAGR, Sharpe ratio,
profit factor, and comprehensive trade-level metrics. Eliminates duplication
across backtest scripts and bakes in correct Sharpe annualization.

Session 229: Extracted from scripts/analysis/backtest_strategy_v2.py to
prevent metric calculation bugs from per-script duplication.

DEPRECATION (issue #234 metric drain, "impl1"): this module's fixed
``sqrt(1752)`` annualization is only correct for the fixed-horizon legacy convention it was
built for (see docs/analysis/metrics-parity.md §1). The canonical metric surface is
``src.ark_backtest.cross_asset.metrics.PortfolioMetricCalculator`` (elapsed-time
annualized, union-clock portfolio returns). New code MUST use the canonical
calculator; the comprehensive entry points here emit ``DeprecationWarning``.
Removal is deferred until the ``engine: canonical`` flip and the import + ``src\\.``
+ subprocess-string caller scans (the #133 under-reporting lesson) are complete.
"""

import warnings

import numpy as np
import pandas as pd

# Default annualization for 5-bar (5h) hold trades on 1h crypto candles.
# 8760 hours/year / 5 hours/trade = 1752 non-overlapping trade periods/year.
DEFAULT_PERIODS_PER_YEAR = 1752

_DRAIN_HINT = (
    "src.backtesting.metrics (impl1) is a deprecated metric shim (issue #234). Its "
    "fixed sqrt(1752) annualization is only valid for the fixed-horizon legacy convention; use "
    "src.ark_backtest.cross_asset.metrics.PortfolioMetricCalculator (the canonical "
    "elapsed-time, union-clock calculator) for new code."
)


def _warn_drain() -> None:
    warnings.warn(_DRAIN_HINT, DeprecationWarning, stacklevel=3)


def compute_equity_curve(
    trades_df: pd.DataFrame,
    initial_capital: float = 100.0,
) -> list[tuple]:
    """Build compounded equity curve from trade returns.

    Args:
        trades_df: DataFrame with ``pnl_pct`` and ``exit_time`` columns.
        initial_capital: Starting capital.

    Returns:
        List of ``(exit_time, equity)`` tuples sorted by exit time.
    """
    if trades_df.empty:
        return []

    sorted_trades = trades_df.sort_values("exit_time")
    equity = initial_capital
    curve = []
    for _, trade in sorted_trades.iterrows():
        equity *= 1 + trade["pnl_pct"] / 100.0
        curve.append((trade["exit_time"], round(equity, 4)))
    return curve


def compute_max_drawdown(equity_curve: list[tuple]) -> float:
    """Compute maximum drawdown from an equity curve.

    Args:
        equity_curve: List of ``(timestamp, equity)`` tuples.

    Returns:
        Max drawdown as a percentage (negative number, 0.0 if no drawdown).
    """
    if len(equity_curve) < 2:
        return 0.0

    peak = equity_curve[0][1]
    max_dd = 0.0
    for _, equity in equity_curve:
        if equity > peak:
            peak = equity
        dd = (equity - peak) / peak * 100 if peak > 0 else 0
        if dd < max_dd:
            max_dd = dd
    return round(max_dd, 4)


def compute_cagr(initial: float, final: float, years: float) -> float:
    """Compute Compound Annual Growth Rate.

    Args:
        initial: Starting equity.
        final: Ending equity.
        years: Period in years.

    Returns:
        CAGR as a percentage.
    """
    if years <= 0 or initial <= 0:
        return 0.0
    return ((final / initial) ** (1 / years) - 1) * 100


def compute_sharpe(
    returns: pd.Series,
    periods_per_year: float = DEFAULT_PERIODS_PER_YEAR,
) -> float:
    """Compute annualized Sharpe ratio for trade-level returns.

    For trades with a fixed holding period, annualize using the number of
    non-overlapping trade periods per year::

        periods_per_year = hours_per_year / hold_hours = 8760 / 5 = 1752

    This avoids inflated Sharpe from treating overlapping trades as
    independent observations.

    Args:
        returns: Series of per-trade returns (``pnl_pct``).
        periods_per_year: Non-overlapping trade periods per year.

    Returns:
        Annualized Sharpe ratio.
    """
    if len(returns) < 2:
        return 0.0
    std_ret = returns.std()
    if std_ret == 0:
        return 0.0
    return float(returns.mean() / std_ret * np.sqrt(periods_per_year))


def compute_profit_factor(returns: pd.Series) -> float:
    """Compute profit factor: gross profit / gross loss.

    Args:
        returns: Series of per-trade returns (``pnl_pct``).

    Returns:
        Profit factor (``inf`` if no losses, ``0`` if no wins or empty).
    """
    if returns.empty:
        return 0.0
    gross_profit = returns[returns > 0].sum()
    gross_loss = abs(returns[returns < 0].sum())
    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def compute_metrics(
    trades_df: pd.DataFrame,
    test_period_years: float,
    periods_per_year: float = DEFAULT_PERIODS_PER_YEAR,
) -> dict:
    """Compute comprehensive backtest metrics from a trades DataFrame.

    Args:
        trades_df: DataFrame with ``pnl_pct``, ``exit_time``, and optionally
            ``entry_time``, ``hold_hours``, ``exit_reason``, ``ticker``,
            ``direction``, ``entry_confidence``.
        test_period_years: Duration of the test period in years.
        periods_per_year: Non-overlapping trade periods per year for Sharpe.

    Returns:
        Dict with ``total_trades``, ``win_rate``, ``avg_return_pct``,
        ``total_return_pct``, ``compounded_return_pct``, ``sharpe_ratio``,
        ``max_drawdown_pct``, ``profit_factor``, ``cagr_pct``, ``mar_ratio``,
        ``avg_hold_hours``.
    """
    _warn_drain()
    if trades_df.empty:
        return {
            "total_trades": 0,
            "win_rate": 0.0,
            "avg_return_pct": 0.0,
            "total_return_pct": 0.0,
            "compounded_return_pct": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "profit_factor": 0.0,
            "cagr_pct": 0.0,
            "mar_ratio": 0.0,
            "avg_hold_hours": 0.0,
        }

    returns = trades_df["pnl_pct"]
    n_trades = len(returns)
    wins = (returns > 0).sum()
    win_rate = wins / n_trades

    avg_return = float(returns.mean())
    total_return = float(returns.sum())

    # Compounded return
    compounded = 1.0
    for r in returns:
        compounded *= 1 + r / 100.0
    compounded_return = (compounded - 1) * 100

    # Equity curve and drawdown
    curve = compute_equity_curve(trades_df, initial_capital=100.0)
    max_dd = compute_max_drawdown(curve)

    sharpe = compute_sharpe(returns, periods_per_year)
    pf = compute_profit_factor(returns)

    initial = 100.0
    final = initial * compounded
    cagr = compute_cagr(initial, final, test_period_years)
    mar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    avg_hold = float(trades_df["hold_hours"].mean()) if "hold_hours" in trades_df.columns else 0.0

    return {
        "total_trades": n_trades,
        "win_rate": round(win_rate, 4),
        "avg_return_pct": round(avg_return, 4),
        "total_return_pct": round(total_return, 2),
        "compounded_return_pct": round(compounded_return, 4),
        "sharpe_ratio": round(sharpe, 4),
        "max_drawdown_pct": round(max_dd, 4),
        "profit_factor": round(pf, 4) if pf != float("inf") else float("inf"),
        "cagr_pct": round(cagr, 4),
        "mar_ratio": round(mar, 4),
        "avg_hold_hours": round(avg_hold, 2),
    }


def compute_quick_metrics(
    trades_df: pd.DataFrame,
    periods_per_year: float = DEFAULT_PERIODS_PER_YEAR,
) -> dict:
    """Compute lightweight metrics for quick comparison across approaches.

    Simpler than :func:`compute_metrics` — no equity curve, CAGR, or MAR.
    Uses cumulative-sum drawdown instead of compounded equity drawdown.

    Args:
        trades_df: DataFrame with ``pnl_pct`` column.
        periods_per_year: Non-overlapping trade periods per year for Sharpe.

    Returns:
        Dict with ``trades``, ``win_rate``, ``avg_return``, ``total_return``,
        ``sharpe``, ``max_dd``, ``profit_factor``.
    """
    _warn_drain()
    if trades_df.empty or len(trades_df) == 0:
        return _empty_quick_metrics()

    returns = trades_df["pnl_pct"]
    n_trades = len(returns)
    wins = (returns > 0).sum()
    win_rate = wins / n_trades if n_trades > 0 else 0
    avg_return = returns.mean()
    total_return = returns.sum()

    sharpe = compute_sharpe(returns, periods_per_year)
    pf = compute_profit_factor(returns)

    # Cumulative-sum drawdown (faster than equity curve for quick comparison)
    cum = returns.cumsum()
    running_max = cum.cummax()
    drawdown = cum - running_max
    max_dd = drawdown.min()

    return {
        "trades": n_trades,
        "win_rate": round(float(win_rate), 4),
        "avg_return": round(float(avg_return), 4),
        "total_return": round(float(total_return), 2),
        "sharpe": round(float(sharpe), 4),
        "max_dd": round(float(max_dd), 2),
        "profit_factor": round(float(pf), 4) if pf != float("inf") else float("inf"),
    }


def _empty_quick_metrics() -> dict:
    """Return zeroed quick-metrics dict."""
    return {
        "trades": 0,
        "win_rate": 0.0,
        "avg_return": 0.0,
        "total_return": 0.0,
        "sharpe": 0.0,
        "max_dd": 0.0,
        "profit_factor": 0.0,
    }
