"""
Trade metrics computation extracted from walkforward_backtest_ark.py.

Lives in utils/ so both training/trainer.py and steps/metrics.py can
import without inverting the step/utility layer hierarchy.

Note: This is separate from src/backtesting/metrics.compute_metrics because
it uses compounded equity semantics matching the walkforward script, not the
per-bar return semantics in the backtest engine.

DEPRECATION (issue #234 metric drain, "impl2"): this trade-level calculator is the
research-path shim. The canonical portfolio-return surface is
``src.ark_backtest.cross_asset.metrics.PortfolioMetricCalculator`` (adopted by the
``engine: canonical`` ark_quant path). It stays live because it is the DEFAULT
(``engine: legacy``) aggregation metric; ``compute_trade_metrics`` emits a
``DeprecationWarning`` to mark the drain. Removal is deferred until the engine flip
and the import + ``src\\.`` + subprocess-string caller scans are complete
(docs/analysis/metrics-parity.md §"Recommendation").
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def compute_trade_metrics(trades_df: pd.DataFrame, position_size_pct: float = 0.10) -> dict:
    """Compute backtest metrics from a DataFrame of filtered trades.

    Expects columns: pnl_pct (percent, e.g. 1.5 = 1.5%), entry_time.
    Uses compounded equity curve with configurable position sizing.

    Args:
        trades_df: DataFrame with pnl_pct and entry_time columns.
        position_size_pct: Fraction of equity per trade (default 0.10 = 10%).
    """
    warnings.warn(
        "src.ark_quant.utils.metrics.compute_trade_metrics (impl2) is a deprecated "
        "metric shim (issue #234). The canonical portfolio-return surface is "
        "src.ark_backtest.cross_asset.metrics.PortfolioMetricCalculator (the "
        "engine: canonical path).",
        DeprecationWarning,
        stacklevel=2,
    )
    n = len(trades_df)
    if n == 0:
        return {
            "Return": 0.0,
            "CAGR": 0.0,
            "Sharpe": 0.0,
            "Calmar": 0.0,
            "WinRate": 0.0,
            "MaxDD": 0.0,
            "Count": 0,
        }

    avg_ret = trades_df["pnl_pct"].mean()
    std_ret = trades_df["pnl_pct"].std()
    win_rate = (trades_df["pnl_pct"] > 0).mean()

    # entry_time may arrive as ISO strings (e.g. trades reloaded from JSON by the
    # R2 grader) rather than Timestamps; coerce so the span is a Timedelta. utc=True
    # only localizes naive datetimes, leaving the span (a difference) path-invariant.
    entry_times = pd.to_datetime(trades_df["entry_time"], utc=True)
    min_t = entry_times.min()
    max_t = entry_times.max()
    years = max((max_t - min_t).total_seconds() / (365.25 * 86400), 0.01)
    trades_per_year = n / years
    sharpe = (avg_ret / std_ret * np.sqrt(trades_per_year)) if std_ret > 0 else 0.0

    # Compounded equity with configurable position sizing. An optional per-trade
    # `size_weight` (inverse-vol conviction) scales each trade's capital; absent/NaN
    # => 1.0, so the equity curve is unchanged for strategies without it. Win-rate/Sharpe stay trade-level (unweighted) — only deployed
    # capital is weighted.
    if "size_weight" in trades_df.columns:
        weights = trades_df["size_weight"].fillna(1.0).clip(lower=0.0).values
    else:
        weights = 1.0
    position_frac = position_size_pct * weights
    returns_frac = trades_df["pnl_pct"].values / 100.0
    portfolio_returns = position_frac * returns_frac
    portfolio_returns = np.clip(portfolio_returns, -0.99, None)
    equity = np.cumprod(1.0 + portfolio_returns)
    total_return = equity[-1] - 1.0

    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak
    max_dd = dd.min()

    cagr = equity[-1] ** (1.0 / years) - 1.0 if years > 0 and equity[-1] > 0 else 0.0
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
