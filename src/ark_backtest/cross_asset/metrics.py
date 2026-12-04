"""Canonical portfolio-return metrics for cross-asset backtests."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.ark_quant.cross_asset.contracts import BacktestResult, MetricCalculator, MetricReport


def _elapsed_years(index: pd.Index) -> float:
    if len(index) < 2:
        return 0.0
    elapsed = pd.Timestamp(index[-1]) - pd.Timestamp(index[0])
    return max(elapsed.total_seconds() / (365.25 * 86_400.0), 0.0)


def _periods_per_year(index: pd.Index) -> float:
    years = _elapsed_years(index)
    return (len(index) - 1) / years if years > 0 and len(index) > 1 else 1.0


def _sharpe(returns: pd.Series, periods_per_year: float) -> float:
    if len(returns) < 2:
        return 0.0
    volatility = float(returns.std(ddof=1))
    return float(returns.mean() / volatility * math.sqrt(periods_per_year)) if volatility > 0 else 0.0


def _sortino(returns: pd.Series, periods_per_year: float) -> float:
    downside = np.minimum(returns.to_numpy(dtype=float), 0.0)
    downside_deviation = float(np.sqrt(np.mean(np.square(downside)))) if len(downside) else 0.0
    if downside_deviation == 0.0:
        return float("inf") if float(returns.mean()) > 0.0 else 0.0
    return float(returns.mean() / downside_deviation * math.sqrt(periods_per_year))


def _equity_and_drawdown(returns: pd.Series) -> tuple[pd.Series, float]:
    compounded = (1.0 + returns.astype(float)).cumprod()
    equity = pd.concat([pd.Series([1.0]), compounded.reset_index(drop=True)], ignore_index=True)
    drawdown = equity / equity.cummax() - 1.0
    return equity, float(drawdown.min())


class PortfolioMetricCalculator(MetricCalculator):
    """Computes all risk metrics from one aligned portfolio return series."""

    def evaluate(self, result: BacktestResult) -> MetricReport:
        returns = result.portfolio_returns.dropna().astype(float).sort_index()
        benchmark = result.benchmark_returns.dropna().astype(float).sort_index()
        if not returns.index.equals(benchmark.index):
            raise ValueError("portfolio and benchmark returns must be exactly aligned")
        if returns.empty:
            return MetricReport(
                n_observations=0,
                total_return=0.0,
                cagr=0.0,
                sharpe=0.0,
                sortino=0.0,
                calmar=0.0,
                max_drawdown=0.0,
                benchmark_sharpe=0.0,
                sharpe_delta=0.0,
            )

        periods_per_year = _periods_per_year(returns.index)
        equity, max_drawdown = _equity_and_drawdown(returns)
        total_return = float(equity.iloc[-1] - 1.0)
        years = _elapsed_years(returns.index)
        cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 and equity.iloc[-1] > 0 else total_return
        sharpe = _sharpe(returns, periods_per_year)
        benchmark_sharpe = _sharpe(benchmark, periods_per_year)
        if max_drawdown < 0:
            calmar = cagr / abs(max_drawdown)
        else:
            calmar = float("inf") if cagr > 0 else 0.0

        return MetricReport(
            n_observations=len(returns),
            total_return=total_return,
            cagr=cagr,
            sharpe=sharpe,
            sortino=_sortino(returns, periods_per_year),
            calmar=calmar,
            max_drawdown=max_drawdown,
            benchmark_sharpe=benchmark_sharpe,
            sharpe_delta=sharpe - benchmark_sharpe,
        )
