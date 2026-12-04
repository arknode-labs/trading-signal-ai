from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Final

import numpy as np
import pandas as pd  # PANDAS_OK: canonical sandbox helpers require DataFrames
from scipy.stats import kurtosis, skew

from src.ark_backtest.cross_asset.metrics import PortfolioMetricCalculator
from src.ark_quant.cross_asset.legacy_adapters import book_executed_ledger
from src.ark_quant.steps.portfolio import canonical_portfolio_metrics, simulate_portfolio
from src.ark_quant.utils.metrics import compute_trade_metrics
from src.research.regime_stability.six_state_regime import CAUSAL_WARMUP_BARS
from src.research_grading.deflation_gates import DSR_THRESHOLD

from .artifact_contract import (
    DAILY_RETURN_COLUMNS,
    EQUITY_COLUMNS,
    INITIAL_CAPITAL,
    LEVERAGE,
    MAX_POSITIONS,
    MTM_DAILY_RETURN_COLUMNS,
    POSITION_SIZE_PCT,
    PRIORITY_COLUMN,
    RAW_TRADE_COLUMNS,
    TRADES_COLUMNS,
)
from .artifact_schema import (
    CanonicalMetrics,
    DeflationMetrics,
    DeflationStamp,
    LegacyMetrics,
    MeasurementVersion,
    MtmMetrics,
    RegimeCell,
    RegimeMatrix,
    RunMetrics,
    SignalWeighting,
    SymbolMetrics,
    TickerRegimeMatrix,
    TrialMeasurementProvenance,
)
from .monte_carlo import build_monte_carlo_envelope
from .submission import ResolvedSubmissionConfig


class MetricInputError(Exception):
    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)

    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class ComputedRunArtifacts:
    trades: pd.DataFrame
    equity: pd.DataFrame
    daily_returns: pd.DataFrame
    mtm_daily_returns: pd.DataFrame | None
    legacy: LegacyMetrics
    canonical: CanonicalMetrics
    daily_return_sharpe: float | None
    daily_return_skew: float | None
    daily_return_kurtosis: float | None
    metric_warnings: tuple[str, ...]
    regime_matrix: RegimeMatrix | None
    # None when the trade frame carried no ``size_weight`` column at all, which is unknown
    # provenance rather than an unweighted run. ``build_run_metrics`` then cannot construct a
    # schema-6 ``RunMetrics``, so unknown provenance is refused at the seal boundary instead
    # of being sealed as unweighted. It is reachable only for callers that rebuild a raw
    # frame outside the worker protocol, such as offline research harnesses that invert a
    # pre-#507 sealed ``trades.csv``.
    signal_weighting: SignalWeighting | None


MTM_RECONCILIATION_TOLERANCE: Final = 1e-9


def _finite_or_none(value: float | int | None) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _artifact_trades(raw: pd.DataFrame, timeframe: str, *, executed: np.ndarray | None = None) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame(columns=pd.Index(TRADES_COLUMNS))
    executed_flags = executed if executed is not None else np.zeros(len(raw), dtype=bool)
    missing = RAW_TRADE_COLUMNS.difference(raw.columns)
    if missing:
        raise MetricInputError(detail=f"sandbox trades are missing required columns: {sorted(missing)}")
    numeric_columns = ("pnl_pct", "entry_price", "exit_price", "hold_hours", "entry_confidence")
    if not np.isfinite(raw.loc[:, numeric_columns].to_numpy(dtype=float)).all():
        raise MetricInputError(detail="sandbox trades contain non-finite artifact values")
    try:
        bar_hours = pd.Timedelta(timeframe).total_seconds() / 3_600.0
    except ValueError as error:
        raise MetricInputError(detail=f"unsupported sandbox timeframe for artifact publication: {timeframe}") from error
    if bar_hours <= 0:
        raise MetricInputError(detail="sandbox timeframe must be positive")
    entry_time = pd.to_datetime(raw["entry_time"], utc=True)
    exit_time = pd.to_datetime(raw["exit_time"], utc=True)
    if (exit_time < entry_time).any():
        raise MetricInputError(detail="sandbox trade exits may not precede entries")
    directions = raw["direction"].astype(str).str.lower()
    if not directions.isin(("long", "short")).all():
        raise MetricInputError(detail="sandbox trade directions must be Long or Short")
    return pd.DataFrame(
        {
            "entry_time": entry_time.dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "exit_time": exit_time.dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ticker": raw["ticker"].astype(str),
            "direction": directions,
            "pnl_pct": raw["pnl_pct"].astype(float),
            "entry_price": raw["entry_price"].astype(float),
            "exit_price": raw["exit_price"].astype(float),
            "exit_reason": raw["exit_reason"].astype(str),
            "bars_held": np.rint(raw["hold_hours"].astype(float) / bar_hours).astype(int),
            "confidence": raw["entry_confidence"].astype(float),
            "portfolio_executed": np.asarray(executed_flags, dtype=bool),
        },
        columns=pd.Index(TRADES_COLUMNS),
    )


def _signal_weighting(raw: pd.DataFrame) -> SignalWeighting | None:
    """Read per-signal weighting provenance off the frame the artifacts are projected from.

    Returns ``None`` when a non-empty frame carries no ``size_weight`` column: that is unknown
    provenance, and reporting it as unweighted would be the false assurance this block exists
    to remove. Every frame that reaches the seal path has the column, because the worker result
    protocol requires it in ``TRADE_COLUMNS``. A run that emitted no trades weighted nothing,
    which is exact rather than unknown, so it seals a zero block like ``_artifact_trades``
    seals a header-only file.
    """
    if raw.empty:
        return SignalWeighting(applied=False, weighted_trades=0, emitted_trades=0)
    if "size_weight" not in raw.columns:
        return None
    weights = pd.to_numeric(raw["size_weight"], errors="coerce").to_numpy(dtype=float)
    # Compare exactly because every non-unit value scales position size; NaN also differs
    # from 1.0, so an undefined weight can never seal as unweighted.
    weighted = int((weights != 1.0).sum())
    return SignalWeighting(applied=weighted > 0, weighted_trades=weighted, emitted_trades=len(raw))


def _legacy_metrics(raw: pd.DataFrame, config: ResolvedSubmissionConfig) -> LegacyMetrics:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        values = compute_trade_metrics(raw, position_size_pct=POSITION_SIZE_PCT * LEVERAGE)
    per_symbol: dict[str, SymbolMetrics] = {}
    for symbol in config.symbols:
        selected = raw.loc[raw["ticker"] == symbol] if "ticker" in raw.columns else raw
        per_symbol[symbol] = SymbolMetrics(
            n_trades=len(selected),
            win_rate=float((selected["pnl_pct"] > 0).mean()) if not selected.empty else 0.0,
            sum_pnl_pct=float(selected["pnl_pct"].sum()) if not selected.empty else 0.0,
        )
    return LegacyMetrics(
        sharpe=float(values["Sharpe"]),
        calmar=float(values["Calmar"]),
        total_return_pct=float(values["Return"]) * 100.0,
        annualized_return_pct=float(values["CAGR"]) * 100.0,
        max_drawdown_pct=abs(float(values["MaxDD"])) * 100.0,
        win_rate=float(values["WinRate"]),
        n_trades=int(values["Count"]),
        avg_trade_pnl_pct=float(raw["pnl_pct"].mean()) if not raw.empty else 0.0,
        avg_hold_bars=float(_artifact_trades(raw, config.timeframe)["bars_held"].mean()) if not raw.empty else 0.0,
        per_symbol=per_symbol,
    )


def _canonical_metrics(portfolio: pd.DataFrame) -> tuple[CanonicalMetrics, tuple[str, ...]]:
    values = canonical_portfolio_metrics(portfolio, INITIAL_CAPITAL)
    fields = {
        "sharpe": _finite_or_none(values.get("Sharpe")),
        "sortino": _finite_or_none(values.get("Sortino")),
        "calmar": _finite_or_none(values.get("Calmar")),
        "total_return_pct": _finite_or_none(float(values.get("Return", 0.0)) * 100.0),
        "annualized_return_pct": _finite_or_none(float(values.get("CAGR", 0.0)) * 100.0),
        "max_drawdown_pct": _finite_or_none(abs(float(values.get("MaxDD", 0.0))) * 100.0),
    }
    unavailable = tuple(f"canonical {name} is undefined" for name, value in fields.items() if value is None)
    metrics = CanonicalMetrics(
        **fields,
        win_rate=float(values.get("WinRate", 0.0)),
        n_trades=int(values.get("Count", 0)),
        observations=int(values.get("Observations", 0)),
    )
    return metrics, unavailable


def _regime_bucket_cell(bucket: pd.DataFrame) -> RegimeCell:
    executed_n = int(bucket["portfolio_executed"].astype(bool).sum()) if not bucket.empty else 0
    # A lone trade still yields two booked observations (the initial-capital anchor), so a
    # finite-but-meaningless Sharpe would surface; require two executed trades before showing one.
    if executed_n < 2:
        return RegimeCell(sharpe=None, n=executed_n)
    values = canonical_portfolio_metrics(bucket, INITIAL_CAPITAL)
    sharpe = _finite_or_none(values.get("Sharpe")) if int(values.get("Observations", 0)) >= 2 else None
    return RegimeCell(sharpe=sharpe, n=executed_n)


def _regime_matrix(portfolio: pd.DataFrame, config: ResolvedSubmissionConfig) -> RegimeMatrix | None:
    if not config.report.regime_analysis:
        return None
    if "trend_vol_regime" not in portfolio.columns:
        raise MetricInputError(detail="regime analysis requested but sandbox trades carry no regime labels")
    labels = portfolio["trend_vol_regime"].astype(int) if not portfolio.empty else portfolio["trend_vol_regime"]
    tickers = []
    for symbol in config.symbols:
        symbol_mask = portfolio["ticker"] == symbol
        cells = tuple(_regime_bucket_cell(portfolio.loc[symbol_mask & (labels == label)]) for label in range(6))
        unclassified = portfolio.loc[symbol_mask & (labels == -1)]
        n_unclassified = int(unclassified["portfolio_executed"].astype(bool).sum()) if not unclassified.empty else 0
        tickers.append(TickerRegimeMatrix(ticker=symbol, cells=cells, n_unclassified=n_unclassified))
    pooled_cells = tuple(_regime_bucket_cell(portfolio.loc[labels == label]) for label in range(6))
    pooled_unclassified = portfolio.loc[labels == -1]
    pooled = TickerRegimeMatrix(
        ticker="ALL",
        cells=pooled_cells,
        n_unclassified=int(pooled_unclassified["portfolio_executed"].astype(bool).sum())
        if not pooled_unclassified.empty
        else 0,
    )
    return RegimeMatrix(
        classifier="six_state_v1", warmup_bars=CAUSAL_WARMUP_BARS, tickers=tuple(tickers), pooled=pooled
    )


def _event_equity(portfolio: pd.DataFrame) -> pd.DataFrame:
    executed = portfolio.loc[portfolio["portfolio_executed"].astype(bool)].copy()
    if executed.empty:
        return pd.DataFrame(columns=pd.Index(EQUITY_COLUMNS))
    executed["exit_time"] = pd.to_datetime(executed["exit_time"], utc=True)
    events = executed.groupby("exit_time", sort=True)["pnl_usd"].sum()
    return pd.DataFrame(
        {
            "time": events.index.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "equity": INITIAL_CAPITAL + events.cumsum().to_numpy(dtype=float),
        },
        columns=pd.Index(EQUITY_COLUMNS),
    )


def _daily_returns(portfolio: pd.DataFrame) -> tuple[pd.DataFrame, tuple[str, ...]]:
    executed = portfolio.loc[portfolio["portfolio_executed"].astype(bool)]
    if executed.empty:
        return pd.DataFrame(columns=pd.Index(DAILY_RETURN_COLUMNS)), ()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        booked = book_executed_ledger(executed, initial_capital=INITIAL_CAPITAL, booking="event", capital_base="nav")
    nav_notes = tuple(str(w.message) for w in caught if issubclass(w.category, RuntimeWarning))
    returns = booked.portfolio_returns.astype(float)
    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise MetricInputError(detail="canonical daily returns contain non-finite values")
    frame = pd.DataFrame(
        {
            "date": pd.DatetimeIndex(returns.index).strftime("%Y-%m-%d"),
            "daily_return": returns.to_numpy(dtype=float),
        },
        columns=pd.Index(DAILY_RETURN_COLUMNS),
    )
    return frame, nav_notes


def _mtm_daily_returns(
    portfolio: pd.DataFrame,
    bars_by_symbol: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Mark the executed NAV-sized book to daily closes.

    Each position keeps the ``position_size_usd`` assigned by the canonical
    simulator. Intermediate marks use signed close-to-entry P&L; the exit-day
    mark is forced to the position's canonical ``pnl_usd`` so fees and any
    non-close exit fill telescope exactly to the realized book.
    """
    executed = portfolio.loc[portfolio["portfolio_executed"].astype(bool)].copy()
    if executed.empty:
        return pd.DataFrame(columns=pd.Index(MTM_DAILY_RETURN_COLUMNS))

    executed["entry_time"] = pd.to_datetime(executed["entry_time"], utc=True)
    executed["exit_time"] = pd.to_datetime(executed["exit_time"], utc=True)
    start = executed["entry_time"].min().floor("D")
    end = executed["exit_time"].max().floor("D")
    calendar = pd.date_range(start, end, freq="D", tz="UTC")
    daily_pnl = pd.Series(0.0, index=calendar, dtype=float)

    daily_marks_by_symbol: dict[str, pd.DataFrame] = {}
    for symbol in executed["ticker"].astype(str).unique():
        frame = bars_by_symbol.get(symbol)
        if frame is None:
            raise MetricInputError(detail=f"MTM bars are missing executed symbol: {symbol}")
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
            raise MetricInputError(detail=f"MTM bars for {symbol} must use a timezone-aware DatetimeIndex")
        if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
            raise MetricInputError(detail=f"MTM bars for {symbol} must have a unique chronological index")
        if "close" not in frame.columns:
            raise MetricInputError(detail=f"MTM bars for {symbol} are missing close prices")
        close = frame["close"].astype(float)
        if close.empty or not np.isfinite(close.to_numpy(dtype=float)).all() or bool((close <= 0.0).any()):
            raise MetricInputError(detail=f"MTM bars for {symbol} must contain finite positive closes")
        close.index = close.index.tz_convert("UTC")
        daily_marks_by_symbol[symbol] = (
            pd.DataFrame(
                {
                    "close": close.to_numpy(dtype=float),
                    "timestamp": close.index,
                },
                index=close.index,
            )
            .groupby(close.index.floor("D"), sort=True)
            .last()
        )

    for _, position in executed.iterrows():
        symbol = str(position["ticker"])
        daily_marks = daily_marks_by_symbol[symbol]
        entry_time = pd.Timestamp(position["entry_time"])
        exit_time = pd.Timestamp(position["exit_time"])
        entry_day = entry_time.floor("D")
        exit_day = exit_time.floor("D")
        entry_price = float(position["entry_price"])
        notional = float(position["position_size_usd"])
        realized_pnl = float(position["pnl_usd"])
        if (
            not math.isfinite(entry_price)
            or entry_price <= 0.0
            or not math.isfinite(notional)
            or notional < 0.0
            or not math.isfinite(realized_pnl)
        ):
            raise MetricInputError(detail=f"MTM position inputs are invalid for {symbol}")

        first_mark = daily_marks.index.searchsorted(entry_day, side="left")
        after_last_mark = daily_marks.index.searchsorted(exit_day, side="left")
        position_marks = daily_marks.iloc[first_mark:after_last_mark]
        if (
            not position_marks.empty
            and position_marks.index[0] == entry_day
            and pd.Timestamp(position_marks["timestamp"].iloc[0]) < entry_time
        ):
            position_marks = position_marks.iloc[1:]
        position_closes = position_marks["close"]
        direction = str(position["direction"]).lower()
        if direction not in {"long", "short"}:
            raise MetricInputError(detail=f"MTM position direction is invalid for {symbol}")
        sign = 1.0 if direction == "long" else -1.0
        previous_cumulative_pnl = 0.0

        for day in pd.date_range(entry_day, exit_day, freq="D", tz="UTC"):
            if day == exit_day:
                cumulative_pnl = realized_pnl
            else:
                close = position_closes.get(day)
                if close is None:
                    cumulative_pnl = previous_cumulative_pnl
                else:
                    cumulative_pnl = notional * sign * (float(close) / entry_price - 1.0)
            daily_pnl.loc[day] += cumulative_pnl - previous_cumulative_pnl
            previous_cumulative_pnl = cumulative_pnl

        position_error = abs(previous_cumulative_pnl - realized_pnl)
        position_scale = max(abs(realized_pnl), abs(notional), 1.0)
        if position_error > MTM_RECONCILIATION_TOLERANCE * position_scale:
            raise MetricInputError(detail=f"MTM position marks do not telescope for {symbol}")

    nav = float(INITIAL_CAPITAL)
    returns: list[float] = []
    for day, pnl in daily_pnl.items():
        if nav == 0.0:
            raise MetricInputError(detail=f"MTM daily return is undefined after NAV reached zero on {day.date()}")
        day_return = float(pnl) / nav
        if not math.isfinite(day_return):
            raise MetricInputError(detail="MTM daily returns contain non-finite values")
        returns.append(day_return)
        nav += float(pnl)

    realized_terminal_nav = float(INITIAL_CAPITAL + executed["pnl_usd"].astype(float).sum())
    compounded_terminal_nav = float(INITIAL_CAPITAL * np.prod(1.0 + np.asarray(returns, dtype=float)))
    scale = max(abs(realized_terminal_nav), 1.0)
    if (
        abs(nav - realized_terminal_nav) > MTM_RECONCILIATION_TOLERANCE * scale
        or abs(compounded_terminal_nav - realized_terminal_nav) > MTM_RECONCILIATION_TOLERANCE * scale
    ):
        raise MetricInputError(
            detail=(
                "MTM terminal NAV does not reconcile with the realized book: "
                f"mtm={nav:.12g}, compounded={compounded_terminal_nav:.12g}, "
                f"realized={realized_terminal_nav:.12g}"
            )
        )

    return pd.DataFrame(
        {
            "date": calendar.strftime("%Y-%m-%d"),
            "mtm_daily_return": np.asarray(returns, dtype=float),
        },
        columns=pd.Index(MTM_DAILY_RETURN_COLUMNS),
    )


def _return_moments(daily_returns: pd.DataFrame) -> tuple[float | None, float | None, float | None]:
    values = daily_returns["daily_return"].to_numpy(dtype=float)
    if len(values) < 2 or np.ptp(values) == 0.0:
        return None, None, None
    daily_sharpe = _finite_or_none(float(values.mean() / values.std(ddof=1)))
    if len(values) < 3:
        return daily_sharpe, None, None
    return daily_sharpe, _finite_or_none(float(skew(values))), _finite_or_none(float(kurtosis(values, fisher=False)))


def _mtm_metrics(mtm_daily_returns: pd.DataFrame) -> MtmMetrics:
    if mtm_daily_returns.empty:
        return MtmMetrics(sharpe=0.0, calmar=0.0, max_drawdown_pct=0.0)
    returns = pd.Series(
        mtm_daily_returns["mtm_daily_return"].to_numpy(dtype=float),
        index=pd.to_datetime(mtm_daily_returns["date"], utc=True),
    )
    template = book_executed_ledger(
        pd.DataFrame(columns=["entry_time", "exit_time", "pnl_usd"]),
        initial_capital=INITIAL_CAPITAL,
        booking="event",
        capital_base="nav",
    )
    report = PortfolioMetricCalculator().evaluate(
        replace(
            template,
            portfolio_returns=returns,
            benchmark_returns=pd.Series(0.0, index=returns.index),
            simulator_digest="sandbox-mtm-daily-v1",
        )
    )
    return MtmMetrics(
        sharpe=_finite_or_none(report.sharpe),
        calmar=_finite_or_none(report.calmar),
        max_drawdown_pct=_finite_or_none(abs(report.max_drawdown) * 100.0),
    )


def compute_run_artifacts(
    raw: pd.DataFrame,
    config: ResolvedSubmissionConfig,
    bars_by_symbol: Mapping[str, pd.DataFrame] | None = None,
) -> ComputedRunArtifacts:
    # The simulator sorts by (entry_time, confidence desc) with an unstable sort, so the raw-order
    # executed flags are recovered through an injected sequence key rather than replaying the sort.
    keyed = raw.reset_index(drop=True).copy()
    keyed["_sandbox_seq"] = np.arange(len(keyed))
    portfolio = simulate_portfolio(
        keyed,
        max_positions=MAX_POSITIONS,
        position_size_pct=POSITION_SIZE_PCT,
        initial_capital=INITIAL_CAPITAL,
        leverage=LEVERAGE,
        priority_col=PRIORITY_COLUMN,
    )
    executed_flags = (
        portfolio.set_index("_sandbox_seq")["portfolio_executed"].reindex(np.arange(len(keyed))).to_numpy(dtype=bool)
    )
    trades = _artifact_trades(raw, config.timeframe, executed=executed_flags)
    canonical, canonical_warnings = _canonical_metrics(portfolio)
    daily_returns, nav_warnings = _daily_returns(portfolio)
    mtm_daily_returns = _mtm_daily_returns(portfolio, bars_by_symbol) if bars_by_symbol is not None else None
    daily_sharpe, daily_skew, daily_kurtosis = _return_moments(daily_returns)
    return ComputedRunArtifacts(
        trades=trades,
        equity=_event_equity(portfolio),
        daily_returns=daily_returns,
        mtm_daily_returns=mtm_daily_returns,
        legacy=_legacy_metrics(raw, config),
        canonical=canonical,
        daily_return_sharpe=daily_sharpe,
        daily_return_skew=daily_skew,
        daily_return_kurtosis=daily_kurtosis,
        metric_warnings=canonical_warnings + nav_warnings,
        regime_matrix=_regime_matrix(portfolio, config),
        signal_weighting=_signal_weighting(raw),
    )


def build_local_run_metrics(
    computed: ComputedRunArtifacts,
    *,
    family: str,
    bars_version: str,
    simcore_sha: str,
) -> RunMetrics:
    mtm_frame = computed.mtm_daily_returns
    monte_carlo = build_monte_carlo_envelope(mtm_frame)
    return RunMetrics(
        schema_version=6,
        headline_engine="legacy",
        legacy=computed.legacy,
        canonical=computed.canonical,
        deflation=DeflationMetrics(
            family=family,
            family_n=0,
            global_n=0,
            family_dsr=None,
            dsr_threshold=DSR_THRESHOLD,
            dsr_input="daily_returns.csv:daily_return",
            dsr_n_observations=len(computed.daily_returns),
            family_sharpe_history=(),
            family_dsr_history=(),
            stamp=DeflationStamp.OFF_LEDGER,
            any_pass=False,
            warnings=(*computed.metric_warnings, "OFF-LEDGER / NON-GRADUABLE"),
        ),
        trial_measurement=TrialMeasurementProvenance(
            policy_version="sandbox-trial-measurement/v1",
            pinned_measurement_version=MeasurementVersion(
                bars_version=bars_version,
                simcore_sha=simcore_sha,
            ),
            behaviors_tested=0,
            imputed_zeros=0,
            duplicates_collapsed=0,
            unmeasurable_at_version=0,
        ),
        regime_matrix=computed.regime_matrix,
        mtm=_mtm_metrics(mtm_frame) if mtm_frame is not None else None,
        monte_carlo=monte_carlo,
        signal_weighting=computed.signal_weighting,
    )
