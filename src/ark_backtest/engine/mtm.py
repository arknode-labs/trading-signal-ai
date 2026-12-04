"""Dense fold-labeled mark-to-market portfolio-return series for ArkBacktest.

Issue #446 (epic #444, Monte Carlo adoption, ArkBacktest track). ArkBacktest's
existing returns surface is *per-trade* PnL (``all_returns`` in
``backtest_engine.py`` is ``combined_all["pnl_pct"].values``), and its fold
results discard the trade path with no fold label. Neither can feed the shared
Monte Carlo core (#445), which needs a *dense daily portfolio path* whose blocks
respect walk-forward fold boundaries.

This module builds the missing piece: a canonical, dense **daily** mark-to-market
(MTM) portfolio-return series produced from **out-of-sample (OOS) folds only**,
after portfolio construction, with every row carrying a ``fold_id`` and a
calendar ``date``. It contains every calendar day covered by an evaluated OOS
fold window, while training and embargo gaps between windows are absent.

Reconciliation contract
-----------------------
The MTM series marks each open position to market on every calendar day it is
held, spreading the position's realized return geometrically across its holding
days so the daily marks **telescope** to the realized trade return. Position
notional is fixed at entry from either the executed portfolio ledger or the
running NAV fallback, and daily dollar P&L accrues additively onto a single cash
NAV. Because per-position dollar P&L is additive and each position's daily marks
telescope to its realized dollar P&L, the MTM terminal NAV is **invariant to
concurrency** and reconciles *exactly* with the same positions booked
lump-on-exit (the "realized book"). Concurrency and intra-hold marking show up
in the daily *path* (drawdowns, daily volatility) -- which is precisely the path
risk the downstream Monte Carlo layer measures -- without perturbing terminal
wealth.

This is a distinct MTM effort from the sandbox #434 work and shares no code with
it; the sandbox has no walk-forward folds, ArkBacktest does
(``WalkForwardValidator``).

No Monte Carlo logic lives here (that is #447): this module only emits the typed
dense-daily-returns contract the shared core consumes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Canonical column names for the dense daily MTM frame. Kept as constants so the
# shared Monte Carlo core (#445) and the fold-aware MC reports (#447) bind to one
# spelling rather than string literals scattered across call sites.
DATE_COL = "date"
FOLD_ID_COL = "fold_id"
RETURN_COL = "portfolio_return"
MTM_COLUMNS = (DATE_COL, FOLD_ID_COL, RETURN_COL)

# Default terminal-NAV reconciliation tolerance (relative). The MTM and realized
# books are algebraically identical, so drift beyond this is a telescoping bug
# (dropped day, off-by-one holding window, wrong per-day relative), not a
# modeling difference.
DEFAULT_RECONCILIATION_TOLERANCE = 1e-9


@dataclass(frozen=True)
class DenseMTMSeries:
    """Dense daily MTM portfolio-return series, fold- and date-labeled.

    This is the ArkBacktest-side typed input the shared Monte Carlo core (#445)
    consumes. There is one row per calendar day covered by an evaluated OOS
    fold window; training and embargo gaps between windows are absent. Every
    emitted row carries ``fold_id`` and ``date``.

    Attributes:
        frame: Dense-within-OOS-windows daily frame with columns ``date``
            (``datetime64[ns]``, normalized to midnight, strictly increasing),
            ``fold_id`` (``int``, the walk-forward fold whose OOS test window
            contains the day), and ``portfolio_return`` (``float``, the day's
            MTM portfolio simple return; structural zero on covered days with
            no open position).
        terminal_nav: Terminal NAV of the compounded MTM daily series
            (``capital_base * prod(1 + portfolio_return)``).
        realized_terminal_nav: Terminal NAV of the same positions booked
            lump-on-exit with identical entry notionals (the realized book).
        capital_base: Starting capital the NAVs are expressed against.
        capital_fraction: Per-position notional as a fraction of NAV at entry.
        reconciliation_tolerance: Relative tolerance enforced between
            ``terminal_nav`` and ``realized_terminal_nav``.
        oos_intervals: Contiguous day-aligned OOS intervals used to validate
            density while permitting a fold's multi-ticker union to be
            disconnected.
    """

    frame: pd.DataFrame
    terminal_nav: float
    realized_terminal_nav: float
    capital_base: float
    capital_fraction: float
    reconciliation_tolerance: float = DEFAULT_RECONCILIATION_TOLERANCE
    oos_intervals: tuple[tuple[int, pd.Timestamp, pd.Timestamp], ...] = ()

    def __post_init__(self) -> None:
        if not np.isfinite(self.capital_base) or self.capital_base == 0.0:
            raise ValueError("capital_base must be finite and non-zero")
        if not np.isfinite(self.terminal_nav) or not np.isfinite(self.realized_terminal_nav):
            raise ValueError("terminal NAV values must be finite")
        frame = self.frame
        if frame.empty:
            raise ValueError("DenseMTMSeries.frame must contain at least one OOS day")
        missing = [c for c in MTM_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"DenseMTMSeries.frame missing columns: {missing}")

        if list(frame.columns) != list(MTM_COLUMNS):
            raise ValueError(
                f"DenseMTMSeries.frame columns must be exactly {MTM_COLUMNS} in order, got {tuple(frame.columns)}"
            )

        dates = frame[DATE_COL]
        if not pd.api.types.is_datetime64_any_dtype(dates):
            raise ValueError("date column must be datetime64")
        if dates.isna().any():
            raise ValueError("date column must not contain NaT")
        if not dates.is_monotonic_increasing or dates.duplicated().any():
            raise ValueError("date column must be strictly increasing (one row per calendar day)")

        fold_ids = frame[FOLD_ID_COL]
        if not pd.api.types.is_integer_dtype(fold_ids):
            raise ValueError("fold_id column must be integer-typed")
        # Every emitted row is OOS. A negative fold_id is the sentinel for a day
        # not covered by any fold's test window; its presence would mean a
        # training-period (or gap) row leaked into the series.
        if (fold_ids < 0).any():
            raise ValueError("series contains non-OOS rows (fold_id < 0); training rows must not enter")

        if self.oos_intervals:
            expected: dict[pd.Timestamp, int] = {}
            for fold_id, start, end in self.oos_intervals:
                start = pd.Timestamp(start).normalize()
                end = pd.Timestamp(end).normalize()
                if fold_id < 0 or end < start:
                    raise ValueError("oos_intervals must contain valid non-negative fold windows")
                for day in pd.date_range(start, end, freq="D"):
                    existing = expected.get(day)
                    if existing is not None and existing != fold_id:
                        raise ValueError("oos_intervals assign one calendar day to multiple folds")
                    expected[day] = fold_id
            actual = {pd.Timestamp(day): int(fold_id) for day, fold_id in zip(dates, fold_ids)}
            if actual != expected:
                raise ValueError("frame must contain exactly one row for every covered OOS calendar day")
        else:
            fold_arr = fold_ids.to_numpy()
            day_arr = dates.to_numpy()
            one_day = np.timedelta64(1, "D")
            same_fold = fold_arr[1:] == fold_arr[:-1]
            gaps = np.diff(day_arr)
            if np.any(same_fold & (gaps != one_day)):
                raise ValueError("date column has gaps within a fold; series must be dense per OOS fold window")

        returns = frame[RETURN_COL]
        if not pd.api.types.is_float_dtype(returns):
            raise ValueError("portfolio_return column must be float-typed")
        if returns.isna().any() or np.isinf(returns.to_numpy()).any():
            raise ValueError("portfolio_return column must be finite")

        compounded_terminal = float(self.capital_base * np.prod(1.0 + returns.to_numpy()))
        if not np.isfinite(compounded_terminal) or not np.isfinite(self.terminal_nav):
            raise ValueError("compounded frame and terminal NAV must be finite")
        frame_denom = abs(self.terminal_nav) or 1.0
        frame_rel_err = abs(compounded_terminal - self.terminal_nav) / frame_denom
        if frame_rel_err > self.reconciliation_tolerance:
            raise ValueError(
                "compounded frame does not reconcile with terminal NAV: "
                f"compounded={compounded_terminal!r} terminal={self.terminal_nav!r} "
                f"rel_err={frame_rel_err:.3e} > tol={self.reconciliation_tolerance:.3e}"
            )

        denom = abs(self.realized_terminal_nav) or 1.0
        rel_err = abs(self.terminal_nav - self.realized_terminal_nav) / denom
        if rel_err > self.reconciliation_tolerance:
            raise ValueError(
                "MTM terminal NAV does not reconcile with realized book: "
                f"mtm={self.terminal_nav!r} realized={self.realized_terminal_nav!r} "
                f"rel_err={rel_err:.3e} > tol={self.reconciliation_tolerance:.3e}"
            )

    @property
    def portfolio_returns(self) -> pd.Series:
        """Date-indexed daily return Series (shared-core / metrics convenience)."""
        return pd.Series(
            self.frame[RETURN_COL].to_numpy(),
            index=pd.DatetimeIndex(self.frame[DATE_COL], name=DATE_COL),
            name=RETURN_COL,
        )

    @property
    def reconciliation_error(self) -> float:
        """Relative terminal-NAV error between the MTM and realized books."""
        denom = abs(self.realized_terminal_nav) or 1.0
        return abs(self.terminal_nav - self.realized_terminal_nav) / denom

    @property
    def oos_span(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """(first, last) calendar day of the evaluated OOS span."""
        return pd.Timestamp(self.frame[DATE_COL].iloc[0]), pd.Timestamp(self.frame[DATE_COL].iloc[-1])

    @property
    def fold_ids(self) -> list[int]:
        """Distinct OOS fold ids present, in ascending order."""
        return sorted(int(f) for f in self.frame[FOLD_ID_COL].unique())

    def to_frame(self) -> pd.DataFrame:
        """Return a defensive copy of the dense daily frame."""
        return self.frame.copy()

    def to_json_dict(self) -> dict:
        """Compact JSON-serializable representation for report artifacts."""
        first, last = self.oos_span
        return {
            "schema": "arkbacktest.dense_mtm.v1",
            "columns": list(MTM_COLUMNS),
            "n_days": len(self.frame),
            "fold_ids": self.fold_ids,
            "oos_span": [first.isoformat(), last.isoformat()],
            "capital_base": float(self.capital_base),
            "capital_fraction": float(self.capital_fraction),
            "terminal_nav": float(self.terminal_nav),
            "realized_terminal_nav": float(self.realized_terminal_nav),
            "reconciliation_error": float(self.reconciliation_error),
            "reconciliation_tolerance": float(self.reconciliation_tolerance),
            "oos_intervals": [
                {
                    FOLD_ID_COL: int(fold_id),
                    "start": pd.Timestamp(start).isoformat(),
                    "end": pd.Timestamp(end).isoformat(),
                }
                for fold_id, start, end in self.oos_intervals
            ],
            "rows": [
                {
                    DATE_COL: pd.Timestamp(row[DATE_COL]).isoformat(),
                    FOLD_ID_COL: int(row[FOLD_ID_COL]),
                    RETURN_COL: float(row[RETURN_COL]),
                }
                for _, row in self.frame.iterrows()
            ],
        }


@dataclass(frozen=True)
class _Position:
    """One OOS trade reduced to the fields the MTM book needs."""

    fold_id: int
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_day: pd.Timestamp
    exit_day: pd.Timestamp
    realized_return: float  # simple return, pnl_pct / 100
    executed_notional: float | None
    executed_pnl: float | None


@dataclass(frozen=True)
class _OOSInterval:
    fold_id: int
    ticker: str | None
    start: pd.Timestamp
    end: pd.Timestamp


def _as_timestamp(value: object, field: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError(f"{field} must not be NaT")
    if timestamp.tz is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp


def _merged_windows(intervals: list[_OOSInterval]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for interval in sorted(intervals, key=lambda item: (item.start, item.end)):
        if windows and interval.start <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(windows[-1][1], interval.end))
        else:
            windows.append((interval.start, interval.end))
    return windows


def _coverage_from_intervals(
    intervals: list[_OOSInterval],
) -> tuple[dict[pd.Timestamp, int], tuple[tuple[int, pd.Timestamp, pd.Timestamp], ...]]:
    candidates: dict[pd.Timestamp, set[int]] = {}
    for interval in intervals:
        for day in pd.date_range(interval.start.normalize(), interval.end.normalize(), freq="D"):
            candidates.setdefault(day, set()).add(interval.fold_id)

    coverage = {day: min(fold_ids) for day, fold_ids in candidates.items()}
    return coverage, _aligned_coverage_intervals(coverage)


def _aligned_coverage_intervals(
    coverage: dict[pd.Timestamp, int],
) -> tuple[tuple[int, pd.Timestamp, pd.Timestamp], ...]:
    aligned: list[tuple[int, pd.Timestamp, pd.Timestamp]] = []
    for day in sorted(coverage):
        fold_id = coverage[day]
        if aligned and aligned[-1][0] == fold_id and day == aligned[-1][2] + pd.Timedelta(days=1):
            aligned[-1] = (fold_id, aligned[-1][1], day)
        else:
            aligned.append((fold_id, day, day))
    return tuple(aligned)


def _mark_positions(
    indices: list[int],
    active_value: dict[int, float],
    daily_relative: np.ndarray,
) -> float:
    pnl = 0.0
    for idx in indices:
        value = active_value[idx]
        new_value = value * daily_relative[idx]
        pnl += new_value - value
        active_value[idx] = new_value
    return pnl


def build_dense_mtm_series(
    labeled_trades: pd.DataFrame,
    fold_spans: pd.DataFrame,
    *,
    capital_base: float = 1.0,
    capital_fraction: float = 1.0,
    reconciliation_tolerance: float = DEFAULT_RECONCILIATION_TOLERANCE,
) -> DenseMTMSeries | None:
    """Build the dense fold-labeled daily MTM portfolio-return series.

    Args:
        labeled_trades: OOS trades with ``fold_id`` (int), ``entry_time`` and
            ``exit_time`` (datetime). Executed portfolio ledgers provide both
            ``position_size_usd`` and ``pnl_usd``; other ledgers provide
            ``pnl_pct`` (float, percent). One row per trade. Order does not
            matter.
        fold_spans: Portfolio-level OOS fold windows with columns ``fold_id``,
            ``test_start``, ``test_end``. One row per (fold, ticker) or per fold;
            windows are unioned per ``fold_id`` to form the evaluated OOS span.
            The lower fold id owns an unmarked shared boundary day; a day with
            marks from one fold is owned by that fold.
        capital_base: Starting NAV.
        capital_fraction: Per-position notional as a fraction of NAV at entry
            (``1.0`` deploys a full unit per position; concurrent positions then
            lever gross, matching the existing per-trade book's implicit
            assumption and recovering its terminal NAV when trades never
            overlap).
        reconciliation_tolerance: Relative terminal-NAV tolerance.

    Returns:
        A :class:`DenseMTMSeries`, including an all-zero series when evaluated
        OOS spans contain no trades, or ``None`` when there are no OOS spans.

    Raises:
        ValueError: If a trade falls outside its labeled fold's OOS window
            (a training-period leak), multiple folds mark one calendar day,
            daily return is undefined after ruin, or required columns are absent.
    """
    for col in (FOLD_ID_COL, "test_start", "test_end"):
        if col not in fold_spans.columns:
            raise ValueError(f"fold_spans missing required column: {col!r}")
    if fold_spans.empty:
        return None

    intervals: list[_OOSInterval] = []
    has_span_ticker = "ticker" in fold_spans.columns
    for _, span in fold_spans.iterrows():
        fold_id = int(span[FOLD_ID_COL])
        if fold_id < 0:
            raise ValueError("fold_spans must contain only OOS fold_id values")
        start = _as_timestamp(span["test_start"], "test_start")
        end = _as_timestamp(span["test_end"], "test_end")
        if end < start:
            raise ValueError(f"fold {fold_id} test_end precedes test_start")
        ticker = str(span["ticker"]) if has_span_ticker and pd.notna(span["ticker"]) else None
        intervals.append(_OOSInterval(fold_id=fold_id, ticker=ticker, start=start, end=end))

    coverage, oos_intervals = _coverage_from_intervals(intervals)
    calendar = pd.DatetimeIndex(sorted(coverage))
    if float(capital_base) == 0.0:
        raise ValueError("daily portfolio return is undefined when NAV starts at zero")

    if labeled_trades is None or labeled_trades.empty:
        frame = pd.DataFrame(
            {
                DATE_COL: calendar,
                FOLD_ID_COL: np.array([coverage[day] for day in calendar], dtype=int),
                RETURN_COL: np.zeros(len(calendar), dtype=float),
            }
        )
        return DenseMTMSeries(
            frame=frame,
            terminal_nav=float(capital_base),
            realized_terminal_nav=float(capital_base),
            capital_base=float(capital_base),
            capital_fraction=float(capital_fraction),
            reconciliation_tolerance=reconciliation_tolerance,
            oos_intervals=oos_intervals,
        )

    for col in (FOLD_ID_COL, "entry_time", "exit_time"):
        if col not in labeled_trades.columns:
            raise ValueError(f"labeled_trades missing required column: {col!r}")

    has_notional = "position_size_usd" in labeled_trades.columns
    has_executed_pnl = "pnl_usd" in labeled_trades.columns
    if has_notional != has_executed_pnl:
        raise ValueError("executed trades must provide both 'position_size_usd' and 'pnl_usd'")
    executed_mode = has_notional and has_executed_pnl
    if not executed_mode and "pnl_pct" not in labeled_trades.columns:
        raise ValueError("labeled_trades missing required column: 'pnl_pct'")

    by_fold: dict[int, list[_OOSInterval]] = {}
    by_fold_ticker: dict[tuple[int, str], list[_OOSInterval]] = {}
    for interval in intervals:
        by_fold.setdefault(interval.fold_id, []).append(interval)
        if interval.ticker is not None:
            by_fold_ticker.setdefault((interval.fold_id, interval.ticker), []).append(interval)

    positions: list[_Position] = []
    for _, trade in labeled_trades.iterrows():
        fold_id = int(trade[FOLD_ID_COL])
        if fold_id < 0:
            raise ValueError("labeled_trades must contain only OOS fold_id values")
        entry_time = _as_timestamp(trade["entry_time"], "entry_time")
        exit_time = _as_timestamp(trade["exit_time"], "exit_time")
        if exit_time < entry_time:
            raise ValueError(f"trade exit precedes entry: {entry_time} -> {exit_time}")
        candidates = by_fold.get(fold_id)
        if candidates is None:
            raise ValueError(f"trade references unknown fold_id={fold_id}")

        if "ticker" in labeled_trades.columns and pd.notna(trade.get("ticker")):
            ticker = str(trade["ticker"])
            candidates = by_fold_ticker.get((fold_id, ticker))
            if candidates is None:
                raise ValueError(f"trade references unknown OOS span for fold_id={fold_id}, ticker={ticker!r}")

        windows = _merged_windows(candidates)
        if not any(start <= entry_time and exit_time <= end for start, end in windows):
            raise ValueError(
                f"trade [{entry_time.isoformat()}..{exit_time.isoformat()}] escapes its OOS fold "
                f"{fold_id} intervals; "
                "training-period rows must never enter the MTM series"
            )

        executed_notional: float | None = None
        executed_pnl: float | None = None
        if executed_mode:
            executed_notional = float(trade["position_size_usd"])
            executed_pnl = float(trade["pnl_usd"])
            if not np.isfinite(executed_notional) or executed_notional < 0.0:
                raise ValueError("position_size_usd must be finite and non-negative")
            if not np.isfinite(executed_pnl):
                raise ValueError("pnl_usd must be finite")
            if executed_notional == 0.0:
                if executed_pnl != 0.0:
                    raise ValueError("zero-notional executed trade must have zero pnl_usd")
                realized_return = 0.0
            else:
                realized_return = executed_pnl / executed_notional
        else:
            pnl_pct = float(trade["pnl_pct"])
            if not np.isfinite(pnl_pct):
                raise ValueError("pnl_pct must be finite")
            realized_return = pnl_pct / 100.0
        if realized_return < -1.0:
            raise ValueError("geometric MTM marking requires realized return >= -100%")

        positions.append(
            _Position(
                fold_id=fold_id,
                entry_time=entry_time,
                exit_time=exit_time,
                entry_day=entry_time.normalize(),
                exit_day=exit_time.normalize(),
                realized_return=realized_return,
                executed_notional=executed_notional,
                executed_pnl=executed_pnl,
            )
        )

    entries_by_time: dict[pd.Timestamp, list[int]] = {}
    exits_by_time: dict[pd.Timestamp, list[int]] = {}
    events_by_day: dict[pd.Timestamp, set[pd.Timestamp]] = {}
    for idx, pos in enumerate(positions):
        entries_by_time.setdefault(pos.entry_time, []).append(idx)
        exits_by_time.setdefault(pos.exit_time, []).append(idx)
        events_by_day.setdefault(pos.entry_day, set()).add(pos.entry_time)
        events_by_day.setdefault(pos.exit_day, set()).add(pos.exit_time)

    # Per-position geometric daily relative so marks telescope to the realized
    # return: prod over holding days of (1 + mark) == 1 + realized_return.
    hold_days = np.array([(pos.exit_day - pos.entry_day).days + 1 for pos in positions], dtype=int)
    daily_relative = np.array(
        [(1.0 + pos.realized_return) ** (1.0 / d) for pos, d in zip(positions, hold_days)],
        dtype=float,
    )

    nav = float(capital_base)
    active_value: dict[int, float] = {}
    realized_terminal = float(capital_base)

    dates_out: list[pd.Timestamp] = []
    folds_out: list[int] = []
    returns_out: list[float] = []

    for day in calendar:
        nav_start = nav
        if nav_start == 0.0:
            raise ValueError(f"daily portfolio return is undefined after NAV reached zero on {day.date()}")
        day_pnl = 0.0
        marked_folds: set[int] = set()
        for timestamp in sorted(events_by_day.get(day, ())):
            exiting = exits_by_time.get(timestamp, [])
            existing_exits = [idx for idx in exiting if idx in active_value]
            marked_folds.update(positions[idx].fold_id for idx in existing_exits if active_value[idx] != 0.0)
            event_pnl = _mark_positions(existing_exits, active_value, daily_relative)
            nav += event_pnl
            day_pnl += event_pnl
            for idx in existing_exits:
                active_value.pop(idx)

            entering = entries_by_time.get(timestamp, [])
            entry_nav = nav
            for idx in entering:
                position = positions[idx]
                notional = (
                    position.executed_notional
                    if position.executed_notional is not None
                    else capital_fraction * entry_nav
                )
                active_value[idx] = notional
                realized_terminal += (
                    position.executed_pnl if position.executed_pnl is not None else notional * position.realized_return
                )

            immediate_exits = [idx for idx in exiting if idx in active_value]
            marked_folds.update(positions[idx].fold_id for idx in immediate_exits if active_value[idx] != 0.0)
            event_pnl = _mark_positions(immediate_exits, active_value, daily_relative)
            nav += event_pnl
            day_pnl += event_pnl
            for idx in immediate_exits:
                active_value.pop(idx)

        end_of_day = list(active_value)
        marked_folds.update(positions[idx].fold_id for idx in end_of_day if active_value[idx] != 0.0)
        close_pnl = _mark_positions(end_of_day, active_value, daily_relative)
        nav += close_pnl
        day_pnl += close_pnl
        if len(marked_folds) > 1:
            raise ValueError(
                f"calendar day {day.date()} marks positions from multiple OOS folds: {sorted(marked_folds)}"
            )
        if marked_folds:
            coverage[day] = next(iter(marked_folds))
        day_return = day_pnl / nav_start

        dates_out.append(day)
        folds_out.append(coverage[day])
        returns_out.append(day_return)

    oos_intervals = _aligned_coverage_intervals(coverage)

    frame = pd.DataFrame(
        {
            DATE_COL: pd.DatetimeIndex(dates_out),
            FOLD_ID_COL: np.array(folds_out, dtype=int),
            RETURN_COL: np.array(returns_out, dtype=float),
        }
    )

    return DenseMTMSeries(
        frame=frame,
        terminal_nav=nav,
        realized_terminal_nav=realized_terminal,
        capital_base=float(capital_base),
        capital_fraction=float(capital_fraction),
        reconciliation_tolerance=reconciliation_tolerance,
        oos_intervals=oos_intervals,
    )
