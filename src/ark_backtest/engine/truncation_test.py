"""
Chan's truncation test for detecting look-ahead bias in backtesting.

Compares two trade sets — one generated on a full dataset and one on a
truncated (shorter) dataset — to verify that trades **before** a per-ticker
boundary timestamp are identical.  If they differ, it means future data
leaked into feature computation or signal generation (look-ahead bias).

Algorithm:
    1. Filter both DataFrames to trades with ``entry_time < boundary[ticker]``.
    2. Drop the **last** trade per ticker (its exit may be affected by
       boundary proximity, so a difference there is expected).
    3. Compare remaining trades on key fields: ``direction``, ``entry_price``,
       ``entry_confidence``.

Usage::

    from src.ark_backtest.engine.truncation_test import compare_trades_for_truncation

    passed, msg = compare_trades_for_truncation(
        trades_full, trades_truncated,
        boundary={"BTCUSDT": pd.Timestamp("2025-06-01")},
    )
    assert passed, msg

Reference: Ernest P. Chan, *Machine Trading* (2017), Ch. 3 — backtest truncation.
"""

from __future__ import annotations

import pandas as pd


def compare_trades_for_truncation(
    trades_a: pd.DataFrame,
    trades_b: pd.DataFrame,
    boundary: dict[str, pd.Timestamp],
) -> tuple[bool, str]:
    """Compare two trade sets for look-ahead bias using Chan's truncation test.

    Filters both DataFrames to trades *before* the per-ticker boundary,
    drops the last trade per ticker (its exit may be affected by boundary
    proximity), and checks that the remaining trades are identical on key
    fields (direction, entry_price, entry_confidence).

    Args:
        trades_a: Trades from the full (or longer) dataset.
        trades_b: Trades from the truncated (or shorter) dataset.
        boundary: Per-ticker truncation timestamps.

    Returns:
        ``(passed, message)`` where *passed* is True if no look-ahead bias
        was detected.
    """
    compare_cols = ["direction", "entry_price", "entry_confidence"]

    def _filter(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        parts = []
        for ticker, ts in boundary.items():
            mask = (df["ticker"] == ticker) & (df["entry_time"] < ts)
            chunk = df.loc[mask].sort_values("entry_time")
            if len(chunk) > 1:
                chunk = chunk.iloc[:-1]  # drop last trade per ticker
            elif len(chunk) == 1:
                continue  # only one trade → skip (it's the "last")
            parts.append(chunk)
        if not parts:
            return pd.DataFrame(columns=df.columns)
        return pd.concat(parts).sort_values(["ticker", "entry_time"]).reset_index(drop=True)

    fa = _filter(trades_a)
    fb = _filter(trades_b)

    if fa.empty and fb.empty:
        return True, "PASS — no comparable trades before boundary"

    if len(fa) != len(fb):
        return False, f"FAIL — trade count mismatch before boundary: {len(fa)} vs {len(fb)}"

    for col in compare_cols:
        if col not in fa.columns or col not in fb.columns:
            continue
        if not fa[col].reset_index(drop=True).equals(fb[col].reset_index(drop=True)):
            return False, f"FAIL — {col} differs on pre-boundary trades"

    return True, "PASS — pre-boundary trades are identical"
