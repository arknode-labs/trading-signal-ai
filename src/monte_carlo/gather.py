"""Cross-sectional gather primitives shared across bootstrap consumers.

Two representations of the same idea — *resample calendar dates, then take every
row that shares a sampled date* — so tickers are never resampled independently:

* Dense panels use :meth:`ReturnsPanel.resample` (rectangular fancy indexing).
* Long/ragged panels, where each date owns a variable number of ticker rows, use
  :func:`gather_grouped`. This is the gather extracted from the IC-specific code in
  ``conditional_ic`` (``row_idx = concatenate([timestamp_rows[p] for p in positions])``),
  generalized into a framework-agnostic helper.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def group_rows_by_date(date_codes: np.ndarray, n_dates: int) -> tuple[np.ndarray, ...]:
    """Return, per date code ``0..n_dates-1``, the row positions sharing that date.

    ``date_codes`` is a per-row integer labeling (e.g. from ``pandas.factorize``);
    the result is the ragged row grouping :func:`gather_grouped` consumes.
    """
    return tuple(np.flatnonzero(date_codes == code) for code in range(n_dates))


def gather_grouped(date_row_groups: Sequence[np.ndarray], date_positions: np.ndarray) -> np.ndarray:
    """Concatenate the row indices of every sampled date, in sampled order.

    For each drawn date position, all rows sharing that date are taken together,
    preserving the cross-section (common shocks, portfolio correlation) exactly as
    the moving-block bootstrap in ``conditional_ic`` did.
    """
    if len(date_row_groups) == 0:
        return np.empty(0, dtype=np.intp)
    return np.concatenate([date_row_groups[position] for position in date_positions])
