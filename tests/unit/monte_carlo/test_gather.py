"""Cross-sectional gather tests: whole dates travel together, never per-ticker."""

from __future__ import annotations

import numpy as np

from src.monte_carlo.gather import gather_grouped, group_rows_by_date


def test_group_rows_by_date_partitions_rows_by_code() -> None:
    # Given: a long panel where three rows share date 0, two share date 1, one is date 2.
    date_codes = np.array([0, 0, 1, 0, 2, 1])

    # When: rows are grouped by date.
    groups = group_rows_by_date(date_codes, n_dates=3)

    # Then: each group holds exactly the row positions of that date.
    assert [g.tolist() for g in groups] == [[0, 1, 3], [2, 5], [4]]


def test_gather_grouped_concatenates_all_rows_of_each_sampled_date() -> None:
    # Given: two dates, the first with two ticker rows and the second with one.
    groups = (np.array([0, 1]), np.array([2]))

    # When: date 1 is sampled, then date 0 twice.
    row_idx = gather_grouped(groups, np.array([1, 0, 0]))

    # Then: every row of a sampled date comes along, in sampled order.
    assert row_idx.tolist() == [2, 0, 1, 0, 1]


def test_gather_preserves_the_cross_section_of_a_shared_date() -> None:
    # Given: two tickers observed on each of three dates in a long layout.
    #   rows: (date, ticker) = (0,A),(0,B),(1,A),(1,B),(2,A),(2,B)
    date_codes = np.array([0, 0, 1, 1, 2, 2])
    ticker = np.array(["A", "B", "A", "B", "A", "B"])
    groups = group_rows_by_date(date_codes, n_dates=3)

    # When: a single date is sampled.
    row_idx = gather_grouped(groups, np.array([1]))

    # Then: both tickers of that date are gathered together — the cross-section is intact.
    assert set(ticker[row_idx]) == {"A", "B"}
    assert set(date_codes[row_idx]) == {1}


def test_gather_grouped_handles_empty_groups() -> None:
    result = gather_grouped((), np.array([], dtype=np.intp))
    assert result.shape == (0,)
