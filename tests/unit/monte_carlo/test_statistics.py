"""Reference path-risk statistic tests."""

from __future__ import annotations

import numpy as np

from src.monte_carlo.statistics import max_drawdown


def test_max_drawdown_counts_loss_from_initial_capital() -> None:
    assert max_drawdown(np.array([-0.5, 0.1])) == 0.5
