# Backtest guide

Use chronological folds to measure stability across periods. Fit the model, calibration and any fitted preprocessing inside each fold's training slice. The demo uses expanding training history and two monthly test folds. Its purge excludes training labels that end too close to the next test start. Test candidates must finish inside the corresponding test window.

Use the same features, units, costs and fill timing in each comparison. Inspect the candidate and filtered trade counts for each fold along with the portfolio report. A candidate may overlap other candidates. The walk-forward portfolio stage applies a capacity limit and books net PnL from accepted trades. The sandbox uses a position simulator with its own explicit cost and exit rules. Its local stamp denotes exploratory results.

Use the canonical portfolio metrics for headline returns. The standalone raw-rule backtest labels its overlapping candidate statistics as pooled trade statistics. Compounding them does not produce a portfolio return. Keep it separate from daily mark-to-market metrics. The optional block bootstrap uses daily return paths for a risk sensitivity check. See the [Monte Carlo notes](../src/monte_carlo/README.md).
