# Monte Carlo risk checks

The standalone core resamples observed daily returns into synthetic paths. It can estimate drawdown and terminal NAV sensitivity from an out-of-sample series. Use whole date rows so assets active on the same date remain aligned.

`ReturnsPanel` describes the dated input. `SamplerSpec` selects fixed-length moving blocks or stationary blocks with a specified mean length. `run_bootstrap` derives replicate seeds from the master seed and run identity. Results are reduced in replicate order independently of worker scheduling.

ArkBacktest can include a fold-aware risk envelope when `analysis.monte_carlo.enabled` is true. By default blocks are sampled within each fold. Review several block lengths and check that each fold is long enough to support them. A resampled envelope describes the observed data and assumptions, including the costs already embedded in the input.
