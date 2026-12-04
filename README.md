# Trading Signal AI

A CPU-first toolkit for OHLCV features, walk-forward XGBoost research, backtests and isolated local strategy runs. The example uses lagged momentum on generated prices for fictitious instruments.

For research and education only. The software and its outputs do not constitute financial advice.

## Quickstart

Use Linux x86-64 with Python 3.12, Bubblewrap (`bwrap`), `prlimit` (util-linux), and `libgomp` for the CPU XGBoost wheel. The sandbox requires a host that permits Bubblewrap to create namespaces. On Debian or Ubuntu the system packages are `bubblewrap`, `util-linux`, `libgomp1` and `python3.12-venv` when using the distribution's Python 3.12.

From the repository root, install the dependencies once.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the example and tests. These commands work offline after installation.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m examples.synthetic
python -m src.ark_quant --config configs/research/walkforward_momentum.yaml
python -m src.sandbox.cli run examples/sandbox/submission.py examples/sandbox/run.yaml \
  --local --store-root results/sandbox --end-date-seal 2024-04-15 \
  --simcore-sha "$(git rev-parse HEAD)"
python -m pytest -q
```

- The generator reports `Published 5808 synthetic hourly bars`.
- ArkQuant reports two out-of-sample folds for March and April 2024 and writes `results/walkforward/wf_lagged_momentum_h6_report.md` and accompanying CSVs.
- The sandbox prints JSON with a run ID, a positive closed-trade count, and the `OFF_LEDGER` stamp. Inspect `results/sandbox/artifacts/<run_id>/metrics.json` or open `results/sandbox/reports/<run_id>/report.html`. The run ID changes on each invocation.

Two optional views of the same momentum rule use the vectorized cross-asset engine and the raw-rule walk-forward backtester.

```sh
python -m src.ark_quant.cross_asset.example
python -m src.ark_backtest --source-dir results/bars --timeframe 1h --tickers DEMO-USD,SAMPLE-USD
```

The first prints canonical portfolio metrics for a two-instrument synthetic panel. The second writes JSON and Markdown under `results/backtests/`.

See the [data and feature schema](docs/data-schema.md), [backtest guide](docs/backtest.md), and [Monte Carlo notes](src/monte_carlo/README.md).

## License

Apache License 2.0. [LICENSE](LICENSE) and [NOTICE](NOTICE).
