# Data and feature schema

Place one file per instrument and timeframe in a local directory and name it `<ticker>_<timeframe>.parquet`, for example `DEMO-USD_1h.parquet`. Use one bar per timestamp and sorted, UTC-aligned, regularly spaced rows. Keep gaps explicit. A next-open fill uses the next available row.

| Column | Type | Meaning |
| --- | --- | --- |
| `timestamp` | UTC timestamp | Start of the candle |
| `open`, `high`, `low`, `close` | Positive numeric | OHLC prices. High and low enclose open and close |
| `volume` | Nonnegative numeric | Volume in a consistent unit |

Edit `data.source_dir`, `data.tickers`, `data.timeframe` and the fold periods in the walk-forward YAML. The CLI resolves local paths from the working directory. Date filters include the full end date in UTC.

To feed the sandbox, stage the same files into its content-addressed bar cache.

```sh
python -m src.sandbox.parquet_source --bars-dir results/bars \
  --store-root results/sandbox --symbols DEMO-USD SAMPLE-USD --timeframe 1h
```

Use sandbox symbols of the form `SYMBOL-USD` in uppercase and keep the symbol, timeframe and window in `run.yaml` aligned with the cache. The seal must cover the run's end date. Supply a simulator revision that identifies the checkout.

At decision bar `t`, momentum compares closes at `t-1` and `t-1-lookback`. Each of the other eight model features also ends at `t-1`. They are ROC over 5 and 10 bars, 14-bar Wilder RSI, normalized MACD (12 and 26-bar EMAs), 20-bar relative volume, 10-bar return standard deviation, 14-bar Wilder ATR and 20-bar Bollinger width. Features with insufficient warmup are omitted with their candidate rows. Candidate entry is the next open. The fixed-horizon research exit uses the open six bars after entry in the demo. The profitability label reflects the outcome after fees and slippage.
