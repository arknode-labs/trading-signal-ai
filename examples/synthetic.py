"""Generate synthetic hourly OHLCV Parquet and publish the local sandbox cache."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.sandbox.parquet_source import publish_parquet_bars


def generate(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", "2024-05-01", freq="h", inclusive="left", tz="UTC")
    step = np.arange(len(dates))
    for ticker, base, phase in (("DEMO-USD", 100.0, 0.0), ("SAMPLE-USD", 70.0, 1.5)):
        returns = 0.001 * np.sin(step / 21 + phase) + rng.normal(0, 0.002, len(step))
        close = base * np.exp(returns.cumsum())
        opening = np.r_[base, close[:-1]]
        spread = rng.uniform(0.0005, 0.003, len(step))
        pd.DataFrame({
            "timestamp": dates,
            "open": opening,
            "high": np.maximum(opening, close) * (1 + spread),
            "low": np.minimum(opening, close) * (1 - spread),
            "close": close,
            "volume": rng.uniform(500, 1500, len(step)),
        }).to_parquet(directory / f"{ticker}_1h.parquet", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars-dir", type=Path, default=Path("results/bars"))
    parser.add_argument("--store-root", type=Path, default=Path("results/sandbox"))
    args = parser.parse_args()
    generate(args.bars_dir)
    manifest = publish_parquet_bars(args.bars_dir, args.store_root, ("DEMO-USD", "SAMPLE-USD"), "1h")
    print(f"Published {manifest.row_count} synthetic hourly bars")


if __name__ == "__main__":
    main()
