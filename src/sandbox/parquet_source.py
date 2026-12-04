"""Publish compatible local Parquet files into the sandbox cache."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from src.ark_train.config.base import DataSourceConfig
from src.ark_train.data.manager import ArkDataManager

from .bars import BarRefreshManifest, BarRow, BarScope, BarSourceBatch, refresh_bar_cache


@dataclass(frozen=True)
class ParquetBarSource:
    directory: Path

    def read_native_rows(self, scope: BarScope) -> BarSourceBatch:
        rows = []
        for timeframe in scope.timeframes:
            frame = ArkDataManager(DataSourceConfig(
                source_dir=self.directory, tickers=list(scope.symbols), timeframe=timeframe,
            )).load_data()
            for timestamp, opening, high, low, close, volume, ticker in frame[
                ["open", "high", "low", "close", "volume", "ticker"]
            ].itertuples():
                rows.append(BarRow(ticker, timeframe, timestamp.to_pydatetime(), opening, high, low, close, volume))
        return BarSourceBatch(source_id="local-parquet", rows=tuple(rows))


def publish_parquet_bars(
    directory: Path, store_root: Path, symbols: tuple[str, ...], timeframe: str,
) -> BarRefreshManifest:
    scope = BarScope(universe_version="local-parquet-v1", symbols=symbols, timeframes=(timeframe,))
    store_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return refresh_bar_cache(store_root / "bars", ParquetBarSource(directory), scope=scope)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars-dir", required=True, type=Path)
    parser.add_argument("--store-root", required=True, type=Path)
    parser.add_argument("--symbols", required=True, nargs="+")
    parser.add_argument("--timeframe", required=True)
    args = parser.parse_args()
    manifest = publish_parquet_bars(args.bars_dir, args.store_root, tuple(args.symbols), args.timeframe)
    print(f"Published {manifest.row_count} bars ({manifest.bars_version})")


if __name__ == "__main__":
    main()
