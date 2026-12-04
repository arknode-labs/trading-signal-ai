"""Run lagged momentum on a synthetic cross-asset panel."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.ark_backtest.cross_asset import InstrumentCostModel, InstrumentCosts, PortfolioMetricCalculator, VectorBacktester
from src.ark_quant.cross_asset.config import CrossAssetConfig
from src.ark_quant.cross_asset.contracts import MarketDataQuery
from src.ark_quant.cross_asset.data import InMemoryMarketDataSource
from src.ark_quant.cross_asset.registry import build_strategy


def _synthetic_bars(
    *,
    dates: pd.DatetimeIndex,
    instrument_id: str,
    symbol: str,
    asset_class: str,
    venue: str,
    base_price: float,
    drift: float,
    phase: float,
) -> pd.DataFrame:
    step = np.arange(len(dates), dtype=float)
    close = base_price * np.exp(drift * step + 0.045 * np.sin(step / 13.0 + phase))
    open_price = np.r_[base_price, close[:-1]] * (1.0 + 0.0015 * np.cos(step / 7.0 + phase))
    high = np.maximum(open_price, close) * 1.003
    low = np.minimum(open_price, close) * 0.997
    return pd.DataFrame(
        {
            "instrument_id": instrument_id,
            "symbol": symbol,
            "asset_class": asset_class,
            "venue": venue,
            "event_time": dates,
            "available_time": dates,
            "session_id": dates.strftime("%Y-%m-%d"),
            "open_raw": open_price,
            "high_raw": high,
            "low_raw": low,
            "close_raw": close,
            "open_adjusted": open_price,
            "close_adjusted": close,
            "volume": 1_000_000.0 + 100_000.0 * np.cos(step / 9.0),
        }
    )


def _demo_panel() -> pd.DataFrame:
    crypto_dates = pd.date_range("2023-01-01 15:00", periods=500, freq="D", tz="UTC")
    equity_dates = pd.date_range("2023-01-02 15:00", periods=360, freq="B", tz="UTC")
    return pd.concat(
        [
            _synthetic_bars(
                dates=crypto_dates,
                instrument_id="crypto:DEMO-USD:spot",
                symbol="DEMO-USD",
                asset_class="crypto",
                venue="SYNTH",
                base_price=20_000.0,
                drift=0.0007,
                phase=0.0,
            ),
            _synthetic_bars(
                dates=equity_dates,
                instrument_id="equity:EXAMPLE:SYNTH",
                symbol="EXAMPLE",
                asset_class="us_equity",
                venue="SYNTH",
                base_price=130.0,
                drift=0.0004,
                phase=1.7,
            ),
        ],
        ignore_index=True,
    )


def run_example(config_path: Path) -> dict:
    config = CrossAssetConfig.from_yaml(config_path)
    panel = _demo_panel()
    source = InMemoryMarketDataSource(panel, snapshot_id="synthetic-cross-asset-v1")
    last = panel["event_time"].max()
    data = source.load_bars(MarketDataQuery(
        start=panel["event_time"].min(), end=last, as_of=last,
    ))
    cost_model = InstrumentCostModel(costs={
        instrument: InstrumentCosts(
            venue="SYNTH",
            instrument_type=kind,
            commission_bps_per_side=config.commission_bps_per_side,
            half_spread_bps=config.half_spread_bps,
            slippage_bps=config.slippage_bps,
        )
        for instrument, kind in (("crypto:DEMO-USD:spot", "spot"), ("equity:EXAMPLE:SYNTH", "equity"))
    })
    strategy = build_strategy(config.strategy.model_dump())
    result = VectorBacktester(
        price_basis="adjusted",
        max_instrument_weight=config.max_instrument_weight,
        simulator_version="cross-asset-vector-v1",
        fill_policy=config.fill_policy,
    ).run(data=data, strategy=strategy, cost_model=cost_model)
    return {
        "data_snapshot_id": result.data_snapshot_id,
        "instrument_count": int(panel["instrument_id"].nunique()),
        "signal_count": len(result.signals),
        "outcome_count": len(result.outcomes),
        "metrics": PortfolioMetricCalculator().evaluate(result).as_dict(),
    }


def main() -> None:
    default_config = Path(__file__).resolve().parents[3] / "configs/research/cross_asset_momentum_example.yaml"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config)
    args = parser.parse_args()
    print(json.dumps(run_example(args.config), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
