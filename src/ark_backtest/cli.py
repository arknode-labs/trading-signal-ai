"""CLI for the local Parquet backtest."""

from __future__ import annotations

import argparse
import logging
import sys

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ark-backtest",
        description="ArkBacktest — unified backtesting framework",
    )

    # Config file (takes precedence over CLI args)
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (overrides all other args)",
    )

    # Project
    parser.add_argument("--project-name", type=str, default="Trading Signal AI")
    parser.add_argument("--experiment-name", type=str, default=None)

    # Model
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["lagged_momentum"],
        default="lagged_momentum",
        help="Backtest adapter",
    )
    parser.add_argument("--model-dir", type=str, default=".", help=argparse.SUPPRESS)
    parser.add_argument("--lookback-bars", type=int, default=8)

    # Data
    parser.add_argument("--source-dir", type=str, help="OHLCV data directory")
    parser.add_argument("--timeframe", type=str, default="1h")
    parser.add_argument("--tickers", type=str, default="ALL", help="Comma-separated tickers or 'ALL'")
    parser.add_argument("--start-date", type=str, default=None)
    parser.add_argument("--end-date", type=str, default=None)
    parser.add_argument("--source-type", type=str, default="parquet", choices=["parquet"])

    # Walk-forward
    parser.add_argument(
        "--walk-forward",
        type=str,
        default="single_split",
        choices=["single_split", "expanding", "rolling"],
    )
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--gap-bars", type=int, default=5)

    # Simulation
    parser.add_argument("--exit-strategy", choices=["D_fixed_exit"], default="D_fixed_exit")
    parser.add_argument("--exit-bars", type=int, default=5)
    parser.add_argument("--entry-threshold", type=float, default=0.0)
    parser.add_argument("--fees-pct", type=float, default=0.06)
    parser.add_argument("--stop-loss-pct", type=float, default=-2.0, help="Stop-loss percentage (e.g., -2.0 for -2%%)")
    parser.add_argument("--take-profit-pct", type=float, default=None, help="Take-profit percentage (None=disabled)")
    parser.add_argument(
        "--barrier-width", type=float, default=1.0, help="Volatility multiplier for SL/TP barriers (E_triple_barrier)"
    )
    parser.add_argument(
        "--max-horizon-bars", type=int, default=24, help="Vertical barrier timeout in bars (E_triple_barrier)"
    )
    parser.add_argument(
        "--direction-filter", type=str, default="long_only", choices=["both", "long_only", "short_only"]
    )

    # Comparison
    parser.add_argument("--compare-approaches", action="store_true")
    parser.add_argument("--thresholds", type=str, default="0.50,0.55,0.60")

    # Portfolio
    parser.add_argument("--initial-capital", type=float, default=500.0)
    parser.add_argument("--position-size", type=float, default=50.0)
    parser.add_argument("--leverage", type=float, default=2.0)

    # Report
    parser.add_argument("--output-dir", type=str, default="results/backtests")
    parser.add_argument(
        "--formats",
        type=str,
        default="json,markdown",
        help="Comma-separated: json,markdown",
    )


    # General
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-v", "--verbose", action="store_true")

    return parser


def config_from_args(args: argparse.Namespace) -> dict:
    """Convert CLI args into a config dict suitable for ArkBacktestConfig."""
    tickers: str | list[str] = args.tickers
    if tickers != "ALL" and "," in tickers:
        tickers = [t.strip() for t in tickers.split(",")]

    thresholds = [float(t) for t in args.thresholds.split(",")]
    formats = [f.strip() for f in args.formats.split(",")]

    experiment_name = args.experiment_name or f"backtest_{args.model_type or 'default'}"

    cfg: dict = {
        "project_name": args.project_name,
        "experiment_name": experiment_name,
        "data": {
            "source_dir": args.source_dir,
            "timeframe": args.timeframe,
            "tickers": tickers,
            "start_date": args.start_date,
            "end_date": args.end_date,
            "source_type": args.source_type,
        },
        "walk_forward": {
            "mode": args.walk_forward,
            "train_ratio": args.train_ratio,
            "n_splits": args.n_splits,
            "gap_bars": args.gap_bars,
        },
        "simulation": {
            "exit_strategy": args.exit_strategy,
            "exit_bars": args.exit_bars,
            "entry_threshold": args.entry_threshold,
            "fees_pct": args.fees_pct,
            "stop_loss_pct": args.stop_loss_pct,
            "take_profit_pct": args.take_profit_pct,
            "barrier_width": args.barrier_width,
            "max_horizon_bars": args.max_horizon_bars,
            "direction_filter": args.direction_filter,
        },
        "comparison": {
            "enabled": args.compare_approaches,
            "thresholds": thresholds,
        },
        "model": {
            "model_type": args.model_type,
            "model_dir": args.model_dir,
            "lookback_bars": args.lookback_bars,
        },
        "report": {
            "output_dir": args.output_dir,
            "formats": formats,
        },
        "seed": args.seed,
    }

    cfg["portfolio"] = {
        "initial_capital": args.initial_capital,
        "position_size_usd": args.position_size,
        "leverage": args.leverage,
    }

    return cfg


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    from src.ark_backtest.config.base import ArkBacktestConfig
    from src.ark_backtest.engine.backtest_engine import ArkBacktestEngine

    # Build config
    if args.config:
        logger.info("Loading config from: %s", args.config)
        config = ArkBacktestConfig.from_yaml(args.config)
    else:
        if not args.source_dir:
            parser.error("--source-dir is required when not using --config")

        cfg_dict = config_from_args(args)
        config = ArkBacktestConfig(**cfg_dict)

    # Run backtest
    engine = ArkBacktestEngine(config)
    results = engine.run()

    # Print summary
    agg = results.get("aggregated", {})
    print("\n" + "=" * 60)
    print("POOLED TRADE STATISTICS")
    print("=" * 60)
    print(f"Total Trades:     {agg.get('total_trades', 0)}")
    print(f"Win Rate:         {agg.get('win_rate', 0):.2%}")
    print(f"Avg Return:       {agg.get('avg_return_pct', 0):.4f}%")
    print(f"Sharpe Ratio:     {agg.get('sharpe_ratio', 0):.4f}")
    print(f"Max Drawdown:     {agg.get('max_drawdown_pct', 0):.2f}%")
    print(f"Profit Factor:    {agg.get('profit_factor', 0):.4f}")
    print(f"Elapsed:          {results.get('elapsed_seconds', 0):.1f}s")
    print("=" * 60)

    # Print report paths
    for fmt, path in results.get("report_paths", {}).items():
        print(f"  {fmt}: {path}")

    # Exit with error if no trades
    if agg.get("total_trades", 0) == 0:
        logger.warning("No trades generated — check config and data")
        sys.exit(1)


if __name__ == "__main__":
    main()
