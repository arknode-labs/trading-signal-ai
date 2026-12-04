"""
CLI entry point for ark_quant.

Usage:
    python -m src.ark_quant --config configs/research/walkforward_momentum.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="ArkQuant Research Framework — walk-forward experiments",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    config_path = Path(args.config)
    if not config_path.exists():
        # Try relative to project root
        project_root = Path(__file__).resolve().parents[2]
        config_path = project_root / args.config
        if not config_path.exists():
            print(f"Config file not found: {args.config}", file=sys.stderr)
            sys.exit(1)

    from src.ark_quant.config.base import ArkQuantConfig
    from src.ark_quant.pipeline.pipeline import Pipeline

    config = ArkQuantConfig.from_yaml(config_path)
    pipeline = Pipeline.walkforward(config)
    result = pipeline.run()

    if not result["success"]:
        print(f"\nPipeline failed at step '{result.get('failed_step')}': {result.get('error')}", file=sys.stderr)
        sys.exit(1)

    print(f"\nPipeline completed in {result['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
