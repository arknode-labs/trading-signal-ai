"""Immutable artifact set for the ArkBacktest Monte Carlo risk report (issue #447).

Writes the report-friendly summaries beside the existing backtest reports:

* ``<base>_monte_carlo_summary.json`` -- the summary (config, seed, digests,
  observed-beside-simulated envelope, cross-check / cost-conditioning notes).
* ``<base>_monte_carlo_quantiles.csv`` -- the primary-view per-metric quantiles
  beside the observed value.
* ``<base>_monte_carlo_sensitivity.csv`` -- per-block-length key metrics so
  block-length dependence is visible rather than hidden behind one favorable choice.
* ``<base>_monte_carlo_debug.npz`` -- optional full synthetic path matrices;
  emitted only when the report retained paths after a debug-enabled build. Path
  matrices are debug output only, never a report summary.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from src.ark_backtest.monte_carlo.risk_report import MonteCarloRiskReport

logger = logging.getLogger(__name__)


def write_monte_carlo_artifacts(
    report: MonteCarloRiskReport,
    output_dir: Path | str,
    base_name: str,
) -> dict[str, str]:
    """Write the MC artifact set and return a format -> path map.

    The summary is always written (including the ``status="unavailable"`` case, so
    the min-sample gate is auditable). The quantile and sensitivity CSVs and the
    optional debug ``.npz`` are written only when their report data exists.
    """
    summary = report.to_summary_dict()
    quantiles = None
    sensitivity = None
    if report.status == "ok" and report.envelopes:
        quantiles = report.quantiles_frame()
        sensitivity = report.sensitivity_frame()
    debug_arrays = report.debug_arrays()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    summary_path = output_dir / f"{base_name}_monte_carlo_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    paths["summary"] = str(summary_path)
    logger.info("Monte Carlo summary: %s", summary_path)

    if quantiles is None or sensitivity is None:
        return paths

    quantiles_path = output_dir / f"{base_name}_monte_carlo_quantiles.csv"
    quantiles.to_csv(quantiles_path, index=False)
    paths["quantiles"] = str(quantiles_path)

    sensitivity_path = output_dir / f"{base_name}_monte_carlo_sensitivity.csv"
    sensitivity.to_csv(sensitivity_path, index=False)
    paths["sensitivity"] = str(sensitivity_path)

    if debug_arrays is not None:
        debug_path = output_dir / f"{base_name}_monte_carlo_debug.npz"
        np.savez_compressed(debug_path, **debug_arrays)
        paths["debug"] = str(debug_path)

    return paths
