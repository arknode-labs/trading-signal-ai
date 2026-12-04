"""
QuantReportGenerator — sweep tables, equity curves, and comparison reports.

Extends the ark_quant reporting with sweep-specific and experiment-specific
output formats (Markdown, JSON).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("ark_quant.report")


class QuantReportGenerator:
    """Generates sweep comparison reports in Markdown and JSON."""

    def __init__(self, output_dir: str | Path = "outputs") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def sweep_table_markdown(
        self,
        results: list[dict[str, Any]],
        axes: list[str],
        metrics: list[str] | None = None,
        title: str = "Sweep Results",
    ) -> str:
        """Render sweep results as a Markdown table.

        Args:
            results: List of result dicts from SweepRunner.
            axes: Parameter names that were swept.
            metrics: Metric columns to include (default: standard set).
            title: Table title.

        Returns:
            Markdown string with table.
        """
        if metrics is None:
            metrics = ["Sharpe", "WinRate", "Return", "MaxDD", "Count"]

        columns = axes + metrics
        available = [c for c in columns if any(c in r for r in results)]

        lines = [f"## {title}\n"]

        # Header
        header = "| " + " | ".join(available) + " |"
        separator = "| " + " | ".join("---:" if c in metrics else ":---" for c in available) + " |"
        lines.extend([header, separator])

        # Sort by first metric descending
        sorted_results = sorted(results, key=lambda r: r.get(metrics[0], 0), reverse=True)

        for r in sorted_results:
            cells = []
            for c in available:
                v = r.get(c, "")
                if isinstance(v, float):
                    if c in ("WinRate", "MaxDD", "Return"):
                        cells.append(f"{v:.1%}")
                    else:
                        cells.append(f"{v:.4f}")
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")

        return "\n".join(lines)

    def equity_curve_json(
        self,
        trades_df: pd.DataFrame,
        initial_equity: float = 1.0,
        position_size_pct: float = 0.10,
    ) -> dict[str, Any]:
        """Export equity curve data as JSON for plotting.

        Args:
            trades_df: Trades DataFrame sorted by entry_time.
            initial_equity: Starting equity value.
            position_size_pct: Position size fraction.

        Returns:
            Dict with timestamps and equity values arrays.
        """
        if trades_df.empty:
            return {"timestamps": [], "equity": [], "drawdown": []}

        df = trades_df.sort_values("entry_time").copy()
        returns_frac = df["pnl_pct"].values / 100.0
        portfolio_returns = position_size_pct * returns_frac
        portfolio_returns = np.clip(portfolio_returns, -0.99, None)
        equity = initial_equity * np.cumprod(1.0 + portfolio_returns)

        peak = np.maximum.accumulate(equity)
        drawdown = (equity - peak) / peak

        timestamps = df["entry_time"].dt.strftime("%Y-%m-%dT%H:%M:%S").tolist()

        return {
            "timestamps": timestamps,
            "equity": equity.tolist(),
            "drawdown": drawdown.tolist(),
        }

    def fold_comparison_table(
        self,
        fold_results: list[dict[str, Any]],
        title: str = "Per-Fold Results",
    ) -> str:
        """Render per-fold results as a Markdown table."""
        if not fold_results:
            return ""

        # Determine available columns
        metric_cols = ["Sharpe", "WinRate", "MaxDD", "Return", "Count"]
        info_cols = ["fold", "train_size", "test_size", "filtered_size"]
        columns = [c for c in info_cols + metric_cols if c in fold_results[0]]

        lines = [f"## {title}\n"]
        header = "| " + " | ".join(columns) + " |"
        separator = "| " + " | ".join("---:" for _ in columns) + " |"
        lines.extend([header, separator])

        for r in fold_results:
            cells = []
            for c in columns:
                v = r.get(c, "")
                if isinstance(v, float):
                    if c in ("WinRate", "MaxDD", "Return"):
                        cells.append(f"{v:.1%}")
                    elif c == "Sharpe":
                        cells.append(f"{v:.2f}")
                    else:
                        cells.append(f"{v:.4f}")
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")

        return "\n".join(lines)

    def save_markdown_report(
        self,
        content: str,
        filename: str = "report.md",
    ) -> Path:
        """Save markdown content to a file."""
        path = self.output_dir / filename
        path.write_text(content)
        logger.info(f"Saved markdown report to {path}")
        return path

    def save_equity_curve(
        self,
        trades_df: pd.DataFrame,
        filename: str = "equity_curve.json",
        **kwargs: Any,
    ) -> Path:
        """Save equity curve data as JSON."""
        data = self.equity_curve_json(trades_df, **kwargs)
        path = self.output_dir / filename
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Saved equity curve to {path}")
        return path
