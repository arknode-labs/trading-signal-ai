"""End-to-end ark_quant pipeline tests via the CandidateSource seam (issue #160).

The B3-B6 seam bugs (Compiled-Insight 2026-06-19) proved that no test ever drove
the real ``data_generation -> training/raw_eval -> aggregation -> portfolio ->
report`` path end-to-end — the only multi-step pipeline test replaced the whole
``DataGenerationStep`` with a stub, so the step's real post-processing
(``entry_time`` coercion — the B5 fix — feature resolution, winsorization) never
ran. These tests inject an in-memory ``CandidateSource`` into the REAL step so
the whole pipeline runs on a tiny synthetic candidate set with zero DB I/O.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ark_quant.pipeline.candidate_source import InMemoryCandidateSource
from src.ark_quant.pipeline.pipeline import Pipeline
from src.ark_quant.pipeline.step import PipelineContext
from src.ark_quant.steps.data_generation import DataGenerationStep

# Feature columns present in BOTH PER_STRATEGY_DIRECTION_FEATURES and
# META_LABEL_FEATURES, so DataGenerationStep._resolve_features yields non-empty
# valid_dir_features AND valid_meta_base (unified training reads both).
_ML_FEATURES = ["roc_5", "roc_10", "rsi_14", "macd_normalized", "volume_ratio", "volatility_10", "atr_14", "bb_width"]


def _make_ml_candidates(seed: int = 0) -> pd.DataFrame:
    """Synthetic ML candidate frame: 60 train rows in 2023 + 20 test rows in 2024.

    Labels alternate per row so every contiguous chunk (TimeSeriesSplit folds and
    the shuffle=False train/val split inside the trainer) carries both classes —
    otherwise XGBoost's ``predict_proba(...)[:, 1]`` on a single-class fold raises.
    """
    rng = np.random.RandomState(seed)
    rows = []
    # (year, n_rows, day_step) — day_step keeps every entry_time inside its year.
    for year, n_rows, day_step in ((2023, 60, 5), (2024, 20, 5)):
        base = pd.Timestamp(f"{year}-01-01", tz="UTC")
        for i in range(n_rows):
            entry = base + pd.Timedelta(days=i * day_step)
            rows.append(
                {
                    "ticker": "BTC-USD" if i % 2 else "ETH-USD",
                    "entry_time": entry,
                    "exit_time": entry + pd.Timedelta(hours=8),
                    "direction": "Long" if i % 2 else "Short",
                    "direction_label": i % 2,  # alternating -> both classes everywhere
                    "profitable_label": (i + 1) % 2,  # alternating (offset from direction_label)
                    "pnl_pct": float(rng.normal(0.1, 2.0)),
                    **{feat: float(rng.normal()) for feat in _ML_FEATURES},
                }
            )
    df = pd.DataFrame(rows)
    # Sanity: both label classes present in the 2023 train window (else folds skip).
    train = df[df["entry_time"] < pd.Timestamp("2024-01-01", tz="UTC")]
    assert train["direction_label"].nunique() == 2
    assert train["profitable_label"].nunique() == 2
    return df


def _make_raw_candidates() -> pd.DataFrame:
    """16 synthetic candidates, 4/year across 2023-2026, both directions, with a
    ``confidence`` column (the raw-signal / post-Task-3 candidate schema)."""
    pnl_cycle = [1.0, -0.5, 2.0, -1.0]
    rows = [
        {
            "ticker": "BTC-USD" if i % 2 else "ETH-USD",
            "entry_time": pd.Timestamp(f"{yr}-06-01", tz="UTC") + pd.Timedelta(days=i),
            "exit_time": pd.Timestamp(f"{yr}-06-01", tz="UTC") + pd.Timedelta(days=i, hours=4),
            "direction": "Long" if i % 2 else "Short",
            "confidence": 0.5 + 0.1 * i,
            "pnl_pct": pnl_cycle[i],
        }
        for yr in (2023, 2024, 2025, 2026)
        for i in range(4)
    ]
    return pd.DataFrame(rows)


def _inject_source(pipeline: Pipeline, df: pd.DataFrame) -> Pipeline:
    """Swap the factory-built DataGenerationStep for the REAL step wired to an
    in-memory source (so its post-processing runs, unlike a bare stub)."""
    assert pipeline.steps[0].name == "data_generation"
    pipeline.steps[0] = DataGenerationStep(InMemoryCandidateSource(df))
    return pipeline


class TestMLModeEndToEnd:
    def _config(self, tmp_path):
        from src.ark_quant.config.base import (
            ArkQuantConfig,
            DataGenConfig,
            FoldConfig,
            ModelConfig,
            PortfolioSimConfig,
            ReportingConfig,
            RetrainingConfig,
        )

        return ArkQuantConfig(
            experiment_name="e2e_ml",
            data=DataGenConfig(strategy_name="lagged_momentum", timeframe="4h"),
            model=ModelConfig(enabled=True),
            # unified/classifier: no per-direction 50-row floor; threshold=0.0 keeps
            # all test survivors so downstream metrics have Count > 0.
            retraining=RetrainingConfig(mode="unified", use_regressor=False, threshold=0.0),
            folds=FoldConfig(years=[2024], min_train_trades=40, min_test_trades=10),
            portfolio=PortfolioSimConfig(enabled=True, priority_col="meta_prob", initial_capital=1000.0),
            reporting=ReportingConfig(output_dir=str(tmp_path)),
        )

    def test_ml_full_pipeline_runs_and_is_structurally_sane(self, tmp_path):
        pytest.importorskip("xgboost")
        config = self._config(tmp_path)
        pipeline = _inject_source(Pipeline.walkforward(config), _make_ml_candidates())

        result = pipeline.run()

        assert result["success"] is True
        assert len(result["fold_results"]) == 1  # single 2024 fold
        assert result["combined_metrics"]["Count"] > 0
        assert np.isfinite(result["combined_metrics"]["Sharpe"])
        assert result["portfolio_metrics"]["Count"] > 0
        files = {p.name for p in tmp_path.iterdir() if p.is_file()}
        assert any(f.endswith("_summary.csv") for f in files)


class TestRawModeEndToEnd:
    def _config(self, tmp_path):
        from src.ark_quant.config.base import (
            ArkQuantConfig,
            DataGenConfig,
            FoldConfig,
            ModelConfig,
            PortfolioSimConfig,
            ReportingConfig,
        )

        return ArkQuantConfig(
            experiment_name="e2e_raw",
            data=DataGenConfig(strategy_name="lagged_momentum", timeframe="4h"),
            model=ModelConfig(enabled=False),
            folds=FoldConfig(years=[2023, 2024, 2025, 2026], min_test_trades=2),
            portfolio=PortfolioSimConfig(enabled=True, priority_col="confidence", initial_capital=1000.0),
            reporting=ReportingConfig(output_dir=str(tmp_path)),
        )

    def test_raw_full_pipeline_runs_through_real_data_generation(self, tmp_path):
        config = self._config(tmp_path)
        # Pipeline.walkforward delegates to raw_signals when model.enabled=False.
        pipeline = _inject_source(Pipeline.walkforward(config), _make_raw_candidates())

        result = pipeline.run()

        assert result["success"] is True
        assert len(result["fold_results"]) == 4  # per-period 2023-2026
        assert result["combined_metrics"]["Count"] == 16  # all candidates pooled
        assert result["portfolio_metrics"]["Count"] > 0
        files = {p.name for p in tmp_path.iterdir() if p.is_file()}
        assert any(f.endswith("_summary.csv") for f in files)

    def test_b5_iso_string_entry_time_survives(self, tmp_path):
        # B5 regression: a JSON-reloaded ``entry_time`` comes back as an ISO string.
        # DataGenerationStep coerces it (data_generation.py:90) so compute_trade_metrics'
        # datetime math never does str-minus-str. Feed strings through the REAL step.
        config = self._config(tmp_path)
        df = _make_raw_candidates()
        df["entry_time"] = df["entry_time"].dt.strftime("%Y-%m-%dT%H:%M:%S%z")  # ISO strings
        assert df["entry_time"].dtype == object  # confirm we actually pass strings

        pipeline = _inject_source(Pipeline.walkforward(config), df)
        result = pipeline.run()

        assert result["success"] is True
        assert result["combined_metrics"]["Count"] == 16
        assert np.isfinite(result["combined_metrics"]["Sharpe"])


class TestAssertReadyFor:
    def test_raises_before_candidates_populated(self):
        ctx = PipelineContext()
        for step in ("walkforward_training", "raw_signal_evaluation", "aggregation"):
            with pytest.raises(AssertionError, match="candidates not populated"):
                ctx.assert_ready_for(step)

    def test_aggregation_requires_fold_trades(self):
        ctx = PipelineContext()
        ctx.candidates = _make_raw_candidates()
        with pytest.raises(AssertionError, match="fold_trades empty"):
            ctx.assert_ready_for("aggregation")
        ctx.fold_trades.append(ctx.candidates)
        ctx.assert_ready_for("aggregation")  # now passes

    def test_training_requires_feature_lists(self):
        ctx = PipelineContext()
        ctx.candidates = _make_raw_candidates()
        with pytest.raises(AssertionError, match="feature lists empty"):
            ctx.assert_ready_for("walkforward_training")
        ctx.valid_dir_features = ["roc_5"]
        ctx.assert_ready_for("walkforward_training")  # now passes

    def test_unconstrained_step_is_noop(self):
        PipelineContext().assert_ready_for("report")  # no constraints -> no raise
        PipelineContext().assert_ready_for("data_generation")


def test_parquet_candidate_aligns_lagged_features_and_next_open_outcomes(tmp_path):
    from src.ark_quant.config.base import ArkQuantConfig, DataGenConfig
    from src.ark_quant.pipeline.candidate_source import ParquetCandidateSource

    timestamps = pd.date_range("2024-01-01", periods=50, freq="h", tz="UTC")
    close = np.arange(100.0, 150.0)
    bars = pd.DataFrame({
        "timestamp": timestamps,
        "open": close - 0.25,
        "high": close + 1,
        "low": close - 1,
        "close": close,
        "volume": 1_000.0,
    })
    path = tmp_path / "DEMO-USD_1h.parquet"
    bars.to_parquet(path, index=False)
    config = ArkQuantConfig(data=DataGenConfig(
        strategy_name="lagged_momentum",
        strategy_params={"lookback_bars": 2},
        source_dir=tmp_path,
        tickers=["DEMO-USD"],
        horizon=3,
        fees_pct=0.1,
    ))

    source = ParquetCandidateSource()
    candidates = source.build_candidates(config).set_index("signal_time")
    trade = candidates.loc[timestamps[30]]
    assert trade["lagged_momentum"] == pytest.approx(129 / 127 - 1)
    assert trade["roc_5"] == pytest.approx(129 / 124 - 1)
    assert trade["rsi_14"] == pytest.approx(100.0)
    assert trade["entry_time"] == timestamps[31]
    assert trade["exit_time"] == timestamps[34]
    assert trade["pnl_pct"] == pytest.approx(100 * (133.75 / 130.75 - 1) - 0.1)
    assert timestamps[-4] not in candidates.index

    # Future price changes may change this trade's label but cannot change its features.
    bars.loc[30:, ["open", "high", "low", "close"]] *= 2
    bars.to_parquet(path, index=False)
    changed = source.build_candidates(config).set_index("signal_time").loc[timestamps[30]]
    assert changed["lagged_momentum"] == trade["lagged_momentum"]
    assert changed["roc_5"] == trade["roc_5"]
    assert changed["entry_price"] == 2 * trade["entry_price"]
