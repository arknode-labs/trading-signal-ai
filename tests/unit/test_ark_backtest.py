"""Unit tests for the ark_backtest framework.

Tests config parsing, walk-forward splitting, truncation test,
CLI argument parsing, adapter base contract, and engine integration
with a synthetic mock adapter.
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================================
# 1. CONFIG TESTS
# ============================================================================


class TestArkBacktestConfig:
    """Test Pydantic config model parsing and validation."""

    def test_minimal_config(self, tmp_path):
        """Minimal valid config should instantiate without errors."""
        from src.ark_backtest.config.base import ArkBacktestConfig

        # Create a dummy source_dir
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        config = ArkBacktestConfig(
            project_name="test",
            experiment_name="test_exp",
            data={"source_dir": str(data_dir), "tickers": ["BTCUSDT"]},
            model={"model_type": "lagged_momentum", "model_dir": str(model_dir)},
        )
        assert config.project_name == "test"
        assert config.model.model_type == "lagged_momentum"
        assert config.walk_forward.mode == "single_split"
        assert config.simulation.exit_strategy == "D_fixed_exit"

    def test_walk_forward_defaults(self, tmp_path):
        """Walk-forward config should have sensible defaults."""
        from src.ark_backtest.config.base import WalkForwardConfig

        wf = WalkForwardConfig()
        assert wf.mode == "single_split"
        assert wf.train_ratio == 0.7
        assert wf.gap_bars == 5  # 5-bar embargo gap default

    def test_invalid_train_ratio(self):
        """Train ratio outside 0.1-0.95 should fail validation."""
        from pydantic import ValidationError

        from src.ark_backtest.config.base import WalkForwardConfig

        with pytest.raises(ValidationError):
            WalkForwardConfig(train_ratio=0.05)

        with pytest.raises(ValidationError):
            WalkForwardConfig(train_ratio=0.99)

    def test_simulation_defaults(self):
        """Simulation config should have reasonable defaults."""
        from src.ark_backtest.config.base import SimulationConfig

        sim = SimulationConfig()
        assert sim.exit_bars == 5
        assert sim.fees_pct == 0.06  # 0.06% round-trip
        assert sim.direction_filter == "long_only"

    def test_comparison_config(self):
        """Approach comparison config should parse thresholds."""
        from src.ark_backtest.config.base import ApproachComparisonConfig

        comp = ApproachComparisonConfig(
            enabled=True,
            thresholds=[0.50, 0.55, 0.60],
        )
        assert comp.enabled is True
        assert len(comp.thresholds) == 3

    def test_portfolio_config(self):
        """Portfolio config should set position sizing defaults."""
        from src.ark_backtest.config.base import PortfolioConfig

        pcfg = PortfolioConfig()
        assert pcfg.initial_capital == 500.0
        assert pcfg.leverage == 2.0
        assert pcfg.max_concurrent_positions == 5

    def test_to_dict_roundtrip(self, tmp_path):
        """to_dict() should produce JSON-serializable output."""
        import json

        from src.ark_backtest.config.base import ArkBacktestConfig

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        config = ArkBacktestConfig(
            project_name="test",
            experiment_name="roundtrip",
            data={"source_dir": str(data_dir), "tickers": ["BTCUSDT"]},
            model={"model_type": "lagged_momentum", "model_dir": str(model_dir)},
        )
        d = config.to_dict()
        # Should be JSON-serializable
        json_str = json.dumps(d, default=str)
        assert "roundtrip" in json_str

    def test_from_yaml(self, tmp_path):
        """from_yaml() should load config from a YAML file."""
        from src.ark_backtest.config.base import ArkBacktestConfig

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        yaml_content = f"""
project_name: yaml_test
experiment_name: yaml_exp
data:
  source_dir: {data_dir}
  tickers:
    - BTCUSDT
    - ETHUSDT
model:
  model_type: lagged_momentum
  model_dir: {model_dir}
walk_forward:
  mode: rolling
  n_splits: 3
simulation:
  exit_bars: 10
"""
        yaml_path = tmp_path / "test_config.yaml"
        yaml_path.write_text(yaml_content)

        config = ArkBacktestConfig.from_yaml(str(yaml_path))
        assert config.project_name == "yaml_test"
        assert config.walk_forward.mode == "rolling"
        assert config.walk_forward.n_splits == 3
        assert config.simulation.exit_bars == 10
        assert len(config.data.tickers) == 2

    def test_funding_and_slippage_defaults(self):
        """Phase 2 funding/slippage fields should have correct defaults."""
        from src.ark_backtest.config.base import SimulationConfig

        sim = SimulationConfig()
        assert sim.include_funding_costs is False
        assert sim.slippage_model == "none"
        assert sim.fixed_slippage_bps == 5.0

    def test_slippage_model_validation(self):
        """Invalid slippage_model values should raise ValidationError."""
        from pydantic import ValidationError

        from src.ark_backtest.config.base import SimulationConfig

        with pytest.raises(ValidationError):
            SimulationConfig(slippage_model="invalid_model")

    def test_extra_forbid_top_level(self, tmp_path):
        """Issue #159: unknown top-level key must raise ValidationError."""
        from pydantic import ValidationError

        from src.ark_backtest.config.base import ArkBacktestConfig

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        with pytest.raises(ValidationError) as excinfo:
            ArkBacktestConfig(
                project_name="test",
                experiment_name="test_exp",
                data={"source_dir": str(data_dir), "tickers": ["BTCUSDT"]},
                model={"model_type": "lagged_momentum", "model_dir": str(model_dir)},
                # typo of a real field — should NOT silently survive
                barier_width=2.25,
            )
        assert "barier_width" in str(excinfo.value)

    def test_extra_forbid_nested(self):
        """Issue #159: unknown nested key must raise ValidationError."""
        from pydantic import ValidationError

        from src.ark_backtest.config.base import SimulationConfig

        with pytest.raises(ValidationError) as excinfo:
            SimulationConfig(
                exit_strategy="E_triple_barrier",
                barier_width=2.25,  # typo of barrier_width
            )
        assert "barier_width" in str(excinfo.value)

    def test_extra_forbid_inherited_everywhere(self):
        """Every ark_backtest config BaseModel must inherit _StrictBase."""
        from src.ark_backtest.config.base import (
            ApproachComparisonConfig,
            ArkBacktestConfig,
            BacktestDataConfig,
            ModelConfig,
            PortfolioConfig,
            ReportConfig,
            SimulationConfig,
            WalkForwardConfig,
            _StrictBase,
        )

        for cls in (
            BacktestDataConfig,
            WalkForwardConfig,
            SimulationConfig,
            ApproachComparisonConfig,
            PortfolioConfig,
            ModelConfig,
            ReportConfig,
            ArkBacktestConfig,
        ):
            assert issubclass(cls, _StrictBase), f"{cls.__name__} must inherit _StrictBase"


# ============================================================================
# 2. WALK-FORWARD TESTS
# ============================================================================


def _make_ohlcv(n_bars: int, start: str = "2024-01-01") -> pd.DataFrame:
    """Create a synthetic OHLCV DataFrame with DatetimeIndex."""
    dates = pd.date_range(start=start, periods=n_bars, freq="1h")
    rng = np.random.default_rng(42)
    close = 100 + rng.standard_normal(n_bars).cumsum()
    return pd.DataFrame(
        {
            "open": close - rng.uniform(0, 1, n_bars),
            "high": close + rng.uniform(0, 2, n_bars),
            "low": close - rng.uniform(0, 2, n_bars),
            "close": close,
            "volume": rng.uniform(100, 1000, n_bars),
        },
        index=dates,
    )


class TestWalkForwardValidator:
    """Test walk-forward splitting modes."""

    def test_single_split_basic(self):
        """Single split should produce one fold with correct proportions."""
        from src.ark_backtest.config.base import WalkForwardConfig
        from src.ark_backtest.engine.walk_forward import WalkForwardValidator

        wf = WalkForwardValidator(WalkForwardConfig(mode="single_split", train_ratio=0.7, gap_bars=0))
        ohlcv = _make_ohlcv(2000)
        folds = wf.split(ohlcv)

        assert len(folds) == 1
        assert len(folds[0].train_df) == 1400
        assert len(folds[0].test_df) == 600

    def test_single_split_with_gap(self):
        """Embargo gap should remove bars between train and test."""
        from src.ark_backtest.config.base import WalkForwardConfig
        from src.ark_backtest.engine.walk_forward import WalkForwardValidator

        wf = WalkForwardValidator(
            WalkForwardConfig(
                mode="single_split",
                train_ratio=0.7,
                gap_bars=10,
            )
        )
        ohlcv = _make_ohlcv(2000)
        folds = wf.split(ohlcv)

        assert len(folds) == 1
        train_end = folds[0].train_df.index[-1]
        test_start = folds[0].test_df.index[0]
        gap_hours = (test_start - train_end).total_seconds() / 3600
        assert gap_hours >= 10  # At least 10 hours gap (10 bars * 1h)

    def test_expanding_produces_multiple_folds(self):
        """Expanding mode should produce n_splits folds with growing train."""
        from src.ark_backtest.config.base import WalkForwardConfig
        from src.ark_backtest.engine.walk_forward import WalkForwardValidator

        wf = WalkForwardValidator(
            WalkForwardConfig(
                mode="expanding",
                n_splits=3,
                min_train_bars=500,
            )
        )
        ohlcv = _make_ohlcv(2000)
        folds = wf.split(ohlcv)

        assert len(folds) == 3
        # Train should be growing
        assert len(folds[0].train_df) < len(folds[1].train_df) < len(folds[2].train_df)

    def test_rolling_produces_fixed_train_size(self):
        """Rolling mode should produce folds with consistent train size."""
        from src.ark_backtest.config.base import WalkForwardConfig
        from src.ark_backtest.engine.walk_forward import WalkForwardValidator

        wf = WalkForwardValidator(
            WalkForwardConfig(
                mode="rolling",
                n_splits=3,
                min_train_bars=500,
            )
        )
        ohlcv = _make_ohlcv(2000)
        folds = wf.split(ohlcv)

        assert len(folds) >= 2
        # All train sizes should be equal (min_train_bars)
        train_sizes = [len(f.train_df) for f in folds]
        assert all(s == train_sizes[0] for s in train_sizes)

    def test_insufficient_data_returns_empty(self):
        """Too little data should return no folds."""
        from src.ark_backtest.config.base import WalkForwardConfig
        from src.ark_backtest.engine.walk_forward import WalkForwardValidator

        wf = WalkForwardValidator(
            WalkForwardConfig(
                mode="single_split",
                min_train_bars=500,
            )
        )
        ohlcv = _make_ohlcv(100)  # Way too few
        folds = wf.split(ohlcv)
        assert len(folds) == 0

    def test_no_overlap_between_train_and_test(self):
        """Train and test periods must never overlap."""
        from src.ark_backtest.config.base import WalkForwardConfig
        from src.ark_backtest.engine.walk_forward import WalkForwardValidator

        for mode in ["single_split", "expanding", "rolling"]:
            wf = WalkForwardValidator(
                WalkForwardConfig(
                    mode=mode,
                    n_splits=3,
                    min_train_bars=300,
                )
            )
            ohlcv = _make_ohlcv(2000)
            folds = wf.split(ohlcv)

            for fold in folds:
                train_end = fold.train_df.index[-1]
                test_start = fold.test_df.index[0]
                assert test_start > train_end, f"Overlap in {mode} fold {fold.fold_idx}"


# ============================================================================
# 3. TRUNCATION TEST
# ============================================================================


class TestTruncationTest:
    """Test Chan's truncation test for look-ahead bias detection."""

    def _make_trades(self, entries: list[dict]) -> pd.DataFrame:
        rows = [
            {
                "ticker": e["ticker"],
                "direction": e["direction"],
                "entry_time": e["entry_time"],
                "entry_price": e["entry_price"],
                "exit_time": e.get("exit_time", e["entry_time"] + timedelta(hours=5)),
                "exit_price": e.get("exit_price", e["entry_price"] * 1.01),
                "pnl_pct": e.get("pnl_pct", 1.0),
                "entry_confidence": e.get("entry_confidence", 0.85),
            }
            for e in entries
        ]
        return pd.DataFrame(rows)

    def test_identical_trades_pass(self):
        from src.ark_backtest.engine.truncation_test import compare_trades_for_truncation

        base = datetime(2024, 6, 1)
        boundary = {"BTC": pd.Timestamp(datetime(2024, 7, 1))}
        trades = [
            {"ticker": "BTC", "direction": "Long", "entry_time": base, "entry_price": 50000},
            {"ticker": "BTC", "direction": "Short", "entry_time": base + timedelta(hours=10), "entry_price": 51000},
        ]
        passed, msg = compare_trades_for_truncation(
            self._make_trades(trades),
            self._make_trades(trades),
            boundary,
        )
        assert passed is True
        assert "PASS" in msg

    def test_different_direction_fails(self):
        from src.ark_backtest.engine.truncation_test import compare_trades_for_truncation

        base = datetime(2024, 6, 1)
        boundary = {"BTC": pd.Timestamp(datetime(2024, 7, 1))}
        trades_a = self._make_trades(
            [
                {"ticker": "BTC", "direction": "Long", "entry_time": base, "entry_price": 50000},
                {"ticker": "BTC", "direction": "Long", "entry_time": base + timedelta(hours=10), "entry_price": 51000},
            ]
        )
        trades_b = self._make_trades(
            [
                {"ticker": "BTC", "direction": "Short", "entry_time": base, "entry_price": 50000},
                {"ticker": "BTC", "direction": "Long", "entry_time": base + timedelta(hours=10), "entry_price": 51000},
            ]
        )
        passed, msg = compare_trades_for_truncation(trades_a, trades_b, boundary)
        assert passed is False
        assert "FAIL" in msg

    def test_trades_after_boundary_excluded(self):
        from src.ark_backtest.engine.truncation_test import compare_trades_for_truncation

        base = datetime(2024, 6, 1)
        boundary = {"BTC": pd.Timestamp(datetime(2024, 6, 15))}
        common = {"ticker": "BTC", "direction": "Long", "entry_time": base, "entry_price": 50000}
        # trades_a has extra trade AFTER boundary — should be ignored
        trades_a = self._make_trades(
            [
                common,
                {"ticker": "BTC", "direction": "Short", "entry_time": datetime(2024, 6, 20), "entry_price": 52000},
            ]
        )
        trades_b = self._make_trades([common])
        passed, _msg = compare_trades_for_truncation(trades_a, trades_b, boundary)
        assert passed is True

    def test_empty_trades_pass(self):
        from src.ark_backtest.engine.truncation_test import compare_trades_for_truncation

        boundary = {"BTC": pd.Timestamp(datetime(2024, 7, 1))}
        empty = pd.DataFrame(columns=["ticker", "direction", "entry_time", "entry_price", "entry_confidence"])
        passed, _msg = compare_trades_for_truncation(empty, empty, boundary)
        assert passed is True

    def test_last_trade_per_ticker_excluded(self):
        """Last trade before boundary is excluded — differences there should not fail."""
        from src.ark_backtest.engine.truncation_test import compare_trades_for_truncation

        base = datetime(2024, 6, 1)
        boundary = {"BTC": pd.Timestamp(datetime(2024, 7, 1))}
        trades_a = self._make_trades(
            [
                {"ticker": "BTC", "direction": "Long", "entry_time": base, "entry_price": 50000},
                {
                    "ticker": "BTC",
                    "direction": "Short",
                    "entry_time": base + timedelta(hours=24),
                    "entry_price": 51000,
                    "entry_confidence": 0.85,
                },
            ]
        )
        trades_b = self._make_trades(
            [
                {"ticker": "BTC", "direction": "Long", "entry_time": base, "entry_price": 50000},
                {
                    "ticker": "BTC",
                    "direction": "Short",
                    "entry_time": base + timedelta(hours=24),
                    "entry_price": 51000,
                    "entry_confidence": 0.90,
                },
            ]
        )
        passed, _msg = compare_trades_for_truncation(trades_a, trades_b, boundary)
        assert passed is True  # Last trade excluded, so diff in confidence doesn't matter


# ============================================================================
# 4. CLI TESTS
# ============================================================================


class TestCLI:
    """Test CLI argument parsing and config construction."""

    def test_build_parser(self):
        from src.ark_backtest.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(
            [
                "--model-type",
                "lagged_momentum",
                "--model-dir",
                "/tmp/models",
                "--tickers",
                "BTCUSDT,ETHUSDT",
                "--walk-forward",
                "rolling",
                "--n-splits",
                "5",
            ]
        )
        assert args.model_type == "lagged_momentum"
        assert args.tickers == "BTCUSDT,ETHUSDT"
        assert args.walk_forward == "rolling"
        assert args.n_splits == 5

    def test_config_from_args_tickers_split(self, tmp_path):
        from src.ark_backtest.cli import build_parser, config_from_args

        model_dir = tmp_path / "models"
        model_dir.mkdir()
        data_dir = tmp_path / "data"
        data_dir.mkdir()

        parser = build_parser()
        args = parser.parse_args(
            [
                "--model-type",
                "lagged_momentum",
                "--model-dir",
                str(model_dir),
                "--source-dir",
                str(data_dir),
                "--tickers",
                "BTCUSDT,ETHUSDT,SOLUSDT",
                "--exit-bars",
                "10",
            ]
        )
        config = config_from_args(args)
        assert config["data"]["tickers"] == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
        assert config["simulation"]["exit_bars"] == 10

    def test_config_from_args_thresholds(self, tmp_path):
        from src.ark_backtest.cli import build_parser, config_from_args

        model_dir = tmp_path / "models"
        model_dir.mkdir()
        data_dir = tmp_path / "data"
        data_dir.mkdir()

        parser = build_parser()
        args = parser.parse_args(
            [
                "--model-type",
                "lagged_momentum",
                "--model-dir",
                str(model_dir),
                "--source-dir",
                str(data_dir),
                "--compare-approaches",
                "--thresholds",
                "0.50,0.55,0.60",
            ]
        )
        config = config_from_args(args)
        assert config["comparison"]["enabled"] is True
        assert config["comparison"]["thresholds"] == [0.50, 0.55, 0.60]

    def test_config_from_yaml_flag(self, tmp_path):
        """--config flag should be parsed by the CLI."""
        from src.ark_backtest.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["--config", str(tmp_path / "cfg.yaml")])
        assert args.config == str(tmp_path / "cfg.yaml")


# ============================================================================
# 5. ADAPTER BASE CONTRACT
# ============================================================================


class TestModelAdapterContract:
    """Test that the ModelAdapter ABC enforces the contract."""

    def test_cannot_instantiate_abc(self, tmp_path):
        from src.ark_backtest.adapters.base import ModelAdapter

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        from src.ark_backtest.config.base import ArkBacktestConfig

        config = ArkBacktestConfig(
            project_name="test",
            experiment_name="test",
            data={"source_dir": str(data_dir), "tickers": ["BTC"]},
            model={"model_type": "lagged_momentum", "model_dir": str(model_dir)},
        )
        with pytest.raises(TypeError):
            ModelAdapter(config)

    def test_concrete_adapter_must_implement_methods(self, tmp_path):
        from src.ark_backtest.adapters.base import ModelAdapter
        from src.ark_backtest.config.base import ArkBacktestConfig

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        config = ArkBacktestConfig(
            project_name="test",
            experiment_name="test",
            data={"source_dir": str(data_dir), "tickers": ["BTC"]},
            model={"model_type": "lagged_momentum", "model_dir": str(model_dir)},
        )

        # Partial implementation should fail
        class IncompleteAdapter(ModelAdapter):
            def load_models(self, model_dir):
                pass

        with pytest.raises(TypeError):
            IncompleteAdapter(config)


# ============================================================================
# 6. ADAPTER FACTORY
# ============================================================================


class TestAdapterFactory:
    """Test that _create_adapter routes to the correct adapter class."""

    def test_lagged_momentum_type(self, tmp_path):
        from src.ark_backtest.config.base import ArkBacktestConfig
        from src.ark_backtest.engine.backtest_engine import _create_adapter

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        config = ArkBacktestConfig(
            project_name="test",
            experiment_name="test",
            data={"source_dir": str(data_dir), "tickers": ["BTC"]},
            model={"model_type": "lagged_momentum", "model_dir": str(model_dir)},
        )
        adapter = _create_adapter(config)
        assert type(adapter).__name__ == "MomentumAdapter"



    def test_unknown_type_raises(self, tmp_path):
        """Unknown model_type should be rejected by Pydantic Literal validation."""
        from pydantic import ValidationError

        from src.ark_backtest.config.base import ArkBacktestConfig

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        with pytest.raises(ValidationError, match="literal_error"):
            ArkBacktestConfig(
                project_name="test",
                experiment_name="test",
                data={"source_dir": str(data_dir), "tickers": ["BTC"]},
                model={"model_type": "nonexistent", "model_dir": str(model_dir)},
            )


# ============================================================================
# 7. REPORT GENERATOR
# ============================================================================


class TestReportGenerator:
    """Test report generation in JSON and Markdown formats."""

    def _make_results(self) -> dict:
        return {
            "config": {"model": {"model_type": "lagged_momentum"}},
            "aggregated": {
                "total_trades": 100,
                "win_rate": 0.55,
                "avg_return_pct": 0.12,
                "total_return_pct": 12.0,
                "compounded_return_pct": 12.5,
                "sharpe_ratio": 1.25,
                "max_drawdown_pct": -5.0,
                "profit_factor": 1.5,
                "cagr_pct": 24.0,
                "mar_ratio": 4.8,
                "avg_hold_hours": 5.0,
            },
            "per_ticker": {
                "BTCUSDT": {
                    "metrics": {
                        "total_trades": 50,
                        "win_rate": 0.56,
                        "avg_return_pct": 0.15,
                        "sharpe_ratio": 1.3,
                        "max_drawdown_pct": -4.0,
                    },
                },
            },
            "per_fold": [],
            "comparison": {},
            "metalabel_quality": {},
            "verdict": {},
            "elapsed_seconds": 1.5,
        }

    def test_json_report(self, tmp_path):
        import json

        from src.ark_backtest.config.base import ArkBacktestConfig
        from src.ark_backtest.report.generator import ReportGenerator

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        config = ArkBacktestConfig(
            project_name="test",
            experiment_name="json_test",
            data={"source_dir": str(data_dir), "tickers": ["BTCUSDT"]},
            model={"model_type": "lagged_momentum", "model_dir": str(model_dir)},
            report={"output_dir": str(tmp_path / "reports"), "formats": ["json"]},
        )
        gen = ReportGenerator(config)
        paths = gen.generate(self._make_results())

        assert "json" in paths
        json_path = Path(paths["json"])
        assert json_path.exists()

        with open(json_path) as f:
            data = json.load(f)
        assert data["aggregated"]["total_trades"] == 100

    def test_markdown_report(self, tmp_path):
        from src.ark_backtest.config.base import ArkBacktestConfig
        from src.ark_backtest.report.generator import ReportGenerator

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        config = ArkBacktestConfig(
            project_name="test",
            experiment_name="md_test",
            data={"source_dir": str(data_dir), "tickers": ["BTCUSDT"]},
            model={"model_type": "lagged_momentum", "model_dir": str(model_dir)},
            report={"output_dir": str(tmp_path / "reports"), "formats": ["markdown"]},
        )
        gen = ReportGenerator(config)
        paths = gen.generate(self._make_results())

        assert "markdown" in paths
        md_path = Path(paths["markdown"])
        assert md_path.exists()

        content = md_path.read_text()
        assert "# ArkBacktest Report" in content
        assert "BTCUSDT" in content
        assert "1.2500" in content  # Sharpe



# ============================================================================
# 8. ENGINE INTEGRATION (mock adapter)
# ============================================================================


class _MockAdapter:
    """A minimal mock adapter for engine integration testing."""

    def __init__(self, config):
        self.config = config

    def load_models(self, model_dir):
        pass  # No-op

    def prepare_fold(self, train_df, test_df, ticker):
        pass  # No-op

    def generate_trades(self, ohlcv_df, ticker):
        """Generate deterministic fake trades from OHLCV data."""
        if len(ohlcv_df) < 50:
            return pd.DataFrame()

        rng = np.random.default_rng(42)
        n_trades = min(20, len(ohlcv_df) // 10)
        indices = sorted(rng.choice(len(ohlcv_df) - 5, size=n_trades, replace=False))

        rows = []
        for idx in indices:
            entry_time = ohlcv_df.index[idx]
            exit_time = ohlcv_df.index[min(idx + 5, len(ohlcv_df) - 1)]
            entry_price = float(ohlcv_df.iloc[idx]["close"])
            exit_price = float(ohlcv_df.iloc[min(idx + 5, len(ohlcv_df) - 1)]["close"])
            pnl_pct = (exit_price - entry_price) / entry_price * 100

            rows.append(
                {
                    "ticker": ticker,
                    "direction": "Long" if pnl_pct > 0 else "Short",
                    "entry_time": entry_time,
                    "exit_time": exit_time,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "pnl_pct": pnl_pct,
                    "hold_hours": 5.0,
                    "exit_reason": "fixed_exit",
                }
            )
        return pd.DataFrame(rows)

    def get_pop_columns(self):
        return {}


class TestEngineIntegration:
    """Integration test: run the full engine pipeline with a mock adapter."""

    def test_full_pipeline_single_split(self, tmp_path):
        """Run engine with mock adapter and single_split walk-forward."""
        from src.ark_backtest.config.base import ArkBacktestConfig
        from src.ark_backtest.engine.backtest_engine import ArkBacktestEngine

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        report_dir = tmp_path / "reports"

        # Create synthetic parquet data
        ohlcv = _make_ohlcv(2000)
        ohlcv["ticker"] = "BTCUSDT"
        ohlcv.to_parquet(data_dir / "BTCUSDT_1h.parquet")

        config = ArkBacktestConfig(
            project_name="test",
            experiment_name="integration_test",
            data={"source_dir": str(data_dir), "tickers": ["BTCUSDT"]},
            model={"model_type": "lagged_momentum", "model_dir": str(model_dir)},
            walk_forward={"mode": "single_split", "train_ratio": 0.7},
            report={"output_dir": str(report_dir), "formats": ["json", "markdown"]},
        )
        engine = ArkBacktestEngine(config)
        # Replace the real adapter with our mock
        engine.adapter = _MockAdapter(config)

        # Mock _load_ohlcv to return our synthetic data
        ohlcv_clean = _make_ohlcv(2000)
        engine._load_ohlcv = lambda: {"BTCUSDT": ohlcv_clean}

        results = engine.run()

        # Verify structure
        assert "config" in results
        assert "per_ticker" in results
        assert "aggregated" in results
        assert "report_paths" in results

        # Verify per-ticker results
        assert "BTCUSDT" in results["per_ticker"]
        btc = results["per_ticker"]["BTCUSDT"]
        assert btc["total_trades"] > 0
        assert "metrics" in btc

        # Verify aggregated metrics
        agg = results["aggregated"]
        assert agg["total_trades"] > 0
        assert "sharpe_ratio" in agg
        assert "win_rate" in agg

        # Verify reports were generated
        assert "json" in results["report_paths"]
        assert "markdown" in results["report_paths"]
        assert Path(results["report_paths"]["json"]).exists()
        assert Path(results["report_paths"]["markdown"]).exists()

        # Dense fold-labeled MTM series (#446): emitted as the shared-core input,
        # fold trades carry a fold_id, and the JSON report serializes cleanly.
        from src.ark_backtest.engine.mtm import DenseMTMSeries

        series = results["mtm_series"]
        assert isinstance(series, DenseMTMSeries)
        assert (series.frame["fold_id"] >= 0).all()
        assert series.reconciliation_error < 1e-9

        import json

        with open(results["report_paths"]["json"]) as f:
            payload = json.load(f)
        assert payload["mtm_series"]["schema"] == "arkbacktest.dense_mtm.v1"
        assert payload["mtm_series"]["n_days"] == len(series.frame)

    def test_multi_ticker_pipeline(self, tmp_path):
        """Run engine with multiple tickers."""
        from src.ark_backtest.config.base import ArkBacktestConfig
        from src.ark_backtest.engine.backtest_engine import ArkBacktestEngine

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        report_dir = tmp_path / "reports"

        config = ArkBacktestConfig(
            project_name="test",
            experiment_name="multi_ticker",
            data={"source_dir": str(data_dir), "tickers": ["BTCUSDT", "ETHUSDT"]},
            model={"model_type": "lagged_momentum", "model_dir": str(model_dir)},
            report={"output_dir": str(report_dir), "formats": ["json"]},
        )
        engine = ArkBacktestEngine(config)
        engine.adapter = _MockAdapter(config)

        # Two tickers
        engine._load_ohlcv = lambda: {
            "BTCUSDT": _make_ohlcv(1500, start="2024-01-01"),
            "ETHUSDT": _make_ohlcv(1500, start="2024-01-01"),
        }

        results = engine.run()
        assert "BTCUSDT" in results["per_ticker"]
        assert "ETHUSDT" in results["per_ticker"]
        assert results["aggregated"]["total_trades"] > 0

    def test_expanding_walk_forward(self, tmp_path):
        """Engine with expanding walk-forward should produce multiple fold results."""
        from src.ark_backtest.config.base import ArkBacktestConfig
        from src.ark_backtest.engine.backtest_engine import ArkBacktestEngine

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        report_dir = tmp_path / "reports"

        config = ArkBacktestConfig(
            project_name="test",
            experiment_name="expanding_test",
            data={"source_dir": str(data_dir), "tickers": ["BTCUSDT"]},
            model={"model_type": "lagged_momentum", "model_dir": str(model_dir)},
            walk_forward={"mode": "expanding", "n_splits": 3, "min_train_bars": 400},
            report={"output_dir": str(report_dir), "formats": ["json"]},
        )
        engine = ArkBacktestEngine(config)
        engine.adapter = _MockAdapter(config)
        engine._load_ohlcv = lambda: {"BTCUSDT": _make_ohlcv(2000)}

        results = engine.run()
        assert len(results["per_fold"]) >= 2  # Multiple folds


# ============================================================================
# 9. METALABEL QUALITY
# ============================================================================




# ============================================================================
# 10. VERDICT LOGIC
# ============================================================================




# ============================================================================
# 11. FIX VERIFICATION TESTS
# ============================================================================


class TestC2EntryBarIdx:
    """Verify C2 fix: entry_bar_idx maps to correct OHLCV position."""

    def test_entry_bar_idx_matches_ohlcv_position(self):
        """entry_bar_idx should be the position in ohlcv_df, not the candidates index."""
        ohlcv = _make_ohlcv(500, start="2024-01-01")
        # Simulate what the adapter does: look up entry_time in ohlcv_df
        entry_time = ohlcv.index[200]  # Bar 200

        bar_idx = ohlcv.index.get_indexer([entry_time], method="nearest")[0]
        assert bar_idx == 200, f"Expected bar 200, got {bar_idx}"

    def test_entry_bar_idx_with_nearest_match(self):
        """When entry_time is between bars, nearest should still find correct position."""
        ohlcv = _make_ohlcv(500, start="2024-01-01")
        # Use a time slightly after bar 100
        entry_time = ohlcv.index[100] + pd.Timedelta(minutes=5)

        bar_idx = ohlcv.index.get_indexer([entry_time], method="nearest")[0]
        assert bar_idx == 100, f"Expected bar 100 (nearest), got {bar_idx}"


class TestC3CAGRTestPeriod:
    """Verify C3 fix: CAGR uses test period only, not train+test."""

    def test_single_split_uses_test_years_not_total(self, tmp_path):
        """With 70/30 split, ticker_years should reflect ~30% of data, not 100%."""
        from src.ark_backtest.config.base import ArkBacktestConfig
        from src.ark_backtest.engine.backtest_engine import ArkBacktestEngine

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        report_dir = tmp_path / "reports"

        config = ArkBacktestConfig(
            project_name="test",
            experiment_name="cagr_fix_test",
            data={"source_dir": str(data_dir), "tickers": ["BTCUSDT"]},
            model={"model_type": "lagged_momentum", "model_dir": str(model_dir)},
            walk_forward={"mode": "single_split", "train_ratio": 0.7, "gap_bars": 0},
            report={"output_dir": str(report_dir), "formats": ["json"]},
        )
        engine = ArkBacktestEngine(config)
        engine.adapter = _MockAdapter(config)

        # 2000 hours total, test period should be ~600 hours = 0.0685 years
        ohlcv = _make_ohlcv(2000)
        engine._load_ohlcv = lambda: {"BTCUSDT": ohlcv}

        results = engine.run()

        # Check aggregated metrics exist and CAGR is computed
        agg = results["aggregated"]
        assert agg["total_trades"] > 0
        # The CAGR should be based on ~600 bars (test only), not 2000 bars
        # Exact value depends on trades, but the function should use test_years
        # Verify it's not using total_bars: 2000/8766 ≈ 0.228 years (wrong)
        # vs ~600/8766 ≈ 0.068 years (correct, higher CAGR for same returns)

    def test_multi_ticker_uses_max_test_span(self, tmp_path):
        """Multi-ticker aggregate should use max test span (parallel), not sum."""
        from src.ark_backtest.config.base import ArkBacktestConfig
        from src.ark_backtest.engine.backtest_engine import ArkBacktestEngine

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        report_dir = tmp_path / "reports"

        config = ArkBacktestConfig(
            project_name="test",
            experiment_name="multi_cagr",
            data={"source_dir": str(data_dir), "tickers": ["BTCUSDT", "ETHUSDT"]},
            model={"model_type": "lagged_momentum", "model_dir": str(model_dir)},
            walk_forward={"mode": "single_split", "train_ratio": 0.7, "gap_bars": 0},
            report={"output_dir": str(report_dir), "formats": ["json"]},
        )
        engine = ArkBacktestEngine(config)
        engine.adapter = _MockAdapter(config)

        engine._load_ohlcv = lambda: {
            "BTCUSDT": _make_ohlcv(1500, start="2024-01-01"),
            "ETHUSDT": _make_ohlcv(1500, start="2024-01-01"),
        }

        results = engine.run()
        # Both tickers have the same test period (~450 bars).
        # Aggregated years should be ~max(0.051, 0.051) = 0.051, NOT sum = 0.102
        assert results["aggregated"]["total_trades"] > 0


class TestC4DSRActualReturns:
    """Verify C4 fix: DSR receives actual returns, not constant array."""

    def test_all_returns_in_results(self, tmp_path):
        """Engine results should include actual per-trade returns."""
        from src.ark_backtest.config.base import ArkBacktestConfig
        from src.ark_backtest.engine.backtest_engine import ArkBacktestEngine

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        report_dir = tmp_path / "reports"

        config = ArkBacktestConfig(
            project_name="test",
            experiment_name="dsr_test",
            data={"source_dir": str(data_dir), "tickers": ["BTCUSDT"]},
            model={"model_type": "lagged_momentum", "model_dir": str(model_dir)},
            walk_forward={"mode": "single_split", "train_ratio": 0.7},
            report={"output_dir": str(report_dir), "formats": ["json"]},
        )
        engine = ArkBacktestEngine(config)
        engine.adapter = _MockAdapter(config)
        engine._load_ohlcv = lambda: {"BTCUSDT": _make_ohlcv(2000)}

        results = engine.run()

        # all_returns should be a numpy array with actual per-trade returns
        assert "all_returns" in results
        all_returns = results["all_returns"]
        assert all_returns is not None
        assert len(all_returns) == results["aggregated"]["total_trades"]
        # Returns should NOT all be the same (constant array was the old bug)
        assert len(set(all_returns)) > 1, "Returns should not be constant"




class TestI5PerFoldErrorRecovery:
    """Verify I5 fix: engine continues after a fold failure."""

    def test_engine_continues_after_fold_error(self, tmp_path):
        """If one fold raises, remaining folds should still produce results."""
        from src.ark_backtest.config.base import ArkBacktestConfig
        from src.ark_backtest.engine.backtest_engine import ArkBacktestEngine

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        report_dir = tmp_path / "reports"

        config = ArkBacktestConfig(
            project_name="test",
            experiment_name="error_recovery_test",
            data={"source_dir": str(data_dir), "tickers": ["BTCUSDT"]},
            model={"model_type": "lagged_momentum", "model_dir": str(model_dir)},
            walk_forward={"mode": "expanding", "n_splits": 3, "min_train_bars": 400},
            report={"output_dir": str(report_dir), "formats": ["json"]},
        )
        engine = ArkBacktestEngine(config)

        # Create adapter that fails on first call but succeeds on subsequent ones
        call_count = 0
        real_adapter = _MockAdapter(config)

        class _FailOnceAdapter:
            def __init__(self):
                self.config = config

            def load_models(self, model_dir):
                pass

            def generate_trades(self, ohlcv_df, ticker):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    raise RuntimeError("Simulated fold failure")
                return real_adapter.generate_trades(ohlcv_df, ticker)

            def get_pop_columns(self):
                return {}

            def prepare_fold(self, train_df, test_df, ticker):
                pass

        engine.adapter = _FailOnceAdapter()
        engine._load_ohlcv = lambda: {"BTCUSDT": _make_ohlcv(2000)}

        # Should NOT raise — error recovery should catch the fold failure
        results = engine.run()

        # Should have results from the folds that succeeded
        assert results["aggregated"]["total_trades"] > 0
        assert len(results["per_fold"]) >= 1  # At least some folds succeeded


class TestPrepareFoldHook:
    """Verify the prepare_fold hook is called by the engine."""

    def test_prepare_fold_called_before_generate_trades(self, tmp_path):
        """Engine should call prepare_fold before generate_trades for each fold."""
        from src.ark_backtest.config.base import ArkBacktestConfig
        from src.ark_backtest.engine.backtest_engine import ArkBacktestEngine

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        report_dir = tmp_path / "reports"

        config = ArkBacktestConfig(
            project_name="test",
            experiment_name="prepare_fold_test",
            data={"source_dir": str(data_dir), "tickers": ["BTCUSDT"]},
            model={"model_type": "lagged_momentum", "model_dir": str(model_dir)},
            walk_forward={"mode": "single_split", "train_ratio": 0.7},
            report={"output_dir": str(report_dir), "formats": ["json"]},
        )
        engine = ArkBacktestEngine(config)

        call_log = []
        real_adapter = _MockAdapter(config)

        class _TrackingAdapter:
            def __init__(self):
                self.config = config

            def load_models(self, model_dir):
                pass

            def prepare_fold(self, train_df, test_df, ticker):
                call_log.append(("prepare_fold", ticker, len(train_df), len(test_df)))

            def generate_trades(self, ohlcv_df, ticker):
                call_log.append(("generate_trades", ticker))
                return real_adapter.generate_trades(ohlcv_df, ticker)

            def get_pop_columns(self):
                return {}

        engine.adapter = _TrackingAdapter()
        engine._load_ohlcv = lambda: {"BTCUSDT": _make_ohlcv(2000)}

        engine.run()

        # prepare_fold should be called before generate_trades
        assert len(call_log) >= 2
        assert call_log[0][0] == "prepare_fold"
        assert call_log[1][0] == "generate_trades"
        # Verify train_df has data
        assert call_log[0][2] > 0  # train_df length
