from __future__ import annotations

import hashlib
import io
import json
import shutil
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd  # PANDAS_OK
import pytest

from src.sandbox.bars import (
    BarCache,
    BarReadError,
    BarRow,
    BarScope,
    BarSourceBatch,
    refresh_bar_cache,
)
from src.sandbox.submission import ResolvedSubmissionConfig, RunWindow


class FixtureSource:
    def read_native_rows(self, scope: BarScope) -> BarSourceBatch:
        del scope
        return BarSourceBatch(
            source_id="fixture:ohlcv.candles",
            rows=tuple(
                BarRow(
                    symbol="BTC-USD",
                    timeframe="1h",
                    timestamp=datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=hour),
                    open=100.0 + hour,
                    high=102.0 + hour,
                    low=99.0 + hour,
                    close=101.0 + hour,
                    volume=1_000.0,
                )
                for hour in range(24 * 3)
            ),
        )


def _cache(tmp_path: Path) -> BarCache:
    refresh_bar_cache(
        tmp_path,
        FixtureSource(),
        scope=BarScope(universe_version="fixture", symbols=("BTC-USD",), timeframes=("1h",)),
        quarantine_provider=lambda: set(),
        refreshed_at=datetime(2026, 7, 15, tzinfo=UTC),
    )
    return BarCache(tmp_path)


def _config() -> ResolvedSubmissionConfig:
    return ResolvedSubmissionConfig(
        symbols=("BTC-USD",),
        timeframe="1h",
        window=RunWindow(start=date(2024, 1, 2), end=date(2024, 1, 2)),
        sim_strategy="E_triple_barrier",
        params={},
        family="bars-read",
        end_date_seal=date(2024, 2, 1),
    )


def test_cache_loads_a_sealed_inclusive_raw_utc_window_for_the_runner(tmp_path: Path) -> None:
    cache = _cache(tmp_path)
    manifest = cache.manifest()
    cache_file = tmp_path / manifest.files[0].path
    source_hash = hashlib.sha256(cache_file.read_bytes()).hexdigest()

    loaded = cache.load_submission(_config())
    frame = loaded.bars_by_symbol["BTC-USD"]

    assert loaded.bars_version == manifest.bars_version
    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
    assert str(frame.index[0]) == "2024-01-02 00:00:00+00:00"
    assert str(frame.index[-1]) == "2024-01-02 23:00:00+00:00"
    frame.iloc[0, 0] = -1.0
    loaded_again = cache.load_submission(_config())
    assert loaded_again.bars_by_symbol["BTC-USD"].iloc[0]["open"] == 124.0
    assert hashlib.sha256(cache_file.read_bytes()).hexdigest() == source_hash


def test_regime_flag_widens_the_load_with_a_pre_window_lookback_only(tmp_path: Path) -> None:
    # Flag-on loads gain best-effort pre-window history for regime warmup (#401); the
    # window rows themselves are byte-identical to a flag-off load, and a mirror with
    # less history than CAUSAL_WARMUP_BARS yields a partial prefix instead of failing.
    from src.sandbox.submission import ReportConfig

    cache = _cache(tmp_path)
    flag_on = _config().model_copy(update={"report": ReportConfig(regime_analysis=True)})

    widened = cache.load_submission(flag_on).bars_by_symbol["BTC-USD"]
    baseline = cache.load_submission(_config()).bars_by_symbol["BTC-USD"]

    assert str(widened.index[0]) == "2024-01-01 00:00:00+00:00"
    assert str(widened.index[-1]) == "2024-01-02 23:00:00+00:00"
    window_rows = widened.loc[widened.index >= pd.Timestamp("2024-01-02", tz="UTC")]
    assert window_rows.equals(baseline)
    assert len(widened) - len(window_rows) == 24


@pytest.mark.parametrize(
    ("symbol", "timeframe", "message"),
    [
        ("ETH-USD", "1h", "symbol"),
        ("BTC-USD", "2h", "timeframe"),
    ],
)
def test_cache_rejects_requests_outside_the_published_native_scope(
    tmp_path: Path,
    symbol: str,
    timeframe: str,
    message: str,
) -> None:
    cache = _cache(tmp_path)
    config = _config().model_copy(update={"symbols": (symbol,), "timeframe": timeframe})

    with pytest.raises(BarReadError, match=message):
        cache.load_submission(config)


def test_cache_rejects_an_empty_window_and_a_tampered_version_file(tmp_path: Path) -> None:
    cache = _cache(tmp_path)
    empty = _config().model_copy(update={"window": RunWindow(start=date(2025, 1, 1), end=date(2025, 1, 2))})
    with pytest.raises(BarReadError, match="not covered"):
        cache.load_submission(empty)

    entry = cache.manifest().files[0]
    (tmp_path / entry.path).write_bytes(b"tampered")
    with pytest.raises(BarReadError, match="hash"):
        cache.load_submission(_config())


def test_cache_rejects_a_manifest_path_outside_the_cache_root(tmp_path: Path) -> None:
    cache = _cache(tmp_path)
    manifest_path = tmp_path / "current.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_path = tmp_path / payload["files"][0]["path"]
    outside = tmp_path.parent / f"{tmp_path.name}-outside-bars.parquet"
    shutil.copyfile(source_path, outside)
    payload["files"][0]["path"] = f"../{outside.name}"
    payload["files"][0]["sha256"] = hashlib.sha256(outside.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    try:
        with pytest.raises(BarReadError, match="path"):
            cache.load_submission(_config())
    finally:
        outside.unlink(missing_ok=True)


def test_cache_rejects_symlinks_even_when_external_content_hashes_match(tmp_path: Path) -> None:
    cache = _cache(tmp_path)
    entry = cache.manifest().files[0]
    cache_file = tmp_path / entry.path
    external = tmp_path.parent / f"{tmp_path.name}-external-identical.parquet"
    shutil.copyfile(cache_file, external)
    cache_file.unlink()
    cache_file.symlink_to(external)

    try:
        with pytest.raises(BarReadError, match="symlink"):
            cache.load_submission(_config())
    finally:
        external.unlink(missing_ok=True)


def test_cache_parses_the_same_open_file_that_it_hashes_during_a_path_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = _cache(tmp_path)
    entry = cache.manifest().files[0]
    cache_file = tmp_path / entry.path
    external = tmp_path.parent / f"{tmp_path.name}-external-changed.parquet"
    changed = pd.read_parquet(cache_file)
    changed.loc[24, "open"] = 9_999.0
    changed.to_parquet(external, index=False)
    real_read_parquet = pd.read_parquet
    swapped = False

    def swap_before_parse(path: str | Path | io.BytesIO) -> pd.DataFrame:
        nonlocal swapped
        cache_file.unlink()
        cache_file.symlink_to(external)
        swapped = True
        return real_read_parquet(path)

    monkeypatch.setattr("src.sandbox.bar_store.pd.read_parquet", swap_before_parse)

    try:
        with pytest.raises(BarReadError, match="changed"):
            cache.load_submission(_config())
        assert swapped
    finally:
        external.unlink(missing_ok=True)


class ShiftedFixtureSource(FixtureSource):
    """The same bars, repriced - enough to publish a second, distinct mirror version."""

    def read_native_rows(self, scope: BarScope) -> BarSourceBatch:
        batch = super().read_native_rows(scope)
        return BarSourceBatch(
            source_id=batch.source_id,
            rows=tuple(
                BarRow(
                    symbol=row.symbol,
                    timeframe=row.timeframe,
                    timestamp=row.timestamp,
                    open=row.open + 1_000.0,
                    high=row.high + 1_000.0,
                    low=row.low + 1_000.0,
                    close=row.close + 1_000.0,
                    volume=row.volume,
                )
                for row in batch.rows
            ),
        )


def test_a_pinned_read_answers_for_the_named_mirror_not_the_current_one(tmp_path: Path) -> None:
    """A correction replay must re-measure at the version its subject was sealed under.

    Re-running a sealed submission against whatever mirror happens to be current would
    silently change its measurement version, which is what ADR 0001 decision 4 forbids.
    """
    cache = _cache(tmp_path)
    pinned_version = cache.manifest().bars_version
    pinned_open = cache.load_submission(_config()).bars_by_symbol["BTC-USD"].iloc[0]["open"]

    refresh_bar_cache(
        tmp_path,
        ShiftedFixtureSource(),
        scope=BarScope(universe_version="fixture", symbols=("BTC-USD",), timeframes=("1h",)),
        quarantine_provider=lambda: set(),
        refreshed_at=datetime(2026, 7, 16, tzinfo=UTC),
    )
    assert cache.manifest().bars_version != pinned_version
    assert cache.load_submission(_config()).bars_by_symbol["BTC-USD"].iloc[0]["open"] == pinned_open + 1_000.0

    replayed = cache.load_submission_at(_config(), pinned_version)

    assert replayed.bars_version == pinned_version
    assert replayed.bars_by_symbol["BTC-USD"].iloc[0]["open"] == pinned_open


def test_a_pinned_read_refuses_an_identity_that_is_not_a_bars_version(tmp_path: Path) -> None:
    cache = _cache(tmp_path)

    with pytest.raises(BarReadError, match="pinned bar identity is invalid"):
        cache.load_submission_at(_config(), "../escape")


def test_a_pinned_read_refuses_a_version_the_mirror_does_not_hold(tmp_path: Path) -> None:
    cache = _cache(tmp_path)

    with pytest.raises(BarReadError, match="could not"):
        cache.load_submission_at(_config(), "bars-v1-" + "00" * 32)
