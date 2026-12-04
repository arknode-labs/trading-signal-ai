"""Descriptor-anchored sealed reads from the native-bar cache."""

from __future__ import annotations

import hashlib
import io
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Final

import pandas as pd  # PANDAS_OK
from pydantic import ValidationError

from src.research.regime_stability.six_state_regime import CAUSAL_WARMUP_BARS

from .bar_contract import (
    BarFileManifest,
    BarReadError,
    BarRefreshManifest,
    BarWindowGapError,
    ChartDomainError,
    uncovered_window_reason,
    window_gap_reason,
)
from .bar_fds import (
    DescriptorSafetyError,
    PinnedCache,
    assert_regular_unchanged,
    open_cache,
    open_child_directory,
    open_regular,
    read_payload,
)
from .submission import ResolvedSubmissionConfig

_BARS_VERSION: Final = re.compile(r"^bars-v1-[0-9a-f]{64}$")
_SAFE_SYMBOL: Final = re.compile(r"^[A-Z0-9]+-USD$")
_SAFE_TIMEFRAME: Final = re.compile(r"^[0-9]+[mhd]$")
CHART_CONTEXT_BARS: Final = 8
# Leading bars kept before the first trade so every default toolbar indicator can warm up
# (the longest is MA period 60). Without this the trade-covering slice began ~8 bars before
# the first trade, so causal indicators (MA60, MACD26) read "n/a" across the trade window on
# short-trade runs. These extra bars sit LEFT of the default viewport — fitEvidence frames the
# trades from their timestamps — so they are sealed native candles you can pan to, not new
# evidence. Kept within the run window, so the domain stays gap-free and total_native_bars >=
# returned_bars; context_bars (the trailing side) stays the contract's fixed 8.
CHART_WARMUP_BARS: Final = 60
MAX_CHART_ROWS: Final = 5_000


@dataclass(frozen=True, slots=True)
class CachedRunBars:
    bars_version: str
    bars_by_symbol: Mapping[str, pd.DataFrame]


@dataclass(frozen=True, slots=True)
class CachedChartBars:
    bars_version: str
    frame: pd.DataFrame
    total_native_bars: int


@dataclass(frozen=True, slots=True)
class ChartBarQuery:
    bars_version: str
    symbol: str
    timeframe: str
    window_start: date
    window_end: date
    required_timestamps: tuple[datetime, ...]


def _load_manifest(parent_fd: int) -> BarRefreshManifest:
    descriptor = -1
    try:
        descriptor, identity = open_regular(parent_fd, "current.json")
        payload = read_payload(descriptor, identity)
        assert_regular_unchanged(parent_fd, "current.json", descriptor, identity)
        return BarRefreshManifest.model_validate_json(payload)
    except (OSError, ValidationError, ValueError, DescriptorSafetyError) as error:
        raise BarReadError(f"could not read bar manifest: {error}") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _load_version_manifest(version_fd: int, bars_version: str) -> BarRefreshManifest:
    descriptor = -1
    try:
        descriptor, identity = open_regular(version_fd, "manifest.json")
        payload = read_payload(descriptor, identity)
        assert_regular_unchanged(version_fd, "manifest.json", descriptor, identity)
        manifest = BarRefreshManifest.model_validate_json(payload)
        if manifest.bars_version != bars_version:
            raise BarReadError("immutable bar manifest does not match the requested version")
        return manifest
    except (OSError, ValidationError, ValueError, DescriptorSafetyError) as error:
        raise BarReadError(f"could not read immutable bar manifest: {error}") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _entry_leaf(manifest: BarRefreshManifest, entry: BarFileManifest) -> str:
    if _BARS_VERSION.fullmatch(manifest.bars_version) is None:
        raise BarReadError("bar manifest contains an invalid bars_version path segment")
    if _SAFE_SYMBOL.fullmatch(entry.symbol) is None or entry.symbol not in manifest.symbols:
        raise BarReadError("bar manifest contains an invalid symbol path segment")
    if _SAFE_TIMEFRAME.fullmatch(entry.timeframe) is None or entry.timeframe not in manifest.timeframes:
        raise BarReadError("bar manifest contains an invalid timeframe path segment")
    expected = Path("versions") / manifest.bars_version / entry.symbol / f"{entry.timeframe}.parquet"
    if Path(entry.path) != expected:
        raise BarReadError(f"bar manifest path does not match its sealed identity: {entry.symbol}/{entry.timeframe}")
    return f"{entry.timeframe}.parquet"


def _assert_window_is_fully_covered(entry: BarFileManifest, start: datetime, end: datetime) -> None:
    """Fail closed rather than serve a window the source never fully delivered."""
    reason = uncovered_window_reason(entry, start, end)
    if reason is not None:
        raise BarWindowGapError(reason)


def _assert_no_recorded_gap(entry: BarFileManifest, start: datetime, end: datetime) -> None:
    """Chart reads guard interior gaps only; the sealed run already fixed its own bounds."""
    reason = window_gap_reason(entry, start, end)
    if reason is not None:
        raise BarWindowGapError(reason)


def _read_frame(version_fd: int, manifest: BarRefreshManifest, entry: BarFileManifest) -> pd.DataFrame:
    leaf = _entry_leaf(manifest, entry)
    symbol_fd = open_child_directory(version_fd, entry.symbol, create=False)
    descriptor = -1
    try:
        descriptor, identity = open_regular(symbol_fd, leaf)
        payload = read_payload(descriptor, identity)
        if hashlib.sha256(payload).hexdigest() != entry.sha256:
            raise BarReadError(f"cached bar file hash mismatch for {entry.symbol}/{entry.timeframe}")
        frame = pd.read_parquet(io.BytesIO(payload))
        assert_regular_unchanged(symbol_fd, leaf, descriptor, identity)
        return frame
    except (OSError, ValueError, DescriptorSafetyError) as error:
        raise BarReadError(f"cached bar file changed or is unreadable for {entry.symbol}: {error}") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        os.close(symbol_fd)


def _load_frames(
    version_fd: int,
    manifest: BarRefreshManifest,
    config: ResolvedSubmissionConfig,
) -> Mapping[str, pd.DataFrame]:
    entries = {(entry.symbol, entry.timeframe): entry for entry in manifest.files}
    frames: dict[str, pd.DataFrame] = {}
    start = datetime.combine(config.window.start, time.min, tzinfo=UTC)
    end = datetime.combine(config.window.end + timedelta(days=1), time.min, tzinfo=UTC)
    lookback_bars = CAUSAL_WARMUP_BARS if config.report.regime_analysis else 0
    for symbol in config.symbols:
        if symbol not in manifest.symbols:
            raise BarReadError(f"requested symbol is not in the current cache: {symbol}")
        entry = entries.get((symbol, config.timeframe))
        if entry is None:
            raise BarReadError(f"current cache has no native file for {symbol}/{config.timeframe}")
        _assert_window_is_fully_covered(entry, start, end)
        frame = _read_frame(version_fd, manifest, entry).set_index("timestamp")
        selected = frame.loc[(frame.index >= start) & (frame.index < end)].copy(deep=True)
        if selected.empty:
            raise BarReadError(f"cached bars have no rows in the requested window for {symbol}")
        if lookback_bars > 0:
            # Regime-warmup prefix (#401): best-effort leading history for label computation
            # only. Coverage/gap enforcement stays window-scoped — a short or absent prefix
            # degrades to unclassified labels, never a failure.
            prefix = frame.loc[frame.index < start].tail(lookback_bars).copy(deep=True)
            if not prefix.empty:
                selected = pd.concat([prefix, selected])
        frames[symbol] = selected
    return frames


def _load_submission(
    cache: PinnedCache,
    manifest: BarRefreshManifest,
    config: ResolvedSubmissionConfig,
) -> CachedRunBars:
    if config.timeframe not in manifest.timeframes:
        raise BarReadError(f"requested timeframe is not in the native cache: {config.timeframe}")
    if len(set(config.symbols)) != len(config.symbols):
        raise BarReadError("requested symbols contain duplicates")
    version_fd = open_child_directory(cache.versions_fd, manifest.bars_version, create=False)
    try:
        frames = _load_frames(version_fd, manifest, config)
    finally:
        os.close(version_fd)
    return CachedRunBars(bars_version=manifest.bars_version, bars_by_symbol=frames)


def _chart_domain(frame: pd.DataFrame, query: ChartBarQuery) -> pd.DataFrame:
    start = datetime.combine(query.window_start, time.min, tzinfo=UTC)
    end = datetime.combine(query.window_end + timedelta(days=1), time.min, tzinfo=UTC)
    window = frame.loc[(frame.index >= start) & (frame.index < end)]
    if window.empty:
        raise BarReadError("immutable bars have no rows in the run window")
    if not query.required_timestamps:
        return window.tail(MAX_CHART_ROWS).copy(deep=True)
    missing = tuple(timestamp for timestamp in query.required_timestamps if timestamp not in window.index)
    if missing:
        raise ChartDomainError(
            code="trade_bar_unavailable",
            detail=f"sealed trade endpoint has no exact native bar: {missing[0].isoformat()}",
        )
    positions = tuple(int(window.index.get_loc(timestamp)) for timestamp in query.required_timestamps)
    # Leading edge widened to CHART_WARMUP_BARS so indicators are warm across the trade region;
    # trailing edge stays CHART_CONTEXT_BARS (the contract's fixed context_bars = 8).
    first = max(min(positions) - CHART_WARMUP_BARS, 0)
    last = min(max(positions) + CHART_CONTEXT_BARS + 1, len(window))
    selected = window.iloc[first:last]
    if len(selected) > MAX_CHART_ROWS:
        raise ChartDomainError(
            code="chart_domain_too_large",
            detail=(
                f"trade-covering native chart domain exceeds the explicit {MAX_CHART_ROWS}-bar server safety limit"
            ),
        )
    return selected.copy(deep=True)


class BarCache:
    def __init__(self, root: Path) -> None:
        self._root: Path = root

    def manifest(self) -> BarRefreshManifest:
        try:
            with open_cache(self._root, create=False) as cache:
                return _load_manifest(cache.root_fd)
        except DescriptorSafetyError as error:
            raise BarReadError(str(error)) from error

    def load_submission(self, config: ResolvedSubmissionConfig) -> CachedRunBars:
        try:
            with open_cache(self._root, create=False) as cache:
                return _load_submission(cache, _load_manifest(cache.root_fd), config)
        except DescriptorSafetyError as error:
            raise BarReadError(str(error)) from error

    def load_submission_at(self, config: ResolvedSubmissionConfig, bars_version: str) -> CachedRunBars:
        """Read a submission's bars from one *named* mirror instead of the current one.

        :meth:`load_submission` resolves ``current.json``, which is what a new run wants and
        what a replay must not have: re-measuring a sealed run against whatever mirror
        happens to be current would silently change its measurement version, which ADR 0001
        decision 4 forbids. A correction replay pins the ``bars_version`` its subject was
        sealed under and reads that, so the replayed result is comparable to the sealed one.

        The version manifest self-certifies - ``_load_version_manifest`` refuses a directory
        whose manifest names a different version - so a mislabelled mirror fails closed
        rather than answering for the version that was asked for.
        """
        if _BARS_VERSION.fullmatch(bars_version) is None:
            raise BarReadError("pinned bar identity is invalid")
        try:
            with open_cache(self._root, create=False) as cache:
                version_fd = open_child_directory(cache.versions_fd, bars_version, create=False)
                try:
                    manifest = _load_version_manifest(version_fd, bars_version)
                finally:
                    os.close(version_fd)
                return _load_submission(cache, manifest, config)
        except DescriptorSafetyError as error:
            raise BarReadError(str(error)) from error

    def load_chart(self, query: ChartBarQuery) -> CachedChartBars:
        if _BARS_VERSION.fullmatch(query.bars_version) is None:
            raise BarReadError("chart bar identity is invalid")
        try:
            with open_cache(self._root, create=False) as cache:
                version_fd = open_child_directory(cache.versions_fd, query.bars_version, create=False)
                try:
                    manifest = _load_version_manifest(version_fd, query.bars_version)
                    entry = next(
                        (
                            item
                            for item in manifest.files
                            if item.symbol == query.symbol and item.timeframe == query.timeframe
                        ),
                        None,
                    )
                    if (
                        entry is None
                        or query.symbol not in manifest.symbols
                        or query.timeframe not in manifest.timeframes
                    ):
                        raise BarReadError("selected ticker/timeframe is not in the immutable bar version")
                    window_start = datetime.combine(query.window_start, time.min, tzinfo=UTC)
                    window_end = datetime.combine(query.window_end + timedelta(days=1), time.min, tzinfo=UTC)
                    _assert_no_recorded_gap(entry, window_start, window_end)
                    frame = _read_frame(version_fd, manifest, entry).set_index("timestamp")
                    selected = _chart_domain(frame, query)
                    total_native_bars = len(frame.loc[(frame.index >= window_start) & (frame.index < window_end)])
                    return CachedChartBars(
                        bars_version=query.bars_version,
                        frame=selected,
                        total_native_bars=total_native_bars,
                    )
                finally:
                    os.close(version_fd)
        except DescriptorSafetyError as error:
            raise BarReadError(str(error)) from error


__all__ = (
    "CHART_CONTEXT_BARS",
    "CHART_WARMUP_BARS",
    "MAX_CHART_ROWS",
    "BarCache",
    "CachedChartBars",
    "CachedRunBars",
    "ChartBarQuery",
)
