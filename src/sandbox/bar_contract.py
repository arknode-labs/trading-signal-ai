"""Typed native-bar mirror contract, validation, and identity."""

from __future__ import annotations

import hashlib
import math
import re
import struct
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from types import MappingProxyType
from typing import Final, Protocol

from pydantic import BaseModel, ConfigDict

NATIVE_TIMEFRAMES: Final[tuple[str, ...]] = ("15m", "30m", "1h", "4h", "1d")
TIMEFRAME_DELTAS: Final[Mapping[str, timedelta]] = MappingProxyType(
    {
        "15m": timedelta(minutes=15),
        "30m": timedelta(minutes=30),
        "1h": timedelta(hours=1),
        "4h": timedelta(hours=4),
        "1d": timedelta(days=1),
    }
)
# Optional perp-flow columns strategies may read alongside OHLCV (#396). Absent → NaN.
# Membership (which of these are enabled on a mirror) feeds bars_version hashing.
FLOW_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "funding_rate",
    "oi_delta",
    "liq_long_usd",
    "liq_short_usd",
    "taker_imbalance",
)
_SAFE_SYMBOL: Final = re.compile(r"^[A-Z0-9]+-USD$")
_EPOCH: Final = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class BarRefreshError(Exception):
    detail: str

    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class BarRefreshLockedError(BarRefreshError):
    """Another refresh owns the cache lock."""


@dataclass(frozen=True, slots=True)
class BarReadError(Exception):
    detail: str

    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class BarWindowGapError(BarReadError):
    """A requested window overlaps a gap recorded in the mirrored source."""


@dataclass(frozen=True, slots=True)
class ChartDomainError(Exception):
    code: str
    detail: str

    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class BarRow:
    symbol: str
    timeframe: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    funding_rate: float = math.nan
    oi_delta: float = math.nan
    liq_long_usd: float = math.nan
    liq_short_usd: float = math.nan
    taker_imbalance: float = math.nan


@dataclass(frozen=True, slots=True)
class BarScope:
    universe_version: str
    symbols: tuple[str, ...]
    timeframes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class BarSourceBatch:
    source_id: str
    rows: tuple[BarRow, ...]
    flow_features: tuple[str, ...] = ()


class BarSource(Protocol):
    def read_native_rows(self, scope: BarScope) -> BarSourceBatch: ...


class BarGap(BaseModel):
    """One contiguous run of bars the source never delivered, recorded not bridged."""

    model_config = ConfigDict(frozen=True)

    first_missing: datetime
    last_missing: datetime
    missing_bars: int

    def overlaps(self, start: datetime, end: datetime) -> bool:
        """True when the half-open window [start, end) contains any missing bar."""
        return self.first_missing < end and self.last_missing >= start


class FlowFeatureCoverage(BaseModel):
    """Honest per-column span for an optional flow feature on one (symbol, timeframe).

    Gaps are NaN runs *between* the first and last present bar — not extrapolated
    outside the observed feature span. Empty present_bars means the column was
    enabled but never delivered a finite value for this pair.
    """

    model_config = ConfigDict(frozen=True)

    column: str
    present_bars: int
    first_present: datetime | None = None
    last_present: datetime | None = None
    gaps: tuple[BarGap, ...] = ()


class BarFileManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    timeframe: str
    path: str
    row_count: int
    sha256: str
    first_timestamp: datetime
    last_timestamp: datetime
    gaps: tuple[BarGap, ...] = ()
    flow_coverage: tuple[FlowFeatureCoverage, ...] = ()


def window_gap_reason(entry: BarFileManifest, start: datetime, end: datetime) -> str | None:
    """Explain which recorded interior gap the window [start, end) hits, else None."""
    for gap in entry.gaps:
        if gap.overlaps(start, end):
            return (
                f"requested window overlaps a recorded source gap for {entry.symbol}/{entry.timeframe}: "
                f"{gap.missing_bars} bar(s) missing from {gap.first_missing.isoformat()} "
                f"to {gap.last_missing.isoformat()}"
            )
    return None


def uncovered_window_reason(entry: BarFileManifest, start: datetime, end: datetime) -> str | None:
    """Explain why the half-open window [start, end) is not fully mirrored, else None.

    Covers both hole shapes an evaluated run must never absorb silently: a window
    reaching outside the mirrored span, and an interior gap recorded during refresh.
    Charts use `window_gap_reason` instead — they render an already-sealed run, whose
    own domain errors are more precise than a bounds precondition.
    """
    # Run windows are day-granular while bars are intraday, so the newest requested day is
    # legitimately partial: the mirror only reaches its newest closed bar. Demand coverage
    # into that final day rather than through it, which would over-constrain by up to a day.
    last_day_start = end - timedelta(days=1)
    if entry.first_timestamp > start or entry.last_timestamp < last_day_start:
        return (
            f"requested window is not covered by the mirror for {entry.symbol}/{entry.timeframe}: "
            f"asked {start.isoformat()}..{end.isoformat()}, "
            f"mirrored {entry.first_timestamp.isoformat()}..{entry.last_timestamp.isoformat()}"
        )
    return window_gap_reason(entry, start, end)


class BarRefreshManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: int = 1
    bars_version: str
    refreshed_at: datetime
    universe_version: str
    symbols: tuple[str, ...]
    timeframes: tuple[str, ...]
    excluded_quarantined: tuple[str, ...]
    source_id: str
    source_snapshot: str
    row_count: int
    files: tuple[BarFileManifest, ...]
    flow_features: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class BarRefreshDraft:
    bars_version: str
    refreshed_at: datetime
    universe_version: str
    symbols: tuple[str, ...]
    timeframes: tuple[str, ...]
    excluded_quarantined: tuple[str, ...]
    source_id: str
    source_snapshot: str
    row_count: int
    flow_features: tuple[str, ...] = ()


class HashWriter(Protocol):
    def update(self, value: bytes, /) -> None: ...


def _update_framed(digest: HashWriter, value: bytes) -> None:
    digest.update(len(value).to_bytes(8, byteorder="big"))
    digest.update(value)


def canonical_rows(rows: Sequence[BarRow]) -> tuple[BarRow, ...]:
    return tuple(sorted(rows, key=lambda row: (row.symbol, row.timeframe, row.timestamp)))


def content_digest(rows: Sequence[BarRow], *, flow_features: Sequence[str] = ()) -> str:
    digest = hashlib.sha256()
    enabled = tuple(flow_features)
    for row in canonical_rows(rows):
        for value in (row.symbol, row.timeframe, row.timestamp.astimezone(UTC).isoformat()):
            _update_framed(digest, value.encode("utf-8"))
        for value in (row.open, row.high, row.low, row.close, row.volume):
            digest.update(struct.pack(">d", value))
        for column in enabled:
            value = float(getattr(row, column))
            if math.isnan(value):
                digest.update(b"\x00")
            else:
                digest.update(b"\x01")
                digest.update(struct.pack(">d", value))
    return digest.hexdigest()


def _canonical_gaps(gaps: Mapping[tuple[str, str], Sequence[BarGap]]) -> tuple[tuple[str, ...], ...]:
    """Order recorded gaps deterministically as structured fields for identity hashing."""
    return tuple(
        sorted(
            (
                symbol,
                timeframe,
                gap.first_missing.astimezone(UTC).isoformat(),
                gap.last_missing.astimezone(UTC).isoformat(),
                str(gap.missing_bars),
            )
            for (symbol, timeframe), group in gaps.items()
            for gap in group
        )
    )


def gap_digest(gaps: Mapping[tuple[str, str], Sequence[BarGap]]) -> str:
    """Hash recorded gaps field-by-field, length-framed like content_digest."""
    digest = hashlib.sha256()
    for fields in _canonical_gaps(gaps):
        for value in fields:
            _update_framed(digest, value.encode("utf-8"))
    return digest.hexdigest()


def normalize_flow_features(flow_features: Sequence[str]) -> tuple[str, ...]:
    """Validate and canonicalize an enabled flow-feature membership set."""
    if not flow_features:
        return ()
    allowed = frozenset(FLOW_FEATURE_COLUMNS)
    unknown = sorted({column for column in flow_features if column not in allowed})
    if unknown:
        raise BarRefreshError(f"unknown flow feature column(s): {', '.join(unknown)}")
    if len(set(flow_features)) != len(flow_features):
        raise BarRefreshError("flow feature membership contains duplicates")
    # Preserve FLOW_FEATURE_COLUMNS order so membership hashing is order-stable.
    enabled = frozenset(flow_features)
    return tuple(column for column in FLOW_FEATURE_COLUMNS if column in enabled)


def compute_bars_version(
    scope: BarScope,
    rows: Sequence[BarRow],
    *,
    excluded_quarantined: Sequence[str],
    source_id: str,
    gaps: Mapping[tuple[str, str], Sequence[BarGap]],
    flow_features: Sequence[str] = (),
) -> str:
    """Hash canonical content and provenance without path, mtime, or row-order input."""
    enabled = normalize_flow_features(flow_features)
    digest = hashlib.sha256()
    values: list[str] = [
        "ark-sandbox-bars-v1",
        source_id,
        scope.universe_version,
        *sorted(scope.symbols),
        *sorted(scope.timeframes),
        *sorted(excluded_quarantined),
        gap_digest(gaps),
        content_digest(rows, flow_features=enabled),
    ]
    # Feature-set membership feeds identity only when enabled — empty stays byte-compatible
    # with pre-#396 mirrors so existing OHLCV-only refreshes keep the same bars_version.
    if enabled:
        values.append("flow-features-v1")
        values.extend(enabled)
    for value in values:
        _update_framed(digest, value.encode("utf-8"))
    return f"bars-v1-{digest.hexdigest()}"


def validate_scope(scope: BarScope) -> None:
    if not scope.universe_version or not scope.symbols or not scope.timeframes:
        raise BarRefreshError("bar scope must contain a universe, symbols, and timeframes")
    if len(set(scope.symbols)) != len(scope.symbols) or len(set(scope.timeframes)) != len(scope.timeframes):
        raise BarRefreshError("bar scope contains duplicate symbols or timeframes")
    if any(_SAFE_SYMBOL.fullmatch(symbol) is None for symbol in scope.symbols):
        raise BarRefreshError("bar scope contains an unsafe symbol")
    if any(timeframe not in TIMEFRAME_DELTAS for timeframe in scope.timeframes):
        raise BarRefreshError("bar scope contains a non-native timeframe")


def _validate_row(row: BarRow, allowed_symbols: frozenset[str], allowed_timeframes: frozenset[str]) -> None:
    if row.symbol not in allowed_symbols or row.timeframe not in allowed_timeframes:
        raise BarRefreshError(f"source returned row outside approved scope: {row.symbol}/{row.timeframe}")
    if row.timestamp.tzinfo is None or row.timestamp.utcoffset() != timedelta(0):
        raise BarRefreshError(f"source timestamp must be timezone-aware UTC: {row.symbol}/{row.timeframe}")
    if (row.timestamp.astimezone(UTC) - _EPOCH) % TIMEFRAME_DELTAS[row.timeframe] != timedelta(0):
        raise BarRefreshError(f"source timestamp is not aligned to native {row.timeframe}: {row.timestamp.isoformat()}")
    values = (row.open, row.high, row.low, row.close, row.volume)
    if not all(math.isfinite(value) for value in values):
        raise BarRefreshError(f"source OHLCV must be finite: {row.symbol}/{row.timeframe}")
    if min(row.open, row.high, row.low, row.close) <= 0 or row.volume < 0:
        raise BarRefreshError(
            f"source OHLCV contains a non-positive price or negative volume: {row.symbol}/{row.timeframe}"
        )
    if row.low > min(row.open, row.close) or row.high < max(row.open, row.close) or row.low > row.high:
        raise BarRefreshError(f"source OHLC envelope is invalid: {row.symbol}/{row.timeframe}")
    for column in FLOW_FEATURE_COLUMNS:
        value = float(getattr(row, column))
        if not (math.isnan(value) or math.isfinite(value)):
            raise BarRefreshError(f"source flow feature {column} must be finite or NaN: {row.symbol}/{row.timeframe}")


def flow_feature_coverage(
    rows: Sequence[BarRow],
    *,
    flow_features: Sequence[str],
    timeframe: str,
) -> tuple[FlowFeatureCoverage, ...]:
    """Record per-column present-span and interior NaN gaps for enabled flow features."""
    enabled = normalize_flow_features(flow_features)
    if not enabled or not rows:
        return ()
    delta = TIMEFRAME_DELTAS[timeframe]
    coverages: list[FlowFeatureCoverage] = []
    for column in enabled:
        present = tuple(row for row in rows if not math.isnan(float(getattr(row, column))))
        if not present:
            coverages.append(FlowFeatureCoverage(column=column, present_bars=0))
            continue
        found: list[BarGap] = []
        for previous, current in pairwise(present):
            span = current.timestamp - previous.timestamp
            if span == delta:
                continue
            found.append(
                BarGap(
                    first_missing=previous.timestamp + delta,
                    last_missing=current.timestamp - delta,
                    missing_bars=span // delta - 1,
                )
            )
        coverages.append(
            FlowFeatureCoverage(
                column=column,
                present_bars=len(present),
                first_present=present[0].timestamp,
                last_present=present[-1].timestamp,
                gaps=tuple(found),
            )
        )
    return tuple(coverages)


@dataclass(frozen=True, slots=True)
class ValidatedBars:
    """Mirrored rows plus the source gaps they are known to contain."""

    groups: Mapping[tuple[str, str], tuple[BarRow, ...]]
    gaps: Mapping[tuple[str, str], tuple[BarGap, ...]]
    flow_features: tuple[str, ...] = ()
    flow_coverage: Mapping[tuple[str, str], tuple[FlowFeatureCoverage, ...]] = MappingProxyType({})


def validated_groups(
    rows: Sequence[BarRow],
    scope: BarScope,
    excluded: frozenset[str],
    *,
    flow_features: Sequence[str] = (),
) -> ValidatedBars:
    enabled = normalize_flow_features(flow_features)
    allowed_symbols = frozenset(scope.symbols) - excluded
    allowed_timeframes = frozenset(scope.timeframes)
    groups: defaultdict[tuple[str, str], list[BarRow]] = defaultdict(list)
    last_timestamp: dict[tuple[str, str], datetime] = {}
    for row in rows:
        if row.symbol in excluded:
            continue
        _validate_row(row, allowed_symbols, allowed_timeframes)
        key = (row.symbol, row.timeframe)
        previous = last_timestamp.get(key)
        if previous is not None and row.timestamp == previous:
            raise BarRefreshError(
                f"duplicate source row for {row.symbol}/{row.timeframe} at {row.timestamp.isoformat()}"
            )
        if previous is not None and row.timestamp < previous:
            raise BarRefreshError(f"source rows are out of order for {row.symbol}/{row.timeframe}")
        last_timestamp[key] = row.timestamp
        groups[key].append(row)
    expected = {(symbol, timeframe) for symbol in allowed_symbols for timeframe in allowed_timeframes}
    missing = sorted(expected - set(groups))
    if missing:
        raise BarRefreshError(f"source is missing approved native pair: {missing[0][0]}/{missing[0][1]}")
    gaps: dict[tuple[str, str], tuple[BarGap, ...]] = {}
    coverage: dict[tuple[str, str], tuple[FlowFeatureCoverage, ...]] = {}
    for (symbol, timeframe), group in groups.items():
        delta = TIMEFRAME_DELTAS[timeframe]
        found: list[BarGap] = []
        for previous, current in pairwise(group):
            span = current.timestamp - previous.timestamp
            if span == delta:
                continue
            found.append(
                BarGap(
                    first_missing=previous.timestamp + delta,
                    last_missing=current.timestamp - delta,
                    missing_bars=span // delta - 1,
                )
            )
        gaps[(symbol, timeframe)] = tuple(found)
        coverage[(symbol, timeframe)] = flow_feature_coverage(group, flow_features=enabled, timeframe=timeframe)
    return ValidatedBars(
        groups={key: tuple(value) for key, value in groups.items()},
        gaps=gaps,
        flow_features=enabled,
        flow_coverage=coverage,
    )


__all__ = (
    "FLOW_FEATURE_COLUMNS",
    "NATIVE_TIMEFRAMES",
    "BarFileManifest",
    "BarGap",
    "BarReadError",
    "BarRefreshDraft",
    "BarRefreshError",
    "BarRefreshLockedError",
    "BarRefreshManifest",
    "BarRow",
    "BarScope",
    "BarSource",
    "BarSourceBatch",
    "BarWindowGapError",
    "ChartDomainError",
    "FlowFeatureCoverage",
    "ValidatedBars",
    "compute_bars_version",
    "flow_feature_coverage",
    "normalize_flow_features",
)
