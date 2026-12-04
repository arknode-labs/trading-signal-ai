"""Atomic refresh entrypoint for the sandbox-owned native OHLCV mirror."""

from __future__ import annotations

import fcntl
import os
import stat
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .bar_contract import (
    FLOW_FEATURE_COLUMNS,
    NATIVE_TIMEFRAMES,
    BarFileManifest,
    BarReadError,
    BarRefreshDraft,
    BarRefreshError,
    BarRefreshLockedError,
    BarRefreshManifest,
    BarRow,
    BarScope,
    BarSource,
    BarSourceBatch,
    FlowFeatureCoverage,
    compute_bars_version,
    content_digest,
    validate_scope,
    validated_groups,
)
from .bar_fds import (
    DescriptorSafetyError,
    PinnedCache,
    open_cache,
    open_child_directory,
    open_lock_file,
    remove_directory,
)
from .bar_publish import publish_version
from .bar_store import BarCache, CachedRunBars




def _cleanup_staging(cache: PinnedCache, stale_after: timedelta, now: datetime) -> None:
    cutoff = now.timestamp() - stale_after.total_seconds()
    for name in os.listdir(cache.root_fd):
        if not name.startswith(".staging-"):
            continue
        metadata = os.stat(name, dir_fd=cache.root_fd, follow_symlinks=False)
        if metadata.st_mtime >= cutoff:
            continue
        if stat.S_ISDIR(metadata.st_mode):
            descriptor = open_child_directory(cache.root_fd, name, create=False)
            try:
                remove_directory(cache.root_fd, name, descriptor)
            finally:
                os.close(descriptor)
        else:
            os.unlink(name, dir_fd=cache.root_fd)
            os.fsync(cache.root_fd)


def refresh_bar_cache(
    cache_root: Path,
    source: BarSource,
    *,
    scope: BarScope,
    quarantine_provider: Callable[[], set[str] | None] | None = None,
    refreshed_at: datetime | None = None,
    stale_after: timedelta | None = None,
) -> BarRefreshManifest:
    """Mirror one complete native snapshot and atomically advance the current pointer."""
    resolved_scope = scope
    validate_scope(resolved_scope)
    resolved_stale_after = stale_after or timedelta(hours=24)
    if resolved_stale_after <= timedelta(0):
        raise BarRefreshError("stale staging age must be positive")
    supplied_now = refreshed_at or datetime.now(tz=UTC)
    if supplied_now.tzinfo is None:
        raise BarRefreshError("refresh timestamp must be timezone-aware UTC")
    now = supplied_now.astimezone(UTC)
    try:
        cache_context = open_cache(cache_root, create=True)
    except DescriptorSafetyError as error:
        raise BarRefreshError(str(error)) from error
    with cache_context as cache:
        try:
            lock_descriptor = open_lock_file(cache.root_fd, ".refresh.lock")
        except DescriptorSafetyError as error:
            raise BarRefreshError(str(error)) from error
        try:
            fcntl.flock(lock_descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            os.close(lock_descriptor)
            raise BarRefreshLockedError("bar refresh is already running") from error
        try:
            _cleanup_staging(cache, resolved_stale_after, now)
            quarantined = quarantine_provider() if quarantine_provider else set()
            if quarantined is None:
                raise BarRefreshError("feed quarantine state is unavailable; refusing to refresh")
            excluded = tuple(symbol for symbol in resolved_scope.symbols if symbol in quarantined)
            batch = source.read_native_rows(resolved_scope)
            flow_features = batch.flow_features
            validated = validated_groups(
                batch.rows,
                resolved_scope,
                frozenset(excluded),
                flow_features=flow_features,
            )
            included_rows = tuple(row for rows in validated.groups.values() for row in rows)
            version = compute_bars_version(
                resolved_scope,
                included_rows,
                excluded_quarantined=excluded,
                source_id=batch.source_id,
                gaps=validated.gaps,
                flow_features=validated.flow_features,
            )
            draft = BarRefreshDraft(
                bars_version=version,
                refreshed_at=now,
                universe_version=resolved_scope.universe_version,
                symbols=tuple(symbol for symbol in resolved_scope.symbols if symbol not in excluded),
                timeframes=resolved_scope.timeframes,
                excluded_quarantined=excluded,
                source_id=batch.source_id,
                source_snapshot=content_digest(included_rows, flow_features=validated.flow_features),
                row_count=len(included_rows),
                flow_features=validated.flow_features,
            )
            return publish_version(cache, validated, draft)
        except (OSError, BarReadError, DescriptorSafetyError) as error:
            raise BarRefreshError(f"could not publish bar cache: {error}") from error
        finally:
            os.close(lock_descriptor)


__all__ = (
    "FLOW_FEATURE_COLUMNS",
    "NATIVE_TIMEFRAMES",
    "BarCache",
    "BarFileManifest",
    "BarReadError",
    "BarRefreshError",
    "BarRefreshLockedError",
    "BarRefreshManifest",
    "BarRow",
    "BarScope",
    "BarSource",
    "BarSourceBatch",
    "CachedRunBars",
    "FlowFeatureCoverage",
    "compute_bars_version",
    "refresh_bar_cache",
)
