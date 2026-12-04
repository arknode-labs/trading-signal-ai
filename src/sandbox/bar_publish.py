"""Descriptor-anchored publication for immutable native-bar versions."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import uuid
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Final

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import ValidationError

from .bar_atomic import atomic_write, create_regular, write_all
from .bar_contract import (
    BarFileManifest,
    BarReadError,
    BarRefreshDraft,
    BarRefreshError,
    BarRefreshManifest,
    BarRow,
    ValidatedBars,
)
from .bar_fds import (
    DescriptorSafetyError,
    PinnedCache,
    assert_regular_unchanged,
    open_child_directory,
    open_regular,
    read_payload,
    remove_directory,
    remove_named_directory,
    same_entry,
)

_OHLCV_FIELDS: Final = (
    pa.field("timestamp", pa.timestamp("us", tz="UTC"), nullable=False),
    pa.field("open", pa.float64(), nullable=False),
    pa.field("high", pa.float64(), nullable=False),
    pa.field("low", pa.float64(), nullable=False),
    pa.field("close", pa.float64(), nullable=False),
    pa.field("volume", pa.float64(), nullable=False),
)
_BARS_VERSION: Final = re.compile(r"^bars-v1-[0-9a-f]{64}$")


def _parquet_schema(flow_features: Sequence[str]) -> pa.Schema:
    return pa.schema(
        [
            *_OHLCV_FIELDS,
            *(pa.field(column, pa.float64(), nullable=True) for column in flow_features),
        ]
    )


def _write_parquet(
    parent_fd: int,
    name: str,
    rows: Sequence[BarRow],
    *,
    flow_features: Sequence[str] = (),
) -> str:
    descriptor = create_regular(parent_fd, name)
    try:
        payload: dict[str, list[object]] = {
            "timestamp": [row.timestamp for row in rows],
            "open": [row.open for row in rows],
            "high": [row.high for row in rows],
            "low": [row.low for row in rows],
            "close": [row.close for row in rows],
            "volume": [row.volume for row in rows],
        }
        for column in flow_features:
            # PyArrow nullable float64 stores Python float("nan") as null-capable NaN.
            payload[column] = [float(getattr(row, column)) for row in rows]
        table = pa.Table.from_pydict(payload, schema=_parquet_schema(flow_features))
        with os.fdopen(descriptor, "wb", closefd=False) as handle:
            pq.write_table(table, handle, compression="zstd", version="2.6", write_statistics=True)
            handle.flush()
            os.fsync(handle.fileno())
        read_descriptor, identity = open_regular(parent_fd, name)
        try:
            payload_bytes = read_payload(read_descriptor, identity)
            assert_regular_unchanged(parent_fd, name, read_descriptor, identity)
        finally:
            os.close(read_descriptor)
        os.fsync(parent_fd)
        return hashlib.sha256(payload_bytes).hexdigest()
    except (OSError, pa.ArrowException, DescriptorSafetyError) as error:
        try:
            os.unlink(name, dir_fd=parent_fd)
        except FileNotFoundError:
            _ = False
        raise BarRefreshError(f"could not encode native bars for {name}: {error}") from error
    finally:
        os.close(descriptor)


def _manifest_bytes(manifest: BarRefreshManifest) -> bytes:
    return (manifest.model_dump_json(indent=2) + "\n").encode("utf-8")


def _load_manifest(parent_fd: int) -> BarRefreshManifest:
    descriptor = -1
    try:
        descriptor, identity = open_regular(parent_fd, "manifest.json")
        payload = read_payload(descriptor, identity)
        assert_regular_unchanged(parent_fd, "manifest.json", descriptor, identity)
        return BarRefreshManifest.model_validate_json(payload)
    except (OSError, ValidationError, ValueError, DescriptorSafetyError) as error:
        raise BarReadError(f"could not read immutable bar manifest: {error}") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _entry_payload(version_fd: int, manifest: BarRefreshManifest, entry: BarFileManifest) -> bytes:
    expected = Path("versions") / manifest.bars_version / entry.symbol / f"{entry.timeframe}.parquet"
    if (
        _BARS_VERSION.fullmatch(manifest.bars_version) is None
        or entry.symbol not in manifest.symbols
        or entry.timeframe not in manifest.timeframes
        or Path(entry.path) != expected
    ):
        raise BarReadError("immutable bar manifest contains an invalid file identity")
    symbol_fd = open_child_directory(version_fd, entry.symbol, create=False)
    descriptor = -1
    try:
        leaf = f"{entry.timeframe}.parquet"
        descriptor, identity = open_regular(symbol_fd, leaf)
        payload = read_payload(descriptor, identity)
        assert_regular_unchanged(symbol_fd, leaf, descriptor, identity)
        return payload
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        os.close(symbol_fd)


def _existing_is_valid(version_fd: int, actual: BarRefreshManifest, expected: BarRefreshManifest) -> bool:
    if actual.model_dump(exclude={"refreshed_at", "files"}) != expected.model_dump(
        exclude={"refreshed_at", "files"}
    ) or len(actual.files) != len(expected.files):
        return False
    for actual_entry, expected_entry in zip(actual.files, expected.files, strict=True):
        if actual_entry.model_dump(exclude={"sha256"}) != expected_entry.model_dump(exclude={"sha256"}):
            return False
        try:
            payload = _entry_payload(version_fd, actual, actual_entry)
        except (OSError, BarReadError, DescriptorSafetyError):
            return False
        if hashlib.sha256(payload).hexdigest() != actual_entry.sha256:
            return False
    return True


def _version_exists(versions_fd: int, name: str) -> bool:
    try:
        metadata = os.stat(name, dir_fd=versions_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(metadata.st_mode):
        raise BarRefreshError(f"immutable bar version is not a directory: {name}")
    return True


def _stage(
    cache: PinnedCache,
    validated: ValidatedBars,
    draft: BarRefreshDraft,
) -> tuple[str, int, BarRefreshManifest]:
    name = f".staging-{uuid.uuid4().hex}"
    descriptor = open_child_directory(cache.root_fd, name, create=True)
    try:
        entries: list[BarFileManifest] = []
        for (symbol, timeframe), rows in sorted(validated.groups.items()):
            symbol_fd = open_child_directory(descriptor, symbol, create=True)
            try:
                # Keep the zero-feature call signature byte-compatible with existing
                # monkeypatches that stub `_write_parquet(parent_fd, name, rows)`.
                if validated.flow_features:
                    sha256 = _write_parquet(
                        symbol_fd,
                        f"{timeframe}.parquet",
                        rows,
                        flow_features=validated.flow_features,
                    )
                else:
                    sha256 = _write_parquet(symbol_fd, f"{timeframe}.parquet", rows)
            finally:
                os.close(symbol_fd)
            entries.append(
                BarFileManifest(
                    symbol=symbol,
                    timeframe=timeframe,
                    path=(Path("versions") / draft.bars_version / symbol / f"{timeframe}.parquet").as_posix(),
                    row_count=len(rows),
                    sha256=sha256,
                    first_timestamp=rows[0].timestamp,
                    last_timestamp=rows[-1].timestamp,
                    gaps=validated.gaps.get((symbol, timeframe), ()),
                    flow_coverage=validated.flow_coverage.get((symbol, timeframe), ()),
                )
            )
        manifest = BarRefreshManifest(**asdict(draft), files=tuple(entries))
        manifest_fd = create_regular(descriptor, "manifest.json")
        try:
            write_all(manifest_fd, _manifest_bytes(manifest))
        finally:
            os.close(manifest_fd)
        os.fsync(descriptor)
        return name, descriptor, manifest
    except (OSError, BarRefreshError, DescriptorSafetyError, ValidationError, ValueError):
        try:
            remove_directory(cache.root_fd, name, descriptor)
        finally:
            os.close(descriptor)
        raise


def publish_version(
    cache: PinnedCache,
    validated: ValidatedBars,
    draft: BarRefreshDraft,
) -> BarRefreshManifest:
    staging_name, staging_fd, manifest = _stage(cache, validated, draft)
    moved = removed = retain = False
    try:
        if _version_exists(cache.versions_fd, draft.bars_version):
            version_fd = open_child_directory(cache.versions_fd, draft.bars_version, create=False)
            try:
                existing = _load_manifest(version_fd)
                if not _existing_is_valid(version_fd, existing, manifest):
                    raise BarRefreshError(f"immutable bar version is inconsistent: {draft.bars_version}")
            finally:
                os.close(version_fd)
            remove_directory(cache.root_fd, staging_name, staging_fd)
            removed = True
            manifest = manifest.model_copy(update={"files": existing.files})
        else:
            cache.assert_attached()
            if not same_entry(cache.root_fd, staging_name, staging_fd, directory=True):
                raise DescriptorSafetyError("bar cache staging directory changed before publication")
            os.replace(staging_name, draft.bars_version, src_dir_fd=cache.root_fd, dst_dir_fd=cache.versions_fd)
            moved = True
            if not same_entry(cache.versions_fd, draft.bars_version, staging_fd, directory=True):
                remove_named_directory(cache.versions_fd, draft.bars_version)
                removed = True
                raise DescriptorSafetyError("bar cache staging directory changed during publication")
            os.fsync(cache.root_fd)
            os.fsync(cache.versions_fd)
            cache.assert_attached()
        cache.assert_attached()
        atomic_write(
            cache.root_fd,
            "current.json",
            _manifest_bytes(manifest),
            f".current.json.{uuid.uuid4().hex}.tmp",
        )
        retain = moved
        return manifest
    except DescriptorSafetyError as error:
        raise BarRefreshError(str(error)) from error
    finally:
        if not removed and not retain:
            parent_fd = cache.versions_fd if moved else cache.root_fd
            name = draft.bars_version if moved else staging_name
            try:
                remove_directory(parent_fd, name, staging_fd)
            except (OSError, DescriptorSafetyError) as cleanup_error:
                _ = cleanup_error
        os.close(staging_fd)


__all__ = ("publish_version",)
