"""Descriptor-anchored filesystem primitives for the native-bar cache."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Final

_O_DIRECTORY: Final = getattr(os, "O_DIRECTORY", 0)
_O_NOFOLLOW: Final = getattr(os, "O_NOFOLLOW", 0)
_O_CLOEXEC: Final = getattr(os, "O_CLOEXEC", 0)
_DIRECTORY_FLAGS: Final = os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC
_REGULAR_READ_FLAGS: Final = os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC


@dataclass(frozen=True, slots=True)
class DescriptorSafetyError(Exception):
    detail: str

    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class FileIdentity:
    device: int
    inode: int
    mode: int
    links: int
    size: int
    modified_ns: int
    changed_ns: int


@dataclass(frozen=True, slots=True)
class PinnedCache:
    parent_fd: int
    root_fd: int
    versions_fd: int
    root_name: str

    def close(self) -> None:
        os.close(self.versions_fd)
        os.close(self.root_fd)
        os.close(self.parent_fd)

    def __enter__(self) -> PinnedCache:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        self.close()

    def assert_attached(self) -> None:
        if not same_entry(self.parent_fd, self.root_name, self.root_fd, directory=True):
            raise DescriptorSafetyError("bar cache publication directory changed")
        if not same_entry(self.root_fd, "versions", self.versions_fd, directory=True):
            raise DescriptorSafetyError("bar cache publication directory changed")


def _leaf(name: str) -> str:
    if not name or name in {".", ".."} or "/" in name or "\x00" in name:
        raise DescriptorSafetyError(f"unsafe cache leaf name: {name!r}")
    return name


def _require_descriptor_support() -> None:
    required = (os.open, os.mkdir, os.stat, os.link, os.unlink, os.rmdir)
    if (
        os.name != "posix"
        or not _O_DIRECTORY
        or not _O_NOFOLLOW
        or any(function not in os.supports_dir_fd for function in required)
    ):
        raise DescriptorSafetyError("platform lacks required no-follow descriptor operations")


def _open_directory_at(parent_fd: int, name: str) -> int:
    try:
        return os.open(_leaf(name), _DIRECTORY_FLAGS, dir_fd=parent_fd)
    except OSError as error:
        raise DescriptorSafetyError(f"could not pin cache directory without symlinks: {name}: {error}") from error


def open_child_directory(parent_fd: int, name: str, *, create: bool) -> int:
    leaf = _leaf(name)
    if create:
        try:
            os.mkdir(leaf, mode=0o750, dir_fd=parent_fd)
            os.fsync(parent_fd)
        except FileExistsError:
            _ = False
        except OSError as error:
            raise DescriptorSafetyError(f"could not create cache directory: {leaf}: {error}") from error
    return _open_directory_at(parent_fd, leaf)


def _open_parent(path: Path) -> tuple[int, str]:
    absolute = Path(os.path.abspath(path))
    if absolute.parent == absolute:
        raise DescriptorSafetyError("bar cache root may not be the filesystem root")
    parts = absolute.parts
    descriptor = os.open(absolute.anchor, _DIRECTORY_FLAGS)
    try:
        for part in parts[1:-1]:
            next_descriptor = _open_directory_at(descriptor, part)
            os.close(descriptor)
            descriptor = next_descriptor
        return descriptor, _leaf(parts[-1])
    except (OSError, DescriptorSafetyError):
        os.close(descriptor)
        raise


def open_cache(path: Path, *, create: bool) -> PinnedCache:
    _require_descriptor_support()
    parent_fd, root_name = _open_parent(path)
    root_fd = -1
    versions_fd = -1
    try:
        if create:
            try:
                os.mkdir(root_name, mode=0o750, dir_fd=parent_fd)
                os.fsync(parent_fd)
            except FileExistsError:
                _ = False
        root_fd = _open_directory_at(parent_fd, root_name)
        versions_fd = open_child_directory(root_fd, "versions", create=create)
        cache = PinnedCache(parent_fd, root_fd, versions_fd, root_name)
        cache.assert_attached()
        return cache
    except (OSError, DescriptorSafetyError) as error:
        if versions_fd >= 0:
            os.close(versions_fd)
        if root_fd >= 0:
            os.close(root_fd)
        os.close(parent_fd)
        if isinstance(error, DescriptorSafetyError):
            raise
        raise DescriptorSafetyError(f"could not pin bar cache without symlinks: {error}") from error


def _identity(metadata: os.stat_result) -> FileIdentity:
    return FileIdentity(
        device=metadata.st_dev,
        inode=metadata.st_ino,
        mode=metadata.st_mode,
        links=metadata.st_nlink,
        size=metadata.st_size,
        modified_ns=metadata.st_mtime_ns,
        changed_ns=metadata.st_ctime_ns,
    )


def same_entry(parent_fd: int, name: str, descriptor: int, *, directory: bool) -> bool:
    try:
        path_metadata = os.stat(_leaf(name), dir_fd=parent_fd, follow_symlinks=False)
        descriptor_metadata = os.fstat(descriptor)
    except OSError:
        return False
    expected_type = stat.S_ISDIR if directory else stat.S_ISREG
    return (
        expected_type(path_metadata.st_mode)
        and expected_type(descriptor_metadata.st_mode)
        and path_metadata.st_dev == descriptor_metadata.st_dev
        and path_metadata.st_ino == descriptor_metadata.st_ino
    )


def open_regular(parent_fd: int, name: str) -> tuple[int, FileIdentity]:
    leaf = _leaf(name)
    try:
        descriptor = os.open(leaf, _REGULAR_READ_FLAGS, dir_fd=parent_fd)
        metadata = os.fstat(descriptor)
    except OSError as error:
        raise DescriptorSafetyError(f"could not open regular cache file without symlinks: {leaf}: {error}") from error
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        os.close(descriptor)
        raise DescriptorSafetyError(f"cache file is not a single-link regular file: {leaf}")
    return descriptor, _identity(metadata)


def open_lock_file(parent_fd: int, name: str) -> int:
    flags = os.O_RDWR | os.O_CREAT | _O_NOFOLLOW | _O_CLOEXEC
    try:
        descriptor = os.open(_leaf(name), flags, 0o640, dir_fd=parent_fd)
        metadata = os.fstat(descriptor)
    except OSError as error:
        raise DescriptorSafetyError(f"could not open cache lock without symlinks: {name}: {error}") from error
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        os.close(descriptor)
        raise DescriptorSafetyError("bar cache lock is not a single-link regular file")
    return descriptor


def read_payload(descriptor: int, identity: FileIdentity) -> bytes:
    try:
        os.lseek(descriptor, 0, os.SEEK_SET)
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1024 * 1024):
            chunks.append(chunk)
        if _identity(os.fstat(descriptor)) != identity:
            raise DescriptorSafetyError("cache file changed while it was being read")
        payload = b"".join(chunks)
    except OSError as error:
        raise DescriptorSafetyError(f"could not read pinned cache file: {error}") from error
    if len(payload) != identity.size:
        raise DescriptorSafetyError("cache file size changed while it was being read")
    return payload


def assert_regular_unchanged(parent_fd: int, name: str, descriptor: int, identity: FileIdentity) -> None:
    if _identity(os.fstat(descriptor)) != identity or not same_entry(parent_fd, name, descriptor, directory=False):
        raise DescriptorSafetyError("cache file path changed while it was being consumed")


def clear_directory(descriptor: int) -> None:
    for name in os.listdir(descriptor):
        metadata = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
        if stat.S_ISDIR(metadata.st_mode):
            child = _open_directory_at(descriptor, name)
            try:
                clear_directory(child)
            finally:
                os.close(child)
            os.rmdir(name, dir_fd=descriptor)
        else:
            os.unlink(name, dir_fd=descriptor)
    os.fsync(descriptor)


def remove_directory(parent_fd: int, name: str, descriptor: int) -> None:
    if not same_entry(parent_fd, name, descriptor, directory=True):
        raise DescriptorSafetyError("cache directory changed before cleanup")
    clear_directory(descriptor)
    os.rmdir(_leaf(name), dir_fd=parent_fd)
    os.fsync(parent_fd)


def remove_named_directory(parent_fd: int, name: str) -> None:
    descriptor = open_child_directory(parent_fd, name, create=False)
    try:
        remove_directory(parent_fd, name, descriptor)
    finally:
        os.close(descriptor)


__all__ = (
    "DescriptorSafetyError",
    "FileIdentity",
    "PinnedCache",
    "assert_regular_unchanged",
    "clear_directory",
    "open_cache",
    "open_child_directory",
    "open_lock_file",
    "open_regular",
    "read_payload",
    "remove_directory",
    "remove_named_directory",
    "same_entry",
)
