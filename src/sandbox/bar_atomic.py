"""Atomic regular-file writes anchored to a pinned directory descriptor."""

from __future__ import annotations

import os
import stat
from typing import Final

from .bar_fds import DescriptorSafetyError, FileIdentity, assert_regular_unchanged, open_regular, same_entry

_O_NOFOLLOW: Final = getattr(os, "O_NOFOLLOW", 0)
_O_CLOEXEC: Final = getattr(os, "O_CLOEXEC", 0)


def _leaf(name: str) -> str:
    if not name or name in {".", ".."} or "/" in name or "\x00" in name:
        raise DescriptorSafetyError(f"unsafe cache leaf name: {name!r}")
    return name


def _identity(descriptor: int) -> FileIdentity:
    metadata = os.fstat(descriptor)
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise DescriptorSafetyError("cache file is not a single-link regular file")
    return FileIdentity(
        device=metadata.st_dev,
        inode=metadata.st_ino,
        mode=metadata.st_mode,
        links=metadata.st_nlink,
        size=metadata.st_size,
        modified_ns=metadata.st_mtime_ns,
        changed_ns=metadata.st_ctime_ns,
    )


def create_regular(parent_fd: int, name: str) -> int:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC
    try:
        return os.open(_leaf(name), flags, 0o640, dir_fd=parent_fd)
    except OSError as error:
        raise DescriptorSafetyError(f"could not create regular cache file: {name}: {error}") from error


def write_all(descriptor: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:
            raise DescriptorSafetyError("cache file write made no progress")
        view = view[written:]
    os.fsync(descriptor)


def _assert_moved(parent_fd: int, name: str, descriptor: int, identity: FileIdentity) -> None:
    current = _identity(descriptor)
    stable = (
        current.device,
        current.inode,
        current.mode,
        current.links,
        current.size,
        current.modified_ns,
    ) == (
        identity.device,
        identity.inode,
        identity.mode,
        identity.links,
        identity.size,
        identity.modified_ns,
    )
    if not stable or not same_entry(parent_fd, name, descriptor, directory=False):
        raise DescriptorSafetyError("cache file path changed during atomic publication")


def _open_previous(parent_fd: int, name: str) -> tuple[int, FileIdentity] | None:
    try:
        _ = os.stat(_leaf(name), dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    return open_regular(parent_fd, name)


def _restore_previous(parent_fd: int, name: str, backup: str, descriptor: int) -> None:
    if not same_entry(parent_fd, backup, descriptor, directory=False):
        raise DescriptorSafetyError("last-good cache pointer backup changed")
    os.replace(backup, _leaf(name), src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
    if not same_entry(parent_fd, name, descriptor, directory=False):
        raise DescriptorSafetyError("last-good cache pointer restoration failed")
    os.fsync(parent_fd)


def atomic_write(parent_fd: int, name: str, payload: bytes, temporary_name: str) -> None:
    temporary = _leaf(temporary_name)
    backup = _leaf(f"{temporary}.previous")
    descriptor = create_regular(parent_fd, temporary)
    previous_descriptor = -1
    backup_linked = False
    try:
        write_all(descriptor, payload)
        identity = _identity(descriptor)
        assert_regular_unchanged(parent_fd, temporary, descriptor, identity)
        previous = _open_previous(parent_fd, name)
        if previous is not None:
            previous_descriptor, previous_identity = previous
            assert_regular_unchanged(parent_fd, name, previous_descriptor, previous_identity)
            os.link(
                _leaf(name),
                backup,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
                follow_symlinks=False,
            )
            backup_linked = True
            if not same_entry(parent_fd, backup, previous_descriptor, directory=False):
                raise DescriptorSafetyError("last-good cache pointer backup changed")
        os.replace(temporary, _leaf(name), src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        try:
            _assert_moved(parent_fd, name, descriptor, identity)
        except DescriptorSafetyError:
            try:
                os.unlink(_leaf(name), dir_fd=parent_fd)
                os.fsync(parent_fd)
            except FileNotFoundError:
                _ = False
            if backup_linked:
                _restore_previous(parent_fd, name, backup, previous_descriptor)
                backup_linked = False
            raise
        if backup_linked:
            os.unlink(backup, dir_fd=parent_fd)
            backup_linked = False
        os.fsync(parent_fd)
    finally:
        if previous_descriptor >= 0:
            os.close(previous_descriptor)
        os.close(descriptor)
        for residue in (temporary, backup if backup_linked else ""):
            if not residue:
                continue
            try:
                os.unlink(residue, dir_fd=parent_fd)
            except FileNotFoundError:
                _ = False


__all__ = ("atomic_write", "create_regular", "write_all")
