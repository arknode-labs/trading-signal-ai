from __future__ import annotations

import os
import secrets
import stat
from pathlib import Path
from typing import Final

from .report import render_report_html
from .report_data import ReportArtifactError

DIRECTORY_FLAG: Final = getattr(os, "O_DIRECTORY", 0)
NO_FOLLOW_FLAG: Final = getattr(os, "O_NOFOLLOW", 0)
REPORT_NAME: Final = "report.html"


class ReportPublicationError(ReportArtifactError):
    pass


def _secure_directory_flags() -> int:
    if DIRECTORY_FLAG == 0 or NO_FOLLOW_FLAG == 0:
        raise ReportPublicationError(detail="secure report publication is unsupported on this platform")
    return os.O_RDONLY | DIRECTORY_FLAG | NO_FOLLOW_FLAG


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _open_directory_tree(path: Path, *, create: bool) -> tuple[int, Path]:
    absolute = _absolute(path)
    flags = _secure_directory_flags()
    descriptor = os.open(absolute.anchor, flags)
    try:
        for component in absolute.parts[1:]:
            try:
                child = os.open(component, flags, dir_fd=descriptor)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(component, mode=0o700, dir_fd=descriptor)
                except FileExistsError:
                    child = os.open(component, flags, dir_fd=descriptor)
                else:
                    child = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
    except (OSError, ReportPublicationError):
        os.close(descriptor)
        raise
    return descriptor, absolute


def _identity(descriptor: int) -> tuple[int, int]:
    metadata = os.fstat(descriptor)
    return metadata.st_dev, metadata.st_ino


def _entry_identity(parent: int, name: str) -> tuple[int, int]:
    metadata = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if not stat.S_ISDIR(metadata.st_mode):
        raise ReportPublicationError(detail="report destination must be a real directory, not a symlink")
    return metadata.st_dev, metadata.st_ino


def _open_destination(root: int, run_id: str) -> int:
    try:
        os.mkdir(run_id, mode=0o700, dir_fd=root)
    except FileExistsError:
        existing = True
    else:
        existing = False
    try:
        return os.open(run_id, _secure_directory_flags(), dir_fd=root)
    except OSError as error:
        state = "existing" if existing else "new"
        raise ReportPublicationError(
            detail=f"{state} report destination must be a real directory, not a symlink: {error}"
        ) from error


def _write_file(directory: int, name: str, payload: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | NO_FOLLOW_FLAG
    descriptor = os.open(name, flags, 0o600, dir_fd=directory)
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("report write made no progress")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _unlink(directory: int, name: str | None) -> None:
    if name is None:
        return
    try:
        os.unlink(name, dir_fd=directory)
    except FileNotFoundError:
        return


def _backup_previous(directory: int, name: str) -> str | None:
    try:
        metadata = os.stat(REPORT_NAME, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(metadata.st_mode):
        raise ReportPublicationError(detail="existing report.html must be a regular file")
    backup = f".report.html.{name}.bak"
    os.link(REPORT_NAME, backup, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
    return backup


def _rollback(directory: int, backup: str | None) -> None:
    if backup is None:
        _unlink(directory, REPORT_NAME)
    else:
        os.replace(backup, REPORT_NAME, src_dir_fd=directory, dst_dir_fd=directory)


def _source_is_unchanged(path: Path, expected: tuple[int, int]) -> bool:
    descriptor, _ = _open_directory_tree(path, create=False)
    try:
        return _identity(descriptor) == expected
    finally:
        os.close(descriptor)


def publish_report(run_directory: Path, *, reports_root: Path) -> Path:
    """Atomically publish a report through pinned, no-follow directory descriptors."""
    source = root = destination = -1
    temporary: str | None = None
    backup: str | None = None
    replaced = False
    try:
        source, run_path = _open_directory_tree(run_directory, create=False)
        source_identity = _identity(source)
        payload = render_report_html(run_path).encode("utf-8")
        requested_root = _absolute(reports_root)
        if requested_root == run_path or requested_root.is_relative_to(run_path):
            raise ReportPublicationError(detail="report destination must be outside the immutable run directory")
        root, root_path = _open_directory_tree(reports_root, create=True)
        destination = _open_destination(root, run_path.name)
        destination_identity = _identity(destination)
        if destination_identity == source_identity:
            raise ReportPublicationError(detail="report destination must be outside the immutable run directory")
        token = secrets.token_hex(6)
        temporary = f".report.html.{token}.tmp"
        _write_file(destination, temporary, payload)
        backup = _backup_previous(destination, token)
        os.fsync(destination)
        if _entry_identity(root, run_path.name) != destination_identity:
            raise ReportPublicationError(detail="report destination identity changed during publication")
        if not _source_is_unchanged(run_path, source_identity):
            raise ReportPublicationError(detail="source run directory identity changed during publication")
        os.replace(temporary, REPORT_NAME, src_dir_fd=destination, dst_dir_fd=destination)
        temporary = None
        replaced = True
        try:
            os.fsync(destination)
        except OSError:
            _rollback(destination, backup)
            backup = None
            replaced = False
            raise
        _unlink(destination, backup)
        backup = None
        return root_path / run_path.name / REPORT_NAME
    except ReportPublicationError:
        raise
    except OSError as error:
        raise ReportPublicationError(detail=f"cannot publish report.html securely: {error}") from error
    finally:
        if destination >= 0:
            if replaced and backup is not None:
                _rollback(destination, backup)
                backup = None
            _unlink(destination, temporary)
            _unlink(destination, backup)
            os.close(destination)
        if root >= 0:
            os.close(root)
        if source >= 0:
            os.close(source)
