from __future__ import annotations

import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

SANDBOX_PROJECT: Final = Path("/sandbox/project")
SANDBOX_INPUT: Final = Path("/sandbox/input")
SANDBOX_ARTIFACTS: Final = Path("/sandbox/artifacts")
SANDBOX_VENV: Final = Path("/sandbox/venv")
DEFAULT_RUNTIME_ROOTS: Final = (Path("/usr"), Path("/bin"), Path("/lib"), Path("/lib64"))


class SandboxUnavailableError(Exception):
    detail: str

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)

    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class LinuxSandboxRuntime:
    bwrap_path: Path
    prlimit_path: Path
    python_path: Path
    runtime_roots: tuple[Path, ...]
    venv_root: Path | None = None


@dataclass(frozen=True, slots=True)
class SandboxMounts:
    project_root: Path
    input_root: Path
    artifact_root: Path

    def __post_init__(self) -> None:
        roots = tuple(path.resolve() for path in (self.project_root, self.input_root, self.artifact_root))
        if len(frozenset(roots)) != len(roots):
            raise SandboxUnavailableError("sandbox project, input, and artifact directories must be distinct")
        if any(not root.is_dir() for root in roots):
            raise SandboxUnavailableError("sandbox mount sources must be existing directories")
        if any(
            root != other and (root.is_relative_to(other) or other.is_relative_to(root))
            for root in roots
            for other in roots
        ):
            raise SandboxUnavailableError("sandbox mount sources must not overlap")


def _tool_path(name: str, overrides: Mapping[str, Path | None] | None) -> Path | None:
    if overrides is not None:
        return overrides.get(name)
    discovered = shutil.which(name)
    return Path(discovered) if discovered is not None else None


def discover_linux_runtime(
    *,
    platform: str | None = None,
    python_path: Path | None = None,
    tool_paths: Mapping[str, Path | None] | None = None,
) -> LinuxSandboxRuntime:
    selected_platform = platform or sys.platform
    if selected_platform != "linux":
        raise SandboxUnavailableError("sandbox execution requires Linux with Bubblewrap")
    bwrap_path = _tool_path("bwrap", tool_paths)
    prlimit_path = _tool_path("prlimit", tool_paths)
    if bwrap_path is None:
        raise SandboxUnavailableError("sandbox execution requires bwrap")
    if prlimit_path is None:
        raise SandboxUnavailableError("sandbox execution requires prlimit")
    interpreter = (python_path or Path(sys.executable)).absolute()
    required_paths = (("bwrap", bwrap_path), ("prlimit", prlimit_path), ("Python", interpreter))
    for name, path in required_paths:
        if not path.is_file() or not path.is_absolute():
            raise SandboxUnavailableError(f"sandbox {name} executable is unavailable")
    runtime_roots = tuple(root for root in DEFAULT_RUNTIME_ROOTS if root.is_dir())
    interpreter_prefix = interpreter.parent.parent
    venv_root = interpreter_prefix if (interpreter_prefix / "pyvenv.cfg").is_file() else None
    if venv_root is not None:
        # Mount the venv at a fixed internal path to keep host ancestors hidden.
        interpreter = SANDBOX_VENV / interpreter.relative_to(venv_root)
    if not runtime_roots:
        raise SandboxUnavailableError("sandbox runtime roots are unavailable")
    return LinuxSandboxRuntime(
        bwrap_path=bwrap_path.resolve(),
        prlimit_path=prlimit_path.resolve(),
        python_path=interpreter,
        runtime_roots=runtime_roots,
        venv_root=venv_root,
    )


def _mount_arguments(runtime: LinuxSandboxRuntime, mounts: SandboxMounts) -> tuple[str, ...]:
    arguments: list[str] = []
    for root in runtime.runtime_roots:
        arguments.extend(("--ro-bind", str(root.resolve()), str(root)))
    arguments.extend(("--dir", "/sandbox"))
    if runtime.venv_root is not None:
        arguments.extend(("--ro-bind", str(runtime.venv_root.resolve()), str(SANDBOX_VENV)))
    arguments.extend(
        (
            "--dir",
            str(SANDBOX_PROJECT),
            "--ro-bind",
            str(mounts.project_root.resolve()),
            str(SANDBOX_PROJECT / "src"),
            "--ro-bind",
            str(mounts.input_root.resolve()),
            str(SANDBOX_INPUT),
            "--bind",
            str(mounts.artifact_root.resolve()),
            str(SANDBOX_ARTIFACTS),
        )
    )
    return tuple(arguments)


def build_sandbox_command(
    *,
    runtime: LinuxSandboxRuntime,
    mounts: SandboxMounts,
    memory_bytes: int,
    file_bytes: int,
    file_descriptors: int,
    worker_arguments: tuple[str, ...],
) -> tuple[str, ...]:
    return (
        str(runtime.prlimit_path),
        f"--as={memory_bytes}:{memory_bytes}",
        f"--fsize={file_bytes}:{file_bytes}",
        f"--nofile={file_descriptors}:{file_descriptors}",
        "--core=0:0",
        "--",
        str(runtime.bwrap_path),
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        *_mount_arguments(runtime, mounts),
        "--setenv",
        "HOME",
        "/nonexistent",
        "--setenv",
        "LANG",
        "C.UTF-8",
        "--setenv",
        "MKL_NUM_THREADS",
        "1",
        "--setenv",
        "NUMEXPR_NUM_THREADS",
        "1",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--setenv",
        "PYTHONNOUSERSITE",
        "1",
        "--setenv",
        "PYTHONPATH",
        str(SANDBOX_PROJECT),
        "--setenv",
        "TZ",
        "UTC",
        "--chdir",
        str(SANDBOX_PROJECT),
        str(runtime.python_path),
        "-s",
        "-B",
        "-m",
        "src.sandbox.worker",
        *worker_arguments,
    )


if __name__ == "__main__":  # pragma: no cover - local runtime preflight
    # `python -m src.sandbox.linux_isolator` is the deploy preflight. It exits
    # non-zero via SandboxUnavailableError when Linux/Bubblewrap/prlimit are
    # missing, so provisioning fails closed before any unit is started.
    _ = discover_linux_runtime()
