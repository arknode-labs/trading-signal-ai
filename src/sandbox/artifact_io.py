from __future__ import annotations

import json
import os
import secrets
import shutil
import time
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd  # PANDAS_OK: validates canonical DataFrame artifacts
from pydantic import ValidationError

from .artifact_contract import (
    DAILY_RETURN_COLUMNS,
    EQUITY_COLUMNS,
    MTM_DAILY_RETURN_COLUMNS,
    TRADES_COLUMNS,
    ArtifactGrammarError,
    match_grammar,
)
from .artifact_schema import RunManifest, RunMetrics
from .metrics import ComputedRunArtifacts
from .runner import SandboxRunResult

STAGING_MAX_AGE_SECONDS: Final = 3_600.0


class ArtifactPublicationError(Exception):
    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)

    def __str__(self) -> str:
        return self.detail


def cleanup_stale_staging(
    artifacts_root: Path,
    *,
    now: float | None = None,
    max_age_seconds: float = STAGING_MAX_AGE_SECONDS,
) -> tuple[str, ...]:
    """Remove only old private staging directories after ledger recovery."""
    artifacts_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    cutoff = (time.time() if now is None else now) - max_age_seconds
    removed: list[str] = []
    for path in artifacts_root.glob(".staging-*"):
        metadata = path.lstat()
        if path.is_symlink() or not path.is_dir() or metadata.st_mtime > cutoff:
            continue
        shutil.rmtree(path)
        removed.append(path.name)
    if removed:
        _fsync_directory(artifacts_root)
    return tuple(sorted(removed))


def make_stage(root: Path, run_id: str) -> Path:
    stage = root / f".staging-{run_id}-{secrets.token_hex(6)}"
    stage.mkdir(mode=0o700)
    return stage


def discard_stage(stage: Path) -> None:
    if stage.exists():
        shutil.rmtree(stage)


def write_stage(
    stage: Path,
    result: SandboxRunResult,
    manifest: RunManifest,
    metrics: RunMetrics,
    computed: ComputedRunArtifacts,
) -> None:
    _write_fsync(stage / "submission.py", result.provenance.strategy_bytes)
    _write_fsync(stage / "run.resolved.yaml", result.provenance.resolved_yaml)
    _write_fsync(stage / "manifest.json", manifest.model_dump_json(indent=2).encode("utf-8"))
    _write_fsync(stage / "trades.csv", computed.trades.to_csv(index=False).encode("utf-8"))
    _write_fsync(stage / "equity.csv", computed.equity.to_csv(index=False).encode("utf-8"))
    _write_fsync(stage / "daily_returns.csv", computed.daily_returns.to_csv(index=False).encode("utf-8"))
    if computed.mtm_daily_returns is not None:
        _write_fsync(
            stage / "mtm_daily_returns.csv",
            computed.mtm_daily_returns.to_csv(index=False).encode("utf-8"),
        )
    _write_fsync(stage / "metrics.json", metrics.model_dump_json(indent=2).encode("utf-8"))
    log = {
        "created_utc": manifest.created_utc.isoformat().replace("+00:00", "Z"),
        "event": "sandbox_run_completed",
        "on_ledger": manifest.on_ledger,
        "run_id": manifest.run_id,
        "stamp": metrics.deflation.stamp.value,
    }
    _write_fsync(stage / "run.log", (json.dumps(log, allow_nan=False, sort_keys=True) + "\n").encode("utf-8"))
    _validate_stage(stage, result)
    _fsync_directory(stage)
    _fsync_directory(stage.parent)


def publish_off_ledger(stage: Path, final: Path) -> None:
    if final.exists():
        raise ArtifactPublicationError(detail=f"run directory already exists: {final.name}")
    os.rename(stage, final)
    _fsync_directory(final.parent)


def _validate_stage(stage: Path, result: SandboxRunResult) -> None:
    try:
        match_grammar({path.name for path in stage.iterdir()})
    except ArtifactGrammarError as error:
        raise ArtifactPublicationError(detail="staged run does not match the artifact grammar") from error
    try:
        RunManifest.model_validate_json((stage / "manifest.json").read_bytes())
        RunMetrics.model_validate_json((stage / "metrics.json").read_bytes())
    except ValidationError as error:
        raise ArtifactPublicationError(detail=f"staged JSON artifact is invalid: {error}") from error
    if (stage / "submission.py").read_bytes() != result.provenance.strategy_bytes:
        raise ArtifactPublicationError(detail="staged submission bytes changed")
    if (stage / "run.resolved.yaml").read_bytes() != result.provenance.resolved_yaml:
        raise ArtifactPublicationError(detail="staged resolved config bytes changed")
    for name, columns in (
        ("trades.csv", TRADES_COLUMNS),
        ("equity.csv", EQUITY_COLUMNS),
        ("daily_returns.csv", DAILY_RETURN_COLUMNS),
    ):
        frame = pd.read_csv(stage / name)
        if tuple(frame.columns) != columns:
            raise ArtifactPublicationError(detail=f"{name} has an invalid column order")
        numeric = frame.select_dtypes(include=[np.number])
        if not numeric.empty and not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ArtifactPublicationError(detail=f"{name} contains non-finite values")
    mtm_path = stage / "mtm_daily_returns.csv"
    if mtm_path.exists():
        frame = pd.read_csv(mtm_path)
        if tuple(frame.columns) != MTM_DAILY_RETURN_COLUMNS:
            raise ArtifactPublicationError(detail="mtm_daily_returns.csv has an invalid column order")
        numeric = frame.select_dtypes(include=[np.number])
        if not numeric.empty and not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ArtifactPublicationError(detail="mtm_daily_returns.csv contains non-finite values")


def _write_fsync(path: Path, payload: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise ArtifactPublicationError(detail=f"write made no progress for {path.name}")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
