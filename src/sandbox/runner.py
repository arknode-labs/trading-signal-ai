from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd  # PANDAS_OK - canonical runner contract is DataFrame-based

from .artifact_schema import MechanismIdentity, SymbolSignalDigest
from .causality_binding import CausalityBinder
from .isolation import SandboxLimits, execute_submission
from .mechanism_identity import build_mechanism_identity
from .submission import (
    SUBMISSION_HASH_ALGORITHM,
    ResolvedSubmission,
    ResolvedSubmissionConfig,
    resolve_submission,
)
from .worker_protocol import SubmissionBehavior


@dataclass(frozen=True, slots=True)
class SandboxRunProvenance:
    submission_hash: str
    hash_algorithm: Literal["sha256-framed-v1"]
    strategy_sha256: str
    strategy_bytes: bytes
    strategy_name: str
    resolved_config_sha256: str
    resolved_yaml: bytes
    resolved_config: ResolvedSubmissionConfig
    bars_version: str
    simcore_sha: str
    # Absent only when the hermetic worker returned no behavior block (a pre-policy
    # result); the run then seals no identity and keeps the content-address fallback.
    identity: MechanismIdentity | None = None


@dataclass(frozen=True, slots=True)
class SandboxRunResult:
    trades: pd.DataFrame
    provenance: SandboxRunProvenance


def _identity(submission: ResolvedSubmission, behavior: SubmissionBehavior | None) -> MechanismIdentity | None:
    if behavior is None:
        return None
    return build_mechanism_identity(
        strategy_bytes=submission.strategy_bytes,
        config=submission.config,
        probe_sha256=behavior.probe_sha256,
        probe_detail=behavior.probe_detail,
        executed_signals=tuple(
            SymbolSignalDigest(symbol=entry.symbol, signals_sha256=entry.signals_sha256)
            for entry in behavior.executed_signals
        ),
    )


def run_submission(
    strategy_path: Path,
    config_path: Path,
    bars_by_symbol: dict[str, pd.DataFrame],
    *,
    bars_version: str,
    simcore_sha: str,
    end_date_seal: str,
    limits: SandboxLimits | None = None,
    causality_binder: CausalityBinder | None = None,
) -> SandboxRunResult:
    """Resolve and execute one submission through the hermetic Linux boundary.

    ``causality_binder`` is how a caller that replays the *same* frozen rule against the *same*
    owed date more than once - the forward board, and only it - makes those replays share one
    cut set. A submission run passes none and draws its own; see ``causality_binding``.
    """
    submission = resolve_submission(
        strategy_path,
        config_path,
        bars_version=bars_version,
        simcore_sha=simcore_sha,
        end_date_seal=end_date_seal,
    )
    return execute_resolved_submission(submission, bars_by_symbol, limits=limits, causality_binder=causality_binder)


def execute_resolved_submission(
    submission: ResolvedSubmission,
    bars_by_symbol: dict[str, pd.DataFrame],
    *,
    limits: SandboxLimits | None = None,
    causality_binder: CausalityBinder | None = None,
) -> SandboxRunResult:
    execution = execute_submission(
        submission,
        bars_by_symbol,
        limits or SandboxLimits(),
        causality_binder=causality_binder,
    )
    trades = execution.trades
    provenance = SandboxRunProvenance(
        submission_hash=submission.submission_hash,
        hash_algorithm=SUBMISSION_HASH_ALGORITHM,
        strategy_sha256=hashlib.sha256(submission.strategy_bytes).hexdigest(),
        strategy_bytes=submission.strategy_bytes,
        strategy_name=submission.strategy_name,
        resolved_config_sha256=hashlib.sha256(submission.resolved_yaml).hexdigest(),
        resolved_yaml=submission.resolved_yaml,
        resolved_config=submission.config,
        bars_version=submission.bars_version,
        simcore_sha=submission.simcore_sha,
        identity=_identity(submission, execution.behavior),
    )
    return SandboxRunResult(trades=trades, provenance=provenance)
