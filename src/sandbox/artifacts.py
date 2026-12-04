from __future__ import annotations

import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import pandas as pd  # PANDAS_OK: trusted sealed-window artifact input
from pydantic import TypeAdapter, ValidationError

from .artifact_contract import (
    INITIAL_CAPITAL,
    LEVERAGE,
    MAX_POSITIONS,
    POSITION_SIZE_PCT,
    PRIORITY_COLUMN,
)
from .artifact_io import (
    ArtifactPublicationError,
    cleanup_stale_staging,
    discard_stage,
    make_stage,
    publish_off_ledger,
    write_stage,
)
from .artifact_schema import (
    ManifestPins,
    ManifestWindow,
    PortfolioPins,
    RunId,
    RunManifest,
    RunMetrics,
)
from .metrics import build_local_run_metrics, compute_run_artifacts
from .runner import SandboxRunResult

CROCKFORD32: Final = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


@dataclass(frozen=True, slots=True)
class PublishedRun:
    run_id: str
    run_directory: Path
    metrics: RunMetrics
    on_ledger: bool


def new_run_id(created_at: datetime | None = None) -> str:
    timestamp = created_at or datetime.now(UTC)
    if timestamp.utcoffset() != UTC.utcoffset(timestamp):
        raise ArtifactPublicationError(detail="run timestamp must be UTC")
    milliseconds = int(timestamp.timestamp() * 1_000)
    value = (milliseconds << 80) | int.from_bytes(secrets.token_bytes(10), byteorder="big")
    encoded = ["0"] * 26
    for index in range(25, -1, -1):
        value, digit = divmod(value, 32)
        encoded[index] = CROCKFORD32[digit]
    return "".join(encoded)




def _manifest(
    result: SandboxRunResult,
    *,
    run_id: str,
    created_at: datetime,
    on_ledger: bool,
) -> RunManifest:
    provenance = result.provenance
    config = provenance.resolved_config
    return RunManifest(
        schema_version=1,
        run_id=run_id,
        created_utc=created_at,
        submission_hash=provenance.submission_hash,
        hash_algorithm=provenance.hash_algorithm,
        strategy_name=provenance.strategy_name,
        strategy_sha256=provenance.strategy_sha256,
        resolved_config_sha256=provenance.resolved_config_sha256,
        family=config.family,
        symbols=config.symbols,
        timeframe=config.timeframe,
        window=ManifestWindow(start=config.window.start.isoformat(), end=config.window.end.isoformat()),
        sim_strategy=config.sim_strategy,
        params=config.params,
        pinned=ManifestPins(
            fees_pct=config.fees_pct,
            slippage_model=config.slippage_model,
            include_funding_costs=config.include_funding_costs,
            entry_price_mode=config.entry_price_mode,
            end_date_seal=config.end_date_seal.isoformat(),
            metric_engine=config.metric_engine,
        ),
        portfolio_pinned=PortfolioPins(
            max_positions=MAX_POSITIONS,
            position_size_pct=POSITION_SIZE_PCT,
            initial_capital=INITIAL_CAPITAL,
            leverage=LEVERAGE,
            priority_col=PRIORITY_COLUMN,
            booking="event",
        ),
        bars_version=provenance.bars_version,
        simcore_sha=provenance.simcore_sha,
        on_ledger=on_ledger,
        graduable=on_ledger,
        identity=provenance.identity,
    )




def publish_run(
    result: SandboxRunResult,
    *,
    artifacts_root: Path,
    run_id: str | None = None,
    created_at: datetime | None = None,
    bars_by_symbol: Mapping[str, pd.DataFrame] | None = None,
) -> PublishedRun:
    """Publish a local runner result atomically."""
    timestamp = created_at or datetime.now(UTC)
    if timestamp.utcoffset() != UTC.utcoffset(timestamp):
        raise ArtifactPublicationError(detail="run timestamp must be UTC")
    identity = run_id or new_run_id(timestamp)
    try:
        TypeAdapter(RunId).validate_python(identity)
    except ValidationError as error:
        raise ArtifactPublicationError(detail="run_id must be a canonical ULID") from error
    root = artifacts_root.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    final = root / identity
    computed = compute_run_artifacts(
        result.trades,
        result.provenance.resolved_config,
        bars_by_symbol=bars_by_symbol,
    )
    cleanup_stale_staging(root)
    metrics = build_local_run_metrics(
        computed,
        family=result.provenance.resolved_config.family,
        bars_version=result.provenance.bars_version,
        simcore_sha=result.provenance.simcore_sha,
    )
    stage = make_stage(root, identity)
    try:
        write_stage(
            stage,
            result,
            _manifest(result, run_id=identity, created_at=timestamp, on_ledger=False),
            metrics,
            computed,
        )
        publish_off_ledger(stage, final)
    finally:
        discard_stage(stage)
    return PublishedRun(run_id=identity, run_directory=final, metrics=metrics, on_ledger=False)
