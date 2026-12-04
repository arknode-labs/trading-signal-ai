from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Literal, Self, TypeVar

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, TypeAdapter, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from .artifact_contract import EQUITY_COLUMNS, TRADES_COLUMNS, TRADES_COLUMNS_V1
from .artifact_schema import RunManifest, RunMetrics


class ReportArtifactError(Exception):
    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)

    def __str__(self) -> str:
        return self.detail


class ReportRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ReportTrade(ReportRow):
    entry_time: datetime
    exit_time: datetime
    ticker: str = Field(min_length=1)
    direction: Literal["long", "short"]
    pnl_pct: FiniteFloat
    entry_price: FiniteFloat = Field(gt=0)
    exit_price: FiniteFloat = Field(gt=0)
    exit_reason: str = Field(min_length=1)
    bars_held: int = Field(ge=0)
    confidence: FiniteFloat = Field(ge=0, le=1)
    # None on runs sealed before the #389 fix (10-column trades.csv); True/False marks the
    # capacity-limited confidence-priority book's executed subset on schema-2 runs.
    portfolio_executed: bool | None = None

    @model_validator(mode="after")
    def require_utc_chronology(self) -> Self:
        if self.entry_time.utcoffset() != timedelta(0) or self.exit_time.utcoffset() != timedelta(0):
            raise PydanticCustomError("utc_required", "trade timestamps must be UTC")
        if self.exit_time < self.entry_time:
            raise PydanticCustomError("trade_chronology", "trade exit_time must not precede entry_time")
        return self


class ReportEquityPoint(ReportRow):
    time: datetime
    equity: FiniteFloat = Field(gt=0)

    @model_validator(mode="after")
    def require_utc_timestamp(self) -> Self:
        if self.time.utcoffset() != timedelta(0):
            raise PydanticCustomError("utc_required", "equity timestamps must be UTC")
        return self


@dataclass(frozen=True, slots=True)
class ReportData:
    manifest: RunManifest
    metrics: RunMetrics
    trades: tuple[ReportTrade, ...]
    equity: tuple[ReportEquityPoint, ...]
    integrity_warnings: tuple[str, ...] = ()
    resolved_yaml: str = ""


RowT = TypeVar("RowT", bound=ReportRow)


def _read_rows(
    path: Path,
    columns: tuple[str, ...],
    row_type: type[RowT],
    *,
    alternates: tuple[tuple[str, ...], ...] = (),
) -> tuple[RowT, ...]:
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise ReportArtifactError(detail=f"cannot parse {path.name}: {error}") from error
    return _read_rows_bytes(path.name, payload, columns, row_type, alternates=alternates)


def _read_rows_bytes(
    name: str,
    payload: bytes,
    columns: tuple[str, ...],
    row_type: type[RowT],
    *,
    alternates: tuple[tuple[str, ...], ...] = (),
) -> tuple[RowT, ...]:
    try:
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8"), newline=""))
        header = tuple(reader.fieldnames or ())
        if header != columns and header not in alternates:
            raise ReportArtifactError(detail=f"{name} has an invalid column order")
        adapter = TypeAdapter(row_type)
        rows = tuple(adapter.validate_python(row) for row in reader)
    except (OSError, UnicodeError, csv.Error, ValidationError) as error:
        raise ReportArtifactError(detail=f"cannot parse {name}: {error}") from error
    return rows


def _read_optional_text(path: Path) -> str:
    """Read a UTF-8 sidecar artifact, tolerating absence (e.g. run.resolved.yaml)."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return ""


def _integrity_warnings(data: ReportData) -> tuple[str, ...]:
    """Collect within-run consistency findings without refusing to render.

    The run's artifacts are immutable and hash-verified on the ledger, so a derived
    report should surface an inconsistency loudly rather than hide an otherwise valid
    run behind a 500. trades.csv holds every emitted trade — exactly the legacy
    population — so legacy.n_trades must match it. The canonical engine only counts the
    portfolio-executed subset (max positions / confidence-ranked selection), so it may
    be smaller than the emitted set but can never exceed it.
    """
    emitted = len(data.trades)
    warnings: list[str] = []
    if data.metrics.legacy.n_trades != emitted:
        warnings.append(
            f"legacy metric trade count ({data.metrics.legacy.n_trades}) does not match trades.csv ({emitted})"
        )
    if data.metrics.canonical.n_trades > emitted:
        warnings.append(
            f"canonical metric trade count ({data.metrics.canonical.n_trades}) exceeds trades.csv ({emitted})"
        )
    if any(current.time < previous.time for previous, current in pairwise(data.equity)):
        warnings.append("equity.csv timestamps are not chronological")
    return tuple(warnings)


def _validate_report_data(data: ReportData, run_id: str) -> ReportData:
    # Identity/structural errors are unrenderable and stay hard failures. Within-run
    # metric-consistency findings degrade to a visible banner so a valid, sealed run is
    # never hidden by a broken view (issue #386).
    if data.manifest.run_id != run_id:
        raise ReportArtifactError(detail="manifest run_id does not match the artifact directory")
    return replace(data, integrity_warnings=_integrity_warnings(data))


def load_report_data_bytes(artifacts: Mapping[str, bytes], run_id: str) -> ReportData:
    """Build report data only from already bounded, ledger-verified artifact bytes."""
    try:
        manifest = RunManifest.model_validate_json(artifacts["manifest.json"])
        metrics = RunMetrics.model_validate_json(artifacts["metrics.json"])
        trades = _read_rows_bytes(
            "trades.csv",
            artifacts["trades.csv"],
            TRADES_COLUMNS,
            ReportTrade,
            alternates=(TRADES_COLUMNS_V1,),
        )
        equity = _read_rows_bytes("equity.csv", artifacts["equity.csv"], EQUITY_COLUMNS, ReportEquityPoint)
        # Tolerant decode to match the run-directory path (_read_optional_text): a display-only
        # sidecar must never 500 the /runs/{id}/report endpoint over an odd byte.
        resolved_yaml = artifacts.get("run.resolved.yaml", b"").decode("utf-8", "replace")
    except (KeyError, UnicodeError, ValidationError) as error:
        raise ReportArtifactError(detail=f"cannot parse verified report artifacts: {error}") from error
    return _validate_report_data(ReportData(manifest, metrics, trades, equity, resolved_yaml=resolved_yaml), run_id)


def load_report_data(run_directory: Path) -> ReportData:
    """Parse the immutable Task 6 report inputs at one typed boundary."""
    try:
        root = run_directory.resolve(strict=True)
    except OSError as error:
        raise ReportArtifactError(detail=f"run directory is unavailable: {error}") from error
    if not root.is_dir():
        raise ReportArtifactError(detail="report input must be a run directory")
    try:
        manifest = RunManifest.model_validate_json((root / "manifest.json").read_bytes())
        metrics = RunMetrics.model_validate_json((root / "metrics.json").read_bytes())
    except (OSError, ValidationError) as error:
        raise ReportArtifactError(detail=f"cannot parse report JSON artifacts: {error}") from error
    trades = _read_rows(root / "trades.csv", TRADES_COLUMNS, ReportTrade, alternates=(TRADES_COLUMNS_V1,))
    equity = _read_rows(root / "equity.csv", EQUITY_COLUMNS, ReportEquityPoint)
    resolved_yaml = _read_optional_text(root / "run.resolved.yaml")
    return _validate_report_data(
        ReportData(
            manifest=manifest,
            metrics=metrics,
            trades=trades,
            equity=equity,
            resolved_yaml=resolved_yaml,
        ),
        root.name,
    )
