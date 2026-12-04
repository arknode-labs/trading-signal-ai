from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from .artifact_contract import ROUND_TRIP_FEES_PCT
from .strategy_policy import (
    ConfigValue,
    SubmissionConfigError,
    validate_strategy_source,
)

PINNED_FIELDS: Final = frozenset(
    {"fees_pct", "slippage_model", "include_funding_costs", "entry_price_mode", "end_date", "metric_engine"}
)
SUBMISSION_HASH_ALGORITHM: Final = "sha256-framed-v1"


class RunWindow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    start: date
    end: date

    @model_validator(mode="after")
    def require_ordered_dates(self) -> Self:
        if self.start > self.end:
            raise PydanticCustomError("window_order", "window start must be on or before window end")
        return self


class ReportConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    regime_analysis: bool = False


class SubmissionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    symbols: tuple[str, ...] = Field(min_length=1)
    timeframe: str = Field(min_length=1)
    window: RunWindow
    sim_strategy: Literal[
        "A_symmetric",
        "B_separate",
        "C_sl_only",
        "D_fixed_exit",
        "E_triple_barrier",
        "F_chandelier",
        "G_rule_exit",
    ]
    barrier_width: float = 1.0
    volatility_window: int = Field(default=24, ge=1)
    chandelier_atr_period: int = Field(default=22, ge=1)
    chandelier_atr_mult: float = Field(default=3.0, gt=0)
    max_hold_bars: int = Field(default=24, ge=1)
    params: dict[str, ConfigValue]
    family: str = Field(min_length=1)
    report: ReportConfig = ReportConfig()


class ResolvedSubmissionConfig(SubmissionConfig):
    fees_pct: float = ROUND_TRIP_FEES_PCT
    slippage_model: Literal["none"] = "none"
    include_funding_costs: Literal[False] = False
    entry_price_mode: Literal["next_open"] = "next_open"
    end_date_seal: date
    metric_engine: Literal["legacy"] = "legacy"


@dataclass(frozen=True, slots=True)
class ResolvedSubmission:
    strategy_path: Path
    strategy_bytes: bytes
    strategy_source: str
    strategy_name: str
    config: ResolvedSubmissionConfig
    resolved_yaml: bytes
    submission_hash: str
    bars_version: str
    simcore_sha: str


def _load_config(path: Path) -> dict[str, ConfigValue]:
    try:
        with path.open(encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
    except OSError as error:
        raise SubmissionConfigError(f"could not read run config: {error.strerror}") from error
    except yaml.YAMLError as error:
        raise SubmissionConfigError(f"run config is invalid YAML: {error}") from error
    if not isinstance(loaded, dict):
        raise SubmissionConfigError("run config must contain a mapping")
    return loaded


def _parse_agent_config(raw: dict[str, ConfigValue]) -> SubmissionConfig:
    pinned = PINNED_FIELDS.intersection(raw)
    if pinned:
        raise SubmissionConfigError(f"run config may not override pinned field: {sorted(pinned)[0]}")
    try:
        return SubmissionConfig.model_validate(raw)
    except ValidationError as error:
        raise SubmissionConfigError(f"run config does not match the submission contract: {error}") from error


def _resolved_yaml(config: ResolvedSubmissionConfig) -> bytes:
    return yaml.safe_dump(config.model_dump(mode="json"), allow_unicode=True, sort_keys=True).encode("utf-8")


def _submission_hash(strategy_bytes: bytes, resolved_yaml: bytes, bars_version: str, simcore_sha: str) -> str:
    digest = hashlib.sha256()
    for component in (strategy_bytes, resolved_yaml, bars_version.encode("utf-8"), simcore_sha.encode("utf-8")):
        digest.update(len(component).to_bytes(8, byteorder="big"))
        digest.update(component)
    return digest.hexdigest()


def _strategy_name(tree: ast.Module) -> str:
    return next(
        node.name
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and any(isinstance(base, ast.Name) and base.id == "StrategyBase" for base in node.bases)
    )


def resolve_submission(
    strategy_path: Path,
    config_path: Path,
    *,
    bars_version: str,
    simcore_sha: str,
    end_date_seal: str,
) -> ResolvedSubmission:
    if not simcore_sha.strip():
        raise SubmissionConfigError("simulator revision is required")
    if config_path.name != "run.yaml":
        raise SubmissionConfigError("run config must be named run.yaml")
    try:
        strategy_bytes = strategy_path.read_bytes()
        source = strategy_bytes.decode("utf-8")
    except OSError as error:
        raise SubmissionConfigError(f"could not read strategy: {error.strerror}") from error
    except UnicodeDecodeError as error:
        raise SubmissionConfigError("strategy must be UTF-8 text") from error
    tree = validate_strategy_source(source)
    try:
        seal = date.fromisoformat(end_date_seal)
    except ValueError as error:
        raise SubmissionConfigError("end-date seal must use YYYY-MM-DD") from error
    agent_config = _parse_agent_config(_load_config(config_path))
    if agent_config.window.end > seal:
        raise SubmissionConfigError("run window end exceeds the sandbox end-date seal")
    config = ResolvedSubmissionConfig(**agent_config.model_dump(), end_date_seal=seal)
    resolved_yaml = _resolved_yaml(config)
    return ResolvedSubmission(
        strategy_path=strategy_path,
        strategy_bytes=strategy_bytes,
        strategy_source=source,
        strategy_name=_strategy_name(tree),
        config=config,
        resolved_yaml=resolved_yaml,
        submission_hash=_submission_hash(strategy_bytes, resolved_yaml, bars_version, simcore_sha),
        bars_version=bars_version,
        simcore_sha=simcore_sha,
    )
