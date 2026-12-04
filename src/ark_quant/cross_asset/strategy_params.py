"""Momentum parameters and reproducible source digests."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

# Repo root: strategy_params.py -> cross_asset -> ark_quant -> src -> project root.
# Source files and the dependency lock are addressed relative to this root so the
# digest is stable regardless of the process working directory.
_REPO_ROOT = Path(__file__).resolve().parents[3]

# The dependency-lock file whose content is folded into every strategy digest so
# an environment change (a pinned library bump) invalidates in-flight evidence.
DEPENDENCY_LOCK_FILE = "requirements.txt"

# The design-note separator (U+2016 DOUBLE VERTICAL LINE, the "‖" of s3.2). It is
# a byte sequence that cannot occur inside a compact-JSON param dump or a hex
# digest, so the three digest components can never be ambiguously concatenated.
_DIGEST_SEPARATOR = "‖"


class StrategyParamsBase(BaseModel):
    """Strict, non-empty-version base for every strategy parameter model."""

    model_config = ConfigDict(extra="forbid")

    @field_validator("strategy_version", check_fields=False)
    @classmethod
    def require_strategy_version(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("strategy_version must be non-empty")
        return value


class LaggedMomentumParams(StrategyParamsBase):
    """Parameters for the lagged-momentum tracer strategy."""

    name: Literal["lagged_momentum"] = "lagged_momentum"
    strategy_version: str
    lookback_bars: int = Field(gt=0)
    entry_threshold: float = Field(default=0.0, ge=0)
    direction: Literal["long_cash", "long_short"] = "long_cash"




# Backwards-compatible alias: the pre-v2B single-strategy config type name.
MomentumStrategyConfig = LaggedMomentumParams

# The parameter model used as the ``strategy`` field of ``CrossAssetConfig``.
# Pydantic selects the concrete model by the ``name`` tag, so a misspelled or
# unregistered strategy name fails closed at config validation.
StrategyParams = LaggedMomentumParams

STRATEGY_PARAMS_ADAPTER: TypeAdapter[Any] = TypeAdapter(StrategyParams)

# Declared implementation files per registered strategy (design note s3.2). Each
# entry's digest binds the byte content of these files. ``strategy.py`` holds the
# executable rules; ``strategy_params.py`` holds the parameter schema and the
# digest algorithm itself; ``registry.py`` holds the factory/dispatch layer that
# maps validated params onto a running strategy (a tampered factory is exactly
# "code that determines strategy behavior" — review of earlier review, blocker 2); and
# ``contracts.py`` holds the SignalStrategy call surface the simulator relies on.
# All four are load-bearing for a strategy's identity.
_STRATEGY_SOURCE = "src/ark_quant/cross_asset/strategy.py"
_PARAMS_SOURCE = "src/ark_quant/cross_asset/strategy_params.py"
_REGISTRY_SOURCE = "src/ark_quant/cross_asset/registry.py"
_CONTRACTS_SOURCE = "src/ark_quant/cross_asset/contracts.py"
_COMMON_SOURCES = (_STRATEGY_SOURCE, _PARAMS_SOURCE, _REGISTRY_SOURCE, _CONTRACTS_SOURCE)

SOURCE_FILES: dict[str, tuple[str, ...]] = {
    "lagged_momentum": _COMMON_SOURCES,
}


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_files_digest(source_files: Collection[str], *, root: Path) -> str:
    """Return sha256 over the byte content of each declared source file.

    Files are addressed relative to ``root`` and hashed in sorted order so the
    digest is deterministic and independent of declaration order. A missing file
    fails closed (``FileNotFoundError``) rather than hashing to a constant.
    """

    parts = [f"{relative}:{_file_sha256(root / relative)}" for relative in sorted(source_files)]
    return hashlib.sha256(_DIGEST_SEPARATOR.join(parts).encode()).hexdigest()


def dependency_lock_digest(*, root: Path) -> str:
    """Return sha256 of the pinned dependency lock so env changes bind too."""

    return _file_sha256(root / DEPENDENCY_LOCK_FILE)


def strategy_digest_for_params(params: BaseModel, *, root: Path | None = None) -> str:
    """Return the source-bound digest for one strategy's parameters (s3.2).

    ``strategy_digest`` = sha256(param-dump ‖ per-file byte hashes ‖ dependency-lock
    digest). Editing a declared source file, bumping a pinned dependency, or
    changing any parameter all change the digest — which is exactly the point: the
    gate's strategy-digest equality checks then bind executable content, not a
    version label.
    """

    resolved_root = _REPO_ROOT if root is None else root
    name = params.name  # type: ignore[attr-defined]
    if name not in SOURCE_FILES:
        raise ValueError(f"strategy {name!r} declares no registered source files")
    param_json = json.dumps(
        params.model_dump(mode="json"),
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    source_digest = source_files_digest(SOURCE_FILES[name], root=resolved_root)
    lock_digest = dependency_lock_digest(root=resolved_root)
    material = _DIGEST_SEPARATOR.join([param_json, source_digest, lock_digest])
    return hashlib.sha256(material.encode()).hexdigest()


def strategy_digest_for_config(strategy_subtree: Mapping[str, Any], *, root: Path | None = None) -> str:
    """Return the source-bound digest for a normalized ``strategy`` config subtree.

    The subtree is validated through the parameter model first, so the digest
    is computed from a canonical, fully-typed parameter model — identical to what
    the executable strategy produces from the same parameters.
    """

    params = STRATEGY_PARAMS_ADAPTER.validate_python(dict(strategy_subtree))
    return strategy_digest_for_params(params, root=root)
