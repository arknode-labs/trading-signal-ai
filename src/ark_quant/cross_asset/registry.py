"""Strategy registry: name -> (param model, source files, SignalStrategy factory).

Schema v2B (design note 2026-07-09 s3.2). Adding a strategy is one registry entry
plus a parameter model in :mod:`strategy_params` and an implementation in
:mod:`strategy`; the manifest/digest machinery needs no change because the params
live under ``strategy.*`` in the same normalized config, and the digest is bound to
the entry's declared ``source_files``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from src.ark_quant.cross_asset.contracts import SignalStrategy
from src.ark_quant.cross_asset.strategy import LaggedMomentumStrategy
from src.ark_quant.cross_asset.strategy_params import (
    SOURCE_FILES,
    STRATEGY_PARAMS_ADAPTER,
    LaggedMomentumParams,
)


@dataclass(frozen=True)
class RegistryEntry:
    """One registered strategy: its param model, source files, and factory."""

    param_model: type[BaseModel]
    source_files: tuple[str, ...]
    factory: Callable[[BaseModel], SignalStrategy]


def _build_lagged_momentum(params: BaseModel) -> SignalStrategy:
    assert isinstance(params, LaggedMomentumParams)
    return LaggedMomentumStrategy(
        strategy_version=params.strategy_version,
        lookback_bars=params.lookback_bars,
        entry_threshold=params.entry_threshold,
        direction=params.direction,
    )




STRATEGY_REGISTRY: dict[str, RegistryEntry] = {
    "lagged_momentum": RegistryEntry(
        param_model=LaggedMomentumParams,
        source_files=SOURCE_FILES["lagged_momentum"],
        factory=_build_lagged_momentum,
    ),

}


def build_strategy(strategy_subtree: Mapping[str, Any]) -> SignalStrategy:
    """Build the executable ``SignalStrategy`` for a normalized ``strategy`` subtree.

    The subtree is validated through the parameter model first (fail-closed on
    an unregistered name), then dispatched to the registered factory.
    """

    params = STRATEGY_PARAMS_ADAPTER.validate_python(dict(strategy_subtree))
    entry = STRATEGY_REGISTRY[params.name]
    return entry.factory(params)
