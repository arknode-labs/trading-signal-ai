from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from .bar_contract import FLOW_FEATURE_COLUMNS

OHLCV_COLUMNS: Final[tuple[str, ...]] = ("open", "high", "low", "close", "volume")
_REQUIRED_OHLCV_COLUMNS: Final = frozenset(OHLCV_COLUMNS)
_ALLOWED_COLUMNS: Final = _REQUIRED_OHLCV_COLUMNS | frozenset(FLOW_FEATURE_COLUMNS)


def strategy_bar_frame_error(frame: pd.DataFrame) -> str | None:
    columns = tuple(frame.columns)
    actual_columns = frozenset(columns)
    if not frame.columns.is_unique:
        return "must not contain duplicate columns"
    if not _REQUIRED_OHLCV_COLUMNS.issubset(actual_columns) or not actual_columns.issubset(_ALLOWED_COLUMNS):
        return "must contain OHLCV and only known optional flow-feature columns"
    if not all(pd.api.types.is_numeric_dtype(frame[column]) for column in columns):
        return "must contain numeric OHLCV and flow-feature values"
    if not np.isfinite(frame.loc[:, OHLCV_COLUMNS].to_numpy(dtype=float)).all():
        return "must contain finite OHLCV values"
    flow_columns = tuple(column for column in FLOW_FEATURE_COLUMNS if column in actual_columns)
    if flow_columns:
        values = frame.loc[:, flow_columns].to_numpy(dtype=float)
        if not (np.isfinite(values) | np.isnan(values)).all():
            return "must contain finite or NaN flow-feature values"
    return None


__all__ = ("OHLCV_COLUMNS", "strategy_bar_frame_error")
