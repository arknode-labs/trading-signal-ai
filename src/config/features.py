"""Feature names and small CPU model defaults for the public example."""

MOMENTUM_FEATURES = [
    "lagged_momentum", "roc_5", "roc_10", "rsi_14", "macd_normalized",
    "volume_ratio", "volatility_10", "atr_14", "bb_width",
]
META_LABEL_FEATURES = MOMENTUM_FEATURES
PER_STRATEGY_DIRECTION_FEATURES = MOMENTUM_FEATURES
PER_DIRECTION_PROFITABILITY_FEATURES = MOMENTUM_FEATURES

XGBOOST_DIRECTION_PARAMS = {
    "max_depth": 3,
    "learning_rate": 0.08,
    "n_estimators": 40,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "min_child_weight": 2,
}
XGBOOST_DIRECTION_REGRESSOR_PARAMS = {
    **XGBOOST_DIRECTION_PARAMS,
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "random_state": 42,
}
XGBOOST_NON_CONSTRUCTOR_KEYS = frozenset({"low_data_threshold", "low_data_max_depth", "low_data_min_child_weight"})
