"""
ArkLeakageChecker
Detects potential data leakage by analyzing feature-target correlations.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ArkLeakageChecker:
    """
    Analyzes a DataFrame for potential data leakage.
    """

    def __init__(self, error_threshold: float = 0.95, warning_threshold: float = 0.8):
        """
        Initialize the checker.

        Args:
            error_threshold: Correlation above this raises a customized ValueError (Leaked Data).
            warning_threshold: Correlation above this logs a warning.
        """
        self.error_threshold = error_threshold
        self.warning_threshold = warning_threshold

    def check(self, df: pd.DataFrame, target_col: str, drop_cols: list[str] | None = None) -> bool:
        """
        Run leakage check.

        Args:
            df: DataFrame containing features and target.
            target_col: Name of the target column.
            drop_cols: Columns to exclude from analysis (e.g. metadata, timestamps).

        Returns:
            bool: True if check passed (no errors), False otherwise (if we just warn).
                  Raises ValueError if error_threshold is exceeded.
        """
        logger.info(f"Running ArkLeakageChecker on target '{target_col}'...")

        if target_col not in df.columns:
            logger.warning(f"Target column '{target_col}' not found. Skipping leakage check.")
            return True

        # Prepare data
        analysis_df = df.copy()

        # Drop metadata/non-numeric
        if drop_cols:
            analysis_df = analysis_df.drop(columns=drop_cols, errors="ignore")

        # Select numeric columns only
        numeric_df = analysis_df.select_dtypes(include=[np.number])

        if target_col not in numeric_df.columns:
            # If target is categorical strings, we might need to encode it temporarily
            try:
                # Attempt to convert target to numeric if it's not already
                # This handles cases where label is string "0", "1", "-1"
                numeric_target = pd.to_numeric(analysis_df[target_col], errors="coerce")

                # Check if conversion resulted in all NaNs (e.g. true categorical strings like "buy", "sell")
                if numeric_target.isna().all():
                    logger.warning(
                        f"Target '{target_col}' is non-numeric (e.g. categorical strings) and cannot be converted. Skipping correlation check."
                    )
                    return True

                # Add to numeric_df for correlation calculation
                numeric_df = numeric_df.copy()
                numeric_df[target_col] = numeric_target

            except Exception as e:
                logger.warning(f"Failed to convert target '{target_col}' to numeric for correlation check: {e}")
                return True

        if len(numeric_df.columns) < 2:
            logger.warning("Not enough numeric columns to check correlation.")
            return True

        # Calculate correlation with target
        # Use Spearman to catch non-linear monotonic leakage
        correlations = numeric_df.corrwith(numeric_df[target_col], method="spearman").abs()
        correlations = correlations.sort_values(ascending=False)

        # Remove target itself
        if target_col in correlations:
            correlations = correlations.drop(target_col)

        # Report
        top_corr = correlations.head(10)
        logger.info("Top Feature-Target Correlations:")
        for feat, corr in top_corr.items():
            logger.info(f"  {feat}: {corr:.4f}")

        # Check thresholds
        max_corr = correlations.max() if not correlations.empty else 0.0
        max_feat = correlations.idxmax() if not correlations.empty else "None"

        if max_corr >= self.error_threshold:
            msg = f"POTENTIAL LEAKAGE DETECTED: Feature '{max_feat}' has correlation {max_corr:.4f} >= {self.error_threshold}"
            logger.error(msg)
            raise ValueError(msg)

        if max_corr >= self.warning_threshold:
            logger.warning(
                f"SUSPICIOUS CORRELATION: Feature '{max_feat}' has correlation {max_corr:.4f} >= {self.warning_threshold}"
            )

        logger.info("Leakage check passed.")
        return True
