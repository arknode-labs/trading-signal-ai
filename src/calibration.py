"""Calibration utilities shared between training and inference.

EnsemblePlattCalibrator replicates the walk-forward's
CalibratedClassifierCV(method="sigmoid", cv=5) behavior but
is compatible with sklearn 1.4+ (no FrozenEstimator dependency).
"""

import numpy as np
from sklearn.linear_model import LogisticRegression


class EnsemblePlattCalibrator:
    """5-fold cross-validated Platt sigmoid calibration.

    Stores N LogisticRegression calibrators fitted on different CV folds
    of (raw_probability, label) pairs.  At prediction time, applies all
    calibrators and returns the mean calibrated probability.

    Interface matches sklearn calibrators: ``predict_proba(X) -> (N, 2)``
    so it can be used as a drop-in replacement for LogisticRegression or
    IsotonicRegression in the production inference wrapper.
    """

    def __init__(self, calibrators: list[LogisticRegression]):
        self.calibrators = calibrators

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Average calibrated probabilities across all fold calibrators.

        Args:
            X: Raw probabilities, shape (N, 1) or (N,).

        Returns:
            Calibrated probabilities, shape (N, 2) — columns [P(0), P(1)].
        """
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        preds = np.column_stack([cal.predict_proba(X)[:, 1] for cal in self.calibrators])
        mean_p1 = preds.mean(axis=1)
        return np.column_stack([1 - mean_p1, mean_p1])

    def __repr__(self) -> str:
        coefs = [f"{cal.coef_[0][0]:.4f}" for cal in self.calibrators]
        return f"EnsemblePlattCalibrator(n_folds={len(self.calibrators)}, coefs=[{', '.join(coefs)}])"
