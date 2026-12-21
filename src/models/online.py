"""
AdaptGuard AI — Online Learning Models
Always-Online learner using SGDClassifier (partial_fit).
Represents: "Update continuously whenever a confirmed label arrives."
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from src.utils.logger import get_logger
from src.utils.config import load_config

log = get_logger("models.online")


class AlwaysOnlineModel:
    """
    Online learner that updates on every confirmed label.

    Uses SGDClassifier.partial_fit() to update incrementally.
    Represents the upper-bound adaptation frequency baseline.

    Key difference from AdaptiveML:
    - Updates on EVERY confirmed label (no selectivity)
    - No drift detection
    - No validation gate
    - Can become unstable if labels are noisy

    Note on class weighting:
    sklearn's `class_weight='balanced'` is NOT supported with partial_fit().
    We compute balanced weights from the initial training set via
    compute_class_weight() and apply them as sample_weight on every
    partial_fit() call — this is the sklearn-recommended pattern.
    """

    def __init__(
        self,
        loss: str = "log_loss",
        random_state: int = 42,
        name: str = "always_online",
    ):
        self.name = name
        # Do NOT pass class_weight='balanced' — incompatible with partial_fit.
        # Class balancing is handled via sample_weight in initial_fit/observe.
        self.model = SGDClassifier(
            loss=loss,
            random_state=random_state,
            learning_rate="optimal",
            max_iter=1,
            warm_start=True,
        )
        self.scaler        = StandardScaler()
        self.version       = 1
        self.update_count  = 0
        self._fitted       = False
        self._class_weight = {0: 1.0, 1: 1.0}   # updated in initial_fit()
        self._classes      = np.array([0, 1])

    def initial_fit(self, X: pd.DataFrame, y: pd.Series) -> "AlwaysOnlineModel":
        """Initial batch training before streaming begins.

        Computes balanced class weights from y, stores them, and uses them as
        sample_weight in the first partial_fit call. Subsequent observe() calls
        reuse the stored weights for per-sample weighting.
        """
        log.info(f"[{self.name}] Initial training on {len(X):,} samples ...")
        X_arr = X.to_numpy(dtype=np.float64) if hasattr(X, "to_numpy") else np.asarray(X, dtype=np.float64)
        y_arr = y.to_numpy() if hasattr(y, "to_numpy") else np.asarray(y)
        X_scaled = self.scaler.fit_transform(X_arr)

        # Compute balanced weights from the initial training labels
        classes = np.array([0, 1])
        weights = compute_class_weight("balanced", classes=classes, y=y_arr)
        self._class_weight = {0: float(weights[0]), 1: float(weights[1])}
        sample_weight = np.array([self._class_weight[int(label)] for label in y_arr])

        self.model.partial_fit(X_scaled, y_arr, classes=classes,
                               sample_weight=sample_weight)
        self._fitted = True
        log.info(
            f"[{self.name}] Initial training done. "
            f"Class weights: 0={weights[0]:.3f}, 1={weights[1]:.3f}"
        )
        return self

    def _scale_array(self, X_arr: np.ndarray) -> np.ndarray:
        """Exact StandardScaler transform on numpy arrays without DataFrame overhead."""
        return (X_arr - self.scaler.mean_) / self.scaler.scale_

    def observe(self, X_row: pd.DataFrame | np.ndarray, y: int) -> None:
        """
        Update the model with a single confirmed-label sample.

        Args:
            X_row: Single-row DataFrame or 1D/2D ndarray with feature values.
            y:     Confirmed fraud label (0 or 1).
        """
        if not self._fitted:
            raise RuntimeError("Model must be initially fitted before observing.")

        if isinstance(X_row, np.ndarray):
            X_arr = X_row.reshape(1, -1) if X_row.ndim == 1 else X_row
        else:
            X_arr = X_row.to_numpy(dtype=np.float64)
        X_scaled = self._scale_array(X_arr)
        w = np.array([self._class_weight[int(y)]])
        self.model.partial_fit(X_scaled, [y], classes=self._classes, sample_weight=w)
        self.update_count += 1

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"[{self.name}] Not fitted.")
        if isinstance(X, np.ndarray):
            X_arr = X.reshape(1, -1) if X.ndim == 1 else X
        else:
            X_arr = X.to_numpy(dtype=np.float64)
        X_scaled = self._scale_array(X_arr)
        return self.model.predict_proba(X_scaled)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    @property
    def total_updates(self) -> int:
        return self.update_count


class RiverOnlineModel:
    """
    Online model using the River library for streaming ML.
    Wraps River's HoeffdingAdaptiveTreeClassifier.

    River provides native support for concept drift via ADWIN internally.
    Used as an alternative online baseline.

    Note: Requires river>=0.21.0
    """

    def __init__(self, name: str = "river_hat"):
        self.name = name
        self.update_count = 0
        self._model = None
        self._init_model()

    def _init_model(self):
        try:
            from river import tree
            self._model = tree.HoeffdingAdaptiveTreeClassifier(
                grace_period=200,
                delta=1e-7,
                leaf_prediction="nb",
            )
            log.info(f"[{self.name}] River HoeffdingAdaptiveTreeClassifier initialized.")
        except ImportError:
            log.error("River library not installed. Install with: pip install river==0.21.2")
            self._model = None

    def observe(self, x: dict, y: int) -> None:
        """Update with a single observation (x as dict, y as label)."""
        if self._model is None:
            return
        self._model.learn_one(x, y)
        self.update_count += 1

    def predict_proba_one(self, x: dict) -> float:
        """Predict fraud probability for one transaction (x as dict)."""
        if self._model is None:
            return 0.5
        proba = self._model.predict_proba_one(x)
        return proba.get(1, 0.0)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.array([
            self.predict_proba_one(row.to_dict())
            for _, row in X.iterrows()
        ])
