"""
AdaptGuard AI — Candidate Model Training & Validation Gate
Implements the Champion-Challenger pattern for safe model promotion.

The validation gate is the critical safety mechanism. It prevents production
degradation by comparing candidate models against the production model
on a held-out chronological validation window BEFORE any promotion occurs.

Two distinct outcomes from this module:
- REJECTION: Candidate fails gate — never reaches production (not a rollback)
- ACCEPTANCE: Candidate passes gate — promoted by the controller
"""

import time
import numpy as np
import pandas as pd
import joblib
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum
from pathlib import Path
from typing import Optional, Any

from sklearn.preprocessing import StandardScaler

from src.utils.logger import get_logger
from src.utils.config import load_config
from src.evaluation.metrics import evaluate_predictions

log = get_logger("adaptation.candidate")


# ============================================================
# Challenger Strategy
# ============================================================

class ChallengerStrategy(str, Enum):
    """
    Training strategy for the challenger (candidate) model.

    Defined in config: adaptation.challenger_strategy

    RECENT_ONLY:
        Train only on the most recent candidate_window_days of confirmed data.
        Fastest to adapt to abrupt drift but may lose generalization.
        Default and safest choice.

    RECENT_HISTORICAL:
        Combine recent window with a stratified random sample from earlier history.
        Protects against catastrophic forgetting for gradual drift.
        Controlled by config: adaptation.historical_sample_size.

    RECENCY_WEIGHTED:
        Train on full history with exponential decay sample weights.
        Recent samples are weighted higher; older samples progressively discounted.
        Controlled by config: adaptation.recency_halflife_days.

    IMPORTANT: All strategies must:
      1. Use ONLY confirmed (released) labels — no future labels.
      2. Maintain chronological ordering for temporal validity.
      3. Respect the training / validation split time boundary.
    """
    RECENT_ONLY       = "recent_only"
    RECENT_HISTORICAL = "recent_historical"
    RECENCY_WEIGHTED  = "recency_weighted"


@dataclass
class ValidationResult:
    """Result from the validation gate comparison."""
    candidate_version:   int
    production_version:  int
    gate_passed:         bool
    rejection_reason:    str          # Empty string if passed

    # Candidate metrics
    candidate_pr_auc:   float
    candidate_recall:   float
    candidate_precision: float
    candidate_fpr:      float
    candidate_latency_ms: float

    # Production metrics (on same window)
    production_pr_auc:   float
    production_recall:   float

    # Gate criteria results
    prauc_improved:      bool
    recall_above_floor:  bool
    fpr_acceptable:      bool
    latency_acceptable:  bool


class ThresholdAlignedModel:
    """
    Picklable wrapper applying a monotone probability alignment around `threshold`
    so `prob >= 0.5` corresponds cleanly to `raw_prob >= threshold` while preserving
    exact PR-AUC / ROC-AUC rank order across all predictions.
    """

    def __init__(self, base_model: Any, threshold: float = 0.5):
        self.base_model = base_model
        self.threshold  = float(np.clip(threshold, 1e-4, 1.0 - 1e-4))

    def predict_proba(self, X) -> np.ndarray:
        raw = np.asarray(self.base_model.predict_proba(X), dtype=np.float64)
        p1 = raw[:, 1]
        t = self.threshold
        if abs(t - 0.5) < 1e-9:
            aligned = p1
        else:
            aligned = np.where(
                p1 >= t,
                0.5 + 0.5 * (p1 - t) / max(1.0 - t, 1e-9),
                0.5 * p1 / max(t, 1e-9),
            )
            aligned = np.clip(aligned, 0.0, 1.0)
        return np.column_stack([1.0 - aligned, aligned])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def get_params(self, deep: bool = True) -> dict:
        params = {"threshold": self.threshold}
        if deep and hasattr(self.base_model, "get_params"):
            for k, v in self.base_model.get_params(deep=deep).items():
                params[f"base_model__{k}"] = v
        return params


class CandidateTrainer:
    """
    Trains a candidate model on recent confirmed-label data.

    Uses the window of confirmed transactions from the delayed-label buffer.
    The window is chronologically ordered and does NOT include the validation window.

    STRATEGIES:
        See ChallengerStrategy for full documentation.
        Strategy is loaded from config (adaptation.challenger_strategy).
        All strategies operate only on confirmed, pre-split training data.

    CONSTRUCTION:
        Use CandidateTrainer.from_config(model_factory, cfg) for config-driven setup.
    """

    def __init__(
        self,
        model_factory,
        strategy:  ChallengerStrategy = ChallengerStrategy.RECENT_ONLY,
        historical_sample_size: int = 2000,
        recency_halflife_days:  int = 14,
        auto_scale_pos_weight:  bool = True,
        calibrate_threshold:    bool = True,
        calibration_fpr_target: float = 0.08,
        scaler: Optional[StandardScaler] = None,
        name: str = "candidate",
    ):
        self.model_factory          = model_factory
        self.strategy               = strategy
        self.historical_sample_size = historical_sample_size
        self.recency_halflife_days  = recency_halflife_days
        self.auto_scale_pos_weight  = auto_scale_pos_weight
        self.calibrate_threshold    = calibrate_threshold
        self.calibration_fpr_target = calibration_fpr_target
        self.scaler        = scaler or StandardScaler()
        self.name          = name
        self._fitted_model = None
        self._is_fitted    = False
        # Historical buffer for RECENT_HISTORICAL strategy
        self._history_X:  Optional[pd.DataFrame] = None
        self._history_y:  Optional[pd.Series]    = None
        # Per-call training metadata (populated by _train_* methods, read by controller)
        self._last_train_meta: dict = {}

    @classmethod
    def from_config(cls, model_factory, cfg: dict) -> "CandidateTrainer":
        """
        Construct CandidateTrainer with strategy and params loaded from config.

        Args:
            model_factory: Callable that returns a fresh unfitted model.
            cfg:           Project config dict (from load_config()).

        Returns:
            Fully configured CandidateTrainer.
        """
        adpt = cfg.get("adaptation", {})
        gate_fpr = float(adpt.get("gate", {}).get("fpr_ceiling", 0.10))
        strategy_str = adpt.get("challenger_strategy", "recent_only")
        try:
            strategy = ChallengerStrategy(strategy_str)
        except ValueError:
            log.warning(
                f"[CandidateTrainer] Unknown challenger_strategy '{strategy_str}'. "
                f"Falling back to RECENT_ONLY."
            )
            strategy = ChallengerStrategy.RECENT_ONLY
        return cls(
            model_factory          = model_factory,
            strategy               = strategy,
            historical_sample_size = adpt.get("historical_sample_size", 2000),
            recency_halflife_days  = adpt.get("recency_halflife_days",  14),
            auto_scale_pos_weight  = adpt.get("auto_scale_pos_weight",  True),
            calibrate_threshold    = adpt.get("calibrate_threshold",    True),
            calibration_fpr_target = float(adpt.get("calibration_fpr_target", min(0.08, 0.85 * gate_fpr))),
        )

    def store_history(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> None:
        """
        Append confirmed training data to historical buffer.

        Called after each adaptation cycle to maintain history
        for RECENT_HISTORICAL and RECENCY_WEIGHTED strategies.
        Must only be called AFTER the train/validation split to avoid leakage.

        Args:
            X: Feature matrix from the training portion of the confirmed window.
            y: Confirmed fraud labels.
        """
        if self._history_X is None:
            self._history_X = X.copy()
            self._history_y = y.copy()
        else:
            self._history_X = pd.concat([self._history_X, X], ignore_index=True)
            self._history_y = pd.concat([self._history_y, y], ignore_index=True)
        log.debug(
            f"[CandidateTrainer] History updated: {len(self._history_X):,} total samples"
        )

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        timestamps: Optional[pd.Series] = None,
    ) -> Any:
        """
        Train a new candidate model using the configured strategy.

        Args:
            X_train:    Feature matrix from recent confirmed-label window.
                        This is the training portion ONLY (before val cutoff).
            y_train:    Confirmed fraud labels.
            timestamps: Optional series of timestamps for RECENCY_WEIGHTED strategy.
                        Must be provided if strategy == RECENCY_WEIGHTED.

        Returns:
            Fitted sklearn-compatible model.

        Notes:
            No label leakage: X_train/y_train must only contain pre-validation-cutoff data.
            This invariant is enforced by the caller (AdaptiveController._run_adaptation_cycle).
        """
        if len(X_train) < 50:
            raise ValueError(
                f"Insufficient training data for candidate: {len(X_train)} samples. "
                f"Need at least 50."
            )

        log.info(
            f"[CandidateTrainer] Training | strategy={self.strategy.value} | "
            f"samples={len(X_train):,} | fraud_rate={y_train.mean()*100:.3f}%"
        )

        if self.strategy == ChallengerStrategy.RECENT_ONLY:
            return self._train_recent_only(X_train, y_train)
        elif self.strategy == ChallengerStrategy.RECENT_HISTORICAL:
            return self._train_recent_historical(X_train, y_train)
        elif self.strategy == ChallengerStrategy.RECENCY_WEIGHTED:
            return self._train_recency_weighted(X_train, y_train, timestamps)
        else:
            log.warning(f"[CandidateTrainer] Unknown strategy {self.strategy}, falling back to RECENT_ONLY.")
            return self._train_recent_only(X_train, y_train)

    @property
    def last_train_meta(self) -> dict:
        """
        Returns per-call training metadata recorded by the last .train() call.

        Keys present depend on strategy:
          All strategies:        recent_samples, total_samples
          recent_historical:     historical_samples
          recency_weighted:      weight_halflife_days
        """
        return dict(self._last_train_meta)

    def _fit_single_estimator(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        sample_weight: Optional[np.ndarray] = None,
    ) -> Any:
        model = self.model_factory()
        if self.auto_scale_pos_weight and hasattr(model, "get_params") and hasattr(model, "set_params"):
            params = model.get_params()
            if "scale_pos_weight" in params:
                y_arr = np.asarray(y_train)
                n_pos = int(np.sum(y_arr == 1))
                n_neg = int(np.sum(y_arr == 0))
                if n_pos > 0 and n_neg > 0:
                    spw = float(np.clip(n_neg / n_pos, 1.0, 500.0))
                    model.set_params(scale_pos_weight=spw)
                    log.debug(f"[CandidateTrainer] Adaptive scale_pos_weight={spw:.2f} (n_pos={n_pos}, n_neg={n_neg})")
        if sample_weight is not None:
            try:
                model.fit(X_train, y_train, sample_weight=sample_weight)
                return model
            except TypeError:
                log.warning("[CandidateTrainer] Model does not support sample_weight. Training without weights.")
        model.fit(X_train, y_train)
        return model

    def _fit_candidate_model(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        sample_weight: Optional[np.ndarray] = None,
    ) -> Any:
        """
        Instantiate and fit candidate model, adapting scale_pos_weight from y_train
        and selecting an operating threshold on a chronological inner holdout of X_train
        (no X_val / eval leakage) so FPR stays bounded under class-imbalance shifts.
        """
        best_threshold = 0.5
        if self.calibrate_threshold and len(X_train) >= 400:
            split_idx = int(0.75 * len(X_train))
            y_arr = np.asarray(y_train)
            y_cal = y_arr[split_idx:]
            n_pos_cal = int(np.sum(y_cal == 1))
            n_neg_cal = int(np.sum(y_cal == 0))
            if n_pos_cal >= 15 and n_neg_cal >= 50:
                sw_fit = sample_weight[:split_idx] if sample_weight is not None else None
                cal_model = self._fit_single_estimator(
                    X_train.iloc[:split_idx], y_train.iloc[:split_idx], sample_weight=sw_fit
                )
                cal_probs = cal_model.predict_proba(X_train.iloc[split_idx:])[:, 1]
                # Sweep thresholds using ONLY chronological training tail
                best_f2 = -1.0
                for cand_t in np.linspace(0.05, 0.85, 33):
                    preds = (cal_probs >= cand_t).astype(int)
                    tp = int(np.sum((y_cal == 1) & (preds == 1)))
                    fp = int(np.sum((y_cal == 0) & (preds == 1)))
                    fpr = fp / n_neg_cal
                    if fpr > self.calibration_fpr_target:
                        continue
                    rec = tp / n_pos_cal
                    prec = tp / max(1, tp + fp)
                    f2 = (5 * prec * rec) / max(1e-12, 4 * prec + rec) if (prec + rec) > 0 else 0.0
                    if f2 > best_f2:
                        best_f2 = f2
                        best_threshold = float(cand_t)
                log.debug(
                    f"[CandidateTrainer] Inner train-tail threshold={best_threshold:.3f} "
                    f"(target FPR<={self.calibration_fpr_target:.3f}, best_F2={best_f2:.3f})"
                )

        model = self._fit_single_estimator(X_train, y_train, sample_weight=sample_weight)
        if abs(best_threshold - 0.5) >= 1e-3:
            return ThresholdAlignedModel(model, threshold=best_threshold)
        return model

    def _train_recent_only(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> Any:
        """Strategy A: train only on the most recent confirmed-label window."""
        model = self._fit_candidate_model(X_train, y_train)
        self._fitted_model = model
        self._is_fitted = True
        self._last_train_meta = {
            "recent_samples":     len(X_train),
            "historical_samples": 0,
            "total_samples":      len(X_train),
        }
        log.info(f"[CandidateTrainer] RECENT_ONLY complete. samples={len(X_train):,}")
        return model

    def _train_recent_historical(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> Any:
        """
        Strategy B: combine recent window with stratified sample from history.

        Protects against catastrophic forgetting. If no history is available,
        falls back to RECENT_ONLY silently.

        The historical sample is class-stratified to maintain the fraud prevalence
        seen in the history (does not use recent fraud rate for stratification).
        """
        if self._history_X is None or len(self._history_X) < 50:
            log.info(
                f"[CandidateTrainer] RECENT_HISTORICAL: no history yet, "
                f"falling back to RECENT_ONLY."
            )
            return self._train_recent_only(X_train, y_train)

        # Stratified sample from history
        n_hist = min(self.historical_sample_size, len(self._history_X))
        hist_y = self._history_y
        fraud_idx   = hist_y[hist_y == 1].index
        legit_idx   = hist_y[hist_y == 0].index
        fraud_rate  = len(fraud_idx) / len(hist_y) if len(hist_y) > 0 else 0.01
        n_fraud_h   = max(1, int(n_hist * fraud_rate))
        n_legit_h   = n_hist - n_fraud_h

        rng = np.random.default_rng(seed=42)
        sampled_fraud = (
            rng.choice(fraud_idx, size=min(n_fraud_h, len(fraud_idx)), replace=False)
            if len(fraud_idx) > 0 else []
        )
        sampled_legit = (
            rng.choice(legit_idx, size=min(n_legit_h, len(legit_idx)), replace=False)
            if len(legit_idx) > 0 else []
        )
        all_idx = list(sampled_fraud) + list(sampled_legit)

        X_hist = self._history_X.loc[all_idx]
        y_hist = self._history_y.loc[all_idx]

        # Combine: recent (fresh concept) + historical (generalization)
        X_combined = pd.concat([X_train, X_hist], ignore_index=True)
        y_combined  = pd.concat([y_train, y_hist], ignore_index=True)

        model = self._fit_candidate_model(X_combined, y_combined)
        self._fitted_model = model
        self._is_fitted = True
        self._last_train_meta = {
            "recent_samples":     len(X_train),
            "historical_samples": len(X_hist),
            "total_samples":      len(X_combined),
        }
        log.info(
            f"[CandidateTrainer] RECENT_HISTORICAL complete. "
            f"recent={len(X_train):,} | historical={len(X_hist):,} | "
            f"total={len(X_combined):,}"
        )
        return model

    def _train_recency_weighted(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        timestamps: Optional[pd.Series] = None,
    ) -> Any:
        """
        Strategy C: train on recent data with exponential decay sample weights.

        Recent samples receive full weight (1.0); older samples are discounted
        exponentially based on their age relative to the most recent sample.

        Weight formula: w_i = 2^(-age_days_i / halflife_days)

        If no timestamps provided, falls back to RECENT_ONLY with a warning.
        Models must support sample_weight in their fit() call (XGBoost does; LR does).
        """
        if timestamps is None or len(timestamps) != len(X_train):
            log.warning(
                f"[CandidateTrainer] RECENCY_WEIGHTED requires timestamps. "
                f"Falling back to RECENT_ONLY."
            )
            return self._train_recent_only(X_train, y_train)

        ts = pd.to_datetime(timestamps)
        t_max    = ts.max()
        age_days = (t_max - ts).dt.total_seconds() / 86400.0
        weights  = np.power(2.0, -age_days / self.recency_halflife_days)
        weights  = weights / weights.sum() * len(weights)  # normalize to mean=1

        model = self._fit_candidate_model(X_train, y_train, sample_weight=weights)

        self._fitted_model = model
        self._is_fitted = True
        self._last_train_meta = {
            "recent_samples":      len(X_train),
            "historical_samples":  0,
            "total_samples":       len(X_train),
            "weight_halflife_days": self.recency_halflife_days,
            "weight_min":          float(weights.min()),
            "weight_max":          float(weights.max()),
        }
        log.info(
            f"[CandidateTrainer] RECENCY_WEIGHTED complete. samples={len(X_train):,} | "
            f"halflife={self.recency_halflife_days}d | "
            f"weight_range=[{weights.min():.4f}, {weights.max():.4f}]"
        )
        return model

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Candidate not trained yet.")
        return self._fitted_model.predict_proba(X)[:, 1]


class ValidationGate:
    """
    Validates a candidate model against the current production model
    on a held-out chronological validation window.

    Gate criteria (all must pass for promotion):
    1. PR-AUC improvement over production (>= min_improvement)
    2. Recall above safety floor (>= recall_floor)
    3. FPR below ceiling (<= fpr_ceiling)
    4. Inference latency acceptable (<= latency_ceiling_ms)

    Thresholds are configurable and must be determined experimentally.
    """

    def __init__(
        self,
        prauc_improvement:    float = 0.005,
        recall_floor:         float = 0.60,
        fpr_ceiling:          float = 0.10,
        latency_ceiling_ms:   float = 50.0,
        decision_threshold:   float = 0.5,
        min_val_samples:      int   = 50,
    ):
        self.prauc_improvement  = prauc_improvement
        self.recall_floor       = recall_floor
        self.fpr_ceiling        = fpr_ceiling
        self.latency_ceiling_ms = latency_ceiling_ms
        self.decision_threshold = decision_threshold
        self.min_val_samples    = min_val_samples

    @classmethod
    def from_config(cls, cfg: dict) -> "ValidationGate":
        """
        Construct ValidationGate with thresholds loaded from config.yaml.

        Expected config section: ``adaptation.gate:`` with keys:
          prauc_improvement, recall_floor, fpr_ceiling, latency_ceiling_ms, min_val_samples

        Falls back to hardcoded defaults for any missing key.

        Args:
            cfg: Project config dict (from load_config()).
        """
        g = cfg.get("adaptation", {}).get("gate", {})
        return cls(
            prauc_improvement  = g.get("prauc_improvement",  0.005),
            recall_floor       = g.get("recall_floor",       0.60),
            fpr_ceiling        = g.get("fpr_ceiling",        0.10),
            latency_ceiling_ms = g.get("latency_ceiling_ms", 50.0),
            min_val_samples    = g.get("min_val_samples",    50),
        )

    def evaluate(
        self,
        candidate_model:   Any,
        production_model:  Any,
        X_val:             pd.DataFrame,
        y_val:             pd.Series,
        candidate_version: int,
        production_version: int,
    ) -> ValidationResult:
        """
        Run the validation gate comparison.

        Args:
            candidate_model:   Fitted candidate model with predict_proba().
            production_model:  Current production model with predict_proba().
            X_val:             Validation feature matrix (held-out, chronological).
            y_val:             Validation labels (confirmed fraud labels).
            candidate_version: Registry version number of candidate.
            production_version: Registry version number of production.

        Returns:
            ValidationResult with gate_passed=True/False and full breakdown.
        """
        import time

        # Gate criterion 5: Minimum validation sample guard
        # Prevents false positives from statistical noise on tiny windows.
        if len(X_val) < self.min_val_samples:
            log.warning(
                f"[ValidationGate] Insufficient validation samples: "
                f"{len(X_val)} < min_val_samples={self.min_val_samples}. "
                f"Rejecting candidate v{candidate_version} for safety."
            )
            return ValidationResult(
                candidate_version  = candidate_version,
                production_version = production_version,
                gate_passed        = False,
                rejection_reason   = (
                    f"Insufficient validation samples: {len(X_val)} < {self.min_val_samples}"
                ),
                candidate_pr_auc   = 0.0,
                candidate_recall   = 0.0,
                candidate_precision = 0.0,
                candidate_fpr      = 1.0,
                candidate_latency_ms = 0.0,
                production_pr_auc  = 0.0,
                production_recall  = 0.0,
                prauc_improved     = False,
                recall_above_floor = False,
                fpr_acceptable     = False,
                latency_acceptable = False,
            )

        if len(X_val) < 10:
            log.warning(f"[ValidationGate] Very small validation window: {len(X_val)} samples")

        # --- Evaluate candidate ---
        t0      = time.time()
        cand_proba = candidate_model.predict_proba(X_val)[:, 1]
        latency = (time.time() - t0) / len(X_val) * 1000  # ms per prediction

        cand_preds = (cand_proba >= self.decision_threshold).astype(int)
        cand_metrics = evaluate_predictions(y_val, cand_preds, cand_proba)

        # --- Evaluate production on same window ---
        prod_proba = production_model.predict_proba(X_val)[:, 1]
        prod_preds = (prod_proba >= self.decision_threshold).astype(int)
        prod_metrics = evaluate_predictions(y_val, prod_preds, prod_proba)

        # --- Gate checks ---
        prauc_improved    = (cand_metrics["pr_auc"] - prod_metrics["pr_auc"]) >= self.prauc_improvement
        recall_above      = cand_metrics["recall"] >= self.recall_floor
        fpr_acceptable    = cand_metrics["fpr"] <= self.fpr_ceiling
        latency_ok        = latency <= self.latency_ceiling_ms

        gate_passed = prauc_improved and recall_above and fpr_acceptable and latency_ok

        # Build rejection reason
        reasons = []
        if not prauc_improved:
            reasons.append(
                f"PR-AUC improvement insufficient "
                f"({cand_metrics['pr_auc']:.4f} vs {prod_metrics['pr_auc']:.4f}, "
                f"required +{self.prauc_improvement:.4f})"
            )
        if not recall_above:
            reasons.append(f"Recall below floor ({cand_metrics['recall']:.4f} < {self.recall_floor})")
        if not fpr_acceptable:
            reasons.append(f"FPR above ceiling ({cand_metrics['fpr']:.4f} > {self.fpr_ceiling})")
        if not latency_ok:
            reasons.append(f"Latency too high ({latency:.1f}ms > {self.latency_ceiling_ms}ms)")

        rejection_reason = "; ".join(reasons) if reasons else ""

        result = ValidationResult(
            candidate_version    = candidate_version,
            production_version   = production_version,
            gate_passed          = gate_passed,
            rejection_reason     = rejection_reason,
            candidate_pr_auc     = cand_metrics["pr_auc"],
            candidate_recall     = cand_metrics["recall"],
            candidate_precision  = cand_metrics["precision"],
            candidate_fpr        = cand_metrics["fpr"],
            candidate_latency_ms = latency,
            production_pr_auc    = prod_metrics["pr_auc"],
            production_recall    = prod_metrics["recall"],
            prauc_improved       = prauc_improved,
            recall_above_floor   = recall_above,
            fpr_acceptable       = fpr_acceptable,
            latency_acceptable   = latency_ok,
        )

        status = "✅ PASSED" if gate_passed else "❌ REJECTED"
        log.info(
            f"[ValidationGate] {status} | "
            f"Candidate v{candidate_version} vs Production v{production_version} | "
            f"PR-AUC: {cand_metrics['pr_auc']:.4f} vs {prod_metrics['pr_auc']:.4f} | "
            f"Recall: {cand_metrics['recall']:.4f} | "
            f"FPR: {cand_metrics['fpr']:.4f} | "
            f"Latency: {latency:.1f}ms"
        )

        if not gate_passed:
            log.info(f"[ValidationGate] Rejection reason: {rejection_reason}")
            log.info(
                f"[ValidationGate] NOTE: This is a REJECTION (candidate never deployed). "
                f"Production v{production_version} continues unchanged."
            )

        return result
