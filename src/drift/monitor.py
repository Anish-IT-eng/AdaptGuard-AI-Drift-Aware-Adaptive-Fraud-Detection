"""
AdaptGuard AI — Unified Drift Orchestrator (3-Channel Architecture)

Implements the full pipeline from the architecture diagram:

  DATA → VALIDATION → STREAM REPLAYER → ONLINE STATE → LEAK-FREE FEATURES
       → XGBOOST CHAMPION → PROBABILITY + THRESHOLD
       ↓
  ┌──────────────────┬──────────────────┬───────────────────┐
  │ DATA DRIFT       │ PREDICTION DRIFT │ PERFORMANCE DRIFT │
  │ PSI / KS / MMD   │ Score Dist Mon.  │ ADWIN / PH        │
  │ (label-free)     │ (label-free)     │ (label-required)  │
  └──────────────────┴──────────────────┘───────────────────┘
                          ↓
                    DRIFT FUSION
                          ↓
                  PERSISTENCE CHECK
                          ↓
                       SEVERITY
                          ↓
               ADAPTATION POLICY → SHOULD ADAPT?

The orchestrator exposes a clean step() interface so the controller
never has to manage the three monitors individually.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from src.utils.logger import get_logger
from src.utils.config import load_config
from src.drift.data_monitor import DataDriftMonitor, DataDriftResult
from src.drift.perf_monitor import PerformanceDriftMonitor, PerfDriftResult
from src.drift.prediction_monitor import PredictionDriftMonitor, PredictionDriftResult
from src.drift.persistence import PersistenceChecker, PersistenceState
from src.drift.severity import SeverityEstimator, SeverityAssessment, SeverityLevel

log = get_logger("drift.monitor")


@dataclass
class DriftStep:
    """
    Result from one orchestrator step.
    Aggregates all three channels + persistence + severity into one snapshot.
    """
    timestamp:              pd.Timestamp

    # Channel results
    data_result:            Optional[DataDriftResult]        = None
    pred_result:            Optional[PredictionDriftResult]  = None
    perf_result:            Optional[PerfDriftResult]        = None

    # Persistence
    persistence:            Optional[PersistenceState]       = None

    # Final fused assessment
    assessment:             Optional[SeverityAssessment]     = None

    # Convenience flags
    data_drift_detected:    bool  = False   # Channel 1
    pred_drift_detected:    bool  = False   # Channel 2
    perf_drift_detected:    bool  = False   # Channel 3
    any_drift_detected:     bool  = False   # Any channel
    any_persistent:         bool  = False   # Any persistent signal
    severity_level:         str   = "NONE"
    severity_score:         float = 0.0


class DriftOrchestrator:
    """
    Single entry point for all drift monitoring in AdaptGuard AI.

    THREE CHANNELS (as per updated architecture):
      1. Data Drift   — PSI/KS/MMD on feature distributions (label-free)
      2. Prediction Drift — Score distribution monitor (label-free)
      3. Performance Drift — ADWIN/PH on confirmed error stream (label-required)

    All three feed through a Persistence Checker and then a unified
    Severity Estimator that performs drift fusion.

    Usage pattern inside the streaming loop:

        # 1. On every new prediction (label-free, immediate):
        orchestrator.update_prediction_score(prob_score)

        # 2. Periodically per batch of transactions (label-free):
        step = orchestrator.update_data(current_batch_df, timestamp)

        # 3. When a confirmed label arrives from delayed-label buffer:
        step = orchestrator.update_performance(y_true, y_pred, timestamp)

        # 4. Query current severity at any time:
        assessment = orchestrator.current_assessment
        if orchestrator.should_adapt:
            ...
    """

    def __init__(
        self,
        feature_cols:    list[str],
        reference_df:    pd.DataFrame,
        cfg:             Optional[dict] = None,
    ):
        """
        Args:
            feature_cols:  Feature columns monitored for data drift.
            reference_df:  Training-window DataFrame used to set reference distributions.
            cfg:           Config dict (loads default if None).
        """
        self.cfg          = cfg or load_config()
        self.feature_cols = feature_cols

        drift_cfg = self.cfg.get("drift", {})
        exclude_cols: set[str] = set()
        if drift_cfg.get("exclude_calendar_features", True):
            exclude_cols.update(drift_cfg.get("calendar_features", ["TX_DAY", "TX_MONTH", "TX_DAY_OF_YEAR"]))
        if drift_cfg.get("exclude_warmup_horizon_features", True):
            exclude_cols.update(drift_cfg.get("warmup_horizon_features", [
                "TERMINAL_NB_TX_1day",
                "TERMINAL_NB_TX_7day",
                "TERMINAL_NB_TX_30day",
                "CUSTOMER_NB_TX_30day",
                "CUSTOMER_SUM_AMOUNT_30day",
            ]))
        filtered = [c for c in feature_cols if c not in exclude_cols]
        self.monitored_feature_cols = filtered if filtered else list(feature_cols)

        # Slice reference_df to trailing reference_window_days when large enough so 30d features are warmed up
        ref_df_use = reference_df
        ref_win_days = int(drift_cfg.get("reference_window_days", 0) or 0)
        if ref_win_days > 0 and "TX_DATETIME" in reference_df.columns and len(reference_df) >= 2000:
            tx_ts = pd.to_datetime(reference_df["TX_DATETIME"])
            cutoff_ts = tx_ts.max() - pd.Timedelta(days=ref_win_days)
            sliced = reference_df[tx_ts >= cutoff_ts]
            if len(sliced) >= 1000:
                ref_df_use = sliced

        # ── Sub-monitors ─────────────────────────────────────────────────
        self.data_monitor = DataDriftMonitor(cfg=self.cfg)
        self.pred_monitor = PredictionDriftMonitor.from_config(self.cfg)  # Channel 2 (config-driven)
        self.perf_monitor = PerformanceDriftMonitor(cfg=self.cfg)

        # ── Persistence checker (sits between fusion and severity) ───────
        self.persistence  = PersistenceChecker.from_config(self.cfg)

        # ── Severity estimator (fuses all 3 channels) ────────────────────
        self.severity_est = SeverityEstimator.from_config(self.cfg)

        # Initialize data monitor reference distributions
        self.data_monitor.initialize(ref_df_use, self.monitored_feature_cols)
        log.info(
            f"DriftOrchestrator initialized | "
            f"features={len(self.monitored_feature_cols)}/{len(feature_cols)} monitored | "
            f"reference_rows={len(ref_df_use):,} | "
            f"channels=3 (data, prediction, performance)"
        )

        # ── State ─────────────────────────────────────────────────────────
        self._last_data_result:    Optional[DataDriftResult]       = None
        self._last_pred_result:    Optional[PredictionDriftResult] = None
        self._last_perf_result:    Optional[PerfDriftResult]       = None
        self._last_persistence:    Optional[PersistenceState]      = None
        self._last_assessment:     Optional[SeverityAssessment]    = None
        self.step_history: list[DriftStep] = []

    # ==================================================================
    # CHANNEL 2 — Prediction Drift (call on EVERY prediction, label-free)
    # ==================================================================

    def update_prediction_score(self, prob_score: float) -> None:
        """
        Feed a single model prediction probability score into channel 2.

        Call this IMMEDIATELY after the model produces a score,
        before any label is known. Label-free — fires instantly.

        Args:
            prob_score: Model output probability in [0.0, 1.0].
        """
        self.pred_monitor.update(prob_score)

    # ==================================================================
    # CHANNEL 1 — Data Drift (call per batch, label-free)
    # ==================================================================

    def update_data(
        self,
        current_df: pd.DataFrame,
        timestamp:  pd.Timestamp,
        run_mmd:    bool = False,
    ) -> DriftStep:
        """
        Run one data-drift monitoring cycle (label-free, Channel 1).

        Also runs a prediction drift analysis snapshot (Channel 2)
        and performs persistence + severity fusion.

        Args:
            current_df: Current window of transactions (feature columns required).
            timestamp:  Logical timestamp for this batch.
            run_mmd:    Whether to run the more expensive MMD test.

        Returns:
            DriftStep with all three channels, persistence, and severity.
        """
        # Channel 1: Data drift
        data_result = self.data_monitor.monitor(
            current_df=current_df,
            timestamp=timestamp,
            run_mmd=run_mmd,
        )
        self._last_data_result = data_result

        # Channel 2: Prediction drift snapshot (uses scores buffered since last call)
        pred_result = self.pred_monitor.analyze()
        self._last_pred_result = pred_result

        return self._fuse_and_assess(timestamp, log_label_free=True)

    # ==================================================================
    # CHANNEL 3 — Performance Drift (call per confirmed label)
    # ==================================================================

    def update_performance(
        self,
        y_true:    int,
        y_pred:    int,
        timestamp: pd.Timestamp,
    ) -> DriftStep:
        """
        Update the performance drift monitor with one confirmed label (Channel 3).

        Call this ONLY when a confirmed label arrives from the delayed-label buffer.
        Requires: y_true = confirmed ground-truth label after delay period.

        Args:
            y_true:    Confirmed fraud label (0 or 1).
            y_pred:    The prediction made at transaction time.
            timestamp: Logical timestamp of the confirmed label release.

        Returns:
            DriftStep with all channels, persistence, and updated severity.
        """
        perf_result = self.perf_monitor.update(y_true, y_pred)
        self._last_perf_result = perf_result

        return self._fuse_and_assess(timestamp, log_label_free=False)

    # ==================================================================
    # Internal: Drift Fusion → Persistence → Severity
    # ==================================================================

    def _fuse_and_assess(
        self,
        timestamp: pd.Timestamp,
        log_label_free: bool = True,
    ) -> DriftStep:
        """
        Run the drift fusion pipeline:
          1. Extract raw signals from each channel
          2. Feed through persistence checker
          3. Fuse into severity assessment
          4. Build and store DriftStep
        """
        data_result = self._last_data_result
        pred_result = self._last_pred_result
        perf_result = self._last_perf_result

        # Raw signals per channel
        data_signal = data_result.drift_detected       if data_result else False
        pred_signal = pred_result.drift_detected       if pred_result else False
        perf_signal = perf_result.detection_event      if perf_result else False

        # ── Persistence check ──────────────────────────────────────────
        persistence = self.persistence.update(
            data_signal        = data_signal,
            prediction_signal  = pred_signal,
            performance_signal = perf_signal,
        )
        self._last_persistence = persistence

        # ── Severity fusion (3-channel) ────────────────────────────────
        assessment = self.severity_est.assess(
            data_result  = data_result,
            perf_result  = perf_result,
            pred_result  = pred_result,
            persistence  = persistence,
        )
        self._last_assessment = assessment

        # ── Build step ────────────────────────────────────────────────
        step = DriftStep(
            timestamp           = timestamp,
            data_result         = data_result,
            pred_result         = pred_result,
            perf_result         = perf_result,
            persistence         = persistence,
            assessment          = assessment,
            data_drift_detected = data_signal,
            pred_drift_detected = pred_signal,
            perf_drift_detected = perf_signal,
            any_drift_detected  = data_signal or pred_signal or perf_signal,
            any_persistent      = persistence.any_persistent,
            severity_level      = str(assessment.level),
            severity_score      = assessment.score,
        )
        self.step_history.append(step)

        # Logging (avoid repeating label-free batch logs on every confirmed label)
        if perf_signal:
            log.warning(
                f"[Orchestrator] PERF DRIFT | "
                f"Detector={perf_result.detector_fired} | "
                f"ErrorRate={perf_result.current_error_rate:.4f} | "
                f"Persistent={persistence.performance_persistent} | "
                f"Severity={assessment.level} ({assessment.score:.3f})"
            )
        if log_label_free and data_signal:
            log.info(
                f"[Orchestrator] DATA DRIFT | "
                f"Persistent={persistence.data_persistent} | "
                f"Severity={assessment.level} ({assessment.score:.3f}) | "
                f"{data_result.summary}"
            )
        if log_label_free and pred_signal:
            log.info(
                f"[Orchestrator] PREDICTION DRIFT | "
                f"Persistent={persistence.prediction_persistent} | "
                f"{pred_result.summary}"
            )

        return step

    # ==================================================================
    # Convenience accessors
    # ==================================================================

    @property
    def current_assessment(self) -> Optional[SeverityAssessment]:
        """Most recent severity assessment (None if no steps yet)."""
        return self._last_assessment

    @property
    def current_severity_level(self) -> SeverityLevel:
        """Current severity level enum value."""
        if self._last_assessment:
            return self._last_assessment.level
        return SeverityLevel.NONE

    @property
    def should_adapt(self) -> bool:
        """
        True if current severity meets the minimum threshold AND
        at least one channel has a persistent signal.
        Reads threshold from config: adaptation.min_severity_to_adapt
        """
        if self._last_assessment is None:
            return False
        # Must be persistent (not just any transient signal)
        if self._last_persistence and not self._last_persistence.any_persistent:
            return False
        min_sev_str = self.cfg["adaptation"].get("min_severity_to_adapt", "MEDIUM")
        min_level   = SeverityLevel[min_sev_str]
        return self._last_assessment.level >= min_level

    def reset_after_adaptation(self) -> None:
        """
        Full reset of volatile state after a successful adaptation.
        - Performance detectors reset (ADWIN/PH get fresh start)
        - Persistence histories reset (same signals won't re-trigger immediately)
        - Prediction monitor reference updated to new model's scoring behaviour
        - Cached channel/severity snapshots cleared so stale pre-adaptation
          signals are not re-ingested on the next confirmed label
        - Data monitor reference kept (it tracks the environment, not the model)
        """
        self.perf_monitor.reset_detectors()
        self.persistence.reset_all()
        self.pred_monitor.reset_reference()
        self._last_data_result = None
        self._last_pred_result = None
        self._last_perf_result = None
        self._last_assessment  = None
        log.info(
            "[Orchestrator] Full reset after adaptation: "
            "perf detectors, persistence histories, prediction reference."
        )

    def reset_after_rejection(self) -> None:
        """
        Reset change-point accumulators and stale persistence/channel snapshots
        after a rejected or skipped adaptation attempt, while preserving the
        production model's prediction baseline (`pred_monitor`) and data reference.
        Prevents Page-Hinkley / ADWIN from remaining latched above threshold and
        re-training on every single consecutive confirmed label.
        """
        self.perf_monitor.reset_detectors()
        self.persistence.reset_all()
        self._last_data_result = None
        self._last_pred_result = None
        self._last_perf_result = None
        self._last_assessment  = None

    def reset_detectors(self) -> None:
        """
        Backward-compatible alias for reset_after_adaptation().
        """
        self.reset_after_adaptation()

    def get_status_dict(self) -> dict:
        """Return a serializable status snapshot for API/dashboard consumption."""
        a  = self._last_assessment
        d  = self._last_data_result
        p  = self._last_perf_result
        pr = self._last_pred_result
        pe = self._last_persistence
        return {
            # Severity
            "severity_level":            str(a.level)              if a  else "NONE",
            "severity_score":            a.score                   if a  else 0.0,
            # Channel 3 — performance (label-required)
            "adwin_signal":              a.adwin_signal            if a  else False,
            "ph_signal":                 a.ph_signal               if a  else False,
            "current_error_rate":        p.current_error_rate      if p  else 0.0,
            "error_trend":               a.error_trend             if a  else 0.0,
            "n_perf_samples":            p.n_samples_processed     if p  else 0,
            "perf_drift_detected":       p.detection_event         if p  else False,
            # Channel 1 — data drift (label-free)
            "max_psi":                   a.max_psi                 if a  else 0.0,
            "data_drift_detected":       d.drift_detected          if d  else False,
            "n_data_monitor_cycles":     len(self.data_monitor.history),
            # Channel 2 — prediction drift (label-free)
            "pred_drift_detected":       pr.drift_detected         if pr else False,
            "pred_mean_shift":           pr.mean_shift             if pr else 0.0,
            "pred_entropy_delta":        pr.entropy_delta          if pr else 0.0,
            "pred_low_conf_frac":        pr.low_confidence_frac    if pr else 0.0,
            "pred_scores_seen":          self.pred_monitor.n_scores_seen,
            # Persistence
            "persistence_any":           pe.any_persistent         if pe else False,
            "persistence_all":           pe.all_persistent         if pe else False,
            "persistence_data_frac":     pe.data_active_frac       if pe else 0.0,
            "persistence_pred_frac":     pe.prediction_active_frac if pe else 0.0,
            "persistence_perf_frac":     pe.performance_active_frac if pe else 0.0,
        }

    def summary(self) -> str:
        """Human-readable summary of the current drift state."""
        s = self.get_status_dict()
        return (
            f"Severity={s['severity_level']} ({s['severity_score']:.3f}) | "
            f"[Ch1-Data] PSI={s['max_psi']:.4f} drift={s['data_drift_detected']} | "
            f"[Ch2-Pred] shift={s['pred_mean_shift']:.4f} drift={s['pred_drift_detected']} | "
            f"[Ch3-Perf] ADWIN={s['adwin_signal']} PH={s['ph_signal']} "
            f"err={s['current_error_rate']:.4f} | "
            f"Persistent={s['persistence_any']}"
        )
