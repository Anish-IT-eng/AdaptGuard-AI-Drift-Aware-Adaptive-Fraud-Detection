"""
AdaptGuard AI — Adaptive Controller (3-Channel Architecture)
The core research component of the project.

Coordinates the full pipeline:
  DATA → VALIDATION → STREAM REPLAYER → ONLINE STATE → LEAK-FREE FEATURES
       → XGBOOST CHAMPION → PROBABILITY + THRESHOLD
       ↓
  ┌──────────────────┬──────────────────┬───────────────────┐
  │ CH1 DATA DRIFT   │ CH2 PRED DRIFT   │ CH3 PERF DRIFT    │
  │ PSI / KS / MMD   │ Score Dist Mon.  │ ADWIN / PH        │
  │ (label-free)     │ (label-free)     │ (label-required)  │
  └──────────────────┴──────────────────┘───────────────────┘
            ↓                DRIFT FUSION
            ↓              PERSISTENCE CHECK
            ↓                  SEVERITY
            ↓          ADAPTATION POLICY → SHOULD ADAPT?
            ↓                    ↓
      MONITOR               TRAIN CHALLENGER
            ↓              TEMPORAL VALIDATION
      DEGRADATION?          SAFETY + METRICS
            ↓                  /       \
         ROLLBACK           REJECT    PROMOTE
                                    MLflow Registry

Key distinction from baselines:
- Static XGBoost:       Never updates
- Periodic Retraining:  Updates on calendar schedule regardless of drift
- Always-Online:        Updates on every confirmed label regardless of drift
- AdaptGuard AI:        Updates ONLY when persistent drift evidence warrants it,
                        validates before promoting, monitors after, rolls back if needed
"""

import time
from collections import deque
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Optional, Any, Callable

from src.utils.logger import get_logger
from src.utils.config import load_config
from src.drift.monitor import DriftOrchestrator, DriftStep
from src.drift.data_monitor import DataDriftResult
from src.drift.severity import SeverityLevel, SeverityAssessment
from src.adaptation.delayed_labels import DelayedLabelBuffer, PendingLabel
from src.adaptation.candidate import CandidateTrainer, ValidationGate, ValidationResult
from src.adaptation.lifecycle import (
    LifecycleEventLog, LifecycleState, DecisionTrace, AdaptationCostTracker
)
from src.models.registry import ModelRegistry
from src.evaluation.metrics import evaluate_predictions, RollingMetrics
from src.evaluation.timeline import TimelineTracker

log = get_logger("adaptation.controller")


@dataclass
class AdaptationEvent:
    """Records one adaptation cycle."""
    timestamp:        str
    severity_level:   str
    severity_score:   float
    action:           str           # "adapted", "rejected", "monitoring", "rollback"
    production_v:     int
    candidate_v:      Optional[int] = None
    validation_result: Optional[str] = None


class AdaptiveController:
    """
    AdaptGuard AI Core Adaptive Controller (3-Channel Architecture).

    Orchestrates the full adaptation lifecycle:
    1. Feed every prediction score into Channel 2 (prediction drift, label-free)
    2. Receive confirmed labels from the delayed-label buffer
    3. Update Channel 3 — performance drift monitor (ADWIN/PH, label-required)
    4. Periodically run Channel 1 — data drift (PSI/KS/MMD, label-free)
    5. All channels flow through Persistence Check → Severity Fusion
    6. If severity >= threshold AND signal persistent: train challenger
    7. Run validation gate (Champion-Challenger temporal validation)
    8. Promote if gate passes, reject otherwise (both tracked in MLflow)
    9. Monitor post-deployment performance
    10. Rollback if post-deployment degradation detected
    """

    def __init__(
        self,
        production_model:     Any,
        model_factory:        Callable,
        registry:             ModelRegistry,
        feature_cols:         list[str],
        reference_df:         pd.DataFrame,
        cfg:                  Optional[dict] = None,
        label_delay_days:     int = 3,
        ablation_flags:       Optional[dict] = None,
    ):
        """
        Args:
            production_model:  Initial production model.
            model_factory:     Callable that returns a new unfitted model.
            registry:          ModelRegistry instance.
            feature_cols:      Feature column names.
            reference_df:      Initial training data (for drift reference).
            cfg:               Config dict (loads default if None).
            label_delay_days:  Label delay for delayed-label buffer.
            ablation_flags:    Dict controlling which components are active.
                               Keys: use_drift_detection, use_severity,
                                     use_delayed_labels, use_validation_gate,
                                     use_rollback, use_persistence_check
                               All default True for full AdaptGuard AI.
        """
        self.cfg           = cfg or load_config()
        self.feature_cols  = feature_cols
        self.registry      = registry
        self.model_factory = model_factory

        # Ablation flags (all True = full AdaptGuard AI)
        self.flags = {
            "use_drift_detection":   True,
            "use_severity":          True,
            "use_delayed_labels":    True,
            "use_validation_gate":   True,
            "use_rollback":          True,
            "use_persistence_check": True,   # new — ablation A6
        }
        if ablation_flags:
            self.flags.update(ablation_flags)

        # ── Unified 3-channel drift orchestrator ─────────────────────────
        # Replaces the old separate data_monitor + perf_monitor pattern.
        # Channels: [1] Data (PSI/KS/MMD) | [2] Prediction | [3] Perf (ADWIN/PH)
        self.orchestrator = DriftOrchestrator(
            feature_cols = feature_cols,
            reference_df = reference_df,
            cfg          = self.cfg,
        )

        # ── Delayed-label buffer ─────────────────────────────────────────
        self.label_buffer = DelayedLabelBuffer(
            delay_days=label_delay_days if self.flags["use_delayed_labels"] else 0
        )

        # ── Validation gate + candidate trainer ─────────────────────────
        adapt_cfg = self.cfg["adaptation"]
        self.validation_gate = ValidationGate(
            prauc_improvement  = adapt_cfg["gate"]["prauc_improvement"],
            recall_floor       = adapt_cfg["gate"]["recall_floor"],
            fpr_ceiling        = adapt_cfg["gate"]["fpr_ceiling"],
            latency_ceiling_ms = adapt_cfg["gate"]["latency_ceiling_ms"],
        )
        self.candidate_trainer = CandidateTrainer.from_config(model_factory, self.cfg)

        # ── Thresholds ───────────────────────────────────────────────────
        min_sev_str = adapt_cfg.get("min_severity_to_adapt", "MEDIUM")
        self.min_severity_to_adapt  = SeverityLevel[min_sev_str]
        self.candidate_window_days  = adapt_cfg["candidate_window_days"]
        self.validation_window_days = adapt_cfg["validation_window_days"]

        # ── State ────────────────────────────────────────────────────────
        self._confirmed_buffer: deque[PendingLabel] = deque()
        self._last_assessment:  Optional[SeverityAssessment] = None
        self._last_drift_step:  Optional[DriftStep]          = None
        self._rolling = RollingMetrics(window_size=1000)

        self.adaptation_events: list[AdaptationEvent] = []
        self.adaptation_count   = 0
        self.rejection_count    = 0

        # ── Lifecycle audit log + cost tracker (Phase B upgrade) ─────────
        self.lifecycle_log  = LifecycleEventLog()
        self.cost_tracker   = AdaptationCostTracker()

        # ── Phase D: Detection & Recovery Timeline tracker ────────────────
        # TimelineTracker records the structured end-to-end event timeline:
        # onset → detection → persistence → decision → training →
        # validation → promotion/rejection → recovery
        #
        # Events are keyed by event_id (set by the experiment framework
        # via set_timeline_event_id). When event_id is None (default),
        # timeline emission is silently skipped — no leakage risk.
        #
        # IMPORTANT: The controller does NOT know the drift onset_day.
        # onset_day is set by the experiment framework (which injected the drift).
        # The controller only records what it observes (detection onwards).
        self.timeline_tracker:    TimelineTracker   = TimelineTracker()
        self._active_timeline_id: Optional[str]     = None   # current event_id
        self._timeline_sim_day:   Optional[int]     = None   # current simulation day

        # Wire the registry so its transitions emit structured lifecycle events.
        # Using a lambda avoids a circular reference and keeps registry standalone.
        self.registry.set_lifecycle_callback(
            lambda state, model_version=None, candidate_version=None, reason="", metadata=None:
                self.lifecycle_log.log_event(
                    state             = state,
                    model_version     = model_version,
                    candidate_version = candidate_version,
                    reason            = reason or "",
                    metadata          = metadata,
                )
        )

        # Post-deployment monitoring
        self._post_deploy_buffer: list = []
        self._post_deploy_active = False
        self._post_deploy_start_time: Optional[pd.Timestamp] = None
        self._current_stream_time: Optional[pd.Timestamp] = None

        log.info(
            f"AdaptiveController initialized | "
            f"flags={self.flags} | "
            f"min_severity={self.min_severity_to_adapt} | "
            f"delay={label_delay_days}d | "
            f"channels=3 (data, prediction, performance)"
        )

    # ------------------------------------------------------------------
    # Main streaming entry point
    # ------------------------------------------------------------------

    def process_transaction(
        self,
        row:       pd.Series,
        timestamp: pd.Timestamp,
    ) -> tuple[int, float]:
        """
        Process a single transaction through the 3-channel adaptive system.

        Steps:
        1. Predict with current production model (before label known)
        2. Feed prediction score → Channel 2 (prediction drift, label-free)
        3. Store prediction in delayed-label buffer
        4. Release any confirmed labels from buffer
        5. Process confirmed labels → Channel 3 (perf drift) + adaptation check
        6. Data drift (Channel 1) is handled separately via monitor_data_drift()

        Returns:
            (binary_prediction, fraud_probability)
        """
        self._current_stream_time = timestamp

        # --- Get current production model ---
        try:
            prod_model, _ = self.registry.get_production_model()
        except RuntimeError:
            raise RuntimeError("No production model in registry.")

        # --- Predict ---
        X_row = pd.DataFrame([row[self.feature_cols]])
        proba = prod_model.predict_proba(X_row)[:, 1]
        prob  = float(proba[0])
        pred  = int(prob >= 0.5)

        # --- Channel 2: Feed score into prediction drift monitor (label-free) ---
        if self.flags["use_drift_detection"]:
            self.orchestrator.update_prediction_score(prob)

        # --- Store in label buffer ---
        self.label_buffer.store(
            transaction_id = int(row.get("TRANSACTION_ID", 0)),
            tx_datetime    = timestamp,
            y_true         = int(row["TX_FRAUD"]),
            y_pred         = pred,
            y_prob         = prob,
            features       = row[self.feature_cols],
        )

        # --- Release confirmed labels → Channel 3 ---
        confirmed = self.label_buffer.release(current_time=timestamp)
        for pending in confirmed:
            self._process_confirmed_label(pending, prod_model)

        return pred, prob

    def process_precomputed_transaction(
        self,
        feat_vals:  np.ndarray,
        tx_id:      int,
        y_true:     int,
        timestamp:  pd.Timestamp,
        prod_model: Any,
        pred:       int,
        prob:       float,
    ) -> tuple[int, float]:
        """
        Fast streaming entry point when predictions were produced in a
        valid frozen-model batch (zero future leakage, identical to row-by-row).
        """
        self._current_stream_time = timestamp

        if self.flags["use_drift_detection"]:
            self.orchestrator.update_prediction_score(prob)

        self.label_buffer.store(
            transaction_id = tx_id,
            tx_datetime    = timestamp,
            y_true         = y_true,
            y_pred         = pred,
            y_prob         = prob,
            features       = feat_vals,
        )

        confirmed = self.label_buffer.release(current_time=timestamp)
        for pending in confirmed:
            self._process_confirmed_label(pending, prod_model)

        return pred, prob

    def _process_confirmed_label(
        self,
        pending:    PendingLabel,
        prod_model: Any,
    ) -> None:
        """
        Handle one confirmed label from the delayed-label buffer.

        1. Append to confirmed buffer for candidate training
        2. Update rolling metrics
        3. Channel 3: Update performance drift monitor (ADWIN/PH) via orchestrator
        4. Persistence check + severity fusion (inside orchestrator)
        5. Trigger adaptation check if severity threshold met + signal persistent
        6. Update post-deployment monitor if active
        """
        # Store for candidate training
        self._confirmed_buffer.append(pending)

        # O(1) amortized sliding-window prune (deque is chronologically ordered)
        cutoff = pending.tx_datetime - timedelta(days=self.candidate_window_days * 2)
        buf = self._confirmed_buffer
        while buf and buf[0].tx_datetime < cutoff:
            buf.popleft()

        # Update rolling metrics
        self._rolling.update(pending.y_true, pending.y_pred, pending.y_prob)

        if not self.flags["use_drift_detection"]:
            return

        # Channel 3: Update performance monitor (requires confirmed label)
        # This internally runs persistence check + fuses all 3 channels → severity
        drift_step = self.orchestrator.update_performance(
            y_true    = pending.y_true,
            y_pred    = pending.y_pred,
            timestamp = pending.tx_datetime,
        )
        self._last_drift_step = drift_step
        assessment = drift_step.assessment
        self._last_assessment = assessment

        # Determine whether to adapt
        if not self.flags["use_severity"]:
            # Ablation A2: skip severity — adapt on raw ADWIN signal only
            should_adapt = drift_step.perf_drift_detected
        elif not self.flags["use_persistence_check"]:
            # Ablation A6: skip persistence — adapt on severity alone
            should_adapt = assessment.level >= self.min_severity_to_adapt
        else:
            # Full AdaptGuard AI: severity threshold + persistent signal required
            should_adapt = (
                assessment.level >= self.min_severity_to_adapt
                and drift_step.any_persistent
            )

        # Post-deployment monitoring
        if self._post_deploy_active:
            self._monitor_post_deployment(pending, assessment)

        # Trigger adaptation
        if should_adapt:
            self._run_adaptation_cycle(pending.tx_datetime, assessment)

    def monitor_data_drift(
        self,
        current_df: pd.DataFrame,
        timestamp:  pd.Timestamp,
        run_mmd:    bool = False,
    ) -> Optional[DriftStep]:
        """
        Run Channel 1 (data drift) + Channel 2 (prediction drift snapshot)
        on a current batch of transactions.

        Called periodically during streaming — e.g., once per day or per N transactions.
        Label-free — no confirmed labels required.

        Returns:
            DriftStep with data + prediction results, persistence, and updated severity.
            None if drift detection is disabled via ablation flag.
        """
        if not self.flags["use_drift_detection"]:
            return None

        drift_step = self.orchestrator.update_data(
            current_df = current_df,
            timestamp  = timestamp,
            run_mmd    = run_mmd,
        )
        self._last_drift_step = drift_step
        self._last_assessment = drift_step.assessment
        return drift_step

    # ------------------------------------------------------------------
    # Timeline integration (Phase D)
    # ------------------------------------------------------------------

    def set_timeline_event(
        self,
        event_id:   str,
        drift_type: str,
        onset_day:  Optional[int] = None,
        onset_time: Optional[str] = None,
        description: str = "",
        recovery_tolerance: float = 0.02,
    ) -> None:
        """
        Register a new drift event for timeline tracking.

        Call this from the EXPERIMENT FRAMEWORK (e.g. run_experiments.py)
        AFTER drift has been injected, before the evaluation stream begins.

        IMPORTANT:
        - onset_day is the experiment-known injection day (ground truth).
        - Do NOT supply onset_day if drift was not explicitly injected.
        - The controller must NEVER use onset_day in its own decision logic
          (that would be future-label leakage).
        """
        self._active_timeline_id = event_id
        self.timeline_tracker.start_event(
            event_id           = event_id,
            drift_type         = drift_type,
            onset_day          = onset_day,
            onset_time         = onset_time,
            description        = description,
            recovery_tolerance = recovery_tolerance,
        )

    def set_simulation_day(self, day: int) -> None:
        """Update the current simulation day counter (set by the experiment loop)."""
        self._timeline_sim_day = day

    def get_timeline_tracker(self) -> TimelineTracker:
        """Return the timeline tracker for post-hoc analysis."""
        return self.timeline_tracker

    def _emit_detection_to_timeline(
        self,
        drift_step,
        assessment: SeverityAssessment,
    ) -> None:
        """Emit a detection event to the timeline tracker if active."""
        if self._active_timeline_id is None:
            return
        tl = self.timeline_tracker.get_timeline(self._active_timeline_id)
        if tl is None or tl.detection_day is not None:
            return  # already recorded

        # Determine first-firing channel
        channel = None
        if drift_step is not None:
            active = []
            if drift_step.data_drift_detected: active.append("data")
            if drift_step.pred_drift_detected: active.append("prediction")
            if drift_step.perf_drift_detected: active.append("performance")
            channel = "multi" if len(active) > 1 else (active[0] if active else None)

        self.timeline_tracker.record_detection(
            event_id  = self._active_timeline_id,
            day       = self._timeline_sim_day,
            channel   = channel,
            severity  = str(assessment.level),
            timestamp = str(pd.Timestamp.now(tz="UTC")),
        )

        # Record persistence if confirmed
        if drift_step is not None and drift_step.any_persistent:
            tl2 = self.timeline_tracker.get_timeline(self._active_timeline_id)
            if tl2 is not None and tl2.persistence_day is None:
                self.timeline_tracker.record_persistence(
                    event_id  = self._active_timeline_id,
                    day       = self._timeline_sim_day,
                    timestamp = str(pd.Timestamp.now(tz="UTC")),
                )

    # ------------------------------------------------------------------
    # Adaptation cycle
    # ------------------------------------------------------------------

    def _run_adaptation_cycle(
        self,
        timestamp:  pd.Timestamp,
        assessment: SeverityAssessment,
    ) -> None:
        """
        Full adaptation cycle:
        1. Split confirmed buffer into training / validation windows
        2. Train candidate model
        3. Run validation gate
        4. Promote or reject
        5. Build and append a DecisionTrace for the full cycle.
        """
        log.info(
            f"[Controller] Adaptation triggered | "
            f"Severity={assessment.level} | "
            f"Score={assessment.score:.3f}"
        )

        # Capture production version BEFORE any registry mutation
        prod_version = self.registry.production_version

        # --- Build DecisionTrace for this cycle ---
        trace = DecisionTrace.start(production_version=prod_version)

        # Populate drift signals from last drift step (all 3 channels)
        last = self._last_drift_step
        if last is not None:
            # Top-level convenience flags on DriftStep
            trace.data_drift_detected = last.data_drift_detected
            trace.pred_drift_detected = last.pred_drift_detected
            trace.perf_drift_detected = last.perf_drift_detected

            # Channel 1 — Data drift detail (max PSI from data_result)
            if last.data_result is not None:
                trace.max_psi = last.data_result.max_psi or 0.0

            # Channel 3 — Performance detail (ADWIN/PH, error rate)
            if last.perf_result is not None:
                perf = last.perf_result
                trace.adwin_signal = bool(getattr(perf, "adwin_detected", False))
                trace.ph_signal    = bool(getattr(perf, "ph_detected", False))
                trace.error_rate   = float(getattr(perf, "current_error_rate", 0.0) or 0.0)

            # Channel 2 — Prediction drift detail
            if last.pred_result is not None:
                pred = last.pred_result
                trace.pred_mean_shift    = float(getattr(pred, "mean_shift", 0.0) or 0.0)
                trace.pred_entropy_delta = float(getattr(pred, "entropy_delta", 0.0) or 0.0)

            # Persistence (from nested PersistenceState)
            if last.persistence is not None:
                ps = last.persistence
                trace.persistence_any  = ps.any_persistent
                trace.persistence_all  = ps.all_persistent
                trace.data_persistent  = ps.data_persistent
                trace.pred_persistent  = ps.prediction_persistent
                trace.perf_persistent  = ps.performance_persistent
            else:
                trace.persistence_any = last.any_persistent

        # Severity
        trace.severity_level       = str(assessment.level)
        trace.severity_score       = assessment.score
        trace.severity_explanation = assessment.explanation if hasattr(assessment, "explanation") else ""
        trace.decision             = "train"

        # ── Phase D: emit detection + decision to timeline ───────────────
        self._emit_detection_to_timeline(last, assessment)
        if self._active_timeline_id:
            self.timeline_tracker.record_decision(
                event_id  = self._active_timeline_id,
                day       = self._timeline_sim_day,
                outcome   = "train",
                timestamp = str(pd.Timestamp.now(tz="UTC")),
            )

        # --- Build training and validation windows ---
        if len(self._confirmed_buffer) < 100:
            log.warning("[Controller] Insufficient confirmed labels for adaptation. Skipping.")
            trace.decision          = "skip_insufficient"
            trace.lifecycle_outcome = "skip"
            self.lifecycle_log.append_trace(trace)
            self.cost_tracker.record_skipped()
            self.orchestrator.reset_after_rejection()
            return

        # Convert buffer to DataFrame (fast numpy stacking when features are arrays)
        first_feat = self._confirmed_buffer[0].features
        if isinstance(first_feat, np.ndarray):
            feat_mat = np.vstack([p.features for p in self._confirmed_buffer])
            feat_data = pd.DataFrame(feat_mat, columns=self.feature_cols)
        else:
            feat_data = pd.DataFrame([p.features for p in self._confirmed_buffer])
        feat_data["datetime"] = [p.tx_datetime for p in self._confirmed_buffer]
        feat_data["y_true"]   = [p.y_true      for p in self._confirmed_buffer]

        # Split: training window | validation window
        val_cutoff = feat_data["datetime"].max() - timedelta(days=self.validation_window_days)
        train_mask = feat_data["datetime"] < val_cutoff
        val_mask   = feat_data["datetime"] >= val_cutoff

        X_train = feat_data[train_mask].drop(columns=["datetime", "y_true"])
        y_train = feat_data[train_mask]["y_true"]
        ts_train = feat_data[train_mask]["datetime"].reset_index(drop=True)  # for recency_weighted
        X_val   = feat_data[val_mask].drop(columns=["datetime", "y_true"])
        y_val   = feat_data[val_mask]["y_true"]

        if len(X_train) < 50 or len(X_val) < 10:
            log.warning("[Controller] Windows too small. Skipping adaptation.")
            trace.decision          = "skip_insufficient"
            trace.lifecycle_outcome = "skip"
            self.lifecycle_log.append_trace(trace)
            self.cost_tracker.record_skipped()
            self.orchestrator.reset_after_rejection()
            return

        # Record training data info in trace
        trace.train_samples    = len(X_train)
        trace.val_samples      = len(X_val)
        trace.train_fraud_rate = float(y_train.mean())

        # Store training partition to history BEFORE training (pre-val split data only,
        # never val data — prevents leakage). Used by RECENT_HISTORICAL strategy.
        self.candidate_trainer.store_history(
            X_train.reset_index(drop=True),
            y_train.reset_index(drop=True),
        )

        # --- Emit TRAIN lifecycle event and train candidate ---
        self.lifecycle_log.log_event(
            state         = LifecycleState.TRAIN,
            model_version = prod_version,
            reason        = f"Severity={assessment.level} Score={assessment.score:.3f}",
        )
        t_train_wall_start = time.monotonic()
        _train_start_ts = str(pd.Timestamp.now(tz="UTC"))
        try:
            cand_model = self.candidate_trainer.train(
                X_train.reset_index(drop=True),
                y_train.reset_index(drop=True),
                timestamps=ts_train,   # required by RECENCY_WEIGHTED strategy
            )
        except Exception as e:
            log.error(f"[Controller] Candidate training failed: {e}")
            trace.decision          = "train_failed"
            trace.lifecycle_outcome = "skip"
            self.lifecycle_log.append_trace(trace)
            return
        t_train_s = time.monotonic() - t_train_wall_start
        _train_end_ts = str(pd.Timestamp.now(tz="UTC"))
        self.cost_tracker.record_training(t_train_s, len(X_train))
        trace.training_time_s      = t_train_s
        trace.challenger_strategy  = getattr(self.candidate_trainer.strategy, "value", None)

        # ── Phase D: record training in timeline ─────────────────────────
        if self._active_timeline_id:
            self.timeline_tracker.record_training(
                event_id        = self._active_timeline_id,
                day             = self._timeline_sim_day,
                duration_s      = t_train_s,
                n_samples       = len(X_train),
                start_timestamp = _train_start_ts,
                end_timestamp   = _train_end_ts,
            )

        # Populate strategy-specific metadata from CandidateTrainer
        _meta = self.candidate_trainer.last_train_meta
        trace.recent_samples      = _meta.get("recent_samples")
        trace.historical_samples  = _meta.get("historical_samples")
        trace.weight_halflife_days = _meta.get("weight_halflife_days")


        # Register candidate
        cand_version = self.registry.register(
            model        = cand_model,
            name         = "adaptive_candidate",
            train_start  = str(feat_data["datetime"].min()),
            train_end    = str(val_cutoff),
            metrics      = {},
            hyperparams  = {},
            parent_version = prod_version,
            status       = "candidate",
        )
        trace.challenger_version = cand_version

        # --- Validation gate ---
        if self.flags["use_validation_gate"]:
            self.lifecycle_log.log_event(
                state             = LifecycleState.VALIDATE,
                model_version     = prod_version,
                candidate_version = cand_version,
                reason            = "Validation gate evaluation",
            )
            prod_model, _ = self.registry.get_production_model()

            val_result = self.validation_gate.evaluate(
                candidate_model    = cand_model,
                production_model   = prod_model,
                X_val              = X_val,
                y_val              = y_val,
                candidate_version  = cand_version,
                production_version = prod_version,
            )

            # Populate validation results into trace
            trace.validation_result    = "PASSED" if val_result.gate_passed else "REJECTED"
            trace.rejection_reason     = val_result.rejection_reason if not val_result.gate_passed else None
            trace.challenger_pr_auc    = val_result.candidate_pr_auc
            trace.production_pr_auc    = val_result.production_pr_auc
            trace.challenger_recall    = val_result.candidate_recall
            trace.challenger_fpr       = val_result.candidate_fpr
            trace.challenger_latency_ms = val_result.candidate_latency_ms

            # ── Phase D: record validation in timeline ───────────────────
            if self._active_timeline_id:
                self.timeline_tracker.record_validation(
                    event_id  = self._active_timeline_id,
                    day       = self._timeline_sim_day,
                    result    = "PASSED" if val_result.gate_passed else "REJECTED",
                    end_timestamp = str(pd.Timestamp.now(tz="UTC")),
                )

            if val_result.gate_passed:
                self.registry.promote(cand_version)
                self.adaptation_count += 1
                self._post_deploy_active = True
                self._post_deploy_buffer = []
                # Only evaluate predictions generated strictly AFTER promotion time
                # so delayed pre-promotion champion predictions do not trigger rollback.
                self._post_deploy_start_time = (
                    self._current_stream_time
                    if self._current_stream_time is not None
                    else timestamp
                )
                # Full 3-channel reset: perf detectors + persistence + pred reference
                self.orchestrator.reset_after_adaptation()
                self.cost_tracker.record_promotion()
                trace.lifecycle_outcome        = "promoted"
                trace.new_production_version   = cand_version
                self.lifecycle_log.log_event(
                    state             = LifecycleState.PROMOTE,
                    model_version     = prod_version,
                    candidate_version = cand_version,
                    reason            = f"Validation passed: pr_auc={val_result.candidate_pr_auc:.4f}",
                    metadata          = {"challenger_pr_auc": val_result.candidate_pr_auc,
                                        "challenger_recall":  val_result.candidate_recall},
                )

                event = AdaptationEvent(
                    timestamp         = str(pd.Timestamp.now()),
                    severity_level    = str(assessment.level),
                    severity_score    = assessment.score,
                    action            = "adapted",
                    production_v      = cand_version,
                    candidate_v       = cand_version,
                    validation_result = "PASSED",
                )

                # ── Phase D: record promotion in timeline ────────────────
                if self._active_timeline_id:
                    self.timeline_tracker.record_promotion(
                        event_id  = self._active_timeline_id,
                        day       = self._timeline_sim_day,
                        version   = cand_version,
                        timestamp = str(pd.Timestamp.now(tz="UTC")),
                    )
                    # Reset active timeline id — one timeline per drift event
                    self._active_timeline_id = None

            else:
                # REJECTION — candidate never reaches production
                self.registry.reject(
                    cand_version,
                    reason=val_result.rejection_reason,
                )
                self.rejection_count += 1
                self.cost_tracker.record_rejection()
                # Clear stale snapshot & persistence so the same frozen drift
                # window does not immediately re-trigger on the very next label.
                self.orchestrator.reset_after_rejection()
                trace.lifecycle_outcome = "rejected"
                self.lifecycle_log.log_event(
                    state             = LifecycleState.REJECT,
                    model_version     = prod_version,
                    candidate_version = cand_version,
                    reason            = val_result.rejection_reason,
                    metadata          = {"challenger_pr_auc": val_result.candidate_pr_auc,
                                        "rejection_checks":   val_result.rejection_reason},
                )

                event = AdaptationEvent(
                    timestamp         = str(pd.Timestamp.now()),
                    severity_level    = str(assessment.level),
                    severity_score    = assessment.score,
                    action            = "rejected",
                    production_v      = prod_version,
                    candidate_v       = cand_version,
                    validation_result = "REJECTED",
                )

                # ── Phase D: record rejection in timeline ────────────────
                if self._active_timeline_id:
                    self.timeline_tracker.record_rejection(
                        event_id  = self._active_timeline_id,
                        day       = self._timeline_sim_day,
                        timestamp = str(pd.Timestamp.now(tz="UTC")),
                    )

        else:
            # Ablation A4: No validation gate — promote directly
            self.registry.promote(cand_version)
            self.adaptation_count += 1
            # Full 3-channel reset even in no-gate ablation
            self.orchestrator.reset_after_adaptation()
            trace.validation_result      = "skipped"
            trace.lifecycle_outcome      = "promoted"
            trace.new_production_version = cand_version
            event = AdaptationEvent(
                timestamp      = str(pd.Timestamp.now()),
                severity_level = str(assessment.level),
                severity_score = assessment.score,
                action         = "adapted_no_gate",
                production_v   = cand_version,
                candidate_v    = cand_version,
            )

            # ── Phase D: record promotion (no-gate path) in timeline ─────
            if self._active_timeline_id:
                self.timeline_tracker.record_promotion(
                    event_id  = self._active_timeline_id,
                    day       = self._timeline_sim_day,
                    version   = cand_version,
                    timestamp = str(pd.Timestamp.now(tz="UTC")),
                )
                self._active_timeline_id = None

        # Append completed trace to lifecycle log
        self.lifecycle_log.append_trace(trace)
        self.adaptation_events.append(event)

    # ------------------------------------------------------------------
    # Post-deployment monitoring
    # ------------------------------------------------------------------

    def _monitor_post_deployment(
        self,
        pending:    PendingLabel,
        assessment: SeverityAssessment,
    ) -> None:
        """
        Monitor model performance after a successful promotion.
        If degradation detected, trigger rollback.
        """
        if not self.flags["use_rollback"]:
            return

        if (
            self._post_deploy_start_time is not None
            and pending.tx_datetime < self._post_deploy_start_time
        ):
            return

        self._post_deploy_buffer.append({
            "y_true": pending.y_true,
            "y_pred": pending.y_pred,
        })

        # Check after accumulating enough post-deployment observations and confirmed positives
        if len(self._post_deploy_buffer) < 200:
            return

        y_true_post = np.array([x["y_true"] for x in self._post_deploy_buffer])
        if int(y_true_post.sum()) < 3:
            # Wait until at least 3 confirmed fraud cases arrive so recall=0 isn't spurious
            return
        y_pred_post = np.array([x["y_pred"] for x in self._post_deploy_buffer])

        post_metrics = evaluate_predictions(
            y_true_post,
            y_pred_post,
            y_pred_post.astype(float),
        )

        recall = post_metrics.get("recall", 1.0)

        # Rollback if post-deployment recall drops critically
        recall_floor = self.cfg["adaptation"]["gate"]["recall_floor"]
        if recall < recall_floor * 0.85:  # 15% below the promotion floor
            log.warning(
                f"[Controller] Post-deployment degradation detected! "
                f"Recall={recall:.4f} < threshold. Triggering ROLLBACK."
            )
            try:
                restored_v = self.registry.rollback(
                    reason=f"Post-deployment recall degradation: {recall:.4f}"
                )
                self._post_deploy_active = False
                self._post_deploy_buffer = []
                self._post_deploy_start_time = None
                # Reset all 3 channels after rollback (restored model is new baseline)
                self.orchestrator.reset_after_adaptation()
                self.cost_tracker.record_rollback()
                self.lifecycle_log.log_event(
                    state         = LifecycleState.ROLLBACK,
                    model_version = restored_v,
                    reason        = f"Post-deployment recall degradation: {recall:.4f}",
                    metadata      = {"post_deploy_recall": recall},
                )

                event = AdaptationEvent(
                    timestamp      = str(pd.Timestamp.now()),
                    severity_level = "CRITICAL",
                    severity_score = 1.0,
                    action         = "rollback",
                    production_v   = restored_v,
                )
                self.adaptation_events.append(event)
            except RuntimeError as e:
                log.error(f"[Controller] Rollback failed: {e}")

    # ------------------------------------------------------------------
    # Status & reporting
    # ------------------------------------------------------------------

    def get_status(self) -> dict:
        """Return current system status for API/dashboard (3-channel architecture)."""
        # Pull rich status from orchestrator (covers all 3 channels + persistence)
        orch_status = self.orchestrator.get_status_dict()
        return {
            # Registry
            "production_version":      self.registry.production_version,
            # Severity (fused from all 3 channels)
            "severity_level":          orch_status["severity_level"],
            "severity_score":          orch_status["severity_score"],
            # Channel 3 — Performance drift (label-required)
            "adwin_signal":            orch_status["adwin_signal"],
            "ph_signal":               orch_status["ph_signal"],
            "error_rate":              orch_status["current_error_rate"],
            "error_trend":             orch_status["error_trend"],
            "perf_drift_detected":     orch_status["perf_drift_detected"],
            # Channel 1 — Data drift (label-free)
            "max_psi":                 orch_status["max_psi"],
            "data_drift_detected":     orch_status["data_drift_detected"],
            # Channel 2 — Prediction drift (label-free, new)
            "pred_drift_detected":     orch_status["pred_drift_detected"],
            "pred_mean_shift":         orch_status["pred_mean_shift"],
            "pred_entropy_delta":      orch_status["pred_entropy_delta"],
            "pred_low_conf_frac":      orch_status["pred_low_conf_frac"],
            "pred_scores_seen":        orch_status["pred_scores_seen"],
            # Persistence
            "persistence_any":         orch_status["persistence_any"],
            "persistence_all":         orch_status["persistence_all"],
            "persistence_data_frac":   orch_status["persistence_data_frac"],
            "persistence_pred_frac":   orch_status["persistence_pred_frac"],
            "persistence_perf_frac":   orch_status["persistence_perf_frac"],
            # Adaptation lifecycle (primary research metrics)
            "adaptation_count":        self.adaptation_count,
            "rejection_count":         self.rejection_count,
            "rollback_count":          self.registry.rollback_count,
            "pending_labels":          self.label_buffer.peek_buffer_size(),
            "confirmed_labels":        len(self._confirmed_buffer),
            # Cost tracker (Phase B upgrade)
            "cost_tracker":            self.cost_tracker.to_dict(),
            "lifecycle_summary":       self.lifecycle_log.summary(),
        }

