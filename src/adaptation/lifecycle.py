"""
AdaptGuard AI — Lifecycle Event Log
Provides a structured, machine-readable audit trail for every model lifecycle
transition and adaptation decision.

TWO DISTINCT CONCEPTS:

LifecycleEvent:
    Represents a single state transition in the model lifecycle:
    TRAIN → VALIDATE → REJECT → PROMOTE → DEPLOY → MONITOR → DEGRADE → ROLLBACK

    Important distinctions (from spec):
    - REJECT:    Candidate NEVER reached production (validation gate failed).
    - ROLLBACK:  A previously PROMOTED model is reverted after post-deployment degradation.
    These are separate lifecycle states and must NOT be merged.

DecisionTrace:
    Machine-readable record of a full adaptation cycle:
    Includes drift signals, persistence state, severity, controller decision,
    challenger version, validation result, promotion/rejection, and reason.
    One DecisionTrace is produced per triggered adaptation attempt.

AdaptationCostTracker:
    Research metrics tracking the COST of adaptation:
    - How many drift alarms fired?
    - How many challengers were trained?
    - How many were promoted vs. rejected vs. rolled back?
    - How much time was spent training? How much overhead per cycle?
    Update count is a primary research metric (not just a log entry).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional, Any

from src.utils.logger import get_logger

log = get_logger("adaptation.lifecycle")


# ============================================================
# Lifecycle State Constants
# ============================================================

class LifecycleState:
    """Valid model lifecycle states."""
    TRAIN    = "TRAIN"
    VALIDATE = "VALIDATE"
    REJECT   = "REJECT"       # Candidate never reached production
    PROMOTE  = "PROMOTE"
    DEPLOY   = "DEPLOY"
    MONITOR  = "MONITOR"
    DEGRADE  = "DEGRADE"
    ROLLBACK = "ROLLBACK"     # Promoted model reverted after deployment

    ALL = {TRAIN, VALIDATE, REJECT, PROMOTE, DEPLOY, MONITOR, DEGRADE, ROLLBACK}


# ============================================================
# LifecycleEvent
# ============================================================

@dataclass
class LifecycleEvent:
    """
    A single auditable lifecycle state transition.

    Machine-readable: designed for serialization to JSON, MLflow tags,
    API responses, and the research dashboard.
    """
    event_id:        str              # Unique event identifier
    state:           str              # LifecycleState constant
    timestamp:       str              # ISO 8601 UTC timestamp
    model_version:   Optional[int]    # Registry version affected
    candidate_version: Optional[int]  # Candidate version (if applicable)
    reason:          str              # Human-readable reason for event
    metadata:        dict = field(default_factory=dict)   # Additional context

    def to_dict(self) -> dict:
        """Serialize to a machine-readable dict."""
        return asdict(self)

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=2, default=str)

    @classmethod
    def create(
        cls,
        state:             str,
        model_version:     Optional[int] = None,
        candidate_version: Optional[int] = None,
        reason:            str = "",
        metadata:          Optional[dict] = None,
    ) -> "LifecycleEvent":
        """Factory method with auto-generated ID and timestamp."""
        import uuid
        return cls(
            event_id          = str(uuid.uuid4())[:8],
            state             = state,
            timestamp         = datetime.now(timezone.utc).isoformat(),
            model_version     = model_version,
            candidate_version = candidate_version,
            reason            = reason,
            metadata          = metadata or {},
        )


# ============================================================
# DecisionTrace
# ============================================================

@dataclass
class DecisionTrace:
    """
    Machine-readable record of one complete adaptation cycle.

    Produced every time the controller evaluates whether to adapt,
    regardless of the outcome (monitoring, training, rejected, promoted, rollback).

    All fields must be serializable to JSON.
    """
    # ── Identity ─────────────────────────────────────────────────────
    trace_id:          str              # Unique trace identifier
    timestamp:         str              # ISO 8601 UTC timestamp
    trigger_type:      str              # "automatic" | "manual"

    # ── Current model state ──────────────────────────────────────────
    production_version: Optional[int]

    # ── Drift signals (from 3-channel architecture) ──────────────────
    data_drift_detected:   bool = False    # Channel 1 — PSI/KS/MMD
    pred_drift_detected:   bool = False    # Channel 2 — Score distribution
    perf_drift_detected:   bool = False    # Channel 3 — ADWIN/PH
    max_psi:               float = 0.0
    adwin_signal:          bool = False
    ph_signal:             bool = False
    error_rate:            float = 0.0
    pred_mean_shift:       float = 0.0
    pred_entropy_delta:    float = 0.0

    # ── Persistence status ───────────────────────────────────────────
    persistence_any:       bool = False
    persistence_all:       bool = False
    data_persistent:       bool = False
    pred_persistent:       bool = False
    perf_persistent:       bool = False

    # ── Severity ─────────────────────────────────────────────────────
    severity_level:    str = "NONE"
    severity_score:    float = 0.0
    severity_explanation: str = ""

    # ── Controller decision ──────────────────────────────────────────
    decision:          str = "monitor"    # "monitor" | "collect" | "train" | "skip_insufficient"
    decision_reason:   str = ""

    # ── Challenger (if trained) ───────────────────────────────────────
    challenger_version:    Optional[int] = None
    challenger_strategy:   Optional[str] = None
    training_time_s:       Optional[float] = None    # wall-clock training time
    train_samples:         Optional[int] = None      # total training samples used
    recent_samples:        Optional[int] = None      # samples from recent window
    historical_samples:    Optional[int] = None      # samples from history (recent_historical only)
    weight_halflife_days:  Optional[float] = None    # recency decay parameter (recency_weighted only)
    val_samples:           Optional[int] = None
    train_fraud_rate:      Optional[float] = None


    # ── Validation (if evaluated) ────────────────────────────────────
    validation_result:     Optional[str] = None    # "PASSED" | "REJECTED" | "skipped"
    rejection_reason:      Optional[str] = None
    challenger_pr_auc:     Optional[float] = None
    production_pr_auc:     Optional[float] = None
    challenger_recall:     Optional[float] = None
    challenger_fpr:        Optional[float] = None
    challenger_latency_ms: Optional[float] = None

    # ── Promotion / rollback ─────────────────────────────────────────
    lifecycle_outcome:     str = "monitoring"    # "monitoring" | "rejected" | "promoted" | "rollback" | "skip"
    new_production_version: Optional[int] = None

    # ── Cost tracking ────────────────────────────────────────────────
    cycle_wall_time_s:     Optional[float] = None    # total time for this trace

    def to_dict(self) -> dict:
        """Serialize to a machine-readable dict."""
        return asdict(self)

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=2, default=str)

    @classmethod
    def start(
        cls,
        production_version: Optional[int],
        trigger_type: str = "automatic",
    ) -> "DecisionTrace":
        """Create a new DecisionTrace at the start of an adaptation evaluation."""
        import uuid
        return cls(
            trace_id          = str(uuid.uuid4())[:12],
            timestamp         = datetime.now(timezone.utc).isoformat(),
            trigger_type      = trigger_type,
            production_version = production_version,
        )


# ============================================================
# LifecycleEventLog
# ============================================================

class LifecycleEventLog:
    """
    In-process append-only log of all lifecycle events and decision traces.

    Provides:
    - Ordered event history
    - Filtering by state/version
    - JSON serialization for API, MLflow, and dashboard
    - Decision trace history

    Designed to be held by the AdaptiveController.
    """

    def __init__(self) -> None:
        self._events: list[LifecycleEvent] = []
        self._traces: list[DecisionTrace]  = []

    # ------------------------------------------------------------------
    # Lifecycle Events
    # ------------------------------------------------------------------

    def log_event(
        self,
        state:             str,
        model_version:     Optional[int] = None,
        candidate_version: Optional[int] = None,
        reason:            str = "",
        metadata:          Optional[dict] = None,
    ) -> LifecycleEvent:
        """Create and append a lifecycle event."""
        if state not in LifecycleState.ALL:
            log.warning(f"[LifecycleLog] Unknown state '{state}' — logging anyway.")
        event = LifecycleEvent.create(
            state             = state,
            model_version     = model_version,
            candidate_version = candidate_version,
            reason            = reason,
            metadata          = metadata or {},
        )
        self._events.append(event)
        log.info(
            f"[LifecycleLog] {state} | "
            f"model_v={model_version} | "
            f"cand_v={candidate_version} | "
            f"reason={reason[:80] if reason else ''}"
        )
        return event

    def get_events(
        self,
        state:   Optional[str] = None,
        version: Optional[int] = None,
    ) -> list[LifecycleEvent]:
        """Filter events by state and/or model version."""
        events = self._events
        if state:
            events = [e for e in events if e.state == state]
        if version is not None:
            events = [
                e for e in events
                if e.model_version == version or e.candidate_version == version
            ]
        return events

    @property
    def all_events(self) -> list[LifecycleEvent]:
        return list(self._events)

    def events_to_dicts(self) -> list[dict]:
        return [e.to_dict() for e in self._events]

    # ------------------------------------------------------------------
    # Decision Traces
    # ------------------------------------------------------------------

    def append_trace(self, trace: DecisionTrace) -> None:
        """Append a completed DecisionTrace."""
        self._traces.append(trace)
        log.info(
            f"[LifecycleLog] DecisionTrace {trace.trace_id} | "
            f"outcome={trace.lifecycle_outcome} | "
            f"severity={trace.severity_level} ({trace.severity_score:.3f}) | "
            f"decision={trace.decision}"
        )

    @property
    def all_traces(self) -> list[DecisionTrace]:
        return list(self._traces)

    def traces_to_dicts(self) -> list[dict]:
        return [t.to_dict() for t in self._traces]

    def get_last_trace(self) -> Optional[DecisionTrace]:
        return self._traces[-1] if self._traces else None

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        """Return a serializable summary for API/dashboard consumption."""
        state_counts: dict[str, int] = {}
        for e in self._events:
            state_counts[e.state] = state_counts.get(e.state, 0) + 1

        outcomes: dict[str, int] = {}
        for t in self._traces:
            outcomes[t.lifecycle_outcome] = outcomes.get(t.lifecycle_outcome, 0) + 1

        return {
            "total_events":    len(self._events),
            "total_traces":    len(self._traces),
            "event_counts":    state_counts,
            "outcome_counts":  outcomes,
            "last_event":      self._events[-1].to_dict() if self._events else None,
            "last_trace":      self._traces[-1].to_dict() if self._traces else None,
        }


# ============================================================
# AdaptationCostTracker
# ============================================================

class AdaptationCostTracker:
    """
    Tracks the cost and efficiency of the adaptation pipeline.

    Research rationale (from spec):
    The project is specifically interested in AVOIDING unnecessary updates.
    Therefore update count is a primary research metric, not merely a log entry.

    Tracks:
    - Drift alarm count (per channel)
    - Challenger training count
    - Promotion count (successful adaptations)
    - Rejection count (challengers that failed the gate)
    - Rollback count (promoted models that later degraded)
    - Training time per cycle
    - Total adaptation wall time
    - Monitoring overhead (approximate)
    - Inference latency distribution
    """

    def __init__(self) -> None:
        # Alarm counters (each channel independently)
        self.data_alarms:         int = 0    # Ch1: PSI/KS/MMD alarm
        self.pred_alarms:         int = 0    # Ch2: prediction dist alarm
        self.perf_alarms:         int = 0    # Ch3: ADWIN/PH alarm
        self.total_alarms:        int = 0    # Any channel

        # Persistence counters
        self.persistent_signals:  int = 0    # signals that survived persistence check

        # Adaptation lifecycle counters
        self.challenger_trainings: int = 0   # times a challenger was trained
        self.promotions:           int = 0   # times candidate was promoted
        self.rejections:           int = 0   # times candidate was rejected at gate
        self.rollbacks:            int = 0   # times promoted model was reverted
        self.skipped_insufficient: int = 0   # adaptation cycles skipped (not enough data)

        # Timing
        self._training_times_s: list[float] = []
        self._cycle_times_s:    list[float] = []
        self._inference_times_ms: list[float] = []

    def record_alarm(
        self,
        data_fired:  bool = False,
        pred_fired:  bool = False,
        perf_fired:  bool = False,
        persistent:  bool = False,
    ) -> None:
        """Record a drift detection event."""
        if data_fired:  self.data_alarms += 1
        if pred_fired:  self.pred_alarms += 1
        if perf_fired:  self.perf_alarms += 1
        if data_fired or pred_fired or perf_fired:
            self.total_alarms += 1
        if persistent:
            self.persistent_signals += 1

    def record_training(self, duration_s: float, n_samples: int) -> None:
        """Record a challenger training event."""
        self.challenger_trainings += 1
        self._training_times_s.append(duration_s)
        log.debug(
            f"[CostTracker] Training #{self.challenger_trainings}: "
            f"{duration_s:.2f}s | {n_samples} samples"
        )

    def record_promotion(self, cycle_duration_s: Optional[float] = None) -> None:
        self.promotions += 1
        if cycle_duration_s is not None:
            self._cycle_times_s.append(cycle_duration_s)

    def record_rejection(self) -> None:
        self.rejections += 1

    def record_rollback(self) -> None:
        self.rollbacks += 1

    def record_skipped(self) -> None:
        self.skipped_insufficient += 1

    def record_inference_latency(self, latency_ms: float) -> None:
        """Record inference latency for a single prediction (sampling only)."""
        self._inference_times_ms.append(latency_ms)
        if len(self._inference_times_ms) > 10000:
            # Keep only the last 10k to avoid memory growth
            self._inference_times_ms = self._inference_times_ms[-5000:]

    @property
    def mean_training_time_s(self) -> Optional[float]:
        if not self._training_times_s:
            return None
        return sum(self._training_times_s) / len(self._training_times_s)

    @property
    def total_training_time_s(self) -> float:
        return sum(self._training_times_s)

    @property
    def mean_inference_latency_ms(self) -> Optional[float]:
        if not self._inference_times_ms:
            return None
        return sum(self._inference_times_ms) / len(self._inference_times_ms)

    @property
    def update_rate(self) -> float:
        """Fraction of adaptation alarms that resulted in a promotion."""
        if self.total_alarms == 0:
            return 0.0
        return self.promotions / self.total_alarms

    @property
    def rejection_rate(self) -> float:
        """Fraction of trained challengers that were rejected."""
        if self.challenger_trainings == 0:
            return 0.0
        return self.rejections / self.challenger_trainings

    def to_dict(self) -> dict:
        """Serialize full cost summary for API/MLflow/dashboard."""
        return {
            # Alarm counters
            "data_alarms":          self.data_alarms,
            "pred_alarms":          self.pred_alarms,
            "perf_alarms":          self.perf_alarms,
            "total_alarms":         self.total_alarms,
            "persistent_signals":   self.persistent_signals,
            # Lifecycle counters (primary research metrics)
            "challenger_trainings": self.challenger_trainings,
            "promotions":           self.promotions,
            "rejections":           self.rejections,
            "rollbacks":            self.rollbacks,
            "skipped_insufficient": self.skipped_insufficient,
            # Timing
            "total_training_time_s": self.total_training_time_s,
            "mean_training_time_s":  self.mean_training_time_s,
            "mean_inference_latency_ms": self.mean_inference_latency_ms,
            # Derived metrics
            "update_rate":      self.update_rate,
            "rejection_rate":   self.rejection_rate,
        }
