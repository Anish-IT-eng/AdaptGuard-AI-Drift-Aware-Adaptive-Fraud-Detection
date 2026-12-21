"""
AdaptGuard AI — Detection & Recovery Timeline
Tracks the full end-to-end timeline from drift onset to model recovery.

TIMELINE STAGES (simulation clock, not wall clock):

    onset_time      → drift was INJECTED (known ground truth in controlled experiments)
    detection_time  → first drift signal fired (any channel)
    persistence_time→ persistence threshold satisfied (distinct from first signal)
    decision_time   → adaptation trigger decision made (severity threshold met)
    training_start  → candidate model training began
    training_end    → candidate model training completed
    validation_time → validation gate evaluated
    promotion_time  → candidate promoted to production
    rejection_time  → candidate rejected (no promotion)
    recovery_time   → model performance returns to pre-drift baseline

DETECTION DELAY:
    detection_time − onset_time
    Units: simulation days OR transactions.
    Null if drift not yet detected.

CONFIRMATION DELAY:
    persistence_confirmed − onset_time
    Distinct from first signal: measures when persistence threshold was met.

DECISION DELAY:
    decision_time − onset_time
    Measures time from onset to controller action.

ADAPTATION COMPLETION DELAY:
    promotion_time (or rejection_time) − onset_time

TRAINING DURATION:
    training_end − training_start (wall-clock, in seconds)

VALIDATION DURATION:
    validation_end − validation_start (wall-clock, in seconds)

ADAPTATION DELAY:
    promotion_time − detection_time
    Measures the pipeline lag between detection and deployment.

RECOVERY TIME:
    recovery_time − onset_time
    Measures total time from drift onset to performance recovery.
    Null if not yet recovered.

IMPORTANT:
- All *_day timestamps are SIMULATION timestamps (from stream replay), NOT wall clock.
- Wall-clock timing (training_duration_s, validation_duration_s) is for
  computational-cost analysis only.
- Only meaningful in controlled experiments where onset_time is known.
- In real deployment, onset_time is unknown; detection_time is the first observable.

PHASE D ADDITIONS:
- training_end_time:                 separate timestamp for training completion
- validation_start / validation_end: separate timestamps for validation gate
- training_duration_days():          training_day - detection_day (simulation days)
- validation_duration_days():        validation_day - training_day
- adaptation_completion_delay_days():promotion/rejection day - onset_day
- confirmation_delay_days():         persistence_confirmed - onset
- decision_delay_days():             adaptation_decision   - onset
- time_from_promotion_to_recovery(): recovery_time         - promotion_time
- detect_recovery_from_rolling_history(): post-hoc recovery from PR-AUC history
- build_timeline_from_traces():      populate DetectionTimeline from DecisionTrace list

DISTINCT CONCEPTS (do NOT conflate):
    drift onset         != first signal
    first signal        != persistence confirmed
    persistence         != adaptation decision
    adaptation decision != model promotion
    promotion           != recovery
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Optional, List

import pandas as pd

from src.utils.logger import get_logger

log = get_logger("evaluation.timeline")


# ============================================================
# DetectionTimeline
# ============================================================

@dataclass
class DetectionTimeline:
    """
    Tracks the full detection and adaptation timeline for one drift event.

    One DetectionTimeline is created per injected drift event (in controlled
    experiments where drift injection point is known).

    All *_day timestamps are simulation timestamps (integer simulation day).
    All *_time timestamps are ISO strings (transaction timestamp or wall-clock).
    *_duration_s are wall-clock seconds (computational cost only).

    IMPORTANT DISTINCTIONS:
        onset_day       = ground truth injection (known only in controlled experiments)
        detection_day   = first drift signal fired by any channel
        persistence_day = persistence threshold met (may be LATER than detection)
        decision_day    = controller decided to act (may be same as persistence_day)
        training_day    = candidate training completed
        validation_day  = validation gate evaluated
        promotion_day   = candidate promoted to production
        rejection_day   = candidate rejected (no promotion in this cycle)
        recovery_day    = rolling performance metric returned to pre-drift baseline

    Do NOT conflate any of these stages.
    """
    # Identity
    event_id:    str = ""
    drift_type:  str = ""    # "abrupt" | "gradual" | "recurring"
    description: str = ""

    # Ground truth (controlled experiment only)
    # onset_time is ONLY known when the experiment explicitly injects drift.
    # Do NOT fabricate onset for naturally-occurring drift.
    onset_time:  Optional[str] = None     # transaction timestamp (ISO string)
    onset_day:   Optional[int] = None     # simulation day (integer)

    # Stage 1: Detection (first signal from any channel)
    detection_time:     Optional[str] = None
    detection_day:      Optional[int] = None
    detection_channel:  Optional[str] = None    # "data" | "prediction" | "performance" | "multi"
    detection_statistic: Optional[float] = None  # drift statistic at detection (e.g. PSI, error_rate)
    detection_threshold: Optional[float] = None  # threshold used for detection
    detection_severity: Optional[str] = None    # severity level at first detection

    # Stage 1b: Persistence confirmation (between first signal and decision)
    # persistence_day may equal decision_day if persistence gate is immediate.
    persistence_day:   Optional[int] = None     # day persistence threshold was met
    persistence_time:  Optional[str] = None     # timestamp persistence threshold was met

    # Stage 2: Adaptation decision
    # decision_day reflects when the controller took an action (train/monitor/skip).
    decision_time:    Optional[str] = None
    decision_day:     Optional[int] = None
    decision_outcome: Optional[str] = None    # "train" | "monitor" | "skip"

    # Stage 3: Candidate training
    # training_start and training_end are separate timestamps.
    # training_duration_s is wall-clock time for computational cost analysis.
    training_start:      Optional[str]   = None   # timestamp training began
    training_end_time:   Optional[str]   = None   # timestamp training completed
    training_day:        Optional[int]   = None   # simulation day training completed
    training_duration_s: Optional[float] = None   # wall-clock training duration (seconds)
    train_samples:       Optional[int]   = None
    n_rejected_before_promotion: Optional[int] = None   # rejections in this cycle

    # Stage 4: Validation gate
    # validation_start and validation_end are separate timestamps.
    validation_start:    Optional[str]   = None   # timestamp validation began
    validation_time:     Optional[str]   = None   # timestamp validation completed (alias: validation_end)
    validation_end_time: Optional[str]   = None   # explicit validation end (separate from start)
    validation_day:      Optional[int]   = None
    validation_result:   Optional[str]   = None   # "PASSED" | "REJECTED"
    validation_duration_s: Optional[float] = None  # wall-clock validation duration

    # Stage 5: Promotion / Rejection
    # promotion_day and rejection_day are mutually exclusive for a given cycle.
    # rejection_day = day of final rejection (no promotion occurred in this cycle).
    promotion_time:  Optional[str] = None
    promotion_day:   Optional[int] = None
    promoted_version: Optional[int] = None
    rejection_day:   Optional[int] = None    # day of final rejection (no promotion)
    rejection_time:  Optional[str] = None    # timestamp of final rejection

    # Stage 6: Recovery
    # recovery_day is only set when the rolling metric (PR-AUC) returns to
    # at least (baseline - tolerance). Promotion does NOT automatically imply recovery.
    recovery_time:     Optional[str]   = None
    recovery_day:      Optional[int]   = None
    recovery_pr_auc:   Optional[float] = None
    baseline_pr_auc:   Optional[float] = None
    experiment_ended_without_recovery: bool = False

    # ----------------------------------------------------------------
    # Delay metrics
    # ----------------------------------------------------------------

    def detection_delay_days(self) -> Optional[float]:
        """
        Detection delay: detection_day − onset_day.

        Measures how long after drift onset until the FIRST signal fired.
        Only meaningful in controlled experiments with known onset_day.
        Returns None if either is unset.

        NOTE: This is NOT the same as confirmation_delay (persistence met)
        or decision_delay (controller acted).
        """
        if self.detection_day is None or self.onset_day is None:
            return None
        return float(self.detection_day - self.onset_day)

    def confirmation_delay_days(self) -> Optional[float]:
        """
        Confirmation delay: persistence_day - onset_day.

        Measures time from drift onset until persistence threshold was met.
        Distinct from detection_delay (first signal) and decision_delay (action taken).

        Returns None if either is unset.
        """
        if self.persistence_day is None or self.onset_day is None:
            return None
        return float(self.persistence_day - self.onset_day)

    def decision_delay_days(self) -> Optional[float]:
        """
        Decision delay: decision_day - onset_day.

        Measures time from drift onset until the controller decided to adapt.
        Returns None if either is unset.
        """
        if self.decision_day is None or self.onset_day is None:
            return None
        return float(self.decision_day - self.onset_day)

    def adaptation_completion_delay_days(self) -> Optional[float]:
        """
        Adaptation completion delay: promotion_day (or rejection_day) - onset_day.

        Measures total time from drift onset to the final outcome of the adaptation
        pipeline (whether promotion or rejection).

        If promoted, uses promotion_day.
        If rejected without promotion, uses rejection_day.
        Returns None if neither is set or onset is unknown.
        """
        if self.onset_day is None:
            return None
        outcome_day = self.promotion_day if self.promotion_day is not None else self.rejection_day
        if outcome_day is None:
            return None
        return float(outcome_day - self.onset_day)

    def adaptation_delay_days(self) -> Optional[float]:
        """
        Adaptation delay: promotion_day − detection_day.

        Measures pipeline lag from first signal to deployed model.
        Returns None if either is unset.
        """
        if self.promotion_day is None or self.detection_day is None:
            return None
        return float(self.promotion_day - self.detection_day)

    def training_duration_days(self) -> Optional[float]:
        """
        Training duration in simulation days: training_day − detection_day.

        Measures how many simulation days elapsed between detection and
        challenger training completion.
        Returns None if either is unset.

        NOTE: training_duration_s is wall-clock time (computational cost).
        This method returns simulation-clock duration.
        """
        if self.training_day is None or self.detection_day is None:
            return None
        return float(self.training_day - self.detection_day)

    def validation_duration_days(self) -> Optional[float]:
        """
        Validation duration in simulation days: validation_day − training_day.

        Returns None if either is unset.
        """
        if self.validation_day is None or self.training_day is None:
            return None
        return float(self.validation_day - self.training_day)

    def recovery_time_days(self) -> Optional[float]:
        """
        Recovery time: recovery_day - onset_day.

        Measures total time from drift onset to performance recovery.
        Returns None if either is unset or recovery not yet achieved.

        IMPORTANT: Promotion does NOT automatically imply recovery.
        Recovery is only confirmed when the rolling performance metric
        (PR-AUC) returns to the pre-drift baseline within tolerance.
        """
        if self.recovery_day is None or self.onset_day is None:
            return None
        return float(self.recovery_day - self.onset_day)

    def recovery_delay_days(self) -> Optional[float]:
        """Alias for recovery_time_days() — recovery_delay = recovery_day - onset_day."""
        return self.recovery_time_days()

    def time_from_promotion_to_recovery(self) -> Optional[float]:
        """
        Time from model promotion to observed performance recovery.
        recovery_day - promotion_day

        Distinct from recovery_time_days (which is measured from onset).
        Returns None if either is unset.
        """
        if self.recovery_day is None or self.promotion_day is None:
            return None
        return float(self.recovery_day - self.promotion_day)

    # ----------------------------------------------------------------
    # State predicates
    # ----------------------------------------------------------------

    def is_detected(self) -> bool:
        return self.detection_day is not None

    def is_persistence_confirmed(self) -> bool:
        return self.persistence_day is not None

    def is_promoted(self) -> bool:
        return self.promotion_day is not None

    def is_rejected(self) -> bool:
        """True if a final rejection occurred without a subsequent promotion."""
        return self.rejection_day is not None and self.promotion_day is None

    def is_recovered(self) -> bool:
        """
        True only if recovery_day is set.

        IMPORTANT: This does NOT automatically become True upon promotion.
        Recovery must be explicitly confirmed via record_recovery() after
        observing that the rolling performance metric has returned to baseline.
        """
        return self.recovery_day is not None

    def has_known_onset(self) -> bool:
        """True if onset_day is known (controlled experiment with injected drift)."""
        return self.onset_day is not None

    # ----------------------------------------------------------------
    # Serialization
    # ----------------------------------------------------------------

    def summary_dict(self) -> dict:
        """Machine-readable summary of all timeline metrics."""
        return {
            "event_id":                       self.event_id,
            "drift_type":                     self.drift_type,
            "onset_day":                      self.onset_day,
            "detection_day":                  self.detection_day,
            "detection_channel":              self.detection_channel,
            "detection_severity":             self.detection_severity,
            "persistence_day":                self.persistence_day,
            "decision_day":                   self.decision_day,
            "decision_outcome":               self.decision_outcome,
            "training_day":                   self.training_day,
            "training_duration_s":            self.training_duration_s,
            "train_samples":                  self.train_samples,
            "n_rejected_before_promotion":    self.n_rejected_before_promotion,
            "validation_day":                 self.validation_day,
            "validation_result":              self.validation_result,
            "validation_duration_s":          self.validation_duration_s,
            "promotion_day":                  self.promotion_day,
            "rejection_day":                  self.rejection_day,
            "recovery_day":                   self.recovery_day,
            "baseline_pr_auc":                self.baseline_pr_auc,
            "recovery_pr_auc":                self.recovery_pr_auc,
            "experiment_ended_without_recovery": self.experiment_ended_without_recovery,
            # ── computed delay metrics ────────────────────────────────────
            "detection_delay_days":           self.detection_delay_days(),
            "confirmation_delay_days":        self.confirmation_delay_days(),
            "decision_delay_days":            self.decision_delay_days(),
            "adaptation_completion_delay_days": self.adaptation_completion_delay_days(),
            "adaptation_delay_days":          self.adaptation_delay_days(),
            "training_duration_days":         self.training_duration_days(),
            "validation_duration_days":       self.validation_duration_days(),
            "recovery_time_days":             self.recovery_time_days(),
            "recovery_delay_days":            self.recovery_delay_days(),
            "time_from_promotion_to_recovery": self.time_from_promotion_to_recovery(),
        }

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)


# ============================================================
# RecoveryAnalysis
# ============================================================

@dataclass
class RecoveryAnalysis:
    """
    Tracks model performance across three phases of a drift event:
    pre-drift, degradation (min), and post-recovery.

    Designed to answer:
    - How much did performance degrade?
    - How long did it take to recover?
    - Did we fully recover (recovery PR-AUC >= pre-drift PR-AUC)?

    IMPORTANT: These measurements use SIMULATION timestamps and the
    rolling PR-AUC from RollingMetrics — NOT one-off point estimates.

    RECOVERY CRITERION:
    Recovery is considered achieved when:
        post_adapt_pr_auc >= (pre_drift_pr_auc - recovery_tolerance)

    The recovery_tolerance is configurable. Default is 0.02 (within 2 percentage
    points of pre-drift baseline = "full recovery").

    Promotion does NOT automatically imply recovery. Post-promotion performance
    must be explicitly measured and compared to the pre-drift baseline.
    """
    # Identity
    event_id:   str = ""
    drift_type: str = ""

    # Phase 1: Pre-drift (average over stable window before onset)
    pre_drift_pr_auc:    Optional[float] = None
    pre_drift_recall:    Optional[float] = None
    pre_drift_fpr:       Optional[float] = None
    pre_drift_f1:        Optional[float] = None
    pre_drift_f2:        Optional[float] = None
    pre_drift_window_n:  Optional[int]   = None    # number of transactions used

    # Phase 2: Degradation (minimum observed in drift window)
    min_pr_auc:          Optional[float] = None
    min_recall:          Optional[float] = None
    min_fpr:             Optional[float] = None
    min_pr_auc_day:      Optional[int]   = None    # simulation day minimum was observed
    degradation_pr_auc:  Optional[float] = None    # pre − min
    degradation_pct:     Optional[float] = None    # % drop from pre

    # Phase 3: Post-recovery (average after promotion, within window)
    post_adapt_pr_auc:   Optional[float] = None
    post_adapt_recall:   Optional[float] = None
    post_adapt_fpr:      Optional[float] = None
    post_adapt_f1:       Optional[float] = None
    post_adapt_window_n: Optional[int]   = None
    recovery_pr_auc_delta: Optional[float] = None  # post − pre (positive = exceeded baseline)

    # Recovery quality
    # is_full_recovery = True iff post_adapt_pr_auc >= (pre_drift_pr_auc - recovery_tolerance)
    # Promotion alone does NOT set this flag.
    is_full_recovery:   Optional[bool]  = None
    recovery_tolerance: float = 0.02           # within 2% of pre-drift = "full recovery"

    def compute_degradation(self) -> None:
        """
        Compute degradation metrics from stored pre and min values.
        Call after setting pre_drift_pr_auc and min_pr_auc.
        """
        if self.pre_drift_pr_auc is not None and self.min_pr_auc is not None:
            self.degradation_pr_auc = self.pre_drift_pr_auc - self.min_pr_auc
            if self.pre_drift_pr_auc > 0:
                self.degradation_pct = (
                    self.degradation_pr_auc / self.pre_drift_pr_auc * 100
                )

    def compute_recovery(self) -> None:
        """
        Compute recovery quality from pre and post values.
        Call after setting post_adapt_pr_auc.

        Sets is_full_recovery = True iff:
            post_adapt_pr_auc >= (pre_drift_pr_auc - recovery_tolerance)

        This is the ONLY authoritative source for recovery status.
        Do NOT set is_full_recovery based on promotion alone.
        """
        if self.pre_drift_pr_auc is not None and self.post_adapt_pr_auc is not None:
            self.recovery_pr_auc_delta = self.post_adapt_pr_auc - self.pre_drift_pr_auc
            self.is_full_recovery = (
                self.post_adapt_pr_auc >= (self.pre_drift_pr_auc - self.recovery_tolerance)
            )

    def summary_dict(self) -> dict:
        return {
            "event_id":              self.event_id,
            "drift_type":            self.drift_type,
            "pre_drift_pr_auc":      self.pre_drift_pr_auc,
            "pre_drift_recall":      self.pre_drift_recall,
            "pre_drift_fpr":         self.pre_drift_fpr,
            "min_pr_auc":            self.min_pr_auc,
            "min_recall":            self.min_recall,
            "min_pr_auc_day":        self.min_pr_auc_day,
            "degradation_pr_auc":    self.degradation_pr_auc,
            "degradation_pct":       self.degradation_pct,
            "post_adapt_pr_auc":     self.post_adapt_pr_auc,
            "post_adapt_recall":     self.post_adapt_recall,
            "recovery_pr_auc_delta": self.recovery_pr_auc_delta,
            "is_full_recovery":      self.is_full_recovery,
            "recovery_tolerance":    self.recovery_tolerance,
        }

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)


# ============================================================
# TimelineTracker
# ============================================================

class TimelineTracker:
    """
    Tracks multiple drift events and their timelines in a streaming experiment.

    Usage:
        tracker = TimelineTracker()

        # When drift injected (E2: abrupt drift at day 90)
        timeline = tracker.start_event("E2_abrupt", "abrupt", onset_day=90)

        # When first drift signal fires
        tracker.record_detection("E2_abrupt", day=95, channel="data", severity="HIGH")

        # When persistence threshold met
        tracker.record_persistence("E2_abrupt", day=96)

        # When adaptation decision made
        tracker.record_decision("E2_abrupt", day=96, outcome="train")

        # When training starts and ends
        tracker.record_training("E2_abrupt", start_day=96, end_day=97, duration_s=1.5)

        # When validation gate evaluated
        tracker.record_validation("E2_abrupt", day=97, result="PASSED")

        # When promoted
        tracker.record_promotion("E2_abrupt", day=97, version=2)

        # When recovered (rolling PR-AUC back to baseline)
        tracker.record_recovery("E2_abrupt", day=100, pr_auc=0.82, baseline=0.80)

        # Summary
        summary = tracker.to_dict()
    """

    def __init__(self) -> None:
        self._timelines: dict[str, DetectionTimeline] = {}
        self._recoveries: dict[str, RecoveryAnalysis]  = {}

    def start_event(
        self,
        event_id:   str,
        drift_type: str,
        onset_day:  Optional[int] = None,
        onset_time: Optional[str] = None,
        description: str = "",
        recovery_tolerance: float = 0.02,
    ) -> DetectionTimeline:
        """
        Create a new DetectionTimeline for a drift event.

        For controlled experiments with known drift injection, supply onset_day.
        For natural drift where onset is unknown, leave onset_day=None.
        Do NOT fabricate onset_day if not known.
        """
        tl = DetectionTimeline(
            event_id    = event_id,
            drift_type  = drift_type,
            onset_day   = onset_day,
            onset_time  = onset_time,
            description = description,
        )
        self._timelines[event_id] = tl
        self._recoveries[event_id] = RecoveryAnalysis(
            event_id           = event_id,
            drift_type         = drift_type,
            recovery_tolerance = recovery_tolerance,
        )
        log.info(f"[TimelineTracker] Started event '{event_id}' (type={drift_type}, onset_day={onset_day})")
        return tl

    def record_detection(
        self,
        event_id:   str,
        day:        Optional[int],
        channel:    Optional[str] = None,
        severity:   Optional[str] = None,
        timestamp:  Optional[str] = None,
        statistic:  Optional[float] = None,
        threshold:  Optional[float] = None,
    ) -> None:
        """
        Record the first drift signal for an event.

        This is STAGE 1 (first signal), NOT persistence confirmation or decision.
        Do not call this for persistence; use record_persistence() instead.
        """
        tl = self._timelines.get(event_id)
        if tl is None:
            log.warning(f"[TimelineTracker] record_detection: unknown event '{event_id}'")
            return
        tl.detection_day      = day
        tl.detection_time     = timestamp
        tl.detection_channel  = channel
        tl.detection_severity = severity
        tl.detection_statistic = statistic
        tl.detection_threshold = threshold
        log.info(f"[TimelineTracker] Detection for '{event_id}': day={day}, channel={channel}")

    def record_persistence(
        self,
        event_id:  str,
        day:       Optional[int],
        timestamp: Optional[str] = None,
    ) -> None:
        """
        Record when the persistence threshold was met.

        This is STAGE 1b — distinct from first signal (detection) and
        from the controller's adaptation decision.
        """
        tl = self._timelines.get(event_id)
        if tl is None:
            log.warning(f"[TimelineTracker] record_persistence: unknown event '{event_id}'")
            return
        tl.persistence_day  = day
        tl.persistence_time = timestamp

    def record_decision(
        self,
        event_id: str,
        day:      Optional[int],
        outcome:  str = "train",
        timestamp: Optional[str] = None,
    ) -> None:
        """
        Record when the controller made an adaptation decision.

        outcome: "train" | "monitor" | "skip"
        This is STAGE 2 — distinct from detection and persistence.
        """
        tl = self._timelines.get(event_id)
        if tl:
            tl.decision_day     = day
            tl.decision_time    = timestamp
            tl.decision_outcome = outcome

    def record_training(
        self,
        event_id:   str,
        day:        Optional[int],
        start_day:  Optional[int] = None,
        duration_s: Optional[float] = None,
        n_samples:  Optional[int]   = None,
        start_timestamp: Optional[str] = None,
        end_timestamp:   Optional[str] = None,
    ) -> None:
        """
        Record candidate model training.

        training_day is the simulation day training COMPLETED.
        training_start is the timestamp training BEGAN.
        training_end_time is the timestamp training COMPLETED.
        training_duration_s is wall-clock time (computational cost).
        """
        tl = self._timelines.get(event_id)
        if tl:
            tl.training_day        = day
            tl.training_start      = start_timestamp
            tl.training_end_time   = end_timestamp
            tl.training_duration_s = duration_s
            tl.train_samples       = n_samples

    def record_validation(
        self,
        event_id:   str,
        day:        Optional[int],
        result:     str,
        start_timestamp: Optional[str] = None,
        end_timestamp:   Optional[str] = None,
        duration_s: Optional[float] = None,
    ) -> None:
        """
        Record validation gate evaluation.

        validation_start is when the gate evaluation began.
        validation_time (= validation_end) is when it completed.
        """
        tl = self._timelines.get(event_id)
        if tl:
            tl.validation_day      = day
            tl.validation_start    = start_timestamp
            tl.validation_time     = end_timestamp
            tl.validation_end_time = end_timestamp
            tl.validation_result   = result
            tl.validation_duration_s = duration_s

    def record_promotion(
        self,
        event_id:  str,
        day:       Optional[int],
        version:   Optional[int] = None,
        timestamp: Optional[str] = None,
    ) -> None:
        """
        Record candidate promotion to production.

        IMPORTANT: Promotion does NOT automatically imply recovery.
        Recovery must be measured separately via record_recovery().
        """
        tl = self._timelines.get(event_id)
        if tl:
            tl.promotion_day    = day
            tl.promotion_time   = timestamp
            tl.promoted_version = version
        log.info(f"[TimelineTracker] Promotion for '{event_id}': day={day}, v={version}")

    def record_rejection(
        self,
        event_id:  str,
        day:       Optional[int],
        timestamp: Optional[str] = None,
    ) -> None:
        """
        Record final rejection (candidate failed the gate, no promotion this cycle).

        rejection_day is distinct from promotion_day.
        A single drift event may have multiple rejection cycles before eventual
        promotion; n_rejected_before_promotion tracks this count.
        """
        tl = self._timelines.get(event_id)
        if tl:
            if tl.rejection_day is None:
                tl.rejection_day  = day
                tl.rejection_time = timestamp
            # Track count of rejections before any promotion
            if tl.n_rejected_before_promotion is None:
                tl.n_rejected_before_promotion = 1
            else:
                tl.n_rejected_before_promotion += 1

    def record_pre_drift_performance(
        self,
        event_id:  str,
        pr_auc:    float,
        recall:    float = 0.0,
        fpr:       float = 0.0,
        f1:        float = 0.0,
        f2:        float = 0.0,
        n_samples: int   = 0,
    ) -> None:
        """Record pre-drift performance metrics (stable window before onset)."""
        ra = self._recoveries.get(event_id)
        if ra:
            ra.pre_drift_pr_auc   = pr_auc
            ra.pre_drift_recall   = recall
            ra.pre_drift_fpr      = fpr
            ra.pre_drift_f1       = f1
            ra.pre_drift_f2       = f2
            ra.pre_drift_window_n = n_samples

    def record_degradation_minimum(
        self,
        event_id:  str,
        pr_auc:    float,
        recall:    float = 0.0,
        fpr:       float = 0.0,
        day:       Optional[int] = None,
    ) -> None:
        """Record the minimum (worst) observed performance during the drift window."""
        ra = self._recoveries.get(event_id)
        if ra:
            ra.min_pr_auc    = pr_auc
            ra.min_recall    = recall
            ra.min_fpr       = fpr
            ra.min_pr_auc_day = day
            ra.compute_degradation()

    def record_recovery(
        self,
        event_id:   str,
        day:        Optional[int],
        pr_auc:     float,
        baseline:   Optional[float] = None,
        recall:     float = 0.0,
        fpr:        float = 0.0,
        n_samples:  int = 0,
        timestamp:  Optional[str] = None,
    ) -> None:
        """
        Record that post-promotion performance has returned to the pre-drift baseline.

        IMPORTANT:
        - Do NOT call this at promotion time.
        - Only call this after the rolling performance metric has been measured
          post-promotion and confirmed to meet the recovery criterion.
        - Recovery criterion: post_adapt_pr_auc >= (baseline - recovery_tolerance)
        """
        tl = self._timelines.get(event_id)
        ra = self._recoveries.get(event_id)
        if tl:
            tl.recovery_day    = day
            tl.recovery_time   = timestamp
            tl.recovery_pr_auc = pr_auc
            tl.baseline_pr_auc = baseline
        if ra:
            ra.post_adapt_pr_auc   = pr_auc
            ra.post_adapt_recall   = recall
            ra.post_adapt_fpr      = fpr
            ra.post_adapt_window_n = n_samples
            if baseline is not None:
                ra.pre_drift_pr_auc = baseline
            ra.compute_recovery()
        log.info(f"[TimelineTracker] Recovery for '{event_id}': day={day}, pr_auc={pr_auc:.4f}")

    def mark_experiment_ended_without_recovery(self, event_id: str) -> None:
        """
        Mark that the experiment ended before recovery was observed.

        Distinguishable from:
        - no promotion: is_promoted() == False
        - no degradation: degradation_pr_auc is None or small
        - recovery never occurred: experiment_ended_without_recovery = True
        """
        tl = self._timelines.get(event_id)
        if tl:
            tl.experiment_ended_without_recovery = True

    def get_timeline(self, event_id: str) -> Optional[DetectionTimeline]:
        return self._timelines.get(event_id)

    def get_recovery(self, event_id: str) -> Optional[RecoveryAnalysis]:
        return self._recoveries.get(event_id)

    def all_summaries(self) -> list[dict]:
        result = []
        for event_id in self._timelines:
            tl_summary = self._timelines[event_id].summary_dict()
            ra_summary = self._recoveries[event_id].summary_dict() if event_id in self._recoveries else {}
            merged = {**tl_summary, **{f"recovery_{k}": v for k, v in ra_summary.items() if k != "event_id"}}
            result.append(merged)
        return result

    def to_dict(self) -> dict:
        return {
            "timelines":  [tl.to_dict() for tl in self._timelines.values()],
            "recoveries": [ra.to_dict() for ra in self._recoveries.values()],
            "summaries":  self.all_summaries(),
        }


# ============================================================
# Helper functions: build_timeline_from_traces
# ============================================================

def build_timeline_from_traces(
    event_id:    str,
    drift_type:  str,
    traces:      list,     # list[DecisionTrace] — avoid circular import
    onset_day:   Optional[int] = None,
    onset_time:  Optional[str] = None,
    description: str = "",
) -> DetectionTimeline:
    """
    Construct a DetectionTimeline from a sequence of DecisionTrace objects.

    This allows post-hoc timeline reconstruction from the adaptation cycle log
    without requiring real-time event emission.

    IMPORTANT:
    - onset_day must be provided from the experiment definition (known injection point).
    - Do NOT infer onset_day from the traces themselves.
    - Only the experiment framework knows when drift was injected.

    Args:
        event_id:    Timeline event identifier.
        drift_type:  "abrupt" | "gradual" | "recurring".
        traces:      List of DecisionTrace objects from LifecycleEventLog.all_traces.
        onset_day:   Known drift injection day (controlled experiment only).
        onset_time:  Known drift injection timestamp (controlled experiment only).
        description: Human-readable description.

    Returns:
        Populated DetectionTimeline. Missing stages remain None.
    """
    tl = DetectionTimeline(
        event_id    = event_id,
        drift_type  = drift_type,
        onset_day   = onset_day,
        onset_time  = onset_time,
        description = description,
    )

    if not traces:
        return tl

    # Find the first trace that detected drift (any channel)
    for trace in traces:
        any_detected = (
            getattr(trace, "data_drift_detected", False)
            or getattr(trace, "pred_drift_detected", False)
            or getattr(trace, "perf_drift_detected", False)
        )
        if any_detected and tl.detection_day is None:
            tl.detection_time    = getattr(trace, "timestamp", None)
            tl.detection_channel = _infer_channel(trace)
            tl.detection_severity = getattr(trace, "severity_level", None)

        # Find the first persistence confirmation
        persistence_any = getattr(trace, "persistence_any", False)
        if persistence_any and tl.persistence_day is None:
            tl.persistence_time = getattr(trace, "timestamp", None)

        # Find the first training decision
        decision = getattr(trace, "decision", "")
        if decision == "train" and tl.decision_day is None:
            tl.decision_time    = getattr(trace, "timestamp", None)
            tl.decision_outcome = "train"
            tl.training_duration_s = getattr(trace, "training_time_s", None)
            tl.train_samples    = getattr(trace, "train_samples", None)
            tl.training_start   = getattr(trace, "timestamp", None)

        # Find first promotion
        outcome = getattr(trace, "lifecycle_outcome", "")
        if outcome == "promoted" and tl.promotion_day is None:
            tl.promotion_time    = getattr(trace, "timestamp", None)
            tl.promoted_version  = getattr(trace, "new_production_version", None)
            tl.validation_result = "PASSED"

        # Find last rejection
        if outcome == "rejected":
            tl.validation_result = "REJECTED"
            tl.rejection_time    = getattr(trace, "timestamp", None)

    return tl


def _infer_channel(trace) -> str:
    """Infer the primary detection channel from a DecisionTrace."""
    data = getattr(trace, "data_drift_detected", False)
    pred = getattr(trace, "pred_drift_detected", False)
    perf = getattr(trace, "perf_drift_detected", False)
    active = [ch for ch, flag in [("data", data), ("prediction", pred), ("performance", perf)] if flag]
    if len(active) > 1:
        return "multi"
    return active[0] if active else "unknown"


# ============================================================
# Helper functions: detect_recovery_from_rolling_history
# ============================================================

def detect_recovery_from_rolling_history(
    rolling_history:    list[dict],
    baseline_pr_auc:    float,
    promotion_n_total:  Optional[int] = None,
    recovery_tolerance: float = 0.02,
    min_window_after:   int   = 200,
) -> Optional[dict]:
    """
    Detect recovery from the rolling metric history after model promotion.

    Scans rolling_history for the FIRST point after promotion where PR-AUC
    returns to within `recovery_tolerance` of `baseline_pr_auc`.

    IMPORTANT:
    - This is a POST-HOC measurement function, not a real-time controller.
    - It does NOT leak future labels into the controller.
    - Recovery is measured from the evaluation perspective (offline analysis).
    - promotion_n_total marks the point after which to look for recovery.
      If None, scans the entire history.

    Args:
        rolling_history:    List of rolling metric dicts (from RollingMetrics.history).
                            Each dict must have 'pr_auc' and 'n_total' keys.
        baseline_pr_auc:    Pre-drift baseline PR-AUC to recover to.
        promotion_n_total:  n_total value from rolling_history at promotion time.
                            Only search for recovery AFTER this point.
        recovery_tolerance: PR-AUC delta tolerance for "full recovery".
        min_window_after:   Minimum number of transactions after promotion before
                            declaring recovery (avoids noise).

    Returns:
        Dict with recovery info, or None if recovery was not detected.
        Keys: n_total, pr_auc, entry (the matching history entry).
    """
    if not rolling_history or baseline_pr_auc is None:
        return None

    recovery_threshold = baseline_pr_auc - recovery_tolerance
    start_n = (promotion_n_total or 0) + min_window_after

    for entry in rolling_history:
        n_total  = entry.get("n_total", 0)
        pr_auc   = entry.get("pr_auc", 0.0)
        if n_total < start_n:
            continue
        if pr_auc >= recovery_threshold:
            return {
                "n_total":  n_total,
                "pr_auc":   pr_auc,
                "entry":    entry,
                "baseline": baseline_pr_auc,
                "threshold": recovery_threshold,
            }

    return None


# ============================================================
# ExperimentTimelineResult
# ============================================================

@dataclass
class ExperimentTimelineResult:
    """
    Structured timeline output for one complete experiment run.

    Aggregates:
    - All DetectionTimeline events (one per drift injection)
    - All RecoveryAnalysis records
    - Summary metrics for research analysis

    Designed to be attached to ExperimentComparison results so that
    experiments E1–E6 and Oracle can produce structured timeline data.
    """
    experiment_name:   str
    drift_scenario:    str
    label_delay_days:  int

    # Per-drift-event timelines (keyed by event_id)
    timelines:   dict[str, DetectionTimeline] = field(default_factory=dict)
    recoveries:  dict[str, RecoveryAnalysis]  = field(default_factory=dict)

    # Experiment-level summary
    n_adaptations_before_recovery: Optional[int]   = None
    n_rejections_before_recovery:  Optional[int]   = None
    total_training_time_s:         Optional[float] = None
    total_adaptation_cost_s:       Optional[float] = None

    def summary_dict(self) -> dict:
        """Machine-readable summary for analysis."""
        tl_summaries = [tl.summary_dict() for tl in self.timelines.values()]
        ra_summaries = [ra.summary_dict() for ra in self.recoveries.values()]
        return {
            "experiment_name":               self.experiment_name,
            "drift_scenario":                self.drift_scenario,
            "label_delay_days":              self.label_delay_days,
            "n_drift_events":                len(self.timelines),
            "n_detected":                    sum(1 for tl in self.timelines.values() if tl.is_detected()),
            "n_promoted":                    sum(1 for tl in self.timelines.values() if tl.is_promoted()),
            "n_rejected":                    sum(1 for tl in self.timelines.values() if tl.is_rejected()),
            "n_recovered":                   sum(1 for tl in self.timelines.values() if tl.is_recovered()),
            "n_adaptations_before_recovery": self.n_adaptations_before_recovery,
            "n_rejections_before_recovery":  self.n_rejections_before_recovery,
            "total_training_time_s":         self.total_training_time_s,
            "timelines":                     tl_summaries,
            "recoveries":                    ra_summaries,
        }

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)
