"""
AdaptGuard AI — Phase D Timeline Tests
Tests the full Detection & Recovery Timeline implementation.

Covers all 13 required test categories from Phase D spec:

1.  known drift onset + later detection
2.  zero detection delay
3.  missing onset (natural drift)
4.  missing recovery
5.  rejection path
6.  promotion path
7.  recovery after promotion
8.  no degradation / no recovery requirement
9.  training duration calculation
10. validation duration calculation
11. correct distinction between detection, decision, and adaptation completion
12. delayed-label experiments
13. Oracle/zero-delay reference

Also covers:
- build_timeline_from_traces()
- detect_recovery_from_rolling_history()
- ExperimentTimelineResult
- research integrity (no fabricated timestamps, no leakage)
"""

import pytest
import json
import sys
from pathlib import Path
from dataclasses import asdict

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.evaluation.timeline import (
    DetectionTimeline,
    RecoveryAnalysis,
    TimelineTracker,
    ExperimentTimelineResult,
    build_timeline_from_traces,
    detect_recovery_from_rolling_history,
)


# ============================================================
# Helpers
# ============================================================

def _make_timeline(
    onset_day:      int   = 90,
    detection_day:  int   = 95,
    persistence_day: int  = 96,
    decision_day:   int   = 96,
    training_day:   int   = 97,
    validation_day: int   = 97,
    promotion_day:  int   = 97,
    recovery_day:   int   = 100,
) -> DetectionTimeline:
    return DetectionTimeline(
        event_id        = "E2_abrupt",
        drift_type      = "abrupt",
        onset_day       = onset_day,
        detection_day   = detection_day,
        persistence_day = persistence_day,
        decision_day    = decision_day,
        training_day    = training_day,
        validation_day  = validation_day,
        promotion_day   = promotion_day,
        recovery_day    = recovery_day,
    )


def _make_decision_trace(
    data_drift=False,
    pred_drift=False,
    perf_drift=False,
    persistence_any=False,
    decision="monitor",
    lifecycle_outcome="monitoring",
    training_time_s=None,
    train_samples=None,
    new_production_version=None,
    severity_level="NONE",
):
    """Create a minimal mock DecisionTrace for testing build_timeline_from_traces."""
    class MockTrace:
        pass
    t = MockTrace()
    t.data_drift_detected = data_drift
    t.pred_drift_detected = pred_drift
    t.perf_drift_detected = perf_drift
    t.persistence_any = persistence_any
    t.decision = decision
    t.lifecycle_outcome = lifecycle_outcome
    t.training_time_s = training_time_s
    t.train_samples = train_samples
    t.new_production_version = new_production_version
    t.severity_level = severity_level
    t.timestamp = "2023-04-01T00:00:00+00:00"
    return t


def _make_rolling_history(n_total_values, pr_auc_values):
    """Build a rolling history list from parallel n_total and pr_auc lists."""
    return [
        {"n_total": n, "pr_auc": p}
        for n, p in zip(n_total_values, pr_auc_values)
    ]


# ============================================================
# Category 1: known drift onset + later detection
# ============================================================

class TestKnownDriftOnsetLaterDetection:
    """Test Case 1: drift onset is known; detection occurs later."""

    def test_detection_delay_positive(self):
        tl = _make_timeline(onset_day=90, detection_day=95)
        assert tl.detection_delay_days() == pytest.approx(5.0)

    def test_detection_delay_is_float(self):
        tl = _make_timeline(onset_day=90, detection_day=95)
        assert isinstance(tl.detection_delay_days(), float)

    def test_onset_before_detection(self):
        tl = _make_timeline(onset_day=90, detection_day=95)
        assert tl.detection_day > tl.onset_day

    def test_summary_dict_includes_detection_delay(self):
        tl = _make_timeline(onset_day=90, detection_day=95)
        d = tl.summary_dict()
        assert d["detection_delay_days"] == pytest.approx(5.0)

    def test_confirmation_delay_after_detection(self):
        tl = _make_timeline(onset_day=90, detection_day=95, persistence_day=97)
        # Confirmation delay >= detection delay
        assert tl.confirmation_delay_days() >= tl.detection_delay_days()
        assert tl.confirmation_delay_days() == pytest.approx(7.0)


# ============================================================
# Category 2: zero detection delay
# ============================================================

class TestZeroDetectionDelay:
    """Test Case 2: detection fires at the exact onset day (oracle or immediate detection)."""

    def test_zero_delay_when_detection_equals_onset(self):
        tl = _make_timeline(onset_day=90, detection_day=90)
        assert tl.detection_delay_days() == pytest.approx(0.0)

    def test_zero_delay_is_not_none(self):
        tl = _make_timeline(onset_day=90, detection_day=90)
        assert tl.detection_delay_days() is not None

    def test_zero_delay_is_zero(self):
        tl = _make_timeline(onset_day=90, detection_day=90)
        assert tl.detection_delay_days() == 0.0

    def test_zero_delay_decision_can_still_be_later(self):
        tl = _make_timeline(onset_day=90, detection_day=90, decision_day=92)
        assert tl.detection_delay_days() == pytest.approx(0.0)
        assert tl.decision_delay_days() == pytest.approx(2.0)


# ============================================================
# Category 3: missing onset (natural drift / unknown onset)
# ============================================================

class TestMissingOnset:
    """Test Case 3: onset is not known (natural drift, no ground truth)."""

    def test_detection_delay_none_when_no_onset(self):
        tl = DetectionTimeline(event_id="x", drift_type="natural", detection_day=95)
        assert tl.detection_delay_days() is None

    def test_confirmation_delay_none_when_no_onset(self):
        tl = DetectionTimeline(event_id="x", drift_type="natural",
                               detection_day=95, persistence_day=97)
        assert tl.confirmation_delay_days() is None

    def test_decision_delay_none_when_no_onset(self):
        tl = DetectionTimeline(event_id="x", drift_type="natural",
                               detection_day=95, decision_day=97)
        assert tl.decision_delay_days() is None

    def test_has_known_onset_false(self):
        tl = DetectionTimeline(event_id="x", drift_type="natural")
        assert tl.has_known_onset() is False

    def test_has_known_onset_true(self):
        tl = DetectionTimeline(event_id="x", drift_type="abrupt", onset_day=90)
        assert tl.has_known_onset() is True

    def test_is_detected_still_works_without_onset(self):
        tl = DetectionTimeline(event_id="x", drift_type="natural", detection_day=95)
        assert tl.is_detected() is True

    def test_recovery_time_none_when_no_onset(self):
        tl = DetectionTimeline(event_id="x", drift_type="natural",
                               detection_day=95, recovery_day=100)
        assert tl.recovery_time_days() is None

    def test_tracker_allows_none_onset(self):
        tracker = TimelineTracker()
        # Must NOT fabricate onset — None is the correct representation
        tl = tracker.start_event("natural_event", "natural", onset_day=None)
        assert tl.onset_day is None
        tracker.record_detection("natural_event", day=50, channel="data")
        tl2 = tracker.get_timeline("natural_event")
        assert tl2.detection_delay_days() is None


# ============================================================
# Category 4: missing recovery
# ============================================================

class TestMissingRecovery:
    """Test Case 4: drift detected + promoted but recovery never occurred."""

    def test_recovery_time_none_when_no_recovery_day(self):
        tl = _make_timeline(onset_day=90, detection_day=95, promotion_day=97)
        tl.recovery_day = None  # explicitly missing
        assert tl.recovery_time_days() is None

    def test_is_recovered_false(self):
        tl = DetectionTimeline(event_id="x", drift_type="abrupt", promotion_day=97)
        assert tl.is_recovered() is False

    def test_experiment_ended_without_recovery_flag(self):
        tl = DetectionTimeline(event_id="x", drift_type="abrupt", promotion_day=97)
        tl.experiment_ended_without_recovery = True
        assert tl.experiment_ended_without_recovery is True

    def test_time_from_promotion_to_recovery_none(self):
        tl = DetectionTimeline(event_id="x", drift_type="abrupt", promotion_day=97)
        assert tl.time_from_promotion_to_recovery() is None

    def test_tracker_mark_ended_without_recovery(self):
        tracker = TimelineTracker()
        tracker.start_event("E2", "abrupt", onset_day=90)
        tracker.record_detection("E2", day=95)
        tracker.record_promotion("E2", day=97)
        tracker.mark_experiment_ended_without_recovery("E2")
        tl = tracker.get_timeline("E2")
        assert tl.experiment_ended_without_recovery is True
        assert tl.recovery_day is None

    def test_recovery_analysis_is_full_recovery_none_without_post_adapt(self):
        ra = RecoveryAnalysis(event_id="x", drift_type="abrupt", pre_drift_pr_auc=0.80)
        assert ra.is_full_recovery is None


# ============================================================
# Category 5: rejection path
# ============================================================

class TestRejectionPath:
    """Test Case 5: candidate trained but rejected by validation gate."""

    def test_is_rejected_when_rejection_day_set_and_no_promotion(self):
        tl = DetectionTimeline(event_id="x", drift_type="abrupt",
                               rejection_day=97, promotion_day=None)
        assert tl.is_rejected() is True

    def test_is_rejected_false_when_promoted(self):
        tl = _make_timeline()
        assert tl.is_rejected() is False  # promotion_day is set

    def test_is_promoted_false_when_only_rejected(self):
        tl = DetectionTimeline(event_id="x", drift_type="abrupt", rejection_day=97)
        assert tl.is_promoted() is False

    def test_adaptation_completion_uses_rejection_day(self):
        tl = DetectionTimeline(event_id="x", drift_type="abrupt",
                               onset_day=90, rejection_day=97, promotion_day=None)
        assert tl.adaptation_completion_delay_days() == pytest.approx(7.0)

    def test_tracker_record_rejection(self):
        tracker = TimelineTracker()
        tracker.start_event("E2", "abrupt", onset_day=90)
        tracker.record_detection("E2", day=95, channel="data")
        tracker.record_training("E2", day=97, duration_s=1.2)
        tracker.record_validation("E2", day=97, result="REJECTED")
        tracker.record_rejection("E2", day=97)
        tl = tracker.get_timeline("E2")
        assert tl.rejection_day == 97
        assert tl.is_rejected() is True
        assert tl.is_promoted() is False

    def test_tracker_rejection_count_increments(self):
        tracker = TimelineTracker()
        tracker.start_event("E2", "abrupt", onset_day=90)
        tracker.record_rejection("E2", day=97)
        tracker.record_rejection("E2", day=98)  # second rejection cycle
        tl = tracker.get_timeline("E2")
        assert tl.n_rejected_before_promotion == 2


# ============================================================
# Category 6: promotion path
# ============================================================

class TestPromotionPath:
    """Test Case 6: candidate successfully promoted."""

    def test_is_promoted_true_when_promotion_day_set(self):
        tl = _make_timeline()
        assert tl.is_promoted() is True

    def test_adaptation_delay_correct(self):
        tl = _make_timeline(detection_day=95, promotion_day=97)
        assert tl.adaptation_delay_days() == pytest.approx(2.0)

    def test_adaptation_completion_delay_uses_promotion_day(self):
        tl = _make_timeline(onset_day=90, promotion_day=97)
        assert tl.adaptation_completion_delay_days() == pytest.approx(7.0)

    def test_promotion_does_not_imply_recovery(self):
        """RESEARCH INTEGRITY: promotion != recovery."""
        tl = _make_timeline(promotion_day=97, recovery_day=None)
        tl.recovery_day = None
        assert tl.is_promoted() is True
        assert tl.is_recovered() is False

    def test_tracker_promotion_version_recorded(self):
        tracker = TimelineTracker()
        tracker.start_event("E2", "abrupt", onset_day=90)
        tracker.record_promotion("E2", day=97, version=3)
        tl = tracker.get_timeline("E2")
        assert tl.promoted_version == 3

    def test_promoted_version_in_summary(self):
        tl = _make_timeline(promotion_day=97)
        tl.promoted_version = 3
        d = tl.to_dict()
        assert d["promoted_version"] == 3


# ============================================================
# Category 7: recovery after promotion
# ============================================================

class TestRecoveryAfterPromotion:
    """Test Case 7: model is promoted AND performance actually recovers."""

    def test_is_recovered_true(self):
        tl = _make_timeline(promotion_day=97, recovery_day=100)
        assert tl.is_recovered() is True

    def test_recovery_time_correct(self):
        tl = _make_timeline(onset_day=90, recovery_day=100)
        assert tl.recovery_time_days() == pytest.approx(10.0)

    def test_recovery_delay_equals_recovery_time(self):
        tl = _make_timeline(onset_day=90, recovery_day=100)
        assert tl.recovery_delay_days() == tl.recovery_time_days()

    def test_time_from_promotion_to_recovery(self):
        tl = _make_timeline(promotion_day=97, recovery_day=100)
        assert tl.time_from_promotion_to_recovery() == pytest.approx(3.0)

    def test_recovery_analysis_full_recovery(self):
        ra = RecoveryAnalysis(
            event_id          = "E2",
            drift_type        = "abrupt",
            pre_drift_pr_auc  = 0.80,
            post_adapt_pr_auc = 0.81,
            recovery_tolerance = 0.02,
        )
        ra.compute_recovery()
        assert ra.is_full_recovery is True
        assert ra.recovery_pr_auc_delta == pytest.approx(0.01)

    def test_tracker_recovery_sets_both_timeline_and_analysis(self):
        tracker = TimelineTracker()
        tracker.start_event("E2", "abrupt", onset_day=90)
        tracker.record_detection("E2", day=95)
        tracker.record_promotion("E2", day=97, version=2)
        tracker.record_recovery("E2", day=100, pr_auc=0.82, baseline=0.80)
        tl = tracker.get_timeline("E2")
        ra = tracker.get_recovery("E2")
        assert tl.recovery_day == 100
        assert tl.is_recovered() is True
        assert ra.is_full_recovery is True

    def test_recovery_not_set_at_promotion_time(self):
        """RESEARCH INTEGRITY: must explicitly call record_recovery, not inferred from promotion."""
        tracker = TimelineTracker()
        tracker.start_event("E2", "abrupt", onset_day=90)
        tracker.record_promotion("E2", day=97, version=2)
        # After promotion only, recovery must still be absent
        tl = tracker.get_timeline("E2")
        assert tl.recovery_day is None
        assert tl.is_recovered() is False


# ============================================================
# Category 8: no degradation / no recovery requirement
# ============================================================

class TestNoDegradationNoRecovery:
    """Test Case 8: E1 (stable) — no drift, no adaptation needed, no recovery needed."""

    def test_all_none_on_empty_timeline(self):
        tl = DetectionTimeline(event_id="E1", drift_type="none")
        assert tl.detection_delay_days() is None
        assert tl.confirmation_delay_days() is None
        assert tl.decision_delay_days() is None
        assert tl.recovery_time_days() is None
        assert tl.adaptation_completion_delay_days() is None

    def test_is_detected_false(self):
        tl = DetectionTimeline(event_id="E1", drift_type="none")
        assert tl.is_detected() is False

    def test_is_promoted_false(self):
        tl = DetectionTimeline(event_id="E1", drift_type="none")
        assert tl.is_promoted() is False

    def test_is_recovered_false(self):
        tl = DetectionTimeline(event_id="E1", drift_type="none")
        assert tl.is_recovered() is False

    def test_no_degradation_in_recovery_analysis(self):
        ra = RecoveryAnalysis(event_id="E1", drift_type="none", pre_drift_pr_auc=0.80)
        # If no min_pr_auc is recorded, degradation should stay None
        ra.compute_degradation()
        assert ra.degradation_pr_auc is None
        assert ra.degradation_pct is None

    def test_tracker_e1_stable(self):
        tracker = TimelineTracker()
        tl = tracker.start_event("E1_stable", "none", onset_day=None)
        # No detection, no promotion, no recovery
        assert tl.is_detected() is False
        assert tl.is_promoted() is False


# ============================================================
# Category 9: training duration calculation
# ============================================================

class TestTrainingDurationCalculation:
    """Test Case 9: training duration metrics."""

    def test_training_duration_days_correct(self):
        tl = DetectionTimeline(
            event_id="x", drift_type="abrupt",
            detection_day=95, training_day=97,
        )
        assert tl.training_duration_days() == pytest.approx(2.0)

    def test_training_duration_days_zero(self):
        tl = DetectionTimeline(
            event_id="x", drift_type="abrupt",
            detection_day=95, training_day=95,
        )
        assert tl.training_duration_days() == pytest.approx(0.0)

    def test_training_duration_days_none_when_missing(self):
        tl = DetectionTimeline(event_id="x", drift_type="abrupt", detection_day=95)
        assert tl.training_duration_days() is None

    def test_training_duration_s_stored_separately(self):
        """Wall-clock duration is independent of simulation-day duration."""
        tl = DetectionTimeline(
            event_id="x", drift_type="abrupt",
            detection_day=95, training_day=97,
            training_duration_s=12.3,
        )
        assert tl.training_duration_s == pytest.approx(12.3)
        assert tl.training_duration_days() == pytest.approx(2.0)

    def test_tracker_record_training_captures_duration(self):
        tracker = TimelineTracker()
        tracker.start_event("E2", "abrupt", onset_day=90)
        tracker.record_detection("E2", day=95)
        tracker.record_training("E2", day=97, duration_s=8.5, n_samples=1500)
        tl = tracker.get_timeline("E2")
        assert tl.training_day == 97
        assert tl.training_duration_s == pytest.approx(8.5)
        assert tl.train_samples == 1500

    def test_training_start_end_timestamps_separate(self):
        tracker = TimelineTracker()
        tracker.start_event("E2", "abrupt", onset_day=90)
        tracker.record_training(
            "E2", day=97,
            start_timestamp="2023-01-01T10:00:00Z",
            end_timestamp="2023-01-01T10:00:08Z",
            duration_s=8.0
        )
        tl = tracker.get_timeline("E2")
        assert tl.training_start == "2023-01-01T10:00:00Z"
        assert tl.training_end_time == "2023-01-01T10:00:08Z"


# ============================================================
# Category 10: validation duration calculation
# ============================================================

class TestValidationDurationCalculation:
    """Test Case 10: validation duration metrics."""

    def test_validation_duration_days_correct(self):
        tl = DetectionTimeline(
            event_id="x", drift_type="abrupt",
            training_day=97, validation_day=97,
        )
        # Same day → 0 simulation days elapsed
        assert tl.validation_duration_days() == pytest.approx(0.0)

    def test_validation_duration_days_positive(self):
        tl = DetectionTimeline(
            event_id="x", drift_type="abrupt",
            training_day=97, validation_day=98,
        )
        assert tl.validation_duration_days() == pytest.approx(1.0)

    def test_validation_duration_none_when_missing_training(self):
        tl = DetectionTimeline(
            event_id="x", drift_type="abrupt",
            validation_day=97,
        )
        assert tl.validation_duration_days() is None

    def test_validation_duration_s_separate_from_simulation_days(self):
        tl = DetectionTimeline(
            event_id="x", drift_type="abrupt",
            training_day=97, validation_day=97,
            validation_duration_s=0.05,
        )
        assert tl.validation_duration_s == pytest.approx(0.05)
        assert tl.validation_duration_days() == pytest.approx(0.0)

    def test_tracker_record_validation_captures_timestamps(self):
        tracker = TimelineTracker()
        tracker.start_event("E2", "abrupt", onset_day=90)
        tracker.record_training("E2", day=97)
        tracker.record_validation(
            "E2", day=97, result="PASSED",
            start_timestamp="2023-01-01T10:00:08Z",
            end_timestamp="2023-01-01T10:00:09Z",
            duration_s=1.0
        )
        tl = tracker.get_timeline("E2")
        assert tl.validation_start == "2023-01-01T10:00:08Z"
        assert tl.validation_end_time == "2023-01-01T10:00:09Z"
        assert tl.validation_duration_s == pytest.approx(1.0)


# ============================================================
# Category 11: correct distinction between detection, decision, adaptation completion
# ============================================================

class TestDistinctionBetweenStages:
    """
    Test Case 11: verify detection != decision != adaptation completion.

    RESEARCH INTEGRITY:
        drift onset         != first signal (detection)
        first signal        != persistence confirmed
        persistence         != adaptation decision
        adaptation decision != model promotion
        promotion           != recovery
    """

    def test_detection_before_persistence(self):
        tl = _make_timeline(detection_day=95, persistence_day=97)
        assert tl.detection_delay_days() < tl.confirmation_delay_days()

    def test_persistence_before_decision(self):
        tl = _make_timeline(onset_day=90, detection_day=95,
                            persistence_day=97, decision_day=97)
        cd = tl.confirmation_delay_days()
        dd = tl.decision_delay_days()
        assert cd is not None
        assert dd is not None
        assert cd <= dd

    def test_decision_before_promotion(self):
        tl = _make_timeline(onset_day=90, decision_day=96, promotion_day=97)
        assert tl.decision_delay_days() < tl.adaptation_completion_delay_days()

    def test_all_delays_distinct(self):
        tl = _make_timeline(onset_day=90, detection_day=93,
                            persistence_day=95, decision_day=95,
                            training_day=96, validation_day=96,
                            promotion_day=96, recovery_day=102)
        det = tl.detection_delay_days()
        conf = tl.confirmation_delay_days()
        dec = tl.decision_delay_days()
        comp = tl.adaptation_completion_delay_days()
        rec = tl.recovery_time_days()
        assert det == pytest.approx(3.0)
        assert conf == pytest.approx(5.0)
        assert dec == pytest.approx(5.0)
        assert comp == pytest.approx(6.0)
        assert rec == pytest.approx(12.0)

    def test_adaptation_completion_uses_promotion_not_detection(self):
        tl = _make_timeline(onset_day=90, detection_day=95, promotion_day=98)
        assert tl.adaptation_completion_delay_days() == pytest.approx(8.0)
        assert tl.detection_delay_days() == pytest.approx(5.0)
        assert tl.adaptation_completion_delay_days() != tl.detection_delay_days()

    def test_summary_dict_has_all_distinct_fields(self):
        tl = _make_timeline()
        d = tl.summary_dict()
        assert "detection_delay_days" in d
        assert "confirmation_delay_days" in d
        assert "decision_delay_days" in d
        assert "adaptation_completion_delay_days" in d
        assert "adaptation_delay_days" in d
        assert "training_duration_days" in d
        assert "validation_duration_days" in d
        assert "recovery_time_days" in d
        assert "time_from_promotion_to_recovery" in d

    def test_tracker_records_persistence_separately_from_detection(self):
        tracker = TimelineTracker()
        tracker.start_event("E2", "abrupt", onset_day=90)
        tracker.record_detection("E2", day=95, channel="data")
        tracker.record_persistence("E2", day=97)
        tl = tracker.get_timeline("E2")
        assert tl.detection_day == 95
        assert tl.persistence_day == 97
        # These are distinct values
        assert tl.detection_day != tl.persistence_day


# ============================================================
# Category 12: delayed-label experiments
# ============================================================

class TestDelayedLabelExperiments:
    """Test Case 12: E5 delayed-label experiment timeline handling."""

    def test_timeline_created_for_each_delay_condition(self):
        """Each delay condition (0d, 1d, 3d, 7d) should produce separate timelines."""
        trackers = {}
        for delay in [0, 1, 3, 7]:
            t = TimelineTracker()
            t.start_event(f"E5_delay{delay}", "abrupt", onset_day=90)
            trackers[delay] = t

        # Each tracker is independent
        for delay, tracker in trackers.items():
            tl = tracker.get_timeline(f"E5_delay{delay}")
            assert tl is not None
            assert tl.onset_day == 90

    def test_detection_day_independent_of_label_delay_in_timeline(self):
        """The timeline itself doesn't know about label delay — that's experiment config."""
        tl = DetectionTimeline(event_id="E5", drift_type="abrupt",
                               onset_day=90, detection_day=98)
        # Detection delay is a pure simulation measurement
        assert tl.detection_delay_days() == pytest.approx(8.0)

    def test_oracle_zero_delay_represented_as_timeline(self):
        """Oracle (0-day delay) should have the smallest detection delay."""
        tl_oracle = DetectionTimeline(event_id="E5_oracle",
                                      drift_type="abrupt",
                                      onset_day=90, detection_day=91)
        tl_delayed = DetectionTimeline(event_id="E5_3d",
                                       drift_type="abrupt",
                                       onset_day=90, detection_day=95)
        assert tl_oracle.detection_delay_days() < tl_delayed.detection_delay_days()

    def test_experiment_timeline_result_tracks_label_delay(self):
        result = ExperimentTimelineResult(
            experiment_name  = "e5_delay_3d",
            drift_scenario   = "abrupt",
            label_delay_days = 3,
        )
        assert result.label_delay_days == 3


# ============================================================
# Category 13: Oracle/zero-delay reference
# ============================================================

class TestOracleZeroDelayReference:
    """Test Case 13: Oracle (0-day label delay) reference experiment."""

    def test_oracle_has_zero_label_delay(self):
        result = ExperimentTimelineResult(
            experiment_name  = "oracle",
            drift_scenario   = "abrupt",
            label_delay_days = 0,
        )
        assert result.label_delay_days == 0

    def test_oracle_onset_detection_on_same_or_next_day(self):
        """Oracle should detect drift almost immediately (zero label delay)."""
        tl_oracle = DetectionTimeline(
            event_id       = "oracle_E2",
            drift_type     = "abrupt",
            onset_day      = 90,
            detection_day  = 90,
        )
        assert tl_oracle.detection_delay_days() == pytest.approx(0.0)

    def test_oracle_vs_3day_delay_comparison(self):
        """Research measure: oracle detection delay should be <= 3-day delayed detection."""
        oracle = DetectionTimeline(event_id="oracle", drift_type="abrupt",
                                   onset_day=90, detection_day=91)
        delayed = DetectionTimeline(event_id="3d", drift_type="abrupt",
                                    onset_day=90, detection_day=96)
        assert oracle.detection_delay_days() <= delayed.detection_delay_days()


# ============================================================
# build_timeline_from_traces()
# ============================================================

class TestBuildTimelineFromTraces:
    """Tests for the trace-to-timeline reconstruction utility."""

    def test_empty_traces_returns_empty_timeline(self):
        tl = build_timeline_from_traces(
            event_id="x", drift_type="abrupt", traces=[], onset_day=90
        )
        assert tl.event_id == "x"
        assert tl.onset_day == 90
        assert tl.detection_day is None
        assert tl.promotion_day is None

    def test_no_drift_detected_stays_none(self):
        traces = [_make_decision_trace(decision="monitor", lifecycle_outcome="monitoring")]
        tl = build_timeline_from_traces("x", "abrupt", traces, onset_day=90)
        assert tl.detection_day is None

    def test_drift_detected_trace_sets_detection(self):
        traces = [
            _make_decision_trace(data_drift=True, persistence_any=True,
                                 decision="train", lifecycle_outcome="promoted",
                                 new_production_version=2),
        ]
        tl = build_timeline_from_traces("x", "abrupt", traces, onset_day=90)
        assert tl.detection_time is not None

    def test_promotion_in_trace_sets_promotion_time(self):
        traces = [
            _make_decision_trace(perf_drift=True, persistence_any=True,
                                 decision="train", lifecycle_outcome="promoted",
                                 new_production_version=3),
        ]
        tl = build_timeline_from_traces("x", "abrupt", traces, onset_day=90)
        assert tl.promotion_time is not None
        assert tl.promoted_version == 3

    def test_rejection_trace_sets_validation_result(self):
        traces = [
            _make_decision_trace(perf_drift=True, persistence_any=True,
                                 decision="train", lifecycle_outcome="rejected"),
        ]
        tl = build_timeline_from_traces("x", "abrupt", traces, onset_day=90)
        assert tl.validation_result == "REJECTED"
        assert tl.rejection_time is not None

    def test_onset_day_from_argument_not_traces(self):
        """RESEARCH INTEGRITY: onset_day must come from experiment config, not inferred from traces."""
        traces = [_make_decision_trace(data_drift=True, decision="monitor")]
        tl = build_timeline_from_traces("x", "abrupt", traces, onset_day=90)
        assert tl.onset_day == 90

    def test_no_onset_stays_none(self):
        traces = [_make_decision_trace(data_drift=True, decision="monitor")]
        tl = build_timeline_from_traces("x", "natural", traces, onset_day=None)
        assert tl.onset_day is None

    def test_channel_inferred_from_trace(self):
        traces = [
            _make_decision_trace(pred_drift=True, decision="monitor"),
        ]
        tl = build_timeline_from_traces("x", "abrupt", traces, onset_day=90)
        assert tl.detection_channel in ("prediction", None, "multi", "unknown")


# ============================================================
# detect_recovery_from_rolling_history()
# ============================================================

class TestDetectRecoveryFromRollingHistory:
    """Tests for post-hoc recovery detection from rolling PR-AUC history."""

    def test_returns_none_on_empty_history(self):
        result = detect_recovery_from_rolling_history([], baseline_pr_auc=0.80)
        assert result is None

    def test_returns_none_when_no_recovery_above_threshold(self):
        history = _make_rolling_history(
            n_total_values=[200, 300, 400, 500],
            pr_auc_values=[0.60, 0.62, 0.63, 0.64],  # never reaches 0.78 (0.80 - 0.02)
        )
        result = detect_recovery_from_rolling_history(
            history, baseline_pr_auc=0.80, recovery_tolerance=0.02
        )
        assert result is None

    def test_detects_recovery_when_above_threshold(self):
        history = _make_rolling_history(
            n_total_values=[200, 300, 400, 500, 600],
            pr_auc_values=[0.60, 0.63, 0.77, 0.79, 0.81],
        )
        result = detect_recovery_from_rolling_history(
            history, baseline_pr_auc=0.80, recovery_tolerance=0.02,
            min_window_after=0,
        )
        assert result is not None
        assert result["pr_auc"] >= 0.78

    def test_ignores_points_before_min_window(self):
        """Only checks recovery AFTER min_window_after transactions."""
        history = _make_rolling_history(
            n_total_values=[100, 200, 300, 400, 500],
            pr_auc_values=[0.82, 0.82, 0.62, 0.63, 0.82],
        )
        result = detect_recovery_from_rolling_history(
            history, baseline_pr_auc=0.80,
            promotion_n_total=100,
            min_window_after=250,  # skip n_total < 350
            recovery_tolerance=0.02,
        )
        # n_total=100+250=350, so first valid is n_total=400 (pr_auc=0.63, not recovery)
        # then n_total=500 (pr_auc=0.82, recovery)
        assert result is not None
        assert result["n_total"] == 500

    def test_returns_first_recovery_point(self):
        history = _make_rolling_history(
            n_total_values=[300, 400, 500],
            pr_auc_values=[0.79, 0.82, 0.85],  # first recovery at 400
        )
        result = detect_recovery_from_rolling_history(
            history, baseline_pr_auc=0.80, recovery_tolerance=0.02,
            min_window_after=0,
        )
        assert result is not None
        assert result["n_total"] == 300  # first valid point ≥ 0.78

    def test_returns_none_when_baseline_is_none(self):
        history = _make_rolling_history([200, 300], [0.82, 0.83])
        result = detect_recovery_from_rolling_history(history, baseline_pr_auc=None)
        assert result is None


# ============================================================
# RecoveryAnalysis — extended metrics
# ============================================================

class TestRecoveryAnalysisExtended:
    """Tests for extended RecoveryAnalysis with f1/f2/fpr."""

    def test_pre_drift_fpr_stored(self):
        ra = RecoveryAnalysis(event_id="x", drift_type="abrupt",
                              pre_drift_fpr=0.03)
        assert ra.pre_drift_fpr == pytest.approx(0.03)

    def test_pre_drift_f1_stored(self):
        ra = RecoveryAnalysis(event_id="x", drift_type="abrupt",
                              pre_drift_f1=0.75)
        assert ra.pre_drift_f1 == pytest.approx(0.75)

    def test_tracker_record_pre_drift_extended(self):
        tracker = TimelineTracker()
        tracker.start_event("E2", "abrupt", onset_day=90)
        tracker.record_pre_drift_performance(
            "E2", pr_auc=0.82, recall=0.70, fpr=0.03, f1=0.74, f2=0.72
        )
        ra = tracker.get_recovery("E2")
        assert ra.pre_drift_recall == pytest.approx(0.70)
        assert ra.pre_drift_fpr == pytest.approx(0.03)
        assert ra.pre_drift_f1 == pytest.approx(0.74)

    def test_partial_recovery_below_tolerance(self):
        ra = RecoveryAnalysis(
            event_id          = "E2",
            drift_type        = "abrupt",
            pre_drift_pr_auc  = 0.80,
            post_adapt_pr_auc = 0.70,
            recovery_tolerance = 0.02,
        )
        ra.compute_recovery()
        assert ra.is_full_recovery is False

    def test_recovery_tolerance_configurable(self):
        """Recovery criterion must be configurable."""
        ra_strict = RecoveryAnalysis(
            event_id          = "E2",
            drift_type        = "abrupt",
            pre_drift_pr_auc  = 0.80,
            post_adapt_pr_auc = 0.79,
            recovery_tolerance = 0.005,   # strict: within 0.5%
        )
        ra_strict.compute_recovery()
        assert ra_strict.is_full_recovery is False

        ra_lenient = RecoveryAnalysis(
            event_id          = "E2",
            drift_type        = "abrupt",
            pre_drift_pr_auc  = 0.80,
            post_adapt_pr_auc = 0.79,
            recovery_tolerance = 0.02,    # lenient: within 2%
        )
        ra_lenient.compute_recovery()
        assert ra_lenient.is_full_recovery is True

    def test_recovery_tolerance_on_tracker(self):
        tracker = TimelineTracker()
        tracker.start_event("E2", "abrupt", onset_day=90, recovery_tolerance=0.05)
        ra = tracker.get_recovery("E2")
        assert ra.recovery_tolerance == pytest.approx(0.05)


# ============================================================
# ExperimentTimelineResult
# ============================================================

class TestExperimentTimelineResult:
    """Tests for the experiment-level timeline container."""

    def test_summary_dict_has_required_keys(self):
        result = ExperimentTimelineResult(
            experiment_name  = "e2_abrupt",
            drift_scenario   = "abrupt",
            label_delay_days = 3,
        )
        d = result.summary_dict()
        assert "experiment_name" in d
        assert "n_drift_events" in d
        assert "n_detected" in d
        assert "n_promoted" in d
        assert "n_rejected" in d
        assert "n_recovered" in d

    def test_summary_counts_correct(self):
        tl1 = DetectionTimeline(event_id="E4a", drift_type="recurring",
                                onset_day=45, detection_day=48, promotion_day=50, recovery_day=55)
        tl2 = DetectionTimeline(event_id="E4b", drift_type="recurring",
                                onset_day=90, detection_day=93)
        result = ExperimentTimelineResult(
            experiment_name  = "e4_recurring",
            drift_scenario   = "recurring",
            label_delay_days = 3,
            timelines        = {"E4a": tl1, "E4b": tl2},
        )
        d = result.summary_dict()
        assert d["n_drift_events"] == 2
        assert d["n_detected"] == 2
        assert d["n_promoted"] == 1
        assert d["n_recovered"] == 1

    def test_to_json_serializable(self):
        result = ExperimentTimelineResult(
            experiment_name  = "e1_stable",
            drift_scenario   = "none",
            label_delay_days = 3,
        )
        s = result.to_json()
        parsed = json.loads(s)
        assert "experiment_name" in parsed


# ============================================================
# Research Integrity Checks
# ============================================================

class TestResearchIntegrity:
    """
    Explicit checks to verify Phase D does not introduce data leakage
    or fabricated timestamps.
    """

    def test_onset_day_none_by_default(self):
        """If no onset specified, it must be None — not fabricated."""
        tl = DetectionTimeline(event_id="x", drift_type="abrupt")
        assert tl.onset_day is None

    def test_recovery_requires_explicit_call(self):
        """Recovery cannot be inferred from promotion — must be explicitly called."""
        tracker = TimelineTracker()
        tracker.start_event("E2", "abrupt", onset_day=90)
        tracker.record_promotion("E2", day=97)
        tl = tracker.get_timeline("E2")
        # Promotion alone must NOT set recovery_day
        assert tl.recovery_day is None
        assert tl.is_recovered() is False

    def test_detection_delay_not_measured_from_detection(self):
        """Detection delay = onset → detection, NOT from detection → detection."""
        tl = DetectionTimeline(event_id="x", drift_type="abrupt",
                               onset_day=90, detection_day=95)
        # detection_delay_days() must use onset_day, not detection_day as base
        assert tl.detection_delay_days() == pytest.approx(5.0)
        assert tl.detection_delay_days() != pytest.approx(0.0)

    def test_build_timeline_from_traces_does_not_fabricate_onset(self):
        """onset_day must come from experiment definition, not from trace content."""
        traces = [_make_decision_trace(data_drift=True, decision="train",
                                       lifecycle_outcome="promoted")]
        tl_with_onset = build_timeline_from_traces("x", "abrupt", traces, onset_day=90)
        tl_no_onset   = build_timeline_from_traces("x", "natural", traces, onset_day=None)
        assert tl_with_onset.onset_day == 90
        assert tl_no_onset.onset_day is None

    def test_promotion_does_not_equal_recovery(self):
        """EXPLICIT: is_promoted() True does not imply is_recovered() True."""
        tl = _make_timeline()
        tl.recovery_day = None  # force no recovery
        assert tl.is_promoted() is True
        assert tl.is_recovered() is False

    def test_missing_metrics_are_none_not_zero(self):
        """Unavailable values must be None, not fabricated as 0."""
        tl = DetectionTimeline(event_id="x", drift_type="abrupt")
        assert tl.detection_delay_days() is None
        assert tl.confirmation_delay_days() is None
        assert tl.decision_delay_days() is None
        assert tl.adaptation_completion_delay_days() is None
        assert tl.recovery_time_days() is None
        assert tl.training_duration_days() is None
        assert tl.validation_duration_days() is None

    def test_summary_dict_preserves_none_values(self):
        """None values must appear as None in summary, not 0 or empty string."""
        tl = DetectionTimeline(event_id="x", drift_type="abrupt")
        d = tl.summary_dict()
        assert d["detection_delay_days"] is None
        assert d["recovery_time_days"] is None


# ============================================================
# Backward Compatibility: Existing API still works
# ============================================================

class TestBackwardCompatibility:
    """Ensure existing test_timeline.py API still functions after Phase D enhancements."""

    def test_adaptation_delay_days_still_works(self):
        tl = _make_timeline(detection_day=95, promotion_day=97)
        assert tl.adaptation_delay_days() == pytest.approx(2.0)

    def test_recovery_time_days_still_works(self):
        tl = _make_timeline(onset_day=90, recovery_day=100)
        assert tl.recovery_time_days() == pytest.approx(10.0)

    def test_tracker_start_event_still_works(self):
        tracker = TimelineTracker()
        tl = tracker.start_event("E2_abrupt", "abrupt", onset_day=90)
        assert tl.onset_day == 90

    def test_all_summaries_still_returns_list(self):
        tracker = TimelineTracker()
        tracker.start_event("E2", "abrupt", onset_day=90)
        tracker.record_detection("E2", day=95, channel="performance")
        summaries = tracker.all_summaries()
        assert isinstance(summaries, list)
        assert len(summaries) == 1

    def test_to_dict_still_serializable(self):
        tracker = TimelineTracker()
        tracker.start_event("E2", "abrupt", onset_day=90)
        d = tracker.to_dict()
        assert "timelines" in d
        assert "recoveries" in d
        assert "summaries" in d

    def test_json_roundtrip(self):
        tl = _make_timeline()
        s = tl.to_json()
        parsed = json.loads(s)
        assert parsed["event_id"] == "E2_abrupt"
        assert parsed["onset_day"] == 90
