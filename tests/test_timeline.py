"""
Unit tests — src/evaluation/timeline.py
Tests DetectionTimeline, RecoveryAnalysis, and TimelineTracker.
"""

import pytest
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.evaluation.timeline import (
    DetectionTimeline,
    RecoveryAnalysis,
    TimelineTracker,
)


# ============================================================
# DetectionTimeline Tests
# ============================================================

class TestDetectionTimeline:
    def _make_timeline(self, onset_day: int = 90, detection_day: int = 95,
                       promotion_day: int = 97, recovery_day: int = 100) -> DetectionTimeline:
        return DetectionTimeline(
            event_id       = "E2_abrupt",
            drift_type     = "abrupt",
            onset_day      = onset_day,
            detection_day  = detection_day,
            promotion_day  = promotion_day,
            recovery_day   = recovery_day,
        )

    def test_detection_delay_correct(self):
        tl = self._make_timeline(onset_day=90, detection_day=95)
        assert tl.detection_delay_days() == pytest.approx(5.0)

    def test_detection_delay_zero(self):
        tl = self._make_timeline(onset_day=90, detection_day=90)
        assert tl.detection_delay_days() == pytest.approx(0.0)

    def test_detection_delay_none_when_undetected(self):
        tl = DetectionTimeline(event_id="x", drift_type="abrupt", onset_day=90)
        assert tl.detection_delay_days() is None

    def test_adaptation_delay_correct(self):
        tl = self._make_timeline(detection_day=95, promotion_day=97)
        assert tl.adaptation_delay_days() == pytest.approx(2.0)

    def test_adaptation_delay_none_when_no_promotion(self):
        tl = DetectionTimeline(event_id="x", drift_type="abrupt", detection_day=95)
        assert tl.adaptation_delay_days() is None

    def test_recovery_time_correct(self):
        tl = self._make_timeline(onset_day=90, recovery_day=100)
        assert tl.recovery_time_days() == pytest.approx(10.0)

    def test_recovery_time_none_when_no_recovery(self):
        tl = DetectionTimeline(event_id="x", drift_type="abrupt", onset_day=90)
        assert tl.recovery_time_days() is None

    def test_is_detected_true(self):
        tl = self._make_timeline()
        assert tl.is_detected() is True

    def test_is_detected_false(self):
        tl = DetectionTimeline(event_id="x", drift_type="abrupt")
        assert tl.is_detected() is False

    def test_is_promoted_true(self):
        tl = self._make_timeline()
        assert tl.is_promoted() is True

    def test_is_recovered_false_without_recovery_day(self):
        tl = DetectionTimeline(event_id="x", drift_type="abrupt", onset_day=90)
        assert tl.is_recovered() is False

    def test_summary_dict_has_all_keys(self):
        tl = self._make_timeline()
        d = tl.summary_dict()
        assert "event_id" in d
        assert "detection_delay_days" in d
        assert "adaptation_delay_days" in d
        assert "recovery_time_days" in d

    def test_to_dict_serializable(self):
        tl = self._make_timeline()
        d = tl.to_dict()
        assert isinstance(d, dict)

    def test_to_json_valid(self):
        tl = self._make_timeline()
        s = tl.to_json()
        parsed = json.loads(s)
        assert "event_id" in parsed


# ============================================================
# RecoveryAnalysis Tests
# ============================================================

class TestRecoveryAnalysis:
    def test_compute_degradation(self):
        ra = RecoveryAnalysis(
            event_id         = "E2",
            drift_type       = "abrupt",
            pre_drift_pr_auc = 0.82,
            min_pr_auc       = 0.65,
        )
        ra.compute_degradation()
        assert ra.degradation_pr_auc == pytest.approx(0.17)
        assert ra.degradation_pct    == pytest.approx(0.17 / 0.82 * 100)

    def test_compute_degradation_none_without_values(self):
        ra = RecoveryAnalysis(event_id="x", drift_type="abrupt")
        ra.compute_degradation()
        assert ra.degradation_pr_auc is None

    def test_compute_recovery_full(self):
        ra = RecoveryAnalysis(
            event_id          = "E2",
            drift_type        = "abrupt",
            pre_drift_pr_auc  = 0.80,
            post_adapt_pr_auc = 0.81,
            recovery_tolerance = 0.02,
        )
        ra.compute_recovery()
        assert ra.is_full_recovery is True

    def test_compute_recovery_partial(self):
        ra = RecoveryAnalysis(
            event_id          = "E2",
            drift_type        = "abrupt",
            pre_drift_pr_auc  = 0.80,
            post_adapt_pr_auc = 0.75,  # below pre - 0.02 = 0.78
            recovery_tolerance = 0.02,
        )
        ra.compute_recovery()
        assert ra.is_full_recovery is False

    def test_recovery_pr_auc_delta_positive(self):
        ra = RecoveryAnalysis(
            event_id          = "E2",
            drift_type        = "abrupt",
            pre_drift_pr_auc  = 0.80,
            post_adapt_pr_auc = 0.83,
        )
        ra.compute_recovery()
        assert ra.recovery_pr_auc_delta == pytest.approx(0.03)

    def test_summary_dict_keys(self):
        ra = RecoveryAnalysis(event_id="E2", drift_type="abrupt")
        d = ra.summary_dict()
        assert "event_id" in d
        assert "pre_drift_pr_auc" in d
        assert "is_full_recovery" in d


# ============================================================
# TimelineTracker Tests
# ============================================================

class TestTimelineTracker:
    def _setup_tracker(self) -> TimelineTracker:
        tracker = TimelineTracker()
        tracker.start_event("E2_abrupt", "abrupt", onset_day=90, description="Abrupt drift test")
        return tracker

    def test_start_event_creates_timeline(self):
        tracker = self._setup_tracker()
        tl = tracker.get_timeline("E2_abrupt")
        assert tl is not None
        assert tl.onset_day == 90

    def test_record_detection(self):
        tracker = self._setup_tracker()
        tracker.record_detection("E2_abrupt", day=95, channel="data", severity="HIGH")
        tl = tracker.get_timeline("E2_abrupt")
        assert tl.detection_day == 95
        assert tl.detection_channel == "data"

    def test_record_promotion(self):
        tracker = self._setup_tracker()
        tracker.record_promotion("E2_abrupt", day=97, version=2)
        tl = tracker.get_timeline("E2_abrupt")
        assert tl.promotion_day == 97
        assert tl.promoted_version == 2

    def test_record_recovery(self):
        tracker = self._setup_tracker()
        tracker.record_detection("E2_abrupt", day=95, channel="data")
        tracker.record_promotion("E2_abrupt", day=97, version=2)
        tracker.record_recovery("E2_abrupt", day=100, pr_auc=0.82, baseline=0.80)
        tl = tracker.get_timeline("E2_abrupt")
        ra = tracker.get_recovery("E2_abrupt")
        assert tl.recovery_day == 100
        assert ra.post_adapt_pr_auc == pytest.approx(0.82)

    def test_pre_drift_performance(self):
        tracker = self._setup_tracker()
        tracker.record_pre_drift_performance("E2_abrupt", pr_auc=0.82, recall=0.75, n_samples=5000)
        ra = tracker.get_recovery("E2_abrupt")
        assert ra.pre_drift_pr_auc == pytest.approx(0.82)

    def test_degradation_minimum(self):
        tracker = self._setup_tracker()
        tracker.record_pre_drift_performance("E2_abrupt", pr_auc=0.82)
        tracker.record_degradation_minimum("E2_abrupt", pr_auc=0.60, day=93)
        ra = tracker.get_recovery("E2_abrupt")
        assert ra.degradation_pr_auc == pytest.approx(0.22)

    def test_multiple_events(self):
        tracker = TimelineTracker()
        tracker.start_event("E2", "abrupt", onset_day=90)
        tracker.start_event("E4a", "recurring", onset_day=45)
        tracker.start_event("E4b", "recurring", onset_day=90)
        assert len(tracker._timelines) == 3

    def test_all_summaries_list(self):
        tracker = self._setup_tracker()
        tracker.record_detection("E2_abrupt", day=95, channel="performance")
        summaries = tracker.all_summaries()
        assert isinstance(summaries, list)
        assert len(summaries) == 1
        assert summaries[0]["event_id"] == "E2_abrupt"

    def test_to_dict_serializable(self):
        tracker = self._setup_tracker()
        d = tracker.to_dict()
        assert "timelines" in d
        assert "recoveries" in d
        assert "summaries" in d

    def test_unknown_event_does_not_raise(self):
        tracker = self._setup_tracker()
        # Recording for unknown event should warn but not raise
        tracker.record_detection("nonexistent_event", day=99)

    def test_detection_delay_computed_via_tracker(self):
        tracker = self._setup_tracker()
        tracker.record_detection("E2_abrupt", day=95)
        tl = tracker.get_timeline("E2_abrupt")
        assert tl.detection_delay_days() == pytest.approx(5.0)
