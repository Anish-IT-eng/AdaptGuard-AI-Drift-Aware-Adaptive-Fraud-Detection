"""
Unit tests — src/adaptation/lifecycle.py
Tests LifecycleEvent, LifecycleEventLog, DecisionTrace, AdaptationCostTracker.
"""

import pytest
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.adaptation.lifecycle import (
    LifecycleEvent,
    LifecycleState,
    LifecycleEventLog,
    DecisionTrace,
    AdaptationCostTracker,
)


# ============================================================
# LifecycleEvent Tests
# ============================================================

class TestLifecycleEvent:
    def test_create_returns_event(self):
        event = LifecycleEvent.create(
            state         = LifecycleState.PROMOTE,
            model_version = 1,
            reason        = "Test promotion",
        )
        assert isinstance(event, LifecycleEvent)

    def test_event_has_id(self):
        event = LifecycleEvent.create(state=LifecycleState.TRAIN)
        assert event.event_id != ""

    def test_event_has_timestamp(self):
        event = LifecycleEvent.create(state=LifecycleState.VALIDATE)
        assert event.timestamp != ""
        assert "T" in event.timestamp  # ISO 8601

    def test_event_state_stored(self):
        event = LifecycleEvent.create(state=LifecycleState.REJECT, reason="gate failed")
        assert event.state == LifecycleState.REJECT

    def test_to_dict_serializable(self):
        event = LifecycleEvent.create(
            state             = LifecycleState.ROLLBACK,
            model_version     = 2,
            candidate_version = 3,
            reason            = "degradation",
            metadata          = {"post_recall": 0.45},
        )
        d = event.to_dict()
        assert isinstance(d, dict)
        assert d["state"] == LifecycleState.ROLLBACK
        assert d["metadata"]["post_recall"] == 0.45

    def test_to_json_valid(self):
        event = LifecycleEvent.create(state=LifecycleState.DEPLOY)
        s = event.to_json()
        parsed = json.loads(s)
        assert parsed["state"] == LifecycleState.DEPLOY


# ============================================================
# LifecycleEventLog Tests
# ============================================================

class TestLifecycleEventLog:
    def test_log_event_appends(self):
        log = LifecycleEventLog()
        log.log_event(state=LifecycleState.TRAIN)
        assert len(log.all_events) == 1

    def test_multiple_events_ordered(self):
        log = LifecycleEventLog()
        log.log_event(state=LifecycleState.TRAIN)
        log.log_event(state=LifecycleState.VALIDATE)
        log.log_event(state=LifecycleState.PROMOTE)
        assert len(log.all_events) == 3
        assert log.all_events[0].state == LifecycleState.TRAIN
        assert log.all_events[2].state == LifecycleState.PROMOTE

    def test_filter_by_state(self):
        log = LifecycleEventLog()
        log.log_event(state=LifecycleState.TRAIN, model_version=1)
        log.log_event(state=LifecycleState.REJECT, model_version=1)
        log.log_event(state=LifecycleState.TRAIN, model_version=2)
        trains = log.get_events(state=LifecycleState.TRAIN)
        assert len(trains) == 2

    def test_filter_by_version(self):
        log = LifecycleEventLog()
        log.log_event(state=LifecycleState.PROMOTE, model_version=5)
        log.log_event(state=LifecycleState.ROLLBACK, model_version=3)
        v5_events = log.get_events(version=5)
        assert len(v5_events) == 1

    def test_summary_contains_counts(self):
        log = LifecycleEventLog()
        log.log_event(state=LifecycleState.TRAIN)
        log.log_event(state=LifecycleState.PROMOTE)
        summary = log.summary()
        assert summary["total_events"] == 2
        assert LifecycleState.TRAIN in summary["event_counts"]

    def test_events_to_dicts_serializable(self):
        log = LifecycleEventLog()
        log.log_event(state=LifecycleState.VALIDATE)
        dicts = log.events_to_dicts()
        assert isinstance(dicts, list)
        assert isinstance(dicts[0], dict)


# ============================================================
# DecisionTrace Tests
# ============================================================

class TestDecisionTrace:
    def test_start_returns_trace(self):
        trace = DecisionTrace.start(production_version=1)
        assert isinstance(trace, DecisionTrace)

    def test_trace_has_id(self):
        trace = DecisionTrace.start(production_version=2)
        assert trace.trace_id != ""

    def test_trace_production_version(self):
        trace = DecisionTrace.start(production_version=3)
        assert trace.production_version == 3

    def test_default_severity_none(self):
        trace = DecisionTrace.start(production_version=1)
        assert trace.severity_level == "NONE"

    def test_to_dict_contains_all_fields(self):
        trace = DecisionTrace.start(production_version=1)
        d = trace.to_dict()
        assert "trace_id" in d
        assert "severity_level" in d
        assert "lifecycle_outcome" in d
        assert "cost_tracker" not in d  # this field belongs to controller, not trace

    def test_to_json_valid(self):
        trace = DecisionTrace.start(production_version=1)
        s = trace.to_json()
        parsed = json.loads(s)
        assert "trace_id" in parsed

    def test_trace_fields_mutable(self):
        trace = DecisionTrace.start(production_version=1)
        trace.severity_level = "HIGH"
        trace.data_drift_detected = True
        trace.decision = "train"
        assert trace.severity_level == "HIGH"
        assert trace.data_drift_detected is True


# ============================================================
# AdaptationCostTracker Tests
# ============================================================

class TestAdaptationCostTracker:
    def test_initial_all_zeros(self):
        tracker = AdaptationCostTracker()
        assert tracker.total_alarms == 0
        assert tracker.challenger_trainings == 0
        assert tracker.promotions == 0
        assert tracker.rejections == 0
        assert tracker.rollbacks == 0

    def test_record_alarm_increments_all(self):
        tracker = AdaptationCostTracker()
        tracker.record_alarm(data_fired=True, pred_fired=True, perf_fired=True)
        assert tracker.data_alarms == 1
        assert tracker.pred_alarms == 1
        assert tracker.perf_alarms == 1
        assert tracker.total_alarms == 1  # still 1 alarm event even if 3 channels

    def test_record_alarm_partial(self):
        tracker = AdaptationCostTracker()
        tracker.record_alarm(data_fired=True)
        tracker.record_alarm(perf_fired=True)
        assert tracker.data_alarms == 1
        assert tracker.perf_alarms == 1
        assert tracker.total_alarms == 2

    def test_persistent_signal_counted(self):
        tracker = AdaptationCostTracker()
        tracker.record_alarm(data_fired=True, persistent=True)
        assert tracker.persistent_signals == 1

    def test_record_training(self):
        tracker = AdaptationCostTracker()
        tracker.record_training(duration_s=2.5, n_samples=500)
        assert tracker.challenger_trainings == 1
        assert tracker.mean_training_time_s == pytest.approx(2.5)
        assert tracker.total_training_time_s == pytest.approx(2.5)

    def test_mean_training_time_multiple(self):
        tracker = AdaptationCostTracker()
        tracker.record_training(1.0, 100)
        tracker.record_training(3.0, 200)
        assert tracker.mean_training_time_s == pytest.approx(2.0)

    def test_record_promotion(self):
        tracker = AdaptationCostTracker()
        tracker.record_promotion()
        assert tracker.promotions == 1

    def test_record_rejection(self):
        tracker = AdaptationCostTracker()
        tracker.record_training(1.0, 100)
        tracker.record_rejection()
        assert tracker.rejections == 1
        assert tracker.rejection_rate == pytest.approx(1.0)

    def test_record_rollback(self):
        tracker = AdaptationCostTracker()
        tracker.record_rollback()
        assert tracker.rollbacks == 1

    def test_update_rate_zero_when_no_alarms(self):
        tracker = AdaptationCostTracker()
        assert tracker.update_rate == 0.0

    def test_rejection_rate_zero_when_no_trainings(self):
        tracker = AdaptationCostTracker()
        assert tracker.rejection_rate == 0.0

    def test_update_rate_computed(self):
        tracker = AdaptationCostTracker()
        tracker.record_alarm(data_fired=True)  # alarm 1
        tracker.record_alarm(perf_fired=True)  # alarm 2
        tracker.record_promotion()             # 1 promotion
        assert tracker.update_rate == pytest.approx(0.5)  # 1/2

    def test_to_dict_serializable(self):
        tracker = AdaptationCostTracker()
        tracker.record_alarm(data_fired=True, persistent=True)
        tracker.record_training(2.0, 300)
        tracker.record_promotion()
        d = tracker.to_dict()
        assert isinstance(d, dict)
        assert "total_alarms" in d
        assert "promotions" in d
        assert "rejection_rate" in d

    def test_inference_latency_recording(self):
        tracker = AdaptationCostTracker()
        tracker.record_inference_latency(1.5)
        tracker.record_inference_latency(2.5)
        assert tracker.mean_inference_latency_ms == pytest.approx(2.0)

    def test_inference_latency_none_when_empty(self):
        tracker = AdaptationCostTracker()
        assert tracker.mean_inference_latency_ms is None
