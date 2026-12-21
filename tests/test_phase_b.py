"""
Phase B Test Suite — Decision Trace + Lifecycle Events + Adaptation Cost

Covers the 18 required items from the Phase B specification plus additional
integration cases. All tests are isolated and do not depend on the full
streaming pipeline to avoid slow test times.
"""

import json
import pytest
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.adaptation.lifecycle import (
    DecisionTrace,
    LifecycleEvent,
    LifecycleEventLog,
    LifecycleState,
    AdaptationCostTracker,
)
from src.models.registry import ModelRegistry
from src.utils.mlflow_tracker import MlflowTracker, reset_tracker


# ============================================================
# Helpers
# ============================================================

def _make_model():
    X = np.random.rand(80, 3)
    y = (np.random.rand(80) > 0.5).astype(int)
    m = LogisticRegression(max_iter=200)
    m.fit(X, y)
    return m


def _noop_tracker() -> MlflowTracker:
    """Return a no-op MlflowTracker (MLflow disabled)."""
    return MlflowTracker(enabled=False)


# ============================================================
# 1. DecisionTrace creation
# ============================================================

class TestDecisionTraceCreation:
    def test_start_creates_trace_with_id(self):
        trace = DecisionTrace.start(production_version=1)
        assert trace.trace_id
        assert len(trace.trace_id) > 0

    def test_start_stores_production_version(self):
        trace = DecisionTrace.start(production_version=7)
        assert trace.production_version == 7

    def test_start_sets_timestamp(self):
        trace = DecisionTrace.start(production_version=1)
        assert "T" in trace.timestamp  # ISO 8601

    def test_start_defaults_severity_none(self):
        trace = DecisionTrace.start(production_version=1)
        assert trace.severity_level == "NONE"

    def test_start_defaults_outcome_monitoring(self):
        trace = DecisionTrace.start(production_version=1)
        assert trace.lifecycle_outcome == "monitoring"

    def test_start_defaults_decision_monitor(self):
        trace = DecisionTrace.start(production_version=1)
        assert trace.decision == "monitor"


# ============================================================
# 2. DecisionTrace JSON serialization
# ============================================================

class TestDecisionTraceJSON:
    def test_to_dict_is_dict(self):
        trace = DecisionTrace.start(production_version=1)
        assert isinstance(trace.to_dict(), dict)

    def test_to_json_is_valid_json(self):
        trace = DecisionTrace.start(production_version=1)
        parsed = json.loads(trace.to_json())
        assert "trace_id" in parsed

    def test_to_json_includes_severity(self):
        trace = DecisionTrace.start(production_version=1)
        trace.severity_level = "HIGH"
        trace.severity_score = 0.85
        d = json.loads(trace.to_json())
        assert d["severity_level"] == "HIGH"
        assert abs(d["severity_score"] - 0.85) < 1e-9

    def test_to_json_includes_drift_signals(self):
        trace = DecisionTrace.start(production_version=1)
        trace.data_drift_detected = True
        trace.max_psi = 1.23
        d = json.loads(trace.to_json())
        assert d["data_drift_detected"] is True
        assert abs(d["max_psi"] - 1.23) < 1e-6

    def test_to_json_includes_validation_result(self):
        trace = DecisionTrace.start(production_version=2)
        trace.validation_result = "REJECTED"
        trace.rejection_reason  = "PR-AUC insufficient"
        d = json.loads(trace.to_json())
        assert d["validation_result"] == "REJECTED"
        assert d["rejection_reason"] == "PR-AUC insufficient"

    def test_all_fields_json_serializable(self):
        trace = DecisionTrace.start(production_version=1)
        trace.training_time_s = 0.52
        trace.challenger_version = 3
        trace.challenger_pr_auc = 0.71
        trace.production_pr_auc = 0.68
        trace.challenger_recall  = 0.65
        trace.challenger_fpr     = 0.08
        trace.lifecycle_outcome  = "promoted"
        # Should not raise
        s = json.dumps(trace.to_dict(), default=str)
        parsed = json.loads(s)
        assert parsed["lifecycle_outcome"] == "promoted"


# ============================================================
# 3. Missing optional fields
# ============================================================

class TestDecisionTraceMissingFields:
    def test_challenger_version_defaults_none(self):
        trace = DecisionTrace.start(production_version=1)
        assert trace.challenger_version is None

    def test_training_time_defaults_none(self):
        trace = DecisionTrace.start(production_version=1)
        assert trace.training_time_s is None

    def test_validation_result_defaults_none(self):
        trace = DecisionTrace.start(production_version=1)
        assert trace.validation_result is None

    def test_rejection_reason_defaults_none(self):
        trace = DecisionTrace.start(production_version=1)
        assert trace.rejection_reason is None

    def test_none_fields_serialize_cleanly(self):
        trace = DecisionTrace.start(production_version=None)
        d = json.loads(trace.to_json())
        assert d["production_version"] is None
        assert d["challenger_version"] is None


# ============================================================
# 4. LifecycleEventLog — event ordering and emission
# ============================================================

class TestLifecycleEventOrdering:
    def test_events_appended_in_order(self):
        elog = LifecycleEventLog()
        elog.log_event(LifecycleState.TRAIN)
        elog.log_event(LifecycleState.VALIDATE)
        elog.log_event(LifecycleState.PROMOTE)
        events = elog.all_events
        assert events[0].state == LifecycleState.TRAIN
        assert events[1].state == LifecycleState.VALIDATE
        assert events[2].state == LifecycleState.PROMOTE

    def test_traces_appended_in_order(self):
        elog = LifecycleEventLog()
        t1 = DecisionTrace.start(production_version=1)
        t1.lifecycle_outcome = "monitoring"
        t2 = DecisionTrace.start(production_version=1)
        t2.lifecycle_outcome = "promoted"
        elog.append_trace(t1)
        elog.append_trace(t2)
        traces = elog.all_traces
        assert traces[0].lifecycle_outcome == "monitoring"
        assert traces[1].lifecycle_outcome == "promoted"


# ============================================================
# 5. TRAIN event
# ============================================================

class TestTrainEvent:
    def test_train_event_logged(self):
        elog = LifecycleEventLog()
        elog.log_event(
            state         = LifecycleState.TRAIN,
            model_version = 1,
            reason        = "Severity=MEDIUM Score=0.5",
        )
        assert len(elog.get_events(state=LifecycleState.TRAIN)) == 1

    def test_train_event_has_model_version(self):
        elog = LifecycleEventLog()
        elog.log_event(state=LifecycleState.TRAIN, model_version=5)
        e = elog.get_events(state=LifecycleState.TRAIN)[0]
        assert e.model_version == 5

    def test_train_event_serializable(self):
        elog = LifecycleEventLog()
        elog.log_event(state=LifecycleState.TRAIN, reason="drift detected")
        d = elog.events_to_dicts()
        assert isinstance(d[0], dict)
        assert d[0]["state"] == LifecycleState.TRAIN


# ============================================================
# 6. VALIDATE event
# ============================================================

class TestValidateEvent:
    def test_validate_event_has_candidate_version(self):
        elog = LifecycleEventLog()
        elog.log_event(
            state             = LifecycleState.VALIDATE,
            model_version     = 1,
            candidate_version = 2,
            reason            = "Gate evaluation",
        )
        e = elog.get_events(state=LifecycleState.VALIDATE)[0]
        assert e.candidate_version == 2

    def test_validate_event_in_log(self):
        elog = LifecycleEventLog()
        elog.log_event(LifecycleState.VALIDATE, model_version=1)
        assert len(elog.all_events) == 1


# ============================================================
# 7. REJECT event (candidate never reached production)
# ============================================================

class TestRejectEvent:
    def test_reject_event_logged(self):
        elog = LifecycleEventLog()
        elog.log_event(
            state             = LifecycleState.REJECT,
            model_version     = 1,
            candidate_version = 2,
            reason            = "PR-AUC insufficient",
        )
        rejects = elog.get_events(state=LifecycleState.REJECT)
        assert len(rejects) == 1

    def test_reject_event_has_reason(self):
        elog = LifecycleEventLog()
        elog.log_event(
            state  = LifecycleState.REJECT,
            reason = "FPR above ceiling",
        )
        e = elog.get_events(state=LifecycleState.REJECT)[0]
        assert "FPR" in e.reason

    def test_reject_event_serializable(self):
        elog = LifecycleEventLog()
        elog.log_event(
            state             = LifecycleState.REJECT,
            model_version     = 1,
            candidate_version = 3,
            reason            = "gate failed",
        )
        d = json.loads(elog.all_events[0].to_json())
        assert d["state"] == LifecycleState.REJECT


# ============================================================
# 8. PROMOTE event
# ============================================================

class TestPromoteEvent:
    def test_promote_event_logged(self):
        elog = LifecycleEventLog()
        elog.log_event(
            state             = LifecycleState.PROMOTE,
            model_version     = 1,
            candidate_version = 2,
            reason            = "Validation passed: pr_auc=0.82",
        )
        promotes = elog.get_events(state=LifecycleState.PROMOTE)
        assert len(promotes) == 1

    def test_promote_event_has_metadata(self):
        elog = LifecycleEventLog()
        elog.log_event(
            state    = LifecycleState.PROMOTE,
            metadata = {"challenger_pr_auc": 0.82, "challenger_recall": 0.74},
        )
        e = elog.all_events[0]
        assert e.metadata["challenger_pr_auc"] == pytest.approx(0.82)


# ============================================================
# 9. ROLLBACK event (distinct from REJECT)
# ============================================================

class TestRollbackEvent:
    def test_rollback_event_logged(self):
        elog = LifecycleEventLog()
        elog.log_event(
            state         = LifecycleState.ROLLBACK,
            model_version = 1,
            reason        = "Post-deployment recall degradation: 0.42",
            metadata      = {"post_deploy_recall": 0.42},
        )
        rollbacks = elog.get_events(state=LifecycleState.ROLLBACK)
        assert len(rollbacks) == 1

    def test_rollback_has_restored_version(self):
        elog = LifecycleEventLog()
        elog.log_event(
            state         = LifecycleState.ROLLBACK,
            model_version = 1,
        )
        e = elog.get_events(state=LifecycleState.ROLLBACK)[0]
        assert e.model_version == 1


# ============================================================
# 10. Rejection does NOT trigger rollback
# ============================================================

class TestRejectNotRollback:
    def test_reject_does_not_add_rollback_event(self):
        elog = LifecycleEventLog()
        elog.log_event(LifecycleState.TRAIN, model_version=1)
        elog.log_event(LifecycleState.VALIDATE, model_version=1, candidate_version=2)
        elog.log_event(LifecycleState.REJECT, model_version=1, candidate_version=2)
        rollbacks = elog.get_events(state=LifecycleState.ROLLBACK)
        assert len(rollbacks) == 0

    def test_reject_production_version_unchanged(self, tmp_path):
        reg = ModelRegistry(models_dir=str(tmp_path))
        m = _make_model()
        v1 = reg.register(m, "prod", "2023-01-01", "2023-06-01", {}, {}, status="production")
        v2 = reg.register(m, "cand", "2023-06-01", "2023-09-01", {}, {}, status="candidate")
        reg.reject(v2, reason="gate failed")
        assert reg.production_version == v1
        assert reg.rollback_count == 0


# ============================================================
# 11. ROLLBACK records previous champion
# ============================================================

class TestRollbackRecordsPreviousChampion:
    def test_rollback_restores_version(self, tmp_path):
        reg = ModelRegistry(models_dir=str(tmp_path))
        m = _make_model()
        v1 = reg.register(m, "v1", "2023-01-01", "2023-06-01", {}, {}, status="candidate")
        reg.promote(v1)
        v2 = reg.register(m, "v2", "2023-06-01", "2023-09-01", {}, {}, status="candidate")
        reg.promote(v2)
        restored = reg.rollback(reason="post-deploy degradation")
        assert restored == v1
        assert reg.production_version == v1

    def test_rollback_marks_degraded_as_rolled_back(self, tmp_path):
        reg = ModelRegistry(models_dir=str(tmp_path))
        m = _make_model()
        v1 = reg.register(m, "v1", "2023-01-01", "2023-06-01", {}, {}, status="candidate")
        reg.promote(v1)
        v2 = reg.register(m, "v2", "2023-06-01", "2023-09-01", {}, {}, status="candidate")
        reg.promote(v2)
        reg.rollback(reason="degraded")
        assert reg.get_record(v2).status == "rolled_back"


# ============================================================
# 12. Registry emits lifecycle events via callback
# ============================================================

class TestRegistryLifecycleCallback:
    def test_callback_fired_on_register(self, tmp_path):
        events = []
        reg = ModelRegistry(models_dir=str(tmp_path))
        reg.set_lifecycle_callback(
            lambda state, model_version=None, candidate_version=None, reason="", metadata=None:
                events.append(state)
        )
        m = _make_model()
        reg.register(m, "v1", "2023-01-01", "2023-06-01", {}, {}, status="candidate")
        assert "REGISTER" in events

    def test_callback_fired_on_promote(self, tmp_path):
        events = []
        reg = ModelRegistry(models_dir=str(tmp_path))
        reg.set_lifecycle_callback(
            lambda state, model_version=None, candidate_version=None, reason="", metadata=None:
                events.append(state)
        )
        m = _make_model()
        v = reg.register(m, "v1", "2023-01-01", "2023-06-01", {}, {}, status="candidate")
        reg.promote(v)
        assert "PROMOTE" in events

    def test_callback_fired_on_reject(self, tmp_path):
        events = []
        reg = ModelRegistry(models_dir=str(tmp_path))
        reg.set_lifecycle_callback(
            lambda state, model_version=None, candidate_version=None, reason="", metadata=None:
                events.append(state)
        )
        m = _make_model()
        v = reg.register(m, "v1", "2023-01-01", "2023-06-01", {}, {}, status="candidate")
        reg.reject(v, reason="gate failed")
        assert "REJECT" in events

    def test_callback_fired_on_rollback(self, tmp_path):
        events = []
        reg = ModelRegistry(models_dir=str(tmp_path))
        reg.set_lifecycle_callback(
            lambda state, model_version=None, candidate_version=None, reason="", metadata=None:
                events.append(state)
        )
        m = _make_model()
        v1 = reg.register(m, "v1", "2023-01-01", "2023-06-01", {}, {}, status="candidate")
        reg.promote(v1)
        v2 = reg.register(m, "v2", "2023-06-01", "2023-09-01", {}, {}, status="candidate")
        reg.promote(v2)
        reg.rollback(reason="degraded")
        assert "ROLLBACK" in events

    def test_no_callback_does_not_raise(self, tmp_path):
        """Registry without a callback must still work normally."""
        reg = ModelRegistry(models_dir=str(tmp_path))
        m = _make_model()
        v = reg.register(m, "v1", "2023-01-01", "2023-06-01", {}, {}, status="candidate")
        reg.promote(v)  # no callback -- should not raise
        assert reg.production_version == v

    def test_failing_callback_does_not_break_registry(self, tmp_path):
        """A buggy callback must not break normal registry operations."""
        def bad_callback(**kwargs):
            raise RuntimeError("intentional callback error")

        reg = ModelRegistry(models_dir=str(tmp_path))
        reg.set_lifecycle_callback(bad_callback)
        m = _make_model()
        v = reg.register(m, "v1", "2023-01-01", "2023-06-01", {}, {}, status="candidate")
        reg.promote(v)  # should succeed despite bad callback
        assert reg.production_version == v

    def test_lifecycle_log_receives_events_via_callback(self, tmp_path):
        """Wiring registry to LifecycleEventLog via callback captures events."""
        elog = LifecycleEventLog()
        reg = ModelRegistry(models_dir=str(tmp_path))
        reg.set_lifecycle_callback(
            lambda state, model_version=None, candidate_version=None, reason="", metadata=None:
                elog.log_event(
                    state=state,
                    model_version=model_version,
                    candidate_version=candidate_version,
                    reason=reason or "",
                    metadata=metadata,
                )
        )
        m = _make_model()
        v1 = reg.register(m, "v1", "2023-01-01", "2023-06-01", {}, {}, status="candidate")
        reg.promote(v1)
        states = [e.state for e in elog.all_events]
        assert "REGISTER" in states
        assert "PROMOTE" in states


# ============================================================
# 13. Adaptation counters
# ============================================================

class TestAdaptationCounters:
    def test_initial_all_zero(self):
        tracker = AdaptationCostTracker()
        assert tracker.promotions == 0
        assert tracker.rejections == 0
        assert tracker.rollbacks == 0
        assert tracker.challenger_trainings == 0

    def test_promotions_increment(self):
        tracker = AdaptationCostTracker()
        tracker.record_promotion()
        tracker.record_promotion()
        assert tracker.promotions == 2

    def test_rejections_increment(self):
        tracker = AdaptationCostTracker()
        tracker.record_training(1.0, 100)
        tracker.record_rejection()
        assert tracker.rejections == 1
        assert tracker.rejection_rate == pytest.approx(1.0)

    def test_rollbacks_increment(self):
        tracker = AdaptationCostTracker()
        tracker.record_rollback()
        assert tracker.rollbacks == 1

    def test_skipped_increments(self):
        tracker = AdaptationCostTracker()
        tracker.record_skipped()
        assert tracker.skipped_insufficient == 1

    def test_alarm_counters_per_channel(self):
        tracker = AdaptationCostTracker()
        tracker.record_alarm(data_fired=True)
        tracker.record_alarm(pred_fired=True)
        tracker.record_alarm(perf_fired=True)
        assert tracker.data_alarms == 1
        assert tracker.pred_alarms == 1
        assert tracker.perf_alarms == 1
        assert tracker.total_alarms == 3


# ============================================================
# 14. Training-time recording
# ============================================================

class TestTrainingTimeRecording:
    def test_training_time_recorded(self):
        tracker = AdaptationCostTracker()
        tracker.record_training(duration_s=1.5, n_samples=300)
        assert tracker.mean_training_time_s == pytest.approx(1.5)
        assert tracker.total_training_time_s == pytest.approx(1.5)

    def test_mean_training_time_across_multiple(self):
        tracker = AdaptationCostTracker()
        tracker.record_training(1.0, 100)
        tracker.record_training(3.0, 200)
        assert tracker.mean_training_time_s == pytest.approx(2.0)

    def test_training_time_none_when_no_trainings(self):
        tracker = AdaptationCostTracker()
        assert tracker.mean_training_time_s is None

    def test_decision_trace_stores_training_time(self):
        trace = DecisionTrace.start(production_version=1)
        trace.training_time_s = 2.35
        d = trace.to_dict()
        assert abs(d["training_time_s"] - 2.35) < 1e-9

    def test_wall_clock_training_time_measurable(self):
        """Verify we can time actual work and record it correctly."""
        tracker = AdaptationCostTracker()
        t0 = time.monotonic()
        time.sleep(0.02)  # 20ms stand-in for training
        elapsed = time.monotonic() - t0
        tracker.record_training(elapsed, 100)
        assert tracker.mean_training_time_s >= 0.01  # sanity: > 10ms


# ============================================================
# 15. MLflow logging does not break core behaviour
# ============================================================

class TestMlflowDoesNotBreakCore:
    def test_log_lifecycle_event_noop_does_not_raise(self):
        tracker = _noop_tracker()
        tracker.log_lifecycle_event(
            state             = LifecycleState.PROMOTE,
            model_version     = 1,
            candidate_version = 2,
            reason            = "Test",
        )

    def test_log_decision_trace_noop_does_not_raise(self):
        tracker = _noop_tracker()
        trace = DecisionTrace.start(production_version=1)
        trace.lifecycle_outcome = "promoted"
        tracker.log_decision_trace(trace)

    def test_log_lifecycle_with_all_states(self):
        tracker = _noop_tracker()
        for state in LifecycleState.ALL:
            tracker.log_lifecycle_event(state=state, model_version=1)


# ============================================================
# 16. Graceful behaviour when MLflow is unavailable
# ============================================================

class TestMlflowUnavailableDegradation:
    def test_disabled_tracker_log_lifecycle_is_noop(self):
        tracker = MlflowTracker(enabled=False)
        tracker.log_lifecycle_event(LifecycleState.ROLLBACK, model_version=1)

    def test_disabled_tracker_log_decision_trace_is_noop(self):
        tracker = MlflowTracker(enabled=False)
        trace = DecisionTrace.start(production_version=1)
        tracker.log_decision_trace(trace)

    def test_core_registry_works_without_mlflow(self, tmp_path):
        """Core registry operations must succeed when MLflow is not used."""
        reg = ModelRegistry(models_dir=str(tmp_path))
        m = _make_model()
        v1 = reg.register(m, "v1", "2023-01-01", "2023-06-01", {}, {}, status="candidate")
        reg.promote(v1)
        assert reg.production_version == v1

    def test_lifecycle_log_works_without_mlflow(self):
        elog = LifecycleEventLog()
        elog.log_event(LifecycleState.TRAIN, model_version=1)
        elog.log_event(LifecycleState.PROMOTE, model_version=1, candidate_version=2)
        assert len(elog.all_events) == 2


# ============================================================
# 17. Existing registry behaviour unchanged
# ============================================================

class TestRegistryBackwardCompatibility:
    def test_register_returns_version(self, tmp_path):
        reg = ModelRegistry(models_dir=str(tmp_path))
        m = _make_model()
        v = reg.register(m, "test", "2023-01-01", "2023-06-01", {}, {})
        assert v == 1

    def test_promote_sets_production(self, tmp_path):
        reg = ModelRegistry(models_dir=str(tmp_path))
        m = _make_model()
        v = reg.register(m, "cand", "2023-01-01", "2023-06-01", {}, {}, status="candidate")
        reg.promote(v)
        assert reg.production_version == v

    def test_reject_increments_counter(self, tmp_path):
        reg = ModelRegistry(models_dir=str(tmp_path))
        m = _make_model()
        v = reg.register(m, "cand", "2023-01-01", "2023-06-01", {}, {}, status="candidate")
        reg.reject(v, reason="test")
        assert reg.rejected_count == 1

    def test_rollback_count_increments(self, tmp_path):
        reg = ModelRegistry(models_dir=str(tmp_path))
        m = _make_model()
        v1 = reg.register(m, "v1", "2023-01-01", "2023-06-01", {}, {}, status="candidate")
        reg.promote(v1)
        v2 = reg.register(m, "v2", "2023-06-01", "2023-09-01", {}, {}, status="candidate")
        reg.promote(v2)
        reg.rollback(reason="test")
        assert reg.rollback_count == 1

    def test_index_persists_across_reload(self, tmp_path):
        reg1 = ModelRegistry(models_dir=str(tmp_path))
        m = _make_model()
        v = reg1.register(m, "prod", "2023-01-01", "2023-06-01", {}, {}, status="production")
        reg2 = ModelRegistry(models_dir=str(tmp_path))
        assert reg2.production_version == v


# ============================================================
# 18. LifecycleEventLog -- summary and history
# ============================================================

class TestLifecycleEventLogSummary:
    def test_summary_total_events_correct(self):
        elog = LifecycleEventLog()
        elog.log_event(LifecycleState.TRAIN)
        elog.log_event(LifecycleState.VALIDATE)
        elog.log_event(LifecycleState.REJECT)
        assert elog.summary()["total_events"] == 3

    def test_summary_total_traces_correct(self):
        elog = LifecycleEventLog()
        t = DecisionTrace.start(production_version=1)
        t.lifecycle_outcome = "monitoring"
        elog.append_trace(t)
        assert elog.summary()["total_traces"] == 1

    def test_last_trace_accessible(self):
        elog = LifecycleEventLog()
        t1 = DecisionTrace.start(production_version=1)
        t1.lifecycle_outcome = "monitoring"
        t2 = DecisionTrace.start(production_version=1)
        t2.lifecycle_outcome = "promoted"
        elog.append_trace(t1)
        elog.append_trace(t2)
        assert elog.get_last_trace().lifecycle_outcome == "promoted"

    def test_traces_to_dicts_serializable(self):
        elog = LifecycleEventLog()
        t = DecisionTrace.start(production_version=1)
        t.lifecycle_outcome = "rejected"
        elog.append_trace(t)
        dicts = elog.traces_to_dicts()
        assert isinstance(dicts, list)
        assert dicts[0]["lifecycle_outcome"] == "rejected"
