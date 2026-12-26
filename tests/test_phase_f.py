"""
Unit and integration tests for Phase F: API & Dashboard Completion.

Tests:
1. API: GET /events returns existing structured lifecycle events.
2. API: Empty event log returns a valid empty response.
3. API: Event serialization handles available metadata and pagination.
4. API: GET /quality returns actual data quality summaries.
5. API: Empty quality state returns sensible unavailable response.
6. API: Integrity errors and statistical warnings remain distinguishable.
7. API: GET /timeline returns 8-stage detection timeline and recovery analysis.
8. API: Existing endpoints remain compatible (/health, /drift, /model, /metrics, /drift/channels).
9. Dashboard: Timeline data maps all 8 stages and handles unavailable events safely.
10. Dashboard: Recovery definitions are preserved (promotion does not imply recovery).
11. Dashboard: Missing metric values and offline backend connections are handled gracefully.
"""

import pytest
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parents[1]))

from fastapi.testclient import TestClient

from api.main import app, app_state
from src.adaptation.lifecycle import LifecycleEventLog, LifecycleState, LifecycleEvent
from src.data.quality_monitor import DataQualityMonitor, DataQualityResult
from src.evaluation.timeline import TimelineTracker, DetectionTimeline, RecoveryAnalysis


@pytest.fixture
def client():
    """TestClient for FastAPI app with clean app_state teardown."""
    # Reset app_state entries used for testing
    app_state["controller"] = None
    app_state["lifecycle_log"] = None
    app_state["quality_monitor"] = None
    app_state["quality_summary"] = None
    app_state["timeline_tracker"] = None
    app_state["timeline_data"] = None

    with TestClient(app) as test_client:
        yield test_client

    # Clean up after test
    app_state["controller"] = None
    app_state["lifecycle_log"] = None
    app_state["quality_monitor"] = None
    app_state["quality_summary"] = None
    app_state["timeline_tracker"] = None
    app_state["timeline_data"] = None


# ============================================================
# API Tests: GET /events
# ============================================================

class TestApiEventsEndpoint:
    def test_events_empty_log_returns_empty_response(self, client):
        """Empty event log returns a valid empty response."""
        res = client.get("/events")
        assert res.status_code == 200
        data = res.json()
        assert data["events"] == []
        assert data["total"] == 0
        assert data["limit"] == 100
        assert data["offset"] == 0

    def test_events_returns_existing_events(self, client):
        """GET /events returns structured lifecycle events with full metadata."""
        log = LifecycleEventLog()
        log.log_event(
            state=LifecycleState.TRAIN,
            model_version=1,
            candidate_version=2,
            reason="Retrain triggered on persistent drift",
            metadata={"strategy": "recent_window", "n_samples": 450},
        )
        log.log_event(
            state=LifecycleState.VALIDATE,
            model_version=1,
            candidate_version=2,
            reason="Gate passed: PR-AUC 0.842 > 0.810 + 0.01",
            metadata={"passed": True, "margin": 0.032},
        )
        log.log_event(
            state=LifecycleState.PROMOTE,
            model_version=2,
            candidate_version=2,
            reason="Promoted candidate to production v2",
            metadata={"active": True},
        )

        app_state["lifecycle_log"] = log

        res = client.get("/events")
        assert res.status_code == 200
        data = res.json()
        assert data["total"] == 3
        assert len(data["events"]) == 3

        ev0 = data["events"][0]
        assert ev0["state"] == "TRAIN"
        assert ev0["model_version"] == 1
        assert ev0["candidate_version"] == 2
        assert "recent_window" in ev0["metadata"]["strategy"]

        ev2 = data["events"][2]
        assert ev2["state"] == "PROMOTE"
        assert ev2["model_version"] == 2

    def test_events_filter_by_state(self, client):
        """GET /events?state=PROMOTE filters specifically by lifecycle state."""
        log = LifecycleEventLog()
        log.log_event(state=LifecycleState.TRAIN, candidate_version=2)
        log.log_event(state=LifecycleState.PROMOTE, model_version=2)
        log.log_event(state=LifecycleState.REJECT, candidate_version=3)
        app_state["lifecycle_log"] = log

        res = client.get("/events?state=PROMOTE")
        assert res.status_code == 200
        data = res.json()
        assert data["total"] == 1
        assert len(data["events"]) == 1
        assert data["events"][0]["state"] == "PROMOTE"
        assert data["events"][0]["model_version"] == 2

    def test_events_pagination(self, client):
        """GET /events respects limit and offset parameters."""
        log = LifecycleEventLog()
        for i in range(5):
            log.log_event(state=LifecycleState.MONITOR, model_version=1, reason=f"Check {i}")
        app_state["lifecycle_log"] = log

        res = client.get("/events?limit=2&offset=1")
        assert res.status_code == 200
        data = res.json()
        assert data["total"] == 5
        assert len(data["events"]) == 2
        assert data["events"][0]["reason"] == "Check 1"
        assert data["events"][1]["reason"] == "Check 2"


# ============================================================
# API Tests: GET /quality
# ============================================================

class TestApiQualityEndpoint:
    def test_quality_empty_state_returns_sensible_response(self, client):
        """Before quality monitoring runs, returns available=False without errors."""
        res = client.get("/quality")
        assert res.status_code == 200
        data = res.json()
        assert data["available"] is False
        assert data["total_batches"] == 0
        assert data["issue_rate"] == 0.0
        assert "not been executed" in data["note"]

    def test_quality_returns_actual_quality_summary(self, client):
        """GET /quality returns actual counts and rates from Phase E monitor."""
        qm = DataQualityMonitor(
            expected_columns=["f_1", "f_2"],
            fraud_rate_low=0.01,
            fraud_rate_high=0.20,
        )
        import pandas as pd
        import numpy as np

        # Clean batch
        clean_df = pd.DataFrame({
            "TRANSACTION_ID": [1, 2],
            "TX_DATETIME": pd.date_range("2023-01-01", periods=2, freq="1min"),
            "TX_AMOUNT": [10.0, 20.0],
            "f_1": [0.1, 0.2],
            "f_2": [0.3, 0.4],
        })
        qm.check_batch(clean_df, label_col=None)

        # Batch with integrity error (negative amount)
        dirty_df = clean_df.copy()
        dirty_df.loc[0, "TX_AMOUNT"] = -50.0
        qm.check_batch(dirty_df, label_col=None)

        app_state["quality_monitor"] = qm

        res = client.get("/quality")
        assert res.status_code == 200
        data = res.json()
        assert data["available"] is True
        assert data["total_batches"] == 2
        assert data["total_with_errors"] == 1
        assert data["error_rate"] == 0.5
        assert data["total_with_issues"] == 1
        assert data["last_result"] is not None

    def test_quality_errors_vs_warnings_distinguishable(self, client):
        """Integrity errors and statistical warnings remain cleanly distinguished."""
        summary = {
            "total_batches": 10,
            "total_with_issues": 3,
            "total_with_errors": 1,      # schema/integrity violation
            "total_with_warnings": 2,    # fraud-rate distribution warning
            "issue_rate": 0.30,
            "error_rate": 0.10,
            "warning_rate": 0.20,
            "last_result": {
                "all_ok": False,
                "integrity_ok": True,
                "has_errors": False,
                "has_warnings": True,
                "warnings": ["fraud_rate"],
                "errors": [],
            },
        }
        app_state["quality_summary"] = summary

        res = client.get("/quality")
        assert res.status_code == 200
        data = res.json()
        assert data["total_with_errors"] == 1
        assert data["total_with_warnings"] == 2
        assert data["error_rate"] == 0.10
        assert data["warning_rate"] == 0.20
        assert data["last_result"]["integrity_ok"] is True
        assert data["last_result"]["has_warnings"] is True


# ============================================================
# API Tests: GET /timeline & Existing Endpoints Compatibility
# ============================================================

class TestApiTimelineAndCompatibility:
    def test_timeline_empty_returns_valid_structure(self, client):
        """GET /timeline returns empty arrays when uninitialized."""
        res = client.get("/timeline")
        assert res.status_code == 200
        data = res.json()
        assert "timelines" in data
        assert "recoveries" in data
        assert "summaries" in data

    def test_timeline_returns_tracker_data(self, client):
        """GET /timeline exposes 8-stage timeline and recovery analysis."""
        tracker = TimelineTracker()
        tracker.start_event("E2_abrupt", "abrupt", onset_day=30)
        tracker.record_detection("E2_abrupt", day=32, channel="data", severity="HIGH")
        tracker.record_persistence("E2_abrupt", day=34)
        tracker.record_decision("E2_abrupt", day=34, outcome="train")
        tracker.record_training("E2_abrupt", day=35, start_day=34, duration_s=1.2)
        tracker.record_validation("E2_abrupt", day=35, result="PASSED")
        tracker.record_promotion("E2_abrupt", day=35, version=2)
        tracker.record_recovery("E2_abrupt", day=42, pr_auc=0.865, baseline=0.870)

        app_state["timeline_tracker"] = tracker

        res = client.get("/timeline")
        assert res.status_code == 200
        data = res.json()
        assert len(data["timelines"]) == 1
        tl = data["timelines"][0]
        assert tl["event_id"] == "E2_abrupt"
        assert tl["onset_day"] == 30
        assert tl["detection_day"] == 32
        assert tl["persistence_day"] == 34
        assert tl["decision_day"] == 34
        assert tl["training_day"] == 35
        assert tl["validation_day"] == 35
        assert tl["promotion_day"] == 35
        assert tl["recovery_day"] == 42

    def test_existing_endpoints_remain_compatible(self, client):
        """Root, health, drift, metrics, and channels endpoints remain functional."""
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert r_root.json()["system"] == "AdaptGuard AI"

        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_drift = client.get("/drift")
        assert r_drift.status_code == 200
        assert "severity_level" in r_drift.json()

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        assert "pr_auc" in r_metrics.json()

        r_channels = client.get("/drift/channels")
        assert r_channels.status_code == 200
        assert "channel_1_data" in r_channels.json()
        assert "channel_2_prediction" in r_channels.json()
        assert "channel_3_performance" in r_channels.json()


# ============================================================
# Dashboard Verification Tests
# ============================================================

class TestDashboardIntegrations:
    def test_dashboard_fetch_api_handles_offline_gracefully(self):
        """Dashboard helper fetch_api returns fallback default without raising."""
        from dashboard.app import fetch_api
        default_val = {"status": "offline_default"}
        res = fetch_api("/non_existent_endpoint_xyz", default=default_val)
        assert res == default_val

    def test_timeline_stages_mapping_all_8_stages(self):
        """Verifies DetectionTimeline accurately represents all 8 distinct stages."""
        tl = DetectionTimeline(
            event_id="E2_test",
            drift_type="abrupt",
            onset_day=10,
            detection_day=12,
            persistence_day=14,
            decision_day=14,
            training_day=15,
            validation_day=15,
            validation_result="PASSED",
            promotion_day=15,
            recovery_day=22,
        )
        s = tl.summary_dict()
        assert s["onset_day"] == 10
        assert s["detection_day"] == 12
        assert s["persistence_day"] == 14
        assert s["decision_day"] == 14
        assert s["training_day"] == 15
        assert s["validation_day"] == 15
        assert s["promotion_day"] == 15
        assert s["recovery_day"] == 22
        # Computed delays
        assert s["detection_delay_days"] == 2.0
        assert s["confirmation_delay_days"] == 4.0
        assert s["adaptation_delay_days"] == 3.0  # promotion (15) - detection (12)
        assert s["recovery_time_days"] == 12.0    # recovery (22) - onset (10)
        assert s["time_from_promotion_to_recovery"] == 7.0 # recovery (22) - promotion (15)

    def test_recovery_analysis_preserves_promotion_not_equal_recovery(self):
        """Promotion alone does not set recovery; recovery is confirmed only by metric baseline."""
        ra = RecoveryAnalysis(event_id="E2_rec", recovery_tolerance=0.02)
        ra.pre_drift_pr_auc = 0.8500
        ra.min_pr_auc = 0.6000
        ra.compute_degradation()
        assert ra.degradation_pr_auc == pytest.approx(0.2500)

        # Candidate promoted, but post-adaptation PR-AUC is still degraded (0.7500)
        ra.post_adapt_pr_auc = 0.7500
        ra.compute_recovery()
        assert ra.is_full_recovery is False  # NOT recovered!

        # Now performance returns to 0.8400 (within 0.02 tolerance of 0.8500)
        ra.post_adapt_pr_auc = 0.8400
        ra.compute_recovery()
        assert ra.is_full_recovery is True  # Full recovery achieved!

    def test_missing_timeline_metrics_handled_safely(self):
        """Natural drift with unknown onset does not raise exceptions in delay calculations."""
        tl_natural = DetectionTimeline(
            event_id="natural_drift",
            drift_type="natural",
            onset_day=None,         # Unknown onset in natural drift
            detection_day=45,
            persistence_day=48,
            decision_day=48,
            promotion_day=50,
            recovery_day=60,
        )
        assert tl_natural.detection_delay_days() is None
        assert tl_natural.confirmation_delay_days() is None
        assert tl_natural.recovery_time_days() is None
        assert tl_natural.adaptation_delay_days() == 5.0  # 50 - 45 (computable without onset)
        assert tl_natural.time_from_promotion_to_recovery() == 10.0 # 60 - 50 (computable without onset)

    def test_dashboard_data_loader_and_post_api_error_handling(self, monkeypatch):
        """Verified benchmark loader returns real tables; post_api never reports false success."""
        from dashboard.app import post_api, NAV_PAGES
        import requests

        assert len(NAV_PAGES) == 9
        assert "How This Project Works" in NAV_PAGES
        def _fake_fail(*args, **kwargs):
            raise requests.ConnectionError("connection refused")

        monkeypatch.setattr(requests, "post", _fake_fail)
        res = post_api("/adapt", {"reason": "test"})
        assert res["_http_ok"] is False
        assert "connection refused" in res["detail"]

    def test_dashboard_loads_local_benchmark(self):
        """Benchmark loader returns real tables when local result artifacts exist."""
        from dashboard.data_loader import get_available_suites, load_suite_bundle, load_e7_registry_records

        if "bench_v3_20261207" not in get_available_suites():
            pytest.skip("benchmark artifacts are not committed (results/ is gitignored)")
        assert load_suite_bundle("bench_v3_20261207")["cross_summary"] is not None
        assert len(load_e7_registry_records()) >= 1

    def test_dashboard_all_9_pages_render_without_exceptions(self):
        """All 9 Streamlit dashboard navigation pages render cleanly with zero exceptions."""
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("dashboard/app.py", default_timeout=30)
        at.run()
        assert not at.exception
        for opt in at.radio[0].options:
            at.radio[0].set_value(opt).run()
            assert not at.exception, f"Page {opt} raised {at.exception}"

