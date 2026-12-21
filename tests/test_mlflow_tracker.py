"""
AdaptGuard AI — Tests for MlflowTracker
Tests all tracker methods, including graceful no-op degradation.
"""

import pytest
import tempfile
import os
from pathlib import Path


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def sqlite_tracker(tmp_path):
    """MlflowTracker pointing at a temporary SQLite DB (isolated per test)."""
    from src.utils.mlflow_tracker import MlflowTracker, reset_tracker
    reset_tracker()
    db_uri = f"sqlite:///{tmp_path}/test_mlruns.db"
    tracker = MlflowTracker(
        tracking_uri    = db_uri,
        experiment_name = "test-adaptguard",
    )
    yield tracker
    reset_tracker()


@pytest.fixture
def disabled_tracker():
    """MlflowTracker in disabled (no-op) mode."""
    from src.utils.mlflow_tracker import MlflowTracker, reset_tracker
    reset_tracker()
    tracker = MlflowTracker(
        tracking_uri    = "sqlite:///noop.db",
        experiment_name = "test-noop",
        enabled         = False,
    )
    yield tracker
    reset_tracker()


# ============================================================
# MlflowTracker — basic properties
# ============================================================

class TestMlflowTrackerProperties:

    def test_enabled_tracker_is_enabled(self, sqlite_tracker):
        assert sqlite_tracker.is_enabled is True

    def test_disabled_tracker_is_not_enabled(self, disabled_tracker):
        assert disabled_tracker.is_enabled is False

    def test_active_run_id_is_none_before_run(self, sqlite_tracker):
        assert sqlite_tracker.active_run_id is None

    def test_repr_contains_experiment(self, sqlite_tracker):
        assert "test-adaptguard" in repr(sqlite_tracker)

    def test_repr_contains_enabled(self, sqlite_tracker):
        assert "enabled=True" in repr(sqlite_tracker)


# ============================================================
# MlflowTracker — run lifecycle
# ============================================================

class TestMlflowTrackerRunLifecycle:

    def test_active_run_id_set_inside_run(self, sqlite_tracker):
        with sqlite_tracker.run("test_run"):
            assert sqlite_tracker.active_run_id is not None
            assert len(sqlite_tracker.active_run_id) > 0

    def test_active_run_id_cleared_after_run(self, sqlite_tracker):
        with sqlite_tracker.run("test_run"):
            pass
        assert sqlite_tracker.active_run_id is None

    def test_run_completes_without_error(self, sqlite_tracker):
        """Run context should not raise even when mlflow is available."""
        with sqlite_tracker.run("clean_run"):
            sqlite_tracker.log_params({"key": "value"})
            sqlite_tracker.log_metrics({"metric": 0.5})

    def test_nested_run_name_accepted(self, sqlite_tracker):
        with sqlite_tracker.run("parent_run"):
            run_id = sqlite_tracker.active_run_id
            assert run_id is not None


# ============================================================
# MlflowTracker — param and metric logging
# ============================================================

class TestMlflowTrackerLogging:

    def test_log_params_does_not_raise(self, sqlite_tracker):
        with sqlite_tracker.run("param_test"):
            sqlite_tracker.log_params({
                "experiment": "E1",
                "delay":      3,
                "n_customers": 500,
            })

    def test_log_metrics_filters_non_numeric(self, sqlite_tracker):
        """Non-numeric values in metrics dict should be silently skipped."""
        with sqlite_tracker.run("metric_filter_test"):
            # Should not raise even with non-numeric values
            sqlite_tracker.log_metrics({
                "pr_auc":    0.85,
                "recall":    0.72,
                "text_key":  "skip_me",    # should be silently skipped
                "none_val":  None,          # should be silently skipped
            })

    def test_log_metrics_with_step(self, sqlite_tracker):
        with sqlite_tracker.run("step_test"):
            for i in range(3):
                sqlite_tracker.log_metrics({"step_metric": float(i)}, step=i)

    def test_log_metrics_per_model(self, sqlite_tracker):
        with sqlite_tracker.run("per_model_test"):
            sqlite_tracker.log_metrics_per_model({
                "static_xgboost": {"pr_auc": 0.80, "recall": 0.70},
                "adaptguard_ai":  {"pr_auc": 0.88, "recall": 0.78},
            })

    def test_set_tag(self, sqlite_tracker):
        with sqlite_tracker.run("tag_test"):
            sqlite_tracker.set_tag("status", "completed")

    def test_set_tags(self, sqlite_tracker):
        with sqlite_tracker.run("tags_test"):
            sqlite_tracker.set_tags({
                "experiment": "E2",
                "drift_type": "abrupt",
            })


# ============================================================
# MlflowTracker — artifact logging
# ============================================================

class TestMlflowTrackerArtifacts:

    def test_log_artifact_missing_file_does_not_raise(self, sqlite_tracker):
        """Missing artifact file should be silently skipped."""
        with sqlite_tracker.run("artifact_missing_test"):
            sqlite_tracker.log_artifact("nonexistent/path/to/file.json")

    def test_log_artifact_existing_file(self, sqlite_tracker, tmp_path):
        """Existing artifact file should be logged without error."""
        art_file = tmp_path / "test_artifact.json"
        art_file.write_text('{"test": true}')
        with sqlite_tracker.run("artifact_existing_test"):
            sqlite_tracker.log_artifact(str(art_file))

    def test_log_dict_does_not_raise(self, sqlite_tracker):
        with sqlite_tracker.run("log_dict_test"):
            sqlite_tracker.log_dict(
                {"experiment": "E1", "models": {"static": 0.80}},
                "e1_summary.json",
            )


# ============================================================
# MlflowTracker — adaptation event helpers
# ============================================================

class TestMlflowTrackerAdaptationEvents:

    def test_log_adaptation_event_adapted(self, sqlite_tracker):
        with sqlite_tracker.run("adaptation_adapted"):
            sqlite_tracker.log_adaptation_event(
                event_type   = "adapted",
                severity     = "HIGH",
                production_v = 1,
                candidate_v  = 2,
                step         = 500,
            )

    def test_log_adaptation_event_rejected(self, sqlite_tracker):
        with sqlite_tracker.run("adaptation_rejected"):
            sqlite_tracker.log_adaptation_event(
                event_type   = "rejected",
                severity     = "MEDIUM",
                production_v = 1,
                candidate_v  = 2,
                step         = 300,
            )

    def test_log_adaptation_event_rollback(self, sqlite_tracker):
        with sqlite_tracker.run("adaptation_rollback"):
            sqlite_tracker.log_adaptation_event(
                event_type   = "rollback",
                severity     = "HIGH",
                production_v = 1,
                candidate_v  = None,
                step         = 800,
            )

    def test_log_comparison_summary(self, sqlite_tracker):
        with sqlite_tracker.run("comparison_summary"):
            sqlite_tracker.log_comparison_summary(
                comparison_dict = {
                    "experiment_name":  "e1_stable",
                    "drift_scenario":   "none",
                    "label_delay_days": 3,
                    "models": {
                        "static_xgboost": {
                            "final_metrics":     {"pr_auc": 0.80},
                            "adaptation_events": 0,
                            "rejection_count":   0,
                            "rollback_count":    0,
                        },
                        "adaptguard_ai": {
                            "final_metrics":     {"pr_auc": 0.83},
                            "adaptation_events": 2,
                            "rejection_count":   1,
                            "rollback_count":    0,
                        },
                    },
                },
                experiment_name = "e1_stable",
            )


# ============================================================
# Disabled tracker (no-op mode) — all methods safe to call
# ============================================================

class TestMlflowTrackerNoOp:

    def test_noop_run_does_not_raise(self, disabled_tracker):
        with disabled_tracker.run("noop_run"):
            disabled_tracker.log_params({"k": "v"})
            disabled_tracker.log_metrics({"m": 0.5})
            disabled_tracker.set_tag("t", "v")
            disabled_tracker.log_artifact("nonexistent.json")
            disabled_tracker.log_dict({"x": 1}, "test.json")
            disabled_tracker.log_adaptation_event("adapted", "HIGH", 1, 2, step=0)

    def test_noop_active_run_id_always_none(self, disabled_tracker):
        with disabled_tracker.run("noop_run"):
            assert disabled_tracker.active_run_id is None


# ============================================================
# Singleton helpers
# ============================================================

class TestSingletonHelpers:

    def test_get_tracker_returns_instance(self, tmp_path):
        from src.utils.mlflow_tracker import get_tracker, reset_tracker
        reset_tracker()
        cfg = {
            "mlflow": {
                "tracking_uri": f"sqlite:///{tmp_path}/singleton.db",
                "experiment_name": "test-singleton",
            }
        }
        t = get_tracker(cfg)
        assert t is not None

    def test_get_tracker_same_instance_on_second_call(self, tmp_path):
        from src.utils.mlflow_tracker import get_tracker, reset_tracker
        reset_tracker()
        cfg = {
            "mlflow": {
                "tracking_uri": f"sqlite:///{tmp_path}/singleton2.db",
                "experiment_name": "test-singleton2",
            }
        }
        t1 = get_tracker(cfg)
        t2 = get_tracker()   # cfg not needed on second call
        assert t1 is t2

    def test_reset_tracker_clears_singleton(self, tmp_path):
        from src.utils.mlflow_tracker import get_tracker, reset_tracker
        reset_tracker()
        cfg = {
            "mlflow": {
                "tracking_uri": f"sqlite:///{tmp_path}/singleton3.db",
                "experiment_name": "test-singleton3",
            }
        }
        t1 = get_tracker(cfg)
        reset_tracker()
        cfg2 = {
            "mlflow": {
                "tracking_uri": f"sqlite:///{tmp_path}/singleton4.db",
                "experiment_name": "test-singleton4",
            }
        }
        t2 = get_tracker(cfg2)
        assert t1 is not t2
