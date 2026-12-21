"""
AdaptGuard AI — MLflow Tracker
Provides a clean, typed wrapper around MLflow that gracefully degrades to a
no-op when MLflow is not installed or not reachable.

Usage:
    from src.utils.mlflow_tracker import MlflowTracker

    tracker = MlflowTracker.from_config(cfg)

    with tracker.run("E1_stable"):
        tracker.log_params({"experiment": "E1", "label_delay": 3})
        tracker.log_metrics({"pr_auc": 0.82, "recall": 0.74})
        tracker.log_model(model, "production_model")
        tracker.log_artifact("results/e1_stable_comparison.json")
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator, Optional

from src.utils.logger import get_logger

log = get_logger("utils.mlflow_tracker")


# ============================================================
# Optional MLflow import — graceful degradation
# ============================================================

try:
    import mlflow
    import mlflow.sklearn
    import mlflow.xgboost
    _MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None  # type: ignore[assignment]
    _MLFLOW_AVAILABLE = False
    log.warning(
        "MLflow not installed. MlflowTracker will operate in no-op mode. "
        "Install with: pip install mlflow"
    )


# ============================================================
# MlflowTracker
# ============================================================

class MlflowTracker:
    """
    Typed MLflow wrapper for AdaptGuard AI experiment tracking.

    Features:
    - Graceful no-op when MLflow is unavailable.
    - Context-manager `run()` for structured experiment scoping.
    - Typed log_params / log_metrics / log_model / log_artifact helpers.
    - Model version tagging that mirrors the ModelRegistry version scheme.
    - Automatic scalar-only filtering for log_metrics (MLflow rejects non-numerics).
    """

    def __init__(
        self,
        tracking_uri:    str = "mlruns",
        experiment_name: str = "AdaptGuard-AI",
        enabled:         bool = True,
    ) -> None:
        """
        Args:
            tracking_uri:    Local directory or remote MLflow server URI.
            experiment_name: Name of the MLflow experiment.
            enabled:         Set False to disable all logging even if mlflow is installed.
        """
        self._enabled         = enabled and _MLFLOW_AVAILABLE
        self._tracking_uri    = tracking_uri
        self._experiment_name = experiment_name
        self._active_run_id:  Optional[str] = None

        if self._enabled:
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment_name)
            log.info(
                f"MlflowTracker initialized | "
                f"experiment='{experiment_name}' | uri='{tracking_uri}'"
            )
        else:
            log.info(
                "MlflowTracker running in no-op mode "
                f"(mlflow_available={_MLFLOW_AVAILABLE}, enabled={enabled})"
            )

    # ----------------------------------------------------------
    # Factory
    # ----------------------------------------------------------

    @classmethod
    def from_config(cls, cfg: dict) -> "MlflowTracker":
        """
        Construct from the project config dict.

        Example config section:
            mlflow:
              tracking_uri: "mlruns"
              experiment_name: "AdaptGuard-AI"
        """
        mlflow_cfg = cfg.get("mlflow", {})
        return cls(
            tracking_uri    = mlflow_cfg.get("tracking_uri", "mlruns"),
            experiment_name = mlflow_cfg.get("experiment_name", "AdaptGuard-AI"),
        )

    # ----------------------------------------------------------
    # Context-manager run scope
    # ----------------------------------------------------------

    @contextmanager
    def run(
        self,
        run_name:  Optional[str] = None,
        tags:      Optional[dict[str, str]] = None,
    ) -> Generator[None, None, None]:
        """
        Start an MLflow run for the duration of the context.

        Example:
            with tracker.run("E2_abrupt"):
                tracker.log_params(...)
                tracker.log_metrics(...)
        """
        if not self._enabled:
            yield
            return

        active = mlflow.start_run(run_name=run_name, tags=tags or {})
        self._active_run_id = active.info.run_id
        log.info(f"MLflow run started: '{run_name}' (id={self._active_run_id})")
        try:
            yield
        except Exception:
            log.exception("Exception inside MLflow run — run will be marked FAILED.")
            raise
        finally:
            mlflow.end_run()
            log.info(f"MLflow run ended: '{run_name}'")
            self._active_run_id = None

    # ----------------------------------------------------------
    # Param / metric logging
    # ----------------------------------------------------------

    def log_params(self, params: dict[str, Any]) -> None:
        """
        Log a dict of experiment parameters.
        All values are coerced to strings (MLflow requirement).
        """
        if not self._enabled:
            return
        try:
            mlflow.log_params({k: str(v) for k, v in params.items()})
        except Exception as exc:
            log.warning(f"MLflow log_params failed: {exc}")

    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: Optional[int] = None,
    ) -> None:
        """
        Log a dict of numeric metrics.
        Non-numeric values are silently skipped (avoids MLflow type errors).

        Args:
            metrics: Dict of metric_name → value.
            step:    Optional step index for time-series metric logging.
        """
        if not self._enabled:
            return
        numeric = {
            k: float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and not (v != v)  # skip NaN
        }
        if not numeric:
            return
        try:
            mlflow.log_metrics(numeric, step=step)
        except Exception as exc:
            log.warning(f"MLflow log_metrics failed: {exc}")

    def log_metrics_per_model(
        self,
        per_model_metrics: dict[str, dict[str, Any]],
        prefix: str = "",
    ) -> None:
        """
        Log metrics from a model_name → metrics_dict structure.
        Keys are prefixed as: {prefix}{model_name}_{metric_name}

        Args:
            per_model_metrics: Dict of model_name → {metric_name: value}
            prefix:            Optional prefix string.
        """
        flat: dict[str, Any] = {}
        for model_name, metrics in per_model_metrics.items():
            for metric_name, value in metrics.items():
                flat[f"{prefix}{model_name}_{metric_name}"] = value
        self.log_metrics(flat)

    # ----------------------------------------------------------
    # Model logging
    # ----------------------------------------------------------

    def log_model(
        self,
        model:       Any,
        artifact_path: str = "model",
        model_version: Optional[int] = None,
        framework:   str = "sklearn",
    ) -> None:
        """
        Log a trained model artifact.

        Args:
            model:          Fitted model object.
            artifact_path:  Path prefix inside the MLflow artifact store.
            model_version:  Optional registry version number (logged as tag).
            framework:      "sklearn" | "xgboost" | "generic"
        """
        if not self._enabled:
            return
        try:
            if framework == "xgboost":
                mlflow.xgboost.log_model(model, artifact_path)
            elif framework == "sklearn":
                mlflow.sklearn.log_model(model, artifact_path)
            else:
                # Fallback: pickle via mlflow.pyfunc
                import cloudpickle
                import tempfile, os
                with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
                    cloudpickle.dump(model, f)
                    tmp = f.name
                mlflow.log_artifact(tmp, artifact_path)
                os.unlink(tmp)

            if model_version is not None:
                mlflow.set_tag("registry_version", str(model_version))
        except Exception as exc:
            log.warning(f"MLflow log_model failed: {exc}")

    # ----------------------------------------------------------
    # Artifact logging
    # ----------------------------------------------------------

    def log_artifact(self, local_path: str) -> None:
        """
        Log a local file (JSON, CSV, plot) as an MLflow artifact.
        Silently skipped if the file does not exist.

        Args:
            local_path: Path to the file to log.
        """
        if not self._enabled:
            return
        path = Path(local_path)
        if not path.exists():
            log.debug(f"Artifact not found, skipping: {local_path}")
            return
        try:
            mlflow.log_artifact(str(path))
        except Exception as exc:
            log.warning(f"MLflow log_artifact failed for '{local_path}': {exc}")

    def log_dict(self, data: dict, artifact_name: str) -> None:
        """
        Serialize a dict to JSON and log it as an artifact.

        Args:
            data:          Dict to serialize.
            artifact_name: Filename (e.g., 'e1_summary.json').
        """
        if not self._enabled:
            return
        try:
            import tempfile, os
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False, encoding="utf-8"
            ) as f:
                json.dump(data, f, indent=2, default=str)
                tmp = f.name
            # Rename to the desired artifact name
            target = Path(tmp).parent / artifact_name
            Path(tmp).rename(target)
            mlflow.log_artifact(str(target))
            os.unlink(target) if target.exists() else None
        except Exception as exc:
            log.warning(f"MLflow log_dict failed: {exc}")

    # ----------------------------------------------------------
    # Tag / note helpers
    # ----------------------------------------------------------

    def set_tag(self, key: str, value: str) -> None:
        """Set a single MLflow run tag."""
        if not self._enabled:
            return
        try:
            mlflow.set_tag(key, value)
        except Exception as exc:
            log.warning(f"MLflow set_tag failed: {exc}")

    def set_tags(self, tags: dict[str, str]) -> None:
        """Set multiple MLflow run tags."""
        if not self._enabled:
            return
        for k, v in tags.items():
            self.set_tag(k, v)

    # ----------------------------------------------------------
    # Adaptation event helpers
    # ----------------------------------------------------------

    def log_adaptation_event(
        self,
        event_type:    str,           # "adapted" | "rejected" | "rollback"
        severity:      str,
        production_v:  int,
        candidate_v:   Optional[int],
        step:          int,
    ) -> None:
        """
        Log a single adaptation lifecycle event as structured metrics + tags.

        Args:
            event_type:   One of "adapted", "rejected", "monitoring", "rollback".
            severity:     Severity level string (e.g., "HIGH").
            production_v: Current production model version.
            candidate_v:  Candidate model version (if applicable).
            step:         Transaction index (for time-series ordering).
        """
        event_map = {"adapted": 1, "rejected": 0, "rollback": -1, "monitoring": 0}
        self.log_metrics(
            {
                f"event_{event_type}": event_map.get(event_type, 0),
                "production_version": production_v,
            },
            step=step,
        )
        self.set_tags({
            "last_event_type": event_type,
            "last_severity":   severity,
        })

    def log_lifecycle_event(
        self,
        state:             str,
        model_version:     Optional[int] = None,
        candidate_version: Optional[int] = None,
        reason:            str = "",
        metadata:          Optional[dict] = None,
        step:              Optional[int] = None,
    ) -> None:
        """
        Log a structured lifecycle state transition to MLflow.

        Supports: TRAIN, VALIDATE, REJECT, PROMOTE, DEPLOY, MONITOR, DEGRADE, ROLLBACK

        State is logged as a metric (1.0) keyed by lifecycle_{state},
        plus tags for the last lifecycle state and model versions.
        Additional metadata scalars are logged as metrics.

        MLflow failure is silently swallowed — core operation must not depend on this.

        Args:
            state:             LifecycleState constant (e.g., LifecycleState.PROMOTE).
            model_version:     Current production model version.
            candidate_version: Candidate version involved (if applicable).
            reason:            Human-readable reason string (logged as tag).
            metadata:          Dict of additional context; scalars logged as metrics.
            step:              Optional step index for time-series ordering.
        """
        if not self._enabled:
            return
        try:
            # Log state occurrence as a 1.0 metric (counts promotions, rejections, etc.)
            self.log_metrics(
                {f"lifecycle_{state.lower()}": 1.0},
                step=step,
            )
            # Tags for the last lifecycle state
            tags: dict[str, str] = {
                "last_lifecycle_state": state,
            }
            if model_version is not None:
                tags["lifecycle_model_version"] = str(model_version)
            if candidate_version is not None:
                tags["lifecycle_candidate_version"] = str(candidate_version)
            if reason:
                tags["lifecycle_reason"] = reason[:500]  # MLflow tag value limit
            self.set_tags(tags)
            # Log any scalar metadata as metrics
            if metadata:
                numeric_meta = {
                    f"lifecycle_meta_{k}": v
                    for k, v in metadata.items()
                    if isinstance(v, (int, float)) and v == v  # exclude NaN
                }
                if numeric_meta:
                    self.log_metrics(numeric_meta, step=step)
        except Exception as exc:
            log.warning(f"MLflow log_lifecycle_event failed: {exc}")

    def log_decision_trace(
        self,
        trace: Any,
        step:  Optional[int] = None,
    ) -> None:
        """
        Log a complete DecisionTrace to MLflow.

        Logs:
        - Key scalar fields as metrics (drift signals, severity, training time)
        - Full trace as a JSON artifact for audit / dashboard consumption

        The trace object must expose .to_dict() and .to_json() methods.
        MLflow failure is silently swallowed.

        Args:
            trace: DecisionTrace instance.
            step:  Optional step index for time-series ordering.
        """
        if not self._enabled:
            return
        try:
            d = trace.to_dict()
            # Log scalar fields as metrics
            scalar_keys = (
                "severity_score", "max_psi", "error_rate",
                "pred_mean_shift", "pred_entropy_delta",
                "training_time_s", "challenger_pr_auc",
                "production_pr_auc", "challenger_recall", "challenger_fpr",
                "challenger_latency_ms",
            )
            metrics: dict[str, float] = {}
            for k in scalar_keys:
                v = d.get(k)
                if isinstance(v, (int, float)) and v == v:
                    metrics[f"trace_{k}"] = float(v)
            if metrics:
                self.log_metrics(metrics, step=step)

            # Log boolean drift signals as 0/1 metrics
            bool_keys = (
                "data_drift_detected", "pred_drift_detected", "perf_drift_detected",
                "adwin_signal", "ph_signal",
                "persistence_any", "persistence_all",
            )
            bool_metrics: dict[str, float] = {}
            for k in bool_keys:
                v = d.get(k)
                if isinstance(v, bool):
                    bool_metrics[f"trace_{k}"] = float(v)
            if bool_metrics:
                self.log_metrics(bool_metrics, step=step)

            # Log lifecycle outcome as a tag
            if d.get("lifecycle_outcome"):
                self.set_tag("last_trace_outcome", str(d["lifecycle_outcome"]))
            if d.get("trace_id"):
                self.set_tag("last_trace_id", str(d["trace_id"]))

            # Log full trace as JSON artifact
            trace_id = d.get("trace_id", "unknown")
            self.log_dict(d, f"decision_trace_{trace_id}.json")
        except Exception as exc:
            log.warning(f"MLflow log_decision_trace failed: {exc}")


    def log_comparison_summary(
        self,
        comparison_dict: dict[str, Any],
        experiment_name: str,
    ) -> None:
        """
        Log the full ExperimentComparison summary as metrics + artifact.

        Args:
            comparison_dict: Output of ExperimentComparison.to_dict()
            experiment_name: Experiment identifier (e.g., "e2_abrupt")
        """
        # Flatten per-model metrics
        models_data = comparison_dict.get("models", {})
        flat_metrics: dict[str, Any] = {}
        for model_name, data in models_data.items():
            fm = data.get("final_metrics", {})
            for metric_name, value in fm.items():
                flat_metrics[f"{model_name}_{metric_name}"] = value
            flat_metrics[f"{model_name}_adaptation_events"] = data.get(
                "adaptation_events", 0
            )
            flat_metrics[f"{model_name}_rejection_count"]  = data.get(
                "rejection_count", 0
            )
            flat_metrics[f"{model_name}_rollback_count"]   = data.get(
                "rollback_count", 0
            )
        self.log_metrics(flat_metrics)
        self.log_dict(comparison_dict, f"{experiment_name}_comparison.json")

    # ----------------------------------------------------------
    # State introspection
    # ----------------------------------------------------------

    @property
    def is_enabled(self) -> bool:
        """True if MLflow is available and enabled."""
        return self._enabled

    @property
    def active_run_id(self) -> Optional[str]:
        """Currently active MLflow run ID, or None if no run is active."""
        return self._active_run_id

    def __repr__(self) -> str:
        return (
            f"MlflowTracker("
            f"experiment='{self._experiment_name}', "
            f"enabled={self._enabled}, "
            f"active_run={self._active_run_id})"
        )


# ============================================================
# Module-level convenience tracker (lazy singleton)
# ============================================================

_default_tracker: Optional[MlflowTracker] = None


def get_tracker(cfg: Optional[dict] = None) -> MlflowTracker:
    """
    Return the module-level default MlflowTracker.
    Created on first call; subsequent calls return the same instance.

    Args:
        cfg: Project config dict. Required on first call; ignored on subsequent calls.
    """
    global _default_tracker
    if _default_tracker is None:
        if cfg is None:
            from src.utils.config import load_config
            cfg = load_config()
        _default_tracker = MlflowTracker.from_config(cfg)
    return _default_tracker


def reset_tracker() -> None:
    """Reset the module-level singleton (useful for testing)."""
    global _default_tracker
    _default_tracker = None
