"""
AdaptGuard AI — FastAPI Backend
Real-time fraud prediction, drift status, model info, and adaptation endpoints.

IMPORTANT: /adapt and /rollback are exposed for research/demo purposes only.
In real production systems these would not be unrestricted public endpoints.
"""

import os
import shutil
import tempfile
import time
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.utils.config import load_config
from src.utils.logger import get_logger

log = get_logger("api.main")

# ============================================================
# Application State
# ============================================================

app_state: dict[str, Any] = {
    "controller":        None,
    "registry":          None,
    "feature_cols":      [],
    "n_predictions":     0,
    "start_time":        datetime.utcnow().isoformat(),
    "last_drift_result": None,
    "lifecycle_log":     None,
    "quality_monitor":   None,
    "quality_summary":   None,
    "timeline_tracker":  None,
    "timeline_data":     None,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize components on startup."""
    log.info("AdaptGuard AI API starting up ...")
    try:
        from src.models.registry import ModelRegistry
        registry = ModelRegistry(models_dir="models")
        if registry.production_version is None and not os.environ.get("PYTEST_CURRENT_TEST"):
            for candidate_dir in (
                Path("models/e7_concept_drift_adaptguard_bench_v3_20261207"),
                Path("models/e1_stable_adaptguard_bench_v3_20261207"),
            ):
                if (candidate_dir / "registry_index.json").exists():
                    # Copy to isolated temp directory so demo rollbacks never mutate benchmark models
                    rt_dir = Path(tempfile.mkdtemp(prefix="adaptguard_api_reg_"))
                    shutil.copytree(candidate_dir, rt_dir, dirs_exist_ok=True)
                    fallback = ModelRegistry(models_dir=str(rt_dir))
                    if fallback.production_version is not None:
                        registry = fallback
                        break
        app_state["registry"] = registry
        if registry.production_version is not None:
            prod_model, _ = registry.get_production_model()
            base_model = getattr(prod_model, "base_model", prod_model)
            feat_names = getattr(base_model, "feature_names_in_", None)
            if feat_names is not None:
                app_state["feature_cols"] = [str(c) for c in feat_names]

            if app_state.get("controller") is None and not os.environ.get("PYTEST_CURRENT_TEST"):
                from xgboost import XGBClassifier
                from src.adaptation.controller import AdaptiveController

                cfg = load_config()
                fcols = list(app_state.get("feature_cols") or [])
                ref_df = None
                parquet_path = Path("data/processed/transactions_concept_d70.parquet")
                if parquet_path.exists() and fcols:
                    full_df = pd.read_parquet(parquet_path)
                    train_slice = full_df[full_df["TX_DATETIME"] < full_df["TX_DATETIME"].min() + pd.Timedelta(days=60)]
                    ref_df = train_slice.tail(2000).reset_index(drop=True)
                if ref_df is None or len(ref_df) < 50:
                    cols_map = {c: [0.0] * 60 for c in (fcols or ["TX_AMOUNT"])}
                    cols_map["TX_DATETIME"] = pd.date_range("2023-01-01", periods=60, freq="h")
                    cols_map["TX_FRAUD"] = [1 if i == 0 else 0 for i in range(60)]
                    ref_df = pd.DataFrame(cols_map)
                    if not fcols:
                        fcols = ["TX_AMOUNT"]

                xp = cfg["models"]["xgboost"]
                def _xgb_factory():
                    return XGBClassifier(
                        n_estimators=xp["n_estimators"],
                        max_depth=xp["max_depth"],
                        learning_rate=xp["learning_rate"],
                        subsample=xp["subsample"],
                        colsample_bytree=xp["colsample_bytree"],
                        random_state=xp["random_state"],
                        eval_metric=xp["eval_metric"],
                        n_jobs=-1,
                    )

                app_state["controller"] = AdaptiveController(
                    production_model=prod_model,
                    model_factory=_xgb_factory,
                    registry=registry,
                    feature_cols=fcols,
                    reference_df=ref_df,
                    cfg=cfg,
                )
        log.info(f"Model registry loaded (production=v{registry.production_version}, controller={'ready' if app_state.get('controller') else 'none'}).")
    except Exception as e:
        log.warning(f"Registry not initialized: {e}")
    yield
    log.info("AdaptGuard AI API shutting down.")


# ============================================================
# FastAPI Application
# ============================================================

app = FastAPI(
    title       = "AdaptGuard AI",
    description = (
        "Drift-Aware Adaptive Fraud Detection API.\n\n"
        "Research prototype — results are TBD until experiments complete."
    ),
    version     = "1.0.0",
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# ============================================================
# Schemas
# ============================================================

class TransactionRequest(BaseModel):
    transaction_id: Optional[int]   = Field(None,  description="Unique transaction identifier")
    tx_datetime:    str              = Field(...,   description="Transaction timestamp (ISO format)")
    customer_id:    str              = Field(...,   description="Customer identifier")
    terminal_id:    str              = Field(...,   description="Terminal/merchant identifier")
    tx_amount:      float            = Field(...,   ge=0, description="Transaction amount")
    payment_channel: Optional[str]  = Field("card", description="online | card | mobile")
    features:       Optional[dict]  = Field(None,  description="Pre-computed engineered features")


class PredictionResponse(BaseModel):
    transaction_id:   Optional[int]
    fraud_probability: float
    decision:          str           # "FRAUD" | "LEGITIMATE"
    model_version:     int
    inference_latency_ms: float
    timestamp:         str


class DriftStatusResponse(BaseModel):
    # Overall fused severity
    drift_detected:       bool
    severity_level:       str
    severity_score:       float
    explanation:          str
    timestamp:            str
    # Channel 3 — Performance drift (label-required)
    adwin_signal:         bool = False
    ph_signal:            bool = False
    error_rate:           float = 0.0
    error_trend:          float = 0.0
    # Channel 1 — Data drift (label-free)
    max_psi:              float = 0.0
    data_drift_detected:  bool = False
    # Channel 2 — Prediction drift (label-free)
    pred_drift_detected:  bool = False
    pred_mean_shift:      float = 0.0
    pred_entropy_delta:   float = 0.0
    pred_low_conf_frac:   float = 0.0
    pred_scores_seen:     int = 0
    # Persistence
    persistence_any:       bool = False
    persistence_all:       bool = False
    persistence_data_frac: float = 0.0
    persistence_pred_frac: float = 0.0
    persistence_perf_frac: float = 0.0


class ModelInfoResponse(BaseModel):
    production_version: Optional[int]
    model_name:         str
    status:             str
    train_start:        str
    train_end:          str
    metrics:            dict
    adaptation_count:   int
    rejection_count:    int
    rollback_count:     int


class MetricsResponse(BaseModel):
    pr_auc:    float
    recall:    float
    precision: float
    f1:        float
    fpr:       float
    n_samples: int
    timestamp: str


class AdaptRequest(BaseModel):
    reason: Optional[str] = "manual_trigger"


class RollbackRequest(BaseModel):
    reason: Optional[str] = "manual_rollback"


class LifecycleEventResponse(BaseModel):
    event_id:          str
    state:             str
    timestamp:         str
    model_version:     Optional[int] = None
    candidate_version: Optional[int] = None
    reason:            str = ""
    metadata:          dict = Field(default_factory=dict)


class EventsListResponse(BaseModel):
    events: list[LifecycleEventResponse]
    total:  int
    limit:  int
    offset: int


class DataQualitySummaryResponse(BaseModel):
    available:           bool
    total_batches:       int = 0
    total_with_issues:   int = 0
    total_with_errors:   int = 0
    total_with_warnings: int = 0
    issue_rate:          float = 0.0
    error_rate:          float = 0.0
    warning_rate:        float = 0.0
    last_result:         Optional[dict] = None
    note:                Optional[str] = None


# ============================================================
# Endpoints
# ============================================================

@app.get("/", tags=["Health"])
async def root():
    return {
        "system":  "AdaptGuard AI",
        "version": "1.0.0",
        "status":  "running",
        "uptime":  app_state["start_time"],
        "note":    "Research prototype — results are TBD until experiments complete.",
    }


@app.get("/health", tags=["Health"])
async def health():
    registry = app_state.get("registry")
    return {
        "status":           "ok",
        "production_model": registry.production_version if registry else None,
        "n_predictions":    app_state["n_predictions"],
        "timestamp":        datetime.utcnow().isoformat(),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: TransactionRequest):
    """
    Generate a fraud prediction for a single transaction.

    Input: Transaction features
    Output: Fraud probability, binary decision, model version, latency
    """
    registry = app_state.get("registry")
    if registry is None or registry.production_version is None:
        raise HTTPException(status_code=503, detail="No production model available.")

    t0 = time.time()

    try:
        prod_model, record = registry.get_production_model()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model load error: {e}")

    # Build feature vector from request (deriving calendar fields + optional custom features)
    try:
        dt = pd.to_datetime(request.tx_datetime)
    except Exception:
        dt = pd.Timestamp.utcnow()

    row_vals: dict[str, Any] = {
        "TX_AMOUNT": float(request.tx_amount),
        "TX_HOUR": int(dt.hour),
        "TX_DAY": int(dt.day),
        "TX_DAY_OF_WEEK": int(dt.dayofweek),
        "TX_IS_WEEKEND": int(dt.dayofweek >= 5),
        "TX_MONTH": int(dt.month),
        "TX_DAY_OF_YEAR": int(dt.dayofyear),
        "TX_TIME_SINCE_PREV": -1.0,
    }
    if request.features:
        row_vals.update(request.features)

    base_model = getattr(prod_model, "base_model", prod_model)
    model_feats = getattr(base_model, "feature_names_in_", None)
    if model_feats is not None:
        expected_cols = [str(c) for c in model_feats]
    elif app_state.get("feature_cols"):
        expected_cols = list(app_state["feature_cols"])
    else:
        expected_cols = list(row_vals.keys())

    aligned_row = {col: row_vals.get(col, 0.0) for col in expected_cols}
    X = pd.DataFrame([aligned_row], columns=expected_cols)

    try:
        proba = prod_model.predict_proba(X)[:, 1]
        prob  = float(proba[0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

    latency_ms = (time.time() - t0) * 1000
    app_state["n_predictions"] += 1
    ctrl = app_state.get("controller")
    if ctrl is not None and ctrl.flags.get("use_drift_detection", True):
        ctrl.orchestrator.update_prediction_score(prob)

    return PredictionResponse(
        transaction_id      = request.transaction_id,
        fraud_probability   = round(prob, 4),
        decision            = "FRAUD" if prob >= 0.5 else "LEGITIMATE",
        model_version       = record.version,
        inference_latency_ms = round(latency_ms, 3),
        timestamp           = datetime.utcnow().isoformat(),
    )


@app.get("/drift", response_model=DriftStatusResponse, tags=["Monitoring"])
async def get_drift_status():
    """Get current drift monitoring status from both channels."""
    controller = app_state.get("controller")

    if controller is None:
        # Return demo status when controller not initialized
        return DriftStatusResponse(
            drift_detected = False,
            severity_level = "NONE",
            severity_score = 0.0,
            adwin_signal   = False,
            max_psi        = 0.0,
            error_rate     = 0.0,
            explanation    = "Controller not initialized — run experiments first.",
            timestamp      = datetime.utcnow().isoformat(),
        )

    status = controller.get_status()
    return DriftStatusResponse(
        drift_detected      = status["severity_level"] not in ("NONE", "LOW"),
        severity_level      = status["severity_level"],
        severity_score      = round(status["severity_score"], 4),
        explanation         = (
            f"Production v{status['production_version']} | "
            f"Sev={status['severity_level']} | "
            f"Persistent={status['persistence_any']}"
        ),
        timestamp           = datetime.utcnow().isoformat(),
        # Channel 3
        adwin_signal        = status["adwin_signal"],
        ph_signal           = status.get("ph_signal", False),
        error_rate          = round(status["error_rate"], 4),
        error_trend         = round(status.get("error_trend", 0.0), 4),
        # Channel 1
        max_psi             = round(status["max_psi"], 4),
        data_drift_detected = status.get("data_drift_detected", False),
        # Channel 2
        pred_drift_detected  = status.get("pred_drift_detected", False),
        pred_mean_shift      = round(status.get("pred_mean_shift", 0.0), 4),
        pred_entropy_delta   = round(status.get("pred_entropy_delta", 0.0), 4),
        pred_low_conf_frac   = round(status.get("pred_low_conf_frac", 0.0), 4),
        pred_scores_seen     = status.get("pred_scores_seen", 0),
        # Persistence
        persistence_any      = status.get("persistence_any", False),
        persistence_all      = status.get("persistence_all", False),
        persistence_data_frac = round(status.get("persistence_data_frac", 0.0), 3),
        persistence_pred_frac = round(status.get("persistence_pred_frac", 0.0), 3),
        persistence_perf_frac = round(status.get("persistence_perf_frac", 0.0), 3),
    )


@app.get("/model", response_model=ModelInfoResponse, tags=["Model"])
async def get_model_info():
    """Get current production model metadata."""
    registry = app_state.get("registry")
    if registry is None or registry.production_version is None:
        raise HTTPException(status_code=503, detail="No production model.")

    _, record = registry.get_production_model()
    controller = app_state.get("controller")

    return ModelInfoResponse(
        production_version = record.version,
        model_name         = record.name,
        status             = record.status,
        train_start        = record.train_start,
        train_end          = record.train_end,
        metrics            = record.metrics,
        adaptation_count   = controller.adaptation_count if controller else 0,
        rejection_count    = controller.rejection_count  if controller else 0,
        rollback_count     = registry.rollback_count,
    )


@app.get("/drift/channels", tags=["Monitoring"])
async def get_drift_channels():
    """
    Get per-channel drift breakdown for the 3-channel architecture.

    Returns a detailed view of:
      - Channel 1: Data drift (PSI/KS/MMD)
      - Channel 2: Prediction drift (score distribution)
      - Channel 3: Performance drift (ADWIN/PH, label-required)
      - Persistence status per channel
    """
    controller = app_state.get("controller")
    if controller is None:
        return {
            "channel_1_data":       {"active": False, "max_psi": 0.0, "drift_detected": False},
            "channel_2_prediction": {"active": False, "mean_shift": 0.0, "drift_detected": False},
            "channel_3_performance": {"active": False, "adwin": False, "error_rate": 0.0},
            "persistence":          {"any": False, "all": False},
            "severity":             {"level": "NONE", "score": 0.0},
            "note": "Controller not initialized.",
        }

    s = controller.get_status()
    return {
        "channel_1_data": {
            "label_required":    False,
            "fires":             "immediately on transaction arrival",
            "drift_detected":    s["data_drift_detected"],
            "max_psi":           s["max_psi"],
            "persistence_frac":  s["persistence_data_frac"],
        },
        "channel_2_prediction": {
            "label_required":    False,
            "fires":             "immediately on every model prediction",
            "drift_detected":    s["pred_drift_detected"],
            "mean_shift":        s["pred_mean_shift"],
            "entropy_delta":     s["pred_entropy_delta"],
            "low_conf_frac":     s["pred_low_conf_frac"],
            "scores_seen":       s["pred_scores_seen"],
            "persistence_frac":  s["persistence_pred_frac"],
        },
        "channel_3_performance": {
            "label_required":    True,
            "fires":             "after confirmed label (1–7 day delay)",
            "adwin_signal":      s["adwin_signal"],
            "ph_signal":         s.get("ph_signal", False),
            "error_rate":        s["error_rate"],
            "error_trend":       s.get("error_trend", 0.0),
            "persistence_frac":  s["persistence_perf_frac"],
        },
        "persistence": {
            "any_channel_persistent": s["persistence_any"],
            "all_channels_persistent": s["persistence_all"],
        },
        "severity": {
            "level": s["severity_level"],
            "score": s["severity_score"],
        },
        "adaptation_lifecycle": {
            "adaptation_count": s["adaptation_count"],
            "rejection_count":  s["rejection_count"],
            "rollback_count":   s["rollback_count"],
        },
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/metrics", response_model=MetricsResponse, tags=["Monitoring"])
async def get_metrics():
    """Get current model performance metrics."""
    controller = app_state.get("controller")

    if controller is None:
        return MetricsResponse(
            pr_auc=0.0, recall=0.0, precision=0.0,
            f1=0.0, fpr=0.0, n_samples=0,
            timestamp=datetime.utcnow().isoformat(),
        )

    history = controller._rolling.history
    if history:
        latest = history[-1]
        return MetricsResponse(
            pr_auc    = round(latest.get("pr_auc", 0.0), 4),
            recall    = round(latest.get("recall", 0.0), 4),
            precision = round(latest.get("precision", 0.0), 4),
            f1        = round(latest.get("f1", 0.0), 4),
            fpr       = round(latest.get("fpr", 0.0), 4),
            n_samples = latest.get("n_total", 0),
            timestamp = datetime.utcnow().isoformat(),
        )

    return MetricsResponse(
        pr_auc=0.0, recall=0.0, precision=0.0,
        f1=0.0, fpr=0.0, n_samples=0,
        timestamp=datetime.utcnow().isoformat(),
    )


@app.post("/adapt", tags=["Control"])
async def trigger_adaptation(request: AdaptRequest):
    """
    Manually trigger an adaptation cycle.

    RESEARCH/DEMO USE ONLY. Not for unrestricted production access.
    """
    controller = app_state.get("controller")
    if controller is None:
        raise HTTPException(status_code=503, detail="Controller not initialized.")

    log.info(f"Manual adaptation triggered: reason={request.reason}")
    if hasattr(controller, "lifecycle_log"):
        from src.adaptation.lifecycle import LifecycleState
        controller.lifecycle_log.log_event(
            state=LifecycleState.MONITOR,
            model_version=controller.registry.production_version,
            reason=f"Manual trigger requested: {request.reason}",
        )
    return {
        "triggered": True,
        "reason":    request.reason,
        "timestamp": datetime.utcnow().isoformat(),
        "note":      f"Manual trigger logged for v{controller.registry.production_version}.",
    }


@app.post("/rollback", tags=["Control"])
async def trigger_rollback(request: RollbackRequest):
    """
    Manually trigger a model rollback.

    RESEARCH/DEMO USE ONLY.
    This rolls back from current production to the most recent stable archived model.
    """
    registry = app_state.get("registry")
    if registry is None:
        raise HTTPException(status_code=503, detail="Registry not initialized.")

    try:
        restored_version = registry.rollback(reason=request.reason or "manual_rollback")
        return {
            "success":          True,
            "restored_version": restored_version,
            "reason":           request.reason,
            "timestamp":        datetime.utcnow().isoformat(),
        }
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/history", tags=["Monitoring"])
async def get_adaptation_history():
    """Get full history of adaptation events."""
    controller = app_state.get("controller")
    if controller is None:
        return {"events": [], "total": 0}

    events = [
        {
            "timestamp":       e.timestamp,
            "action":          e.action,
            "severity_level":  e.severity_level,
            "severity_score":  e.severity_score,
            "production_v":    e.production_v,
            "candidate_v":     e.candidate_v,
            "validation":      e.validation_result,
        }
        for e in controller.adaptation_events
    ]

    return {
        "events":           events,
        "total":            len(events),
        "adaptation_count": controller.adaptation_count,
        "rejection_count":  controller.rejection_count,
    }


# ============================================================
# Phase F: Lifecycle Events, Data Quality & Timeline Endpoints
# ============================================================

@app.get("/events", response_model=EventsListResponse, tags=["Lifecycle"])
async def get_lifecycle_events(
    state:   Optional[str] = None,
    version: Optional[int] = None,
    limit:   int = 100,
    offset:  int = 0,
):
    """
    Get structured model lifecycle events from LifecycleEventLog.

    Exposes auditable model lifecycle transitions:
    TRAIN -> VALIDATE -> REJECT / PROMOTE -> DEPLOY -> MONITOR -> DEGRADE -> ROLLBACK
    """
    controller = app_state.get("controller")
    log_source = None
    if app_state.get("lifecycle_log") is not None:
        log_source = app_state["lifecycle_log"]
    elif controller is not None and hasattr(controller, "lifecycle_log"):
        log_source = controller.lifecycle_log

    if log_source is None:
        return EventsListResponse(events=[], total=0, limit=limit, offset=offset)

    events = log_source.get_events(state=state, version=version)
    total = len(events)
    paged = events[offset : offset + limit]

    events_data = [
        LifecycleEventResponse(
            event_id          = e.event_id,
            state             = e.state,
            timestamp         = e.timestamp,
            model_version     = e.model_version,
            candidate_version = e.candidate_version,
            reason            = e.reason or "",
            metadata          = e.metadata or {},
        )
        for e in paged
    ]
    return EventsListResponse(events=events_data, total=total, limit=limit, offset=offset)


@app.get("/quality", response_model=DataQualitySummaryResponse, tags=["Monitoring"])
async def get_quality_summary():
    """
    Get latest data-quality monitoring summary.

    Reports:
    - Integrity errors (schema, missing values, duplicates, amounts, timestamps, labels)
    - Statistical warnings (rolling fraud-rate out-of-envelope)
    - Batch counts, issue rates, error rates, and warning rates.
    """
    summary = None
    if app_state.get("quality_monitor") is not None:
        summary = app_state["quality_monitor"].summary()
    elif app_state.get("quality_summary") is not None:
        summary = app_state["quality_summary"]

    if summary is None:
        return DataQualitySummaryResponse(
            available           = False,
            total_batches       = 0,
            total_with_issues   = 0,
            total_with_errors   = 0,
            total_with_warnings = 0,
            issue_rate          = 0.0,
            error_rate          = 0.0,
            warning_rate        = 0.0,
            last_result         = None,
            note                = "Data quality monitoring has not been executed yet.",
        )

    return DataQualitySummaryResponse(
        available           = True,
        total_batches       = summary.get("total_batches", 0),
        total_with_issues   = summary.get("total_with_issues", 0),
        total_with_errors   = summary.get("total_with_errors", 0),
        total_with_warnings = summary.get("total_with_warnings", 0),
        issue_rate          = round(float(summary.get("issue_rate", 0.0)), 4),
        error_rate          = round(float(summary.get("error_rate", 0.0)), 4),
        warning_rate        = round(float(summary.get("warning_rate", 0.0)), 4),
        last_result         = summary.get("last_result"),
        note                = None,
    )


@app.get("/timeline", tags=["Evaluation"])
async def get_timeline_data():
    """
    Get detection and recovery timeline data.

    Exposes the 8-stage drift timeline and recovery analysis:
    onset -> first detection -> persistence -> adaptation decision ->
    challenger training -> validation -> promotion/rejection -> recovery.
    """
    if app_state.get("timeline_tracker") is not None:
        return app_state["timeline_tracker"].to_dict()
    elif app_state.get("timeline_data") is not None:
        return app_state["timeline_data"]
    controller = app_state.get("controller")
    if controller is not None and hasattr(controller, "get_timeline_tracker"):
        tracker = controller.get_timeline_tracker()
        return tracker.to_dict()

    return {
        "timelines":  [],
        "recoveries": [],
        "summaries":  [],
        "note":       "No timeline data recorded yet.",
    }


if __name__ == "__main__":
    import uvicorn
    cfg = load_config()
    uvicorn.run(
        "api.main:app",
        host   = cfg["api"]["host"],
        port   = cfg["api"]["port"],
        reload = cfg["api"]["reload"],
    )
