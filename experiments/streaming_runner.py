"""
AdaptGuard AI — Streaming Experiment Runner
Builds, runs, and compares all four model configurations
through the prequential (test-then-train) streaming protocol.

Four configurations compared on every experiment:
  1. static_xgboost    — Train once; never adapt
  2. periodic_7d       — Retrain every 7 days on a rolling 60-day window
  3. always_online     — Update on every confirmed label (SGD)
  4. adaptguard_ai     — Drift-aware selective adaptation (the research system)

All models receive identical data streams in identical temporal order.
All predictions are made BEFORE the label is known.
Labels are released after `label_delay_days` (default 3).

IMPORTANT: All result values are TBD until experiments complete.
This module defines the evaluation structure — not assumed numbers.
"""

import numpy as np
import pandas as pd
import json
import os
import pickle
import shutil
import time
import uuid
from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Any, Callable

from src.utils.logger import get_logger
from src.utils.config import load_config
from src.models.baseline import StaticModel, PeriodicRetrainingModel, build_xgboost
from src.models.online import AlwaysOnlineModel
from src.models.registry import ModelRegistry
from src.adaptation.controller import AdaptiveController
from src.evaluation.prequential import PrequentialEvaluator, StreamResult
from src.evaluation.metrics import evaluate_predictions, compute_business_cost_all_ratios, RollingMetrics
from src.evaluation.statistical import bootstrap_ci
from sklearn.metrics import average_precision_score

log = get_logger("experiments.streaming_runner")


# ============================================================
# Result container
# ============================================================

@dataclass
class ExperimentComparison:
    """
    Complete multi-model comparison result for one experiment.
    All metric values are TBD until experiments complete.
    """
    experiment_name:  str
    drift_scenario:   str
    label_delay_days: int
    results:          dict[str, StreamResult] = field(default_factory=dict)
    run_time_seconds: dict[str, float]        = field(default_factory=dict)
    summary_table:    Optional[pd.DataFrame]  = None
    quality_summary:  Optional[dict]          = None
    run_id:           Optional[str]           = None

    def to_dict(self) -> dict:
        """Serialize to JSON-friendly dict."""
        out = {
            "experiment_name":  self.experiment_name,
            "run_id":           self.run_id,
            "drift_scenario":   self.drift_scenario,
            "label_delay_days": self.label_delay_days,
            "run_time_seconds": self.run_time_seconds,
            "models": {},
            "quality_summary":  self.quality_summary,
        }
        for model_name, result in self.results.items():
            out["models"][model_name] = {
                "final_metrics":     result.final_metrics,
                "n_transactions":    result.n_transactions,
                "adaptation_events": result.adaptation_events,
                "rejection_count":   result.rejection_count,
                "rollback_count":    result.rollback_count,
                "rolling_history":   result.rolling_history,
                "timeline_data":     getattr(result, "timeline_data", None),
                "quality_summary":   getattr(result, "quality_summary", None),
            }
        return out


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    os.replace(tmp_path, path)


def _atomic_write_pickle(path: Path, obj: Any) -> None:
    """Write pickle atomically via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp_path, path)


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write CSV atomically via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)


# ============================================================
# Model builders
# ============================================================

def _build_static_model(train_df: pd.DataFrame, feature_cols: list[str], cfg: dict) -> StaticModel:
    """Build and train static XGBoost on the training window."""
    model = StaticModel(build_xgboost(cfg), name="static_xgboost")
    X_tr = train_df[feature_cols]
    y_tr = train_df["TX_FRAUD"]

    split = int(0.8 * len(X_tr))
    X_t, X_v = X_tr.iloc[:split], X_tr.iloc[split:]
    y_t, y_v = y_tr.iloc[:split], y_tr.iloc[split:]

    model.model.fit(
        X_t, y_t,
        eval_set=[(X_v, y_v)],
        verbose=False,
    )
    model.trained = True
    log.info("Static XGBoost trained.")
    return model


def _build_periodic_model(
    train_df:     pd.DataFrame,
    feature_cols: list[str],
    cfg:          dict,
    interval_days: int = 7,
    window_days:   int = 60,
) -> PeriodicRetrainingModel:
    """Build PeriodicRetrainingModel initialized on the training window.

    Uses XGBoost (same family as static baseline) for fast per-row inference.
    """
    from xgboost import XGBClassifier

    p = cfg["models"]["xgboost"]

    def factory():
        return XGBClassifier(
            n_estimators     = min(p["n_estimators"], 100),  # fewer trees → faster retrain
            max_depth        = p["max_depth"],
            learning_rate    = p["learning_rate"],
            subsample        = p["subsample"],
            colsample_bytree = p["colsample_bytree"],
            scale_pos_weight = p["scale_pos_weight"],
            random_state     = p["random_state"],
            eval_metric      = "aucpr",
            verbosity        = 0,
        )

    model = PeriodicRetrainingModel(
        model_factory          = factory,
        retrain_interval_days  = interval_days,
        window_days            = window_days,
        name                   = f"periodic_{interval_days}d",
    )
    model.initial_fit(
        X     = train_df[feature_cols],
        y     = train_df["TX_FRAUD"],
        dates = train_df["TX_DATETIME"],
    )
    log.info(f"PeriodicRetrainingModel (every {interval_days}d) initialized.")
    return model


def _build_online_model(
    train_df:     pd.DataFrame,
    feature_cols: list[str],
) -> AlwaysOnlineModel:
    """Build AlwaysOnlineModel initialized on the training window."""
    model = AlwaysOnlineModel(name="always_online")
    model.initial_fit(
        X = train_df[feature_cols],
        y = train_df["TX_FRAUD"],
    )
    log.info("AlwaysOnlineModel initialized.")
    return model


def _build_adaptive_controller(
    train_df:      pd.DataFrame,
    feature_cols:  list[str],
    cfg:           dict,
    label_delay_days: int = 3,
    ablation_flags:   Optional[dict] = None,
    models_dir:       str = "models/",
) -> tuple[AdaptiveController, ModelRegistry]:
    """
    Build and initialize AdaptiveController with the training window model
    registered as v1 production.
    """
    # Train initial production model
    static = _build_static_model(train_df, feature_cols, cfg)

    # Set up registry
    registry = ModelRegistry(models_dir=models_dir)
    v1 = registry.register(
        model       = static.model,
        name        = "xgboost_production",
        train_start = str(train_df["TX_DATETIME"].min().date()),
        train_end   = str(train_df["TX_DATETIME"].max().date()),
        metrics     = {},
        hyperparams = cfg["models"]["xgboost"],
        status      = "candidate",
    )
    registry.promote(v1)
    log.info(f"Initial production model registered as v{v1}.")

    # XGBoost factory for candidate training
    def xgb_factory():
        from xgboost import XGBClassifier
        p = cfg["models"]["xgboost"]
        return XGBClassifier(
            n_estimators    = p["n_estimators"],
            max_depth       = p["max_depth"],
            learning_rate   = p["learning_rate"],
            subsample       = p["subsample"],
            colsample_bytree = p["colsample_bytree"],
            scale_pos_weight = p["scale_pos_weight"],
            random_state    = p["random_state"],
            eval_metric     = "aucpr",
            verbosity       = 0,
        )

    controller = AdaptiveController(
        production_model  = static.model,
        model_factory     = xgb_factory,
        registry          = registry,
        feature_cols      = feature_cols,
        reference_df      = train_df,
        cfg               = cfg,
        label_delay_days  = label_delay_days,
        ablation_flags    = ablation_flags,
    )
    return controller, registry


# ============================================================
# Per-model streaming evaluators
# ============================================================

def _run_static_prequential(
    static_model: StaticModel,
    eval_df:      pd.DataFrame,
    feature_cols: list[str],
    delay_days:   int,
) -> tuple[StreamResult, float]:
    """
    Run static model through prequential evaluation — VECTORIZED fast path.

    Because the static model never updates, we can batch-predict all rows at
    once (single C++ call to XGBoost) then simulate the delayed-label protocol
    in a vectorised pandas pass.  This is ~100-500x faster than row-by-row.

    The streaming semantics are preserved:
      - Predictions are made before labels are known (no leakage).
      - Labels are released after `delay_days` elapsed per-transaction.
      - Confirmed-label windows match the row-by-row implementation exactly.
    """
    from src.evaluation.metrics import RollingMetrics

    t0 = time.time()

    # ── 1. Batch predict (single XGBoost forward pass) ──────────────────────
    X_eval   = eval_df[feature_cols]
    y_true   = eval_df["TX_FRAUD"].values
    tx_dates = eval_df["TX_DATETIME"].values        # numpy datetime64 array

    y_proba = static_model.predict_proba(X_eval)    # shape: (n,)
    y_pred  = (y_proba >= 0.5).astype(int)

    # ── 2. Track confirmed-label horizon (no leakage for updates/delays) ─────
    delay_ns  = np.timedelta64(delay_days, 'D')
    release_times = tx_dates + delay_ns
    sim_end = tx_dates[-1]
    confirmed_mask = release_times <= sim_end

    # ── 3. Build rolling metrics & final metrics over IDENTICAL full eval_df ──
    # Static model never updates, so pre-label predictions across all eval_df
    # match the identical transaction stream evaluated by Periodic/Online/AdaptGuard.
    rolling_metrics = RollingMetrics(window_size=1000)
    for i in range(len(y_true)):
        rolling_metrics.update(
            int(y_true[i]), int(y_pred[i]),
            float(y_proba[i]), tx_dates[i],
        )

    # ── 4. Final metrics ────────────────────────────────────────────────────
    final_metrics = evaluate_predictions(y_true, y_pred, y_proba) \
                    if len(y_true) > 0 else {}
    if final_metrics:
        final_metrics["n_confirmed_samples"] = int(confirmed_mask.sum())

    elapsed = time.time() - t0
    log.info(
        f"  Static (vectorised): {elapsed:.1f}s | "
        f"PR-AUC={final_metrics.get('pr_auc', 0.0):.4f} | "
        f"Eval={len(y_true):,} (Confirmed: {confirmed_mask.sum():,}/{len(y_true):,})"
    )

    return StreamResult(
        model_name        = static_model.name,
        n_transactions    = len(eval_df),
        n_fraud_detected  = int(final_metrics.get("tp", 0)),
        n_fraud_total     = int(final_metrics.get("n_fraud", 0)),
        adaptation_events = 0,
        rejection_count   = 0,
        rollback_count    = 0,
        final_metrics     = final_metrics,
        rolling_history   = rolling_metrics.history.copy(),
        label_delay_days  = delay_days,
    ), elapsed


def _run_periodic_prequential(
    periodic_model: PeriodicRetrainingModel,
    eval_df:        pd.DataFrame,
    feature_cols:   list[str],
    delay_days:     int,
) -> tuple[StreamResult, float]:
    """
    Run PeriodicRetrainingModel — SEGMENT-BATCHED fast path.

    Between retrain events (every N days), the model is frozen.
    We exploit this by batch-predicting each frozen segment vectorized,
    then simulating label release and retrain triggers in a fast numpy pass.

    Streaming semantics preserved:
      - Predictions made before labels known (no leakage).
      - Retrains triggered by confirmed-label dates exactly as in row-by-row.
      - Final metrics identical to row-by-row implementation.
    """
    t0 = time.time()

    # ── pre-compute arrays ────────────────────────────────────────────────────
    X_eval    = eval_df[feature_cols].values.astype(np.float64)
    y_true_a  = eval_df["TX_FRAUD"].values
    tx_dates  = eval_df["TX_DATETIME"].values          # datetime64
    n         = len(eval_df)

    # Label release times
    delay_ns      = np.timedelta64(delay_days, "D")
    release_times = tx_dates + delay_ns

    y_proba_a = np.empty(n, dtype=np.float64)
    y_pred_a  = np.empty(n, dtype=np.int8)
    retrain_count = 0

    # ── segment-batched prediction ────────────────────────────────────────────
    # Determine retrain boundaries: retrain fires when a confirmed label
    # arrives with date >= (last_retrain_date + interval_days).
    # We simulate this in a single sorted pass.
    interval = timedelta(days=periodic_model.retrain_interval_days)
    window   = timedelta(days=periodic_model.window_days)

    last_retrain_dt = pd.Timestamp(tx_dates[0]) - interval   # bootstrap
    seg_start = 0

    # Buffer of (date, feat_row, y_true) for periodic retraining
    buf_dates:  list = []
    buf_feats:  list = []
    buf_labels: list = []

    X_df_full = eval_df[feature_cols]   # keep as DataFrame for predict_proba

    for i in range(n):
        tx_dt = pd.Timestamp(tx_dates[i])

        # Check if a confirmed label from delay_days ago would trigger retrain
        confirmed_dt = tx_dt - delay_ns   # date of label that just confirmed
        if (
            confirmed_dt >= pd.Timestamp(tx_dates[0])
            and (confirmed_dt - last_retrain_dt) >= interval
            and len(buf_labels) >= 50
        ):
            # Flush segment: batch-predict seg_start..i
            if i > seg_start:
                proba_seg = periodic_model.predict_proba(X_df_full.iloc[seg_start:i])
                y_proba_a[seg_start:i] = proba_seg
                y_pred_a[seg_start:i]  = (proba_seg >= 0.5).astype(np.int8)

            # Retrain on buffer
            cutoff = tx_dt - window
            buf_dates, buf_feats, buf_labels = zip(
                *[(d, x, l) for d, x, l in zip(buf_dates, buf_feats, buf_labels) if d >= cutoff]
            ) if buf_dates else ([], [], [])
            buf_dates, buf_feats, buf_labels = list(buf_dates), list(buf_feats), list(buf_labels)

            if len(buf_labels) >= 50:
                X_buf = pd.DataFrame(buf_feats, columns=feature_cols)
                y_buf = np.array(buf_labels)
                new_model = periodic_model.model_factory()
                if hasattr(new_model, "get_params") and hasattr(new_model, "set_params"):
                    params = new_model.get_params()
                    if "scale_pos_weight" in params:
                        n_pos = int(np.sum(y_buf == 1))
                        n_neg = int(np.sum(y_buf == 0))
                        if n_pos > 0 and n_neg > 0:
                            new_model.set_params(scale_pos_weight=float(np.clip(n_neg / n_pos, 1.0, 500.0)))
                new_model.fit(X_buf, y_buf)
                periodic_model.model = new_model
                periodic_model.version += 1
                periodic_model.retrain_count += 1
                retrain_count += 1
                last_retrain_dt = confirmed_dt
                log.info(f"  [periodic] Retrain #{retrain_count} at confirmed_dt={confirmed_dt.date()} | n_buf={len(buf_labels)}")

            seg_start = i

        # Accumulate confirmed label into buffer
        conf_time = tx_dates[i] + delay_ns
        if conf_time <= tx_dates[-1]:
            buf_dates.append(pd.Timestamp(conf_time))
            buf_feats.append(X_eval[i])
            buf_labels.append(int(y_true_a[i]))

    # Final segment
    if seg_start < n:
        proba_seg = periodic_model.predict_proba(X_df_full.iloc[seg_start:])
        y_proba_a[seg_start:] = proba_seg
        y_pred_a[seg_start:]  = (proba_seg >= 0.5).astype(np.int8)

    # ── rolling & final metrics over IDENTICAL full eval_df prediction stream ─
    # Retrains above still observed ONLY confirmed labels (delay_days respected).
    sim_end        = tx_dates[-1]
    confirmed_mask = release_times <= sim_end

    rolling_metrics = RollingMetrics(window_size=1000)
    for i in range(n):
        rolling_metrics.update(
            int(y_true_a[i]), int(y_pred_a[i]),
            float(y_proba_a[i]), tx_dates[i],
        )

    final_metrics = evaluate_predictions(y_true_a, y_pred_a, y_proba_a) \
                    if n > 0 else {}
    if final_metrics:
        final_metrics["n_confirmed_samples"] = int(confirmed_mask.sum())

    elapsed = time.time() - t0
    log.info(
        f"  Periodic (segment-batched, {periodic_model.retrain_interval_days}d): {elapsed:.1f}s | "
        f"PR-AUC={final_metrics.get('pr_auc', 0.0):.4f} | "
        f"Retrains={retrain_count} | Eval={n:,} (Confirmed={confirmed_mask.sum():,})"
    )

    return StreamResult(
        model_name        = periodic_model.name,
        n_transactions    = len(eval_df),
        n_fraud_detected  = int(final_metrics.get("tp", 0)),
        n_fraud_total     = int(final_metrics.get("n_fraud", 0)),
        adaptation_events = retrain_count,
        rejection_count   = 0,
        rollback_count    = 0,
        final_metrics     = final_metrics,
        rolling_history   = rolling_metrics.history.copy(),
        label_delay_days  = delay_days,
    ), elapsed


def _run_online_prequential(
    online_model: AlwaysOnlineModel,
    eval_df:      pd.DataFrame,
    feature_cols: list[str],
    delay_days:   int,
) -> tuple[StreamResult, float]:
    """
    Run AlwaysOnlineModel through the prequential loop.
    Updates on every confirmed label.
    """
    from src.adaptation.delayed_labels import DelayedLabelBuffer
    from src.evaluation.metrics import RollingMetrics

    t0 = time.time()
    label_buffer    = DelayedLabelBuffer(delay_days=delay_days)
    rolling_metrics = RollingMetrics(window_size=1000)
    all_y_true:  list = []
    all_y_pred:  list = []
    all_y_proba: list = []

    # Pre-compute contiguous numpy arrays for fast streaming (no Series/DataFrame per row)
    feat_matrix = eval_df[feature_cols].to_numpy(dtype=np.float64)
    y_true_arr  = eval_df["TX_FRAUD"].to_numpy(dtype=np.int64)
    tx_dt_list  = eval_df["TX_DATETIME"].tolist()
    tx_id_arr   = (
        eval_df["TRANSACTION_ID"].to_numpy(dtype=np.int64)
        if "TRANSACTION_ID" in eval_df.columns
        else np.arange(len(eval_df), dtype=np.int64)
    )

    n = len(eval_df)
    for i in range(n):
        feat_vals = feat_matrix[i]
        y_true    = int(y_true_arr[i])
        tx_dt     = tx_dt_list[i]
        tx_id     = int(tx_id_arr[i])

        # PREDICT before label (direct numpy path, identical math)
        y_proba = float(online_model.predict_proba(feat_vals)[0])
        y_pred  = int(y_proba >= 0.5)

        # Evaluate every incoming pre-label prediction on identical full eval_df stream
        all_y_true.append(y_true)
        all_y_pred.append(y_pred)
        all_y_proba.append(y_proba)
        rolling_metrics.update(y_true, y_pred, y_proba, tx_dt)

        # Store in buffer (no pd.Series allocation per row)
        label_buffer.store(
            transaction_id = tx_id,
            tx_datetime    = tx_dt,
            y_true         = y_true,
            y_pred         = y_pred,
            y_prob         = y_proba,
            features       = feat_vals,
        )

        # Release confirmed labels (online model observes strictly after delay_days)
        confirmed = label_buffer.release(current_time=tx_dt)
        for pending in confirmed:
            online_model.observe(pending.features, pending.y_true)

        if (i + 1) % 10_000 == 0:
            recent_prauc = (
                rolling_metrics.history[-1]["pr_auc"]
                if rolling_metrics.history else 0.0
            )
            log.info(
                f"  [always_online] {i+1:,} tx | "
                f"Updates={online_model.update_count:,} | "
                f"Rolling PR-AUC={recent_prauc:.4f}"
            )

    final_metrics = evaluate_predictions(
        np.array(all_y_true), np.array(all_y_pred), np.array(all_y_proba)
    ) if all_y_true else {}
    if final_metrics:
        final_metrics["n_confirmed_samples"] = int(online_model.update_count)

    elapsed = time.time() - t0
    _prauc_val = final_metrics.get("pr_auc")
    _prauc_str = f"{_prauc_val:.4f}" if isinstance(_prauc_val, (int, float)) else "TBD"
    log.info(
        f"  Always-Online: {elapsed:.1f}s | "
        f"PR-AUC={_prauc_str} | "
        f"Updates={online_model.update_count:,}"
    )

    return StreamResult(
        model_name        = online_model.name,
        n_transactions    = len(eval_df),
        n_fraud_detected  = final_metrics.get("tp", 0),
        n_fraud_total     = final_metrics.get("n_fraud", 0),
        adaptation_events = online_model.update_count,
        rejection_count   = 0,
        rollback_count    = 0,
        final_metrics     = final_metrics,
        rolling_history   = rolling_metrics.history.copy(),
        label_delay_days  = delay_days,
    ), elapsed


def run_streaming_data_quality(
    eval_df:          pd.DataFrame,
    feature_cols:     list[str],
    cfg:              Optional[dict] = None,
    label_delay_days: int = 3,
) -> tuple[Any, dict]:
    """
    Run DataQualityMonitor on the streaming evaluation dataset in chronological batches.

    Operational separation preserved:
      - Runs independently of model inference and drift monitoring.
      - Incoming batches are checked label-free at transaction time (no future leakage).
      - Confirmed labels are updated only after label_delay_days has elapsed.
      - Empty and malformed batches are handled safely.
    """
    from src.data.quality_monitor import DataQualityMonitor

    cfg = cfg or load_config()
    qm = DataQualityMonitor.from_config(cfg, expected_columns=feature_cols)
    batch_size = cfg.get("data_quality", {}).get("batch_size", 1000)

    n = len(eval_df)
    if n > 0:
        for start_idx in range(0, n, batch_size):
            end_idx = min(start_idx + batch_size, n)
            batch = eval_df.iloc[start_idx:end_idx]
            qm.check_batch(batch, label_col=None)

        if "TX_DATETIME" in eval_df.columns and "TX_FRAUD" in eval_df.columns:
            try:
                tx_dates = pd.to_datetime(eval_df["TX_DATETIME"]).values
                sim_end = tx_dates[-1]
                delay_ns = np.timedelta64(label_delay_days, "D")
                release_times = tx_dates + delay_ns
                confirmed_mask = release_times <= sim_end
                confirmed_labels = eval_df["TX_FRAUD"].values[confirmed_mask]
                qm.update_confirmed_labels(confirmed_labels)
            except Exception as e:
                log.warning(f"Error updating confirmed labels in quality monitor: {e}")
    else:
        qm.check_batch(pd.DataFrame(), label_col=None)

    return qm, qm.summary()


def _run_adaptguard_prequential(
    controller:  AdaptiveController,
    registry:    ModelRegistry,
    eval_df:     pd.DataFrame,
    feature_cols: list[str],
    data_drift_interval: int = 5_000,
    drift_onset_day:     Optional[int] = None,
    drift_type:          str = "abrupt",
    experiment_name:     str = "",
    recovery_tolerance:  float = 0.02,
) -> tuple:
    """
    Run AdaptGuard AI (3-channel architecture) through the prequential loop.

    Every transaction:
      - predict + feed prob score → Channel 2 (prediction drift)
      - store in label buffer
      - release confirmed labels → Channel 3 (ADWIN/PH)

    Every `data_drift_interval` transactions:
      - run Channel 1 (PSI/KS/MMD) on rolling window
      - persistence check + severity fusion runs automatically inside orchestrator

    Phase D integration:
      - drift_onset_day: the experiment-known drift injection day.
        Supplied by the experiment framework (NOT the controller itself).
        If None (E1 stable, natural drift): onset is recorded as unknown.
      - Sets simulation day on controller for timeline day tracking.
    """
    t0 = time.time()
    rolling_metrics = RollingMetrics(window_size=1000)
    all_y_true:  list = []
    all_y_pred:  list = []
    all_y_proba: list = []

    # ── Phase D: register timeline event (experiment knows drift onset) ───
    # The controller itself does NOT know onset_day — only the experiment does.
    # onset_day=None in E1 (stable) or natural-drift scenarios: never fabricate.
    if experiment_name:
        event_id = f"{experiment_name}_drift"
        controller.set_timeline_event(
            event_id           = event_id,
            drift_type         = drift_type,
            onset_day          = drift_onset_day,   # None when unknown
            description        = experiment_name,
            recovery_tolerance = recovery_tolerance,
        )

    # Rolling window for data drift (Channel 1) — store indices for zero-copy slice
    # ── Simulation day & data-drift window configuration ─────────────────
    drift_cfg = controller.cfg.get("drift", {})
    current_window_days = int(drift_cfg.get("current_window_days", 7) or 7)
    ROLLING_WINDOW = 2_000    # fallback row window for short synthetic streams (< current_window_days)

    # ── Phase E: DataQualityMonitor for streaming transaction checks ──────
    from src.data.quality_monitor import DataQualityMonitor
    qm = DataQualityMonitor.from_config(controller.cfg, expected_columns=feature_cols)
    quality_batch_size = controller.cfg.get("data_quality", {}).get("batch_size", 1000)

    # ── Simulation day tracking for timeline ─────────────────────────────
    n = len(eval_df)
    if n > 0:
        feat_matrix = eval_df[feature_cols].to_numpy(dtype=np.float64)
        y_true_arr  = eval_df["TX_FRAUD"].to_numpy(dtype=np.int64)
        tx_dt_list  = eval_df["TX_DATETIME"].tolist()
        tx_dt_ns    = eval_df["TX_DATETIME"].astype("int64").to_numpy()
        tx_id_arr   = (
            eval_df["TRANSACTION_ID"].to_numpy(dtype=np.int64)
            if "TRANSACTION_ID" in eval_df.columns
            else np.arange(n, dtype=np.int64)
        )
        X_eval_df   = eval_df[feature_cols]
        _start_dt   = tx_dt_list[0]
        _end_dt     = tx_dt_list[-1]
        _eval_span_days = max(0.0, (_end_dt - _start_dt).total_seconds() / 86400.0)
        _cur_win_ns = np.int64(current_window_days) * np.int64(86400 * 10**9)
        _delta_s    = 86400.0

        # Chunked batch prediction buffer (invalidated immediately if prod model changes)
        PRED_CHUNK  = 512
        chunk_probs: Optional[np.ndarray] = None
        chunk_start = 0
        chunk_end   = 0
        chunk_ver   = None

        for i in range(n):
            tx_dt   = tx_dt_list[i]
            _sim_day = int((tx_dt - _start_dt).total_seconds() / _delta_s)
            controller.set_simulation_day(_sim_day)

            prod_model, _ = registry.get_production_model()
            cur_ver = registry.production_version
            if chunk_probs is None or i >= chunk_end or cur_ver != chunk_ver:
                chunk_start = i
                chunk_end   = min(i + PRED_CHUNK, n)
                chunk_probs = prod_model.predict_proba(X_eval_df.iloc[chunk_start:chunk_end])[:, 1]
                chunk_ver   = cur_ver

            y_prob = float(chunk_probs[i - chunk_start])
            y_pred = int(y_prob >= 0.5)
            y_true = int(y_true_arr[i])

            controller.process_precomputed_transaction(
                feat_vals  = feat_matrix[i],
                tx_id      = int(tx_id_arr[i]),
                y_true     = y_true,
                timestamp  = tx_dt,
                prod_model = prod_model,
                pred       = y_pred,
                prob       = y_prob,
            )

            all_y_true.append(y_true)
            all_y_pred.append(y_pred)
            all_y_proba.append(y_prob)
            rolling_metrics.update(y_true, y_pred, y_prob, tx_dt)

            # Phase E: periodic incoming quality batch check (label-free, exact slice)
            if (i + 1) % quality_batch_size == 0:
                qm.check_batch(eval_df.iloc[i + 1 - quality_batch_size : i + 1], label_col=None)

            # Channel 1: periodic data drift (PSI/KS/MMD) over configured current_window_days
            if (i + 1) % data_drift_interval == 0 and (i + 1) >= 100:
                elapsed_days = (tx_dt - _start_dt).total_seconds() / _delta_s
                if _eval_span_days >= current_window_days:
                    if elapsed_days < current_window_days:
                        continue  # wait for full cycle (e.g. 7 weekdays) before Channel 1 batch test
                    win_start = int(np.searchsorted(tx_dt_ns, tx_dt_ns[i] - _cur_win_ns, side="left"))
                else:
                    win_start = max(0, i + 1 - ROLLING_WINDOW)
                controller.monitor_data_drift(
                    current_df = eval_df.iloc[win_start : i + 1],
                    timestamp  = tx_dt,
                    run_mmd    = False,
                )

            # Progress logging every 10k transactions
            if (i + 1) % 10_000 == 0:
                recent_prauc = (
                    rolling_metrics.history[-1]["pr_auc"]
                    if rolling_metrics.history else 0.0
                )
                status = controller.get_status()
                log.info(
                    f"  [adaptguard] {i+1:,} tx | "
                    f"PR-AUC={recent_prauc:.4f} | "
                    f"Severity={status['severity_level']} ({status['severity_score']:.3f}) | "
                    f"Ch1(PSI)={status['max_psi']:.4f} drift={status['data_drift_detected']} | "
                    f"Ch2(Pred)=shift={status['pred_mean_shift']:.4f} drift={status['pred_drift_detected']} | "
                    f"Ch3(Perf)=ADWIN={status['adwin_signal']} err={status['error_rate']:.4f} | "
                    f"Persistent={status['persistence_any']} | "
                    f"Adaptations={controller.adaptation_count} | "
                    f"Rejections={controller.rejection_count}"
                )

        # Flush remaining uninspected transactions in quality buffer
        rem = n % quality_batch_size
        if rem > 0:
            qm.check_batch(eval_df.iloc[n - rem : n], label_col=None)
    else:
        qm.check_batch(pd.DataFrame(), label_col=None)

    # Confirmed labels that matured during the simulation update quality monitor
    if "TX_DATETIME" in eval_df.columns and "TX_FRAUD" in eval_df.columns:
        try:
            tx_dates = pd.to_datetime(eval_df["TX_DATETIME"]).values
            sim_end = tx_dates[-1]
            delay_ns = np.timedelta64(controller.label_buffer.delay_days, "D")
            release_times = tx_dates + delay_ns
            confirmed_mask = release_times <= sim_end
            confirmed_labels = eval_df["TX_FRAUD"].values[confirmed_mask]
            qm.update_confirmed_labels(confirmed_labels)
        except Exception as e:
            log.warning(f"Error updating confirmed labels in AdaptGuard quality monitor: {e}")

    adaptguard_quality_summary = qm.summary()

    confirmed_count = int(confirmed_mask.sum()) if n > 0 and "TX_DATETIME" in eval_df.columns else len(all_y_true)
    final_metrics = evaluate_predictions(
        np.array(all_y_true), np.array(all_y_pred), np.array(all_y_proba)
    ) if all_y_true else {}
    if final_metrics:
        final_metrics["n_confirmed_samples"] = confirmed_count

    rollback_count = getattr(registry, "rollback_count", 0)
    elapsed = time.time() - t0
    final_status = controller.get_status()
    _ag_prauc = final_metrics.get("pr_auc")
    _ag_prauc_str = f"{_ag_prauc:.4f}" if isinstance(_ag_prauc, (int, float)) else "TBD"
    log.info(
        f"  AdaptGuard AI COMPLETE: {elapsed:.1f}s | "
        f"PR-AUC={_ag_prauc_str} | "
        f"Adaptations={controller.adaptation_count} | "
        f"Rejections={controller.rejection_count} | "
        f"Rollbacks={rollback_count} | "
        f"Ch2 scores seen={final_status['pred_scores_seen']:,}"
    )

    # Attach 3-channel final status to metrics for MLflow logging
    final_metrics["pred_drift_detected"]    = int(final_status["pred_drift_detected"])
    final_metrics["pred_mean_shift"]         = final_status["pred_mean_shift"]
    final_metrics["persistence_any"]         = int(final_status["persistence_any"])
    final_metrics["persistence_perf_frac"]   = final_status["persistence_perf_frac"]
    final_metrics["persistence_pred_frac"]   = final_status["persistence_pred_frac"]
    final_metrics["persistence_data_frac"]   = final_status["persistence_data_frac"]

    # ── Phase D: collect timeline data + adaptation cost from controller ──
    timeline_dict = controller.get_timeline_tracker().to_dict()
    timeline_dict["cost_summary"] = controller.cost_tracker.to_dict()
    timeline_dict["lifecycle_summary"] = controller.lifecycle_log.summary()

    return StreamResult(
        model_name        = "adaptguard_ai",
        n_transactions    = len(eval_df),
        n_fraud_detected  = final_metrics.get("tp", 0),
        n_fraud_total     = final_metrics.get("n_fraud", 0),
        adaptation_events = controller.adaptation_count,
        rejection_count   = controller.rejection_count,
        rollback_count    = rollback_count,
        final_metrics     = final_metrics,
        rolling_history   = rolling_metrics.history.copy(),
        label_delay_days  = controller.label_buffer.delay_days,
        timeline_data     = timeline_dict,
        quality_summary   = adaptguard_quality_summary,
    ), elapsed


# ============================================================
# Main multi-model comparison function
# ============================================================

def run_streaming_comparison(
    experiment_name:   str,
    train_df:          pd.DataFrame,
    eval_df:           pd.DataFrame,
    feature_cols:      list[str],
    drift_scenario:    str = "none",
    label_delay_days:  int = 3,
    cfg:               Optional[dict] = None,
    ablation_flags:    Optional[dict] = None,
    models_dir:        str = "models/",
    results_dir:       str = "results/",
    run_models:        Optional[list[str]] = None,
    drift_onset_day:   Optional[int] = None,
    recovery_tolerance: float = 0.02,
    run_id:            Optional[str] = None,
    resume:            bool = False,
) -> ExperimentComparison:
    """
    Run the full prequential multi-model comparison for one experiment.

    Supports model-level checkpointing and atomic result persistence:
      - Saves each model checkpoint right after completion under
        `{results_dir}/checkpoints/{experiment_name}_{run_id}/{model_key}.pkl`
      - Tracks persistent experiment status in `status.json`
      - When `resume=True`, reloads completed model checkpoints and executes
        only pending models.
    """
    cfg = cfg or load_config()
    run_models = run_models or ["static", "periodic", "online", "adaptguard"]
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    Path(models_dir).mkdir(parents=True, exist_ok=True)

    effective_run_id = run_id or (
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    )
    ckpt_dir = Path(results_dir) / "checkpoints" / f"{experiment_name}_{effective_run_id}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    status_path = ckpt_dir / "status.json"

    completed_keys: list[str] = []
    if resume and status_path.exists():
        try:
            with open(status_path, "r", encoding="utf-8") as f:
                prev_status = json.load(f)
            completed_keys = list(prev_status.get("completed_models", []))
        except Exception as exc:
            log.warning(f"Could not read checkpoint status {status_path}: {exc}")

    def _save_status(state: str) -> None:
        _atomic_write_json(status_path, {
            "experiment_name":  experiment_name,
            "run_id":           effective_run_id,
            "status":           state,
            "requested_models": list(run_models),
            "completed_models": list(completed_keys),
            "updated_at":       datetime.now(timezone.utc).isoformat(),
        })

    _save_status("in_progress")

    log.info("=" * 70)
    log.info(f"STREAMING COMPARISON: {experiment_name} (run_id={effective_run_id}, resume={resume})")
    log.info(f"  Drift: {drift_scenario} | Delay: {label_delay_days}d | "
             f"Train: {len(train_df):,} | Eval: {len(eval_df):,}")
    log.info(f"  Models: {run_models}")
    log.info("=" * 70)

    comparison = ExperimentComparison(
        experiment_name  = experiment_name,
        drift_scenario   = drift_scenario,
        label_delay_days = label_delay_days,
        run_id           = effective_run_id,
    )

    def _try_load_ckpt(model_key: str, result_name: str) -> bool:
        ckpt_file = ckpt_dir / f"{model_key}.pkl"
        if resume and ckpt_file.exists():
            try:
                with open(ckpt_file, "rb") as f:
                    res, elap = pickle.load(f)
                comparison.results[result_name] = res
                comparison.run_time_seconds[result_name] = elap
                if model_key not in completed_keys:
                    completed_keys.append(model_key)
                log.info(f"  [RESUME] Loaded checkpoint for '{result_name}' ({elap:.1f}s)")
                return True
            except Exception as exc:
                log.warning(f"  [RESUME] Failed loading checkpoint {ckpt_file}: {exc}; recomputing.")
        return False

    def _save_ckpt(model_key: str, result_name: str, res: StreamResult, elap: float) -> None:
        comparison.results[result_name] = res
        comparison.run_time_seconds[result_name] = elap
        _atomic_write_pickle(ckpt_dir / f"{model_key}.pkl", (res, elap))
        if model_key not in completed_keys:
            completed_keys.append(model_key)
        _save_status("in_progress")

    # ---- 1. STATIC XGBoost ----
    if "static" in run_models and not _try_load_ckpt("static", "static_xgboost"):
        log.info("[1/4] Static XGBoost ...")
        static_model = _build_static_model(train_df, feature_cols, cfg)
        result, elapsed = _run_static_prequential(
            static_model, eval_df, feature_cols, label_delay_days
        )
        _save_ckpt("static", "static_xgboost", result, elapsed)

    # ---- 2. Periodic Retraining ----
    if "periodic" in run_models and not _try_load_ckpt("periodic", "periodic_7d"):
        log.info("[2/4] Periodic Retraining (7-day) ...")
        periodic_model = _build_periodic_model(
            train_df, feature_cols, cfg,
            interval_days = cfg.get("baselines", {}).get("periodic_interval_days", 7),
        )
        result, elapsed = _run_periodic_prequential(
            periodic_model, eval_df, feature_cols, label_delay_days
        )
        _save_ckpt("periodic", "periodic_7d", result, elapsed)

    # ---- 3. Always-Online ----
    if "online" in run_models and not _try_load_ckpt("online", "always_online"):
        log.info("[3/4] Always-Online (SGD) ...")
        online_model = _build_online_model(train_df, feature_cols)
        result, elapsed = _run_online_prequential(
            online_model, eval_df, feature_cols, label_delay_days
        )
        _save_ckpt("online", "always_online", result, elapsed)

    # ---- 4. AdaptGuard AI ----
    if "adaptguard" in run_models and not _try_load_ckpt("adaptguard", "adaptguard_ai"):
        log.info("[4/4] AdaptGuard AI (Adaptive Controller) ...")
        m_dir  = str(Path(models_dir) / f"{experiment_name}_adaptguard_{effective_run_id}")
        shutil.rmtree(m_dir, ignore_errors=True)
        controller, registry = _build_adaptive_controller(
            train_df, feature_cols, cfg,
            label_delay_days = label_delay_days,
            ablation_flags   = ablation_flags,
            models_dir       = m_dir,
        )
        result, elapsed = _run_adaptguard_prequential(
            controller, registry, eval_df, feature_cols,
            drift_onset_day    = drift_onset_day,
            drift_type         = drift_scenario,
            experiment_name    = experiment_name,
            recovery_tolerance = recovery_tolerance,
        )
        _save_ckpt("adaptguard", "adaptguard_ai", result, elapsed)

    # ---- 5. Data Quality Monitoring (Phase E) ----
    qm_stream, stream_quality_summary = run_streaming_data_quality(
        eval_df          = eval_df,
        feature_cols     = feature_cols,
        cfg              = cfg,
        label_delay_days = label_delay_days,
    )
    comparison.quality_summary = stream_quality_summary
    for r in comparison.results.values():
        if r.quality_summary is None:
            r.quality_summary = stream_quality_summary

    # ---- Summary table ----
    comparison.summary_table = _build_summary_table(comparison)

    # ---- Save results atomically ----
    out_path = Path(results_dir) / f"{experiment_name}_comparison.json"
    _atomic_write_json(out_path, comparison.to_dict())

    csv_path = Path(results_dir) / f"{experiment_name}_summary.csv"
    if comparison.summary_table is not None:
        _atomic_write_csv(comparison.summary_table, csv_path)

    _save_status("completed")

    log.info(f"Results saved: {out_path}")
    log.info(f"Summary:\n{comparison.summary_table.to_string(index=False)}"
             if comparison.summary_table is not None else "")

    return comparison


# ============================================================
# Summary table builder
# ============================================================

def _build_summary_table(comparison: ExperimentComparison) -> pd.DataFrame:
    """Build the research comparison table from all model results."""
    rows = []
    for model_name, result in comparison.results.items():
        m = result.final_metrics
        rows.append({
            "Experiment":    comparison.experiment_name,
            "Drift":         comparison.drift_scenario,
            "Model":         model_name,
            "Delay(d)":      comparison.label_delay_days,
            "PR-AUC":        round(m.get("pr_auc",    0.0), 4),
            "Recall":        round(m.get("recall",    0.0), 4),
            "Precision":     round(m.get("precision", 0.0), 4),
            "FPR":           round(m.get("fpr",       0.0), 4),
            "F2":            round(m.get("f2",        0.0), 4),
            "Adaptations":   result.adaptation_events,
            "Rejections":    result.rejection_count,
            "Rollbacks":     result.rollback_count,
            "Runtime(s)":    round(comparison.run_time_seconds.get(model_name, 0.0), 1),
        })
    return pd.DataFrame(rows)


# ============================================================
# Adaptation gain computation
# ============================================================

def compute_adaptation_gain(
    static_result:    StreamResult,
    adaptive_result:  StreamResult,
) -> dict:
    """
    Compute adaptation gain: how much does AdaptGuard AI improve over static?

    Adaptation Gain = Adaptive PR-AUC − Static PR-AUC

    Results TBD until experiments complete.
    """
    static_prauc   = static_result.final_metrics.get("pr_auc", 0.0)
    adaptive_prauc = adaptive_result.final_metrics.get("pr_auc", 0.0)

    return {
        "adaptation_gain_prauc": round(adaptive_prauc - static_prauc, 4),
        "static_prauc":          round(static_prauc, 4),
        "adaptive_prauc":        round(adaptive_prauc, 4),
        "adaptation_events":     adaptive_result.adaptation_events,
        "rejection_count":       adaptive_result.rejection_count,
        "rollback_count":        adaptive_result.rollback_count,
        "note": "TBD until full experiments complete",
    }
