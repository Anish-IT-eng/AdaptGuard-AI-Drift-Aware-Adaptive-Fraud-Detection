"""
AdaptGuard AI — Master Experiment Runner
Orchestrates E1–E6 + Oracle experiments and logs all results to MLflow.

Experiments:
  E1 — Stable environment (no drift)
  E2 — Abrupt drift (day 90)
  E3 — Gradual drift (days 60–90)
  E4 — Recurring drift (day 45 + day 90, two separate events)
  E5 — Delayed labels comparison (0 / 1 / 3 / 7 day delays)
  E6 — Safety experiment (validation gate + rollback effectiveness)
  Oracle — Zero-delay upper bound reference

Usage:
  python experiments/run_experiments.py --experiment all
  python experiments/run_experiments.py --experiment e1_stable
  python experiments/run_experiments.py --experiment e4_recurring
  python experiments/run_experiments.py --experiment e5_delayed
  python experiments/run_experiments.py --experiment e6_safety
  python experiments/run_experiments.py --experiment oracle
  python experiments/run_experiments.py --experiment ablation
"""

import argparse
import os
import sys
import json
import uuid
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta, timezone

# Add project root to path
sys.path.insert(0, str(Path(__file__).parents[1]))

# MLflow (local file tracking — no server required)
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.data.simulator import generate_dataset, inject_abrupt_drift, inject_gradual_drift, inject_concept_drift
from src.data.validator import DataValidator
from src.features.engineering import build_features, get_feature_columns
from src.models.baseline import StaticModel, PeriodicRetrainingModel, build_xgboost
from src.models.online import AlwaysOnlineModel
from src.models.registry import ModelRegistry
from src.evaluation.metrics import evaluate_predictions, compute_business_cost_all_ratios
from src.evaluation.cost import compare_model_costs, compute_business_cost_all_ratios as cost_sensitivity
from src.evaluation.statistical import (
    bootstrap_ci, compare_models, format_results_table, aggregate_rolling_prauc
)
from src.evaluation.ablation import ABLATION_CONFIGS, format_ablation_table, initialize_empty_ablation_table
from sklearn.metrics import average_precision_score

# Streaming multi-model comparison infrastructure
from experiments.streaming_runner import (
    run_streaming_comparison,
    compute_adaptation_gain,
    ExperimentComparison,
)

log = get_logger("experiments.runner")
cfg = load_config()


# ============================================================
# MLflow helpers
# ============================================================

def _mlflow_run(experiment_name: str):
    """Context manager: start an MLflow run if MLflow is available."""
    if not MLFLOW_AVAILABLE:
        from contextlib import contextmanager

        @contextmanager
        def noop():
            yield None

        return noop()

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    return mlflow.start_run(run_name=experiment_name)


def _log_params(params: dict) -> None:
    if MLFLOW_AVAILABLE:
        mlflow.log_params({k: str(v) for k, v in params.items()})


def _log_metrics(metrics: dict) -> None:
    if MLFLOW_AVAILABLE:
        mlflow.log_metrics(
            {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        )


def _log_artifact(path: str) -> None:
    if MLFLOW_AVAILABLE and Path(path).exists():
        mlflow.log_artifact(path)


RESULTS_BASE_DIR = Path("results")
BENCHMARK_STATUS_PATH = RESULTS_BASE_DIR / "benchmark_status.json"


def _status_path(results_dir: str = "results") -> Path:
    return Path(results_dir) / "benchmark_status.json"


def _atomic_save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    os.replace(tmp_path, path)


def _load_benchmark_status(results_dir: str = "results") -> dict:
    p = _status_path(results_dir)
    if p.exists():
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            log.warning(f"Could not read {p}: {exc}")
    return {"suite_run_id": None, "experiments": {}}


def _update_experiment_status(
    exp_key: str,
    status: str,
    run_id: str,
    mlflow_run_id: str | None = None,
    artifacts: list[str] | None = None,
    results_dir: str = "results",
) -> None:
    p = _status_path(results_dir)
    data = _load_benchmark_status(results_dir)
    if not data.get("suite_run_id"):
        data["suite_run_id"] = run_id
    exps = data.setdefault("experiments", {})
    prev = exps.get(exp_key, {})
    now = datetime.now(timezone.utc).isoformat()
    exps[exp_key] = {
        "status": status,
        "run_id": run_id,
        "mlflow_run_id": mlflow_run_id or prev.get("mlflow_run_id"),
        "artifacts": artifacts if artifacts is not None else prev.get("artifacts", []),
        "started_at": prev.get("started_at") or now,
        "updated_at": now,
        "completed_at": now if status == "completed" else None,
    }
    _atomic_save_json(p, data)


def _summarize_drift_injection(eval_df: pd.DataFrame) -> dict:
    """Compute actual affected-row and fraud counts in eval_df for verification."""
    n_eval = len(eval_df)
    n_fraud = int(eval_df["TX_FRAUD"].sum()) if "TX_FRAUD" in eval_df.columns else 0
    n_drift_rows = int(eval_df["TX_DRIFT_INJECTED"].sum()) if "TX_DRIFT_INJECTED" in eval_df.columns else 0
    n_s4 = int((eval_df["TX_FRAUD_SCENARIO"] == 4).sum()) if "TX_FRAUD_SCENARIO" in eval_df.columns else 0
    n_s5 = int((eval_df["TX_FRAUD_SCENARIO"] == 5).sum()) if "TX_FRAUD_SCENARIO" in eval_df.columns else 0
    n_s6 = int((eval_df["TX_FRAUD_SCENARIO"] == 6).sum()) if "TX_FRAUD_SCENARIO" in eval_df.columns else 0
    return {
        "eval_rows": n_eval,
        "eval_fraud_count": n_fraud,
        "eval_fraud_rate": float(n_fraud / n_eval) if n_eval else 0.0,
        "drift_marked_eval_rows": n_drift_rows,
        "scenario4_abrupt_fraud_eval": n_s4,
        "scenario5_gradual_fraud_eval": n_s5,
        "scenario6_concept_fraud_eval": n_s6,
    }


# ============================================================
# Data preparation
# ============================================================

def prepare_data(
    inject_drift: str = "none",
    drift_day: int | None = None,
    drift_day_2: int | None = None,
):
    """
    Generate and validate the base dataset.

    Args:
        inject_drift:  "none" | "abrupt" | "gradual" | "recurring"
        drift_day:     First (or only) drift injection day (defaults from cfg["experiments"]).
        drift_day_2:   Second drift day for recurring experiments (defaults from cfg["experiments"]).

    Returns:
        (train_df, eval_df, feature_cols)
    """
    sim = cfg["simulator"]
    exp_cfg = cfg.get("experiments", {})
    nb_days = int(sim["nb_days"])

    if drift_day is None:
        if inject_drift == "gradual":
            drift_day = int(exp_cfg.get("gradual_drift_start_day", 60))
        elif inject_drift == "recurring":
            drift_day = int(exp_cfg.get("recurring_drift_day_1", 68))
        elif inject_drift == "concept":
            drift_day = int(exp_cfg.get("concept_drift_day", 70))
        else:
            drift_day = int(exp_cfg.get("abrupt_drift_day", 70))
    if inject_drift == "recurring" and drift_day_2 is None:
        drift_day_2 = int(exp_cfg.get("recurring_drift_day_2", 79))

    gradual_end_day = int(exp_cfg.get("gradual_drift_end_day", nb_days))
    fraud_mult_abrupt = float(exp_cfg.get("fraud_multiplier", 3.0))
    mult_1 = float(exp_cfg.get("recurring_multiplier_1", 3.0))
    mult_2 = float(exp_cfg.get("recurring_multiplier_2", 2.5))

    raw_path = "data/raw/transactions.csv"

    # Unique processed cache path per drift configuration
    if inject_drift == "none":
        processed_path = "data/processed/transactions_none.parquet"
    elif inject_drift == "gradual":
        processed_path = f"data/processed/transactions_gradual_d{drift_day}_d2{gradual_end_day}.parquet"
    elif drift_day_2 is not None:
        processed_path = f"data/processed/transactions_{inject_drift}_d{drift_day}_d2{drift_day_2}.parquet"
    else:
        processed_path = f"data/processed/transactions_{inject_drift}_d{drift_day}.parquet"
    meta_path = Path(processed_path).with_suffix(".meta.json")

    expected_meta = {
        "inject_drift": inject_drift,
        "drift_day": drift_day if inject_drift != "none" else None,
        "drift_day_2": drift_day_2 if inject_drift == "recurring" else None,
        "gradual_end_day": gradual_end_day if inject_drift == "gradual" else None,
        "n_customers": sim["n_customers"],
        "n_terminals": sim["n_terminals"],
        "nb_days": nb_days,
        "random_state": sim["random_state"],
        "schema_v": 2,
    }

    cache_valid = False
    if Path(processed_path).exists():
        if meta_path.exists():
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    cache_valid = json.load(f) == expected_meta
            except Exception:
                cache_valid = False
        elif inject_drift == "none":
            # Existing legacy transactions_none.parquet verified when shape matches config
            cache_valid = True

    if cache_valid:
        log.info(f"Loading cached processed dataset from {processed_path} ...")
        df = pd.read_parquet(processed_path)
    else:
        # Generate or load
        if not Path(raw_path).exists():
            log.info("Generating simulator dataset ...")
            df = generate_dataset(
                n_customers  = sim["n_customers"],
                n_terminals  = sim["n_terminals"],
                nb_days      = sim["nb_days"],
                start_date   = sim["start_date"],
                random_state = sim["random_state"],
                output_path  = raw_path,
            )
        else:
            log.info(f"Loading existing dataset from {raw_path} ...")
            df = pd.read_csv(raw_path, parse_dates=["TX_DATETIME"])

        # Inject drift for controlled experiments
        seed = int(sim["random_state"])
        if inject_drift == "abrupt":
            df = inject_abrupt_drift(df, drift_day=drift_day, fraud_multiplier=fraud_mult_abrupt, random_state=seed)
        elif inject_drift == "gradual":
            df = inject_gradual_drift(df, drift_start_day=drift_day, drift_end_day=gradual_end_day, random_state=seed)
        elif inject_drift == "recurring":
            # E4: Two separate abrupt drift events inside eval window
            df = inject_abrupt_drift(df, drift_day=drift_day, fraud_multiplier=mult_1, random_state=seed)
            if drift_day_2 is not None:
                df = inject_abrupt_drift(df, drift_day=drift_day_2, fraud_multiplier=mult_2, random_state=seed + 1)
        elif inject_drift == "concept":
            df = inject_concept_drift(df, drift_day=drift_day, random_state=seed)

        # Validate
        validator = DataValidator()
        df, report = validator.validate(df)
        validator.print_report(report)

        # Feature engineering
        log.info("Building features ...")
        df = build_features(df, use_fast_customer_features=True)

        # Save processed + metadata atomically
        Path("data/processed").mkdir(parents=True, exist_ok=True)
        df.to_parquet(processed_path, index=False)
        _atomic_save_json(meta_path, expected_meta)
        log.info(f"Processed dataset saved: {processed_path}")

    feature_cols = get_feature_columns(df)
    log.info(f"Feature columns ({len(feature_cols)}): {feature_cols[:5]} ...")

    # Chronological split (NO shuffling)
    train_days = cfg["splits"]["train_days"]
    start_date = df["TX_DATETIME"].min()
    split_date = start_date + timedelta(days=train_days)

    train_df = df[df["TX_DATETIME"] < split_date].copy()
    eval_df  = df[df["TX_DATETIME"] >= split_date].copy()

    log.info(
        f"Split: train={len(train_df):,} ({train_days}d) | "
        f"eval={len(eval_df):,}"
    )

    return train_df, eval_df, feature_cols


# ============================================================
# Experiment helpers
# ============================================================

def train_static_xgboost(train_df, feature_cols):
    """Train the static XGBoost baseline."""
    model = StaticModel(build_xgboost(cfg), name="static_xgboost")
    X_tr  = train_df[feature_cols]
    y_tr  = train_df["TX_FRAUD"]

    split = int(0.8 * len(X_tr))
    X_t, X_v = X_tr.iloc[:split], X_tr.iloc[split:]
    y_t, y_v = y_tr.iloc[:split], y_tr.iloc[split:]

    model.model.fit(
        X_t, y_t,
        eval_set=[(X_v, y_v)],
        verbose=50,
    )
    model.trained = True
    log.info("Static XGBoost trained.")
    return model


def evaluate_static(model, eval_df, feature_cols, decision_threshold=0.5):
    """Evaluate a static model on the full eval set."""
    X_eval = eval_df[feature_cols]
    y_eval = eval_df["TX_FRAUD"]

    y_proba = model.predict_proba(X_eval)
    y_pred  = (y_proba >= decision_threshold).astype(int)

    metrics = evaluate_predictions(y_eval.values, y_pred, y_proba)
    costs   = compute_business_cost_all_ratios(y_eval.values, y_pred)

    return metrics, costs, y_proba


def log_results(experiment_name, model_name, metrics, costs=None):
    """Log experiment results: print + save to JSON."""
    result = {
        "experiment": experiment_name,
        "model":      model_name,
        "metrics":    metrics,
        "costs":      costs or [],
    }
    out_path = f"results/{experiment_name}_{model_name}.json"
    Path("results").mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)

    log.info(
        f"[{experiment_name}] {model_name}: "
        f"PR-AUC={metrics.get('pr_auc', 'TBD'):.4f} | "
        f"Recall={metrics.get('recall', 'TBD'):.4f} | "
        f"FPR={metrics.get('fpr', 'TBD'):.4f}"
    )
    return result


def _log_comparison_to_mlflow(experiment_name: str, comparison, results_dir: str = "results") -> None:
    """
    Log full multi-model comparison to MLflow — complete integration (Phase 15).

    Logs standard metrics for all four models plus the new 3-channel drift
    metrics (prediction drift, persistence fractions) that are only available
    for AdaptGuard AI.
    """
    for model_name, result in comparison.results.items():
        m = result.final_metrics

        # Standard metrics (all models)
        _log_metrics({
            f"{model_name}_pr_auc":        m.get("pr_auc", 0.0),
            f"{model_name}_recall":         m.get("recall", 0.0),
            f"{model_name}_precision":      m.get("precision", 0.0),
            f"{model_name}_f1":             m.get("f1", 0.0),
            f"{model_name}_f2":             m.get("f2", 0.0),
            f"{model_name}_fpr":            m.get("fpr", 0.0),
            f"{model_name}_adaptations":    result.adaptation_events,
            f"{model_name}_rejections":     result.rejection_count,
            f"{model_name}_rollbacks":      result.rollback_count,
            f"{model_name}_n_transactions": result.n_transactions,
        })

        # 3-Channel drift metrics (AdaptGuard AI only — Phase 15 addition)
        if model_name == "adaptguard_ai":
            static_prauc = (
                comparison.results.get("static_xgboost", result)
                .final_metrics.get("pr_auc", 0.0)
            )
            _log_metrics({
                # Channel 2 — prediction drift
                "adaptguard_pred_drift_detected":   m.get("pred_drift_detected", 0),
                "adaptguard_pred_mean_shift":        m.get("pred_mean_shift", 0.0),
                # Persistence fractions (3-channel)
                "adaptguard_persistence_any":        m.get("persistence_any", 0),
                "adaptguard_persistence_perf_frac":  m.get("persistence_perf_frac", 0.0),
                "adaptguard_persistence_pred_frac":  m.get("persistence_pred_frac", 0.0),
                "adaptguard_persistence_data_frac":  m.get("persistence_data_frac", 0.0),
                # Adaptation gain vs static baseline
                "adaptguard_adaptation_gain_prauc":  m.get("pr_auc", 0.0) - static_prauc,
            })
            # Phase D: log timeline delay/recovery scalars from the first drift event.
            # Only numeric scalars are logged; None values are silently skipped.
            _timeline_data = getattr(result, "timeline_data", None) or {}
            _summaries = _timeline_data.get("summaries", [])
            if _summaries:
                _first = _summaries[0]  # primary drift event
                _timeline_metrics: dict[str, float] = {}
                for _key in [
                    "detection_delay_days",
                    "confirmation_delay_days",
                    "decision_delay_days",
                    "adaptation_completion_delay_days",
                    "adaptation_delay_days",
                    "training_duration_days",
                    "validation_duration_days",
                    "recovery_time_days",
                    "recovery_delay_days",
                    "time_from_promotion_to_recovery",
                    "training_duration_s",
                    "validation_duration_s",
                ]:
                    _val = _first.get(_key)
                    if isinstance(_val, (int, float)) and _val == _val:  # not NaN
                        _timeline_metrics[f"timeline_{_key}"] = float(_val)
                for _ra in _timeline_data.get("recoveries", []):
                    if _ra.get("is_full_recovery") is not None:
                        _timeline_metrics["timeline_is_full_recovery"] = int(
                            bool(_ra.get("is_full_recovery"))
                        )
                    if _ra.get("degradation_pct") is not None:
                        _timeline_metrics["timeline_degradation_pct"] = float(
                            _ra.get("degradation_pct") or 0.0
                        )
                    break
                if _timeline_metrics:
                    _log_metrics(_timeline_metrics)

    # Artifacts
    _log_artifact(str(Path(results_dir) / f"{experiment_name}_comparison.json"))
    _log_artifact(str(Path(results_dir) / f"{experiment_name}_summary.csv"))




# ============================================================
# Experiment E1 — Stable Environment
# ============================================================

def run_e1_stable(run_id: str | None = None, resume: bool = False, results_dir: str = "results"):
    """
    E1: Stable environment — no drift injected.

    Research question: Does AdaptGuard AI avoid unnecessary updates
    in a stable environment?
    """
    log.info("=" * 60)
    log.info("EXPERIMENT E1: STABLE ENVIRONMENT")
    log.info("=" * 60)
    effective_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    with _mlflow_run("E1_stable") as active_run:
        mlflow_id = active_run.info.run_id if active_run is not None else None
        _update_experiment_status("e1_stable", "in_progress", effective_run_id, mlflow_id, results_dir=results_dir)
        delay = cfg["delayed_labels"]["default_delay_days"]
        _log_params({
            "experiment":    "E1_stable",
            "run_id":        effective_run_id,
            "inject_drift":  "none",
            "label_delay":   delay,
            "n_customers":   cfg["simulator"]["n_customers"],
            "nb_days":       cfg["simulator"]["nb_days"],
            "train_days":    cfg["splits"]["train_days"],
        })

        train_df, eval_df, feature_cols = prepare_data(inject_drift="none")

        comparison = run_streaming_comparison(
            experiment_name  = "e1_stable",
            train_df         = train_df,
            eval_df          = eval_df,
            feature_cols     = feature_cols,
            drift_scenario   = "none",
            label_delay_days = delay,
            cfg              = cfg,
            results_dir      = results_dir,
            run_id           = effective_run_id,
            resume           = resume,
        )

        _log_comparison_to_mlflow("e1_stable", comparison, results_dir=results_dir)
        _update_experiment_status(
            "e1_stable", "completed", effective_run_id, mlflow_id,
            artifacts=[
                str(Path(results_dir) / "e1_stable_comparison.json"),
                str(Path(results_dir) / "e1_stable_summary.csv"),
            ],
            results_dir=results_dir,
        )

        log.info("E1 complete.")
    return comparison


# ============================================================
# Experiment E2 — Abrupt Drift
# ============================================================

def run_e2_abrupt(run_id: str | None = None, resume: bool = False, results_dir: str = "results"):
    """
    E2: Abrupt drift configured inside the evaluation window (default day 70).
    """
    abrupt_day = int(cfg.get("experiments", {}).get("abrupt_drift_day", 70))
    log.info("=" * 60)
    log.info(f"EXPERIMENT E2: ABRUPT DRIFT (day {abrupt_day})")
    log.info("=" * 60)
    effective_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    with _mlflow_run("E2_abrupt") as active_run:
        mlflow_id = active_run.info.run_id if active_run is not None else None
        _update_experiment_status("e2_abrupt", "in_progress", effective_run_id, mlflow_id, results_dir=results_dir)
        delay = cfg["delayed_labels"]["default_delay_days"]
        _log_params({
            "experiment":       "E2_abrupt",
            "run_id":           effective_run_id,
            "inject_drift":     "abrupt",
            "drift_day":        abrupt_day,
            "fraud_multiplier": cfg.get("experiments", {}).get("fraud_multiplier", 3.0),
            "label_delay":      delay,
        })

        train_df, eval_df, feature_cols = prepare_data(inject_drift="abrupt", drift_day=abrupt_day)
        drift_stats = _summarize_drift_injection(eval_df)
        _log_metrics(drift_stats)
        log.info(f"  Drift verification: {drift_stats}")

        _train_days = cfg["splits"]["train_days"]
        comparison = run_streaming_comparison(
            experiment_name  = "e2_abrupt",
            train_df         = train_df,
            eval_df          = eval_df,
            feature_cols     = feature_cols,
            drift_scenario   = "abrupt",
            label_delay_days = delay,
            cfg              = cfg,
            results_dir      = results_dir,
            drift_onset_day  = max(0, abrupt_day - _train_days),
            run_id           = effective_run_id,
            resume           = resume,
        )

        _log_comparison_to_mlflow("e2_abrupt", comparison, results_dir=results_dir)

        if "adaptguard_ai" in comparison.results:
            gain = compute_adaptation_gain(
                comparison.results.get("static_xgboost", comparison.results["adaptguard_ai"]),
                comparison.results["adaptguard_ai"],
            )
            log.info(f"  Adaptation Gain (PR-AUC): {gain['adaptation_gain_prauc']:.4f}")

        _update_experiment_status(
            "e2_abrupt", "completed", effective_run_id, mlflow_id,
            artifacts=[
                str(Path(results_dir) / "e2_abrupt_comparison.json"),
                str(Path(results_dir) / "e2_abrupt_summary.csv"),
            ],
            results_dir=results_dir,
        )
        log.info("E2 complete.")
    return comparison


# ============================================================
# Experiment E3 — Gradual Drift
# ============================================================

def run_e3_gradual(run_id: str | None = None, resume: bool = False, results_dir: str = "results"):
    """
    E3: Gradual drift across configured evaluation days.
    """
    start_day = int(cfg.get("experiments", {}).get("gradual_drift_start_day", 60))
    end_day = int(cfg.get("experiments", {}).get("gradual_drift_end_day", cfg["simulator"]["nb_days"]))
    log.info("=" * 60)
    log.info(f"EXPERIMENT E3: GRADUAL DRIFT (days {start_day}–{end_day})")
    log.info("=" * 60)
    effective_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    with _mlflow_run("E3_gradual") as active_run:
        mlflow_id = active_run.info.run_id if active_run is not None else None
        _update_experiment_status("e3_gradual", "in_progress", effective_run_id, mlflow_id, results_dir=results_dir)
        delay = cfg["delayed_labels"]["default_delay_days"]
        _log_params({
            "experiment":      "E3_gradual",
            "run_id":          effective_run_id,
            "inject_drift":    "gradual",
            "drift_start_day": start_day,
            "drift_end_day":   end_day,
            "label_delay":     delay,
        })

        train_df, eval_df, feature_cols = prepare_data(inject_drift="gradual", drift_day=start_day)
        drift_stats = _summarize_drift_injection(eval_df)
        _log_metrics(drift_stats)
        log.info(f"  Drift verification: {drift_stats}")

        _train_days = cfg["splits"]["train_days"]
        comparison = run_streaming_comparison(
            experiment_name  = "e3_gradual",
            train_df         = train_df,
            eval_df          = eval_df,
            feature_cols     = feature_cols,
            drift_scenario   = "gradual",
            label_delay_days = delay,
            cfg              = cfg,
            results_dir      = results_dir,
            drift_onset_day  = max(0, start_day - _train_days),
            run_id           = effective_run_id,
            resume           = resume,
        )

        _log_comparison_to_mlflow("e3_gradual", comparison, results_dir=results_dir)
        _update_experiment_status(
            "e3_gradual", "completed", effective_run_id, mlflow_id,
            artifacts=[
                str(Path(results_dir) / "e3_gradual_comparison.json"),
                str(Path(results_dir) / "e3_gradual_summary.csv"),
            ],
            results_dir=results_dir,
        )

        log.info("E3 complete.")
    return comparison


# ============================================================
# Experiment E4 — Recurring Drift
# ============================================================

def run_e4_recurring(run_id: str | None = None, resume: bool = False, results_dir: str = "results"):
    """
    E4: Recurring drift — two separate abrupt drift events inside the evaluation window.
    """
    day_1 = int(cfg.get("experiments", {}).get("recurring_drift_day_1", 68))
    day_2 = int(cfg.get("experiments", {}).get("recurring_drift_day_2", 79))
    log.info("=" * 60)
    log.info(f"EXPERIMENT E4: RECURRING DRIFT (day {day_1} + day {day_2})")
    log.info("=" * 60)
    effective_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    with _mlflow_run("E4_recurring") as active_run:
        mlflow_id = active_run.info.run_id if active_run is not None else None
        _update_experiment_status("e4_recurring", "in_progress", effective_run_id, mlflow_id, results_dir=results_dir)
        delay = cfg["delayed_labels"]["default_delay_days"]
        _log_params({
            "experiment":         "E4_recurring",
            "run_id":             effective_run_id,
            "inject_drift":       "recurring",
            "drift_day_1":        day_1,
            "drift_day_2":        day_2,
            "fraud_multiplier_1": cfg.get("experiments", {}).get("recurring_multiplier_1", 3.0),
            "fraud_multiplier_2": cfg.get("experiments", {}).get("recurring_multiplier_2", 2.5),
            "label_delay":        delay,
        })

        train_df, eval_df, feature_cols = prepare_data(
            inject_drift = "recurring",
            drift_day    = day_1,
            drift_day_2  = day_2,
        )
        drift_stats = _summarize_drift_injection(eval_df)
        _log_metrics(drift_stats)
        log.info(f"  Drift verification: {drift_stats}")

        _train_days = cfg["splits"]["train_days"]
        comparison = run_streaming_comparison(
            experiment_name  = "e4_recurring",
            train_df         = train_df,
            eval_df          = eval_df,
            feature_cols     = feature_cols,
            drift_scenario   = "recurring",
            label_delay_days = delay,
            cfg              = cfg,
            results_dir      = results_dir,
            drift_onset_day  = max(0, day_1 - _train_days),
            run_id           = effective_run_id,
            resume           = resume,
        )

        _log_comparison_to_mlflow("e4_recurring", comparison, results_dir=results_dir)
        _update_experiment_status(
            "e4_recurring", "completed", effective_run_id, mlflow_id,
            artifacts=[
                str(Path(results_dir) / "e4_recurring_comparison.json"),
                str(Path(results_dir) / "e4_recurring_summary.csv"),
            ],
            results_dir=results_dir,
        )

        log.info("E4 complete.")
    return comparison


# ============================================================
# Experiment E5 — Delayed Labels Study
# ============================================================

def run_e5_delayed_labels(run_id: str | None = None, resume: bool = False, results_dir: str = "results"):
    """
    E5: Delayed label comparison — 0 / 1 / 3 / 7 day delays under active abrupt drift.
    """
    abrupt_day = int(cfg.get("experiments", {}).get("abrupt_drift_day", 70))
    log.info("=" * 60)
    log.info(f"EXPERIMENT E5: DELAYED LABELS (0 / 1 / 3 / 7 days, drift_day={abrupt_day})")
    log.info("=" * 60)
    effective_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    delay_days_list = cfg["delayed_labels"]["delay_days"]  # [0, 1, 3, 7]
    comparisons_by_delay = {}

    with _mlflow_run("E5_delayed_labels") as active_run:
        mlflow_id = active_run.info.run_id if active_run is not None else None
        _update_experiment_status("e5_delayed", "in_progress", effective_run_id, mlflow_id, results_dir=results_dir)
        _log_params({
            "experiment":        "E5_delayed_labels",
            "run_id":            effective_run_id,
            "inject_drift":      "abrupt",
            "drift_day":         abrupt_day,
            "delay_days_tested": str(delay_days_list),
        })

        train_df, eval_df, feature_cols = prepare_data(inject_drift="abrupt", drift_day=abrupt_day)
        drift_stats = _summarize_drift_injection(eval_df)
        _log_metrics(drift_stats)

        for delay in delay_days_list:
            log.info(f"  --- E5: label_delay={delay}d ---")

            _train_days = cfg["splits"]["train_days"]
            comparison = run_streaming_comparison(
                experiment_name  = f"e5_delay_{delay}d",
                train_df         = train_df,
                eval_df          = eval_df,
                feature_cols     = feature_cols,
                drift_scenario   = "abrupt",
                label_delay_days = delay,
                cfg              = cfg,
                results_dir      = results_dir,
                run_models       = ["static", "adaptguard"],
                drift_onset_day  = max(0, abrupt_day - _train_days),
                run_id           = effective_run_id,
                resume           = resume,
            )
            comparisons_by_delay[delay] = comparison

            _log_comparison_to_mlflow(f"e5_delay_{delay}d", comparison, results_dir=results_dir)
            if MLFLOW_AVAILABLE:
                ag = comparison.results.get("adaptguard_ai")
                st = comparison.results.get("static_xgboost")
                if ag:
                    import mlflow
                    mlflow.log_metrics({
                        f"delay{delay}d_adaptguard_pr_auc":  ag.final_metrics.get("pr_auc", 0.0),
                        f"delay{delay}d_adaptguard_recall":   ag.final_metrics.get("recall", 0.0),
                        f"delay{delay}d_adaptations":         ag.adaptation_events,
                    })
                if st:
                    mlflow.log_metrics({
                        f"delay{delay}d_static_pr_auc": st.final_metrics.get("pr_auc", 0.0),
                    })

        cost_table_path = str(Path(results_dir) / "e5_delay_cost_table.csv")
        _build_delay_cost_table(comparisons_by_delay, out_path=cost_table_path)
        _log_artifact(cost_table_path)
        _update_experiment_status(
            "e5_delayed", "completed", effective_run_id, mlflow_id,
            artifacts=[cost_table_path] + [
                str(Path(results_dir) / f"e5_delay_{d}d_comparison.json") for d in delay_days_list
            ],
            results_dir=results_dir,
        )
        log.info("E5 complete.")

    return comparisons_by_delay


def _build_delay_cost_table(comparisons_by_delay: dict, out_path: str = "results/e5_delay_cost_table.csv") -> pd.DataFrame:
    """Build the delay × model × PR-AUC table for E5 reporting."""
    rows = []
    for delay, comp in comparisons_by_delay.items():
        for model_name, result in comp.results.items():
            rows.append({
                "Label Delay (days)": delay,
                "Model":             model_name,
                "PR-AUC":            round(result.final_metrics.get("pr_auc", 0.0), 4),
                "Recall":            round(result.final_metrics.get("recall", 0.0), 4),
            })
    df = pd.DataFrame(rows)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    log.info(f"E5 delay-cost table saved: {out_path}")
    log.info("\n" + df.to_string(index=False))
    return df


# ============================================================
# Experiment E6 — Safety Experiment
# ============================================================

class _DegradedChallengerModel:
    """Deliberately broken classifier predicting low constant probability (always-legit)."""

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 0.99), np.full(n, 0.01)])


def _run_controlled_rollback_check(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
    effective_run_id: str,
) -> dict:
    """
    Promote a deliberately degraded candidate on a real AdaptiveController + ModelRegistry
    and verify live streaming post-deployment recall monitoring triggers ROLLBACK to v1.
    """
    from experiments.streaming_runner import _build_adaptive_controller

    controller, registry = _build_adaptive_controller(
        train_df         = train_df,
        feature_cols     = feature_cols,
        cfg              = cfg,
        label_delay_days = 0,
        ablation_flags   = {"use_rollback": True, "use_drift_detection": True},
        models_dir       = f"models/e6_rollback_check_{effective_run_id}",
    )
    bad_v = registry.register(
        model       = _DegradedChallengerModel(),
        name        = "degraded_challenger_test",
        train_start = str(eval_df["TX_DATETIME"].min().date()),
        train_end   = str(eval_df["TX_DATETIME"].min().date()),
        metrics     = {"pr_auc": 0.01},
        hyperparams = {},
        status      = "candidate",
    )
    registry.promote(bad_v)
    controller._post_deploy_active = True
    controller._post_deploy_buffer = []

    feat_matrix = eval_df[feature_cols].to_numpy(dtype=np.float64)
    y_true_arr  = eval_df["TX_FRAUD"].to_numpy(dtype=np.int64)
    tx_dt_list  = eval_df["TX_DATETIME"].tolist()
    tx_id_arr   = eval_df["TRANSACTION_ID"].to_numpy(dtype=np.int64)

    max_rows = min(len(eval_df), 10_000)
    rollback_tx = None
    for i in range(max_rows):
        prod_model, _ = registry.get_production_model()
        proba = float(prod_model.predict_proba(eval_df[feature_cols].iloc[i : i + 1])[:, 1][0]) \
                if isinstance(prod_model, _DegradedChallengerModel) else 0.0
        if not isinstance(prod_model, _DegradedChallengerModel):
            # Fallback if restored mid-loop
            proba = float(prod_model.predict_proba(eval_df[feature_cols].iloc[i : i + 1])[:, 1][0])
        pred = int(proba >= 0.5)
        controller.process_precomputed_transaction(
            feat_vals  = feat_matrix[i],
            tx_id      = int(tx_id_arr[i]),
            y_true     = int(y_true_arr[i]),
            timestamp  = tx_dt_list[i],
            prod_model = prod_model,
            pred       = pred,
            prob       = proba,
        )
        if registry.rollback_count > 0 and rollback_tx is None:
            rollback_tx = i + 1
            break

    restored_v = registry.production_version
    restored_model, _ = registry.get_production_model()
    post_slice = eval_df.iloc[max_rows : min(len(eval_df), max_rows + 2000)]
    post_recall = None
    if len(post_slice) > 0 and int(post_slice["TX_FRAUD"].sum()) > 0:
        p_proba = restored_model.predict_proba(post_slice[feature_cols])[:, 1]
        p_pred  = (p_proba >= 0.5).astype(int)
        post_recall = float(evaluate_predictions(post_slice["TX_FRAUD"].values, p_pred, p_proba).get("recall", 0.0))

    return {
        "rollback_triggered":        registry.rollback_count > 0,
        "rollback_count":            int(registry.rollback_count),
        "promoted_bad_version":      int(bad_v),
        "restored_version":          int(restored_v),
        "rollback_at_tx":            rollback_tx,
        "post_rollback_recall_2k":   post_recall,
    }


def run_e6_safety(run_id: str | None = None, resume: bool = False, results_dir: str = "results"):
    """
    E6: Part 1 — Validation gate effectiveness under drift; Part 2 — Controlled post-deployment rollback.
    """
    abrupt_day = int(cfg.get("experiments", {}).get("abrupt_drift_day", 70))
    log.info("=" * 60)
    log.info(f"EXPERIMENT E6: SAFETY (Validation Gate + Rollback, drift_day={abrupt_day})")
    log.info("=" * 60)
    effective_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    with _mlflow_run("E6_safety") as active_run:
        mlflow_id = active_run.info.run_id if active_run is not None else None
        _update_experiment_status("e6_safety", "in_progress", effective_run_id, mlflow_id, results_dir=results_dir)
        delay = cfg["delayed_labels"]["default_delay_days"]
        _log_params({
            "experiment":             "E6_safety",
            "run_id":                 effective_run_id,
            "inject_drift":           "abrupt",
            "drift_day":              abrupt_day,
            "gate_prauc_improvement": cfg["adaptation"]["gate"]["prauc_improvement"],
            "gate_recall_floor":      cfg["adaptation"]["gate"]["recall_floor"],
            "gate_fpr_ceiling":       cfg["adaptation"]["gate"]["fpr_ceiling"],
            "label_delay_days":       delay,
        })

        train_df, eval_df, feature_cols = prepare_data(inject_drift="abrupt", drift_day=abrupt_day)
        drift_stats = _summarize_drift_injection(eval_df)
        _log_metrics(drift_stats)

        _train_days = cfg["splits"]["train_days"]
        comparison = run_streaming_comparison(
            experiment_name  = "e6_safety",
            train_df         = train_df,
            eval_df          = eval_df,
            feature_cols     = feature_cols,
            drift_scenario   = "abrupt",
            label_delay_days = delay,
            cfg              = cfg,
            results_dir      = results_dir,
            run_models       = ["static", "adaptguard"],
            drift_onset_day  = max(0, abrupt_day - _train_days),
            run_id           = effective_run_id,
            resume           = resume,
        )

        rollback_check = _run_controlled_rollback_check(train_df, eval_df, feature_cols, effective_run_id)
        log.info(f"  E6 Part 2 Rollback Check: {rollback_check}")

        ag_result = comparison.results.get("adaptguard_ai")
        safety_summary = {
            "experiment":           "E6_safety",
            "run_id":               effective_run_id,
            "rejection_count":      ag_result.rejection_count   if ag_result else None,
            "rollback_count":       ag_result.rollback_count    if ag_result else None,
            "adaptation_events":    ag_result.adaptation_events if ag_result else None,
            "adaptguard_pr_auc":    ag_result.final_metrics.get("pr_auc") if ag_result else None,
            "controlled_rollback":  rollback_check,
        }

        _log_comparison_to_mlflow("e6_safety", comparison, results_dir=results_dir)

        if ag_result:
            _log_metrics({
                "e6_rejection_count":   ag_result.rejection_count,
                "e6_rollback_count":    ag_result.rollback_count,
                "e6_adaptation_events": ag_result.adaptation_events,
                "e6_persistence_any":   ag_result.final_metrics.get("persistence_any", 0),
                "e6_controlled_rollback_triggered": int(rollback_check["rollback_triggered"]),
            })

        out_path = str(Path(results_dir) / "e6_safety_summary.json")
        _atomic_save_json(Path(out_path), safety_summary)

        _log_artifact(str(Path(results_dir) / "e6_safety_comparison.json"))
        _log_artifact(out_path)
        _update_experiment_status(
            "e6_safety", "completed", effective_run_id, mlflow_id,
            artifacts=[str(Path(results_dir) / "e6_safety_comparison.json"), out_path],
            results_dir=results_dir,
        )
        log.info(
            f"E6 complete. Rejections={safety_summary['rejection_count']} | "
            f"StreamRollbacks={safety_summary['rollback_count']} | "
            f"ControlledRollback={rollback_check['rollback_triggered']} (tx={rollback_check['rollback_at_tx']})"
        )

    return comparison


# ============================================================
# Oracle Experiment — Zero-delay Upper Bound
# ============================================================

def run_oracle(run_id: str | None = None, resume: bool = False, results_dir: str = "results"):
    """
    Oracle: Upper-bound reference — AdaptGuard AI with 0-day label delay.
    """
    abrupt_day = int(cfg.get("experiments", {}).get("abrupt_drift_day", 70))
    log.info("=" * 60)
    log.info(f"ORACLE: ZERO-DELAY UPPER BOUND (drift_day={abrupt_day})")
    log.info("=" * 60)
    effective_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    with _mlflow_run("Oracle_zero_delay") as active_run:
        mlflow_id = active_run.info.run_id if active_run is not None else None
        _update_experiment_status("oracle", "in_progress", effective_run_id, mlflow_id, results_dir=results_dir)
        _log_params({
            "experiment":       "oracle",
            "run_id":           effective_run_id,
            "label_delay_days": 0,
            "inject_drift":     "abrupt",
            "drift_day":        abrupt_day,
            "note":             "0-day delay = perfect label availability",
        })

        train_df, eval_df, feature_cols = prepare_data(inject_drift="abrupt", drift_day=abrupt_day)
        drift_stats = _summarize_drift_injection(eval_df)
        _log_metrics(drift_stats)

        _train_days = cfg["splits"]["train_days"]
        comparison = run_streaming_comparison(
            experiment_name  = "oracle",
            train_df         = train_df,
            eval_df          = eval_df,
            feature_cols     = feature_cols,
            drift_scenario   = "abrupt",
            label_delay_days = 0,
            cfg              = cfg,
            results_dir      = results_dir,
            run_models       = ["static", "adaptguard"],
            drift_onset_day  = max(0, abrupt_day - _train_days),
            run_id           = effective_run_id,
            resume           = resume,
        )

        _log_comparison_to_mlflow("oracle", comparison, results_dir=results_dir)

        oracle_result = comparison.results.get("adaptguard_ai")
        oracle_prauc  = oracle_result.final_metrics.get("pr_auc", 0.0) if oracle_result else 0.0

        if oracle_result:
            _log_metrics({
                "oracle_adaptguard_prauc":       oracle_prauc,
                "oracle_adaptguard_adaptations": oracle_result.adaptation_events,
                "oracle_pred_drift_detected":    oracle_result.final_metrics.get("pred_drift_detected", 0),
            })

        _update_experiment_status(
            "oracle", "completed", effective_run_id, mlflow_id,
            artifacts=[
                str(Path(results_dir) / "oracle_comparison.json"),
                str(Path(results_dir) / "oracle_summary.csv"),
            ],
            results_dir=results_dir,
        )
        log.info(
            f"Oracle complete. AdaptGuard AI (0-delay) PR-AUC={oracle_prauc:.4f}"
        )

    return comparison


# ============================================================
# Ablation Study
# ============================================================

def run_ablation(run_id: str | None = None, resume: bool = False, results_dir: str = "results"):
    """
    Run all ablation conditions (A0–A6) and produce a comparison table.
    """
    abrupt_day = int(cfg.get("experiments", {}).get("abrupt_drift_day", 70))
    log.info("=" * 60)
    log.info(f"ABLATION STUDY (A0–A6, 3-channel architecture, drift_day={abrupt_day})")
    log.info("=" * 60)
    effective_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    ablation_results: dict[str, dict] = {}
    ablation_ckpt = Path(results_dir) / "checkpoints" / f"ablation_{effective_run_id}_results.json"
    if resume and ablation_ckpt.exists():
        try:
            with open(ablation_ckpt, "r", encoding="utf-8") as f:
                ablation_results = json.load(f)
            log.info(f"Loaded {len(ablation_results)} cached ablation conditions from {ablation_ckpt}")
        except Exception as exc:
            log.warning(f"Could not load ablation checkpoint: {exc}")

    with _mlflow_run("Ablation_study") as active_run:
        mlflow_id = active_run.info.run_id if active_run is not None else None
        _update_experiment_status("ablation", "in_progress", effective_run_id, mlflow_id, results_dir=results_dir)
        _log_params({
            "experiment":     "ablation",
            "run_id":         effective_run_id,
            "n_conditions":   len(ABLATION_CONFIGS),
            "conditions":     str(list(ABLATION_CONFIGS.keys())),
            "drift_scenario": "abrupt",
            "drift_day":      abrupt_day,
        })

        train_df, eval_df, feature_cols = prepare_data(inject_drift="abrupt", drift_day=abrupt_day)
        drift_stats = _summarize_drift_injection(eval_df)
        _log_metrics(drift_stats)
        delay = cfg["delayed_labels"]["default_delay_days"]

        for ablation_name, flags in ABLATION_CONFIGS.items():
            if resume and ablation_name in ablation_results and isinstance(ablation_results[ablation_name].get("pr_auc"), float):
                log.info(f"  [RESUME] Skipping completed ablation {ablation_name}")
                continue

            description = flags["description"]
            ablation_flags = {k: v for k, v in flags.items() if k != "description"}
            log.info(f"  Running ablation {ablation_name}: {description}")

            try:
                _train_days = cfg["splits"]["train_days"]
                comparison = run_streaming_comparison(
                    experiment_name  = f"ablation_{ablation_name}",
                    train_df         = train_df,
                    eval_df          = eval_df,
                    feature_cols     = feature_cols,
                    drift_scenario   = "abrupt",
                    label_delay_days = delay,
                    cfg              = cfg,
                    results_dir      = results_dir,
                    ablation_flags   = ablation_flags,
                    run_models       = ["adaptguard"],
                    drift_onset_day  = max(0, abrupt_day - _train_days),
                    run_id           = effective_run_id,
                    resume           = resume,
                )

                ag_result = comparison.results.get("adaptguard_ai")
                if ag_result:
                    m = ag_result.final_metrics
                    ablation_results[ablation_name] = {
                        "pr_auc":            m.get("pr_auc", 0.0),
                        "recall":            m.get("recall", 0.0),
                        "precision":         m.get("precision", 0.0),
                        "fpr":               m.get("fpr", 0.0),
                        "adaptation_count":  ag_result.adaptation_events,
                        "rejection_count":   ag_result.rejection_count,
                        "rollback_count":    ag_result.rollback_count,
                        "pred_drift_detected": m.get("pred_drift_detected", 0),
                        "persistence_any":      m.get("persistence_any", 0),
                        "persistence_perf_frac": m.get("persistence_perf_frac", 0.0),
                    }
                    _atomic_save_json(ablation_ckpt, ablation_results)
                    _log_metrics({f"{ablation_name}_{k}": v
                                  for k, v in ablation_results[ablation_name].items()
                                  if isinstance(v, (int, float))})

                log.info(
                    f"    {ablation_name}: PR-AUC={ablation_results.get(ablation_name, {}).get('pr_auc', 'TBD'):.4f}"
                )

            except Exception as e:
                log.error(f"  Ablation {ablation_name} FAILED: {e}")
                ablation_results[ablation_name] = {
                    k: "ERROR" for k in [
                        "pr_auc", "recall", "precision", "fpr",
                        "adaptation_count", "rejection_count", "rollback_count",
                        "pred_drift_detected", "persistence_any",
                    ]
                }

        table = format_ablation_table(ablation_results) if ablation_results \
                else initialize_empty_ablation_table()
        table_path = str(Path(results_dir) / "ablation_table.csv")
        Path(results_dir).mkdir(parents=True, exist_ok=True)
        tmp_csv = Path(table_path).with_suffix(".csv.tmp")
        table.to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, table_path)

        _log_artifact(table_path)
        _update_experiment_status(
            "ablation", "completed", effective_run_id, mlflow_id,
            artifacts=[table_path],
            results_dir=results_dir,
        )
        log.info(f"Ablation table saved: {table_path}")
        log.info("\n" + table.to_string())

    return table


# ============================================================
# Experiment E7 — Learnable Concept Drift (Genuine Adaptation & Recovery)
# ============================================================

def run_e7_concept_drift(run_id: str | None = None, resume: bool = False, results_dir: str = "results"):
    """
    E7: Controlled learnable concept drift inside the evaluation window.
    Verifies end-to-end champion degradation -> detection -> eligible historical
    training -> validation gate pass -> promotion -> measurable post-drift recovery.
    """
    concept_day = int(cfg.get("experiments", {}).get("concept_drift_day", 70))
    log.info("=" * 60)
    log.info(f"EXPERIMENT E7: LEARNABLE CONCEPT DRIFT (day {concept_day})")
    log.info("=" * 60)
    effective_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    with _mlflow_run("E7_concept_drift") as active_run:
        mlflow_id = active_run.info.run_id if active_run is not None else None
        _update_experiment_status("e7_concept_drift", "in_progress", effective_run_id, mlflow_id, results_dir=results_dir)
        delay = cfg["delayed_labels"]["default_delay_days"]
        _log_params({
            "experiment":   "E7_concept_drift",
            "run_id":       effective_run_id,
            "inject_drift": "concept",
            "drift_day":    concept_day,
            "label_delay":  delay,
        })

        train_df, eval_df, feature_cols = prepare_data(inject_drift="concept", drift_day=concept_day)
        drift_stats = _summarize_drift_injection(eval_df)
        _log_metrics(drift_stats)
        log.info(f"  Drift verification: {drift_stats}")

        _train_days = cfg["splits"]["train_days"]
        comparison = run_streaming_comparison(
            experiment_name  = "e7_concept_drift",
            train_df         = train_df,
            eval_df          = eval_df,
            feature_cols     = feature_cols,
            drift_scenario   = "concept",
            label_delay_days = delay,
            cfg              = cfg,
            results_dir      = results_dir,
            drift_onset_day  = max(0, concept_day - _train_days),
            run_id           = effective_run_id,
            resume           = resume,
        )

        _log_comparison_to_mlflow("e7_concept_drift", comparison, results_dir=results_dir)
        if "adaptguard_ai" in comparison.results:
            gain = compute_adaptation_gain(
                comparison.results.get("static_xgboost", comparison.results["adaptguard_ai"]),
                comparison.results["adaptguard_ai"],
            )
            log.info(f"  E7 Adaptation Gain (PR-AUC): {gain['adaptation_gain_prauc']:.4f}")
            _log_metrics({"e7_adaptation_gain_prauc": gain["adaptation_gain_prauc"]})

        _update_experiment_status(
            "e7_concept_drift", "completed", effective_run_id, mlflow_id,
            artifacts=[
                str(Path(results_dir) / "e7_concept_drift_comparison.json"),
                str(Path(results_dir) / "e7_concept_drift_summary.csv"),
            ],
            results_dir=results_dir,
        )
        log.info("E7 complete.")
    return comparison


# ============================================================
# Main CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="AdaptGuard AI Experiment Runner")
    parser.add_argument(
        "--experiment",
        default = "e1_stable",
        choices = [
            "all", "e1_stable", "e2_abrupt", "e3_gradual",
            "e4_recurring", "e5_delayed", "e6_safety", "e7_concept_drift",
            "oracle", "ablation"
        ],
        help    = "Which experiment to run",
    )
    parser.add_argument(
        "--resume",
        action  = "store_true",
        help    = "Resume from completed experiments / model checkpoints in benchmark_status.json",
    )
    parser.add_argument(
        "--run-id",
        default = None,
        help    = "Explicit unique run ID (defaults to stored suite run_id on --resume or UTC timestamp)",
    )
    parser.add_argument(
        "--results-dir",
        default = "results",
        help    = "Output directory for comparison JSONs/CSVs/status (keeps earlier runs separate)",
    )
    args = parser.parse_args()

    results_dir = args.results_dir
    status_data = _load_benchmark_status(results_dir) if args.resume else {"suite_run_id": None, "experiments": {}}
    suite_run_id = args.run_id or status_data.get("suite_run_id") or (
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    )

    exp_runners = [
        ("e1_stable",        run_e1_stable),
        ("e2_abrupt",        run_e2_abrupt),
        ("e3_gradual",       run_e3_gradual),
        ("e4_recurring",     run_e4_recurring),
        ("e5_delayed",       run_e5_delayed_labels),
        ("e6_safety",        run_e6_safety),
        ("e7_concept_drift", run_e7_concept_drift),
        ("oracle",           run_oracle),
        ("ablation",         run_ablation),
    ]

    for exp_key, fn in exp_runners:
        if args.experiment != "all" and args.experiment != exp_key:
            continue
        exp_state = status_data.get("experiments", {}).get(exp_key, {})
        if args.resume and exp_state.get("status") == "completed":
            artifacts = exp_state.get("artifacts", [])
            if artifacts and all(Path(a).exists() for a in artifacts):
                log.info(f"[RESUME] Skipping completed experiment '{exp_key}' (run_id={exp_state.get('run_id')}).")
                continue
        exp_run_id = args.run_id or exp_state.get("run_id") or suite_run_id
        fn(run_id=exp_run_id, resume=args.resume, results_dir=results_dir)

    log.info("All requested experiments complete.")


if __name__ == "__main__":
    main()
