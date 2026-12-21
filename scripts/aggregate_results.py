"""
AdaptGuard AI — Phase G: Result Aggregation & Statistical Comparison
Loads all experiment JSON results and produces:
  - Cross-experiment summary CSV
  - Paired statistical comparisons (AdaptGuard AI vs each baseline)
  - Effect-size table (Cohen's dz + 95% CI from rolling windows)
  - Adaptation frequency table
  - Ablation summary (from ablation_table.csv if exists)
  - Reproducibility metadata JSON

Run from project root:
  python scripts/aggregate_results.py
"""

import sys
import json
import datetime
import platform
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.evaluation.statistical import (
    compute_rolling_paired_comparison,
    compare_all_models_to_reference,
    summarize_metric_over_windows,
)
from src.utils.config import load_config
from src.utils.logger import get_logger

log = get_logger("scripts.aggregate")

RESULTS_DIR = Path("results")
EXPERIMENTS  = ["e1_stable", "e2_abrupt", "e3_gradual", "e4_recurring",
                 "e5_delay_0d", "e5_delay_1d", "e5_delay_3d", "e5_delay_7d",
                 "e6_safety", "e7_concept_drift", "oracle"]
PRIMARY_METRIC = "pr_auc"
SECONDARY_METRICS = ["recall", "precision", "f1", "fpr"]
ALL_COMPARISON_METRICS = [PRIMARY_METRIC] + SECONDARY_METRICS
MODEL_ORDER = ["static_xgboost", "periodic_7d", "always_online", "adaptguard_ai"]


def _compute_business_costs(final_metrics: dict) -> dict[str, float]:
    """Compute C1 (10:1), C2 (5:1), C3 (2:1) business costs from confusion counts."""
    fn = final_metrics.get("fn")
    fp = final_metrics.get("fp")
    if fn is None or fp is None:
        return {"c1": float("nan"), "c2": float("nan"), "c3": float("nan")}
    fn_i, fp_i = int(fn), int(fp)
    return {
        "c1": float(10 * fn_i + 1 * fp_i),
        "c2": float(5 * fn_i + 1 * fp_i),
        "c3": float(2 * fn_i + 1 * fp_i),
    }


def load_experiment(name: str, results_dir: Path = RESULTS_DIR) -> dict | None:
    path = results_dir / f"{name}_comparison.json"
    if not path.exists():
        log.warning(f"Missing: {path}")
        return None
    with open(path) as f:
        return json.load(f)


def build_cross_experiment_table(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Load all experiments and produce a wide metrics table."""
    rows = []
    for exp_name in EXPERIMENTS:
        data = load_experiment(exp_name, results_dir=results_dir)
        if data is None:
            continue
        runtimes = data.get("run_time_seconds", {})
        for model_name, model_data in data.get("models", {}).items():
            m = model_data.get("final_metrics", {})
            costs = _compute_business_costs(m)
            rt = runtimes.get(model_name)
            rows.append({
                "Experiment":        exp_name,
                "Drift":             data.get("drift_scenario", "?"),
                "Delay(d)":          data.get("label_delay_days", "?"),
                "Model":             model_name,
                "PR-AUC":            round(m.get("pr_auc", float("nan")), 4),
                "ROC-AUC":           round(m.get("roc_auc", float("nan")), 4),
                "Recall":            round(m.get("recall", float("nan")), 4),
                "Precision":         round(m.get("precision", float("nan")), 4),
                "F1":                round(m.get("f1", float("nan")), 4),
                "F2":                round(m.get("f2", float("nan")), 4),
                "FPR":               round(m.get("fpr", float("nan")), 4),
                "Business_Cost_C1":  costs["c1"],
                "Business_Cost_C2":  costs["c2"],
                "Business_Cost_C3":  costs["c3"],
                "Adaptations":       model_data.get("adaptation_events", 0),
                "Rejections":        model_data.get("rejection_count", 0),
                "Rollbacks":         model_data.get("rollback_count", 0),
                "N_Tx":              model_data.get("n_transactions", 0),
                "N_Samples_Eval":    m.get("n_samples", model_data.get("n_transactions", 0)),
                "N_Confirmed":       m.get("n_confirmed_samples"),
                "Runtime(s)":        round(rt, 2) if rt is not None else float("nan"),
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        out = results_dir / "cross_experiment_summary.csv"
        df.to_csv(out, index=False)
        log.info(f"Cross-experiment table saved: {out} ({len(df)} rows)")
    return df


def build_effect_size_table(
    experiments_data: dict[str, dict],
    metrics: list[str] | None = None,
    out_filename: str = "effect_size_table.csv",
    results_dir: Path = RESULTS_DIR,
) -> pd.DataFrame:
    """
    For each experiment, compute paired effect size (Cohen's dz from rolling windows)
    comparing AdaptGuard AI vs each baseline on the requested metrics.
    """
    target_metrics = metrics or [PRIMARY_METRIC]
    rows = []
    for exp_name, data in experiments_data.items():
        models = data.get("models", {})
        ag_history = models.get("adaptguard_ai", {}).get("rolling_history", [])
        if not ag_history:
            continue

        for metric in target_metrics:
            for baseline in ["static_xgboost", "periodic_7d", "always_online"]:
                bl_history = models.get(baseline, {}).get("rolling_history", [])
                if not bl_history:
                    continue

                stat = compute_rolling_paired_comparison(bl_history, ag_history, metric=metric)
                rows.append({
                    "Experiment":       exp_name,
                    "Baseline":         baseline,
                    "Reference":        "adaptguard_ai",
                    "Metric":           metric,
                    "Mean_A(Baseline)": round(stat["mean_a"], 4),
                    "Mean_B(AG)":       round(stat["mean_b"], 4),
                    "Mean_Diff":        round(stat["mean_diff"], 4),
                    "95%_CI_Lower":     round(stat["ci_lower"], 4),
                    "95%_CI_Upper":     round(stat["ci_upper"], 4),
                    "Cohen_dz":         stat["cohens_dz"],
                    "Magnitude":        stat["cohens_dz_magnitude"],
                    "Direction":        stat["direction"],
                    "p_wilcoxon":       stat.get("wilcoxon_pvalue"),
                    "p_ttest":          stat.get("t_pvalue"),
                    "N_Windows":        stat["n_pairs"],
                })

    df = pd.DataFrame(rows)
    if not df.empty:
        out = results_dir / out_filename
        df.to_csv(out, index=False)
        log.info(f"Effect-size table saved: {out} ({len(df)} rows)")
    return df


def build_timeline_summary(experiments_data: dict[str, dict], results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Extract detection, confirmation, decision, training, promotion, and recovery delays."""
    rows = []
    for exp_name, data in experiments_data.items():
        td = data.get("models", {}).get("adaptguard_ai", {}).get("timeline_data", {})
        summaries = td.get("summaries", [])
        recoveries = {r.get("event_id"): r for r in td.get("recoveries", []) if isinstance(r, dict)}
        for s in summaries:
            ev_id = s.get("event_id")
            rec = recoveries.get(ev_id, {})
            rows.append({
                "Experiment":                    exp_name,
                "Event_ID":                      ev_id,
                "Drift_Type":                    s.get("drift_type"),
                "First_Channel":                 s.get("first_channel"),
                "Onset_Day":                     s.get("onset_day"),
                "Detection_Day":                 s.get("detection_day"),
                "Persistence_Day":               s.get("persistence_day"),
                "Decision_Day":                  s.get("decision_day"),
                "Promotion_Day":                 s.get("promotion_day"),
                "Recovery_Day":                  s.get("recovery_day"),
                "Detection_Delay_Days":          s.get("detection_delay_days"),
                "Confirmation_Delay_Days":       s.get("confirmation_delay_days"),
                "Decision_Delay_Days":           s.get("decision_delay_days"),
                "Adaptation_Delay_Days":         s.get("adaptation_completion_delay_days"),
                "Recovery_Delay_Days":           s.get("recovery_delay_days"),
                "Pre_Drift_PRAUC":               rec.get("pre_drift_prauc"),
                "Post_Adapt_PRAUC":              rec.get("post_adapt_prauc"),
                "Is_Full_Recovery":              rec.get("is_full_recovery"),
                "Degradation_Pct":               rec.get("degradation_pct"),
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        out = results_dir / "timeline_summary.csv"
        df.to_csv(out, index=False)
        log.info(f"Timeline summary saved: {out} ({len(df)} rows)")
    return df


def build_cost_summary(experiments_data: dict[str, dict], results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Extract AdaptGuard adaptation cost breakdown and lifecycle counts per experiment."""
    rows = []
    for exp_name, data in experiments_data.items():
        ag = data.get("models", {}).get("adaptguard_ai", {})
        td = ag.get("timeline_data", {})
        cs = td.get("cost_summary", {})
        ls = td.get("lifecycle_summary", {})
        runtimes = data.get("run_time_seconds", {})
        rows.append({
            "Experiment":             exp_name,
            "Runtime_AdaptGuard_s":   round(runtimes.get("adaptguard_ai", float("nan")), 2)
                                      if runtimes.get("adaptguard_ai") is not None else float("nan"),
            "Runtime_AlwaysOnline_s": round(runtimes.get("always_online", float("nan")), 2)
                                      if runtimes.get("always_online") is not None else float("nan"),
            "Runtime_Periodic7d_s":   round(runtimes.get("periodic_7d", float("nan")), 2)
                                      if runtimes.get("periodic_7d") is not None else float("nan"),
            "Runtime_Static_s":       round(runtimes.get("static_xgboost", float("nan")), 2)
                                      if runtimes.get("static_xgboost") is not None else float("nan"),
            "Challenger_Trainings":   cs.get("challenger_trainings", 0),
            "Promotions":             cs.get("promotions", ag.get("adaptation_events", 0)),
            "Rejections":             cs.get("rejections", ag.get("rejection_count", 0)),
            "Rollbacks":              cs.get("rollbacks", ag.get("rollback_count", 0)),
            "Skipped_Insufficient":   cs.get("skipped_insufficient", 0),
            "Total_Train_Time_s":     cs.get("total_training_time_s"),
            "Mean_Train_Time_s":      cs.get("mean_training_time_s"),
            "Update_Rate":            cs.get("update_rate"),
            "Rejection_Rate":         cs.get("rejection_rate"),
            "Total_Lifecycle_Events": ls.get("total_events"),
            "Total_Decision_Traces":  ls.get("total_traces"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        out = results_dir / "cost_summary.csv"
        df.to_csv(out, index=False)
        log.info(f"Cost summary saved: {out} ({len(df)} rows)")
    return df


def build_e5_delay_cost_table(cross_df: pd.DataFrame, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Compute E5 Cost of Delay relative to Oracle (0-day delay) across models and delays."""
    if cross_df.empty:
        return pd.DataFrame()
    e5_df = cross_df[cross_df["Experiment"].str.startswith("e5_delay_")].copy()
    if e5_df.empty:
        return pd.DataFrame()

    oracle_rows = cross_df[cross_df["Experiment"] == "oracle"]
    oracle_prauc_by_model = dict(zip(oracle_rows["Model"], oracle_rows["PR-AUC"]))
    e5_0d_rows = e5_df[e5_df["Experiment"] == "e5_delay_0d"]
    e5_0d_by_model = dict(zip(e5_0d_rows["Model"], e5_0d_rows["PR-AUC"]))

    rows = []
    for _, row in e5_df.iterrows():
        model = row["Model"]
        ref_0d = e5_0d_by_model.get(model, oracle_prauc_by_model.get(model))
        cost_of_delay = round(ref_0d - row["PR-AUC"], 4) if ref_0d is not None else float("nan")
        rows.append({
            "Experiment":      row["Experiment"],
            "Delay(d)":        row["Delay(d)"],
            "Model":           model,
            "PR-AUC":          row["PR-AUC"],
            "Zero_Delay_Ref":  ref_0d,
            "Cost_of_Delay":   cost_of_delay,
            "Adaptations":     row["Adaptations"],
            "Rejections":      row["Rejections"],
        })
    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out = results_dir / "e5_delay_cost_summary.csv"
        out_df.to_csv(out, index=False)
        log.info(f"E5 delay cost table saved: {out}")
    return out_df


def build_adaptation_table(cross_df: pd.DataFrame, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Extract AdaptGuard AI adaptation efficiency stats."""
    if cross_df.empty:
        return pd.DataFrame()
    ag_df = cross_df[cross_df["Model"] == "adaptguard_ai"].copy()
    if ag_df.empty:
        return pd.DataFrame()
    out = results_dir / "adaptation_frequency_table.csv"
    ag_df.to_csv(out, index=False)
    log.info(f"Adaptation table saved: {out}")
    return ag_df


def build_reproducibility_metadata(results_dir: Path = RESULTS_DIR) -> dict:
    """Record software versions, config, seeds, and MLflow run provenance."""
    cfg = load_config()
    import sklearn, xgboost, scipy

    bench_status = {}
    status_path = results_dir / "benchmark_status.json"
    if status_path.exists():
        with open(status_path) as f:
            bench_status = json.load(f)

    mlflow_runs = {}
    mlflow_db = Path("mlruns.db")
    if mlflow_db.exists():
        try:
            import mlflow
            mlflow.set_tracking_uri(cfg.get("mlflow", {}).get("tracking_uri", "sqlite:///mlruns.db"))
            client = mlflow.tracking.MlflowClient()
            for exp_name, exp_meta in bench_status.get("experiments", {}).items():
                run_id = exp_meta.get("mlflow_run_id")
                if run_id:
                    try:
                        run = client.get_run(run_id)
                        mlflow_runs[exp_name] = {
                            "mlflow_run_id": run_id,
                            "status": run.info.status,
                            "artifact_uri": run.info.artifact_uri,
                            "artifacts": [a.path for a in client.list_artifacts(run_id)],
                        }
                    except Exception as exc:
                        mlflow_runs[exp_name] = {"mlflow_run_id": run_id, "error": str(exc)}
        except Exception as exc:
            log.warning(f"Could not query MLflow tracking DB: {exc}")

    meta = {
        "generated_at": datetime.datetime.now().isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
        "scipy_version": scipy.__version__,
        "suite_run_id": bench_status.get("suite_run_id"),
        "benchmark_status": bench_status.get("experiments", {}),
        "mlflow_runs": mlflow_runs,
        "config": {
            "simulator": cfg.get("simulator", {}),
            "splits":    cfg.get("splits", {}),
            "delayed_labels": cfg.get("delayed_labels", {}),
            "evaluation": {k: v for k, v in cfg.get("evaluation", {}).items()
                           if k in ("primary_metric", "bootstrap_samples",
                                    "confidence_level", "recovery_tolerance")},
            "adaptation": cfg.get("adaptation", {}),
        },
    }
    out = results_dir / "reproducibility_metadata.json"
    with open(out, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    log.info(f"Reproducibility metadata saved: {out}")
    return meta


def main():
    import argparse
    parser = argparse.ArgumentParser(description="AdaptGuard AI Phase G Result Aggregation")
    parser.add_argument("--results-dir", default="results", help="Directory containing experiment comparison JSONs")
    args = parser.parse_args()
    rdir = Path(args.results_dir)
    rdir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info(f"AdaptGuard AI — Phase G: Result Aggregation ({rdir})")
    log.info("=" * 60)

    # 1. Cross-experiment table
    cross_df = build_cross_experiment_table(results_dir=rdir)
    if cross_df.empty:
        log.warning("No experiment results found. Run experiments first.")
        return

    # 2. Load raw JSON for paired stats, timelines, costs
    experiments_data = {}
    for exp_name in EXPERIMENTS:
        data = load_experiment(exp_name, results_dir=rdir)
        if data is not None:
            experiments_data[exp_name] = data

    # 3. Effect-size tables (primary PR-AUC + all metrics)
    eff_df = build_effect_size_table(
        experiments_data, metrics=[PRIMARY_METRIC], out_filename="effect_size_table.csv", results_dir=rdir
    )
    eff_all_df = build_effect_size_table(
        experiments_data, metrics=ALL_COMPARISON_METRICS, out_filename="effect_size_table_all_metrics.csv", results_dir=rdir
    )

    # 4. Adaptation, timeline, cost, and E5 delay tables
    adapt_df = build_adaptation_table(cross_df, results_dir=rdir)
    timeline_df = build_timeline_summary(experiments_data, results_dir=rdir)
    cost_df = build_cost_summary(experiments_data, results_dir=rdir)
    e5_df = build_e5_delay_cost_table(cross_df, results_dir=rdir)

    # 5. Reproducibility metadata
    meta = build_reproducibility_metadata(results_dir=rdir)

    # 6. Print summary
    log.info("\n" + "=" * 60)
    log.info("AGGREGATION COMPLETE")
    log.info(f"  Experiments loaded: {len(experiments_data)}")
    log.info(f"  Total rows:         {len(cross_df)}")
    if not eff_df.empty:
        log.info(f"  Effect-size rows:   {len(eff_df)} (all metrics: {len(eff_all_df)})")
    if not timeline_df.empty:
        log.info(f"  Timeline rows:      {len(timeline_df)}")
    if not cost_df.empty:
        log.info(f"  Cost rows:          {len(cost_df)}")
    if not e5_df.empty:
        log.info(f"  E5 delay rows:      {len(e5_df)}")
    log.info("=" * 60)
    if not cross_df.empty:
        print("\n--- Cross-Experiment Summary (AdaptGuard AI) ---")
        ag_rows = cross_df[cross_df["Model"] == "adaptguard_ai"]
        print(ag_rows[["Experiment", "PR-AUC", "Recall", "Adaptations", "Rejections", "Rollbacks"]].to_string(index=False))
    if not eff_df.empty:
        print("\n--- Effect-Size Table (PR-AUC) ---")
        print(eff_df[["Experiment", "Baseline", "Mean_Diff", "95%_CI_Lower",
                       "95%_CI_Upper", "Cohen_dz", "Magnitude", "Direction"]].to_string(index=False))


if __name__ == "__main__":
    main()
