"""
AdaptGuard AI — Statistical Evaluation
Bootstrap confidence intervals and summary statistics for research reporting.

Per the v2 spec, results must not rely on a single number:
- Multiple experimental windows where applicable
- Bootstrap 95% confidence intervals
- Mean ± standard deviation
- Statistical comparisons when justified
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Optional

from src.utils.logger import get_logger

log = get_logger("evaluation.statistical")


def bootstrap_ci(
    y_true:      np.ndarray,
    y_proba:     np.ndarray,
    metric_func: callable,
    n_samples:   int = 1000,
    ci_level:    float = 0.95,
    random_state: int = 42,
) -> dict:
    """
    Compute bootstrap confidence interval for a given metric.

    Args:
        y_true:      Ground-truth labels.
        y_proba:     Predicted probabilities.
        metric_func: Function(y_true, y_proba) → float.
        n_samples:   Number of bootstrap resamples.
        ci_level:    Confidence level (default 0.95 = 95% CI).
        random_state: Seed for reproducibility.

    Returns:
        Dict with mean, std, lower_ci, upper_ci.
    """
    rng    = np.random.RandomState(random_state)
    n      = len(y_true)
    scores = []

    for _ in range(n_samples):
        idx = rng.choice(n, n, replace=True)
        try:
            score = metric_func(y_true[idx], y_proba[idx])
            scores.append(score)
        except Exception:
            pass

    scores = np.array(scores)
    alpha  = (1 - ci_level) / 2

    return {
        "mean":      float(np.mean(scores)),
        "std":       float(np.std(scores)),
        "lower_ci":  float(np.percentile(scores, alpha * 100)),
        "upper_ci":  float(np.percentile(scores, (1 - alpha) * 100)),
        "ci_level":  ci_level,
        "n_samples": n_samples,
    }


def compare_models(
    y_true:      np.ndarray,
    proba_a:     np.ndarray,
    proba_b:     np.ndarray,
    metric_func: callable,
    n_samples:   int = 1000,
    random_state: int = 42,
) -> dict:
    """
    Bootstrap-based paired comparison of two models on the same test set.

    Resamples transactions with replacement preserving pairing:
    (y_i, proba_a_i, proba_b_i) are resampled as a unit.

    Returns:
        Dict with model_a stats, model_b stats, difference, p-value estimate,
        and paired effect-size (Cohen's dz) with direction and magnitude interpretation.
    """
    rng = np.random.RandomState(random_state)
    n   = len(y_true)
    diff_scores = []
    scores_a    = []
    scores_b    = []

    for _ in range(n_samples):
        idx = rng.choice(n, n, replace=True)
        try:
            score_a = metric_func(y_true[idx], proba_a[idx])
            score_b = metric_func(y_true[idx], proba_b[idx])
            scores_a.append(score_a)
            scores_b.append(score_b)
            diff_scores.append(score_b - score_a)
        except Exception:
            pass

    diff_scores = np.array(diff_scores)
    diff_mean   = float(np.mean(diff_scores)) if len(diff_scores) > 0 else 0.0
    diff_std    = float(np.std(diff_scores, ddof=1)) if len(diff_scores) > 1 else 0.0
    p_value     = float(np.mean(diff_scores <= 0)) if len(diff_scores) > 0 else 1.0  # one-sided: p(B <= A)

    # Paired effect size: Cohen's dz = mean_diff / std_diff
    dz_stats = compute_cohens_dz(diff_scores)

    return {
        "score_a":                float(metric_func(y_true, proba_a)),
        "score_b":                float(metric_func(y_true, proba_b)),
        "diff_mean":              diff_mean,
        "diff_std":               diff_std,
        "diff_ci_95_lower":       float(np.percentile(diff_scores, 2.5)) if len(diff_scores) > 0 else 0.0,
        "diff_ci_95_upper":       float(np.percentile(diff_scores, 97.5)) if len(diff_scores) > 0 else 0.0,
        "p_value_b_better":       p_value,
        "b_significantly_better": p_value < 0.05,
        "cohens_dz":              dz_stats["cohens_dz"],
        "effect_size_magnitude":  dz_stats["magnitude"],
        "effect_direction":       dz_stats["direction"],
        "sample_size":            n,
    }


# ============================================================
# Phase G: Paired Effect-Size & Non-Parametric Statistics
# ============================================================

def interpret_cohens_dz(dz: float) -> tuple[str, str]:
    """
    Interpret paired Cohen's dz according to standard thresholds (Cohen 1988).

    Thresholds:
      |dz| < 0.20: negligible
      0.20 <= |dz| < 0.50: small
      0.50 <= |dz| < 0.80: medium
      |dz| >= 0.80: large

    Returns:
        (direction, magnitude)
    """
    if np.isnan(dz):
        return "unknown", "unknown"
    if dz > 0:
        direction = "favors_b"
    elif dz < 0:
        direction = "favors_a"
    else:
        direction = "neutral"

    abs_dz = abs(dz)
    if abs_dz < 0.20:
        magnitude = "negligible"
    elif abs_dz < 0.50:
        magnitude = "small"
    elif abs_dz < 0.80:
        magnitude = "medium"
    else:
        magnitude = "large"

    return direction, magnitude


def compute_cohens_dz(differences: np.ndarray | list[float]) -> dict:
    """
    Compute Cohen's dz for paired observations: d = B - A.

    Cohen's dz is the standardized mean difference for paired / within-subject samples:
        dz = mean(d) / std(d, ddof=1)

    Handles zero variance, small samples (N < 2), and missing values safely.

    Returns:
        Dict with mean_diff, std_diff, cohens_dz, magnitude, direction, n_pairs.
    """
    diffs = np.asarray(differences, dtype=float)
    diffs = diffs[~np.isnan(diffs)]
    n = len(diffs)

    if n < 2:
        return {
            "mean_diff": float(diffs[0]) if n == 1 else 0.0,
            "std_diff":  0.0,
            "cohens_dz": 0.0,
            "magnitude": "negligible",
            "direction": "neutral",
            "n_pairs":   n,
        }

    mean_d = float(np.mean(diffs))
    std_d  = float(np.std(diffs, ddof=1))

    if np.isnan(std_d) or std_d < 1e-12 or np.isclose(std_d, 0.0, atol=1e-12):
        std_d = 0.0
        dz = 0.0
        direction = "favors_b" if mean_d > 0 else ("favors_a" if mean_d < 0 else "neutral")
        magnitude = "negligible" if mean_d == 0.0 else "constant_difference"
    else:
        dz = mean_d / std_d
        direction, magnitude = interpret_cohens_dz(dz)

    return {
        "mean_diff": round(mean_d, 6),
        "std_diff":  round(std_d, 6),
        "cohens_dz": round(float(dz), 4),
        "magnitude": magnitude,
        "direction": direction,
        "n_pairs":   n,
    }


def compute_paired_effect_size(
    scores_a:    np.ndarray | list[float],
    scores_b:    np.ndarray | list[float],
    ci_level:    float = 0.95,
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> dict:
    """
    Comprehensive paired evaluation for two models tested on identical streams/windows.

    Calculates:
      1. Mean paired difference (B - A)
      2. Parametric paired effect size: Cohen's dz
      3. Paired t-test statistic and p-value
      4. Non-parametric Wilcoxon signed-rank test and rank-biserial effect size (r = Z / sqrt(N))
      5. Percentile bootstrap 95% confidence interval for the paired difference

    Preserves paired experimental units during analysis and resampling.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)

    # Keep only valid paired observations
    valid_mask = (~np.isnan(a)) & (~np.isnan(b))
    a_valid = a[valid_mask]
    b_valid = b[valid_mask]
    n = len(a_valid)

    if n == 0:
        return {
            "mean_a": 0.0, "mean_b": 0.0, "mean_diff": 0.0, "std_diff": 0.0,
            "cohens_dz": 0.0, "magnitude": "negligible", "direction": "neutral",
            "ci_lower": 0.0, "ci_upper": 0.0, "ci_level": ci_level,
            "t_statistic": None, "t_pvalue": None,
            "wilcoxon_stat": None, "wilcoxon_pvalue": None,
            "rank_biserial_r": 0.0, "n_pairs": 0,
        }

    diffs  = b_valid - a_valid
    mean_a = float(np.mean(a_valid))
    mean_b = float(np.mean(b_valid))
    dz_res = compute_cohens_dz(diffs)

    # Paired t-test
    t_stat, t_pval = None, None
    if n >= 2 and dz_res["std_diff"] > 0:
        try:
            t_res = stats.ttest_rel(b_valid, a_valid)
            t_stat = float(t_res.statistic)
            t_pval = float(t_res.pvalue)
        except Exception:
            pass

    # Non-parametric Wilcoxon signed-rank test & rank-biserial correlation
    w_stat, w_pval, rb_r, rb_mag = None, None, 0.0, "negligible"
    if n >= 5 and np.any(diffs != 0):
        try:
            w_res = stats.wilcoxon(diffs, zero_method="pratt")
            w_stat = float(w_res.statistic)
            w_pval = float(w_res.pvalue)
            # Normal approximation for Z = Phi^{-1}(1 - p/2) * sign(mean_diff)
            if w_pval < 1.0 and w_pval > 0.0:
                z_score = float(stats.norm.ppf(1.0 - w_pval / 2.0)) * (1.0 if dz_res["mean_diff"] >= 0 else -1.0)
                rb_r = round(float(z_score / np.sqrt(n)), 4)
                abs_r = abs(rb_r)
                if abs_r < 0.10:   rb_mag = "negligible"
                elif abs_r < 0.30: rb_mag = "small"
                elif abs_r < 0.50: rb_mag = "medium"
                else:              rb_mag = "large"
        except Exception:
            pass

    # Paired bootstrap CI on the mean difference
    rng = np.random.RandomState(random_state)
    boot_diffs = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, n, replace=True)
        boot_diffs.append(float(np.mean(diffs[idx])))
    boot_diffs = np.array(boot_diffs)
    alpha = (1.0 - ci_level) / 2.0
    ci_lower = float(np.percentile(boot_diffs, alpha * 100))
    ci_upper = float(np.percentile(boot_diffs, (1.0 - alpha) * 100))

    return {
        "mean_a":                  round(mean_a, 4),
        "mean_b":                  round(mean_b, 4),
        "mean_diff":               round(dz_res["mean_diff"], 4),
        "std_diff":                round(dz_res["std_diff"], 4),
        "cohens_dz":               dz_res["cohens_dz"],
        "cohens_dz_magnitude":     dz_res["magnitude"],
        "direction":               dz_res["direction"],
        "ci_lower":                round(ci_lower, 4),
        "ci_upper":                round(ci_upper, 4),
        "ci_level":                ci_level,
        "t_statistic":             round(t_stat, 4) if t_stat is not None else None,
        "t_pvalue":                round(t_pval, 6) if t_pval is not None else None,
        "wilcoxon_stat":           round(w_stat, 4) if w_stat is not None else None,
        "wilcoxon_pvalue":         round(w_pval, 6) if w_pval is not None else None,
        "rank_biserial_r":         rb_r,
        "rank_biserial_magnitude": rb_mag,
        "n_pairs":                 n,
    }


def compute_rolling_paired_comparison(
    history_a: list[dict],
    history_b: list[dict],
    metric:    str = "pr_auc",
    ci_level:  float = 0.95,
) -> dict:
    """
    Compute paired effect size between two models over aligned rolling evaluation windows.

    Aligns histories by index, pairing window i of model A with window i of model B.
    """
    min_len = min(len(history_a), len(history_b))
    if min_len == 0:
        return compute_paired_effect_size([], [], ci_level=ci_level)

    scores_a = [float(history_a[i].get(metric, 0.0)) for i in range(min_len)]
    scores_b = [float(history_b[i].get(metric, 0.0)) for i in range(min_len)]

    result = compute_paired_effect_size(scores_a, scores_b, ci_level=ci_level)
    result["metric"] = metric
    return result


def compare_all_models_to_reference(
    comparison,
    reference_model: str = "adaptguard_ai",
    metrics:         Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Produce a structured model comparison table with paired effect sizes
    and confidence intervals comparing reference_model (B) to each baseline (A).
    """
    metrics = metrics or ["pr_auc", "recall", "precision", "fpr", "f1"]
    ref_result = comparison.results.get(reference_model)
    if not ref_result:
        log.warning(f"Reference model '{reference_model}' not found in comparison results.")
        return pd.DataFrame()

    rows = []
    for model_name, baseline_result in comparison.results.items():
        if model_name == reference_model:
            continue

        for m in metrics:
            val_a = baseline_result.final_metrics.get(m, 0.0)
            val_b = ref_result.final_metrics.get(m, 0.0)
            diff  = val_b - val_a

            # If rolling histories exist for both, compute paired window-level effect size
            hist_a = getattr(baseline_result, "rolling_history", [])
            hist_b = getattr(ref_result, "rolling_history", [])
            if hist_a and hist_b and len(hist_a) >= 5 and len(hist_b) >= 5:
                stat_res = compute_rolling_paired_comparison(hist_a, hist_b, metric=m)
                dz   = stat_res["cohens_dz"]
                mag  = stat_res["cohens_dz_magnitude"]
                dirn = stat_res["direction"]
                ci_l = stat_res["ci_lower"]
                ci_u = stat_res["ci_upper"]
                p_val = stat_res["wilcoxon_pvalue"] or stat_res["t_pvalue"]
            else:
                dz   = 0.0
                mag  = "insufficient_windows"
                dirn = "favors_ref" if diff > 0 else ("favors_base" if diff < 0 else "neutral")
                ci_l = diff
                ci_u = diff
                p_val = None

            rows.append({
                "Reference":       reference_model,
                "Baseline":        model_name,
                "Metric":          m,
                "Baseline_Value":  round(val_a, 4),
                "Reference_Value": round(val_b, 4),
                "Difference":      round(diff, 4),
                "95%_CI_Lower":    ci_l,
                "95%_CI_Upper":    ci_u,
                "Cohen_dz":        dz,
                "Magnitude":       mag,
                "Direction":       dirn,
                "p_value":         p_val,
            })

    return pd.DataFrame(rows)


def summarize_metric_over_windows(
    window_scores: list[float],
    ci_level:      float = 0.95,
) -> dict:
    """
    Summarize a metric measured across multiple time windows.

    Args:
        window_scores: List of metric values (e.g., PR-AUC per rolling window).
        ci_level:      Confidence level for percentile CI.

    Returns:
        Dict with mean, std, min, max, percentile CIs.
    """
    arr = np.array(window_scores)
    alpha = (1 - ci_level) / 2

    return {
        "mean":        float(np.mean(arr)),
        "std":         float(np.std(arr)),
        "min":         float(np.min(arr)),
        "max":         float(np.max(arr)),
        "median":      float(np.median(arr)),
        "lower_ci":    float(np.percentile(arr, alpha * 100)),
        "upper_ci":    float(np.percentile(arr, (1 - alpha) * 100)),
        "n_windows":   len(arr),
        "ci_level":    ci_level,
    }


def format_results_table(
    results: dict[str, dict],
    metrics: list[str] = None,
) -> pd.DataFrame:
    """
    Format experiment results as a comparison table.

    Args:
        results: Dict mapping model_name → metrics_dict.
        metrics: List of metric keys to include.

    Returns:
        DataFrame with models as rows and metrics as columns.
    """
    if metrics is None:
        metrics = ["pr_auc", "recall", "precision", "f1", "fpr", "n_transactions"]

    rows = []
    for model_name, m in results.items():
        row = {"model": model_name}
        for metric in metrics:
            row[metric] = m.get(metric, "TBD")
        rows.append(row)

    return pd.DataFrame(rows).set_index("model")


def aggregate_rolling_prauc(
    rolling_histories: dict[str, list[dict]],
) -> pd.DataFrame:
    """
    Aggregate rolling PR-AUC histories for multiple models into one DataFrame.
    Useful for plotting performance-over-time comparisons.

    Args:
        rolling_histories: Dict mapping model_name → list of rolling metric dicts.

    Returns:
        Long-format DataFrame with columns: model, n_total, pr_auc.
    """
    rows = []
    for model_name, history in rolling_histories.items():
        for entry in history:
            rows.append({
                "model":   model_name,
                "n_total": entry.get("n_total", 0),
                "pr_auc":  entry.get("pr_auc", 0.0),
                "recall":  entry.get("recall", 0.0),
                "fpr":     entry.get("fpr", 0.0),
            })
    return pd.DataFrame(rows)
