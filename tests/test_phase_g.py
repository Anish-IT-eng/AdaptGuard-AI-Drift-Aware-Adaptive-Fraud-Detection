"""
Tests for Phase G: Statistical Evaluation & Effect-Size Analysis.

Verifies:
1. Cohen's dz calculation and interpretation (negligible, small, medium, large).
2. Directional identification (favors_b, favors_a, neutral).
3. Zero-variance and constant difference handling.
4. Missing observation (NaN) handling while preserving pairing.
5. Small sample sizes (N=0, 1, 2, 5).
6. Non-parametric paired effect size (Wilcoxon rank-biserial r).
7. Bootstrap confidence intervals on paired differences.
8. Enhanced compare_models preserves backwards compatibility and includes effect size.
9. Rolling window paired comparison over StreamResult histories.
10. Model comparison table with reference model (compare_all_models_to_reference).
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parents[1]))

from src.evaluation.statistical import (
    compute_cohens_dz,
    interpret_cohens_dz,
    compute_paired_effect_size,
    compare_models,
    compute_rolling_paired_comparison,
    compare_all_models_to_reference,
    bootstrap_ci,
)
from src.evaluation.prequential import StreamResult
from experiments.streaming_runner import ExperimentComparison


class TestCohenDzAndInterpretations:
    def test_interpret_cohens_dz_thresholds(self):
        """Verifies standard Cohen's dz magnitude cutoffs."""
        # Negligible: < 0.20
        d, mag = interpret_cohens_dz(0.10)
        assert d == "favors_b"
        assert mag == "negligible"

        # Small: 0.20 to < 0.50
        d, mag = interpret_cohens_dz(0.35)
        assert d == "favors_b"
        assert mag == "small"

        # Medium: 0.50 to < 0.80
        d, mag = interpret_cohens_dz(-0.65)
        assert d == "favors_a"
        assert mag == "medium"

        # Large: >= 0.80
        d, mag = interpret_cohens_dz(1.20)
        assert d == "favors_b"
        assert mag == "large"

        # Neutral: 0.0
        d, mag = interpret_cohens_dz(0.0)
        assert d == "neutral"
        assert mag == "negligible"

    def test_compute_cohens_dz_paired_differences(self):
        """Calculates dz = mean(diff) / std(diff, ddof=1)."""
        # Known diffs: mean = 0.5, std = 0.5 -> dz = 1.0 (large)
        diffs = np.array([0.0, 0.5, 1.0])
        res = compute_cohens_dz(diffs)
        assert res["mean_diff"] == pytest.approx(0.5)
        assert res["std_diff"] == pytest.approx(0.5)
        assert res["cohens_dz"] == pytest.approx(1.0)
        assert res["magnitude"] == "large"
        assert res["direction"] == "favors_b"
        assert res["n_pairs"] == 3

    def test_zero_variance_handled_safely(self):
        """Zero variance in paired differences returns dz=0.0 without divide-by-zero."""
        # Zero difference: neutral
        diffs_zero = np.array([0.0, 0.0, 0.0, 0.0])
        res_zero = compute_cohens_dz(diffs_zero)
        assert res_zero["std_diff"] == 0.0
        assert res_zero["cohens_dz"] == 0.0
        assert res_zero["magnitude"] == "negligible"
        assert res_zero["direction"] == "neutral"

        # Constant non-zero difference: favors_b
        diffs_const = np.array([0.05, 0.05, 0.05])
        res_const = compute_cohens_dz(diffs_const)
        assert res_const["std_diff"] == 0.0
        assert res_const["direction"] == "favors_b"
        assert res_const["magnitude"] == "constant_difference"

    def test_missing_and_small_sample_handling(self):
        """Handles empty array, single element, and NaNs safely."""
        # Empty
        res_empty = compute_cohens_dz([])
        assert res_empty["n_pairs"] == 0
        assert res_empty["cohens_dz"] == 0.0

        # Single element
        res_single = compute_cohens_dz([0.15])
        assert res_single["n_pairs"] == 1
        assert res_single["cohens_dz"] == 0.0

        # NaNs dropped
        res_nan = compute_cohens_dz([0.1, np.nan, 0.3, 0.2])
        assert res_nan["n_pairs"] == 3
        assert res_nan["mean_diff"] == pytest.approx(0.2)


class TestPairedEffectSizeComprehensive:
    def test_paired_effect_size_with_wilcoxon_and_bootstrap(self):
        """Calculates paired t, Wilcoxon, bootstrap CI, and Cohen's dz."""
        np.random.seed(42)
        n = 50
        scores_a = np.random.normal(0.75, 0.05, n)
        # Model B is systematically higher
        scores_b = scores_a + np.random.normal(0.03, 0.02, n)

        res = compute_paired_effect_size(scores_a, scores_b, ci_level=0.95, n_bootstrap=500)
        assert res["n_pairs"] == 50
        assert res["mean_b"] > res["mean_a"]
        assert res["mean_diff"] == pytest.approx(0.03, abs=0.01)
        assert res["direction"] == "favors_b"
        assert res["cohens_dz"] > 0.8  # Strong paired effect
        assert res["cohens_dz_magnitude"] == "large"
        assert res["ci_lower"] > 0.0  # CI does not include zero
        assert res["ci_upper"] > res["ci_lower"]
        assert res["t_pvalue"] is not None and res["t_pvalue"] < 0.05
        assert res["wilcoxon_pvalue"] is not None and res["wilcoxon_pvalue"] < 0.05
        assert res["rank_biserial_r"] > 0.5

    def test_paired_effect_size_preserves_pairing_with_nans(self):
        """NaN in either model drops that paired unit without misaligning others."""
        scores_a = [0.80, np.nan, 0.85, 0.90]
        scores_b = [0.82, 0.86,   np.nan, 0.94]
        res = compute_paired_effect_size(scores_a, scores_b)
        assert res["n_pairs"] == 2
        # Only pairs (0.80, 0.82) and (0.90, 0.94) are used
        assert res["mean_diff"] == pytest.approx(0.03)


class TestCompareModelsEnhanced:
    def test_compare_models_backwards_compatibility(self):
        """compare_models retains original keys and adds effect size."""
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 0, 1, 1])
        proba_a = np.array([0.1, 0.4, 0.2, 0.5, 0.3, 0.6, 0.1, 0.2, 0.5, 0.7])
        proba_b = np.array([0.05, 0.8, 0.1, 0.9, 0.1, 0.9, 0.05, 0.1, 0.8, 0.9])

        def dummy_metric(yt, yp):
            return float(np.mean((yp >= 0.5) == yt))

        res = compare_models(y_true, proba_a, proba_b, dummy_metric, n_samples=50)
        # Original keys
        assert "score_a" in res
        assert "score_b" in res
        assert "diff_mean" in res
        assert "diff_std" in res
        assert "diff_ci_95_lower" in res
        assert "diff_ci_95_upper" in res
        assert "p_value_b_better" in res
        assert "b_significantly_better" in res

        # New Phase G keys
        assert "cohens_dz" in res
        assert "effect_size_magnitude" in res
        assert "effect_direction" in res
        assert res["sample_size"] == 10


class TestRollingPairedAndBenchmarkComparison:
    def test_rolling_paired_comparison(self):
        """Pairs rolling history records by window index."""
        hist_a = [{"pr_auc": 0.80 + i * 0.005} for i in range(10)]
        hist_b = [{"pr_auc": 0.83 + i * 0.005 + (0.002 if i % 2 == 0 else -0.002)} for i in range(10)]

        res = compute_rolling_paired_comparison(hist_a, hist_b, metric="pr_auc")
        assert res["n_pairs"] == 10
        assert res["mean_diff"] == pytest.approx(0.03, abs=0.005)
        assert res["direction"] == "favors_b"
        assert res["cohens_dz_magnitude"] in ("medium", "large")

    def test_compare_all_models_to_reference(self):
        """Generates comparison DataFrame comparing reference to all baselines."""
        comp = ExperimentComparison(
            experiment_name="test_benchmark",
            drift_scenario="abrupt",
            label_delay_days=3,
        )
        # Static baseline
        comp.results["static_xgboost"] = StreamResult(
            model_name="static_xgboost", n_transactions=1000, n_fraud_detected=20,
            n_fraud_total=25, adaptation_events=0, rejection_count=0, rollback_count=0,
            final_metrics={"pr_auc": 0.650, "recall": 0.60, "precision": 0.70, "fpr": 0.005, "f1": 0.64},
            rolling_history=[{"pr_auc": 0.650} for _ in range(10)],
        )
        # AdaptGuard AI
        comp.results["adaptguard_ai"] = StreamResult(
            model_name="adaptguard_ai", n_transactions=1000, n_fraud_detected=23,
            n_fraud_total=25, adaptation_events=1, rejection_count=0, rollback_count=0,
            final_metrics={"pr_auc": 0.820, "recall": 0.80, "precision": 0.85, "fpr": 0.002, "f1": 0.82},
            rolling_history=[{"pr_auc": 0.820} for _ in range(10)],
        )

        df = compare_all_models_to_reference(comp, reference_model="adaptguard_ai")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 5  # pr_auc, recall, precision, fpr, f1
        assert "Baseline" in df.columns
        assert "Reference" in df.columns
        assert "Cohen_dz" in df.columns
        assert "Difference" in df.columns

        row_prauc = df[df["Metric"] == "pr_auc"].iloc[0]
        assert row_prauc["Difference"] == pytest.approx(0.170, abs=0.001)
        assert row_prauc["Reference_Value"] == 0.820
        assert row_prauc["Baseline_Value"] == 0.650
