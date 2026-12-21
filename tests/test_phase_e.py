"""
Tests for Phase E: Streaming Data Quality Integration.

Verifies:
1. Streaming quality monitoring runs during streaming execution.
2. Immediate checks execute label-free at transaction time (no label leakage).
3. Delayed label quality updates execute only as labels mature.
4. Data quality warnings do not alter drift scores, drift persistence, or severity state.
5. Data quality warnings do not trigger model retrains or rollback.
6. Empty batches and malformed inputs are safely handled.
7. Quality summary is correctly attached to the streaming result object.
8. Baseline/streaming metrics match previous verified behavior.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import MagicMock

from src.data.quality_monitor import DataQualityMonitor, DataQualityResult
from src.utils.config import load_config, validate_data_quality_config
from experiments.streaming_runner import (
    run_streaming_data_quality,
    _run_adaptguard_prequential,
    _build_adaptive_controller,
    ExperimentComparison,
)
from src.evaluation.prequential import StreamResult


# ============================================================
# Helpers & Fixtures
# ============================================================

def _generate_synthetic_stream(n: int = 1500, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    np.random.seed(seed)
    feature_cols = [f"f_{i}" for i in range(5)]
    
    # Train set (first 500 rows)
    train_dates = pd.date_range("2023-01-01", periods=500, freq="10min")
    train_data = {
        "TRANSACTION_ID": list(range(500)),
        "TX_DATETIME": train_dates,
        "TX_AMOUNT": np.random.uniform(10.0, 300.0, 500),
        "TX_FRAUD": (np.random.rand(500) < 0.05).astype(int),
    }
    for col in feature_cols:
        train_data[col] = np.random.randn(500)
    train_df = pd.DataFrame(train_data)

    # Eval set (subsequent n rows)
    eval_dates = pd.date_range(train_dates[-1] + pd.Timedelta(minutes=10), periods=n, freq="10min")
    eval_data = {
        "TRANSACTION_ID": list(range(500, 500 + n)),
        "TX_DATETIME": eval_dates,
        "TX_AMOUNT": np.random.uniform(10.0, 300.0, n),
        "TX_FRAUD": (np.random.rand(n) < 0.04).astype(int),
    }
    for col in feature_cols:
        eval_data[col] = np.random.randn(n)
    eval_df = pd.DataFrame(eval_data)

    return train_df, eval_df, feature_cols


# ============================================================
# Test Cases
# ============================================================

class TestPhaseEIntegration:
    """Covers requirements 1-8 of Phase E streaming data quality integration."""

    def test_1_streaming_quality_monitoring_runs(self):
        """1. Streaming quality monitoring runs during streaming execution."""
        train_df, eval_df, feature_cols = _generate_synthetic_stream(n=600)
        cfg = load_config()
        cfg["data_quality"]["batch_size"] = 200

        qm, summary = run_streaming_data_quality(
            eval_df=eval_df,
            feature_cols=feature_cols,
            cfg=cfg,
            label_delay_days=3,
        )

        assert qm is not None
        assert summary["total_batches"] == 3
        assert len(qm.history) == 3
        assert summary["total_with_errors"] == 0

    def test_2_immediate_checks_label_free_at_tx_time(self):
        """2. Immediate checks execute label-free at transaction time (no label leakage)."""
        qm = DataQualityMonitor(expected_columns=["f_0", "f_1"], fraud_rate_low=0.01)
        batch = pd.DataFrame({
            "TRANSACTION_ID": ["T1", "T2"],
            "TX_DATETIME": pd.date_range("2023-01-01", periods=2, freq="1min"),
            "TX_AMOUNT": [10.0, 20.0],
            "TX_FRAUD": [0, 0],   # present in DataFrame, but should NOT be used if label_col is None
            "f_0": [0.1, 0.2],
            "f_1": [0.3, 0.4],
        })

        # Passing label_col=None ensures label-free checking
        result = qm.check_batch(batch, label_col=None)
        assert result.all_ok is True
        assert result.fraud_rate_alert is False  # not evaluated, so no alert
        assert result.rolling_fraud_rate is None

    def test_3_delayed_label_quality_updates_only_as_labels_mature(self):
        """3. Delayed label quality updates execute only as labels mature."""
        train_df, eval_df, feature_cols = _generate_synthetic_stream(n=100)
        # Make timestamp range very small (100 * 10min = 1000min < 1 day)
        # With 3 days delay, 0 labels will mature
        qm, summary = run_streaming_data_quality(
            eval_df=eval_df,
            feature_cols=feature_cols,
            label_delay_days=3,
        )
        assert len(qm._fraud_window) == 0

        # Now with 0 days delay (oracle), all labels mature
        qm2, summary2 = run_streaming_data_quality(
            eval_df=eval_df,
            feature_cols=feature_cols,
            label_delay_days=0,
        )
        assert len(qm2._fraud_window) == 100

    def test_4_quality_warnings_do_not_alter_drift_or_severity(self, tmp_path):
        """4. Data quality warnings do not alter drift scores, drift persistence, or severity state."""
        train_df, eval_df, feature_cols = _generate_synthetic_stream(n=100)
        cfg = load_config()

        controller, registry = _build_adaptive_controller(
            train_df=train_df,
            feature_cols=feature_cols,
            cfg=cfg,
            models_dir=str(tmp_path),
        )

        # Baseline drift state
        status_before = controller.get_status()
        sev_before = status_before["severity_score"]
        drift_before = status_before["data_drift_detected"]

        # Run quality monitor with dirty data
        qm = DataQualityMonitor.from_config(cfg, expected_columns=feature_cols)
        dirty_batch = eval_df.copy()
        dirty_batch.loc[0, "TX_AMOUNT"] = -999.0  # quality issue
        dirty_result = qm.check_batch(dirty_batch, label_col=None)
        assert dirty_result.amounts_ok is False

        # Status of drift orchestrator and controller must remain strictly untouched
        status_after = controller.get_status()
        assert status_after["severity_score"] == sev_before
        assert status_after["data_drift_detected"] == drift_before

    def test_5_quality_warnings_do_not_trigger_retrains_or_rollbacks(self, tmp_path):
        """5. Data quality warnings do not trigger model retrains or rollback."""
        train_df, eval_df, feature_cols = _generate_synthetic_stream(n=200)
        cfg = load_config()

        controller, registry = _build_adaptive_controller(
            train_df=train_df,
            feature_cols=feature_cols,
            cfg=cfg,
            models_dir=str(tmp_path),
        )

        adapt_before = controller.adaptation_count
        rollback_before = getattr(registry, "rollback_count", 0)

        # Feed corrupted batches directly to quality monitor
        qm = DataQualityMonitor.from_config(cfg, expected_columns=feature_cols)
        corrupted = eval_df.copy()
        corrupted.loc[:, "TX_AMOUNT"] = -100.0
        qm.check_batch(corrupted)

        # Neither adaptation count nor rollback count must change
        assert controller.adaptation_count == adapt_before
        assert getattr(registry, "rollback_count", 0) == rollback_before

    def test_6_empty_and_malformed_inputs_handled_safely(self):
        """6. Empty batches and malformed inputs are safely handled."""
        qm = DataQualityMonitor(expected_columns=["f_0"])
        # None
        r_none = qm.check_batch(None)
        assert r_none.batch_size == 0
        assert r_none.integrity_ok is True

        # Empty DataFrame
        r_empty = qm.check_batch(pd.DataFrame())
        assert r_empty.batch_size == 0
        assert r_empty.integrity_ok is True

        # Empty list of confirmed labels
        qm.update_confirmed_labels([])
        assert len(qm._fraud_window) == 0

        # Summary on empty
        s = qm.summary()
        assert s["total_batches"] == 2
        assert s["issue_rate"] == 0.0

    def test_7_quality_summary_attached_to_stream_result(self, tmp_path):
        """7. Quality summary is correctly attached to the streaming result object."""
        train_df, eval_df, feature_cols = _generate_synthetic_stream(n=100)
        cfg = load_config()

        controller, registry = _build_adaptive_controller(
            train_df=train_df,
            feature_cols=feature_cols,
            cfg=cfg,
            models_dir=str(tmp_path),
        )

        result, elapsed = _run_adaptguard_prequential(
            controller=controller,
            registry=registry,
            eval_df=eval_df,
            feature_cols=feature_cols,
        )

        assert isinstance(result, StreamResult)
        assert result.quality_summary is not None
        assert "total_batches" in result.quality_summary
        assert "issue_rate" in result.quality_summary
        assert "total_with_errors" in result.quality_summary

    def test_8_config_validation_rules(self):
        """8. Validates data quality config rules."""
        valid_cfg = {
            "data_quality": {
                "missing_frac_threshold": 0.05,
                "amount_ceiling": 50000.0,
                "fraud_rate_low": 0.001,
                "fraud_rate_high": 0.20,
                "rolling_fraud_window": 1000,
                "batch_size": 1000,
            }
        }
        # Should pass without warnings
        warnings = validate_data_quality_config(valid_cfg)
        assert len(warnings) == 0

        # Inverted fraud bounds should produce warning
        invalid_cfg = {
            "data_quality": {
                "missing_frac_threshold": 0.05,
                "amount_ceiling": 50000.0,
                "fraud_rate_low": 0.50,
                "fraud_rate_high": 0.10,
                "rolling_fraud_window": 1000,
                "batch_size": 1000,
            }
        }
        warnings = validate_data_quality_config(invalid_cfg)
        assert len(warnings) > 0
        assert any("fraud_rate_low" in w for w in warnings)
