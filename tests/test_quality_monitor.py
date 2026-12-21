"""
Unit tests — src/data/quality_monitor.py
Tests DataQualityMonitor for all 6 check dimensions.
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.data.quality_monitor import DataQualityMonitor, DataQualityResult


# ============================================================
# Helpers
# ============================================================

def _make_clean_batch(n: int = 100, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    return pd.DataFrame({
        "TRANSACTION_ID": [f"T{i}" for i in range(n)],
        "TX_DATETIME":    pd.date_range("2023-01-01", periods=n, freq="1min"),
        "TX_AMOUNT":      np.random.uniform(5.0, 500.0, n),
        "TX_FRAUD":       np.zeros(n, dtype=int),
        "feature_a":      np.random.rand(n),
        "feature_b":      np.random.rand(n),
    })


def _make_qm(expected_cols=None) -> DataQualityMonitor:
    return DataQualityMonitor(
        expected_columns    = expected_cols or ["feature_a", "feature_b"],
        missing_frac_threshold = 0.05,
        amount_col          = "TX_AMOUNT",
        amount_ceiling      = 50000.0,
        timestamp_col       = "TX_DATETIME",
        id_col              = "TRANSACTION_ID",
        fraud_col           = "TX_FRAUD",
        fraud_rate_low      = 0.001,
        fraud_rate_high     = 0.20,
        rolling_fraud_window = 500,
    )


# ============================================================
# DataQualityResult Tests
# ============================================================

class TestDataQualityResult:
    def test_all_ok_true_for_clean(self):
        result = DataQualityResult(timestamp="t", batch_size=100)
        assert result.all_ok is True

    def test_all_ok_false_when_schema_fails(self):
        result = DataQualityResult(
            timestamp="t", batch_size=100,
            schema_ok=False, missing_columns=["feature_x"]
        )
        assert result.all_ok is False

    def test_failed_checks_lists_failures(self):
        result = DataQualityResult(
            timestamp="t", batch_size=100,
            schema_ok=False, duplicates_ok=False,
        )
        failed = result.failed_checks
        assert "schema" in failed
        assert "duplicates" in failed

    def test_to_dict_has_all_ok(self):
        result = DataQualityResult(timestamp="t", batch_size=100)
        d = result.to_dict()
        assert "all_ok" in d
        assert "failed_checks" in d

    def test_to_json_valid(self):
        import json
        result = DataQualityResult(timestamp="t", batch_size=50)
        s = result.to_json()
        parsed = json.loads(s)
        assert "batch_size" in parsed


# ============================================================
# DataQualityMonitor — Clean Batch
# ============================================================

class TestCleanBatch:
    def test_clean_batch_all_ok(self):
        qm     = _make_qm()
        batch  = _make_clean_batch(n=100)
        result = qm.check_batch(batch)
        assert result.all_ok is True

    def test_result_appended_to_history(self):
        qm = _make_qm()
        batch = _make_clean_batch()
        qm.check_batch(batch)
        assert len(qm.history) == 1

    def test_batch_size_recorded(self):
        qm    = _make_qm()
        batch = _make_clean_batch(n=77)
        result = qm.check_batch(batch)
        assert result.batch_size == 77


# ============================================================
# Schema Check
# ============================================================

class TestSchemaCheck:
    def test_schema_ok_when_all_columns_present(self):
        qm    = _make_qm(expected_cols=["feature_a", "feature_b"])
        batch = _make_clean_batch()
        result = qm.check_batch(batch)
        assert result.schema_ok is True

    def test_schema_fails_when_column_missing(self):
        qm    = DataQualityMonitor(expected_columns=["feature_a", "feature_MISSING"])
        batch = _make_clean_batch()  # does not have feature_MISSING
        result = qm.check_batch(batch)
        assert result.schema_ok is False
        assert "feature_MISSING" in result.missing_columns

    def test_schema_ok_when_no_expected_columns(self):
        qm    = DataQualityMonitor(expected_columns=[])
        batch = _make_clean_batch()
        result = qm.check_batch(batch)
        assert result.schema_ok is True

    
# ============================================================
# Missing Values Check
# ============================================================

class TestMissingValuesCheck:
    def test_missing_ok_when_clean(self):
        qm    = _make_qm()
        batch = _make_clean_batch()
        result = qm.check_batch(batch)
        assert result.missing_ok is True

    def test_missing_fails_when_too_many_nulls(self):
        qm    = _make_qm()
        batch = _make_clean_batch()
        # Set 50% of feature_a to NaN — above the 5% threshold
        batch.loc[:49, "feature_a"] = np.nan
        result = qm.check_batch(batch)
        assert result.missing_ok is False
        assert "feature_a" in result.high_missing_features
        assert result.high_missing_features["feature_a"] == pytest.approx(0.50)

    def test_missing_ok_below_threshold(self):
        qm    = DataQualityMonitor(missing_frac_threshold=0.10)
        batch = _make_clean_batch(n=100)
        # Set 3% to NaN — below the 10% threshold
        batch.loc[:2, "feature_b"] = np.nan
        result = qm.check_batch(batch)
        assert result.missing_ok is True


# ============================================================
# Duplicate Check
# ============================================================

class TestDuplicateCheck:
    def test_no_duplicates_ok(self):
        qm    = _make_qm()
        batch = _make_clean_batch()
        result = qm.check_batch(batch)
        assert result.duplicates_ok is True
        assert result.duplicate_count == 0

    def test_duplicates_detected(self):
        qm    = _make_qm()
        batch = _make_clean_batch()
        # Force a duplicate transaction ID
        batch.loc[5, "TRANSACTION_ID"] = batch.loc[0, "TRANSACTION_ID"]
        result = qm.check_batch(batch)
        assert result.duplicates_ok is False
        assert result.duplicate_count >= 1


# ============================================================
# Amount Range Check
# ============================================================

class TestAmountCheck:
    def test_amounts_ok_when_positive(self):
        qm    = _make_qm()
        batch = _make_clean_batch()
        result = qm.check_batch(batch)
        assert result.amounts_ok is True

    def test_negative_amounts_flagged(self):
        qm    = _make_qm()
        batch = _make_clean_batch()
        batch.loc[0, "TX_AMOUNT"] = -10.0
        result = qm.check_batch(batch)
        assert result.amounts_ok is False
        assert result.negative_amounts == 1

    def test_extreme_amounts_flagged(self):
        qm    = DataQualityMonitor(amount_col="TX_AMOUNT", amount_ceiling=1000.0)
        batch = _make_clean_batch()
        batch.loc[1, "TX_AMOUNT"] = 99999.0
        result = qm.check_batch(batch)
        assert result.amounts_ok is False
        assert result.extreme_amounts == 1


# ============================================================
# Timestamp Order Check
# ============================================================

class TestTimestampCheck:
    def test_ordered_timestamps_ok(self):
        qm    = _make_qm()
        batch = _make_clean_batch()
        result = qm.check_batch(batch)
        assert result.timestamps_ok is True

    def test_out_of_order_timestamps_flagged(self):
        qm    = _make_qm()
        batch = _make_clean_batch()
        # Swap two timestamps so row 5 is earlier than row 4
        t4, t5 = batch.loc[4, "TX_DATETIME"], batch.loc[5, "TX_DATETIME"]
        batch.loc[4, "TX_DATETIME"] = t5
        batch.loc[5, "TX_DATETIME"] = t4
        result = qm.check_batch(batch)
        assert result.timestamps_ok is False
        assert result.out_of_order_count >= 1


# ============================================================
# Fraud Rate Check
# ============================================================

class TestFraudRateCheck:
    def test_normal_fraud_rate_ok(self):
        qm    = _make_qm()
        batch = _make_clean_batch(n=500)
        # 5% fraud rate — within bounds
        batch.loc[:24, "TX_FRAUD"] = 1
        result = qm.check_batch(batch, label_col="TX_FRAUD")
        assert result.fraud_rate_ok is True
        assert result.rolling_fraud_rate == pytest.approx(0.05)

    def test_zero_fraud_rate_alert(self):
        qm    = DataQualityMonitor(fraud_rate_low=0.01, fraud_col="TX_FRAUD")
        batch = _make_clean_batch(n=200)  # all TX_FRAUD = 0 → 0% fraud
        result = qm.check_batch(batch, label_col="TX_FRAUD")
        assert result.fraud_rate_alert is True

    def test_high_fraud_rate_alert(self):
        qm    = DataQualityMonitor(fraud_rate_high=0.10, fraud_col="TX_FRAUD")
        batch = _make_clean_batch(n=100)
        batch["TX_FRAUD"] = 1  # 100% fraud
        result = qm.check_batch(batch, label_col="TX_FRAUD")
        assert result.fraud_rate_alert is True


# ============================================================
# Summary
# ============================================================

class TestSummary:
    def test_summary_empty(self):
        qm = _make_qm()
        s  = qm.summary()
        assert s["total_batches"] == 0

    def test_summary_after_checks(self):
        qm    = _make_qm()
        clean = _make_clean_batch()
        dirty = _make_clean_batch()
        dirty.loc[0, "TX_AMOUNT"] = -1.0    # triggers amount check failure
        qm.check_batch(clean)
        qm.check_batch(dirty)
        s = qm.summary()
        assert s["total_batches"]     == 2
        assert s["total_with_issues"] == 1
        assert s["issue_rate"]        == pytest.approx(0.5)

    def test_recent_results_returns_list(self):
        qm = _make_qm()
        for _ in range(5):
            qm.check_batch(_make_clean_batch())
        results = qm.recent_results(n=3)
        assert len(results) == 3


# ============================================================
# from_config
# ============================================================

class TestDataQualityMonitorFromConfig:
    def test_from_config_loads_threshold(self):
        cfg = {"data_quality": {"missing_frac_threshold": 0.10, "amount_ceiling": 10000.0}}
        qm  = DataQualityMonitor.from_config(cfg)
        assert qm.missing_frac_threshold == pytest.approx(0.10)
        assert qm.amount_ceiling         == pytest.approx(10000.0)

    def test_from_config_empty_uses_defaults(self):
        qm = DataQualityMonitor.from_config({})
        assert qm.missing_frac_threshold == pytest.approx(0.05)
        assert qm.fraud_rate_high        == pytest.approx(0.20)


# ============================================================
# Phase E Specific Coverage
# ============================================================

class TestPhaseEQualityCoverage:
    def test_normal_in_envelope_batch(self):
        qm = _make_qm()
        batch = _make_clean_batch(n=200)
        batch.loc[:9, "TX_FRAUD"] = 1  # 5% fraud
        result = qm.check_batch(batch, label_col="TX_FRAUD")
        assert result.integrity_ok is True
        assert result.fraud_rate_ok is True
        assert result.all_ok is True
        assert len(result.errors) == 0
        assert len(result.warnings) == 0

    def test_zero_fraud_batch_label_free(self):
        qm = _make_qm()
        batch = _make_clean_batch(n=100)
        # In label-free mode (streaming inference arrival), 0 fraud doesn't trigger distribution warning
        result = qm.check_batch(batch, label_col=None)
        assert result.integrity_ok is True
        assert result.all_ok is True
        assert result.fraud_rate_alert is False

    def test_below_envelope_warning(self):
        qm = DataQualityMonitor(fraud_rate_low=0.01, fraud_col="TX_FRAUD")
        batch = _make_clean_batch(n=200)
        # All 0 fraud with labeled evaluation triggers a warning, NOT integrity failure
        result = qm.check_batch(batch, label_col="TX_FRAUD")
        assert result.integrity_ok is True
        assert result.fraud_rate_alert is True
        assert result.has_warnings is True
        assert "fraud_rate" in result.warnings
        assert result.all_ok is False

    def test_invalid_labels_integrity_failure(self):
        qm = _make_qm()
        batch = _make_clean_batch(n=100)
        batch.loc[0, "TX_FRAUD"] = 5  # non-binary label
        result = qm.check_batch(batch, label_col="TX_FRAUD")
        assert result.labels_valid is False
        assert result.integrity_ok is False
        assert result.has_errors is True
        assert "invalid_labels" in result.errors

    def test_missing_required_fields(self):
        qm = _make_qm(expected_cols=["feature_a", "feature_b", "REQUIRED_COL"])
        batch = _make_clean_batch(n=100)
        result = qm.check_batch(batch)
        assert result.schema_ok is False
        assert result.integrity_ok is False
        assert "REQUIRED_COL" in result.missing_columns
        assert "schema" in result.errors

    def test_warnings_and_errors_coexist(self):
        qm = DataQualityMonitor(
            expected_columns=["feature_a", "feature_b"],
            fraud_rate_low=0.01,
            fraud_col="TX_FRAUD",
        )
        batch = _make_clean_batch(n=100)
        batch.loc[0, "TX_AMOUNT"] = -50.0  # integrity error: negative amount
        # 0 fraud -> distribution warning
        result = qm.check_batch(batch, label_col="TX_FRAUD")
        assert result.has_errors is True
        assert result.has_warnings is True
        assert result.integrity_ok is False
        assert "amounts" in result.errors
        assert "fraud_rate" in result.warnings

        s = qm.summary()
        assert s["total_batches"] == 1
        assert s["total_with_errors"] == 1
        assert s["total_with_warnings"] == 1
        assert s["error_rate"] == 1.0
        assert s["warning_rate"] == 1.0

    def test_empty_and_malformed_batch_handling(self):
        qm = _make_qm()
        # Empty batch
        empty_res = qm.check_batch(pd.DataFrame())
        assert empty_res.batch_size == 0
        assert empty_res.integrity_ok is True

        # Non-DataFrame / malformed
        malformed_res = qm.check_batch(None)
        assert malformed_res.batch_size == 0
        assert malformed_res.integrity_ok is True

