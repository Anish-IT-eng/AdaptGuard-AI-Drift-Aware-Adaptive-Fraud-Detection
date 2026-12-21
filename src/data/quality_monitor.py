"""
AdaptGuard AI — Data Quality Monitor
Tracks stream data quality as a SEPARATE reporting path from drift detection.

IMPORTANT ARCHITECTURAL DISTINCTION:
    DataQualityMonitor output MUST NOT feed into DriftFusion.
    Data quality issues (missing values, schema violations, duplicates)
    are operational problems — not statistical drift signals.
    They get logged separately and surfaced in the API/dashboard.

    Fusing quality signals with drift signals would contaminate the
    drift detection channel with spurious alarms from data pipeline issues.

MONITORED QUALITY DIMENSIONS:
    1. Schema:          Expected columns present and typed correctly
    2. Missing values:  Fraction of nulls per feature above threshold
    3. Duplicate IDs:   Duplicate transaction IDs in a window
    4. Amount range:    Transaction amounts below 0 or above plausible ceiling
    5. Timestamp order: Transactions arriving out of chronological order
    6. Label validity:  Labels must be binary {0, 1} and non-null (when checked)
    7. Fraud rate:      Rolling fraud rate outside expected envelope (when checked)

LABEL AVAILABILITY & STREAMING REALISM:
    In online streaming fraud detection, incoming transaction batches arrive
    WITHOUT confirmed labels (labels mature with a 1–7 day delay).
    Therefore:
    - check_batch(batch, label_col=None) runs label-free checks at transaction time.
    - update_confirmed_labels(labels) runs as delayed labels mature.
    - check_batch(batch, label_col="TX_FRAUD") is supported for historical batches.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import numpy as np

from src.utils.logger import get_logger

log = get_logger("data.quality_monitor")


# ============================================================
# DataQualityResult
# ============================================================

@dataclass
class DataQualityResult:
    """
    Result of one data quality check on a batch of transactions.

    Distinguishes:
    - Data-integrity errors (corrupt/malformed data: schema, nulls, duplicates, amounts, timestamps, invalid labels)
    - Statistical warnings (distribution alerts: fraud rate outside envelope)
    """
    timestamp:        str
    batch_size:       int

    # 1. Schema check
    schema_ok:        bool = True
    missing_columns:  list = field(default_factory=list)

    # 2. Missing values check
    missing_ok:       bool = True
    high_missing_features: dict = field(default_factory=dict)  # feature → fraction

    # 3. Duplicate check
    duplicates_ok:    bool = True
    duplicate_count:  int  = 0

    # 4. Amount range check
    amounts_ok:       bool = True
    negative_amounts: int  = 0
    extreme_amounts:  int  = 0

    # 5. Timestamp order check
    timestamps_ok:    bool = True
    out_of_order_count: int = 0

    # 6. Label integrity check (when labels checked)
    labels_valid:     bool = True
    invalid_labels_count: int = 0

    # 7. Rolling fraud rate check (statistical distribution envelope)
    fraud_rate_ok:    bool = True
    rolling_fraud_rate: Optional[float] = None
    fraud_rate_alert: bool = False

    # Issue categorization
    errors:           list[str] = field(default_factory=list)
    warnings:         list[str] = field(default_factory=list)

    @property
    def integrity_ok(self) -> bool:
        """True if all data-integrity checks pass (no corruption)."""
        return all([
            self.schema_ok,
            self.missing_ok,
            self.duplicates_ok,
            self.amounts_ok,
            self.timestamps_ok,
            self.labels_valid,
        ])

    @property
    def has_errors(self) -> bool:
        """True if any data-integrity check failed."""
        return not self.integrity_ok

    @property
    def has_warnings(self) -> bool:
        """True if any statistical distribution warning fired."""
        return len(self.warnings) > 0 or self.fraud_rate_alert

    @property
    def all_ok(self) -> bool:
        """True if no data-integrity errors and no distribution warnings."""
        return self.integrity_ok and self.fraud_rate_ok

    @property
    def failed_checks(self) -> list[str]:
        """All failed checks (both integrity errors and distribution warnings)."""
        checks = []
        if not self.schema_ok:     checks.append("schema")
        if not self.missing_ok:    checks.append("missing_values")
        if not self.duplicates_ok: checks.append("duplicates")
        if not self.amounts_ok:    checks.append("amounts")
        if not self.timestamps_ok: checks.append("timestamps")
        if not self.labels_valid:  checks.append("invalid_labels")
        if not self.fraud_rate_ok: checks.append("fraud_rate")
        return checks

    def to_dict(self) -> dict:
        d = asdict(self)
        d["integrity_ok"]  = self.integrity_ok
        d["has_errors"]    = self.has_errors
        d["has_warnings"]  = self.has_warnings
        d["all_ok"]        = self.all_ok
        d["failed_checks"] = self.failed_checks
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)


# ============================================================
# DataQualityMonitor
# ============================================================

class DataQualityMonitor:
    """
    Monitors data quality on streaming transaction batches.

    USAGE:
        # In streaming loop (online transaction time — label-free):
        qm = DataQualityMonitor(expected_columns=feature_cols)
        result = qm.check_batch(batch_df, label_col=None)

        # When delayed labels mature:
        qm.update_confirmed_labels(confirmed_y_true)

    IMPORTANT:
        This class stores results in self.history.
        Do NOT pass results to DriftOrchestrator or SeverityEstimator.
    """

    def __init__(
        self,
        expected_columns:          Optional[list[str]] = None,
        missing_frac_threshold:    float = 0.05,     # warn if > 5% missing per feature
        amount_col:                str   = "TX_AMOUNT",
        amount_ceiling:            float = 50000.0,  # alert if amount > this
        timestamp_col:             str   = "TX_DATETIME",
        id_col:                    str   = "TRANSACTION_ID",
        fraud_col:                 str   = "TX_FRAUD",
        fraud_rate_low:            float = 0.001,    # alert if rolling rate < 0.1%
        fraud_rate_high:           float = 0.20,     # alert if rolling rate > 20%
        rolling_fraud_window:      int   = 1000,
    ):
        self.expected_columns       = expected_columns or []
        self.missing_frac_threshold = missing_frac_threshold
        self.amount_col             = amount_col
        self.amount_ceiling         = amount_ceiling
        self.timestamp_col          = timestamp_col
        self.id_col                 = id_col
        self.fraud_col              = fraud_col
        self.fraud_rate_low         = fraud_rate_low
        self.fraud_rate_high        = fraud_rate_high
        self.rolling_fraud_window   = rolling_fraud_window

        # Rolling fraud rate tracking (FIFO window for confirmed labels)
        self._fraud_window: list[int] = []

        # Results history — separate from drift history
        self.history: list[DataQualityResult] = []

    @classmethod
    def from_config(cls, cfg: dict, expected_columns: Optional[list[str]] = None) -> "DataQualityMonitor":
        """
        Construct DataQualityMonitor from config.yaml.
        Expected config section: ``data_quality:`` (optional).
        Falls back to defaults if section is missing.
        """
        dq = cfg.get("data_quality", {})
        return cls(
            expected_columns       = expected_columns or [],
            missing_frac_threshold = dq.get("missing_frac_threshold", 0.05),
            amount_col             = dq.get("amount_col",             "TX_AMOUNT"),
            amount_ceiling         = dq.get("amount_ceiling",         50000.0),
            timestamp_col          = dq.get("timestamp_col",          "TX_DATETIME"),
            id_col                 = dq.get("id_col",                 "TRANSACTION_ID"),
            fraud_col              = dq.get("fraud_col",              "TX_FRAUD"),
            fraud_rate_low         = dq.get("fraud_rate_low",         0.001),
            fraud_rate_high        = dq.get("fraud_rate_high",        0.20),
            rolling_fraud_window   = dq.get("rolling_fraud_window",   1000),
        )

    def check_batch(
        self,
        df:            pd.DataFrame,
        label_col:     Optional[str] = None,
    ) -> DataQualityResult:
        """
        Run quality checks on a batch of transactions.

        Args:
            df:        DataFrame of transactions (raw or feature-engineered).
            label_col: Name of the label column (e.g., 'TX_FRAUD').
                       If None, fraud-rate and label checks are skipped (label-free mode).
                       Pass label_col ONLY when confirmed labels are present.

        Returns:
            DataQualityResult. Results are appended to self.history.
            IMPORTANT: Do NOT pass this result to DriftOrchestrator.
        """
        # Handle empty/None dataframe safely
        if df is None or len(df) == 0:
            result = DataQualityResult(
                timestamp  = datetime.now(timezone.utc).isoformat(),
                batch_size = 0,
            )
            self.history.append(result)
            return result

        result = DataQualityResult(
            timestamp  = datetime.now(timezone.utc).isoformat(),
            batch_size = len(df),
        )

        # 1 — Schema: expected columns present
        if self.expected_columns:
            missing_cols = [c for c in self.expected_columns if c not in df.columns]
            result.schema_ok       = (len(missing_cols) == 0)
            result.missing_columns = missing_cols
            if not result.schema_ok:
                result.errors.append("schema")

        # 2 — Missing values: fraction per feature
        high_missing: dict = {}
        try:
            numeric_cols = df.select_dtypes(include="number").columns
            for col in numeric_cols:
                frac = df[col].isna().mean()
                if frac > self.missing_frac_threshold:
                    high_missing[col] = round(float(frac), 4)
        except Exception as e:
            log.warning(f"[DataQualityMonitor] Error checking missing values: {e}")
        result.missing_ok            = (len(high_missing) == 0)
        result.high_missing_features = high_missing
        if not result.missing_ok:
            result.errors.append("missing_values")

        # 3 — Duplicate transaction IDs
        if self.id_col in df.columns:
            try:
                dup_count = int(df[self.id_col].duplicated().sum())
                result.duplicates_ok   = (dup_count == 0)
                result.duplicate_count = dup_count
            except Exception as e:
                log.warning(f"[DataQualityMonitor] Error checking duplicates: {e}")
                result.duplicates_ok   = True
            if not result.duplicates_ok:
                result.errors.append("duplicates")

        # 4 — Amount range
        if self.amount_col in df.columns:
            try:
                amounts       = pd.to_numeric(df[self.amount_col], errors="coerce")
                neg_count     = int((amounts < 0).sum())
                extreme_count = int((amounts > self.amount_ceiling).sum())
                result.amounts_ok       = (neg_count == 0 and extreme_count == 0)
                result.negative_amounts = neg_count
                result.extreme_amounts  = extreme_count
            except Exception as e:
                log.warning(f"[DataQualityMonitor] Error checking amounts: {e}")
                result.amounts_ok       = False
            if not result.amounts_ok:
                result.errors.append("amounts")

        # 5 — Timestamp ordering
        if self.timestamp_col in df.columns:
            try:
                ts = pd.to_datetime(df[self.timestamp_col], errors="coerce")
                diffs = ts.diff().dropna()
                out_of_order = int((diffs < pd.Timedelta(0)).sum())
                result.timestamps_ok       = (out_of_order == 0)
                result.out_of_order_count  = out_of_order
            except Exception as e:
                log.warning(f"[DataQualityMonitor] Timestamp parsing error: {e}")
                result.timestamps_ok       = True
            if not result.timestamps_ok:
                result.errors.append("timestamps")

        # 6 — Label integrity and fraud rate (ONLY when label_col is explicitly supplied)
        if label_col is not None and label_col in df.columns:
            raw_labels = df[label_col]
            # 6a — Label integrity: non-null and binary {0, 1}
            has_nulls = bool(raw_labels.isna().any())
            non_null = raw_labels.dropna()
            is_binary = bool(non_null.isin([0, 1]).all()) if len(non_null) > 0 else True

            if has_nulls or not is_binary:
                result.labels_valid = False
                invalid_count = int(has_nulls) + int((~non_null.isin([0, 1])).sum())
                result.invalid_labels_count = invalid_count
                result.errors.append("invalid_labels")
            else:
                result.labels_valid = True

            # 6b — Rolling fraud rate (distribution envelope warning)
            if len(non_null) > 0 and result.labels_valid:
                valid_ints = non_null.astype(int).tolist()
                self._fraud_window.extend(valid_ints)
                if len(self._fraud_window) > self.rolling_fraud_window:
                    self._fraud_window = self._fraud_window[-self.rolling_fraud_window:]
                if self._fraud_window:
                    rolling_rate = sum(self._fraud_window) / len(self._fraud_window)
                    result.rolling_fraud_rate = round(rolling_rate, 5)
                    fraud_alert = (
                        rolling_rate < self.fraud_rate_low
                        or rolling_rate > self.fraud_rate_high
                    )
                    result.fraud_rate_alert = fraud_alert
                    result.fraud_rate_ok    = not fraud_alert
                    if fraud_alert:
                        result.warnings.append("fraud_rate")

        # Log issues
        if not result.all_ok:
            log.warning(
                f"[DataQualityMonitor] Batch quality issues: "
                f"errors={result.errors} | warnings={result.warnings} | "
                f"batch_size={len(df)}"
            )
        else:
            log.debug(f"[DataQualityMonitor] Batch OK | size={len(df)}")

        self.history.append(result)
        return result

    def update_confirmed_labels(
        self,
        labels: list[int] | np.ndarray | pd.Series,
    ) -> Optional[float]:
        """
        Feed confirmed (matured) ground-truth labels from delayed-label buffer.
        Updates rolling fraud rate safely without leaking future unconfirmed labels.

        Args:
            labels: List or array of confirmed integer binary labels.

        Returns:
            Updated rolling fraud rate, or None if no valid labels supplied.
        """
        if labels is None or len(labels) == 0:
            return None

        clean = [int(l) for l in labels if pd.notna(l) and l in (0, 1)]
        if clean:
            self._fraud_window.extend(clean)
            if len(self._fraud_window) > self.rolling_fraud_window:
                self._fraud_window = self._fraud_window[-self.rolling_fraud_window:]
            if self._fraud_window:
                return round(sum(self._fraud_window) / len(self._fraud_window), 5)
        return None

    def summary(self) -> dict:
        """
        Return aggregate quality summary for API/dashboard.
        Counts checks run, total failures, and recent failure rate.
        """
        if not self.history:
            return {
                "total_batches":       0,
                "total_with_issues":   0,
                "total_with_errors":   0,
                "total_with_warnings": 0,
                "issue_rate":          0.0,
                "error_rate":          0.0,
                "warning_rate":        0.0,
                "last_result":         None,
            }
        total         = len(self.history)
        with_issues   = sum(1 for r in self.history if not r.all_ok)
        with_errors   = sum(1 for r in self.history if r.has_errors)
        with_warnings = sum(1 for r in self.history if r.has_warnings)
        return {
            "total_batches":       total,
            "total_with_issues":   with_issues,
            "total_with_errors":   with_errors,
            "total_with_warnings": with_warnings,
            "issue_rate":          with_issues / total,
            "error_rate":          with_errors / total,
            "warning_rate":        with_warnings / total,
            "last_result":         self.history[-1].to_dict(),
        }

    def recent_results(self, n: int = 10) -> list[dict]:
        """Return last N quality check results as dicts."""
        return [r.to_dict() for r in self.history[-n:]]

    def reset(self) -> None:
        """Reset history and internal rolling window."""
        self._fraud_window.clear()
        self.history.clear()
