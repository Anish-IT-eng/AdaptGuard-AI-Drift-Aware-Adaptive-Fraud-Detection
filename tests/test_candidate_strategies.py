"""
Unit tests — src/adaptation/candidate.py (ChallengerStrategy + from_config)
Tests all three challenger strategies and from_config factory methods.
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.adaptation.candidate import (
    CandidateTrainer,
    ChallengerStrategy,
    ValidationGate,
    ValidationResult,
)


# ============================================================
# Helpers
# ============================================================

def _model_factory():
    return LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)


def _make_train_data(n: int = 200, fraud_rate: float = 0.10, seed: int = 42):
    np.random.seed(seed)
    X = pd.DataFrame(np.random.rand(n, 4), columns=["a", "b", "c", "d"])
    y = pd.Series(np.zeros(n, dtype=int))
    n_fraud = max(5, int(n * fraud_rate))
    idx = np.random.choice(n, size=n_fraud, replace=False)
    y[idx] = 1
    return X, y


def _make_timestamps(n: int = 200, start_day: int = 0):
    return pd.Series(pd.date_range("2023-01-01", periods=n, freq="1h"))


# ============================================================
# ChallengerStrategy Tests
# ============================================================

class TestChallengerStrategy:
    def test_enum_values(self):
        assert ChallengerStrategy.RECENT_ONLY.value == "recent_only"
        assert ChallengerStrategy.RECENT_HISTORICAL.value == "recent_historical"
        assert ChallengerStrategy.RECENCY_WEIGHTED.value == "recency_weighted"

    def test_from_string(self):
        s = ChallengerStrategy("recent_only")
        assert s == ChallengerStrategy.RECENT_ONLY


# ============================================================
# CandidateTrainer — RECENT_ONLY (default, unchanged behaviour)
# ============================================================

class TestCandidateTrainerRecentOnly:
    def test_train_returns_fitted_model(self):
        trainer = CandidateTrainer(_model_factory, strategy=ChallengerStrategy.RECENT_ONLY)
        X, y = _make_train_data()
        model = trainer.train(X, y)
        assert hasattr(model, "predict_proba")

    def test_predict_proba_after_train(self):
        trainer = CandidateTrainer(_model_factory, strategy=ChallengerStrategy.RECENT_ONLY)
        X, y = _make_train_data()
        trainer.train(X, y)
        proba = trainer.predict_proba(X)
        assert len(proba) == len(X)
        assert (proba >= 0).all() and (proba <= 1).all()

    def test_too_small_raises(self):
        trainer = CandidateTrainer(_model_factory, strategy=ChallengerStrategy.RECENT_ONLY)
        X = pd.DataFrame(np.random.rand(10, 4), columns=["a", "b", "c", "d"])
        y = pd.Series(np.zeros(10, dtype=int))
        with pytest.raises(ValueError):
            trainer.train(X, y)

    def test_not_fitted_predict_raises(self):
        trainer = CandidateTrainer(_model_factory)
        X, _ = _make_train_data()
        with pytest.raises(RuntimeError):
            trainer.predict_proba(X)


# ============================================================
# CandidateTrainer — RECENT_HISTORICAL
# ============================================================

class TestCandidateTrainerRecentHistorical:
    def test_fallback_without_history(self):
        """Without history, RECENT_HISTORICAL falls back to RECENT_ONLY silently."""
        trainer = CandidateTrainer(
            _model_factory,
            strategy=ChallengerStrategy.RECENT_HISTORICAL,
        )
        X, y = _make_train_data()
        model = trainer.train(X, y)    # should not raise
        assert model is not None

    def test_train_with_history(self):
        """With history, RECENT_HISTORICAL combines recent + historical."""
        trainer = CandidateTrainer(
            _model_factory,
            strategy=ChallengerStrategy.RECENT_HISTORICAL,
            historical_sample_size=100,
        )
        X_hist, y_hist = _make_train_data(n=200, seed=1)
        trainer.store_history(X_hist, y_hist)

        X_recent, y_recent = _make_train_data(n=100, seed=2)
        model = trainer.train(X_recent, y_recent)
        assert model is not None

    def test_store_history_accumulates(self):
        trainer = CandidateTrainer(
            _model_factory,
            strategy=ChallengerStrategy.RECENT_HISTORICAL,
        )
        X1, y1 = _make_train_data(n=100, seed=1)
        X2, y2 = _make_train_data(n=100, seed=2)
        trainer.store_history(X1, y1)
        trainer.store_history(X2, y2)
        assert len(trainer._history_X) == 200


# ============================================================
# CandidateTrainer — RECENCY_WEIGHTED
# ============================================================

class TestCandidateTrainerRecencyWeighted:
    def test_train_with_timestamps(self):
        trainer = CandidateTrainer(
            _model_factory,
            strategy=ChallengerStrategy.RECENCY_WEIGHTED,
            recency_halflife_days=7,
        )
        X, y = _make_train_data()
        ts = _make_timestamps(n=len(X))
        model = trainer.train(X, y, timestamps=ts)
        assert model is not None

    def test_fallback_without_timestamps(self):
        """Without timestamps, RECENCY_WEIGHTED falls back to RECENT_ONLY."""
        trainer = CandidateTrainer(
            _model_factory,
            strategy=ChallengerStrategy.RECENCY_WEIGHTED,
        )
        X, y = _make_train_data()
        model = trainer.train(X, y, timestamps=None)    # should not raise
        assert model is not None


# ============================================================
# CandidateTrainer — from_config
# ============================================================

class TestCandidateTrainerFromConfig:
    def test_from_config_recent_only(self):
        cfg = {"adaptation": {"challenger_strategy": "recent_only"}}
        trainer = CandidateTrainer.from_config(_model_factory, cfg)
        assert trainer.strategy == ChallengerStrategy.RECENT_ONLY

    def test_from_config_recent_historical(self):
        cfg = {
            "adaptation": {
                "challenger_strategy": "recent_historical",
                "historical_sample_size": 500,
            }
        }
        trainer = CandidateTrainer.from_config(_model_factory, cfg)
        assert trainer.strategy == ChallengerStrategy.RECENT_HISTORICAL
        assert trainer.historical_sample_size == 500

    def test_from_config_recency_weighted(self):
        cfg = {
            "adaptation": {
                "challenger_strategy": "recency_weighted",
                "recency_halflife_days": 21,
            }
        }
        trainer = CandidateTrainer.from_config(_model_factory, cfg)
        assert trainer.strategy == ChallengerStrategy.RECENCY_WEIGHTED
        assert trainer.recency_halflife_days == 21

    def test_from_config_unknown_strategy_falls_back(self):
        """Unknown strategy string should fall back to RECENT_ONLY (not raise)."""
        cfg = {"adaptation": {"challenger_strategy": "not_a_real_strategy"}}
        trainer = CandidateTrainer.from_config(_model_factory, cfg)
        assert trainer.strategy == ChallengerStrategy.RECENT_ONLY

    def test_from_config_empty_config(self):
        """Empty config dict should use all defaults."""
        trainer = CandidateTrainer.from_config(_model_factory, {})
        assert trainer.strategy == ChallengerStrategy.RECENT_ONLY


# ============================================================
# ValidationGate — from_config + min_val_samples
# ============================================================

class TestValidationGateFromConfig:
    def test_from_config_loads_params(self):
        cfg = {
            "adaptation": {
                "gate": {
                    "prauc_improvement":  0.01,
                    "recall_floor":       0.70,
                    "fpr_ceiling":        0.05,
                    "latency_ceiling_ms": 100,
                    "min_val_samples":    100,
                }
            }
        }
        gate = ValidationGate.from_config(cfg)
        assert gate.prauc_improvement  == pytest.approx(0.01)
        assert gate.recall_floor       == pytest.approx(0.70)
        assert gate.fpr_ceiling        == pytest.approx(0.05)
        assert gate.min_val_samples    == 100

    def test_from_config_empty_uses_defaults(self):
        gate = ValidationGate.from_config({})
        assert gate.prauc_improvement == pytest.approx(0.005)
        assert gate.min_val_samples   == 50


class TestValidationGateMinSamples:
    def _make_model(self):
        np.random.seed(42)
        n = 300
        X = np.random.rand(n, 4)
        y = np.zeros(n, dtype=int)
        y[:30] = 1
        m = LogisticRegression(max_iter=300, class_weight="balanced")
        m.fit(X, y)
        return m

    def test_rejects_when_below_min_samples(self):
        gate = ValidationGate(
            prauc_improvement = -1.0,     # would pass all other checks
            recall_floor      = 0.0,
            fpr_ceiling       = 1.0,
            latency_ceiling_ms = 5000.0,
            min_val_samples   = 100,
        )
        cand = self._make_model()
        prod = self._make_model()
        # Only 5 val samples — well below min_val_samples=100
        X_val = pd.DataFrame(np.random.rand(5, 4), columns=["f1", "f2", "f3", "f4"])
        y_val = pd.Series([1, 0, 0, 1, 0])
        result = gate.evaluate(cand, prod, X_val, y_val, 2, 1)
        assert result.gate_passed is False
        assert "Insufficient validation samples" in result.rejection_reason

    def test_passes_above_min_samples(self):
        gate = ValidationGate(
            prauc_improvement  = -1.0,    # accept any improvement
            recall_floor       = 0.0,
            fpr_ceiling        = 1.0,
            latency_ceiling_ms = 5000.0,
            min_val_samples    = 10,      # easy to satisfy
        )
        cand = self._make_model()
        prod = self._make_model()
        np.random.seed(0)
        n = 200
        X_val = pd.DataFrame(np.random.rand(n, 4), columns=["f1", "f2", "f3", "f4"])
        y_val = pd.Series(np.zeros(n, dtype=int))
        y_val[:20] = 1
        result = gate.evaluate(cand, prod, X_val, y_val, 2, 1)
        # gate_passed depends on model quality; just check no crash on sufficient samples
        assert isinstance(result.gate_passed, bool)
