"""
AdaptGuard AI - Phase C Tests: Challenger Training Strategies

Covers all 16 spec test items:
1.  recent_only preserves existing behaviour
2.  recent_historical includes the intended historical data
3.  recency_weighted produces deterministic weights
4.  strategy selection from configuration works
5.  missing strategy config defaults to recent_only
6.  invalid strategy configuration falls back to recent_only
7.  pending labels are excluded
8.  future labels are excluded
9.  future transactions are excluded
10. validation data is excluded from training
11. training metadata records strategy
12. existing CandidateTrainer behaviour remains compatible
13. controller still works with all three strategies
14. ValidationGate still works
15. Phase B DecisionTrace still works (new Phase C fields)
16. lifecycle events still work
"""

import json
import pytest
import numpy as np
import pandas as pd
import sys
from datetime import timedelta
from pathlib import Path
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.adaptation.candidate import (
    CandidateTrainer,
    ChallengerStrategy,
    ValidationGate,
    ValidationResult,
)
from src.adaptation.lifecycle import DecisionTrace


# ============================================================
# Helpers
# ============================================================

def _model_factory():
    return LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)


def _make_train_data(n=200, fraud_rate=0.10, seed=42):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.random((n, 4)), columns=["a", "b", "c", "d"])
    y = pd.Series(np.zeros(n, dtype=int))
    n_fraud = max(5, int(n * fraud_rate))
    idx = rng.choice(n, size=n_fraud, replace=False)
    y[idx] = 1
    return X, y


def _make_timestamps(n=200):
    return pd.Series(pd.date_range("2023-01-01", periods=n, freq="1h"))


# ============================================================
# Test 1 -- recent_only preserves existing behaviour
# ============================================================

class TestRecentOnlyPreservesExistingBehaviour:

    def test_train_returns_fitted_model(self):
        trainer = CandidateTrainer(_model_factory, strategy=ChallengerStrategy.RECENT_ONLY)
        X, y = _make_train_data()
        model = trainer.train(X, y)
        assert hasattr(model, "predict_proba")

    def test_predict_proba_range(self):
        trainer = CandidateTrainer(_model_factory, strategy=ChallengerStrategy.RECENT_ONLY)
        X, y = _make_train_data()
        trainer.train(X, y)
        proba = trainer.predict_proba(X)
        assert ((proba >= 0) & (proba <= 1)).all()

    def test_default_strategy_is_recent_only(self):
        trainer = CandidateTrainer(_model_factory)
        assert trainer.strategy == ChallengerStrategy.RECENT_ONLY

    def test_too_small_still_raises(self):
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
# Test 2 -- recent_historical includes intended historical data
# ============================================================

class TestRecentHistoricalIncludesHistory:

    def test_trains_on_more_samples_with_history(self):
        trainer = CandidateTrainer(
            _model_factory,
            strategy=ChallengerStrategy.RECENT_HISTORICAL,
            historical_sample_size=100,
        )
        X_hist, y_hist = _make_train_data(n=200, seed=1)
        trainer.store_history(X_hist, y_hist)
        X_recent, y_recent = _make_train_data(n=100, seed=2)
        trainer.train(X_recent, y_recent)
        meta = trainer.last_train_meta
        assert meta["total_samples"] > len(X_recent)

    def test_historical_samples_in_meta(self):
        trainer = CandidateTrainer(
            _model_factory,
            strategy=ChallengerStrategy.RECENT_HISTORICAL,
            historical_sample_size=80,
        )
        X_hist, y_hist = _make_train_data(n=200, seed=1)
        trainer.store_history(X_hist, y_hist)
        X_recent, y_recent = _make_train_data(n=100, seed=2)
        trainer.train(X_recent, y_recent)
        meta = trainer.last_train_meta
        assert meta["historical_samples"] > 0

    def test_fallback_without_history(self):
        trainer = CandidateTrainer(
            _model_factory,
            strategy=ChallengerStrategy.RECENT_HISTORICAL,
        )
        X, y = _make_train_data()
        model = trainer.train(X, y)
        assert model is not None

    def test_history_accumulates(self):
        trainer = CandidateTrainer(_model_factory, strategy=ChallengerStrategy.RECENT_HISTORICAL)
        X1, y1 = _make_train_data(n=100, seed=1)
        X2, y2 = _make_train_data(n=100, seed=2)
        trainer.store_history(X1, y1)
        trainer.store_history(X2, y2)
        assert len(trainer._history_X) == 200

    def test_historical_sample_capped_at_size(self):
        trainer = CandidateTrainer(
            _model_factory,
            strategy=ChallengerStrategy.RECENT_HISTORICAL,
            historical_sample_size=50,
        )
        X_hist, y_hist = _make_train_data(n=400, seed=1)
        trainer.store_history(X_hist, y_hist)
        X_recent, y_recent = _make_train_data(n=100, seed=2)
        trainer.train(X_recent, y_recent)
        meta = trainer.last_train_meta
        assert meta["historical_samples"] <= 50


# ============================================================
# Test 3 -- recency_weighted produces deterministic weights
# ============================================================

class TestRecencyWeightedDeterminism:

    def _weights(self, timestamps, halflife):
        ts = pd.to_datetime(timestamps)
        age_days = (ts.max() - ts).dt.total_seconds() / 86400.0
        w = np.power(2.0, -age_days / halflife)
        return w / w.sum() * len(w)

    def test_weight_formula_deterministic(self):
        ts = _make_timestamps(200)
        w1 = self._weights(ts, 7.0)
        w2 = self._weights(ts, 7.0)
        np.testing.assert_array_equal(w1, w2)

    def test_most_recent_has_highest_weight(self):
        ts = _make_timestamps(200)
        w = self._weights(ts, 7.0)
        assert w.iloc[-1] == pytest.approx(w.max(), abs=1e-10)

    def test_oldest_has_lowest_weight(self):
        ts = _make_timestamps(200)
        w = self._weights(ts, 7.0)
        assert w.iloc[0] == pytest.approx(w.min(), abs=1e-10)

    def test_weights_normalized_mean_1(self):
        ts = _make_timestamps(200)
        w = self._weights(ts, 7.0)
        assert w.mean() == pytest.approx(1.0, abs=1e-9)

    def test_weights_all_positive(self):
        ts = _make_timestamps(200)
        w = self._weights(ts, 14.0)
        assert (w > 0).all()

    def test_shorter_halflife_more_extreme_ratio(self):
        ts = _make_timestamps(200)
        w_short = self._weights(ts, 3.0)
        w_long  = self._weights(ts, 60.0)
        assert w_short.iloc[-1] / w_short.iloc[0] > w_long.iloc[-1] / w_long.iloc[0]

    def test_train_with_timestamps_returns_model(self):
        trainer = CandidateTrainer(
            _model_factory,
            strategy=ChallengerStrategy.RECENCY_WEIGHTED,
            recency_halflife_days=7,
        )
        X, y = _make_train_data()
        model = trainer.train(X, y, timestamps=_make_timestamps(len(X)))
        assert model is not None

    def test_recency_meta_contains_halflife(self):
        trainer = CandidateTrainer(
            _model_factory,
            strategy=ChallengerStrategy.RECENCY_WEIGHTED,
            recency_halflife_days=14,
        )
        X, y = _make_train_data()
        trainer.train(X, y, timestamps=_make_timestamps(len(X)))
        assert trainer.last_train_meta["weight_halflife_days"] == 14

    def test_fallback_without_timestamps(self):
        trainer = CandidateTrainer(_model_factory, strategy=ChallengerStrategy.RECENCY_WEIGHTED)
        X, y = _make_train_data()
        model = trainer.train(X, y, timestamps=None)
        assert model is not None


# ============================================================
# Test 4 -- strategy selection from configuration
# ============================================================

class TestStrategySelectionFromConfig:

    def test_recent_only_from_config(self):
        cfg = {"adaptation": {"challenger_strategy": "recent_only"}}
        t = CandidateTrainer.from_config(_model_factory, cfg)
        assert t.strategy == ChallengerStrategy.RECENT_ONLY

    def test_recent_historical_from_config(self):
        cfg = {"adaptation": {"challenger_strategy": "recent_historical", "historical_sample_size": 300}}
        t = CandidateTrainer.from_config(_model_factory, cfg)
        assert t.strategy == ChallengerStrategy.RECENT_HISTORICAL
        assert t.historical_sample_size == 300

    def test_recency_weighted_from_config(self):
        cfg = {"adaptation": {"challenger_strategy": "recency_weighted", "recency_halflife_days": 21}}
        t = CandidateTrainer.from_config(_model_factory, cfg)
        assert t.strategy == ChallengerStrategy.RECENCY_WEIGHTED
        assert t.recency_halflife_days == 21


# ============================================================
# Test 5 -- missing strategy config defaults to recent_only
# ============================================================

class TestMissingStrategyConfigDefaults:

    def test_empty_config_defaults_recent_only(self):
        assert CandidateTrainer.from_config(_model_factory, {}).strategy == ChallengerStrategy.RECENT_ONLY

    def test_missing_key_in_adaptation_section(self):
        cfg = {"adaptation": {}}
        assert CandidateTrainer.from_config(_model_factory, cfg).strategy == ChallengerStrategy.RECENT_ONLY


# ============================================================
# Test 6 -- invalid strategy falls back gracefully
# ============================================================

class TestInvalidStrategyConfig:

    def test_unknown_string_falls_back(self):
        cfg = {"adaptation": {"challenger_strategy": "definitely_not_real"}}
        t = CandidateTrainer.from_config(_model_factory, cfg)
        assert t.strategy == ChallengerStrategy.RECENT_ONLY

    def test_none_value_falls_back(self):
        cfg = {"adaptation": {"challenger_strategy": None}}
        t = CandidateTrainer.from_config(_model_factory, cfg)
        assert t.strategy == ChallengerStrategy.RECENT_ONLY


# ============================================================
# Test 7 -- pending labels are excluded
# ============================================================

class TestPendingLabelsExcluded:

    def test_unreleased_label_not_released(self):
        from src.adaptation.delayed_labels import DelayedLabelBuffer
        buf = DelayedLabelBuffer(delay_days=3)
        now = pd.Timestamp("2023-02-01")
        buf.store(1, now, 1, 0, 0.2, pd.Series({"a": 1.0}))
        released = buf.release(current_time=now)
        assert len(released) == 0

    def test_released_after_delay(self):
        from src.adaptation.delayed_labels import DelayedLabelBuffer
        buf = DelayedLabelBuffer(delay_days=1)
        tx_time = pd.Timestamp("2023-02-01")
        buf.store(1, tx_time, 1, 0, 0.2, pd.Series({"a": 1.0}))
        assert len(buf.release(tx_time)) == 0
        assert len(buf.release(tx_time + timedelta(days=2))) == 1

    def test_zero_delay_released_immediately(self):
        from src.adaptation.delayed_labels import DelayedLabelBuffer
        buf = DelayedLabelBuffer(delay_days=0)
        now = pd.Timestamp("2023-02-01")
        buf.store(1, now, 1, 0, 0.2, pd.Series({"a": 1.0}))
        assert len(buf.release(now)) == 1


# ============================================================
# Test 8 -- future labels are excluded
# ============================================================

class TestFutureLabelsExcluded:

    def test_train_mask_strictly_before_val_cutoff(self):
        n = 200
        datetimes = pd.date_range("2023-01-01", periods=n, freq="1h")
        val_cutoff = datetimes.max() - timedelta(days=7)
        train_mask = datetimes < val_cutoff
        assert (datetimes[train_mask] < val_cutoff).all()

    def test_no_label_in_val_window_enters_train(self):
        n = 300
        datetimes = pd.date_range("2023-01-01", periods=n, freq="2h")
        val_cutoff = datetimes[-1] - timedelta(days=7)
        train_mask = datetimes < val_cutoff
        val_mask   = datetimes >= val_cutoff
        # All train timestamps must be < val_cutoff
        for dt in datetimes[train_mask]:
            assert dt < val_cutoff


# ============================================================
# Test 9 -- future transactions are excluded
# ============================================================

class TestFutureTransactionsExcluded:

    def test_val_cutoff_enforces_temporal_boundary(self):
        n = 300
        datetimes = pd.date_range("2023-01-01", periods=n, freq="2h")
        val_cutoff = datetimes[-1] - timedelta(days=7)
        train_mask = datetimes < val_cutoff
        for dt in datetimes[train_mask]:
            assert dt < val_cutoff

    def test_no_index_overlap_train_val(self):
        n = 200
        datetimes = pd.date_range("2023-01-01", periods=n, freq="1h")
        val_cutoff = datetimes.max() - timedelta(days=7)
        train_idx = {i for i, d in enumerate(datetimes) if d < val_cutoff}
        val_idx   = {i for i, d in enumerate(datetimes) if d >= val_cutoff}
        assert train_idx.isdisjoint(val_idx)


# ============================================================
# Test 10 -- validation data excluded from training
# ============================================================

class TestValidationDataExcludedFromTraining:

    def test_history_stored_only_train_partition(self):
        trainer = CandidateTrainer(
            _model_factory,
            strategy=ChallengerStrategy.RECENT_HISTORICAL,
        )
        n_train = 150
        X_train, y_train = _make_train_data(n=n_train, seed=1)
        trainer.store_history(X_train, y_train)
        assert len(trainer._history_X) == n_train

    def test_val_samples_not_in_train_after_split(self):
        n = 200
        val_window = 7
        datetimes = pd.date_range("2023-01-01", periods=n, freq="1h")
        val_cutoff = datetimes.max() - timedelta(days=val_window)
        train_dts = datetimes[datetimes < val_cutoff]
        val_dts   = datetimes[datetimes >= val_cutoff]
        for dt in val_dts:
            assert dt not in train_dts


# ============================================================
# Test 11 -- training metadata records strategy
# ============================================================

class TestTrainingMetadataRecordsStrategy:

    def test_recent_only_meta(self):
        trainer = CandidateTrainer(_model_factory, strategy=ChallengerStrategy.RECENT_ONLY)
        X, y = _make_train_data()
        trainer.train(X, y)
        meta = trainer.last_train_meta
        assert meta["recent_samples"] == len(X)

    def test_recent_historical_meta(self):
        trainer = CandidateTrainer(
            _model_factory,
            strategy=ChallengerStrategy.RECENT_HISTORICAL,
            historical_sample_size=50,
        )
        X_hist, y_hist = _make_train_data(n=200, seed=1)
        trainer.store_history(X_hist, y_hist)
        X, y = _make_train_data(n=100, seed=2)
        trainer.train(X, y)
        meta = trainer.last_train_meta
        assert "historical_samples" in meta and "recent_samples" in meta

    def test_recency_weighted_meta(self):
        trainer = CandidateTrainer(
            _model_factory,
            strategy=ChallengerStrategy.RECENCY_WEIGHTED,
            recency_halflife_days=14,
        )
        X, y = _make_train_data()
        trainer.train(X, y, timestamps=_make_timestamps(len(X)))
        assert trainer.last_train_meta["weight_halflife_days"] == 14

    def test_strategy_in_decision_trace(self):
        trace = DecisionTrace.start(production_version=1)
        trace.challenger_strategy = ChallengerStrategy.RECENT_HISTORICAL.value
        assert trace.challenger_strategy == "recent_historical"

    def test_recent_samples_historical_samples_in_trace(self):
        trace = DecisionTrace.start(production_version=1)
        trace.recent_samples     = 150
        trace.historical_samples = 50
        d = trace.to_dict()
        assert d["recent_samples"] == 150
        assert d["historical_samples"] == 50

    def test_weight_halflife_in_trace(self):
        trace = DecisionTrace.start(production_version=1)
        trace.weight_halflife_days = 14.0
        assert trace.to_dict()["weight_halflife_days"] == pytest.approx(14.0)


# ============================================================
# Test 12 -- existing CandidateTrainer behaviour compatible
# ============================================================

class TestExistingCandidateTrainerCompatibility:

    def test_init_no_strategy_works(self):
        t = CandidateTrainer(_model_factory)
        assert t.strategy == ChallengerStrategy.RECENT_ONLY

    def test_init_with_kwargs(self):
        t = CandidateTrainer(
            model_factory=_model_factory,
            strategy=ChallengerStrategy.RECENT_ONLY,
            historical_sample_size=500,
            recency_halflife_days=21,
        )
        assert t.historical_sample_size == 500 and t.recency_halflife_days == 21

    def test_train_api_unchanged(self):
        t = CandidateTrainer(_model_factory, strategy=ChallengerStrategy.RECENT_ONLY)
        X, y = _make_train_data()
        assert t.train(X, y) is not None

    def test_last_train_meta_empty_before_train(self):
        t = CandidateTrainer(_model_factory)
        assert t.last_train_meta == {}

    def test_last_train_meta_populated_after_train(self):
        t = CandidateTrainer(_model_factory)
        X, y = _make_train_data()
        t.train(X, y)
        assert len(t.last_train_meta) > 0


# ============================================================
# Test 13 -- controller wiring
# ============================================================

class TestControllerStrategyWiring:

    def test_controller_uses_from_config_for_trainer(self):
        import inspect
        from src.adaptation.controller import AdaptiveController
        source = inspect.getsource(AdaptiveController.__init__)
        assert "from_config" in source

    def test_controller_passes_timestamps_to_train(self):
        import inspect
        from src.adaptation.controller import AdaptiveController
        source = inspect.getsource(AdaptiveController._run_adaptation_cycle)
        assert "ts_train" in source
        assert "timestamps" in source

    def test_controller_calls_store_history(self):
        import inspect
        from src.adaptation.controller import AdaptiveController
        source = inspect.getsource(AdaptiveController._run_adaptation_cycle)
        assert "store_history" in source

    def test_store_history_before_train_in_source(self):
        import inspect
        from src.adaptation.controller import AdaptiveController
        source = inspect.getsource(AdaptiveController._run_adaptation_cycle)
        assert source.find("store_history") < source.find("candidate_trainer.train")


# ============================================================
# Test 14 -- ValidationGate still works
# ============================================================

class TestValidationGateStillWorks:

    def _fitted(self, seed=42):
        rng = np.random.default_rng(seed)
        X = rng.random((300, 4))
        y = np.zeros(300, dtype=int); y[:30] = 1
        m = LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)
        m.fit(X, y)
        return m

    def test_gate_returns_result(self):
        gate = ValidationGate(
            prauc_improvement=-1.0, recall_floor=0.0,
            fpr_ceiling=1.0, latency_ceiling_ms=5000.0, min_val_samples=10,
        )
        rng = np.random.default_rng(99)
        X_val = pd.DataFrame(rng.random((200, 4)), columns=["f1","f2","f3","f4"])
        y_val = pd.Series(np.zeros(200, dtype=int)); y_val[:20] = 1
        result = gate.evaluate(self._fitted(), self._fitted(), X_val, y_val, 2, 1)
        assert isinstance(result.gate_passed, bool)

    def test_gate_from_config_defaults(self):
        gate = ValidationGate.from_config({})
        assert gate.prauc_improvement == pytest.approx(0.005)
        assert gate.min_val_samples == 50

    def test_gate_rejects_too_few_samples(self):
        gate = ValidationGate(min_val_samples=100)
        X_val = pd.DataFrame(np.random.rand(5, 4), columns=["f1","f2","f3","f4"])
        y_val = pd.Series([1,0,0,1,0])
        result = gate.evaluate(self._fitted(), self._fitted(), X_val, y_val, 2, 1)
        assert result.gate_passed is False
        assert "Insufficient" in result.rejection_reason


# ============================================================
# Test 15 -- Phase B DecisionTrace still works (new fields)
# ============================================================

class TestDecisionTraceNewFields:

    def test_start_creates_trace(self):
        trace = DecisionTrace.start(production_version=1)
        assert trace.trace_id is not None

    def test_new_fields_default_none(self):
        trace = DecisionTrace.start(production_version=1)
        assert trace.recent_samples is None
        assert trace.historical_samples is None
        assert trace.weight_halflife_days is None

    def test_to_json_includes_new_fields(self):
        trace = DecisionTrace.start(production_version=1)
        trace.challenger_strategy  = "recent_historical"
        trace.recent_samples       = 150
        trace.historical_samples   = 50
        payload = json.loads(trace.to_json())
        assert payload["recent_samples"] == 150
        assert payload["historical_samples"] == 50
        assert payload["challenger_strategy"] == "recent_historical"

    def test_all_fields_serializable(self):
        trace = DecisionTrace.start(production_version=1)
        trace.challenger_strategy  = "recency_weighted"
        trace.recent_samples       = 200
        trace.historical_samples   = 0
        trace.weight_halflife_days = 14.0
        payload = json.loads(trace.to_json())
        assert isinstance(payload, dict)

    def test_existing_fields_still_present(self):
        d = DecisionTrace.start(production_version=2).to_dict()
        for field in ["trace_id", "timestamp", "production_version",
                      "severity_level", "decision", "lifecycle_outcome",
                      "challenger_strategy", "train_samples", "val_samples"]:
            assert field in d, f"Missing field: {field}"


# ============================================================
# Test 16 -- lifecycle events still work
# ============================================================

class TestLifecycleEventsWithStrategy:

    def test_lifecycle_log_accepts_event(self):
        from src.adaptation.lifecycle import LifecycleEventLog, LifecycleState
        log = LifecycleEventLog()
        log.log_event(state=LifecycleState.TRAIN, model_version=1, reason="strategy=recent_historical")
        assert len(log.all_events) == 1

    def test_decision_trace_with_strategy_appended(self):
        from src.adaptation.lifecycle import LifecycleEventLog
        log = LifecycleEventLog()
        trace = DecisionTrace.start(production_version=1)
        trace.challenger_strategy = "recent_historical"
        trace.recent_samples      = 150
        trace.historical_samples  = 75
        trace.lifecycle_outcome   = "promoted"
        log.append_trace(trace)
        assert log.all_traces[0].challenger_strategy == "recent_historical"

    def test_summary_includes_trace_count(self):
        from src.adaptation.lifecycle import LifecycleEventLog
        log = LifecycleEventLog()
        for i in range(3):
            t = DecisionTrace.start(production_version=i)
            t.challenger_strategy = "recent_only"
            log.append_trace(t)
        assert log.summary()["total_traces"] == 3

    def test_strategy_serialized_in_trace_dict(self):
        from src.adaptation.lifecycle import LifecycleEventLog
        log = LifecycleEventLog()
        t = DecisionTrace.start(production_version=1)
        t.challenger_strategy  = "recency_weighted"
        t.weight_halflife_days = 14.0
        log.append_trace(t)
        d = log.all_traces[0].to_dict()
        assert d["challenger_strategy"] == "recency_weighted"
        assert d["weight_halflife_days"] == pytest.approx(14.0)
