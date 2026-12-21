"""
Focused tests for runtime optimizations, ADWIN fallback, and resumable checkpointing.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.adaptation.delayed_labels import DelayedLabelBuffer
from src.drift.perf_monitor import ADWINMonitor, _PurePythonADWIN
from src.models.online import AlwaysOnlineModel
from src.models.registry import ModelRegistry
from experiments.streaming_runner import run_streaming_comparison


def _make_synthetic_data(n_train: int = 300, n_eval: int = 300, seed: int = 42):
    rng = np.random.default_rng(seed)
    fc = [f"f_{i}" for i in range(5)]

    def _build_df(n, start_ts, offset):
        dates = pd.date_range(start_ts, periods=n, freq="30min")
        data = {
            "TRANSACTION_ID": np.arange(offset, offset + n),
            "TX_DATETIME": dates,
            "TX_AMOUNT": rng.uniform(5.0, 200.0, size=n),
            "TX_FRAUD": (rng.random(n) < 0.08).astype(int),
        }
        # Ensure both classes exist
        data["TX_FRAUD"][:5] = 1
        data["TX_FRAUD"][5:10] = 0
        for c in fc:
            data[c] = rng.normal(size=n)
        return pd.DataFrame(data)

    train_df = _build_df(n_train, "2023-01-01", 0)
    eval_df = _build_df(n_eval, "2023-02-01", n_train)
    return train_df, eval_df, fc


class TestDelayedLabelHeapEquivalence:
    def test_fifo_and_time_order_preserved(self):
        buf = DelayedLabelBuffer(delay_days=2)
        t0 = pd.Timestamp("2023-01-01 00:00:00")
        buf.store(1, t0 + pd.Timedelta(hours=2), 0, 0, 0.1, np.array([1.0]))
        buf.store(2, t0 + pd.Timedelta(hours=1), 1, 1, 0.9, np.array([2.0]))
        buf.store(3, t0 + pd.Timedelta(hours=1), 0, 0, 0.2, np.array([3.0]))

        # Before 2 days -> nothing released
        assert buf.release(t0 + pd.Timedelta(days=1)) == []
        assert buf.peek_buffer_size() == 3

        # Release entries at t0 + 2d + 1h -> tx 2 then tx 3 (FIFO tie-break)
        rel1 = buf.release(t0 + pd.Timedelta(days=2, hours=1))
        assert [r.transaction_id for r in rel1] == [2, 3]
        assert buf.peek_buffer_size() == 1

        rel2 = buf.release(t0 + pd.Timedelta(days=2, hours=2))
        assert [r.transaction_id for r in rel2] == [1]
        assert buf.peek_buffer_size() == 0
        assert buf.total_stored == 3
        assert buf.total_released == 3


class TestAlwaysOnlineEquivalence:
    def test_dataframe_and_numpy_paths_identical(self):
        train_df, eval_df, fc = _make_synthetic_data(150, 40, seed=7)
        m_df = AlwaysOnlineModel(random_state=42).initial_fit(train_df[fc], train_df["TX_FRAUD"])
        m_np = AlwaysOnlineModel(random_state=42).initial_fit(train_df[fc], train_df["TX_FRAUD"])

        X_eval = eval_df[fc]
        p_df = m_df.predict_proba(X_eval)
        p_np = m_np.predict_proba(X_eval.to_numpy(dtype=np.float64))
        assert np.allclose(p_df, p_np, atol=1e-12)

        for i in range(10):
            row_df = X_eval.iloc[[i]]
            row_np = X_eval.iloc[i].to_numpy(dtype=np.float64)
            y = int(eval_df["TX_FRAUD"].iloc[i])
            assert np.allclose(m_df.predict_proba(row_df), m_np.predict_proba(row_np), atol=1e-12)
            m_df.observe(row_df, y)
            m_np.observe(row_np, y)

        assert m_df.update_count == m_np.update_count == 10
        assert np.allclose(
            m_df.predict_proba(X_eval),
            m_np.predict_proba(X_eval.to_numpy(dtype=np.float64)),
            atol=1e-12,
        )


class TestRegistryCaching:
    def test_cache_tracks_promote_and_rollback(self, tmp_path):
        reg = ModelRegistry(models_dir=str(tmp_path))
        X = np.random.RandomState(0).normal(size=(40, 3))
        y = np.array([0, 1] * 20)
        m1 = LogisticRegression().fit(X, y)
        m2 = LogisticRegression(C=0.5).fit(X, y)

        v1 = reg.register(m1, "m1", "2023-01-01", "2023-01-10", {}, {}, status="candidate")
        reg.promote(v1)
        got1, rec1 = reg.get_production_model()
        assert rec1.version == v1
        assert np.allclose(got1.predict_proba(X), m1.predict_proba(X))

        v2 = reg.register(m2, "m2", "2023-01-11", "2023-01-20", {}, {}, status="candidate")
        reg.promote(v2)
        got2, rec2 = reg.get_production_model()
        assert rec2.version == v2
        assert np.allclose(got2.predict_proba(X), m2.predict_proba(X))

        restored = reg.rollback(reason="test")
        assert restored == v1
        got3, rec3 = reg.get_production_model()
        assert rec3.version == v1
        assert np.allclose(got3.predict_proba(X), m1.predict_proba(X))


class TestADWINFallback:
    def test_pure_python_adwin_detects_shift(self):
        det = _PurePythonADWIN(delta=0.002)
        for _ in range(300):
            det.update(0.0)
        assert det.drift_detected is False
        fired = False
        for _ in range(200):
            det.update(1.0)
            if det.drift_detected:
                fired = True
                break
        assert fired is True

    def test_adwin_monitor_operational(self):
        mon = ADWINMonitor(delta=0.002)
        for _ in range(250):
            mon.update(0)
        fired = any(mon.update(1) for _ in range(200))
        assert fired is True


class TestResumableCheckpointing:
    def test_checkpoint_and_resume_skips_completed_models(self, tmp_path):
        train_df, eval_df, fc = _make_synthetic_data(120, 120, seed=11)
        models_dir = tmp_path / "models"
        results_dir = tmp_path / "results"
        run_id = "test_resume_run"

        # Step 1: run only static & online
        comp1 = run_streaming_comparison(
            experiment_name="unit_ckpt",
            train_df=train_df,
            eval_df=eval_df,
            feature_cols=fc,
            drift_scenario="none",
            label_delay_days=1,
            models_dir=str(models_dir),
            results_dir=str(results_dir),
            run_models=["static", "online"],
            run_id=run_id,
            resume=False,
        )
        assert "static_xgboost" in comp1.results
        assert "always_online" in comp1.results

        ckpt_dir = results_dir / "checkpoints" / f"unit_ckpt_{run_id}"
        assert (ckpt_dir / "static.pkl").exists()
        assert (ckpt_dir / "online.pkl").exists()
        status = json.loads((ckpt_dir / "status.json").read_text())
        assert status["status"] == "completed"
        assert set(status["completed_models"]) == {"static", "online"}

        # Step 2: resume with periodic added -> static & online loaded from checkpoint
        comp2 = run_streaming_comparison(
            experiment_name="unit_ckpt",
            train_df=train_df,
            eval_df=eval_df,
            feature_cols=fc,
            drift_scenario="none",
            label_delay_days=1,
            models_dir=str(models_dir),
            results_dir=str(results_dir),
            run_models=["static", "periodic", "online"],
            run_id=run_id,
            resume=True,
        )
        assert set(comp2.results.keys()) == {"static_xgboost", "periodic_7d", "always_online"}
        assert comp2.results["static_xgboost"].final_metrics == comp1.results["static_xgboost"].final_metrics
        assert (results_dir / "unit_ckpt_comparison.json").exists()
        saved_json = json.loads((results_dir / "unit_ckpt_comparison.json").read_text())
        assert "rolling_history" in saved_json["models"]["static_xgboost"]
