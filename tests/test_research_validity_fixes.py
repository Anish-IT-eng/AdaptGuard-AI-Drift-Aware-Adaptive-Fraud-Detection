"""
Focused regression tests for Research Validity Audit & Corrections:
  1. Drift timing alignment with nb_days and stacked recurring drift markers
  2. Calendar feature exclusion from PSI/KS monitoring while keeping behavioral detection
  3. Evaluation comparability across Static, Periodic, AlwaysOnline, and AdaptGuard under delay
  4. Leak-free adaptive scale_pos_weight in CandidateTrainer
  5. Post-deployment rollback guard against 0-fraud windows vs genuine degradation
"""

import numpy as np
import pandas as pd
import pytest

from src.data.simulator import generate_dataset, inject_abrupt_drift
from src.drift.monitor import DriftOrchestrator
from src.adaptation.candidate import CandidateTrainer, ChallengerStrategy
from src.adaptation.controller import AdaptiveController
from src.adaptation.delayed_labels import PendingLabel
from src.models.baseline import StaticModel, PeriodicRetrainingModel
from src.models.online import AlwaysOnlineModel
from src.models.registry import ModelRegistry
from src.utils.config import load_config
from experiments.streaming_runner import (
    _run_static_prequential,
    _run_periodic_prequential,
    _run_online_prequential,
)


def test_drift_timing_and_recurring_preservation():
    """Abrupt and recurring injections add post-drift fraud rows and preserve stacked markers."""
    cfg = load_config()
    exp = cfg.get("experiments", {})
    nb_days = cfg["simulator"]["nb_days"]
    assert exp["abrupt_drift_day"] < nb_days
    assert exp["recurring_drift_day_1"] < exp["recurring_drift_day_2"] < nb_days

    df = generate_dataset(n_customers=40, n_terminals=80, nb_days=90, start_date="2023-01-01", random_state=42)
    df1 = inject_abrupt_drift(df, drift_day=70, fraud_multiplier=3.0, random_state=42)
    assert int(df1["TX_DRIFT_INJECTED"].sum()) > 0
    assert int((df1["TX_FRAUD_SCENARIO"] == 4).sum()) > 0

    df_rec = inject_abrupt_drift(df, drift_day=68, fraud_multiplier=3.0, random_state=42)
    start = df_rec["TX_DATETIME"].min()
    marked_day70 = int((df_rec["TX_DRIFT_INJECTED"] == 1).sum())
    df_rec2 = inject_abrupt_drift(df_rec, drift_day=79, fraud_multiplier=2.5, random_state=43)
    # Earlier day-68 drift markers must still remain marked after second call
    early_mask = (df_rec2["TX_DATETIME"] >= start + pd.Timedelta(days=68)) & (
        df_rec2["TX_DATETIME"] < start + pd.Timedelta(days=79)
    )
    assert df_rec2.loc[early_mask, "TX_DRIFT_INJECTED"].eq(1).all()
    assert int((df_rec2["TX_DRIFT_INJECTED"] == 1).sum()) >= marked_day70


def test_calendar_features_excluded_from_psi_monitoring():
    """Calendar shifts (Jan/Feb -> Mar) must not trigger false PSI drift while amount shift still triggers."""
    rng = np.random.default_rng(7)
    n_ref, n_cur = 1000, 600
    ref_df = pd.DataFrame({
        "TX_AMOUNT":      rng.gamma(2.0, 20.0, n_ref),
        "TX_HOUR":        rng.integers(0, 24, n_ref),
        "TX_DAY":         rng.integers(1, 29, n_ref),
        "TX_MONTH":       rng.integers(1, 3, n_ref),         # Jan/Feb
        "TX_DAY_OF_YEAR": rng.integers(1, 60, n_ref),
    })
    stable_cur = pd.DataFrame({
        "TX_AMOUNT":      rng.gamma(2.0, 20.0, n_cur),
        "TX_HOUR":        rng.integers(0, 24, n_cur),
        "TX_DAY":         rng.integers(1, 5, n_cur),         # Calendar shift only
        "TX_MONTH":       np.full(n_cur, 3),                 # March
        "TX_DAY_OF_YEAR": rng.integers(61, 66, n_cur),
    })
    drifted_cur = stable_cur.copy()
    drifted_cur["TX_AMOUNT"] = rng.gamma(6.0, 45.0, n_cur)   # Real behavioral shift

    cfg = load_config()
    orch = DriftOrchestrator(
        feature_cols=["TX_AMOUNT", "TX_HOUR", "TX_DAY", "TX_MONTH", "TX_DAY_OF_YEAR"],
        reference_df=ref_df,
        cfg=cfg,
    )
    assert "TX_DAY" not in orch.monitored_feature_cols
    assert "TX_MONTH" not in orch.monitored_feature_cols
    assert "TX_DAY_OF_YEAR" not in orch.monitored_feature_cols

    step_stable = orch.update_data(stable_cur, timestamp=pd.Timestamp("2023-03-04"))
    assert step_stable.data_result.max_psi < 0.20
    assert step_stable.data_result.n_features_alert == 0

    step_drift = orch.update_data(drifted_cur, timestamp=pd.Timestamp("2023-03-10"))
    assert step_drift.data_drift_detected
    assert step_drift.data_result.max_psi >= 0.20


def test_comparable_eval_counts_and_static_delay_invariance():
    """All baseline models evaluate the exact same full eval stream regardless of label delay."""
    rng = np.random.default_rng(11)
    n_tr, n_ev = 400, 300
    fcols = ["f1", "f2"]
    train_df = pd.DataFrame({
        "TX_DATETIME": pd.date_range("2023-01-01", periods=n_tr, freq="2h"),
        "TRANSACTION_ID": np.arange(n_tr),
        "f1": rng.normal(size=n_tr),
        "f2": rng.normal(size=n_tr),
        "TX_FRAUD": rng.choice([0, 1], size=n_tr, p=[0.9, 0.1]),
    })
    eval_df = pd.DataFrame({
        "TX_DATETIME": pd.date_range("2023-02-15", periods=n_ev, freq="2h"),
        "TRANSACTION_ID": np.arange(n_tr, n_tr + n_ev),
        "f1": rng.normal(size=n_ev),
        "f2": rng.normal(size=n_ev),
        "TX_FRAUD": rng.choice([0, 1], size=n_ev, p=[0.9, 0.1]),
    })

    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression().fit(train_df[fcols], train_df["TX_FRAUD"])
    sm = StaticModel(clf)
    sm.trained = True
    s0, _ = _run_static_prequential(sm, eval_df, fcols, delay_days=0)
    s7, _ = _run_static_prequential(sm, eval_df, fcols, delay_days=7)
    assert s0.final_metrics["n_samples"] == n_ev
    assert s7.final_metrics["n_samples"] == n_ev
    assert s0.final_metrics["pr_auc"] == pytest.approx(s7.final_metrics["pr_auc"], abs=1e-12)
    assert s7.final_metrics["n_confirmed_samples"] < s0.final_metrics["n_confirmed_samples"]

    per = PeriodicRetrainingModel(
        model_factory=lambda: LogisticRegression(),
        retrain_interval_days=7,
    )
    per.initial_fit(train_df[fcols], train_df["TX_FRAUD"], train_df["TX_DATETIME"])
    p7, _ = _run_periodic_prequential(per, eval_df, fcols, delay_days=7)
    assert p7.final_metrics["n_samples"] == n_ev

    onl = AlwaysOnlineModel(random_state=42)
    onl.initial_fit(train_df[fcols], train_df["TX_FRAUD"])
    o7, _ = _run_online_prequential(onl, eval_df, fcols, delay_days=7)
    assert o7.final_metrics["n_samples"] == n_ev


def test_candidate_trainer_adapts_scale_pos_weight_from_train_only():
    """CandidateTrainer adapts scale_pos_weight dynamically from y_train without future leakage."""
    from xgboost import XGBClassifier
    rng = np.random.default_rng(19)
    n = 300
    X = pd.DataFrame({"f1": rng.normal(size=n), "f2": rng.normal(size=n)})
    y = pd.Series(np.r_[np.ones(30, dtype=int), np.zeros(270, dtype=int)])  # 9:1 ratio

    trainer = CandidateTrainer(
        model_factory=lambda: XGBClassifier(n_estimators=5, max_depth=2, scale_pos_weight=119, eval_metric="aucpr", verbosity=0),
        strategy=ChallengerStrategy.RECENT_ONLY,
        auto_scale_pos_weight=True,
    )
    model = trainer.train(X, y)
    assert model.get_params()["scale_pos_weight"] == pytest.approx(9.0, rel=1e-6)


def test_post_deployment_rollback_ignores_zero_fraud_and_fires_on_missed_fraud(tmp_path):
    """Post-deploy rollback guard waits for real positives and rolls back genuine recall failure."""
    from sklearn.linear_model import LogisticRegression
    cfg = load_config()
    rng = np.random.default_rng(23)
    fcols = ["f1", "f2"]
    ref_df = pd.DataFrame({
        "TX_DATETIME": pd.date_range("2023-01-01", periods=200, freq="h"),
        "f1": rng.normal(size=200),
        "f2": rng.normal(size=200),
        "TX_FRAUD": rng.choice([0, 1], size=200, p=[0.9, 0.1]),
    })
    prod_model = LogisticRegression().fit(ref_df[fcols], ref_df["TX_FRAUD"])
    bad_model = LogisticRegression().fit(ref_df[fcols], np.zeros(200, dtype=int) + np.r_[1, np.zeros(199, dtype=int)])

    reg = ModelRegistry(models_dir=str(tmp_path))
    v1 = reg.register(prod_model, "prod", "2023-01-01", "2023-01-09", {}, {})
    reg.promote(v1)
    v2 = reg.register(bad_model, "cand", "2023-01-09", "2023-01-10", {}, {})
    reg.promote(v2)

    ctrl = AdaptiveController(prod_model, lambda: LogisticRegression(), reg, fcols, ref_df, cfg=cfg, label_delay_days=0)
    ctrl._post_deploy_active = True

    # 200 all-zero legit rows must NOT cause a spurious recall=0 rollback
    t_base = pd.Timestamp("2023-01-11")
    for k in range(200):
        ts = t_base + pd.Timedelta(minutes=k)
        ctrl._monitor_post_deployment(
            PendingLabel(
                transaction_id=k, tx_datetime=ts, y_true=0, y_pred=0, y_prob=0.01,
                release_time=ts, features=np.zeros(2),
            ),
            assessment=ctrl.orchestrator.current_assessment,
        )
    assert reg.rollback_count == 0
    assert reg.production_version == v2

    # 5 missed fraud labels trigger rollback back to v1
    for k in range(200, 205):
        ts = t_base + pd.Timedelta(minutes=k)
        ctrl._monitor_post_deployment(
            PendingLabel(
                transaction_id=k, tx_datetime=ts, y_true=1, y_pred=0, y_prob=0.01,
                release_time=ts, features=np.zeros(2),
            ),
            assessment=ctrl.orchestrator.current_assessment,
        )
    assert reg.rollback_count == 1
    assert reg.production_version == v1


def test_genuine_post_drift_promotion_and_measurable_improvement(tmp_path):
    """End-to-end separable regime shift proves real challenger promotion and post-promotion gain."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(101)
    fcols = ["f1", "f2"]
    n_tr, n_ev = 1200, 3200

    x_tr = rng.normal(size=(n_tr, 2))
    y_tr = (x_tr[:, 0] > 1.5).astype(int)
    tr_df = pd.DataFrame(x_tr, columns=fcols)
    tr_df["TX_FRAUD"] = y_tr
    tr_df["TX_DATETIME"] = pd.date_range("2023-01-01", periods=n_tr, freq="15min")
    tr_df["TRANSACTION_ID"] = np.arange(n_tr)

    # Concept swap: fraud pattern switches cleanly from f1 > 1.5 to f2 > 1.5
    x_ev = rng.normal(size=(n_ev, 2))
    y_ev = (x_ev[:, 1] > 1.5).astype(int)
    ev_df = pd.DataFrame(x_ev, columns=fcols)
    ev_df["TX_FRAUD"] = y_ev
    ev_df["TX_DATETIME"] = pd.date_range("2023-02-01", periods=n_ev, freq="15min")
    ev_df["TRANSACTION_ID"] = np.arange(n_tr, n_tr + n_ev)

    cfg = load_config()
    static_m = LogisticRegression(random_state=42).fit(tr_df[fcols], y_tr)
    reg = ModelRegistry(models_dir=str(tmp_path / "reg"))
    v1 = reg.register(static_m, "prod_v1", "2023-01-01", "2023-01-13", {}, {})
    reg.promote(v1)

    ctrl = AdaptiveController(
        production_model=static_m,
        model_factory=lambda: LogisticRegression(random_state=42),
        registry=reg,
        feature_cols=fcols,
        reference_df=tr_df,
        cfg=cfg,
        label_delay_days=0,
        ablation_flags={"use_rollback": False},
    )
    ctrl.set_timeline_event("sep_drift", drift_type="abrupt", onset_day=0)

    split_promo = n_ev - 600
    feat_mat = ev_df[fcols].to_numpy(dtype=np.float64)
    for i in range(split_promo):
        ctrl.set_simulation_day(i // 96)
        pm, _ = reg.get_production_model()
        prob = float(pm.predict_proba(ev_df[fcols].iloc[i : i + 1])[:, 1][0])
        ctrl.process_precomputed_transaction(
            feat_vals=feat_mat[i],
            tx_id=int(ev_df["TRANSACTION_ID"].iloc[i]),
            y_true=int(y_ev[i]),
            timestamp=ev_df["TX_DATETIME"].iloc[i],
            prod_model=pm,
            pred=int(prob >= 0.5),
            prob=prob,
        )
        if (i + 1) % 500 == 0:
            ctrl.monitor_data_drift(ev_df.iloc[max(0, i - 499) : i + 1], ev_df["TX_DATETIME"].iloc[i], run_mmd=False)

    assert ctrl.adaptation_count >= 1
    assert reg.production_version > v1

    post_X = ev_df[fcols].iloc[split_promo:]
    post_y = y_ev[split_promo:]
    promoted_model, _ = reg.get_production_model()
    prauc_static = average_precision_score(post_y, static_m.predict_proba(post_X)[:, 1])
    prauc_adapted = average_precision_score(post_y, promoted_model.predict_proba(post_X)[:, 1])
    assert prauc_adapted > prauc_static + 0.30
    assert prauc_adapted > 0.90


def test_psi_discrete_weekday_and_warmup_horizon_filtering():
    """Discrete integer weekday bins keep values distinct and warmup-horizon counters are filtered."""
    from src.drift.data_monitor import PSIMonitor
    rng = np.random.default_rng(77)
    n_ref, n_cur = 3000, 1400
    ref_df = pd.DataFrame({
        "TX_DATETIME": pd.date_range("2023-01-01", periods=n_ref, freq="20min"),
        "TX_AMOUNT": rng.gamma(2.0, 20.0, n_ref),
        "TX_DAY_OF_WEEK": np.arange(n_ref) % 7,
        "TERMINAL_NB_TX_30day": np.linspace(0, 60, n_ref),
    })
    cur_df = pd.DataFrame({
        "TX_AMOUNT": rng.gamma(2.0, 20.0, n_cur),
        "TX_DAY_OF_WEEK": np.arange(n_cur) % 7,
        "TERMINAL_NB_TX_30day": np.linspace(60, 90, n_cur),
    })
    psi = PSIMonitor()
    psi.set_reference(ref_df, ["TX_DAY_OF_WEEK"])
    bins, _ = psi._reference["TX_DAY_OF_WEEK"]
    assert len(bins) == 8  # 7 discrete categories 0..6 -> 8 unit-centered bin edges
    assert psi.compute_psi(cur_df)["TX_DAY_OF_WEEK"] < 0.05

    cfg = load_config()
    orch = DriftOrchestrator(
        feature_cols=["TX_AMOUNT", "TX_DAY_OF_WEEK", "TERMINAL_NB_TX_30day"],
        reference_df=ref_df,
        cfg=cfg,
    )
    assert "TERMINAL_NB_TX_30day" not in orch.monitored_feature_cols
    step = orch.update_data(cur_df, timestamp=pd.Timestamp("2023-03-10"))
    assert step.data_result.max_psi < 0.20
    assert step.data_result.n_features_alert == 0


def test_threshold_aligned_model_preserves_prauc_and_aligns_cutoff():
    """ThresholdAlignedModel must keep PR-AUC exact while shifting the 0.5 boundary cleanly."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from src.adaptation.candidate import ThresholdAlignedModel

    rng = np.random.default_rng(55)
    X = pd.DataFrame({"f1": rng.normal(size=400), "f2": rng.normal(size=400)})
    y = ((X["f1"] + rng.normal(scale=0.3, size=400)) > 0.5).astype(int)
    base = LogisticRegression().fit(X, y)
    raw_p = base.predict_proba(X)[:, 1]
    wrapped = ThresholdAlignedModel(base, threshold=0.30)
    wrap_p = wrapped.predict_proba(X)[:, 1]

    assert average_precision_score(y, wrap_p) == pytest.approx(average_precision_score(y, raw_p), abs=1e-9)
    assert np.array_equal(wrap_p >= 0.5, raw_p >= 0.30)


def test_inject_concept_drift_is_deterministic_and_post_day_only():
    """inject_concept_drift alters only post-drift compromised terminal rows with Scenario 6."""
    from src.data.simulator import inject_concept_drift
    df = generate_dataset(n_customers=40, n_terminals=80, nb_days=90, start_date="2023-01-01", random_state=42)
    drifted = inject_concept_drift(df, drift_day=70, random_state=42)
    start = df["TX_DATETIME"].min()
    pre_mask = drifted["TX_DATETIME"] < (start + pd.Timedelta(days=70))
    assert int(drifted.loc[pre_mask, "TX_DRIFT_INJECTED"].sum()) == 0
    assert int((drifted.loc[pre_mask, "TX_FRAUD_SCENARIO"] == 6).sum()) == 0
    assert int((drifted["TX_FRAUD_SCENARIO"] == 6).sum()) > 0


def test_post_deploy_rollback_ignores_pre_promotion_delayed_labels(tmp_path):
    """Delayed pre-promotion champion predictions must not roll back a newly promoted model."""
    from sklearn.dummy import DummyClassifier
    from src.models.registry import ModelRegistry
    from src.adaptation.controller import AdaptiveController
    from src.adaptation.delayed_labels import PendingLabel

    cfg = load_config()
    fcols = ["f1", "f2"]
    reg = ModelRegistry(models_dir=str(tmp_path / "models"))
    X_ref = pd.DataFrame({
        "TX_DATETIME": pd.date_range("2023-01-01", periods=40, freq="h"),
        "f1": [0.0, 1.0] * 20,
        "f2": [1.0, 0.0] * 20,
    })
    y_ref = pd.Series([0, 1] * 20)
    m1 = DummyClassifier(strategy="most_frequent").fit(X_ref[fcols], y_ref)
    m2 = DummyClassifier(strategy="most_frequent").fit(X_ref[fcols], y_ref)
    v1 = reg.register(m1, "prod", "2023-01-01", "2023-01-02", {}, {})
    reg.promote(v1)
    v2 = reg.register(m2, "cand", "2023-01-02", "2023-01-03", {}, {})

    ctrl = AdaptiveController(
        m1,
        lambda: DummyClassifier(strategy="most_frequent"),
        reg,
        fcols,
        X_ref,
        cfg=cfg,
        label_delay_days=3,
    )
    reg.promote(v2)
    promo_time = pd.Timestamp("2023-03-15 12:00:00")
    ctrl._post_deploy_active = True
    ctrl._post_deploy_buffer = []
    ctrl._post_deploy_start_time = promo_time
    sev = ctrl.orchestrator.current_assessment

    # 210 delayed labels predicted 2 days BEFORE promotion (old v1 misses) -> must be ignored
    for i in range(210):
        p = PendingLabel(
            transaction_id=i,
            tx_datetime=promo_time - pd.Timedelta(days=2),
            release_time=promo_time + pd.Timedelta(hours=1),
            y_true=1 if i < 20 else 0,
            y_pred=0,
            y_prob=0.1,
            features=np.zeros(2),
        )
        ctrl._monitor_post_deployment(p, sev)

    assert len(ctrl._post_deploy_buffer) == 0
    assert reg.rollback_count == 0
    assert reg.production_version == v2

    # 200 confirmed labels predicted AFTER promotion with degraded recall -> must roll back
    for i in range(200):
        tx_t = promo_time + pd.Timedelta(minutes=i)
        p = PendingLabel(
            transaction_id=1000 + i,
            tx_datetime=tx_t,
            release_time=tx_t + pd.Timedelta(days=3),
            y_true=1 if i < 20 else 0,
            y_pred=0,
            y_prob=0.1,
            features=np.zeros(2),
        )
        ctrl._monitor_post_deployment(p, sev)

    assert reg.rollback_count == 1
    assert reg.production_version == v1

