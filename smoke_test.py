"""
AdaptGuard AI — End-to-End Smoke Test
Verifies the full pipeline works on a tiny synthetic dataset.
Run with: python smoke_test.py
"""
import sys
import time
from pathlib import Path
from datetime import timedelta

# Force UTF-8 output so unicode chars (Δ, →, etc.) don't crash on Windows CP1252
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root
sys.path.insert(0, str(Path(__file__).parent))

print("=" * 60)
print("ADAPTGUARD AI — SMOKE TEST (minimal dataset)")
print("=" * 60)
t0 = time.time()


# ── Step 1: Imports ─────────────────────────────────────────
print("\n[1] Importing modules...")
from src.utils.config import load_config
from src.data.simulator import generate_dataset
from src.data.validator import DataValidator
from src.features.engineering import build_features, get_feature_columns
from src.models.baseline import StaticModel, build_xgboost
from src.models.online import AlwaysOnlineModel
from src.evaluation.prequential import PrequentialEvaluator
from src.evaluation.metrics import evaluate_predictions
from src.drift.data_monitor import DataDriftMonitor
from src.drift.perf_monitor import PerformanceDriftMonitor
from src.drift.severity import SeverityEstimator

cfg = load_config()
print("  All imports OK")


# ── Step 2: Generate tiny dataset ───────────────────────────
print("\n[2] Generating tiny dataset (500 customers, 1000 terminals, 15 days)...")
df = generate_dataset(
    n_customers  = 500,
    n_terminals  = 1000,
    nb_days      = 15,
    start_date   = "2023-01-01",
    random_state = 42,
    output_path  = None,
)
print(f"  Transactions: {len(df):,}")
print(f"  Fraud count:  {df['TX_FRAUD'].sum()}")


# ── Step 3: Validate ────────────────────────────────────────
print("\n[3] Validating data...")
validator = DataValidator()
df, report = validator.validate(df)
print(f"  Rows after validation: {len(df):,}")


# ── Step 4: Feature engineering ─────────────────────────────
print("\n[4] Feature engineering...")
df = build_features(df, use_fast_customer_features=True)
feature_cols = get_feature_columns(df)
print(f"  Features: {len(feature_cols)}")
print(f"  Sample: {feature_cols[:5]}")


# ── Step 5: Chronological split ─────────────────────────────
print("\n[5] Splitting data (chronological)...")
start = df["TX_DATETIME"].min()
split = start + timedelta(days=10)
train_df = df[df["TX_DATETIME"] < split].copy()
eval_df  = df[df["TX_DATETIME"] >= split].copy()
print(f"  Train: {len(train_df):,} | Eval: {len(eval_df):,}")

if df["TX_FRAUD"].sum() == 0 or len(eval_df) == 0:
    print("\n[WARN] Too few fraud samples for model test — structural check only.")
    print(f"\n=== SMOKE TEST PASSED (structural) in {time.time()-t0:.1f}s ===")
    sys.exit(0)


# ── Step 6: Static XGBoost ──────────────────────────────────
print("\n[6] Training static XGBoost (50 trees, fast)...")

# Use a smaller, faster config for smoke test
import copy
smoke_cfg = copy.deepcopy(cfg)
smoke_cfg["models"]["xgboost"]["n_estimators"] = 50
smoke_cfg["models"]["xgboost"]["early_stopping_rounds"] = 5

model = StaticModel(build_xgboost(smoke_cfg), name="static_xgboost")
X_tr = train_df[feature_cols]
y_tr = train_df["TX_FRAUD"]
split_idx = int(0.8 * len(X_tr))
model.model.fit(
    X_tr.iloc[:split_idx], y_tr.iloc[:split_idx],
    eval_set=[(X_tr.iloc[split_idx:], y_tr.iloc[split_idx:])],
    verbose=False,
)
model.trained = True
print("  XGBoost trained OK")


# ── Step 7: Prequential evaluation ──────────────────────────
print("\n[7] Prequential evaluation (static model, 1-day delay)...")
evaluator = PrequentialEvaluator(
    model            = model,
    model_name       = "static_xgboost",
    delay_days       = 1,
    rolling_window   = 200,
)
result = evaluator.run(eval_df, feature_cols=feature_cols)
m = result.final_metrics
pr_auc  = m.get("pr_auc", 0.0)
recall  = m.get("recall", 0.0)
print(f"  PR-AUC  = {pr_auc:.4f}")
print(f"  Recall  = {recall:.4f}")
print(f"  N tx    = {result.n_transactions:,}")


# ── Step 8: Always-Online model ─────────────────────────────
print("\n[8] Always-Online model (SGD)...")
online_model = AlwaysOnlineModel(name="always_online")
online_model.initial_fit(X=train_df[feature_cols], y=train_df["TX_FRAUD"])
proba = online_model.predict_proba(eval_df[feature_cols].head(20))
print(f"  Online model predict_proba OK — shape: {proba.shape}")


# ── Step 9: Drift monitors ──────────────────────────────────
print("\n[9] Data drift monitor (PSI/KS)...")
data_mon = DataDriftMonitor(cfg=cfg)
data_mon.initialize(reference_df=train_df, feature_cols=feature_cols[:5])
drift_result = data_mon.monitor(eval_df.iloc[:50])
print(f"  PSI max:           {drift_result.max_psi:.4f}")
print(f"  Drift detected:    {drift_result.drift_detected}")
print(f"  Features in alert: {drift_result.n_features_alert}")
print(f"  Summary: {drift_result.summary}")

print("\n[10] Performance drift monitor (ADWIN)...")
perf_mon = PerformanceDriftMonitor(cfg=cfg)
# Feed some prediction error signals (y_true, y_pred pairs)
perf_result = None
for y_true, y_pred in [(0,0), (0,0), (1,0), (0,0), (0,0), (1,0), (0,0), (0,0), (0,0), (1,0)]:
    perf_result = perf_mon.update(y_true=y_true, y_pred=y_pred)
print(f"  ADWIN drift detected: {perf_result.adwin_detected}")
print(f"  PH drift detected:    {perf_result.ph_detected}")
print(f"  Current error rate:   {perf_result.current_error_rate:.4f}")


# ── Step 10: Severity estimator ─────────────────────────────
print("\n[11] Severity estimator...")
estimator = SeverityEstimator()
assessment = estimator.assess(
    data_result = drift_result,
    perf_result = perf_result,
)
print(f"  Severity level: {assessment.level.name}")
print(f"  Score:          {assessment.score:.3f}")
print(f"  Explanation:    {assessment.explanation}")


# ── Step 11: Adaptive Controller (structural) ────────────────
print("\n[12] AdaptiveController (structural init only)...")
from src.models.registry import ModelRegistry
from src.adaptation.controller import AdaptiveController
import tempfile, os

with tempfile.TemporaryDirectory() as tmp_dir:
    registry = ModelRegistry(models_dir=tmp_dir)
    v1 = registry.register(
        model       = model.model,
        name        = "xgboost_production",
        train_start = str(train_df["TX_DATETIME"].min().date()),
        train_end   = str(train_df["TX_DATETIME"].max().date()),
        metrics     = {"pr_auc": pr_auc},
        hyperparams = {},
        status      = "candidate",
    )
    registry.promote(v1)

    def xgb_factory():
        return build_xgboost(smoke_cfg)

    controller = AdaptiveController(
        production_model = model.model,
        model_factory    = xgb_factory,
        registry         = registry,
        feature_cols     = feature_cols,
        reference_df     = train_df,
        cfg              = cfg,
        label_delay_days = 1,
    )
    print("  Controller initialized OK")
    print(f"  Production version: v{registry.production_version}")
    print(f"  Rejected candidates: {registry.rejected_count}")
    print(f"  Rollback count:     {registry.rollback_count}")


# ── Final ────────────────────────────────────────────────────
elapsed = time.time() - t0
print()
print("=" * 60)
print(f"SMOKE TEST PASSED in {elapsed:.1f}s")
print("=" * 60)
print()
print("Full pipeline is validated. Ready to run experiments:")
print("  python experiments/run_experiments.py --experiment e1_stable")
