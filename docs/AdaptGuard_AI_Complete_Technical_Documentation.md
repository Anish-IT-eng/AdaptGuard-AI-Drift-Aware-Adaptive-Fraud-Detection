# AdaptGuard AI: Drift-Aware Adaptive Fraud Detection Under Evolving Transaction Distributions

**Complete Technical Architecture, Algorithms, Implementation, and Empirical Research Documentation**

- **Project Version:** v3.0 (Phase I Verified Research Release)
- **Primary Verified Benchmark Suite:** `bench_v3_20261207` (with historical corrected reference `bench_v2_20261204` & archived baseline `bench_20261204`)
- **Platform:** Python 3.13.5 (Windows 11, SQLite MLflow Tracking, FastAPI + Streamlit, No Docker)
- **Automated Verification:** `565 passed, 1 skipped, 25 warnings` (`pytest`)

---

## Chapter 1 — Project Introduction

### 1.1 Project Title & Abstract

**AdaptGuard AI: Drift-Aware Adaptive Fraud Detection Under Evolving Transaction Distributions**

Credit-card and electronic payment fraud detection operates in an adversarial, non-stationary environment where customer habits shift seasonally and attackers continually adapt amounts, merchant targets, and attack timing. Static classifiers trained once degrade over time under concept drift, whereas always-online models updated blindly on every confirmed label suffer instability and false-positive explosions, and blind periodic calendar retraining wastes compute or deploys unvetted models.

**AdaptGuard AI** investigates whether a **drift-aware selective adaptation controller** can reduce performance degradation under evolving transaction distributions while avoiding unnecessary model updates. The implemented system integrates:
1. Causal historical feature engineering (`39` features built strictly from past windows).
2. A **three-channel drift monitor** separating immediate label-free **Data Drift** (PSI, KS, MMD) and label-free **Prediction Drift** (probability shift, entropy delta, KS, low-confidence band) from delayed label-dependent **Performance Drift** (ADWIN2 and Page-Hinkley).
3. Weighted 3-channel **Drift Fusion**, streak/fraction **Persistence Checking**, and discrete **Severity Estimation** (`NONE` to `CRITICAL`).
4. An **Adaptive Controller** governing candidate retraining (`recent_only`, `recent_historical`, `recency_weighted`), chronological inner train-tail threshold calibration (`ThresholdAlignedModel`), a multi-criterion **Validation Gate** (`PR-AUC`, `Recall`, `FPR`, latency, sample count), an auditable **Model Registry**, and post-deployment **Rollback** protection with strict pre-promotion label causality.
5. An isolated operational **Data Quality Monitor**, **MLflow** experiment tracking (`sqlite:///mlruns.db`), a 12-route **FastAPI** backend, and a 9-section **Streamlit** monitoring dashboard.

Evaluated prequentially across identical `N = 60,342` evaluation streams under a 3-day label verification delay (`bench_v3_20261207`), AdaptGuard AI eliminates false drift alarms and wasted retrains in stable traffic (`E1`: `0` alerts, `0` rejections, `0` promotions, `PR-AUC = 0.8940`), preserves sub-0.25% operational false-positive rates (`0.0002–0.0024`) across hard synthetic shifts (`E2`, `E4`, `E6`), verifies controlled rollback at transaction `#200` (`E6 Part 2`, `1.0` post-rollback recall), and achieves genuine concept-drift recovery (`E7`: `PR-AUC = 0.6290` vs. static `0.5983`, reaching `0.9807` terminal rolling PR-AUC) while transparently quantifying the conservative lag (`0.6290` vs. un-gated 7-day periodic retraining `0.7384`) introduced by hard safety gating.

### 1.2 Background & Motivation

Payment processors score millions of transactions per day under two structural constraints:
- **Severe Class Imbalance**: Genuine fraud accounts for roughly `0.84%` (`8.4` per `1,000` transactions) in baseline traffic (`0.849%` in the 60-day training stream). Accuracy is deceptive (a trivial all-negative classifier exceeds `99%` accuracy), making **Precision-Recall AUC (PR-AUC)**, Recall, Precision, FPR, F2, and asymmetric FN:FP business cost the meaningful evaluation metrics.
- **Label Delay & Non-Stationarity**: When a card transaction occurs at time `t`, its fraud label is not known at prediction time. Real fraud confirmations arrive only after cardholder disputes, chargebacks, or investigator review — modeled cleanly via a `1–7` day delayed-label buffer (default `3` days). Fraud distributions also shift due to terminal compromises, shifting ticket-size regimes, and seasonal changes.

### 1.3 Objectives, Scope & Research Question

**Central Research Question:**
> *"Can a drift-aware selective adaptation controller reduce performance degradation under evolving transaction distributions while avoiding unnecessary model updates?"*

**Specific Engineering & Research Objectives:**
1. Implement zero-leakage streaming feature engineering, prequential evaluation, and realistic delayed-label simulation.
2. Detect evolving distributions promptly across label-free and label-required monitoring channels without triggering false alarms in stable periods.
3. Gate every model update behind an out-of-sample chronological Champion-Challenger validation gate and an isolated post-deployment rollback guard.
4. Benchmark AdaptGuard AI against static, periodic, and always-online baselines using paired rolling-window statistics (`N = 602` windows, 95% bootstrap CIs, Cohen's $d_z$, Wilcoxon/t-tests) and business cost ratios.
5. Package the entire pipeline into reproducible CLI benchmarks, MLflow runs, a FastAPI service, and a Streamlit UI without Docker.

### 1.4 Key Contributions & Intended Applications

- **Causal Three-Channel Drift Architecture** uniting immediate covariate/prediction signals with delayed confirmed-error detectors.
- **Anti-Spurious Governance**: Persistence filtering, strict `Rejection != Rollback` separation, and `_post_deploy_start_time` causality preventing old champion errors from rolling back newly promoted models.
- **Honest Empirical Benchmark Suite (`E1–E7`, `Oracle`, `A0–A6`)**: Openly exposes both strengths (stable false-alarm immunity, FPR containment, `E7` concept recovery) and open Pareto/gating trade-offs (`E2/E4` Bayes overlap and `E7` conservative lag vs. periodic retraining).
- **Intended Applications**: Academic capstone/thesis evaluations, streaming ML/MLOps technical interviews, fraud risk monitoring prototypes, and drift-detection benchmarking studies.

---

## Chapter 2 — Problem Statement

### 2.1 Limitations of Traditional & Static Fraud Systems

Traditional rule-based or static batch ML pipelines train a classifier on historical window $[t_0, t_k)$ and deploy it frozen for months or quarters. Once attackers alter transaction behavior — for example switching from rare high-value card-not-present thefts (`> $220`) to repetitive low-amount fraud at compromised terminals — the feature-to-label mapping $P(Y \mid X)$ changes while old decision boundaries stay fixed. Static models keep high precision on legacy fraud signatures yet miss emerging attack waves (in `E7`, static XGBoost recall drops from `0.8906` in stable `E1` to `0.4795`, incurring Cost C1 = `19,201`).

### 2.2 Concept Drift, Data Shift & Delayed Fraud Labels

Streaming transactions exhibit intertwined shifts:
- **Covariate / Data Drift ($P(X)$ changes)**: Transaction amounts, hourly profiles, or terminal velocity frequencies shift even before labels confirm fraud.
- **Concept Drift ($P(Y \mid X)$ changes)**: Given identical observed features $X$, fraud probability rises or relocates to previously benign regions (e.g., compromised terminal small-ticket abuse).
- **Label Delay ($\Delta t_{\text{label}}$)**: If fraud confirmation takes $d = 3$ days (~6,000 transactions), supervised error monitors cannot observe errors at time $t$, and newly collected training sets remain contaminated by pre-drift regime labels for days after onset.

### 2.3 Why Periodic Retraining & Always-Online Learning Fall Short

- **Periodic Calendar Retraining (e.g., every 7 days)**: Updates mechanically even during stable distributions (`4` unnecessary retrains in `E1`), wastes retraining cycles when no drift exists, and lacks pre-deployment safety checks — blindly deploying models with high operational FPR (`0.1398` in `E2` abrupt drift, `0.1899` in `E4` recurring drift).
- **Always-Online Learning (SGD on every confirmed label)**: Overreacts to local sample noise and severe class-weighting shifts, executing `54,273` updates per 30-day evaluation stream and collapsing PR-AUC to `0.1032` (`E1`), `0.1052` (`E2`), and `0.2587` (`E7`) while driving FPR to `0.1342–0.4018`.

### 2.4 False-Positive vs. False-Negative Trade-Offs & Need for Selective Adaptation

In fraud operations, missed fraud (`FN`) incurs direct chargeback loss (`C1` ratio `10:1`), whereas false alarms (`FP`) block legitimate customer purchases, trigger costly customer-service friction, and overwhelm manual review teams. Deploying an uncalibrated retrained classifier that boosts recall from `0.16` to `0.66` at the cost of flagging `14%–40%` of honest cardholders (`FPR = 0.14–0.40`) is operationally unusable. **Selective adaptation** resolves this dilemma by adapting **only when multi-channel persistent drift is confirmed** and **only promoting candidates passing quantitative PR-AUC, recall, FPR, and latency gates**.

---

## Chapter 3 — Proposed Solution

### 3.1 The AdaptGuard AI Approach

AdaptGuard AI treats model adaptation as a **stateful, safety-gated control loop**:
1. **Monitor continuously across 3 decoupled channels**: Feature distributions (Channel 1) and predicted fraud probability distributions (Channel 2) monitor traffic immediately without labels; confirmed classification error rates (Channel 3) update only as labels exit the `DelayedLabelBuffer`.
2. **Filter noise before reacting**: `DriftOrchestrator` computes a weighted fusion score via `SeverityEstimator` and requires temporal consistency via `PersistenceChecker` (minimum consecutive detections and rolling window activation fraction) before declaring actionable drift.
3. **Train and calibrate challengers strictly causally**: When severity reaches `>= MEDIUM` and persistence holds, `CandidateTrainer` trains a challenger XGBoost model using one of three configured window strategies and performs inner chronological train-tail probability threshold calibration (`ThresholdAlignedModel`) targeting `FPR <= 0.08` without touching validation or evaluation data.
4. **Gate, register, and protect**: `ValidationGate` compares Challenger vs. Champion on a chronological `7`-day holdout slice. Failures are recorded as **Rejections** (`ModelRegistry.reject`) with zero disruption to live production. Passing challengers are **Promoted** (`ModelRegistry.promote`), `DriftOrchestrator` resets its reference baselines, and `_monitor_post_deployment` evaluates only post-promotion predictions (`pending.tx_datetime >= _post_deploy_start_time`), executing automatic **Rollback** (`ModelRegistry.rollback`) if recall drops below `0.85 * recall_floor`.

### 3.2 Strategy Comparison Matrix

| Property | Static XGBoost | Periodic (7-Day) | Always-Online SGD | AdaptGuard AI |
|---|---|---|---|---|
| **Update Trigger** | Never updates | Fixed 7-day calendar | Every confirmed label (`54,273/stream`) | Persistent multi-channel drift (`Severity >= MEDIUM`) |
| **Stable-Period Behavior (`E1`)** | Optimal (`0` updates) | `4` unnecessary retrains | Catastrophic forgetting (`PR-AUC 0.1032`) | `0` alerts, `0` retrains (`PR-AUC 0.8940`) |
| **Pre-Deploy Validation** | N/A | None (blind swap) | None (stepwise update) | 5-rule `ValidationGate` (PR-AUC, Recall, FPR, latency, min samples) |
| **Post-Deploy Rollback** | None | None | None | Automatic causal rollback if live recall degrades |
| **Operational FPR Safety** | High (`0.0002–0.0024`) | Unbounded (`0.1106–0.1899` in E2–E4) | Unbounded (`0.1342–0.5064`) | Strictly bounded (`0.0002–0.0024`) |

---

## Chapter 4 — Complete System Architecture

![AdaptGuard AI High-Level Three-Channel Architecture](../docs/architecture/fig1_high_level_architecture.png)
*Figure 4.1: High-level three-channel AdaptGuard AI architecture showing label-free vs. label-delayed monitoring, selective control, isolated operational quality checking, and API/UI observability.*

### 4.1 End-to-End 16-Stage Pipeline & Component Responsibilities

![16-Stage Component Pipeline & Causal Data Flow](../docs/architecture/fig2_detailed_pipeline_dataflow.png)
*Figure 4.2: Complete 16-stage processing pipeline from raw transaction arrival through post-deployment rollback protection.*

| Stage | Module / Class | Input | Processing | Output / Interaction |
|---|---|---|---|---|
| **1. Transaction Stream** | `src/data/loader.py`, `experiments/streaming_runner.py` | Raw/parquet chronological DataFrame | Streams rows sorted strictly by `TX_DATETIME` (`no shuffling`) | Single transaction `row` / batch slice at clock `timestamp` |
| **2. Data Processing** | `DataValidator` (`src/data/validator.py`) | Raw DataFrame | Checks required columns, nulls, non-positive amounts, timestamps, duplicate IDs, binary labels | Cleaned sorted DataFrame + audit summary |
| **3. Historical Features** | `src/features/engineering.py` | Validated chronological DataFrame | Builds `39` causal time, customer, terminal, and velocity features (`shift(1)` / prior rolling) | Feature matrix `X` (`39` cols) |
| **4. Champion XGBoost** | `ModelRegistry.get_production_model()` | Transaction feature vector `X_t` | Computes fraud probability `P(y=1 \| X_t)` and binary decision (`prob >= 0.5`) before label known | `(y_pred, y_prob)` |
| **5. Prediction Buffer** | `DelayedLabelBuffer` (`src/adaptation/delayed_labels.py`) | `(tx_id, tx_dt, y_true, y_pred, y_prob, features)` | Enqueues into min-heap keyed by `release_time = tx_dt + timedelta(days=delay_days)` | Released `PendingLabel` objects once `clock >= release_time` |
| **6. Three-Channel Monitoring** | `DataDriftMonitor`, `PredictionDriftMonitor`, `PerformanceDriftMonitor` | Ch1: 7d feature window (`31` cols); Ch2: `y_prob`; Ch3: `(y_true, y_pred)` | Computes PSI/KS/MMD (Ch1), score mean/entropy/KS (Ch2), ADWIN2 + Page-Hinkley (Ch3) | `DataDriftResult`, `PredictionDriftResult`, `PerfDriftResult` |
| **7. Drift Fusion** | `DriftOrchestrator._fuse_and_assess()` | Latest 3-channel results | Normalizes and weights signals (`0.27` PSI + `0.27` err + `0.18` ADWIN + `0.13` pred + `0.10` PH + `0.05` trend) | Composite score in `[0.0, 1.0]` |
| **8. Persistence Checker** | `PersistenceChecker` (`src/drift/persistence.py`) | Binary channel alert flags per step | Evaluates sliding history consecutive streak & activation fraction per channel | `PersistenceState` (`any_persistent`, `all_persistent`) |
| **9. Severity Estimation** | `SeverityEstimator` (`src/drift/severity.py`) | Channel stats + `PersistenceState` | Maps signals to discrete severity `NONE (0)` .. `CRITICAL (4)` | `SeverityAssessment` |
| **10. Adaptive Controller** | `AdaptiveController` (`src/adaptation/controller.py`) | `DriftStep`, confirmed deque `_confirmed_buffer` | Triggers cycle only when `severity >= MEDIUM` and persistent (cooldown enforced via detector resets) | Decision `train` or `monitor`; starts `DecisionTrace` |
| **11. Challenger Training** | `CandidateTrainer` (`src/adaptation/candidate.py`) | Confirmed buffer split cleanly into train & 7d val | Adapts `scale_pos_weight`, runs inner train-tail threshold calibration (`ThresholdAlignedModel`), fits XGBoost | Registered candidate `v_(k+1)` |
| **12. Validation Gate** | `ValidationGate` (`src/adaptation/candidate.py`) | Champion `v_k`, Challenger `v_(k+1)`, `(X_val, y_val)` | Checks `min_val_samples >= 50`, `PR-AUC gain >= 0.005`, `Recall >= 0.60`, `FPR <= 0.10`, `latency <= 50 ms` | `ValidationResult` (`gate_passed`, reasons) |
| **13. Model Registry** | `ModelRegistry` (`src/models/registry.py`) | Fitted model + metadata + train dates | Persists joblib artifact + atomic JSON index `registry_index.json`; caches live champion in RAM | Version ID + audit record |
| **14. Promotion / Rejection** | `AdaptiveController` + `ModelRegistry` | `ValidationResult` | `FAIL -> reject()` (`v_k` unchanged); `PASS -> promote()` + reset all 3 drift channels | Updated production pointer + `LifecycleEvent` |
| **15. Post-Deployment Monitor** | `AdaptiveController._monitor_post_deployment` | Released `PendingLabel` | Buffers `>= 200` confirmed predictions with **`pending.tx_datetime >= _post_deploy_start_time`** & `>= 3` frauds | Post-deploy recall check (`0.85 * recall_floor`) |
| **16. Rollback Guard** | `ModelRegistry.rollback()` | Post-deploy recall `< 0.51` | Marks current model `rolled_back`, restores previous production `v_k`, resets channels | Restored stable version + `ROLLBACK` event |

### 4.2 Model Lifecycle & API/Dashboard Architecture

![Model Lifecycle & Rollback State Machine](../docs/architecture/fig3_model_lifecycle_rollback.png)
*Figure 4.3: Auditable lifecycle transitions separating pre-deployment Rejection from post-deployment Rollback.*

![FastAPI & 9-Page Streamlit Architecture](../docs/architecture/fig4_api_dashboard_architecture.png)
*Figure 4.4: Serving and observability topology linking live FastAPI telemetry, benchmark archives, MLflow SQLite tracking, and the 9-section Streamlit UI.*

---

## Chapter 5 — Dataset and Data Processing

### 5.1 Synthetic Fraud Simulation & Drift Regimes

All experiments use deterministic synthetic transaction generation (`src/data/simulator.py`, `random_state = 42`, `start_date = "2023-01-01"`) modeled after the ULB/Worldline Fraud Detection Handbook. Note that earlier draft documentation cited full-handbook scale (`5,000` customers / `183` days); inspection of `configs/config.yaml`, `reproducibility_metadata.json`, and all parquet datasets confirms the verified benchmark scale:
- **Configured Scale**: `1,000` customers, `2,000` terminals, `90` days (`2023-01-01 00:00:29` to `2023-03-31 23:58:39`).
- **Baseline Transaction Count**: **`181,462`** rows across **`46`** columns (`39` model features + `7` metadata/label columns: `TX_DATETIME`, `CUSTOMER_ID`, `TERMINAL_ID`, `TX_AMOUNT`, `TRANSACTION_ID`, `TX_FRAUD`, `TX_FRAUD_SCENARIO`, plus `TX_DRIFT_INJECTED`).
- **Base Fraud Scenarios (`add_fraud_labels`)**:
  - **Scenario 1**: High-amount fraud (`TX_AMOUNT > 220`).
  - **Scenario 2**: Compromised terminal windows (random 2 terminals/day flagged fraudulent for 28 days).
  - **Scenario 3**: Compromised customer spending bursts (random 3 customers/day have 1/3 transactions inflated 5x over 14 days).
- **Controlled Drift Injection Regimes**:
  - **`inject_abrupt_drift` (Scenario 4, `drift_day = 70`)**: Selects `20%` of terminals after day `70`, injecting uniform low-amount fraud (`TX_AMOUNT < 30`) — `2,256` added fraud rows (`40,238` drift-marked eval rows, eval fraud rate rising from `0.85%` to `4.587%`). Because uniform `< $30` fraud has zero extra distinguishing covariates against `33.98%` benign `< $30` traffic, it induces an empirical `~17.2%` Bayes FPR floor at `60%` recall.
  - **`inject_gradual_drift` (Scenario 5, `days 60–90`)**: Smooth logistic ramp over the 30-day eval window adding `852` fraud rows (`bench_v2_20261204`).
  - **`inject_concept_drift` (Scenario 6, `E7`, `drift_day = 70`)**: Deterministic compromised-terminal amount/pattern shift adding **`3,175` Scenario 6 fraud rows** (`3,687` total eval frauds = `6.110%` eval fraud rate across `60,342` eval rows).

### 5.2 Chronological Splits & Leakage-Free Feature Engineering

- **Zero-Shuffling Policy**: All data splitting (`src/data/loader.py::chronological_split`) uses strict timestamp thresholds (`train_days = 60`: days `0–59` = **`121,120`** rows with `1,028` frauds [`0.849%`]; `eval_start = 60`: days `60–89` = **`60,342`** rows).
- **Historical Feature Construction (`src/features/engineering.py`)**: All `39` engineered features satisfy `feature_information_time < transaction_time`:
  - *Time/Calendar (`7`)*: `TX_HOUR`, `TX_DAY`, `TX_DAY_OF_WEEK`, `TX_IS_WEEKEND`, `TX_MONTH`, `TX_DAY_OF_YEAR`, `TX_TIME_SINCE_PREV` (`groupby("CUSTOMER_ID")["TX_DATETIME"].shift(1)`).
  - *Customer Behavioral (`13`)*: `NB_TX`, `AVG_AMOUNT`, `STD_AMOUNT`, `SUM_AMOUNT` over `[1, 7, 30]` days strictly before current transaction (`add_customer_features_fast` via sliding time-window `searchsorted`/cumsum) + `CUSTOMER_AMOUNT_DEVIATION`.
  - *Terminal Behavioral (`10`)*: `NB_TX`, `AVG_AMOUNT`, `FRAUD_RATE` over `[1, 7, 30]` days (`shift(1)` lagged to prevent current-label target leakage) + `TERMINAL_AMOUNT_DEVIATION`. Note `add_terminal_features` computes terminal fraud history over shifted rows; benchmark delayed-label online training omits unobserved post-delay frauds.
  - *Short-Horizon Velocity (`8`)*: `VELOCITY_NB_TX_*` and `VELOCITY_SUM_AMOUNT_*` over `[5min, 10min, 60min, 24h]` strictly prior windows.
  - *Raw Amount (`1`)*: `TX_AMOUNT`.

---

## Chapter 6 — Every Feature and Module Explained

Below are individual engineering specifications for all `27` verified system features and modules across `src/`, `api/`, `dashboard/`, `experiments/`, and `scripts/`.

### 6.1 Transaction Stream Generation & Replay
- **What & Why**: `src/data/simulator.py` and `src/data/loader.py` produce and replay deterministic payment streams (`random_state=42`) so drift onset timestamps are known exactly for delay measurement.
- **How**: Simulates customer/terminal profiles, transaction timestamps, and Scenarios 1–6; `load_processed` & `chronological_split` enforce `TX_DATETIME` ordering.
- **Limitation**: `1,000` customers / `90` days is smaller than real enterprise payment networks.

### 6.2 Historical Feature Engineering
- **What & Why**: Transforms 6 raw fields into `39` behavioral, temporal, terminal-risk, and velocity signals without future leakage (`src/features/engineering.py`).
- **Implementation**: `build_features(df, use_fast_customer_features=True)` vectorizes rolling sums and counts using `shift(1)` and time-delta bounds.

### 6.3 Champion XGBoost Model
- **What & Why**: Gradient-boosted tree binary classifier (`src/models/baseline.py::build_xgboost`) calibrated for tabular fraud detection (`n_estimators=300`, `max_depth=6`, `lr=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `eval_metric="aucpr"`, `early_stopping_rounds=30`).
- **Imbalance Handling**: Dynamic `scale_pos_weight = (n_neg / max(n_pos, 1))` computed from `y_train` only (`~116.8` on initial 60d training split).

### 6.4 Prediction Buffer & Delayed-Label Mechanism
- **What & Why**: `PendingLabel` and `DelayedLabelBuffer` (`src/adaptation/delayed_labels.py`) simulate the realistic `0/1/3/7`-day verification lag between scoring a transaction and learning its ground-truth fraud status.
- **Implementation**: Uses an $O(\log N)$ Python `heapq` keyed by `(release_time, seq)` so streaming over 60,342 rows remains sub-second while guaranteeing `y_true` never leaks before `tx_datetime + timedelta(days=delay_days)`.

### 6.5 Data Drift Detection — PSI, KS, MMD (Channel 1)
- **What & Why**: `PSIMonitor`, `KSMonitor`, `MMDMonitor`, and `DataDriftMonitor` (`src/drift/data_monitor.py`) detect input covariate shifts immediately on arrival without labels.
- **Phase H Corrections**: `PSIMonitor.set_reference` applies unit-centered discrete bins when unique values $\le 12$ and integer-valued (preventing `TX_DAY_OF_WEEK` bin collapse); `DriftOrchestrator` slices `reference_df` to trailing `30` days (`60,463` rows) and excludes `calendar_features` (`3`) + `warmup_horizon_features` (`5`), leaving `31/39` stationary monitored features. `streaming_runner.py` slices the current batch to `7` days via `np.searchsorted`.

### 6.6 Prediction Drift Detection (Channel 2)
- **What & Why**: `PredictionDriftMonitor` (`src/drift/prediction_monitor.py`) monitors the champion's output probability distribution (`window_size=500`, `reference_size=1000`) immediately upon every prediction, requiring zero labels.
- **Signals Tracked**: Mean score shift (`>= 0.08`), binary Shannon entropy delta (`>= 0.15`), two-sample KS p-value (`< 0.05`), and low-confidence uncertainty band `[0.30, 0.70]` fraction (`>= 0.40`).

### 6.7 Performance Drift Detection — ADWIN & Page-Hinkley (Channel 3)
- **What & Why**: `PerformanceDriftMonitor`, `ADWINMonitor`, `_PurePythonADWIN`, and `PageHinkleyMonitor` (`src/drift/perf_monitor.py`) detect statistically significant increases in confirmed prediction error rates `|y_true - y_pred|` once delayed labels arrive.
- **Windows Environment Note**: When native `river._river_rust` DLL is blocked by Windows Application Control, `ADWINMonitor` transparently activates `_PurePythonADWIN` (exponential bucket compression, `delta=0.002`).

### 6.8 Data Quality Monitoring (Decoupled Operational Path)
- **What & Why**: `DataQualityMonitor` and `DataQualityResult` (`src/data/quality_monitor.py`) run independent batch checks (`batch_size=1000`) for schema completeness, missing fraction (`<= 0.05`), duplicate `TRANSACTION_ID`s, amount bounds (`<= 50,000` & `> 0`), chronological timestamps, binary label integrity, and rolling confirmed fraud-rate envelope `[0.001, 0.20]`.
- **Invariant**: Strictly operational — never inputs into `DriftOrchestrator`, `PersistenceChecker`, or `SeverityEstimator`.

### 6.9 Drift Fusion, Persistence Checking & Severity Classification
- **Fusion (`src/drift/severity.py`)**: Computes weighted composite score combining Ch1, Ch2, and Ch3 with weights summing to `1.00`: `0.27` PSI + `0.27` Error Rate + `0.18` ADWIN + `0.13` Prediction + `0.10` Page-Hinkley + `0.05` Error Trend.
- **Persistence (`src/drift/persistence.py`)**: Suppresses single-batch transient spikes via per-channel sliding histories: Data (`5`-step window, `2` consecutive or `>= 40%`), Prediction (`5`-step, `2` consecutive or `>= 40%`), Performance (`3`-step, `1` consecutive or `>= 33%`).
- **Severity (`SeverityLevel`)**: Assigns `NONE (0)`, `LOW (1)`, `MEDIUM (2)`, `HIGH (3)`, or `CRITICAL (4)`.

### 6.10 Adaptive Controller
- **What & Why**: `AdaptiveController` (`src/adaptation/controller.py`) coordinates prediction, Channel 2 score updates, delayed label release, Channel 3 updates, drift-triggered adaptation (`severity >= MEDIUM` & persistent), gate validation, channel resets, post-deployment monitoring, lifecycle logging, and timeline emission.

### 6.11 Challenger Training Strategies & Threshold Calibration
- **Training Strategies (`CandidateTrainer` in `src/adaptation/candidate.py`)**:
  1. `RECENT_ONLY` *(default)*: Last `14` days of confirmed labels.
  2. `RECENT_HISTORICAL`: Recent `14` days + class-stratified sample (`2,000` rows) from earlier history to curb catastrophic forgetting.
  3. `RECENCY_WEIGHTED`: Full confirmed history weighted exponentially (`sample_weight = exp(-ln(2) * age_days / halflife_days)`, `halflife = 14d`).
- **Threshold Calibration (`ThresholdAlignedModel`)**: Uses a strictly internal chronological `75%/25%` split of `X_train` (`>= 400` rows, `>= 15` positives, `>= 50` negatives in tail) to sweep `t in linspace(0.05, 0.85, 33)`, picking the `F2`-maximizing cutoff with train-tail `FPR <= 0.08`, and remapping scores piecewise linearly around `0.5` so PR-AUC ranking stays exact while `prob >= 0.5` respects FPR bounds.

### 6.12 Validation Gate
- **What & Why**: `ValidationGate` (`src/adaptation/candidate.py`) evaluates Challenger vs. Champion on the trailing `validation_window_days = 7` slice of confirmed labels before deployment is allowed. Rejects any candidate failing `n_val >= 50`, `cand_pr_auc - prod_pr_auc >= 0.005`, `recall >= 0.60`, `fpr <= 0.10`, or `latency <= 50 ms`.

### 6.13 Model Registry, Promotion/Rejection, Post-Deploy Monitoring & Rollback
- **Registry (`ModelRegistry`, `src/models/registry.py`)**: Persists `.joblib` models + atomic `registry_index.json` (`production`, `candidate`, `archived`, `rolled_back`) with an in-memory champion cache. `experiments/streaming_runner.py` clears stale per-run registry directories (`shutil.rmtree(m_dir)`) when starting non-resumed runs.
- **Promotion vs Rejection**: Failed gates invoke `reject()` (`archived`, `rejected_count += 1`, champion untouched); passed gates invoke `promote()`, reset all 3 drift channels, and record `_post_deploy_start_time = _current_stream_time`.
- **Post-Deployment Monitor & Rollback (`_monitor_post_deployment`)**: Evaluates `>= 200` confirmed predictions (`>= 3` frauds) satisfying **`pending.tx_datetime >= _post_deploy_start_time`**. If recall `< 0.85 * recall_floor (0.51)`, `registry.rollback()` restores the prior champion and resets drift monitors.

### 6.14 Event/Recovery Timeline, MLflow, API, Dashboard, Config & Logging
- **Timeline (`src/evaluation/timeline.py`)**: Records 8 stages (`onset -> detection -> persistence -> decision -> training -> validation -> promotion/rejection -> recovery`) and `RecoveryAnalysis` (`within ±0.02` of pre-drift PR-AUC = full recovery).
- **Lifecycle Audit (`src/adaptation/lifecycle.py`)**: Immutable `LifecycleEventLog`, `DecisionTrace`, and `AdaptationCostTracker`.
- **MLflow Tracking (`src/utils/mlflow_tracker.py`)**: Logs params, metrics, JSON comparisons, and CSV summaries to `sqlite:///mlruns.db`.
- **FastAPI & Streamlit (`api/main.py`, `dashboard/*.py`)**: 12 REST endpoints and a 9-page dark-themed dashboard (`Overview`, `Live Fraud Monitoring`, `Drift Detection`, `Adaptive Learning`, `Model Performance`, `Recovery & Events`, `Data Quality`, `Project Documentation`, `How This Project Works`).
- **Configuration & Logging (`src/utils/config.py`, `src/utils/logger.py`)**: Validates YAML schemas, fusion weight sums (`1.00`), and rotating UTF-8 logs under `logs/`.

---

## Chapter 7 — Algorithms and Technical Concepts

1. **Concept, Data, Prediction & Performance Drift**: Data drift alters $P(X)$; Concept drift alters $P(Y \mid X)$; Prediction drift monitors shifts in $\hat{p} = f_\theta(X)$; Performance drift tracks error indicators $e_t = \mathbf{1}[y_t \neq \hat{y}_t]$ once delayed labels arrive.
2. **Population Stability Index (PSI)**: Across quantile/unit bins $i = 1 \dots B$ comparing baseline fraction $q_i$ to current fraction $p_i$ (clipped by $\epsilon = 10^{-4}$):
   $$\text{PSI} = \sum_{i=1}^{B} (p_i - q_i) \ln\left(\frac{p_i}{q_i}\right)$$
   Configured thresholds: `< 0.10` stable, `0.10–0.20` warning, `>= 0.20` alert.
3. **Two-Sample Kolmogorov–Smirnov (KS) Test**: $D = \sup_x |F_{\text{ref}}(x) - F_{\text{cur}}(x)|$ testing whether two continuous samples come from the same distribution ($\alpha = 0.05$).
4. **Maximum Mean Discrepancy (MMD)**: Kernel two-sample distance in an RBF RKHS ($\text{MMD}^2(X,Y) = \frac{1}{n^2}\sum k(x_i,x_j) + \frac{1}{m^2}\sum k(y_i,y_j) - \frac{2}{nm}\sum k(x_i,y_j)$) evaluated with permutation testing (`100` permutations).
5. **ADWIN2 (Adaptive Windowing)**: Maintains variable-length compressed error buckets; splits window $W$ into $W_0, W_1$ whenever $|\hat{\mu}_{W_0} - \hat{\mu}_{W_1}| > \epsilon_{\text{cut}}$ based on Hoeffding bounds parameterized by `delta = 0.002`.
6. **Page-Hinkley Test**: Sequential cumulative change detector over residuals $m_T = \sum_{t=1}^T (e_t - \bar{e}_t - \delta)$ firing when $M_T - m_T > \lambda$ (`threshold = 50`, `alpha = 0.9999`).
7. **XGBoost Objective & Imbalance Weight**: Additive trees minimizing class-weighted binary log-loss regularized by $\Omega(f_k) = \gamma T + \frac{1}{2}\lambda \|w\|^2$, scaling positive gradients by `scale_pos_weight`.
8. **Classification & Ranking Metrics**:
   - $\text{Precision} = \frac{TP}{TP + FP}$, $\text{Recall} = \frac{TP}{TP + FN}$, $\text{FPR} = \frac{FP}{FP + TN}$
   - $F_\beta = (1 + \beta^2) \frac{\text{Precision} \cdot \text{Recall}}{\beta^2 \cdot \text{Precision} + \text{Recall}}$ ($F_1$ uses $\beta=1$; $F_2$ uses $\beta=2$, weighting Recall $2\times$ higher than Precision).
   - **PR-AUC**: Area under the Precision–Recall curve (`average_precision_score`), threshold-independent and robust under `< 1%` fraud prevalence.
   - **Business Cost**: $\text{Cost} = FN \cdot c_{FN} + FP \cdot c_{FP}$ across ratios `C1 = 10:1`, `C2 = 5:1`, `C3 = 2:1`.
9. **Statistical Significance & Effect Size (`src/evaluation/statistical.py`)**: Paired differences $d_w = \text{PR-AUC}_{\text{AG},w} - \text{PR-AUC}_{\text{Base},w}$ across `N = 602` rolling windows yield 95% bootstrap confidence intervals (`1,000` resamples), Wilcoxon signed-rank & paired t-test $p$-values, and paired Cohen's $d_z = \bar{d} / s_d$ (`< 0.2` negligible, `0.2–0.5` small, `0.5–0.8` medium, `>= 0.8` large).


---

## Chapter 8 — API and User Interface

### 8.1 FastAPI Backend Architecture (`api/main.py`)

The backend serves real-time fraud scoring, monitoring telemetry, and research control actions via FastAPI (`version="1.0.0"`, `uvicorn` on `127.0.0.1:8000`) with Pydantic schemas, CORS middleware, and automatic startup initialization in `lifespan`:
- **Startup Discovery & Isolation**: Loads `ModelRegistry(models_dir="models")`; if top-level `models/registry_index.json` is absent outside `pytest`, copies persisted benchmark registry artifacts (`models/e7_concept_drift_adaptguard_bench_v3_20261207/` or `e1_stable_...`) into an isolated temporary runtime registry directory so demo actions never mutate benchmark files. Initializes `AdaptiveController` with the champion model, `XGBClassifier` factory, and trailing `2,000` reference rows from `transactions_concept_d70.parquet`.
- **Live Feature Alignment (`POST /predict`)**: Derives calendar fields (`TX_AMOUNT`, `TX_HOUR`, `TX_DAY`, `TX_DAY_OF_WEEK`, `TX_IS_WEEKEND`, `TX_MONTH`, `TX_DAY_OF_YEAR`, `TX_TIME_SINCE_PREV`) from request metadata, merges optional `request.features` JSON overrides, aligns columns strictly to the active champion's `feature_names_in_` (`39` features, defaulting missing historical counters to `0.0`), records inference latency, and feeds the predicted fraud probability into Channel 2 (`update_prediction_score`).
- **Error Handling**: Returns explicit `HTTP 503` when `registry`/`controller` is absent, `HTTP 500` on inference/model errors, and `HTTP 400` on invalid rollback attempts (`No previous production model found`).

### 8.2 Streamlit Monitoring Dashboard (`dashboard/app.py`)

The frontend is a dark-themed, modular 9-section Streamlit web application (`http://localhost:8501`) using `@st.cache_data(ttl=60)` artifact loaders (`dashboard/data_loader.py`), reusable CSS/Plotly helpers (`dashboard/ui_theme.py`), and educational walkthrough views (`dashboard/pages_guide.py`):
1. **Overview**: Live `/health`, `/model`, `/drift`, `/drift/channels`, and `/metrics` KPI cards alongside verified `bench_v3_20261207` summary metrics.
2. **Live Fraud Monitoring**: Interactive `POST /predict` transaction scoring form, optional ground-truth match tracker, live probability chart, and request table.
3. **Drift Detection**: Label-free Channel 1 & Channel 2 cards separated from delayed label-dependent Channel 3, live severity/persistence banner, verified `timeline_summary.csv`, and `E7` rolling PR-AUC curve.
4. **Adaptive Learning**: Active strategy & gate thresholds, live `/history`, `E7` candidate evaluation inspector (`v1`–`v8` from `registry_index.json`), and `bench_v2_20261204` ablation table.
5. **Model Performance**: Benchmark suite selector (`bench_v3_20261207`, `bench_v2_20261204`, `bench_20261204`), metric bar plots, historical rolling curves, and paired bootstrap effect sizes.
6. **Recovery & Events**: Live 8-stage `GET /timeline`, state-filterable `GET /events`, verified `E6 Part 2` rollback evidence, and `cost_summary.csv`.
7. **Data Quality**: Live `GET /quality` integrity errors vs. statistical warnings (`7` dimension PASS/FAIL cards) plus archived `bench_v3_20261207` batch quality summaries.
8. **Project Documentation** & **9. How This Project Works**: Architecture, workflow, suite coverage, verified findings, limitations, and setup commands.

*(Safety Guarantee: `fetch_api` returns defaults cleanly on HTTP error/offline states, and `post_api` surfaces real HTTP error codes so `/adapt` and `/rollback` buttons never display success upon failure.)*

---

## Chapter 9 — Experimental Design and Benchmarking

### 9.1 Baselines & Prequential Protocol

Every experiment evaluates four systems across the exact same `N = 60,342` evaluation transactions (`days 60–89`, `delay_days = 3` default -> `N_Confirmed = 54,273`):
1. **Static XGBoost**: Trained once on `days 0–59` (`121,120` rows); never updated.
2. **Periodic Retraining (7-day)**: Retrains every `7` days on an expanding confirmed buffer (`4` retrains/stream) without validation gating.
3. **Always-Online SGD**: Standard-scaled `SGDClassifier(loss="log_loss", class_weight="balanced")` updating on every confirmed label (`54,273` updates).
4. **AdaptGuard AI**: Drift-gated selective adaptation with `ValidationGate` and causal rollback monitoring.

### 9.2 Benchmark Suite Provenance (E1–E7, Oracle & Ablations)

To preserve historical validity and runtime reproducibility, three separate benchmark directories exist under `results/`:

| Experiment | Drift Mechanism | Suite `bench_20261204` (Original) | Suite `bench_v2_20261204` (Corrected) | Suite `bench_v3_20261207` (Latest Phase H–I) |
|---|---|---|---|---|
| **E1 Stable** | None (baseline stationary stream) | Included | Included | **Included** |
| **E2 Abrupt** | Scenario 4 uniform `< $30` (`day 70`) | Included (`day 90` bug) | Included | **Included** |
| **E3 Gradual** | Scenario 5 ramp (`days 60–90`) | Included | **Included** | *Verified in v2* |
| **E4 Recurring** | Scenario 4 repeated (`days 68 + 79`) | Included | Included | **Included** |
| **E5 Delayed** | Delays `0 / 1 / 3 / 7` days (`day 70`) | Included | **Included** | *Verified in v2* |
| **E6 Safety** | Streaming gate + Part 2 live rollback (`tx #200`) | Included | Included | **Included** |
| **E7 Concept Drift** | Scenario 6 learnable terminal shift (`day 70`) | N/A | N/A | **Included (Added Phase H)** |
| **Oracle & A0–A6** | `0d` delay upper bound & 7 component ablations | Included | **Included** | *Verified in v2* |

---

## Chapter 10 — Experimental Results and Analysis

### 10.1 Primary Benchmark Comparison (`results/bench_v3_20261207/cross_experiment_summary.csv`)

![Bench v3 Performance vs FPR Comparison](../docs/architecture/fig6_bench_v3_comparison.png)
*Figure 10.1: Full-stream PR-AUC and False Positive Rate across all verified `bench_v3_20261207` experiments (`N = 60,342`, `delay = 3d`).*

| Experiment | Model | PR-AUC | ROC-AUC | Recall | Precision | F2 | FPR | Cost C1 | Adapt / Rej / Rollback | Runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| **E1 Stable** (`none`) | `static_xgboost` | 0.8940 | 0.9497 | 0.8906 | 0.9744 | 0.9062 | 0.0002 | 572 | 0 / 0 / 0 | 5.95 |
| **E1 Stable** (`none`) | `periodic_7d` | 0.8910 | 0.9440 | 0.8887 | 0.9891 | 0.9071 | 0.0001 | 575 | 4 / 0 / 0 | 9.24 |
| **E1 Stable** (`none`) | `always_online` | 0.1032 | 0.9136 | 0.8906 | 0.0537 | 0.2164 | 0.1342 | 8,590 | 54,273 / 0 / 0 | 58.13 |
| **E1 Stable** (`none`) | **`adaptguard_ai`** | **0.8940** | **0.9497** | **0.8906** | **0.9744** | **0.9062** | **0.0002** | **572** | **0 / 0 / 0** | **20.74** |
| **E2 Abrupt** (`day 70`) | `static_xgboost` | 0.2419 | 0.6428 | 0.1647 | 0.8889 | 0.1968 | 0.0010 | 23,177 | 0 / 0 / 0 | 5.90 |
| **E2 Abrupt** (`day 70`) | `periodic_7d` | **0.3224** | 0.7507 | 0.6647 | 0.1860 | 0.4389 | 0.1398 | 17,330 | 4 / 0 / 0 | 9.70 |
| **E2 Abrupt** (`day 70`) | `always_online` | 0.1052 | 0.7573 | 0.8158 | 0.0911 | 0.3148 | 0.3914 | 27,636 | 54,273 / 0 / 0 | 60.98 |
| **E2 Abrupt** (`day 70`) | **`adaptguard_ai`** | 0.2419 | 0.6428 | 0.1647 | **0.8889** | 0.1968 | **0.0010** | 23,177 | 0 / **5** / 0 | 28.80 |
| **E4 Recurring** (`d68+79`) | `static_xgboost` | 0.2115 | 0.6085 | 0.1185 | 0.7723 | 0.1427 | 0.0024 | 34,195 | 0 / 0 / 0 | 5.76 |
| **E4 Recurring** (`d68+79`) | `periodic_7d` | **0.3662** | 0.8645 | 0.8755 | 0.2398 | 0.5721 | 0.1899 | 15,537 | 4 / 0 / 0 | 9.10 |
| **E4 Recurring** (`d68+79`) | `always_online` | 0.1459 | 0.7766 | 0.8561 | 0.1272 | 0.3990 | 0.4018 | 28,252 | 54,273 / 0 / 0 | 62.33 |
| **E4 Recurring** (`d68+79`) | **`adaptguard_ai`** | 0.2115 | 0.6085 | 0.1185 | **0.7723** | 0.1427 | **0.0024** | 34,195 | 0 / **8** / 0 | 35.33 |
| **E6 Safety** (`day 70`) | `static_xgboost` | 0.2419 | 0.6428 | 0.1647 | 0.8889 | 0.1968 | 0.0010 | 23,177 | 0 / 0 / 0 | 5.69 |
| **E6 Safety** (`day 70`) | **`adaptguard_ai`** | 0.2419 | 0.6428 | 0.1647 | **0.8889** | 0.1968 | **0.0010** | 23,177 | 0 / **5** / **0 (Part 2: 1)** | 29.77 |
| **E7 Concept** (`day 70`) | `static_xgboost` | 0.5983 | 0.7389 | 0.4795 | **0.9938** | 0.5349 | 0.0002 | 19,201 | 0 / 0 / 0 | 5.61 |
| **E7 Concept** (`day 70`) | `periodic_7d` | **0.7384** | 0.8491 | 0.6989 | 0.9684 | 0.7401 | 0.0015 | 11,184 | 4 / 0 / 0 | 9.62 |
| **E7 Concept** (`day 70`) | `always_online` | 0.2587 | 0.8683 | 0.8725 | 0.1898 | 0.5075 | 0.2424 | 18,431 | 54,273 / 0 / 0 | 63.60 |
| **E7 Concept** (`day 70`) | **`adaptguard_ai`** | **0.6290** | 0.7909 | 0.5186 | 0.9603 | 0.5711 | **0.0014** | **17,829** | **1 / 6 / 0** | 73.87 |

### 10.2 Paired Statistical Effect Sizes (`bench_v3_20261207/effect_size_table.csv`, `N_Windows = 602`)

| Experiment | Comparison (`Baseline` vs `AdaptGuard AI`) | Mean Diff | 95% Bootstrap CI | Cohen's $d_z$ | Magnitude & Direction | Wilcoxon $p$ |
|---|---|---|---|---|---|---|
| `e1_stable` | `periodic_7d` vs `adaptguard_ai` | `+0.0017` | `[-0.0004, +0.0036]` | `+0.0713` | negligible (`favors_b`) | `0.0552` |
| `e1_stable` | `always_online` vs `adaptguard_ai` | `+0.7250` | `[+0.7135, +0.7362]` | `+5.0816` | **large (`favors_b`)** | `< 0.0001` |
| `e2_abrupt` | `periodic_7d` vs `adaptguard_ai` | `-0.0300` | `[-0.0341, -0.0257]` | `-0.5433` | medium (`favors_a`) | `< 0.0001` |
| `e2_abrupt` | `always_online` vs `adaptguard_ai` | `+0.3173` | `[+0.2929, +0.3427]` | `+1.0214` | **large (`favors_b`)** | `< 0.0001` |
| `e4_recurring` | `periodic_7d` vs `adaptguard_ai` | `-0.0777` | `[-0.0836, -0.0721]` | `-1.0617` | large (`favors_a`) | `< 0.0001` |
| `e4_recurring` | `always_online` vs `adaptguard_ai` | `+0.2538` | `[+0.2301, +0.2785]` | `+0.7989` | **medium (`favors_b`)** | `< 0.0001` |
| `e7_concept_drift` | `static_xgboost` vs `adaptguard_ai` | `+0.0159` | `[+0.0129, +0.0189]` | `+0.4228` | **small (`favors_b`)** | `< 0.0001` |
| `e7_concept_drift` | `periodic_7d` vs `adaptguard_ai` | `-0.0961` | `[-0.1072, -0.0856]` | `-0.7058` | **medium (`favors_a`)** | `< 0.0001` |
| `e7_concept_drift` | `always_online` vs `adaptguard_ai` | `+0.4072` | `[+0.3843, +0.4311]` | `+1.3800` | **large (`favors_b`)** | `< 0.0001` |

### 10.3 Interpretation of Verified Findings & Honest `E7` Analysis

![E7 Concept Drift Rolling PR-AUC Recovery](../docs/architecture/fig5_e7_rolling_recovery.png)
*Figure 10.2: Chronological `E7 Concept Drift` rolling-window PR-AUC trajectory (`N = 602` windows) from `e7_concept_drift_comparison.json`.*

1. **`E1 Stable` — Zero False Alerts & Zero Unnecessary Updates**: Aligning 7d PSI batches, discrete weekday bins, trailing 30d reference, and warmup exclusions eliminated every false alarm from `v2` (`PSI max = 0.0985–0.1253`, `0` alerts, `0` trainings, `0` rejections, `0` promotions, `0` rollbacks, `PR-AUC = 0.8940`, `Cost C1 = 572`).
2. **`E2` & `E4` — FPR Safety Protection vs. Recall Sacrificed**: Under uniform `< $30` Scenario 4 drift (`~17.2%` Bayes FPR floor at `60%` recall), train-tail calibration in `E2` constrained challenger `v6` FPR to `0.0805 <= 0.10` (vs. `0.1976` in uncalibrated `v2`), exposing `Recall = 0.3102 < 0.60`. `ValidationGate` rejected `5` candidates in `E2` and `8` in `E4`, protecting live FPR (`0.0010` / `0.0024`) while `periodic_7d` (`FPR 0.1398–0.1899`) and `always_online` (`0.3914–0.4018`) flooded operations with false alarms. In `bench_v2_20261204` (`A4_No_ValidationGate`), bypassing the gate lifted `E2` PR-AUC from `0.2419` to `0.2755` (`Recall = 0.2504`, `FPR = 0.02583`).
3. **`E6` — Gate Protection + Controlled Rollback**: Part 1 blocked all `5` unsafe challengers (`rollback_count = 0`); Part 2 promoted broken dummy model `v2` and verified rollback at transaction **`#200`**, restoring `v1` and achieving `1.0` post-rollback recall over the following `2,000` transactions.
4. **`E7` — Genuine Recovery vs. Conservative Delay (`0.6290` vs. `0.5983` Static vs. `0.7384` Periodic)**:
   - **Overall vs Rolling PR-AUC**: `adaptguard_ai` improves overall full-stream PR-AUC over `static_xgboost` (`0.6290` vs. `0.5983`, `+0.0306`; Cost C1 drops `19,201 -> 17,829`). Crucially, rolling-window PR-AUC separates pre-promotion lag from post-promotion performance: once `v7` promoted at **`day 24` (`2023-03-26`)**, rolling PR-AUC jumped from `0.8014` (`idx=480`) to **`0.9960`** (`idx=520`) and closed at **`0.9807`** (`idx=601`), matching `periodic_7d` (`0.9884`) with `0` rollbacks.
   - **Why `periodic_7d` Outperformed AdaptGuard in E7 (`0.7384` vs `0.6290`)**: Drift started at `day 10` (`idx~200`), detected/confirmed at `day 13` (`3.0d` delay matching `delay_days = 3`). `periodic_7d` retrained blindly on `2023-03-16` (`Retrain #3`, `34,145` cumulative rows), jumping rolling PR-AUC to `0.9788` at `idx=360`. Meanwhile, AdaptGuard's `ValidationGate` rejected premature `v2` (`+0.0029 < +0.0050`), `v3–v5` (`Recall = 0.2632, 0.1500, 0.1176 < 0.60`), and `v6` (`FPR = 0.1022 > 0.10` ceiling by `0.0022`) before promoting `v7` (`29,921` recent-only rows) 10 days later. Thus, AdaptGuard traded intermediate PR-AUC during days `16–24` for strict adherence to safety thresholds and bounded sliding-window memory.
5. **Additional Regimes Verified in `bench_v2_20261204` (`E3`, `E5`, `Oracle`)**:
   - `E3 Gradual`: `adaptguard_ai` kept `PR-AUC = 0.3644`, `FPR = 0.0002`, and lowest `Cost C1 = 9,093` (vs. `periodic_7d` `14,021` at `FPR = 0.1106` and `always_online` `33,617` at `FPR = 0.5064`).
   - `E5 Delay (0/1/3/7d)` & `Oracle (0d)`: Identical `PR-AUC = 0.2419` (`static_xgboost` invariant; AdaptGuard `7/6/6/5` rejections under Scenario 4 uniform `< $30` bottleneck).

---

## Chapter 11 — Security, Reliability and Research Validity

- **Temporal & Causal Safeguards**: Chronological splitting (`no shuffling`), `shift(1)` historical feature construction, `DelayedLabelBuffer` heap gating, chronological train/val challenger split (`X_train` tail calibration), and `_post_deploy_start_time` filtering preventing delayed pre-promotion errors from triggering rollbacks.
- **Registry & Operational Isolation**: Per-run `shutil.rmtree(m_dir)` resets non-resumed experiment registries; live API uses isolated temporary runtime copies of saved registries; `DataQualityMonitor` is architecturally isolated from `DriftOrchestrator`.
- **Reproducibility & Verification**: Seeded generation (`random_state=42`), persisted config/version metadata (`reproducibility_metadata.json`), 5 `FINISHED` MLflow runs (`f3fba660f5b04cb9996467c9e0996667`, `e20467e86f6144acbbb9db336a023165`, `568f6ee75ea94f23845c8c7f37096f2b`, `f7fc34ea57a947ce806c784579435834`, `8750ad3e5e604795b5fa15604d328f27`), and **`565 passed, 1 skipped`** `pytest` verification.
- **Security Limitation**: By design for local research/demo evaluation, FastAPI routes `POST /adapt` and `POST /rollback` have **no authentication, RBAC, or rate limiting**, and CORS allows `["*"]`. Production deployment requires API-key/OAuth2 protection, TLS, and RBAC.

---

## Chapter 12 — Technology Stack (Verified Dependencies)

| Layer | Verified Package & Version | Purpose in AdaptGuard AI |
|---|---|---|
| **Runtime** | Python `3.13.5` (Windows 11) | Core runtime (no Docker) |
| **Data & Numerics** | `pandas 2.2.3`, `numpy 2.4.6`, `scipy 1.15.3`, `pyarrow 26.0.0` | Chronological DataFrames, Parquet storage, KS/Wilcoxon/t-tests |
| **ML Modeling** | `xgboost 3.4.1`, `scikit-learn 1.6.1`, `joblib 1.4.2` | Champion/challenger trees, SGD/LogReg/RF, PR-AUC, serialization |
| **Drift Detection** | `river 0.26.1` + custom `_PurePythonADWIN`, Page-Hinkley, PSI, MMD | Channel 1 & Channel 3 statistical drift detection |
| **Backend & UI** | `fastapi 0.141.1`, `uvicorn 0.52.4`, `pydantic 2.10.3`, `streamlit 1.45.1`, `plotly 5.24.1`, `requests 2.32.3` | REST scoring/telemetry API & 9-page interactive dashboard |
| **Tracking & Config** | `mlflow 3.15.1` (`sqlite:///mlruns.db`), `pyyaml 6.0.2`, `python-dotenv 1.1.0` | Experiment lineage, YAML config, env management |
| **Visualization & Testing** | `matplotlib 3.10.0`, `seaborn 0.13.2`, `pytest 9.1.1`, `reportlab 5.0.1`, `pypdf 6.21.2` | Publication figures, automated test suite, PDF build & verification |

*(Note: `shap` is marked optional in `requirements.txt`, not installed, and unused across the core codebase.)*

---

## Chapter 13 — Installation and Execution Guide (No Docker)

```bash
# 1. Prerequisites: Python 3.11+ (verified on 3.13.5) and Git
pip install -r requirements.txt

# 2. Quick end-to-end pipeline verification (~23s)
python smoke_test.py

# 3. Run full automated pytest suite (invoke python -m pytest on Windows)
python -m pytest tests/ -v --tb=short

# 4. Reproduce bench_v3_20261207 sequentially & aggregate statistics
python experiments/run_experiments.py --experiment e1_stable --run-id bench_v3_20261207 --results-dir results/bench_v3_20261207
python experiments/run_experiments.py --experiment e7_concept_drift --run-id bench_v3_20261207 --results-dir results/bench_v3_20261207 --resume
python experiments/run_experiments.py --experiment e2_abrupt --run-id bench_v3_20261207 --results-dir results/bench_v3_20261207 --resume
python experiments/run_experiments.py --experiment e4_recurring --run-id bench_v3_20261207 --results-dir results/bench_v3_20261207 --resume
python experiments/run_experiments.py --experiment e6_safety --run-id bench_v3_20261207 --results-dir results/bench_v3_20261207 --resume
python scripts/aggregate_results.py --results-dir results/bench_v3_20261207

# 5. Start FastAPI backend, Streamlit dashboard, and optional MLflow UI
uvicorn api.main:app --host 127.0.0.1 --port 8000
streamlit run dashboard/app.py --server.port 8501
mlflow ui --backend-store-uri sqlite:///mlruns.db
```

---

## Chapter 14 — Limitations and Future Improvements

### Verified Current Limitations
1. **Fixed Scalar Validation Thresholds**: Hard cutoffs (`recall_floor=0.60`, `fpr_ceiling=0.10`, `prauc_improvement=0.005`) do not adapt dynamically when fraud priors or asymmetric business cost tolerances change.
2. **Conservative Lag & Blocking on Hard Drift**: Under Bayes-overlapping uniform `< $30` shifts (`E2`/`E4`) and early post-drift windows (`E7`), strict gating protects FPR cleanly (`0.0010–0.0024`) while deferring adaptation (leaving `E7` behind blind 7-day periodic retraining on full-stream PR-AUC).
3. **Delayed-Label Dependency in Channel 3**: True classification error monitoring and supervised retraining wait `delay_days` for confirmed labels.
4. **Pure-Python ADWIN Fallback on Windows**: Windows Application Control blocks `river._river_rust` DLL loading on this host; runtime executes `_PurePythonADWIN` cleanly (causing `1` skipped native-DLL test).
5. **Unauthenticated Control Endpoints**: `/adapt` and `/rollback` lack production auth/RBAC.
6. **Synthetic Simulation Scope**: `1,000` customers / `90` days models controlled drift mechanisms rather than proprietary real-world processor logs.

### Proposed Future Improvements *(Not Yet Implemented)*
- Cost-sensitive Pareto validation gates optimizing asymmetric `Cost C1/C2/C3` rather than fixed scalar recall/FPR cutoffs.
- Adaptive warm-started hybrid retraining blending `recent_historical` windows dynamically to reduce post-drift transition contamination.
- Unsupervised pseudo-label or semi-supervised adaptation bridges during multi-day label delays.
- JWT/OAuth2 security middleware and containerized deployment profiles if multi-tenant serving is required later.

---

## Chapter 15 — Conclusion

AdaptGuard AI directly addresses the vulnerability of static, blindly periodic, and always-online fraud classifiers under evolving distributions. Its three-channel architecture (label-free Data + Prediction drift combined with delayed label-dependent Performance drift), weighted fusion, persistence filtering, train-tail threshold calibration, Validation Gate, auditable Model Registry, and causal post-deployment rollback guard form a cohesive, thoroughly tested ML system (`565 passed, 1 skipped`). Verified `bench_v3_20261207` results confirm three primary claims: **zero false drift alarms or wasted retrains on stable traffic (`E1`)**, **strict false-positive safety (`FPR <= 0.0024`) plus verified `tx #200` rollback recovery (`E6 Part 2`)**, and **significant recovery over static XGBoost under learnable concept drift (`E7`: `0.6290` vs. `0.5983`, terminal rolling `PR-AUC = 0.9807`)** — while candidly documenting the `10`-day conservative gating lag against blind periodic retraining (`0.7384`) as a clear target for future cost-aware gating research.

---

## Appendices

### Appendix A — Glossary
- **Champion / Challenger**: Active production model (`v_k`) vs. newly trained replacement candidate (`v_(k+1)`).
- **Rejection vs. Rollback**: Rejection discards an unpromoted challenger failing the gate (`rejected_count += 1`); Rollback reverts a previously promoted model degrading in production (`rollback_count += 1`).
- **Prequential Evaluation**: Test-then-train streaming protocol where every prediction precedes label confirmation.

### Appendix B — Core Configuration Parameters (`configs/config.yaml`)

| Section | Parameter | Value | Description |
|---|---|---|---|
| `simulator` | `n_customers`, `n_terminals`, `nb_days`, `random_state` | `1000`, `2000`, `90`, `42` | Deterministic transaction dataset generator |
| `splits` | `train_days`, `eval_start` | `60`, `60` | Chronological `121,120` train / `60,342` eval split |
| `drift` | `reference_window_days`, `current_window_days` | `30`, `7` | Trailing baseline & 7d evaluation PSI windows |
| `drift.psi` | `bins`, `warn_threshold`, `alert_threshold` | `10`, `0.10`, `0.20` | Feature distribution PSI thresholds |
| `drift` | `exclude_calendar_features`, `exclude_warmup_horizon_features` | `true`, `true` | Excludes `3` calendar + `5` warmup columns (`31/39` active) |
| `adaptation` | `min_severity_to_adapt`, `candidate_window_days`, `validation_window_days`, `challenger_strategy` | `MEDIUM`, `14`, `7`, `recent_only` | Selective controller & challenger window policy |
| `adaptation.gate` | `prauc_improvement`, `recall_floor`, `fpr_ceiling`, `latency_ceiling_ms`, `min_val_samples` | `0.005`, `0.60`, `0.10`, `50`, `50` | Validation Gate acceptance criteria |
| `delayed_labels` | `default_delay_days`, `delay_days` | `3`, `[0, 1, 3, 7]` | Chargeback label confirmation latency |

### Appendix C — FastAPI REST Endpoint Reference (`api/main.py`)

| Method & Route | Description | Auth / Error Codes |
|---|---|---|
| `GET /` & `GET /health` | Service metadata, live production version, total predictions | None (`200`) |
| `POST /predict` | Single-transaction fraud probability, decision, model version, latency (aligns 39 features) | None (`200`, `503`, `500`) |
| `GET /drift` & `GET /drift/channels` | Composite severity + per-channel Data, Prediction & Performance telemetry | None (`200`) |
| `GET /model` & `GET /metrics` | Champion registry version/lineage + rolling PR-AUC/Recall/Precision/F1/FPR | None (`200`, `503` if no model) |
| `GET /history` | Adaptive controller adaptation/rejection event list | None (`200`) |
| `GET /events` | Paginated `LifecycleEventLog` filtered optionally by `state` and `version` | None (`200`) |
| `GET /quality` | `DataQualityMonitor` integrity error & warning summary | None (`200`) |
| `GET /timeline` | 8-stage `DetectionTimeline` and `RecoveryAnalysis` output | None (`200`) |
| `POST /adapt` & `POST /rollback` | Demo/research manual trigger & manual rollback | None — Unauthenticated (`200`, `503`, `400`) |

### Appendix D — Test Verification Summary
- **Command**: `python -m pytest tests/ -v --tb=short`
- **Verified Outcome**: **`565 passed, 1 skipped, 25 warnings in 135.34s`**
- **Skipped Case**: `tests/test_drift_detectors.py::TestADWINMonitor::test_stable_stream_processes_samples` (native `river._river_rust` DLL blocked by host Windows Application Control; `_PurePythonADWIN` fallback tested and active).
- **Smoke Execution (`python smoke_test.py`)**: `PASSED in 22.9s` (`15,752` validated rows).

### Appendix E — Repository Structure
`src/` (`adaptation/`, `data/`, `drift/`, `evaluation/`, `features/`, `models/`, `utils/`), `api/main.py`, `dashboard/` (`app.py`, `data_loader.py`, `ui_theme.py`, `pages_guide.py`), `experiments/` (`run_experiments.py`, `streaming_runner.py`), `scripts/aggregate_results.py`, `configs/config.yaml`, `tests/` (19 test modules), `results/` (`bench_20261204`, `bench_v2_20261204`, `bench_v3_20261207`, `research_report.md`), `docs/` (`architecture/*.png`, `AdaptGuard_AI_Complete_Technical_Documentation.*`).

### Appendix F — Key Equations & Reproducibility Checklist
- $\text{PSI} = \sum (p_i - q_i) \ln(p_i / q_i)$, $F_2 = 5 \cdot \frac{\text{Prec} \cdot \text{Rec}}{4 \cdot \text{Prec} + \text{Rec}}$, $\text{Cost} = FN \cdot c_{FN} + FP \cdot c_{FP}$, $d_z = \bar{d} / s_d$.
- **Reproducibility Checklist**: Fixed `random_state = 42`; chronological splits verified; 5 MLflow runs (`mlruns.db`) `FINISHED`; isolated suites `bench_20261204`, `bench_v2_20261204`, `bench_v3_20261207` preserved; full `pytest` green (`565 passed, 1 skipped`).

### References
1. Le Borgne, Y.-A., Siblini, W., Lebichot, B., & Bontempi, G. (2022). *Reproducible Machine Learning for Credit Card Fraud Detection — Practical Handbook*. Springer.
2. Le Borgne, Y.-A., & Bontempi, G. (2018). *Streaming Active Learning Strategies for Real-Life Credit Card Fraud Detection: Assessment and Visualization*. arXiv:1804.07481.
3. Bifet, A., & Gavaldà, R. (2007). *Learning from Time-Changing Data with Adaptive Windowing*. SIAM SDM.
4. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. ACM KDD.
5. Montiel, J., Halford, M., Mastelini, S. M., et al. (2021). *River: Machine Learning for Streaming Data in Python*. JMLR.
