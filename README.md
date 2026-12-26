# AdaptGuard AI — Drift-Aware Adaptive Fraud Detection

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B%20(Verified%203.13.5)-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Pytest-566%20passed%2C%201%20skipped-brightgreen.svg)](#testing)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](#api-documentation)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg)](#screenshots--architecture-figures)
[![MLflow](https://img.shields.io/badge/Tracking-MLflow-0194E2.svg)](#exact-execution-commands)

**A research-grade streaming Machine Learning system that detects concept and covariate drift under 1–7 day delayed labels and selectively adapts fraud models through a Champion–Challenger validation gate and automated rollback.**

> **30-Second Summary:** Production fraud models fail silently when attacker tactics shift, while blind periodic or always-online retraining causes false-positive spikes and wasted compute. **AdaptGuard AI** solves this by fusing **three independent drift channels** (label-free data drift, label-free prediction drift, and label-delayed performance drift) through a **persistence filter** and **severity engine**, gating every candidate model behind a **4-criterion Champion–Challenger validation gate** with **post-deployment rollback**. Validated on 90-day chronological prequential streams (`N = 60,342` evaluation transactions, `566` passing unit/integration tests).

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement & Motivation](#problem-statement--motivation)
3. [Key Features](#key-features)
4. [System Architecture](#system-architecture)
5. [Technology Stack](#technology-stack)
6. [Project Directory Structure](#project-directory-structure)
7. [Installation & Environment Setup](#installation--environment-setup)
8. [Dataset & Model Setup](#dataset--model-setup)
9. [Exact Execution Commands](#exact-execution-commands)
10. [Technical Methodology & Implementation](#technical-methodology--implementation)
11. [Model Architecture & Algorithms](#model-architecture--algorithms)
12. [Training & Inference Workflow](#training--inference-workflow)
13. [Results & Evaluation Metrics](#results--evaluation-metrics)
14. [Screenshots & Architecture Figures](#screenshots--architecture-figures)
15. [API Documentation](#api-documentation)
16. [Testing](#testing)
17. [Limitations & Known Issues](#limitations--known-issues)
18. [Future Improvements](#future-improvements)
19. [Learning Outcomes](#learning-outcomes)
20. [Author & License](#author--license)

---

## Project Overview

**AdaptGuard AI** (Version 3.0 — Phase I Research Release) investigates a core production ML question:

> *Can a drift-aware selective adaptation controller reduce performance degradation under evolving transaction distributions—compared with static, periodic-retraining, and always-online baselines—while avoiding unnecessary model updates?*

In this project, credit-card fraud detection (~0.84% base fraud rate) serves as the high-stakes, severely imbalanced streaming benchmark, while the **selective adaptation controller** is the primary engineering and research subject.

---

## Problem Statement & Motivation

Real-world streaming fraud detection faces three structural challenges that break naive ML pipelines:

1. **Severe Class Imbalance (~0.84% fraud):** Accuracy is misleading; evaluation requires **PR-AUC**, Recall, FPR, and asymmetric business cost (`FN:FP` ratios of `10:1`, `5:1`, `2:1`).
2. **Non-Stationarity (Data & Concept Drift):** Fraudsters adapt rapidly (abrupt terminal compromises, gradual behavioral shifts, recurring attacks), causing static models to degrade sharply.
3. **Delayed Ground-Truth Labels (1–7 Days):** Chargebacks and fraud investigations arrive days after a transaction occurs. Performance monitors cannot compute true errors until labels mature, whereas data-distribution monitors can fire immediately.

**Why existing baselines fall short:**
- **Static XGBoost** preserves low false-positive rates in stable periods (`0.0002` FPR) but collapses under concept drift.
- **Periodic Retraining (7d)** updates blindly on a calendar schedule—wasting compute during stable periods and reacting too late or aggressively during abrupt shifts.
- **Always-Online SGD** updates on every confirmed label, causing severe false-positive explosions (`FPR = 0.1342–0.4018`) and degraded PR-AUC (`0.1032–0.2587`).

---

## Key Features

- **Three-Channel Causal Drift Monitoring:**
  - **Channel 1 — Data Drift (Label-Free):** PSI, Kolmogorov–Smirnov (KS), and RBF-kernel MMD (`src/drift/data_monitor.py`).
  - **Channel 2 — Prediction Drift (Label-Free):** Mean score shift, prediction entropy delta, KS test, and low-confidence fraction (`src/drift/prediction_monitor.py`).
  - **Channel 3 — Performance Drift (Label-Dependent):** ADWIN2 (with pure-Python fallback) and Page-Hinkley over confirmed delayed labels (`src/drift/perf_monitor.py`).
- **Noise Filtering & Severity Fusion:** Sliding-window `PersistenceChecker` (`src/drift/persistence.py`) + weighted `SeverityEstimator` (`NONE` → `CRITICAL`, `src/drift/severity.py`).
- **Champion–Challenger Validation Gate:** 4-criterion chronological gate (`pr_auc` improvement `>= 0.005`, `recall >= 0.60`, `fpr <= 0.10`, `latency <= 50ms`, `min_val_samples >= 50`) prevents harmful promotions (`src/adaptation/candidate.py`).
- **Versioned Model Registry & Rollback:** Distinguishes **Rejections** (blocked pre-deployment) from **Rollbacks** (reverted post-deployment) with a full lifecycle audit log (`src/models/registry.py`, `src/adaptation/lifecycle.py`).
- **Isolated Operational Data Quality Monitor:** Checks schema, nulls, duplicates, amount ceilings, and label-rate bounds independently without polluting drift fusion (`src/data/quality_monitor.py`).
- **Production-Style Serving & Observability:** 13-endpoint **FastAPI** service (`api/main.py`), 9-page **Streamlit** dashboard (`dashboard/app.py`), and **MLflow** experiment tracking (`mlruns.db`).

---

## System Architecture

```mermaid
flowchart TD
    TX["Incoming Transaction Stream<br/>(Chronological, No Shuffling)"] --> VAL["DataValidator &<br/>Leak-Free Feature Engine"]
    TX --> DQ["DataQualityMonitor<br/>(Isolated Operational Path)"]

    VAL --> CH1["Channel 1: Data Drift<br/>PSI / KS / MMD (Label-Free)"]
    VAL --> CHAMP["Champion Model (XGBoost)<br/>Predict P(y=1 | x)"]

    CHAMP --> CH2["Channel 2: Prediction Drift<br/>Score Shift / Entropy / KS (Label-Free)"]
    CHAMP --> DLB["Delayed Label Buffer<br/>(0–7 Day Label Maturity)"]

    DLB -->|"Confirmed Labels"| CH3["Channel 3: Performance Drift<br/>ADWIN / Page-Hinkley"]

    CH1 --> ORCH["DriftOrchestrator"]
    CH2 --> ORCH
    CH3 --> ORCH

    ORCH --> PERS["PersistenceChecker<br/>(Sliding-Window Filter)"]
    PERS --> SEV["SeverityEstimator<br/>(NONE to CRITICAL)"]

    SEV -->|"Severity >= MEDIUM"| CTRL["AdaptiveController<br/>Train Challenger"]
    CTRL --> GATE{"ValidationGate<br/>PR-AUC, Recall, FPR, Latency"}

    GATE -->|"Fail"| REJ["Reject Candidate<br/>(Zero Prod Exposure)"]
    GATE -->|"Pass"| PROM["Promote to Production<br/>(ModelRegistry)"]
    PROM -->|"Post-Deploy Degradation"| RB["Automated Rollback<br/>to Prior Champion"]
```

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Language & Core** | Python 3.11+ (verified on Python 3.13.5), NumPy, Pandas, SciPy, PyArrow, PyYAML |
| **Machine Learning** | XGBoost, Scikit-learn, River (ADWIN / Hoeffding Tree + pure-Python ADWIN fallback), Joblib |
| **API & Serving** | FastAPI, Uvicorn, Pydantic |
| **Dashboard & Visualization** | Streamlit, Plotly, Matplotlib, Seaborn |
| **Experiment Tracking** | MLflow (SQLite backend `sqlite:///mlruns.db`) |
| **Testing** | Pytest (566 unit & integration tests) |

---

## Project Directory Structure

```text
AdaptGuard-AI/
├── api/
│   └── main.py                  # FastAPI REST service (13 endpoints)
├── configs/
│   └── config.yaml              # Master configuration (simulator, drift, gate, eval)
├── dashboard/
│   ├── app.py                   # 9-page Streamlit monitoring dashboard
│   ├── data_loader.py           # Suite & artifact loaders
│   ├── pages_guide.py           # Documentation & walkthrough views
│   └── ui_theme.py              # Dark theme & Plotly styling
├── data/
│   ├── README.md                # Dataset & simulator schema documentation
│   ├── raw/                     # Generated raw transactions (gitignored)
│   └── processed/               # Leak-free Parquet streams (gitignored)
├── docs/
│   ├── AdaptGuard_AI_Complete_Technical_Documentation.pdf
│   └── architecture/            # System & benchmark figures (fig1–fig6 PNGs)
├── experiments/
│   ├── run_experiments.py       # CLI runner for E1–E7, Oracle, and Ablations
│   └── streaming_runner.py      # Prequential multi-model comparison engine
├── models/                      # Versioned model registries & checkpoints (gitignored)
├── notebooks/                   # Exploratory & analysis notebooks (01–04)
├── results/
│   ├── research_report.md       # Full statistical & ablation report
│   ├── bench_v3_20261207/       # Latest verified benchmark suite (E1, E2, E4, E6, E7)
│   └── bench_v2_20261204/       # Prior full suite (E1–E6, Oracle, Ablation A0–A6)
├── scripts/
│   └── aggregate_results.py     # Cross-experiment CSV/CI/effect-size aggregator
├── src/
│   ├── adaptation/              # Controller, candidate trainer, gate, delayed labels, lifecycle
│   ├── data/                    # Simulator, validator, quality monitor, loader
│   ├── drift/                   # PSI/KS/MMD, prediction monitor, ADWIN/PH, persistence, severity
│   ├── evaluation/              # PR-AUC/cost metrics, prequential, statistical CI, timeline, ablation
│   ├── features/                # Leak-free rolling velocity & customer/terminal features
│   ├── models/                  # Static/periodic baselines, AlwaysOnline SGD, ModelRegistry
│   └── utils/                   # Config loader, logger, MLflow tracker
├── tests/                       # 566 pytest unit & integration tests
├── .env.example                 # Optional environment variable template
├── .gitignore                   # Git hygiene rules
├── generate_pdf.py              # ReportLab generator for technical documentation PDF
├── requirements.txt             # Python dependencies
└── smoke_test.py                # Fast end-to-end pipeline verification script
```

---

## Installation & Environment Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Anish-IT-eng/AdaptGuard-AI-Drift-Aware-Adaptive-Fraud-Detection.git
cd AdaptGuard-AI-Drift-Aware-Adaptive-Fraud-Detection
```

### 2. Create Virtual Environment & Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

*(Optional)* Copy `.env.example` to `.env` if you need to override `ADAPTGUARD_API_URL` for the Streamlit dashboard.

---

## Dataset & Model Setup

- **Synthetic Data Generation:** Transactions are generated locally using the **ULB/Worldline Fraud Detection Handbook simulator** (`src/data/simulator.py`). No real customer data is used.
- **Configured Scale (`configs/config.yaml`):** `1,000` customers, `2,000` terminals, `90` simulation days (`181,462` total transactions: `121,120` training rows on days `0–59`, `60,342` evaluation rows on days `60–89`, ~0.84% base fraud rate, `random_state=42`).
- **Automatic Generation:** Running any experiment via `experiments/run_experiments.py` automatically generates `data/raw/transactions.csv`, engineers leak-free features into `data/processed/*.parquet`, and persists champion/challenger artifacts under `models/`.

---

## Exact Execution Commands

### 1. Quick End-to-End Smoke Test

```bash
python smoke_test.py
```

### 2. Reproduce Latest Benchmark Suite (`bench_v3_20261207`)

```bash
python experiments/run_experiments.py --experiment e1_stable --run-id bench_v3_20261207 --results-dir results/bench_v3_20261207
python experiments/run_experiments.py --experiment e7_concept_drift --run-id bench_v3_20261207 --results-dir results/bench_v3_20261207 --resume
python experiments/run_experiments.py --experiment e2_abrupt --run-id bench_v3_20261207 --results-dir results/bench_v3_20261207 --resume
python experiments/run_experiments.py --experiment e4_recurring --run-id bench_v3_20261207 --results-dir results/bench_v3_20261207 --resume
python experiments/run_experiments.py --experiment e6_safety --run-id bench_v3_20261207 --results-dir results/bench_v3_20261207 --resume
python scripts/aggregate_results.py --results-dir results/bench_v3_20261207
```

To run the full `E1–E7 + Oracle + Ablation` suite into a fresh directory:

```bash
python experiments/run_experiments.py --experiment all --run-id my_suite --results-dir results/my_suite --resume
python scripts/aggregate_results.py --results-dir results/my_suite
```

### 3. Launch FastAPI Backend, Streamlit Dashboard & MLflow UI

```bash
# Terminal 1 — FastAPI service (http://127.0.0.1:8000)
uvicorn api.main:app --reload

# Terminal 2 — Streamlit monitoring UI (http://localhost:8501)
streamlit run dashboard/app.py

# Terminal 3 (optional) — MLflow experiment tracking UI
mlflow ui --backend-store-uri sqlite:///mlruns.db
```

---

## Technical Methodology & Implementation

- **Strict Temporal Ordering (Zero Leakage):** All splits are chronological (`days 0–59` train, `days 60–89` prequential test-then-train stream). No shuffling is applied anywhere.
- **Leak-Free Feature Engineering (`src/features/engineering.py`):**
  - Temporal: `TX_HOUR`, `TX_DAY_OF_WEEK`, `TX_IS_WEEKEND`.
  - Customer velocity & history: rolling counts and amounts over `[t - window, t)` excluding `t` (`5min`, `10min`, `1h`, `24h`, `1d`, `7d`, `30d`).
  - Terminal risk: rolling fraud rates computed strictly over **confirmed** labels available before `t - delay_days`.
  - Calendar indices (`TX_DAY`, `TX_MONTH`, `TX_DAY_OF_YEAR`) and warm-up horizon counters are excluded from PSI/KS drift checks to prevent false alarms.
- **Severity Fusion (`src/drift/severity.py`):** Combines weighted signals (`PSI=0.27`, `error_rate=0.27`, `ADWIN=0.18`, `prediction_drift=0.13`, `Page-Hinkley=0.10`, `trend=0.05`) after `PersistenceChecker` filters transient single-window spikes.

---

## Model Architecture & Algorithms

| Component | Algorithm / Implementation | Role |
|---|---|---|
| **Champion / Challenger** | `XGBClassifier` (`n_estimators=300`, `max_depth=6`, `lr=0.05`, `eval_metric="aucpr"`, `scale_pos_weight` computed from `y_train`) | Primary fraud scorer & retrained candidates |
| **Challenger Strategies** | `recent_only` (14d window), `recent_historical`, `recency_weighted` | Configurable adaptation training regimes |
| **Baselines** | `StaticModel`, `PeriodicRetrainingModel` (1/7/14/30d), `AlwaysOnlineModel` (SGD `log_loss`) | Benchmark comparisons |
| **Drift Detectors** | PSI, 2-sample KS, RBF MMD, ADWIN2 (`delta=0.002`), Page-Hinkley (`threshold=50`) | 3-channel drift detection |

---

## Training & Inference Workflow

1. **Initial Training (`days 0–59`):** Train initial champion `XGBClassifier` and fit reference feature/score distributions on the training window.
2. **Streaming Inference (`days 60–89`):** For each transaction `t`, compute leak-free features, score `P(fraud | x)`, update label-free Channel 1 & Channel 2 monitors, and enqueue `(tx_id, pred)` in `DelayedLabelBuffer`.
3. **Delayed Label Confirmation (`t + delay_days`):** Matured labels update Channel 3 (`ADWIN` / `Page-Hinkley`) and rolling prequential metrics.
4. **Selective Adaptation & Gating:** When persistent severity reaches `>= MEDIUM`, `CandidateTrainer` fits a challenger on confirmed recent data and `ValidationGate` tests it on a chronological 7-day hold-out before `ModelRegistry` promotes or rejects it.

---

## Results & Evaluation Metrics

Verified results from **`bench_v3_20261207`** (`N = 60,342` evaluation transactions, `54,273` confirmed labels, `delay = 3` days):

| Experiment | Static XGBoost PR-AUC (FPR) | Periodic 7d PR-AUC (FPR) | Always-Online PR-AUC (FPR) | AdaptGuard AI PR-AUC (FPR) | AdaptGuard Lifecycle (Prom / Rej / RB) |
|---|---|---|---|---|---|
| **E1 Stable** (`none`) | 0.8940 (0.0002) | 0.8910 (0.0001) | 0.1032 (0.1342) | **0.8940 (0.0002)** | **0 / 0 / 0** (0 unnecessary updates) |
| **E2 Abrupt** (`day 70`) | 0.2419 (0.0010) | 0.3224 (0.1398) | 0.1052 (0.3914) | 0.2419 (**0.0010**) | 0 / 5 / 0 (gate blocked high-FPR shift) |
| **E4 Recurring** (`d68+79`) | 0.2115 (0.0024) | 0.3662 (0.1899) | 0.1459 (0.4018) | 0.2115 (**0.0024**) | 0 / 8 / 0 (gate blocked high-FPR shift) |
| **E6 Safety** (`day 70`) | 0.2419 (0.0010) | — | — | 0.2419 (**0.0010**) | 0 / 5 / 0 (+ controlled rollback at `tx #200`) |
| **E7 Concept Drift** (`day 70`) | 0.5983 (0.0002) | **0.7384** (0.0015) | 0.2587 (0.2424) | **0.6290** (**0.0014**) | **1 / 6 / 0** (`v7` promoted; C1 cost `17,829` vs `19,201` static) |

### Key Findings
- **Zero-Waste Stability (`E1`):** AdaptGuard AI matches Static XGBoost (`0.8940` PR-AUC, `0.0002` FPR) with `0` promotions and `0` rejections, avoiding the `4` unnecessary retrains of Periodic-7d and the `FPR = 0.1342` collapse of Always-Online.
- **Safety Gate Protection (`E2`, `E4`, `E6`):** Under random `< $30` terminal compromise (`E2`/`E4`), the irreducible Bayes FPR floor (~17.2% at 60% recall) violates `fpr_ceiling = 0.10`. The `ValidationGate` blocks all high-FPR challengers (`5–8` rejections, `0` promotions), whereas Periodic-7d and Always-Online spike FPR to `0.1398–0.4018`. In `E6` Part 2, controlled rollback reverts degraded `v2` back to `v1` at `tx #200` with `1.0` post-rollback recall.
- **Learnable Concept Drift Recovery (`E7`):** When drift is learnable, AdaptGuard AI promotes `v7`, improves PR-AUC from `0.5983` to `0.6290`, and lowers C1 business cost (`17,829` vs `19,201` static) while keeping FPR at `0.0014`.

Full statistical tests, Cohen's $d_z$ effect sizes, delayed-label sensitivity (`E5`), and ablations (`A0–A6`) are documented in [results/research_report.md](results/research_report.md).

---

## Screenshots & Architecture Figures

All architecture and benchmark figures are stored in [`docs/architecture/`](docs/architecture/):

| Figure | Preview |
|---|---|
| **High-Level System Architecture** | ![High-Level Architecture](docs/architecture/fig1_high_level_architecture.png) |
| **Detailed Pipeline & Data Flow** | ![Detailed Pipeline](docs/architecture/fig2_detailed_pipeline_dataflow.png) |
| **Model Lifecycle & Rollback** | ![Model Lifecycle](docs/architecture/fig3_model_lifecycle_rollback.png) |
| **Bench v3 Cross-Experiment Comparison** | ![Bench v3 Comparison](docs/architecture/fig6_bench_v3_comparison.png) |

---

## API Documentation

The FastAPI service (`api/main.py`) loads the latest benchmark registry into an isolated runtime directory on startup and exposes 13 endpoints:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Service metadata & version |
| `GET` | `/health` | Health check, loaded model version, and uptime |
| `POST` | `/predict` | Score a transaction and run 3-channel drift step |
| `GET` | `/drift` | Current drift status, severity level, and score |
| `GET` | `/drift/channels` | Breakdown across Data, Prediction, and Performance channels |
| `GET` | `/model` | Active champion model metadata and version |
| `GET` | `/metrics` | Live streaming evaluation metrics |
| `POST` | `/adapt` | Trigger manual adaptation cycle *(research/demo only)* |
| `POST` | `/rollback` | Trigger manual rollback to prior champion *(research/demo only)* |
| `GET` | `/history` | Recent prediction & drift history |
| `GET` | `/events` | Lifecycle audit log (promotions, rejections, rollbacks) |
| `GET` | `/quality` | Operational `DataQualityMonitor` summary |
| `GET` | `/timeline` | Detection & recovery timeline |

Interactive OpenAPI/Swagger docs are available at `http://127.0.0.1:8000/docs` when running `uvicorn api.main:app --reload`.

---

## Testing

Benchmark result files (`results/`) are not committed. On a fresh clone, the test that loads them is skipped, and the reported experiment metrics cannot be checked without rerunning the experiments.

Run the full test suite using `python -m pytest` (recommended on Windows Application Control environments):

```bash
python -m pytest tests/ -v --tb=short
```

- **Verified Result:** `566 passed` across unit and integration tests covering the simulator, leak-free feature engineering, PSI/KS/MMD/ADWIN/PH drift detectors, persistence filtering, validation gate, delayed-label buffer, rollback lifecycle, data quality monitor, FastAPI endpoints, and Streamlit data loaders.
- *(Note: If `river._river_rust` DLL loading is restricted on Windows, the pure-Python `_PurePythonADWIN` fallback engages automatically.)*

---

## Limitations & Known Issues

- **Synthetic Benchmark Data:** Experiments use the ULB/Worldline simulator (`1,000` customers, `2,000` terminals, `90` days) rather than proprietary production card networks.
- **Validation Gate FPR Floor Trade-Off:** Under unlearnable random `< $30` label noise (`E2`/`E4`), `fpr_ceiling = 0.10` blocks challengers even when PR-AUC improves slightly, prioritizing low false-positive rates over recall recovery.
- **Optional PDF Generator Dependency:** `generate_pdf.py` requires `reportlab`, which is not listed in `requirements.txt` as it is only used for generating `docs/AdaptGuard_AI_Complete_Technical_Documentation.pdf`.

---

## Future Improvements

- Adaptive or cost-weighted `ValidationGate` thresholds conditioned on drift severity and business `FN:FP` cost ratios.
- Ensemble challenger selection combining recency-weighted XGBoost with online Hoeffding trees.
- Evaluation on public real-world imbalanced streaming datasets (e.g., IEEE-CIS / PaySim) alongside synthetic drift benchmarks.
- Adding a GitHub Actions CI workflow to automate `pytest` and linting on pull requests.

---

## Learning Outcomes

- Designing **causal, leak-free** streaming feature pipelines and chronological prequential evaluation under delayed ground-truth labels.
- Separating **label-free covariate/prediction drift** from **label-dependent performance drift** with persistence filtering to suppress false alarms.
- Implementing **safe ML lifecycle governance** (Champion–Challenger validation gates, rejection vs. rollback auditing, and isolated operational data quality monitoring).

---

## Author & License

- **Author:** Anish Nadendla
- **Profiles:** [GitHub](https://github.com/Anish-IT-eng) · [LinkedIn](https://linkedin.com/in/anishnadendla/)
- **Repository:** [AdaptGuard AI](https://github.com/Anish-IT-eng/AdaptGuard-AI-Drift-Aware-Adaptive-Fraud-Detection)
- **License:** No `LICENSE` file is currently included in this repository. All rights reserved by the author unless a license is added.
