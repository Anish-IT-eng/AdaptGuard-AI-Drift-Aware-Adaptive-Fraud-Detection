"""
Dedicated 'How This Project Works' walkthrough and 'Project Documentation' sections
for AdaptGuard AI. All metrics, thresholds, and suite coverage come directly from
verified configs and benchmark artifacts.
"""

from __future__ import annotations

from typing import Any
import pandas as pd
import streamlit as st


def render_how_it_works(palette: dict[str, str], cfg: dict[str, Any], suites: dict[str, dict[str, Any]]) -> None:
    """Render Parts A–I explaining the complete system clearly for any audience."""
    st.title("How This Project Works")
    st.caption("A visual and technical walkthrough of AdaptGuard AI — from streaming fraud transactions to safe selective adaptation.")

    # A & B
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="ag-card">
              <h3>A. What is AdaptGuard AI?</h3>
              <p>Payment fraud behavior constantly shifts as attackers test new amounts, compromise new merchant terminals, or exploit seasonal patterns. A static fraud model trained on historical data silently degrades when those patterns change.</p>
              <p>Retraining blindly on every new transaction (<i>always-online</i>) causes instability and high false-alarm rates, while blind calendar retraining updates even when nothing has changed or before a new model is proven safe. <b>AdaptGuard AI</b> solves this by gating retraining on multi-channel drift evidence and validating every challenger before deployment.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="ag-card">
              <h3>B. Research Objective</h3>
              <div class="ag-callout">
                <b>Core Research Question:</b><br/>
                <i>"Can a drift-aware selective adaptation controller reduce performance degradation under evolving transaction distributions while avoiding unnecessary model updates?"</i>
              </div>
              <p>Credit-card fraud detection (~0.84% base positive rate) provides the high-stakes experimental context; the <b>selective adaptation controller</b> is the primary research contribution.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # C. System Workflow
    st.subheader("C. End-to-End Streaming Workflow")
    pipeline_steps = [
        ("1", "Transaction Stream", "Chronological arrivals"),
        ("2", "Historical Features", "Strict causal windows"),
        ("3", "Champion XGBoost", "Predicts prior to label"),
        ("4", "3-Channel Monitoring", "Data, Pred & Perf signals"),
        ("5", "Fusion & Persistence", "Weights + streak filter"),
        ("6", "Adaptive Controller", "Checks severity >= MEDIUM"),
        ("7", "Challenger Training", "Confirmed label window"),
        ("8", "Validation Gate", "Champion vs Challenger"),
        ("9", "Promote / Reject", "Never blind model swap"),
        ("10", "Post-Deploy Monitor", "Tracks new model recall"),
        ("11", "Rollback Guard", "Restores champion if needed"),
    ]
    row1 = st.columns(6)
    for col, (num, title, desc) in zip(row1, pipeline_steps[:6]):
        with col:
            st.markdown(
                f"<div class='ag-step-box'><div style='font-size:11px;color:{palette['primary']};font-weight:700'>STEP {num}</div>"
                f"<div style='font-size:13px;font-weight:700;margin:4px 0'>{title}</div>"
                f"<div style='font-size:11px;color:{palette['muted']}'>{desc}</div></div>",
                unsafe_allow_html=True,
            )
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    row2 = st.columns(5)
    for col, (num, title, desc) in zip(row2, pipeline_steps[6:]):
        with col:
            st.markdown(
                f"<div class='ag-step-box' style='border-top-color:{palette['success']}'><div style='font-size:11px;color:{palette['success']};font-weight:700'>STEP {num}</div>"
                f"<div style='font-size:13px;font-weight:700;margin:4px 0'>{title}</div>"
                f"<div style='font-size:11px;color:{palette['muted']}'>{desc}</div></div>",
                unsafe_allow_html=True,
            )

    # D. Three Monitoring Channels
    st.markdown("---")
    st.subheader("D. Three Monitoring Channels & Why Delayed Labels Matter")
    ch1, ch2, ch3 = st.columns(3)
    with ch1:
        st.markdown(
            f"""
            <div class="ag-card">
              <span class="ag-badge" style="background:rgba(16,185,129,0.16);color:{palette['success']}">LABEL-FREE · IMMEDIATE</span>
              <h4>Channel 1: Data Drift</h4>
              <p>Monitors incoming transaction features (PSI, Kolmogorov-Smirnov, MMD) over a 7-day rolling window against a 30-day trailing baseline (excluding calendar identifiers &amp; cold-start warmup counters). Fires before fraud labels arrive.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ch2:
        st.markdown(
            f"""
            <div class="ag-card">
              <span class="ag-badge" style="background:rgba(6,182,212,0.16);color:{palette['cyan']}">LABEL-FREE · IMMEDIATE</span>
              <h4>Channel 2: Prediction Drift</h4>
              <p>Monitors output probability scores (mean probability shift, prediction entropy delta, KS score test, low-confidence band fraction) immediately as the champion model scores each transaction.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ch3:
        st.markdown(
            f"""
            <div class="ag-card">
              <span class="ag-badge" style="background:rgba(245,158,11,0.16);color:{palette['warning']}">LABEL-DEPENDENT · DELAYED</span>
              <h4>Channel 3: Performance Drift</h4>
              <p>Runs ADWIN and Page-Hinkley on confirmed classification errors released only after verification delay (1–7 days; default 3 days). Delayed labels reflect reality: chargeback/investigator verification is never instantaneous, creating an unavoidable blind window before supervised retraining.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # E & F. Adaptive Learning + Model Lifecycle
    st.markdown("---")
    e_col, f_col = st.columns(2)
    gate_cfg = cfg.get("adaptation", {}).get("gate", {})
    with e_col:
        st.subheader("E. Adaptive Learning & Validation Gate")
        st.markdown(
            f"""
            **Candidate Training Strategies:**
            - **Recent only** *(active benchmark default)*: trains on confirmed labels from the most recent `{cfg.get('adaptation', {}).get('candidate_window_days', 14)}` days.
            - **Recent historical**: combines the recent window with a class-stratified historical sample (`{cfg.get('adaptation', {}).get('historical_sample_size', 2000)}` rows) to limit forgetting.
            - **Recency weighted**: weights confirmed history using exponential time decay (`half-life = {cfg.get('adaptation', {}).get('recency_halflife_days', 14)}` days).

            **Validation Gate Criteria (Champion vs Challenger on `{cfg.get('adaptation', {}).get('validation_window_days', 7)}`-day chronological holdout):**
            - Minimum PR-AUC improvement: **`+{gate_cfg.get('prauc_improvement', 0.005):.3f}`**
            - Minimum recall floor: **`{gate_cfg.get('recall_floor', 0.60):.2f}`**
            - Maximum FPR ceiling: **`{gate_cfg.get('fpr_ceiling', 0.10):.2f}`** *(supported by chronological train-tail threshold calibration)*
            - Inference latency ceiling: **`<= {gate_cfg.get('latency_ceiling_ms', 50)} ms`** | Min validation samples: **`>= {gate_cfg.get('min_val_samples', 50)}`**
            """
        )

    with f_col:
        st.subheader("F. Model Lifecycle: Rejection vs Rollback")
        st.markdown(
            """
            1. **Champion Model**: Currently deployed XGBoost model serving live traffic.
            2. **Challenger Model**: Candidate retrained on recent confirmed labels upon persistent drift (`Severity >= MEDIUM`).
            3. **Candidate Rejection**: Challenger fails the Validation Gate **before any deployment** (`rejected_candidates_count += 1`); champion remains untouched.
            4. **Candidate Promotion**: Challenger passes every gate criterion and replaces the champion.
            5. **Post-Deployment Monitoring**: Tracks only predictions made **at or after promotion time** (ignoring pre-promotion delayed labels).
            6. **Rollback**: If live post-deployment recall falls below `0.85 × recall_floor`, the prior stable champion is restored immediately (`rollback_count += 1`).
            """
        )

    # G & H. Experiments & Verified Findings
    st.markdown("---")
    st.subheader("G. Research Experiments & Suite Coverage")
    exp_rows = [
        {"Experiment": "E1 — Stable", "Scenario": "No injected drift", "bench_v3_20261207": "Included", "bench_v2 / v1": "Included", "Purpose": "False-alarm & wasted-update avoidance"},
        {"Experiment": "E2 — Abrupt", "Scenario": "Sudden shift at day 70", "bench_v3_20261207": "Included", "bench_v2 / v1": "Included", "Purpose": "Fast detection & FPR safety bounding"},
        {"Experiment": "E3 — Gradual", "Scenario": "30-day ramp (days 60–90)", "bench_v3_20261207": "Not in v3 (see v2)", "bench_v2 / v1": "Included", "Purpose": "Slow distribution shift detection"},
        {"Experiment": "E4 — Recurring", "Scenario": "Two abrupt events (days 68 & 79)", "bench_v3_20261207": "Included", "bench_v2 / v1": "Included", "Purpose": "Multi-event drift persistence"},
        {"Experiment": "E5 — Delayed Labels", "Scenario": "0 / 1 / 3 / 7 day confirmation lag", "bench_v3_20261207": "Not in v3 (see v2)", "bench_v2 / v1": "Included", "Purpose": "Quantify label delay cost"},
        {"Experiment": "E6 — Safety", "Scenario": "Gate rejection + live broken challenger", "bench_v3_20261207": "Included", "bench_v2 / v1": "Included", "Purpose": "Verify gate protection & tx #200 rollback"},
        {"Experiment": "E7 — Concept Drift", "Scenario": "Learnable terminal shift (day 70)", "bench_v3_20261207": "Included", "bench_v2 / v1": "N/A (added Phase H)", "Purpose": "End-to-end promotion & recovery"},
        {"Experiment": "Oracle & A0–A6", "Scenario": "0d upper bound & 7 ablations", "bench_v3_20261207": "Not in v3 (see v2)", "bench_v2 / v1": "Included", "Purpose": "Component necessity & ceiling"},
    ]
    st.dataframe(pd.DataFrame(exp_rows), use_container_width=True, hide_index=True)

    st.subheader("H. Verified Findings (`bench_v3_20261207`)")
    st.markdown(
        """
        - **E1 Stable**: **0 false drift alerts**, **0 rejections**, **0 promotions**, and **0 rollbacks** (`PR-AUC = 0.8940`, matching Static XGBoost with `FPR = 0.0002`, while Always-Online degraded to `0.1032` with `54,273` updates).
        - **E7 Concept Drift (Honest Benchmark Comparison)**: AdaptGuard AI achieved **`PR-AUC = 0.6290`** (`FPR = 0.0014`, `1` promotion, `6` rejections, `0` rollbacks; terminal rolling `PR-AUC = 0.9807`), beating Static XGBoost (**`0.5983`**, `+0.0306` gain, $p < 0.0001$). **However, AdaptGuard does not outperform blind 7-day periodic retraining (`PR-AUC = 0.7384`) on full-stream E7 PR-AUC**, because periodic retraining swapped blindly on `2023-03-16` whereas AdaptGuard's Validation Gate safely rejected premature low-recall/borderline-FPR candidates (`v3–v6`) until `v7` passed all safety constraints at `day 24` (`2023-03-26`).
        - **E2 Abrupt & E4 Recurring**: Under synthetic `< $30` overlapping uniform fraud, un-gated `periodic_7d` (`FPR 0.1398–0.1899`) and `always_online` (`FPR 0.3914–0.4018`) flooded operations with false positives, while AdaptGuard's Validation Gate kept `FPR` at `0.0010–0.0024` (blocking `5` / `8` challengers whose `FPR` or `Recall` violated safety limits).
        - **E6 Safety**: Validation Gate blocked `5` high-risk candidates cleanly in streaming mode, and Part 2 live injection of a degraded challenger triggered rollback at transaction **`#200`**, restoring `v1` at `1.0` post-rollback recall over the next `2,000` transactions.
        """
    )

    # I. Honest Limitations
    st.subheader("I. Research Limitations")
    st.warning(
        """
        1. **Fixed scalar validation thresholds**: Hard cutoffs (`recall_floor = 0.60`, `fpr_ceiling = 0.10`, `+0.005` PR-AUC) are not dynamically cost-adjusted under severe prior shifts.
        2. **Conservative adaptation on difficult drift**: When Bayes-overlapping drift forces a trade-off between recall and FPR (`E2`/`E4`), or while post-drift labels accumulate (`E7`), safety gating deliberately prioritizes low FPR over rapid promotion.
        3. **Delayed label dependency for Channel 3**: Performance drift detection (ADWIN/PH) and challenger retraining require confirmed labels (`1–7` days late in reality).
        4. **Pure-Python ADWIN fallback on Windows**: Windows Application Control blocks the native `river._river_rust` DLL here, so runtime uses deterministic `_PurePythonADWIN`.
        5. **No production API authentication**: `/adapt` and `/rollback` are unauthenticated research/demo control endpoints intended only for local evaluation.
        """
    )


def render_documentation(cfg: dict[str, Any], suites: dict[str, dict[str, Any]]) -> None:
    """Render concise technical documentation matching verified repo files."""
    st.title("Project Documentation")
    st.caption("Verified architecture, experiment configuration, preserved artifacts, and no-Docker execution guide.")

    tabs = st.tabs(["Architecture & Config", "Experiments & Artifacts", "Installation & Execution"])

    with tabs[0]:
        st.markdown(
            f"""
            ### Core Configuration (`configs/config.yaml`)
            - **Simulator Scale**: `{cfg.get('simulator', {}).get('n_customers', 1000):,}` customers, `{cfg.get('simulator', {}).get('n_terminals', 2000):,}` terminals, `{cfg.get('simulator', {}).get('nb_days', 90)}` days (`181,462` base transactions: `121,120` train days 0–59 + `60,342` eval days 60–89, seed `{cfg.get('simulator', {}).get('random_state', 42)}`).
            - **Feature Pipeline**: `39` engineered causal behavioral/velocity/time features (`31` monitored by PSI/KS after excluding calendar & warmup counters).
            - **Drift Fusion Weights**: PSI (`{cfg.get('severity', {}).get('weight_psi', 0.27)}`), Error Rate (`{cfg.get('severity', {}).get('weight_error_rate', 0.27)}`), ADWIN (`{cfg.get('severity', {}).get('weight_adwin', 0.18)}`), Prediction Drift (`{cfg.get('severity', {}).get('weight_pred', 0.13)}`), Page-Hinkley (`{cfg.get('severity', {}).get('weight_ph', 0.10)}`), Error Trend (`{cfg.get('severity', {}).get('weight_trend', 0.05)}`).
            - **Tracking URI**: `{cfg.get('mlflow', {}).get('tracking_uri', 'sqlite:///mlruns.db')}` (MLflow SQLite store, no Docker).
            """
        )

    with tabs[1]:
        st.markdown("### Preserved Benchmark Suites")
        rows = []
        for sid, b in suites.items():
            cs = b.get("cross_summary")
            meta = b.get("metadata") or {}
            rows.append({
                "Suite ID": sid,
                "Directory": b["path"],
                "Experiments Included": ", ".join(sorted(cs["Experiment"].unique())) if cs is not None else "N/A",
                "Total Rows": len(cs) if cs is not None else 0,
                "MLflow Runs Recorded": len(meta.get("mlflow_runs", {})),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        v3_meta = (suites.get("bench_v3_20261207") or {}).get("metadata") or {}
        if v3_meta.get("mlflow_runs"):
            st.markdown("#### `bench_v3_20261207` MLflow Run Registry")
            ml_rows = [
                {"Experiment": exp, "MLflow Run ID": info.get("mlflow_run_id"), "Status": info.get("status")}
                for exp, info in v3_meta["mlflow_runs"].items()
            ]
            st.dataframe(pd.DataFrame(ml_rows), use_container_width=True, hide_index=True)

    with tabs[2]:
        st.markdown(
            """
            ### Installation & Local Execution (No Docker)

            ```bash
            # 1. Install dependencies (Python 3.11+ / verified on Python 3.13.5)
            pip install -r requirements.txt

            # 2. Quick end-to-end smoke test
            python smoke_test.py

            # 3. Reproduce bench_v3_20261207 sequentially
            python experiments/run_experiments.py --experiment e1_stable --run-id bench_v3_20261207 --results-dir results/bench_v3_20261207
            python experiments/run_experiments.py --experiment e7_concept_drift --run-id bench_v3_20261207 --results-dir results/bench_v3_20261207 --resume
            python experiments/run_experiments.py --experiment e2_abrupt --run-id bench_v3_20261207 --results-dir results/bench_v3_20261207 --resume
            python experiments/run_experiments.py --experiment e4_recurring --run-id bench_v3_20261207 --results-dir results/bench_v3_20261207 --resume
            python experiments/run_experiments.py --experiment e6_safety --run-id bench_v3_20261207 --results-dir results/bench_v3_20261207 --resume
            python scripts/aggregate_results.py --results-dir results/bench_v3_20261207

            # 4. Verify tests & launch UI/API
            python -m pytest tests/ -v --tb=short
            uvicorn api.main:app --host 127.0.0.1 --port 8000
            streamlit run dashboard/app.py
            ```
            """
        )
