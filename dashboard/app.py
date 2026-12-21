"""
AdaptGuard AI — Research & Operational Monitoring Dashboard
Multi-page Streamlit interface backed by the FastAPI service and verified
benchmark artifacts (bench_v3_20261207, bench_v2_20261204, bench_20261204).

Run with: streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# Ensure sibling imports work whether executed via `streamlit run` or imported as `dashboard.app`
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dashboard.data_loader import (
    get_available_suites,
    load_comparison_json,
    load_e7_quality_archive,
    load_e7_registry_records,
    load_project_config,
    load_suite_bundle,
)
from dashboard.pages_guide import render_documentation, render_how_it_works
from dashboard.ui_theme import inject_theme_css, render_kpi_card, style_plotly


API_URL = os.environ.get("ADAPTGUARD_API_URL", "http://127.0.0.1:8000")


@st.cache_data(ttl=60, show_spinner=False)
def _cached_config() -> dict[str, Any]:
    return load_project_config()


@st.cache_data(ttl=60, show_spinner=False)
def _cached_suite(suite_id: str) -> dict[str, Any]:
    return load_suite_bundle(suite_id)


@st.cache_data(ttl=60, show_spinner=False)
def _cached_comparison(suite_id: str, exp_name: str) -> Optional[dict[str, Any]]:
    return load_comparison_json(suite_id, exp_name)


@st.cache_data(ttl=60, show_spinner=False)
def _cached_e7_records() -> list[dict[str, Any]]:
    return load_e7_registry_records()


@st.cache_data(ttl=60, show_spinner=False)
def _cached_quality_archive(suite_id: str) -> dict[str, dict[str, Any]]:
    return load_e7_quality_archive(suite_id)

NAV_PAGES = [
    "Overview",
    "Live Fraud Monitoring",
    "Drift Detection",
    "Adaptive Learning",
    "Model Performance",
    "Recovery & Events",
    "Data Quality",
    "Project Documentation",
    "How This Project Works",
]


# ============================================================
# API Helpers (preserved for tests & safe error handling)
# ============================================================

def fetch_api(endpoint: str, default: dict, timeout: float = 2.0) -> dict:
    """GET helper returning fallback default cleanly when offline or HTTP error."""
    try:
        r = requests.get(f"{API_URL}{endpoint}", timeout=timeout)
        if not r.ok:
            return default
        data = r.json()
        return data if isinstance(data, dict) else default
    except Exception:
        return default


def post_api(endpoint: str, payload: Optional[dict] = None, timeout: float = 3.0) -> dict:
    """POST helper preserving exact HTTP status & detail so callers never fake success."""
    try:
        r = requests.post(f"{API_URL}{endpoint}", json=payload or {}, timeout=timeout)
        try:
            body = r.json()
            if not isinstance(body, dict):
                body = {"response": body}
        except Exception:
            body = {"detail": r.text or f"HTTP {r.status_code}"}
        body["_http_ok"] = bool(r.ok)
        body["_status_code"] = r.status_code
        return body
    except Exception as exc:
        return {"_http_ok": False, "_status_code": None, "error": str(exc), "detail": str(exc)}


# ============================================================
# Page Sections
# ============================================================

def _render_overview(
    palette: dict[str, str],
    health: dict,
    api_online: bool,
    model_data: dict,
    model_available: bool,
    drift_data: dict,
    channels_data: dict,
    metrics_data: dict,
    suites: dict[str, dict[str, Any]],
) -> None:
    st.title("AdaptGuard AI — Adaptive Fraud Monitoring")
    st.caption(
        "Drift-aware selective model adaptation under evolving payment fraud distributions. "
        "Combines live FastAPI telemetry with verified research benchmarks."
    )

    if not api_online:
        st.warning(
            f"FastAPI backend at `{API_URL}` is unreachable. Live telemetry counters are inactive; "
            "verified historical benchmarks remain accessible below."
        )

    champion_str = f"v{model_data['production_version']}" if model_available else "None loaded"
    champion_sub = (
        f"{model_data.get('model_name', 'production')}"
        if model_available
        else "Live registry has no active champion"
    )
    lifecycle = channels_data.get("adaptation_lifecycle", {})
    n_adapt = model_data.get("adaptation_count", lifecycle.get("adaptation_count", 0)) if model_available else 0
    n_rej = model_data.get("rejection_count", lifecycle.get("rejection_count", 0)) if model_available else 0
    n_roll = model_data.get("rollback_count", lifecycle.get("rollback_count", 0)) if model_available else 0
    sev = drift_data.get("severity_level", "NONE")
    sev_color = {
        "NONE": palette["success"],
        "LOW": palette["cyan"],
        "MEDIUM": palette["warning"],
        "HIGH": palette["danger"],
        "CRITICAL": palette["danger"],
    }.get(sev, palette["muted"])

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi_card(
            "System Health",
            "ONLINE" if api_online else "OFFLINE",
            f"API @ {API_URL}",
            accent=palette["success"] if api_online else palette["danger"],
            palette=palette,
        )
    with k2:
        render_kpi_card("Champion Model", champion_str, champion_sub, accent=palette["primary"], palette=palette)
    with k3:
        render_kpi_card(
            "Transactions Scored",
            f"{health.get('n_predictions', 0):,}",
            f"Eval samples: {metrics_data.get('n_samples', 0):,}",
            accent=palette["cyan"],
            palette=palette,
        )
    with k4:
        pr_auc = metrics_data.get("pr_auc", 0.0)
        rec = metrics_data.get("recall", 0.0)
        render_kpi_card(
            "Live PR-AUC / Recall",
            f"{pr_auc:.4f} / {rec:.4f}",
            f"Precision {metrics_data.get('precision', 0.0):.4f} · FPR {metrics_data.get('fpr', 0.0):.4f}",
            accent=palette["purple"],
            palette=palette,
        )
    with k5:
        render_kpi_card(
            "Drift Severity",
            sev,
            f"Fusion score: {drift_data.get('severity_score', 0.0):.4f} · PSI {drift_data.get('max_psi', 0.0):.4f}",
            accent=sev_color,
            palette=palette,
        )
    with k6:
        render_kpi_card(
            "Lifecycle Stats",
            f"{n_adapt} / {n_rej} / {n_roll}",
            "Promoted / Rejected / Rollback",
            accent=palette["warning"],
            palette=palette,
        )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.4, 1.0])
    with col_left:
        st.markdown("### Verified Benchmark Highlights (`bench_v3_20261207`)")
        v3 = suites.get("bench_v3_20261207", {})
        cs = v3.get("cross_summary")
        if cs is not None:
            ag_rows = cs[cs["Model"] == "adaptguard_ai"][
                ["Experiment", "Drift", "PR-AUC", "Recall", "Precision", "FPR", "Business_Cost_C1", "Adaptations", "Rejections", "Rollbacks"]
            ]
            st.dataframe(ag_rows, use_container_width=True, hide_index=True)
            st.caption(
                "Verified over identical N = 60,342 chronological evaluation streams (delay = 3 days). "
                "Zero false alarms on E1 Stable; selective promotion (+0.0306 PR-AUC vs Static) on E7 Concept Drift."
            )
        else:
            st.info("No `bench_v3_20261207` summary CSV found on disk.")

    with col_right:
        st.markdown("### Live Controller Snapshot")
        st.markdown(
            f"""
            <div class="ag-card">
              <div style="margin-bottom:8px"><b>Severity Explanation:</b> {drift_data.get('explanation', 'Not initialized')}</div>
              <div style="margin-bottom:6px"><b>Channel 1 (Data PSI, label-free):</b> max PSI = <code>{drift_data.get('max_psi', 0.0):.4f}</code> · alert = <code>{drift_data.get('data_drift_detected', False)}</code></div>
              <div style="margin-bottom:6px"><b>Channel 2 (Prediction, label-free):</b> mean shift = <code>{drift_data.get('pred_mean_shift', 0.0):.4f}</code> · drift = <code>{drift_data.get('pred_drift_detected', False)}</code></div>
              <div style="margin-bottom:6px"><b>Channel 3 (Performance, delayed labels):</b> ADWIN = <code>{drift_data.get('adwin_signal', False)}</code> · error rate = <code>{drift_data.get('error_rate', 0.0):.4f}</code></div>
              <div><b>Persistence Gate:</b> any = <code>{channels_data.get('persistence', {}).get('any_channel_persistent', False)}</code> · all = <code>{channels_data.get('persistence', {}).get('all_channels_persistent', False)}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_live_monitoring(
    palette: dict[str, str],
    api_online: bool,
    model_available: bool,
) -> None:
    st.title("Live Fraud Monitoring")
    st.caption("Submit transactions to `POST /predict`, inspect real-time probability & latency, and track confirmed labels when available.")

    if not api_online:
        st.error(f"FastAPI backend at `{API_URL}` is offline. Start `uvicorn api.main:app` to enable live scoring.")
    elif not model_available:
        st.warning(
            "Backend `/health` reports `production_model = None`. Submitting `/predict` will return HTTP 503 "
            "until a production model is registered in the API's `ModelRegistry` (`models/registry_index.json`)."
        )

    left, right = st.columns([1.0, 1.4])
    with left:
        st.markdown("#### Score Single Transaction (`POST /predict`)")
        with st.form("predict_tx_form"):
            tx_id = st.number_input("Transaction ID", min_value=1, value=int(len(st.session_state.prediction_history) + 1), step=1)
            tx_amount = st.number_input("Transaction Amount ($)", min_value=0.01, value=145.50, step=10.0)
            customer_id = st.text_input("Customer ID", value="CUST_0042")
            terminal_id = st.text_input("Terminal ID", value="TERM_0108")
            tx_dt = st.text_input("Transaction Datetime (ISO)", value=datetime.now().strftime("%Y-%m-%dT%H:%M:%S"))
            actual_opt = st.selectbox("Known Ground Truth (if available later)", ["Pending / Unknown", "0 — Legitimate", "1 — Fraud"])
            custom_feat = st.text_area("Optional Full Features JSON", value="", height=80, placeholder='{"TX_AMOUNT": 145.5, "TX_HOUR": 14}')
            submitted = st.form_submit_button("Score Transaction", use_container_width=True)

        if submitted:
            features_dict = None
            parse_err = None
            if custom_feat.strip():
                try:
                    parsed = json.loads(custom_feat)
                    if not isinstance(parsed, dict):
                        parse_err = "Features JSON must be a JSON object."
                    else:
                        features_dict = parsed
                except Exception as exc:
                    parse_err = f"Invalid JSON: {exc}"

            if parse_err:
                st.error(parse_err)
            else:
                payload = {
                    "transaction_id": int(tx_id),
                    "tx_datetime": tx_dt,
                    "customer_id": customer_id,
                    "terminal_id": terminal_id,
                    "tx_amount": float(tx_amount),
                    "features": features_dict,
                }
                res = post_api("/predict", payload)
                if res.get("_http_ok"):
                    actual_val: Optional[int] = None
                    if actual_opt.startswith("0"):
                        actual_val = 0
                    elif actual_opt.startswith("1"):
                        actual_val = 1
                    st.session_state.prediction_history.append({
                        "transaction_id": res.get("transaction_id"),
                        "tx_amount": float(tx_amount),
                        "fraud_probability": res.get("fraud_probability"),
                        "decision": res.get("decision"),
                        "predicted_label": 1 if res.get("decision") == "FRAUD" else 0,
                        "actual_label": actual_val if actual_val is not None else "Pending",
                        "model_version": f"v{res.get('model_version')}",
                        "latency_ms": res.get("inference_latency_ms"),
                        "timestamp": res.get("timestamp"),
                    })
                    st.success(
                        f"Scored TX #{res.get('transaction_id')}: **{res.get('decision')}** "
                        f"(prob = `{res.get('fraud_probability'):.4f}`, model `v{res.get('model_version')}`, "
                        f"`{res.get('inference_latency_ms')} ms`)"
                    )
                else:
                    st.error(f"Prediction failed (HTTP {res.get('_status_code')}): {res.get('detail', 'Unknown error')}")

    with right:
        st.markdown("#### Session Prediction History (Real API Responses)")
        hist = st.session_state.prediction_history
        if not hist:
            st.info("No live predictions scored in this session yet. Submit a transaction on the left to inspect real `/predict` outputs.")
        else:
            df_h = pd.DataFrame(hist)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Scored Count", len(df_h))
            with c2:
                st.metric("Flagged FRAUD", int((df_h["decision"] == "FRAUD").sum()))
            with c3:
                labeled = df_h[df_h["actual_label"] != "Pending"]
                if len(labeled) > 0:
                    matches = int((labeled["predicted_label"] == labeled["actual_label"]).sum())
                    st.metric("Confirmed Matches", f"{matches}/{len(labeled)}")
                else:
                    st.metric("Confirmed Matches", "0 labeled")

            fig = go.Figure(
                go.Scatter(
                    x=list(range(1, len(df_h) + 1)),
                    y=df_h["fraud_probability"],
                    mode="lines+markers",
                    name="Fraud Probability",
                    line=dict(color=palette["primary"], width=2),
                    marker=dict(size=7),
                )
            )
            fig.add_hline(y=0.5, line_dash="dash", line_color=palette["danger"], annotation_text="Threshold 0.50")
            fig.update_yaxes(range=[0.0, 1.0])
            style_plotly(fig, palette, height=260, y_title="Fraud Probability", x_title="Request #")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(df_h.iloc[::-1], use_container_width=True, hide_index=True)


def _render_drift_detection(
    palette: dict[str, str],
    drift_data: dict,
    channels_data: dict,
    suites: dict[str, dict[str, Any]],
) -> None:
    st.title("Three-Channel Drift Detection")
    st.caption("Strict separation between immediate label-free monitors (Channels 1 & 2) and delayed label-dependent monitoring (Channel 3).")

    c1_info = channels_data.get("channel_1_data", {})
    c2_info = channels_data.get("channel_2_prediction", {})
    c3_info = channels_data.get("channel_3_performance", {})
    pers = channels_data.get("persistence", {})

    col1, col2, col3 = st.columns(3)
    with col1:
        render_kpi_card(
            "Ch1: Data Drift (Label-Free)",
            "ALERT" if c1_info.get("drift_detected", drift_data.get("data_drift_detected")) else "STABLE",
            f"Max PSI: {c1_info.get('max_psi', drift_data.get('max_psi', 0.0)):.4f} · Pers frac: {c1_info.get('persistence_frac', 0.0):.2f}",
            accent=palette["warning"] if c1_info.get("drift_detected") else palette["success"],
            palette=palette,
        )
    with col2:
        render_kpi_card(
            "Ch2: Prediction Drift (Label-Free)",
            "ALERT" if c2_info.get("drift_detected", drift_data.get("pred_drift_detected")) else "STABLE",
            f"MeanShift: {c2_info.get('mean_shift', 0.0):.4f} · EntropyΔ: {c2_info.get('entropy_delta', 0.0):+.4f} · Seen: {c2_info.get('scores_seen', 0):,}",
            accent=palette["warning"] if c2_info.get("drift_detected") else palette["cyan"],
            palette=palette,
        )
    with col3:
        render_kpi_card(
            "Ch3: Performance Drift (Label-Required)",
            "DRIFT" if c3_info.get("adwin_signal", drift_data.get("adwin_signal")) else "STABLE",
            f"ADWIN: {c3_info.get('adwin_signal', False)} · PH: {c3_info.get('ph_signal', False)} · Err: {c3_info.get('error_rate', 0.0):.4f}",
            accent=palette["danger"] if c3_info.get("adwin_signal") else palette["primary"],
            palette=palette,
        )

    st.markdown(
        f"""
        <div class="ag-callout">
          <b>Live Persistence &amp; Severity Fusion:</b>
          Severity = <b>{drift_data.get('severity_level', 'NONE')}</b> (<code>{drift_data.get('severity_score', 0.0):.4f}</code>) ·
          Any channel persistent: <code>{pers.get('any_channel_persistent', False)}</code> ·
          All channels persistent: <code>{pers.get('all_channels_persistent', False)}</code> ·
          <i>{channels_data.get('note', drift_data.get('explanation', ''))}</i>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Verified Experiment Detection Timeline (`bench_v3_20261207`)")
    tl_df = (suites.get("bench_v3_20261207") or {}).get("timeline_summary")
    if tl_df is not None and not tl_df.empty:
        cols_keep = [
            c for c in [
                "Experiment", "Drift_Type", "Onset_Day", "Detection_Day",
                "Persistence_Day", "Decision_Day", "Promotion_Day",
                "Detection_Delay_Days", "Confirmation_Delay_Days", "Adaptation_Delay_Days",
            ]
            if c in tl_df.columns
        ]
        st.dataframe(tl_df[cols_keep], use_container_width=True, hide_index=True)

    st.markdown("### Verified E7 Concept-Drift Trajectory (`e7_concept_drift_comparison.json`)")
    e7_json = _cached_comparison("bench_v3_20261207", "e7_concept_drift")
    if e7_json and "models" in e7_json:
        fig = go.Figure()
        colors = {
            "static_xgboost": palette["muted"],
            "periodic_7d": palette["cyan"],
            "always_online": palette["danger"],
            "adaptguard_ai": palette["primary"],
        }
        for model_key, label in [
            ("static_xgboost", "Static XGBoost"),
            ("periodic_7d", "Periodic (7d)"),
            ("always_online", "Always-Online SGD"),
            ("adaptguard_ai", "AdaptGuard AI"),
        ]:
            rh = e7_json["models"].get(model_key, {}).get("rolling_history", [])
            if rh:
                fig.add_trace(
                    go.Scatter(
                        x=list(range(1, len(rh) + 1)),
                        y=[pt["pr_auc"] for pt in rh],
                        name=label,
                        line=dict(color=colors[model_key], width=2.5 if model_key == "adaptguard_ai" else 1.8),
                    )
                )
        style_plotly(fig, palette, height=340, y_title="Rolling PR-AUC", x_title="Evaluation Window Index (pre-drift → day 70 onset → recovery)")
        fig.update_yaxes(range=[0.0, 1.05])
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("`e7_concept_drift_comparison.json` not available in `results/bench_v3_20261207/`.")


def _render_adaptive_learning(
    palette: dict[str, str],
    cfg: dict[str, Any],
    model_data: dict,
    model_available: bool,
    history_data: dict,
    suites: dict[str, dict[str, Any]],
) -> None:
    st.title("Adaptive Learning & Validation Gate")
    st.caption("Champion/challenger retraining strategies, strict gate criteria, promotion/rejection audit, and E7 trace inspection.")

    adapt_cfg = cfg.get("adaptation", {})
    gate_cfg = adapt_cfg.get("gate", {})
    g1, g2, g3, g4, g5 = st.columns(5)
    with g1:
        render_kpi_card("Active Strategy", str(adapt_cfg.get("challenger_strategy", "recent_only")), f"{adapt_cfg.get('candidate_window_days', 14)}d candidate window", palette["primary"], palette)
    with g2:
        render_kpi_card("PR-AUC Margin", f"+{gate_cfg.get('prauc_improvement', 0.005):.3f}", "Required over champion", palette["cyan"], palette)
    with g3:
        render_kpi_card("Recall Floor", f"{gate_cfg.get('recall_floor', 0.60):.2f}", "Minimum fraud recall", palette["success"], palette)
    with g4:
        render_kpi_card("FPR Ceiling", f"{gate_cfg.get('fpr_ceiling', 0.10):.2f}", "Maximum false-alarm rate", palette["warning"], palette)
    with g5:
        render_kpi_card("Latency / Samples", f"<= {gate_cfg.get('latency_ceiling_ms', 50)} ms", f"Min val samples: {gate_cfg.get('min_val_samples', 50)}", palette["purple"], palette)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # Live controller history
    st.markdown("### Live Controller Adaptation History (`/history`)")
    if model_available and history_data.get("events"):
        st.dataframe(pd.DataFrame(history_data["events"]), use_container_width=True, hide_index=True)
    else:
        st.info("No live `/history` adaptation cycles recorded on the connected API instance.")

    # Verified E7 Champion-Challenger Candidate Trace
    st.markdown("### Verified `E7 Concept Drift` Candidate Evaluation Trace (`bench_v3_20261207`)")
    records = _cached_e7_records()
    if records:
        trace_rows = []
        for r in records:
            ver = r.get("version")
            status = r.get("status")
            reason = r.get("rollback_reason") or (
                "Initial production champion (baseline XGBoost)"
                if ver == 1
                else ("Validation Gate PASSED — promoted to production" if status == "production" else "Archived")
            )
            trace_rows.append({
                "Version": f"v{ver}",
                "Role": "Champion (Active)" if status == "production" else "Challenger / Archived",
                "Status": status,
                "Confirmed Window Start": str(r.get("train_start", ""))[:19],
                "Confirmed Window End": str(r.get("train_end", ""))[:19],
                "Gate Outcome & Explanation": reason,
            })
        st.dataframe(pd.DataFrame(trace_rows), use_container_width=True, hide_index=True)
        st.caption(
            "Candidates `v2`–`v6` were rejected safely before production exposure because pre-drift contamination lowered "
            "validation recall below `0.60` (`v3`–`v5`) or exceeded `0.10` FPR (`v6` = `0.1022`). Once sufficient post-drift labels "
            "accumulated, `v7` passed all checks and promoted cleanly; `v8` was skipped for redundant `< +0.005` gain."
        )

    # Ablation Study (bench_v2_20261204)
    ab_df = (suites.get("bench_v2_20261204") or {}).get("ablation")
    if ab_df is not None and not ab_df.empty:
        st.markdown("### Component Ablation (`bench_v2_20261204`, `E2 Abrupt`)")
        st.dataframe(ab_df, use_container_width=True, hide_index=True)


def _render_model_performance(
    palette: dict[str, str],
    suites: dict[str, dict[str, Any]],
) -> None:
    st.title("Model Performance & Benchmark Comparisons")
    st.caption("Verified prequential evaluation across Static XGBoost, Periodic (7d), Always-Online SGD, and AdaptGuard AI.")

    avail = [k for k in ["bench_v3_20261207", "bench_v2_20261204", "bench_20261204"] if k in suites]
    if not avail:
        st.error("No benchmark result directories found in `results/`.")
        return

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        suite_id = st.selectbox("Select Verified Benchmark Suite", avail, index=0)
    with c2:
        metric = st.selectbox("Primary Comparison Metric", ["PR-AUC", "Recall", "Precision", "FPR", "F2", "Business_Cost_C1"], index=0)

    bundle = suites[suite_id]
    cs = bundle.get("cross_summary")
    if cs is None or cs.empty:
        st.warning(f"No `cross_experiment_summary.csv` found for `{suite_id}`.")
        return

    model_colors = {
        "static_xgboost": palette["muted"],
        "periodic_7d": palette["cyan"],
        "always_online": palette["danger"],
        "adaptguard_ai": palette["primary"],
    }
    fig = px.bar(
        cs,
        x="Experiment",
        y=metric,
        color="Model",
        barmode="group",
        color_discrete_map=model_colors,
        hover_data=["PR-AUC", "Recall", "Precision", "FPR", "F2", "Adaptations", "Rejections", "Rollbacks"],
    )
    style_plotly(fig, palette, height=380, y_title=metric, x_title="Experiment")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"#### Full Quantitative Table (`{suite_id}`)")
    st.dataframe(
        cs[["Experiment", "Drift", "Delay(d)", "Model", "PR-AUC", "Recall", "Precision", "FPR", "F2", "Business_Cost_C1", "Adaptations", "Rejections", "Rollbacks"]],
        use_container_width=True,
        hide_index=True,
    )

    # Historical rolling curve selector for any available comparison JSON in suite
    comp_list = bundle.get("comparisons", [])
    if comp_list:
        st.markdown("#### Historical Rolling PR-AUC Curve")
        default_idx = comp_list.index("e7_concept_drift") if "e7_concept_drift" in comp_list else 0
        sel_exp = st.selectbox("Inspect Rolling PR-AUC Trace", comp_list, index=default_idx)
        comp_json = _cached_comparison(suite_id, sel_exp)
        if comp_json and "models" in comp_json:
            fig_rh = go.Figure()
            for m_key, m_val in comp_json["models"].items():
                rh = m_val.get("rolling_history", [])
                if rh:
                    fig_rh.add_trace(
                        go.Scatter(
                            x=list(range(1, len(rh) + 1)),
                            y=[pt["pr_auc"] for pt in rh],
                            name=m_key,
                            line=dict(color=model_colors.get(m_key, palette["purple"]), width=2.4 if m_key == "adaptguard_ai" else 1.7),
                        )
                    )
            style_plotly(fig_rh, palette, height=320, y_title="Rolling PR-AUC", x_title="Chronological Window Index")
            fig_rh.update_yaxes(range=[0.0, 1.05])
            st.plotly_chart(fig_rh, use_container_width=True)

    es = bundle.get("effect_sizes")
    if es is not None and not es.empty:
        st.markdown(f"#### Paired Statistical Effect Sizes (`{suite_id}/effect_size_table.csv`)")
        st.dataframe(es, use_container_width=True, hide_index=True)


def _render_recovery_events(
    palette: dict[str, str],
    events_data: dict,
    timeline_data: dict,
    suites: dict[str, dict[str, Any]],
) -> None:
    st.title("Recovery Timeline & Lifecycle Events")
    st.caption("Tracks the 8-stage drift lifecycle and distinguishes pre-deployment Candidate Rejection from post-deployment Rollback.")

    st.markdown(
        f"""
        <div class="ag-callout">
          <b>Critical Distinction — Rejection vs. Rollback:</b><br/>
          • <b>Candidate Rejection</b> (<code>REJECT</code>): Candidate fails the Validation Gate <i>before reaching production</i>; active champion continues undisturbed.<br/>
          • <b>Post-Deployment Rollback</b> (<code>ROLLBACK</code>): Previously promoted model degrades on confirmed post-promotion predictions and is reverted to the prior stable champion.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Live /timeline 8 stages
    st.markdown("### Live 8-Stage Detection & Recovery Timeline (`GET /timeline`)")
    tl_list = timeline_data.get("timelines", [])
    if not tl_list:
        st.info("Live `/timeline` has no active streaming event recorded (`timelines = []`).")
    else:
        tl = tl_list[0]
        stages = [
            ("1. Drift Onset", tl.get("onset_day")),
            ("2. Detection", tl.get("detection_day")),
            ("3. Persistence", tl.get("persistence_day")),
            ("4. Decision", tl.get("decision_day")),
            ("5. Train", tl.get("training_day")),
            ("6. Validation", tl.get("validation_day")),
            ("7. Promote / Reject", tl.get("promotion_day") if tl.get("promotion_day") is not None else tl.get("rejection_day")),
            ("8. Recovery", tl.get("recovery_day")),
        ]
        cols = st.columns(8)
        for col, (label, day_val) in zip(cols, stages):
            with col:
                val_txt = f"Day {day_val}" if day_val is not None else "Pending / N/A"
                color = palette["success"] if day_val is not None else palette["muted"]
                st.markdown(
                    f"<div class='ag-step-box' style='border-top-color:{color}'><div style='font-size:11px;font-weight:700;color:{palette['muted']}'>{label}</div>"
                    f"<div style='font-size:14px;font-weight:700;color:{color};margin-top:8px'>{val_txt}</div></div>",
                    unsafe_allow_html=True,
                )

    # Live /events log with state filter
    st.markdown("### Live Lifecycle Events (`GET /events`)")
    state_filter = st.selectbox("Filter Lifecycle State", ["ALL", "TRAIN", "VALIDATE", "PROMOTE", "REJECT", "ROLLBACK", "MONITOR"])
    q = "" if state_filter == "ALL" else f"?state={state_filter}&limit=50"
    filtered_ev = fetch_api(f"/events{q}", events_data) if state_filter != "ALL" else events_data
    ev_rows = filtered_ev.get("events", [])
    if ev_rows:
        st.dataframe(pd.DataFrame(ev_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No live lifecycle events recorded on `/events`.")

    # Verified E6 Rollback & Lifecycle Summary from bench_v3_20261207
    v3 = suites.get("bench_v3_20261207") or {}
    e6 = v3.get("e6_safety")
    cost_df = v3.get("cost_summary")
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("### Verified E6 Controlled Rollback (`e6_safety_summary.json`)")
        if e6 and "controlled_rollback" in e6:
            cb = e6["controlled_rollback"]
            st.markdown(
                f"""
                <div class="ag-card">
                  <div><b>Streaming Rejections (Part 1):</b> {e6.get('rejection_count')} candidates blocked before deploy (`rollback_count = {e6.get('rollback_count')}`)</div>
                  <div style="margin-top:6px"><b>Live Degraded Challenger (Part 2):</b> Promoted bad <code>v{cb.get('promoted_bad_version')}</code> → triggered rollback at <b>tx #{cb.get('rollback_at_tx')}</b></div>
                  <div style="margin-top:6px"><b>Restored Champion:</b> <code>v{cb.get('restored_version')}</code> · Post-rollback recall (next 2,000 tx): <b>{cb.get('post_rollback_recall_2k')}</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with c_right:
        st.markdown("### Verified Lifecycle Overhead (`cost_summary.csv`)")
        if cost_df is not None and not cost_df.empty:
            st.dataframe(
                cost_df[["Experiment", "Challenger_Trainings", "Promotions", "Rejections", "Rollbacks", "Total_Train_Time_s"]],
                use_container_width=True,
                hide_index=True,
            )


def _render_data_quality(
    palette: dict[str, str],
    quality_data: dict,
) -> None:
    st.title("Operational Data Quality")
    st.caption("Monitors stream integrity & batch label sanity independently — strictly decoupled from drift fusion & model adaptation.")

    st.markdown(
        f"""
        <div class="ag-callout">
          <b>Architectural Separation Invariant:</b> Operational data-quality errors and statistical envelope warnings
          <b>never</b> feed <code>DriftOrchestrator</code>, <code>DriftFusion</code>, or <code>SeverityEstimator</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if quality_data.get("available"):
        q1, q2, q3, q4 = st.columns(4)
        with q1:
            render_kpi_card("Batches Monitored", f"{quality_data.get('total_batches', 0):,}", "Live /quality", palette["primary"], palette)
        with q2:
            render_kpi_card("Integrity Errors", f"{quality_data.get('total_with_errors', 0):,}", f"Rate: {quality_data.get('error_rate', 0.0):.2%}", palette["danger"], palette)
        with q3:
            render_kpi_card("Statistical Warnings", f"{quality_data.get('total_with_warnings', 0):,}", f"Rate: {quality_data.get('warning_rate', 0.0):.2%}", palette["warning"], palette)
        with q4:
            render_kpi_card("Overall Issue Rate", f"{quality_data.get('issue_rate', 0.0):.2%}", f"Issues: {quality_data.get('total_with_issues', 0):,}", palette["cyan"], palette)

        q_last = quality_data.get("last_result") or {}
        st.markdown("#### Latest Batch Dimension Checks")
        checks = [
            ("Schema", q_last.get("schema_ok", True)),
            ("Missing Values", q_last.get("missing_ok", True)),
            ("Duplicates", q_last.get("duplicates_ok", True)),
            ("Amount Bounds", q_last.get("amounts_ok", True)),
            ("Timestamp Order", q_last.get("timestamps_ok", True)),
            ("Binary Labels", q_last.get("labels_valid", True)),
            ("Fraud Envelope", not q_last.get("fraud_rate_alert", False)),
        ]
        cols = st.columns(7)
        for c, (name, ok) in zip(cols, checks):
            with c:
                clr = palette["success"] if ok else palette["danger"]
                st.markdown(
                    f"<div class='ag-step-box' style='border-top-color:{clr}'>"
                    f"<div style='font-size:12px;font-weight:700'>{name}</div>"
                    f"<div style='font-size:13px;font-weight:800;color:{clr};margin-top:8px'>{'PASS' if ok else 'FAIL'}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
    else:
        st.info(quality_data.get("note") or "Live data quality monitoring has not been executed yet on the connected API instance.")

    st.markdown("### Archived Benchmark Data Quality Summaries (`bench_v3_20261207`)")
    archive = _cached_quality_archive("bench_v3_20261207")
    if archive:
        rows = [
            {
                "Experiment": exp,
                "Batches": summary.get("total_batches", 0),
                "Integrity Errors": summary.get("total_with_errors", 0),
                "Statistical Warnings": summary.get("total_with_warnings", 0),
                "Issue Rate": summary.get("issue_rate", 0.0),
                "Error Rate": summary.get("error_rate", 0.0),
            }
            for exp, summary in archive.items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No archived quality summaries found in `results/bench_v3_20261207/`.")


# ============================================================
# Main Application Entry Point
# ============================================================

def run_app() -> None:
    st.set_page_config(
        page_title="AdaptGuard AI — Drift-Aware Fraud Monitor",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []
    if "action_feedback" not in st.session_state:
        st.session_state.action_feedback = None

    with st.sidebar:
        st.markdown("## 🛡️ AdaptGuard AI")
        page = st.radio("Navigation", NAV_PAGES, index=0)
        st.markdown("---")
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            if st.button("Refresh", use_container_width=True):
                st.rerun()
        with col_r2:
            auto_refresh = st.checkbox("Auto (5s)", value=False)

        st.markdown("---")
        st.markdown("### Controller Actions (Demo/Research)")
        st.caption("Triggers post directly to FastAPI `/adapt` and `/rollback` and report exact API status.")
        if st.button("Trigger Adaptation", use_container_width=True):
            res = post_api("/adapt", {"reason": "manual_dashboard_trigger"})
            if res.get("_http_ok") and res.get("triggered"):
                st.session_state.action_feedback = ("success", f"Adaptation queued: {res.get('note', 'OK')}")
            else:
                st.session_state.action_feedback = (
                    "error",
                    f"Adaptation failed (HTTP {res.get('_status_code')}): {res.get('detail', 'Request failed')}",
                )
        if st.button("Trigger Rollback", use_container_width=True):
            res = post_api("/rollback", {"reason": "manual_dashboard_rollback"})
            if res.get("_http_ok") and res.get("success"):
                st.session_state.action_feedback = ("warning", f"Rolled back to v{res.get('restored_version')}")
            else:
                st.session_state.action_feedback = (
                    "error",
                    f"Rollback failed (HTTP {res.get('_status_code')}): {res.get('detail', 'Request failed')}",
                )

        if st.session_state.action_feedback:
            lvl, msg = st.session_state.action_feedback
            if lvl == "success":
                st.success(msg)
            elif lvl == "warning":
                st.warning(msg)
            else:
                st.error(msg)

        st.markdown("---")
        st.caption(f"API Endpoint: `{API_URL}`")

    palette = inject_theme_css()
    cfg = _cached_config()
    avail_suites = get_available_suites()
    suites = {sid: _cached_suite(sid) for sid in avail_suites}

    # Fetch live API telemetry cleanly without fabricating unavailable metrics
    health = fetch_api("/health", {"status": "offline", "production_model": None, "n_predictions": 0})
    api_online = health.get("status") == "ok"

    model_sentinel = {"_available": False, "production_version": None}
    model_raw = fetch_api("/model", model_sentinel) if api_online else model_sentinel
    model_available = api_online and model_raw.get("production_version") is not None

    drift_default = {
        "drift_detected": False,
        "severity_level": "NONE",
        "severity_score": 0.0,
        "adwin_signal": False,
        "max_psi": 0.0,
        "error_rate": 0.0,
        "pred_drift_detected": False,
        "pred_mean_shift": 0.0,
        "data_drift_detected": False,
        "explanation": "Controller not initialized.",
    }
    drift_data = fetch_api("/drift", drift_default) if api_online else drift_default
    channels_data = fetch_api("/drift/channels", {"note": "Backend offline"}) if api_online else {"note": "Backend offline"}
    metrics_data = fetch_api(
        "/metrics",
        {"pr_auc": 0.0, "recall": 0.0, "precision": 0.0, "f1": 0.0, "fpr": 0.0, "n_samples": 0},
    ) if api_online else {"pr_auc": 0.0, "recall": 0.0, "precision": 0.0, "f1": 0.0, "fpr": 0.0, "n_samples": 0}
    history_data = fetch_api("/history", {"events": [], "total": 0}) if api_online else {"events": [], "total": 0}
    events_data = fetch_api("/events", {"events": [], "total": 0}) if api_online else {"events": [], "total": 0}
    quality_data = fetch_api("/quality", {"available": False, "total_batches": 0, "note": "Backend offline."}) if api_online else {"available": False, "total_batches": 0, "note": "Backend offline."}
    timeline_data = fetch_api("/timeline", {"timelines": [], "recoveries": [], "summaries": []}) if api_online else {"timelines": [], "recoveries": [], "summaries": []}

    if page == "Overview":
        _render_overview(palette, health, api_online, model_raw, model_available, drift_data, channels_data, metrics_data, suites)
    elif page == "Live Fraud Monitoring":
        _render_live_monitoring(palette, api_online, model_available)
    elif page == "Drift Detection":
        _render_drift_detection(palette, drift_data, channels_data, suites)
    elif page == "Adaptive Learning":
        _render_adaptive_learning(palette, cfg, model_raw, model_available, history_data, suites)
    elif page == "Model Performance":
        _render_model_performance(palette, suites)
    elif page == "Recovery & Events":
        _render_recovery_events(palette, events_data, timeline_data, suites)
    elif page == "Data Quality":
        _render_data_quality(palette, quality_data)
    elif page == "Project Documentation":
        render_documentation(cfg, suites)
    elif page == "How This Project Works":
        render_how_it_works(palette, cfg, suites)

    if auto_refresh:
        time.sleep(5)
        st.rerun()


if st.runtime.exists():
    run_app()
elif __name__ == "__main__":
    run_app()
