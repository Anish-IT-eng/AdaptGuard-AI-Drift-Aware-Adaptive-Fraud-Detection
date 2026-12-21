import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super(NumberedCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super(NumberedCanvas, self).showPage()
        super(NumberedCanvas, self).save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        # Top Header (Only after page 1)
        if self._pageNumber > 1:
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#64748B"))
            self.drawString(54, 750, "AdaptGuard AI — System Architecture & Technical Report")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(54, 744, 558, 744)

        # Footer (All pages)
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))
        self.drawString(54, 36, "Confidential & Proprietary — AdaptGuard AI Architecture Documentation")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 36, page_str)
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(54, 48, 558, 48)
        self.restoreState()

def build_pdf(filename="AdaptGuard_AI_System_Documentation.pdf"):
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()

    # Custom styles
    primary_color = colors.HexColor("#0F172A")
    brand_blue = colors.HexColor("#1E40AF")
    teal_accent = colors.HexColor("#0D9488")
    dark_text = colors.HexColor("#1E293B")
    muted_text = colors.HexColor("#475569")
    bg_light = colors.HexColor("#F8FAFC")

    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=primary_color,
        spaceAfter=4
    )

    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=12,
        leading=16,
        textColor=teal_accent,
        spaceAfter=15
    )

    h1_style = ParagraphStyle(
        'CustomH1',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=18,
        textColor=brand_blue,
        spaceBefore=14,
        spaceAfter=8,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'CustomH2',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=15,
        textColor=primary_color,
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'CustomBody',
        parent=styles['BodyText'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=dark_text,
        spaceAfter=6
    )

    body_bold = ParagraphStyle(
        'CustomBodyBold',
        parent=body_style,
        fontName='Helvetica-Bold'
    )

    callout_style = ParagraphStyle(
        'Callout',
        parent=body_style,
        fontName='Helvetica-Oblique',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#334155")
    )

    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11,
        textColor=colors.white
    )

    table_cell_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=11,
        textColor=dark_text
    )

    table_cell_bold = ParagraphStyle(
        'TableCellBold',
        parent=table_cell_style,
        fontName='Helvetica-Bold'
    )

    code_style = ParagraphStyle(
        'CodeText',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor("#0F172A")
    )

    story = []

    # Title & Header
    story.append(Paragraph("AdaptGuard AI", title_style))
    story.append(Paragraph("Drift-Aware Adaptive Fraud Detection Under Evolving Transaction Distributions", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=2, color=brand_blue, spaceBefore=0, spaceAfter=12))

    # Executive Overview
    overview_text = (
        "<b>Executive Summary:</b> AdaptGuard AI is a comprehensive, production-ready research architecture designed "
        "to solve the non-stationary learning problem in credit card fraud detection. It addresses the fundamental trade-off: "
        "detecting concept drift and adapting machine learning models in real-time under delayed chargeback feedback, while "
        "avoiding costly retraining during stable periods and preventing model degradation via strict validation gates."
    )
    story.append(Paragraph(overview_text, body_style))
    story.append(Spacer(1, 8))

    # Section 1: What is Used
    story.append(Paragraph("1. Technology Stack & Key Dependencies", h1_style))
    
    tech_data = [
        [Paragraph("Category", table_header_style), Paragraph("Technologies", table_header_style), Paragraph("Role in AdaptGuard AI", table_header_style)],
        [Paragraph("Core & ML", table_cell_bold), Paragraph("Python 3.10+, XGBoost, Scikit-Learn", table_cell_style), Paragraph("Champion tree models (scale_pos_weight for 0.84% imbalance), linear/RF baselines, SGD classifiers.", table_cell_style)],
        [Paragraph("Streaming ML", table_cell_bold), Paragraph("River (Hoeffding Tree, ADWIN)", table_cell_style), Paragraph("Incremental learning baselines and adaptive sliding window drift detection over streaming errors.", table_cell_style)],
        [Paragraph("Statistical Tests", table_cell_bold), Paragraph("SciPy, NumPy, Custom MMD/PSI", table_cell_style), Paragraph("Two-sample Kolmogorov-Smirnov tests, Population Stability Index, Maximum Mean Discrepancy (RBF kernel).", table_cell_style)],
        [Paragraph("REST API", table_cell_bold), Paragraph("FastAPI, Uvicorn, Pydantic", table_cell_style), Paragraph("Asynchronous high-throughput serving of /predict, /drift, /model, /metrics, /rollback.", table_cell_style)],
        [Paragraph("Observability", table_cell_bold), Paragraph("Streamlit, Plotly", table_cell_style), Paragraph("Interactive 3-channel dashboard showing live transaction streams, drift status, and PR-AUC curves.", table_cell_style)],
        [Paragraph("MLOps & Registry", table_cell_bold), Paragraph("MLflow (SQLite), Custom ModelRegistry", table_cell_style), Paragraph("Model artifact serialization, challenger promotion/rejection tracking, lineage, and instant rollback.", table_cell_style)],
        [Paragraph("Data Simulation", table_cell_bold), Paragraph("ULB/Worldline Fraud Simulator", table_cell_style), Paragraph("183-day synthetic stream (5k customers, 10k terminals) with controlled abrupt/gradual drift injection.", table_cell_style)],
    ]
    t1 = Table(tech_data, colWidths=[1.1*inch, 1.9*inch, 4.0*inch])
    t1.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), brand_blue),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t1)
    story.append(Spacer(1, 10))

    # Section 2: Why Each Component is Used
    story.append(Paragraph("2. Architectural Component Rationale", h1_style))
    story.append(Paragraph(
        "Each component in AdaptGuard AI solves a specific operational challenge inherent to fraud detection:", body_style
    ))

    rationale_data = [
        [Paragraph("Component", table_header_style), Paragraph("Problem Addressed", table_header_style), Paragraph("Design Rationale & Solution", table_header_style)],
        [
            Paragraph("Delayed Label Buffer", table_cell_bold),
            Paragraph("Chargeback verification delay (1–7+ days).", table_cell_style),
            Paragraph("Prevents temporal leakage and over-optimism by holding transactions in a FIFO queue until confirmation.", table_cell_style)
        ],
        [
            Paragraph("3-Channel Drift Monitor", table_cell_bold),
            Paragraph("Labels arrive too late for immediate alerts.", table_cell_style),
            Paragraph("Decouples monitoring: Channel 1 (Data) and Channel 2 (Prediction) alert immediately label-free; Channel 3 (Performance) confirms errors.", table_cell_style)
        ],
        [
            Paragraph("Persistence Checker", table_cell_bold),
            Paragraph("Spurious noise triggering costly retrainings.", table_cell_style),
            Paragraph("Requires drift indicators to persist across consecutive evaluation windows before escalating severity.", table_cell_style)
        ],
        [
            Paragraph("Champion-Challenger Gate", table_cell_bold),
            Paragraph("Risk of deploying degraded or overfitted models.", table_cell_style),
            Paragraph("Enforces strict acceptance criteria (dPR-AUC >= +0.005, Recall >= 60%, FPR <= 10%) on held-out temporal validation data.", table_cell_style)
        ],
        [
            Paragraph("Automated Rollback Engine", table_cell_bold),
            Paragraph("Unforeseen post-deployment performance drop.", table_cell_style),
            Paragraph("Maintains a versioned model lineage and reverts to the last known stable champion upon post-promotion degradation.", table_cell_style)
        ]
    ]
    t2 = Table(rationale_data, colWidths=[1.4*inch, 2.0*inch, 3.6*inch])
    t2.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), teal_accent),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t2)
    story.append(Spacer(1, 10))

    # Section 3: Architecture Diagram & Breakdown
    story.append(Paragraph("3. Complete System Architecture & 3-Channel Orchestrator", h1_style))
    arch_ascii = (
        "TRANSACTION (No Label Yet)\n"
        "  ├──> CHANNEL 1: DATA DRIFT (PSI / KS / MMD)        [Label-free, Immediate]\n"
        "  ├──> XGBOOST CHAMPION (Inference) ───────────────> [API Response: Prob / Decision]\n"
        "  │      └──> CHANNEL 2: PREDICTION DRIFT (Entropy)  [Label-free, Immediate]\n"
        "  └──> DELAYED LABEL BUFFER (Holds for 1–7 days)\n"
        "         └──> Confirmed Label Arrival\n"
        "                └──> CHANNEL 3: PERF DRIFT (ADWIN)   [Label-required, Delayed]\n"
        "                       │\n"
        "         ┌─────────────┴────────────────┐\n"
        "         │  DRIFT FUSION + PERSISTENCE  │\n"
        "         └─────────────┬────────────────┘\n"
        "                       ▼ (Severity >= MEDIUM & Persistent)\n"
        "         ┌──────────────────────────────┐\n"
        "         │ TRAIN CHALLENGER MODEL       │ (Recent 14-day window)\n"
        "         └─────────────┬────────────────┘\n"
        "                       ▼\n"
        "         ┌──────────────────────────────┐\n"
        "         │ VALIDATION GATE (Champion-Challenger on 7-day held-out)\n"
        "         └─────────────┬────────────────┘\n"
        "                Passed │ Failed\n"
        "            ┌──────────┴──────────┐\n"
        "            ▼                     ▼\n"
        "      PROMOTE MODEL         REJECT CANDIDATE\n"
        "   (Deploy new Champion)  (Keep Active Champion)\n"
        "            │\n"
        "   [Post-Deployment Monitoring] ──> Degraded? ──> [ROLLBACK to Previous]"
    )
    story.append(Paragraph(f"<font face='Courier' size='7'>{arch_ascii.replace(chr(10), '<br/>').replace(' ', '&nbsp;')}</font>", code_style))
    story.append(Spacer(1, 10))

    # Section 4: Data Flow
    story.append(Paragraph("4. End-to-End Streaming Data Flow", h1_style))
    flow_steps = [
        "<b>1. Ingestion & Leak-Free Features:</b> Raw transactions pass through temporal transformation functions (time since previous tx, rolling 1/7/30-day velocity aggregations) strictly respecting causality (t_feature < t_transaction).",
        "<b>2. Production Inference:</b> Champion XGBoost predicts fraud probability p in [0.0, 1.0]. A binary decision is returned to the client via REST API (/predict) in sub-50ms.",
        "<b>3. Immediate Monitoring (Channels 1 & 2):</b> Prediction score is piped into Channel 2 (tracking score entropy and confidence shifts). Batch features are compared against reference baseline in Channel 1 (PSI/KS/MMD).",
        "<b>4. Delayed Ground Truth & Error Monitoring (Channel 3):</b> As chargeback labels arrive after 1–7 days, binary error (|y_true - y_pred|) is processed by ADWIN and Page-Hinkley.",
        "<b>5. Multi-Channel Fusion & Severity Assessment:</b> The SeverityEstimator computes a composite score. If severity reaches MEDIUM or higher and passes the persistence check, adaptation triggers.",
        "<b>6. Challenger Training & Validation Gate:</b> A candidate model is fitted on recent data and evaluated against the champion on held-out temporal data. If it beats all criteria, it is promoted; otherwise rejected.",
        "<b>7. Post-Deployment Guard:</b> The registry monitors the new champion. If post-deployment PR-AUC degrades, an automated rollback restores the prior stable model."
    ]
    for step in flow_steps:
        story.append(Paragraph(f"• {step}", body_style))
    story.append(Spacer(1, 10))

    # Section 5: Models & Algorithms
    story.append(Paragraph("5. Models, Algorithms & Mathematical Rationale", h1_style))
    
    algo_data = [
        [Paragraph("Algorithm / Model", table_header_style), Paragraph("Type / Domain", table_header_style), Paragraph("Mathematical Principle & Why Selected", table_header_style)],
        [
            Paragraph("XGBoost (XGBClassifier)", table_cell_bold),
            Paragraph("Gradient Boosted Trees", table_cell_style),
            Paragraph("Champion model. Handles non-linear feature interactions, missing values, and severe imbalance via scale_pos_weight = (1-r)/r ~ 119.", table_cell_style)
        ],
        [
            Paragraph("ADWIN", table_cell_bold),
            Paragraph("Adaptive Windowing", table_cell_style),
            Paragraph("Maintains a variable-length sliding window of errors with theoretical bounds (Hoeffding bound). Splits window when sub-window means differ by > epsilon.", table_cell_style)
        ],
        [
            Paragraph("Population Stability Index (PSI)", table_cell_bold),
            Paragraph("Information Divergence", table_cell_style),
            Paragraph("Measures covariate drift: PSI = Sum((Actual% - Expected%) * ln(Actual% / Expected%)). Thresholds: PSI < 0.1 (stable), > 0.2 (significant shift).", table_cell_style)
        ],
        [
            Paragraph("Page-Hinkley (PH)", table_cell_bold),
            Paragraph("Sequential Change Point", table_cell_style),
            Paragraph("Tracks cumulative deviation of error rate from mean: U_t = Sum(e_i - mean_e - delta). Alarms when max(U) - U_t > lambda.", table_cell_style)
        ],
        [
            Paragraph("Maximum Mean Discrepancy (MMD)", table_cell_bold),
            Paragraph("Kernel Two-Sample Test", table_cell_style),
            Paragraph("Evaluates distance between distributions in RKHS using RBF kernel: MMD^2(P, Q) = E[k(x,x')] - 2E[k(x,y)] + E[k(y,y')].", table_cell_style)
        ],
        [
            Paragraph("PR-AUC (Primary Metric)", table_cell_bold),
            Paragraph("Evaluation Metric", table_cell_style),
            Paragraph("Mandatory due to 0.84% fraud rate. Precision-Recall AUC focuses strictly on positive class capture without inflation from massive True Negatives.", table_cell_style)
        ]
    ]
    t3 = Table(algo_data, colWidths=[1.8*inch, 1.4*inch, 3.8*inch])
    t3.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), primary_color),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t3)
    story.append(Spacer(1, 10))

    # Section 6: API Architecture
    story.append(Paragraph("6. REST API Endpoints & Operational Purpose", h1_style))
    
    api_data = [
        [Paragraph("Endpoint", table_header_style), Paragraph("Method", table_header_style), Paragraph("Request / Response", table_header_style), Paragraph("Purpose & Operational Necessity", table_header_style)],
        [
            Paragraph("/predict", table_cell_bold),
            Paragraph("POST", table_cell_style),
            Paragraph("TxRequest -> TxResponse", table_cell_style),
            Paragraph("Core production inference. Returns fraud probability, decision, model version, and latency (<50ms).", table_cell_style)
        ],
        [
            Paragraph("/drift", table_cell_bold),
            Paragraph("GET", table_cell_style),
            Paragraph("-> DriftStatusResponse", table_cell_style),
            Paragraph("High-level fused monitoring state (severity score, level, persistence, explanation).", table_cell_style)
        ],
        [
            Paragraph("/drift/channels", table_cell_bold),
            Paragraph("GET", table_cell_style),
            Paragraph("-> MultiChannelJSON", table_cell_style),
            Paragraph("Detailed breakdown across Channel 1 (Data), Channel 2 (Prediction), and Channel 3 (Performance).", table_cell_style)
        ],
        [
            Paragraph("/model", table_cell_bold),
            Paragraph("GET", table_cell_style),
            Paragraph("-> ModelInfoResponse", table_cell_style),
            Paragraph("Governance metadata: active version, train dates, PR-AUC, total adaptations, and rejections.", table_cell_style)
        ],
        [
            Paragraph("/metrics", table_cell_bold),
            Paragraph("GET", table_cell_style),
            Paragraph("-> MetricsResponse", table_cell_style),
            Paragraph("Prequential rolling metrics (PR-AUC, Recall, Precision, F1, FPR, N_samples).", table_cell_style)
        ],
        [
            Paragraph("/history", table_cell_bold),
            Paragraph("GET", table_cell_style),
            Paragraph("-> AdaptationHistoryJSON", table_cell_style),
            Paragraph("Audit trail of all adaptation cycles, gate decisions, candidate metrics, and rejection reasons.", table_cell_style)
        ],
        [
            Paragraph("/rollback", table_cell_bold),
            Paragraph("POST", table_cell_style),
            Paragraph("RollbackRequest -> Status", table_cell_style),
            Paragraph("Safety control endpoint to immediately revert production to the prior verified stable version.", table_cell_style)
        ]
    ]
    t4 = Table(api_data, colWidths=[1.1*inch, 0.7*inch, 1.8*inch, 3.4*inch])
    t4.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), brand_blue),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t4)
    story.append(Spacer(1, 10))

    # Section 7: Experimental Suite & Baselines
    story.append(Paragraph("7. Experimental Matrix (E1–E6 + Oracle)", h1_style))
    
    exp_data = [
        [Paragraph("Experiment", table_header_style), Paragraph("Drift Condition", table_header_style), Paragraph("Core Research Question Answered", table_header_style)],
        [Paragraph("E1 — Stable", table_cell_bold), Paragraph("No drift injected", table_cell_style), Paragraph("Does the system avoid unnecessary retraining cycles and maintain stable performance?", table_cell_style)],
        [Paragraph("E2 — Abrupt", table_cell_bold), Paragraph("Sudden terminal compromise at day 90", table_cell_style), Paragraph("How quickly is sudden drift detected and what is the post-adaptation PR-AUC recovery speed?", table_cell_style)],
        [Paragraph("E3 — Gradual", table_cell_bold), Paragraph("Slow customer compromise (days 60–90)", table_cell_style), Paragraph("Can the system detect subtle, slowly accumulating distribution shifts?", table_cell_style)],
        [Paragraph("E4 — Recurring", table_cell_bold), Paragraph("Multiple shifts at day 45 and 90", table_cell_style), Paragraph("Can the controller perform multiple sequential adaptations without instability?", table_cell_style)],
        [Paragraph("E5 — Delayed Labels", table_cell_bold), Paragraph("0, 1, 3, and 7-day feedback latencies", table_cell_style), Paragraph("What is the exact performance degradation curve as feedback latency increases?", table_cell_style)],
        [Paragraph("E6 — Safety", table_cell_bold), Paragraph("Adversarial / corrupt candidate data", table_cell_style), Paragraph("Does the Champion-Challenger validation gate successfully reject harmful candidate models?", table_cell_style)],
        [Paragraph("Oracle Benchmark", table_cell_bold), Paragraph("Zero-delay instantaneous ground truth", table_cell_style), Paragraph("What is the theoretical upper-bound performance ceiling achievable under drift?", table_cell_style)],
    ]
    t5 = Table(exp_data, colWidths=[1.4*inch, 2.1*inch, 3.5*inch])
    t5.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), teal_accent),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t5)
    story.append(Spacer(1, 10))

    # Section 8: Presentation Guide
    story.append(Paragraph("8. How to Pitch & Explain AdaptGuard AI", h1_style))
    pitch_steps = [
        "<b>Step 1: Set the Stakes:</b> 'In financial fraud detection, fraud patterns evolve constantly. Static models degrade within weeks, while always-online models suffer from catastrophic forgetting and instability.'",
        "<b>Step 2: Highlight the Real-World Constraint:</b> 'You cannot simply retrain immediately because chargebacks take 1 to 7+ days to confirm. Production systems operate in a delayed-feedback reality.'",
        "<b>Step 3: Present the 3-Channel Innovation:</b> 'AdaptGuard AI decouples monitoring into instant label-free channels (feature and prediction drift) and delayed label-required channels (performance error drift), fusing them through a persistence filter.'",
        "<b>Step 4: Demonstrate Safety & Governance:</b> 'We never blind-swap models. Every challenger model must pass a rigorous Champion-Challenger validation gate on held-out temporal data, with automatic rollback capabilities.'",
        "<b>Step 5: Emphasize Business Impact:</b> 'Optimizing for PR-AUC under asymmetric business cost ratios saves millions in prevented fraud while cutting unnecessary cloud compute costs by adapting only when true drift occurs.'"
    ]
    for p in pitch_steps:
        story.append(Paragraph(p, body_style))
        story.append(Spacer(1, 2))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF generated successfully: {filename}")

if __name__ == "__main__":
    build_pdf()
