"""
Shared theme tokens, responsive CSS, KPI cards, and Plotly layout helpers
for AdaptGuard AI.
"""

from __future__ import annotations

from typing import Any
import plotly.graph_objects as go
import streamlit as st


def get_palette(theme: str = "Dark") -> dict[str, str]:
    """Return consistent dark-theme color tokens."""
    return {
        "bg": "#0B1120",
        "surface": "#111827",
        "surface_alt": "#162033",
        "border": "#263248",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "grid": "#1E293B",
        "primary": "#3B82F6",
        "success": "#10B981",
        "warning": "#F59E0B",
        "danger": "#EF4444",
        "purple": "#8B5CF6",
        "cyan": "#06B6D4",
    }


def inject_theme_css(theme: str = "Dark") -> dict[str, str]:
    """Apply clean typography, responsive cards, and theme colors."""
    p = get_palette(theme)
    st.markdown(
        f"""
        <style>
          .stApp {{
            background-color: {p['bg']};
            color: {p['text']};
          }}
          section[data-testid="stSidebar"] {{
            background-color: {p['surface']};
            border-right: 1px solid {p['border']};
          }}
          .ag-card {{
            background: {p['surface']};
            border: 1px solid {p['border']};
            border-radius: 10px;
            padding: 16px 18px;
            margin-bottom: 12px;
          }}
          .ag-kpi {{
            background: {p['surface']};
            border: 1px solid {p['border']};
            border-radius: 10px;
            padding: 14px 16px;
            height: 100%;
          }}
          .ag-kpi-label {{
            font-size: 12px;
            font-weight: 600;
            color: {p['muted']};
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 4px;
          }}
          .ag-kpi-value {{
            font-size: 24px;
            font-weight: 700;
            color: {p['text']};
            line-height: 1.2;
          }}
          .ag-kpi-sub {{
            font-size: 12px;
            color: {p['muted']};
            margin-top: 4px;
          }}
          .ag-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.03em;
          }}
          .ag-callout {{
            background: {p['surface_alt']};
            border-left: 4px solid {p['primary']};
            border-radius: 6px;
            padding: 12px 14px;
            margin: 8px 0 14px 0;
            color: {p['text']};
            font-size: 14px;
          }}
          .ag-step-box {{
            background: {p['surface']};
            border: 1px solid {p['border']};
            border-top: 3px solid {p['primary']};
            border-radius: 8px;
            padding: 10px;
            text-align: center;
            min-height: 92px;
          }}
          @media (max-width: 768px) {{
            .ag-kpi-value {{ font-size: 20px; }}
            .ag-card {{ padding: 12px; }}
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return p


def render_kpi_card(label: str, value: str, subtitle: str = "", accent: str | None = None, palette: dict[str, str] | None = None) -> None:
    """Render a consistent KPI card."""
    p = palette or get_palette("Dark")
    border_style = f"border-top: 3px solid {accent};" if accent else ""
    st.markdown(
        f"""
        <div class="ag-kpi" style="{border_style}">
          <div class="ag-kpi-label">{label}</div>
          <div class="ag-kpi-value">{value}</div>
          <div class="ag-kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, palette: dict[str, str], height: int = 340, y_title: str = "", x_title: str = "") -> go.Figure:
    """Apply uniform clean SaaS styling and readable axes to Plotly charts."""
    fig.update_layout(
        height=height,
        paper_bgcolor=palette["surface"],
        plot_bgcolor=palette["surface"],
        font=dict(color=palette["text"], size=12),
        margin=dict(l=48, r=20, t=36, b=44),
        hovermode="x unified",
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        xaxis=dict(
            title=x_title,
            gridcolor=palette["grid"],
            zerolinecolor=palette["grid"],
            showline=True,
            linecolor=palette["border"],
        ),
        yaxis=dict(
            title=y_title,
            gridcolor=palette["grid"],
            zerolinecolor=palette["grid"],
            showline=True,
            linecolor=palette["border"],
        ),
    )
    return fig
