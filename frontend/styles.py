"""
Custom Carbon-Graphite, Emerald & Champagne Gold aerospace glassmorphism CSS
(zero-blue dark telemetry theme) for ProjectAeroTwin Streamlit UI.
"""

from __future__ import annotations

import streamlit as st


def inject_aerotwin_css() -> None:
    st.markdown(
        """
        <style>
        /* Global Matte Carbon-Graphite & Warm Obsidian Theme (No Blue) */
        .stApp {
            background: radial-gradient(circle at 20% 12%, #1C1814 0%, #0E0E10 52%, #070708 100%);
            color: #F4F4F5;
            font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #141210 0%, #080809 100%);
            border-right: 1px solid rgba(16, 185, 129, 0.24);
        }
        /* Glassmorphism Card */
        .aero-card {
            background: linear-gradient(145deg, rgba(28, 25, 22, 0.78), rgba(14, 14, 16, 0.92));
            border: 1px solid rgba(245, 158, 11, 0.24);
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.48), inset 0 1px 0 rgba(255, 255, 255, 0.04);
            backdrop-filter: blur(12px);
            margin-bottom: 14px;
        }
        .aero-kpi-card {
            background: linear-gradient(145deg, rgba(26, 24, 22, 0.88), rgba(12, 12, 14, 0.95));
            border: 1px solid rgba(16, 185, 129, 0.28);
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: 0 0 20px rgba(0, 0, 0, 0.35);
            transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
        }
        .aero-kpi-card:hover {
            border-color: rgba(16, 185, 129, 0.8);
            box-shadow: 0 0 22px rgba(16, 185, 129, 0.2);
            transform: translateY(-2px);
        }
        .kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #A1A1AA;
            margin-bottom: 4px;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.15;
        }
        .kpi-status {
            font-size: 0.76rem;
            margin-top: 6px;
            color: #34D399;
        }
        .section-title {
            font-size: 1.02rem;
            font-weight: 600;
            color: #FAFAFA;
            letter-spacing: 0.02em;
            border-left: 3px solid #10B981;
            padding-left: 10px;
            margin: 6px 0 12px 0;
        }
        .header-banner {
            background: linear-gradient(90deg, rgba(30, 26, 22, 0.9), rgba(14, 14, 16, 0.85));
            border: 1px solid rgba(16, 185, 129, 0.3);
            border-radius: 14px;
            padding: 16px 22px;
            margin-bottom: 18px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 4px 28px rgba(0, 0, 0, 0.4);
        }
        .stButton > button {
            background: linear-gradient(90deg, #059669 0%, #10B981 55%, #F59E0B 100%);
            color: #09090B;
            border: 1px solid rgba(16, 185, 129, 0.6);
            border-radius: 10px;
            font-weight: 700;
            padding: 0.48rem 1.1rem;
            transition: all 0.2s ease;
        }
        .stButton > button:hover {
            box-shadow: 0 0 18px rgba(16, 185, 129, 0.45);
            border-color: #FBBF24;
            color: #FFFFFF;
        }
        /* Sidebar Boxed Pill Navigation */
        section[data-testid="stSidebar"] button[kind="secondary"] {
            background: rgba(24, 22, 20, 0.88) !important;
            color: #F4F4F5 !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 10px !important;
            font-weight: 500 !important;
            padding: 0.55rem 0.8rem !important;
            margin-bottom: 2px !important;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25) !important;
        }
        section[data-testid="stSidebar"] button[kind="secondary"]:hover {
            border-color: rgba(16, 185, 129, 0.75) !important;
            background: rgba(32, 30, 27, 0.95) !important;
            color: #FFFFFF !important;
        }
        section[data-testid="stSidebar"] button[kind="primary"] {
            background: linear-gradient(90deg, #059669 0%, #10B981 100%) !important;
            color: #09090B !important;
            border: 1px solid #34D399 !important;
            border-radius: 10px !important;
            font-weight: 700 !important;
            padding: 0.55rem 0.8rem !important;
            box-shadow: 0 0 18px rgba(16, 185, 129, 0.38) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(icon: str, label: str, value: str, status: str, accent: str = "#10B981") -> None:
    st.markdown(
        f"""
        <div class="aero-kpi-card" style="border-top: 2px solid {accent};">
            <div class="kpi-label">{icon} {label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-status">{status}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
