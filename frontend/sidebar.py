"""
Sidebar navigation and aerospace logo for ProjectAeroTwin.
"""

from __future__ import annotations

import streamlit as st

PAGES = [
    "Overview",
    "Airfoil Analysis",
    "Flow Visualization",
    "Pressure Analysis",
    "Lift & Drag",
    "PINN vs CFD",
    "Model Evaluation",
    "Simulation History",
    "HTML View",
    "About Project",
]


def render_sidebar(pinn_trained: bool) -> str:
    """Render aerospace logo, navigation menu, and model status in the sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center; padding: 8px 4px 14px 4px; border-bottom: 1px solid rgba(0,245,212,0.22); margin-bottom: 14px;">
                <svg width="54" height="54" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <circle cx="32" cy="32" r="29" stroke="#9D4EDD" stroke-width="2" stroke-opacity="0.75"/>
                    <path d="M12 36C22 22 40 20 54 32C40 36 26 39 12 36Z" fill="url(#wingGrad)" stroke="#00F5D4" stroke-width="1.5"/>
                    <path d="M10 26C24 18 42 18 56 26" stroke="#00F5D4" stroke-width="1.2" stroke-dasharray="3 3"/>
                    <path d="M10 42C24 44 42 42 56 38" stroke="#FFB703" stroke-width="1.2" stroke-dasharray="3 3"/>
                    <defs>
                        <linearGradient id="wingGrad" x1="12" y1="24" x2="54" y2="36" gradientUnits="userSpaceOnUse">
                            <stop stop-color="#7B2CBF"/>
                            <stop offset="1" stop-color="#00F5D4"/>
                        </linearGradient>
                    </defs>
                </svg>
                <div style="font-size:1.15rem; font-weight:700; color:#FFFFFF; letter-spacing:0.04em; margin-top:4px;">
                    ProjectAeroTwin
                </div>
                <div style="font-size:0.72rem; color:#00F5D4; letter-spacing:0.06em;">
                    AERODYNAMIC DIGITAL TWIN
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            PAGES,
            index=0,
            label_visibility="collapsed",
        )

        st.markdown("---")
        status_color = "#10B981" if pinn_trained else "#F59E0B"
        status_text = "PINN Checkpoint Loaded" if pinn_trained else "Untrained Init Weights"
        st.markdown(
            f"""
            <div style="background: rgba(15,28,56,0.75); border: 1px solid rgba(56,189,248,0.2); border-radius: 10px; padding: 10px 12px; font-size: 0.78rem;">
                <div style="color:#94A3B8; margin-bottom:4px;">ENGINE STATUS</div>
                <div style="color:{status_color}; font-weight:600;">● {status_text}</div>
                <div style="color:#64748B; font-size:0.72rem; margin-top:4px;">2D Steady Navier-Stokes PINN</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected_page
