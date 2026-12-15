"""
Sidebar boxed pill navigation, aerospace logo, and working CFD CSV uploader
for ProjectAeroTwin.
"""

from __future__ import annotations

import streamlit as st

from backend.data_collection import RAW_DIR
from backend.preprocessing import process_uploaded_cfd_csv

PAGE_ITEMS = [
    ("🏠", "Overview"),
    ("✈️", "Airfoil Analysis"),
    ("🌊", "Flow Visualization"),
    ("🧭", "Pressure Analysis"),
    ("📈", "Lift & Drag"),
    ("⚡", "PINN vs CFD"),
    ("🧠", "Model Evaluation"),
    ("🗂️", "Simulation History"),
]

PAGES = [name for _, name in PAGE_ITEMS]


def render_sidebar(pinn_trained: bool) -> str:
    """Render aerospace logo, boxed navigation buttons, and working CSV uploader."""
    if "current_page" not in st.session_state or st.session_state["current_page"] not in PAGES:
        st.session_state["current_page"] = "Overview"

    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center; padding: 6px 4px 12px 4px; border-bottom: 1px solid rgba(16,185,129,0.22); margin-bottom: 12px;">
                <svg width="50" height="50" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <circle cx="32" cy="32" r="29" stroke="#10B981" stroke-width="2" stroke-opacity="0.75"/>
                    <path d="M12 36C22 22 40 20 54 32C40 36 26 39 12 36Z" fill="url(#wingGrad)" stroke="#34D399" stroke-width="1.5"/>
                    <path d="M10 26C24 18 42 18 56 26" stroke="#10B981" stroke-width="1.2" stroke-dasharray="3 3"/>
                    <path d="M10 42C24 44 42 42 56 38" stroke="#F59E0B" stroke-width="1.2" stroke-dasharray="3 3"/>
                    <defs>
                        <linearGradient id="wingGrad" x1="12" y1="24" x2="54" y2="36" gradientUnits="userSpaceOnUse">
                            <stop stop-color="#059669"/>
                            <stop offset="1" stop-color="#F59E0B"/>
                        </linearGradient>
                    </defs>
                </svg>
                <div style="font-size:1.12rem; font-weight:700; color:#FFFFFF; letter-spacing:0.04em; margin-top:4px;">
                    ProjectAeroTwin
                </div>
                <div style="font-size:0.70rem; color:#34D399; letter-spacing:0.06em;">
                    AERODYNAMIC DIGITAL TWIN
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Boxed Pill Navigation Buttons
        for icon, page_name in PAGE_ITEMS:
            is_active = st.session_state["current_page"] == page_name
            if st.button(
                f"{icon}  {page_name}",
                key=f"nav_{page_name}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state["current_page"] = page_name
                st.rerun()

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        # Working Upload CSV & Live Data Expander (Matches Reference Layout + FastAPI Live)
        with st.expander("📤 Upload CFD CSV & Live Data", expanded=False):
            live_on = st.toggle(
                "🔴 1-Second Live Stream",
                value=st.session_state.get("live_stream_active", False),
                key="live_stream_toggle",
                help="Streams live aerodynamic telemetry via FastAPI every 1 second and updates the dashboard.",
            )
            st.session_state["live_stream_active"] = live_on

            b_push, b_clear = st.columns(2)
            with b_push:
                if st.button("⚡ Push", key="btn_push_live", use_container_width=True):
                    st.session_state["trigger_push_live"] = True
            with b_clear:
                if st.button("🗑️ Clear", key="btn_clear_live", use_container_width=True):
                    st.session_state["live_stream_active"] = False
                    (RAW_DIR / "uploaded_cfd.csv").unlink(missing_ok=True)
                    st.session_state.pop("uploaded_cfd_name", None)
                    st.session_state.pop("uploaded_cfd_rows", None)
                    st.rerun()

            cfd_up = st.file_uploader(
                "Upload CFD CSV (auto-cleans nulls)",
                type=["csv"],
                key="sb_cfd_upload",
            )
            if cfd_up is not None:
                dest = RAW_DIR / "uploaded_cfd.csv"
                try:
                    stats = process_uploaded_cfd_csv(cfd_up.getvalue(), dest)
                    st.session_state["uploaded_cfd_name"] = cfd_up.name
                    st.session_state["uploaded_cfd_rows"] = stats["kept_rows"]
                    st.success(
                        f"Active: `{cfd_up.name}` ({stats['kept_rows']:,} rows | {stats['nulls_removed']:,} nulls removed)"
                    )
                except Exception as exc:
                    st.error(f"Upload error: {exc}")

            if st.session_state.get("uploaded_cfd_name"):
                st.caption(
                    f"Active Dataset: `{st.session_state['uploaded_cfd_name']}` "
                    f"({st.session_state['uploaded_cfd_rows']:,} rows)"
                )

        status_color = "#10B981" if pinn_trained else "#F59E0B"
        status_text = "PINN Checkpoint Loaded" if pinn_trained else "Untrained Init Weights"
        st.markdown(
            f"""
            <div style="background: rgba(20,19,22,0.85); border: 1px solid rgba(16,185,129,0.25); border-radius: 10px; padding: 10px 12px; font-size: 0.78rem; margin-top: 8px;">
                <div style="color:#A1A1AA; margin-bottom:4px;">ENGINE STATUS</div>
                <div style="color:{status_color}; font-weight:600;">● {status_text}</div>
                <div style="color:#71717A; font-size:0.72rem; margin-top:4px;">2D Steady Navier-Stokes PINN</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state["current_page"]
