"""
Main Streamlit Entrypoint for ProjectAeroTwin.
Run with: streamlit run frontend/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.prediction_engine import AeroTwinPredictionEngine
from database.db_manager import DatabaseManager
from frontend.dashboard import render_overview_dashboard
from frontend.pages.modules import (
    render_about_project,
    render_airfoil_analysis,
    render_flow_visualization,
    render_html_view,
    render_lift_and_drag,
    render_model_evaluation,
    render_pinn_vs_cfd,
    render_pressure_analysis,
    render_simulation_history,
)
from frontend.sidebar import render_sidebar
from frontend.styles import inject_aerotwin_css

st.set_page_config(
    page_title="ProjectAeroTwin | Aerodynamic Digital Twin",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_engine() -> AeroTwinPredictionEngine:
    return AeroTwinPredictionEngine()


@st.cache_resource
def get_db() -> DatabaseManager:
    return DatabaseManager()


def main() -> None:
    inject_aerotwin_css()
    engine = get_engine()
    db_manager = get_db()

    if "sim_state" not in st.session_state:
        default_params = {
            "airfoil_code": "0012",
            "alpha_deg": 6.0,
            "reynolds": 1e6,
            "v_inf": 35.0,
            "rho": 1.225,
            "mu": 1.81e-5,
        }
        default_res = engine.run_simulation(**default_params)
        st.session_state["sim_state"] = {"params": default_params, "result": default_res}

    active_db = st.session_state.get("custom_db_manager", db_manager)
    selected_page = render_sidebar(engine.pinn_trained)

    if selected_page == "Overview":
        render_overview_dashboard(engine, active_db, st.session_state["sim_state"])
    elif selected_page == "Airfoil Analysis":
        render_airfoil_analysis(st.session_state["sim_state"])
    elif selected_page == "Flow Visualization":
        render_flow_visualization(st.session_state["sim_state"])
    elif selected_page == "Pressure Analysis":
        render_pressure_analysis(st.session_state["sim_state"])
    elif selected_page == "Lift & Drag":
        render_lift_and_drag(st.session_state["sim_state"])
    elif selected_page == "PINN vs CFD":
        render_pinn_vs_cfd(st.session_state["sim_state"])
    elif selected_page == "Model Evaluation":
        render_model_evaluation(engine, st.session_state["sim_state"])
    elif selected_page == "Simulation History":
        render_simulation_history(db_manager)
    elif selected_page == "HTML View":
        render_html_view()
    elif selected_page == "About Project":
        render_about_project()


if __name__ == "__main__":
    main()
