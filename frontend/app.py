"""
Main Streamlit Entrypoint for ProjectAeroTwin.
Run with: streamlit run frontend/app.py
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.api_server import start_background_fastapi
from backend.prediction_engine import AeroTwinPredictionEngine
from database.db_manager import DatabaseManager
from frontend.dashboard import render_overview_dashboard
from frontend.pages.modules import (
    render_airfoil_analysis,
    render_flow_visualization,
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


@st.cache_resource
def ensure_fastapi() -> bool:
    return start_background_fastapi(host="127.0.0.1", port=8000)


def _fetch_fastapi_live(airfoil_code: str, reynolds: float) -> dict | None:
    try:
        url = f"http://127.0.0.1:8000/live-stream?airfoil_code={airfoil_code}&reynolds={reynolds}"
        with urllib.request.urlopen(url, timeout=1.5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def main() -> None:
    inject_aerotwin_css()
    ensure_fastapi()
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

    # Handle manual Push or 1-Second Live Stream via FastAPI (with local engine fallback)
    if st.session_state.pop("trigger_push_live", False) or st.session_state.get("live_stream_active", False):
        cur_p = st.session_state["sim_state"]["params"]
        live_pkt = _fetch_fastapi_live(cur_p["airfoil_code"], cur_p["reynolds"])
        if live_pkt is not None:
            new_p = {**cur_p, "alpha_deg": live_pkt["alpha_deg"], "v_inf": live_pkt["v_inf"]}
            new_res = engine.run_simulation(**new_p)
            st.session_state["sim_state"] = {"params": new_p, "result": new_res}
        else:
            import math
            step = st.session_state.get("_local_live_step", 0) + 1
            st.session_state["_local_live_step"] = step
            alpha_deg = round(4.0 + 5.0 * math.sin(step * 0.45), 2)
            v_inf = round(35.0 + 10.0 * math.cos(step * 0.3), 1)
            new_p = {**cur_p, "alpha_deg": alpha_deg, "v_inf": v_inf}
            new_res = engine.run_simulation(**new_p)
            st.session_state["sim_state"] = {"params": new_p, "result": new_res}
            active_db.log_simulation(
                airfoil_type=f"NACA {new_p['airfoil_code']}",
                angle_of_attack=alpha_deg,
                reynolds_number=new_p["reynolds"],
                freestream_velocity=v_inf,
                lift_coefficient=new_res["cl"],
                drag_coefficient=new_res["cd"],
                physics_residual=new_res["physics_residual"],
                air_density=new_p["rho"],
                dynamic_viscosity=new_p["mu"],
                inference_time_ms=new_res["inference_time_ms"],
                data_source="Live Stream PINN",
            )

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
        render_simulation_history(active_db)

    if st.session_state.get("live_stream_active", False):
        time.sleep(1.0)
        st.rerun()


if __name__ == "__main__":
    main()
