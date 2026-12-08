"""
Overview Dashboard for ProjectAeroTwin.
Implements the 4 top KPI cards and Sections A through H.
"""

from __future__ import annotations

from typing import Dict

import importlib

import streamlit as st

from evaluation.model_comparison import build_training_comparison_figure
from frontend.styles import render_kpi_card
from visualizations.flow_visualization import plot_airfoil_flow_streamlines
from visualizations.pressure_visualization import (
    plot_cl_cd_vs_alpha,
    plot_cp_distribution,
    plot_pressure_contour,
)

plot_3d_airfoil_surface = importlib.import_module("visualizations.3d_airfoil").plot_3d_airfoil_surface


def render_overview_dashboard(
    engine,
    db_manager,
    sim_state: Dict[str, object],
) -> None:
    """Render the full Overview Dashboard with KPI cards and Sections A-H."""
    sim = sim_state["result"]
    params = sim_state["params"]

    # --- Top Header Banner ---
    st.markdown(
        """
        <div class="header-banner">
            <div>
                <div style="font-size:1.55rem; font-weight:700; color:#FFFFFF; letter-spacing:0.02em;">
                    ProjectAeroTwin
                </div>
                <div style="font-size:0.88rem; color:#00F5D4;">
                    AI-Powered Aerodynamic Digital Twin &nbsp;|&nbsp; Physics-Informed Neural Networks (PINNs)
                </div>
            </div>
            <div style="text-align:right; font-size:0.78rem; color:#C4B5FD;">
                <div>Solver: <span style="color:#00F5D4; font-weight:600;">2D Navier-Stokes PINN</span></div>
                <div>Inference: <span style="color:#FFB703; font-weight:600;">{inf_ms:.2f} ms</span></div>
            </div>
        </div>
        """.format(inf_ms=sim["inference_time_ms"]),
        unsafe_allow_html=True,
    )

    # --- Top 4 KPI Cards ---
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "🛫",
            "Lift Coefficient (CL)",
            f"{sim['cl']:.4f}",
            f"Lift Force: {sim['forces']['lift_force_n']:.1f} N/m",
            accent="#00F5D4",
        )
    with c2:
        render_kpi_card(
            "💨",
            "Drag Coefficient (CD)",
            f"{sim['cd']:.4f}",
            f"Drag Force: {sim['forces']['drag_force_n']:.2f} N/m",
            accent="#9D4EDD",
        )
    with c3:
        ld = sim["forces"]["lift_to_drag"]
        ld_status = "Optimal Cruise Regime" if ld > 15 else "Moderate Efficiency"
        render_kpi_card(
            "⚡",
            "Lift-to-Drag Ratio",
            f"{ld:.2f}",
            ld_status,
            accent="#FFB703",
        )
    with c4:
        res_val = sim["physics_residual"]
        res_status = "PDE Converged" if res_val < 1e-2 else "Needs More Training"
        render_kpi_card(
            "⚛️",
            "Physics Residual",
            f"{res_val:.2e}",
            res_status,
            accent="#FF4D6D",
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # --- Section A (Airflow Visualization) + Section G (Input Parameters) ---
    col_flow, col_ctrl = st.columns([2.3, 1.0], gap="medium")

    with col_ctrl:
        st.markdown('<div class="section-title">Section G: Input Parameters</div>', unsafe_allow_html=True)
        with st.container():
            airfoil_opt = st.selectbox(
                "Airfoil Profile",
                ["0012", "2412", "4412"],
                index=["0012", "2412", "4412"].index(params["airfoil_code"]),
                format_func=lambda x: f"NACA {x}",
            )
            alpha_val = st.slider("Angle of Attack α (°)", -4.0, 16.0, float(params["alpha_deg"]), 0.5)
            re_val = st.select_slider(
                "Reynolds Number (Re)",
                options=[1e5, 2.5e5, 5e5, 1e6, 2e6, 3e6],
                value=float(params["reynolds"]),
                format_func=lambda x: f"{x:.1e}",
            )
            v_inf_val = st.number_input("Freestream Velocity (m/s)", 5.0, 120.0, float(params["v_inf"]), 1.0)
            rho_val = st.number_input("Air Density ρ (kg/m³)", 0.5, 2.0, float(params["rho"]), 0.025)
            mu_val = st.number_input("Dynamic Viscosity μ (Pa·s)", 1.0e-5, 3.0e-5, float(params["mu"]), format="%.2e")

            run_btn = st.button("🚀 Run Simulation / Analysis", use_container_width=True)
            if run_btn:
                new_params = {
                    "airfoil_code": airfoil_opt,
                    "alpha_deg": alpha_val,
                    "reynolds": re_val,
                    "v_inf": v_inf_val,
                    "rho": rho_val,
                    "mu": mu_val,
                }
                new_res = engine.run_simulation(**new_params)
                st.session_state["sim_state"] = {"params": new_params, "result": new_res}
                db_manager.log_simulation(
                    airfoil_type=f"NACA {airfoil_opt}",
                    angle_of_attack=alpha_val,
                    reynolds_number=re_val,
                    freestream_velocity=v_inf_val,
                    lift_coefficient=new_res["cl"],
                    drag_coefficient=new_res["cd"],
                    physics_residual=new_res["physics_residual"],
                    air_density=rho_val,
                    dynamic_viscosity=mu_val,
                    inference_time_ms=new_res["inference_time_ms"],
                    data_source="PINN Inference" if new_res["pinn_trained"] else "PINN Init + Ref",
                )
                st.rerun()

    with col_flow:
        st.markdown('<div class="section-title">Section A: Airfoil Flow Visualization</div>', unsafe_allow_html=True)
        fig_flow = plot_airfoil_flow_streamlines(sim, field_mode="Velocity Magnitude", show_streamlines=True)
        st.plotly_chart(fig_flow, use_container_width=True)

    # --- Section B (Pressure Distribution) + Section C (Performance vs AoA) ---
    col_b, col_c = st.columns(2, gap="medium")
    with col_b:
        st.markdown('<div class="section-title">Section B: Pressure Distribution (Cp vs x/c)</div>', unsafe_allow_html=True)
        st.plotly_chart(plot_cp_distribution(sim), use_container_width=True)

    with col_c:
        st.markdown('<div class="section-title">Section C: Performance vs Angle of Attack</div>', unsafe_allow_html=True)
        st.plotly_chart(plot_cl_cd_vs_alpha(sim), use_container_width=True)

    # --- Section D (Pressure Contours) + Section E (Model Comparison) ---
    col_d, col_e = st.columns(2, gap="medium")
    with col_d:
        st.markdown('<div class="section-title">Section D: 2D Pressure Contours</div>', unsafe_allow_html=True)
        st.plotly_chart(plot_pressure_contour(sim), use_container_width=True)

    with col_e:
        st.markdown('<div class="section-title">Section E: Model Comparison (Log Training Error)</div>', unsafe_allow_html=True)
        st.plotly_chart(build_training_comparison_figure(), use_container_width=True)

    # --- Section F (Key Insights) + Section H (3D Aerodynamic View) ---
    col_f, col_h = st.columns([1.0, 1.4], gap="medium")
    with col_f:
        st.markdown('<div class="section-title">Section F: Key Model Insights</div>', unsafe_allow_html=True)
        insights_html = "".join(
            f"<div style='padding:8px 10px; margin-bottom:8px; background:rgba(15,28,56,0.65); border-left:2px solid #38BDF8; border-radius:6px; font-size:0.87rem;'>{item}</div>"
            for item in sim["insights"]
        )
        st.markdown(f'<div class="aero-card">{insights_html}</div>', unsafe_allow_html=True)

    with col_h:
        st.markdown('<div class="section-title">Section H: 3D Aerodynamic Surface View</div>', unsafe_allow_html=True)
        st.plotly_chart(plot_3d_airfoil_surface(sim), use_container_width=True)
