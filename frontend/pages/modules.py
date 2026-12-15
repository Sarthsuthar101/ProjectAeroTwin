"""
Dedicated Streamlit sub-pages for ProjectAeroTwin:
- Airfoil Analysis
- Flow Visualization
- Pressure Analysis
- Lift & Drag
- PINN vs CFD
- Model Evaluation
- Simulation History
- About Project
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.aerodynamic_calculations import compute_static_pressure
from backend.data_collection import RAW_DIR, generate_potential_viscous_flow
from backend.large_dataset_loader import scan_large_dataset_directory, stream_sample_from_directory
from backend.preprocessing import process_uploaded_cfd_csv, validate_cfd_dataframe
from cfd.openfoam_reader import load_openfoam_csv
from cfd.xfoil_analysis import parse_xfoil_polar
from database.db_manager import DatabaseManager
from evaluation.benchmarking import run_benchmark_suite
from evaluation.model_comparison import build_training_comparison_figure
from pinn.boundary_conditions import generate_naca4_airfoil
from pinn.inference import load_training_history
from pinn.train import train_models
from visualizations.flow_visualization import plot_airfoil_flow_streamlines
from visualizations.pressure_visualization import (
    plot_cl_cd_vs_alpha,
    plot_cp_distribution,
    plot_pressure_contour,
)


def render_airfoil_analysis(sim_state: Dict[str, object]) -> None:
    st.markdown('<div class="section-title">Airfoil Geometry & Flow Condition Analysis</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.0, 2.0], gap="medium")

    with c1:
        code = st.selectbox("Select NACA Profile", ["0012", "2412", "4412"], format_func=lambda x: f"NACA {x}")
        chord = st.slider("Chord Length (m)", 0.5, 3.0, 1.0, 0.1)
        n_pts = st.slider("Surface Resolution (Points)", 60, 200, 120, 20)
        alpha = st.slider("Preview Angle of Attack (°)", -6.0, 16.0, float(sim_state["params"]["alpha_deg"]), 0.5)
        re_num = float(sim_state["params"]["reynolds"])

        digits = code.strip()
        st.markdown(
            f"""
            <div class="aero-card">
                <b>Profile Specifications (NACA {code})</b><br/>
                • Max Camber: {int(digits[0])}% chord<br/>
                • Camber Position: {int(digits[1])*10}% chord<br/>
                • Max Thickness: {int(digits[2:])}% chord<br/>
                • Reynolds Number: {re_num:.2e}<br/>
                • Chord Length: {chord:.2f} m
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        ax, ay, _, _ = generate_naca4_airfoil(code, num_points=n_pts, chord=chord)
        # Rotate geometry visually by -alpha for physical pitch-up view
        rad = np.deg2rad(-alpha)
        xr = ax * np.cos(rad) - ay * np.sin(rad)
        yr = ax * np.sin(rad) + ay * np.cos(rad)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=xr,
                y=yr,
                fill="toself",
                fillcolor="rgba(0, 229, 255, 0.15)",
                line=dict(color="#00E5FF", width=2.5),
                name=f"NACA {code} (α={alpha}°)",
            )
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(10,18,36,0)",
            plot_bgcolor="rgba(11,19,43,0.8)",
            xaxis_title="Chordwise Position x (m)",
            yaxis_title="Thickness y (m)",
            yaxis=dict(scaleanchor="x", scaleratio=1),
            height=420,
        )
        st.plotly_chart(fig, use_container_width=True)

        coords_df = pd.DataFrame({"x": np.round(ax, 6), "y": np.round(ay, 6)})
        st.download_button(
            "⬇️ Download Airfoil Coordinates (CSV)",
            coords_df.to_csv(index=False).encode("utf-8"),
            file_name=f"naca{code}_coordinates.csv",
            mime="text/csv",
        )


def render_flow_visualization(sim_state: Dict[str, object]) -> None:
    st.markdown('<div class="section-title">Interactive 2D Flow Field & Streamline Explorer</div>', unsafe_allow_html=True)
    sim = sim_state["result"]

    col1, col2, col3 = st.columns(3)
    with col1:
        mode = st.selectbox(
            "Flow Field Variable",
            ["Velocity Magnitude", "Horizontal Velocity (u)", "Vertical Velocity (v)"],
        )
    with col2:
        show_stream = st.checkbox("Overlay Velocity Streamlines", value=True)
    with col3:
        show_sep = st.checkbox("Highlight Flow Separation Indicators", value=True)

    fig = plot_airfoil_flow_streamlines(
        sim, field_mode=mode, show_streamlines=show_stream, show_separation=show_sep, height=520
    )
    st.plotly_chart(fig, use_container_width=True)

    sep = sim["separation"]
    if sep["separation_detected"]:
        st.warning(
            f"Flow reversal / separation detected over {sep['separation_area_fraction']*100:.2f}% of near-airfoil ROI."
        )
    else:
        st.success("Attached boundary-layer flow across the upper surface (no significant separation zone detected).")


def render_pressure_analysis(sim_state: Dict[str, object]) -> None:
    st.markdown('<div class="section-title">Surface & Field Pressure Analysis</div>', unsafe_allow_html=True)
    sim = sim_state["result"]
    params = sim_state["params"]

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.plotly_chart(plot_cp_distribution(sim, height=380), use_container_width=True)
    with c2:
        st.plotly_chart(plot_pressure_contour(sim, height=380), use_container_width=True)

    surf = sim["surface_cp"]
    p_static_upper = compute_static_pressure(surf["cp_upper_pinn"], params["rho"], params["v_inf"])
    p_static_lower = compute_static_pressure(surf["cp_lower_ref"], params["rho"], params["v_inf"])

    df_cp = pd.DataFrame(
        {
            "x_over_c": np.round(surf["xc"], 4),
            "Cp_PINN_Upper": np.round(surf["cp_upper_pinn"], 5),
            "Cp_CFD_Ref_Upper": np.round(surf["cp_upper_ref"], 5),
            "Cp_CFD_Ref_Lower": np.round(surf["cp_lower_ref"], 5),
            "Static_Pressure_Upper_Pa": np.round(p_static_upper, 2),
            "Static_Pressure_Lower_Pa": np.round(p_static_lower, 2),
        }
    )
    st.dataframe(df_cp.head(15), use_container_width=True)
    st.download_button(
        "⬇️ Download Pressure Analysis Results (CSV)",
        df_cp.to_csv(index=False).encode("utf-8"),
        file_name=f"pressure_analysis_naca{params['airfoil_code']}.csv",
        mime="text/csv",
    )


def render_lift_and_drag(sim_state: Dict[str, object]) -> None:
    st.markdown('<div class="section-title">Lift, Drag & Aerodynamic Force Analysis</div>', unsafe_allow_html=True)
    sim = sim_state["result"]
    forces = sim["forces"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Lift Coefficient (CL)", f"{sim['cl']:.4f}")
    m2.metric("Drag Coefficient (CD)", f"{sim['cd']:.4f}")
    m3.metric("Lift Force (N/m span)", f"{forces['lift_force_n']:.2f} N")
    m4.metric("Drag Force (N/m span)", f"{forces['drag_force_n']:.2f} N")

    st.plotly_chart(plot_cl_cd_vs_alpha(sim, height=400), use_container_width=True)

    with st.expander("📘 Physical Equations & Aerodynamic Assumptions"):
        st.markdown(
            """
            - **Dynamic Pressure:** $q_\\infty = \\frac{1}{2} \\rho V_\\infty^2$
            - **Pressure Integration:** $C_n = \\int_0^1 (C_{p,\\text{lower}} - C_{p,\\text{upper}})\\, d(x/c)$
            - **Lift & Drag Resolution:** $C_L = C_n \\cos(\\alpha)$, $C_D = C_{D,\\text{pressure}} + C_{D,\\text{skin-friction}}$
            - **Assumptions:** Steady, 2D incompressible flow, unit span ($b = 1.0\\text{ m}$), chord $c = 1.0\\text{ m}$, Prandtl–Schlichting turbulent skin-friction correction.
            """
        )


def render_pinn_vs_cfd(sim_state: Dict[str, object]) -> None:
    st.markdown('<div class="section-title">PINN vs Baseline MLP vs CFD Reference Benchmarking</div>', unsafe_allow_html=True)
    code = sim_state["params"]["airfoil_code"]

    with st.expander("📂 Upload Real-World CFD (OpenFOAM CSV, Max 500MB) or XFOIL Polar Data", expanded=False):
        up_col1, up_col2 = st.columns(2)
        with up_col1:
            cfd_file = st.file_uploader("Upload CFD Field CSV (auto-cleans nulls)", type=["csv"], key="cfd_up")
            if cfd_file is not None:
                dest = RAW_DIR / cfd_file.name
                try:
                    stats = process_uploaded_cfd_csv(cfd_file.getvalue(), dest)
                    st.success(
                        f"Loaded `{cfd_file.name}` ({stats['kept_rows']:,} valid rows, {stats['nulls_removed']:,} null rows removed)."
                    )
                except Exception as exc:
                    st.error(f"Could not parse CFD CSV: {exc}")
            # Sample CFD CSV generator for quick testing
            sx = np.linspace(-0.5, 1.5, 25)
            sy = np.linspace(-0.5, 0.5, 20)
            sxx, syy = np.meshgrid(sx, sy)
            su, sv, sp = generate_potential_viscous_flow(sxx.ravel(), syy.ravel(), 6.0, 1e6, code)
            sample_cfd_df = pd.DataFrame({
                "x": np.round(sxx.ravel(), 5),
                "y": np.round(syy.ravel(), 5),
                "reynolds": 1e6,
                "alpha": 6.0,
                "u": np.round(su, 5),
                "v": np.round(sv, 5),
                "p": np.round(sp, 5),
            })
            st.download_button(
                "⬇️ Download Sample CFD Field CSV",
                sample_cfd_df.to_csv(index=False).encode("utf-8"),
                file_name=f"sample_cfd_naca{code}.csv",
                mime="text/csv",
                key="dl_sample_cfd",
            )
        with up_col2:
            xfoil_file = st.file_uploader("Upload XFOIL Polar Export (.txt)", type=["txt", "dat"], key="xf_up")
            if xfoil_file is not None:
                RAW_DIR.mkdir(parents=True, exist_ok=True)
                xf_dest = RAW_DIR / xfoil_file.name
                xf_dest.write_bytes(xfoil_file.getvalue())
                try:
                    df_xf = parse_xfoil_polar(xf_dest)
                    st.success(f"Parsed XFOIL polar `{xfoil_file.name}` ({len(df_xf)} AoA points).")
                    st.dataframe(df_xf.head(6), use_container_width=True)
                except Exception as exc:
                    st.error(f"Could not parse XFOIL file: {exc}")

    with st.expander("🗄️ Connect 1 TB+ Out-of-Core CFD Dataset (Streaming / Sharded CSV & Parquet)", expanded=False):
        st.caption(
            "Connect a multi-gigabyte or terabyte-scale CFD directory. ProjectAeroTwin scans shards and streams bounded mini-batches in O(1) RAM."
        )
        big_dir = st.text_input("Dataset Directory Path", value=str(RAW_DIR), key="big_data_dir")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("🔍 Scan Dataset Footprint"):
                info = scan_large_dataset_directory(big_dir)
                if not info.get("exists"):
                    st.error(info.get("error", "Directory not found."))
                else:
                    st.success(
                        f"Found **{info['file_count']}** shard(s) | Total Size: **{info['total_gb']} GB** ({info['total_tb']} TB) | Schema Valid: **{info['schema_valid']}**"
                    )
        with b2:
            sample_rows = st.number_input("Stream Sample Rows for Benchmarking", 5_000, 200_000, 25_000, 5_000)
            if st.button("⚡ Stream Sample to Active Workspace"):
                try:
                    df_stream, stream_msg = stream_sample_from_directory(big_dir, max_rows=int(sample_rows))
                    RAW_DIR.mkdir(parents=True, exist_ok=True)
                    df_stream.to_csv(RAW_DIR / "streamed_cfd_sample.csv", index=False)
                    st.success(f"{stream_msg} saved to `data/raw/streamed_cfd_sample.csv`.")
                except Exception as exc:
                    st.error(f"Streaming failed: {exc}")

    try:
        with st.spinner("Running validation benchmark suite..."):
            bench = run_benchmark_suite(airfoil_code=code)
    except Exception as exc:
        st.error(f"Benchmark error: {exc}")
        return

    st.info(f"**Validation Data Source:** {bench['data_source']} ({bench['val_samples']} validation points)")
    if "Synthetic" in bench["data_source"]:
        st.caption("Note: Synthetic demonstration data is used because no external CFD CSV was placed in `data/raw/`.")

    df_bench = bench["summary_df"]
    st.dataframe(df_bench, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_err = go.Figure(
            data=[
                go.Bar(name="MAE", x=df_bench["Model"], y=df_bench["MAE"], marker_color="#10B981"),
                go.Bar(name="RMSE", x=df_bench["Model"], y=df_bench["RMSE"], marker_color="#F59E0B"),
            ]
        )
        fig_err.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(9, 9, 11, 0)",
            plot_bgcolor="rgba(20, 19, 22, 0.78)",
            barmode="group",
            title="Prediction Error Comparison (Lower is Better)",
            height=340,
        )
        st.plotly_chart(fig_err, use_container_width=True)

    with c2:
        fig_r2 = go.Figure(
            data=[
                go.Bar(name="R² Score", x=df_bench["Model"], y=df_bench["R2_Score"], marker_color="#10B981"),
            ]
        )
        fig_r2.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(9, 9, 11, 0)",
            plot_bgcolor="rgba(20, 19, 22, 0.78)",
            title="R² Goodness-of-Fit Score",
            height=340,
        )
        st.plotly_chart(fig_r2, use_container_width=True)

    st.download_button(
        "⬇️ Download Benchmark Report (CSV)",
        df_bench.to_csv(index=False).encode("utf-8"),
        file_name="pinn_vs_mlp_benchmark.csv",
        mime="text/csv",
    )


def render_model_evaluation(engine, sim_state: Dict[str, object]) -> None:
    st.markdown('<div class="section-title">PINN Model Training & Loss Evaluation</div>', unsafe_allow_html=True)

    with st.expander("⚙️ Configure & Run PINN Training Pipeline", expanded=not engine.pinn_trained):
        c1, c2, c3, c4 = st.columns(4)
        epochs = c1.number_input("Epochs", 20, 1000, 120, 20)
        lr = c2.number_input("Learning Rate", 1e-4, 1e-2, 1e-3, format="%.4f")
        lam_phys = c3.number_input("λ_physics", 0.0, 10.0, 0.5, 0.1)
        lam_bc = c4.number_input("λ_boundary", 0.0, 10.0, 2.0, 0.5)

        if st.button("🧠 Train AeroTwinPINN & BaselineMLP"):
            prog = st.progress(0.0, text="Initializing PyTorch training...")
            status_box = st.empty()

            def _cb(ep: int, tot: int, metrics: Dict[str, float]) -> None:
                if ep == 1 or ep == tot or ep % 5 == 0:
                    prog.progress(ep / tot, text=f"Epoch {ep}/{tot} | PINN Val: {metrics['pinn_val_loss']:.5f} | Physics: {metrics['pinn_physics_loss']:.5f}")

            hist = train_models(
                epochs=int(epochs),
                lr=float(lr),
                lambda_physics=float(lam_phys),
                lambda_boundary=float(lam_bc),
                airfoil_code=sim_state["params"]["airfoil_code"],
                progress_callback=_cb,
            )
            engine.reload_models()
            st.session_state["sim_state"]["result"] = engine.run_simulation(**sim_state["params"])
            status_box.success(f"Training completed in {hist['training_time_sec']}s! Checkpoints saved to `models/`.")

    history = load_training_history()
    if history:
        st.caption(f"Training Data Source: **{history.get('data_source', 'Unknown')}** | Total Time: **{history.get('training_time_sec', 0)}s**")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final PINN Total Loss", f"{history['pinn_total_loss'][-1]:.5f}")
        m2.metric("Final Physics Loss", f"{history['pinn_physics_loss'][-1]:.5f}")
        m3.metric("Final Boundary Loss", f"{history['pinn_boundary_loss'][-1]:.5f}")
        m4.metric("Final PINN Val Loss", f"{history['pinn_val_loss'][-1]:.5f}")

        st.plotly_chart(build_training_comparison_figure(history), use_container_width=True)
    else:
        st.warning("No saved `models/training_history.json` found. Run training above or via CLI `python -m pinn.train`.")


def render_simulation_history(db_manager) -> None:
    st.markdown('<div class="section-title">Simulation History & Database Trust Status</div>', unsafe_allow_html=True)

    active_db = st.session_state.get("custom_db_manager", db_manager)
    db_info = active_db.get_connection_info()

    with st.expander("🛡️ Database Backend & Integrity Settings (SQLite / PostgreSQL)", expanded=False):
        if db_info.get("connected"):
            st.success(
                f"Connected to **{db_info['backend']}** (`{db_info['url_masked']}`) — **{db_info['record_count']}** verified simulation records."
            )
        else:
            st.error(f"Database connection error: {db_info.get('error')}")

        pg_url = st.text_input(
            "Optional PostgreSQL Connection URI",
            placeholder="postgresql://user:password@localhost:5432/aerotwin",
            key="pg_uri_input",
        )
        col_db1, col_db2 = st.columns(2)
        with col_db1:
            if st.button("🔌 Connect External Database"):
                if pg_url.strip():
                    try:
                        new_db = DatabaseManager(db_url=pg_url.strip())
                        info = new_db.get_connection_info()
                        if info.get("connected"):
                            st.session_state["custom_db_manager"] = new_db
                            st.success("Connected & verified external database!")
                            st.rerun()
                        else:
                            st.error(f"Failed: {info.get('error')}")
                    except Exception as exc:
                        st.error(f"Connection failed: {exc}")
        with col_db2:
            if st.button("↩️ Reset to Local SQLite"):
                st.session_state.pop("custom_db_manager", None)
                st.rerun()

    df_hist = active_db.get_history(limit=200)

    if df_hist.empty:
        st.info("No simulations logged yet. Click **Run Simulation / Analysis** on the Overview page to record runs.")
    else:
        st.dataframe(df_hist, use_container_width=True)
        c1, c2 = st.columns([1, 4])
        with c1:
            st.download_button(
                "⬇️ Export History (CSV)",
                df_hist.to_csv(index=False).encode("utf-8"),
                file_name="aerotwin_simulation_history.csv",
                mime="text/csv",
            )
        with c2:
            if st.button("🗑️ Clear History"):
                deleted = active_db.clear_history()
                st.success(f"Cleared {deleted} simulation records.")
                st.rerun()


def render_html_view() -> None:
    st.markdown('<div class="section-title">Interactive HTML5 Project View</div>', unsafe_allow_html=True)
    html_path = Path(__file__).resolve().parent.parent / "aerotwin_html_view.html"
    if html_path.exists():
        html_str = html_path.read_text(encoding="utf-8")
        st.components.v1.html(html_str, height=780, scrolling=True)
    else:
        st.error(f"HTML view file not found at {html_path}")


def render_about_project() -> None:
    st.markdown('<div class="section-title">About ProjectAeroTwin</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="aero-card">
            <h3>ProjectAeroTwin: AI-Powered Aerodynamic Digital Twin</h3>
            <p>
                <b>ProjectAeroTwin</b> is an industry-level M.Sc. Data Science & Machine Learning system that
                combines <b>Physics-Informed Neural Networks (PINNs)</b> with aerodynamic CFD workflows to predict
                2D steady incompressible flow fields <i>(u, v, p)</i> and aerodynamic forces <i>(CL, CD, Cp)</i> in milliseconds.
            </p>
            <ul>
                <li><b>Governing Physics:</b> 2D Steady Incompressible Navier–Stokes Continuity & Momentum PDEs via PyTorch Autograd.</li>
                <li><b>Neural Architecture:</b> Fourier Feature Embeddings + Residual SiLU MLP conditioned on (x, y, Re, α).</li>
                <li><b>Engineering Stack:</b> Python 3.11, PyTorch, Streamlit, Plotly, Scikit-learn, SQLAlchemy, MLflow.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    st.switch_page("app.py")
