# ProjectAeroTwin: Presentation (PPT) Slide Deck Outline

1. **Title Slide:** ProjectAeroTwin — AI-Powered Aerodynamic Digital Twin Using PINNs.
2. **Problem Statement:** Why CFD is accurate but slow for real-time Digital Twins, and why pure ML violates physics.
3. **Project Objectives & Scope:** End-to-end M.Sc. Data Science workflow, Navier–Stokes PINN, and interactive UI.
4. **Aerodynamic Governing Physics:** 2D Steady Incompressible Continuity & Momentum Equations + Boundary Conditions.
5. **System Architecture:** Data/CFD Pipeline $\rightarrow$ PyTorch PINN $\rightarrow$ Evaluation/MLflow $\rightarrow$ Streamlit & SQLite.
6. **PINN Model Design:** Fourier Feature Encoding + Residual SiLU MLP + Composite Loss ($\lambda_{\text{data}}, \lambda_{\text{physics}}, \lambda_{\text{boundary}}$).
7. **Data Pipeline & EDA:** NACA 0012 / 2412 / 4412 geometry, collocation sampling, and normalization.
8. **Dashboard Walkthrough (Overview):** 4 KPI Cards, Streamlines, Pressure Contours, $C_p$ vs $x/c$, and 3D Wing View.
9. **PINN vs Baseline MLP Benchmarking:** MAE, RMSE, $R^2$, Physics Residual, and Inference Speedup.
10. **Model Evaluation & Loss Convergence:** Logarithmic training/validation/physics loss curves.
11. **Live Demonstration Plan:** Running `streamlit run frontend/app.py`, sweeping $\alpha$ & $Re$, and exporting CSV reports.
12. **Conclusion & Future Scope:** Turbulence modeling ($k\text{-}\omega$ SST), unsteady flows, and real-time sensor assimilation.
