# ProjectAeroTwin: Final Project Report

## Abstract
Traditional Computational Fluid Dynamics (CFD) solvers provide high-fidelity aerodynamic predictions at high computational cost, limiting real-time digital twin deployment. **ProjectAeroTwin** presents a Physics-Informed Neural Network (PINN) surrogate framework that embeds the 2D steady incompressible Navier–Stokes equations directly into a PyTorch neural network conditioned on spatial coordinates, Reynolds number ($Re$), and angle of attack ($\alpha$).

## 1. Introduction & Objectives
- Build an end-to-end, industry-standard Data Science & Scientific ML pipeline.
- Compare a physics-constrained `AeroTwinPINN` against a purely data-driven `BaselineMLP`.
- Deliver an interactive aerospace Digital Twin web application in Streamlit with SQLite/PostgreSQL persistence and MLflow experiment tracking.

## 2. System Architecture
1. **Data & CFD Layer (`cfd/`, `backend/`):** Supports OpenFOAM ASCII/CSV exports, XFOIL polars, and a clearly labeled synthetic potential-viscous demonstration dataset when external CFD files are unavailable.
2. **PINN Core (`pinn/`):** Automatic-differentiation Navier–Stokes residuals, NACA 4-digit cosine-spaced geometry generator, boundary/collocation sampler, and configurable composite loss trainer.
3. **Evaluation (`evaluation/`):** Computes MAE, MSE, RMSE, $R^2$, physics conservation residual, boundary condition MSE, and inference latency.
4. **Visualization & UI (`visualizations/`, `frontend/`):** Interactive Plotly streamlines, 2D pressure contours, $C_p$ vs $x/c$ curves, $C_L/C_D$ polars, and 3D extruded wing surface pressure views.

## 3. Verification & Results Reporting Policy
All metrics displayed in the dashboard and benchmark tables are computed dynamically from the loaded PyTorch checkpoints and validation splits. When trained on synthetic demonstration data, the UI explicitly labels the data source to distinguish it from external OpenFOAM/XFOIL CFD runs.

## 4. Conclusion & Future Work
ProjectAeroTwin demonstrates how Scientific ML can unify physical PDE constraints with interactive Digital Twin engineering tools. Future extensions include unsteady RANS/URANS turbulence closures, 3D wing meshes, and multi-fidelity transfer learning from wind-tunnel sensors.
