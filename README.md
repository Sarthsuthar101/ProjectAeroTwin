cd "d:\Infotact Solutions\ProjectAeroTwin"
git add .
git commit -m "Add GitHub Pages index.html interactive view"
git push

# ProjectAeroTwin: AI-Powered Aerodynamic Digital Twin Using Physics-Informed Neural Networks (PINNs)

**ProjectAeroTwin** is an industry-grade M.Sc. Data Science & Machine Learning platform that predicts 2D steady incompressible aerodynamic flow fields $(u, v, p)$, surface pressure distributions ($C_p$), and lift/drag performance ($C_L, C_D$) around NACA airfoils using **PyTorch Physics-Informed Neural Networks (PINNs)**.

---

## Key Features
- **PyTorch PINN Solver (`pinn/`):** Fourier-feature + Residual SiLU MLP enforcing 2D steady incompressible Navier–Stokes continuity and momentum equations via automatic differentiation.
- **Aerodynamic Digital Twin UI (`frontend/`):** Dark-navy glassmorphism Streamlit dashboard with 9 interactive modules, live simulation controls, 2D streamlines, pressure contours, and 3D airfoil surface visualization.
- **CFD & XFOIL Integration (`cfd/`):** OpenFOAM internalField/CSV parser and XFOIL polar parser, with clearly labeled synthetic potential-viscous demonstration data when external CFD files are absent.
- **Benchmarking & Tracking (`evaluation/`, `database/`):** Quantitative comparison of `AeroTwinPINN` vs `BaselineMLP` (MAE, MSE, RMSE, $R^2$, Physics Residual, BC Error, Inference Time), MLflow experiment tracking, and SQLite/PostgreSQL simulation history.

---

## Execution Instructions (Windows PowerShell)

1. **Create a Python 3.11 virtual environment:**
   ```powershell
   cd "d:\Infotact Solutions\ProjectAeroTwin"
   python -m venv .venv
   ```

2. **Activate the virtual environment:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Prepare the dataset & train the PINN + Baseline MLP models:**
   ```powershell
   python -c "from backend.data_collection import load_or_create_dataset; df, src = load_or_create_dataset(); print(src, len(df))"
   python -m pinn.train --epochs 200 --airfoil 0012
   ```

5. **Run unit tests:**
   ```powershell
   pytest tests/ -v
   ```

6. **Start the Streamlit dashboard:**
   ```powershell
   streamlit run frontend/app.py
   ```
