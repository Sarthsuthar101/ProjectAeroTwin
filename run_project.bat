@echo off
cd /d "d:\Infotact Solutions\ProjectAeroTwin"

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
)

echo [1/3] Training AeroTwinPINN and BaselineMLP...
python -m pinn.train --epochs 200 --airfoil 0012

echo [2/3] Running unit tests...
pytest tests/ -v

echo [3/3] Starting ProjectAeroTwin Streamlit Dashboard...
streamlit run frontend/app.py
pause
