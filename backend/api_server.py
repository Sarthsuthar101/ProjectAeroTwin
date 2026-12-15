"""
FastAPI Live Telemetry & PINN Inference Server for ProjectAeroTwin.
Runs standalone (`uvicorn backend.api_server:app --port 8000`) or
auto-started in a background thread from Streamlit.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Dict, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from backend.data_collection import load_or_create_dataset
from backend.prediction_engine import AeroTwinPredictionEngine
from database.db_manager import DatabaseManager

app = FastAPI(
    title="ProjectAeroTwin Live API",
    description="Real-time PINN Aerodynamic Inference & 1-Second Live Telemetry Stream",
    version="1.0.0",
)

_engine: Optional[AeroTwinPredictionEngine] = None
_db: Optional[DatabaseManager] = None
_stream_step = 0


def _get_engine() -> AeroTwinPredictionEngine:
    global _engine
    if _engine is None:
        _engine = AeroTwinPredictionEngine()
    return _engine


def _get_db() -> DatabaseManager:
    global _db
    if _db is None:
        _db = DatabaseManager()
    return _db


class PredictRequest(BaseModel):
    airfoil_code: str = "0012"
    alpha_deg: float = 6.0
    reynolds: float = 1e6
    v_inf: float = 35.0
    rho: float = 1.225
    mu: float = 1.81e-5
    log_to_db: bool = True


@app.get("/health")
def health_check() -> Dict[str, object]:
    eng = _get_engine()
    _, src = load_or_create_dataset()
    return {
        "status": "ok",
        "pinn_trained": eng.pinn_trained,
        "dataset_source": src,
    }


@app.post("/predict")
def predict(req: PredictRequest) -> Dict[str, object]:
    eng = _get_engine()
    res = eng.run_simulation(
        airfoil_code=req.airfoil_code,
        alpha_deg=req.alpha_deg,
        reynolds=req.reynolds,
        v_inf=req.v_inf,
        rho=req.rho,
        mu=req.mu,
    )
    sim_id = None
    if req.log_to_db:
        sim_id = _get_db().log_simulation(
            airfoil_type=f"NACA {req.airfoil_code}",
            angle_of_attack=req.alpha_deg,
            reynolds_number=req.reynolds,
            freestream_velocity=req.v_inf,
            lift_coefficient=res["cl"],
            drag_coefficient=res["cd"],
            physics_residual=res["physics_residual"],
            air_density=req.rho,
            dynamic_viscosity=req.mu,
            inference_time_ms=res["inference_time_ms"],
            data_source="FastAPI Live PINN",
        )
    return {
        "simulation_id": sim_id,
        "airfoil_code": req.airfoil_code,
        "alpha_deg": req.alpha_deg,
        "reynolds": req.reynolds,
        "v_inf": req.v_inf,
        "cl": res["cl"],
        "cd": res["cd"],
        "lift_to_drag": res["forces"]["lift_to_drag"],
        "physics_residual": res["physics_residual"],
        "inference_time_ms": res["inference_time_ms"],
    }


@app.get("/live-stream")
def live_stream(airfoil_code: str = "0012", reynolds: float = 1e6) -> Dict[str, object]:
    """Generate the next 1-second live aerodynamic telemetry packet."""
    global _stream_step
    _stream_step += 1
    alpha_deg = round(4.0 + 5.0 * math.sin(_stream_step * 0.45), 2)
    v_inf = round(35.0 + 10.0 * math.cos(_stream_step * 0.3), 1)
    req = PredictRequest(
        airfoil_code=airfoil_code,
        alpha_deg=alpha_deg,
        reynolds=reynolds,
        v_inf=v_inf,
        log_to_db=True,
    )
    payload = predict(req)
    payload["stream_step"] = _stream_step
    return payload


@app.post("/push-live")
def push_live(req: PredictRequest) -> Dict[str, object]:
    """Push an immediate live aerodynamic telemetry frame."""
    return predict(req)


def start_background_fastapi(host: str = "127.0.0.1", port: int = 8000) -> bool:
    """Start Uvicorn FastAPI server in a daemon thread if not already running."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex((host, port)) == 0:
            return True  # Already listening

    try:
        import uvicorn

        config = uvicorn.Config(app, host=host, port=port, log_level="warning")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        time.sleep(0.4)
        return True
    except Exception:
        return False
