"""
Database manager for ProjectAeroTwin simulation history and model checkpoints.
Supports SQLite (default) and optional PostgreSQL via SQLAlchemy.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine, desc
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()


class SimulationRecord(Base):
    """ORM model for storing aerodynamic simulation runs."""

    __tablename__ = "simulation_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    simulation_id = Column(String(64), unique=True, nullable=False, index=True)
    airfoil_type = Column(String(32), nullable=False)
    angle_of_attack = Column(Float, nullable=False)
    reynolds_number = Column(Float, nullable=False)
    freestream_velocity = Column(Float, nullable=False)
    air_density = Column(Float, nullable=False, default=1.225)
    dynamic_viscosity = Column(Float, nullable=False, default=1.81e-5)
    lift_coefficient = Column(Float, nullable=False)
    drag_coefficient = Column(Float, nullable=False)
    lift_to_drag = Column(Float, nullable=False)
    physics_residual = Column(Float, nullable=False)
    inference_time_ms = Column(Float, nullable=False, default=0.0)
    data_source = Column(String(64), nullable=False, default="PINN Inference")
    timestamp = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))


class DatabaseManager:
    """Manages persistence of simulation runs in SQLite or PostgreSQL."""

    def __init__(self, db_url: Optional[str] = None) -> None:
        if db_url is None:
            env_url = os.getenv("AEROTWIN_DATABASE_URL")
            if env_url:
                db_url = env_url
            else:
                db_path = Path(__file__).resolve().parent / "aerotwin_history.db"
                db_url = f"sqlite:///{db_path.as_posix()}"

        connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
        self.db_url = db_url
        self.engine = create_engine(db_url, connect_args=connect_args, future=True)
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)

    def get_connection_info(self) -> Dict[str, object]:
        """Return database backend type, connection health, and total record count."""
        backend = "SQLite" if self.db_url.startswith("sqlite") else "PostgreSQL / External"
        try:
            with self.SessionLocal() as session:
                count = session.query(SimulationRecord).count()
            return {"connected": True, "backend": backend, "record_count": count, "url_masked": self.db_url.split("@")[-1]}
        except Exception as exc:
            return {"connected": False, "backend": backend, "record_count": 0, "error": str(exc)}

    def log_simulation(
        self,
        airfoil_type: str,
        angle_of_attack: float,
        reynolds_number: float,
        freestream_velocity: float,
        lift_coefficient: float,
        drag_coefficient: float,
        physics_residual: float,
        air_density: float = 1.225,
        dynamic_viscosity: float = 1.81e-5,
        inference_time_ms: float = 0.0,
        data_source: str = "PINN Inference",
    ) -> str:
        """Insert a new simulation record and return its unique simulation_id."""
        sim_id = f"SIM-{uuid.uuid4().hex[:8].upper()}"
        ld_ratio = float(lift_coefficient / max(abs(drag_coefficient), 1e-6))

        record = SimulationRecord(
            simulation_id=sim_id,
            airfoil_type=airfoil_type,
            angle_of_attack=float(angle_of_attack),
            reynolds_number=float(reynolds_number),
            freestream_velocity=float(freestream_velocity),
            air_density=float(air_density),
            dynamic_viscosity=float(dynamic_viscosity),
            lift_coefficient=float(lift_coefficient),
            drag_coefficient=float(drag_coefficient),
            lift_to_drag=ld_ratio,
            physics_residual=float(physics_residual),
            inference_time_ms=float(inference_time_ms),
            data_source=data_source,
            timestamp=datetime.now(timezone.utc),
        )

        with self.SessionLocal() as session:
            session.add(record)
            session.commit()

        return sim_id

    def get_history(self, limit: int = 100) -> pd.DataFrame:
        """Retrieve recent simulation records as a Pandas DataFrame."""
        with self.SessionLocal() as session:
            rows = (
                session.query(SimulationRecord)
                .order_by(desc(SimulationRecord.timestamp))
                .limit(limit)
                .all()
            )

        if not rows:
            return pd.DataFrame(
                columns=[
                    "simulation_id",
                    "airfoil_type",
                    "angle_of_attack",
                    "reynolds_number",
                    "freestream_velocity",
                    "lift_coefficient",
                    "drag_coefficient",
                    "lift_to_drag",
                    "physics_residual",
                    "inference_time_ms",
                    "data_source",
                    "timestamp",
                ]
            )

        data: List[Dict[str, Any]] = []
        for r in rows:
            data.append(
                {
                    "simulation_id": r.simulation_id,
                    "airfoil_type": r.airfoil_type,
                    "angle_of_attack": r.angle_of_attack,
                    "reynolds_number": r.reynolds_number,
                    "freestream_velocity": r.freestream_velocity,
                    "lift_coefficient": round(r.lift_coefficient, 5),
                    "drag_coefficient": round(r.drag_coefficient, 5),
                    "lift_to_drag": round(r.lift_to_drag, 3),
                    "physics_residual": r.physics_residual,
                    "inference_time_ms": round(r.inference_time_ms, 2),
                    "data_source": r.data_source,
                    "timestamp": r.timestamp.strftime("%Y-%m-%d %H:%M:%S UTC"),
                }
            )
        return pd.DataFrame(data)

    def clear_history(self) -> int:
        """Delete all simulation history records and return count deleted."""
        with self.SessionLocal() as session:
            count = session.query(SimulationRecord).delete()
            session.commit()
        return count
