"""
Data collection module for ProjectAeroTwin.
Supports loading real CFD CSV datasets from data/raw/ or generating a clearly
labeled synthetic demonstration dataset for testing and pipeline verification.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from pinn.boundary_conditions import generate_naca4_airfoil, point_in_airfoil_mask

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
VALIDATION_DIR = ROOT_DIR / "data" / "validation"


def generate_potential_viscous_flow(
    x: np.ndarray,
    y: np.ndarray,
    alpha_deg: float,
    reynolds: float,
    airfoil_code: str = "0012",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a physically consistent synthetic 2D flow field (u, v, p) around an airfoil
    using doublet + circulation vortex + viscous boundary-layer wake deficit.
    Used strictly as a clearly labeled synthetic demonstration/reference dataset.
    """
    alpha_rad = math.radians(alpha_deg)
    digits = airfoil_code.replace("NACA", "").strip()
    thickness = int(digits[2:]) / 100.0 if len(digits) == 4 and digits.isdigit() else 0.12
    camber = int(digits[0]) / 100.0 if len(digits) == 4 and digits.isdigit() else 0.0

    # Shift origin to quarter-chord (0.25, 0)
    dx = x - 0.25
    dy = y
    r2 = dx**2 + dy**2 + 0.035
    r = np.sqrt(r2)

    u_inf = math.cos(alpha_rad)
    v_inf = math.sin(alpha_rad)

    # Doublet strength proportional to airfoil thickness
    kappa = 0.16 * (thickness / 0.12)
    u_doublet = -kappa * (dx**2 - dy**2) / (r2**2)
    v_doublet = -kappa * (2.0 * dx * dy) / (r2**2)

    # Circulation strength (Kutta condition approximation)
    gamma = 0.55 * (alpha_rad + 2.0 * camber)
    u_vortex = gamma * dy / (2.0 * math.pi * r2)
    v_vortex = -gamma * dx / (2.0 * math.pi * r2)

    u = u_inf + u_doublet + u_vortex
    v = v_inf + v_doublet + v_vortex

    # Viscous wake deficit downstream (x > 0.9) and near-wall damping
    wake_mask = np.where(x > 0.85, np.exp(-((y - 0.05 * math.sin(alpha_rad)) ** 2) / (0.015 + 0.02 * np.maximum(x - 0.85, 0.0))), 0.0)
    re_factor = 1.0 / (max(reynolds, 1e4) ** 0.15)
    u = u * (1.0 - 0.35 * re_factor * wake_mask)

    # Wall damping near airfoil surface
    wall_dist = np.maximum(r - 0.15, 0.0)
    bl_damp = 1.0 - np.exp(-wall_dist / (0.04 + 0.08 * re_factor))
    u = u * bl_damp
    v = v * bl_damp

    # Bernoulli pressure coefficient approximation: p = 0.5 * (1 - (u^2 + v^2))
    speed2 = u**2 + v**2
    p = 0.5 * (1.0 - speed2)
    return u.astype(np.float32), v.astype(np.float32), p.astype(np.float32)


def generate_synthetic_cfd_dataset(
    airfoil_code: str = "0012",
    save_path: Path | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a multi-angle, multi-Reynolds synthetic CFD demonstration CSV."""
    rng = np.random.default_rng(seed)
    ax, ay, _, _ = generate_naca4_airfoil(airfoil_code, num_points=100)

    alphas = [-2.0, 0.0, 4.0, 8.0, 12.0]
    reynolds_list = [5e5, 1e6, 2e6]
    records = []

    for alpha in alphas:
        for re in reynolds_list:
            gx = rng.uniform(-0.8, 2.2, 350)
            gy = rng.uniform(-1.0, 1.0, 350)
            outside = ~point_in_airfoil_mask(gx, gy, ax, ay)
            gx, gy = gx[outside][:240], gy[outside][:240]

            u, v, p = generate_potential_viscous_flow(gx, gy, alpha, re, airfoil_code)
            for xi, yi, ui, vi, pi in zip(gx, gy, u, v, p):
                records.append(
                    {
                        "x": float(xi),
                        "y": float(yi),
                        "reynolds": float(re),
                        "alpha": float(alpha),
                        "u": float(ui),
                        "v": float(vi),
                        "p": float(pi),
                        "airfoil": f"NACA{airfoil_code}",
                    }
                )

    df = pd.DataFrame(records)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = save_path or (RAW_DIR / f"synthetic_cfd_naca{airfoil_code}.csv")
    df.to_csv(out_path, index=False)
    return df


def load_or_create_dataset(
    csv_path: Path | None = None,
    airfoil_code: str = "0012",
) -> Tuple[pd.DataFrame, str]:
    """
    Load real CFD CSV if present in data/raw/, otherwise generate clearly labeled
    synthetic demonstration data.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if csv_path is not None and csv_path.exists():
        return pd.read_csv(csv_path), f"User Dataset ({csv_path.name})"

    real_candidates = [
        p for p in RAW_DIR.glob("*.csv") if not p.name.startswith("synthetic_")
    ]
    if real_candidates:
        chosen = real_candidates[0]
        return pd.read_csv(chosen), f"CFD Reference ({chosen.name})"

    synth_path = RAW_DIR / f"synthetic_cfd_naca{airfoil_code}.csv"
    if synth_path.exists():
        return pd.read_csv(synth_path), "Synthetic Demonstration Data"

    df = generate_synthetic_cfd_dataset(airfoil_code=airfoil_code, save_path=synth_path)
    return df, "Synthetic Demonstration Data"
