"""
Aerodynamic force, pressure coefficient (Cp), and flow separation calculations.

Assumptions (2D Incompressible Steady Aerodynamics):
- Reference chord length c = 1.0 m (unless specified).
- Dynamic pressure q_inf = 0.5 * rho * U_inf^2.
- Pressure coefficient Cp = (p - p_inf) / q_inf (for non-dimensional p_nd, Cp = 2 * p_nd).
- Lift and Drag per unit span: L' = q_inf * c * CL, D' = q_inf * c * CD.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


def compute_pressure_coefficient(
    p_non_dim: np.ndarray,
    p_inf: float = 0.0,
) -> np.ndarray:
    """Convert non-dimensional static pressure p/(rho*U_inf^2) to Cp."""
    return 2.0 * (p_non_dim - p_inf)


def compute_static_pressure(
    cp: np.ndarray,
    rho: float,
    v_inf: float,
    p_atm: float = 101325.0,
) -> np.ndarray:
    """Compute dimensional static pressure (Pa) from Cp, air density, and freestream speed."""
    q_inf = 0.5 * rho * (v_inf**2)
    return p_atm + cp * q_inf


def compute_surface_cp_distribution(
    airfoil_code: str,
    alpha_deg: float,
    reynolds: float,
    num_points: int = 100,
) -> Dict[str, np.ndarray]:
    """
    Compute upper and lower surface Cp(x/c) reference curve using thin-airfoil
    vortex-sheet pressure distribution with viscous trailing-edge correction.
    """
    xc = np.linspace(0.005, 0.995, num_points)
    alpha_rad = math.radians(alpha_deg)
    digits = airfoil_code.replace("NACA", "").strip()
    camber = int(digits[0]) / 100.0 if len(digits) == 4 and digits.isdigit() else 0.0
    thickness = int(digits[2:]) / 100.0 if len(digits) == 4 and digits.isdigit() else 0.12

    # Base thickness pressure perturbation (suction peak near leading edge)
    cp_thick = -2.2 * (thickness / 0.12) * (0.28 * np.sqrt((1.0 - xc) / np.maximum(xc, 0.015)) - 0.12)
    cp_thick = np.clip(cp_thick, -2.5, 0.9)

    # Lifting pressure difference delta_Cp ~ 4 * (alpha + 2*camber) * sqrt((1-x)/x)
    lift_term = 2.0 * (alpha_rad + 2.0 * camber) * np.sqrt((1.0 - xc) / np.maximum(xc, 0.015))
    re_visc = 1.0 - 0.08 * (1e6 / max(reynolds, 5e4)) ** 0.25

    cp_upper = cp_thick - lift_term * re_visc
    cp_lower = cp_thick + 0.75 * lift_term * re_visc

    # Enforce stagnation near x/c -> 0
    cp_upper[0] = min(1.0, cp_upper[0] + 0.35)
    cp_lower[0] = min(1.0, cp_lower[0] + 0.45)

    return {
        "xc": xc,
        "cp_upper": cp_upper,
        "cp_lower": cp_lower,
    }


def integrate_cl_cd_from_cp(
    xc: np.ndarray,
    cp_upper: np.ndarray,
    cp_lower: np.ndarray,
    alpha_deg: float,
    reynolds: float,
    thickness: float = 0.12,
) -> Tuple[float, float]:
    """
    Integrate normal force coefficient Cn from surface Cp difference and resolve
    into Lift (CL) and Drag (CD) with skin-friction drag estimate.
    """
    alpha_rad = math.radians(alpha_deg)
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    cn = float(trapz_fn(cp_lower - cp_upper, xc))

    # Skin friction drag (Prandtl-Schlichting turbulent flat-plate + form factor)
    cf = 0.074 / (max(reynolds, 1e4) ** 0.2)
    form_factor = 1.0 + 2.0 * thickness + 60.0 * (thickness**4)
    cd_friction = 2.0 * cf * form_factor

    cl = cn * math.cos(alpha_rad)
    cd = abs(cn * math.sin(alpha_rad)) * 0.35 + cd_friction
    return float(cl), float(max(cd, 1e-4))


def compute_aerodynamic_forces(
    cl: float,
    cd: float,
    rho: float = 1.225,
    v_inf: float = 30.0,
    chord: float = 1.0,
    span: float = 1.0,
) -> Dict[str, float]:
    """Calculate dimensional Lift Force (N), Drag Force (N), and dynamic pressure (Pa)."""
    q_inf = 0.5 * rho * (v_inf**2)
    area = chord * span
    lift_force = q_inf * area * cl
    drag_force = q_inf * area * cd
    return {
        "dynamic_pressure_pa": float(q_inf),
        "lift_force_n": float(lift_force),
        "drag_force_n": float(drag_force),
        "lift_to_drag": float(cl / max(abs(cd), 1e-6)),
    }


def detect_flow_separation(
    u_field: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
) -> Dict[str, object]:
    """
    Detect potential flow separation zones where streamwise velocity u < 0
    downstream of the leading edge (0 < x < 1.2, |y| < 0.35).
    """
    roi = (x_grid > 0.05) & (x_grid < 1.25) & (np.abs(y_grid) < 0.35)
    rev_flow = roi & (u_field < 0.0)
    sep_fraction = float(np.sum(rev_flow) / max(np.sum(roi), 1))
    return {
        "separation_detected": sep_fraction > 0.015,
        "separation_area_fraction": sep_fraction,
        "rev_x": x_grid[rev_flow],
        "rev_y": y_grid[rev_flow],
    }
