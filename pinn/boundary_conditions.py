"""
Airfoil geometry generation (NACA 4-digit series) and boundary/collocation
condition sampling for Physics-Informed Neural Networks.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch


def generate_naca4_airfoil(
    code: str = "0012",
    num_points: int = 120,
    chord: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate closed NACA 4-digit airfoil coordinates using cosine spacing.

    Returns:
        x_full: Closed loop x-coordinates (2*num_points - 1,)
        y_full: Closed loop y-coordinates (2*num_points - 1,)
        x_upper, y_upper (plus lower surface can be sliced cleanly)
    """
    digits = code.replace("NACA", "").strip()
    if len(digits) != 4 or not digits.isdigit():
        raise ValueError(f"Unsupported NACA code '{code}'. Expected 4 digits (e.g. '0012').")

    m = int(digits[0]) / 100.0
    p = int(digits[1]) / 10.0
    t = int(digits[2:]) / 100.0

    beta = np.linspace(0.0, np.pi, num_points)
    xc = 0.5 * (1.0 - np.cos(beta))

    yt = (
        5.0
        * t
        * (
            0.2969 * np.sqrt(xc)
            - 0.1260 * xc
            - 0.3516 * xc**2
            + 0.2843 * xc**3
            - 0.1036 * xc**4  # Closed trailing edge
        )
    )

    if m == 0.0 or p == 0.0:
        yc = np.zeros_like(xc)
        dyc_dx = np.zeros_like(xc)
    else:
        yc = np.where(
            xc < p,
            (m / p**2) * (2.0 * p * xc - xc**2),
            (m / (1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * xc - xc**2),
        )
        dyc_dx = np.where(
            xc < p,
            (2.0 * m / p**2) * (p - xc),
            (2.0 * m / (1.0 - p) ** 2) * (p - xc),
        )

    theta = np.arctan(dyc_dx)
    xu = (xc - yt * np.sin(theta)) * chord
    yu = (yc + yt * np.cos(theta)) * chord
    xl = (xc + yt * np.sin(theta)) * chord
    yl = (yc - yt * np.cos(theta)) * chord

    x_full = np.concatenate([xu[::-1], xl[1:]])
    y_full = np.concatenate([yu[::-1], yl[1:]])
    return x_full, y_full, xu, yu


def point_in_airfoil_mask(
    px: np.ndarray,
    py: np.ndarray,
    airfoil_x: np.ndarray,
    airfoil_y: np.ndarray,
) -> np.ndarray:
    """Ray-casting point-in-polygon check to exclude interior airfoil points."""
    n = len(airfoil_x)
    inside = np.zeros(len(px), dtype=bool)
    j = n - 1
    for i in range(n):
        xi, yi = airfoil_x[i], airfoil_y[i]
        xj, yj = airfoil_x[j], airfoil_y[j]
        intersect = ((yi > py) != (yj > py)) & (
            px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi
        )
        inside ^= intersect
        j = i
    return inside


def sample_domain_and_boundaries(
    airfoil_code: str = "0012",
    n_collocation: int = 2000,
    n_wall: int = 240,
    n_farfield: int = 300,
    reynolds_range: Tuple[float, float] = (1e5, 3e6),
    alpha_range: Tuple[float, float] = (-4.0, 14.0),
    domain_bounds: Tuple[float, float, float, float] = (-1.0, 2.5, -1.2, 1.2),
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    Sample collocation, no-slip wall, and farfield boundary points for PINN training.
    """
    rng = np.random.default_rng(seed)
    x_min, x_max, y_min, y_max = domain_bounds
    ax, ay, _, _ = generate_naca4_airfoil(airfoil_code, num_points=max(80, n_wall // 2))

    # 1. Collocation points (mixture of global uniform + wake/boundary-layer focused)
    n_global = int(n_collocation * 0.6)
    n_local = n_collocation - n_global

    gx = rng.uniform(x_min, x_max, n_global * 2)
    gy = rng.uniform(y_min, y_max, n_global * 2)
    lx = rng.uniform(-0.2, 1.5, n_local * 2)
    ly = rng.uniform(-0.35, 0.35, n_local * 2)

    cx = np.concatenate([gx, lx])
    cy = np.concatenate([gy, ly])
    outside = ~point_in_airfoil_mask(cx, cy, ax, ay)
    cx = cx[outside][:n_collocation]
    cy = cy[outside][:n_collocation]

    re_col = 10 ** rng.uniform(np.log10(reynolds_range[0]), np.log10(reynolds_range[1]), len(cx))
    alpha_col = rng.uniform(alpha_range[0], alpha_range[1], len(cx))

    # 2. Wall boundary points (No-slip: u=0, v=0)
    idx = np.linspace(0, len(ax) - 1, n_wall, dtype=int)
    wx = ax[idx]
    wy = ay[idx]
    re_wall = 10 ** rng.uniform(np.log10(reynolds_range[0]), np.log10(reynolds_range[1]), n_wall)
    alpha_wall = rng.uniform(alpha_range[0], alpha_range[1], n_wall)

    # 3. Farfield / Inlet boundary points (u = cos(alpha), v = sin(alpha))
    n_edge = n_farfield // 3
    fx_in = np.full(n_edge, x_min)
    fy_in = rng.uniform(y_min, y_max, n_edge)
    fx_top = rng.uniform(x_min, x_max, n_edge)
    fy_top = np.full(n_edge, y_max)
    fx_bot = rng.uniform(x_min, x_max, n_farfield - 2 * n_edge)
    fy_bot = np.full(n_farfield - 2 * n_edge, y_min)

    fx = np.concatenate([fx_in, fx_top, fx_bot])
    fy = np.concatenate([fy_in, fy_top, fy_bot])
    re_ff = 10 ** rng.uniform(np.log10(reynolds_range[0]), np.log10(reynolds_range[1]), len(fx))
    alpha_ff = rng.uniform(alpha_range[0], alpha_range[1], len(fx))
    alpha_ff_rad = alpha_ff * (math.pi / 180.0)
    u_ff = np.cos(alpha_ff_rad)
    v_ff = np.sin(alpha_ff_rad)

    def _to_t(arr: np.ndarray) -> torch.Tensor:
        return torch.tensor(arr, dtype=torch.float32).unsqueeze(-1)

    return {
        "x_col": _to_t(cx),
        "y_col": _to_t(cy),
        "re_col": _to_t(re_col),
        "alpha_col": _to_t(alpha_col),
        "x_wall": _to_t(wx),
        "y_wall": _to_t(wy),
        "re_wall": _to_t(re_wall),
        "alpha_wall": _to_t(alpha_wall),
        "x_ff": _to_t(fx),
        "y_ff": _to_t(fy),
        "re_ff": _to_t(re_ff),
        "alpha_ff": _to_t(alpha_ff),
        "u_ff": _to_t(u_ff),
        "v_ff": _to_t(v_ff),
    }
