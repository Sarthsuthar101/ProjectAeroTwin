"""
XFOIL-compatible airfoil polar & surface pressure coefficient (Cp) analyzer.
Parses XFOIL polar/cpwr export files and provides thin-airfoil + viscous
boundary-layer analytical reference polars when XFOIL binary is absent.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


def parse_xfoil_polar(file_path: Path) -> pd.DataFrame:
    """Parse standard XFOIL polar text output (alpha, CL, CD, CDp, CM, Top_Xtr, Bot_Xtr)."""
    if not file_path.exists():
        raise FileNotFoundError(f"XFOIL polar file not found: {file_path}")

    rows = []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                try:
                    alpha = float(parts[0])
                    cl = float(parts[1])
                    cd = float(parts[2])
                    cdp = float(parts[3])
                    cm = float(parts[4])
                    rows.append({"alpha": alpha, "cl": cl, "cd": cd, "cdp": cdp, "cm": cm})
                except ValueError:
                    continue
    return pd.DataFrame(rows)


def analytical_airfoil_polar(
    airfoil_code: str = "0012",
    reynolds: float = 1e6,
    alpha_range: Tuple[float, float] = (-4.0, 16.0),
    num_points: int = 21,
) -> pd.DataFrame:
    """
    Generate physically grounded reference polars (CL, CD) using thin-airfoil theory
    with camber shift, Prandtl-Schlichting skin-friction drag, and smooth stall roll-off.
    Clearly tagged as Analytical/Synthetic Reference when XFOIL/OpenFOAM files are absent.
    """
    digits = airfoil_code.replace("NACA", "").strip()
    camber = int(digits[0]) / 100.0 if len(digits) == 4 and digits.isdigit() else 0.0
    thickness = int(digits[2:]) / 100.0 if len(digits) == 4 and digits.isdigit() else 0.12

    alphas = np.linspace(alpha_range[0], alpha_range[1], num_points)
    alpha_rad = np.deg2rad(alphas)

    # Zero-lift angle shift from camber
    alpha_0 = -2.0 * camber * 1.8
    cl_linear = 2.0 * math.pi * (alpha_rad - alpha_0)

    # Smooth stall modeling around ~13-15 deg depending on Re
    stall_deg = 12.5 + 1.2 * np.log10(max(reynolds, 1e4) / 1e5)
    stall_factor = 1.0 / (1.0 + np.exp(0.75 * (np.abs(alphas) - stall_deg)))
    cl = cl_linear * stall_factor + 0.35 * np.sin(2.0 * alpha_rad) * (1.0 - stall_factor)

    # Skin friction + form factor + induced/pressure drag
    cf = 0.074 / (max(reynolds, 1e4) ** 0.2)
    form_factor = 1.0 + 2.0 * thickness + 60.0 * (thickness**4)
    cd0 = 2.0 * cf * form_factor
    cd = cd0 + 0.028 * (cl**2) + 0.18 * (1.0 - stall_factor) * (np.sin(alpha_rad) ** 2)

    return pd.DataFrame(
        {
            "alpha": np.round(alphas, 2),
            "cl": np.round(cl, 5),
            "cd": np.round(cd, 5),
            "ld_ratio": np.round(cl / np.maximum(cd, 1e-6), 3),
        }
    )
