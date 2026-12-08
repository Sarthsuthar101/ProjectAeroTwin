"""
OpenFOAM CFD result parser for ProjectAeroTwin.
Reads OpenFOAM ASCII field files (U, p) or exported CSV/VTK-extracted tables.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def parse_openfoam_internal_field(file_path: Path) -> Optional[np.ndarray]:
    """
    Parse OpenFOAM ASCII internalField (scalar or vector) from a case time directory.
    Returns None if file is missing or not in standard OpenFOAM ASCII format.
    """
    if not file_path.exists():
        return None

    text = file_path.read_text(encoding="utf-8", errors="ignore")
    # Match vector list: internalField nonuniform List<vector> N ( (x y z) ... )
    vec_match = re.search(
        r"internalField\s+nonuniform\s+List<vector>\s+\d+\s*\((.*?)\)\s*;",
        text,
        re.DOTALL,
    )
    if vec_match:
        tuples = re.findall(r"\(\s*([-\deE.+]+)\s+([-\deE.+]+)\s+([-\deE.+]+)\s*\)", vec_match.group(1))
        return np.array([[float(a), float(b), float(c)] for a, b, c in tuples], dtype=np.float32)

    # Match scalar list: internalField nonuniform List<scalar> N ( v1 v2 ... )
    sca_match = re.search(
        r"internalField\s+nonuniform\s+List<scalar>\s+\d+\s*\((.*?)\)\s*;",
        text,
        re.DOTALL,
    )
    if sca_match:
        vals = [float(v) for v in sca_match.group(1).split()]
        return np.array(vals, dtype=np.float32)

    return None


def load_openfoam_csv(csv_path: Path) -> pd.DataFrame:
    """Load OpenFOAM ParaView-exported CSV with standardized column mapping."""
    df = pd.read_csv(csv_path)
    rename_map = {
        "Points:0": "x",
        "Points:1": "y",
        "U:0": "u",
        "U:1": "v",
        "p": "p",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    required = {"x", "y", "u", "v", "p"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"OpenFOAM CSV missing required columns: {missing}")
    return df
