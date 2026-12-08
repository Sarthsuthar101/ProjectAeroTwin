"""
Unit tests for CFD data collection, validation, preprocessing, and aerodynamics.
"""

import numpy as np
import pandas as pd

from backend.aerodynamic_calculations import compute_aerodynamic_forces, compute_surface_cp_distribution, integrate_cl_cd_from_cp
from backend.data_collection import generate_potential_viscous_flow
from backend.preprocessing import preprocess_cfd_dataframe, validate_cfd_dataframe


def test_synthetic_flow_shapes() -> None:
    x = np.linspace(-0.5, 1.5, 25)
    y = np.linspace(-0.5, 0.5, 25)
    u, v, p = generate_potential_viscous_flow(x, y, alpha_deg=5.0, reynolds=1e6)
    assert u.shape == (25,)
    assert v.shape == (25,)
    assert p.shape == (25,)
    assert np.isfinite(u).all()


def test_preprocessing_pipeline() -> None:
    df = pd.DataFrame(
        {
            "x": np.linspace(-0.5, 1.5, 40),
            "y": np.linspace(-0.4, 0.4, 40),
            "reynolds": np.full(40, 1e6),
            "alpha": np.full(40, 4.0),
            "u": np.ones(40),
            "v": np.zeros(40),
            "p": np.zeros(40),
        }
    )
    ok, _ = validate_cfd_dataframe(df)
    assert ok
    out = preprocess_cfd_dataframe(df, test_size=0.2, save_processed=False)
    assert len(out["train_df"]) == 32
    assert len(out["val_df"]) == 8


def test_aerodynamic_integration() -> None:
    surf = compute_surface_cp_distribution("0012", alpha_deg=6.0, reynolds=1e6)
    cl, cd = integrate_cl_cd_from_cp(surf["xc"], surf["cp_upper"], surf["cp_lower"], 6.0, 1e6)
    forces = compute_aerodynamic_forces(cl, cd, rho=1.225, v_inf=35.0)
    assert cl > 0.0
    assert cd > 0.0
    assert forces["lift_force_n"] > 0.0
