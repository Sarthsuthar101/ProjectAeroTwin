"""
Benchmarking utilities comparing AeroTwinPINN, BaselineMLP, and CFD/Reference data.
"""

from __future__ import annotations

import time
from typing import Dict

import numpy as np
import pandas as pd
import torch

from backend.data_collection import load_or_create_dataset
from backend.preprocessing import clean_cfd_dataframe, preprocess_cfd_dataframe
from evaluation.metrics import compute_regression_metrics
from pinn.boundary_conditions import sample_domain_and_boundaries
from pinn.inference import load_baseline_model, load_pinn_model
from pinn.navier_stokes import evaluate_residual_magnitude
from pinn.pinn_model import normalize_pinn_inputs


def run_benchmark_suite(airfoil_code: str = "0012") -> Dict[str, object]:
    """
    Evaluate AeroTwinPINN and BaselineMLP on the validation split and boundary conditions.
    Clearly labels whether reference data is real CFD or synthetic demonstration data.
    """
    df_raw, data_source = load_or_create_dataset(airfoil_code=airfoil_code)
    if "reynolds" not in df_raw.columns:
        df_raw["reynolds"] = 1e6
    if "alpha" not in df_raw.columns:
        df_raw["alpha"] = 0.0
    if len(df_raw) > 100_000:
        df_raw = df_raw.sample(n=100_000, random_state=42).reset_index(drop=True)
    df_raw = clean_cfd_dataframe(df_raw)
    splits = preprocess_cfd_dataframe(df_raw, save_processed=False)
    val_df = splits["val_df"]

    pinn, pinn_trained = load_pinn_model()
    mlp, mlp_trained = load_baseline_model()

    x_t = torch.tensor(val_df["x"].values, dtype=torch.float32).unsqueeze(-1)
    y_t = torch.tensor(val_df["y"].values, dtype=torch.float32).unsqueeze(-1)
    re_t = torch.tensor(val_df["reynolds"].values, dtype=torch.float32).unsqueeze(-1)
    alpha_t = torch.tensor(val_df["alpha"].values, dtype=torch.float32).unsqueeze(-1)
    y_true = val_df[["u", "v", "p"]].values

    # 1. PINN inference
    t0 = time.perf_counter()
    with torch.no_grad():
        inp, _, _ = normalize_pinn_inputs(x_t, y_t, re_t, alpha_t)
        pinn_pred = pinn(inp).numpy()
    pinn_time_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Baseline MLP inference
    t0 = time.perf_counter()
    with torch.no_grad():
        mlp_pred = mlp(inp).numpy()
    mlp_time_ms = (time.perf_counter() - t0) * 1000.0

    pinn_metrics = compute_regression_metrics(y_true, pinn_pred)
    mlp_metrics = compute_regression_metrics(y_true, mlp_pred)

    # 3. Physics residual & Boundary Condition error
    sample_n = min(len(x_t), 300)
    pinn_res, _ = evaluate_residual_magnitude(
        pinn, x_t[:sample_n], y_t[:sample_n], re_t[:sample_n], alpha_t[:sample_n]
    )

    bc_batch = sample_domain_and_boundaries(airfoil_code=airfoil_code, n_wall=120, n_collocation=200)
    with torch.no_grad():
        wall_in, _, _ = normalize_pinn_inputs(
            bc_batch["x_wall"], bc_batch["y_wall"], bc_batch["re_wall"], bc_batch["alpha_wall"]
        )
        pinn_bc_err = float(torch.mean(pinn(wall_in)[:, 0:2] ** 2).item())
        mlp_bc_err = float(torch.mean(mlp(wall_in)[:, 0:2] ** 2).item())

    summary_df = pd.DataFrame(
        [
            {
                "Model": "AeroTwin PINN",
                "Trained": pinn_trained,
                "MAE": pinn_metrics["mae"],
                "MSE": pinn_metrics["mse"],
                "RMSE": pinn_metrics["rmse"],
                "R2_Score": pinn_metrics["r2"],
                "Physics_Residual": pinn_res,
                "BC_Error_MSE": pinn_bc_err,
                "Inference_ms": round(pinn_time_ms, 2),
            },
            {
                "Model": "Baseline MLP",
                "Trained": mlp_trained,
                "MAE": mlp_metrics["mae"],
                "MSE": mlp_metrics["mse"],
                "RMSE": mlp_metrics["rmse"],
                "R2_Score": mlp_metrics["r2"],
                "Physics_Residual": np.nan,  # ReLU MLP lacks smooth 2nd derivatives
                "BC_Error_MSE": mlp_bc_err,
                "Inference_ms": round(mlp_time_ms, 2),
            },
        ]
    )

    return {
        "summary_df": summary_df,
        "data_source": data_source,
        "val_samples": len(val_df),
        "pinn_trained": pinn_trained,
        "mlp_trained": mlp_trained,
    }
