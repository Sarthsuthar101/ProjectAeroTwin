"""
Reproducible training pipeline for AeroTwinPINN and BaselineMLP.
Logs metrics to MLflow (when available) and saves checkpoints + training history.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.data_collection import generate_synthetic_cfd_dataset, load_or_create_dataset
from backend.preprocessing import preprocess_cfd_dataframe
from pinn.boundary_conditions import sample_domain_and_boundaries
from pinn.loss_functions import LossWeights, PINNLossCalculator
from pinn.pinn_model import AeroTwinPINN, BaselineMLP, normalize_pinn_inputs


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_models(
    epochs: int = 250,
    lr: float = 1e-3,
    lambda_data: float = 1.0,
    lambda_physics: float = 0.5,
    lambda_boundary: float = 2.0,
    airfoil_code: str = "0012",
    seed: int = 42,
    progress_callback: Optional[Callable[[int, int, Dict[str, float]], None]] = None,
) -> Dict[str, object]:
    """
    Train both AeroTwinPINN and BaselineMLP on the same train/validation split.
    Saves checkpoints to models/pinn_model.pth and models/baseline_model.pth.
    """
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models_dir = ROOT_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Load or create dataset (cap to 12,000 rows for fast CPU/GPU training)
    df_raw, data_source_label = load_or_create_dataset()
    if len(df_raw) > 12_000:
        df_raw = df_raw.sample(n=12_000, random_state=seed).reset_index(drop=True)
    splits = preprocess_cfd_dataframe(df_raw, test_size=0.2, seed=seed)

    def _to_tensor_dict(df) -> Dict[str, torch.Tensor]:
        return {
            "x": torch.tensor(df["x"].values, dtype=torch.float32, device=device).unsqueeze(-1),
            "y": torch.tensor(df["y"].values, dtype=torch.float32, device=device).unsqueeze(-1),
            "re": torch.tensor(df["reynolds"].values, dtype=torch.float32, device=device).unsqueeze(-1),
            "alpha": torch.tensor(df["alpha"].values, dtype=torch.float32, device=device).unsqueeze(-1),
            "u": torch.tensor(df["u"].values, dtype=torch.float32, device=device).unsqueeze(-1),
            "v": torch.tensor(df["v"].values, dtype=torch.float32, device=device).unsqueeze(-1),
            "p": torch.tensor(df["p"].values, dtype=torch.float32, device=device).unsqueeze(-1),
        }

    train_data = _to_tensor_dict(splits["train_df"])
    val_data = _to_tensor_dict(splits["val_df"])

    col_batch = sample_domain_and_boundaries(
        airfoil_code=airfoil_code,
        n_collocation=1200,
        n_wall=160,
        n_farfield=180,
        seed=seed,
    )
    col_batch = {k: v.to(device) for k, v in col_batch.items()}

    pinn = AeroTwinPINN().to(device)
    mlp = BaselineMLP().to(device)

    pinn_opt = Adam(pinn.parameters(), lr=lr)
    pinn_sched = CosineAnnealingLR(pinn_opt, T_max=max(epochs, 1))
    mlp_opt = Adam(mlp.parameters(), lr=lr)

    loss_calc = PINNLossCalculator(
        LossWeights(
            lambda_data=lambda_data,
            lambda_physics=lambda_physics,
            lambda_boundary=lambda_boundary,
        )
    )
    mse = torch.nn.MSELoss()

    history = {
        "epochs": [],
        "pinn_total_loss": [],
        "pinn_data_loss": [],
        "pinn_physics_loss": [],
        "pinn_boundary_loss": [],
        "pinn_val_loss": [],
        "mlp_train_loss": [],
        "mlp_val_loss": [],
        "data_source": data_source_label,
    }

    start_time = time.perf_counter()

    # Optional MLflow tracking
    mlflow_active = False
    try:
        import mlflow

        mlflow.set_tracking_uri(f"file:///{(ROOT_DIR / 'mlruns').as_posix()}")
        mlflow.set_experiment("ProjectAeroTwin")
        mlflow.start_run(run_name=f"PINN_NACA{airfoil_code}")
        mlflow.log_params(
            {
                "epochs": epochs,
                "lr": lr,
                "lambda_data": lambda_data,
                "lambda_physics": lambda_physics,
                "lambda_boundary": lambda_boundary,
                "airfoil_code": airfoil_code,
                "data_source": data_source_label,
            }
        )
        mlflow_active = True
    except Exception:
        mlflow_active = False

    n_col_total = col_batch["x_col"].shape[0]
    n_train_total = train_data["x"].shape[0]
    col_mb_size = min(256, n_col_total)
    data_mb_size = min(512, n_train_total)

    for epoch in range(1, epochs + 1):
        col_idx = torch.randperm(n_col_total, device=device)[:col_mb_size]
        data_idx = torch.randperm(n_train_total, device=device)[:data_mb_size]

        epoch_col_batch = {
            **col_batch,
            "x_col": col_batch["x_col"][col_idx],
            "y_col": col_batch["y_col"][col_idx],
            "re_col": col_batch["re_col"][col_idx],
            "alpha_col": col_batch["alpha_col"][col_idx],
        }
        epoch_train_batch = {k: v[data_idx] for k, v in train_data.items()}

        # --- Train PINN ---
        pinn.train()
        pinn_opt.zero_grad()
        losses = loss_calc.compute_losses(pinn, epoch_col_batch, epoch_train_batch)
        losses["total_loss"].backward()
        torch.nn.utils.clip_grad_norm_(pinn.parameters(), max_norm=1.0)
        pinn_opt.step()
        pinn_sched.step()

        # --- Train Baseline MLP ---
        mlp.train()
        mlp_opt.zero_grad()
        mlp_in, _, _ = normalize_pinn_inputs(
            epoch_train_batch["x"], epoch_train_batch["y"], epoch_train_batch["re"], epoch_train_batch["alpha"]
        )
        mlp_pred = mlp(mlp_in)
        mlp_loss = (
            mse(mlp_pred[:, 0:1], epoch_train_batch["u"])
            + mse(mlp_pred[:, 1:2], epoch_train_batch["v"])
            + mse(mlp_pred[:, 2:3], epoch_train_batch["p"])
        )
        mlp_loss.backward()
        mlp_opt.step()

        # --- Validation ---
        pinn.eval()
        mlp.eval()
        with torch.no_grad():
            val_in, _, _ = normalize_pinn_inputs(
                val_data["x"], val_data["y"], val_data["re"], val_data["alpha"]
            )
            pinn_val_pred = pinn(val_in)
            pinn_val_loss = (
                mse(pinn_val_pred[:, 0:1], val_data["u"])
                + mse(pinn_val_pred[:, 1:2], val_data["v"])
                + mse(pinn_val_pred[:, 2:3], val_data["p"])
            ).item()

            mlp_val_pred = mlp(val_in)
            mlp_val_loss = (
                mse(mlp_val_pred[:, 0:1], val_data["u"])
                + mse(mlp_val_pred[:, 1:2], val_data["v"])
                + mse(mlp_val_pred[:, 2:3], val_data["p"])
            ).item()

        history["epochs"].append(epoch)
        history["pinn_total_loss"].append(float(losses["total_loss"].item()))
        history["pinn_data_loss"].append(float(losses["data_loss"].item()))
        history["pinn_physics_loss"].append(float(losses["physics_loss"].item()))
        history["pinn_boundary_loss"].append(float(losses["boundary_loss"].item()))
        history["pinn_val_loss"].append(float(pinn_val_loss))
        history["mlp_train_loss"].append(float(mlp_loss.item()))
        history["mlp_val_loss"].append(float(mlp_val_loss))

        if mlflow_active and (epoch % 25 == 0 or epoch == epochs):
            try:
                import mlflow

                mlflow.log_metrics(
                    {
                        "pinn_total_loss": history["pinn_total_loss"][-1],
                        "pinn_physics_loss": history["pinn_physics_loss"][-1],
                        "pinn_val_loss": pinn_val_loss,
                        "mlp_val_loss": mlp_val_loss,
                    },
                    step=epoch,
                )
            except Exception:
                pass

        if progress_callback is not None:
            progress_callback(
                epoch,
                epochs,
                {
                    "pinn_total_loss": history["pinn_total_loss"][-1],
                    "pinn_physics_loss": history["pinn_physics_loss"][-1],
                    "pinn_val_loss": pinn_val_loss,
                    "mlp_val_loss": mlp_val_loss,
                },
            )

    elapsed_sec = time.perf_counter() - start_time
    history["training_time_sec"] = round(elapsed_sec, 2)

    if mlflow_active:
        try:
            import mlflow

            mlflow.end_run()
        except Exception:
            pass

    # Save checkpoints
    torch.save(
        {
            "model_state_dict": pinn.state_dict(),
            "config": pinn.get_config(),
            "epochs": epochs,
            "data_source": data_source_label,
        },
        models_dir / "pinn_model.pth",
    )
    torch.save(
        {
            "model_state_dict": mlp.state_dict(),
            "epochs": epochs,
            "data_source": data_source_label,
        },
        models_dir / "baseline_model.pth",
    )

    with open(models_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ProjectAeroTwin PINN & Baseline MLP")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--airfoil", type=str, default="0012")
    args = parser.parse_args()

    print(f"Starting ProjectAeroTwin training for {args.epochs} epochs on NACA {args.airfoil}...")
    hist = train_models(epochs=args.epochs, lr=args.lr, airfoil_code=args.airfoil)
    print(
        f"Training complete in {hist['training_time_sec']}s | "
        f"Final PINN Val Loss: {hist['pinn_val_loss'][-1]:.6f} | "
        f"Final Physics Loss: {hist['pinn_physics_loss'][-1]:.6f}"
    )
