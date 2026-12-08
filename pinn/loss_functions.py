"""
Composite loss functions for AeroTwin PINN training:
L_total = lambda_data * L_data + lambda_physics * L_physics + lambda_boundary * L_boundary
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn

from pinn.navier_stokes import compute_navier_stokes_residuals
from pinn.pinn_model import normalize_pinn_inputs


@dataclass
class LossWeights:
    lambda_data: float = 1.0
    lambda_physics: float = 1.0
    lambda_boundary: float = 2.0


class PINNLossCalculator:
    """Computes data, PDE physics, and boundary condition losses."""

    def __init__(self, weights: LossWeights | None = None) -> None:
        self.weights = weights or LossWeights()
        self.mse = nn.MSELoss()

    def compute_losses(
        self,
        model: nn.Module,
        batch: Dict[str, torch.Tensor],
        data_batch: Dict[str, torch.Tensor] | None = None,
    ) -> Dict[str, torch.Tensor]:
        # 1. Physics loss on collocation points
        res = compute_navier_stokes_residuals(
            model=model,
            x=batch["x_col"],
            y=batch["y_col"],
            reynolds=batch["re_col"],
            alpha_deg=batch["alpha_col"],
        )
        loss_physics = (
            torch.mean(res["r_continuity"] ** 2)
            + torch.mean(res["r_momentum_x"] ** 2)
            + torch.mean(res["r_momentum_y"] ** 2)
        )

        # 2. Boundary condition loss (no-slip wall + freestream farfield)
        wall_in, _, _ = normalize_pinn_inputs(
            batch["x_wall"], batch["y_wall"], batch["re_wall"], batch["alpha_wall"]
        )
        wall_pred = model(wall_in)
        loss_wall = self.mse(wall_pred[:, 0:2], torch.zeros_like(wall_pred[:, 0:2]))

        ff_in, _, _ = normalize_pinn_inputs(
            batch["x_ff"], batch["y_ff"], batch["re_ff"], batch["alpha_ff"]
        )
        ff_pred = model(ff_in)
        loss_ff = self.mse(ff_pred[:, 0:1], batch["u_ff"]) + self.mse(
            ff_pred[:, 1:2], batch["v_ff"]
        )
        loss_boundary = loss_wall + loss_ff

        # 3. Supervised data loss (CFD / synthetic reference points)
        if data_batch is not None and len(data_batch["x"]) > 0:
            data_in, _, _ = normalize_pinn_inputs(
                data_batch["x"], data_batch["y"], data_batch["re"], data_batch["alpha"]
            )
            data_pred = model(data_in)
            loss_data = (
                self.mse(data_pred[:, 0:1], data_batch["u"])
                + self.mse(data_pred[:, 1:2], data_batch["v"])
                + self.mse(data_pred[:, 2:3], data_batch["p"])
            )
        else:
            loss_data = torch.tensor(0.0, device=batch["x_col"].device)

        total_loss = (
            self.weights.lambda_data * loss_data
            + self.weights.lambda_physics * loss_physics
            + self.weights.lambda_boundary * loss_boundary
        )

        return {
            "total_loss": total_loss,
            "data_loss": loss_data,
            "physics_loss": loss_physics,
            "boundary_loss": loss_boundary,
        }
