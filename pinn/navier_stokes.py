"""
2D Steady Incompressible Navier-Stokes PDE Residuals via PyTorch Autograd.

Governing Equations (non-dimensionalized by chord c and freestream U_inf):
1. Continuity:      du/dx + dv/dy = 0
2. X-Momentum:      u*(du/dx) + v*(du/dy) + dp/dx - (1/Re)*(d2u/dx2 + d2u/dy2) = 0
3. Y-Momentum:      u*(dv/dx) + v*(dv/dy) + dp/dy - (1/Re)*(d2v/dx2 + d2v/dy2) = 0
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch


def _grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Compute first-order partial derivative d(outputs)/d(inputs) retaining graph."""
    return torch.autograd.grad(
        outputs=outputs,
        inputs=inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
    )[0]


def compute_navier_stokes_residuals(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    reynolds: torch.Tensor,
    alpha_deg: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    Evaluate 2D steady incompressible Navier-Stokes residuals at collocation points.

    Args:
        model: PyTorch PINN model taking [x, y, log10(Re)/7, alpha_rad] -> [u, v, p].
        x: Spatial x-coordinates (N, 1), requires_grad=True.
        y: Spatial y-coordinates (N, 1), requires_grad=True.
        reynolds: Reynolds number tensor (N, 1).
        alpha_deg: Angle of attack in degrees (N, 1).

    Returns:
        Dictionary containing u, v, p, and PDE residuals r_cont, r_mom_x, r_mom_y.
    """
    if not x.requires_grad:
        x = x.clone().detach().requires_grad_(True)
    if not y.requires_grad:
        y = y.clone().detach().requires_grad_(True)

    re_norm = torch.log10(torch.clamp(reynolds, min=1e3)) / 7.0
    alpha_rad = alpha_deg * (torch.pi / 180.0)
    inputs = torch.cat([x, y, re_norm, alpha_rad], dim=-1)

    preds = model(inputs)
    u = preds[:, 0:1]
    v = preds[:, 1:2]
    p = preds[:, 2:3]

    # First-order spatial derivatives
    u_x = _grad(u, x)
    u_y = _grad(u, y)
    v_x = _grad(v, x)
    v_y = _grad(v, y)
    p_x = _grad(p, x)
    p_y = _grad(p, y)

    # Second-order spatial derivatives
    u_xx = _grad(u_x, x)
    u_yy = _grad(u_y, y)
    v_xx = _grad(v_x, x)
    v_yy = _grad(v_y, y)

    inv_re = 1.0 / torch.clamp(reynolds, min=1.0)

    r_continuity = u_x + v_y
    r_momentum_x = u * u_x + v * u_y + p_x - inv_re * (u_xx + u_yy)
    r_momentum_y = u * v_x + v * v_y + p_y - inv_re * (v_xx + v_yy)

    return {
        "u": u,
        "v": v,
        "p": p,
        "r_continuity": r_continuity,
        "r_momentum_x": r_momentum_x,
        "r_momentum_y": r_momentum_y,
    }


def evaluate_residual_magnitude(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    reynolds: torch.Tensor,
    alpha_deg: torch.Tensor,
) -> Tuple[float, Dict[str, float]]:
    """Compute scalar mean-squared residual and component breakdown for diagnostics."""
    x_req = x.clone().detach().requires_grad_(True)
    y_req = y.clone().detach().requires_grad_(True)

    res = compute_navier_stokes_residuals(model, x_req, y_req, reynolds, alpha_deg)
    cont_mse = torch.mean(res["r_continuity"] ** 2).item()
    momx_mse = torch.mean(res["r_momentum_x"] ** 2).item()
    momy_mse = torch.mean(res["r_momentum_y"] ** 2).item()
    total_res = float((cont_mse + momx_mse + momy_mse) / 3.0)

    return total_res, {
        "continuity_mse": cont_mse,
        "momentum_x_mse": momx_mse,
        "momentum_y_mse": momy_mse,
        "mean_physics_residual": total_res,
    }
