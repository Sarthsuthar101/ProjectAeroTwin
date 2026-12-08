"""
Unit tests for AeroTwinPINN, Navier-Stokes autograd residuals, and boundary conditions.
"""

import torch

from pinn.boundary_conditions import generate_naca4_airfoil, sample_domain_and_boundaries
from pinn.loss_functions import PINNLossCalculator
from pinn.navier_stokes import compute_navier_stokes_residuals
from pinn.pinn_model import AeroTwinPINN, BaselineMLP


def test_pinn_forward_shape() -> None:
    model = AeroTwinPINN()
    x = torch.randn(16, 4)
    out = model(x)
    assert out.shape == (16, 3)


def test_baseline_mlp_forward_shape() -> None:
    mlp = BaselineMLP()
    x = torch.randn(10, 4)
    out = mlp(x)
    assert out.shape == (10, 3)


def test_navier_stokes_residuals_autograd() -> None:
    model = AeroTwinPINN()
    x = torch.linspace(-0.5, 1.5, 12).unsqueeze(-1).requires_grad_(True)
    y = torch.linspace(-0.4, 0.4, 12).unsqueeze(-1).requires_grad_(True)
    re = torch.full_like(x, 1e6)
    alpha = torch.full_like(x, 4.0)

    res = compute_navier_stokes_residuals(model, x, y, re, alpha)
    assert res["r_continuity"].shape == (12, 1)
    assert res["r_momentum_x"].shape == (12, 1)
    assert res["r_momentum_y"].shape == (12, 1)
    assert torch.isfinite(res["r_continuity"]).all()


def test_naca4_airfoil_generation() -> None:
    ax, ay, xu, yu = generate_naca4_airfoil("0012", num_points=80)
    assert len(ax) == 159
    assert len(ay) == 159
    assert len(xu) == 80


def test_loss_calculator() -> None:
    model = AeroTwinPINN()
    batch = sample_domain_and_boundaries("0012", n_collocation=50, n_wall=20, n_farfield=30)
    calc = PINNLossCalculator()
    losses = calc.compute_losses(model, batch)
    assert losses["total_loss"].item() > 0.0
    assert torch.isfinite(losses["total_loss"])
