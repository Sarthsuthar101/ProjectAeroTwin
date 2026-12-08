"""
Physics-Informed Neural Network (PINN) and Baseline MLP architectures
for 2D steady incompressible aerodynamic flow prediction.

Inputs:  (x, y, Re_scaled, alpha_rad)
Outputs: (u, v, p)
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


class FourierFeatureEncoding(nn.Module):
    """Random Fourier feature mapping to mitigate spectral bias in PINNs."""

    def __init__(self, in_features: int, mapping_size: int = 32, scale: float = 2.0) -> None:
        super().__init__()
        b_matrix = torch.randn(in_features, mapping_size) * scale
        self.register_buffer("B", b_matrix)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = 2.0 * math.pi * (x @ self.B)
        return torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)


class ResidualBlock(nn.Module):
    """Two-layer residual MLP block with SiLU activation for smooth high-order derivatives."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.fc1(x))
        out = self.fc2(out)
        return self.act(x + out)


class AeroTwinPINN(nn.Module):
    """
    Physics-Informed Neural Network for 2D steady Navier-Stokes flow around airfoils.
    Inputs: [x, y, log10(Re)/7.0, alpha_rad] -> Outputs: [u, v, p]
    """

    def __init__(
        self,
        in_dim: int = 4,
        out_dim: int = 3,
        hidden_width: int = 128,
        num_res_blocks: int = 4,
        fourier_size: int = 32,
        fourier_scale: float = 1.5,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_width = hidden_width
        self.num_res_blocks = num_res_blocks
        self.fourier_size = fourier_size

        self.fourier = FourierFeatureEncoding(in_dim, mapping_size=fourier_size, scale=fourier_scale)
        encoded_dim = in_dim + 2 * fourier_size

        self.input_layer = nn.Sequential(
            nn.Linear(encoded_dim, hidden_width),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([ResidualBlock(hidden_width) for _ in range(num_res_blocks)])
        self.output_layer = nn.Linear(hidden_width, out_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Forward pass returning (u, v, p)."""
        features = torch.cat([inputs, self.fourier(inputs)], dim=-1)
        h = self.input_layer(features)
        for block in self.blocks:
            h = block(h)
        return self.output_layer(h)

    def get_config(self) -> dict:
        return {
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "hidden_width": self.hidden_width,
            "num_res_blocks": self.num_res_blocks,
            "fourier_size": self.fourier_size,
        }


class BaselineMLP(nn.Module):
    """
    Purely data-driven Multi-Layer Perceptron baseline for benchmarking against AeroTwinPINN.
    """

    def __init__(self, in_dim: int = 4, out_dim: int = 3, hidden_width: int = 128, depth: int = 5) -> None:
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_width), nn.ReLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden_width, hidden_width), nn.ReLU()])
        layers.append(nn.Linear(hidden_width, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


def normalize_pinn_inputs(
    x: torch.Tensor,
    y: torch.Tensor,
    reynolds: torch.Tensor,
    alpha_deg: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Prepare normalized input tensor [x, y, re_norm, alpha_rad] while preserving
    gradients with respect to spatial coordinates (x, y).
    """
    re_norm = torch.log10(torch.clamp(reynolds, min=1e3)) / 7.0
    alpha_rad = alpha_deg * (math.pi / 180.0)
    inputs = torch.cat([x, y, re_norm, alpha_rad], dim=-1)
    return inputs, x, y
