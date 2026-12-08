"""
Inference utilities for AeroTwinPINN and BaselineMLP.
Loads saved checkpoints and evaluates flow fields + physics residuals.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from pinn.navier_stokes import evaluate_residual_magnitude
from pinn.pinn_model import AeroTwinPINN, BaselineMLP, normalize_pinn_inputs

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"


def load_pinn_model(checkpoint_path: Optional[Path] = None) -> Tuple[AeroTwinPINN, bool]:
    """Load trained AeroTwinPINN checkpoint if present; otherwise return initialized model."""
    path = checkpoint_path or (MODELS_DIR / "pinn_model.pth")
    if path.exists():
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        model = AeroTwinPINN(**cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return model, True
    model = AeroTwinPINN()
    model.eval()
    return model, False


def load_baseline_model(checkpoint_path: Optional[Path] = None) -> Tuple[BaselineMLP, bool]:
    """Load trained BaselineMLP checkpoint if present."""
    path = checkpoint_path or (MODELS_DIR / "baseline_model.pth")
    model = BaselineMLP()
    if path.exists():
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return model, True
    model.eval()
    return model, False


def load_training_history() -> Optional[Dict]:
    """Load saved training_history.json if available."""
    hist_path = MODELS_DIR / "training_history.json"
    if hist_path.exists():
        with open(hist_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def predict_flow_field(
    model: torch.nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    reynolds: float,
    alpha_deg: float,
    compute_residual: bool = True,
) -> Dict[str, object]:
    """
    Run batched model inference on spatial points (x, y).
    Returns u, v, p arrays, inference_time_ms, and optional physics residual.
    """
    t0 = time.perf_counter()
    x_t = torch.tensor(x.reshape(-1, 1), dtype=torch.float32)
    y_t = torch.tensor(y.reshape(-1, 1), dtype=torch.float32)
    re_t = torch.full_like(x_t, float(reynolds))
    alpha_t = torch.full_like(x_t, float(alpha_deg))

    with torch.no_grad():
        inputs, _, _ = normalize_pinn_inputs(x_t, y_t, re_t, alpha_t)
        preds = model(inputs).cpu().numpy()

    inference_ms = (time.perf_counter() - t0) * 1000.0

    residual_val = 0.0
    residual_breakdown = {}
    if compute_residual:
        sample_n = min(len(x_t), 400)
        residual_val, residual_breakdown = evaluate_residual_magnitude(
            model, x_t[:sample_n], y_t[:sample_n], re_t[:sample_n], alpha_t[:sample_n]
        )

    return {
        "u": preds[:, 0].reshape(x.shape),
        "v": preds[:, 1].reshape(x.shape),
        "p": preds[:, 2].reshape(x.shape),
        "inference_time_ms": inference_ms,
        "physics_residual": residual_val,
        "residual_breakdown": residual_breakdown,
    }
