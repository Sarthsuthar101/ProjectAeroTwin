"""
Interactive 3D Airfoil Surface & Pressure Distribution Visualization using Plotly.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import plotly.graph_objects as go

from pinn.boundary_conditions import generate_naca4_airfoil


def plot_3d_airfoil_surface(
    sim_result: Dict[str, object],
    span: float = 1.5,
    n_span: int = 24,
    height: int = 420,
) -> go.Figure:
    """
    Extrude 2D airfoil into a 3D finite wing section and map surface Cp onto it.
    """
    code = sim_result["airfoil_code"]
    ax, ay, _, _ = generate_naca4_airfoil(code, num_points=80)
    surf = sim_result["surface_cp"]

    # Map Cp along closed airfoil loop (upper from TE->LE, lower from LE->TE)
    n_half = len(ax) // 2 + 1
    cp_up_rev = np.interp(ax[:n_half], surf["xc"], surf["cp_upper_pinn"])
    cp_lo = np.interp(ax[n_half:], surf["xc"], surf["cp_lower_ref"])
    cp_loop = np.concatenate([cp_up_rev, cp_lo])

    z_span = np.linspace(-span / 2.0, span / 2.0, n_span)
    X = np.tile(ax, (n_span, 1))
    Y = np.tile(ay, (n_span, 1))
    Z = np.tile(z_span[:, None], (1, len(ax)))

    # Subtle 3D wingtip pressure roll-off
    tip_factor = 1.0 - 0.15 * (np.abs(Z) / (span / 2.0)) ** 2
    CP = np.tile(cp_loop, (n_span, 1)) * tip_factor

    fig = go.Figure(
        data=[
            go.Surface(
                x=X,
                y=Z,
                z=Y,
                surfacecolor=CP,
                colorscale="Viridis",
                colorbar=dict(
                    title=dict(text="Surface Cp", font=dict(color="#F1F5F9")),
                    tickfont=dict(color="#C4B5FD"),
                ),
                hovertemplate="Chord x/c: %{x:.2f}<br>Span z: %{y:.2f}<br>Thickness y/c: %{z:.3f}<br>Cp: %{surfacecolor:.3f}<extra></extra>",
            )
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(9, 9, 11, 0.0)",
        scene=dict(
            xaxis=dict(title="Chord (x/c)", backgroundcolor="rgba(20,19,22,0.85)"),
            yaxis=dict(title="Span (z)", backgroundcolor="rgba(20,19,22,0.85)"),
            zaxis=dict(title="Thickness (y/c)", backgroundcolor="rgba(20,19,22,0.85)"),
            aspectmode="data",
            camera=dict(eye=dict(x=1.45, y=-1.55, z=0.85)),
        ),
        margin=dict(l=10, r=10, t=20, b=10),
        height=height,
    )
    return fig
