"""
Interactive Plotly flow-field visualizations (velocity contours, streamlines,
velocity components, and flow separation markers) in dark aerospace theme.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import plotly.figure_factory as ff
import plotly.graph_objects as go


def plot_airfoil_flow_streamlines(
    sim_result: Dict[str, object],
    field_mode: str = "Velocity Magnitude",
    show_streamlines: bool = True,
    show_separation: bool = True,
    height: int = 440,
) -> go.Figure:
    """
    Plot 2D velocity field around the airfoil with streamlines and color bar.
    """
    xx = sim_result["xx"]
    yy = sim_result["yy"]
    x_1d = xx[0, :]
    y_1d = yy[:, 0]

    if field_mode == "Horizontal Velocity (u)":
        z_data = sim_result["u_pinn"]
        cb_title = "u / U∞"
    elif field_mode == "Vertical Velocity (v)":
        z_data = sim_result["v_pinn"]
        cb_title = "v / U∞"
    else:
        z_data = sim_result["speed_pinn"]
        cb_title = "|V| (m/s)"

    fig = go.Figure()

    fig.add_trace(
        go.Contour(
            x=x_1d,
            y=y_1d,
            z=z_data,
            colorscale="Plasma",
            contours=dict(coloring="heatmap", showlines=False),
            colorbar=dict(
                title=dict(text=cb_title, font=dict(color="#F1F5F9")),
                tickfont=dict(color="#C4B5FD"),
            ),
            name=field_mode,
            hovertemplate="x/c: %{x:.2f}<br>y/c: %{y:.2f}<br>Val: %{z:.3f}<extra></extra>",
        )
    )

    if show_streamlines:
        u_clean = np.nan_to_num(sim_result["u_pinn"], nan=0.0)
        v_clean = np.nan_to_num(sim_result["v_pinn"], nan=0.0)
        try:
            quiv = ff.create_streamline(
                x_1d,
                y_1d,
                u_clean,
                v_clean,
                density=1.4,
                arrow_scale=0.04,
                line=dict(color="rgba(224, 242, 254, 0.55)", width=1.1),
            )
            for trace in quiv.data:
                trace.showlegend = False
                trace.hoverinfo = "skip"
                fig.add_trace(trace)
        except Exception:
            pass

    if show_separation and sim_result["separation"]["separation_detected"]:
        fig.add_trace(
            go.Scatter(
                x=sim_result["separation"]["rev_x"],
                y=sim_result["separation"]["rev_y"],
                mode="markers",
                marker=dict(color="#FF4B4B", size=4, symbol="x"),
                name="Flow Separation Zone",
            )
        )

    # Airfoil silhouette
    fig.add_trace(
        go.Scatter(
            x=sim_result["airfoil_x"],
            y=sim_result["airfoil_y"],
            fill="toself",
            fillcolor="#07080F",
            line=dict(color="#00F5D4", width=2.4),
            name=f"NACA {sim_result['airfoil_code']}",
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(9, 9, 11, 0.0)",
        plot_bgcolor="rgba(20, 19, 22, 0.88)",
        xaxis=dict(title="Normalized Chord (x/c)", range=[-0.6, 1.9], showgrid=False),
        yaxis=dict(
            title="Vertical Coordinate (y/c)",
            range=[-0.8, 0.8],
            scaleanchor="x",
            scaleratio=1,
            showgrid=False,
        ),
        margin=dict(l=50, r=20, t=25, b=45),
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig
