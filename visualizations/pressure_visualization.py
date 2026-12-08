"""
Interactive Plotly pressure coefficient (Cp) and 2D pressure contour visualizations.
"""

from __future__ import annotations

from typing import Dict

import plotly.graph_objects as go


def plot_cp_distribution(sim_result: Dict[str, object], height: int = 330) -> go.Figure:
    """Plot surface Cp vs normalized chord x/c comparing PINN and CFD reference."""
    surf = sim_result["surface_cp"]
    xc = surf["xc"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xc,
            y=surf["cp_upper_pinn"],
            mode="lines",
            name="PINN Upper Surface",
            line=dict(color="#00F5D4", width=2.6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xc,
            y=surf["cp_upper_ref"],
            mode="lines",
            name="CFD Ref Upper",
            line=dict(color="#C77DFF", width=1.8, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xc,
            y=surf["cp_lower_ref"],
            mode="lines",
            name="CFD Ref Lower",
            line=dict(color="#FFB703", width=2.0),
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(9, 9, 11, 0.0)",
        plot_bgcolor="rgba(20, 19, 22, 0.78)",
        xaxis_title="Normalized Chord (x/c)",
        yaxis_title="Pressure Coefficient (Cp)",
        yaxis=dict(autorange="reversed"),  # Standard aerospace convention: suction (-Cp) up
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=50, r=20, t=35, b=40),
        height=height,
    )
    return fig


def plot_pressure_contour(sim_result: Dict[str, object], height: int = 340) -> go.Figure:
    """Plot 2D static pressure coefficient contour around the airfoil."""
    xx = sim_result["xx"]
    yy = sim_result["yy"]

    fig = go.Figure()
    fig.add_trace(
        go.Contour(
            x=xx[0, :],
            y=yy[:, 0],
            z=sim_result["cp_field_pinn"],
            colorscale="RdBu_r",
            contours=dict(coloring="heatmap", showlines=True, labelfont=dict(size=9, color="#E2E8F0")),
            colorbar=dict(
                title=dict(text="Cp", font=dict(color="#E2E8F0")),
                tickfont=dict(color="#94A3B8"),
            ),
            name="Pressure Contour",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sim_result["airfoil_x"],
            y=sim_result["airfoil_y"],
            fill="toself",
            fillcolor="#07080F",
            line=dict(color="#00F5D4", width=2.2),
            name=f"NACA {sim_result['airfoil_code']}",
            showlegend=False,
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(9, 9, 11, 0.0)",
        plot_bgcolor="rgba(20, 19, 22, 0.85)",
        xaxis=dict(title="x/c", range=[-0.5, 1.7], showgrid=False),
        yaxis=dict(title="y/c", range=[-0.7, 0.7], scaleanchor="x", scaleratio=1, showgrid=False),
        margin=dict(l=45, r=20, t=25, b=40),
        height=height,
    )
    return fig


def plot_cl_cd_vs_alpha(sim_result: Dict[str, object], height: int = 330) -> go.Figure:
    """Plot Lift Coefficient (CL) and Drag Coefficient (CD) vs Angle of Attack."""
    polar = sim_result["polar_df"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=polar["alpha"],
            y=polar["cl"],
            mode="lines+markers",
            name="Lift Coefficient (CL)",
            line=dict(color="#00F5D4", width=2.5),
            marker=dict(size=5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=polar["alpha"],
            y=polar["cd"],
            mode="lines+markers",
            name="Drag Coefficient (CD)",
            line=dict(color="#FFB703", width=2.2),
            marker=dict(size=5),
            yaxis="y2",
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(9, 9, 11, 0.0)",
        plot_bgcolor="rgba(20, 19, 22, 0.78)",
        xaxis_title="Angle of Attack α (deg)",
        yaxis=dict(title="CL", titlefont=dict(color="#00F5D4"), tickfont=dict(color="#00F5D4")),
        yaxis2=dict(
            title="CD",
            titlefont=dict(color="#FFB703"),
            tickfont=dict(color="#FFB703"),
            overlaying="y",
            side="right",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=50, r=50, t=35, b=40),
        height=height,
    )
    return fig
