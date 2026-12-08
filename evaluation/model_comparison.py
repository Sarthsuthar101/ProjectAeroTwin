"""
Model comparison helper for plotting training curves and error comparisons.
"""

from __future__ import annotations

from typing import Dict, Optional

import plotly.graph_objects as go

from pinn.inference import load_training_history


def build_training_comparison_figure(history: Optional[Dict] = None) -> go.Figure:
    """
    Create logarithmic training error vs epochs chart comparing PINN vs Baseline MLP.
    If no training history exists yet, displays an empty annotated dark-theme plot.
    """
    if history is None:
        history = load_training_history()

    fig = go.Figure()
    if history and len(history.get("epochs", [])) > 0:
        epochs = history["epochs"]
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=history["pinn_val_loss"],
                mode="lines",
                name="AeroTwin PINN (Val Loss)",
                line=dict(color="#00F5D4", width=2.5),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=history["mlp_val_loss"],
                mode="lines",
                name="Traditional MLP (Val Loss)",
                line=dict(color="#FF4D6D", width=2, dash="dash"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=history["pinn_physics_loss"],
                mode="lines",
                name="PINN Physics Residual",
                line=dict(color="#9D4EDD", width=2, dash="dot"),
            )
        )
    else:
        fig.add_annotation(
            text="No training history found. Run training to populate epoch curves.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color="#94A3B8", size=13),
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(9, 9, 11, 0.0)",
        plot_bgcolor="rgba(20, 19, 22, 0.78)",
        yaxis_type="log",
        xaxis_title="Training Epochs",
        yaxis_title="Loss / Error (Log Scale)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=45, r=20, t=40, b=40),
        height=320,
    )
    return fig
