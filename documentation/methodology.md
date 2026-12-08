# ProjectAeroTwin: Technical Methodology

## 1. Governing Equations
ProjectAeroTwin models 2D steady, incompressible, viscous flow around NACA 4-digit airfoils using the non-dimensional Navier–Stokes equations:

- **Continuity:** $\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0$
- **X-Momentum:** $u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y} + \frac{\partial p}{\partial x} - \frac{1}{Re}\left(\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2}\right) = 0$
- **Y-Momentum:** $u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y} + \frac{\partial p}{\partial y} - \frac{1}{Re}\left(\frac{\partial^2 v}{\partial x^2} + \frac{\partial^2 v}{\partial y^2}\right) = 0$

## 2. Neural Network Architecture
`AeroTwinPINN` maps $(x, y, \log_{10}(Re)/7, \alpha_{\text{rad}}) \rightarrow (u, v, p)$ using:
- **Random Fourier Feature Encoding:** Mitigates spectral bias near thin boundary layers and leading-edge suction peaks.
- **Residual SiLU Backbone:** Smooth $C^\infty$ `SiLU` activations ensure non-vanishing second-order spatial derivatives for viscous Laplacian terms.

## 3. Composite Loss & Optimization
$$L_{\text{total}} = \lambda_{\text{data}} L_{\text{data}} + \lambda_{\text{physics}} L_{\text{physics}} + \lambda_{\text{boundary}} L_{\text{boundary}}$$

Trained with Adam + CosineAnnealingLR and gradient clipping, with checkpoints saved to `models/pinn_model.pth`.
