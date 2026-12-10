# Example 05: 2D Anisotropic & Temperature-Dependent Heat Diffusion

This example demonstrates steady-state 2D heat conduction in `femx` across two distinct physical regimes on the unit square $\Omega = [0, 1] \times [0, 1]\;\mathrm{m}^2$ discretized with a $24 \times 24$ quadratic quadrilateral (`Q2`, 576 elements, 2,401 DOFs) mesh:

1. **Part A — Linear Anisotropic (Orthotropic) Diffusion**: A fiber-reinforced plate with a rotated thermal conductivity tensor $\mathbf{K}(\theta)$ ($k_\parallel / k_\perp = 10$, fiber angle $\theta = 35^\circ$) under mixed Dirichlet/Neumann boundary conditions and a smooth Gaussian volumetric heat source $Q(x, y)$. This highlights the dramatic **non-collinearity** between the thermal driving gradient $-\nabla T$ and the Fourier heat flux $\mathbf{q} = -\mathbf{K}\nabla T$.
2. **Part B — Nonlinear Temperature-Dependent Diffusion $k(T)$**: The same geometry, boundary conditions, and volumetric source solved with $k(T) = k_0(1 + \beta T)$ via Newton-Raphson (`fx.HeatDiffusion(conductivity=k_fn, dim=2)`), compared against constant-$k$ linear references and verified via both global energy conservation and the exact Kirchhoff transformation.

![Problem Schematic](figures/problem_schematic.png)

---

## 1. Governing PDE & Weak Form

Steady-state heat conduction with Fourier's law is governed by

$$
-\nabla \cdot \bigl(\mathbf{K}\,\nabla T\bigr) = Q(\mathbf{x}) \quad \text{in } \Omega, \qquad \mathbf{q} = -\mathbf{K}\,\nabla T,
$$

subject to mixed boundary conditions:
- **Left wall ($x = 0$)**: Hot Dirichlet $T = T_L = 100\,^\circ\mathrm{C}$
- **Right wall ($x = 1$)**: Cold Dirichlet $T = T_R = 0\,^\circ\mathrm{C}$
- **Bottom wall ($y = 0$)**: Insulated ($\mathbf{q}\cdot\mathbf{n} = 0$, natural homogeneous Neumann)
- **Top wall ($y = 1$)**: Localized smooth incoming heat flux on $x \in [0.25, 0.75]$,
  $$
  q_{\mathrm{in}}(x) = -\mathbf{q}\cdot\mathbf{n} = \begin{cases} 240\,\sin^2\!\left(\pi\,\dfrac{x - 0.25}{0.5}\right)\;\mathrm{W/m^2}, & x \in [0.25, 0.75], \\ 0, & \text{otherwise}, \end{cases}
  $$
  delivering $\int_{0.25}^{0.75} q_{\mathrm{in}}(x)\,dx = 60.0\;\mathrm{W/m}$.
- **Volumetric heat source**: Smooth interior Gaussian centered at $(x_s, y_s) = (0.45, 0.35)$ with $\sigma = 0.12\;\mathrm{m}$ and peak $Q_0 = 2500\;\mathrm{W/m^3}$:
  $$
  Q(x, y) = Q_0 \exp\!\left(-\frac{(x - x_s)^2 + (y - y_s)^2}{2\sigma^2}\right), \qquad \int_\Omega Q\,d\Omega \approx 225.77\;\mathrm{W/m}.
  $$

Multiplying by a test function $v \in H^1_0(\Omega; \Gamma_D)$ and integrating by parts gives the weak form assembled by `femx`:

$$
\int_\Omega \nabla v \cdot \bigl(\mathbf{K}\,\nabla T\bigr)\,d\Omega = \int_\Omega v\,Q\,d\Omega + \int_{\Gamma_N} v\,q_{\mathrm{in}}\,ds.
$$

In `femx`, `HeatDiffusion.residual_integrand` returns `(None, K @ grad_T)`. For linear conductivity tensors (`Part A`), `HeatDiffusion.material_tangent` supplies the analytical 4th-order tangent for fast vectorized CSR assembly; for callable temperature-dependent conductivity (`Part B`), `femx` automatically computes exact per-element Newton tangents via batched `jax.vmap(jax.jacfwd(...))` and solves the resulting non-symmetric linear systems inside Newton-Raphson with Armijo backtracking (`jetsci`).

---

## 2. Part A: Anisotropic Orthotropic Conduction & Flux Misalignment

The orthotropic conductivity tensor aligned with fibers at angle $\theta = 35^\circ$ is

$$
\mathbf{K}(\theta) = \mathbf{R}(\theta)\begin{pmatrix}k_\parallel & 0 \\ 0 & k_\perp\end{pmatrix}\mathbf{R}(\theta)^T
= \begin{pmatrix}7.0391 & 4.2286 \\ 4.2286 & 3.9609\end{pmatrix}\;\mathrm{W/(m\cdot K)},
$$

with $k_\parallel = 10.0$, $k_\perp = 1.0\;\mathrm{W/(m\cdot K)}$. We compare against an isotropic reference $k_{\mathrm{iso}} = \frac{1}{2}(k_\parallel + k_\perp) = 5.5\;\mathrm{W/(m\cdot K)}$ sharing the same trace $\operatorname{tr}(\mathbf{K}) = 11.0$.

Because $\mathbf{K}(\theta)$ has large off-diagonal coupling ($K_{xy} = 4.23$), heat flows preferentially along the $35^\circ$ fiber direction rather than perpendicular to the isotherms. For any symmetric positive-definite $2\times 2$ tensor with eigenvalues $k_\parallel > k_\perp > 0$, the local misalignment angle $\psi = \angle(-\nabla T, \mathbf{q})$ satisfies the sharp bound

$$
0^\circ \le \psi(\mathbf{x}) \le \psi_{\max} = \arcsin\!\left(\frac{k_\parallel - k_\perp}{k_\parallel + k_\perp}\right) = \arcsin\!\left(\frac{9}{11}\right) \approx 54.903^\circ.
$$

![Temperature Field and Heat Flux Streamlines](figures/temperature_and_flux_streamlines.png)

In the isotropic plate (left), the Fourier heat flux streamlines cross every isotherm at exact right angles ($\max \psi = 4.39 \times 10^{-15}\,^\circ$). In the anisotropic plate (right), the streamlines channel diagonally from the lower-left hot corner toward the upper-right cold corner along $\mathbf{e}_\parallel$, cutting obliquely across the isotherms.

![Anisotropic Flux Components and Misalignment](figures/flux_components_and_misalignment.png)

All derived fields (`"temperature_gradient"`, `"heat_flux"`, `"heat_flux_magnitude"`) are evaluated via `Solution.compute_derived(...)` and projected to nodes with `FieldOutput.nodal_values(...)`. The misalignment map confirms strong non-collinearity across the bulk of the plate (volume-averaged $\bar{\psi} = 45.06^\circ$, maximum $\psi = 54.90^\circ$, matching the exact analytical bound $54.903^\circ$), with unit arrows of $-\nabla T$ (white) and $\mathbf{q}$ (cyan) visually diverging throughout the domain.

---

## 3. Part B: Nonlinear Temperature-Dependent Conductivity $k(T)$

In Part B, thermal conductivity increases linearly with temperature:

$$
k(T) = k_0\,(1 + \beta T), \qquad k_0 = 2.0\;\mathrm{W/(m\cdot K)}, \quad \beta = 0.02\;\mathrm{K}^{-1},
$$

spanning $k(0^\circ\mathrm{C}) = 2.0$ to $k(100^\circ\mathrm{C}) = 6.0\;\mathrm{W/(m\cdot K)}$ ($3\times$ variation). In `femx`, this requires only a 2-line callable passed to `HeatDiffusion`:

```python
def nonlinear_conductivity(T_q, params):
    return params["k0"] * (1.0 + params["beta"] * T_q)

physics = fx.HeatDiffusion(conductivity=nonlinear_conductivity, dim=2, params={"k0": 2.0, "beta": 0.02})
```

Newton-Raphson converges quadratically in **4 iterations** to residual norm $7.23 \times 10^{-12}$.

### Kirchhoff Transformation Insight

Introducing the Kirchhoff potential $\Phi(T) = \int_0^T k(\tau)\,d\tau = k_0\!\left(T + \tfrac{\beta}{2}T^2\right)$ transforms the nonlinear PDE into the linear Poisson equation $-\nabla^2 \Phi = Q$ with $\mathbf{q} = -\nabla \Phi$. Since $\Phi(T_L) = k_{\mathrm{mid}} T_L$ where $k_{\mathrm{mid}} = k\!\left(\frac{T_L + T_R}{2}\right) = 4.0\;\mathrm{W/(m\cdot K)}$ and $\Phi(T_R) = 0$, the exact 2D **heat flux** $\mathbf{q}_{\mathrm{NL}}$ matches the linear model at $k_{\mathrm{mid}} = 4.0$ ($\|\mathbf{q}_{\mathrm{NL}} - \mathbf{q}_{\mathrm{mid}}\|_{L^2} / \|\mathbf{q}_{\mathrm{NL}}\|_{L^2} = 1.20 \times 10^{-3}$), while the **temperature profile** bows markedly upward ($T_{\mathrm{NL}} - T_{\mathrm{lin}}(k_{\mathrm{mid}}) > +12\,^\circ\mathrm{C}$): higher conductivity near the hot left edge flattens $|\nabla T|$ there, while lower conductivity near the cold right edge steepens $|\nabla T|$.

![Nonlinear vs Linear Comparison](figures/nonlinear_comparison.png)

---

## 4. Quantitative Verification Summary

| Check | Metric | Value |
| --- | --- | --- |
| Mesh & Discretization | `24×24` Q2 quads | 576 elements, 2,401 DOFs |
| Part A — Isotropic misalignment | $\max \angle(-\nabla T, \mathbf{q})$ | $4.39 \times 10^{-15}\,^\circ$ (exact $0^\circ$) |
| Part A — Anisotropic misalignment | Mean / Max $\psi$ (bound $54.903^\circ$) | $45.06^\circ$ / $54.90^\circ$ |
| Part A — Weak energy conservation | $\|Q_{\mathrm{out,weak}} - Q_{\mathrm{in}}\| / Q_{\mathrm{in}}$ | $4.80 \times 10^{-11}$ ($Q_{\mathrm{in}} = 285.7741\;\mathrm{W/m}$) |
| Part B — Newton-Raphson convergence | Iterations / Residual norm | 4 iterations / $7.23 \times 10^{-12}$ |
| Part B — Center temperature $T(0.5, 0.5)$ | Nonlinear / Linear $k_{\mathrm{mid}}=4$ / Linear $k_0=2$ | $74.69\,^\circ\mathrm{C}$ / $65.23\,^\circ\mathrm{C}$ / $80.47\,^\circ\mathrm{C}$ |
| Part B — Weak energy conservation | $\|Q_{\mathrm{out,weak}} - Q_{\mathrm{in}}\| / Q_{\mathrm{in}}$ | $2.39 \times 10^{-15}$ |
| Part B — Direct boundary flux integral | $\|Q_{\mathrm{out,direct}} - Q_{\mathrm{in}}\| / Q_{\mathrm{in}}$ | $6.18 \times 10^{-3}$ |
| Part B — 1D Kirchhoff analytical check | $\|T_h - T_{\mathrm{exact}}\|_{L^2(\Omega)}$ | $5.74 \times 10^{-4}\,^\circ\mathrm{C}$ |
| Part B — 2D Kirchhoff flux invariance | $\|\mathbf{q}_{\mathrm{NL}} - \mathbf{q}_{\mathrm{mid}}\|_{L^2} / \|\mathbf{q}_{\mathrm{NL}}\|_{L^2}$ | $1.20 \times 10^{-3}$ |

---

## 5. How to Run

From the repository root:

```bash
# CPU execution (headless)
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/05_heat_anisotropic/run.py

# CUDA GPU execution (headless)
MPLBACKEND=Agg .venv/bin/python examples/05_heat_anisotropic/run.py
```
