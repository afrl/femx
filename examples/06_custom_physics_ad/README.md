# Example 06: Custom `PhysicsModel` (Screened Poisson / Reaction-Diffusion) + End-to-End Automatic Differentiation

This example showcases two defining capabilities of `femx`:

1. **Extensible Physics API**: Subclassing `fx.PhysicsModel` to implement a spatially heterogeneous **screened-Poisson / reaction-diffusion** PDE with custom `DerivedQuantitySpec` post-processing fields (`"diffusive_flux"`, `"reaction_rate"`, and `"flux_magnitude"`).
2. **End-to-End Differentiable FEM**: Differentiating a physical tracking objective through the sparse linear FEM solver via `Problem.differentiable_solve()` + `jax.grad` to compute exact sensitivities $\partial J / \partial \kappa_e$ for all **784** elements in a single reverse-mode pass, verified against central finite differences to $\mathbf{1.38 \times 10^{-8}}$ max relative error, and driving 15 iterations of projected gradient descent to reduce the tracking objective by **99.54%** (219.5×).

![Problem Schematic and AD Pipeline](figures/problem_schematic.png)

---

## 1. Governing PDE & Weak Form

On the unit square $\Omega = [0, 1] \times [0, 1]$, consider steady-state diffusion with spatially varying diffusivity $\kappa(\mathbf{x}) > 0$ and spatially varying first-order reaction/screening rate $\alpha(\mathbf{x}) > 0$:

$$
-\nabla \cdot \bigl(\kappa(\mathbf{x})\,\nabla u\bigr) + \alpha(\mathbf{x})\,u = f(\mathbf{x}) \quad \text{in } \Omega,
$$

with mixed boundary conditions:
- **Left wall ($x = 0$)**: Dirichlet $u = 1.0$
- **Right wall ($x = 1$)**: Dirichlet $u = 0.0$
- **Top & bottom walls ($y \in \{0, 1\}$)**: Insulated ($\mathbf{q}\cdot\mathbf{n} = -\kappa \nabla u \cdot \mathbf{n} = 0$, natural homogeneous Neumann)

The spatially varying coefficients and forcing are:
- **Volumetric source**: $f(x, y) = 8.0 \exp\!\left(-\dfrac{(x - 0.24)^2 + (y - 0.72)^2}{2 \cdot 0.12^2}\right)$
- **Reactive sink**: $\alpha(x, y) = 2.0 + 14.0 \exp\!\left(-\dfrac{(x - 0.68)^2 + (y - 0.28)^2}{2 \cdot 0.14^2}\right)$
- **Initial element diffusivity $\kappa_e^{(0)}$**: Background $\kappa_{\mathrm{bg}} = 1.0$ with an oblique high-diffusivity channel ($\kappa \approx 5.0$) connecting $(0.14, 0.62)$ to $(0.74, 0.24)$, which initially channels flux downward into the reactive sink and away from the upper-right observation zone $\Omega_{\mathrm{obs}} = [0.55, 0.85] \times [0.58, 0.88]$.

Multiplying by $v \in H^1_0(\Omega; \Gamma_D)$ and integrating by parts yields the symmetric positive-definite weak form:

$$
\int_\Omega \kappa(\mathbf{x})\,\nabla v \cdot \nabla u\,d\Omega + \int_\Omega \alpha(\mathbf{x})\,v\,u\,d\Omega = \int_\Omega v\,f(\mathbf{x})\,d\Omega.
$$

---

## 2. Custom `PhysicsModel` Implementation

In `femx`, any weak-form PDE is defined by subclassing `fx.PhysicsModel` and implementing `residual_integrand(u_q, grad_u_q, x_q, params)` returning `(value_flux, grad_flux)`:

| Weak-Form Term | Tensor Shape | `ScreenedPoisson` Implementation |
| --- | --- | --- |
| `value_flux` ($\phi_a \cdot \text{value\_flux}$) | `(E, Q, 1)` | $\alpha(\mathbf{x}_{e,q})\,u_{e,q}$ |
| `grad_flux` ($\nabla \phi_a \cdot \text{grad\_flux}$) | `(E, Q, 1, 2)` | $\kappa_e\,\nabla u_{e,q}$ |
| `material_tangent` ($\partial\,\text{grad\_flux}/\partial \nabla u$) | `(E, Q, 1, 2, 1, 2)` | $\kappa_e\,\mathbf{I}_2$ (fast linear CSR assembly) |
| `reaction_tangent` ($\partial\,\text{value\_flux}/\partial u$) | `(E, Q, 1, 1)` | $\alpha(\mathbf{x}_{e,q})$ (mass/reaction term) |

Custom post-processing fields are registered via `derived_quantities()` returning `dict[str, fx.DerivedQuantitySpec]`:
- `"diffusive_flux"`: $\mathbf{q} = -\kappa\,\nabla u$ (shape `(E, Q, 2)`)
- `"reaction_rate"`: $r = \alpha(\mathbf{x})\,u$ (shape `(E, Q)`)
- `"flux_magnitude"`: $\|\mathbf{q}\|_2$ (shape `(E, Q)`)

Because `ScreenedPoisson` uses pure JAX operations in `material_tangent` and `reaction_tangent`, the element-stiffness assembly and global CSR assembly remain 100% JAX-differentiable with respect to per-element parameters $\boldsymbol{\kappa} \in \mathbb{R}^{784}$.

![Initial Field and Custom Derived Quantities](figures/field_and_derived_flux.png)

In the initial state on the $28 \times 28$ `Q1` mesh (784 elements, 841 DOFs), the oblique channel pulls diffusive flux downward ($q_x$ up to $4.22$, $q_y$ down to $-2.16$) directly into the catalytic sink ($\alpha u$ peaks at $4.69$), starving $\Omega_{\mathrm{obs}}$ so its mean field value is only $\bar{u}_{\mathrm{obs}} = 0.2729$ against the target $u_{\mathrm{target}} = 0.65$.

---

## 3. End-to-End AD Formulation & Finite-Difference Verification

We define the quadrature-integrated tracking objective over $\Omega_{\mathrm{obs}}$:

$$
J(\boldsymbol{\kappa}) = \frac{1}{2} \int_{\Omega_{\mathrm{obs}}} \bigl(u(\boldsymbol{\kappa}) - u_{\mathrm{target}}\bigr)^2\,d\Omega.
$$

Calling `solve_diff = problem.differentiable_solve(cfg)` returns a pure `@jax.jit`-compiled mapping $\boldsymbol{\kappa} \mapsto \mathbf{u}(\boldsymbol{\kappa})$ backed by `jetsci`'s sparse CSR Jacobi-PCG solver with a custom VJP (implicit differentiation). Differentiating `J(kappa)` with `jax.value_and_grad(objective_fn)` automatically solves the discrete adjoint system

$$
\mathbf{K}(\boldsymbol{\kappa})^T \boldsymbol{\lambda} = \frac{\partial J}{\partial \mathbf{u}}, \qquad
\frac{\partial J}{\partial \kappa_e} = -\boldsymbol{\lambda}^T \frac{\partial \mathbf{K}}{\partial \kappa_e} \mathbf{u}
= -\int_{K_e} \nabla \lambda \cdot \nabla u\,d\Omega,
$$

yielding all **784** exact sensitivities in a single reverse-mode pass.

![AD Sensitivity Map and FD Parity Check](figures/ad_sensitivity_and_fd_check.png)

The spatial sensitivity map clearly reveals the underlying adjoint physics:
- **Negative sensitivity ($\partial J / \partial \kappa_e < 0$, blue)** between the source/left wall and $\Omega_{\mathrm{obs}}$: increasing $\kappa_e$ conducts more heat/mass into $\Omega_{\mathrm{obs}}$.
- **Positive sensitivity ($\partial J / \partial \kappa_e > 0$, red)** between $\Omega_{\mathrm{obs}}$ and the cold right boundary $x = 1$: lowering $\kappa_e$ insulates $\Omega_{\mathrm{obs}}$ from the $u = 0$ sink.

Across 16 sampled elements spanning the full negative-to-positive range, central finite differences ($\varepsilon_{\mathrm{FD}} = 10^{-4}$) match reverse-mode JAX AD to **$1.385 \times 10^{-8}$ max relative error** (**$5.077 \times 10^{-9}$ RMS**).

---

## 4. Gradient-Based PDE-Constrained Optimization

Using exact reverse-mode AD gradients from `jax.value_and_grad(objective_fn)`, we run 15 iterations of Barzilai-Borwein projected gradient descent with backtracking line search under box constraints $\kappa_e \in [0.25, 6.0]$:

$$
\boldsymbol{\kappa}^{(k+1)} = \operatorname{clip}_{[0.25,\,6.0]}\!\Bigl(\boldsymbol{\kappa}^{(k)} - \eta_k\,\nabla_{\boldsymbol{\kappa}} J(\boldsymbol{\kappa}^{(k)})\Bigr).
$$

![Optimization Convergence and Optimized Fields](figures/ad_optimization_history.png)

In just 15 iterations, the optimizer discovers a physically intuitive two-part material design:
1. A **high-diffusivity plateau** ($\kappa = 6.0$) inside and feeding into $\Omega_{\mathrm{obs}}$ that flattens $u$ across the target region near $u_{\mathrm{target}} = 0.65$.
2. A **low-diffusivity insulating barrier** ($\kappa = 0.25$) along $x \in [0.85, 1.0]$ separating $\Omega_{\mathrm{obs}}$ from the $u = 0$ boundary.

The objective drops by **99.54%** ($6.487 \times 10^{-3} \to 2.955 \times 10^{-5}$, a **219.5×** reduction), lifting the mean value in $\Omega_{\mathrm{obs}}$ from $0.2729$ to $0.6456$ (target $0.65$).

---

## 5. Quantitative Verification Summary

| Check | Metric | Value |
| --- | --- | --- |
| Mesh & Discretization | `28×28` Q1 quads | 784 elements, 841 DOFs |
| Custom `PhysicsModel` derived fields | Registered keys | `('diffusive_flux', 'reaction_rate', 'flux_magnitude')` |
| Initial linear solve residual | CSR Jacobi-PCG (`rtol=1e-15`) | $4.17 \times 10^{-14}$ |
| AD vs. Central FD ($\varepsilon = 10^{-4}$, 16 elements) | Max / RMS relative error | $1.385 \times 10^{-8}$ / $5.077 \times 10^{-9}$ |
| Optimization convergence (15 PGD steps) | $J(\boldsymbol{\kappa}^{(0)}) \to J(\boldsymbol{\kappa}^{(15)})$ | $6.487 \times 10^{-3} \to 2.955 \times 10^{-5}$ (**99.54%** reduction) |
| Target region mean $\bar{u}_{\mathrm{obs}}$ | Initial $\to$ Optimized (target $0.65$) | $0.2729 \to 0.6456$ |

---

## 6. How to Run

From the repository root:

```bash
# CPU execution (headless)
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/06_custom_physics_ad/run.py

# CUDA GPU execution (headless)
MPLBACKEND=Agg .venv/bin/python examples/06_custom_physics_ad/run.py
```
