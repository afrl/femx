# Example 07: Heterogeneous Composite Plate with an Elastoplastic Orthotropic Inclusion

This example demonstrates **`femx`'s heterogeneous multi-material architecture** on a 2D plane-strain composite plate containing a circular reinforcement inclusion governed by a **different constitutive formulation** than the surrounding matrix:

- **Matrix (`"matrix"`):** Isotropic `LinearElasticity` ($E = 70\ \mathrm{GPa}$, $\nu = 0.33$, aluminum alloy).
- **Inclusion (`"inclusion"`):** Rotated **Hill 1948 `OrthotropicPlasticity`** ($E_x = 180\ \mathrm{GPa}$, $E_y = 110\ \mathrm{GPa}$, $G_{xy} = 45\ \mathrm{GPa}$, $\sigma_{y0} = 220\ \mathrm{MPa}$, yield ratios $R_{11}=1.00,\ R_{22}=0.72,\ R_{33}=0.85,\ R_{12}=0.78$, linear isotropic hardening $H_{\mathrm{iso}} = 8\ \mathrm{GPa}$, material orientation $\theta = 30^\circ$).

Both regions are composed cleanly via `fx.RegionPhysics(mesh, {"matrix": ..., "inclusion": ...})`, which statically dispatches each subdomain onto its own element block so the elastic matrix uses the fast analytical single-`einsum` tangent while the Hill 1948 return-mapping and `vmap(jacfwd)` consistent elastoplastic tangent execute **only** on inclusion elements.

---

## 1. Problem Definition & Conforming Tagged Mesh

By quarter symmetry we model $[0, L] \times [0, L]$ ($L = 100\ \mathrm{mm}$) with a circular inclusion of radius $a = 30\ \mathrm{mm}$ meshed by a 5-block conforming `Q1` O-grid (352 cells: 160 inclusion, 192 matrix; 774 DOFs). Boundary conditions are applied directly by physical boundary tag (`DirichletBC.from_tag`, `NeumannBC.from_tag`):

- `sym_x` ($x = 0$): $u_x = 0$
- `sym_y` ($y = 0$): $u_y = 0$
- `right_load` ($x = L$): uniform remote tension $\sigma_{\mathrm{app}} = \lambda \cdot 240\ \mathrm{MPa}$, loaded in 10 increments ($\lambda: 0.1 \to 1.0$) and elastically unloaded in 4 increments ($\lambda: 0.75 \to 0.0$).

![Problem Schematic & Conforming Tagged O-Grid Mesh](figures/problem_schematic.png)

---

## 2. Interface-Discontinuous Stress Post-Processing

Across a bonded material interface, normal traction $\boldsymbol{\sigma}\mathbf{n}$ is continuous while tangential stress components jump discontinuously. Standard global nodal $L^2$ projection (`nodal_values`) averages across the shared interface vertices, introducing severe artificial smearing.

`femx` resolves this cleanly with:
- `stress.nodal_values("consistent_l2", by_region=True)` — independent subdomain $L^2$ projections on `"inclusion"` and `"matrix"` (returning `NaN` outside each region and exact one-sided limits on shared interface vertices),
- `stress.element_nodal_values("consistent_l2")` — discontinuous `(E, N, 2, 2)` element-nodal tensor preserving exact interface jumps,
- `sol.export_vtu(..., split_interfaces=True)` — duplicates interface vertices per region for crisp ParaView visualization.

At $(r=a,\ y=0)$ under peak load ($\lambda = 1.0$):
- **Normal stress $\sigma_{xx}$ (continuous):** $192.12\ \mathrm{MPa}$ (inclusion) vs $192.82\ \mathrm{MPa}$ (matrix) — $<0.4\%$ difference.
- **Tangential stress $\sigma_{yy}$ (4.1× jump):** $-25.06\ \mathrm{MPa}$ (inclusion) vs $-102.06\ \mathrm{MPa}$ (matrix), whereas global projection smears the interface value to $-72.22\ \mathrm{MPa}$.

![Global Smeared vs Discontinuous Interface Stress](figures/discontinuous_stress_comparison.png)

---

## 3. Plastic Evolution & Locked-In Residual Stress

Because the inclusion yields plastically under peak tension ($\max \bar{\varepsilon}_p = 0.216\%$, oriented along the $30^\circ$ orthotropic Hill slip direction) while the surrounding matrix remains strictly elastic, unloading to $\sigma_{\mathrm{app}} = 0$ leaves a **permanent macroscopic residual elongation** ($\bar{u}_x^{\mathrm{res}} = 0.0178\ \mathrm{mm}$) and a **self-equilibrating locked-in residual stress field** ($\max \sigma_{\mathrm{vM}}^{\mathrm{res}} = 118.64\ \mathrm{MPa}$, $\sigma_{xx}^{\mathrm{res}} \in [-104.67,\ +139.10]\ \mathrm{MPa}$).

![Plastic Evolution at Peak Load & Residual Stress after Unloading](figures/plastic_evolution_and_residual_stress.png)

---

## 4. Load–Unload Hysteresis & Cross-Region AD Sensitivities

Every load and unload increment converges quadratically in **$\le 5$ Newton–Raphson iterations** to residual norm $< 10^{-11}$ using the exact consistent elastoplastic tangent. Differentiating peak compliance $J(\theta) = \mathbf{f}_{\mathrm{ext}}^\top \mathbf{u}(\theta)$ via `Problem.differentiable_solve()` + `jax.grad` simultaneously computes exact sensitivities with respect to **both** the elastic matrix and elastoplastic inclusion parameters in a single reverse-mode pass:

| Region | Parameter | Normalized Sensitivity $\frac{\theta}{J}\frac{\partial J}{\partial \theta}$ | Rel. Error vs Central FD |
| :--- | :--- | :---: | :---: |
| `matrix` | $E$ | $-0.9730$ | $8.72 \times 10^{-11}$ |
| `matrix` | $\nu$ | $-0.2144$ | $4.43 \times 10^{-11}$ |
| `inclusion` | $E_x$ | $-0.0052$ | $1.32 \times 10^{-9}$ |
| `inclusion` | $E_y$ | $-0.0022$ | $2.83 \times 10^{-9}$ |
| `inclusion` | $\sigma_{y0}$ | $-0.1395$ | $1.18 \times 10^{-10}$ |
| `inclusion` | $H_{\mathrm{iso}}$ | $-0.0089$ | $3.04 \times 10^{-11}$ |

![Macroscopic Hysteresis Loop & Reverse-Mode AD Sensitivities](figures/hysteresis_and_ad_sensitivities.png)

---

## 5. Running the Script

```bash
# CPU
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/07_composite_elastoplastic_inclusion/run.py

# CUDA GPU (shared-GPU VRAM hygiene)
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 MPLBACKEND=Agg \
  .venv/bin/python examples/07_composite_elastoplastic_inclusion/run.py
```
