# Example 15 — Unfitted XFEM Interfaces, Stationary LEFM Fracture, Incremental Reuse, & Distributed Subdomain AD

Demonstrates unfitted Extended Finite Element Method (`femx.xfem`) enrichments, curved Nitsche boundary conditions, changing-DoF assembly/preconditioner reuse (`IncrementalProblem`, `DistributedIncrementalProblem`), and pre-decomposed multi-rank Restricted Additive Schwarz (`RAS`) + SPMD reverse-mode automatic differentiation (`DistributedProblem.differentiable_solve(gather=True)`).

---

## 1. Engineering & Mathematical Scope

### Part A — Unfitted XFEM Interfaces, Stationary LEFM Fracture, & Changing-DoF Reuse

1. **Bimaterial Fiber / Inclusion (`SphereLevelSet` & `AnalyticalLevelSet` + `RidgeEnrichment` + `BimaterialPhysics`)**
   - Models a stiff circular carbon/ceramic inclusion ($\Omega^- = \{\phi < 0\}$, $R_0 = 0.44$, $E_1 = 220\,\text{GPa}, \nu_1 = 0.25$) bonded to a compliant matrix ($\Omega^+ = \{\phi > 0\}$, $E_2 = 12\,\text{GPa}, \nu_2 = 0.30$) under plane strain on an unfitted $[-1, 1]^2$ Cartesian `Q1` grid.
   - Across $\Gamma = \{\phi = 0\}$, displacement is $C^0$-continuous ($\llbracket \mathbf{u} \rrbracket = \mathbf{0}$) while normal strain jumps discontinuously across the $18.3\times$ modulus contrast ($\llbracket \boldsymbol{\sigma}\mathbf{n} \rrbracket = \mathbf{0}$). Standard bilinear shape functions smear the kink across cut cells, whereas Moës's shifted ridge enrichment
     $$\psi_{\text{ridge}}(\mathbf{x}) = \sum_{I \in K} N_I^{(1)}(\boldsymbol{\xi})\,|\phi_I| - \left|\sum_{I \in K} N_I^{(1)}(\boldsymbol{\xi})\,\phi_I\right|$$
     vanishes identically on $\partial K$ (eliminating parasitic blending elements) and restores subcell kink resolution against Lamé's exact radial displacement $\mathbf{u}(\mathbf{x}) = f(r)\,\mathbf{x}$. A non-convex 4-lobe rosette inclusion defined via `AnalyticalLevelSet` demonstrates automatic JAX-AD level-set gradients and curved subcell clipping.

2. **Curved Unfitted Dirichlet Channel (`NitscheInterfaceContribution`)**
   - Enforces $T = T_{\text{ex}}$ weakly on an unfitted circular cooling channel ($R = 0.24$) inside $[0, 1]^2$ via symmetric sub-volume-stabilized Nitsche terms:
     $$\mathcal{R}_{\text{Nitsche}}(T, \delta T) = -\int_\Gamma \delta T\,(\mathbf{K}\nabla T\cdot\mathbf{n})\,d\Gamma - \int_\Gamma (\mathbf{K}\nabla \delta T\cdot\mathbf{n})(T - g_\Gamma)\,d\Gamma + \int_\Gamma \frac{\gamma k_{\text{eff}}}{h_{\text{eff}}}(T - g_\Gamma)\,\delta T\,d\Gamma,$$
     keeping stiffness conditioning bounded regardless of sliver subcell volume fractions.

3. **Stationary Mode-I LEFM Crack (`CrackLevelSet` + `HeavisideEnrichment` + `CrackTipBranchEnrichment`)**
   - Enriches crack-wake nodes ($\psi < 0$) with shifted generalized Heaviside jumps $H(\phi(\mathbf{x})) - H(\phi(\mathbf{x}_I))$ and crack-tip nodes ($r \le r_{\text{cut}}$) with the 4-mode Westergaard asymptotic basis
     $$\left\{\sqrt{r}\sin\frac{\theta}{2},\; \sqrt{r}\cos\frac{\theta}{2},\; \sqrt{r}\sin\frac{\theta}{2}\sin\theta,\; \sqrt{r}\cos\frac{\theta}{2}\sin\theta\right\},$$
     achieving a **$23.4\times$ $L^2$ error reduction** (`2.70e-04 -> 1.15e-05`) over unenriched `Q1` elements on the exact Mode-I Westergaard displacement field.

4. **Changing-DoF Incremental Assembly & Preconditioner Reuse (`IncrementalProblem` & `DistributedIncrementalProblem`)**
   - Solves an uncracked $10 \times 6$ structural panel (`154` DOFs), introduces a localized interior crack segment (`162` DOFs) via `.enrich(...)`, and re-solves while reusing **95.0%** (`57 / 60`) of uncut element geometries/stiffnesses and `69` nodal block-Jacobi preconditioner blocks—matching 2-rank `DistributedIncrementalProblem` to `8.34e-15` relative displacement error.

---

### Part B — Pre-Decomposed Subdomain Negotiation, Restricted Additive Schwarz, & SPMD `jax.grad`

1. **Zero-Full-Mesh Subdomain Startup**: Partitions cells via `partition_cells(..., method="graph")` and `subdomains_from_cell_partition(...)`, then reconciles halo layers and vertex ownership collectively across ranks via `negotiate_subdomain_mesh(sub, comm)` and `exterior_boundary_vertices(sub, comm)` before building `DistributedProblem.from_subdomain(..., bcs_are_global=False)`.
2. **Krylov + Schwarz Pairing**: Restricted Additive Schwarz (`preconditioner="ras"`) restricts residuals on overlap $\Omega_s^\delta$ while prolongating updates only onto uniquely owned DOFs ($\widetilde{\mathbf{R}}_s^\top \neq \mathbf{R}_s^\top$), yielding a fast **non-symmetric** preconditioner paired naturally with `method="gmres"` (`12` iterations to `1.09e-13` relative error against direct LU).
3. **SPMD Implicit Adjoints**: Differentiates structural compliance $\mathcal{J}(E, \nu) = \mathbf{f}_{\text{ext}}^\top \mathbf{u}(E, \nu)$ across 2 ranks via `dp.differentiable_solve(cfg_ras, gather=True)` and `jax.value_and_grad`, matching single-process implicit differentiation to **`1.47e-13`** ($\partial\mathcal{J}/\partial E$) and **`2.14e-13`** ($\partial\mathcal{J}/\partial \nu$).

---

## 2. Diagnostic Figures

| Unfitted Rosette Inclusion, Mode-I LEFM Crack, & $L^2$ Accuracy | Changing-DoF Reuse Telemetry & 2-Rank Subdomain AD Parity |
| :---: | :---: |
| ![XFEM Benchmarks](figures/xfem_interfaces_and_lefm_benchmarks.png) | ![Incremental & Subdomain AD](figures/incremental_reuse_and_distributed_subdomain_ad.png) |

---

## 3. Running the Example

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.20 MPLBACKEND=Agg \
  .venv/bin/python examples/15_xfem_interfaces_and_incremental_reuse/run.py
```

For cross-feature compatibility rules (e.g., why `differentiable_solve` differentiates smoothly at fixed XFEM topology while discrete crack-advance topology changes are piecewise smooth), see [`docs/FEATURES_AND_LIMITATIONS.md`](../../docs/FEATURES_AND_LIMITATIONS.md).
