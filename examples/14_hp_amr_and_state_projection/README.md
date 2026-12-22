# Example 14 — Non-Conforming $hp$-AMR, Error Estimators, & Bound-Preserving State Projection

Models a perforated rolled Ti-6Al-4V aerospace attachment lug (quarter-symmetry plate $[0, W]^2 \setminus \{r < a\}$, $W = 60\,\text{mm}, a = 15\,\text{mm}$) under multi-step bearing overload and unloading relaxation to demonstrate:

1. **A Posteriori Error & $hp$-Smoothness Indicators**: Residual-jump `kelly_error_estimator`, superconvergent patch-recovery `zz_error_estimator`, and Legendre/PKD modal-decay `estimate_hp_smoothness` paired with Dörfler `mark_hp_elements`.
2. **Non-Conforming $hp$-Adaptivity with Hanging-Node MPCs**: Simultaneous $h$-subdivision at the high-gradient plastic hole crown, $p$-enrichment ($Q_1 \to Q_2$) in smooth outer regions, 2:1 forest balance, and sibling $h$-coarsening (`AdaptiveMesh.adapt(..., coarsen_mode="all_siblings")`) with automatic continuity reduction $\mathbf{u} = \mathbf{C}\mathbf{u}_r + \mathbf{g}$ (`build_hp_constraints`).
3. **Bound- & Invariant-Preserving Internal History Projection (`transfer_state`)**: Projects Hill 1948 `OrthotropicPlasticity` quadrature states $(\boldsymbol{\varepsilon}^p, \bar{\varepsilon}^p)$ across $h$-refinement, $p$-enrichment, and sibling $h$-coarsening while enforcing discrete maximum principles and deviatoric plastic incompressibility.
4. **2-Rank `femx.distributed` SPMD Parity**: Verifies point-by-point agreement (`< 1e-12`) of `distributed_kelly_error_estimator`, `distributed_estimate_hp_smoothness`, `mark_hp_elements_distributed`, and `transfer_distributed_state` (with `repartition=True` dynamic load balancing), plus nonlinear elastoplastic equilibrium agreement (`< 1e-8`) via `DistributedAdaptiveProblem` (`GMRES + RAS`).

---

## 1. Mathematical & Engineering Formulation

### 1.1 Constrained Non-Conforming $hp$-Galerkin System
On an `AdaptiveMesh` forest containing adjacent cells of differing refinement levels ($l_K \neq l_{K'}$) or polynomial orders ($p_K \neq p_{K'}$), hanging interface DOFs are constrained algebraically to the trace of the master edge/face polynomial of effective order $p_{\text{eff}} = \min(p_{\text{master}}, p_{\text{slave}})$:
$$\mathbf{u} = \mathbf{C}\mathbf{u}_r + \mathbf{g}, \qquad \mathbf{C}^\top \mathbf{R}(\mathbf{C}\mathbf{u}_r + \mathbf{g}; \mathbf{s}) = \mathbf{0}, \qquad \mathbf{K}_r = \mathbf{C}^\top \mathbf{K}_T \mathbf{C}.$$
This preserves strict $H^1(\Omega)$ conformity across mixed `Q1`/`Q2` batches without transition triangles.

### 1.2 Why Naive Polynomial Extrapolation Fails—and How `transfer_state` Fixes It
Within a yielded element where $\bar{\varepsilon}^p > 0$ near the hole rim and $\bar{\varepsilon}^p = 0$ at outer Gauss points, unconstrained $L^2$ polynomial reconstruction from Gauss points onto child elements or $Q_2$ Gauss–Legendre points undershoots zero ($\tilde{q}(\mathbf{x}) < 0$), violating thermodynamic irreversibility ($\bar{\varepsilon}^p \ge 0$) or damage bounds ($d \in [0, 1]$).

`transfer_state(..., bound_preserving=True)` executes a three-stage projection on every leaf of the state PyTree:
1. **Weighted Local $L^2$ Polynomial Reconstruction**: Solves $\sum_q w_q \boldsymbol{\psi}(\boldsymbol{\xi}_q)\boldsymbol{\psi}(\boldsymbol{\xi}_q)^\top \mathbf{c} = \sum_q w_q \boldsymbol{\psi}(\boldsymbol{\xi}_q) s_q$ over parent (or sibling-cluster) active quadrature points, reproducing constant and linear fields to machine precision.
2. **Mean-Preserving Barth–Jespersen / Zhang–Shu Convex Slope Limiter**: Scales deviations around the weighted mean $\bar{s} = \frac{\sum_q w_q^{\text{new}} \tilde{s}_q}{\sum_q w_q^{\text{new}}}$ by $\theta \in [0, 1]$:
   $$s_q^{\text{lim}} = \bar{s} + \theta\,(\tilde{s}_q - \bar{s}) \in [s_{\min}^{\text{src}},\, s_{\max}^{\text{src}}], \qquad \sum_q w_q^{\text{new}} s_q^{\text{lim}} = \sum_q w_q^{\text{new}} \tilde{s}_q,$$
   strictly preserving both local bounds and cell-integrated history $\int_K s\,d\Omega$.
3. **Constitutive Invariant Sanitization (`PhysicsModel.sanitize_projected_state`)**: Projects interpolated Kelvin plastic strain back onto the trace-free deviatoric subspace ($\operatorname{tr}(\boldsymbol{\varepsilon}^p) = 0$) and enforces $\bar{\varepsilon}^p \ge 0$ before warm-started Newton–Raphson equilibrium.

---

## 2. Verified Quantitative Summary

| Stage / Metric | Verified Value | Physical / Mathematical Guarantee |
| :--- | :---: | :--- |
| **Stage 0 Coarse `Q1` Lug** | `12` cells, `40` DOFs, $\bar{\varepsilon}^p_{\max} = 2.824\times 10^{-3}$ | Kelly vs. Zienkiewicz–Zhu correlation `0.822` |
| **Stage 1 Non-Conforming $hp$-Mesh** | `18` cells, `86` DOFs (`h-ref=2`, `p-chg=3`, `26` MPCs) | Simultaneous $h$-subdivision + $Q_1 \to Q_2$ $p$-enrichment |
| **Bound-Preserving `transfer_state`** | $\tilde{\bar{\varepsilon}}^p \in [0.00,\ 2.824\times 10^{-3}]$, $\|\operatorname{tr}(\boldsymbol{\varepsilon}^p)\| = 1.63\times 10^{-19}$ | Discrete maximum principle + plastic incompressibility |
| **Stage 2 Sibling Coarsening + $h$-Refine** | `21` cells, `118` DOFs (`1` sibling family coarsened, `h-ref=2`) | Safe `coarsen_mode="all_siblings"` + residual stress retention |
| **2-Rank Distributed Estimator & State Parity** | Kelly err `1.08e-15`, state diff `1.08e-17` (S1) / `9.97e-18` (S2) | Exact SPMD parity across `repartition=True` rank migration |
| **2-Rank Nonlinear Equilibrium Parity** | Relative displacement error `3.83e-16` (`GMRES + RAS`) | Matches single-process direct CSR Newton–Raphson to machine precision |

---

## 3. Diagnostic Figures

| Kelly / ZZ Estimators, Non-Conforming $hp$-Mesh, & Coarsened Von Mises | Projected Plastic Strain $\bar{\varepsilon}^p$ & 2-Rank Distributed Parity |
| :---: | :---: |
| ![hp-AMR Lug Meshes](figures/hp_amr_lug_meshes_and_estimators.png) | ![State Projection & Parity](figures/state_projection_bounds_and_distributed_parity.png) |

---

## 4. Running the Example

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.20 MPLBACKEND=Agg \
  .venv/bin/python examples/14_hp_amr_and_state_projection/run.py
```

See [`docs/FEATURES_AND_LIMITATIONS.md`](../../docs/FEATURES_AND_LIMITATIONS.md) for detailed mathematical proofs of the bound-preserving projection properties and AMR/XFEM feature compatibility rules.
