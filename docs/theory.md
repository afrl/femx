# Theory and Implementation Details

> For a comprehensive dual-lens mathematical and engineering guide — including constitutive/cohesive mesh-sizing rules, discrete XFEM vs. continuum damage-plasticity selection, 2D plane-state compatibility, and the full Feature-Combination Compatibility Matrix — see **[`docs/FEATURES_AND_LIMITATIONS.md`](FEATURES_AND_LIMITATIONS.md)**.

## 1. Universal Tensor & Indexing Conventions

Throughout `femx`, batched element-quadrature arrays follow consistent index ordering:

- Primary field at quadrature points: `u_q` of shape `(E_b, Q_b, U)` per same-shape `ElementBatch` `b` in `FunctionSpace.batches` (simply `(E, Q, U)` on single-shape meshes), where `E_b` is the number of elements in batch `b`, `Q_b` is the number of quadrature points per element in batch `b`, and `U` is the number of field components.
- Physical field gradient: `grad_u_q` of shape `(E, Q, U, D)` with
  $$(\nabla u)_{e, q, i, j} = \frac{\partial u_i}{\partial x_j} = \sum_{a=0}^{N-1} u_{e, a, i} \frac{\partial \phi_a}{\partial x_j}(\xi_q),$$
  where component index `i` comes first and spatial derivative index `j` comes second.
- Node-interleaved global DOF numbering: $\text{dof}(v, i) = v \cdot U + i$, keeping nodal $U \times U$ blocks contiguous for block-Jacobi and smoothed-aggregation AMG.
- User spatial callables `fn(x)` (for BCs, body forces, interpolation, and analytical error norms) always receive a 2D array `x` of shape `(M, D)`.

## 2. General Multi-Physics Weak Form

Every stateless `PhysicsModel` defines a local constitutive map

$$\big(r_u(u, \nabla u, x; p),\; r_{\nabla u}(u, \nabla u, x; p)\big) = \text{residual\_integrand}(u_q, \nabla u_q, x_q, p)$$

(and every history-dependent model with `is_stateful == True` defines $\big(r_u, r_{\nabla u}, s_{\text{new}}\big) = \text{constitutive\_update}(u_q, \nabla u_q, x_q, s_{\text{old}}, p)$), producing the element weak-form internal residual

$$R_{e, a, i} = \sum_{q=0}^{Q-1} \left( \sum_{j=0}^{D-1} \frac{\partial \phi_a}{\partial x_j} (r_{\nabla u})_{e,q,i,j} + \phi_a (r_u)_{e,q,i} \right) \det(J_{e,q}) W_q.$$

External volumetric body forces $b(x)$ and boundary tractions/fluxes $\bar{t}(x)$ contribute

$$f_{e, a, i} = \int_{\Omega_e} \phi_a b_i\, d\Omega + \int_{\partial\Omega_e \cap \Gamma_N} \phi_a \bar{t}_i\, d\Gamma.$$

### Constitutive Models

- **Linear Elasticity** (`LinearElasticity`, $U = D$): $\varepsilon = \frac{1}{2}(\nabla u + \nabla u^T)$, $\sigma = \mathbb{C} : \varepsilon$, $r_{\nabla u} = \sigma$, with exact 4th-order tangent $\mathbb{C}_{ijkl} = \partial \sigma_{ij} / \partial (\nabla u)_{kl}$ supporting 1D, 2D plane strain, 2D plane stress, 3D isotropic, and 2D/3D orthotropic materials.
- **Hyperelasticity** (`Hyperelasticity`, $U = D$): $F = I + \nabla u$, $r_{\nabla u} = P = \partial W / \partial F$ for compressible Neo-Hookean ($W = \frac{\mu}{2}(\operatorname{tr}(F^T F) - D) - \mu \ln J + \frac{\lambda}{2}(\ln J)^2$) and St. Venant-Kirchhoff ($S = \lambda \operatorname{tr}(E) I + 2\mu E$, $P = F S$).
- **Heat Diffusion** (`HeatDiffusion`, $U = 1$): $-\nabla \cdot (k \nabla T) = Q$ with Fourier heat flux $q = -k \nabla T$ and weak-form integrand $r_{\nabla u} = +k \nabla T$, supporting scalar isotropic, SPD anisotropic tensors $K$, spatially varying fields, and nonlinear temperature-dependent $k(T)$.

## 3. Fast Tangent Assembly & GPU Sparse Operators

For linear models supplying `material_tangent` $C_{ijkl}$ (and optional `reaction_tangent` $M_{ik}$), element stiffness matrices are computed without AD overhead via factorized batched contractions:

$$K_{e, a U + i, b U + k} = \sum_{j,l} C_{i j k l} \left(\sum_q \frac{\partial \phi_a}{\partial x_j} \frac{\partial \phi_b}{\partial x_l} \text{JxW}_{e,q}\right) + M_{ik} \sum_q \phi_a \phi_b \text{JxW}_{e,q}.$$

For nonlinear or custom models returning `material_tangent = None`, element tangents are computed automatically on GPU via `jax.vmap(jax.jacfwd(...))`. Element matrices scatter-add into a precomputed `int32` CSR sparsity pattern in a single fused GPU kernel (`femx.fem.sparse.assemble_csr_data`), producing a `jetsci.jax_linear.CSRMatrix` whose matrix-vector products execute via coalesced ELLPACK kernels or cuSPARSE-backed `jax.experimental.sparse.BCSR`.

## 4. Boundary Conditions & Constraint Elimination

### Symmetric Dirichlet Elimination

Given constrained DOF mask $m$ and prescribed values $g_D$ (zero on free DOFs), linear systems undergo $O(\text{nnz})$ symmetric elimination on GPU:

$$K_{\text{bc}} = (I - P_D) K (I - P_D) + P_D, \qquad b_{\text{mod}} = (I - P_D)(b - K g_D) + g_D,$$

preserving symmetry and positive-definiteness for Preconditioned Conjugate Gradient (PCG).

### Periodic & Multi-Point Constraints

Linear constraints (combining Dirichlet BCs, `PeriodicBC`, and `MultiPointConstraint`) are consolidated in `float64` via Gaussian substitution into the affine parameterization

$$u = T \hat{u} + g,$$

yielding the symmetric reduced system $(T^T K T)\hat{u} = T^T (b - K g)$ (and $T^T R(T \hat{u} + g) = 0$ for nonlinear problems). For CSR operators inside `jax.jit` and `jax.grad`, `ConstraintReductionPlan` precomputes static `int32` gather/scatter index maps once so $K_{\text{red}} = T^T K T$ and reduced diagonals assemble in pure JAX on GPU without CPU SciPy round-trips or dense $O(N^2)$ intermediates.

## 5. Preconditioners, Nonlinear Solves & Implicit Differentiation (`jetsci`)

All linear solvers, nonlinear solvers, and preconditioners used by `femx` are provided by `jetsci` (`jetsci.jax_linear` and `jetsci.jax_newton_raph`); `femx` itself contains no solver implementations.

- **Preconditioners** (`jetsci.jax_linear`): `JacobiPreconditioner`, `BlockJacobiPreconditioner` (closed-form batched $2\times 2$/$3\times 3$ nodal inverses with roller-BC masking), `ChebyshevPreconditioner` (Lanczos spectral-radius estimation + SPD Chebyshev polynomial, 100% on-device), and `SmoothedAggregationAMG` + Symbolic-Numeric `AMGSymbolicHierarchy` (static graph aggregation/prolongator sparsity paired with pure-JAX `build_amg(K_bc, constrained_mask=...)`, symmetric SPD V-cycle running 100% on GPU inside top-level `jax.jit` and AD).
- **Linear Solvers** (`jetsci.jax_linear`): `solve_cg`, right-preconditioned restarted `solve_gmres`, `solve_direct`, and `solve_linear`.
- **Nonlinear Newton-Raphson** (`jetsci.jax_newton_raph.newton_solve`): Projects initial guess onto Dirichlet values before step 0, defines a symmetric-Jacobian masked residual $R_{\text{bc}}(u, p)$ using $u_{\text{eff}} = \text{where}(m, g_D, u)$, and applies Armijo backtracking with an explicit IEEE-754 `NaN`/`Inf` guard so inverted trial states ($\det F \le 0$) are always rejected.
- **Automatic Differentiation** (`jetsci.jax_linear` & `jetsci.jax_newton_raph`):
  - Linear Krylov solvers wrap `jax.lax.custom_linear_solve` (symmetric for CG; with explicit `transpose_solve` for GMRES).
  - Nonlinear solves implement the Implicit Function Theorem via `@jax.custom_jvp` + `jax.lax.custom_linear_solve`, solving $J_u \dot{u} = -J_p \dot{p}$ at the converged root $u^*$ so both `jax.jacfwd` and `jax.grad` compute exact sensitivities without differentiating through Newton iterations.

## 6. Derived Quantity Post-Processing

Every derived quantity evaluates at quadrature points as a `FieldOutput` (storing per-batch `block_values`, `block_coords`, and `block_JxW` across `space.batches`, with `quadrature_values` / `JxW` aliases on single-shape spaces) supporting:

1. **Quadrature-point values**: exact Gauss-point evaluation (`block_values`, or `quadrature_values` on single-shape spaces) and quadrature $L^2(\Omega)$ error norms (`l2_error`).
2. **Volume-weighted cell averages**: $\bar{q}_e = \frac{\sum_q q_{e,q} \text{JxW}_{e,q}}{\sum_q \text{JxW}_{e,q}}$ (`cell_values`).
3. **Nodal projection** (`nodal_values(method=...)`):
   - `"lumped_l2"`: row-sum lumped mass projection $\hat{q}_I = \frac{\sum_{e,q} \phi_{q,a} q_{e,q} \text{JxW}_{e,q}}{\sum_{e,q} \phi_{q,a} \text{JxW}_{e,q}}$ whenever all nodal lumped masses are strictly positive (linear elements and tensor-product Q2 quads/hexes). On quadratic simplex elements (P2 triangles and P2 tetrahedra), corner basis functions integrate to zero ($\int_{\hat{T}} \phi_a\, dA = 0$) or negative values ($\int_{\hat{K}} \phi_a\, dV = -1/120 < 0$), so row-sum mass lumping is singular/indefinite; `"lumped_l2"` automatically delegates to `"consistent_l2"` on such spaces (`not space.has_positive_lumped_mass`).
   - `"consistent_l2"`: solves the global scalar consistent mass system $M \hat{q} = b$ per tensor component in parallel via `jax.vmap` + matrix-free batched element mass matvecs + Jacobi-PCG preconditioned by the strictly positive consistent mass diagonal $M_{II} = \sum_{e,q} \phi_{q,a}^2 \text{JxW}_{e,q} > 0$ on GPU.

## 7. Non-Conforming $hp$-Refinement & Hanging-Node Continuity

On non-conforming $h$-refined, $p$-heterogeneous (`Mesh.with_cell_degrees`), or mixed-shape (`TRIANGLE+QUAD`, `TETRAHEDRON+HEXAHEDRON`) meshes (`AdaptiveMesh`), element-local polynomial spaces ($p_K \ge 1$) initially span a broken space $\prod_{K \in \mathcal{T}_h} [\mathcal{P}_{p_K}(\hat{K}) \circ F_K^{-1}]^U$. `build_hp_constraints` (`src/femx/fem/hanging.py`) restores exact global $H^1(\Omega)$ conformity via three algebraic steps:

1. **Minimum-Degree Rule with Sub-Entity Dominance**: On every root edge $E$ and 3D root face $F$, the effective trace degree is $p_{\text{eff}}(E) = \min_{K' \supset E'} p_{K'}$ across all cells sharing $E$ or any refined descendant sub-entity $E' \subset E$.
2. **Hierarchical Bubble Restriction ($p_c > p_{\text{eff}}$)**: When a coarse entity's degree $p_c$ exceeds $p_{\text{eff}}$, modal components of degree $> p_{\text{eff}}$ along that entity are eliminated via complete-pivoting RREF over interior entity nodes ($\mathbf{H}_{\text{int}}\mathbf{u}_I + \mathbf{H}_{\text{bnd}}\mathbf{u}_B = \mathbf{0}$).
3. **Isoparametric Master-to-Slave Prolongation**: Every hanging/slave node $\mathbf{x}_s$ on a refined child entity is mapped into the root master entity's reference coordinates $\boldsymbol{\xi}_s = F_{\text{master}}^{-1}(\mathbf{x}_s)$ and constrained via $u_s = \sum_m \varphi_m^{(p_c)}(\boldsymbol{\xi}_s) u_m$, yielding the global prolongation $\mathbf{u} = \mathbf{T}\hat{\mathbf{u}} + \mathbf{g}$ assembled on GPU by `ConstraintReductionPlan`.

## 8. Shifted Partition-of-Unity XFEM, Hansbo Nitsche Interfaces, & Evolving Cohesive Cracks

### Shifted PU Enrichment & Conditioning Guards
Given level-set geometry $\phi(\mathbf{x})$ (and crack-front coordinate $\psi(\mathbf{x})$ with open crack $\phi = 0, \psi \le 0$), `XFEMSpace` enriches standard nodal shape functions $N_I(\mathbf{x})$ with Kronecker-shifted modes:

$$u_h(\mathbf{x}) = \sum_{I} N_I(\mathbf{x}) u_I + \sum_{k, I \in \mathcal{I}_k, m} N_I(\mathbf{x})\big(\Psi_{k,m}(\mathbf{x}) - \Psi_{k,m}(\mathbf{x}_I)\big) a_{I,k,m}.$$

Built-in enrichments include normalized strong-jump `HeavisideEnrichment` ($\frac{1}{2}(H(\phi(\mathbf{x})) - H(\phi(\mathbf{x}_I)))$), Moës–Belytschko cohesive crack-front `CohesiveHeavisideEnrichment` (enriching only nodes strictly behind the front $\psi(\mathbf{x}_I) < -\text{snap\_tol}\cdot h_I$ so $\llbracket \mathbf{u}_h \rrbracket(\psi \ge 0) \equiv \mathbf{0}$), weak-kink `RidgeEnrichment` (`mode="moes"` vanishing identically on uncut cells for all $p \ge 1$, and Fries ramp-cutoff `mode="abs"`), and 4-mode Westergaard `CrackTipBranchEnrichment`. Ill-conditioned sliver DOFs are pruned via sub-volume ratio checks $\min(\mu_I^-, \mu_I^+)/(\mu_I^- + \mu_I^+) \ge \text{support\_tol}$ and orthogonalized $H^1 + L^2$ Gram Schur ratios $\rho_{I,m} = (g_{ee} - g_{es}^2/g_{ss})/g_{ss} \ge \text{support\_tol}$.

### Annavarapu–Hansbo Nitsche & Stateful Cohesive Jump Virtual Work
- **Unfitted Material/Jump Interfaces (`InterfaceJumpContribution`, `NitscheInterfaceContribution`)**: Weight interface tractions by $\kappa_s = (|K^s|/c_s) / (|K^-|/c_- + |K^+|/c_+)$ and effective penalty $\gamma_h = \gamma \bar{c} p^2 \max(|\Gamma \cap K|/|K|, |K|^{-1/D})$, ensuring uniform coercivity and conditioning regardless of sliver cut ratios or modulus contrast $c_+/c_-$.
- **Evolving Cohesive Cracks (`XFEMCohesiveContribution`, `EvolvingCohesiveCrackProblem`)**: Evaluate local separation $\boldsymbol{\delta}_{\text{loc}} = \mathbf{R}\llbracket \mathbf{u}_h \rrbracket$ in local crack triad $\mathbf{R} \in SO(D)$ on clipped `InterfaceQuadrature`, contributing internal virtual work
  $$\delta\Pi_{\text{coh}} = \int_{\Gamma_c} \llbracket \delta\mathbf{u}_h \rrbracket \cdot \mathbf{R}^\top \mathbf{t}_{\text{loc}}\big(\mathbf{R}\llbracket \mathbf{u}_h \rrbracket, \mathbf{s}_{\text{coh}}\big)\, d\Gamma$$
  and exact rotated $D \times D$ tangent $(\mathbf{K}_{\text{coh},e})_{ai,bk} = \sum_q \Delta\Phi_{e,q,a} (\mathbf{R}^\top \mathbf{D}_{\text{loc}} \mathbf{R})_{e,q,ik} \Delta\Phi_{e,q,b}\,\mathrm{dsW}_{e,q}$. Under multi-step loading, `EvolvingCrack2D` and `EvolvingCrack3D` remain strictly stationary while front cohesive opening $\delta_{\text{front}} < \delta_{\text{crit}}$ and extend $\Gamma_c$ across elements when $\delta_{\text{front}} \ge \delta_{\text{crit}}$.

## 9. Bound-Preserving Quadrature State Projection

Across $h$-refinement, $p$-adaptation, $h$-coarsening, and XFEM cut-quadrature updates, `transfer_state`, `transfer_xfem_state`, and `transfer_distributed_state` map active source quadrature states $\{(\boldsymbol{\xi}_q^{\text{src}}, w_q^{\text{src}}, \mathbf{s}_q^{\text{src}})\}_{q=1}^{Q_{\text{act}}}$ ($w_q^{\text{src}} = \mathrm{JxW}_q^{\text{src}} > 0$, side-isolated by `side_sign` across cut interfaces) onto target quadrature points $\{\boldsymbol{\xi}_{q'}^{\text{dst}}\}$ in three steps:

1. **Condition-Guarded Weighted $L^2(\hat{K})$ Reconstruction**: Solve $\hat{\mathbf{s}} = \mathbf{G}^+ \boldsymbol{\Phi}(\boldsymbol{\xi}^{\text{src}})^\top (\mathbf{w}^{\text{src}} \odot \mathbf{s}^{\text{src}})$ where $\mathbf{G} = \boldsymbol{\Phi}^\top \operatorname{diag}(\mathbf{w}^{\text{src}}) \boldsymbol{\Phi}$, cascading polynomial degree $p_{\text{rec}} \to 1 \to 0$ whenever $Q_{\text{act}} < N_b(p_{\text{rec}})$ or $\sigma_{\min}(\mathbf{G})/\sigma_{\max}(\mathbf{G}) < 10^{-10}$, and evaluate $\mathbf{s}_{\text{poly}}(\boldsymbol{\xi}^{\text{dst}}) = \boldsymbol{\Phi}(\boldsymbol{\xi}^{\text{dst}})\hat{\mathbf{s}}$.
2. **Convex Mean-Preserving Limiter**: Around the source volume-weighted cell mean $\bar{s}_m = (\sum_q w_q^{\text{src}} s_{q,m}^{\text{src}})/(\sum_q w_q^{\text{src}})$, scale polynomial deviations $\Delta_{q',m} = s_{\text{poly},q',m} - \bar{s}_m$ by the maximal Barth–Jespersen / Zhang–Shu slope factor $\theta_m \in [0, 1]$ keeping $\tilde{s}_{q',m} = \operatorname{clip}(\bar{s}_m + \theta_m \Delta_{q',m},\; s_{m,\min},\; s_{m,\max})$ inside $[s_{m,\min}, s_{m,\max}]$. This reproduces constant and in-hull linear states exactly, guarantees the discrete local maximum principle ($d \in [0, d_{\max}]$, $\bar{\varepsilon}^p \ge 0$), and conserves cell integrals $\int_K \tilde{s}_m\, d\Omega = \int_K s_m^{\text{src}}\, d\Omega$ on affine elements.
3. **Constitutive Invariant Sanitization**: Invoke `physics.sanitize_projected_state(state_new, params)` (and `law.sanitize_projected_state` on cohesive laws) to restore nonlinear multi-component invariants (zero plastic volume change in `OrthotropicPlasticity`, zero fiber-axis plastic strain in `SunChenCompositePlasticity`, $\kappa$–$d$ monotonicity, and unlatched zero-sentinel protection in `ChennieMatrixDamage`) prior to subsequent Newton–Raphson equilibrium iterations.
