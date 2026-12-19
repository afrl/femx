# Theory and Implementation Details

## 1. Universal Tensor & Indexing Conventions

Throughout `femx`, batched element-quadrature arrays follow consistent index ordering:

- Primary field at quadrature points: `u_q` of shape `(E_b, Q_b, U)` per same-shape `ElementBatch` `b` in `FunctionSpace.batches` (simply `(E, Q, U)` on single-shape meshes), where `E_b` is the number of elements in batch `b`, `Q_b` is the number of quadrature points per element in batch `b`, and `U` is the number of field components.
- Physical field gradient: `grad_u_q` of shape `(E, Q, U, D)` with
  $$(\nabla u)_{e, q, i, j} = \frac{\partial u_i}{\partial x_j} = \sum_{a=0}^{N-1} u_{e, a, i} \frac{\partial \phi_a}{\partial x_j}(\xi_q),$$
  where component index `i` comes first and spatial derivative index `j` comes second.
- Node-interleaved global DOF numbering: $\text{dof}(v, i) = v \cdot U + i$, keeping nodal $U \times U$ blocks contiguous for block-Jacobi and smoothed-aggregation AMG.
- User spatial callables `fn(x)` (for BCs, body forces, interpolation, and analytical error norms) always receive a 2D array `x` of shape `(M, D)`.

## 2. General Multi-Physics Weak Form

Every `PhysicsModel` defines a local constitutive map

$$\big(r_u(u, \nabla u, x; p),\; r_{\nabla u}(u, \nabla u, x; p)\big) = \text{residual\_integrand}(u_q, \nabla u_q, x_q, p)$$

producing the element weak-form internal residual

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
