# `femx` Architecture Assessment, Branch Audit, & Production API Guide

This document records the comprehensive engineering assessment of `femx` (`0.2.0`), the technical audit and unification of unmerged research branches, the architectural improvements introduced for production multi-physics and machine-learned finite element workflows, and single-GPU memory/scaling guidelines.

---

## 1. Baseline Architecture & Strict `jetsci` Solver Boundary

### 1.1 Baseline `femx` (`main` @ `2081a1e`)
At baseline (`main` @ `2081a1e`), `femx` established a clean, from-first-principles, `float64` GPU-accelerated finite element stack organized into five core layers:
- **`femx.reference`**: 1D/2D/3D linear and quadratic Lagrange reference elements (`INTERVAL`, `TRIANGLE`, `QUAD`, `TETRAHEDRON`, `HEXAHEDRON`, degrees 1 & 2) and positive-weight Gauss–Legendre / Duffy–Jacobi quadrature rules.
- **`femx.mesh`**: Immutable `Mesh` container with named physical region tags (`cell_tags`, `region_names`), boundary facet tags (`facet_tags`, `boundary_names`), uniform refinement, degree elevation (`to_quadratic`), structured generators, and Gmsh/Exodus/VTU I/O.
- **`femx.fem`**: Precomputed `ElementGeometry` and `FacetGeometry`, `FunctionSpace`, `int32` GPU CSR `SparsityPattern` with single-kernel scatter-add assembly, `DirichletBC` ($O(\mathrm{nnz})$ symmetric elimination), `NeumannBC`, `PeriodicBC` and `MultiPointConstraint` (`ConstraintSystem` null-space reduction $\mathbf{u} = \mathbf{T}\hat{\mathbf{u}} + \mathbf{g}$), and `FieldOutput` with region-discontinuous $L^2$ projections (`by_region=True`, `element_nodal_values`).
- **`femx.physics`**: Abstract `PhysicsModel` and `DerivedQuantitySpec` protocol, `LinearElasticity` (isotropic & orthotropic), `Hyperelasticity` (compressible Neo-Hookean & St. Venant–Kirchhoff), `HeatDiffusion`, Hill 1948 `OrthotropicPlasticity`, and multi-subdomain `RegionPhysics`.
- **`femx.problem`**: Physics-agnostic `Problem`, `SolverConfig`, and `Solution` with forward/reverse Implicit Function Theorem (IFT) automatic differentiation (`differentiable_solve`, `differentiable_step`).

### 1.2 Strict `jetsci` (`feat/picard-solver` @ `f266325`) Solver Boundary
A foundational architectural invariant of `femx` (enforced statically by `tests/test_multiphysics_architecture.py::test_no_solvers_remain_in_femx_ast_audit` and `test_core_fea_has_zero_physics_specific_references`) is **100% delegation of linear/nonlinear solvers and preconditioners to `jetsci`**:
- **Zero solver or preconditioner definitions in `src/femx/`**: `src/femx/` defines zero Krylov solvers, direct solvers, Newton/Picard loops, or `*Preconditioner` classes, and makes zero calls to `.linalg.solve`, `cho_factor`, `cho_solve`, `custom_linear_solve`, `jax.scipy.sparse.linalg`, or `scipy.sparse.linalg`.
- **Zero external FEA/ML frameworks in `src/femx/`**: All reference elements, neural basis/constitutive/cohesive networks, return-mapping kernels, and spatial-hash contact algorithms are implemented in pure JAX + NumPy (`float64` precision enabled at import, `int32` device indices), with zero imports of `flax`, `jaxopt`, `cupy`, `numba`, `basix`, `libigl`, or `petsc4py`.
- **`jetsci` primitives consumed by `femx`**:
  - `jetsci.jax_linear`: `CSRMatrix` (ELLPACK + BCSR GPU matvec), `JacobiPreconditioner`, `BlockJacobiPreconditioner`, `ChebyshevPreconditioner`, `SmoothedAggregationAMG`, `build_jax_preconditioner`, `solve_cg`, `solve_gmres`, `solve_direct`, `solve_batched_direct` (used for batched element-local Schur static condensation), and `solve_linear`.
  - `jetsci.jax_newton_raph`: `newton_solve`, `NonlinearSolverConfig`, `NonlinearSolveInfo`, `picard_solve`, and `PicardSolverConfig` — both equipped with `@jax.custom_jvp` IFT rules supporting `jax.jacfwd` and `jax.grad` for symmetric (PCG) and non-symmetric (GMRES + transpose adjoint) tangent operators.
- **Core FEA physics neutrality**: `src/femx/fem/*.py` and `src/femx/problem.py` contain zero imports, symbol names, or attribute references to concrete physics models (`LinearElasticity`, `HeatDiffusion`, `Hyperelasticity`, etc.).

### 1.3 Baseline Bottlenecks & Gaps Identified on `main` @ `2081a1e`
1. **Volumetric-only `ElementGeometry`**: `compute_element_geometry` required `vertices.shape[1] == ref_element.parametric_dim`, blocking embedded 1D structural beams/trusses in 2D/3D and 2D surface interfaces in 3D even though `Mesh` supported `dim >= topological_dim`.
2. **Matrix-free preconditioner memory spike**: Extracting `(V, U, U)` nodal diagonal blocks for matrix-free `BlockJacobiPreconditioner` materialized full `(E, N*U, N*U)` element stiffness arrays (`1.21 GiB` transient allocation at $64^3$ `Hex8`, exceeding 50% VRAM budgets when combined with XLA buffers).
3. **Single-mesh topology in `Problem`**: `Problem` lacked an abstraction for auxiliary interface or contact element blocks (`CohesiveInterface`, `JaxHashContactContribution`) with distinct connectivities and internal history states, as well as dynamic sparsity rebuilding when contact pairs change.
4. **Missing continuation & initialization hooks**: `Problem` lacked built-in multi-step continuation (`solve_load_steps`) and pluggable kinematically admissible solver initializers (`SolverInitializer`).

---

## 2. Technical Audit of Unmerged Repository Branches

### 2.1 `feat/ml-basis-petrov-galerkin` (`167fb00`)
- **Capabilities**: Branched from `90c665f` (prior to `RegionPhysics` and stateful `OrthotropicPlasticity` on `main`), introducing `src/femx/reference/basis.py` (`TrialBasis`, `LagrangeBasis`, `HierarchicalTestBasis`, `BubbleMLPBasis`, `PartitionOfUnityMLPBasis`, `CustomTrialBasis`, and `validate_learned_basis`), Petrov–Galerkin assembly, element-local Schur static condensation of interior bubble modes via `jetsci.jax_linear.solve_batched_direct`, `picard_solve` routing for solution-dependent bases, and `differentiable_solve(wrt="basis" | "both")`.
- **Integration & Production Enhancements**:
  - Unified Petrov–Galerkin assembly cleanly with `RegionPhysics` subdomain block dispatch and stateful internal-variable threading (`state`, `differentiable_step`), preserving discontinuous `FieldOutput` post-processing from `main`.
  - Enforced strict $C^2$ raw-network Hessian validation in `validate_learned_basis` (`max ||d^2 eval_raw_network / d xi^2||_F > hessian_tol`), catching ReLU/piecewise-linear or zero-initialized networks even when multiplied by polynomial bubbles.
  - Added `MockLearnedBasis` (`quadratic_bubble` and `from_analytical`) returning $\theta \, b_{\mathrm{ref}}(\boldsymbol{\xi})$ directly in `eval_raw_network` without double-multiplying by $b_{\mathrm{ref}}$ in `eval_point`, reproducing the exact $P_2$ polynomial finite element solution on a coarse $P_1$ mesh to machine precision ($\le 10^{-12}$).

### 2.2 `origin/chennie` (`3221319`) & `origin/revert-7-chennie` (`532d980`)
- **Historical Context**: Written against the legacy `fe_jax` package layout, `origin/chennie` implemented coupled polymer-matrix continuum damage and plasticity (`dmg_eqs_vmap.py`, `linear_elasticity_dmg.py`, `linear_elasticity_dmg_resolved.py`). PR #7 was reverted in `532d980` solely because the commit accidentally bundled a vendored copy of `src/jetsci/` and $>1.1\text{M}$ lines of `.vtk` mesh artifacts — not due to mathematical defects.
- **Constitutive & Event-Resolved AD Formulation**:
  - Models epoxy matrices with paraboloidal/Raghava pressure-sensitive yield and damage criteria ($6 J_2 + 2 I_1 (c - t) - 2 c t > 0$), Simo–Ju exponential-linear damage evolution $G(\tau) = 1 - \frac{\tau_0}{\tau}(1 - A) - A \exp(B(\tau_0 - \tau))$, Duvaut–Lions viscous regularization $\mu_{\mathrm{visc}}\Delta t$, and Ramberg–Osgood power-law hardening.
  - **Key AD Insight**: In multi-step `jax.lax.scan` load histories, hard step switching (`jax.lax.cond(crit > 0, ...)`) treats an entire load increment as 0% or 100% active. When a material parameter perturbs the onset time across a discrete step boundary, forward stresses jump discontinuously and `jax.jacfwd`/`jax.grad` miss the threshold-crossing Dirac contribution.
  - **Quadratic Crossing-Time Resolution**: `linear_elasticity_dmg_resolved.py` fits a 3-point quadratic interpolant through `(prev2, prev, curr)` criterion values to solve the exact intra-step root $s^* \in [0, 1]$, weights the active update by $(1 - s^*)$, and latches the onset thresholds $(\tau_0, \sigma_{vM,0})$ at the interpolated crossing state.
- **Integration & Generalization (`ChennieMatrixDamage`)**:
  - Ported cleanly to `src/femx/physics/damage.py` with both `event_resolved=True` (default, AD-safe double-`jnp.where` root guards) and `event_resolved=False` (for direct plain-vs-resolved AD comparison), generalized from 2D plane strain to 2D `plane_strain`/`plane_stress` and full `3d` without `jnp.linalg.inv` bottlenecks, and equipped with `rollout_strain_path` + post-commit `sol.state` derived evaluators.

### 2.3 `origin/nathan/beams` (`146d4fe`), `origin/keith/fiber_mechanics` (`3df17d0`), & Constraint Branches
- **Constraint Branches (`keith/mpcs`, `periodic_bcs`)**: Already cleanly integrated on `main` @ `2081a1e` via `MultiPointConstraint`, `PeriodicBC`, and `ConstraintSystem`.
- **Structural Beams & Trusses**: `origin/nathan/beams` and `origin/keith/fiber_mechanics` (built on legacy `fe_jax`) provided 2-node 3D Euler–Bernoulli + torsion beams (`compute_frozen_frame_triad`, Bhamidipati cubic Hermite quadrature + deformed-chord Green–Lagrange axial force), 2-node nonlinear trusses, fiber/tow geometry generators (`hex_pack`, `create_fiber_bundle`), pure-JAX spatial-hash contact (`jax_hash_contact.py`), and architecture decision records **ADR-0001** (gap-parameterized contact laws acting on surface clearance $g = L_{\mathrm{cur}} - (r_i + r_j)$ scaled by $d_{\mathrm{contact}} = 2\min(r_i, r_j)$) and **ADR-0002** (smooth $C^1$ halo transition for Newton–Raphson conditioning).
- **Integration & Production Enhancements (`src/femx/fiber/`)**:
  - Added variational 3D geodesic corotational beam formulation (`Beam3DPhysics(..., formulation="corotational")`) computing internal nodal forces/moments as the exact gradient $\mathbf{r}_e = \nabla_{\mathbf{u}_e}\Pi_e$ of a scalar corotational element energy (with Crisfield neutral-axis bowing correction and optional Timoshenko shear factor `kappa_shear`), guaranteeing strictly symmetric tangents ($\mathbf{K}_e = \mathbf{K}_e^\top$, `is_symmetric=True`) and accurate $>240^\circ$ elastica roll-up alongside `"linear"` and `"bhamidipati"` formulations.
  - Productionized `jax_hash_contact_batch` by removing debug print statements and fixing `compute_dynamic_batch_params` to scale proportionally with `bytes_limit` on 6 GiB GPUs (eliminating a legacy hardcoded 2 GiB subtraction that underflowed under 45% VRAM caps and handling CPU `memory_stats() -> None` gracefully).
  - Integrated contact directly into `Problem` via `JaxHashContactContribution(ElementContribution)` (supporting both 3-DOF truss nodes and 6-DOF beam nodes) and `solve_fiber_contact_bvp`.

---

## 3. Production API & Core Architectural Improvements

### 3.1 Manifold-Aware `ElementGeometry` ($P \le D$) & Element-Kernel Seam
- **`compute_element_geometry` (`src/femx/fem/geometry.py`)**: Generalized to arbitrary topological dimension $P = \mathrm{parametric\_dim} \le D = \mathrm{dim}$:
  - Volumetric elements ($P = D$): exact closed-form signed $\det\mathbf{J}$ and $\mathbf{J}^{-1}$ with strict inverted-element check ($\min\det\mathbf{J} \le 0 \implies \mathrm{ValueError}$).
  - Embedded curves and surfaces ($P < D$): computes metric tensor $\mathbf{G} = \mathbf{J}\mathbf{J}^\top \in \mathbb{R}^{P\times P}$, $\det_J = \sqrt{\det\mathbf{G}}$ (arc-length / surface Jacobian), and Moore–Penrose pseudoinverse $\mathbf{J}^+ = \mathbf{J}^\top \mathbf{G}^{-1} \in \mathbb{R}^{D\times P}$ producing tangential physical gradients `dphi_dx` of shape `(E, Q, N, D)`.
- **`uses_element_kernel` (`src/femx/physics/base.py`)**: Allows structural models with rotational DOFs (`Beam3DPhysics`, `TrussPhysics`) to supply `element_residual`, optional analytical `element_stiffness`, and `evaluate_element_derived` while sharing 100% of `FunctionSpace`, `Problem`, `ConstraintSystem`, `Solution`, and `FieldOutput`.

### 3.2 `ElementContribution` & Fused Multi-Block Sparsity
- **`ElementContribution` (`src/femx/fem/assembly.py`)** and **`build_coupled_sparsity_pattern` (`src/femx/fem/sparse.py`)**: Precomputes a unified `SparsityPattern` across bulk elements and arbitrary auxiliary element blocks (`CohesiveInterface`, `JaxHashContactContribution`) so `assemble_csr_data` scatters `[K_bulk.ravel(), *(K_c.ravel())]` into a single GPU `CSRMatrix` in one kernel launch.
- **`Problem.rebuild_sparsity()`**: Recomputes coupled CSR sparsity and invalidates stale JIT/operator caches whenever dynamic contact candidate pairs update between load increments.
- **Matrix-free coupling**: `make_matrix_free_operator` and `assemble_nodal_diagonal_blocks` include auxiliary `contributions` seamlessly in `operator="matrix_free"` solves.

### 3.3 $>50\times$ Memory-Lean Matrix-Free Nodal Diagonal Blocks
- **`assemble_nodal_diagonal_blocks` (`src/femx/fem/assembly.py`)**: When `C = physics.material_tangent(x_q, params)` is available (`not physics.is_stateful` and `not space.is_petrov_galerkin`), computes `(V, U, U)` nodal diagonal blocks directly via the node-diagonal contraction $a = b$:
  $$D_{e,a,i,k} = \sum_{q,j,l} C_{e,q,i,j,k,l}\,\frac{\partial \phi_a}{\partial x_j}(\boldsymbol{\xi}_q)\frac{\partial \phi_a}{\partial x_l}(\boldsymbol{\xi}_q)\,\mathrm{JxW}_{e,q}$$
  scattering `(E, N, U, U)` (`18 MiB` at $64^3$ `Hex8`) instead of allocating `(E, N*U, N*U)` (`1,210 MiB` at $64^3$ `Hex8`) — a **$64\times$ reduction** in preconditioner assembly memory for 3D `Hex8` elasticity!

### 3.4 Symmetry Routing, Continuation, & Post-Commit State Invariants
- **Coupled `Problem` flags**: `effective_is_linear`, `effective_is_symmetric`, and `effective_is_stateful` inspect `physics`, `space`, and all `contributions`. Models with non-symmetric or strain-softening tangents (`CompositeContinuumDamage`, `IsotropicContinuumDamage`, non-associative `TsaiWuPlasticity(associative=False)`, `BilinearCohesiveLaw`, `CohesiveInterface`, `MLConstitutiveModel.from_stress_map`) set `is_symmetric = False`, automatically routing $>512$-DOF linear/tangent solves to `jetsci`'s `solve_gmres` and transpose adjoint IFT differentiation.
- **Post-commit `sol.state` invariant**: `sol.state` and `sol.contrib_states` store already-committed end-of-step `state_new`. All stateful `derived_quantities()` evaluators and `CohesiveInterface.evaluate_fields` read committed state directly when `state is not None`, never advancing history or viscous variables a second time during post-processing.
- **Multi-step continuation & multi-target AD**: `Problem.solve_load_steps(...)` threads `(u_flat, state, contrib_states)` across load increments, while `Problem.differentiable_solve(wrt="physics" | "basis" | "both" | "contributions" | "all")` differentiates cleanly wrt any subset of parameters.

### 3.5 Summary of New Public Modules & Top-Level Exports (`import femx as fx`)

| Subpackage | Exported Classes & Functions | Purpose |
| :--- | :--- | :--- |
| `femx.reference` | `TrialBasis`, `LagrangeBasis`, `HierarchicalTestBasis`, `BubbleMLPBasis`, `PartitionOfUnityMLPBasis`, `CustomTrialBasis`, `MockLearnedBasis`, `BasisValidationReport`, `validate_learned_basis` | Learned $C^2$ neural/analytical bases, Petrov–Galerkin test spaces, & Hessian/PU validation |
| `femx.fem` | `ElementContribution` (+ `build_coupled_sparsity_pattern`, `assemble_nodal_diagonal_blocks`) | Auxiliary interface/contact element coupling & memory-lean matrix-free preconditioner blocks |
| `femx.physics` | `evaluate_spatial_field`, `simp_penalized_modulus`, `halpin_tsai_orthotropic`, `HeterogeneousPhysics`, `SunChenCompositePlasticity`, `TsaiWuPlasticity`, `ChennieMatrixDamage`, `CompositeContinuumDamage`, `IsotropicContinuumDamage` | Differentiable spatial fields, Halpin–Tsai/SIMP micromechanics, PMC plasticity, & event-resolved/Hashin/Simo–Ju continuum damage |
| `femx.ml` | `MLConstitutiveModel`, `MockMLConstitutiveModel`, `init_strain_energy_mlp`, `SolverInitializer`, `MLSolverInitializer`, `MockMLSolverInitializer` | Pure-JAX ICNN/stress/stateful neural constitutive laws & physics-informed/surrogate solver initializers |
| `femx.cohesive` | `TractionSeparationLaw`, `BilinearCohesiveLaw`, `ExponentialCohesiveLaw`, `TrapezoidalCohesiveLaw`, `MLTractionSeparationLaw`, `MockMLTractionSeparationLaw`, `CohesiveInterface`, `insert_cohesive_interface` | 2D/3D zero-thickness cohesive zone elements, mesh interface splitting, & standard/ML TSLs |
| `femx.fiber` | `TrussPhysics`, `BeamDof`, `BeamSection`, `Beam3DPhysics`, `ContactCapacityError`, `jax_hash_contact_batch`, `jax_hash_search`, `JaxHashContactContribution`, `solve_fiber_contact_bvp`, `FiberBundleMesh`, `create_straight_fiber`, `create_fiber_bundle`, `create_crossed_fibers`, `hex_pack` | 1D/2D/3D nonlinear trusses, 3D corotational/Bhamidipati/Timoshenko beams, tow generators, & pure-JAX GPU spatial-hash contact |

---

## 4. Single-GPU Memory Budgeting & Large-Mesh Scaling Guidelines

### 4.1 Assembled CSR vs Matrix-Free Operator Selection
On a single 6,144 MiB GPU (e.g. NVIDIA RTX A3000) in `float64`:
- **`operator="csr"` (Assembled CSR + ELLPACK/AMG/Block-Jacobi)**:
  - Best for **1D/2D problems**, **3D fiber/beam/truss networks** (where average node degree is small, e.g. `155k` DOFs requires $< 60\ \mathrm{MiB}$ CSR storage), **moderate 3D continuum meshes up to $\sim 40^3$ `Hex8` (`206,763` DOFs)**, and multi-load-case solves (`reuse_operator=True`).
  - Above $\sim 44^3$ `Hex8` in 3D elasticity, `(E, 24, 24)` element stiffness + CSR/ELLPACK buffers exceed 3–4 GiB.
- **`operator="matrix_free"` (JVP / Quadrature Action + Lean `BlockJacobiPreconditioner`)**:
  - Best for **large 3D continuum elasticity and finite-strain hyperelasticity ($150\text{k}$–$1\text{M}+$ DOFs)**.
  - Avoids allocating `(E, 24, 24)` and CSR/ELLPACK index/value arrays altogether, solving $64^3$ `Hex8` (`823,875` `float64` DOFs, `262,144` elements) comfortably inside `< 2.5 GiB` peak JAX VRAM.

### 4.2 Shared-GPU Hygiene vs Isolated-Process Scaling
- **Routine tests & gallery examples (`01`–`10`)**: Run with `XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45` to cap device memory below 50% VRAM.
- **Large-mesh scaling (`examples/11_large_mesh_gpu_scaling/run_scaling.py`)**: Because XLA caches compiled device executables and allocator pools per process, running multiple large 3D resolutions inside one Python process accumulates cached compilation memory. Spawning each mesh resolution sequentially in a **fresh isolated subprocess** (`subprocess.run`) with `XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.92` allows every benchmark full access to GPU RAM and guarantees 100% VRAM reclamation upon subprocess exit.

### 4.3 Measured Single-GPU Scaling Summary (NVIDIA RTX A3000, 6,144 MiB VRAM, `float64`)

Full reproducible scripts and JSON telemetry live in `examples/11_large_mesh_gpu_scaling/`:

- **3D Halpin–Tsai Steered Orthotropic Composite (`Hex8`)**:
  - `operator="csr"` (ELLPACK Block-Jacobi PCG): $16^3$ (`14,739` DOFs, `0.135 s`, `170.5 MiB`) $\to$ $28^3$ (`73,167` DOFs, `0.949 s`, `821.0 MiB`) $\to$ $40^3$ (`206,763` DOFs, `3.723 s`, `2,340.5 MiB`).
  - `operator="matrix_free"` (Lean Nodal-Block PCG): $20^3$ (`27,783` DOFs, `0.713 s`, `154.5 MiB`) $\to$ $36^3$ (`151,959` DOFs, `7.437 s`, `663.0 MiB`) $\to$ $52^3$ (`446,631` DOFs, `32.555 s`, `1,760.0 MiB`) $\to$ **$64^3$ (`823,875` DOFs, `74.669 s`, `3,209.1 MiB`)**.
- **3D Finite-Strain `MLConstitutiveModel` + `MockMLSolverInitializer` (`matrix_free` Newton–PCG)**:
  - Scales from $12^3$ (`6,591` DOFs, `5 -> 4` Newton iters, `133.6 MiB`) to **$36^3$ (`151,959` DOFs, `6 -> 4` Newton iters — 33.3% iteration reduction, `86.44 s -> 64.73 s` total wall-time reduction, `1,979.5 MiB` VRAM)**.
- **3D Hex-Packed Multi-Tow `Beam3DPhysics` + `jax_hash_contact_batch`**:
  - Scales from 37 fibers (`6,438` DOFs, `10.02 ms` hash search, `2,610` active contacts, `0.623 s`) to **721 wavy 3D fibers (`177,366` DOFs, `21.67 ms` GPU spatial-hash search over `249,744` candidate pairs & `84,264` active contact pairs, `6` Newton iterations in `53.66 s`, `2,361.7 MiB` VRAM)**.
