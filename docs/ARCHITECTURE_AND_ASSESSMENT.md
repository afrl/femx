# `femx` Architecture Assessment, Branch Audit, & Production API Guide

This document records the comprehensive engineering assessment of `femx` (`0.2.0`), the technical audit and unification of unmerged research branches, the architectural improvements introduced for production multi-physics and machine-learned finite element workflows, the restoration of bulk mixed-element grids and end-to-end top-level JAX JIT compilation, single-GPU memory/scaling guidelines, multi-rank distributed GPU domain decomposition (`femx.distributed`), and the Phase 1/Phase 2 adaptive ($hp$-AMR), unfitted (`femx.xfem`), changing-DoF reuse (`IncrementalProblem`), bound-preserving state projection, and evolving cohesive XFEM crack subsystems.

> **User & Practitioner Feature Guide:** For complete mathematical weak forms, physical constitutive/cohesive mesh-sizing rules, discrete XFEM vs. continuum damage-plasticity selection for polymer matrix composites, and the **Feature-Combination Compatibility Matrix**, see **[`docs/FEATURES_AND_LIMITATIONS.md`](FEATURES_AND_LIMITATIONS.md)**.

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
3. **Single-mesh topology in `Problem`**: `Problem` lacked an abstraction for auxiliary interface or contact element blocks (`ElementContribution`, e.g. `CohesiveInterface` or downstream `texmechx` contact contributions) with distinct connectivities and internal history states, as well as dynamic sparsity rebuilding (`rebuild_sparsity`) and $O(1)$-compiled boundary-condition updates (`update_bcs`).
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

### 2.3 Structural Beams & Trusses (`src/femx/physics/{truss,beam}.py`) & `texmechx` Layering
- **Constraint Branches (`keith/mpcs`, `periodic_bcs`)**: Cleanly integrated via `MultiPointConstraint`, `PeriodicBC`, and `ConstraintSystem`.
- **General 1D Structural Physics in `femx.physics`**:
  - `TrussPhysics` (`src/femx/physics/truss.py`): 1D/2D/3D 2-node axial structural truss elements supporting `"linear"`, `"engineering"`, `"green_lagrange"`, and `"logarithmic"` strain measures, `pre_strain`, exact symmetric geometric stiffness, and `axial_strain`/`axial_force`/`axial_stress`/`strain_energy` derived outputs.
  - `Beam3DPhysics` (`src/femx/physics/beam.py`): 2-node 6-DOF/node 3D structural beams (`BeamDof`, `BeamSection`, `beam_local_stiffness`, `compute_frozen_frame_triad`) supporting `"linear"` (Euler–Bernoulli and Timoshenko `kappa_shear`), `"bhamidipati"` (frozen-frame cubic Hermite quadrature + deformed-chord Green–Lagrange axial force), and variational geodesic `"corotational"` formulations ($\mathbf{r}_e = \nabla_{\mathbf{u}_e}\Pi_e$ with Crisfield neutral-axis bowing correction, guaranteeing strictly symmetric tangents $\mathbf{K}_e = \mathbf{K}_e^\top$ and accurate $>240^\circ$ elastica roll-up).
- **Clean Layering (`jetsci` $\to$ `femx` $\to$ `texmechx`)**:
  - Domain-specific textile and filament mechanics (VTMS `.fib`/`.fab`/`.bdb` I/O, tow/weave generators, spline refinement, VTK tube export, and GPU spatial-hash filament contact) live in the companion `texmechx` package layered cleanly on `femx`'s `ElementContribution`, `Problem.rebuild_sparsity()`, `Problem.update_bcs()`, `TrussPhysics`, and `Beam3DPhysics`.

---

## 3. Production API & Core Architectural Improvements

### 3.1 Manifold-Aware `ElementGeometry` ($P \le D$) & Element-Kernel Seam
- **`compute_element_geometry` (`src/femx/fem/geometry.py`)**: Generalized to arbitrary topological dimension $P = \mathrm{parametric\_dim} \le D = \mathrm{dim}$:
  - Volumetric elements ($P = D$): exact closed-form signed $\det\mathbf{J}$ and $\mathbf{J}^{-1}$ with strict inverted-element check ($\min\det\mathbf{J} \le 0 \implies \mathrm{ValueError}$).
  - Embedded curves and surfaces ($P < D$): computes metric tensor $\mathbf{G} = \mathbf{J}\mathbf{J}^\top \in \mathbb{R}^{P\times P}$, $\det_J = \sqrt{\det\mathbf{G}}$ (arc-length / surface Jacobian), and Moore–Penrose pseudoinverse $\mathbf{J}^+ = \mathbf{J}^\top \mathbf{G}^{-1} \in \mathbb{R}^{D\times P}$ producing tangential physical gradients `dphi_dx` of shape `(E, Q, N, D)`.
- **`uses_element_kernel` (`src/femx/physics/base.py`)**: Allows structural models with rotational DOFs (`Beam3DPhysics`, `TrussPhysics`) to supply `element_residual`, optional analytical `element_stiffness`, and `evaluate_element_derived` while sharing 100% of `FunctionSpace`, `Problem`, `ConstraintSystem`, `Solution`, and `FieldOutput`.

### 3.2 `ElementContribution` & Fused Multi-Block Sparsity
- **`ElementContribution` (`src/femx/fem/assembly.py`)** and **`build_coupled_sparsity_pattern` (`src/femx/fem/sparse.py`)**: Precomputes a unified `SparsityPattern` across bulk elements and arbitrary auxiliary element blocks (`CohesiveInterface` or downstream `ElementContribution` implementations) so `assemble_csr_data` scatters `[K_bulk.ravel(), *(K_c.ravel())]` into a single GPU `CSRMatrix` in one kernel launch.
- **`Problem.rebuild_sparsity()` & `Problem.update_bcs(...)`**: `rebuild_sparsity()` recomputes coupled CSR sparsity and invalidates stale caches when dynamic contribution connectivity updates; `update_bcs(...)` updates Dirichlet/Neumann/body-force schedules in-place with $O(1)$ nonlinear XLA compilation.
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
| `femx.reference` | `TrialBasis`, `LagrangeBasis`, `HierarchicalTestBasis`, `BubbleMLPBasis`, `PartitionOfUnityMLPBasis`, `CustomTrialBasis`, `MockLearnedBasis`, `BasisValidationReport`, `validate_learned_basis`, `LearnedQuadrature`, `MockLearnedQuadrature`, `ParameterizedQuadrature`, `AdaptiveMLPQuadrature`, `CustomLearnedQuadrature`, `validate_learned_quadrature` | Learned $C^2$ neural/analytical bases, Petrov–Galerkin test spaces, & differentiable/ML quadrature rules |
| `femx.mesh` | `CellBlock`, `FacetBlock`, `Mesh`, `rectangle_mixed_tri_quad`, `box_mixed_tet_hex` (+ `Mesh.with_cell_degrees`, lossless multi-block `read_mesh` / `write_vtu`) | Multi-block bulk mixed-element & $p$-heterogeneous meshes, cross-block topology, & lossless multi-block I/O |
| `femx.fem` | `ElementBatch`, `ConstraintReductionPlan`, `ElementContribution`, `build_hp_constraints`, `ReuseStats`, `IncrementalProblem` (+ `build_coupled_sparsity_pattern`, `assemble_nodal_diagonal_blocks`) | Same-shape batched evaluation, arbitrary-$p$ hanging-node MPCs, pure-JAX sparse constraint reduction, & changing-DoF reuse |
| `femx.amr` | `AdaptiveCellNode`, `AdaptationResult`, `AdaptationDelta`, `AdaptiveMesh`, `kelly_error_estimator`, `zz_error_estimator`, `estimate_hp_smoothness`, `MarkingStrategy`, `mark_elements`, `mark_hp_elements`, `transfer_solution`, `transfer_state`, `transfer_xfem_state` | Forest-of-trees $hp$-AMR with 2:1 balance & coarsening, physics-agnostic error estimators, & bound-preserving quadrature state projection |
| `femx.xfem` | `LevelSetGeometry`, `HyperplaneLevelSet`, `SphereLevelSet`, `CrackLevelSet`, `AnalyticalLevelSet`, `EvolvingCrack2D`, `EvolvingCrack3D`, `CutElementQuadrature`, `InterfaceQuadrature`, `HeavisideEnrichment`, `CohesiveHeavisideEnrichment`, `RidgeEnrichment`, `CrackTipBranchEnrichment`, `CustomEnrichment`, `XFEMSpace`, `BimaterialPhysics`, `InterfaceJumpContribution`, `NitscheInterfaceContribution`, `XFEMCohesiveContribution`, `transfer_xfem_cohesive_state`, `CrackPropagationConfig`, `CrackFrontMetrics`, `CrackStepResult`, `EvolvingCohesiveCrackProblem`, `XFEMProblem` | Unfitted 1D/2D/3D interfaces, shifted PU enrichments with `support_tol` conditioning guards, Hansbo Nitsche jumps, & 2D/3D evolving cohesive XFEM cracks |
| `femx.physics` | `TrussPhysics`, `TrussStrainMeasure`, `BeamDof`, `BeamFormulation`, `BeamSection`, `Beam3DPhysics`, `beam_local_stiffness`, `compute_frozen_frame_triad`, `evaluate_spatial_field`, `simp_penalized_modulus`, `halpin_tsai_orthotropic`, `HeterogeneousPhysics`, `SunChenCompositePlasticity`, `TsaiWuPlasticity`, `ChennieMatrixDamage`, `CompositeContinuumDamage`, `IsotropicContinuumDamage` | 1D/2D/3D nonlinear trusses, 3D corotational/Bhamidipati/Timoshenko beams, Halpin–Tsai/SIMP micromechanics, PMC plasticity, & continuum damage |
| `femx.ml` | `MLConstitutiveModel`, `MockMLConstitutiveModel`, `init_strain_energy_mlp`, `SolverInitializer`, `MLSolverInitializer`, `MockMLSolverInitializer` | Pure-JAX ICNN/stress/stateful neural constitutive laws & physics-informed/surrogate solver initializers |
| `femx.cohesive` | `TractionSeparationLaw`, `BilinearCohesiveLaw`, `ExponentialCohesiveLaw`, `TrapezoidalCohesiveLaw`, `MLTractionSeparationLaw`, `MockMLTractionSeparationLaw`, `CohesiveInterface`, `insert_cohesive_interface` | 2D/3D zero-thickness cohesive zone elements, mesh interface splitting, & standard/ML TSLs |
| `femx.problem` | `Problem`, `SolverConfig`, `Solution` (JAX PyTree), `LoadStepSolutions` (JAX PyTree) | Directly `@jax.jit`-traceable top-level solves, `jax.lax.scan` load continuation, dynamic geometry/BCs, & Symbolic-Numeric JIT AMG |
| `femx.distributed` | `PartitionMethod`, `SubdomainMesh`, `DomainDecomposition`, `partition_cells`, `decompose_mesh`, `subdomains_from_cell_partition`, `negotiate_subdomain_mesh`, `exterior_boundary_vertices`, `exterior_boundary_facet_blocks`, `match_periodic_boundaries_distributed`, `DistributedFunctionSpace`, `DistributedConstraintPlan`, `DistributedSolverConfig`, `DistributedProblem`, `DistributedSolution`, `DistributedLoadStepSolutions`, `DistributedFieldOutput`, `DistributedXFEMSpace`, `DistributedXFEMProblem`, `DistributedAdaptiveProblem`, `DistributedIncrementalProblem`, `DistributedEvolvingCohesiveCrackProblem`, `distributed_kelly_error_estimator`, `distributed_zz_error_estimator`, `distributed_estimate_hp_smoothness`, `mark_elements_distributed`, `mark_hp_elements_distributed`, `transfer_distributed_solution`, `transfer_distributed_state`, `transfer_distributed_xfem_cohesive_state` | Multi-rank GPU domain decomposition, distributed $hp$-AMR & state projection, distributed XFEM & evolving cohesive cracks, pure-JAX & PETSc backends, top-level `@jax.jit`, & SPMD IFT AD |

---

## 4. Single-GPU Memory Budgeting & Mesh-Scale Guidelines

> **Mesh-Scale Convention:** Meshes with **`< 1M` DOFs** are **small-to-moderate scale** (`< 100k` DOFs: small; `100k`–`1M` DOFs: moderate) and should **not** be described as "large". Multi-million-DOF meshes span `1M`–`10M` DOFs, while a **large** mesh is on the order of **tens of millions of DOFs (`10M`–`100M+` DOFs)**, targeted on datacenter GPUs (e.g., 80 GB H100) or multi-GPU setups.

### 4.1 Assembled CSR vs Matrix-Free Operator Selection
On a single 6,144 MiB laptop GPU (e.g. NVIDIA RTX A3000) in `float64`:
- **`operator="csr"` (Assembled CSR + ELLPACK/AMG/Block-Jacobi)**:
  - Best for **1D/2D problems**, **3D fiber/beam/truss networks** (where average node degree is small, e.g. `155k` DOFs requires $< 60\ \mathrm{MiB}$ CSR storage), **small-to-moderate 3D continuum meshes up to $\sim 40^3$ `Hex8` (`206,763` DOFs on 6 GiB VRAM, or several million DOFs on 80 GB datacenter GPUs)**, and multi-load-case solves (`reuse_operator=True`).
  - Above $\sim 44^3$ `Hex8` in 3D elasticity, `(E, 24, 24)` element stiffness + CSR/ELLPACK buffers exceed 3–4 GiB.
- **`operator="matrix_free"` (JVP / Quadrature Action + Lean `BlockJacobiPreconditioner`)**:
  - Best for **moderate-to-large 3D continuum elasticity and finite-strain hyperelasticity ($150\text{k}$ DOFs on 6 GiB laptop GPUs up to tens of millions of DOFs on 80 GB datacenter GPUs)**.
  - Avoids allocating `(E, 24, 24)` and CSR/ELLPACK index/value arrays altogether, solving moderate $64^3$ `Hex8` (`823,875` `float64` DOFs, `262,144` elements) comfortably inside `~3.1 GiB` peak JAX VRAM.

### 4.2 Shared-GPU Hygiene vs Isolated-Process Scaling
- **Routine tests & gallery examples (`01`–`10`, `12`–`13`)**: Run with `XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45` to cap device memory below 50% VRAM.
- **Isolated-process scaling (`examples/11_single_gpu_scaling/run_scaling.py`)**: Because XLA caches compiled device executables and allocator pools per process, running multiple 3D mesh resolutions inside one Python process accumulates cached compilation memory. Spawning each mesh resolution sequentially in a **fresh isolated subprocess** (`subprocess.run`) with `XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.92` allows every benchmark full access to GPU RAM and guarantees 100% VRAM reclamation upon subprocess exit.

### 4.3 Measured Moderate-Scale Single-GPU Summary (NVIDIA RTX A3000, 6,144 MiB VRAM, `float64`)

Full reproducible scripts and JSON telemetry live in `examples/11_single_gpu_scaling/`:

- **3D Halpin–Tsai Steered Orthotropic Composite (`Hex8`)**:
  - `operator="csr"` (ELLPACK Block-Jacobi PCG): $16^3$ (`14,739` DOFs, `0.135 s`, `170.5 MiB`) $\to$ $28^3$ (`73,167` DOFs, `0.949 s`, `821.0 MiB`) $\to$ $40^3$ (`206,763` DOFs, `3.723 s`, `2,340.5 MiB`).
  - `operator="matrix_free"` (Lean Nodal-Block PCG): $20^3$ (`27,783` DOFs, `0.713 s`, `154.5 MiB`) $\to$ $36^3$ (`151,959` DOFs, `7.437 s`, `663.0 MiB`) $\to$ $52^3$ (`446,631` DOFs, `32.555 s`, `1,760.0 MiB`) $\to$ **$64^3$ (`823,875` DOFs, `74.669 s`, `3,209.1 MiB`)**.
- **3D Finite-Strain `MLConstitutiveModel` + `MockMLSolverInitializer` (`matrix_free` Newton–PCG)**:
  - Scales from $12^3$ (`6,591` DOFs, `5 -> 4` Newton iters, `133.6 MiB`) to **$36^3$ (`151,959` DOFs, `6 -> 4` Newton iters — 33.3% iteration reduction, `86.44 s -> 64.73 s` total wall-time reduction, `1,979.5 MiB` VRAM)**.

---

## 5. Evolution: Bulk Mixed-Element Grids, Same-Shape Batching, & End-to-End Top-Level JAX JIT

### 5.1 Historical Arc & Why This Evolution Happened
1. **Legacy `fe_jax` (`bff5be4` and earlier)**: Supported mixed-element meshes via `ElementBatch` and `ElementBatchCollection` (grouping elements of the same shape/formulation into homogeneous `vmap` batches for JIT compilation) and wrapped `solve_nonlinear_step` in `jax.jit`.
2. **Initial `femx` Rewrite (`5f13ef8` $\to$ `fdb8301`)**: Modernized the multi-physics, ML, cohesive, structural, and `jetsci`-delegated GPU solver stack, but simplified `Mesh` and `FunctionSpace` to a **single `(cell_type, degree)`** (`read_mesh` silently dropped secondary cell shapes) and introduced **host concretization / CPU round-trip boundaries** inside `Problem`:
   - `jax.jit(prob.solve)` failed with `ConcretizationTypeError` (`float(info.residual_norm)`, `float(load_scale)`, non-PyTree `Solution`, cache mutations during tracing).
   - `Problem.solve_load_steps()` used a Python `for` loop rather than `jax.lax.scan`.
   - `ConstraintSystem.reduce_matrix_csr` round-tripped `CSRMatrix` to CPU SciPy (`to_scipy_csr` / `from_scipy`) on every linear or Newton step, while `differentiable_solve()` fell back to dense $O(N^2)$ `T_dense.T @ K_raw.todense() @ T_dense` or unpreconditioned matrix-free operators.
   - `SmoothedAggregationAMG` built aggregates eagerly on host CPU, breaking top-level `jax.jit` and silently downgrading `preconditioner="amg"` to `"auto"` inside `differentiable_solve()` / `differentiable_step()`.
   - Mesh vertex coordinates and Dirichlet/Neumann BC values were baked in statically at `FunctionSpace` / `Problem` construction.
3. **Current `femx` (`main` @ `77ad2e4`) + `jetsci` (`98317dc`)**: Restores **bulk mixed-grid support with same-shape `ElementBatch` compilation** and **100% pure-JAX top-level `jax.jit` compilation** across every solver, constraint, continuation, dynamic-geometry/BC, and AMG codepath—without sacrificing single-shape performance or the `823,875`-DOF 6 GiB GPU memory ceiling.

### 5.2 Core Architectural Design & Invariants (Guide for Agents & Collaborators)

To keep mixed grids and top-level JIT fast and regression-free, contributors and coding agents **must preserve** the following invariants:

1. **Multi-Block `Mesh` & Same-Shape Coalescing (`src/femx/mesh/{mesh,io}.py`)**:
   - `Mesh` stores `cell_blocks: tuple[CellBlock, ...]` and `facet_blocks: tuple[FacetBlock, ...]`, automatically coalescing duplicate `(cell_type, degree)` blocks in `Mesh.from_blocks(...)` while keeping single-block `mesh.cells`, `mesh.cell_type`, `mesh.degree`, and `mesh.facet_tags` properties backwards-compatible on homogeneous meshes (`not mesh.is_mixed`).
   - `read_mesh` and `write_vtu` preserve **all** highest-topological-dimension volumetric cell blocks, integer `cell_tags`, physical `region_names` / `boundary_names`, and lower-dimensional boundary `FacetBlock`s without dropping secondary shapes (`meshio` remains lazily imported).
   - Cross-block exterior facet detection (`boundary_facet_blocks()`) cancels shared interior interfaces, including conforming 3D `Hex8`/`Quad4`-to-two-`Tet4`/`Tri3` split faces (used by `box_mixed_tet_hex`).

2. **Same-Shape `ElementBatch` Partitioning (`src/femx/fem/{space,geometry,assembly,fields}.py`)**:
   - `FunctionSpace.batches` creates one `ElementBatch` per coalesced `CellBlock`, pre-tabulating reference `phi_ref` and `dphi_dxi_ref` once on host so `compute_element_geometry_from_tabulated` evaluates physical geometry in pure JAX with **zero host tabulation or `jacfwd` overhead** when `vertices` is traced inside `jax.jit` or `jax.grad`.
   - All residual, tangent, matrix-free, and nodal-diagonal-block kernels iterate over `space.batches` (typically $1$–$2$ shape batches) at trace time using dense `(E_b, Q_b, ...)` einsums or `jax.vmap(jax.jacfwd(...))`, scattering `[K_b.ravel() for K_b in K_blocks]` into one unified `SparsityPattern` in a single GPU scatter-add (**never** introduce per-element Python loops).
   - `RegionPhysics`, `HeterogeneousPhysics`, `MLSolverInitializer`, and `FieldOutput` (`block_values`, `cell_values`, `nodal_values`) operate natively across multi-batch `FunctionSpace`s.

3. **Pure-Functional `_solve_core` & PyTree Outputs (`src/femx/problem.py`)**:
   - `Solution` (with 0-D `jax.Array` `residual_norm` and optional dynamic `vertices`) and `LoadStepSolutions` are registered JAX PyTrees (`@jax.tree_util.register_pytree_node_class`).
   - **Never** call `float(...)`, `bool(...)`, `int(...)`, or mutate `self._jit_cache` / `self._operator_cache` when `_in_jax_trace()` is `True`. `Problem.solve(...)` detects ambient JAX tracing (including 0-argument `@jax.jit(lambda: prob.solve(cfg))`) and routes directly through pure-functional `_solve_core(...)`.
   - `Problem.solve_load_steps(...)` compiles multi-step continuation into a single `jax.lax.scan` XLA executable ($O(1)$ trace count independent of the number of load steps), returning `LoadStepSolutions` (indexable and iterable into per-step `Solution` objects).
   - **Memory-lean zero-Dirichlet fast path (`77ad2e4`)**: When `dirichlet_values is None` and static Dirichlet BCs are homogeneous (`not self._has_nonzero_dirichlet` and `not has_cond_int`), `_solve_linear_standard_core` skips the zero-vector lifting `assemble_internal_residual` / `K_raw.matvec(g_full)` call, saving ~`748 MiB` of transient XLA buffers at $64^3$ `Hex8` (`823,875` DOFs). Note that `self._jit_cache` keys for `("solve_core", ...)` and `("load_steps_scan", ...)` **must keep `has_dyn_inputs` at `key[-1]`**, which `Problem.update_bcs()` inspects for selective cache eviction.

4. **Pure-JAX Sparse Constraints & Dynamic Geometry/BCs (`src/femx/fem/bcs.py`, `src/femx/problem.py`)**:
   - `ConstraintReductionPlan` precomputes static `int32` gather/scatter index maps once on host so `reduce_matrix_csr_jax` ($K_{\mathrm{red}} = T^\top K T$), `reduce_diagonal_jax`, and `offset_from_dirichlet_jax` execute 100% on GPU inside `jax.jit` and `jax.grad` with **zero CPU SciPy calls (`to_scipy_csr`) and zero dense $O(N^2)$ `todense()` reductions** across direct, Jacobi (CSR & matrix-free), Chebyshev, and AMG paths.
   - `Problem.solve(..., vertices=..., dirichlet_values=..., neumann_values=...)` and `Problem.solve_load_steps(...)` accept traced JAX arrays for mesh coordinates and BC values without recompilation (`traces == 1`), enabling direct end-to-end shape and BC optimization via `jax.grad`.

5. **Symbolic-Numeric Top-Level JIT AMG (`jetsci` & `femx`)**:
   - `jetsci.jax_linear.AMGSymbolicHierarchy` separates static graph aggregation/prolongator sparsity (built once per `SparsityPattern` + `constrained_mask`) from pure-JAX numeric operator Galerkin products and smoothers (`amg_hier.build_amg(K_bc, constrained_mask=mask)` with `stop_gradient` on preconditioner construction and `lax.cond` coarsest-grid solve).
   - Linear CSR, nonlinear Newton (`jax.lax.while_loop`), Picard, `differentiable_solve()`, and `differentiable_step()` all execute genuine multi-level AMG inside top-level `jax.jit` and reverse-mode AD **without silently downgrading to another preconditioner**.

### 5.3 Quantified GPU Performance Evolution (`fdb8301` vs `77ad2e4`)

Measured in isolated sequential subprocesses on the same **NVIDIA RTX A3000 Laptop GPU (6,144 MiB VRAM, `float64`)** comparing the pre-change baseline (`femx@fdb8301` + `jetsci@d74c038`) against `femx@77ad2e4` + `jetsci@98317dc` (see [`examples/13_mixed_grids_and_top_level_jit/`](../examples/13_mixed_grids_and_top_level_jit/README.md) for a self-contained demonstration):

#### Table 5.1 — Small-to-Moderate Workloads (`< 1M` DOFs) Unlocked or Accelerated by Top-Level JIT
*(Steady-state timings vary material/shape inputs across calls so AMG, constraints, and geometry genuinely rebuild numerics on device.)*

| Workload | DOFs | Baseline Cold [s] | Current Cold [s] | Baseline Steady [s] | Current Steady [s] | Steady Speedup | Peak JAX VRAM [MiB] |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Linear 3D AMG** (`24³ Hex8`) | 46,875 | 43.84 | 42.46 | 14.744 | **0.823** | **17.9×** | 671 $\to$ **633** (-6%) |
| **Linear 3D AMG** (`32³ Hex8`) | 107,811 | 70.21 | 79.06 | 42.474 | **2.265** | **18.8×** | 1,700 $\to$ **1,324** (-22%) |
| **Nonlinear 3D Hyperelastic AMG** (`16³ Hex8`, 5 Newton iters) | 14,739 | 67.16 | **33.91** | 36.448 | **0.981** | **37.1×** | 413 $\to$ 631 |
| **Nonlinear 3D Hyperelastic AMG** (`24³ Hex8`, 5 Newton iters) | 46,875 | 126.06 | **41.81** | 95.481 | **3.809** | **25.1×** | 1,019 $\to$ **946** (-7%) |
| **8-Step 3D Continuation (`solve_load_steps`) AMG** (`16³ Hex8`) | 14,739 | 219.62 | **29.69** | 215.228 | **5.379** | **40.0×** | 335 $\to$ 498 |
| **8-Step 3D Continuation (`solve_load_steps`) Block-Jacobi** (`16³ Hex8`) | 14,739 | 15.04 | **13.32** | 4.839 | **4.683** | **1.03×** | 299 $\to$ 300 |
| **Linear 2D Periodic RVE** (`100×100 Q1`, CSR Jacobi) | 20,402 | 19.19 | **6.48** | 2.841 | **0.060** | **47.3×** | 155 $\to$ **147** (-5%) |
| **Nonlinear 2D Periodic RVE** (`100×100 Q1`, 7 Newton iters) | 20,402 | 30.13 | **10.66** | 21.144 | **0.358** | **59.1×** | 244 $\to$ 254 |
| **5-Shape 3D Dynamic Geometry+BC Sweep** (`20³ Hex8`, per extra shape) | 27,783 | 28.63 *(total)* | **16.84** *(total)* | 1.798 | **0.315** | **5.7×** *(1.7× total)* | 428 $\to$ **266** (-38%) |

#### Table 5.2 — Moderate-Scale Single-Shape 3D Scaling Verification (Example 11 Parity Check, `< 1M` DOFs)

| Benchmark (`Hex8`, 3D Elasticity) | DOFs | Baseline Setup+JIT [s] | Current Setup+JIT [s] | Baseline Steady [s] | Current Steady [s] | Peak JAX VRAM [MiB] |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Halpin–Tsai CSR `28³` | 73,167 | 26.31 | **13.53** (1.94×) | 1.301 | **1.140** (-12.4%) | 1,143 $\to$ **822** (-28%) |
| Halpin–Tsai CSR `40³` | 206,763 | 42.06 | **21.06** (2.00×) | 3.961 | 4.039 (+2.0%) | 3,216 $\to$ **2,330** (-28%) |
| Halpin–Tsai Matrix-Free `52³` | 446,631 | 56.69 | **44.12** (1.29×) | 32.846 | **32.761** (-0.3%) | 1,773 $\to$ **1,775** (+0.1%) |
| Halpin–Tsai Matrix-Free `64³` | **823,875** | 104.89 | **85.22** (1.23×) | 74.966 | **74.863** (-0.1%) | 3,233 $\to$ **3,234** (+0.04%) |
| ML-Init Hyperelastic MF `28³` | 73,167 | 58.80 | **38.39** (1.53×) | 25.077 | 25.534 (+1.8%) | 937 $\to$ 937 (0.0%) |
| ML-Init Hyperelastic MF `36³` | 151,959 | 94.16 | **78.09** (1.21×) | 65.624 | 66.340 (+1.1%) | 1,981 $\to$ 1,983 (+0.1%) |

#### Table 5.3 — Small-to-Moderate 3D Mixed-Grid (`Hex8 + Tet4`) GPU Scaling (`box_mixed_tet_hex`)

| Mixed 3D Mesh | Same-Shape Element Batches | DOFs | Operator / Preconditioner | Cold [s] | Steady [s] | CG Iters | Peak JAX VRAM [MiB] |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `20³` Mixed 3D | `4,000 Hex8` + `24,000 Tet4` | 27,783 | `csr` / `amg` | 44.62 | **0.512** | 71 | 361.6 |
| `20³` Mixed 3D | `4,000 Hex8` + `24,000 Tet4` | 27,783 | `csr` / `block_jacobi` | 9.47 | 0.701 | 484 | 182.8 |
| `32³` Mixed 3D | `16,384 Hex8` + `98,304 Tet4` | 107,811 | `csr` / `block_jacobi` | 30.46 | **3.724** | 793 | 772.1 |
| `32³` Mixed 3D | `16,384 Hex8` + `98,304 Tet4` | 107,811 | `matrix_free` / `block_jacobi` | 39.28 | 16.240 | 793 | **496.1** |

---

## 6. Distributed GPU Domain Decomposition & Multi-Rank Top-Level JAX JIT (`femx.distributed`)

Full architectural details, subdomain data layouts, collective SPMD AD/JIT rules, and an explicit contributor checklist live in **[`docs/DISTRIBUTED_DOMAIN_DECOMPOSITION.md`](DISTRIBUTED_DOMAIN_DECOMPOSITION.md)**. Below is a high-level summary of how distributed GPU domain decomposition integrates across `femx` without perturbing single-process codepaths:

1. **Strict `femx.distributed` $\to$ `jetsci.distributed` Encapsulation**:
   - `src/femx/distributed/{partition,space,assembly,problem,__init__}.py` preserves **100%** of `femx`'s static AST and runtime invariants (`tests/test_multiphysics_architecture.py`): zero solver/preconditioner definitions, zero `.linalg.solve` / `custom_linear_solve` calls, zero concrete physics names in core/distributed FEA, and zero imports of `mpi4py`, `petsc4py`, `cupy`, `flax`, `jaxopt`, `numba`, `basix`, or `igl`. All CUDA-aware MPI device pointer transfers, stream-ordered `xla_buffer_python_gpu_callback` primitives, distributed Krylov/Newton/Picard/Schwarz solvers, and distributed `PETSc.KSP`/`PETSc.SNES` bindings reside in `jetsci.distributed`.
   - Single-process `Mesh`, `FunctionSpace`, `Problem`, and solver workflows remain 100% untouched.

2. **Dual Ingestion Modes (`from_problem` & `from_subdomain`) Across All Mesh & Physics Types**:
   - **Startup Full-Mesh Decomposition (`decompose_mesh`, `DistributedProblem.from_problem`)**: Pure-NumPy first-principles multi-block element dual-graph partitioner (`"graph"` with Fiduccia–Mattheyses refinement, `"inertial"`, `"rcb"`, and `"greedy"`) with `ElementContribution` interface coupling edges and strict $\det\mathbf{J} > 0$ intra-cell vertex orientation preservation.
   - **Pre-Decomposed Subdomains (`SubdomainMesh.from_predecomposed`, `negotiate_subdomain_mesh`, `DistributedProblem.from_subdomain`)**: Negotiates canonical vertex ownership and `[owned_vertices..., halo_vertices...]` ordering without any global `Mesh` in memory, extends halos for `CohesiveInterface` `+/-` faces, cancels inter-rank partition cuts in `exterior_boundary_facet_blocks` (including conforming 3D `Hex8`-quad vs two-`Tet4`-tri cuts), and matches cross-rank periodic boundaries via `match_periodic_boundaries_distributed`.

3. **Universal `DistributedFunctionSpace`, Subdomain Adapters, & Pure-JAX `DistributedConstraintPlan`**:
   - Supports 1D/2D/3D, degrees 1 & 2, $P < D$ manifolds (`TrussPhysics`, `Beam3DPhysics`, shells), mixed `TRI+QUAD` & `TET+HEX` meshes (including 1-shape ranks unwrapped via `active_global_block_indices` and `0`-cell subdomains), PU nodal enrichments, condensed interior bubbles, uncondensed bubble DOF bijections (`[owned_nodal, owned_bubbles, halo_nodal]`), and `LearnedQuadrature` `cell_features` slicing.
   - Adapts `RegionPhysics` (preserving invariant `(0, Q, ...)` state `treedef`s on `0`-cell regions), `HeterogeneousPhysics` (`_ACTIVE_SUB_XQ_CTX` + global output slicing), `CohesiveInterface` (owner-unique assembly + `-`/`+` halo DOFs), parent-element-owned `NeumannBC` facets, peer-transferred last-BC-wins `DirichletBC`s, and pure-JAX GPU `DistributedConstraintPlan` ($K_{\mathrm{red}} = T^\top K T$ with bounded `weakref` cache).

4. **Collective Lockstep Top-Level `@jax.jit` (`traces == 1`), `jax.lax.scan`, & Single-Reduction SPMD AD**:
   - Synchronizes all problem dispatch flags (`effective_is_linear`, `effective_is_symmetric`, `effective_is_stateful`, `_has_nonzero_dirichlet`, `_has_condensed_interior`, `_has_body_force`, `_has_stateful_contributions`) collectively across `comm` and fails fast on single-process-only solver configurations.
   - Compiles `DistributedProblem.solve(...)` and `jax.lax.scan`-based `solve_load_steps(...)` in a **single XLA trace (`traces == 1`)** across dynamic `params`, `load_scale`, `vertices`, `dirichlet_values`, `neumann_values`, `basis_params`, `quad_params`, and `contrib_params` on **both** `backend="jax"` and `backend="petsc"`.
   - Applies `mark_replicated(..., comm)` exactly once per `_solve_core` (preventing factor-of-$P$ gradient over-reduction) and threads cotangent/HLO lockstep anchors across `0`-element stateful ranks so `jax.grad` and `jax.jacfwd` (JITted and un-JITted) match single-process sensitivities across all ranks.
   - Provides PyTree `DistributedSolution`, `DistributedLoadStepSolutions`, and `DistributedFieldOutput` with collective $L^2$/$H^1$ norms, cross-rank `lumped_l2` & `consistent_l2` nodal projections, per-rank subdomain `.vtu` (`export_subdomain_vtu`) & rank-0 gathered global `.vtu` (`export_vtu`) export, and pre-decomposed `to_global_solution(global_problem=None)`.

---

## 7. Phase 1 & Phase 2 Architecture: $hp$-AMR, Unfitted XFEM, Bound-Preserving State Projection, & Evolving Cohesive Cracks

Phase 1 and Phase 2 extend `femx` across single-process and `femx.distributed` execution without relaxing a single AST solver-ban or physics-neutrality invariant (`tests/test_multiphysics_architecture.py`):

1. **Arbitrary-Degree Reference Spaces, Hanging-Node MPCs, & Forest-of-Trees `AdaptiveMesh` (`femx.reference`, `femx.fem.hanging`, `femx.amr`)**:
   - Reference elements generalize cleanly to arbitrary polynomial degree $p \ge 1$ across `INTERVAL`, `TRIANGLE`, `QUAD`, `TETRAHEDRON`, and `HEXAHEDRON` using Gauss–Lobatto tensor nodes and Proriol–Koornwinder–Dubiner (PKD) modal bases.
   - `build_hp_constraints` enforces exact $H^1(\Omega)$ conformity across non-conforming $h$-refinements, $p$-transitions, and 3D `Hex`/`2xTet` split faces via the Minimum-Degree Rule, complete-pivoting RREF hierarchical bubble restriction ($p_c > p_{\text{eff}}$), and master-to-slave Lagrange interpolation, feeding directly into `ConstraintSystem` and `ConstraintReductionPlan`.
   - `AdaptiveMesh` maintains persistent macro-tree node UIDs, 2:1 face/edge refinement balance, shortest-octahedron-diagonal 3D tetrahedron splitting, and sibling coarsening (`"all_siblings"`, `"majority"`, `"any_sibling"`), paired with post-commit-safe `kelly_error_estimator`, `zz_error_estimator`, and Legendre/PKD `estimate_hp_smoothness`.

2. **Homogeneous Zero-Padding `XFEMBatch` Compilation & Conditioning Guards (`femx.xfem`)**:
   - `XFEMSpace` classifies elements against one or more `LevelSetGeometry` instances (`UNCUT_NEG`, `CUT`, `UNCUT_POS`, `TIP`), clips reference simplices recursively against $\phi = 0$ and $\psi = 0$ (`build_cut_quadrature`), prunes ill-conditioned sliver/collinear candidate DOFs via sub-volume fraction and orthogonalized $H^1+L^2$ Gram Schur ratios (`support_tol`), and groups elements by exact `(cell_type, degree, is_cut, n_assembled_dofs)` signature into homogeneous `XFEMBatch`es with **zero dummy DOF padding**.
   - `InterfaceJumpContribution` and `NitscheInterfaceContribution` use Annavarapu–Hansbo volume/stiffness weights so interface conditioning remains independent of both sliver volume ratios and material stiffness contrast.

3. **Bound- & Invariant-Preserving Quadrature State Projection (`transfer_state`, `transfer_xfem_state`, `transfer_distributed_state`)**:
   - All element-local polynomial $L^2(\hat{K})$ reconstructions use SVD pseudoinverses (`np.linalg.pinv(..., rcond=1e-12)`) and closed-form $2\times 2$/$3\times 3$ adjugate solvers (`_solve_small_spd_np`, `_accurate_inv`) — **zero** forbidden `.linalg.solve` calls!
   - Combines condition-guarded reference-space $L^2$ reconstruction (cascading $p_{\text{rec}} \to 1 \to 0$ on sparse cut subcells, and isolating $\Omega^-$ from $\Omega^+$ via `side_sign` on cut XFEM cells) with a Barth–Jespersen / Zhang–Shu convex mean-preserving slope limiter (`bound_preserving=True`) and protocol hook `PhysicsModel.sanitize_projected_state(state, params)`.
   - Preserves exact `RegionPhysics` tag-to-cell resolution across changing AMR meshes (never invoking mesh-bound `blocks_for_batch` on adapted spaces) and maintains padded cut-quadrature invariants (`~cq.valid_mask` reset to baseline `init_state`).

4. **Evolving Cohesive XFEM Cracks in 2D & 3D (`src/femx/xfem/cohesive_crack.py`, `src/femx/distributed/adaptivity.py`)**:
   - `EvolvingCrack2D` (kink-safe angle-bisector normal signed distance $\phi$ and arc-length front $\psi$) and `EvolvingCrack3D` (planar through-thickness `"polyline"` front allowing 3D bowing/tunneling and closed `"closed_polygon"` / penny-shaped fronts) subclass `CrackLevelSet` with all 6 host/device evaluation and gradient methods overridden.
   - `CohesiveHeavisideEnrichment` enforces Moës–Belytschko front closure ($\psi(\mathbf{x}_I) < -\text{snap\_tol}\cdot h_I$), while stateful `XFEMCohesiveContribution` computes fast $D \times D$ rotated algorithmic tangents (`law.tangent` + single `jnp.einsum`) across $K$-batch cut tuples and projects cohesive state across crack extensions via `transfer_xfem_cohesive_state` (preserving history on pre-existing crack faces and initializing newly extended crack surfaces to virgin undamaged state).
   - `EvolvingCohesiveCrackProblem` and `DistributedEvolvingCohesiveCrackProblem` hold the crack strictly stationary when front cohesive opening $\delta_{\text{front}} < \delta_{\text{crit}}$ and extend + re-equilibrate the crack across elements when $\delta_{\text{front}} \ge \delta_{\text{crit}}$, while `IncrementalProblem` and `DistributedIncrementalProblem` integrate changing-DoF reuse (`jetsci`'s `IncrementalCSRPlan` / `DistributedIncrementalCSRPlan`) with automatic bulk and cohesive state projection via physics-neutral `rebind_xfem_space` and `project_state_from` hooks.
