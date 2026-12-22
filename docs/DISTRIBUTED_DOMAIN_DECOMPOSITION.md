# `femx` Distributed GPU Domain Decomposition, Top-Level JAX JIT, & SPMD Autodiff Architecture

This document is the authoritative architectural reference and invariant guide for `femx.distributed` (`src/femx/distributed/{partition,space,assembly,problem,adaptivity,__init__}.py`). It documents the design decisions, data layouts, collective SPMD contracts, and strict feature-retention invariants that enable `femx` to solve multi-rank GPU finite element problems across **every** `femx` mesh topology, basis, quadrature, boundary condition, multipoint constraint, auxiliary `ElementContribution`, constitutive model, $hp$-AMR workflow, and evolving cohesive XFEM crack — while preserving 100% of single-process `femx` behavior, end-to-end top-level `@jax.jit` compilation (`traces == 1`), and exact forward/reverse Implicit Function Theorem (IFT) automatic differentiation on both pure-JAX and PETSc backends.

> **Feature & Combination Compatibility Guide:** For mathematical weak forms, cohesive/crack-band mesh-sizing rules, solver selection under strain softening, and explicit distributed/feature-combination limitations, see **[`docs/FEATURES_AND_LIMITATIONS.md`](FEATURES_AND_LIMITATIONS.md)**.

---

## 1. Architectural Boundary & Core Design Principles

### 1.1 Strict `femx.distributed` $\to$ `jetsci.distributed` Layering
`femx` enforces a strict architectural separation between finite element discretization/assembly (`femx`) and linear/nonlinear algebraic solvers, preconditioners, and MPI/PETSc device communication (`jetsci`), guarded statically by `tests/test_multiphysics_architecture.py`:

- **Zero solvers or preconditioners in `src/femx/`**: `src/femx/distributed/*.py` defines **zero** Krylov loops (`solve_cg`, `solve_gmres`, `_cg_core`, `_gmres_core`), **zero** direct solvers (`solve_direct`), **zero** nonlinear loops (`newton_solve`, `picard_solve`), and **zero** `*Preconditioner` or `SmoothedAggregationAMG` classes. It makes **zero** calls to `.linalg.solve`, `cho_factor`, `cho_solve`, `custom_linear_solve`, `spsolve`, `splu`, `spilu`, `scipy.sparse.linalg.*`, or `jax.scipy.sparse.linalg.*`.
- **Zero forbidden imports or eager runtime pollution**: `src/femx/distributed/*.py` imports **zero** of `mpi4py`, `petsc4py`, `cupy`, `numba`, `jaxopt`, `flax`, `basix`, `igl`, or `libigl`. All CUDA-aware MPI pointer transfers, `xla_buffer_python_gpu_callback` stream synchronization, and `petsc4py` `MPIAIJ`/`aijcusparse` KSP/SNES bindings live exclusively inside `jetsci.distributed` (lazily imported on demand so `sys.modules` remains clean).
- **100% Core FEA physics neutrality**: `src/femx/distributed/*.py` contains **zero** imports, symbol names, or attribute checks referencing concrete physics implementations (`LinearElasticity`, `HeatDiffusion`, `Hyperelasticity`, `OrthotropicPlasticity`, `ChennieMatrixDamage`, etc.). Every constitutive/structural capability routes exclusively through the abstract `PhysicsModel`, `ElementContribution`, `TrialBasis`, `LearnedQuadrature`, and `SolverInitializer` protocols.
- **Zero impact on single-process `femx`**: Existing `Mesh`, `FunctionSpace`, `Problem`, `SolverConfig`, `Solution`, `LoadStepSolutions`, `FieldOutput`, physics models, ML models, cohesive zone laws, and constraints are 100% untouched. Single-process workflows incur zero communication or partitioning overhead.

### 1.2 Public Surface (`femx.distributed` & `femx`)
All distributed symbols are exported from `femx.distributed` and re-exported at the top level of `femx`:

| Category | Exported Symbols | Module |
| :--- | :--- | :--- |
| **Partitioning & Pre-Decomposed Ingestion** | `PartitionMethod`, `SubdomainMesh`, `DomainDecomposition`, `partition_cells`, `decompose_mesh`, `subdomains_from_cell_partition`, `negotiate_subdomain_mesh`, `exterior_boundary_vertices`, `exterior_boundary_facet_blocks`, `match_periodic_boundaries_distributed` | `femx.distributed.partition` |
| **Function Spaces & Constraints** | `DistributedFunctionSpace`, `DistributedXFEMSpace`, `DistributedConstraintPlan` | `femx.distributed.space`, `femx.distributed.adaptivity`, `femx.distributed.assembly` |
| **Problem, Solvers, & Post-Processing** | `DistributedSolverConfig`, `DistributedProblem`, `DistributedXFEMProblem`, `DistributedSolution`, `DistributedLoadStepSolutions`, `DistributedFieldOutput` | `femx.distributed.problem`, `femx.distributed.adaptivity` |
| **$hp$-AMR, State Projection, Reuse, & Evolving Cohesive Cracks** | `DistributedAdaptiveProblem`, `DistributedIncrementalProblem`, `DistributedEvolvingCohesiveCrackProblem`, `distributed_kelly_error_estimator`, `distributed_zz_error_estimator`, `distributed_estimate_hp_smoothness`, `mark_elements_distributed`, `mark_hp_elements_distributed`, `transfer_distributed_solution`, `transfer_distributed_state`, `transfer_distributed_xfem_cohesive_state` | `femx.distributed.adaptivity` |

---

## 2. Subsystem Design Decisions & Algorithms

### 2.1 Startup Full-Mesh Decomposition (`src/femx/distributed/partition.py`)

When an application starts with a complete `Mesh` (`decompose_mesh(mesh, n_parts, method=..., contributions=...)` or `DistributedProblem.from_problem(...)`), `femx` partitions elements across $P$ ranks purely from first principles in NumPy:

1. **Multi-Block Element Dual Graph & `ElementContribution` Coupling**:
   - Builds a vertex-shared weighted dual graph across **all** `CellBlock`s simultaneously (`TRI+QUAD`, `TET+HEX`, 1D/2D/3D degrees 1 & 2, and $P < D$ manifolds). Two elements sharing $k$ vertices receive an edge weighted by $k$ so volumetric face neighbors are coupled more strongly than edge- or corner-only neighbors.
   - Inspects auxiliary `contributions` (e.g., `CohesiveInterface` or custom `ElementContribution`s) and injects high-weight coupling edges between bulk elements sharing paired `-`/`+` interface vertices so split interfaces stay co-located or cleanly straddled across rank boundaries.
2. **Four First-Principles Partitioning Strategies (`PartitionMethod`)**:
   - `"graph"` *(default)*: Recursive bisection using connected-component pseudo-peripheral BFS level-set seeding (with inertial geometric tie-breaking on disconnected components) followed by deterministic Fiduccia–Mattheyses (FM) boundary gain passes enforcing balanced partition sizes.
   - `"inertial"`: Recursive principal-axis bisection along the minimum-inertia eigenvector of element centroids.
   - `"rcb"`: Recursive coordinate bisection splitting along the longest bounding-box axis at each recursion level.
   - `"greedy"`: Multi-seed BFS region growing from maximally separated element seeds.
   - Degenerate regimes ($P = 1$, $P > E_{\text{global}}$ producing legitimate `0`-cell subdomains, and disconnected structural networks) are handled deterministically without empty-array crashes.
3. **Orientation-Preserving Subdomain Extraction & Canonical Ownership**:
   - Each rank receives the exact `1`-ring vertex-overlapping element layer (or owned-cell partition via `subdomains_from_cell_partition`) with canonical global vertex ownership `vertex_owner: int32[V_global]` computed via `_assign_balanced_vertex_owners` (assigning interior vertices to their unique touching rank and shared interface vertices to the **least-loaded incident rank**, with lowest-rank tie-breaking).
   - Local vertices are ordered strictly as **`[owned_vertices..., halo_vertices...]`** (`0 .. n_owned_vertices - 1` followed by `n_owned_vertices .. n_local_vertices - 1`), while **intra-cell local vertex ordering (`cells[e, :]`) is preserved verbatim** so Jacobian orientation $\det \mathbf{J} > 0$ and quadratic edge/face midside node orderings never flip.
   - Empty `CellBlock`s on a rank (e.g., a rank owning only `QUAD` cells of a global `TRI+QUAD` mixed mesh) are stripped from `subdomain.mesh.cell_blocks` while `active_global_block_indices` and `global_block_cell_ids` record the exact mapping back to the global block layout.

### 2.2 Pre-Decomposed Subdomain Ingestion & Distributed Negotiation (`partition.py`)

When high-resolution meshes are partitioned offline (`SubdomainMesh.from_predecomposed(...)` $\to$ `negotiate_subdomain_mesh(sub, comm)` $\to$ `DistributedProblem.from_subdomain(...)`), **no rank ever materializes a global `Mesh` in memory**:

1. **Distributed Vertex Ownership & Halo Negotiation (`negotiate_subdomain_mesh`)**:
   - If `vertex_owner` / `local_vertex_owner` was not supplied offline, ranks negotiate canonical ownership collectively via `_assign_balanced_vertex_owners` (assigning interior vertices to their unique touching rank and shared interface vertices to the **least-loaded incident rank**, with lowest-rank tie-breaking), permute local vertices into canonical `[owned_vertices..., halo_vertices...]` order, remap all `CellBlock`s and `FacetBlock`s, and record `global_block_cell_counts` across all global shape blocks.
   - When `contributions` (such as `CohesiveInterface`) are supplied, `collect_contribution_extra_halo_vertices` identifies any remote `-`/`+` face vertices needed by rank-owned interface elements and augments the subdomain's halo vertices and coordinates collectively before `DistributedFunctionSpace` construction. Note that `DistributedProblem.from_subdomain` synchronizes `any_contribs` across `comm` unconditionally and distinguishes rank-local contributions (`c.mesh is sub.mesh`) from global contributions so local vertex IDs are never misinterpreted as global vertex IDs.
2. **True Exterior Boundary Detection Across Inter-Rank Cuts (`exterior_boundary_facet_blocks`, `exterior_boundary_vertices`)**:
   - Calling `subdomain.mesh.boundary_facets` locally on one subdomain falsely includes artificial **inter-rank partition cut facets**!
   - Instead, `exterior_boundary_facet_blocks(sub, comm)` extracts candidate local boundary facets (canceling conforming mixed-block splits locally), exchanges canonical sorted global corner-vertex keys across `comm`, and cancels both:
     - **Matching inter-rank cut facets** (identical corner-vertex keys on two ranks), and
     - **Conforming mixed 3D `Hex8`/`Hex27` quad vs two `Tet4`/`Tet10` triangle inter-rank cuts** (where one rank owns a hexahedron on one side of the partition cut and a neighbor rank owns two tetrahedra splitting that same quad face across a diagonal!).
3. **Cross-Rank Periodic Matching (`match_periodic_boundaries_distributed`)**:
   - Collects true exterior master/slave vertex coordinates across `comm`, pairs master and slave global vertex IDs via spatial hashing against `shift`, and broadcasts a globally consistent `PeriodicBC` ready for `DistributedConstraintPlan`.

### 2.3 `DistributedFunctionSpace` & Uncondensed Bubble Bijections (`src/femx/distributed/space.py`)

`DistributedFunctionSpace` wraps a standard single-process `FunctionSpace` (`self.local_space`) built on `subdomain.mesh` together with a `jetsci.distributed.DistributedPartition` (`self.dof_partition`):

- **Universal Topology & Basis Support**: Supports 1D/2D/3D, degrees 1 & 2, embedded curves/surfaces ($P < D$, e.g., 3D trusses/beams and surface shells), single-shape and mixed (`TRI+QUAD`, `TET+HEX`) meshes, `0`-cell subdomains (`n_elements == 0`), rotational multi-DOF nodes (`n_components=6`), `PartitionOfUnityMLPBasis` (`n_dofs_per_node = 1 + n_nodal_enrichments`), condensed interior bubbles (`condense_interior=True`), uncondensed interior bubbles (`condense_interior=False`), and `LearnedQuadrature` (automatically slicing global `(E_global, F)` `cell_features` onto local batch elements).
- **DOF Layout Bijection for Uncondensed Interior Bubbles (`condense_interior=False`)**:
  - `local_space` orders DOFs as `[owned_nodal_dofs, halo_nodal_dofs, local_interior_bubble_dofs]`.
  - `DistributedPartition` requires all rank-owned DOFs to form a contiguous prefix `[owned_nodal_dofs, owned_cell_bubble_dofs]` followed by `[halo_nodal_dofs]` (with halo-cell bubbles excluded from algebraic solves).
  - `DistributedFunctionSpace` precomputes `int32` device index bijections (`part_to_local_space_dofs`, `local_space_to_part_dofs`, `owned_to_part_local`, `owned_to_local_space`, `accumulate_part_local_to_owned`, `accumulate_local_space_to_owned`) so halo exchanges and local element assembly translate seamlessly in $O(N_{\text{local}})$ on GPU without Python branches.

### 2.4 Physics-Agnostic Subdomain Assembly, BCs, & Constraints (`src/femx/distributed/assembly.py`)

In finite element domain decomposition, internal residuals and stiffness matrices obey **additive element ownership**:
$$\mathbf{r}_{\text{global}}(\mathbf{u}) = \sum_{r=0}^{P-1} R_r^\top \mathbf{r}^{(r)}\!\left(R_r \mathbf{u}\right), \qquad \mathbf{K}_{\text{global}}(\mathbf{u}) = \sum_{r=0}^{P-1} R_r^\top \mathbf{K}^{(r)}\!\left(R_r \mathbf{u}\right) R_r$$
where each mesh cell, boundary facet, nodal point load, and auxiliary contribution element is integrated on **exactly one owning rank**, assembled over `[owned, halo]` DOFs, and summed onto owners via `halo_exchange_reverse_add` (residuals/matrix-free) or `jetsci.distributed.assemble_distributed_csr` (assembled `DistributedCSRMatrix`).

Key adapter invariants in `assembly.py`:

1. **Mixed-Grid 1-Shape Rank Unwrapping (`unwrap_subdomain_batch_pytree`, `unwrap_subdomain_body_force`)**:
   - When a global mesh is mixed (`n_global_blocks == 2`, e.g. `TRI+QUAD`) so `basis_params`, `quad_params`, or `body_force` is a 2-tuple `(block0_val, block1_val)`, a rank owning cells of **only one shape** has `len(local_space.batches) == 1` (`local_space.is_mixed == False`). Single-process `femx` expects unwrapped single-batch parameters when `not local_space.is_mixed`. `assembly.py` indexes the global tuple via `active_global_block_indices` and unwraps single-element results automatically.
2. **Subdomain Physics & Contribution Adapters**:
   - **`SubdomainRegionPhysics`**: Keeps the **exact global `params` dictionary keys** across all ranks (even when a rank has `0` cells of a material region!) and allocates empty `(0, Q, ...)` state arrays via `region_model.init_state(0, Q)` so `init_state()` and `jax.lax.scan` carry PyTrees have **100% identical `treedef`s across all ranks**.
   - **`SubdomainHeterogeneousPhysics` & `SubdomainElementKernelPhysics`**: Slices static `(E_global, ...)` / `(V_global, ...)` property arrays and `TrussPhysics`/`Beam3DPhysics` arrays (`pre_strain`, `frame_triads`, `ref_dirs`), slices dynamic `(E_global, ...)` leaves inside `params` via `adapt_subdomain_params`, and sets `_ACTIVE_SUB_XQ_CTX` while slicing `(E_global, ...)` return values when user callables close over a global `FunctionSpace`.
   - **`SubdomainCohesiveContribution`**: Assigns each cohesive element `e_c` uniquely to `owner(elem_dofs[e_c, 0])`, remaps its `-`/`+` DOFs into `[0, n_owned + n_halo)` (`dof_partition` indexing), slices `_orient_signs`, and preserves `(0, Q_c, ...)` empty state structure when a rank owns `0` interface elements.
3. **Boundary Conditions (`compile_distributed_neumann_bcs`, `compile_distributed_dirichlet_bcs`)**:
   - **`NeumannBC`**: Boundary facets are owned by the unique rank owning their **parent bulk element** (never `min` facet vertex owner, which can belong to a neighbor rank lacking the parent bulk element needed by PU basis enrichment!). Nodal loads are owned by `vertex_owner[node]`.
   - **`DirichletBC`**: Preserves global **last-BC-wins** precedence on overlapping corner/edge BCs, precomputes `_DirichletPeerTransferPlan` so dynamic `dirichlet_values` specified on non-owner ranks sharing a boundary vertex are transferred in pure JAX on device to the owning rank, and applies `apply_dirichlet_distributed_csr` across both `diag_csr` and halo `offd_csr` columns so global symmetry $K_{\text{bc}} = K_{\text{bc}}^\top$ and `local_overlap_csr` ($R_r K_{\text{bc}} R_r^\top$ for Additive Schwarz / RAS) remain exact.
4. **Pure-JAX Cross-Rank `DistributedConstraintPlan` (`PeriodicBC` & `MultiPointConstraint`)**:
   - Eliminates chained slave DOFs ($u_s = \sum_m c_{sm} u_m + g_s$, e.g. 2D/3D corners where $x$-periodic and $y$-periodic chains compose) globally across ranks, building a reduced `DistributedPartition` over independent master DOFs and pure-JAX GPU `prolongate`, `restrict_residual`, matrix-free reduced matvec, and sparse `reduce_csr` ($K_{\text{red}} = T^\top K T$) with a bounded `weakref` sparsity cache (`_MAX_DIST_CSR_RED_CACHE = 8`, zero memory leaks).

### 2.5 `DistributedProblem`, Lockstep Top-Level `@jax.jit`, Continuation, SPMD AD, & Post-Processing (`src/femx/distributed/problem.py`)

`DistributedProblem` mirrors single-process `Problem` end-to-end across both `backend="jax"` (pure-JAX GPU Krylov + Newton/Picard + Schwarz/Block-Jacobi preconditioners in `jetsci.distributed`) and `backend="petsc"` (distributed `PETSc.KSP` / `PETSc.SNES` over `MPIAIJ`/`aijcusparse` or `MockPETScModule`):

1. **Collective Lockstep Flag Synchronization (`_sync_collective_flags`)**:
   - At `__init__` and `update_bcs`, `DistributedProblem` synchronizes **every** branch-controlling predicate collectively across `comm`:
     - `effective_is_linear` (**AND** across ranks),
     - `effective_is_symmetric` (**AND** across ranks),
     - `effective_is_stateful` (**OR** across ranks),
     - `has_solution_dependent_basis` (**OR** across ranks),
     - `_has_nonzero_dirichlet` (**OR** across ranks),
     - `_has_condensed_interior` & `_global_is_petrov_galerkin` (**OR** across ranks),
     - `_has_body_force` & `_has_contributions` (**OR** across ranks),
     - `_has_stateful_physics` & `_has_stateful_contributions` (**OR** across ranks),
     - `n_dofs_global` & `n_reduced_global` (already global counts on each rank — **verified for exact equality across all ranks**).
   - Without collective synchronization, a rank owning `0` cells of a nonlinear/non-symmetric/condensed-bubble region, `0` nonzero Dirichlet DOFs, or `0` cohesive elements would take a different codepath than peer ranks and deadlock at the first collective!
2. **Fail-Fast Validation (`DistributedSolverConfig`)**:
   - `DistributedSolverConfig(SolverConfig)` never resolves `"auto"` to single-process `"direct"`, and validates fail-fast against single-process-only linear solvers (`"direct"`, `"spsolve"`, `"spsolve_cupy"`, `"lu"`, `"lu_cupy"`, `"pypardiso"`), single-process-only nonlinear methods (`"fire"`, `"lbfgs"`, `"arc_length"`, `"jaxopt"`), and `backend="petsc"` with `nonlinear_method="picard"`.
3. **Mixed-Mesh `CellType`-Keyed `Mapping` Normalization**:
   - Python `Enum` (`CellType`) defines no `__lt__`, so `dict[CellType, ...]` or `dict[tuple[CellType, int], ...]` crashes JAX's PyTree dictionary key sorter on mixed meshes (`TRI+QUAD` / `TET+HEX`).
   - `DistributedProblem` stores `_default_basis_params` and `_default_quad_params` as canonical per-global-block `tuple`s (matching single-process `Problem`) and normalizes any user-supplied `CellType`- or `(CellType, int)`-keyed `Mapping` into a canonical JAX-sortable `tuple` **before** `_is_traced`, `mark_replicated`, or `@jax.jit` boundaries across `solve`, `solve_load_steps`, `assemble_system`, `differentiable_solve`, and `differentiable_step`.
4. **Top-Level `@jax.jit` (`traces == 1`) & Compile Synchronization**:
   - `DistributedSolution` and `DistributedLoadStepSolutions` are registered JAX PyTrees (`@jax.tree_util.register_pytree_node_class`) with 0-D `jax.Array` scalars (`residual_norm`, `iterations`, `converged`).
   - `_in_jax_trace()` checks **both** `isinstance(..., jax.core.Tracer)` **and** `not jax._src.core.trace_ctx.is_top_level()` so 0-arg `@jax.jit(lambda: dp.solve(cfg))` **and** un-JITted `jax.jacfwd` (`BatchTrace`/`JVPTrace` on unbatched closures) route cleanly through pure-functional `_solve_core` / `_solve_load_steps_scan_core` with zero host `float()`/`int()`/`bool()` concretization and zero cache mutations.
   - `solve_load_steps(...)` compiles multi-step continuation into a **single `jax.lax.scan`** ($O(1)$ trace count regardless of step count).
   - In eager mode (`not _in_jax_trace()`), cached `@jax.jit` executables are lowered/compiled under `comm.compile_lock` (if present, serializing multi-thread compilation in `InProcessCommGroup`) followed by `comm.barrier()` before execution — **never** placing `comm.barrier()` inside `if _in_jax_trace():` (where GIL-bound XLA compilation variance across heterogeneous ranks would trip communicator timeouts), and **never** closing over device `jax.Array`s (such as `owned_constrained_mask`) outside `bundle` in PETSc SNES callbacks (which would trigger eager constant-folding of `halo_exchange_forward` on a single rank while peers wait on `compile_lock`).
5. **Single-Reduction SPMD IFT AD & 0-Element Lockstep Anchors**:
   - Replicated inputs (`params`, `basis_params`, `quad_params`, `contrib_params`, `load_scale`, `neumann_values`) are wrapped in `jetsci.distributed.mark_replicated(..., comm)` **exactly once** at the top of `_solve_core` (with Python `float` / `np.ndarray` non-differentiated leaves promoted via `_attach_zero_touch_to_tree` so subset-parameter AD keeps JVP/VJP collectives in lockstep across all ranks), while `replicated_params=False` is passed downstream to `distributed_newton_solve`, `distributed_picard_solve`, and `solve_distributed_petsc_snes` — guaranteeing **exact $1\times$ gradients** (never $P\times$ over-reduced!) on both `jax` and `petsc` backends.
   - **Critical Lockstep Anchors for `0`-Element / `0`-DOF Ranks**:
     - During `solve_load_steps` / `differentiable_step`, `_update_states_lockstep` executes a single unconditional `owned_to_part_local(u_sol)` halo exchange across all ranks and threads a zero-valued `@jax.custom_jvp` cotangent anchor (`_ad_zero_touch_scalar`) onto both `u_sol` and the scan carry (`ad_anchor` $\to$ `u_owneds + final_anchor`), preventing JAX's `ad.backward_pass` from skipping `halo_exchange_reverse_add` on ranks owning `0` cohesive elements or `(0, Q, ...)` stateful `RegionPhysics` cells!
     - Inside `_assemble_internal_residual_lockstep` and `_assemble_tangent_csr_lockstep`, unfoldable HLO zero fences (`_make_hlo_zero_fence` and primal `r_cond` `jnp.where` dependencies) prevent XLA algebraic simplification and `custom_linear_solve` `partial_eval` dead-code elimination from dropping primal or tangent halo exchanges on linear/0-element ranks.
6. **Distributed Initializers & Post-Processing**:
   - Adapts `MLSolverInitializer` and analytical predictors locally on owned vertices, and executes `MockMLSolverInitializer.from_linear_surrogate` via a cached linear `DistributedProblem` (`reuse_operator=True`), projecting initial guesses onto the kinematically admissible manifold (`project_admissible_owned`).
   - `DistributedSolution` and `DistributedFieldOutput` provide collective `l2_error` and `h1_seminorm_error`, cross-rank `lumped_l2` and `consistent_l2` nodal projections, `0`-cell-region-safe `compute_derived` (using `jax.eval_shape` on dummy `(1, Q, ...)` inputs when `n_elements == 0`), VTU export (`export_subdomain_vtu` writing per-rank subdomain `.vtu` files, and `export_vtu` collectively reconstructing the global solution via `to_global_solution()` and writing a gathered global `.vtu` file on rank 0), and `to_global_solution(global_problem=None)` (collectively reconstructing the global `Mesh`, `FunctionSpace`, `u_flat`, `u_interior`, and multi-region/mixed-mesh `state` even in pure pre-decomposed mode where `space.local_space.is_mixed` may be `False` on 1-shape ranks of a globally mixed mesh!).

### 2.6 Distributed $hp$-AMR, Unfitted XFEM, Bound-Preserving State Projection, & Evolving Cohesive Cracks (`src/femx/distributed/adaptivity.py`)

`femx.distributed` extends single-process $hp$-AMR, changing-DoF reuse, unfitted XFEM, internal state projections, and evolving cohesive cracks to multi-rank SPMD execution with strict numerical equivalence:

1. **Collective `DistributedXFEMSpace` & `SubdomainXFEMCohesiveContribution` Lockstep**:
   - `DistributedXFEMSpace` synchronizes global enrichment conditioning (`support_tol` sub-volume and $H^1+L^2$ Gram Schur ratios) across `comm` so shared subdomain boundary nodes receive identical active `EnrichmentRecord`s on every touching rank, partitioning DOFs into `[owned_std, owned_enr, halo_std, halo_enr]`.
   - When an unfitted `XFEMCohesiveContribution` cuts elements on only a subset of ranks, `adapt_contributions_for_subdomain` broadcasts `(n_edofs, default_params, is_linear, is_symmetric, is_stateful, law)` across `comm` so ranks owning `0` cut elements still construct a stateful `SubdomainXFEMCohesiveContribution` with empty `law.init_state(0, 1)` `(0, 1, *var_shape)` state arrays and cotangent zero-touch anchors — keeping `contrib_states` PyTree `treedef`s 100% identical across all ranks during `distributed_newton_solve` and `jax.lax.scan`.
2. **Distributed $hp$-AMR & Changing-DoF Incremental Reuse (`DistributedAdaptiveProblem`, `DistributedIncrementalProblem`)**:
   - `distributed_kelly_error_estimator`, `distributed_zz_error_estimator`, and `distributed_estimate_hp_smoothness` evaluate flux jumps and recovered gradients across subdomain halos without double-advancing history states, feeding `mark_elements_distributed` and `mark_hp_elements_distributed`.
   - `DistributedIncrementalProblem` tracks per-rank unchanged cells across `adapt(...)`, `enrich(...)`, and `update_enrichment(...)`, reusing unchanged element geometries, stiffness blocks, `jetsci.distributed.DistributedIncrementalCSRPlan` scatter maps, and distributed Block-Jacobi/Jacobi preconditioner blocks while automatically projecting `self._state` and `self._contrib_states`.
3. **SPMD Bound-Preserving State Projection (`transfer_distributed_state`)**:
   - Each rank packs active source quadrature coordinates, reference coordinates, positive `JxW` weights, `side_sign`, and flattened state values for its owned source cells and exchanges compact cell packets via `_allgather_pyobj(comm, ...)` so child/coarsened/rebalanced cells migrating across rank boundaries have complete source history.
   - Each rank applies the identical weighted $L^2(\hat{K})$ polynomial reconstruction + Barth–Jespersen/Zhang–Shu convex bound limiter + `physics.sanitize_projected_state` operator as single-process `transfer_state`.
   - **Per-Rank Bulk State Container Invariant**: On `DistributedXFEMSpace`, an uncut rank has `len(local_space.batches) == 1` (`local_space.is_mixed == False`) and therefore receives an **unwrapped** single-batch state dictionary, whereas a cut/multi-batch rank (`local_space.is_mixed == True`) receives a `tuple` of length `len(local_space.batches)` (or `{region_key: {b_idx: ...}}`), matching `init_subdomain_physics_state` on every rank and agreeing with single-process `transfer_state` to $< 10^{-13}$.
4. **Collective Evolving Cohesive XFEM Cracks (`DistributedEvolvingCohesiveCrackProblem`)**:
   - At the end of each equilibrated load step, ranks extract active crack-front cohesive opening samples `(g_cell, x_q, dsW, psi_q, delta_m_q, damage_q)` on owned cut elements (plus ahead-of-tip bulk stress samples for `"max_hoop_stress"` kinking) and allgather them sorted canonically by `(g_cell, q_idx)`.
   - Consequently, **every rank computes bit-for-bit identical `CrackFrontMetrics`, propagation direction, and `crack_next`**, holding the crack stationary below $\delta_{\text{crit}}$ and collectively rebuilding `DistributedXFEMSpace`, projecting bulk & cohesive states (`transfer_distributed_state`, `transfer_distributed_xfem_cohesive_state`), and re-equilibrating via `DistributedXFEMProblem` above $\delta_{\text{crit}}$.

---

## 3. Non-Negotiable Invariants Checklist for Future Agents & Collaborators

Before modifying anything in `src/femx/distributed/` or `src/femx/`, verify **every** item below:

1. **Solver & Dependency Encapsulation (`test_multiphysics_architecture.py`)**:
   - **NEVER** add Krylov/direct/Newton/Picard solvers, `*Preconditioner` classes, `.linalg.solve` / `custom_linear_solve` / `spsolve` calls, concrete physics names (`LinearElasticity`, `HeatDiffusion`, `Hyperelasticity`, etc.), or imports of `mpi4py`, `petsc4py`, `cupy`, `flax`, `jaxopt`, `numba`, `basix`, or `igl` inside `src/femx/`. Delegate 100% of algebraic solves, preconditioners, and MPI/PETSc device communication to `jetsci.distributed`.
2. **Preserve Single-Process `femx` Semantics & Public Exports**:
   - Keep all existing single-process `femx` APIs, `Problem`/`FunctionSpace`/`Mesh` behavior, and all `femx.distributed.__all__` exports in `femx.__all__` intact. Never create a root `AGENTS.md` in `femx` (`test_multiphysics_architecture.py` audits repository structure and metadata).
3. **Collective SPMD Lockstep Across Degenerate Ranks**:
   - Any collective operation (`allreduce`, `allgather`, `halo_exchange_forward`, `halo_exchange_reverse_add`, `barrier`, distributed Krylov/Newton/Picard/PETSc solve) **MUST** execute in identical order and count on **all $P$ ranks** — including ranks with `0` cells, `0` owned vertices, `0` free DOFs (100% Dirichlet-clamped), `0` cells in a `RegionPhysics` material block, `0` `CohesiveInterface` elements, or only `1` shape block of a globally mixed mesh.
   - Always synchronize problem-level branch flags collectively in `_sync_collective_flags()`. Never gate a collective call on a rank-local condition!
4. **Top-Level `@jax.jit` (`traces == 1`) & Trace Detection**:
   - Never call `float()`, `int()`, `bool()`, `.item()`, or `np.asarray()` on traced JAX values inside `_solve_core` or `_solve_load_steps_scan_core`, and never mutate caches while `_in_jax_trace()` is `True`.
   - Keep `not jax._src.core.trace_ctx.is_top_level()` inside `_in_jax_trace()` so un-JITted `jax.jacfwd` and 0-arg `@jax.jit` functions never hit eager host concretization.
   - Never place Python `comm.barrier()` inside `if _in_jax_trace():` paths, and always pass device arrays (`mask`, `g_vals`, etc.) inside traced `bundle` arguments rather than closing over them inside PETSc callback closures (avoiding single-rank constant-folding of collectives inside `comm.compile_lock`).
5. **Exact Single-Reduction SPMD Autodiff & Reverse-Mode Cotangent Anchors**:
   - Apply `mark_replicated(..., comm)` **once** at the replicated input boundary of `_solve_core` and pass `replicated_params=False` to downstream distributed nonlinear/SNES solvers so gradients are never multiplied by $P$.
   - Preserve `_ad_zero_touch_scalar`, `_make_hlo_zero_fence`, `r_cond` primal residual anchors, and scan-carry `ad_anchor` $\to$ `final_anchor` dependencies so JAX `partial_eval`, `ad.backward_pass`, and XLA algebraic simplification never prune forward or transpose halo exchanges on `0`-element or linear-bulk ranks.
6. **Mixed-Mesh PyTree Key Safety & 1-Shape Rank Unwrapping**:
   - Never construct JAX PyTree `dict`s keyed by `CellType` or `(CellType, int)` (unsortable Python `Enum` keys); always normalize per-block parameters to canonical global-block `tuple`s via `_normalize_batch_param_pytree` and unwrap single-shape subdomain batches via `active_global_block_indices`.
7. **Orientation, Ownership, & Exterior Cut Cancellation**:
   - Never reorder intra-cell local vertex indices (`cells[e, :]`) during partitioning or `[owned, halo]` vertex permutation ($\det\mathbf{J} > 0$ must hold), always assign `NeumannBC` facets to their **parent bulk element's owner rank**, and always cancel inter-rank cut facets (including conforming 3D quad-vs-two-tri mixed cuts) in `exterior_boundary_facet_blocks`.
8. **Per-Rank Bulk & Cohesive State PyTree Parity Across `DistributedXFEMSpace` & AMR**:
   - Never wrap a 1-batch uncut rank (`not local_space.is_mixed`) in a 1-tuple during `transfer_distributed_state`; always match `init_subdomain_physics_state(new_space, adapted_physics)` on each rank, and always initialize empty `(0, Q_b, *var_shape)` stateful array leaves (never `None`) on ranks owning `0` cells of a stateful `RegionPhysics` block or `0` cut elements of a stateful `XFEMCohesiveContribution`.

---

## 4. Canonical Local Verification Commands

Run from `/home/ballarmk/dev/femx` with shared-GPU memory caps enabled:

```bash
# 1. Architecture, AST Solver-Ban, Forbidden-Dependency, & Public-API Audit
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 \
  pytest tests/test_multiphysics_architecture.py -v

# 2. Full Distributed Domain Decomposition, All Meshes/Physics, Top-Level JIT/AD, & PETSc Suites
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 \
  pytest tests/test_distributed_partition_and_predecomposed.py \
         tests/test_distributed_all_meshes_and_physics.py \
         tests/test_distributed_jit_ad_and_backends.py \
         tests/test_distributed_challenger_regressions.py -v
```
