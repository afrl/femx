# `femx`

`femx` is a GPU-accelerated, differentiable, multi-physics Finite Element Analysis (FEA) library written from first principles in Python and JAX (`float64` precision by default), powered by [`jetsci`](https://github.com/AFRL-RY/jetsci) for all linear/nonlinear solvers and preconditioners.

> **Feature Guide & Compatibility Matrix:** See **[`docs/FEATURES_AND_LIMITATIONS.md`](docs/FEATURES_AND_LIMITATIONS.md)** for a dual-lens mathematical and engineering guide covering all Phase 1 & Phase 2 capabilities, constitutive/cohesive mesh-sizing rules, discrete XFEM vs. continuum damage-plasticity selection for composites, 2D plane-state compatibility, and explicit feature-combination limitations.

## Highlights

- **Zero External FEA Frameworks, Arbitrary-$p$ Spaces, & Bulk Mixed-Element Grids**: Reference elements (arbitrary polynomial degree $p \ge 1$ in 1D, 2D, and 3D), positive-weight Gauss/Duffy-Jacobi quadrature, single-shape and bulk mixed-element `Mesh`es (`CellBlock`, `FacetBlock`, `rectangle_mixed_tri_quad`, `box_mixed_tet_hex`, `Mesh.with_cell_degrees`, lossless multi-block VTU/Gmsh I/O), same-shape `ElementBatch` compilation (`FunctionSpace.batches`), and sparse CSR assembly patterns are implemented from first principles using `jax`, `jetsci`, `numpy`, and `scipy` (with optional `meshio` for VTU I/O).
- **Non-Conforming $hp$-Adaptivity, Error Estimators, & Bound-Preserving State Projection (`femx.amr`)**:
  - Automatic arbitrary-degree hanging-node/edge/face continuity constraints (`build_hp_constraints`, Minimum-Degree Rule + hierarchical bubble restriction) across 2D, 3D, and hybrid `TRI+QUAD` / `TET+HEX` meshes.
  - Forest-of-trees `AdaptiveMesh` supporting 2:1-balanced $h$-refinement, $p$-enrichment/$p$-coarsening, and sibling $h$-coarsening paired with physics-agnostic `kelly_error_estimator`, `zz_error_estimator`, Legendre/PKD `estimate_hp_smoothness`, and Dörfler/fixed-fraction/threshold marking (`mark_elements`, `mark_hp_elements`).
  - Bound- and invariant-preserving quadrature state projections (`transfer_state`, `transfer_xfem_state`, `transfer_distributed_state`, `PhysicsModel.sanitize_projected_state`) transferring history-dependent plasticity and continuum damage states across $h$-, $p$-, $hp$-coarsening, and XFEM cut updates without overshoots ($d \in [0, d_{\max}]$, $\bar{\varepsilon}^p \ge 0$) in both single-process and `femx.distributed` execution.
- **Unfitted XFEM Interfaces, Evolving Cohesive Cracks, & Changing-DoF Reuse (`femx.xfem`, `IncrementalProblem`)**:
  - Shifted Partition-of-Unity `XFEMSpace` & `XFEMProblem` (`HeavisideEnrichment`, `CohesiveHeavisideEnrichment`, `RidgeEnrichment`, 4-mode Westergaard `CrackTipBranchEnrichment`, `CustomEnrichment`) with two-stage `support_tol` sliver/Gram-Schur conditioning guards, recursive subcell simplex quadrature (`build_cut_quadrature`), `BimaterialPhysics`, and Annavarapu–Hansbo weighted `InterfaceJumpContribution` & `NitscheInterfaceContribution`.
  - 2D and 3D evolving cohesive XFEM cracks (`EvolvingCrack2D`, `EvolvingCrack3D`, stateful `XFEMCohesiveContribution`, `transfer_xfem_cohesive_state`, `CrackPropagationConfig`, `EvolvingCohesiveCrackProblem`, `DistributedEvolvingCohesiveCrackProblem`) holding the crack stationary below $\delta_{\text{crit}}$ and extending + re-equilibrating the cohesive surface across elements (coplanar or `"max_hoop_stress"` kinking in 2D; bowed/polygonal fronts in 3D) when crack-front opening reaches $\delta_{\text{crit}}$.
  - Changing-DoF `IncrementalProblem` and `DistributedIncrementalProblem` reusing unchanged element geometries, stiffnesses, `IncrementalCSRPlan` scatter maps, Jacobi/Block-Jacobi preconditioner blocks (`ReuseStats`), and projected history states across localized AMR and XFEM updates.
- **End-to-End Top-Level `jax.jit`, GPU (CUDA) Assembly, & `jetsci`-Backed Solvers**:
  - Directly `@jax.jit`-traceable `Problem.solve(...)` and `jax.lax.scan`-compiled `Problem.solve_load_steps(...)` returning JAX PyTree `Solution` / `LoadStepSolutions`, with zero-retrace dynamic `vertices`, `dirichlet_values`, and `neumann_values` inputs and pure-JAX sparse `ConstraintReductionPlan` (`PeriodicBC`, `MultiPointConstraint`).
  - Precomputed `int32` CSR sparsity pattern & single-kernel GPU scatter-add assembly (`femx.fem.sparse`), producing `jetsci.jax_linear.CSRMatrix` operators across single-shape, mixed-grid, and `ElementContribution`-coupled problems.
  - Analytical-tangent single-`einsum` linear element stiffness evaluation with automatic `vmap(jacfwd)` fallback for nonlinear/custom physics.
  - $O(\text{nnz})$ symmetric Dirichlet elimination preserving exact SPD structure.
  - All linear/nonlinear solvers and GPU-native preconditioners are provided by `jetsci` (`jetsci.jax_linear` and `jetsci.jax_newton_raph`), including `JacobiPreconditioner`, `BlockJacobiPreconditioner` (with exact roller-BC block masking), `ChebyshevPreconditioner` (100% on-device & AD-safe), `SmoothedAggregationAMG` + Symbolic-Numeric `AMGSymbolicHierarchy` (100% top-level `jax.jit` & AD compatible), pure-JAX GPU `solve_cg`, right-preconditioned restarted `solve_gmres`, `solve_direct`, and damped `newton_solve` / `picard_solve` with Armijo backtracking and IEEE-754 `NaN` guards.
- **End-to-End Automatic Differentiation**: Forward (`jax.jacfwd`) and reverse (`jax.grad`) sensitivities via `Problem.differentiable_solve(wrt="physics" | "basis" | "both" | "contributions" | "all")` and `Problem.differentiable_step()` delegating to `jetsci`'s `jax.lax.custom_linear_solve` and Implicit Function Theorem `@jax.custom_jvp` Newton & Picard solvers.
- **Heterogeneous Materials & Machine-Learned Mechanics**:
  - Differentiable spatial fields (`evaluate_spatial_field`), SIMP topology density (`simp_penalized_modulus`), Halpin–Tsai steered-fiber micromechanics (`halpin_tsai_orthotropic`), and compositional `HeterogeneousPhysics` + multi-subdomain `RegionPhysics`.
  - Pure-JAX neural & analytical learned trial bases (`BubbleMLPBasis`, `PartitionOfUnityMLPBasis`, `CustomTrialBasis`, `MockLearnedBasis`) with Petrov–Galerkin test spaces (`HierarchicalTestBasis`), batched Schur static condensation, and $C^2$ Hessian validation (`validate_learned_basis`).
  - Machine-learned constitutive models (`MLConstitutiveModel`, `init_strain_energy_mlp`, `MockMLConstitutiveModel`) and physics-informed / surrogate solver initializers (`MLSolverInitializer`, `MockMLSolverInitializer`).
- **Composite Plasticity, Continuum Damage, Cohesive Zones, & 1D Structural Mechanics**:
  - Unidirectional PMC plasticity (`SunChenCompositePlasticity`), tension–compression asymmetric `TsaiWuPlasticity`, Hill 1948 `OrthotropicPlasticity`, Chennie's event-resolved epoxy continuum damage (`ChennieMatrixDamage`), intralaminar Hashin/MLT ply damage (`CompositeContinuumDamage`), and Simo–Ju `IsotropicContinuumDamage`.
  - 2D/3D zero-thickness cohesive zone interface elements (`CohesiveInterface`, `insert_cohesive_interface`) with `BilinearCohesiveLaw` (Benzeggagh–Kenane mixed-mode), `ExponentialCohesiveLaw`, `TrapezoidalCohesiveLaw`, and `MLTractionSeparationLaw` / `MockMLTractionSeparationLaw`.
  - Embedded 1D/2D/3D nonlinear structural trusses (`TrussPhysics`, `TrussStrainMeasure`) and 3D linear, Bhamidipati frozen-frame, and variational geodesic corotational structural beams (`Beam3DPhysics`, `BeamSection`, `BeamDof`, `BeamFormulation`) in `femx.physics` (with textile/tow mechanics and filament contact layered in the companion [`texmechx`](https://github.com/afrl/texmechx) package).
- **Distributed GPU Domain Decomposition (`femx.distributed`)**:
  - Supports both **startup full-mesh decomposition** (`decompose_mesh`, `DistributedProblem.from_problem`) via first-principles multi-block graph/inertial/RCB/greedy partitioning and **pre-decomposed subdomain ingestion** (`SubdomainMesh.from_predecomposed`, `negotiate_subdomain_mesh`, `DistributedProblem.from_subdomain`) with inter-rank cut cancellation (`exterior_boundary_facet_blocks`) and cross-rank periodic matching (`match_periodic_boundaries_distributed`) across all 1D/2D/3D/mixed/manifold/Petrov–Galerkin meshes and physics models.
  - Full SPMD parity for $hp$-AMR, state projection, unfitted XFEM, changing-DoF reuse, and evolving cohesive XFEM cracks (`DistributedAdaptiveProblem`, `DistributedXFEMSpace`, `DistributedXFEMProblem`, `DistributedIncrementalProblem`, `DistributedEvolvingCohesiveCrackProblem`, `transfer_distributed_state`).
  - Delegates 100% of CUDA-aware MPI communication, distributed Krylov/Newton/Picard + Additive Schwarz/RAS/Block-Jacobi solvers (`backend="jax"`), and distributed `PETSc.KSP`/`PETSc.SNES` (`backend="petsc"`) to `jetsci.distributed`, retaining single-trace top-level `@jax.jit` (`traces == 1`), `jax.lax.scan` load continuation, exact single-reduction SPMD automatic differentiation (`jax.grad`, `jax.jacfwd`), and collective post-processing / subdomain & gathered global `.vtu` export.

## Package Structure

```text
src/femx/
├── reference/   # CellType, ReferenceElement (arbitrary p >= 1), QuadratureRule, LearnedQuadrature, TrialBasis & HierarchicalTestBasis
├── mesh/        # Multi-block Mesh (CellBlock, FacetBlock), tags, refinement, degree elevation/with_cell_degrees, generators, Gmsh/Exodus/VTU I/O
├── fem/         # Manifold ElementGeometry, batched FunctionSpace, hanging-node build_hp_constraints, ConstraintReductionPlan, IncrementalProblem
├── amr/         # AdaptiveMesh forest, Kelly/ZZ/hp-smoothness estimators, Dörfler marking, transfer_solution, & bound-preserving transfer_state
├── xfem/        # LevelSetGeometry, EvolvingCrack2D/3D, PU enrichments, CutElementQuadrature, XFEMSpace/Problem, & EvolvingCohesiveCrackProblem
├── physics/     # PhysicsModel, Elasticity, Heat, TrussPhysics, Beam3DPhysics, Heterogeneous, RegionPhysics, Plasticity, & Continuum Damage
├── ml/          # MLConstitutiveModel, MockMLConstitutiveModel, MLSolverInitializer, MockMLSolverInitializer
├── cohesive/    # CohesiveInterface, insert_cohesive_interface, Standard & ML TractionSeparationLaws
├── distributed/ # SubdomainMesh, DistributedFunctionSpace/XFEMSpace, DistributedProblem/Adaptive/Incremental/EvolvingCohesiveCrackProblem
├── problem.py   # SolverConfig, Problem, PyTree Solution & LoadStepSolutions (top-level JIT solve, scan load steps, AD via jetsci)
└── __init__.py  # Authoritative top-level public API
```

## Installation

Install your local `jetsci` checkout into the active environment before installing `femx`:

```bash
python -m venv .venv
source .venv/bin/activate

# Install local jetsci dependency first
pip install -e /path/to/jetsci

# Core (CPU)
pip install -e .

# CUDA 12 GPU + optional VTU I/O + pytest
pip install -e ".[cuda12,io,dev]"
```

## Quick Start

### 2D Linear Elasticity with Stress & Strain Output

```python
import jax.numpy as jnp
import femx as fx

mesh = fx.rectangle_quad(32, 32, bounds=((0.0, 2.0), (0.0, 1.0)), degree=1)
space = fx.FunctionSpace(mesh, n_components=2)
physics = fx.LinearElasticity(E=210.0, nu=0.3, dim=2, formulation="plane_stress")

left_clamp = fx.DirichletBC.from_predicate(
    mesh, lambda x: jnp.isclose(x[:, 0], 0.0), value=[0.0, 0.0]
)
right_traction = fx.NeumannBC.on_boundary(
    mesh, lambda x: jnp.isclose(x[:, 0], 2.0), value=[1.0, 0.0]
)

problem = fx.Problem(space, physics, dirichlet_bcs=[left_clamp], neumann_bcs=[right_traction])
sol = problem.solve(fx.SolverConfig(method="cg", preconditioner="auto"))

stress = sol.compute_derived("stress")       # FieldOutput: (E, Q, 2, 2)
strain = sol.compute_derived("strain")       # FieldOutput: (E, Q, 2, 2)
vm = sol.compute_derived("von_mises")        # FieldOutput: (E, Q)
nodal_vm = vm.nodal_values("consistent_l2")  # Consistent L2 nodal projection
```

### 2D Heat Diffusion with Fourier Heat Flux

```python
import jax.numpy as jnp
import femx as fx

mesh = fx.rectangle_quad(64, 64, degree=1)
space = fx.FunctionSpace(mesh, n_components=1)
physics = fx.HeatDiffusion(conductivity=2.5, dim=2)

bcs = [
    fx.DirichletBC.from_predicate(mesh, lambda x: jnp.isclose(x[:, 0], 0.0), value=0.0),
    fx.DirichletBC.from_predicate(mesh, lambda x: jnp.isclose(x[:, 0], 1.0), value=100.0),
]

problem = fx.Problem(space, physics, dirichlet_bcs=bcs)
sol = problem.solve(fx.SolverConfig(method="cg", preconditioner="amg"))

flux = sol.compute_derived("heat_flux")  # q = -k * grad(T)
cell_flux = flux.cell_values             # Volume-weighted element averages
```

### Extending to Custom Physics

Subclass `fx.PhysicsModel` to add any scalar or vector weak-form PDE and derived quantities without touching core FEA infrastructure:

```python
import jax.numpy as jnp
import femx as fx

class ScreenedPoisson(fx.PhysicsModel):
    is_linear = True
    is_symmetric = True

    def __init__(self, k: float, c: float, dim: int = 2):
        self.dim = dim
        self.n_components = 1
        self._params = {"k": jnp.asarray(k, dtype=jnp.float64), "c": jnp.asarray(c, dtype=jnp.float64)}

    def default_params(self):
        return dict(self._params)

    def residual_integrand(self, u_q, grad_u_q, x_q, params):
        return params["c"] * u_q, params["k"] * grad_u_q

    def material_tangent(self, x_q, params):
        return (params["k"] * jnp.eye(self.dim))[None, :, None, :]

    def reaction_tangent(self, x_q, params):
        return jnp.array([[params["c"]]])

    def derived_quantities(self):
        return {
            "flux": fx.DerivedQuantitySpec(
                name="flux",
                evaluator=lambda u_q, grad_u_q, x_q, p: -p["k"] * grad_u_q[..., 0, :],
            )
        }
```

### Top-Level `jax.jit` & Differentiating Through a Solve

```python
import jax

# Direct top-level JIT (including dynamic vertices / BC values & Symbolic-Numeric AMG)
jit_solve = jax.jit(lambda p, v: problem.solve(fx.SolverConfig(preconditioner="amg"), params=p, vertices=v))
sol = jit_solve(physics.default_params(), jnp.asarray(mesh.vertices))

# Reverse-mode AD wrt physics, basis, quadrature, contributions, or dynamic geometry/BCs
solve_u = problem.differentiable_solve()
grad_params = jax.grad(lambda p: jnp.sum(solve_u(p) ** 2))(physics.default_params())
```

### Distributed GPU Domain Decomposition (`from_problem` & `from_subdomain` under `@jax.jit`)

```python
import jax
import jax.numpy as jnp
import femx as fx
from jetsci.distributed import InProcessCommGroup, MPICommunicator, distributed_dot

# Use MPICommunicator() under mpirun, or InProcessCommGroup locally on 1+ GPUs
group = InProcessCommGroup(size=4, cuda_aware=True)
dd = fx.decompose_mesh(mesh, 4, method="graph")

def spmd_worker(comm):
    # (a) Startup full-mesh decomposition:
    dp = fx.DistributedProblem.from_problem(problem, comm=comm)

    # (b) Or pre-decomposed subdomain ingestion (no global Mesh required on rank):
    sub = fx.negotiate_subdomain_mesh(dd.subdomain(comm.rank), comm)
    left_nodes = fx.exterior_boundary_vertices(sub, comm, lambda x: jnp.isclose(x[:, 0], 0.0))
    local_bcs = [fx.DirichletBC(nodes=left_nodes, value=[0.0, 0.0])] if left_nodes.size > 0 else []
    dp_sub = fx.DistributedProblem.from_subdomain(
        sub, physics, comm=comm, n_components=2,
        dirichlet_bcs=local_bcs,
        bcs_are_global=False,
    )

    cfg = fx.DistributedSolverConfig(backend="jax", method="gmres", preconditioner="ras")
    jit_solve = jax.jit(lambda p: dp.solve(cfg, params=p))
    dsol = jit_solve(physics.default_params())  # traces == 1

    dsolve_owned = dp.differentiable_solve(cfg, gather=False)
    grad_p = jax.jit(jax.grad(lambda p: distributed_dot(dsolve_owned(p), dsolve_owned(p), comm)))(
        physics.default_params()
    )
    return dsol.gather_u_flat(), grad_p, dp_sub.n_dofs_global

results = group.run_spmd(spmd_worker)
```

### $hp$-Adaptive Mesh Refinement with Bound-Preserving Plasticity State Projection

```python
import jax.numpy as jnp
import femx as fx

mesh = fx.rectangle_quad(12, 12, bounds=((0.0, 1.0), (0.0, 1.0)), degree=1)
hierarchy = fx.AdaptiveMesh(mesh)
physics = fx.OrthotropicPlasticity.isotropic(
    E=70_000.0, nu=0.33, sigma_y0=250.0, H_iso=1_500.0, dim=2, formulation="plane_strain"
)

ip = fx.IncrementalProblem(
    mesh,
    physics,
    hierarchy=hierarchy,
    dirichlet_bcs_fn=lambda m: [
        fx.DirichletBC.from_predicate(m, lambda x: jnp.isclose(x[:, 0], 0.0), value=[0.0, 0.0]),
        fx.DirichletBC.from_predicate(m, lambda x: jnp.isclose(x[:, 0], 1.0), value=[0.008, 0.0]),
    ],
)

sol_0 = ip.solve(fx.SolverConfig(method="cg", preconditioner="block_jacobi", line_search=True))
eta = fx.kelly_error_estimator(sol_0)
alpha = fx.estimate_hp_smoothness(sol_0)
ref_mask, coar_mask, p_changes = fx.mark_hp_elements(
    eta, alpha, hierarchy.leaf_degrees, strategy="dorfler", refine_fraction=0.25, max_degree=3
)

# Adapts mesh with 2:1 balance + hanging-node MPCs and automatically projects ip.state
# with Barth-Jespersen/Zhang-Shu bound limiting (epbar >= 0, tr(eps_p) == 0):
delta = ip.adapt(refine_cells=ref_mask, coarsen_cells=coar_mask, p_changes=p_changes)
sol_1 = ip.solve(fx.SolverConfig(method="cg", preconditioner="block_jacobi", line_search=True), load_scale=1.25)
```

### Evolving Cohesive XFEM Crack Propagation (2D & 3D)

```python
import jax.numpy as jnp
import femx as fx

mesh = fx.rectangle_quad(24, 15, bounds=((0.0, 3.0), (0.0, 2.0)), degree=1)
physics = fx.LinearElasticity(E=3_500.0, nu=0.35, dim=2, formulation="plane_strain")
crack = fx.EvolvingCrack2D([[0.0, 1.0], [0.65, 1.0]], is_open_start=True)
law = fx.BilinearCohesiveLaw(K_n=1.0e5, sigma_max=45.0, tau_max=60.0, G_Ic=0.35, G_IIc=0.80, dim=2)

bcs = [fx.DirichletBC.from_predicate(mesh, lambda x: jnp.isclose(x[:, 1], 0.0), value=[0.0, 0.0])]
nbcs = [fx.NeumannBC.on_boundary(mesh, lambda x: jnp.isclose(x[:, 1], 2.0), value=[0.0, 35.0])]

ecp = fx.EvolvingCohesiveCrackProblem(
    mesh,
    physics,
    crack=crack,
    cohesive_law=law,
    propagation=fx.CrackPropagationConfig(direction_mode="coplanar", max_extensions_per_step=1),
    dirichlet_bcs=bcs,
    neumann_bcs=nbcs,
)

# Crack stays stationary below initiation opening and extends across elements above threshold:
history = ecp.solve_load_steps(
    [0.01, 0.45, 0.80, 1.15],
    solver=fx.SolverConfig(method="gmres", preconditioner="block_jacobi", line_search=True),
)
```

## Examples Gallery & Single-GPU Scaling

See [examples/README.md](examples/README.md) for a visual gallery of eighteen verified, self-contained multi-physics demonstrations and isolated-process single-GPU scaling benchmarks *(note: `< 1M` DOFs are small-to-moderate scale; **large** meshes refer to tens of millions of DOFs)*:

- [`01_cantilever_2d`](examples/01_cantilever_2d/README.md) — 2D Timoshenko cantilever beam (plane-stress Q2 quads, $O(h^3)$/$O(h^2)$ convergence)
- [`02_plate_hole_orthotropic`](examples/02_plate_hole_orthotropic/README.md) — Plate with circular hole: isotropic Kirsch vs orthotropic composite Lekhnitskii stress concentration
- [`03_cantilever_3d`](examples/03_cantilever_3d/README.md) — 3D Hex8 cantilever beam under combined bending, torsion, and Poisson anticlastic curvature
- [`04_hyperelastic_cook`](examples/04_hyperelastic_cook/README.md) — 2D finite-strain Neo-Hookean Cook's membrane (Newton–Raphson + Armijo vs linear elasticity)
- [`05_heat_anisotropic`](examples/05_heat_anisotropic/README.md) — 2D rotated orthotropic $\mathbf{K}(\theta)$ and nonlinear temperature-dependent $k(T)$ heat diffusion
- [`06_custom_physics_ad`](examples/06_custom_physics_ad/README.md) — Custom `ScreenedPoisson(PhysicsModel)` with end-to-end reverse-mode AD PDE-constrained optimization
- [`07_composite_elastoplastic_inclusion`](examples/07_composite_elastoplastic_inclusion/README.md) — Multi-region composite plate (`RegionPhysics`, Hill 1948 `OrthotropicPlasticity`, discontinuous stress projection, & cross-region AD)
- [`08_heterogeneous_ml_mechanics`](examples/08_heterogeneous_ml_mechanics/README.md) — Halpin–Tsai steered-fiber composite plate, `MLConstitutiveModel`, `MLSolverInitializer`, & Petrov–Galerkin `MockLearnedBasis` / `BubbleMLPBasis`
- [`09_composite_damage_cohesive`](examples/09_composite_damage_cohesive/README.md) — `ChennieMatrixDamage` event-resolved AD, `SunChenCompositePlasticity`, `CompositeContinuumDamage`, & cohesive zone delamination (`Bilinear`, `Exponential`, `Trapezoidal`, `MockML`)
- [`10_structural_beams_and_trusses`](examples/10_structural_beams_and_trusses/README.md) — 3D variational corotational beam $150^\circ$ elastica roll-up, nonlinear pre-tensioned `TrussPhysics` cable net, & 3D arch snap-through via `Problem.update_bcs`
- [`11_single_gpu_scaling`](examples/11_single_gpu_scaling/README.md) — Isolated-process moderate-scale single-GPU scaling up to $64^3$ `Hex8` (`823,875` `float64` DOFs on a 6 GiB laptop GPU) and 3D ML-initialized hyperelasticity (`151,959` DOFs)
- [`12_ml_learned_quadrature`](examples/12_ml_learned_quadrature/README.md) — Differentiable & machine-learned quadrature (`MockLearnedQuadrature`, `ParameterizedQuadrature`, & element-adaptive `AdaptiveMLPQuadrature` with exact centroid projection)
- [`13_mixed_grids_and_top_level_jit`](examples/13_mixed_grids_and_top_level_jit/README.md) — Bulk 2D/3D mixed-element grids (`Q2+P2` `QUAD+TRI`, `Hex8+Tet4`, lossless multi-block VTU I/O), direct `@jax.jit(Problem.solve)` with dynamic traced geometry/BCs & shape AD, `jax.lax.scan` `solve_load_steps()` with JIT AMG, & pure-JAX sparse `PeriodicBC`+MPC RVE
- [`14_hp_amr_and_state_projection`](examples/14_hp_amr_and_state_projection/README.md) — Non-conforming $hp$-AMR with hanging-node constraints, Kelly/ZZ/$hp$-smoothness estimators, Dörfler refine/coarsen cycles, & bound-preserving `OrthotropicPlasticity` history projection (`transfer_state` & `transfer_distributed_state`)
- [`15_xfem_interfaces_and_incremental_reuse`](examples/15_xfem_interfaces_and_incremental_reuse/README.md) — Unfitted `SphereLevelSet`/`AnalyticalLevelSet` `RidgeEnrichment` + `BimaterialPhysics`, curved `NitscheInterfaceContribution`, LEFM `CrackTipBranchEnrichment`, changing-DoF `IncrementalProblem`/`DistributedIncrementalProblem` reuse, & pre-decomposed RAS + SPMD AD parity
- [`16_evolving_cohesive_xfem_cracks`](examples/16_evolving_cohesive_xfem_cracks/README.md) — 2D & 3D evolving cohesive XFEM cracks (`EvolvingCrack2D` coplanar & mixed-mode `"max_hoop_stress"` kinking, `EvolvingCrack3D` front extension, `EvolvingCohesiveCrackProblem`, & `DistributedEvolvingCohesiveCrackProblem` parity)
- [`17_pmc_microscale_discrete_damage_plasticity`](examples/17_pmc_microscale_discrete_damage_plasticity/README.md) — Microscale carbon/epoxy PMC RVE discrete cohesive XFEM cracking (`EvolvingCrack2D` + `BilinearCohesiveLaw`) coupled with pressure-sensitive Raghava matrix plasticity (`TsaiWuPlasticity.polymer_raghava` + `transfer_xfem_state`)
- [`18_pmc_microscale_continuum_vs_discrete_comparison`](examples/18_pmc_microscale_continuum_vs_discrete_comparison/README.md) — Crack-band-calibrated continuum epoxy damage-plasticity (`ChennieMatrixDamage`) on the matched PMC RVE with direct quantitative head-to-head comparison against discrete cohesive XFEM (Example 17)

## Running Tests

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 pytest tests -v
```

## Architecture, Theory, & Implementation

- [docs/FEATURES_AND_LIMITATIONS.md](docs/FEATURES_AND_LIMITATIONS.md) — Authoritative dual-lens feature reference, variational & fracture mechanics guide, 2D plane-state compatibility table, and explicit feature-combination compatibility matrix.
- [docs/ARCHITECTURE_AND_ASSESSMENT.md](docs/ARCHITECTURE_AND_ASSESSMENT.md) — Comprehensive library assessment, branch audit, production API guide, and single-GPU scaling recommendations.
- [docs/DISTRIBUTED_DOMAIN_DECOMPOSITION.md](docs/DISTRIBUTED_DOMAIN_DECOMPOSITION.md) — Distributed GPU domain decomposition architecture, subdomain/SPMD algorithms, top-level `@jax.jit` & autodiff design, and non-negotiable invariants for contributors and coding agents.
- [docs/theory.md](docs/theory.md) — Mathematical conventions, weak-form formulations, $hp$ hanging-node constraints, shifted XFEM & cohesive crack mechanics, bound-preserving state projection, and implicit differentiation details.

## Public Release Information

Distribution Statement A. Approved for public release: distribution is unlimited. Case #: AFRL-2025-4644
