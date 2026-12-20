# `femx`

`femx` is a GPU-accelerated, differentiable, multi-physics Finite Element Analysis (FEA) library written from first principles in Python and JAX (`float64` precision by default), powered by [`jetsci`](https://github.com/AFRL-RY/jetsci) for all linear/nonlinear solvers and preconditioners.

## Highlights

- **Zero External FEA Frameworks & Bulk Mixed-Element Grids**: Reference elements (P1/P2/Q1/Q2 in 1D, 2D, and 3D), positive-weight Gauss/Duffy-Jacobi quadrature, single-shape and bulk mixed-element `Mesh`es (`CellBlock`, `FacetBlock`, `rectangle_mixed_tri_quad`, `box_mixed_tet_hex`, lossless multi-block VTU/Gmsh I/O), same-shape `ElementBatch` compilation (`FunctionSpace.batches`), and sparse CSR assembly patterns are implemented from first principles using `jax`, `jetsci`, `numpy`, and `scipy` (with optional `meshio` for VTU I/O).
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
  - Delegates 100% of CUDA-aware MPI communication, distributed Krylov/Newton/Picard + Additive Schwarz/RAS/Block-Jacobi solvers (`backend="jax"`), and distributed `PETSc.KSP`/`PETSc.SNES` (`backend="petsc"`) to `jetsci.distributed`, retaining single-trace top-level `@jax.jit` (`traces == 1`), `jax.lax.scan` load continuation, exact single-reduction SPMD automatic differentiation (`jax.grad`, `jax.jacfwd`), and collective post-processing / subdomain & gathered global `.vtu` export.

## Package Structure

```text
src/femx/
├── reference/   # CellType, ReferenceElement (deg 1 & 2), QuadratureRule, LearnedQuadrature, TrialBasis & Learned Bases
├── mesh/        # Multi-block Mesh (CellBlock, FacetBlock), tags, refinement, elevation, generators, Gmsh/Exodus/VTU I/O
├── fem/         # Manifold ElementGeometry, batched FunctionSpace (ElementBatch), ConstraintReductionPlan, Assembly, FieldOutput
├── physics/     # PhysicsModel, Elasticity, Heat, TrussPhysics, Beam3DPhysics, Heterogeneous, Plasticity, & Damage
├── ml/          # MLConstitutiveModel, MockMLConstitutiveModel, MLSolverInitializer, MockMLSolverInitializer
├── cohesive/    # CohesiveInterface, insert_cohesive_interface, Standard & ML TractionSeparationLaws
├── distributed/ # SubdomainMesh, decompose_mesh, DistributedFunctionSpace, DistributedConstraintPlan, DistributedProblem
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
    dp_sub = fx.DistributedProblem.from_subdomain(
        sub, physics, comm=comm, n_components=2,
        dirichlet_bcs=[fx.DirichletBC(nodes=left_nodes, value=[0.0, 0.0])],
        bcs_are_global=False,
    )

    cfg = fx.DistributedSolverConfig(backend="jax", method="cg", preconditioner="ras")
    jit_solve = jax.jit(lambda p: dp.solve(cfg, params=p))
    dsol = jit_solve(physics.default_params())  # traces == 1

    dsolve_owned = dp.differentiable_solve(cfg, gather=False)
    grad_p = jax.jit(jax.grad(lambda p: distributed_dot(dsolve_owned(p), dsolve_owned(p), comm)))(
        physics.default_params()
    )
    return dsol.gather_u_flat(), grad_p, dp_sub.n_dofs_global

results = group.run_spmd(spmd_worker)
```

## Examples Gallery & Single-GPU Scaling

See [examples/README.md](examples/README.md) for a visual gallery of thirteen verified, self-contained multi-physics demonstrations and isolated-process single-GPU scaling benchmarks *(note: `< 1M` DOFs are small-to-moderate scale; **large** meshes refer to tens of millions of DOFs)*:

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

## Running Tests

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 pytest tests -v
```

## Architecture, Theory, & Implementation

- [docs/ARCHITECTURE_AND_ASSESSMENT.md](docs/ARCHITECTURE_AND_ASSESSMENT.md) — Comprehensive library assessment, branch audit, production API guide, and single-GPU scaling recommendations.
- [docs/DISTRIBUTED_DOMAIN_DECOMPOSITION.md](docs/DISTRIBUTED_DOMAIN_DECOMPOSITION.md) — Distributed GPU domain decomposition architecture, subdomain/SPMD algorithms, top-level `@jax.jit` & autodiff design, and non-negotiable invariants for contributors and coding agents.
- [docs/theory.md](docs/theory.md) — Mathematical conventions, weak-form formulations, boundary condition elimination, derived-quantity projection, and implicit differentiation details.

## Public Release Information

Distribution Statement A. Approved for public release: distribution is unlimited. Case #: AFRL-2025-4644
