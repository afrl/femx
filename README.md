# `fe_jax` (`fea-in-jax`)

`fe_jax` is a GPU-accelerated, differentiable, multi-physics Finite Element Analysis (FEA) library written from first principles in Python and JAX (`float64` precision by default).

## Highlights

- **Zero External FEA Frameworks**: Reference elements (P1/P2/Q1/Q2 in 1D, 2D, and 3D), positive-weight Gauss/Duffy-Jacobi quadrature, structured meshing and uniform refinement, vectorized GPU assembly, sparse CSR operators, preconditioners, and linear/nonlinear solvers are implemented from first principles using only `jax`, `numpy`, and `scipy` (with optional `meshio` for VTU I/O).
- **GPU (CUDA) Optimized Solvers**:
  - Precomputed `int32` CSR sparsity pattern & single-kernel GPU scatter-add assembly.
  - Analytical-tangent single-`einsum` linear element stiffness evaluation with automatic `vmap(jacfwd)` fallback for nonlinear/custom physics.
  - $O(\text{nnz})$ symmetric Dirichlet elimination preserving exact SPD structure.
  - GPU-native preconditioners: `JacobiPreconditioner`, `BlockJacobiPreconditioner` (with exact roller-BC block masking), `ChebyshevPreconditioner` (100% on-device & AD-safe), and first-principles `SmoothedAggregationAMG` (vectorized setup + GPU symmetric V-cycle).
  - Pure-JAX GPU `solve_cg`, right-preconditioned restarted `solve_gmres`, `solve_direct`, and damped `newton_solve` with Armijo backtracking and IEEE-754 `NaN` guards.
- **End-to-End Automatic Differentiation**: Forward (`jax.jacfwd`) and reverse (`jax.grad`) sensitivities via `Problem.differentiable_solve()` using `jax.lax.custom_linear_solve` and Implicit Function Theorem `@jax.custom_jvp` for nonlinear solves.
- **Multi-Physics & Derived Quantities**: Linear elasticity (isotropic & orthotropic, 1D / 2D plane strain & plane stress / 3D), finite-strain hyperelasticity (compressible Neo-Hookean & St. Venant-Kirchhoff), and linear/anisotropic/nonlinear heat diffusion share the exact same discretization, assembly, solver, and post-processing infrastructure.

## Package Structure

```text
src/fe_jax/
├── reference/   # CellType, ReferenceElement (deg 1 & 2), QuadratureRule
├── mesh/        # Mesh, boundary queries, refinement, quadratic elevation, generators, optional VTU I/O
├── solvers/     # SparsityPattern, CSRMatrix, Jacobi/BlockJacobi/Chebyshev/AMG, CG/GMRES/Direct/Newton
├── fem/         # ElementGeometry, FacetGeometry, FunctionSpace, BCs/Constraints, Assembly, FieldOutput
├── physics/     # PhysicsModel, DerivedQuantitySpec, LinearElasticity, Hyperelasticity, HeatDiffusion
├── problem.py   # SolverConfig, Problem, Solution
└── __init__.py  # Authoritative top-level public API
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate

# Core (CPU)
pip install -e .

# CUDA 12 GPU + optional VTU I/O + pytest
pip install -e ".[cuda12,io,dev]"
```

## Quick Start

### 2D Linear Elasticity with Stress & Strain Output

```python
import jax.numpy as jnp
import fe_jax as fe

mesh = fe.rectangle_quad(32, 32, bounds=((0.0, 2.0), (0.0, 1.0)), degree=1)
space = fe.FunctionSpace(mesh, n_components=2)
physics = fe.LinearElasticity(E=210.0, nu=0.3, dim=2, formulation="plane_stress")

left_clamp = fe.DirichletBC.from_predicate(
    mesh, lambda x: jnp.isclose(x[:, 0], 0.0), value=[0.0, 0.0]
)
right_traction = fe.NeumannBC.on_boundary(
    mesh, lambda x: jnp.isclose(x[:, 0], 2.0), value=[1.0, 0.0]
)

problem = fe.Problem(space, physics, dirichlet_bcs=[left_clamp], neumann_bcs=[right_traction])
sol = problem.solve(fe.SolverConfig(method="cg", preconditioner="auto"))

stress = sol.compute_derived("stress")       # FieldOutput: (E, Q, 2, 2)
strain = sol.compute_derived("strain")       # FieldOutput: (E, Q, 2, 2)
vm = sol.compute_derived("von_mises")        # FieldOutput: (E, Q)
nodal_vm = vm.nodal_values("consistent_l2")  # Consistent L2 nodal projection
```

### 2D Heat Diffusion with Fourier Heat Flux

```python
import jax.numpy as jnp
import fe_jax as fe

mesh = fe.rectangle_quad(64, 64, degree=1)
space = fe.FunctionSpace(mesh, n_components=1)
physics = fe.HeatDiffusion(conductivity=2.5, dim=2)

bcs = [
    fe.DirichletBC.from_predicate(mesh, lambda x: jnp.isclose(x[:, 0], 0.0), value=0.0),
    fe.DirichletBC.from_predicate(mesh, lambda x: jnp.isclose(x[:, 0], 1.0), value=100.0),
]

problem = fe.Problem(space, physics, dirichlet_bcs=bcs)
sol = problem.solve(fe.SolverConfig(method="cg", preconditioner="amg"))

flux = sol.compute_derived("heat_flux")  # q = -k * grad(T)
cell_flux = flux.cell_values             # Volume-weighted element averages
```

### Extending to Custom Physics

Subclass `fe.PhysicsModel` to add any scalar or vector weak-form PDE and derived quantities without touching core FEA infrastructure:

```python
import jax.numpy as jnp
import fe_jax as fe

class ScreenedPoisson(fe.PhysicsModel):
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
            "flux": fe.DerivedQuantitySpec(
                name="flux",
                evaluator=lambda u_q, grad_u_q, x_q, p: -p["k"] * grad_u_q[..., 0, :],
            )
        }
```

### Differentiating Through a Solve

```python
import jax

solve_u = problem.differentiable_solve()
grad_params = jax.grad(lambda p: jnp.sum(solve_u(p) ** 2))(physics.default_params())
```

## Running Tests

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 pytest tests -v
```

## Theory and Implementation

See [docs/theory.md](docs/theory.md) for mathematical conventions, weak-form formulations, boundary condition elimination, derived-quantity projection, and implicit differentiation details.

## Public Release Information

Distribution Statement A. Approved for public release: distribution is unlimited. Case #: AFRL-2025-4644
