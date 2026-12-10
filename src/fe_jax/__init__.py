"""fe_jax: GPU-accelerated multi-physics finite element analysis library in JAX."""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

__version__ = "0.2.0"

from .fem import (
    ConstraintSystem,
    DirichletBC,
    ElementGeometry,
    FacetGeometry,
    FieldOutput,
    FunctionSpace,
    MultiPointConstraint,
    NeumannBC,
    PeriodicBC,
)
from .mesh import (
    Mesh,
    box_hex,
    box_tet,
    read_mesh,
    rectangle_quad,
    rectangle_tri,
    unit_cube_hex,
    unit_cube_tet,
    unit_interval,
    unit_square_quad,
    unit_square_tri,
    write_vtu,
)
from .physics import (
    DerivedQuantitySpec,
    HeatDiffusion,
    Hyperelasticity,
    LinearElasticity,
    PhysicsModel,
)
from .problem import Problem, Solution, SolverConfig
from .reference import (
    CellType,
    QuadratureRule,
    ReferenceElement,
    get_reference_element,
    make_quadrature,
)
from .solvers import (
    BlockJacobiPreconditioner,
    ChebyshevPreconditioner,
    CSRMatrix,
    JacobiPreconditioner,
    LinearSolveInfo,
    LinearSolverConfig,
    NonlinearSolveInfo,
    NonlinearSolverConfig,
    SmoothedAggregationAMG,
    SparsityPattern,
    newton_solve,
    solve_cg,
    solve_direct,
    solve_gmres,
)

__all__ = [
    "__version__",
    # Reference
    "CellType",
    "ReferenceElement",
    "QuadratureRule",
    "get_reference_element",
    "make_quadrature",
    # Mesh
    "Mesh",
    "unit_interval",
    "rectangle_tri",
    "unit_square_tri",
    "rectangle_quad",
    "unit_square_quad",
    "box_tet",
    "unit_cube_tet",
    "box_hex",
    "unit_cube_hex",
    "write_vtu",
    "read_mesh",
    # Core FEM
    "FunctionSpace",
    "ElementGeometry",
    "FacetGeometry",
    "DirichletBC",
    "NeumannBC",
    "PeriodicBC",
    "MultiPointConstraint",
    "ConstraintSystem",
    "FieldOutput",
    # Physics
    "PhysicsModel",
    "DerivedQuantitySpec",
    "LinearElasticity",
    "Hyperelasticity",
    "HeatDiffusion",
    # Solvers
    "CSRMatrix",
    "SparsityPattern",
    "LinearSolverConfig",
    "LinearSolveInfo",
    "NonlinearSolverConfig",
    "NonlinearSolveInfo",
    "JacobiPreconditioner",
    "BlockJacobiPreconditioner",
    "ChebyshevPreconditioner",
    "SmoothedAggregationAMG",
    "solve_cg",
    "solve_gmres",
    "solve_direct",
    "newton_solve",
    # Problem
    "SolverConfig",
    "Problem",
    "Solution",
]
