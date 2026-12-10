"""GPU-native sparse matrices, preconditioners, linear and nonlinear solvers."""

from __future__ import annotations

from .linear import (
    LinearSolveInfo,
    LinearSolverConfig,
    build_preconditioner,
    resolve_solver_choices,
    solve_cg,
    solve_direct,
    solve_gmres,
    solve_linear,
)
from .nonlinear import (
    NonlinearSolveInfo,
    NonlinearSolverConfig,
    newton_solve,
)
from .preconditioners import (
    BlockJacobiPreconditioner,
    ChebyshevPreconditioner,
    IdentityPreconditioner,
    JacobiPreconditioner,
    SmoothedAggregationAMG,
)
from .sparse import (
    CSRMatrix,
    SparsityPattern,
    apply_dirichlet_csr,
    assemble_csr_data,
    build_sparsity_pattern,
    extract_nodal_blocks_csr,
)

__all__ = [
    "SparsityPattern",
    "CSRMatrix",
    "build_sparsity_pattern",
    "assemble_csr_data",
    "apply_dirichlet_csr",
    "extract_nodal_blocks_csr",
    "IdentityPreconditioner",
    "JacobiPreconditioner",
    "BlockJacobiPreconditioner",
    "ChebyshevPreconditioner",
    "SmoothedAggregationAMG",
    "LinearSolverConfig",
    "LinearSolveInfo",
    "build_preconditioner",
    "resolve_solver_choices",
    "solve_cg",
    "solve_gmres",
    "solve_direct",
    "solve_linear",
    "NonlinearSolverConfig",
    "NonlinearSolveInfo",
    "newton_solve",
]
