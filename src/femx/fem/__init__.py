"""Physics-agnostic finite element discretization, boundary conditions, assembly, and fields."""

from jetsci.jax_linear import CSRMatrix

from .assembly import (
    ElementContribution,
    assemble_element_stiffness,
    assemble_element_stiffness_blocks,
    assemble_external_load,
    assemble_interior_body_load,
    assemble_internal_residual,
    assemble_nodal_diagonal_blocks,
    assemble_residual,
    assemble_tangent_csr,
    extract_nodal_diagonal_blocks,
    make_matrix_free_operator,
    recover_condensed_interior_dofs,
    update_quadrature_state,
)
from .bcs import (
    CompiledDirichletBC,
    ConstraintReductionPlan,
    ConstraintSystem,
    DirichletBC,
    MultiPointConstraint,
    NeumannBC,
    PeriodicBC,
    compile_dirichlet_bcs,
    compile_dirichlet_values_jax,
    integrate_neumann_bc,
    integrate_neumann_bc_dofs,
)
from .fields import FieldOutput
from .hanging import build_hp_constraints
from .incremental import IncrementalProblem, ReuseStats
from .geometry import (
    ElementGeometry,
    FacetGeometry,
    compute_element_geometry,
    compute_element_geometry_from_tabulated,
    compute_facet_geometry,
    compute_facet_geometry_from_tabulated,
    evaluate_basis_physical,
)
from .space import ElementBatch, FunctionSpace
from .sparse import (
    SparsityPattern,
    apply_dirichlet_csr,
    assemble_csr_data,
    build_coupled_sparsity_pattern,
    build_sparsity_pattern,
)

__all__ = [
    "CSRMatrix",
    "SparsityPattern",
    "build_sparsity_pattern",
    "build_coupled_sparsity_pattern",
    "assemble_csr_data",
    "apply_dirichlet_csr",
    "ElementGeometry",
    "FacetGeometry",
    "compute_element_geometry",
    "compute_element_geometry_from_tabulated",
    "compute_facet_geometry",
    "compute_facet_geometry_from_tabulated",
    "evaluate_basis_physical",
    "ElementBatch",
    "FunctionSpace",
    "DirichletBC",
    "CompiledDirichletBC",
    "NeumannBC",
    "MultiPointConstraint",
    "PeriodicBC",
    "ConstraintReductionPlan",
    "ConstraintSystem",
    "build_hp_constraints",
    "ReuseStats",
    "IncrementalProblem",
    "compile_dirichlet_bcs",
    "compile_dirichlet_values_jax",
    "integrate_neumann_bc",
    "integrate_neumann_bc_dofs",
    "ElementContribution",
    "assemble_external_load",
    "assemble_interior_body_load",
    "assemble_internal_residual",
    "assemble_residual",
    "assemble_element_stiffness",
    "assemble_element_stiffness_blocks",
    "assemble_tangent_csr",
    "assemble_nodal_diagonal_blocks",
    "extract_nodal_diagonal_blocks",
    "make_matrix_free_operator",
    "recover_condensed_interior_dofs",
    "update_quadrature_state",
    "FieldOutput",
]
