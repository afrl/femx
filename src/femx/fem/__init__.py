"""Physics-agnostic finite element discretization, boundary conditions, assembly, and fields."""

from jetsci.jax_linear import CSRMatrix

from .assembly import (
    assemble_element_stiffness,
    assemble_external_load,
    assemble_internal_residual,
    assemble_residual,
    assemble_tangent_csr,
    extract_nodal_diagonal_blocks,
    make_matrix_free_operator,
)
from .bcs import (
    CompiledDirichletBC,
    ConstraintSystem,
    DirichletBC,
    MultiPointConstraint,
    NeumannBC,
    PeriodicBC,
    compile_dirichlet_bcs,
)
from .fields import FieldOutput
from .geometry import (
    ElementGeometry,
    FacetGeometry,
    compute_element_geometry,
    compute_facet_geometry,
)
from .space import FunctionSpace
from .sparse import (
    SparsityPattern,
    apply_dirichlet_csr,
    assemble_csr_data,
    build_sparsity_pattern,
)

__all__ = [
    "CSRMatrix",
    "SparsityPattern",
    "build_sparsity_pattern",
    "assemble_csr_data",
    "apply_dirichlet_csr",
    "ElementGeometry",
    "FacetGeometry",
    "compute_element_geometry",
    "compute_facet_geometry",
    "FunctionSpace",
    "DirichletBC",
    "CompiledDirichletBC",
    "NeumannBC",
    "MultiPointConstraint",
    "PeriodicBC",
    "ConstraintSystem",
    "compile_dirichlet_bcs",
    "assemble_external_load",
    "assemble_internal_residual",
    "assemble_residual",
    "assemble_element_stiffness",
    "assemble_tangent_csr",
    "extract_nodal_diagonal_blocks",
    "make_matrix_free_operator",
    "FieldOutput",
]
