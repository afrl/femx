"""Distributed GPU domain decomposition, spaces, constraints, and problem solves for ``femx``."""

from __future__ import annotations

from .assembly import DistributedConstraintPlan
from .partition import (
    DomainDecomposition,
    PartitionMethod,
    SubdomainMesh,
    decompose_mesh,
    exterior_boundary_facet_blocks,
    exterior_boundary_vertices,
    match_periodic_boundaries_distributed,
    negotiate_subdomain_mesh,
    partition_cells,
    subdomains_from_cell_partition,
)
from .problem import (
    DistributedFieldOutput,
    DistributedLoadStepSolutions,
    DistributedProblem,
    DistributedSolution,
    DistributedSolverConfig,
)
from .space import DistributedFunctionSpace

__all__ = [
    "PartitionMethod",
    "SubdomainMesh",
    "DomainDecomposition",
    "partition_cells",
    "decompose_mesh",
    "subdomains_from_cell_partition",
    "negotiate_subdomain_mesh",
    "exterior_boundary_vertices",
    "exterior_boundary_facet_blocks",
    "match_periodic_boundaries_distributed",
    "DistributedFunctionSpace",
    "DistributedConstraintPlan",
    "DistributedSolverConfig",
    "DistributedFieldOutput",
    "DistributedSolution",
    "DistributedLoadStepSolutions",
    "DistributedProblem",
]
