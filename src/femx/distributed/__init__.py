"""Distributed GPU domain decomposition, spaces, constraints, adaptivity, XFEM, and problem solves."""

from __future__ import annotations

from .adaptivity import (
    DistributedAdaptiveProblem,
    DistributedEvolvingCohesiveCrackProblem,
    DistributedIncrementalProblem,
    DistributedXFEMProblem,
    DistributedXFEMSpace,
    distributed_estimate_hp_smoothness,
    distributed_kelly_error_estimator,
    distributed_zz_error_estimator,
    mark_elements_distributed,
    mark_hp_elements_distributed,
    transfer_distributed_solution,
    transfer_distributed_state,
    transfer_distributed_xfem_cohesive_state,
)
from .assembly import DistributedConstraintPlan, SubdomainXFEMCohesiveContribution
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
    "SubdomainXFEMCohesiveContribution",
    "DistributedSolverConfig",
    "DistributedFieldOutput",
    "DistributedSolution",
    "DistributedLoadStepSolutions",
    "DistributedProblem",
    "DistributedXFEMSpace",
    "DistributedXFEMProblem",
    "DistributedAdaptiveProblem",
    "DistributedIncrementalProblem",
    "DistributedEvolvingCohesiveCrackProblem",
    "distributed_kelly_error_estimator",
    "distributed_zz_error_estimator",
    "distributed_estimate_hp_smoothness",
    "mark_elements_distributed",
    "mark_hp_elements_distributed",
    "transfer_distributed_solution",
    "transfer_distributed_state",
    "transfer_distributed_xfem_cohesive_state",
]
