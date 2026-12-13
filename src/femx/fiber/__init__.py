"""Fiber mechanics module: 1D/2D/3D trusses, 3D beams, spatial-hash contact, and tow generators."""

from __future__ import annotations

from .beam import (
    Beam3DPhysics,
    BeamDof,
    BeamFormulation,
    BeamSection,
    beam_local_stiffness,
    compute_frozen_frame_triad,
)
from .generators import (
    FiberBundleMesh,
    create_crossed_fibers,
    create_fiber_bundle,
    create_straight_fiber,
    hex_pack,
)
from .jaxhash_contact import (
    ContactCapacityError,
    ContactLawKind,
    JaxHashContactContribution,
    compute_dynamic_batch_params,
    evaluate_contact_law,
    get_cuda_hardware_info,
    jax_hash_contact_batch,
    jax_hash_search,
    pad_hash_cells,
    raise_if_jax_hash_contact_capacity_exhausted,
    solve_fiber_contact_bvp,
)
from .truss import TrussPhysics, TrussStrainMeasure

__all__ = [
    "Beam3DPhysics",
    "BeamDof",
    "BeamFormulation",
    "BeamSection",
    "ContactCapacityError",
    "ContactLawKind",
    "FiberBundleMesh",
    "JaxHashContactContribution",
    "TrussPhysics",
    "TrussStrainMeasure",
    "beam_local_stiffness",
    "compute_dynamic_batch_params",
    "compute_frozen_frame_triad",
    "create_crossed_fibers",
    "create_fiber_bundle",
    "create_straight_fiber",
    "evaluate_contact_law",
    "get_cuda_hardware_info",
    "hex_pack",
    "jax_hash_contact_batch",
    "jax_hash_search",
    "pad_hash_cells",
    "raise_if_jax_hash_contact_capacity_exhausted",
    "solve_fiber_contact_bvp",
]
