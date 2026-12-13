"""Multi-physics constitutive models and derived-quantity protocol."""

from .base import DerivedQuantitySpec, PhysicsModel
from .beam import (
    Beam3DPhysics,
    BeamDof,
    BeamFormulation,
    BeamSection,
    beam_local_stiffness,
    compute_frozen_frame_triad,
)
from .composite_plasticity import SunChenCompositePlasticity, TsaiWuPlasticity
from .damage import (
    ChennieMatrixDamage,
    CompositeContinuumDamage,
    IsotropicContinuumDamage,
)
from .elasticity import Hyperelasticity, LinearElasticity
from .heat import HeatDiffusion
from .heterogeneous import (
    HeterogeneousPhysics,
    evaluate_spatial_field,
    halpin_tsai_orthotropic,
    simp_penalized_modulus,
)
from .plasticity import OrthotropicPlasticity
from .regions import RegionBlock, RegionPhysics
from .truss import TrussPhysics, TrussStrainMeasure

__all__ = [
    "DerivedQuantitySpec",
    "PhysicsModel",
    "LinearElasticity",
    "Hyperelasticity",
    "HeatDiffusion",
    "OrthotropicPlasticity",
    "RegionBlock",
    "RegionPhysics",
    "evaluate_spatial_field",
    "simp_penalized_modulus",
    "halpin_tsai_orthotropic",
    "HeterogeneousPhysics",
    "SunChenCompositePlasticity",
    "TsaiWuPlasticity",
    "ChennieMatrixDamage",
    "CompositeContinuumDamage",
    "IsotropicContinuumDamage",
    "TrussPhysics",
    "TrussStrainMeasure",
    "Beam3DPhysics",
    "BeamDof",
    "BeamFormulation",
    "BeamSection",
    "beam_local_stiffness",
    "compute_frozen_frame_triad",
]
