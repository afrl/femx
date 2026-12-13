"""Reference finite elements, learned trial/test bases, and numerical quadrature rules."""

from .basis import (
    BasisValidationReport,
    BubbleMLPBasis,
    CustomTrialBasis,
    HierarchicalTestBasis,
    LagrangeBasis,
    MockLearnedBasis,
    PartitionOfUnityMLPBasis,
    TrialBasis,
    lagrange_phi_point_jax,
    reference_bubble_jax,
    validate_learned_basis,
)
from .elements import CellType, ReferenceElement, get_reference_element
from .quadrature import QuadratureRule, make_quadrature

__all__ = [
    "CellType",
    "ReferenceElement",
    "QuadratureRule",
    "get_reference_element",
    "make_quadrature",
    "TrialBasis",
    "LagrangeBasis",
    "HierarchicalTestBasis",
    "BubbleMLPBasis",
    "PartitionOfUnityMLPBasis",
    "CustomTrialBasis",
    "MockLearnedBasis",
    "BasisValidationReport",
    "validate_learned_basis",
    "lagrange_phi_point_jax",
    "reference_bubble_jax",
]
