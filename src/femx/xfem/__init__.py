"""Extended Finite Element Method (XFEM) subpackage for unfitted 1D, 2D, and 3D interfaces."""

from __future__ import annotations

from .cut_quadrature import (
    CutElementQuadrature,
    InterfaceQuadrature,
    build_cut_quadrature,
    get_reference_simplex_decomposition,
)
from .enrichment import (
    CrackTipBranchEnrichment,
    CustomEnrichment,
    EnrichmentRecord,
    HeavisideEnrichment,
    RidgeEnrichment,
    XFEMEnrichment,
)
from .interface import (
    BimaterialPhysics,
    InterfaceJumpContribution,
    NitscheInterfaceContribution,
    XFEMProblem,
    compile_xfem_dirichlet_bcs,
    integrate_xfem_neumann_bcs,
)
from .levelset import (
    CUT,
    TIP,
    UNCUT_NEG,
    UNCUT_POS,
    AnalyticalLevelSet,
    CrackLevelSet,
    ElementClassification,
    ElementCutStatus,
    HyperplaneLevelSet,
    LevelSetGeometry,
    SphereLevelSet,
    classify_elements,
    compute_vertex_length_scales,
)
from .space import XFEMBatch, XFEMSpace

__all__ = [
    "AnalyticalLevelSet",
    "BimaterialPhysics",
    "CUT",
    "CrackLevelSet",
    "CrackTipBranchEnrichment",
    "CustomEnrichment",
    "CutElementQuadrature",
    "ElementClassification",
    "ElementCutStatus",
    "EnrichmentRecord",
    "HeavisideEnrichment",
    "HyperplaneLevelSet",
    "InterfaceJumpContribution",
    "InterfaceQuadrature",
    "LevelSetGeometry",
    "NitscheInterfaceContribution",
    "RidgeEnrichment",
    "SphereLevelSet",
    "TIP",
    "UNCUT_NEG",
    "UNCUT_POS",
    "XFEMBatch",
    "XFEMEnrichment",
    "XFEMProblem",
    "XFEMSpace",
    "build_cut_quadrature",
    "classify_elements",
    "compile_xfem_dirichlet_bcs",
    "compute_vertex_length_scales",
    "get_reference_simplex_decomposition",
    "integrate_xfem_neumann_bcs",
]
