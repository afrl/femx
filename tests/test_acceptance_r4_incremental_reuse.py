"""Independent black-box acceptance & challenger tests for R4 (Single-Process):
Changing-DoF support and incremental recomputation reuse (`IncrementalProblem` & `ReuseStats`)
across 1D, 2D, and 3D single-element enrichments, XFEM cracks/jumps, h/p/hp-AMR cycles,
RegionPhysics rebinding, matrix-free & AMG/BlockJacobi solvers, and nonlinear Hyperelasticity.
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from femx.amr import AdaptiveMesh, kelly_error_estimator, mark_elements
from femx.fem import DirichletBC, FunctionSpace, NeumannBC
from femx.fem.incremental import IncrementalProblem, ReuseStats
from femx.mesh import (
    Mesh,
    box_hex,
    box_mixed_tet_hex,
    box_tet,
    rectangle_mixed_tri_quad,
    rectangle_quad,
    rectangle_tri,
    unit_interval,
)
from femx.physics import HeatDiffusion, Hyperelasticity, LinearElasticity, PhysicsModel, RegionPhysics
from femx.problem import Problem, SolverConfig
from femx.xfem import (
    BimaterialPhysics,
    CrackLevelSet,
    CustomEnrichment,
    HeavisideEnrichment,
    HyperplaneLevelSet,
    InterfaceJumpContribution,
    RidgeEnrichment,
    XFEMProblem,
    XFEMSpace,
)


# ---------------------------------------------------------------------------
# Independent Black-Box Call-Counting Spy Physics Models
# ---------------------------------------------------------------------------


class SpyHeatDiffusion(PhysicsModel):
    """Delegates 100% to `HeatDiffusion` while counting element batch evaluations externally."""

    is_linear = True
    is_symmetric = True

    def __init__(self, conductivity: float = 1.5, dim: int = 2) -> None:
        self._inner = HeatDiffusion(conductivity=conductivity, dim=dim)
        self.dim = dim
        self.n_components = 1
        self.tangent_element_evals = 0
        self.residual_element_evals = 0

    def reset_counts(self) -> None:
        self.tangent_element_evals = 0
        self.residual_element_evals = 0

    def default_params(self) -> Any:
        return self._inner.default_params()

    def residual_integrand(self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any):
        if x_q.ndim >= 2:
            self.residual_element_evals += int(x_q.shape[0])
        return self._inner.residual_integrand(u_q, grad_u_q, x_q, params)

    def material_tangent(self, x_q: jax.Array, params: Any) -> jax.Array:
        if x_q.ndim >= 2:
            self.tangent_element_evals += int(x_q.shape[0])
        return self._inner.material_tangent(x_q, params)


class SpyLinearElasticity(PhysicsModel):
    """Delegates 100% to `LinearElasticity` while counting element batch evaluations externally."""

    is_linear = True
    is_symmetric = True

    def __init__(self, E: float = 110.0, nu: float = 0.28, dim: int = 2) -> None:
        form = "plane_strain" if dim == 2 else "3d"
        self._inner = LinearElasticity(E=E, nu=nu, dim=dim, formulation=form)
        self.dim = dim
        self.n_components = dim
        self.tangent_element_evals = 0

    def reset_counts(self) -> None:
        self.tangent_element_evals = 0

    def default_params(self) -> Any:
        return self._inner.default_params()

    def residual_integrand(self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any):
        return self._inner.residual_integrand(u_q, grad_u_q, x_q, params)

    def material_tangent(self, x_q: jax.Array, params: Any) -> jax.Array:
        if x_q.ndim >= 2:
            self.tangent_element_evals += int(x_q.shape[0])
        return self._inner.material_tangent(x_q, params)


def _smooth_rhs(x: jax.Array) -> jax.Array:
    return 1.0 + 0.5 * jnp.sin(jnp.pi * x[:, 0])


# ---------------------------------------------------------------------------
# 1. Single-Element & Localized XFEM Enrichments Across 1D, 2D, and 3D
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,builder,target_elem",
    [
        ("1d_interval", lambda: unit_interval(12, degree=1), 5),
        ("2d_tri", lambda: rectangle_tri(4, 4, degree=1), 10),
        ("2d_quad", lambda: rectangle_quad(5, 5, degree=1), 12),
        ("2d_mixed_tri_quad", lambda: rectangle_mixed_tri_quad(4, 4, degree=1), 6),
        ("3d_tet", lambda: box_tet(2, 2, 2, degree=1), 15),
        ("3d_hex", lambda: box_hex(3, 3, 3, degree=1), 13),
    ],
)
def test_r4_single_element_enrichment_reuses_unchanged_elements_and_matches_from_scratch(
    name: str, builder: Callable[[], Mesh], target_elem: int
) -> None:
    mesh = builder()
    d = mesh.dim
    n_total = mesh.n_cells
    spy = SpyHeatDiffusion(conductivity=1.7, dim=d)
    bcs_fn = lambda m: [DirichletBC.on_boundary(m, value=lambda x: 0.2 * x[:, 0])]
    cfg = SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14, max_iter=800)

    inc = IncrementalProblem(mesh, spy, dirichlet_bcs_fn=bcs_fn, body_force=_smooth_rhs)
    sol0 = inc.solve(cfg)
    stats0 = inc.last_stats
    assert isinstance(stats0, ReuseStats)
    assert stats0.total_elements == n_total
    assert stats0.recomputed_elements == n_total
    assert stats0.reused_elements == 0

    # Reset independent spy counter and enrich ONLY `target_elem` (`cell_local=True, multiply_by_bubble=True`)!
    spy.reset_counts()
    center = jnp.asarray([0.5] * d, dtype=jnp.float64)
    bump_fn = lambda x: jnp.exp(-25.0 * jnp.sum((x - center) ** 2, axis=-1))
    inc.enrich_elements([target_elem], bump_fn, cell_local=True, multiply_by_bubble=True)
    assert inc.n_dofs > sol0.u_flat.shape[0]

    sol_inc = inc.solve(cfg)
    stats1 = inc.last_stats
    assert stats1.total_elements == n_total
    assert stats1.recomputed_elements == 1, f"{name}: expected exactly 1 recomputed element, got {stats1}"
    assert stats1.reused_elements == n_total - 1
    assert stats1.cache_hit_ratio > 0.80
    assert stats1.reused_preconditioner_blocks > 0
    # Independent black-box proof: constitutive tangent was invoked on ONLY the 1 enriched element!
    assert spy.tangent_element_evals == 1, (
        f"{name}: untouched elements were re-evaluated! spy.tangent_element_evals={spy.tangent_element_evals}"
    )

    # Compare against full from-scratch XFEMProblem build:
    ref_enr = CustomEnrichment(bump_fn, elements=[target_elem], cell_local=True, multiply_by_bubble=True)
    ref_xsp = XFEMSpace(mesh, n_components=1, enrichments=[ref_enr])
    sol_ref = XFEMProblem(ref_xsp, HeatDiffusion(1.7, dim=d), dirichlet_bcs=bcs_fn(mesh), body_force=_smooth_rhs).solve(
        cfg
    )
    np.testing.assert_allclose(np.asarray(sol_inc.u_flat), np.asarray(sol_ref.u_flat), rtol=1e-10, atol=1e-11)


def test_r4_vertex_star_enrichment_and_propagating_heaviside_jump_reuse() -> None:
    # 1. Vertex-star enrichment (`cell_local=False, multiply_by_bubble=False`) on 6x6 quad mesh (36 elements):
    mesh = rectangle_quad(6, 6, degree=1)
    spy = SpyLinearElasticity(E=120.0, nu=0.3, dim=2)
    bcs_fn = lambda m: [
        DirichletBC.from_predicate(m, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]),
        DirichletBC.from_predicate(m, lambda x: np.isclose(x[:, 0], 1.0), value=[0.05, -0.02]),
    ]
    cfg = SolverConfig(method="cg", preconditioner="block_jacobi", rtol=1e-12, atol=1e-14, max_iter=800)

    inc = IncrementalProblem(mesh, spy, dirichlet_bcs_fn=bcs_fn)
    _ = inc.solve(cfg)

    spy.reset_counts()
    bump_fn = lambda x: jnp.sin(2.0 * jnp.pi * x[:, 0]) * jnp.sin(2.0 * jnp.pi * x[:, 1])
    # Central element 14 = (2,2): its 4 corner nodes touch a 3x3 = 9-element star, leaving 27 untouched elements!
    inc.enrich_elements([14], bump_fn, cell_local=False, multiply_by_bubble=False)
    sol_star = inc.solve(cfg)
    st_star = inc.last_stats
    assert st_star.recomputed_elements == 9 and st_star.reused_elements == 27
    assert spy.tangent_element_evals == 9
    assert st_star.reused_preconditioner_blocks > 0

    ref_enr = CustomEnrichment(bump_fn, elements=[14], cell_local=False, multiply_by_bubble=False)
    ref_xsp = XFEMSpace(mesh, n_components=2, enrichments=[ref_enr])
    sol_star_ref = XFEMProblem(
        ref_xsp, LinearElasticity(E=120.0, nu=0.3, dim=2, formulation="plane_strain"), dirichlet_bcs=bcs_fn(mesh)
    ).solve(cfg)
    np.testing.assert_allclose(np.asarray(sol_star.u_flat), np.asarray(sol_star_ref.u_flat), rtol=1e-10, atol=1e-11)

    # 2. Unfitted Heaviside jump interface + propagating crack tip via `enrich` -> `update_enrichment`:
    m_crack = rectangle_quad(6, 6, degree=1)
    spy_h = SpyHeatDiffusion(conductivity=2.0, dim=2)
    bcs_h = lambda m: [
        DirichletBC.from_predicate(m, lambda x: np.isclose(x[:, 1], 0.0), value=0.0),
        DirichletBC.from_predicate(m, lambda x: np.isclose(x[:, 1], 1.0), value=1.0),
    ]
    cfg_h = SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14, max_iter=800)
    inc_h = IncrementalProblem(m_crack, spy_h, dirichlet_bcs_fn=bcs_h)
    _ = inc_h.solve(cfg_h)

    # Introduce crack up to x_tip = 0.42 along y = 0.513 (cuts only 3 of the 36 elements!):
    spy_h.reset_counts()
    ls1 = CrackLevelSet(point=[0.42, 0.513], normal=[0.0, 1.0], tangent=[1.0, 0.0])
    inc_h.enrich([HeavisideEnrichment(ls1)], level_set=ls1)
    sol_c1 = inc_h.solve(cfg_h)
    st_c1 = inc_h.last_stats
    assert st_c1.reused_elements >= 30 and spy_h.tangent_element_evals == st_c1.recomputed_elements

    xsp_c1 = XFEMSpace(m_crack, n_components=1, enrichments=[HeavisideEnrichment(ls1)], level_set=ls1)
    sol_c1_ref = XFEMProblem(xsp_c1, HeatDiffusion(2.0, dim=2), dirichlet_bcs=bcs_h(m_crack)).solve(cfg_h)
    np.testing.assert_allclose(np.asarray(sol_c1.u_flat), np.asarray(sol_c1_ref.u_flat), rtol=1e-10, atol=1e-11)

    # Advance crack tip from x_tip = 0.42 -> x_tip = 0.72 (adds only ~2 newly cut elements!):
    spy_h.reset_counts()
    ls2 = CrackLevelSet(point=[0.72, 0.513], normal=[0.0, 1.0], tangent=[1.0, 0.0])
    inc_h.update_enrichment([HeavisideEnrichment(ls2)], level_set=ls2)
    sol_c2 = inc_h.solve(cfg_h)
    st_c2 = inc_h.last_stats
    assert st_c2.reused_elements >= 28 and spy_h.tangent_element_evals == st_c2.recomputed_elements

    xsp_c2 = XFEMSpace(m_crack, n_components=1, enrichments=[HeavisideEnrichment(ls2)], level_set=ls2)
    sol_c2_ref = XFEMProblem(xsp_c2, HeatDiffusion(2.0, dim=2), dirichlet_bcs=bcs_h(m_crack)).solve(cfg_h)
    np.testing.assert_allclose(np.asarray(sol_c2.u_flat), np.asarray(sol_c2_ref.u_flat), rtol=1e-10, atol=1e-11)


# ---------------------------------------------------------------------------
# 2. Localized h-, p-, and hp-Adaptation Reuse Across 1D, 2D, and 3D (All 7 Topologies)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,builder",
    [
        ("1d_interval", lambda: unit_interval(10, degree=1)),
        ("2d_tri", lambda: rectangle_tri(4, 4, degree=1)),
        ("2d_quad", lambda: rectangle_quad(4, 4, degree=1)),
        ("2d_mixed_tri_quad", lambda: rectangle_mixed_tri_quad(4, 4, degree=1)),
        ("3d_tet", lambda: box_tet(3, 2, 2, degree=1)),
        ("3d_hex", lambda: box_hex(3, 2, 2, degree=1)),
        ("3d_mixed_tet_hex", lambda: box_mixed_tet_hex(3, 2, 2, degree=1)),
    ],
)
def test_r4_localized_amr_refine_and_coarsen_reuses_unchanged_elements_all_7_topologies(
    name: str, builder: Callable[[], Mesh]
) -> None:
    macro = builder()
    d = macro.dim
    spy = SpyHeatDiffusion(conductivity=1.4, dim=d)
    bcs_fn = lambda m: [DirichletBC.on_boundary(m, value=lambda x: 0.3 * x[:, 0] - 0.1 * (x[:, -1] ** 2))]
    cfg = SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14, max_iter=1000)

    inc = IncrementalProblem(macro, spy, dirichlet_bcs_fn=bcs_fn, body_force=_smooth_rhs)
    _ = inc.solve(cfg)

    # Step 1: Locally h-refine ONLY cell 0 (`balance=True`):
    spy.reset_counts()
    delta_ref = inc.adapt(refine_cells=[0], balance=True)
    sol_ref_inc = inc.solve(cfg)
    st_ref = inc.last_stats
    assert st_ref.reused_elements == len(delta_ref.unchanged_map) > 0
    assert st_ref.recomputed_elements == st_ref.total_elements - st_ref.reused_elements
    assert spy.tangent_element_evals == st_ref.recomputed_elements, (
        f"{name}: spy saw {spy.tangent_element_evals} tangent evals vs stats {st_ref.recomputed_elements}"
    )
    assert st_ref.reused_preconditioner_blocks > 0

    sp_scratch_1 = FunctionSpace(inc.mesh, n_components=1, hierarchy=inc.hierarchy)
    sol_ref_scratch = Problem(
        sp_scratch_1, HeatDiffusion(1.4, dim=d), dirichlet_bcs=bcs_fn(inc.mesh), body_force=_smooth_rhs
    ).solve(cfg)
    np.testing.assert_allclose(
        np.asarray(sol_ref_inc.u_flat), np.asarray(sol_ref_scratch.u_flat), rtol=1e-10, atol=1e-11
    )

    # Step 2: Coarsen all refined level-1 children back to macro mesh while reusing all unchanged level-0 cells!
    spy.reset_counts()
    lvl1_cells = np.where(inc.hierarchy.leaf_levels == 1)[0]
    delta_crs = inc.adapt(coarsen_cells=lvl1_cells, balance=True)
    assert len(delta_crs.coarsened_children_to_parent) >= 1
    sol_crs_inc = inc.solve(cfg)
    st_crs = inc.last_stats
    assert st_crs.reused_elements == len(delta_crs.unchanged_map) > 0
    assert spy.tangent_element_evals == st_crs.recomputed_elements

    sp_scratch_2 = FunctionSpace(inc.mesh, n_components=1, hierarchy=inc.hierarchy)
    sol_crs_scratch = Problem(
        sp_scratch_2, HeatDiffusion(1.4, dim=d), dirichlet_bcs=bcs_fn(inc.mesh), body_force=_smooth_rhs
    ).solve(cfg)
    np.testing.assert_allclose(
        np.asarray(sol_crs_inc.u_flat), np.asarray(sol_crs_scratch.u_flat), rtol=1e-10, atol=1e-11
    )


def test_r4_multistep_hp_adaptation_vector_elasticity_block_jacobi_and_amg() -> None:
    """Sequential h-refine -> p-elevate -> h-coarsen -> p-coarsen on 2D vector elasticity with
    non-conforming hanging constraints, testing both BlockJacobi incremental reuse and AMG solves.
    """
    macro = rectangle_quad(4, 4, degree=1)
    spy = SpyLinearElasticity(E=150.0, nu=0.28, dim=2)
    bcs_fn = lambda m: [
        DirichletBC.from_predicate(m, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]),
        DirichletBC.from_predicate(m, lambda x: np.isclose(x[:, 0], 1.0), value=[0.03, 0.01]),
    ]
    body_fn = lambda x: jnp.stack([0.4 * x[:, 1], -0.2 * x[:, 0]], axis=-1)
    cfg_bj = SolverConfig(method="cg", preconditioner="block_jacobi", rtol=1e-12, atol=1e-14, max_iter=800)
    cfg_amg = SolverConfig(method="cg", preconditioner="amg", rtol=1e-12, atol=1e-14, max_iter=400)

    inc = IncrementalProblem(macro, spy, dirichlet_bcs_fn=bcs_fn, body_force=body_fn)
    _ = inc.solve(cfg_bj)

    # Step 1: h-refine cell 0 -> 19 elements (15 reused, 4 new children), non-conforming hanging nodes!
    spy.reset_counts()
    inc.adapt(refine_cells=[0], balance=True)
    sol1 = inc.solve(cfg_bj)
    assert inc.last_stats.reused_elements == 15 and inc.last_stats.recomputed_elements == 4
    assert spy.tangent_element_evals == 4
    assert inc.last_stats.reused_preconditioner_blocks > 0

    # Step 2: p-elevate cell 18 (far corner) from p=1 -> p=3 while keeping hanging children at cell 0!
    spy.reset_counts()
    last_coarse_idx = int(np.where(inc.hierarchy.leaf_levels == 0)[0][-1])
    inc.adapt(p_changes={last_coarse_idx: 3}, balance=True)
    sol2 = inc.solve(cfg_amg)  # Test AMG on mixed-p + hanging vector elasticity!
    assert inc.last_stats.reused_elements == inc.n_elements - 1
    assert spy.tangent_element_evals == 1

    sp_ref2 = FunctionSpace(inc.mesh, n_components=2, hierarchy=inc.hierarchy)
    sol2_ref = Problem(
        sp_ref2,
        LinearElasticity(E=150.0, nu=0.28, dim=2, formulation="plane_strain"),
        dirichlet_bcs=bcs_fn(inc.mesh),
        body_force=body_fn,
    ).solve(SolverConfig(method="direct"))
    np.testing.assert_allclose(np.asarray(sol2.u_flat), np.asarray(sol2_ref.u_flat), rtol=1e-9, atol=1e-11)

    # Step 3: Simultaneously h-coarsen the 4 children of cell 0 AND p-coarsen the p=3 cell to p=2!
    spy.reset_counts()
    fine_kids = np.where(inc.hierarchy.leaf_levels == 1)[0]
    p3_idx = int(np.where(inc.hierarchy.leaf_degrees == 3)[0][0])
    inc.adapt(coarsen_cells=fine_kids, p_changes={p3_idx: 2}, balance=True)
    sol3 = inc.solve(cfg_bj)
    assert inc.last_stats.reused_elements == 14 and inc.last_stats.recomputed_elements == 2
    assert spy.tangent_element_evals == 2

    sp_ref3 = FunctionSpace(inc.mesh, n_components=2, hierarchy=inc.hierarchy)
    sol3_ref = Problem(
        sp_ref3,
        LinearElasticity(E=150.0, nu=0.28, dim=2, formulation="plane_strain"),
        dirichlet_bcs=bcs_fn(inc.mesh),
        body_force=body_fn,
    ).solve(SolverConfig(method="direct"))
    np.testing.assert_allclose(np.asarray(sol3.u_flat), np.asarray(sol3_ref.u_flat), rtol=1e-10, atol=1e-11)


# ---------------------------------------------------------------------------
# 3. Challenger Scenarios: RegionPhysics Rebinding, Matrix-Free, AMR+XFEM, & Nonlinear
# ---------------------------------------------------------------------------


def test_r4_region_physics_rebinding_and_matrix_free_operator_across_changing_dofs() -> None:
    # 1. Multi-material `RegionPhysics` local adaptation & coarsening:
    mesh = rectangle_quad(4, 4, degree=1).with_regions(
        {"left": lambda c: c[:, 0] < 0.5, "right": lambda c: c[:, 0] >= 0.5}
    )
    regions = {
        "left": HeatDiffusion(conductivity=1.0, dim=2),
        "right": HeatDiffusion(conductivity=8.0, dim=2),
    }
    reg_phys = RegionPhysics(mesh, regions)
    bcs_fn = lambda m: [
        DirichletBC.from_predicate(m, lambda x: np.isclose(x[:, 0], 0.0), value=0.0),
        DirichletBC.from_predicate(m, lambda x: np.isclose(x[:, 0], 1.0), value=2.0),
    ]
    cfg = SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14, max_iter=800)

    inc_reg = IncrementalProblem(mesh, reg_phys, dirichlet_bcs_fn=bcs_fn, body_force=_smooth_rhs)
    _ = inc_reg.solve(cfg)

    # Refine one cell in `left` (cell 0) and one cell in `right` (cell 15):
    delta = inc_reg.adapt(refine_cells=[0, 15], balance=True)
    sol_reg_inc = inc_reg.solve(cfg)
    assert inc_reg.last_stats.reused_elements == len(delta.unchanged_map) == 14

    sp_reg_ref = FunctionSpace(inc_reg.mesh, n_components=1, hierarchy=inc_reg.hierarchy)
    sol_reg_ref = Problem(
        sp_reg_ref,
        RegionPhysics(inc_reg.mesh, regions),
        dirichlet_bcs=bcs_fn(inc_reg.mesh),
        body_force=_smooth_rhs,
    ).solve(cfg)
    np.testing.assert_allclose(np.asarray(sol_reg_inc.u_flat), np.asarray(sol_reg_ref.u_flat), rtol=1e-10, atol=1e-11)

    # 2. Matrix-free operator mode (`operator="matrix_free"`) across changing DoFs (`adapt` + `enrich_elements`):
    cfg_mf = SolverConfig(
        method="cg", operator="matrix_free", preconditioner="jacobi", rtol=1e-11, atol=1e-13, max_iter=800
    )
    m_mf = rectangle_quad(4, 4, degree=1)
    inc_mf = IncrementalProblem(m_mf, HeatDiffusion(1.5, dim=2), dirichlet_bcs_fn=bcs_fn, body_force=_smooth_rhs)
    _ = inc_mf.solve(cfg_mf)
    inc_mf.adapt(refine_cells=[0], balance=True)
    sol_mf_inc = inc_mf.solve(cfg_mf)
    sol_mf_ref = Problem(
        FunctionSpace(inc_mf.mesh, n_components=1, hierarchy=inc_mf.hierarchy),
        HeatDiffusion(1.5, dim=2),
        dirichlet_bcs=bcs_fn(inc_mf.mesh),
        body_force=_smooth_rhs,
    ).solve(SolverConfig(method="direct"))
    np.testing.assert_allclose(np.asarray(sol_mf_inc.u_flat), np.asarray(sol_mf_ref.u_flat), rtol=1e-9, atol=1e-10)


def test_r4_combined_amr_adapt_then_single_element_xfem_enrich_and_nonlinear_hyperelasticity() -> None:
    # 1. Sequential `adapt` (creating hanging nodes) -> `enrich_elements` (single element XFEM on non-conforming mesh!):
    m_base = rectangle_quad(4, 4, degree=1)
    bcs_fn = lambda m: [DirichletBC.on_boundary(m, value=lambda x: 0.25 * x[:, 0])]
    cfg = SolverConfig(method="direct")

    inc = IncrementalProblem(m_base, HeatDiffusion(1.2, dim=2), dirichlet_bcs_fn=bcs_fn, body_force=_smooth_rhs)
    _ = inc.solve(cfg)
    inc.adapt(refine_cells=[0], balance=True)
    _ = inc.solve(cfg)

    # Pick a coarse level-0 cell away from cell 0 and enrich ONLY that single cell:
    far_cell = int(np.where(inc.hierarchy.leaf_levels == 0)[0][-1])
    bump = lambda x: jnp.exp(-30.0 * ((x[:, 0] - 0.85) ** 2 + (x[:, 1] - 0.85) ** 2))
    inc.enrich_elements([far_cell], bump, cell_local=True, multiply_by_bubble=True)
    sol_combo = inc.solve(cfg)
    assert inc.last_stats.recomputed_elements == 1 and inc.last_stats.reused_elements == inc.n_elements - 1

    ref_enr = CustomEnrichment(bump, elements=[far_cell], cell_local=True, multiply_by_bubble=True)
    ref_xsp = XFEMSpace(inc.mesh, n_components=1, enrichments=[ref_enr], hierarchy=inc.hierarchy)
    sol_combo_ref = XFEMProblem(
        ref_xsp, HeatDiffusion(1.2, dim=2), dirichlet_bcs=bcs_fn(inc.mesh), body_force=_smooth_rhs
    ).solve(cfg)
    np.testing.assert_allclose(np.asarray(sol_combo.u_flat), np.asarray(sol_combo_ref.u_flat), rtol=1e-10, atol=1e-11)

    # 2. Nonlinear finite-strain `Hyperelasticity` local adaptation + warm-started Newton solve:
    m_nl = rectangle_quad(3, 3, degree=1)
    hyper = Hyperelasticity(E=50.0, nu=0.3, dim=2)
    bcs_nl = lambda m: [
        DirichletBC.from_predicate(m, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]),
        DirichletBC.from_predicate(m, lambda x: np.isclose(x[:, 0], 1.0), value=[0.08, 0.03]),
    ]
    cfg_nl = SolverConfig(nonlinear_rtol=1e-10, nonlinear_atol=1e-11, nonlinear_max_iter=25)
    inc_nl = IncrementalProblem(m_nl, hyper, dirichlet_bcs_fn=bcs_nl)
    _ = inc_nl.solve(cfg_nl)

    inc_nl.adapt(refine_cells=[0], balance=True)
    sol_nl_inc = inc_nl.solve(cfg_nl)
    assert inc_nl.last_stats.reused_elements == 8

    sol_nl_ref = Problem(
        FunctionSpace(inc_nl.mesh, n_components=2, hierarchy=inc_nl.hierarchy),
        hyper,
        dirichlet_bcs=bcs_nl(inc_nl.mesh),
    ).solve(cfg_nl)
    np.testing.assert_allclose(np.asarray(sol_nl_inc.u_flat), np.asarray(sol_nl_ref.u_flat), rtol=1e-9, atol=1e-10)
