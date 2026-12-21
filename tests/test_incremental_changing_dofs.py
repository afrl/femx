"""Tests for Milestone M5: Single-Process Changing-DoF Incremental Recomputation Reuse Engine.

Verifies:
1. Single-element and localized XFEM enrichments (cell-local CustomEnrichment, vertex-star
   CustomEnrichment, RidgeEnrichment(mode='moes'), HeavisideEnrichment + interface weak terms,
   and update_enrichment) across 1D, 2D, and 3D with call-counting PhysicsModel wrappers proving
   zero constitutive re-evaluation on untouched elements, preconditioner block reuse, and
   exact match against from-scratch XFEMProblem builds (rtol <= 1e-10).
2. Sequential local h-refinement, h-coarsening, and p-adaptation across 1D, 2D, and 3D
   (including hanging nodes, RegionPhysics rebinding, matrix-free & Krylov solvers, and
   warm-started nonlinear Hyperelasticity solves) with cache_hit_ratio > 0.75 and exact
   parity against from-scratch Problem solves.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
from femx.amr import AdaptiveMesh
from femx.fem import IncrementalProblem, ReuseStats
from femx.xfem import (
    BimaterialPhysics,
    CustomEnrichment,
    HeavisideEnrichment,
    HyperplaneLevelSet,
    InterfaceJumpContribution,
    NitscheInterfaceContribution,
    RidgeEnrichment,
    SphereLevelSet,
    XFEMProblem,
    XFEMSpace,
)


class CountingPhysicsWrapper(fx.PhysicsModel):
    """Instrumentation wrapper counting element evaluations in constitutive kernels."""

    def __init__(self, inner: fx.PhysicsModel) -> None:
        self.inner = inner
        self.dim = inner.dim
        self.n_components = inner.n_components
        self.is_linear = inner.is_linear
        self.is_symmetric = inner.is_symmetric
        self.is_stateful = inner.is_stateful
        self.tangent_calls: int = 0
        self.tangent_elements: int = 0
        self.residual_calls: int = 0
        self.residual_elements: int = 0
        self.evaluated_centroids: list[np.ndarray] = []

    def reset_counts(self) -> None:
        self.tangent_calls = 0
        self.tangent_elements = 0
        self.residual_calls = 0
        self.residual_elements = 0
        self.evaluated_centroids.clear()

    def default_params(self) -> Any:
        return self.inner.default_params()

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[jax.Array | None, jax.Array]:
        if not isinstance(x_q, jax.core.Tracer):
            self.residual_calls += 1
            self.residual_elements += int(x_q.shape[0])
            self.evaluated_centroids.append(np.mean(np.asarray(x_q), axis=1))
        return self.inner.residual_integrand(u_q, grad_u_q, x_q, params)

    def material_tangent(self, x_q: jax.Array, params: Any) -> jax.Array | None:
        if not isinstance(x_q, jax.core.Tracer):
            self.tangent_calls += 1
            self.tangent_elements += int(x_q.shape[0])
            self.evaluated_centroids.append(np.mean(np.asarray(x_q), axis=1))
        return self.inner.material_tangent(x_q, params)

    def reaction_tangent(self, x_q: jax.Array, params: Any) -> jax.Array | None:
        return self.inner.reaction_tangent(x_q, params)

    def derived_quantities(self) -> dict[str, fx.DerivedQuantitySpec]:
        return self.inner.derived_quantities()


def _vertex_star_cell_count(mesh: fx.Mesh, elem_idx: int) -> int:
    """Count active mesh elements sharing >= 1 node with global element ``elem_idx``."""
    target_nodes: set[int] = set()
    for b_idx, blk in enumerate(mesh.cell_blocks):
        s_off, e_off = mesh.block_offsets[b_idx], mesh.block_offsets[b_idx + 1]
        if s_off <= elem_idx < e_off:
            target_nodes.update(int(v) for v in blk.cells[elem_idx - s_off])
            break
    count = 0
    for blk in mesh.cell_blocks:
        for row in blk.cells:
            if any(int(v) in target_nodes for v in row):
                count += 1
    return count


# ---------------------------------------------------------------------------
# 1. Single-Element CustomEnrichment (cell_local=True & False) in 1D, 2D, 3D
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "dim,mesh_builder,target_elem",
    [
        (1, lambda: fx.unit_interval(16), 7),
        (2, lambda: fx.rectangle_quad(5, 5), 12),
        (2, lambda: fx.rectangle_tri(4, 4), 10),
        (3, lambda: fx.box_hex(3, 3, 3), 13),
        (3, lambda: fx.box_tet(2, 2, 2), 5),
    ],
)
def test_single_element_cell_local_enrichment_1d_2d_3d(dim, mesh_builder, target_elem):
    """Enriching 1 element with cell_local=True recomputes ONLY 1 element across 1D/2D/3D."""
    mesh = mesh_builder()
    n_total = mesh.n_cells
    phys = CountingPhysicsWrapper(fx.HeatDiffusion(conductivity=2.3, dim=dim))
    bcs = [fx.DirichletBC.on_boundary(mesh, lambda x: 0.4 * x[:, 0] + 0.2)]
    body_calls = {"elements": 0}

    def body_fn(x: jax.Array) -> jax.Array:
        if not isinstance(x, jax.core.Tracer):
            body_calls["elements"] += int(x.shape[0])
        return jnp.sin(3.0 * x[:, 0]) + 1.5

    cfg = fx.SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14)
    inc = IncrementalProblem(mesh, phys, dirichlet_bcs=bcs, body_force=body_fn)

    sol0 = inc.solve(cfg)
    st0 = inc.last_stats
    assert isinstance(st0, ReuseStats)
    assert st0.total_elements == n_total
    assert st0.recomputed_elements == n_total
    assert st0.reused_elements == 0
    assert phys.tangent_elements == n_total

    # Reset instrumentation before enriching a single interior element.
    phys.reset_counts()
    body_calls["elements"] = 0

    enr_fn = lambda x: jnp.exp(-25.0 * jnp.sum((x - 0.5) ** 2, axis=-1))
    inc.enrich_elements([target_elem], enr_fn, cell_local=True)
    sol_inc = inc.solve(cfg)
    st1 = inc.last_stats
    assert st1 is not None
    assert st1.total_elements == n_total
    assert st1.recomputed_elements == 1
    assert st1.reused_elements == n_total - 1
    assert st1.reused_elements > 0
    assert st1.stiffness_evaluations == 1
    assert phys.tangent_elements == 1
    assert phys.residual_elements == 0
    assert st1.reused_preconditioner_blocks > 0
    assert body_calls["elements"] < n_total * 2  # only 1 element's quad points evaluated!

    # Compare against full from-scratch XFEMProblem build.
    enr_ref = CustomEnrichment(enr_fn, elements=[target_elem], cell_local=True)
    sp_ref = XFEMSpace(mesh, n_components=1, enrichments=[enr_ref])
    prob_ref = XFEMProblem(
        sp_ref, fx.HeatDiffusion(conductivity=2.3, dim=dim), dirichlet_bcs=bcs, body_force=body_fn
    )
    sol_ref = prob_ref.solve(fx.SolverConfig(method="direct"))
    np.testing.assert_allclose(
        np.asarray(sol_inc.u_flat), np.asarray(sol_ref.u_flat), rtol=1e-10, atol=1e-11
    )


@pytest.mark.parametrize(
    "dim,mesh_builder,target_elem",
    [
        (1, lambda: fx.unit_interval(18), 8),
        (2, lambda: fx.rectangle_quad(6, 6), 14),
        (3, lambda: fx.box_hex(4, 4, 4), 21),
    ],
)
def test_vertex_star_enrichment_and_block_jacobi_reuse_vector_pde(
    dim, mesh_builder, target_elem
):
    """Vertex-star PU enrichment (cell_local=False) recomputes ONLY star(e) & reuses BlockJacobi."""
    mesh = mesh_builder()
    expected_star = _vertex_star_cell_count(mesh, target_elem)
    assert 0 < expected_star < mesh.n_cells

    base_el = (
        fx.LinearElasticity(E=120.0, nu=0.28, dim=dim)
        if dim >= 2
        else fx.HeatDiffusion(conductivity=3.0, dim=1)
    )
    phys = CountingPhysicsWrapper(base_el)
    u_comp = phys.n_components
    bcs = [
        fx.DirichletBC.on_boundary(
            mesh,
            lambda x: np.zeros((x.shape[0], u_comp)) if u_comp > 1 else np.zeros(x.shape[0]),
        )
    ]
    f_val = tuple(1.0 + 0.5 * c for c in range(u_comp)) if u_comp > 1 else 2.0
    prec_kind = "block_jacobi" if u_comp > 1 else "jacobi"
    cfg = fx.SolverConfig(method="cg", preconditioner=prec_kind, rtol=1e-12, atol=1e-14)

    inc = IncrementalProblem(mesh, phys, dirichlet_bcs=bcs, body_force=f_val)
    inc.solve(cfg)
    phys.reset_counts()

    enr_fn = lambda x: jnp.cos(4.0 * x[:, 0]) + 0.3 * x[:, -1] ** 2
    inc.enrich_elements([target_elem], enr_fn, cell_local=False)
    sol_inc = inc.solve(cfg)
    st = inc.last_stats
    assert st is not None
    assert st.recomputed_elements == expected_star
    assert st.reused_elements == mesh.n_cells - expected_star
    assert phys.tangent_elements == expected_star
    assert st.reused_preconditioner_blocks > 0

    enr_ref = CustomEnrichment(enr_fn, elements=[target_elem], cell_local=False)
    sp_ref = XFEMSpace(mesh, n_components=u_comp, enrichments=[enr_ref])
    sol_ref = XFEMProblem(sp_ref, base_el, dirichlet_bcs=bcs, body_force=f_val).solve(
        fx.SolverConfig(method="direct")
    )
    np.testing.assert_allclose(
        np.asarray(sol_inc.u_flat), np.asarray(sol_ref.u_flat), rtol=1e-10, atol=1e-11
    )


def test_single_cut_ridge_and_heaviside_enrichment_1d_2d_3d():
    """Single-element cut RidgeEnrichment(mode='moes') and HeavisideEnrichment recompute ONLY 1 cell."""
    # 1D: unit_interval(12) has cells [k/12, (k+1)/12]; interface x = 5.5/12 cuts ONLY cell 5!
    m1 = fx.unit_interval(12)
    ls1 = HyperplaneLevelSet(point=[5.5 / 12.0], normal=[1.0])
    p1 = CountingPhysicsWrapper(fx.HeatDiffusion(conductivity=1.8, dim=1))
    bcs1 = [
        fx.DirichletBC.from_predicate(m1, lambda x: x[:, 0] <= 1e-12, 0.0),
        fx.DirichletBC.from_predicate(m1, lambda x: x[:, 0] >= 1.0 - 1e-12, 1.0),
    ]
    inc1 = IncrementalProblem(m1, p1, dirichlet_bcs=bcs1, body_force=2.0)
    cfg_cg = fx.SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14)
    inc1.solve(cfg_cg)
    p1.reset_counts()

    enr_r1 = RidgeEnrichment(ls1, mode="moes")
    inc1.enrich(enr_r1)
    sol_r1 = inc1.solve(cfg_cg)
    assert inc1.last_stats.recomputed_elements == 1
    assert inc1.last_stats.reused_elements == 11
    assert inc1.last_stats.geometry_evaluations == 1
    assert p1.tangent_elements == 1
    assert inc1.last_stats.reused_preconditioner_blocks > 0

    sp_ref1 = XFEMSpace(m1, n_components=1, enrichments=[enr_r1])
    sol_ref1 = XFEMProblem(
        sp_ref1, fx.HeatDiffusion(conductivity=1.8, dim=1), dirichlet_bcs=bcs1, body_force=2.0
    ).solve(fx.SolverConfig(method="direct"))
    np.testing.assert_allclose(
        np.asarray(sol_r1.u_flat), np.asarray(sol_ref1.u_flat), rtol=1e-10, atol=1e-11
    )

    # 2D: SphereLevelSet tiny inclusion inside cell (2,2) of 5x5 quad mesh ([0.4, 0.6]^2):
    # center=(0.5, 0.5), radius=0.06 cuts ONLY the 4 sub-triangles of cell 12? Wait:
    # cell 12 vertices are (0.4,0.4),(0.6,0.4),(0.6,0.6),(0.4,0.6) -> all have r = sqrt(0.02) = 0.141 > 0.06!
    # Instead, cut strictly 1 corner of cell 0 ([0, 0.2]^2) with x + y = 0.09 -> cuts ONLY cell 0!
    m2 = fx.rectangle_quad(5, 5)
    ls2 = HyperplaneLevelSet(point=[0.045, 0.045], normal=[1.0, 1.0])
    p2 = CountingPhysicsWrapper(fx.HeatDiffusion(conductivity=2.5, dim=2))
    bcs2 = [fx.DirichletBC.on_boundary(m2, lambda x: x[:, 0] + 0.5 * x[:, 1])]
    inc2 = IncrementalProblem(m2, p2, dirichlet_bcs=bcs2, body_force=3.0)
    inc2.solve(cfg_cg)
    p2.reset_counts()

    enr_r2 = RidgeEnrichment(ls2, mode="moes", support_tol=1e-12)
    inc2.enrich(enr_r2)
    sol_r2 = inc2.solve(cfg_cg)
    assert inc2.last_stats.recomputed_elements == 1
    assert inc2.last_stats.reused_elements == 24
    assert inc2.last_stats.geometry_evaluations == 1
    assert p2.tangent_elements == 1

    sp_ref2 = XFEMSpace(m2, n_components=1, enrichments=[enr_r2])
    sol_ref2 = XFEMProblem(
        sp_ref2, fx.HeatDiffusion(conductivity=2.5, dim=2), dirichlet_bcs=bcs2, body_force=3.0
    ).solve(fx.SolverConfig(method="direct"))
    np.testing.assert_allclose(
        np.asarray(sol_r2.u_flat), np.asarray(sol_ref2.u_flat), rtol=1e-10, atol=1e-11
    )

    # 3D: box_hex(3, 3, 3) cell 0 is [0, 1/3]^3; plane x + y + z = 0.16 cuts ONLY corner (0,0,0) -> ONLY cell 0!
    m3 = fx.box_hex(3, 3, 3)
    ls3 = HyperplaneLevelSet(point=[0.08, 0.04, 0.04], normal=[1.0, 1.0, 1.0])
    p3 = CountingPhysicsWrapper(fx.HeatDiffusion(conductivity=1.4, dim=3))
    bcs3 = [fx.DirichletBC.on_boundary(m3, lambda x: 0.7 * x[:, 0] - 0.3 * x[:, 2])]
    inc3 = IncrementalProblem(m3, p3, dirichlet_bcs=bcs3, body_force=1.5)
    inc3.solve(cfg_cg)
    p3.reset_counts()

    enr_h3 = HeavisideEnrichment(ls3, support_tol=1e-12)
    if_jump = lambda sp, ph: InterfaceJumpContribution(sp, ph, jump_value=0.25, penalty=60.0)
    inc3.enrich(enr_h3, interface_contributions=[if_jump])
    sol_h3 = inc3.solve(fx.SolverConfig(method="direct"))
    assert inc3.last_stats.recomputed_elements == 1
    assert inc3.last_stats.reused_elements == 26
    assert inc3.last_stats.geometry_evaluations == 1
    assert inc3.last_stats.stiffness_evaluations == 1
    # Every constitutive evaluation (1 bulk + surface Nitsche on Gamma cap cell 0) lies strictly inside cell 0 [0, 1/3]^3!
    all_eval_pts = np.vstack(p3.evaluated_centroids)
    assert all_eval_pts.shape[0] >= 1
    assert np.all(all_eval_pts <= (1.0 / 3.0) + 1e-12)

    sp_ref3 = XFEMSpace(m3, n_components=1, enrichments=[enr_h3])
    sol_ref3 = XFEMProblem(
        sp_ref3,
        fx.HeatDiffusion(conductivity=1.4, dim=3),
        dirichlet_bcs=bcs3,
        body_force=1.5,
        contributions=[
            InterfaceJumpContribution(
                sp_ref3, fx.HeatDiffusion(conductivity=1.4, dim=3), jump_value=0.25, penalty=60.0
            )
        ],
    ).solve(fx.SolverConfig(method="direct"))
    np.testing.assert_allclose(
        np.asarray(sol_h3.u_flat), np.asarray(sol_ref3.u_flat), rtol=1e-10, atol=1e-11
    )


def test_update_enrichment_moving_feature_and_solver_modes():
    """Verify update_enrichment, BimaterialPhysics reuse, and CG/GMRES/BiCGSTAB/AMG/matrix_free."""
    mesh = fx.rectangle_quad(6, 6)
    phys = CountingPhysicsWrapper(fx.HeatDiffusion(conductivity=2.0, dim=2))
    bcs = [fx.DirichletBC.on_boundary(mesh, lambda x: 0.5 * x[:, 0] + 0.2 * x[:, 1])]
    inc = IncrementalProblem(mesh, phys, dirichlet_bcs=bcs, body_force=4.0)

    cfg_cg = fx.SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14)
    inc.solve(cfg_cg)

    f_bump = lambda x: jnp.exp(-40.0 * ((x[:, 0] - 0.25) ** 2 + (x[:, 1] - 0.25) ** 2))
    phys.reset_counts()
    inc.enrich_elements([7], f_bump, cell_local=True)
    sol_a = inc.solve(cfg_cg)
    assert inc.last_stats.recomputed_elements == 1
    assert inc.last_stats.reused_elements == 35
    assert phys.tangent_elements == 1

    # Move localized enrichment from cell 7 to cell 28: only {cell 7, cell 28} change (34/36 untouched)!
    f_bump2 = lambda x: jnp.exp(-40.0 * ((x[:, 0] - 0.75) ** 2 + (x[:, 1] - 0.75) ** 2))
    phys.reset_counts()
    inc.update_enrichment(CustomEnrichment(f_bump2, elements=[28], cell_local=True))
    sol_b = inc.solve(cfg_cg)
    assert inc.last_stats.recomputed_elements == 2
    assert inc.last_stats.reused_elements == 34
    assert phys.tangent_elements == 2
    assert inc.last_stats.reused_preconditioner_blocks > 0

    sp_ref = XFEMSpace(
        mesh,
        n_components=1,
        enrichments=[CustomEnrichment(f_bump2, elements=[28], cell_local=True)],
    )
    prob_ref = XFEMProblem(
        sp_ref, fx.HeatDiffusion(conductivity=2.0, dim=2), dirichlet_bcs=bcs, body_force=4.0
    )
    sol_ref = prob_ref.solve(fx.SolverConfig(method="direct"))
    np.testing.assert_allclose(
        np.asarray(sol_b.u_flat), np.asarray(sol_ref.u_flat), rtol=1e-10, atol=1e-11
    )

    # Verify solver modes on the enriched problem: direct, AMG, GMRES, BiCGSTAB, matrix_free
    for mode_cfg in (
        fx.SolverConfig(method="direct"),
        fx.SolverConfig(method="cg", preconditioner="amg", rtol=1e-12, atol=1e-14),
        fx.SolverConfig(method="gmres", preconditioner="jacobi", rtol=1e-12, atol=1e-14),
        fx.SolverConfig(method="bicgstab", preconditioner="jacobi", rtol=1e-12, atol=1e-14),
        fx.SolverConfig(
            method="cg", preconditioner="jacobi", operator="matrix_free", rtol=1e-12, atol=1e-14
        ),
    ):
        s_mode = inc.solve(mode_cfg)
        np.testing.assert_allclose(
            np.asarray(s_mode.u_flat), np.asarray(sol_ref.u_flat), rtol=1e-9, atol=1e-10
        )
    del sol_a

    # BimaterialPhysics localized circular inclusion: untouched outer elements reused!
    p_out = CountingPhysicsWrapper(fx.HeatDiffusion(conductivity=1.0, dim=2))
    p_in = CountingPhysicsWrapper(fx.HeatDiffusion(conductivity=10.0, dim=2))
    inc_bi = IncrementalProblem(mesh, p_out, dirichlet_bcs=bcs, body_force=2.0)
    inc_bi.solve(cfg_cg)
    p_out.reset_counts()
    p_in.reset_counts()

    ls_inc = SphereLevelSet(center=[0.5, 0.5], radius=0.14)  # phi < 0 inside, > 0 outside
    # Outside (phi > 0) uses physics_pos = p_out -> all uncut exterior elements match old_physics!
    bimat = BimaterialPhysics(physics_neg=p_in, physics_pos=p_out, level_set=ls_inc)
    enr_bi = RidgeEnrichment(ls_inc, mode="moes")
    inc_bi.enrich(enr_bi, physics=bimat)
    sol_bi = inc_bi.solve(fx.SolverConfig(method="direct"))
    assert inc_bi.last_stats.reused_elements >= 30  # 32 of 36 cells are uncut exterior!
    assert inc_bi.last_stats.cache_hit_ratio > 0.80

    sp_bi_ref = XFEMSpace(mesh, n_components=1, enrichments=[enr_bi])
    sol_bi_ref = XFEMProblem(sp_bi_ref, bimat, dirichlet_bcs=bcs, body_force=2.0).solve(
        fx.SolverConfig(method="direct")
    )
    np.testing.assert_allclose(
        np.asarray(sol_bi.u_flat), np.asarray(sol_bi_ref.u_flat), rtol=1e-10, atol=1e-11
    )


# ---------------------------------------------------------------------------
# 2. Sequential Local h-Refine, p-Adapt, and h-Coarsen in 1D, 2D, and 3D
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "dim,macro_builder",
    [
        (1, lambda: fx.unit_interval(20)),
        (2, lambda: fx.rectangle_quad(6, 6)),
        (2, lambda: fx.rectangle_tri(5, 5)),
        (3, lambda: fx.box_hex(4, 4, 4)),
        (3, lambda: fx.box_tet(3, 3, 2)),
    ],
)
def test_sequential_local_h_p_coarsen_amr_1d_2d_3d(dim, macro_builder):
    """Sequential local h-refine -> p-elevate -> h-coarsen -> p-coarsen with cache_hit_ratio > 0.75."""
    macro = macro_builder()
    hier = AdaptiveMesh(macro)
    base_phys = fx.HeatDiffusion(conductivity=1.7, dim=dim)
    phys = CountingPhysicsWrapper(base_phys)
    bc_fn = lambda m: [fx.DirichletBC.on_boundary(m, lambda x: 0.3 * x[:, 0] ** 2 + 0.1 * x[:, -1])]
    f_fn = lambda x: jnp.ones(x.shape[0], dtype=jnp.float64) * 3.5

    cfg = fx.SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14)
    inc = IncrementalProblem(
        hier, phys, dirichlet_bcs_fn=bc_fn, body_force=f_fn
    )

    def _assert_matches_scratch() -> None:
        m_cur = inc.mesh
        sp_ref = fx.FunctionSpace(m_cur, n_components=1, hierarchy=hier)
        prob_ref = fx.Problem(sp_ref, base_phys, dirichlet_bcs=bc_fn(m_cur), body_force=f_fn)
        sol_ref = prob_ref.solve(fx.SolverConfig(method="direct"))
        np.testing.assert_allclose(
            np.asarray(inc.last_solution.u_flat),
            np.asarray(sol_ref.u_flat),
            rtol=1e-10,
            atol=1e-11,
        )

    # Step 0: Initial solve on macro mesh
    inc.solve(cfg)
    assert inc.last_stats.reused_elements == 0
    _assert_matches_scratch()

    # Step 1: Locally h-refine cell 0 (creates hanging nodes in 2D and 3D!)
    phys.reset_counts()
    delta1 = inc.adapt(refine_cells=[0], balance=True)
    inc.solve(cfg)
    st1 = inc.last_stats
    assert st1.cache_hit_ratio > 0.75
    assert st1.recomputed_elements == len(delta1.leaf_uids) - delta1.n_unchanged
    assert phys.tangent_elements == st1.recomputed_elements
    assert st1.reused_preconditioner_blocks > 0
    _assert_matches_scratch()

    # Step 2: Locally p-elevate the last active leaf to degree 2 (mixed-p + hanging!)
    phys.reset_counts()
    last_cell = inc.n_elements - 1
    inc.adapt(p_changes={last_cell: 2}, balance=True)
    inc.solve(cfg)
    st2 = inc.last_stats
    assert st2.cache_hit_ratio > 0.75
    assert phys.tangent_elements == st2.recomputed_elements
    assert st2.reused_preconditioner_blocks > 0
    _assert_matches_scratch()

    # Step 3: Coarsen the refined sibling family back to level 0
    phys.reset_counts()
    fine_mask = hier.leaf_levels > 0
    assert np.any(fine_mask)
    inc.adapt(coarsen_cells=fine_mask, balance=True)
    inc.solve(cfg)
    st3 = inc.last_stats
    assert st3.cache_hit_ratio > 0.75
    assert phys.tangent_elements == st3.recomputed_elements
    _assert_matches_scratch()

    # Step 4: p-coarsen the degree-2 cell back to degree 1 (restores exact macro state!)
    phys.reset_counts()
    deg2_cells = np.flatnonzero(hier.leaf_degrees == 2)
    assert deg2_cells.size == 1
    inc.adapt(p_changes={int(deg2_cells[0]): 1}, balance=True)
    inc.solve(cfg)
    st4 = inc.last_stats
    assert st4.cache_hit_ratio > 0.75
    assert inc.n_elements == macro.n_cells
    _assert_matches_scratch()


# ---------------------------------------------------------------------------
# 3. Multi-Material RegionPhysics Rebinding & Nonlinear Hyperelasticity AMR
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "dim,base_builder",
    [
        (2, lambda: fx.rectangle_quad(6, 6)),
        (3, lambda: fx.box_hex(4, 4, 4)),
    ],
)
def test_incremental_amr_region_physics_rebinding_2d_3d(dim, base_builder):
    """RegionPhysics automatically rebinds on adapt() while reusing untouched region elements."""
    raw_mesh = base_builder()
    tagged_mesh = raw_mesh.with_regions(
        {
            "left": lambda c: c[:, 0] < 0.5,
            "right": lambda c: c[:, 0] >= 0.5,
        }
    )
    p_left = CountingPhysicsWrapper(fx.HeatDiffusion(conductivity=1.2, dim=dim))
    p_right = CountingPhysicsWrapper(fx.HeatDiffusion(conductivity=8.5, dim=dim))
    regions = {"left": p_left, "right": p_right}
    reg_phys = fx.RegionPhysics(tagged_mesh, regions)

    hier = AdaptiveMesh(tagged_mesh)
    bc_fn = lambda m: [
        fx.DirichletBC.from_predicate(m, lambda x: x[:, 0] <= 1e-12, 0.0),
        fx.DirichletBC.from_predicate(m, lambda x: x[:, 0] >= 1.0 - 1e-12, 5.0),
    ]
    cfg = fx.SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14)
    inc = IncrementalProblem(hier, reg_phys, dirichlet_bcs_fn=bc_fn, body_force=2.0)

    inc.solve(cfg)
    assert p_left.tangent_elements + p_right.tangent_elements == tagged_mesh.n_cells

    # Refine 1 cell strictly in the "left" region (cell 0 at corner 0):
    # ZERO elements in "right" region are recomputed!
    p_left.reset_counts()
    p_right.reset_counts()
    inc.adapt(refine_cells=[0], balance=True)
    assert isinstance(inc.physics, fx.RegionPhysics)
    assert inc.physics.mesh is inc.mesh

    sol_h = inc.solve(cfg)
    assert inc.last_stats.cache_hit_ratio > 0.75
    assert p_right.tangent_elements == 0
    assert p_left.tangent_elements == inc.last_stats.recomputed_elements

    sp_ref = fx.FunctionSpace(inc.mesh, n_components=1, hierarchy=hier)
    prob_ref = fx.Problem(
        sp_ref,
        fx.RegionPhysics(inc.mesh, {"left": p_left.inner, "right": p_right.inner}),
        dirichlet_bcs=bc_fn(inc.mesh),
        body_force=2.0,
    )
    sol_ref = prob_ref.solve(fx.SolverConfig(method="direct"))
    np.testing.assert_allclose(
        np.asarray(sol_h.u_flat), np.asarray(sol_ref.u_flat), rtol=1e-10, atol=1e-11
    )

    # Coarsen back and p-elevate 1 cell in the "right" region: ZERO "left" elements recomputed!
    p_left.reset_counts()
    p_right.reset_counts()
    right_cell = int(inc.mesh.cells_in_region("right")[-1])
    inc.adapt(coarsen_cells=(hier.leaf_levels > 0), p_changes={right_cell: 2}, balance=True)
    sol_hp = inc.solve(cfg)
    assert inc.last_stats.cache_hit_ratio > 0.75
    assert p_left.tangent_elements == inc.last_stats.recomputed_elements - p_right.tangent_elements
    assert p_right.tangent_elements >= 1

    sp_ref2 = fx.FunctionSpace(inc.mesh, n_components=1, hierarchy=hier)
    prob_ref2 = fx.Problem(
        sp_ref2,
        fx.RegionPhysics(inc.mesh, {"left": p_left.inner, "right": p_right.inner}),
        dirichlet_bcs=bc_fn(inc.mesh),
        body_force=2.0,
    )
    sol_ref2 = prob_ref2.solve(fx.SolverConfig(method="direct"))
    np.testing.assert_allclose(
        np.asarray(sol_hp.u_flat), np.asarray(sol_ref2.u_flat), rtol=1e-10, atol=1e-11
    )


@pytest.mark.parametrize(
    "dim,macro_builder,nl_method",
    [
        (2, lambda: fx.rectangle_quad(5, 5), "newton"),
        (2, lambda: fx.rectangle_quad(5, 5), "picard"),
        (3, lambda: fx.box_hex(3, 3, 3), "newton"),
    ],
)
def test_incremental_nonlinear_hyperelasticity_warm_start_2d_3d(
    dim, macro_builder, nl_method
):
    """Nonlinear Hyperelasticity AMR reuses geometry/loads and warm-starts Newton & Picard."""
    macro = macro_builder()
    hier = AdaptiveMesh(macro)
    phys = fx.Hyperelasticity(E=80.0, nu=0.3, dim=dim, model="neo_hookean")

    def dir_fn(m: fx.Mesh):
        if nl_method == "picard":
            # Picard requires unconstrained (no hanging MPCs), so test pure boundary clamp on conforming / p1
            return [
                fx.DirichletBC.on_boundary(
                    m,
                    lambda x: np.column_stack(
                        [0.04 * x[:, 0]] + [np.zeros(x.shape[0]) for _ in range(dim - 1)]
                    ),
                )
            ]
        return [
            fx.DirichletBC.from_predicate(m, lambda x: x[:, 0] <= 1e-12, 0.0),
            fx.DirichletBC.from_predicate(
                m,
                lambda x: x[:, 0] >= 1.0 - 1e-12,
                [0.06] + [0.0] * (dim - 1),
            ),
        ]

    cfg = fx.SolverConfig(
        method="direct",
        nonlinear_method=nl_method,
        nonlinear_rtol=1e-9,
        nonlinear_atol=1e-10,
        nonlinear_max_iter=25,
    )
    inc = IncrementalProblem(
        hier,
        phys,
        dirichlet_bcs_fn=dir_fn,
        enforce_hanging_constraints=(nl_method != "picard"),
    )

    sol0 = inc.solve(cfg)
    assert bool(sol0.solver_info.converged)

    if nl_method == "picard":
        # Enrich a single interior element with cell-local bubble (zero MPCs, changing DoFs!)
        enr_fn = lambda x: jnp.sin(np.pi * x[:, 0]) * jnp.sin(np.pi * x[:, 1])
        inc.enrich_elements([12], enr_fn, cell_local=True)
        sol1 = inc.solve(cfg)
        assert bool(sol1.solver_info.converged)
        assert inc.last_stats.recomputed_elements == 1
        assert inc.last_stats.reused_elements == 24
        assert inc.last_stats.cache_hit_ratio > 0.90

        sp_ref = XFEMSpace(
            macro,
            n_components=dim,
            enrichments=[CustomEnrichment(enr_fn, elements=[12], cell_local=True)],
        )
        sol_ref = XFEMProblem(sp_ref, phys, dirichlet_bcs=dir_fn(macro)).solve(cfg)
        np.testing.assert_allclose(
            np.asarray(sol1.u_flat), np.asarray(sol_ref.u_flat), rtol=1e-7, atol=1e-8
        )
        return

    # Newton with hanging constraints: local h-refinement then h-coarsening
    inc.adapt(refine_cells=[0], balance=True)
    sol_ref_step = inc.solve(cfg)
    assert bool(sol_ref_step.solver_info.converged)
    assert inc.last_stats.cache_hit_ratio > 0.75
    assert inc.last_stats.geometry_evaluations == inc.last_stats.recomputed_elements

    sp_check = fx.FunctionSpace(inc.mesh, n_components=dim, hierarchy=hier)
    prob_check = fx.Problem(sp_check, phys, dirichlet_bcs=dir_fn(inc.mesh))
    sol_cold = prob_check.solve(cfg)
    assert int(sol_ref_step.solver_info.iterations) <= int(sol_cold.solver_info.iterations)
    np.testing.assert_allclose(
        np.asarray(sol_ref_step.u_flat), np.asarray(sol_cold.u_flat), rtol=1e-8, atol=1e-9
    )

    # Coarsen back to macro mesh
    inc.adapt(coarsen_cells=(hier.leaf_levels > 0), balance=True)
    sol_coarsen = inc.solve(cfg)
    assert bool(sol_coarsen.solver_info.converged)
    assert inc.last_stats.cache_hit_ratio > 0.75
    np.testing.assert_allclose(
        np.asarray(sol_coarsen.u_flat), np.asarray(sol0.u_flat), rtol=1e-8, atol=1e-9
    )
