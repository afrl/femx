"""Independent black-box acceptance & challenger tests for R2: Adaptive Mesh Refinement (AMR)
across 1D, 2D, and 3D (refinement, coarsening/de-refinement, Kelly & ZZ error estimators,
hp-smoothness & marking, RegionPhysics & stateful physics safety, and solution transfer).
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
from femx import (
    CellType,
    DirichletBC,
    FacetBlock,
    FunctionSpace,
    HeatDiffusion,
    IsotropicContinuumDamage,
    LinearElasticity,
    Mesh,
    NeumannBC,
    Problem,
    RegionPhysics,
    SolverConfig,
    box_hex,
    box_mixed_tet_hex,
    box_tet,
    rectangle_mixed_tri_quad,
    rectangle_quad,
    rectangle_tri,
    unit_interval,
)
from femx.amr import (
    AdaptationResult,
    AdaptiveMesh,
    estimate_hp_smoothness,
    kelly_error_estimator,
    mark_elements,
    mark_hp_elements,
    transfer_solution,
    zz_error_estimator,
)
from femx.fem import ConstraintSystem


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mesh_volume_and_min_det(mesh: Mesh) -> tuple[float, float]:
    space = FunctionSpace(mesh, n_components=1, enforce_hanging_constraints=False)
    vol = 0.0
    min_det = np.inf
    for b in space.batches:
        vol += float(jnp.sum(b.geometry.JxW))
        min_det = min(min_det, float(jnp.min(b.geometry.det_J)))
    return vol, min_det


def _gaussian_manufactured_problem(center: tuple[float, ...], alpha: float = 50.0):
    """Exact u(x) = exp(-alpha * |x - c|^2) and f(x) = -Laplacian(u)(x) in R^d."""
    c_arr = jnp.asarray(center, dtype=jnp.float64)

    def u_pt(pt: jax.Array) -> jax.Array:
        r2 = jnp.sum((pt - c_arr) ** 2)
        return jnp.exp(-alpha * r2)

    hess_fn = jax.hessian(u_pt)
    u_scalar = jax.vmap(u_pt)
    u_field = lambda x: u_scalar(jnp.asarray(x, dtype=jnp.float64))[..., None]
    grad_field = jax.vmap(lambda pt: jax.grad(u_pt)(pt)[None, :])
    rhs_fn = jax.vmap(lambda pt: -jnp.trace(hess_fn(pt)))
    return u_scalar, u_field, grad_field, rhs_fn


def _attach_left_boundary_tag(mesh: Mesh, tag_id: int = 11, tag_name: str = "left") -> Mesh:
    left_fbs = []
    for fb in mesh.boundary_facet_blocks():
        coords = mesh.vertices[fb.facets]
        mask = np.all(np.isclose(coords[..., 0], 0.0, atol=1e-10), axis=1)
        if np.any(mask):
            sub_facets = fb.facets[mask]
            left_fbs.append(
                FacetBlock(
                    cell_type=fb.cell_type,
                    degree=fb.degree,
                    facets=sub_facets,
                    tags=np.full(len(sub_facets), tag_id, dtype=np.int32),
                )
            )
    return Mesh.from_blocks(
        mesh.vertices,
        mesh.cell_blocks,
        facet_blocks=left_fbs,
        boundary_names={tag_name: tag_id},
    )


# ---------------------------------------------------------------------------
# 1. Hierarchy Integrity, 2:1 Balance, Coarsen Veto, & Round-Trip (All 7 Topologies)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,builder",
    [
        ("1d_interval", lambda: unit_interval(4, degree=2)),
        ("2d_tri", lambda: rectangle_tri(2, 2, degree=2)),
        ("2d_quad", lambda: rectangle_quad(2, 2, degree=2)),
        ("2d_mixed_tri_quad", lambda: rectangle_mixed_tri_quad(2, 2, degree=2)),
        ("3d_tet", lambda: box_tet(1, 1, 1, degree=2)),
        ("3d_hex", lambda: box_hex(2, 1, 1, degree=2)),
        ("3d_mixed_tet_hex", lambda: box_mixed_tet_hex(2, 1, 1, degree=2)),
    ],
)
def test_r2_hierarchy_refine_coarsen_roundtrip_balance_and_tags_all_topologies(
    name: str, builder: Callable[[], Mesh]
) -> None:
    macro = _attach_left_boundary_tag(builder()).with_regions(
        {"r0": lambda c: c[:, 0] < 0.5, "r1": lambda c: c[:, 0] >= 0.5}
    )
    vol0, min_det0 = _mesh_volume_and_min_det(macro)
    assert min_det0 > 0.0
    n_cells0 = macro.n_cells
    n_verts0 = macro.n_vertices
    left_facets0 = macro.facets_with_tag("left").shape[0]

    am = AdaptiveMesh(macro)
    uids0 = am.leaf_uids.copy()

    # Step 1: Locally refine cell 0 -> 2 levels deep with 2:1 balance=True.
    d1 = am.adapt(refine_cells=[0], balance=True)
    assert isinstance(d1, AdaptationResult)
    assert d1.mesh.n_cells > n_cells0
    # Unchanged leaves must preserve their exact persistent UIDs:
    for old_i, new_i in d1.unchanged_map:
        assert int(d1.leaf_uids[new_i]) == int(uids0[old_i])

    # Refine one level-1 child again -> creates level-2 leaves and forces 2:1 propagation if needed.
    lvl1_child = int(np.where(d1.leaf_levels == 1)[0][0])
    d2 = am.adapt(refine_cells=[lvl1_child], balance=True)
    assert int(d2.leaf_levels.max()) == 2
    vol2, min_det2 = _mesh_volume_and_min_det(d2.mesh)
    assert min_det2 > 0.0
    np.testing.assert_allclose(vol2, vol0, rtol=1e-12, atol=1e-13)
    assert d2.mesh.cell_tags is not None and len(d2.mesh.cell_tags) == d2.mesh.n_cells
    assert d2.mesh.facets_with_tag("left").shape[0] >= left_facets0

    # Verify exact quadratic polynomial patch test on the adapted non-conforming mesh!
    d = d2.mesh.dim
    u_poly = lambda x: (0.25 + 0.6 * x[:, 0] - 0.3 * (x[:, 0] ** 2) + (0.4 * x[:, -1] ** 2 if d > 1 else 0.0))
    lap_const = -0.6 + (0.8 if d > 1 else 0.0)
    sp_nc = FunctionSpace(d2.mesh, n_components=1, hierarchy=am)
    sol_nc = Problem(
        sp_nc,
        HeatDiffusion(conductivity=1.0, dim=d),
        dirichlet_bcs=[DirichletBC.on_boundary(d2.mesh, value=lambda x: u_poly(jnp.asarray(x, dtype=jnp.float64)))],
        body_force=lambda x: jnp.full(x.shape[0], -lap_const, dtype=jnp.float64),
    ).solve(SolverConfig(method="direct"))
    assert float(sol_nc.l2_error(lambda x: u_poly(x)[..., None])) < 1e-11

    # Step 2: 2:1 balance coarsening veto — try to coarsen ONLY level-1 leaves while level-2 leaves remain active!
    lvl1_only = np.where(am.leaf_levels == 1)[0]
    if len(lvl1_only) > 0:
        d_veto = am.adapt(coarsen_cells=lvl1_only, balance=True)
        # Adjacent level-1 siblings touching level-2 leaves cannot coarsen to level 0 without violating 2:1!
        assert int(d_veto.leaf_levels.max()) == 2
        # Check no shared-corner active cells differ by > 1 level on 1-ring vertex adjacency for 2D/3D single-block:
        # (Specifically, level-0 cannot directly touch level-2 across a shared facet.)
        lvl2_verts = set()
        offset = 0
        for cb in d_veto.mesh.cell_blocks:
            n_cb = cb.n_cells
            lvls_cb = d_veto.leaf_levels[offset : offset + n_cb]
            n_corners = cb.cell_type.n_vertices
            for local_e in np.where(lvls_cb == 2)[0]:
                lvl2_verts.update(int(v) for v in cb.cells[local_e, :n_corners])
            offset += n_cb
        offset = 0
        for cb in d_veto.mesh.cell_blocks:
            n_cb = cb.n_cells
            lvls_cb = d_veto.leaf_levels[offset : offset + n_cb]
            n_corners = cb.cell_type.n_vertices
            n_facet_corners = 1 if d == 1 else (2 if d == 2 else (3 if cb.cell_type == CellType.TETRAHEDRON else 4))
            for local_e in np.where(lvls_cb == 0)[0]:
                shared = sum(1 for v in cb.cells[local_e, :n_corners] if int(v) in lvl2_verts)
                assert shared < n_facet_corners, f"2:1 facet balance violated on {name}: shared={shared}"
            offset += n_cb

    # Step 3: Coarsen all the way back to macro level 0 (two coarsen passes: lvl 2->1, then lvl 1->0),
    # then refine & coarsen again to prove repeatable state integrity with zero drift!
    for _ in range(2):
        while int(am.leaf_levels.max()) > 0:
            am.adapt(coarsen_cells=np.ones(am.mesh.n_cells, dtype=bool), balance=True)
        assert am.mesh.n_cells == n_cells0
        assert am.mesh.n_vertices == n_verts0
        assert np.all(am.leaf_levels == 0)
        np.testing.assert_array_equal(am.leaf_uids, uids0)
        assert am.mesh.facets_with_tag("left").shape[0] == left_facets0
        vol_back, min_det_back = _mesh_volume_and_min_det(am.mesh)
        assert min_det_back > 0.0
        np.testing.assert_allclose(vol_back, vol0, rtol=1e-13, atol=1e-13)
        # Refine cell 0 again on the second loop iteration before coarsening back:
        am.adapt(refine_cells=[0], balance=True)
    while int(am.leaf_levels.max()) > 0:
        am.adapt(coarsen_cells=np.ones(am.mesh.n_cells, dtype=bool), balance=True)
    assert am.mesh.n_cells == n_cells0 and am.mesh.n_vertices == n_verts0


# ---------------------------------------------------------------------------
# 2. Error Estimator Invariants: Exact Polynomials, RegionPhysics, Stateful, & Smoothness
# ---------------------------------------------------------------------------


def test_r2_estimators_vanish_on_exact_polynomials_including_hanging_and_dirichlet_boundaries() -> None:
    # Build a 2D non-conforming P2 quad mesh AND a 3D non-conforming P2 hex mesh.
    am2 = AdaptiveMesh(rectangle_quad(2, 2, degree=2))
    m2 = am2.adapt(refine_cells=[0], balance=True).mesh
    u2 = lambda x: 1.2 - 0.7 * x[:, 0] + 0.5 * x[:, 1] + 0.8 * (x[:, 0] ** 2) - 0.3 * x[:, 0] * x[:, 1] + 0.4 * (x[:, 1] ** 2)
    # kappa = 2.0, Laplacian(u2) = 1.6 + 0.8 = 2.4 => body_force = -kappa * 2.4 = -4.8
    kappa = 2.0
    sp2 = FunctionSpace(m2, n_components=1, hierarchy=am2)
    left_bc = DirichletBC.from_predicate(
        m2, lambda x: np.isclose(x[:, 0], 0.0), value=lambda x: u2(jnp.asarray(x, dtype=jnp.float64))
    )
    other_bc = DirichletBC.from_predicate(
        m2,
        lambda x: np.isclose(x[:, 0], 1.0) | np.isclose(x[:, 1], 0.0) | np.isclose(x[:, 1], 1.0),
        value=lambda x: u2(jnp.asarray(x, dtype=jnp.float64)),
    )
    prob2 = Problem(
        sp2,
        HeatDiffusion(conductivity=kappa, dim=2),
        dirichlet_bcs=[left_bc, other_bc],
        body_force=lambda x: jnp.full(x.shape[0], -4.8, dtype=jnp.float64),
    )
    sol2 = prob2.solve(SolverConfig(method="direct"))

    # 1. With `problem=prob2` (includes exact interior residual, excludes Dirichlet reactions): must vanish!
    eta_kelly_prob = np.asarray(kelly_error_estimator(sol2, problem=prob2))
    assert eta_kelly_prob.shape == (m2.n_cells,)
    np.testing.assert_allclose(eta_kelly_prob, 0.0, atol=1e-11)

    # 2. Calling `kelly_error_estimator(sol2)` directly WITHOUT passing `problem` or `body_force` must default
    # `include_interior_residual=False` so it ONLY measures flux jumps (which are also 0!), NOT ||Lap(u) - 0||!
    eta_kelly_jump_only = np.asarray(kelly_error_estimator(sol2))
    np.testing.assert_allclose(eta_kelly_jump_only, 0.0, atol=1e-11)

    # 3. ZZ estimator (`consistent_l2` default) with hanging constraints on recovered flux must also vanish!
    eta_zz = np.asarray(zz_error_estimator(sol2))
    assert eta_zz.shape == (m2.n_cells,)
    np.testing.assert_allclose(eta_zz, 0.0, atol=1e-11)

    # 4. 3D non-conforming P2 hex exact quadratic solution:
    am3 = AdaptiveMesh(box_hex(2, 1, 1, degree=2))
    m3 = am3.adapt(refine_cells=[0], balance=True).mesh
    u3 = lambda x: 0.5 + 0.4 * x[:, 0] - 0.2 * x[:, 1] + 0.3 * (x[:, 0] ** 2) - 0.3 * (x[:, 2] ** 2)  # harmonic! Lap = 0
    prob3 = Problem(
        FunctionSpace(m3, n_components=1, hierarchy=am3),
        HeatDiffusion(conductivity=1.5, dim=3),
        dirichlet_bcs=[DirichletBC.on_boundary(m3, value=lambda x: u3(jnp.asarray(x, dtype=jnp.float64)))],
    )
    sol3 = prob3.solve(SolverConfig(method="direct"))
    np.testing.assert_allclose(np.asarray(kelly_error_estimator(sol3, problem=prob3)), 0.0, atol=1e-11)
    np.testing.assert_allclose(np.asarray(zz_error_estimator(sol3)), 0.0, atol=1e-11)


def test_r2_estimators_respect_bimaterial_region_flux_continuity_and_stateful_physics() -> None:
    # Exact piecewise-linear 2D bimaterial conduction across mesh-aligned interface x = 0.5:
    # k_left = 1.0, k_right = 5.0; u(x) = 5*x for x <= 0.5, and 2.5 + 1.0*(x - 0.5) for x >= 0.5.
    # Normal heat flux -k * du/dx = -5.0 everywhere (zero normal flux jump!), while grad(u) jumps 5x!
    mesh = rectangle_quad(4, 2, degree=1).with_regions(
        {"left": lambda c: c[:, 0] < 0.5, "right": lambda c: c[:, 0] >= 0.5}
    )
    reg_phys = RegionPhysics(
        mesh,
        {
            "left": HeatDiffusion(conductivity=1.0, dim=2),
            "right": HeatDiffusion(conductivity=5.0, dim=2),
        },
    )
    u_bimat = lambda x: jnp.where(x[:, 0] <= 0.5, 5.0 * x[:, 0], 2.5 + 1.0 * (x[:, 0] - 0.5))
    prob = Problem(
        FunctionSpace(mesh, n_components=1),
        reg_phys,
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, value=lambda x: u_bimat(jnp.asarray(x, dtype=jnp.float64)))],
    )
    sol = prob.solve(SolverConfig(method="direct"))
    np.testing.assert_allclose(np.asarray(kelly_error_estimator(sol, problem=prob)), 0.0, atol=1e-11)
    np.testing.assert_allclose(np.asarray(zz_error_estimator(sol)), 0.0, atol=1e-11)

    # Stateful continuum damage check: estimators must read committed `sol.state` without mutating it!
    m_dmg = rectangle_quad(4, 2, bounds=((0.0, 2.0), (0.0, 1.0)), degree=1)
    dmg_phys = IsotropicContinuumDamage(E=100.0, nu=0.25, kappa_0=1e-3, kappa_f=5e-2, dim=2, formulation="plane_stress")
    prob_dmg = Problem(
        FunctionSpace(m_dmg, n_components=2),
        dmg_phys,
        dirichlet_bcs=[
            DirichletBC.from_predicate(m_dmg, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]),
            DirichletBC.from_predicate(m_dmg, lambda x: np.isclose(x[:, 0], 2.0), value=[0.02, 0.0]),
        ],
    )
    sol_dmg = prob_dmg.solve(SolverConfig(nonlinear_rtol=1e-10, nonlinear_max_iter=25))
    state_snapshot = jax.tree_util.tree_map(lambda a: np.asarray(a).copy(), sol_dmg.state)
    eta_k_dmg = np.asarray(kelly_error_estimator(sol_dmg, problem=prob_dmg))
    eta_z_dmg = np.asarray(zz_error_estimator(sol_dmg))
    assert np.all(np.isfinite(eta_k_dmg)) and np.all(eta_k_dmg >= 0.0)
    assert np.all(np.isfinite(eta_z_dmg)) and np.all(eta_z_dmg >= 0.0)
    for s_before, s_after in zip(
        jax.tree_util.tree_leaves(state_snapshot), jax.tree_util.tree_leaves(sol_dmg.state)
    ):
        np.testing.assert_array_equal(s_before, np.asarray(s_after))


def test_r2_hp_smoothness_discriminates_smooth_vs_singular_elements() -> None:
    # 1D degree-3 mesh on [0, 1] with a sharp localized step/peak near x = 0.125 and smooth behavior near x = 0.875.
    m = unit_interval(8, degree=3)
    u_sharp = lambda x: jnp.tanh(60.0 * (x[:, 0] - 0.125)) + 0.2 * (x[:, 0] ** 2)
    hess = jax.hessian(lambda pt: jnp.tanh(60.0 * (pt[0] - 0.125)) + 0.2 * (pt[0] ** 2))
    rhs = jax.vmap(lambda pt: -jnp.trace(hess(pt)))
    prob = Problem(
        FunctionSpace(m, n_components=1),
        HeatDiffusion(conductivity=1.0, dim=1),
        dirichlet_bcs=[DirichletBC.on_boundary(m, value=lambda x: u_sharp(jnp.asarray(x, dtype=jnp.float64)))],
        body_force=rhs,
    )
    sol = prob.solve(SolverConfig(method="direct"))
    smooth = np.asarray(estimate_hp_smoothness(sol))
    assert smooth.shape == (m.n_cells,)
    assert np.all((smooth >= 0.0) & (smooth <= 1.0))
    # Smooth right-hand element (cell 7 on [0.875, 1.0]) must be markedly smoother than kink element (cell 0/1)!
    assert float(smooth[-1]) > float(min(smooth[0], smooth[1])) + 0.15


# ---------------------------------------------------------------------------
# 3. End-to-End AMR Error-Reduction Cycles in 1D, 2D (All Shapes + Vector), and 3D
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("estimator_kind", ["kelly", "zz"])
def test_r2_1d_amr_error_reduction_on_localized_peak(estimator_kind: str) -> None:
    _, u_field, grad_field, rhs_fn = _gaussian_manufactured_problem((0.31,), alpha=140.0)
    am = AdaptiveMesh(unit_interval(6, degree=1))

    l2_errors, h1_errors = [], []
    for _ in range(4):
        m = am.mesh
        sp = FunctionSpace(m, n_components=1, hierarchy=am)
        prob = Problem(
            sp,
            HeatDiffusion(conductivity=1.0, dim=1),
            dirichlet_bcs=[DirichletBC.on_boundary(m, value=lambda x: u_field(x)[:, 0])],
            body_force=rhs_fn,
        )
        sol = prob.solve(SolverConfig(method="direct"))
        l2_errors.append(float(sol.l2_error(u_field)))
        h1_errors.append(float(sol.h1_seminorm_error(grad_field)))
        eta = kelly_error_estimator(sol, problem=prob) if estimator_kind == "kelly" else zz_error_estimator(sol)
        ref_mask, _ = mark_elements(eta, strategy="dorfler", refine_fraction=0.55, coarsen_fraction=0.0, hierarchy=am)
        assert np.any(ref_mask)
        am.adapt(refine_cells=ref_mask, balance=True)

    # Final solve on adapted mesh:
    m_fin = am.mesh
    sol_fin = Problem(
        FunctionSpace(m_fin, n_components=1, hierarchy=am),
        HeatDiffusion(conductivity=1.0, dim=1),
        dirichlet_bcs=[DirichletBC.on_boundary(m_fin, value=lambda x: u_field(x)[:, 0])],
        body_force=rhs_fn,
    ).solve(SolverConfig(method="direct"))
    l2_errors.append(float(sol_fin.l2_error(u_field)))
    h1_errors.append(float(sol_fin.h1_seminorm_error(grad_field)))

    assert l2_errors[-1] < 0.08 * l2_errors[0], f"1D {estimator_kind} AMR failed strong L2 reduction: {l2_errors}"
    assert h1_errors[-1] < 0.26 * h1_errors[0], f"1D {estimator_kind} AMR failed strong H1 reduction: {h1_errors}"
    for prev_e, next_e in zip(h1_errors[:-1], h1_errors[1:]):
        assert next_e < prev_e, f"Non-monotonic 1D {estimator_kind} AMR H1 error: {h1_errors}"

    # Verify refinement concentrated near x = 0.31 while far-field x > 0.85 remained coarse!
    centers = m_fin.vertices[m_fin.cells[:, :2]].mean(axis=1)[:, 0]
    near_lvls = am.leaf_levels[np.abs(centers - 0.31) < 0.08]
    far_lvls = am.leaf_levels[centers > 0.85]
    assert int(near_lvls.max()) >= 3 and int(far_lvls.max()) <= 1


@pytest.mark.parametrize(
    "builder,estimator_kind",
    [
        (lambda: rectangle_tri(3, 3, degree=1), "kelly"),
        (lambda: rectangle_quad(3, 3, degree=1), "zz"),
        (lambda: rectangle_mixed_tri_quad(4, 3, degree=1), "kelly"),
    ],
)
def test_r2_2d_amr_error_reduction_tri_quad_and_mixed(builder, estimator_kind: str) -> None:
    _, u_field, grad_field, rhs_fn = _gaussian_manufactured_problem((0.22, 0.78), alpha=55.0)
    am = AdaptiveMesh(builder())

    l2_errors, h1_errors = [], []
    for _ in range(3):
        m = am.mesh
        sp = FunctionSpace(m, n_components=1, hierarchy=am)
        prob = Problem(
            sp,
            HeatDiffusion(conductivity=1.0, dim=2),
            dirichlet_bcs=[DirichletBC.on_boundary(m, value=lambda x: u_field(x)[:, 0])],
            body_force=rhs_fn,
        )
        sol = prob.solve(SolverConfig(method="direct"))
        l2_errors.append(float(sol.l2_error(u_field)))
        h1_errors.append(float(sol.h1_seminorm_error(grad_field)))
        eta = kelly_error_estimator(sol, problem=prob) if estimator_kind == "kelly" else zz_error_estimator(sol)
        ref_mask, _ = mark_elements(eta, strategy="dorfler", refine_fraction=0.6, coarsen_fraction=0.0, hierarchy=am)
        am.adapt(refine_cells=ref_mask, balance=True)

    m_fin = am.mesh
    sp_fin = FunctionSpace(m_fin, n_components=1, hierarchy=am)
    assert len(sp_fin.hanging_constraints) > 0
    sol_fin = Problem(
        sp_fin,
        HeatDiffusion(conductivity=1.0, dim=2),
        dirichlet_bcs=[DirichletBC.on_boundary(m_fin, value=lambda x: u_field(x)[:, 0])],
        body_force=rhs_fn,
    ).solve(SolverConfig(method="direct"))
    l2_errors.append(float(sol_fin.l2_error(u_field)))
    h1_errors.append(float(sol_fin.h1_seminorm_error(grad_field)))

    assert l2_errors[-1] < 0.35 * l2_errors[0], f"2D {estimator_kind} AMR insufficient L2 reduction: {l2_errors}"
    assert h1_errors[-1] < 0.55 * h1_errors[0], f"2D {estimator_kind} AMR insufficient H1 reduction: {h1_errors}"
    for prev_e, next_e in zip(h1_errors[:-1], h1_errors[1:]):
        assert next_e < prev_e, f"Non-monotonic 2D {estimator_kind} H1 error: {h1_errors}"


def test_r2_2d_vector_elasticity_amr_localized_load_error_reduction() -> None:
    # Smooth localized displacement u = [exp(-40|x-c|^2), -0.5*exp(-40|x-c|^2)] on [0, 1]^2.
    E, nu = 120.0, 0.3
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    c_pt = jnp.array([0.25, 0.25], dtype=jnp.float64)

    def u_pt(pt: jax.Array) -> jax.Array:
        g = jnp.exp(-40.0 * jnp.sum((pt - c_pt) ** 2))
        return jnp.stack([g, -0.5 * g])

    def sigma_pt(pt: jax.Array) -> jax.Array:
        gu = jax.jacfwd(u_pt)(pt)
        eps = 0.5 * (gu + gu.T)
        return lam * jnp.trace(eps) * jnp.eye(2, dtype=jnp.float64) + 2.0 * mu * eps

    u_vec = jax.vmap(u_pt)
    grad_vec = jax.vmap(jax.jacfwd(u_pt))
    body_vec = jax.vmap(lambda pt: -jnp.einsum("ijj->i", jax.jacfwd(sigma_pt)(pt)))

    am = AdaptiveMesh(rectangle_quad(3, 3, degree=1))
    l2_errs, h1_errs = [], []
    for step in range(4):
        m = am.mesh
        sp = FunctionSpace(m, n_components=2, hierarchy=am)
        prob = Problem(
            sp,
            LinearElasticity(E=E, nu=nu, dim=2, formulation="plane_strain"),
            dirichlet_bcs=[DirichletBC.on_boundary(m, value=lambda x: u_vec(jnp.asarray(x, dtype=jnp.float64)))],
            body_force=body_vec,
        )
        sol = prob.solve(SolverConfig(method="direct"))
        l2_errs.append(float(sol.l2_error(u_vec)))
        h1_errs.append(float(sol.h1_seminorm_error(grad_vec)))
        if step < 3:
            eta = kelly_error_estimator(sol, problem=prob)
            ref_mask, _ = mark_elements(eta, strategy="dorfler", refine_fraction=0.55, coarsen_fraction=0.0, hierarchy=am)
            am.adapt(refine_cells=ref_mask, balance=True)

    assert l2_errs[-1] < 0.40 * l2_errs[0]
    assert h1_errs[-1] < 0.68 * h1_errs[0] and h1_errs[1] < h1_errs[0] and h1_errs[2] < h1_errs[1] and h1_errs[3] < h1_errs[2]


@pytest.mark.parametrize(
    "builder,estimator_kind",
    [
        (lambda: box_hex(2, 2, 2, degree=1), "kelly"),
        (lambda: box_tet(2, 2, 2, degree=1), "zz"),
        (lambda: box_mixed_tet_hex(2, 2, 2, degree=1), "kelly"),
    ],
)
def test_r2_3d_amr_error_reduction_hex_tet_and_mixed(builder, estimator_kind: str) -> None:
    _, u_field, grad_field, rhs_fn = _gaussian_manufactured_problem((0.18, 0.18, 0.18), alpha=28.0)
    am = AdaptiveMesh(builder())

    h1_errors = []
    for step in range(3):
        m = am.mesh
        sp = FunctionSpace(m, n_components=1, hierarchy=am)
        prob = Problem(
            sp,
            HeatDiffusion(conductivity=1.0, dim=3),
            dirichlet_bcs=[DirichletBC.on_boundary(m, value=lambda x: u_field(x)[:, 0])],
            body_force=rhs_fn,
        )
        sol = prob.solve(SolverConfig(method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13))
        h1_errors.append(float(sol.h1_seminorm_error(grad_field)))
        if step < 2:
            eta = kelly_error_estimator(sol, problem=prob) if estimator_kind == "kelly" else zz_error_estimator(sol)
            ref_mask, _ = mark_elements(
                eta, strategy="fixed_fraction", refine_fraction=0.25, coarsen_fraction=0.0, hierarchy=am
            )
            am.adapt(refine_cells=ref_mask, balance=True)

    assert len(FunctionSpace(am.mesh, n_components=1, hierarchy=am).hanging_constraints) > 0
    assert h1_errors[-1] < 0.62 * h1_errors[0], f"3D {estimator_kind} AMR insufficient reduction: {h1_errors}"
    assert h1_errors[1] < h1_errors[0] and h1_errors[2] < h1_errors[1]


# ---------------------------------------------------------------------------
# 4. Moving Feature AMR: Active Refinement Ahead + Coarsening Behind (1D, 2D, 3D)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim,macro_builder,c_start,c_end,alpha",
    [
        (1, lambda: unit_interval(8, degree=1), (0.15,), (0.85,), 120.0),
        (2, lambda: rectangle_quad(4, 4, degree=1), (0.15, 0.15), (0.85, 0.85), 50.0),
        (3, lambda: box_hex(2, 2, 2, degree=1), (0.12, 0.12, 0.12), (0.88, 0.88, 0.88), 30.0),
    ],
)
def test_r2_moving_feature_simultaneous_refinement_and_coarsening_1d_2d_3d(
    dim: int,
    macro_builder: Callable[[], Mesh],
    c_start: tuple[float, ...],
    c_end: tuple[float, ...],
    alpha: float,
) -> None:
    am = AdaptiveMesh(macro_builder())

    # Phase A: Refine twice around initial feature position `c_start`.
    _, u_a, _, rhs_a = _gaussian_manufactured_problem(c_start, alpha=alpha)
    n_steps_a = 2 if dim == 3 else 3
    for _ in range(n_steps_a):
        m = am.mesh
        prob = Problem(
            FunctionSpace(m, n_components=1, hierarchy=am),
            HeatDiffusion(conductivity=1.0, dim=dim),
            dirichlet_bcs=[DirichletBC.on_boundary(m, value=lambda x: u_a(x)[:, 0])],
            body_force=rhs_a,
        )
        sol = prob.solve(SolverConfig(method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13))
        eta = kelly_error_estimator(sol, problem=prob)
        ref_mask, _ = mark_elements(
            eta, strategy="fixed_fraction", refine_fraction=0.25, coarsen_fraction=0.0, hierarchy=am
        )
        am.adapt(refine_cells=ref_mask, balance=True)

    # Confirm initial refinement concentrated near `c_start`:
    m_mid = am.mesh
    c_mid = m_mid.vertices[m_mid.cells[:, : m_mid.cell_type.n_vertices]].mean(axis=1)
    dist_start_mid = np.linalg.norm(c_mid - np.asarray(c_start), axis=1)
    assert int(am.leaf_levels[dist_start_mid < 0.25].max()) >= 2

    # Phase B: Feature jumps to opposite corner `c_end` -> drive both refinement at `c_end` AND coarsening at `c_start`!
    _, u_b, grad_b, rhs_b = _gaussian_manufactured_problem(c_end, alpha=alpha)
    total_coarsened_families = 0
    err_b_initial = None
    err_b_final = None

    sp_prev = FunctionSpace(am.mesh, n_components=1, hierarchy=am)
    u_prev = jnp.zeros(sp_prev.n_dofs, dtype=jnp.float64)

    for step in range(2):
        m = am.mesh
        sp = FunctionSpace(m, n_components=1, hierarchy=am)
        prob = Problem(
            sp,
            HeatDiffusion(conductivity=1.0, dim=dim),
            dirichlet_bcs=[DirichletBC.on_boundary(m, value=lambda x: u_b(x)[:, 0])],
            body_force=rhs_b,
        )
        sol = prob.solve(
            SolverConfig(method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13),
            u0=u_prev if u_prev.shape[0] == sp.n_dofs else None,
        )
        err_now = float(sol.h1_seminorm_error(grad_b))
        if err_b_initial is None:
            err_b_initial = err_now
        eta = kelly_error_estimator(sol, problem=prob)
        ref_mask, crs_mask = mark_elements(
            eta,
            strategy="fixed_fraction",
            refine_fraction=0.25,
            coarsen_fraction=0.45,
            hierarchy=am,
        )
        delta = am.adapt(refine_cells=ref_mask, coarsen_cells=crs_mask, balance=True)
        total_coarsened_families += len(delta.coarsened_children_to_parent)
        sp_next = FunctionSpace(delta.mesh, n_components=1, hierarchy=am)
        cs_next = ConstraintSystem.from_bcs(
            sp_next,
            [DirichletBC.on_boundary(delta.mesh, value=lambda x: u_b(x)[:, 0])],
            (),
            hanging_constraints=sp_next.hanging_constraints,
        )
        u_prev = transfer_solution(sol.u_flat, sp, sp_next, delta, constraints=cs_next)
        sp_prev = sp_next

    # Final solve at `c_end`:
    m_end = am.mesh
    sol_end = Problem(
        FunctionSpace(m_end, n_components=1, hierarchy=am),
        HeatDiffusion(conductivity=1.0, dim=dim),
        dirichlet_bcs=[DirichletBC.on_boundary(m_end, value=lambda x: u_b(x)[:, 0])],
        body_force=rhs_b,
    ).solve(SolverConfig(method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13), u0=u_prev)
    err_b_final = float(sol_end.h1_seminorm_error(grad_b))

    assert total_coarsened_families > 0, f"Expected active de-refinement behind moving {dim}D feature"
    assert err_b_final < 0.78 * float(err_b_initial), (
        f"Expected error reduction at new {dim}D feature location: {err_b_initial} -> {err_b_final}"
    )
    c_fin = m_end.vertices[m_end.cells[:, : m_end.cell_type.n_vertices]].mean(axis=1)
    dist_end_fin = np.linalg.norm(c_fin - np.asarray(c_end), axis=1)
    dist_start_fin = np.linalg.norm(c_fin - np.asarray(c_start), axis=1)
    assert int(am.leaf_levels[dist_end_fin < 0.25].max()) >= 2
    # Old region near `c_start` must have coarsened below its peak or below `c_end`:
    assert float(am.leaf_levels[dist_start_fin < 0.25].mean()) < float(am.leaf_levels[dist_end_fin < 0.25].mean())


# ---------------------------------------------------------------------------
# 5. Exact Polynomial `transfer_solution` & End-to-End hp-AMR Loop
# ---------------------------------------------------------------------------


def test_r2_transfer_solution_exact_for_polynomials_across_combined_hp_refine_and_coarsen() -> None:
    # Start on 2D P2 quad mesh, refine cell 0 -> get 4 fine children + 3 coarse cells.
    am = AdaptiveMesh(rectangle_quad(2, 2, degree=2))
    d1 = am.adapt(refine_cells=[0], balance=True)
    sp1 = FunctionSpace(d1.mesh, n_components=2, hierarchy=am)

    # Exact degree-2 vector polynomial u(x, y):
    u_poly = lambda x: jnp.stack(
        [
            0.3 + 0.5 * x[:, 0] - 0.2 * x[:, 1] + 0.4 * (x[:, 0] ** 2) - 0.3 * x[:, 0] * x[:, 1],
            -0.1 + 0.3 * x[:, 0] + 0.6 * x[:, 1] - 0.25 * (x[:, 1] ** 2),
        ],
        axis=-1,
    )
    u1 = u_poly(jnp.asarray(d1.mesh.vertices, dtype=jnp.float64)).reshape(-1)

    # Combined step: coarsen the 4 children of old cell 0 back to parent, h-refine last cell,
    # AND elevate another kept cell from p=2 -> p=3!
    fine_children = np.where(d1.leaf_levels == 1)[0]
    coarse_leaves = np.where(d1.leaf_levels == 0)[0]
    d2 = am.adapt(
        refine_cells=[int(coarse_leaves[-1])],
        coarsen_cells=fine_children,
        p_changes={int(coarse_leaves[0]): 3},
        balance=True,
    )
    assert len(d2.coarsened_children_to_parent) == 1
    assert len(d2.refined_parent_to_children) >= 1
    assert len(d2.p_changed_map) == 1

    sp2 = FunctionSpace(d2.mesh, n_components=2, hierarchy=am)
    cs2 = ConstraintSystem.from_bcs(
        sp2,
        [DirichletBC.on_boundary(d2.mesh, value=lambda x: u_poly(jnp.asarray(x, dtype=jnp.float64)))],
        (),
        hanging_constraints=sp2.hanging_constraints,
    )
    u2_transferred = transfer_solution(u1, sp1, sp2, d2, constraints=cs2)
    u2_exact = u_poly(jnp.asarray(d2.mesh.vertices, dtype=jnp.float64)).reshape(-1)
    np.testing.assert_allclose(np.asarray(u2_transferred), np.asarray(u2_exact), rtol=1e-12, atol=1e-12)


def test_r2_end_to_end_hp_amr_loop_combines_h_and_p_adaptation_and_reduces_error() -> None:
    # Superposition of a localized sharp corner Gaussian near (0.12, 0.12) + smooth sinusoid across [0, 1]^2:
    def u_pt(pt: jax.Array) -> jax.Array:
        return jnp.exp(-75.0 * ((pt[0] - 0.12) ** 2 + (pt[1] - 0.12) ** 2)) + 0.5 * jnp.sin(jnp.pi * pt[0]) * jnp.sin(
            jnp.pi * pt[1]
        )

    hess = jax.hessian(u_pt)
    u_fn = lambda x: jax.vmap(u_pt)(x)[..., None]
    grad_fn = jax.vmap(lambda pt: jax.grad(u_pt)(pt)[None, :])
    rhs_fn = jax.vmap(lambda pt: -jnp.trace(hess(pt)))

    am = AdaptiveMesh(rectangle_quad(4, 4, degree=2))
    h1_errs = []
    u_guess = None
    for step in range(3):
        m = am.mesh
        sp = FunctionSpace(m, n_components=1, hierarchy=am)
        bc = DirichletBC.on_boundary(m, value=lambda x: u_fn(x)[:, 0])
        prob = Problem(sp, HeatDiffusion(conductivity=1.0, dim=2), dirichlet_bcs=[bc], body_force=rhs_fn)
        sol = prob.solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13), u0=u_guess)
        h1_errs.append(float(sol.h1_seminorm_error(grad_fn)))
        if step < 2:
            eta = kelly_error_estimator(sol, problem=prob)
            smooth = estimate_hp_smoothness(sol)
            ref_mask, crs_mask, p_changes = mark_hp_elements(
                eta,
                smooth,
                am.leaf_degrees,
                smooth_threshold=float(jnp.median(smooth)),
                max_degree=4,
                min_degree=1,
                strategy="dorfler",
                refine_fraction=0.55,
                coarsen_fraction=0.0,
                hierarchy=am,
            )
            delta = am.adapt(refine_cells=ref_mask, coarsen_cells=crs_mask, p_changes=p_changes, balance=True)
            sp_next = FunctionSpace(delta.mesh, n_components=1, hierarchy=am)
            cs_next = ConstraintSystem.from_bcs(
                sp_next,
                [DirichletBC.on_boundary(delta.mesh, value=lambda x: u_fn(x)[:, 0])],
                (),
                hanging_constraints=sp_next.hanging_constraints,
            )
            u_guess = transfer_solution(sol.u_flat, sp, sp_next, delta, constraints=cs_next)

    # Both h-refinement (level >= 1) and p-elevation (degree >= 3) must be active, with strong error reduction!
    assert int(am.leaf_levels.max()) >= 1
    assert int(am.leaf_degrees.max()) >= 3
    assert len(set(int(p) for p in am.leaf_degrees)) >= 2
    assert h1_errs[-1] < 0.80 * h1_errs[0] and h1_errs[1] < h1_errs[0] and h1_errs[2] < h1_errs[1]
