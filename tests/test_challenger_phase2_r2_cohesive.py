"""Stage 3 Empirical Challenger permanent regression tests for Phase 2 R2:
Evolving XFEM cracks with cohesive elements across 2D & 3D, single-process &
`femx.distributed` (`InProcessCommGroup` 1-proc vs 2-rank vs 3-rank).
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
import femx.distributed as fxd
import femx.xfem as fx_xfem
from femx.fem.assembly import assemble_residual
from jetsci.distributed import InProcessCommGroup


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _active_cohesive_history_map(
    coh_contrib: fx_xfem.XFEMCohesiveContribution,
    coh_state: tuple[Any, ...],
) -> dict[tuple[int, int], tuple[float, float]]:
    """Map ``(global_cell_id, q_idx) -> (damage, kappa)`` across all active cohesive points."""
    out: dict[tuple[int, int], tuple[float, float]] = {}
    for sc, st in zip(coh_contrib.to_batch_contributions(), coh_state):
        if sc._n_elements == 0 or st is None:
            continue
        vm = np.asarray(sc._valid_mask, dtype=bool)
        dmg = np.asarray(st["damage"], dtype=np.float64)
        kap = np.asarray(st["kappa"], dtype=np.float64)
        gids = sc.global_cell_indices
        for e in range(sc._n_elements):
            for q in np.flatnonzero(vm[e]):
                out[(int(gids[e]), int(q))] = (float(dmg[e, q]), float(kap[e, q]))
    return out


def _clamped_boundary_reaction(
    space: fx_xfem.XFEMSpace,
    physics: fx.PhysicsModel,
    coh_contrib: fx_xfem.XFEMCohesiveContribution,
    u_flat: jax.Array,
    bulk_state: Any,
    coh_state: tuple[Any, ...],
    *,
    x_plane: float = 1.0,
) -> np.ndarray:
    """Compute total internal + cohesive nodal reaction force on boundary ``x == x_plane``."""
    prob_free = fx_xfem.XFEMProblem(space, physics, contributions=[coh_contrib])
    r_tot = np.asarray(
        assemble_residual(
            space,
            physics,
            jnp.asarray(u_flat, dtype=jnp.float64),
            physics.default_params(),
            state=bulk_state,
            contributions=prob_free.contributions,
            contrib_params=prob_free.default_contrib_params(),
            contrib_states=coh_state,
        ),
        dtype=np.float64,
    )
    dim = space.dim
    bnodes = np.flatnonzero(np.isclose(np.asarray(space.mesh.vertices)[:, 0], x_plane))
    return np.array([float(np.sum(r_tot[bnodes * dim + d])) for d in range(dim)], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Load -> Propagate -> Hold / Unload / Compress -> Reload Cycle (2D & 3D)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
def test_challenger_r2_load_propagate_unload_hold_reload_irreversibility_2d_and_3d(
    dim: int,
) -> None:
    """Verify under displacement-controlled Mode-I DCB loading in 2D and 3D:
    1. Sub-threshold displacement causes zero crack advance and zero cohesive damage.
    2. Super-threshold displacement advances the cohesive crack and accumulates partial
       softening damage ``d in (0, 1)``.
    3. Holding, partial unloading, full unloading (``u = 0``), and slight compression
       (``u < 0``, ``delta_n < 0``) all converge with Newton-Raphson, produce ZERO
       further crack advance (``Delta_a == 0``), and preserve strict pointwise cohesive
       irreversibility (``d_unload >= d_prev - 1e-14``, ``kappa_unload >= kappa_prev - 1e-14``).
    4. Reloading past the previous peak cleanly resumes crack propagation with Newton convergence.
    """
    cfg = fx.SolverConfig(
        method="direct",
        line_search=True,
        nonlinear_max_iter=35,
        nonlinear_rtol=1.0e-10,
        nonlinear_atol=1.0e-11,
    )

    if dim == 2:
        mesh = fx.rectangle_quad(6, 4, degree=1)
        phys = fx.LinearElasticity(E=1200.0, nu=0.25, dim=2, formulation="plane_strain")
        law = fx.BilinearCohesiveLaw(
            K_n=2.0e4, K_t=2.0e4, sigma_max=10.0, tau_max=12.0, G_Ic=0.80, G_IIc=1.00, dim=2
        )
        crack0: fx_xfem.EvolvingCrack2D | fx_xfem.EvolvingCrack3D = fx_xfem.EvolvingCrack2D(
            [[-0.02, 0.513], [0.31, 0.513]], is_open_start=True
        )
        prop = fx_xfem.CrackPropagationConfig(
            opening_threshold=5.0e-4,
            extension_length=0.18,
            direction_mode="coplanar",
            max_extensions_per_step=3,
        )
        bcs = [
            fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.0, 0.0]),
            fx.DirichletBC.from_predicate(
                mesh, lambda x: np.isclose(x[:, 0], 0.0) & np.isclose(x[:, 1], 1.0), value=1.0, component=1
            ),
            fx.DirichletBC.from_predicate(
                mesh, lambda x: np.isclose(x[:, 0], 0.0) & np.isclose(x[:, 1], 0.0), value=-1.0, component=1
            ),
        ]
        u_sub, u_prop, u_half, u_comp, u_reload = 4.0e-4, 0.012, 0.005, -0.002, 0.022
        zero_clamp: list[float] = [0.0, 0.0]
    else:
        mesh = fx.box_hex(5, 1, 2, degree=1)
        phys = fx.LinearElasticity(E=1200.0, nu=0.25, dim=3, formulation="3d")
        law = fx.BilinearCohesiveLaw(
            K_n=2.0e4, K_t=2.0e4, sigma_max=10.0, tau_max=12.0, G_Ic=0.85, G_IIc=1.05, dim=3
        )
        crack0 = fx_xfem.EvolvingCrack3D.through_thickness(
            origin=[0.0, 0.0, 0.513],
            normal=[0.0, 0.0, 1.0],
            e1=[1.0, 0.0, 0.0],
            depth=0.26,
            v_bounds=(0.15, 0.85),
            n_stations=3,
        )
        prop = fx_xfem.CrackPropagationConfig(
            opening_threshold=5.0e-4,
            extension_length=0.21,
            front_zone_factor=0.35,
            uniform_front_advance=True,
            max_extensions_per_step=3,
        )
        bcs = [
            fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.0, 0.0, 0.0]),
            fx.DirichletBC.from_predicate(
                mesh, lambda x: np.isclose(x[:, 0], 0.0) & np.isclose(x[:, 2], 1.0), value=1.0, component=2
            ),
            fx.DirichletBC.from_predicate(
                mesh, lambda x: np.isclose(x[:, 0], 0.0) & np.isclose(x[:, 2], 0.0), value=-1.0, component=2
            ),
        ]
        u_sub, u_prop, u_half, u_comp, u_reload = 2.0e-4, 0.0065, 0.0025, -0.001, 0.014
        zero_clamp = [0.0, 0.0, 0.0]

    prob = fx_xfem.EvolvingCohesiveCrackProblem(
        mesh, phys, crack0, law, propagation=prop, dirichlet_bcs=bcs
    )

    def _step_mouth(u_m: float) -> fx_xfem.CrackStepResult:
        return prob.step(1.0, solver=cfg, dirichlet_values=[zero_clamp, float(u_m), -float(u_m)])

    # 1. Sub-threshold: strictly stationary and undamaged
    r_sub = _step_mouth(u_sub)
    assert bool(r_sub.solution.solver_info.converged)
    assert not r_sub.crack_extended and r_sub.n_extensions == 0
    sub_hist = _active_cohesive_history_map(prob.cohesive_contribution, prob.cohesive_state)
    assert max(d for d, _ in sub_hist.values()) <= 1.0e-14

    # 2. Propagate: extends crack and accumulates partial softening damage d in (0, 1)
    r_prop = _step_mouth(u_prop)
    assert bool(r_prop.solution.solver_info.converged)
    assert r_prop.crack_extended and r_prop.n_extensions >= 1
    assert not r_prop.metrics.should_propagate

    prop_hist = _active_cohesive_history_map(prob.cohesive_contribution, prob.cohesive_state)
    d_vals = [d for d, _ in prop_hist.values()]
    assert 0.05 < max(d_vals) < 0.99
    assert sum(d > 1.0e-3 for d in d_vals) >= 4

    front_snap = (
        r_prop.crack.vertices.copy()
        if isinstance(r_prop.crack, fx_xfem.EvolvingCrack2D)
        else r_prop.crack.front_vertices_uv.copy()
    )

    # 3. Hold -> Half-Unload -> Full Unload -> Compression: zero advance & irreversible damage
    prev_hist = prop_hist
    for u_HoldUnload in (u_prop, u_half, 0.0, u_comp):
        r_u = _step_mouth(u_HoldUnload)
        assert bool(r_u.solution.solver_info.converged)
        assert not r_u.crack_extended and r_u.n_extensions == 0
        cur_front = (
            r_u.crack.vertices
            if isinstance(r_u.crack, fx_xfem.EvolvingCrack2D)
            else r_u.crack.front_vertices_uv
        )
        np.testing.assert_array_equal(cur_front, front_snap)

        cur_hist = _active_cohesive_history_map(prob.cohesive_contribution, prob.cohesive_state)
        assert set(cur_hist.keys()) == set(prev_hist.keys())
        for key, (d_prev, k_prev) in prev_hist.items():
            d_cur, k_cur = cur_hist[key]
            assert d_cur >= d_prev - 1.0e-14, f"Spurious damage healing at {key}: {d_prev} -> {d_cur}"
            assert k_cur >= k_prev - 1.0e-14, f"Spurious kappa drop at {key}: {k_prev} -> {k_cur}"
        prev_hist = cur_hist

    # 4. Reload past previous peak: resumes crack propagation cleanly with Newton convergence
    r_rel = _step_mouth(u_reload)
    assert bool(r_rel.solution.solver_info.converged)
    assert r_rel.crack_extended and r_rel.n_extensions >= 1
    if isinstance(r_rel.crack, fx_xfem.EvolvingCrack2D):
        assert float(r_rel.crack.tip[0]) > float(front_snap[-1, 0]) + 0.10
    else:
        assert float(np.min(r_rel.crack.front_vertices_uv[:, 0])) > float(np.max(front_snap[:, 0])) + 0.15


# ---------------------------------------------------------------------------
# 2. Multi-Kink Bisector Geometry, Double-Tip Closure, & Grazed TIP Projection
# ---------------------------------------------------------------------------


def test_challenger_r2_multikink_bisector_interior_closure_and_grazed_tip_virgin_projection() -> None:
    """Verify:
    1. Multi-kink polylines (``len(vertices) == 5``, 3 interior kinks) have zero spurious
       ``phi(x) == 0`` zero-crossings in exterior kink wedges, exact host/JAX parity, and
       converge + kink cleanly inside ``EvolvingCohesiveCrackProblem``.
    2. ``CohesiveHeavisideEnrichment`` on ``EvolvingCrack2D(..., is_open_start=False)``
       closes BOTH interior tips (leaving all nodes with ``psi >= 0`` unenriched), and
       ``transfer_xfem_cohesive_state`` across simultaneous dual-tip ``advance`` retains
       wake damage while initializing newly opened segments ahead of both tips to ``0.0``.
    3. Vertex/edge-grazed ``TIP`` cells with ``0`` active old interface points initialize
       cleanly to virgin zero damage upon subsequent crack advance.
    """
    # --- (1) 5-vertex multi-kink polyline exterior wedge sign & kinking solve ---
    verts_mk = [
        [-0.03, 0.48],
        [0.21, 0.48],
        [0.39, 0.59],
        [0.57, 0.44],
        [0.73, 0.54],
    ]
    crack_mk = fx_xfem.EvolvingCrack2D(verts_mk, is_open_start=True)
    assert crack_mk.is_curved is True

    angs = np.linspace(-math.pi, math.pi, 360, endpoint=False)
    unit_dirs = np.column_stack([np.cos(angs), np.sin(angs)])
    for k_idx in (1, 2, 3):
        vk = crack_mk.vertices[k_idx]
        t_prev = crack_mk.vertices[k_idx] - crack_mk.vertices[k_idx - 1]
        t_prev /= np.linalg.norm(t_prev)
        t_next = crack_mk.vertices[k_idx + 1] - crack_mk.vertices[k_idx]
        t_next /= np.linalg.norm(t_next)
        in_fan = ((unit_dirs @ t_prev) >= 1.0e-3) & ((unit_dirs @ t_next) <= -1.0e-3)
        assert int(np.count_nonzero(in_fan)) >= 20
        pts_fan = vk[None, :] + 0.03 * unit_dirs[in_fan]
        phi_h = crack_mk.evaluate_host(pts_fan)
        phi_j = np.asarray(crack_mk.evaluate(pts_fan), dtype=np.float64)
        np.testing.assert_allclose(phi_h, phi_j, rtol=1e-13, atol=1e-14)
        # Every exterior kink fan must have uniform strict sign and |phi| == radius == 0.03:
        np.testing.assert_allclose(np.abs(phi_h), 0.03, rtol=1e-12, atol=1e-13)
        assert bool(np.all(phi_h < -0.029) or np.all(phi_h > 0.029))

    mesh_mk = fx.rectangle_quad(6, 4, degree=1)
    phys = fx.LinearElasticity(E=1200.0, nu=0.25, dim=2, formulation="plane_strain")
    law = fx.BilinearCohesiveLaw(
        K_n=2.0e4, K_t=2.0e4, sigma_max=10.0, tau_max=12.0, G_Ic=0.80, G_IIc=1.00, dim=2
    )
    bcs_mk = [
        fx.DirichletBC.from_predicate(mesh_mk, lambda x: np.isclose(x[:, 0], 1.0), value=[0.0, 0.0]),
        fx.DirichletBC.from_predicate(
            mesh_mk, lambda x: np.isclose(x[:, 0], 0.0) & np.isclose(x[:, 1], 1.0), value=0.025, component=1
        ),
        fx.DirichletBC.from_predicate(
            mesh_mk, lambda x: np.isclose(x[:, 0], 0.0) & np.isclose(x[:, 1], 0.0), value=-0.025, component=1
        ),
    ]
    prob_mk = fx_xfem.EvolvingCohesiveCrackProblem(
        mesh_mk,
        phys,
        crack_mk,
        law,
        propagation=fx_xfem.CrackPropagationConfig(
            opening_threshold=5.0e-4, extension_length=0.14, direction_mode="max_hoop_stress"
        ),
        dirichlet_bcs=bcs_mk,
    )
    cfg = fx.SolverConfig(method="direct", line_search=True, nonlinear_max_iter=35, nonlinear_rtol=1e-9)
    res_mk = prob_mk.step(1.0, solver=cfg)
    assert bool(res_mk.solution.solver_info.converged) and res_mk.crack_extended
    assert len(res_mk.crack.vertices) >= 5

    # --- (2) Double-tip interior crack closure & dual-tip cohesive state projection ---
    mesh_int = fx.rectangle_quad(8, 4, degree=1)
    c_int0 = fx_xfem.EvolvingCrack2D([[0.32, 0.513], [0.68, 0.513]], is_open_start=False)
    enr_int0 = fx_xfem.CohesiveHeavisideEnrichment(c_int0)
    xsp_int0 = fx_xfem.XFEMSpace(mesh_int, n_components=2, enrichments=[enr_int0], level_set=c_int0)
    assert xsp_int0.n_enr_dofs > 0
    nodal_psi = c_int0.evaluate_front_host(mesh_int.vertices)
    for rec in xsp_int0.enrichment_records:
        assert float(nodal_psi[rec.node_id]) < 0.0
        # Enriched nodes must lie strictly between the two interior tips (0.32, 0.68):
        x_nid = float(mesh_int.vertices[rec.node_id, 0])
        assert 0.32 < x_nid < 0.68

    coh_int0 = fx_xfem.XFEMCohesiveContribution(xsp_int0, law, crack_level_set=c_int0)
    st_int0 = tuple(
        {
            "kappa": jnp.where(sc._valid_mask, 0.025, 0.0),
            "damage": jnp.where(sc._valid_mask, 0.68, 0.0),
        }
        for sc in coh_int0.to_batch_contributions()
    )
    c_int1 = c_int0.advance(0.18, direction=[1.0, 0.0], delta_a_start=0.18, direction_start=[-1.0, 0.0])
    xsp_int1 = fx_xfem.XFEMSpace(
        mesh_int, n_components=2, enrichments=[fx_xfem.CohesiveHeavisideEnrichment(c_int1)], level_set=c_int1
    )
    coh_int1 = coh_int0.rebind_xfem_space(xsp_int1, crack_level_set=c_int1)
    st_int1 = fx_xfem.transfer_xfem_cohesive_state(st_int0, coh_int0, coh_int1)

    saw_left_virgin, saw_center_wake, saw_right_virgin = False, False, False
    for sc1, st1 in zip(coh_int1.to_batch_contributions(), st_int1):
        vm = np.asarray(sc1._valid_mask, dtype=bool)
        xq = np.asarray(sc1._x_if, dtype=np.float64)
        dmg = np.asarray(st1["damage"], dtype=np.float64)
        left_ext = vm & (xq[..., 0] < 0.30)
        mid_wake = vm & (xq[..., 0] > 0.40) & (xq[..., 0] < 0.60)
        right_ext = vm & (xq[..., 0] > 0.70)
        if np.any(left_ext):
            saw_left_virgin = True
            np.testing.assert_allclose(dmg[left_ext], 0.0, atol=1e-14)
        if np.any(mid_wake):
            saw_center_wake = True
            np.testing.assert_allclose(dmg[mid_wake], 0.68, rtol=1e-12, atol=1e-13)
        if np.any(right_ext):
            saw_right_virgin = True
            np.testing.assert_allclose(dmg[right_ext], 0.0, atol=1e-14)
    assert saw_left_virgin and saw_center_wake and saw_right_virgin

    # --- (3) Edge-grazed TIP cell with 0 active old interface points -> virgin 0.0 upon advance ---
    mesh_g = fx.rectangle_quad(5, 4, degree=1)
    c_g0 = fx_xfem.EvolvingCrack2D([[-0.02, 0.513], [0.40, 0.513]], is_open_start=True)
    xsp_g0 = fx_xfem.XFEMSpace(
        mesh_g, n_components=2, enrichments=[fx_xfem.CohesiveHeavisideEnrichment(c_g0)], level_set=c_g0
    )
    coh_g0 = fx_xfem.XFEMCohesiveContribution(xsp_g0, law, crack_level_set=c_g0)
    zero_act_gcells: set[int] = set()
    for sc in coh_g0.to_batch_contributions():
        vm = np.asarray(sc._valid_mask, dtype=bool)
        for e, gc in enumerate(sc.global_cell_indices):
            if int(np.count_nonzero(vm[e])) == 0:
                zero_act_gcells.add(int(gc))
    assert len(zero_act_gcells) >= 1, "Expected at least one edge-grazed TIP cell with 0 active points"

    st_g0 = tuple(
        {
            "kappa": jnp.where(sc._valid_mask, 0.02, 0.0),
            "damage": jnp.where(sc._valid_mask, 0.82, 0.0),
        }
        for sc in coh_g0.to_batch_contributions()
    )
    c_g1 = c_g0.advance(0.25, direction=[1.0, 0.0])
    xsp_g1 = fx_xfem.XFEMSpace(
        mesh_g, n_components=2, enrichments=[fx_xfem.CohesiveHeavisideEnrichment(c_g1)], level_set=c_g1
    )
    coh_g1 = coh_g0.rebind_xfem_space(xsp_g1, crack_level_set=c_g1)
    st_g1 = fx_xfem.transfer_xfem_cohesive_state(st_g0, coh_g0, coh_g1)
    checked_grazed = False
    for sc1, st1 in zip(coh_g1.to_batch_contributions(), st_g1):
        vm = np.asarray(sc1._valid_mask, dtype=bool)
        dmg = np.asarray(st1["damage"], dtype=np.float64)
        for e, gc in enumerate(sc1.global_cell_indices):
            if int(gc) in zero_act_gcells and np.any(vm[e]):
                checked_grazed = True
                np.testing.assert_allclose(dmg[e, vm[e]], 0.0, atol=1e-14)
    assert checked_grazed


def test_challenger_r2_double_tip_interior_crack_orchestrator_propagation_regression() -> None:
    """Regression test for double-tip interior ``EvolvingCrack2D(..., is_open_start=False)``
    in ``EvolvingCohesiveCrackProblem`` and ``DistributedEvolvingCohesiveCrackProblem``:
    - Under asymmetric loading where ONLY ``start_tip`` exceeds ``opening_threshold`` while
      ``tip`` stays strictly below ``opening_threshold``, ``step()`` must extend ``start_tip``
      and keep the sub-threshold ``tip`` strictly stationary.
    - Under symmetric Mode-I tension where both interior tips exceed ``opening_threshold``,
      ``step()`` must extend BOTH interior tips symmetrically.
    """
    mesh = fx.rectangle_quad(8, 4, degree=1)
    phys = fx.LinearElasticity(E=1000.0, nu=0.25, dim=2, formulation="plane_strain")
    law = fx.BilinearCohesiveLaw(
        K_n=2.0e4, K_t=2.0e4, sigma_max=10.0, tau_max=12.0, G_Ic=0.25, G_IIc=0.35, dim=2
    )
    crack_int = fx_xfem.EvolvingCrack2D([[0.28, 0.513], [0.72, 0.513]], is_open_start=False)
    prop = fx_xfem.CrackPropagationConfig(
        opening_threshold=5.0e-4,
        extension_length=0.12,
        direction_mode="coplanar",
        max_extensions_per_step=1,
    )
    cfg = fx.SolverConfig(
        method="direct", line_search=True, nonlinear_max_iter=35, nonlinear_rtol=1e-9, nonlinear_atol=1e-10
    )

    # Case A: Asymmetric left-only opening (left start_tip > delta_crit, right tip < delta_crit)
    bcs_left = [fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.0, 0.0])]
    nbcs_left = [
        fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 1], 1.0) & (x[:, 0] <= 0.45), [0.0, 22.0]),
        fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 1], 0.0) & (x[:, 0] <= 0.45), [0.0, -22.0]),
    ]
    prob_left = fx_xfem.EvolvingCohesiveCrackProblem(
        mesh, phys, crack_int, law, propagation=prop, dirichlet_bcs=bcs_left, neumann_bcs=nbcs_left
    )
    res_left = prob_left.step(1.0, solver=cfg)
    assert bool(res_left.solution.solver_info.converged) and res_left.crack_extended
    assert float(res_left.crack.start_tip[0]) < 0.28 - 0.10, (
        f"Super-threshold start_tip failed to advance: {res_left.crack.start_tip}"
    )
    np.testing.assert_allclose(
        res_left.crack.tip,
        [0.72, 0.513],
        atol=1e-12,
        err_msg=f"Sub-threshold end tip spuriously advanced to {res_left.crack.tip}!",
    )

    # Case B: Symmetric Mode-I tension -> both interior tips must advance symmetrically
    bcs_sym = [
        fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 1], 0.0), value=-0.008, component=1),
        fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 1], 1.0), value=0.008, component=1),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: np.isclose(x[:, 0], 0.5) & np.isclose(x[:, 1], 0.0), value=0.0, component=0
        ),
    ]
    prob_sym = fx_xfem.EvolvingCohesiveCrackProblem(
        mesh, phys, crack_int, law, propagation=prop, dirichlet_bcs=bcs_sym
    )
    res_sym = prob_sym.step(1.0, solver=cfg)
    assert bool(res_sym.solution.solver_info.converged) and res_sym.crack_extended
    assert float(res_sym.crack.start_tip[0]) < 0.28 - 0.10
    assert float(res_sym.crack.tip[0]) > 0.72 + 0.10
    assert math.isclose(
        0.28 - float(res_sym.crack.start_tip[0]),
        float(res_sym.crack.tip[0]) - 0.72,
        rel_tol=1e-5,
        abs_tol=1e-6,
    )

    # Case C: Distributed 2-rank parity on asymmetric double-tip interior crack
    dd = fxd.decompose_mesh(mesh, 2)
    grp = InProcessCommGroup(size=2, cuda_aware=True)
    dcfg = fxd.DistributedSolverConfig(
        backend="jax",
        method="gmres",
        preconditioner="block_jacobi",
        rtol=1.0e-10,
        atol=1.0e-12,
        max_iter=500,
        line_search=True,
        nonlinear_max_iter=35,
        nonlinear_rtol=1.0e-9,
        nonlinear_atol=1.0e-10,
    )
    dist_left = grp.run_spmd(
        lambda comm: fxd.DistributedEvolvingCohesiveCrackProblem(
            dd,
            comm,
            phys,
            crack_int,
            law,
            propagation=prop,
            dirichlet_bcs=bcs_left,
            neumann_bcs=nbcs_left,
            bcs_are_global=True,
            global_mesh=mesh,
        )
        .step(1.0, solver=dcfg)
        .crack.vertices.copy()
    )
    np.testing.assert_array_equal(dist_left[0], dist_left[1])
    np.testing.assert_allclose(dist_left[0], res_left.crack.vertices, rtol=1e-7, atol=1e-8)


# ---------------------------------------------------------------------------
# 3. 3D Penny-Shaped Steep-Normal Crack & Non-Uniform 3D Polyline Front Bowing
# ---------------------------------------------------------------------------


def test_challenger_r2_3d_penny_shaped_steep_normal_and_nonuniform_polyline_bowing() -> None:
    """Verify:
    1. ``EvolvingCrack3D.penny_shaped`` (``front_mode='closed_polygon'``) with steep
       crack normal ``|n_x| > 0.95`` builds finite orthonormal ``SO(3)`` frames, positive
       interface weights ``dsW``, remains stationary below threshold, and expands radially
       outward with 3D cohesive Newton convergence above threshold.
    2. ``EvolvingCrack3D`` (``front_mode='polyline'``) with ``uniform_front_advance=False``
       exhibits genuine 3D mid-thickness front bowing/tunneling under peaked mid-span loading.
    """
    cfg = fx.SolverConfig(
        method="direct", line_search=True, nonlinear_max_iter=35, nonlinear_rtol=1e-9, nonlinear_atol=1e-10
    )
    phys3 = fx.LinearElasticity(E=1000.0, nu=0.25, dim=3, formulation="3d")
    law3 = fx.BilinearCohesiveLaw(
        K_n=2.0e4, K_t=2.0e4, sigma_max=10.0, tau_max=12.0, G_Ic=0.35, G_IIc=0.50, dim=3
    )

    # --- (1) Penny-shaped embedded crack with |n_x| > 0.95 ---
    mesh_p = fx.box_tet(4, 4, 4, degree=1)
    n_steep = np.array([0.975, 0.15, 0.16], dtype=np.float64)
    n_steep /= np.linalg.norm(n_steep)
    assert abs(float(n_steep[0])) > 0.95

    r0 = 0.30
    penny0 = fx_xfem.EvolvingCrack3D.penny_shaped(
        center=[0.51, 0.51, 0.51], normal=n_steep, radius=r0, n_front_vertices=12
    )
    bcs_p = [fx.DirichletBC.from_predicate(mesh_p, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0, 0.0])]
    nbcs_p = [fx.NeumannBC.on_boundary(mesh_p, lambda x: np.isclose(x[:, 0], 1.0), [28.0, 0.0, 0.0])]
    prop_p = fx_xfem.CrackPropagationConfig(
        opening_threshold=5.0e-4,
        extension_length=0.08,
        uniform_front_advance=False,
        max_step_multiplier=1.6,
    )
    prob_p = fx_xfem.EvolvingCohesiveCrackProblem(
        mesh_p, phys3, penny0, law3, propagation=prop_p, dirichlet_bcs=bcs_p, neumann_bcs=nbcs_p
    )

    area0 = 0.0
    for sc in prob_p.cohesive_contribution.to_batch_contributions():
        R = np.asarray(sc._R_loc, dtype=np.float64)
        vm = np.asarray(sc._valid_mask, dtype=bool)
        dsw = np.asarray(sc._dsW, dtype=np.float64)
        assert np.all(np.isfinite(R))
        np.testing.assert_allclose(
            np.einsum("eqij,eqkj->eqik", R, R),
            np.broadcast_to(np.eye(3), R.shape),
            atol=1e-13,
        )
        np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-13)
        assert np.all(dsw[vm] > 0.0)
        np.testing.assert_allclose(dsw[~vm], 0.0, atol=1e-15)
        area0 += float(np.sum(dsw))
    assert area0 > 0.05

    rp_sub = prob_p.step(0.02, solver=cfg)
    assert bool(rp_sub.solution.solver_info.converged) and not rp_sub.crack_extended
    rp_grow = prob_p.step(1.0, solver=cfg)
    assert bool(rp_grow.solution.solver_info.converged) and rp_grow.crack_extended
    radii_new = np.linalg.norm(rp_grow.crack.front_vertices_uv, axis=-1)
    assert float(np.min(radii_new)) > r0 + 0.05
    area1 = sum(
        float(jnp.sum(sc._dsW)) for sc in prob_p.cohesive_contribution.to_batch_contributions()
    )
    assert area1 > area0 + 0.05

    # --- (2) Non-uniform 3D polyline front bowing ---
    mesh_bow = fx.box_tet(3, 4, 2, degree=1)
    crack_bow0 = fx_xfem.EvolvingCrack3D.through_thickness(
        origin=[0.0, 0.0, 0.513],
        normal=[0.0, 0.0, 1.0],
        e1=[1.0, 0.0, 0.0],
        depth=0.38,
        v_bounds=(0.0, 1.0),
        n_stations=5,
    )
    bcs_bow = [
        fx.DirichletBC.from_predicate(mesh_bow, lambda x: np.isclose(x[:, 0], 1.0), value=[0.0, 0.0, 0.0]),
        fx.DirichletBC.from_predicate(
            mesh_bow, lambda x: np.isclose(x[:, 1], 0.0) | np.isclose(x[:, 1], 1.0), value=0.0, component=2
        ),
    ]
    nbcs_bow = [
        fx.NeumannBC.on_boundary(
            mesh_bow,
            lambda x: np.isclose(x[:, 2], 1.0),
            lambda x: jnp.stack(
                [jnp.zeros_like(x[..., 0]), jnp.zeros_like(x[..., 0]), 26.0 * jnp.sin(math.pi * x[..., 1]) ** 2],
                axis=-1,
            ),
        ),
        fx.NeumannBC.on_boundary(
            mesh_bow,
            lambda x: np.isclose(x[:, 2], 0.0),
            lambda x: jnp.stack(
                [jnp.zeros_like(x[..., 0]), jnp.zeros_like(x[..., 0]), -26.0 * jnp.sin(math.pi * x[..., 1]) ** 2],
                axis=-1,
            ),
        ),
    ]
    prop_bow = fx_xfem.CrackPropagationConfig(
        opening_threshold=0.0092,
        extension_length=0.18,
        uniform_front_advance=False,
        max_step_multiplier=2.5,
        front_smoothing=0.05,
        max_extensions_per_step=1,
    )
    prob_bow = fx_xfem.EvolvingCohesiveCrackProblem(
        mesh_bow, phys3, crack_bow0, law3, propagation=prop_bow, dirichlet_bcs=bcs_bow, neumann_bcs=nbcs_bow
    )
    res_bow = prob_bow.step(1.0, solver=cfg)
    assert bool(res_bow.solution.solver_info.converged) and res_bow.crack_extended
    u_bow = res_bow.crack.front_vertices_uv[:, 0]
    assert float(u_bow[2]) > float(u_bow[0]) + 0.05
    assert float(u_bow[2]) > float(u_bow[-1]) + 0.05


# ---------------------------------------------------------------------------
# 4. Distributed CohesiveHeavisideEnrichment Parity & 3-Rank Partition Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["2d_grid_tip_closure", "3d_penny_all_tip"])
def test_challenger_r2_distributed_cohesive_heaviside_tip_closure_and_1elem_crack_regression(
    case: str,
) -> None:
    """Regression test for ``DistributedXFEMSpace`` + ``CohesiveHeavisideEnrichment`` parity
    with single-process ``XFEMSpace`` across:
    1. ``2d_grid_tip_closure``: Crack tip landing on an element grid line (``psi == 0`` at vertex):
       distributed space must enforce Moës-Belytschko front closure ``psi < -snap_tol * h_I``
       (matching 1-proc ``n_enr_dofs`` rather than enriching ``psi == 0`` tip vertices).
    2. ``3d_penny_all_tip``: Embedded 3D ``penny_shaped`` crack (all cut cells have
       ``status == TIP``, zero ``CUT`` cells): distributed space must select ``CUT | TIP``
       candidates with ``psi < -snap_tol * h_I`` rather than returning ``n_enr_dofs_global == 0``.
    """
    grp = InProcessCommGroup(size=2, cuda_aware=True)

    if case == "2d_grid_tip_closure":
        mesh2 = fx.rectangle_quad(5, 4, degree=1)
        crack_grid = fx_xfem.EvolvingCrack2D([[-0.02, 0.513], [0.40, 0.513]], is_open_start=True)
        xsp_grid = fx_xfem.XFEMSpace(
            mesh2,
            n_components=2,
            enrichments=[fx_xfem.CohesiveHeavisideEnrichment(crack_grid)],
            level_set=crack_grid,
        )
        dd2 = fxd.decompose_mesh(mesh2, 2)
        enr_cnts_grid = grp.run_spmd(
            lambda comm: fxd.DistributedXFEMSpace(
                fxd.negotiate_subdomain_mesh(dd2.subdomain(comm.rank), comm),
                comm,
                n_components=2,
                enrichments=[fx_xfem.CohesiveHeavisideEnrichment(crack_grid)],
                level_set=crack_grid,
            ).n_enr_dofs_global
        )
        assert enr_cnts_grid == [xsp_grid.n_enr_dofs, xsp_grid.n_enr_dofs]
    else:
        mesh3 = fx.box_hex(4, 4, 2, degree=1)
        penny = fx_xfem.EvolvingCrack3D.penny_shaped(
            center=[0.5, 0.5, 0.513], normal=[0.0, 0.0, 1.0], radius=0.22, n_front_vertices=12
        )
        xsp_penny = fx_xfem.XFEMSpace(
            mesh3,
            n_components=3,
            enrichments=[fx_xfem.CohesiveHeavisideEnrichment(penny)],
            level_set=penny,
        )
        assert xsp_penny.n_enr_dofs > 0
        dd3 = fxd.decompose_mesh(mesh3, 2)
        enr_cnts_penny = grp.run_spmd(
            lambda comm: fxd.DistributedXFEMSpace(
                fxd.negotiate_subdomain_mesh(dd3.subdomain(comm.rank), comm),
                comm,
                n_components=3,
                enrichments=[fx_xfem.CohesiveHeavisideEnrichment(penny)],
                level_set=penny,
            ).n_enr_dofs_global
        )
        assert enr_cnts_penny == [xsp_penny.n_enr_dofs, xsp_penny.n_enr_dofs]


@pytest.mark.parametrize("dim", [2, 3])
def test_challenger_r2_3rank_distributed_partition_invariance_2d_and_3d(dim: int) -> None:
    """Compare 1-process ``EvolvingCohesiveCrackProblem`` vs 2-rank vs 3-rank
    ``DistributedEvolvingCohesiveCrackProblem`` in 2D and 3D where Rank 1 and Rank 2
    start with 0 cut cells and receive the advancing crack front mid-simulation:
    verifies bit-for-bit front lockstep across ranks, DOF parity, displacement parity,
    and clamped boundary reaction force parity.
    """
    cfg_1p = fx.SolverConfig(
        method="direct",
        line_search=True,
        nonlinear_max_iter=35,
        nonlinear_rtol=1.0e-10,
        nonlinear_atol=1.0e-11,
    )
    dcfg = fxd.DistributedSolverConfig(
        backend="jax",
        method="gmres",
        preconditioner="block_jacobi",
        rtol=1.0e-11,
        atol=1.0e-13,
        max_iter=600,
        line_search=True,
        nonlinear_max_iter=35,
        nonlinear_rtol=1.0e-9,
        nonlinear_atol=1.0e-10,
    )

    if dim == 2:
        mesh = fx.rectangle_quad(6, 3, degree=1)
        phys = fx.LinearElasticity(E=1200.0, nu=0.28, dim=2, formulation="plane_strain")
        law = fx.BilinearCohesiveLaw(
            K_n=2.0e4, K_t=2.0e4, sigma_max=10.0, tau_max=12.0, G_Ic=0.25, G_IIc=0.35, dim=2
        )
        crack0: fx_xfem.EvolvingCrack2D | fx_xfem.EvolvingCrack3D = fx_xfem.EvolvingCrack2D(
            [[-0.02, 0.513], [0.24, 0.513]], is_open_start=True
        )
        prop = fx_xfem.CrackPropagationConfig(
            opening_threshold=5.0e-4, extension_length=0.22, max_extensions_per_step=1
        )
        bcs = [fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.0, 0.0])]
        nbcs = [
            fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 1], 1.0), [0.0, 15.0]),
            fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 1], 0.0), [0.0, -15.0]),
        ]
        scales = [0.02, 1.15, 1.45, 1.75]
        split_3r = (1.0 / 3.0, 2.0 / 3.0)
    else:
        mesh = fx.box_hex(4, 1, 2, degree=1)
        phys = fx.LinearElasticity(E=1000.0, nu=0.25, dim=3, formulation="3d")
        law = fx.BilinearCohesiveLaw(
            K_n=2.0e4, K_t=2.0e4, sigma_max=10.0, tau_max=12.0, G_Ic=0.40, G_IIc=0.55, dim=3
        )
        crack0 = fx_xfem.EvolvingCrack3D.through_thickness(
            origin=[0.0, 0.0, 0.513],
            normal=[0.0, 0.0, 1.0],
            e1=[1.0, 0.0, 0.0],
            depth=0.31,
            v_bounds=(-0.05, 1.05),
            n_stations=3,
        )
        prop = fx_xfem.CrackPropagationConfig(
            opening_threshold=5.0e-4, extension_length=0.25, max_extensions_per_step=1
        )
        bcs = [fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.0, 0.0, 0.0])]
        nbcs = [
            fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 2], 1.0), [0.0, 0.0, 16.5]),
            fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 2], 0.0), [0.0, 0.0, -16.5]),
        ]
        scales = [0.02, 1.18, 1.45]
        split_3r = (0.50, 0.75)

    prob_1p = fx_xfem.EvolvingCohesiveCrackProblem(
        mesh, phys, crack0, law, propagation=prop, dirichlet_bcs=bcs, neumann_bcs=nbcs
    )
    steps_1p = prob_1p.solve_load_steps(scales, solver=cfg_1p)
    assert not steps_1p[0].crack_extended
    assert all(s.crack_extended for s in steps_1p[1:])
    rx_1p = _clamped_boundary_reaction(
        prob_1p.space, prob_1p.physics, prob_1p.cohesive_contribution,
        prob_1p.u_flat, prob_1p.bulk_state, prob_1p.cohesive_state,
    )

    def _front_coords(c_obj: Any) -> np.ndarray:
        return c_obj.tip if isinstance(c_obj, fx_xfem.EvolvingCrack2D) else c_obj.front_vertices_uv

    cx = mesh.cell_centroids()[:, 0]
    for n_ranks in (2, 3):
        if n_ranks == 2:
            c_own = np.where(cx < 0.5, 0, 1).astype(np.int32)
        else:
            c_own = np.where(cx < split_3r[0], 0, np.where(cx < split_3r[1], 1, 2)).astype(np.int32)
        subs = fxd.subdomains_from_cell_partition(mesh, c_own, n_parts=n_ranks)
        dd = fxd.DomainDecomposition(
            subdomains=tuple(subs), cell_owner=c_own, vertex_owner=subs[0].vertex_owner
        )
        grp = InProcessCommGroup(size=n_ranks, cuda_aware=True)

        def _worker(comm: Any, _dd: Any = dd):
            dp = fxd.DistributedEvolvingCohesiveCrackProblem(
                _dd,
                comm,
                phys,
                crack0,
                law,
                propagation=prop,
                dirichlet_bcs=bcs,
                neumann_bcs=nbcs,
                bcs_are_global=True,
                global_mesh=mesh,
            )
            init_cut = len(dp.space.local_space.cut_batches)
            d_steps = dp.solve_load_steps(scales, solver=dcfg)
            fin_cut = len(dp.space.local_space.cut_batches)
            return (
                init_cut,
                fin_cut,
                [_front_coords(s.crack) for s in d_steps],
                [np.asarray(s.solution.gather_u_flat()) for s in d_steps],
                int(dp.space.n_dofs_global),
                int(dp.space.n_enr_dofs_global),
            )

        outs = grp.run_spmd(_worker)
        # Rank(s) ahead of initial crack must start with 0 cut batches and receive the crack later!
        assert outs[-1][0] == 0 and outs[-1][1] >= 1
        if n_ranks == 3:
            assert outs[1][0] == 0 and outs[1][1] >= 1

        for r_i, (ic, fc, fronts_r, u_list_r, nd_glob, nenr_glob) in enumerate(outs):
            del ic, fc
            assert nd_glob == prob_1p.space.n_dofs
            assert nenr_glob == prob_1p.space.n_enr_dofs
            for k in range(len(scales)):
                # Exact bit-for-bit front lockstep across all ranks, matching 1-process:
                np.testing.assert_array_equal(fronts_r[k], outs[0][2][k])
                np.testing.assert_allclose(
                    fronts_r[k], _front_coords(steps_1p[k].crack), rtol=1e-7, atol=1e-8
                )
                np.testing.assert_allclose(
                    u_list_r[k],
                    np.asarray(steps_1p[k].solution.u_flat),
                    rtol=1e-7,
                    atol=1e-8,
                    err_msg=f"dim={dim} n_ranks={n_ranks} rank={r_i} step={k}",
                )

        rx_dist = _clamped_boundary_reaction(
            prob_1p.space,
            prob_1p.physics,
            prob_1p.cohesive_contribution,
            jnp.asarray(outs[0][3][-1], dtype=jnp.float64),
            prob_1p.bulk_state,
            prob_1p.cohesive_state,
        )
        np.testing.assert_allclose(rx_dist, rx_1p, rtol=1e-7, atol=1e-8)
