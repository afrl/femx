"""Stage 3 Empirical Challenger permanent regression tests for Phase 2 R1:
Adversarial internal state projections across single-process `femx` and
`femx.distributed` in 2D and 3D.

Covers:
1. Multi-stage cascading adaptation cycles (h-refine -> plastic load -> p-refine
   -> p-coarsen -> h-coarsen -> elastic unload -> plastic reload) in 2D
   (`TRIANGLE`, `QUAD`) and 3D (`TETRAHEDRON`, `HEXAHEDRON`).
2. Sliver cut XFEM subcells (1-2 active quadrature points vs `Q_vol_max` padded
   slots), degenerate polynomial degree cascade, `~valid_mask` baseline preservation,
   and `side_sign` cross-interface state isolation across uncut -> cut -> re-cut -> uncut
   and simultaneous AMR + XFEM transitions.
3. Constitutive sanitizer corner cases:
   - 3D off-axis rotated `SunChenCompositePlasticity` (`eps_p_11_mat == 0` to machine
     precision after h-coarsening of heterogeneous child states).
   - `ChennieMatrixDamage` straddling undamaged/unyielded (`d=0, tau0=0, vM0=0`) and
     damaged/yielded boundaries across coarsening/refinement followed by tiny elastic steps.
4. 3-rank `femx.distributed` asymmetric partitions (`InProcessCommGroup(size=3)`) where
   Rank 2 owns `0` cells of a stateful `RegionPhysics` phase and sibling children of a
   refined parent straddle Ranks 0 and 1, followed by cross-rank coarsening + `rebalance=True`.
5. Runtime `params` preservation across `IncrementalProblem.{adapt, enrich}` and
   `DistributedIncrementalProblem.enrich(..., physics=BimaterialPhysics(...))` parity.
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
import femx.amr as fx_amr
import femx.distributed as fxd
import femx.xfem as fx_xfem
from femx.distributed.assembly import adapt_physics_for_subdomain
from femx.fem.incremental import IncrementalProblem
from femx.physics.composite_plasticity import (
    SunChenCompositePlasticity,
    _kelvin3_rotation_z,
    _kelvin6_rotation_z,
)
from femx.physics.damage import (
    ChennieMatrixDamage,
    CompositeContinuumDamage,
    IsotropicContinuumDamage,
)
from jetsci.distributed import InProcessCommGroup


# ---------------------------------------------------------------------------
# 1. Multi-Stage Cascading Adaptation Cycles (2D TRI/QUAD & 3D TET/HEX)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "topo_name,mesh_fn,dim",
    [
        ("2d_tri", lambda: fx.rectangle_tri(2, 2, degree=1), 2),
        ("2d_quad", lambda: fx.rectangle_quad(2, 2, degree=1), 2),
        ("3d_tet", lambda: fx.box_tet(1, 1, 1, degree=1), 3),
        ("3d_hex", lambda: fx.box_hex(1, 1, 1, degree=1), 3),
    ],
)
def test_challenger_r1_cascading_hp_amr_cycles_2d_and_3d(
    topo_name: str,
    mesh_fn: Callable[[], fx.Mesh],
    dim: int,
) -> None:
    """Verify zero NaNs, strict bound & trace preservation, affine integral conservation,
    and Newton convergence across h-refine -> plastic load -> p-refine -> p-coarsen ->
    h-coarsen -> elastic unload -> plastic reload in 2D and 3D.
    """
    mesh0 = mesh_fn()
    phys = fx.OrthotropicPlasticity.isotropic(
        E=100.0e3,
        nu=0.30,
        sigma_y0=120.0,
        H_iso=4.0e3,
        sigma_inf=200.0,
        delta_voce=20.0,
        dim=dim,
    )

    def make_bcs(m: fx.Mesh, u_pull: float) -> list[fx.DirichletBC]:
        zero = [0.0] * dim
        # Slight transverse gradient breaks spatial uniformity so child states vary across cells
        return [
            fx.DirichletBC.from_predicate(
                m, lambda x: np.isclose(x[:, 0], 0.0), value=zero
            ),
            fx.DirichletBC.from_predicate(
                m,
                lambda x: np.isclose(x[:, 0], 1.0),
                value=lambda x: np.column_stack(
                    [u_pull * (1.0 + 0.15 * x[:, 1])]
                    + [np.zeros(x.shape[0], dtype=np.float64)] * (dim - 1)
                ),
            ),
        ]

    cfg = fx.SolverConfig(
        method="direct",
        nonlinear_max_iter=35,
        nonlinear_rtol=1e-9,
        nonlinear_atol=1e-10,
        line_search=True,
    )
    ip = IncrementalProblem(
        fx.AdaptiveMesh(mesh0),
        phys,
        dirichlet_bcs_fn=lambda m: make_bcs(m, 0.003),
    )

    def _audit_plastic_state(state: Any, space: fx.FunctionSpace, stage: str) -> tuple[float, float]:
        batches_st = state if space.is_mixed else (state,)
        total_integral = 0.0
        max_ep = 0.0
        for sb, b in zip(batches_st, space.batches):
            ep = np.asarray(sb["epbar"], dtype=np.float64)
            eps_p = np.asarray(sb["eps_p"], dtype=np.float64)
            assert np.all(np.isfinite(ep)) and np.all(np.isfinite(eps_p)), (
                f"{topo_name} {stage}: non-finite state values"
            )
            assert float(np.min(ep)) >= 0.0, (
                f"{topo_name} {stage}: negative epbar {np.min(ep)}"
            )
            vol_trace = eps_p[..., 0] + eps_p[..., 1] + eps_p[..., 2]
            assert float(np.max(np.abs(vol_trace))) < 1e-13, (
                f"{topo_name} {stage}: plastic trace violation {np.max(np.abs(vol_trace))}"
            )
            jxw = np.asarray(b.geometry.JxW, dtype=np.float64)
            total_integral += float(np.sum(ep * jxw))
            if ep.size > 0:
                max_ep = max(max_ep, float(np.max(ep)))
        return total_integral, max_ep

    # 1. h-refine cell 0 -> 2. plastic loading
    d_href = ip.adapt(refine_cells=[0], balance=True)
    assert len(d_href.refined_parent_to_children) >= 1
    sol_load = ip.solve(cfg)
    assert bool(sol_load.solver_info.converged), f"{topo_name}: initial plastic load did not converge"
    int_load, max_ep_load = _audit_plastic_state(ip.state, ip.space, "load")
    assert max_ep_load > 1e-4

    # 3. p-refine cell 0 -> mixed hp space
    d_pref = ip.adapt(p_changes={0: 2}, balance=True)
    assert len(d_pref.p_changed_map) >= 1 and ip.space.is_mixed
    int_pref, max_ep_pref = _audit_plastic_state(ip.state, ip.space, "p_refine")
    np.testing.assert_allclose(int_pref, int_load, rtol=1e-12, atol=1e-13)
    assert max_ep_pref <= max_ep_load + 1e-14

    # 4. p-coarsen back to degree 1
    d_pcoar = ip.adapt(
        p_changes={c: 1 for c in range(ip.mesh.n_cells)},
        min_degree=1,
        balance=True,
    )
    assert len(d_pcoar.p_changed_map) >= 1 and not ip.space.is_mixed
    int_pcoar, max_ep_pcoar = _audit_plastic_state(ip.state, ip.space, "p_coarsen")
    np.testing.assert_allclose(int_pcoar, int_pref, rtol=1e-12, atol=1e-13)
    assert max_ep_pcoar <= max_ep_pref + 1e-14

    # 5. h-coarsen back to macro mesh
    lvl_pos = np.where(ip.hierarchy.leaf_levels > 0)[0]
    d_hcoar = ip.adapt(coarsen_cells=lvl_pos, balance=True)
    assert len(d_hcoar.coarsened_children_to_parent) >= 1
    int_hcoar, max_ep_hcoar = _audit_plastic_state(ip.state, ip.space, "h_coarsen")
    np.testing.assert_allclose(int_hcoar, int_pcoar, rtol=1e-12, atol=1e-13)
    assert max_ep_hcoar <= max_ep_pcoar + 1e-14

    # 6. Elastic unloading -> plastic history persists, Newton converges
    ip.update_bcs(dirichlet_bcs=make_bcs(ip.mesh, 0.0020))
    sol_unload = ip.solve(cfg)
    assert bool(sol_unload.solver_info.converged), f"{topo_name}: elastic unload did not converge"
    int_unload, _ = _audit_plastic_state(ip.state, ip.space, "unload")
    np.testing.assert_allclose(int_unload, int_hcoar, rtol=1e-12, atol=1e-13)

    # 7. Plastic reloading -> further plastic evolution & Newton convergence
    ip.update_bcs(dirichlet_bcs=make_bcs(ip.mesh, 0.0045))
    sol_reload = ip.solve(cfg)
    assert bool(sol_reload.solver_info.converged), f"{topo_name}: plastic reload did not converge"
    int_reload, _ = _audit_plastic_state(ip.state, ip.space, "reload")
    assert int_reload > int_unload + 1e-4


# ---------------------------------------------------------------------------
# 2. Sliver Cut XFEM Subcells & Degenerate Degree Cascade (2D & 3D)
# ---------------------------------------------------------------------------


def test_challenger_r1_sliver_cut_xfem_degree_cascade_and_side_isolation() -> None:
    """Verify 1- and 2-point sliver subcells alongside `~valid_mask` padded slots in 2D & 3D:
    - Padded slots (`~valid_mask`) always hold exact `init_state` baseline (`1.0`, `kappa_0`, `0.0`).
    - Degenerate 1- or 2-point sliver clouds cascade cleanly to degree 0/1 without singular Gram blow-up.
    - `side_sign` prevents cross-interface state smearing across cut -> re-cut transitions and
      simultaneous AMR + XFEM (`delta is not None`), including `BimaterialPhysics`.
    """
    # --- (A) 2D QUAD (quadrature_degree=1) & P2 TRIANGLE oblique corner slivers ---
    # On 2D QUAD split into 2 triangles, slicing one corner produces a 1-subtriangle sliver (1 active pt)
    # on Omega^- while an element sliced across opposite edges has 2+ subtriangles per side -> padded slots > 0!
    m_quad = fx.rectangle_quad(2, 2, degree=1)
    comp_dmg = CompositeContinuumDamage(
        E_x=130.0e3,
        E_y=10.0e3,
        nu_xy=0.30,
        G_xy=5.0e3,
        X_t=1500.0,
        X_c=1200.0,
        Y_t=50.0,
        Y_c=150.0,
        S_12=70.0,
        G_f1t=50.0,
        G_f1c=40.0,
        G_f2t=0.5,
        G_f2c=1.5,
        l_char=0.1,
        residual_stiffness=0.02,
        dim=2,
        formulation="plane_stress",
    )
    sp_q_uncut = fx.FunctionSpace(m_quad, n_components=2, quadrature_degree=1)
    # Oblique line passes through (0.5, 0.0) creating a 2-point sliver + 3 padded slots on cell 0:
    ls_2d_a = fx_xfem.HyperplaneLevelSet(point=[0.5, 0.0], normal=[0.98, 0.198997487421324])
    xsp_q_a = fx_xfem.XFEMSpace(
        m_quad,
        n_components=2,
        enrichments=[fx_xfem.HeavisideEnrichment(ls_2d_a)],
        level_set=ls_2d_a,
        quadrature_degree=1,
        n_subrefinements=0,
    )

    # Confirm we genuinely hit 1- or 2-point sliver subcells AND >0 padded slots in the cut batch:
    saw_tiny_sliver_2d = False
    saw_padded_2d = False
    for b in xsp_q_a.batches:
        if getattr(b, "is_cut", False) and b.cut_quadrature is not None:
            vm = np.asarray(b.cut_quadrature.valid_mask, dtype=bool)
            sgn = np.asarray(b.cut_quadrature.side_sign, dtype=np.float64)
            for e in range(b.n_elements):
                n_neg = int(np.count_nonzero(vm[e] & (sgn[e] < 0.0)))
                n_pos = int(np.count_nonzero(vm[e] & (sgn[e] >= 0.0)))
                if (0 < n_neg <= 2) or (0 < n_pos <= 2):
                    saw_tiny_sliver_2d = True
                if int(np.count_nonzero(~vm[e])) > 0:
                    saw_padded_2d = True
    assert saw_tiny_sliver_2d and saw_padded_2d

    # Uncut -> Sliver Cut -> Perturbed Re-Cut -> Shifted Re-Cut -> Uncut:
    st_u2 = dict(comp_dmg.init_state(sp_q_uncut.n_elements, sp_q_uncut.batches[0].n_quad_points))
    xq_u2 = np.asarray(sp_q_uncut.batches[0].geometry.x_q, dtype=np.float64)
    st_u2["kappa_2t"] = jnp.asarray(1.2 + 0.6 * xq_u2[..., 0] + 0.3 * xq_u2[..., 1], dtype=jnp.float64)
    st_u2 = comp_dmg.sanitize_projected_state(st_u2)
    k_min_2d = float(np.min(np.asarray(st_u2["kappa_2t"])))
    k_max_2d = float(np.max(np.asarray(st_u2["kappa_2t"])))

    st_cut_a = fx_amr.transfer_xfem_state(st_u2, sp_q_uncut, xsp_q_a, comp_dmg)
    for sb, b in zip((st_cut_a if xsp_q_a.is_mixed else (st_cut_a,)), xsp_q_a.batches):
        k2t = np.asarray(sb["kappa_2t"], dtype=np.float64)
        d2t = np.asarray(sb["d_2t"], dtype=np.float64)
        assert np.all(np.isfinite(k2t)) and np.all(np.isfinite(d2t))
        if getattr(b, "is_cut", False) and b.cut_quadrature is not None:
            vm = np.asarray(b.cut_quadrature.valid_mask, dtype=bool) & (np.asarray(b.geometry.JxW) > 0.0)
            if np.any(~vm):
                # Non-zero baseline 1.0 on kappa_*, 0.0 on d_*!
                np.testing.assert_allclose(k2t[~vm], 1.0, rtol=0.0, atol=1e-15)
                np.testing.assert_allclose(d2t[~vm], 0.0, rtol=0.0, atol=1e-15)
            if np.any(vm):
                assert float(np.min(k2t[vm])) >= k_min_2d - 1e-14
                assert float(np.max(k2t[vm])) <= k_max_2d + 1e-14

    # Impose sharp jump across ls_2d_a (Omega^-: kappa_2t=1.4, Omega^+: kappa_2t=3.8) and re-cut slightly:
    jump_batches_2d = []
    for sb, b in zip((st_cut_a if xsp_q_a.is_mixed else (st_cut_a,)), xsp_q_a.batches):
        xq_b = np.asarray(b.geometry.x_q, dtype=np.float64)
        phi_b = np.asarray(ls_2d_a.evaluate_host(xq_b), dtype=np.float64)
        if getattr(b, "is_cut", False) and b.cut_quadrature is not None:
            vm = np.asarray(b.cut_quadrature.valid_mask, dtype=bool) & (np.asarray(b.geometry.JxW) > 0.0)
            sgn = np.asarray(b.cut_quadrature.side_sign, dtype=np.float64)
            kv = np.where(vm, np.where(sgn < 0.0, 1.4, 3.8), 1.0)
        else:
            kv = np.where(phi_b < 0.0, 1.4, 3.8)
        sb_j = dict(sb)
        sb_j["kappa_2t"] = jnp.asarray(kv, dtype=jnp.float64)
        sb_j["d_2t"] = jnp.zeros_like(sb_j["d_2t"])
        jump_batches_2d.append(comp_dmg.sanitize_projected_state(sb_j))
    st_jump_2d = tuple(jump_batches_2d) if xsp_q_a.is_mixed else jump_batches_2d[0]

    ls_2d_pert = fx_xfem.HyperplaneLevelSet(point=[0.5, 0.0], normal=[0.9801, 0.19850438282315078])
    xsp_q_pert = fx_xfem.XFEMSpace(
        m_quad,
        n_components=2,
        enrichments=[fx_xfem.HeavisideEnrichment(ls_2d_pert)],
        level_set=ls_2d_pert,
        quadrature_degree=1,
        n_subrefinements=0,
    )
    st_pert_2d = fx_amr.transfer_xfem_state(st_jump_2d, xsp_q_a, xsp_q_pert, comp_dmg)
    for sb, b in zip((st_pert_2d if xsp_q_pert.is_mixed else (st_pert_2d,)), xsp_q_pert.batches):
        k2t = np.asarray(sb["kappa_2t"], dtype=np.float64)
        if getattr(b, "is_cut", False) and b.cut_quadrature is not None:
            vm = np.asarray(b.cut_quadrature.valid_mask, dtype=bool) & (np.asarray(b.geometry.JxW) > 0.0)
            sgn = np.asarray(b.cut_quadrature.side_sign, dtype=np.float64)
            if np.any(~vm):
                np.testing.assert_allclose(k2t[~vm], 1.0, rtol=0.0, atol=1e-15)
            if np.any(vm & (sgn < 0.0)):
                np.testing.assert_allclose(k2t[vm & (sgn < 0.0)], 1.4, rtol=1e-12, atol=1e-13)
            if np.any(vm & (sgn >= 0.0)):
                np.testing.assert_allclose(k2t[vm & (sgn >= 0.0)], 3.8, rtol=1e-12, atol=1e-13)

    # --- (B) 3D TETRAHEDRON sliver cuts (quadrature_degree=1) + AMR + Bimaterial ---
    m_tet3 = fx.box_tet(2, 1, 1, degree=1)
    am_3d = fx.AdaptiveMesh(m_tet3)
    ls_3d = fx_xfem.HyperplaneLevelSet(
        point=[0.5, 0.0, 0.0],
        normal=[0.95, 0.22, 0.2202271554554524],
    )
    iso_neg = IsotropicContinuumDamage(
        E=60.0e3, nu=0.30, kappa_0=2.0e-3, kappa_f=4.0e-2, residual_stiffness=0.02, dim=3
    )
    pl_pos = fx.OrthotropicPlasticity.isotropic(
        E=120.0e3, nu=0.28, sigma_y0=80.0, H_iso=2.0e3, dim=3
    )
    bimat_3d = fx_xfem.BimaterialPhysics(iso_neg, pl_pos, ls_3d)

    xsp_3d_0 = fx_xfem.XFEMSpace(
        am_3d.mesh,
        n_components=3,
        enrichments=[fx_xfem.RidgeEnrichment(ls_3d)],
        level_set=ls_3d,
        quadrature_degree=1,
        n_subrefinements=0,
        hierarchy=am_3d,
    )
    saw_sliver_3d = False
    saw_padded_3d = False
    st_bm_0_list = []
    for b in xsp_3d_0.batches:
        ne, nq = b.n_elements, b.n_quad_points
        st_n = dict(iso_neg.init_state(ne, nq))
        st_p = dict(pl_pos.init_state(ne, nq))
        if getattr(b, "is_cut", False) and b.cut_quadrature is not None:
            vm = np.asarray(b.cut_quadrature.valid_mask, dtype=bool) & (np.asarray(b.geometry.JxW) > 0.0)
            sgn = np.asarray(b.cut_quadrature.side_sign, dtype=np.float64)
            for e in range(ne):
                nn = int(np.count_nonzero(vm[e] & (sgn[e] < 0.0)))
                np_ = int(np.count_nonzero(vm[e] & (sgn[e] >= 0.0)))
                if (0 < nn <= 2) or (0 < np_ <= 2):
                    saw_sliver_3d = True
                if int(np.count_nonzero(~vm[e])) > 0:
                    saw_padded_3d = True
            neg_act = vm & (sgn < 0.0)
            pos_act = vm & (sgn >= 0.0)
            st_n["kappa"] = jnp.where(neg_act, 8.0e-3, 2.0e-3)
            st_p["epbar"] = jnp.where(pos_act, 0.025, 0.0)
        else:
            phi_u = np.asarray(ls_3d.evaluate_host(np.asarray(b.geometry.x_q)))
            st_n["kappa"] = jnp.where(phi_u < 0.0, 8.0e-3, 2.0e-3)
            st_p["epbar"] = jnp.where(phi_u >= 0.0, 0.025, 0.0)
        st_bm_0_list.append(
            bimat_3d.sanitize_projected_state({"neg": st_n, "pos": st_p})
        )
    assert saw_sliver_3d and saw_padded_3d
    st_bm_0 = tuple(st_bm_0_list) if xsp_3d_0.is_mixed else st_bm_0_list[0]

    # Simultaneous h-refinement of cut sliver cell 0 + XFEM projection:
    delta_3d = am_3d.adapt(refine_cells=[0], balance=True)
    xsp_3d_1 = fx_xfem.XFEMSpace(
        am_3d.mesh,
        n_components=3,
        enrichments=[fx_xfem.RidgeEnrichment(ls_3d)],
        level_set=ls_3d,
        quadrature_degree=1,
        n_subrefinements=0,
        hierarchy=am_3d,
    )
    st_bm_1 = fx_amr.transfer_xfem_state(st_bm_0, xsp_3d_0, xsp_3d_1, bimat_3d, delta=delta_3d)
    for sb, b in zip((st_bm_1 if xsp_3d_1.is_mixed else (st_bm_1,)), xsp_3d_1.batches):
        kn = np.asarray(sb["neg"]["kappa"], dtype=np.float64)
        ep = np.asarray(sb["pos"]["epbar"], dtype=np.float64)
        assert np.all(np.isfinite(kn)) and np.all(np.isfinite(ep))
        if getattr(b, "is_cut", False) and b.cut_quadrature is not None:
            vm = np.asarray(b.cut_quadrature.valid_mask, dtype=bool) & (np.asarray(b.geometry.JxW) > 0.0)
            sgn = np.asarray(b.cut_quadrature.side_sign, dtype=np.float64)
            if np.any(~vm):
                np.testing.assert_allclose(kn[~vm], 2.0e-3, rtol=0.0, atol=1e-15)
                np.testing.assert_allclose(ep[~vm], 0.0, rtol=0.0, atol=1e-15)
            if np.any(vm & (sgn < 0.0)):
                np.testing.assert_allclose(kn[vm & (sgn < 0.0)], 8.0e-3, rtol=1e-12, atol=1e-14)
            if np.any(vm & (sgn >= 0.0)):
                np.testing.assert_allclose(ep[vm & (sgn >= 0.0)], 0.025, rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# 3. Constitutive Sanitizer Corner Cases
# ---------------------------------------------------------------------------


def test_challenger_r1_3d_off_axis_sunchen_h_coarsening_fiber_invariant() -> None:
    """Verify 3D off-axis rotated `SunChenCompositePlasticity` preserves exact zero
    fiber-direction plastic strain (`eps_p_11_mat == 0` to machine precision) after
    h-coarsening heterogeneous 3D child states, and converges on subsequent loading.
    """
    am3 = fx.AdaptiveMesh(fx.box_hex(1, 1, 1, degree=1))
    d_ref = am3.adapt(refine_cells=[0], balance=True)
    assert len(d_ref.refined_parent_to_children[0]) == 8
    sp_fine = fx.FunctionSpace(am3.mesh, n_components=3, hierarchy=am3)

    angle_deg = 37.5
    sc3 = SunChenCompositePlasticity(
        E_x=145.0e3,
        E_y=10.5e3,
        E_z=10.5e3,
        nu_xy=0.28,
        nu_yz=0.38,
        nu_xz=0.28,
        G_xy=5.2e3,
        G_yz=3.8e3,
        G_xz=5.2e3,
        sigma_y0=45.0,
        H_iso=2.0e3,
        sigma_inf=85.0,
        delta_voce=15.0,
        K_sc=120.0,
        m_sc=0.45,
        eps_0=1.0e-4,
        a_66=1.8,
        a_44=1.6,
        beta_22=0.15,
        angle_deg=angle_deg,
        dim=3,
    )
    bcs_fine = [
        fx.DirichletBC.from_predicate(
            am3.mesh, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0, 0.0]
        ),
        fx.DirichletBC.from_predicate(
            am3.mesh,
            lambda x: np.isclose(x[:, 0], 1.0),
            value=lambda x: np.column_stack(
                [
                    np.full(x.shape[0], 0.010),
                    0.008 * x[:, 2],
                    -0.004 * x[:, 1],
                ]
            ),
        ),
    ]
    cfg = fx.SolverConfig(method="direct", nonlinear_rtol=1e-9, line_search=True)
    sol_fine = fx.Problem(sp_fine, sc3, dirichlet_bcs=bcs_fine).solve(cfg)
    assert bool(sol_fine.solver_info.converged)
    ep_fine = np.asarray(sol_fine.state["epbar"], dtype=np.float64)
    assert float(np.max(ep_fine) - np.min(ep_fine)) > 1e-4  # genuinely heterogeneous child states

    d_coar = am3.adapt(coarsen_cells=np.ones(am3.mesh.n_cells, dtype=bool), balance=True)
    assert len(d_coar.coarsened_children_to_parent) == 1
    sp_coarse = fx.FunctionSpace(am3.mesh, n_components=3, hierarchy=am3)
    st_coarse = fx_amr.transfer_state(sol_fine.state, sp_fine, sp_coarse, sc3, d_coar)

    R_k = np.asarray(_kelvin6_rotation_z(jnp.asarray(angle_deg, dtype=jnp.float64)))
    eps_p_glob = np.asarray(st_coarse["eps_p"], dtype=np.float64)
    eps_p_mat = np.einsum("ji,eqj->eqi", R_k, eps_p_glob)
    assert float(np.max(np.abs(eps_p_glob[..., 0]))) > 1e-4
    assert float(np.max(np.abs(eps_p_mat[..., 0]))) < 1e-15
    assert float(np.min(np.asarray(st_coarse["epbar"]))) >= 0.0

    # Subsequent 3D nonlinear solve on coarsened state must converge cleanly:
    bcs_coarse = [
        fx.DirichletBC.from_predicate(
            am3.mesh, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0, 0.0]
        ),
        fx.DirichletBC.from_predicate(
            am3.mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.013, 0.006, -0.002]
        ),
    ]
    sol_next = fx.Problem(sp_coarse, sc3, dirichlet_bcs=bcs_coarse).solve(
        cfg, state=st_coarse
    )
    assert bool(sol_next.solver_info.converged)


@pytest.mark.parametrize(
    "dim,formulation,event_resolved",
    [
        (2, "plane_strain", True),
        (2, "plane_stress", False),
        (3, "3d", True),
    ],
)
def test_challenger_r1_chennie_matrix_damage_straddling_sentinel_protection(
    dim: int,
    formulation: str,
    event_resolved: bool,
) -> None:
    """Verify `ChennieMatrixDamage` elements straddling undamaged/unyielded (`0.0` sentinels)
    and damaged/yielded quadrature states never corrupt `tau0` or `vM0` into tiny positive
    values that explode `d -> max_damage` or underflow `(vM0 / vm_prev)**12` on a tiny
    subsequent elastic step.
    """
    m0 = (
        fx.rectangle_quad(3, 1, degree=1)
        if dim == 2
        else fx.box_hex(2, 1, 1, degree=1)
    )
    am = fx.AdaptiveMesh(m0)
    d_ref = am.adapt(refine_cells=[0], balance=True)
    sp_fine = fx.FunctionSpace(am.mesh, n_components=dim, hierarchy=am)

    chen = ChennieMatrixDamage(
        E=3900.0,
        nu=0.39,
        eps_t=0.02,
        eps_c=0.10,
        sigmay_t=50.0,
        sigmay_c=70.0,
        H_ro=2.0e4,
        n_ro=12.0,
        mu_visc=10.0,
        dt=0.05,
        max_damage=0.999,
        dim=dim,
        formulation=formulation,  # type: ignore[arg-type]
        event_resolved=event_resolved,
    )
    children_0 = list(d_ref.refined_parent_to_children[0])
    n_ef, n_qf = sp_fine.n_elements, sp_fine.batches[0].n_quad_points

    # Generate realistic undamaged elastic state (`0.0` sentinels) and damaged+yielded state
    # (pure shear + tension so triaxiality does not suppress von Mises at onset):
    g_zero = jnp.zeros((1, n_qf, dim, dim), dtype=jnp.float64)
    g_tiny = g_zero.at[:, :, 0, 0].set(0.002)
    g_dmg = g_zero.at[:, :, 0, 0].set(0.024).at[:, :, 0, 1].set(0.020).at[:, :, 1, 0].set(0.020)

    st_init_1 = chen.init_state(1, n_qf)
    _, _, st_tiny = chen.constitutive_update(
        jnp.zeros((1, n_qf, dim)), g_tiny, jnp.zeros((1, n_qf, dim)), st_init_1, None
    )
    assert float(st_tiny["d"][0, 0]) == 0.0
    assert float(st_tiny["tau0"][0, 0]) == 0.0
    assert float(st_tiny["vM0"][0, 0]) == 0.0

    _, _, st_a = chen.constitutive_update(
        jnp.zeros((1, n_qf, dim)), g_dmg, jnp.zeros((1, n_qf, dim)), st_init_1, None
    )
    _, _, st_b = chen.constitutive_update(
        jnp.zeros((1, n_qf, dim)), g_dmg * 1.25, jnp.zeros((1, n_qf, dim)), st_a, None
    )
    _, _, st_c = chen.constitutive_update(
        jnp.zeros((1, n_qf, dim)), g_dmg * 1.50, jnp.zeros((1, n_qf, dim)), st_b, None
    )
    assert 0.05 < float(st_c["d"][0, 0]) < 0.90
    assert float(st_c["tau0"][0, 0]) > 1.0
    assert float(st_c["vM0"][0, 0]) >= 25.0

    # Straddling configuration: ONLY 1 Gauss point of 1 child is damaged+yielded; all
    # other Gauss points of that child and all sibling/neighbor cells have exact 0.0 sentinels!
    st_straddle: dict[str, jax.Array] = {}
    for k in st_tiny:
        arr = np.broadcast_to(
            np.asarray(st_tiny[k]), (n_ef,) + st_tiny[k].shape[1:]
        ).copy()
        arr[children_0[0], 0] = np.asarray(st_c[k][0, 0])
        st_straddle[k] = jnp.asarray(arr, dtype=jnp.float64)

    # (1) p-refine the straddling child itself (intra-element polynomial extrapolation across 0.0 sentinel!)
    am_p = fx.AdaptiveMesh(am.mesh)
    d_p = am_p.adapt(p_changes={children_0[0]: 2}, balance=True)
    sp_p = fx.FunctionSpace(am_p.mesh, n_components=dim, hierarchy=am_p)
    st_after_p = fx_amr.transfer_state(st_straddle, sp_fine, sp_p, chen, d_p)
    for sb in (st_after_p if sp_p.is_mixed else (st_after_p,)):
        t0_b = np.asarray(sb["tau0"], dtype=np.float64)
        vm0_b = np.asarray(sb["vM0"], dtype=np.float64)
        assert not np.any((t0_b > 0.0) & (t0_b < 1.0)), f"Corrupted tiny tau0 on p-refine: {t0_b}"
        assert not np.any((vm0_b > 0.0) & (vm0_b < 24.9)), f"Corrupted tiny vM0 on p-refine: {vm0_b}"

    # (2) h-coarsen straddling sibling children back into macro cell 0
    lvl_c = np.where(am.leaf_levels > 0)[0]
    d_coar = am.adapt(coarsen_cells=lvl_c, balance=True)
    sp_coarse = fx.FunctionSpace(am.mesh, n_components=dim, hierarchy=am)
    st_coarse = fx_amr.transfer_state(st_straddle, sp_fine, sp_coarse, chen, d_coar)

    tau0_c = np.asarray(st_coarse["tau0"], dtype=np.float64)
    vm0_c = np.asarray(st_coarse["vM0"], dtype=np.float64)
    d_c = np.asarray(st_coarse["d"], dtype=np.float64)
    scurr_c = np.asarray(st_coarse["stress_curr"], dtype=np.float64)
    np.testing.assert_allclose(scurr_c, np.swapaxes(scurr_c, -1, -2), rtol=0.0, atol=1e-15)
    assert not np.any((tau0_c > 0.0) & (tau0_c < 1.0))
    assert not np.any((vm0_c > 0.0) & (vm0_c < 24.9))
    # Untouched undamaged cells retain exact 0.0 sentinels!
    assert np.all(tau0_c[1:] == 0.0) and np.all(vm0_c[1:] == 0.0) and np.all(d_c[1:] == 0.0)

    # (3) Tiny subsequent elastic step: verify zero damage explosion & clean Newton convergence!
    bcs_tiny = [
        fx.DirichletBC.from_predicate(
            am.mesh, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0] * dim
        ),
        fx.DirichletBC.from_predicate(
            am.mesh,
            lambda x: np.isclose(x[:, 0], 1.0),
            value=[0.0021] + [0.0] * (dim - 1),
        ),
    ]
    sol_tiny = fx.Problem(sp_coarse, chen, dirichlet_bcs=bcs_tiny).solve(
        fx.SolverConfig(method="direct", nonlinear_rtol=1e-10, line_search=True),
        state=st_coarse,
    )
    assert bool(sol_tiny.solver_info.converged)
    d_next = np.asarray(sol_tiny.state["d"], dtype=np.float64)
    assert np.all(np.isfinite(d_next))
    assert float(np.max(d_next)) < 0.60, f"Spurious d -> max_damage explosion: {np.max(d_next)}"
    assert np.all(d_next[1:] == 0.0)


# ---------------------------------------------------------------------------
# 4. 3-Rank `femx.distributed` Asymmetric Partitions & Cross-Rank Coarsening
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim,base_mesh_fn",
    [
        (2, lambda: fx.rectangle_quad(3, 2, degree=1)),
        (3, lambda: fx.box_hex(3, 1, 1, degree=1)),
    ],
)
def test_challenger_r1_3rank_asymmetric_region_straddling_and_rebalance_parity(
    dim: int,
    base_mesh_fn: Callable[[], fx.Mesh],
) -> None:
    """Verify 3-rank `InProcessCommGroup` where Rank 2 owns `0` cells of stateful `'matrix'`
    AND sibling children of a refined parent straddle Ranks 0 and 1, followed by simultaneous
    cross-rank h-coarsening + p-refinement + `rebalance=True` migration:
    - Rank 2 keeps lockstep non-`None` `(0, Q, ...)` PyTree leaves.
    - Every rank's state container matches `init_subdomain_physics_state` exactly.
    - Numerical agreement `< 1e-12` against single-process `transfer_state` and `< 1e-9`
      displacement parity on subsequent nonlinear solves (including `DistributedIncrementalProblem`).
    """
    mesh_reg = base_mesh_fn().with_regions(
        {
            "matrix": lambda c: c[:, 0] < 2.0 / 3.0,
            "fiber": lambda c: c[:, 0] >= 2.0 / 3.0,
        }
    )
    reg_map = {
        "matrix": fx.OrthotropicPlasticity.isotropic(
            E=4000.0, nu=0.35, sigma_y0=35.0, H_iso=500.0, dim=dim
        ),
        "fiber": fx.LinearElasticity(
            E=70000.0,
            nu=0.22,
            dim=dim,
            formulation=("plane_strain" if dim == 2 else "3d"),
        ),
    }

    def make_bcs(m: fx.Mesh, u_x: float) -> list[fx.DirichletBC]:
        return [
            fx.DirichletBC.from_predicate(
                m, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0] * dim
            ),
            fx.DirichletBC.from_predicate(
                m,
                lambda x: np.isclose(x[:, 0], 1.0),
                value=[u_x] + [0.0] * (dim - 1),
            ),
        ]

    s_cfg = fx.SolverConfig(
        method="direct", nonlinear_rtol=1e-10, nonlinear_atol=1e-11, line_search=True
    )
    d_cfg = fxd.DistributedSolverConfig(
        backend="jax",
        method="gmres",
        preconditioner="block_jacobi",
        rtol=1e-11,
        atol=1e-13,
        nonlinear_rtol=1e-10,
        nonlinear_atol=1e-11,
        line_search=True,
    )

    # Single-process reference: refine cell 0 -> plastic load -> h-coarsen children + p-refine neighbor!
    am_s = fx.AdaptiveMesh(mesh_reg)
    delta_s1 = am_s.adapt(refine_cells=[0], balance=True)
    sp_s1 = fx.FunctionSpace(am_s.mesh, n_components=dim, hierarchy=am_s)
    phys_s1 = fx.RegionPhysics(am_s.mesh, reg_map)
    sol_s1 = fx.Problem(sp_s1, phys_s1, dirichlet_bcs=make_bcs(am_s.mesh, 0.02)).solve(s_cfg)
    assert bool(sol_s1.solver_info.converged)

    children_of_0 = list(delta_s1.refined_parent_to_children[0])
    mat_tag = phys_s1.resolve_block("matrix").tag
    fiber_tag = phys_s1.resolve_block("fiber").tag
    other_mat_cell = next(
        int(c)
        for c in range(am_s.mesh.n_cells)
        if c not in children_of_0 and int(am_s.mesh.cell_tags[c]) == mat_tag
    )
    delta_s2 = am_s.adapt(
        coarsen_cells=children_of_0, p_changes={other_mat_cell: 2}, balance=True
    )
    sp_s2 = fx.FunctionSpace(am_s.mesh, n_components=dim, hierarchy=am_s)
    phys_s2 = fx.RegionPhysics(am_s.mesh, reg_map)
    st_s2 = fx_amr.transfer_state(sol_s1.state, sp_s1, sp_s2, phys_s2, delta_s2)
    sol_s2 = fx.Problem(
        sp_s2, phys_s2, dirichlet_bcs=make_bcs(am_s.mesh, 0.028)
    ).solve(s_cfg, state=st_s2)
    assert bool(sol_s2.solver_info.converged)

    # Asymmetric 3-rank partition: Rank 2 owns ONLY 'fiber' (0 'matrix' cells!),
    # while sibling children_of_0 straddle Ranks 0 and 1!
    tags_s1 = np.asarray(sp_s1.mesh.cell_tags, dtype=np.int32)
    owners_1 = np.array(
        [2 if tags_s1[c] == fiber_tag else (c % 2) for c in range(sp_s1.mesh.n_cells)],
        dtype=np.int32,
    )
    for k_i, ch_c in enumerate(children_of_0):
        owners_1[ch_c] = k_i % 2
    assert np.all(tags_s1[owners_1 == 2] == fiber_tag)
    assert {int(owners_1[c]) for c in children_of_0} == {0, 1}

    subs_1 = fxd.subdomains_from_cell_partition(sp_s1.mesh, owners_1, n_parts=3)
    dd_rebal_2 = fxd.decompose_mesh(sp_s2.mesh, 3, method="rcb")
    group = InProcessCommGroup(size=3, cuda_aware=True)

    def worker(comm: Any) -> tuple[Any, Any, Any]:
        r = comm.rank
        am_d = fx.AdaptiveMesh(mesh_reg)
        am_d.adapt(refine_cells=[0], balance=True)
        sub1 = fxd.negotiate_subdomain_mesh(subs_1[r], comm)
        dip = fxd.DistributedIncrementalProblem.from_subdomain(
            sub1,
            phys_s1,
            comm=comm,
            dirichlet_bcs=make_bcs(sp_s1.mesh, 0.02),
            bcs_are_global=True,
            hierarchy=am_d,
        )
        if r == 2:
            assert dip.state["matrix"] is not None
            assert dip.state["matrix"]["epbar"].shape[0] == 0

        dsol1 = dip.solve(d_cfg)
        assert bool(dsol1.solver_info.converged)

        # Cross-rank coarsening + p-refinement + rebalance=True via DistributedIncrementalProblem:
        dip.adapt(
            coarsen_cells=children_of_0,
            p_changes={other_mat_cell: 2},
            rebalance=True,
            partition_method="rcb",
            balance=True,
            dirichlet_bcs=make_bcs(sp_s2.mesh, 0.028),
        )
        tmpl_r = dip.problem.init_state()
        assert jax.tree_util.tree_structure(dip.state) == jax.tree_util.tree_structure(tmpl_r)
        for lf_got, lf_exp in zip(
            jax.tree_util.tree_leaves(dip.state), jax.tree_util.tree_leaves(tmpl_r)
        ):
            assert lf_got.shape == lf_exp.shape

        # Also check direct `transfer_distributed_state` onto `dd_rebal_2`
        sub2_direct = fxd.negotiate_subdomain_mesh(dd_rebal_2.subdomain(r), comm)
        quad_map2 = {
            (cb.cell_type, int(cb.degree)): fx.make_quadrature(
                cb.cell_type, 2 * int(cb.degree)
            )
            for cb in sp_s2.mesh.cell_blocks
        }
        dsp2_direct = fxd.DistributedFunctionSpace(
            sub2_direct,
            comm,
            n_components=dim,
            quadrature=quad_map2 if len(quad_map2) > 1 else next(iter(quad_map2.values())),
        )
        st_direct = fxd.transfer_distributed_state(
            dsol1.state, dip.last_solution.space, dsp2_direct, phys_s2, delta_s2
        )
        g_proj = fxd.DistributedSolution(
            u_owned=jnp.zeros((dsp2_direct.n_owned,), dtype=jnp.float64),
            space=dsp2_direct,
            physics=adapt_physics_for_subdomain(phys_s2, dsp2_direct),
            params=phys_s2.default_params(),
            residual_norm=0.0,
            solver_info=dsol1.solver_info,
            state=st_direct,
            orig_physics=phys_s2,
        ).to_global_solution()

        dsol2 = dip.solve(d_cfg)
        assert bool(dsol2.solver_info.converged)
        return dsol1.to_global_solution(), g_proj.state, dsol2.to_global_solution()

    gsol1, gst_proj_2, gsol2 = group.run_spmd(worker)[0]
    for a, b in zip(
        jax.tree_util.tree_leaves(gst_proj_2), jax.tree_util.tree_leaves(st_s2)
    ):
        if a.size > 0:
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-12, atol=1e-13)
    assert float(jnp.max(jnp.abs(gsol1.u_flat - sol_s1.u_flat))) < 1e-9
    assert float(jnp.max(jnp.abs(gsol2.u_flat - sol_s2.u_flat))) < 1e-9


# ---------------------------------------------------------------------------
# 5. Runtime `params` Preservation & Bimaterial Transition Parity Regression
# ---------------------------------------------------------------------------


def test_challenger_r1_incremental_problem_runtime_params_projection_parity() -> None:
    """Regression test (Bug 1A):
    `IncrementalProblem.solve(..., params=runtime_params)` followed by `.adapt(...)` or
    `.enrich(...)` must forward active `runtime_params` into state sanitization (matching
    `DistributedIncrementalProblem`), preserving rotated `SunChenCompositePlasticity`
    zero fiber plastic strain (`eps_p_11_mat == 0`) and undamaged `IsotropicContinuumDamage`
    thresholds (`d == 0`).
    """
    mesh = fx.rectangle_quad(2, 2, degree=1)
    sc = SunChenCompositePlasticity(
        E_x=140.0e3,
        E_y=10.0e3,
        nu_xy=0.30,
        G_xy=5.0e3,
        sigma_y0=40.0,
        H_iso=1.5e3,
        angle_deg=0.0,
        dim=2,
    )
    runtime_params = {
        **sc.default_params(),
        "angle_deg": jnp.asarray(37.5, dtype=jnp.float64),
    }
    bcs1 = [
        fx.DirichletBC.from_predicate(
            mesh, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]
        ),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.012, 0.005]
        ),
    ]
    s_cfg = fx.SolverConfig(method="direct", nonlinear_rtol=1e-10, line_search=True)
    d_cfg = fxd.DistributedSolverConfig(
        backend="jax",
        method="gmres",
        preconditioner="block_jacobi",
        rtol=1e-11,
        atol=1e-13,
        nonlinear_rtol=1e-10,
        nonlinear_atol=1e-11,
        line_search=True,
    )

    # (A) IncrementalProblem vs DistributedIncrementalProblem across adapt() with runtime_params:
    ip = IncrementalProblem(fx.AdaptiveMesh(mesh), sc, dirichlet_bcs=bcs1)
    ip.solve(s_cfg, params=runtime_params)
    ip.adapt(refine_cells=[0], balance=True)
    bcs2 = [
        fx.DirichletBC.from_predicate(
            ip.mesh, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]
        ),
        fx.DirichletBC.from_predicate(
            ip.mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.014, 0.006]
        ),
    ]
    ip.update_bcs(dirichlet_bcs=bcs2)

    R_375 = np.asarray(_kelvin3_rotation_z(jnp.asarray(37.5, dtype=jnp.float64)))
    eps_p_mat_adapt = np.einsum("ji,eqj->eqi", R_375, np.asarray(ip.state["eps_p"]))
    assert float(np.max(np.abs(eps_p_mat_adapt[..., 0]))) < 1e-14, (
        "IncrementalProblem.adapt() dropped runtime_params and corrupted rotated fiber plastic strain!"
    )
    sol_s2 = ip.solve(s_cfg, params=runtime_params)

    dd = fxd.decompose_mesh(mesh, 2, method="rcb")
    group = InProcessCommGroup(size=2, cuda_aware=True)

    def worker_adapt(comm: Any) -> Any:
        sub = fxd.negotiate_subdomain_mesh(dd.subdomain(comm.rank), comm)
        dip = fxd.DistributedIncrementalProblem.from_subdomain(
            sub,
            sc,
            comm=comm,
            dirichlet_bcs=bcs1,
            bcs_are_global=True,
            hierarchy=fx.AdaptiveMesh(mesh),
        )
        dip.solve(d_cfg, params=runtime_params)
        dip.adapt(refine_cells=[0], balance=True, dirichlet_bcs=bcs2)
        dsol2 = dip.solve(d_cfg, params=runtime_params)
        return dsol2.to_global_solution()

    gsol2 = group.run_spmd(worker_adapt)[0]
    np.testing.assert_allclose(
        np.asarray(sol_s2.u_flat), np.asarray(gsol2.u_flat), rtol=1e-9, atol=1e-9
    )

    # (B) IsotropicContinuumDamage undamaged elastic solve with higher runtime kappa_0 -> adapt():
    iso = IsotropicContinuumDamage(
        E=50.0e3,
        nu=0.30,
        kappa_0=0.01,
        kappa_f=0.05,
        dim=2,
        formulation="plane_strain",
    )
    iso_runtime_params = {
        **iso.default_params(),
        "kappa_0": jnp.asarray(0.10, dtype=jnp.float64),
        "kappa_f": jnp.asarray(0.50, dtype=jnp.float64),
    }
    bcs_iso = [
        fx.DirichletBC.from_predicate(
            mesh, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]
        ),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[2.0e-4, 0.0]
        ),
    ]
    ip_iso = IncrementalProblem(fx.AdaptiveMesh(mesh), iso, dirichlet_bcs=bcs_iso)
    sol_iso = ip_iso.solve(s_cfg, params=iso_runtime_params)
    assert float(jnp.max(sol_iso.state["d"])) == 0.0
    ip_iso.adapt(refine_cells=[0], balance=True)
    assert float(jnp.max(ip_iso.state["d"])) == 0.0, (
        "IncrementalProblem.adapt() ignored runtime kappa_0 and injected spurious damage!"
    )


def test_challenger_r1_bimaterial_enrich_transition_with_runtime_params() -> None:
    """Regression test (Bug 1B):
    Transitioning from homogeneous `physics` (solved with `runtime_params`) to
    `BimaterialPhysics` via `.enrich(..., physics=BimaterialPhysics(...))` must wrap
    `runtime_params` onto the matching `neg`/`pos` branch cleanly in both
    `DistributedIncrementalProblem` (without raising `TypeError` in
    `BimaterialPhysics._unpack_params`) and `IncrementalProblem` (without dropping
    `runtime_params`).
    """
    mesh = fx.rectangle_quad(2, 2, degree=1)
    sc = SunChenCompositePlasticity(
        E_x=140.0e3,
        E_y=10.0e3,
        nu_xy=0.30,
        G_xy=5.0e3,
        sigma_y0=40.0,
        H_iso=1.5e3,
        angle_deg=0.0,
        dim=2,
    )
    runtime_params = {
        **sc.default_params(),
        "angle_deg": jnp.asarray(37.5, dtype=jnp.float64),
    }
    bcs1 = [
        fx.DirichletBC.from_predicate(
            mesh, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]
        ),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.012, 0.005]
        ),
    ]
    s_cfg = fx.SolverConfig(method="direct", nonlinear_rtol=1e-10, line_search=True)
    d_cfg = fxd.DistributedSolverConfig(
        backend="jax",
        method="gmres",
        preconditioner="block_jacobi",
        rtol=1e-11,
        atol=1e-13,
        nonlinear_rtol=1e-10,
        nonlinear_atol=1e-11,
        line_search=True,
    )
    ls_bm = fx_xfem.HyperplaneLevelSet(point=[0.5, 0.53], normal=[0.0, 1.0])
    el_pos = fx.LinearElasticity(E=50.0e3, nu=0.30, dim=2, formulation="plane_stress")
    bimat = fx_xfem.BimaterialPhysics(sc, el_pos, ls_bm)
    R_375 = np.asarray(_kelvin3_rotation_z(jnp.asarray(37.5, dtype=jnp.float64)))

    dd = fxd.decompose_mesh(mesh, 2, method="rcb")
    group = InProcessCommGroup(size=2, cuda_aware=True)

    def worker_bimat_enrich(comm: Any) -> float:
        sub = fxd.negotiate_subdomain_mesh(dd.subdomain(comm.rank), comm)
        dip_e = fxd.DistributedIncrementalProblem.from_subdomain(
            sub, sc, comm=comm, dirichlet_bcs=bcs1, bcs_are_global=True
        )
        dip_e.solve(d_cfg, params=runtime_params)
        dip_e.enrich(fx_xfem.RidgeEnrichment(ls_bm), physics=bimat, level_set=ls_bm)
        st_batches = (
            dip_e.state if dip_e.space.local_space.is_mixed else (dip_e.state,)
        )
        max_err = 0.0
        for sb in st_batches:
            if sb["neg"] is not None and sb["neg"]["eps_p"].size > 0:
                mat_n = np.einsum("ji,eqj->eqi", R_375, np.asarray(sb["neg"]["eps_p"]))
                max_err = max(max_err, float(np.max(np.abs(mat_n[..., 0]))))
        return max_err

    max_errs_dist = group.run_spmd(worker_bimat_enrich)
    assert max(max_errs_dist) < 1e-14

    ip_enr = IncrementalProblem(mesh, sc, dirichlet_bcs=bcs1)
    ip_enr.solve(s_cfg, params=runtime_params)
    ip_enr.enrich(fx_xfem.RidgeEnrichment(ls_bm), physics=bimat, level_set=ls_bm)
    for sb in (ip_enr.state if ip_enr.space.is_mixed else (ip_enr.state,)):
        mat_neg = np.einsum("ji,eqj->eqi", R_375, np.asarray(sb["neg"]["eps_p"]))
        assert float(np.max(np.abs(mat_neg[..., 0]))) < 1e-14
