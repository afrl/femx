"""Black-box acceptance and regression tests for Phase 2 R1:
Internal state / constitutive history projections across AMR (h-refinement,
p-refinement, p-coarsening, h-coarsening) and XFEM enrichment/cut-quadrature
updates in 2D and 3D (single-process `femx`).
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
from femx import (
    DirichletBC,
    FunctionSpace,
    IsotropicContinuumDamage,
    LinearElasticity,
    Mesh,
    NeumannBC,
    OrthotropicPlasticity,
    PhysicsModel,
    Problem,
    RegionPhysics,
    SolverConfig,
    box_hex,
    box_tet,
    rectangle_quad,
    rectangle_tri,
)
from femx.amr import (
    AdaptiveMesh,
    transfer_solution,
    transfer_state,
    transfer_xfem_state,
)
from femx.fem.incremental import IncrementalProblem
from femx.physics.composite_plasticity import (
    SunChenCompositePlasticity,
    TsaiWuPlasticity,
)
from femx.physics.damage import (
    ChennieMatrixDamage,
    CompositeContinuumDamage,
)
from femx.xfem import (
    BimaterialPhysics,
    CrackLevelSet,
    HeavisideEnrichment,
    HyperplaneLevelSet,
    RidgeEnrichment,
    SphereLevelSet,
    XFEMProblem,
    XFEMSpace,
)


# ---------------------------------------------------------------------------
# Helpers for inspecting batch-aware quadrature states & integrals
# ---------------------------------------------------------------------------


def _batch_state_for(state: Any, space: FunctionSpace | XFEMSpace, b_idx: int) -> Any:
    if space.is_mixed:
        assert isinstance(state, tuple) and len(state) == len(space.batches)
        return state[b_idx]
    return state


def _make_spatial_plastic_state(
    space: FunctionSpace | XFEMSpace,
    fn_epbar: Callable[[np.ndarray], np.ndarray],
) -> Any:
    """Populate a valid deviatoric `OrthotropicPlasticity` state on `space` from `fn_epbar(x_q)`."""
    per_batch = []
    for batch in space.batches:
        xq = np.asarray(batch.geometry.x_q, dtype=np.float64)  # (E, Q, D)
        ep = np.asarray(fn_epbar(xq), dtype=np.float64)  # (E, Q)
        if getattr(batch, "is_cut", False) and batch.cut_quadrature is not None:
            vmask = np.asarray(batch.cut_quadrature.valid_mask, dtype=bool)
            ep = np.where(vmask, ep, 0.0)
        eps_p = np.zeros(ep.shape + (6,), dtype=np.float64)
        # Strictly trace-free Kelvin plastic strain: e11 = +ep, e22 = -0.6*ep, e33 = -0.4*ep
        eps_p[..., 0] = ep
        eps_p[..., 1] = -0.6 * ep
        eps_p[..., 2] = -0.4 * ep
        eps_p[..., 3] = 0.25 * ep
        per_batch.append(
            {
                "eps_p": jnp.asarray(eps_p, dtype=jnp.float64),
                "epbar": jnp.asarray(ep, dtype=jnp.float64),
            }
        )
    return tuple(per_batch) if space.is_mixed else per_batch[0]


def _integrate_scalar_leaf(
    state: Any,
    space: FunctionSpace | XFEMSpace,
    key: str,
) -> float:
    total = 0.0
    for b_idx, batch in enumerate(space.batches):
        st_b = _batch_state_for(state, space, b_idx)
        vals = np.asarray(st_b[key], dtype=np.float64)
        jxw = np.asarray(batch.geometry.JxW, dtype=np.float64)
        total += float(np.sum(vals * jxw))
    return total


def _active_leaf_values(
    state: Any,
    space: FunctionSpace | XFEMSpace,
    key: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(x_q_active, values_active)` concatenated across all batches of `space`."""
    xs, vs = [], []
    for b_idx, batch in enumerate(space.batches):
        st_b = _batch_state_for(state, space, b_idx)
        vals = np.asarray(st_b[key], dtype=np.float64)
        xq = np.asarray(batch.geometry.x_q, dtype=np.float64)
        if getattr(batch, "is_cut", False) and batch.cut_quadrature is not None:
            mask = np.asarray(batch.cut_quadrature.valid_mask, dtype=bool)
        else:
            mask = np.asarray(batch.geometry.JxW, dtype=np.float64) > 0.0
        xs.append(xq[mask])
        vs.append(vals[mask])
    return np.concatenate(xs, axis=0), np.concatenate(vs, axis=0)


# ---------------------------------------------------------------------------
# 1. Exact Polynomial Reproduction & Integral Conservation (2D & 3D, All 4 Regimes)
# ---------------------------------------------------------------------------


def test_r1_stateless_and_none_state_return_none() -> None:
    m0 = rectangle_quad(2, 2, degree=1)
    am = AdaptiveMesh(m0)
    sp0 = FunctionSpace(am.mesh, n_components=2, hierarchy=am)
    delta = am.adapt(refine_cells=[0], balance=True)
    sp1 = FunctionSpace(am.mesh, n_components=2, hierarchy=am)

    el = LinearElasticity(E=100.0, nu=0.3, dim=2, formulation="plane_strain")
    assert transfer_state(None, sp0, sp1, el, delta) is None

    pl = OrthotropicPlasticity.isotropic(E=100.0, nu=0.3, sigma_y0=20.0, H_iso=5.0, dim=2)
    assert transfer_state(None, sp0, sp1, pl, delta) is None
    assert transfer_xfem_state(None, sp0, sp1, pl, delta=delta) is None


@pytest.mark.parametrize(
    "topo_name,mesh_builder,dim",
    [
        ("2d_tri", lambda deg: rectangle_tri(2, 2, degree=deg), 2),
        ("2d_quad", lambda deg: rectangle_quad(2, 2, degree=deg), 2),
        ("3d_tet", lambda deg: box_tet(1, 1, 1, degree=deg), 3),
        ("3d_hex", lambda deg: box_hex(2, 1, 1, degree=deg), 3),
    ],
)
def test_r1_constant_linear_reproduction_and_integral_conservation_all_regimes(
    topo_name: str,
    mesh_builder: Callable[[int], Mesh],
    dim: int,
) -> None:
    """Verify exact constant/linear field reproduction, unchanged-cell identity, and
    integral conservation across h-refine, p-refine, p-coarsen, and h-coarsen in 2D & 3D.
    """
    phys = OrthotropicPlasticity.isotropic(
        E=200.0, nu=0.3, sigma_y0=50.0, H_iso=10.0, dim=dim
    )
    const_fn = lambda x: np.full(x.shape[:-1], 0.037, dtype=np.float64)
    slopes = np.array([0.012, -0.008, 0.005][:dim], dtype=np.float64)
    lin_fn = lambda x: 0.045 + np.sum(x * slopes, axis=-1)

    # --- (A) Degree-2 h-refinement -> h-coarsening round-trip ---
    am_h = AdaptiveMesh(mesh_builder(2))
    sp_h0 = FunctionSpace(am_h.mesh, n_components=dim, hierarchy=am_h)
    st_const_0 = _make_spatial_plastic_state(sp_h0, const_fn)
    st_lin_0 = _make_spatial_plastic_state(sp_h0, lin_fn)
    int_lin_0 = _integrate_scalar_leaf(st_lin_0, sp_h0, "epbar")

    delta_href = am_h.adapt(refine_cells=[0], balance=True)
    sp_h1 = FunctionSpace(am_h.mesh, n_components=dim, hierarchy=am_h)

    st_const_href = transfer_state(st_const_0, sp_h0, sp_h1, phys, delta_href)
    _, vals_const_href = _active_leaf_values(st_const_href, sp_h1, "epbar")
    np.testing.assert_allclose(
        vals_const_href, 0.037, rtol=1e-13, atol=1e-14, err_msg=f"{topo_name} h-ref constant"
    )

    # Unchanged cells must copy bit-for-bit without numerical diffusion:
    if len(delta_href.unchanged_map) > 0 and not sp_h0.is_mixed and not sp_h1.is_mixed:
        for old_c, new_c in delta_href.unchanged_map:
            np.testing.assert_allclose(
                np.asarray(st_lin_0["epbar"][old_c]),
                np.asarray(transfer_state(st_lin_0, sp_h0, sp_h1, phys, delta_href)["epbar"][new_c]),
                rtol=0.0,
                atol=1e-15,
            )

    #Integral conservation on h-refinement:
    st_lin_href = transfer_state(st_lin_0, sp_h0, sp_h1, phys, delta_href)
    int_lin_href = _integrate_scalar_leaf(st_lin_href, sp_h1, "epbar")
    np.testing.assert_allclose(
        int_lin_href, int_lin_0, rtol=1e-12, atol=1e-13, err_msg=f"{topo_name} h-ref integral"
    )
    # On unclipped interior linear reconstruction (bound_preserving=False), linear field is exact:
    st_lin_href_unlim = transfer_state(
        st_lin_0, sp_h0, sp_h1, phys, delta_href, bound_preserving=False
    )
    xq_h1, vals_lin_href_unlim = _active_leaf_values(st_lin_href_unlim, sp_h1, "epbar")
    np.testing.assert_allclose(
        vals_lin_href_unlim, lin_fn(xq_h1), rtol=1e-12, atol=1e-13, err_msg=f"{topo_name} h-ref linear"
    )

    # h-coarsening back to macro mesh:
    st_h1_exact = _make_spatial_plastic_state(sp_h1, lin_fn)
    int_h1_exact = _integrate_scalar_leaf(st_h1_exact, sp_h1, "epbar")
    delta_hcoar = am_h.adapt(coarsen_cells=np.ones(am_h.mesh.n_cells, dtype=bool), balance=True)
    assert len(delta_hcoar.coarsened_children_to_parent) > 0
    sp_h2 = FunctionSpace(am_h.mesh, n_components=dim, hierarchy=am_h)

    st_const_hcoar = transfer_state(st_const_href, sp_h1, sp_h2, phys, delta_hcoar)
    _, vals_const_hcoar = _active_leaf_values(st_const_hcoar, sp_h2, "epbar")
    np.testing.assert_allclose(vals_const_hcoar, 0.037, rtol=1e-13, atol=1e-14)

    st_lin_hcoar = transfer_state(st_h1_exact, sp_h1, sp_h2, phys, delta_hcoar)
    int_lin_hcoar = _integrate_scalar_leaf(st_lin_hcoar, sp_h2, "epbar")
    np.testing.assert_allclose(
        int_lin_hcoar, int_h1_exact, rtol=1e-12, atol=1e-13, err_msg=f"{topo_name} h-coarsen integral"
    )
    # Parent Gauss points lie strictly inside convex hull of child Gauss points -> exact linear even WITH limiter!
    xq_h2, vals_lin_hcoar = _active_leaf_values(st_lin_hcoar, sp_h2, "epbar")
    np.testing.assert_allclose(
        vals_lin_hcoar, lin_fn(xq_h2), rtol=1e-12, atol=1e-13, err_msg=f"{topo_name} h-coarsen linear"
    )

    # --- (B) p-refinement (p=2 -> p=3 on cell 0, mixed-p!) and p-coarsening (p=3 -> p=2 -> p=1) ---
    am_p = AdaptiveMesh(mesh_builder(2))
    sp_p2 = FunctionSpace(am_p.mesh, n_components=dim, hierarchy=am_p)
    st_p2 = _make_spatial_plastic_state(sp_p2, lin_fn)
    int_p2 = _integrate_scalar_leaf(st_p2, sp_p2, "epbar")

    delta_pref = am_p.adapt(p_changes={0: 3}, balance=True)
    assert len(delta_pref.p_changed_map) > 0
    sp_p23 = FunctionSpace(am_p.mesh, n_components=dim, hierarchy=am_p)
    st_p23 = transfer_state(st_p2, sp_p2, sp_p23, phys, delta_pref)
    np.testing.assert_allclose(
        _integrate_scalar_leaf(st_p23, sp_p23, "epbar"), int_p2, rtol=1e-12, atol=1e-13
    )

    # p-coarsen all cells down to p=1 (target Gauss point(s) inside source p>=2 convex hull -> exact linear!):
    st_p23_exact = _make_spatial_plastic_state(sp_p23, lin_fn)
    p_to_1 = {c: 1 for c in range(am_p.mesh.n_cells)}
    delta_pcoar = am_p.adapt(p_changes=p_to_1, min_degree=1, balance=True)
    sp_p1 = FunctionSpace(am_p.mesh, n_components=dim, hierarchy=am_p)
    st_p1 = transfer_state(st_p23_exact, sp_p23, sp_p1, phys, delta_pcoar)
    np.testing.assert_allclose(
        _integrate_scalar_leaf(st_p1, sp_p1, "epbar"), int_p2, rtol=1e-12, atol=1e-13
    )
    xq_p1, vals_p1 = _active_leaf_values(st_p1, sp_p1, "epbar")
    np.testing.assert_allclose(
        vals_p1, lin_fn(xq_p1), rtol=1e-12, atol=1e-13, err_msg=f"{topo_name} p-coarsen linear"
    )


def test_r1_refinement_projection_convergence_order_2d_and_3d() -> None:
    """Verify monotonic O(h^{p+1}) L2 accuracy improvement when projecting smooth nonlinear
    plastic states across nested meshes in 2D and 3D.
    """
    smooth_fn_2d = lambda x: 0.02 + 0.015 * np.sin(np.pi * x[..., 0]) * np.cos(np.pi * x[..., 1])
    phys2 = OrthotropicPlasticity.isotropic(E=150.0, nu=0.3, sigma_y0=40.0, H_iso=10.0, dim=2)

    errs_2d = []
    for n in (2, 4, 8):
        am = AdaptiveMesh(rectangle_quad(n, n, degree=1))
        sp_coarse = FunctionSpace(am.mesh, n_components=2, hierarchy=am)
        st_coarse = _make_spatial_plastic_state(sp_coarse, smooth_fn_2d)
        delta = am.adapt(refine_cells=np.ones(am.mesh.n_cells, dtype=bool), balance=True)
        sp_fine = FunctionSpace(am.mesh, n_components=2, hierarchy=am)
        st_proj = transfer_state(st_coarse, sp_coarse, sp_fine, phys2, delta)
        xq_f, v_f = _active_leaf_values(st_proj, sp_fine, "epbar")
        jxw_f = np.asarray(sp_fine.batches[0].geometry.JxW, dtype=np.float64).ravel()
        l2_err = float(np.sqrt(np.sum(((v_f - smooth_fn_2d(xq_f)) ** 2) * jxw_f)))
        errs_2d.append(l2_err)
    assert errs_2d[1] < 0.45 * errs_2d[0] and errs_2d[2] < 0.45 * errs_2d[1]

    # 3D Hex check:
    smooth_fn_3d = lambda x: 0.02 + 0.01 * np.sin(np.pi * x[..., 0]) * np.sin(np.pi * x[..., 2])
    phys3 = OrthotropicPlasticity.isotropic(E=150.0, nu=0.3, sigma_y0=40.0, H_iso=10.0, dim=3)
    errs_3d = []
    for n in (2, 4):
        am3 = AdaptiveMesh(box_hex(n, 2, n, degree=1))
        sp_c3 = FunctionSpace(am3.mesh, n_components=3, hierarchy=am3)
        st_c3 = _make_spatial_plastic_state(sp_c3, smooth_fn_3d)
        d3 = am3.adapt(refine_cells=np.ones(am3.mesh.n_cells, dtype=bool), balance=True)
        sp_f3 = FunctionSpace(am3.mesh, n_components=3, hierarchy=am3)
        st_p3 = transfer_state(st_c3, sp_c3, sp_f3, phys3, d3)
        xq_f3, v_f3 = _active_leaf_values(st_p3, sp_f3, "epbar")
        jxw_f3 = np.asarray(sp_f3.batches[0].geometry.JxW, dtype=np.float64).ravel()
        errs_3d.append(float(np.sqrt(np.sum(((v_f3 - smooth_fn_3d(xq_f3)) ** 2) * jxw_f3))))
    assert errs_3d[1] < 0.55 * errs_3d[0]


# ---------------------------------------------------------------------------
# 2. Strict Bound Preservation & Constitutive Invariant Sanitization
# ---------------------------------------------------------------------------


def test_r1_sharp_discontinuity_bound_preservation_and_all_model_invariants() -> None:
    """Verify strict local maximum principle across sharp single-Gauss-point spikes on p=2
    elements AND algebraic invariant sanitization across all built-in stateful models.
    """
    # 1. Sharp corner-Gauss spike on a 2D P2 quad mesh -> h-refinement + p-refinement:
    am = AdaptiveMesh(rectangle_quad(2, 2, degree=2))
    sp0 = FunctionSpace(am.mesh, n_components=2, hierarchy=am)
    n_e0, n_q0 = sp0.batches[0].n_elements, sp0.batches[0].n_quad_points

    # IsotropicContinuumDamage: spike kappa & d at ONE quadrature point of cell 0, virgin elsewhere!
    kappa_0, kappa_f, res_stiff = 1.0e-3, 2.0e-2, 0.02
    d_max_iso = 1.0 - res_stiff
    iso_dmg = IsotropicContinuumDamage(
        E=100.0,
        nu=0.25,
        kappa_0=kappa_0,
        kappa_f=kappa_f,
        softening="linear",
        residual_stiffness=res_stiff,
        dim=2,
        formulation="plane_strain",
    )
    st_iso0 = iso_dmg.init_state(n_e0, n_q0)
    k_spike = 0.001
    # Evaluate exact constitutive law at spike so source state is consistent:
    _, _, st_one = iso_dmg.constitutive_update(
        jnp.zeros((1, 1, 2)),
        jnp.array([[[[k_spike, 0.0], [0.0, 0.0]]]], dtype=jnp.float64),
        jnp.zeros((1, 1, 2)),
        iso_dmg.init_state(1, 1),
        None,
    )
    d_spike = float(st_one["d"][0, 0])
    k_spike_eff = float(st_one["kappa"][0, 0])
    assert 0.1 < d_spike < d_max_iso

    st_iso_sharp = {
        "kappa": st_iso0["kappa"].at[0, 0].set(k_spike_eff),
        "d": st_iso0["d"].at[0, 0].set(d_spike),
    }
    int_d_before = _integrate_scalar_leaf(st_iso_sharp, sp0, "d")

    delta = am.adapt(refine_cells=[0], p_changes={1: 3}, balance=True)
    sp1 = FunctionSpace(am.mesh, n_components=2, hierarchy=am)
    st_iso_proj = transfer_state(st_iso_sharp, sp0, sp1, iso_dmg, delta)
    _, d_vals = _active_leaf_values(st_iso_proj, sp1, "d")
    _, k_vals = _active_leaf_values(st_iso_proj, sp1, "kappa")
    assert float(np.min(d_vals)) >= 0.0
    assert float(np.max(d_vals)) <= d_spike + 1e-14
    assert float(np.min(k_vals)) >= kappa_0 - 1e-15
    assert float(np.max(k_vals)) <= k_spike_eff + 1e-14
    # Note: sanitize_projected_state enforces d >= d_law(kappa), so check physical bounds & consistency:
    st_re_san = (
        tuple(iso_dmg.sanitize_projected_state(sb) for sb in st_iso_proj)
        if sp1.is_mixed
        else iso_dmg.sanitize_projected_state(st_iso_proj)
    )
    _, d_san = _active_leaf_values(st_re_san, sp1, "d")
    np.testing.assert_allclose(d_vals, d_san, rtol=1e-13, atol=1e-14)
    assert 0.0 <= float(np.min(d_vals)) and float(np.max(d_vals)) <= d_max_iso
    # Also verify pure bound limiter integral conservation on linear/plastic leaf without nonlinear floor:
    pl2 = OrthotropicPlasticity.isotropic(E=100.0, nu=0.3, sigma_y0=25.0, H_iso=5.0, dim=2)
    st_pl_sharp = pl2.init_state(n_e0, n_q0)
    st_pl_sharp = {
        "eps_p": st_pl_sharp["eps_p"].at[0, 0, :3].set(jnp.array([0.04, -0.02, -0.02])),
        "epbar": st_pl_sharp["epbar"].at[0, 0].set(0.04),
    }
    int_ep_before = _integrate_scalar_leaf(st_pl_sharp, sp0, "epbar")
    st_pl_proj = transfer_state(st_pl_sharp, sp0, sp1, pl2, delta)
    _, ep_vals = _active_leaf_values(st_pl_proj, sp1, "epbar")
    assert float(np.min(ep_vals)) >= 0.0
    assert float(np.max(ep_vals)) <= 0.04 + 1e-14
    np.testing.assert_allclose(
        _integrate_scalar_leaf(st_pl_proj, sp1, "epbar"), int_ep_before, rtol=1e-12, atol=1e-14
    )
    del int_d_before

    # 2. OrthotropicPlasticity trace-free projection check on corrupted state:
    corrupted_pl = {
        "eps_p": jnp.array([[[0.03, 0.02, 0.01, 0.005, 0.0, 0.0]]], dtype=jnp.float64),
        "epbar": jnp.array([[-0.01]], dtype=jnp.float64),
    }
    san_pl = pl2.sanitize_projected_state(corrupted_pl)
    assert float(san_pl["epbar"][0, 0]) == 0.0
    assert abs(float(jnp.sum(san_pl["eps_p"][0, 0, :3]))) < 1e-14

    # 3. SunChenCompositePlasticity rotated 35-deg 2D & 3D zero fiber-direction plastic strain:
    sc2 = SunChenCompositePlasticity(
        dim=2,
        E_x=140e3,
        E_y=10e3,
        nu_xy=0.3,
        G_xy=5e3,
        sigma_y0=40.0,
        H_iso=2e3,
        a_66=1.8,
        angle_deg=35.0,
    )
    raw_sc2 = {
        "eps_p": jnp.array([[[0.012, -0.005, 0.009]]], dtype=jnp.float64),
        "epbar": jnp.array([[-1e-4]], dtype=jnp.float64),
    }
    san_sc2 = sc2.sanitize_projected_state(raw_sc2)
    assert float(san_sc2["epbar"][0, 0]) >= 0.0
    # Reconstruct 2D tensor from Voigt [e_xx, e_yy, gamma_xy] (or check via derived quantity):
    ep_ten = sc2.derived_quantities()["plastic_strain"].evaluate(
        jnp.zeros((1, 1, 2)), jnp.zeros((1, 1, 2, 2)), jnp.zeros((1, 1, 2)), sc2.default_params(), san_sc2
    )[0, 0]
    th = np.deg2rad(35.0)
    e1 = np.array([np.cos(th), np.sin(th)], dtype=np.float64)
    assert abs(float(e1 @ np.asarray(ep_ten) @ e1)) < 1e-13

    sc3 = SunChenCompositePlasticity(
        dim=3,
        E_x=140e3,
        E_y=10e3,
        E_z=10e3,
        nu_xy=0.3,
        nu_yz=0.4,
        nu_xz=0.3,
        G_xy=5e3,
        G_yz=3.6e3,
        G_xz=5e3,
        sigma_y0=40.0,
        H_iso=1.5e3,
        a_66=2.0,
        angle_deg=25.0,
    )
    raw_sc3 = {
        "eps_p": jnp.array([[[0.01, -0.003, -0.002, 0.006, 0.002, -0.001]]], dtype=jnp.float64),
        "epbar": jnp.array([[0.015]], dtype=jnp.float64),
    }
    san_sc3 = sc3.sanitize_projected_state(raw_sc3)
    ep_ten3 = sc3.derived_quantities()["plastic_strain"].evaluate(
        jnp.zeros((1, 1, 3)), jnp.zeros((1, 1, 3, 3)), jnp.zeros((1, 1, 3)), sc3.default_params(), san_sc3
    )[0, 0]
    th3 = np.deg2rad(25.0)
    e1_3 = np.array([np.cos(th3), np.sin(th3), 0.0], dtype=np.float64)
    assert abs(float(e1_3 @ np.asarray(ep_ten3) @ e1_3)) < 1e-13

    # 4. TsaiWuPlasticity & CompositeContinuumDamage bounds & mode consistency:
    tw = TsaiWuPlasticity.polymer_raghava(
        dim=2, E=3500.0, nu=0.35, sigmay_t=65.0, sigmay_c=95.0, H_iso=500.0
    )
    san_tw = tw.sanitize_projected_state(
        {"eps_p": jnp.zeros((1, 2, 6), dtype=jnp.float64), "epbar": jnp.array([[-0.02, 0.03]])}
    )
    np.testing.assert_allclose(np.asarray(san_tw["epbar"]), [[0.0, 0.03]], rtol=1e-14, atol=1e-15)

    ccd = CompositeContinuumDamage(
        dim=2,
        E_x=130e3,
        E_y=10e3,
        nu_xy=0.3,
        G_xy=5e3,
        X_t=1500.0,
        X_c=1200.0,
        Y_t=50.0,
        Y_c=180.0,
        S_12=70.0,
        G_f1t=40.0,
        G_f1c=35.0,
        G_f2t=0.5,
        G_f2c=1.5,
        l_char=0.25,
        residual_stiffness=0.01,
    )
    raw_ccd = ccd.init_state(1, 2)
    raw_ccd = {
        **raw_ccd,
        "kappa_2t": jnp.array([[0.7, 2.5]], dtype=jnp.float64),
        "d_2t": jnp.array([[-0.1, 1.2]], dtype=jnp.float64),
    }
    san_ccd = ccd.sanitize_projected_state(raw_ccd)
    assert float(jnp.min(san_ccd["kappa_2t"])) >= 1.0
    assert float(san_ccd["d_2t"][0, 0]) == 0.0
    assert 0.2 < float(san_ccd["d_2t"][0, 1]) <= 0.99 + 1e-14

    # 5. Arbitrary nested PyTree stateful model (as in MLConstitutiveModel) local min-max bounds:
    class _NestedStatefulModel(PhysicsModel):
        is_linear = False
        is_symmetric = True
        is_stateful = True
        dim = 2
        n_components = 2

        def default_params(self) -> Any:
            return {}

        def init_state(self, n_elements: int, n_quad: int) -> Any:
            return {
                "hidden": jnp.zeros((n_elements, n_quad, 3), dtype=jnp.float64),
                "memory": {"z": jnp.ones((n_elements, n_quad), dtype=jnp.float64) * 0.5},
            }

        def constitutive_update(self, u_q, grad_u_q, x_q, state_old, params):
            return jnp.zeros_like(u_q), grad_u_q, state_old

    nested_model = _NestedStatefulModel()
    st_nest0 = nested_model.init_state(n_e0, n_q0)
    st_nest0 = {
        "hidden": st_nest0["hidden"].at[0, 0].set(jnp.array([-1.5, 0.25, 3.7], dtype=jnp.float64)),
        "memory": {"z": st_nest0["memory"]["z"].at[0, 0].set(2.2)},
    }
    st_nest1 = transfer_state(st_nest0, sp0, sp1, nested_model, delta)
    h_vals = np.concatenate(
        [np.asarray(_batch_state_for(st_nest1, sp1, b)["hidden"]).reshape(-1, 3) for b in range(len(sp1.batches))],
        axis=0,
    )
    z_vals = np.concatenate(
        [np.asarray(_batch_state_for(st_nest1, sp1, b)["memory"]["z"]).ravel() for b in range(len(sp1.batches))],
        axis=0,
    )
    assert float(np.min(h_vals[:, 0])) >= -1.5 - 1e-14 and float(np.max(h_vals[:, 0])) <= 0.0 + 1e-14
    assert float(np.min(h_vals[:, 2])) >= 0.0 - 1e-14 and float(np.max(h_vals[:, 2])) <= 3.7 + 1e-14
    assert float(np.min(z_vals)) >= 0.5 - 1e-14 and float(np.max(z_vals)) <= 2.2 + 1e-14


def test_r1_chennie_matrix_damage_sentinel_and_latched_floor_protection() -> None:
    """Verify ChennieMatrixDamage preserves exact `tau0 == 0` / `vM0 == 0` sentinels on undamaged
    points while flooring latched `tau0 > 0` / `vM0 > 0` across AMR smearing so a subsequent
    small elastic increment never triggers spurious instant max_damage or underflow.
    """
    chen = ChennieMatrixDamage(
        dim=2,
        formulation="plane_strain",
        E=3500.0,
        nu=0.35,
        eps_t=0.012,
        eps_c=0.025,
        sigmay_t=55.0,
        sigmay_c=85.0,
        dt=0.1,
        max_damage=0.98,
        event_resolved=True,
    )
    am = AdaptiveMesh(rectangle_quad(2, 1, degree=2))
    sp0 = FunctionSpace(am.mesh, n_components=2, hierarchy=am)
    n_e0, n_q0 = sp0.batches[0].n_elements, sp0.batches[0].n_quad_points

    # Cell 1 is completely virgin (tau0 == 0, vM0 == 0, d == 0).
    # Cell 0 has 1 heavily yielded & damaged Gauss point and (n_q0 - 1) virgin Gauss points!
    # Under h-refinement of cell 0, polynomial/limiter averaging produces intermediate points
    # with tiny d / smeared tau0 & vM0.
    st0 = chen.init_state(n_e0, n_q0)
    g_dmg = jnp.array([[[[0.035, 0.015], [0.015, -0.010]]]], dtype=jnp.float64)
    st_pt = chen.init_state(1, 1)
    for scale in (0.4, 0.8, 1.0):
        _, _, st_pt = chen.constitutive_update(
            jnp.zeros((1, 1, 2)), scale * g_dmg, jnp.zeros((1, 1, 2)), st_pt, None
        )
    assert float(st_pt["d"][0, 0]) > 0.25
    assert float(st_pt["tau0"][0, 0]) > 0.5
    assert float(st_pt["vM0"][0, 0]) > 40.0

    st_mixed = jax.tree_util.tree_map(lambda a, b: a.at[0, 0].set(b[0, 0]), st0, st_pt)
    delta = am.adapt(refine_cells=[0], balance=True)
    sp1 = FunctionSpace(am.mesh, n_components=2, hierarchy=am)
    st1 = transfer_state(st_mixed, sp0, sp1, chen, delta)

    # 1. Virgin unchanged cell (originating from old cell 1) MUST keep exact 0.0 sentinels:
    for old_c, new_c in delta.unchanged_map:
        if old_c == 1:
            assert np.all(np.asarray(st1["tau0"][new_c]) == 0.0)
            assert np.all(np.asarray(st1["vM0"][new_c]) == 0.0)
            assert np.all(np.asarray(st1["d"][new_c]) == 0.0)

    # 2. All projected values satisfy physical bounds and symmetric stress_curr consistency:
    d_all = np.asarray(st1["d"])
    tau0_all = np.asarray(st1["tau0"])
    vm0_all = np.asarray(st1["vM0"])
    sc_all = np.asarray(st1["stress_curr"])
    assert np.all((d_all >= 0.0) & (d_all <= 0.98 + 1e-14))
    assert np.all(np.asarray(st1["Y"]) >= 0.0)
    np.testing.assert_allclose(sc_all, np.swapaxes(sc_all, -1, -2), atol=1e-13)

    # Latched points (tau0 > 0) must be floored well away from 0+, while undamaged points have tau0 == 0:
    latched_tau = tau0_all[tau0_all > 0.0]
    assert latched_tau.size > 0 and float(np.min(latched_tau)) > 0.1
    latched_vm = vm0_all[vm0_all > 0.0]
    assert latched_vm.size > 0 and float(np.min(latched_vm)) >= 0.5 * 55.0 - 1e-12

    # 3. Crucial functional test: applying a tiny elastic strain increment (0.0005 << eps_t=0.012)
    # on `st1` MUST NOT cause any point to jump to max_damage=0.98 or produce NaNs!
    n_e1, n_q1 = sp1.batches[0].n_elements, sp1.batches[0].n_quad_points
    g_tiny = jnp.broadcast_to(
        jnp.array([[[[5.0e-4, 0.0], [0.0, -1.5e-4]]]], dtype=jnp.float64),
        (n_e1, n_q1, 2, 2),
    )
    _, sig_next, st_next = chen.constitutive_update(
        jnp.zeros((n_e1, n_q1, 2), dtype=jnp.float64),
        g_tiny,
        sp1.batches[0].geometry.x_q,
        st1,
        None,
    )
    assert bool(jnp.all(jnp.isfinite(sig_next)))
    assert float(jnp.max(st_next["d"])) < float(st_pt["d"][0, 0]) + 0.05


# ---------------------------------------------------------------------------
# 3. RegionPhysics, BimaterialPhysics, and XFEM Cut-Quadrature State Transfer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
def test_r1_region_physics_and_bimaterial_amr_and_xfem_state_transfer(dim: int) -> None:
    """Verify RegionPhysics (elastic + stateful regions) and BimaterialPhysics state projection
    across AMR h/p adaptation (including mixed-p multi-batch) and 1-batch / multi-batch XFEMSpace.
    """
    mesh0 = (
        rectangle_quad(4, 2, degree=1) if dim == 2 else box_hex(2, 2, 1, degree=1)
    ).with_regions({"fiber": lambda c: c[:, 0] < 0.5, "matrix": lambda c: c[:, 0] >= 0.5})

    fiber_el = LinearElasticity(
        E=200e3, nu=0.22, dim=dim, formulation=("plane_strain" if dim == 2 else "3d")
    )
    matrix_pl = TsaiWuPlasticity.polymer_raghava(
        dim=dim,
        E=3500.0,
        nu=0.35,
        sigmay_t=50.0,
        sigmay_c=80.0,
        H_iso=400.0,
        formulation=("plane_strain" if dim == 2 else "3d"),
    )
    reg_phys0 = RegionPhysics(mesh0, {"fiber": fiber_el, "matrix": matrix_pl})

    # Solve nonlinear BVP on initial mesh so matrix yields (`epbar > 0`) while fiber stays stateless (`None`):
    bcs0 = [
        DirichletBC.from_predicate(mesh0, lambda x: np.isclose(x[:, 0], 0.0), value=0.0),
        DirichletBC.from_predicate(
            mesh0,
            lambda x: np.isclose(x[:, 0], 1.0),
            value=([0.022, 0.0] if dim == 2 else [0.022, 0.0, 0.0]),
        ),
    ]
    sp0 = FunctionSpace(mesh0, n_components=dim)
    sol0 = Problem(sp0, reg_phys0, dirichlet_bcs=bcs0).solve(
        SolverConfig(method="direct", nonlinear_rtol=1e-10, nonlinear_atol=1e-11)
    )
    assert sol0.state["fiber"] is None
    assert float(jnp.max(sol0.state["matrix"]["epbar"])) > 1e-3

    # (A) AMR h-refinement + p-enrichment (creates multi-batch mixed-p FunctionSpace with mesh != reg_phys0.mesh!):
    am = AdaptiveMesh(mesh0)
    sp_am0 = FunctionSpace(am.mesh, n_components=dim, hierarchy=am)
    delta = am.adapt(refine_cells=[0, mesh0.n_cells - 1], p_changes={1: 2}, balance=True)
    sp_am1 = FunctionSpace(am.mesh, n_components=dim, hierarchy=am)
    assert sp_am1.is_mixed

    # Must succeed even when passed `reg_phys0` (bound to old mesh0) OR rebound `RegionPhysics(am.mesh, ...)`:
    st_am1 = transfer_state(sol0.state, sp_am0, sp_am1, reg_phys0, delta)
    assert st_am1["fiber"] is None
    assert isinstance(st_am1["matrix"], dict)
    max_ep_am1 = max(
        float(jnp.max(v["epbar"])) for v in st_am1["matrix"].values() if v["epbar"].size > 0
    )
    min_ep_am1 = min(
        float(jnp.min(v["epbar"])) for v in st_am1["matrix"].values() if v["epbar"].size > 0
    )
    assert min_ep_am1 >= 0.0 and max_ep_am1 <= float(jnp.max(sol0.state["matrix"]["epbar"])) + 1e-13

    # (B) 1-batch XFEMSpace (`init_state_for_space` + `transfer_xfem_state`):
    # An unenriched XFEMSpace with no cut has 1 batch with `global_cell_indices`:
    xsp_1b = XFEMSpace(mesh0, n_components=dim)
    assert len(xsp_1b.batches) == 1 and hasattr(xsp_1b.batches[0], "global_cell_indices")
    init_1b = reg_phys0.init_state_for_space(xsp_1b)
    assert init_1b["fiber"] is None and isinstance(init_1b["matrix"], dict) and 0 in init_1b["matrix"]
    st_x1b = transfer_xfem_state(sol0.state, sp0, xsp_1b, reg_phys0)
    assert isinstance(st_x1b["matrix"], dict) and 0 in st_x1b["matrix"]

    # (C) Cut multi-batch XFEMSpace on RegionPhysics:
    ls_cut = HyperplaneLevelSet(
        point=[0.73] + [0.0] * (dim - 1), normal=[1.0] + [0.0] * (dim - 1)
    )
    xsp_cut = XFEMSpace(
        mesh0, n_components=dim, enrichments=[RidgeEnrichment(ls_cut, mode="moes")], level_set=ls_cut
    )
    st_xcut = transfer_xfem_state(sol0.state, sp0, xsp_cut, reg_phys0)
    assert st_xcut["fiber"] is None and isinstance(st_xcut["matrix"], dict)
    # Solve a subsequent equilibrium step on XFEMProblem using projected RegionPhysics state!
    reg_phys_x = RegionPhysics(mesh0, {"fiber": fiber_el, "matrix": matrix_pl})
    xsol = XFEMProblem(xsp_cut, reg_phys_x, dirichlet_bcs=bcs0).solve(
        SolverConfig(method="direct", nonlinear_rtol=1e-9, nonlinear_atol=1e-10),
        state=st_xcut,
    )
    assert bool(xsol.solver_info.converged)

    # (D) BimaterialPhysics (stateful neg + stateful pos) across XFEM cut update:
    bimat = BimaterialPhysics(
        IsotropicContinuumDamage(
            E=80e3, nu=0.25, kappa_0=1e-3, kappa_f=5e-2, dim=dim, formulation=("plane_strain" if dim == 2 else "3d")
        ),
        OrthotropicPlasticity.isotropic(E=40e3, nu=0.3, sigma_y0=35.0, H_iso=500.0, dim=dim),
        ls_cut,
    )
    xprob_bi = XFEMProblem(xsp_cut, bimat, dirichlet_bcs=bcs0)
    sol_bi = xprob_bi.solve(SolverConfig(method="direct", nonlinear_rtol=1e-9, nonlinear_atol=1e-10))
    assert bool(sol_bi.solver_info.converged)

    ls_cut2 = HyperplaneLevelSet(
        point=[0.68] + [0.0] * (dim - 1), normal=[1.0] + [0.0] * (dim - 1)
    )
    xsp_cut2 = XFEMSpace(
        mesh0, n_components=dim, enrichments=[RidgeEnrichment(ls_cut2, mode="moes")], level_set=ls_cut2
    )
    bimat2 = BimaterialPhysics(bimat.physics_neg, bimat.physics_pos, ls_cut2)
    st_bi2 = transfer_xfem_state(sol_bi.state, xsp_cut, xsp_cut2, bimat2)
    sol_bi2 = XFEMProblem(xsp_cut2, bimat2, dirichlet_bcs=bcs0).solve(
        SolverConfig(method="direct", nonlinear_rtol=1e-9, nonlinear_atol=1e-10),
        state=st_bi2,
    )
    assert bool(sol_bi2.solver_info.converged)


@pytest.mark.parametrize("dim", [2, 3])
def test_r1_xfem_side_sign_isolation_and_padded_slot_baseline_invariants(dim: int) -> None:
    """Verify:
    1. Side-aware `side_sign` isolation: discontinuous plastic/damage jump across an XFEM
       interface NEVER smears across `Gamma` when cut quadrature is re-triangulated.
    2. Padded quadrature slots (`~cq.valid_mask`) strictly hold baseline `physics.init_state`
       values (e.g., `kappa_0` for `IsotropicContinuumDamage`, `0.0` for plasticity).
    """
    mesh = rectangle_quad(3, 3, degree=1) if dim == 2 else box_tet(2, 1, 1, degree=1)
    ls = SphereLevelSet(center=[0.5] * dim, radius=0.32)
    xsp_0 = XFEMSpace(
        mesh, n_components=dim, enrichments=[HeavisideEnrichment(ls)], level_set=ls, n_subrefinements=0
    )
    xsp_1 = XFEMSpace(
        mesh, n_components=dim, enrichments=[HeavisideEnrichment(ls)], level_set=ls, n_subrefinements=1
    )

    kappa_0 = 2.5e-3
    dmg = IsotropicContinuumDamage(
        E=100.0,
        nu=0.25,
        kappa_0=kappa_0,
        kappa_f=5.0e-2,
        softening="linear",
        dim=dim,
        formulation=("plane_strain" if dim == 2 else "3d"),
    )

    # Set distinct constant states on Omega^- (`side_sign < 0`: partial damage) vs
    # Omega^+ (`side_sign > 0`: higher damage) on `xsp_0` using uniaxial strain:
    g_neg = jnp.zeros((1, 1, dim, dim), dtype=jnp.float64).at[..., 0, 0].set(3.2e-4)
    g_pos = jnp.zeros((1, 1, dim, dim), dtype=jnp.float64).at[..., 0, 0].set(2.2e-3)
    _, _, st_neg_ref = dmg.constitutive_update(
        jnp.zeros((1, 1, dim)),
        g_neg,
        jnp.zeros((1, 1, dim)),
        dmg.init_state(1, 1),
        None,
    )
    _, _, st_pos_ref = dmg.constitutive_update(
        jnp.zeros((1, 1, dim)),
        g_pos,
        jnp.zeros((1, 1, dim)),
        dmg.init_state(1, 1),
        None,
    )
    k_neg, d_neg = float(st_neg_ref["kappa"][0, 0]), float(st_neg_ref["d"][0, 0])
    k_pos, d_pos = float(st_pos_ref["kappa"][0, 0]), float(st_pos_ref["d"][0, 0])
    assert d_pos > d_neg + 0.25

    batches_st0 = []
    for b in xsp_0.batches:
        base_b = dmg.init_state(b.n_elements, b.n_quad_points)
        if b.is_cut and b.cut_quadrature is not None:
            vm = np.asarray(b.cut_quadrature.valid_mask, dtype=bool)
            ss = np.asarray(b.cut_quadrature.side_sign, dtype=np.float64)
            k_arr = np.where(~vm, kappa_0, np.where(ss < 0.0, k_neg, k_pos))
            d_arr = np.where(~vm, 0.0, np.where(ss < 0.0, d_neg, d_pos))
        else:
            phi_c = ls.evaluate_host(np.asarray(b.geometry.x_q, dtype=np.float64))
            k_arr = np.where(phi_c < 0.0, k_neg, k_pos)
            d_arr = np.where(phi_c < 0.0, d_neg, d_pos)
        batches_st0.append(
            {
                "kappa": jnp.asarray(k_arr, dtype=jnp.float64),
                "d": jnp.asarray(d_arr, dtype=jnp.float64),
            }
        )
        del base_b
    st0 = tuple(batches_st0) if xsp_0.is_mixed else batches_st0[0]

    # Project onto sub-refined `xsp_p1` on an oblique hyperplane (exact planar Omega^-/Omega^+ partition
    # at all subrefinement levels AND uneven subcell counts across elements so `~vm` padded slots exist!):
    ls_plane = HyperplaneLevelSet(
        point=[0.47, 0.51, 0.48][:dim],
        normal=[1.0, 0.37, 0.23][:dim],
    )
    xsp_p0 = XFEMSpace(
        mesh, n_components=dim, enrichments=[HeavisideEnrichment(ls_plane)], level_set=ls_plane, n_subrefinements=0
    )
    xsp_p1 = XFEMSpace(
        mesh, n_components=dim, enrichments=[HeavisideEnrichment(ls_plane)], level_set=ls_plane, n_subrefinements=1
    )
    st_p0_list = []
    for b in xsp_p0.batches:
        if b.is_cut and b.cut_quadrature is not None:
            vm = np.asarray(b.cut_quadrature.valid_mask, dtype=bool)
            ss = np.asarray(b.cut_quadrature.side_sign, dtype=np.float64)
            k_arr = np.where(~vm, kappa_0, np.where(ss < 0.0, k_neg, k_pos))
            d_arr = np.where(~vm, 0.0, np.where(ss < 0.0, d_neg, d_pos))
        else:
            phi_c = ls_plane.evaluate_host(np.asarray(b.geometry.x_q, dtype=np.float64))
            k_arr = np.where(phi_c < 0.0, k_neg, k_pos)
            d_arr = np.where(phi_c < 0.0, d_neg, d_pos)
        st_p0_list.append(
            {
                "kappa": jnp.asarray(k_arr, dtype=jnp.float64),
                "d": jnp.asarray(d_arr, dtype=jnp.float64),
            }
        )
    st_p0 = tuple(st_p0_list) if xsp_p0.is_mixed else st_p0_list[0]
    st_p1 = transfer_xfem_state(st_p0, xsp_p0, xsp_p1, dmg)

    saw_padded = False
    for b_idx, b in enumerate(xsp_p1.batches):
        st_b = _batch_state_for(st_p1, xsp_p1, b_idx)
        k_b = np.asarray(st_b["kappa"], dtype=np.float64)
        d_b = np.asarray(st_b["d"], dtype=np.float64)
        if b.is_cut and b.cut_quadrature is not None:
            vm = np.asarray(b.cut_quadrature.valid_mask, dtype=bool)
            ss = np.asarray(b.cut_quadrature.side_sign, dtype=np.float64)
            # Zero cross-interface smearing:
            np.testing.assert_allclose(k_b[vm & (ss < 0.0)], k_neg, rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(d_b[vm & (ss < 0.0)], d_neg, rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(k_b[vm & (ss > 0.0)], k_pos, rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(d_b[vm & (ss > 0.0)], d_pos, rtol=1e-13, atol=1e-14)
            # Padded slots MUST hold exact init_state baseline (`kappa_0`, `0.0`):
            if np.any(~vm):
                saw_padded = True
                np.testing.assert_allclose(k_b[~vm], kappa_0, rtol=0.0, atol=1e-15)
                np.testing.assert_allclose(d_b[~vm], 0.0, rtol=0.0, atol=1e-15)
    # Also ensure curved SphereLevelSet projection preserves global min/max bounds and padded slots:
    st1_curved = transfer_xfem_state(st0, xsp_0, xsp_1, dmg)
    for b_idx, b in enumerate(xsp_1.batches):
        if b.is_cut and b.cut_quadrature is not None:
            vm_c = np.asarray(b.cut_quadrature.valid_mask, dtype=bool)
            if np.any(~vm_c):
                saw_padded = True
                st_bc = _batch_state_for(st1_curved, xsp_1, b_idx)
                np.testing.assert_allclose(np.asarray(st_bc["kappa"])[~vm_c], kappa_0, rtol=0.0, atol=1e-15)
                np.testing.assert_allclose(np.asarray(st_bc["d"])[~vm_c], 0.0, rtol=0.0, atol=1e-15)
    assert saw_padded
    _, d_curv = _active_leaf_values(st1_curved, xsp_1, "d")
    assert float(np.min(d_curv)) >= d_neg - 1e-13 and float(np.max(d_curv)) <= d_pos + 1e-13


# ---------------------------------------------------------------------------
# 4. Multi-Step Nonlinear Equilibrium Convergence Across AMR & XFEM (2D & 3D)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
def test_r1_multistep_elastoplastic_amr_and_incremental_xfem_equilibrium_2d_3d(dim: int) -> None:
    """End-to-end multi-step nonlinear equilibrium verification in 2D and 3D:
    1. Load past yield -> h-refine -> p-refine -> load higher -> h-coarsen -> unload to zero traction,
       proving Newton convergence on every step AND permanent plastic strain retention!
    2. Stateful `IncrementalProblem`: uncut plastic solve -> `.enrich(...)` -> `.solve(...)` ->
       `.update_enrichment(...)` -> `.solve(...)` + `.reset_state()`.
    """
    macro = rectangle_quad(4, 2, degree=1) if dim == 2 else box_hex(3, 2, 1, degree=1)
    phys = OrthotropicPlasticity.isotropic(
        E=100e3, nu=0.30, sigma_y0=120.0, H_iso=4.0e3, dim=dim
    )

    def bcs_fn(m: Mesh):
        bcs = [
            DirichletBC.from_predicate(m, lambda x: np.isclose(x[:, 0], 0.0), value=0.0, component=0),
            DirichletBC.from_predicate(
                m, lambda x: np.isclose(x[:, 0], 0.0) & np.isclose(x[:, 1], 0.0), value=0.0, component=1
            ),
        ]
        if dim == 3:
            bcs.append(
                DirichletBC.from_predicate(m, lambda x: np.isclose(x[:, 2], 0.0), value=0.0, component=2)
            )
        return bcs

    traction_vec = [165.0, 0.0] if dim == 2 else [165.0, 0.0, 0.0]
    nbcs_fn = lambda m: [
        NeumannBC.on_boundary(m, lambda x: np.isclose(x[:, 0], 1.0), traction_vec)
    ]
    cfg = SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-11, nonlinear_max_iter=25)

    # --- Part A: Stateful IncrementalProblem across h-refine, p-refine, h-coarsen, and unloading ---
    am = AdaptiveMesh(macro)
    ip = IncrementalProblem(
        am,
        phys,
        dirichlet_bcs_fn=bcs_fn,
        neumann_bcs_fn=nbcs_fn,
    )
    assert ip.state is not None

    # Step 1: Yield specimen at load_scale = 1.0
    sol1 = ip.solve(cfg, load_scale=1.0)
    assert bool(sol1.solver_info.converged) and float(sol1.residual_norm) < 1e-8
    _, ep1 = _active_leaf_values(ip.state, ip.space, "epbar")
    assert float(np.max(ep1)) > 1e-4

    # Adapt 1: h-refine cell 0 + p-refine cell 1 -> solve higher load (load_scale = 1.2)
    ip.adapt(refine_cells=[0], p_changes={1: 2}, balance=True)
    sol2 = ip.solve(cfg, load_scale=1.2)
    assert bool(sol2.solver_info.converged) and float(sol2.residual_norm) < 1e-8
    _, ep2 = _active_leaf_values(ip.state, ip.space, "epbar")
    assert float(np.max(ep2)) > float(np.max(ep1))

    # Adapt 2: h-coarsen refined children back -> unload to zero external load (load_scale = 0.0)!
    lvl1_cells = np.where(am.leaf_levels > 0)[0]
    assert lvl1_cells.size > 0
    ip.adapt(coarsen_cells=lvl1_cells, balance=True)
    sol_unload = ip.solve(cfg, load_scale=0.0)
    assert bool(sol_unload.solver_info.converged) and float(sol_unload.residual_norm) < 1e-8
    # Because plastic strain was projected across refine + coarsen, residual permanent displacement u_x > 0!
    assert float(jnp.max(jnp.abs(sol_unload.u_flat))) > 1e-4

    # Verify reset_state() restores virgin state -> zero load gives u == 0!
    ip.reset_state()
    sol_virgin = ip.solve(cfg, load_scale=0.0)
    assert float(jnp.max(jnp.abs(sol_virgin.u_flat))) < 1e-13

    # --- Part B: Stateful IncrementalProblem across XFEM `.enrich(...)` -> `.update_enrichment(...)` ---
    ip_x = IncrementalProblem(
        macro,
        phys,
        dirichlet_bcs_fn=bcs_fn,
        neumann_bcs_fn=nbcs_fn,
    )
    sol_x0 = ip_x.solve(cfg, load_scale=1.05)
    assert bool(sol_x0.solver_info.converged)

    # Introduce crack up to x = 0.35 on y = 0.51 (avoids mesh grid lines):
    pt1 = [0.35, 0.51] if dim == 2 else [0.35, 0.51, 0.5]
    nrm = [0.0, 1.0] if dim == 2 else [0.0, 1.0, 0.0]
    tng = [1.0, 0.0] if dim == 2 else [1.0, 0.0, 0.0]
    ls1 = CrackLevelSet(point=pt1, normal=nrm, tangent=tng)
    ip_x.enrich([HeavisideEnrichment(ls1)], level_set=ls1)
    sol_x1 = ip_x.solve(cfg, load_scale=1.10)
    assert bool(sol_x1.solver_info.converged) and float(sol_x1.residual_norm) < 1e-8

    # Extend crack to x = 0.68 -> automatic side-aware XFEM state projection + Newton convergence:
    pt2 = [0.68, 0.51] if dim == 2 else [0.68, 0.51, 0.5]
    ls2 = CrackLevelSet(point=pt2, normal=nrm, tangent=tng)
    ip_x.update_enrichment([HeavisideEnrichment(ls2)], level_set=ls2)
    sol_x2 = ip_x.solve(cfg, load_scale=1.12)
    assert bool(sol_x2.solver_info.converged) and float(sol_x2.residual_norm) < 1e-8
    _, ep_x2 = _active_leaf_values(ip_x.state, ip_x.space, "epbar")
    assert float(np.min(ep_x2)) >= 0.0 and float(np.max(ep_x2)) > 1e-4

    # Also verify standalone `Problem` + `transfer_solution` + `transfer_state` workflow:
    am_std = AdaptiveMesh(macro)
    sp_a = FunctionSpace(am_std.mesh, n_components=dim, hierarchy=am_std)
    prob_a = Problem(sp_a, phys, dirichlet_bcs=bcs_fn(am_std.mesh), neumann_bcs=nbcs_fn(am_std.mesh))
    sol_a = prob_a.solve(cfg, load_scale=1.05)
    delta_std = am_std.adapt(refine_cells=[0], balance=True)
    sp_b = FunctionSpace(am_std.mesh, n_components=dim, hierarchy=am_std)
    prob_b = Problem(sp_b, phys, dirichlet_bcs=bcs_fn(am_std.mesh), neumann_bcs=nbcs_fn(am_std.mesh))
    u0_b = transfer_solution(sol_a.u_flat, sp_a, sp_b, delta_std, constraints=prob_b.constraint_system)
    st_b = transfer_state(sol_a.state, sp_a, sp_b, phys, delta_std)
    sol_b = prob_b.solve(cfg, u0=u0_b, state=st_b, load_scale=1.15)
    assert bool(sol_b.solver_info.converged) and float(sol_b.residual_norm) < 1e-8
