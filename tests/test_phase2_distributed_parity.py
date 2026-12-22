"""Black-box acceptance and regression tests for Phase 2 Distributed Parity (M3):
Verifies numerical agreement between single-process `femx` and multi-rank
`femx.distributed` (`InProcessCommGroup`) across 2D and 3D for:
- R1 (`transfer_distributed_state`, `DistributedAdaptiveProblem`, `DistributedIncrementalProblem`)
- R2 (`DistributedEvolvingCohesiveCrackProblem`, cross-rank cohesive crack propagation)
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
import femx.amr as fx_amr
import femx.distributed as fxd
import femx.xfem as fx_xfem
from femx.distributed.assembly import (
    adapt_physics_for_subdomain,
    init_subdomain_physics_state,
)
from femx.physics.composite_plasticity import TsaiWuPlasticity
from jetsci.distributed import InProcessCommGroup


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_polyline_crack_3d(
    origin: Sequence[float],
    normal: Sequence[float],
    e1: Sequence[float],
    front_uv: Sequence[tuple[float, float]],
):
    orig = np.asarray(origin, dtype=np.float64)
    nrm = np.asarray(normal, dtype=np.float64)
    nrm = nrm / np.linalg.norm(nrm)
    t1 = np.asarray(e1, dtype=np.float64)
    t1 = t1 - np.dot(t1, nrm) * nrm
    t1 = t1 / np.linalg.norm(t1)
    t2 = np.cross(nrm, t1)
    f_arr = np.asarray(front_uv, dtype=np.float64)

    cls3 = fx_xfem.EvolvingCrack3D
    sig = inspect.signature(cls3.__init__)
    pnames = {p.name for p in sig.parameters.values() if p.name != "self"}
    kwargs: dict[str, Any] = {}
    if "front_mode" in pnames:
        kwargs["front_mode"] = "polyline"
    for key in ("origin", "point", "x0", "center"):
        if key in pnames:
            kwargs[key] = orig
            break
    for key in ("normal", "plane_normal"):
        if key in pnames:
            kwargs[key] = nrm
            break
    for key in ("e1", "tangent", "propagation_dir"):
        if key in pnames:
            kwargs[key] = t1
            break
    for key in ("e2", "span_dir", "binormal"):
        if key in pnames:
            kwargs[key] = t2
            break
    for key in ("front_vertices", "front", "front_points", "front_uv", "vertices"):
        if key in pnames:
            kwargs[key] = f_arr
            break
    return cls3(**kwargs)


def _adapt_with_rebalance(dap: fxd.DistributedAdaptiveProblem, **kwargs: Any):
    sig = inspect.signature(dap.adapt)
    if "rebalance" in sig.parameters:
        kwargs["rebalance"] = True
    else:
        kwargs["repartition"] = True
    return dap.adapt(**kwargs)


def _make_dist_evolving_crack_problem(
    dd: Any,
    mesh: fx.Mesh,
    comm: Any,
    physics: fx.PhysicsModel,
    crack: Any,
    law: Any,
    propagation: Any,
    dirichlet_bcs: Sequence[fx.DirichletBC],
    neumann_bcs: Sequence[fx.NeumannBC],
):
    cls_d = fxd.DistributedEvolvingCohesiveCrackProblem
    sig = inspect.signature(cls_d.__init__)
    pnames = [p.name for p in sig.parameters.values() if p.name != "self"]
    kw: dict[str, Any] = {
        "propagation": propagation,
        "dirichlet_bcs": dirichlet_bcs,
        "neumann_bcs": neumann_bcs,
    }
    if "bcs_are_global" in pnames:
        kw["bcs_are_global"] = True
    if "global_mesh" in pnames:
        kw["global_mesh"] = mesh
    return cls_d(dd, comm, physics, crack, law, **kw)


def _extract_single_cell_scalars(
    state: Any,
    space: fx.FunctionSpace | fx_xfem.XFEMSpace,
    key: str,
) -> dict[int, np.ndarray]:
    """Map `global_cell_id -> active quadrature scalar values` on single-process `space`."""
    out: dict[int, np.ndarray] = {}
    for b_idx, batch in enumerate(space.batches):
        st_b = state[b_idx] if space.is_mixed else state
        arr = np.asarray(st_b[key], dtype=np.float64)
        cids = (
            batch.global_cell_indices
            if hasattr(batch, "global_cell_indices")
            else np.arange(batch.global_cell_offset, batch.global_cell_offset + batch.n_elements)
        )
        if getattr(batch, "is_cut", False) and batch.cut_quadrature is not None:
            vm = np.asarray(batch.cut_quadrature.valid_mask, dtype=bool)
            for e, gc in enumerate(cids.tolist()):
                out[int(gc)] = arr[e][vm[e]].copy()
        else:
            for e, gc in enumerate(cids.tolist()):
                out[int(gc)] = arr[e].copy()
    return out


def _extract_dist_cell_scalars(
    state_loc: Any,
    dspace: fxd.DistributedFunctionSpace,
    key: str,
) -> dict[int, np.ndarray]:
    """Map `global_cell_id -> active quadrature scalar values` on rank-local `dspace`."""
    ls = dspace.local_space
    sub = dspace.subdomain
    out: dict[int, np.ndarray] = {}
    for b_idx, batch in enumerate(ls.batches):
        if batch.n_elements == 0:
            continue
        st_b = state_loc[b_idx] if ls.is_mixed else state_loc
        arr = np.asarray(st_b[key], dtype=np.float64)
        loc_cids = (
            batch.global_cell_indices
            if hasattr(batch, "global_cell_indices")
            else np.arange(batch.global_cell_offset, batch.global_cell_offset + batch.n_elements)
        )
        if getattr(batch, "is_cut", False) and batch.cut_quadrature is not None:
            vm = np.asarray(batch.cut_quadrature.valid_mask, dtype=bool)
            for e, lc in enumerate(loc_cids.tolist()):
                gc = int(sub.global_cell_ids[int(lc)])
                out[gc] = arr[e][vm[e]].copy()
        else:
            for e, lc in enumerate(loc_cids.tolist()):
                gc = int(sub.global_cell_ids[int(lc)])
                out[gc] = arr[e].copy()
    return out


# ---------------------------------------------------------------------------
# 0. Top-Level & Subpackage Public Exports Verification
# ---------------------------------------------------------------------------


def test_phase2_public_exports_present_in_top_level_and_subpackages() -> None:
    expected_amr = ("transfer_state", "transfer_xfem_state")
    for sym in expected_amr:
        assert hasattr(fx_amr, sym) and sym in fx_amr.__all__
        assert hasattr(fx, sym) and sym in fx.__all__

    expected_xfem = (
        "EvolvingCrack2D",
        "EvolvingCrack3D",
        "CohesiveHeavisideEnrichment",
        "XFEMCohesiveContribution",
        "transfer_xfem_cohesive_state",
        "CrackPropagationConfig",
        "EvolvingCohesiveCrackProblem",
    )
    for sym in expected_xfem:
        assert hasattr(fx_xfem, sym) and sym in fx_xfem.__all__
        assert hasattr(fx, sym) and sym in fx.__all__

    expected_dist = (
        "transfer_distributed_state",
        "DistributedEvolvingCohesiveCrackProblem",
    )
    for sym in expected_dist:
        assert hasattr(fxd, sym) and sym in fxd.__all__
        assert hasattr(fx, sym) and sym in fx.__all__


# ---------------------------------------------------------------------------
# 1. `transfer_distributed_state` vs `transfer_state` Parity (< 1e-12) in 2D & 3D
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,mesh_fn,dim,n_ranks",
    [
        ("2d_quad_3ranks", lambda: fx.rectangle_quad(4, 3, degree=1), 2, 3),
        ("2d_tri_2ranks", lambda: fx.rectangle_tri(3, 3, degree=2), 2, 2),
        ("3d_hex_2ranks", lambda: fx.box_hex(3, 2, 1, degree=1), 3, 2),
        ("3d_tet_2ranks", lambda: fx.box_tet(2, 2, 1, degree=1), 3, 2),
    ],
)
def test_m3_transfer_distributed_state_amr_refine_p_coarsen_and_rebalance_parity(
    case_name: str,
    mesh_fn: Callable[[], fx.Mesh],
    dim: int,
    n_ranks: int,
) -> None:
    """Verify `transfer_distributed_state` matches single-process `transfer_state` to < 1e-12
    across h-refinement, p-refinement, h-coarsening, and `rebalance=True` rank migration!
    """
    macro = mesh_fn()
    phys = fx.OrthotropicPlasticity.isotropic(
        E=120e3, nu=0.30, sigma_y0=80.0, H_iso=3e3, dim=dim
    )
    fn_ep = lambda x: 0.015 + 0.025 * np.sin(np.pi * x[..., 0]) + 0.01 * x[..., -1]

    # Single-process reference trajectory: h+p refine -> h-coarsen:
    am_ref = fx.AdaptiveMesh(macro)
    sp_r0 = fx.FunctionSpace(am_ref.mesh, n_components=dim, hierarchy=am_ref)
    xq0 = np.asarray(sp_r0.batches[0].geometry.x_q, dtype=np.float64)
    ep0 = fn_ep(xq0)
    eps_p0 = np.zeros(ep0.shape + (6,), dtype=np.float64)
    eps_p0[..., 0], eps_p0[..., 1], eps_p0[..., 2] = ep0, -0.5 * ep0, -0.5 * ep0
    st_r0 = {
        "eps_p": jnp.asarray(eps_p0, dtype=jnp.float64),
        "epbar": jnp.asarray(ep0, dtype=jnp.float64),
    }

    p_chg = {1: 2} if macro.degree == 1 else {1: 3}
    delta_r1 = am_ref.adapt(refine_cells=[0, macro.n_cells - 1], p_changes=p_chg, balance=True)
    sp_r1 = fx.FunctionSpace(am_ref.mesh, n_components=dim, hierarchy=am_ref)
    st_r1 = fx_amr.transfer_state(st_r0, sp_r0, sp_r1, phys, delta_r1)
    ref_map_1 = _extract_single_cell_scalars(st_r1, sp_r1, "epbar")

    lvl1_r = np.where(am_ref.leaf_levels > 0)[0]
    delta_r2 = am_ref.adapt(coarsen_cells=lvl1_r, balance=True)
    sp_r2 = fx.FunctionSpace(am_ref.mesh, n_components=dim, hierarchy=am_ref)
    st_r2 = fx_amr.transfer_state(st_r1, sp_r1, sp_r2, phys, delta_r2)
    ref_map_2 = _extract_single_cell_scalars(st_r2, sp_r2, "epbar")

    # Distributed SPMD trajectory with deliberately skewed initial partition -> rebalance!
    group = InProcessCommGroup(size=n_ranks, cuda_aware=True)
    dd0 = fxd.decompose_mesh(macro, n_ranks, method="rcb")
    dd1_rebal = fxd.decompose_mesh(sp_r1.mesh, n_ranks, method="graph")
    dd2_rebal = fxd.decompose_mesh(sp_r2.mesh, n_ranks, method="rcb")

    def worker(comm):
        r = comm.rank
        am_d = fx.AdaptiveMesh(macro)
        sub0 = fxd.negotiate_subdomain_mesh(dd0.subdomain(r), comm)
        dsp0 = fxd.DistributedFunctionSpace(sub0, comm, n_components=dim, hierarchy=am_d)
        cids0 = sub0.global_cell_ids
        st_d0 = {
            "eps_p": st_r0["eps_p"][cids0],
            "epbar": st_r0["epbar"][cids0],
        }

        d_delta1 = am_d.adapt(refine_cells=[0, macro.n_cells - 1], p_changes=p_chg, balance=True)
        sub1 = fxd.negotiate_subdomain_mesh(dd1_rebal.subdomain(r), comm)
        quad_map1 = {
            (cb.cell_type, int(cb.degree)): fx.make_quadrature(cb.cell_type, 2 * int(cb.degree))
            for cb in am_d.mesh.cell_blocks
        }
        dsp1 = fxd.DistributedFunctionSpace(
            sub1,
            comm,
            n_components=dim,
            quadrature=quad_map1 if len(quad_map1) > 1 else next(iter(quad_map1.values())),
            hierarchy=am_d,
        )
        st_d1 = fxd.transfer_distributed_state(st_d0, dsp0, dsp1, phys, d_delta1)
        loc_map_1 = _extract_dist_cell_scalars(st_d1, dsp1, "epbar")

        lvl1_d = np.where(am_d.leaf_levels > 0)[0]
        d_delta2 = am_d.adapt(coarsen_cells=lvl1_d, balance=True)
        sub2 = fxd.negotiate_subdomain_mesh(dd2_rebal.subdomain(r), comm)
        quad_map2 = {
            (cb.cell_type, int(cb.degree)): fx.make_quadrature(cb.cell_type, 2 * int(cb.degree))
            for cb in am_d.mesh.cell_blocks
        }
        dsp2 = fxd.DistributedFunctionSpace(
            sub2,
            comm,
            n_components=dim,
            quadrature=quad_map2 if len(quad_map2) > 1 else next(iter(quad_map2.values())),
            hierarchy=am_d,
        )
        st_d2 = fxd.transfer_distributed_state(st_d1, dsp1, dsp2, phys, d_delta2)
        loc_map_2 = _extract_dist_cell_scalars(st_d2, dsp2, "epbar")
        return loc_map_1, loc_map_2

    res = group.run_spmd(worker)
    merged_1: dict[int, np.ndarray] = {}
    merged_2: dict[int, np.ndarray] = {}
    for m1, m2 in res:
        for gc, arr in m1.items():
            np.testing.assert_allclose(
                arr, ref_map_1[gc], rtol=1e-12, atol=1e-13, err_msg=f"{case_name} cell {gc} step 1"
            )
            merged_1[gc] = arr
        for gc, arr in m2.items():
            np.testing.assert_allclose(
                arr, ref_map_2[gc], rtol=1e-12, atol=1e-13, err_msg=f"{case_name} cell {gc} step 2"
            )
            merged_2[gc] = arr
    assert set(merged_1.keys()) == set(ref_map_1.keys())
    assert set(merged_2.keys()) == set(ref_map_2.keys())


def test_m3_region_physics_zero_cell_rank_and_uncut_vs_cut_xfem_rank_containers() -> None:
    """Verify two critical distributed edge-case invariants from SPEC.md Section 2.1:
    1. `RegionPhysics` where Rank 0 owns ZERO cells of region `'right'` and Rank 1 owns ZERO
       cells of region `'left'`: empty `(0, Q, ...)` leaves keep PyTree lockstep across ranks!
    2. `DistributedXFEMSpace` where Rank 1 is uncut (1-batch unwrapped dict!) and Rank 0 is
       cut (multi-batch tuple!): `transfer_distributed_state` matches `init_subdomain_physics_state`
       container types per rank and matches single-process `transfer_xfem_state` to < 1e-12!
    """
    # --- (A) RegionPhysics with 0-cell region per rank ---
    mesh_reg = fx.rectangle_quad(4, 2, degree=1).with_regions(
        {"left": lambda c: c[:, 0] < 0.5, "right": lambda c: c[:, 0] >= 0.5}
    )
    reg_phys = fx.RegionPhysics(
        mesh_reg,
        {
            "left": TsaiWuPlasticity.polymer_raghava(
                dim=2, E=3500.0, nu=0.35, sigmay_t=45.0, sigmay_c=75.0, H_iso=400.0, formulation="plane_strain"
            ),
            "right": fx.IsotropicContinuumDamage(
                E=5000.0, nu=0.28, kappa_0=1e-3, kappa_f=5e-2, dim=2, formulation="plane_strain"
            ),
        },
    )
    bcs_reg = [
        fx.DirichletBC.from_predicate(mesh_reg, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]),
        fx.DirichletBC.from_predicate(mesh_reg, lambda x: np.isclose(x[:, 0], 1.0), value=[0.02, 0.0]),
    ]
    prob_reg_ref = fx.Problem(fx.FunctionSpace(mesh_reg, n_components=2), reg_phys, dirichlet_bcs=bcs_reg)
    sol_reg_ref = prob_reg_ref.solve(fx.SolverConfig(method="direct", nonlinear_rtol=1e-10))

    am_reg_ref = fx.AdaptiveMesh(mesh_reg)
    sp_reg0 = fx.FunctionSpace(am_reg_ref.mesh, n_components=2, hierarchy=am_reg_ref)
    delta_reg = am_reg_ref.adapt(refine_cells=[0, mesh_reg.n_cells - 1], balance=True)
    sp_reg1 = fx.FunctionSpace(am_reg_ref.mesh, n_components=2, hierarchy=am_reg_ref)
    st_reg_ref1 = fx_amr.transfer_state(sol_reg_ref.state, sp_reg0, sp_reg1, reg_phys, delta_reg)
    prob_reg_ref1 = fx.Problem(
        sp_reg1,
        fx.RegionPhysics(am_reg_ref.mesh, reg_phys.regions),
        dirichlet_bcs=[
            fx.DirichletBC.from_predicate(am_reg_ref.mesh, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]),
            fx.DirichletBC.from_predicate(am_reg_ref.mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.025, 0.0]),
        ],
    )
    sol_reg_ref1 = prob_reg_ref1.solve(fx.SolverConfig(method="direct", nonlinear_rtol=1e-10), state=st_reg_ref1)

    # Partition strictly by x < 0.5 (Rank 0 = ONLY 'left') vs x >= 0.5 (Rank 1 = ONLY 'right')!
    c_owner0 = np.where(mesh_reg.cell_centroids()[:, 0] < 0.5, 0, 1).astype(np.int32)
    subs_reg0 = fxd.subdomains_from_cell_partition(mesh_reg, c_owner0, n_parts=2)
    c_owner1 = np.where(am_reg_ref.mesh.cell_centroids()[:, 0] < 0.5, 0, 1).astype(np.int32)
    subs_reg1 = fxd.subdomains_from_cell_partition(am_reg_ref.mesh, c_owner1, n_parts=2)

    group = InProcessCommGroup(size=2, cuda_aware=True)
    dcfg = fxd.DistributedSolverConfig(
        backend="jax",
        method="gmres",
        preconditioner="block_jacobi",
        rtol=1e-10,
        atol=1e-12,
        nonlinear_rtol=1e-9,
        nonlinear_atol=1e-10,
    )

    def worker_reg(comm):
        r = comm.rank
        am_d = fx.AdaptiveMesh(mesh_reg)
        sub0 = fxd.negotiate_subdomain_mesh(subs_reg0[r], comm)
        dsp0 = fxd.DistributedFunctionSpace(sub0, comm, n_components=2, hierarchy=am_d)
        dp0 = fxd.DistributedProblem(dsp0, reg_phys, dirichlet_bcs=bcs_reg, bcs_are_global=True)
        dsol0 = dp0.solve(dcfg)

        d_delta = am_d.adapt(refine_cells=[0, mesh_reg.n_cells - 1], balance=True)
        sub1 = fxd.negotiate_subdomain_mesh(subs_reg1[r], comm)
        dsp1 = fxd.DistributedFunctionSpace(sub1, comm, n_components=2, hierarchy=am_d)
        reg_phys1 = fx.RegionPhysics(am_d.mesh, reg_phys.regions)
        st_d1 = fxd.transfer_distributed_state(dsol0.state, dsp0, dsp1, reg_phys1, d_delta)

        # Verify empty region leaves are stateful dicts (NOT None!), matching `init_subdomain_physics_state`:
        sub_phys1 = adapt_physics_for_subdomain(reg_phys1, dsp1)
        expected_init = init_subdomain_physics_state(dsp1, sub_phys1)
        assert jax.tree_util.tree_structure(st_d1) == jax.tree_util.tree_structure(expected_init)

        dp1 = fxd.DistributedProblem(
            dsp1,
            reg_phys1,
            dirichlet_bcs=[
                fx.DirichletBC.from_predicate(am_d.mesh, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]),
                fx.DirichletBC.from_predicate(am_d.mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.025, 0.0]),
            ],
            bcs_are_global=True,
        )
        dsol1 = dp1.solve(dcfg, state=st_d1)
        return np.asarray(dsol1.gather_u_flat())

    for u_dist in group.run_spmd(worker_reg):
        np.testing.assert_allclose(u_dist, np.asarray(sol_reg_ref1.u_flat), rtol=1e-7, atol=1e-8)

    # --- (B) DistributedXFEMSpace: 1-batch uncut Rank 1 + multi-batch cut Rank 0 -> cross-rank advance ---
    mesh_x = fx.rectangle_quad(6, 3, degree=1)
    phys_x = fx.OrthotropicPlasticity.isotropic(E=100e3, nu=0.3, sigma_y0=80.0, H_iso=2e3, dim=2)
    ls_r0_only = fx.CrackLevelSet(point=[0.31, 0.513], normal=[0.0, 1.0], tangent=[1.0, 0.0])
    ls_cross = fx.CrackLevelSet(point=[0.74, 0.513], normal=[0.0, 1.0], tangent=[1.0, 0.0])

    xsp_ref0 = fx_xfem.XFEMSpace(
        mesh_x, n_components=2, enrichments=[fx.HeavisideEnrichment(ls_r0_only)], level_set=ls_r0_only
    )
    xsp_ref1 = fx_xfem.XFEMSpace(
        mesh_x, n_components=2, enrichments=[fx.HeavisideEnrichment(ls_cross)], level_set=ls_cross
    )
    # Populate spatially varying plastic state on `xsp_ref0`:
    st_x_ref0_list = []
    for b in xsp_ref0.batches:
        xq = np.asarray(b.geometry.x_q, dtype=np.float64)
        ep = 0.02 + 0.01 * xq[..., 0]
        if b.is_cut and b.cut_quadrature is not None:
            vm = np.asarray(b.cut_quadrature.valid_mask, dtype=bool)
            ep = np.where(vm, ep, 0.0)
        eps_p = np.zeros(ep.shape + (6,), dtype=np.float64)
        eps_p[..., 0], eps_p[..., 1] = ep, -ep
        st_x_ref0_list.append({"eps_p": jnp.asarray(eps_p), "epbar": jnp.asarray(ep)})
    st_x_ref0 = tuple(st_x_ref0_list)
    st_x_ref1 = fx_amr.transfer_xfem_state(st_x_ref0, xsp_ref0, xsp_ref1, phys_x)
    ref_x1_map = _extract_single_cell_scalars(st_x_ref1, xsp_ref1, "epbar")

    # Partition strictly at x = 0.5 so Rank 1 has ZERO cut/enriched cells under `ls_r0_only`!
    cx_owner = np.where(mesh_x.cell_centroids()[:, 0] < 0.5, 0, 1).astype(np.int32)
    subs_x = fxd.subdomains_from_cell_partition(mesh_x, cx_owner, n_parts=2)

    def worker_xfem(comm):
        r = comm.rank
        sub = fxd.negotiate_subdomain_mesh(subs_x[r], comm)
        dxsp0 = fxd.DistributedXFEMSpace(
            sub, comm, n_components=2, enrichments=[fx.HeavisideEnrichment(ls_r0_only)], level_set=ls_r0_only
        )
        # Verify Rank 1 is uncut 1-batch (`is_mixed == False`) while Rank 0 is multi-batch (`is_mixed == True`)!
        if r == 1:
            assert not dxsp0.local_space.is_mixed and len(dxsp0.local_space.batches) == 1
        else:
            assert dxsp0.local_space.is_mixed

        # Build initial rank-local state matching `init_subdomain_physics_state`:
        loc_list0 = []
        for b in dxsp0.local_space.batches:
            xq = np.asarray(b.geometry.x_q, dtype=np.float64)
            ep = 0.02 + 0.01 * xq[..., 0]
            if getattr(b, "is_cut", False) and b.cut_quadrature is not None:
                vm = np.asarray(b.cut_quadrature.valid_mask, dtype=bool)
                ep = np.where(vm, ep, 0.0)
            eps_p = np.zeros(ep.shape + (6,), dtype=np.float64)
            eps_p[..., 0], eps_p[..., 1] = ep, -ep
            loc_list0.append({"eps_p": jnp.asarray(eps_p), "epbar": jnp.asarray(ep)})
        st_loc0 = tuple(loc_list0) if dxsp0.local_space.is_mixed else loc_list0[0]
        assert isinstance(st_loc0, dict if r == 1 else tuple)

        # First test transferring onto another space where Rank 1 stays 1-batch uncut:
        ls_r0_step = fx.CrackLevelSet(point=[0.36, 0.513], normal=[0.0, 1.0], tangent=[1.0, 0.0])
        dxsp_mid = fxd.DistributedXFEMSpace(
            sub, comm, n_components=2, enrichments=[fx.HeavisideEnrichment(ls_r0_step)], level_set=ls_r0_step
        )
        st_loc_mid = fxd.transfer_distributed_state(st_loc0, dxsp0, dxsp_mid, phys_x)
        if r == 1:
            assert isinstance(st_loc_mid, dict), f"Uncut 1-batch rank state must be unwrapped dict, got {type(st_loc_mid)}"

        # Now advance crack across x = 0.5 into Rank 1 (`dxsp1`):
        dxsp1 = fxd.DistributedXFEMSpace(
            sub, comm, n_components=2, enrichments=[fx.HeavisideEnrichment(ls_cross)], level_set=ls_cross
        )
        st_loc1 = fxd.transfer_distributed_state(st_loc0, dxsp0, dxsp1, phys_x)
        return _extract_dist_cell_scalars(st_loc1, dxsp1, "epbar")

    for loc_x1 in group.run_spmd(worker_xfem):
        for gc, arr in loc_x1.items():
            np.testing.assert_allclose(arr, ref_x1_map[gc], rtol=1e-12, atol=1e-13)


# ---------------------------------------------------------------------------
# 2. Multi-Step Nonlinear Equilibrium Parity (`DistributedAdaptiveProblem` & `DistributedIncrementalProblem`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim,macro_fn,n_ranks",
    [
        (2, lambda: fx.rectangle_quad(4, 2, degree=1), 3),
        (3, lambda: fx.box_hex(3, 2, 1, degree=1), 2),
    ],
)
def test_m3_distributed_adaptive_and_incremental_nonlinear_equilibrium_parity_2d_3d(
    dim: int,
    macro_fn: Callable[[], fx.Mesh],
    n_ranks: int,
) -> None:
    """Verify multi-step nonlinear elastoplastic equilibrium agreement (<= 1e-7) between
    single-process `IncrementalProblem` and multi-rank `DistributedAdaptiveProblem` +
    `DistributedIncrementalProblem` across AMR (refine + rebalance + coarsen + unload) and XFEM.
    """
    macro = macro_fn()
    phys = fx.OrthotropicPlasticity.isotropic(
        E=100e3, nu=0.30, sigma_y0=120.0, H_iso=4.0e3, dim=dim
    )

    def bcs_fn(m: fx.Mesh):
        bcs = [
            fx.DirichletBC.from_predicate(m, lambda x: np.isclose(x[:, 0], 0.0), value=0.0, component=0),
            fx.DirichletBC.from_predicate(
                m, lambda x: np.isclose(x[:, 0], 0.0) & np.isclose(x[:, 1], 0.0), value=0.0, component=1
            ),
        ]
        if dim == 3:
            bcs.append(
                fx.DirichletBC.from_predicate(m, lambda x: np.isclose(x[:, 2], 0.0), value=0.0, component=2)
            )
        return bcs

    trac = [165.0, 0.0] if dim == 2 else [165.0, 0.0, 0.0]
    nbcs_fn = lambda m: [fx.NeumannBC.on_boundary(m, lambda x: np.isclose(x[:, 0], 1.0), trac)]
    cfg_ref = fx.SolverConfig(method="direct", nonlinear_rtol=1e-10, nonlinear_atol=1e-11)

    # --- Single-process AMR reference (`IncrementalProblem`) ---
    am_ref = fx.AdaptiveMesh(macro)
    ip_ref = fx.IncrementalProblem(am_ref, phys, dirichlet_bcs_fn=bcs_fn, neumann_bcs_fn=nbcs_fn)
    sol_r0 = ip_ref.solve(cfg_ref, load_scale=1.0)
    ip_ref.adapt(refine_cells=[0], balance=True)
    sol_r1 = ip_ref.solve(cfg_ref, load_scale=1.18)
    lvl1_ref = np.where(am_ref.leaf_levels > 0)[0]
    ip_ref.adapt(coarsen_cells=lvl1_ref, balance=True)
    sol_r2_unload = ip_ref.solve(cfg_ref, load_scale=0.0)

    # --- Single-process XFEM reference (`IncrementalProblem`) ---
    ip_x_ref = fx.IncrementalProblem(macro, phys, dirichlet_bcs_fn=bcs_fn, neumann_bcs_fn=nbcs_fn)
    _ = ip_x_ref.solve(cfg_ref, load_scale=1.02)
    pt1 = [0.35, 0.51] if dim == 2 else [0.35, 0.51, 0.5]
    pt2 = [0.68, 0.51] if dim == 2 else [0.68, 0.51, 0.5]
    nrm = [0.0, 1.0] if dim == 2 else [0.0, 1.0, 0.0]
    tng = [1.0, 0.0] if dim == 2 else [1.0, 0.0, 0.0]
    ls1 = fx.CrackLevelSet(point=pt1, normal=nrm, tangent=tng)
    ls2 = fx.CrackLevelSet(point=pt2, normal=nrm, tangent=tng)
    ip_x_ref.enrich([fx.HeavisideEnrichment(ls1)], level_set=ls1)
    sol_xr1 = ip_x_ref.solve(cfg_ref, load_scale=1.08)
    ip_x_ref.update_enrichment([fx.HeavisideEnrichment(ls2)], level_set=ls2)
    sol_xr2 = ip_x_ref.solve(cfg_ref, load_scale=1.12)

    # --- Multi-rank distributed execution ---
    prob_init = fx.Problem(
        fx.FunctionSpace(macro, n_components=dim),
        phys,
        dirichlet_bcs=bcs_fn(macro),
        neumann_bcs=nbcs_fn(macro),
    )
    dd = fxd.decompose_mesh(macro, n_ranks, method="rcb")
    group = InProcessCommGroup(size=n_ranks, cuda_aware=True)
    dcfg = fxd.DistributedSolverConfig(
        backend="jax",
        method="gmres",
        preconditioner="ras",
        rtol=1e-11,
        atol=1e-13,
        max_iter=500,
        nonlinear_rtol=1e-10,
        nonlinear_atol=1e-11,
    )

    def worker(comm):
        # 1. `DistributedAdaptiveProblem` across yield -> refine + rebalance -> load -> coarsen -> unload:
        am_d = fx.AdaptiveMesh(macro)
        dap = fxd.DistributedAdaptiveProblem(
            am_d,
            phys,
            comm=comm,
            dirichlet_bcs=bcs_fn(macro),
            neumann_bcs=nbcs_fn(macro),
        )
        dsol0 = dap.solve(dcfg, load_scale=1.0)
        _, u_tr1 = _adapt_with_rebalance(dap, refine_cells=[0], solution=dsol0, balance=True)
        dsol1 = dap.solve(dcfg, u0=u_tr1, load_scale=1.18)
        lvl1_d = np.where(am_d.leaf_levels > 0)[0]
        _, u_tr2 = _adapt_with_rebalance(dap, coarsen_cells=lvl1_d, solution=dsol1, balance=True)
        dsol2_unload = dap.solve(dcfg, u0=u_tr2, load_scale=0.0)

        # 2. `DistributedIncrementalProblem` across uncut yield -> enrich -> update_enrichment:
        dinc = fxd.DistributedIncrementalProblem.from_problem(prob_init, comm=comm, decomposition=dd)
        _ = dinc.solve(dcfg, load_scale=1.02)
        dinc.enrich([fx.HeavisideEnrichment(ls1)], level_set=ls1)
        dx1 = dinc.solve(dcfg, load_scale=1.08)
        dinc.update_enrichment([fx.HeavisideEnrichment(ls2)], level_set=ls2)
        dx2 = dinc.solve(dcfg, load_scale=1.12)

        return (
            np.asarray(dsol0.gather_u_flat()),
            np.asarray(dsol1.gather_u_flat()),
            np.asarray(dsol2_unload.gather_u_flat()),
            np.asarray(dx1.gather_u_flat()),
            np.asarray(dx2.gather_u_flat()),
        )

    for u0, u1, u2_un, ux1, ux2 in group.run_spmd(worker):
        np.testing.assert_allclose(u0, np.asarray(sol_r0.u_flat), rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(u1, np.asarray(sol_r1.u_flat), rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(u2_un, np.asarray(sol_r2_unload.u_flat), rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(ux1, np.asarray(sol_xr1.u_flat), rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(ux2, np.asarray(sol_xr2.u_flat), rtol=1e-7, atol=1e-8)


# ---------------------------------------------------------------------------
# 3. Distributed Evolving Cohesive XFEM Crack Parity in 2D & 3D (Cross-Rank Growth!)
# ---------------------------------------------------------------------------


def test_m3_2d_distributed_evolving_cohesive_crack_cross_rank_parity() -> None:
    """Verify 2D `DistributedEvolvingCohesiveCrackProblem` matches single-process
    `EvolvingCohesiveCrackProblem` across:
    - Rank 1 starting with ZERO cut elements (`SubdomainXFEMCohesiveContribution` 0-cut lockstep),
    - Stationary sub-threshold step (`delta_front < delta_crit`),
    - Two propagation steps crossing the Rank 0 -> Rank 1 partition boundary (`x = 0.5`),
    - Stateful elastoplastic bulk (`OrthotropicPlasticity`) history projection!
    """
    mesh = fx.rectangle_quad(6, 4, degree=1)
    phys = fx.OrthotropicPlasticity.isotropic(
        E=1200.0, nu=0.28, sigma_y0=22.0, H_iso=250.0, dim=2
    )
    law = fx.BilinearCohesiveLaw(
        K_n=2.0e4, K_t=2.0e4, sigma_max=10.0, tau_max=12.0, G_Ic=0.25, G_IIc=0.35, dim=2
    )
    # Initial crack ends at x = 0.34 (< 0.5, strictly inside Rank 0!):
    crack0 = fx_xfem.EvolvingCrack2D([[-0.02, 0.513], [0.34, 0.513]], is_open_start=True)
    prop = fx_xfem.CrackPropagationConfig(
        opening_threshold=5.0e-4,
        extension_length=0.20,
        direction_mode="coplanar",
        max_extensions_per_step=1,
    )
    bcs = [fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.0, 0.0])]
    nbcs = [
        fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 1], 1.0), [0.0, 14.5]),
        fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 1], 0.0), [0.0, -14.5]),
    ]
    scales = [0.015, 1.05, 1.35]

    # Single-process reference:
    prob_ref = fx_xfem.EvolvingCohesiveCrackProblem(
        mesh, phys, crack0, law, propagation=prop, dirichlet_bcs=bcs, neumann_bcs=nbcs
    )
    cfg_ref = fx.SolverConfig(
        method="direct", line_search=True, nonlinear_max_iter=30, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
    )
    ref_steps = prob_ref.solve_load_steps(scales, solver=cfg_ref)
    assert ref_steps[0].crack_extended is False
    assert any(s.crack_extended for s in ref_steps[1:])
    probe = np.column_stack([np.linspace(0.0, 1.0, 20), np.full(20, 0.513)])
    psi_ref_steps = [s.crack.evaluate_front_host(probe) for s in ref_steps]
    # Confirm crack crossed x = 0.5 partition boundary!
    assert float(ref_steps[-1].crack.evaluate_front_host(np.array([[0.52, 0.513]]))[0]) < -0.01

    # Partition strictly along x = 0.5 into 2 ranks so Rank 1 initially has 0 cut elements!
    c_owner = np.where(mesh.cell_centroids()[:, 0] < 0.5, 0, 1).astype(np.int32)
    subs = fxd.subdomains_from_cell_partition(mesh, c_owner, n_parts=2)
    dd = fxd.DomainDecomposition(
        subdomains=tuple(subs),
        cell_owner=c_owner,
        vertex_owner=subs[0].vertex_owner,
    )
    group = InProcessCommGroup(size=2, cuda_aware=True)
    dcfg = fxd.DistributedSolverConfig(
        backend="jax",
        method="gmres",
        preconditioner="block_jacobi",
        rtol=1e-11,
        atol=1e-13,
        max_iter=600,
        line_search=True,
        nonlinear_max_iter=30,
        nonlinear_rtol=1e-9,
        nonlinear_atol=1e-10,
    )

    def worker(comm):
        dprob = _make_dist_evolving_crack_problem(
            dd, mesh, comm, phys, crack0, law, prop, bcs, nbcs
        )
        d_steps = dprob.solve_load_steps(scales, solver=dcfg)
        return (
            [bool(s.crack_extended) for s in d_steps],
            [s.crack.evaluate_front_host(probe) for s in d_steps],
            [np.asarray(s.solution.gather_u_flat()) for s in d_steps],
            int(dprob.space.n_dofs_global),
        )

    rank_outputs = group.run_spmd(worker)
    # Verify bit-for-bit lockstep of crack front across Rank 0 and Rank 1:
    for step_i in range(len(scales)):
        np.testing.assert_array_equal(rank_outputs[0][1][step_i], rank_outputs[1][1][step_i])

    for ext_flags, psi_list, u_list, ndofs_fin in rank_outputs:
        assert ext_flags == [bool(s.crack_extended) for s in ref_steps]
        assert ndofs_fin == prob_ref.space.n_dofs
        for step_i in range(len(scales)):
            np.testing.assert_allclose(psi_list[step_i], psi_ref_steps[step_i], rtol=1e-7, atol=1e-8)
            np.testing.assert_allclose(
                u_list[step_i], np.asarray(ref_steps[step_i].solution.u_flat), rtol=1e-7, atol=1e-8
            )


def test_m3_3d_distributed_evolving_cohesive_crack_cross_rank_parity() -> None:
    """Verify 3D `DistributedEvolvingCohesiveCrackProblem` matches single-process
    `EvolvingCohesiveCrackProblem` across stationary step + cross-rank 3D front propagation!
    """
    mesh = fx.box_hex(4, 2, 2, degree=1)
    phys = fx.LinearElasticity(E=1000.0, nu=0.25, dim=3, formulation="3d")
    law = fx.BilinearCohesiveLaw(
        K_n=2.0e4, K_t=2.0e4, sigma_max=10.0, tau_max=12.0, G_Ic=0.25, G_IIc=0.35, dim=3
    )
    crack3_0 = _make_polyline_crack_3d(
        origin=[0.0, 0.0, 0.513],
        normal=[0.0, 0.0, 1.0],
        e1=[1.0, 0.0, 0.0],
        front_uv=[(0.42, -0.1), (0.42, 0.5), (0.42, 1.1)],
    )
    prop3 = fx_xfem.CrackPropagationConfig(
        opening_threshold=5.0e-4,
        extension_length=0.26,
        max_extensions_per_step=1,
    )
    bcs3 = [fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.0, 0.0, 0.0])]
    nbcs3 = [
        fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 2], 1.0), [0.0, 0.0, 16.0]),
        fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 2], 0.0), [0.0, 0.0, -16.0]),
    ]
    scales3 = [0.015, 1.22]

    prob3_ref = fx_xfem.EvolvingCohesiveCrackProblem(
        mesh, phys, crack3_0, law, propagation=prop3, dirichlet_bcs=bcs3, neumann_bcs=nbcs3
    )
    cfg3_ref = fx.SolverConfig(
        method="direct", line_search=True, nonlinear_max_iter=30, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
    )
    ref3_steps = prob3_ref.solve_load_steps(scales3, solver=cfg3_ref)
    assert ref3_steps[0].crack_extended is False
    assert ref3_steps[1].crack_extended is True

    probe3 = np.array([[0.25, 0.5, 0.513], [0.55, 0.5, 0.513], [0.75, 0.5, 0.513]], dtype=np.float64)
    psi3_ref = [s.crack.evaluate_front_host(probe3) for s in ref3_steps]

    # Partition strictly at x = 0.5 so Rank 1 initially has 0 cut elements, then receives the propagating 3D front!
    c_owner3 = np.where(mesh.cell_centroids()[:, 0] < 0.5, 0, 1).astype(np.int32)
    subs3 = fxd.subdomains_from_cell_partition(mesh, c_owner3, n_parts=2)
    dd3 = fxd.DomainDecomposition(
        subdomains=tuple(subs3),
        cell_owner=c_owner3,
        vertex_owner=subs3[0].vertex_owner,
    )
    group3 = InProcessCommGroup(size=2, cuda_aware=True)
    dcfg3 = fxd.DistributedSolverConfig(
        backend="jax",
        method="gmres",
        preconditioner="block_jacobi",
        rtol=1e-11,
        atol=1e-13,
        max_iter=600,
        line_search=True,
        nonlinear_max_iter=30,
        nonlinear_rtol=1e-9,
        nonlinear_atol=1e-10,
    )

    def worker3(comm):
        dprob3 = _make_dist_evolving_crack_problem(
            dd3, mesh, comm, phys, crack3_0, law, prop3, bcs3, nbcs3
        )
        d3_steps = dprob3.solve_load_steps(scales3, solver=dcfg3)
        return (
            [bool(s.crack_extended) for s in d3_steps],
            [s.crack.evaluate_front_host(probe3) for s in d3_steps],
            [np.asarray(s.solution.gather_u_flat()) for s in d3_steps],
            int(dprob3.space.n_dofs_global),
        )

    out3 = group3.run_spmd(worker3)
    np.testing.assert_array_equal(out3[0][1][1], out3[1][1][1])
    for ext_flags, psi_list, u_list, ndofs_fin in out3:
        assert ext_flags == [False, True]
        assert ndofs_fin == prob3_ref.space.n_dofs
        for step_i in range(len(scales3)):
            np.testing.assert_allclose(psi_list[step_i], psi3_ref[step_i], rtol=1e-7, atol=1e-8)
            np.testing.assert_allclose(
                u_list[step_i], np.asarray(ref3_steps[step_i].solution.u_flat), rtol=1e-7, atol=1e-8
            )


def test_m3_cohesive_state_lockstep_global_cells_and_resolve_contrib_states() -> None:
    """Regression check (Reviewer Shard 3):
    1. `transfer_distributed_xfem_cohesive_state` preserves aligned 0-cut lockstep slots
       (`law.init_state(0, 1)`) on 0-cut ranks AND respects global cell IDs (`cells_are_global=True` /
       global `XFEMCohesiveContribution` as in `DistributedXFEMProblem.from_problem`, even on Rank 1
       where `g_cell >= sub.mesh.n_cells`).
    2. `DistributedXFEMProblem._resolve_contrib_states` handles both `n_c == 0` (`[()]`) and
       multi-contribution `len(raw_list) >= 2` (`sum(_aligned_raw_slot_counts) >= 2`) in lockstep.
    """
    mesh = fx.rectangle_quad(6, 4, degree=1)
    phys = fx.LinearElasticity(E=1000.0, nu=0.25, dim=2, formulation="plane_strain")
    law = fx.BilinearCohesiveLaw(
        K_n=2.0e4, K_t=2.0e4, sigma_max=10.0, tau_max=12.0, G_Ic=0.25, G_IIc=0.35, dim=2
    )
    bcs = [fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.0, 0.0])]

    # Partition strictly at x = 0.5: Rank 0 owns cells with x < 0.5, Rank 1 owns cells with x >= 0.5!
    c_owner = np.where(mesh.cell_centroids()[:, 0] < 0.5, 0, 1).astype(np.int32)
    subs = fxd.subdomains_from_cell_partition(mesh, c_owner, n_parts=2)
    dd = fxd.DomainDecomposition(
        subdomains=tuple(subs),
        cell_owner=c_owner,
        vertex_owner=subs[0].vertex_owner,
    )

    # Global crack on RIGHT side (x in [0.64, 1.02], strictly inside Rank 1 where global_cell_ids >= 12 > sub1.n_cells=12!):
    crack_r1_0 = fx_xfem.EvolvingCrack2D([[1.02, 0.513], [0.64, 0.513]], is_open_start=True)
    crack_r1_1 = fx_xfem.EvolvingCrack2D([[1.02, 0.513], [0.54, 0.513]], is_open_start=True)
    xsp_g0 = fx_xfem.XFEMSpace(
        mesh, n_components=2, enrichments=[fx_xfem.CohesiveHeavisideEnrichment(crack_r1_0)], level_set=crack_r1_0
    )
    xsp_g1 = fx_xfem.XFEMSpace(
        mesh, n_components=2, enrichments=[fx_xfem.CohesiveHeavisideEnrichment(crack_r1_1)], level_set=crack_r1_1
    )
    coh_g0 = fx_xfem.XFEMCohesiveContribution(xsp_g0, law, crack_level_set=crack_r1_0)
    coh_g1 = fx_xfem.XFEMCohesiveContribution(xsp_g1, law, crack_level_set=crack_r1_1)
    # Seed non-zero damage (`0.65`) on `coh_g0`:
    st_g0 = tuple(
        {
            "kappa": jnp.where(sc.batch.cut_quadrature.interface.valid_mask, 0.012, 0.0),
            "damage": jnp.where(sc.batch.cut_quadrature.interface.valid_mask, 0.65, 0.0),
        }
        for sc in coh_g0.to_batch_contributions()
    )
    st_g1_ref = fx_xfem.transfer_xfem_cohesive_state(st_g0, coh_g0, coh_g1)
    prob_g0 = fx_xfem.XFEMProblem(xsp_g0, phys, dirichlet_bcs=bcs, contributions=[coh_g0])
    prob_g1 = fx_xfem.XFEMProblem(xsp_g1, phys, dirichlet_bcs=bcs, contributions=[coh_g1])

    # Uncut exterior level set (`y = 5.0` outside `[0, 1]^2` -> 0 cut batches, `n_c == 0`!):
    ls_outside = fx.HyperplaneLevelSet(point=[0.0, 5.0], normal=[0.0, 1.0])
    # Second interior interface on x = 0.25 for multi-contribution test (`sum(_aligned_raw_slot_counts) >= 2`):
    ls_jump = fx.HyperplaneLevelSet(point=[0.25, 0.0], normal=[1.0, 0.0])

    group = InProcessCommGroup(size=2, cuda_aware=True)

    def worker(comm):
        r = comm.rank
        sub = fxd.negotiate_subdomain_mesh(dd.subdomain(r), comm)

        # (A) `from_problem` with global `coh_g0` -> `coh_g1` where Rank 0 has ZERO cut cells and
        # Rank 1 owns global cell IDs >= sub.mesh.n_cells (`cells_are_global=True`):
        dp0 = fxd.DistributedXFEMProblem.from_problem(prob_g0, comm=comm, decomposition=dd)
        dp1 = fxd.DistributedXFEMProblem.from_problem(prob_g1, comm=comm, decomposition=dd)
        cst0_init = dp0._resolve_contrib_states([st_g0])
        cst1_init = dp1.init_contrib_states()

        cst_proj = fxd.transfer_distributed_xfem_cohesive_state(
            cst0_init,
            dp0.space,
            dp0._adapted_contributions,
            dp1.space,
            dp1._adapted_contributions,
        )
        # Rank 0 (0-cut rank!) MUST preserve aligned `(0, 1)` lockstep slots matching `dp1.init_contrib_states()`:
        assert len(cst_proj) == len(cst1_init) > 0
        assert jax.tree_util.tree_structure(cst_proj) == jax.tree_util.tree_structure(cst1_init)
        if r == 0:
            for slot_st in cst_proj:
                assert slot_st["damage"].shape == (0, 1)

        # Also test direct global `coh_g0` / `coh_g1` transfer (`cells_are_global=True` if accepted or auto-detected):
        tr_sig = inspect.signature(fxd.transfer_distributed_xfem_cohesive_state)
        tr_kw = {"cells_are_global": True} if "cells_are_global" in tr_sig.parameters else {}
        st_g1_dist = fxd.transfer_distributed_xfem_cohesive_state(
            st_g0, dp0.space, coh_g0, dp1.space, coh_g1, **tr_kw
        )
        assert len(st_g1_dist) == len(st_g1_ref)
        for s_d, s_r in zip(st_g1_dist, st_g1_ref):
            np.testing.assert_allclose(np.asarray(s_d["damage"]), np.asarray(s_r["damage"]), rtol=1e-12, atol=1e-13)

        # (B) `_resolve_contrib_states` when `n_c == 0` with `[()]`:
        dxsp_out = fxd.DistributedXFEMSpace(
            sub, comm, n_components=2, enrichments=[fx.HeavisideEnrichment(ls_outside)], level_set=ls_outside
        )
        coh_empty = fx_xfem.XFEMCohesiveContribution(dxsp_out.local_space, law, crack_level_set=ls_outside)
        assert coh_empty.init_state() == ()
        dp_empty = fxd.DistributedXFEMProblem(
            dxsp_out, phys, dirichlet_bcs=bcs, contributions=[coh_empty], bcs_are_global=True
        )
        assert len(dp_empty._adapted_contributions) == 0
        assert dp_empty._resolve_contrib_states([()]) == ()
        assert dp_empty._resolve_contrib_states(()) == ()

        # (C) `_resolve_contrib_states` with >= 2 contributions (`len(raw_list) == sum(_aligned_raw_slot_counts) >= 2`):
        dxsp_multi = fxd.DistributedXFEMSpace(
            sub,
            comm,
            n_components=2,
            enrichments=[fx_xfem.CohesiveHeavisideEnrichment(crack_r1_0), fx.HeavisideEnrichment(ls_jump)],
            level_set=[crack_r1_0, ls_jump],
        )
        coh_m1 = fx_xfem.XFEMCohesiveContribution(dxsp_multi.local_space, law, crack_level_set=crack_r1_0)
        coh_m2 = fx_xfem.XFEMCohesiveContribution(dxsp_multi.local_space, law, crack_level_set=ls_jump)
        dp_multi = fxd.DistributedXFEMProblem(
            dxsp_multi,
            phys,
            dirichlet_bcs=bcs,
            contributions=[coh_m1, coh_m2],
            bcs_are_global=True,
        )
        assert sum(dp_multi._aligned_raw_slot_counts) >= 2
        res_raw = dp_multi._resolve_contrib_states([coh_m1.init_state(), coh_m2.init_state()])
        res_flat = dp_multi._resolve_contrib_states(dp_multi.init_contrib_states())
        assert len(res_raw) == len(res_flat) == len(dp_multi._adapted_contributions)
        return (
            jax.tree_util.tree_structure(cst_proj),
            jax.tree_util.tree_structure(res_raw),
            jax.tree_util.tree_structure(res_flat),
        )

    r0_trees, r1_trees = group.run_spmd(worker)
    assert r0_trees == r1_trees
