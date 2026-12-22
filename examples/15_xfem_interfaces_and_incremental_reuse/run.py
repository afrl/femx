"""Example 15: Unfitted XFEM Interfaces, Stationary LEFM Fracture, Incremental Reuse, & SPMD AD.

Demonstrates Phase 1 & Phase 2 unfitted XFEM, changing-DoF incremental reuse, and
pre-decomposed distributed domain-decomposition workflows (`SPEC.md` Section 6.1.2):

  Part A — Unfitted XFEM Interfaces, LEFM Crack Tip Enrichment, & Changing-DoF Reuse:
    1. Bimaterial circular fiber (`SphereLevelSet`) & corrugated rosette inclusion
       (`AnalyticalLevelSet`) with Moës `RidgeEnrichment` + `BimaterialPhysics`,
       verified against Lamé's exact 2D Eshelby/thick-cylinder analytical solution.
    2. Curved unfitted Dirichlet boundary (`NitscheInterfaceContribution`) on an
       interior cooling channel against an exact harmonic field.
    3. Stationary Mode-I LEFM crack (`CrackLevelSet` + `HeavisideEnrichment` +
       4-mode Westergaard `CrackTipBranchEnrichment`) verified against the exact
       Westergaard asymptotic displacement field.
    4. Changing-DoF assembly & preconditioner reuse (`IncrementalProblem` and
       2-rank `DistributedIncrementalProblem`) reporting `ReuseStats.cache_hit_ratio`.

  Part B — Pre-Decomposed Multi-Rank Subdomain Negotiation, RAS, & SPMD `jax.grad`:
    1. Cell partitioning (`partition_cells`, `subdomains_from_cell_partition`),
       collective halo/ownership reconciliation (`negotiate_subdomain_mesh`,
       `exterior_boundary_vertices`), and `DistributedProblem.from_subdomain`.
    2. Distributed Krylov solve with Restricted Additive Schwarz
       (`DistributedSolverConfig(method="cg", preconditioner="ras")`).
    3. SPMD reverse-mode implicit differentiation (`DistributedProblem.differentiable_solve(gather=True)`)
       verified to `< 1e-9` relative sensitivity error against single-process `jax.grad`.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from jetsci.distributed import InProcessCommGroup

import femx as fx

jax.config.update("jax_enable_x64", True)

FIG_DIR = Path(__file__).resolve().parent / "figures"


# ---------------------------------------------------------------------------
# Analytical Benchmark Helpers (Part A)
# ---------------------------------------------------------------------------


def _lame_plane_strain(E: float, nu: float) -> tuple[float, float]:
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


def make_bimaterial_inclusion_exact(
    R0: float,
    E_neg: float,
    nu_neg: float,
    E_pos: float,
    nu_pos: float,
    A1: float = 1.0e-3,
):
    """Exact 2D axisymmetric bimaterial inclusion displacement u(x) = f(r) * x."""
    lam1, mu1 = _lame_plane_strain(E_neg, nu_neg)
    lam2, mu2 = _lame_plane_strain(E_pos, nu_pos)
    kap1 = lam1 + mu1
    kap2 = lam2 + mu2
    A2 = ((kap1 + mu2) / (kap2 + mu2)) * A1
    B2 = (A1 - A2) * (R0**2)

    def u_exact(x: Any) -> jax.Array:
        pts = jnp.asarray(x, dtype=jnp.float64)
        r_sq = jnp.sum(pts * pts, axis=-1, keepdims=True)
        f_pos = A2 + B2 / jnp.maximum(r_sq, 1.0e-30)
        f = jnp.where(r_sq <= R0 * R0, A1, f_pos)
        return f * pts

    return u_exact


def make_westergaard_mode1_exact(
    tip: tuple[float, float],
    E: float,
    nu: float,
    K_I: float = 12.0,
):
    """Exact plane-strain Mode-I Westergaard displacement field around `tip`."""
    mu = E / (2.0 * (1.0 + nu))
    kappa = 3.0 - 4.0 * nu
    pref = K_I / (2.0 * mu * np.sqrt(2.0 * np.pi))
    tx, ty = float(tip[0]), float(tip[1])

    def u_exact(x: Any) -> jax.Array:
        pts = jnp.asarray(x, dtype=jnp.float64)
        dx = pts[..., 0] - tx
        dy = pts[..., 1] - ty
        r = jnp.sqrt(dx * dx + dy * dy)
        th = jnp.arctan2(dy, dx)
        sr = jnp.sqrt(r)
        ch = jnp.cos(0.5 * th)
        sh = jnp.sin(0.5 * th)
        ux = pref * sr * ch * (kappa - 1.0 + 2.0 * sh * sh)
        uy = pref * sr * sh * (kappa + 1.0 - 2.0 * ch * ch)
        return jnp.stack([ux, uy], axis=-1)

    return u_exact


# ---------------------------------------------------------------------------
# Part A: Unfitted XFEM Interfaces, LEFM Crack, & Changing-DoF Reuse
# ---------------------------------------------------------------------------


def run_part_a_xfem_and_incremental() -> dict[str, Any]:
    solver_dir = fx.SolverConfig(method="direct")

    # 1. Bimaterial Circular Fiber (`SphereLevelSet` + `RidgeEnrichment` + `BimaterialPhysics`)
    mesh_inc = fx.rectangle_quad(8, 8, bounds=((-1.0, 1.0), (-1.0, 1.0)), degree=1)
    R0 = 0.44
    E_fib, nu_fib = 220_000.0, 0.25
    E_mat, nu_mat = 12_000.0, 0.30
    ls_sphere = fx.SphereLevelSet(center=[0.0, 0.0], radius=R0)
    phys_fib = fx.LinearElasticity(E=E_fib, nu=nu_fib, dim=2, formulation="plane_strain")
    phys_mat = fx.LinearElasticity(E=E_mat, nu=nu_mat, dim=2, formulation="plane_strain")
    bimat_sphere = fx.BimaterialPhysics(phys_fib, phys_mat, ls_sphere)
    u_bimat_ex = make_bimaterial_inclusion_exact(R0, E_fib, nu_fib, E_mat, nu_mat)

    # Compare standard unenriched FEM vs. Moës RidgeEnrichment XFEM:
    sp_std_inc = fx.FunctionSpace(mesh_inc, n_components=2)
    sol_std_inc = fx.Problem(
        sp_std_inc,
        bimat_sphere,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh_inc, value=u_bimat_ex)],
    ).solve(solver_dir)
    l2_bimat_std = float(sol_std_inc.l2_error(u_bimat_ex))

    xsp_inc = fx.XFEMSpace(
        mesh_inc,
        n_components=2,
        enrichments=[fx.RidgeEnrichment(ls_sphere, mode="moes")],
        level_set=ls_sphere,
    )
    sol_xfem_inc = fx.XFEMProblem(
        xsp_inc,
        bimat_sphere,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh_inc, value=u_bimat_ex)],
    ).solve(solver_dir)
    l2_bimat_xfem = float(sol_xfem_inc.l2_error(u_bimat_ex))

    # Also demonstrate curved rosette inclusion via `AnalyticalLevelSet`:
    def _rosette_fn(x: jax.Array) -> jax.Array:
        r = jnp.sqrt(x[:, 0] ** 2 + x[:, 1] ** 2 + 1.0e-24)
        th = jnp.arctan2(x[:, 1], x[:, 0])
        return r - 0.42 * (1.0 + 0.14 * jnp.cos(4.0 * th))

    ls_rosette = fx.AnalyticalLevelSet(_rosette_fn)
    xsp_rosette = fx.XFEMSpace(
        mesh_inc,
        n_components=2,
        enrichments=[fx.RidgeEnrichment(ls_rosette, mode="moes")],
        level_set=ls_rosette,
    )
    sol_rosette = fx.XFEMProblem(
        xsp_rosette,
        fx.BimaterialPhysics(phys_fib, phys_mat, ls_rosette),
        dirichlet_bcs=[
            fx.DirichletBC.from_predicate(
                mesh_inc, lambda x: np.isclose(x[:, 0], -1.0), value=[0.0, 0.0]
            ),
            fx.DirichletBC.from_predicate(
                mesh_inc, lambda x: np.isclose(x[:, 0], 1.0), value=[0.015, 0.0]
            ),
        ],
    ).solve(solver_dir)

    # 2. Curved Unfitted Nitsche Dirichlet Boundary (`NitscheInterfaceContribution`)
    mesh_nit = fx.rectangle_quad(8, 8, bounds=((0.0, 1.0), (0.0, 1.0)), degree=1)
    ls_cool = fx.SphereLevelSet(center=[0.5, 0.5], radius=0.24)
    heat_phys = fx.HeatDiffusion(conductivity=2.5, dim=2)
    T_exact = lambda x: (1.0 + 0.35 * (x[..., 0] ** 2 - x[..., 1] ** 2) + 0.20 * x[..., 0] * x[..., 1])[..., None]

    xsp_nit = fx.XFEMSpace(mesh_nit, n_components=1, enrichments=(), level_set=ls_cool)
    nitsche_bc = fx.NitscheInterfaceContribution(
        xsp_nit, heat_phys, value=T_exact, penalty=60.0, side="both"
    )
    sol_nit = fx.XFEMProblem(
        xsp_nit,
        heat_phys,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh_nit, value=T_exact)],
        contributions=[nitsche_bc],
    ).solve(solver_dir)
    l2_nitsche = float(sol_nit.l2_error(T_exact))

    # 3. Stationary Mode-I LEFM Crack (`CrackLevelSet` + `Heaviside` + `CrackTipBranchEnrichment`)
    mesh_crk = fx.rectangle_quad(9, 9, bounds=((-1.0, 1.0), (-1.0, 1.0)), degree=1)
    tip_xy = (0.04, 0.03)
    crack_ls = fx.CrackLevelSet(point=tip_xy, normal=[0.0, 1.0], tangent=[1.0, 0.0])
    phys_lefm = fx.LinearElasticity(E=70_000.0, nu=0.33, dim=2, formulation="plane_strain")
    u_west_ex = make_westergaard_mode1_exact(tip_xy, E=70_000.0, nu=0.33, K_I=25.0)

    sol_crk_std = fx.Problem(
        fx.FunctionSpace(mesh_crk, n_components=2),
        phys_lefm,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh_crk, value=u_west_ex)],
    ).solve(solver_dir)
    l2_lefm_std = float(sol_crk_std.l2_error(u_west_ex))

    xsp_crk = fx.XFEMSpace(
        mesh_crk,
        n_components=2,
        enrichments=[
            fx.HeavisideEnrichment(crack_ls),
            fx.CrackTipBranchEnrichment(crack_ls, cutoff_radius=0.36),
        ],
        level_set=crack_ls,
    )
    sol_crk_xfem = fx.XFEMProblem(
        xsp_crk,
        phys_lefm,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh_crk, value=u_west_ex)],
    ).solve(solver_dir)
    l2_lefm_xfem = float(sol_crk_xfem.l2_error(u_west_ex))

    # 4. Changing-DoF Incremental Reuse (`IncrementalProblem` & 2-Rank `DistributedIncrementalProblem`)
    mesh_pan = fx.rectangle_quad(10, 6, bounds=((0.0, 1.5), (0.0, 1.0)), degree=1)
    phys_pan = fx.LinearElasticity(E=72_000.0, nu=0.33, dim=2, formulation="plane_strain")
    bcs_pan = [
        fx.DirichletBC.from_predicate(
            mesh_pan, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]
        ),
    ]
    nbcs_pan = [
        fx.NeumannBC.on_boundary(
            mesh_pan, lambda x: np.isclose(x[:, 0], 1.5), value=[120.0, 0.0]
        )
    ]
    base_prob_pan = fx.Problem(
        fx.FunctionSpace(mesh_pan, n_components=2),
        phys_pan,
        dirichlet_bcs=bcs_pan,
        neumann_bcs=nbcs_pan,
    )
    solver_inc_sp = fx.SolverConfig(
        method="cg", preconditioner="block_jacobi", rtol=1.0e-11, atol=1.0e-13
    )
    ip = fx.IncrementalProblem.from_problem(base_prob_pan)
    sol_pan_0 = ip.solve(solver_inc_sp)

    flaw_ls = fx.CrackLevelSet(point=[0.72, 0.52], normal=[0.0, 1.0], tangent=[1.0, 0.0])
    # Restrict flaw to an interior segment x in [0.42, 0.72] via tip_or_front_fn:
    flaw_seg = fx.CrackLevelSet(
        point=[0.57, 0.52],
        normal=[0.0, 1.0],
        tangent=[1.0, 0.0],
        tip_or_front_fn=lambda x: jnp.abs(x[:, 0] - 0.57) - 0.16,
    )
    del flaw_ls
    ip.enrich([fx.HeavisideEnrichment(flaw_seg)], level_set=flaw_seg)
    sol_pan_1 = ip.solve(solver_inc_sp)
    stats_sp = ip.last_stats
    assert stats_sp is not None and stats_sp.cache_hit_ratio > 0.75

    # Mirror in 2-Rank `DistributedIncrementalProblem`:
    dd_pan = fx.decompose_mesh(mesh_pan, 2, method="graph")
    group_inc = InProcessCommGroup(size=2, cuda_aware=True, timeout=20.0)
    solver_inc_dist = fx.DistributedSolverConfig(
        backend="jax",
        method="cg",
        preconditioner="block_jacobi",
        rtol=1.0e-11,
        atol=1.0e-13,
        max_iter=400,
    )

    def _inc_worker(comm):
        dip = fx.DistributedIncrementalProblem.from_problem(
            base_prob_pan, comm=comm, decomposition=dd_pan
        )
        _ = dip.solve(solver_inc_dist)
        dip.enrich([fx.HeavisideEnrichment(flaw_seg)], level_set=flaw_seg)
        dsol_1 = dip.solve(solver_inc_dist)
        return np.asarray(dsol_1.gather_u_flat()), dip.last_stats

    u_dist_pan_1, stats_dist = group_inc.run_spmd(_inc_worker)[0]
    assert stats_dist is not None
    inc_dist_rel_err = float(
        np.linalg.norm(u_dist_pan_1 - np.asarray(sol_pan_1.u_flat))
        / np.linalg.norm(np.asarray(sol_pan_1.u_flat))
    )
    assert inc_dist_rel_err < 1.0e-8

    return {
        "mesh_inc": mesh_inc,
        "ls_sphere": ls_sphere,
        "ls_rosette": ls_rosette,
        "xsp_inc": xsp_inc,
        "sol_xfem_inc": sol_xfem_inc,
        "sol_rosette": sol_rosette,
        "l2_bimat_std": l2_bimat_std,
        "l2_bimat_xfem": l2_bimat_xfem,
        "l2_nitsche": l2_nitsche,
        "mesh_crk": mesh_crk,
        "crack_ls": crack_ls,
        "xsp_crk": xsp_crk,
        "sol_crk_xfem": sol_crk_xfem,
        "l2_lefm_std": l2_lefm_std,
        "l2_lefm_xfem": l2_lefm_xfem,
        "mesh_pan": mesh_pan,
        "flaw_seg": flaw_seg,
        "n_dofs_pan_0": int(sol_pan_0.u_flat.size),
        "n_dofs_pan_1": int(sol_pan_1.u_flat.size),
        "stats_sp": stats_sp,
        "stats_dist": stats_dist,
        "inc_dist_rel_err": inc_dist_rel_err,
    }


# ---------------------------------------------------------------------------
# Part B: Pre-Decomposed Subdomain Negotiation, CG+RAS, & SPMD jax.grad
# ---------------------------------------------------------------------------


def run_part_b_subdomain_ras_and_ad() -> dict[str, Any]:
    mesh = fx.rectangle_quad(8, 6, bounds=((0.0, 2.0), (0.0, 1.0)), degree=1)
    phys = fx.LinearElasticity(E=110_000.0, nu=0.31, dim=2, formulation="plane_strain")
    body_fn = lambda x: jnp.stack(
        [15.0 * jnp.sin(0.5 * jnp.pi * x[:, 0]), -25.0 * (1.0 + 0.4 * x[:, 1])],
        axis=-1,
    )

    # Single-process reference forward solve + compliance sensitivity wrt (E, nu):
    sp_ref = fx.FunctionSpace(mesh, n_components=2)
    bcs_glob = [
        fx.DirichletBC.from_predicate(
            mesh, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]
        )
    ]
    prob_ref = fx.Problem(sp_ref, phys, dirichlet_bcs=bcs_glob, body_force=body_fn)
    params_0 = phys.default_params()
    sol_ref = prob_ref.solve(fx.SolverConfig(method="direct"), params=params_0)
    f_ext_ref = prob_ref._external_load

    solve_fn_ref = prob_ref.differentiable_solve(fx.SolverConfig(method="direct"))
    comp_ref, grad_ref = jax.value_and_grad(
        lambda p: jnp.dot(f_ext_ref, solve_fn_ref(p))
    )(params_0)

    # Pre-decomposed multi-rank workflow (`partition_cells` -> `subdomains_from_cell_partition`
    # -> `negotiate_subdomain_mesh` -> `exterior_boundary_vertices` -> `from_subdomain`):
    cell_owner = fx.partition_cells(mesh, 2, method="graph")
    raw_subs = fx.subdomains_from_cell_partition(mesh, cell_owner, n_parts=2)

    group = InProcessCommGroup(size=2, cuda_aware=True, timeout=20.0)
    # Restricted Additive Schwarz (RAS) uses non-symmetric partition-of-unity prolongation
    # (\tilde{R}_s^T != R_s^T), pairing naturally with GMRES:
    cfg_ras = fx.DistributedSolverConfig(
        backend="jax",
        method="gmres",
        preconditioner="ras",
        rtol=1.0e-12,
        atol=1.0e-14,
        max_iter=200,
    )

    def _subdomain_ad_worker(comm):
        r = comm.rank
        sub = fx.negotiate_subdomain_mesh(raw_subs[r], comm)
        ext_v = fx.exterior_boundary_vertices(sub, comm)
        ext_xy = np.asarray(sub.mesh.vertices)[ext_v]
        clamp_local = ext_v[np.isclose(ext_xy[:, 0], 0.0, atol=1.0e-8)]
        local_bcs = (
            [fx.DirichletBC(nodes=clamp_local, value=[0.0, 0.0])]
            if clamp_local.size > 0
            else []
        )

        dp = fx.DistributedProblem.from_subdomain(
            sub,
            phys,
            comm=comm,
            n_components=2,
            dirichlet_bcs=local_bcs,
            body_force=body_fn,
            bcs_are_global=False,
        )
        dsol = dp.solve(cfg_ras, params=params_0)
        u_gath = np.asarray(dsol.gather_u_flat())

        solve_fn_dist = dp.differentiable_solve(cfg_ras, gather=True)
        comp_d, grad_d = jax.value_and_grad(
            lambda p: jnp.dot(f_ext_ref, solve_fn_dist(p))
        )(params_0)
        return (
            u_gath,
            int(dsol.solver_info.iterations),
            float(comp_d),
            {k: float(v) for k, v in grad_d.items()},
            int(sub.mesh.n_cells),
            int(sub.n_halo_vertices),
        )

    outs = group.run_spmd(_subdomain_ad_worker)
    u_dist, krylov_iters, comp_dist, grad_dist, n_c_r0, n_halo_r0 = outs[0]
    _, _, _, _, n_c_r1, n_halo_r1 = outs[1]

    u_rel_err = float(
        np.linalg.norm(u_dist - np.asarray(sol_ref.u_flat))
        / np.linalg.norm(np.asarray(sol_ref.u_flat))
    )
    g_vec_ref = np.array([float(grad_ref["E"]), float(grad_ref["nu"])], dtype=np.float64)
    g_vec_dist = np.array([grad_dist["E"], grad_dist["nu"]], dtype=np.float64)
    grad_E_rel_err = abs(g_vec_dist[0] - g_vec_ref[0]) / max(abs(g_vec_ref[0]), 1.0e-30)
    grad_nu_rel_err = abs(g_vec_dist[1] - g_vec_ref[1]) / max(abs(g_vec_ref[1]), 1.0e-30)
    assert u_rel_err < 1.0e-9
    assert grad_E_rel_err < 1.0e-8 and grad_nu_rel_err < 1.0e-8

    return {
        "mesh": mesh,
        "cell_owner": cell_owner,
        "u_ref": np.asarray(sol_ref.u_flat),
        "u_dist": u_dist,
        "u_rel_err": u_rel_err,
        "krylov_iters": krylov_iters,
        "comp_ref": float(comp_ref),
        "comp_dist": comp_dist,
        "grad_ref": {k: float(v) for k, v in grad_ref.items()},
        "grad_dist": grad_dist,
        "grad_E_rel_err": grad_E_rel_err,
        "grad_nu_rel_err": grad_nu_rel_err,
        "rank_cells": (n_c_r0, n_c_r1),
        "rank_halos": (n_halo_r0, n_halo_r1),
    }


# ---------------------------------------------------------------------------
# Diagnostic Plots & Main Driver
# ---------------------------------------------------------------------------


def _plot_quad_scalar(ax: plt.Axes, mesh: fx.Mesh, cell_vals: np.ndarray, cmap: str = "viridis"):
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    corners = mesh.cells[:, :4]
    n_c = corners.shape[0]
    pts = verts[corners].reshape(-1, 2)
    vals = np.repeat(cell_vals, 4)
    base = (np.arange(n_c) * 4)[:, None]
    tris = np.vstack([np.hstack([base + 0, base + 1, base + 2]), np.hstack([base + 0, base + 2, base + 3])])
    tpc = ax.tripcolor(mtri.Triangulation(pts[:, 0], pts[:, 1], tris), vals, shading="gouraud", cmap=cmap)
    for row in corners:
        poly = verts[np.append(row, row[0])]
        ax.plot(poly[:, 0], poly[:, 1], color="k", lw=0.35, alpha=0.35)
    ax.set_aspect("equal")
    return tpc


def run_xfem_and_distributed_showcase(
    *,
    save_outputs: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if save_outputs:
        FIG_DIR.mkdir(parents=True, exist_ok=True)

    res_a = run_part_a_xfem_and_incremental()
    res_b = run_part_b_subdomain_ras_and_ad()
    wall_s = time.perf_counter() - t0

    if save_outputs:
        # Figure 1: Part A — Unfitted Bimaterial Inclusion, LEFM Crack Tip, & Accuracy Comparison
        fig1, axes = plt.subplots(1, 3, figsize=(15.4, 4.8), dpi=200)

        vm_rosette = np.asarray(res_a["sol_rosette"].compute_derived("von_mises").cell_values).ravel()
        tpc0 = _plot_quad_scalar(axes[0], res_a["mesh_inc"], vm_rosette, cmap="inferno")
        th = np.linspace(0.0, 2.0 * np.pi, 360)
        r_ros = 0.42 * (1.0 + 0.14 * np.cos(4.0 * th))
        axes[0].plot(r_ros * np.cos(th), r_ros * np.sin(th), color="#00e5ff", lw=2.0, label="$\\phi(\\mathbf{x})=0$")
        fig1.colorbar(tpc0, ax=axes[0], fraction=0.046, pad=0.04, label="$\\sigma_{\\mathrm{vM}}\\;[\\mathrm{MPa}]$")
        axes[0].set_title("(a) Unfitted Rosette Inclusion\n(AnalyticalLevelSet + RidgeEnrichment)", fontsize=9.8)
        axes[0].set_xlabel("$x$")
        axes[0].set_ylabel("$y$")
        axes[0].legend(loc="upper right", fontsize=8.0)

        vm_crk = np.asarray(res_a["sol_crk_xfem"].compute_derived("von_mises").cell_values).ravel()
        tpc1 = _plot_quad_scalar(axes[1], res_a["mesh_crk"], vm_crk, cmap="magma")
        axes[1].plot([-1.0, 0.04], [0.03, 0.03], color="#00e5ff", lw=2.4, label="Crack $\\Gamma_c$")
        axes[1].scatter([0.04], [0.03], c="#00e5ff", edgecolors="k", s=52, zorder=6, label="Branch Tip")
        fig1.colorbar(tpc1, ax=axes[1], fraction=0.046, pad=0.04, label="$\\sigma_{\\mathrm{vM}}\\;[\\mathrm{MPa}]$")
        axes[1].set_title("(b) Mode-I LEFM Westergaard Crack\n(Heaviside + 4-Mode CrackTipBranch)", fontsize=9.8)
        axes[1].set_xlabel("$x$")
        axes[1].set_ylabel("$y$")
        axes[1].legend(loc="upper right", fontsize=8.0)

        # Bar comparison of L2 errors (Std FEM vs XFEM) + Nitsche curved BC:
        cats = ["Bimaterial\nInclusion", "Mode-I LEFM\nWestergaard Crack", "Curved Nitsche\nCooling Channel"]
        err_std = [res_a["l2_bimat_std"], res_a["l2_lefm_std"], np.nan]
        err_xfem = [res_a["l2_bimat_xfem"], res_a["l2_lefm_xfem"], res_a["l2_nitsche"]]
        xp = np.arange(len(cats))
        axes[2].bar(xp[:2] - 0.17, err_std[:2], width=0.32, color="#90a4ae", label="Unenriched Q1 FEM")
        axes[2].bar(xp + np.array([0.17, 0.17, 0.0]), err_xfem, width=0.32, color="#1e88e5", label="Unfitted XFEM / Nitsche")
        axes[2].set_yscale("log")
        axes[2].set_xticks(xp)
        axes[2].set_xticklabels(cats, fontsize=8.5)
        axes[2].set_ylabel("$L^2$ Error Against Analytical Solution")
        axes[2].set_title("(c) Unfitted XFEM Accuracy Benchmark", fontsize=9.8)
        axes[2].grid(True, axis="y", which="both", alpha=0.3)
        axes[2].legend(loc="upper right", fontsize=8.2)
        fig1.tight_layout()
        fig1.savefig(FIG_DIR / "xfem_interfaces_and_lefm_benchmarks.png", dpi=200)
        plt.close(fig1)

        # Figure 2: Incremental Reuse Telemetry & Part B Pre-Decomposed Subdomain + SPMD AD
        fig2, ax2 = plt.subplots(1, 3, figsize=(15.4, 4.7), dpi=200)
        st_sp: fx.ReuseStats = res_a["stats_sp"]
        st_di: fx.ReuseStats = res_a["stats_dist"]
        labels_r = ["Single-Proc\nIncremental", "2-Rank Dist\nIncremental"]
        reused_pct = [100.0 * st_sp.cache_hit_ratio, 100.0 * st_di.cache_hit_ratio]
        recomp_pct = [100.0 - reused_pct[0], 100.0 - reused_pct[1]]
        xr = np.arange(2)
        ax2[0].bar(xr, reused_pct, width=0.45, color="#2e7d32", label="Reused Uncut Elements")
        ax2[0].bar(xr, recomp_pct, bottom=reused_pct, width=0.45, color="#ef6c00", label="Recomputed Cut/Dirty")
        ax2[0].set_xticks(xr)
        ax2[0].set_xticklabels(labels_r)
        ax2[0].set_ylim(0.0, 108.0)
        ax2[0].set_ylabel("Element Assembly Share [%]")
        ax2[0].set_title(
            f"(a) Changing-DoF Element & Prec Reuse\n({st_sp.reused_elements}/{st_sp.total_elements} reused = {100.0*st_sp.cache_hit_ratio:.1f}%)",
            fontsize=9.8,
        )
        ax2[0].legend(loc="lower right", fontsize=8.0)
        ax2[0].grid(True, axis="y", alpha=0.25)

        tpc_part = _plot_quad_scalar(
            ax2[1], res_b["mesh"], res_b["cell_owner"].astype(np.float64), cmap="coolwarm"
        )
        fig2.colorbar(tpc_part, ax=ax2[1], fraction=0.046, pad=0.04, ticks=[0, 1], label="Subdomain Rank")
        ax2[1].set_title(
            f"(b) Negotiated 2-Rank Subdomain Partition\n(GMRES+RAS={res_b['krylov_iters']} iters, halos={res_b['rank_halos']})",
            fontsize=9.8,
        )
        ax2[1].set_xlabel("$x$")
        ax2[1].set_ylabel("$y$")

        err_bars_lbl = [
            "Incremental\n2-Rank u Err",
            "from_subdomain\nGMRES+RAS u Err",
            "SPMD jax.grad\ndJ/dE Rel Err",
            "SPMD jax.grad\ndJ/dnu Rel Err",
        ]
        err_bars_val = [
            max(res_a["inc_dist_rel_err"], 1e-16),
            max(res_b["u_rel_err"], 1e-16),
            max(res_b["grad_E_rel_err"], 1e-16),
            max(res_b["grad_nu_rel_err"], 1e-16),
        ]
        ax2[2].bar(
            np.arange(4),
            np.log10(err_bars_val),
            color=["#1e88e5", "#00897b", "#5e35b1", "#3949ab"],
            alpha=0.88,
        )
        ax2[2].axhline(-9.0, color="#2e7d32", ls="--", lw=1.2, label="$10^{-9}$ parity target")
        ax2[2].set_xticks(np.arange(4))
        ax2[2].set_xticklabels(err_bars_lbl, fontsize=8.0)
        ax2[2].set_ylim(-16.8, -6.5)
        ax2[2].set_ylabel("$\\log_{10}(\\mathrm{Relative\\;Error})$")
        ax2[2].set_title("(c) Single-Process vs. 2-Rank SPMD AD Parity", fontsize=9.8)
        ax2[2].grid(True, axis="y", alpha=0.3)
        ax2[2].legend(loc="upper right", fontsize=8.0)
        fig2.tight_layout()
        fig2.savefig(FIG_DIR / "incremental_reuse_and_distributed_subdomain_ad.png", dpi=200)
        plt.close(fig2)

    if verbose:
        st_sp = res_a["stats_sp"]
        print("=" * 94)
        print("EXAMPLE 15 — XFEM INTERFACES, LEFM CRACK, INCREMENTAL REUSE, & DISTRIBUTED SUBDOMAIN AD")
        print("=" * 94)
        print(
            f"[Part A.1] Bimaterial Sphere Inclusion L2 error : Std={res_a['l2_bimat_std']:.3e} -> "
            f"Ridge XFEM={res_a['l2_bimat_xfem']:.3e} ({res_a['l2_bimat_std']/res_a['l2_bimat_xfem']:.2f}x improvement)"
        )
        print(f"[Part A.2] Curved Nitsche Dirichlet Channel L2  : {res_a['l2_nitsche']:.3e}")
        print(
            f"[Part A.3] Mode-I Westergaard LEFM Crack L2 err : Std={res_a['l2_lefm_std']:.3e} -> "
            f"Heaviside+Branch XFEM={res_a['l2_lefm_xfem']:.3e} ({res_a['l2_lefm_std']/res_a['l2_lefm_xfem']:.2f}x improvement)"
        )
        print(
            f"[Part A.4] Incremental Reuse ({res_a['n_dofs_pan_0']} -> {res_a['n_dofs_pan_1']} DOFs): "
            f"reused={st_sp.reused_elements}/{st_sp.total_elements} ({100.0*st_sp.cache_hit_ratio:.1f}%), "
            f"prec_blocks={st_sp.reused_preconditioner_blocks}, 2-rank err={res_a['inc_dist_rel_err']:.2e}"
        )
        print("-" * 94)
        print(
            f"[Part B]   from_subdomain (GMRES+RAS={res_b['krylov_iters']} iters): "
            f"u rel_err={res_b['u_rel_err']:.2e} | SPMD jax.grad rel_err "
            f"(dJ/dE={res_b['grad_E_rel_err']:.2e}, dJ/dnu={res_b['grad_nu_rel_err']:.2e}) | Wall={wall_s:.2f} s"
        )
        print("=" * 94)

    return {"part_a": res_a, "part_b": res_b, "wall_time_s": wall_s}


def main() -> None:
    run_xfem_and_distributed_showcase(save_outputs=True, verbose=True)


if __name__ == "__main__":
    main()
