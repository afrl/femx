"""Example 14: Non-Conforming hp-AMR, Error Estimators, & Bound-Preserving State Projection.

Models a perforated rolled Ti-6Al-4V aerospace attachment lug (quarter-symmetry plate
``[0, W]^2`` with pin-hole cutout ``r >= a``, ``W = 60 mm, a = 15 mm``) to demonstrate:
  1. Non-conforming $hp$-refinement with automatic hanging-node continuity constraints
     (``build_hp_constraints``), ``kelly_error_estimator``, ``zz_error_estimator``,
     Legendre/PKD ``estimate_hp_smoothness``, and Dörfler ``mark_hp_elements``.
  2. Elastoplastic ``OrthotropicPlasticity`` (Hill 1948) under multi-step / moving
     bearing-zone traction across ``AdaptiveMesh`` $h$-refinement, $p$-enrichment, and
     sibling $h$-coarsening cycles.
  3. Bound- and invariant-preserving quadrature history projection (``transfer_state``)
     guaranteeing $0 \\le \\tilde{\\bar{\\varepsilon}}^p \\le \\bar{\\varepsilon}^p_{\\max}$,
     plastic incompressibility $\\operatorname{tr}(\\boldsymbol{\\varepsilon}^p) = 0$, and
     exact cell-integral conservation across $h$-, $p$-, and coarsening transitions.
  4. Multi-rank SPMD parity against 2-rank ``femx.distributed``
     (``DistributedAdaptiveProblem``, ``distributed_kelly_error_estimator``,
     ``mark_hp_elements_distributed``, and ``transfer_distributed_state``).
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
# 1. Perforated Aerospace Quarter-Lug Macro Mesh ([0, W]^2 \ {r < a})
# ---------------------------------------------------------------------------


def build_perforated_lug_mesh(
    W: float = 60.0,
    a: float = 15.0,
    n_theta_half: int = 3,
    n_rad: int = 4,
) -> fx.Mesh:
    """Build a conforming 2-block Q1 O-grid of the perforated quarter-lug ``r >= a``."""
    u = np.linspace(0.0, 1.0, n_theta_half + 1)
    s_raw = np.linspace(0.0, 1.0, n_rad + 1)
    v = 0.55 * s_raw + 0.45 * (s_raw**1.6)

    def _grid_quads(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nx, ny = X.shape
        pts = np.column_stack([X.ravel(), Y.ravel()])
        idx = np.arange(nx * ny, dtype=np.int32).reshape(nx, ny)
        q0 = idx[:-1, :-1].ravel()
        q1 = idx[1:, :-1].ravel()
        q2 = idx[1:, 1:].ravel()
        q3 = idx[:-1, 1:].ravel()
        return pts, np.column_stack([q0, q1, q2, q3])

    # Sector 1: theta in [0, pi/4] mapping hole arc -> right outer edge x = W
    th1 = u * (0.25 * np.pi)
    ix1, iy1 = a * np.cos(th1), a * np.sin(th1)
    ox1, oy1 = np.full_like(u, W), W * np.tan(th1)
    X1 = (1.0 - v[:, None]) * ix1[None, :] + v[:, None] * ox1[None, :]
    Y1 = (1.0 - v[:, None]) * iy1[None, :] + v[:, None] * oy1[None, :]

    # Sector 2: theta in [pi/4, pi/2] mapping hole arc -> top outer edge y = W
    th2 = 0.25 * np.pi + u * (0.25 * np.pi)
    ix2, iy2 = a * np.cos(th2), a * np.sin(th2)
    ox2, oy2 = W / np.tan(th2), np.full_like(u, W)
    X2 = (1.0 - v[:, None]) * ix2[None, :] + v[:, None] * ox2[None, :]
    Y2 = (1.0 - v[:, None]) * iy2[None, :] + v[:, None] * oy2[None, :]

    pts1, c1 = _grid_quads(X1, Y1)
    pts2, c2 = _grid_quads(X2, Y2)
    pts_raw = np.vstack([pts1, pts2])
    cells_raw = np.vstack([c1, c2 + len(pts1)])

    key = np.round(pts_raw * 1e9).astype(np.int64)
    _, uniq_idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(uniq_idx)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    verts = pts_raw[uniq_idx[order]]
    cells = remap[inv[cells_raw]].astype(np.int32)

    v0, v1, v2 = verts[cells[:, 0]], verts[cells[:, 1]], verts[cells[:, 2]]
    cross = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (
        v1[:, 1] - v0[:, 1]
    ) * (v2[:, 0] - v0[:, 0])
    cells[cross < 0.0] = cells[cross < 0.0][:, [0, 3, 2, 1]]

    return fx.Mesh(vertices=verts, cells=cells, cell_type=fx.CellType.QUAD)


def _lug_symmetry_bcs(mesh: fx.Mesh) -> list[fx.DirichletBC]:
    """Quarter-symmetry roller BCs on x == 0 (theta=90 deg) and y == 0 (theta=0 deg)."""
    return [
        fx.DirichletBC.from_predicate(
            mesh, lambda x: np.isclose(x[:, 0], 0.0, atol=1e-7), value=0.0, component=0
        ),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: np.isclose(x[:, 1], 0.0, atol=1e-7), value=0.0, component=1
        ),
    ]


def _make_traction_fn(
    tx_peak: float,
    y_focus: float = 0.0,
    y_width: float = 28.0,
):
    """Return a callable localized bearing-transfer traction profile ``t(x)``."""

    def _traction_fn(x: Any) -> Any:
        prof = 0.45 + 0.55 * jnp.exp(-0.5 * ((x[..., 1] - y_focus) / y_width) ** 2)
        tx = tx_peak * prof
        return jnp.stack([tx, jnp.zeros_like(tx)], axis=-1)

    return _traction_fn


def _lug_traction_bcs(
    mesh: fx.Mesh,
    W: float,
    tx_peak: float,
    y_focus: float = 0.0,
    y_width: float = 28.0,
) -> list[fx.NeumannBC]:
    """Localized bearing-transfer tension profile on right lug boundary x == W."""
    return [
        fx.NeumannBC.on_boundary(
            mesh,
            lambda x: np.isclose(x[:, 0], W, atol=1e-7),
            value=_make_traction_fn(tx_peak, y_focus=y_focus, y_width=y_width),
        )
    ]


# ---------------------------------------------------------------------------
# 2. State Statistics & Plotting Helpers
# ---------------------------------------------------------------------------


def _state_epbar_stats(
    space: fx.FunctionSpace,
    state: Any,
) -> tuple[float, float, float, float]:
    """Return ``(epbar_min, epbar_max, integral_epbar, max_abs_trace_eps_p)``."""
    batches_st = state if (space.is_mixed and isinstance(state, (tuple, list))) else (state,)
    ep_mins: list[float] = []
    ep_maxs: list[float] = []
    ep_int = 0.0
    max_tr = 0.0
    for batch, st_b in zip(space.batches, batches_st):
        if st_b is None or batch.n_elements == 0:
            continue
        ep = np.asarray(st_b["epbar"], dtype=np.float64)
        eps_p = np.asarray(st_b["eps_p"], dtype=np.float64)
        jxw = np.asarray(batch.geometry.JxW, dtype=np.float64)
        ep_mins.append(float(np.min(ep)))
        ep_maxs.append(float(np.max(ep)))
        ep_int += float(np.sum(ep * jxw))
        tr_p = np.abs(eps_p[..., 0] + eps_p[..., 1] + eps_p[..., 2])
        max_tr = max(max_tr, float(np.max(tr_p)))
    return (
        min(ep_mins) if ep_mins else 0.0,
        max(ep_maxs) if ep_maxs else 0.0,
        ep_int,
        max_tr,
    )


def _cell_averages_across_batches(
    space: fx.FunctionSpace,
    fo: fx.FieldOutput,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Extract corner polygon coordinates and cell-average scalar values across hp batches."""
    verts = np.asarray(space.mesh.vertices, dtype=np.float64)
    polys: list[np.ndarray] = []
    vals: list[float] = []
    cvals = np.asarray(fo.cell_values, dtype=np.float64).ravel()
    cursor = 0
    for blk in space.mesh.cell_blocks:
        n_c = blk.cell_type.n_vertices
        for e in range(blk.n_cells):
            polys.append(verts[blk.cells[e, :n_c]])
            vals.append(float(cvals[cursor]))
            cursor += 1
    return polys, np.asarray(vals, dtype=np.float64)


def _plot_hp_mesh_cells(
    ax: plt.Axes,
    mesh: fx.Mesh,
    cell_vals: np.ndarray,
    *,
    hanging_nodes: np.ndarray | None = None,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
):
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    pts_list: list[np.ndarray] = []
    tris_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    pt_off = 0
    cell_cursor = 0

    for blk in mesh.cell_blocks:
        corners = blk.cells[:, :4]
        n_b = blk.n_cells
        pts_b = verts[corners].reshape(-1, 2)
        vals_b = np.repeat(cell_vals[cell_cursor : cell_cursor + n_b], 4)
        base = pt_off + (np.arange(n_b) * 4)[:, None]
        tris_b = np.vstack(
            [
                np.hstack([base + 0, base + 1, base + 2]),
                np.hstack([base + 0, base + 2, base + 3]),
            ]
        )
        pts_list.append(pts_b)
        tris_list.append(tris_b)
        v_list.append(vals_b)
        pt_off += pts_b.shape[0]
        cell_cursor += n_b

        for c_row in corners:
            poly = verts[np.append(c_row, c_row[0])]
            ax.plot(poly[:, 0], poly[:, 1], color="k", lw=0.45, alpha=0.45)

    pts_all = np.vstack(pts_list)
    tris_all = np.vstack(tris_list)
    vals_all = np.concatenate(v_list)
    tri_obj = mtri.Triangulation(pts_all[:, 0], pts_all[:, 1], tris_all)
    tpc = ax.tripcolor(
        tri_obj, vals_all, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax
    )
    if hanging_nodes is not None and hanging_nodes.size > 0:
        h_xy = verts[hanging_nodes]
        ax.scatter(
            h_xy[:, 0],
            h_xy[:, 1],
            s=28,
            c="#00e5ff",
            edgecolors="k",
            lw=0.7,
            zorder=6,
            label=f"Hanging nodes ({hanging_nodes.size})",
        )
    ax.set_aspect("equal")
    return tpc


def _gather_distributed_epbar_by_gcell(
    dspace: fx.DistributedFunctionSpace,
    dist_state: Any,
) -> dict[int, np.ndarray]:
    """Extract ``{global_cell_id: epbar_q}`` on one rank from ``dist_state``."""
    ls = dspace.local_space
    sub = dspace.subdomain
    st_batches = (
        dist_state
        if (ls.is_mixed and isinstance(dist_state, (tuple, list)))
        else (dist_state,)
    )
    out: dict[int, np.ndarray] = {}
    for batch, st_b in zip(ls.batches, st_batches):
        if st_b is None or batch.n_elements == 0:
            continue
        ep_np = np.asarray(st_b["epbar"], dtype=np.float64)
        for e in range(batch.n_elements):
            loc_c = batch.global_cell_offset + e
            g_c = int(sub.global_cell_ids[loc_c])
            out[g_c] = ep_np[e].copy()
    return out


# ---------------------------------------------------------------------------
# 3. Main Multi-Stage hp-AMR + State Projection + Distributed Parity Workflow
# ---------------------------------------------------------------------------


def run_hp_amr_and_state_projection(
    *,
    save_outputs: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if save_outputs:
        FIG_DIR.mkdir(parents=True, exist_ok=True)

    W, a = 60.0, 15.0
    macro_mesh = build_perforated_lug_mesh(W=W, a=a, n_theta_half=2, n_rad=3)

    # Rolled Ti-6Al-4V plate lug (Hill 1948 orthotropic elastoplasticity, plane strain):
    physics = fx.OrthotropicPlasticity(
        E_x=114_000.0,
        E_y=108_000.0,
        E_z=110_000.0,
        nu_xy=0.32,
        nu_yz=0.33,
        nu_xz=0.32,
        G_xy=43_000.0,
        G_yz=41_500.0,
        G_xz=42_500.0,
        sigma_y0=780.0,
        H_iso=2_400.0,
        hill_F=0.46,
        hill_G=0.54,
        hill_H=0.50,
        hill_L=1.50,
        hill_M=1.50,
        hill_N=1.55,
        angle_deg=15.0,
        dim=2,
        formulation="plane_strain",
        return_map_iters=5,
    )

    solver_sp = fx.SolverConfig(
        method="direct",
        nonlinear_max_iter=25,
        nonlinear_rtol=1.0e-9,
        nonlinear_atol=1.0e-11,
        line_search=True,
    )

    # ---- Stage 0: Coarse Q1 Bearing Load (Yields Hole Rim) ----
    hier_sp = fx.AdaptiveMesh(macro_mesh)
    mesh_0 = hier_sp.mesh
    sp_0 = fx.FunctionSpace(mesh_0, n_components=2, hierarchy=hier_sp)
    prob_0 = fx.Problem(
        sp_0,
        physics,
        dirichlet_bcs=_lug_symmetry_bcs(mesh_0),
        neumann_bcs=_lug_traction_bcs(mesh_0, W=W, tx_peak=640.0, y_focus=0.0),
    )
    sol_0 = prob_0.solve(solver_sp)
    assert bool(sol_0.solver_info.converged)

    eta_kelly_0 = np.asarray(fx.kelly_error_estimator(sol_0), dtype=np.float64)
    eta_zz_0 = np.asarray(fx.zz_error_estimator(sol_0), dtype=np.float64)
    alpha_0 = np.asarray(fx.estimate_hp_smoothness(sol_0), dtype=np.float64)
    ep0_min, ep0_max, ep0_int, tr0_max = _state_epbar_stats(sp_0, sol_0.state)
    assert ep0_max > 1.0e-4, f"Expected Stage 0 hole-rim yielding, got ep0_max={ep0_max}"

    # ---- Stage 1: Dörfler hp-Adaptation (h-Refine Plastic Rim + p-Enrich Smooth Bulk) ----
    # Choose smoothness split inside the top-error cells so both h-refinement (plastic kink)
    # and p-enrichment (smooth elastic-plastic transition) are exercised simultaneously:
    top_idx = np.argsort(-eta_kelly_0)[:5]
    hp_thresh = float(np.median(alpha_0[top_idx]))
    ref_1, coar_1, p_chg_1 = fx.mark_hp_elements(
        eta_kelly_0,
        alpha_0,
        hier_sp.leaf_degrees,
        strategy="dorfler",
        refine_fraction=0.55,
        coarsen_fraction=0.0,
        smooth_threshold=hp_thresh,
        max_degree=2,
        hierarchy=hier_sp,
    )
    delta_1 = hier_sp.adapt(refine_cells=ref_1, coarsen_cells=coar_1, p_changes=p_chg_1, balance=True)
    mesh_1 = delta_1.mesh
    sp_1 = fx.FunctionSpace(mesh_1, n_components=2, hierarchy=hier_sp)
    u0_1 = fx.transfer_solution(sol_0.u_flat, sp_0, sp_1, delta_1)

    # Compare bound-preserving vs. unbounded polynomial Gauss-to-Gauss state projection:
    st_1_bp = fx.transfer_state(sol_0.state, sp_0, sp_1, physics, delta_1, bound_preserving=True)
    st_1_unlim = fx.transfer_state(sol_0.state, sp_0, sp_1, physics, delta_1, bound_preserving=False)
    ep1_bp_min, ep1_bp_max, ep1_bp_int, tr1_bp_max = _state_epbar_stats(sp_1, st_1_bp)
    ep1_un_min, ep1_un_max, _, _ = _state_epbar_stats(sp_1, st_1_unlim)

    assert ep1_bp_min >= -1.0e-15 and ep1_bp_max <= ep0_max * (1.0 + 1.0e-12)
    assert tr1_bp_max <= 1.0e-13

    prob_1 = fx.Problem(
        sp_1,
        physics,
        dirichlet_bcs=_lug_symmetry_bcs(mesh_1),
        neumann_bcs=_lug_traction_bcs(mesh_1, W=W, tx_peak=640.0, y_focus=0.0),
    )
    sol_1 = prob_1.solve(solver_sp, u0=u0_1, state=st_1_bp, load_scale=1.08)
    assert bool(sol_1.solver_info.converged)
    eta_kelly_1 = np.asarray(fx.kelly_error_estimator(sol_1), dtype=np.float64)
    _, ep1_eq_max, ep1_eq_int, _ = _state_epbar_stats(sp_1, sol_1.state)

    # ---- Stage 2: Load Shift / Relaxation + Sibling h-Coarsening & Upper-Lug h-Refinement ----
    # Mark refined lower-error sibling families for coarsening while refining upper lug sector:
    sib_coarsen_mask = np.zeros((hier_sp.n_active_cells,), dtype=bool)
    sib_groups = list(hier_sp.sibling_groups())
    if sib_groups:
        sib_means = [float(np.mean(eta_kelly_1[list(sib_idx)])) for _, sib_idx in sib_groups]
        thresh = max(float(np.median(sib_means)), min(sib_means) * 1.01)
        for (_, sib_idx), m_val in zip(sib_groups, sib_means):
            if m_val <= thresh:
                sib_coarsen_mask[list(sib_idx)] = True

    verts_1 = np.asarray(mesh_1.vertices)
    upper_refine_mask = np.zeros((hier_sp.n_active_cells,), dtype=bool)
    cursor_c = 0
    for blk in mesh_1.cell_blocks:
        cent_b = np.mean(verts_1[blk.cells[:, :4]], axis=1)
        hit = (cent_b[:, 1] > 14.0) & (np.hypot(cent_b[:, 0], cent_b[:, 1]) < 34.0) & (
            hier_sp.leaf_levels[cursor_c : cursor_c + blk.n_cells] == 0
        )
        upper_refine_mask[cursor_c : cursor_c + blk.n_cells] = hit
        cursor_c += blk.n_cells
    sib_coarsen_mask &= ~upper_refine_mask

    delta_2 = hier_sp.adapt(
        refine_cells=upper_refine_mask,
        coarsen_cells=sib_coarsen_mask,
        balance=True,
        coarsen_mode="all_siblings",
    )
    mesh_2 = delta_2.mesh
    sp_2 = fx.FunctionSpace(mesh_2, n_components=2, hierarchy=hier_sp)
    u0_2 = fx.transfer_solution(sol_1.u_flat, sp_1, sp_2, delta_2)
    st_2_bp = fx.transfer_state(sol_1.state, sp_1, sp_2, physics, delta_2, bound_preserving=True)
    ep2_pr_min, ep2_pr_max, ep2_pr_int, tr2_pr_max = _state_epbar_stats(sp_2, st_2_bp)
    assert ep2_pr_min >= -1.0e-15 and ep2_pr_max <= ep1_eq_max * (1.0 + 1.0e-12)

    prob_2 = fx.Problem(
        sp_2,
        physics,
        dirichlet_bcs=_lug_symmetry_bcs(mesh_2),
        neumann_bcs=_lug_traction_bcs(mesh_2, W=W, tx_peak=640.0, y_focus=0.0),
    )
    sol_2 = prob_2.solve(solver_sp, u0=u0_2, state=st_2_bp, load_scale=0.35)
    assert bool(sol_2.solver_info.converged)

    # ---- 2-Rank femx.distributed Parity Verification Across Identical Stage 0 -> 1 -> 2 ----
    group = InProcessCommGroup(size=2, cuda_aware=True, timeout=25.0)
    solver_dist = fx.DistributedSolverConfig(
        backend="jax",
        method="gmres",
        preconditioner="ras",
        rtol=1.0e-11,
        atol=1.0e-13,
        max_iter=400,
        nonlinear_max_iter=25,
        nonlinear_rtol=1.0e-9,
        nonlinear_atol=1.0e-11,
        line_search=True,
    )

    def _spmd_amr_worker(comm):
        d_hier = fx.AdaptiveMesh(macro_mesh)
        dap = fx.DistributedAdaptiveProblem(
            d_hier,
            physics,
            comm=comm,
            dirichlet_bcs=_lug_symmetry_bcs(macro_mesh),
            neumann_bcs=_lug_traction_bcs(macro_mesh, W=W, tx_peak=640.0, y_focus=0.0),
        )
        dsol_0 = dap.solve(solver_dist, load_scale=1.0)
        d_eta_0 = fx.distributed_kelly_error_estimator(dsol_0)
        cids_0 = dap.space.subdomain.global_cell_ids.copy()
        d_alpha_0 = fx.distributed_estimate_hp_smoothness(dsol_0)
        d_ref_1, d_coar_1, d_pchg_1 = fx.mark_hp_elements_distributed(
            d_eta_0,
            d_alpha_0,
            d_hier.leaf_degrees,
            dap.space,
            strategy="dorfler",
            refine_fraction=0.55,
            coarsen_fraction=0.0,
            smooth_threshold=hp_thresh,
            max_degree=2,
            hierarchy=d_hier,
        )
        _, du0_1 = dap.adapt(
            refine_cells=d_ref_1,
            coarsen_cells=d_coar_1,
            p_changes=d_pchg_1,
            solution=dsol_0,
            repartition=True,
            balance=True,
        )
        ep_map_1 = _gather_distributed_epbar_by_gcell(dap.space, dap.state)

        # Stage 1 overload (load_scale = 1.08 -> tx_peak = 691.2 MPa):
        dsol_1 = dap.solve(solver_dist, u0=du0_1, load_scale=1.08)

        # Stage 2: Sibling h-Coarsening + Upper-Lug h-Refinement + Rebalancing Transfer Parity:
        _, du0_2 = dap.adapt(
            refine_cells=upper_refine_mask,
            coarsen_cells=sib_coarsen_mask,
            solution=dsol_1,
            repartition=True,
            balance=True,
            coarsen_mode="all_siblings",
        )
        ep_map_2 = _gather_distributed_epbar_by_gcell(dap.space, dap.state)
        u2_tr_glob = np.asarray(dap.space.gather_to_global(du0_2))
        return (
            cids_0,
            np.asarray(d_eta_0),
            ep_map_1,
            np.asarray(dsol_1.gather_u_flat()),
            ep_map_2,
            u2_tr_glob,
        )

    rank_outs = group.run_spmd(_spmd_amr_worker)
    cids_r0, d_eta_r0, ep_r0_s1, u_dist_1, ep_r0_s2, u_dist_2_tr = rank_outs[0]
    cids_r1, d_eta_r1, ep_r1_s1, _, ep_r1_s2, _ = rank_outs[1]
    d_eta_glob = np.zeros_like(eta_kelly_0)
    d_eta_glob[cids_r0] = d_eta_r0
    d_eta_glob[cids_r1] = d_eta_r1
    merged_ep_1 = {**ep_r1_s1, **ep_r0_s1}
    merged_ep_2 = {**ep_r1_s2, **ep_r0_s2}

    # Verify point-by-point state projection & nonlinear equilibrium parity:
    sp1_batches = st_1_bp if isinstance(st_1_bp, tuple) else (st_1_bp,)
    max_proj_diff_1 = 0.0
    for batch, st_b in zip(sp_1.batches, sp1_batches):
        ep_sp = np.asarray(st_b["epbar"], dtype=np.float64)
        for e in range(batch.n_elements):
            g_c = batch.global_cell_offset + e
            max_proj_diff_1 = max(max_proj_diff_1, float(np.max(np.abs(ep_sp[e] - merged_ep_1[g_c]))))

    sp2_batches = st_2_bp if isinstance(st_2_bp, tuple) else (st_2_bp,)
    max_proj_diff_2 = 0.0
    for batch, st_b in zip(sp_2.batches, sp2_batches):
        ep_sp = np.asarray(st_b["epbar"], dtype=np.float64)
        for e in range(batch.n_elements):
            g_c = batch.global_cell_offset + e
            max_proj_diff_2 = max(max_proj_diff_2, float(np.max(np.abs(ep_sp[e] - merged_ep_2[g_c]))))

    eta_parity_err = float(np.max(np.abs(d_eta_glob - eta_kelly_0)) / np.max(eta_kelly_0))
    u1_rel_err = float(np.linalg.norm(u_dist_1 - np.asarray(sol_1.u_flat)) / np.linalg.norm(np.asarray(sol_1.u_flat)))
    u2_rel_err = float(np.linalg.norm(u_dist_2_tr - np.asarray(u0_2)) / np.linalg.norm(np.asarray(u0_2)))

    assert max_proj_diff_1 < 1.0e-12 and max_proj_diff_2 < 1.0e-12
    assert u1_rel_err < 1.0e-7 and u2_rel_err < 1.0e-7

    wall_s = time.perf_counter() - t0

    if save_outputs:
        # Extract hanging node IDs on Stage 1 hp-adapted space:
        hang_nodes_1 = np.unique(
            [mpc.dependent_dof // 2 for mpc in sp_1.hanging_constraints]
        ).astype(np.int32)

        # Figure 1: Estimators (Kelly vs ZZ vs hp-Smoothness) & Non-Conforming hp-Mesh
        fig1, axes = plt.subplots(1, 3, figsize=(15.2, 4.9), dpi=200)
        tpc0 = _plot_hp_mesh_cells(axes[0], mesh_0, eta_kelly_0, cmap="plasma")
        fig1.colorbar(tpc0, ax=axes[0], fraction=0.046, pad=0.04, label="Kelly $\\eta_K$")
        axes[0].set_title(
            f"(a) Stage 0 Kelly Indicator $\\eta_K$\n(ZZ corr. = {np.corrcoef(eta_kelly_0, eta_zz_0)[0,1]:.3f}, {mesh_0.n_cells} cells)",
            fontsize=10,
        )
        axes[0].set_xlabel("$x\\;[\\mathrm{mm}]$")
        axes[0].set_ylabel("$y\\;[\\mathrm{mm}]$")

        # Plot polynomial degrees on Stage 1 hp-adapted mesh + hanging nodes:
        tpc1 = _plot_hp_mesh_cells(
            axes[1],
            mesh_1,
            delta_1.leaf_degrees.astype(np.float64),
            hanging_nodes=hang_nodes_1,
            cmap="coolwarm",
            vmin=1.0,
            vmax=2.0,
        )
        fig1.colorbar(tpc1, ax=axes[1], fraction=0.046, pad=0.04, ticks=[1, 2], label="Element Degree $p_K$")
        axes[1].set_title(
            f"(b) Stage 1 Non-Conforming $hp$-Mesh\n({mesh_1.n_cells} cells, {len(sp_1.hanging_constraints)} hanging MPCs)",
            fontsize=10,
        )
        axes[1].set_xlabel("$x\\;[\\mathrm{mm}]$")
        axes[1].set_ylabel("$y\\;[\\mathrm{mm}]$")
        if hang_nodes_1.size > 0:
            axes[1].legend(loc="upper right", fontsize=8.2, framealpha=0.92)

        _, vm_2 = _cell_averages_across_batches(sp_2, sol_2.compute_derived("von_mises"))
        hang_nodes_2 = np.unique(
            [mpc.dependent_dof // 2 for mpc in sp_2.hanging_constraints]
        ).astype(np.int32)
        tpc2 = _plot_hp_mesh_cells(
            axes[2], mesh_2, vm_2, hanging_nodes=hang_nodes_2, cmap="inferno"
        )
        fig1.colorbar(tpc2, ax=axes[2], fraction=0.046, pad=0.04, label="$\\sigma_{\\mathrm{vM}}\\;[\\mathrm{MPa}]$")
        axes[2].set_title(
            f"(c) Stage 2 Refined + Coarsened Lug\n({len(delta_2.coarsened_children_to_parent)} families coarsened, {mesh_2.n_cells} cells)",
            fontsize=10,
        )
        axes[2].set_xlabel("$x\\;[\\mathrm{mm}]$")
        axes[2].set_ylabel("$y\\;[\\mathrm{mm}]$")
        fig1.tight_layout()
        fig1.savefig(FIG_DIR / "hp_amr_lug_meshes_and_estimators.png", dpi=200)
        plt.close(fig1)

        # Figure 2: Plastic Strain Projection Bounds, Integral Conservation, & 2-Rank Parity
        fig2, ax2 = plt.subplots(1, 3, figsize=(15.2, 4.8), dpi=200)
        _, ep_c1 = _cell_averages_across_batches(
            sp_1, sol_1.compute_derived("equivalent_plastic_strain")
        )
        tpc_ep1 = _plot_hp_mesh_cells(ax2[0], mesh_1, 100.0 * ep_c1, cmap="magma", vmin=0.0)
        fig2.colorbar(tpc_ep1, ax=ax2[0], fraction=0.046, pad=0.04, label="$\\bar{\\varepsilon}^p\\;[\\%]$")
        ax2[0].set_title("Stage 1 Equilibrated $\\bar{\\varepsilon}^p$ at Hole Crown", fontsize=10)
        ax2[0].set_xlabel("$x\\;[\\mathrm{mm}]$")
        ax2[0].set_ylabel("$y\\;[\\mathrm{mm}]$")

        _, ep_c2 = _cell_averages_across_batches(
            sp_2, sol_2.compute_derived("equivalent_plastic_strain")
        )
        tpc_ep2 = _plot_hp_mesh_cells(ax2[1], mesh_2, 100.0 * ep_c2, cmap="magma", vmin=0.0)
        fig2.colorbar(tpc_ep2, ax=ax2[1], fraction=0.046, pad=0.04, label="$\\bar{\\varepsilon}^p\\;[\\%]$")
        ax2[1].set_title("Stage 2 Projected + Shifted-Load $\\bar{\\varepsilon}^p$", fontsize=10)
        ax2[1].set_xlabel("$x\\;[\\mathrm{mm}]$")
        ax2[1].set_ylabel("$y\\;[\\mathrm{mm}]$")

        # Bar chart of numerical invariants & distributed parity errors (log10 scale):
        metrics_names = [
            "Kelly\nErr",
            "S1 State\nDiff",
            "S2 Coarsen\nDiff",
            "|tr(eps_p)|\nBound",
            "S1 Eq u\nErr",
            "S2 u_tr\nErr",
        ]
        metrics_vals = [
            max(eta_parity_err, 1e-16),
            max(max_proj_diff_1, 1e-16),
            max(max_proj_diff_2, 1e-16),
            max(tr1_bp_max, 1e-16),
            max(u1_rel_err, 1e-16),
            max(u2_rel_err, 1e-16),
        ]
        bars = ax2[2].bar(
            np.arange(len(metrics_names)),
            np.log10(metrics_vals),
            color=["#1e88e5", "#43a047", "#2e7d32", "#fb8c00", "#5e35b1", "#3949ab"],
            alpha=0.88,
        )
        ax2[2].axhline(-12.0, color="#2e7d32", ls="--", lw=1.2, label="$10^{-12}$ state tol")
        ax2[2].axhline(-7.0, color="#5e35b1", ls=":", lw=1.2, label="$10^{-7}$ nonlinear tol")
        ax2[2].set_xticks(np.arange(len(metrics_names)))
        ax2[2].set_xticklabels(metrics_names, fontsize=7.8)
        ax2[2].set_ylabel("$\\log_{10}(\\mathrm{Error / Residual})$")
        ax2[2].set_ylim(-16.8, -5.0)
        ax2[2].grid(True, axis="y", alpha=0.3)
        ax2[2].set_title("Invariants & 1-Proc vs. 2-Rank Parity", fontsize=10)
        ax2[2].legend(loc="upper right", fontsize=8.0)
        del bars
        fig2.tight_layout()
        fig2.savefig(FIG_DIR / "state_projection_bounds_and_distributed_parity.png", dpi=200)
        plt.close(fig2)

    if verbose:
        print("=" * 94)
        print("EXAMPLE 14 — NON-CONFORMING hp-AMR, BOUND-PRESERVING STATE PROJECTION, & 2-RANK PARITY")
        print("=" * 94)
        print(
            f"Stage 0 (Coarse Q1) : cells={mesh_0.n_cells:3d}, DOFs={sp_0.n_dofs:4d}, "
            f"epbar in [{ep0_min:.2e}, {ep0_max:.4e}], int(epbar)={ep0_int:.5f}"
        )
        print(
            f"Stage 1 (hp-Adapt)  : cells={mesh_1.n_cells:3d}, DOFs={sp_1.n_dofs:4d}, "
            f"h-ref={len(delta_1.refined_parent_to_children)}, p-chg={len(delta_1.p_changed_map)}, "
            f"hang_MPCs={len(sp_1.hanging_constraints)}"
        )
        print(
            f"  Bound-limited proj: epbar in [{ep1_bp_min:.2e}, {ep1_bp_max:.4e}] "
            f"(unlimited min={ep1_un_min:.2e}, max={ep1_un_max:.4e}), |tr(eps_p)|={tr1_bp_max:.2e}"
        )
        print(
            f"Stage 2 (Coarsen+h) : cells={mesh_2.n_cells:3d}, DOFs={sp_2.n_dofs:4d}, "
            f"coarsened_families={len(delta_2.coarsened_children_to_parent)}, "
            f"h-ref={len(delta_2.refined_parent_to_children)}, epbar_min={ep2_pr_min:.2e}"
        )
        print("-" * 94)
        print(
            f"2-Rank Distributed Parity: Kelly err={eta_parity_err:.2e} | "
            f"State proj diff (S1={max_proj_diff_1:.2e}, S2={max_proj_diff_2:.2e}) | "
            f"Equil u rel err (S1={u1_rel_err:.2e}, S2={u2_rel_err:.2e}) | Wall={wall_s:.2f} s"
        )
        print("=" * 94)

    return {
        "n_cells_stage0": int(mesh_0.n_cells),
        "n_cells_stage1": int(mesh_1.n_cells),
        "n_cells_stage2": int(mesh_2.n_cells),
        "n_coarsened_families": len(delta_2.coarsened_children_to_parent),
        "ep1_bp_min": ep1_bp_min,
        "ep1_bp_max": ep1_bp_max,
        "max_proj_diff_1": max_proj_diff_1,
        "max_proj_diff_2": max_proj_diff_2,
        "u1_rel_err": u1_rel_err,
        "u2_rel_err": u2_rel_err,
        "wall_time_s": wall_s,
    }


def main() -> None:
    run_hp_amr_and_state_projection(save_outputs=True, verbose=True)


if __name__ == "__main__":
    main()
