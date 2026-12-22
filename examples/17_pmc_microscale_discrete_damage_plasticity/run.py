"""Example 17: Microscale Discrete Cohesive XFEM Damage & Raghava Plasticity in a PMC RVE.

Models transverse tensile failure of a 2D plane-strain unidirectional carbon/epoxy
Polymer Matrix Composite (PMC) single-fiber Representative Volume Element (RVE) in
consistent microscale units ``[MPa, um, uN]``:
  - Square unit cell ``[0, L]^2`` with ``L = 10.0 um`` and centered carbon fiber of
    radius ``R_f = 3.78 um`` (fiber volume fraction ``V_f = pi * R_f^2 / L^2 = 0.449``).
  - Stiff elastic carbon fiber: ``LinearElasticity(E=230_000.0, nu=0.22, dim=2,
    formulation="plane_strain")``.
  - Pressure-sensitive elastoplastic epoxy matrix: ``TsaiWuPlasticity.polymer_raghava(
    E=3500.0, nu=0.35, sigmay_t=65.0, sigmay_c=95.0, H_iso=500.0, dim=2,
    formulation="plane_strain")`` dispatched via ``RegionPhysics``.
  - Discrete matrix micro-crack in the high-triaxiality tensile matrix ligament modeled
    via ``EvolvingCrack2D`` + ``CohesiveHeavisideEnrichment`` +
    ``XFEMCohesiveContribution(BilinearCohesiveLaw)`` (``sigma_max = 55.0 MPa``,
    ``G_Ic = 5.0 MPa*um = 5.0 J/m^2``), advancing discretely across matrix elements when
    crack-front cohesive opening reaches ``delta_crit`` while projecting matrix plastic
    history ``(eps_p, epbar)`` across newly cut elements via ``transfer_xfem_state``.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.lines import Line2D
import numpy as np

import femx as fx
from femx.cohesive import BilinearCohesiveLaw
from femx.fem.bcs import DirichletBC
from femx.physics import LinearElasticity, RegionPhysics, TsaiWuPlasticity
from femx.problem import SolverConfig
from femx.xfem.cohesive_crack import (
    CrackPropagationConfig,
    EvolvingCohesiveCrackProblem,
    EvolvingCrack2D,
)

jax.config.update("jax_enable_x64", True)

DEFAULT_FIG_DIR = Path(__file__).resolve().parent / "figures"


# ---------------------------------------------------------------------------
# 1. Shared Conforming 9-Block Q1 O-Grid PMC RVE Mesh Generator
# ---------------------------------------------------------------------------


def build_pmc_rve_mesh(
    L: float = 10.0,
    R_f: float = 3.78,
    m_side: int = 4,
    n_in: int = 1,
    n_out: int = 2,
    cell_type: str = "quad",
) -> fx.Mesh:
    """Build a conforming P1/Q1 O-grid mesh of ``[0, L]^2`` with circular fiber ``r <= R_f``.

    Tags:
      - ``1`` (``"fiber"``): interior core + 4 inner O-grid sectors (``r <= R_f``)
      - ``2`` (``"matrix"``): 4 outer O-grid sectors mapping ``r = R_f`` to ``[0, L]^2``
    """
    cx, cy = 0.5 * L, 0.5 * L
    c = 0.48 * R_f
    half_l = 0.5 * L

    def _grid_quads(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nx, ny = X.shape
        pts = np.column_stack([X.ravel(), Y.ravel()])
        idx = np.arange(nx * ny, dtype=np.int32).reshape(nx, ny)
        q0 = idx[:-1, :-1].ravel()
        q1 = idx[1:, :-1].ravel()
        q2 = idx[1:, 1:].ravel()
        q3 = idx[:-1, 1:].ravel()
        return pts, np.column_stack([q0, q1, q2, q3])

    u = np.linspace(-1.0, 1.0, m_side + 1)
    v_in = np.linspace(0.0, 1.0, n_in + 1)
    v_out = np.linspace(0.0, 1.0, n_out + 1)

    X0, Y0 = np.meshgrid(cx + c * u, cy + c * u, indexing="ij")
    blocks: list[tuple[np.ndarray, np.ndarray, int]] = [(X0, Y0, 1)]

    th_e = u * (0.25 * np.pi)
    th_n = 0.5 * np.pi + u * (0.25 * np.pi)
    th_w = np.pi + u * (0.25 * np.pi)
    th_s = -0.5 * np.pi + u * (0.25 * np.pi)

    x_strip = 0.915 * L
    dx_e = x_strip - cx
    ox_n = 0.5 * x_strip * (1.0 - u) - cx
    ox_s = 0.5 * x_strip * (1.0 + u) - cx

    sectors = [
        (
            np.full_like(u, c),
            c * u,
            R_f * np.cos(th_e),
            R_f * np.sin(th_e),
            np.full_like(u, dx_e),
            half_l * u,
        ),
        (
            -c * u,
            np.full_like(u, c),
            R_f * np.cos(th_n),
            R_f * np.sin(th_n),
            ox_n,
            np.full_like(u, half_l),
        ),
        (
            np.full_like(u, -c),
            -c * u,
            R_f * np.cos(th_w),
            R_f * np.sin(th_w),
            np.full_like(u, -half_l),
            -half_l * u,
        ),
        (
            c * u,
            np.full_like(u, -c),
            R_f * np.cos(th_s),
            R_f * np.sin(th_s),
            ox_s,
            np.full_like(u, -half_l),
        ),
    ]
    for ix, iy, rx, ry, ox, oy in sectors:
        Xi = cx + (1.0 - v_in[:, None]) * ix[None, :] + v_in[:, None] * rx[None, :]
        Yi = cy + (1.0 - v_in[:, None]) * iy[None, :] + v_in[:, None] * ry[None, :]
        Xo = cx + (1.0 - v_out[:, None]) * rx[None, :] + v_out[:, None] * ox[None, :]
        Yo = cy + (1.0 - v_out[:, None]) * ry[None, :] + v_out[:, None] * oy[None, :]
        blocks.append((Xi, Yi, 1))
        blocks.append((Xo, Yo, 2))

    # Structured axis-aligned outer tensile matrix ligament strip [x_strip, L] x [0, L]:
    X_lig, Y_lig = np.meshgrid(np.array([x_strip, L]), cy + half_l * u, indexing="ij")
    blocks.append((X_lig, Y_lig, 2))

    all_pts, all_cells, all_tags = [], [], []
    off = 0
    for Xb, Yb, tag in blocks:
        pts_b, cells_b = _grid_quads(Xb, Yb)
        all_pts.append(pts_b)
        all_cells.append(cells_b + off)
        all_tags.append(np.full(len(cells_b), tag, dtype=np.int32))
        off += len(pts_b)

    pts_raw = np.vstack(all_pts)
    cells_raw = np.vstack(all_cells)
    tags_raw = np.concatenate(all_tags)

    key = np.round(pts_raw * 1e9).astype(np.int64)
    _, uniq_idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(uniq_idx)
    inv_remap = np.empty_like(order)
    inv_remap[order] = np.arange(len(order))
    verts = pts_raw[uniq_idx[order]]
    cells = inv_remap[inv[cells_raw]].astype(np.int32)

    v0, v1, v2 = verts[cells[:, 0]], verts[cells[:, 1]], verts[cells[:, 2]]
    cross = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (
        v1[:, 1] - v0[:, 1]
    ) * (v2[:, 0] - v0[:, 0])
    cells[cross < 0.0] = cells[cross < 0.0][:, [0, 3, 2, 1]]

    if cell_type == "tri":
        tris = np.vstack([cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]]).astype(np.int32)
        tri_tags = np.concatenate([tags_raw, tags_raw]).astype(np.int32)
        return fx.Mesh(
            vertices=verts,
            cells=tris,
            cell_type=fx.CellType.TRIANGLE,
            cell_tags=tri_tags,
            region_names={"fiber": 1, "matrix": 2},
        )

    return fx.Mesh(
        vertices=verts,
        cells=cells,
        cell_type=fx.CellType.QUAD,
        cell_tags=tags_raw,
        region_names={"fiber": 1, "matrix": 2},
    )


# ---------------------------------------------------------------------------
# 2. Homogenization, Reaction, Energy, & Discontinuous XFEM Plotting Helpers
# ---------------------------------------------------------------------------


def _compute_step_homogenized_metrics(
    ecp: EvolvingCohesiveCrackProblem,
    sol: fx.Solution,
    L: float,
    E_f: float,
    nu_f: float,
    E_m: float,
    nu_m: float,
    K_n: float,
    sigma_max: float,
    G_Ic: float,
    *,
    include_spatial_fields: bool = False,
) -> dict[str, Any]:
    """Fast pure-NumPy homogenized stress, reaction, elastic energy, cohesive dissipation, & plastic stats."""
    space = ecp.space
    u_np = np.asarray(sol.u_flat, dtype=np.float64)
    tags = np.asarray(space.mesh.cell_tags, dtype=np.int32)
    verts_np = np.asarray(space.mesh.vertices, dtype=np.float64)
    right_node_mask = np.isclose(verts_np[:, 0], L, atol=1e-9)

    lam_f = E_f * nu_f / ((1.0 + nu_f) * (1.0 - 2.0 * nu_f))
    mu_f = E_f / (2.0 * (1.0 + nu_f))
    lam_m = E_m * nu_m / ((1.0 + nu_m) * (1.0 - 2.0 * nu_m))
    mu_m = E_m / (2.0 * (1.0 + nu_m))
    sqrt2 = math.sqrt(2.0)

    mat_st = sol.state.get("matrix") if isinstance(sol.state, dict) else None

    tot_vol = 0.0
    int_sxx = 0.0
    int_syy = 0.0
    int_sxy = 0.0
    psi_bulk = 0.0
    fx_right = 0.0
    epbar_vals: list[np.ndarray] = []
    cell_sxx = np.zeros((space.mesh.n_cells,), dtype=np.float64)
    prof_xs: list[np.ndarray] = []
    prof_uxs: list[np.ndarray] = []
    prof_sxxs: list[np.ndarray] = []

    for b_idx, batch in enumerate(space.batches):
        if batch.n_elements == 0:
            continue
        u_e = u_np[batch.elem_dofs_np].reshape(
            batch.n_elements, batch.n_assembled_local_shape_functions, 2
        )
        dphi_tr = np.asarray(batch.trial_dphi_dx, dtype=np.float64)
        grad_u = np.einsum("eqnd,enu->equd", dphi_tr, u_e)
        w_np = np.asarray(batch.geometry.JxW, dtype=np.float64)

        e11 = grad_u[..., 0, 0]
        e22 = grad_u[..., 1, 1]
        e33 = np.zeros_like(e11)
        ek4 = sqrt2 * 0.5 * (grad_u[..., 0, 1] + grad_u[..., 1, 0])

        b_tags = tags[batch.global_cell_indices]
        mat_rows = np.flatnonzero(b_tags == 2)
        st_b = mat_st.get(b_idx) if isinstance(mat_st, dict) else mat_st
        if mat_rows.size > 0 and st_b is not None and "eps_p" in st_b:
            eps_p_b = np.asarray(st_b["eps_p"], dtype=np.float64)
            e11 = e11.copy()
            e22 = e22.copy()
            e33 = e33.copy()
            ek4 = ek4.copy()
            e11[mat_rows] -= eps_p_b[..., 0]
            e22[mat_rows] -= eps_p_b[..., 1]
            e33[mat_rows] -= eps_p_b[..., 2]
            ek4[mat_rows] -= eps_p_b[..., 3]
            if "epbar" in st_b and st_b["epbar"].size > 0:
                epbar_vals.append(np.asarray(st_b["epbar"], dtype=np.float64).ravel())

        lam_e = np.where(b_tags == 1, lam_f, lam_m)[:, None]
        mu_e = np.where(b_tags == 1, mu_f, mu_m)[:, None]
        tr_e = e11 + e22 + e33
        sxx_q = lam_e * tr_e + 2.0 * mu_e * e11
        syy_q = lam_e * tr_e + 2.0 * mu_e * e22
        sxy_q = sqrt2 * mu_e * ek4
        sed_q = 0.5 * lam_e * (tr_e * tr_e) + mu_e * (
            e11 * e11 + e22 * e22 + e33 * e33 + ek4 * ek4
        )

        tot_vol += float(np.sum(w_np))
        int_sxx += float(np.sum(sxx_q * w_np))
        int_syy += float(np.sum(syy_q * w_np))
        int_sxy += float(np.sum(sxy_q * w_np))
        psi_bulk += float(np.sum(sed_q * w_np))

        if include_spatial_fields:
            w_cell = np.maximum(np.sum(w_np, axis=1), 1.0e-30)
            cell_sxx[batch.global_cell_indices] = np.sum(sxx_q * w_np, axis=1) / w_cell
            phi_tr = np.asarray(batch.trial_phi, dtype=np.float64)
            uq_x = (
                np.einsum("qn,en->eq", phi_tr, u_e[..., 0])
                if phi_tr.ndim == 2
                else np.einsum("eqn,en->eq", phi_tr, u_e[..., 0])
            )
            xq_np = np.asarray(batch.geometry.x_q, dtype=np.float64)
            eq_m = (w_np > 0.0) & (np.abs(xq_np[..., 1] - 5.0) <= 1.25)
            if np.any(eq_m):
                prof_xs.append(xq_np[..., 0][eq_m])
                prof_uxs.append(uq_x[eq_m])
                prof_sxxs.append(sxx_q[eq_m])

        n_std_loc = batch.n_std_shape_functions
        dphi_std = np.asarray(batch.test_dphi_dx[:, :, :n_std_loc, :], dtype=np.float64)
        is_right = right_node_mask[batch.cells_np[:, :n_std_loc]]
        if np.any(is_right):
            rx_ea = np.einsum(
                "eq,eqa,eq->ea", sxx_q, dphi_std[..., 0], w_np
            ) + np.einsum("eq,eqa,eq->ea", sxy_q, dphi_std[..., 1], w_np)
            fx_right += float(np.sum(rx_ea[is_right]))

    if epbar_vals:
        all_ep = np.concatenate(epbar_vals)
        epbar_min = float(np.min(all_ep))
        epbar_max = float(np.max(all_ep))
    else:
        epbar_min = 0.0
        epbar_max = 0.0

    delta_f = 2.0 * G_Ic / sigma_max
    coh_diss = 0.0
    coh_elastic = 0.0
    max_jump_x = 0.0
    if_xs: list[np.ndarray] = []
    if_dmgs: list[np.ndarray] = []

    for sc, st_c in zip(
        ecp.cohesive_contribution.to_batch_contributions(), ecp.cohesive_state
    ):
        if sc._n_elements == 0:
            continue
        u_e = u_np[sc._elem_dofs_np].reshape(sc._n_elements, sc._n_loc, sc._u_comp)
        dphi_j = np.asarray(sc._dphi_jump, dtype=np.float64)
        r_loc = np.asarray(sc._R_loc, dtype=np.float64)
        jump_u = np.einsum("eqa,ead->eqd", dphi_j, u_e)
        delta_loc = np.einsum("eqij,eqj->eqi", r_loc, jump_u)
        vm = np.asarray(sc._valid_mask, dtype=bool)
        dsw = np.asarray(sc._dsW, dtype=np.float64)

        if np.any(vm):
            max_jump_x = max(max_jump_x, float(np.max(np.abs(jump_u[..., 0][vm]))))
            dmg_q = (
                np.asarray(st_c["damage"], dtype=np.float64)
                if (isinstance(st_c, dict) and "damage" in st_c)
                else np.zeros_like(dsw)
            )
            dn_pos = np.maximum(delta_loc[..., 0], 0.0)
            tn_pos = (1.0 - dmg_q) * K_n * dn_pos
            tt_val = (1.0 - dmg_q) * K_n * delta_loc[..., 1]
            coh_el_q = 0.5 * (tn_pos * dn_pos + tt_val * delta_loc[..., 1])
            coh_elastic += float(np.sum(np.where(vm, coh_el_q * dsw, 0.0)))

            if isinstance(st_c, dict) and "kappa" in st_c:
                kap_q = np.minimum(np.asarray(st_c["kappa"], dtype=np.float64), delta_f)
                g_diss_q = 0.5 * dmg_q * sigma_max * kap_q
                coh_diss += float(np.sum(np.where(vm, g_diss_q * dsw, 0.0)))

            if include_spatial_fields and sc.batch.cut_quadrature is not None:
                x_if = np.asarray(sc.batch.cut_quadrature.interface.x_q, dtype=np.float64)
                if_xs.append(x_if[vm])
                if_dmgs.append(dmg_q[vm])

    out: dict[str, Any] = {
        "area_um2": tot_vol,
        "sigma_xx_mpa": int_sxx / tot_vol,
        "sigma_yy_mpa": int_syy / tot_vol,
        "sigma_xy_mpa": int_sxy / tot_vol,
        "reaction_sigma_xx_mpa": fx_right / L,
        "psi_elastic_total": psi_bulk + coh_elastic,
        "psi_elastic_bulk": psi_bulk,
        "dissipation_cohesive": coh_diss,
        "epbar_min": epbar_min,
        "epbar_max": epbar_max,
        "max_jump_ux_um": max_jump_x,
    }
    if include_spatial_fields:
        px = np.concatenate(prof_xs)
        pux = np.concatenate(prof_uxs)
        psx = np.concatenate(prof_sxxs)
        ord_p = np.argsort(px)
        out["cell_sxx"] = cell_sxx
        out["prof_x"] = px[ord_p]
        out["prof_ux"] = pux[ord_p]
        out["prof_sxx"] = psx[ord_p]
        out["if_x_q"] = np.concatenate(if_xs, axis=0) if if_xs else np.empty((0, 2))
        out["if_damage"] = np.concatenate(if_dmgs, axis=0) if if_dmgs else np.empty((0,))
    return out


def _extract_equatorial_xfem_profile(
    sol: fx.Solution,
    y_center: float = 5.0,
    y_half_band: float = 1.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample active bulk quadrature points near ``y == y_center`` sorted by ``x``."""
    batch_fields = sol._quadrature_primary_fields_batches()
    sig_fo = sol.compute_derived("stress")

    xs: list[np.ndarray] = []
    uxs: list[np.ndarray] = []
    sxxs: list[np.ndarray] = []
    for (u_q, _, geom), bv_sig in zip(batch_fields, sig_fo.block_values):
        xq = np.asarray(geom.x_q, dtype=np.float64)
        jxw = np.asarray(geom.JxW, dtype=np.float64)
        uq = np.asarray(u_q, dtype=np.float64)
        sq = np.asarray(bv_sig, dtype=np.float64)
        mask = (jxw > 0.0) & (np.abs(xq[..., 1] - y_center) <= y_half_band)
        if np.any(mask):
            xs.append(xq[..., 0][mask])
            uxs.append(uq[..., 0][mask])
            sxxs.append(sq[..., 0, 0][mask])

    x_arr = np.concatenate(xs)
    ux_arr = np.concatenate(uxs)
    sxx_arr = np.concatenate(sxxs)
    order = np.argsort(x_arr)
    return x_arr[order], ux_arr[order], sxx_arr[order]


def _extract_matrix_cell_epbar(
    space: fx.xfem.XFEMSpace,
    state: Any,
) -> np.ndarray:
    """Compute volume-weighted cell-average ``epbar`` across all mesh cells (0 in fiber)."""
    n_cells = space.mesh.n_cells
    cell_ep = np.zeros((n_cells,), dtype=np.float64)
    if not isinstance(state, dict) or state.get("matrix") is None:
        return cell_ep
    mat_st = state["matrix"]
    tags = np.asarray(space.mesh.cell_tags, dtype=np.int32)
    for b_idx, batch in enumerate(space.batches):
        st_b = mat_st.get(b_idx) if isinstance(mat_st, dict) else mat_st
        if st_b is None or "epbar" not in st_b or st_b["epbar"].size == 0:
            continue
        ep_b = np.asarray(st_b["epbar"], dtype=np.float64)
        w_all = np.asarray(batch.geometry.JxW, dtype=np.float64)
        mat_rows = np.flatnonzero(tags[batch.global_cell_indices] == 2)
        for k_i, r_loc in enumerate(mat_rows):
            g_c = int(batch.global_cell_indices[r_loc])
            w_row = w_all[r_loc]
            w_sum = float(np.sum(w_row))
            if w_sum > 0.0:
                cell_ep[g_c] = float(np.sum(ep_b[k_i] * w_row) / w_sum)
    return cell_ep


def _plot_quad_cell_field(
    ax: plt.Axes,
    mesh: fx.Mesh,
    cell_vals: np.ndarray,
    *,
    u_disp: np.ndarray | None = None,
    disp_scale: float = 1.0,
    R_f: float = 3.78,
    L: float = 10.0,
    crack_verts: np.ndarray | None = None,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    edge_alpha: float = 0.22,
):
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if u_disp is not None:
        verts = verts + disp_scale * u_disp
    cells = mesh.cells
    if cells.shape[1] == 3:
        tri_obj = mtri.Triangulation(verts[:, 0], verts[:, 1], cells)
        tpc = ax.tripcolor(
            tri_obj, facecolors=cell_vals, shading="flat", cmap=cmap, vmin=vmin, vmax=vmax
        )
    else:
        pts_disc = verts[cells].reshape(-1, 2)
        vals_rep = np.repeat(cell_vals, 4)
        e_base = (np.arange(mesh.n_cells) * 4)[:, None]
        tris = np.vstack(
            [
                np.hstack([e_base + 0, e_base + 1, e_base + 2]),
                np.hstack([e_base + 0, e_base + 2, e_base + 3]),
            ]
        )
        tri_obj = mtri.Triangulation(pts_disc[:, 0], pts_disc[:, 1], tris)
        tpc = ax.tripcolor(
            tri_obj, vals_rep, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax
        )
    if edge_alpha > 0.0:
        for c_row in cells:
            poly = verts[np.append(c_row, c_row[0])]
            ax.plot(poly[:, 0], poly[:, 1], color="k", lw=0.35, alpha=edge_alpha)
    if u_disp is None:
        th = np.linspace(0.0, 2.0 * np.pi, 180)
        ax.plot(
            0.5 * L + R_f * np.cos(th),
            0.5 * L + R_f * np.sin(th),
            "w--",
            lw=1.2,
            alpha=0.9,
        )
    if crack_verts is not None:
        ax.plot(
            crack_verts[:, 0],
            crack_verts[:, 1],
            color="#ff1744",
            lw=2.6,
            solid_capstyle="round",
            label="Cohesive XFEM crack",
        )
    ax.set_aspect("equal")
    return tpc


# ---------------------------------------------------------------------------
# 3. Reusable Discrete PMC Microscale Simulation Driver
# ---------------------------------------------------------------------------


def run_pmc_discrete_simulation(
    *,
    save_outputs: bool = True,
    fig_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the 2D microscale PMC discrete cohesive-XFEM + matrix-plasticity benchmark."""
    t_wall0 = time.perf_counter()
    out_dir = DEFAULT_FIG_DIR if fig_dir is None else Path(fig_dir)
    if save_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Geometry & material constants in consistent [MPa, um, uN] microscale units:
    L = 10.0
    R_f = 3.78
    E_f, nu_f = 230_000.0, 0.22
    E_m, nu_m = 3_500.0, 0.35
    sigmay_t, sigmay_c, H_iso = 65.0, 95.0, 500.0
    sigma_max, tau_max = 55.0, 65.0
    G_Ic, G_IIc = 5.0, 8.0
    K_n = 2.0e5

    E_m_ps = E_m / (1.0 - nu_m * nu_m)
    l_cz_est = E_m_ps * G_Ic / (sigma_max * sigma_max)
    delta_0 = sigma_max / K_n
    delta_f = 2.0 * G_Ic / sigma_max

    mesh = build_pmc_rve_mesh(L=L, R_f=R_f, m_side=4, n_in=1, n_out=2, cell_type="quad")
    fiber_phys = LinearElasticity(E=E_f, nu=nu_f, dim=2, formulation="plane_strain")
    matrix_plast = TsaiWuPlasticity.polymer_raghava(
        E=E_m,
        nu=nu_m,
        sigmay_t=sigmay_t,
        sigmay_c=sigmay_c,
        H_iso=H_iso,
        dim=2,
        formulation="plane_strain",
    )
    # Linear isotropic hardening converges to < 1e-15 in 4 Newton + 1 polish steps:
    matrix_plast._return_map_iters = 4
    physics = RegionPhysics(mesh, {"fiber": fiber_phys, "matrix": matrix_plast})

    # Displacement-controlled transverse tension along +x:
    bcs = [
        DirichletBC.from_predicate(
            mesh, lambda x: np.isclose(x[:, 0], 0.0), value=0.0, component=0
        ),
        DirichletBC.from_predicate(
            mesh, lambda x: np.isclose(x[:, 1], 0.0), value=0.0, component=1
        ),
        DirichletBC.from_predicate(
            mesh, lambda x: np.isclose(x[:, 0], L), value=1.0, component=0
        ),
    ]

    # Pre-existing micro-defect in the high-stress tensile matrix ligament (x = 9.58 um):
    x_crack = 9.58
    crack0 = EvolvingCrack2D([[x_crack, 10.0], [x_crack, 7.60]], is_open_start=True)
    cohesive_law = BilinearCohesiveLaw(
        K_n=K_n,
        K_t=K_n,
        sigma_max=sigma_max,
        tau_max=tau_max,
        G_Ic=G_Ic,
        G_IIc=G_IIc,
        eta_visc=2.0e-4,
        dim=2,
    )
    prop_cfg = CrackPropagationConfig(
        opening_threshold=delta_0,
        extension_length=7.65,
        direction_mode="coplanar",
        max_extensions_per_step=1,
    )

    ecp = EvolvingCohesiveCrackProblem(
        mesh,
        physics,
        crack=crack0,
        cohesive_law=cohesive_law,
        propagation=prop_cfg,
        dirichlet_bcs=bcs,
        quadrature_degree=2,
        n_subrefinements=0,
    )
    solver = SolverConfig(
        method="gmres",
        preconditioner="block_jacobi",
        gmres_restart=18,
        max_iter=180,
        line_search=True,
        nonlinear_max_iter=25,
        nonlinear_rtol=1.0e-7,
        nonlinear_atol=1.0e-9,
    )

    eps_schedule = np.array(
        [0.0010, 0.0030, 0.0055, 0.0080, 0.0125, 0.0200, 0.0300],
        dtype=np.float64,
    )

    history_rows: list[dict[str, Any]] = []
    w_ext_cum = 0.0
    d_plast_cum = 0.0
    prev_eps = 0.0
    prev_sxx = 0.0
    prev_psi_e = 0.0
    prev_d_coh = 0.0
    total_newton_iters = 0

    for k, eps_bar in enumerate(eps_schedule):
        dvals = [
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(float(eps_bar * L), dtype=jnp.float64),
        ]
        res = ecp.step(1.0, solver=solver, dirichlet_values=dvals)
        sol = res.solution
        assert bool(sol.solver_info.converged), f"Step {k} failed to converge."

        is_last = k == (len(eps_schedule) - 1)
        m = _compute_step_homogenized_metrics(
            ecp,
            sol,
            L,
            E_f,
            nu_f,
            E_m,
            nu_m,
            K_n,
            sigma_max,
            G_Ic,
            include_spatial_fields=is_last,
        )
        area_tot = m["area_um2"]
        sxx = m["sigma_xx_mpa"]
        dw_ext = 0.5 * (prev_sxx + sxx) * (float(eps_bar) - prev_eps) * area_tot
        w_ext_cum += dw_ext

        d_psi = m["psi_elastic_total"] - prev_psi_e
        d_coh_inc = max(0.0, m["dissipation_cohesive"] - prev_d_coh)
        d_plast_inc = max(0.0, dw_ext - d_psi - d_coh_inc)
        d_plast_cum += d_plast_inc

        prev_eps = float(eps_bar)
        prev_sxx = sxx
        prev_psi_e = m["psi_elastic_total"]
        prev_d_coh = max(prev_d_coh, m["dissipation_cohesive"])
        n_it = int(sol.solver_info.iterations)
        total_newton_iters += n_it

        history_rows.append(
            {
                "step": k,
                "eps_xx": float(eps_bar),
                "sigma_xx_mpa": sxx,
                "reaction_sigma_xx_mpa": m["reaction_sigma_xx_mpa"],
                "crack_length_um": float(res.crack.length),
                "n_extensions": int(res.n_extensions),
                "crack_extended": bool(res.crack_extended),
                "front_opening_um": float(res.metrics.front_opening),
                "opening_ratio": float(res.metrics.opening_ratio),
                "max_cohesive_damage": float(res.metrics.max_damage),
                "max_jump_ux_um": m["max_jump_ux_um"],
                "epbar_min": m["epbar_min"],
                "epbar_max": m["epbar_max"],
                "psi_elastic": m["psi_elastic_total"],
                "dissipation_plastic": d_plast_cum,
                "dissipation_cohesive": prev_d_coh,
                "external_work": w_ext_cum,
                "n_dofs": int(ecp.space.n_dofs),
                "n_enr_dofs": int(ecp.space.n_enr_dofs),
                "newton_iters": n_it,
            }
        )

    # Extract final post-peak spatial fields & equatorial jump profile (already computed in NumPy):
    final_sol = ecp.step_history[-1].solution
    final_cell_sxx = m["cell_sxx"]
    final_cell_ep = _extract_matrix_cell_epbar(ecp.space, final_sol.state)
    prof_x, prof_ux, prof_sxx = m["prof_x"], m["prof_ux"], m["prof_sxx"]
    if_x_fin, if_dmg_fin = m["if_x_q"], m["if_damage"]

    # Compute fiber volume fraction directly from base mesh quadrature:
    base_sp = ecp.space.base_space
    f_area = float(jnp.sum(base_sp.geometry.JxW[mesh.cell_tags == 1]))
    tot_area = float(jnp.sum(base_sp.geometry.JxW))
    vf_mesh = f_area / tot_area

    sxx_arr = np.array([r["sigma_xx_mpa"] for r in history_rows])
    rxn_arr = np.array([r["reaction_sigma_xx_mpa"] for r in history_rows])
    eps_arr = np.array([r["eps_xx"] for r in history_rows])
    peak_idx = int(np.argmax(sxx_arr))
    E_T_init = float(sxx_arr[0] / eps_arr[0])
    rxn_rel_err = float(
        np.max(np.abs(sxx_arr - rxn_arr) / np.maximum(np.abs(sxx_arr), 1.0))
    )
    wall_s = time.perf_counter() - t_wall0

    summary = {
        "model": "discrete_cohesive_xfem_raghava_plasticity",
        "units": {"length": "um", "stress": "MPa", "force": "uN", "G_c": "MPa*um (J/m^2)"},
        "L_um": L,
        "R_f_um": R_f,
        "V_f_exact": float(math.pi * R_f * R_f / (L * L)),
        "V_f_mesh": vf_mesh,
        "n_cells": int(mesh.n_cells),
        "n_vertices": int(mesh.n_vertices),
        "E_f_mpa": E_f,
        "E_m_mpa": E_m,
        "sigma_max_mpa": sigma_max,
        "G_Ic_mpa_um": G_Ic,
        "l_cz_est_um": l_cz_est,
        "delta_0_um": delta_0,
        "delta_f_um": delta_f,
        "E_T_initial_mpa": E_T_init,
        "peak_sigma_xx_mpa": float(sxx_arr[peak_idx]),
        "eps_at_peak": float(eps_arr[peak_idx]),
        "final_sigma_xx_mpa": float(sxx_arr[-1]),
        "initial_crack_length_um": float(crack0.length),
        "final_crack_length_um": float(ecp.crack.length),
        "total_extensions": int(sum(r["n_extensions"] for r in history_rows)),
        "max_jump_ux_um": float(history_rows[-1]["max_jump_ux_um"]),
        "max_epbar": float(max(r["epbar_max"] for r in history_rows)),
        "min_epbar": float(min(r["epbar_min"] for r in history_rows)),
        "final_psi_elastic": float(history_rows[-1]["psi_elastic"]),
        "final_dissipation_plastic": float(history_rows[-1]["dissipation_plastic"]),
        "final_dissipation_cohesive": float(history_rows[-1]["dissipation_cohesive"]),
        "final_external_work": float(history_rows[-1]["external_work"]),
        "max_reaction_homog_rel_err": rxn_rel_err,
        "initial_dofs": int(history_rows[0]["n_dofs"]),
        "final_dofs": int(history_rows[-1]["n_dofs"]),
        "total_newton_iters": total_newton_iters,
        "wall_time_s": wall_s,
        "history": history_rows,
        "equatorial_profile": {
            "x_um": prof_x.tolist(),
            "u_x_um": prof_ux.tolist(),
            "sigma_xx_mpa": prof_sxx.tolist(),
        },
    }

    if save_outputs:
        # Figure 1: RVE Schematic + Homogenized Stress & Crack Growth History
        fig1, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=200)
        tag_vals = np.where(mesh.cell_tags == 1, 1.0, 0.25)
        _plot_quad_cell_field(
            ax0,
            mesh,
            tag_vals,
            R_f=R_f,
            L=L,
            crack_verts=ecp.crack.vertices,
            cmap="Blues",
            vmin=0.0,
            vmax=1.2,
            edge_alpha=0.35,
        )
        ax0.plot(
            crack0.vertices[:, 0],
            crack0.vertices[:, 1],
            color="#ffea00",
            lw=3.2,
            label=f"Initial flaw ($a_0={crack0.length:.2f}\\,\\mu$m)",
        )
        ax0.set_title(
            f"PMC Single-Fiber RVE ($V_f={vf_mesh:.2f}$, {mesh.n_cells} Q1 cells)\n"
            "Carbon Fiber + Raghava Epoxy + Evolving Cohesive XFEM Crack",
            fontsize=10.5,
        )
        ax0.set_xlabel("$x\\;[\\mu\\mathrm{m}]$")
        ax0.set_ylabel("$y\\;[\\mu\\mathrm{m}]$")
        ax0.legend(loc="lower left", fontsize=8.5, framealpha=0.92)

        ax1.plot(
            100.0 * eps_arr,
            sxx_arr,
            "o-",
            color="#1565c0",
            lw=2.2,
            ms=5.5,
            label="Homogenized $\\bar{\\sigma}_{xx}$ (vol. avg.)",
        )
        ax1.plot(
            100.0 * eps_arr,
            rxn_arr,
            "s--",
            color="#00897b",
            lw=1.4,
            ms=4.0,
            label="Boundary reaction $F_x / L$",
        )
        ext_mask = np.array([r["crack_extended"] for r in history_rows], dtype=bool)
        if np.any(ext_mask):
            ax1.scatter(
                100.0 * eps_arr[ext_mask],
                sxx_arr[ext_mask],
                s=85,
                facecolors="none",
                edgecolors="#d50000",
                lw=2.0,
                zorder=5,
                label="Crack extension step",
            )
        ax1_r = ax1.twinx()
        c_len = np.array([r["crack_length_um"] for r in history_rows])
        ax1_r.step(
            100.0 * eps_arr,
            c_len,
            where="post",
            color="#d50000",
            lw=1.9,
            alpha=0.85,
            label="Crack length $a\\;[\\mu\\mathrm{m}]$",
        )
        ax1.set_xlabel("Macroscopic Transverse Strain $\\bar{\\varepsilon}_{xx}\\;[\\%]$")
        ax1.set_ylabel("Homogenized Transverse Stress $\\bar{\\sigma}_{xx}\\;[\\mathrm{MPa}]$", color="#1565c0")
        ax1_r.set_ylabel("Cohesive Crack Length $a\\;[\\mu\\mathrm{m}]$", color="#d50000")
        ax1.grid(True, alpha=0.28)
        ax1.set_title(
            f"Transverse Response ($\\bar{{E}}_T={E_T_init/1e3:.2f}\\,\\mathrm{{GPa}}$, "
            f"$\\bar{{\\sigma}}_{{xx}}^{{\\max}}={sxx_arr[peak_idx]:.1f}\\,\\mathrm{{MPa}}$)",
            fontsize=10.5,
        )
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax1_r.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.2, framealpha=0.92)
        fig1.tight_layout()
        fig1.savefig(out_dir / "pmc_discrete_rve_schematic_and_curve.png", dpi=200)
        plt.close(fig1)

        # Figure 2: Post-Peak Stress Relief, Projected Plastic Strain, & Energy Budget
        fig2, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), dpi=200)
        tpc0 = _plot_quad_cell_field(
            axes[0],
            mesh,
            final_cell_sxx,
            R_f=R_f,
            L=L,
            crack_verts=ecp.crack.vertices,
            cmap="RdYlBu_r",
        )
        if if_x_fin.shape[0] > 0:
            axes[0].scatter(
                if_x_fin[:, 0],
                if_x_fin[:, 1],
                c=if_dmg_fin,
                cmap="inferno",
                vmin=0.0,
                vmax=1.0,
                s=22,
                zorder=6,
            )
        fig2.colorbar(tpc0, ax=axes[0], fraction=0.046, pad=0.04, label="$\\sigma_{xx}\\;[\\mathrm{MPa}]$")
        axes[0].set_title("Post-Peak $\\sigma_{xx}$ & Wake Unloading\n($\\bar{\\varepsilon}_{xx}=3.0\\%$)", fontsize=10)
        axes[0].set_xlabel("$x\\;[\\mu\\mathrm{m}]$")
        axes[0].set_ylabel("$y\\;[\\mu\\mathrm{m}]$")

        tpc1 = _plot_quad_cell_field(
            axes[1],
            mesh,
            100.0 * final_cell_ep,
            R_f=R_f,
            L=L,
            crack_verts=ecp.crack.vertices,
            cmap="magma",
            vmin=0.0,
        )
        fig2.colorbar(tpc1, ax=axes[1], fraction=0.046, pad=0.04, label="$\\bar{\\varepsilon}^p\\;[\\%]$")
        axes[1].set_title(
            f"Projected Matrix Plastic Strain $\\bar{{\\varepsilon}}^p$\n"
            f"($\\min \\bar{{\\varepsilon}}^p = {summary['min_epbar']:.1e} \\geq 0$)",
            fontsize=10,
        )
        axes[1].set_xlabel("$x\\;[\\mu\\mathrm{m}]$")
        axes[1].set_ylabel("$y\\;[\\mu\\mathrm{m}]$")

        axes[2].plot(
            100.0 * eps_arr,
            [r["external_work"] for r in history_rows],
            "k-",
            lw=2.1,
            label="External work $W_{\\mathrm{ext}}$",
        )
        axes[2].plot(
            100.0 * eps_arr,
            [r["psi_elastic"] for r in history_rows],
            "o-",
            color="#1e88e5",
            lw=1.8,
            ms=4.5,
            label="Elastic energy $\\Psi_e$",
        )
        axes[2].plot(
            100.0 * eps_arr,
            [r["dissipation_cohesive"] for r in history_rows],
            "s-",
            color="#e53935",
            lw=1.8,
            ms=4.5,
            label="Discrete cohesive $\\mathcal{D}_{\\mathrm{coh}}$",
        )
        axes[2].plot(
            100.0 * eps_arr,
            [r["dissipation_plastic"] for r in history_rows],
            "^-",
            color="#fb8c00",
            lw=1.8,
            ms=4.5,
            label="Matrix plastic $\\mathcal{D}_p$",
        )
        axes[2].axhline(
            G_Ic * L,
            color="#e53935",
            ls=":",
            lw=1.2,
            label=f"$G_{{Ic}} L = {G_Ic * L:.1f}\\,\\mathrm{{MPa\\cdot\\mu m^2}}$",
        )
        axes[2].set_title("RVE Energy Partition vs. Strain", fontsize=10)
        axes[2].set_xlabel("Macroscopic Strain $\\bar{\\varepsilon}_{xx}\\;[\\%]$")
        axes[2].set_ylabel("Energy per Unit Thickness $[\\mathrm{MPa\\cdot\\mu m^2}]$")
        axes[2].grid(True, alpha=0.28)
        axes[2].legend(loc="upper left", fontsize=8.0, framealpha=0.92)
        fig2.tight_layout()
        fig2.savefig(out_dir / "pmc_discrete_fields_and_energies.png", dpi=200)
        plt.close(fig2)

        metrics_path = out_dir / "pmc_discrete_metrics.json"
        metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if verbose:
        print("=" * 94)
        print("EXAMPLE 17 — MICROSCALE PMC RVE: DISCRETE COHESIVE XFEM + RAGHAVA MATRIX PLASTICITY")
        print("=" * 94)
        print(
            f"RVE: L={L:.1f} um, R_f={R_f:.2f} um (V_f={vf_mesh:.4f}), cells={mesh.n_cells}, "
            f"l_cz~{l_cz_est:.2f} um, delta_0={delta_0:.2e} um, delta_f={delta_f:.3f} um"
        )
        print(
            f"{'Step':>4s} | {'eps_xx [%]':>10s} | {'sig_xx [MPa]':>12s} | {'F_x/L [MPa]':>11s} | "
            f"{'a [um]':>7s} | {'ext':>3s} | {'d_coh':>6s} | {'epbar_max':>9s} | {'DOFs':>5s} | {'Iters':>5s}"
        )
        print("-" * 94)
        for r in history_rows:
            print(
                f"{r['step']:4d} | {100.0 * r['eps_xx']:10.3f} | {r['sigma_xx_mpa']:12.3f} | "
                f"{r['reaction_sigma_xx_mpa']:11.3f} | {r['crack_length_um']:7.3f} | "
                f"{r['n_extensions']:3d} | {r['max_cohesive_damage']:6.3f} | "
                f"{r['epbar_max']:9.3e} | {r['n_dofs']:5d} | {r['newton_iters']:5d}"
            )
        print("-" * 94)
        print(
            f"Initial transverse modulus E_T = {E_T_init:.1f} MPa | "
            f"Peak strength = {summary['peak_sigma_xx_mpa']:.2f} MPa @ eps = {100.0*summary['eps_at_peak']:.2f}%"
        )
        print(
            f"Reaction parity max rel. err   = {rxn_rel_err:.2e} | "
            f"Projected epbar min = {summary['min_epbar']:.2e} (>= 0)"
        )
        print(
            f"Final energies [MPa*um^2]: W_ext={summary['final_external_work']:.2f}, "
            f"Psi_e={summary['final_psi_elastic']:.2f}, D_p={summary['final_dissipation_plastic']:.2f}, "
            f"D_coh={summary['final_dissipation_cohesive']:.2f} | Wall time = {wall_s:.2f} s"
        )
        print("=" * 94)

    return summary


def main() -> None:
    run_pmc_discrete_simulation(save_outputs=True, verbose=True)


if __name__ == "__main__":
    main()
