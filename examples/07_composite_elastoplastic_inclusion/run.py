"""Example 07: Heterogeneous Composite Plate with an Elastoplastic Orthotropic Inclusion.

Demonstrates:
  - Conforming multi-region mesh with named physical subdomains & boundary tags
  - Compositional ``fx.RegionPhysics`` combining isotropic ``LinearElasticity``
    (matrix) and Hill 1948 ``OrthotropicPlasticity`` (rotated inclusion)
  - Incremental elastoplastic loading & unloading with residual stress lock-in
  - Interface-discontinuous post-processing (``nodal_values(..., by_region=True)``,
    ``element_nodal_values("consistent_l2")``, and ``export_vtu(..., split_interfaces=True)``)
  - End-to-end reverse-mode AD sensitivities across both regions via
    ``Problem.differentiable_solve()`` verified against central finite differences
"""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyArrowPatch, Patch
import numpy as np

import femx as fx

jax.config.update("jax_enable_x64", True)

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Conforming Quarter-Plate O-Grid Mesh (Circular Inclusion r <= a)
# ---------------------------------------------------------------------------


def build_composite_ogrid_mesh(
    L: float = 100.0,
    a: float = 30.0,
    m: int = 8,
    n_in: int = 6,
    n_out: int = 12,
) -> fx.Mesh:
    """Build a conforming Q1 quad mesh of [0, L]^2 with a circular inclusion r <= a.

    Uses a 5-block quarter O-grid:
      - Blocks 0, 1, 2: interior inclusion (r <= a), tagged ``"inclusion"`` (1)
      - Blocks 3, 4: exterior matrix (r >= a), tagged ``"matrix"`` (2)
    """
    c = 0.45 * a

    def _grid_quads(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nx, ny = X.shape
        pts = np.column_stack([X.ravel(), Y.ravel()])
        idx = np.arange(nx * ny, dtype=np.int32).reshape(nx, ny)
        q0 = idx[:-1, :-1].ravel()
        q1 = idx[1:, :-1].ravel()
        q2 = idx[1:, 1:].ravel()
        q3 = idx[:-1, 1:].ravel()
        return pts, np.column_stack([q0, q1, q2, q3])

    u = np.linspace(0.0, 1.0, m + 1)
    v_in = np.linspace(0.0, 1.0, n_in + 1)
    # Mild radial grading in matrix for sharp interface resolution
    s_raw = np.linspace(0.0, 1.0, n_out + 1)
    v_out = 0.65 * s_raw + 0.35 * (s_raw**1.8)

    # Block 0: inner core square [0, c] x [0, c]
    X0, Y0 = np.meshgrid(c * u, c * u, indexing="ij")

    # Arc points for theta in [0, pi/4] and [pi/4, pi/2]
    th_r = u * (0.25 * np.pi)
    arc_rx, arc_ry = a * np.cos(th_r), a * np.sin(th_r)
    th_t = (1.0 - u) * (0.25 * np.pi) + 0.25 * np.pi  # pi/2 -> pi/4 as u: 0 -> 1
    arc_tx, arc_ty = a * np.cos(th_t), a * np.sin(th_t)

    # Block 1: right inclusion wedge (inner edge x=c, y=c*u -> arc theta in [0, pi/4])
    X1 = (1.0 - v_in[:, None]) * c + v_in[:, None] * arc_rx[None, :]
    Y1 = (1.0 - v_in[:, None]) * (c * u[None, :]) + v_in[:, None] * arc_ry[None, :]

    # Block 2: top inclusion wedge (inner edge x=c*u, y=c -> arc theta in [pi/2, pi/4])
    X2 = (1.0 - v_in[:, None]) * (c * u[None, :]) + v_in[:, None] * arc_tx[None, :]
    Y2 = (1.0 - v_in[:, None]) * c + v_in[:, None] * arc_ty[None, :]
    # Transpose Block 2 so CCW orientation is preserved (x increases with i, y with j)
    X2, Y2 = X2.T, Y2.T

    # Outer square boundary edges corresponding to theta in [0, pi/4] and [pi/2, pi/4]
    out_rx = np.full_like(u, L)
    out_ry = L * np.tan(th_r)
    out_tx = L / np.tan(th_t)
    out_ty = np.full_like(u, L)

    # Block 3: right matrix (arc_r -> x=L)
    X3 = (1.0 - v_out[:, None]) * arc_rx[None, :] + v_out[:, None] * out_rx[None, :]
    Y3 = (1.0 - v_out[:, None]) * arc_ry[None, :] + v_out[:, None] * out_ry[None, :]

    # Block 4: top matrix (arc_t -> y=L)
    X4 = (1.0 - v_out[:, None]) * arc_tx[None, :] + v_out[:, None] * out_tx[None, :]
    Y4 = (1.0 - v_out[:, None]) * arc_ty[None, :] + v_out[:, None] * out_ty[None, :]
    X4, Y4 = X4.T, Y4.T

    blocks = [
        (X0, Y0, 1),
        (X1, Y1, 1),
        (X2, Y2, 1),
        (X3, Y3, 2),
        (X4, Y4, 2),
    ]

    all_pts = []
    all_cells = []
    all_tags = []
    offset = 0
    for Xb, Yb, tag in blocks:
        pts_b, cells_b = _grid_quads(Xb, Yb)
        all_pts.append(pts_b)
        all_cells.append(cells_b + offset)
        all_tags.append(np.full(len(cells_b), tag, dtype=np.int32))
        offset += len(pts_b)

    pts_raw = np.vstack(all_pts)
    cells_raw = np.vstack(all_cells)
    tags_raw = np.concatenate(all_tags)

    # Deduplicate shared interface vertices via quantized coordinates.
    key = np.round(pts_raw * 1e9).astype(np.int64)
    _, uniq_idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(uniq_idx)
    inv_remap = np.empty_like(order)
    inv_remap[order] = np.arange(len(order))
    verts = pts_raw[uniq_idx[order]]
    cells = inv_remap[inv[cells_raw]].astype(np.int32)

    # Ensure strictly positive CCW orientation on every quad.
    v0 = verts[cells[:, 0]]
    v1 = verts[cells[:, 1]]
    v2 = verts[cells[:, 2]]
    cross = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v1[:, 1] - v0[:, 1]) * (
        v2[:, 0] - v0[:, 0]
    )
    flip = cross < 0.0
    if np.any(flip):
        cells[flip] = cells[flip][:, [0, 3, 2, 1]]

    # Build tagged boundary facets for DirichletBC.from_tag / NeumannBC.from_tag.
    tmp_mesh = fx.Mesh(vertices=verts, cells=cells, cell_type=fx.CellType.QUAD)
    bfacets = tmp_mesh.boundary_facets()
    fmid = np.mean(verts[bfacets], axis=1)
    f_tags = np.zeros(len(bfacets), dtype=np.int32)
    f_tags[fmid[:, 0] < 1e-9] = 101  # sym_x (x = 0)
    f_tags[fmid[:, 1] < 1e-9] = 102  # sym_y (y = 0)
    f_tags[fmid[:, 0] > L - 1e-9] = 103  # right_load (x = L)
    f_tags[fmid[:, 1] > L - 1e-9] = 104  # top_free (y = L)

    return fx.Mesh(
        vertices=verts,
        cells=cells,
        cell_type=fx.CellType.QUAD,
        cell_tags=tags_raw,
        region_names={"inclusion": 1, "matrix": 2},
        facet_tags=(bfacets, f_tags),
        boundary_names={"sym_x": 101, "sym_y": 102, "right_load": 103, "top_free": 104},
    )


# ---------------------------------------------------------------------------
# 2. Plotting Helpers
# ---------------------------------------------------------------------------


def _plot_discontinuous_quads(
    ax: plt.Axes,
    mesh: fx.Mesh,
    elem_nodal: np.ndarray,
    *,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    a: float = 30.0,
) -> mtri.Triangulation:
    """Plot discontinuous element-nodal scalar field (E, 4) by splitting each quad into 2 tris."""
    verts = mesh.vertices
    cells = mesh.cells
    # Duplicate vertices per element so Matplotlib never interpolates across interfaces!
    pts_disc = verts[cells].reshape(-1, 2)  # (4E, 2)
    vals_disc = elem_nodal.reshape(-1)  # (4E,)
    e_base = (np.arange(mesh.n_cells) * 4)[:, None]
    tris = np.vstack(
        [
            np.hstack([e_base + 0, e_base + 1, e_base + 2]),
            np.hstack([e_base + 0, e_base + 2, e_base + 3]),
        ]
    )
    tri_obj = mtri.Triangulation(pts_disc[:, 0], pts_disc[:, 1], tris)
    tpc = ax.tripcolor(
        tri_obj,
        vals_disc,
        shading="gouraud",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    th = np.linspace(0.0, 0.5 * np.pi, 120)
    ax.plot(a * np.cos(th), a * np.sin(th), "k--", lw=1.2, alpha=0.85)
    ax.set_aspect("equal")
    return tpc


def _plot_continuous_quads(
    ax: plt.Axes,
    mesh: fx.Mesh,
    nodal: np.ndarray,
    *,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    a: float = 30.0,
):
    cells = mesh.cells
    tris = np.vstack([cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]])
    tri_obj = mtri.Triangulation(mesh.vertices[:, 0], mesh.vertices[:, 1], tris)
    tpc = ax.tripcolor(
        tri_obj,
        nodal,
        shading="gouraud",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    th = np.linspace(0.0, 0.5 * np.pi, 120)
    ax.plot(a * np.cos(th), a * np.sin(th), "k--", lw=1.2, alpha=0.85)
    ax.set_aspect("equal")
    return tpc


# ---------------------------------------------------------------------------
# 3. Main Simulation, Verification & Figure Generation
# ---------------------------------------------------------------------------


def main() -> None:
    t0 = time.perf_counter()
    L = 100.0
    a = 30.0
    sigma_max = 240.0  # MPa remote uniaxial tension on x = L
    theta_deg = 30.0

    mesh = build_composite_ogrid_mesh(L=L, a=a, m=8, n_in=6, n_out=12)
    space = fx.FunctionSpace(mesh, n_components=2)
    print(
        f"Mesh: {mesh.n_cells} quad4 cells "
        f"(inclusion={mesh.cells_in_region('inclusion').size}, "
        f"matrix={mesh.cells_in_region('matrix').size}), "
        f"{space.n_dofs} DOFs"
    )

    # Verify positive Jacobian everywhere
    min_vol = float(jnp.min(space.geometry.element_volumes))
    assert min_vol > 0.0, f"Inverted element detected: min_vol={min_vol}"

    # Compositional RegionPhysics: linear elastic matrix + Hill 1948 orthotropic plastic inclusion
    matrix_model = fx.LinearElasticity(dim=2, E=70_000.0, nu=0.33, formulation="plane_strain")
    inclusion_model = fx.OrthotropicPlasticity.from_yield_ratios(
        dim=2,
        E_x=180_000.0,
        E_y=110_000.0,
        E_z=110_000.0,
        nu_xy=0.28,
        nu_yz=0.30,
        nu_xz=0.28,
        G_xy=45_000.0,
        G_yz=40_000.0,
        G_xz=45_000.0,
        sigma_y0=220.0,
        R11=1.00,
        R22=0.72,
        R33=0.85,
        R12=0.78,
        H_iso=8_000.0,
        angle_deg=theta_deg,
    )
    physics = fx.RegionPhysics(
        mesh,
        {
            "matrix": matrix_model,
            "inclusion": inclusion_model,
        },
    )

    bcs = [
        fx.DirichletBC.from_tag(mesh, "sym_x", 0.0, component=0),
        fx.DirichletBC.from_tag(mesh, "sym_y", 0.0, component=1),
    ]
    nbcs = [fx.NeumannBC.from_tag(mesh, "right_load", [sigma_max, 0.0])]
    problem = fx.Problem(space, physics, dirichlet_bcs=bcs, neumann_bcs=nbcs)
    cfg = fx.SolverConfig(
        method="direct",
        nonlinear_rtol=1e-11,
        nonlinear_atol=1e-11,
        nonlinear_max_iter=20,
    )

    # Incremental load-unload path
    load_schedule = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 0.75, 0.50, 0.25, 0.0]
    right_nodes = np.unique(mesh.facets_with_tag("right_load").ravel())

    state = problem.init_state()
    u0 = None
    hist_sigma = [0.0]
    hist_ux = [0.0]
    hist_epbar_max = [0.0]
    newton_iters = []
    sol_peak: fx.Solution | None = None
    sol_unloaded: fx.Solution | None = None

    for lam in load_schedule:
        sol = problem.solve(cfg, load_scale=lam, u0=u0, state=state)
        state = sol.state
        u0 = sol.u_flat
        ux_avg = float(jnp.mean(sol.u[right_nodes, 0]))
        ep_max = float(jnp.max(state["inclusion"]["epbar"]))
        hist_sigma.append(lam * sigma_max)
        hist_ux.append(ux_avg)
        hist_epbar_max.append(ep_max)
        newton_iters.append(int(sol.solver_info.iterations))
        assert sol.residual_norm < 1e-8, f"Residual failed at lam={lam}: {sol.residual_norm}"
        if np.isclose(lam, 1.0):
            sol_peak = sol
        if np.isclose(lam, 0.0):
            sol_unloaded = sol

    assert sol_peak is not None and sol_unloaded is not None
    print(
        f"Load/unload complete in {len(load_schedule)} steps "
        f"(max Newton iters={max(newton_iters)}, peak avg u_x={hist_ux[10]:.4f} mm, "
        f"residual avg u_x={hist_ux[-1]:.4f} mm, max epbar={hist_epbar_max[10]:.5f})"
    )

    # Derived quantities at peak load & unloaded state
    stress_peak = sol_peak.compute_derived("stress")
    vm_peak = sol_peak.compute_derived("von_mises")
    hill_peak = sol_peak.compute_derived("hill_stress", fill_value=np.nan)
    ep_peak = sol_peak.compute_derived("equivalent_plastic_strain", fill_value=0.0)

    stress_res = sol_unloaded.compute_derived("stress")
    vm_res = sol_unloaded.compute_derived("von_mises")

    # Compare global smeared vs discontinuous subdomain projections at peak load
    s_glob = np.asarray(stress_peak.nodal_values("consistent_l2"))  # (V, 2, 2)
    s_by_reg = stress_peak.nodal_values("consistent_l2", by_region=True)
    assert isinstance(s_by_reg, dict)
    s_el_peak = np.asarray(stress_peak.element_nodal_values("consistent_l2"))  # (E, 4, 2, 2)

    s_in_nodal = np.asarray(s_by_reg["inclusion"])
    s_mat_nodal = np.asarray(s_by_reg["matrix"])

    # Interface jump metrics along y = 0 at r = a
    y0_nodes = np.flatnonzero(mesh.vertices[:, 1] < 1e-9)
    y0_nodes = y0_nodes[np.argsort(mesh.vertices[y0_nodes, 0])]
    r_y0 = mesh.vertices[y0_nodes, 0]
    iface_y0 = y0_nodes[np.argmin(np.abs(r_y0 - a))]
    sig_xx_in_iface = float(s_in_nodal[iface_y0, 0, 0])
    sig_xx_mat_iface = float(s_mat_nodal[iface_y0, 0, 0])
    sig_yy_in_iface = float(s_in_nodal[iface_y0, 1, 1])
    sig_yy_mat_iface = float(s_mat_nodal[iface_y0, 1, 1])
    sig_yy_glob_iface = float(s_glob[iface_y0, 1, 1])
    print(
        f"At (r=a, y=0): sigma_xx continuous? in={sig_xx_in_iface:.2f}, mat={sig_xx_mat_iface:.2f} MPa | "
        f"sigma_yy jump: in={sig_yy_in_iface:.2f}, mat={sig_yy_mat_iface:.2f}, smeared={sig_yy_glob_iface:.2f} MPa"
    )

    # Export split-interface VTU artifact
    vtu_path = FIG_DIR / "composite_peak_split.vtu"
    sol_peak.export_vtu(
        vtu_path,
        derived=["stress", "von_mises", "equivalent_plastic_strain"],
        nodal_projection="consistent_l2",
        split_interfaces=True,
    )

    # Reverse-mode AD sensitivities at peak load (single-step from zero state) vs central FD
    solve_fn = problem.differentiable_solve(cfg, load_scale=1.0)
    p0 = physics.default_params()

    def compliance_obj(p):
        u = solve_fn(p)
        return jnp.dot(problem.external_load, u)

    J0 = float(compliance_obj(p0))
    grad_ad = jax.grad(compliance_obj)(p0)

    ad_checks = [
        ("matrix", "E", r"Matrix $E$"),
        ("matrix", "nu", r"Matrix $\nu$"),
        ("inclusion", "E_x", r"Inclusion $E_x$"),
        ("inclusion", "E_y", r"Inclusion $E_y$"),
        ("inclusion", "sigma_y0", r"Inclusion $\sigma_{y0}$"),
        ("inclusion", "H_iso", r"Inclusion $H_{\mathrm{iso}}$"),
    ]
    ad_labels = []
    ad_norm_sens = []
    fd_rel_errs = []
    for reg, pname, label in ad_checks:
        val0 = float(p0[reg][pname])
        ad_g = float(grad_ad[reg][pname])
        eps = max(1e-5 * abs(val0), 1e-7)
        p_plus = {**p0, reg: {**p0[reg], pname: p0[reg][pname] + eps}}
        p_minus = {**p0, reg: {**p0[reg], pname: p0[reg][pname] - eps}}
        fd_g = float((compliance_obj(p_plus) - compliance_obj(p_minus)) / (2.0 * eps))
        rel_err = abs(ad_g - fd_g) / max(abs(fd_g), 1e-12)
        ad_labels.append(label)
        ad_norm_sens.append(ad_g * val0 / J0)
        fd_rel_errs.append(rel_err)
        print(
            f"  AD vs FD [{reg}.{pname}]: AD={ad_g:.6e}, FD={fd_g:.6e}, "
            f"rel_err={rel_err:.2e}, norm_sens={ad_g * val0 / J0:+.4f}"
        )
        assert rel_err < 1e-5, f"AD mismatch on {reg}.{pname}: {rel_err}"

    # -----------------------------------------------------------------------
    # Figure 1: Problem Schematic & Conforming Tagged O-Grid Mesh
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 6.4), dpi=200)
    verts = mesh.vertices
    polys_in = verts[mesh.cells[mesh.cells_in_region("inclusion")]]
    polys_mat = verts[mesh.cells[mesh.cells_in_region("matrix")]]
    ax.add_collection(
        PolyCollection(polys_mat, facecolors="#dbe9f6", edgecolors="#4a6b8a", linewidths=0.45)
    )
    ax.add_collection(
        PolyCollection(polys_in, facecolors="#f8cfa6", edgecolors="#9c5221", linewidths=0.55)
    )
    th = np.linspace(0.0, 0.5 * np.pi, 120)
    ax.plot(a * np.cos(th), a * np.sin(th), "k-", lw=2.0, label=r"Conforming interface $r = a = 30\ \mathrm{mm}$")

    # Draw 30-degree orthotropic material axes inside inclusion
    rad = np.deg2rad(theta_deg)
    c0 = np.array([12.0, 12.0])
    d1 = 12.0 * np.array([np.cos(rad), np.sin(rad)])
    d2 = 9.0 * np.array([-np.sin(rad), np.cos(rad)])
    ax.annotate("", xy=c0 + d1, xytext=c0, arrowprops=dict(arrowstyle="->", lw=2.0, color="#7f1d1d"))
    ax.annotate("", xy=c0 + d2, xytext=c0, arrowprops=dict(arrowstyle="->", lw=1.6, color="#7f1d1d", ls="--"))
    ax.text(*(c0 + d1 + np.array([1.2, 0.8])), r"$\mathbf{e}_1\ (30^\circ)$", fontsize=9.0, color="#7f1d1d", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.text(*(c0 + d2 + np.array([-4.5, 1.5])), r"$\mathbf{e}_2$", fontsize=9.0, color="#7f1d1d",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))

    # Traction arrows on x = L
    for y_arr in np.linspace(8.0, L - 8.0, 7):
        ax.add_patch(
            FancyArrowPatch(
                (L + 1.5, y_arr),
                (L + 14.0, y_arr),
                arrowstyle="-|>",
                mutation_scale=13,
                lw=1.6,
                color="#b91c1c",
            )
        )
    ax.text(L + 15.5, 0.5 * L, r"$\sigma_{\mathrm{app}} = 240\ \mathrm{MPa}$" + "\n(load & unload)",
            va="center", fontsize=10, color="#b91c1c", fontweight="bold")

    # Symmetry BC labels
    ax.plot([0, 0], [0, L], color="#1d4ed8", lw=3.0)
    ax.plot([0, L], [0, 0], color="#1d4ed8", lw=3.0)
    ax.text(-3.5, 0.5 * L, r"$u_x = 0$" + "\n(sym_x)", ha="right", va="center", fontsize=9.5, color="#1d4ed8", fontweight="bold")
    ax.text(0.5 * L, -4.5, r"$u_y = 0$ (sym_y)", ha="center", va="top", fontsize=9.5, color="#1d4ed8", fontweight="bold")

    legend_handles = [
        Patch(facecolor="#dbe9f6", edgecolor="#4a6b8a", label=r"Matrix: Isotropic Elastic ($E=70\ \mathrm{GPa},\ \nu=0.33$)"),
        Patch(facecolor="#f8cfa6", edgecolor="#9c5221", label=r"Inclusion: Hill 1948 Plastic ($E_x=180,\ E_y=110\ \mathrm{GPa},\ \sigma_{y0}=220\ \mathrm{MPa}$)"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8.5, framealpha=0.95)
    ax.set_xlim(-16.0, L + 38.0)
    ax.set_ylim(-14.0, L + 8.0)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("Conforming Multi-Region Quarter-Plate Mesh & Boundary Conditions", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "problem_schematic.png", dpi=200)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 2: Global Smeared vs Interface-Discontinuous Stress Comparison
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), dpi=200)
    vmin_yy = min(float(np.min(s_el_peak[:, :, 1, 1])), float(np.min(s_glob[:, 1, 1])))
    vmax_yy = max(float(np.max(s_el_peak[:, :, 1, 1])), float(np.max(s_glob[:, 1, 1])))

    tpc0 = _plot_continuous_quads(
        axes[0], mesh, s_glob[:, 1, 1], cmap="RdBu_r", vmin=vmin_yy, vmax=vmax_yy, a=a
    )
    axes[0].set_title(r"Global nodal_values $\sigma_{yy}$ (Smeared)", fontweight="bold")
    axes[0].set_xlabel("x (mm)")
    axes[0].set_ylabel("y (mm)")
    fig.colorbar(tpc0, ax=axes[0], label=r"$\sigma_{yy}$ (MPa)", fraction=0.046, pad=0.04)

    tpc1 = _plot_discontinuous_quads(
        axes[1], mesh, s_el_peak[:, :, 1, 1], cmap="RdBu_r", vmin=vmin_yy, vmax=vmax_yy, a=a
    )
    axes[1].set_title(r"element_nodal_values $\sigma_{yy}$ (Exact Jump)", fontweight="bold")
    axes[1].set_xlabel("x (mm)")
    axes[1].set_ylabel("y (mm)")
    fig.colorbar(tpc1, ax=axes[1], label=r"$\sigma_{yy}$ (MPa)", fraction=0.046, pad=0.04)

    # Right panel: 1D radial profile along y = 0 showing sharp jump in sigma_yy
    in_mask_y0 = r_y0 <= a + 1e-9
    mat_mask_y0 = r_y0 >= a - 1e-9
    ax2 = axes[2]
    ax2.plot(r_y0, s_glob[y0_nodes, 1, 1], "k:", lw=2.0, label=r"Global smeared $\sigma_{yy}$")
    ax2.plot(
        r_y0[in_mask_y0],
        s_in_nodal[y0_nodes[in_mask_y0], 1, 1],
        "-o",
        color="#c2410c",
        lw=2.0,
        ms=4.0,
        label=r"by_region: Inclusion $\sigma_{yy}$",
    )
    ax2.plot(
        r_y0[mat_mask_y0],
        s_mat_nodal[y0_nodes[mat_mask_y0], 1, 1],
        "-s",
        color="#1d4ed8",
        lw=2.0,
        ms=4.0,
        label=r"by_region: Matrix $\sigma_{yy}$",
    )
    ax2.axvline(a, color="gray", ls="--", lw=1.2, label=r"Interface $r = a$")
    ax2.set_xlabel("Radial coordinate x along y = 0 (mm)")
    ax2.set_ylabel(r"Transverse stress $\sigma_{yy}$ (MPa)")
    ax2.set_title(r"Radial Cut ($y=0$): Interface Stress Jump", fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.2, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "discontinuous_stress_comparison.png", dpi=200)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 3: Plastic Evolution (Peak) & Locked-in Residual Stress (Unloaded)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.6), dpi=200)
    ep_el = np.asarray(ep_peak.element_nodal_values("consistent_l2"))
    vm_el_peak = np.asarray(vm_peak.element_nodal_values("consistent_l2"))
    vm_el_res = np.asarray(vm_res.element_nodal_values("consistent_l2"))
    sxx_el_res = np.asarray(stress_res.element_nodal_values("consistent_l2"))[:, :, 0, 0]

    t0_p = _plot_discontinuous_quads(axes[0, 0], mesh, ep_el * 100.0, cmap="magma", a=a)
    axes[0, 0].set_title(r"Peak Load ($\lambda=1$): Eq. Plastic Strain $\bar{\varepsilon}_p$ (%)", fontweight="bold")
    fig.colorbar(t0_p, ax=axes[0, 0], label=r"$\bar{\varepsilon}_p$ (%)", fraction=0.046, pad=0.04)

    t1_p = _plot_discontinuous_quads(axes[0, 1], mesh, vm_el_peak, cmap="inferno", a=a)
    axes[0, 1].set_title(r"Peak Load ($\lambda=1$): Von Mises Stress $\sigma_{\mathrm{vM}}$", fontweight="bold")
    fig.colorbar(t1_p, ax=axes[0, 1], label=r"$\sigma_{\mathrm{vM}}$ (MPa)", fraction=0.046, pad=0.04)

    t2_p = _plot_discontinuous_quads(axes[1, 0], mesh, vm_el_res, cmap="viridis", a=a)
    axes[1, 0].set_title(r"Unloaded ($\lambda=0$): Residual Von Mises $\sigma_{\mathrm{vM}}^{\mathrm{res}}$", fontweight="bold")
    fig.colorbar(t2_p, ax=axes[1, 0], label=r"$\sigma_{\mathrm{vM}}^{\mathrm{res}}$ (MPa)", fraction=0.046, pad=0.04)

    abs_sxx_res = max(abs(float(np.min(sxx_el_res))), abs(float(np.max(sxx_el_res))))
    t3_p = _plot_discontinuous_quads(
        axes[1, 1], mesh, sxx_el_res, cmap="coolwarm", vmin=-abs_sxx_res, vmax=abs_sxx_res, a=a
    )
    axes[1, 1].set_title(r"Unloaded ($\lambda=0$): Self-Equilibrating Residual $\sigma_{xx}^{\mathrm{res}}$", fontweight="bold")
    fig.colorbar(t3_p, ax=axes[1, 1], label=r"$\sigma_{xx}^{\mathrm{res}}$ (MPa)", fraction=0.046, pad=0.04)

    for ax_i in axes.ravel():
        ax_i.set_xlabel("x (mm)")
        ax_i.set_ylabel("y (mm)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "plastic_evolution_and_residual_stress.png", dpi=200)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 4: Macroscopic Hysteresis Loop & Cross-Region AD Sensitivities
    # -----------------------------------------------------------------------
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=200)

    ax_l.plot(hist_ux[:11], hist_sigma[:11], "-o", color="#1d4ed8", lw=2.2, ms=5.0, label="Loading (0 → 240 MPa)")
    ax_l.plot(hist_ux[10:], hist_sigma[10:], "-s", color="#dc2626", lw=2.2, ms=5.0, label="Elastic Unloading (240 → 0 MPa)")
    # Extrapolated initial elastic line for reference
    k_init = hist_sigma[1] / hist_ux[1]
    u_ref = np.linspace(0.0, hist_ux[10], 50)
    ax_l.plot(u_ref, k_init * u_ref, "k--", lw=1.2, alpha=0.65, label="Initial Elastic Stiffness")
    ax_l.annotate(
        f"Residual set\n{hist_ux[-1]:.4f} mm",
        xy=(hist_ux[-1], 0.0),
        xytext=(hist_ux[-1] + 0.095, 22.0),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.4),
        fontsize=9.0,
        color="#dc2626",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#dc2626", lw=0.7, alpha=0.92),
    )
    ax_l.set_xlabel(r"Average Right-Edge Displacement $\bar{u}_x$ (mm)")
    ax_l.set_ylabel(r"Applied Remote Stress $\sigma_{\mathrm{app}}$ (MPa)")
    ax_l.set_title("Composite Load–Unload Hysteresis Loop", fontweight="bold")
    ax_l.grid(True, alpha=0.3)
    ax_l.legend(fontsize=8.5, loc="upper left")

    y_pos = np.arange(len(ad_labels))
    colors = ["#2563eb" if r == "matrix" else "#d97706" for r, _, _ in ad_checks]
    bars = ax_r.barh(y_pos, ad_norm_sens, color=colors, edgecolor="k", linewidth=0.6, height=0.62)
    ax_r.axvline(0.0, color="k", lw=0.9)
    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels(ad_labels, fontsize=9.5)
    ax_r.invert_yaxis()
    ax_r.set_xlabel(r"Normalized Sensitivity $(\theta / J)\,\partial J / \partial \theta$")
    ax_r.set_title(
        f"Reverse-Mode AD Sensitivities (max FD err: {max(fd_rel_errs):.1e})",
        fontweight="bold",
    )
    ax_r.grid(True, axis="x", alpha=0.3)
    for bar, val in zip(bars, ad_norm_sens):
        dx = 0.015 if val >= 0 else -0.015
        ha = "left" if val >= 0 else "right"
        ax_r.text(val + dx, bar.get_y() + bar.get_height() / 2.0, f"{val:+.3f}", va="center", ha=ha, fontsize=8.5)
    ax_r.set_xlim(min(ad_norm_sens) - 0.18, max(ad_norm_sens) + 0.18)
    ax_r.legend(
        handles=[
            Patch(facecolor="#2563eb", edgecolor="k", label="Matrix (Linear Elastic)"),
            Patch(facecolor="#d97706", edgecolor="k", label="Inclusion (Hill 1948 Plastic)"),
        ],
        fontsize=8.5,
        loc="lower left",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "hysteresis_and_ad_sensitivities.png", dpi=200)
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    print(f"All 4 figures saved to {FIG_DIR} in {elapsed:.2f} s.")
    print(f"Peak max von Mises: {float(np.max(vm_el_peak)):.2f} MPa")
    print(f"Unloaded max residual von Mises: {float(np.max(vm_el_res)):.2f} MPa")
    print(f"Unloaded residual sigma_xx range: [{float(np.min(sxx_el_res)):.2f}, {float(np.max(sxx_el_res)):.2f}] MPa")
    print(f"Peak compliance J0: {J0:.4f} N*mm")
    print(f"Max AD vs FD relative error: {max(fd_rel_errs):.3e}")


if __name__ == "__main__":
    main()
