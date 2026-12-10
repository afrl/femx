"""2D Finite-Strain Hyperelasticity: Neo-Hookean Cook's Membrane (Large Deformation).

Solves the classic tapered Cook's membrane benchmark under large upward tip shear
using a compressible Neo-Hookean plane-strain hyperelastic model on a structured
biquadratic (Q2) quadrilateral mesh, solved via Newton-Raphson with Armijo
backtracking (jetsci), and compares directly against small-strain LinearElasticity
under the exact same nominal dead-load traction.

Run on CPU:
    JAX_PLATFORMS=cpu MPLBACKEND=Agg python examples/04_hyperelastic_cook/run.py
"""

from __future__ import annotations

from pathlib import Path
import time

import jax
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Polygon
from matplotlib.tri import Triangulation
import numpy as np

import femx as fx
from femx.fem.assembly import assemble_internal_residual


def make_cook_membrane_mesh(nx: int = 16, ny: int = 16, degree: int = 2) -> fx.Mesh:
    """Build a structured positively oriented Cook's membrane quad mesh (Q1 or Q2).

    Corners: (0, 0), (48, 44), (48, 60), (0, 44).
    """
    xi = np.linspace(0.0, 1.0, nx + 1, dtype=np.float64)
    eta = np.linspace(0.0, 1.0, ny + 1, dtype=np.float64)
    XI, ETA = np.meshgrid(xi, eta, indexing="xy")

    X = 48.0 * XI
    Y = 44.0 * XI + ETA * (44.0 - 28.0 * XI)
    verts = np.column_stack([X.ravel(), Y.ravel()])

    ix = np.arange(nx, dtype=np.int32)
    iy = np.arange(ny, dtype=np.int32)
    ii, jj = np.meshgrid(ix, iy, indexing="xy")
    n00 = (jj * (nx + 1) + ii).ravel()
    n10 = n00 + 1
    n11 = n00 + (nx + 1) + 1
    n01 = n00 + (nx + 1)
    cells = np.column_stack([n00, n10, n11, n01])

    mesh = fx.Mesh(vertices=verts, cells=cells, cell_type=fx.CellType.QUAD, degree=1)
    return mesh.to_quadratic() if degree == 2 else mesh


def q2_subtriangles(cells: np.ndarray) -> np.ndarray:
    """Split each 9-node Q2 quad into 8 sub-triangles using all corner, mid-edge, and center nodes."""
    # Q2 local ordering: 0..3 corners, 4..7 edge midpoints (0-1, 1-2, 2-3, 3-0), 8 center
    sub = np.array(
        [
            [0, 4, 8], [4, 1, 8],
            [1, 5, 8], [5, 2, 8],
            [2, 6, 8], [6, 3, 8],
            [3, 7, 8], [7, 0, 8],
        ],
        dtype=np.int32,
    )
    return cells[:, sub].reshape(-1, 3)


def q2_quad_edges(cells: np.ndarray) -> np.ndarray:
    """Return unique curved Q2 element boundary edge segments (as pairs of adjacent Q2 nodes)."""
    edge_pairs = np.array(
        [
            [0, 4], [4, 1],
            [1, 5], [5, 2],
            [2, 6], [6, 3],
            [3, 7], [7, 0],
        ],
        dtype=np.int32,
    )
    all_segs = cells[:, edge_pairs].reshape(-1, 2)
    sorted_segs = np.sort(all_segs, axis=1)
    _, uniq_idx = np.unique(sorted_segs, axis=0, return_index=True)
    return all_segs[uniq_idx]


def exterior_boundary_segments(mesh: fx.Mesh) -> np.ndarray:
    """Return exterior boundary polyline segments (node pairs) for a Q2 quad mesh."""
    bfacets = mesh.boundary_facets()  # (F_b, 3) for Q2 quad: (end0, end1, midpoint)
    seg1 = bfacets[:, [0, 2]]
    seg2 = bfacets[:, [2, 1]]
    return np.vstack([seg1, seg2])


def plot_segments(ax: plt.Axes, coords: np.ndarray, segs: np.ndarray, **kwargs) -> None:
    """Fast vectorized line collection of 2D node-pair segments."""
    x_lines = np.column_stack([coords[segs[:, 0], 0], coords[segs[:, 1], 0], np.full(segs.shape[0], np.nan)]).ravel()
    y_lines = np.column_stack([coords[segs[:, 0], 1], coords[segs[:, 1], 1], np.full(segs.shape[0], np.nan)]).ravel()
    ax.plot(x_lines, y_lines, **kwargs)


def plot_problem_schematic(
    fig_path: Path,
    mesh: fx.Mesh,
    E: float,
    nu: float,
    t_y: float,
    F_total: float,
) -> None:
    """Plot clean Cook's membrane geometry, corner coordinates, BCs, and Q2 mesh."""
    fig, ax = plt.subplots(figsize=(9.2, 6.4), dpi=200)

    corners = np.array([[0.0, 0.0], [48.0, 44.0], [48.0, 60.0], [0.0, 44.0]])
    poly = Polygon(corners, closed=True, facecolor="#dce8f5", edgecolor="#1b4f72", linewidth=2.0, zorder=2)
    ax.add_patch(poly)

    # Light structured Q2 mesh overlay
    edges = q2_quad_edges(mesh.cells)
    plot_segments(ax, mesh.vertices, edges, color="#5d8aa8", lw=0.55, alpha=0.55, zorder=3)

    # Clamped left wall (x = 0) with hatch marks
    ax.plot([0.0, 0.0], [-1.5, 45.5], color="#922b21", lw=3.2, zorder=5)
    for y_h in np.linspace(0.0, 44.0, 15):
        ax.plot([-3.4, 0.0], [y_h - 2.2, y_h], color="#922b21", lw=1.1, zorder=4)
    ax.text(-5.2, 22.0, "Clamped\n" + r"$x = 0$" + "\n" + r"$\mathbf{u} = \mathbf{0}$",
            color="#922b21", fontsize=10.0, fontweight="bold", ha="right", va="center")

    # Upward shear traction arrows along right edge (x = 48, y in [44, 60])
    ax.plot([48.0, 48.0], [44.0, 60.0], color="#1f618d", lw=2.8, zorder=5)
    for y_arr in np.linspace(45.5, 58.5, 5):
        ax.annotate(
            "",
            xy=(51.2, y_arr + 5.2),
            xytext=(51.2, y_arr - 2.2),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.30", color="#1f618d", lw=1.8),
            zorder=6,
        )
    ax.plot([48.0, 51.2], [44.0, 44.0], color="#1f618d", lw=0.8, ls=":")
    ax.plot([48.0, 51.2], [60.0, 60.0], color="#1f618d", lw=0.8, ls=":")
    ax.text(
        53.6, 52.0,
        "Nominal Shear Traction\n"
        + rf"$\mathbf{{t}}_0 = (0,\,{t_y:.1f})\ \mathrm{{MPa}}$" + "\n"
        + rf"$F_y = {F_total:.0f}\ \mathrm{{N/mm}}$",
        color="#1f618d", fontsize=9.8, fontweight="bold", ha="left", va="center",
    )

    # Corner markers and exact coordinates
    corner_specs = [
        (0.0, 0.0, "A (0, 0)", (2.0, -4.6), "left", "top"),
        (48.0, 44.0, "B (48, 44)", (2.0, -3.5), "left", "top"),
        (48.0, 60.0, "C (48, 60)\n(Tip monitor)", (-2.2, 3.0), "right", "bottom"),
        (0.0, 44.0, "D (0, 44)", (1.0, 3.2), "left", "bottom"),
    ]
    for cx, cy, label, (dx, dy), ha, va in corner_specs:
        color = "#c0392b" if label.startswith("C") else "#1b2631"
        ax.plot(cx, cy, "o", color=color, markersize=6.5, zorder=7)
        ax.text(cx + dx, cy + dy, label, color=color, fontsize=9.3, fontweight="bold", ha=ha, va=va)

    # Dimension callouts
    ax.annotate("", xy=(48.0, -8.5), xytext=(0.0, -8.5),
                arrowprops=dict(arrowstyle="<->", color="#2c3e50", lw=1.2))
    ax.text(24.0, -10.2, "Span L = 48 mm", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#2c3e50")

    ax.annotate("", xy=(50.2, 60.0), xytext=(50.2, 44.0),
                arrowprops=dict(arrowstyle="<->", color="#566573", lw=1.0))
    ax.text(46.2, 52.0, "16", ha="right", va="center", fontsize=8.8, color="#2c3e50", fontweight="bold")

    ax.annotate("", xy=(2.2, 44.0), xytext=(2.2, 0.0),
                arrowprops=dict(arrowstyle="<->", color="#566573", lw=1.0))
    ax.text(3.6, 22.0, "44 mm", ha="left", va="center", fontsize=8.8, color="#2c3e50", fontweight="bold")

    # Free edge annotations
    ax.text(21.0, 54.0, "Traction-free top edge", rotation=18.4, ha="center", va="bottom",
            fontsize=8.6, color="#34495e", style="italic")
    ax.text(32.0, 26.5, "Traction-free bottom edge", rotation=42.5, ha="center", va="top",
            fontsize=8.6, color="#34495e", style="italic")

    # Parameter summary box
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    summary = (
        f"Compressible Neo-Hookean (2D Plane Strain)\n"
        f"E = {E:.1f} MPa,  ν = {nu:.2f}\n"
        f"μ = {mu:.2f} MPa,  λ = {lam:.2f} MPa\n"
        f"Mesh: 16×16 Q2 ({mesh.n_cells} cells, {mesh.n_vertices} nodes, {2*mesh.n_vertices} DOFs)"
    )
    ax.text(
        0.98, 0.14, summary,
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=8.5, family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8f9fa", edgecolor="#bdc3c7", lw=1.0),
    )

    ax.set_aspect("equal")
    ax.set_xlim(-17.5, 76.0)
    ax.set_ylim(-15.5, 71.0)
    ax.set_xlabel("X (mm)", fontsize=10.0)
    ax.set_ylabel("Y (mm)", fontsize=10.0)
    ax.set_title("Cook's Membrane Benchmark: Geometry, Mesh & Boundary Conditions", fontsize=12.0, fontweight="bold", pad=10)
    ax.grid(True, ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def plot_deformed_vs_linear(
    fig_path: Path,
    mesh: fx.Mesh,
    u_nh: np.ndarray,
    u_lin: np.ndarray,
    tip_node: int,
    load_factors: np.ndarray,
    F_total: float,
    tip_uy_nh: np.ndarray,
    tip_ux_nh: np.ndarray,
    tip_uy_lin: np.ndarray,
    tip_ux_lin: np.ndarray,
) -> None:
    """Compare Neo-Hookean vs Linear deformed shapes and nonlinear load-deflection curves."""
    coords0 = mesh.vertices
    coords_nh = coords0 + u_nh
    coords_lin = coords0 + u_lin
    u_mag_nh = np.linalg.norm(u_nh, axis=1)

    tris = q2_subtriangles(mesh.cells)
    edges = q2_quad_edges(mesh.cells)
    bsegs = exterior_boundary_segments(mesh)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=200, gridspec_kw={"width_ratios": [1.22, 1.0]})

    # --- Panel (a): Deformed configurations overlay ---
    # Undeformed wireframe
    plot_segments(ax1, coords0, edges, color="#bdc3c7", lw=0.45, alpha=0.75, zorder=1)
    plot_segments(ax1, coords0, bsegs, color="#7f8c8d", lw=1.3, ls="--", zorder=2)

    # Neo-Hookean filled deformed mesh colored by ||u||
    tri_nh = Triangulation(coords_nh[:, 0], coords_nh[:, 1], tris)
    tcf = ax1.tricontourf(tri_nh, u_mag_nh, levels=24, cmap="viridis", zorder=3)
    plot_segments(ax1, coords_nh, edges, color="white", lw=0.35, alpha=0.42, zorder=4)
    plot_segments(ax1, coords_nh, bsegs, color="#17202a", lw=1.8, zorder=5)

    # Linear elasticity deformed outline overlaid
    plot_segments(ax1, coords_lin, bsegs, color="#e74c3c", lw=2.0, ls="-.", zorder=6)

    # Tip C markers and trajectory
    c0 = coords0[tip_node]
    c_nh = coords_nh[tip_node]
    c_lin = coords_lin[tip_node]
    ax1.plot(c0[0], c0[1], "o", color="#7f8c8d", ms=6, zorder=7)
    ax1.plot(c_nh[0], c_nh[1], "o", color="#17202a", ms=6.5, zorder=8)
    ax1.plot(c_lin[0], c_lin[1], "s", color="#e74c3c", ms=6.5, zorder=8)
    ax1.annotate(
        f"Neo-Hookean tip\n({c_nh[0]:.2f}, {c_nh[1]:.2f})",
        xy=(c_nh[0], c_nh[1]), xytext=(2.5, 67.5),
        fontsize=8.5, fontweight="bold", color="#17202a",
        arrowprops=dict(arrowstyle="->", color="#17202a", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#17202a", alpha=0.94),
    )
    ax1.annotate(
        f"Linear tip\n({c_lin[0]:.2f}, {c_lin[1]:.2f})",
        xy=(c_lin[0], c_lin[1]), xytext=(14.0, 81.0),
        fontsize=8.5, fontweight="bold", color="#c0392b",
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#c0392b", alpha=0.94),
    )

    # Custom legend handles
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color="#7f8c8d", lw=1.4, ls="--", label="Undeformed mesh"),
        Line2D([0], [0], color="#17202a", lw=2.0, ls="-", label="Neo-Hookean (finite strain)"),
        Line2D([0], [0], color="#e74c3c", lw=2.0, ls="-.", label="Linear elasticity (small strain)"),
    ]
    ax1.legend(handles=handles, loc="lower right", fontsize=8.5, framealpha=0.94)

    cb = fig.colorbar(tcf, ax=ax1, shrink=0.88, pad=0.03)
    cb.set_label(r"Neo-Hookean Displacement Magnitude $\|\mathbf{u}\|$ (mm)", fontsize=9.3)

    ax1.set_aspect("equal")
    ax1.set_xlim(-3.0, 56.0)
    ax1.set_ylim(-3.0, 89.0)
    ax1.set_xlabel("x (mm)", fontsize=9.8)
    ax1.set_ylabel("y (mm)", fontsize=9.8)
    ax1.set_title("(a) Deformed Configuration: Neo-Hookean vs Linear", fontsize=10.8, fontweight="bold")
    ax1.grid(True, ls=":", alpha=0.4)

    # --- Panel (b): Load-deflection curves at tip C (48, 60) ---
    loads = load_factors * F_total
    ax2.plot(tip_uy_nh, loads, "o-", color="#1b4f72", lw=2.2, ms=5.5, label=r"Neo-Hookean $u_y(C)$")
    ax2.plot(tip_uy_lin, loads, "--", color="#5dade2", lw=1.8, label=r"Linear $u_y(C)$")
    ax2.plot(-tip_ux_nh, loads, "s-", color="#922b21", lw=2.2, ms=5.5, label=r"Neo-Hookean $-u_x(C)$ (retraction)")
    ax2.plot(-tip_ux_lin, loads, "--", color="#f1948a", lw=1.8, label=r"Linear $-u_x(C)$")

    # Highlight the stiffening gap at full load from clean upper-left whitespace
    ax2.annotate(
        f"Geometric stiffening:\n{100.0*(tip_uy_nh[-1]-tip_uy_lin[-1])/tip_uy_lin[-1]:+.1f}% in $u_y$",
        xy=(0.5 * (tip_uy_nh[-1] + tip_uy_lin[-1]), F_total),
        xytext=(3.6, 0.80 * F_total),
        fontsize=8.6, fontweight="bold", color="#1b4f72", ha="center",
        arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=1.25),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eef6fc", edgecolor="#2980b9", lw=0.9),
    )

    ax2.set_xlabel("Tip C Displacement Magnitude (mm)", fontsize=9.8)
    ax2.set_ylabel(r"Applied Vertical Shear Load $F_y$ (N/mm)", fontsize=9.8)
    ax2.set_title("(b) Nonlinear Load–Deflection Response at Tip C(48, 60)", fontsize=10.8, fontweight="bold")
    ax2.set_xlim(0.0, max(tip_uy_lin[-1], tip_uy_nh[-1]) * 1.08)
    ax2.set_ylim(0.0, F_total * 1.08)
    ax2.legend(loc="lower right", fontsize=8.4, framealpha=0.94)
    ax2.grid(True, ls=":", alpha=0.5)

    fig.suptitle(
        "Neo-Hookean Cook's Membrane: Large Deformation & Geometric Nonlinearity",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def plot_cauchy_stress_deformed(
    fig_path: Path,
    mesh: fx.Mesh,
    u_nh: np.ndarray,
    sigma_nodal: np.ndarray,
    vm_nodal: np.ndarray,
) -> None:
    """Plot Cauchy stress components (sigma_xx, sigma_yy, tau_xy, von Mises) on deformed mesh."""
    coords_def = mesh.vertices + u_nh
    tris = q2_subtriangles(mesh.cells)
    bsegs = exterior_boundary_segments(mesh)
    tri_def = Triangulation(coords_def[:, 0], coords_def[:, 1], tris)

    # Use robust bounds for singular corner-dominated fields so interior gradients pop cleanly
    sxx = sigma_nodal[:, 0, 0]
    syy = sigma_nodal[:, 1, 1]
    sxy = sigma_nodal[:, 0, 1]
    panels = [
        (sxx, r"(a) Cauchy Normal Stress $\sigma_{xx}$ (MPa)", "RdBu_r", True, (-45.0, 20.0), "both", [-45, -30, -15, 0, 10, 20]),
        (syy, r"(b) Cauchy Normal Stress $\sigma_{yy}$ (MPa)", "RdBu_r", True, (-30.0, 25.0), "both", [-30, -20, -10, 0, 10, 20]),
        (sxy, r"(c) Cauchy Shear Stress $\tau_{xy}$ (MPa)", "RdBu_r", True, (-17.0, 17.0), "neither", [-16, -12, -8, -4, 0, 4, 8, 12, 16]),
        (vm_nodal, r"(d) Plane-Strain Von Mises Stress $\sigma_{\mathrm{vM}}$ (MPa)", "inferno", False, (0.0, 48.0), "max", [0, 8, 16, 24, 32, 40, 48]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.8), dpi=200)
    for ax, (field, title, cmap, diverging, (vmin, vmax), extend, ticks) in zip(axes.ravel(), panels):
        levels = np.linspace(vmin, vmax, 25)
        if diverging:
            norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
            tcf = ax.tricontourf(tri_def, field, levels=levels, cmap=cmap, norm=norm, extend=extend)
            ax.tricontour(tri_def, field, levels=[0.0], colors="k", linewidths=0.85, linestyles="--")
        else:
            tcf = ax.tricontourf(tri_def, field, levels=levels, cmap=cmap, extend=extend)

        plot_segments(ax, coords_def, bsegs, color="#17202a", lw=1.25)
        plot_segments(ax, mesh.vertices, bsegs, color="#7f8c8d", lw=0.85, ls=":", alpha=0.65)
        cb = fig.colorbar(tcf, ax=ax, pad=0.03, fraction=0.048, ticks=ticks)
        cb.set_label("MPa", fontsize=9.2)
        ax.set_aspect("equal")
        ax.set_xlim(-3.0, 52.0)
        ax.set_ylim(-2.0, 77.0)
        ax.set_xlabel("x (mm, deformed)", fontsize=9.3)
        ax.set_ylabel("y (mm, deformed)", fontsize=9.3)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, ls=":", alpha=0.35)

    fig.suptitle(
        "Neo-Hookean Cook's Membrane: Cauchy Stress Tensor on Deformed Configuration",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def plot_finite_strain_and_jacobian(
    fig_path: Path,
    mesh: fx.Mesh,
    u_nh: np.ndarray,
    E_gl_nodal: np.ndarray,
    J_nodal: np.ndarray,
) -> None:
    """Plot Green-Lagrange strain components (Exx, Eyy, Exy) and volume ratio J = det(F) on deformed mesh."""
    coords_def = mesh.vertices + u_nh
    tris = q2_subtriangles(mesh.cells)
    bsegs = exterior_boundary_segments(mesh)
    tri_def = Triangulation(coords_def[:, 0], coords_def[:, 1], tris)

    panels = [
        (E_gl_nodal[:, 0, 0], r"(a) Green–Lagrange Strain $E_{xx}$", "RdBu_r", 0.0, (-0.14, 0.05), "min", "strain", [-0.14, -0.10, -0.05, 0.00, 0.025, 0.05]),
        (E_gl_nodal[:, 1, 1], r"(b) Green–Lagrange Strain $E_{yy}$", "RdBu_r", 0.0, (-0.02, 0.10), "max", "strain", [-0.02, 0.00, 0.025, 0.05, 0.075, 0.10]),
        (E_gl_nodal[:, 0, 1], r"(c) Green–Lagrange Shear Strain $E_{xy}$", "RdBu_r", 0.0, (-0.08, 0.105), "neither", "strain", [-0.08, -0.04, 0.00, 0.04, 0.08, 0.10]),
        (J_nodal, r"(d) Local Volume Ratio $J = \det(\mathbf{F})$", "PuOr_r", 1.0, (0.88, 1.05), "min", "J = det(F)", [0.88, 0.92, 0.96, 1.00, 1.025, 1.05]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.8), dpi=200)
    for ax, (field, title, cmap, center, (vmin, vmax), extend, cb_label, ticks) in zip(axes.ravel(), panels):
        levels = np.linspace(vmin, vmax, 25)
        norm = TwoSlopeNorm(vmin=vmin, vcenter=center, vmax=vmax)
        tcf = ax.tricontourf(tri_def, field, levels=levels, cmap=cmap, norm=norm, extend=extend)
        ax.tricontour(tri_def, field, levels=[center], colors="k", linewidths=0.85, linestyles="--")

        plot_segments(ax, coords_def, bsegs, color="#17202a", lw=1.25)
        plot_segments(ax, mesh.vertices, bsegs, color="#7f8c8d", lw=0.85, ls=":", alpha=0.65)
        cb = fig.colorbar(tcf, ax=ax, pad=0.03, fraction=0.048, ticks=ticks)
        cb.set_label(cb_label, fontsize=9.2)
        ax.set_aspect("equal")
        ax.set_xlim(-3.0, 52.0)
        ax.set_ylim(-2.0, 77.0)
        ax.set_xlabel("x (mm, deformed)", fontsize=9.3)
        ax.set_ylabel("y (mm, deformed)", fontsize=9.3)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, ls=":", alpha=0.35)

    fig.suptitle(
        "Neo-Hookean Cook's Membrane: Finite-Strain Measures & Local Volume Ratio J on Deformed Mesh",
        fontsize=12.3, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    out_dir = Path(__file__).resolve().parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Mesh & Material Parameters (mm, MPa, N/mm per unit out-of-plane thickness)
    nx, ny = 16, 16
    E, nu = 240.0, 0.38
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    t_y = 10.0          # MPa upward nominal shear traction on x = 48 (height 16 mm)
    F_total = t_y * 16.0  # 160 N/mm total upward shear load

    mesh = make_cook_membrane_mesh(nx=nx, ny=ny, degree=2)
    space = fx.FunctionSpace(mesh, n_components=2)

    bc_clamp = fx.DirichletBC.from_predicate(
        mesh,
        lambda x: np.isclose(x[:, 0], 0.0, atol=1e-9),
        value=[0.0, 0.0],
    )
    bc_shear = fx.NeumannBC.on_boundary(
        mesh,
        lambda x: np.isclose(x[:, 0], 48.0, atol=1e-9),
        value=[0.0, t_y],
    )

    # Locate top-right tip node C = (48, 60) and bottom-right corner B = (48, 44)
    tip_node = int(
        mesh.locate_vertices(
            lambda x: np.isclose(x[:, 0], 48.0, atol=1e-9) & np.isclose(x[:, 1], 60.0, atol=1e-9)
        )[0]
    )
    bot_right_node = int(
        mesh.locate_vertices(
            lambda x: np.isclose(x[:, 0], 48.0, atol=1e-9) & np.isclose(x[:, 1], 44.0, atol=1e-9)
        )[0]
    )

    # 1. Solve Finite-Strain Neo-Hookean Hyperelasticity (direct full load from u0 = 0)
    physics_nh = fx.Hyperelasticity(
        E=E, nu=nu, dim=2, model="neo_hookean", formulation="plane_strain"
    )
    problem_nh = fx.Problem(
        space=space,
        physics=physics_nh,
        dirichlet_bcs=[bc_clamp],
        neumann_bcs=[bc_shear],
    )
    cfg_nh = fx.SolverConfig(
        nonlinear_max_iter=25,
        nonlinear_rtol=1e-10,
        nonlinear_atol=1e-11,
        line_search=True,
        rtol=1e-10,
        atol=1e-12,
    )
    t_nh0 = time.perf_counter()
    sol_nh = problem_nh.solve(cfg_nh)
    t_nh = time.perf_counter() - t_nh0

    # 2. Solve Small-Strain Linear Elasticity under the exact same load for comparison
    physics_lin = fx.LinearElasticity(E=E, nu=nu, dim=2, formulation="plane_strain")
    problem_lin = fx.Problem(
        space=space,
        physics=physics_lin,
        dirichlet_bcs=[bc_clamp],
        neumann_bcs=[bc_shear],
    )
    t_lin0 = time.perf_counter()
    sol_lin = problem_lin.solve(fx.SolverConfig(rtol=1e-10, atol=1e-12))
    t_lin = time.perf_counter() - t_lin0

    u_nh = np.asarray(sol_nh.u, dtype=np.float64)
    u_lin = np.asarray(sol_lin.u, dtype=np.float64)

    # 3. Load-deflection curve (5 load increments from 0 to full load)
    load_factors = np.linspace(0.0, 1.0, 6)
    tip_uy_nh = np.zeros_like(load_factors)
    tip_ux_nh = np.zeros_like(load_factors)
    tip_uy_lin = load_factors * u_lin[tip_node, 1]
    tip_ux_lin = load_factors * u_lin[tip_node, 0]
    u_prev = space.zeros()
    for i, gamma in enumerate(load_factors[1:], start=1):
        if np.isclose(gamma, 1.0):
            tip_ux_nh[i] = u_nh[tip_node, 0]
            tip_uy_nh[i] = u_nh[tip_node, 1]
            continue
        sol_step = problem_nh.solve(cfg_nh, u0=u_prev, load_scale=float(gamma))
        u_prev = sol_step.u_flat
        u_step = np.asarray(sol_step.u, dtype=np.float64)
        tip_ux_nh[i] = u_step[tip_node, 0]
        tip_uy_nh[i] = u_step[tip_node, 1]

    # 4. Evaluate finite-strain derived fields at quadrature points + consistent L2 nodal projection
    F_fo = sol_nh.compute_derived("deformation_gradient")
    E_gl_fo = sol_nh.compute_derived("green_lagrange_strain")
    P_fo = sol_nh.compute_derived("first_piola_kirchhoff_stress")
    sigma_fo = sol_nh.compute_derived("cauchy_stress")

    F_q = np.asarray(F_fo.quadrature_values, dtype=np.float64)
    J_q = F_q[..., 0, 0] * F_q[..., 1, 1] - F_q[..., 0, 1] * F_q[..., 1, 0]
    sigma_q = np.asarray(sigma_fo.quadrature_values, dtype=np.float64)
    # Exact plane-strain out-of-plane Neo-Hookean Cauchy stress: sigma_zz = (lam * ln(J)) / J
    szz_q = (lam * np.log(J_q)) / J_q
    sxx_q, syy_q, sxy_q = sigma_q[..., 0, 0], sigma_q[..., 1, 1], sigma_q[..., 0, 1]
    vm_q = np.sqrt(
        np.maximum(
            0.5 * ((sxx_q - syy_q) ** 2 + (syy_q - szz_q) ** 2 + (szz_q - sxx_q) ** 2)
            + 3.0 * sxy_q ** 2,
            0.0,
        )
    )

    # Wrap J and von Mises as FieldOutputs for consistent L2 nodal projection
    J_fo = fx.FieldOutput(
        name="jacobian",
        quadrature_values=jax.numpy.asarray(J_q),
        quadrature_coords=F_fo.quadrature_coords,
        JxW=F_fo.JxW,
        space=space,
    )
    vm_fo = fx.FieldOutput(
        name="von_mises",
        quadrature_values=jax.numpy.asarray(vm_q),
        quadrature_coords=F_fo.quadrature_coords,
        JxW=F_fo.JxW,
        space=space,
    )

    sigma_nodal = np.asarray(sigma_fo.nodal_values(method="consistent_l2"), dtype=np.float64)
    E_gl_nodal = np.asarray(E_gl_fo.nodal_values(method="consistent_l2"), dtype=np.float64)
    J_nodal = np.asarray(J_fo.nodal_values(method="consistent_l2"), dtype=np.float64)
    vm_nodal = np.asarray(vm_fo.nodal_values(method="consistent_l2"), dtype=np.float64)

    # 5. Global static equilibrium & volume integration checks
    f_ext = np.asarray(problem_nh.external_load, dtype=np.float64).reshape(-1, 2)
    r_int = np.asarray(
        assemble_internal_residual(space, physics_nh, sol_nh.u_flat, sol_nh.params),
        dtype=np.float64,
    ).reshape(-1, 2)
    clamp_nodes = bc_clamp.nodes
    reactions = r_int[clamp_nodes] - f_ext[clamp_nodes]
    F_applied = f_ext.sum(axis=0)
    R_total = reactions.sum(axis=0)

    JxW_np = np.asarray(F_fo.JxW, dtype=np.float64)
    area_ref = float(np.sum(JxW_np))
    area_def = float(np.sum(J_q * JxW_np))
    # Exact area of Cook's membrane trapezoid: 0.5 * (44 + 16) * 48 = 1440 mm^2
    area_exact = 0.5 * (44.0 + 16.0) * 48.0

    # Tip edge rotation & length change (edge B -> C, originally vertical length 16 mm)
    edge_nh = (mesh.vertices[tip_node] + u_nh[tip_node]) - (mesh.vertices[bot_right_node] + u_nh[bot_right_node])
    edge_lin = (mesh.vertices[tip_node] + u_lin[tip_node]) - (mesh.vertices[bot_right_node] + u_lin[bot_right_node])
    rot_nh_deg = float(np.degrees(np.arctan2(-edge_nh[0], edge_nh[1])))
    rot_lin_deg = float(np.degrees(np.arctan2(-edge_lin[0], edge_lin[1])))

    # Print structured quantitative summary
    print("=" * 74)
    print("Example 04: 2D Finite-Strain Neo-Hookean Cook's Membrane (Q2 Quad)")
    print("=" * 74)
    print(f"JAX backend         : {jax.default_backend()}")
    print(f"Mesh                : {nx}x{ny} Q2 quad | {mesh.n_cells} cells | {mesh.n_vertices} nodes | {space.n_dofs} DOFs")
    print(f"Material            : E = {E:.1f} MPa, nu = {nu:.2f} (mu = {mu:.3f} MPa, lam = {lam:.3f} MPa)")
    print(f"Nominal Load        : t_y = {t_y:.2f} MPa on x = 48 (h = 16 mm) -> Fy = {F_total:.2f} N/mm")
    print("-" * 74)
    print(f"Neo-Hookean Newton  : iters={sol_nh.solver_info.iterations}, "
          f"total_lin_iters={sol_nh.solver_info.total_linear_iterations}, "
          f"rel_res={sol_nh.solver_info.relative_residual:.3e}, "
          f"abs_res={sol_nh.solver_info.residual_norm:.3e}, "
          f"converged={sol_nh.solver_info.converged} ({t_nh:.3f} s)")
    print(f"Linear Elasticity   : method={sol_lin.solver_info.method}, prec={sol_lin.solver_info.preconditioner}, "
          f"iters={sol_lin.solver_info.iterations}, rel_res={sol_lin.solver_info.relative_residual:.3e}, "
          f"converged={sol_lin.solver_info.converged} ({t_lin:.3f} s)")
    print("-" * 74)
    print(f"Applied Force       : F = ({F_applied[0]:.3e}, {F_applied[1]:.4f}) N/mm  (exact = {F_total:.4f})")
    print(f"Clamped Reaction    : R = ({R_total[0]:.3e}, {R_total[1]:.4f}) N/mm  (balance err = {np.linalg.norm(F_applied + R_total):.3e})")
    print(f"Area (Ref -> Def)   : {area_ref:.4f} (exact {area_exact:.1f}) -> {area_def:.4f} mm^2 "
          f"(net vol change = {100.0*(area_def/area_ref - 1.0):+.3f}%)")
    print("-" * 74)
    print(f"Tip C(48,60) disp   :")
    print(f"  Neo-Hookean       : ux = {u_nh[tip_node, 0]:+.4f} mm, uy = {u_nh[tip_node, 1]:+.4f} mm "
          f"(uy/L = {100.0*u_nh[tip_node, 1]/48.0:.2f}% of span)")
    print(f"  Linear Elasticity : ux = {u_lin[tip_node, 0]:+.4f} mm, uy = {u_lin[tip_node, 1]:+.4f} mm "
          f"(uy/L = {100.0*u_lin[tip_node, 1]/48.0:.2f}% of span)")
    print(f"  Nonlinear diff    : Delta uy = {u_nh[tip_node, 1] - u_lin[tip_node, 1]:+.4f} mm "
          f"({100.0*(u_nh[tip_node, 1] - u_lin[tip_node, 1])/u_lin[tip_node, 1]:+.2f}% stiffening)")
    print(f"Tip edge B->C       : Neo-Hookean len = {np.linalg.norm(edge_nh):.3f} mm (rot {rot_nh_deg:+.2f} deg) | "
          f"Linear len = {np.linalg.norm(edge_lin):.3f} mm (rot {rot_lin_deg:+.2f} deg)")
    print("-" * 74)
    print(f"Cauchy Stress (nodal / quad ranges, MPa):")
    print(f"  sigma_xx          : [{sigma_nodal[:,0,0].min():+.2f}, {sigma_nodal[:,0,0].max():+.2f}] "
          f"(quad [{sxx_q.min():+.2f}, {sxx_q.max():+.2f}])")
    print(f"  sigma_yy          : [{sigma_nodal[:,1,1].min():+.2f}, {sigma_nodal[:,1,1].max():+.2f}] "
          f"(quad [{syy_q.min():+.2f}, {syy_q.max():+.2f}])")
    print(f"  tau_xy            : [{sigma_nodal[:,0,1].min():+.2f}, {sigma_nodal[:,0,1].max():+.2f}] "
          f"(quad [{sxy_q.min():+.2f}, {sxy_q.max():+.2f}])")
    print(f"  von_mises (3D PS) : [{vm_nodal.min():.2f}, {vm_nodal.max():.2f}] "
          f"(quad [{vm_q.min():.2f}, {vm_q.max():.2f}])")
    print(f"Finite Strain & Jacobian (nodal / quad ranges):")
    print(f"  E_xx              : [{E_gl_nodal[:,0,0].min():+.4f}, {E_gl_nodal[:,0,0].max():+.4f}]")
    print(f"  E_yy              : [{E_gl_nodal[:,1,1].min():+.4f}, {E_gl_nodal[:,1,1].max():+.4f}]")
    print(f"  E_xy              : [{E_gl_nodal[:,0,1].min():+.4f}, {E_gl_nodal[:,0,1].max():+.4f}]")
    print(f"  J = det(F)        : [{J_nodal.min():.4f}, {J_nodal.max():.4f}] "
          f"(quad [{J_q.min():.4f}, {J_q.max():.4f}], all J > 0: {bool(np.all(J_q > 0.0))})")
    print(f"Total elapsed       : {time.perf_counter() - t_start:.3f} s")
    print("=" * 74)

    # Generate all 4 figures
    plot_problem_schematic(
        out_dir / "problem_schematic.png",
        mesh=mesh, E=E, nu=nu, t_y=t_y, F_total=F_total,
    )
    plot_deformed_vs_linear(
        out_dir / "deformed_vs_linear.png",
        mesh=mesh, u_nh=u_nh, u_lin=u_lin, tip_node=tip_node,
        load_factors=load_factors, F_total=F_total,
        tip_uy_nh=tip_uy_nh, tip_ux_nh=tip_ux_nh,
        tip_uy_lin=tip_uy_lin, tip_ux_lin=tip_ux_lin,
    )
    plot_cauchy_stress_deformed(
        out_dir / "cauchy_stress_components.png",
        mesh=mesh, u_nh=u_nh, sigma_nodal=sigma_nodal, vm_nodal=vm_nodal,
    )
    plot_finite_strain_and_jacobian(
        out_dir / "finite_strain_and_jacobian.png",
        mesh=mesh, u_nh=u_nh, E_gl_nodal=E_gl_nodal, J_nodal=J_nodal,
    )
    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()
