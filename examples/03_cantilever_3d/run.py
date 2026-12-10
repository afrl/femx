"""3D Linear Elasticity: Cantilever Beam under Combined Bending & Torsional Shear (Hex8).

Solves a 3D isotropic linear elasticity boundary value problem on a rectangular
cantilever beam discretized with structured 8-node hexahedral (Hex8) elements:
  - Clamped at x = 0: u = (0, 0, 0)
  - Combined vertical shear + twisting traction on x = L:
        t(L, y, z) = (0, -t0 - alpha * z, +alpha * y)
    producing simultaneous bending (sigma_xx, tau_xy), Saint-Venant torsion
    (tau_xy, tau_xz), and 3D Poisson anticlastic cross-section curvature (eps_yy, eps_zz).

Run on CPU:
    JAX_PLATFORMS=cpu MPLBACKEND=Agg python examples/03_cantilever_3d/run.py
"""

from __future__ import annotations

from pathlib import Path
import time

import jax
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

import femx as fx
from femx.fem.assembly import assemble_internal_residual


def saint_venant_rect_torsion_constant(a: float, b: float, n_terms: int = 40) -> float:
    """Exact Saint-Venant torsion constant J_t for a rectangular section (a >= b)."""
    long_side, short_side = (a, b) if a >= b else (b, a)
    s = 0.0
    for k in range(n_terms):
        m = 2 * k + 1
        s += np.tanh(m * np.pi * long_side / (2.0 * short_side)) / (m**5)
    return long_side * (short_side**3) * (1.0 / 3.0 - (64.0 / np.pi**5) * (short_side / long_side) * s)


def extract_exterior_edges(bounds: tuple[tuple[float, float], ...]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the 12 bounding-box wireframe edges for a 3D axis-aligned box."""
    (x0, x1), (y0, y1), (z0, z1) = bounds
    corners = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    edge_pairs = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    return [(corners[i], corners[j]) for i, j in edge_pairs]


def plot_problem_schematic(
    fig_path: Path,
    L: float,
    H: float,
    W: float,
    E: float,
    nu: float,
    t0: float,
    alpha: float,
    F_y: float,
    M_x: float,
) -> None:
    """Generate a crisp 2-panel schematic of the 3D cantilever beam and end-face traction."""
    fig = plt.figure(figsize=(12.6, 6.0), dpi=200)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.48, 1.0], wspace=0.18)

    # --- Panel A: 3D beam schematic ---
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    x0, x1 = 0.0, L
    y0, y1 = -H / 2.0, H / 2.0
    z0, z1 = -W / 2.0, W / 2.0

    # Map engineering (x, y, z) -> matplotlib (x_plot=x, y_plot=z, z_plot=y) so y (vertical) points UP!
    def to_mpl(pts: np.ndarray) -> np.ndarray:
        return np.column_stack([pts[:, 0], pts[:, 2], pts[:, 1]])

    v = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    vm = to_mpl(v)
    faces = [
        [vm[0], vm[1], vm[2], vm[3]],  # z = -W/2
        [vm[4], vm[5], vm[6], vm[7]],  # z = +W/2
        [vm[0], vm[1], vm[5], vm[4]],  # y = -H/2
        [vm[3], vm[2], vm[6], vm[7]],  # y = +H/2
        [vm[0], vm[3], vm[7], vm[4]],  # x = 0 (clamped)
        [vm[1], vm[2], vm[6], vm[5]],  # x = L (loaded)
    ]
    face_colors = [
        "#dce6f2", "#dce6f2", "#cddceb", "#e6eef7",
        "#c0392b",  # clamped x = 0
        "#2980b9",  # loaded x = L
    ]
    poly = Poly3DCollection(
        faces,
        facecolors=face_colors,
        edgecolors="#2c3e50",
        linewidths=1.1,
        alpha=0.65,
    )
    ax3d.add_collection3d(poly)

    # Clamped wall backing plate at x = 0
    pad_y, pad_z = 22.0, 18.0
    wall = to_mpl(
        np.array(
            [
                [0.0, y0 - pad_y, z0 - pad_z],
                [0.0, y1 + pad_y, z0 - pad_z],
                [0.0, y1 + pad_y, z1 + pad_z],
                [0.0, y0 - pad_y, z1 + pad_z],
            ]
        )
    )
    ax3d.add_collection3d(
        Poly3DCollection([wall], facecolors="#e74c3c", edgecolors="#922b21", linewidths=1.0, alpha=0.18)
    )
    # Hatch lines on clamped face
    for hz in np.linspace(z0 - pad_z + 6, z1 + pad_z - 6, 7):
        p1 = to_mpl(np.array([[0.0, y0 - pad_y, hz]]))[0]
        p2 = to_mpl(np.array([[0.0, y1 + pad_y, hz]]))[0]
        ax3d.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color="#922b21", lw=0.6, alpha=0.45)

    # Downward shear arrows at x = L
    for z_arr in (-0.65 * W / 2, 0.0, 0.65 * W / 2):
        ax3d.quiver(
            L, z_arr, H / 2.0 + 30.0,
            0.0, 0.0, -28.0,
            color="#1f618d", linewidth=1.8, arrow_length_ratio=0.32,
        )

    # Curved torque arrow around +x axis at x = L + 22
    ang = np.linspace(0.2 * np.pi, 1.55 * np.pi, 50)
    r_arc = 28.0
    arc_x = np.full_like(ang, L + 24.0)
    arc_y = r_arc * np.cos(ang)  # engineering y
    arc_z = r_arc * np.sin(ang)  # engineering z
    # Right-hand twist around +x goes from +y toward +z
    ax3d.plot(arc_x, arc_z, arc_y, color="#8e44ad", lw=2.3)
    # Arrowhead at end of arc
    a_end = ang[-1]
    da = 0.08
    ax3d.quiver(
        L + 24.0,
        r_arc * np.sin(a_end - da),
        r_arc * np.cos(a_end - da),
        0.0,
        r_arc * (np.sin(a_end) - np.sin(a_end - da)) * 3.5,
        r_arc * (np.cos(a_end) - np.cos(a_end - da)) * 3.5,
        color="#8e44ad", linewidth=2.3, arrow_length_ratio=0.75,
    )

    # Dimension callouts placed in clear open space
    ax3d.plot([0, L], [z0 - 24, z0 - 24], [y0 - 28, y0 - 28], color="#2c3e50", lw=1.0, ls="--")
    ax3d.text(L / 2.0, z0 - 36, y0 - 44, f"L = {L:.0f} mm", color="#2c3e50", fontsize=9.5, ha="center", fontweight="bold")
    ax3d.text(L + 36, -12.0, -56.0, f"H = {H:.0f} mm", color="#2c3e50", fontsize=9.2, ha="left", fontweight="bold")
    ax3d.text(L * 0.42, 0.0, y1 + 26, f"W = {W:.0f} mm", color="#2c3e50", fontsize=9.2, ha="center", fontweight="bold")

    ax3d.text(-16, 0.0, y1 + 36, "Clamped\nx = 0, u = 0", color="#922b21", fontsize=9.0, fontweight="bold", ha="center")
    ax3d.text(L + 6, 0.0, y1 + 42, "Shear + Torque\nx = L", color="#1f618d", fontsize=9.0, fontweight="bold", ha="center")
    ax3d.text(L + 38, 28.0, 22.0, r"$+M_x$", color="#8e44ad", fontsize=10.5, fontweight="bold")

    ax3d.set_xlabel("x (mm)", labelpad=8, fontsize=9.5)
    ax3d.set_ylabel("z (mm)", labelpad=8, fontsize=9.5)
    ax3d.set_zlabel("y (mm, vertical)", labelpad=6, fontsize=9.5)
    ax3d.set_xticks([0, 100, 200, 300, 400])
    ax3d.set_yticks([-30, 0, 30])
    ax3d.set_zticks([-40, 0, 40])
    ax3d.set_xlim(-35, L + 55)
    ax3d.set_ylim(-W - 10, W + 10)
    ax3d.set_zlim(-H - 12, H + 20)
    ax3d.set_box_aspect((2.6, 1.0, 1.15))
    ax3d.view_init(elev=22, azim=-56)
    ax3d.set_title("(a) 3D Cantilever Geometry & Boundary Conditions", fontsize=11, fontweight="bold", pad=2)

    # --- Panel B: End-face x = L combined traction distribution ---
    ax2 = fig.add_subplot(gs[0, 1])
    zg = np.linspace(-W / 2.0, W / 2.0, 61)
    yg = np.linspace(-H / 2.0, H / 2.0, 81)
    ZZ, YY = np.meshgrid(zg, yg)
    TY = -t0 - alpha * ZZ
    TZ = alpha * YY
    TMAG = np.hypot(TY, TZ)

    cf = ax2.contourf(ZZ, YY, TMAG, levels=20, cmap="YlGnBu", alpha=0.88)
    cb = fig.colorbar(cf, ax=ax2, shrink=0.88, pad=0.04)
    cb.set_label(r"Traction magnitude $\|\mathbf{t}\|$ (MPa)", fontsize=9.5)

    # Quiver subgrid
    zq = np.linspace(-W / 2.0 + 3.0, W / 2.0 - 3.0, 7)
    yq = np.linspace(-H / 2.0 + 4.0, H / 2.0 - 4.0, 9)
    ZQ, YQ = np.meshgrid(zq, yq)
    TYQ = -t0 - alpha * ZQ
    TZQ = alpha * YQ
    ax2.quiver(ZQ, YQ, TZQ, TYQ, color="#1b2631", scale=110.0, width=0.0055, headwidth=3.8, headlength=4.5)

    # Mark center of zero traction (z = -t0/alpha, y = 0)
    z_zero = -t0 / alpha
    ax2.plot(z_zero, 0.0, "o", color="#c0392b", markersize=6, zorder=5, label=rf"$\mathbf{{t}}=\mathbf{{0}}$ at $z={z_zero:.0f}$ mm")
    ax2.axhline(0.0, color="#2c3e50", lw=0.7, ls=":", alpha=0.6)
    ax2.axvline(0.0, color="#2c3e50", lw=0.7, ls=":", alpha=0.6)

    ax2.set_aspect("equal")
    ax2.set_xlim(-W / 2.0, W / 2.0)
    ax2.set_ylim(-H / 2.0, H / 2.0)
    ax2.set_xlabel("z (mm)", fontsize=9.5)
    ax2.set_ylabel("y (mm)", fontsize=9.5)
    ax2.set_title(r"(b) End-Face Traction $\mathbf{t}(L,y,z)=(0,-t_0-\alpha z,\alpha y)$", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

    info_text = (
        f"Material: E = {E/1e3:.0f} GPa, ν = {nu:.2f} (Al 6061-T6)   |   "
        f"Mesh: 30×8×8 Hex8 (1,920 cells, 7,533 DOFs)   |   "
        f"Load: t₀ = {t0:.1f} MPa, α = {alpha:.2f} MPa/mm  →  Fy = {F_y/1e3:.2f} kN, Mx = {M_x/1e3:.0f} N·m"
    )
    fig.text(
        0.5, 0.035, info_text,
        ha="center", va="center",
        fontsize=8.8, family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8f9fa", edgecolor="#bdc3c7", lw=0.9),
    )

    fig.subplots_adjust(left=0.02, right=0.96, top=0.91, bottom=0.17, wspace=0.18)
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def plot_deformed_3d_von_mises(
    fig_path: Path,
    mesh: fx.Mesh,
    u_nodal: np.ndarray,
    vm_nodal: np.ndarray,
    bounds: tuple[tuple[float, float], ...],
    scale: float = 45.0,
) -> None:
    """Plot 3D deformed exterior surface colored by von Mises stress from two views."""
    bfacets = mesh.boundary_facets()  # (F_b, 4)
    coords_undef = mesh.vertices
    coords_def = coords_undef + scale * u_nodal

    # Reorder (x, y, z) -> (x, z, y) so vertical y-axis is upward in Matplotlib 3D
    def to_mpl(pts: np.ndarray) -> np.ndarray:
        return np.stack([pts[..., 0], pts[..., 2], pts[..., 1]], axis=-1)

    quads_def = to_mpl(coords_def[bfacets])  # (F_b, 4, 3)
    face_vm = vm_nodal[bfacets].mean(axis=1)  # (F_b,)

    cmap = plt.get_cmap("inferno")
    vmax = float(np.percentile(face_vm, 99.8))
    norm = Normalize(vmin=0.0, vmax=vmax)
    face_colors = cmap(norm(face_vm))

    wire_edges = extract_exterior_edges(bounds)

    fig = plt.figure(figsize=(13.0, 5.4), dpi=200)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.06)

    views = [
        (gs[0, 0], 20, -58, f"(a) Isometric View (Displacement ×{scale:.0f})"),
        (gs[0, 1], 16, 22, f"(b) Tip-End View Showing Twist & Bending (×{scale:.0f})"),
    ]

    all_pts = np.vstack([to_mpl(coords_undef), to_mpl(coords_def)])
    xmin, ymin_m, zmin_m = all_pts.min(axis=0)
    xmax, ymax_m, zmax_m = all_pts.max(axis=0)
    pad_x = 12.0
    pad_yz = 12.0

    for spec, elev, azim, title in views:
        ax = fig.add_subplot(spec, projection="3d")
        # Undeformed wireframe
        for p1, p2 in wire_edges:
            pm1 = to_mpl(p1)
            pm2 = to_mpl(p2)
            ax.plot(
                [pm1[0], pm2[0]], [pm1[1], pm2[1]], [pm1[2], pm2[2]],
                color="#7f8c8d", lw=0.95, ls="--", alpha=0.65,
            )

        poly = Poly3DCollection(
            quads_def,
            facecolors=face_colors,
            edgecolors=(0.15, 0.15, 0.15, 0.22),
            linewidths=0.35,
        )
        ax.add_collection3d(poly)

        ax.set_xlim(xmin - pad_x, xmax + pad_x)
        ax.set_ylim(ymin_m - pad_yz, ymax_m + pad_yz)
        ax.set_zlim(zmin_m - pad_yz, zmax_m + pad_yz)

        dx = (xmax - xmin) + 2 * pad_x
        dy = (ymax_m - ymin_m) + 2 * pad_yz
        dz = (zmax_m - zmin_m) + 2 * pad_yz
        ax.set_box_aspect((dx, dy, dz))
        ax.view_init(elev=elev, azim=azim)
        ax.set_xticks([0, 100, 200, 300, 400])
        ax.set_yticks([-30, 0, 30])
        ax.set_zticks([-80, -40, 0, 40])
        ax.set_xlabel("x (mm)", labelpad=8, fontsize=9.5)
        ax.set_ylabel("z (mm)", labelpad=7, fontsize=9.5)
        ax.set_zlabel("y (mm)", labelpad=6, fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=-4)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.22, 0.08, 0.56, 0.032])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label(r"Von Mises Equivalent Stress $\sigma_{\mathrm{vM}}$ (MPa)  [dashed wireframe = undeformed beam]", fontsize=9.8)

    fig.suptitle(
        "3D Hex8 Cantilever under Combined Vertical Shear & Torsion — Deformed Surface Stress",
        fontsize=12.5, fontweight="bold", y=0.97,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.89, bottom=0.17)
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def plot_stress_slices(
    fig_path: Path,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    stress_grid: np.ndarray,
    vm_grid: np.ndarray,
    nx: int,
    nz: int,
    L: float,
) -> None:
    """Plot 2D longitudinal and mid-span cross-section stress slices."""
    iz_mid = nz // 2  # z = 0 mid-plane
    ix_mid = nx // 2  # x = L/2 mid-span

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), dpi=200)

    # (a) Bending normal stress sigma_xx on longitudinal plane z = 0
    ax = axes[0, 0]
    x_long = X[iz_mid, :, :]
    y_long = Y[iz_mid, :, :]
    sxx_long = stress_grid[iz_mid, :, :, 0, 0]
    lim_sxx = float(np.max(np.abs(sxx_long)))
    norm_sxx = TwoSlopeNorm(vmin=-lim_sxx, vcenter=0.0, vmax=lim_sxx)
    cf0 = ax.contourf(x_long, y_long, sxx_long, levels=25, cmap="RdBu_r", norm=norm_sxx)
    ax.contour(x_long[:, :-1], y_long[:, :-1], sxx_long[:, :-1], levels=[0.0], colors="k", linewidths=1.0, linestyles="--")
    ax.axvline(L / 2.0, color="#2c3e50", lw=1.0, ls=":", alpha=0.8)
    ax.text(L / 2.0 + 4.0, 31.0, "slice x = L/2", fontsize=8.5, color="#2c3e50")
    cb0 = fig.colorbar(cf0, ax=ax, pad=0.03)
    cb0.set_label(r"$\sigma_{xx}$ (MPa)", fontsize=9.5)
    ax.set_xlabel("x (mm)", fontsize=9.5)
    ax.set_ylabel("y (mm)", fontsize=9.5)
    ax.set_title(r"(a) Bending Normal Stress $\sigma_{xx}$ on Mid-Plane $z = 0$", fontsize=10.5, fontweight="bold")

    # (b) Von Mises stress + in-plane shear traction vector on cross-section x = L/2
    ax = axes[0, 1]
    z_sec = Z[:, :, ix_mid]
    y_sec = Y[:, :, ix_mid]
    vm_sec = vm_grid[:, :, ix_mid]
    txy_sec = stress_grid[:, :, ix_mid, 0, 1]
    txz_sec = stress_grid[:, :, ix_mid, 0, 2]
    cf1 = ax.contourf(z_sec, y_sec, vm_sec, levels=24, cmap="inferno")
    ax.quiver(z_sec, y_sec, txz_sec, txy_sec, color="white", alpha=0.88, scale=140.0, width=0.005)
    cb1 = fig.colorbar(cf1, ax=ax, pad=0.03)
    cb1.set_label(r"$\sigma_{\mathrm{vM}}$ (MPa)", fontsize=9.5)
    ax.set_aspect("equal")
    ax.set_xlabel("z (mm)", fontsize=9.5)
    ax.set_ylabel("y (mm)", fontsize=9.5)
    ax.set_title(r"(b) $\sigma_{\mathrm{vM}}$ & Shear Vector $(\tau_{xz},\tau_{xy})$ at $x = L/2$", fontsize=10.5, fontweight="bold")

    # (c) Vertical shear stress tau_xy on cross-section x = L/2 (bending + torsion!)
    ax = axes[1, 0]
    lim_xy = float(np.max(np.abs(txy_sec)))
    norm_xy = TwoSlopeNorm(vmin=-lim_xy, vcenter=0.0, vmax=lim_xy)
    cf2 = ax.contourf(z_sec, y_sec, txy_sec, levels=25, cmap="RdBu_r", norm=norm_xy)
    ax.contour(z_sec, y_sec, txy_sec, levels=[0.0], colors="k", linewidths=1.0, linestyles="--")
    cb2 = fig.colorbar(cf2, ax=ax, pad=0.03)
    cb2.set_label(r"$\tau_{xy}$ (MPa)", fontsize=9.5)
    ax.set_aspect("equal")
    ax.set_xlabel("z (mm)", fontsize=9.5)
    ax.set_ylabel("y (mm)", fontsize=9.5)
    ax.set_title(r"(c) Combined Shear $\tau_{xy}$ at $x = L/2$ (Bending + Torsion)", fontsize=10.5, fontweight="bold")

    # (d) Transverse torsional shear stress tau_xz on cross-section x = L/2
    ax = axes[1, 1]
    lim_xz = float(np.max(np.abs(txz_sec)))
    norm_xz = TwoSlopeNorm(vmin=-lim_xz, vcenter=0.0, vmax=lim_xz)
    cf3 = ax.contourf(z_sec, y_sec, txz_sec, levels=25, cmap="RdBu_r", norm=norm_xz)
    ax.contour(z_sec, y_sec, txz_sec, levels=[0.0], colors="k", linewidths=1.0, linestyles="--")
    cb3 = fig.colorbar(cf3, ax=ax, pad=0.03)
    cb3.set_label(r"$\tau_{xz}$ (MPa)", fontsize=9.5)
    ax.set_aspect("equal")
    ax.set_xlabel("z (mm)", fontsize=9.5)
    ax.set_ylabel("y (mm)", fontsize=9.5)
    ax.set_title(r"(d) Torsional Shear $\tau_{xz}$ at $x = L/2$ (Saint-Venant Torsion)", fontsize=10.5, fontweight="bold")

    fig.suptitle(
        "3D Cantilever Stress Slices: Bending, Combined Shear Asymmetry, and Torsion",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def plot_strain_and_anticlastic(
    fig_path: Path,
    Y: np.ndarray,
    Z: np.ndarray,
    u_grid: np.ndarray,
    strain_grid: np.ndarray,
    nx: int,
    nu: float,
) -> None:
    """Plot 5 non-trivial 3D strain components at x = L/2 plus anticlastic + twist distortion."""
    ix_mid = nx // 2
    z_sec = Z[:, :, ix_mid]
    y_sec = Y[:, :, ix_mid]

    # Convert strains to microstrain (1e-6) for clean colorbar ticks
    micro = 1e6
    comps = [
        (strain_grid[:, :, ix_mid, 0, 0] * micro, r"(a) Axial Bending Strain $\varepsilon_{xx}$ ($\mu\varepsilon$)"),
        (strain_grid[:, :, ix_mid, 1, 1] * micro, r"(b) Vertical Poisson Strain $\varepsilon_{yy} \approx -\nu\varepsilon_{xx}$ ($\mu\varepsilon$)"),
        (strain_grid[:, :, ix_mid, 2, 2] * micro, r"(c) Lateral Anticlastic Strain $\varepsilon_{zz} \approx -\nu\varepsilon_{xx}$ ($\mu\varepsilon$)"),
        (strain_grid[:, :, ix_mid, 0, 1] * micro, r"(d) Combined Shear Strain $\varepsilon_{xy}$ ($\mu\varepsilon$)"),
        (strain_grid[:, :, ix_mid, 0, 2] * micro, r"(e) Torsional Shear Strain $\varepsilon_{xz}$ ($\mu\varepsilon$)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.6), dpi=200)
    flat_axes = axes.ravel()

    for ax, (field, title) in zip(flat_axes[:5], comps):
        lim = float(np.max(np.abs(field)))
        norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
        cf = ax.contourf(z_sec, y_sec, field, levels=23, cmap="RdBu_r", norm=norm)
        ax.contour(z_sec, y_sec, field, levels=[0.0], colors="k", linewidths=0.85, linestyles="--")
        cb = fig.colorbar(cf, ax=ax, pad=0.03, fraction=0.055)
        cb.set_label(r"$\mu\varepsilon$", fontsize=9.0)
        ax.set_aspect("equal")
        ax.set_xlabel("z (mm)", fontsize=9.0)
        ax.set_ylabel("y (mm)", fontsize=9.0)
        ax.set_title(title, fontsize=9.8, fontweight="bold")

    # (f) Magnified cross-section distortion at x = L/2 isolating anticlastic Poisson saddle + twist
    ax = flat_axes[5]
    uy_sec = u_grid[:, :, ix_mid, 1]
    uz_sec = u_grid[:, :, ix_mid, 2]

    # Remove mean vertical deflection and mean rigid rotation theta to isolate pure anticlastic saddle!
    uy_rel = uy_sec - np.mean(uy_sec)
    uz_rel = uz_sec - np.mean(uz_sec)
    # Least-squares rigid twist angle: uy_rigid = -theta * z, uz_rigid = +theta * y
    theta_mid = float(np.sum(y_sec * uz_rel - z_sec * uy_rel) / np.sum(y_sec**2 + z_sec**2))
    uy_anti = uy_rel + theta_mid * z_sec
    uz_anti = uz_rel - theta_mid * y_sec

    scale_total = 120.0
    scale_anti = 1500.0

    # Undeformed boundary outline
    def boundary_loop(zg: np.ndarray, yg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        top_z, top_y = zg[:, -1], yg[:, -1]
        right_z, right_y = zg[-1, ::-1], yg[-1, ::-1]
        bot_z, bot_y = zg[::-1, 0], yg[::-1, 0]
        left_z, left_y = zg[0, :], yg[0, :]
        return (
            np.concatenate([top_z, right_z, bot_z, left_z]),
            np.concatenate([top_y, right_y, bot_y, left_y]),
        )

    bz0, by0 = boundary_loop(z_sec, y_sec)
    bz_tot, by_tot = boundary_loop(z_sec + scale_total * uz_rel, y_sec + scale_total * uy_rel)
    bz_anti, by_anti = boundary_loop(z_sec + scale_anti * uz_anti, y_sec + scale_anti * uy_anti)

    ax.plot(bz0, by0, color="#7f8c8d", lw=1.4, ls="--", label="Undeformed section")
    ax.plot(bz_tot, by_tot, color="#2980b9", lw=1.9, label=f"Twist + distortion (×{scale_total:.0f})")
    ax.plot(bz_anti, by_anti, color="#c0392b", lw=2.1, label=f"Pure anticlastic saddle (×{scale_anti:.0f})")
    ax.fill(bz_anti, by_anti, color="#e74c3c", alpha=0.12)

    # Annotate Poisson lateral contraction (top) and expansion (bottom)
    ax.annotate("Tension: narrows\n" + r"($\varepsilon_{zz} < 0$)", xy=(0.0, 41.0), xytext=(0.0, 52.0),
                ha="center", fontsize=8.3, color="#922b21", fontweight="bold")
    ax.annotate("Compression: widens\n" + r"($\varepsilon_{zz} > 0$)", xy=(0.0, -41.0), xytext=(0.0, -64.0),
                ha="center", fontsize=8.3, color="#922b21", fontweight="bold")

    ax.set_aspect("equal")
    ax.set_xlim(-54, 54)
    ax.set_ylim(-70, 67)
    ax.set_xlabel("z (mm)", fontsize=9.0)
    ax.set_ylabel("y (mm)", fontsize=9.0)
    ax.set_title(rf"(f) Cross-Section Twist & Anticlastic Saddle ($\nu={nu:.2f}$)", fontsize=9.8, fontweight="bold")
    ax.legend(loc="center", fontsize=7.6, framealpha=0.92)
    ax.grid(True, ls=":", alpha=0.45)

    fig.suptitle(
        "3D Strain Tensor Components & Anticlastic Poisson Curvature at Mid-Span (x = L/2)",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    out_dir = Path(__file__).resolve().parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Geometry (mm) & Aluminum 6061-T6 material constants (MPa)
    L, H, W = 400.0, 80.0, 60.0
    E, nu = 70_000.0, 0.33
    G = E / (2.0 * (1.0 + nu))
    nx, ny, nz = 30, 8, 8
    bounds = ((0.0, L), (-H / 2.0, H / 2.0), (-W / 2.0, W / 2.0))

    # Combined vertical shear + twisting traction parameters on x = L
    t0 = 2.0        # MPa (uniform downward shear)
    alpha = 0.25    # MPa / mm (linear twisting traction couple)

    mesh = fx.box_hex(nx, ny, nz, bounds=bounds, degree=1)
    space = fx.FunctionSpace(mesh, n_components=3)
    physics = fx.LinearElasticity(E=E, nu=nu, dim=3, formulation="3d")

    bc_clamp = fx.DirichletBC.from_predicate(
        mesh,
        lambda x: np.isclose(x[:, 0], 0.0, atol=1e-9),
        value=[0.0, 0.0, 0.0],
    )

    def combined_end_traction(coords: np.ndarray) -> np.ndarray:
        y = coords[:, 1]
        z = coords[:, 2]
        return np.column_stack([np.zeros_like(y), -t0 - alpha * z, alpha * y])

    bc_load = fx.NeumannBC.on_boundary(
        mesh,
        lambda x: np.isclose(x[:, 0], L, atol=1e-9),
        value=combined_end_traction,
    )

    problem = fx.Problem(
        space=space,
        physics=physics,
        dirichlet_bcs=[bc_clamp],
        neumann_bcs=[bc_load],
    )
    cfg = fx.SolverConfig(rtol=1e-10, atol=1e-12)
    sol = problem.solve(cfg)
    t_solve = time.perf_counter() - t_start

    # Derived fields at quadrature points + consistent L2 nodal projection
    stress_fo = sol.compute_derived("stress")
    strain_fo = sol.compute_derived("strain")
    vm_fo = sol.compute_derived("von_mises")
    energy_fo = sol.compute_derived("strain_energy_density")

    u_nodal = np.asarray(sol.u, dtype=np.float64)
    stress_nodal = np.asarray(stress_fo.nodal_values(method="consistent_l2"), dtype=np.float64)
    strain_nodal = np.asarray(strain_fo.nodal_values(method="consistent_l2"), dtype=np.float64)
    vm_nodal = np.asarray(vm_fo.nodal_values(method="consistent_l2"), dtype=np.float64)
    vm_quad = np.asarray(vm_fo.quadrature_values, dtype=np.float64)

    # Global force & moment equilibrium check
    f_ext = np.asarray(problem.external_load, dtype=np.float64).reshape(-1, 3)
    r_int = np.asarray(
        assemble_internal_residual(space, physics, sol.u_flat, sol.params),
        dtype=np.float64,
    ).reshape(-1, 3)
    clamp_nodes = bc_clamp.nodes
    reactions = r_int[clamp_nodes] - f_ext[clamp_nodes]
    F_applied = f_ext.sum(axis=0)
    R_total = reactions.sum(axis=0)
    verts = mesh.vertices
    M_x_applied = float(np.sum(verts[:, 1] * f_ext[:, 2] - verts[:, 2] * f_ext[:, 1]))
    M_x_react = float(np.sum(verts[clamp_nodes, 1] * reactions[:, 2] - verts[clamp_nodes, 2] * reactions[:, 1]))
    M_z_react = float(np.sum(verts[clamp_nodes, 0] * reactions[:, 1] - verts[clamp_nodes, 1] * reactions[:, 0]))

    # Analytical references
    A = H * W
    I_z = W * (H**3) / 12.0
    I_p = H * W * (H**2 + W**2) / 12.0
    F_y_exact = -t0 * A
    M_x_exact = alpha * I_p
    kappa_s = 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu)
    delta_eb = F_y_exact * (L**3) / (3.0 * E * I_z)
    delta_timo = delta_eb + F_y_exact * L / (kappa_s * G * A)
    J_t = saint_venant_rect_torsion_constant(H, W)
    theta_sv = M_x_exact * L / (G * J_t)

    # Reshape structured box_hex nodal fields to (nz+1, ny+1, nx+1, ...)
    shape3 = (nz + 1, ny + 1, nx + 1)
    X = verts[:, 0].reshape(shape3)
    Y = verts[:, 1].reshape(shape3)
    Z = verts[:, 2].reshape(shape3)
    u_grid = u_nodal.reshape(shape3 + (3,))
    stress_grid = stress_nodal.reshape(shape3 + (3, 3))
    strain_grid = strain_nodal.reshape(shape3 + (3, 3))
    vm_grid = vm_nodal.reshape(shape3)

    # Tip centerline deflection & least-squares twist angle at x = L
    iy_mid, iz_mid, ix_mid = ny // 2, nz // 2, nx // 2
    uy_tip_center = float(u_grid[iz_mid, iy_mid, -1, 1])
    uy_tip_mean = float(np.mean(u_grid[:, :, -1, 1]))
    y_tip = Y[:, :, -1]
    z_tip = Z[:, :, -1]
    uy_tip_rel = u_grid[:, :, -1, 1] - uy_tip_mean
    uz_tip_rel = u_grid[:, :, -1, 2] - float(np.mean(u_grid[:, :, -1, 2]))
    theta_tip_fem = float(np.sum(y_tip * uz_tip_rel - z_tip * uy_tip_rel) / np.sum(y_tip**2 + z_tip**2))

    # Anticlastic Poisson ratio check at mid-span top/bottom centerlines (x=L/2, y=+-H/2, z=0)
    eps_xx_top = float(strain_grid[iz_mid, -1, ix_mid, 0, 0])
    eps_zz_top = float(strain_grid[iz_mid, -1, ix_mid, 2, 2])
    nu_eff_top = -eps_zz_top / eps_xx_top

    # Total elastic strain energy vs 0.5 * f_ext . u
    strain_energy = float(np.sum(np.asarray(energy_fo.quadrature_values) * np.asarray(energy_fo.JxW)))
    external_work_half = 0.5 * float(np.dot(f_ext.ravel(), u_nodal.ravel()))

    # Print structured summary
    print("=" * 72)
    print("Example 03: 3D Cantilever Beam (Combined Bending + Torsional Shear, Hex8)")
    print("=" * 72)
    print(f"JAX backend         : {jax.default_backend()}")
    print(f"Mesh                : {nx}x{ny}x{nz} Hex8 | {mesh.n_cells} cells | {mesh.n_vertices} nodes | {space.n_dofs} DOFs")
    print(f"Solver              : method={sol.solver_info.method}, prec={sol.solver_info.preconditioner}, "
          f"iters={sol.solver_info.iterations}, rel_res={sol.solver_info.relative_residual:.3e}, "
          f"converged={sol.solver_info.converged}")
    print(f"Solve elapsed       : {t_solve:.3f} s")
    print("-" * 72)
    print(f"Applied Force       : F = ({F_applied[0]:.3e}, {F_applied[1]:.3f}, {F_applied[2]:.3e}) N  (exact Fy = {F_y_exact:.3f} N)")
    print(f"Reaction Force      : R = ({R_total[0]:.3e}, {R_total[1]:.3f}, {R_total[2]:.3e}) N  (balance err = {np.linalg.norm(F_applied + R_total):.3e} N)")
    print(f"Applied Torque      : Mx = {M_x_applied:.2f} N*mm  (exact = {M_x_exact:.2f} N*mm)")
    print(f"Reaction Torque     : Rx = {M_x_react:.2f} N*mm  (balance err = {abs(M_x_applied + M_x_react):.3e} N*mm)")
    print(f"Root Bending Moment : Mz_react = {M_z_react:.2f} N*mm  (exact -Fy*L = {-F_y_exact * L:.2f} N*mm)")
    print(f"Energy Balance      : U_int = {strain_energy:.4f} N*mm, 0.5*W_ext = {external_work_half:.4f} N*mm "
          f"(rel diff = {abs(strain_energy - external_work_half)/strain_energy:.3e})")
    print("-" * 72)
    print(f"Tip deflection u_y  : FEM center = {uy_tip_center:.5f} mm, FEM mean = {uy_tip_mean:.5f} mm")
    print(f"  Analytical ref    : Euler-Bernoulli = {delta_eb:.5f} mm, Timoshenko = {delta_timo:.5f} mm "
          f"(FEM vs Timo diff = {100.0*(uy_tip_center - delta_timo)/abs(delta_timo):+.2f}%)")
    print(f"Tip twist theta_x   : FEM = {theta_tip_fem:.6f} rad ({np.degrees(theta_tip_fem):.4f} deg)")
    print(f"  Analytical ref    : Saint-Venant (free warp) = {theta_sv:.6f} rad ({np.degrees(theta_sv):.4f} deg) "
          f"(warping stiffening = {100.0*(theta_tip_fem - theta_sv)/theta_sv:+.2f}%)")
    print(f"Anticlastic ratio   : -eps_zz/eps_xx at (L/2, H/2, 0) = {nu_eff_top:.5f} (exact nu = {nu:.5f})")
    print("-" * 72)
    print(f"Max von Mises (nod) : {float(np.max(vm_nodal)):.3f} MPa  (quad max = {float(np.max(vm_quad)):.3f} MPa)")
    print(f"Mid-span (x = L/2) stress ranges (nodal):")
    s_mid = stress_grid[:, :, ix_mid]
    print(f"  sigma_xx          : [{s_mid[...,0,0].min():+.3f}, {s_mid[...,0,0].max():+.3f}] MPa  "
          f"(EB beam ref: +/-{abs(F_y_exact)*(L/2)*(H/2)/I_z:.3f} MPa)")
    print(f"  tau_xy            : [{s_mid[...,0,1].min():+.3f}, {s_mid[...,0,1].max():+.3f}] MPa")
    print(f"  tau_xz            : [{s_mid[...,0,2].min():+.3f}, {s_mid[...,0,2].max():+.3f}] MPa")
    print(f"  von_mises         : [{vm_grid[:,:,ix_mid].min():.3f}, {vm_grid[:,:,ix_mid].max():.3f}] MPa")
    e_mid = strain_grid[:, :, ix_mid] * 1e6
    print(f"Mid-span (x = L/2) strain ranges (microstrain):")
    print(f"  eps_xx            : [{e_mid[...,0,0].min():+.1f}, {e_mid[...,0,0].max():+.1f}] ue")
    print(f"  eps_yy            : [{e_mid[...,1,1].min():+.1f}, {e_mid[...,1,1].max():+.1f}] ue")
    print(f"  eps_zz            : [{e_mid[...,2,2].min():+.1f}, {e_mid[...,2,2].max():+.1f}] ue")
    print(f"  eps_xy            : [{e_mid[...,0,1].min():+.1f}, {e_mid[...,0,1].max():+.1f}] ue")
    print(f"  eps_xz            : [{e_mid[...,0,2].min():+.1f}, {e_mid[...,0,2].max():+.1f}] ue")
    print("=" * 72)

    # Generate all 4 figures
    plot_problem_schematic(
        out_dir / "problem_schematic.png",
        L=L, H=H, W=W, E=E, nu=nu, t0=t0, alpha=alpha, F_y=F_y_exact, M_x=M_x_exact,
    )
    plot_deformed_3d_von_mises(
        out_dir / "deformed_3d_von_mises.png",
        mesh=mesh, u_nodal=u_nodal, vm_nodal=vm_nodal, bounds=bounds, scale=45.0,
    )
    plot_stress_slices(
        out_dir / "stress_slices_3d.png",
        X=X, Y=Y, Z=Z, stress_grid=stress_grid, vm_grid=vm_grid, nx=nx, nz=nz, L=L,
    )
    plot_strain_and_anticlastic(
        out_dir / "strain_and_anticlastic.png",
        Y=Y, Z=Z, u_grid=u_grid, strain_grid=strain_grid, nx=nx, nu=nu,
    )
    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()
