"""2D Linear Elasticity: Timoshenko Cantilever Beam under Parabolic Tip Shear.

Solves a 2D plane-stress isotropic cantilever beam on [0, L] x [-H/2, H/2]
subjected to a parabolic downward shear traction on x = L and exact Timoshenko
end displacements on x = 0, then verifies displacement, stress, strain, and
convergence rates against the exact Timoshenko/Airy stress-function solution.

Run with:
    JAX_PLATFORMS=cpu MPLBACKEND=Agg python run.py
"""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

import femx

# ---------------------------------------------------------------------------
# Problem parameters (SI units: m, N, Pa)
# ---------------------------------------------------------------------------
L = 4.0  # Beam length [m]
H = 1.0  # Beam height [m]
C = 0.5 * H  # Half-height c = H / 2 [m]
I_AREA = H**3 / 12.0  # Second moment of area per unit thickness [m^4]

E_MOD = 200.0e9  # Young's modulus (structural steel) [Pa]
NU = 0.30  # Poisson's ratio [-]
G_MOD = E_MOD / (2.0 * (1.0 + NU))  # Shear modulus [Pa]
P_LOAD = 10.0e6  # Downward tip shear force per unit thickness [N/m]

NX, NY = 48, 12  # Primary Q2 quad mesh resolution (1:1 aspect ratio)
FIG_DIR = Path(__file__).resolve().parent / "figures"


# ---------------------------------------------------------------------------
# Exact Timoshenko / Airy stress-function analytical solution
# ---------------------------------------------------------------------------
def exact_displacement(coords: np.ndarray | jnp.ndarray) -> np.ndarray:
    """Exact Timoshenko plane-stress displacement (u_x, u_y) [m].

    Satisfies u_x(0, 0) = u_x(0, +/-c) = 0 and u_y(0, 0) = 0.
    """
    pts = np.asarray(coords, dtype=np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    coef = P_LOAD / (6.0 * E_MOD * I_AREA)
    ux = coef * y * ((6.0 * L - 3.0 * x) * x + (2.0 + NU) * (y**2 - C**2))
    uy = -coef * (3.0 * NU * y**2 * (L - x) + (4.0 + 5.0 * NU) * C**2 * x + (3.0 * L - x) * x**2)
    return np.column_stack([ux, uy])


def exact_displacement_gradient(coords: np.ndarray | jnp.ndarray) -> np.ndarray:
    """Exact displacement gradient grad(u)[m, comp, dir] for H^1 seminorm verification."""
    pts = np.asarray(coords, dtype=np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    coef = P_LOAD / (6.0 * E_MOD * I_AREA)
    dux_dx = coef * y * (6.0 * L - 6.0 * x)
    dux_dy = coef * ((6.0 * L - 3.0 * x) * x + (2.0 + NU) * (3.0 * y**2 - C**2))
    duy_dx = -coef * (-3.0 * NU * y**2 + (4.0 + 5.0 * NU) * C**2 + 6.0 * L * x - 3.0 * x**2)
    duy_dy = -coef * (6.0 * NU * y * (L - x))
    grad = np.empty((pts.shape[0], 2, 2), dtype=np.float64)
    grad[:, 0, 0] = dux_dx
    grad[:, 0, 1] = dux_dy
    grad[:, 1, 0] = duy_dx
    grad[:, 1, 1] = duy_dy
    return grad


def exact_stress(coords: np.ndarray | jnp.ndarray) -> np.ndarray:
    """Exact Airy Cauchy stress tensor [[s_xx, t_xy], [t_xy, s_yy]] [Pa]."""
    pts = np.asarray(coords, dtype=np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    sxx = P_LOAD * (L - x) * y / I_AREA
    syy = np.zeros_like(x)
    txy = -P_LOAD / (2.0 * I_AREA) * (C**2 - y**2)
    sigma = np.zeros((pts.shape[0], 2, 2), dtype=np.float64)
    sigma[:, 0, 0] = sxx
    sigma[:, 1, 1] = syy
    sigma[:, 0, 1] = txy
    sigma[:, 1, 0] = txy
    return sigma


def exact_tip_traction_y(coords: np.ndarray) -> np.ndarray:
    """Parabolic downward shear traction t_y(L, y) = -P/(2I) * (c^2 - y^2) [Pa]."""
    y = np.asarray(coords, dtype=np.float64)[:, 1]
    return -P_LOAD / (2.0 * I_AREA) * (C**2 - y**2)


def euler_bernoulli_deflection(x: np.ndarray) -> np.ndarray:
    """Classical Euler-Bernoulli centerline deflection (bending only) [m]."""
    return -P_LOAD / (6.0 * E_MOD * I_AREA) * (3.0 * L - x) * x**2


# ---------------------------------------------------------------------------
# Solver & visualization helpers
# ---------------------------------------------------------------------------
def solve_cantilever(nx: int, ny: int) -> tuple[femx.Mesh, femx.FunctionSpace, femx.Solution]:
    """Build Q2 quad mesh and solve the Timoshenko cantilever problem."""
    mesh = femx.rectangle_quad(
        nx=nx,
        ny=ny,
        bounds=((0.0, L), (-C, C)),
        degree=2,
    )
    space = femx.FunctionSpace(mesh, n_components=2)
    physics = femx.LinearElasticity(E=E_MOD, nu=NU, dim=2, formulation="plane_stress")

    bc_left = femx.DirichletBC.from_predicate(
        mesh,
        predicate=lambda pts: pts[:, 0] <= 1e-12,
        value=exact_displacement,
        component=None,
    )
    nbc_right = femx.NeumannBC.on_boundary(
        mesh,
        predicate=lambda pts: pts[:, 0] >= L - 1e-10,
        value=exact_tip_traction_y,
        component=1,
    )

    problem = femx.Problem(
        space=space,
        physics=physics,
        dirichlet_bcs=[bc_left],
        neumann_bcs=[nbc_right],
    )
    sol = problem.solve(femx.SolverConfig(method="auto", rtol=1e-12, atol=1e-14))
    return mesh, space, sol


def q2_to_triangulation(vertices: np.ndarray, cells: np.ndarray) -> mtri.Triangulation:
    """Subdivide each 9-node Q2 quad into 8 triangles using all quadratic nodes."""
    # Sub-quads: [0,4,8,7], [4,1,5,8], [8,5,2,6], [7,8,6,3]
    sub_tris = np.array(
        [
            [0, 4, 8],
            [0, 8, 7],
            [4, 1, 5],
            [4, 5, 8],
            [8, 5, 2],
            [8, 2, 6],
            [7, 8, 6],
            [7, 6, 3],
        ],
        dtype=np.int32,
    )
    tris = cells[:, sub_tris].reshape(-1, 3)
    return mtri.Triangulation(vertices[:, 0], vertices[:, 1], tris)


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 13,
            "figure.titleweight": "bold",
            "axes.linewidth": 0.9,
            "savefig.dpi": 200,
        }
    )


def add_matched_colorbar(fig, mappable, ax, label: str, *, orientation: str = "right", ticks=None):
    """Attach a colorbar cleanly matched to the rendered axes box (no overflow)."""
    divider = make_axes_locatable(ax)
    if orientation == "right":
        cax = divider.append_axes("right", size="3.4%", pad=0.10)
        cb = fig.colorbar(mappable, cax=cax, ticks=ticks)
    else:
        cax = divider.append_axes("bottom", size="14%", pad=0.48)
        cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", ticks=ticks)
    cb.set_label(label, fontsize=9.2)
    cb.ax.tick_params(labelsize=8.5)
    return cb


def fmt_sci_tex(val: float) -> str:
    """Format float as clean LaTeX mantissa x 10^{exp}."""
    s = f"{val:.2e}"
    mant, exp = s.split("e")
    return rf"{mant}\times 10^{{{int(exp)}}}"


# ---------------------------------------------------------------------------
# Figure 1: Problem Schematic
# ---------------------------------------------------------------------------
def plot_schematic(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 4.6))

    # Beam body
    beam = mpatches.Rectangle(
        (0.0, -C),
        L,
        H,
        facecolor="#e8f0f8",
        edgecolor="#1f3b5c",
        linewidth=2.0,
        zorder=2,
    )
    ax.add_patch(beam)

    # Neutral axis
    ax.plot([-0.25, L + 0.35], [0.0, 0.0], linestyle="--", color="#556b82", lw=1.1, zorder=3)
    ax.text(L * 0.50, 0.06, "Neutral axis ($y = 0$)", ha="center", va="bottom",
            fontsize=8.8, color="#3b4f63", style="italic")

    # Clamped / Timoshenko support wall hatching on x = 0
    ax.plot([0.0, 0.0], [-C - 0.16, C + 0.16], color="#1f3b5c", lw=2.4, zorder=4)
    for y_h in np.linspace(-C - 0.12, C + 0.14, 14):
        ax.plot([-0.16, 0.0], [y_h - 0.08, y_h], color="#4a5568", lw=1.0, zorder=3)
    # Three fixed reference points on x = 0: (0,0) and (0, +/-c)
    ax.scatter([0.0, 0.0, 0.0], [-C, 0.0, C], s=34, color="#c0392b", zorder=6)

    # Coordinate axes at origin (0, 0)
    ax.annotate(
        "", xy=(0.72, 0.0), xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color="#111111", lw=1.6),
        zorder=6,
    )
    ax.annotate(
        "", xy=(0.0, 0.72), xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color="#111111", lw=1.6),
        zorder=6,
    )
    ax.text(0.75, -0.04, "$x$", fontsize=11, fontweight="bold", ha="left", va="top")
    ax.text(0.08, 0.68, "$y$", fontsize=11, fontweight="bold", ha="left", va="center")

    # Parabolic shear traction distribution on x = L
    y_parab = np.linspace(-C, C, 80)
    tau_norm = 1.0 - (y_parab / C) ** 2
    x_env = L + 0.65 * tau_norm
    ax.fill_betweenx(y_parab, L, x_env, color="#f9d6d2", alpha=0.65, zorder=2)
    ax.plot(x_env, y_parab, color="#c0392b", lw=1.8, zorder=4)

    # Downward shear arrows centered vertically inside the parabolic profile
    for y_arr in np.linspace(-0.36, 0.36, 7):
        mag = 0.24 * (1.0 - (y_arr / C) ** 2)
        if mag > 0.04:
            x_pos = L + 0.56 * (1.0 - (y_arr / C) ** 2)
            ax.annotate(
                "",
                xy=(x_pos, y_arr - 0.5 * mag),
                xytext=(x_pos, y_arr + 0.5 * mag),
                arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.32", color="#c0392b", lw=1.3),
                zorder=5,
            )

    # Net force indicator arrow
    ax.annotate(
        "",
        xy=(L + 0.88, -0.42),
        xytext=(L + 0.88, 0.38),
        arrowprops=dict(arrowstyle="-|>,head_width=0.34,head_length=0.52", color="#922b21", lw=2.4),
        zorder=6,
    )
    ax.text(
        L + 0.98, 0.0,
        r"$t_y(L,y) = -\dfrac{P}{2I}(c^2 - y^2)$" "\n" r"$P = 10\ \mathrm{MN/m}$",
        ha="left", va="center", fontsize=9.5, color="#922b21",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff5f5", edgecolor="#e6b0aa", lw=0.9),
    )

    # Dimension arrows: Length L
    y_dim = -C - 0.34
    ax.plot([0.0, 0.0], [-C - 0.20, y_dim - 0.06], color="#2c3e50", lw=0.8)
    ax.plot([L, L], [-C - 0.04, y_dim - 0.06], color="#2c3e50", lw=0.8)
    ax.annotate(
        "", xy=(L, y_dim), xytext=(0.0, y_dim),
        arrowprops=dict(arrowstyle="<->", color="#2c3e50", lw=1.3),
    )
    ax.text(L / 2.0, y_dim - 0.06, r"$L = 4.0\ \mathrm{m}$", ha="center", va="top",
            fontsize=10, fontweight="bold", color="#2c3e50")

    # Dimension arrows: Height H
    x_dim = -0.34
    ax.plot([x_dim - 0.06, -0.18], [-C, -C], color="#2c3e50", lw=0.8)
    ax.plot([x_dim - 0.06, -0.18], [C, C], color="#2c3e50", lw=0.8)
    ax.annotate(
        "", xy=(x_dim, C), xytext=(x_dim, -C),
        arrowprops=dict(arrowstyle="<->", color="#2c3e50", lw=1.3),
    )
    ax.text(x_dim - 0.07, 0.0, r"$H = 2c$" "\n" r"$= 1.0\ \mathrm{m}$", ha="right", va="center",
            fontsize=9.5, fontweight="bold", color="#2c3e50")

    # Boundary condition annotations
    ax.text(
        L * 0.56, C + 0.14,
        r"Traction-free top & bottom: $\boldsymbol{\sigma}\mathbf{n} = \mathbf{0}$ on $y = \pm c$",
        ha="center", va="bottom", fontsize=9.2, color="#1f3b5c",
    )
    ax.text(
        -0.55, C + 0.34,
        r"Timoshenko-end BC on $x = 0$:" "\n"
        r"$\mathbf{u}(0,y) = \mathbf{u}_{\mathrm{exact}}(0,y)$" "\n"
        r"($u_x(0,0)=u_x(0,\pm c)=u_y(0,0)=0$)",
        ha="left", va="bottom", fontsize=8.8, color="#1f3b5c",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f8fb", edgecolor="#a9c4dc", lw=0.9),
    )

    # Material & mesh box
    ax.text(
        L * 0.50, -C + 0.11,
        r"Plane Stress Isotropic Steel: $E = 200\ \mathrm{GPa},\ \nu = 0.30,\ I = H^3/12$"
        "\n"
        rf"Q2 Structured Quad Mesh: ${NX}\times{NY} = {NX*NY}$ elements (9-node biquadratic)",
        ha="center", va="bottom", fontsize=8.8, color="#1b2631",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#bdc3c7", alpha=0.94, lw=0.8),
        zorder=5,
    )

    ax.set_xlim(-1.18, L + 2.38)
    ax.set_ylim(-1.15, 1.42)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("2D Timoshenko Cantilever Beam — Geometry, Material, and Boundary Conditions", pad=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Deformed Shape & Displacement Field
# ---------------------------------------------------------------------------
def plot_displacement_and_deformed(
    mesh: femx.Mesh,
    u_nodal: np.ndarray,
    out_path: Path,
) -> None:
    verts = mesh.vertices
    ux_mm = u_nodal[:, 0] * 1e3
    uy_mm = u_nodal[:, 1] * 1e3
    umag_mm = np.linalg.norm(u_nodal, axis=1) * 1e3

    scale = 25.0
    def_verts = verts + scale * u_nodal
    tri_undef = q2_to_triangulation(verts, mesh.cells)
    tri_def = q2_to_triangulation(def_verts, mesh.cells)

    fig = plt.figure(figsize=(12.6, 7.2))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.18, 1.0], hspace=0.36, wspace=0.30)

    # Panel (a): Undeformed vs scaled deformed shape colored by |u|
    ax0 = fig.add_subplot(gs[0, :])
    tc0 = ax0.tripcolor(tri_def, umag_mm, shading="gouraud", cmap="viridis")
    for cell in mesh.cells:
        loop = cell[[0, 4, 1, 5, 2, 6, 3, 7, 0]]
        ax0.plot(def_verts[loop, 0], def_verts[loop, 1], color="white", lw=0.22, alpha=0.35)
    ax0.plot([0, L, L, 0, 0], [-C, -C, C, C, -C], linestyle="--", color="#222222", lw=1.4, label="Undeformed outline")
    ax0.axhline(0.0, color="#666666", lw=0.7, ls=":", alpha=0.7)
    tip_idx = int(np.argmin((verts[:, 0] - L) ** 2 + verts[:, 1] ** 2))
    tip_x, tip_y = def_verts[tip_idx]
    ax0.scatter([tip_x], [tip_y], color="#e74c3c", s=45, zorder=6)
    ax0.annotate(
        f"Tip deflection $u_y(L,0) = {uy_mm[tip_idx]:.3f}$ mm\n(displayed $\\times {scale:.0f}$)",
        xy=(tip_x, tip_y),
        xytext=(L - 1.95, -1.00),
        fontsize=9.2,
        color="#1a1a1a",
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#c0392b", lw=0.9),
    )
    add_matched_colorbar(fig, tc0, ax0, r"Displacement magnitude $\|\mathbf{u}\|$ [mm]", orientation="right")
    ax0.set_aspect("equal")
    ax0.set_xlim(-0.12, L + 0.25)
    ax0.set_ylim(-1.16, 0.65)
    ax0.set_xlabel("$x$ [m]")
    ax0.set_ylabel("$y$ [m]")
    ax0.set_title(rf"(a) Deformed Configuration ($\times {scale:.0f}$ magnification) Colored by $\|\mathbf{{u}}\|$")
    ax0.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel (b): Axial displacement u_x (horizontal colorbar underneath matches beam width!)
    ax1 = fig.add_subplot(gs[1, 0])
    levels_ux = np.linspace(-2.4, 2.4, 25)
    cf1 = ax1.tricontourf(tri_undef, ux_mm, levels=levels_ux, cmap="RdBu_r", extend="both")
    ax1.tricontour(tri_undef, ux_mm, levels=np.linspace(-2.0, 2.0, 9), colors="#333333", linewidths=0.4, alpha=0.5)
    add_matched_colorbar(
        fig, cf1, ax1, r"Axial displacement $u_x$ [mm]",
        orientation="bottom", ticks=[-2.4, -1.6, -0.8, 0.0, 0.8, 1.6, 2.4],
    )
    ax1.set_aspect("equal")
    ax1.set_xlim(0.0, L)
    ax1.set_ylim(-C, C)
    ax1.set_xlabel("$x$ [m]")
    ax1.set_ylabel("$y$ [m]")
    ax1.set_title(r"(b) Axial Displacement $u_x(x, y)$ [mm]")

    # Panel (c): Centerline deflection curve FEA vs Timoshenko vs Euler-Bernoulli
    ax2 = fig.add_subplot(gs[1, 1])
    cl_mask = np.abs(verts[:, 1]) < 1e-12
    cl_order = np.argsort(verts[cl_mask, 0])
    x_cl = verts[cl_mask, 0][cl_order]
    uy_fea_cl = uy_mm[cl_mask][cl_order]

    x_dense = np.linspace(0.0, L, 200)
    uy_tim_dense = exact_displacement(np.column_stack([x_dense, np.zeros_like(x_dense)]))[:, 1] * 1e3
    uy_eb_dense = euler_bernoulli_deflection(x_dense) * 1e3

    ax2.plot(x_dense, uy_tim_dense, color="#1f77b4", lw=2.2, label="Timoshenko Exact (2D Airy)")
    ax2.plot(x_dense, uy_eb_dense, color="#7f8c8d", lw=1.6, ls="--", label="Euler-Bernoulli (bending only)")
    step = max(1, len(x_cl) // 16)
    ax2.scatter(x_cl[::step], uy_fea_cl[::step], s=28, facecolor="none", edgecolor="#d62728",
                linewidths=1.4, zorder=5, label="femx Q2 FEA")
    ax2.scatter([x_cl[-1]], [uy_fea_cl[-1]], s=28, facecolor="none", edgecolor="#d62728",
                linewidths=1.4, zorder=5)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.set_xlabel("$x$ [m]")
    ax2.set_ylabel(r"Centerline deflection $u_y(x, 0)$ [mm]")
    ax2.set_title(r"(c) Neutral-Axis Deflection: FEA vs Analytical")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95)

    fig.suptitle("Timoshenko Cantilever Beam — Displacement Field & Deformed Shape", y=0.98)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Multi-panel Stress Components
# ---------------------------------------------------------------------------
def plot_stress_components(
    mesh: femx.Mesh,
    stress_nodal: np.ndarray,
    vm_nodal: np.ndarray,
    out_path: Path,
) -> None:
    tri = q2_to_triangulation(mesh.vertices, mesh.cells)
    sxx = stress_nodal[:, 0, 0] * 1e-6  # MPa
    syy = stress_nodal[:, 1, 1] * 1e-6  # MPa
    txy = stress_nodal[:, 0, 1] * 1e-6  # MPa
    svm = vm_nodal * 1e-6  # MPa

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 5.4), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.40, wspace=0.28, top=0.88)

    # (a) sigma_xx
    ax = axes[0, 0]
    levels_xx = np.linspace(-240.0, 240.0, 25)
    cf = ax.tricontourf(tri, sxx, levels=levels_xx, cmap="RdBu_r", extend="both")
    ax.tricontour(tri, sxx, levels=np.linspace(-200, 200, 9), colors="#222222", linewidths=0.4, alpha=0.45)
    add_matched_colorbar(fig, cf, ax, r"$\sigma_{xx}$ [MPa]", ticks=[-240, -120, 0, 120, 240])
    ax.set_title(r"(a) Bending Normal Stress $\sigma_{xx}$ (peak $\pm 240$ MPa)")

    # (b) tau_xy
    ax = axes[0, 1]
    levels_xy = np.linspace(-15.0, 0.0, 25)
    cf = ax.tricontourf(tri, txy, levels=levels_xy, cmap="PuBu_r", extend="both")
    ax.tricontour(tri, txy, levels=np.linspace(-14, -2, 7), colors="#222222", linewidths=0.4, alpha=0.45)
    add_matched_colorbar(fig, cf, ax, r"$\tau_{xy}$ [MPa]", ticks=[-15, -12, -9, -6, -3, 0])
    ax.set_title(r"(b) Parabolic Shear Stress $\tau_{xy}$ (peak $-15.0$ MPa)")

    # (c) sigma_yy (exact = 0)
    ax = axes[1, 0]
    syy_kpa = syy * 1e3  # kPa
    vmax_kpa = max(float(np.max(np.abs(syy_kpa))), 1e-3)
    tc = ax.tripcolor(tri, syy_kpa, shading="gouraud", cmap="RdBu_r", vmin=-vmax_kpa, vmax=vmax_kpa)
    add_matched_colorbar(fig, tc, ax, r"$\sigma_{yy}$ [kPa]", ticks=[-60, -30, 0, 30, 60])
    ax.set_title(rf"(c) Transverse Stress $\sigma_{{yy}}$ (exact $=0$, max ${vmax_kpa:.1f}$ kPa)")

    # (d) von Mises stress
    ax = axes[1, 1]
    levels_vm = np.linspace(0.0, 240.0, 25)
    cf = ax.tricontourf(tri, svm, levels=levels_vm, cmap="inferno", extend="max")
    ax.tricontour(tri, svm, levels=[30, 60, 100, 150, 200], colors="white", linewidths=0.45, alpha=0.55)
    add_matched_colorbar(fig, cf, ax, r"$\sigma_{\mathrm{vM}}$ [MPa]", ticks=[0, 60, 120, 180, 240])
    ax.set_title(r"(d) Von Mises Equivalent Stress $\sigma_{\mathrm{vM}}$ [MPa]")

    for r in range(2):
        for c_idx in range(2):
            a = axes[r, c_idx]
            a.set_aspect("equal")
            a.set_xlim(0.0, L)
            a.set_ylim(-C, C)
            if r == 1:
                a.set_xlabel("$x$ [m]")
            if c_idx == 0:
                a.set_ylabel("$y$ [m]")

    fig.suptitle("Timoshenko Cantilever Beam — Cauchy Stress Components & Von Mises Stress", y=0.97)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Strain Components & Cross-Section Analytical Verification
# ---------------------------------------------------------------------------
def plot_strain_and_verification(
    mesh: femx.Mesh,
    strain_nodal: np.ndarray,
    stress_nodal: np.ndarray,
    l2_u_rel: float,
    l2_s_rel: float,
    out_path: Path,
) -> None:
    tri = q2_to_triangulation(mesh.vertices, mesh.cells)
    exx = strain_nodal[:, 0, 0] * 1e6  # microstrain
    eyy = strain_nodal[:, 1, 1] * 1e6  # microstrain
    gxy = 2.0 * strain_nodal[:, 0, 1] * 1e6  # engineering shear strain [urad]

    fig = plt.figure(figsize=(13.4, 7.6))
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[0.90, 1.15], hspace=0.42)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[0], wspace=0.22)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], wspace=0.26)

    # Top row: 3 non-trivial strain components with clean horizontal colorbars underneath
    ax_e1 = fig.add_subplot(gs_top[0, 0])
    cf1 = ax_e1.tricontourf(tri, exx, levels=np.linspace(-1200, 1200, 25), cmap="RdBu_r", extend="both")
    add_matched_colorbar(
        fig, cf1, ax_e1, r"$\varepsilon_{xx}$ [$\mu\varepsilon$]",
        orientation="bottom", ticks=[-1200, -600, 0, 600, 1200],
    )
    ax_e1.set_aspect("equal")
    ax_e1.set_xlabel("$x$ [m]")
    ax_e1.set_ylabel("$y$ [m]")
    ax_e1.set_title(r"(a) Axial Strain $\varepsilon_{xx}$")

    ax_e2 = fig.add_subplot(gs_top[0, 1])
    cf2 = ax_e2.tricontourf(tri, eyy, levels=np.linspace(-360, 360, 25), cmap="RdBu_r", extend="both")
    add_matched_colorbar(
        fig, cf2, ax_e2, r"$\varepsilon_{yy}$ [$\mu\varepsilon$]",
        orientation="bottom", ticks=[-360, -180, 0, 180, 360],
    )
    ax_e2.set_aspect("equal")
    ax_e2.set_xlabel("$x$ [m]")
    ax_e2.set_title(r"(b) Poisson Strain $\varepsilon_{yy} = -\nu\varepsilon_{xx}$")

    ax_e3 = fig.add_subplot(gs_top[0, 2])
    cf3 = ax_e3.tricontourf(tri, gxy, levels=np.linspace(-200, 0, 25), cmap="PuBu_r", extend="both")
    add_matched_colorbar(
        fig, cf3, ax_e3, r"$\gamma_{xy} = 2\varepsilon_{xy}$ [$\mu\mathrm{rad}$]",
        orientation="bottom", ticks=[-200, -150, -100, -50, 0],
    )
    ax_e3.set_aspect("equal")
    ax_e3.set_xlabel("$x$ [m]")
    ax_e3.set_title(r"(c) Engineering Shear Strain $\gamma_{xy}$")

    # Bottom row: Cross-section profiles at x = L/2 comparing FEA vs Timoshenko exact
    x_sec = 0.5 * L
    sec_mask = np.abs(mesh.vertices[:, 0] - x_sec) < 1e-10
    order = np.argsort(mesh.vertices[sec_mask, 1])
    y_fea = mesh.vertices[sec_mask, 1][order]
    sxx_fea = stress_nodal[sec_mask, 0, 0][order] * 1e-6
    txy_fea = stress_nodal[sec_mask, 0, 1][order] * 1e-6

    y_dense = np.linspace(-C, C, 200)
    sec_pts = np.column_stack([np.full_like(y_dense, x_sec), y_dense])
    sig_ex = exact_stress(sec_pts) * 1e-6
    sxx_ex = sig_ex[:, 0, 0]
    txy_ex = sig_ex[:, 0, 1]

    ax_p1 = fig.add_subplot(gs_bot[0, 0])
    ax_p1.plot(sxx_ex, y_dense, color="#1f77b4", lw=2.2, label="Timoshenko Exact")
    ax_p1.scatter(sxx_fea, y_fea, s=30, facecolor="none", edgecolor="#d62728",
                  linewidths=1.4, zorder=5, label="femx Q2 FEA ($L^2$ proj.)")
    ax_p1.axvline(0.0, color="#888888", lw=0.8, ls=":")
    ax_p1.axhline(0.0, color="#888888", lw=0.8, ls=":")
    ax_p1.grid(True, linestyle=":", alpha=0.55)
    ax_p1.set_xlabel(r"Bending stress $\sigma_{xx}(L/2, y)$ [MPa]")
    ax_p1.set_ylabel(r"Vertical coordinate $y$ [m]")
    ax_p1.set_title(rf"(d) Bending Stress Profile at Midspan ($x = L/2 = {x_sec:.1f}$ m)")
    ax_p1.legend(loc="upper left", frameon=True, framealpha=0.95)
    ax_p1.text(
        0.97, 0.08,
        "Global rel. $L^2$ errors:\n"
        rf"$\|\mathbf{{u}}_h - \mathbf{{u}}\|_{{L^2}} / \|\mathbf{{u}}\|_{{L^2}} = {fmt_sci_tex(l2_u_rel)}$" "\n"
        rf"$\|\boldsymbol{{\sigma}}_h - \boldsymbol{{\sigma}}\|_{{L^2}} / \|\boldsymbol{{\sigma}}\|_{{L^2}} = {fmt_sci_tex(l2_s_rel)}$",
        transform=ax_p1.transAxes, ha="right", va="bottom", fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#adb5bd", lw=0.8),
    )

    ax_p2 = fig.add_subplot(gs_bot[0, 1])
    ax_p2.plot(txy_ex, y_dense, color="#1f77b4", lw=2.2, label="Timoshenko Exact")
    ax_p2.scatter(txy_fea, y_fea, s=30, facecolor="none", edgecolor="#d62728",
                  linewidths=1.4, zorder=5, label="femx Q2 FEA ($L^2$ proj.)")
    ax_p2.axvline(0.0, color="#888888", lw=0.8, ls=":")
    ax_p2.axhline(0.0, color="#888888", lw=0.8, ls=":")
    ax_p2.grid(True, linestyle=":", alpha=0.55)
    ax_p2.set_xlabel(r"Shear stress $\tau_{xy}(L/2, y)$ [MPa]")
    ax_p2.set_ylabel(r"Vertical coordinate $y$ [m]")
    ax_p2.set_title(rf"(e) Parabolic Shear Profile at Midspan ($x = L/2 = {x_sec:.1f}$ m)")
    ax_p2.legend(loc="lower left", frameon=True, framealpha=0.95)

    fig.suptitle("Timoshenko Cantilever Beam — Strain Fields & Cross-Section Stress Verification", y=0.98)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------
def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    print("=" * 72)
    print("Example 01: 2D Timoshenko Cantilever Beam (Plane Stress, Q2 Quads)")
    print("=" * 72)

    # 1. Convergence study across 3 Q2 meshes
    print("\n[1] Q2 Mesh Convergence Study:")
    print(f"{'Mesh':>10s} {'DOFs':>7s} {'h [m]':>8s} {'L2(u) rel':>12s} {'Rate':>6s} {'L2(sig) rel':>13s} {'Rate':>6s}")
    prev_err_u = None
    prev_err_s = None
    prev_h = None
    primary_results = None

    for nx_c, ny_c in ((12, 3), (24, 6), (NX, NY)):
        mesh_c, space_c, sol_c = solve_cantilever(nx_c, ny_c)
        stress_fo = sol_c.compute_derived("stress")
        # Compute exact L2 norms via quadrature
        x_q = np.asarray(space_c.geometry.x_q).reshape(-1, 2)
        JxW = np.asarray(space_c.geometry.JxW).ravel()
        u_ex_q = exact_displacement(x_q)
        s_ex_q = exact_stress(x_q)
        u_norm = float(np.sqrt(np.sum(np.sum(u_ex_q**2, axis=1) * JxW)))
        s_norm = float(np.sqrt(np.sum(np.sum(s_ex_q**2, axis=(1, 2)) * JxW)))

        err_u_abs = sol_c.l2_error(exact_displacement)
        err_s_abs = stress_fo.l2_error(exact_stress)
        err_u_rel = err_u_abs / u_norm
        err_s_rel = err_s_abs / s_norm
        h = L / nx_c

        if prev_h is not None:
            rate_u = np.log(prev_err_u / err_u_rel) / np.log(prev_h / h)
            rate_s = np.log(prev_err_s / err_s_rel) / np.log(prev_h / h)
            r_u_str = f"{rate_u:6.2f}"
            r_s_str = f"{rate_s:6.2f}"
        else:
            r_u_str = "   ---"
            r_s_str = "   ---"

        print(
            f"{f'{nx_c}x{ny_c}':>10s} {space_c.n_dofs:7d} {h:8.4f} "
            f"{err_u_rel:12.3e} {r_u_str} {err_s_rel:13.3e} {r_s_str}"
        )
        prev_err_u, prev_err_s, prev_h = err_u_rel, err_s_rel, h
        if (nx_c, ny_c) == (NX, NY):
            primary_results = (mesh_c, space_c, sol_c, stress_fo, err_u_abs, err_u_rel, err_s_abs, err_s_rel)

    assert primary_results is not None
    mesh, space, sol, stress_fo, err_u_abs, err_u_rel, err_s_abs, err_s_rel = primary_results

    # 2. Extract nodal primary and derived fields
    u_nodal = np.asarray(sol.u, dtype=np.float64)
    strain_fo = sol.compute_derived("strain")
    vm_fo = sol.compute_derived("von_mises")

    stress_nodal = np.asarray(stress_fo.nodal_values("consistent_l2"), dtype=np.float64)
    strain_nodal = np.asarray(strain_fo.nodal_values("consistent_l2"), dtype=np.float64)
    vm_nodal = np.asarray(vm_fo.nodal_values("consistent_l2"), dtype=np.float64)

    # Quantitative verification summary
    tip_idx = int(np.argmin((mesh.vertices[:, 0] - L) ** 2 + mesh.vertices[:, 1] ** 2))
    root_top_idx = int(np.argmin(mesh.vertices[:, 0] ** 2 + (mesh.vertices[:, 1] - C) ** 2))
    mid_cl_idx = int(np.argmin((mesh.vertices[:, 0] - 0.5 * L) ** 2 + mesh.vertices[:, 1] ** 2))

    uy_tip_fea = u_nodal[tip_idx, 1]
    uy_tip_exact = float(exact_displacement(np.array([[L, 0.0]]))[0, 1])
    uy_tip_eb = float(euler_bernoulli_deflection(np.array([L]))[0])
    sxx_max_fea = stress_nodal[root_top_idx, 0, 0]
    sxx_max_exact = P_LOAD * L * C / I_AREA
    txy_mid_fea = stress_nodal[mid_cl_idx, 0, 1]
    txy_mid_exact = -P_LOAD * C**2 / (2.0 * I_AREA)
    syy_max_abs = float(np.max(np.abs(stress_nodal[:, 1, 1])))
    h1_err = sol.h1_seminorm_error(exact_displacement_gradient)

    print("\n[2] Primary Mesh Verification Summary (48x12 Q2):")
    print(f"    Elements / Nodes / DOFs      : {mesh.n_cells} / {mesh.n_vertices} / {space.n_dofs}")
    print(f"    Min element det(J)           : {float(space.geometry.det_J.min()):.6e}")
    print(f"    Linear solver residual       : {sol.residual_norm:.3e} ({sol.solver_info.iterations} iters)")
    print(f"    Tip deflection u_y(L, 0) FEA : {uy_tip_fea * 1e3:.6f} mm")
    print(f"    Tip deflection Exact (Timo.) : {uy_tip_exact * 1e3:.6f} mm  (rel err = {abs(uy_tip_fea - uy_tip_exact)/abs(uy_tip_exact):.3e})")
    print(f"    Tip deflection Euler-Bern.   : {uy_tip_eb * 1e3:.6f} mm  (shear adds {(uy_tip_exact/uy_tip_eb - 1)*100:.2f}%)")
    print(f"    Max bending s_xx(0, c) FEA   : {sxx_max_fea * 1e-6:.6f} MPa (exact = {sxx_max_exact * 1e-6:.6f} MPa)")
    print(f"    Midspan shear t_xy(L/2,0) FEA: {txy_mid_fea * 1e-6:.6f} MPa (exact = {txy_mid_exact * 1e-6:.6f} MPa)")
    print(f"    Max |sigma_yy| (exact = 0)   : {syy_max_abs * 1e-6:.3e} MPa")
    print(f"    Displacement L2 rel error    : {err_u_rel:.3e} (abs = {err_u_abs:.3e} m^2)")
    print(f"    Displacement H1 seminorm err : {h1_err:.3e}")
    print(f"    Stress L2 rel error          : {err_s_rel:.3e}")

    # 3. Generate figures
    print("\n[3] Generating figures...")
    plot_schematic(FIG_DIR / "problem_schematic.png")
    plot_displacement_and_deformed(mesh, u_nodal, FIG_DIR / "displacement_and_deformed.png")
    plot_stress_components(mesh, stress_nodal, vm_nodal, FIG_DIR / "stress_components.png")
    plot_strain_and_verification(
        mesh, strain_nodal, stress_nodal, err_u_rel, err_s_rel,
        FIG_DIR / "strain_and_verification.png",
    )
    for name in (
        "problem_schematic.png",
        "displacement_and_deformed.png",
        "stress_components.png",
        "strain_and_verification.png",
    ):
        print(f"    Saved {FIG_DIR / name}")


if __name__ == "__main__":
    main()
