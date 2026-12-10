"""2D Linear Elasticity: Infinite Plate with a Circular Hole — Isotropic vs Orthotropic Composite.

Builds a mapped, radially graded structured 9-node biquadratic (Q2) quad mesh
of the first-quadrant quarter-plate [0, W] x [0, H] with circular hole radius a,
applies symmetry roller BCs and uniform remote uniaxial tension sigma_0, and
solves both:
  1. Isotropic Aluminum (E = 70 GPa, nu = 0.30, plane stress) -> Kirsch solution (Kt = 3.0)
  2. Unidirectional Carbon/Epoxy Composite (E_x = 140 GPa, E_y = 10 GPa,
     nu_xy = 0.30, G_xy = 5 GPa) -> Lekhnitskii solution (Kt = 6.906)

Run with:
    JAX_PLATFORMS=cpu MPLBACKEND=Agg python run.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

import femx

# ---------------------------------------------------------------------------
# Problem parameters (units: length in mm [normalized by a=1], stress in MPa)
# ---------------------------------------------------------------------------
A_RAD = 1.0  # Circular hole radius a
W_PLATE = 24.0 * A_RAD  # Quarter-plate half-length W >> a (reduces finite-plate effect to ~1%)
H_PLATE = 24.0 * A_RAD  # Quarter-plate half-width H >> a
SIGMA_0 = 100.0  # Remote uniaxial tension along x-axis [MPa]

# Isotropic material: Aluminum alloy (plane stress)
E_ISO = 70.0e3  # Young's modulus [MPa] (70 GPa)
NU_ISO = 0.30  # Poisson's ratio [-]

# Orthotropic material: Unidirectional Carbon/Epoxy (0-deg fibers along x)
EX_ORT = 140.0e3  # Longitudinal modulus E_x [MPa] (140 GPa)
EY_ORT = 10.0e3  # Transverse modulus E_y [MPa] (10 GPa)
NUXY_ORT = 0.30  # Major Poisson's ratio nu_xy [-]
GXY_ORT = 5.0e3  # In-plane shear modulus G_xy [MPa] (5 GPa)

# Radially graded structured Q2 mesh parameters
N_RAD = 36  # Radial Q2 elements
N_THETA_HALF = 20  # Angular Q2 elements per 45-deg sector (40 angular total)
BETA_GRADE = 4.6  # Exponential radial grading factor toward r = a

FIG_DIR = Path(__file__).resolve().parent / "figures"


# ---------------------------------------------------------------------------
# Analytical solutions: Kirsch (1898) & Lekhnitskii (1968)
# ---------------------------------------------------------------------------
def kirsch_hoop_rim(theta: np.ndarray) -> np.ndarray:
    """Isotropic Kirsch hoop stress sigma_tt(a, theta) / sigma_0 on r = a."""
    return 1.0 - 2.0 * np.cos(2.0 * theta)


def kirsch_sxx_y_axis(y: np.ndarray) -> np.ndarray:
    """Isotropic Kirsch normal stress sigma_xx(0, y) / sigma_0 along x = 0, y >= a."""
    r = A_RAD / np.asarray(y, dtype=np.float64)
    return 1.0 + 0.5 * r**2 + 1.5 * r**4


def lekhnitskii_params() -> tuple[float, float, float, float]:
    """Return orthotropic parameters (k, n, beta1, beta2) for Carbon/Epoxy."""
    k = float(np.sqrt(EX_ORT / EY_ORT))
    n = float(np.sqrt(2.0 * (k - NUXY_ORT) + EX_ORT / GXY_ORT))
    disc = float(np.sqrt(n**2 - 4.0 * k))
    beta1 = 0.5 * (n + disc)
    beta2 = 0.5 * (n - disc)
    return k, n, beta1, beta2


def lekhnitskii_hoop_rim(theta: np.ndarray) -> np.ndarray:
    """Orthotropic Lekhnitskii exact hoop stress sigma_tt(a, theta) / sigma_0 on r = a."""
    k, n, _, _ = lekhnitskii_params()
    s = np.sin(theta)
    c = np.cos(theta)
    denom = s**4 + (n**2 - 2.0 * k) * (s**2) * (c**2) + (k**2) * (c**4)
    return (-k * c**2 + (1.0 + n) * s**2) / denom


def lekhnitskii_sxx_y_axis(y: np.ndarray) -> np.ndarray:
    """Orthotropic Lekhnitskii exact sigma_xx(0, y) / sigma_0 along x = 0, y >= a."""
    _, _, beta1, beta2 = lekhnitskii_params()
    mu1, mu2 = 1j * beta1, 1j * beta2
    y_arr = np.asarray(y, dtype=np.float64)

    def _map_term(beta: float) -> tuple[np.ndarray, np.ndarray]:
        t = y_arr / A_RAD
        rad = np.sqrt(np.maximum(beta**2 * t**2 - (beta**2 - 1.0), 0.0))
        rho = (beta * t + rad) / (1.0 + beta)
        zeta = 1j * rho
        mu = 1j * beta
        dz_dzeta = 0.5 * A_RAD * ((1.0 - 1j * mu) - (1.0 + 1j * mu) / (zeta**2))
        return zeta, dz_dzeta

    z1, dz1 = _map_term(beta1)
    z2, dz2 = _map_term(beta2)
    dpsi1 = (1j * A_RAD / (2.0 * (mu1 - mu2))) / (z1**2)
    dpsi2 = (-1j * A_RAD / (2.0 * (mu1 - mu2))) / (z2**2)
    p1 = dpsi1 / dz1
    p2 = dpsi2 / dz2
    return 1.0 + 2.0 * np.real(mu1**2 * p1 + mu2**2 * p2)


# ---------------------------------------------------------------------------
# Mapped curved Q2 quarter-plate mesh generator
# ---------------------------------------------------------------------------
def build_quarter_plate_q2(
    a: float = A_RAD,
    W: float = W_PLATE,
    H: float = H_PLATE,
    n_r: int = N_RAD,
    n_t_half: int = N_THETA_HALF,
    beta: float = BETA_GRADE,
) -> tuple[femx.Mesh, int, int]:
    """Construct a single-block curved Q2 quad mesh of [0, W] x [0, H] \\ B_a(0).

    Radial rays emanate from the circular arc r = a to the outer rectangle
    edges x = W (for theta <= atan(H/W)) and y = H (for theta >= atan(H/W)),
    with exponential radial grading concentrated near the hole rim. Every
    midside node on r = a lies strictly on the circle x^2 + y^2 = a^2.

    Returns (mesh, nr2, nt2) where the structured nodal grid has shape
    (nr2 + 1, nt2 + 1) in (radial, angular) order.
    """
    nr2 = 2 * n_r
    nt2 = 4 * n_t_half

    xi = np.linspace(0.0, 1.0, nr2 + 1)
    f = (np.exp(beta * xi) - 1.0) / (np.exp(beta) - 1.0)

    theta_corner = float(np.arctan2(H, W))
    th1 = np.linspace(0.0, theta_corner, 2 * n_t_half + 1)
    th2 = np.linspace(theta_corner, 0.5 * np.pi, 2 * n_t_half + 1)
    theta = np.concatenate([th1, th2[1:]])

    pin_x = a * np.cos(theta)
    pin_y = a * np.sin(theta)

    m = 2 * n_t_half
    pout_x = np.empty_like(theta)
    pout_y = np.empty_like(theta)
    pout_x[: m + 1] = W
    pout_y[: m + 1] = W * np.tan(theta[: m + 1])
    pout_x[m:] = H / np.tan(theta[m:])
    pout_y[m:] = H
    pout_x[m], pout_y[m] = W, H
    pout_x[-1], pout_y[-1] = 0.0, H

    X = (1.0 - f[:, None]) * pin_x[None, :] + f[:, None] * pout_x[None, :]
    Y = (1.0 - f[:, None]) * pin_y[None, :] + f[:, None] * pout_y[None, :]
    # Enforce exact zeros on symmetry planes
    Y[:, 0] = 0.0
    X[:, -1] = 0.0
    verts = np.column_stack([X.ravel(), Y.ravel()])

    # VTK_BIQUADRATIC_QUAD node ordering:
    # 0:(i0,j0), 1:(i2,j0), 2:(i2,j2), 3:(i0,j2),
    # 4:(i1,j0), 5:(i2,j1), 6:(i1,j2), 7:(i0,j1), 8:(i1,j1)
    stride = nt2 + 1
    cells = np.empty((n_r * 2 * n_t_half, 9), dtype=np.int32)
    idx = 0
    for er in range(n_r):
        i0, i1, i2 = 2 * er, 2 * er + 1, 2 * er + 2
        for et in range(2 * n_t_half):
            j0, j1, j2 = 2 * et, 2 * et + 1, 2 * et + 2
            cells[idx] = [
                i0 * stride + j0,
                i2 * stride + j0,
                i2 * stride + j2,
                i0 * stride + j2,
                i1 * stride + j0,
                i2 * stride + j1,
                i1 * stride + j2,
                i0 * stride + j1,
                i1 * stride + j1,
            ]
            idx += 1

    mesh = femx.Mesh(vertices=verts, cells=cells, cell_type=femx.CellType.QUAD, degree=2)
    return mesh, nr2, nt2


def q2_to_triangulation(vertices: np.ndarray, cells: np.ndarray) -> mtri.Triangulation:
    """Subdivide each 9-node Q2 quad into 8 triangles using all quadratic nodes."""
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
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.8,
            "figure.titlesize": 13,
            "figure.titleweight": "bold",
            "axes.linewidth": 0.9,
            "savefig.dpi": 200,
        }
    )


def add_matched_colorbar(fig, mappable, ax, label: str, *, ticks=None, size: str = "5.5%", pad: float = 0.08):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size=size, pad=pad)
    cb = fig.colorbar(mappable, cax=cax, ticks=ticks)
    cb.set_label(label, fontsize=9.0)
    cb.ax.tick_params(labelsize=8.2)
    return cb


def draw_hole_patch(ax, a: float = A_RAD) -> None:
    """Cleanly draw the circular hole cutout boundary in the first quadrant."""
    th = np.linspace(0.0, 0.5 * np.pi, 120)
    ax.plot(a * np.cos(th), a * np.sin(th), color="#1a1a1a", lw=1.2, zorder=5)


# ---------------------------------------------------------------------------
# Figure 1: Problem Schematic
# ---------------------------------------------------------------------------
def plot_schematic(mesh: femx.Mesh, out_path: Path) -> None:
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.2, 5.6))
    fig.subplots_adjust(wspace=0.14, top=0.88)

    # --- Left Panel: Full Plate + Symmetry Highlight ---
    L_vis = 3.2
    a_vis = 0.72
    plate = mpatches.Rectangle(
        (-L_vis, -L_vis), 2 * L_vis, 2 * L_vis,
        facecolor="#eef3f8", edgecolor="#1f3b5c", lw=1.8, zorder=1,
    )
    axL.add_patch(plate)
    # Subtle fiber direction lines (horizontal 0-deg fibers)
    for y_f in np.linspace(-L_vis + 0.35, L_vis - 0.35, 13):
        axL.plot([-L_vis + 0.12, L_vis - 0.12], [y_f, y_f], color="#9db4c8", lw=0.55, alpha=0.55, zorder=2)

    # Highlight first-quadrant modeled symmetry domain
    q_rect = mpatches.Rectangle(
        (0.0, 0.0), L_vis, L_vis,
        facecolor="#cfe2f3", edgecolor="#1a5276", lw=2.0, alpha=0.82, zorder=3,
    )
    axL.add_patch(q_rect)

    # Circular hole
    hole = mpatches.Circle((0.0, 0.0), a_vis, facecolor="white", edgecolor="#1f3b5c", lw=1.8, zorder=4)
    axL.add_patch(hole)

    # Symmetry axes
    axL.plot([-L_vis - 0.25, L_vis + 0.25], [0.0, 0.0], ls="--", color="#4a5568", lw=1.0, zorder=5)
    axL.plot([0.0, 0.0], [-L_vis - 0.25, L_vis + 0.25], ls="--", color="#4a5568", lw=1.0, zorder=5)

    # Hole radius arrow
    ang = np.radians(38)
    axL.annotate(
        "", xy=(a_vis * np.cos(ang), a_vis * np.sin(ang)), xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color="#111111", lw=1.3),
        zorder=6,
    )
    axL.text(0.14, 0.38, "$a$", fontsize=10.5, fontweight="bold", zorder=6)

    # Remote tension arrows on right and left edges
    for y_a in np.linspace(-L_vis + 0.45, L_vis - 0.45, 7):
        axL.annotate(
            "", xy=(L_vis + 0.85, y_a), xytext=(L_vis + 0.06, y_a),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color="#c0392b", lw=1.3),
            zorder=5,
        )
        axL.annotate(
            "", xy=(-L_vis - 0.85, y_a), xytext=(-L_vis - 0.06, y_a),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color="#c0392b", lw=1.3),
            zorder=5,
        )
    axL.text(L_vis + 0.92, 0.0, r"$\sigma_0$", fontsize=11.5, fontweight="bold", color="#c0392b", va="center", ha="left")
    axL.text(-L_vis - 0.92, 0.0, r"$\sigma_0$", fontsize=11.5, fontweight="bold", color="#c0392b", va="center", ha="right")

    # Fiber axis callout & modeled quadrant label
    axL.text(1.65, 1.85, "Modeled\nQuarter-Plate\n$[0, W]\\times[0, H]$", ha="center", va="center",
             fontsize=9.3, fontweight="bold", color="#154360",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#1a5276", alpha=0.92, lw=0.9), zorder=6)
    axL.text(0.0, -L_vis - 0.52, r"Full plate ($2W \times 2H$, $W=H=24a$); fibers along $x$ ($0^\circ$)",
             ha="center", va="top", fontsize=9.2, color="#2c3e50")
    axL.annotate(
        "", xy=(-1.2, -2.1), xytext=(-2.6, -2.1),
        arrowprops=dict(arrowstyle="<->", color="#1f4e78", lw=1.5), zorder=6,
    )
    axL.text(-1.9, -2.35, r"Fiber axis ($E_x$)", ha="center", va="top", fontsize=8.8, color="#1f4e78", fontweight="bold")

    axL.set_xlim(-L_vis - 1.35, L_vis + 1.35)
    axL.set_ylim(-L_vis - 0.95, L_vis + 0.65)
    axL.set_aspect("equal")
    axL.axis("off")
    axL.set_title("(a) Full Plate & Quarter-Symmetry Reduction", pad=6)

    # --- Right Panel: Quarter-Symmetry Domain + BCs + Graded Q2 Mesh Preview ---
    # Generate a clean schematic graded Q2 mesh strictly fitting [0, 4.0] x [0, 4.0]
    view_max = 4.0
    schem_mesh, _, _ = build_quarter_plate_q2(
        a=A_RAD, W=view_max, H=view_max, n_r=12, n_t_half=7, beta=2.1
    )
    s_verts = schem_mesh.vertices
    th_arc = np.linspace(0.0, 0.5 * np.pi, 100)
    poly_x = np.concatenate([[A_RAD], [view_max, view_max, 0.0], A_RAD * np.cos(th_arc[::-1])])
    poly_y = np.concatenate([[0.0], [0.0, view_max, view_max], A_RAD * np.sin(th_arc[::-1])])
    axR.fill(poly_x, poly_y, facecolor="#e8f1fa", edgecolor="none", zorder=1)

    for cell in schem_mesh.cells:
        loop = cell[[0, 4, 1, 5, 2, 6, 3, 7, 0]]
        pts = s_verts[loop]
        axR.plot(pts[:, 0], pts[:, 1], color="#5d8aa8", lw=0.55, alpha=0.72, zorder=2)

    # Outer & inner boundary outlines of schematic box
    axR.plot([A_RAD, view_max], [0.0, 0.0], color="#1f3b5c", lw=2.0, zorder=4)
    axR.plot([0.0, 0.0], [A_RAD, view_max], color="#1f3b5c", lw=2.0, zorder=4)
    axR.plot([view_max, view_max], [0.0, view_max], color="#c0392b", lw=2.0, zorder=4)
    axR.plot([0.0, view_max], [view_max, view_max], color="#1f3b5c", lw=2.0, zorder=4)
    axR.plot(A_RAD * np.cos(th_arc), A_RAD * np.sin(th_arc), color="#1f3b5c", lw=2.2, zorder=5)

    # Symmetry roller symbols on x = 0 (u_x = 0)
    for y_r in np.linspace(1.35, 3.65, 5):
        circ = mpatches.Circle((-0.11, y_r), 0.09, facecolor="white", edgecolor="#1f3b5c", lw=1.1, zorder=5)
        axR.add_patch(circ)
    axR.plot([-0.22, -0.22], [1.15, 3.85], color="#1f3b5c", lw=1.2, zorder=5)
    axR.text(-0.32, 2.50, r"Symmetry" "\n" r"$u_x = 0$" "\n" r"$\tau_{xy} = 0$",
             ha="right", va="center", fontsize=8.8, color="#1f3b5c", fontweight="bold")

    # Symmetry roller symbols on y = 0 (u_y = 0)
    for x_r in np.linspace(1.35, 3.65, 5):
        circ = mpatches.Circle((x_r, -0.11), 0.09, facecolor="white", edgecolor="#1f3b5c", lw=1.1, zorder=5)
        axR.add_patch(circ)
    axR.plot([1.15, 3.85], [-0.22, -0.22], color="#1f3b5c", lw=1.2, zorder=5)
    axR.text(2.50, -0.34, r"Symmetry: $u_y = 0,\ \tau_{xy} = 0$",
             ha="center", va="top", fontsize=8.8, color="#1f3b5c", fontweight="bold")

    # Remote tension arrows on x = W
    for y_a in np.linspace(0.45, view_max - 0.45, 6):
        axR.annotate(
            "", xy=(view_max + 0.72, y_a), xytext=(view_max + 0.06, y_a),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.34", color="#c0392b", lw=1.3),
            zorder=5,
        )
    axR.text(view_max + 0.78, 2.0, r"$t_x = \sigma_0$" "\n" r"$t_y = 0$" "\n" r"($x = W$)",
             ha="left", va="center", fontsize=9.0, color="#c0392b", fontweight="bold")

    # Top edge traction-free label
    axR.text(2.0, view_max + 0.16, r"Traction-free outer edge ($y = H$): $\boldsymbol{\sigma}\mathbf{n} = \mathbf{0}$",
             ha="center", va="bottom", fontsize=8.8, color="#1f3b5c")

    # Coordinate axes & angle theta inside hole
    axR.annotate("", xy=(0.75, 0.0), xytext=(0.0, 0.0),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.32", color="#111111", lw=1.4), zorder=6)
    axR.annotate("", xy=(0.0, 0.75), xytext=(0.0, 0.0),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.32", color="#111111", lw=1.4), zorder=6)
    axR.text(0.78, -0.10, "$x$", fontsize=10, fontweight="bold")
    axR.text(-0.14, 0.78, "$y$", fontsize=10, fontweight="bold", ha="right")

    # Highlight crown point (0, a) where Kt occurs
    axR.scatter([0.0], [A_RAD], s=48, color="#e74c3c", zorder=7)
    axR.annotate(
        r"Peak stress $K_t = \sigma_{xx}(0,a)/\sigma_0$",
        xy=(0.04, A_RAD + 0.04),
        xytext=(1.05, 1.55),
        fontsize=8.6,
        color="#922b21",
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#fff5f5", edgecolor="#e6b0aa", lw=0.8),
        zorder=7,
    )
    axR.text(0.42, 0.30, r"$r = a$" "\n" r"$\boldsymbol{\sigma}\mathbf{n}=\mathbf{0}$",
             ha="center", va="center", fontsize=8.2, color="#1f3b5c")

    # Material summary footer
    axR.text(
        2.0, -0.82,
        r"Isotropic Al: $E=70$ GPa, $\nu=0.30$  |  "
        r"Carbon/Epoxy: $E_x=140, E_y=10, G_{xy}=5$ GPa, $\nu_{xy}=0.30$",
        ha="center", va="top", fontsize=8.4, color="#2c3e50",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8f9fa", edgecolor="#bdc3c7", lw=0.8),
    )

    axR.set_xlim(-1.25, view_max + 1.55)
    axR.set_ylim(-1.25, view_max + 0.65)
    axR.set_aspect("equal")
    axR.axis("off")
    axR.set_title("(b) Quarter-Plate BCs & Near-Hole Graded Q2 Mesh", pad=6)

    fig.suptitle("Infinite Plate with a Circular Hole — Symmetry Model & Material Axes", y=0.97)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Isotropic Non-Trivial Stress & Strain Components (8 panels, 2x4)
# ---------------------------------------------------------------------------
def plot_isotropic_stress_strain(
    mesh: femx.Mesh,
    stress_iso: np.ndarray,
    vm_iso: np.ndarray,
    strain_iso: np.ndarray,
    out_path: Path,
) -> None:
    tri = q2_to_triangulation(mesh.vertices, mesh.cells)
    lim = 4.0 * A_RAD

    sxx = stress_iso[:, 0, 0] / SIGMA_0
    syy = stress_iso[:, 1, 1] / SIGMA_0
    txy = stress_iso[:, 0, 1] / SIGMA_0
    svm = vm_iso / SIGMA_0

    exx = strain_iso[:, 0, 0] * 1e6  # microstrain
    eyy = strain_iso[:, 1, 1] * 1e6  # microstrain
    exy = strain_iso[:, 0, 1] * 1e6  # tensorial shear strain [urad]

    fig, axes = plt.subplots(2, 4, figsize=(16.2, 7.6))
    fig.subplots_adjust(hspace=0.34, wspace=0.44, top=0.89)

    norm_syy = mcolors.TwoSlopeNorm(vmin=-1.05, vcenter=0.0, vmax=0.45)
    norm_eyy = mcolors.TwoSlopeNorm(vmin=-1600.0, vcenter=0.0, vmax=600.0)

    panels = [
        (axes[0, 0], sxx, np.linspace(-0.2, 3.05, 25), "inferno", None, r"$\sigma_{xx}/\sigma_0$",
         [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], r"(a) Normal Stress $\sigma_{xx}/\sigma_0$"),
        (axes[0, 1], syy, np.linspace(-1.05, 0.45, 25), "RdBu_r", norm_syy, r"$\sigma_{yy}/\sigma_0$",
         [-1.0, -0.5, 0.0, 0.2, 0.4], r"(b) Transverse Stress $\sigma_{yy}/\sigma_0$"),
        (axes[0, 2], txy, np.linspace(-0.90, 0.90, 25), "RdBu_r", None, r"$\tau_{xy}/\sigma_0$",
         [-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9], r"(c) Shear Stress $\tau_{xy}/\sigma_0$"),
        (axes[0, 3], svm, np.linspace(0.0, 3.05, 25), "plasma", None, r"$\sigma_{\mathrm{vM}}/\sigma_0$",
         [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], r"(d) Von Mises $\sigma_{\mathrm{vM}}/\sigma_0$"),
        (axes[1, 0], exx, np.linspace(-200, 4400, 25), "viridis", None, r"$\varepsilon_{xx}$ [$\mu\varepsilon$]",
         [0, 1000, 2000, 3000, 4000], r"(e) Axial Strain $\varepsilon_{xx}$"),
        (axes[1, 1], eyy, np.linspace(-1600, 600, 25), "RdBu_r", norm_eyy, r"$\varepsilon_{yy}$ [$\mu\varepsilon$]",
         [-1500, -1000, -500, 0, 500], r"(f) Transverse Strain $\varepsilon_{yy}$"),
        (axes[1, 2], exy, np.linspace(-1700, 1700, 25), "RdBu_r", None, r"$\varepsilon_{xy}$ [$\mu\mathrm{rad}$]",
         [-1600, -800, 0, 800, 1600], r"(g) Shear Strain $\varepsilon_{xy}$"),
    ]

    for ax, field, levels, cmap, norm, clabel, ticks, title in panels:
        cf = ax.tricontourf(tri, field, levels=levels, cmap=cmap, norm=norm, extend="both")
        draw_hole_patch(ax)
        add_matched_colorbar(fig, cf, ax, clabel, ticks=ticks, size="5.6%", pad=0.07)
        ax.set_xlim(0.0, lim)
        ax.set_ylim(0.0, lim)
        ax.set_aspect("equal")
        ax.set_title(title)

    # Panel (h): Graded Q2 Mesh Zoom in [0, 4a] x [0, 4a]
    ax_m = axes[1, 3]
    verts = mesh.vertices
    for cell in mesh.cells:
        pts = verts[cell[[0, 4, 1, 5, 2, 6, 3, 7, 0]]]
        if np.min(pts[:, 0]) <= lim and np.min(pts[:, 1]) <= lim:
            ax_m.plot(pts[:, 0], pts[:, 1], color="#1f4e78", lw=0.45, alpha=0.8)
    draw_hole_patch(ax_m)
    ax_m.set_xlim(0.0, lim)
    ax_m.set_ylim(0.0, lim)
    ax_m.set_aspect("equal")
    ax_m.set_title(rf"(h) Graded Q2 Mesh ($n_r={N_RAD}, n_\theta={2*N_THETA_HALF}$)")
    ax_m.text(
        0.96, 0.94,
        f"Full domain:\n$W=H={W_PLATE:.0f}a$\n{mesh.n_cells} Q2 cells\n{mesh.n_vertices} nodes",
        transform=ax_m.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#95a5a6", alpha=0.92, lw=0.8),
    )

    for r in range(2):
        for c in range(4):
            if r == 1:
                axes[r, c].set_xlabel("$x / a$")
            if c == 0:
                axes[r, c].set_ylabel("$y / a$")
            else:
                axes[r, c].set_yticklabels([])

    fig.suptitle(
        r"Isotropic Plate with Circular Hole (Aluminum, $E=70$ GPa, $\nu=0.30$) — Stress & Strain Fields",
        y=0.97,
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Isotropic vs Orthotropic Side-by-Side Comparison
# ---------------------------------------------------------------------------
def plot_orthotropic_comparison(
    mesh: femx.Mesh,
    stress_iso: np.ndarray,
    stress_ort: np.ndarray,
    kt_iso: float,
    kt_ort: float,
    out_path: Path,
) -> None:
    tri = q2_to_triangulation(mesh.vertices, mesh.cells)
    lim_x = 5.0 * A_RAD
    lim_y = 4.0 * A_RAD

    sxx_iso = stress_iso[:, 0, 0] / SIGMA_0
    sxx_ort = stress_ort[:, 0, 0] / SIGMA_0
    txy_iso = stress_iso[:, 0, 1] / SIGMA_0
    txy_ort = stress_ort[:, 0, 1] / SIGMA_0

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))
    fig.subplots_adjust(hspace=0.30, wspace=0.28, top=0.90)

    # Row 1: sigma_xx / sigma_0 on shared PowerNorm [0, 7] scale so both remote field & 7.01 peak pop
    levels_sxx = np.concatenate([np.linspace(0.0, 2.0, 17), np.linspace(2.25, 7.0, 20)])
    norm_sxx = mcolors.PowerNorm(gamma=0.58, vmin=0.0, vmax=7.0)
    line_sxx = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]

    for ax, field, title, kt_val in (
        (axes[0, 0], sxx_iso, rf"(a) Isotropic Aluminum: $\sigma_{{xx}}/\sigma_0$ ($K_t = {kt_iso:.3f}$)", kt_iso),
        (axes[0, 1], sxx_ort, rf"(b) Orthotropic Carbon/Epoxy: $\sigma_{{xx}}/\sigma_0$ ($K_t = {kt_ort:.3f}$)", kt_ort),
    ):
        cf = ax.tricontourf(tri, field, levels=levels_sxx, cmap="inferno", norm=norm_sxx, extend="both")
        ax.tricontour(tri, field, levels=line_sxx, colors="white", linewidths=0.45, alpha=0.55)
        draw_hole_patch(ax)
        ax.scatter([0.0], [A_RAD], s=42, color="#00e5ff", edgecolor="black", lw=0.8, zorder=6)
        ax.annotate(
            rf"Peak $K_t = {kt_val:.2f}$",
            xy=(0.05, A_RAD + 0.05),
            xytext=(0.75, 1.48),
            fontsize=8.8,
            color="white",
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#00e5ff", lw=1.2),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#1c1c1c", edgecolor="#00e5ff", alpha=0.85, lw=0.8),
            zorder=7,
        )
        add_matched_colorbar(fig, cf, ax, r"$\sigma_{xx}/\sigma_0$", ticks=[0, 0.5, 1, 2, 3, 4, 5, 6, 7], size="4.6%", pad=0.08)
        ax.set_xlim(0.0, lim_x)
        ax.set_ylim(0.0, lim_y)
        ax.set_aspect("equal")
        ax.set_title(title)

    # Row 2: shear stress tau_xy / sigma_0 on shared TwoSlopeNorm centered at 0
    levels_txy = np.linspace(-0.90, 0.35, 26)
    norm_txy = mcolors.TwoSlopeNorm(vmin=-0.90, vcenter=0.0, vmax=0.35)
    for ax, field, title in (
        (axes[1, 0], txy_iso, r"(c) Isotropic Aluminum: Shear Stress $\tau_{xy}/\sigma_0$"),
        (axes[1, 1], txy_ort, r"(d) Orthotropic Carbon/Epoxy: Extended Shear-Lag $\tau_{xy}/\sigma_0$"),
    ):
        cf = ax.tricontourf(tri, field, levels=levels_txy, cmap="RdBu_r", norm=norm_txy, extend="both")
        ax.tricontour(tri, field, levels=[-0.6, -0.3, -0.15, -0.05, 0.05], colors="#222222", linewidths=0.4, alpha=0.5)
        draw_hole_patch(ax)
        add_matched_colorbar(fig, cf, ax, r"$\tau_{xy}/\sigma_0$", ticks=[-0.9, -0.6, -0.3, 0.0, 0.2, 0.35], size="4.6%", pad=0.08)
        ax.set_xlim(0.0, lim_x)
        ax.set_ylim(0.0, lim_y)
        ax.set_aspect("equal")
        ax.set_title(title)

    for r in range(2):
        for c in range(2):
            if r == 1:
                axes[r, c].set_xlabel("$x / a$")
            if c == 0:
                axes[r, c].set_ylabel("$y / a$")

    fig.suptitle(
        r"Isotropic vs Orthotropic Composite ($E_x/E_y = 14,\ E_x/G_{xy} = 28$) — Stress Concentration Comparison",
        y=0.97,
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Angular & Radial Stress Profiles vs Kirsch & Lekhnitskii
# ---------------------------------------------------------------------------
def plot_stress_profiles(
    mesh: femx.Mesh,
    nr2: int,
    nt2: int,
    stress_iso: np.ndarray,
    stress_ort: np.ndarray,
    kt_iso: float,
    kt_ort: float,
    out_path: Path,
) -> None:
    stride = nt2 + 1
    # Hole rim nodes: radial index i = 0, angular j = 0..nt2
    rim_ids = np.arange(nt2 + 1, dtype=np.int32)
    rim_xy = mesh.vertices[rim_ids]
    theta_fea = np.arctan2(rim_xy[:, 1], rim_xy[:, 0])

    def _hoop_stress_norm(stress_arr: np.ndarray) -> np.ndarray:
        sxx = stress_arr[rim_ids, 0, 0]
        syy = stress_arr[rim_ids, 1, 1]
        sxy = stress_arr[rim_ids, 0, 1]
        s = np.sin(theta_fea)
        c = np.cos(theta_fea)
        stt = sxx * s**2 + syy * c**2 - 2.0 * sxy * s * c
        return stt / SIGMA_0

    stt_iso_fea = _hoop_stress_norm(stress_iso)
    stt_ort_fea = _hoop_stress_norm(stress_ort)

    # Net-section radial line x = 0: angular index j = nt2, radial i = 0..nr2
    yaxis_ids = np.arange(nr2 + 1, dtype=np.int32) * stride + nt2
    y_fea = mesh.vertices[yaxis_ids, 1]
    sxx_iso_y = stress_iso[yaxis_ids, 0, 0] / SIGMA_0
    sxx_ort_y = stress_ort[yaxis_ids, 0, 0] / SIGMA_0

    # Analytical dense curves
    th_dense = np.linspace(0.0, 0.5 * np.pi, 300)
    stt_kirsch = kirsch_hoop_rim(th_dense)
    stt_lekh = lekhnitskii_hoop_rim(th_dense)

    y_dense = np.linspace(A_RAD, 5.0 * A_RAD, 300)
    sxx_kirsch_y = kirsch_sxx_y_axis(y_dense)
    sxx_lekh_y = lekhnitskii_sxx_y_axis(y_dense)

    _, n_ort, _, _ = lekhnitskii_params()
    kt_ort_exact = 1.0 + n_ort

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.3))
    fig.subplots_adjust(wspace=0.25, top=0.86)

    # Panel (a): Angular hoop stress around hole rim r = a
    ax1.plot(np.degrees(th_dense), stt_kirsch, color="#1f77b4", lw=2.2, label="Isotropic — Kirsch Exact")
    ax1.scatter(np.degrees(theta_fea[::3]), stt_iso_fea[::3], s=32, facecolor="none", edgecolor="#1f77b4",
                linewidths=1.4, zorder=5, label="Isotropic — femx Q2 FEA")
    ax1.scatter([90.0], [stt_iso_fea[-1]], s=32, facecolor="none", edgecolor="#1f77b4", linewidths=1.4, zorder=5)

    ax1.plot(np.degrees(th_dense), stt_lekh, color="#c0392b", lw=2.2, label="Orthotropic — Lekhnitskii Exact")
    ax1.scatter(np.degrees(theta_fea[::3]), stt_ort_fea[::3], s=32, marker="^", facecolor="none", edgecolor="#c0392b",
                linewidths=1.3, zorder=5, label="Orthotropic — femx Q2 FEA")
    ax1.scatter([90.0], [stt_ort_fea[-1]], s=32, marker="^", facecolor="none", edgecolor="#c0392b", linewidths=1.3, zorder=5)

    ax1.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.set_xlim(-2.0, 93.0)
    ax1.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax1.set_xlabel(r"Polar angle $\theta$ from load/fiber axis [deg]")
    ax1.set_ylabel(r"Normalized hoop stress $\sigma_{\theta\theta}(a, \theta) / \sigma_0$")
    ax1.set_title(r"(a) Hoop Stress Around Circular Hole Rim ($r = a$)")
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, framealpha=0.95)

    # Annotate peak Kt values cleanly away from the legend
    ax1.annotate(
        rf"Ortho $K_t = {kt_ort:.2f}$ (exact ${kt_ort_exact:.2f}$)",
        xy=(90.0, kt_ort),
        xytext=(34.0, 4.95),
        fontsize=8.5,
        color="#922b21",
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#fff5f5", edgecolor="#e6b0aa", lw=0.8),
    )
    ax1.annotate(
        rf"Iso $K_t = {kt_iso:.2f}$ (exact $3.00$)",
        xy=(90.0, kt_iso),
        xytext=(24.0, 3.65),
        fontsize=8.5,
        color="#154360",
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#eef6fc", edgecolor="#a9cce3", lw=0.8),
    )

    # Panel (b): Radial decay along net section x = 0 (y >= a)
    vis_y = y_fea <= 5.0 * A_RAD + 1e-9
    y_sub = y_fea[vis_y]
    iso_sub = sxx_iso_y[vis_y]
    ort_sub = sxx_ort_y[vis_y]
    # Pick well-spaced marker indices (denser near y/a = 1)
    idx_pick = np.unique(np.concatenate([np.arange(0, min(14, len(y_sub)), 2), np.arange(0, len(y_sub), 4), [len(y_sub) - 1]]))

    ax2.plot(y_dense / A_RAD, sxx_kirsch_y, color="#1f77b4", lw=2.2, label="Isotropic — Kirsch Exact")
    ax2.scatter(y_sub[idx_pick] / A_RAD, iso_sub[idx_pick], s=32, facecolor="none", edgecolor="#1f77b4",
                linewidths=1.4, zorder=5, label="Isotropic — femx Q2 FEA")

    ax2.plot(y_dense / A_RAD, sxx_lekh_y, color="#c0392b", lw=2.2, label="Orthotropic — Lekhnitskii Exact")
    ax2.scatter(y_sub[idx_pick] / A_RAD, ort_sub[idx_pick], s=32, marker="^", facecolor="none", edgecolor="#c0392b",
                linewidths=1.3, zorder=5, label="Orthotropic — femx Q2 FEA")

    ax2.axhline(1.0, color="#555555", lw=1.1, ls="--", label=r"Remote stress $\sigma_{xx}/\sigma_0 = 1$")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.set_xlim(0.95, 5.05)
    ax2.set_xlabel(r"Normalized radial distance $y / a$ along net section ($x = 0$)")
    ax2.set_ylabel(r"Normalized stress $\sigma_{xx}(0, y) / \sigma_0$")
    ax2.set_title(r"(b) Net-Section Stress Decay Away from Hole ($x = 0$)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)

    # Quantitative summary box
    err_iso_pct = (kt_iso - 3.0) / 3.0 * 100.0
    err_ort_pct = (kt_ort - kt_ort_exact) / kt_ort_exact * 100.0
    ax2.text(
        0.97, 0.44,
        "Stress Concentration Factor $K_t$:\n"
        f"Isotropic: {kt_iso:.3f} vs 3.000 ({err_iso_pct:+.2f}%)\n"
        f"Ortho: {kt_ort:.3f} vs {kt_ort_exact:.3f} ({err_ort_pct:+.2f}%)\n"
        f"Finite domain $W=H={W_PLATE:.0f}a$",
        transform=ax2.transAxes, ha="right", va="center", fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8f9fa", edgecolor="#adb5bd", lw=0.8),
    )

    fig.suptitle("Hole-Rim & Net-Section Stress Verification — FEA vs Kirsch & Lekhnitskii Theory", y=0.97)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------
def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    print("=" * 76)
    print("Example 02: Plate with a Circular Hole — Isotropic vs Orthotropic Composite")
    print("=" * 76)

    # 1. Build radially graded curved Q2 mesh and verify element Jacobians
    mesh, nr2, nt2 = build_quarter_plate_q2()
    space = femx.FunctionSpace(mesh, n_components=2)
    det_j = np.asarray(space.geometry.det_J, dtype=np.float64)
    min_det_j = float(det_j.min())
    max_det_j = float(det_j.max())
    assert min_det_j > 0.0, f"Non-positive Jacobian detected: {min_det_j}"

    # Verify curved hole rim accuracy
    rim_ids = np.arange(nt2 + 1, dtype=np.int32)
    rim_r = np.linalg.norm(mesh.vertices[rim_ids], axis=1)
    max_rim_err = float(np.max(np.abs(rim_r - A_RAD)))

    print(f"\n[1] Mapped Graded Q2 Quarter-Plate Mesh (W = H = {W_PLATE:.0f}a):")
    print(f"    Elements / Nodes / DOFs : {mesh.n_cells} / {mesh.n_vertices} / {space.n_dofs}")
    print(f"    det(J) range            : [{min_det_j:.4e}, {max_det_j:.4e}] (all strictly positive)")
    print(f"    Max hole-rim |r - a|    : {max_rim_err:.3e}")

    # 2. Boundary conditions (symmetry rollers + remote uniaxial tension)
    bc_sym_x = femx.DirichletBC.from_predicate(
        mesh, lambda pts: pts[:, 0] <= 1e-10, 0.0, component=0
    )
    bc_sym_y = femx.DirichletBC.from_predicate(
        mesh, lambda pts: pts[:, 1] <= 1e-10, 0.0, component=1
    )
    nbc_tension = femx.NeumannBC.on_boundary(
        mesh, lambda pts: pts[:, 0] >= W_PLATE - 1e-8, SIGMA_0, component=0
    )
    solver_cfg = femx.SolverConfig(method="auto", rtol=1e-11, atol=1e-13)

    # 3. Solve Isotropic Aluminum (plane stress)
    phys_iso = femx.LinearElasticity(E=E_ISO, nu=NU_ISO, dim=2, formulation="plane_stress")
    prob_iso = femx.Problem(
        space=space,
        physics=phys_iso,
        dirichlet_bcs=[bc_sym_x, bc_sym_y],
        neumann_bcs=[nbc_tension],
    )
    sol_iso = prob_iso.solve(solver_cfg)
    stress_iso = np.asarray(sol_iso.compute_derived("stress").nodal_values("consistent_l2"), dtype=np.float64)
    strain_iso = np.asarray(sol_iso.compute_derived("strain").nodal_values("consistent_l2"), dtype=np.float64)
    vm_iso = np.asarray(sol_iso.compute_derived("von_mises").nodal_values("consistent_l2"), dtype=np.float64)

    # 4. Solve Orthotropic Carbon/Epoxy (plane stress)
    phys_ort = femx.LinearElasticity.orthotropic(
        dim=2, E_x=EX_ORT, E_y=EY_ORT, nu_xy=NUXY_ORT, G_xy=GXY_ORT
    )
    prob_ort = femx.Problem(
        space=space,
        physics=phys_ort,
        dirichlet_bcs=[bc_sym_x, bc_sym_y],
        neumann_bcs=[nbc_tension],
    )
    sol_ort = prob_ort.solve(solver_cfg)
    stress_ort = np.asarray(sol_ort.compute_derived("stress").nodal_values("consistent_l2"), dtype=np.float64)

    # 5. Quantitative verification against Kirsch & Lekhnitskii analytical solutions
    crown_idx = nt2  # (i=0, j=nt2) -> (0, a)
    side_idx = 0  # (i=0, j=0) -> (a, 0)

    kt_iso = float(stress_iso[crown_idx, 0, 0] / SIGMA_0)
    ks_iso = float(stress_iso[side_idx, 1, 1] / SIGMA_0)
    kt_ort = float(stress_ort[crown_idx, 0, 0] / SIGMA_0)
    ks_ort = float(stress_ort[side_idx, 1, 1] / SIGMA_0)

    k_ort, n_ort, beta1, beta2 = lekhnitskii_params()
    kt_iso_exact = 3.0
    ks_iso_exact = -1.0
    kt_ort_exact = 1.0 + n_ort
    ks_ort_exact = -1.0 / k_ort

    # Rim hoop-stress RMSE against analytical curves
    theta_rim = np.arctan2(mesh.vertices[rim_ids, 1], mesh.vertices[rim_ids, 0])
    s_th, c_th = np.sin(theta_rim), np.cos(theta_rim)
    stt_iso_fea = (
        stress_iso[rim_ids, 0, 0] * s_th**2
        + stress_iso[rim_ids, 1, 1] * c_th**2
        - 2.0 * stress_iso[rim_ids, 0, 1] * s_th * c_th
    ) / SIGMA_0
    stt_ort_fea = (
        stress_ort[rim_ids, 0, 0] * s_th**2
        + stress_ort[rim_ids, 1, 1] * c_th**2
        - 2.0 * stress_ort[rim_ids, 0, 1] * s_th * c_th
    ) / SIGMA_0
    rim_rmse_iso = float(np.sqrt(np.mean((stt_iso_fea - kirsch_hoop_rim(theta_rim)) ** 2)))
    rim_rmse_ort = float(np.sqrt(np.mean((stt_ort_fea - lekhnitskii_hoop_rim(theta_rim)) ** 2)))

    print("\n[2] Isotropic Aluminum Verification (Kirsch 1898):")
    print(f"    Solver residual / iters         : {sol_iso.residual_norm:.3e} / {sol_iso.solver_info.iterations}")
    print(f"    Crown Kt = s_xx(0,a)/s_0 FEA    : {kt_iso:.5f}  (exact inf-plate = {kt_iso_exact:.5f}, diff = {(kt_iso-kt_iso_exact)/kt_iso_exact*100:+.2f}%)")
    print(f"    Side s_yy(a,0)/s_0 FEA          : {ks_iso:.5f}  (exact inf-plate = {ks_iso_exact:.5f}, diff = {(ks_iso-ks_iso_exact)/abs(ks_iso_exact)*100:+.2f}%)")
    print(f"    Hole-rim hoop RMSE (s_tt/s_0)   : {rim_rmse_iso:.4f}")

    print("\n[3] Orthotropic Carbon/Epoxy Verification (Lekhnitskii 1968):")
    print(f"    Parameters k, n, beta1, beta2   : {k_ort:.4f}, {n_ort:.4f}, {beta1:.4f}, {beta2:.4f}")
    print(f"    Solver residual / iters         : {sol_ort.residual_norm:.3e} / {sol_ort.solver_info.iterations}")
    print(f"    Crown Kt = s_xx(0,a)/s_0 FEA    : {kt_ort:.5f}  (exact inf-plate = {kt_ort_exact:.5f}, diff = {(kt_ort-kt_ort_exact)/kt_ort_exact*100:+.2f}%)")
    print(f"    Side s_yy(a,0)/s_0 FEA          : {ks_ort:.5f}  (exact inf-plate = {ks_ort_exact:.5f}, diff = {(ks_ort-ks_ort_exact)/abs(ks_ort_exact)*100:+.2f}%)")
    print(f"    Hole-rim hoop RMSE (s_tt/s_0)   : {rim_rmse_ort:.4f}")
    print(f"    Orthotropic / Isotropic Kt ratio: {kt_ort / kt_iso:.3f}x (exact {kt_ort_exact / kt_iso_exact:.3f}x)")

    # 6. Generate figures
    print("\n[4] Generating figures...")
    plot_schematic(mesh, FIG_DIR / "problem_schematic.png")
    plot_isotropic_stress_strain(
        mesh, stress_iso, vm_iso, strain_iso, FIG_DIR / "isotropic_stress_strain.png"
    )
    plot_orthotropic_comparison(
        mesh, stress_iso, stress_ort, kt_iso, kt_ort, FIG_DIR / "orthotropic_comparison.png"
    )
    plot_stress_profiles(
        mesh, nr2, nt2, stress_iso, stress_ort, kt_iso, kt_ort, FIG_DIR / "stress_profiles.png"
    )
    for name in (
        "problem_schematic.png",
        "isotropic_stress_strain.png",
        "orthotropic_comparison.png",
        "stress_profiles.png",
    ):
        print(f"    Saved {FIG_DIR / name}")


if __name__ == "__main__":
    main()
