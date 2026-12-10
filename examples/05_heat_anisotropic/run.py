"""Example 05: 2D Anisotropic & Temperature-Dependent Nonlinear Heat Diffusion.

Demonstrates:
  - Part A (Linear Anisotropic): Rotated orthotropic thermal conductivity tensor
    K(theta) = R(theta) diag(k_par, k_perp) R(theta)^T with k_par / k_perp = 10
    at fiber angle theta = 35 deg, mixed Dirichlet/Neumann BCs, and a smooth
    Gaussian volumetric heat source Q(x, y). Highlights the non-collinearity
    between -grad(T) and Fourier heat flux q = -K grad(T), compared against an
    isotropic reference.
  - Part B (Nonlinear k(T)): Temperature-dependent conductivity
    k(T) = k_0 (1 + beta * T) solved via Newton-Raphson in femx, compared
    against constant-k linear models, verified by both global energy conservation
    and a Kirchhoff-transform analytical benchmark.

Run:
    JAX_PLATFORMS=cpu MPLBACKEND=Agg python examples/05_heat_anisotropic/run.py
"""

from __future__ import annotations

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

import femx as fx
from femx.fem.assembly import assemble_internal_residual

# ---------------------------------------------------------------------------
# Problem parameters
# ---------------------------------------------------------------------------
NX, NY = 24, 24  # Q2 mesh: 576 elements, 49 x 49 = 2401 nodes
T_LEFT = 100.0  # deg C
T_RIGHT = 0.0  # deg C

# Top localized Neumann heat flux on x in [0.25, 0.75] (aligned with mesh edges)
Q_TOP_PEAK = 240.0  # W/m^2 (integrated = 60.0 W/m)
X_PATCH_LO, X_PATCH_HI = 0.25, 0.75

# Smooth Gaussian volumetric heat source Q(x, y)
Q_VOL_PEAK = 2500.0  # W/m^3
XS, YS, SIGMA_S = 0.45, 0.35, 0.12

# Part A: Anisotropic orthotropic tensor
K_PAR = 10.0  # W/(m K)
K_PERP = 1.0  # W/(m K)
THETA_DEG = 35.0
K_ISO = 0.5 * (K_PAR + K_PERP)  # 5.5 W/(m K), matching trace(K)

# Part B: Nonlinear temperature-dependent conductivity k(T) = k0 * (1 + beta * T)
K0_NL = 2.0  # W/(m K)
BETA_NL = 0.02  # 1/K  => k(0)=2, k(50)=4, k(100)=6 W/(m K)
K_MID_LIN = K0_NL * (1.0 + BETA_NL * 0.5 * (T_LEFT + T_RIGHT))  # 4.0 W/(m K)

FIG_DIR = Path(__file__).resolve().parent / "figures"


# ---------------------------------------------------------------------------
# Physical definitions
# ---------------------------------------------------------------------------
def rotated_conductivity_tensor(k_par: float, k_perp: float, theta_deg: float) -> np.ndarray:
    th = math.radians(theta_deg)
    c, s = math.cos(th), math.sin(th)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    return R @ np.diag([k_par, k_perp]) @ R.T


def volumetric_source(x: jax.Array | np.ndarray) -> jax.Array:
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    r2 = (x_arr[:, 0] - XS) ** 2 + (x_arr[:, 1] - YS) ** 2
    return Q_VOL_PEAK * jnp.exp(-r2 / (2.0 * SIGMA_S**2))


def top_neumann_flux(x: np.ndarray) -> np.ndarray:
    xv = x[:, 0]
    inside = (xv >= X_PATCH_LO) & (xv <= X_PATCH_HI)
    s = np.where(
        inside,
        np.sin(np.pi * np.clip((xv - X_PATCH_LO) / (X_PATCH_HI - X_PATCH_LO), 0.0, 1.0)),
        0.0,
    )
    return Q_TOP_PEAK * (s**2)


def nonlinear_conductivity(T_q: jax.Array, params: dict[str, float]) -> jax.Array:
    return params["k0"] * (1.0 + params["beta"] * T_q)


# ---------------------------------------------------------------------------
# Helpers: structured Q2 grid mapping, misalignment, energy balance
# ---------------------------------------------------------------------------
def nodal_to_grid(
    mesh: fx.Mesh,
    values: np.ndarray,
    nx_nodes: int,
    ny_nodes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map Q2 nodal array (V, ...) onto exact regular (ny_nodes, nx_nodes, ...) grid."""
    verts = mesh.vertices
    dx = 1.0 / (nx_nodes - 1)
    dy = 1.0 / (ny_nodes - 1)
    ix = np.rint(verts[:, 0] / dx).astype(int)
    iy = np.rint(verts[:, 1] / dy).astype(int)
    assert np.max(np.abs(verts[:, 0] - ix * dx)) < 1e-12
    assert np.max(np.abs(verts[:, 1] - iy * dy)) < 1e-12
    grid = np.empty((ny_nodes, nx_nodes) + values.shape[1:], dtype=np.float64)
    grid[iy, ix] = values
    X = np.linspace(0.0, 1.0, nx_nodes)
    Y = np.linspace(0.0, 1.0, ny_nodes)
    return X, Y, grid


def compute_misalignment_deg(grad_T: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Angle in degrees between -grad(T) and heat flux q = -K grad(T) via atan2."""
    neg_g = -grad_T
    dot = np.sum(neg_g * q, axis=-1)
    cross = np.abs(neg_g[..., 0] * q[..., 1] - neg_g[..., 1] * q[..., 0])
    n_g = np.linalg.norm(neg_g, axis=-1)
    n_q = np.linalg.norm(q, axis=-1)
    ang = np.degrees(np.arctan2(cross, dot))
    return np.where((n_g > 1e-10) & (n_q > 1e-10), ang, 0.0)


def check_energy_conservation(
    problem: fx.Problem,
    sol: fx.Solution,
    left_nodes: np.ndarray,
    right_nodes: np.ndarray,
    X_grid: np.ndarray,
    Y_grid: np.ndarray,
    qx_grid: np.ndarray,
) -> dict[str, float]:
    """Verify exact weak-form nodal energy conservation & direct boundary flux integral."""
    space = problem.space
    geom = space.geometry

    # Integrated volumetric source and top Neumann boundary heat input
    Q_q = np.asarray(volumetric_source(geom.x_q.reshape(-1, 2))).reshape(geom.JxW.shape)
    Q_vol_total = float(np.sum(Q_q * np.asarray(geom.JxW)))
    # Exact external load sum = int Q dOmega + int q_in ds
    total_input = float(jnp.sum(problem.external_load))
    Q_top_total = total_input - Q_vol_total

    # Exact weak-form nodal reactions on Dirichlet boundaries:
    # R_react = R_int(T) - f_ext; sum_all R_int = 0 => -sum_D R_react = sum_all f_ext
    r_int = np.asarray(assemble_internal_residual(space, problem.physics, sol.u_flat, sol.params))
    f_ext = np.asarray(problem.external_load)
    r_react = r_int - f_ext

    # Positive reaction = heat entering domain through Dirichlet wall
    q_in_left = float(np.sum(r_react[left_nodes]))
    q_out_right = float(-np.sum(r_react[right_nodes]))
    net_out_dirichlet = q_out_right - q_in_left
    rel_err_weak = abs(net_out_dirichlet - total_input) / max(abs(total_input), 1e-12)

    # Direct quadrature/trapezoidal boundary flux integral: int (q_x(1,y) - q_x(0,y)) dy
    q_in_left_direct = float(np.trapezoid(qx_grid[:, 0], Y_grid))
    q_out_right_direct = float(np.trapezoid(qx_grid[:, -1], Y_grid))
    net_out_direct = q_out_right_direct - q_in_left_direct
    rel_err_direct = abs(net_out_direct - total_input) / max(abs(total_input), 1e-12)

    return {
        "Q_vol": Q_vol_total,
        "Q_top": Q_top_total,
        "Q_input_total": total_input,
        "Q_in_left": q_in_left,
        "Q_out_right": q_out_right,
        "Q_net_out_weak": net_out_dirichlet,
        "rel_err_weak": rel_err_weak,
        "Q_net_out_direct": net_out_direct,
        "rel_err_direct": rel_err_direct,
    }


def kirchhoff_exact_T(x: jax.Array | np.ndarray, k0: float, beta: float) -> jax.Array:
    """Exact 1D/2D Kirchhoff-transform solution for -div(k(T) grad T) = 0, T(0)=T_L, T(1)=0."""
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    phi_L = T_LEFT + 0.5 * beta * (T_LEFT**2)
    phi_x = (1.0 - x_arr[:, 0]) * phi_L
    return (-1.0 + jnp.sqrt(1.0 + 2.0 * beta * phi_x)) / beta


# ---------------------------------------------------------------------------
# Plotting style & figures
# ---------------------------------------------------------------------------
def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "figure.titlesize": 13.5,
            "figure.titleweight": "bold",
            "axes.grid": False,
            "savefig.dpi": 200,
        }
    )


def plot_problem_schematic(K_aniso: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 6.6))

    # Background domain rectangle
    rect = patches.Rectangle(
        (0.0, 0.0), 1.0, 1.0, facecolor="#f7f9fc", edgecolor="#1f2937", linewidth=2.2, zorder=2
    )
    ax.add_patch(rect)

    # Subtle fiber direction hatching lines at theta = 35 deg inside domain
    th = math.radians(THETA_DEG)
    dx_f, dy_f = math.cos(th), math.sin(th)
    for offset in np.linspace(-0.9, 1.2, 17):
        t_vals = np.linspace(-0.5, 1.8, 200)
        xl = t_vals * dx_f
        yl = offset + t_vals * dy_f
        mask = (xl >= 0.01) & (xl <= 0.99) & (yl >= 0.01) & (yl <= 0.99)
        if np.any(mask):
            ax.plot(xl[mask], yl[mask], color="#93c5fd", lw=0.9, alpha=0.55, zorder=2.5)

    # Volumetric Gaussian source Q(x, y) contours inside domain
    gx = np.linspace(0.0, 1.0, 120)
    gy = np.linspace(0.0, 1.0, 120)
    GX, GY = np.meshgrid(gx, gy)
    Q_field = Q_VOL_PEAK * np.exp(-((GX - XS) ** 2 + (GY - YS) ** 2) / (2.0 * SIGMA_S**2))
    cf = ax.contourf(
        GX, GY, Q_field, levels=[300, 750, 1300, 1900, 2500], cmap="YlOrRd", alpha=0.55, zorder=3
    )
    ax.contour(GX, GY, Q_field, levels=[300, 1000, 1900], colors="#b91c1c", linewidths=1.0, zorder=3.5)
    ax.plot(XS, YS, "o", color="#991b1b", ms=5, zorder=4)
    ax.annotate(
        r"Volumetric source $Q(x,y)$" "\n" r"$Q_0 = 2500\,\mathrm{W/m^3}$" "\n" r"$(x_s, y_s) = (0.45, 0.35)$",
        xy=(XS, YS),
        xytext=(0.10, 0.13),
        fontsize=9.3,
        color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff7ed", ec="#dc2626", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.3),
        zorder=6,
    )

    # Highlight Dirichlet boundaries
    ax.plot([0.0, 0.0], [0.0, 1.0], color="#dc2626", lw=5.0, solid_capstyle="butt", zorder=5)
    ax.plot([1.0, 1.0], [0.0, 1.0], color="#2563eb", lw=5.0, solid_capstyle="butt", zorder=5)

    # Bottom insulated wall with hatch ticks
    ax.plot([0.0, 1.0], [0.0, 0.0], color="#374151", lw=2.8, zorder=5)
    for xh in np.linspace(0.04, 0.96, 20):
        ax.plot([xh, xh - 0.028], [0.0, -0.038], color="#4b5563", lw=1.0, zorder=4)

    # Top insulated segments + localized Neumann heat flux patch [0.25, 0.75]
    ax.plot([0.0, X_PATCH_LO], [1.0, 1.0], color="#374151", lw=2.8, zorder=5)
    ax.plot([X_PATCH_HI, 1.0], [1.0, 1.0], color="#374151", lw=2.8, zorder=5)
    ax.plot([X_PATCH_LO, X_PATCH_HI], [1.0, 1.0], color="#ea580c", lw=4.5, zorder=5.5)
    for xh in list(np.linspace(0.03, 0.23, 6)) + list(np.linspace(0.77, 0.97, 6)):
        ax.plot([xh, xh + 0.024], [1.0, 1.036], color="#4b5563", lw=1.0, zorder=4)

    # Incoming Neumann flux profile arrows on top patch
    xp_curve = np.linspace(X_PATCH_LO, X_PATCH_HI, 80)
    yp_curve = 1.0 + 0.14 * np.sin(np.pi * (xp_curve - X_PATCH_LO) / (X_PATCH_HI - X_PATCH_LO)) ** 2
    ax.plot(xp_curve, yp_curve, color="#c2410c", lw=1.6, ls="--", zorder=5)
    for xa in np.linspace(X_PATCH_LO + 0.05, X_PATCH_HI - 0.05, 7):
        h = 0.14 * math.sin(math.pi * (xa - X_PATCH_LO) / (X_PATCH_HI - X_PATCH_LO)) ** 2
        if h > 0.025:
            ax.annotate(
                "",
                xy=(xa, 1.005),
                xytext=(xa, 1.0 + h),
                arrowprops=dict(arrowstyle="-|>", color="#ea580c", lw=1.6, mutation_scale=11),
                zorder=6,
            )

    # Rotated principal conductivity axes triad at (0.76, 0.67) — clear of info box
    cx, cy = 0.76, 0.66
    L_par, L_perp = 0.21, 0.12
    e_par = np.array([math.cos(th), math.sin(th)])
    e_perp = np.array([-math.sin(th), math.cos(th)])
    ax.plot([cx, cx + 0.18], [cy, cy], color="#6b7280", lw=1.1, ls=":", zorder=5)
    arc = patches.Arc(
        (cx, cy), 0.15, 0.15, angle=0.0, theta1=0.0, theta2=THETA_DEG, color="#1d4ed8", lw=1.5, zorder=5
    )
    ax.add_patch(arc)
    ax.text(cx + 0.095, cy + 0.020, r"$\theta = 35^\circ$", fontsize=9.5, color="#1d4ed8", fontweight="bold", zorder=6)

    ax.annotate(
        "",
        xy=(cx + L_par * e_par[0], cy + L_par * e_par[1]),
        xytext=(cx, cy),
        arrowprops=dict(arrowstyle="-|>", color="#1d4ed8", lw=2.4, mutation_scale=14),
        zorder=6,
    )
    ax.annotate(
        "",
        xy=(cx + L_perp * e_perp[0], cy + L_perp * e_perp[1]),
        xytext=(cx, cy),
        arrowprops=dict(arrowstyle="-|>", color="#0f766e", lw=2.0, mutation_scale=12),
        zorder=6,
    )
    ax.text(
        cx + L_par * e_par[0] - 0.015,
        cy + L_par * e_par[1] + 0.025,
        r"$k_\parallel = 10$",
        fontsize=9.6,
        color="#1d4ed8",
        fontweight="bold",
        ha="center",
        zorder=6,
    )
    ax.text(
        cx + L_perp * e_perp[0] + 0.005,
        cy + L_perp * e_perp[1] + 0.022,
        r"$k_\perp = 1$",
        fontsize=9.4,
        color="#0f766e",
        fontweight="bold",
        ha="center",
        zorder=6,
    )

    # Boundary labels
    ax.text(
        -0.06,
        0.50,
        "Dirichlet\n" r"$T_L = 100\,^\circ\mathrm{C}$",
        color="#b91c1c",
        fontweight="bold",
        fontsize=10.5,
        ha="right",
        va="center",
        rotation=90,
    )
    ax.text(
        1.06,
        0.50,
        "Dirichlet\n" r"$T_R = 0\,^\circ\mathrm{C}$",
        color="#1d4ed8",
        fontweight="bold",
        fontsize=10.5,
        ha="left",
        va="center",
        rotation=270,
    )
    ax.text(
        0.50,
        1.16,
        r"Neumann patch $x \in [0.25, 0.75]$: $q_{\mathrm{in}}(x) = 240\,\sin^2(\pi\frac{x-0.25}{0.5})\;\mathrm{W/m^2}$",
        color="#c2410c",
        fontweight="bold",
        fontsize=9.8,
        ha="center",
        va="bottom",
    )
    ax.text(
        0.50,
        -0.09,
        r"Insulated bottom wall: $\mathbf{q} \cdot \mathbf{n} = 0$  ($\Omega = [0,1]\times[0,1]$, $24\times 24$ Q2 mesh)",
        color="#374151",
        fontsize=9.8,
        ha="center",
        va="top",
    )

    # Info box for Part A & Part B
    info_text = (
        "Part A (Linear Anisotropic):\n"
        r"$K_{xx}=7.04,\;K_{yy}=3.96,\;K_{xy}=4.23$" "\n"
        r"$\mathrm{W/(m\cdot K)}$  ($k_\parallel/k_\perp = 10$)"
        "\n\n"
        "Part B (Nonlinear $k(T)$):\n"
        r"$k(T) = 2.0\,(1 + 0.02\,T)\;\mathrm{W/(m\cdot K)}$"
    )
    ax.text(
        0.03,
        0.96,
        info_text,
        fontsize=8.3,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.34", fc="white", ec="#64748b", lw=1.0, alpha=0.95),
        zorder=7,
    )

    ax.set_xlim(-0.20, 1.20)
    ax.set_ylim(-0.18, 1.27)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x\;\mathrm{[m]}$")
    ax.set_ylabel(r"$y\;\mathrm{[m]}$")
    ax.set_title("2D Heat Diffusion Benchmark: Domain, Mixed BCs, Source & Fiber Orientation", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "problem_schematic.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_temperature_and_streamlines(
    X: np.ndarray,
    Y: np.ndarray,
    T_iso: np.ndarray,
    q_iso: np.ndarray,
    T_aniso: np.ndarray,
    q_aniso: np.ndarray,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4), constrained_layout=True)

    vmin = 0.0
    vmax = float(max(T_iso.max(), T_aniso.max()))
    levels = np.linspace(vmin, vmax, 25)
    iso_levels = np.linspace(10.0, math.floor(vmax / 10.0) * 10.0, int(math.floor(vmax / 10.0)))

    panels = [
        (
            axes[0],
            T_iso,
            q_iso,
            f"Isotropic Reference ($k_{{\\mathrm{{iso}}}} = {K_ISO:.1f}$ W/(m·K))\n"
            r"Flux $\mathbf{q} \perp$ Isotherms ($\angle(-\nabla T, \mathbf{q}) = 0^\circ$)",
        ),
        (
            axes[1],
            T_aniso,
            q_aniso,
            f"Anisotropic Orthotropic ($k_\\parallel/k_\\perp = 10$, $\\theta = {THETA_DEG:.0f}^\\circ$)\n"
            r"Oblique Fiber Channeling ($\angle(-\nabla T, \mathbf{q})$ up to $54.9^\circ$)",
        ),
    ]

    cf = None
    for idx, (ax, T_g, q_g, title) in enumerate(panels):
        cf = ax.contourf(X, Y, T_g, levels=levels, cmap="inferno")
        cs = ax.contour(X, Y, T_g, levels=iso_levels, colors="white", linewidths=0.85, alpha=0.82)
        ax.clabel(cs, iso_levels[::2], fmt="%.0f°", fontsize=8.0, inline=True)

        # Heat flux streamlines
        speed = np.hypot(q_g[:, :, 0], q_g[:, :, 1])
        lw = 0.9 + 1.6 * (speed / max(speed.max(), 1e-12))
        ax.streamplot(
            X,
            Y,
            q_g[:, :, 0],
            q_g[:, :, 1],
            color="#38bdf8",
            linewidth=lw,
            density=1.15,
            arrowsize=1.15,
            zorder=4,
        )

        # Fiber axis indicator in anisotropic panel (placed over dark lower-right region for contrast)
        if idx == 1:
            th = math.radians(THETA_DEG)
            bx, by = 0.72, 0.14
            ax.annotate(
                "",
                xy=(bx + 0.19 * math.cos(th), by + 0.19 * math.sin(th)),
                xytext=(bx, by),
                arrowprops=dict(arrowstyle="-|>", color="#fde047", lw=2.8, mutation_scale=15),
                zorder=6,
            )
            ax.text(
                bx + 0.08,
                by - 0.075,
                r"Fiber $\mathbf{e}_\parallel$ ($35^\circ$)",
                color="#fef08a",
                fontsize=9.2,
                fontweight="bold",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", alpha=0.78, ec="#fde047", lw=0.8),
                zorder=6,
            )

        ax.set_title(title, pad=8)
        ax.set_xlabel(r"$x\;\mathrm{[m]}$")
        ax.set_ylabel(r"$y\;\mathrm{[m]}$")
        ax.set_aspect("equal")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)

    cbar = fig.colorbar(cf, ax=axes, fraction=0.028, pad=0.02)
    cbar.set_label(r"Temperature $T\;[^\circ\mathrm{C}]$")
    fig.suptitle(
        "Part A: Temperature Field & Fourier Heat Flux Streamlines (Isotropic vs. Anisotropic)",
        y=1.03,
    )
    fig.savefig(FIG_DIR / "temperature_and_flux_streamlines.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_flux_components_and_misalignment(
    X: np.ndarray,
    Y: np.ndarray,
    grad_T_aniso: np.ndarray,
    q_aniso: np.ndarray,
    q_mag_aniso: np.ndarray,
    psi_deg: np.ndarray,
    psi_max_theory: float,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.6), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.16, h_pad=0.10, wspace=0.06, hspace=0.06)

    # Use 98th-percentile color limits with extend="both"/"max" so corner flux
    # singularities at oblique Dirichlet/Neumann corners do not compress interior detail.
    # 1) q_x
    ax = axes[0, 0]
    lim_qx = float(np.percentile(np.abs(q_aniso[:, :, 0]), 98.5))
    levels_qx = np.linspace(-lim_qx, lim_qx, 25)
    cf0 = ax.contourf(
        X, Y, q_aniso[:, :, 0], levels=levels_qx, cmap="RdBu_r", extend="both"
    )
    ax.contour(X, Y, q_aniso[:, :, 0], levels=[0.0], colors="black", linewidths=1.0, linestyles="--")
    cb0 = fig.colorbar(cf0, ax=ax, fraction=0.046, pad=0.03)
    cb0.set_label(r"$q_x\;\mathrm{[W/m^2]}$")
    ax.set_title(r"Horizontal Heat Flux Component $q_x$")
    ax.set_xlabel(r"$x\;\mathrm{[m]}$")
    ax.set_ylabel(r"$y\;\mathrm{[m]}$")
    ax.set_aspect("equal")

    # 2) q_y
    ax = axes[0, 1]
    lim_qy = float(np.percentile(np.abs(q_aniso[:, :, 1]), 98.5))
    levels_qy = np.linspace(-lim_qy, lim_qy, 25)
    cf1 = ax.contourf(
        X, Y, q_aniso[:, :, 1], levels=levels_qy, cmap="RdBu_r", extend="both"
    )
    ax.contour(X, Y, q_aniso[:, :, 1], levels=[0.0], colors="black", linewidths=1.0, linestyles="--")
    cb1 = fig.colorbar(cf1, ax=ax, fraction=0.046, pad=0.03)
    cb1.set_label(r"$q_y\;\mathrm{[W/m^2]}$")
    ax.set_title(r"Vertical Heat Flux Component $q_y$")
    ax.set_xlabel(r"$x\;\mathrm{[m]}$")
    ax.set_ylabel(r"$y\;\mathrm{[m]}$")
    ax.set_aspect("equal")

    # 3) ||q||
    ax = axes[1, 0]
    hi_qmag = float(np.percentile(q_mag_aniso, 98.5))
    levels_qmag = np.linspace(0.0, hi_qmag, 25)
    cf2 = ax.contourf(X, Y, q_mag_aniso, levels=levels_qmag, cmap="viridis", extend="max")
    cb2 = fig.colorbar(cf2, ax=ax, fraction=0.046, pad=0.03)
    cb2.set_label(r"$\|\mathbf{q}\|_2\;\mathrm{[W/m^2]}$")
    ax.set_title(r"Fourier Heat Flux Magnitude $\|\mathbf{q}\|_2$")
    ax.set_xlabel(r"$x\;\mathrm{[m]}$")
    ax.set_ylabel(r"$y\;\mathrm{[m]}$")
    ax.set_aspect("equal")

    # 4) Misalignment angle psi = angle(-grad T, q) with unit vectors overlaid
    ax = axes[1, 1]
    cf3 = ax.contourf(
        X, Y, psi_deg, levels=np.linspace(0.0, math.ceil(psi_max_theory), 25), cmap="plasma"
    )
    cb3 = fig.colorbar(cf3, ax=ax, fraction=0.046, pad=0.03)
    cb3.set_label(r"Misalignment $\psi = \angle(-\nabla T, \mathbf{q})\;[^\circ]$")

    # Overlay coarse normalized arrows for -grad(T) (white) and q (cyan)
    step = 6
    Xs, Ys = np.meshgrid(X[3::step], Y[3::step])
    ng_x = -grad_T_aniso[3::step, 3::step, 0]
    ng_y = -grad_T_aniso[3::step, 3::step, 1]
    ng_n = np.maximum(np.hypot(ng_x, ng_y), 1e-12)
    qx_s = q_aniso[3::step, 3::step, 0]
    qy_s = q_aniso[3::step, 3::step, 1]
    qn_s = np.maximum(np.hypot(qx_s, qy_s), 1e-12)

    ax.quiver(
        Xs, Ys, ng_x / ng_n, ng_y / ng_n, color="white", scale=14.5, width=0.0055, label=r"$-\nabla T / \|\nabla T\|$", zorder=4
    )
    ax.quiver(
        Xs, Ys, qx_s / qn_s, qy_s / qn_s, color="#22d3ee", scale=14.5, width=0.0055, label=r"$\mathbf{q} / \|\mathbf{q}\|$", zorder=5
    )
    ax.legend(loc="lower right", frameon=True, facecolor="#111827", edgecolor="none", labelcolor="white", fontsize=8.8)
    ax.set_title(
        f"Non-Collinearity Angle $\\psi$ (Bound $\\psi_{{\\max}} = {psi_max_theory:.1f}^\\circ$)"
    )
    ax.set_xlabel(r"$x\;\mathrm{[m]}$")
    ax.set_ylabel(r"$y\;\mathrm{[m]}$")
    ax.set_aspect("equal")

    fig.suptitle(
        r"Part A: Anisotropic Derived Heat Flux Components & $-\nabla T$ vs. $\mathbf{q}$ Misalignment",
        y=1.03,
    )
    fig.savefig(FIG_DIR / "flux_components_and_misalignment.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_nonlinear_comparison(
    X: np.ndarray,
    Y: np.ndarray,
    T_nl: np.ndarray,
    q_nl: np.ndarray,
    T_lin_k0: np.ndarray,
    q_lin_k0: np.ndarray,
    T_lin_kmid: np.ndarray,
    q_lin_kmid: np.ndarray,
    nl_iters: int,
    nl_res: float,
    kirchhoff_l2: float,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.8), constrained_layout=True)

    # (a) Nonlinear T(x, y) with streamlines
    ax = axes[0, 0]
    cf0 = ax.contourf(X, Y, T_nl, levels=25, cmap="inferno")
    cs0 = ax.contour(X, Y, T_nl, levels=np.arange(10.0, T_nl.max(), 15.0), colors="white", linewidths=0.8, alpha=0.8)
    ax.clabel(cs0, fmt="%.0f°", fontsize=8.0, inline=True)
    ax.streamplot(X, Y, q_nl[:, :, 0], q_nl[:, :, 1], color="#38bdf8", linewidth=1.0, density=1.0, arrowsize=1.0)
    cb0 = fig.colorbar(cf0, ax=ax, fraction=0.046, pad=0.03)
    cb0.set_label(r"$T_{\mathrm{NL}}\;[^\circ\mathrm{C}]$")
    ax.set_title(r"Nonlinear $k(T) = 2(1 + 0.02\,T)$: Temperature & Flux")
    ax.set_xlabel(r"$x\;\mathrm{[m]}$")
    ax.set_ylabel(r"$y\;\mathrm{[m]}$")
    ax.set_aspect("equal")

    # (b) Difference T_NL - T_lin(k_mid) (strictly >= 0 due to convex Kirchhoff bowing)
    ax = axes[0, 1]
    dT = T_nl - T_lin_kmid
    cf1 = ax.contourf(X, Y, dT, levels=np.linspace(0.0, float(dT.max()), 25), cmap="YlOrRd")
    cs1 = ax.contour(X, Y, dT, levels=np.arange(2.0, float(dT.max()), 2.0), colors="#7c2d12", linewidths=0.75, alpha=0.8)
    ax.clabel(cs1, fmt="+%.0f°", fontsize=8.0, inline=True)
    cb1 = fig.colorbar(cf1, ax=ax, fraction=0.046, pad=0.03)
    cb1.set_label(r"$T_{\mathrm{NL}} - T_{\mathrm{lin}}(k_{\mathrm{mid}})\;[^\circ\mathrm{C}]$")
    ax.set_title(r"Nonlinear Temperature Bow: $T_{\mathrm{NL}} - T_{\mathrm{lin}}(k_{\mathrm{mid}} = 4)$")
    ax.set_xlabel(r"$x\;\mathrm{[m]}$")
    ax.set_ylabel(r"$y\;\mathrm{[m]}$")
    ax.set_aspect("equal")

    # Midline index y = 0.5
    mid_j = len(Y) // 2

    # (c) Centerline temperature comparison
    ax = axes[1, 0]
    ax.plot(X, T_nl[mid_j, :], color="#dc2626", lw=2.5, label=r"Nonlinear $k(T) = 2(1 + 0.02\,T)$")
    ax.plot(X, T_lin_kmid[mid_j, :], color="#2563eb", lw=2.0, ls="--", label=r"Linear $k_{\mathrm{mid}} = 4.0$ W/(m·K)")
    ax.plot(X, T_lin_k0[mid_j, :], color="#059669", lw=2.0, ls=":", label=r"Linear $k_0 = 2.0$ W/(m·K)")
    ax.set_xlabel(r"$x\;\mathrm{[m]}$")
    ax.set_ylabel(r"Centerline Temperature $T(x, 0.5)\;[^\circ\mathrm{C}]$")
    ax.set_title(r"Centerline ($y = 0.5$) Temperature Profile")
    ax.grid(True, alpha=0.35, ls="--")
    ax.legend(loc="lower left", frameon=True)
    ax.set_xlim(0.0, 1.0)

    # (d) Centerline horizontal flux q_x comparison
    ax = axes[1, 1]
    ax.plot(X, q_nl[mid_j, :, 0], color="#dc2626", lw=2.6, label=r"Nonlinear $k(T)$")
    ax.plot(X, q_lin_kmid[mid_j, :, 0], color="#2563eb", lw=2.0, ls="--", label=r"Linear $k_{\mathrm{mid}} = 4.0$ (Kirchhoff equiv.)")
    ax.plot(X, q_lin_k0[mid_j, :, 0], color="#059669", lw=2.0, ls=":", label=r"Linear $k_0 = 2.0$")
    ax.set_xlabel(r"$x\;\mathrm{[m]}$")
    ax.set_ylabel(r"Centerline Horizontal Flux $q_x(x, 0.5)\;\mathrm{[W/m^2]}$")
    ax.set_title(r"Centerline ($y = 0.5$) Heat Flux $q_x$ (Kirchhoff Flux Invariance)")
    ax.grid(True, alpha=0.35, ls="--")
    ax.legend(loc="upper left", frameon=True, fontsize=8.8)
    ax.set_xlim(0.0, 1.0)

    ax.text(
        0.97,
        0.06,
        f"Newton-Raphson: {nl_iters} iters\n"
        f"Residual: {nl_res:.2e}\n"
        f"Kirchhoff 1D $L^2$ err: {kirchhoff_l2:.2e}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#64748b", lw=0.9),
    )

    fig.suptitle(
        "Part B: Nonlinear Temperature-Dependent Diffusion $k(T) = k_0(1 + \\beta T)$ vs. Constant-$k$ Linear Models",
        y=1.03,
    )
    fig.savefig(FIG_DIR / "nonlinear_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------
def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    print("=" * 72)
    print("Example 05: 2D Anisotropic & Temperature-Dependent Heat Diffusion")
    print(f"JAX backend: {jax.default_backend()} | devices: {jax.devices()}")
    print("=" * 72)

    mesh = fx.unit_square_quad(nx=NX, ny=NY, degree=2)
    space = fx.FunctionSpace(mesh, n_components=1)
    nx_nodes, ny_nodes = 2 * NX + 1, 2 * NY + 1
    print(f"Mesh: {NX}x{NY} Q2 quads | elements={space.n_elements} | nodes/DOFs={space.n_dofs}")

    # Shared boundary conditions
    left_nodes = mesh.locate_vertices(lambda x: np.isclose(x[:, 0], 0.0))
    right_nodes = mesh.locate_vertices(lambda x: np.isclose(x[:, 0], 1.0))
    dirichlet_bcs = [
        fx.DirichletBC.on_nodes(left_nodes, T_LEFT),
        fx.DirichletBC.on_nodes(right_nodes, T_RIGHT),
    ]
    neumann_bcs = [
        fx.NeumannBC.on_boundary(
            mesh,
            predicate=lambda x: np.isclose(x[:, 1], 1.0),
            value=top_neumann_flux,
        )
    ]

    # -----------------------------------------------------------------------
    # Part A: Linear Anisotropic vs. Isotropic Reference
    # -----------------------------------------------------------------------
    K_aniso = rotated_conductivity_tensor(K_PAR, K_PERP, THETA_DEG)
    psi_max_theory = math.degrees(math.asin((K_PAR - K_PERP) / (K_PAR + K_PERP)))
    print("\n--- Part A: Anisotropic Linear Heat Diffusion ---")
    print(f"K(theta={THETA_DEG} deg) =\n{K_aniso}")
    print(f"Theoretical max misalignment angle psi_max = {psi_max_theory:.3f} deg")

    phys_aniso = fx.HeatDiffusion(conductivity=K_aniso, dim=2)
    prob_aniso = fx.Problem(
        space,
        phys_aniso,
        dirichlet_bcs=dirichlet_bcs,
        neumann_bcs=neumann_bcs,
        body_force=volumetric_source,
    )
    sol_aniso = prob_aniso.solve(fx.SolverConfig(rtol=1e-12, atol=1e-14))

    phys_iso = fx.HeatDiffusion(conductivity=K_ISO, dim=2)
    prob_iso = fx.Problem(
        space,
        phys_iso,
        dirichlet_bcs=dirichlet_bcs,
        neumann_bcs=neumann_bcs,
        body_force=volumetric_source,
    )
    sol_iso = prob_iso.solve(fx.SolverConfig(rtol=1e-12, atol=1e-14))

    # Derived fields via femx Solution.compute_derived
    grad_aniso_fo = sol_aniso.compute_derived("temperature_gradient")
    q_aniso_fo = sol_aniso.compute_derived("heat_flux")
    qmag_aniso_fo = sol_aniso.compute_derived("heat_flux_magnitude")

    q_iso_fo = sol_iso.compute_derived("heat_flux")

    # Quadrature-point misalignment statistics
    psi_q_aniso = compute_misalignment_deg(
        np.asarray(grad_aniso_fo.quadrature_values),
        np.asarray(q_aniso_fo.quadrature_values),
    )
    JxW_np = np.asarray(space.geometry.JxW)
    psi_mean_aniso = float(np.sum(psi_q_aniso * JxW_np) / np.sum(JxW_np))
    psi_max_aniso = float(np.max(psi_q_aniso))

    grad_iso_fo = sol_iso.compute_derived("temperature_gradient")
    psi_q_iso = compute_misalignment_deg(
        np.asarray(grad_iso_fo.quadrature_values),
        np.asarray(q_iso_fo.quadrature_values),
    )
    psi_max_iso = float(np.max(psi_q_iso))

    # Project derived fields to nodes using consistent L2 projection for crisp Q2 plots
    X, Y, T_aniso_g = nodal_to_grid(mesh, np.asarray(sol_aniso.u[:, 0]), nx_nodes, ny_nodes)
    _, _, T_iso_g = nodal_to_grid(mesh, np.asarray(sol_iso.u[:, 0]), nx_nodes, ny_nodes)
    _, _, grad_aniso_g = nodal_to_grid(
        mesh, np.asarray(grad_aniso_fo.nodal_values(method="consistent_l2")), nx_nodes, ny_nodes
    )
    _, _, q_aniso_g = nodal_to_grid(
        mesh, np.asarray(q_aniso_fo.nodal_values(method="consistent_l2")), nx_nodes, ny_nodes
    )
    _, _, qmag_aniso_g = nodal_to_grid(
        mesh, np.asarray(qmag_aniso_fo.nodal_values(method="consistent_l2")), nx_nodes, ny_nodes
    )
    _, _, q_iso_g = nodal_to_grid(
        mesh, np.asarray(q_iso_fo.nodal_values(method="consistent_l2")), nx_nodes, ny_nodes
    )
    psi_nodal_g = compute_misalignment_deg(grad_aniso_g, q_aniso_g)

    bal_aniso = check_energy_conservation(
        prob_aniso, sol_aniso, left_nodes, right_nodes, X, Y, q_aniso_g[:, :, 0]
    )
    print(f"Anisotropic T range      : [{T_aniso_g.min():.2f}, {T_aniso_g.max():.2f}] deg C")
    print(f"Isotropic   T range      : [{T_iso_g.min():.2f}, {T_iso_g.max():.2f}] deg C")
    print(f"Anisotropic max ||q||    : {float(np.max(qmag_aniso_fo.quadrature_values)):.2f} W/m^2")
    print(f"Anisotropic psi mean/max : {psi_mean_aniso:.2f} deg / {psi_max_aniso:.2f} deg (bound {psi_max_theory:.2f} deg)")
    print(f"Isotropic   psi max      : {psi_max_iso:.3e} deg")
    print(
        f"Part A energy balance    : Q_in={bal_aniso['Q_input_total']:.4f} W/m "
        f"(vol={bal_aniso['Q_vol']:.4f}, top={bal_aniso['Q_top']:.4f}) | "
        f"Q_out(weak)={bal_aniso['Q_net_out_weak']:.4f} W/m (rel err={bal_aniso['rel_err_weak']:.2e}) | "
        f"Q_out(direct)={bal_aniso['Q_net_out_direct']:.4f} W/m (rel err={bal_aniso['rel_err_direct']:.2e})"
    )

    # -----------------------------------------------------------------------
    # Part B: Nonlinear Temperature-Dependent k(T) = k0 * (1 + beta * T)
    # -----------------------------------------------------------------------
    print("\n--- Part B: Nonlinear Temperature-Dependent Heat Diffusion k(T) ---")
    nl_params = {"k0": K0_NL, "beta": BETA_NL}
    phys_nl = fx.HeatDiffusion(conductivity=nonlinear_conductivity, dim=2, params=nl_params)
    prob_nl = fx.Problem(
        space,
        phys_nl,
        dirichlet_bcs=dirichlet_bcs,
        neumann_bcs=neumann_bcs,
        body_force=volumetric_source,
    )
    nl_cfg = fx.SolverConfig(
        rtol=1e-12,
        atol=1e-14,
        nonlinear_rtol=1e-11,
        nonlinear_atol=1e-12,
        nonlinear_max_iter=20,
    )
    # Initialize Newton with linear temperature ramp between T_LEFT and T_RIGHT
    u0_ramp = space.interpolate(lambda x: T_LEFT * (1.0 - x[:, 0]) + T_RIGHT * x[:, 0])
    sol_nl = prob_nl.solve(nl_cfg, u0=u0_ramp)
    nl_info = sol_nl.solver_info

    # Linear comparison models at k0 = 2.0 and k_mid = 4.0
    prob_lin_k0 = fx.Problem(
        space,
        fx.HeatDiffusion(conductivity=K0_NL, dim=2),
        dirichlet_bcs=dirichlet_bcs,
        neumann_bcs=neumann_bcs,
        body_force=volumetric_source,
    )
    sol_lin_k0 = prob_lin_k0.solve(fx.SolverConfig(rtol=1e-12, atol=1e-14))

    prob_lin_kmid = fx.Problem(
        space,
        fx.HeatDiffusion(conductivity=K_MID_LIN, dim=2),
        dirichlet_bcs=dirichlet_bcs,
        neumann_bcs=neumann_bcs,
        body_force=volumetric_source,
    )
    sol_lin_kmid = prob_lin_kmid.solve(fx.SolverConfig(rtol=1e-12, atol=1e-14))

    _, _, T_nl_g = nodal_to_grid(mesh, np.asarray(sol_nl.u[:, 0]), nx_nodes, ny_nodes)
    _, _, T_lin_k0_g = nodal_to_grid(mesh, np.asarray(sol_lin_k0.u[:, 0]), nx_nodes, ny_nodes)
    _, _, T_lin_kmid_g = nodal_to_grid(mesh, np.asarray(sol_lin_kmid.u[:, 0]), nx_nodes, ny_nodes)

    q_nl_fo = sol_nl.compute_derived("heat_flux")
    q_lin_kmid_fo = sol_lin_kmid.compute_derived("heat_flux")
    _, _, q_nl_g = nodal_to_grid(
        mesh,
        np.asarray(q_nl_fo.nodal_values(method="lumped_l2")),
        nx_nodes,
        ny_nodes,
    )
    _, _, q_lin_k0_g = nodal_to_grid(
        mesh,
        np.asarray(sol_lin_k0.compute_derived("heat_flux").nodal_values(method="lumped_l2")),
        nx_nodes,
        ny_nodes,
    )
    _, _, q_lin_kmid_g = nodal_to_grid(
        mesh,
        np.asarray(q_lin_kmid_fo.nodal_values(method="lumped_l2")),
        nx_nodes,
        ny_nodes,
    )
    # 2D Kirchhoff flux invariance check: ||q_NL - q_lin(k_mid)||_L2 / ||q_NL||_L2
    q_diff_sq = jnp.sum((q_nl_fo.quadrature_values - q_lin_kmid_fo.quadrature_values) ** 2, axis=-1)
    q_nl_sq = jnp.sum(q_nl_fo.quadrature_values**2, axis=-1)
    kirch_flux_rel_diff = float(
        jnp.sqrt(jnp.sum(q_diff_sq * space.geometry.JxW) / jnp.sum(q_nl_sq * space.geometry.JxW))
    )

    bal_nl = check_energy_conservation(
        prob_nl, sol_nl, left_nodes, right_nodes, X, Y, q_nl_g[:, :, 0]
    )

    # Analytical Kirchhoff-transform verification (zero-source, insulated top/bottom)
    prob_kirch = fx.Problem(space, phys_nl, dirichlet_bcs=dirichlet_bcs)
    sol_kirch = prob_kirch.solve(nl_cfg, u0=u0_ramp)
    kirch_l2_err = sol_kirch.l2_error(lambda x: kirchhoff_exact_T(x, K0_NL, BETA_NL))
    kirch_q = sol_kirch.compute_derived("heat_flux")
    kirch_q_exact = K0_NL * (T_LEFT + 0.5 * BETA_NL * T_LEFT**2)
    kirch_q_err = float(
        jnp.max(jnp.abs(kirch_q.quadrature_values[..., 0] - kirch_q_exact))
    )

    mid_j = ny_nodes // 2
    mid_i = nx_nodes // 2
    print(f"Newton converged         : {nl_info.converged} in {nl_info.iterations} iterations (res={sol_nl.residual_norm:.2e})")
    print(f"Nonlinear T range        : [{T_nl_g.min():.2f}, {T_nl_g.max():.2f}] deg C | center T(0.5,0.5)={T_nl_g[mid_j, mid_i]:.2f} deg C")
    print(f"Linear k_mid=4.0 T range : [{T_lin_kmid_g.min():.2f}, {T_lin_kmid_g.max():.2f}] deg C | center T(0.5,0.5)={T_lin_kmid_g[mid_j, mid_i]:.2f} deg C")
    print(f"Linear k0=2.0    T range : [{T_lin_k0_g.min():.2f}, {T_lin_k0_g.max():.2f}] deg C | center T(0.5,0.5)={T_lin_k0_g[mid_j, mid_i]:.2f} deg C")
    print(
        f"Part B energy balance    : Q_in={bal_nl['Q_input_total']:.4f} W/m | "
        f"Q_out(weak)={bal_nl['Q_net_out_weak']:.4f} W/m (rel err={bal_nl['rel_err_weak']:.2e}) | "
        f"Q_out(direct)={bal_nl['Q_net_out_direct']:.4f} W/m (rel err={bal_nl['rel_err_direct']:.2e})"
    )
    print(
        f"Kirchhoff exact check    : 1D L2(T) error = {kirch_l2_err:.3e} deg C | "
        f"2D flux rel diff ||q_NL - q_mid||/||q_NL|| = {kirch_flux_rel_diff:.3e}"
    )

    # Sanity assertions
    assert psi_max_aniso <= psi_max_theory + 1e-6, "Misalignment exceeded theoretical SPD bound!"
    assert psi_max_iso < 1e-10, "Isotropic misalignment should be ~0!"
    assert bal_aniso["rel_err_weak"] < 1e-10, "Part A weak energy conservation failed!"
    assert bal_nl["rel_err_weak"] < 1e-10, "Part B weak energy conservation failed!"
    assert kirch_l2_err < 1e-3, "Kirchhoff analytical verification failed!"
    assert nl_info.converged, "Nonlinear Newton solver did not converge!"

    # -----------------------------------------------------------------------
    # Generate figures
    # -----------------------------------------------------------------------
    plot_problem_schematic(K_aniso)
    plot_temperature_and_streamlines(X, Y, T_iso_g, q_iso_g, T_aniso_g, q_aniso_g)
    plot_flux_components_and_misalignment(
        X, Y, grad_aniso_g, q_aniso_g, qmag_aniso_g, psi_nodal_g, psi_max_theory
    )
    plot_nonlinear_comparison(
        X,
        Y,
        T_nl_g,
        q_nl_g,
        T_lin_k0_g,
        q_lin_k0_g,
        T_lin_kmid_g,
        q_lin_kmid_g,
        int(nl_info.iterations),
        sol_nl.residual_norm,
        kirch_l2_err,
    )
    print(f"\nSaved 4 figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
