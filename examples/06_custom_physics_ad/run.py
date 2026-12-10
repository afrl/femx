"""Example 06: Custom PhysicsModel (Screened Poisson / Reaction-Diffusion) + End-to-End AD.

Demonstrates:
  - Subclassing `femx.PhysicsModel` to implement a spatially heterogeneous
    screened-Poisson / reaction-diffusion PDE:
        -div(kappa(x) grad(u)) + alpha(x) u = f(x)  in Omega = [0, 1]^2
    with custom `DerivedQuantitySpec` outputs:
      - "diffusive_flux"  : q = -kappa * grad(u)
      - "reaction_rate"   : r = alpha * u
      - "flux_magnitude"  : ||q||_2
  - Solving with spatially varying per-element diffusivity kappa_e (initial
    oblique high-diffusivity channel) and spatially varying reaction sink alpha(x).
  - Computing exact reverse-mode AD sensitivities dJ/dkappa_e for all E elements
    simultaneously via `Problem.differentiable_solve()` + `jax.grad`.
  - Verifying AD sensitivities against central finite differences on 16 sampled
    elements (relative error < 1e-7).
  - Running 15 iterations of projected gradient descent on kappa_e in [0.25, 6.0]
    to match a target concentration/temperature in an observation region Omega_obs.

Run:
    JAX_PLATFORMS=cpu MPLBACKEND=Agg python examples/06_custom_physics_ad/run.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

import femx as fx

# ---------------------------------------------------------------------------
# Problem configuration
# ---------------------------------------------------------------------------
NX, NY = 28, 28  # 784 Q1 quad elements, 29 x 29 = 841 nodes
U_LEFT = 1.0
U_RIGHT = 0.0

# Observation region Omega_obs = [X_OBS_LO, X_OBS_HI] x [Y_OBS_LO, Y_OBS_HI]
X_OBS_LO, X_OBS_HI = 0.55, 0.85
Y_OBS_LO, Y_OBS_HI = 0.58, 0.88
U_TARGET = 0.65

# Diffusivity bounds for PDE-constrained optimization
KAPPA_MIN = 0.25
KAPPA_MAX = 6.0
N_OPT_STEPS = 15

# Source & reaction centers
SRC_X, SRC_Y, SRC_SIGMA, SRC_AMP = 0.24, 0.72, 0.12, 8.0
SINK_X, SINK_Y, SINK_SIGMA, SINK_BG, SINK_AMP = 0.68, 0.28, 0.14, 2.0, 14.0

FIG_DIR = Path(__file__).resolve().parent / "figures"


# ---------------------------------------------------------------------------
# Custom PhysicsModel: Spatially Heterogeneous Screened Poisson
# ---------------------------------------------------------------------------
class ScreenedPoisson(fx.PhysicsModel):
    """Spatially heterogeneous reaction-diffusion / screened-Poisson PDE:

        -div(kappa(x) * grad(u)) + alpha(x) * u = f(x)

    where ``params`` is the per-element diffusivity array ``kappa_e`` of shape
    ``(E,)`` (or a scalar) and ``alpha_fn(x_q)`` evaluates the reaction rate
    coefficient at quadrature points.
    """

    n_components: int = 1
    is_linear: bool = True
    is_symmetric: bool = True

    def __init__(
        self,
        alpha_fn: Callable[[jax.Array], jax.Array],
        default_kappa: jax.Array | np.ndarray | float = 1.0,
        dim: int = 2,
    ) -> None:
        self.dim = dim
        self.n_components = 1
        self._alpha_fn = alpha_fn
        self._default_kappa = jnp.asarray(default_kappa, dtype=jnp.float64)

    def default_params(self) -> jax.Array:
        return self._default_kappa

    def param_element_axes(self, params: Any, n_elements: int, n_quad: int) -> Any:
        if isinstance(params, (jax.Array, np.ndarray)) and params.ndim >= 1 and params.shape[0] == n_elements:
            return 0
        return None

    def _expand_kappa(self, params: Any, n_elem: int, n_quad: int) -> jax.Array:
        k = self._default_kappa if params is None else jnp.asarray(params, dtype=jnp.float64)
        if k.ndim == 0:
            return jnp.full((n_elem, n_quad), k, dtype=jnp.float64)
        if k.ndim == 1:
            return jnp.broadcast_to(k[:, None], (n_elem, n_quad))
        if k.ndim == 2:
            return k
        raise ValueError(f"Unsupported kappa shape {k.shape}; expected (), (E,), or (E, Q).")

    def _eval_alpha(self, x_q: jax.Array) -> jax.Array:
        return jnp.asarray(self._alpha_fn(x_q), dtype=jnp.float64)

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[jax.Array, jax.Array]:
        n_elem, n_quad = x_q.shape[0], x_q.shape[1]
        kappa_eq = self._expand_kappa(params, n_elem, n_quad)  # (E, Q)
        alpha_eq = self._eval_alpha(x_q)  # (E, Q)
        value_flux = alpha_eq[:, :, None] * u_q  # (E, Q, 1)
        grad_flux = kappa_eq[:, :, None, None] * grad_u_q  # (E, Q, 1, D)
        return value_flux, grad_flux

    def material_tangent(self, x_q: jax.Array, params: Any) -> jax.Array:
        n_elem, n_quad = x_q.shape[0], x_q.shape[1]
        kappa_eq = self._expand_kappa(params, n_elem, n_quad)  # (E, Q)
        eye = jnp.eye(self.dim, dtype=jnp.float64)
        # Shape (E, Q, U=1, D, U=1, D)
        return kappa_eq[:, :, None, None, None, None] * eye[None, None, None, :, None, :]

    def reaction_tangent(self, x_q: jax.Array, params: Any) -> jax.Array:
        alpha_eq = self._eval_alpha(x_q)  # (E, Q)
        # Shape (E, Q, U=1, U=1)
        return alpha_eq[:, :, None, None]

    def _eval_diffusive_flux(
        self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any
    ) -> jax.Array:
        n_elem, n_quad = x_q.shape[0], x_q.shape[1]
        kappa_eq = self._expand_kappa(params, n_elem, n_quad)
        return -kappa_eq[:, :, None] * grad_u_q[..., 0, :]  # (E, Q, D)

    def _eval_reaction_rate(
        self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any
    ) -> jax.Array:
        alpha_eq = self._eval_alpha(x_q)
        return alpha_eq * u_q[..., 0]  # (E, Q)

    def _eval_flux_magnitude(
        self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any
    ) -> jax.Array:
        q = self._eval_diffusive_flux(u_q, grad_u_q, x_q, params)
        return jnp.linalg.norm(q, axis=-1)  # (E, Q)

    def derived_quantities(self) -> dict[str, fx.DerivedQuantitySpec]:
        return {
            "diffusive_flux": fx.DerivedQuantitySpec(
                name="diffusive_flux",
                evaluator=self._eval_diffusive_flux,
                description="Diffusive flux vector q = -kappa * grad(u).",
            ),
            "reaction_rate": fx.DerivedQuantitySpec(
                name="reaction_rate",
                evaluator=self._eval_reaction_rate,
                description="Local volumetric reaction rate r = alpha(x) * u.",
            ),
            "flux_magnitude": fx.DerivedQuantitySpec(
                name="flux_magnitude",
                evaluator=self._eval_flux_magnitude,
                description="Euclidean magnitude ||q||_2 of the diffusive flux.",
            ),
        }


# ---------------------------------------------------------------------------
# Spatial fields: alpha(x), f(x), initial kappa_e
# ---------------------------------------------------------------------------
def alpha_field(x: jax.Array) -> jax.Array:
    """Spatially varying reaction rate alpha(x, y) (accepts (..., 2))."""
    r2 = (x[..., 0] - SINK_X) ** 2 + (x[..., 1] - SINK_Y) ** 2
    return SINK_BG + SINK_AMP * jnp.exp(-r2 / (2.0 * SINK_SIGMA**2))


def source_field(x: jax.Array | np.ndarray) -> jax.Array:
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    r2 = (x_arr[:, 0] - SRC_X) ** 2 + (x_arr[:, 1] - SRC_Y) ** 2
    return SRC_AMP * jnp.exp(-r2 / (2.0 * SRC_SIGMA**2))


def build_initial_kappa(cell_centers: np.ndarray) -> np.ndarray:
    """Initial heterogeneous diffusivity: background 1.0 + oblique high-kappa channel (5.0)."""
    p0 = np.array([0.14, 0.62])
    p1 = np.array([0.74, 0.24])
    seg = p1 - p0
    seg_len2 = float(np.dot(seg, seg))
    rel = cell_centers - p0[None, :]
    t = np.clip((rel @ seg) / seg_len2, 0.0, 1.0)
    proj = p0[None, :] + t[:, None] * seg[None, :]
    dist = np.linalg.norm(cell_centers - proj, axis=1)
    # Smoothly tapered high-diffusivity channel (kappa ~ 5.0 inside, 1.0 outside)
    width = 0.075
    smooth_mask = 0.5 * (1.0 - np.tanh((dist - width) / 0.025))
    return 1.0 + 4.0 * smooth_mask


# ---------------------------------------------------------------------------
# Plotting helpers & figures
# ---------------------------------------------------------------------------
def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.8,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "legend.fontsize": 9.0,
            "figure.titlesize": 13.5,
            "figure.titleweight": "bold",
            "savefig.dpi": 200,
        }
    )


def add_obs_box(
    ax: plt.Axes,
    edgecolor: str = "#16a34a",
    label: bool = True,
    label_color: str | None = None,
    label_bg: str = "white",
) -> None:
    rect = patches.Rectangle(
        (X_OBS_LO, Y_OBS_LO),
        X_OBS_HI - X_OBS_LO,
        Y_OBS_HI - Y_OBS_LO,
        linewidth=2.2,
        edgecolor=edgecolor,
        facecolor="none",
        linestyle="--",
        zorder=7,
    )
    ax.add_patch(rect)
    if label:
        ax.text(
            0.5 * (X_OBS_LO + X_OBS_HI),
            Y_OBS_HI + 0.022,
            r"$\Omega_{\mathrm{obs}}$",
            color=edgecolor if label_color is None else label_color,
            fontsize=9.5,
            fontweight="bold",
            ha="center",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", fc=label_bg, alpha=0.85, ec="none"),
            zorder=8,
        )


def plot_problem_schematic(kappa_init_grid: np.ndarray, X_cell: np.ndarray, Y_cell: np.ndarray) -> None:
    fig, (ax, ax_pipe) = plt.subplots(
        1, 2, figsize=(13.6, 5.8), gridspec_kw={"width_ratios": [1.22, 1.0]}, constrained_layout=True
    )

    # Left panel: Domain, initial kappa_e, source, sink, Omega_obs, BCs
    im = ax.imshow(
        kappa_init_grid,
        origin="lower",
        extent=[0.0, 1.0, 0.0, 1.0],
        cmap="Blues",
        vmin=0.5,
        vmax=5.5,
        alpha=0.85,
        zorder=1,
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cb.set_label(r"Initial Diffusivity $\kappa_e^{(0)}$")

    # Source & sink contours
    gx = np.linspace(0.0, 1.0, 120)
    gy = np.linspace(0.0, 1.0, 120)
    GX, GY = np.meshgrid(gx, gy)
    src_g = SRC_AMP * np.exp(-((GX - SRC_X) ** 2 + (GY - SRC_Y) ** 2) / (2.0 * SRC_SIGMA**2))
    sink_g = SINK_AMP * np.exp(-((GX - SINK_X) ** 2 + (GY - SINK_Y) ** 2) / (2.0 * SINK_SIGMA**2))

    ax.contour(GX, GY, src_g, levels=[2.0, 4.5, 7.0], colors="#dc2626", linewidths=1.4, zorder=4)
    ax.plot(SRC_X, SRC_Y, "o", color="#dc2626", ms=5, zorder=5)
    ax.text(
        SRC_X,
        SRC_Y + 0.14,
        r"Source $f(\mathbf{x})$",
        color="#991b1b",
        fontsize=9.2,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="#fef2f2", ec="#dc2626", lw=0.9),
        zorder=6,
    )

    ax.contour(GX, GY, sink_g, levels=[3.5, 8.0, 12.0], colors="#7c3aed", linewidths=1.4, linestyles=":", zorder=4)
    ax.plot(SINK_X, SINK_Y, "s", color="#6d28d9", ms=5, zorder=5)
    ax.text(
        SINK_X,
        SINK_Y - 0.16,
        r"Reactive sink $\alpha(\mathbf{x})$",
        color="#5b21b6",
        fontsize=9.2,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="#f5f3ff", ec="#7c3aed", lw=0.9),
        zorder=6,
    )

    # Observation region
    obs_rect = patches.Rectangle(
        (X_OBS_LO, Y_OBS_LO),
        X_OBS_HI - X_OBS_LO,
        Y_OBS_HI - Y_OBS_LO,
        linewidth=2.4,
        edgecolor="#15803d",
        facecolor="#bbf7d0",
        alpha=0.45,
        linestyle="--",
        zorder=5,
    )
    ax.add_patch(obs_rect)
    ax.text(
        0.5 * (X_OBS_LO + X_OBS_HI),
        0.5 * (Y_OBS_LO + Y_OBS_HI),
        r"$\Omega_{\mathrm{obs}}$" "\n" r"$u_{\mathrm{target}} = 0.65$",
        color="#14532d",
        fontsize=9.4,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=6,
    )

    # Channel label
    ax.annotate(
        r"Initial channel ($\kappa \approx 5$)",
        xy=(0.44, 0.43),
        xytext=(0.12, 0.14),
        fontsize=9.0,
        fontweight="bold",
        color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#2563eb", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.4),
        zorder=6,
    )

    # Boundary highlights & labels
    ax.plot([0.0, 0.0], [0.0, 1.0], color="#dc2626", lw=4.5, zorder=6)
    ax.plot([1.0, 1.0], [0.0, 1.0], color="#2563eb", lw=4.5, zorder=6)
    ax.plot([0.0, 1.0], [0.0, 0.0], color="#374151", lw=2.5, zorder=6)
    ax.plot([0.0, 1.0], [1.0, 1.0], color="#374151", lw=2.5, zorder=6)

    ax.text(-0.075, 0.50, r"Dirichlet $u = 1$", color="#b91c1c", fontweight="bold", fontsize=9.8, rotation=90, va="center", ha="right")
    ax.text(1.045, 0.50, r"Dirichlet $u = 0$", color="#1d4ed8", fontweight="bold", fontsize=9.8, rotation=270, va="center", ha="left")
    ax.text(0.50, 1.035, r"Insulated: $\mathbf{q}\cdot\mathbf{n} = 0$", color="#374151", fontsize=9.3, ha="center", va="bottom")
    ax.text(0.50, -0.055, r"Insulated: $\mathbf{q}\cdot\mathbf{n} = 0$  ($28\times 28$ Q1 mesh, $E=784$)", color="#374151", fontsize=9.3, ha="center", va="top")

    ax.set_xlim(-0.15, 1.13)
    ax.set_ylim(-0.12, 1.11)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_title("Domain, Heterogeneous Fields & Target Region", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right panel: End-to-end AD sensitivity & optimization pipeline diagram
    ax_pipe.set_xlim(0.0, 10.0)
    ax_pipe.set_ylim(0.0, 10.0)
    ax_pipe.axis("off")
    ax_pipe.set_title("End-to-End JAX Automatic Differentiation Pipeline", pad=10)

    boxes = [
        (1.0, 8.2, 8.0, 1.25, "#eff6ff", "#2563eb", "1. Element Design Parameters", r"$\boldsymbol{\kappa} = (\kappa_1, \dots, \kappa_{784}) \in [0.25, 6.0]^{784}$"),
        (1.0, 6.2, 8.0, 1.35, "#f0fdf4", "#16a34a", "2. Custom PhysicsModel: ScreenedPoisson", r"$-\nabla\cdot(\kappa\nabla u) + \alpha(\mathbf{x}) u = f(\mathbf{x}) \;\Rightarrow\; \mathbf{K}(\boldsymbol{\kappa})\,\mathbf{u} = \mathbf{b}$"),
        (1.0, 4.2, 8.0, 1.35, "#fefce8", "#ca8a04", "3. Problem.differentiable_solve() (CSR PCG)", r"Pure-JAX SPD solve $\mathbf{u}(\boldsymbol{\kappa}) = \mathbf{K}(\boldsymbol{\kappa})^{-1}\mathbf{b}$ (custom VJP)"),
        (1.0, 2.25, 8.0, 1.25, "#fdf2f8", "#db2777", "4. Physical Tracking Objective", r"$J(\boldsymbol{\kappa}) = \frac{1}{2}\int_{\Omega_{\mathrm{obs}}} (u(\boldsymbol{\kappa}) - u_{\mathrm{target}})^2\,d\Omega$"),
        (1.0, 0.35, 8.0, 1.25, "#f5f3ff", "#7c3aed", "5. Reverse-Mode AD (jax.grad) & PGD", r"Adjoint solve $\mathbf{K}^T\boldsymbol{\lambda} = \nabla_{\mathbf{u}} J \;\Rightarrow\; \partial J/\partial \kappa_e \;\Rightarrow\; \kappa_e^{(k+1)}$"),
    ]

    for x0, y0, w, h, fc, ec, title_b, body_b in boxes:
        box = patches.FancyBboxPatch(
            (x0, y0), w, h, boxstyle="round,pad=0.14,rounding_size=0.22", facecolor=fc, edgecolor=ec, linewidth=1.8
        )
        ax_pipe.add_patch(box)
        ax_pipe.text(x0 + 0.5 * w, y0 + 0.68 * h, title_b, ha="center", va="center", fontsize=10.0, fontweight="bold", color="#111827")
        ax_pipe.text(x0 + 0.5 * w, y0 + 0.27 * h, body_b, ha="center", va="center", fontsize=9.0, color="#374151")

    # Downward arrows between boxes
    for y_top, y_bot in [(8.12, 7.64), (6.12, 5.64), (4.12, 3.59), (2.17, 1.69)]:
        ax_pipe.annotate(
            "",
            xy=(5.0, y_bot),
            xytext=(5.0, y_top),
            arrowprops=dict(arrowstyle="-|>", color="#374151", lw=1.9, mutation_scale=14),
        )

    # Feedback loop arrow from step 5 back to step 1
    ax_pipe.annotate(
        "",
        xy=(0.86, 8.85),
        xytext=(0.86, 0.98),
        arrowprops=dict(
            arrowstyle="-|>",
            color="#7c3aed",
            lw=2.0,
            connectionstyle="arc3,rad=-0.16",
            mutation_scale=14,
        ),
    )
    ax_pipe.text(
        0.16,
        4.9,
        "15 PGD\nupdates",
        color="#6d28d9",
        fontsize=8.8,
        fontweight="bold",
        ha="center",
        va="center",
        rotation=90,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92),
    )

    fig.suptitle(
        "Example 06: Custom Screened-Poisson PhysicsModel & Differentiable FEM Architecture",
        y=1.05,
    )
    fig.savefig(FIG_DIR / "problem_schematic.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_field_and_derived(
    X_node: np.ndarray,
    Y_node: np.ndarray,
    u_g: np.ndarray,
    q_g: np.ndarray,
    rxn_g: np.ndarray,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.4), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.14, h_pad=0.10, wspace=0.05, hspace=0.06)

    # (a) Primary field u + diffusive flux streamlines
    ax = axes[0, 0]
    cf0 = ax.contourf(X_node, Y_node, u_g, levels=25, cmap="inferno")
    cs0 = ax.contour(X_node, Y_node, u_g, levels=np.linspace(0.1, 1.1, 11), colors="white", linewidths=0.75, alpha=0.8)
    ax.clabel(cs0, fmt="%.1f", fontsize=7.8, inline=True)
    ax.streamplot(
        X_node, Y_node, q_g[:, :, 0], q_g[:, :, 1], color="#38bdf8", linewidth=1.0, density=1.05, arrowsize=1.05
    )
    add_obs_box(ax, edgecolor="#4ade80", label=True, label_color="#15803d", label_bg="white")
    cb0 = fig.colorbar(cf0, ax=ax, fraction=0.046, pad=0.03)
    cb0.set_label(r"Primary Field $u$")
    ax.set_title(r"Primary Field $u$ & Diffusive Flux Streamlines $\mathbf{q}$")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")

    # (b) Custom derived quantity: q_x = -kappa * du/dx
    ax = axes[0, 1]
    lim_qx = float(np.percentile(np.abs(q_g[:, :, 0]), 99.0))
    cf1 = ax.contourf(X_node, Y_node, q_g[:, :, 0], levels=np.linspace(-lim_qx, lim_qx, 25), cmap="RdBu_r", extend="both")
    ax.contour(X_node, Y_node, q_g[:, :, 0], levels=[0.0], colors="black", linewidths=0.9, linestyles="--")
    add_obs_box(ax, edgecolor="#15803d", label=False)
    cb1 = fig.colorbar(cf1, ax=ax, fraction=0.046, pad=0.03)
    cb1.set_label(r"$q_x = -\kappa\,\partial_x u$")
    ax.set_title(r"Derived Quantity: Horizontal Flux $q_x$")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_aspect("equal")

    # (c) Custom derived quantity: q_y = -kappa * du/dy
    ax = axes[1, 0]
    lim_qy = float(np.percentile(np.abs(q_g[:, :, 1]), 99.0))
    cf2 = ax.contourf(X_node, Y_node, q_g[:, :, 1], levels=np.linspace(-lim_qy, lim_qy, 25), cmap="RdBu_r", extend="both")
    ax.contour(X_node, Y_node, q_g[:, :, 1], levels=[0.0], colors="black", linewidths=0.9, linestyles="--")
    add_obs_box(ax, edgecolor="#15803d", label=False)
    cb2 = fig.colorbar(cf2, ax=ax, fraction=0.046, pad=0.03)
    cb2.set_label(r"$q_y = -\kappa\,\partial_y u$")
    ax.set_title(r"Derived Quantity: Vertical Flux $q_y$")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_aspect("equal")

    # (d) Custom derived quantity: reaction rate r = alpha(x) * u
    ax = axes[1, 1]
    cf3 = ax.contourf(X_node, Y_node, rxn_g, levels=25, cmap="magma")
    add_obs_box(ax, edgecolor="#4ade80", label=False)
    cb3 = fig.colorbar(cf3, ax=ax, fraction=0.046, pad=0.03)
    cb3.set_label(r"Reaction Rate $r = \alpha(\mathbf{x})\,u$")
    ax.set_title(r"Derived Quantity: Volumetric Reaction Rate $\alpha(\mathbf{x})\,u$")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_aspect("equal")

    fig.suptitle(
        "Initial Heterogeneous Screened-Poisson Solution & Custom Derived Quantities",
        y=1.025,
    )
    fig.savefig(FIG_DIR / "field_and_derived_flux.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ad_sensitivity_and_fd(
    grad_grid: np.ndarray,
    cell_centers: np.ndarray,
    sample_indices: np.ndarray,
    ad_samples: np.ndarray,
    fd_samples: np.ndarray,
    max_rel_err: float,
    rms_rel_err: float,
) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.2, 5.6), constrained_layout=True)

    # Left: Spatial sensitivity map dJ / dkappa_e
    lim = float(np.max(np.abs(grad_grid)))
    im = ax0.imshow(
        grad_grid,
        origin="lower",
        extent=[0.0, 1.0, 0.0, 1.0],
        cmap="RdBu_r",
        vmin=-lim,
        vmax=lim,
    )
    add_obs_box(ax0, edgecolor="#15803d", label=True)
    # Mark FD verification elements
    sc = ax0.scatter(
        cell_centers[sample_indices, 0],
        cell_centers[sample_indices, 1],
        s=42,
        facecolors="none",
        edgecolors="#111827",
        linewidths=1.4,
        label=f"FD check elements ($N={len(sample_indices)}$)",
        zorder=8,
    )
    cb = fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
    cb.set_label(r"Exact AD Sensitivity $\partial J / \partial \kappa_e$")
    ax0.set_title(r"Reverse-Mode AD Sensitivity Map ($\partial J/\partial \kappa_e$)")
    ax0.set_xlabel(r"$x$")
    ax0.set_ylabel(r"$y$")
    ax0.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)

    # Explanatory callouts
    ax0.annotate(
        r"$\partial J/\partial\kappa_e < 0$:" "\nraise $\\kappa$ to heat $\\Omega_{\\mathrm{obs}}$",
        xy=(0.45, 0.72),
        xytext=(0.04, 0.87),
        fontsize=8.4,
        color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#2563eb", lw=0.9, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.2),
        zorder=9,
    )
    ax0.annotate(
        r"$\partial J/\partial\kappa_e > 0$:" "\nlower $\\kappa$ to insulate from $x=1$",
        xy=(0.90, 0.72),
        xytext=(0.47, 0.14),
        fontsize=8.4,
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#dc2626", lw=0.9, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
        zorder=9,
    )

    # Right: AD vs Central FD parity plot
    lo = float(min(ad_samples.min(), fd_samples.min()))
    hi = float(max(ad_samples.max(), fd_samples.max()))
    pad = 0.08 * (hi - lo)
    line_vals = np.linspace(lo - pad, hi + pad, 100)
    ax1.plot(line_vals, line_vals, color="#1f2937", lw=1.6, ls="--", label="Exact parity ($y = x$)", zorder=2)
    ax1.scatter(
        fd_samples,
        ad_samples,
        s=64,
        c="#2563eb",
        edgecolors="white",
        linewidths=0.9,
        zorder=4,
        label=r"Sampled elements ($\varepsilon_{\mathrm{FD}} = 10^{-4}$)",
    )
    ax1.set_xlim(lo - pad, hi + pad)
    ax1.set_ylim(lo - pad, hi + pad)
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(True, alpha=0.35, ls="--")
    ax1.set_xlabel(r"Central Finite Difference $\partial J / \partial \kappa_e$ (FD)")
    ax1.set_ylabel(r"Reverse-Mode JAX AD $\partial J / \partial \kappa_e$ (AD)")
    ax1.set_title("AD vs. Central Finite-Difference Parity Check", pad=14)
    ax1.legend(loc="upper left", frameon=True)
    ax1.ticklabel_format(style="scientific", axis="both", scilimits=(-3, 3))

    ax1.text(
        0.96,
        0.06,
        f"Sampled elements: {len(sample_indices)}\n"
        f"Max relative error: {max_rel_err:.2e}\n"
        f"RMS relative error: {rms_rel_err:.2e}\n"
        f"Single reverse-mode pass: 784 grads",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.0,
        bbox=dict(boxstyle="round,pad=0.38", fc="#f8fafc", ec="#64748b", lw=1.0),
    )

    fig.suptitle(
        "End-to-End Differentiable FEM: Exact Gradient Verification via Finite Differences",
        y=1.05,
    )
    fig.savefig(FIG_DIR / "ad_sensitivity_and_fd_check.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_optimization_history(
    J_hist: list[float],
    kappa_init_g: np.ndarray,
    kappa_opt_g: np.ndarray,
    X_node: np.ndarray,
    Y_node: np.ndarray,
    u_init_g: np.ndarray,
    u_opt_g: np.ndarray,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 9.2), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.10, wspace=0.05, hspace=0.08)

    iters = np.arange(len(J_hist))
    reduction_pct = 100.0 * (1.0 - J_hist[-1] / J_hist[0])

    # (0,0) Optimization convergence curve
    ax = axes[0, 0]
    ax.semilogy(iters, J_hist, "o-", color="#2563eb", lw=2.3, ms=5.5)
    ax.set_xlabel("Projected Gradient Descent Iteration $k$")
    ax.set_ylabel(r"Tracking Objective $J(\boldsymbol{\kappa}^{(k)})$")
    ax.set_title(f"Objective Convergence ({reduction_pct:.1f}% Reduction)")
    ax.grid(True, which="both", alpha=0.35, ls="--")
    ax.set_xticks(iters[::3])
    ax.text(
        0.96,
        0.94,
        f"$J_0 = {J_hist[0]:.3e}$\n$J_{{{len(J_hist)-1}}} = {J_hist[-1]:.3e}$\nRatio: {J_hist[0]/J_hist[-1]:.1f}x",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.0,
        bbox=dict(boxstyle="round,pad=0.32", fc="#f8fafc", ec="#64748b", lw=0.9),
    )

    # (0,1) Initial kappa_e
    ax = axes[0, 1]
    im1 = ax.imshow(
        kappa_init_g, origin="lower", extent=[0.0, 1.0, 0.0, 1.0], cmap="viridis", vmin=KAPPA_MIN, vmax=KAPPA_MAX
    )
    add_obs_box(ax, edgecolor="#f8fafc", label=True, label_color="#f8fafc", label_bg="#0f172a")
    cb1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.03)
    cb1.set_label(r"$\kappa_e$")
    ax.set_title(r"Initial Diffusivity $\kappa_e^{(0)}$")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")

    # (0,2) Optimized kappa_e
    ax = axes[0, 2]
    im2 = ax.imshow(
        kappa_opt_g, origin="lower", extent=[0.0, 1.0, 0.0, 1.0], cmap="viridis", vmin=KAPPA_MIN, vmax=KAPPA_MAX
    )
    add_obs_box(ax, edgecolor="#f8fafc", label=True, label_color="#f8fafc", label_bg="#0f172a")
    cb2 = fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.03)
    cb2.set_label(r"$\kappa_e$")
    ax.set_title(f"Optimized Diffusivity $\\kappa_e^{{({N_OPT_STEPS})}}$")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")

    # Shared temperature/concentration limits for u
    u_vmax = float(max(u_init_g.max(), u_opt_g.max()))
    u_levels = np.linspace(0.0, u_vmax, 25)

    # (1,0) Initial u
    ax = axes[1, 0]
    cf3 = ax.contourf(X_node, Y_node, u_init_g, levels=u_levels, cmap="inferno")
    ax.contour(X_node, Y_node, u_init_g, levels=[U_TARGET], colors="#4ade80", linewidths=1.8, linestyles="-")
    add_obs_box(ax, edgecolor="#4ade80", label=False)
    cb3 = fig.colorbar(cf3, ax=ax, fraction=0.046, pad=0.03)
    cb3.set_label(r"$u$")
    ax.set_title(r"Initial Field $u^{(0)}$ (Green Contour: $u = u_{\mathrm{target}}$)")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_aspect("equal")

    # (1,1) Optimized u
    ax = axes[1, 1]
    cf4 = ax.contourf(X_node, Y_node, u_opt_g, levels=u_levels, cmap="inferno")
    ax.contour(X_node, Y_node, u_opt_g, levels=[U_TARGET], colors="#4ade80", linewidths=1.8, linestyles="-")
    add_obs_box(ax, edgecolor="#4ade80", label=False)
    cb4 = fig.colorbar(cf4, ax=ax, fraction=0.046, pad=0.03)
    cb4.set_label(r"$u$")
    ax.set_title(f"Optimized Field $u^{{({N_OPT_STEPS})}}$ (Lifted to $u_{{\\mathrm{{target}}}}$)")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_aspect("equal")

    # (1,2) Horizontal profile through Omega_obs midpoint y = 0.73
    y_mid = 0.5 * (Y_OBS_LO + Y_OBS_HI)
    j_obs = int(np.argmin(np.abs(Y_node - y_mid)))
    ax = axes[1, 2]
    ax.axvspan(X_OBS_LO, X_OBS_HI, color="#dcfce7", alpha=0.75, label=r"$\Omega_{\mathrm{obs}}$ span")
    ax.hlines(U_TARGET, X_OBS_LO, X_OBS_HI, colors="#15803d", lw=2.4, ls="--", label=f"Target $u_{{\\mathrm{{target}}}} = {U_TARGET}$", zorder=5)
    ax.plot(X_node, u_init_g[j_obs, :], color="#64748b", lw=2.1, ls=":", label=r"Initial $u^{(0)}$")
    ax.plot(X_node, u_opt_g[j_obs, :], color="#dc2626", lw=2.5, label=f"Optimized $u^{{({N_OPT_STEPS})}}$")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, max(1.15, u_vmax * 1.05))
    ax.grid(True, alpha=0.35, ls="--")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(f"$u(x, y = {Y_node[j_obs]:.2f})$")
    ax.set_title(f"Profile Through $\\Omega_{{\\mathrm{{obs}}}}$ ($y = {Y_node[j_obs]:.2f}$)")
    ax.legend(loc="lower left", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Gradient-Based PDE-Constrained Optimization via femx.Problem.differentiable_solve()",
        y=1.025,
    )
    fig.savefig(FIG_DIR / "ad_optimization_history.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------
def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    print("=" * 72)
    print("Example 06: Custom PhysicsModel (Screened Poisson) + End-to-End AD")
    print(f"JAX backend: {jax.default_backend()} | devices: {jax.devices()}")
    print("=" * 72)

    mesh = fx.unit_square_quad(nx=NX, ny=NY, degree=1)
    space = fx.FunctionSpace(mesh, n_components=1)
    geom = space.geometry
    print(f"Mesh: {NX}x{NY} Q1 quads | elements={space.n_elements} | nodes/DOFs={space.n_dofs}")

    # Cell centers on structured 28x28 grid
    cell_centers = mesh.vertices[mesh.cells].mean(axis=1)  # (E, 2)
    kappa_init_np = build_initial_kappa(cell_centers)
    kappa_init = jnp.asarray(kappa_init_np, dtype=jnp.float64)

    # Custom PhysicsModel and Problem
    physics = ScreenedPoisson(alpha_fn=alpha_field, default_kappa=kappa_init, dim=2)
    dirichlet_bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 0.0), U_LEFT),
        fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), U_RIGHT),
    ]
    problem = fx.Problem(
        space,
        physics,
        dirichlet_bcs=dirichlet_bcs,
        body_force=source_field,
    )

    # Forward solve with initial heterogeneous diffusivity
    ad_solver_cfg = fx.SolverConfig(
        method="cg",
        preconditioner="jacobi",
        rtol=1e-15,
        atol=1e-16,
        max_iter=3000,
    )
    sol_init = problem.solve(ad_solver_cfg, params=kappa_init)
    derived_init = sol_init.compute_all_derived()
    print(f"Registered custom derived quantities: {sol_init.available_derived}")
    print(
        f"Initial solve: residual={sol_init.residual_norm:.2e} | "
        f"u in [{float(sol_init.u.min()):.4f}, {float(sol_init.u.max()):.4f}]"
    )
    print(
        f"Initial derived ranges: "
        f"q_x in [{float(derived_init['diffusive_flux'].quadrature_values[..., 0].min()):.3f}, "
        f"{float(derived_init['diffusive_flux'].quadrature_values[..., 0].max()):.3f}] | "
        f"q_y in [{float(derived_init['diffusive_flux'].quadrature_values[..., 1].min()):.3f}, "
        f"{float(derived_init['diffusive_flux'].quadrature_values[..., 1].max()):.3f}] | "
        f"alpha*u max={float(derived_init['reaction_rate'].quadrature_values.max()):.3f}"
    )

    # -----------------------------------------------------------------------
    # End-to-End Differentiable Objective + Exact Reverse-Mode AD
    # -----------------------------------------------------------------------
    solve_diff = problem.differentiable_solve(ad_solver_cfg)

    # Precompute quadrature indicator mask for Omega_obs
    x_q = geom.x_q  # (E, Q, 2)
    obs_mask_q = (
        (x_q[..., 0] >= X_OBS_LO)
        & (x_q[..., 0] <= X_OBS_HI)
        & (x_q[..., 1] >= Y_OBS_LO)
        & (x_q[..., 1] <= Y_OBS_HI)
    ).astype(jnp.float64)
    obs_area = float(jnp.sum(obs_mask_q * geom.JxW))

    @jax.jit
    def objective_fn(kappa: jax.Array) -> jax.Array:
        u_flat = solve_diff(kappa)
        u_e = u_flat[space.cells]  # (E, N)
        u_q = jnp.einsum("qn,en->eq", geom.phi, u_e)
        return 0.5 * jnp.sum(obs_mask_q * ((u_q - U_TARGET) ** 2) * geom.JxW)

    val_and_grad = jax.jit(jax.value_and_grad(objective_fn))

    J0, grad_ad = val_and_grad(kappa_init)
    J0_f = float(J0)
    grad_ad_np = np.asarray(grad_ad, dtype=np.float64)
    print(f"\n--- Reverse-Mode AD Sensitivity & Central FD Verification ---")
    print(f"Observation area |Omega_obs| = {obs_area:.4f} | Initial J(kappa_0) = {J0_f:.6e}")
    print(f"AD gradient range: [{grad_ad_np.min():.4e}, {grad_ad_np.max():.4e}] (norm={np.linalg.norm(grad_ad_np):.4e})")

    # Sample 16 diverse elements spanning negative, moderate, and positive sensitivities
    # (excluding numerically near-zero gradients where relative FD error is ill-conditioned)
    nonzero_mask = np.abs(grad_ad_np) > 0.05 * np.max(np.abs(grad_ad_np))
    nz_indices = np.flatnonzero(nonzero_mask)
    order = nz_indices[np.argsort(grad_ad_np[nz_indices])]
    sample_indices = order[np.linspace(0, len(order) - 1, 16).astype(int)]

    eps = 1e-4
    fd_vals = np.empty(len(sample_indices), dtype=np.float64)
    for k_i, elem_idx in enumerate(sample_indices):
        kp = kappa_init.at[int(elem_idx)].add(eps)
        km = kappa_init.at[int(elem_idx)].add(-eps)
        fd_vals[k_i] = (float(objective_fn(kp)) - float(objective_fn(km))) / (2.0 * eps)

    ad_vals = grad_ad_np[sample_indices]
    denom = np.maximum(np.abs(fd_vals), 1e-12)
    rel_errs = np.abs(ad_vals - fd_vals) / denom
    max_rel_err = float(np.max(rel_errs))
    rms_rel_err = float(np.sqrt(np.mean(rel_errs**2)))

    print(f"FD verification ({len(sample_indices)} elements, eps={eps:.0e}):")
    print(f"  Max relative error : {max_rel_err:.3e}")
    print(f"  RMS relative error : {rms_rel_err:.3e}")
    assert max_rel_err < 1e-7, f"AD vs FD relative error {max_rel_err:.3e} exceeded 1e-7!"

    # -----------------------------------------------------------------------
    # Gradient-Based Optimization: 15 Steps of Projected Gradient Descent
    # -----------------------------------------------------------------------
    print(f"\n--- Projected Gradient Descent Optimization ({N_OPT_STEPS} steps) ---")
    kappa_cur = kappa_init
    J_cur, g_cur = val_and_grad(kappa_cur)
    J_hist = [float(J_cur)]

    # Barzilai-Borwein / Armijo projected gradient descent
    step_size = 1.5 / max(float(jnp.max(jnp.abs(g_cur))), 1e-12)
    for it in range(1, N_OPT_STEPS + 1):
        # Backtracking line search along projected gradient direction
        alpha_ls = step_size
        accepted = False
        for _ in range(12):
            kappa_trial = jnp.clip(kappa_cur - alpha_ls * g_cur, KAPPA_MIN, KAPPA_MAX)
            J_trial = objective_fn(kappa_trial)
            if float(J_trial) < float(J_cur):
                accepted = True
                break
            alpha_ls *= 0.5
        if not accepted:
            kappa_trial = jnp.clip(kappa_cur - alpha_ls * g_cur, KAPPA_MIN, KAPPA_MAX)

        J_next, g_next = val_and_grad(kappa_trial)
        s = kappa_trial - kappa_cur
        y = g_next - g_cur
        sy = float(jnp.dot(s, y))
        ss = float(jnp.dot(s, s))
        if sy > 1e-16 and ss > 1e-16:
            step_size = min(max(ss / sy, 0.2 * alpha_ls), 4.0 * alpha_ls)
        else:
            step_size = 1.25 * alpha_ls

        kappa_cur, J_cur, g_cur = kappa_trial, J_next, g_next
        J_hist.append(float(J_cur))
        if it in (1, 5, 10, N_OPT_STEPS):
            print(
                f"  iter {it:2d}: J = {float(J_cur):.6e} "
                f"(reduction = {100.0 * (1.0 - float(J_cur) / J_hist[0]):5.1f}%) | "
                f"step={alpha_ls:.2e} | kappa in [{float(kappa_cur.min()):.2f}, {float(kappa_cur.max()):.2f}]"
            )

    sol_opt = problem.solve(ad_solver_cfg, params=kappa_cur)
    u_init_q = jnp.einsum("qn,en->eq", geom.phi, sol_init.u_flat[space.cells])
    u_opt_q = jnp.einsum("qn,en->eq", geom.phi, sol_opt.u_flat[space.cells])
    mean_u_obs_init = float(jnp.sum(obs_mask_q * u_init_q * geom.JxW) / obs_area)
    mean_u_obs_opt = float(jnp.sum(obs_mask_q * u_opt_q * geom.JxW) / obs_area)
    reduction_pct = 100.0 * (1.0 - J_hist[-1] / J_hist[0])
    print(
        f"Optimization summary: J reduced by {reduction_pct:.2f}% "
        f"({J_hist[0]:.4e} -> {J_hist[-1]:.4e}) | "
        f"mean u in Omega_obs: {mean_u_obs_init:.4f} -> {mean_u_obs_opt:.4f} (target {U_TARGET:.2f})"
    )
    assert J_hist[-1] < 0.25 * J_hist[0], "Expected substantial objective reduction!"

    # -----------------------------------------------------------------------
    # Reshape fields onto structured grids & generate figures
    # -----------------------------------------------------------------------
    X_node = np.linspace(0.0, 1.0, NX + 1)
    Y_node = np.linspace(0.0, 1.0, NY + 1)
    X_cell = (np.arange(NX) + 0.5) / NX
    Y_cell = (np.arange(NY) + 0.5) / NY

    u_init_g = np.asarray(sol_init.u[:, 0]).reshape(NY + 1, NX + 1)
    u_opt_g = np.asarray(sol_opt.u[:, 0]).reshape(NY + 1, NX + 1)
    q_init_g = np.asarray(derived_init["diffusive_flux"].nodal_values(method="lumped_l2")).reshape(NY + 1, NX + 1, 2)
    rxn_init_g = np.asarray(derived_init["reaction_rate"].nodal_values(method="lumped_l2")).reshape(NY + 1, NX + 1)

    kappa_init_g = kappa_init_np.reshape(NY, NX)
    kappa_opt_g = np.asarray(kappa_cur, dtype=np.float64).reshape(NY, NX)
    grad_grid = grad_ad_np.reshape(NY, NX)

    plot_problem_schematic(kappa_init_g, X_cell, Y_cell)
    plot_field_and_derived(X_node, Y_node, u_init_g, q_init_g, rxn_init_g)
    plot_ad_sensitivity_and_fd(
        grad_grid, cell_centers, sample_indices, ad_vals, fd_vals, max_rel_err, rms_rel_err
    )
    plot_optimization_history(
        J_hist, kappa_init_g, kappa_opt_g, X_node, Y_node, u_init_g, u_opt_g
    )
    print(f"\nSaved 4 figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
