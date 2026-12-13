"""Example 12: Differentiable & Machine-Learned Quadrature (Mock-Up, Shared, & Element-Adaptive).

Demonstrates:
  1. Mock-up verification (``fx.MockLearnedQuadrature``): wraps a known analytical
     Gauss-Legendre rule as an ML-learned quadrature, validates domain confinement,
     positivity, exact volume, and centroid moments via ``fx.validate_learned_quadrature``,
     verifies machine-precision agreement with standard ``fx.make_quadrature``, and checks
     reverse-mode AD (``Problem.differentiable_solve(wrt="quadrature")``) against central
     finite differences.
  2. End-to-end training of a shared 4-point ``fx.ParameterizedQuadrature`` on a 2D
     heterogeneous composite heat-diffusion plate with a localized high-conductivity
     inclusion and Gaussian heat source, matching a 16-point high-order Gauss reference.
  3. Per-element feature-conditioned neural quadrature (``fx.AdaptiveMLPQuadrature``)
     with exact centroid projection (``enforce_centroid_exactness=True``): verifies
     machine-precision Q1 constant-strain patch test, trains per-element quadrature points
     and weights end-to-end across the inclusion interface, and visualizes how the MLP
     adapts quadrature locations and weights per element.
"""

from __future__ import annotations

import os
from pathlib import Path
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import femx as fx

jax.config.update("jax_enable_x64", True)

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _adam_optimize(loss_fn, params0, *, lr: float = 0.06, n_steps: int = 80):
    val_and_grad = jax.jit(jax.value_and_grad(loss_fn))
    p = params0
    m = jax.tree_util.tree_map(jnp.zeros_like, p)
    v = jax.tree_util.tree_map(jnp.zeros_like, p)
    history: list[float] = []
    for step in range(1, n_steps + 1):
        loss_val, grads = val_and_grad(p)
        history.append(float(loss_val))
        m = jax.tree_util.tree_map(lambda mi, g: 0.9 * mi + 0.1 * g, m, grads)
        v = jax.tree_util.tree_map(lambda vi, g: 0.999 * vi + 0.001 * g * g, v, grads)
        m_hat = jax.tree_util.tree_map(lambda mi: mi / (1.0 - 0.9**step), m)
        v_hat = jax.tree_util.tree_map(lambda vi: vi / (1.0 - 0.999**step), v)
        p = jax.tree_util.tree_map(
            lambda pi, mh, vh: pi - lr * mh / (jnp.sqrt(vh) + 1e-8), p, m_hat, v_hat
        )
    history.append(float(loss_fn(p)))
    return p, np.asarray(history, dtype=np.float64)


def run_part1_mockup_and_ad_check(mesh, phys, bcs, body_fn):
    """Part 1: Wrap a known Gauss rule via MockLearnedQuadrature & verify exact BVP + AD."""
    base_gauss = fx.make_quadrature(fx.CellType.QUAD, 3)
    mock_quad = fx.MockLearnedQuadrature(base_gauss)
    rep = fx.validate_learned_quadrature(mock_quad, require_linear_exactness=True)

    sp_ref = fx.FunctionSpace(mesh, n_components=1, quadrature=base_gauss)
    sp_mock = fx.FunctionSpace(mesh, n_components=1, quadrature=mock_quad)

    cfg = fx.SolverConfig(method="direct")
    u_ref = fx.Problem(sp_ref, phys, dirichlet_bcs=bcs, body_force=body_fn).solve(cfg).u_flat
    prob_mock = fx.Problem(sp_mock, phys, dirichlet_bcs=bcs, body_force=body_fn)
    u_mock = prob_mock.solve(cfg).u_flat
    exact_diff = float(jnp.max(jnp.abs(u_mock - u_ref)))

    # Reverse-mode AD vs central finite differences wrt quadrature parameters
    solve_q = prob_mock.differentiable_solve(cfg, wrt="quadrature")
    qp_probe = {
        "delta_points": jnp.linspace(-0.04, 0.04, mock_quad.n_points * 2, dtype=jnp.float64).reshape(
            mock_quad.n_points, 2
        ),
        "delta_weights": jnp.linspace(-0.05, 0.05, mock_quad.n_points, dtype=jnp.float64),
    }
    w_obj = jnp.cos(jnp.linspace(0.2, 2.4, sp_mock.n_dofs, dtype=jnp.float64))
    loss_fn = lambda qp: 0.5 * jnp.sum((solve_q(qp) - w_obj) ** 2)
    g_ad = jax.grad(loss_fn)(qp_probe)

    eps = 1e-6
    max_rel_err = 0.0
    for key in ("delta_points", "delta_weights"):
        ga = np.asarray(g_ad[key]).ravel()
        gf = np.zeros_like(ga)
        shape = qp_probe[key].shape
        for i in range(ga.size):
            ei = np.zeros_like(ga)
            ei[i] = eps
            qp_p = {**qp_probe, key: qp_probe[key] + jnp.asarray(ei.reshape(shape))}
            qp_m = {**qp_probe, key: qp_probe[key] - jnp.asarray(ei.reshape(shape))}
            gf[i] = (float(loss_fn(qp_p)) - float(loss_fn(qp_m))) / (2.0 * eps)
        rel_err = float(np.linalg.norm(ga - gf) / max(np.linalg.norm(gf), 1e-15))
        max_rel_err = max(max_rel_err, rel_err)

    print(
        f"[Part 1: MockLearnedQuadrature]\n"
        f"  Wrapped rule: Gauss deg=3 ({mock_quad.n_points} pts) | "
        f"vol_err={rep.max_volume_error:.2e}, centroid_err={rep.max_centroid_error:.2e}\n"
        f"  Max |u_mock - u_gauss| = {exact_diff:.3e}\n"
        f"  Reverse-mode AD vs central FD max rel err = {max_rel_err:.3e}"
    )
    assert exact_diff < 1e-13
    assert max_rel_err < 1e-6
    return {
        "exact_diff": exact_diff,
        "ad_rel_err": max_rel_err,
        "rep": rep,
    }


def run_part2_shared_parameterized_quadrature(mesh, phys, bcs, body_fn, u_high_ref):
    """Part 2: Train a shared 4-point ParameterizedQuadrature against 16-point high-order Gauss."""
    cfg = fx.SolverConfig(method="direct")
    sp_g2 = fx.FunctionSpace(mesh, n_components=1, quadrature=fx.make_quadrature(fx.CellType.QUAD, 3))
    u_g2 = fx.Problem(sp_g2, phys, dirichlet_bcs=bcs, body_force=body_fn).solve(cfg).u_flat
    mse_gauss4 = float(jnp.mean((u_g2 - u_high_ref) ** 2))

    # Start from a deliberately perturbed 4-point rule to verify full recovery & improvement
    pquad = fx.ParameterizedQuadrature(
        fx.CellType.QUAD,
        n_points=4,
        enforce_centroid_exactness=True,
        seed=7,
    )
    sp_p = fx.FunctionSpace(mesh, n_components=1, quadrature=pquad)
    prob_p = fx.Problem(sp_p, phys, dirichlet_bcs=bcs, body_force=body_fn)
    solve_p = prob_p.differentiable_solve(cfg, wrt="quadrature")

    def loss_fn(qp):
        diff = solve_p(qp) - u_high_ref
        return jnp.mean(diff * diff)

    qp0 = pquad.default_params()
    pts_init, wts_init = pquad.evaluate_jax(qp0)
    t0 = time.perf_counter()
    qp_opt, hist = _adam_optimize(loss_fn, qp0, lr=0.08, n_steps=90)
    elapsed = time.perf_counter() - t0
    pts_opt, wts_opt = pquad.evaluate_jax(qp_opt)
    rep_opt = fx.validate_learned_quadrature(pquad, qp_opt, require_linear_exactness=True)

    print(
        f"\n[Part 2: Shared ParameterizedQuadrature (4 pts)]\n"
        f"  Standard 2x2 Gauss MSE vs 16-pt ref : {mse_gauss4:.3e}\n"
        f"  Parameterized init MSE              : {hist[0]:.3e}\n"
        f"  Parameterized trained MSE (90 Adam) : {hist[-1]:.3e} "
        f"({hist[0] / max(hist[-1], 1e-30):.1f}x reduction, {elapsed:.2f}s)\n"
        f"  Validated: min_w={rep_opt.min_weight:.4f}, vol_err={rep_opt.max_volume_error:.2e}, "
        f"centroid_err={rep_opt.max_centroid_error:.2e}"
    )
    assert hist[-1] < 0.05 * hist[0]
    assert rep_opt.passed
    return {
        "mse_gauss4": mse_gauss4,
        "hist": hist,
        "pts_init": np.asarray(pts_init),
        "wts_init": np.asarray(wts_init),
        "pts_opt": np.asarray(pts_opt),
        "wts_opt": np.asarray(wts_opt),
        "u_opt": np.asarray(solve_p(qp_opt)),
    }


def run_part3_adaptive_mlp_quadrature(mesh, phys, bcs, body_fn, u_high_ref):
    """Part 3: Train per-element AdaptiveMLPQuadrature & verify Q1 patch-test exactness."""
    cfg = fx.SolverConfig(method="direct")
    cell_centers = np.mean(mesh.vertices[mesh.cells], axis=1)  # (E, 2)
    # Build rich local element features: (xc, yc, radial dist to inclusion center)
    r_inc = np.hypot(cell_centers[:, 0] - 0.52, cell_centers[:, 1] - 0.48)
    cell_features = np.column_stack(
        [cell_centers[:, 0] - 0.5, cell_centers[:, 1] - 0.5, r_inc]
    )

    aquad = fx.AdaptiveMLPQuadrature(
        fx.CellType.QUAD,
        n_cell_features=3,
        base_degree=3,  # 4-point 2x2 Gauss base rule
        hidden_dims=(16, 16),
        activation=jax.nn.tanh,
        enforce_centroid_exactness=True,
        output_scale=0.05,
        seed=11,
    )

    # First verify Q1 constant-strain linear elasticity patch test with per-element MLP quadrature!
    phys_el = fx.LinearElasticity(E=100.0, nu=0.3, dim=2, formulation="plane_stress")
    sp_el = fx.FunctionSpace(
        mesh, n_components=2, quadrature=aquad, cell_features=cell_features
    )
    u_lin = lambda x: jnp.stack(
        [0.02 * x[:, 0] + 0.01 * x[:, 1], -0.01 * x[:, 0] + 0.015 * x[:, 1]], axis=-1
    )
    sol_patch = fx.Problem(
        sp_el, phys_el, dirichlet_bcs=[fx.DirichletBC(mesh.boundary_vertices(), u_lin)]
    ).solve(cfg)
    patch_l2 = sol_patch.l2_error(u_lin)

    # Now train per-element AdaptiveMLPQuadrature on the heterogeneous heat inclusion problem
    sp_a = fx.FunctionSpace(
        mesh, n_components=1, quadrature=aquad, cell_features=cell_features
    )
    prob_a = fx.Problem(sp_a, phys, dirichlet_bcs=bcs, body_force=body_fn)
    solve_a = prob_a.differentiable_solve(cfg, wrt="quadrature")

    def loss_fn(qp):
        diff = solve_a(qp) - u_high_ref
        return jnp.mean(diff * diff)

    qp0 = aquad.default_params()
    t0 = time.perf_counter()
    qp_opt, hist = _adam_optimize(loss_fn, qp0, lr=0.03, n_steps=80)
    elapsed = time.perf_counter() - t0
    rep_opt = fx.validate_learned_quadrature(
        aquad, qp_opt, cell_features_sample=cell_features[:8], require_linear_exactness=True
    )

    pts_e, wts_e = aquad.evaluate_jax(qp_opt, cell_features=sp_a.cell_features)
    u_opt = np.asarray(solve_a(qp_opt))

    print(
        f"\n[Part 3: Per-Element AdaptiveMLPQuadrature (4 pts/cell, centroid-exact)]\n"
        f"  Q1 constant-strain elasticity patch test L2 err : {patch_l2:.3e}\n"
        f"  Adaptive MLP init MSE                           : {hist[0]:.3e}\n"
        f"  Adaptive MLP trained MSE (80 Adam)              : {hist[-1]:.3e} "
        f"({hist[0] / max(hist[-1], 1e-30):.1f}x reduction, {elapsed:.2f}s)\n"
        f"  Per-element weight std = {float(jnp.std(wts_e, axis=0).mean()):.4f}, "
        f"point std = {float(jnp.std(pts_e, axis=0).mean()):.4f}\n"
        f"  Validated: min_w={rep_opt.min_weight:.4f}, vol_err={rep_opt.max_volume_error:.2e}, "
        f"centroid_err={rep_opt.max_centroid_error:.2e}"
    )
    assert patch_l2 < 1e-13
    assert hist[-1] < 0.2 * hist[0]
    assert rep_opt.passed
    return {
        "patch_l2": patch_l2,
        "hist": hist,
        "pts_e": np.asarray(pts_e),
        "wts_e": np.asarray(wts_e),
        "cell_centers": cell_centers,
        "u_opt": u_opt,
    }


def make_figures(mesh, part2, part3, u_high_ref):
    # Figure 1: Shared ParameterizedQuadrature optimization & reference-cell point/weight map
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)

    ax = axes[0]
    ax.semilogy(part2["hist"], lw=2.2, color="#1f77b4", label="Shared Parameterized (4 pts)")
    ax.semilogy(part3["hist"], lw=2.2, color="#d62728", label="Adaptive MLP (4 pts/cell)")
    ax.axhline(
        part2["mse_gauss4"],
        ls="--",
        lw=1.6,
        color="#2ca02c",
        label=f"Standard 2x2 Gauss ({part2['mse_gauss4']:.2e})",
    )
    ax.set_xlabel("Adam iteration")
    ax.set_ylabel("Nodal MSE vs 16-pt Gauss reference")
    ax.set_title("End-to-End Differentiable Quadrature Training")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    gauss4 = fx.make_quadrature(fx.CellType.QUAD, 3)
    # Draw reference cell [-1, 1]^2
    ax.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], "k-", lw=1.4)
    ax.scatter(
        gauss4.points[:, 0],
        gauss4.points[:, 1],
        s=110 * gauss4.weights,
        facecolors="none",
        edgecolors="#2ca02c",
        lw=2.0,
        label="2x2 Gauss (w=1.0)",
        zorder=3,
    )
    ax.scatter(
        part2["pts_init"][:, 0],
        part2["pts_init"][:, 1],
        s=110 * part2["wts_init"],
        color="#7f7f7f",
        alpha=0.55,
        marker="x",
        label="Initial perturbed rule",
        zorder=2,
    )
    ax.scatter(
        part2["pts_opt"][:, 0],
        part2["pts_opt"][:, 1],
        s=110 * part2["wts_opt"],
        color="#1f77b4",
        alpha=0.85,
        label="Trained shared rule (size ~ w)",
        zorder=4,
    )
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\xi_0$")
    ax.set_ylabel(r"$\xi_1$")
    ax.set_title(r"Reference Cell $\hat{K} = [-1, 1]^2$: Initial vs Trained")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "shared_and_training_convergence.png")
    plt.close(fig)

    # Figure 2: Per-element AdaptiveMLPQuadrature physical points & nodal error comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)

    # Left: physical quadrature points colored by learned weight on the 2D mesh
    ax = axes[0]
    verts = mesh.vertices
    cells = mesh.cells
    for c in cells:
        poly = verts[np.append(c, c[0])]
        ax.plot(poly[:, 0], poly[:, 1], color="#cccccc", lw=0.7, zorder=1)
    # Map reference points (E, Q, 2) to physical coordinates
    ref_el = fx.get_reference_element(fx.CellType.QUAD, 1)
    geom_e = fx.fem.geometry.compute_element_geometry_jax(
        verts, cells, ref_el, part3["pts_e"], part3["wts_e"]
    )
    xq = np.asarray(geom_e.x_q).reshape(-1, 2)
    wq = part3["wts_e"].ravel()
    sc = ax.scatter(xq[:, 0], xq[:, 1], c=wq, s=26 * wq, cmap="viridis", zorder=3)
    theta = np.linspace(0, 2 * np.pi, 120)
    ax.plot(0.52 + 0.22 * np.cos(theta), 0.48 + 0.22 * np.sin(theta), "r--", lw=1.4, label="High-k inclusion")
    fig.colorbar(sc, ax=ax, label=r"Learned reference weight $w_{e,q}$")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Adaptive MLP Physical Quadrature Points & Weights")
    ax.legend(fontsize=8.5, loc="upper left")

    # Right: Reference temperature field & nodal error reduction
    ax = axes[1]
    u_ref_np = np.asarray(u_high_ref)
    err_adapt = np.abs(part3["u_opt"] - u_ref_np)
    err_shared = np.abs(part2["u_opt"] - u_ref_np)
    sp_g2 = fx.FunctionSpace(mesh, n_components=1, quadrature=fx.make_quadrature(fx.CellType.QUAD, 3))
    nx = int(np.sqrt(mesh.n_vertices))
    grid_x = verts[:, 0].reshape(nx, nx)
    grid_y = verts[:, 1].reshape(nx, nx)
    cf = ax.contourf(grid_x, grid_y, u_ref_np.reshape(nx, nx), levels=20, cmap="inferno")
    fig.colorbar(cf, ax=ax, label="Reference temperature $T_{\\mathrm{ref}}$")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(
        f"Reference Field (max |err|: Shared={err_shared.max():.2e}, MLP={err_adapt.max():.2e})"
    )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "adaptive_mlp_quadrature.png")
    plt.close(fig)


def main() -> None:
    print("=" * 72)
    print("Example 12: Differentiable & Machine-Learned Quadrature in femx")
    print("=" * 72)

    mesh = fx.unit_square_quad(6, 6)
    phys = fx.HeterogeneousPhysics(
        fx.HeatDiffusion(1.0, dim=2),
        property_map=lambda x, p: p["k0"]
        * (1.0 + 6.0 * jnp.exp(-18.0 * ((x[..., 0] - 0.52) ** 2 + (x[..., 1] - 0.48) ** 2))),
        default_params={"k0": jnp.asarray(1.0, dtype=jnp.float64)},
    )
    bcs = [
        fx.DirichletBC(np.where(np.isclose(mesh.vertices[:, 0], 0.0))[0], 0.0),
        fx.DirichletBC(np.where(np.isclose(mesh.vertices[:, 0], 1.0))[0], 1.0),
    ]
    body_fn = lambda x: 8.0 * jnp.exp(-16.0 * ((x[:, 0] - 0.52) ** 2 + (x[:, 1] - 0.48) ** 2))

    # High-order 16-point Gauss reference solution on the same coarse 6x6 mesh
    sp_high = fx.FunctionSpace(mesh, n_components=1, quadrature=fx.make_quadrature(fx.CellType.QUAD, 7))
    u_high_ref = fx.Problem(sp_high, phys, dirichlet_bcs=bcs, body_force=body_fn).solve(
        fx.SolverConfig(method="direct")
    ).u_flat

    run_part1_mockup_and_ad_check(mesh, phys, bcs, body_fn)
    part2 = run_part2_shared_parameterized_quadrature(mesh, phys, bcs, body_fn, u_high_ref)
    part3 = run_part3_adaptive_mlp_quadrature(mesh, phys, bcs, body_fn, u_high_ref)
    make_figures(mesh, part2, part3, u_high_ref)

    print(f"\nSaved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
