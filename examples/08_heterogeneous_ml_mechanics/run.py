"""Example 08: Heterogeneous Materials, Machine-Learned Constitutive Models, Initializers, & Learned Bases.

Demonstrates:
  1. Functionally graded composite plate via ``fx.halpin_tsai_orthotropic``,
     ``fx.evaluate_spatial_field``, and ``fx.HeterogeneousPhysics`` with
     curvilinear fiber steering and end-to-end AD wrt design parameters.
  2. Machine-learned constitutive models (``fx.MLConstitutiveModel``,
     ``fx.init_strain_energy_mlp``, ``fx.MockMLConstitutiveModel``) and solver
     initializers (``fx.MLSolverInitializer``, ``fx.MockMLSolverInitializer``)
     accelerating finite-strain Newton-Raphson convergence.
  3. Learned trial bases & Petrov-Galerkin spaces (``fx.MockLearnedBasis``,
     ``fx.BubbleMLPBasis``, ``fx.HierarchicalTestBasis``, ``fx.validate_learned_basis``)
     achieving exact P2 recovery on a coarse P1 mesh via local Schur static condensation.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np

import femx as fx

jax.config.update("jax_enable_x64", True)

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _plot_quad_scalar(
    ax: plt.Axes,
    verts: np.ndarray,
    cells: np.ndarray,
    cell_vals: np.ndarray,
    *,
    cmap: str = "viridis",
    edgecolor: str = "none",
    linewidth: float = 0.25,
):
    polys = verts[cells]
    pc = PolyCollection(
        polys,
        array=np.asarray(cell_vals, dtype=np.float64),
        cmap=cmap,
        edgecolors=edgecolor,
        linewidths=linewidth,
    )
    ax.add_collection(pc)
    ax.autoscale_view()
    ax.set_aspect("equal")
    return pc


# ---------------------------------------------------------------------------
# Part 1: Halpin-Tsai Functionally Graded Steered-Fiber Composite Plate
# ---------------------------------------------------------------------------


def run_part1_halpin_tsai_plate() -> dict[str, float]:
    L, H = 2.0, 1.0
    mesh = fx.rectangle_quad(16, 8, bounds=((0.0, L), (0.0, H)), degree=1)
    space = fx.FunctionSpace(mesh, n_components=2)

    # Carbon/Epoxy constituent properties (GPa)
    E_f, nu_f = 230.0, 0.20
    E_m, nu_m = 3.8, 0.36

    base_ortho = fx.LinearElasticity.orthotropic(
        dim=2, E_x=120.0, E_y=9.0, nu_xy=0.28, G_xy=4.5
    )

    def fgm_property_map(x_q: jax.Array, params: dict[str, jax.Array]) -> dict[str, jax.Array]:
        xn = x_q[..., 0] / L
        yn = x_q[..., 1] / H
        vf_raw = params["vf_min"] + params["vf_span"] * (
            0.65 * (1.0 - xn) + 0.35 * (2.0 * yn - 1.0) ** 2
        )
        vf = jnp.clip(vf_raw, 0.05, 0.85)
        angle = params["theta_0"] + params["theta_amp"] * jnp.cos(math.pi * xn) * jnp.sin(
            math.pi * yn
        )
        return fx.halpin_tsai_orthotropic(
            vf, E_f=E_f, nu_f=nu_f, E_m=E_m, nu_m=nu_m, dim=2, angle_deg=angle
        )

    design_params = {
        "vf_min": jnp.asarray(0.20, dtype=jnp.float64),
        "vf_span": jnp.asarray(0.45, dtype=jnp.float64),
        "theta_0": jnp.asarray(15.0, dtype=jnp.float64),
        "theta_amp": jnp.asarray(35.0, dtype=jnp.float64),
    }

    het_phys = fx.HeterogeneousPhysics(
        base_ortho,
        fgm_property_map,
        space=space,
        default_params=design_params,
    )

    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]),
    ]
    nbcs = [
        fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 0], L), value=[0.80, -0.25]),
    ]
    prob = fx.Problem(space, het_phys, dirichlet_bcs=bcs, neumann_bcs=nbcs)
    sol = prob.solve(fx.SolverConfig(method="cg", preconditioner="auto", rtol=1e-12, atol=1e-14))
    assert bool(sol.solver_info.converged)

    ex_fo = sol.compute_derived("material_E_x")
    ang_fo = sol.compute_derived("material_angle_deg")
    vm_fo = sol.compute_derived("von_mises")

    # Also verify nodal spatial field interpolation via evaluate_spatial_field
    nodal_rho = 0.25 + 0.70 * (1.0 - mesh.vertices[:, 0] / L)
    simp_eq = fx.simp_penalized_modulus(
        fx.evaluate_spatial_field(space, nodal_rho), E0=E_f, Emin=1e-3, penal=3.0
    )
    assert simp_eq.shape == space.geometry.x_q.shape[:2]

    # End-to-end reverse-mode AD of structural compliance J(p) = f_ext^T u(p)
    solve_u = prob.differentiable_solve(
        fx.SolverConfig(method="direct", rtol=1e-12, atol=1e-14)
    )
    f_ext = prob.external_load
    comp_fn = lambda p: jnp.dot(f_ext, solve_u(p))
    comp_val, ad_grads = jax.value_and_grad(comp_fn)(design_params)

    eps_vf = 1e-5
    fd_grad_vf = float(
        (
            comp_fn({**design_params, "vf_min": design_params["vf_min"] + eps_vf})
            - comp_fn({**design_params, "vf_min": design_params["vf_min"] - eps_vf})
        )
        / (2.0 * eps_vf)
    )
    ad_grad_vf = float(ad_grads["vf_min"])
    rel_err_vf = abs(ad_grad_vf - fd_grad_vf) / max(abs(fd_grad_vf), 1e-14)

    eps_th = 1e-3  # 1e-3 deg step for angle parameter
    fd_grad_theta = float(
        (
            comp_fn({**design_params, "theta_amp": design_params["theta_amp"] + eps_th})
            - comp_fn({**design_params, "theta_amp": design_params["theta_amp"] - eps_th})
        )
        / (2.0 * eps_th)
    )
    ad_grad_theta = float(ad_grads["theta_amp"])
    rel_err_th = abs(ad_grad_theta - fd_grad_theta) / max(abs(fd_grad_theta), 1e-14)
    rel_err_ad = max(rel_err_vf, rel_err_th)
    assert rel_err_ad < 1e-6, f"Expected AD vs FD rel_err < 1e-6, got {rel_err_ad:.3e}"

    # Plot Figure 1
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2), constrained_layout=True)

    # Panel A: Longitudinal modulus E_x(x) + steered fiber orientation vectors
    pc0 = _plot_quad_scalar(axes[0], mesh.vertices, mesh.cells, ex_fo.cell_values, cmap="YlGnBu")
    fig.colorbar(pc0, ax=axes[0], shrink=0.82, label=r"$E_x(\mathbf{x})$ [GPa]")
    xq_c = np.mean(np.asarray(space.geometry.x_q), axis=1)
    ang_rad = np.deg2rad(ang_fo.cell_values)
    stride = np.arange(0, mesh.n_cells, 2)
    axes[0].quiver(
        xq_c[stride, 0],
        xq_c[stride, 1],
        np.cos(ang_rad[stride]),
        np.sin(ang_rad[stride]),
        color="white",
        scale=18.0,
        headlength=0,
        headaxislength=0,
        pivot="middle",
        linewidth=1.1,
    )
    axes[0].set_title(r"(a) Halpin-Tsai $E_x(\mathbf{x})$ & Steered Fibers $\theta(\mathbf{x})$")
    axes[0].set_xlabel("$x$ [m]")
    axes[0].set_ylabel("$y$ [m]")

    # Panel B: Fiber angle field
    pc1 = _plot_quad_scalar(axes[1], mesh.vertices, mesh.cells, ang_fo.cell_values, cmap="coolwarm")
    fig.colorbar(pc1, ax=axes[1], shrink=0.82, label=r"$\theta(\mathbf{x})$ [deg]")
    axes[1].set_title(r"(b) Curvilinear Steering Angle $\theta(\mathbf{x})$")
    axes[1].set_xlabel("$x$ [m]")
    axes[1].set_ylabel("$y$ [m]")

    # Panel C: Deformed plate colored by Von Mises stress
    u_nodal = np.asarray(sol.u)
    def_verts = mesh.vertices + 8.0 * u_nodal
    pc2 = _plot_quad_scalar(
        axes[2], def_verts, mesh.cells, vm_fo.cell_values, cmap="inferno", edgecolor="#222222", linewidth=0.2
    )
    fig.colorbar(pc2, ax=axes[2], shrink=0.82, label=r"$\sigma_{\mathrm{vM}}$ [GPa]")
    axes[2].set_title(r"(c) Deformed Shape ($8\times$) & Von Mises Stress")
    axes[2].set_xlabel("$x$ [m]")
    axes[2].set_ylabel("$y$ [m]")

    fig.savefig(FIG_DIR / "halpin_tsai_fgm_plate.png", dpi=200)
    plt.close(fig)

    return {
        "E_x_min": float(np.min(ex_fo.cell_values)),
        "E_x_max": float(np.max(ex_fo.cell_values)),
        "vm_max": float(np.max(vm_fo.cell_values)),
        "compliance": float(comp_val),
        "ad_rel_err": rel_err_ad,
    }


# ---------------------------------------------------------------------------
# Part 2: ML Constitutive Models & ML Solver Initializers
# ---------------------------------------------------------------------------


def run_part2_ml_constitutive_and_initializer() -> dict[str, float | int]:
    L, H = 2.0, 0.6
    mesh = fx.rectangle_quad(12, 4, bounds=((0.0, L), (0.0, H)), degree=1)
    space = fx.FunctionSpace(mesh, n_components=2)

    E_val, nu_val = 40.0, 0.32
    phys_std = fx.Hyperelasticity(E=E_val, nu=nu_val, dim=2, model="neo_hookean")
    phys_mock_ml = fx.MockMLConstitutiveModel.from_hyperelastic(
        E=E_val, nu=nu_val, dim=2, model="neo_hookean"
    )
    pot_fn, icnn_params = fx.init_strain_energy_mlp(
        dim=2, hidden_dims=(24, 24), finite_strain=True, seed=11
    )
    icnn_params = {
        **icnn_params,
        "raw_mu": jnp.asarray(math.log(math.expm1(E_val / (2.0 * (1.0 + nu_val)))), dtype=jnp.float64),
        "raw_lam": jnp.asarray(
            math.log(math.expm1(E_val * nu_val / ((1.0 + nu_val) * (1.0 - 2.0 * nu_val)))),
            dtype=jnp.float64,
        ),
    }
    phys_icnn = fx.MLConstitutiveModel.from_strain_energy(
        pot_fn, icnn_params, dim=2, finite_strain=True
    )

    # Verify exact zero stress at F = I for ICNN strain energy
    zero_gu = jnp.zeros_like(space.geometry.x_q[..., None]).repeat(2, axis=-1)
    icnn_zero_stress = float(jnp.max(jnp.abs(phys_icnn.evaluate_stress(zero_gu, space.geometry.x_q))))
    assert icnn_zero_stress < 1e-14

    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]),
    ]
    nbcs = [
        fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 0], L), value=[0.0, -0.22]),
    ]

    cfg_nl = fx.SolverConfig(
        method="direct",
        nonlinear_max_iter=25,
        nonlinear_rtol=1e-11,
        nonlinear_atol=1e-12,
    )

    prob_mock = fx.Problem(space, phys_mock_ml, dirichlet_bcs=bcs, neumann_bcs=nbcs)
    prob_icnn = fx.Problem(space, phys_icnn, dirichlet_bcs=bcs, neumann_bcs=nbcs)

    # 1. Solve MockMLConstitutiveModel (u0 = 0) & ICNN, and verify exact match vs Hyperelasticity
    u0_zero = space.zeros()
    sol_mock_zero = prob_mock.solve(cfg_nl, u0=u0_zero)
    sol_icnn = prob_icnn.solve(cfg_nl, u0=u0_zero)

    # Verify MockMLConstitutiveModel reproduces exact Hyperelasticity residual & stress at converged u*
    from femx.fem.assembly import assemble_internal_residual

    r_std = assemble_internal_residual(space, phys_std, sol_mock_zero.u_flat, phys_std.default_params())
    r_mock = assemble_internal_residual(
        space, phys_mock_ml, sol_mock_zero.u_flat, phys_mock_ml.default_params()
    )
    mock_vs_std_err = float(jnp.linalg.norm(r_mock - r_std) / jnp.linalg.norm(r_std))
    assert mock_vs_std_err < 1e-13

    # 2. MockMLSolverInitializer (linear-elastic PDE surrogate via jetsci — reuses same u0!=None JIT!)
    lin_surrogate = fx.LinearElasticity(E=E_val, nu=nu_val, dim=2, formulation="plane_strain")
    mock_init = fx.MockMLSolverInitializer.from_linear_surrogate(
        lin_surrogate, solver=fx.SolverConfig(method="direct")
    )
    sol_mock_init = prob_mock.solve(cfg_nl, u0=mock_init.predict_u0(prob_mock))
    init_eq_err = float(
        jnp.linalg.norm(sol_mock_init.u_flat - sol_mock_zero.u_flat)
        / jnp.linalg.norm(sol_mock_zero.u_flat)
    )
    assert init_eq_err < 1e-9, f"Expected equilibrium match < 1e-9, got {init_eq_err:.3e}"
    assert int(sol_mock_init.solver_info.iterations) < int(sol_mock_zero.solver_info.iterations)

    # 3. Train pure-JAX coordinate-conditioned MLSolverInitializer via physics-informed energy loss
    mlp_init = fx.MLSolverInitializer.mlp(space, hidden_dims=(20, 20), seed=5)
    w_cur = mlp_init.default_params()

    @jax.jit
    def _energy_step(w_in):
        loss_v, g_w = jax.value_and_grad(
            lambda w: mlp_init.compute_loss(w, prob_mock, objective="energy")
        )(w_in)
        gnorm = jnp.sqrt(
            sum((jnp.sum(g * g) for g in jax.tree_util.tree_leaves(g_w)), jnp.asarray(0.0))
        )
        scale = jnp.where(gnorm > 2.0, 2.0 / jnp.maximum(gnorm, 1e-30), 1.0)
        w_next = jax.tree_util.tree_map(lambda w, g: w - 1.5e-2 * scale * g, w_in, g_w)
        return w_next, loss_v

    energy_losses: list[float] = []
    for _ in range(8):
        w_cur, loss_v = _energy_step(w_cur)
        energy_losses.append(float(loss_v))
    final_energy = float(mlp_init.compute_loss(w_cur, prob_mock, objective="energy"))
    energy_losses.append(final_energy)
    assert final_energy < energy_losses[0]

    sol_mlp_init = prob_mock.solve(cfg_nl, u0=mlp_init.predict_u0(prob_mock, init_params=w_cur))

    # Plot Figure 2
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2), constrained_layout=True)

    # Panel A: Deformed centerline comparison
    top_mask = np.isclose(mesh.vertices[:, 1], H)
    order = np.argsort(mesh.vertices[top_mask, 0])
    x_top = mesh.vertices[top_mask, 0][order]
    axes[0].plot(
        x_top + np.asarray(sol_mock_init.u)[top_mask, 0][order],
        H + np.asarray(sol_mock_init.u)[top_mask, 1][order],
        "-",
        lw=2.5,
        color="#1f77b4",
        label="Surrogate-Initialized Equilibrium",
    )
    axes[0].plot(
        x_top + np.asarray(sol_mock_zero.u)[top_mask, 0][order],
        H + np.asarray(sol_mock_zero.u)[top_mask, 1][order],
        "--",
        lw=2.0,
        color="#ff7f0e",
        label=f"MockML Neo-Hookean (err={mock_vs_std_err:.1e})",
    )
    axes[0].plot(
        x_top + np.asarray(sol_icnn.u)[top_mask, 0][order],
        H + np.asarray(sol_icnn.u)[top_mask, 1][order],
        "-.",
        lw=2.0,
        color="#2ca02c",
        label="ICNN Strain-Energy MLP",
    )
    axes[0].set_title("(a) Deformed Top Fiber: Analytical vs ML Models")
    axes[0].set_xlabel("Deformed $x$ [m]")
    axes[0].set_ylabel("Deformed $y$ [m]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Panel B: Physics-informed MLSolverInitializer training curve
    axes[1].plot(range(len(energy_losses)), energy_losses, "o-", lw=2.0, color="#9467bd")
    axes[1].set_title(r"(b) $\mathrm{MLSolverInitializer.train\_step}$ ($\Pi(u_0)$)")
    axes[1].set_xlabel("Gradient Step")
    axes[1].set_ylabel(r"Potential Energy $\Pi(u_0(\theta))$")
    axes[1].grid(True, alpha=0.3)

    # Panel C: Newton iteration comparison bar chart
    labels = ["Zero Guess\n(u0 = 0)", "Trained MLP\nInitializer", "MockML Linear\nSurrogate"]
    iters = [
        int(sol_mock_zero.solver_info.iterations),
        int(sol_mlp_init.solver_info.iterations),
        int(sol_mock_init.solver_info.iterations),
    ]
    bars = axes[2].bar(labels, iters, color=["#7f7f7f", "#9467bd", "#1f77b4"], width=0.52)
    for bar, it in zip(bars, iters):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            it + 0.15,
            f"{it} iters",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    axes[2].set_ylim(0, max(iters) + 2.0)
    axes[2].set_ylabel("Newton-Raphson Iterations")
    axes[2].set_title("(c) Nonlinear Solver Iteration Speedup")
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.savefig(FIG_DIR / "ml_constitutive_and_initializer.png", dpi=200)
    plt.close(fig)

    return {
        "mock_vs_std_rel_err": mock_vs_std_err,
        "icnn_zero_stress": icnn_zero_stress,
        "iters_zero": int(sol_mock_zero.solver_info.iterations),
        "iters_mlp_init": int(sol_mlp_init.solver_info.iterations),
        "iters_surrogate_init": int(sol_mock_init.solver_info.iterations),
        "energy_init_start": energy_losses[0],
        "energy_init_end": energy_losses[-1],
    }


# ---------------------------------------------------------------------------
# Part 3: Learned Trial Bases & Petrov-Galerkin Enrichment
# ---------------------------------------------------------------------------


def run_part3_learned_basis_petrov_galerkin() -> dict[str, float]:
    # 1D Reaction-Diffusion / Poisson benchmark with exact non-polynomial target u(x) = sin(pi x) + 0.35 sin(2 pi x)
    u_exact_fn = lambda x: np.sin(math.pi * x[:, 0]) + 0.35 * np.sin(2.0 * math.pi * x[:, 0])
    f_rhs_fn = lambda x: (math.pi**2) * np.sin(math.pi * x[:, 0]) + 0.35 * (
        4.0 * math.pi**2
    ) * np.sin(2.0 * math.pi * x[:, 0])

    n_cells = 6
    mesh_p1 = fx.unit_interval(n_cells, degree=1)
    mesh_p2 = fx.unit_interval(n_cells, degree=2)
    phys_1d = fx.HeatDiffusion(conductivity=1.0, dim=1)

    bcs_p1 = [fx.DirichletBC.on_boundary(mesh_p1, 0.0)]
    bcs_p2 = [fx.DirichletBC.on_boundary(mesh_p2, 0.0)]

    # Standard P1 & P2 baselines
    sp_p1 = fx.FunctionSpace(mesh_p1, n_components=1, quadrature_degree=6)
    sol_p1 = fx.Problem(sp_p1, phys_1d, dirichlet_bcs=bcs_p1, body_force=f_rhs_fn).solve()

    sp_p2 = fx.FunctionSpace(mesh_p2, n_components=1, quadrature_degree=6)
    sol_p2 = fx.Problem(sp_p2, phys_1d, dirichlet_bcs=bcs_p2, body_force=f_rhs_fn).solve()

    # Coarse P1 mesh enriched with MockLearnedBasis.quadratic_bubble (statically condensed!)
    mock_basis = fx.MockLearnedBasis.quadratic_bubble(fx.CellType.INTERVAL, scale=1.0)
    report = fx.validate_learned_basis(mock_basis)
    assert report.passed and report.raw_hessian_norm > 1.0

    sp_mock = fx.FunctionSpace(
        mesh_p1,
        n_components=1,
        quadrature_degree=6,
        trial_basis=mock_basis,
        test_basis=mock_basis,
        condense_interior=True,
    )
    sol_mock = fx.Problem(sp_mock, phys_1d, dirichlet_bcs=bcs_p1, body_force=f_rhs_fn).solve()

    l2_p1 = sol_p1.l2_error(u_exact_fn)
    l2_p2 = sol_p2.l2_error(u_exact_fn)
    l2_mock = sol_mock.l2_error(u_exact_fn)
    p2_match_diff = abs(l2_mock - l2_p2)
    assert p2_match_diff < 1e-12, f"Expected exact P2 L2 match, got diff={p2_match_diff:.3e}"

    # Trainable Petrov-Galerkin BubbleMLPBasis + HierarchicalTestBasis via differentiable_solve(wrt="basis")
    mlp_basis = fx.BubbleMLPBasis(
        fx.CellType.INTERVAL,
        degree=1,
        hidden_dims=(4,),
        n_interior_bubbles=1,
        seed=9,
        output_scale=0.08,
    )
    pg_test = fx.HierarchicalTestBasis.matching(mlp_basis)
    sp_pg = fx.FunctionSpace(
        mesh_p1,
        n_components=1,
        quadrature_degree=4,
        trial_basis=mlp_basis,
        test_basis=pg_test,
        condense_interior=False,
    )
    prob_pg = fx.Problem(sp_pg, phys_1d, dirichlet_bcs=bcs_p1, body_force=f_rhs_fn)
    solve_pg = prob_pg.differentiable_solve(fx.SolverConfig(method="direct"), wrt="basis")

    xq = sp_pg.geometry.x_q
    JxW = sp_pg.geometry.JxW
    u_target_q = jnp.sin(math.pi * xq[..., 0]) + 0.35 * jnp.sin(2.0 * math.pi * xq[..., 0])

    def pg_l2_sq(b_params):
        u_all = solve_pg(b_params)
        phi_tr, _ = sp_pg.evaluate_trial_basis(basis_params=b_params, u_flat=u_all)
        u_e = sp_pg.extract_element_dofs(u_all)
        u_q = jnp.einsum("qn,enu->eq", phi_tr, u_e)
        return jnp.sum(((u_q - u_target_q) ** 2) * JxW)

    bp = mlp_basis.default_params()
    pg_err_hist: list[float] = []
    val_and_grad = jax.jit(jax.value_and_grad(pg_l2_sq))
    for _ in range(15):
        loss_sq, grads = val_and_grad(bp)
        pg_err_hist.append(math.sqrt(float(loss_sq)))
        gnorm = jnp.sqrt(
            sum((jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads)), jnp.asarray(0.0))
        )
        step_lr = 0.08 / jnp.maximum(gnorm, 1.0)
        bp = jax.tree_util.tree_map(lambda w, g: w - step_lr * g, bp, grads)
    sol_pg_opt = prob_pg.solve(fx.SolverConfig(method="direct"), basis_params=bp)
    pg_err_hist.append(sol_pg_opt.l2_error(u_exact_fn))
    assert pg_err_hist[-1] < pg_err_hist[0]

    # Plot Figure 3
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), constrained_layout=True)

    # Fine curve evaluation via quadrature coordinates
    xq_np = np.asarray(sp_mock.geometry.x_q[..., 0]).ravel()
    ord_q = np.argsort(xq_np)
    phi_mock, _ = sp_mock.evaluate_trial_basis()
    u_e_nodal = sp_mock.extract_nodal_element_dofs(sol_mock.u_flat)
    u_e_full = jnp.concatenate([u_e_nodal, sol_mock.u_interior], axis=1)
    uq_mock = np.asarray(jnp.einsum("qn,enu->eq", phi_mock, u_e_full)).ravel()[ord_q]

    x_dense = np.linspace(0.0, 1.0, 250)
    axes[0].plot(
        x_dense,
        u_exact_fn(x_dense[:, None]),
        "k-",
        lw=2.2,
        label="Exact Solution",
    )
    axes[0].plot(
        mesh_p1.vertices[:, 0],
        np.asarray(sol_p1.u)[:, 0],
        "s--",
        color="#d62728",
        lw=1.6,
        label=f"Coarse P1 (L2={l2_p1:.2e})",
    )
    axes[0].plot(
        xq_np[ord_q],
        uq_mock,
        "o",
        ms=4.5,
        color="#1f77b4",
        label=f"Condensed MockLearnedBasis (L2={l2_mock:.2e} == P2)",
    )
    axes[0].set_title("(a) Static-Condensed MockLearnedBasis vs Coarse P1 & Exact P2")
    axes[0].set_xlabel("$x$")
    axes[0].set_ylabel("$u(x)$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].semilogy(
        range(len(pg_err_hist)),
        pg_err_hist,
        "o-",
        lw=2.0,
        color="#2ca02c",
        label="Petrov-Galerkin BubbleMLPBasis",
    )
    axes[1].axhline(l2_p1, ls="--", color="#d62728", label=f"Standard P1 ({l2_p1:.2e})")
    axes[1].axhline(l2_p2, ls=":", color="#1f77b4", label=f"Exact P2 ({l2_p2:.2e})")
    axes[1].set_title(r"(b) Differentiable Petrov-Galerkin Basis Training ($\mathrm{wrt='basis'}$)")
    axes[1].set_xlabel("Optimization Iteration")
    axes[1].set_ylabel(r"$L^2$ Solution Error $\|u_h - u_{\mathrm{ex}}\|_{L^2}$")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.savefig(FIG_DIR / "learned_basis_petrov_galerkin.png", dpi=200)
    plt.close(fig)

    return {
        "l2_p1": l2_p1,
        "l2_p2": l2_p2,
        "l2_mock_condensed": l2_mock,
        "mock_p2_abs_diff": p2_match_diff,
        "l2_pg_initial": pg_err_hist[0],
        "l2_pg_trained": pg_err_hist[-1],
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 76)
    print("Example 08: Heterogeneous Materials, ML Constitutive/Initializers, & Bases")
    print(f"JAX backend: {jax.default_backend()} | float64: {jax.config.jax_enable_x64}")
    print("=" * 76)

    m1 = run_part1_halpin_tsai_plate()
    print(
        f"[Part 1] Halpin-Tsai FGM Plate: E_x in [{m1['E_x_min']:.2f}, {m1['E_x_max']:.2f}] GPa | "
        f"max sigma_vM = {m1['vm_max']:.4f} GPa | AD vs FD rel_err = {m1['ad_rel_err']:.3e}"
    )

    m2 = run_part2_ml_constitutive_and_initializer()
    print(
        f"[Part 2] ML Constitutive & Initializers: MockML vs Hyperelastic rel_err = {m2['mock_vs_std_rel_err']:.3e} | "
        f"ICNN ||P(I)|| = {m2['icnn_zero_stress']:.2e} | "
        f"Newton iters: zero={m2['iters_zero']} -> MLP={m2['iters_mlp_init']} -> Surrogate={m2['iters_surrogate_init']}"
    )

    m3 = run_part3_learned_basis_petrov_galerkin()
    print(
        f"[Part 3] Learned Basis & Petrov-Galerkin: L2(P1)={m3['l2_p1']:.3e}, "
        f"L2(MockCondensed)={m3['l2_mock_condensed']:.3e} (|Mock - P2|={m3['mock_p2_abs_diff']:.2e}), "
        f"L2(PG trained): {m3['l2_pg_initial']:.3e} -> {m3['l2_pg_trained']:.3e}"
    )

    elapsed = time.perf_counter() - t0
    print(f"Saved figures to {FIG_DIR} | Total wall time: {elapsed:.2f} s")


if __name__ == "__main__":
    main()
