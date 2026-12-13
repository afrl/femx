"""Example 09: Composite Plasticity, Continuum Damage (Chennie Event-Resolved AD & Hashin/MLT), & Cohesive Delamination.

Demonstrates:
  1. ``fx.ChennieMatrixDamage`` event-resolved quadratic crossing-time AD
     (``event_resolved=True`` vs ``event_resolved=False``) achieving smooth,
     finite-difference-accurate multi-step sensitivities across damage onset.
  2. Off-axis unidirectional composite coupon comparing fiber-elastic
     ``fx.SunChenCompositePlasticity`` and intralaminar Hashin/MLT
     ``fx.CompositeContinuumDamage`` via ``Problem.solve_load_steps``.
  3. Zero-thickness cohesive zone delamination (``fx.insert_cohesive_interface``
     + ``fx.CohesiveInterface``) comparing ``fx.BilinearCohesiveLaw``,
     ``fx.ExponentialCohesiveLaw``, ``fx.TrapezoidalCohesiveLaw``, and
     ``fx.MockMLTractionSeparationLaw``.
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
    cmap: str = "magma",
    edgecolor: str = "#333333",
    linewidth: float = 0.3,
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
# Part 1: Chennie Event-Resolved Continuum Damage & Multi-Step AD Consistency
# ---------------------------------------------------------------------------


def run_part1_chennie_event_resolved_ad() -> dict[str, float]:
    n_steps = 30
    dt = 10.0 / n_steps
    dmg_resolved = fx.ChennieMatrixDamage(
        dim=2, formulation="plane_strain", dt=dt, event_resolved=True
    )
    dmg_plain = fx.ChennieMatrixDamage(
        dim=2, formulation="plane_strain", dt=dt, event_resolved=False
    )

    t_grid = jnp.linspace(1.0 / n_steps, 1.0, n_steps, dtype=jnp.float64)
    eps_max = 0.081
    eps_path = jnp.zeros((n_steps, 2, 2), dtype=jnp.float64)
    eps_path = eps_path.at[:, 0, 0].set(eps_max * t_grid)
    eps_path = eps_path.at[:, 1, 1].set(-0.39 * eps_max * t_grid)
    eps_path = eps_path.at[:, 0, 1].set(0.25 * eps_max * t_grid)
    eps_path = eps_path.at[:, 1, 0].set(0.25 * eps_max * t_grid)

    base_p = dmg_resolved.default_params()
    eps_t0 = base_p["eps_t"]

    @jax.jit
    def traj_sig11_res(eps_t_val: jax.Array) -> jax.Array:
        sig_hist, _ = dmg_resolved.rollout_strain_path(eps_path, {**base_p, "eps_t": eps_t_val})
        return sig_hist[:, 0, 0]

    @jax.jit
    def traj_sig11_plain(eps_t_val: jax.Array) -> jax.Array:
        sig_hist, _ = dmg_plain.rollout_strain_path(eps_path, {**base_p, "eps_t": eps_t_val})
        return sig_hist[:, 0, 0]

    sig_hist_res, st_hist_res = dmg_resolved.rollout_strain_path(eps_path, base_p)

    ad_res_arr = np.asarray(jax.jit(jax.jacfwd(traj_sig11_res))(eps_t0))
    ad_plain_arr = np.asarray(jax.jit(jax.jacfwd(traj_sig11_plain))(eps_t0))

    h_fd = 1.0e-6
    fd_res_arr = np.asarray(
        (traj_sig11_res(eps_t0 + h_fd) - traj_sig11_res(eps_t0 - h_fd)) / (2.0 * h_fd)
    )

    rel_err_resolved = float(
        np.linalg.norm(ad_res_arr - fd_res_arr) / np.linalg.norm(fd_res_arr)
    )
    rel_err_plain = float(
        np.linalg.norm(ad_plain_arr - fd_res_arr) / np.linalg.norm(fd_res_arr)
    )
    assert rel_err_resolved < 1e-5, f"Expected resolved AD error < 1e-5, got {rel_err_resolved:.3e}"
    assert rel_err_plain > 0.99  # Unsmoothed cond misses threshold-onset sensitivity completely!

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), constrained_layout=True)

    eps11_pct = 100.0 * np.asarray(eps_path[:, 0, 0])
    axes[0].plot(
        eps11_pct,
        np.asarray(sig_hist_res[:, 0, 0]),
        "-",
        lw=2.3,
        color="#1f77b4",
        label=r"Damaged $\sigma_{11}$ [MPa]",
    )
    ax0_r = axes[0].twinx()
    ax0_r.plot(
        eps11_pct,
        np.asarray(st_hist_res["d"]),
        "--",
        lw=2.0,
        color="#d62728",
        label=r"Viscous Damage $d$",
    )
    axes[0].set_title("(a) Chennie Epoxy Matrix Coupled Plasticity-Damage")
    axes[0].set_xlabel(r"Axial Strain $\varepsilon_{11}$ [%]")
    axes[0].set_ylabel(r"Axial Stress $\sigma_{11}$ [MPa]", color="#1f77b4")
    ax0_r.set_ylabel(r"Scalar Damage $d \in [0, 1)$", color="#d62728")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        eps11_pct,
        fd_res_arr,
        "k-",
        lw=2.4,
        label="Central Finite Difference Reference",
    )
    axes[1].plot(
        eps11_pct,
        ad_res_arr,
        "o--",
        ms=4.5,
        lw=1.8,
        color="#2ca02c",
        label=f"Event-Resolved AD (rel err={rel_err_resolved:.2e})",
    )
    axes[1].plot(
        eps11_pct,
        ad_plain_arr,
        "s:",
        ms=4.0,
        lw=1.6,
        color="#d62728",
        alpha=0.9,
        label=f"Unsmoothed Cond AD (0 sensitivity, err={rel_err_plain:.2f})",
    )
    axes[1].set_title(r"(b) Trajectory Sensitivity $\partial \sigma_{11}(t) / \partial \varepsilon_t$")
    axes[1].set_xlabel(r"Axial Strain $\varepsilon_{11}$ [%]")
    axes[1].set_ylabel(r"$\partial \sigma_{11}(t) / \partial \varepsilon_t$ [MPa]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.savefig(FIG_DIR / "chennie_event_resolved_ad.png", dpi=200)
    plt.close(fig)

    return {
        "peak_stress_mpa": float(np.max(np.asarray(sig_hist_res[:, 0, 0]))),
        "final_damage": float(st_hist_res["d"][-1]),
        "rel_err_resolved": rel_err_resolved,
        "rel_err_plain": rel_err_plain,
    }


# ---------------------------------------------------------------------------
# Part 2: Off-Axis Composite Plasticity vs Intralaminar Hashin/MLT Damage
# ---------------------------------------------------------------------------


def run_part2_composite_plasticity_and_ply_damage() -> dict[str, float]:
    L, H = 20.0, 8.0
    mesh = fx.rectangle_quad(10, 4, bounds=((0.0, L), (0.0, H)), degree=1)
    # Mild geometric waist at mid-span (x = L/2) to localize off-axis ply damage/plasticity smoothly
    verts = mesh.vertices.copy()
    waist = 1.0 - 0.10 * np.exp(-(((verts[:, 0] - 0.5 * L) / (0.22 * L)) ** 2))
    verts[:, 1] = 0.5 * H + (verts[:, 1] - 0.5 * H) * waist
    mesh = fx.Mesh(vertices=verts, cells=mesh.cells, cell_type=mesh.cell_type, degree=1)
    space = fx.FunctionSpace(mesh, n_components=2)

    # Carbon/Epoxy 35-deg off-axis lamina (MPa, mm, N/mm)
    sc_phys = fx.SunChenCompositePlasticity(
        E_x=135e3,
        E_y=9.5e3,
        nu_xy=0.30,
        G_xy=5.2e3,
        sigma_y0=65.0,
        H_iso=2.2e3,
        a_66=1.8,
        angle_deg=35.0,
        dim=2,
    )
    ccd_phys = fx.CompositeContinuumDamage(
        E_x=135e3,
        E_y=9.5e3,
        nu_xy=0.30,
        G_xy=5.2e3,
        X_t=1800.0,
        X_c=1400.0,
        Y_t=55.0,
        Y_c=180.0,
        S_12=75.0,
        G_f1t=90.0,
        G_f1c=75.0,
        G_f2t=4.5,
        G_f2c=7.0,
        l_char=2.0,
        eta_visc=0.35,
        dt=0.1,
        angle_deg=35.0,
        dim=2,
    )

    sigma_app = 120.0
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]),
    ]
    nbcs = [
        fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 0], L), value=[sigma_app, 0.0]),
    ]
    scales = np.linspace(0.25, 1.0, 6)
    cfg = fx.SolverConfig(method="direct", nonlinear_max_iter=30, nonlinear_rtol=1e-8, nonlinear_atol=1e-8)

    prob_sc = fx.Problem(space, sc_phys, dirichlet_bcs=bcs, neumann_bcs=nbcs)
    sols_sc = prob_sc.solve_load_steps(scales, cfg)
    assert all(bool(s.solver_info.converged) for s in sols_sc)

    prob_ccd = fx.Problem(space, ccd_phys, dirichlet_bcs=bcs, neumann_bcs=nbcs)
    sols_ccd = prob_ccd.solve_load_steps(scales, cfg)
    assert all(bool(s.solver_info.converged) for s in sols_ccd)

    right_nodes = mesh.locate_vertices(lambda x: np.isclose(x[:, 0], L))
    ux_sc = np.asarray([float(np.mean(np.asarray(s.u)[right_nodes, 0])) for s in sols_sc])
    ux_ccd = np.asarray([float(np.mean(np.asarray(s.u)[right_nodes, 0])) for s in sols_ccd])
    f_applied_kn = 1e-3 * scales * sigma_app * H

    ep_sc = sols_sc[-1].compute_derived("equivalent_plastic_strain")
    md_ccd = sols_ccd[-1].compute_derived("matrix_damage")
    sd_ccd = sols_ccd[-1].compute_derived("shear_damage")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2), constrained_layout=True)

    axes[0].plot(ux_sc, f_applied_kn, "o-", lw=2.2, color="#1f77b4", label="Sun-Chen Plasticity (35°)")
    axes[0].plot(ux_ccd, f_applied_kn, "s-", lw=2.2, color="#d62728", label="Hashin/MLT Ply Damage (35°)")
    axes[0].set_title("(a) Off-Axis Waisted Coupon Load–Extension Curve")
    axes[0].set_xlabel(r"Mean End Extension $\bar{u}_x$ [mm]")
    axes[0].set_ylabel("Applied Axial Load [kN/mm]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    def_sc = mesh.vertices + 8.0 * np.asarray(sols_sc[-1].u)
    pc1 = _plot_quad_scalar(axes[1], def_sc, mesh.cells, 100.0 * ep_sc.cell_values, cmap="viridis")
    fig.colorbar(pc1, ax=axes[1], shrink=0.82, label=r"$\bar{\varepsilon}^p$ [%]")
    axes[1].set_title(r"(b) Sun-Chen Plastic Strain ($8\times$ Deformed)")
    axes[1].set_xlabel("$x$ [mm]")
    axes[1].set_ylabel("$y$ [mm]")

    def_ccd = mesh.vertices + 8.0 * np.asarray(sols_ccd[-1].u)
    pc2 = _plot_quad_scalar(axes[2], def_ccd, mesh.cells, md_ccd.cell_values, cmap="inferno")
    fig.colorbar(pc2, ax=axes[2], shrink=0.82, label=r"Matrix Damage $d_2$")
    axes[2].set_title(r"(c) Hashin/MLT Matrix Damage ($8\times$ Deformed)")
    axes[2].set_xlabel("$x$ [mm]")
    axes[2].set_ylabel("$y$ [mm]")

    fig.savefig(FIG_DIR / "composite_plasticity_and_ply_damage.png", dpi=200)
    plt.close(fig)

    return {
        "max_epbar_pct": float(100.0 * np.max(ep_sc.cell_values)),
        "max_matrix_damage": float(np.max(md_ccd.cell_values)),
        "max_shear_damage": float(np.max(sd_ccd.cell_values)),
        "ux_sc_mm": float(ux_sc[-1]),
        "ux_ccd_mm": float(ux_ccd[-1]),
    }


# ---------------------------------------------------------------------------
# Part 3: Cohesive Zone Delamination (Standard & Mock-ML TSLs)
# ---------------------------------------------------------------------------


def run_part3_cohesive_delamination() -> dict[str, float]:
    # 1. Constitutive & Interface Patch Comparison across all 4 TSL families
    G_target = 0.40  # N/mm
    sigma_peak = 30.0  # MPa

    law_bilin = fx.BilinearCohesiveLaw(
        K_n=2.0e4, K_t=2.0e4, sigma_max=sigma_peak, tau_max=45.0, G_Ic=G_target, G_IIc=0.80, dim=2
    )
    law_exp = fx.ExponentialCohesiveLaw.from_fracture_energy(
        sigma_c=sigma_peak, G_c=G_target, beta=1.0, dim=2, irreversible=False
    )
    law_trap = fx.TrapezoidalCohesiveLaw(
        sigma_max=sigma_peak,
        tau_max=45.0,
        delta_1=0.002,
        delta_2=0.010,
        delta_f=2.0 * G_target / sigma_peak - 0.010 + 0.002,
        smooth_eps=1e-4,
        dim=2,
    )
    law_mock_ml = fx.MockMLTractionSeparationLaw.from_exponential(
        sigma_c=sigma_peak,
        delta_c=G_target / (math.e * sigma_peak),
        beta=1.0,
        dim=2,
        irreversible=False,
    )

    # 1. Mode-I Traction-Separation Curves & Fracture Energy Verification across all 4 TSLs
    dn_grid = jnp.linspace(0.0, 0.040, 160, dtype=jnp.float64)
    delta_grid = jnp.stack([dn_grid, jnp.zeros_like(dn_grid)], axis=-1)[:, None, :]  # (160, 1, 2)

    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for label, law in (
        ("Bilinear (BK)", law_bilin),
        ("Exponential", law_exp),
        ("Trapezoidal", law_trap),
        ("MockML (Exp)", law_mock_ml),
    ):
        st_cur = law.init_state(1, 1) if law.is_stateful else None
        tn_vals = []
        for k in range(delta_grid.shape[0]):
            t_loc, st_cur = law.evaluate(delta_grid[k : k + 1], st_cur)
            tn_vals.append(float(t_loc[0, 0, 0]))
        curves[label] = (np.asarray(dn_grid), np.asarray(tn_vals))

    g_bilin_num = float(np.trapezoid(curves["Bilinear (BK)"][1], curves["Bilinear (BK)"][0]))
    assert abs(g_bilin_num - G_target) / G_target < 0.02

    # 2. End-to-end split-mesh FEA verification: MockMLTractionSeparationLaw vs ExponentialCohesiveLaw
    base_mesh = fx.rectangle_quad(4, 2, bounds=((0.0, 4.0), (0.0, 2.0)), degree=1)
    tagged_mesh = base_mesh.with_regions(
        {"bottom_ply": lambda c: c[:, 1] < 1.0, "top_ply": lambda c: c[:, 1] >= 1.0}
    )
    split_mesh, iface_cells = fx.insert_cohesive_interface(tagged_mesh, "bottom_ply", "top_ply")

    space = fx.FunctionSpace(split_mesh, n_components=2)
    bulk_phys = fx.LinearElasticity(E=70e3, nu=0.30, dim=2, formulation="plane_strain")

    u_open_patch = 0.008
    bot_nodes = split_mesh.locate_vertices(lambda x: np.isclose(x[:, 1], 0.0))
    top_nodes = split_mesh.locate_vertices(lambda x: np.isclose(x[:, 1], 2.0))
    bcs = [
        fx.DirichletBC(bot_nodes, [0.0, 0.0]),
        fx.DirichletBC(top_nodes, 0.0, component=0),
        fx.DirichletBC(top_nodes, u_open_patch, component=1),
    ]
    cfg_coh = fx.SolverConfig(method="direct", nonlinear_max_iter=30, nonlinear_rtol=1e-10, nonlinear_atol=1e-10)

    coh_exp = fx.CohesiveInterface(split_mesh, iface_cells, law_exp, quadrature_scheme="lobatto")
    sol_exp_end = fx.Problem(space, bulk_phys, dirichlet_bcs=bcs, contributions=[coh_exp]).solve(cfg_coh)

    coh_ml = fx.CohesiveInterface(split_mesh, iface_cells, law_mock_ml, quadrature_scheme="lobatto")
    sol_ml_end = fx.Problem(space, bulk_phys, dirichlet_bcs=bcs, contributions=[coh_ml]).solve(cfg_coh)

    mock_tsl_err = float(
        jnp.linalg.norm(sol_ml_end.u_flat - sol_exp_end.u_flat)
        / jnp.linalg.norm(sol_exp_end.u_flat)
    )
    assert mock_tsl_err < 1e-11, f"Expected MockML TSL match < 1e-11, got {mock_tsl_err:.3e}"

    # Also solve an asymmetric Double Cantilever Beam (DCB) peeling visual on split_mesh
    dcb_base = fx.rectangle_quad(14, 4, bounds=((0.0, 14.0), (0.0, 2.0)), degree=1)
    dcb_tagged = dcb_base.with_regions(
        {"bot_arm": lambda c: c[:, 1] < 1.0, "top_arm": lambda c: c[:, 1] >= 1.0}
    )
    dcb_split, dcb_iface_all = fx.insert_cohesive_interface(dcb_tagged, "bot_arm", "top_arm")
    # Leave an initial pre-crack on x in [0, 3.0] by bonding only x >= 3.0
    xm_iface = np.mean(dcb_split.vertices[dcb_iface_all[:, :2], 0], axis=1)
    dcb_bonded = dcb_iface_all[xm_iface >= 3.0]

    sp_dcb = fx.FunctionSpace(dcb_split, n_components=2)
    coh_dcb = fx.CohesiveInterface(
        dcb_split,
        dcb_bonded,
        fx.ExponentialCohesiveLaw(sigma_c=18.0, delta_c=0.025, dim=2, irreversible=True),
    )
    right_clamp = fx.DirichletBC.from_predicate(
        dcb_split, lambda x: np.isclose(x[:, 0], 14.0), value=[0.0, 0.0]
    )
    bot_tip = dcb_split.locate_vertices(
        lambda x: np.isclose(x[:, 0], 0.0) & (x[:, 1] <= 1.0) & np.isclose(x[:, 1], 0.0)
    )
    top_tip = dcb_split.locate_vertices(
        lambda x: np.isclose(x[:, 0], 0.0) & (x[:, 1] >= 1.0) & np.isclose(x[:, 1], 2.0)
    )
    dcb_bcs = [
        right_clamp,
        fx.DirichletBC(bot_tip, -0.22, component=1),
        fx.DirichletBC(top_tip, +0.22, component=1),
    ]
    prob_dcb = fx.Problem(
        sp_dcb,
        fx.LinearElasticity(E=50e3, nu=0.30, dim=2, formulation="plane_strain"),
        dirichlet_bcs=dcb_bcs,
        contributions=[coh_dcb],
    )
    sol_dcb = prob_dcb.solve(cfg_coh)
    assert bool(sol_dcb.solver_info.converged)
    vm_dcb = sol_dcb.compute_derived("von_mises")
    flds_dcb = coh_dcb.evaluate_fields(sol_dcb.u_flat, state=sol_dcb.contrib_states[0])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.3), constrained_layout=True)

    styles = {
        "Bilinear (BK)": ("-", "#1f77b4", 2.3),
        "Trapezoidal": ("-.", "#2ca02c", 2.2),
        "Exponential": ("-", "#ff7f0e", 2.5),
        "MockML (Exp)": ("o", "#9467bd", 1.5),
    }
    for label, (dn_c, tn_c) in curves.items():
        ls, col, lw = styles[label]
        if ls == "o":
            axes[0].plot(dn_c[::6], tn_c[::6], "o", ms=5, color=col, label=f"{label} (err={mock_tsl_err:.1e})")
        else:
            axes[0].plot(dn_c, tn_c, ls, lw=lw, color=col, label=label)
    axes[0].set_title(r"(a) Mode-I Delamination Response ($G_{Ic} = 0.40\ \mathrm{N/mm}$)")
    axes[0].set_xlabel(r"Interface Normal Opening $\delta_n$ [mm]")
    axes[0].set_ylabel(r"Cohesive Normal Traction $t_n$ [MPa]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    def_dcb = dcb_split.vertices + 3.0 * np.asarray(sol_dcb.u)
    pc1 = _plot_quad_scalar(axes[1], def_dcb, dcb_split.cells, vm_dcb.cell_values, cmap="plasma")
    fig.colorbar(pc1, ax=axes[1], shrink=0.82, label=r"$\sigma_{\mathrm{vM}}$ [MPa]")
    axes[1].set_title(r"(b) Double Cantilever Beam Delamination ($3\times$ Deformed)")
    axes[1].set_xlabel("$x$ [mm]")
    axes[1].set_ylabel("$y$ [mm]")

    fig.savefig(FIG_DIR / "cohesive_zone_delamination.png", dpi=200)
    plt.close(fig)

    return {
        "mock_tsl_rel_err": mock_tsl_err,
        "g_bilin_num": g_bilin_num,
        "dcb_max_tn_mpa": float(jnp.max(flds_dcb["traction_local"][..., 0])),
        "dcb_max_opening_mm": float(jnp.max(flds_dcb["delta_local"][..., 0])),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 76)
    print("Example 09: Composite Plasticity, Continuum Damage, & Cohesive Delamination")
    print(f"JAX backend: {jax.default_backend()} | float64: {jax.config.jax_enable_x64}")
    print("=" * 76)

    m1 = run_part1_chennie_event_resolved_ad()
    print(
        f"[Part 1] Chennie Matrix Damage: peak sigma_11={m1['peak_stress_mpa']:.2f} MPa, "
        f"final d={m1['final_damage']:.4f} | "
        f"Resolved AD vs FD rel_err={m1['rel_err_resolved']:.3e} (Plain={m1['rel_err_plain']:.3e})"
    )

    m2 = run_part2_composite_plasticity_and_ply_damage()
    print(
        f"[Part 2] 35-deg Off-Axis Composite: Sun-Chen max epbar={m2['max_epbar_pct']:.3f}%, "
        f"Hashin/MLT max matrix_damage={m2['max_matrix_damage']:.3f}, "
        f"shear_damage={m2['max_shear_damage']:.3f}"
    )

    m3 = run_part3_cohesive_delamination()
    print(
        f"[Part 3] Cohesive Delamination: MockML vs Exponential rel_err={m3['mock_tsl_rel_err']:.3e} | "
        f"Bilinear dissipated G={m3['g_bilin_num']:.4f} N/mm | "
        f"DCB max t_n={m3['dcb_max_tn_mpa']:.2f} MPa, max delta_n={m3['dcb_max_opening_mm']:.4f} mm"
    )

    elapsed = time.perf_counter() - t0
    print(f"Saved figures to {FIG_DIR} | Total wall time: {elapsed:.2f} s")


if __name__ == "__main__":
    main()
