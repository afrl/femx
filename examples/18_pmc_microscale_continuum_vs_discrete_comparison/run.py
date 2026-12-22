"""Example 18: Microscale Continuum Damage-Plasticity vs. Discrete Cohesive XFEM in a PMC RVE.

Executes a matched 2D plane-strain carbon/epoxy Polymer Matrix Composite (PMC)
microscale RVE simulation using crack-band-calibrated ``ChennieMatrixDamage``
(coupled Raghava pressure-sensitive epoxy damage + Ramberg-Osgood plasticity +
quadratic crossing-time event resolution) and performs a quantitative head-to-head
comparison against Example 17's discrete cohesive XFEM + Raghava plasticity model.

Matched Physical Setup (Consistent ``[MPa, um, uN]`` Units):
  - Unit cell ``[0, 10.0 um]^2``, carbon fiber ``R_f = 3.78 um`` (``V_f ~ 0.45``)
  - Carbon fiber: ``E_f = 230,000 MPa, nu_f = 0.22`` (plane strain)
  - Epoxy matrix: ``E_m = 3,500 MPa, nu_m = 0.35, sigmay_t = 65 MPa, sigmay_c = 95 MPa``
  - Initiation strength ``sigma_0 = 55.0 MPa`` & fracture energy ``G_c = 5.0 MPa*um``
  - Macroscopic transverse tension ``eps_xx in [0, 0.030]``
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

import femx as fx
from femx.fem.bcs import DirichletBC
from femx.physics import ChennieMatrixDamage, LinearElasticity, RegionPhysics
from femx.problem import Problem, SolverConfig

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
DEFAULT_FIG_DIR = HERE / "figures"
EX17_DIR = HERE.parent / "17_pmc_microscale_discrete_damage_plasticity"


def _load_ex17_module():
    ex17_run = EX17_DIR / "run.py"
    spec = importlib.util.spec_from_file_location("ex17_pmc_discrete", ex17_run)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load Example 17 module from {ex17_run}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ex17_pmc_discrete"] = mod
    spec.loader.exec_module(mod)
    return mod


def calibrate_chennie_crack_band_B(
    E_m: float,
    nu_m: float,
    sigma_0: float,
    G_c: float,
    h_band: float,
    A: float = 0.98,
) -> tuple[float, float, float]:
    """Solve Bažant's crack-band energy balance for ``(C_11, eps_t, B_cal)``.

    Under uniaxial strain ``e_11 >= 0`` in plane strain:
      ``C_11 = E_m * (1 - nu_m) / ((1 + nu_m) * (1 - 2 * nu_m))``
      ``eps_t = sigma_0 / C_11``
      ``g_f = G_c / h_band = 0.5 * sigma_0 * eps_t + A * (sigma_0 / (B * sqrt(C_11)) + 1 / B^2)``
    """
    C_11 = E_m * (1.0 - nu_m) / ((1.0 + nu_m) * (1.0 - 2.0 * nu_m))
    eps_t = sigma_0 / C_11
    g_f = G_c / h_band
    g_el = 0.5 * sigma_0 * eps_t
    if g_f <= g_el:
        raise ValueError(
            f"Element band width h_band={h_band:.4f} um exceeds snap-back limit "
            f"2*C_11*G_c/sigma_0^2={2.0*C_11*G_c/(sigma_0*sigma_0):.4f} um."
        )
    # Quadratic in x = 1 / B > 0: A * x^2 + b_c * x + (g_el - g_f) = 0
    b_c = A * sigma_0 / math.sqrt(C_11)
    c_c = g_el - g_f
    x_root = (-b_c + math.sqrt(b_c * b_c - 4.0 * A * c_c)) / (2.0 * A)
    B_cal = 1.0 / x_root
    return C_11, eps_t, B_cal


def _plane_strain_compliance_energy(
    sig_voigt: np.ndarray, E_m: float, nu_m: float
) -> np.ndarray:
    """Compute undamaged effective elastic energy density ``0.5 * sig_tilde : C_0^{-1} : sig_tilde``."""
    # Inverse of plane-strain Voigt C_0 [[c11, c12, 0], [c12, c11, 0], [0, 0, G]]:
    s11 = (1.0 - nu_m * nu_m) / E_m
    s12 = -nu_m * (1.0 + nu_m) / E_m
    s66 = 2.0 * (1.0 + nu_m) / E_m
    t0, t1, t2 = sig_voigt[..., 0], sig_voigt[..., 1], sig_voigt[..., 2]
    return 0.5 * (s11 * (t0 * t0 + t1 * t1) + 2.0 * s12 * t0 * t1 + s66 * t2 * t2)


def run_pmc_continuum_simulation(
    *,
    mesh: fx.Mesh | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the matched 2D microscale PMC continuum damage-plasticity RVE simulation."""
    t0 = time.perf_counter()
    ex17 = _load_ex17_module()

    L = 10.0
    R_f = 3.78
    E_f, nu_f = 230_000.0, 0.22
    E_m, nu_m = 3_500.0, 0.35
    sigmay_t, sigmay_c = 65.0, 95.0
    sigma_0 = 55.0
    G_c = 5.0
    A_dmg = 0.98

    if mesh is None:
        mesh = ex17.build_pmc_rve_mesh(L=L, R_f=R_f, m_side=4, n_in=1, n_out=2, cell_type="quad")

    space = fx.FunctionSpace(mesh, n_components=2)
    verts_np = np.asarray(mesh.vertices, dtype=np.float64)
    jxw_all = np.asarray(space.geometry.JxW, dtype=np.float64)
    cell_areas = np.sum(jxw_all, axis=1)

    mat_mask = np.asarray(mesh.cell_tags == 2, dtype=bool)
    fib_mask = np.asarray(mesh.cell_tags == 1, dtype=bool)
    mat_cells = mesh.cells[mat_mask]
    mat_coords = verts_np[mat_cells]
    mat_centroids = np.mean(mat_coords, axis=1)

    # True directional band width Delta_x in the outer tensile matrix ligament (x > 9.20 um):
    lig_col_mask = mat_centroids[:, 0] > 9.20
    lig_spans_y = np.max(mat_coords[lig_col_mask, :, 1], axis=1) - np.min(
        mat_coords[lig_col_mask, :, 1], axis=1
    )
    h_band = float(np.mean(cell_areas[mat_mask][lig_col_mask] / lig_spans_y))

    C_11, eps_t_cal, B_cal = calibrate_chennie_crack_band_B(
        E_m=E_m, nu_m=nu_m, sigma_0=sigma_0, G_c=G_c, h_band=h_band, A=A_dmg
    )
    eps_c_cal = (sigmay_c / sigmay_t) * eps_t_cal * 2.5

    # Deterministic flaw trigger at the exact pre-existing flaw site of Example 17 (x > 9.20, y >= 7.5):
    n_mat = int(np.sum(mat_mask))
    eps_t_field = np.full((n_mat,), eps_t_cal, dtype=np.float64)
    flaw_trigger = lig_col_mask & (mat_centroids[:, 1] >= 7.50)
    eps_t_field[flaw_trigger] = 0.80 * eps_t_cal

    fiber_phys = LinearElasticity(E=E_f, nu=nu_f, dim=2, formulation="plane_strain")
    matrix_cdm = ChennieMatrixDamage(
        E=E_m,
        nu=nu_m,
        A=A_dmg,
        B=B_cal,
        mu_visc=80.0,
        eps_c=eps_c_cal,
        eps_t=jnp.asarray(eps_t_field, dtype=jnp.float64),
        sigmay_c=sigmay_c,
        sigmay_t=sigmay_t,
        H_ro=8_000.0,
        n_ro=8.0,
        dt=0.05,
        max_damage=0.992,
        dim=2,
        formulation="plane_strain",
        event_resolved=True,
    )
    physics = RegionPhysics(mesh, {"fiber": fiber_phys, "matrix": matrix_cdm})

    bcs = [
        DirichletBC.from_predicate(
            mesh, lambda x: np.isclose(x[:, 0], 0.0), value=0.0, component=0
        ),
        DirichletBC.from_predicate(
            mesh, lambda x: np.isclose(x[:, 1], 0.0), value=0.0, component=1),
        DirichletBC.from_predicate(
            mesh, lambda x: np.isclose(x[:, 0], L), value=1.0, component=0
        ),
    ]
    problem = Problem(space, physics, dirichlet_bcs=bcs)
    solver = SolverConfig(
        method="cg",
        preconditioner="block_jacobi",
        rtol=1.0e-10,
        atol=1.0e-12,
        nonlinear_max_iter=20,
        nonlinear_rtol=1.0e-8,
        nonlinear_atol=1.0e-10,
        line_search=True,
    )

    eps_schedule = np.linspace(0.0010, 0.0300, 24, dtype=np.float64)
    u_cur = space.zeros()
    st_cur = problem.init_state()
    right_node_mask = np.isclose(verts_np[:, 0], L, atol=1e-9)
    dphi_np = np.asarray(space.geometry.dphi_dx, dtype=np.float64)

    history_rows: list[dict[str, Any]] = []
    w_ext_cum = 0.0
    d_dmg_cum = 0.0
    d_plast_cum = 0.0
    prev_eps = 0.0
    prev_sxx = 0.0
    prev_psi_e = 0.0
    prev_d_mat = np.zeros((n_mat, jxw_all.shape[1]), dtype=np.float64)
    total_newton_iters = 0
    tot_area = float(np.sum(jxw_all))
    mat_jxw = jxw_all[mat_mask]
    fib_jxw = jxw_all[fib_mask]

    last_sol: fx.Solution | None = None
    for k, eps_bar in enumerate(eps_schedule):
        dvals = [
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(float(eps_bar * L), dtype=jnp.float64),
        ]
        sol = problem.solve(solver, u0=u_cur, state=st_cur, dirichlet_values=dvals)
        assert bool(sol.solver_info.converged), f"Continuum step {k} did not converge."
        u_cur = sol.u_flat
        st_cur = sol.state
        last_sol = sol

        sig_fo = sol.compute_derived("stress")
        eps_fo = sol.compute_derived("strain")
        sig_np = np.asarray(sig_fo.quadrature_values, dtype=np.float64)
        eps_np = np.asarray(eps_fo.quadrature_values, dtype=np.float64)

        sxx = float(np.sum(sig_np[..., 0, 0] * jxw_all) / tot_area)
        rx_ea = np.einsum("eqd,eqad,eq->ea", sig_np[..., 0, :], dphi_np, jxw_all)
        rxn_sxx = float(np.sum(rx_ea[right_node_mask[mesh.cells]]) / L)

        # Exact elastic & damage thermodynamics:
        psi_fib = float(
            0.5 * np.sum(sig_np[fib_mask] * eps_np[fib_mask] * fib_jxw[:, :, None, None])
        )
        mat_st = st_cur["matrix"]
        d_mat = np.asarray(mat_st["d"], dtype=np.float64)
        sig_tilde_v = np.asarray(mat_st["stress_prev"], dtype=np.float64)
        psi0_mat = _plane_strain_compliance_energy(sig_tilde_v, E_m, nu_m)
        psi_mat = float(np.sum((1.0 - d_mat) * psi0_mat * mat_jxw))
        psi_tot = psi_fib + psi_mat

        dw_ext = 0.5 * (prev_sxx + sxx) * (float(eps_bar) - prev_eps) * tot_area
        w_ext_cum += dw_ext

        dd_mat = np.maximum(0.0, d_mat - prev_d_mat)
        d_dmg_inc = float(np.sum(psi0_mat * dd_mat * mat_jxw))
        d_dmg_cum += d_dmg_inc

        d_psi = psi_tot - prev_psi_e
        d_plast_inc = max(0.0, dw_ext - d_psi - d_dmg_inc)
        d_plast_cum += d_plast_inc

        prev_eps = float(eps_bar)
        prev_sxx = sxx
        prev_psi_e = psi_tot
        prev_d_mat = d_mat.copy()

        n_it = int(sol.solver_info.iterations)
        total_newton_iters += n_it
        dmg_area = float(np.sum((d_mat >= 0.50) * mat_jxw))

        history_rows.append(
            {
                "step": k,
                "eps_xx": float(eps_bar),
                "sigma_xx_mpa": sxx,
                "reaction_sigma_xx_mpa": rxn_sxx,
                "max_damage": float(np.max(d_mat)),
                "damaged_area_um2": dmg_area,
                "effective_band_length_um": dmg_area / h_band,
                "psi_elastic": psi_tot,
                "dissipation_damage": d_dmg_cum,
                "dissipation_plastic": d_plast_cum,
                "external_work": w_ext_cum,
                "n_dofs": int(space.n_dofs),
                "newton_iters": n_it,
            }
        )

    assert last_sol is not None
    # Extract equatorial profile near y == 5.0 um for direct comparison with Example 17:
    xq_np = np.asarray(space.geometry.x_q, dtype=np.float64)
    uq_np = np.asarray(last_sol._quadrature_primary_fields_batches()[0][0], dtype=np.float64)
    sig_fin = np.asarray(last_sol.compute_derived("stress").quadrature_values, dtype=np.float64)
    dmg_full_q = np.zeros(xq_np.shape[:2], dtype=np.float64)
    dmg_full_q[mat_mask] = np.asarray(last_sol.state["matrix"]["d"], dtype=np.float64)

    eq_mask = np.abs(xq_np[..., 1] - 5.0) <= 1.25
    ord_x = np.argsort(xq_np[..., 0][eq_mask])
    prof_x = xq_np[..., 0][eq_mask][ord_x]
    prof_ux = uq_np[..., 0][eq_mask][ord_x]
    prof_sxx = sig_fin[..., 0, 0][eq_mask][ord_x]
    prof_dmg = dmg_full_q[eq_mask][ord_x]

    cell_dmg = np.sum(dmg_full_q * jxw_all, axis=1) / cell_areas
    cell_sxx = np.asarray(last_sol.compute_derived("stress").cell_values[:, 0, 0], dtype=np.float64)
    u_nodal = np.asarray(last_sol.u, dtype=np.float64)

    sxx_arr = np.array([r["sigma_xx_mpa"] for r in history_rows])
    eps_arr = np.array([r["eps_xx"] for r in history_rows])
    peak_idx = int(np.argmax(sxx_arr))
    E_T_init = float(sxx_arr[0] / eps_arr[0])
    wall_s = time.perf_counter() - t0

    return {
        "model": "continuum_chennie_crack_band_damage_plasticity",
        "L_um": L,
        "R_f_um": R_f,
        "V_f_mesh": float(np.sum(fib_jxw) / tot_area),
        "n_cells": int(mesh.n_cells),
        "n_dofs": int(space.n_dofs),
        "h_band_um": h_band,
        "C_11_mpa": C_11,
        "eps_t_cal": eps_t_cal,
        "B_cal": B_cal,
        "G_c_mpa_um": G_c,
        "E_T_initial_mpa": E_T_init,
        "peak_sigma_xx_mpa": float(sxx_arr[peak_idx]),
        "eps_at_peak": float(eps_arr[peak_idx]),
        "final_sigma_xx_mpa": float(sxx_arr[-1]),
        "max_damage": float(history_rows[-1]["max_damage"]),
        "final_damaged_area_um2": float(history_rows[-1]["damaged_area_um2"]),
        "final_psi_elastic": float(history_rows[-1]["psi_elastic"]),
        "final_dissipation_plastic": float(history_rows[-1]["dissipation_plastic"]),
        "final_dissipation_damage": float(history_rows[-1]["dissipation_damage"]),
        "final_external_work": float(history_rows[-1]["external_work"]),
        "total_newton_iters": total_newton_iters,
        "wall_time_s": wall_s,
        "history": history_rows,
        "equatorial_profile": {
            "x_um": prof_x.tolist(),
            "u_x_um": prof_ux.tolist(),
            "sigma_xx_mpa": prof_sxx.tolist(),
            "damage": prof_dmg.tolist(),
        },
        "_plot_arrays": {
            "mesh": mesh,
            "cell_dmg": cell_dmg,
            "cell_sxx": cell_sxx,
            "u_nodal": u_nodal,
        },
    }


def run_pmc_comparison(
    *,
    recompute_discrete: bool = False,
    fig_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run continuum PMC RVE and compare quantitatively against Example 17 discrete RVE."""
    out_dir = DEFAULT_FIG_DIR if fig_dir is None else Path(fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ex17 = _load_ex17_module()

    disc_json_path = EX17_DIR / "figures" / "pmc_discrete_metrics.json"
    if recompute_discrete or not disc_json_path.exists():
        disc_res = ex17.run_pmc_discrete_simulation(save_outputs=True, verbose=verbose)
    else:
        disc_res = json.loads(disc_json_path.read_text(encoding="utf-8"))

    cont_full = run_pmc_continuum_simulation(verbose=False)
    plot_arrays = cont_full.pop("_plot_arrays")
    mesh: fx.Mesh = plot_arrays["mesh"]

    E_disc = float(disc_res["E_T_initial_mpa"])
    E_cont = float(cont_full["E_T_initial_mpa"])
    E_rel_diff = abs(E_cont - E_disc) / max(E_disc, 1.0)
    assert E_rel_diff < 0.02, (
        f"Initial transverse modulus mismatch {100.0 * E_rel_diff:.2f}% exceeds 2% "
        f"(Discrete={E_disc:.1f} MPa, Continuum={E_cont:.1f} MPa)."
    )

    # 1. Multi-panel head-to-head comparison figure (4 panels):
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.2), dpi=200)
    eps_d = 100.0 * np.array([r["eps_xx"] for r in disc_res["history"]])
    sxx_d = np.array([r["sigma_xx_mpa"] for r in disc_res["history"]])
    eps_c = 100.0 * np.array([r["eps_xx"] for r in cont_full["history"]])
    sxx_c = np.array([r["sigma_xx_mpa"] for r in cont_full["history"]])

    # Panel (a): Macroscopic homogenized stress-strain overlay
    ax = axes[0, 0]
    ax.plot(
        eps_d,
        sxx_d,
        "o-",
        color="#1565c0",
        lw=2.3,
        ms=5.5,
        label=f"Discrete Cohesive XFEM + Raghava ($\\bar{{E}}_T={E_disc/1e3:.2f}\\,\\mathrm{{GPa}}$)",
    )
    ax.plot(
        eps_c,
        sxx_c,
        "s-",
        color="#c62828",
        lw=2.2,
        ms=4.5,
        label=f"Continuum Chennie Crack-Band ($\\bar{{E}}_T={E_cont/1e3:.2f}\\,\\mathrm{{GPa}}$)",
    )
    e_lin = np.linspace(0.0, 0.75, 50)
    ax.plot(
        e_lin,
        (E_cont / 100.0) * e_lin,
        "k--",
        lw=1.2,
        alpha=0.75,
        label=f"Matched elastic slope ($\\Delta\\bar{{E}}_T={100.0*E_rel_diff:.2f}\\%$)",
    )
    ax.set_title("(a) Homogenized Transverse $\\bar{\\sigma}_{xx}$–$\\bar{\\varepsilon}_{xx}$ Response", fontsize=11)
    ax.set_xlabel("Macroscopic Transverse Strain $\\bar{\\varepsilon}_{xx}\\;[\\%]$")
    ax.set_ylabel("Homogenized Transverse Stress $\\bar{\\sigma}_{xx}\\;[\\mathrm{MPa}]$")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    # Panel (b): Energy budget comparison (elastic, fracture, plastic)
    ax = axes[0, 1]
    ax.plot(
        eps_d,
        [r["psi_elastic"] for r in disc_res["history"]],
        "o-",
        color="#1565c0",
        lw=1.9,
        ms=4.5,
        label="Discrete elastic $\\Psi_e$",
    )
    ax.plot(
        eps_c,
        [r["psi_elastic"] for r in cont_full["history"]],
        "--",
        color="#1565c0",
        lw=1.9,
        label="Continuum elastic $\\Psi_e$",
    )
    ax.plot(
        eps_d,
        [r["dissipation_cohesive"] for r in disc_res["history"]],
        "o-",
        color="#d84315",
        lw=1.9,
        ms=4.5,
        label="Discrete cohesive $\\mathcal{D}_{\\mathrm{coh}}$",
    )
    ax.plot(
        eps_c,
        [r["dissipation_damage"] for r in cont_full["history"]],
        "--",
        color="#d84315",
        lw=1.9,
        label="Continuum crack-band $\\mathcal{D}_{\\mathrm{dmg}}$",
    )
    ax.plot(
        eps_d,
        [r["dissipation_plastic"] for r in disc_res["history"]],
        "o-",
        color="#2e7d32",
        lw=1.8,
        ms=4.2,
        label="Discrete plastic $\\mathcal{D}_p$",
    )
    ax.plot(
        eps_c,
        [r["dissipation_plastic"] for r in cont_full["history"]],
        "--",
        color="#2e7d32",
        lw=1.8,
        label="Continuum plastic $\\mathcal{D}_p$",
    )
    ax.set_title("(b) Energy Partition: Elastic vs. Plastic vs. Fracture", fontsize=11)
    ax.set_xlabel("Macroscopic Transverse Strain $\\bar{\\varepsilon}_{xx}\\;[\\%]$")
    ax.set_ylabel("RVE Energy $[\\mathrm{MPa\\cdot\\mu m^2}]$")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", ncol=2, fontsize=7.8, framealpha=0.92)

    # Panel (c): Spatial localization along equatorial band y ~ 5.0 um
    ax = axes[1, 0]
    xd = np.asarray(disc_res["equatorial_profile"]["x_um"])
    uxd = np.asarray(disc_res["equatorial_profile"]["u_x_um"])
    xc = np.asarray(cont_full["equatorial_profile"]["x_um"])
    uxc = np.asarray(cont_full["equatorial_profile"]["u_x_um"])
    dc = np.asarray(cont_full["equatorial_profile"]["damage"])

    ax.plot(
        xd,
        uxd,
        "o-",
        color="#1565c0",
        lw=2.0,
        ms=4.0,
        label="Discrete XFEM $u_x(x)$ (sharp jump $[[u_x]]$)",
    )
    ax.plot(
        xc,
        uxc,
        "s-",
        color="#c62828",
        lw=1.9,
        ms=3.8,
        label="Continuum $u_x(x)$ ($C^0$ smeared ramp)",
    )
    ax.axvspan(1.22, 8.78, color="#90caf9", alpha=0.18, label="Stiff carbon fiber")
    ax_r = ax.twinx()
    ax_r.fill_between(
        xc,
        0.0,
        dc,
        color="#ff7043",
        alpha=0.28,
        label=f"Continuum damage band $d(x)$ ($h_b={cont_full['h_band_um']:.2f}\\,\\mu$m)",
    )
    ax_r.set_ylim(0.0, 1.12)
    ax_r.set_ylabel("Continuum Damage $d(x)\\;[-]$", color="#bf360c")
    ax.set_title("(c) Post-Peak Equatorial Localization ($y \\approx 5\\,\\mu\\mathrm{m}$, $\\bar{\\varepsilon}_{xx}=3\\%$)", fontsize=11)
    ax.set_xlabel("Coordinate $x\\;[\\mu\\mathrm{m}]$")
    ax.set_ylabel("Transverse Displacement $u_x\\;[\\mu\\mathrm{m}]$")
    ax.grid(True, alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, framealpha=0.92)

    # Panel (d): Crack extension vs. continuum damaged ligament length & DOF growth
    ax = axes[1, 1]
    ax.step(
        eps_d,
        [r["crack_length_um"] for r in disc_res["history"]],
        where="post",
        color="#1565c0",
        lw=2.2,
        label="Discrete XFEM crack length $a\\;[\\mu\\mathrm{m}]$",
    )
    ax.plot(
        eps_c,
        [r["effective_band_length_um"] for r in cont_full["history"]],
        "s-",
        color="#c62828",
        lw=2.0,
        ms=4.0,
        label="Continuum damaged band length $A_{d \\geq 0.5}/h_b\\;[\\mu\\mathrm{m}]$",
    )
    ax_d = ax.twinx()
    ax_d.step(
        eps_d,
        [r["n_dofs"] for r in disc_res["history"]],
        where="post",
        color="#4527a0",
        ls="--",
        lw=1.7,
        label="Discrete XFEM DOFs",
    )
    ax_d.axhline(
        cont_full["n_dofs"],
        color="#6a1b9a",
        ls=":",
        lw=1.6,
        label=f"Continuum fixed DOFs ({cont_full['n_dofs']})",
    )
    ax.set_title("(d) Fracture Extent & Dynamic vs. Fixed DOF Evolution", fontsize=11)
    ax.set_xlabel("Macroscopic Transverse Strain $\\bar{\\varepsilon}_{xx}\\;[\\%]$")
    ax.set_ylabel("Fracture / Band Length $[\\mu\\mathrm{m}]$")
    ax_d.set_ylabel("Global Active DOFs", color="#4527a0")
    ax.grid(True, alpha=0.3)
    hd1, ld1 = ax.get_legend_handles_labels()
    hd2, ld2 = ax_d.get_legend_handles_labels()
    ax.legend(hd1 + hd2, ld1 + ld2, loc="center right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "Polymer Matrix Composite Microscale RVE: Discrete Cohesive XFEM vs. Continuum Crack-Band Damage-Plasticity",
        fontsize=12.5,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "pmc_discrete_vs_continuum_comparison.png", dpi=200)
    plt.close(fig)

    # 2. Continuum spatial fields figure (damage d, stress sigma_xx, deformed mesh):
    fig2, ax2 = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=200)
    tpc_d = ex17._plot_quad_cell_field(
        ax2[0],
        mesh,
        plot_arrays["cell_dmg"],
        R_f=cont_full["R_f_um"],
        L=cont_full["L_um"],
        cmap="inferno",
        vmin=0.0,
        vmax=1.0,
    )
    fig2.colorbar(tpc_d, ax=ax2[0], fraction=0.046, pad=0.04, label="Damage $d\\;[-]$")
    ax2[0].set_title("Continuum Damage Band $d(\\mathbf{x})$\n($\\bar{\\varepsilon}_{xx}=3.0\\%$)", fontsize=10.5)
    ax2[0].set_xlabel("$x\\;[\\mu\\mathrm{m}]$")
    ax2[0].set_ylabel("$y\\;[\\mu\\mathrm{m}]$")

    tpc_s = ex17._plot_quad_cell_field(
        ax2[1],
        mesh,
        plot_arrays["cell_sxx"],
        R_f=cont_full["R_f_um"],
        L=cont_full["L_um"],
        cmap="RdYlBu_r",
    )
    fig2.colorbar(tpc_s, ax=ax2[1], fraction=0.046, pad=0.04, label="$\\sigma_{xx}\\;[\\mathrm{MPa}]$")
    ax2[1].set_title("Continuum Damaged Stress $\\sigma_{xx}(\\mathbf{x})$\n($\\bar{\\varepsilon}_{xx}=3.0\\%$)", fontsize=10.5)
    ax2[1].set_xlabel("$x\\;[\\mu\\mathrm{m}]$")
    ax2[1].set_ylabel("$y\\;[\\mu\\mathrm{m}]$")

    tpc_def = ex17._plot_quad_cell_field(
        ax2[2],
        mesh,
        plot_arrays["cell_dmg"],
        u_disp=plot_arrays["u_nodal"],
        disp_scale=2.5,
        R_f=cont_full["R_f_um"],
        L=cont_full["L_um"],
        cmap="inferno",
        vmin=0.0,
        vmax=1.0,
        edge_alpha=0.45,
    )
    fig2.colorbar(tpc_def, ax=ax2[2], fraction=0.046, pad=0.04, label="Damage $d\\;[-]$")
    ax2[2].set_title("Deformed Continuum Mesh ($2.5\\times$ disp.)\nLocalized Ligament Stretching", fontsize=10.5)
    ax2[2].set_xlabel("$x\\;[\\mu\\mathrm{m}]$")
    ax2[2].set_ylabel("$y\\;[\\mu\\mathrm{m}]$")
    fig2.tight_layout()
    fig2.savefig(out_dir / "pmc_continuum_damage_plasticity_fields.png", dpi=200)
    plt.close(fig2)

    comparison = {
        "initial_E_T_discrete_mpa": E_disc,
        "initial_E_T_continuum_mpa": E_cont,
        "initial_E_T_rel_diff": E_rel_diff,
        "peak_sigma_xx_discrete_mpa": float(disc_res["peak_sigma_xx_mpa"]),
        "peak_sigma_xx_continuum_mpa": float(cont_full["peak_sigma_xx_mpa"]),
        "eps_at_peak_discrete": float(disc_res["eps_at_peak"]),
        "eps_at_peak_continuum": float(cont_full["eps_at_peak"]),
        "final_sigma_xx_discrete_mpa": float(disc_res["final_sigma_xx_mpa"]),
        "final_sigma_xx_continuum_mpa": float(cont_full["final_sigma_xx_mpa"]),
        "discrete": disc_res,
        "continuum": cont_full,
    }
    (out_dir / "pmc_comparison_metrics.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )

    if verbose:
        print("=" * 96)
        print("EXAMPLE 18 — HEAD-TO-HEAD PMC MICROSCALE COMPARISON: DISCRETE XFEM vs. CONTINUUM DAMAGE")
        print("=" * 96)
        print(
            f"Crack-band calibration: h_band = {cont_full['h_band_um']:.4f} um, "
            f"C_11 = {cont_full['C_11_mpa']:.1f} MPa, eps_t = {cont_full['eps_t_cal']:.5f}, "
            f"B_cal = {cont_full['B_cal']:.4f} (G_c = {cont_full['G_c_mpa_um']:.2f} MPa*um)"
        )
        print("-" * 96)
        print(f"{'Metric':<44s} | {'Discrete Cohesive XFEM':>22s} | {'Continuum Crack-Band':>22s}")
        print("-" * 96)
        rows = [
            ("Initial transverse modulus E_T [MPa]", f"{E_disc:22.1f}", f"{E_cont:22.1f}"),
            ("Relative E_T difference [%]", f"{0.0:22.3f}", f"{100.0 * E_rel_diff:22.3f}"),
            ("Peak transverse strength sig_xx^max [MPa]", f"{disc_res['peak_sigma_xx_mpa']:22.2f}", f"{cont_full['peak_sigma_xx_mpa']:22.2f}"),
            ("Macroscopic strain at peak [%]", f"{100.0 * disc_res['eps_at_peak']:22.2f}", f"{100.0 * cont_full['eps_at_peak']:22.2f}"),
            ("Post-peak stress @ eps=3.0% [MPa]", f"{disc_res['final_sigma_xx_mpa']:22.2f}", f"{cont_full['final_sigma_xx_mpa']:22.2f}"),
            ("Stored elastic energy Psi_e [MPa*um^2]", f"{disc_res['final_psi_elastic']:22.2f}", f"{cont_full['final_psi_elastic']:22.2f}"),
            ("Bulk plastic dissipation D_p [MPa*um^2]", f"{disc_res['final_dissipation_plastic']:22.2f}", f"{cont_full['final_dissipation_plastic']:22.2f}"),
            ("Fracture/damage dissipation [MPa*um^2]", f"{disc_res['final_dissipation_cohesive']:22.2f}", f"{cont_full['final_dissipation_damage']:22.2f}"),
            ("Total external work W_ext [MPa*um^2]", f"{disc_res['final_external_work']:22.2f}", f"{cont_full['final_external_work']:22.2f}"),
            ("Fracture / band length [um]", f"{disc_res['final_crack_length_um']:22.2f}", f"{cont_full['history'][-1]['effective_band_length_um']:22.2f}"),
            ("Active DOFs (initial -> final)", f"{disc_res['initial_dofs']} -> {disc_res['final_dofs']:>15d}", f"{cont_full['n_dofs']} -> {cont_full['n_dofs']:>15d}"),
            ("Total Newton iterations", f"{disc_res['total_newton_iters']:22d}", f"{cont_full['total_newton_iters']:22d}"),
            ("Wall-clock time [s]", f"{disc_res['wall_time_s']:22.2f}", f"{cont_full['wall_time_s']:22.2f}"),
        ]
        for label, v_d, v_c in rows:
            print(f"{label:<44s} | {v_d} | {v_c}")
        print("=" * 96)

    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="PMC Microscale Continuum vs. Discrete Comparison")
    parser.add_argument(
        "--recompute-discrete",
        action="store_true",
        help="Re-run Example 17 discrete simulation instead of loading cached JSON metrics.",
    )
    args = parser.parse_args()
    run_pmc_comparison(recompute_discrete=args.recompute_discrete, verbose=True)


if __name__ == "__main__":
    main()
