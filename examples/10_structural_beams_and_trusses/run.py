"""Example 10: 1D-in-3D Structural Mechanics — Corotational Beam Elastica & Nonlinear Truss Networks.

Demonstrates:
  1. Large-rotation 3D variational corotational cantilever elastica roll-up
     (150 deg tip rotation) via ``fx.Beam3DPhysics``, ``fx.BeamSection``,
     and ``fx.BeamDof`` verified against the exact circular Euler elastica.
  2. Geometrically nonlinear 3D pre-tensioned truss cable network and shallow
     snap-through arch via ``fx.TrussPhysics(strain_measure="green_lagrange")``
     and ``Problem.update_bcs(...)`` ($O(1)$ XLA compilation across BC steps).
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
import numpy as np

import femx as fx
import femx.fem as fx_fem

jax.config.update("jax_enable_x64", True)

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _line_mesh_3d(n_elements: int, x0: list[float], x1: list[float]) -> fx.Mesh:
    p0 = np.asarray(x0, dtype=np.float64)
    p1 = np.asarray(x1, dtype=np.float64)
    s = np.linspace(0.0, 1.0, n_elements + 1, dtype=np.float64)[:, None]
    vertices = (1.0 - s) * p0[None, :] + s * p1[None, :]
    idx = np.arange(n_elements, dtype=np.int32)
    cells = np.column_stack([idx, idx + 1])
    return fx.Mesh(vertices=vertices, cells=cells, cell_type=fx.CellType.INTERVAL, degree=1)


# ---------------------------------------------------------------------------
# Part 1: 3D Corotational Cantilever Elastica Roll-Up
# ---------------------------------------------------------------------------


def run_part1_corotational_elastica() -> dict[str, float]:
    L = 10.0
    diam = 0.20
    E_val = 200e3
    sec = fx.BeamSection.circular(diam)
    EI = E_val * sec.Iz

    mesh = _line_mesh_3d(24, [0.0, 0.0, 0.0], [L, 0.0, 0.0])
    space = fx.FunctionSpace(mesh, n_components=6)

    phys_corot = fx.Beam3DPhysics(
        E=E_val, nu=0.30, section=sec, formulation="corotational"
    )

    root_node = mesh.locate_vertices(lambda x: np.isclose(x[:, 0], 0.0))
    tip_node = mesh.locate_vertices(lambda x: np.isclose(x[:, 0], L))

    # Pure end bending moment M_z producing 150 deg (5*pi/6 rad) circular arc at scale=1.0
    theta_target = (5.0 * math.pi) / 6.0
    M_full = theta_target * EI / L

    bcs = [fx.DirichletBC(root_node, [0.0] * 6)]
    nbcs = [fx.NeumannBC.nodal(tip_node, M_full, component=int(fx.BeamDof.THETA_Z))]

    prob = fx.Problem(space, phys_corot, dirichlet_bcs=bcs, neumann_bcs=nbcs)
    scales = np.linspace(0.25, 1.0, 4)
    cfg = fx.SolverConfig(
        method="direct",
        line_search=False,
        nonlinear_max_iter=30,
        nonlinear_rtol=1e-10,
        nonlinear_atol=1e-10,
    )
    sols = prob.solve_load_steps(scales, cfg)
    assert all(bool(s.solver_info.converged) for s in sols)

    sol_end = sols[-1]
    u_end = np.asarray(sol_end.u)
    tip_idx = int(tip_node[0])
    x_tip_num = L + float(u_end[tip_idx, fx.BeamDof.U_X])
    y_tip_num = float(u_end[tip_idx, fx.BeamDof.U_Y])
    th_tip_num = float(u_end[tip_idx, fx.BeamDof.THETA_Z])

    R_ex = L / theta_target
    x_tip_ex = R_ex * math.sin(theta_target)
    y_tip_ex = R_ex * (1.0 - math.cos(theta_target))
    tip_pos_err = math.hypot(x_tip_num - x_tip_ex, y_tip_num - y_tip_ex) / L
    assert tip_pos_err < 5e-3, f"Expected elastica tip error < 0.5%, got {tip_pos_err:.3e}"

    mz_fo = sol_end.compute_derived("bending_moment_z")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), constrained_layout=True)

    cmap = plt.get_cmap("viridis")
    for idx_s in (0, 1, 2, 3):
        s_val = scales[idx_s]
        u_s = np.asarray(sols[idx_s].u)
        pts_def = mesh.vertices + u_s[:, :3]
        col = cmap(idx_s / 3.5)
        axes[0].plot(
            pts_def[:, 0],
            pts_def[:, 1],
            "o-",
            ms=3.0,
            lw=2.0,
            color=col,
            label=rf"$\theta_{{\mathrm{{tip}}}} = {math.degrees(s_val * theta_target):.1f}^\circ$",
        )
    s_arc = np.linspace(0.0, L, 200)
    axes[0].plot(
        R_ex * np.sin(s_arc / R_ex),
        R_ex * (1.0 - np.cos(s_arc / R_ex)),
        "k--",
        lw=1.6,
        label="Exact Circular Elastica (150°)",
    )
    axes[0].set_aspect("equal")
    axes[0].set_title("(a) 3D Corotational Cantilever Elastica Roll-Up")
    axes[0].set_xlabel("$x$ [mm]")
    axes[0].set_ylabel("$y$ [mm]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    th_steps = scales * theta_target
    x_num_hist = [L + float(np.asarray(s.u)[tip_idx, 0]) for s in sols]
    y_num_hist = [float(np.asarray(s.u)[tip_idx, 1]) for s in sols]
    th_dense = np.linspace(1e-4, theta_target, 150)
    axes[1].plot(
        np.degrees(th_dense),
        (L / th_dense) * np.sin(th_dense),
        "-",
        color="#1f77b4",
        lw=2.0,
        label=r"Exact $x_{\mathrm{tip}}$",
    )
    axes[1].plot(
        np.degrees(th_steps), x_num_hist, "o", color="#1f77b4", ms=5.5, label=r"FEM $x_{\mathrm{tip}}$"
    )
    axes[1].plot(
        np.degrees(th_dense),
        (L / th_dense) * (1.0 - np.cos(th_dense)),
        "-",
        color="#ff7f0e",
        lw=2.0,
        label=r"Exact $y_{\mathrm{tip}}$",
    )
    axes[1].plot(
        np.degrees(th_steps), y_num_hist, "s", color="#ff7f0e", ms=5.5, label=r"FEM $y_{\mathrm{tip}}$"
    )
    axes[1].set_title(f"(b) Tip Trajectory vs Analytical Elastica (err={100*tip_pos_err:.3f}%)")
    axes[1].set_xlabel(r"Normalized Moment Angle $M_z L / EI$ [deg]")
    axes[1].set_ylabel("Tip Coordinate [mm]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5, ncol=2)

    fig.savefig(FIG_DIR / "corotational_elastica_rollup.png", dpi=200)
    plt.close(fig)

    return {
        "tip_rot_deg": math.degrees(th_tip_num),
        "tip_pos_rel_err": tip_pos_err,
        "mz_mean": float(np.mean(np.abs(mz_fo.cell_values))),
        "mz_exact": M_full,
    }


# ---------------------------------------------------------------------------
# Part 2: Nonlinear 3D Pre-Tensioned Truss Cable Network & Snap-Through Arch
# ---------------------------------------------------------------------------


def run_part2_nonlinear_truss_network() -> dict[str, float]:
    # 1. Two orthogonal 3D cables intersecting at the center node (0, 0, 0)
    n_half = 6
    s_vals = np.linspace(-5.0, 5.0, 2 * n_half + 1)
    verts_list = [[x, 0.0, 0.0] for x in s_vals]
    center_idx = n_half  # (0, 0, 0)
    y_indices: list[int] = []
    for j, y in enumerate(s_vals):
        if j == n_half:
            y_indices.append(center_idx)
        else:
            y_indices.append(len(verts_list))
            verts_list.append([0.0, y, 0.0])

    cells_list = [[i, i + 1] for i in range(2 * n_half)] + [
        [y_indices[j], y_indices[j + 1]] for j in range(2 * n_half)
    ]
    mesh = fx.Mesh(
        vertices=np.asarray(verts_list, dtype=np.float64),
        cells=np.asarray(cells_list, dtype=np.int32),
        cell_type=fx.CellType.INTERVAL,
        degree=1,
    )
    space = fx.FunctionSpace(mesh, n_components=3)

    end_nodes = mesh.locate_vertices(
        lambda x: np.isclose(np.abs(x[:, 0]), 5.0) | np.isclose(np.abs(x[:, 1]), 5.0)
    )
    bcs = [fx.DirichletBC(end_nodes, [0.0, 0.0, 0.0])]
    nbcs = [fx.NeumannBC.nodal([center_idx], -25.0, component=2)]

    cfg = fx.SolverConfig(method="direct", nonlinear_max_iter=35, nonlinear_rtol=1e-10, nonlinear_atol=1e-10)
    scales = np.linspace(0.1, 1.0, 8)

    phys_slack = fx.TrussPhysics(E=120e3, A=0.05, dim=3, pre_strain=1e-4, strain_measure="green_lagrange")
    phys_pretens = fx.TrussPhysics(E=120e3, A=0.05, dim=3, pre_strain=0.008, strain_measure="green_lagrange")

    sols_slack = fx.Problem(space, phys_slack, dirichlet_bcs=bcs, neumann_bcs=nbcs).solve_load_steps(
        scales, cfg
    )
    sols_pre = fx.Problem(space, phys_pretens, dirichlet_bcs=bcs, neumann_bcs=nbcs).solve_load_steps(
        scales, cfg
    )
    assert all(bool(s.solver_info.converged) for s in sols_slack + sols_pre)

    w_slack = [-float(np.asarray(s.u)[center_idx, 2]) for s in sols_slack]
    w_pre = [-float(np.asarray(s.u)[center_idx, 2]) for s in sols_pre]
    assert w_pre[-1] < w_slack[-1]

    n_force_pre = np.asarray(sols_pre[-1].compute_derived("axial_force").cell_values)
    pts_net_def = mesh.vertices + np.asarray(sols_pre[-1].u)

    # 2. 3D Von Mises shallow 2-bar arch snap-through via Problem.update_bcs(...)
    B, H = 4.0, 1.0
    L0 = math.hypot(B, H)
    E_arch, A_arch = 1.0e5, 0.20
    arch_verts = np.array([[-B, 0.0, 0.0], [0.0, 0.0, H], [B, 0.0, 0.0]], dtype=np.float64)
    arch_cells = np.array([[0, 1], [1, 2]], dtype=np.int32)
    arch_mesh = fx.Mesh(vertices=arch_verts, cells=arch_cells, cell_type=fx.CellType.INTERVAL, degree=1)
    arch_space = fx.FunctionSpace(arch_mesh, n_components=3)
    arch_phys = fx.TrussPhysics(E=E_arch, A=A_arch, dim=3, strain_measure="green_lagrange")

    v_steps = np.linspace(0.0, 2.3 * H, 16)
    arch_prob = fx.Problem(
        arch_space,
        arch_phys,
        dirichlet_bcs=[
            fx.DirichletBC.on_nodes([0, 2], [0.0, 0.0, 0.0]),
            fx.DirichletBC.on_nodes([1], [0.0, 0.0, 0.0]),
        ],
    )
    P_num_hist: list[float] = []
    u_prev = None
    for v_down in v_steps:
        arch_prob.update_bcs(
            dirichlet_bcs=[
                fx.DirichletBC.on_nodes([0, 2], [0.0, 0.0, 0.0]),
                fx.DirichletBC.on_nodes([1], [0.0, 0.0, -float(v_down)]),
            ]
        )
        sol_a = arch_prob.solve(cfg, u0=u_prev)
        u_prev = sol_a.u_flat
        r_int = fx_fem.assemble_internal_residual(
            arch_space, arch_phys, sol_a.u_flat, arch_phys.default_params()
        )
        P_num_hist.append(-float(r_int.reshape(3, 3)[1, 2]))

    P_exact_hist = (
        (E_arch * A_arch / (L0**3)) * v_steps * (H - v_steps) * (2.0 * H - v_steps)
    )
    snap_rel_err = float(np.max(np.abs(np.asarray(P_num_hist) - P_exact_hist)) / np.max(np.abs(P_exact_hist)))
    assert snap_rel_err < 1e-11

    # Plot Figure 2 (3-panel: Cable Net Stiffening, Deformed 3D Cable Net, Snap-Through Curve)
    fig = plt.figure(figsize=(15.6, 4.5), constrained_layout=True)
    ax0 = fig.add_subplot(1, 3, 1)
    ax1 = fig.add_subplot(1, 3, 2, projection="3d")
    ax2 = fig.add_subplot(1, 3, 3)

    sc_t = scales * 25.0
    ax0.plot(sc_t, w_slack, "o-", lw=2.2, color="#d62728", label=r"Low Pre-Strain ($\varepsilon_0=10^{-4}$)")
    ax0.plot(sc_t, w_pre, "s-", lw=2.2, color="#1f77b4", label=r"Pre-Tensioned ($\varepsilon_0=8\times 10^{-3}$)")
    ax0.set_title("(a) 3D Nonlinear Truss Cable Net")
    ax0.set_xlabel("Transverse Center Load $P_z$ [N]")
    ax0.set_ylabel("Center Deflection $-u_z$ [mm]")
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8.5)

    for e_idx, (i0, i1) in enumerate(cells_list):
        seg = pts_net_def[[i0, i1]]
        col = "#1f77b4" if e_idx < 2 * n_half else "#ff7f0e"
        lbl = ("Cable X" if e_idx == 0 else ("Cable Y" if e_idx == 2 * n_half else None))
        ax1.plot(seg[:, 0], seg[:, 1], seg[:, 2], "o-", lw=2.4, ms=3.5, color=col, label=lbl)
    ax1.set_title("(b) Deformed Pre-Tensioned 3D Cable Net")
    ax1.set_xlabel("$x$ [mm]")
    ax1.set_ylabel("$y$ [mm]")
    ax1.set_zlabel("$z$ [mm]")
    ax1.legend(loc="upper right", fontsize=8.5)

    v_dense = np.linspace(0.0, 2.3 * H, 200)
    P_dense = (E_arch * A_arch / (L0**3)) * v_dense * (H - v_dense) * (2.0 * H - v_dense)
    ax2.plot(v_dense / H, P_dense, "-", lw=2.0, color="#2ca02c", label="Exact Crisfield Snap-Through")
    ax2.plot(v_steps / H, P_num_hist, "o", ms=5.0, color="#9467bd", label="FEM (`Problem.update_bcs`)")
    ax2.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax2.set_title(f"(c) 3D Arch Snap-Through (rel err={snap_rel_err:.2e})")
    ax2.set_xlabel("Normalized Apex Displacement $v / H$")
    ax2.set_ylabel("Equilibrium Force $P_z$ [N]")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.savefig(FIG_DIR / "nonlinear_truss_network.png", dpi=200)
    plt.close(fig)

    return {
        "uz_slack_mm": w_slack[-1],
        "uz_pretens_mm": w_pre[-1],
        "max_axial_force_n": float(np.max(n_force_pre)),
        "snap_rel_err": snap_rel_err,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 76)
    print("Example 10: 1D-in-3D Structural Mechanics — Corotational Beams & Trusses")
    print(f"JAX backend: {jax.default_backend()} | float64: {jax.config.jax_enable_x64}")
    print("=" * 76)

    m1 = run_part1_corotational_elastica()
    print(
        f"[Part 1] Corotational Elastica: tip_rot={m1['tip_rot_deg']:.2f} deg, "
        f"tip_pos_rel_err={m1['tip_pos_rel_err']:.3e}, "
        f"|M_z|={m1['mz_mean']:.2f} vs exact {m1['mz_exact']:.2f} N*mm"
    )

    m2 = run_part2_nonlinear_truss_network()
    print(
        f"[Part 2] 3D Nonlinear Truss Net: deflection slack={m2['uz_slack_mm']:.4f} mm -> "
        f"pre-tensioned={m2['uz_pretens_mm']:.4f} mm (max N={m2['max_axial_force_n']:.2f} N, "
        f"arch snap-through rel_err={m2['snap_rel_err']:.2e})"
    )

    elapsed = time.perf_counter() - t0
    print(f"Saved figures to {FIG_DIR} | Total wall time: {elapsed:.2f} s")


if __name__ == "__main__":
    main()
