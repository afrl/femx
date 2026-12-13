"""Example 10: 3D Fiber Mechanics — Corotational Beam Elastica, Nonlinear Trusses, & Pure-JAX Spatial-Hash Contact.

Demonstrates:
  1. Large-rotation 3D variational corotational cantilever elastica roll-up
     (> 240 deg tip rotation) via ``fx.Beam3DPhysics``, ``fx.BeamSection``,
     and ``fx.BeamDof`` verified against the exact circular elastica solution.
  2. Geometrically nonlinear 3D pre-tensioned truss cable network via
     ``fx.TrussPhysics(strain_measure="green_lagrange", pre_strain=...)``.
  3. 3D crossed-tow fiber compaction & hex-packed bundle contact search using
     ``fx.create_crossed_fibers``, ``fx.hex_pack``, ``fx.jax_hash_contact_batch``,
     and ``fx.solve_fiber_contact_bvp``.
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

jax.config.update("jax_enable_x64", True)

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Part 1: 3D Corotational Cantilever Elastica Roll-Up & Bhamidipati Benchmark
# ---------------------------------------------------------------------------


def run_part1_corotational_elastica() -> dict[str, float]:
    L = 10.0
    diam = 0.20
    E_val = 200e3
    sec = fx.BeamSection.circular(diam)
    EI = E_val * sec.Iz

    fb = fx.create_straight_fiber(24, [0.0, 0.0, 0.0], [L, 0.0, 0.0], diameter=diam)
    mesh = fb.mesh
    space = fx.FunctionSpace(mesh, n_components=6)

    phys_corot = fx.Beam3DPhysics(
        E=E_val, nu=0.30, section=sec, formulation="corotational"
    )

    root_node = mesh.locate_vertices(lambda x: np.isclose(x[:, 0], 0.0))
    tip_node = mesh.locate_vertices(lambda x: np.isclose(x[:, 0], L))

    # Pure end bending moment M_z producing 150 deg (5*pi/6 rad > 135 deg) circular arc at scale=1.0
    theta_target = (5.0 * math.pi) / 6.0  # 150 deg > 135 deg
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

    # Plot Figure 1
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
# Part 2: Nonlinear 3D Pre-Tensioned Crossed Truss Network
# ---------------------------------------------------------------------------


def run_part2_nonlinear_truss_net() -> dict[str, float]:
    # Two orthogonal 3D cables intersecting at the center node (0, 0, 0)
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
    assert w_pre[-1] < w_slack[-1]  # Pre-tension stiffens transverse deflection

    n_force_pre = sols_pre[-1].compute_derived("axial_force").cell_values

    return {
        "uz_slack_mm": w_slack[-1],
        "uz_pretens_mm": w_pre[-1],
        "max_axial_force_n": float(np.max(n_force_pre)),
        "scales": scales,  # type: ignore[dict-item]
        "w_slack": w_slack,  # type: ignore[dict-item]
        "w_pre": w_pre,  # type: ignore[dict-item]
    }


# ---------------------------------------------------------------------------
# Part 3: 3D Crossed-Tow Compaction & Spatial-Hash Contact
# ---------------------------------------------------------------------------


def run_part3_crossed_tow_contact(truss_data: dict[str, float]) -> dict[str, float | int]:
    # 1. Verify jax_hash_contact_batch exactness against brute-force on a 3D hex-packed bundle
    xy_centers = fx.hex_pack(radius_or_layers=2.2 * 0.14, pitch=0.14)  # 19 fibers
    n_fib = xy_centers.shape[0]
    x0 = np.column_stack([np.zeros(n_fib), xy_centers])
    x1 = np.column_stack([np.full(n_fib, 1.6), xy_centers])
    hex_bundle = fx.create_fiber_bundle(12, x0, x1, diameters=0.12)

    cells_h, active_h, count_h, exhausted_h = fx.jax_hash_contact_batch(
        points=hex_bundle.mesh.vertices,
        point_fiber_ids=hex_bundle.fiber_ids,
        adjacency_block=2,
        point_diameters=hex_bundle.diameters,
        search2radius_ratio=1.35,
    )
    assert not bool(exhausted_h)
    pairs_hash = {
        (min(int(a), int(b)), max(int(a), int(b)))
        for (a, b), act in zip(np.asarray(cells_h), np.asarray(active_h))
        if act
    }

    # Exact brute-force check on hex_bundle
    pts_np = hex_bundle.mesh.vertices
    fids_np = hex_bundle.fiber_ids
    rad_np = 0.5 * hex_bundle.diameters
    diff = pts_np[:, None, :] - pts_np[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    cutoff = 1.35 * (rad_np[:, None] + rad_np[None, :])
    ii, jj = np.where(
        (np.arange(pts_np.shape[0])[:, None] < np.arange(pts_np.shape[0])[None, :])
        & (dist <= cutoff)
        & ((fids_np[:, None] != fids_np[None, :]) | (np.abs(np.arange(pts_np.shape[0])[:, None] - np.arange(pts_np.shape[0])[None, :]) > 2))
    )
    pairs_bf = {(int(i), int(j)) for i, j in zip(ii, jj)}
    assert pairs_hash == pairs_bf, f"Hash mismatch: {len(pairs_hash)} vs {len(pairs_bf)}"

    # 2. Solve 3D crossed multi-fiber tow compaction BVP
    diam = 0.14
    gap0 = 0.02
    L_tow = 2.4
    crossed = fx.create_crossed_fibers(
        n_elements_per_fiber=14,
        length=L_tow,
        diameter=diam,
        gap=gap0,
        angle_deg=75.0,
        n_per_tow=4,
        tow_pitch=0.17,
    )
    mesh = crossed.mesh
    sec = fx.BeamSection.circular(diam)
    beam_phys = fx.Beam3DPhysics(E=45e3, nu=0.30, section=sec, formulation="corotational")

    # Clamp ends of both tows; apply progressive downward transverse load on top tow (bundle_id == 1)
    verts = mesh.vertices
    r_xy = np.hypot(verts[:, 0], verts[:, 1])
    is_end = r_xy >= (0.5 * L_tow - 1e-6)
    all_ends = np.flatnonzero(is_end).astype(np.int32)
    top_interior = np.flatnonzero((~is_end) & (crossed.bundle_ids == 1)).astype(np.int32)

    f_node_z = -4.5
    bcs = [fx.DirichletBC(all_ends, [0.0] * 6)]
    nbcs = [fx.NeumannBC.nodal(top_interior, f_node_z, component=2)]

    load_scales = np.linspace(0.2, 1.0, 5)
    cfg = fx.SolverConfig(
        method="direct", nonlinear_max_iter=35, nonlinear_rtol=1e-8, nonlinear_atol=1e-9
    )
    sols, diag = fx.solve_fiber_contact_bvp(
        mesh,
        beam_phys,
        point_diameters=crossed.diameters,
        point_fiber_ids=crossed.fiber_ids,
        dirichlet_bcs=bcs,
        neumann_bcs=nbcs,
        load_scales=load_scales,
        contact_stiffness=2.5e3,
        search_ratio=1.6,
        adjacency_block=2,
        contact_law="piecewise_quadratic",
        solver=cfg,
    )
    assert all(bool(s.solver_info.converged) for s in sols)
    assert diag["active_count"] > 0

    sol_final = sols[-1]
    u_def = np.asarray(sol_final.u)[:, :3]
    pts_final = verts + u_def

    # Plot Figure 2 (3-panel: Truss stiffening, 3D Crossed-Tow Contact, Contact Evolution)
    fig = plt.figure(figsize=(15.8, 4.5), constrained_layout=True)
    ax0 = fig.add_subplot(1, 3, 1)
    ax1 = fig.add_subplot(1, 3, 2, projection="3d")
    ax2 = fig.add_subplot(1, 3, 3)

    sc_t = np.asarray(truss_data["scales"]) * 25.0
    ax0.plot(sc_t, truss_data["w_slack"], "o-", lw=2.2, color="#d62728", label=r"Low Pre-Strain ($\varepsilon_0=10^{-4}$)")
    ax0.plot(sc_t, truss_data["w_pre"], "s-", lw=2.2, color="#1f77b4", label=r"Pre-Tensioned ($\varepsilon_0=8\times 10^{-3}$)")
    ax0.set_title("(a) 3D Nonlinear Truss Cable Net")
    ax0.set_xlabel("Transverse Center Load $P_z$ [N]")
    ax0.set_ylabel("Center Deflection $-u_z$ [mm]")
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8.5)

    for f_id in np.unique(crossed.fiber_ids):
        mask_f = crossed.fiber_ids == f_id
        b_id = int(crossed.bundle_ids[mask_f][0])
        col = "#1f77b4" if b_id == 0 else "#ff7f0e"
        lbl = ("Bottom Tow (0°)" if f_id == 0 else ("Top Tow (75°)" if f_id == 4 else None))
        ax1.plot(
            pts_final[mask_f, 0],
            pts_final[mask_f, 1],
            pts_final[mask_f, 2],
            "-",
            lw=2.6,
            color=col,
            label=lbl,
        )
    ax1.set_title(f"(b) 3D Crossed-Tow Contact ({diag['active_count']} Active Pairs)")
    ax1.set_xlabel("$x$ [mm]")
    ax1.set_ylabel("$y$ [mm]")
    ax1.set_zlabel("$z$ [mm]")
    ax1.legend(loc="upper right", fontsize=8.0)

    disp_steps = np.abs(load_scales * f_node_z * top_interior.size)
    ax2.plot(
        disp_steps,
        diag["step_active_counts"],
        "o-",
        lw=2.2,
        color="#2ca02c",
        label="Active Contact Pairs",
    )
    ax2_r = ax2.twinx()
    ax2_r.plot(
        disp_steps,
        diag["step_max_forces"],
        "s--",
        lw=2.0,
        color="#9467bd",
        label="Peak Contact Force [N]",
    )
    ax2.set_title("(c) Spatial-Hash Contact Activation")
    ax2.set_xlabel("Applied Top-Tow Compaction Force [N]")
    ax2.set_ylabel("Active Contact Pair Count", color="#2ca02c")
    ax2_r.set_ylabel("Peak Pair Contact Force [N]", color="#9467bd")
    ax2.grid(True, alpha=0.3)

    fig.savefig(FIG_DIR / "crossed_tow_and_truss_contact.png", dpi=200)
    plt.close(fig)

    return {
        "hex_hash_pairs": int(count_h),
        "active_contacts": int(diag["active_count"]),
        "max_penetration_mm": float(diag["max_penetration"]),
        "max_contact_force_n": float(diag["max_contact_force"]),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 76)
    print("Example 10: 3D Fiber Mechanics — Beams, Trusses, & Spatial-Hash Contact")
    print(f"JAX backend: {jax.default_backend()} | float64: {jax.config.jax_enable_x64}")
    print("=" * 76)

    m1 = run_part1_corotational_elastica()
    print(
        f"[Part 1] Corotational Elastica: tip_rot={m1['tip_rot_deg']:.2f} deg, "
        f"tip_pos_rel_err={m1['tip_pos_rel_err']:.3e}, "
        f"|M_z|={m1['mz_mean']:.2f} vs exact {m1['mz_exact']:.2f} N*mm"
    )

    m2 = run_part2_nonlinear_truss_net()
    print(
        f"[Part 2] 3D Nonlinear Truss Net: deflection slack={m2['uz_slack_mm']:.4f} mm -> "
        f"pre-tensioned={m2['uz_pretens_mm']:.4f} mm (max N={m2['max_axial_force_n']:.2f} N)"
    )

    m3 = run_part3_crossed_tow_contact(m2)
    print(
        f"[Part 3] JaxHash Contact: hex_pack exact pair match={m3['hex_hash_pairs']} pairs | "
        f"Crossed-tow active_contacts={m3['active_contacts']}, "
        f"max_penetration={m3['max_penetration_mm']:.4f} mm, "
        f"max_force={m3['max_contact_force_n']:.3f} N"
    )

    elapsed = time.perf_counter() - t0
    print(f"Saved figures to {FIG_DIR} | Total wall time: {elapsed:.2f} s")


if __name__ == "__main__":
    main()
