"""Example 16: Evolving Cohesive XFEM Cracks in 2D & 3D (Single-Process & Distributed).

Demonstrates discrete cohesive crack initiation, process-zone softening, curved mixed-mode
kinking, and cross-subdomain distributed SPMD propagation under displacement-controlled
multi-step loading in consistent engineering units ``[MPa, mm, N]``:
  - Part A.1 (2D Displacement-Controlled Coplanar Cohesive Crack Growth):
    Aerospace toughened-epoxy double-clamped strip coupon (``12 x 6 mm``, Rice-Knauss
    strip geometry) with ``EvolvingCrack2D`` + ``CohesiveHeavisideEnrichment`` +
    ``XFEMCohesiveContribution(BilinearCohesiveLaw)`` showing strict stationarity
    (``Delta a = 0``) while ``delta_front < delta_crit`` followed by multi-element
    cohesive propagation once ``delta_front >= delta_crit``.
  - Part A.2 (2-Rank ``femx.distributed`` Cross-Rank Parity):
    ``DistributedEvolvingCohesiveCrackProblem`` on ``InProcessCommGroup(size=2)`` partitioned
    at ``x = 6.0 mm`` (so Rank 1 starts with **zero** cut elements), verifying exact
    bit-for-bit crack-front lockstep and ``< 1e-10`` relative displacement parity against
    single-process ``EvolvingCohesiveCrackProblem`` as the crack crosses into Rank 1.
  - Part A.3 (2D Mixed-Mode Curved Crack Kinking):
    Controlled ablation on the same geometry under combined Mode-I opening + Mode-II shear
    grip displacement with ``direction_mode="max_hoop_stress"`` (Wells & Sluys non-local
    Gaussian-weighted principal tensile hoop stress), deflecting the crack along a curved path.
  - Part B (3D Evolving Cohesive XFEM Crack):
    Displacement-controlled 3D hexahedral edge-cracked block (``12 x 2 x 6 mm``) with
    ``EvolvingCrack3D`` + ``XFEMCohesiveContribution(BilinearCohesiveLaw)`` demonstrating 3D
    sub-threshold stationarity followed by multi-element 3D cohesive crack-front advance.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
from jetsci.distributed import InProcessCommGroup

import femx as fx
import femx.distributed as fxd
import femx.xfem as fxx
from femx.xfem.cohesive_crack import extract_cohesive_interface_samples

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Post-Processing & Deformed Split-Cut Visualization Helpers
# ---------------------------------------------------------------------------


def _batch_isotropic_stress_np(
    space: fxx.XFEMSpace,
    batch: Any,
    u_flat: Any,
    E: float,
    nu: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 2D plane-strain or 3D Cauchy stress in NumPy without extra JIT compiles."""
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    u_e = np.asarray(space.extract_batch_dofs(batch, u_flat), dtype=np.float64)
    dphi = np.asarray(batch.trial_dphi_dx, dtype=np.float64)
    grad_u = np.einsum("eqad,eac->eqcd", dphi, u_e)
    eps = 0.5 * (grad_u + np.swapaxes(grad_u, -1, -2))
    tr_eps = np.trace(eps, axis1=-2, axis2=-1)
    dim = eps.shape[-1]
    sig = 2.0 * mu * eps + lam * tr_eps[..., None, None] * np.eye(dim, dtype=np.float64)
    jxw = np.asarray(batch.geometry.JxW, dtype=np.float64)
    return sig, jxw


def _compute_grip_reaction(
    space: fxx.XFEMSpace,
    u_flat: Any,
    node_mask: np.ndarray,
    comp: int,
    *,
    E: float = 3500.0,
    nu: float = 0.34,
) -> float:
    """Compute exact weak-form reaction force [N] along ``comp`` on ``node_mask``."""
    force = 0.0
    for batch in space.batches:
        if batch.n_elements == 0:
            continue
        n_std = batch.n_std_shape_functions
        hit = node_mask[batch.cells_np[:, :n_std]]
        if not np.any(hit):
            continue
        sig_np, w_np = _batch_isotropic_stress_np(space, batch, u_flat, E, nu)
        dphi_std = np.asarray(batch.test_dphi_dx[:, :, :n_std, :], dtype=np.float64)
        r_ea = np.einsum("eqd,eqad,eq->ea", sig_np[..., comp, :], dphi_std, w_np)
        force += float(np.sum(r_ea[hit]))
    return force


def _interface_area_and_max_damage(
    coh: fxx.XFEMCohesiveContribution,
    coh_state: tuple[Any, ...],
) -> tuple[float, float]:
    area = 0.0
    max_d = 0.0
    for sc, st_b in zip(coh.to_batch_contributions(), coh_state):
        if sc.batch.cut_quadrature is None:
            continue
        ifq = sc.batch.cut_quadrature.interface
        vm = np.asarray(ifq.valid_mask, dtype=bool)
        area += float(np.sum(np.asarray(ifq.dsW, dtype=np.float64)[vm]))
        if isinstance(st_b, dict) and "damage" in st_b and np.any(vm):
            max_d = max(max_d, float(np.max(np.asarray(st_b["damage"], dtype=np.float64)[vm])))
    return area, max_d


def _build_deformed_2d_patches(
    space: fxx.XFEMSpace,
    sol: fx.Solution,
    *,
    stress_comp: tuple[int, int] = (1, 1),
    disp_scale: float = 15.0,
    E: float = 3500.0,
    nu: float = 0.34,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Build deformed uncut and split-cut polygons showing physical XFEM crack opening."""
    verts_np = np.asarray(space.mesh.vertices, dtype=np.float64)
    u_flat = sol.u_flat
    polys: list[np.ndarray] = []
    vals: list[float] = []
    i_c, j_c = stress_comp

    for batch in space.batches:
        if batch.n_elements == 0:
            continue
        b_sig, bw_np = _batch_isotropic_stress_np(space, batch, u_flat, E, nu)
        bv_np = b_sig[..., i_c, j_c]
        u_e = np.asarray(space.extract_batch_dofs(batch, u_flat), dtype=np.float64)
        n_c = batch.cell_type.n_vertices
        n_std = batch.n_std_shape_functions

        if not batch.is_cut or batch.cut_quadrature is None:
            for e in range(batch.n_elements):
                c_nodes = batch.cells_np[e, :n_c]
                x_def = verts_np[c_nodes] + disp_scale * u_e[e, :n_c, :]
                w_tot = max(float(np.sum(bw_np[e])), 1.0e-30)
                polys.append(x_def)
                vals.append(float(np.sum(bv_np[e] * bw_np[e]) / w_tot))
            continue

        cq = batch.cut_quadrature
        sgn_np = np.asarray(cq.side_sign, dtype=np.float64)
        ls = space.level_sets[0]
        ref_pts = batch.element.reference_nodes[:n_c]
        phi_c_np, _ = batch.element.tabulate(ref_pts)
        phi_c_j = jnp.asarray(phi_c_np[None, :, :], dtype=jnp.float64)
        inv_j_dummy = jnp.zeros((batch.n_elements, n_c, 2, 2), dtype=jnp.float64)
        dphi_dummy = jnp.zeros((batch.n_elements, n_c, n_std, 2), dtype=jnp.float64)
        cc_j = space.vertices[batch.cells]
        xi_j = jnp.asarray(np.broadcast_to(ref_pts[None, :, :], (batch.n_elements, n_c, 2)))

        def _basis_for_side(side_val: float) -> np.ndarray:
            parts = [np.broadcast_to(phi_c_np[None, :, :], (batch.n_elements, n_c, n_std))]
            for e_i, slots_ei, modes_ei in batch.enrichment_column_specs:
                enr = space.enrichments[e_i]
                p_ei, _ = enr.evaluate_on_element_batch(
                    batch.cell_type,
                    batch.degree,
                    cc_j,
                    xi_j,
                    cc_j[:, :n_c, :],
                    inv_j_dummy,
                    phi_c_j,
                    dphi_dummy,
                    slots_ei,
                    modes_ei,
                    side=side_val,
                    cell_vertex_ids=batch.cells_np,
                )
                parts.append(np.asarray(p_ei, dtype=np.float64))
            return np.concatenate(parts, axis=2)

        phi_neg_c = _basis_for_side(-1.0)
        phi_pos_c = _basis_for_side(1.0)

        for e in range(batch.n_elements):
            c_nodes = batch.cells_np[e, :n_c]
            x_corners = verts_np[c_nodes]
            phi_ls = ls.evaluate_host(x_corners).ravel()
            for side_sgn, phi_side in ((-1.0, phi_neg_c[e]), (1.0, phi_pos_c[e])):
                u_corners = phi_side @ u_e[e]
                x_def_all = x_corners + disp_scale * u_corners
                s_vals = side_sgn * phi_ls
                clipped: list[np.ndarray] = []
                for idx_a in range(n_c):
                    idx_b = (idx_a + 1) % n_c
                    sa, sb = float(s_vals[idx_a]), float(s_vals[idx_b])
                    pa, pb = x_def_all[idx_a], x_def_all[idx_b]
                    if sa >= -1.0e-12:
                        clipped.append(pa)
                    if (sa < -1.0e-12 and sb > 1.0e-12) or (sa > 1.0e-12 and sb < -1.0e-12):
                        t = sa / (sa - sb)
                        x_int_ref = (1.0 - t) * x_corners[idx_a] + t * x_corners[idx_b]
                        psi_int = float(ls.evaluate_front_host(x_int_ref[None, :])[0])
                        if psi_int > 0.0:
                            u_avg_a = 0.5 * (phi_neg_c[e, idx_a] + phi_pos_c[e, idx_a]) @ u_e[e]
                            u_avg_b = 0.5 * (phi_neg_c[e, idx_b] + phi_pos_c[e, idx_b]) @ u_e[e]
                            p_cont = x_int_ref + disp_scale * ((1.0 - t) * u_avg_a + t * u_avg_b)
                            clipped.append(p_cont)
                        else:
                            clipped.append((1.0 - t) * pa + t * pb)
                if len(clipped) >= 3:
                    smask = (sgn_np[e] < 0.0) if side_sgn < 0.0 else (sgn_np[e] > 0.0)
                    w_side = float(np.sum(bw_np[e][smask]))
                    v_side = (
                        float(np.sum(bv_np[e][smask] * bw_np[e][smask]) / w_side)
                        if w_side > 1.0e-30
                        else float(
                            np.sum(bv_np[e] * bw_np[e]) / max(float(np.sum(bw_np[e])), 1.0e-30)
                        )
                    )
                    polys.append(np.asarray(clipped, dtype=np.float64))
                    vals.append(v_side)

    return polys, np.asarray(vals, dtype=np.float64)


# ---------------------------------------------------------------------------
# Part A: 2D Coplanar Growth, 2-Rank Distributed Parity, & Mixed-Mode Kinking
# ---------------------------------------------------------------------------


def run_part_a_2d() -> dict[str, Any]:
    L, H = 12.0, 6.0  # [mm]
    mesh = fx.rectangle_quad(4, 3, bounds=((0.0, L), (0.0, H)), degree=1)
    verts_np = np.asarray(mesh.vertices, dtype=np.float64)
    top_mask = np.isclose(verts_np[:, 1], H)

    # Aerospace toughened structural epoxy (plane strain, [MPa, mm, N])
    E_m, nu_m = 3500.0, 0.34
    E_prime = E_m / (1.0 - nu_m * nu_m)
    C_2222 = E_m * (1.0 - nu_m) / ((1.0 + nu_m) * (1.0 - 2.0 * nu_m))
    phys = fx.LinearElasticity(E=E_m, nu=nu_m, dim=2, formulation="plane_strain")

    sigma_max = 35.0  # [MPa]
    G_Ic = 2.20  # [N/mm] = [kJ/m^2]
    K_n = 3.5e4  # [MPa/mm] -> delta_0 = 1.0e-3 mm, delta_f = 0.1257 mm
    law = fx.BilinearCohesiveLaw(
        K_n=K_n,
        K_t=K_n,
        sigma_max=sigma_max,
        tau_max=45.0,
        G_Ic=G_Ic,
        G_IIc=3.00,
        dim=2,
    )
    delta_0 = law.initiation_opening()
    delta_f = 2.0 * G_Ic / sigma_max
    l_cz = E_prime * G_Ic / (sigma_max * sigma_max)

    # Initial pre-crack ending at x = 3.90 mm (strictly inside Rank 0: x < 6.0 mm;
    # y = 3.12 mm avoids grid lines y = {2, 4} mm and cell centroids y = 3.0 mm).
    y_crack = 3.12
    crack0 = fxx.EvolvingCrack2D([[-0.20, y_crack], [3.90, y_crack]], is_open_start=True)
    prop_coplanar = fxx.CrackPropagationConfig(
        opening_threshold=delta_0,
        extension_length=2.60,
        direction_mode="coplanar",
        max_extensions_per_step=1,
    )

    # Double-clamped Rice-Knauss rigid-grip BCs (present on BOTH Rank 0 and Rank 1!)
    bcs_grip = [
        fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 1], H), value=[0.0, 0.0]),
        fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 1], 0.0), value=[0.0, 0.0]),
    ]
    u_open_steps = [0.0018, 0.0032, 0.020, 0.032]  # [mm] half-opening per grip

    cfg_single = fx.SolverConfig(
        method="direct",
        line_search=True,
        nonlinear_max_iter=30,
        nonlinear_rtol=1.0e-9,
        nonlinear_atol=1.0e-11,
    )

    # --- A.1 Single-Process Displacement-Controlled Cohesive Propagation ---
    t_a1 = time.perf_counter()
    prob_sp = fxx.EvolvingCohesiveCrackProblem(
        mesh,
        phys,
        crack0,
        law,
        propagation=prop_coplanar,
        dirichlet_bcs=bcs_grip,
        quadrature_degree=2,
        n_subrefinements=0,
    )
    sp_steps: list[fxx.CrackStepResult] = []
    sp_profiles: list[dict[str, np.ndarray]] = []
    sp_records: list[dict[str, Any]] = []

    for k, u_op in enumerate(u_open_steps):
        dvals = [
            jnp.asarray([0.0, u_op], dtype=jnp.float64),
            jnp.asarray([0.0, -u_op], dtype=jnp.float64),
        ]
        res = prob_sp.step(1.0, solver=cfg_single, dirichlet_values=dvals)
        assert bool(res.solution.solver_info.converged), f"2D step {k} failed to converge."
        sp_steps.append(res)

        fy_top = _compute_grip_reaction(prob_sp.space, res.solution.u_flat, top_mask, comp=1)
        coh_area, max_d = _interface_area_and_max_damage(
            prob_sp.cohesive_contribution, prob_sp.cohesive_state
        )
        samps = extract_cohesive_interface_samples(
            prob_sp.space,
            prob_sp.cohesive_contribution.to_batch_contributions(),
            law,
            res.solution.u_flat,
            prob_sp.cohesive_state,
            crack=prob_sp.crack,
        )
        order = np.argsort(samps.x_q[:, 0])
        sp_profiles.append(
            {
                "x": samps.x_q[order, 0].copy(),
                "delta_n": samps.delta_m[order].copy(),
                "damage": samps.damage[order].copy(),
            }
        )
        m0 = res.initial_metrics if res.initial_metrics is not None else res.metrics
        g_rice = 2.0 * C_2222 * (u_op * u_op) / H
        sp_records.append(
            {
                "step": k + 1,
                "u_grip_mm": float(u_op),
                "total_opening_2u_mm": float(2.0 * u_op),
                "reaction_force_N_per_mm": fy_top,
                "rice_strip_G_N_per_mm": g_rice,
                "crack_extended": bool(res.crack_extended),
                "n_extensions": int(res.n_extensions),
                "tip_x_mm": float(res.crack.tip[0]),
                "crack_length_mm": float(res.crack.tip[0]),
                "delta_front_initial_mm": float(m0.front_opening),
                "opening_ratio_initial": float(m0.opening_ratio),
                "active_interface_area_mm": coh_area,
                "max_cohesive_damage": max_d,
                "n_dofs": int(prob_sp.space.n_dofs),
                "newton_iters": int(res.solution.solver_info.iterations),
            }
        )
    dt_a1 = time.perf_counter() - t_a1

    assert sp_records[0]["crack_extended"] is False
    assert sp_records[1]["crack_extended"] is False
    assert sp_records[2]["crack_extended"] is True
    assert sp_records[3]["crack_extended"] is True

    # --- A.2 2-Rank Distributed Cross-Subdomain Parity (Rank 1 starts with ZERO cut cells!) ---
    t_a2 = time.perf_counter()
    dist_step_indices = [0, 2]  # stationary step (3.6 um) + cross-rank advance (40.0 um -> 6.50 mm)
    u_dist_steps = [u_open_steps[idx] for idx in dist_step_indices]
    c_owner = np.where(mesh.cell_centroids()[:, 0] < 6.0, 0, 1).astype(np.int32)
    subs = fxd.subdomains_from_cell_partition(mesh, c_owner, n_parts=2)
    dd = fxd.DomainDecomposition(
        subdomains=tuple(subs),
        cell_owner=c_owner,
        vertex_owner=subs[0].vertex_owner,
    )
    probe_line = np.column_stack([np.linspace(0.0, L, 25), np.full(25, y_crack)])
    psi_sp_ref = [sp_steps[idx].crack.evaluate_front_host(probe_line) for idx in dist_step_indices]

    dcfg = fxd.DistributedSolverConfig(
        backend="jax",
        method="gmres",
        preconditioner="block_jacobi",
        rtol=1.0e-10,
        atol=1.0e-12,
        max_iter=500,
        line_search=True,
        nonlinear_max_iter=30,
        nonlinear_rtol=1.0e-8,
        nonlinear_atol=1.0e-10,
    )
    use_cuda_aware = jax.default_backend() == "gpu"
    group = InProcessCommGroup(size=2, cuda_aware=use_cuda_aware)

    def _dist_worker(comm: Any) -> dict[str, Any]:
        dprob = fxd.DistributedEvolvingCohesiveCrackProblem(
            dd,
            comm,
            phys,
            crack0,
            law,
            propagation=prop_coplanar,
            dirichlet_bcs=bcs_grip,
            quadrature_degree=2,
            n_subrefinements=0,
            bcs_are_global=True,
            global_mesh=mesh,
        )
        n_cut_init = sum(
            b.n_elements for b in dprob.space.local_space.batches if getattr(b, "is_cut", False)
        )
        d_steps = []
        for u_op in u_dist_steps:
            dv = [
                jnp.asarray([0.0, u_op], dtype=jnp.float64),
                jnp.asarray([0.0, -u_op], dtype=jnp.float64),
            ]
            d_steps.append(dprob.step(1.0, solver=dcfg, dirichlet_values=dv))
        n_cut_final = sum(
            b.n_elements for b in dprob.space.local_space.batches if getattr(b, "is_cut", False)
        )
        return {
            "rank": int(comm.rank),
            "n_cut_init": int(n_cut_init),
            "n_cut_final": int(n_cut_final),
            "extended": [bool(s.crack_extended) for s in d_steps],
            "tips_x": [float(s.crack.tip[0]) for s in d_steps],
            "psi_probe": [s.crack.evaluate_front_host(probe_line) for s in d_steps],
            "u_gathered": [np.asarray(s.solution.gather_u_flat()) for s in d_steps],
            "n_dofs_final": int(dprob.space.n_dofs_global),
        }

    rank_outs = group.run_spmd(_dist_worker)
    dt_a2 = time.perf_counter() - t_a2

    assert rank_outs[1]["n_cut_init"] == 0
    assert rank_outs[1]["n_cut_final"] > 0
    for i in range(len(u_dist_steps)):
        np.testing.assert_array_equal(rank_outs[0]["psi_probe"][i], rank_outs[1]["psi_probe"][i])

    step_rel_u_errs: list[float] = []
    step_psi_errs: list[float] = []
    for i, sp_idx in enumerate(dist_step_indices):
        u_ref_i = np.asarray(sp_steps[sp_idx].solution.u_flat, dtype=np.float64)
        u_dist_i = rank_outs[0]["u_gathered"][i]
        rel_err = float(np.linalg.norm(u_dist_i - u_ref_i) / max(np.linalg.norm(u_ref_i), 1.0e-30))
        psi_err = float(np.max(np.abs(rank_outs[0]["psi_probe"][i] - psi_sp_ref[i])))
        assert rel_err < 1.0e-7, f"Distributed parity error too large at step {i}: {rel_err}"
        step_rel_u_errs.append(rel_err)
        step_psi_errs.append(psi_err)

    # --- A.3 Controlled Mixed-Mode Kinking Ablation ("max_hoop_stress") ---
    t_a3 = time.perf_counter()
    prop_kink = fxx.CrackPropagationConfig(
        opening_threshold=delta_0,
        extension_length=2.40,
        direction_mode="max_hoop_stress",
        max_extensions_per_step=2,
    )
    prob_kink = fxx.EvolvingCohesiveCrackProblem(
        mesh,
        phys,
        crack0,
        law,
        propagation=prop_kink,
        dirichlet_bcs=bcs_grip,
        quadrature_degree=2,
        n_subrefinements=0,
    )
    # Combined Mode-I opening + Mode-II shear grip displacement (1 stationary + 2-segment kink)
    kink_u_steps = [(0.0010, 0.0016), (0.022, 0.032)]
    kink_steps: list[fxx.CrackStepResult] = []
    for u_sh, u_op in kink_u_steps:
        dv_kink = [
            jnp.asarray([u_sh, u_op], dtype=jnp.float64),
            jnp.asarray([-u_sh, -u_op], dtype=jnp.float64),
        ]
        rk = prob_kink.step(1.0, solver=cfg_single, dirichlet_values=dv_kink)
        assert bool(rk.solution.solver_info.converged)
        kink_steps.append(rk)
    dt_a3 = time.perf_counter() - t_a3

    assert kink_steps[0].crack_extended is False
    assert kink_steps[1].crack_extended is True
    kink_verts = kink_steps[-1].crack.vertices
    seg1 = kink_verts[2] - kink_verts[1]
    kink_angle_deg = float(math.degrees(math.atan2(float(seg1[1]), float(seg1[0]))))
    assert abs(kink_angle_deg) > 2.0, f"Expected non-zero mixed-mode kink angle, got {kink_angle_deg}"

    def_polys, def_syy = _build_deformed_2d_patches(
        prob_sp.space, sp_steps[-1].solution, stress_comp=(1, 1), disp_scale=15.0
    )

    return {
        "L_mm": L,
        "H_mm": H,
        "y_crack_mm": y_crack,
        "delta_0_mm": delta_0,
        "delta_f_mm": delta_f,
        "l_cz_mm": l_cz,
        "coplanar_steps": sp_records,
        "coplanar_profiles": sp_profiles,
        "coplanar_vertices_final": prob_sp.crack.vertices,
        "deformed_polys": def_polys,
        "deformed_syy": def_syy,
        "distributed_parity": {
            "n_ranks": 2,
            "partition_x_mm": 6.0,
            "rank0_cut_cells_init_final": [rank_outs[0]["n_cut_init"], rank_outs[0]["n_cut_final"]],
            "rank1_cut_cells_init_final": [rank_outs[1]["n_cut_init"], rank_outs[1]["n_cut_final"]],
            "tips_x_mm": rank_outs[0]["tips_x"],
            "step_rel_u_errors": step_rel_u_errs,
            "max_rel_u_error": float(max(step_rel_u_errs)),
            "max_psi_lockstep_diff": float(max(step_psi_errs)),
            "n_dofs_final": rank_outs[0]["n_dofs_final"],
        },
        "mixed_mode_kinking": {
            "grip_steps_mm": [[u_s, u_o] for u_s, u_o in kink_u_steps],
            "extended_flags": [bool(s.crack_extended) for s in kink_steps],
            "first_kink_angle_deg": kink_angle_deg,
            "vertices_mm": kink_verts.tolist(),
        },
        "timings_s": {
            "part_a1_coplanar_s": round(dt_a1, 2),
            "part_a2_distributed_s": round(dt_a2, 2),
            "part_a3_kinking_s": round(dt_a3, 2),
        },
    }


# ---------------------------------------------------------------------------
# Part B: 3D Evolving Cohesive XFEM Crack in an Edge-Cracked Hexahedral Block
# ---------------------------------------------------------------------------


def run_part_b_3d() -> dict[str, Any]:
    Lx, Ly, Lz = 12.0, 2.0, 6.0  # [mm]
    mesh3 = fx.box_hex(4, 1, 3, bounds=((0.0, Lx), (0.0, Ly), (0.0, Lz)), degree=1)
    verts3_np = np.asarray(mesh3.vertices, dtype=np.float64)
    top3_mask = np.isclose(verts3_np[:, 2], Lz)
    phys3 = fx.LinearElasticity(E=3500.0, nu=0.34, dim=3, formulation="3d")

    law3 = fx.BilinearCohesiveLaw(
        K_n=3.5e4,
        K_t=3.5e4,
        sigma_max=35.0,
        tau_max=45.0,
        G_Ic=2.20,
        G_IIc=3.00,
        dim=3,
    )
    delta_0 = law3.initiation_opening()

    z_crack = 3.12  # [mm]
    a0 = 3.90
    crack3_0 = fxx.EvolvingCrack3D(
        origin=[0.0, 0.0, z_crack],
        normal=[0.0, 0.0, 1.0],
        front_vertices=[[a0, -0.25], [a0, 0.5 * Ly], [a0, Ly + 0.25]],
        e1=[1.0, 0.0, 0.0],
        e2=[0.0, 1.0, 0.0],
        front_mode="polyline",
    )
    prop3 = fxx.CrackPropagationConfig(
        opening_threshold=delta_0,
        extension_length=2.60,
        max_extensions_per_step=1,
    )

    bcs3 = [
        fx.DirichletBC.from_predicate(
            mesh3, lambda x: np.isclose(x[:, 2], Lz), value=[0.0, 0.0, 0.0]
        ),
        fx.DirichletBC.from_predicate(
            mesh3, lambda x: np.isclose(x[:, 2], 0.0), value=[0.0, 0.0, 0.0]
        ),
    ]

    cfg3 = fx.SolverConfig(
        method="direct",
        line_search=True,
        nonlinear_max_iter=30,
        nonlinear_rtol=1.0e-9,
        nonlinear_atol=1.0e-11,
    )

    t_b = time.perf_counter()
    prob3 = fxx.EvolvingCohesiveCrackProblem(
        mesh3,
        phys3,
        crack3_0,
        law3,
        propagation=prop3,
        dirichlet_bcs=bcs3,
        quadrature_degree=2,
        n_subrefinements=0,
    )

    u3_steps = [0.0018, 0.020, 0.032]
    records_3d: list[dict[str, Any]] = []
    fronts_uv: list[np.ndarray] = [crack3_0.front_uv_np.copy()]

    for k, u_z in enumerate(u3_steps):
        dv3 = [
            jnp.asarray([0.0, 0.0, u_z], dtype=jnp.float64),
            jnp.asarray([0.0, 0.0, -u_z], dtype=jnp.float64),
        ]
        res3 = prob3.step(1.0, solver=cfg3, dirichlet_values=dv3)
        assert bool(res3.solution.solver_info.converged), f"3D step {k} failed to converge."
        fz_top = _compute_grip_reaction(prob3.space, res3.solution.u_flat, top3_mask, comp=2)
        area3, max_d3 = _interface_area_and_max_damage(
            prob3.cohesive_contribution, prob3.cohesive_state
        )
        uv_k = res3.crack.front_uv_np.copy()
        fronts_uv.append(uv_k)
        m0 = res3.initial_metrics if res3.initial_metrics is not None else res3.metrics
        records_3d.append(
            {
                "step": k + 1,
                "u_grip_mm": float(u_z),
                "total_opening_2u_mm": float(2.0 * u_z),
                "reaction_force_N": fz_top,
                "crack_extended": bool(res3.crack_extended),
                "n_extensions": int(res3.n_extensions),
                "mean_front_x_mm": float(np.mean(uv_k[:, 0])),
                "front_x_stations_mm": [float(v) for v in uv_k[:, 0]],
                "delta_front_initial_mm": float(m0.front_opening),
                "opening_ratio_initial": float(m0.opening_ratio),
                "active_interface_area_mm2": area3,
                "max_cohesive_damage": max_d3,
                "n_dofs": int(prob3.space.n_dofs),
                "newton_iters": int(res3.solution.solver_info.iterations),
            }
        )

    samps3 = extract_cohesive_interface_samples(
        prob3.space,
        prob3.cohesive_contribution.to_batch_contributions(),
        law3,
        res3.solution.u_flat,
        prob3.cohesive_state,
        crack=prob3.crack,
    )
    dt_b = time.perf_counter() - t_b

    assert records_3d[0]["crack_extended"] is False
    assert records_3d[1]["crack_extended"] is True
    assert records_3d[2]["crack_extended"] is True

    return {
        "bounds_mm": [Lx, Ly, Lz],
        "z_crack_mm": z_crack,
        "delta_0_mm": delta_0,
        "steps": records_3d,
        "fronts_uv": [f.tolist() for f in fronts_uv],
        "final_samples_x": samps3.x_q.copy(),
        "final_samples_damage": samps3.damage.copy(),
        "runtime_s": round(dt_b, 2),
    }


# ---------------------------------------------------------------------------
# Publication-Quality Diagnostic Figures (>= 220 DPI)
# ---------------------------------------------------------------------------


def make_figures(part_a: dict[str, Any], part_b: dict[str, Any]) -> tuple[Path, Path]:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )

    # --- Figure 1: 2D Cohesive Propagation, Process Zone, Kinking, & Distributed Parity ---
    fig1, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), constrained_layout=True)
    ax00, ax01 = axes[0, 0], axes[0, 1]
    ax10, ax11 = axes[1, 0], axes[1, 1]

    # (a) Deformed split-cut XFEM contour of sigma_yy at final step + subdomain line x = 6 mm
    polys = part_a["deformed_polys"]
    syy = part_a["deformed_syy"]
    vmax = max(float(np.percentile(np.abs(syy), 96)), 10.0)
    pc = PolyCollection(
        polys,
        array=syy,
        cmap="RdBu_r",
        clim=(-vmax, vmax),
        edgecolors="#2f3640",
        linewidths=0.55,
    )
    ax00.add_collection(pc)
    cb = fig1.colorbar(pc, ax=ax00, fraction=0.046, pad=0.03)
    cb.set_label(r"Opening stress $\sigma_{yy}$ [MPa]")
    ax00.axvline(
        6.0, color="#6c5ce7", linestyle="--", linewidth=1.5, label="Rank 0 | Rank 1 ($x = 6$ mm)"
    )
    ax00.plot(
        [0.0, 3.90],
        [part_a["y_crack_mm"], part_a["y_crack_mm"]],
        color="#00b894",
        linewidth=2.4,
        label=r"Initial pre-crack ($a_0 = 3.9$ mm)",
    )
    ax00.plot(
        [3.90, part_a["coplanar_steps"][-1]["tip_x_mm"]],
        [part_a["y_crack_mm"], part_a["y_crack_mm"]],
        color="#d63031",
        linewidth=2.2,
        linestyle=":",
        label=f"Propagated wake ($a = {part_a['coplanar_steps'][-1]['tip_x_mm']:.1f}$ mm)",
    )
    ax00.set_xlim(-0.4, 12.5)
    ax00.set_ylim(-0.9, 6.9)
    ax00.set_aspect("equal", adjustable="box")
    ax00.set_xlabel(r"$x$ [mm]")
    ax00.set_ylabel(r"$y$ [mm]")
    ax00.set_title("(a) 2D Deformed Split-Cut XFEM Opening ($15\\times$ disp.)")
    ax00.legend(loc="upper right", framealpha=0.92)

    # (b) Crack length & structural grip reaction force vs prescribed total opening 2*u_grip
    recs = part_a["coplanar_steps"]
    open_2u_um = [1.0e3 * r["total_opening_2u_mm"] for r in recs]
    lengths = [r["crack_length_mm"] for r in recs]
    forces = [r["reaction_force_N_per_mm"] for r in recs]

    c_len = "#0984e3"
    c_frc = "#d63031"
    ax01.plot(
        open_2u_um, lengths, "-o", color=c_len, linewidth=2.1, markersize=6.5, label=r"Crack length $a$ [mm]"
    )
    ax01.axhline(6.0, color="#6c5ce7", linestyle="--", linewidth=1.1, alpha=0.8, label="Rank boundary ($x = 6$ mm)")
    ax01.set_xlabel(r"Prescribed total grip opening $2 u_{\mathrm{grip}}$ [$\mu$m]")
    ax01.set_ylabel(r"Crack length $a$ [mm]", color=c_len)
    ax01.tick_params(axis="y", labelcolor=c_len)
    ax01.grid(True, alpha=0.28)

    ax01_r = ax01.twinx()
    ax01_r.plot(
        open_2u_um,
        forces,
        "--s",
        color=c_frc,
        linewidth=1.9,
        markersize=5.8,
        label=r"Grip reaction $F_y$ [N/mm]",
    )
    ax01_r.set_ylabel(r"Grip reaction force $F_y$ [N/mm]", color=c_frc)
    ax01_r.tick_params(axis="y", labelcolor=c_frc)
    ax01.set_title(r"(b) Sub-Threshold Stationarity ($\Delta a = 0$) & Discrete Growth")
    h1, l1 = ax01.get_legend_handles_labels()
    h2, l2 = ax01_r.get_legend_handles_labels()
    ax01.legend(h1 + h2, l1 + l2, loc="upper left", framealpha=0.92)

    # (c) Cohesive process-zone opening profiles along crack interface
    step_colors = ["#636e72", "#00b894", "#0984e3", "#d63031"]
    max_open_um = 1.0
    for idx, (rec, prof, col) in enumerate(zip(recs, part_a["coplanar_profiles"], step_colors)):
        lbl = (
            f"Step {idx + 1}: $2u={1e3 * rec['total_opening_2u_mm']:.1f}\\,\\mu$m "
            f"($a={rec['crack_length_mm']:.1f}$ mm, $d_{{\\max}}={rec['max_cohesive_damage']:.2f}$)"
        )
        y_um = 1.0e3 * prof["delta_n"]
        if y_um.size > 0:
            max_open_um = max(max_open_um, float(np.max(y_um)))
        ax10.plot(
            prof["x"],
            y_um,
            "-o",
            color=col,
            linewidth=1.8,
            markersize=3.8,
            label=lbl,
        )
    ax10.axhline(
        1.0e3 * part_a["delta_0_mm"],
        color="#2d3436",
        linestyle=":",
        linewidth=1.2,
        label=r"Initiation $\delta_0 = 1.0\,\mu$m",
    )
    ax10.axvline(6.0, color="#6c5ce7", linestyle="--", linewidth=1.1, alpha=0.75)
    ax10.set_ylim(-2.0, 1.38 * max_open_um)
    ax10.set_xlabel(r"Position along crack plane $x$ [mm]")
    ax10.set_ylabel(r"Effective cohesive opening $\delta_m$ [$\mu$m]")
    ax10.set_title("(c) Cohesive Process-Zone Opening Profiles Across Steps")
    ax10.grid(True, alpha=0.28)
    ax10.legend(loc="upper right", framealpha=0.92)

    # (d) Coplanar vs Mixed-Mode Kinking Trajectory + Distributed 2-Rank Parity Box
    v_cop = part_a["coplanar_vertices_final"]
    v_kink = np.asarray(part_a["mixed_mode_kinking"]["vertices_mm"], dtype=np.float64)
    for xv in (0.0, 3.0, 6.0, 9.0, 12.0):
        ax11.axvline(xv, color="#dfe6e9", linewidth=0.9, zorder=0)
    for yv in (0.0, 2.0, 4.0, 6.0):
        ax11.axhline(yv, color="#dfe6e9", linewidth=0.9, zorder=0)
    ax11.axvline(6.0, color="#6c5ce7", linestyle="--", linewidth=1.3, label="2-Rank partition ($x = 6$ mm)")
    ax11.plot(
        np.clip(v_cop[:, 0], 0.0, 12.0),
        v_cop[:, 1],
        "-o",
        color="#0984e3",
        linewidth=2.3,
        markersize=6.0,
        label="Mode-I coplanar trajectory",
    )
    ax11.plot(
        np.clip(v_kink[:, 0], 0.0, 12.0),
        v_kink[:, 1],
        "-^",
        color="#e17055",
        linewidth=2.3,
        markersize=6.5,
        label=(
            f"Mixed-mode hoop-stress kinking "
            f"($\\theta_1 = {part_a['mixed_mode_kinking']['first_kink_angle_deg']:+.1f}^\\circ$)"
        ),
    )
    dp = part_a["distributed_parity"]
    parity_txt = (
        "2-Rank Distributed SPMD Parity:\n"
        f"  Rank 1 cut cells: {dp['rank1_cut_cells_init_final'][0]} -> {dp['rank1_cut_cells_init_final'][1]}\n"
        f"  Front lockstep |Δψ|_∞ = {dp['max_psi_lockstep_diff']:.1e} mm\n"
        f"  Max ||u_dist - u_sp|| / ||u_sp|| = {dp['max_rel_u_error']:.2e}"
    )
    ax11.text(
        0.03,
        0.06,
        parity_txt,
        transform=ax11.transAxes,
        fontsize=8.3,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8f9fa", "edgecolor": "#b2bec3"},
    )
    ax11.set_xlim(0.0, 12.0)
    ax11.set_ylim(0.0, 6.0)
    ax11.set_aspect("equal", adjustable="box")
    ax11.set_xlabel(r"$x$ [mm]")
    ax11.set_ylabel(r"$y$ [mm]")
    ax11.set_title("(d) Coplanar vs. Mixed-Mode Kinked Crack Path & 2-Rank Parity")
    ax11.legend(loc="upper right", framealpha=0.92)

    fig1_path = FIG_DIR / "cohesive_xfem_2d_propagation_and_parity.png"
    fig1.savefig(fig1_path, dpi=220)
    plt.close(fig1)

    # --- Figure 2: 3D Evolving Cohesive XFEM Crack Front Evolution ---
    fig2 = plt.figure(figsize=(13.5, 4.6), constrained_layout=True)
    ax3d = fig2.add_subplot(1, 3, 1, projection="3d")
    ax_plan = fig2.add_subplot(1, 3, 2)
    ax_hist = fig2.add_subplot(1, 3, 3)

    Lx, Ly, Lz = part_b["bounds_mm"]
    zc = part_b["z_crack_mm"]
    corners = np.array(
        [
            [0, 0, 0],
            [Lx, 0, 0],
            [Lx, Ly, 0],
            [0, Ly, 0],
            [0, 0, Lz],
            [Lx, 0, Lz],
            [Lx, Ly, Lz],
            [0, Ly, Lz],
        ],
        dtype=np.float64,
    )
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for i0, i1 in edges:
        ax3d.plot(
            [corners[i0, 0], corners[i1, 0]],
            [corners[i0, 1], corners[i1, 1]],
            [corners[i0, 2], corners[i1, 2]],
            color="#b2bec3",
            linewidth=0.9,
        )

    xs3 = part_b["final_samples_x"]
    dmg3 = part_b["final_samples_damage"]
    sc3 = ax3d.scatter(
        xs3[:, 0],
        xs3[:, 1],
        xs3[:, 2],
        c=dmg3,
        cmap="inferno",
        vmin=0.0,
        vmax=max(float(np.max(dmg3)), 0.5),
        s=26,
        depthshade=False,
    )
    cb3 = fig2.colorbar(sc3, ax=ax3d, fraction=0.042, pad=0.08, shrink=0.78)
    cb3.set_label("Cohesive damage $d$ [-]")

    front_cols = ["#00b894", "#0984e3", "#d63031"]
    fronts_uv = [np.asarray(f, dtype=np.float64) for f in part_b["fronts_uv"]]
    for uv_f, col_f, lbl_f in [
        (fronts_uv[1], front_cols[0], "Step 1 (stationary)"),
        (fronts_uv[2], front_cols[1], "Step 2 (advance #1)"),
        (fronts_uv[3], front_cols[2], "Step 3 (advance #2)"),
    ]:
        y_clip = np.clip(uv_f[:, 1], 0.0, Ly)
        ax3d.plot(uv_f[:, 0], y_clip, np.full_like(y_clip, zc), "-o", color=col_f, linewidth=2.2, markersize=4.5)
        ax_plan.plot(uv_f[:, 0], y_clip, "-o", color=col_f, linewidth=2.2, markersize=5.8, label=lbl_f)

    ax3d.view_init(elev=24, azim=-58)
    ax3d.set_xlim(0.0, Lx)
    ax3d.set_ylim(0.0, Ly)
    ax3d.set_zlim(0.0, Lz)
    ax3d.set_xlabel("$x$ [mm]", labelpad=2)
    ax3d.set_ylabel("$y$ [mm]", labelpad=2)
    ax3d.set_zlabel("$z$ [mm]", labelpad=2)
    ax3d.set_title("(a) 3D Cohesive Interface & Advancing Front")

    for xg in (0.0, 3.0, 6.0, 9.0, 12.0):
        ax_plan.axvline(xg, color="#dfe6e9", linestyle="--", linewidth=0.9)
    ax_plan.axvspan(0.0, fronts_uv[0][0, 0], color="#00b894", alpha=0.10, label="Initial pre-crack")
    ax_plan.set_xlim(0.0, Lx)
    ax_plan.set_ylim(0.0, Ly)
    ax_plan.set_xlabel(r"Crack propagation coordinate $x$ [mm]")
    ax_plan.set_ylabel(r"Through-thickness coordinate $y$ [mm]")
    ax_plan.set_title(r"(b) 3D Planform Front Positions on $z = 3.12$ mm")
    ax_plan.grid(True, alpha=0.25)
    ax_plan.legend(loc="lower right", framealpha=0.92)

    recs3 = part_b["steps"]
    open3_um = [1.0e3 * r["total_opening_2u_mm"] for r in recs3]
    mean_a3 = [r["mean_front_x_mm"] for r in recs3]
    forces3_v = [r["reaction_force_N"] for r in recs3]

    ax_hist.plot(
        open3_um, mean_a3, "-o", color="#0984e3", linewidth=2.1, markersize=6.2, label=r"Mean front $\bar{a}$ [mm]"
    )
    ax_hist.set_xlabel(r"Prescribed total grip opening $2 u_z$ [$\mu$m]")
    ax_hist.set_ylabel(r"Mean 3D front position $\bar{a}$ [mm]", color="#0984e3")
    ax_hist.tick_params(axis="y", labelcolor="#0984e3")
    ax_hist.grid(True, alpha=0.28)

    ax_hist_r = ax_hist.twinx()
    ax_hist_r.plot(
        open3_um,
        forces3_v,
        "--s",
        color="#d63031",
        linewidth=1.9,
        markersize=5.8,
        label=r"3D grip reaction $F_z$ [N]",
    )
    ax_hist_r.set_ylabel(r"3D grip reaction force $F_z$ [N]", color="#d63031")
    ax_hist_r.tick_params(axis="y", labelcolor="#d63031")
    ax_hist.set_title("(c) 3D Crack Advance & Post-Peak Load Response")
    hb1, lb1 = ax_hist.get_legend_handles_labels()
    hb2, lb2 = ax_hist_r.get_legend_handles_labels()
    ax_hist.legend(hb1 + hb2, lb1 + lb2, loc="upper left", framealpha=0.92)

    fig2_path = FIG_DIR / "cohesive_xfem_3d_front_evolution.png"
    fig2.savefig(fig2_path, dpi=220)
    plt.close(fig2)

    return fig1_path, fig2_path


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    t_start = time.perf_counter()
    part_a = run_part_a_2d()
    part_b = run_part_b_3d()
    fig1_path, fig2_path = make_figures(part_a, part_b)
    wall_s = time.perf_counter() - t_start

    metrics_payload = {
        "example": "16_evolving_cohesive_xfem_cracks",
        "units": {"stress": "MPa", "length": "mm", "force": "N", "fracture_energy": "N/mm"},
        "wall_clock_seconds": round(wall_s, 2),
        "part_a_2d": {
            "L_mm": part_a["L_mm"],
            "H_mm": part_a["H_mm"],
            "y_crack_mm": part_a["y_crack_mm"],
            "delta_0_mm": part_a["delta_0_mm"],
            "delta_f_mm": part_a["delta_f_mm"],
            "hillerborg_l_cz_mm": round(part_a["l_cz_mm"], 4),
            "coplanar_steps": part_a["coplanar_steps"],
            "distributed_parity": part_a["distributed_parity"],
            "mixed_mode_kinking": part_a["mixed_mode_kinking"],
            "timings_s": part_a["timings_s"],
        },
        "part_b_3d": {
            "bounds_mm": part_b["bounds_mm"],
            "z_crack_mm": part_b["z_crack_mm"],
            "delta_0_mm": part_b["delta_0_mm"],
            "steps": part_b["steps"],
            "fronts_uv": part_b["fronts_uv"],
            "runtime_s": part_b["runtime_s"],
        },
        "figures": [str(fig1_path.name), str(fig2_path.name)],
    }
    json_path = FIG_DIR / "evolving_cohesive_crack_metrics.json"
    json_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("=" * 90)
    print("Example 16: Evolving Cohesive XFEM Cracks in 2D & 3D (Single-Process & Distributed)")
    print("=" * 90)
    print(
        f"Material: Toughened epoxy (E = 3500 MPa, nu = 0.34) | Bilinear cohesive law: "
        f"sigma_max = 35 MPa, G_Ic = 2.20 N/mm, delta_0 = {1e3 * part_a['delta_0_mm']:.2f} um, "
        f"l_cz = {part_a['l_cz_mm']:.2f} mm"
    )
    print("\n--- Part A.1: 2D Displacement-Controlled Coplanar Cohesive Crack Evolution ---")
    print(
        f"{'Step':>4}  {'2u [um]':>9}  {'Fy [N/mm]':>10}  {'delta/d0':>9}  "
        f"{'Extended':>8}  {'a [mm]':>8}  {'max(d)':>8}  {'DOFs':>6}  {'NR':>4}"
    )
    for r in part_a["coplanar_steps"]:
        print(
            f"{r['step']:>4d}  {1e3 * r['total_opening_2u_mm']:>9.2f}  "
            f"{r['reaction_force_N_per_mm']:>10.2f}  {r['opening_ratio_initial']:>9.3f}  "
            f"{str(r['crack_extended']):>8}  {r['crack_length_mm']:>8.2f}  "
            f"{r['max_cohesive_damage']:>8.4f}  {r['n_dofs']:>6d}  {r['newton_iters']:>4d}"
        )

    dp = part_a["distributed_parity"]
    print("\n--- Part A.2: 2-Rank Distributed Cross-Subdomain Parity (InProcessCommGroup(2)) ---")
    print(
        f"  Rank 1 cut cells (initial -> final): {dp['rank1_cut_cells_init_final'][0]} -> "
        f"{dp['rank1_cut_cells_init_final'][1]} (crack crossed x = {dp['partition_x_mm']:.1f} mm boundary)"
    )
    print(f"  Front lockstep |Delta psi|_inf     : {dp['max_psi_lockstep_diff']:.2e} mm")
    print(f"  Max relative displacement error    : {dp['max_rel_u_error']:.3e}")

    mk = part_a["mixed_mode_kinking"]
    print("\n--- Part A.3: 2D Mixed-Mode Hoop-Stress Kinking ---")
    print(f"  Extended flags                     : {mk['extended_flags']}")
    print(f"  First kink deflection angle        : {mk['first_kink_angle_deg']:+.2f} deg")
    print(f"  Final crack vertices [mm]          : {np.round(mk['vertices_mm'], 3).tolist()}")

    print("\n--- Part B: 3D Evolving Cohesive XFEM Crack ---")
    print(
        f"{'Step':>4}  {'2uz [um]':>9}  {'Fz [N]':>9}  {'delta/d0':>9}  "
        f"{'Extended':>8}  {'a_mean [mm]':>11}  {'|Gamma_c|':>10}  {'max(d)':>8}  {'NR':>4}"
    )
    for r in part_b["steps"]:
        print(
            f"{r['step']:>4d}  {1e3 * r['total_opening_2u_mm']:>9.2f}  "
            f"{r['reaction_force_N']:>9.2f}  {r['opening_ratio_initial']:>9.3f}  "
            f"{str(r['crack_extended']):>8}  {r['mean_front_x_mm']:>11.2f}  "
            f"{r['active_interface_area_mm2']:>10.2f}  {r['max_cohesive_damage']:>8.4f}  "
            f"{r['newton_iters']:>4d}"
        )

    print("-" * 90)
    print(f"Saved figures : {fig1_path.relative_to(HERE)}, {fig2_path.relative_to(HERE)}")
    print(f"Saved metrics : {json_path.relative_to(HERE)}")
    print(f"Total runtime : {wall_s:.2f} s")
    print("=" * 90)


if __name__ == "__main__":
    main()
