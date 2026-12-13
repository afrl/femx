"""Isolated-process GPU scaling benchmark 2: 3D Finite-Strain MLConstitutiveModel + MLSolverInitializer.

Scales a 3D finite-strain hyperelastic twisting & stretching cube modeled via
``fx.MockMLConstitutiveModel`` (differentiated via ``jax.grad`` and matrix-free
``jax.jvp`` Newton-PCG) and compares Newton-Raphson iteration counts and wall
times between zero initialization and ``fx.MockMLSolverInitializer.from_linear_surrogate``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np
import psutil

import femx as fx

jax.config.update("jax_enable_x64", True)


def query_nvidia_smi_mib() -> float:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        first = proc.stdout.strip().splitlines()[0].strip()
        return float(first)
    except Exception:
        return 0.0


def query_jax_peak_vram_mib() -> float:
    devs = jax.devices()
    if not devs or not hasattr(devs[0], "memory_stats"):
        return 0.0
    stats = devs[0].memory_stats()
    if not isinstance(stats, dict):
        return 0.0
    return float(stats.get("peak_bytes_in_use", 0)) / float(1024**2)


def run_case(n: int) -> dict[str, object]:
    t_setup0 = time.perf_counter()

    mesh = fx.unit_cube_hex(n, n, n, degree=1)
    space = fx.FunctionSpace(mesh, n_components=3)

    E_val, nu_val = 25.0, 0.33
    ml_phys = fx.MockMLConstitutiveModel.from_hyperelastic(
        E=E_val, nu=nu_val, dim=3, model="neo_hookean"
    )
    lin_phys = fx.LinearElasticity(E=E_val, nu=nu_val, dim=3, formulation="3d")

    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 2], 0.0), value=[0.0, 0.0, 0.0]),
    ]

    # Volumetric finite-strain bending + axial stretch + mild torsion (F(0) = I, SPD tangent!)
    tau_twist = 2.5
    f_bend = 3.2
    f_axial = 5.5

    def twist_bend_body_load(x: np.ndarray) -> np.ndarray:
        xc = x[:, 0] - 0.5
        yc = x[:, 1] - 0.5
        zf = x[:, 2]
        fx_v = (-tau_twist * yc + f_bend) * zf
        fy_v = (tau_twist * xc) * zf
        fz_v = f_axial * zf
        return np.column_stack([fx_v, fy_v, fz_v])

    surr_cfg = fx.SolverConfig(
        method="cg",
        preconditioner="block_jacobi",
        operator="matrix_free",
        rtol=1e-6,
        atol=1e-9,
        max_iter=1000,
    )
    ml_init = fx.MockMLSolverInitializer.from_linear_surrogate(lin_phys, solver=surr_cfg)

    prob = fx.Problem(space, ml_phys, dirichlet_bcs=bcs, body_force=twist_bend_body_load)
    # Use fixed absolute residual tolerance (nonlinear_rtol=0.0, nonlinear_atol=1e-8) so
    # both initializers converge to the exact same physical residual norm ||R(u*)||_2 <= 1e-8
    # (preventing rtol * ||R(u0)|| from penalizing a much smaller initial residual ||R(u0_ml)||!).
    nl_cfg = fx.SolverConfig(
        method="cg",
        preconditioner="block_jacobi",
        operator="matrix_free",
        rtol=1e-8,
        atol=1e-11,
        max_iter=1000,
        nonlinear_max_iter=25,
        nonlinear_rtol=0.0,
        nonlinear_atol=1e-8,
    )

    # Warm-up JIT compilation for both u0=zeros and u0=predicted paths (identical XLA signature when u0 is passed!)
    u0_zero = space.zeros()
    u0_ml_warm = ml_init.predict_u0(prob)
    jax.block_until_ready(u0_ml_warm)
    sol_warm = prob.solve(nl_cfg, u0=u0_ml_warm)
    jax.block_until_ready(sol_warm.u_flat)
    setup_time_s = time.perf_counter() - t_setup0

    # 1. Steady-state Zero-Initialized Matrix-Free Newton-PCG Solve
    t_z0 = time.perf_counter()
    sol_zero = prob.solve(nl_cfg, u0=u0_zero)
    jax.block_until_ready(sol_zero.u_flat)
    solve_zero_s = time.perf_counter() - t_z0

    # 2. Steady-state ML-Initialized Matrix-Free Newton-PCG Solve (including surrogate prediction!)
    t_ml0 = time.perf_counter()
    u0_ml = ml_init.predict_u0(prob)
    jax.block_until_ready(u0_ml)
    t_surr_s = time.perf_counter() - t_ml0

    t_nl0 = time.perf_counter()
    sol_ml = prob.solve(nl_cfg, u0=u0_ml)
    jax.block_until_ready(sol_ml.u_flat)
    t_newton_ml_s = time.perf_counter() - t_nl0
    solve_ml_total_s = t_surr_s + t_newton_ml_s

    if not (bool(sol_zero.solver_info.converged) and bool(sol_ml.solver_info.converged)):
        raise RuntimeError(
            f"Nonlinear ML hyperelastic solve did not converge at {n}^3: "
            f"zero={sol_zero.solver_info}, ml={sol_ml.solver_info}"
        )

    eq_rel_diff = float(
        jnp.linalg.norm(sol_ml.u_flat - sol_zero.u_flat)
        / jnp.maximum(jnp.linalg.norm(sol_zero.u_flat), 1e-30)
    )
    iters_zero = int(sol_zero.solver_info.iterations)
    iters_ml = int(sol_ml.solver_info.iterations)
    if iters_ml >= iters_zero:
        raise RuntimeError(
            f"Expected ML initializer to reduce Newton iterations at {n}^3, "
            f"got ml={iters_ml} vs zero={iters_zero}"
        )

    jax_peak_mib = query_jax_peak_vram_mib()
    smi_mib = query_nvidia_smi_mib()
    rss_mib = float(psutil.Process(os.getpid()).memory_info().rss) / float(1024**2)

    result = {
        "benchmark": "3d_nonlinear_ml_hyperelastic",
        "operator": "matrix_free",
        "mesh_shape": f"{n}x{n}x{n}",
        "nx": int(n),
        "n_elements": int(mesh.n_cells),
        "n_nodes": int(mesh.n_vertices),
        "n_dofs": int(space.n_dofs),
        "setup_time_s": round(setup_time_s, 4),
        "solve_time_s": round(solve_ml_total_s, 4),
        "newton_ml_time_s": round(t_newton_ml_s, 4),
        "surrogate_init_time_s": round(t_surr_s, 4),
        "solve_time_zero_init_s": round(solve_zero_s, 4),
        "iterations": iters_ml,
        "iterations_zero_init": iters_zero,
        "iteration_reduction_pct": round(100.0 * (iters_zero - iters_ml) / max(iters_zero, 1), 1),
        "residual_norm": float(sol_ml.solver_info.residual_norm),
        "equilibrium_rel_diff": eq_rel_diff,
        "converged": True,
        "jax_peak_vram_mib": round(jax_peak_mib, 2),
        "nvidia_smi_used_mib": round(smi_mib, 2),
        "host_rss_mib": round(rss_mib, 2),
        "backend": jax.default_backend(),
    }
    print(
        f"[3d_ml_hyper  | matrix_free | {n:2d}^3] "
        f"DOFs={space.n_dofs:7,d} | Newton iters: zero={iters_zero:2d} -> ML={iters_ml:2d} | "
        f"time: zero={solve_zero_s:6.3f}s -> ML={solve_ml_total_s:6.3f}s | "
        f"JAX_VRAM={jax_peak_mib:7.1f} MiB | RSS={rss_mib:7.1f} MiB"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=12, help="Cubic Hex8 grid resolution N (N x N x N).")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output file path.")
    args = parser.parse_args()

    res = run_case(args.n)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
