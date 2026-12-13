"""Isolated-process GPU scaling benchmark 1: 3D Halpin-Tsai Functionally Graded Composite Elasticity.

Compares VRAM-bounded assembled ``operator="csr"`` ELLPACK Block-Jacobi PCG against
memory-lean ``operator="matrix_free"`` Block-Jacobi PCG (powered by ``femx``'s
>50x leaner direct nodal diagonal block extraction) up to 64^3 Hex8 elements
(823,875 DOFs) in ``float64`` on a single 6 GiB GPU.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import psutil

import femx as fx

jax.config.update("jax_enable_x64", True)


def _closed_form_3x3_compliance_inv(
    E_x: jax.Array,
    E_y: jax.Array,
    E_z: jax.Array,
    nu_xy: jax.Array,
    nu_yz: jax.Array,
    nu_xz: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact closed-form symmetric 3x3 normal stiffness entries ``(d11, d22, d33, d12, d13, d23)``."""
    s11 = 1.0 / E_x
    s22 = 1.0 / E_y
    s33 = 1.0 / E_z
    s12 = -nu_xy / E_x
    s13 = -nu_xz / E_x
    s23 = -nu_yz / E_y

    c11 = s22 * s33 - s23 * s23
    c22 = s11 * s33 - s13 * s13
    c33 = s11 * s22 - s12 * s12
    c12 = s13 * s23 - s12 * s33
    c13 = s12 * s23 - s13 * s22
    c23 = s12 * s13 - s11 * s23

    inv_det = 1.0 / (s11 * c11 + s12 * c12 + s13 * c13)
    return (
        c11 * inv_det,
        c22 * inv_det,
        c33 * inv_det,
        c12 * inv_det,
        c13 * inv_det,
        c23 * inv_det,
    )


class OrthotropicComposite3D(fx.PhysicsModel):
    """Memory-lean 3D rotated orthotropic elasticity for large-scale Halpin-Tsai FGM solves.

    Evaluates ``residual_integrand`` directly in local 3x3 material coordinates
    (zero 4th-order ``(E, Q, 3, 3, 3, 3)`` allocation inside matrix-free CG matvecs!)
    while providing exact ``material_tangent`` for CSR assembly and single-einsum
    ``assemble_nodal_diagonal_blocks`` Block-Jacobi preconditioning.
    """

    dim: int = 3
    n_components: int = 3
    is_linear: bool = True
    is_symmetric: bool = True

    def __init__(self) -> None:
        self._default_params = fx.halpin_tsai_orthotropic(
            0.5, E_f=230.0, nu_f=0.20, E_m=3.8, nu_m=0.36, dim=3, angle_deg=0.0
        )

    def default_params(self) -> dict[str, jax.Array]:
        return dict(self._default_params)

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[None, jax.Array]:
        del u_q, x_q
        p = self._default_params if params is None else params
        eps = 0.5 * (grad_u_q + jnp.swapaxes(grad_u_q, -1, -2))

        rad = jnp.deg2rad(p["angle_deg"])
        c = jnp.cos(rad)
        s = jnp.sin(rad)

        # Rotate symmetric strain to local fiber frame about z: eps_loc = R^T @ eps @ R
        e00, e11, e22 = eps[..., 0, 0], eps[..., 1, 1], eps[..., 2, 2]
        e01, e02, e12 = eps[..., 0, 1], eps[..., 0, 2], eps[..., 1, 2]
        c2, s2, cs = c * c, s * s, c * s

        el00 = c2 * e00 + s2 * e11 + 2.0 * cs * e01
        el11 = s2 * e00 + c2 * e11 - 2.0 * cs * e01
        el22 = e22
        el01 = -cs * e00 + cs * e11 + (c2 - s2) * e01
        el02 = c * e02 + s * e12
        el12 = -s * e02 + c * e12

        d11, d22, d33, d12, d13, d23 = _closed_form_3x3_compliance_inv(
            p["E_x"], p["E_y"], p["E_z"], p["nu_xy"], p["nu_yz"], p["nu_xz"]
        )
        sl00 = d11 * el00 + d12 * el11 + d13 * el22
        sl11 = d12 * el00 + d22 * el11 + d23 * el22
        sl22 = d13 * el00 + d23 * el11 + d33 * el22
        sl01 = 2.0 * p["G_xy"] * el01
        sl02 = 2.0 * p["G_xz"] * el02
        sl12 = 2.0 * p["G_yz"] * el12

        # Rotate Cauchy stress back to global coordinates: sig = R @ sig_loc @ R^T
        sg00 = c2 * sl00 + s2 * sl11 - 2.0 * cs * sl01
        sg11 = s2 * sl00 + c2 * sl11 + 2.0 * cs * sl01
        sg22 = sl22
        sg01 = cs * (sl00 - sl11) + (c2 - s2) * sl01
        sg02 = c * sl02 - s * sl12
        sg12 = s * sl02 + c * sl12

        sig = jnp.stack(
            [
                jnp.stack([sg00, sg01, sg02], axis=-1),
                jnp.stack([sg01, sg11, sg12], axis=-1),
                jnp.stack([sg02, sg12, sg22], axis=-1),
            ],
            axis=-2,
        )
        return None, sig

    def material_tangent(self, x_q: jax.Array, params: Any) -> jax.Array:
        p = self._default_params if params is None else params
        d11, d22, d33, d12, d13, d23 = _closed_form_3x3_compliance_inv(
            p["E_x"], p["E_y"], p["E_z"], p["nu_xy"], p["nu_yz"], p["nu_xz"]
        )
        gxy, gyz, gxz = p["G_xy"], p["G_yz"], p["G_xz"]
        rad = jnp.deg2rad(p["angle_deg"])
        c = jnp.cos(rad)
        s = jnp.sin(rad)
        c2, s2, cs = c * c, s * s, c * s
        c4, s4, c2s2 = c2 * c2, s2 * s2, c2 * s2

        # Exact closed-form z-rotated 3D orthotropic stiffness entries (zero temporary 9x9 GEMMs!)
        C1111 = c4 * d11 + s4 * d22 + 2.0 * c2s2 * (d12 + 2.0 * gxy)
        C2222 = s4 * d11 + c4 * d22 + 2.0 * c2s2 * (d12 + 2.0 * gxy)
        C1122 = c2s2 * (d11 + d22 - 4.0 * gxy) + (c4 + s4) * d12
        C1133 = c2 * d13 + s2 * d23
        C2233 = s2 * d13 + c2 * d23
        C3333 = d33
        C1212 = c2s2 * (d11 + d22 - 2.0 * d12) + ((c2 - s2) ** 2) * gxy
        C1112 = cs * (c2 * d11 - s2 * d22 - (c2 - s2) * (d12 + 2.0 * gxy))
        C2212 = cs * (s2 * d11 - c2 * d22 + (c2 - s2) * (d12 + 2.0 * gxy))
        C3312 = cs * (d13 - d23)
        C2323 = s2 * gxz + c2 * gyz
        C1313 = c2 * gxz + s2 * gyz
        C1323 = cs * (gxz - gyz)

        bshape = x_q.shape[:2]
        C = jnp.zeros(bshape + (3, 3, 3, 3), dtype=jnp.float64)
        C = C.at[..., 0, 0, 0, 0].set(C1111)
        C = C.at[..., 1, 1, 1, 1].set(C2222)
        C = C.at[..., 2, 2, 2, 2].set(C3333)
        for i, j, val in ((0, 1, C1122), (0, 2, C1133), (1, 2, C2233)):
            C = C.at[..., i, i, j, j].set(val)
            C = C.at[..., j, j, i, i].set(val)
        for a, b, val in ((0, 0, C1112), (1, 1, C2212), (2, 2, C3312)):
            for p_i, q_i in ((0, 1), (1, 0)):
                C = C.at[..., a, b, p_i, q_i].set(val)
                C = C.at[..., p_i, q_i, a, b].set(val)
        for p_i, q_i in ((0, 1), (1, 0)):
            for r_i, s_i in ((0, 1), (1, 0)):
                C = C.at[..., p_i, q_i, r_i, s_i].set(C1212)
        for p_i, q_i in ((1, 2), (2, 1)):
            for r_i, s_i in ((1, 2), (2, 1)):
                C = C.at[..., p_i, q_i, r_i, s_i].set(C2323)
        for p_i, q_i in ((0, 2), (2, 0)):
            for r_i, s_i in ((0, 2), (2, 0)):
                C = C.at[..., p_i, q_i, r_i, s_i].set(C1313)
        for p_i, q_i in ((0, 2), (2, 0)):
            for r_i, s_i in ((1, 2), (2, 1)):
                C = C.at[..., p_i, q_i, r_i, s_i].set(C1323)
                C = C.at[..., r_i, s_i, p_i, q_i].set(C1323)
        return C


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


def run_case(n: int, operator: str) -> dict[str, object]:
    t_setup0 = time.perf_counter()

    Lx, Ly, Lz = 1.0, 1.0, 1.0
    mesh = fx.box_hex(n, n, n, bounds=((0.0, Lx), (0.0, Ly), (0.0, Lz)), degree=1)
    space = fx.FunctionSpace(mesh, n_components=3)

    E_f, nu_f = 230.0, 0.20
    E_m, nu_m = 3.8, 0.36
    base_ortho = OrthotropicComposite3D()

    def fgm_3d_map(x_q: jax.Array) -> dict[str, jax.Array]:
        xn = x_q[..., 0]
        yn = x_q[..., 1]
        zn = x_q[..., 2]
        r2 = (yn - 0.5) ** 2 + (zn - 0.5) ** 2
        vf = jnp.clip(0.22 + 0.42 * (1.0 - 0.5 * xn) * (1.0 - 1.2 * r2), 0.10, 0.75)
        angle = 25.0 * jnp.cos(math.pi * xn) * jnp.sin(math.pi * yn)
        return fx.halpin_tsai_orthotropic(
            vf, E_f=E_f, nu_f=nu_f, E_m=E_m, nu_m=nu_m, dim=3, angle_deg=angle
        )

    het_phys = fx.HeterogeneousPhysics(base_ortho, fgm_3d_map, vectorized_base=True)

    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0, 0.0]),
        fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], Lx), value=[0.0, 0.0, 0.0]),
    ]
    body_load = lambda x: np.column_stack(
        [
            0.50 * np.sin(math.pi * x[:, 0]),
            -1.20 * np.ones(x.shape[0], dtype=np.float64),
            0.80 * (x[:, 1] - 0.5),
        ]
    )

    prob = fx.Problem(space, het_phys, dirichlet_bcs=bcs, body_force=body_load)
    cfg = fx.SolverConfig(
        method="cg",
        preconditioner="block_jacobi",
        operator=operator,  # type: ignore[arg-type]
        rtol=1e-8,
        atol=1e-11,
        max_iter=2000,
    )

    # Warm-up pass (compiles XLA kernels and verifies convergence)
    sol_warm = prob.solve(cfg)
    jax.block_until_ready(sol_warm.u_flat)
    setup_time_s = time.perf_counter() - t_setup0

    # Steady-state GPU solve timing
    t_solve0 = time.perf_counter()
    sol = prob.solve(cfg)
    jax.block_until_ready(sol.u_flat)
    solve_time_s = time.perf_counter() - t_solve0

    converged = bool(sol.solver_info.converged)
    if not converged:
        raise RuntimeError(
            f"3D composite solve failed to converge at {n}^3 ({operator}): {sol.solver_info}"
        )

    u_max = float(jnp.max(jnp.linalg.norm(sol.u, axis=-1)))
    jax_peak_mib = query_jax_peak_vram_mib()
    smi_mib = query_nvidia_smi_mib()
    rss_mib = float(psutil.Process(os.getpid()).memory_info().rss) / float(1024**2)

    result = {
        "benchmark": "3d_heterogeneous_composite",
        "operator": operator,
        "mesh_shape": f"{n}x{n}x{n}",
        "nx": int(n),
        "n_elements": int(mesh.n_cells),
        "n_nodes": int(mesh.n_vertices),
        "n_dofs": int(space.n_dofs),
        "setup_time_s": round(setup_time_s, 4),
        "solve_time_s": round(solve_time_s, 4),
        "iterations": int(sol.solver_info.iterations),
        "residual_norm": float(sol.solver_info.residual_norm),
        "max_displacement": u_max,
        "converged": converged,
        "jax_peak_vram_mib": round(jax_peak_mib, 2),
        "nvidia_smi_used_mib": round(smi_mib, 2),
        "host_rss_mib": round(rss_mib, 2),
        "backend": jax.default_backend(),
    }
    print(
        f"[3d_composite | {operator:11s} | {n:2d}^3] "
        f"DOFs={space.n_dofs:7,d} | iters={result['iterations']:4d} | "
        f"solve={solve_time_s:6.3f}s (setup+JIT={setup_time_s:6.2f}s) | "
        f"JAX_VRAM={jax_peak_mib:7.1f} MiB | RSS={rss_mib:7.1f} MiB"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=20, help="Cubic Hex8 grid resolution N (N x N x N).")
    parser.add_argument(
        "--operator",
        choices=("csr", "matrix_free"),
        default="matrix_free",
        help="Linear operator assembly strategy.",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output file path.")
    args = parser.parse_args()

    res = run_case(args.n, args.operator)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
