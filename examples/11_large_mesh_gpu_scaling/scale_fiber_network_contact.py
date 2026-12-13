"""Isolated-process GPU scaling benchmark 3: 3D Multi-Tow Beam Network + JaxHash Spatial Contact.

Scales a 3D hexagonally close-packed wavy multi-fiber tow (``fx.Beam3DPhysics``
corotational 6-DOF/node beams + ``fx.jax_hash_contact_batch`` pure-JAX GPU spatial
hashing + ``fx.JaxHashContactContribution`` smooth gap-parameterized penalty contact)
from ~6,000 DOFs up to 155,000+ DOFs in ``float64``.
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
from femx.fiber import raise_if_jax_hash_contact_capacity_exhausted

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


def build_wavy_hex_bundle(
    hex_rings: int,
    n_elem_per_fiber: int,
    *,
    diameter: float = 0.12,
    pitch_ratio: float = 1.03,
    length: float = 2.4,
) -> fx.FiberBundleMesh:
    pitch = diameter * pitch_ratio
    radius = float(hex_rings) * pitch + 1e-9
    yz_centers = fx.hex_pack(radius_or_layers=radius, pitch=pitch)
    n_fibers = yz_centers.shape[0]

    x0 = np.column_stack([np.zeros(n_fibers, dtype=np.float64), yz_centers])
    x1 = np.column_stack([np.full(n_fibers, length, dtype=np.float64), yz_centers])

    # Mild radial inward crimp sin(pi * x / L) so neighboring fibers gently press into contact
    s_nodes = np.linspace(0.0, 1.0, n_elem_per_fiber + 1, dtype=np.float64)
    profile = np.sin(math.pi * s_nodes)  # 0 at both ends, 1 at mid-span
    r_max = max(float(np.max(np.linalg.norm(yz_centers, axis=1))), pitch)
    crimp_amp = 0.055 * diameter

    y_shifts = [
        (-crimp_amp * (yz_centers[i, 0] / r_max)) * profile for i in range(n_fibers)
    ]
    z_shifts = [
        (-crimp_amp * (yz_centers[i, 1] / r_max)) * profile for i in range(n_fibers)
    ]

    return fx.create_fiber_bundle(
        n_elements=n_elem_per_fiber,
        x0_list=x0,
        x1_list=x1,
        diameters=diameter,
        y_shifts=y_shifts,
        z_shifts=z_shifts,
    )


def run_case(hex_rings: int, n_elem_per_fiber: int) -> dict[str, object]:
    t_setup0 = time.perf_counter()

    diam = 0.12
    length = 2.4
    bundle = build_wavy_hex_bundle(
        hex_rings=hex_rings,
        n_elem_per_fiber=n_elem_per_fiber,
        diameter=diam,
        length=length,
    )
    mesh = bundle.mesh
    sec = fx.BeamSection.circular(diam)
    beam_phys = fx.Beam3DPhysics(
        E=80e3, nu=0.30, section=sec, formulation="corotational"
    )
    space = fx.FunctionSpace(mesh, n_components=6)

    # Measure pure-JAX GPU spatial-hash broad+narrow search (warm-up + steady-state)
    pts_jax = jnp.asarray(mesh.vertices, dtype=jnp.float64)
    cells_w, active_w, count_w, exh_w = fx.jax_hash_contact_batch(
        points=pts_jax,
        point_fiber_ids=bundle.fiber_ids,
        adjacency_block=2,
        point_diameters=bundle.diameters,
        search2radius_ratio=1.35,
    )
    jax.block_until_ready(cells_w)
    raise_if_jax_hash_contact_capacity_exhausted(cells_w.shape[0], count_w, exh_w)

    t_hash0 = time.perf_counter()
    cells_c, active_c, count_c, exh_c = fx.jax_hash_contact_batch(
        points=pts_jax,
        point_fiber_ids=bundle.fiber_ids,
        adjacency_block=2,
        point_diameters=bundle.diameters,
        search2radius_ratio=1.35,
    )
    jax.block_until_ready(cells_c)
    hash_search_time_s = time.perf_counter() - t_hash0
    raise_if_jax_hash_contact_capacity_exhausted(cells_c.shape[0], count_c, exh_c)

    # Compact active spatial-hash candidate pairs for coupled CSR assembly
    act_np = np.asarray(active_c, dtype=bool)
    cand_cells = cells_c[act_np]
    cand_mask = jnp.ones((cand_cells.shape[0],), dtype=jnp.bool_)

    contact = fx.JaxHashContactContribution(
        vertices=mesh.vertices,
        n_components=6,
        point_diameters=bundle.diameters,
        point_fiber_ids=bundle.fiber_ids,
        contact_stiffness=1.2e3,
        search_ratio=1.35,
        adjacency_block=2,
        contact_law="piecewise_quadratic",
        contact_cells=cand_cells,
        active_mask=cand_mask,
    )

    end_mask = np.isclose(mesh.vertices[:, 0], 0.0) | np.isclose(mesh.vertices[:, 0], length)
    end_nodes = np.flatnonzero(end_mask).astype(np.int32)
    int_nodes = np.flatnonzero(~end_mask).astype(np.int32)

    # Smooth radial inward compaction load pushing wavy fibers into inter-fiber contact
    yz_int = mesh.vertices[int_nodes, 1:3]
    r_int = np.maximum(np.linalg.norm(yz_int, axis=1, keepdims=True), 1e-12)
    f_radial_mag = 0.45 * (length / float(n_elem_per_fiber))
    f_int_yz = -f_radial_mag * (yz_int / r_int)

    bcs = [fx.DirichletBC(end_nodes, [0.0] * 6)]
    nbcs = [
        fx.NeumannBC.nodal(int_nodes, f_int_yz[:, 0], component=1),
        fx.NeumannBC.nodal(int_nodes, f_int_yz[:, 1], component=2),
    ]

    prob = fx.Problem(
        space, beam_phys, dirichlet_bcs=bcs, neumann_bcs=nbcs, contributions=[contact]
    )
    cfg = fx.SolverConfig(
        method="cg",
        preconditioner="block_jacobi",
        operator="csr",
        rtol=1e-7,
        atol=1e-9,
        max_iter=1500,
        nonlinear_max_iter=25,
        nonlinear_rtol=1e-7,
        nonlinear_atol=1e-8,
    )

    # Warm-up compile & solve
    sol_warm = prob.solve(cfg)
    jax.block_until_ready(sol_warm.u_flat)
    setup_time_s = time.perf_counter() - t_setup0

    # Steady-state nonlinear coupled beam + contact solve
    t_solve0 = time.perf_counter()
    sol = prob.solve(cfg)
    jax.block_until_ready(sol.u_flat)
    solve_time_s = time.perf_counter() - t_solve0

    converged = bool(sol.solver_info.converged)
    if not converged:
        raise RuntimeError(
            f"Fiber network contact solve failed to converge ({bundle.n_fibers} fibers, "
            f"{space.n_dofs} DOFs): {sol.solver_info}"
        )

    diag = contact.evaluate_contacts(sol.u_flat, sol.contrib_params[0])
    jax_peak_mib = query_jax_peak_vram_mib()
    smi_mib = query_nvidia_smi_mib()
    rss_mib = float(psutil.Process(os.getpid()).memory_info().rss) / float(1024**2)

    result = {
        "benchmark": "3d_fiber_network_contact",
        "operator": "csr",
        "mesh_shape": f"{bundle.n_fibers}_fibers x {n_elem_per_fiber}_elems",
        "n_fibers": int(bundle.n_fibers),
        "n_elem_per_fiber": int(n_elem_per_fiber),
        "n_elements": int(mesh.n_cells),
        "n_nodes": int(mesh.n_vertices),
        "n_dofs": int(space.n_dofs),
        "hash_search_time_s": round(hash_search_time_s, 5),
        "setup_time_s": round(setup_time_s, 4),
        "solve_time_s": round(solve_time_s, 4),
        "iterations": int(sol.solver_info.iterations),
        "residual_norm": float(sol.solver_info.residual_norm),
        "candidate_contacts": int(diag["candidate_count"]),
        "active_contacts": int(diag["active_count"]),
        "min_gap": round(float(diag["min_gap"]), 6),
        "max_contact_force": round(float(diag["max_contact_force"]), 5),
        "converged": converged,
        "jax_peak_vram_mib": round(jax_peak_mib, 2),
        "nvidia_smi_used_mib": round(smi_mib, 2),
        "host_rss_mib": round(rss_mib, 2),
        "backend": jax.default_backend(),
    }
    print(
        f"[fiber_contact | {bundle.n_fibers:3d}f x {n_elem_per_fiber:3d}e] "
        f"DOFs={space.n_dofs:7,d} | hash={1e3*hash_search_time_s:6.2f}ms | "
        f"active={diag['active_count']:6,d}/{diag['candidate_count']:6,d} | "
        f"Newton={result['iterations']:2d} ({solve_time_s:6.3f}s) | "
        f"JAX_VRAM={jax_peak_mib:7.1f} MiB | RSS={rss_mib:7.1f} MiB"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hex-rings", type=int, default=2, help="Number of hexagonal packing rings.")
    parser.add_argument(
        "--elems-per-fiber", type=int, default=52, help="Number of 2-node beam elements per fiber."
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output file path.")
    args = parser.parse_args()

    res = run_case(args.hex_rings, args.elems_per_fiber)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
