"""Reproducible CUDA GPU benchmark comparing untouched baseline `femx` vs improved `fe_jax`.

Follows SPEC §4.3 strictly:
- Runs baseline (`/home/ballarmk/dev/femx/src`, READ-ONLY) and improved
  (`/home/ballarmk/dev/femx-improved/src`) in **separate clean subprocesses
  executed strictly sequentially** so baseline exits and frees all VRAM before
  improved starts.
- Every subprocess sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` and
  `XLA_PYTHON_CLIENT_MEM_FRACTION=0.45` before importing JAX (<= 50% of 6,144 MiB
  = 3,072 MiB cap).
- Baseline subprocess injects only an in-memory `sys.modules["petsc4py"]` shim
  and redirects JAX compilation cache to a temp directory (with
  `PYTHONDONTWRITEBYTECODE=1`) so `/home/ballarmk/dev/femx` remains 100% untouched.
- Uses identical linear tolerances (`rtol=1e-10, atol=1e-12`) and aligns vertex
  coordinate ordering lexicographically before verifying numerical agreement
  `||u_new - u_base||_2 / max(||u_base||_2, 1e-12) < 1e-7`.
- Warm-up (`1` untimed call + `block_until_ready`) + `N_RUNS = 5` timed
  steady-state solves with `jax.block_until_ready()`.
- Benchmarks:
  1. 2D Heat Diffusion: 101x101 Q1 (10,201 DOFs) & 201x201 Q1 (40,401 DOFs)
     with spatially varying Dirichlet BCs `T(0, y) = sin(pi * y)`, `T(1, y) = 100`.
  2. 2D Linear Elasticity (plane stress isotropic, E=100, nu=0.25):
     65x65 Q1 (8,450 DOFs) & 129x129 Q1 (33,282 DOFs), clamped left edge,
     prescribed extension+shear on right edge. Baseline uses
     `elastic_orthotropic(E, E, nu, E/(2*(1+nu)))` to avoid baseline's
     `(1 - 2*nu)/nu` shear-modulus bug in `elastic_isotropic` (explicitly noted).
  3. 3D GPU Scalability (improved branch only, since baseline crashes in 3D):
     25x25x25 Hex8 Heat Diffusion (15,625 DOFs) & 17x17x17 Hex8 Elasticity (14,739 DOFs).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import types
from typing import Any

import numpy as np

BASELINE_SRC = Path("/home/ballarmk/dev/femx/src")
IMPROVED_SRC = Path("/home/ballarmk/dev/femx-improved/src")
OUTPUT_JSON = Path(__file__).resolve().parent / "cuda_benchmark_results.json"

N_RUNS = 5
LINEAR_RTOL = 1e-10
LINEAR_ATOL = 1e-12
LINEAR_MAX_ITER = 4000
VRAM_CAP_MIB = 3072.0  # 50% of 6,144 MiB RTX A3000


def _query_nvidia_smi() -> dict[str, Any]:
    """Query GPU device name, total VRAM, and current used VRAM via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        return {
            "gpu_name": parts[0],
            "total_vram_mib": float(parts[1]),
            "used_vram_mib": float(parts[2]),
        }
    except Exception as exc:
        return {"gpu_name": "unknown", "total_vram_mib": 0.0, "used_vram_mib": 0.0, "error": str(exc)}


def _query_jax_peak_vram_mib(jax_mod: Any) -> float:
    dev = jax_mod.devices()[0]
    stats = dev.memory_stats() or {}
    peak_bytes = float(stats.get("peak_bytes_in_use", 0.0))
    return peak_bytes / (1024.0 * 1024.0)


def _canonical_vertex_perm(vertices: np.ndarray) -> np.ndarray:
    """Deterministic lexicographic vertex permutation by rounded (x, y) coordinates."""
    vx = np.round(vertices[:, 0], 11)
    vy = np.round(vertices[:, 1], 11)
    return np.lexsort((vy, vx))


def _make_uniform_quad_mesh_arrays(n_nodes_x: int, n_nodes_y: int) -> tuple[np.ndarray, np.ndarray]:
    """Build identical uniform [0,1]^2 vertex grid and Basix-ordered [BL, BR, TL, TR] quads."""
    xs = np.linspace(0.0, 1.0, n_nodes_x, dtype=np.float64)
    ys = np.linspace(0.0, 1.0, n_nodes_y, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    vertices = np.column_stack([xx.ravel(), yy.ravel()])

    ix = np.arange(n_nodes_x - 1, dtype=np.int32)
    iy = np.arange(n_nodes_y - 1, dtype=np.int32)
    gx, gy = np.meshgrid(ix, iy, indexing="ij")
    gx = gx.ravel()
    gy = gy.ravel()

    bl = gx * n_nodes_y + gy
    br = (gx + 1) * n_nodes_y + gy
    tl = gx * n_nodes_y + (gy + 1)
    tr = (gx + 1) * n_nodes_y + (gy + 1)
    # Basix quadrilateral node order: (0,0), (1,0), (0,1), (1,1)
    cells_basix = np.column_stack([bl, br, tl, tr]).astype(np.int32)
    return vertices, cells_basix


def _time_steady_state(fn, n_runs: int = N_RUNS) -> tuple[Any, dict[str, float]]:
    """Run 1 untimed warm-up + n_runs timed steady-state calls with explicit sync."""
    import jax

    res = fn()
    jax.block_until_ready(res)

    times_ms: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        res = fn()
        jax.block_until_ready(res)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    return res, {
        "median_ms": float(statistics.median(times_ms)),
        "min_ms": float(min(times_ms)),
        "max_ms": float(max(times_ms)),
        "all_ms": [float(t) for t in times_ms],
    }


# ---------------------------------------------------------------------------
# Baseline Subprocess Runner (READ-ONLY `/home/ballarmk/dev/femx/src`)
# ---------------------------------------------------------------------------

def _run_baseline_worker(out_dir: Path) -> None:
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.45"

    # Minimal in-memory petsc4py shim so untouched baseline `fe_jax` can import without PETSc.
    if "petsc4py" not in sys.modules:
        class _DummyMeta(type):
            def __getattr__(cls, _name: str) -> Any:
                return _DummyPETScType

        class _DummyPETScType(metaclass=_DummyMeta):
            def __getattr__(self, _name: str) -> Any:
                return _DummyPETScType

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                return _DummyPETScType()

        petsc4py_mod = types.ModuleType("petsc4py")
        petsc_mod = types.ModuleType("petsc4py.PETSc")

        class _PETScError(RuntimeError):
            pass

        petsc_mod.Error = _PETScError  # type: ignore[attr-defined]
        petsc_mod.__getattr__ = lambda _name: _DummyPETScType  # type: ignore[method-assign]
        petsc4py_mod.PETSc = petsc_mod  # type: ignore[attr-defined]
        petsc4py_mod.init = lambda *a, **k: None  # type: ignore[attr-defined]
        sys.modules["petsc4py"] = petsc4py_mod
        sys.modules["petsc4py.PETSc"] = petsc_mod

    import jax
    import jax.numpy as jnp

    # Redirect baseline's `__jax_cache__` write into a temp dir so /home/ballarmk/dev/femx is untouched.
    jax_cache_tmp = str(out_dir / "baseline_jax_cache")
    orig_config_update = jax.config.update

    def _safe_config_update(name: str, val: Any) -> Any:
        if name == "jax_compilation_cache_dir":
            return orig_config_update(name, jax_cache_tmp)
        return orig_config_update(name, val)

    jax.config.update = _safe_config_update  # type: ignore[assignment]

    sys.path.insert(0, str(BASELINE_SRC))
    import fe_jax as base_fj  # noqa: E402

    assert str(Path(base_fj.__file__).resolve()).startswith(str(BASELINE_SRC.resolve())), (
        f"Baseline imported wrong fe_jax: {base_fj.__file__}"
    )
    assert jax.default_backend() == "gpu", f"Expected CUDA GPU backend, got {jax.default_backend()!r}"
    assert jax.config.jax_enable_x64 is True

    from basix import CellType, ElementFamily, LagrangeVariant, QuadratureType

    fe_quad_q1 = base_fj.FiniteElementType(
        cell_type=CellType.quadrilateral,
        family=ElementFamily.P,
        basis_degree=1,
        lagrange_variant=LagrangeVariant.equispaced,
        quadrature_type=QuadratureType.default,
        quadrature_degree=2,
    )

    results: dict[str, Any] = {
        "backend": jax.default_backend(),
        "device_kind": jax.devices()[0].device_kind,
        "fe_jax_file": str(Path(base_fj.__file__).resolve()),
        "nvidia_smi_start": _query_nvidia_smi(),
        "cases": {},
    }

    solver_variants = [
        (
            "MF_CG_JACOBI",
            base_fj.SolverOptions(
                linear_precond_type=base_fj.PreconditionerType.JACOBI,
                linear_solve_type=base_fj.LinearSolverType.CG_JAX_SCIPY_W_INFO,
                linear_max_iter=LINEAR_MAX_ITER,
                linear_relative_tol=LINEAR_RTOL,
                linear_absolute_tol=LINEAR_ATOL,
                nonlinear_max_iter=10,
                nonlinear_relative_tol=1e-10,
                nonlinear_absolute_tol=1e-12,
            ),
        ),
        (
            "CSR_CG_JACOBI",
            base_fj.SolverOptions(
                linear_precond_type=base_fj.PreconditionerType.JACOBI,
                linear_solve_type=base_fj.LinearSolverType.CG_JAX_SCIPY_CSR,
                linear_max_iter=LINEAR_MAX_ITER,
                linear_relative_tol=LINEAR_RTOL,
                linear_absolute_tol=LINEAR_ATOL,
                nonlinear_max_iter=10,
                nonlinear_relative_tol=1e-10,
                nonlinear_absolute_tol=1e-12,
            ),
        ),
    ]

    # --- 1. 2D Heat Diffusion (101x101 and 201x201 Q1) ---
    for n_nodes in (101, 201):
        case_name = f"heat_2d_{n_nodes}x{n_nodes}"
        verts, cells = _make_uniform_quad_mesh_arrays(n_nodes, n_nodes)
        n_dofs = verts.shape[0]
        left_nodes = np.flatnonzero(verts[:, 0] <= 1e-12)
        right_nodes = np.flatnonzero(verts[:, 0] >= 1.0 - 1e-12)
        bcs = [
            base_fj.DirichletBC(index=int(i), component=0, value=float(np.sin(np.pi * verts[i, 1])))
            for i in left_nodes
        ] + [
            base_fj.DirichletBC(index=int(i), component=0, value=100.0)
            for i in right_nodes
        ]
        batch = base_fj.ElementBatch(
            fe_type=fe_quad_q1,
            n_dofs_per_basis=1,
            connectivity_en=cells,
            constitutive_model=base_fj.fouriers_law_linearisotropic,
            material_params=jnp.array([1.0], dtype=jnp.float64),
        )
        u0 = jnp.zeros((n_dofs,), dtype=jnp.float64)

        case_res: dict[str, Any] = {"n_dofs": int(n_dofs), "solvers": {}}
        saved_u = None
        for s_name, s_opts in solver_variants:
            def _run():
                u, R, _ = base_fj.solve_bvp(
                    vertices_vd=verts,
                    element_batches=[batch],
                    element_residual_func=base_fj.heat_conduction_residual,
                    boundary_conditions=bcs,
                    u_0_g=u0,
                    solver_options=s_opts,
                )
                return u, R

            (u_sol, R_sol), timing = _time_steady_state(_run)
            res_norm = float(jnp.linalg.norm(R_sol))
            case_res["solvers"][s_name] = {**timing, "residual_norm": res_norm}
            if s_name == "CSR_CG_JACOBI":
                saved_u = np.asarray(u_sol, dtype=np.float64)

        assert saved_u is not None
        perm = _canonical_vertex_perm(verts)
        np.save(out_dir / f"base_{case_name}_u.npy", saved_u.reshape(-1, 1)[perm])
        results["cases"][case_name] = case_res

    # --- 2. 2D Linear Elasticity (65x65 and 129x129 Q1, plane stress E=100, nu=0.25) ---
    E, nu = 100.0, 0.25
    G = E / (2.0 * (1.0 + nu))
    for n_nodes in (65, 129):
        case_name = f"elasticity_2d_{n_nodes}x{n_nodes}"
        verts, cells = _make_uniform_quad_mesh_arrays(n_nodes, n_nodes)
        n_dofs = verts.shape[0] * 2
        left_nodes = np.flatnonzero(verts[:, 0] <= 1e-12)
        right_nodes = np.flatnonzero(verts[:, 0] >= 1.0 - 1e-12)
        bcs = (
            [base_fj.DirichletBC(index=int(i), component=0, value=0.0) for i in left_nodes]
            + [base_fj.DirichletBC(index=int(i), component=1, value=0.0) for i in left_nodes]
            + [base_fj.DirichletBC(index=int(i), component=0, value=0.05) for i in right_nodes]
            + [
                base_fj.DirichletBC(
                    index=int(i), component=1, value=float(0.02 * (1.0 + np.sin(np.pi * verts[i, 1])))
                )
                for i in right_nodes
            ]
        )
        # Use baseline's elastic_orthotropic(E, E, nu, G) for mathematically exact plane stress
        # (avoiding baseline's `(1 - 2*nu)/nu` shear bug in `elastic_isotropic`).
        batch = base_fj.ElementBatch(
            fe_type=fe_quad_q1,
            n_dofs_per_basis=2,
            connectivity_en=cells,
            constitutive_model=base_fj.elastic_orthotropic,
            material_params=jnp.array([E, E, nu, G], dtype=jnp.float64),
        )
        u0 = jnp.zeros((n_dofs,), dtype=jnp.float64)

        case_res = {"n_dofs": int(n_dofs), "solvers": {}}
        saved_u = None
        for s_name, s_opts in solver_variants:
            def _run():
                u, R, _ = base_fj.solve_bvp(
                    vertices_vd=verts,
                    element_batches=[batch],
                    element_residual_func=base_fj.linear_elasticity_residual,
                    boundary_conditions=bcs,
                    u_0_g=u0,
                    solver_options=s_opts,
                )
                return u, R

            (u_sol, R_sol), timing = _time_steady_state(_run)
            res_norm = float(jnp.linalg.norm(R_sol))
            case_res["solvers"][s_name] = {**timing, "residual_norm": res_norm}
            if s_name == "CSR_CG_JACOBI":
                saved_u = np.asarray(u_sol, dtype=np.float64)

        assert saved_u is not None
        perm = _canonical_vertex_perm(verts)
        np.save(out_dir / f"base_{case_name}_u.npy", saved_u.reshape(-1, 2)[perm])
        results["cases"][case_name] = case_res

    results["peak_jax_vram_mib"] = _query_jax_peak_vram_mib(jax)
    results["nvidia_smi_end"] = _query_nvidia_smi()
    (out_dir / "baseline_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Improved Subprocess Runner (`/home/ballarmk/dev/femx-improved/src`)
# ---------------------------------------------------------------------------

def _run_improved_worker(out_dir: Path) -> None:
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.45"

    sys.path.insert(0, str(IMPROVED_SRC))
    import jax
    import fe_jax as fj  # noqa: E402

    assert str(Path(fj.__file__).resolve()).startswith(str(IMPROVED_SRC.resolve())), (
        f"Improved imported wrong fe_jax: {fj.__file__}"
    )
    assert jax.default_backend() == "gpu", f"Expected CUDA GPU backend, got {jax.default_backend()!r}"
    assert jax.config.jax_enable_x64 is True

    results: dict[str, Any] = {
        "backend": jax.default_backend(),
        "device_kind": jax.devices()[0].device_kind,
        "fe_jax_file": str(Path(fj.__file__).resolve()),
        "nvidia_smi_start": _query_nvidia_smi(),
        "cases": {},
        "scalability_3d": {},
    }

    def _bench_problem(prob: fj.Problem, configs: list[tuple[str, fj.SolverConfig, bool]]):
        solvers_out: dict[str, Any] = {}
        ref_sol = None
        for label, cfg, reuse_op in configs:
            _, timing = _time_steady_state(
                lambda c=cfg, r=reuse_op: prob.solve(c, reuse_operator=r).u_flat
            )
            sol_meta = prob.solve(cfg, reuse_operator=reuse_op)
            jax.block_until_ready(sol_meta.u_flat)
            solvers_out[label] = {
                **timing,
                "iterations": int(sol_meta.solver_info.iterations),
                "residual_norm": float(sol_meta.residual_norm),
                "converged": bool(sol_meta.solver_info.converged),
                "resolved_method": str(sol_meta.solver_info.method),
                "resolved_preconditioner": str(sol_meta.solver_info.preconditioner),
            }
            if ref_sol is None:
                ref_sol = sol_meta
        assert ref_sol is not None
        return solvers_out, ref_sol

    # --- 1. 2D Heat Diffusion (101x101 and 201x201 Q1) ---
    for n_nodes in (101, 201):
        case_name = f"heat_2d_{n_nodes}x{n_nodes}"
        mesh = fj.rectangle_quad(n_nodes - 1, n_nodes - 1)
        space = fj.FunctionSpace(mesh, n_components=1)
        physics = fj.HeatDiffusion(conductivity=1.0, dim=2)
        bcs = [
            fj.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=lambda x: np.sin(np.pi * x[:, 1])),
            fj.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=100.0),
        ]
        prob = fj.Problem(space, physics, dirichlet_bcs=bcs)

        configs = [
            (
                "full_auto",
                fj.SolverConfig(method="cg", preconditioner="auto", rtol=LINEAR_RTOL, atol=LINEAR_ATOL, max_iter=LINEAR_MAX_ITER),
                False,
            ),
            (
                "full_chebyshev",
                fj.SolverConfig(method="cg", preconditioner="chebyshev", rtol=LINEAR_RTOL, atol=LINEAR_ATOL, max_iter=LINEAR_MAX_ITER),
                False,
            ),
            (
                "full_amg",
                fj.SolverConfig(method="cg", preconditioner="amg", rtol=LINEAR_RTOL, atol=LINEAR_ATOL, max_iter=LINEAR_MAX_ITER),
                False,
            ),
            (
                "cached_amg",
                fj.SolverConfig(method="cg", preconditioner="amg", rtol=LINEAR_RTOL, atol=LINEAR_ATOL, max_iter=LINEAR_MAX_ITER),
                True,
            ),
        ]
        solvers_out, ref_sol = _bench_problem(prob, configs)
        perm = _canonical_vertex_perm(mesh.vertices)
        np.save(out_dir / f"new_{case_name}_u.npy", np.asarray(ref_sol.u, dtype=np.float64)[perm])
        results["cases"][case_name] = {"n_dofs": int(space.n_dofs), "solvers": solvers_out}

    # --- 2. 2D Linear Elasticity (65x65 and 129x129 Q1, plane stress E=100, nu=0.25) ---
    E, nu = 100.0, 0.25
    for n_nodes in (65, 129):
        case_name = f"elasticity_2d_{n_nodes}x{n_nodes}"
        mesh = fj.rectangle_quad(n_nodes - 1, n_nodes - 1)
        space = fj.FunctionSpace(mesh, n_components=2)
        physics = fj.LinearElasticity(E=E, nu=nu, dim=2, formulation="plane_stress")
        bcs = [
            fj.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=[0.0, 0.0]),
            fj.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=0.05, component=0),
            fj.DirichletBC.from_predicate(
                mesh,
                lambda x: x[:, 0] >= 1.0 - 1e-12,
                value=lambda x: 0.02 * (1.0 + np.sin(np.pi * x[:, 1])),
                component=1,
            ),
        ]
        prob = fj.Problem(space, physics, dirichlet_bcs=bcs)

        configs = [
            (
                "full_auto",
                fj.SolverConfig(method="cg", preconditioner="auto", rtol=LINEAR_RTOL, atol=LINEAR_ATOL, max_iter=LINEAR_MAX_ITER),
                False,
            ),
            (
                "full_chebyshev",
                fj.SolverConfig(method="cg", preconditioner="chebyshev", rtol=LINEAR_RTOL, atol=LINEAR_ATOL, max_iter=LINEAR_MAX_ITER),
                False,
            ),
            (
                "full_amg",
                fj.SolverConfig(method="cg", preconditioner="amg", rtol=LINEAR_RTOL, atol=LINEAR_ATOL, max_iter=LINEAR_MAX_ITER),
                False,
            ),
            (
                "cached_amg",
                fj.SolverConfig(method="cg", preconditioner="amg", rtol=LINEAR_RTOL, atol=LINEAR_ATOL, max_iter=LINEAR_MAX_ITER),
                True,
            ),
        ]
        solvers_out, ref_sol = _bench_problem(prob, configs)
        perm = _canonical_vertex_perm(mesh.vertices)
        np.save(out_dir / f"new_{case_name}_u.npy", np.asarray(ref_sol.u, dtype=np.float64)[perm])
        results["cases"][case_name] = {"n_dofs": int(space.n_dofs), "solvers": solvers_out}

    # --- 3. 3D GPU Scalability (improved branch only) ---
    # 3a. 3D Heat Diffusion: 25x25x25 nodes (24x24x24 Hex8 = 15,625 DOFs)
    mesh_h3 = fj.box_hex(24, 24, 24)
    space_h3 = fj.FunctionSpace(mesh_h3, n_components=1)
    prob_h3 = fj.Problem(
        space_h3,
        fj.HeatDiffusion(conductivity=1.0, dim=3),
        dirichlet_bcs=[
            fj.DirichletBC.from_predicate(
                mesh_h3,
                lambda x: x[:, 0] <= 1e-12,
                value=lambda x: np.sin(np.pi * x[:, 1]) * np.sin(np.pi * x[:, 2]),
            ),
            fj.DirichletBC.from_predicate(mesh_h3, lambda x: x[:, 0] >= 1.0 - 1e-12, value=100.0),
        ],
    )
    h3_solvers, _ = _bench_problem(
        prob_h3,
        [
            ("full_chebyshev", fj.SolverConfig(method="cg", preconditioner="chebyshev", rtol=LINEAR_RTOL, atol=LINEAR_ATOL, max_iter=LINEAR_MAX_ITER), False),
            ("full_amg", fj.SolverConfig(method="cg", preconditioner="amg", rtol=LINEAR_RTOL, atol=LINEAR_ATOL, max_iter=LINEAR_MAX_ITER), False),
            ("cached_amg", fj.SolverConfig(method="cg", preconditioner="amg", rtol=LINEAR_RTOL, atol=LINEAR_ATOL, max_iter=LINEAR_MAX_ITER), True),
        ],
    )
    results["scalability_3d"]["heat_3d_25x25x25_hex8"] = {
        "n_dofs": int(space_h3.n_dofs),
        "solvers": h3_solvers,
    }

    # 3b. 3D Linear Elasticity: 17x17x17 nodes (16x16x16 Hex8 = 14,739 DOFs)
    mesh_e3 = fj.box_hex(16, 16, 16)
    space_e3 = fj.FunctionSpace(mesh_e3, n_components=3)
    prob_e3 = fj.Problem(
        space_e3,
        fj.LinearElasticity(E=100.0, nu=0.25, dim=3),
        dirichlet_bcs=[
            fj.DirichletBC.from_predicate(mesh_e3, lambda x: x[:, 0] <= 1e-12, value=[0.0, 0.0, 0.0]),
            fj.DirichletBC.from_predicate(mesh_e3, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.05, 0.02, -0.01]),
        ],
    )
    e3_solvers, _ = _bench_problem(
        prob_e3,
        [
            ("full_chebyshev", fj.SolverConfig(method="cg", preconditioner="chebyshev", rtol=LINEAR_RTOL, atol=LINEAR_ATOL, max_iter=LINEAR_MAX_ITER), False),
            ("full_amg", fj.SolverConfig(method="cg", preconditioner="amg", rtol=LINEAR_RTOL, atol=LINEAR_ATOL, max_iter=LINEAR_MAX_ITER), False),
            ("cached_amg", fj.SolverConfig(method="cg", preconditioner="amg", rtol=LINEAR_RTOL, atol=LINEAR_ATOL, max_iter=LINEAR_MAX_ITER), True),
        ],
    )
    results["scalability_3d"]["elasticity_3d_17x17x17_hex8"] = {
        "n_dofs": int(space_e3.n_dofs),
        "solvers": e3_solvers,
    }

    results["peak_jax_vram_mib"] = _query_jax_peak_vram_mib(jax)
    results["nvidia_smi_end"] = _query_nvidia_smi()
    (out_dir / "improved_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Orchestrator (Strictly Sequential Subprocesses)
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="CUDA GPU Benchmark: baseline femx vs improved fe_jax")
    parser.add_argument("--mode", choices=["orchestrate", "baseline", "improved"], default="orchestrate")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "baseline":
        assert args.out_dir is not None
        _run_baseline_worker(args.out_dir)
        return
    if args.mode == "improved":
        assert args.out_dir is not None
        _run_improved_worker(args.out_dir)
        return

    print("=" * 80)
    print("CUDA GPU BENCHMARK: Untouched Baseline `femx` vs Improved `fe_jax`")
    print("=" * 80)
    print(
        "NOTE (Baseline Elasticity Bug): Baseline `elastic_isotropic` sets the shear "
        "entry C[2,2] (2D) and C[3,3] (3D) to `(1 - 2*nu)/nu` instead of `(1 - 2*nu)/2` "
        "(6.67x error at nu=0.3; divides by zero at nu=0). For an apples-to-apples "
        "2D plane-stress comparison, the baseline subprocess evaluates "
        "`elastic_orthotropic(E, E, nu, E/(2*(1+nu)))`, which matches exact plane stress."
    )
    print("-" * 80)

    script_path = Path(__file__).resolve()
    base_env = os.environ.copy()
    base_env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    base_env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.45"
    base_env["PYTHONDONTWRITEBYTECODE"] = "1"

    with tempfile.TemporaryDirectory(prefix="femx_cuda_bench_") as tmp_str:
        tmp_dir = Path(tmp_str)

        print("[1/2] Running untouched BASELINE subprocess sequentially on CUDA GPU...")
        subprocess.run(
            [sys.executable, str(script_path), "--mode", "baseline", "--out-dir", str(tmp_dir)],
            env=base_env,
            check=True,
        )
        print("      Baseline subprocess exited cleanly (all GPU VRAM released).")

        print("[2/2] Running IMPROVED subprocess sequentially on CUDA GPU...")
        subprocess.run(
            [sys.executable, str(script_path), "--mode", "improved", "--out-dir", str(tmp_dir)],
            env=base_env,
            check=True,
        )
        print("      Improved subprocess exited cleanly.")

        base_data = json.loads((tmp_dir / "baseline_results.json").read_text(encoding="utf-8"))
        new_data = json.loads((tmp_dir / "improved_results.json").read_text(encoding="utf-8"))

        # Verify CUDA execution & <= 50% VRAM cap
        assert base_data["backend"] == "gpu" and new_data["backend"] == "gpu"
        base_peak = max(
            base_data["peak_jax_vram_mib"],
            base_data["nvidia_smi_end"].get("used_vram_mib", 0.0),
        )
        new_peak = max(
            new_data["peak_jax_vram_mib"],
            new_data["nvidia_smi_end"].get("used_vram_mib", 0.0),
        )

        # Verify vertex-aligned numerical agreement & compute speedups
        comparisons: dict[str, Any] = {}
        for case_name, b_case in base_data["cases"].items():
            n_case = new_data["cases"][case_name]
            u_base = np.load(tmp_dir / f"base_{case_name}_u.npy").ravel()
            u_new = np.load(tmp_dir / f"new_{case_name}_u.npy").ravel()
            rel_diff = float(np.linalg.norm(u_new - u_base) / max(float(np.linalg.norm(u_base)), 1e-12))

            b_mf = b_case["solvers"]["MF_CG_JACOBI"]["median_ms"]
            b_csr = b_case["solvers"]["CSR_CG_JACOBI"]["median_ms"]
            best_full_name = min(
                ("full_auto", "full_chebyshev", "full_amg"),
                key=lambda k: n_case["solvers"][k]["median_ms"],
            )
            n_best_full = n_case["solvers"][best_full_name]["median_ms"]
            n_auto = n_case["solvers"]["full_auto"]["median_ms"]
            n_cheb = n_case["solvers"]["full_chebyshev"]["median_ms"]
            n_amg = n_case["solvers"]["full_amg"]["median_ms"]
            n_cached = n_case["solvers"]["cached_amg"]["median_ms"]

            comparisons[case_name] = {
                "n_dofs": b_case["n_dofs"],
                "rel_l2_diff_vs_baseline": rel_diff,
                "agreement_passed": rel_diff < 1e-7,
                "baseline_mf_cg_jacobi_ms": b_mf,
                "baseline_csr_cg_jacobi_ms": b_csr,
                "improved_full_auto_ms": n_auto,
                "improved_full_chebyshev_ms": n_cheb,
                "improved_full_amg_ms": n_amg,
                "improved_best_full_name": best_full_name,
                "improved_best_full_ms": n_best_full,
                "improved_cached_amg_ms": n_cached,
                "speedup_best_full_vs_csr": b_csr / n_best_full,
                "speedup_best_full_vs_mf": b_mf / n_best_full,
                "speedup_auto_vs_csr": b_csr / n_auto,
                "speedup_auto_vs_mf": b_mf / n_auto,
                "speedup_cached_amg_vs_csr": b_csr / n_cached,
                "speedup_cached_amg_vs_mf": b_mf / n_cached,
            }

        combined = {
            "protocol": {
                "n_runs": N_RUNS,
                "warmup_runs": 1,
                "linear_rtol": LINEAR_RTOL,
                "linear_atol": LINEAR_ATOL,
                "vram_cap_mib": VRAM_CAP_MIB,
                "xla_preallocate": "false",
                "xla_mem_fraction": "0.45",
                "baseline_elasticity_note": (
                    "Baseline uses elastic_orthotropic(E, E, nu, E/(2*(1+nu))) to avoid "
                    "baseline's (1-2*nu)/nu shear bug in elastic_isotropic."
                ),
            },
            "gpu": {
                "device_kind": new_data["device_kind"],
                "nvidia_smi_name": new_data["nvidia_smi_end"].get("gpu_name"),
                "total_vram_mib": new_data["nvidia_smi_end"].get("total_vram_mib"),
                "baseline_peak_jax_vram_mib": base_data["peak_jax_vram_mib"],
                "baseline_nvidia_smi_end_mib": base_data["nvidia_smi_end"].get("used_vram_mib"),
                "improved_peak_jax_vram_mib": new_data["peak_jax_vram_mib"],
                "improved_nvidia_smi_end_mib": new_data["nvidia_smi_end"].get("used_vram_mib"),
                "vram_within_cap": (
                    base_data["peak_jax_vram_mib"] <= VRAM_CAP_MIB
                    and new_data["peak_jax_vram_mib"] <= VRAM_CAP_MIB
                ),
            },
            "baseline": base_data,
            "improved": new_data,
            "comparisons": comparisons,
            "scalability_3d": new_data["scalability_3d"],
        }

        OUTPUT_JSON.write_text(json.dumps(combined, indent=2), encoding="utf-8")

        # Print summary tables
        print("\nGPU & Memory Summary:")
        print(f"  Device:             {combined['gpu']['nvidia_smi_name']} ({combined['gpu']['device_kind']})")
        print(f"  Total VRAM:         {combined['gpu']['total_vram_mib']:.0f} MiB (50% cap = {VRAM_CAP_MIB:.0f} MiB)")
        print(f"  Baseline JAX Peak:  {base_data['peak_jax_vram_mib']:.1f} MiB (nvidia-smi end: {base_data['nvidia_smi_end'].get('used_vram_mib', 0):.0f} MiB)")
        print(f"  Improved JAX Peak:  {new_data['peak_jax_vram_mib']:.1f} MiB (nvidia-smi end: {new_data['nvidia_smi_end'].get('used_vram_mib', 0):.0f} MiB)")

        print("\n2D Benchmark Comparison (Steady-State Median ms, rtol=1e-10, atol=1e-12):")
        hdr = f"{'Case':<24} {'DOFs':>7} {'Base MF':>9} {'Base CSR':>9} {'New Auto':>9} {'New Cheb':>9} {'New AMG':>9} {'CachedAMG':>9} {'vs CSR':>8} {'vs MF':>8} {'RelDiff':>10}"
        print(hdr)
        print("-" * len(hdr))
        for cname, comp in comparisons.items():
            print(
                f"{cname:<24} {comp['n_dofs']:>7d} "
                f"{comp['baseline_mf_cg_jacobi_ms']:>8.1f}m "
                f"{comp['baseline_csr_cg_jacobi_ms']:>8.1f}m "
                f"{comp['improved_full_auto_ms']:>8.1f}m "
                f"{comp['improved_full_chebyshev_ms']:>8.1f}m "
                f"{comp['improved_full_amg_ms']:>8.1f}m "
                f"{comp['improved_cached_amg_ms']:>8.1f}m "
                f"{comp['speedup_best_full_vs_csr']:>7.2f}x "
                f"{comp['speedup_best_full_vs_mf']:>7.1f}x "
                f"{comp['rel_l2_diff_vs_baseline']:>10.2e}"
            )

        print("\n3D GPU Scalability (Improved Branch Only):")
        for cname, s3 in new_data["scalability_3d"].items():
            cheb = s3["solvers"]["full_chebyshev"]
            amg = s3["solvers"]["full_amg"]
            camg = s3["solvers"]["cached_amg"]
            print(
                f"  {cname:<28} DOFs={s3['n_dofs']:<6d} "
                f"Cheb={cheb['median_ms']:.1f}ms ({cheb['iterations']} it, |R|={cheb['residual_norm']:.2e}) | "
                f"AMG={amg['median_ms']:.1f}ms ({amg['iterations']} it) | "
                f"CachedAMG={camg['median_ms']:.1f}ms ({camg['iterations']} it)"
            )

        print(f"\nResults saved to: {OUTPUT_JSON}")

        # Hard assertions for accuracy and VRAM cap
        for cname, comp in comparisons.items():
            assert comp["agreement_passed"], (
                f"Numerical disagreement on {cname}: rel_diff={comp['rel_l2_diff_vs_baseline']:.3e} >= 1e-7"
            )
        assert combined["gpu"]["vram_within_cap"], (
            f"Peak JAX VRAM exceeded 50% cap ({VRAM_CAP_MIB} MiB): "
            f"base={base_data['peak_jax_vram_mib']:.1f}, new={new_data['peak_jax_vram_mib']:.1f}"
        )


if __name__ == "__main__":
    main()
