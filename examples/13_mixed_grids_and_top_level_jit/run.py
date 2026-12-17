"""Example 13: Bulk Mixed-Element Grids & End-to-End Top-Level JAX JIT Compilation.

Demonstrates the restored bulk mixed-grid batching and top-level ``jax.jit``
capabilities across ``femx`` and ``jetsci``:

  1. **Mixed-Grid 2D (Quad + Triangle, Q2/P2) & 3D (Hex8 + Tet4) Mechanics + Lossless I/O**:
     - Builds a quadratic 2D mixed ``QUAD + TRIANGLE`` mesh (``rectangle_mixed_tri_quad``)
       with two same-shape element batches (``FunctionSpace.batches``), verifies lossless
       multi-block VTU round-trip via ``write_vtu`` / ``read_mesh``, validates an exact
       6x bi-material stress jump across the Quad/Tri interface with ``RegionPhysics``,
       and solves a mixed-grid 2D cantilever and 3D ``box_mixed_tet_hex`` (``HEX8 + TET4``)
       patch test + bending beam under top-level JIT AMG.
  2. **Direct Top-Level ``jax.jit(Problem.solve)`` with Dynamic Geometry & BCs + Shape AD**:
     - Wraps ``prob.solve(cfg, vertices=..., dirichlet_values=..., neumann_values=...)``
       directly in ``@jax.jit`` on a mixed 2D grid, runs a multi-shape/multi-load sweep
       with zero retracing (``traces == 1``), verifies each point against a fresh static
       ``Problem``, and validates reverse-mode ``jax.grad`` wrt shape taper and traction
       against central finite differences.
  3. **Single-Trace ``solve_load_steps()`` with Top-Level JIT AMG & Sparse JIT Constraints**:
     - Runs an 8-step finite-strain Neo-Hookean continuation via ``jax.jit(prob.solve_load_steps)``
       (``jax.lax.scan``) with end-to-end Symbolic-Numeric JIT AMG (``preconditioner="amg"``),
       verifying ``traces == 1``, exact AMG execution, and agreement with direct reference.
     - Solves a mixed-grid periodic + MPC constrained RVE under top-level ``jax.jit`` using
       pure-JAX sparse ``ConstraintReductionPlan`` (zero CPU SciPy round-trips).
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import jax
import jax.numpy as jnp
import matplotlib.collections as mcoll
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

import femx as fx
from femx import (
    CellBlock,
    CellType,
    DirichletBC,
    FunctionSpace,
    HeatDiffusion,
    Hyperelasticity,
    LinearElasticity,
    LoadStepSolutions,
    Mesh,
    MultiPointConstraint,
    NeumannBC,
    PeriodicBC,
    Problem,
    RegionPhysics,
    Solution,
    SolverConfig,
    box_mixed_tet_hex,
    read_mesh,
    rectangle_mixed_tri_quad,
    write_vtu,
)

jax.config.update("jax_enable_x64", True)

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _rel_err(a: Any, b: Any) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(aa - bb) / max(float(np.linalg.norm(bb)), 1e-12))


def _poly_collection_2d(
    verts: np.ndarray,
    mesh: Mesh,
    cell_values_by_block: list[np.ndarray],
    *,
    cmap: str = "viridis",
    edgecolor: str = "k",
    linewidth: float = 0.35,
    clim: tuple[float, float] | None = None,
) -> mcoll.PolyCollection:
    """Build a Matplotlib PolyCollection across all 2D cell blocks (corner polygons)."""
    polys: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    for blk, cvals in zip(mesh.cell_blocks, cell_values_by_block):
        nc = blk.cell_type.n_vertices
        corners = blk.cells[:, :nc]
        for row in corners:
            polys.append(verts[row, :2])
        vals.append(np.asarray(cvals, dtype=np.float64).ravel())
    all_vals = np.concatenate(vals)
    pc = mcoll.PolyCollection(
        polys, array=all_vals, cmap=cmap, edgecolors=edgecolor, linewidths=linewidth
    )
    if clim is not None:
        pc.set_clim(*clim)
    return pc


# ---------------------------------------------------------------------------
# Part 1: Mixed 2D (Q2 Quad + P2 Tri) & 3D (Hex8 + Tet4) + Lossless VTU I/O
# ---------------------------------------------------------------------------


def run_part1_mixed_2d_and_3d() -> dict[str, Any]:
    """Mixed 2D bi-material laminate + cantilever and 3D mixed Hex8+Tet4 solve."""
    print("\n=== Part 1: Mixed 2D (Q2+P2) & 3D (Hex8+Tet4) Grids + Lossless VTU I/O ===")

    # 1A. 2D Mixed Q2 Quad (left, x < 0.5) + P2 Tri (right, x >= 0.5) bi-material laminate
    base_lam = rectangle_mixed_tri_quad(10, 4, bounds=((0.0, 1.0), (0.0, 1.0)), degree=2)
    tagged_blocks = [
        CellBlock(
            cb.cell_type,
            cb.degree,
            cb.cells,
            np.full((cb.n_cells,), 10 if cb.cell_type == CellType.QUAD else 20, dtype=np.int32),
        )
        for cb in base_lam.cell_blocks
    ]
    mesh_lam = Mesh.from_blocks(
        base_lam.vertices,
        tagged_blocks,
        region_names={"quad_left": 10, "tri_right": 20},
    )

    # Lossless multi-block VTU round-trip
    with tempfile.TemporaryDirectory(prefix="femx_ex13_") as td:
        vtu_path = Path(td) / "mixed_q2_p2.vtu"
        write_vtu(vtu_path, mesh_lam)
        mesh_rt = read_mesh(vtu_path)

    assert mesh_rt.is_mixed
    assert len(mesh_rt.cell_blocks) == 2
    assert {(b.cell_type, b.degree) for b in mesh_rt.cell_blocks} == {
        (CellType.QUAD, 2),
        (CellType.TRIANGLE, 2),
    }
    assert mesh_rt.n_cells == mesh_lam.n_cells
    for cb_orig, cb_rt in zip(mesh_lam.cell_blocks, mesh_rt.cell_blocks):
        np.testing.assert_array_equal(cb_rt.cells, cb_orig.cells)
        assert cb_rt.cell_tags is not None and cb_orig.cell_tags is not None
        np.testing.assert_array_equal(cb_rt.cell_tags, cb_orig.cell_tags)

    # Re-attach named aliases to integer region tags loaded from VTU (VTU stores numeric cell_tags)
    mesh_rt = Mesh.from_blocks(
        mesh_rt.vertices,
        mesh_rt.cell_blocks,
        region_names={"quad_left": 10, "tri_right": 20},
    )

    E1, nu1 = 100.0, 0.1
    E2, nu2 = 150.0, 0.4
    sig0 = 12.0
    space_lam = FunctionSpace(mesh_rt, n_components=2)
    assert len(space_lam.batches) == 2

    phys_lam = RegionPhysics(
        mesh_rt,
        {
            "quad_left": LinearElasticity(E=E1, nu=nu1, dim=2, formulation="plane_strain"),
            "tri_right": LinearElasticity(E=E2, nu=nu2, dim=2, formulation="plane_strain"),
        },
    )
    bcs_lam = [
        DirichletBC.from_predicate(mesh_rt, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
        DirichletBC.from_predicate(
            mesh_rt, lambda x: (x[:, 1] < 1e-12) | (x[:, 1] > 1.0 - 1e-12), 0.0, component=1
        ),
    ]
    nbcs_lam = [NeumannBC.on_boundary(mesh_rt, lambda x: x[:, 0] > 1.0 - 1e-12, [sig0, 0.0])]
    prob_lam = Problem(space_lam, phys_lam, bcs_lam, nbcs_lam)
    cfg_amg = SolverConfig(method="cg", preconditioner="amg", rtol=1e-10, atol=1e-12)
    sol_lam = jax.jit(lambda: prob_lam.solve(cfg_amg))()
    assert bool(sol_lam.solver_info.converged)
    assert sol_lam.solver_info.preconditioner == "amg"

    # Exact plane-strain analytical solution & 6x sigma_yy jump across x = 0.5
    C11_1 = E1 * (1.0 - nu1) / ((1.0 + nu1) * (1.0 - 2.0 * nu1))
    C11_2 = E2 * (1.0 - nu2) / ((1.0 + nu2) * (1.0 - 2.0 * nu2))
    eps_1, eps_2 = sig0 / C11_1, sig0 / C11_2
    x_v = mesh_rt.vertices[:, 0]
    u_x_exact = np.where(x_v <= 0.5, eps_1 * x_v, 0.5 * eps_1 + eps_2 * (x_v - 0.5))
    lam_disp_err = float(np.max(np.abs(np.asarray(sol_lam.u)[:, 0] - u_x_exact)))
    sig_yy_left_exact = (nu1 / (1.0 - nu1)) * sig0
    sig_yy_right_exact = (nu2 / (1.0 - nu2)) * sig0

    stress_lam = sol_lam.compute_derived("stress")
    cell_sig_all = np.asarray(stress_lam.cell_values)[:, 1, 1]
    offsets_lam = mesh_rt.block_offsets
    cell_sig_blocks = [
        cell_sig_all[offsets_lam[i] : offsets_lam[i + 1]] for i in range(len(mesh_rt.cell_blocks))
    ]
    # Note: batch 0 is QUAD (left), batch 1 is TRIANGLE (right)
    q_idx = next(i for i, b in enumerate(space_lam.batches) if b.cell_type == CellType.QUAD)
    t_idx = next(i for i, b in enumerate(space_lam.batches) if b.cell_type == CellType.TRIANGLE)
    jump_ratio = float(np.mean(cell_sig_blocks[t_idx]) / np.mean(cell_sig_blocks[q_idx]))
    assert lam_disp_err < 1e-10
    assert abs(jump_ratio - 6.0) < 1e-9

    # 1B. 2D Mixed Q2 Quad + P2 Tri Cantilever Bending
    mesh_cant = rectangle_mixed_tri_quad(12, 4, bounds=((0.0, 4.0), (0.0, 1.0)), degree=2)
    space_cant = FunctionSpace(mesh_cant, n_components=2)
    phys_cant = LinearElasticity(E=1000.0, nu=0.3, dim=2, formulation="plane_stress")
    prob_cant = Problem(
        space_cant,
        phys_cant,
        dirichlet_bcs=[
            DirichletBC.from_predicate(mesh_cant, lambda x: x[:, 0] < 1e-12, (0.0, 0.0))
        ],
        neumann_bcs=[
            NeumannBC.on_boundary(mesh_cant, lambda x: x[:, 0] > 4.0 - 1e-12, (0.0, -2.5))
        ],
    )
    sol_cant = jax.jit(lambda: prob_cant.solve(cfg_amg))()
    assert bool(sol_cant.solver_info.converged)
    vm_cant = sol_cant.compute_derived("von_mises")
    vm_cant_all = np.asarray(vm_cant.cell_values)
    offsets_cant = mesh_cant.block_offsets
    vm_cant_blocks = [
        vm_cant_all[offsets_cant[i] : offsets_cant[i + 1]]
        for i in range(len(mesh_cant.cell_blocks))
    ]
    tip_uy_cant = float(np.mean(np.asarray(sol_cant.u)[mesh_cant.vertices[:, 0] > 4.0 - 1e-12, 1]))

    # 1C. 3D Mixed HEX8 + TET4 Patch Test & Bending Elasticity
    mesh_3d = box_mixed_tet_hex(6, 4, 4, bounds=((0.0, 1.5), (0.0, 1.0), (0.0, 1.0)), degree=1)
    assert mesh_3d.is_mixed and len(mesh_3d.cell_blocks) == 2

    # Exact 3D thermal linear patch test
    exact_3d = lambda x: 1.0 + 0.8 * x[:, 0] - 0.5 * x[:, 1] + 1.2 * x[:, 2]
    prob_patch = Problem(
        FunctionSpace(mesh_3d, n_components=1),
        HeatDiffusion(2.0, dim=3),
        dirichlet_bcs=[DirichletBC.on_boundary(mesh_3d, exact_3d)],
    )
    sol_patch = jax.jit(lambda: prob_patch.solve(cfg_amg))()
    patch_3d_err = sol_patch.l2_error(exact_3d)
    assert patch_3d_err < 1e-11

    # 3D mixed-grid cantilever bending (HEX8 on x<=0.75, TET4 on x>=0.75)
    space_3d = FunctionSpace(mesh_3d, n_components=3)
    prob_3d = Problem(
        space_3d,
        LinearElasticity(E=500.0, nu=0.3, dim=3, formulation="3d"),
        dirichlet_bcs=[
            DirichletBC.from_predicate(mesh_3d, lambda x: x[:, 0] < 1e-12, (0.0, 0.0, 0.0))
        ],
        neumann_bcs=[
            NeumannBC.on_boundary(mesh_3d, lambda x: x[:, 0] > 1.5 - 1e-12, (0.0, 0.0, -5.0))
        ],
    )
    sol_3d = jax.jit(lambda: prob_3d.solve(cfg_amg))()
    assert bool(sol_3d.solver_info.converged)
    tip_uz_3d = float(np.mean(np.asarray(sol_3d.u)[mesh_3d.vertices[:, 0] > 1.5 - 1e-12, 2]))

    print(
        f"  2D Mixed Q2+P2 VTU round-trip: {len(mesh_rt.cell_blocks)} blocks preserved "
        f"({space_lam.batches[q_idx].n_elements} Q2 + {space_lam.batches[t_idx].n_elements} P2, {space_lam.n_dofs} DOFs)"
    )
    print(
        f"  2D Bi-material laminate (JIT AMG, {int(sol_lam.solver_info.iterations)} iters): "
        f"max |u_x - u_exact| = {lam_disp_err:.3e}, sigma_yy jump = {jump_ratio:.6f}x (exact 6.0)"
    )
    print(
        f"  2D Mixed Q2+P2 cantilever ({space_cant.n_dofs} DOFs, JIT AMG "
        f"{int(sol_cant.solver_info.iterations)} iters): tip u_y = {tip_uy_cant:.5f}"
    )
    print(
        f"  3D Mixed Hex8+Tet4 ({space_3d.batches[0].n_elements} Hex8 + "
        f"{space_3d.batches[1].n_elements} Tet4, {space_3d.n_dofs} DOFs): "
        f"patch L2 err = {patch_3d_err:.3e}, cantilever tip u_z = {tip_uz_3d:.5f}"
    )

    return {
        "mesh_lam": mesh_rt,
        "space_lam": space_lam,
        "cell_sig_blocks": cell_sig_blocks,
        "sig_yy_left_exact": sig_yy_left_exact,
        "sig_yy_right_exact": sig_yy_right_exact,
        "lam_disp_err": lam_disp_err,
        "jump_ratio": jump_ratio,
        "mesh_cant": mesh_cant,
        "sol_cant": sol_cant,
        "vm_cant_blocks": vm_cant_blocks,
        "tip_uy_cant": tip_uy_cant,
        "mesh_3d": mesh_3d,
        "space_3d": space_3d,
        "sol_3d": sol_3d,
        "patch_3d_err": patch_3d_err,
        "tip_uz_3d": tip_uz_3d,
    }


# ---------------------------------------------------------------------------
# Part 2: Direct Top-Level jax.jit(Problem.solve) + Dynamic Geometry/BCs + AD
# ---------------------------------------------------------------------------


def run_part2_dynamic_jit_and_ad() -> dict[str, Any]:
    """Single-trace top-level JIT over dynamic vertices, Dirichlet & Neumann BCs + AD."""
    print("\n=== Part 2: Top-Level jax.jit(Problem.solve) with Dynamic Geometry & BCs + AD ===")

    base_mesh = rectangle_mixed_tri_quad(10, 4, bounds=((0.0, 2.0), (0.0, 1.0)), degree=1)
    space = FunctionSpace(base_mesh, n_components=2)
    physics = LinearElasticity(E=500.0, nu=0.3, dim=2, formulation="plane_stress")

    left_pred = lambda x: np.isclose(x[:, 0], 0.0)
    right_pred = lambda x: np.isclose(x[:, 0], 2.0)

    prob = Problem(
        space,
        physics,
        dirichlet_bcs=[DirichletBC.from_predicate(base_mesh, left_pred, (0.0, 0.0))],
        neumann_bcs=[NeumannBC.on_boundary(base_mesh, right_pred, (0.0, -1.0))],
    )
    cfg = SolverConfig(method="cg", preconditioner="block_jacobi", rtol=1e-12, atol=1e-14)
    base_verts = jnp.asarray(base_mesh.vertices, dtype=jnp.float64)

    def deform_beam(taper: jax.Array, length_scale: jax.Array) -> jax.Array:
        """Linearly taper beam height from 1.0 at x=0 to (1 - taper) at x=2*length_scale."""
        x = base_verts[:, 0]
        y = base_verts[:, 1]
        xi = x / 2.0
        x_new = length_scale * x
        y_mid = 0.5
        y_new = y_mid + (1.0 - taper * xi) * (y - y_mid)
        return jnp.column_stack([x_new, y_new])

    traces = {"count": 0}

    @jax.jit
    def solve_parametric(
        taper: jax.Array, length_scale: jax.Array, base_shift_y: jax.Array, tip_ty: jax.Array
    ) -> Solution:
        traces["count"] += 1
        verts_dyn = deform_beam(taper, length_scale)
        dir_val = jnp.array([0.0, base_shift_y], dtype=jnp.float64)
        neu_val = jnp.array([0.0, tip_ty], dtype=jnp.float64)
        return prob.solve(
            cfg,
            vertices=verts_dyn,
            dirichlet_values=dir_val,
            neumann_values=neu_val,
        )

    sweep_specs = [
        (0.00, 1.00, 0.00, -2.0),
        (0.30, 1.15, 0.02, -3.0),
        (0.55, 1.25, -0.01, -4.0),
    ]
    sweep_outputs: list[dict[str, Any]] = []
    max_ref_err = 0.0

    left_nodes = base_mesh.locate_vertices(left_pred)
    right_fblocks = base_mesh.locate_boundary_facet_blocks(right_pred)

    for taper_v, lscale_v, shift_v, ty_v in sweep_specs:
        sol_dyn = solve_parametric(
            jnp.asarray(taper_v),
            jnp.asarray(lscale_v),
            jnp.asarray(shift_v),
            jnp.asarray(ty_v),
        )
        assert bool(sol_dyn.solver_info.converged)
        verts_np = np.asarray(
            deform_beam(jnp.asarray(taper_v), jnp.asarray(lscale_v)), dtype=np.float64
        )
        # Verify against a fresh static Problem built on the deformed mesh
        ref_mesh = Mesh.from_blocks(verts_np, base_mesh.cell_blocks)
        ref_prob = Problem(
            FunctionSpace(ref_mesh, n_components=2),
            physics,
            dirichlet_bcs=[DirichletBC(nodes=left_nodes, value=(0.0, shift_v))],
            neumann_bcs=[NeumannBC.on_facets(right_fblocks, value=(0.0, ty_v))],
        )
        sol_ref = ref_prob.solve(cfg)
        err = _rel_err(sol_dyn.u, sol_ref.u)
        max_ref_err = max(max_ref_err, err)
        sweep_outputs.append(
            {
                "taper": taper_v,
                "length_scale": lscale_v,
                "tip_ty": ty_v,
                "verts": verts_np,
                "u": np.asarray(sol_dyn.u),
                "ref_err": err,
            }
        )

    assert traces["count"] == 1, f"Expected 1 XLA trace, got {traces['count']}"
    sweep_traces = traces["count"]
    assert max_ref_err < 1e-10

    # End-to-end reverse-mode AD through top-level jax.jit(prob.solve) wrt (taper, length_scale, tip_ty)
    def compliance_obj(taper: jax.Array, length_scale: jax.Array, tip_ty: jax.Array) -> jax.Array:
        sol = solve_parametric(
            taper, length_scale, jnp.asarray(0.0, dtype=jnp.float64), tip_ty
        )
        return 0.5 * jnp.sum(sol.u_flat * sol.u_flat)

    pt = (
        jnp.asarray(0.25, dtype=jnp.float64),
        jnp.asarray(1.10, dtype=jnp.float64),
        jnp.asarray(-2.50, dtype=jnp.float64),
    )
    grads_ad = [float(g) for g in jax.grad(compliance_obj, argnums=(0, 1, 2))(*pt)]
    eps = 1e-6
    grads_fd: list[float] = []
    for k in range(3):
        p_plus = list(pt)
        p_minus = list(pt)
        p_plus[k] = pt[k] + eps
        p_minus[k] = pt[k] - eps
        grads_fd.append(
            float((compliance_obj(*p_plus) - compliance_obj(*p_minus)) / (2.0 * eps))
        )
    ad_rel_errs = [_rel_err(ga, gf) for ga, gf in zip(grads_ad, grads_fd)]
    assert max(ad_rel_errs) < 1e-5

    print(
        f"  Dynamic geometry + BC sweep ({len(sweep_specs)} configs): "
        f"traces = {sweep_traces} (zero retracing), max err vs static ref = {max_ref_err:.3e}"
    )
    for name, ga, gf, re in zip(
        ("taper", "length_scale", "tip_traction_y"), grads_ad, grads_fd, ad_rel_errs
    ):
        print(f"  dJ/d({name:14s}): AD = {ga:+.8e}, FD = {gf:+.8e} (rel err = {re:.2e})")

    return {
        "base_mesh": base_mesh,
        "sweep_outputs": sweep_outputs,
        "traces": sweep_traces,
        "max_ref_err": max_ref_err,
        "grad_names": ("taper", "length_scale", "tip_traction_y"),
        "grads_ad": grads_ad,
        "grads_fd": grads_fd,
        "ad_rel_errs": ad_rel_errs,
    }


# ---------------------------------------------------------------------------
# Part 3: Single-Trace solve_load_steps (JIT AMG) & Sparse JIT Constraints
# ---------------------------------------------------------------------------


def run_part3_load_steps_amg_and_constraints() -> dict[str, Any]:
    """Nonlinear mixed-grid solve_load_steps with JIT AMG + sparse JIT Periodic/MPC RVE."""
    print("\n=== Part 3: Single-Trace solve_load_steps (JIT AMG) & Sparse JIT Constraints ===")

    # 3A. 8-step finite-strain Neo-Hookean continuation on mixed QUAD+TRI with top-level JIT AMG
    mesh_nl = rectangle_mixed_tri_quad(12, 6, bounds=((0.0, 2.0), (0.0, 1.0)), degree=1)
    space_nl = FunctionSpace(mesh_nl, n_components=2)
    prob_nl = Problem(
        space_nl,
        Hyperelasticity(E=120.0, nu=0.3, dim=2, formulation="plane_strain"),
        dirichlet_bcs=[
            DirichletBC.from_predicate(mesh_nl, lambda x: x[:, 0] < 1e-12, (0.0, 0.0))
        ],
        neumann_bcs=[
            NeumannBC.on_boundary(mesh_nl, lambda x: x[:, 0] > 2.0 - 1e-12, (0.0, -4.5))
        ],
    )
    cfg_nl_amg = SolverConfig(
        method="cg",
        preconditioner="amg",
        operator="csr",
        rtol=1e-10,
        atol=1e-12,
        nonlinear_rtol=1e-9,
        nonlinear_atol=1e-10,
    )

    nl_traces = {"count": 0}

    @jax.jit
    def run_continuation(scales: jax.Array) -> LoadStepSolutions:
        nl_traces["count"] += 1
        return prob_nl.solve_load_steps(scales, cfg_nl_amg)

    scales_8 = jnp.linspace(0.125, 1.0, 8, dtype=jnp.float64)
    t0 = time.perf_counter()
    sols_nl = run_continuation(scales_8)
    jax.block_until_ready(sols_nl.u_flats)
    t_compile = time.perf_counter() - t0

    t1 = time.perf_counter()
    sols_nl_2 = run_continuation(scales_8)
    jax.block_until_ready(sols_nl_2.u_flats)
    t_steady = time.perf_counter() - t1

    assert nl_traces["count"] == 1
    assert isinstance(sols_nl, LoadStepSolutions) and len(sols_nl) == 8
    assert all(bool(sols_nl[k].solver_info.converged) for k in range(8))

    # Verify final step against direct reference
    sol_ref_final = prob_nl.solve(
        SolverConfig(method="direct", nonlinear_rtol=1e-10, nonlinear_atol=1e-11),
        u0=sols_nl[-2].u_flat,
    )
    nl_ref_err = _rel_err(sols_nl[-1].u, sol_ref_final.u)
    assert nl_ref_err < 1e-8

    # Also compute linear-elastic reference slope for comparison
    prob_lin_cmp = Problem(
        space_nl,
        LinearElasticity(E=120.0, nu=0.3, dim=2, formulation="plane_strain"),
        dirichlet_bcs=prob_nl.dirichlet_bcs,
        neumann_bcs=prob_nl.neumann_bcs,
    )
    sol_lin_cmp = prob_lin_cmp.solve(SolverConfig(method="direct"))
    right_nodes = np.flatnonzero(mesh_nl.vertices[:, 0] > 2.0 - 1e-12)
    tip_uy_steps = [float(np.mean(np.asarray(sols_nl[k].u)[right_nodes, 1])) for k in range(8)]
    tip_uy_lin_full = float(np.mean(np.asarray(sol_lin_cmp.u)[right_nodes, 1]))
    tip_uy_lin_steps = [float(s) * tip_uy_lin_full for s in np.asarray(scales_8)]

    print(
        f"  8-step Neo-Hookean mixed-grid continuation (JIT AMG, {space_nl.n_dofs} DOFs): "
        f"traces = {nl_traces['count']}, compile+run = {t_compile:.2f}s, "
        f"steady 8-step scan = {t_steady*1e3:.1f} ms, err vs direct = {nl_ref_err:.2e}"
    )

    # 3B. Sparse JIT-pure PeriodicBC + MultiPointConstraint RVE on mixed QUAD+TRI grid
    mesh_rve = rectangle_mixed_tri_quad(10, 10, bounds=((0.0, 1.0), (0.0, 1.0)), degree=1)
    space_rve = FunctionSpace(mesh_rve, n_components=1)
    per_y = PeriodicBC.from_matching_boundaries(
        mesh_rve,
        lambda x: np.isclose(x[:, 1], 0.0),
        lambda x: np.isclose(x[:, 1], 1.0),
        shift=(0.0, 1.0),
    )
    verts_rve = mesh_rve.vertices
    mid_idx = np.flatnonzero(
        (verts_rve[:, 0] > 0.25)
        & (verts_rve[:, 0] < 0.75)
        & (verts_rve[:, 1] > 0.25)
        & (verts_rve[:, 1] < 0.75)
    )
    i_dep, i_1, i_2 = int(mid_idx[0]), int(mid_idx[1]), int(mid_idx[2])
    mpc_rve = MultiPointConstraint(
        dependent_dof=i_dep,
        independent_dofs=(i_1, i_2),
        weights=(0.5, 0.5),
        offset=0.15,
    )
    prob_rve = Problem(
        space_rve,
        HeatDiffusion(2.0, dim=2),
        dirichlet_bcs=[
            DirichletBC.from_predicate(mesh_rve, lambda x: np.isclose(x[:, 0], 0.0), 0.0),
            DirichletBC.from_predicate(mesh_rve, lambda x: np.isclose(x[:, 0], 1.0), 1.0),
        ],
        constraints=[per_y, mpc_rve],
        body_force=lambda x: 4.0 * jnp.sin(2.0 * jnp.pi * x[:, 1]),
    )
    cfg_rve = SolverConfig(method="cg", preconditioner="amg", operator="csr", rtol=1e-10, atol=1e-12)
    rve_traces = {"count": 0}

    @jax.jit
    def solve_rve(k_in: jax.Array) -> Solution:
        rve_traces["count"] += 1
        return prob_rve.solve(cfg_rve, params=k_in)

    sol_rve = solve_rve(jnp.asarray(2.0, dtype=jnp.float64))
    _ = solve_rve(jnp.asarray(3.0, dtype=jnp.float64))
    assert rve_traces["count"] == 1
    assert bool(sol_rve.solver_info.converged)
    u_rve = np.asarray(sol_rve.u_flat)
    per_err = float(np.max(np.abs(u_rve[per_y.slave_nodes] - u_rve[per_y.master_nodes])))
    mpc_err = float(abs(u_rve[i_dep] - (0.5 * u_rve[i_1] + 0.5 * u_rve[i_2] + 0.15)))
    assert per_err < 1e-12 and mpc_err < 1e-12

    print(
        f"  Sparse JIT PeriodicBC + MPC RVE (mixed QUAD+TRI, JIT AMG, "
        f"{int(sol_rve.solver_info.iterations)} iters): traces = {rve_traces['count']}, "
        f"periodic err = {per_err:.2e}, MPC err = {mpc_err:.2e}"
    )

    return {
        "scales_8": np.asarray(scales_8),
        "tip_uy_steps": tip_uy_steps,
        "tip_uy_lin_steps": tip_uy_lin_steps,
        "t_steady_scan_ms": t_steady * 1e3,
        "nl_traces": nl_traces["count"],
        "nl_ref_err": nl_ref_err,
        "mesh_rve": mesh_rve,
        "u_rve": u_rve,
        "per_y": per_y,
        "per_err": per_err,
        "mpc_err": mpc_err,
        "rve_traces": rve_traces["count"],
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def make_figure_1(p1: dict[str, Any]) -> Path:
    fig = plt.figure(figsize=(13.5, 9.2), constrained_layout=True)

    # (a) 2D Bi-material Mixed Q2+P2 Stress Jump
    ax1 = fig.add_subplot(2, 2, 1)
    mesh_lam: Mesh = p1["mesh_lam"]
    pc1 = _poly_collection_2d(
        mesh_lam.vertices,
        mesh_lam,
        p1["cell_sig_blocks"],
        cmap="coolwarm",
        edgecolor="#222222",
        linewidth=0.45,
    )
    ax1.add_collection(pc1)
    ax1.axvline(0.5, color="k", ls="--", lw=1.6, label="Quad/Tri Interface ($x=0.5$)")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.set_aspect("equal")
    ax1.set_title(
        f"(a) Mixed Q2 Quad + P2 Tri Laminate: $\\sigma_{{yy}}$ Jump = {p1['jump_ratio']:.4f}× (exact 6.0)"
    )
    ax1.set_xlabel("$x$")
    ax1.set_ylabel("$y$")
    ax1.legend(loc="lower right", fontsize=8.5)
    fig.colorbar(pc1, ax=ax1, label="$\\sigma_{yy}$", shrink=0.86)

    # (b) 2D Mixed Q2+P2 Deformed Cantilever Colored by Von Mises Stress
    ax2 = fig.add_subplot(2, 2, 2)
    mesh_cant: Mesh = p1["mesh_cant"]
    u_cant = np.asarray(p1["sol_cant"].u)
    scale_2d = 0.6
    verts_def = mesh_cant.vertices + scale_2d * u_cant
    pc2 = _poly_collection_2d(
        verts_def,
        mesh_cant,
        p1["vm_cant_blocks"],
        cmap="inferno",
        edgecolor="#111111",
        linewidth=0.35,
    )
    ax2.add_collection(pc2)
    ax2.set_xlim(-0.1, 4.25)
    ax2.set_ylim(verts_def[:, 1].min() - 0.15, 1.15)
    ax2.set_aspect("equal")
    ax2.set_title(
        f"(b) Mixed Q2+P2 Cantilever (JIT AMG, disp. ×{scale_2d:.1f})\n"
        f"Left: Q2 Quads | Right: P2 Triangles | tip $u_y = {p1['tip_uy_cant']:.4f}$"
    )
    ax2.set_xlabel("$x$")
    ax2.set_ylabel("$y$")
    fig.colorbar(pc2, ax=ax2, label="Von Mises Stress $\\sigma_{\\mathrm{vM}}$", shrink=0.86)

    # (c) 3D Mixed HEX8 + TET4 Deformed Surface
    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    mesh_3d: Mesh = p1["mesh_3d"]
    u_3d = np.asarray(p1["sol_3d"].u)
    verts_3d_def = mesh_3d.vertices + 3.0 * u_3d
    u_mag = np.linalg.norm(u_3d, axis=1)
    vmax = max(float(u_mag.max()), 1e-12)
    cmap_3d = plt.get_cmap("viridis")

    polys_3d: list[np.ndarray] = []
    face_colors: list[Any] = []
    for fblk in mesh_3d.boundary_facet_blocks():
        for row in fblk.facets:
            polys_3d.append(verts_3d_def[row])
            face_colors.append(cmap_3d(float(np.mean(u_mag[row])) / vmax))
    coll3d = Poly3DCollection(
        polys_3d, facecolors=face_colors, edgecolors="#222222", linewidths=0.25, alpha=0.92
    )
    ax3.add_collection3d(coll3d)
    ax3.set_xlim(0.0, 1.6)
    ax3.set_ylim(-0.05, 1.05)
    ax3.set_zlim(verts_3d_def[:, 2].min() - 0.1, 1.1)
    ax3.set_xlabel("$x$")
    ax3.set_ylabel("$y$")
    ax3.set_zlabel("$z$")
    ax3.view_init(elev=22, azim=-58)
    ax3.set_title(
        f"(c) 3D Mixed Hex8 ($x\\leq 0.75$) + Tet4 ($x\\geq 0.75$)\n"
        f"Patch $L^2$ err = {p1['patch_3d_err']:.2e} | tip $u_z = {p1['tip_uz_3d']:.4f}$"
    )

    # (d) Same-shape ElementBatch breakdown across 2D & 3D mixed grids
    ax4 = fig.add_subplot(2, 2, 4)
    labels = [
        "2D Q2+P2\nQuad Batch",
        "2D Q2+P2\nTri Batch",
        "3D Hex8+Tet4\nHex Batch",
        "3D Hex8+Tet4\nTet Batch",
    ]
    counts = [
        p1["space_lam"].batches[0].n_elements,
        p1["space_lam"].batches[1].n_elements,
        p1["space_3d"].batches[0].n_elements,
        p1["space_3d"].batches[1].n_elements,
    ]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    bars = ax4.bar(labels, counts, color=colors, edgecolor="#222222", width=0.58)
    for b, c in zip(bars, counts):
        ax4.text(
            b.get_x() + b.get_width() / 2.0,
            c + max(counts) * 0.025,
            f"{c} elems",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax4.set_ylim(0, max(counts) * 1.18)
    ax4.set_ylabel("Elements per Homogeneous JIT Batch")
    ax4.set_title("(d) Same-Shape ElementBatch Partitioning (Zero Per-Element Loops)")
    ax4.grid(True, axis="y", alpha=0.3)

    out_path = FIG_DIR / "mixed_grid_2d_3d_fields.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_figure_2(p2: dict[str, Any], p3: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), constrained_layout=True)

    # (a) Dynamic geometry & BC sweep from single top-level @jax.jit(Problem.solve)
    ax = axes[0, 0]
    base_mesh: Mesh = p2["base_mesh"]
    offsets_y = [0.0, -1.65, -3.45]
    palette = ["#1f77b4", "#2ca02c", "#d62728"]
    for idx, (item, y_off, col) in enumerate(zip(p2["sweep_outputs"], offsets_y, palette)):
        v_def = item["verts"] + 1.5 * item["u"]
        v_shift = v_def.copy()
        v_shift[:, 1] += y_off
        for blk in base_mesh.cell_blocks:
            nc = blk.cell_type.n_vertices
            for row in blk.cells[:, :nc]:
                poly = np.vstack([v_shift[row], v_shift[row[0]]])
                ax.plot(poly[:, 0], poly[:, 1], color=col, lw=0.65, alpha=0.85)
        ax.text(
            0.03,
            y_off + 1.06,
            f"Config {idx+1}: taper={item['taper']:.2f}, L×{item['length_scale']:.2f}, $t_y$={item['tip_ty']:.1f}",
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, alpha=0.92),
        )
    ax.set_aspect("equal")
    ax.set_xlim(-0.1, 3.05)
    ax.set_ylim(-4.1, 1.55)
    ax.set_title(
        f"(a) Dynamic Traced Geometry & BCs in @jax.jit(prob.solve)\n"
        f"traces = {p2['traces']} across all configs | max err vs static = {p2['max_ref_err']:.1e}"
    )
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$ (stacked configs)")
    ax.grid(True, alpha=0.25)

    # (b) Reverse-mode AD vs central FD through top-level jax.jit(Problem.solve)
    ax = axes[0, 1]
    x_pos = np.arange(len(p2["grad_names"]))
    w = 0.36
    ax.bar(
        x_pos - 0.5 * w,
        np.abs(p2["grads_ad"]),
        width=w,
        color="#1f77b4",
        label="Reverse-Mode jax.grad",
    )
    ax.bar(
        x_pos + 0.5 * w,
        np.abs(p2["grads_fd"]),
        width=w,
        color="#ff7f0e",
        alpha=0.85,
        label="Central Finite Difference",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        [
            f"{n}\n(rel err {e:.1e})"
            for n, e in zip(p2["grad_names"], p2["ad_rel_errs"])
        ],
        fontsize=8.5,
    )
    ax.set_yscale("log")
    ax.set_ylabel("$|\\partial J / \\partial \\theta|$ (log scale)")
    ax.set_title("(b) Exact End-to-End Shape & BC AD Through @jax.jit(prob.solve)")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend(fontsize=9)

    # (c) Single-trace jax.lax.scan solve_load_steps (Nonlinear Neo-Hookean + JIT AMG)
    ax = axes[1, 0]
    scales = p3["scales_8"]
    ax.plot(
        scales,
        -np.asarray(p3["tip_uy_lin_steps"]),
        "k--",
        lw=1.8,
        label="Small-Strain Linear Elasticity",
    )
    ax.plot(
        scales,
        -np.asarray(p3["tip_uy_steps"]),
        "o-",
        lw=2.3,
        ms=6,
        color="#d62728",
        label="Finite-Strain Neo-Hookean (JIT AMG scan)",
    )
    ax.set_xlabel("Load Continuation Factor $\\lambda$")
    ax.set_ylabel("Tip Downward Deflection $-u_y$")
    ax.set_title(
        f"(c) Single-Trace solve_load_steps() (8 steps, traces={p3['nl_traces']})\n"
        f"Steady 8-step JIT AMG scan: {p3['t_steady_scan_ms']:.1f} ms | err={p3['nl_ref_err']:.1e}"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # (d) Sparse JIT-pure PeriodicBC + MPC constrained mixed-grid RVE
    ax = axes[1, 1]
    mesh_rve: Mesh = p3["mesh_rve"]
    u_rve = p3["u_rve"]
    cell_u_blocks = [
        np.mean(u_rve[blk.cells[:, : blk.cell_type.n_vertices]], axis=1)
        for blk in mesh_rve.cell_blocks
    ]
    pc_rve = _poly_collection_2d(
        mesh_rve.vertices,
        mesh_rve,
        cell_u_blocks,
        cmap="plasma",
        edgecolor="#222222",
        linewidth=0.3,
    )
    ax.add_collection(pc_rve)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.set_title(
        f"(d) Sparse JIT PeriodicBC + MPC Mixed-Grid RVE (JIT AMG)\n"
        f"traces={p3['rve_traces']} | periodic err={p3['per_err']:.1e} | MPC err={p3['mpc_err']:.1e}"
    )
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    fig.colorbar(pc_rve, ax=ax, label="Temperature Field $T(x, y)$", shrink=0.86)

    out_path = FIG_DIR / "top_level_jit_workflows.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 84)
    print(f"Example 13: Mixed Grids & Top-Level JAX JIT Compilation (backend={jax.default_backend()})")
    print("=" * 84)

    p1 = run_part1_mixed_2d_and_3d()
    p2 = run_part2_dynamic_jit_and_ad()
    p3 = run_part3_load_steps_amg_and_constraints()

    fig1 = make_figure_1(p1)
    fig2 = make_figure_2(p2, p3)
    elapsed = time.perf_counter() - t_start

    print("\n" + "=" * 84)
    print(f"Saved figures:\n  - {fig1}\n  - {fig2}")
    print(f"Example 13 completed cleanly in {elapsed:.2f} s.")
    print("=" * 84)


if __name__ == "__main__":
    main()
