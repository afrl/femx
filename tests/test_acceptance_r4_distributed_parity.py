"""Independent black-box acceptance & challenger tests for R4 (Distributed Parity):
Verifies `femx.distributed` matches single-process `femx` within solver tolerance across
h-p refinement (p > 2, mixed-p, hp), cross-rank hanging nodes/edges/faces (from_problem &
from_subdomain), distributed AMR cycles (refinement, coarsening, Kelly & ZZ estimators, transfer),
distributed XFEM enrichments (1D, 2D, 3D), and changing-DoF `DistributedIncrementalProblem` reuse.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
import femx.distributed as fxd
from jetsci.distributed import InProcessCommGroup, create_mock_petsc_world


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _merge_deg1_meshes(m_a: fx.Mesh, m_b: fx.Mesh, tol: float = 1e-11) -> fx.Mesh:
    verts_all = np.concatenate([m_a.vertices, m_b.vertices], axis=0)
    keys = np.round(verts_all / tol).astype(np.int64)
    _, unique_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(unique_idx)
    rank_of = np.empty_like(order)
    rank_of[order] = np.arange(len(order))
    remap = rank_of[inv]
    c_a = remap[: m_a.n_vertices][m_a.cells]
    c_b = remap[m_a.n_vertices :][m_b.cells]
    return fx.Mesh(verts_all[unique_idx[order]], np.concatenate([c_a, c_b], axis=0), m_a.cell_type, degree=1)


def _rhs_smooth(x: jax.Array) -> jax.Array:
    return 1.2 + 0.6 * jnp.sin(jnp.pi * x[:, 0]) - 0.3 * x[:, -1]


# ---------------------------------------------------------------------------
# 0. Top-Level `femx` & `femx.distributed` Public API Surface Verification
# ---------------------------------------------------------------------------


def test_r4_top_level_and_distributed_public_exports_present() -> None:
    expected_top = (
        "build_hp_constraints",
        "AdaptiveMesh",
        "AdaptationResult",
        "kelly_error_estimator",
        "zz_error_estimator",
        "estimate_hp_smoothness",
        "mark_elements",
        "mark_hp_elements",
        "transfer_solution",
        "HyperplaneLevelSet",
        "SphereLevelSet",
        "CrackLevelSet",
        "HeavisideEnrichment",
        "RidgeEnrichment",
        "CrackTipBranchEnrichment",
        "CustomEnrichment",
        "XFEMSpace",
        "XFEMProblem",
        "BimaterialPhysics",
        "NitscheInterfaceContribution",
        "InterfaceJumpContribution",
        "IncrementalProblem",
        "ReuseStats",
        "DistributedXFEMSpace",
        "DistributedXFEMProblem",
        "DistributedAdaptiveProblem",
        "DistributedIncrementalProblem",
        "distributed_kelly_error_estimator",
        "distributed_zz_error_estimator",
        "distributed_estimate_hp_smoothness",
        "mark_elements_distributed",
        "mark_hp_elements_distributed",
        "transfer_distributed_solution",
    )
    for sym in expected_top:
        assert hasattr(fx, sym), f"Missing top-level export fx.{sym}"
        assert sym in fx.__all__, f"{sym} missing from fx.__all__"

    for sym in expected_top[-10:]:
        assert hasattr(fxd, sym), f"Missing distributed export fxd.{sym}"
        assert sym in fxd.__all__, f"{sym} missing from fxd.__all__"


# ---------------------------------------------------------------------------
# 1. Distributed hp-Refinement (p > 2, Mixed-p, & Combined hp) Across 1D, 2D, 3D
# ---------------------------------------------------------------------------


def _make_1d_combined_hp_mesh() -> fx.Mesh:
    am = fx.AdaptiveMesh(fx.unit_interval(6, degree=2))
    am.adapt(refine_cells=[1, 4], p_changes={0: 4, 2: 3, 5: 3}, balance=True)
    return am.mesh


@pytest.mark.parametrize(
    "name,mesh_builder,is_vector",
    [
        ("1d_mixed_p234", lambda: fx.unit_interval(6, degree=1).with_cell_degrees([2, 4, 3, 2, 3, 2]), False),
        ("1d_combined_hp", _make_1d_combined_hp_mesh, False),
        ("2d_quad_mixed_p23", lambda: fx.rectangle_quad(3, 3, degree=1).with_cell_degrees([2, 3, 2, 3, 3, 2, 2, 3, 2]), True),
        ("2d_mixed_shape_p3", lambda: fx.rectangle_mixed_tri_quad(3, 2, degree=3), False),
        ("3d_hex_p3", lambda: fx.box_hex(2, 2, 1, degree=3), False),
        ("3d_tet_mixed_p23", lambda: fx.box_tet(2, 1, 1, degree=1).with_cell_degrees([2 if i % 2 == 0 else 3 for i in range(12)]), False),
    ],
)
def test_r4_distributed_hp_and_mixed_p_parity_jax_and_petsc(
    name: str, mesh_builder: Callable[[], fx.Mesh], is_vector: bool
) -> None:
    mesh = mesh_builder()
    d = mesh.dim
    n_comp = d if is_vector else 1
    phys = (
        fx.LinearElasticity(E=120.0, nu=0.28, dim=d, formulation=("plane_strain" if d == 2 else "3d"))
        if is_vector
        else fx.HeatDiffusion(conductivity=1.6, dim=d)
    )
    bc_val = (lambda x: jnp.stack([0.1 * x[:, 0], -0.05 * x[:, 1]], axis=-1)) if is_vector else (lambda x: 0.4 * x[:, 0] + 0.2 * (x[:, -1] ** 2))
    body_fn = (lambda x: jnp.stack([0.5 * x[:, 0], -0.3 * x[:, 1]], axis=-1)) if is_vector else _rhs_smooth

    sp_ref = fx.FunctionSpace(mesh, n_components=n_comp)
    prob_ref = fx.Problem(
        sp_ref, phys, dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, value=bc_val)], body_force=body_fn
    )
    sol_ref = prob_ref.solve(fx.SolverConfig(method="direct"))

    n_ranks = 3
    dd = fxd.decompose_mesh(mesh, n_ranks, method="graph")
    group = InProcessCommGroup(size=n_ranks, cuda_aware=True)
    mock_petsc = create_mock_petsc_world(group)

    def worker(comm):
        r = comm.rank
        # (a) Startup full-mesh decomposition (`from_problem`) on JAX GMRES+RAS and CG+ASM/BlockJacobi:
        dp_jax = fxd.DistributedProblem.from_problem(prob_ref, comm=comm, decomposition=dd)
        cfg_ras = fxd.DistributedSolverConfig(
            backend="jax", method="gmres", preconditioner="ras", rtol=1e-11, atol=1e-13, max_iter=500
        )
        dsol_ras = dp_jax.solve(cfg_ras)
        sym_prec = "block_jacobi" if is_vector else "additive_schwarz"
        cfg_sym = fxd.DistributedSolverConfig(
            backend="jax", method="cg", preconditioner=sym_prec, rtol=1e-11, atol=1e-13, max_iter=500
        )
        dsol_sym = dp_jax.solve(cfg_sym)

        # (b) Pre-decomposed subdomain mode (`from_subdomain`) on mock PETSc backend:
        sub = fxd.negotiate_subdomain_mesh(dd.subdomain(r), comm)
        ext_v = fxd.exterior_boundary_vertices(sub, comm)
        dp_sub = fxd.DistributedProblem.from_subdomain(
            sub,
            phys,
            comm=comm,
            n_components=n_comp,
            dirichlet_bcs=[fx.DirichletBC(nodes=ext_v, value=bc_val)],
            body_force=body_fn,
            bcs_are_global=False,
        )
        cfg_petsc = fxd.DistributedSolverConfig(
            backend="petsc", method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13, max_iter=800, petsc_module=mock_petsc[r]
        )
        dsol_sub = dp_sub.solve(cfg_petsc)
        return (
            np.asarray(dsol_ras.gather_u_flat()),
            np.asarray(dsol_sym.gather_u_flat()),
            np.asarray(dsol_sub.gather_u_flat()),
        )

    res = group.run_spmd(worker)
    u_ref = np.asarray(sol_ref.u_flat)
    for u_ras, u_sym, u_sub in res:
        np.testing.assert_allclose(u_ras, u_ref, rtol=1e-8, atol=1e-9, err_msg=f"{name} from_problem RAS mismatch")
        np.testing.assert_allclose(u_sym, u_ref, rtol=1e-8, atol=1e-9, err_msg=f"{name} from_problem CG mismatch")
        np.testing.assert_allclose(u_sub, u_ref, rtol=1e-8, atol=1e-9, err_msg=f"{name} from_subdomain PETSc mismatch")


# ---------------------------------------------------------------------------
# 2. Cross-Rank Non-Conforming Hanging Nodes, Edges, & Faces (2D & 3D)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim,p_coarse,p_fine",
    [
        (2, 2, 2),
        (2, 3, 2),  # coarse-higher-than-fine hp hanging interface straddling Rank 0 <-> Rank 1!
        (3, 2, 2),
        (3, 2, 3),  # 3D hanging face + 4 hanging edges straddling Rank 0 <-> Rank 1!
    ],
)
def test_r4_cross_rank_hanging_interfaces_from_problem_and_from_subdomain(
    dim: int, p_coarse: int, p_fine: int
) -> None:
    """Explicitly places the coarse cell on Rank 0 and the fine refined cells on Rank 1 so the
    entire non-conforming hanging interface coincides with the inter-rank partition boundary!
    """
    if dim == 2:
        left = fx.rectangle_quad(1, 1, bounds=((0.0, 1.0), (0.0, 1.0)), degree=1)
        right = fx.rectangle_quad(1, 1, bounds=((1.0, 2.0), (0.0, 1.0)), degree=1).refine(1)
    else:
        left = fx.box_hex(1, 1, 1, bounds=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), degree=1)
        right = fx.box_hex(1, 1, 1, bounds=((1.0, 2.0), (0.0, 1.0), (0.0, 1.0)), degree=1).refine(1)

    base_nc = _merge_deg1_meshes(left, right)
    degs = [p_coarse] * left.n_cells + [p_fine] * right.n_cells
    mesh = base_nc.to_degree(p_coarse) if p_coarse == p_fine else base_nc.with_cell_degrees(degs)
    p_eff = min(p_coarse, p_fine)

    # Partition strictly by cell centroid x < 1.0 (Rank 0 = coarse) vs x > 1.0 (Rank 1 = fine)!
    cell_owner = []
    for cb in mesh.cell_blocks:
        cx = mesh.vertices[cb.cells[:, : cb.cell_type.n_vertices]].mean(axis=1)[:, 0]
        cell_owner.append(np.where(cx < 1.0, 0, 1))
    cell_owner_arr = np.concatenate(cell_owner).astype(np.int32)
    subs = fxd.subdomains_from_cell_partition(mesh, cell_owner_arr, n_parts=2)

    # Exact degree-p_eff polynomial u(x) = 0.2 + 0.5*x_0 + 0.3*(x_0**p_eff) - 0.3*(x_1**p_eff):
    u_ex = lambda x: 0.2 + 0.5 * x[:, 0] + 0.3 * (x[:, 0] ** p_eff) - 0.3 * (x[:, 1] ** p_eff)
    rhs_ex = lambda x: -p_eff * (p_eff - 1) * 0.3 * ((x[:, 0] ** (p_eff - 2)) - (x[:, 1] ** (p_eff - 2)))

    phys = fx.HeatDiffusion(conductivity=1.0, dim=dim)
    prob_ref = fx.Problem(
        fx.FunctionSpace(mesh, n_components=1),
        phys,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, value=lambda x: u_ex(jnp.asarray(x, dtype=jnp.float64)))],
        body_force=rhs_ex,
    )
    sol_ref = prob_ref.solve(fx.SolverConfig(method="direct"))
    assert float(sol_ref.l2_error(lambda x: u_ex(x)[..., None])) < 1e-11

    group = InProcessCommGroup(size=2, cuda_aware=True)
    mock_petsc = create_mock_petsc_world(group)

    def worker(comm):
        r = comm.rank
        # (a) `from_problem` across the forced Rank 0 <-> Rank 1 non-conforming cut:
        dp_prob = fxd.DistributedProblem.from_problem(prob_ref, comm=comm, decomposition=subs)
        assert len(dp_prob.space.hanging_constraints) == len(prob_ref.space.hanging_constraints) > 0
        cfg_asm = fxd.DistributedSolverConfig(
            backend="jax", method="cg", preconditioner="additive_schwarz", rtol=1e-12, atol=1e-14, max_iter=500
        )
        dsol_prob = dp_prob.solve(cfg_asm)

        # (b) `from_subdomain` with collective cross-rank hanging discovery on JAX GMRES+RAS & PETSc:
        sub = fxd.negotiate_subdomain_mesh(subs[r], comm)
        ext_v = fxd.exterior_boundary_vertices(sub, comm)
        ext_coords = sub.mesh.vertices[ext_v]
        on_cut_interior = np.isclose(ext_coords[:, 0], 1.0, atol=1e-8) & (ext_coords[:, 1] > 1e-6) & (ext_coords[:, 1] < 1.0 - 1e-6)
        if dim == 3:
            on_cut_interior = on_cut_interior & (ext_coords[:, 2] > 1e-6) & (ext_coords[:, 2] < 1.0 - 1e-6)
        assert not np.any(on_cut_interior), f"Rank {r}: interior x=1 hanging vertex leaked as exterior!"

        dp_sub = fxd.DistributedProblem.from_subdomain(
            sub,
            phys,
            comm=comm,
            n_components=1,
            dirichlet_bcs=[fx.DirichletBC(nodes=ext_v, value=lambda x: u_ex(jnp.asarray(x, dtype=jnp.float64)))],
            body_force=rhs_ex,
            bcs_are_global=False,
        )
        assert len(dp_sub.space.hanging_constraints) == len(prob_ref.space.hanging_constraints) > 0
        cfg_ras = fxd.DistributedSolverConfig(
            backend="jax", method="gmres", preconditioner="ras", rtol=1e-12, atol=1e-14, max_iter=500
        )
        dsol_sub = dp_sub.solve(cfg_ras)
        cfg_petsc = fxd.DistributedSolverConfig(
            backend="petsc", method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14, max_iter=800, petsc_module=mock_petsc[r]
        )
        dsol_petsc = dp_sub.solve(cfg_petsc)
        return (
            np.asarray(dsol_prob.gather_u_flat()),
            np.asarray(dsol_sub.gather_u_flat()),
            np.asarray(dsol_petsc.gather_u_flat()),
            float(dsol_sub.l2_error(lambda x: u_ex(x)[..., None])),
        )

    u_ref = np.asarray(sol_ref.u_flat)
    for u_prob, u_sub, u_petsc, l2_err in group.run_spmd(worker):
        assert l2_err < 1e-10
        np.testing.assert_allclose(u_prob, u_ref, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(u_sub, u_ref, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(u_petsc, u_ref, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# 3. Distributed AMR Estimators, Refinement, Coarsening, & Transfer (1D, 2D, 3D)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim,macro_builder",
    [
        (1, lambda: fx.unit_interval(8, degree=1)),
        (2, lambda: fx.rectangle_quad(4, 4, degree=1)),
        (3, lambda: fx.box_hex(2, 2, 2, degree=1)),
    ],
)
def test_r4_distributed_amr_estimators_and_refine_coarsen_cycles_match_single_process(
    dim: int, macro_builder: Callable[[], fx.Mesh]
) -> None:
    # Moving localized Gaussian peak (off-diagonal centers avoid exact symmetry ties in fixed_fraction):
    c_a = jnp.asarray([0.15, 0.21, 0.17][:dim], dtype=jnp.float64)
    c_b = jnp.asarray([0.85, 0.79, 0.83][:dim], dtype=jnp.float64)
    alpha = 80.0 if dim == 1 else (40.0 if dim == 2 else 25.0)

    def make_exact(c_vec: jax.Array):
        u_pt = lambda pt: jnp.exp(-alpha * jnp.sum((pt - c_vec) ** 2))
        hess = jax.hessian(u_pt)
        return (
            lambda x: jax.vmap(u_pt)(jnp.asarray(x, dtype=jnp.float64)),
            jax.vmap(lambda pt: -jnp.trace(hess(pt))),
        )

    u_a, rhs_a = make_exact(c_a)
    u_b, rhs_b = make_exact(c_b)
    phys = fx.HeatDiffusion(conductivity=1.0, dim=dim)

    # Single-process reference AMR run (refine at c_a -> move to c_b & refine + coarsen):
    am_ref = fx.AdaptiveMesh(macro_builder())
    sp_r0 = fx.FunctionSpace(am_ref.mesh, n_components=1, hierarchy=am_ref)
    prob_r0 = fx.Problem(sp_r0, phys, dirichlet_bcs=[fx.DirichletBC.on_boundary(am_ref.mesh, value=u_a)], body_force=rhs_a)
    sol_r0 = prob_r0.solve(fx.SolverConfig(method="direct"))
    eta_kelly_ref0 = np.asarray(fx.kelly_error_estimator(sol_r0, problem=prob_r0))
    eta_zz_ref0 = np.asarray(fx.zz_error_estimator(sol_r0))
    smooth_ref0 = np.asarray(fx.estimate_hp_smoothness(sol_r0))
    ref_m0, _ = fx.mark_elements(eta_kelly_ref0, strategy="fixed_fraction", refine_fraction=0.25, coarsen_fraction=0.0, hierarchy=am_ref)
    am_ref.adapt(refine_cells=ref_m0, balance=True)

    # Step 2 on single-process at `c_b` (marking both refine & coarsen):
    sp_r1 = fx.FunctionSpace(am_ref.mesh, n_components=1, hierarchy=am_ref)
    prob_r1 = fx.Problem(sp_r1, phys, dirichlet_bcs=[fx.DirichletBC.on_boundary(am_ref.mesh, value=u_b)], body_force=rhs_b)
    sol_r1 = prob_r1.solve(fx.SolverConfig(method="direct"))
    eta_kelly_ref1 = np.asarray(fx.kelly_error_estimator(sol_r1, problem=prob_r1))
    ref_m1, crs_m1 = fx.mark_elements(
        eta_kelly_ref1, strategy="fixed_fraction", refine_fraction=0.25, coarsen_fraction=0.45, hierarchy=am_ref
    )
    delta_ref2 = am_ref.adapt(refine_cells=ref_m1, coarsen_cells=crs_m1, balance=True)
    assert len(delta_ref2.coarsened_children_to_parent) > 0
    sp_r2 = fx.FunctionSpace(am_ref.mesh, n_components=1, hierarchy=am_ref)
    prob_r2 = fx.Problem(
        sp_r2,
        phys,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(am_ref.mesh, value=u_b)],
        body_force=rhs_b,
    )
    u_tr2_ref = np.asarray(
        fx.transfer_solution(sol_r1.u_flat, sp_r1, sp_r2, delta_ref2, constraints=prob_r2.constraint_system)
    )
    sol_r2 = prob_r2.solve(fx.SolverConfig(method="direct"))

    # Multi-rank SPMD distributed AMR cycle on independent per-rank AdaptiveMesh hierarchies:
    group = InProcessCommGroup(size=2, cuda_aware=True)
    dcfg = fxd.DistributedSolverConfig(
        backend="jax", method="gmres", preconditioner="ras", rtol=1e-11, atol=1e-13, max_iter=500
    )

    def worker(comm):
        am_d = fx.AdaptiveMesh(macro_builder())
        dap = fxd.DistributedAdaptiveProblem(
            am_d,
            phys,
            comm=comm,
            dirichlet_bcs=[fx.DirichletBC.on_boundary(am_d.mesh, value=u_a)],
            body_force=rhs_a,
        )
        dsol0 = dap.solve(dcfg)
        eta_k0 = np.asarray(fxd.distributed_kelly_error_estimator(dsol0, problem=dap.problem, return_global=True))
        eta_z0 = np.asarray(fxd.distributed_zz_error_estimator(dsol0, return_global=True))
        sm0 = np.asarray(fxd.distributed_estimate_hp_smoothness(dsol0, return_global=True))

        eta_k0_owned = fxd.distributed_kelly_error_estimator(dsol0, problem=dap.problem, return_global=False)
        rm0, _ = fxd.mark_elements_distributed(
            eta_k0_owned, dap.space, comm, strategy="fixed_fraction", refine_fraction=0.25, coarsen_fraction=0.0, hierarchy=am_d
        )
        _, _ = dap.adapt(refine_mask=rm0, solution=dsol0, balance=True)

        # Update to feature `c_b` on adapted non-conforming mesh:
        dap2 = fxd.DistributedAdaptiveProblem(
            am_d,
            phys,
            comm=comm,
            dirichlet_bcs=[fx.DirichletBC.on_boundary(am_d.mesh, value=u_b)],
            body_force=rhs_b,
        )
        dsol1 = dap2.solve(dcfg)
        old_sp1 = dap2.space
        eta_k1_owned = fxd.distributed_kelly_error_estimator(dsol1, problem=dap2.problem, return_global=False)
        rm1, cm1 = fxd.mark_elements_distributed(
            eta_k1_owned, dap2.space, comm, strategy="fixed_fraction", refine_fraction=0.25, coarsen_fraction=0.45, hierarchy=am_d
        )
        delta_d2, u_tr2 = dap2.adapt(refine_mask=rm1, coarsen_mask=cm1, solution=dsol1, balance=True)
        # Also verify explicit `transfer_distributed_solution` API directly across refine+coarsen:
        u_tr2_direct = fxd.transfer_distributed_solution(
            dsol1.u_owned,
            old_sp1,
            dap2.space,
            delta_d2,
            constraint_plan=dap2.problem.constraint_plan,
            dirichlet_bcs=dap2._dirichlet_bcs,
            bcs_are_global=True,
        )
        dsol2 = dap2.solve(dcfg, u0=u_tr2)
        return (
            eta_k0,
            eta_z0,
            sm0,
            len(delta_d2.coarsened_children_to_parent),
            np.asarray(dap2.space.gather_to_global(u_tr2_direct)),
            np.asarray(dsol2.gather_u_flat()),
        )

    for eta_k0, eta_z0, sm0, n_coarsened, u_tr2_dist, u_dist2 in group.run_spmd(worker):
        np.testing.assert_allclose(eta_k0, eta_kelly_ref0, rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(eta_z0, eta_zz_ref0, rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(sm0, smooth_ref0, rtol=1e-9, atol=1e-11)
        assert n_coarsened == len(delta_ref2.coarsened_children_to_parent) > 0
        np.testing.assert_allclose(u_tr2_dist, u_tr2_ref, rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(u_dist2, np.asarray(sol_r2.u_flat), rtol=1e-8, atol=1e-9)


# ---------------------------------------------------------------------------
# 4. Distributed XFEM Enrichments Across 1D, 2D, and 3D (JAX & Mock PETSc)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim,builder",
    [
        (1, lambda: fx.unit_interval(6, degree=1)),
        (2, lambda: fx.rectangle_quad(4, 4, degree=1)),
        (3, lambda: fx.box_hex(3, 2, 2, degree=1)),
    ],
)
def test_r4_distributed_xfem_bimaterial_and_heaviside_jump_parity_1d_2d_3d(
    dim: int, builder: Callable[[], fx.Mesh]
) -> None:
    mesh = builder()
    # Oblique interface cutting across partition boundaries so enriched DOFs are shared across ranks!
    n_raw = np.array([0.35, 1.0, -0.2][:dim], dtype=np.float64)
    n_unit = n_raw / np.linalg.norm(n_raw)
    p0 = np.array([0.471] + [0.483] * (dim - 1), dtype=np.float64)
    ls = fx.HyperplaneLevelSet(point=p0, normal=n_unit)
    p0_j, n_j = jnp.asarray(p0), jnp.asarray(n_unit)

    # (A) Weak discontinuity: BimaterialPhysics + RidgeEnrichment(mode="moes")
    k_neg, k_pos = 1.0, 7.0
    u_bimat = lambda x: jnp.where(
        jnp.sum((x - p0_j) * n_j, axis=-1) < 0.0,
        jnp.sum((x - p0_j) * n_j, axis=-1) / k_neg,
        jnp.sum((x - p0_j) * n_j, axis=-1) / k_pos,
    )
    bimat = fx.BimaterialPhysics(fx.HeatDiffusion(k_neg, dim=dim), fx.HeatDiffusion(k_pos, dim=dim), ls)
    xsp_w = fx.XFEMSpace(mesh, n_components=1, enrichments=[fx.RidgeEnrichment(ls, mode="moes")], level_set=ls)
    xprob_w = fx.XFEMProblem(
        xsp_w, bimat, dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, value=lambda x: u_bimat(jnp.asarray(x, dtype=jnp.float64)))]
    )
    sol_w_ref = xprob_w.solve(fx.SolverConfig(method="direct"))

    # (B) Strong discontinuity: HeavisideEnrichment + InterfaceJumpContribution ([[u]] = 1.75)
    u_jump = lambda x: 0.4 * x[:, 0] + jnp.where(jnp.sum((x - p0_j) * n_j, axis=-1) < 0.0, 0.0, 1.75)
    phys_s = fx.HeatDiffusion(conductivity=1.5, dim=dim)
    xsp_s = fx.XFEMSpace(mesh, n_components=1, enrichments=[fx.HeavisideEnrichment(ls)], level_set=ls)
    jc = fx.InterfaceJumpContribution(xsp_s, phys_s, jump_value=1.75, flux_jump=0.0, penalty=80.0, enforce_jump=True)
    xprob_s = fx.XFEMProblem(
        xsp_s,
        phys_s,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, value=lambda x: u_jump(jnp.asarray(x, dtype=jnp.float64)))],
        contributions=[jc],
    )
    sol_s_ref = xprob_s.solve(fx.SolverConfig(method="direct"))

    dd_w = fxd.decompose_mesh(mesh, 2, method="graph")
    group = InProcessCommGroup(size=2, cuda_aware=True)
    mock_petsc = create_mock_petsc_world(group)

    def worker(comm):
        r = comm.rank
        dp_w = fxd.DistributedXFEMProblem.from_problem(xprob_w, comm=comm, decomposition=dd_w)
        dsol_w = dp_w.solve(
            fxd.DistributedSolverConfig(backend="jax", method="gmres", preconditioner="ras", rtol=1e-11, atol=1e-13, max_iter=500)
        )

        # Also exercise pre-decomposed `DistributedXFEMSpace` + `DistributedXFEMProblem` (`from_subdomain` flow):
        sub_w = fxd.negotiate_subdomain_mesh(dd_w.subdomain(r), comm)
        ext_v = fxd.exterior_boundary_vertices(sub_w, comm)
        dxsp_sub = fxd.DistributedXFEMSpace(
            sub_w, comm, n_components=1, enrichments=[fx.RidgeEnrichment(ls, mode="moes")], level_set=ls
        )
        dp_w_sub = fxd.DistributedXFEMProblem(
            dxsp_sub,
            bimat,
            dirichlet_bcs=[fx.DirichletBC(nodes=ext_v, value=lambda x: u_bimat(jnp.asarray(x, dtype=jnp.float64)))],
            bcs_are_global=False,
        )
        dsol_w_sub = dp_w_sub.solve(
            fxd.DistributedSolverConfig(backend="jax", method="cg", preconditioner="additive_schwarz", rtol=1e-11, atol=1e-13, max_iter=500)
        )

        dp_s = fxd.DistributedXFEMProblem.from_problem(xprob_s, comm=comm)
        dsol_s = dp_s.solve(
            fxd.DistributedSolverConfig(
                backend="petsc", method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13, max_iter=800, petsc_module=mock_petsc[r]
            )
        )
        return (
            np.asarray(dsol_w.gather_u_flat()),
            np.asarray(dsol_w_sub.gather_u_flat()),
            np.asarray(dsol_s.gather_u_flat()),
        )

    for u_w_dist, u_w_sub, u_s_dist in group.run_spmd(worker):
        np.testing.assert_allclose(u_w_dist, np.asarray(sol_w_ref.u_flat), rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(u_w_sub, np.asarray(sol_w_ref.u_flat), rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(u_s_dist, np.asarray(sol_s_ref.u_flat), rtol=1e-8, atol=1e-9)


# ---------------------------------------------------------------------------
# 5. Distributed Changing-DoF Incremental Reuse (`DistributedIncrementalProblem`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim,builder",
    [
        (1, lambda: fx.unit_interval(12, degree=1)),
        (2, lambda: fx.rectangle_quad(6, 3, degree=1)),
        (3, lambda: fx.box_hex(4, 2, 2, degree=1)),
    ],
)
def test_r4_distributed_incremental_single_element_enrichment_and_amr_lockstep_reuse(
    dim: int, builder: Callable[[], fx.Mesh]
) -> None:
    """Enriches a single element on Rank 0 (leaving Rank 1 completely untouched!), then executes
    distributed local h-refinement and coarsening, verifying SPMD lockstep, untouched-rank reuse,
    and solver-tolerance parity against single-process `IncrementalProblem`.
    """
    mesh = builder()
    phys = fx.HeatDiffusion(conductivity=1.5, dim=dim)
    bcs_fn = lambda m: [fx.DirichletBC.on_boundary(m, value=lambda x: 0.3 * x[:, 0])]

    # Partition along x-axis into 2 ranks (`rcb`) and pick the corner cell nearest the origin on Rank 0!
    dd = fxd.decompose_mesh(mesh, 2, method="rcb")
    r0_cids = dd.subdomain(0).global_cell_ids
    r0_only_cell = int(r0_cids[int(np.argmin(mesh.cell_centroids()[r0_cids].sum(axis=1)))])
    bump_fn = lambda x: jnp.exp(-30.0 * jnp.sum((x - jnp.zeros(dim)) ** 2, axis=-1))

    # Single-process reference `IncrementalProblem`:
    inc_ref = fx.IncrementalProblem(mesh, phys, dirichlet_bcs_fn=bcs_fn, body_force=_rhs_smooth)
    _ = inc_ref.solve(fx.SolverConfig(method="direct"))
    inc_ref.enrich_elements([r0_only_cell], bump_fn, cell_local=True, multiply_by_bubble=True)
    sol_enr_ref = inc_ref.solve(fx.SolverConfig(method="direct"))

    # Also reference single-process local AMR (refine -> refine origin-corner child -> coarsen):
    inc_amr_ref = fx.IncrementalProblem(mesh, phys, dirichlet_bcs_fn=bcs_fn, body_force=_rhs_smooth)
    _ = inc_amr_ref.solve(fx.SolverConfig(method="direct"))
    delta_r1 = inc_amr_ref.adapt(refine_cells=[r0_only_cell], balance=True)
    sol_amr_ref = inc_amr_ref.solve(fx.SolverConfig(method="direct"))
    ch_r1 = np.asarray(delta_r1.refined_parent_to_children[r0_only_cell], dtype=np.int32)
    child0 = int(ch_r1[int(np.argmin(inc_amr_ref.mesh.cell_centroids()[ch_r1].sum(axis=1)))])
    delta_r2 = inc_amr_ref.adapt(refine_cells=[child0], balance=True)
    sol_amr2_ref = inc_amr_ref.solve(fx.SolverConfig(method="direct"))
    grand_ids = list(delta_r2.refined_parent_to_children[child0])
    inc_amr_ref.adapt(coarsen_cells=grand_ids, balance=True)
    sol_coar_ref = inc_amr_ref.solve(fx.SolverConfig(method="direct"))

    prob_init = fx.Problem(fx.FunctionSpace(mesh, n_components=1), phys, dirichlet_bcs=bcs_fn(mesh), body_force=_rhs_smooth)
    group = InProcessCommGroup(size=2, cuda_aware=True)
    dcfg = fxd.DistributedSolverConfig(
        backend="jax", method="gmres", preconditioner="ras", rtol=1e-11, atol=1e-13, max_iter=500
    )

    def worker(comm):
        # 1. Single-element enrichment on Rank 0 while Rank 1 (including its overlap!) is 100% untouched:
        dinc = fxd.DistributedIncrementalProblem.from_problem(prob_init, comm=comm, decomposition=dd)
        _ = dinc.solve(dcfg)
        dinc.enrich_elements([r0_only_cell], bump_fn, cell_local=True, multiply_by_bubble=True, elements_are_global=True)
        dsol_enr = dinc.solve(dcfg)
        loc_st_enr = dinc.local_reuse_stats

        # 2. Localized AMR refinement -> second local refinement -> coarsening on Rank 0:
        am_local = fx.AdaptiveMesh(mesh)
        dinc_amr = fxd.DistributedIncrementalProblem.from_problem(
            prob_init, comm=comm, decomposition=dd, hierarchy=am_local
        )
        _ = dinc_amr.solve(dcfg)
        d_delta1 = dinc_amr.adapt(refine_cells=[r0_only_cell], balance=True)
        dinc_amr_sol = dinc_amr.solve(dcfg)
        loc_st_amr1 = dinc_amr.local_reuse_stats

        # Second local refinement stays in reduced-constraint space (`was_red=True -> True`),
        # so Rank 1's overlap subproblem is 100% unchanged (`overlap_changed=False` LU reuse!):
        d_ch1 = np.asarray(d_delta1.refined_parent_to_children[r0_only_cell], dtype=np.int32)
        d_child0 = int(d_ch1[int(np.argmin(d_delta1.mesh.cell_centroids()[d_ch1].sum(axis=1)))])
        d_delta2 = dinc_amr.adapt(refine_cells=[d_child0], balance=True)
        dinc_amr2_sol = dinc_amr.solve(dcfg)
        loc_st_amr2 = dinc_amr.local_reuse_stats

        d_grand = list(d_delta2.refined_parent_to_children[d_child0])
        dinc_amr.adapt(coarsen_cells=d_grand, balance=True)
        dinc_coar_sol = dinc_amr.solve(dcfg)
        return (
            np.asarray(dsol_enr.gather_u_flat()),
            loc_st_enr.recomputed_elements,
            loc_st_enr.reused_elements,
            loc_st_enr.reused_preconditioner_blocks,
            loc_st_enr.recomputed_preconditioner_blocks,
            np.asarray(dinc_amr_sol.gather_u_flat()),
            loc_st_amr1.reused_elements,
            np.asarray(dinc_amr2_sol.gather_u_flat()),
            loc_st_amr2.reused_preconditioner_blocks,
            loc_st_amr2.recomputed_preconditioner_blocks,
            np.asarray(dinc_coar_sol.gather_u_flat()),
        )

    results = group.run_spmd(worker)
    for r, (
        u_enr,
        n_recomp_enr,
        n_reuse_enr,
        prec_reu_enr,
        prec_rec_enr,
        u_amr,
        n_reuse_amr,
        u_amr2,
        prec_reu_amr2,
        prec_rec_amr2,
        u_coar,
    ) in enumerate(results):
        np.testing.assert_allclose(u_enr, np.asarray(sol_enr_ref.u_flat), rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(u_amr, np.asarray(sol_amr_ref.u_flat), rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(u_amr2, np.asarray(sol_amr2_ref.u_flat), rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(u_coar, np.asarray(sol_coar_ref.u_flat), rtol=1e-8, atol=1e-9)
        if r == 1:
            assert n_recomp_enr == 0 and n_reuse_enr > 0, f"Expected untouched Rank 1 to recompute 0 elements, got {n_recomp_enr}"
            assert prec_reu_enr == 1 and prec_rec_enr == 0, "Expected overlap_changed=False Schwarz LU reuse on Rank 1"
            assert prec_reu_amr2 == 1 and prec_rec_amr2 == 0, "Expected overlap_changed=False Schwarz LU reuse on Rank 1 during local AMR"
        else:
            assert n_recomp_enr == 1 and n_reuse_enr > 0
        assert n_reuse_amr > 0


def test_r4_distributed_incremental_block_jacobi_region_physics_and_petsc_parity() -> None:
    """Verifies `DistributedBlockJacobiPreconditioner` incremental block reuse on vector elasticity,
    `RegionPhysics` automatic rebinding on adapted multi-region meshes, and stateful changing-DoF
    `backend='petsc'` (`DistributedPETScLinearSolver`) parity.
    """
    # (A) Vector LinearElasticity + Block-Jacobi incremental reuse:
    mesh_v = fx.rectangle_quad(6, 3, degree=1)
    phys_v = fx.LinearElasticity(E=100.0, nu=0.3, dim=2, formulation="plane_strain")
    bc_v = lambda m: [fx.DirichletBC.on_boundary(m, value=lambda x: jnp.stack([0.05 * x[:, 0], -0.02 * x[:, 1]], axis=-1))]
    bf_v = lambda x: jnp.stack([0.4 * x[:, 0], -0.3 * x[:, 1]], axis=-1)
    dd_v = fxd.decompose_mesh(mesh_v, 2, method="rcb")
    c0_v = int(dd_v.subdomain(0).global_cell_ids[0])
    bump_v = lambda x: jnp.exp(-25.0 * jnp.sum(x**2, axis=-1))

    inc_v_ref = fx.IncrementalProblem(mesh_v, phys_v, dirichlet_bcs_fn=bc_v, body_force=bf_v)
    _ = inc_v_ref.solve(fx.SolverConfig(method="direct"))
    inc_v_ref.enrich_elements([c0_v], bump_v, cell_local=True, multiply_by_bubble=True)
    sol_v_ref = inc_v_ref.solve(fx.SolverConfig(method="direct"))

    # (B) Multi-region `RegionPhysics` automatic rebinding across refine -> coarsen + mock PETSc:
    mesh_reg = fx.rectangle_quad(6, 3, degree=1).with_regions(
        {"left": lambda c: c[:, 0] < 0.5, "right": lambda c: c[:, 0] >= 0.5}
    )
    phys_reg = fx.RegionPhysics(
        mesh_reg, {"left": fx.HeatDiffusion(1.2, dim=2), "right": fx.HeatDiffusion(4.8, dim=2)}
    )
    bc_reg = lambda m: [fx.DirichletBC.on_boundary(m, value=lambda x: 0.25 * x[:, 0] + 0.1 * x[:, 1])]
    dd_reg = fxd.decompose_mesh(mesh_reg, 2, method="rcb")
    r0_reg_cids = dd_reg.subdomain(0).global_cell_ids
    c0_reg = int(r0_reg_cids[int(np.argmin(mesh_reg.cell_centroids()[r0_reg_cids].sum(axis=1)))])

    inc_reg_ref = fx.IncrementalProblem(mesh_reg, phys_reg, dirichlet_bcs_fn=bc_reg, body_force=_rhs_smooth)
    _ = inc_reg_ref.solve(fx.SolverConfig(method="direct"))
    reg_d1 = inc_reg_ref.adapt(refine_cells=[c0_reg], balance=True)
    reg_ch1 = np.asarray(reg_d1.refined_parent_to_children[c0_reg], dtype=np.int32)
    reg_child0 = int(reg_ch1[int(np.argmin(inc_reg_ref.mesh.cell_centroids()[reg_ch1].sum(axis=1)))])
    inc_reg_ref.adapt(refine_cells=[reg_child0], balance=True)
    sol_reg_ref = inc_reg_ref.solve(fx.SolverConfig(method="direct"))

    prob_v0 = fx.Problem(fx.FunctionSpace(mesh_v, n_components=2), phys_v, dirichlet_bcs=bc_v(mesh_v), body_force=bf_v)
    prob_reg0 = fx.Problem(
        fx.FunctionSpace(mesh_reg, n_components=1), phys_reg, dirichlet_bcs=bc_reg(mesh_reg), body_force=_rhs_smooth
    )
    group = InProcessCommGroup(size=2, cuda_aware=True)
    mock_petsc = create_mock_petsc_world(group)

    def worker(comm):
        r = comm.rank
        # (A) CG + Block-Jacobi incremental nodal block reuse:
        cfg_bj = fxd.DistributedSolverConfig(
            backend="jax", method="cg", preconditioner="block_jacobi", rtol=1e-11, atol=1e-13, max_iter=500
        )
        dinc_v = fxd.DistributedIncrementalProblem.from_problem(prob_v0, comm=comm, decomposition=dd_v)
        _ = dinc_v.solve(cfg_bj)
        dinc_v.enrich_elements([c0_v], bump_v, cell_local=True, multiply_by_bubble=True, elements_are_global=True)
        dsol_v = dinc_v.solve(cfg_bj)
        st_v = dinc_v.local_reuse_stats

        # (B) RegionPhysics rebinding across `adapt` on both CG+ASM (`overlap_changed=False`) & PETSc:
        cfg_asm = fxd.DistributedSolverConfig(
            backend="jax", method="cg", preconditioner="additive_schwarz", rtol=1e-11, atol=1e-13, max_iter=500
        )
        cfg_petsc = fxd.DistributedSolverConfig(
            backend="petsc", method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13, max_iter=800, petsc_module=mock_petsc[r]
        )
        dinc_reg = fxd.DistributedIncrementalProblem.from_problem(
            prob_reg0, comm=comm, decomposition=dd_reg, hierarchy=fx.AdaptiveMesh(mesh_reg)
        )
        _ = dinc_reg.solve(cfg_asm)
        d_reg_d1 = dinc_reg.adapt(refine_cells=[c0_reg], balance=True)
        assert isinstance(dinc_reg.physics, fx.RegionPhysics)
        _ = dinc_reg.solve(cfg_asm)
        dinc_reg.adapt(refine_cells=[reg_child0], balance=True)
        assert isinstance(dinc_reg.physics, fx.RegionPhysics)
        dsol_reg_asm = dinc_reg.solve(cfg_asm)
        st_reg_asm = dinc_reg.local_reuse_stats

        dinc_petsc = fxd.DistributedIncrementalProblem.from_problem(
            prob_reg0, comm=comm, decomposition=dd_reg, hierarchy=fx.AdaptiveMesh(mesh_reg)
        )
        _ = dinc_petsc.solve(cfg_petsc)
        dinc_petsc.adapt(refine_cells=[c0_reg], balance=True)
        dinc_petsc.adapt(refine_cells=[reg_child0], balance=True)
        dsol_reg_petsc = dinc_petsc.solve(cfg_petsc)
        dinc_petsc.destroy()
        return (
            np.asarray(dsol_v.gather_u_flat()),
            st_v.reused_preconditioner_blocks,
            st_v.recomputed_preconditioner_blocks,
            np.asarray(dsol_reg_asm.gather_u_flat()),
            st_reg_asm.reused_preconditioner_blocks,
            np.asarray(dsol_reg_petsc.gather_u_flat()),
        )

    for r, (u_v, bj_reu, bj_rec, u_reg_asm, asm_reu, u_reg_petsc) in enumerate(group.run_spmd(worker)):
        np.testing.assert_allclose(u_v, np.asarray(sol_v_ref.u_flat), rtol=1e-8, atol=1e-9)
        assert bj_reu > 0, f"Rank {r}: expected reused 2x2 Block-Jacobi nodal blocks, got {bj_reu}"
        if r == 1:
            assert bj_rec == 0, f"Rank 1 untouched nodal blocks should have 0 recomputed blocks, got {bj_rec}"
            assert asm_reu == 1, "Expected overlap_changed=False Additive Schwarz reuse on Rank 1"
        np.testing.assert_allclose(u_reg_asm, np.asarray(sol_reg_ref.u_flat), rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(u_reg_petsc, np.asarray(sol_reg_ref.u_flat), rtol=1e-8, atol=1e-9)
