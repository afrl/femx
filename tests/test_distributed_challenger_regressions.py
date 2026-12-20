"""Gate 2 adversarial challenger regression tests for ``femx.distributed``.

Covers boundary, reference-differential, pre-decomposed vs full-mesh startup,
mixed-grid 1-shape ranks, 0-free-DOF / 0-owned-vertex / 0-cell ranks, cross-rank
constraint chains, and top-level ``@jax.jit`` + ``jax.grad`` / ``jax.jacfwd``
across ``solve`` and ``solve_load_steps`` on both ``backend='jax'`` and ``backend='petsc'``.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from femx import (
    CellType,
    ChennieMatrixDamage,
    CohesiveInterface,
    DirichletBC,
    ExponentialCohesiveLaw,
    FunctionSpace,
    HeatDiffusion,
    HierarchicalTestBasis,
    Hyperelasticity,
    LinearElasticity,
    Mesh,
    MockLearnedBasis,
    MockLearnedQuadrature,
    MockMLSolverInitializer,
    MultiPointConstraint,
    NeumannBC,
    OrthotropicPlasticity,
    PeriodicBC,
    Problem,
    RegionPhysics,
    SolverConfig,
    insert_cohesive_interface,
    rectangle_mixed_tri_quad,
    rectangle_quad,
    rectangle_tri,
    unit_interval,
)
from femx.distributed import (
    DistributedProblem,
    DistributedSolverConfig,
    SubdomainMesh,
    exterior_boundary_facet_blocks,
    exterior_boundary_vertices,
    negotiate_subdomain_mesh,
    subdomains_from_cell_partition,
)
from jetsci.distributed import (
    Communicator,
    InProcessCommGroup,
    create_mock_petsc_world,
    distributed_dot,
)


# ===========================================================================
# Part A: Adversarial Boundary & Reference-Differential Regressions
# ===========================================================================


@pytest.mark.parametrize("backend", ["jax", "petsc"])
def test_zero_free_owned_dofs_and_zero_owned_vertices_solves_and_ad(
    backend: str,
) -> None:
    """Verify ranks with 0 free owned DOFs and ranks with 0 owned vertices (n_owned==0) across JAX & PETSc."""
    # 1) Rank 0 owns 1 corner cell whose ALL owned vertices are Dirichlet-constrained (0 free owned DOFs)
    mesh_q = rectangle_quad(3, 3, degree=1)
    cxy = mesh_q.vertices[mesh_q.cells].mean(axis=1)
    co_q = np.where(
        (cxy[:, 0] < 0.34) & (cxy[:, 1] < 0.34),
        0,
        np.where(cxy[:, 0] < 0.67, 1, 2),
    ).astype(np.int32)
    bcs_q = [
        DirichletBC.from_predicate(
            mesh_q,
            lambda x: (x[:, 0] <= 1.0 / 3.0 + 1e-9) & (x[:, 1] <= 1.0 / 3.0 + 1e-9),
            value=[0.02, -0.01],
        ),
        DirichletBC.from_predicate(
            mesh_q, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.05, 0.03]
        ),
    ]
    phys_nh = Hyperelasticity(E=90.0, nu=0.30, dim=2, model="neo_hookean")
    prob_nh_ref = Problem(
        FunctionSpace(mesh_q, 2), phys_nh, dirichlet_bcs=bcs_q, body_force=[0.5, -0.3]
    )
    rcfg_nh = SolverConfig(
        method="gmres", rtol=1e-12, atol=1e-14, nonlinear_rtol=1e-11, nonlinear_atol=1e-12
    )
    sol_nh_ref = prob_nh_ref.solve(rcfg_nh)
    enu = jnp.array([90.0, 0.30], dtype=jnp.float64)
    d_nh_ref = prob_nh_ref.differentiable_solve(rcfg_nh)
    g_nh_ref = np.asarray(
        jax.grad(lambda z: jnp.sum(d_nh_ref({"E": z[0], "nu": z[1]}) ** 2))(enu)
    )
    subs_q = subdomains_from_cell_partition(mesh_q, co_q, n_parts=3)

    group = InProcessCommGroup(size=3, cuda_aware=True, timeout=20.0)
    worlds = create_mock_petsc_world(group) if backend == "petsc" else None

    def worker_zero_free(comm: Communicator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dp = DistributedProblem.from_subdomain(
            subs_q[comm.rank],
            phys_nh,
            comm=comm,
            n_components=2,
            dirichlet_bcs=bcs_q,
            body_force=[0.5, -0.3],
            bcs_are_global=True,
        )
        if comm.rank == 0:
            assert bool(jnp.all(dp.compiled_dirichlet.owned_constrained_mask))
        cfg = DistributedSolverConfig(
            backend=backend,  # type: ignore[arg-type]
            method="gmres",
            preconditioner="ras" if backend == "jax" else "jacobi",
            petsc_ksp_type="gmres",
            petsc_pc_type="bjacobi",
            rtol=1e-11,
            atol=1e-13,
            nonlinear_rtol=1e-10,
            nonlinear_atol=1e-12,
            petsc_module=None if worlds is None else worlds[comm.rank],
        )
        sol = dp.solve(cfg)
        ds = dp.differentiable_solve(cfg, gather=False)

        @jax.jit
        def loss(z: jax.Array) -> jax.Array:
            uo = ds({"E": z[0], "nu": z[1]})
            return distributed_dot(uo, uo, comm)

        return (
            np.asarray(sol.gather_u_flat()),
            np.asarray(jax.jit(jax.grad(loss))(enu)),
            np.asarray(jax.jit(jax.jacfwd(loss))(enu)),
        )

    runner = group.run_mpi_spmd if backend == "petsc" else group.run_spmd
    for u_got, g_rev, g_fwd in runner(worker_zero_free):
        np.testing.assert_allclose(u_got, np.asarray(sol_nh_ref.u_flat), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(g_rev, g_nh_ref, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(g_fwd, g_nh_ref, rtol=1e-5, atol=1e-8)

    # 2) Pre-decomposed subdomain where Rank 0 owns 1 interior cell and 0 vertices (n_owned == 0)
    mesh_t = rectangle_tri(3, 3, degree=1)
    cxy_t = mesh_t.vertices[mesh_t.cells].mean(axis=1)
    c0_idx = int(np.argmin(np.linalg.norm(cxy_t - np.array([[0.5, 0.5]]), axis=1)))
    co_t = np.where(cxy_t[:, 0] < 0.5, 1, 2).astype(np.int32)
    co_t[c0_idx] = 0
    v_owner = np.where(mesh_t.vertices[:, 0] < 0.5, 1, 2).astype(np.int32)
    v_in_1 = set(mesh_t.cells[co_t == 1].ravel().tolist())
    v_in_2 = set(mesh_t.cells[co_t == 2].ravel().tolist())
    for v in range(mesh_t.n_vertices):
        if v_owner[v] == 1 and v not in v_in_1:
            v_owner[v] = 2
        elif v_owner[v] == 2 and v not in v_in_2:
            v_owner[v] = 1

    phys_lin = LinearElasticity(E=100.0, nu=0.3, dim=2)
    bcs_t = [
        DirichletBC.from_predicate(mesh_t, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC.from_predicate(
            mesh_t, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.04, -0.02]
        ),
    ]
    prob_t_ref = Problem(
        FunctionSpace(mesh_t, 2), phys_lin, dirichlet_bcs=bcs_t, body_force=[0.3, -0.2]
    )
    sol_t_ref = prob_t_ref.solve(SolverConfig(method="cg", rtol=1e-12, atol=1e-14))
    vm_ref = np.asarray(sol_t_ref.compute_derived("von_mises").nodal_values())

    raw_subs = []
    for r in range(3):
        sel = np.flatnonzero(co_t == r).astype(np.int32)
        cells_g = mesh_t.cells[sel]
        g_verts = np.unique(cells_g.ravel()).astype(np.int32)
        g2l = {int(gv): i for i, gv in enumerate(g_verts)}
        cells_loc = np.vectorize(g2l.__getitem__, otypes=[np.int32])(cells_g)
        loc_m = Mesh(
            vertices=mesh_t.vertices[g_verts],
            cells=cells_loc,
            cell_type=CellType.TRIANGLE,
            degree=1,
        )
        raw_subs.append(
            SubdomainMesh.from_predecomposed(
                loc_m,
                g_verts,
                rank=r,
                n_parts=3,
                global_cell_ids=sel,
                n_global_vertices=mesh_t.n_vertices,
                n_global_cells=mesh_t.n_cells,
                vertex_owner=v_owner,
            )
        )

    group2 = InProcessCommGroup(size=3, cuda_aware=True, timeout=20.0)
    worlds2 = create_mock_petsc_world(group2) if backend == "petsc" else None

    def worker_zero_owned(comm: Communicator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sub = negotiate_subdomain_mesh(raw_subs[comm.rank], comm)
        if comm.rank == 0:
            assert sub.n_owned_vertices == 0
        dp = DistributedProblem.from_subdomain(
            sub,
            phys_lin,
            comm=comm,
            n_components=2,
            dirichlet_bcs=bcs_t,
            body_force=[0.3, -0.2],
            bcs_are_global=True,
        )
        cfg = DistributedSolverConfig(
            backend=backend,  # type: ignore[arg-type]
            method="cg",
            preconditioner="additive_schwarz" if backend == "jax" else "jacobi",
            petsc_ksp_type="cg",
            petsc_pc_type="bjacobi",
            rtol=1e-11,
            atol=1e-13,
            petsc_module=None if worlds2 is None else worlds2[comm.rank],
        )
        sol = dp.solve(cfg)
        vm_g = np.asarray(sol.compute_derived("von_mises").gather())
        gsol = sol.to_global_solution()
        return np.asarray(sol.gather_u_flat()), vm_g, np.asarray(gsol.u_flat)

    runner2 = group2.run_mpi_spmd if backend == "petsc" else group2.run_spmd
    for u_got, vm_got, ug_sol in runner2(worker_zero_owned):
        np.testing.assert_allclose(u_got, np.asarray(sol_t_ref.u_flat), rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(ug_sol, np.asarray(sol_t_ref.u_flat), rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(vm_got, vm_ref, rtol=1e-8, atol=1e-10)


def test_mixed_tri_quad_1shape_rank_per_block_body_force_tuple_params_and_tri6_consistent_l2() -> None:
    """Verify mixed TRI+QUAD 1-shape ranks with per-block (E_b, Q_b, U) body_force, uncondensed bubbles, and TRI6 L2."""
    m_mix = rectangle_mixed_tri_quad(4, 2, degree=1, split_x=2)
    tb_map = {
        CellType.QUAD: MockLearnedBasis.quadratic_bubble(CellType.QUAD, scale=0.8),
        CellType.TRIANGLE: MockLearnedBasis.quadratic_bubble(CellType.TRIANGLE, scale=0.6),
    }
    vb_map = {k: HierarchicalTestBasis.matching(v) for k, v in tb_map.items()}
    lq_map = {
        CellType.QUAD: MockLearnedQuadrature(cell_type=CellType.QUAD, degree=4),
        CellType.TRIANGLE: MockLearnedQuadrature(cell_type=CellType.TRIANGLE, degree=4),
    }
    sp_ref = FunctionSpace(
        m_mix,
        2,
        quadrature=lq_map,
        trial_basis=tb_map,
        test_basis=vb_map,
        condense_interior=False,
    )
    n_b0, q_b0 = sp_ref.batches[0].n_elements, sp_ref.batches[0].n_quad_points
    n_b1, q_b1 = sp_ref.batches[1].n_elements, sp_ref.batches[1].n_quad_points
    rng = np.random.default_rng(42)
    f_b0 = rng.uniform(-0.5, 1.5, size=(n_b0, q_b0, 2))
    f_b1 = rng.uniform(-0.5, 1.5, size=(n_b1, q_b1, 2))
    bcs = [DirichletBC.from_predicate(m_mix, lambda x: x[:, 0] <= 1e-12, value=[0.01, -0.02])]
    phys = LinearElasticity(E=110.0, nu=0.28, dim=2)
    prob_ref = Problem(sp_ref, phys, dirichlet_bcs=bcs, body_force=(f_b0, f_b1))

    bp_tup = tuple(b.trial_basis.default_params() for b in sp_ref.batches)  # type: ignore[union-attr]
    qp_tup = tuple(b.learned_quadrature.default_params() for b in sp_ref.batches)  # type: ignore[union-attr]
    sol_ref = prob_ref.solve(
        SolverConfig(method="cg", rtol=1e-12, atol=1e-14),
        basis_params=bp_tup,
        quad_params=qp_tup,
    )

    c_list = [m_mix.vertices[blk.cells].mean(axis=1) for blk in m_mix.cell_blocks]
    cx = np.vstack(c_list)[:, 0]
    co = np.where(cx < 0.25, 0, np.where(cx < 0.75, 1, 2)).astype(np.int32)
    subs = subdomains_from_cell_partition(m_mix, co, n_parts=3)

    group = InProcessCommGroup(size=3, cuda_aware=True, timeout=15.0)

    def worker_mix(comm: Communicator) -> np.ndarray:
        dp = DistributedProblem.from_subdomain(
            subs[comm.rank],
            phys,
            comm=comm,
            n_components=2,
            dirichlet_bcs=bcs,
            body_force=(f_b0, f_b1),
            bcs_are_global=True,
            space_kwargs={
                "quadrature": lq_map,
                "trial_basis": tb_map,
                "test_basis": vb_map,
                "condense_interior": False,
            },
        )
        dsol = dp.solve(
            DistributedSolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13),
            basis_params=bp_tup,
            quad_params=qp_tup,
        )
        return np.asarray(dsol.gather_u_flat())

    for u_got in group.run_spmd(worker_mix):
        np.testing.assert_allclose(u_got, np.asarray(sol_ref.u_flat), rtol=1e-9, atol=1e-11)

    # TRI6 degree-2 consistent L2 nodal projection across ranks (non-positive lumped mass fallback)
    mesh_t6 = rectangle_tri(3, 2, degree=2)
    bcs_t6 = [
        DirichletBC.from_predicate(mesh_t6, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC.from_predicate(mesh_t6, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.03, -0.01]),
    ]
    prob_t6 = Problem(FunctionSpace(mesh_t6, 2), phys, dirichlet_bcs=bcs_t6, body_force=[0.4, -0.2])
    sol_t6_ref = prob_t6.solve(SolverConfig(method="cg", rtol=1e-12, atol=1e-14))
    vm_lumped_ref = np.asarray(sol_t6_ref.compute_derived("von_mises").nodal_values(method="lumped_l2"))
    vm_cons_ref = np.asarray(sol_t6_ref.compute_derived("von_mises").nodal_values(method="consistent_l2"))

    def worker_t6(comm: Communicator) -> tuple[np.ndarray, np.ndarray]:
        dp = DistributedProblem.from_problem(prob_t6, comm=comm)
        sol = dp.solve(DistributedSolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13))
        fo = sol.compute_derived("von_mises")
        return np.asarray(fo.gather(method="lumped_l2")), np.asarray(fo.gather(method="consistent_l2"))

    for vl, vc in group.run_spmd(worker_t6):
        np.testing.assert_allclose(vl, vm_lumped_ref, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(vc, vm_cons_ref, rtol=1e-7, atol=1e-9)


def test_single_rank_nonzero_dirichlet_overlapping_bcs_curved_deg2_and_manifold_pu_neumann() -> None:
    """Verify 1-rank nonzero Dirichlet lockstep, overlapping last-BC-wins, curved deg-2 & 3D manifold PU Neumann."""
    # 1) Single-rank nonzero Dirichlet + overlapping y=0 BC + @jax.jit dynamic overrides (bcs_are_global=False)
    mesh = rectangle_quad(4, 2, degree=1)
    phys = LinearElasticity(E=120.0, nu=0.25, dim=2)
    cx = mesh.vertices[mesh.cells].mean(axis=1)[:, 0]
    co = np.where(cx < 0.25, 0, np.where(cx < 0.75, 1, 2)).astype(np.int32)
    subs = subdomains_from_cell_partition(mesh, co, n_parts=3)

    bcs_ref = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=[0.0, 0.0]),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.07, -0.03]),
        DirichletBC.from_predicate(
            mesh,
            lambda x: x[:, 1] <= 1e-12,
            value=lambda x: np.column_stack([0.02 * x[:, 0], -0.01 * x[:, 0]]),
        ),
    ]
    prob_ref = Problem(FunctionSpace(mesh, 2), phys, dirichlet_bcs=bcs_ref)
    sol_ref_static = prob_ref.solve(SolverConfig(method="cg", rtol=1e-12, atol=1e-14))
    dyn_dvals = ([0.01, 0.0], [0.09, -0.04], [0.03, 0.02])
    sol_ref_dyn = prob_ref.solve(
        SolverConfig(method="cg", rtol=1e-12, atol=1e-14), dirichlet_values=dyn_dvals
    )

    group = InProcessCommGroup(size=3, cuda_aware=True, timeout=15.0)

    def worker_dir(comm: Communicator) -> tuple[np.ndarray, np.ndarray]:
        sub = subs[comm.rank]
        n0 = exterior_boundary_vertices(sub, comm, lambda x: x[:, 0] <= 1e-12)
        n1 = exterior_boundary_vertices(sub, comm, lambda x: x[:, 0] >= 1.0 - 1e-12)
        ny = exterior_boundary_vertices(sub, comm, lambda x: x[:, 1] <= 1e-12)
        loc_bcs = [
            DirichletBC(nodes=n0, value=[0.0, 0.0]),
            DirichletBC(nodes=n1, value=[0.07, -0.03]),
            DirichletBC(
                nodes=ny,
                value=lambda x: jnp.column_stack([0.02 * x[:, 0], -0.01 * x[:, 0]]),
            ),
        ]
        dp = DistributedProblem.from_subdomain(
            sub, phys, comm=comm, n_components=2, dirichlet_bcs=loc_bcs, bcs_are_global=False
        )
        cfg = DistributedSolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13)
        s_stat = dp.solve(cfg)
        s_dyn = jax.jit(lambda dv: dp.solve(cfg, dirichlet_values=dv))(
            tuple(jnp.asarray(v, dtype=jnp.float64) for v in dyn_dvals)
        )
        return np.asarray(s_stat.gather_u_flat()), np.asarray(s_dyn.gather_u_flat())

    for u_stat, u_dyn in group.run_spmd(worker_dir):
        np.testing.assert_allclose(u_stat, np.asarray(sol_ref_static.u_flat), rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(u_dyn, np.asarray(sol_ref_dyn.u_flat), rtol=1e-9, atol=1e-11)

    # 2) Degree-2 curved boundary Neumann traction across checkerboard subdomains
    base_c = rectangle_quad(3, 3, degree=2)
    verts_c = base_c.vertices.copy()
    verts_c[:, 1] = verts_c[:, 1] * (1.0 + 0.15 * np.sin(math.pi * verts_c[:, 0]))
    curved = Mesh.from_blocks(verts_c, base_c.cell_blocks)
    top_fb_ref = curved.locate_boundary_facet_blocks(lambda m: m[:, 1] > 0.95)
    trac_fn = lambda x: jnp.column_stack([0.4 * x[:, 0], -1.2 - 0.3 * x[:, 1]])
    prob_curved = Problem(
        FunctionSpace(curved, 2),
        phys,
        dirichlet_bcs=[DirichletBC.from_predicate(curved, lambda x: x[:, 1] <= 1e-12, value=0.0)],
        neumann_bcs=[NeumannBC(kind="boundary", value=trac_fn, facet_blocks=top_fb_ref)],
    )
    sol_curved_ref = prob_curved.solve(SolverConfig(method="cg", rtol=1e-12, atol=1e-14))
    subs_chk = subdomains_from_cell_partition(
        curved, np.arange(curved.n_cells, dtype=np.int32) % 3, n_parts=3
    )

    def worker_curved(comm: Communicator) -> np.ndarray:
        sub = subs_chk[comm.rank]
        loc_y0 = exterior_boundary_vertices(sub, comm, lambda x: x[:, 1] <= 1e-12)
        loc_top = exterior_boundary_facet_blocks(sub, comm, lambda m: m[:, 1] > 0.95)
        dp = DistributedProblem.from_subdomain(
            sub,
            phys,
            comm=comm,
            n_components=2,
            dirichlet_bcs=[DirichletBC(nodes=loc_y0, value=0.0)],
            neumann_bcs=[NeumannBC(kind="boundary", value=trac_fn, facet_blocks=loc_top)],
            bcs_are_global=False,
        )
        sol = dp.solve(
            DistributedSolverConfig(
                method="cg", preconditioner="additive_schwarz", rtol=1e-11, atol=1e-13
            )
        )
        return np.asarray(sol.gather_u_flat())

    for u_got in group.run_spmd(worker_curved):
        np.testing.assert_allclose(u_got, np.asarray(sol_curved_ref.u_flat), rtol=1e-9, atol=1e-11)

    # 3) 2D surface manifold in 3D with PU nodal enrichment + boundary NeumannBC
    b_man = rectangle_tri(3, 3, degree=1)
    vx, vy = b_man.vertices[:, 0], b_man.vertices[:, 1]
    m_man = Mesh.from_blocks(np.column_stack([vx, vy, 0.2 * vx * vy]), b_man.cell_blocks)
    pu_tri = MockLearnedBasis(CellType.TRIANGLE, 1, n_nodal_enrichments=1, scale=0.4)
    f_man_ref = m_man.locate_boundary_facet_blocks(lambda m: m[:, 0] >= 1.0 - 1e-12)
    prob_man = Problem(
        FunctionSpace(m_man, 1, quadrature_degree=3, trial_basis=pu_tri),
        HeatDiffusion(1.3, dim=3),
        dirichlet_bcs=[DirichletBC.from_predicate(m_man, lambda x: x[:, 0] <= 1e-12, value=0.2)],
        neumann_bcs=[NeumannBC(kind="boundary", value=1.7, facet_blocks=f_man_ref)],
    )
    sol_man_ref = prob_man.solve(SolverConfig(method="gmres", rtol=1e-12, atol=1e-14))
    subs_man = subdomains_from_cell_partition(
        m_man, np.arange(m_man.n_cells, dtype=np.int32) % 3, n_parts=3
    )

    def worker_man(comm: Communicator) -> np.ndarray:
        sub = subs_man[comm.rank]
        lx0 = exterior_boundary_vertices(sub, comm, lambda x: x[:, 0] <= 1e-12)
        lx1 = exterior_boundary_facet_blocks(sub, comm, lambda m: m[:, 0] >= 1.0 - 1e-12)
        dp = DistributedProblem.from_subdomain(
            sub,
            HeatDiffusion(1.3, dim=3),
            comm=comm,
            n_components=1,
            dirichlet_bcs=[DirichletBC(nodes=lx0, value=0.2)],
            neumann_bcs=[NeumannBC(kind="boundary", value=1.7, facet_blocks=lx1)],
            bcs_are_global=False,
            space_kwargs={"quadrature_degree": 3, "trial_basis": pu_tri},
        )
        sol = dp.solve(
            DistributedSolverConfig(method="gmres", preconditioner="jacobi", rtol=1e-11, atol=1e-13)
        )
        return np.asarray(sol.gather_u_flat())

    for u_got in group.run_spmd(worker_man):
        np.testing.assert_allclose(u_got, np.asarray(sol_man_ref.u_flat), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("backend", ["jax", "petsc"])
def test_cross_rank_periodic_mpc_chain_and_jit_ad_on_jax_and_petsc(backend: str) -> None:
    """Verify cross-rank PeriodicBC + 2-hop MultiPointConstraint chain + dynamic Dirichlet + AD across backends."""
    mesh = rectangle_quad(4, 3, degree=1)
    sp = FunctionSpace(mesh, 2)
    phys = Hyperelasticity(E=105.0, nu=0.28, dim=2, model="neo_hookean")

    cx = mesh.vertices[mesh.cells].mean(axis=1)[:, 0]
    co = np.where(cx < 0.25, 0, np.where(cx < 0.75, 1, 2)).astype(np.int32)
    subs = subdomains_from_cell_partition(mesh, co, n_parts=3)

    bcs = [DirichletBC.from_predicate(mesh, lambda x: x[:, 1] <= 1e-12, value=[0.01, -0.005])]
    pbc = PeriodicBC.from_matching_boundaries(
        mesh,
        lambda x: (x[:, 0] <= 1e-12) & (x[:, 1] > 1e-8) & (x[:, 1] < 1.0 - 1e-8),
        lambda x: (x[:, 0] >= 1.0 - 1e-12) & (x[:, 1] > 1e-8) & (x[:, 1] < 1.0 - 1e-8),
        shift=[1.0, 0.0],
        offset=[0.02, -0.01],
    )
    top_mid = int(mesh.locate_vertices(lambda x: np.isclose(x[:, 0], 0.5) & np.isclose(x[:, 1], 1.0))[0])
    top_right = int(mesh.locate_vertices(lambda x: np.isclose(x[:, 0], 1.0) & np.isclose(x[:, 1], 1.0))[0])
    bot_left = int(mesh.locate_vertices(lambda x: np.isclose(x[:, 0], 0.0) & np.isclose(x[:, 1], 0.0))[0])
    slave_n = int(pbc.slave_nodes[0])

    mpc1 = MultiPointConstraint(
        dependent_dof=top_mid * 2,
        independent_dofs=(slave_n * 2, bot_left * 2),
        weights=(0.6, 0.4),
        offset=0.003,
    )
    mpc2 = MultiPointConstraint(
        dependent_dof=top_right * 2,
        independent_dofs=(top_mid * 2,),
        weights=(1.25,),
        offset=-0.002,
    )
    nbc = [NeumannBC.on_boundary(mesh, lambda m: m[:, 1] >= 1.0 - 1e-12, value=[0.2, -0.4])]
    prob_ref = Problem(sp, phys, dirichlet_bcs=bcs, neumann_bcs=nbc, constraints=[pbc, mpc1, mpc2])

    rcfg = SolverConfig(
        method="gmres", rtol=1e-12, atol=1e-14, nonlinear_rtol=1e-11, nonlinear_atol=1e-12
    )
    sol_ref = prob_ref.solve(rcfg, dirichlet_values=([0.025, -0.012],))
    enu = jnp.array([105.0, 0.28], dtype=jnp.float64)
    ds_ref = prob_ref.differentiable_solve(rcfg)
    g_ref = np.asarray(jax.grad(lambda z: jnp.sum(ds_ref({"E": z[0], "nu": z[1]}) ** 2))(enu))

    group = InProcessCommGroup(size=3, cuda_aware=True, timeout=20.0)
    worlds = create_mock_petsc_world(group) if backend == "petsc" else None

    def worker(comm: Communicator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dp = DistributedProblem.from_subdomain(
            subs[comm.rank],
            phys,
            comm=comm,
            n_components=2,
            dirichlet_bcs=bcs,
            neumann_bcs=nbc,
            constraints=[pbc, mpc1, mpc2],
            bcs_are_global=True,
            constraints_are_global=True,
        )
        cfg = DistributedSolverConfig(
            backend=backend,  # type: ignore[arg-type]
            method="gmres",
            preconditioner="ras" if backend == "jax" else "jacobi",
            petsc_ksp_type="gmres",
            petsc_pc_type="bjacobi",
            rtol=1e-11,
            atol=1e-13,
            nonlinear_rtol=1e-10,
            nonlinear_atol=1e-12,
            petsc_module=None if worlds is None else worlds[comm.rank],
        )
        sol = jax.jit(lambda dv: dp.solve(cfg, dirichlet_values=dv))(
            (jnp.asarray([0.025, -0.012], dtype=jnp.float64),)
        )
        ds = dp.differentiable_solve(cfg, gather=False)

        @jax.jit
        def loss(z: jax.Array) -> jax.Array:
            uo = ds({"E": z[0], "nu": z[1]})
            return distributed_dot(uo, uo, comm)

        return (
            np.asarray(sol.gather_u_flat()),
            np.asarray(jax.jit(jax.grad(loss))(enu)),
            np.asarray(jax.jit(jax.jacfwd(loss))(enu)),
        )

    runner = group.run_mpi_spmd if backend == "petsc" else group.run_spmd
    for u_got, g_rev, g_fwd in runner(worker):
        np.testing.assert_allclose(u_got, np.asarray(sol_ref.u_flat), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(g_rev, g_ref, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(g_fwd, g_ref, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("backend", ["jax", "petsc"])
def test_jit_and_ad_across_solve_load_steps_plasticity_and_uncondensed_bubbles(
    backend: str,
) -> None:
    """Verify @jax.jit (traces==1) + grad + jacfwd through solve_load_steps for plasticity & uncondensed bubbles."""
    mesh = rectangle_quad(3, 2, degree=1)
    ortho = OrthotropicPlasticity(
        E_x=100e3,
        E_y=12e3,
        E_z=12e3,
        nu_xy=0.3,
        nu_yz=0.35,
        nu_xz=0.3,
        G_xy=4.5e3,
        G_yz=3.5e3,
        G_xz=4.5e3,
        sigma_y0=38.0,
        H_iso=2.0e3,
        angle_deg=15.0,
        dim=2,
    )
    bcs_pl = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.012, 0.005]),
    ]
    prob_pl = Problem(FunctionSpace(mesh, 2), ortho, dirichlet_bcs=bcs_pl)
    p_pl0 = ortho.default_params()
    scales = jnp.array([0.5, 1.0], dtype=jnp.float64)
    z_pl = jnp.array([38.0, 2000.0], dtype=jnp.float64)

    rcfg = SolverConfig(
        method="gmres", rtol=1e-12, atol=1e-14, nonlinear_rtol=1e-11, nonlinear_atol=1e-12
    )

    def ref_pl_loss(z: jax.Array) -> jax.Array:
        sols = prob_pl.solve_load_steps(
            scales, rcfg, params={**p_pl0, "sigma_y0": z[0], "H_iso": z[1]}
        )
        return jnp.sum(sols.u_flats[-1] ** 2) + 0.5 * jnp.sum(sols.u_flats[0] ** 2)

    val_pl_ref = float(ref_pl_loss(z_pl))
    g_pl_ref = np.asarray(jax.grad(ref_pl_loss)(z_pl))

    bub = MockLearnedBasis.quadratic_bubble(CellType.QUAD, scale=0.85)
    vb = HierarchicalTestBasis.matching(bub)
    sp_bub = FunctionSpace(mesh, 1, trial_basis=bub, test_basis=vb, condense_interior=False)
    heat_phys = HeatDiffusion(1.6, dim=2)
    prob_bub = Problem(
        sp_bub,
        heat_phys,
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, 0.0)],
        body_force=lambda x: jnp.sin(math.pi * x[:, 0]) + 1.0,
    )
    z_bub = jnp.array([1.6, 0.85], dtype=jnp.float64)

    def ref_bub_loss(z: jax.Array) -> jax.Array:
        sols = prob_bub.solve_load_steps(
            scales,
            SolverConfig(method="cg", rtol=1e-12, atol=1e-14),
            params=z[0],
            basis_params={"theta": z[1:2]},
        )
        return jnp.sum(sols.u_flats[-1] ** 2)

    g_bub_ref = np.asarray(jax.grad(ref_bub_loss)(z_bub))

    group = InProcessCommGroup(size=2, cuda_aware=True, timeout=25.0)
    worlds = create_mock_petsc_world(group) if backend == "petsc" else None

    def worker(comm: Communicator) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        w_mod = None if worlds is None else worlds[comm.rank]
        cfg_nl = DistributedSolverConfig(
            backend=backend,  # type: ignore[arg-type]
            method="gmres",
            preconditioner="jacobi",
            petsc_ksp_type="gmres",
            petsc_pc_type="jacobi",
            rtol=1e-11,
            atol=1e-13,
            nonlinear_rtol=1e-10,
            nonlinear_atol=1e-12,
            petsc_module=w_mod,
        )
        cfg_lin = DistributedSolverConfig(
            backend=backend,  # type: ignore[arg-type]
            method="cg",
            preconditioner="jacobi",
            petsc_ksp_type="cg",
            petsc_pc_type="jacobi",
            rtol=1e-11,
            atol=1e-13,
            petsc_module=w_mod,
        )

        dp_pl = DistributedProblem.from_problem(prob_pl, comm=comm)
        traces_pl = {"n": 0}

        @jax.jit
        def jit_pl_steps(sc_v: jax.Array, z: jax.Array):
            traces_pl["n"] += 1
            return dp_pl.solve_load_steps(
                sc_v, cfg_nl, params={**p_pl0, "sigma_y0": z[0], "H_iso": z[1]}
            )

        _ = jit_pl_steps(scales, z_pl)
        _ = jit_pl_steps(
            jnp.array([0.3, 0.8], dtype=jnp.float64),
            jnp.array([42.0, 1800.0], dtype=jnp.float64),
        )
        assert traces_pl["n"] == 1

        def dist_pl_loss(z: jax.Array) -> jax.Array:
            sols = dp_pl.solve_load_steps(
                scales, cfg_nl, params={**p_pl0, "sigma_y0": z[0], "H_iso": z[1]}
            )
            return distributed_dot(sols.u_owneds[-1], sols.u_owneds[-1], comm) + 0.5 * distributed_dot(
                sols.u_owneds[0], sols.u_owneds[0], comm
            )

        val_pl = float(jax.jit(dist_pl_loss)(z_pl))
        g_pl_rev = np.asarray(jax.jit(jax.grad(dist_pl_loss))(z_pl))
        g_pl_fwd = np.asarray(jax.jit(jax.jacfwd(dist_pl_loss))(z_pl))

        dp_bub = DistributedProblem.from_problem(prob_bub, comm=comm)
        traces_bub = {"n": 0}

        @jax.jit
        def jit_bub_steps(sc_v: jax.Array, z: jax.Array):
            traces_bub["n"] += 1
            return dp_bub.solve_load_steps(
                sc_v, cfg_lin, params=z[0], basis_params={"theta": z[1:2]}
            )

        _ = jit_bub_steps(scales, z_bub)
        _ = jit_bub_steps(
            jnp.array([0.2, 0.7], dtype=jnp.float64),
            jnp.array([1.9, 0.75], dtype=jnp.float64),
        )
        assert traces_bub["n"] == 1

        def dist_bub_loss(z: jax.Array) -> jax.Array:
            sols = dp_bub.solve_load_steps(
                scales, cfg_lin, params=z[0], basis_params={"theta": z[1:2]}
            )
            return distributed_dot(sols.u_owneds[-1], sols.u_owneds[-1], comm)

        g_bub_rev = np.asarray(jax.jit(jax.grad(dist_bub_loss))(z_bub))
        g_bub_fwd = np.asarray(jax.jit(jax.jacfwd(dist_bub_loss))(z_bub))

        return val_pl, g_pl_rev, g_pl_fwd, g_bub_rev, g_bub_fwd

    runner = group.run_mpi_spmd if backend == "petsc" else group.run_spmd
    for val_pl, g_pl_rev, g_pl_fwd, g_bub_rev, g_bub_fwd in runner(worker):
        np.testing.assert_allclose(val_pl, val_pl_ref, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(g_pl_rev, g_pl_ref, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(g_pl_fwd, g_pl_ref, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(g_bub_rev, g_bub_ref, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(g_bub_fwd, g_bub_ref, rtol=1e-5, atol=1e-8)


# ===========================================================================
# Part B: Reproducible Challenger Bug Regressions
# ===========================================================================


def test_bug_mixed_mesh_default_and_mapping_basis_quad_params_solve_and_ad() -> None:
    """Bug 1: Mixed TRI+QUAD learned TrialBasis / LearnedQuadrature default & Mapping params must not fail PyTree key sorting."""
    m_mix = rectangle_mixed_tri_quad(4, 2, degree=1, split_x=2)
    tb_map = {
        CellType.QUAD: MockLearnedBasis(CellType.QUAD, 1, n_nodal_enrichments=1, scale=0.5),
        CellType.TRIANGLE: MockLearnedBasis(CellType.TRIANGLE, 1, n_nodal_enrichments=1, scale=0.4),
    }
    lq_map = {
        CellType.QUAD: MockLearnedQuadrature(cell_type=CellType.QUAD, degree=3),
        CellType.TRIANGLE: MockLearnedQuadrature(cell_type=CellType.TRIANGLE, degree=3),
    }
    sp_ref = FunctionSpace(m_mix, 1, quadrature=lq_map, trial_basis=tb_map)
    prob_ref = Problem(
        sp_ref,
        HeatDiffusion(1.5, dim=2),
        dirichlet_bcs=[DirichletBC.on_boundary(m_mix, 0.0)],
        body_force=1.0,
    )
    sol_ref = prob_ref.solve(SolverConfig(method="gmres", rtol=1e-12, atol=1e-14))

    ds_b_ref = prob_ref.differentiable_solve(
        SolverConfig(method="gmres", rtol=1e-12, atol=1e-14), wrt="basis"
    )
    v0 = jnp.array([0.5, 0.4], dtype=jnp.float64)
    g_b_ref = np.asarray(
        jax.grad(lambda v: jnp.sum(ds_b_ref(({"theta": v[0:1]}, {"theta": v[1:2]})) ** 2))(v0)
    )

    c_list = [m_mix.vertices[blk.cells].mean(axis=1) for blk in m_mix.cell_blocks]
    cx = np.vstack(c_list)[:, 0]
    co = np.where(cx < 0.25, 0, np.where(cx < 0.75, 1, 2)).astype(np.int32)
    subs = subdomains_from_cell_partition(m_mix, co, n_parts=3)

    group = InProcessCommGroup(size=3, cuda_aware=True, timeout=12.0)

    def worker(comm: Communicator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dp = DistributedProblem.from_subdomain(
            subs[comm.rank],
            HeatDiffusion(1.5, dim=2),
            comm=comm,
            n_components=1,
            dirichlet_bcs=[DirichletBC.on_boundary(m_mix, 0.0)],
            body_force=1.0,
            bcs_are_global=True,
            space_kwargs={"quadrature": lq_map, "trial_basis": tb_map},
        )
        cfg = DistributedSolverConfig(method="gmres", preconditioner="jacobi", rtol=1e-11, atol=1e-13)
        # Default basis_params / quad_params solve on mixed mesh
        dsol = dp.solve(cfg)
        # CellType-keyed Mapping basis_params AD on mixed mesh with 1-shape ranks
        ds_b = dp.differentiable_solve(cfg, wrt="basis", gather=True)

        def loss_b(v: jax.Array) -> jax.Array:
            bp = {CellType.QUAD: {"theta": v[0:1]}, CellType.TRIANGLE: {"theta": v[1:2]}}
            return jnp.sum(ds_b(bp) ** 2)

        return (
            np.asarray(dsol.gather_u_flat()),
            np.asarray(jax.grad(loss_b)(v0)),
            np.asarray(jax.jacfwd(loss_b)(v0)),
        )

    for u_got, g_rev, g_fwd in group.run_spmd(worker):
        np.testing.assert_allclose(u_got, np.asarray(sol_ref.u_flat), rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(g_rev, g_b_ref, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(g_fwd, g_b_ref, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("backend", ["jax", "petsc"])
def test_bug_stateful_load_steps_grad_zero_element_cohesive_and_region_ranks(
    backend: str,
) -> None:
    """Bug 2: Reverse-mode AD (jax.grad) through solve_load_steps must stay in lockstep when a rank owns 0 stateful elements."""
    # (a) Irreversible CohesiveInterface where Rank 1 owns 0 interface elements
    m_cb = rectangle_quad(2, 2).with_regions(
        {"bot": lambda c: c[:, 1] < 0.5, "top": lambda c: c[:, 1] >= 0.5}
    )
    m_c, ic = insert_cohesive_interface(m_cb, "bot", "top")
    iface = CohesiveInterface(
        m_c, ic, ExponentialCohesiveLaw(sigma_c=24.0, delta_c=0.005, dim=2, irreversible=True)
    )
    top_r = m_c.locate_vertices(lambda x: (x[:, 0] >= 1.0 - 1e-12) & (x[:, 1] >= 1.0 - 1e-12))
    prob_coh = Problem(
        FunctionSpace(m_c, 2),
        LinearElasticity(E=3.0e4, nu=0.25, dim=2, formulation="plane_strain"),
        dirichlet_bcs=[DirichletBC.from_predicate(m_c, lambda x: x[:, 0] <= 1e-12, value=0.0)],
        neumann_bcs=[NeumannBC.nodal(nodes=top_r, value=18.0, component=1)],
        contributions=[iface],
    )
    cp0 = iface.default_params()
    scales_coh = jnp.array([0.4, 1.0], dtype=jnp.float64)
    z_coh = jnp.array([24.0, 0.005], dtype=jnp.float64)
    rcfg = SolverConfig(
        method="gmres", rtol=1e-12, atol=1e-14, nonlinear_rtol=1e-11, nonlinear_atol=1e-12
    )
    g_coh_ref = np.asarray(
        jax.grad(
            lambda z: jnp.sum(
                prob_coh.solve_load_steps(
                    scales_coh, rcfg, contrib_params=[{**cp0, "sigma_c": z[0], "delta_c": z[1]}]
                ).u_flats[-1]
                ** 2
            )
        )(z_coh)
    )

    group_coh = InProcessCommGroup(size=2, cuda_aware=True, timeout=10.0)
    worlds_coh = create_mock_petsc_world(group_coh) if backend == "petsc" else None

    def worker_coh(comm: Communicator) -> tuple[np.ndarray, np.ndarray]:
        cfg_nl = DistributedSolverConfig(
            backend=backend,  # type: ignore[arg-type]
            method="gmres",
            preconditioner="jacobi",
            petsc_ksp_type="gmres",
            petsc_pc_type="jacobi",
            rtol=1e-11,
            atol=1e-13,
            nonlinear_rtol=1e-10,
            nonlinear_atol=1e-12,
            petsc_module=None if worlds_coh is None else worlds_coh[comm.rank],
        )
        dp_coh = DistributedProblem.from_problem(prob_coh, comm=comm)

        def dist_coh_loss(z: jax.Array) -> jax.Array:
            sols = dp_coh.solve_load_steps(
                scales_coh, cfg_nl, contrib_params=[{**cp0, "sigma_c": z[0], "delta_c": z[1]}]
            )
            return distributed_dot(sols.u_owneds[-1], sols.u_owneds[-1], comm)

        return (
            np.asarray(jax.jit(jax.grad(dist_coh_loss))(z_coh)),
            np.asarray(jax.jit(jax.jacfwd(dist_coh_loss))(z_coh)),
        )

    runner_coh = group_coh.run_mpi_spmd if backend == "petsc" else group_coh.run_spmd
    for g_rev, g_fwd in runner_coh(worker_coh):
        np.testing.assert_allclose(g_rev, g_coh_ref, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(g_fwd, g_coh_ref, rtol=1e-5, atol=1e-8)

    # (b) Stateful RegionPhysics where Rank 0 owns 0 stateful 'matrix' cells
    if backend == "jax":
        base = rectangle_quad(6, 2).with_regions(
            {"fiber": lambda c: c[:, 0] < 0.5, "matrix": lambda c: c[:, 0] >= 0.5}
        )
        reg_phys = RegionPhysics(
            base,
            {
                "fiber": LinearElasticity(E=70e3, nu=0.22, dim=2, formulation="plane_strain"),
                "matrix": ChennieMatrixDamage(event_resolved=True, dim=2, formulation="plane_strain"),
            },
        )
        bcs_reg = [
            DirichletBC.from_predicate(base, lambda x: x[:, 0] <= 1e-12, value=0.0),
            DirichletBC.from_predicate(base, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.05, 0.0]),
        ]
        prob_reg = Problem(FunctionSpace(base, 2), reg_phys, dirichlet_bcs=bcs_reg)
        p_reg0 = reg_phys.default_params()
        e_f0 = jnp.asarray(70e3, dtype=jnp.float64)
        g_reg_ref = float(
            jax.grad(
                lambda ef: jnp.sum(
                    prob_reg.solve_load_steps(
                        scales_coh, rcfg, params={**p_reg0, "fiber": {**p_reg0["fiber"], "E": ef}}
                    ).u_flats[-1]
                    ** 2
                )
            )(e_f0)
        )
        cx = base.vertices[base.cells].mean(axis=1)[:, 0]
        co = np.where(cx < 1.0 / 3.0, 0, np.where(cx < 2.0 / 3.0, 1, 2)).astype(np.int32)
        subs_reg = subdomains_from_cell_partition(base, co, n_parts=3)
        group_reg = InProcessCommGroup(size=3, cuda_aware=True, timeout=10.0)

        def worker_reg(comm: Communicator) -> float:
            dp = DistributedProblem.from_subdomain(
                subs_reg[comm.rank],
                reg_phys,
                comm=comm,
                n_components=2,
                dirichlet_bcs=bcs_reg,
                bcs_are_global=True,
            )
            cfg = DistributedSolverConfig(
                method="gmres",
                preconditioner="jacobi",
                rtol=1e-11,
                atol=1e-13,
                nonlinear_rtol=1e-10,
                nonlinear_atol=1e-11,
            )

            def loss(ef: jax.Array) -> jax.Array:
                sols = dp.solve_load_steps(
                    scales_coh, cfg, params={**p_reg0, "fiber": {**p_reg0["fiber"], "E": ef}}
                )
                return distributed_dot(sols.u_owneds[-1], sols.u_owneds[-1], comm)

            return float(jax.jit(jax.grad(loss))(e_f0))

        for g_got in group_reg.run_spmd(worker_reg):
            np.testing.assert_allclose(g_got, g_reg_ref, rtol=1e-5, atol=1e-8)


def test_bug_subset_param_ad_with_python_float_non_differentiated_region_params() -> None:
    """Bug 3: AD wrt one region's parameter when another region has Python float params must stay in lockstep."""
    base = rectangle_quad(6, 2).with_regions(
        {"fiber": lambda c: c[:, 0] < 0.5, "matrix": lambda c: c[:, 0] >= 0.5}
    )
    reg_phys = RegionPhysics(
        base,
        {
            "fiber": LinearElasticity(E=70e3, nu=0.22, dim=2),
            "matrix": LinearElasticity(E=10e3, nu=0.30, dim=2),
        },
    )
    bcs = [
        DirichletBC.from_predicate(base, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC.from_predicate(base, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.02, 0.0]),
    ]
    prob_ref = Problem(FunctionSpace(base, 2), reg_phys, dirichlet_bcs=bcs)
    e_mat0 = jnp.asarray(10000.0, dtype=jnp.float64)
    g_ref = float(
        jax.grad(
            lambda em: jnp.sum(
                prob_ref.solve(
                    SolverConfig(method="cg", rtol=1e-12, atol=1e-14),
                    params={"fiber": {"E": 70000.0, "nu": 0.22}, "matrix": {"E": em, "nu": 0.30}},
                ).u_flat
                ** 2
            )
        )(e_mat0)
    )

    cx = base.vertices[base.cells].mean(axis=1)[:, 0]
    co = np.where(cx < 1.0 / 3.0, 0, np.where(cx < 2.0 / 3.0, 1, 2)).astype(np.int32)
    subs = subdomains_from_cell_partition(base, co, n_parts=3)
    group = InProcessCommGroup(size=3, cuda_aware=True, timeout=8.0)

    def worker(comm: Communicator) -> tuple[float, float]:
        dp = DistributedProblem.from_subdomain(
            subs[comm.rank],
            reg_phys,
            comm=comm,
            n_components=2,
            dirichlet_bcs=bcs,
            bcs_are_global=True,
        )
        cfg = DistributedSolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13)

        def loss(em: jax.Array) -> jax.Array:
            sol = dp.solve(
                cfg,
                params={"fiber": {"E": 70000.0, "nu": 0.22}, "matrix": {"E": em, "nu": 0.30}},
            )
            return distributed_dot(sol.u_owned, sol.u_owned, comm)

        return float(jax.grad(loss)(e_mat0)), float(jax.jacfwd(loss)(e_mat0))

    for g_rev, g_fwd in group.run_spmd(worker):
        np.testing.assert_allclose(g_rev, g_ref, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(g_fwd, g_ref, rtol=1e-5, atol=1e-8)


def test_bug_unjitted_jacfwd_nonlinear_distributed_solve() -> None:
    """Bug 4: Calling jax.jacfwd directly (without outer jax.jit) on distributed nonlinear solve must not raise ConcretizationTypeError."""
    mesh = rectangle_quad(3, 2, degree=1)
    sp = FunctionSpace(mesh, 2)
    bcs = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.06, 0.02]),
    ]
    prob_nh = Problem(sp, Hyperelasticity(E=90.0, nu=0.30, dim=2, model="neo_hookean"), dirichlet_bcs=bcs)
    enu = jnp.array([90.0, 0.30], dtype=jnp.float64)
    d_ref = prob_nh.differentiable_solve(
        SolverConfig(method="gmres", rtol=1e-12, atol=1e-14, nonlinear_rtol=1e-11, nonlinear_atol=1e-12)
    )
    g_ref = np.asarray(jax.jacfwd(lambda z: jnp.sum(d_ref({"E": z[0], "nu": z[1]}) ** 2))(enu))

    group = InProcessCommGroup(size=2, cuda_aware=True, timeout=10.0)

    def worker(comm: Communicator) -> np.ndarray:
        dp = DistributedProblem.from_problem(prob_nh, comm=comm)
        cfg = DistributedSolverConfig(
            method="gmres",
            preconditioner="jacobi",
            rtol=1e-11,
            atol=1e-13,
            nonlinear_rtol=1e-10,
            nonlinear_atol=1e-12,
        )
        ds = dp.differentiable_solve(cfg, gather=False)
        return np.asarray(
            jax.jacfwd(lambda z: distributed_dot(ds({"E": z[0], "nu": z[1]}), ds({"E": z[0], "nu": z[1]}), comm))(enu)
        )

    for g_got in group.run_spmd(worker):
        np.testing.assert_allclose(g_got, g_ref, rtol=1e-5, atol=1e-8)


def test_bug_predecomposed_nonowner_halo_dirichlet_dynamic_override() -> None:
    """Bug 5: Dynamic dirichlet_values must propagate non-owner halo DirichletBC values when can_eval_purely_local is False."""
    mesh = rectangle_quad(2, 2, degree=1)
    cx = mesh.vertices[mesh.cells].mean(axis=1)[:, 0]
    subs = subdomains_from_cell_partition(mesh, np.where(cx < 0.5, 0, 1).astype(np.int32), n_parts=2)
    iface_gverts = mesh.locate_vertices(lambda x: np.isclose(x[:, 0], 0.5))
    bcs_ref = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC(nodes=iface_gverts, value=1.5),
    ]
    phys = HeatDiffusion(1.0, dim=2)
    prob_ref = Problem(FunctionSpace(mesh, 1), phys, dirichlet_bcs=bcs_ref, body_force=2.0)
    sol_ref_dyn = prob_ref.solve(
        SolverConfig(method="cg", rtol=1e-12, atol=1e-14), dirichlet_values=(0.0, 3.25)
    )

    group = InProcessCommGroup(size=2, cuda_aware=True, timeout=10.0)

    def worker(comm: Communicator) -> np.ndarray:
        sub = subs[comm.rank]
        x0_loc = exterior_boundary_vertices(sub, comm, lambda x: x[:, 0] <= 1e-12)
        iface_loc = (
            np.flatnonzero(np.isclose(sub.mesh.vertices[:, 0], 0.5)).astype(np.int32)
            if comm.rank == 0
            else np.empty((0,), dtype=np.int32)
        )
        loc_bcs = [DirichletBC(nodes=x0_loc, value=0.0), DirichletBC(nodes=iface_loc, value=1.5)]
        dp = DistributedProblem.from_subdomain(
            sub, phys, comm=comm, n_components=1, dirichlet_bcs=loc_bcs, body_force=2.0, bcs_are_global=False
        )
        cfg = DistributedSolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13)
        s_dyn = dp.solve(cfg, dirichlet_values=(jnp.asarray(0.0), jnp.asarray(3.25)))
        return np.asarray(s_dyn.gather_u_flat())

    for u_dyn in group.run_spmd(worker):
        np.testing.assert_allclose(u_dyn, np.asarray(sol_ref_dyn.u_flat), rtol=1e-9, atol=1e-11)


def test_bug_to_global_solution_mixed_mesh_1shape_rank_stateful_region_physics() -> None:
    """Bug 6: to_global_solution(global_problem=None) must reconstruct RegionPhysics state when 1-shape ranks exist on a mixed mesh."""
    m_mix = rectangle_mixed_tri_quad(4, 2, degree=1, split_x=2).with_regions(
        {"left": lambda c: c[:, 0] < 0.5, "right": lambda c: c[:, 0] >= 0.5}
    )
    reg_phys = RegionPhysics(
        m_mix,
        {
            "left": LinearElasticity(E=70e3, nu=0.22, dim=2, formulation="plane_strain"),
            "right": ChennieMatrixDamage(event_resolved=True, dim=2, formulation="plane_strain"),
        },
    )
    bcs = [
        DirichletBC.from_predicate(m_mix, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC.from_predicate(m_mix, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.04, 0.0]),
    ]
    prob_ref = Problem(FunctionSpace(m_mix, 2), reg_phys, dirichlet_bcs=bcs)
    sols_ref = prob_ref.solve_load_steps(
        [0.5, 1.0],
        SolverConfig(method="gmres", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11),
    )
    dmg_ref = np.asarray(sols_ref[-1].compute_derived("damage", region="right").nodal_values())

    c_list = [m_mix.vertices[blk.cells].mean(axis=1) for blk in m_mix.cell_blocks]
    cx = np.vstack(c_list)[:, 0]
    co = np.where(cx < 0.25, 0, np.where(cx < 0.75, 1, 2)).astype(np.int32)
    subs = subdomains_from_cell_partition(m_mix, co, n_parts=3)

    group = InProcessCommGroup(size=3, cuda_aware=True, timeout=15.0)

    def worker(comm: Communicator) -> tuple[np.ndarray, np.ndarray]:
        dp = DistributedProblem.from_subdomain(
            subs[comm.rank], reg_phys, comm=comm, n_components=2, dirichlet_bcs=bcs, bcs_are_global=True
        )
        dsols = dp.solve_load_steps(
            [0.5, 1.0],
            DistributedSolverConfig(
                method="gmres", preconditioner="jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
            ),
        )
        gsol = dsols[-1].to_global_solution(global_problem=None)
        dmg_g = np.asarray(gsol.compute_derived("damage", region="right").nodal_values())
        return np.asarray(gsol.u_flat), dmg_g

    for ug, dg in group.run_spmd(worker):
        np.testing.assert_allclose(ug, np.asarray(sols_ref[-1].u_flat), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(dg, dmg_ref, rtol=1e-6, atol=1e-8, equal_nan=True)


def test_bug_zero_cell_rank_with_volumetric_body_force() -> None:
    """Bug 7: Ranks owning 0 cells (n_parts > mesh.n_cells) must not raise ZeroDivisionError when body_force is non-None."""
    mesh = unit_interval(2, degree=1)
    phys = HeatDiffusion(1.4, dim=1)
    bcs = [
        DirichletBC(nodes=np.array([0], dtype=np.int32), value=0.0),
        DirichletBC(nodes=np.array([2], dtype=np.int32), value=1.0),
    ]
    prob_ref = Problem(FunctionSpace(mesh, 1), phys, dirichlet_bcs=bcs, body_force=2.0)
    sol_ref = prob_ref.solve(SolverConfig(method="cg", rtol=1e-12, atol=1e-14))
    flux_ref = float(sol_ref.compute_derived("heat_flux").l2_norm())

    group = InProcessCommGroup(size=3, cuda_aware=True, timeout=10.0)

    def worker(comm: Communicator) -> tuple[np.ndarray, float]:
        dp = DistributedProblem.from_problem(prob_ref, comm=comm)
        sol = dp.solve(DistributedSolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13))
        return np.asarray(sol.gather_u_flat()), float(sol.compute_derived("heat_flux").l2_norm())

    for ug, fl2 in group.run_spmd(worker):
        np.testing.assert_allclose(ug, np.asarray(sol_ref.u_flat), rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(fl2, flux_ref, rtol=1e-9, atol=1e-11)
