"""Black-box acceptance tests for femx distributed @jax.jit retention (traces == 1 across dynamic
inputs), forward/reverse AD (grad & jacfwd with gather=False and gather=True, verifying exact 1x
gradients), JAX vs PETSc backend parity, and distributed post-processing & VTU exports.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
from femx import (
    CellType,
    CohesiveInterface,
    DirichletBC,
    ExponentialCohesiveLaw,
    FunctionSpace,
    HeatDiffusion,
    HierarchicalTestBasis,
    Hyperelasticity,
    LinearElasticity,
    MockLearnedBasis,
    MockLearnedQuadrature,
    NeumannBC,
    OrthotropicPlasticity,
    Problem,
    SolverConfig,
    insert_cohesive_interface,
    read_mesh,
    rectangle_mixed_tri_quad,
    rectangle_quad,
)
from femx.distributed import (
    DistributedFieldOutput,
    DistributedProblem,
    DistributedSolution,
    DistributedSolverConfig,
    SubdomainMesh,
    decompose_mesh,
    exterior_boundary_facet_blocks,
    exterior_boundary_vertices,
    negotiate_subdomain_mesh,
)
from jetsci.distributed import (
    Communicator,
    InProcessCommGroup,
    create_mock_petsc_world,
    distributed_dot,
)


# ===========================================================================
# 1. JAX vs PETSc Distributed Backend Parity (Linear, Nonlinear, & Load Steps)
# ===========================================================================


@pytest.mark.parametrize("n_ranks", [2, 3, 4])
def test_petsc_and_jax_backends_match_single_process_linear_nonlinear_and_stateful(
    n_ranks: int,
) -> None:
    """Verify backend='petsc' (via MockPETScModule) matches backend='jax' and single-process femx."""
    mesh = rectangle_mixed_tri_quad(4, 2, degree=1)
    sp_vec = FunctionSpace(mesh, n_components=2)
    bcs = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.08, -0.03]),
    ]

    # (a) LinearElasticity
    prob_lin = Problem(sp_vec, LinearElasticity(E=120.0, nu=0.29, dim=2), dirichlet_bcs=bcs)
    sol_lin_ref = prob_lin.solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14))

    # (b) Nonlinear Hyperelasticity
    prob_nh = Problem(sp_vec, Hyperelasticity(E=90.0, nu=0.31, dim=2, model="neo_hookean"), dirichlet_bcs=bcs)
    sol_nh_ref = prob_nh.solve(
        SolverConfig(method="gmres", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12)
    )

    # (c) Stateful OrthotropicPlasticity across load steps
    ortho = OrthotropicPlasticity(
        E_x=100e3, E_y=12e3, E_z=12e3, nu_xy=0.3, nu_yz=0.35, nu_xz=0.3,
        G_xy=4.5e3, G_yz=3.5e3, G_xz=4.5e3, sigma_y0=35.0, H_iso=2.0e3, angle_deg=15.0, dim=2
    )
    bcs_pl = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.012, 0.006]),
    ]
    prob_pl = Problem(sp_vec, ortho, dirichlet_bcs=bcs_pl)
    sols_pl_ref = prob_pl.solve_load_steps(
        [0.5, 1.0],
        SolverConfig(method="gmres", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11),
    )

    dd = decompose_mesh(mesh, n_ranks, method="graph")
    group = InProcessCommGroup(size=n_ranks, cuda_aware=True, timeout=30.0)
    worlds = create_mock_petsc_world(group)

    def worker(comm: Communicator) -> dict[str, Any]:
        r = comm.rank
        w_mod = worlds[r]

        dp_lin = DistributedProblem.from_problem(prob_lin, comm=comm, decomposition=dd)
        s_lin_petsc = dp_lin.solve(
            DistributedSolverConfig(
                backend="petsc",
                petsc_ksp_type="cg",
                petsc_pc_type="bjacobi",
                rtol=1e-11,
                atol=1e-13,
                petsc_module=w_mod,
            )
        )

        dp_nh = DistributedProblem.from_problem(prob_nh, comm=comm, decomposition=dd)
        s_nh_petsc = dp_nh.solve(
            DistributedSolverConfig(
                backend="petsc",
                petsc_ksp_type="gmres",
                petsc_pc_type="jacobi",
                rtol=1e-11,
                atol=1e-13,
                nonlinear_rtol=1e-10,
                nonlinear_atol=1e-11,
                petsc_module=w_mod,
            )
        )

        dp_pl = DistributedProblem.from_problem(prob_pl, comm=comm, decomposition=dd)
        s_pl_petsc = dp_pl.solve_load_steps(
            [0.5, 1.0],
            DistributedSolverConfig(
                backend="petsc",
                petsc_ksp_type="gmres",
                petsc_pc_type="jacobi",
                rtol=1e-11,
                atol=1e-13,
                nonlinear_rtol=1e-10,
                nonlinear_atol=1e-11,
                petsc_module=w_mod,
            ),
        )
        return {
            "lin": np.asarray(s_lin_petsc.gather_u_flat()),
            "nh": np.asarray(s_nh_petsc.gather_u_flat()),
            "pl": [np.asarray(st_s.gather_u_flat()) for st_s in s_pl_petsc],
        }

    outs = group.run_mpi_spmd(worker)
    assert "petsc4py" not in sys.modules
    for out in outs:
        np.testing.assert_allclose(out["lin"], np.asarray(sol_lin_ref.u_flat), rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(out["nh"], np.asarray(sol_nh_ref.u_flat), rtol=1e-7, atol=1e-9)
        for u_got, s_ref in zip(out["pl"], sols_pl_ref):
            np.testing.assert_allclose(u_got, np.asarray(s_ref.u_flat), rtol=1e-7, atol=1e-9)


# ===========================================================================
# 2. Top-Level @jax.jit Retention (traces == 1) Across Dynamic Inputs & Backends
# ===========================================================================


@pytest.mark.parametrize("backend", ["jax", "petsc"])
def test_top_level_jit_solve_and_load_steps_single_trace_across_dynamic_inputs(
    backend: str,
) -> None:
    """Verify @jax.jit(dp.solve) & @jax.jit(dp.solve_load_steps) compile ONCE (traces==1) with dynamic inputs."""
    n_ranks = 3
    mesh = rectangle_quad(4, 2, degree=1)
    phys_lin = LinearElasticity(E=100.0, nu=0.30, dim=2)
    phys_nl = Hyperelasticity(E=80.0, nu=0.30, dim=2, model="neo_hookean")

    # Reference single-process solves on the final dynamic parameter set to verify numerical accuracy
    sp_ref = FunctionSpace(mesh, n_components=2)
    bcs_ref = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.04, 0.0]),
    ]
    nbc_ref = [NeumannBC.on_boundary(mesh, lambda m: m[:, 1] >= 1.0 - 1e-12, value=[0.0, -0.5])]

    prob_lin_ref = Problem(sp_ref, phys_lin, dirichlet_bcs=bcs_ref, neumann_bcs=nbc_ref)
    prob_nl_ref = Problem(sp_ref, phys_nl, dirichlet_bcs=bcs_ref, neumann_bcs=nbc_ref)

    v_scale_last = 1.08
    p_lin_last = {"E": jnp.asarray(135.0), "nu": jnp.asarray(0.26)}
    p_nl_last = {"E": jnp.asarray(110.0), "nu": jnp.asarray(0.28)}
    d_val_last = (jnp.asarray([0.0, 0.0]), jnp.asarray([0.06, -0.01]))
    n_val_last = (jnp.asarray([0.1, -0.7]),)
    scales_last = jnp.array([0.4, 0.9], dtype=jnp.float64)

    sol_lin_expected = prob_lin_ref.solve(
        SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14),
        params=p_lin_last,
        load_scale=1.25,
        vertices=jnp.asarray(mesh.vertices, dtype=jnp.float64) * v_scale_last,
        dirichlet_values=d_val_last,
        neumann_values=n_val_last,
    )
    sols_nl_expected = prob_nl_ref.solve_load_steps(
        scales_last,
        SolverConfig(method="gmres", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12),
        params=p_nl_last,
        vertices=jnp.asarray(mesh.vertices, dtype=jnp.float64) * v_scale_last,
        dirichlet_values=d_val_last,
        neumann_values=n_val_last,
    )

    dd = decompose_mesh(mesh, n_ranks, method="graph")
    group = InProcessCommGroup(size=n_ranks, cuda_aware=True, timeout=35.0)
    worlds = create_mock_petsc_world(group) if backend == "petsc" else None

    def worker(comm: Communicator) -> dict[str, Any]:
        r = comm.rank
        sub = negotiate_subdomain_mesh(dd.subdomain(r), comm)
        loc_x0 = exterior_boundary_vertices(sub, comm, lambda x: x[:, 0] <= 1e-12)
        loc_x1 = exterior_boundary_vertices(sub, comm, lambda x: x[:, 0] >= 1.0 - 1e-12)
        loc_y1_fb = exterior_boundary_facet_blocks(sub, comm, lambda m: m[:, 1] >= 1.0 - 1e-12)

        loc_bcs = [
            DirichletBC(nodes=loc_x0, value=0.0),
            DirichletBC(nodes=loc_x1, value=[0.04, 0.0]),
        ]
        loc_nbcs = [NeumannBC(kind="boundary", value=[0.0, -0.5], facet_blocks=loc_y1_fb)]

        dp_lin = DistributedProblem.from_subdomain(
            sub, phys_lin, comm=comm, n_components=2, dirichlet_bcs=loc_bcs, neumann_bcs=loc_nbcs, bcs_are_global=False
        )
        dp_nl = DistributedProblem.from_subdomain(
            sub, phys_nl, comm=comm, n_components=2, dirichlet_bcs=loc_bcs, neumann_bcs=loc_nbcs, bcs_are_global=False
        )

        w_mod = None if worlds is None else worlds[r]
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
        cfg_nl = DistributedSolverConfig(
            backend=backend,  # type: ignore[arg-type]
            method="gmres",
            preconditioner="jacobi",
            petsc_ksp_type="gmres",
            petsc_pc_type="jacobi",
            rtol=1e-11,
            atol=1e-13,
            nonlinear_rtol=1e-10,
            nonlinear_atol=1e-11,
            petsc_module=w_mod,
        )

        base_loc_verts = jnp.asarray(sub.mesh.vertices, dtype=jnp.float64)
        traces = {"lin_solve": 0, "nl_steps": 0}

        @jax.jit
        def jit_lin_solve(p, lscale, v_sc, d_ov, n_ov):
            traces["lin_solve"] += 1
            return dp_lin.solve(
                cfg_lin,
                params=p,
                load_scale=lscale,
                vertices=base_loc_verts * v_sc,
                dirichlet_values=d_ov,
                neumann_values=n_ov,
            )

        @jax.jit
        def jit_nl_steps(sc_vec, p, v_sc, d_ov, n_ov):
            traces["nl_steps"] += 1
            return dp_nl.solve_load_steps(
                sc_vec,
                cfg_nl,
                params=p,
                vertices=base_loc_verts * v_sc,
                dirichlet_values=d_ov,
                neumann_values=n_ov,
            )

        # Serialize initial compile across in-process threads if needed, then execute 3 distinct calls
        trial_inputs = [
            (
                {"E": jnp.asarray(100.0), "nu": jnp.asarray(0.30)},
                {"E": jnp.asarray(80.0), "nu": jnp.asarray(0.30)},
                jnp.asarray(1.0),
                jnp.asarray(1.0),
                (jnp.asarray([0.0, 0.0]), jnp.asarray([0.04, 0.0])),
                (jnp.asarray([0.0, -0.5]),),
                jnp.array([0.5, 1.0], dtype=jnp.float64),
            ),
            (
                {"E": jnp.asarray(115.0), "nu": jnp.asarray(0.28)},
                {"E": jnp.asarray(95.0), "nu": jnp.asarray(0.32)},
                jnp.asarray(0.85),
                jnp.asarray(1.04),
                (jnp.asarray([0.0, 0.0]), jnp.asarray([0.05, 0.01])),
                (jnp.asarray([0.05, -0.6]),),
                jnp.array([0.3, 0.75], dtype=jnp.float64),
            ),
            (
                p_lin_last,
                p_nl_last,
                jnp.asarray(1.25),
                jnp.asarray(v_scale_last),
                d_val_last,
                n_val_last,
                scales_last,
            ),
        ]

        sol_lin_out = None
        sols_nl_out = None
        for p_l, p_n, ls_v, vs_v, dv, nv, scs in trial_inputs:
            sol_lin_out = jit_lin_solve(p_l, ls_v, vs_v, dv, nv)
            sols_nl_out = jit_nl_steps(scs, p_n, vs_v, dv, nv)

        assert sol_lin_out is not None and sols_nl_out is not None
        return {
            "traces": dict(traces),
            "u_lin": np.asarray(sol_lin_out.gather_u_flat()),
            "u_nl_last": np.asarray(sols_nl_out[-1].gather_u_flat()),
        }

    runner = group.run_mpi_spmd if backend == "petsc" else group.run_spmd
    for r, out in enumerate(runner(worker)):
        assert out["traces"] == {"lin_solve": 1, "nl_steps": 1}, (
            f"Rank {r} ({backend}) recompiled under @jax.jit: {out['traces']}"
        )
        np.testing.assert_allclose(out["u_lin"], np.asarray(sol_lin_expected.u_flat), rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(out["u_nl_last"], np.asarray(sols_nl_expected[-1].u_flat), rtol=1e-7, atol=1e-9)


# ===========================================================================
# 3. Exact Forward & Reverse AD Across Backends, Physics, Basis, Quad, & Cohesive
# ===========================================================================


@pytest.mark.parametrize("backend", ["jax", "petsc"])
def test_distributed_differentiable_solve_and_step_match_single_process_gradients(
    backend: str,
) -> None:
    """Verify jax.jit(jax.grad) & jax.jit(jax.jacfwd) match single-process femx (exact 1x, no factor-of-P!)."""
    n_ranks = 3
    mesh = rectangle_quad(3, 2, degree=1)
    sp = FunctionSpace(mesh, n_components=2)
    bcs = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.08, 0.04]),
    ]

    prob_lin = Problem(sp, LinearElasticity(E=110.0, nu=0.28, dim=2), dirichlet_bcs=bcs)
    prob_nh = Problem(sp, Hyperelasticity(E=90.0, nu=0.30, dim=2, model="neo_hookean"), dirichlet_bcs=bcs)

    enu_lin = jnp.array([110.0, 0.28], dtype=jnp.float64)
    enu_nh = jnp.array([90.0, 0.30], dtype=jnp.float64)

    d_lin_ref = prob_lin.differentiable_solve(SolverConfig(method="cg", rtol=1e-12, atol=1e-14))
    d_nh_ref = prob_nh.differentiable_solve(
        SolverConfig(method="gmres", rtol=1e-12, atol=1e-14, nonlinear_rtol=1e-11, nonlinear_atol=1e-12)
    )
    g_lin_ref = np.asarray(jax.grad(lambda z: jnp.sum(d_lin_ref({"E": z[0], "nu": z[1]}) ** 2))(enu_lin))
    g_nh_ref = np.asarray(jax.grad(lambda z: jnp.sum(d_nh_ref({"E": z[0], "nu": z[1]}) ** 2))(enu_nh))

    dd = decompose_mesh(mesh, n_ranks, method="graph")
    group = InProcessCommGroup(size=n_ranks, cuda_aware=True, timeout=35.0)
    worlds = create_mock_petsc_world(group) if backend == "petsc" else None

    def worker(comm: Communicator) -> dict[str, np.ndarray]:
        r = comm.rank
        w_mod = None if worlds is None else worlds[r]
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
        cfg_nh = DistributedSolverConfig(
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

        dp_lin = DistributedProblem.from_problem(prob_lin, comm=comm, decomposition=dd)
        dp_nh = DistributedProblem.from_problem(prob_nh, comm=comm, decomposition=dd)

        # Test gather=False (u_owned + distributed_dot) AND gather=True (u_global + jnp.sum)
        dsolve_lin_owned = dp_lin.differentiable_solve(cfg_lin, gather=False)
        dsolve_lin_gath = dp_lin.differentiable_solve(cfg_lin, gather=True)
        dsolve_nh_owned = dp_nh.differentiable_solve(cfg_nh, gather=False)

        @jax.jit
        def obj_lin_owned(z: jax.Array) -> jax.Array:
            uo = dsolve_lin_owned({"E": z[0], "nu": z[1]})
            return distributed_dot(uo, uo, comm)

        @jax.jit
        def obj_lin_gath(z: jax.Array) -> jax.Array:
            ug = dsolve_lin_gath({"E": z[0], "nu": z[1]})
            return jnp.sum(ug ** 2)

        @jax.jit
        def obj_nh_owned(z: jax.Array) -> jax.Array:
            uo = dsolve_nh_owned({"E": z[0], "nu": z[1]})
            return distributed_dot(uo, uo, comm)

        return {
            "g_lin_owned_rev": np.asarray(jax.jit(jax.grad(obj_lin_owned))(enu_lin)),
            "g_lin_owned_fwd": np.asarray(jax.jit(jax.jacfwd(obj_lin_owned))(enu_lin)),
            "g_lin_gath_rev": np.asarray(jax.jit(jax.grad(obj_lin_gath))(enu_lin)),
            "g_nh_rev": np.asarray(jax.jit(jax.grad(obj_nh_owned))(enu_nh)),
            "g_nh_fwd": np.asarray(jax.jit(jax.jacfwd(obj_nh_owned))(enu_nh)),
        }

    runner = group.run_mpi_spmd if backend == "petsc" else group.run_spmd
    for out in runner(worker):
        np.testing.assert_allclose(out["g_lin_owned_rev"], g_lin_ref, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(out["g_lin_owned_fwd"], g_lin_ref, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(out["g_lin_gath_rev"], g_lin_ref, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(out["g_nh_rev"], g_nh_ref, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(out["g_nh_fwd"], g_nh_ref, rtol=1e-5, atol=1e-8)


def test_distributed_ad_wrt_basis_quadrature_contributions_and_stateful_step() -> None:
    """Verify distributed differentiable_solve(wrt='basis'/'quadrature'/'contributions') & differentiable_step."""
    # 1) wrt="basis" and wrt="quadrature" on Petrov-Galerkin + LearnedQuadrature
    mesh = rectangle_quad(3, 2)
    pu_basis = MockLearnedBasis(CellType.QUAD, degree=1, n_nodal_enrichments=1, n_interior_bubbles=0, scale=0.6)
    lquad = MockLearnedQuadrature(cell_type=CellType.QUAD, degree=3)
    sp_pg = FunctionSpace(mesh, 1, quadrature=lquad, trial_basis=pu_basis)
    prob_pg = Problem(
        sp_pg,
        HeatDiffusion(conductivity=1.5, dim=2),
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, 0.0)],
        body_force=lambda x: jnp.sin(math.pi * x[:, 0]) + 1.0,
    )
    theta0 = jnp.array([0.6], dtype=jnp.float64)
    qp0 = lquad.default_params()

    ds_b_ref = prob_pg.differentiable_solve(SolverConfig(method="gmres", rtol=1e-12, atol=1e-14), wrt="basis")
    ds_q_ref = prob_pg.differentiable_solve(SolverConfig(method="gmres", rtol=1e-12, atol=1e-14), wrt="quadrature")
    gb_ref = np.asarray(jax.grad(lambda th: jnp.sum(ds_b_ref({"theta": th}) ** 2))(theta0))
    gq_ref = jax.grad(lambda qp: jnp.sum(ds_q_ref(qp) ** 2))(qp0)

    # 2) wrt="contributions" on CohesiveInterface
    m_c_base = rectangle_quad(2, 2).with_regions(
        {"bot": lambda c: c[:, 1] < 0.5, "top": lambda c: c[:, 1] >= 0.5}
    )
    m_c, ic = insert_cohesive_interface(m_c_base, "bot", "top")
    iface = CohesiveInterface(m_c, ic, ExponentialCohesiveLaw(sigma_c=25.0, delta_c=0.005, dim=2, irreversible=False))
    top_r = m_c.locate_vertices(lambda x: (x[:, 0] >= 1.0 - 1e-12) & (x[:, 1] >= 1.0 - 1e-12))
    prob_c = Problem(
        FunctionSpace(m_c, 2),
        LinearElasticity(E=2.0e4, nu=0.25, dim=2, formulation="plane_strain"),
        dirichlet_bcs=[DirichletBC.from_predicate(m_c, lambda x: x[:, 0] <= 1e-12, value=0.0)],
        neumann_bcs=[NeumannBC.nodal(nodes=top_r, value=4.0, component=1)],
        contributions=[iface],
    )
    cp0 = iface.default_params()
    sc0 = jnp.asarray(25.0, dtype=jnp.float64)
    ds_c_ref = prob_c.differentiable_solve(
        SolverConfig(method="gmres", rtol=1e-12, atol=1e-14, nonlinear_rtol=1e-11, nonlinear_atol=1e-12),
        wrt="contributions",
    )
    gc_ref = float(jax.grad(lambda sc: jnp.sum(ds_c_ref([{**cp0, "sigma_c": sc}]) ** 2))(sc0))

    # 3) differentiable_step on stateful OrthotropicPlasticity
    ortho = OrthotropicPlasticity(
        E_x=100e3, E_y=12e3, E_z=12e3, nu_xy=0.3, nu_yz=0.35, nu_xz=0.3,
        G_xy=4.5e3, G_yz=3.5e3, G_xz=4.5e3, sigma_y0=40.0, H_iso=2.0e3, dim=2
    )
    prob_st = Problem(
        FunctionSpace(mesh, 2),
        ortho,
        dirichlet_bcs=[
            DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
            DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.012, 0.005]),
        ],
    )
    p_st0 = ortho.default_params()
    sy0 = jnp.asarray(40.0, dtype=jnp.float64)
    step_ref = prob_st.differentiable_step(
        SolverConfig(method="gmres", rtol=1e-12, atol=1e-14, nonlinear_rtol=1e-11, nonlinear_atol=1e-12)
    )
    st_init_ref = prob_st.init_state()

    def ref_two_step(sy: jax.Array) -> jax.Array:
        u1, s1 = step_ref({**p_st0, "sigma_y0": sy}, st_init_ref, 0.5)
        u2, _ = step_ref({**p_st0, "sigma_y0": sy}, s1, 1.0, u1)
        return jnp.sum(u2 ** 2)

    gst_ref = float(jax.grad(ref_two_step)(sy0))

    group = InProcessCommGroup(size=2, cuda_aware=True, timeout=35.0)

    def worker(comm: Communicator) -> dict[str, Any]:
        cfg = DistributedSolverConfig(
            method="gmres", preconditioner="jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12
        )
        dp_pg = DistributedProblem.from_problem(prob_pg, comm=comm)
        ds_b = dp_pg.differentiable_solve(cfg, wrt="basis", gather=True)
        ds_q = dp_pg.differentiable_solve(cfg, wrt="quadrature", gather=True)
        gb = jax.jit(jax.grad(lambda th: jnp.sum(ds_b({"theta": th}) ** 2)))(theta0)
        gq = jax.jit(jax.grad(lambda qp: jnp.sum(ds_q(qp) ** 2)))(qp0)

        dp_c = DistributedProblem.from_problem(prob_c, comm=comm)
        ds_c = dp_c.differentiable_solve(cfg, wrt="contributions", gather=True)
        gc = float(jax.jit(jax.grad(lambda sc: jnp.sum(ds_c([{**cp0, "sigma_c": sc}]) ** 2)))(sc0))

        dp_st = DistributedProblem.from_problem(prob_st, comm=comm)
        dstep = dp_st.differentiable_step(cfg, gather=False)
        st0_loc = dp_st.init_state()

        @jax.jit
        def dist_two_step(sy: jax.Array) -> jax.Array:
            u1, s1 = dstep({**p_st0, "sigma_y0": sy}, st0_loc, 0.5)
            u2, _ = dstep({**p_st0, "sigma_y0": sy}, s1, 1.0, u1)
            return distributed_dot(u2, u2, comm)

        gst = float(jax.jit(jax.grad(dist_two_step))(sy0))
        return {
            "gb": np.asarray(gb),
            "gq_pts": np.asarray(gq["delta_points"]),
            "gq_wts": np.asarray(gq["delta_weights"]),
            "gc": gc,
            "gst": gst,
        }

    for out in group.run_spmd(worker):
        np.testing.assert_allclose(out["gb"], gb_ref, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(out["gq_pts"], np.asarray(gq_ref["delta_points"]), rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(out["gq_wts"], np.asarray(gq_ref["delta_weights"]), rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(out["gc"], gc_ref, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(out["gst"], gst_ref, rtol=1e-5, atol=1e-8)


# ===========================================================================
# 4. Distributed Post-Processing, Error Norms, Derived Fields, & VTU Export
# ===========================================================================


def test_distributed_solution_norms_derived_fields_and_vtu_exports(tmp_path: Path) -> None:
    """Verify l2_error, h1_seminorm_error, DistributedFieldOutput, to_global_solution, and VTU exports."""
    mesh = rectangle_quad(4, 4, degree=1)
    phys = HeatDiffusion(conductivity=1.5, dim=2)
    # Manufactured solution u(x,y) = sin(pi x) sin(pi y), -k (u_xx + u_yy) = 2 k pi^2 sin(pi x) sin(pi y)
    u_ex = lambda x: jnp.sin(math.pi * x[:, 0]) * jnp.sin(math.pi * x[:, 1])
    du_ex = lambda x: jnp.stack(
        [
            math.pi * jnp.cos(math.pi * x[:, 0]) * jnp.sin(math.pi * x[:, 1]),
            math.pi * jnp.sin(math.pi * x[:, 0]) * jnp.cos(math.pi * x[:, 1]),
        ],
        axis=-1,
    )
    f_rhs = lambda x: 2.0 * 1.5 * (math.pi ** 2) * jnp.sin(math.pi * x[:, 0]) * jnp.sin(math.pi * x[:, 1])

    prob_ref = Problem(
        FunctionSpace(mesh, 1), phys, dirichlet_bcs=[DirichletBC.on_boundary(mesh, 0.0)], body_force=f_rhs
    )
    sol_ref = prob_ref.solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14))
    l2_ref = float(sol_ref.l2_error(u_ex))
    h1_ref = float(sol_ref.h1_seminorm_error(du_ex))
    flux_ref = sol_ref.compute_derived("heat_flux")

    dd = decompose_mesh(mesh, 3, method="inertial")
    group = InProcessCommGroup(size=3, cuda_aware=True, timeout=25.0)
    pre_meshio = {k for k in sys.modules if k == "meshio" or k.startswith("meshio.")}

    try:
        def worker(comm: Communicator) -> dict[str, Any]:
            r = comm.rank
            sub = dd.subdomain(r)
            dp = DistributedProblem.from_problem(prob_ref, comm=comm, decomposition=dd)
            dsol = dp.solve(DistributedSolverConfig(method="cg", preconditioner="additive_schwarz", rtol=1e-11, atol=1e-13))
            assert isinstance(dsol, DistributedSolution)
            assert dsol.u_owned_nodes.shape == (sub.n_owned_vertices, 1)
            assert dsol.u_local_nodes.shape == (sub.mesh.n_vertices, 1)

            fo = dsol.compute_derived("heat_flux")
            assert isinstance(fo, DistributedFieldOutput)
            assert fo.nodal_values.shape == (sub.n_owned_vertices, 2)
            assert fo.local_nodal_values.shape == (sub.mesh.n_vertices, 2)
            all_der = dsol.compute_all_derived()
            assert "heat_flux" in all_der

            gsol_with_prob = dsol.to_global_solution(global_problem=prob_ref)
            gsol_no_prob = dsol.to_global_solution(global_problem=None)

            sub_vtu = tmp_path / f"sub_rank_{r}.vtu"
            glob_vtu = tmp_path / "gathered_global.vtu"
            dsol.export_subdomain_vtu(sub_vtu, derived=("heat_flux",))
            dsol.export_vtu(glob_vtu, derived=("heat_flux",))

            return {
                "l2": float(dsol.l2_error(u_ex)),
                "h1": float(dsol.h1_seminorm_error(du_ex)),
                "flux_l2": float(fo.l2_norm()),
                "flux_gather": np.asarray(fo.gather()),
                "gsol_w": np.asarray(gsol_with_prob.u_flat),
                "gsol_wo": np.asarray(gsol_no_prob.u_flat),
                "sub_vtu": sub_vtu,
                "glob_vtu": glob_vtu,
                "v_loc": sub.mesh.n_vertices,
            }

        outs = group.run_spmd(worker)
        for out in outs:
            np.testing.assert_allclose(out["l2"], l2_ref, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(out["h1"], h1_ref, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(out["flux_l2"], float(flux_ref.l2_norm()), rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(out["flux_gather"], np.asarray(flux_ref.nodal_values()), rtol=1e-8, atol=1e-10)
            np.testing.assert_allclose(out["gsol_w"], np.asarray(sol_ref.u_flat), rtol=1e-9, atol=1e-11)
            np.testing.assert_allclose(out["gsol_wo"], np.asarray(sol_ref.u_flat), rtol=1e-9, atol=1e-11)
            assert out["sub_vtu"].exists()
            m_sub_rt = read_mesh(out["sub_vtu"])
            assert m_sub_rt.n_vertices == out["v_loc"]
        assert outs[0]["glob_vtu"].exists()
        m_glob_rt = read_mesh(outs[0]["glob_vtu"])
        assert m_glob_rt.n_vertices == mesh.n_vertices and m_glob_rt.n_cells == mesh.n_cells
    finally:
        if not pre_meshio:
            for mod_key in [k for k in sys.modules if k == "meshio" or k.startswith("meshio.")]:
                sys.modules.pop(mod_key, None)


# ===========================================================================
# 5. Reviewer Regressions: Dynamic basis/quad/contrib JIT, Fail-Fast Guards,
#    & Pre-Decomposed Stateful/Condensed to_global_solution + Local Contribs
# ===========================================================================


@pytest.mark.parametrize("backend", ["jax", "petsc"])
def test_jit_traces_one_across_dynamic_basis_quad_and_contrib_params(backend: str) -> None:
    """Verify @jax.jit(dp.solve) maintains traces == 1 with dynamic basis_params, quad_params, and contrib_params."""
    m_base = rectangle_quad(2, 2).with_regions(
        {"bot": lambda c: c[:, 1] < 0.5, "top": lambda c: c[:, 1] >= 0.5}
    )
    m_sp, ic = insert_cohesive_interface(m_base, "bot", "top")
    pu_basis = MockLearnedBasis(CellType.QUAD, degree=1, n_nodal_enrichments=1, n_interior_bubbles=0, scale=0.4)
    lquad = MockLearnedQuadrature(cell_type=CellType.QUAD, degree=3)
    law = ExponentialCohesiveLaw(sigma_c=30.0, delta_c=0.006, dim=2, irreversible=False)
    iface = CohesiveInterface(m_sp, ic, law)

    sp_ref = FunctionSpace(m_sp, 2, quadrature=lquad, trial_basis=pu_basis)
    bcs = [DirichletBC.from_predicate(m_sp, lambda x: x[:, 0] <= 1e-12, value=0.0)]
    top_r = m_sp.locate_vertices(lambda x: (x[:, 0] >= 1.0 - 1e-12) & (x[:, 1] >= 1.0 - 1e-12))
    nbcs = [NeumannBC.nodal(nodes=top_r, value=2.5, component=1)]
    prob_ref = Problem(
        sp_ref,
        LinearElasticity(E=2.0e4, nu=0.25, dim=2, formulation="plane_strain"),
        dirichlet_bcs=bcs,
        neumann_bcs=nbcs,
        contributions=[iface],
    )

    qp0 = lquad.default_params()
    cp0 = iface.default_params()
    bp_last = {"theta": jnp.array([0.55], dtype=jnp.float64)}
    qp_last = {
        "delta_points": qp0["delta_points"] + 0.02,
        "delta_weights": qp0["delta_weights"] - 0.01,
    }
    cp_last = ({**cp0, "sigma_c": jnp.asarray(34.0, dtype=jnp.float64)},)

    sol_ref = prob_ref.solve(
        SolverConfig(method="gmres", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12),
        basis_params=bp_last,
        quad_params=qp_last,
        contrib_params=cp_last,
    )

    group = InProcessCommGroup(size=2, cuda_aware=True, timeout=35.0)
    worlds = create_mock_petsc_world(group) if backend == "petsc" else None

    def worker(comm: Communicator) -> tuple[int, np.ndarray]:
        r = comm.rank
        dp = DistributedProblem.from_problem(prob_ref, comm=comm)
        cfg = DistributedSolverConfig(
            backend=backend,  # type: ignore[arg-type]
            method="gmres",
            preconditioner="jacobi",
            petsc_ksp_type="gmres",
            petsc_pc_type="jacobi",
            rtol=1e-11,
            atol=1e-13,
            nonlinear_rtol=1e-10,
            nonlinear_atol=1e-11,
            petsc_module=None if worlds is None else worlds[r],
        )
        traces = [0]

        @jax.jit
        def jit_solve_dyn(bp, qp, cp):
            traces[0] += 1
            return dp.solve(cfg, basis_params=bp, quad_params=qp, contrib_params=cp)

        trials = [
            ({"theta": jnp.array([0.35], dtype=jnp.float64)}, qp0, (cp0,)),
            (
                {"theta": jnp.array([0.45], dtype=jnp.float64)},
                {"delta_points": qp0["delta_points"] - 0.01, "delta_weights": qp0["delta_weights"] + 0.02},
                ({**cp0, "sigma_c": jnp.asarray(28.0, dtype=jnp.float64)},),
            ),
            (bp_last, qp_last, cp_last),
        ]
        sol_out = None
        for bp_i, qp_i, cp_i in trials:
            sol_out = jit_solve_dyn(bp_i, qp_i, cp_i)
        assert sol_out is not None
        return traces[0], np.asarray(sol_out.gather_u_flat())

    runner = group.run_mpi_spmd if backend == "petsc" else group.run_spmd
    for n_tr, u_got in runner(worker):
        assert n_tr == 1, f"Expected traces == 1 on {backend} with dynamic basis/quad/contrib, got {n_tr}"
        np.testing.assert_allclose(u_got, np.asarray(sol_ref.u_flat), rtol=1e-7, atol=1e-9)


def test_distributed_problem_fail_fast_unsupported_solver_and_nonlinear_methods() -> None:
    """Verify DistributedProblem rejects single-process-only methods and petsc+picard cleanly."""
    mesh = rectangle_quad(2, 2)
    prob_nl = Problem(
        FunctionSpace(mesh, 2),
        Hyperelasticity(E=90.0, nu=0.3, dim=2, model="neo_hookean"),
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, 0.0)],
    )
    group = InProcessCommGroup(size=2, cuda_aware=True, timeout=15.0)
    worlds = create_mock_petsc_world(group)

    def worker(comm: Communicator) -> None:
        r = comm.rank
        dp = DistributedProblem.from_problem(prob_nl, comm=comm)

        # Unsupported outer nonlinear methods in distributed mode
        for bad_nl in ("fire", "lbfgs", "arc_length", "jaxopt"):
            with pytest.raises((ValueError, NotImplementedError)):
                dp.solve(DistributedSolverConfig(nonlinear_method=bad_nl))  # type: ignore[arg-type]

        # Single-process direct linear solver rejected in distributed mode
        with pytest.raises((ValueError, NotImplementedError)):
            dp.solve(DistributedSolverConfig(method="direct"))

        # backend='petsc' + nonlinear_method='picard' rejected explicitly
        with pytest.raises((ValueError, NotImplementedError)):
            dp.solve(
                DistributedSolverConfig(
                    backend="petsc",
                    nonlinear_method="picard",
                    petsc_module=worlds[r],
                )
            )

    group.run_mpi_spmd(worker)


def test_predecomposed_stateful_and_condensed_to_global_solution_and_local_contribs() -> None:
    """Verify from_subdomain (global_problem=None) to_global_solution on stateful & condensed-bubble
    spaces, plus rank-local contributions and rank-local per-cell body_force.
    """
    # 1) Condensed-bubble Petrov-Galerkin from_subdomain -> to_global_solution(global_problem=None)
    mesh = rectangle_quad(4, 2)
    bub = MockLearnedBasis.quadratic_bubble(CellType.QUAD, scale=0.8)
    tb = HierarchicalTestBasis.matching(bub)
    sp_bub_ref = FunctionSpace(mesh, 1, quadrature_degree=4, trial_basis=bub, test_basis=tb, condense_interior=True)
    prob_bub_ref = Problem(
        sp_bub_ref,
        HeatDiffusion(conductivity=1.5, dim=2),
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, 0.0)],
        body_force=2.0,
    )
    sol_bub_ref = prob_bub_ref.solve(SolverConfig(method="cg", rtol=1e-12, atol=1e-14))
    assert sol_bub_ref.u_interior is not None

    # 2) Stateful plasticity from_subdomain -> to_global_solution(global_problem=None)
    ortho = OrthotropicPlasticity(
        E_x=100e3, E_y=12e3, E_z=12e3, nu_xy=0.3, nu_yz=0.35, nu_xz=0.3,
        G_xy=4.5e3, G_yz=3.5e3, G_xz=4.5e3, sigma_y0=35.0, H_iso=2.0e3, dim=2
    )
    bcs_pl_ref = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.012, 0.005]),
    ]
    prob_pl_ref = Problem(FunctionSpace(mesh, 2), ortho, dirichlet_bcs=bcs_pl_ref)
    sols_pl_ref = prob_pl_ref.solve_load_steps(
        [0.5, 1.0],
        SolverConfig(method="gmres", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11),
    )

    dd = decompose_mesh(mesh, 2, method="graph")

    # 3) Rank-local CohesiveInterface contributions + rank-local per-cell body_force on from_subdomain
    m_c_base = rectangle_quad(2, 2).with_regions(
        {"bot": lambda c: c[:, 1] < 0.5, "top": lambda c: c[:, 1] >= 0.5}
    )
    m_c, ic = insert_cohesive_interface(m_c_base, "bot", "top")
    law_c = ExponentialCohesiveLaw(sigma_c=25.0, delta_c=0.006, dim=2, irreversible=False)
    iface_glob = CohesiveInterface(m_c, ic, law_c)
    sp_c_ref = FunctionSpace(m_c, 2)
    n_q_c = sp_c_ref.geometry.x_q.shape[1]
    body_cells_glob = np.broadcast_to(
        np.column_stack(
            [0.5 + np.arange(m_c.n_cells, dtype=np.float64), -0.25 * np.ones(m_c.n_cells, dtype=np.float64)]
        )[:, None, :],
        (m_c.n_cells, n_q_c, 2),
    ).copy()
    prob_c_ref = Problem(
        sp_c_ref,
        LinearElasticity(E=2.0e4, nu=0.25, dim=2, formulation="plane_strain"),
        dirichlet_bcs=[DirichletBC.from_predicate(m_c, lambda x: x[:, 0] <= 1e-12, value=0.0)],
        body_force=body_cells_glob,
        contributions=[iface_glob],
    )
    sol_c_ref = prob_c_ref.solve(
        SolverConfig(method="gmres", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12)
    )
    dd_c = decompose_mesh(m_c, 2, method="graph", contributions=[iface_glob])

    group = InProcessCommGroup(size=2, cuda_aware=True, timeout=35.0)

    def worker(comm: Communicator) -> dict[str, Any]:
        r = comm.rank
        sub = negotiate_subdomain_mesh(dd.subdomain(r), comm)

        # (1) Condensed-bubble pre-decomposed solve + to_global_solution(None)
        loc_bnd = exterior_boundary_vertices(sub, comm)
        dp_bub = DistributedProblem.from_subdomain(
            sub,
            HeatDiffusion(conductivity=1.5, dim=2),
            comm=comm,
            n_components=1,
            dirichlet_bcs=[DirichletBC(nodes=loc_bnd, value=0.0)],
            body_force=2.0,
            bcs_are_global=False,
            space_kwargs={"quadrature_degree": 4, "trial_basis": bub, "test_basis": tb, "condense_interior": True},
        )
        dsol_bub = dp_bub.solve(DistributedSolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13))
        gsol_bub = dsol_bub.to_global_solution(global_problem=None)
        assert gsol_bub.u_interior is not None

        # (2) Stateful plasticity pre-decomposed solve_load_steps + to_global_solution(None)
        loc_x0 = exterior_boundary_vertices(sub, comm, lambda x: x[:, 0] <= 1e-12)
        loc_x1 = exterior_boundary_vertices(sub, comm, lambda x: x[:, 0] >= 1.0 - 1e-12)
        dp_pl = DistributedProblem.from_subdomain(
            sub,
            ortho,
            comm=comm,
            n_components=2,
            dirichlet_bcs=[DirichletBC(nodes=loc_x0, value=0.0), DirichletBC(nodes=loc_x1, value=[0.012, 0.005])],
            bcs_are_global=False,
        )
        dsols_pl = dp_pl.solve_load_steps(
            [0.5, 1.0],
            DistributedSolverConfig(
                method="gmres", preconditioner="jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
            ),
        )
        gsol_pl = dsols_pl[-1].to_global_solution(global_problem=None)
        assert gsol_pl.state is not None

        # (3) Rank-local CohesiveInterface + rank-local per-cell body_force on sub_c
        sub_c = negotiate_subdomain_mesh(dd_c.subdomain(r), comm)
        g_to_loc_c = {int(gv): idx for idx, gv in enumerate(sub_c.global_vertex_ids)}
        owned_ic_mask = dd_c.vertex_owner[ic[:, 0]] == r
        ic_r_glob = ic[owned_ic_mask]
        if ic_r_glob.shape[0] > 0:
            ic_r_loc = np.vectorize(g_to_loc_c.__getitem__, otypes=[np.int32])(ic_r_glob)
        else:
            ic_r_loc = np.empty((0, ic.shape[1]), dtype=np.int32)
        loc_iface = CohesiveInterface(sub_c.mesh, ic_r_loc, law_c)
        loc_body = body_cells_glob[sub_c.global_cell_ids]
        loc_c_x0 = exterior_boundary_vertices(sub_c, comm, lambda x: x[:, 0] <= 1e-12)
        dp_c_loc = DistributedProblem.from_subdomain(
            sub_c,
            LinearElasticity(E=2.0e4, nu=0.25, dim=2, formulation="plane_strain"),
            comm=comm,
            n_components=2,
            dirichlet_bcs=[DirichletBC(nodes=loc_c_x0, value=0.0)],
            body_force=loc_body,
            contributions=[loc_iface],
            bcs_are_global=False,
        )
        dsol_c = dp_c_loc.solve(
            DistributedSolverConfig(
                method="gmres", preconditioner="jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
            )
        )

        return {
            "u_bub": np.asarray(gsol_bub.u_flat),
            "uint_bub_shape": gsol_bub.u_interior.shape,
            "u_pl": np.asarray(gsol_pl.u_flat),
            "epbar_max": float(jnp.max(gsol_pl.state["epbar"])),
            "u_c": np.asarray(dsol_c.gather_u_flat()),
        }

    ref_epbar_max = float(jnp.max(sols_pl_ref[-1].state["epbar"]))
    for out in group.run_spmd(worker):
        np.testing.assert_allclose(out["u_bub"], np.asarray(sol_bub_ref.u_flat), rtol=1e-9, atol=1e-11)
        assert out["uint_bub_shape"] == sol_bub_ref.u_interior.shape
        np.testing.assert_allclose(out["u_pl"], np.asarray(sols_pl_ref[-1].u_flat), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(out["epbar_max"], ref_epbar_max, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(out["u_c"], np.asarray(sol_c_ref.u_flat), rtol=1e-7, atol=1e-9)

