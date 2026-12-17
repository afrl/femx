"""Adversarial & boundary regression tests for sparse constraints and top-level JIT AMG.

Covers orthogonal corner cases across ``femx`` and ``jetsci``:
- 3D ``PeriodicBC`` corner chains and multi-DOF weighted backward-chained ``MultiPointConstraint``
  under top-level ``jax.jit`` with zero SciPy round-trips and zero dense O(N^2) reduction
- Zero-Dirichlet constrained solves (``M_dir.nnz == 0``) and fully-constrained solves
  (``n_reduced == 0``) across linear, nonlinear, load-stepping, and AD paths
- Dynamic ``vertices`` + ``dirichlet_values`` + ``neumann_values`` with ``PeriodicBC`` / ``MPC``
  (trace-count == 1, callable Dirichlet re-evaluation, and ``jax.grad`` vs central FD)
- Constrained nonlinear ``Hyperelasticity`` + ``solve_load_steps()`` with Jacobi & AMG
- Multi-level (``> 256`` DOFs) constrained AMG, non-symmetric transpose AD with GMRES+AMG,
  extreme stiffness scaling (``1e-16`` / ``1e16``) in ``float64`` & ``float32`` (scalar & 3D
  elasticity ``block_size=3``), ``max_spmm_triples`` unsmoothed fallback guard, traced-index
  error contract, and fresh ``Problem`` + AMG cache lifecycle across ``update_bcs`` /
  ``rebuild_sparsity``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse.linalg as spla

import femx as fx
import femx.problem as prob_mod
from femx import Problem, SolverConfig
from femx.fem import (
    DirichletBC,
    FunctionSpace,
    MultiPointConstraint,
    NeumannBC,
    PeriodicBC,
    apply_dirichlet_csr,
    assemble_external_load,
    assemble_tangent_csr,
)
from femx.mesh import box_hex, rectangle_mixed_tri_quad, rectangle_quad
from femx.physics import (
    HeatDiffusion,
    Hyperelasticity,
    LinearElasticity,
    PhysicsModel,
)
from jetsci.jax_linear import (
    AMGSymbolicHierarchy,
    CSRMatrix,
    LinearSolverConfig,
    SmoothedAggregationAMG,
    solve_direct,
    solve_linear,
)


class _ReactionDiffusion(PhysicsModel):
    """SPD linear reaction-diffusion ``-div(k grad u) + m u = f`` (invertible without Dirichlet)."""

    n_components: int = 1
    is_linear: bool = True
    is_symmetric: bool = True

    def __init__(self, k: float = 1.0, m: float = 2.0, dim: int = 2) -> None:
        self.dim = dim
        self._default_params = {
            "k": jnp.asarray(k, dtype=jnp.float64),
            "m": jnp.asarray(m, dtype=jnp.float64),
        }

    def default_params(self):
        return self._default_params

    def residual_integrand(self, u_q, grad_u_q, x_q, params):
        return params["m"] * u_q, params["k"] * grad_u_q


class _AdvectionDiffusion(PhysicsModel):
    """Linear non-symmetric advection-diffusion ``-div(k grad u) + beta . grad u = f``."""

    n_components: int = 1
    is_linear: bool = True
    is_symmetric: bool = False

    def __init__(self, k: float = 0.8, beta=(3.0, -2.0), dim: int = 2) -> None:
        self.dim = dim
        self._default_params = {
            "k": jnp.asarray(k, dtype=jnp.float64),
            "beta": jnp.asarray(beta, dtype=jnp.float64),
        }

    def default_params(self):
        return self._default_params

    def residual_integrand(self, u_q, grad_u_q, x_q, params):
        adv = jnp.einsum("d,eqid->eqi", params["beta"], grad_u_q)
        return adv, params["k"] * grad_u_q


def _scipy_constrained_reference(
    prob: Problem,
    *,
    params=None,
    vertices=None,
    dirichlet_values=None,
) -> np.ndarray:
    """Independent SciPy ``T^T K T`` constrained linear reference solve."""
    p = prob.physics.default_params() if params is None else params
    K_raw = assemble_tangent_csr(
        prob.space,
        prob.physics,
        None,
        p,
        sparsity_pattern=prob.sparsity_pattern,
        vertices=vertices,
    )
    f_ext = assemble_external_load(
        prob.space,
        body_force=prob.body_force,
        neumann_bcs=prob.neumann_bcs,
        vertices=vertices,
    )
    K_sc = K_raw.to_scipy_csr()
    cs = prob._constraint_system
    assert cs is not None
    T_sc = cs.T_scipy
    g_eff = np.asarray(
        prob._compute_constraint_offset(dirichlet_values, vertices), dtype=np.float64
    )
    f_np = np.asarray(f_ext, dtype=np.float64)
    if cs.n_reduced == 0:
        return g_eff
    K_red = (T_sc.T @ K_sc @ T_sc).tocsc()
    b_red = T_sc.T @ (f_np - K_sc @ g_eff)
    u_red = spla.spsolve(K_red, b_red)
    return T_sc @ u_red + g_eff


def test_3d_periodic_corner_chains_and_weighted_chained_mpc_sparse_jit(
    monkeypatch: pytest.MonkeyPatch,
):
    """3D xyz-periodic corner chains & multi-master weighted chained MPCs under JIT stay 100% sparse."""
    # Part 1: 3D periodic in x, y, z with a pinned corner vertex (all 8 corners chained)
    mesh = box_hex(3, 3, 3)
    space = FunctionSpace(mesh, n_components=1)
    pbc_x = PeriodicBC.from_matching_boundaries(
        mesh, lambda x: x[:, 0] < 1e-8, lambda x: x[:, 0] > 1.0 - 1e-8, shift=[1.0, 0.0, 0.0]
    )
    pbc_y = PeriodicBC.from_matching_boundaries(
        mesh, lambda x: x[:, 1] < 1e-8, lambda x: x[:, 1] > 1.0 - 1e-8, shift=[0.0, 1.0, 0.0]
    )
    pbc_z = PeriodicBC.from_matching_boundaries(
        mesh, lambda x: x[:, 2] < 1e-8, lambda x: x[:, 2] > 1.0 - 1e-8, shift=[0.0, 0.0, 1.0]
    )
    pin_bc = DirichletBC.from_predicate(
        mesh,
        lambda x: (x[:, 0] < 1e-8) & (x[:, 1] < 1e-8) & (x[:, 2] < 1e-8),
        1.25,
    )
    body = lambda x: (
        jnp.sin(2.0 * jnp.pi * x[:, 0]) * jnp.cos(2.0 * jnp.pi * x[:, 1])
        + 0.5 * jnp.sin(2.0 * jnp.pi * x[:, 2])
    )
    prob_xyz = Problem(
        space,
        HeatDiffusion(1.7, dim=3),
        dirichlet_bcs=[pin_bc],
        body_force=body,
        constraints=[pbc_x, pbc_y, pbc_z],
    )
    u_ref_xyz = _scipy_constrained_reference(prob_xyz)
    corners = mesh.locate_vertices(
        lambda x: ((x[:, 0] < 1e-8) | (x[:, 0] > 1.0 - 1e-8))
        & ((x[:, 1] < 1e-8) | (x[:, 1] > 1.0 - 1e-8))
        & ((x[:, 2] < 1e-8) | (x[:, 2] > 1.0 - 1e-8))
    )
    assert corners.size == 8
    np.testing.assert_allclose(u_ref_xyz[corners], 1.25, atol=1e-12)

    # Part 2: 3D periodic in x + 4-master weighted MPC + forward chain + backward elimination chain
    mesh2 = box_hex(3, 3, 2)
    space2 = FunctionSpace(mesh2, n_components=1)
    bc_bot = DirichletBC.from_predicate(
        mesh2, lambda x: x[:, 2] < 1e-8, lambda x: 0.3 * x[:, 1] + 0.1
    )
    pbc_x2 = PeriodicBC.from_matching_boundaries(
        mesh2, lambda x: x[:, 0] < 1e-8, lambda x: x[:, 0] > 1.0 - 1e-8, shift=[1.0, 0.0, 0.0]
    )
    top_nodes = mesh2.locate_vertices(
        lambda x: (x[:, 2] > 1.0 - 1e-8) & (x[:, 0] > 1e-8) & (x[:, 0] < 1.0 - 1e-8)
    )
    mid_nodes = mesh2.locate_vertices(
        lambda x: (x[:, 2] > 0.2) & (x[:, 2] < 0.8) & (x[:, 0] > 1e-8) & (x[:, 0] < 1.0 - 1e-8)
    )
    s1, s2 = int(top_nodes[0]), int(top_nodes[1])
    m1, m2, m3, m4, m5 = (
        int(mid_nodes[0]),
        int(mid_nodes[1]),
        int(mid_nodes[2]),
        int(mid_nodes[3]),
        int(mid_nodes[4]),
    )
    t3 = int(top_nodes[3])
    mpc1 = MultiPointConstraint(s1, (m1, m2, m3, m4), (0.4, -0.25, 0.55, 0.3), offset=0.15)
    mpc2 = MultiPointConstraint(s2, (s1, m2, m5), (0.6, 0.2, -0.15), offset=-0.07)
    mpc3 = MultiPointConstraint(m1, (m3, m4, t3), (0.5, 0.35, 0.15), offset=0.05)

    prob_mpc = Problem(
        space2,
        HeatDiffusion(2.1, dim=3),
        dirichlet_bcs=[bc_bot],
        body_force=lambda x: 1.0 + x[:, 0] * x[:, 2],
        constraints=[pbc_x2, mpc1, mpc2, mpc3],
    )
    u_ref_mpc = _scipy_constrained_reference(prob_mpc)
    cs_mpc = prob_mpc._constraint_system
    assert cs_mpc is not None
    assert int(np.diff(cs_mpc.T_scipy.indptr).max()) >= 3

    configs = [
        ("direct", SolverConfig(method="direct", operator="csr")),
        ("cg_jacobi_csr", SolverConfig(method="cg", preconditioner="jacobi", operator="csr", rtol=1e-12, atol=1e-14)),
        ("cg_jacobi_mf", SolverConfig(method="cg", preconditioner="jacobi", operator="matrix_free", rtol=1e-12, atol=1e-14)),
        ("cg_cheby_csr", SolverConfig(method="cg", preconditioner="chebyshev", operator="csr", rtol=1e-12, atol=1e-14)),
        ("cg_cheby_mf", SolverConfig(method="cg", preconditioner="chebyshev", operator="matrix_free", rtol=1e-12, atol=1e-14)),
        ("cg_amg_csr", SolverConfig(method="cg", preconditioner="amg", operator="csr", rtol=1e-12, atol=1e-14)),
    ]

    orig_todense = CSRMatrix.todense
    for prob, u_ref, k_init in ((prob_xyz, u_ref_xyz, 1.7), (prob_mpc, u_ref_mpc, 2.1)):
        cs = prob._constraint_system
        assert cs is not None
        for label, cfg in configs:
            def _forbid_scipy(self, *a, **kw):
                raise AssertionError(f"CSRMatrix.to_scipy_csr must not be called in {label}")

            def _guarded_todense(self, *a, _lbl=label, _cs=cs, **kw):
                if _lbl != "direct":
                    raise AssertionError(f"CSRMatrix.todense must not be called in iterative {_lbl}")
                if self.shape in ((_cs.n_full, _cs.n_reduced), (_cs.n_full, _cs.n_full)):
                    raise AssertionError(f"Full-size CSRMatrix.todense called in {_lbl}: {self.shape}")
                return orig_todense(self, *a, **kw)

            with monkeypatch.context() as mp:
                mp.setattr(CSRMatrix, "to_scipy_csr", _forbid_scipy)
                mp.setattr(CSRMatrix, "todense", _guarded_todense)
                sol = jax.jit(lambda k, _p=prob, _c=cfg: _p.solve(_c, params=k))(
                    jnp.asarray(k_init, dtype=jnp.float64)
                )
            err = float(np.max(np.abs(np.asarray(sol.u_flat) - u_ref)))
            assert err < 1e-10, f"{label} err={err:.3e}"
            assert bool(sol.solver_info.converged)
            if cfg.preconditioner == "amg":
                assert sol.solver_info.preconditioner == "amg"
            if prob is prob_mpc:
                u_np = np.asarray(sol.u_flat)
                assert abs(u_np[s1] - (0.4 * u_np[m1] - 0.25 * u_np[m2] + 0.55 * u_np[m3] + 0.3 * u_np[m4] + 0.15)) < 1e-11
                assert abs(u_np[s2] - (0.6 * u_np[s1] + 0.2 * u_np[m2] - 0.15 * u_np[m5] - 0.07)) < 1e-11
                assert abs(u_np[m1] - (0.5 * u_np[m3] + 0.35 * u_np[m4] + 0.15 * u_np[t3] + 0.05)) < 1e-11


def test_zero_dirichlet_constrained_solve_and_dynamic_vertices_grad():
    """Zero-Dirichlet (M_dir.nnz == 0) pure MPC with nonzero g_mpc runs cleanly inside JIT & grad."""
    mesh = rectangle_quad(6, 6)
    space = FunctionSpace(mesh, n_components=1)
    mpcs = [
        MultiPointConstraint(0, (1, 2, 7), (0.5, 0.3, 0.2), offset=1.75),
        MultiPointConstraint(6, (5, 12, 13), (0.4, 0.4, 0.2), offset=-0.85),
    ]
    prob = Problem(
        space,
        _ReactionDiffusion(k=1.3, m=2.5, dim=2),
        dirichlet_bcs=[],
        body_force=lambda x: jnp.sin(jnp.pi * x[:, 0]) + 0.5 * x[:, 1],
        constraints=mpcs,
    )
    cs = prob._constraint_system
    assert cs is not None
    assert cs.M_dir.nnz == 0
    assert float(jnp.max(jnp.abs(cs.g_mpc))) > 1.0

    u_ref = _scipy_constrained_reference(prob)
    for cfg in (
        SolverConfig(method="direct"),
        SolverConfig(method="cg", preconditioner="jacobi", operator="csr", rtol=1e-12, atol=1e-14),
        SolverConfig(method="cg", preconditioner="jacobi", operator="matrix_free", rtol=1e-12, atol=1e-14),
        SolverConfig(method="cg", preconditioner="chebyshev", operator="csr", rtol=1e-12, atol=1e-14),
        SolverConfig(method="cg", preconditioner="amg", operator="csr", rtol=1e-12, atol=1e-14),
    ):
        sol = jax.jit(lambda p, _c=cfg: prob.solve(_c, params=p))(prob.physics.default_params())
        assert float(np.max(np.abs(np.asarray(sol.u_flat) - u_ref))) < 1e-10
        if cfg.preconditioner == "amg":
            assert sol.solver_info.preconditioner == "amg"

    # Dynamic vertices + jax.grad with M_dir.nnz == 0
    v0 = jnp.asarray(mesh.vertices, dtype=jnp.float64)
    v_pert = v0.at[:, 0].mul(1.12)
    u_ref_v = _scipy_constrained_reference(prob, vertices=v_pert)
    cfg_cg = SolverConfig(method="cg", preconditioner="jacobi", operator="csr", rtol=1e-12, atol=1e-14)
    sol_v = jax.jit(lambda v: prob.solve(cfg_cg, vertices=v))(v_pert)
    assert float(np.max(np.abs(np.asarray(sol_v.u_flat) - u_ref_v))) < 1e-10

    loss_fn = jax.jit(lambda s: jnp.sum(prob.solve(cfg_cg, vertices=v0 * s).u_flat ** 2))
    g_ad = float(jax.grad(loss_fn)(jnp.asarray(1.05)))
    eps = 1e-6
    g_fd = (float(loss_fn(jnp.asarray(1.05 + eps))) - float(loss_fn(jnp.asarray(1.05 - eps)))) / (2.0 * eps)
    assert abs(g_ad - g_fd) / max(abs(g_fd), 1e-12) < 1e-6


def test_fully_constrained_n_reduced_zero_linear_nonlinear_and_grad():
    """n_reduced == 0 returns exact g_eff cleanly across direct/Jacobi/AMG, load steps, nonlinear, & AD."""
    mesh = rectangle_quad(2, 2)  # 9 nodes: 8 boundary + 1 interior
    space = FunctionSpace(mesh, n_components=1)
    bc_bdy = DirichletBC.on_boundary(mesh, lambda x: 2.0 * x[:, 0] - 0.5 * x[:, 1] + 1.0)
    bdy = mesh.boundary_vertices()
    interior = [i for i in range(mesh.n_vertices) if i not in set(bdy.tolist())]
    assert len(interior) == 1
    mpc = MultiPointConstraint(interior[0], (int(bdy[0]), int(bdy[1])), (0.4, 0.6), offset=0.25)

    prob_lin = Problem(space, HeatDiffusion(1.0, dim=2), dirichlet_bcs=[bc_bdy], constraints=[mpc])
    cs = prob_lin._constraint_system
    assert cs is not None and cs.n_reduced == 0
    g_expected = np.asarray(cs.g, dtype=np.float64)

    for cfg in (
        SolverConfig(method="direct"),
        SolverConfig(method="cg", preconditioner="jacobi", operator="csr"),
        SolverConfig(method="cg", preconditioner="jacobi", operator="matrix_free"),
        SolverConfig(method="cg", preconditioner="amg", operator="csr"),
    ):
        sol_e = prob_lin.solve(cfg)
        sol_j = jax.jit(lambda k, _c=cfg: prob_lin.solve(_c, params=k))(jnp.asarray(1.5))
        np.testing.assert_allclose(np.asarray(sol_e.u_flat), g_expected, atol=1e-13)
        np.testing.assert_allclose(np.asarray(sol_j.u_flat), g_expected, atol=1e-13)
        assert bool(sol_j.solver_info.converged)

    # reuse_operator, solve_load_steps, differentiable_solve
    cfg_amg = SolverConfig(method="cg", preconditioner="amg", operator="csr")
    np.testing.assert_allclose(
        np.asarray(prob_lin.solve(cfg_amg, reuse_operator=True).u_flat), g_expected, atol=1e-13
    )
    sols_ls = jax.jit(lambda sc: prob_lin.solve_load_steps(sc, cfg_amg))(jnp.asarray([0.25, 0.5, 1.0]))
    assert len(sols_ls) == 3
    for s in sols_ls:
        np.testing.assert_allclose(np.asarray(s.u_flat), g_expected, atol=1e-13)
    np.testing.assert_allclose(
        np.asarray(prob_lin.differentiable_solve(cfg_amg)(jnp.asarray(1.5))), g_expected, atol=1e-13
    )

    # Dynamic dirichlet_values + exact analytical gradient when n_reduced == 0
    dyn_vals = jnp.linspace(0.5, 2.0, bdy.size)
    g_ad = np.asarray(
        jax.grad(jax.jit(lambda dv: jnp.sum(prob_lin.solve(cfg_amg, dirichlet_values=(dv,)).u_flat ** 2)))(
            dyn_vals
        )
    )
    u_int = 0.4 * float(dyn_vals[0]) + 0.6 * float(dyn_vals[1]) + 0.25
    g_exact = 2.0 * np.asarray(dyn_vals)
    g_exact[0] += 2.0 * u_int * 0.4
    g_exact[1] += 2.0 * u_int * 0.6
    np.testing.assert_allclose(g_ad, g_exact, atol=1e-12)

    # Nonlinear problem with n_reduced == 0
    phys_nl = HeatDiffusion(lambda T, p: 1.0 + 0.2 * T * T, dim=2)
    prob_nl = Problem(space, phys_nl, dirichlet_bcs=[bc_bdy], constraints=[mpc])
    cfg_gm_amg = SolverConfig(method="gmres", preconditioner="amg")
    sol_nl = jax.jit(lambda: prob_nl.solve(cfg_gm_amg))()
    np.testing.assert_allclose(np.asarray(sol_nl.u_flat), g_expected, atol=1e-13)

    # Pure MPC with M_dir.nnz == 0 AND n_reduced == 0 simultaneously
    m1 = rectangle_quad(1, 1)
    sp1 = FunctionSpace(m1, n_components=1)
    pure_mpcs = [
        MultiPointConstraint(0, (), (), offset=1.0),
        MultiPointConstraint(1, (0,), (1.0,), offset=0.5),
        MultiPointConstraint(2, (0, 1), (0.5, 0.5), offset=0.25),
        MultiPointConstraint(3, (2,), (2.0,), offset=-1.0),
    ]
    prob_pure = Problem(sp1, HeatDiffusion(1.0, dim=2), dirichlet_bcs=[], constraints=pure_mpcs)
    assert prob_pure._constraint_system is not None
    assert prob_pure._constraint_system.M_dir.nnz == 0 and prob_pure._constraint_system.n_reduced == 0
    sol_pure = jax.jit(lambda: prob_pure.solve(cfg_amg))()
    np.testing.assert_allclose(np.asarray(sol_pure.u_flat), [1.0, 1.5, 1.5, 2.0], atol=1e-13)


def test_constrained_dynamic_dirichlet_vertices_neumann_trace_count_and_grad():
    """Constrained PeriodicBC+MPC + dynamic dirichlet/neumann/vertices traces once & matches ref + FD."""
    mesh = rectangle_mixed_tri_quad(4, 4, degree=1)
    space = FunctionSpace(mesh, n_components=1)
    bc_bot = DirichletBC.from_predicate(mesh, lambda x: x[:, 1] < 1e-8, 0.2)
    bc_top = DirichletBC.from_predicate(mesh, lambda x: x[:, 1] > 1.0 - 1e-8, 1.0)
    pbc_x = PeriodicBC.from_matching_boundaries(
        mesh, lambda x: x[:, 0] < 1e-8, lambda x: x[:, 0] > 1.0 - 1e-8, shift=[1.0, 0.0]
    )
    interior = mesh.locate_vertices(
        lambda x: (x[:, 0] > 0.1) & (x[:, 0] < 0.9) & (x[:, 1] > 0.1) & (x[:, 1] < 0.9)
    )
    bot_node = int(bc_bot.nodes[1])
    mpc = MultiPointConstraint(
        int(interior[0]), (int(interior[1]), int(interior[2]), bot_node), (0.35, 0.4, 0.25), offset=0.1
    )
    prob = Problem(
        space,
        HeatDiffusion(1.5, dim=2),
        dirichlet_bcs=[bc_bot, bc_top],
        body_force=lambda x: 2.0 + x[:, 0] * x[:, 1],
        constraints=[pbc_x, mpc],
    )
    cfg = SolverConfig(method="cg", preconditioner="amg", operator="csr", rtol=1e-12, atol=1e-14)
    traces = 0

    @jax.jit
    def solve_dyn(v_bot, v_top, verts, k_val):
        nonlocal traces
        traces += 1
        return prob.solve(cfg, params=k_val, vertices=verts, dirichlet_values=(v_bot, v_top))

    v0 = jnp.asarray(mesh.vertices, dtype=jnp.float64)
    verts1 = v0.at[:, 0].mul(1.15).at[:, 1].mul(0.92)
    _ = solve_dyn(jnp.asarray(0.4), jnp.asarray(1.8), verts1, jnp.asarray(1.5))
    verts2 = v0.at[:, 0].mul(0.88).at[:, 1].mul(1.21)
    sol2 = solve_dyn(jnp.asarray(-0.3), jnp.asarray(2.5), verts2, jnp.asarray(2.3))
    assert traces == 1
    assert sol2.solver_info.preconditioner == "amg"

    mesh_ref = fx.Mesh.from_blocks(np.asarray(verts2), mesh.cell_blocks)
    prob_ref = Problem(
        FunctionSpace(mesh_ref, n_components=1),
        HeatDiffusion(2.3, dim=2),
        dirichlet_bcs=[DirichletBC(bc_bot.nodes, -0.3), DirichletBC(bc_top.nodes, 2.5)],
        body_force=lambda x: 2.0 + x[:, 0] * x[:, 1],
        constraints=[pbc_x, mpc],
    )
    sol_ref = prob_ref.solve(SolverConfig(method="direct"))
    assert float(np.max(np.abs(np.asarray(sol2.u_flat) - np.asarray(sol_ref.u_flat)))) < 1e-10

    @jax.jit
    def loss_all(v_bot, v_top, sx, k_val):
        verts = v0.at[:, 0].mul(sx)
        return jnp.sum(
            prob.solve(cfg, params=k_val, vertices=verts, dirichlet_values=(v_bot, v_top)).u_flat ** 2
        )

    args = (jnp.asarray(0.4), jnp.asarray(1.8), jnp.asarray(1.1), jnp.asarray(1.6))
    grads_ad = jax.grad(loss_all, argnums=(0, 1, 2, 3))(*args)
    eps = 1e-6
    for i in range(4):
        ap = list(args)
        ap[i] = args[i] + eps
        am = list(args)
        am[i] = args[i] - eps
        fd = (float(loss_all(*ap)) - float(loss_all(*am))) / (2.0 * eps)
        assert abs(float(grads_ad[i]) - fd) / max(abs(fd), 1e-12) < 1e-6

    # Also verify callable DirichletBC re-evaluation on dynamic vertices + PeriodicBC + Neumann override
    mesh_q = rectangle_quad(6, 6)
    space_q = FunctionSpace(mesh_q, n_components=1)
    bc_l = DirichletBC.from_predicate(mesh_q, lambda x: x[:, 0] < 1e-8, lambda x: 0.5 * x[:, 0] + 0.3)
    neu_r = NeumannBC.on_boundary(mesh_q, lambda x: x[:, 0] > 1.0 - 1e-8, 1.5)
    pbc_y = PeriodicBC.from_matching_boundaries(
        mesh_q, lambda x: x[:, 1] < 1e-8, lambda x: x[:, 1] > 1.0 - 1e-8, shift=[0.0, 1.0]
    )
    prob_q = Problem(
        space_q, HeatDiffusion(1.0, dim=2), dirichlet_bcs=[bc_l], neumann_bcs=[neu_r], constraints=[pbc_y]
    )
    vq0 = jnp.asarray(mesh_q.vertices, dtype=jnp.float64)

    @jax.jit
    def loss_q(sx, nv):
        return jnp.sum(
            prob_q.solve(cfg, vertices=vq0.at[:, 0].mul(sx), neumann_values=(nv,)).u_flat ** 2
        )

    gq = jax.grad(loss_q, argnums=(0, 1))(jnp.asarray(1.2), jnp.asarray(2.3))
    fd_sx = (float(loss_q(jnp.asarray(1.2 + eps), jnp.asarray(2.3))) - float(loss_q(jnp.asarray(1.2 - eps), jnp.asarray(2.3)))) / (2.0 * eps)
    fd_nv = (float(loss_q(jnp.asarray(1.2), jnp.asarray(2.3 + eps))) - float(loss_q(jnp.asarray(1.2), jnp.asarray(2.3 - eps)))) / (2.0 * eps)
    assert abs(float(gq[0]) - fd_sx) / max(abs(fd_sx), 1e-12) < 1e-6
    assert abs(float(gq[1]) - fd_nv) / max(abs(fd_nv), 1e-12) < 1e-6


def test_constrained_nonlinear_hyperelasticity_load_steps_jacobi_and_amg_grad():
    """Constrained nonlinear Hyperelasticity + solve_load_steps works under JIT with Jacobi & AMG + AD."""
    mesh = rectangle_quad(6, 4)
    space = FunctionSpace(mesh, n_components=2)
    bc_left = DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-8, [0.0, 0.0])
    neu_right = NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-8, [120.0, 30.0])
    pbc_y = PeriodicBC.from_matching_boundaries(
        mesh, lambda x: x[:, 1] < 1e-8, lambda x: x[:, 1] > 1.0 - 1e-8, shift=[0.0, 1.0]
    )
    interior = mesh.locate_vertices(
        lambda x: (x[:, 0] > 0.2) & (x[:, 0] < 0.8) & (x[:, 1] > 0.2) & (x[:, 1] < 0.8)
    )
    mpc = MultiPointConstraint(
        int(space.dof_index(int(interior[0]), component=0)[0]),
        (
            int(space.dof_index(int(interior[1]), component=0)[0]),
            int(space.dof_index(int(interior[2]), component=0)[0]),
        ),
        (0.6, 0.4),
        offset=0.0,
    )
    phys = Hyperelasticity(E=1000.0, nu=0.3, dim=2)
    prob = Problem(
        space, phys, dirichlet_bcs=[bc_left], neumann_bcs=[neu_right], constraints=[pbc_y, mpc]
    )
    scales = jnp.asarray([0.25, 0.5, 0.75, 1.0])
    sols_dir = prob.solve_load_steps(
        scales, SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-12)
    )

    for cfg in (
        SolverConfig(method="cg", preconditioner="jacobi", operator="csr", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12),
        SolverConfig(method="cg", preconditioner="jacobi", operator="matrix_free", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12),
        SolverConfig(method="cg", preconditioner="amg", operator="csr", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12),
    ):
        sols = jax.jit(lambda sc, p, _c=cfg: prob.solve_load_steps(sc, _c, params=p))(
            scales, phys.default_params()
        )
        assert bool(jnp.all(sols.solver_info.converged))
        assert float(np.max(np.abs(np.asarray(sols[-1].u_flat) - np.asarray(sols_dir[-1].u_flat)))) < 1e-8

    cfg_amg = SolverConfig(
        method="cg", preconditioner="amg", operator="csr", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12
    )

    @jax.jit
    def loss_hyp(E_val):
        p = {"E": E_val, "nu": jnp.asarray(0.3, dtype=jnp.float64)}
        return jnp.sum(prob.solve_load_steps(scales, cfg_amg, params=p)[-1].u_flat ** 2)

    E0 = jnp.asarray(1000.0)
    g_ad = float(jax.grad(loss_hyp)(E0))
    eps = 1e-2
    g_fd = (float(loss_hyp(E0 + eps)) - float(loss_hyp(E0 - eps))) / (2.0 * eps)
    assert abs(g_ad - g_fd) / max(abs(g_fd), 1e-12) < 1e-5


def test_multilevel_constrained_amg_scalar_3d_elasticity_and_grad():
    """Multi-level (>256 DOFs) constrained PeriodicBC/MPC + AMG works in JIT & grad without downgrade."""
    # 2D scalar (> 256 reduced DOFs)
    mesh = rectangle_quad(20, 20)
    space = FunctionSpace(mesh, n_components=1)
    bc_y = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 1] < 1e-8, 0.0),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 1] > 1.0 - 1e-8, 1.0),
    ]
    pbc_x = PeriodicBC.from_matching_boundaries(
        mesh, lambda x: x[:, 0] < 1e-8, lambda x: x[:, 0] > 1.0 - 1e-8, shift=[1.0, 0.0]
    )
    interior = mesh.locate_vertices(
        lambda x: (x[:, 0] > 0.2) & (x[:, 0] < 0.8) & (x[:, 1] > 0.2) & (x[:, 1] < 0.8)
    )
    mpc = MultiPointConstraint(
        int(interior[0]), (int(interior[1]), int(interior[2]), int(interior[3])), (0.5, 0.3, 0.2), offset=0.05
    )
    prob = Problem(
        space,
        HeatDiffusion(1.8, dim=2),
        dirichlet_bcs=bc_y,
        body_force=lambda x: jnp.sin(2.0 * jnp.pi * x[:, 0]) + 1.0,
        constraints=[pbc_x, mpc],
    )
    assert prob._constraint_system is not None and prob._constraint_system.n_reduced > 256
    hier = prob._get_amg_hierarchy(constrained=True)
    assert hier.num_levels >= 2

    cfg_amg = SolverConfig(method="cg", preconditioner="amg", operator="csr", rtol=1e-11, atol=1e-13)
    sol_amg = jax.jit(lambda k: prob.solve(cfg_amg, params=k))(jnp.asarray(1.8))
    sol_dir = prob.solve(SolverConfig(method="direct"))
    assert sol_amg.solver_info.preconditioner == "amg"
    assert bool(sol_amg.solver_info.converged)
    assert float(np.max(np.abs(np.asarray(sol_amg.u_flat) - np.asarray(sol_dir.u_flat)))) < 1e-9

    loss_amg = jax.jit(lambda k: jnp.sum(prob.solve(cfg_amg, params=k).u_flat ** 2))
    k0 = jnp.asarray(1.8)
    g_ad = float(jax.grad(loss_amg)(k0))
    eps = 1e-6
    g_fd = (float(loss_amg(k0 + eps)) - float(loss_amg(k0 - eps))) / (2.0 * eps)
    assert abs(g_ad - g_fd) / max(abs(g_fd), 1e-12) < 1e-6

    # 3D elasticity (> 256 reduced DOFs) with PeriodicBC + AMG
    mesh3 = box_hex(5, 5, 5)
    space3 = FunctionSpace(mesh3, n_components=3)
    bc_z0 = DirichletBC.from_predicate(mesh3, lambda x: x[:, 2] < 1e-8, [0.0, 0.0, 0.0])
    neu_z1 = NeumannBC.on_boundary(mesh3, lambda x: x[:, 2] > 1.0 - 1e-8, [0.0, 0.0, 10.0])
    pbc_x3 = PeriodicBC.from_matching_boundaries(
        mesh3, lambda x: x[:, 0] < 1e-8, lambda x: x[:, 0] > 1.0 - 1e-8, shift=[1.0, 0.0, 0.0]
    )
    phys3 = LinearElasticity(E=100.0, nu=0.3, dim=3)
    prob3 = Problem(space3, phys3, dirichlet_bcs=[bc_z0], neumann_bcs=[neu_z1], constraints=[pbc_x3])
    assert prob3._constraint_system is not None and prob3._constraint_system.n_reduced > 256
    assert prob3._get_amg_hierarchy(constrained=True).num_levels >= 2

    sol3_amg = jax.jit(lambda p: prob3.solve(cfg_amg, params=p))(phys3.default_params())
    sol3_dir = prob3.solve(SolverConfig(method="direct"))
    assert sol3_amg.solver_info.preconditioner == "amg"
    assert bool(sol3_amg.solver_info.converged)
    assert float(np.max(np.abs(np.asarray(sol3_amg.u_flat) - np.asarray(sol3_dir.u_flat)))) < 1e-9


def test_nonsymmetric_transpose_ad_with_amg_linear_and_nonlinear(
    monkeypatch: pytest.MonkeyPatch,
):
    """Non-symmetric linear & nonlinear GMRES+AMG transpose AD builds AMG from CSRMatrix, never downgrades."""
    mesh = rectangle_quad(18, 18)  # 361 DOFs -> multi-level
    space = FunctionSpace(mesh, n_components=1)
    bcs = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-8, 0.0),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] > 1.0 - 1e-8, 1.0),
    ]
    cfg_gm = SolverConfig(
        method="gmres",
        preconditioner="amg",
        operator="csr",
        rtol=1e-11,
        atol=1e-13,
        max_iter=500,
        gmres_restart=40,
    )
    w = jnp.linspace(0.4, 1.6, space.n_dofs)
    eps = 1e-6

    # 1. Linear Advection-Diffusion
    phys_ad = _AdvectionDiffusion(k=0.8, beta=(3.0, -2.0), dim=2)
    prob_ad = Problem(space, phys_ad, dirichlet_bcs=bcs, body_force=lambda x: 1.0 + x[:, 1])
    assert prob_ad._get_amg_hierarchy(constrained=False).num_levels >= 2
    p0 = phys_ad.default_params()
    sol_ad = jax.jit(lambda p: prob_ad.solve(cfg_gm, params=p))(p0)
    sol_ad_dir = prob_ad.solve(SolverConfig(method="direct"))
    assert sol_ad.solver_info.preconditioner == "amg"
    assert bool(sol_ad.solver_info.converged)
    assert float(np.max(np.abs(np.asarray(sol_ad.u_flat) - np.asarray(sol_ad_dir.u_flat)))) < 1e-9

    loss_ad = jax.jit(lambda p: jnp.sum(prob_ad.solve(cfg_gm, params=p).u_flat * w))
    g_rev = jax.grad(loss_ad)(p0)
    g_fwd = jax.jacfwd(loss_ad)(p0)
    fd_k = (
        float(loss_ad({"k": p0["k"] + eps, "beta": p0["beta"]}))
        - float(loss_ad({"k": p0["k"] - eps, "beta": p0["beta"]}))
    ) / (2.0 * eps)
    fd_b0 = (
        float(loss_ad({"k": p0["k"], "beta": p0["beta"].at[0].add(eps)}))
        - float(loss_ad({"k": p0["k"], "beta": p0["beta"].at[0].add(-eps)}))
    ) / (2.0 * eps)
    assert abs(float(g_rev["k"]) - fd_k) / max(abs(fd_k), 1e-12) < 1e-6
    assert abs(float(g_rev["beta"][0]) - fd_b0) / max(abs(fd_b0), 1e-12) < 1e-6
    assert abs(float(g_fwd["k"]) - float(g_rev["k"])) / max(abs(fd_k), 1e-12) < 1e-8

    # 2. Nonlinear non-symmetric HeatDiffusion (standard AND PeriodicBC-constrained)
    phys_nl = HeatDiffusion(
        lambda T, p: p["k0"] * (1.0 + p["alpha"] * T),
        dim=2,
        params={"k0": jnp.asarray(1.2), "alpha": jnp.asarray(0.4)},
    )
    assert not phys_nl.is_symmetric and not phys_nl.is_linear
    pbc_y = PeriodicBC.from_matching_boundaries(
        mesh, lambda x: x[:, 1] < 1e-8, lambda x: x[:, 1] > 1.0 - 1e-8, shift=[0.0, 1.0]
    )
    orig_build = prob_mod.build_jax_preconditioner
    p_nl0 = phys_nl.default_params()

    for constraints in ([], [pbc_y]):
        prob_nl = Problem(
            space, phys_nl, dirichlet_bcs=bcs, body_force=lambda x: 2.0 + x[:, 0], constraints=constraints
        )
        calls: list[tuple[str, bool, bool]] = []

        def _spy_build(name, A_or_mv, _orig=orig_build, _calls=calls, **kw):
            _calls.append((name, isinstance(A_or_mv, CSRMatrix), kw.get("amg_hierarchy") is not None))
            return _orig(name, A_or_mv, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(prob_mod, "build_jax_preconditioner", _spy_build)
            loss_nl = jax.jit(lambda p, _pr=prob_nl: jnp.sum(_pr.solve(cfg_gm, params=p).u_flat * w))
            g_nl = jax.grad(loss_nl)(p_nl0)
            fd_k0 = (
                float(loss_nl({"k0": p_nl0["k0"] + eps, "alpha": p_nl0["alpha"]}))
                - float(loss_nl({"k0": p_nl0["k0"] - eps, "alpha": p_nl0["alpha"]}))
            ) / (2.0 * eps)
            assert abs(float(g_nl["k0"]) - fd_k0) / max(abs(fd_k0), 1e-12) < 1e-6
            assert len(calls) >= 1 and all(c == ("amg", True, True) for c in calls)


def test_nonlinear_hyperelasticity_multilevel_amg_load_steps_and_differentiable_apis(
    monkeypatch: pytest.MonkeyPatch,
):
    """Multi-level (>256 DOFs) Hyperelasticity rebuilds AMG inside Newton while_loop across load_steps & AD."""
    mesh = rectangle_quad(12, 12)  # 169 nodes * 2 = 338 DOFs > 256
    space = FunctionSpace(mesh, n_components=2)
    bc_left = DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-8, [0.0, 0.0])
    neu_right = NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-8, [80.0, 25.0])
    phys = Hyperelasticity(E=1000.0, nu=0.3, dim=2)
    prob = Problem(space, phys, dirichlet_bcs=[bc_left], neumann_bcs=[neu_right])
    assert prob._get_amg_hierarchy(constrained=False).num_levels >= 2

    cfg_amg = SolverConfig(
        method="cg",
        preconditioner="amg",
        operator="csr",
        rtol=1e-11,
        atol=1e-13,
        nonlinear_rtol=1e-10,
        nonlinear_atol=1e-12,
    )
    scales = jnp.asarray([0.25, 0.5, 0.75, 1.0])
    orig_build_amg = AMGSymbolicHierarchy.build_amg
    build_traces = 0

    def _spy_build_amg(self, A, **kw):
        nonlocal build_traces
        build_traces += 1
        return orig_build_amg(self, A, **kw)

    monkeypatch.setattr(AMGSymbolicHierarchy, "build_amg", _spy_build_amg)

    sols_amg = jax.jit(lambda sc, p: prob.solve_load_steps(sc, cfg_amg, params=p))(
        scales, phys.default_params()
    )
    sols_dir = prob.solve_load_steps(
        scales, SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-12)
    )
    assert build_traces >= 1
    assert bool(jnp.all(sols_amg.solver_info.converged))
    assert float(np.max(np.abs(np.asarray(sols_amg[-1].u_flat) - np.asarray(sols_dir[-1].u_flat)))) < 1e-8

    # differentiable_solve() & differentiable_step() + jax.grad vs FD
    diff_solve = prob.differentiable_solve(cfg_amg)
    E0 = jnp.asarray(1000.0)
    eps = 1e-2

    def loss_ds(E_val):
        return jnp.sum(diff_solve({"E": E_val, "nu": jnp.asarray(0.3)}) ** 2)

    g_ds = float(jax.grad(loss_ds)(E0))
    fd_ds = (float(loss_ds(E0 + eps)) - float(loss_ds(E0 - eps))) / (2.0 * eps)
    assert abs(g_ds - fd_ds) / max(abs(fd_ds), 1e-12) < 1e-5

    diff_step = prob.differentiable_step(cfg_amg)

    @jax.jit
    def loss_step(E_val):
        p = {"E": E_val, "nu": jnp.asarray(0.3)}
        u1, st1 = diff_step(p, None, load_scale=0.5, u0=None)
        u2, _ = diff_step(p, st1, load_scale=1.0, u0=u1)
        return jnp.sum(u2 ** 2)

    g_st = float(jax.grad(loss_step)(E0))
    fd_st = (float(loss_step(E0 + eps)) - float(loss_step(E0 - eps))) / (2.0 * eps)
    assert abs(g_st - fd_st) / max(abs(fd_st), 1e-12) < 1e-5


def test_amg_extreme_stiffness_scaling_and_float32_scalar_and_3d_elasticity():
    """Scale-invariance at 1e-16 and 1e16 in float64 & float32 for scalar and 3D elasticity (block_size=3)."""
    # 1. Scalar 2D (>256 DOFs)
    mesh2 = rectangle_quad(18, 18)
    space2 = FunctionSpace(mesh2, n_components=1)
    bc2 = DirichletBC.on_boundary(mesh2, 0.0)
    prob2 = Problem(
        space2,
        HeatDiffusion(1.0, dim=2),
        dirichlet_bcs=[bc2],
        body_force=lambda x: jnp.sin(jnp.pi * x[:, 0]) * jnp.sin(jnp.pi * x[:, 1]),
    )
    K2_base, b2_base = prob2.assemble_system()
    mask2 = prob2._dirichlet.constrained_mask
    u2_unit, _ = solve_direct(K2_base, b2_base, symmetric=True)
    cfg_s = LinearSolverConfig(method="cg", preconditioner="amg", rtol=1e-10, atol=1e-30, max_iter=500)

    for wdtype in ("float64", "float32"):
        hier2 = AMGSymbolicHierarchy.from_sparsity(
            K2_base.indptr, K2_base.indices, K2_base.shape,
            block_size=1, constrained_mask=mask2, work_dtype=wdtype,
        )
        assert hier2.num_levels >= 2

        @jax.jit
        def _solve_s(scale, _h=hier2):
            K_raw = assemble_tangent_csr(
                space2, HeatDiffusion(1.0, dim=2), None, scale, sparsity_pattern=prob2.sparsity_pattern
            )
            K_bc = apply_dirichlet_csr(K_raw, prob2.sparsity_pattern, mask2)
            return solve_linear(
                K_bc, jnp.where(mask2, 0.0, b2_base), cfg_s,
                symmetric=True, block_size=1, constrained_mask=mask2, amg_hierarchy=_h,
            )

        for sc in (1e-16, 1.0, 1e16):
            u_s, info_s = _solve_s(jnp.asarray(sc, dtype=jnp.float64))
            assert info_s.preconditioner == "amg" and bool(info_s.converged)
            rel_err = float(jnp.linalg.norm(u_s * sc - u2_unit) / jnp.linalg.norm(u2_unit))
            assert rel_err < 1e-8

    # 2. 3D Elasticity (block_size=3, 648 DOFs, default & 6-mode rigid-body near_nullspace)
    mesh3 = box_hex(5, 5, 5)
    space3 = FunctionSpace(mesh3, n_components=3)
    bc3 = DirichletBC.from_predicate(mesh3, lambda x: x[:, 0] < 1e-8, [0.0, 0.0, 0.0])
    neu3 = NeumannBC.on_boundary(mesh3, lambda x: x[:, 0] > 1.0 - 1e-8, [1.0, 0.2, -0.3])
    phys3 = LinearElasticity(E=1.0, nu=0.3, dim=3)
    prob3 = Problem(space3, phys3, dirichlet_bcs=[bc3], neumann_bcs=[neu3])
    K3_base, b3_base = prob3.assemble_system()
    mask3 = prob3._dirichlet.constrained_mask
    u3_unit, _ = solve_direct(K3_base, b3_base, symmetric=True)

    verts = mesh3.vertices
    B_rbm = np.zeros((3 * mesh3.n_vertices, 6), dtype=np.float64)
    B_rbm[0::3, 0] = 1.0
    B_rbm[1::3, 1] = 1.0
    B_rbm[2::3, 2] = 1.0
    B_rbm[0::3, 3] = -verts[:, 1]
    B_rbm[1::3, 3] = verts[:, 0]
    B_rbm[1::3, 4] = -verts[:, 2]
    B_rbm[2::3, 4] = verts[:, 1]
    B_rbm[2::3, 5] = -verts[:, 0]
    B_rbm[0::3, 5] = verts[:, 2]

    for wdtype, nns in (("float64", None), ("float32", None), ("float32", B_rbm)):
        hier3 = AMGSymbolicHierarchy.from_sparsity(
            K3_base.indptr, K3_base.indices, K3_base.shape,
            block_size=3, constrained_mask=mask3, near_nullspace=nns, work_dtype=wdtype,
        )
        assert hier3.num_levels >= 2

        @jax.jit
        def _solve_e3(E_val, _h=hier3):
            K_raw = assemble_tangent_csr(
                space3, phys3, None, {"E": E_val, "nu": jnp.asarray(0.3)},
                sparsity_pattern=prob3.sparsity_pattern,
            )
            K_bc = apply_dirichlet_csr(K_raw, prob3.sparsity_pattern, mask3)
            return solve_linear(
                K_bc, jnp.where(mask3, 0.0, b3_base), cfg_s,
                symmetric=True, block_size=3, constrained_mask=mask3, amg_hierarchy=_h,
            )

        for sc in (1e-16, 1e16):
            u_s, info_s = _solve_e3(jnp.asarray(sc, dtype=jnp.float64))
            assert info_s.preconditioner == "amg" and bool(info_s.converged)
            rel_err = float(jnp.linalg.norm(u_s * sc - u3_unit) / jnp.linalg.norm(u3_unit))
            assert rel_err < 1e-8


def test_amg_max_spmm_triples_guard_and_traced_indices_error_contract():
    """Small max_spmm_triples triggers unsmoothed P0 fallback cleanly; traced indptr/indices raises ValueError."""
    mesh = rectangle_quad(20, 20)  # 441 DOFs -> multi-level
    space = FunctionSpace(mesh, n_components=1)
    bc = DirichletBC.on_boundary(mesh, 0.0)
    prob = Problem(
        space, HeatDiffusion(1.0, dim=2), dirichlet_bcs=[bc], body_force=lambda x: 1.0 + x[:, 0] * x[:, 1]
    )
    K, b = prob.assemble_system()
    mask = prob._dirichlet.constrained_mask
    u_ref, _ = solve_direct(K, b, symmetric=True)
    cfg = LinearSolverConfig(method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13, max_iter=500)

    # 1. max_spmm_triples fallback guard (from_sparsity and from_csr with ref_data)
    for hier in (
        AMGSymbolicHierarchy.from_sparsity(
            K.indptr, K.indices, K.shape, block_size=1, constrained_mask=mask, max_spmm_triples=500
        ),
        AMGSymbolicHierarchy.from_csr(
            K, block_size=1, constrained_mask=mask, max_spmm_triples=10_000, use_ref_data=True
        ),
    ):
        assert hier.num_levels >= 2
        assert any(not lvl.use_smoothed for lvl in hier.levels)
        assert hier.smooth_steps >= 2
        u_sol, info = jax.jit(
            lambda d, _h=hier: solve_linear(
                CSRMatrix(data=d, indices=K.indices, indptr=K.indptr, shape=K.shape),
                b, cfg, symmetric=True, constrained_mask=mask, amg_hierarchy=_h,
            )
        )(K.data)
        assert info.preconditioner == "amg" and bool(info.converged)
        assert float(jnp.linalg.norm(u_sol - u_ref) / jnp.linalg.norm(u_ref)) < 1e-9

    # 2. Traced indptr/indices error contract (never silently downgrades)
    with pytest.raises(ValueError, match="AMGSymbolicHierarchy"):
        jax.jit(
            lambda d, ix, ip: SmoothedAggregationAMG.from_csr(
                CSRMatrix(data=d, indices=ix, indptr=ip, shape=K.shape),
                constrained_mask=mask,
            )
        )(K.data, K.indices, K.indptr)

    with pytest.raises(ValueError, match="AMGSymbolicHierarchy"):
        jax.jit(
            lambda d, ix, ip, rhs: solve_linear(
                CSRMatrix(data=d, indices=ix, indptr=ip, shape=K.shape),
                rhs, cfg, symmetric=True, constrained_mask=mask,
            )
        )(K.data, K.indices, K.indptr, b)

    # Explicit hierarchy succeeds even when indices/indptr are traced
    hier_ok = AMGSymbolicHierarchy.from_csr(K, constrained_mask=mask)
    u_ok, info_ok = jax.jit(
        lambda d, ix, ip, rhs: solve_linear(
            CSRMatrix(data=d, indices=ix, indptr=ip, shape=K.shape),
            rhs, cfg, symmetric=True, constrained_mask=mask, amg_hierarchy=hier_ok,
        )
    )(K.data, K.indices, K.indptr, b)
    assert info_ok.preconditioner == "amg" and bool(info_ok.converged)
    assert float(jnp.linalg.norm(u_ok - u_ref) / jnp.linalg.norm(u_ref)) < 1e-9

    # matrix_free + preconditioner="amg" raises ValueError (no silent downgrade)
    with pytest.raises(ValueError, match="CSRMatrix"):
        jax.jit(
            lambda k: prob.solve(
                SolverConfig(method="cg", preconditioner="amg", operator="matrix_free"), params=k
            )
        )(jnp.asarray(1.0))


def test_fresh_problem_amg_inside_jit_and_cache_invalidation_lifecycle():
    """Fresh Problem (never called eagerly) + AMG inside jax.jit has zero tracer leaks across update_bcs/rebuild."""
    mesh = rectangle_quad(18, 18)  # 361 DOFs -> multi-level
    space = FunctionSpace(mesh, n_components=1)
    bc1 = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-8, 0.0)]
    bc2 = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-8, 0.0),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] > 1.0 - 1e-8, 1.5),
    ]
    cfg_amg = SolverConfig(method="cg", preconditioner="amg", operator="csr", rtol=1e-11, atol=1e-13)

    # Fresh standard Problem — first invocation is inside jax.jit!
    prob = Problem(space, HeatDiffusion(1.0, dim=2), dirichlet_bcs=bc1, body_force=lambda x: jnp.ones((x.shape[0],)))
    sol_j1 = jax.jit(lambda k: prob.solve(cfg_amg, params=k))(jnp.asarray(1.2))
    assert sol_j1.solver_info.preconditioner == "amg" and bool(sol_j1.solver_info.converged)
    sol_e1 = prob.solve(cfg_amg, params=jnp.asarray(1.2))
    assert float(np.max(np.abs(np.asarray(sol_j1.u_flat) - np.asarray(sol_e1.u_flat)))) < 1e-10

    # update_bcs changing mask -> jitted & eager solves match fresh reference
    prob.update_bcs(dirichlet_bcs=bc2)
    sol_j2 = jax.jit(lambda k: prob.solve(cfg_amg, params=k))(jnp.asarray(1.2))
    sol_e2 = prob.solve(cfg_amg, params=jnp.asarray(1.2))
    sol_ref2 = Problem(
        space, HeatDiffusion(1.2, dim=2), dirichlet_bcs=bc2, body_force=lambda x: jnp.ones((x.shape[0],))
    ).solve(SolverConfig(method="direct"))
    assert float(np.max(np.abs(np.asarray(sol_j2.u_flat) - np.asarray(sol_ref2.u_flat)))) < 1e-9
    assert float(np.max(np.abs(np.asarray(sol_e2.u_flat) - np.asarray(sol_ref2.u_flat)))) < 1e-9

    # rebuild_sparsity() -> jitted solve remains clean
    prob.rebuild_sparsity()
    sol_j3 = jax.jit(lambda k: prob.solve(cfg_amg, params=k))(jnp.asarray(1.2))
    assert float(np.max(np.abs(np.asarray(sol_j3.u_flat) - np.asarray(sol_ref2.u_flat)))) < 1e-9

    # Fresh constrained Problem — first invocation inside jax.jit!
    pbc_y = PeriodicBC.from_matching_boundaries(
        mesh, lambda x: x[:, 1] < 1e-8, lambda x: x[:, 1] > 1.0 - 1e-8, shift=[0.0, 1.0]
    )
    prob_c = Problem(
        space, HeatDiffusion(1.0, dim=2), dirichlet_bcs=bc2, body_force=lambda x: 1.0 + x[:, 0], constraints=[pbc_y]
    )
    sol_cj1 = jax.jit(lambda k: prob_c.solve(cfg_amg, params=k))(jnp.asarray(1.5))
    sol_ce1 = prob_c.solve(cfg_amg, params=jnp.asarray(1.5))
    sol_cref1 = prob_c.solve(SolverConfig(method="direct"), params=jnp.asarray(1.5))
    assert sol_cj1.solver_info.preconditioner == "amg"
    assert float(np.max(np.abs(np.asarray(sol_cj1.u_flat) - np.asarray(sol_cref1.u_flat)))) < 1e-9
    assert float(np.max(np.abs(np.asarray(sol_ce1.u_flat) - np.asarray(sol_cref1.u_flat)))) < 1e-9

    bc3 = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-8, 0.3),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] > 1.0 - 1e-8, 2.1),
    ]
    prob_c.update_bcs(dirichlet_bcs=bc3)
    sol_cj2 = jax.jit(lambda k: prob_c.solve(cfg_amg, params=k))(jnp.asarray(1.5))
    sol_ce2 = prob_c.solve(cfg_amg, params=jnp.asarray(1.5))
    sol_cref2 = Problem(
        space, HeatDiffusion(1.5, dim=2), dirichlet_bcs=bc3, body_force=lambda x: 1.0 + x[:, 0], constraints=[pbc_y]
    ).solve(SolverConfig(method="direct"))
    assert float(np.max(np.abs(np.asarray(sol_cj2.u_flat) - np.asarray(sol_cref2.u_flat)))) < 1e-9
    assert float(np.max(np.abs(np.asarray(sol_ce2.u_flat) - np.asarray(sol_cref2.u_flat)))) < 1e-9
