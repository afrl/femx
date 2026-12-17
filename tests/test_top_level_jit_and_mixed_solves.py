"""Milestone M4 tests: mixed-grid end-to-end solves, top-level JIT, dynamic inputs, sparse constraints, and JIT-AMG."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jetsci.jax_linear import (
    AMGSymbolicHierarchy,
    BlockJacobiPreconditioner,
    ChebyshevPreconditioner,
    CSRMatrix,
    SmoothedAggregationAMG,
)

import femx as fx
from femx import (
    CellBlock,
    ConstraintReductionPlan,
    DirichletBC,
    FunctionSpace,
    HeatDiffusion,
    Hyperelasticity,
    LinearElasticity,
    LoadStepSolutions,
    Mesh,
    MultiPointConstraint,
    NeumannBC,
    OrthotropicPlasticity,
    PeriodicBC,
    Problem,
    Solution,
    SolverConfig,
    box_hex,
    box_mixed_tet_hex,
    box_tet,
    rectangle_mixed_tri_quad,
    rectangle_quad,
    unit_cube_hex,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_two_component_mixed_tet_hex(
    nx_each: int = 2,
    ny: int = 2,
    nz: int = 2,
    *,
    degree: int = 1,
    gap: float = 0.1,
) -> tuple[Mesh, np.ndarray, np.ndarray]:
    """Build an H1-conforming 3D mixed tet+hex Mesh with two disjoint components.

    Left block is HEXAHEDRON on ``[0, 0.5 - gap/2] x [0, 1] x [0, 1]`` and right
    block is TETRAHEDRON on ``[0.5 + gap/2, 1.0] x [0, 1] x [0, 1]``.
    Returns ``(mesh, left_iface_nodes, right_iface_nodes)`` with matching ``(y, z)``
    ordering on the two facing interface planes so MPCs can couple them directly.
    """
    x_l = 0.5 - 0.5 * gap
    x_r = 0.5 + 0.5 * gap
    m_hex = box_hex(nx_each, ny, nz, bounds=((0.0, x_l), (0.0, 1.0), (0.0, 1.0)), degree=degree)
    m_tet = box_tet(nx_each, ny, nz, bounds=((x_r, 1.0), (0.0, 1.0), (0.0, 1.0)), degree=degree)

    v_hex = np.asarray(m_hex.vertices, dtype=np.float64)
    v_tet = np.asarray(m_tet.vertices, dtype=np.float64)
    offset = v_hex.shape[0]
    verts = np.concatenate([v_hex, v_tet], axis=0)

    cb_hex = CellBlock(
        cell_type=m_hex.cell_blocks[0].cell_type,
        degree=degree,
        cells=m_hex.cell_blocks[0].cells.copy(),
    )
    cb_tet = CellBlock(
        cell_type=m_tet.cell_blocks[0].cell_type,
        degree=degree,
        cells=(m_tet.cell_blocks[0].cells + offset).astype(np.int32),
    )
    mesh = Mesh.from_blocks(verts, [cb_hex, cb_tet])

    # Match facing plane vertices by (y, z) coordinates (both grids share identical y,z nodes).
    left_iface = np.flatnonzero(np.abs(v_hex[:, 0] - x_l) < 1e-12).astype(np.int32)
    right_iface_local = np.flatnonzero(np.abs(v_tet[:, 0] - x_r) < 1e-12).astype(np.int32)

    def _sort_yz(coords: np.ndarray, ids: np.ndarray) -> np.ndarray:
        keys = np.lexsort((np.round(coords[ids, 2], 10), np.round(coords[ids, 1], 10)))
        return ids[keys]

    left_sorted = _sort_yz(v_hex, left_iface)
    right_sorted = (_sort_yz(v_tet, right_iface_local) + offset).astype(np.int32)
    np.testing.assert_allclose(verts[left_sorted, 1:], verts[right_sorted, 1:], atol=1e-12)
    return mesh, left_sorted, right_sorted


def _make_plasticity_2d() -> OrthotropicPlasticity:
    return OrthotropicPlasticity(
        E_x=100.0,
        E_y=100.0,
        E_z=100.0,
        nu_xy=0.3,
        nu_yz=0.3,
        nu_xz=0.3,
        G_xy=38.46,
        G_yz=38.46,
        G_xz=38.46,
        sigma_y0=1.0,
        H_iso=10.0,
        dim=2,
    )


def _central_fd_grad(fn, x: jax.Array, eps: float = 1e-6) -> np.ndarray:
    """Central finite-difference gradient for a scalar function of a 1-D or N-D array."""
    x_np = np.asarray(x, dtype=np.float64)
    flat = x_np.ravel()
    grad = np.zeros_like(flat)
    for i in range(flat.size):
        xp = flat.copy()
        xm = flat.copy()
        xp[i] += eps
        xm[i] -= eps
        fp = float(fn(jnp.asarray(xp.reshape(x_np.shape), dtype=jnp.float64)))
        fm = float(fn(jnp.asarray(xm.reshape(x_np.shape), dtype=jnp.float64)))
        grad[i] = (fp - fm) / (2.0 * eps)
    return grad.reshape(x_np.shape)


# ---------------------------------------------------------------------------
# 1. Mixed Grids End-to-End: 2D triangle+quad (deg 1 & 2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("operator", ["csr", "matrix_free"])
def test_mixed_2d_tri_quad_patch_and_trace_count(degree: int, operator: str):
    mesh = rectangle_mixed_tri_quad(6, 4, degree=degree)
    assert mesh.is_mixed and len(mesh.cell_blocks) == 2

    if degree == 1:
        exact_u = lambda x: 1.3 + 2.1 * x[:, 0] - 0.7 * x[:, 1]
        body_f = 0.0
    else:
        exact_u = lambda x: (
            0.5 + 1.1 * x[:, 0] - 0.6 * x[:, 1]
            + 1.4 * x[:, 0] ** 2 - 0.9 * x[:, 0] * x[:, 1] + 0.8 * x[:, 1] ** 2
        )
        # -div(k grad u) = -k * (2.8 + 1.6) = -4.4 * k (with k=1.0)
        body_f = -4.4

    space = FunctionSpace(mesh, n_components=1)
    phys = HeatDiffusion(conductivity=1.0, dim=2)
    bcs = [DirichletBC.on_boundary(mesh, exact_u)]
    prob = Problem(space, phys, dirichlet_bcs=bcs, body_force=body_f)

    cfg = SolverConfig(method="cg", preconditioner="jacobi", operator=operator, rtol=1e-12, atol=1e-14)
    traces = [0]

    @jax.jit
    def solve_k(k_val: jax.Array) -> Solution:
        traces[0] += 1
        return prob.solve(cfg, params=k_val, load_scale=k_val)

    sol1 = solve_k(jnp.asarray(1.0, dtype=jnp.float64))
    sol2 = solve_k(jnp.asarray(2.3, dtype=jnp.float64))
    assert traces[0] == 1
    assert isinstance(sol1, Solution)
    assert sol1.l2_error(exact_u) < 1e-11
    assert sol2.l2_error(exact_u) < 1e-11


def test_mixed_2d_tri_quad_smooth_convergence():
    """Smooth manufactured 2D Poisson convergence on H1-conforming mixed tri+quad meshes."""
    exact_u = lambda x: jnp.sin(jnp.pi * x[:, 0]) * jnp.sin(jnp.pi * x[:, 1])
    rhs_f = lambda x: 2.0 * (jnp.pi ** 2) * jnp.sin(jnp.pi * x[:, 0]) * jnp.sin(jnp.pi * x[:, 1])
    cfg = SolverConfig(method="cg", preconditioner="chebyshev", rtol=1e-12, atol=1e-14)

    errs_p1 = []
    for n in (4, 8, 16):
        mesh = rectangle_mixed_tri_quad(n, n, degree=1)
        prob = Problem(
            FunctionSpace(mesh, n_components=1),
            HeatDiffusion(conductivity=1.0, dim=2),
            dirichlet_bcs=[DirichletBC.on_boundary(mesh, 0.0)],
            body_force=rhs_f,
        )
        sol = jax.jit(lambda: prob.solve(cfg))()
        errs_p1.append(sol.l2_error(exact_u))
    rate_p1 = np.log2(errs_p1[1] / errs_p1[2])
    assert rate_p1 > 1.9, f"Expected ~2nd-order L2 convergence on deg-1 mixed 2D, got {rate_p1:.2f}"

    errs_p2 = []
    for n in (4, 8):
        mesh = rectangle_mixed_tri_quad(n, n, degree=2)
        prob = Problem(
            FunctionSpace(mesh, n_components=1),
            HeatDiffusion(conductivity=1.0, dim=2),
            dirichlet_bcs=[DirichletBC.on_boundary(mesh, 0.0)],
            body_force=rhs_f,
        )
        sol = jax.jit(lambda: prob.solve(cfg))()
        errs_p2.append(sol.l2_error(exact_u))
    rate_p2 = np.log2(errs_p2[0] / errs_p2[1])
    assert rate_p2 > 2.8, f"Expected ~3rd-order L2 convergence on deg-2 mixed 2D, got {rate_p2:.2f}"


@pytest.mark.parametrize("degree", [1, 2])
def test_mixed_2d_tri_quad_nonlinear_constrained_and_differentiable(degree: int):
    """2D mixed tri+quad nonlinear Hyperelasticity, PeriodicBC/MPC constraints, and AD vs FD."""
    mesh = rectangle_mixed_tri_quad(4, 3, degree=degree)
    space = FunctionSpace(mesh, n_components=2)
    phys = Hyperelasticity(E=100.0, nu=0.3, dim=2)
    bcs = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, [0.0, 0.0]),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [0.08, 0.02]),
    ]
    prob = Problem(space, phys, dirichlet_bcs=bcs)
    cfg_csr = SolverConfig(method="cg", preconditioner="chebyshev", operator="csr", rtol=1e-11, atol=1e-13)
    cfg_mf = SolverConfig(method="cg", preconditioner="block_jacobi", operator="matrix_free", rtol=1e-11, atol=1e-13)

    traces = [0]

    @jax.jit
    def solve_nl(E_val: jax.Array) -> Solution:
        traces[0] += 1
        return prob.solve(cfg_csr, params={"E": E_val, "nu": jnp.asarray(0.3, dtype=jnp.float64)})

    sol_csr = solve_nl(jnp.asarray(100.0, dtype=jnp.float64))
    sol_csr2 = solve_nl(jnp.asarray(140.0, dtype=jnp.float64))
    assert traces[0] == 1
    assert bool(sol_csr.solver_info.converged)
    assert bool(sol_csr2.solver_info.converged)

    sol_mf = jax.jit(lambda: prob.solve(cfg_mf))()
    np.testing.assert_allclose(np.asarray(sol_csr.u_flat), np.asarray(sol_mf.u_flat), rtol=1e-8, atol=1e-9)

    # Derived stress FieldOutput works across mixed batches.
    stress_fo = sol_csr.compute_derived("cauchy_stress")
    assert stress_fo.cell_values.shape[0] == space.n_elements
    assert stress_fo.nodal_values().shape[0] == space.n_nodes

    # AD (jax.grad & jax.jacfwd) wrt Young's modulus E and nu vs central FD.
    def obj(p_vec: jax.Array) -> jax.Array:
        s = prob.solve(cfg_csr, params={"E": p_vec[0], "nu": p_vec[1]})
        return 0.5 * jnp.sum(s.u_flat ** 2)

    p0 = jnp.asarray([100.0, 0.3], dtype=jnp.float64)
    g_rev = np.asarray(jax.jit(jax.grad(obj))(p0))
    g_fwd = np.asarray(jax.jit(jax.jacfwd(obj))(p0))
    g_fd = _central_fd_grad(obj, p0, eps=1e-4)
    np.testing.assert_allclose(g_rev, g_fd, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(g_fwd, g_fd, rtol=1e-5, atol=1e-7)

    # Constrained (PeriodicBC along y + x Dirichlet) on mixed 2D mesh.
    per_y = PeriodicBC.from_matching_boundaries(
        mesh,
        lambda x: x[:, 1] < 1e-12,
        lambda x: x[:, 1] > 1.0 - 1e-12,
        shift=[0.0, 1.0],
    )
    prob_per = Problem(space, LinearElasticity(E=100.0, nu=0.3, dim=2), dirichlet_bcs=bcs, constraints=[per_y])
    sol_per = jax.jit(lambda: prob_per.solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12)))()
    # Check periodicity satisfied to machine precision on all y=0 / y=1 pairs.
    u_per = np.asarray(sol_per.u)
    np.testing.assert_allclose(u_per[per_y.slave_nodes], u_per[per_y.master_nodes], atol=1e-11)


def test_mixed_2d_tri_quad_stateful_plasticity():
    mesh = rectangle_mixed_tri_quad(4, 2, degree=1)
    space = FunctionSpace(mesh, n_components=2)
    phys = _make_plasticity_2d()
    bcs = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
        DirichletBC.from_predicate(mesh, lambda x: (x[:, 0] < 1e-12) & (x[:, 1] < 1e-12), 0.0, component=1),
    ]
    nbcs = [NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [1.5, 0.0])]
    prob = Problem(space, phys, dirichlet_bcs=bcs, neumann_bcs=nbcs)
    cfg = SolverConfig(method="cg", preconditioner="chebyshev", rtol=1e-11, atol=1e-13)

    sols = jax.jit(lambda: prob.solve_load_steps([0.25, 0.5, 0.75, 1.0], cfg))()
    assert isinstance(sols, LoadStepSolutions)
    assert len(sols) == 4
    assert all(bool(s.solver_info.converged) for s in sols)
    # Mixed-space state is a 2-tuple (one per ElementBatch), with plastic strain > 0 at final step.
    assert isinstance(sols[-1].state, tuple) and len(sols[-1].state) == 2
    eq_p_max = max(float(jnp.max(st["epbar"])) for st in sols[-1].state)
    assert eq_p_max > 1e-4


# ---------------------------------------------------------------------------
# 2. Mixed Grids End-to-End: 3D tetra+hex (deg 1 & 2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [1, 2])
def test_mixed_3d_conforming_two_block_and_mpc_coupled(degree: int):
    """H1-conforming two-component & MPC-coupled 3D mixed tet+hex: patch, nonlinear, AD, CSR/MF."""
    mesh, left_iface, right_iface = _make_two_component_mixed_tet_hex(2, 2, 2, degree=degree)
    assert mesh.is_mixed and len(mesh.cell_blocks) == 2

    if degree == 1:
        exact_u = lambda x: 0.9 + 1.4 * x[:, 0] - 0.8 * x[:, 1] + 0.5 * x[:, 2]
        body_f = 0.0
    else:
        exact_u = lambda x: (
            0.3 + 0.8 * x[:, 0] - 0.5 * x[:, 1] + 0.4 * x[:, 2]
            + 0.9 * x[:, 0] ** 2 - 0.6 * x[:, 1] ** 2 + 0.7 * x[:, 2] ** 2
            + 0.3 * x[:, 0] * x[:, 1] - 0.2 * x[:, 1] * x[:, 2]
        )
        # -laplacian(u) = -(1.8 - 1.2 + 1.4) = -2.0
        body_f = -2.0

    space = FunctionSpace(mesh, n_components=1)
    phys = HeatDiffusion(conductivity=1.0, dim=3)

    # All-exterior Dirichlet patch test across CSR and matrix-free with traces == 1.
    prob = Problem(space, phys, dirichlet_bcs=[DirichletBC.on_boundary(mesh, exact_u)], body_force=body_f)
    cfg_csr = SolverConfig(method="cg", preconditioner="jacobi", operator="csr", rtol=1e-12, atol=1e-14)
    cfg_mf = SolverConfig(method="cg", preconditioner="jacobi", operator="matrix_free", rtol=1e-12, atol=1e-14)

    traces = [0]

    @jax.jit
    def solve_csr(k_val: jax.Array) -> Solution:
        traces[0] += 1
        return prob.solve(cfg_csr, params=k_val, load_scale=k_val)

    sol1 = solve_csr(jnp.asarray(1.0, dtype=jnp.float64))
    sol2 = solve_csr(jnp.asarray(1.7, dtype=jnp.float64))
    assert traces[0] == 1
    assert sol1.l2_error(exact_u) < 1e-11
    assert sol2.l2_error(exact_u) < 1e-11

    sol_mf = jax.jit(lambda: prob.solve(cfg_mf))()
    assert sol_mf.l2_error(exact_u) < 1e-11

    # MPC-coupled two-component 3D tet+hex: tie facing interface planes with u_right = u_left + jump.
    # Use a zero-x-flux field so the quad-vs-2-tri facing planes are flux-balanced, verifying machine-precision
    # accuracy on both blocks simultaneously under MultiPointConstraint + top-level JIT.
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    jump = 0.35
    if degree == 1:
        u_mpc_base = lambda x: 0.9 - 0.8 * x[:, 1] + 0.5 * x[:, 2]
        body_mpc = 0.0
    else:
        u_mpc_base = lambda x: (
            0.3 - 0.5 * x[:, 1] + 0.4 * x[:, 2]
            - 0.6 * x[:, 1] ** 2 + 0.7 * x[:, 2] ** 2 - 0.2 * x[:, 1] * x[:, 2]
        )
        # -laplacian(u_mpc_base) = -(-1.2 + 1.4) = -0.2
        body_mpc = -0.2
    u_mpc_exact = lambda x: u_mpc_base(x) + jnp.where(x[:, 0] > 0.5, jump, 0.0)

    # Only the strictly interior nodes of the two facing planes (0 < y < 1 and 0 < z < 1) are free
    # from exterior Dirichlet BCs; all exterior cube faces (x=0, x=1, y=0, y=1, z=0, z=1) keep Dirichlet.
    on_ext_face = (
        (verts[:, 0] < 1e-12)
        | (verts[:, 0] > 1.0 - 1e-12)
        | (verts[:, 1] < 1e-12)
        | (verts[:, 1] > 1.0 - 1e-12)
        | (verts[:, 2] < 1e-12)
        | (verts[:, 2] > 1.0 - 1e-12)
    )
    ext_nodes = np.flatnonzero(on_ext_face).astype(np.int32)
    ext_vals = np.asarray(u_mpc_exact(jnp.asarray(verts[ext_nodes])), dtype=np.float64)
    inner_mask = ~on_ext_face[left_iface]
    assert np.any(inner_mask), "Expected strictly interior interface nodes for MPC coupling."
    mpcs = [
        MultiPointConstraint(
            dependent_dof=int(r_n),
            independent_dofs=(int(l_n),),
            weights=(1.0,),
            offset=jump,
        )
        for l_n, r_n in zip(left_iface[inner_mask], right_iface[inner_mask])
    ]
    prob_mpc = Problem(
        space,
        phys,
        dirichlet_bcs=[DirichletBC(ext_nodes, ext_vals)],
        body_force=body_mpc,
        constraints=mpcs,
    )
    sol_mpc = jax.jit(lambda: prob_mpc.solve(cfg_csr))()
    assert sol_mpc.l2_error(u_mpc_exact) < 1e-11
    u_mpc_arr = np.asarray(sol_mpc.u_flat)
    np.testing.assert_allclose(u_mpc_arr[right_iface], u_mpc_arr[left_iface] + jump, atol=1e-11)

    # PeriodicBC along y on the 3D mixed tet+hex mesh (both blocks share exact y=0 / y=1 nodes).
    per_y = PeriodicBC.from_matching_boundaries(
        mesh,
        lambda x: x[:, 1] < 1e-12,
        lambda x: x[:, 1] > 1.0 - 1e-12,
        shift=[0.0, 1.0, 0.0],
    )
    prob_per = Problem(
        space,
        phys,
        dirichlet_bcs=[DirichletBC.from_predicate(mesh, lambda x: x[:, 2] < 1e-12, 0.0)],
        body_force=1.0,
        constraints=[per_y],
    )
    sol_per = jax.jit(lambda: prob_per.solve(cfg_csr))()
    u_per = np.asarray(sol_per.u_flat)
    np.testing.assert_allclose(u_per[per_y.slave_nodes], u_per[per_y.master_nodes], atol=1e-11)

    # Differentiable 3D mixed solve (jax.grad & jax.jacfwd vs central FD).
    prob_ad = Problem(
        space,
        phys,
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, 0.0)],
        body_force=1.0,
    )

    def loss_k(k_val: jax.Array) -> jax.Array:
        s = prob_ad.solve(cfg_csr, params=k_val)
        return 0.5 * jnp.sum(s.u_flat ** 2)

    k0 = jnp.asarray(2.0, dtype=jnp.float64)
    # Since u ~ 1/k, 0.5*sum(u^2) ~ C/k^2 -> d/dk = -2 * loss / k.
    expected_dk = -2.0 * float(loss_k(k0)) / float(k0)
    dk_rev = float(jax.jit(jax.grad(loss_k))(k0))
    dk_fwd = float(jax.jit(jax.jacfwd(loss_k))(k0))
    np.testing.assert_allclose(dk_rev, expected_dk, rtol=1e-8)
    np.testing.assert_allclose(dk_fwd, expected_dk, rtol=1e-8)


def test_mixed_3d_conforming_two_block_nonlinear_hyperelasticity():
    mesh, _, _ = _make_two_component_mixed_tet_hex(1, 2, 2, degree=1)
    space = FunctionSpace(mesh, n_components=3)
    phys = Hyperelasticity(E=120.0, nu=0.28, dim=3)
    # Linear displacement field on each component -> exact equilibrium for Neo-Hookean.
    lin_u = lambda x: jnp.stack([0.05 * x[:, 0], -0.02 * x[:, 1], 0.01 * x[:, 2]], axis=1)
    prob = Problem(space, phys, dirichlet_bcs=[DirichletBC.on_boundary(mesh, lin_u)])
    cfg = SolverConfig(method="cg", preconditioner="chebyshev", rtol=1e-11, atol=1e-13)

    sol = jax.jit(lambda: prob.solve(cfg))()
    assert bool(sol.solver_info.converged)
    assert sol.l2_error(lin_u) < 1e-11

    prob_bf = Problem(
        space,
        phys,
        dirichlet_bcs=[DirichletBC.from_predicate(mesh, lambda x: x[:, 2] < 1e-12, [0.0, 0.0, 0.0])],
        body_force=[0.0, 0.0, 2.0],
    )

    def obj_E(E_val: jax.Array) -> jax.Array:
        s = prob_bf.solve(cfg, params={"E": E_val, "nu": jnp.asarray(0.28, dtype=jnp.float64)})
        return 0.5 * jnp.sum(s.u_flat ** 2)

    E0 = jnp.asarray(120.0, dtype=jnp.float64)
    g_rev = float(jax.jit(jax.grad(obj_E))(E0))
    g_fd = float(_central_fd_grad(obj_E, E0, eps=1e-2))
    np.testing.assert_allclose(g_rev, g_fd, rtol=1e-5, atol=1e-7)


def test_mixed_3d_stitched_box_tet_hex_patch_measure_and_convergence():
    """Stitched box_mixed_tet_hex (deg 1 & 2): exact measures, patch tests, and smooth refinement."""
    # Degree 1: exact volume, boundary measure, and all-Dirichlet linear patch test.
    mesh1 = box_mixed_tet_hex(2, 2, 2, degree=1)
    space1 = FunctionSpace(mesh1, n_components=1)
    vol1 = sum(float(jnp.sum(b.geometry.JxW)) for b in space1.batches)
    np.testing.assert_allclose(vol1, 1.0, atol=1e-13)
    # Boundary measure via constant-1 Neumann load integral on exterior boundary.
    nbc_area = NeumannBC.on_boundary(mesh1, lambda x: np.ones(x.shape[0], dtype=bool), 1.0)
    area1 = float(jnp.sum(fx.fem.assemble_external_load(space1, neumann_bcs=[nbc_area])))
    np.testing.assert_allclose(area1, 6.0, atol=1e-13)

    lin_u = lambda x: 1.2 + 0.7 * x[:, 0] - 0.4 * x[:, 1] + 0.9 * x[:, 2]
    phys = HeatDiffusion(conductivity=1.0, dim=3)
    prob1 = Problem(space1, phys, dirichlet_bcs=[DirichletBC.on_boundary(mesh1, lin_u)])
    for op in ("csr", "matrix_free"):
        sol1 = jax.jit(
            lambda: prob1.solve(SolverConfig(method="cg", preconditioner="jacobi", operator=op, rtol=1e-12))
        )()
        assert sol1.l2_error(lin_u) < 1e-11

    # Degree 2: exact zero-normal-flux quadratic patch test u(x,y,z) = (x - 0.5)^2 + 0.7*y^2 - 0.4*z^2 + 0.5*y*z.
    mesh2 = box_mixed_tet_hex(2, 2, 2, degree=2)
    space2 = FunctionSpace(mesh2, n_components=1)
    vol2 = sum(float(jnp.sum(b.geometry.JxW)) for b in space2.batches)
    np.testing.assert_allclose(vol2, 1.0, atol=1e-13)

    quad_u = lambda x: (x[:, 0] - 0.5) ** 2 + 0.7 * x[:, 1] ** 2 - 0.4 * x[:, 2] ** 2 + 0.5 * x[:, 1] * x[:, 2]
    # -laplacian(u) = -(2.0 + 1.4 - 0.8) = -2.6
    prob2 = Problem(
        space2,
        phys,
        dirichlet_bcs=[DirichletBC.on_boundary(mesh2, quad_u)],
        body_force=-2.6,
    )
    sol2 = jax.jit(lambda: prob2.solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12)))()
    assert sol2.l2_error(quad_u) < 1e-11

    # Mesh-refinement convergence on smooth 3D PDE.
    exact_s = lambda x: jnp.sin(jnp.pi * x[:, 0]) * jnp.sin(jnp.pi * x[:, 1]) * jnp.sin(jnp.pi * x[:, 2])
    rhs_s = lambda x: 3.0 * (jnp.pi ** 2) * exact_s(x)
    errs = []
    for n in (2, 4):
        m = box_mixed_tet_hex(n, n, n, degree=1)
        p = Problem(
            FunctionSpace(m, n_components=1),
            phys,
            dirichlet_bcs=[DirichletBC.on_boundary(m, 0.0)],
            body_force=rhs_s,
        )
        s = jax.jit(lambda: p.solve(SolverConfig(method="cg", preconditioner="chebyshev", rtol=1e-11)))()
        errs.append(s.l2_error(exact_s))
    assert errs[1] < errs[0] * 0.4, f"Expected clear L2 reduction under refinement, got {errs}"


# ---------------------------------------------------------------------------
# 3. Top-Level JIT Problem.solve() Across All Paths
# ---------------------------------------------------------------------------


def test_top_level_jit_problem_solve_linear_mf_newton_picard_stateful():
    mesh = rectangle_quad(6, 5)

    # (a) Linear CSR + Linear Matrix-Free + 0-arg JIT
    space_s = FunctionSpace(mesh, n_components=1)
    phys_h = HeatDiffusion(conductivity=2.0, dim=2)
    prob_h = Problem(
        space_s,
        phys_h,
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, lambda x: x[:, 0] + 2.0 * x[:, 1])],
        body_force=3.0,
    )
    for op, prec in (("csr", "chebyshev"), ("matrix_free", "jacobi")):
        cfg = SolverConfig(method="cg", preconditioner=prec, operator=op, rtol=1e-12, atol=1e-14)
        eager = prob_h.solve(cfg)
        traces = [0]

        @jax.jit
        def _jit_solve(scale: jax.Array) -> Solution:
            traces[0] += 1
            return prob_h.solve(cfg, load_scale=scale)

        traced1 = _jit_solve(jnp.asarray(1.0, dtype=jnp.float64))
        traced2 = _jit_solve(jnp.asarray(2.0, dtype=jnp.float64))
        assert traces[0] == 1
        np.testing.assert_allclose(np.asarray(traced1.u_flat), np.asarray(eager.u_flat), rtol=1e-10, atol=1e-11)
        assert np.linalg.norm(np.asarray(traced2.u_flat - traced1.u_flat)) > 1e-4

        # 0-arg JIT (ambient trace detection)
        zero_arg_sol = jax.jit(lambda: prob_h.solve(cfg))()
        np.testing.assert_allclose(np.asarray(zero_arg_sol.u_flat), np.asarray(eager.u_flat), rtol=1e-10, atol=1e-11)

    # (b) Nonlinear Newton & Picard
    space_v = FunctionSpace(mesh, n_components=2)
    phys_nl = Hyperelasticity(E=100.0, nu=0.3, dim=2)
    bcs_v = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, [0.0, 0.0]),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [0.06, 0.01]),
    ]
    prob_nl = Problem(space_v, phys_nl, dirichlet_bcs=bcs_v)
    for nl_method in ("newton", "picard"):
        cfg_nl = SolverConfig(
            method="cg",
            preconditioner="chebyshev",
            nonlinear_method=nl_method,
            rtol=1e-11,
            atol=1e-13,
            nonlinear_rtol=1e-10,
            nonlinear_atol=1e-11,
        )
        eager_nl = prob_nl.solve(cfg_nl)
        traces_nl = [0]

        @jax.jit
        def _jit_nl(E_val: jax.Array) -> Solution:
            traces_nl[0] += 1
            return prob_nl.solve(cfg_nl, params={"E": E_val, "nu": jnp.asarray(0.3, dtype=jnp.float64)})

        s1 = _jit_nl(jnp.asarray(100.0, dtype=jnp.float64))
        s2 = _jit_nl(jnp.asarray(120.0, dtype=jnp.float64))
        assert traces_nl[0] == 1
        assert bool(s1.solver_info.converged) and bool(s2.solver_info.converged)
        np.testing.assert_allclose(np.asarray(s1.u_flat), np.asarray(eager_nl.u_flat), rtol=1e-10, atol=1e-11)

    # (c) Stateful solve under top-level JIT
    phys_pl = _make_plasticity_2d()
    bcs_pl = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
        DirichletBC.from_predicate(mesh, lambda x: (x[:, 0] < 1e-12) & (x[:, 1] < 1e-12), 0.0, component=1),
    ]
    nbcs_pl = [NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [1.4, 0.0])]
    prob_pl = Problem(space_v, phys_pl, dirichlet_bcs=bcs_pl, neumann_bcs=nbcs_pl)
    cfg_pl = SolverConfig(method="cg", preconditioner="chebyshev", rtol=1e-11, atol=1e-13)
    eager_pl = prob_pl.solve(cfg_pl)
    traces_pl = [0]

    @jax.jit
    def _jit_pl(st_in, scale):
        traces_pl[0] += 1
        return prob_pl.solve(cfg_pl, state=st_in, load_scale=scale)

    st0 = prob_pl.init_state()
    tr_pl1 = _jit_pl(st0, jnp.asarray(1.0, dtype=jnp.float64))
    tr_pl2 = _jit_pl(tr_pl1.state, jnp.asarray(1.1, dtype=jnp.float64))
    assert traces_pl[0] == 1
    np.testing.assert_allclose(np.asarray(tr_pl1.u_flat), np.asarray(eager_pl.u_flat), rtol=1e-10, atol=1e-11)
    assert float(jnp.max(tr_pl2.state["epbar"])) >= float(jnp.max(tr_pl1.state["epbar"]))


# ---------------------------------------------------------------------------
# 4. Top-Level JIT Problem.solve_load_steps() (single scan trace)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["linear", "nonlinear", "stateful"])
def test_top_level_jit_solve_load_steps_single_trace_and_accuracy(
    kind: str, monkeypatch: pytest.MonkeyPatch
):
    mesh = rectangle_quad(4, 3)
    scales = [0.25, 0.5, 0.75, 1.0, 1.25]
    cfg = SolverConfig(method="cg", preconditioner="chebyshev", rtol=1e-12, atol=1e-14)

    if kind == "linear":
        space = FunctionSpace(mesh, n_components=1)
        prob = Problem(
            space,
            HeatDiffusion(conductivity=1.5, dim=2),
            dirichlet_bcs=[DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0)],
            neumann_bcs=[NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, 2.0)],
            body_force=1.0,
        )
    elif kind == "nonlinear":
        space = FunctionSpace(mesh, n_components=2)
        prob = Problem(
            space,
            Hyperelasticity(E=100.0, nu=0.3, dim=2),
            dirichlet_bcs=[DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, [0.0, 0.0])],
            neumann_bcs=[NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [4.0, 0.5])],
        )
    else:
        space = FunctionSpace(mesh, n_components=2)
        prob = Problem(
            space,
            _make_plasticity_2d(),
            dirichlet_bcs=[
                DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
                DirichletBC.from_predicate(
                    mesh, lambda x: (x[:, 0] < 1e-12) & (x[:, 1] < 1e-12), 0.0, component=1
                ),
            ],
            neumann_bcs=[NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [1.2, 0.0])],
        )

    # Step-by-step reference using individual eager prob.solve() calls.
    ref_u = []
    ref_st = prob.init_state()
    cur_u0 = None
    for s in scales:
        sol_ref = prob.solve(cfg, load_scale=s, state=ref_st, u0=cur_u0)
        ref_u.append(np.asarray(sol_ref.u_flat))
        cur_u0 = sol_ref.u_flat
        ref_st = sol_ref.state

    # Spy on _solve_core to confirm lax.scan traces the step body EXACTLY ONCE across N=5 steps!
    core_traces = [0]
    orig_solve_core = prob._solve_core

    def _counting_solve_core(*args, **kwargs):
        core_traces[0] += 1
        return orig_solve_core(*args, **kwargs)

    monkeypatch.setattr(prob, "_solve_core", _counting_solve_core)

    outer_traces = [0]

    @jax.jit
    def _jit_steps(scales_arr: jax.Array) -> LoadStepSolutions:
        outer_traces[0] += 1
        return prob.solve_load_steps(scales_arr, cfg)

    sols1 = _jit_steps(jnp.asarray(scales, dtype=jnp.float64))
    sols2 = _jit_steps(jnp.asarray([0.2, 0.4, 0.6, 0.8, 1.0], dtype=jnp.float64))

    assert outer_traces[0] == 1
    assert core_traces[0] == 1, f"Expected lax.scan to trace _solve_core once for 5 steps, got {core_traces[0]}"
    assert isinstance(sols1, LoadStepSolutions)
    assert len(sols1) == len(scales)
    assert sols1.u.shape == (len(scales), space.n_nodes, space.n_components)
    assert len(sols1[1:4]) == 3

    for i, u_ref in enumerate(ref_u):
        np.testing.assert_allclose(np.asarray(sols1[i].u_flat), u_ref, rtol=1e-10, atol=1e-11)
    if kind == "stateful":
        np.testing.assert_allclose(
            np.asarray(sols1[-1].state["epbar"]), np.asarray(ref_st["epbar"]), rtol=1e-10, atol=1e-11
        )
    assert not np.allclose(np.asarray(sols2[-1].u_flat), np.asarray(sols1[-1].u_flat))


# ---------------------------------------------------------------------------
# 5. Dynamic vertices, dirichlet_values, and neumann_values under top-level JIT
# ---------------------------------------------------------------------------


def test_dynamic_vertices_dirichlet_neumann_top_level_jit_and_grad():
    mesh0 = rectangle_mixed_tri_quad(4, 3, degree=1)
    space0 = FunctionSpace(mesh0, n_components=1)
    phys = HeatDiffusion(conductivity=1.5, dim=2)
    left_pred = lambda x: x[:, 0] < 1e-12
    right_pred = lambda x: x[:, 0] > 1.0 - 1e-12
    bcs0 = [DirichletBC.from_predicate(mesh0, left_pred, 0.5)]
    nbcs0 = [NeumannBC.on_boundary(mesh0, right_pred, 1.0)]
    prob = Problem(space0, phys, dirichlet_bcs=bcs0, neumann_bcs=nbcs0, body_force=0.4)
    cfg = SolverConfig(method="cg", preconditioner="chebyshev", rtol=1e-12, atol=1e-14)

    traces = [0]

    @jax.jit
    def solve_dyn(verts: jax.Array, d_val: jax.Array, n_val: jax.Array) -> Solution:
        traces[0] += 1
        return prob.solve(cfg, vertices=verts, dirichlet_values=(d_val,), neumann_values=(n_val,))

    v0 = jnp.asarray(mesh0.vertices, dtype=jnp.float64)
    # Perturb vertices (stretch x by 1.35, shear y slightly) and change BC values.
    v1 = jnp.stack([1.35 * v0[:, 0], v0[:, 1] + 0.12 * v0[:, 0] * v0[:, 1]], axis=1)
    v2 = jnp.stack([0.85 * v0[:, 0], 1.15 * v0[:, 1]], axis=1)

    sol1 = solve_dyn(v1, jnp.asarray(2.25, dtype=jnp.float64), jnp.asarray(-1.7, dtype=jnp.float64))
    sol2 = solve_dyn(v2, jnp.asarray(-0.8, dtype=jnp.float64), jnp.asarray(3.1, dtype=jnp.float64))
    assert traces[0] == 1

    # Fresh reference Problem constructed directly on the updated mesh & BCs.
    for v_ref, d_ref, n_ref, sol_dyn in (
        (v1, 2.25, -1.7, sol1),
        (v2, -0.8, 3.1, sol2),
    ):
        mesh_ref = Mesh.from_blocks(np.asarray(v_ref), mesh0.cell_blocks)
        space_ref = FunctionSpace(mesh_ref, n_components=1)
        # Same node/facet indices as original mesh (just moved coordinates).
        dbc_ref = [DirichletBC(bcs0[0].nodes, d_ref)]
        nbc_ref = [NeumannBC(kind="boundary", value=n_ref, facet_blocks=nbcs0[0].facet_blocks)]
        prob_ref = Problem(space_ref, phys, dirichlet_bcs=dbc_ref, neumann_bcs=nbc_ref, body_force=0.4)
        sol_ref = prob_ref.solve(cfg)
        np.testing.assert_allclose(np.asarray(sol_dyn.u_flat), np.asarray(sol_ref.u_flat), rtol=1e-10, atol=1e-11)

    # Verify jax.grad wrt vertices (shape parameters), dirichlet_values, and neumann_values vs central FD.
    def scalar_loss(theta: jax.Array) -> jax.Array:
        sx, sy, d_v, n_v = theta[0], theta[1], theta[2], theta[3]
        verts_t = jnp.stack([sx * v0[:, 0], sy * v0[:, 1]], axis=1)
        s = prob.solve(cfg, vertices=verts_t, dirichlet_values=(d_v,), neumann_values=(n_v,))
        return 0.5 * jnp.sum(s.u_flat ** 2)

    theta0 = jnp.asarray([1.15, 0.92, 1.4, -0.9], dtype=jnp.float64)
    g_ad = np.asarray(jax.jit(jax.grad(scalar_loss))(theta0))
    g_fd = _central_fd_grad(scalar_loss, theta0, eps=1e-6)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-8)

    # Also verify dynamic inputs inside solve_load_steps() under top-level JIT.
    @jax.jit
    def steps_dyn(verts: jax.Array, d_val: jax.Array, n_val: jax.Array) -> LoadStepSolutions:
        return prob.solve_load_steps(
            jnp.asarray([0.5, 1.0], dtype=jnp.float64),
            cfg,
            vertices=verts,
            dirichlet_values=(d_val,),
            neumann_values=(n_val,),
        )

    ls_sol = steps_dyn(v1, jnp.asarray(2.25, dtype=jnp.float64), jnp.asarray(-1.7, dtype=jnp.float64))
    np.testing.assert_allclose(np.asarray(ls_sol[-1].u_flat), np.asarray(sol1.u_flat), rtol=1e-10, atol=1e-11)


# ---------------------------------------------------------------------------
# 6. Constrained Solves Under Top-Level JIT (Zero SciPy, Zero O(N^2) Dense)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("constraint_kind", ["periodic", "mpc"])
def test_constrained_solves_top_level_jit_sparse_only(
    constraint_kind: str, monkeypatch: pytest.MonkeyPatch
):
    mesh = rectangle_quad(6, 5)
    space = FunctionSpace(mesh, n_components=1)
    phys = HeatDiffusion(conductivity=1.0, dim=2)
    if constraint_kind == "periodic":
        # Linear y-variation matches PeriodicBC offset=0.1 consistently at corners (0,0)/(0,1) & (1,0)/(1,1).
        bcs = [
            DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, lambda x: 0.25 + 0.1 * x[:, 1]),
            DirichletBC.from_predicate(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, lambda x: 1.25 + 0.1 * x[:, 1]),
        ]
        constraints = [
            PeriodicBC.from_matching_boundaries(
                mesh,
                lambda x: x[:, 1] < 1e-12,
                lambda x: x[:, 1] > 1.0 - 1e-12,
                shift=[0.0, 1.0],
                offset=0.1,
            )
        ]
    else:
        bcs = [
            DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.25),
            DirichletBC.from_predicate(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, 1.25),
        ]
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        # Tie an interior node to weighted average of two neighboring interior nodes.
        interior = np.flatnonzero(
            (verts[:, 0] > 0.2) & (verts[:, 0] < 0.8) & (verts[:, 1] > 0.2) & (verts[:, 1] < 0.8)
        )
        constraints = [
            MultiPointConstraint(
                dependent_dof=int(interior[0]),
                independent_dofs=(int(interior[1]), int(interior[2])),
                weights=(0.6, 0.4),
                offset=0.05,
            )
        ]

    prob = Problem(space, phys, dirichlet_bcs=bcs, body_force=2.0, constraints=constraints)
    cs = prob.constraint_system
    assert cs is not None
    # Reference solution via SciPy sparse T^T K T (computed BEFORE monkeypatching).
    K_full = fx.fem.assemble_tangent_csr(space, phys, None, phys.default_params())
    K_red_ref = (cs.T_T_scipy @ (K_full.to_scipy_csr() @ cs.T_scipy)).toarray()
    rhs_ref = cs.T_T_scipy @ (np.asarray(prob.external_load) - K_full.to_scipy_csr() @ np.asarray(cs.g))
    u_red_ref = np.linalg.solve(K_red_ref, rhs_ref)
    u_ref = cs.T_scipy @ u_red_ref + np.asarray(cs.g)

    # Pre-warm static symbolic plans outside monkeypatch (they never call to_scipy_csr/todense anyway,
    # and we verify inside monkeypatch too!).
    def _forbid_scipy(*args, **kwargs):
        raise AssertionError("CSRMatrix.to_scipy_csr MUST NOT be called during constrained solves!")

    orig_todense = CSRMatrix.todense
    forbid_all_dense = [False]

    def _guarded_todense(self, *args, **kwargs):
        if self is cs.T or self is cs.T_transpose:
            raise AssertionError("Dense cs.T.todense() O(N^2) reduction is FORBIDDEN!")
        if self.shape == (space.n_dofs, space.n_dofs):
            raise AssertionError("Dense K_raw.todense() O(N^2) materialization is FORBIDDEN!")
        if forbid_all_dense[0]:
            raise AssertionError("CSRMatrix.todense() is FORBIDDEN on iterative constrained paths!")
        return orig_todense(self, *args, **kwargs)

    monkeypatch.setattr(CSRMatrix, "to_scipy_csr", _forbid_scipy)
    monkeypatch.setattr(CSRMatrix, "todense", _guarded_todense)

    solver_cases = [
        ("direct", "none", "csr", False),
        ("cg", "none", "csr", True),
        ("cg", "jacobi", "csr", True),
        ("cg", "chebyshev", "csr", True),
        ("cg", "amg", "csr", True),
        ("cg", "none", "matrix_free", True),
        ("cg", "jacobi", "matrix_free", True),
        ("cg", "chebyshev", "matrix_free", True),
    ]
    for method, prec, op, forbid_dense in solver_cases:
        forbid_all_dense[0] = forbid_dense
        cfg = SolverConfig(method=method, preconditioner=prec, operator=op, rtol=1e-12, atol=1e-14)
        traces = [0]

        @jax.jit
        def _run_case(k_val: jax.Array) -> Solution:
            traces[0] += 1
            return prob.solve(cfg, params=k_val, load_scale=k_val)

        sol1 = _run_case(jnp.asarray(1.0, dtype=jnp.float64))
        sol2 = _run_case(jnp.asarray(1.8, dtype=jnp.float64))
        assert traces[0] == 1, f"Retraced for {(method, prec, op)}"
        if prec == "amg":
            assert sol1.solver_info.preconditioner == "amg"
        np.testing.assert_allclose(np.asarray(sol1.u_flat), u_ref, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(np.asarray(sol2.u_flat), u_ref, rtol=1e-10, atol=1e-11)

    # Also test dynamic dirichlet_values under constrained PeriodicBC/MPC inside @jax.jit!
    forbid_all_dense[0] = True
    cfg_jac = SolverConfig(method="cg", preconditioner="jacobi", operator="csr", rtol=1e-12, atol=1e-14)
    if constraint_kind == "periodic":
        y_left = jnp.asarray(mesh.vertices[bcs[0].nodes, 1], dtype=jnp.float64)
        sol_dyn_d = jax.jit(
            lambda d0: prob.solve(cfg_jac, dirichlet_values=(d0 + 0.1 * y_left, None))
        )(jnp.asarray(0.25, dtype=jnp.float64))
    else:
        sol_dyn_d = jax.jit(
            lambda d0: prob.solve(cfg_jac, dirichlet_values=(d0, None))
        )(jnp.asarray(0.25, dtype=jnp.float64))
    np.testing.assert_allclose(np.asarray(sol_dyn_d.u_flat), u_ref, rtol=1e-10, atol=1e-11)


# ---------------------------------------------------------------------------
# 7. Top-Level JIT AMG: Linear, Nonlinear Newton, AD, differentiable_solve/step, Cache Invalidation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_comp", [1, 2])
def test_top_level_jit_amg_linear_and_ad(n_comp: int, monkeypatch: pytest.MonkeyPatch):
    mesh = rectangle_quad(10, 10)
    space = FunctionSpace(mesh, n_components=n_comp)
    if n_comp == 1:
        phys = HeatDiffusion(conductivity=2.0, dim=2)
        bcs = [DirichletBC.on_boundary(mesh, 0.0)]
        bf = lambda x: jnp.sin(jnp.pi * x[:, 0]) * jnp.sin(jnp.pi * x[:, 1])
        p0 = jnp.asarray(2.0, dtype=jnp.float64)
        make_params = lambda v: v
    else:
        phys = LinearElasticity(E=100.0, nu=0.3, dim=2)
        bcs = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, [0.0, 0.0])]
        bf = [0.0, -5.0]
        p0 = jnp.asarray(100.0, dtype=jnp.float64)
        make_params = lambda v: {"E": v, "nu": jnp.asarray(0.3, dtype=jnp.float64)}

    prob = Problem(space, phys, dirichlet_bcs=bcs, body_force=bf)
    cfg_dir = SolverConfig(method="direct")
    cfg_amg = SolverConfig(method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13)
    sol_ref = prob.solve(cfg_dir)

    # Forbid silent fallback to Chebyshev or BlockJacobi!
    def _forbid_fallback(*args, **kwargs):
        raise AssertionError("Silent AMG downgrade detected!")

    monkeypatch.setattr(ChebyshevPreconditioner, "from_csr", _forbid_fallback)
    monkeypatch.setattr(BlockJacobiPreconditioner, "from_csr", _forbid_fallback)

    traces = [0]

    @jax.jit
    def solve_amg(val: jax.Array) -> Solution:
        traces[0] += 1
        return prob.solve(cfg_amg, params=make_params(val))

    sol1 = solve_amg(p0)
    sol2 = solve_amg(p0 * 1.5)
    assert traces[0] == 1
    assert sol1.solver_info.preconditioner == "amg"
    assert sol2.solver_info.preconditioner == "amg"
    assert bool(sol1.solver_info.converged)
    np.testing.assert_allclose(np.asarray(sol1.u_flat), np.asarray(sol_ref.u_flat), rtol=1e-9, atol=1e-10)

    # jax.grad & jax.jacfwd through top-level JIT AMG solve vs central FD
    def loss_fn(val: jax.Array) -> jax.Array:
        s = prob.solve(cfg_amg, params=make_params(val))
        return 0.5 * jnp.sum(s.u_flat ** 2)

    g_rev = float(jax.jit(jax.grad(loss_fn))(p0))
    g_fwd = float(jax.jit(jax.jacfwd(loss_fn))(p0))
    g_fd = float(_central_fd_grad(loss_fn, p0, eps=1e-4 * float(p0)))
    np.testing.assert_allclose(g_rev, g_fd, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(g_fwd, g_fd, rtol=1e-6, atol=1e-8)

    # differentiable_solve() with AMG (zero downgrade)
    diff_amg = prob.differentiable_solve(cfg_amg, wrt="physics")
    u_diff = diff_amg(make_params(p0))
    np.testing.assert_allclose(np.asarray(u_diff), np.asarray(sol_ref.u_flat), rtol=1e-9, atol=1e-10)
    g_diff_rev = float(jax.grad(lambda v: 0.5 * jnp.sum(diff_amg(make_params(v)) ** 2))(p0))
    g_diff_fwd = float(jax.jacfwd(lambda v: 0.5 * jnp.sum(diff_amg(make_params(v)) ** 2))(p0))
    np.testing.assert_allclose(g_diff_rev, g_fd, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(g_diff_fwd, g_fd, rtol=1e-6, atol=1e-8)


def test_top_level_jit_amg_nonlinear_newton_and_differentiable_step(monkeypatch: pytest.MonkeyPatch):
    mesh = rectangle_quad(8, 6)
    space = FunctionSpace(mesh, n_components=2)
    phys = Hyperelasticity(E=100.0, nu=0.3, dim=2)
    bcs = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, [0.0, 0.0]),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [0.05, 0.01]),
    ]
    prob = Problem(space, phys, dirichlet_bcs=bcs, body_force=[0.0, -2.0])
    cfg_dir = SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-12)
    cfg_amg = SolverConfig(
        method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
    )
    sol_ref = prob.solve(cfg_dir)

    # Spy on AMGSymbolicHierarchy.build_amg & SmoothedAggregationAMG.apply, and forbid silent downgrade.
    amg_builds = [0]
    amg_applies = [0]
    orig_build = AMGSymbolicHierarchy.build_amg
    orig_apply = SmoothedAggregationAMG.apply

    def _spy_build(self, *args, **kwargs):
        amg_builds[0] += 1
        return orig_build(self, *args, **kwargs)

    def _spy_apply(self, *args, **kwargs):
        amg_applies[0] += 1
        return orig_apply(self, *args, **kwargs)

    def _forbid_fallback(*args, **kwargs):
        raise AssertionError("Silent AMG downgrade detected during nonlinear Newton solve!")

    monkeypatch.setattr(AMGSymbolicHierarchy, "build_amg", _spy_build)
    monkeypatch.setattr(SmoothedAggregationAMG, "apply", _spy_apply)
    monkeypatch.setattr(ChebyshevPreconditioner, "from_csr", _forbid_fallback)
    monkeypatch.setattr(BlockJacobiPreconditioner, "from_csr", _forbid_fallback)

    traces = [0]

    @jax.jit
    def solve_nl_amg(E_val: jax.Array) -> Solution:
        traces[0] += 1
        return prob.solve(cfg_amg, params={"E": E_val, "nu": jnp.asarray(0.3, dtype=jnp.float64)})

    E0 = jnp.asarray(100.0, dtype=jnp.float64)
    sol1 = solve_nl_amg(E0)
    sol2 = solve_nl_amg(jnp.asarray(130.0, dtype=jnp.float64))
    assert traces[0] == 1
    assert amg_builds[0] >= 1 and amg_applies[0] >= 1
    assert bool(sol1.solver_info.converged) and bool(sol2.solver_info.converged)
    np.testing.assert_allclose(np.asarray(sol1.u_flat), np.asarray(sol_ref.u_flat), rtol=1e-9, atol=1e-10)

    # jax.grad & jax.jacfwd through nonlinear Newton + AMG vs central FD
    def nl_loss(E_val: jax.Array) -> jax.Array:
        s = prob.solve(cfg_amg, params={"E": E_val, "nu": jnp.asarray(0.3, dtype=jnp.float64)})
        return 0.5 * jnp.sum(s.u_flat ** 2)

    g_rev = float(jax.jit(jax.grad(nl_loss))(E0))
    g_fwd = float(jax.jit(jax.jacfwd(nl_loss))(E0))
    g_fd = float(_central_fd_grad(nl_loss, E0, eps=1e-2))
    np.testing.assert_allclose(g_rev, g_fd, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(g_fwd, g_fd, rtol=1e-5, atol=1e-7)

    # differentiable_step() with AMG on stateful plasticity
    phys_pl = _make_plasticity_2d()
    bcs_pl = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
        DirichletBC.from_predicate(
            mesh, lambda x: (x[:, 0] < 1e-12) & (x[:, 1] < 1e-12), 0.0, component=1
        ),
    ]
    nbcs_pl = [NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [1.3, 0.0])]
    prob_pl = Problem(space, phys_pl, dirichlet_bcs=bcs_pl, neumann_bcs=nbcs_pl)

    amg_builds_before = amg_builds[0]
    step_amg = prob_pl.differentiable_step(cfg_amg)
    step_dir = prob_pl.differentiable_step(cfg_dir)

    p_pl = phys_pl.default_params()
    st0 = prob_pl.init_state()
    u_amg_1, st_amg_1 = step_amg(p_pl, st0, 0.7)
    u_amg_2, _ = step_amg(p_pl, st_amg_1, 1.0, u_amg_1)
    u_dir_1, st_dir_1 = step_dir(p_pl, st0, 0.7)
    u_dir_2, _ = step_dir(p_pl, st_dir_1, 1.0, u_dir_1)

    assert amg_builds[0] > amg_builds_before
    np.testing.assert_allclose(np.asarray(u_amg_2), np.asarray(u_dir_2), rtol=1e-9, atol=1e-10)

    def step_loss(H_val: jax.Array) -> jax.Array:
        p_mod = dict(p_pl)
        p_mod["H_iso"] = H_val
        u1, s1 = step_amg(p_mod, st0, 0.7)
        u2, _ = step_amg(p_mod, s1, 1.0, u1)
        return 0.5 * jnp.sum(u2 ** 2)

    H0 = jnp.asarray(10.0, dtype=jnp.float64)
    g_step_rev = float(jax.grad(step_loss)(H0))
    g_step_fd = float(_central_fd_grad(step_loss, H0, eps=1e-3))
    np.testing.assert_allclose(g_step_rev, g_step_fd, rtol=1e-5, atol=1e-7)


def test_amg_hierarchy_and_constraint_plan_invalidation_on_update_bcs_and_rebuild():
    mesh = rectangle_quad(6, 6)
    space = FunctionSpace(mesh, n_components=1)
    phys = HeatDiffusion(conductivity=1.0, dim=2)
    dbc1 = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0)]
    prob = Problem(space, phys, dirichlet_bcs=dbc1, body_force=1.0)
    cfg_amg = SolverConfig(method="cg", preconditioner="amg", rtol=1e-12, atol=1e-14)
    cfg_dir = SolverConfig(method="direct")

    sol1 = prob.solve(cfg_amg)
    assert sol1.solver_info.preconditioner == "amg"
    assert False in prob._amg_hierarchy_cache
    hier1 = prob._amg_hierarchy_cache[False]

    # Updating Dirichlet mask MUST invalidate _amg_hierarchy_cache!
    dbc2 = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, 2.0),
    ]
    prob.update_bcs(dirichlet_bcs=dbc2)
    assert len(prob._amg_hierarchy_cache) == 0

    sol2_amg = jax.jit(lambda: prob.solve(cfg_amg))()
    sol2_dir = prob.solve(cfg_dir)
    assert sol2_amg.solver_info.preconditioner == "amg"
    np.testing.assert_allclose(np.asarray(sol2_amg.u_flat), np.asarray(sol2_dir.u_flat), rtol=1e-9, atol=1e-10)

    # Eager solve populates new hierarchy; rebuild_sparsity() MUST clear it too.
    _ = prob.solve(cfg_amg)
    assert False in prob._amg_hierarchy_cache
    assert prob._amg_hierarchy_cache[False] is not hier1
    prob.rebuild_sparsity()
    assert len(prob._amg_hierarchy_cache) == 0
    assert prob._constraint_reduction_plan is None


def test_update_bcs_evicts_dynamic_input_jit_cache_for_solve_and_load_steps():
    """Regression for MAJOR-1: update_bcs() must evict dynamic-input JIT caches while keeping static kernels."""
    mesh0 = rectangle_mixed_tri_quad(4, 3, degree=1)
    space0 = FunctionSpace(mesh0, n_components=1)
    phys = HeatDiffusion(conductivity=1.5, dim=2)
    left_nodes = DirichletBC.from_predicate(mesh0, lambda x: x[:, 0] < 1e-12, 0.5).nodes
    right_facets = NeumannBC.on_boundary(mesh0, lambda x: x[:, 0] > 1.0 - 1e-12, 1.0).facet_blocks

    dbc0 = [DirichletBC(left_nodes, 0.5)]
    nbc0 = [NeumannBC(kind="boundary", value=1.0, facet_blocks=right_facets)]
    prob = Problem(space0, phys, dirichlet_bcs=dbc0, neumann_bcs=nbc0, body_force=0.4)
    cfg = SolverConfig(method="direct")

    v0 = jnp.asarray(mesh0.vertices, dtype=jnp.float64)
    v1 = jnp.stack([1.2 * v0[:, 0], 0.9 * v0[:, 1]], axis=1)
    v2 = jnp.stack([1.4 * v0[:, 0], 1.1 * v0[:, 1]], axis=1)

    # Warm BOTH a static-input (has_dyn_inputs=False) kernel and dynamic-input kernels.
    _ = prob.solve(cfg)
    static_keys = [
        k for k in prob._jit_cache if isinstance(k, tuple) and k[0] == "solve_core" and not k[-1]
    ]
    assert len(static_keys) == 1
    static_fn = prob._jit_cache[static_keys[0]]

    _ = prob.solve(cfg, vertices=v1)
    _ = prob.solve_load_steps([0.5, 1.0], cfg, vertices=v1)
    assert any(
        isinstance(k, tuple) and k[0] == "solve_core" and bool(k[-1]) for k in prob._jit_cache
    )
    assert any(
        isinstance(k, tuple) and k[0] == "load_steps_scan" and bool(k[-1]) for k in prob._jit_cache
    )

    # Update Dirichlet values, Neumann values, and body_force in-place.
    dbc_new = [DirichletBC(left_nodes, -2.25)]
    nbc_new = [NeumannBC(kind="boundary", value=3.7, facet_blocks=right_facets)]
    bf_new = -1.8
    prob.update_bcs(dirichlet_bcs=dbc_new, neumann_bcs=nbc_new, body_force=bf_new)

    # Static non-AMG kernel must remain preserved; dynamic-input kernels must be evicted.
    assert prob._jit_cache[static_keys[0]] is static_fn
    assert not any(
        isinstance(k, tuple) and k[0] in ("solve_core", "load_steps_scan") and bool(k[-1])
        for k in prob._jit_cache
    )

    # Post-update_bcs dynamic solves must match a fresh Problem with the updated BCs & body force.
    sol_dyn = prob.solve(cfg, vertices=v2)
    sols_dyn = prob.solve_load_steps([0.5, 1.0], cfg, vertices=v2)

    mesh_ref = Mesh.from_blocks(np.asarray(v2, dtype=np.float64), mesh0.cell_blocks)
    prob_ref = Problem(
        FunctionSpace(mesh_ref, n_components=1),
        phys,
        dirichlet_bcs=dbc_new,
        neumann_bcs=nbc_new,
        body_force=bf_new,
    )
    sol_ref = prob_ref.solve(cfg)
    sols_ref = prob_ref.solve_load_steps([0.5, 1.0], cfg)

    np.testing.assert_allclose(np.asarray(sol_dyn.u_flat), np.asarray(sol_ref.u_flat), rtol=1e-10, atol=1e-11)
    for i in range(2):
        np.testing.assert_allclose(
            np.asarray(sols_dyn[i].u_flat), np.asarray(sols_ref[i].u_flat), rtol=1e-10, atol=1e-11
        )


@pytest.mark.parametrize("mixed", [False, True])
def test_dynamic_vertices_compute_derived_nodal_values_no_jacobian_distortion(mixed: bool):
    """Regression for MAJOR-2: derived nodal L2 projections on scaled dynamic vertices must be exact."""
    mesh = rectangle_mixed_tri_quad(4, 3, degree=1) if mixed else rectangle_quad(4, 3)
    space = FunctionSpace(mesh, n_components=1)
    k_cond = 2.5
    phys = HeatDiffusion(conductivity=k_cond, dim=2)
    exact_u = lambda x: 1.0 + 3.0 * x[:, 0] - 2.0 * x[:, 1]
    prob = Problem(space, phys, dirichlet_bcs=[DirichletBC.on_boundary(mesh, exact_u)])
    cfg = SolverConfig(method="cg", preconditioner="chebyshev", rtol=1e-12, atol=1e-14)

    # Scale coordinates by 2.0 -> det(J_dyn) / det(J_static) == 4.0 in 2D!
    verts_scaled = jnp.asarray(2.0 * np.asarray(mesh.vertices, dtype=np.float64), dtype=jnp.float64)
    sol = jax.jit(lambda v: prob.solve(cfg, vertices=v))(verts_scaled)

    # Exact primary solution on scaled domain and exact constant Fourier flux q = -k * [3, -2].
    assert sol.l2_error(exact_u) < 1e-11
    expected_flux = np.broadcast_to(
        np.array([-3.0 * k_cond, 2.0 * k_cond], dtype=np.float64),
        (space.n_nodes, 2),
    )
    fo = sol.compute_derived("heat_flux")
    for method in ("lumped_l2", "consistent_l2"):
        nodal_q = np.asarray(fo.nodal_values(method=method), dtype=np.float64)
        np.testing.assert_allclose(nodal_q, expected_flux, rtol=1e-11, atol=1e-11)

