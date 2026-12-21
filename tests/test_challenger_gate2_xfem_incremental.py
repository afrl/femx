"""Gate 2 Challenger (C2) regression and reproducer suite:
XFEM enrichments (sliver cuts, high-order blending, curved 3D hex watertightness,
non-conforming hanging nodes) and changing-DoF incremental reuse across jetsci & femx.
"""

from __future__ import annotations

from itertools import permutations
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

import femx as fx
import femx.xfem as xfem
from femx.amr import AdaptiveMesh
from femx.fem import IncrementalProblem, ReuseStats
from jetsci.jax_linear import (
    AMGSymbolicHierarchy,
    BlockJacobiPreconditioner,
    CSRMatrix,
    SmoothedAggregationAMG,
    assemble_incremental_csr,
    build_incremental_csr_plan,
    solve_cg,
    solve_direct,
    solve_gmres,
)


class _SpyPhysics(fx.PhysicsModel):
    """Constitutive call-counting wrapper verifying untouched elements are not recomputed."""

    def __init__(self, inner: fx.PhysicsModel) -> None:
        self.inner = inner
        self.dim = inner.dim
        self.n_components = inner.n_components
        self.is_linear = inner.is_linear
        self.is_symmetric = inner.is_symmetric
        self.is_stateful = inner.is_stateful
        self.tangent_elements: int = 0
        self.residual_elements: int = 0

    def reset(self) -> None:
        self.tangent_elements = 0
        self.residual_elements = 0

    def default_params(self) -> Any:
        return self.inner.default_params()

    def residual_integrand(self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any):
        if not isinstance(x_q, jax.core.Tracer):
            self.residual_elements += int(x_q.shape[0])
        return self.inner.residual_integrand(u_q, grad_u_q, x_q, params)

    def material_tangent(self, x_q: jax.Array, params: Any) -> jax.Array | None:
        if not isinstance(x_q, jax.core.Tracer):
            self.tangent_elements += int(x_q.shape[0])
        return self.inner.material_tangent(x_q, params)

    def reaction_tangent(self, x_q: jax.Array, params: Any) -> jax.Array | None:
        return self.inner.reaction_tangent(x_q, params)

    def derived_quantities(self) -> dict[str, fx.DerivedQuantitySpec]:
        return self.inner.derived_quantities()


# ---------------------------------------------------------------------------
# 1. XFEM Sliver / Vertex-Grazing Cuts & Nitsche Sliver Conditioning
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "dim,mesh_fn,h,vertex_pt,normal",
    [
        (1, lambda: fx.unit_interval(6), 1.0 / 6.0, [0.5], [1.0]),
        (2, lambda: fx.unit_square_tri(4, 4), 0.25, [0.5, 0.5], [1.0, 0.37]),
        (2, lambda: fx.unit_square_quad(4, 4), 0.25, [0.5, 0.5], [0.8, 0.6]),
        (3, lambda: fx.unit_cube_tet(3, 3, 3), 1.0 / 3.0, [1.0 / 3.0] * 3, [1.0, 0.3, -0.2]),
        (3, lambda: fx.unit_cube_hex(3, 3, 3), 1.0 / 3.0, [1.0 / 3.0] * 3, [1.0, 0.25, 0.4]),
    ],
)
def test_xfem_vertex_grazing_sliver_cuts_heaviside_jump_and_bimaterial_ridge(
    dim: int, mesh_fn, h: float, vertex_pt: list[float], normal: list[float]
):
    """Sweep eps in {0, 1e-13*h, 1e-9*h, 1e-5*h} across all 5 CellTypes for Heaviside+Jump & Ridge."""
    mesh = mesh_fn()
    v_pt = np.asarray(vertex_pt, dtype=np.float64)
    n_hat = np.asarray(normal, dtype=np.float64)
    n_hat = n_hat / np.linalg.norm(n_hat)
    cfg_cg = fx.SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13, max_iter=1500)

    for eps_f in (0.0, 1e-13, 1e-9, 1e-5):
        ls = xfem.HyperplaneLevelSet(v_pt + (eps_f * h) * n_hat, n_hat)

        # (a) Bimaterial RidgeEnrichment(mode="moes") exact piecewise-linear patch test
        k_neg, k_pos, flux_n = 1.5, 75.0, 3.0
        bimat = xfem.BimaterialPhysics(
            fx.HeatDiffusion(conductivity=k_neg, dim=dim),
            fx.HeatDiffusion(conductivity=k_pos, dim=dim),
            ls,
        )
        u_r = lambda x, _ls=ls: 0.5 + np.where(
            _ls.evaluate_host(x) < 0.0, (flux_n / k_neg) * _ls.evaluate_host(x), (flux_n / k_pos) * _ls.evaluate_host(x)
        )
        sp_r = xfem.XFEMSpace(mesh, n_components=1, enrichments=[xfem.RidgeEnrichment(ls, mode="moes")])
        sol_r = xfem.XFEMProblem(
            sp_r, bimat, dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, u_r)]
        ).solve(cfg_cg)
        assert bool(sol_r.solver_info.converged)
        assert bool(jnp.all(jnp.isfinite(sol_r.u)))
        assert float(sol_r.l2_error(u_r)) < 1e-6

        # (b) HeavisideEnrichment + Hansbo-weighted InterfaceJumpContribution (skip 1D conforming vertex eps<=1e-12)
        if dim == 1 and eps_f <= 1e-12:
            continue
        phys_s = fx.HeatDiffusion(conductivity=2.5, dim=dim)
        jump_val = 1.7
        g_lin = np.array([0.6, -0.35, 0.25][:dim], dtype=np.float64)
        u_h = lambda x, _ls=ls, _g=g_lin: (
            0.4 + (np.asarray(x)[:, None] if np.asarray(x).ndim == 1 else np.asarray(x)) @ _g
            + np.where(_ls.evaluate_host(x) < 0.0, 0.0, jump_val)
        )
        sp_h = xfem.XFEMSpace(mesh, n_components=1, enrichments=[xfem.HeavisideEnrichment(ls)])
        jc = xfem.InterfaceJumpContribution(sp_h, phys_s, jump_value=jump_val, flux_jump=0.0, penalty=80.0)
        sol_h = xfem.XFEMProblem(
            sp_h, phys_s, dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, u_h)], contributions=[jc]
        ).solve(cfg_cg)
        assert bool(sol_h.solver_info.converged)
        assert bool(jnp.all(jnp.isfinite(sol_h.u)))
        assert float(sol_h.l2_error(u_h)) < 1e-6


@pytest.mark.parametrize(
    "dim,mesh_fn,h,vertex_pt,normal",
    [
        (1, lambda: fx.unit_interval(6), 1.0 / 6.0, [0.5], [1.0]),
        (2, lambda: fx.unit_square_tri(4, 4), 0.25, [0.5, 0.5], [1.0, 0.0]),
        (2, lambda: fx.unit_square_quad(4, 4), 0.25, [0.5, 0.5], [1.0, 0.0]),
        (3, lambda: fx.unit_cube_tet(3, 3, 3), 1.0 / 3.0, [1.0 / 3.0] * 3, [1.0, 0.0, 0.0]),
        (3, lambda: fx.unit_cube_hex(3, 3, 3), 1.0 / 3.0, [1.0 / 3.0] * 3, [1.0, 0.0, 0.0]),
    ],
)
def test_xfem_nitsche_interface_sliver_cut_spd_and_cg_convergence(
    dim: int, mesh_fn, h: float, vertex_pt: list[float], normal: list[float]
):
    """Symmetric NitscheInterfaceContribution must remain SPD and CG-convergent on eps=1e-5*h slivers."""
    mesh = mesh_fn()
    v_pt = np.asarray(vertex_pt, dtype=np.float64)
    n_hat = np.asarray(normal, dtype=np.float64)
    ls = xfem.HyperplaneLevelSet(v_pt + (1e-5 * h) * n_hat, n_hat)
    phys = fx.HeatDiffusion(conductivity=2.5, dim=dim)
    u_ex = lambda x, _ls=ls: np.where(
        _ls.evaluate_host(x) < 0.0, 1.0 + 0.5 * _ls.evaluate_host(x), 1.0 - 0.8 * _ls.evaluate_host(x)
    )
    sp_h = xfem.XFEMSpace(mesh, n_components=1, enrichments=[xfem.HeavisideEnrichment(ls)])
    nit = xfem.NitscheInterfaceContribution(sp_h, phys, value=1.0, penalty=50.0, side="both")
    prob = xfem.XFEMProblem(
        sp_h, phys, dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, u_ex)], contributions=[nit]
    )
    K, _ = prob.assemble_system()
    min_eig = float(np.min(np.linalg.eigvalsh(np.asarray(K.todense()))))
    assert min_eig > 0.0, f"Indefinite Nitsche sliver matrix: min_eig={min_eig:.4e}"

    sol_cg = prob.solve(fx.SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13, max_iter=1500))
    assert bool(sol_cg.solver_info.converged)
    assert bool(jnp.all(jnp.isfinite(sol_cg.u)))
    assert float(sol_cg.l2_error(u_ex)) < 1e-8


# ---------------------------------------------------------------------------
# 2. High-Order (p = 2, 3) Moes vs Abs Blending, Rotated 3D Hex Sphere, & Hanging XFEM
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "dim,mesh_fn,pt,nrm",
    [
        (1, lambda p: fx.unit_interval(6, degree=p), [0.37], [1.0]),
        (2, lambda p: fx.unit_square_tri(3, 3, degree=p), [0.43, 0.51], [1.0, 0.35]),
        (2, lambda p: fx.unit_square_quad(3, 3, degree=p), [0.47, 0.49], [0.8, 0.6]),
        (3, lambda p: fx.unit_cube_tet(2, 2, 2, degree=p), [0.41, 0.5, 0.5], [1.0, 0.25, -0.2]),
        (3, lambda p: fx.unit_cube_hex(2, 1, 1, degree=p), [0.24, 0.5, 0.5], [1.0, 0.15, 0.1]),
    ],
)
@pytest.mark.parametrize("degree", [2, 3])
def test_xfem_high_order_moes_zero_blending_and_patch_reproduction(
    dim: int, mesh_fn, pt: list[float], nrm: list[float], degree: int
):
    """Verify RidgeEnrichment(mode='moes') on p=2,3 has zero blending cells and exact patch test."""
    import gc

    if dim == 3:
        gc.collect()
        jax.clear_caches()
    mesh = mesh_fn(degree)
    ls = xfem.HyperplaneLevelSet(pt, nrm)
    k_neg, k_pos, flux_n = 1.4, 28.0, 2.1
    bimat = xfem.BimaterialPhysics(
        fx.HeatDiffusion(k_neg, dim=dim), fx.HeatDiffusion(k_pos, dim=dim), ls
    )
    u_ex = lambda x, _ls=ls: 0.7 + np.where(
        _ls.evaluate_host(x) < 0.0, (flux_n / k_neg) * _ls.evaluate_host(x), (flux_n / k_pos) * _ls.evaluate_host(x)
    )
    enr_moes = xfem.RidgeEnrichment(ls, mode="moes")
    sp_moes = xfem.XFEMSpace(mesh, n_components=1, enrichments=[enr_moes])
    assert sp_moes.blending_element_indices.size == 0
    assert sp_moes.uncut_std_indices.size > 0
    assert sp_moes.uncut_std_indices.size == mesh.n_cells - sp_moes.cut_element_indices.size

    sol = xfem.XFEMProblem(
        sp_moes, bimat, dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, u_ex)]
    ).solve(fx.SolverConfig(method="direct"))
    assert float(sol.l2_error(u_ex)) < 1e-10


@pytest.mark.parametrize(
    "dim,mesh_fn,pt,nrm",
    [
        (2, lambda p: fx.unit_square_quad(4, 4, degree=p), [0.47, 0.49], [0.8, 0.6]),
        (3, lambda p: fx.unit_cube_tet(2, 2, 2, degree=p), [0.41, 0.5, 0.5], [1.0, 0.25, -0.2]),
    ],
)
@pytest.mark.parametrize("degree", [2, 3])
def test_xfem_high_order_abs_blending_cut_boundary_patch_reproduction(
    dim: int, mesh_fn, pt: list[float], nrm: list[float], degree: int
):
    """Verify RidgeEnrichment(mode='abs') places blending cells in enriched batches without parasitic BC error."""
    mesh = mesh_fn(degree)
    ls = xfem.HyperplaneLevelSet(pt, nrm)
    k_neg, k_pos, flux_n = 1.4, 28.0, 2.1
    bimat = xfem.BimaterialPhysics(
        fx.HeatDiffusion(k_neg, dim=dim), fx.HeatDiffusion(k_pos, dim=dim), ls
    )
    u_ex = lambda x, _ls=ls: 0.7 + np.where(
        _ls.evaluate_host(x) < 0.0, (flux_n / k_neg) * _ls.evaluate_host(x), (flux_n / k_pos) * _ls.evaluate_host(x)
    )
    sp_abs = xfem.XFEMSpace(mesh, n_components=1, enrichments=[xfem.RidgeEnrichment(ls, mode="abs")])
    assert sp_abs.blending_element_indices.size > 0
    enr_cells = {int(c) for xb in sp_abs.enriched_or_cut_batches for c in xb.global_cell_indices}
    assert set(int(c) for c in sp_abs.blending_element_indices).issubset(enr_cells)
    assert not (set(int(c) for c in sp_abs.blending_element_indices) & set(int(c) for c in sp_abs.uncut_std_indices))

    sol = xfem.XFEMProblem(
        sp_abs, bimat, dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, u_ex)]
    ).solve(fx.SolverConfig(method="direct"))
    assert float(sol.l2_error(u_ex)) < 1e-10


def _hex_orientation_preserving_rotations() -> list[np.ndarray]:
    corners = np.array(
        [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
        dtype=np.int32,
    )
    rots: list[np.ndarray] = []
    for axes in permutations((0, 1, 2)):
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    R = np.zeros((3, 3), dtype=np.int32)
                    R[0, axes[0]], R[1, axes[1]], R[2, axes[2]] = sx, sy, sz
                    if round(float(np.linalg.det(R))) != 1:
                        continue
                    mapped = corners @ R.T
                    rots.append(
                        np.asarray([int(np.flatnonzero(np.all(corners == pt, axis=1))[0]) for pt in mapped], dtype=np.int32)
                    )
    return rots


def test_rotated_3d_hex_curved_sphere_watertightness_and_orientation_invariance():
    """Verify curved SphereLevelSet volume, surface area, and XFEM solution invariance on permuted 3D HEX."""
    rots = _hex_orientation_preserving_rotations()
    m_orig = fx.unit_cube_hex(3, 3, 3)
    rng = np.random.default_rng(42)
    cells_perm = np.array([m_orig.cells[e, rots[int(rng.integers(0, 24))]] for e in range(m_orig.n_cells)], dtype=np.int32)
    m_perm = fx.Mesh(vertices=m_orig.vertices.copy(), cells=cells_perm, cell_type=fx.CellType.HEXAHEDRON)

    ls_sph = xfem.SphereLevelSet([0.48, 0.51, 0.49], 0.31)
    cls_o = xfem.classify_elements(m_orig, ls_sph)
    cls_p = xfem.classify_elements(m_perm, ls_sph)
    np.testing.assert_array_equal(cls_o.cell_status, cls_p.cell_status)

    ref_hex = fx.get_reference_element(fx.CellType.HEXAHEDRON, 1)
    cq_o = xfem.build_cut_quadrature(m_orig.vertices, m_orig.cells[cls_o.cut_indices], ref_hex, ls_sph, n_subrefinements=0)
    cq_p = xfem.build_cut_quadrature(m_perm.vertices, m_perm.cells[cls_p.cut_indices], ref_hex, ls_sph, n_subrefinements=0)
    np.testing.assert_allclose(np.asarray(cq_o.vol_neg), np.asarray(cq_p.vol_neg), rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(np.asarray(cq_o.vol_pos), np.asarray(cq_p.vol_pos), rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(
        np.asarray(jnp.sum(cq_o.interface.dsW, axis=1)),
        np.asarray(jnp.sum(cq_p.interface.dsW, axis=1)),
        rtol=1e-14,
        atol=1e-15,
    )

    bimat = xfem.BimaterialPhysics(fx.HeatDiffusion(2.0, dim=3), fx.HeatDiffusion(20.0, dim=3), ls_sph)
    sp_o = xfem.XFEMSpace(m_orig, n_components=1, enrichments=[xfem.RidgeEnrichment(ls_sph, mode="moes")], n_subrefinements=0)
    sp_p = xfem.XFEMSpace(m_perm, n_components=1, enrichments=[xfem.RidgeEnrichment(ls_sph, mode="moes")], n_subrefinements=0)
    sol_o = xfem.XFEMProblem(sp_o, bimat, dirichlet_bcs=[fx.DirichletBC.on_boundary(m_orig, 0.0)], body_force=10.0).solve(fx.SolverConfig(method="direct"))
    sol_p = xfem.XFEMProblem(sp_p, bimat, dirichlet_bcs=[fx.DirichletBC.on_boundary(m_perm, 0.0)], body_force=10.0).solve(fx.SolverConfig(method="direct"))
    np.testing.assert_allclose(np.asarray(sol_o.u_flat), np.asarray(sol_p.u_flat), rtol=1e-12, atol=1e-13)


def test_xfem_amr_hanging_nodes_2d_p1_patch_reproduction():
    """Verify XFEMProblem over 2D non-conforming AMR meshes with active hanging_constraints."""
    for base_m, ref_cells in ((fx.unit_square_quad(4, 4), [0, 1, 4, 5]), (fx.unit_square_tri(3, 3), [0, 1, 2])):
        amr = AdaptiveMesh(base_m)
        amr.adapt(refine_cells=ref_cells, balance=True)
        nc_mesh = amr.mesh
        ls = xfem.HyperplaneLevelSet([0.45, 0.5], [1.0, 0.25])
        u_r = lambda x, _ls=ls: 0.3 + np.where(_ls.evaluate_host(x) < 0.0, 2.0 * _ls.evaluate_host(x), 0.2 * _ls.evaluate_host(x))
        sp_r = xfem.XFEMSpace(nc_mesh, n_components=1, enrichments=[xfem.RidgeEnrichment(ls, mode="moes")], hierarchy=amr)
        assert len(sp_r.hanging_constraints) > 0
        bimat = xfem.BimaterialPhysics(fx.HeatDiffusion(1.5, dim=2), fx.HeatDiffusion(15.0, dim=2), ls)
        sol_r = xfem.XFEMProblem(sp_r, bimat, dirichlet_bcs=[fx.DirichletBC.on_boundary(nc_mesh, u_r)]).solve(fx.SolverConfig(method="direct"))
        assert float(sol_r.l2_error(u_r)) < 1e-12

        u_h = lambda x, _ls=ls: 0.5 + 0.4 * x[:, 0] - 0.3 * x[:, 1] + np.where(_ls.evaluate_host(x) < 0.0, 0.0, 2.2)
        sp_h = xfem.XFEMSpace(nc_mesh, n_components=1, enrichments=[xfem.HeavisideEnrichment(ls)], hierarchy=amr)
        phys_s = fx.HeatDiffusion(2.0, dim=2)
        jc = xfem.InterfaceJumpContribution(sp_h, phys_s, jump_value=2.2, flux_jump=0.0, penalty=80.0)
        sol_h = xfem.XFEMProblem(sp_h, phys_s, dirichlet_bcs=[fx.DirichletBC.on_boundary(nc_mesh, u_h)], contributions=[jc]).solve(fx.SolverConfig(method="direct"))
        assert float(sol_h.l2_error(u_h)) < 1e-12


def test_xfem_amr_hanging_nodes_3d_hex_and_p2_patch_reproduction():
    """Verify XFEMProblem patch reproduction across cut 3D hanging faces and p=2 hanging edges."""
    amr3 = AdaptiveMesh(fx.unit_cube_hex(2, 2, 2))
    amr3.adapt(refine_cells=[0, 2], balance=True)
    nc3 = amr3.mesh
    ls3 = xfem.HyperplaneLevelSet([0.45, 0.5, 0.5], [1.0, 0.2, -0.15])
    u_r3 = lambda x: 0.3 + np.where(ls3.evaluate_host(x) < 0.0, 2.0 * ls3.evaluate_host(x), 0.2 * ls3.evaluate_host(x))
    sp3 = xfem.XFEMSpace(nc3, n_components=1, enrichments=[xfem.RidgeEnrichment(ls3, mode="moes")], hierarchy=amr3)
    assert len(sp3.hanging_constraints) > 0
    bimat3 = xfem.BimaterialPhysics(fx.HeatDiffusion(1.5, dim=3), fx.HeatDiffusion(15.0, dim=3), ls3)
    sol3 = xfem.XFEMProblem(sp3, bimat3, dirichlet_bcs=[fx.DirichletBC.on_boundary(nc3, u_r3)]).solve(fx.SolverConfig(method="direct"))
    assert float(sol3.l2_error(u_r3)) < 1e-10


# ---------------------------------------------------------------------------
# 3. jetsci Changing-DoF Edge Cases & IncrementalProblem Differential Parity
# ---------------------------------------------------------------------------

def _make_coupled_csr(n_dofs: int, block_size: int = 1, *, nonsym: bool = False) -> CSRMatrix:
    if n_dofs == 0:
        return CSRMatrix.from_scipy(sp.csr_matrix((0, 0), dtype=np.float64), build_ell=True)
    rows, cols, vals = [], [], []
    for i in range(n_dofs):
        rows.append(i); cols.append(i); vals.append(2.4 + 0.1 * (i % 3))
        for off in (-block_size, -1, 1, block_size):
            j = i + off
            if 0 <= j < n_dofs and j != i:
                rows.append(i); cols.append(j); vals.append(-0.45 + (0.05 * off if nonsym else 0.0))
    sc = sp.csr_matrix((vals, (rows, cols)), shape=(n_dofs, n_dofs), dtype=np.float64)
    sc.sum_duplicates()
    if not nonsym:
        sc = 0.5 * (sc + sc.T)
    return CSRMatrix.from_scipy(sc, dtype=np.float64, build_ell=True)


def test_jetsci_block_jacobi_remainder_transitions_and_sub_block_size():
    """Probe BlockJacobiPreconditioner when n_dofs < block_size and rem == 0 -> 1 -> 2 -> 0."""
    for u in (2, 3, 4):
        for n_sm in range(0, u):
            A_sm = _make_coupled_csr(n_sm, block_size=u, nonsym=True)
            bj = BlockJacobiPreconditioner.from_csr(A_sm, block_size=u)
            leaves, treedef = jax.tree_util.tree_flatten(bj)
            bj_rt = jax.tree_util.tree_unflatten(treedef, leaves)
            r = jnp.arange(1, n_sm + 1, dtype=jnp.float64)
            assert bj_rt(r).shape == (n_sm,)
            if n_sm > 0:
                x_gm, inf = solve_gmres(A_sm.matvec, r, M=bj_rt, transpose_matvec=A_sm.rmatvec, rtol=1e-11, atol=1e-13)
                x_ex, _ = solve_direct(A_sm, r, symmetric=False)
                assert bool(inf.converged)
                np.testing.assert_allclose(np.asarray(x_gm), np.asarray(x_ex), rtol=1e-10, atol=1e-11)

        seq = [4 * u, 4 * u + 1] + ([4 * u + 2] if u >= 3 else []) + [u - 1, 5 * u]
        bj_cur = BlockJacobiPreconditioner.from_csr(_make_coupled_csr(seq[0], u), block_size=u)
        for n_next in seq[1:]:
            A_next = _make_coupled_csr(n_next, u)
            k_blk = min(int(bj_cur.inv_blocks.shape[0]), n_next // u)
            bj_cur, _, _ = bj_cur.update_incremental(
                A_next, np.arange(k_blk, dtype=np.int32), np.arange(k_blk, dtype=np.int32), np.arange(n_next // u, dtype=np.int32)
            )
            bj_ref = BlockJacobiPreconditioner.from_csr(A_next, block_size=u)
            v = jnp.linspace(-1.0, 2.0, n_next, dtype=jnp.float64)
            if n_next > 0:
                np.testing.assert_allclose(np.asarray(bj_cur(v)), np.asarray(bj_ref(v)), rtol=1e-13, atol=1e-14)


def test_jetsci_amg_multilevel_remainder_tail_and_sub_block_size():
    """Probe SmoothedAggregationAMG & AMGSymbolicHierarchy for n_dofs % u != 0 and n_dofs < u."""
    for u in (2, 3):
        A_tiny = _make_coupled_csr(u - 1, block_size=u)
        amg_tiny = SmoothedAggregationAMG.from_csr(A_tiny, block_size=u)
        assert bool(jnp.all(jnp.isfinite(amg_tiny(jnp.ones((u - 1,), dtype=jnp.float64)))))

        for rem in range(1, u):
            n_dofs = 60 * u + rem
            A = _make_coupled_csr(n_dofs, block_size=u)
            cm = jnp.zeros((n_dofs,), dtype=jnp.bool_).at[:u].set(True)
            sc = A.to_scipy_csr().tolil()
            sc[:u, :] = 0.0; sc[:, :u] = 0.0
            for c in range(u):
                sc[c, c] = 1.0
            A_bc = CSRMatrix.from_scipy(sc.tocsr(), build_ell=True)
            amg_h = SmoothedAggregationAMG.from_csr(A_bc, block_size=u, constrained_mask=cm, max_coarse_size=20)
            hier = AMGSymbolicHierarchy.from_csr(A_bc, block_size=u, constrained_mask=cm, max_coarse_size=20)
            amg_s = hier.build_amg(A_bc, constrained_mask=cm)
            assert amg_h.num_levels >= 2 and amg_s.num_levels >= 2
            rhs = jnp.where(cm, 0.0, jnp.ones((n_dofs,), dtype=jnp.float64))
            xh, ih = solve_cg(A_bc.matvec, rhs, M=amg_h, rtol=1e-11, atol=1e-13)
            xs, is_ = solve_cg(A_bc.matvec, rhs, M=amg_s, rtol=1e-11, atol=1e-13)
            xd, _ = solve_direct(A_bc, rhs, symmetric=True)
            assert bool(ih.converged) and bool(is_.converged)
            np.testing.assert_allclose(np.asarray(xh), np.asarray(xd), rtol=1e-9, atol=1e-10)
            np.testing.assert_allclose(np.asarray(xs), np.asarray(xd), rtol=1e-9, atol=1e-10)


def test_jetsci_incremental_csr_plan_empty_and_overlapping_shared_dofs():
    """Verify IncrementalCSRPlan when removed/added are empty or share overlapping boundary DOFs."""
    rng = np.random.default_rng(123)
    ed_base = [np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int32), np.array([[1, 4]], dtype=np.int32)]
    ke_base = [rng.uniform(0.5, 2.0, size=(2, 3, 3)), rng.uniform(0.5, 2.0, size=(1, 2, 2))]
    ed_add = [np.array([[2, 4, 5], [4, 5, 6]], dtype=np.int32)]
    ke_add = [rng.uniform(0.3, 1.4, size=(2, 3, 3))]

    def _ref(n_d: int, eds, kes) -> CSRMatrix:
        r_l, c_l, v_l = [np.arange(n_d, dtype=np.int32)], [np.arange(n_d, dtype=np.int32)], [np.zeros(n_d)]
        for ed, ke in zip(eds, kes):
            m = ed.shape[1]
            r_l.append(np.repeat(ed, m, axis=1).ravel())
            c_l.append(np.tile(ed, (1, m)).ravel())
            v_l.append(ke.reshape(-1))
        sc = sp.csr_matrix((np.concatenate(v_l), (np.concatenate(r_l), np.concatenate(c_l))), shape=(n_d, n_d))
        sc.sum_duplicates(); sc.sort_indices()
        return CSRMatrix.from_scipy(sc, build_ell=True)

    A0 = _ref(5, ed_base, ke_base)
    A1 = _ref(7, ed_base + ed_add, ke_base + ke_add)
    p_grow = build_incremental_csr_plan(A0, A1, np.arange(5), np.arange(5), (), ed_add)
    np.testing.assert_allclose(np.asarray(assemble_incremental_csr(A0, (), ke_add, p_grow).todense()), np.asarray(A1.todense()), rtol=1e-14, atol=1e-14)

    perm = np.array([4, 3, 2, 1, 0], dtype=np.int32)
    A_sh = _ref(5, [perm[ed] for ed in ed_base], ke_base)
    p_shrink = build_incremental_csr_plan(A1, A_sh, np.arange(5), perm, ed_add, ())
    np.testing.assert_allclose(np.asarray(assemble_incremental_csr(A1, ke_add, (), p_shrink).todense()), np.asarray(A_sh.todense()), rtol=1e-14, atol=1e-14)


def _solve_from_scratch_oracle(inc: IncrementalProblem, base_phys: fx.PhysicsModel, cfg: fx.SolverConfig) -> fx.Solution:
    phys_ref = base_phys.inner if isinstance(base_phys, _SpyPhysics) else base_phys
    if inc.enrichments:
        sp_ref = xfem.XFEMSpace(inc.mesh, n_components=phys_ref.n_components, enrichments=inc.enrichments, hierarchy=inc.hierarchy)
        return xfem.XFEMProblem(sp_ref, phys_ref, dirichlet_bcs=inc.dirichlet_bcs, neumann_bcs=inc.neumann_bcs, body_force=inc.body_force).solve(cfg)
    sp_ref = fx.FunctionSpace(inc.mesh, n_components=phys_ref.n_components, hierarchy=inc.hierarchy)
    return fx.Problem(sp_ref, phys_ref, dirichlet_bcs=inc.dirichlet_bcs, neumann_bcs=inc.neumann_bcs, body_force=inc.body_force).solve(cfg)


def test_incremental_multistep_1d_2d_3d_linear_and_hyperelastic_oracle_parity():
    """Verify multi-step solve -> enrich_elements -> adapt(refine) -> adapt(coarsen, p_changes) vs oracle."""
    cfg_dir = fx.SolverConfig(method="direct")

    # 1D HeatDiffusion + spy
    spy1 = _SpyPhysics(fx.HeatDiffusion(2.1, dim=1))
    inc1 = IncrementalProblem(
        fx.unit_interval(14),
        spy1,
        dirichlet_bcs_fn=lambda m: [fx.DirichletBC.on_boundary(m, lambda x: 0.3 * x[:, 0] + 0.1)],
        body_force=lambda x: jnp.sin(4.0 * x[:, 0]) + 1.0,
    )
    inc1.solve(fx.SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14))
    spy1.reset()
    inc1.enrich_elements([6], lambda x: jnp.exp(-30.0 * (x[:, 0] - 0.45) ** 2), cell_local=True)
    s1 = inc1.solve(fx.SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14))
    assert spy1.tangent_elements == 1 and isinstance(inc1.last_stats, ReuseStats) and inc1.last_stats.reused_elements == 13
    np.testing.assert_allclose(np.asarray(s1.u), np.asarray(_solve_from_scratch_oracle(inc1, spy1, cfg_dir).u), rtol=1e-9, atol=1e-11)

    spy1.reset()
    d1 = inc1.adapt(refine_cells=[2], balance=True)
    s1_r = inc1.solve(fx.SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14))
    assert 0 < spy1.tangent_elements < inc1.n_elements
    np.testing.assert_allclose(np.asarray(s1_r.u), np.asarray(_solve_from_scratch_oracle(inc1, spy1, cfg_dir).u), rtol=1e-9, atol=1e-11)

    spy1.reset()
    inc1.adapt(coarsen_cells=list(d1.refined_parent_to_children[2]), p_changes={10: 2}, balance=True)
    s1_c = inc1.solve(fx.SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14))
    assert 0 < spy1.tangent_elements < inc1.n_elements
    np.testing.assert_allclose(np.asarray(s1_c.u), np.asarray(_solve_from_scratch_oracle(inc1, spy1, cfg_dir).u), rtol=1e-9, atol=1e-11)

    # 2D Vector LinearElasticity + block_jacobi + spy
    spy2 = _SpyPhysics(fx.LinearElasticity(E=150.0, nu=0.28, dim=2))
    cfg_bj = fx.SolverConfig(method="cg", preconditioner="block_jacobi", rtol=1e-12, atol=1e-14, max_iter=3000)
    inc2 = IncrementalProblem(
        fx.rectangle_quad(4, 4),
        spy2,
        dirichlet_bcs_fn=lambda m: [fx.DirichletBC.on_boundary(m, lambda x: np.stack([0.02 * x[:, 0], -0.01 * x[:, 1]], axis=-1))],
        body_force=(1.0, -0.5),
    )
    inc2.solve(cfg_bj)
    spy2.reset()
    inc2.enrich_elements([5], lambda x: jnp.sin(4.0 * x[:, 0]) * jnp.cos(4.0 * x[:, 1]), cell_local=True)
    s2 = inc2.solve(cfg_bj)
    assert spy2.tangent_elements == 1 and inc2.last_stats.reused_preconditioner_blocks > 0
    np.testing.assert_allclose(np.asarray(s2.u), np.asarray(_solve_from_scratch_oracle(inc2, spy2, cfg_dir).u), rtol=1e-9, atol=1e-11)

    # 3D Nonlinear Hyperelasticity multi-step
    hyp3 = fx.Hyperelasticity(E=100.0, nu=0.3, dim=3, model="neo_hookean")
    cfg_nl = fx.SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-12, nonlinear_max_iter=25)
    inc3 = IncrementalProblem(
        fx.box_hex(2, 2, 2),
        hyp3,
        dirichlet_bcs_fn=lambda m: [
            fx.DirichletBC.from_predicate(m, lambda x: x[:, 0] <= 1e-12, [0.0, 0.0, 0.0]),
            fx.DirichletBC.from_predicate(m, lambda x: x[:, 0] >= 1.0 - 1e-12, [0.04, 0.0, 0.0]),
        ],
        body_force=(0.0, -0.5, 0.2),
    )
    inc3.solve(cfg_nl)
    inc3.enrich_elements([3], lambda x: jnp.sin(3.0 * x[:, 0]), cell_local=True)
    s3_1 = inc3.solve(cfg_nl)
    assert inc3.last_stats.geometry_evaluations == 0
    np.testing.assert_allclose(np.asarray(s3_1.u), np.asarray(_solve_from_scratch_oracle(inc3, hyp3, cfg_nl).u), rtol=1e-9, atol=1e-11)


def test_incremental_and_xfem_region_physics_oracle_parity_and_derived():
    """Verify IncrementalProblem & XFEMProblem + RegionPhysics parity, matrix-free, and compute_derived."""
    m_raw = fx.rectangle_quad(4, 4)
    centroids = np.mean(m_raw.vertices[m_raw.cells[:, :4]], axis=1)
    tags = np.where(centroids[:, 0] < 0.5, 1, 2).astype(np.int32)
    mesh = fx.Mesh(vertices=m_raw.vertices, cells=m_raw.cells, cell_type=fx.CellType.QUAD, cell_tags=tags)

    spy_l = _SpyPhysics(fx.LinearElasticity(E=100.0, nu=0.25, dim=2))
    spy_r = _SpyPhysics(fx.LinearElasticity(E=320.0, nu=0.32, dim=2))
    reg_phys = fx.RegionPhysics(mesh, {1: spy_l, 2: spy_r})
    bcs_fn = lambda m: [
        fx.DirichletBC.from_predicate(m, lambda x: x[:, 0] <= 1e-12, [0.0, 0.0]),
        fx.DirichletBC.from_predicate(m, lambda x: x[:, 0] >= 1.0 - 1e-12, [0.03, -0.01]),
    ]
    cfg_bj = fx.SolverConfig(method="cg", preconditioner="block_jacobi", rtol=1e-12, atol=1e-14, max_iter=3000)

    inc = IncrementalProblem(mesh, reg_phys, dirichlet_bcs_fn=bcs_fn, body_force=(1.0, -0.5))
    inc.solve(cfg_bj)
    spy_l.reset(); spy_r.reset()

    enr_fn = lambda x: jnp.sin(5.0 * x[:, 0]) * jnp.cos(5.0 * x[:, 1])
    inc.enrich_elements([5], enr_fn, cell_local=True)
    sol_inc = inc.solve(cfg_bj)
    assert spy_l.tangent_elements + spy_r.tangent_elements == 1

    # Derived quantities & matrix-free solve & from-scratch XFEMProblem oracle must all work with RegionPhysics!
    stress_fo = sol_inc.compute_derived("stress")
    assert stress_fo.cell_values.shape[0] == mesh.n_cells

    sol_mf = inc.solve(fx.SolverConfig(method="cg", preconditioner="jacobi", operator="matrix_free", rtol=1e-11, atol=1e-13))
    reg_ref = fx.RegionPhysics(inc.mesh, {1: spy_l.inner, 2: spy_r.inner})
    sp_ref = xfem.XFEMSpace(inc.mesh, n_components=2, enrichments=inc.enrichments, hierarchy=inc.hierarchy)
    sol_ref = xfem.XFEMProblem(sp_ref, reg_ref, dirichlet_bcs=inc.dirichlet_bcs, body_force=(1.0, -0.5)).solve(fx.SolverConfig(method="direct"))

    np.testing.assert_allclose(np.asarray(sol_inc.u), np.asarray(sol_ref.u), rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(np.asarray(sol_mf.u), np.asarray(sol_ref.u), rtol=1e-9, atol=1e-11)
