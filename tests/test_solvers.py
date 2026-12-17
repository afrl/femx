"""Comprehensive GPU tests for jetsci-backed solvers and femx sparse assembly."""

from __future__ import annotations

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

import femx  # noqa: F401  # enables x64
from femx.fem.sparse import (
    apply_dirichlet_csr,
    assemble_csr_data,
    build_sparsity_pattern,
)
from jetsci.jax_linear import (
    BlockJacobiPreconditioner,
    ChebyshevPreconditioner,
    CSRMatrix,
    IdentityPreconditioner,
    JacobiPreconditioner,
    LinearSolverConfig,
    SmoothedAggregationAMG,
    extract_nodal_blocks_csr,
    resolve_solver_choices,
    solve_cg,
    solve_direct,
    solve_gmres,
    solve_linear,
)
from jetsci.jax_newton_raph import NonlinearSolverConfig, newton_solve


# ---------------------------------------------------------------------------
# Helpers: Self-contained 2D Q1 Poisson & Elasticity Stiffness Builders
# (Zero imports from femx.reference or femx.mesh)
# ---------------------------------------------------------------------------


def _build_2d_poisson_q1(nx: int, ny: int):
    """Build exact 2D Q1 bilinear FEM stiffness matrix on [0, 1]^2 with Dirichlet boundary."""
    nvx, nvy = nx + 1, ny + 1
    n_nodes = nvx * nvy
    hx, hy = 1.0 / nx, 1.0 / ny

    # 2x2 Gauss-Legendre on [-1, 1]^2 for exact Q1 stiffness
    gp = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
    ke = np.zeros((4, 4), dtype=np.float64)
    for xi in gp:
        for eta in gp:
            dphi_dxi = 0.25 * np.array(
                [-(1.0 - eta), (1.0 - eta), (1.0 + eta), -(1.0 + eta)]
            )
            dphi_deta = 0.25 * np.array(
                [-(1.0 - xi), -(1.0 + xi), (1.0 + xi), (1.0 - xi)]
            )
            dphi_dx = dphi_dxi * (2.0 / hx)
            dphi_dy = dphi_deta * (2.0 / hy)
            jxw = 0.25 * hx * hy
            ke += (np.outer(dphi_dx, dphi_dx) + np.outer(dphi_dy, dphi_dy)) * jxw

    ix = np.arange(nx, dtype=np.int32)
    iy = np.arange(ny, dtype=np.int32)
    gx, gy = np.meshgrid(ix, iy, indexing="ij")
    n0 = (gy * nvx + gx).ravel()
    n1 = n0 + 1
    n2 = n0 + nvx + 1
    n3 = n0 + nvx
    elem_dofs = np.stack([n0, n1, n2, n3], axis=1)

    pattern = build_sparsity_pattern(elem_dofs, n_nodes)
    elem_mats = jnp.broadcast_to(
        jnp.asarray(ke, dtype=jnp.float64)[None, :, :], (elem_dofs.shape[0], 4, 4)
    )
    K_raw = assemble_csr_data(elem_mats, pattern)

    # Boundary mask
    coords_x = np.tile(np.linspace(0.0, 1.0, nvx), nvy)
    coords_y = np.repeat(np.linspace(0.0, 1.0, nvy), nvx)
    bc_mask = (
        (coords_x <= 1e-12)
        | (coords_x >= 1.0 - 1e-12)
        | (coords_y <= 1e-12)
        | (coords_y >= 1.0 - 1e-12)
    )
    mask_jax = jnp.asarray(bc_mask, dtype=jnp.bool_)
    K = apply_dirichlet_csr(K_raw, pattern, mask_jax)

    # Rich multi-frequency RHS (not a single eigenmode)
    f = (
        1.0
        + coords_x * (1.0 - coords_y)
        + np.exp(-12.0 * ((coords_x - 0.35) ** 2 + (coords_y - 0.65) ** 2))
        + 0.5 * np.sin(5.0 * np.pi * coords_x) * np.cos(3.0 * np.pi * coords_y)
    )
    b = jnp.asarray(np.where(bc_mask, 0.0, f * hx * hy), dtype=jnp.float64)
    return K, b, pattern, mask_jax, np.stack([coords_x, coords_y], axis=1)


def _build_2d_elasticity_q1(
    nx: int,
    ny: int,
    *,
    E: float = 100.0,
    nu: float = 0.3,
    roller_bottom: bool = True,
):
    """Build exact 2D plane-strain Q1 linear elasticity matrix on [0, 1]^2."""
    nvx, nvy = nx + 1, ny + 1
    n_nodes = nvx * nvy
    n_dofs = 2 * n_nodes
    hx, hy = 1.0 / nx, 1.0 / ny

    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    D = np.array(
        [
            [lam + 2.0 * mu, lam, 0.0],
            [lam, lam + 2.0 * mu, 0.0],
            [0.0, 0.0, mu],
        ],
        dtype=np.float64,
    )

    gp = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
    ke = np.zeros((8, 8), dtype=np.float64)
    for xi in gp:
        for eta in gp:
            dphi_dxi = 0.25 * np.array(
                [-(1.0 - eta), (1.0 - eta), (1.0 + eta), -(1.0 + eta)]
            )
            dphi_deta = 0.25 * np.array(
                [-(1.0 - xi), -(1.0 + xi), (1.0 + xi), (1.0 - xi)]
            )
            dphi_dx = dphi_dxi * (2.0 / hx)
            dphi_dy = dphi_deta * (2.0 / hy)
            B = np.zeros((3, 8), dtype=np.float64)
            for a in range(4):
                B[0, 2 * a] = dphi_dx[a]
                B[1, 2 * a + 1] = dphi_dy[a]
                B[2, 2 * a] = dphi_dy[a]
                B[2, 2 * a + 1] = dphi_dx[a]
            jxw = 0.25 * hx * hy
            ke += (B.T @ D @ B) * jxw

    ix = np.arange(nx, dtype=np.int32)
    iy = np.arange(ny, dtype=np.int32)
    gx, gy = np.meshgrid(ix, iy, indexing="ij")
    n0 = (gy * nvx + gx).ravel()
    cells = np.stack([n0, n0 + 1, n0 + nvx + 1, n0 + nvx], axis=1)
    elem_dofs = np.stack(
        [
            2 * cells[:, 0],
            2 * cells[:, 0] + 1,
            2 * cells[:, 1],
            2 * cells[:, 1] + 1,
            2 * cells[:, 2],
            2 * cells[:, 2] + 1,
            2 * cells[:, 3],
            2 * cells[:, 3] + 1,
        ],
        axis=1,
    )

    pattern = build_sparsity_pattern(elem_dofs, n_dofs)
    elem_mats = jnp.broadcast_to(
        jnp.asarray(ke, dtype=jnp.float64)[None, :, :], (elem_dofs.shape[0], 8, 8)
    )
    K_raw = assemble_csr_data(elem_mats, pattern)

    coords_x = np.tile(np.linspace(0.0, 1.0, nvx), nvy)
    coords_y = np.repeat(np.linspace(0.0, 1.0, nvy), nvx)
    coords = np.stack([coords_x, coords_y], axis=1)

    bc_mask = np.zeros((n_nodes, 2), dtype=bool)
    # Clamp left edge (both ux and uy)
    bc_mask[coords_x <= 1e-12, :] = True
    if roller_bottom:
        # Roller BC on bottom edge: only uy constrained, ux free!
        bc_mask[coords_y <= 1e-12, 1] = True

    mask_flat = jnp.asarray(bc_mask.ravel(), dtype=jnp.bool_)
    K = apply_dirichlet_csr(K_raw, pattern, mask_flat)

    # Traction on right edge + body force
    rhs = np.zeros((n_nodes, 2), dtype=np.float64)
    rhs[:, 0] = 1.0 * hx * hy * np.sin(np.pi * coords_y)
    rhs[:, 1] = -2.0 * hx * hy * coords_x
    rhs[coords_x >= 1.0 - 1e-12, 1] -= 0.5 * hy
    rhs_flat = np.where(bc_mask.ravel(), 0.0, rhs.ravel())
    return K, jnp.asarray(rhs_flat, dtype=jnp.float64), pattern, mask_flat, coords


def _build_2d_convection_diffusion(nx: int, ny: int, peclet: float = 20.0):
    """Build non-symmetric 2D convection-diffusion CSR matrix with Dirichlet elimination."""
    nvx, nvy = nx + 1, ny + 1
    n = nvx * nvy
    hx, hy = 1.0 / nx, 1.0 / ny
    rows, cols, vals = [], [], []
    bx, by = peclet, 0.5 * peclet

    def is_bc(i: int, j: int) -> bool:
        return i == 0 or i == nvx - 1 or j == 0 or j == nvy - 1

    b_np = np.zeros((n,), dtype=np.float64)
    for j in range(nvy):
        for i in range(nvx):
            idx = j * nvx + i
            if is_bc(i, j):
                rows.append(idx)
                cols.append(idx)
                vals.append(1.0)
                b_np[idx] = 0.0
                continue
            b_np[idx] = 1.0 + 0.5 * np.sin(np.pi * i * hx)
            diag = 2.0 / hx**2 + 2.0 / hy**2 + bx / hx + by / hy
            rows.append(idx)
            cols.append(idx)
            vals.append(diag)
            neighbors = [
                (i - 1, j, -1.0 / hx**2 - bx / hx),
                (i + 1, j, -1.0 / hx**2),
                (i, j - 1, -1.0 / hy**2 - by / hy),
                (i, j + 1, -1.0 / hy**2),
            ]
            for ni, nj, val in neighbors:
                if not is_bc(ni, nj):
                    rows.append(idx)
                    cols.append(nj * nvx + ni)
                    vals.append(val)
    A_sc = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    A = CSRMatrix.from_scipy(A_sc)
    return A, jnp.asarray(b_np, dtype=jnp.float64)


# ---------------------------------------------------------------------------
# 1. Backend & Integrity Tests
# ---------------------------------------------------------------------------


def test_gpu_backend_and_integrity():
    import ast
    from pathlib import Path
    import femx.fem.sparse as sparse_mod

    assert jax.default_backend() == "gpu"
    assert jax.config.jax_enable_x64 is True
    assert "jetsci" in sys.modules

    forbidden_external = (
        "petsc4py",
        "basix",
        "fenics_basix",
        "igl",
        "libigl",
    )
    for mod in forbidden_external:
        assert mod not in sys.modules, f"Forbidden module imported: {mod}"

    # Verify femx has no internal solvers package and femx.fem.sparse stays decoupled from reference/ and mesh/.
    pkg_root = Path(femx.__file__).resolve().parent
    assert not (pkg_root / "solvers").exists(), "src/femx/solvers directory must not exist"

    sparse_file = Path(sparse_mod.__file__).resolve()
    tree = ast.parse(sparse_file.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "reference" not in node.module and "mesh" not in node.module, (
                f"{sparse_file.name} unexpectedly imports {node.module}"
            )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert "reference" not in alias.name and "mesh" not in alias.name, (
                    f"{sparse_file.name} unexpectedly imports {alias.name}"
                )


# ---------------------------------------------------------------------------
# 2. Sparse Infrastructure Tests
# ---------------------------------------------------------------------------


def test_sparsity_pattern_and_assembly_exact():
    # Two triangles + one isolated DOF (index 5)
    elem_dofs = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    n_dofs = 6
    pattern = build_sparsity_pattern(elem_dofs, n_dofs)

    assert pattern.n_dofs == n_dofs
    assert pattern.indptr.dtype == jnp.int32
    assert pattern.indices.dtype == jnp.int32
    assert pattern.rows.dtype == jnp.int32
    assert pattern.diag_idx.dtype == jnp.int32
    assert pattern.elem_to_csr.dtype == jnp.int32

    # Every row has strictly ascending column indices and contains its diagonal
    indptr_np = np.asarray(pattern.indptr)
    indices_np = np.asarray(pattern.indices)
    diag_idx_np = np.asarray(pattern.diag_idx)
    for i in range(n_dofs):
        row_cols = indices_np[indptr_np[i] : indptr_np[i + 1]]
        assert np.all(np.diff(row_cols) > 0)
        assert i in row_cols
        assert indices_np[diag_idx_np[i]] == i
        assert np.asarray(pattern.rows)[diag_idx_np[i]] == i

    rng = np.random.default_rng(7)
    ke = rng.normal(size=(2, 3, 3))
    ke = 0.5 * (ke + np.swapaxes(ke, -1, -2)) + 5.0 * np.eye(3)[None]
    ke_jax = jnp.asarray(ke, dtype=jnp.float64)

    A = jax.jit(assemble_csr_data)(ke_jax, pattern)
    A_dense = A.todense()

    # Exact dense reference
    ref = np.zeros((n_dofs, n_dofs), dtype=np.float64)
    for e in range(2):
        d = elem_dofs[e]
        ref[np.ix_(d, d)] += ke[e]

    np.testing.assert_allclose(np.asarray(A_dense), ref, atol=1e-13)
    np.testing.assert_allclose(np.asarray(A.diagonal(pattern.diag_idx)), np.diag(ref), atol=1e-13)
    np.testing.assert_allclose(np.asarray(jax.jit(lambda m: m.diagonal())(A)), np.diag(ref), atol=1e-13)

    x = jnp.asarray(rng.normal(size=(n_dofs,)), dtype=jnp.float64)
    np.testing.assert_allclose(np.asarray(jax.jit(lambda m, v: m.matvec(v))(A, x)), ref @ np.asarray(x), atol=1e-13)
    np.testing.assert_allclose(np.asarray(jax.jit(lambda m, v: m.rmatvec(v))(A, x)), ref.T @ np.asarray(x), atol=1e-13)


def test_apply_dirichlet_csr_symmetric():
    K, _, pattern, mask, _ = _build_2d_poisson_q1(8, 8)
    K_dense = np.asarray(K.todense())
    mask_np = np.asarray(mask)

    # Exact symmetry
    np.testing.assert_allclose(K_dense, K_dense.T, atol=1e-14)
    # Constrained rows & cols are identity
    for i in np.flatnonzero(mask_np):
        assert K_dense[i, i] == pytest.approx(1.0, abs=1e-15)
        row = K_dense[i].copy()
        row[i] = 0.0
        assert np.max(np.abs(row)) == 0.0
        col = K_dense[:, i].copy()
        col[i] = 0.0
        assert np.max(np.abs(col)) == 0.0

    # Strictly SPD
    eigvals = np.linalg.eigvalsh(K_dense)
    assert eigvals.min() > 0.0


# ---------------------------------------------------------------------------
# 3. Preconditioner Tests
# ---------------------------------------------------------------------------


def test_jacobi_and_identity_preconditioners():
    K, b, pattern, mask, _ = _build_2d_poisson_q1(10, 10)
    ident = IdentityPreconditioner()
    np.testing.assert_allclose(np.asarray(jax.jit(ident.apply)(b)), np.asarray(b))

    jac = JacobiPreconditioner.from_csr(K, diag_idx=pattern.diag_idx, constrained_mask=mask)
    z = jax.jit(jac.apply)(b)
    expected = np.asarray(b) / np.diag(np.asarray(K.todense()))
    np.testing.assert_allclose(np.asarray(z), expected, rtol=1e-13, atol=1e-14)


def test_block_jacobi_2d_3d_and_roller_bc():
    # U = 1 falls back to JacobiPreconditioner
    K1, _, _, mask1, _ = _build_2d_poisson_q1(5, 5)
    bj1 = BlockJacobiPreconditioner.from_csr(K1, block_size=1, constrained_mask=mask1)
    assert isinstance(bj1, JacobiPreconditioner)

    # U = 2 with roller BC (one constrained component, one free component on same node!)
    blocks_2d = jnp.array(
        [
            [[4.0, 1.5], [1.5, 3.0]],  # free node
            [[5.0, 2.0], [2.0, 6.0]],  # roller node: ux constrained, uy free
            [[7.0, 1.0], [1.0, 8.0]],  # fully clamped node
        ],
        dtype=jnp.float64,
    )
    mask_2d = jnp.array([False, False, True, False, True, True], dtype=jnp.bool_)
    bj2 = BlockJacobiPreconditioner.from_blocks(blocks_2d, constrained_mask=mask_2d)
    assert isinstance(bj2, BlockJacobiPreconditioner)

    inv_np = np.asarray(bj2.inv_blocks)
    np.testing.assert_allclose(inv_np[0], np.linalg.inv(np.asarray(blocks_2d[0])), atol=1e-13)
    np.testing.assert_allclose(inv_np[1], np.array([[1.0, 0.0], [0.0, 1.0 / 6.0]]), atol=1e-14)
    np.testing.assert_allclose(inv_np[2], np.eye(2), atol=1e-14)

    r2 = jnp.array([1.0, -2.0, 3.0, 4.0, -5.0, 6.0], dtype=jnp.float64)
    z2 = jax.jit(bj2.apply)(r2)
    expected_z2 = np.concatenate(
        [
            np.linalg.solve(np.asarray(blocks_2d[0]), np.array([1.0, -2.0])),
            np.array([3.0, 4.0 / 6.0]),
            np.array([-5.0, 6.0]),
        ]
    )
    np.testing.assert_allclose(np.asarray(z2), expected_z2, atol=1e-13)

    # U = 3 analytical inverse with mixed nodal constraint (x, z constrained; y free)
    rng = np.random.default_rng(123)
    A3 = rng.normal(size=(4, 3, 3))
    B3 = np.einsum("nji,njk->nik", A3, A3) + 2.0 * np.eye(3)[None]
    mask_3d = jnp.array(
        [
            False, False, False,
            True, False, True,
            False, True, False,
            True, True, True,
        ],
        dtype=jnp.bool_,
    )
    bj3 = BlockJacobiPreconditioner.from_blocks(jnp.asarray(B3), constrained_mask=mask_3d)
    inv3 = np.asarray(bj3.inv_blocks)
    np.testing.assert_allclose(inv3[0], np.linalg.inv(B3[0]), atol=1e-12)
    np.testing.assert_allclose(
        inv3[1], np.diag([1.0, 1.0 / B3[1, 1, 1], 1.0]), atol=1e-13
    )
    # Node 2: y constrained, (x, z) free 2x2 sub-block
    sub = B3[2][np.ix_([0, 2], [0, 2])]
    sub_inv = np.linalg.inv(sub)
    expected_2 = np.eye(3)
    expected_2[np.ix_([0, 2], [0, 2])] = sub_inv
    np.testing.assert_allclose(inv3[2], expected_2, atol=1e-12)
    np.testing.assert_allclose(inv3[3], np.eye(3), atol=1e-14)

    # Also test extract_nodal_blocks_csr on real 2D elasticity CSR
    Ke, _, pat_e, mask_e, _ = _build_2d_elasticity_q1(8, 8)
    blocks_csr = extract_nodal_blocks_csr(Ke, 2, rows=pat_e.rows)
    Ke_dense = np.asarray(Ke.todense())
    for node in (0, 5, 20, 40):
        np.testing.assert_allclose(
            np.asarray(blocks_csr[node]),
            Ke_dense[2 * node : 2 * node + 2, 2 * node : 2 * node + 2],
            atol=1e-13,
        )


def test_chebyshev_symmetry_spd_and_convergence():
    K, b, pattern, mask, _ = _build_2d_poisson_q1(32, 32)
    cheb_csr = ChebyshevPreconditioner.from_csr(
        K, diag_idx=pattern.diag_idx, degree=3, constrained_mask=mask
    )
    cheb_mf = ChebyshevPreconditioner.from_operator(
        K.matvec, K.diagonal(pattern.diag_idx), degree=3, constrained_mask=mask
    )

    rng = np.random.default_rng(42)
    x = jnp.asarray(rng.normal(size=b.shape), dtype=jnp.float64)
    y = jnp.asarray(rng.normal(size=b.shape), dtype=jnp.float64)

    Mx = jax.jit(cheb_csr.apply)(x)
    My = jax.jit(cheb_csr.apply)(y)
    Mx_mf = jax.jit(cheb_mf.apply)(x)

    # CSR and matrix-free Chebyshev match identically
    np.testing.assert_allclose(np.asarray(Mx), np.asarray(Mx_mf), rtol=1e-12, atol=1e-13)
    # Strictly symmetric & SPD
    assert abs(float(jnp.dot(Mx, y) - jnp.dot(x, My))) < 1e-11 * float(jnp.linalg.norm(Mx) * jnp.linalg.norm(y))
    assert float(jnp.dot(x, Mx)) > 0.0

    # Compare PCG iterations: Chebyshev (degree 3 AND even degree 4!) beats Jacobi
    jac = JacobiPreconditioner.from_csr(K, diag_idx=pattern.diag_idx, constrained_mask=mask)
    cheb4 = ChebyshevPreconditioner.from_csr(
        K, diag_idx=pattern.diag_idx, degree=4, constrained_mask=mask
    )
    x_jac, info_jac = solve_cg(K.matvec, b, M=jac, rtol=1e-10, atol=1e-12)
    x_cheb, info_cheb = solve_cg(K.matvec, b, M=cheb_csr, rtol=1e-10, atol=1e-12)
    x_cheb4, info_cheb4 = solve_cg(K.matvec, b, M=cheb4, rtol=1e-10, atol=1e-12)
    assert bool(info_jac.converged) and bool(info_cheb.converged) and bool(info_cheb4.converged)
    assert int(info_cheb.iterations) < int(info_jac.iterations)
    assert int(info_cheb4.iterations) <= int(info_cheb.iterations)
    np.testing.assert_allclose(np.asarray(x_cheb), np.asarray(x_jac), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.asarray(x_cheb4), np.asarray(x_jac), rtol=1e-8, atol=1e-10)


def test_amg_symmetry_dirichlet_isolation_and_small_matrix():
    # Small matrix (<= max_coarse_size): 1-level direct Cholesky AMG
    K_small, b_small, _, mask_small, _ = _build_2d_poisson_q1(8, 8)
    amg_small = SmoothedAggregationAMG.from_csr(
        K_small, block_size=1, constrained_mask=mask_small, max_coarse_size=256
    )
    assert amg_small.num_levels == 1
    x_amg, info = solve_cg(K_small.matvec, b_small, M=amg_small, rtol=1e-10)
    assert bool(info.converged)
    assert int(info.iterations) <= 2

    # Multi-level 2D Poisson: check strict symmetry, SPD, and Dirichlet isolation
    K, b, _, mask, _ = _build_2d_poisson_q1(32, 32)
    amg = SmoothedAggregationAMG.from_csr(
        K, block_size=1, constrained_mask=mask, max_coarse_size=64
    )
    assert amg.num_levels >= 3

    rng = np.random.default_rng(99)
    x = jnp.asarray(rng.normal(size=b.shape), dtype=jnp.float64)
    y = jnp.asarray(rng.normal(size=b.shape), dtype=jnp.float64)
    apply_jit = jax.jit(amg.apply)
    Mx = apply_jit(x)
    My = apply_jit(y)

    # Exact symmetry: <Mx, y> == <x, My>
    lhs = float(jnp.dot(Mx, y))
    rhs = float(jnp.dot(x, My))
    assert abs(lhs - rhs) < 1e-11 * max(abs(lhs), abs(rhs), 1.0)
    # Strictly SPD
    assert float(jnp.dot(x, Mx)) > 0.0

    # Exact Dirichlet isolation: M_dd = I, M_df = 0, M_fd = 0
    mask_np = np.asarray(mask)
    x_only_dir = jnp.where(mask, x, 0.0)
    z_only_dir = apply_jit(x_only_dir)
    np.testing.assert_allclose(np.asarray(z_only_dir), np.asarray(x_only_dir), atol=1e-14)
    x_only_free = jnp.where(mask, 0.0, x)
    z_only_free = apply_jit(x_only_free)
    assert float(jnp.max(jnp.abs(z_only_free[mask_np]))) == 0.0

    # Even WITHOUT passing constrained_mask, eliminate_zeros() detects Dirichlet rows!
    amg_auto_dir = SmoothedAggregationAMG.from_csr(K, block_size=1, max_coarse_size=64)
    z_auto = jax.jit(amg_auto_dir.apply)(x_only_dir)
    np.testing.assert_allclose(np.asarray(z_auto), np.asarray(x_only_dir), atol=1e-14)


def test_amg_mesh_independent_iterations_2d_poisson():
    """Verify O(1) mesh-independent PCG iteration counts on 2D Poisson (33^2, 65^2, 129^2)."""
    iters_by_size = {}
    for n in (32, 64, 128):
        K, b, _, mask, _ = _build_2d_poisson_q1(n, n)
        t0 = time.perf_counter()
        amg = SmoothedAggregationAMG.from_csr(K, block_size=1, constrained_mask=mask)
        t_setup = time.perf_counter() - t0

        solve_jit = jax.jit(lambda rhs: solve_cg(K.matvec, rhs, M=amg, rtol=1e-10, atol=1e-12))
        x, info = solve_jit(b)
        jax.block_until_ready(x)

        t1 = time.perf_counter()
        x, info = solve_jit(b)
        jax.block_until_ready(x)
        t_solve = time.perf_counter() - t1

        assert bool(info.converged), f"AMG-PCG failed to converge on {n+1}x{n+1}"
        assert float(info.relative_residual) < 1e-9
        iters_by_size[n + 1] = int(info.iterations)
        print(
            f"\n[2D Poisson {n+1}x{n+1}, {K.shape[0]} DOFs] "
            f"AMG levels={amg.num_levels}, iters={int(info.iterations)}, "
            f"setup={t_setup*1e3:.1f} ms, GPU solve={t_solve*1e3:.2f} ms"
        )

    # Strictly mesh-independent bounded iteration counts across 16x DOF growth!
    for size, iters in iters_by_size.items():
        assert iters <= 25, f"Expected <= 25 AMG-PCG iterations on {size}x{size}, got {iters}"
    assert iters_by_size[129] <= iters_by_size[33] + 8


def test_amg_2d_vector_elasticity_and_near_nullspace():
    """Verify AMG on 2D vector SPD elasticity with clamped + roller BCs."""
    for n in (32, 64):
        K, b, _, mask, coords = _build_2d_elasticity_q1(n, n, roller_bottom=True)
        t0 = time.perf_counter()
        amg = SmoothedAggregationAMG.from_csr(K, block_size=2, constrained_mask=mask)
        t_setup = time.perf_counter() - t0

        solve_jit = jax.jit(lambda rhs: solve_cg(K.matvec, rhs, M=amg, rtol=1e-10, atol=1e-12))
        x, info = solve_jit(b)
        jax.block_until_ready(x)

        t1 = time.perf_counter()
        x, info = solve_jit(b)
        jax.block_until_ready(x)
        t_solve = time.perf_counter() - t1

        assert bool(info.converged)
        assert float(info.relative_residual) < 1e-9
        assert int(info.iterations) <= 45
        print(
            f"\n[2D Elasticity {n+1}x{n+1}, {K.shape[0]} DOFs] "
            f"AMG levels={amg.num_levels}, iters={int(info.iterations)}, "
            f"setup={t_setup*1e3:.1f} ms, GPU solve={t_solve*1e3:.2f} ms"
        )

    # Also test custom 3-mode rigid-body near-nullspace (tx, ty, rotation) on 33x33
    K, b, _, mask, coords = _build_2d_elasticity_q1(32, 32, roller_bottom=True)
    n_nodes = coords.shape[0]
    B_rbm = np.zeros((2 * n_nodes, 3), dtype=np.float64)
    B_rbm[0::2, 0] = 1.0
    B_rbm[1::2, 1] = 1.0
    B_rbm[0::2, 2] = -(coords[:, 1] - 0.5)
    B_rbm[1::2, 2] = coords[:, 0] - 0.5

    amg_rbm = SmoothedAggregationAMG.from_csr(
        K, block_size=2, constrained_mask=mask, near_nullspace=B_rbm
    )
    x_rbm, info_rbm = solve_cg(K.matvec, b, M=amg_rbm, rtol=1e-10, atol=1e-12)
    assert bool(info_rbm.converged)
    assert int(info_rbm.iterations) <= 30
    assert float(info_rbm.relative_residual) < 1e-9


# ---------------------------------------------------------------------------
# 4. Linear Solvers & Automatic Differentiation Tests
# ---------------------------------------------------------------------------


def test_solve_cg_edge_cases_and_ad():
    # Small SPD system for exact dense AD comparison
    A_base = jnp.array(
        [
            [4.0, -1.0, 0.2, 0.0],
            [-1.0, 5.0, -1.2, 0.3],
            [0.2, -1.2, 3.5, -0.8],
            [0.0, 0.3, -0.8, 4.2],
        ],
        dtype=jnp.float64,
    )
    b = jnp.array([1.0, -2.0, 0.5, 3.0], dtype=jnp.float64)

    # Zero RHS edge case
    x_zero, info_zero = solve_cg(lambda v: A_base @ v, jnp.zeros_like(b))
    assert bool(info_zero.converged)
    assert int(info_zero.iterations) == 0
    np.testing.assert_allclose(np.asarray(x_zero), 0.0, atol=1e-15)

    # Non-zero initial guess x0
    x0 = jnp.array([0.1, -0.2, 0.3, 0.4], dtype=jnp.float64)
    x_cg, info_cg = solve_cg(lambda v: A_base @ v, b, x0=x0, rtol=1e-12, atol=1e-14)
    x_ref = jnp.linalg.solve(A_base, b)
    assert bool(info_cg.converged)
    np.testing.assert_allclose(np.asarray(x_cg), np.asarray(x_ref), rtol=1e-10, atol=1e-12)

    # Breakdown guard on indefinite matrix (must not produce NaN)
    A_indef = jnp.diag(jnp.array([-1.0, -2.0, -3.0, -4.0]))
    x_bad, info_bad = solve_cg(lambda v: A_indef @ v, b)
    assert bool(jnp.all(jnp.isfinite(x_bad)))
    assert not bool(info_bad.converged)

    # Forward (jacfwd) and reverse (grad) AD w.r.t. (alpha, b) where A(alpha) = alpha * A_base + I
    def cg_map(alpha, rhs):
        A = alpha * A_base + jnp.eye(4, dtype=jnp.float64)
        M = JacobiPreconditioner.from_diagonal(jnp.diag(A))
        x, _ = solve_cg(lambda v: A @ v, rhs, M=M, rtol=1e-12, atol=1e-14)
        return x

    def ref_map(alpha, rhs):
        A = alpha * A_base + jnp.eye(4, dtype=jnp.float64)
        return jnp.linalg.solve(A, rhs)

    alpha0 = jnp.asarray(1.5, dtype=jnp.float64)
    jac_cg = jax.jit(jax.jacfwd(cg_map, argnums=(0, 1)))(alpha0, b)
    jac_ref = jax.jacfwd(ref_map, argnums=(0, 1))(alpha0, b)
    np.testing.assert_allclose(np.asarray(jac_cg[0]), np.asarray(jac_ref[0]), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(np.asarray(jac_cg[1]), np.asarray(jac_ref[1]), rtol=1e-9, atol=1e-10)

    grad_cg = jax.jit(jax.grad(lambda a, r: jnp.sum(cg_map(a, r) ** 2), argnums=(0, 1)))(alpha0, b)
    grad_ref = jax.grad(lambda a, r: jnp.sum(ref_map(a, r) ** 2), argnums=(0, 1))(alpha0, b)
    np.testing.assert_allclose(np.asarray(grad_cg[0]), np.asarray(grad_ref[0]), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(np.asarray(grad_cg[1]), np.asarray(grad_ref[1]), rtol=1e-9, atol=1e-10)


def test_solve_gmres_nonsymmetric_restarted_and_ad():
    # 2D convection-diffusion non-symmetric CSR with restarts
    A, b = _build_2d_convection_diffusion(20, 20, peclet=25.0)
    jac = JacobiPreconditioner.from_csr(A)
    x_gmres, info = solve_gmres(
        A.matvec, b, M=jac, rtol=1e-10, atol=1e-12, restart=15, max_iter=1000
    )
    assert bool(info.converged)
    true_res = float(jnp.linalg.norm(b - A.matvec(x_gmres)))
    assert true_res / float(jnp.linalg.norm(b)) < 1e-9
    assert abs(true_res - float(info.residual_norm)) < 1e-12

    # Non-symmetric AD test: BOTH jax.jacfwd AND jax.grad!
    A_ns = jnp.array(
        [
            [4.0, 1.5, -0.3, 0.2],
            [-0.8, 3.2, 1.1, -0.4],
            [0.5, -0.6, 5.0, 1.7],
            [-0.2, 0.9, -1.3, 3.8],
        ],
        dtype=jnp.float64,
    )
    b_ns = jnp.array([1.2, -0.7, 2.3, -1.5], dtype=jnp.float64)

    def gmres_map(scale, rhs):
        M_mat = scale * A_ns + jnp.eye(4, dtype=jnp.float64)
        prec = JacobiPreconditioner.from_diagonal(jnp.diag(M_mat))
        x, _ = solve_gmres(
            lambda v: M_mat @ v,
            rhs,
            M=prec,
            rtol=1e-12,
            atol=1e-14,
            restart=3,
            max_iter=100,
        )
        return x

    def ref_ns(scale, rhs):
        M_mat = scale * A_ns + jnp.eye(4, dtype=jnp.float64)
        return jnp.linalg.solve(M_mat, rhs)

    s0 = jnp.asarray(1.25, dtype=jnp.float64)
    jac_gm = jax.jit(jax.jacfwd(gmres_map, argnums=(0, 1)))(s0, b_ns)
    jac_rf = jax.jacfwd(ref_ns, argnums=(0, 1))(s0, b_ns)
    np.testing.assert_allclose(np.asarray(jac_gm[0]), np.asarray(jac_rf[0]), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(np.asarray(jac_gm[1]), np.asarray(jac_rf[1]), rtol=1e-9, atol=1e-10)

    grad_gm = jax.jit(jax.grad(lambda s, r: jnp.sum(gmres_map(s, r) ** 2), argnums=(0, 1)))(s0, b_ns)
    grad_rf = jax.grad(lambda s, r: jnp.sum(ref_ns(s, r) ** 2), argnums=(0, 1))(s0, b_ns)
    np.testing.assert_allclose(np.asarray(grad_gm[0]), np.asarray(grad_rf[0]), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(np.asarray(grad_gm[1]), np.asarray(grad_rf[1]), rtol=1e-9, atol=1e-10)


def test_solve_direct_cholesky_lu_fallback_and_scipy():
    # SPD -> Cholesky on GPU
    K, b, _, _, _ = _build_2d_poisson_q1(10, 10)
    x_cho, info_cho = solve_direct(K, b, symmetric=True)
    x_sp, info_sp = solve_direct(K, b, symmetric=True, backend="scipy")
    assert bool(info_cho.converged) and bool(info_sp.converged)
    np.testing.assert_allclose(np.asarray(x_cho), np.asarray(x_sp), rtol=1e-11, atol=1e-12)

    # Symmetric indefinite -> Cholesky automatically falls back to LU without NaN!
    A_indef = jnp.array([[1.0, 2.0], [2.0, 1.0]], dtype=jnp.float64)
    b2 = jnp.array([3.0, 3.0], dtype=jnp.float64)
    x_indef, info_indef = jax.jit(lambda A, rhs: solve_direct(A, rhs, symmetric=True))(A_indef, b2)
    assert bool(info_indef.converged)
    np.testing.assert_allclose(np.asarray(x_indef), np.array([1.0, 1.0]), atol=1e-13)

    # Non-symmetric direct + AD
    A_ns = jnp.array([[3.0, 1.0], [-0.5, 2.5]], dtype=jnp.float64)
    g_dir = jax.grad(lambda A: jnp.sum(solve_direct(A, b2, symmetric=False)[0] ** 2))(A_ns)
    g_ref = jax.grad(lambda A: jnp.sum(jnp.linalg.solve(A, b2) ** 2))(A_ns)
    np.testing.assert_allclose(np.asarray(g_dir), np.asarray(g_ref), rtol=1e-12, atol=1e-13)


def test_solve_linear_auto_policy_and_ad_safety():
    cfg = LinearSolverConfig()
    # Small CSR -> direct
    assert resolve_solver_choices(
        256, cfg, is_csr=True, symmetric=True, block_size=1,
        has_diag=True, has_nodal_blocks=False, reuse_operator=False, traced=False,
    ) == ("direct", "none")
    # Medium scalar & vector CSR (single-shot) -> cg + chebyshev (zero host transfer!)
    assert resolve_solver_choices(
        5000, cfg, is_csr=True, symmetric=True, block_size=1,
        has_diag=True, has_nodal_blocks=False, reuse_operator=False, traced=False,
    ) == ("cg", "chebyshev")
    assert resolve_solver_choices(
        5000, cfg, is_csr=True, symmetric=True, block_size=2,
        has_diag=True, has_nodal_blocks=False, reuse_operator=False, traced=False,
    ) == ("cg", "chebyshev")
    assert resolve_solver_choices(
        30000, cfg, is_csr=True, symmetric=True, block_size=1,
        has_diag=True, has_nodal_blocks=False, reuse_operator=False, traced=False,
    ) == ("cg", "chebyshev")
    # Huge CSR (> 100k) or reuse_operator=True -> cg + amg
    assert resolve_solver_choices(
        120000, cfg, is_csr=True, symmetric=True, block_size=1,
        has_diag=True, has_nodal_blocks=False, reuse_operator=False, traced=False,
    ) == ("cg", "amg")
    assert resolve_solver_choices(
        5000, cfg, is_csr=True, symmetric=True, block_size=2,
        has_diag=True, has_nodal_blocks=False, reuse_operator=True, traced=False,
    ) == ("cg", "amg")
    # Inside JAX trace -> auto picks Chebyshev, while explicit AMG stays AMG (no silent downgrade)
    assert resolve_solver_choices(
        120000, cfg, is_csr=True, symmetric=True, block_size=1,
        has_diag=True, has_nodal_blocks=False, reuse_operator=True, traced=True,
    ) == ("cg", "chebyshev")
    assert resolve_solver_choices(
        120000, LinearSolverConfig(method="cg", preconditioner="amg"),
        is_csr=True, symmetric=True, block_size=2,
        has_diag=True, has_nodal_blocks=False, reuse_operator=True, traced=True,
    ) == ("cg", "amg")

    # End-to-end AD through solve_linear on CSRMatrix with auto preconditioner
    K, b, pattern, mask, _ = _build_2d_poisson_q1(24, 24)  # 625 DOFs -> CG + Chebyshev

    def solve_scaled(scale):
        K_s = K.scaled(scale)
        x, _ = solve_linear(
            K_s,
            b,
            LinearSolverConfig(method="cg", preconditioner="auto", rtol=1e-11, atol=1e-13),
            diag_idx=pattern.diag_idx,
            constrained_mask=mask,
        )
        return x

    s = jnp.asarray(2.0, dtype=jnp.float64)
    x_val = solve_scaled(s)
    # Since K_s(s) = s * K, x(s) = (1/s) x(1), so dx/ds = -(1/s) x(s)!
    dx_ds_fwd = jax.jacfwd(solve_scaled)(s)
    np.testing.assert_allclose(np.asarray(dx_ds_fwd), np.asarray(-x_val / s), rtol=1e-7, atol=1e-9)
    g_rev = jax.grad(lambda sc: jnp.sum(solve_scaled(sc) ** 2))(s)
    expected_g = float(2.0 * jnp.dot(x_val, -x_val / s))
    assert abs(float(g_rev) - expected_g) / abs(expected_g) < 1e-7


def test_amg_deterministic_shapes_and_scaled_fp32_chebyshev():
    """Verify deterministic AMG pytree shapes (zero JIT cache busting) and scale-invariant FP32 Chebyshev."""
    # 1. Repeated GPU assembly + AMG setup must yield identical pytree treedef and leaf shapes
    for builder, bsz in [(_build_2d_poisson_q1, 1), (_build_2d_elasticity_q1, 2)]:
        ref_td = None
        ref_shapes = None
        for _ in range(4):
            K, _, _, mask, _ = builder(32, 32)
            amg = SmoothedAggregationAMG.from_csr(K, block_size=bsz, constrained_mask=mask)
            leaves, td = jax.tree_util.tree_flatten(amg)
            shapes = [(a.shape, a.dtype) for a in leaves]
            if ref_td is None:
                ref_td, ref_shapes = td, shapes
            else:
                assert td == ref_td
                assert shapes == ref_shapes

    # 2. Scale-invariant FP32 Chebyshev inside FP64 PCG must converge to 1e-10 at extreme scales (E=1e11, 1e-11)
    K, b, pattern, mask, _ = _build_2d_poisson_q1(32, 32)
    assert K.ell_data is not None and K.ell_indices is not None
    x_ref, info_ref = solve_cg(K.matvec, b, rtol=1e-12, atol=1e-14)
    assert bool(info_ref.converged)

    for scale in (1e11, 1e-11, 1e-25):
        K_s = apply_dirichlet_csr(K.scaled(jnp.asarray(scale, dtype=jnp.float64)), pattern, mask)
        b_s = jnp.where(mask, 0.0, b * scale)
        cheb32 = ChebyshevPreconditioner.from_csr(
            K_s,
            diag_idx=pattern.diag_idx,
            degree=6,
            eig_ratio=0.025,
            constrained_mask=mask,
            work_dtype="float32",
        )
        x_s, info_s = jax.jit(lambda rhs: solve_cg(K_s.matvec, rhs, M=cheb32, rtol=1e-10, atol=1e-300))(b_s)
        assert bool(info_s.converged)
        assert float(info_s.relative_residual) < 1e-9
        np.testing.assert_allclose(np.asarray(x_s), np.asarray(x_ref), rtol=1e-7, atol=1e-9)

        amg32 = SmoothedAggregationAMG.from_csr(
            K_s, block_size=1, constrained_mask=mask, work_dtype="float32"
        )
        x_a, info_a = jax.jit(lambda rhs: solve_cg(K_s.matvec, rhs, M=amg32, rtol=1e-10, atol=1e-300))(b_s)
        assert bool(info_a.converged)
        assert float(info_a.relative_residual) < 1e-9
        np.testing.assert_allclose(np.asarray(x_a), np.asarray(x_ref), rtol=1e-7, atol=1e-9)

    # 2b. Scale-invariant 2x2 and 3x3 BlockJacobiPreconditioner across extreme stiffness scales
    rng = np.random.default_rng(77)
    for u in (2, 3):
        M_raw = rng.normal(size=(8, u, u))
        B_spd = np.einsum("nji,njk->nik", M_raw, M_raw) + 2.0 * np.eye(u)[None]
        for s_val in (1e-50, 1e-11, 1e11, 1e50):
            B_scaled = jnp.asarray(B_spd * s_val, dtype=jnp.float64)
            bj = BlockJacobiPreconditioner.from_blocks(B_scaled)
            prod = jnp.einsum("nij,njk->nik", bj.inv_blocks, B_scaled)
            err = float(jnp.max(jnp.abs(prod - jnp.eye(u)[None])))
            assert err < 1e-12, f"BlockJacobi {u}x{u} failed at scale {s_val}: err={err}"

    # 3. Standalone float32 vector input to FP32-work Chebyshev and AMG must still apply op_scale!
    K_big = K.scaled(jnp.asarray(1e6, dtype=jnp.float64))
    cheb32_big = ChebyshevPreconditioner.from_csr(
        K_big, diag_idx=pattern.diag_idx, degree=4, constrained_mask=mask, work_dtype="float32"
    )
    amg32_big = SmoothedAggregationAMG.from_csr(
        K_big, block_size=1, constrained_mask=mask, work_dtype="float32"
    )
    r64 = jnp.where(mask, 0.0, b * 1e3)
    r32 = r64.astype(jnp.float32)
    np.testing.assert_allclose(
        np.asarray(cheb32_big.apply(r32)),
        np.asarray(cheb32_big.apply(r64).astype(jnp.float32)),
        rtol=1e-4,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        np.asarray(amg32_big.apply(r32)),
        np.asarray(amg32_big.apply(r64).astype(jnp.float32)),
        rtol=1e-4,
        atol=1e-7,
    )

    # 4. Poor initial guess x0 (||b - A x0|| >> ||b|| and b == 0) in CG and GMRES must converge!
    x0_bad = jnp.where(mask, 0.0, jnp.full_like(b, 10.0))
    assert float(jnp.linalg.norm(b - K.matvec(x0_bad))) > 100.0 * float(jnp.linalg.norm(b))
    x_cg_bad, info_cg_bad = solve_cg(K.matvec, b, x0=x0_bad, rtol=1e-9, atol=1e-12, max_iter=1000)
    assert bool(info_cg_bad.converged)
    assert float(info_cg_bad.relative_residual) <= 1e-9

    x_cg_zero_b, info_cg_zero_b = solve_cg(
        K.matvec, jnp.zeros_like(b), x0=x0_bad, rtol=1e-9, atol=1e-10, max_iter=1000
    )
    assert bool(info_cg_zero_b.converged)
    assert float(info_cg_zero_b.residual_norm) <= 1e-10

    A_ns, b_ns = _build_2d_convection_diffusion(10, 10, peclet=15.0)
    x0_ns_bad = jnp.full_like(b_ns, 10.0)
    assert float(jnp.linalg.norm(b_ns - A_ns.matvec(x0_ns_bad))) > 100.0 * float(jnp.linalg.norm(b_ns))
    x_gm_bad, info_gm_bad = solve_gmres(
        A_ns.matvec, b_ns, x0=x0_ns_bad, rtol=1e-9, atol=1e-12, restart=25, max_iter=500
    )
    assert bool(info_gm_bad.converged)
    assert float(info_gm_bad.relative_residual) <= 1e-9

    x_gm_zero_b, info_gm_zero_b = solve_gmres(
        A_ns.matvec, jnp.zeros_like(b_ns), x0=x0_ns_bad, rtol=1e-9, atol=1e-10, restart=25, max_iter=500
    )
    assert bool(info_gm_zero_b.converged)
    assert float(info_gm_zero_b.residual_norm) <= 1e-10


# ---------------------------------------------------------------------------
# 5. Nonlinear Solver, Armijo NaN Guard & Implicit Differentiation Tests
# ---------------------------------------------------------------------------


def test_newton_armijo_nan_guard_neohookean_style():
    """Verify Armijo backtracking rejects NaN trial steps (det F <= 0 analogue) and converges."""
    # R(u) = (1 + u) - 1 / (1 + u) - f = 0, undefined (NaN via log/sqrt) when 1 + u <= 0!
    # At u0 = 0.0, f = -1.5, full Newton step gives u_trial = -0.75 (valid? wait: let's make f = -2.5!)
    # At u0 = 0.0: R(0) = -f = 2.5, R'(0) = 2.0 => full Newton step du = -1.25 => 1 + u_trial = -0.25 < 0 => NaN!
    f_load = jnp.array([-2.5, -3.0, -2.2], dtype=jnp.float64)

    def residual_fn(u, params):
        J = 1.0 + u
        # Mimic Neo-Hookean log(J) returning NaN for J <= 0!
        return params * (J - 1.0 / J + jnp.log(J)) - f_load

    def tangent_solve_fn(u, params, rhs, *, transpose=False):
        J_mat = jax.jacfwd(lambda u_: residual_fn(u_, params))(u)
        return solve_direct(J_mat.T if transpose else J_mat, rhs, symmetric=True)

    u0 = jnp.zeros((3,), dtype=jnp.float64)
    p = jnp.asarray(1.0, dtype=jnp.float64)

    # Without line search, step 1 hits J <= 0 -> NaN -> fails cleanly
    u_nols, info_nols = newton_solve(
        residual_fn,
        tangent_solve_fn,
        u0,
        p,
        NonlinearSolverConfig(line_search=False),
    )
    assert not bool(info_nols.converged)
    assert bool(jnp.all(jnp.isfinite(u_nols)))

    # With Armijo line search + NaN guard, backtracks cleanly and converges to machine precision!
    u_ls, info_ls = newton_solve(
        residual_fn,
        tangent_solve_fn,
        u0,
        p,
        NonlinearSolverConfig(line_search=True, rtol=1e-12, atol=1e-13),
    )
    assert bool(info_ls.converged)
    assert float(info_ls.residual_norm) < 1e-11
    assert bool(jnp.all(1.0 + u_ls > 0.0))


def test_newton_implicit_diff_symmetric_and_nonsymmetric():
    # 1. Symmetric nonlinear system with pytree dict params:
    #    R(u, params) = params["k"] * (A @ u) + params["c"] * u^3 - params["f"] = 0
    A_sym = jnp.array([[3.0, -1.0, 0.0], [-1.0, 3.0, -1.0], [0.0, -1.0, 3.0]], dtype=jnp.float64)

    def res_sym(u, params):
        return params["k"] * (A_sym @ u) + params["c"] * (u ** 3) - params["f"]

    def tang_sym(u, params, rhs, *, transpose=False):
        J = params["k"] * A_sym + jnp.diag(3.0 * params["c"] * (u ** 2))
        return solve_cg(lambda v: J @ v, rhs, rtol=1e-12, atol=1e-14)

    u0 = jnp.zeros((3,), dtype=jnp.float64)
    params = {
        "k": jnp.asarray(1.5, dtype=jnp.float64),
        "c": jnp.asarray(0.8, dtype=jnp.float64),
        "f": jnp.array([1.0, -0.5, 2.0], dtype=jnp.float64),
    }
    cfg = NonlinearSolverConfig(rtol=1e-12, atol=1e-13)

    def solve_sym(p):
        u_star, _ = newton_solve(res_sym, tang_sym, u0, p, cfg, symmetric=True)
        return u_star

    u_star = solve_sym(params)
    assert float(jnp.linalg.norm(res_sym(u_star, params))) < 1e-12

    # Exact analytical IFT Jacobian: du/dp = -J_u^{-1} J_p
    J_u = jax.jacfwd(lambda u_: res_sym(u_, params))(u_star)
    J_p = jax.jacfwd(lambda p_: res_sym(u_star, p_))(params)
    exact_du_dk = -jnp.linalg.solve(J_u, J_p["k"])
    exact_du_dc = -jnp.linalg.solve(J_u, J_p["c"])
    exact_du_df = -jnp.linalg.solve(J_u, J_p["f"])

    # Test BOTH jax.jacfwd AND jax.grad (and under jax.jit!)
    jac_fwd = jax.jit(jax.jacfwd(solve_sym))(params)
    np.testing.assert_allclose(np.asarray(jac_fwd["k"]), np.asarray(exact_du_dk), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(np.asarray(jac_fwd["c"]), np.asarray(exact_du_dc), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(np.asarray(jac_fwd["f"]), np.asarray(exact_du_df), rtol=1e-9, atol=1e-10)

    weights = jnp.array([1.0, -2.0, 0.5], dtype=jnp.float64)
    grad_rev = jax.jit(jax.grad(lambda p: jnp.dot(weights, solve_sym(p))))(params)
    np.testing.assert_allclose(float(grad_rev["k"]), float(jnp.dot(weights, exact_du_dk)), rtol=1e-9)
    np.testing.assert_allclose(float(grad_rev["c"]), float(jnp.dot(weights, exact_du_dc)), rtol=1e-9)
    np.testing.assert_allclose(np.asarray(grad_rev["f"]), np.asarray(weights @ exact_du_df), rtol=1e-9)

    # 2. Non-symmetric nonlinear system solved with GMRES + transpose=True!
    A_ns = jnp.array([[3.0, 1.2, -0.4], [-0.7, 2.8, 0.9], [0.3, -1.1, 3.5]], dtype=jnp.float64)

    def res_ns(u, p):
        return p[0] * (A_ns @ u) + p[1] * jnp.array([u[0] * u[1], u[1] ** 2, u[2] * u[0]]) - jnp.array([1.0, 0.5, -1.0])

    def tang_ns(u, p, rhs, *, transpose=False):
        J = jax.jacfwd(lambda u_: res_ns(u_, p))(u)
        mat = J.T if transpose else J
        return solve_gmres(lambda v: mat @ v, rhs, rtol=1e-12, atol=1e-14, restart=3)

    p_ns = jnp.array([1.4, 0.3], dtype=jnp.float64)

    def solve_ns(p):
        u_s, _ = newton_solve(res_ns, tang_ns, u0, p, cfg, symmetric=False)
        return u_s

    u_ns = solve_ns(p_ns)
    assert float(jnp.linalg.norm(res_ns(u_ns, p_ns))) < 1e-12
    Ju_ns = jax.jacfwd(lambda u_: res_ns(u_, p_ns))(u_ns)
    Jp_ns = jax.jacfwd(lambda p_: res_ns(u_ns, p_))(p_ns)
    exact_jac_ns = -jnp.linalg.solve(Ju_ns, Jp_ns)

    jac_ns_fwd = jax.jit(jax.jacfwd(solve_ns))(p_ns)
    grad_ns_rev = jax.jit(jax.grad(lambda p: jnp.dot(weights, solve_ns(p))))(p_ns)
    np.testing.assert_allclose(np.asarray(jac_ns_fwd), np.asarray(exact_jac_ns), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(np.asarray(grad_ns_rev), np.asarray(weights @ exact_jac_ns), rtol=1e-9, atol=1e-10)
