"""Independent black-box acceptance test suite for mixed-grid batching and top-level JIT.

Independently verifies every Acceptance Criterion in ``ORIGINAL_REQUEST.md`` against
the public ``femx`` and ``jetsci.jax_linear`` APIs:

1. Mixed-element mesh I/O (VTU & Gmsh ``.msh``) for 2D ``triangle+quad`` and
   3D ``tetrahedron+hexahedron`` (degrees 1 & 2).
2. Bulk mixed-grid accuracy on 2D (``triangle+quad``) and 3D (``tetrahedron+hexahedron``,
   both $H^1$-conforming two-block/MPC-coupled and stitched ``box_mixed_tet_hex``)
   across linear CSR, linear matrix-free, nonlinear, constrained, and differentiable solves.
3. Same-shape element batching in ``FunctionSpace.batches`` and zero retracing across
   repeated top-level ``jax.jit`` calls with matching batch shapes.
4. Direct top-level ``jax.jit(Problem.solve)`` across linear CSR, linear matrix-free,
   and nonlinear solves (matching eager results, ``traces == 1``, including 0-arg JIT).
5. Top-level JIT ``Problem.solve_load_steps()`` across ``>= 4`` load steps inside a
   single compiled ``jax.lax.scan`` loop, matching sequential step-by-step references.
6. Dynamic traced ``vertices``, ``dirichlet_values``, and ``neumann_values`` under
   top-level ``jax.jit`` with ``traces == 1``, matching fresh reference solves and
   central finite-difference gradients.
7. Constrained solves (``PeriodicBC`` and ``MultiPointConstraint``) inside ``jax.jit``
   across direct, CSR Jacobi, and matrix-free Jacobi paths with zero CPU SciPy
   round-trips (``to_scipy_csr``) and zero dense $O(N^2)$ constraint reduction (``todense``).
8. Linear, nonlinear, and differentiable (``jax.grad`` and ``differentiable_solve``)
   AMG solves under top-level ``jax.jit`` with zero silent preconditioner downgrade.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
from typing import Any, Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import femx as fx
from femx import (
    CellBlock,
    CellType,
    ConstraintSystem,
    DirichletBC,
    FacetBlock,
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
    Solution,
    SolverConfig,
    box_hex,
    box_mixed_tet_hex,
    box_tet,
    read_mesh,
    rectangle_mixed_tri_quad,
    write_vtu,
)
from jetsci.jax_linear import (
    AMGSymbolicHierarchy,
    CSRMatrix,
    SmoothedAggregationAMG,
)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


@contextmanager
def _isolated_meshio() -> Iterator[None]:
    """Keep optional ``meshio`` out of ``sys.modules`` if not loaded prior to test.

    Preserves ``tests/test_mesh.py::test_meshio_is_not_eagerly_imported`` regardless
    of pytest alphabetical test collection order.
    """
    pre = {k for k in sys.modules if k == "meshio" or k.startswith("meshio.")}
    try:
        yield
    finally:
        if not pre:
            for mod_key in [
                k for k in list(sys.modules) if k == "meshio" or k.startswith("meshio.")
            ]:
                sys.modules.pop(mod_key, None)


def _meshio_cell_name(cell_type: CellType, degree: int) -> str:
    table = {
        (CellType.INTERVAL, 1): "line",
        (CellType.INTERVAL, 2): "line3",
        (CellType.TRIANGLE, 1): "triangle",
        (CellType.TRIANGLE, 2): "triangle6",
        (CellType.QUAD, 1): "quad",
        (CellType.QUAD, 2): "quad9",
        (CellType.TETRAHEDRON, 1): "tetra",
        (CellType.TETRAHEDRON, 2): "tetra10",
        (CellType.HEXAHEDRON, 1): "hexahedron",
        (CellType.HEXAHEDRON, 2): "hexahedron27",
    }
    return table[(cell_type, degree)]


def _make_conforming_two_block_3d_tet_hex(
    nx: int = 2, ny: int = 2, nz: int = 2, *, degree: int = 1
) -> Mesh:
    """Build an $H^1$-conforming 3D mixed ``Mesh`` with both HEXAHEDRON and TETRAHEDRON blocks.

    Combines a hexahedral block on ``[0, 0.5] x [0, 1]^2`` and a tetrahedral block on
    ``[0.6, 1.1] x [0, 1]^2`` inside a single ``Mesh`` so both 3D element shapes are
    assembled and solved simultaneously with exact $H^1$ conformity.
    """
    m_hex = box_hex(
        nx, ny, nz, bounds=((0.0, 0.5), (0.0, 1.0), (0.0, 1.0)), degree=degree
    )
    m_tet = box_tet(
        nx, ny, nz, bounds=((0.6, 1.1), (0.0, 1.0), (0.0, 1.0)), degree=degree
    )
    v_offset = m_hex.n_vertices
    verts = np.vstack([m_hex.vertices, m_tet.vertices])
    hex_blk = CellBlock(CellType.HEXAHEDRON, degree, m_hex.cells)
    tet_blk = CellBlock(CellType.TETRAHEDRON, degree, m_tet.cells + v_offset)
    return Mesh.from_blocks(verts, [hex_blk, tet_blk])


def _rel_err(a: Any, b: Any) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    denom = max(float(np.linalg.norm(bb)), 1.0e-12)
    return float(np.linalg.norm(aa - bb)) / denom


# ===========================================================================
# AC1: Mixed-Element Mesh I/O (VTU and Gmsh .msh)
# ===========================================================================


@pytest.mark.parametrize(
    "kind,degree,expected_types",
    [
        ("2d_tri_quad", 1, {CellType.QUAD, CellType.TRIANGLE}),
        ("2d_tri_quad", 2, {CellType.QUAD, CellType.TRIANGLE}),
        ("3d_tet_hex", 1, {CellType.HEXAHEDRON, CellType.TETRAHEDRON}),
        ("3d_tet_hex", 2, {CellType.HEXAHEDRON, CellType.TETRAHEDRON}),
    ],
)
def test_ac1_mixed_mesh_io_vtu_and_gmsh_roundtrip(
    tmp_path: Path,
    kind: str,
    degree: int,
    expected_types: set[CellType],
) -> None:
    """VTU and Gmsh .msh I/O preserve all cell blocks, connectivity, region tags, and facets."""
    if kind == "2d_tri_quad":
        base = rectangle_mixed_tri_quad(4, 3, degree=degree)
    else:
        base = box_mixed_tet_hex(2, 2, 2, degree=degree)

    # Assign distinct per-block physical tags (10 for block 0, 20 for block 1).
    tagged_blocks = [
        CellBlock(
            cb.cell_type,
            cb.degree,
            cb.cells,
            np.full((cb.n_cells,), 10 * (i + 1), dtype=np.int32),
        )
        for i, cb in enumerate(base.cell_blocks)
    ]
    region_names = {"left_region": 10, "right_region": 20}
    ext_fblocks = base.boundary_facet_blocks()
    tagged_fblocks = [
        FacetBlock(
            fb.cell_type,
            fb.degree,
            fb.facets,
            np.full((fb.n_facets,), 100, dtype=np.int32),
        )
        for fb in ext_fblocks
    ]
    boundary_names = {"exterior": 100}

    mesh = Mesh.from_blocks(
        base.vertices,
        tagged_blocks,
        region_names=region_names,
        facet_blocks=tagged_fblocks,
        boundary_names=boundary_names,
    )
    assert mesh.is_mixed
    assert {b.cell_type for b in mesh.cell_blocks} == expected_types

    with _isolated_meshio():
        # --- 1. VTU round-trip ---
        vtu_path = tmp_path / f"{kind}_p{degree}.vtu"
        write_vtu(
            vtu_path,
            mesh,
            point_data={"u": np.linspace(0.0, 1.0, mesh.n_vertices)},
            cell_data={"elem_id": np.arange(mesh.n_cells, dtype=np.float64)},
        )
        loaded_vtu = read_mesh(vtu_path)
        assert loaded_vtu.is_mixed
        assert loaded_vtu.dim == mesh.dim
        assert loaded_vtu.degree == degree
        assert loaded_vtu.n_vertices == mesh.n_vertices
        assert loaded_vtu.n_cells == mesh.n_cells
        assert len(loaded_vtu.cell_blocks) == 2
        assert {b.cell_type for b in loaded_vtu.cell_blocks} == expected_types
        np.testing.assert_allclose(loaded_vtu.vertices, mesh.vertices, atol=1e-14)

        orig_by_key = {(b.cell_type, b.degree): b for b in mesh.cell_blocks}
        vtu_by_key = {(b.cell_type, b.degree): b for b in loaded_vtu.cell_blocks}
        assert set(vtu_by_key.keys()) == set(orig_by_key.keys())
        for key, ob in orig_by_key.items():
            lb = vtu_by_key[key]
            np.testing.assert_array_equal(lb.cells, ob.cells)
            assert lb.cell_tags is not None and ob.cell_tags is not None
            np.testing.assert_array_equal(lb.cell_tags, ob.cell_tags)

        # --- 2. Gmsh 2.2 (.msh) round-trip with volume + lower-dim facet blocks ---
        meshio = pytest.importorskip("meshio")
        pts3 = mesh.vertices
        if pts3.shape[1] < 3:
            pts3 = np.hstack(
                [pts3, np.zeros((pts3.shape[0], 3 - pts3.shape[1]), dtype=np.float64)]
            )

        mio_cells: list[tuple[str, np.ndarray]] = []
        phys_tags: list[np.ndarray] = []
        geom_tags: list[np.ndarray] = []

        for idx, fb in enumerate(tagged_fblocks, start=1):
            assert fb.cell_type is not None
            assert fb.tags is not None
            mio_cells.append((_meshio_cell_name(fb.cell_type, fb.degree), fb.facets))
            phys_tags.append(fb.tags.astype(np.int32))
            geom_tags.append(np.full((fb.n_facets,), idx, dtype=np.int32))

        for idx, cb in enumerate(mesh.cell_blocks, start=1):
            assert cb.cell_tags is not None
            mio_cells.append((_meshio_cell_name(cb.cell_type, cb.degree), cb.cells))
            phys_tags.append(cb.cell_tags.astype(np.int32))
            geom_tags.append(np.full((cb.n_cells,), idx, dtype=np.int32))

        td = mesh.topological_dim
        field_data = {
            "left_region": np.array([10, td], dtype=np.int32),
            "right_region": np.array([20, td], dtype=np.int32),
            "exterior": np.array([100, td - 1], dtype=np.int32),
        }
        msh_path = tmp_path / f"{kind}_p{degree}.msh"
        mio_mesh = meshio.Mesh(
            points=pts3,
            cells=mio_cells,
            cell_data={"gmsh:physical": phys_tags, "gmsh:geometrical": geom_tags},
            field_data=field_data,
        )
        meshio.write(str(msh_path), mio_mesh, file_format="gmsh22")

        loaded_msh = read_mesh(msh_path)
        assert loaded_msh.is_mixed
        assert loaded_msh.dim == mesh.dim
        assert loaded_msh.degree == degree
        assert loaded_msh.n_vertices == mesh.n_vertices
        assert loaded_msh.n_cells == mesh.n_cells
        assert len(loaded_msh.cell_blocks) == 2
        assert {b.cell_type for b in loaded_msh.cell_blocks} == expected_types
        np.testing.assert_allclose(loaded_msh.vertices, mesh.vertices, atol=1e-14)
        assert loaded_msh.region_names == region_names
        assert loaded_msh.boundary_names == boundary_names

        msh_by_key = {(b.cell_type, b.degree): b for b in loaded_msh.cell_blocks}
        for key, ob in orig_by_key.items():
            lb = msh_by_key[key]
            np.testing.assert_array_equal(lb.cells, ob.cells)
            assert lb.cell_tags is not None and ob.cell_tags is not None
            np.testing.assert_array_equal(lb.cell_tags, ob.cell_tags)

        # All boundary facet shapes (including both TRIANGLE and QUAD faces in 3D) preserved.
        orig_fb_keys = {(fb.cell_type, fb.degree) for fb in tagged_fblocks}
        msh_fb_keys = {(fb.cell_type, fb.degree) for fb in loaded_msh.facet_blocks}
        assert msh_fb_keys == orig_fb_keys
        for fb in loaded_msh.facet_blocks:
            assert fb.tags is not None
            assert np.all(fb.tags == 100)


# ===========================================================================
# AC2: Bulk Mixed-Grid Accuracy (2D tri+quad & 3D tet+hex)
# ===========================================================================


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("operator", ["csr", "matrix_free"])
def test_ac2_2d_mixed_tri_quad_linear_patch_and_convergence(
    degree: int, operator: str
) -> None:
    """2D mixed tri+quad linear CSR and matrix-free solves pass exact patch & convergence tests."""
    k_val = 2.0
    physics = HeatDiffusion(k_val, dim=2)

    if degree == 1:
        exact_u = lambda x: 1.5 + 2.0 * x[:, 0] - 0.75 * x[:, 1]
        exact_grad = lambda x: jnp.broadcast_to(
            jnp.array([2.0, -0.75], dtype=jnp.float64), (x.shape[0], 2)
        )
        q_source = 0.0
    else:
        exact_u = (
            lambda x: 1.0
            + 0.5 * x[:, 0]
            - 0.3 * x[:, 1]
            + 1.2 * x[:, 0] ** 2
            - 0.8 * x[:, 0] * x[:, 1]
            + 0.6 * x[:, 1] ** 2
        )
        exact_grad = lambda x: jnp.column_stack(
            [
                0.5 + 2.4 * x[:, 0] - 0.8 * x[:, 1],
                -0.3 - 0.8 * x[:, 0] + 1.2 * x[:, 1],
            ]
        )
        q_source = -3.6 * k_val

    mesh = rectangle_mixed_tri_quad(4, 3, degree=degree)
    space = FunctionSpace(mesh, n_components=1)
    prob = Problem(
        space,
        physics,
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, exact_u)],
        body_force=q_source,
    )
    cfg = (
        SolverConfig(method="direct", operator="csr")
        if operator == "csr"
        else SolverConfig(
            method="cg", preconditioner="jacobi", operator="matrix_free", rtol=1e-12, atol=1e-14
        )
    )
    sol = prob.solve(cfg)
    assert bool(sol.solver_info.converged)
    assert sol.l2_error(exact_u) < 1e-11
    assert sol.h1_seminorm_error(exact_grad) < 1e-10

    # Smooth manufactured PDE convergence check (CSR path to keep runtime brisk).
    if operator == "csr":
        u_sin = lambda x: jnp.sin(jnp.pi * x[:, 0]) * jnp.sin(jnp.pi * x[:, 1])
        f_sin = lambda x: 2.0 * k_val * (jnp.pi**2) * u_sin(x)
        errs = []
        for n in (4, 8):
            m = rectangle_mixed_tri_quad(n, n, degree=degree)
            sp_n = FunctionSpace(m, n_components=1)
            p_n = Problem(
                sp_n,
                physics,
                dirichlet_bcs=[DirichletBC.on_boundary(m, 0.0)],
                body_force=f_sin,
            )
            s_n = p_n.solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12))
            assert bool(s_n.solver_info.converged)
            errs.append(s_n.l2_error(u_sin))
        expected_ratio = 3.2 if degree == 1 else 6.0
        assert errs[0] / errs[1] > expected_ratio


def test_ac2_2d_mixed_tri_quad_nonlinear_constrained_and_differentiable() -> None:
    """2D mixed tri+quad nonlinear, constrained (PeriodicBC + MPC), and AD solves."""
    mesh = rectangle_mixed_tri_quad(4, 4, degree=1)

    # --- 1. Nonlinear Hyperelasticity affine finite-strain patch test ---
    space_vec = FunctionSpace(mesh, n_components=2)
    hyp = Hyperelasticity(E=100.0, nu=0.3, dim=2)
    exact_disp = lambda x: jnp.column_stack(
        [0.12 * x[:, 0] + 0.03 * x[:, 1], -0.02 * x[:, 0] - 0.05 * x[:, 1]]
    )
    prob_hyp = Problem(
        space_vec,
        hyp,
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, exact_disp)],
    )
    sol_hyp = prob_hyp.solve(SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-12))
    assert bool(sol_hyp.solver_info.converged)
    assert sol_hyp.l2_error(exact_disp) < 1e-11

    # --- 2. Nonlinear temperature-dependent HeatDiffusion exact manufactured solution ---
    space_sc = FunctionSpace(mesh, n_components=1)
    k0_val, alpha_val = 2.0, 0.5
    nl_heat = HeatDiffusion(
        lambda T, p: p["k0"] * (1.0 + p["alpha"] * T),
        dim=2,
        params={
            "k0": jnp.asarray(k0_val, dtype=jnp.float64),
            "alpha": jnp.asarray(alpha_val, dtype=jnp.float64),
        },
    )
    exact_T = lambda x: 1.0 + 0.6 * x[:, 0] + 0.4 * x[:, 1]
    prob_nlh = Problem(
        space_sc,
        nl_heat,
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, exact_T)],
        body_force=-0.52 * k0_val * alpha_val,
    )
    sol_nlh = prob_nlh.solve(SolverConfig(method="gmres", preconditioner="jacobi", rtol=1e-11))
    assert bool(sol_nlh.solver_info.converged)
    assert sol_nlh.l2_error(exact_T) < 1e-11

    # --- 3. Constrained (PeriodicBC in y + interior weighted MultiPointConstraint) ---
    exact_per = lambda x: 1.0 + 0.8 * x[:, 0]
    bc_x0 = DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 0.0), 1.0)
    bc_x1 = DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), 1.8)
    per_y = PeriodicBC.from_matching_boundaries(
        mesh,
        lambda x: np.isclose(x[:, 1], 0.0),
        lambda x: np.isclose(x[:, 1], 1.0),
        shift=(0.0, 1.0),
    )
    # Pick 3 strictly interior nodes (not on x=0, x=1, y=0, y=1).
    verts = mesh.vertices
    interior = np.flatnonzero(
        (verts[:, 0] > 1e-8)
        & (verts[:, 0] < 1.0 - 1e-8)
        & (verts[:, 1] > 1e-8)
        & (verts[:, 1] < 1.0 - 1e-8)
    )
    assert interior.size >= 3
    i_dep, i_1, i_2 = int(interior[0]), int(interior[1]), int(interior[2])
    u_exact_nodes = 1.0 + 0.8 * verts[:, 0]
    mpc_offset = float(u_exact_nodes[i_dep] - 0.4 * u_exact_nodes[i_1] - 0.6 * u_exact_nodes[i_2])
    mpc = MultiPointConstraint(
        dependent_dof=i_dep,
        independent_dofs=(i_1, i_2),
        weights=(0.4, 0.6),
        offset=mpc_offset,
    )
    prob_con = Problem(
        space_sc,
        HeatDiffusion(2.5, dim=2),
        dirichlet_bcs=[bc_x0, bc_x1],
        constraints=[per_y, mpc],
    )
    sol_con = prob_con.solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12))
    assert bool(sol_con.solver_info.converged)
    assert sol_con.l2_error(exact_per) < 1e-11

    # --- 4. Differentiable solve (jax.grad vs central finite differences) ---
    prob_ad = Problem(
        space_sc,
        HeatDiffusion(2.0, dim=2),
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, 0.0)],
        body_force=lambda x: 1.0 + x[:, 0] * x[:, 1],
    )
    diff_cfg = SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14)
    solve_u = prob_ad.differentiable_solve(diff_cfg)

    def loss_fn(k_param: jax.Array) -> jax.Array:
        u = solve_u(k_param)
        return jnp.sum(u * u)

    k_test = jnp.asarray(2.3, dtype=jnp.float64)
    g_ad = float(jax.grad(loss_fn)(k_test))
    eps = 1e-6
    g_fd = float((loss_fn(k_test + eps) - loss_fn(k_test - eps)) / (2.0 * eps))
    assert _rel_err(g_ad, g_fd) < 1e-6


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("operator", ["csr", "matrix_free"])
def test_ac2_3d_mixed_tet_hex_conforming_linear_solves(
    degree: int, operator: str
) -> None:
    """3D $H^1$-conforming mixed tet+hex linear CSR and matrix-free patch tests."""
    k_val = 1.5
    physics = HeatDiffusion(k_val, dim=3)
    mesh = _make_conforming_two_block_3d_tet_hex(2, 2, 2, degree=degree)
    assert mesh.is_mixed
    assert {b.cell_type for b in mesh.cell_blocks} == {
        CellType.HEXAHEDRON,
        CellType.TETRAHEDRON,
    }

    if degree == 1:
        exact_u = lambda x: 1.0 + 0.7 * x[:, 0] - 0.4 * x[:, 1] + 0.9 * x[:, 2]
        q_source = 0.0
    else:
        exact_u = (
            lambda x: 1.0
            + 0.5 * x[:, 0] ** 2
            - 0.3 * x[:, 1] ** 2
            + 0.4 * x[:, 2] ** 2
            + 0.2 * x[:, 0] * x[:, 1]
            - 0.1 * x[:, 1] * x[:, 2]
        )
        # -div(k grad u) = -k * (1.0 - 0.6 + 0.8) = -1.2 * k
        q_source = -1.2 * k_val

    space = FunctionSpace(mesh, n_components=1)
    prob = Problem(
        space,
        physics,
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, exact_u)],
        body_force=q_source,
    )
    cfg = (
        SolverConfig(method="cg", preconditioner="jacobi", operator="csr", rtol=1e-12, atol=1e-14)
        if operator == "csr"
        else SolverConfig(
            method="cg", preconditioner="jacobi", operator="matrix_free", rtol=1e-12, atol=1e-14
        )
    )
    sol = prob.solve(cfg)
    assert bool(sol.solver_info.converged)
    assert sol.l2_error(exact_u) < 1e-10


def test_ac2_3d_mixed_tet_hex_nonlinear_constrained_and_differentiable() -> None:
    """3D mixed tet+hex nonlinear, constrained (PeriodicBC + cross-block MPC), and AD solves."""
    mesh = _make_conforming_two_block_3d_tet_hex(2, 2, 2, degree=1)

    # --- 1. Nonlinear 3D Hyperelasticity affine patch test ---
    space_vec = FunctionSpace(mesh, n_components=3)
    hyp = Hyperelasticity(E=100.0, nu=0.3, dim=3)
    exact_disp = lambda x: jnp.column_stack(
        [
            0.10 * x[:, 0] + 0.02 * x[:, 1],
            -0.03 * x[:, 1] + 0.01 * x[:, 2],
            -0.02 * x[:, 0] - 0.04 * x[:, 2],
        ]
    )
    prob_hyp = Problem(
        space_vec,
        hyp,
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, exact_disp)],
    )
    sol_hyp = prob_hyp.solve(
        SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, nonlinear_rtol=1e-10)
    )
    assert bool(sol_hyp.solver_info.converged)
    assert sol_hyp.l2_error(exact_disp) < 1e-10

    # --- 2. Constrained 3D mixed solve (PeriodicBC in y + cross-block MPC) ---
    space_sc = FunctionSpace(mesh, n_components=1)
    exact_u = lambda x: 1.0 + 0.6 * x[:, 0] + 0.3 * x[:, 2]
    verts = mesh.vertices
    dir_mask = (
        np.isclose(verts[:, 0], 0.0)
        | np.isclose(verts[:, 0], 0.5)
        | np.isclose(verts[:, 0], 0.6)
        | np.isclose(verts[:, 0], 1.1)
        | np.isclose(verts[:, 2], 0.0)
        | np.isclose(verts[:, 2], 1.0)
    )
    bc_dir = DirichletBC(nodes=np.flatnonzero(dir_mask), value=exact_u)
    per_y = PeriodicBC.from_matching_boundaries(
        mesh,
        lambda x: np.isclose(x[:, 1], 0.0),
        lambda x: np.isclose(x[:, 1], 1.0),
        shift=(0.0, 1.0, 0.0),
    )
    # Tie an interior tet node to an interior hex node with exact analytical offset.
    hex_int = np.flatnonzero(
        (verts[:, 0] > 0.05) & (verts[:, 0] < 0.45)
        & (verts[:, 1] > 0.05) & (verts[:, 1] < 0.95)
        & (verts[:, 2] > 0.05) & (verts[:, 2] < 0.95)
    )
    tet_int = np.flatnonzero(
        (verts[:, 0] > 0.65) & (verts[:, 0] < 1.05)
        & (verts[:, 1] > 0.05) & (verts[:, 1] < 0.95)
        & (verts[:, 2] > 0.05) & (verts[:, 2] < 0.95)
    )
    assert hex_int.size >= 1 and tet_int.size >= 1
    u_exact_np = 1.0 + 0.6 * verts[:, 0] + 0.3 * verts[:, 2]
    mpc = MultiPointConstraint(
        dependent_dof=int(tet_int[0]),
        independent_dofs=(int(hex_int[0]),),
        weights=(1.0,),
        offset=float(u_exact_np[tet_int[0]] - u_exact_np[hex_int[0]]),
    )
    prob_con = Problem(
        space_sc,
        HeatDiffusion(2.0, dim=3),
        dirichlet_bcs=[bc_dir],
        constraints=[per_y, mpc],
    )
    sol_con = prob_con.solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12))
    assert bool(sol_con.solver_info.converged)
    assert sol_con.l2_error(exact_u) < 1e-10

    # --- 3. Differentiable 3D mixed solve (jax.grad vs central FD) ---
    prob_ad = Problem(
        space_sc,
        HeatDiffusion(1.8, dim=3),
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, 0.0)],
        body_force=lambda x: 1.0 + 0.5 * x[:, 0] + x[:, 2],
    )
    solve_u = prob_ad.differentiable_solve(
        SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14)
    )
    loss_fn = lambda k_in: jnp.sum(solve_u(k_in) ** 2)
    k0 = jnp.asarray(1.8, dtype=jnp.float64)
    g_ad = float(jax.grad(loss_fn)(k0))
    eps = 1e-6
    g_fd = float((loss_fn(k0 + eps) - loss_fn(k0 - eps)) / (2.0 * eps))
    assert _rel_err(g_ad, g_fd) < 1e-6


def test_ac2_3d_stitched_box_mixed_tet_hex_patch_and_convergence() -> None:
    """Stitched box_mixed_tet_hex passes deg-1 linear, deg-2 zero-flux quadratic, & convergence."""
    # Deg-1 exact linear patch test
    m1 = box_mixed_tet_hex(2, 2, 2, degree=1)
    assert m1.is_mixed
    exact_lin = lambda x: 1.0 + 0.7 * x[:, 0] - 0.4 * x[:, 1] + 0.9 * x[:, 2]
    p1 = Problem(
        FunctionSpace(m1, n_components=1),
        HeatDiffusion(1.5, dim=3),
        dirichlet_bcs=[DirichletBC.on_boundary(m1, exact_lin)],
    )
    s1 = p1.solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12))
    assert bool(s1.solver_info.converged)
    assert s1.l2_error(exact_lin) < 1e-11

    # Deg-2 exact zero-normal-flux quadratic patch test (du/dx = 0 on x = 0.5 interface)
    m2 = box_mixed_tet_hex(2, 2, 2, degree=2)
    k_val = 1.5
    exact_q2 = (
        lambda x: (x[:, 0] - 0.5) ** 2
        + 0.4 * x[:, 1] ** 2
        - 0.3 * x[:, 2] ** 2
        + 0.2 * x[:, 1] * x[:, 2]
        + 1.0
    )
    # -div(k grad u) = -k * (2.0 + 0.8 - 0.6) = -2.2 * k
    p2 = Problem(
        FunctionSpace(m2, n_components=1),
        HeatDiffusion(k_val, dim=3),
        dirichlet_bcs=[DirichletBC.on_boundary(m2, exact_q2)],
        body_force=-2.2 * k_val,
    )
    s2 = p2.solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12))
    assert bool(s2.solver_info.converged)
    assert s2.l2_error(exact_q2) < 1e-10

    # Smooth PDE convergence on stitched box_mixed_tet_hex
    u_sin = (
        lambda x: jnp.sin(jnp.pi * x[:, 0])
        * jnp.sin(jnp.pi * x[:, 1])
        * jnp.sin(jnp.pi * x[:, 2])
    )
    f_sin = lambda x: 3.0 * k_val * (jnp.pi**2) * u_sin(x)
    errs = []
    for n in (2, 4):
        m = box_mixed_tet_hex(n, n, n, degree=1)
        p = Problem(
            FunctionSpace(m, n_components=1),
            HeatDiffusion(k_val, dim=3),
            dirichlet_bcs=[DirichletBC.on_boundary(m, 0.0)],
            body_force=f_sin,
        )
        s = p.solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11))
        assert bool(s.solver_info.converged)
        errs.append(s.l2_error(u_sin))
    assert errs[1] < 0.5 * errs[0]


# ===========================================================================
# AC3: Same-Shape Batching & Zero Retracing
# ===========================================================================


def test_ac3_same_shape_batching_and_no_retracing() -> None:
    """FunctionSpace.batches groups same-shape elements with zero retracing under jax.jit."""
    # Verify coalescing when duplicate same-shape blocks are passed to Mesh.from_blocks.
    base2d = rectangle_mixed_tri_quad(4, 3, degree=1)
    q_blk, t_blk = base2d.cell_blocks
    split = q_blk.n_cells // 2
    coalesced = Mesh.from_blocks(
        base2d.vertices,
        [
            CellBlock(CellType.QUAD, 1, q_blk.cells[:split]),
            CellBlock(CellType.TRIANGLE, 1, t_blk.cells),
            CellBlock(CellType.QUAD, 1, q_blk.cells[split:]),
        ],
    )
    space2d = FunctionSpace(coalesced, n_components=1)
    assert space2d.is_mixed
    assert len(space2d.batches) == 2
    assert {(b.cell_type, b.degree) for b in space2d.batches} == {
        (CellType.QUAD, 1),
        (CellType.TRIANGLE, 1),
    }
    assert sum(b.n_elements for b in space2d.batches) == coalesced.n_cells
    for b in space2d.batches:
        assert b.cells.ndim == 2 and b.cells.shape[0] == b.n_elements

    # 3D mixed batching check
    mesh3d = box_mixed_tet_hex(2, 2, 2, degree=1)
    space3d = FunctionSpace(mesh3d, n_components=1)
    assert space3d.is_mixed
    assert len(space3d.batches) == 2
    assert {(b.cell_type, b.degree) for b in space3d.batches} == {
        (CellType.HEXAHEDRON, 1),
        (CellType.TETRAHEDRON, 1),
    }
    assert sum(b.n_elements for b in space3d.batches) == mesh3d.n_cells

    # Repeated top-level JIT calls with matching batch shapes must trace exactly once.
    for mesh_case, sp_case in ((coalesced, space2d), (mesh3d, space3d)):
        prob = Problem(
            sp_case,
            HeatDiffusion(1.0, dim=mesh_case.dim),
            dirichlet_bcs=[DirichletBC.on_boundary(mesh_case, 0.0)],
            body_force=1.0,
        )
        cfg = SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11)
        traces = {"count": 0}

        @jax.jit
        def run(k_val: jax.Array) -> Solution:
            traces["count"] += 1
            return prob.solve(cfg, params=k_val)

        s1 = run(jnp.asarray(1.0, dtype=jnp.float64))
        s2 = run(jnp.asarray(2.0, dtype=jnp.float64))
        s3 = run(jnp.asarray(4.0, dtype=jnp.float64))
        assert traces["count"] == 1
        np.testing.assert_allclose(np.asarray(s2.u), 0.5 * np.asarray(s1.u), rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(np.asarray(s3.u), 0.25 * np.asarray(s1.u), rtol=1e-9, atol=1e-11)


# ===========================================================================
# AC4: Top-Level jax.jit(Problem.solve)
# ===========================================================================


@pytest.mark.parametrize("mode", ["linear_csr", "linear_matrix_free", "nonlinear_newton"])
def test_ac4_top_level_jit_problem_solve(mode: str) -> None:
    """Direct jax.jit(Problem.solve) succeeds across linear CSR, matrix-free, & nonlinear."""
    mesh = rectangle_mixed_tri_quad(4, 3, degree=1)

    if mode in ("linear_csr", "linear_matrix_free"):
        space = FunctionSpace(mesh, n_components=1)
        prob = Problem(
            space,
            HeatDiffusion(2.0, dim=2),
            dirichlet_bcs=[DirichletBC.on_boundary(mesh, 0.0)],
            body_force=lambda x: 1.0 + 2.0 * x[:, 0] * (1.0 - x[:, 1]),
        )
        cfg = (
            SolverConfig(method="cg", preconditioner="jacobi", operator="csr", rtol=1e-12)
            if mode == "linear_csr"
            else SolverConfig(
                method="cg", preconditioner="jacobi", operator="matrix_free", rtol=1e-12
            )
        )
        p_vals = [
            jnp.asarray(1.5, dtype=jnp.float64),
            jnp.asarray(2.5, dtype=jnp.float64),
            jnp.asarray(3.5, dtype=jnp.float64),
        ]
    else:
        space = FunctionSpace(mesh, n_components=2)
        prob = Problem(
            space,
            Hyperelasticity(E=100.0, nu=0.3, dim=2),
            dirichlet_bcs=[
                DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 0.0), (0.0, 0.0))
            ],
            neumann_bcs=[
                NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 0], 1.0), (3.0, 0.5))
            ],
        )
        cfg = SolverConfig(
            method="cg",
            preconditioner="jacobi",
            operator="csr",
            rtol=1e-11,
            nonlinear_rtol=1e-10,
            nonlinear_atol=1e-11,
        )
        p_vals = [
            {"E": jnp.asarray(90.0, dtype=jnp.float64), "nu": jnp.asarray(0.28, dtype=jnp.float64)},
            {"E": jnp.asarray(110.0, dtype=jnp.float64), "nu": jnp.asarray(0.30, dtype=jnp.float64)},
            {"E": jnp.asarray(130.0, dtype=jnp.float64), "nu": jnp.asarray(0.32, dtype=jnp.float64)},
        ]

    traces = {"count": 0}

    @jax.jit
    def jitted_solve(p_in: Any, scale_in: jax.Array) -> Solution:
        traces["count"] += 1
        return prob.solve(cfg, params=p_in, load_scale=scale_in)

    scales = [
        jnp.asarray(0.5, dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray(1.25, dtype=jnp.float64),
    ]
    for p_val, sc in zip(p_vals, scales):
        sol_jit = jitted_solve(p_val, sc)
        sol_eager = prob.solve(cfg, params=p_val, load_scale=sc)
        assert isinstance(sol_jit, Solution)
        assert bool(sol_jit.solver_info.converged)
        np.testing.assert_allclose(
            np.asarray(sol_jit.u), np.asarray(sol_eager.u), rtol=1e-10, atol=1e-11
        )
    assert traces["count"] == 1

    # Also verify 0-argument jax.jit (ambient trace without any traced function arguments).
    zero_arg_traces = {"count": 0}

    @jax.jit
    def jitted_zero_arg() -> Solution:
        zero_arg_traces["count"] += 1
        return prob.solve(cfg)

    sol_0 = jitted_zero_arg()
    sol_0_again = jitted_zero_arg()
    sol_0_eager = prob.solve(cfg)
    assert zero_arg_traces["count"] == 1
    np.testing.assert_allclose(
        np.asarray(sol_0.u), np.asarray(sol_0_eager.u), rtol=1e-10, atol=1e-11
    )
    np.testing.assert_allclose(
        np.asarray(sol_0_again.u), np.asarray(sol_0_eager.u), rtol=1e-10, atol=1e-11
    )


# ===========================================================================
# AC5: Top-Level JIT Problem.solve_load_steps()
# ===========================================================================


def test_ac5_top_level_jit_solve_load_steps() -> None:
    """solve_load_steps compiles >= 4 steps into a single JIT scan matching step-by-step refs."""
    mesh = rectangle_mixed_tri_quad(4, 3, degree=1)
    space = FunctionSpace(mesh, n_components=2)
    prob = Problem(
        space,
        Hyperelasticity(E=100.0, nu=0.3, dim=2),
        dirichlet_bcs=[
            DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 0.0), (0.0, 0.0))
        ],
        neumann_bcs=[
            NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 0], 1.0), (6.0, 1.0))
        ],
    )
    cfg = SolverConfig(
        method="cg",
        preconditioner="jacobi",
        operator="csr",
        rtol=1e-11,
        nonlinear_rtol=1e-10,
        nonlinear_atol=1e-11,
    )

    outer_traces = {"count": 0}

    @jax.jit
    def run_steps(scales_in: jax.Array, p_in: Any) -> LoadStepSolutions:
        outer_traces["count"] += 1
        return prob.solve_load_steps(scales_in, cfg, params=p_in)

    scales_a = jnp.array([0.2, 0.4, 0.6, 0.8, 1.0], dtype=jnp.float64)
    scales_b = jnp.array([0.15, 0.35, 0.55, 0.75, 0.95], dtype=jnp.float64)
    p_def = prob.physics.default_params()

    sols_a = run_steps(scales_a, p_def)
    sols_b = run_steps(scales_b, p_def)
    assert outer_traces["count"] == 1
    assert isinstance(sols_a, LoadStepSolutions)
    assert len(sols_a) == 5
    assert sols_a.u.shape == (5, mesh.n_vertices, 2)
    np.testing.assert_allclose(np.asarray(sols_a[-1].u), np.asarray(sols_a[4].u), atol=0.0)
    assert not np.allclose(np.asarray(sols_a[-1].u), np.asarray(sols_b[-1].u))

    # Compare every step against sequential step-by-step reference solves.
    prev_u = None
    for k, sc in enumerate(np.asarray(scales_a)):
        ref_k = prob.solve(cfg, load_scale=float(sc), u0=prev_u)
        assert bool(sols_a[k].solver_info.converged)
        np.testing.assert_allclose(
            np.asarray(sols_a[k].u), np.asarray(ref_k.u), rtol=1e-10, atol=1e-11
        )
        prev_u = ref_k.u_flat

    # Prove scan body is traced ONCE independent of n_steps (4 vs 8 steps).
    space_sc = FunctionSpace(mesh, n_components=1)
    k_trace_calls = {"count": 0}

    def counted_k(T: jax.Array, p: Any) -> jax.Array:
        k_trace_calls["count"] += 1
        return p["k0"] * (1.0 + p["alpha"] * T)

    prob_scan = Problem(
        space_sc,
        HeatDiffusion(
            counted_k,
            dim=2,
            params={"k0": jnp.asarray(2.0), "alpha": jnp.asarray(0.25)},
        ),
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, 0.0)],
        body_force=1.5,
    )
    cfg_nl = SolverConfig(method="gmres", preconditioner="jacobi", rtol=1e-11)

    k_trace_calls["count"] = 0
    _ = jax.jit(lambda s: prob_scan.solve_load_steps(s, cfg_nl))(
        jnp.linspace(0.25, 1.0, 4, dtype=jnp.float64)
    )
    calls_4 = k_trace_calls["count"]
    assert calls_4 > 0

    k_trace_calls["count"] = 0
    _ = jax.jit(lambda s: prob_scan.solve_load_steps(s, cfg_nl))(
        jnp.linspace(0.125, 1.0, 8, dtype=jnp.float64)
    )
    calls_8 = k_trace_calls["count"]
    assert calls_8 == calls_4, (
        f"Expected O(1) lax.scan trace calls independent of step count, got {calls_4} vs {calls_8}"
    )


# ===========================================================================
# AC6: Dynamic Geometry & BCs Under Top-Level JIT
# ===========================================================================


def test_ac6_dynamic_vertices_and_bcs_under_jit() -> None:
    """Traced vertices, dirichlet_values, and neumann_values run with traces == 1 & exact AD."""
    base_mesh = rectangle_mixed_tri_quad(4, 3, degree=1)
    space = FunctionSpace(base_mesh, n_components=1)
    physics = HeatDiffusion(2.2, dim=2)

    left_pred = lambda x: np.isclose(x[:, 0], 0.0)
    right_pred = lambda x: np.isclose(x[:, 0], 1.0)
    body_fn = lambda x: 1.0 + 0.5 * x[:, 0] + 0.25 * x[:, 1]

    prob = Problem(
        space,
        physics,
        dirichlet_bcs=[DirichletBC.from_predicate(base_mesh, left_pred, 0.0)],
        neumann_bcs=[NeumannBC.on_boundary(base_mesh, right_pred, 1.0)],
        body_force=body_fn,
    )
    cfg = SolverConfig(method="cg", preconditioner="jacobi", operator="csr", rtol=1e-12, atol=1e-14)
    base_verts = jnp.asarray(base_mesh.vertices, dtype=jnp.float64)

    traces = {"count": 0}

    @jax.jit
    def solve_dynamic(
        verts_in: jax.Array, dir_in: jax.Array, neu_in: jax.Array
    ) -> Solution:
        traces["count"] += 1
        return prob.solve(
            cfg,
            vertices=verts_in,
            dirichlet_values=dir_in,
            neumann_values=neu_in,
        )

    def deform(sx: jax.Array, sy: jax.Array, shear: jax.Array) -> jax.Array:
        x = base_verts[:, 0]
        y = base_verts[:, 1]
        return jnp.column_stack([sx * x + shear * y, sy * y])

    cases = [
        (1.0, 1.0, 0.0, 0.5, 1.5),
        (1.3, 0.85, 0.12, -0.4, 2.75),
        (0.8, 1.25, -0.08, 1.2, -0.9),
    ]
    for sx, sy, sh, dval, nval in cases:
        v_cur = deform(
            jnp.asarray(sx, dtype=jnp.float64),
            jnp.asarray(sy, dtype=jnp.float64),
            jnp.asarray(sh, dtype=jnp.float64),
        )
        d_cur = jnp.asarray(dval, dtype=jnp.float64)
        n_cur = jnp.asarray(nval, dtype=jnp.float64)
        sol_dyn = solve_dynamic(v_cur, d_cur, n_cur)
        assert bool(sol_dyn.solver_info.converged)

        # Fresh independent Problem built directly on the deformed mesh and static BCs.
        ref_mesh = Mesh.from_blocks(np.asarray(v_cur, dtype=np.float64), base_mesh.cell_blocks)
        ref_space = FunctionSpace(ref_mesh, n_components=1)
        left_nodes = base_mesh.locate_vertices(left_pred)
        right_fblocks = base_mesh.locate_boundary_facet_blocks(right_pred)
        ref_prob = Problem(
            ref_space,
            physics,
            dirichlet_bcs=[DirichletBC(nodes=left_nodes, value=dval)],
            neumann_bcs=[NeumannBC.on_facets(right_fblocks, value=nval)],
            body_force=body_fn,
        )
        sol_ref = ref_prob.solve(cfg)
        np.testing.assert_allclose(
            np.asarray(sol_dyn.u), np.asarray(sol_ref.u), rtol=1e-10, atol=1e-11
        )

    assert traces["count"] == 1

    # Verify jax.grad wrt dynamic (vertices scale, dirichlet_values, neumann_values) vs central FD.
    def obj(sx: jax.Array, dval: jax.Array, nval: jax.Array) -> jax.Array:
        v = deform(sx, jnp.asarray(1.0, dtype=jnp.float64), jnp.asarray(0.05, dtype=jnp.float64))
        sol = solve_dynamic(v, dval, nval)
        return jnp.sum(sol.u_flat * sol.u_flat)

    pt = (
        jnp.asarray(1.15, dtype=jnp.float64),
        jnp.asarray(0.7, dtype=jnp.float64),
        jnp.asarray(1.8, dtype=jnp.float64),
    )
    grads_ad = jax.grad(obj, argnums=(0, 1, 2))(*pt)
    eps = 1e-6
    for idx in range(3):
        pt_p = list(pt)
        pt_m = list(pt)
        pt_p[idx] = pt[idx] + eps
        pt_m[idx] = pt[idx] - eps
        g_fd = float((obj(*pt_p) - obj(*pt_m)) / (2.0 * eps))
        assert _rel_err(float(grads_ad[idx]), g_fd) < 1e-5


# ===========================================================================
# AC7: Constrained Solves Under Top-Level JIT (Zero SciPy, Zero Dense O(N^2))
# ===========================================================================


def test_ac7_constrained_solves_under_jit_no_scipy_no_dense(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PeriodicBC + MPC solve under jax.jit (direct, CSR Jacobi, MF Jacobi) without SciPy/dense."""
    mesh = rectangle_mixed_tri_quad(4, 4, degree=1)
    space = FunctionSpace(mesh, n_components=1)
    physics = HeatDiffusion(2.0, dim=2)

    bc_x0 = DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 0.0), 0.5)
    bc_x1 = DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), 1.5)
    per_y = PeriodicBC.from_matching_boundaries(
        mesh,
        lambda x: np.isclose(x[:, 1], 0.0),
        lambda x: np.isclose(x[:, 1], 1.0),
        shift=(0.0, 1.0),
    )
    verts = mesh.vertices
    interior = np.flatnonzero(
        (verts[:, 0] > 1e-8)
        & (verts[:, 0] < 1.0 - 1e-8)
        & (verts[:, 1] > 1e-8)
        & (verts[:, 1] < 1.0 - 1e-8)
    )
    i_dep, i_1, i_2 = int(interior[0]), int(interior[1]), int(interior[2])
    mpc = MultiPointConstraint(
        dependent_dof=i_dep,
        independent_dofs=(i_1, i_2),
        weights=(0.35, 0.65),
        offset=0.1,
    )

    prob = Problem(
        space,
        physics,
        dirichlet_bcs=[bc_x0, bc_x1],
        constraints=[per_y, mpc],
        body_force=lambda x: 2.0 + jnp.cos(2.0 * jnp.pi * x[:, 1]),
    )

    # Independent reference via SciPy sparse T^T K T (computed BEFORE monkeypatching!).
    cs = prob.constraint_system
    assert cs is not None
    assert cs.n_reduced < space.n_dofs
    k_ref_val = 2.0
    from femx.fem.assembly import assemble_tangent_csr

    K_full_sp = assemble_tangent_csr(
        space,
        physics,
        space.zeros(),
        jnp.asarray(k_ref_val, dtype=jnp.float64),
        sparsity_pattern=prob.sparsity_pattern,
    ).to_scipy_csr()
    T_sp = cs.T.to_scipy_csr()
    g_np = np.asarray(cs.g, dtype=np.float64)
    f_np = np.asarray(prob.external_load, dtype=np.float64)
    K_red_sp = (T_sp.T @ K_full_sp @ T_sp).tocsc()
    rhs_red_np = T_sp.T @ (f_np - K_full_sp @ g_np)
    u_red_ref = spla.spsolve(K_red_sp, rhs_red_np)
    u_ref_flat = T_sp @ u_red_ref + g_np

    # Pre-warm static topology before enabling runtime SciPy/dense guards.
    _ = prob.sparsity_pattern
    _ = prob.solve(SolverConfig(method="cg", preconditioner="jacobi", operator="csr", rtol=1e-12))

    # Guard 1: Zero CPU SciPy round-trips during traced execution.
    def _forbid_scipy(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("CSRMatrix.to_scipy_csr() must never be called during JIT constrained solve")

    monkeypatch.setattr(CSRMatrix, "to_scipy_csr", _forbid_scipy)

    # Guard 2: Zero dense O(N^2) constraint reduction on any path; zero todense() at all on iterative.
    orig_todense = CSRMatrix.todense
    n_full = space.n_dofs

    def _guarded_todense(forbid_all: bool):
        def _impl(self: CSRMatrix, *args: Any, **kwargs: Any) -> Any:
            if forbid_all:
                raise AssertionError(
                    f"CSRMatrix.todense() forbidden on iterative constrained path (shape={self.shape})"
                )
            if self.shape[0] == n_full or self.shape[1] == n_full:
                raise AssertionError(
                    f"Dense O(N^2) constraint reduction forbidden (todense called on shape={self.shape})"
                )
            return orig_todense(self, *args, **kwargs)

        return _impl

    configs = [
        (
            "direct_csr",
            SolverConfig(method="direct", operator="csr"),
            False,
        ),
        (
            "jacobi_csr",
            SolverConfig(method="cg", preconditioner="jacobi", operator="csr", rtol=1e-12, atol=1e-14),
            True,
        ),
        (
            "jacobi_matrix_free",
            SolverConfig(
                method="cg", preconditioner="jacobi", operator="matrix_free", rtol=1e-12, atol=1e-14
            ),
            True,
        ),
    ]

    for name, cfg, forbid_all_dense in configs:
        monkeypatch.setattr(CSRMatrix, "todense", _guarded_todense(forbid_all_dense))
        traces = {"count": 0}

        @jax.jit
        def run_constrained(k_in: jax.Array) -> Solution:
            traces["count"] += 1
            return prob.solve(cfg, params=k_in)

        sol1 = run_constrained(jnp.asarray(k_ref_val, dtype=jnp.float64))
        sol2 = run_constrained(jnp.asarray(3.0, dtype=jnp.float64))
        assert traces["count"] == 1, f"{name} retraced!"
        assert bool(sol1.solver_info.converged), f"{name} did not converge!"

        u1 = np.asarray(sol1.u_flat, dtype=np.float64)
        np.testing.assert_allclose(u1, u_ref_flat, rtol=1e-10, atol=1e-11)

        # Verify periodic and MPC constraints hold to machine precision.
        np.testing.assert_allclose(
            u1[per_y.slave_nodes], u1[per_y.master_nodes], atol=1e-12
        )
        np.testing.assert_allclose(
            u1[i_dep], 0.35 * u1[i_1] + 0.65 * u1[i_2] + 0.1, atol=1e-12
        )
        assert not np.allclose(np.asarray(sol2.u_flat), u1)


# ===========================================================================
# AC8: Linear, Nonlinear, and Differentiable AMG Under Top-Level JIT
# ===========================================================================


def test_ac8_linear_nonlinear_and_differentiable_amg_under_jit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Linear, nonlinear, and differentiable AMG execute inside jax.jit with zero downgrade."""
    # Spy on AMGSymbolicHierarchy.build_amg and SmoothedAggregationAMG.apply to prove
    # AMG is genuinely built and applied inside top-level JIT and AD (no silent downgrade).
    amg_counters = {"build": 0, "apply": 0}
    orig_build = AMGSymbolicHierarchy.build_amg
    orig_apply = SmoothedAggregationAMG.apply

    def spy_build(self: AMGSymbolicHierarchy, *args: Any, **kwargs: Any) -> SmoothedAggregationAMG:
        amg_counters["build"] += 1
        return orig_build(self, *args, **kwargs)

    def spy_apply(self: SmoothedAggregationAMG, r: jax.Array) -> jax.Array:
        amg_counters["apply"] += 1
        return orig_apply(self, r)

    monkeypatch.setattr(AMGSymbolicHierarchy, "build_amg", spy_build)
    monkeypatch.setattr(SmoothedAggregationAMG, "apply", spy_apply)

    # --- 1. Linear elasticity (vector, multi-level AMG > 256 DOFs) ---
    mesh_lin = rectangle_mixed_tri_quad(14, 14, degree=1)  # 225 nodes -> 450 DOFs
    space_lin = FunctionSpace(mesh_lin, n_components=2)
    prob_lin = Problem(
        space_lin,
        LinearElasticity(E=100.0, nu=0.3, dim=2),
        dirichlet_bcs=[
            DirichletBC.from_predicate(
                mesh_lin, lambda x: np.isclose(x[:, 0], 0.0), (0.0, 0.0)
            )
        ],
        neumann_bcs=[
            NeumannBC.on_boundary(
                mesh_lin, lambda x: np.isclose(x[:, 0], 1.0), (2.0, -0.5)
            )
        ],
    )
    amg_lin_cfg = SolverConfig(
        method="cg", preconditioner="amg", operator="csr", rtol=1e-11, atol=1e-13
    )
    dir_cfg = SolverConfig(method="direct", operator="csr")

    lin_traces = {"count": 0}

    @jax.jit
    def solve_lin_amg(E_in: jax.Array) -> Solution:
        lin_traces["count"] += 1
        return prob_lin.solve(
            amg_lin_cfg,
            params={"E": E_in, "nu": jnp.asarray(0.3, dtype=jnp.float64)},
        )

    amg_counters["build"] = 0
    amg_counters["apply"] = 0
    sol_lin_1 = solve_lin_amg(jnp.asarray(100.0, dtype=jnp.float64))
    sol_lin_2 = solve_lin_amg(jnp.asarray(200.0, dtype=jnp.float64))
    sol_lin_ref = prob_lin.solve(dir_cfg)

    assert lin_traces["count"] == 1
    assert bool(sol_lin_1.solver_info.converged)
    assert sol_lin_1.solver_info.preconditioner == "amg"
    assert amg_counters["build"] >= 1 and amg_counters["apply"] >= 1
    np.testing.assert_allclose(
        np.asarray(sol_lin_1.u), np.asarray(sol_lin_ref.u), rtol=1e-9, atol=1e-10
    )
    np.testing.assert_allclose(
        np.asarray(sol_lin_2.u), 0.5 * np.asarray(sol_lin_1.u), rtol=1e-9, atol=1e-10
    )

    # Differentiable linear AMG via BOTH jax.grad(prob.solve) and differentiable_solve()
    amg_counters["build"] = 0
    amg_counters["apply"] = 0
    diff_lin = prob_lin.differentiable_solve(amg_lin_cfg)
    loss_diff_lin = lambda E_in: jnp.sum(
        diff_lin({"E": E_in, "nu": jnp.asarray(0.3, dtype=jnp.float64)}) ** 2
    )
    loss_jit_lin = lambda E_in: jnp.sum(solve_lin_amg(E_in).u_flat ** 2)

    E0 = jnp.asarray(120.0, dtype=jnp.float64)
    g_diff_lin = float(jax.grad(loss_diff_lin)(E0))
    g_jit_lin = float(jax.grad(loss_jit_lin)(E0))
    assert amg_counters["build"] >= 1 and amg_counters["apply"] >= 1
    eps = 1e-4
    g_fd_lin = float((loss_diff_lin(E0 + eps) - loss_diff_lin(E0 - eps)) / (2.0 * eps))
    assert _rel_err(g_diff_lin, g_fd_lin) < 1e-5
    assert _rel_err(g_jit_lin, g_fd_lin) < 1e-5

    # --- 2. Nonlinear Hyperelasticity + AMG (multi-level > 256 DOFs) ---
    mesh_nl = rectangle_mixed_tri_quad(12, 12, degree=1)  # 169 nodes -> 338 DOFs
    space_nl = FunctionSpace(mesh_nl, n_components=2)
    prob_nl = Problem(
        space_nl,
        Hyperelasticity(E=100.0, nu=0.3, dim=2),
        dirichlet_bcs=[
            DirichletBC.from_predicate(
                mesh_nl, lambda x: np.isclose(x[:, 0], 0.0), (0.0, 0.0)
            )
        ],
        neumann_bcs=[
            NeumannBC.on_boundary(
                mesh_nl, lambda x: np.isclose(x[:, 0], 1.0), (3.0, 0.5)
            )
        ],
    )
    amg_nl_cfg = SolverConfig(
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
    def solve_nl_amg(E_in: jax.Array) -> Solution:
        nl_traces["count"] += 1
        return prob_nl.solve(
            amg_nl_cfg,
            params={"E": E_in, "nu": jnp.asarray(0.3, dtype=jnp.float64)},
        )

    amg_counters["build"] = 0
    amg_counters["apply"] = 0
    sol_nl_1 = solve_nl_amg(jnp.asarray(100.0, dtype=jnp.float64))
    sol_nl_2 = solve_nl_amg(jnp.asarray(125.0, dtype=jnp.float64))
    sol_nl_ref = prob_nl.solve(
        SolverConfig(method="direct", operator="csr", nonlinear_rtol=1e-10, nonlinear_atol=1e-11)
    )

    assert nl_traces["count"] == 1
    assert bool(sol_nl_1.solver_info.converged)
    assert amg_counters["build"] >= 1 and amg_counters["apply"] >= 1
    np.testing.assert_allclose(
        np.asarray(sol_nl_1.u), np.asarray(sol_nl_ref.u), rtol=1e-8, atol=1e-9
    )
    assert not np.allclose(np.asarray(sol_nl_2.u), np.asarray(sol_nl_1.u))

    # Differentiable nonlinear AMG via BOTH jax.grad(prob.solve) and differentiable_solve()
    amg_counters["build"] = 0
    amg_counters["apply"] = 0
    diff_nl = prob_nl.differentiable_solve(amg_nl_cfg)
    loss_diff_nl = lambda E_in: jnp.sum(
        diff_nl({"E": E_in, "nu": jnp.asarray(0.3, dtype=jnp.float64)}) ** 2
    )
    loss_jit_nl = lambda E_in: jnp.sum(solve_nl_amg(E_in).u_flat ** 2)

    E_nl0 = jnp.asarray(110.0, dtype=jnp.float64)
    g_diff_nl = float(jax.grad(loss_diff_nl)(E_nl0))
    g_jit_nl = float(jax.grad(loss_jit_nl)(E_nl0))
    assert amg_counters["build"] >= 1 and amg_counters["apply"] >= 1
    g_fd_nl = float((loss_diff_nl(E_nl0 + eps) - loss_diff_nl(E_nl0 - eps)) / (2.0 * eps))
    assert _rel_err(g_diff_nl, g_fd_nl) < 1e-5
    assert _rel_err(g_jit_nl, g_fd_nl) < 1e-5
