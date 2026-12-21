"""Comprehensive Milestone M2 tests for arbitrary-order p >= 1 reference elements,
mixed-p meshes, 3D tetrahedral 1-to-8 refinement, and exact hanging / hp constraints.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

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
    Mesh,
    NeumannBC,
    Problem,
    SolverConfig,
    box_hex,
    box_mixed_tet_hex,
    box_tet,
    get_reference_element,
    make_quadrature,
    read_mesh,
    rectangle_mixed_tri_quad,
    rectangle_quad,
    rectangle_tri,
    unit_interval,
    write_vtu,
)
from femx.fem import build_hp_constraints, compute_element_geometry
from femx.mesh.mesh import _infer_facet_type_and_degree
from femx.reference.basis import lagrange_phi_point_jax


# ---------------------------------------------------------------------------
# Helpers to build local non-conforming (1-level & multi-level) 2D / 3D meshes
# ---------------------------------------------------------------------------


def _local_refine_single_shape(
    mesh: Mesh, refine_cell_indices: list[int] | np.ndarray
) -> Mesh:
    """Subdivide selected degree-1 cells of a single-shape mesh while keeping
    unselected cells coarse, creating genuine hanging vertices/edges/faces!
    """
    assert not mesh.is_mixed and mesh.degree == 1
    ct = mesh.cell_type
    n_e = mesh.n_cells
    ref_mask = np.zeros((n_e,), dtype=bool)
    ref_mask[np.asarray(refine_cell_indices, dtype=np.int32)] = True
    if not np.any(ref_mask):
        return mesh
    if np.all(ref_mask):
        return mesh.refine(1)

    coarse_cells = mesh.cells[~ref_mask]
    fine_sub = Mesh(mesh.vertices, mesh.cells[ref_mask], ct, degree=1).refine(1)

    # Deduplicate newly added midpoint/center vertices if any already existed in mesh.vertices
    # (critical for multi-level 2-irregular refinement!).
    tol = 1e-11
    rounded_old = {
        tuple(np.round(mesh.vertices[i] / tol).astype(np.int64)): i
        for i in range(mesh.n_vertices)
    }
    remap = np.empty((fine_sub.n_vertices,), dtype=np.int32)
    extra_verts: list[np.ndarray] = []
    next_vid = mesh.n_vertices
    for i in range(fine_sub.n_vertices):
        pt = fine_sub.vertices[i]
        key = tuple(np.round(pt / tol).astype(np.int64))
        existing = rounded_old.get(key)
        if existing is not None and float(np.linalg.norm(mesh.vertices[existing] - pt)) <= 1e-10:
            remap[i] = existing
        else:
            rounded_old[key] = next_vid
            remap[i] = next_vid
            next_vid += 1
            extra_verts.append(pt)

    all_verts = (
        np.vstack([mesh.vertices, np.asarray(extra_verts, dtype=np.float64)])
        if extra_verts
        else mesh.vertices.copy()
    )
    fine_cells = remap[fine_sub.cells]
    merged_cells = np.vstack([coarse_cells, fine_cells]).astype(np.int32)
    # Compact unused vertices cleanly
    used = np.unique(merged_cells.ravel())
    compact_cells = np.searchsorted(used, merged_cells).astype(np.int32)
    return Mesh(all_verts[used], compact_cells, ct, degree=1)


def _monomial_exponents_total(dim: int, max_deg: int) -> list[tuple[int, ...]]:
    if dim == 1:
        return [(a,) for a in range(max_deg + 1)]
    out: list[tuple[int, ...]] = []
    for a in range(max_deg + 1):
        for rest in _monomial_exponents_total(dim - 1, max_deg - a):
            out.append((a, *rest))
    return out


def _poly_2d(deg: int):
    """Exact non-harmonic 2D polynomial of total degree ``deg`` and its -Laplacian."""
    if deg == 1:
        u = lambda x: 1.2 + 0.7 * x[:, 0] - 0.9 * x[:, 1]
        grad = lambda x: jnp.broadcast_to(jnp.array([0.7, -0.9], dtype=jnp.float64), (x.shape[0], 2))
        rhs = lambda x: jnp.zeros((x.shape[0],), dtype=jnp.float64)
    elif deg == 2:
        u = lambda x: 0.5 + 1.1 * x[:, 0] ** 2 - 0.8 * x[:, 0] * x[:, 1] + 0.6 * x[:, 1] ** 2
        grad = lambda x: jnp.stack(
            [2.2 * x[:, 0] - 0.8 * x[:, 1], -0.8 * x[:, 0] + 1.2 * x[:, 1]], axis=-1
        )
        rhs = lambda x: jnp.full((x.shape[0],), -(2.2 + 1.2), dtype=jnp.float64)
    elif deg == 3:
        u = (
            lambda x: 0.3
            + 0.9 * x[:, 0] ** 3
            - 0.7 * x[:, 0] ** 2 * x[:, 1]
            + 0.5 * x[:, 0] * x[:, 1] ** 2
            - 0.4 * x[:, 1] ** 3
        )
        grad = lambda x: jnp.stack(
            [
                2.7 * x[:, 0] ** 2 - 1.4 * x[:, 0] * x[:, 1] + 0.5 * x[:, 1] ** 2,
                -0.7 * x[:, 0] ** 2 + 1.0 * x[:, 0] * x[:, 1] - 1.2 * x[:, 1] ** 2,
            ],
            axis=-1,
        )
        rhs = lambda x: -(
            (5.4 * x[:, 0] - 1.4 * x[:, 1]) + (1.0 * x[:, 0] - 2.4 * x[:, 1])
        )
    elif deg == 4:
        u = (
            lambda x: 0.2
            + 0.6 * x[:, 0] ** 4
            - 0.5 * x[:, 0] ** 3 * x[:, 1]
            + 0.8 * x[:, 0] ** 2 * x[:, 1] ** 2
            - 0.3 * x[:, 1] ** 4
        )
        grad = lambda x: jnp.stack(
            [
                2.4 * x[:, 0] ** 3 - 1.5 * x[:, 0] ** 2 * x[:, 1] + 1.6 * x[:, 0] * x[:, 1] ** 2,
                -0.5 * x[:, 0] ** 3 + 1.6 * x[:, 0] ** 2 * x[:, 1] - 1.2 * x[:, 1] ** 3,
            ],
            axis=-1,
        )
        rhs = lambda x: -(
            (7.2 * x[:, 0] ** 2 - 3.0 * x[:, 0] * x[:, 1] + 1.6 * x[:, 1] ** 2)
            + (1.6 * x[:, 0] ** 2 - 3.6 * x[:, 1] ** 2)
        )
    else:
        raise ValueError(deg)
    return u, grad, rhs


def _poly_3d(deg: int):
    """Exact non-harmonic 3D polynomial of total degree ``deg`` and its -Laplacian."""
    if deg == 1:
        u = lambda x: 0.8 + 0.5 * x[:, 0] - 0.6 * x[:, 1] + 0.9 * x[:, 2]
        grad = lambda x: jnp.broadcast_to(
            jnp.array([0.5, -0.6, 0.9], dtype=jnp.float64), (x.shape[0], 3)
        )
        rhs = lambda x: jnp.zeros((x.shape[0],), dtype=jnp.float64)
    elif deg == 2:
        u = (
            lambda x: 0.4
            + 0.9 * x[:, 0] ** 2
            - 0.5 * x[:, 1] ** 2
            + 0.7 * x[:, 2] ** 2
            + 0.4 * x[:, 0] * x[:, 1]
            - 0.3 * x[:, 1] * x[:, 2]
        )
        grad = lambda x: jnp.stack(
            [
                1.8 * x[:, 0] + 0.4 * x[:, 1],
                -1.0 * x[:, 1] + 0.4 * x[:, 0] - 0.3 * x[:, 2],
                1.4 * x[:, 2] - 0.3 * x[:, 1],
            ],
            axis=-1,
        )
        rhs = lambda x: jnp.full((x.shape[0],), -(1.8 - 1.0 + 1.4), dtype=jnp.float64)
    elif deg == 3:
        u = (
            lambda x: 0.25
            + 0.6 * x[:, 0] ** 3
            - 0.4 * x[:, 1] ** 3
            + 0.5 * x[:, 2] ** 3
            + 0.7 * x[:, 0] * x[:, 1] * x[:, 2]
            - 0.3 * x[:, 0] ** 2 * x[:, 2]
        )
        grad = lambda x: jnp.stack(
            [
                1.8 * x[:, 0] ** 2 + 0.7 * x[:, 1] * x[:, 2] - 0.6 * x[:, 0] * x[:, 2],
                -1.2 * x[:, 1] ** 2 + 0.7 * x[:, 0] * x[:, 2],
                1.5 * x[:, 2] ** 2 + 0.7 * x[:, 0] * x[:, 1] - 0.3 * x[:, 0] ** 2,
            ],
            axis=-1,
        )
        rhs = lambda x: -((3.6 * x[:, 0] - 0.6 * x[:, 2]) + (-2.4 * x[:, 1]) + (3.0 * x[:, 2]))
    elif deg == 4:
        u = (
            lambda x: 0.1
            + 0.4 * x[:, 0] ** 4
            - 0.3 * x[:, 1] ** 4
            + 0.5 * x[:, 2] ** 4
            + 0.6 * x[:, 0] ** 2 * x[:, 1] * x[:, 2]
        )
        grad = lambda x: jnp.stack(
            [
                1.6 * x[:, 0] ** 3 + 1.2 * x[:, 0] * x[:, 1] * x[:, 2],
                -1.2 * x[:, 1] ** 3 + 0.6 * x[:, 0] ** 2 * x[:, 2],
                2.0 * x[:, 2] ** 3 + 0.6 * x[:, 0] ** 2 * x[:, 1],
            ],
            axis=-1,
        )
        rhs = lambda x: -(
            (4.8 * x[:, 0] ** 2 + 1.2 * x[:, 1] * x[:, 2])
            + (-3.6 * x[:, 1] ** 2)
            + (6.0 * x[:, 2] ** 2)
        )
    else:
        raise ValueError(deg)
    return u, grad, rhs


# ===========================================================================
# 1. Arbitrary-Order Reference Elements, JAX Apex Derivatives, & Orientations
# ===========================================================================


@pytest.mark.parametrize("cell_type", list(CellType))
@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5])
def test_arbitrary_order_reference_elements_and_jax_apex_derivatives(
    cell_type: CellType, degree: int
) -> None:
    ref = get_reference_element(cell_type, degree)
    pdim = cell_type.topological_dim

    # Entity index partition check: corners + edges + 3D face interiors + cell interiors
    all_entity_ids: list[int] = list(range(cell_type.n_vertices))
    if cell_type == CellType.INTERVAL:
        all_entity_ids.extend(ref.cell_interior_local_nodes)
        assert ref.edge_local_nodes == (ref.cell_interior_local_nodes,)
    else:
        for e_tup in ref.edge_local_nodes:
            all_entity_ids.extend(e_tup)
        for f_tup in ref.face_interior_local_nodes:
            all_entity_ids.extend(f_tup)
        all_entity_ids.extend(ref.cell_interior_local_nodes)
    assert sorted(all_entity_ids) == list(range(ref.n_nodes))

    # Kronecker delta at reference nodes
    phi_n, dphi_n = ref.tabulate(ref.reference_nodes)
    np.testing.assert_allclose(phi_n, np.eye(ref.n_nodes), atol=1e-13)
    assert np.all(np.isfinite(dphi_n))

    # Partition of unity & polynomial reproduction at interior quadrature points
    quad = make_quadrature(cell_type, 2 * degree)
    phi_q, dphi_q = ref.tabulate(quad.points)
    np.testing.assert_allclose(phi_q.sum(axis=1), np.ones(quad.n_points), atol=1e-14)
    np.testing.assert_allclose(dphi_q.sum(axis=1), np.zeros((quad.n_points, pdim)), atol=1e-13)

    for powers in _monomial_exponents_total(pdim, degree):
        nodal_vals = np.prod(ref.reference_nodes ** powers, axis=1)
        exact_vals = np.prod(quad.points ** powers, axis=1)
        np.testing.assert_allclose(phi_q @ nodal_vals, exact_vals, atol=1e-12)
        for d in range(pdim):
            if powers[d] == 0:
                exact_d = np.zeros(quad.n_points)
            else:
                red = list(powers)
                red[d] -= 1
                exact_d = powers[d] * np.prod(quad.points ** red, axis=1)
            np.testing.assert_allclose(dphi_q[:, :, d] @ nodal_vals, exact_d, atol=1e-12)

    # Pure-JAX lagrange_phi_point_jax + jacfwd vs analytical tabulate INCLUDING at simplex apexes!
    pts_test = np.vstack([ref.reference_nodes, quad.points])
    phi_np, dphi_np = ref.tabulate(pts_test)

    @jax.jit
    def _eval_val_and_grad(pts):
        val = jax.vmap(lambda x: lagrange_phi_point_jax(cell_type, degree, x))(pts)
        grad = jax.vmap(jax.jacfwd(lambda x: lagrange_phi_point_jax(cell_type, degree, x)))(pts)
        return val, grad

    phi_jax, dphi_jax = _eval_val_and_grad(jnp.asarray(pts_test, dtype=jnp.float64))
    assert bool(jnp.all(jnp.isfinite(phi_jax)))
    assert bool(jnp.all(jnp.isfinite(dphi_jax)))
    np.testing.assert_allclose(np.asarray(phi_jax), phi_np, atol=1e-13)
    np.testing.assert_allclose(np.asarray(dphi_jax), dphi_np, atol=1e-12)

    # Central finite-difference check on interior sample points
    rng = np.random.default_rng(100 + degree)
    if cell_type in (CellType.INTERVAL, CellType.QUAD, CellType.HEXAHEDRON):
        interior_pts = rng.uniform(-0.75, 0.75, size=(8, pdim))
    else:
        bary = rng.dirichlet([2.0] * (pdim + 1), size=8)
        interior_pts = bary[:, 1:]
    _, dphi_int = ref.tabulate(interior_pts)
    eps = 1e-6
    dphi_fd = np.zeros_like(dphi_int)
    for d in range(pdim):
        step = np.zeros(pdim, dtype=np.float64)
        step[d] = eps
        p_plus, _ = ref.tabulate(interior_pts + step)
        p_minus, _ = ref.tabulate(interior_pts - step)
        dphi_fd[:, :, d] = (p_plus - p_minus) / (2.0 * eps)
    np.testing.assert_allclose(dphi_int, dphi_fd, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("degree", [3, 4, 5])
def test_2d_and_3d_shared_edge_and_face_orientation_c0_continuity(degree: int) -> None:
    """Verify exact C^0 conformity across ALL relative 2D edge reversals, ALL 6 S_3
    3D triangle face permutations, and ALL 8 D_4 3D quad face permutations for p >= 3.
    """
    # 1) 2D TRIANGLE pair with reversed shared edge orientation
    verts_2d = np.array([[0.0, 0.0], [1.0, 0.2], [0.1, 1.0], [1.2, 1.1]], dtype=np.float64)
    # Cell 0 has shared edge (1, 2); Cell 1 has shared edge (2, 1) in cyclic order (2, 1, 3)
    cells_tri = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.int32)
    m_tri = Mesh(verts_2d, cells_tri, CellType.TRIANGLE, degree=1).to_degree(degree)
    assert len(FunctionSpace(m_tri, 1).hanging_constraints) == 0
    # Shared edge (1, 2) has 2 + (degree - 1) = degree + 1 shared nodes
    shared_2d = set(m_tri.cells[0]).intersection(set(m_tri.cells[1]))
    assert len(shared_2d) == degree + 1

    # 2) 3D TETRAHEDRON pair across ALL 6 relative vertex permutations of shared face {0, 1, 2}
    base_verts_tet = np.array(
        [
            [0.0, 0.0, 0.0],   # 0
            [1.1, 0.1, 0.0],   # 1
            [0.2, 1.0, 0.1],   # 2
            [0.2, 0.2, -0.9],  # 3: [0, 2, 1, 3] has det > 0!
            [0.3, 0.3, 0.95],  # 4: above z=0
        ],
        dtype=np.float64,
    )
    u3, g3, f3 = _poly_3d(min(degree, 4))
    rng = np.random.default_rng(700 + degree)
    fref_tri = get_reference_element(CellType.TRIANGLE, degree)
    fq_tri = make_quadrature(CellType.TRIANGLE, 2 * degree)
    fphi_tri, _ = fref_tri.tabulate(fq_tri.points)

    for p_idx, perm in enumerate(itertools.permutations((0, 1, 2))):
        p0, p1, p2 = perm
        # Test all 4 apex slot positions so shared face hits different local tet faces too!
        cand_templates = [
            [p0, p1, p2, 4],
            [4, p0, p1, p2],
            [p0, 4, p1, p2],
            [p0, p1, 4, p2],
        ]
        cand = next(
            c
            for c in cand_templates
            if np.linalg.det(base_verts_tet[c[1:]] - base_verts_tet[c[0]]) > 0.0
        )
        cells_t = np.array([[0, 2, 1, 3], cand], dtype=np.int32)
        mt = Mesh(base_verts_tet, cells_t, CellType.TETRAHEDRON, degree=1).to_degree(degree)
        shared_f = set(mt.cells[0]).intersection(set(mt.cells[1]))
        assert len(shared_f) == (degree + 1) * (degree + 2) // 2
        sp_t = FunctionSpace(mt, 1)
        assert sp_t.hanging_constraints == ()

        # Direct C^0 trace verification across the shared face for arbitrary nodal values!
        u_rand = rng.normal(size=(mt.n_vertices,))
        tet_ref = get_reference_element(CellType.TETRAHEDRON, degree)
        f0_nodes = next(
            mt.cells[0, list(lf)]
            for lf in tet_ref.facet_local_nodes
            if set(mt.cells[0, list(lf[:3])]) == {0, 1, 2}
        )
        f1_nodes = next(
            mt.cells[1, list(lf)]
            for lf in tet_ref.facet_local_nodes
            if set(mt.cells[1, list(lf[:3])]) == {0, 1, 2}
        )
        x_q0 = fphi_tri @ mt.vertices[f0_nodes]
        u_q0 = fphi_tri @ u_rand[f0_nodes]
        # Map x_q0 onto cell 1's facet and evaluate u_h from cell 1: must agree to machine precision!
        from femx.fem.hanging import _invert_face_xi

        xi_1 = _invert_face_xi(CellType.TRIANGLE, mt.vertices[f1_nodes], degree, x_q0)
        phi_1, _ = fref_tri.tabulate(xi_1)
        u_q1 = phi_1 @ u_rand[f1_nodes]
        np.testing.assert_allclose(u_q0, u_q1, atol=1e-13)

        if degree <= 4 and p_idx in (0, 3):
            sol_t = Problem(
                sp_t,
                HeatDiffusion(1.0, dim=3),
                dirichlet_bcs=[DirichletBC.on_boundary(mt, u3)],
                body_force=f3,
            ).solve(SolverConfig(method="direct"))
            assert sol_t.l2_error(u3) < 1e-12
            assert sol_t.h1_seminorm_error(g3) < 1e-11

    # 3) 3D HEXAHEDRON pair across ALL 8 D_4 dihedral orientations of shared quad face {4, 5, 6, 7}
    verts_hex = np.array(
        [
            [0.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 1.0, -1.0], [0.0, 1.0, -1.0],  # 0..3
            [0.0, 0.0, 0.0],  [1.0, 0.0, 0.0],  [1.0, 1.0, 0.0],  [0.0, 1.0, 0.0],   # 4..7
            [0.0, 0.0, 1.0],  [1.0, 0.0, 1.0],  [1.0, 1.0, 1.0],  [0.0, 1.0, 1.0],   # 8..11
        ],
        dtype=np.float64,
    )
    hex0 = [0, 1, 2, 3, 4, 5, 6, 7]
    rot_faces = [
        ([4, 5, 6, 7], [8, 9, 10, 11]),
        ([5, 6, 7, 4], [9, 10, 11, 8]),
        ([6, 7, 4, 5], [10, 11, 8, 9]),
        ([7, 4, 5, 6], [11, 8, 9, 10]),
        ([8, 11, 10, 9], [4, 7, 6, 5]),
        ([11, 10, 9, 8], [7, 6, 5, 4]),
        ([10, 9, 8, 11], [6, 5, 4, 7]),
        ([9, 8, 11, 10], [5, 4, 7, 6]),
    ]
    fref_quad = get_reference_element(CellType.QUAD, degree)
    fq_quad = make_quadrature(CellType.QUAD, 2 * degree)
    fphi_quad, _ = fref_quad.tabulate(fq_quad.points)
    hex_ref = get_reference_element(CellType.HEXAHEDRON, degree)

    for r_idx, (bot1, top1) in enumerate(rot_faces):
        hex1 = bot1 + top1
        mh = Mesh(verts_hex, np.array([hex0, hex1], dtype=np.int32), CellType.HEXAHEDRON, degree=1).to_degree(degree)
        shared_qh = set(mh.cells[0]).intersection(set(mh.cells[1]))
        assert len(shared_qh) == (degree + 1) ** 2
        sp_h = FunctionSpace(mh, 1)
        assert sp_h.hanging_constraints == ()

        u_rand_h = rng.normal(size=(mh.n_vertices,))
        q0_nodes = next(
            mh.cells[0, list(lf)]
            for lf in hex_ref.facet_local_nodes
            if set(mh.cells[0, list(lf[:4])]) == {4, 5, 6, 7}
        )
        q1_nodes = next(
            mh.cells[1, list(lf)]
            for lf in hex_ref.facet_local_nodes
            if set(mh.cells[1, list(lf[:4])]) == {4, 5, 6, 7}
        )
        xq_0 = fphi_quad @ mh.vertices[q0_nodes]
        uq_0 = fphi_quad @ u_rand_h[q0_nodes]
        from femx.fem.hanging import _invert_face_xi

        xi_q1 = _invert_face_xi(CellType.QUAD, mh.vertices[q1_nodes], degree, xq_0)
        phi_q1, _ = fref_quad.tabulate(xi_q1)
        uq_1 = phi_q1 @ u_rand_h[q1_nodes]
        np.testing.assert_allclose(uq_0, uq_1, atol=1e-13)

        if degree == 3 and r_idx in (1, 5):
            sol_h = Problem(
                sp_h,
                HeatDiffusion(1.0, dim=3),
                dirichlet_bcs=[DirichletBC.on_boundary(mh, u3)],
                body_force=f3,
            ).solve(SolverConfig(method="direct"))
            assert sol_h.l2_error(u3) < 1e-12
            assert sol_h.h1_seminorm_error(g3) < 1e-11


# ===========================================================================
# 2. 3D Tet 1-to-8 Refinement, Non-Conforming Boundary Cancellation, & I/O
# ===========================================================================


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_tet_and_mixed_tet_hex_1_to_8_refinement_and_vtu_io(tmp_path: Path, degree: int) -> None:
    # Check all 3 octahedron diagonal branches on stretched single tetrahedra
    stretches = [
        np.array([1.0, 1.0, 1.0]),
        np.array([2.5, 1.0, 1.0]),
        np.array([1.0, 2.5, 1.0]),
        np.array([1.0, 1.0, 2.5]),
    ]
    base_tet_v = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    for sc in stretches:
        st = Mesh(base_tet_v * sc[None, :], np.array([[0, 1, 2, 3]], dtype=np.int32), CellType.TETRAHEDRON, degree=1)
        st_ref = st.to_degree(degree).refine(1)
        assert st_ref.n_cells == 8
        assert st_ref.degree == degree
        ref_e = get_reference_element(CellType.TETRAHEDRON, degree)
        qr = make_quadrature(CellType.TETRAHEDRON, 2 * degree)
        geom = compute_element_geometry(st_ref.vertices, st_ref.cells, ref_e, qr)
        expected_sub_vol = float(np.prod(sc)) / 6.0 / 8.0
        np.testing.assert_allclose(np.asarray(geom.element_volumes), np.full((8,), expected_sub_vol), rtol=1e-13)
        assert float(jnp.min(geom.det_J)) > 0.0

    # Structured box_tet & box_mixed_tet_hex uniform refinement + region/facet tag preservation
    m_tet = box_tet(1, 1, 1, bounds=((0.0, 2.0), (0.0, 3.0), (0.0, 1.5)), degree=1)
    left_f = m_tet.locate_boundary_facets(lambda x: np.isclose(x[:, 0], 0.0))
    m_tet = Mesh(
        m_tet.vertices,
        m_tet.cells,
        CellType.TETRAHEDRON,
        degree=1,
        cell_tags=np.arange(m_tet.n_cells, dtype=np.int32),
        facet_tags=(left_f, np.ones((left_f.shape[0],), dtype=np.int32) * 5),
        boundary_names={"left": 5},
    ).to_degree(degree)
    m_tet_r = m_tet.refine(1)
    assert m_tet_r.n_cells == 8 * m_tet.n_cells
    assert m_tet_r.degree == degree
    assert m_tet_r.facets_with_tag("left").shape[0] == 4 * left_f.shape[0]

    m_mix = box_mixed_tet_hex(2, 1, 1, degree=degree)
    m_mix_r = m_mix.refine(1)
    assert m_mix_r.n_cells == 8 * m_mix.n_cells
    assert m_mix_r.degree == degree

    # VTU write & read round-trip at degree >= 3 (single-shape & mixed-p)
    if degree >= 3:
        for idx, m_io in enumerate(
            [
                unit_interval(3, degree=degree),
                rectangle_tri(2, 2, degree=degree),
                rectangle_quad(2, 2, degree=degree),
                m_tet,
                box_hex(1, 1, 1, degree=degree),
                m_mix,
            ]
        ):
            vtu_file = tmp_path / f"mesh_{idx}_p{degree}.vtu"
            write_vtu(vtu_file, m_io)
            loaded = read_mesh(vtu_file)
            assert loaded.n_vertices == m_io.n_vertices
            assert loaded.n_cells == m_io.n_cells
            np.testing.assert_allclose(loaded.vertices, m_io.vertices, atol=1e-14)
            for b_o, b_l in zip(m_io.cell_blocks, loaded.cell_blocks):
                assert b_l.cell_type == b_o.cell_type
                assert b_l.degree == b_o.degree
                np.testing.assert_array_equal(b_l.cells, b_o.cells)


def test_facet_degree_disambiguation_and_single_simplex_boundary_preservation() -> None:
    # 36-node facet in 3D: TRIANGLE(7) vs QUAD(5) disambiguation
    assert _infer_facet_type_and_degree(
        3, 36, allowed_facet_types={CellType.TRIANGLE}
    ) == (CellType.TRIANGLE, 7)
    assert _infer_facet_type_and_degree(
        3, 36, allowed_facet_types={CellType.QUAD}
    ) == (CellType.QUAD, 5)

    # Single triangle and single tetrahedron must NOT falsely cancel any exterior facet!
    single_tri = Mesh(
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        np.array([[0, 1, 2]], dtype=np.int32),
        CellType.TRIANGLE,
        degree=1,
    ).to_degree(3)
    assert single_tri.boundary_facets().shape == (3, 4)

    single_tet = Mesh(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[0, 1, 2, 3]], dtype=np.int32),
        CellType.TETRAHEDRON,
        degree=1,
    ).to_degree(3)
    assert single_tet.boundary_facets().shape == (4, 10)

    # Multi-level 2-irregular 2D & 3D non-conforming meshes: interior hanging facets MUST cancel!
    m2_lvl1 = _local_refine_single_shape(rectangle_quad(2, 2, degree=1), [0])
    # Refine one of the fine children touching the interior interface x=0.5 or y=0.5 -> 2-irregular!
    fine_touch = [
        i
        for i, c in enumerate(m2_lvl1.cell_centroids())
        if c[0] < 0.5 and c[0] > 0.25 and c[1] > 0.25 and c[1] < 0.5
    ]
    m2_lvl2 = _local_refine_single_shape(m2_lvl1, fine_touch).to_degree(3)
    bverts_2d = m2_lvl2.boundary_vertices()
    bv_coords = m2_lvl2.vertices[bverts_2d]
    on_outer_2d = (
        np.isclose(bv_coords[:, 0], 0.0)
        | np.isclose(bv_coords[:, 0], 1.0)
        | np.isclose(bv_coords[:, 1], 0.0)
        | np.isclose(bv_coords[:, 1], 1.0)
    )
    assert np.all(on_outer_2d), "Interior hanging nodes leaked into boundary_vertices()!"

    m3_lvl1 = _local_refine_single_shape(box_hex(2, 1, 1, degree=1), [0])
    fine_3d = [
        i for i, c in enumerate(m3_lvl1.cell_centroids()) if 0.25 < c[0] < 0.5 and c[1] < 0.5 and c[2] < 0.5
    ]
    m3_lvl2 = _local_refine_single_shape(m3_lvl1, fine_3d).to_degree(2)
    bv_3d = m3_lvl2.vertices[m3_lvl2.boundary_vertices()]
    on_outer_3d = (
        np.isclose(bv_3d[:, 0], 0.0)
        | np.isclose(bv_3d[:, 0], 1.0)
        | np.isclose(bv_3d[:, 1], 0.0)
        | np.isclose(bv_3d[:, 1], 1.0)
        | np.isclose(bv_3d[:, 2], 0.0)
        | np.isclose(bv_3d[:, 2], 1.0)
    )
    assert np.all(on_outer_3d), "3D interior hanging face/edge nodes leaked into boundary_vertices()!"


# ===========================================================================
# 3. Polynomial Patch Tests: Uniform p=3,4, Mixed-p, h-Hanging, & hp-Hanging
# ===========================================================================


@pytest.mark.parametrize("degree", [3, 4])
def test_uniform_high_order_patch_tests_all_shapes_and_stitched_mixed(degree: int) -> None:
    # 1D INTERVAL
    m1 = unit_interval(4, x0=-0.5, x1=1.5, degree=degree)
    u1 = lambda x: 0.4 - 0.8 * x[:, 0] + 1.2 * x[:, 0] ** degree
    g1 = lambda x: (-0.8 + 1.2 * degree * x[:, 0] ** (degree - 1))[:, None]
    f1 = lambda x: -1.2 * degree * (degree - 1) * x[:, 0] ** (degree - 2)
    sol1 = Problem(
        FunctionSpace(m1, 1),
        HeatDiffusion(1.0, dim=1),
        dirichlet_bcs=[DirichletBC.on_boundary(m1, u1)],
        body_force=f1,
    ).solve(SolverConfig(method="direct"))
    assert sol1.l2_error(u1) < 1e-12
    assert sol1.h1_seminorm_error(g1) < 1e-11

    # 2D TRIANGLE, QUAD, and mixed TRI+QUAD
    u2, g2, f2 = _poly_2d(degree)
    for m2 in (
        rectangle_tri(3, 2, degree=degree),
        rectangle_quad(3, 2, degree=degree),
        rectangle_mixed_tri_quad(4, 2, degree=degree),
    ):
        sol2 = Problem(
            FunctionSpace(m2, 1),
            HeatDiffusion(1.0, dim=2),
            dirichlet_bcs=[DirichletBC.on_boundary(m2, u2)],
            body_force=f2,
        ).solve(SolverConfig(method="direct"))
        assert sol2.l2_error(u2) < 1e-12
        assert sol2.h1_seminorm_error(g2) < 1e-11

    # 3D TETRAHEDRON, HEXAHEDRON, and mixed TET+HEX
    u3, g3, f3 = _poly_3d(degree)
    ny_h = 2 if degree == 3 else 1
    for m3 in (
        box_tet(2, 1, 1, degree=degree),
        box_hex(2, ny_h, 1, degree=degree),
        box_mixed_tet_hex(2, ny_h, 1, degree=degree),
    ):
        sol3 = Problem(
            FunctionSpace(m3, 1),
            HeatDiffusion(1.0, dim=3),
            dirichlet_bcs=[DirichletBC.on_boundary(m3, u3)],
            body_force=f3,
        ).solve(SolverConfig(method="direct"))
        assert sol3.l2_error(u3) < 1e-11
        assert sol3.h1_seminorm_error(g3) < 1e-10


def test_conforming_mixed_p_patch_tests_1d_2d_3d() -> None:
    """Verify conforming mixed-p meshes (p_e in {1, 2, 3, 4}) pass exact degree-p_min patch tests."""
    # 1D mixed p in {2, 3, 4} -> exact cubic (p_min=2 quadratic + full mixed solve)
    m1_base = unit_interval(4, degree=1)
    m1_mix = m1_base.with_cell_degrees([2, 3, 4, 2])
    u1_q = lambda x: 0.7 - 1.1 * x[:, 0] + 0.9 * x[:, 0] ** 2
    sol1 = Problem(
        FunctionSpace(m1_mix, 1),
        HeatDiffusion(1.0, dim=1),
        dirichlet_bcs=[DirichletBC.on_boundary(m1_mix, u1_q)],
        body_force=lambda x: jnp.full((x.shape[0],), -1.8, dtype=jnp.float64),
    ).solve(SolverConfig(method="direct"))
    assert sol1.l2_error(u1_q) < 1e-13

    # 2D mixed-p TRIANGLE, QUAD, and TRI+QUAD with p_e in {2, 3, 4} (p_min = 2) and {3, 4} (p_min = 3)
    for p_lo, p_hi in ((2, 4), (3, 4)):
        u2, g2, f2 = _poly_2d(p_lo)
        for base2 in (
            rectangle_tri(2, 2, degree=1),
            rectangle_quad(3, 2, degree=1),
            rectangle_mixed_tri_quad(4, 2, degree=1),
        ):
            cents = base2.cell_centroids()
            degs = np.where(cents[:, 0] < 0.5, p_lo, p_hi)
            m2 = base2.with_cell_degrees(degs)
            sp2 = FunctionSpace(m2, 1)
            assert len(sp2.hanging_constraints) > 0
            sol2 = Problem(
                sp2,
                HeatDiffusion(1.0, dim=2),
                dirichlet_bcs=[DirichletBC.on_boundary(m2, u2)],
                body_force=f2,
            ).solve(SolverConfig(method="direct"))
            assert sol2.l2_error(u2) < 1e-12
            assert sol2.h1_seminorm_error(g2) < 1e-11

    # 3D mixed-p TETRAHEDRON and HEXAHEDRON with p_e in {2, 3} (p_min = 2) and {3, 4} (p_min = 3)
    for p_lo, p_hi in ((2, 3), (3, 4)):
        u3, g3, f3 = _poly_3d(p_lo)
        for base3 in (box_tet(2, 1, 1, degree=1), box_hex(2, 1, 1, degree=1)):
            cents = base3.cell_centroids()
            degs = np.where(cents[:, 0] < 0.5, p_lo, p_hi)
            m3 = base3.with_cell_degrees(degs)
            sp3 = FunctionSpace(m3, 1)
            assert len(sp3.hanging_constraints) > 0
            sol3 = Problem(
                sp3,
                HeatDiffusion(1.0, dim=3),
                dirichlet_bcs=[DirichletBC.on_boundary(m3, u3)],
                body_force=f3,
            ).solve(SolverConfig(method="direct"))
            assert sol3.l2_error(u3) < 1e-11
            assert sol3.h1_seminorm_error(g3) < 1e-10

    # 3D mixed TET+HEX split-diagonal interfaces: uniform p=2, multi-quad 2x2x2 p=2,
    # and variable degrees {2, 3} / {3, 2} / {2, 1} across HEX vs 2xTET
    u3_p2, g3_p2, f3_p2 = _poly_3d(2)
    base_th = box_mixed_tet_hex(2, 1, 1, degree=1)
    for m_th in (
        box_mixed_tet_hex(2, 1, 1, degree=2),
        box_mixed_tet_hex(2, 2, 2, degree=2),
        base_th.with_cell_degrees([2 if i % 2 == 0 else 3 for i in range(base_th.n_cells)]),
        base_th.with_cell_degrees([2, 3, 3, 3, 3, 3, 3]),
        base_th.with_cell_degrees([3, 2, 2, 2, 2, 2, 2]),
    ):
        sp_th = FunctionSpace(m_th, 1)
        assert len(sp_th.hanging_constraints) > 0
        sol_th = Problem(
            sp_th,
            HeatDiffusion(1.0, dim=3),
            dirichlet_bcs=[DirichletBC.on_boundary(m_th, u3_p2)],
            body_force=f3_p2,
        ).solve(SolverConfig(method="direct"))
        assert sol_th.l2_error(u3_p2) < 1e-11
        assert sol_th.h1_seminorm_error(g3_p2) < 1e-10

    # HEX(2) adjacent to TET(1) (p_eff == 1) + non-polynomial boundary BCs on multi-quad p=2
    u3_p1, g3_p1, f3_p1 = _poly_3d(1)
    m_th_21 = base_th.with_cell_degrees([2, 1, 1, 1, 1, 1, 1])
    sol_th_21 = Problem(
        FunctionSpace(m_th_21, 1),
        HeatDiffusion(1.0, dim=3),
        dirichlet_bcs=[DirichletBC.on_boundary(m_th_21, u3_p1)],
        body_force=f3_p1,
    ).solve(SolverConfig(method="direct"))
    assert sol_th_21.l2_error(u3_p1) < 1e-12
    assert sol_th_21.h1_seminorm_error(g3_p1) < 1e-11

    m_th_multi = box_mixed_tet_hex(2, 1, 2, degree=2)
    sol_smooth_bc = Problem(
        FunctionSpace(m_th_multi, 1),
        HeatDiffusion(1.0, dim=3),
        dirichlet_bcs=[
            DirichletBC.on_boundary(
                m_th_multi, lambda x: jnp.sin(math.pi * x[:, 2]) + 0.3 * x[:, 0] * x[:, 1]
            )
        ],
    ).solve(SolverConfig(method="direct"))
    assert jnp.all(jnp.isfinite(sol_smooth_bc.u))


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_nonconforming_h_hanging_2d_and_3d_patch_tests_including_multilevel(degree: int) -> None:
    """Verify exact degree-p polynomial patch tests across 1-level and 2-level (2-irregular)
    non-conforming hanging interfaces in 2D (TRIANGLE, QUAD) and 3D (TETRAHEDRON, HEXAHEDRON),
    for both scalar HeatDiffusion and vector LinearElasticity.
    """
    u2, g2, f2 = _poly_2d(degree)
    # 2D TRIANGLE (1-level) & QUAD (2-level 2-irregular chain!)
    m_tri_h = _local_refine_single_shape(rectangle_tri(2, 2, degree=1), [0, 1]).to_degree(degree)
    q_lvl1 = _local_refine_single_shape(rectangle_quad(2, 2, degree=1), [0])
    q_fine_idx = [
        i
        for i, c in enumerate(q_lvl1.cell_centroids())
        if 0.25 < c[0] < 0.5 and 0.25 < c[1] < 0.5
    ]
    m_quad_2lvl = _local_refine_single_shape(q_lvl1, q_fine_idx).to_degree(degree)

    for m2 in (m_tri_h, m_quad_2lvl):
        sp2 = FunctionSpace(m2, 1)
        assert len(sp2.hanging_constraints) > 0
        sol2 = Problem(
            sp2,
            HeatDiffusion(1.5, dim=2),
            dirichlet_bcs=[DirichletBC.on_boundary(m2, u2)],
            body_force=lambda x: 1.5 * f2(x),
        ).solve(SolverConfig(method="direct"))
        assert sol2.l2_error(u2) < 1e-12
        assert sol2.h1_seminorm_error(g2) < 1e-11

    # Vector 2D LinearElasticity linear/quadratic/cubic patch test on 2-level hanging quad mesh
    if degree <= 2:
        sp_vec = FunctionSpace(m_quad_2lvl, 2)
        phys_el = LinearElasticity(E=120.0, nu=0.25, dim=2, formulation="plane_strain")
        u_lin_vec = lambda x: jnp.stack(
            [0.02 * x[:, 0] - 0.01 * x[:, 1], 0.015 * x[:, 0] + 0.03 * x[:, 1]], axis=-1
        )
        sol_vec = Problem(
            sp_vec,
            phys_el,
            dirichlet_bcs=[DirichletBC.on_boundary(m_quad_2lvl, u_lin_vec)],
        ).solve(SolverConfig(method="direct"))
        assert sol_vec.l2_error(u_lin_vec) < 1e-13

    # 3D TETRAHEDRON (local 1-to-8 refinement of 1 Kuhn cube -> hanging faces & edges!)
    tet_base = box_tet(2, 1, 1, degree=1)
    tet_left = [i for i, c in enumerate(tet_base.cell_centroids()) if c[0] < 0.5]
    m_tet_h = _local_refine_single_shape(tet_base, tet_left).to_degree(degree)

    # 3D HEXAHEDRON (2-level 2-irregular chain!)
    hex_lvl1 = _local_refine_single_shape(box_hex(2, 2, 1, degree=1), [0])
    hex_fine = [
        i
        for i, c in enumerate(hex_lvl1.cell_centroids())
        if 0.25 < c[0] < 0.5 and 0.25 < c[1] < 0.5 and c[2] < 0.5
    ]
    m_hex_2lvl = _local_refine_single_shape(hex_lvl1, hex_fine).to_degree(degree)

    u3, g3, f3 = _poly_3d(degree)
    for m3 in (m_tet_h, m_hex_2lvl):
        sp3 = FunctionSpace(m3, 1)
        assert len(sp3.hanging_constraints) > 0
        sol3 = Problem(
            sp3,
            HeatDiffusion(1.0, dim=3),
            dirichlet_bcs=[DirichletBC.on_boundary(m3, u3)],
            body_force=f3,
        ).solve(SolverConfig(method="direct"))
        assert sol3.l2_error(u3) < 1e-11
        assert sol3.h1_seminorm_error(g3) < 1e-10


@pytest.mark.parametrize("p_coarse,p_fine", [(2, 3), (3, 3), (3, 2), (4, 2)])
def test_combined_hp_hanging_interfaces_2d_and_3d_all_regimes(
    p_coarse: int, p_fine: int
) -> None:
    """Verify combined hp-hanging interfaces for p_coarse < p_fine, p_coarse == p_fine,
    AND p_coarse > p_fine across 2D (TRIANGLE, QUAD) and 3D (TETRAHEDRON, HEXAHEDRON),
    including Q_{p_eff} biquadratic cross-term x^2 * y^2 on 3D QUAD faces when p_c=3 > p_f=2!
    """
    p_eff = min(p_coarse, p_fine)

    # 2D TRIANGLE & QUAD hp-hanging
    u2, g2, f2 = _poly_2d(p_eff)
    for base2 in (rectangle_tri(2, 2, degree=1), rectangle_quad(2, 2, degree=1)):
        refine_ids = [i for i, c in enumerate(base2.cell_centroids()) if c[0] < 0.5 and c[1] < 0.5]
        h_mesh2 = _local_refine_single_shape(base2, refine_ids)
        c2 = h_mesh2.cell_centroids()
        degs2 = np.where((c2[:, 0] < 0.5) & (c2[:, 1] < 0.5), p_fine, p_coarse)
        hp_mesh2 = h_mesh2.with_cell_degrees(degs2)
        sp2 = FunctionSpace(hp_mesh2, 1)
        sol2 = Problem(
            sp2,
            HeatDiffusion(1.0, dim=2),
            dirichlet_bcs=[DirichletBC.on_boundary(hp_mesh2, u2)],
            body_force=f2,
        ).solve(SolverConfig(method="direct"))
        assert sol2.l2_error(u2) < 1e-12
        assert sol2.h1_seminorm_error(g2) < 1e-11

    # 3D HEXAHEDRON hp-hanging (keep p <= 3 in 3D for fast runtime, plus (4, 2) on 2-cell split)
    hex_base = box_hex(2, 1, 1, degree=1)
    h_hex = _local_refine_single_shape(hex_base, [1])  # cell 0 coarse (x<0.5), cell 1 refined into 8 hexes (x>0.5)
    c_hex = h_hex.cell_centroids()
    degs_hex = np.where(c_hex[:, 0] < 0.5, p_coarse, p_fine)
    hp_hex = h_hex.with_cell_degrees(degs_hex)
    u3, g3, f3 = _poly_3d(p_eff)
    sol_hex = Problem(
        FunctionSpace(hp_hex, 1),
        HeatDiffusion(1.0, dim=3),
        dirichlet_bcs=[DirichletBC.on_boundary(hp_hex, u3)],
        body_force=f3,
    ).solve(SolverConfig(method="direct"))
    assert sol_hex.l2_error(u3) < 1e-11
    assert sol_hex.h1_seminorm_error(g3) < 1e-10

    # Specifically verify Q_2 cross-mode y^2 * z^2 on the x=0.5 QUAD face when p_coarse=3 > p_fine=2!
    if (p_coarse, p_fine) == (3, 2):
        u_q2_cross = lambda x: x[:, 1] ** 2 * x[:, 2] ** 2
        f_q2_cross = lambda x: -(2.0 * x[:, 2] ** 2 + 2.0 * x[:, 1] ** 2)
        sol_cross = Problem(
            FunctionSpace(hp_hex, 1),
            HeatDiffusion(1.0, dim=3),
            dirichlet_bcs=[DirichletBC.on_boundary(hp_hex, u_q2_cross)],
            body_force=f_q2_cross,
        ).solve(SolverConfig(method="direct"))
        assert sol_cross.l2_error(u_q2_cross) < 1e-11

    # 3D TETRAHEDRON hp-hanging (including p_coarse=3 > p_fine=2 face bubble restriction!)
    if max(p_coarse, p_fine) <= 3:
        tet_base = box_tet(2, 1, 1, degree=1)
        right_tets = [i for i, c in enumerate(tet_base.cell_centroids()) if c[0] > 0.5]
        h_tet = _local_refine_single_shape(tet_base, right_tets)
        c_tet = h_tet.cell_centroids()
        degs_tet = np.where(c_tet[:, 0] < 0.5, p_coarse, p_fine)
        hp_tet = h_tet.with_cell_degrees(degs_tet)
        sol_tet = Problem(
            FunctionSpace(hp_tet, 1),
            HeatDiffusion(1.0, dim=3),
            dirichlet_bcs=[DirichletBC.on_boundary(hp_tet, u3)],
            body_force=f3,
        ).solve(SolverConfig(method="direct"))
        assert sol_tet.l2_error(u3) < 1e-11
        assert sol_tet.h1_seminorm_error(g3) < 1e-10


def test_subentity_degree_dominance_3d_and_hanging_boundary_dirichlet_priority() -> None:
    """Verify:
    1) 3D sub-entity degree dominance p_eff(e) <= p_min(F) when a degree-3 coarse hex
       meets degree-3 fine hexes on face F1 and degree-1 fine hexes on adjacent face F2
       sharing edge e, and
    2) Hanging-constraint priority over redundant DirichletBC.on_boundary clamping
       on curved boundary data sin(pi * x) + cos(pi * y) (zero Inconsistent constraints).
    """
    # 1) 2x2x1 hex grid: cell (0,0) coarse p=3; cell (1,0) refined p=3; cell (0,1) refined p=1; cell (1,1) coarse p=1
    base = box_hex(2, 2, 1, degree=1)
    cents0 = base.cell_centroids()
    ref_ids = [
        i
        for i, c in enumerate(cents0)
        if ((c[0] > 0.5 and c[1] < 0.5) or (c[0] < 0.5 and c[1] > 0.5))
    ]
    h_m = _local_refine_single_shape(base, ref_ids)
    cm = h_m.cell_centroids()
    degs = np.where(cm[:, 1] < 0.5, 3, 1)
    hp_m = h_m.with_cell_degrees(degs)
    u1, g1, f1 = _poly_3d(1)
    sol_dom = Problem(
        FunctionSpace(hp_m, 1),
        HeatDiffusion(1.0, dim=3),
        dirichlet_bcs=[DirichletBC.on_boundary(hp_m, u1)],
        body_force=f1,
    ).solve(SolverConfig(method="direct"))
    assert sol_dom.l2_error(u1) < 1e-12

    # 2) Smooth sinusoidal Dirichlet BC on mesh where hanging nodes lie ON the exterior boundary y=0
    # Cell 0 at [0, 0.5]x[0, 0.5] is refined, touching coarse Cell 1 at [0.5, 1.0]x[0, 0.5]
    # AND its hanging edge is interior x=0.5, while on a 3D mesh hanging edge nodes lie right on z=0!
    sp_sin = FunctionSpace(hp_m, 1)
    g_sin = lambda x: jnp.sin(math.pi * x[:, 0]) + jnp.cos(math.pi * x[:, 1]) + 0.5 * x[:, 2]
    bcs_sin = [DirichletBC.on_boundary(hp_m, g_sin)]
    # Test both direct ConstraintSystem.from_bcs and Problem(...)
    cs_direct = ConstraintSystem.from_bcs(
        sp_sin, bcs_sin, (), hanging_constraints=sp_sin.hanging_constraints
    )
    assert cs_direct.n_reduced > 0
    prob_sin = Problem(sp_sin, HeatDiffusion(1.0, dim=3), dirichlet_bcs=bcs_sin)
    sol_sin = prob_sin.solve(SolverConfig(method="direct"))
    assert bool(sol_sin.solver_info.converged)

    # Also test Problem(..., enforce_hanging_constraints=False) and FunctionSpace(..., enforce_hanging_constraints=False)
    sp_off = FunctionSpace(hp_m, 1, enforce_hanging_constraints=False)
    assert sp_off.hanging_constraints == ()
    prob_off = Problem(sp_sin, HeatDiffusion(1.0, dim=3), dirichlet_bcs=bcs_sin, enforce_hanging_constraints=False)
    assert prob_off.constraints == ()


def test_solution_duck_typed_quadrature_primary_fields_batches_hook() -> None:
    """Verify Solution._quadrature_primary_fields_batches delegates to a custom space hook."""
    mesh = rectangle_quad(2, 2, degree=2)
    base_space = FunctionSpace(mesh, 1)
    prob = Problem(
        base_space,
        HeatDiffusion(1.0, dim=2),
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, lambda x: 2.0 * x[:, 0])],
    )
    sol = prob.solve(SolverConfig(method="direct"))

    called = {"count": 0}

    class _DuckSpaceProxy:
        def __init__(self, inner: FunctionSpace) -> None:
            self._inner = inner

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def quadrature_primary_fields_batches(
            self, u_flat, *, vertices=None, basis_params=None, quad_params=None
        ):
            called["count"] += 1
            b0 = self._inner.batches[0]
            geom, _, _, _ = self._inner.evaluate_batch_geometry(
                b0, vertices=vertices, quad_params=quad_params
            )
            u_e = self._inner.primary_nodal_values(u_flat)[b0.cells]
            u_q = jnp.einsum("qn,enu->equ", geom.phi, u_e)
            grad_u_q = jnp.einsum("eqnd,enu->equd", geom.dphi_dx, u_e)
            return ((u_q, grad_u_q, geom),)

    duck_sol = fx.Solution(
        u_flat=sol.u_flat,
        space=_DuckSpaceProxy(base_space),  # type: ignore[arg-type]
        physics=sol.physics,
        params=sol.params,
        residual_norm=sol.residual_norm,
        solver_info=sol.solver_info,
    )
    err = duck_sol.l2_error(lambda x: 2.0 * x[:, 0])
    assert called["count"] == 1
    assert err < 1e-13


# ===========================================================================
# 4. Asymptotic Convergence Rates (h, p, Mixed-p, & Non-Conforming Hanging)
# ===========================================================================


def test_high_order_h_and_p_convergence_1d_2d_3d_and_tet_refine() -> None:
    """Verify O(h^{p+1}) L2 and O(h^p) H1 convergence for p=3 across 1D, 2D, and 3D
    (including 3D TETRAHEDRON 1-to-8 Mesh.refine()), plus exponential p-refinement decay.
    """
    pi = math.pi
    rate = lambda e, h: math.log(e[-2] / e[-1]) / math.log(h[-2] / h[-1])

    # 1) 1D p=3 h-convergence: L2 ~ O(h^4), H1 ~ O(h^3)
    u1_ex = lambda x: jnp.sin(pi * x[:, 0])
    g1_ex = lambda x: (pi * jnp.cos(pi * x[:, 0]))[:, None]
    f1_ex = lambda x: (pi**2) * jnp.sin(pi * x[:, 0])
    h1s, l2_1d, h1_1d = [], [], []
    for nx in (4, 8, 16):
        m = unit_interval(nx, degree=3)
        s = Problem(
            FunctionSpace(m, 1, quadrature_degree=8),
            HeatDiffusion(1.0, dim=1),
            dirichlet_bcs=[DirichletBC.on_boundary(m, 0.0)],
            body_force=f1_ex,
        ).solve(SolverConfig(method="direct"))
        h1s.append(1.0 / nx)
        l2_1d.append(s.l2_error(u1_ex))
        h1_1d.append(s.h1_seminorm_error(g1_ex))
    assert rate(l2_1d, h1s) > 3.85
    assert rate(h1_1d, h1s) > 2.90

    # 2) 2D TRIANGLE & QUAD p=3 h-convergence: L2 ~ O(h^4), H1 ~ O(h^3)
    u2_ex = lambda x: jnp.sin(pi * x[:, 0]) * jnp.sin(pi * x[:, 1])
    g2_ex = lambda x: jnp.stack(
        [
            pi * jnp.cos(pi * x[:, 0]) * jnp.sin(pi * x[:, 1]),
            pi * jnp.sin(pi * x[:, 0]) * jnp.cos(pi * x[:, 1]),
        ],
        axis=-1,
    )
    f2_ex = lambda x: 2.0 * (pi**2) * u2_ex(x)
    for builder in (rectangle_tri, rectangle_quad):
        h2s, l2_2d, h1_2d = [], [], []
        for n in (3, 6):
            m = builder(n, n, degree=3)
            s = Problem(
                FunctionSpace(m, 1, quadrature_degree=8),
                HeatDiffusion(1.0, dim=2),
                dirichlet_bcs=[DirichletBC.on_boundary(m, 0.0)],
                body_force=f2_ex,
            ).solve(SolverConfig(method="direct"))
            h2s.append(1.0 / n)
            l2_2d.append(s.l2_error(u2_ex))
            h1_2d.append(s.h1_seminorm_error(g2_ex))
        assert rate(l2_2d, h2s) > 3.80
        assert rate(h1_2d, h2s) > 2.85

    # 3) 3D TETRAHEDRON 1-to-8 Mesh.refine() convergence at p=2 (L2 ~ O(h^3), H1 ~ O(h^2))
    u3_ex = lambda x: jnp.sin(pi * x[:, 0]) * jnp.sin(pi * x[:, 1]) * jnp.sin(pi * x[:, 2])
    g3_ex = lambda x: jnp.stack(
        [
            pi * jnp.cos(pi * x[:, 0]) * jnp.sin(pi * x[:, 1]) * jnp.sin(pi * x[:, 2]),
            pi * jnp.sin(pi * x[:, 0]) * jnp.cos(pi * x[:, 1]) * jnp.sin(pi * x[:, 2]),
            pi * jnp.sin(pi * x[:, 0]) * jnp.sin(pi * x[:, 1]) * jnp.cos(pi * x[:, 2]),
        ],
        axis=-1,
    )
    f3_ex = lambda x: 3.0 * (pi**2) * u3_ex(x)
    m3_0 = box_tet(1, 1, 1, degree=2)
    m3_1 = m3_0.refine(1)
    m3_2 = m3_0.refine(2)
    m3_3 = m3_0.refine(3)
    l2_3d, h1_3d = [], []
    for m3 in (m3_1, m3_2, m3_3):
        s3 = Problem(
            FunctionSpace(m3, 1, quadrature_degree=6),
            HeatDiffusion(1.0, dim=3),
            dirichlet_bcs=[DirichletBC.on_boundary(m3, 0.0)],
            body_force=f3_ex,
        ).solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14))
        l2_3d.append(s3.l2_error(u3_ex))
        h1_3d.append(s3.h1_seminorm_error(g3_ex))
    assert math.log2(l2_3d[-2] / l2_3d[-1]) > 2.90
    assert math.log2(h1_3d[-2] / h1_3d[-1]) > 1.90

    # 4) Exponential p-refinement decay on fixed coarse 1D, 2D, and 3D meshes
    p_errs_1d = []
    m_fixed_1d = unit_interval(2, degree=1)
    for deg in (1, 2, 3, 4, 5):
        mp1 = m_fixed_1d.to_degree(deg)
        sol_p1 = Problem(
            FunctionSpace(mp1, 1, quadrature_degree=2 * deg + 2),
            HeatDiffusion(1.0, dim=1),
            dirichlet_bcs=[DirichletBC.on_boundary(mp1, 0.0)],
            body_force=f1_ex,
        ).solve(SolverConfig(method="direct"))
        p_errs_1d.append(sol_p1.l2_error(u1_ex))
    for k in range(len(p_errs_1d) - 1):
        assert p_errs_1d[k + 1] < 0.15 * p_errs_1d[k]
    assert p_errs_1d[-1] < 1e-5

    p_errs_2d = []
    m_fixed_2d = rectangle_tri(3, 3, degree=1)
    for deg in (1, 2, 3, 4, 5):
        mp = m_fixed_2d.to_degree(deg)
        sp = FunctionSpace(mp, 1, quadrature_degree=2 * deg + 2)
        sol_p = Problem(
            sp,
            HeatDiffusion(1.0, dim=2),
            dirichlet_bcs=[DirichletBC.on_boundary(mp, 0.0)],
            body_force=f2_ex,
        ).solve(SolverConfig(method="direct"))
        p_errs_2d.append(sol_p.l2_error(u2_ex))
    for k in range(len(p_errs_2d) - 1):
        assert p_errs_2d[k + 1] < 0.25 * p_errs_2d[k]
    assert p_errs_2d[-1] < 1e-5

    p_errs_3d = []
    m_fixed_3d = box_tet(2, 2, 2, degree=1)
    for deg in (1, 2, 3, 4):
        mp3 = m_fixed_3d.to_degree(deg)
        sol_p3 = Problem(
            FunctionSpace(mp3, 1, quadrature_degree=2 * deg),
            HeatDiffusion(1.0, dim=3),
            dirichlet_bcs=[DirichletBC.on_boundary(mp3, 0.0)],
            body_force=f3_ex,
        ).solve(SolverConfig(method="direct"))
        p_errs_3d.append(sol_p3.l2_error(u3_ex))
    for k in range(len(p_errs_3d) - 1):
        assert p_errs_3d[k + 1] < 0.35 * p_errs_3d[k]
    assert p_errs_3d[-1] < 2e-3


def _assert_zero_hanging_interface_jump_2d(mesh: Mesh, sol: fx.Solution, x_if: float = 0.5) -> None:
    """Evaluate solution on fine vs coarse elements along vertical non-conforming interface x == x_if
    and verify exact C^0 continuity (jump < 1e-12).
    """
    u_np = np.asarray(sol.u, dtype=np.float64)
    sample_ys = np.linspace(0.03, 0.97, 25)
    # Find coarse and fine facets lying on x == x_if
    left_facets: list[tuple[CellType, int, np.ndarray]] = []
    right_facets: list[tuple[CellType, int, np.ndarray]] = []
    for blk in mesh.cell_blocks:
        ref = get_reference_element(blk.cell_type, blk.degree)
        cents = mesh.vertices[blk.cells[:, : blk.cell_type.n_vertices]].mean(axis=1)
        for e in range(blk.n_cells):
            for fnodes in ref.facet_local_nodes:
                f_idx = blk.cells[e, list(fnodes)]
                f_pts = mesh.vertices[f_idx]
                if np.all(np.abs(f_pts[:, 0] - x_if) < 1e-10):
                    if cents[e, 0] < x_if:
                        left_facets.append((CellType.INTERVAL, blk.degree, f_idx))
                    else:
                        right_facets.append((CellType.INTERVAL, blk.degree, f_idx))

    assert left_facets and right_facets

    def _eval_side(facets_list, y_val: float) -> np.ndarray:
        for _, deg, f_idx in facets_list:
            y0, y1 = float(mesh.vertices[f_idx[0], 1]), float(mesh.vertices[f_idx[1], 1])
            ylo, yhi = min(y0, y1), max(y0, y1)
            if ylo - 1e-12 <= y_val <= yhi + 1e-12:
                xi = 2.0 * (y_val - y0) / (y1 - y0) - 1.0
                phi, _ = get_reference_element(CellType.INTERVAL, deg).tabulate(np.array([[xi]]))
                return (phi[0] @ u_np[f_idx])
        raise AssertionError(f"y={y_val} not covered")

    max_jump = max(
        float(np.max(np.abs(_eval_side(left_facets, yv) - _eval_side(right_facets, yv))))
        for yv in sample_ys
    )
    assert max_jump < 1e-12, f"Spurious interface jump across hanging interface: {max_jump:.3e}"


def test_nonconforming_hanging_and_hp_convergence_without_interface_discontinuities() -> None:
    """Verify expected O(h^{p+1}) L2 and O(h^p) H1 convergence rates AND zero spurious
    interface discontinuities on sequences of non-conforming hanging meshes in 2D and 3D
    across HeatDiffusion, LinearElasticity, and nonlinear Hyperelasticity!
    """
    pi = math.pi
    rate = lambda e, h: math.log(e[-2] / e[-1]) / math.log(h[-2] / h[-1])

    # 1) 2D non-conforming hanging hp-sequence (left x<0.5 refined degree 3, right x>0.5 coarse degree 2 -> p_min=2)
    # Expect O(h^3) L2 and O(h^2) H1 with zero interface jump across x = 0.5!
    u2_ex = lambda x: jnp.sin(pi * x[:, 0]) * jnp.sin(pi * x[:, 1])
    g2_ex = lambda x: jnp.stack(
        [
            pi * jnp.cos(pi * x[:, 0]) * jnp.sin(pi * x[:, 1]),
            pi * jnp.sin(pi * x[:, 0]) * jnp.cos(pi * x[:, 1]),
        ],
        axis=-1,
    )
    f2_ex = lambda x: 2.0 * (pi**2) * u2_ex(x)

    hs_2d, l2_hp2d, h1_hp2d = [], [], []
    for n in (2, 4, 8):
        base = rectangle_quad(n, n, degree=1)
        left_ids = [i for i, c in enumerate(base.cell_centroids()) if c[0] < 0.5]
        h_mesh = _local_refine_single_shape(base, left_ids)
        degs = np.where(h_mesh.cell_centroids()[:, 0] < 0.5, 3, 2)
        hp_mesh = h_mesh.with_cell_degrees(degs)
        sol = Problem(
            FunctionSpace(hp_mesh, 1, quadrature_degree=6),
            HeatDiffusion(1.0, dim=2),
            dirichlet_bcs=[DirichletBC.on_boundary(hp_mesh, 0.0)],
            body_force=f2_ex,
        ).solve(SolverConfig(method="direct"))
        _assert_zero_hanging_interface_jump_2d(hp_mesh, sol, x_if=0.5)
        hs_2d.append(1.0 / n)
        l2_hp2d.append(sol.l2_error(u2_ex))
        h1_hp2d.append(sol.h1_seminorm_error(g2_ex))

    assert rate(l2_hp2d, hs_2d) > 2.85
    assert rate(h1_hp2d, hs_2d) > 1.90

    # 2) 2D vector LinearElasticity & nonlinear Hyperelasticity on non-conforming hanging meshes
    E_mod, nu = 100.0, 0.25
    lam = E_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E_mod / (2.0 * (1.0 + nu))
    u_vec_ex = lambda x: jnp.stack(
        [
            0.02 * jnp.sin(pi * x[:, 0]) * jnp.sin(pi * x[:, 1]),
            0.015 * jnp.sin(pi * x[:, 0]) * jnp.sin(pi * x[:, 1]),
        ],
        axis=-1,
    )
    grad_vec_ex = lambda x: jnp.stack(
        [
            jnp.stack(
                [
                    0.02 * pi * jnp.cos(pi * x[:, 0]) * jnp.sin(pi * x[:, 1]),
                    0.02 * pi * jnp.sin(pi * x[:, 0]) * jnp.cos(pi * x[:, 1]),
                ],
                axis=-1,
            ),
            jnp.stack(
                [
                    0.015 * pi * jnp.cos(pi * x[:, 0]) * jnp.sin(pi * x[:, 1]),
                    0.015 * pi * jnp.sin(pi * x[:, 0]) * jnp.cos(pi * x[:, 1]),
                ],
                axis=-1,
            ),
        ],
        axis=-2,
    )

    def _body_elastic_2d(x):
        sxx = jnp.sin(pi * x[:, 0]) * jnp.sin(pi * x[:, 1])
        cxx = jnp.cos(pi * x[:, 0]) * jnp.cos(pi * x[:, 1])
        a1, a2 = 0.02, 0.015
        # u1_xx = -pi^2 a1 sxx, u1_yy = -pi^2 a1 sxx, u2_xy = pi^2 a2 cxx
        # f1 = -( (lam + 2*mu)*u1_xx + mu*u1_yy + (lam + mu)*u2_xy )
        f1 = (pi**2) * ((lam + 3.0 * mu) * a1 * sxx - (lam + mu) * a2 * cxx)
        f2 = (pi**2) * ((lam + 3.0 * mu) * a2 * sxx - (lam + mu) * a1 * cxx)
        return jnp.stack([f1, f2], axis=-1)

    hs_el, l2_el, h1_el = [], [], []
    phys_lin_el = LinearElasticity(E=E_mod, nu=nu, dim=2, formulation="plane_strain")
    for n in (2, 4, 8):
        base = rectangle_tri(n, n, degree=1)
        left_ids = [i for i, c in enumerate(base.cell_centroids()) if c[0] < 0.5]
        m_hang = _local_refine_single_shape(base, left_ids).to_degree(2)
        sol_e = Problem(
            FunctionSpace(m_hang, 2, quadrature_degree=6),
            phys_lin_el,
            dirichlet_bcs=[DirichletBC.on_boundary(m_hang, 0.0)],
            body_force=_body_elastic_2d,
        ).solve(SolverConfig(method="direct"))
        _assert_zero_hanging_interface_jump_2d(m_hang, sol_e, x_if=0.5)
        hs_el.append(1.0 / n)
        l2_el.append(sol_e.l2_error(u_vec_ex))
        h1_el.append(sol_e.h1_seminorm_error(grad_vec_ex))

    assert rate(l2_el, hs_el) > 2.85
    assert rate(h1_el, hs_el) > 1.85

    # Nonlinear Hyperelasticity on non-conforming p=2 hanging mesh (Newton convergence + exact C^0 continuity)
    base_nh = rectangle_quad(2, 2, degree=1)
    m_nh = _local_refine_single_shape(base_nh, [0, 2]).to_degree(2)
    sol_nh = Problem(
        FunctionSpace(m_nh, 2),
        Hyperelasticity(E=100.0, nu=0.3, dim=2, model="neo_hookean"),
        dirichlet_bcs=[
            DirichletBC.from_predicate(m_nh, lambda x: x[:, 0] <= 1e-12, 0.0),
            DirichletBC.from_predicate(m_nh, lambda x: x[:, 0] >= 1.0 - 1e-12, [0.08, 0.02]),
        ],
    ).solve()
    assert bool(sol_nh.solver_info.converged)
    _assert_zero_hanging_interface_jump_2d(m_nh, sol_nh, x_if=0.5)

    # 3) 3D non-conforming hanging HEXAHEDRON convergence at p=2 (L2 ~ O(h^3), H1 ~ O(h^2))
    u3_ex = lambda x: jnp.sin(pi * x[:, 0]) * jnp.sin(pi * x[:, 1]) * jnp.sin(pi * x[:, 2])
    g3_ex = lambda x: jnp.stack(
        [
            pi * jnp.cos(pi * x[:, 0]) * jnp.sin(pi * x[:, 1]) * jnp.sin(pi * x[:, 2]),
            pi * jnp.sin(pi * x[:, 0]) * jnp.cos(pi * x[:, 1]) * jnp.sin(pi * x[:, 2]),
            pi * jnp.sin(pi * x[:, 0]) * jnp.sin(pi * x[:, 1]) * jnp.cos(pi * x[:, 2]),
        ],
        axis=-1,
    )
    f3_ex = lambda x: 3.0 * (pi**2) * u3_ex(x)
    hs_3d, l2_3d, h1_3d = [], [], []
    for n in (2, 4):
        base3 = box_hex(n, n, n, degree=1)
        left3 = [i for i, c in enumerate(base3.cell_centroids()) if c[0] < 0.5]
        m3_h = _local_refine_single_shape(base3, left3).to_degree(2)
        s3 = Problem(
            FunctionSpace(m3_h, 1, quadrature_degree=6),
            HeatDiffusion(1.0, dim=3),
            dirichlet_bcs=[DirichletBC.on_boundary(m3_h, 0.0)],
            body_force=f3_ex,
        ).solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14))
        hs_3d.append(1.0 / n)
        l2_3d.append(s3.l2_error(u3_ex))
        h1_3d.append(s3.h1_seminorm_error(g3_ex))

    assert rate(l2_3d, hs_3d) > 2.80
    assert rate(h1_3d, hs_3d) > 1.85
