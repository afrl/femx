"""Tests for Mesh topology, refinement, quadratic elevation, generators, and VTU I/O."""

from __future__ import annotations

import builtins
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from femx.mesh import (
    Mesh,
    box_hex,
    box_tet,
    read_mesh,
    rectangle_quad,
    rectangle_tri,
    unit_cube_hex,
    unit_cube_tet,
    unit_interval,
    unit_square_quad,
    unit_square_tri,
    write_vtu,
)
from femx.reference import CellType, get_reference_element, make_quadrature


def _compute_jacobians(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Compute det(J) and quadrature weights JxW for all cells of a mesh."""
    ref = get_reference_element(mesh.cell_type, mesh.degree)
    quad = make_quadrature(mesh.cell_type, ref.default_quadrature_degree())
    _, dphi_dxi = ref.tabulate(quad.points)  # (Q, N, P)
    cell_coords = mesh.vertices[mesh.cells]  # (E, N, D)
    # J[e, q, p, d] = sum_a x[e, a, d] * dphi_dxi[q, a, p]
    J = np.einsum("ead,qap->eqpd", cell_coords, dphi_dxi)
    det_J = np.linalg.det(J)
    JxW = det_J * quad.weights[None, :]
    return det_J, JxW


def _compute_boundary_measure(mesh: Mesh) -> float:
    """Compute exact boundary measure from outward-oriented boundary facets."""
    bfacets = mesh.boundary_facets()
    fct = mesh.cell_type.facet_cell_type
    if fct is None:
        return float(bfacets.shape[0])

    fref = get_reference_element(fct, mesh.degree)
    fquad = make_quadrature(fct, fref.default_quadrature_degree())
    _, dphi_f = fref.tabulate(fquad.points)  # (Q_f, N_f, P_f)
    fcoords = mesh.vertices[bfacets]  # (F, N_f, D)
    # J_f[f, q, p, d] = sum_a x[f, a, d] * dphi_f[q, a, p]
    J_f = np.einsum("fad,qap->fqpd", fcoords, dphi_f)
    # Metric tensor G = J_f J_f^T of shape (F, Q_f, P_f, P_f)
    G = np.einsum("fqid,fqjd->fqij", J_f, J_f)
    ds = np.sqrt(np.linalg.det(G))
    return float(np.sum(ds * fquad.weights[None, :]))


def test_meshio_is_not_eagerly_imported() -> None:
    """Importing femx and its submodules in a fresh process must not import optional meshio or forbidden FEA libs."""
    code = (
        "import sys, femx, femx.mesh, femx.amr, femx.xfem, femx.distributed\n"
        "assert 'jetsci' in sys.modules\n"
        "for mod in ('meshio', 'basix', 'fenics_basix', 'igl', 'libigl', 'petsc4py', 'mpi4py'):\n"
        "    assert mod not in sys.modules, f'Unexpected eager import: {mod}'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_aliases_match_constructors() -> None:
    assert unit_square_tri is rectangle_tri
    assert unit_square_quad is rectangle_quad
    assert unit_cube_tet is box_tet
    assert unit_cube_hex is box_hex


def test_1d_vertex_normalization() -> None:
    m = Mesh(
        vertices=np.array([0.0, 0.5, 1.0]),
        cells=np.array([[0, 1], [1, 2]]),
        cell_type=CellType.INTERVAL,
    )
    assert m.vertices.shape == (3, 1)
    assert m.vertices.dtype == np.float64
    assert m.cells.dtype == np.int32
    assert m.dim == 1


@pytest.mark.parametrize("degree", [1, 2])
def test_structured_generators_geometry_and_boundary(degree: int) -> None:
    cases = [
        (
            unit_interval(5, x0=-1.0, x1=2.0, degree=degree),
            3.0,
            2.0,
            5,
        ),
        (
            rectangle_tri(4, 3, bounds=((0.0, 2.0), (-1.0, 2.0)), degree=degree),
            6.0,
            10.0,
            2 * 4 * 3,
        ),
        (
            rectangle_quad(4, 3, bounds=((0.0, 2.0), (-1.0, 2.0)), degree=degree),
            6.0,
            10.0,
            4 * 3,
        ),
        (
            box_tet(
                2, 3, 2, bounds=((0.0, 2.0), (0.0, 3.0), (-1.0, 1.0)), degree=degree
            ),
            12.0,
            2.0 * (2.0 * 3.0 + 2.0 * 2.0 + 3.0 * 2.0),
            6 * 2 * 3 * 2,
        ),
        (
            box_hex(
                2, 3, 2, bounds=((0.0, 2.0), (0.0, 3.0), (-1.0, 1.0)), degree=degree
            ),
            12.0,
            2.0 * (2.0 * 3.0 + 2.0 * 2.0 + 3.0 * 2.0),
            2 * 3 * 2,
        ),
    ]

    for mesh, expected_vol, expected_bmeasure, expected_cells in cases:
        assert mesh.degree == degree
        assert mesh.n_cells == expected_cells
        assert mesh.vertices.dtype == np.float64
        assert mesh.cells.dtype == np.int32

        det_J, JxW = _compute_jacobians(mesh)
        assert np.all(det_J > 0.0), f"Non-positive Jacobian in {mesh.cell_type} deg={degree}"
        np.testing.assert_allclose(JxW.sum(), expected_vol, rtol=1e-13, atol=1e-13)

        bmeasure = _compute_boundary_measure(mesh)
        np.testing.assert_allclose(bmeasure, expected_bmeasure, rtol=1e-13, atol=1e-13)

        # Verify every boundary facet points outward from the domain center.
        bfacets = mesh.boundary_facets()
        fct = mesh.cell_type.facet_cell_type
        domain_center = 0.5 * (mesh.vertices.min(axis=0) + mesh.vertices.max(axis=0))
        if fct is not None:
            corners = mesh.vertices[bfacets[:, : fct.n_vertices]]
            mids = corners.mean(axis=1)
            if mesh.dim == 2:
                tangents = corners[:, 1] - corners[:, 0]
                normals = np.column_stack([tangents[:, 1], -tangents[:, 0]])
            else:
                normals = np.cross(
                    corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
                )
            dots = np.sum(normals * (mids - domain_center[None, :]), axis=1)
            assert np.all(dots > 0.0)


@pytest.mark.parametrize("degree", [1, 2])
def test_locate_vertices_and_boundary_facets(degree: int) -> None:
    mesh = rectangle_quad(4, 3, bounds=((0.0, 2.0), (0.0, 1.5)), degree=degree)

    def on_right(x: np.ndarray) -> np.ndarray:
        assert x.ndim == 2 and x.shape[1] == 2
        return np.isclose(x[:, 0], 2.0)

    right_nodes = mesh.locate_vertices(on_right)
    expected_right_nodes = 3 * degree + 1
    assert right_nodes.dtype == np.int32
    assert right_nodes.size == expected_right_nodes
    assert np.allclose(mesh.vertices[right_nodes, 0], 2.0)

    right_facets_mid = mesh.locate_boundary_facets(on_right, on_midpoint=True)
    right_facets_all = mesh.locate_boundary_facets(on_right, on_midpoint=False)
    assert right_facets_mid.shape == (3, degree + 1)
    np.testing.assert_array_equal(right_facets_mid, right_facets_all)

    # Boundary vertices must include all exterior nodes (corners + edge midpoints for deg=2).
    bverts = mesh.boundary_vertices()
    assert bverts.dtype == np.int32
    expected_bverts = 2 * (4 * degree + 3 * degree)
    assert bverts.size == expected_bverts

    # 1D interval boundary location
    m1d = unit_interval(4, degree=degree)
    left_f = m1d.locate_boundary_facets(lambda x: np.isclose(x[:, 0], 0.0))
    assert left_f.shape == (1, 1)
    assert np.isclose(m1d.vertices[left_f[0, 0], 0], 0.0)


def test_to_quadratic_node_counts_and_idempotence() -> None:
    # Structured 2x2 quad: (2*2+1)^2 = 25 nodes in Q2
    q1 = rectangle_quad(2, 2, degree=1)
    tags = np.array([10, 20, 30, 40], dtype=np.int32)
    q1_tagged = Mesh(q1.vertices, q1.cells, q1.cell_type, degree=1, cell_tags=tags)
    q2 = q1_tagged.to_quadratic()
    assert q2.n_vertices == 25
    assert q2.cells.shape == (4, 9)
    np.testing.assert_array_equal(q2.cell_tags, tags)
    assert q2.to_quadratic() is q2

    # Structured 2x2x2 hex: (2*2+1)^3 = 125 nodes in Q2
    h1 = box_hex(2, 2, 2, degree=1)
    h2 = h1.to_quadratic()
    assert h2.n_vertices == 125
    assert h2.cells.shape == (8, 27)

    # Structured 2x2x2 tet (48 tets): nodes are vertices (27) + unique edges
    t2 = box_tet(2, 2, 2, degree=2)
    assert t2.cells.shape == (48, 10)
    # Vertices of Q2 box_tet must match 5x5x5 grid points!
    assert t2.n_vertices == 5 * 5 * 5


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize(
    "builder,factor",
    [
        (lambda d: unit_interval(3, x0=0.0, x1=2.0, degree=d), 2),
        (lambda d: rectangle_tri(2, 2, bounds=((0.0, 2.0), (0.0, 3.0)), degree=d), 4),
        (lambda d: rectangle_quad(2, 2, bounds=((0.0, 2.0), (0.0, 3.0)), degree=d), 4),
        (lambda d: box_hex(1, 2, 1, bounds=((0.0, 2.0), (0.0, 3.0), (0.0, 1.5)), degree=d), 8),
    ],
)
def test_uniform_refinement_preserves_geometry_and_tags(builder, factor: int, degree: int) -> None:
    coarse = builder(degree)
    tags = np.arange(coarse.n_cells, dtype=np.int32) + 1
    coarse = Mesh(
        coarse.vertices, coarse.cells, coarse.cell_type, degree=degree, cell_tags=tags
    )
    _, JxW_coarse = _compute_jacobians(coarse)
    vol_coarse = float(JxW_coarse.sum())
    bmeas_coarse = _compute_boundary_measure(coarse)

    assert coarse.refine(0) is coarse

    fine1 = coarse.refine(1)
    assert fine1.degree == degree
    assert fine1.n_cells == coarse.n_cells * factor
    assert fine1.cell_tags is not None
    np.testing.assert_array_equal(fine1.cell_tags, np.repeat(tags, factor))
    det1, JxW1 = _compute_jacobians(fine1)
    assert np.all(det1 > 0.0)
    np.testing.assert_allclose(JxW1.sum(), vol_coarse, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(_compute_boundary_measure(fine1), bmeas_coarse, rtol=1e-13)

    if coarse.cell_type != CellType.HEXAHEDRON:
        fine2 = coarse.refine(2)
        assert fine2.n_cells == coarse.n_cells * (factor ** 2)
        det2, JxW2 = _compute_jacobians(fine2)
        assert np.all(det2 > 0.0)
        np.testing.assert_allclose(JxW2.sum(), vol_coarse, rtol=1e-13, atol=1e-13)


def test_tet_refine_preserves_geometry_and_positive_jacobians() -> None:
    for deg in (1, 2, 3):
        m = box_tet(1, 1, 1, bounds=((0.0, 2.0), (0.0, 3.0), (0.0, 1.5)), degree=deg)
        _, JxW_coarse = _compute_jacobians(m)
        vol_coarse = float(JxW_coarse.sum())
        bmeas_coarse = _compute_boundary_measure(m)

        fine = m.refine(1)
        assert fine.degree == deg
        assert fine.n_cells == 8 * m.n_cells
        det_fine, JxW_fine = _compute_jacobians(fine)
        assert np.all(det_fine > 0.0)
        np.testing.assert_allclose(JxW_fine.sum(), vol_coarse, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(_compute_boundary_measure(fine), bmeas_coarse, rtol=1e-13)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize(
    "builder",
    [
        lambda d: unit_interval(3, degree=d),
        lambda d: rectangle_tri(2, 2, degree=d),
        lambda d: rectangle_quad(2, 2, degree=d),
        lambda d: box_tet(1, 1, 1, degree=d),
        lambda d: box_hex(1, 2, 1, degree=d),
    ],
)
def test_vtu_round_trip(tmp_path: Path, builder, degree: int) -> None:
    mesh = builder(degree)
    tags = np.arange(mesh.n_cells, dtype=np.int32)
    mesh = Mesh(mesh.vertices, mesh.cells, mesh.cell_type, degree=degree, cell_tags=tags)

    out_path = tmp_path / f"{mesh.cell_type.value}_p{degree}.vtu"
    point_field = np.linspace(0.0, 1.0, mesh.n_vertices)
    cell_field = np.linspace(1.0, 2.0, mesh.n_cells)
    write_vtu(
        out_path,
        mesh,
        point_data={"temperature": point_field},
        cell_data={"material_id": cell_field},
    )

    loaded = read_mesh(out_path)
    assert loaded.cell_type == mesh.cell_type
    assert loaded.degree == mesh.degree
    assert loaded.dim == mesh.dim
    np.testing.assert_allclose(loaded.vertices, mesh.vertices, atol=1e-14)
    np.testing.assert_array_equal(loaded.cells, mesh.cells)
    np.testing.assert_array_equal(loaded.cell_tags, mesh.cell_tags)


def test_io_missing_meshio_gives_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "meshio":
            raise ImportError("simulated missing meshio")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "meshio", raising=False)
    monkeypatch.setattr(builtins, "__import__", blocked_import)

    mesh = unit_interval(2)
    with pytest.raises(ImportError, match="meshio"):
        write_vtu(tmp_path / "x.vtu", mesh)
    with pytest.raises(ImportError, match="meshio"):
        read_mesh(tmp_path / "x.vtu")


def test_mesh_validation_errors() -> None:
    with pytest.raises(ValueError):
        unit_interval(0)
    with pytest.raises(ValueError):
        unit_interval(2, x0=1.0, x1=0.0)
    assert rectangle_quad(2, 2, degree=3).degree == 3
    with pytest.raises(ValueError):
        rectangle_quad(2, 2, degree=0)
    with pytest.raises(ValueError):
        Mesh(np.zeros((3, 2)), np.array([[0, 1]]), CellType.TRIANGLE)
    with pytest.raises(ValueError):
        Mesh(np.zeros((3, 2)), np.array([[0, 1, 5]]), CellType.TRIANGLE)
    with pytest.raises(ValueError):
        unit_interval(2).refine(-1)
