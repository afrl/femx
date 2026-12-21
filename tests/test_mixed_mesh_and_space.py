"""Tests for Milestone M2: mixed-grid Mesh, I/O, pure-JAX tabulated geometry, batched FunctionSpace, and FieldOutput."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx
from femx import (
    CellBlock,
    ElementBatch,
    FacetBlock,
    FieldOutput,
    FunctionSpace,
    Mesh,
    box_mixed_tet_hex,
    read_mesh,
    rectangle_mixed_tri_quad,
    write_vtu,
)
from femx.fem import (
    compute_element_geometry,
    compute_element_geometry_from_tabulated,
    compute_facet_geometry,
    compute_facet_geometry_from_tabulated,
)
from femx.reference import CellType, get_reference_element, make_quadrature


def _compute_mixed_volume_and_min_det(mesh: Mesh) -> tuple[float, float]:
    total_vol = 0.0
    min_det = float("inf")
    for blk in mesh.cell_blocks:
        ref = get_reference_element(blk.cell_type, blk.degree)
        quad = make_quadrature(blk.cell_type, ref.default_quadrature_degree())
        geom = compute_element_geometry(mesh.vertices, blk.cells, ref, quad)
        total_vol += float(jnp.sum(geom.JxW))
        min_det = min(min_det, float(jnp.min(geom.det_J)))
    return total_vol, min_det


def _compute_mixed_boundary_measure(mesh: Mesh) -> float:
    total = 0.0
    for fb in mesh.boundary_facet_blocks():
        if fb.cell_type is None:
            total += float(fb.n_facets)
            continue
        fref = get_reference_element(fb.cell_type, fb.degree)
        fquad = make_quadrature(fb.cell_type, fref.default_quadrature_degree())
        fg = compute_facet_geometry(mesh.vertices, fb.facets, fref, fquad)
        total += float(jnp.sum(fg.dsW))
    return total


# ---------------------------------------------------------------------------
# 1. Exports, CellBlock/FacetBlock, coalescing invariant, single-shape compat
# ---------------------------------------------------------------------------


def test_top_level_exports() -> None:
    for sym in (
        "CellBlock",
        "FacetBlock",
        "ElementBatch",
        "rectangle_mixed_tri_quad",
        "box_mixed_tet_hex",
    ):
        assert hasattr(femx, sym)
        assert sym in femx.__all__


def test_cell_block_coalescing_and_single_shape_errors() -> None:
    base = rectangle_mixed_tri_quad(4, 2, degree=1)
    q_blk, t_blk = base.cell_blocks
    # Split quad block into two separate blocks and interleave with triangles.
    half_q = q_blk.n_cells // 2
    b_q1 = CellBlock(
        CellType.QUAD, 1, q_blk.cells[:half_q], np.full((half_q,), 10, dtype=np.int32)
    )
    b_t = CellBlock(CellType.TRIANGLE, 1, t_blk.cells)  # untagged -> defaults to -1
    b_q2 = CellBlock(
        CellType.QUAD,
        1,
        q_blk.cells[half_q:],
        np.full((q_blk.n_cells - half_q,), 20, dtype=np.int32),
    )

    merged = Mesh.from_blocks(base.vertices, [b_q1, b_t, b_q2])
    assert merged.is_mixed
    assert len(merged.cell_blocks) == 2
    # First-seen order: QUAD then TRIANGLE
    assert merged.cell_blocks[0].cell_type == CellType.QUAD
    assert merged.cell_blocks[1].cell_type == CellType.TRIANGLE
    assert merged.cell_blocks[0].n_cells == q_blk.n_cells
    assert merged.cell_blocks[1].n_cells == t_blk.n_cells
    assert merged.block_offsets == (0, q_blk.n_cells, q_blk.n_cells + t_blk.n_cells)
    assert merged.n_cells == base.n_cells
    assert merged.cell_tags is not None
    np.testing.assert_array_equal(
        merged.cell_tags[:half_q], np.full((half_q,), 10, dtype=np.int32)
    )
    np.testing.assert_array_equal(
        merged.cell_tags[half_q : q_blk.n_cells],
        np.full((q_blk.n_cells - half_q,), 20, dtype=np.int32),
    )
    np.testing.assert_array_equal(
        merged.cell_tags[q_blk.n_cells :],
        np.full((t_blk.n_cells,), -1, dtype=np.int32),
    )

    # Single-shape compat properties must raise descriptive ValueError on mixed mesh.
    for attr in ("cells", "cell_type", "n_nodes_per_cell"):
        with pytest.raises(ValueError, match="cell_blocks"):
            getattr(merged, attr)

    # Mixed topological dimensions must fail validation.
    with pytest.raises(ValueError, match="topological_dim"):
        Mesh.from_blocks(
            np.zeros((4, 2)),
            [
                CellBlock(CellType.INTERVAL, 1, np.array([[0, 1]], dtype=np.int32)),
                CellBlock(CellType.TRIANGLE, 1, np.array([[0, 1, 2]], dtype=np.int32)),
            ],
        )


# ---------------------------------------------------------------------------
# 2. Structured mixed generators: exact volume, boundary measure, interface cancellation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("split_x", [None, 1, 0.7])
def test_rectangle_mixed_tri_quad_geometry_and_boundary(degree: int, split_x) -> None:
    bounds = ((0.0, 2.0), (-1.0, 2.0))
    mesh = rectangle_mixed_tri_quad(4, 3, bounds=bounds, degree=degree, split_x=split_x)
    assert mesh.is_mixed
    assert mesh.dim == 2
    assert mesh.topological_dim == 2
    assert mesh.degree == degree
    assert [b.cell_type for b in mesh.cell_blocks] == [CellType.QUAD, CellType.TRIANGLE]

    vol, min_det = _compute_mixed_volume_and_min_det(mesh)
    assert min_det > 0.0
    np.testing.assert_allclose(vol, 6.0, rtol=1e-13, atol=1e-13)

    # 2D same-degree tri+quad has a single exterior boundary FacetBlock (INTERVAL).
    bblocks = mesh.boundary_facet_blocks()
    assert len(bblocks) == 1
    assert bblocks[0].cell_type == CellType.INTERVAL
    assert bblocks[0].degree == degree
    bfacets = mesh.boundary_facets()
    assert bfacets.shape == bblocks[0].facets.shape
    np.testing.assert_allclose(_compute_mixed_boundary_measure(mesh), 10.0, rtol=1e-13)

    # Verify outward normals for all exterior facets.
    center = np.array([1.0, 0.5])
    corners = mesh.vertices[bfacets[:, :2]]
    mids = corners.mean(axis=1)
    tangents = corners[:, 1] - corners[:, 0]
    normals = np.column_stack([tangents[:, 1], -tangents[:, 0]])
    assert np.all(np.sum(normals * (mids - center[None, :]), axis=1) > 0.0)

    # Strictly interior nodes on the quad/tri interface must NOT appear in boundary_vertices().
    bverts = set(int(v) for v in mesh.boundary_vertices())
    on_exterior = (
        np.isclose(mesh.vertices[:, 0], 0.0)
        | np.isclose(mesh.vertices[:, 0], 2.0)
        | np.isclose(mesh.vertices[:, 1], -1.0)
        | np.isclose(mesh.vertices[:, 1], 2.0)
    )
    expected_bverts = set(int(v) for v in np.flatnonzero(on_exterior))
    assert bverts == expected_bverts

    # Check locate_boundary_facets works seamlessly on 2D mixed meshes.
    top_f = mesh.locate_boundary_facets(lambda x: np.isclose(x[:, 1], 2.0))
    assert top_f.shape == (4, degree + 1)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("split_x", [None, 1, 0.8])
def test_box_mixed_tet_hex_geometry_and_interface_cancellation(
    degree: int, split_x
) -> None:
    bounds = ((0.0, 2.0), (0.0, 3.0), (-1.0, 1.0))
    mesh = box_mixed_tet_hex(2, 2, 2, bounds=bounds, degree=degree, split_x=split_x)
    assert mesh.is_mixed
    assert mesh.dim == 3
    assert mesh.topological_dim == 3
    assert mesh.degree == degree
    assert [b.cell_type for b in mesh.cell_blocks] == [
        CellType.HEXAHEDRON,
        CellType.TETRAHEDRON,
    ]

    expected_vol = 2.0 * 3.0 * 2.0
    expected_area = 2.0 * (2.0 * 3.0 + 2.0 * 2.0 + 3.0 * 2.0)

    vol, min_det = _compute_mixed_volume_and_min_det(mesh)
    assert min_det > 0.0
    np.testing.assert_allclose(vol, expected_vol, rtol=1e-13, atol=1e-13)

    # 3D tet+hex has 2 exterior FacetBlocks (QUAD + TRIANGLE); internal quad-to-2-tri
    # interface faces must be cancelled!
    bblocks = mesh.boundary_facet_blocks()
    assert len(bblocks) == 2
    assert {fb.cell_type for fb in bblocks} == {CellType.QUAD, CellType.TRIANGLE}
    np.testing.assert_allclose(
        _compute_mixed_boundary_measure(mesh), expected_area, rtol=1e-13
    )

    with pytest.raises(ValueError, match="boundary_facet_blocks"):
        mesh.boundary_facets()

    # Every exterior facet normal must point strictly outward.
    center = np.array([1.0, 1.5, 0.0])
    for fb in bblocks:
        assert fb.cell_type is not None
        corners = mesh.vertices[fb.facets[:, : fb.cell_type.n_vertices]]
        mids = corners.mean(axis=1)
        normals = np.cross(
            corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        )
        assert np.all(np.sum(normals * (mids - center[None, :]), axis=1) > 0.0)

    # Verify strictly interior interface nodes (including deg-2 face centers) are NOT boundary vertices.
    bverts = set(int(v) for v in mesh.boundary_vertices())
    on_exterior = (
        np.isclose(mesh.vertices[:, 0], 0.0)
        | np.isclose(mesh.vertices[:, 0], 2.0)
        | np.isclose(mesh.vertices[:, 1], 0.0)
        | np.isclose(mesh.vertices[:, 1], 3.0)
        | np.isclose(mesh.vertices[:, 2], -1.0)
        | np.isclose(mesh.vertices[:, 2], 1.0)
    )
    expected_bverts = set(int(v) for v in np.flatnonzero(on_exterior))
    assert bverts == expected_bverts

    # Single-shape exterior face (x == 0, hex side) works with locate_boundary_facets.
    left_f = mesh.locate_boundary_facets(lambda x: np.isclose(x[:, 0], 0.0))
    assert left_f.shape == (4, 4 if degree == 1 else 9)

    # Multi-shape exterior face (y == 0, spans both hex quads and tet tris) requires blocks API.
    front_blocks = mesh.locate_boundary_facet_blocks(lambda x: np.isclose(x[:, 1], 0.0))
    assert len(front_blocks) == 2
    with pytest.raises(ValueError, match="locate_boundary_facet_blocks"):
        mesh.locate_boundary_facets(lambda x: np.isclose(x[:, 1], 0.0))


# ---------------------------------------------------------------------------
# 3. Regions, global midpoint deduplication in to_quadratic(), and mixed refine()
# ---------------------------------------------------------------------------


def test_mixed_regions_and_block_cells_in_region() -> None:
    mesh = rectangle_mixed_tri_quad(4, 2, degree=1)
    tagged = mesh.with_regions(
        {
            "bottom": lambda c: c[:, 1] < 0.5,
            "top": lambda c: c[:, 1] >= 0.5,
        }
    )
    assert tagged.cell_tags is not None
    assert tagged.region_names == {"bottom": 1, "top": 2}
    bot_global = tagged.cells_in_region("bottom")
    top_global = tagged.cells_in_region("top")
    assert bot_global.size + top_global.size == tagged.n_cells

    bot_blocks = tagged.block_cells_in_region("bottom")
    assert len(bot_blocks) == 2
    # Left 2 cols quad (2*1=2 bottom quads), right 2 cols tri (2*1*2=4 bottom tris).
    assert bot_blocks[0].size == 2
    assert bot_blocks[1].size == 4
    reconstructed = np.concatenate(
        [bot_blocks[0] + tagged.block_offsets[0], bot_blocks[1] + tagged.block_offsets[1]]
    )
    np.testing.assert_array_equal(reconstructed, bot_global)


def test_to_quadratic_global_midpoint_and_3d_face_center_sharing() -> None:
    # 2D mixed tri+quad: shared interface edge midpoints must have identical node IDs.
    m2d = rectangle_mixed_tri_quad(4, 3, degree=1)
    m2d_q2 = m2d.to_quadratic()
    assert m2d_q2.to_quadratic() is m2d_q2
    # 4x3 grid (2 quad cols, 2 tri cols): 20 corners + 16 h-edges + 15 v-edges + 6 tri diags + 6 quad centers = 63
    assert m2d_q2.n_vertices == 63

    # Verify zero duplicate physical vertex coordinates.
    rounded_2d = np.round(m2d_q2.vertices, decimals=12)
    assert np.unique(rounded_2d, axis=0).shape[0] == m2d_q2.n_vertices

    # Check shared vertical interface nodes (x == 0.5) appear in BOTH quad and tri blocks.
    q_nodes = set(int(v) for v in m2d_q2.cell_blocks[0].cells.ravel())
    t_nodes = set(int(v) for v in m2d_q2.cell_blocks[1].cells.ravel())
    iface_nodes = set(int(v) for v in m2d_q2.locate_vertices(lambda x: np.isclose(x[:, 0], 0.5)))
    assert len(iface_nodes) == 2 * 3 + 1  # corners + edge midpoints
    assert iface_nodes.issubset(q_nodes)
    assert iface_nodes.issubset(t_nodes)

    # 3D mixed tet+hex: hex quad face centers on the x=0.5 interface must reuse tet diagonal midpoints!
    m3d = box_mixed_tet_hex(2, 2, 2, degree=1)
    m3d_q2 = m3d.to_quadratic()
    assert m3d_q2.to_quadratic() is m3d_q2
    rounded_3d = np.round(m3d_q2.vertices, decimals=12)
    assert np.unique(rounded_3d, axis=0).shape[0] == m3d_q2.n_vertices

    hex_nodes = set(int(v) for v in m3d_q2.cell_blocks[0].cells.ravel())
    tet_nodes = set(int(v) for v in m3d_q2.cell_blocks[1].cells.ravel())
    iface_3d = set(int(v) for v in m3d_q2.locate_vertices(lambda x: np.isclose(x[:, 0], 0.5)))
    # On a 2x2 quad interface, Q2 has (2*2+1)^2 = 25 nodes (9 corners + 12 edges + 4 face centers).
    assert len(iface_3d) == 25
    assert iface_3d.issubset(hex_nodes)
    assert iface_3d.issubset(tet_nodes)


@pytest.mark.parametrize("degree", [1, 2])
def test_mixed_2d_refine_preserves_geometry_conformity_and_tags(degree: int) -> None:
    base = rectangle_mixed_tri_quad(2, 2, bounds=((0.0, 2.0), (0.0, 3.0)), degree=1)
    b_facets = base.locate_boundary_facets(lambda x: np.isclose(x[:, 0], 0.0))
    tagged_fb = FacetBlock(
        cell_type=CellType.INTERVAL,
        degree=1,
        facets=b_facets,
        tags=np.full((b_facets.shape[0],), 7, dtype=np.int32),
    )
    mesh = Mesh.from_blocks(
        base.vertices,
        base.cell_blocks,
        facet_blocks=[tagged_fb],
        boundary_names={"left": 7},
    ).with_regions({"bottom": lambda c: c[:, 1] < 1.5, "top": lambda c: c[:, 1] >= 1.5})
    if degree == 2:
        mesh = mesh.to_quadratic()

    fine = mesh.refine(1)
    assert fine.is_mixed
    assert fine.degree == degree
    assert fine.n_cells == 4 * mesh.n_cells
    assert fine.cell_blocks[0].n_cells == 4 * mesh.cell_blocks[0].n_cells
    assert fine.cell_blocks[1].n_cells == 4 * mesh.cell_blocks[1].n_cells

    vol, min_det = _compute_mixed_volume_and_min_det(fine)
    assert min_det > 0.0
    np.testing.assert_allclose(vol, 6.0, rtol=1e-13)
    np.testing.assert_allclose(_compute_mixed_boundary_measure(fine), 10.0, rtol=1e-13)

    # Tagged facets refined 1-to-2 and elevated if degree == 2.
    left_tagged = fine.facets_with_tag("left")
    assert left_tagged.shape == (4, degree + 1)

    # 3D Tet+hex refine subdivides 1-to-8 while preserving positive Jacobians and volume.
    mixed_3d = box_mixed_tet_hex(2, 1, 1, degree=degree)
    vol_3d_coarse, _ = _compute_mixed_volume_and_min_det(mixed_3d)
    fine_3d = mixed_3d.refine(1)
    assert fine_3d.is_mixed
    assert fine_3d.degree == degree
    assert fine_3d.n_cells == 8 * mixed_3d.n_cells
    vol_3d_fine, min_det_3d = _compute_mixed_volume_and_min_det(fine_3d)
    assert min_det_3d > 0.0
    np.testing.assert_allclose(vol_3d_fine, vol_3d_coarse, rtol=1e-13)


# ---------------------------------------------------------------------------
# 4. Mixed-grid I/O (VTU & Gmsh .msh via meshio)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize(
    "builder",
    [
        lambda d: rectangle_mixed_tri_quad(4, 2, degree=d),
        lambda d: box_mixed_tet_hex(2, 2, 1, degree=d),
    ],
)
def test_mixed_vtu_round_trip(tmp_path: Path, builder, degree: int) -> None:
    mesh = builder(degree).with_regions(
        {"left": lambda c: c[:, 0] < 0.5, "right": lambda c: c[:, 0] >= 0.5}
    )
    out = tmp_path / f"mixed_d{mesh.dim}_p{degree}.vtu"
    cell_scalar = np.linspace(1.0, 5.0, mesh.n_cells)
    point_scalar = np.linspace(0.0, 1.0, mesh.n_vertices)
    write_vtu(
        out,
        mesh,
        point_data={"u": point_scalar},
        cell_data={"kappa": cell_scalar},
    )

    loaded = read_mesh(out)
    assert loaded.is_mixed
    assert loaded.dim == mesh.dim
    assert loaded.degree == degree
    assert loaded.n_vertices == mesh.n_vertices
    assert loaded.n_cells == mesh.n_cells
    assert len(loaded.cell_blocks) == len(mesh.cell_blocks)
    np.testing.assert_allclose(loaded.vertices, mesh.vertices, atol=1e-14)
    for b_orig, b_load in zip(mesh.cell_blocks, loaded.cell_blocks):
        assert b_load.cell_type == b_orig.cell_type
        assert b_load.degree == b_orig.degree
        np.testing.assert_array_equal(b_load.cells, b_orig.cells)
        np.testing.assert_array_equal(b_load.cell_tags, b_orig.cell_tags)


@pytest.mark.parametrize("degree", [1, 2])
def test_mixed_gmsh_msh_round_trip_with_facet_blocks(tmp_path: Path, degree: int) -> None:
    meshio = pytest.importorskip("meshio")

    # 2D mixed tri+quad with tagged line boundary facets
    m2d = rectangle_mixed_tri_quad(4, 2, degree=degree)
    q_b, t_b = m2d.cell_blocks
    left_edges = m2d.locate_boundary_facets(lambda x: np.isclose(x[:, 0], 0.0))
    right_edges = m2d.locate_boundary_facets(lambda x: np.isclose(x[:, 0], 1.0))
    all_edges = np.vstack([left_edges, right_edges])
    edge_tags = np.concatenate(
        [
            np.full((left_edges.shape[0],), 10, dtype=np.int32),
            np.full((right_edges.shape[0],), 20, dtype=np.int32),
        ]
    )
    q_name = "quad" if degree == 1 else "quad9"
    t_name = "triangle" if degree == 1 else "triangle6"
    e_name = "line" if degree == 1 else "line3"
    pts2 = np.hstack([m2d.vertices, np.zeros((m2d.n_vertices, 1))])
    mio2 = meshio.Mesh(
        points=pts2,
        cells=[(e_name, all_edges), (q_name, q_b.cells), (t_name, t_b.cells)],
        cell_data={
            "gmsh:physical": [
                edge_tags,
                np.full((q_b.n_cells,), 1, dtype=np.int32),
                np.full((t_b.n_cells,), 2, dtype=np.int32),
            ]
        },
        field_data={
            "quad_region": np.array([1, 2], dtype=np.int32),
            "tri_region": np.array([2, 2], dtype=np.int32),
            "inlet": np.array([10, 1], dtype=np.int32),
            "outlet": np.array([20, 1], dtype=np.int32),
        },
    )
    path2 = tmp_path / f"mixed_2d_p{degree}.msh"
    meshio.write(str(path2), mio2, file_format="gmsh22")

    loaded2 = read_mesh(path2)
    assert loaded2.is_mixed
    assert [b.cell_type for b in loaded2.cell_blocks] == [CellType.QUAD, CellType.TRIANGLE]
    assert loaded2.degree == degree
    assert loaded2.n_cells == m2d.n_cells
    assert loaded2.region_names == {"quad_region": 1, "tri_region": 2}
    assert loaded2.boundary_names == {"inlet": 10, "outlet": 20}
    assert loaded2.cells_in_region("quad_region").size == q_b.n_cells
    assert loaded2.cells_in_region("tri_region").size == t_b.n_cells
    assert loaded2.facets_with_tag("inlet").shape == left_edges.shape
    assert loaded2.facets_with_tag("outlet").shape == right_edges.shape

    # 3D mixed tet+hex with BOTH quad and triangle tagged boundary facet blocks!
    m3d = box_mixed_tet_hex(2, 2, 1, degree=degree)
    h_b, tet_b = m3d.cell_blocks
    y0_blocks = m3d.locate_boundary_facet_blocks(lambda x: np.isclose(x[:, 1], 0.0))
    assert len(y0_blocks) == 2
    fq_b = next(fb for fb in y0_blocks if fb.cell_type == CellType.QUAD)
    ft_b = next(fb for fb in y0_blocks if fb.cell_type == CellType.TRIANGLE)
    h_name = "hexahedron" if degree == 1 else "hexahedron27"
    tet_name = "tetra" if degree == 1 else "tetra10"
    mio3 = meshio.Mesh(
        points=m3d.vertices,
        cells=[
            (q_name, fq_b.facets),
            (t_name, ft_b.facets),
            (h_name, h_b.cells),
            (tet_name, tet_b.cells),
        ],
        cell_data={
            "gmsh:physical": [
                np.full((fq_b.n_facets,), 30, dtype=np.int32),
                np.full((ft_b.n_facets,), 30, dtype=np.int32),
                np.full((h_b.n_cells,), 3, dtype=np.int32),
                np.full((tet_b.n_cells,), 4, dtype=np.int32),
            ]
        },
        field_data={
            "hex_slab": np.array([3, 3], dtype=np.int32),
            "tet_slab": np.array([4, 3], dtype=np.int32),
            "front_wall": np.array([30, 2], dtype=np.int32),
        },
    )
    path3 = tmp_path / f"mixed_3d_p{degree}.msh"
    meshio.write(str(path3), mio3, file_format="gmsh22")

    loaded3 = read_mesh(path3)
    assert loaded3.is_mixed
    assert [b.cell_type for b in loaded3.cell_blocks] == [
        CellType.HEXAHEDRON,
        CellType.TETRAHEDRON,
    ]
    assert loaded3.degree == degree
    assert loaded3.n_cells == m3d.n_cells
    assert len(loaded3.facet_blocks) == 2
    front_fbs = loaded3.facets_with_tag_blocks("front_wall")
    assert len(front_fbs) == 2
    assert {fb.cell_type for fb in front_fbs} == {CellType.QUAD, CellType.TRIANGLE}
    with pytest.raises(ValueError, match="facets_with_tag_blocks"):
        loaded3.facets_with_tag("front_wall")


# ---------------------------------------------------------------------------
# 5. Pure-JAX tabulated geometry, dynamic traced vertices, and batched FunctionSpace
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [1, 2])
def test_function_space_batches_sparsity_and_traced_caching(degree: int) -> None:
    mesh = rectangle_mixed_tri_quad(4, 3, bounds=((0.0, 2.0), (0.0, 1.5)), degree=degree)
    space = FunctionSpace(
        mesh,
        n_components=2,
        quadrature_degree={CellType.QUAD: 4, CellType.TRIANGLE: 4},
    )
    assert space.is_mixed
    assert len(space.batches) == 2
    assert all(isinstance(b, ElementBatch) for b in space.batches)
    assert space.n_nodes == mesh.n_vertices
    assert space.n_elements == mesh.n_cells
    assert space.n_dofs == 2 * mesh.n_vertices

    # Single-shape compat attrs must raise descriptive ValueError on mixed spaces.
    for attr in ("element", "quadrature", "geometry", "cells", "elem_dofs"):
        with pytest.raises(ValueError, match="batches"):
            getattr(space, attr)

    # Accessing sparsity_pattern, lumped_mass_diag, consistent_mass_diag, and
    # has_positive_lumped_mass for the FIRST time INSIDE jax.jit must NOT leak tracers!
    @jax.jit
    def _probe_inside_jit(x: jax.Array):
        pat = space.sparsity_pattern
        lm = space.lumped_mass_diag
        cm = space.consistent_mass_diag
        _ = space.has_positive_lumped_mass
        return jnp.sum(lm) + 0.0 * jnp.sum(cm) + 0.0 * jnp.sum(pat.indptr) + x

    out = _probe_inside_jit(jnp.asarray(0.0, dtype=jnp.float64))
    np.testing.assert_allclose(float(out), 3.0, rtol=1e-13)
    # Cached objects must be concrete (not Tracers) after JIT exits.
    assert not isinstance(space._sparsity_pattern.indptr, jax.core.Tracer)
    assert not isinstance(space._lumped_mass_diag, jax.core.Tracer)
    assert not isinstance(space._consistent_mass_diag, jax.core.Tracer)

    # Verify sparsity pattern contains every element's DOF couplings across all batches.
    pat = space.sparsity_pattern
    expected_entries = sum(
        b.n_elements * (b.elem_dofs_np.shape[1] ** 2) for b in space.batches
    )
    assert pat.elem_to_csr.shape == (expected_entries,)
    assert pat.n_dofs == space.n_dofs
    assert pat.diag_idx.shape == (space.n_dofs,)


@pytest.mark.parametrize("degree", [1, 2])
def test_dynamic_traced_vertices_geometry_jit_and_grad(degree: int) -> None:
    mesh2 = rectangle_mixed_tri_quad(4, 2, degree=degree)
    space2 = FunctionSpace(mesh2, n_components=1)

    trace_count = 0

    @jax.jit
    def total_volume(verts: jax.Array) -> jax.Array:
        nonlocal trace_count
        trace_count += 1
        vol = jnp.asarray(0.0, dtype=jnp.float64)
        for batch in space2.batches:
            geom, _, _, _ = space2.evaluate_batch_geometry(batch, vertices=verts)
            vol = vol + jnp.sum(geom.JxW)
        return vol

    v0 = jnp.asarray(mesh2.vertices, dtype=jnp.float64)
    v_scaled = v0 * jnp.array([1.5, 2.0])
    np.testing.assert_allclose(float(total_volume(v0)), 1.0, rtol=1e-13)
    np.testing.assert_allclose(float(total_volume(v_scaled)), 3.0, rtol=1e-13)
    assert trace_count == 1  # Zero retracing for updated vertices!

    # Differentiate volume wrt vertices and compare to central finite differences.
    rng = np.random.default_rng(42)
    dv = jnp.asarray(rng.normal(scale=0.05, size=v0.shape), dtype=jnp.float64)
    g = jax.grad(total_volume)(v0)
    ad_dir = float(jnp.sum(g * dv))
    eps = 1e-6
    fd_dir = (float(total_volume(v0 + eps * dv)) - float(total_volume(v0 - eps * dv))) / (
        2.0 * eps
    )
    np.testing.assert_allclose(ad_dir, fd_dir, rtol=1e-8, atol=1e-10)

    # Also test pure-JAX compute_facet_geometry_from_tabulated inside jax.jit + jax.grad on 3D mixed!
    mesh3 = box_mixed_tet_hex(2, 2, 1, degree=degree)
    bblocks = mesh3.boundary_facet_blocks()
    tabulated = []
    for fb in bblocks:
        assert fb.cell_type is not None
        fref = get_reference_element(fb.cell_type, fb.degree)
        fquad = make_quadrature(fb.cell_type, fref.default_quadrature_degree())
        phi_f, dphi_f = fref.tabulate(fquad.points)
        tabulated.append(
            (
                jnp.asarray(fb.facets, dtype=jnp.int32),
                jnp.asarray(phi_f, dtype=jnp.float64),
                jnp.asarray(dphi_f, dtype=jnp.float64),
                jnp.asarray(fquad.weights, dtype=jnp.float64),
                fref.parametric_dim,
            )
        )

    @jax.jit
    def surface_area(verts: jax.Array) -> jax.Array:
        area = jnp.asarray(0.0, dtype=jnp.float64)
        for f_idx, pf, dpf, wf, fp_dim in tabulated:
            fg = compute_facet_geometry_from_tabulated(verts, f_idx, pf, dpf, wf, fp_dim)
            area = area + jnp.sum(fg.dsW)
        return area

    v3 = jnp.asarray(mesh3.vertices, dtype=jnp.float64)
    np.testing.assert_allclose(float(surface_area(v3)), 6.0, rtol=1e-13)
    dv3 = jnp.asarray(rng.normal(scale=0.02, size=v3.shape), dtype=jnp.float64)
    g3 = jax.grad(surface_area)(v3)
    ad3 = float(jnp.sum(g3 * dv3))
    fd3 = (float(surface_area(v3 + eps * dv3)) - float(surface_area(v3 - eps * dv3))) / (
        2.0 * eps
    )
    np.testing.assert_allclose(ad3, fd3, rtol=1e-8, atol=1e-10)


# ---------------------------------------------------------------------------
# 6. Multi-batch FieldOutput (cell_values, nodal L2 projections, by_region, L2 error/norm)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [1, 2])
def test_mixed_field_output_cell_nodal_by_region_and_l2(degree: int) -> None:
    mesh = rectangle_mixed_tri_quad(
        4, 3, bounds=((0.0, 2.0), (0.0, 1.0)), degree=degree
    ).with_regions(
        {
            "bottom": lambda c: c[:, 1] < 0.5,
            "top": lambda c: c[:, 1] >= 0.5,
        }
    )
    space = FunctionSpace(mesh, n_components=1)

    if degree == 1:
        def exact_scalar(x: jax.Array) -> jax.Array:
            return 1.5 + 2.0 * x[:, 0] - 3.0 * x[:, 1]
    else:
        def exact_scalar(x: jax.Array) -> jax.Array:
            return 1.0 + 0.5 * x[:, 0] ** 2 - 1.5 * x[:, 0] * x[:, 1] + 2.0 * x[:, 1] ** 2

    block_vals = tuple(
        exact_scalar(b.geometry.x_q.reshape(-1, 2)).reshape(b.geometry.JxW.shape)
        for b in space.batches
    )
    block_coords = tuple(b.geometry.x_q for b in space.batches)
    block_jxw = tuple(b.geometry.JxW for b in space.batches)

    field = FieldOutput(
        name="u_exact",
        space=space,
        block_values=block_vals,
        block_coords=block_coords,
        block_JxW=block_jxw,
    )

    with pytest.raises(ValueError, match="block_values"):
        _ = field.quadrature_values

    # cell_values has shape (E_total,)
    cvals = field.cell_values
    assert cvals.shape == (mesh.n_cells,)
    # Volume-weighted sum of cell_values must match integral of exact_scalar.
    vols = jnp.concatenate([b.geometry.element_volumes for b in space.batches])
    int_from_cells = float(jnp.sum(cvals * vols))
    int_from_quad = sum(
        float(jnp.sum(bv * bw)) for bv, bw in zip(block_vals, block_jxw)
    )
    np.testing.assert_allclose(int_from_cells, int_from_quad, rtol=1e-13)

    # Consistent L2 projection must recover degree-p polynomials to machine precision!
    nodal_cons = field.nodal_values(method="consistent_l2")
    assert isinstance(nodal_cons, jax.Array)
    expected_nodal = exact_scalar(jnp.asarray(mesh.vertices, dtype=jnp.float64))
    np.testing.assert_allclose(nodal_cons, expected_nodal, rtol=1e-11, atol=1e-11)

    # Lumped L2 projection also runs cleanly (auto-delegating to consistent on P2 tri).
    nodal_lump = field.nodal_values(method="lumped_l2")
    assert isinstance(nodal_lump, jax.Array)
    assert nodal_lump.shape == (mesh.n_vertices,)

    # L2 error against exact_scalar must be ~0, and L2 norm must be positive and exact.
    assert field.l2_error(exact_scalar) < 1e-13
    expected_norm = float(
        jnp.sqrt(sum(jnp.sum(bv * bv * bw) for bv, bw in zip(block_vals, block_jxw)))
    )
    np.testing.assert_allclose(field.l2_norm(), expected_norm, rtol=1e-13)

    # Test discontinuous field with by_region=True across mixed element blocks!
    # Region "bottom" has constant 10.0, region "top" has constant 25.0.
    disc_vals = []
    for blk, batch in zip(mesh.cell_blocks, space.batches):
        assert blk.cell_tags is not None
        c_val = jnp.where(
            jnp.asarray(blk.cell_tags) == mesh.region_names["bottom"], 10.0, 25.0
        )
        disc_vals.append(
            jnp.broadcast_to(c_val[:, None], batch.geometry.JxW.shape)
        )
    disc_field = FieldOutput(
        name="jump_field",
        space=space,
        block_values=tuple(disc_vals),
        block_coords=block_coords,
        block_JxW=block_jxw,
    )
    by_reg = disc_field.nodal_values(method="consistent_l2", by_region=True)
    assert isinstance(by_reg, dict)
    assert set(by_reg.keys()) == {"bottom", "top"}
    bot_vals = np.asarray(by_reg["bottom"])
    top_vals = np.asarray(by_reg["top"])
    np.testing.assert_allclose(bot_vals[~np.isnan(bot_vals)], 10.0, atol=1e-12)
    np.testing.assert_allclose(top_vals[~np.isnan(top_vals)], 25.0, atol=1e-12)

    # block_element_nodal_values preserves exact jumps per batch!
    b_enodal = disc_field.block_element_nodal_values(method="consistent_l2")
    assert len(b_enodal) == 2
    for blk, en in zip(mesh.cell_blocks, b_enodal):
        assert blk.cell_tags is not None
        expected_e = np.where(blk.cell_tags == mesh.region_names["bottom"], 10.0, 25.0)
        np.testing.assert_allclose(
            np.asarray(en),
            np.broadcast_to(expected_e[:, None], en.shape),
            atol=1e-12,
        )

    # Subset FieldOutput via block_element_indices on mixed mesh
    bot_loc = mesh.block_cells_in_region("bottom")
    sub_vals = tuple(
        bv[jnp.asarray(loc, dtype=jnp.int32)] for bv, loc in zip(disc_vals, bot_loc)
    )
    sub_coords = tuple(
        bc[jnp.asarray(loc, dtype=jnp.int32)] for bc, loc in zip(block_coords, bot_loc)
    )
    sub_jxw = tuple(
        bw[jnp.asarray(loc, dtype=jnp.int32)] for bw, loc in zip(block_jxw, bot_loc)
    )
    sub_field = FieldOutput(
        name="bottom_only",
        space=space,
        block_values=sub_vals,
        block_coords=sub_coords,
        block_JxW=sub_jxw,
        block_element_indices=bot_loc,
    )
    sub_nodal = np.asarray(sub_field.nodal_values(method="consistent_l2"))
    np.testing.assert_allclose(sub_nodal[~np.isnan(sub_nodal)], 10.0, atol=1e-12)


def test_mixed_3d_vector_field_output_and_single_shape_dynamic_vertices() -> None:
    # 3D mixed tet+hex vector FieldOutput (consistent L2 projection recovers linear vector field)
    mesh3 = box_mixed_tet_hex(2, 2, 1, bounds=((0.0, 2.0), (0.0, 1.0), (0.0, 1.0)), degree=1)
    space3 = FunctionSpace(mesh3, n_components=3)

    def exact_vec(x: jax.Array) -> jax.Array:
        return jnp.stack(
            [1.0 + 2.0 * x[:, 0], -0.5 + x[:, 1] + 3.0 * x[:, 2], 4.0 - x[:, 0] + x[:, 2]],
            axis=-1,
        )

    b_vals = tuple(
        exact_vec(b.geometry.x_q.reshape(-1, 3)).reshape(b.geometry.JxW.shape + (3,))
        for b in space3.batches
    )
    field3 = FieldOutput(
        name="disp",
        space=space3,
        block_values=b_vals,
        block_coords=tuple(b.geometry.x_q for b in space3.batches),
        block_JxW=tuple(b.geometry.JxW for b in space3.batches),
    )
    assert field3.val_shape == (3,)
    assert field3.cell_values.shape == (mesh3.n_cells, 3)
    nodal3 = field3.nodal_values(method="consistent_l2")
    assert isinstance(nodal3, jax.Array)
    np.testing.assert_allclose(
        nodal3, exact_vec(jnp.asarray(mesh3.vertices, dtype=jnp.float64)), atol=1e-11
    )
    assert field3.l2_error(exact_vec) < 1e-13

    # Backwards-compatible single-shape evaluate_geometry(vertices=...) inside jax.jit + jax.grad
    from femx import rectangle_quad

    q_mesh = rectangle_quad(3, 2, degree=2)
    q_space = FunctionSpace(q_mesh, n_components=1)

    @jax.jit
    def q_vol(v: jax.Array) -> jax.Array:
        geom, _, _, _ = q_space.evaluate_geometry(vertices=v)
        return jnp.sum(geom.JxW)

    vq = jnp.asarray(q_mesh.vertices, dtype=jnp.float64)
    np.testing.assert_allclose(float(q_vol(vq * 2.0)), 4.0, rtol=1e-13)
    gq = jax.grad(q_vol)(vq)
    assert jnp.all(jnp.isfinite(gq))


@pytest.mark.parametrize("mesh_kind", ["single_quad", "mixed_tri_quad"])
@pytest.mark.parametrize("degree", [1, 2])
def test_field_output_nodal_values_dynamic_vertices(
    mesh_kind: str, degree: int
) -> None:
    """Regression test for MAJOR-2: nodal_values() must use dynamic JxW for its mass operator."""
    from femx import rectangle_quad

    bounds = ((0.0, 2.0), (0.0, 1.0))
    if mesh_kind == "single_quad":
        base_mesh = rectangle_quad(4, 3, bounds=bounds, degree=degree)
    else:
        base_mesh = rectangle_mixed_tri_quad(4, 3, bounds=bounds, degree=degree)

    mesh = base_mesh.with_regions(
        {
            "bottom": lambda c: c[:, 1] < 0.5,
            "top": lambda c: c[:, 1] >= 0.5,
        }
    )
    space = FunctionSpace(mesh, n_components=1)
    v0 = jnp.asarray(mesh.vertices, dtype=jnp.float64)

    # Test both uniform anisotropic scaling (det(J_dyn)/det(J_static) = 6.0)
    # and a smooth spatially-varying nonlinear perturbation.
    v_scaled = v0 * jnp.array([2.0, 3.0], dtype=jnp.float64)
    v_pert = jnp.stack(
        [
            1.8 * v0[:, 0] + 0.06 * jnp.sin(jnp.pi * v0[:, 1]),
            2.4 * v0[:, 1] + 0.04 * jnp.sin(0.5 * jnp.pi * v0[:, 0]),
        ],
        axis=-1,
    )

    def linear_fn(x: jax.Array) -> jax.Array:
        return 1.5 + 2.0 * x[:, 0] - 3.0 * x[:, 1]

    for v_dyn in (v_scaled, v_pert):
        # Reference FunctionSpace built directly on the deformed mesh for exactness checks.
        deformed_mesh = Mesh.from_blocks(
            np.asarray(v_dyn, dtype=np.float64),
            mesh.cell_blocks,
            region_names=mesh.region_names,
        )
        deformed_space = FunctionSpace(deformed_mesh, n_components=1)

        dyn_geoms = tuple(
            space.evaluate_batch_geometry(b, vertices=v_dyn)[0] for b in space.batches
        )
        dyn_coords = tuple(g.x_q for g in dyn_geoms)
        dyn_jxw = tuple(g.JxW for g in dyn_geoms)

        def _make_field(
            name: str,
            b_vals: tuple[jax.Array, ...],
            target_space: FunctionSpace = space,
            b_coords: tuple[jax.Array, ...] = dyn_coords,
            b_jxw: tuple[jax.Array, ...] = dyn_jxw,
        ) -> FieldOutput:
            if not target_space.is_mixed:
                return FieldOutput(
                    name=name,
                    quadrature_values=b_vals[0],
                    quadrature_coords=b_coords[0],
                    JxW=b_jxw[0],
                    space=target_space,
                )
            return FieldOutput(
                name=name,
                space=target_space,
                block_values=b_vals,
                block_coords=b_coords,
                block_JxW=b_jxw,
            )

        # 1. Spatially constant field must project back to the exact constant (NOT scaled by det(J)!).
        const_val = 7.25
        const_b_vals = tuple(
            jnp.full(g.JxW.shape, const_val, dtype=jnp.float64) for g in dyn_geoms
        )
        const_field = _make_field("const", const_b_vals)

        for method in ("lumped_l2", "consistent_l2"):
            nodal_c = const_field.nodal_values(method=method)
            assert isinstance(nodal_c, jax.Array)
            np.testing.assert_allclose(nodal_c, const_val, rtol=1e-12, atol=1e-12)

        # 2. Spatially linear field on deformed coordinates:
        #    - consistent_l2 must recover exact linear_fn(v_dyn) to machine precision
        #    - both lumped_l2 and consistent_l2 must match projection on deformed_space exactly.
        lin_b_vals = tuple(
            linear_fn(g.x_q.reshape(-1, 2)).reshape(g.JxW.shape) for g in dyn_geoms
        )
        lin_field = _make_field("linear", lin_b_vals)
        ref_lin_field = _make_field(
            "linear_ref",
            lin_b_vals,
            target_space=deformed_space,
            b_coords=tuple(b.geometry.x_q for b in deformed_space.batches),
            b_jxw=tuple(b.geometry.JxW for b in deformed_space.batches),
        )
        expected_lin_nodal = linear_fn(v_dyn)

        nodal_lin_cons = lin_field.nodal_values(method="consistent_l2")
        assert isinstance(nodal_lin_cons, jax.Array)
        np.testing.assert_allclose(
            nodal_lin_cons, expected_lin_nodal, rtol=1e-11, atol=1e-11
        )

        nodal_lin_lump = lin_field.nodal_values(method="lumped_l2")
        ref_lin_lump = ref_lin_field.nodal_values(method="lumped_l2")
        assert isinstance(nodal_lin_lump, jax.Array)
        assert isinstance(ref_lin_lump, jax.Array)
        np.testing.assert_allclose(
            nodal_lin_lump, ref_lin_lump, rtol=1e-12, atol=1e-12
        )

        # 3. Discontinuous constant field with by_region=True and subset FieldOutput.
        disc_b_vals = []
        for blk, g in zip(mesh.cell_blocks, dyn_geoms):
            assert blk.cell_tags is not None
            c_reg = jnp.where(
                jnp.asarray(blk.cell_tags) == mesh.region_names["bottom"], 10.0, 25.0
            )
            disc_b_vals.append(jnp.broadcast_to(c_reg[:, None], g.JxW.shape))
        disc_field = _make_field("jump_dyn", tuple(disc_b_vals))

        for method in ("lumped_l2", "consistent_l2"):
            by_reg = disc_field.nodal_values(method=method, by_region=True)
            assert isinstance(by_reg, dict)
            assert set(by_reg.keys()) == {"bottom", "top"}
            bot_vals = np.asarray(by_reg["bottom"])
            top_vals = np.asarray(by_reg["top"])
            assert np.any(~np.isnan(bot_vals))
            assert np.any(~np.isnan(top_vals))
            np.testing.assert_allclose(
                bot_vals[~np.isnan(bot_vals)], 10.0, rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                top_vals[~np.isnan(top_vals)], 25.0, rtol=1e-12, atol=1e-12
            )

        bot_loc = mesh.block_cells_in_region("bottom")
        sub_vals = tuple(
            bv[jnp.asarray(loc, dtype=jnp.int32)]
            for bv, loc in zip(disc_b_vals, bot_loc)
        )
        sub_coords = tuple(
            bc[jnp.asarray(loc, dtype=jnp.int32)]
            for bc, loc in zip(dyn_coords, bot_loc)
        )
        sub_jxw = tuple(
            bw[jnp.asarray(loc, dtype=jnp.int32)]
            for bw, loc in zip(dyn_jxw, bot_loc)
        )
        sub_field = FieldOutput(
            name="bottom_dyn",
            space=space,
            block_values=sub_vals,
            block_coords=sub_coords,
            block_JxW=sub_jxw,
            block_element_indices=bot_loc,
        )
        for method in ("lumped_l2", "consistent_l2"):
            sub_nodal = np.asarray(sub_field.nodal_values(method=method))
            assert np.any(~np.isnan(sub_nodal))
            np.testing.assert_allclose(
                sub_nodal[~np.isnan(sub_nodal)], 10.0, rtol=1e-12, atol=1e-12
            )


def test_field_output_nodal_values_dynamic_vertices_jit_and_grad() -> None:
    """Verify FieldOutput.nodal_values() is JIT- and AD-consistent wrt dynamic vertices."""
    mesh = rectangle_mixed_tri_quad(4, 3, bounds=((0.0, 2.0), (0.0, 1.0)), degree=1)
    space = FunctionSpace(mesh, n_components=1)
    v0 = jnp.asarray(mesh.vertices, dtype=jnp.float64)
    w_node = jnp.linspace(0.5, 1.5, mesh.n_vertices, dtype=jnp.float64)
    rng = np.random.default_rng(123)
    dv = jnp.asarray(rng.normal(scale=0.02, size=v0.shape), dtype=jnp.float64)
    eps = 1e-4

    def _nonlin_field(x: jax.Array) -> jax.Array:
        return x[:, 0] ** 2 + 0.5 * x[:, 0] * x[:, 1] - 0.3 * x[:, 1] ** 2

    for method in ("lumped_l2", "consistent_l2"):
        def _make_loss(proj_method):
            @jax.jit
            def _loss(verts: jax.Array) -> jax.Array:
                b_vals = []
                b_coords = []
                b_jxw = []
                for batch in space.batches:
                    geom, _, _, _ = space.evaluate_batch_geometry(batch, vertices=verts)
                    vals = _nonlin_field(geom.x_q.reshape(-1, 2)).reshape(geom.JxW.shape)
                    b_vals.append(vals)
                    b_coords.append(geom.x_q)
                    b_jxw.append(geom.JxW)
                fo = FieldOutput(
                    name="quad_f",
                    space=space,
                    block_values=b_vals,
                    block_coords=b_coords,
                    block_JxW=b_jxw,
                )
                nodal = fo.nodal_values(method=proj_method)
                assert isinstance(nodal, jax.Array)
                return jnp.dot(w_node, nodal)

            return _loss

        loss_fn = _make_loss(method)
        g_ad = jax.grad(loss_fn)(v0)
        assert jnp.all(jnp.isfinite(g_ad))
        ad_dir = float(jnp.sum(g_ad * dv))
        fd_dir = (float(loss_fn(v0 + eps * dv)) - float(loss_fn(v0 - eps * dv))) / (
            2.0 * eps
        )
        np.testing.assert_allclose(ad_dir, fd_dir, rtol=1e-7, atol=1e-9)
