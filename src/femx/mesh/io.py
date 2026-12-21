"""Optional VTU/VTK/Gmsh/Exodus mesh file I/O using ``meshio`` (lazily imported)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..reference.elements import (
    CellType,
    _HEX_EDGES,
    _HEX_FACE_QUADS,
    _TET_OUTWARD_FACES,
    _TET_P2_EDGES,
    _get_hex_node_indices,
    _get_quad_node_indices,
)
from .mesh import CellBlock, FacetBlock, Mesh

_FE_TO_MESHIO: dict[tuple[CellType, int], str] = {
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

_FE_TO_VTK_LAGRANGE: dict[CellType, str] = {
    CellType.INTERVAL: "VTK_LAGRANGE_CURVE",
    CellType.TRIANGLE: "VTK_LAGRANGE_TRIANGLE",
    CellType.QUAD: "VTK_LAGRANGE_QUADRILATERAL",
    CellType.TETRAHEDRON: "VTK_LAGRANGE_TETRAHEDRON",
    CellType.HEXAHEDRON: "VTK_LAGRANGE_HEXAHEDRON",
}

_VTK_LAGRANGE_TO_CELL_TYPE: dict[str, CellType] = {
    v: k for k, v in _FE_TO_VTK_LAGRANGE.items()
}

_MESHIO_TO_FE: dict[str, tuple[CellType, int]] = {
    name: key for key, name in _FE_TO_MESHIO.items()
}

_GMSH_PREFIXES: tuple[tuple[str, CellType], ...] = (
    ("hexahedron", CellType.HEXAHEDRON),
    ("triangle", CellType.TRIANGLE),
    ("tetra", CellType.TETRAHEDRON),
    ("quad", CellType.QUAD),
    ("line", CellType.INTERVAL),
)

_TAG_KEYS = ("gmsh:physical", "medit:ref", "cell_tags", "physical_tags")


def _infer_degree_for_cell_type(cell_type: CellType, n_nodes: int) -> int:
    n = int(n_nodes)
    if cell_type == CellType.INTERVAL:
        p = n - 1
        if p >= 1:
            return p
    elif cell_type == CellType.QUAD:
        sq = int(round(math.isqrt(n)))
        if sq * sq == n and sq - 1 >= 1:
            return sq - 1
    elif cell_type == CellType.HEXAHEDRON:
        cb = int(round(n ** (1.0 / 3.0)))
        if cb * cb * cb == n and cb - 1 >= 1:
            return cb - 1
    elif cell_type == CellType.TRIANGLE:
        disc = 1 + 8 * n
        s = int(round(math.isqrt(disc)))
        if s * s == disc and (s - 3) >= 0 and (s - 3) % 2 == 0:
            p = (s - 3) // 2
            if p >= 1:
                return p
    elif cell_type == CellType.TETRAHEDRON:
        p = 1
        while (p + 1) * (p + 2) * (p + 3) // 6 < n:
            p += 1
        if (p + 1) * (p + 2) * (p + 3) // 6 == n:
            return p
    raise ValueError(
        f"Invalid node count {n_nodes} for cell_type={cell_type.value}."
    )


def _resolve_meshio_block_type(
    block_type: str, n_cols: int
) -> tuple[CellType, int, str] | None:
    """Return ``(cell_type, degree, ordering_kind)`` or ``None`` if unsupported."""
    if block_type in _MESHIO_TO_FE:
        ct, deg = _MESHIO_TO_FE[block_type]
        return ct, deg, "legacy"
    if block_type in _VTK_LAGRANGE_TO_CELL_TYPE:
        ct = _VTK_LAGRANGE_TO_CELL_TYPE[block_type]
        deg = _infer_degree_for_cell_type(ct, n_cols)
        return ct, deg, "vtk_lagrange"
    for prefix, ct in _GMSH_PREFIXES:
        if block_type.startswith(prefix):
            suffix = block_type[len(prefix) :]
            if suffix.isdigit() and int(suffix) == int(n_cols):
                try:
                    deg = _infer_degree_for_cell_type(ct, n_cols)
                except ValueError:
                    return None
                return ct, deg, "gmsh"
    return None


def _slot_to_1d_grid(slot: int, p: int) -> int:
    if slot == 0:
        return 0
    if slot == 1:
        return p
    return slot - 1


def _vtk_tri_bary_indices(p: int) -> list[tuple[int, int, int]]:
    if p == 0:
        return [(0, 0, 0)]
    if p == 1:
        return [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    if p == 2:
        return [
            (2, 0, 0), (0, 2, 0), (0, 0, 2),
            (1, 1, 0), (0, 1, 1), (1, 0, 1),
        ]
    out: list[tuple[int, int, int]] = [(p, 0, 0), (0, p, 0), (0, 0, p)]
    for k in range(1, p):
        out.append((p - k, k, 0))
    for k in range(1, p):
        out.append((0, p - k, k))
    for k in range(1, p):
        out.append((k, 0, p - k))
    for a, b, c in _vtk_tri_bary_indices(p - 3):
        out.append((a + 1, b + 1, c + 1))
    return out


def _vtk_tet_bary_indices(p: int) -> list[tuple[int, int, int, int]]:
    if p == 0:
        return [(0, 0, 0, 0)]
    if p == 1:
        return [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
    if p == 2:
        out2: list[tuple[int, int, int, int]] = [
            (2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 2, 0), (0, 0, 0, 2),
        ]
        for c0, c1 in _TET_P2_EDGES:
            mi = [0, 0, 0, 0]
            mi[c0] = 1
            mi[c1] = 1
            out2.append((mi[0], mi[1], mi[2], mi[3]))
        return out2

    out: list[tuple[int, int, int, int]] = [
        (p, 0, 0, 0), (0, p, 0, 0), (0, 0, p, 0), (0, 0, 0, p),
    ]
    for c0, c1 in _TET_P2_EDGES:
        for k in range(1, p):
            mi = [0, 0, 0, 0]
            mi[c0] = p - k
            mi[c1] = k
            out.append((mi[0], mi[1], mi[2], mi[3]))

    vtk_faces = ((0, 1, 3), (2, 3, 1), (0, 3, 2), (0, 2, 1))
    sub_tri = _vtk_tri_bary_indices(p - 3)
    for f0, f1, f2 in vtk_faces:
        for a, b, c in sub_tri:
            mi = [0, 0, 0, 0]
            mi[f0] = a + 1
            mi[f1] = b + 1
            mi[f2] = c + 1
            out.append((mi[0], mi[1], mi[2], mi[3]))

    if p >= 4:
        for a, b, c, d in _vtk_tet_bary_indices(p - 4):
            out.append((a + 1, b + 1, c + 1, d + 1))
    return out


def _gmsh_quad_indices(p: int) -> list[tuple[int, int]]:
    if p == 0:
        return [(0, 0)]
    if p == 1:
        return [(0, 0), (1, 0), (1, 1), (0, 1)]
    out: list[tuple[int, int]] = [(0, 0), (p, 0), (p, p), (0, p)]
    for k in range(1, p):
        out.append((k, 0))
    for k in range(1, p):
        out.append((p, k))
    for k in range(1, p):
        out.append((p - k, p))
    for k in range(1, p):
        out.append((0, p - k))
    for i, j in _gmsh_quad_indices(p - 2):
        out.append((i + 1, j + 1))
    return out


def _gmsh_hex_indices(p: int) -> list[tuple[int, int, int]]:
    if p == 0:
        return [(0, 0, 0)]
    if p == 1:
        return [
            (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
        ]
    out: list[tuple[int, int, int]] = [
        (0, 0, 0), (p, 0, 0), (p, p, 0), (0, p, 0),
        (0, 0, p), (p, 0, p), (p, p, p), (0, p, p),
    ]
    # Gmsh hex edges: (0,1),(0,3),(0,4),(1,2),(1,5),(2,3),(2,6),(3,7),(4,5),(4,7),(5,6),(6,7)
    corners = out[:8]
    gmsh_edges = (
        (0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3),
        (2, 6), (3, 7), (4, 5), (4, 7), (5, 6), (6, 7),
    )
    for c0, c1 in gmsh_edges:
        p0, p1 = corners[c0], corners[c1]
        for k in range(1, p):
            pt = tuple(
                p0[d] + (k if p1[d] > p0[d] else (-k if p1[d] < p0[d] else 0))
                for d in range(3)
            )
            out.append((pt[0], pt[1], pt[2]))
    # Gmsh hex faces: (0,3,2,1), (0,1,5,4), (0,4,7,3), (1,2,6,5), (2,3,7,6), (4,5,6,7)
    gmsh_faces = (
        (0, 3, 2, 1), (0, 1, 5, 4), (0, 4, 7, 3),
        (1, 2, 6, 5), (2, 3, 7, 6), (4, 5, 6, 7),
    )
    sub_q = _gmsh_quad_indices(p - 2)
    for f0, f1, _, f3 in gmsh_faces:
        p0, p1, p3 = corners[f0], corners[f1], corners[f3]
        for u, v in sub_q:
            u1, v1 = u + 1, v + 1
            coords_3 = []
            for d in range(3):
                if p1[d] != p0[d]:
                    coords_3.append(u1 if p1[d] > p0[d] else p - u1)
                elif p3[d] != p0[d]:
                    coords_3.append(v1 if p3[d] > p0[d] else p - v1)
                else:
                    coords_3.append(p0[d])
            out.append((coords_3[0], coords_3[1], coords_3[2]))
    for i, j, k in _gmsh_hex_indices(p - 2):
        out.append((i + 1, j + 1, k + 1))
    return out


_PERM_CACHE: dict[tuple[CellType, int, str], tuple[np.ndarray, np.ndarray]] = {}


def _get_node_permutation(
    cell_type: CellType, degree: int, kind: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(fe_to_ext, ext_to_fe)`` node index permutations for ``kind``."""
    p = int(degree)
    if kind == "legacy" or p <= 2 or cell_type == CellType.INTERVAL:
        ident = np.arange(
            {
                CellType.INTERVAL: p + 1,
                CellType.TRIANGLE: (p + 1) * (p + 2) // 2,
                CellType.QUAD: (p + 1) ** 2,
                CellType.TETRAHEDRON: (p + 1) * (p + 2) * (p + 3) // 6,
                CellType.HEXAHEDRON: (p + 1) ** 3,
            }[cell_type],
            dtype=np.intp,
        )
        return ident, ident

    key = (cell_type, p, kind)
    cached = _PERM_CACHE.get(key)
    if cached is not None:
        return cached

    if cell_type == CellType.QUAD:
        ix, iy, _, _, _ = _get_quad_node_indices(p)
        fe_mis = [(_slot_to_1d_grid(int(a), p), _slot_to_1d_grid(int(b), p)) for a, b in zip(ix, iy)]
        if kind == "vtk_lagrange":
            ext_mis: list[Any] = [(0, 0), (p, 0), (p, p), (0, p)]
            ext_mis.extend((i, 0) for i in range(1, p))
            ext_mis.extend((p, j) for j in range(1, p))
            ext_mis.extend((i, p) for i in range(1, p))
            ext_mis.extend((0, j) for j in range(1, p))
            ext_mis.extend((i, j) for j in range(1, p) for i in range(1, p))
        else:
            ext_mis = _gmsh_quad_indices(p)

    elif cell_type == CellType.HEXAHEDRON:
        ix, iy, iz, _, _, _, _ = _get_hex_node_indices(p)
        fe_mis = [
            (
                _slot_to_1d_grid(int(a), p),
                _slot_to_1d_grid(int(b), p),
                _slot_to_1d_grid(int(c), p),
            )
            for a, b, c in zip(ix, iy, iz)
        ]
        if kind == "vtk_lagrange":
            ext_mis = [
                (0, 0, 0), (p, 0, 0), (p, p, 0), (0, p, 0),
                (0, 0, p), (p, 0, p), (p, p, p), (0, p, p),
            ]
            ext_mis.extend((i, 0, 0) for i in range(1, p))
            ext_mis.extend((p, j, 0) for j in range(1, p))
            ext_mis.extend((i, p, 0) for i in range(1, p))
            ext_mis.extend((0, j, 0) for j in range(1, p))
            ext_mis.extend((i, 0, p) for i in range(1, p))
            ext_mis.extend((p, j, p) for j in range(1, p))
            ext_mis.extend((i, p, p) for i in range(1, p))
            ext_mis.extend((0, j, p) for j in range(1, p))
            ext_mis.extend((0, 0, k) for k in range(1, p))
            ext_mis.extend((p, 0, k) for k in range(1, p))
            ext_mis.extend((p, p, k) for k in range(1, p))
            ext_mis.extend((0, p, k) for k in range(1, p))
            ext_mis.extend((0, j, k) for k in range(1, p) for j in range(1, p))
            ext_mis.extend((p, j, k) for k in range(1, p) for j in range(1, p))
            ext_mis.extend((i, 0, k) for k in range(1, p) for i in range(1, p))
            ext_mis.extend((i, p, k) for k in range(1, p) for i in range(1, p))
            ext_mis.extend((i, j, 0) for j in range(1, p) for i in range(1, p))
            ext_mis.extend((i, j, p) for j in range(1, p) for i in range(1, p))
            ext_mis.extend(
                (i, j, k)
                for k in range(1, p)
                for j in range(1, p)
                for i in range(1, p)
            )
        else:
            ext_mis = _gmsh_hex_indices(p)

    elif cell_type == CellType.TRIANGLE:
        fe_mis = [(p, 0, 0), (0, p, 0), (0, 0, p)]
        for c0, c1 in ((0, 1), (1, 2), (2, 0)):
            for k in range(1, p):
                mi = [0, 0, 0]
                mi[c0] = p - k
                mi[c1] = k
                fe_mis.append((mi[0], mi[1], mi[2]))
        for i1 in range(1, p - 1):
            for i2 in range(1, p - i1):
                fe_mis.append((p - i1 - i2, i1, i2))
        ext_mis = _vtk_tri_bary_indices(p)

    elif cell_type == CellType.TETRAHEDRON:
        fe_mis = [(p, 0, 0, 0), (0, p, 0, 0), (0, 0, p, 0), (0, 0, 0, p)]
        for c0, c1 in _TET_P2_EDGES:
            for k in range(1, p):
                mi = [0, 0, 0, 0]
                mi[c0] = p - k
                mi[c1] = k
                fe_mis.append((mi[0], mi[1], mi[2], mi[3]))
        for c0, c1, c2 in _TET_OUTWARD_FACES:
            for j1 in range(1, p - 1):
                for j2 in range(1, p - j1):
                    mi = [0, 0, 0, 0]
                    mi[c0] = p - j1 - j2
                    mi[c1] = j1
                    mi[c2] = j2
                    fe_mis.append((mi[0], mi[1], mi[2], mi[3]))
        for i1 in range(1, p - 2):
            for i2 in range(1, p - 1 - i1):
                for i3 in range(1, p - i1 - i2):
                    fe_mis.append((p - i1 - i2 - i3, i1, i2, i3))
        if kind == "vtk_lagrange":
            ext_mis = _vtk_tet_bary_indices(p)
        else:
            # Gmsh tetra faces: (0,2,1), (0,1,3), (0,3,2), (1,2,3)
            ext_mis = [(p, 0, 0, 0), (0, p, 0, 0), (0, 0, p, 0), (0, 0, 0, p)]
            gmsh_tet_edges = ((0, 1), (1, 2), (2, 0), (0, 3), (2, 3), (1, 3))
            for c0, c1 in gmsh_tet_edges:
                for k in range(1, p):
                    mi = [0, 0, 0, 0]
                    mi[c0] = p - k
                    mi[c1] = k
                    ext_mis.append((mi[0], mi[1], mi[2], mi[3]))
            gmsh_tet_faces = ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))
            sub_t = _vtk_tri_bary_indices(p - 3)
            for f0, f1, f2 in gmsh_tet_faces:
                for a, b, c in sub_t:
                    mi = [0, 0, 0, 0]
                    mi[f0] = a + 1
                    mi[f1] = b + 1
                    mi[f2] = c + 1
                    ext_mis.append((mi[0], mi[1], mi[2], mi[3]))
            if p >= 4:
                for a, b, c, d in _vtk_tet_bary_indices(p - 4):
                    ext_mis.append((a + 1, b + 1, c + 1, d + 1))
    else:
        raise ValueError(f"Unsupported cell_type: {cell_type}.")

    fe_map = {mi: idx for idx, mi in enumerate(fe_mis)}
    fe_to_ext = np.asarray([fe_map[mi] for mi in ext_mis], dtype=np.intp)
    ext_to_fe = np.argsort(fe_to_ext).astype(np.intp)
    res = (fe_to_ext, ext_to_fe)
    _PERM_CACHE[key] = res
    return res


def _import_meshio() -> Any:
    try:
        import meshio  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "Install optional dependency 'meshio' (e.g. `pip install 'femx[io]'`) "
            "to use VTU/VTK/Gmsh mesh file I/O."
        ) from exc
    return meshio


def write_vtu(
    path: str | Path,
    mesh: Mesh,
    point_data: Mapping[str, Any] | None = None,
    cell_data: Mapping[str, Any] | None = None,
) -> None:
    """Write ``mesh`` (single-shape or mixed) and optional nodal/cell fields to VTU/meshio."""
    meshio = _import_meshio()
    mio_cells: list[tuple[str, np.ndarray]] = []
    for block in mesh.cell_blocks:
        key = (block.cell_type, block.degree)
        if key in _FE_TO_MESHIO:
            mio_cells.append(
                (_FE_TO_MESHIO[key], np.asarray(block.cells, dtype=np.int32))
            )
        elif block.cell_type in _FE_TO_VTK_LAGRANGE and block.degree >= 3:
            fe_to_vtk, _ = _get_node_permutation(
                block.cell_type, block.degree, "vtk_lagrange"
            )
            mio_cells.append(
                (
                    _FE_TO_VTK_LAGRANGE[block.cell_type],
                    np.asarray(block.cells[:, fe_to_vtk], dtype=np.int32),
                )
            )
        else:
            raise ValueError(f"Unsupported mesh type for VTU export: {key}.")

    points = np.asarray(mesh.vertices, dtype=np.float64)
    if points.shape[1] < 3:
        pad = np.zeros((points.shape[0], 3 - points.shape[1]), dtype=np.float64)
        points = np.hstack([points, pad])

    p_data: dict[str, np.ndarray] = {}
    if point_data:
        for name, val in point_data.items():
            p_data[name] = np.asarray(val)

    c_data: dict[str, list[np.ndarray]] = {}
    if mesh.cell_tags is not None:
        c_data["cell_tags"] = [
            np.asarray(block.cell_tags, dtype=np.int32)
            for block in mesh.cell_blocks
        ]
    if cell_data:
        offsets = mesh.block_offsets
        n_blocks = len(mesh.cell_blocks)
        for name, val in cell_data.items():
            if (
                isinstance(val, (list, tuple))
                and not isinstance(val, np.ndarray)
                and len(val) == n_blocks
                and all(
                    np.asarray(v).ndim >= 1 and np.asarray(v).shape[0] == b.n_cells
                    for v, b in zip(val, mesh.cell_blocks)
                )
            ):
                c_data[name] = [np.asarray(v) for v in val]
            else:
                arr = np.asarray(val)
                if arr.ndim < 1 or arr.shape[0] != mesh.n_cells:
                    raise ValueError(
                        f"cell_data[{name!r}] must have leading dimension {mesh.n_cells}, "
                        f"got shape {arr.shape}."
                    )
                c_data[name] = [
                    arr[s:e] for s, e in zip(offsets[:-1], offsets[1:])
                ]

    field_data: dict[str, np.ndarray] | None = None
    if mesh.region_names or mesh.boundary_names:
        fd: dict[str, np.ndarray] = {}
        td = mesh.topological_dim
        for name, tid in mesh.region_names.items():
            fd[name] = np.array([int(tid), td], dtype=np.int32)
        for name, tid in mesh.boundary_names.items():
            fd[name] = np.array([int(tid), max(0, td - 1)], dtype=np.int32)
        field_data = fd

    mio_mesh = meshio.Mesh(
        points=points,
        cells=mio_cells,
        point_data=p_data or None,
        cell_data=c_data or None,
        field_data=field_data,
    )
    meshio.write(str(path), mio_mesh)


def _find_tag_key(mio: Any) -> str | None:
    if mio.cell_data:
        for tkey in _TAG_KEYS:
            if tkey in mio.cell_data:
                return tkey
    return None


def _extract_block_tags(
    mio: Any,
    block_indices: list[int],
    *,
    tag_key: str | None = None,
    block_id_map: Mapping[int, int] | None = None,
) -> np.ndarray | None:
    """Extract concatenated physical/region tags across ``block_indices``."""
    tkey = tag_key if tag_key is not None else _find_tag_key(mio)
    if tkey is not None and mio.cell_data and tkey in mio.cell_data:
        arrays = [
            np.asarray(mio.cell_data[tkey][i], dtype=np.int32).ravel()
            for i in block_indices
        ]
        return np.concatenate(arrays)
    if block_id_map is not None:
        arrays = [
            np.full((mio.cells[i].data.shape[0],), int(block_id_map[i]), dtype=np.int32)
            for i in block_indices
        ]
        return np.concatenate(arrays)
    if len(block_indices) > 1:
        # Multi-block format (e.g., ExodusII element blocks): assign 1-based block IDs.
        arrays = [
            np.full((mio.cells[i].data.shape[0],), b_id, dtype=np.int32)
            for b_id, i in enumerate(block_indices, start=1)
        ]
        return np.concatenate(arrays)
    return None


def read_mesh(path: str | Path, *, dim: int | None = None) -> Mesh:
    """Read a mesh file supported by ``meshio`` into a :class:`femx.mesh.Mesh`.

    Preserves ALL highest-topological-dimension supported cell blocks (enabling
    mixed-element 2D tri+quad and 3D tet+hex meshes without dropping secondary
    shapes), physical region tags (``gmsh:physical``, ``medit:ref``,
    ``cell_tags``, or Exodus block IDs), named physical groups from
    ``field_data``, and ALL lower-dimensional tagged boundary facet blocks.
    """
    meshio = _import_meshio()
    mio = meshio.read(str(path))

    resolved_blocks: list[tuple[CellType, int, str] | None] = [
        _resolve_meshio_block_type(block.type, int(block.data.shape[1]))
        if block.data.ndim == 2
        else None
        for block in mio.cells
    ]

    supported_tds = [
        rb[0].topological_dim for rb in resolved_blocks if rb is not None
    ]
    if not supported_tds:
        found = [b.type for b in mio.cells]
        raise ValueError(f"No supported cell types found in {path}; found {found}.")

    max_td = max(supported_tds)

    # Collect ALL supported blocks at max_td grouped by (cell_type, degree) in first-seen order.
    vol_groups: dict[tuple[CellType, int], list[tuple[int, str]]] = {}
    all_vol_indices: list[int] = []
    for idx, rb in enumerate(resolved_blocks):
        if rb is not None:
            ct, deg, kind = rb
            if ct.topological_dim == max_td:
                vol_groups.setdefault((ct, deg), []).append((idx, kind))
                all_vol_indices.append(idx)

    tkey = _find_tag_key(mio)
    vol_block_id_map: dict[int, int] | None = None
    if tkey is None and any(len(idxs) > 1 for idxs in vol_groups.values()):
        vol_block_id_map = {
            idx: b_id for b_id, idx in enumerate(all_vol_indices, start=1)
        }

    cell_blocks: list[CellBlock] = []
    for (ct, deg), idx_kinds in vol_groups.items():
        idxs = [i for i, _ in idx_kinds]
        permuted_parts: list[np.ndarray] = []
        for i, kind in idx_kinds:
            raw_c = np.asarray(mio.cells[i].data, dtype=np.int32)
            _, ext_to_fe = _get_node_permutation(ct, deg, kind)
            permuted_parts.append(raw_c[:, ext_to_fe])
        cells = np.vstack(permuted_parts)
        tags = _extract_block_tags(
            mio, idxs, tag_key=tkey, block_id_map=vol_block_id_map
        )
        cell_blocks.append(
            CellBlock(cell_type=ct, degree=deg, cells=cells, cell_tags=tags)
        )

    points = np.asarray(mio.points, dtype=np.float64)
    if dim is not None:
        points = points[:, :dim]
    else:
        if points.shape[1] > max_td and np.all(points[:, max_td:] == 0.0):
            points = points[:, :max_td]

    # Extract named physical regions and boundaries from field_data (Gmsh convention: [tag_id, dim]).
    region_names: dict[str, int] = {}
    boundary_names: dict[str, int] = {}
    if getattr(mio, "field_data", None):
        for name, meta in mio.field_data.items():
            meta_arr = np.asarray(meta).ravel()
            if meta_arr.size >= 2:
                tag_id, fdim = int(meta_arr[0]), int(meta_arr[1])
                if fdim == max_td:
                    region_names[str(name)] = tag_id
                elif fdim == max_td - 1:
                    boundary_names[str(name)] = tag_id

    # Extract ALL lower-dimensional tagged boundary facet blocks if present.
    facet_blocks: list[FacetBlock] = []
    if max_td > 1:
        facet_groups: dict[tuple[CellType, int], list[tuple[int, str]]] = {}
        for idx, rb in enumerate(resolved_blocks):
            if rb is not None:
                fct, fdeg, fkind = rb
                if fct.topological_dim == max_td - 1:
                    facet_groups.setdefault((fct, fdeg), []).append((idx, fkind))

        for (fct, fdeg), f_idx_kinds in facet_groups.items():
            f_indices = [i for i, _ in f_idx_kinds]
            f_parts: list[np.ndarray] = []
            for i, fkind in f_idx_kinds:
                raw_f = np.asarray(mio.cells[i].data, dtype=np.int32)
                _, ext_to_fe = _get_node_permutation(fct, fdeg, fkind)
                f_parts.append(raw_f[:, ext_to_fe])
            f_conn = np.vstack(f_parts)
            f_ids = _extract_block_tags(mio, f_indices, tag_key=tkey)
            if f_ids is not None:
                facet_blocks.append(
                    FacetBlock(cell_type=fct, degree=fdeg, facets=f_conn, tags=f_ids)
                )
    elif max_td == 1:
        v_indices = [idx for idx, block in enumerate(mio.cells) if block.type == "vertex"]
        if v_indices:
            f_conn = np.vstack(
                [np.asarray(mio.cells[i].data, dtype=np.int32) for i in v_indices]
            )
            f_ids = _extract_block_tags(mio, v_indices, tag_key=tkey)
            if f_ids is not None:
                fdeg = (
                    cell_blocks[0].degree
                    if len({b.degree for b in cell_blocks}) == 1
                    else 1
                )
                facet_blocks.append(
                    FacetBlock(cell_type=None, degree=fdeg, facets=f_conn, tags=f_ids)
                )

    return Mesh.from_blocks(
        vertices=points,
        cell_blocks=cell_blocks,
        region_names=region_names or None,
        facet_blocks=facet_blocks or None,
        boundary_names=boundary_names or None,
    )
