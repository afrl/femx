"""Optional VTU/VTK/Gmsh/Exodus mesh file I/O using ``meshio`` (lazily imported)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..reference.elements import CellType
from .mesh import Mesh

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

_MESHIO_TO_FE: dict[str, tuple[CellType, int]] = {
    name: key for key, name in _FE_TO_MESHIO.items()
}

_TAG_KEYS = ("gmsh:physical", "medit:ref", "cell_tags", "physical_tags")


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
    """Write ``mesh`` and optional nodal/cell fields to a VTU (or meshio-supported) file."""
    meshio = _import_meshio()
    key = (mesh.cell_type, mesh.degree)
    if key not in _FE_TO_MESHIO:
        raise ValueError(f"Unsupported mesh type for VTU export: {key}.")
    cell_name = _FE_TO_MESHIO[key]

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
        c_data["cell_tags"] = [np.asarray(mesh.cell_tags, dtype=np.int32)]
    if cell_data:
        for name, val in cell_data.items():
            c_data[name] = [np.asarray(val)]

    field_data: dict[str, np.ndarray] | None = None
    if mesh.region_names or mesh.boundary_names:
        fd: dict[str, np.ndarray] = {}
        td = mesh.cell_type.topological_dim
        for name, tid in mesh.region_names.items():
            fd[name] = np.array([int(tid), td], dtype=np.int32)
        for name, tid in mesh.boundary_names.items():
            fd[name] = np.array([int(tid), max(0, td - 1)], dtype=np.int32)
        field_data = fd

    mio_mesh = meshio.Mesh(
        points=points,
        cells=[(cell_name, np.asarray(mesh.cells, dtype=np.int32))],
        point_data=p_data or None,
        cell_data=c_data or None,
        field_data=field_data,
    )
    meshio.write(str(path), mio_mesh)


def _extract_block_tags(mio: Any, block_indices: list[int]) -> np.ndarray | None:
    """Extract concatenated physical/region tags across ``block_indices``."""
    if mio.cell_data:
        for tkey in _TAG_KEYS:
            if tkey in mio.cell_data:
                arrays = [np.asarray(mio.cell_data[tkey][i], dtype=np.int32) for i in block_indices]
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

    Retains multi-block volumetric cells, physical region tags (``gmsh:physical``,
    ``medit:ref``, ``cell_tags``, or Exodus block IDs), named physical groups from
    ``field_data``, and lower-dimensional tagged boundary facets.
    """
    meshio = _import_meshio()
    mio = meshio.read(str(path))

    # Pick the highest-topological-dimension supported cell type, then concatenate ALL
    # blocks of that (cell_type, degree) so Gmsh physical groups and Exodus blocks merge cleanly.
    chosen_key: tuple[CellType, int] | None = None
    for block in mio.cells:
        if block.type in _MESHIO_TO_FE:
            key = _MESHIO_TO_FE[block.type]
            if chosen_key is None or key[0].topological_dim > chosen_key[0].topological_dim:
                chosen_key = key

    if chosen_key is None:
        found = [b.type for b in mio.cells]
        raise ValueError(f"No supported cell types found in {path}; found {found}.")

    cell_type, degree = chosen_key
    vol_indices = [
        idx
        for idx, block in enumerate(mio.cells)
        if block.type in _MESHIO_TO_FE and _MESHIO_TO_FE[block.type] == chosen_key
    ]
    cells = np.vstack([np.asarray(mio.cells[i].data, dtype=np.int32) for i in vol_indices])
    cell_tags = _extract_block_tags(mio, vol_indices)

    points = np.asarray(mio.points, dtype=np.float64)
    td = cell_type.topological_dim
    if dim is not None:
        points = points[:, :dim]
    else:
        if points.shape[1] > td and np.all(points[:, td:] == 0.0):
            points = points[:, :td]

    # Extract named physical regions and boundaries from field_data (Gmsh convention: [tag_id, dim]).
    region_names: dict[str, int] = {}
    boundary_names: dict[str, int] = {}
    if getattr(mio, "field_data", None):
        for name, meta in mio.field_data.items():
            meta_arr = np.asarray(meta).ravel()
            if meta_arr.size >= 2:
                tag_id, fdim = int(meta_arr[0]), int(meta_arr[1])
                if fdim == td:
                    region_names[str(name)] = tag_id
                elif fdim == td - 1:
                    boundary_names[str(name)] = tag_id

    # Extract lower-dimensional tagged boundary facets if present.
    facet_tags: tuple[np.ndarray, np.ndarray] | None = None
    fct = cell_type.facet_cell_type
    if fct is not None:
        f_key = (fct, degree)
        f_indices = [
            idx
            for idx, block in enumerate(mio.cells)
            if block.type in _MESHIO_TO_FE and _MESHIO_TO_FE[block.type] == f_key
        ]
        if f_indices:
            f_conn = np.vstack([np.asarray(mio.cells[i].data, dtype=np.int32) for i in f_indices])
            f_ids = _extract_block_tags(mio, f_indices)
            if f_ids is not None:
                facet_tags = (f_conn, f_ids)
    elif td == 1:
        # 1D vertex boundary tags
        v_indices = [idx for idx, block in enumerate(mio.cells) if block.type == "vertex"]
        if v_indices:
            f_conn = np.vstack([np.asarray(mio.cells[i].data, dtype=np.int32) for i in v_indices])
            f_ids = _extract_block_tags(mio, v_indices)
            if f_ids is not None:
                facet_tags = (f_conn, f_ids)

    return Mesh(
        vertices=points,
        cells=cells,
        cell_type=cell_type,
        degree=degree,
        cell_tags=cell_tags,
        region_names=region_names or None,
        facet_tags=facet_tags,
        boundary_names=boundary_names or None,
    )
