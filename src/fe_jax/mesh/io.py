"""Optional VTU/VTK mesh file I/O using ``meshio`` (lazily imported)."""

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


def _import_meshio() -> Any:
    try:
        import meshio  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "Install optional dependency 'meshio' (e.g. `pip install 'fea-in-jax[io]'`) "
            "to use VTU/VTK mesh file I/O."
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

    mio_mesh = meshio.Mesh(
        points=points,
        cells=[(cell_name, np.asarray(mesh.cells, dtype=np.int32))],
        point_data=p_data or None,
        cell_data=c_data or None,
    )
    meshio.write(str(path), mio_mesh)


def read_mesh(path: str | Path, *, dim: int | None = None) -> Mesh:
    """Read a mesh file supported by ``meshio`` into a ``fe_jax.mesh.Mesh``."""
    meshio = _import_meshio()
    mio = meshio.read(str(path))

    # Pick the highest-topological-dimension supported cell block.
    chosen_block = None
    chosen_idx = -1
    chosen_key: tuple[CellType, int] | None = None
    for idx, block in enumerate(mio.cells):
        if block.type in _MESHIO_TO_FE:
            key = _MESHIO_TO_FE[block.type]
            if chosen_key is None or key[0].topological_dim > chosen_key[0].topological_dim:
                chosen_block = block
                chosen_idx = idx
                chosen_key = key

    if chosen_block is None or chosen_key is None:
        found = [b.type for b in mio.cells]
        raise ValueError(f"No supported cell types found in {path}; found {found}.")

    cell_type, degree = chosen_key
    points = np.asarray(mio.points, dtype=np.float64)
    if dim is not None:
        points = points[:, :dim]
    else:
        td = cell_type.topological_dim
        if points.shape[1] > td and np.all(points[:, td:] == 0.0):
            points = points[:, :td]

    cell_tags = None
    if mio.cell_data and "cell_tags" in mio.cell_data:
        cell_tags = np.asarray(mio.cell_data["cell_tags"][chosen_idx], dtype=np.int32)

    return Mesh(
        vertices=points,
        cells=np.asarray(chosen_block.data, dtype=np.int32),
        cell_type=cell_type,
        degree=degree,
        cell_tags=cell_tags,
    )
