"""Optional VTU/VTK/Gmsh/Exodus mesh file I/O using ``meshio`` (lazily imported)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..reference.elements import CellType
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
    """Write ``mesh`` (single-shape or mixed) and optional nodal/cell fields to VTU/meshio."""
    meshio = _import_meshio()
    mio_cells: list[tuple[str, np.ndarray]] = []
    for block in mesh.cell_blocks:
        key = (block.cell_type, block.degree)
        if key not in _FE_TO_MESHIO:
            raise ValueError(f"Unsupported mesh type for VTU export: {key}.")
        mio_cells.append((_FE_TO_MESHIO[key], np.asarray(block.cells, dtype=np.int32)))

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

    supported_tds = [
        _MESHIO_TO_FE[block.type][0].topological_dim
        for block in mio.cells
        if block.type in _MESHIO_TO_FE
    ]
    if not supported_tds:
        found = [b.type for b in mio.cells]
        raise ValueError(f"No supported cell types found in {path}; found {found}.")

    max_td = max(supported_tds)

    # Collect ALL supported blocks at max_td grouped by (cell_type, degree) in first-seen order.
    vol_groups: dict[tuple[CellType, int], list[int]] = {}
    all_vol_indices: list[int] = []
    for idx, block in enumerate(mio.cells):
        if block.type in _MESHIO_TO_FE:
            key = _MESHIO_TO_FE[block.type]
            if key[0].topological_dim == max_td:
                vol_groups.setdefault(key, []).append(idx)
                all_vol_indices.append(idx)

    tkey = _find_tag_key(mio)
    vol_block_id_map: dict[int, int] | None = None
    if tkey is None and any(len(idxs) > 1 for idxs in vol_groups.values()):
        # Multi-block format (e.g. Exodus) with repeated element blocks -> distinct 1-based IDs.
        vol_block_id_map = {
            idx: b_id for b_id, idx in enumerate(all_vol_indices, start=1)
        }

    cell_blocks: list[CellBlock] = []
    for (ct, deg), idxs in vol_groups.items():
        cells = np.vstack([np.asarray(mio.cells[i].data, dtype=np.int32) for i in idxs])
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
        facet_groups: dict[tuple[CellType, int], list[int]] = {}
        for idx, block in enumerate(mio.cells):
            if block.type in _MESHIO_TO_FE:
                fkey = _MESHIO_TO_FE[block.type]
                if fkey[0].topological_dim == max_td - 1:
                    facet_groups.setdefault(fkey, []).append(idx)

        for (fct, fdeg), f_indices in facet_groups.items():
            f_conn = np.vstack(
                [np.asarray(mio.cells[i].data, dtype=np.int32) for i in f_indices]
            )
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
