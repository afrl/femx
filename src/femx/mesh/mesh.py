"""First-principles finite element meshes, topology queries, refinement, and generators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..reference.elements import CellType, get_reference_element


def _unique_midpoints(
    vertices: np.ndarray,
    groups: np.ndarray,
    offset: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate vertex groups by sorted node tuples and compute midpoints.

    Parameters
    ----------
    vertices : np.ndarray of shape (V, D)
    groups : np.ndarray of shape (M, K), int32
    offset : int
        Starting global node index for newly created midpoint nodes.

    Returns
    -------
    new_coords : np.ndarray of shape (U, D), float64
    node_ids : np.ndarray of shape (M,), int32
    """
    sorted_groups = np.sort(groups, axis=1)
    unique_keys, inverse = np.unique(sorted_groups, axis=0, return_inverse=True)
    new_coords = vertices[unique_keys].mean(axis=1)
    node_ids = (offset + inverse).astype(np.int32)
    return new_coords, node_ids


# Sub-cell connectivity tables expressed in degree-2 local node indices.
_REFINE_SUBCELLS: dict[CellType, np.ndarray] = {
    CellType.INTERVAL: np.array([[0, 2], [2, 1]], dtype=np.int32),
    CellType.TRIANGLE: np.array(
        [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]], dtype=np.int32
    ),
    CellType.QUAD: np.array(
        [[0, 4, 8, 7], [4, 1, 5, 8], [8, 5, 2, 6], [7, 8, 6, 3]], dtype=np.int32
    ),
}

# Build HEXAHEDRON 1-to-8 refinement table from the 3x3x3 Q2 local node grid.
_HEX_GRID = np.array(
    [
        # iz = 0 (bottom, zeta = -1)
        [[0, 11, 3], [8, 24, 10], [1, 9, 2]],
        # iz = 1 (middle, zeta = 0)
        [[16, 20, 19], [22, 26, 23], [17, 21, 18]],
        # iz = 2 (top, zeta = +1)
        [[4, 15, 7], [12, 25, 14], [5, 13, 6]],
    ],
    dtype=np.int32,
)
# _HEX_GRID indexed as [iz, ix, iy]
_HEX_SUBCELLS = np.array(
    [
        [
            _HEX_GRID[az, ax, ay],
            _HEX_GRID[az, ax + 1, ay],
            _HEX_GRID[az, ax + 1, ay + 1],
            _HEX_GRID[az, ax, ay + 1],
            _HEX_GRID[az + 1, ax, ay],
            _HEX_GRID[az + 1, ax + 1, ay],
            _HEX_GRID[az + 1, ax + 1, ay + 1],
            _HEX_GRID[az + 1, ax, ay + 1],
        ]
        for az in (0, 1)
        for ay in (0, 1)
        for ax in (0, 1)
    ],
    dtype=np.int32,
)
_REFINE_SUBCELLS[CellType.HEXAHEDRON] = _HEX_SUBCELLS


@dataclass(frozen=True)
class Mesh:
    """Unstructured or structured finite element mesh supporting linear and quadratic cells."""

    vertices: np.ndarray
    cells: np.ndarray
    cell_type: CellType
    degree: int = 1
    cell_tags: np.ndarray | None = None
    region_names: Mapping[str, int] | None = None
    facet_tags: tuple[np.ndarray, np.ndarray] | None = None
    boundary_names: Mapping[str, int] | None = None

    def __post_init__(self) -> None:
        verts = np.asarray(self.vertices, dtype=np.float64)
        if verts.ndim == 1:
            verts = verts[:, None]
        if verts.ndim != 2:
            raise ValueError(f"vertices must be 2D (V, D) or 1D (V,), got shape {verts.shape}.")

        cells = np.asarray(self.cells, dtype=np.int32)
        if cells.ndim != 2:
            raise ValueError(f"cells must be 2D (E, N_cell), got shape {cells.shape}.")

        ref = get_reference_element(self.cell_type, self.degree)
        if cells.shape[1] != ref.n_nodes:
            raise ValueError(
                f"Expected {ref.n_nodes} nodes per cell for ({self.cell_type.value}, "
                f"degree={self.degree}), got {cells.shape[1]}."
            )
        if verts.shape[1] < self.cell_type.topological_dim:
            raise ValueError(
                f"Spatial dimension ({verts.shape[1]}) cannot be smaller than cell "
                f"topological dimension ({self.cell_type.topological_dim})."
            )
        if cells.size > 0 and (cells.min() < 0 or cells.max() >= verts.shape[0]):
            raise ValueError("Cell connectivity contains out-of-range vertex indices.")

        tags: np.ndarray | None = None
        if self.cell_tags is not None:
            tags = np.asarray(self.cell_tags, dtype=np.int32)
            if tags.shape != (cells.shape[0],):
                raise ValueError(
                    f"cell_tags must have shape ({cells.shape[0]},), got {tags.shape}."
                )

        reg_names: dict[str, int] = {}
        if self.region_names is not None:
            reg_names = {str(k): int(v) for k, v in self.region_names.items()}

        ftags: tuple[np.ndarray, np.ndarray] | None = None
        if self.facet_tags is not None:
            f_conn, f_ids = self.facet_tags
            f_conn_arr = np.asarray(f_conn, dtype=np.int32)
            f_ids_arr = np.asarray(f_ids, dtype=np.int32)
            if f_conn_arr.ndim == 1:
                f_conn_arr = f_conn_arr[:, None]
            if f_conn_arr.ndim != 2:
                raise ValueError(
                    f"facet_tags facets must be 2D (F, N_f), got shape {f_conn_arr.shape}."
                )
            if f_ids_arr.shape != (f_conn_arr.shape[0],):
                raise ValueError(
                    f"facet_tags ids must have shape ({f_conn_arr.shape[0]},), got {f_ids_arr.shape}."
                )
            ftags = (f_conn_arr, f_ids_arr)

        bnd_names: dict[str, int] = {}
        if self.boundary_names is not None:
            bnd_names = {str(k): int(v) for k, v in self.boundary_names.items()}

        object.__setattr__(self, "vertices", verts)
        object.__setattr__(self, "cells", cells)
        object.__setattr__(self, "cell_tags", tags)
        object.__setattr__(self, "region_names", reg_names)
        object.__setattr__(self, "facet_tags", ftags)
        object.__setattr__(self, "boundary_names", bnd_names)

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.cells.shape[0])

    @property
    def dim(self) -> int:
        return int(self.vertices.shape[1])

    @property
    def n_nodes_per_cell(self) -> int:
        return int(self.cells.shape[1])

    def cell_centroids(self) -> np.ndarray:
        """Return corner-vertex centroids of all cells, shape ``(E, D)``, ``float64``."""
        n_corners = self.cell_type.n_vertices
        return self.vertices[self.cells[:, :n_corners]].mean(axis=1)

    def with_regions(
        self,
        regions: Mapping[str | int, Callable[[np.ndarray], Any] | Sequence[int] | np.ndarray],
        *,
        default_tag: int | None = None,
        allow_override: bool = False,
    ) -> Mesh:
        """Return a new :class:`Mesh` with ``cell_tags`` and ``region_names`` populated.

        Each value in ``regions`` may be:
        - a callable ``predicate(cell_centroids) -> bool[E]``
        - a boolean mask of shape ``(E,)``
        - an integer sequence/array of cell indices
        """
        n_cells = self.n_cells
        tags = np.full((n_cells,), -1 if default_tag is None else int(default_tag), dtype=np.int32)
        assigned = np.zeros((n_cells,), dtype=bool)
        reg_names: dict[str, int] = {}
        centroids = self.cell_centroids()

        used_ids: set[int] = {int(k) for k in regions if isinstance(k, (int, np.integer))}
        if default_tag is not None:
            used_ids.add(int(default_tag))
        next_id = 1

        for key, selector in regions.items():
            if isinstance(key, (int, np.integer)):
                tag_id = int(key)
            else:
                while next_id in used_ids:
                    next_id += 1
                tag_id = next_id
                used_ids.add(tag_id)
                reg_names[str(key)] = tag_id

            if callable(selector):
                mask = np.asarray(selector(centroids), dtype=bool)
                if mask.ndim == 2 and mask.shape[1] == 1:
                    mask = mask[:, 0]
                if mask.shape != (n_cells,):
                    raise ValueError(
                        f"Region {key!r} predicate must return shape ({n_cells},), got {mask.shape}."
                    )
            else:
                arr = np.asarray(selector)
                if arr.dtype == bool:
                    if arr.shape != (n_cells,):
                        raise ValueError(
                            f"Region {key!r} boolean mask must have shape ({n_cells},), got {arr.shape}."
                        )
                    mask = arr
                else:
                    idx = np.asarray(arr, dtype=np.int64).ravel()
                    if idx.size > 0 and (idx.min() < 0 or idx.max() >= n_cells):
                        raise ValueError(f"Region {key!r} cell indices out of range [0, {n_cells}).")
                    mask = np.zeros((n_cells,), dtype=bool)
                    mask[idx] = True

            if not allow_override and np.any(assigned & mask):
                raise ValueError(
                    f"Region {key!r} overlaps with a previously assigned region "
                    f"(pass allow_override=True to permit last-wins override)."
                )
            tags[mask] = tag_id
            assigned |= mask

        if default_tag is None and not np.all(assigned):
            n_missing = int(np.sum(~assigned))
            raise ValueError(
                f"{n_missing} of {n_cells} cells were not assigned to any region "
                f"(cover all cells or pass default_tag)."
            )

        return Mesh(
            vertices=self.vertices.copy(),
            cells=self.cells.copy(),
            cell_type=self.cell_type,
            degree=self.degree,
            cell_tags=tags,
            region_names=reg_names,
            facet_tags=self.facet_tags,
            boundary_names=dict(self.boundary_names),
        )

    def resolve_region_tag(self, region: str | int) -> int:
        """Resolve a region name or integer tag ID to its integer ``cell_tags`` value."""
        if isinstance(region, (int, np.integer)):
            return int(region)
        if region in self.region_names:
            return int(self.region_names[region])
        raise KeyError(
            f"Unknown region {region!r}; available named regions: {tuple(self.region_names.keys())}."
        )

    def cells_in_region(self, region: str | int) -> np.ndarray:
        """Return sorted ``int32`` cell indices belonging to ``region``."""
        if self.cell_tags is None:
            raise ValueError("Mesh has no cell_tags; call mesh.with_regions(...) or read a tagged mesh.")
        tag_id = self.resolve_region_tag(region)
        return np.flatnonzero(self.cell_tags == tag_id).astype(np.int32)

    def resolve_boundary_tag(self, boundary: str | int) -> int:
        """Resolve a boundary name or integer tag ID to its integer ``facet_tags`` value."""
        if isinstance(boundary, (int, np.integer)):
            return int(boundary)
        if boundary in self.boundary_names:
            return int(self.boundary_names[boundary])
        raise KeyError(
            f"Unknown boundary {boundary!r}; available named boundaries: {tuple(self.boundary_names.keys())}."
        )

    def facets_with_tag(self, boundary: str | int) -> np.ndarray:
        """Return tagged facet connectivity ``(F_b, N_f)`` matching ``boundary``."""
        if self.facet_tags is None:
            raise ValueError("Mesh has no facet_tags.")
        tag_id = self.resolve_boundary_tag(boundary)
        f_conn, f_ids = self.facet_tags
        return f_conn[f_ids == tag_id].astype(np.int32)

    def boundary_facets(self) -> np.ndarray:
        """Return unique outward-oriented exterior boundary facets of shape ``(F_b, N_facet)``."""
        ref = get_reference_element(self.cell_type, self.degree)
        facet_local = np.asarray(ref.facet_local_nodes, dtype=np.intp)
        # Shape: (E, n_facets, N_facet) -> (E * n_facets, N_facet)
        all_facets = self.cells[:, facet_local].reshape(-1, facet_local.shape[1])
        if all_facets.shape[0] == 0:
            return all_facets.astype(np.int32)

        keys = np.sort(all_facets, axis=1)
        _, first_idx, counts = np.unique(
            keys, axis=0, return_index=True, return_counts=True
        )
        boundary_idx = np.sort(first_idx[counts == 1])
        return all_facets[boundary_idx].astype(np.int32)

    def boundary_vertices(self) -> np.ndarray:
        """Return sorted unique exterior boundary node indices (``int32``)."""
        bfacets = self.boundary_facets()
        if bfacets.size == 0:
            return np.empty((0,), dtype=np.int32)
        return np.unique(bfacets.ravel()).astype(np.int32)

    def locate_vertices(
        self, predicate: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """Return sorted ``int32`` vertex indices where ``predicate(vertices)`` is True."""
        mask = np.asarray(predicate(self.vertices), dtype=bool)
        if mask.ndim == 2 and mask.shape[1] == 1:
            mask = mask[:, 0]
        if mask.shape != (self.n_vertices,):
            raise ValueError(
                f"predicate must return boolean array of shape ({self.n_vertices},), "
                f"got {mask.shape}."
            )
        return np.flatnonzero(mask).astype(np.int32)

    def locate_boundary_facets(
        self,
        predicate: Callable[[np.ndarray], np.ndarray],
        *,
        on_midpoint: bool = True,
    ) -> np.ndarray:
        """Return exterior boundary facets satisfying ``predicate``.

        Parameters
        ----------
        predicate : callable mapping coordinates ``(M, D) -> (M,)`` bool
        on_midpoint : bool, default True
            If True, evaluate ``predicate`` at each facet's corner midpoint.
            If False, require ``predicate`` to hold at all nodes of the facet.
        """
        bfacets = self.boundary_facets()
        if bfacets.shape[0] == 0:
            return bfacets

        if on_midpoint:
            fct = self.cell_type.facet_cell_type
            n_corners = 1 if fct is None else fct.n_vertices
            midpoints = self.vertices[bfacets[:, :n_corners]].mean(axis=1)
            mask = np.asarray(predicate(midpoints), dtype=bool)
            if mask.ndim == 2 and mask.shape[1] == 1:
                mask = mask[:, 0]
            if mask.shape != (bfacets.shape[0],):
                raise ValueError(
                    f"predicate must return shape ({bfacets.shape[0]},), got {mask.shape}."
                )
        else:
            coords = self.vertices[bfacets].reshape(-1, self.dim)
            node_mask = np.asarray(predicate(coords), dtype=bool)
            if node_mask.ndim == 2 and node_mask.shape[1] == 1:
                node_mask = node_mask[:, 0]
            mask = node_mask.reshape(bfacets.shape[0], bfacets.shape[1]).all(axis=1)

        return bfacets[mask].astype(np.int32)

    def to_quadratic(self) -> Mesh:
        """Elevate a linear (``degree=1``) mesh to quadratic (``degree=2``)."""
        if self.degree == 2:
            return self
        if self.degree != 1:
            raise ValueError(f"Cannot elevate mesh of degree {self.degree} to quadratic.")

        E = self.n_cells
        c = self.cells
        vert_blocks = [self.vertices]
        offset = self.n_vertices

        if self.cell_type == CellType.INTERVAL:
            mid_coords, mid_ids = _unique_midpoints(self.vertices, c[:, [0, 1]], offset)
            vert_blocks.append(mid_coords)
            new_cells = np.column_stack([c, mid_ids])

        elif self.cell_type == CellType.TRIANGLE:
            edges = np.stack([c[:, [0, 1]], c[:, [1, 2]], c[:, [2, 0]]], axis=1).reshape(-1, 2)
            edge_coords, edge_ids = _unique_midpoints(self.vertices, edges, offset)
            vert_blocks.append(edge_coords)
            new_cells = np.hstack([c, edge_ids.reshape(E, 3)])

        elif self.cell_type == CellType.QUAD:
            edges = np.stack(
                [c[:, [0, 1]], c[:, [1, 2]], c[:, [2, 3]], c[:, [3, 0]]], axis=1
            ).reshape(-1, 2)
            edge_coords, edge_ids = _unique_midpoints(self.vertices, edges, offset)
            vert_blocks.append(edge_coords)
            offset += edge_coords.shape[0]

            center_coords = self.vertices[c].mean(axis=1)
            center_ids = np.arange(offset, offset + E, dtype=np.int32)
            vert_blocks.append(center_coords)
            new_cells = np.hstack([c, edge_ids.reshape(E, 4), center_ids[:, None]])

        elif self.cell_type == CellType.TETRAHEDRON:
            edge_pairs = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
            edges = np.stack([c[:, list(ep)] for ep in edge_pairs], axis=1).reshape(-1, 2)
            edge_coords, edge_ids = _unique_midpoints(self.vertices, edges, offset)
            vert_blocks.append(edge_coords)
            new_cells = np.hstack([c, edge_ids.reshape(E, 6)])

        elif self.cell_type == CellType.HEXAHEDRON:
            edge_pairs = (
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            )
            edges = np.stack([c[:, list(ep)] for ep in edge_pairs], axis=1).reshape(-1, 2)
            edge_coords, edge_ids = _unique_midpoints(self.vertices, edges, offset)
            vert_blocks.append(edge_coords)
            offset += edge_coords.shape[0]

            # VTK_TRIQUADRATIC_HEXAHEDRON face center order: -x, +x, -y, +y, -z, +z
            face_quads = (
                (3, 0, 4, 7),
                (1, 2, 6, 5),
                (0, 1, 5, 4),
                (2, 3, 7, 6),
                (0, 3, 2, 1),
                (4, 5, 6, 7),
            )
            faces = np.stack([c[:, list(fq)] for fq in face_quads], axis=1).reshape(-1, 4)
            face_coords, face_ids = _unique_midpoints(self.vertices, faces, offset)
            vert_blocks.append(face_coords)
            offset += face_coords.shape[0]

            center_coords = self.vertices[c].mean(axis=1)
            center_ids = np.arange(offset, offset + E, dtype=np.int32)
            vert_blocks.append(center_coords)

            new_cells = np.hstack(
                [c, edge_ids.reshape(E, 12), face_ids.reshape(E, 6), center_ids[:, None]]
            )
        else:
            raise ValueError(f"Unsupported cell type: {self.cell_type}.")

        new_cells_i32 = new_cells.astype(np.int32)
        new_ftags: tuple[np.ndarray, np.ndarray] | None = None
        if self.facet_tags is not None:
            old_f, old_fids = self.facet_tags
            ref2 = get_reference_element(self.cell_type, 2)
            floc2 = np.asarray(ref2.facet_local_nodes, dtype=np.intp)
            fct = self.cell_type.facet_cell_type
            n_fcorners = 1 if fct is None else fct.n_vertices
            all_f2 = new_cells_i32[:, floc2].reshape(-1, floc2.shape[1])
            lookup: dict[tuple[int, ...], np.ndarray] = {}
            for row in all_f2:
                key = tuple(sorted(int(v) for v in row[:n_fcorners]))
                lookup[key] = row
            elev_rows = []
            elev_ids = []
            for row, tid in zip(old_f, old_fids):
                key = tuple(sorted(int(v) for v in row[:n_fcorners]))
                if key in lookup:
                    elev_rows.append(lookup[key])
                    elev_ids.append(int(tid))
            if elev_rows:
                new_ftags = (
                    np.asarray(elev_rows, dtype=np.int32),
                    np.asarray(elev_ids, dtype=np.int32),
                )
            else:
                new_ftags = (
                    np.empty((0, floc2.shape[1]), dtype=np.int32),
                    np.empty((0,), dtype=np.int32),
                )

        return Mesh(
            vertices=np.vstack(vert_blocks),
            cells=new_cells_i32,
            cell_type=self.cell_type,
            degree=2,
            cell_tags=None if self.cell_tags is None else self.cell_tags.copy(),
            region_names=dict(self.region_names),
            facet_tags=new_ftags,
            boundary_names=dict(self.boundary_names),
        )

    def refine(self, times: int = 1) -> Mesh:
        """Uniformly refine the mesh ``times`` levels, preserving orientation and tags."""
        if times < 0:
            raise ValueError(f"times must be non-negative, got {times}.")
        if times == 0:
            return self
        if self.cell_type == CellType.TETRAHEDRON:
            raise NotImplementedError(
                "Use box_tet(nx, ny, nz) for refined 3D tetrahedral meshes."
            )

        if self.degree == 2:
            # Extract compact linear corner sub-mesh, refine, and re-elevate.
            corner_cells = self.cells[:, : self.cell_type.n_vertices]
            used, inverse = np.unique(corner_cells, return_inverse=True)
            lin_ftags: tuple[np.ndarray, np.ndarray] | None = None
            if self.facet_tags is not None:
                f_conn, f_ids = self.facet_tags
                fct = self.cell_type.facet_cell_type
                n_fc = 1 if fct is None else fct.n_vertices
                f_corners = f_conn[:, :n_fc]
                remapped = np.searchsorted(used, f_corners).astype(np.int32)
                lin_ftags = (remapped, f_ids.copy())
            linear_mesh = Mesh(
                vertices=self.vertices[used],
                cells=inverse.reshape(corner_cells.shape).astype(np.int32),
                cell_type=self.cell_type,
                degree=1,
                cell_tags=self.cell_tags,
                region_names=dict(self.region_names),
                facet_tags=lin_ftags,
                boundary_names=dict(self.boundary_names),
            )
            return linear_mesh.refine(times).to_quadratic()

        subcell_table = _REFINE_SUBCELLS[self.cell_type]
        n_sub = subcell_table.shape[0]
        fct = self.cell_type.facet_cell_type
        mesh = self
        for _ in range(times):
            q2 = mesh.to_quadratic()
            new_cells = q2.cells[:, subcell_table].reshape(-1, self.cell_type.n_vertices)
            new_tags = (
                None if mesh.cell_tags is None else np.repeat(mesh.cell_tags, n_sub)
            )
            new_ftags: tuple[np.ndarray, np.ndarray] | None = None
            if q2.facet_tags is not None:
                qf_conn, qf_ids = q2.facet_tags
                if fct is None:
                    new_ftags = (qf_conn.copy(), qf_ids.copy())
                else:
                    fsub = _REFINE_SUBCELLS[fct]
                    new_fconn = qf_conn[:, fsub].reshape(-1, fct.n_vertices).astype(np.int32)
                    new_fids = np.repeat(qf_ids, fsub.shape[0]).astype(np.int32)
                    new_ftags = (new_fconn, new_fids)
            mesh = Mesh(
                vertices=q2.vertices,
                cells=new_cells.astype(np.int32),
                cell_type=self.cell_type,
                degree=1,
                cell_tags=new_tags,
                region_names=dict(mesh.region_names),
                facet_tags=new_ftags,
                boundary_names=dict(mesh.boundary_names),
            )
        return mesh


# ---------------------------------------------------------------------------
# Structured mesh constructors
# ---------------------------------------------------------------------------


def _validate_positive_ints(*vals: int) -> None:
    for v in vals:
        if int(v) < 1:
            raise ValueError(f"Subdivision counts must be >= 1, got {v}.")


def _validate_bounds(bounds: Sequence[tuple[float, float]], dim: int) -> list[tuple[float, float]]:
    if len(bounds) != dim:
        raise ValueError(f"Expected {dim} coordinate bounds, got {len(bounds)}.")
    out: list[tuple[float, float]] = []
    for lo, hi in bounds:
        lo_f, hi_f = float(lo), float(hi)
        if not (hi_f > lo_f):
            raise ValueError(f"Invalid bound ({lo_f}, {hi_f}): upper must exceed lower.")
        out.append((lo_f, hi_f))
    return out


def unit_interval(
    nx: int,
    x0: float = 0.0,
    x1: float = 1.0,
    degree: int = 1,
) -> Mesh:
    """Create a 1D interval mesh on ``[x0, x1]`` with ``nx`` elements."""
    _validate_positive_ints(nx)
    if not (float(x1) > float(x0)):
        raise ValueError(f"x1 ({x1}) must be greater than x0 ({x0}).")
    if degree not in (1, 2):
        raise ValueError(f"Supported degrees are 1 and 2, got {degree}.")

    verts = np.linspace(float(x0), float(x1), nx + 1, dtype=np.float64)[:, None]
    idx = np.arange(nx, dtype=np.int32)
    cells = np.column_stack([idx, idx + 1])
    mesh = Mesh(vertices=verts, cells=cells, cell_type=CellType.INTERVAL, degree=1)
    return mesh.to_quadratic() if degree == 2 else mesh


def rectangle_quad(
    nx: int,
    ny: int,
    bounds: Sequence[tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0)),
    degree: int = 1,
) -> Mesh:
    """Create a positively oriented structured 2D quadrilateral mesh."""
    _validate_positive_ints(nx, ny)
    (x0, x1), (y0, y1) = _validate_bounds(bounds, 2)
    if degree not in (1, 2):
        raise ValueError(f"Supported degrees are 1 and 2, got {degree}.")

    xs = np.linspace(x0, x1, nx + 1, dtype=np.float64)
    ys = np.linspace(y0, y1, ny + 1, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    verts = np.column_stack([xx.ravel(), yy.ravel()])

    ix = np.arange(nx, dtype=np.int32)
    iy = np.arange(ny, dtype=np.int32)
    ii, jj = np.meshgrid(ix, iy, indexing="xy")
    n00 = (jj * (nx + 1) + ii).ravel()
    n10 = n00 + 1
    n11 = n00 + (nx + 1) + 1
    n01 = n00 + (nx + 1)
    cells = np.column_stack([n00, n10, n11, n01])

    mesh = Mesh(vertices=verts, cells=cells, cell_type=CellType.QUAD, degree=1)
    return mesh.to_quadratic() if degree == 2 else mesh


unit_square_quad = rectangle_quad


def rectangle_tri(
    nx: int,
    ny: int,
    bounds: Sequence[tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0)),
    degree: int = 1,
) -> Mesh:
    """Create a positively oriented structured 2D triangular mesh."""
    _validate_positive_ints(nx, ny)
    (x0, x1), (y0, y1) = _validate_bounds(bounds, 2)
    if degree not in (1, 2):
        raise ValueError(f"Supported degrees are 1 and 2, got {degree}.")

    xs = np.linspace(x0, x1, nx + 1, dtype=np.float64)
    ys = np.linspace(y0, y1, ny + 1, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    verts = np.column_stack([xx.ravel(), yy.ravel()])

    ix = np.arange(nx, dtype=np.int32)
    iy = np.arange(ny, dtype=np.int32)
    ii, jj = np.meshgrid(ix, iy, indexing="xy")
    n00 = (jj * (nx + 1) + ii).ravel()
    n10 = n00 + 1
    n11 = n00 + (nx + 1) + 1
    n01 = n00 + (nx + 1)

    t1 = np.column_stack([n00, n10, n11])
    t2 = np.column_stack([n00, n11, n01])
    cells = np.empty((2 * n00.size, 3), dtype=np.int32)
    cells[0::2] = t1
    cells[1::2] = t2

    mesh = Mesh(vertices=verts, cells=cells, cell_type=CellType.TRIANGLE, degree=1)
    return mesh.to_quadratic() if degree == 2 else mesh


unit_square_tri = rectangle_tri


def box_hex(
    nx: int,
    ny: int,
    nz: int,
    bounds: Sequence[tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
    degree: int = 1,
) -> Mesh:
    """Create a positively oriented structured 3D hexahedral mesh."""
    _validate_positive_ints(nx, ny, nz)
    (x0, x1), (y0, y1), (z0, z1) = _validate_bounds(bounds, 3)
    if degree not in (1, 2):
        raise ValueError(f"Supported degrees are 1 and 2, got {degree}.")

    xs = np.linspace(x0, x1, nx + 1, dtype=np.float64)
    ys = np.linspace(y0, y1, ny + 1, dtype=np.float64)
    zs = np.linspace(z0, z1, nz + 1, dtype=np.float64)
    # Vertex index: (k * (ny + 1) + j) * (nx + 1) + i
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    verts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    stride_y = nx + 1
    stride_z = (ny + 1) * (nx + 1)
    kk, jj, ii = np.meshgrid(
        np.arange(nz, dtype=np.int32),
        np.arange(ny, dtype=np.int32),
        np.arange(nx, dtype=np.int32),
        indexing="ij",
    )
    n000 = (kk * stride_z + jj * stride_y + ii).ravel()
    n100 = n000 + 1
    n110 = n000 + stride_y + 1
    n010 = n000 + stride_y
    n001 = n000 + stride_z
    n101 = n100 + stride_z
    n111 = n110 + stride_z
    n011 = n010 + stride_z
    cells = np.column_stack([n000, n100, n110, n010, n001, n101, n111, n011])

    mesh = Mesh(vertices=verts, cells=cells, cell_type=CellType.HEXAHEDRON, degree=1)
    return mesh.to_quadratic() if degree == 2 else mesh


unit_cube_hex = box_hex


def box_tet(
    nx: int,
    ny: int,
    nz: int,
    bounds: Sequence[tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
    degree: int = 1,
) -> Mesh:
    """Create a conforming, positively oriented 3D tetrahedral mesh (6-tet Kuhn split)."""
    _validate_positive_ints(nx, ny, nz)
    (x0, x1), (y0, y1), (z0, z1) = _validate_bounds(bounds, 3)
    if degree not in (1, 2):
        raise ValueError(f"Supported degrees are 1 and 2, got {degree}.")

    xs = np.linspace(x0, x1, nx + 1, dtype=np.float64)
    ys = np.linspace(y0, y1, ny + 1, dtype=np.float64)
    zs = np.linspace(z0, z1, nz + 1, dtype=np.float64)
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    verts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    stride_y = nx + 1
    stride_z = (ny + 1) * (nx + 1)
    kk, jj, ii = np.meshgrid(
        np.arange(nz, dtype=np.int32),
        np.arange(ny, dtype=np.int32),
        np.arange(nx, dtype=np.int32),
        indexing="ij",
    )
    n000 = (kk * stride_z + jj * stride_y + ii).ravel()
    n100 = n000 + 1
    n110 = n000 + stride_y + 1
    n010 = n000 + stride_y
    n001 = n000 + stride_z
    n101 = n100 + stride_z
    n111 = n110 + stride_z
    n011 = n010 + stride_z

    # 6 positively oriented Kuhn simplices per hexahedron (all share consistent face diagonals).
    tets = np.stack(
        [
            np.column_stack([n000, n100, n110, n111]),
            np.column_stack([n000, n010, n011, n111]),
            np.column_stack([n000, n001, n101, n111]),
            np.column_stack([n000, n100, n111, n101]),
            np.column_stack([n000, n010, n111, n110]),
            np.column_stack([n000, n001, n111, n011]),
        ],
        axis=1,
    ).reshape(-1, 4)

    mesh = Mesh(vertices=verts, cells=tets, cell_type=CellType.TETRAHEDRON, degree=1)
    return mesh.to_quadratic() if degree == 2 else mesh


unit_cube_tet = box_tet
