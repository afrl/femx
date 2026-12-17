"""First-principles finite element meshes, mixed-grid blocks, topology queries, refinement, and generators."""

from __future__ import annotations

from dataclasses import dataclass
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
    if groups.shape[0] == 0:
        return (
            np.empty((0, vertices.shape[1]), dtype=np.float64),
            np.empty((0,), dtype=np.int32),
        )
    sorted_groups = np.sort(groups, axis=1)
    unique_keys, inverse = np.unique(sorted_groups, axis=0, return_inverse=True)
    new_coords = vertices[unique_keys].mean(axis=1)
    node_ids = (offset + inverse).astype(np.int32)
    return new_coords, node_ids


def _infer_facet_type_and_degree(
    topological_dim: int,
    n_nodes_per_facet: int,
    default_degree: int = 1,
) -> tuple[CellType | None, int]:
    """Infer ``(facet_cell_type, degree)`` from ``(topological_dim, n_nodes_per_facet)``."""
    if topological_dim == 1:
        if n_nodes_per_facet == 1:
            return None, int(default_degree)
    elif topological_dim == 2:
        if n_nodes_per_facet == 2:
            return CellType.INTERVAL, 1
        if n_nodes_per_facet == 3:
            return CellType.INTERVAL, 2
    elif topological_dim == 3:
        if n_nodes_per_facet == 3:
            return CellType.TRIANGLE, 1
        if n_nodes_per_facet == 6:
            return CellType.TRIANGLE, 2
        if n_nodes_per_facet == 4:
            return CellType.QUAD, 1
        if n_nodes_per_facet == 9:
            return CellType.QUAD, 2
    raise ValueError(
        f"Cannot infer facet (cell_type, degree) for topological_dim={topological_dim} "
        f"and n_nodes_per_facet={n_nodes_per_facet}."
    )


# Local edge corner pairs matching VTK/Gmsh degree-2 edge midpoint order.
_CELL_EDGE_PAIRS: dict[CellType, tuple[tuple[int, int], ...]] = {
    CellType.INTERVAL: ((0, 1),),
    CellType.TRIANGLE: ((0, 1), (1, 2), (2, 0)),
    CellType.QUAD: ((0, 1), (1, 2), (2, 3), (3, 0)),
    CellType.TETRAHEDRON: ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)),
    CellType.HEXAHEDRON: (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ),
}

# VTK_TRIQUADRATIC_HEXAHEDRON face center order: -x, +x, -y, +y, -z, +z
_HEX_FACE_QUADS: tuple[tuple[int, int, int, int], ...] = (
    (3, 0, 4, 7),
    (1, 2, 6, 5),
    (0, 1, 5, 4),
    (2, 3, 7, 6),
    (0, 3, 2, 1),
    (4, 5, 6, 7),
)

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
class CellBlock:
    """Homogeneous block of finite element cells sharing ``(cell_type, degree)``."""

    cell_type: CellType
    degree: int
    cells: np.ndarray
    cell_tags: np.ndarray | None = None

    def __post_init__(self) -> None:
        deg = int(self.degree)
        ref = get_reference_element(self.cell_type, deg)
        cells = np.asarray(self.cells, dtype=np.int32)
        if cells.ndim != 2:
            raise ValueError(f"cells must be 2D (E, N_cell), got shape {cells.shape}.")
        if cells.shape[1] != ref.n_nodes:
            raise ValueError(
                f"Expected {ref.n_nodes} nodes per cell for ({self.cell_type.value}, "
                f"degree={deg}), got {cells.shape[1]}."
            )
        tags: np.ndarray | None = None
        if self.cell_tags is not None:
            tags = np.asarray(self.cell_tags, dtype=np.int32)
            if tags.shape != (cells.shape[0],):
                raise ValueError(
                    f"cell_tags must have shape ({cells.shape[0]},), got {tags.shape}."
                )
        object.__setattr__(self, "degree", deg)
        object.__setattr__(self, "cells", cells)
        object.__setattr__(self, "cell_tags", tags)

    @property
    def n_cells(self) -> int:
        return int(self.cells.shape[0])

    @property
    def n_nodes_per_cell(self) -> int:
        return int(self.cells.shape[1])

    @property
    def topological_dim(self) -> int:
        return self.cell_type.topological_dim


@dataclass(frozen=True)
class FacetBlock:
    """Homogeneous block of boundary facets sharing ``(cell_type, degree)``."""

    cell_type: CellType | None
    degree: int
    facets: np.ndarray
    tags: np.ndarray | None = None

    def __post_init__(self) -> None:
        deg = int(self.degree)
        facets = np.asarray(self.facets, dtype=np.int32)
        if facets.ndim == 1:
            facets = facets[:, None]
        if facets.ndim != 2:
            raise ValueError(f"facets must be 2D (F, N_f), got shape {facets.shape}.")
        if self.cell_type is None:
            expected_nodes = 1
        else:
            fref = get_reference_element(self.cell_type, deg)
            expected_nodes = fref.n_nodes
        if facets.shape[1] != expected_nodes:
            cname = "vertex" if self.cell_type is None else self.cell_type.value
            raise ValueError(
                f"Expected {expected_nodes} nodes per facet for ({cname}, "
                f"degree={deg}), got {facets.shape[1]}."
            )
        tags: np.ndarray | None = None
        if self.tags is not None:
            tags = np.asarray(self.tags, dtype=np.int32)
            if tags.shape != (facets.shape[0],):
                raise ValueError(
                    f"tags must have shape ({facets.shape[0]},), got {tags.shape}."
                )
        object.__setattr__(self, "degree", deg)
        object.__setattr__(self, "facets", facets)
        object.__setattr__(self, "tags", tags)

    @property
    def n_facets(self) -> int:
        return int(self.facets.shape[0])

    @property
    def n_nodes_per_facet(self) -> int:
        return int(self.facets.shape[1])


class Mesh:
    """Unstructured or structured finite element mesh supporting single-shape and mixed-grid cells.

    May be constructed either via legacy single-shape arguments::

        Mesh(vertices, cells, cell_type, degree=1, ...)

    or via multiple same-shape :class:`CellBlock` instances::

        Mesh.from_blocks(vertices, cell_blocks, ...)
        Mesh(vertices=vertices, cell_blocks=cell_blocks, ...)

    Blocks sharing the same ``(cell_type, degree)`` are automatically coalesced
    (preserving first-seen order) so each ``(cell_type, degree)`` appears at
    most once in :attr:`cell_blocks`.
    """

    def __init__(
        self,
        vertices: np.ndarray,
        cells: np.ndarray | None = None,
        cell_type: CellType | None = None,
        degree: int = 1,
        cell_tags: np.ndarray | None = None,
        region_names: Mapping[str, int] | None = None,
        facet_tags: tuple[np.ndarray, np.ndarray] | None = None,
        boundary_names: Mapping[str, int] | None = None,
        *,
        cell_blocks: Sequence[CellBlock] | None = None,
        facet_blocks: Sequence[FacetBlock] | None = None,
    ) -> None:
        verts = np.asarray(vertices, dtype=np.float64)
        if verts.ndim == 1:
            verts = verts[:, None]
        if verts.ndim != 2:
            raise ValueError(
                f"vertices must be 2D (V, D) or 1D (V,), got shape {verts.shape}."
            )

        if cell_blocks is not None:
            if cells is not None or cell_type is not None:
                raise ValueError(
                    "Specify either (cells, cell_type) or cell_blocks, not both."
                )
            raw_blocks = list(cell_blocks)
            if not raw_blocks:
                raise ValueError("cell_blocks must contain at least one CellBlock.")
            for blk in raw_blocks:
                if not isinstance(blk, CellBlock):
                    raise TypeError(
                        f"cell_blocks entries must be CellBlock instances, got {type(blk).__name__}."
                    )
            if cell_tags is not None:
                if any(b.cell_tags is not None for b in raw_blocks):
                    raise ValueError(
                        "Cannot pass global cell_tags when CellBlock.cell_tags are already set."
                    )
                gtags = np.asarray(cell_tags, dtype=np.int32)
                total_raw = sum(b.n_cells for b in raw_blocks)
                if gtags.shape != (total_raw,):
                    raise ValueError(
                        f"cell_tags must have shape ({total_raw},), got {gtags.shape}."
                    )
                sliced: list[CellBlock] = []
                pos = 0
                for b in raw_blocks:
                    sliced.append(
                        CellBlock(
                            cell_type=b.cell_type,
                            degree=b.degree,
                            cells=b.cells,
                            cell_tags=gtags[pos : pos + b.n_cells],
                        )
                    )
                    pos += b.n_cells
                raw_blocks = sliced
        else:
            if cells is None or cell_type is None:
                raise ValueError(
                    "Mesh requires either (cells, cell_type) or cell_blocks."
                )
            raw_blocks = [
                CellBlock(
                    cell_type=cell_type,
                    degree=int(degree),
                    cells=cells,
                    cell_tags=cell_tags,
                )
            ]

        # Validate common topological dimension and vertex bounds.
        td = raw_blocks[0].topological_dim
        for blk in raw_blocks:
            if blk.topological_dim != td:
                raise ValueError(
                    f"All CellBlocks in a Mesh must share the same topological_dim; "
                    f"got {td} and {blk.topological_dim} ({blk.cell_type.value})."
                )
            if blk.cells.size > 0 and (
                blk.cells.min() < 0 or blk.cells.max() >= verts.shape[0]
            ):
                raise ValueError("Cell connectivity contains out-of-range vertex indices.")

        if verts.shape[1] < td:
            raise ValueError(
                f"Spatial dimension ({verts.shape[1]}) cannot be smaller than cell "
                f"topological dimension ({td})."
            )

        # Coalesce blocks sharing (cell_type, degree), preserving first-seen order.
        has_any_cell_tags = any(b.cell_tags is not None for b in raw_blocks)
        grouped: dict[tuple[CellType, int], list[CellBlock]] = {}
        for blk in raw_blocks:
            grouped.setdefault((blk.cell_type, blk.degree), []).append(blk)

        coalesced_blocks: list[CellBlock] = []
        offsets: list[int] = [0]
        for (ct, deg), blks in grouped.items():
            if len(blks) == 1:
                b0 = blks[0]
                if has_any_cell_tags and b0.cell_tags is None:
                    b0 = CellBlock(
                        cell_type=ct,
                        degree=deg,
                        cells=b0.cells,
                        cell_tags=np.full((b0.n_cells,), -1, dtype=np.int32),
                    )
                coalesced_blocks.append(b0)
            else:
                merged_cells = np.vstack([b.cells for b in blks]).astype(np.int32)
                merged_tags: np.ndarray | None = None
                if has_any_cell_tags:
                    merged_tags = np.concatenate(
                        [
                            b.cell_tags
                            if b.cell_tags is not None
                            else np.full((b.n_cells,), -1, dtype=np.int32)
                            for b in blks
                        ]
                    ).astype(np.int32)
                coalesced_blocks.append(
                    CellBlock(
                        cell_type=ct,
                        degree=deg,
                        cells=merged_cells,
                        cell_tags=merged_tags,
                    )
                )
            offsets.append(offsets[-1] + coalesced_blocks[-1].n_cells)

        cell_blocks_tuple = tuple(coalesced_blocks)
        offsets_tuple = tuple(offsets)

        concat_tags: np.ndarray | None = None
        if has_any_cell_tags:
            concat_tags = np.concatenate(
                [b.cell_tags for b in cell_blocks_tuple if b.cell_tags is not None]
            ).astype(np.int32)

        reg_names: dict[str, int] = {}
        if region_names is not None:
            reg_names = {str(k): int(v) for k, v in region_names.items()}

        # Facet blocks (supports legacy facet_tags or explicit facet_blocks).
        if facet_tags is not None and facet_blocks is not None:
            raise ValueError("Specify either facet_tags or facet_blocks, not both.")

        raw_fblocks: list[FacetBlock] = []
        if facet_tags is not None:
            f_conn, f_ids = facet_tags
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
            default_deg = (
                cell_blocks_tuple[0].degree
                if len({b.degree for b in cell_blocks_tuple}) == 1
                else 1
            )
            fct, fdeg = _infer_facet_type_and_degree(
                td, int(f_conn_arr.shape[1]), default_degree=default_deg
            )
            raw_fblocks = [
                FacetBlock(cell_type=fct, degree=fdeg, facets=f_conn_arr, tags=f_ids_arr)
            ]
        elif facet_blocks is not None:
            for fb in facet_blocks:
                if not isinstance(fb, FacetBlock):
                    raise TypeError(
                        f"facet_blocks entries must be FacetBlock instances, got {type(fb).__name__}."
                    )
                raw_fblocks.append(fb)

        coalesced_fblocks: list[FacetBlock] = []
        if raw_fblocks:
            has_any_ftags = any(fb.tags is not None for fb in raw_fblocks)
            fgrouped: dict[tuple[CellType | None, int], list[FacetBlock]] = {}
            for fb in raw_fblocks:
                ftd = 0 if fb.cell_type is None else fb.cell_type.topological_dim
                if ftd != td - 1:
                    raise ValueError(
                        f"FacetBlock topological_dim ({ftd}) must equal mesh "
                        f"topological_dim - 1 ({td - 1})."
                    )
                if fb.facets.size > 0 and (
                    fb.facets.min() < 0 or fb.facets.max() >= verts.shape[0]
                ):
                    raise ValueError(
                        "FacetBlock connectivity contains out-of-range vertex indices."
                    )
                fgrouped.setdefault((fb.cell_type, fb.degree), []).append(fb)

            for (fct, fdeg), fblks in fgrouped.items():
                if len(fblks) == 1:
                    fb0 = fblks[0]
                    if has_any_ftags and fb0.tags is None:
                        fb0 = FacetBlock(
                            cell_type=fct,
                            degree=fdeg,
                            facets=fb0.facets,
                            tags=np.full((fb0.n_facets,), -1, dtype=np.int32),
                        )
                    coalesced_fblocks.append(fb0)
                else:
                    m_facets = np.vstack([fb.facets for fb in fblks]).astype(np.int32)
                    m_tags: np.ndarray | None = None
                    if has_any_ftags:
                        m_tags = np.concatenate(
                            [
                                fb.tags
                                if fb.tags is not None
                                else np.full((fb.n_facets,), -1, dtype=np.int32)
                                for fb in fblks
                            ]
                        ).astype(np.int32)
                    coalesced_fblocks.append(
                        FacetBlock(
                            cell_type=fct,
                            degree=fdeg,
                            facets=m_facets,
                            tags=m_tags,
                        )
                    )

        bnd_names: dict[str, int] = {}
        if boundary_names is not None:
            bnd_names = {str(k): int(v) for k, v in boundary_names.items()}

        object.__setattr__(self, "_vertices", verts)
        object.__setattr__(self, "_cell_blocks", cell_blocks_tuple)
        object.__setattr__(self, "_block_offsets", offsets_tuple)
        object.__setattr__(self, "_topological_dim", td)
        object.__setattr__(self, "_cell_tags", concat_tags)
        object.__setattr__(self, "_region_names", reg_names)
        object.__setattr__(self, "_facet_blocks", tuple(coalesced_fblocks))
        object.__setattr__(self, "_boundary_names", bnd_names)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"Mesh is immutable; cannot set attribute {name!r}.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"Mesh is immutable; cannot delete attribute {name!r}.")

    def __repr__(self) -> str:
        blk_desc = ", ".join(
            f"{b.cell_type.value}(p{b.degree})x{b.n_cells}" for b in self._cell_blocks
        )
        return (
            f"Mesh(n_vertices={self.n_vertices}, dim={self.dim}, "
            f"n_cells={self.n_cells}, blocks=[{blk_desc}])"
        )

    @classmethod
    def from_blocks(
        cls,
        vertices: np.ndarray,
        cell_blocks: Sequence[CellBlock],
        *,
        region_names: Mapping[str, int] | None = None,
        facet_blocks: Sequence[FacetBlock] | None = None,
        boundary_names: Mapping[str, int] | None = None,
    ) -> Mesh:
        """Construct a (possibly mixed-element) :class:`Mesh` from :class:`CellBlock`s."""
        return cls(
            vertices=vertices,
            cell_blocks=cell_blocks,
            region_names=region_names,
            facet_blocks=facet_blocks,
            boundary_names=boundary_names,
        )

    # ------------------------------------------------------------------
    # Multi-block properties (valid on all meshes)
    # ------------------------------------------------------------------

    @property
    def vertices(self) -> np.ndarray:
        return self._vertices

    @property
    def cell_blocks(self) -> tuple[CellBlock, ...]:
        return self._cell_blocks

    @property
    def facet_blocks(self) -> tuple[FacetBlock, ...]:
        return self._facet_blocks

    @property
    def block_offsets(self) -> tuple[int, ...]:
        return self._block_offsets

    @property
    def is_mixed(self) -> bool:
        return len(self._cell_blocks) > 1

    @property
    def topological_dim(self) -> int:
        return self._topological_dim

    @property
    def n_vertices(self) -> int:
        return int(self._vertices.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self._block_offsets[-1])

    @property
    def dim(self) -> int:
        return int(self._vertices.shape[1])

    @property
    def cell_tags(self) -> np.ndarray | None:
        return self._cell_tags

    @property
    def region_names(self) -> dict[str, int]:
        return self._region_names

    @property
    def boundary_names(self) -> dict[str, int]:
        return self._boundary_names

    # ------------------------------------------------------------------
    # Single-shape compatibility properties
    # ------------------------------------------------------------------

    @property
    def cells(self) -> np.ndarray:
        if self.is_mixed:
            raise ValueError(
                "Mesh is mixed (multiple element shapes); use mesh.cell_blocks instead of mesh.cells."
            )
        return self._cell_blocks[0].cells

    @property
    def cell_type(self) -> CellType:
        if self.is_mixed:
            raise ValueError(
                "Mesh is mixed (multiple element shapes); use mesh.cell_blocks instead of mesh.cell_type."
            )
        return self._cell_blocks[0].cell_type

    @property
    def n_nodes_per_cell(self) -> int:
        if self.is_mixed:
            raise ValueError(
                "Mesh is mixed (multiple element shapes); use mesh.cell_blocks instead of mesh.n_nodes_per_cell."
            )
        return self._cell_blocks[0].n_nodes_per_cell

    @property
    def degree(self) -> int:
        degrees = {b.degree for b in self._cell_blocks}
        if len(degrees) == 1:
            return next(iter(degrees))
        raise ValueError(
            f"Mesh contains mixed polynomial degrees {sorted(degrees)}; "
            f"inspect mesh.cell_blocks[i].degree instead."
        )

    @property
    def facet_tags(self) -> tuple[np.ndarray, np.ndarray] | None:
        if len(self._facet_blocks) == 0:
            return None
        if len(self._facet_blocks) == 1:
            fb = self._facet_blocks[0]
            if fb.tags is None:
                return None
            return (fb.facets, fb.tags)
        raise ValueError(
            "Mesh has multiple facet block shapes; use mesh.facet_blocks instead of mesh.facet_tags."
        )

    # ------------------------------------------------------------------
    # Geometry & region queries
    # ------------------------------------------------------------------

    def cell_centroids(self) -> np.ndarray:
        """Return corner-vertex centroids of all cells, shape ``(E_total, D)``, ``float64``."""
        if self.n_cells == 0:
            return np.empty((0, self.dim), dtype=np.float64)
        parts = [
            self._vertices[b.cells[:, : b.cell_type.n_vertices]].mean(axis=1)
            for b in self._cell_blocks
            if b.n_cells > 0
        ]
        return np.vstack(parts) if parts else np.empty((0, self.dim), dtype=np.float64)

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
        - an integer sequence/array of global cell indices
        """
        n_cells = self.n_cells
        tags = np.full(
            (n_cells,), -1 if default_tag is None else int(default_tag), dtype=np.int32
        )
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
                        raise ValueError(
                            f"Region {key!r} cell indices out of range [0, {n_cells})."
                        )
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

        new_blocks = [
            CellBlock(
                cell_type=b.cell_type,
                degree=b.degree,
                cells=b.cells.copy(),
                cell_tags=tags[s:e].copy(),
            )
            for b, s, e in zip(
                self._cell_blocks, self._block_offsets[:-1], self._block_offsets[1:]
            )
        ]
        return Mesh.from_blocks(
            vertices=self._vertices.copy(),
            cell_blocks=new_blocks,
            region_names=reg_names,
            facet_blocks=self._facet_blocks or None,
            boundary_names=dict(self._boundary_names),
        )

    def resolve_region_tag(self, region: str | int) -> int:
        """Resolve a region name or integer tag ID to its integer ``cell_tags`` value."""
        if isinstance(region, (int, np.integer)):
            return int(region)
        if region in self._region_names:
            return int(self._region_names[region])
        raise KeyError(
            f"Unknown region {region!r}; available named regions: {tuple(self._region_names.keys())}."
        )

    def cells_in_region(self, region: str | int) -> np.ndarray:
        """Return sorted global ``int32`` cell indices belonging to ``region``."""
        if self._cell_tags is None:
            raise ValueError(
                "Mesh has no cell_tags; call mesh.with_regions(...) or read a tagged mesh."
            )
        tag_id = self.resolve_region_tag(region)
        return np.flatnonzero(self._cell_tags == tag_id).astype(np.int32)

    def block_cells_in_region(self, region: str | int) -> tuple[np.ndarray, ...]:
        """Return per-block local ``int32`` cell indices belonging to ``region``."""
        if self._cell_tags is None:
            raise ValueError(
                "Mesh has no cell_tags; call mesh.with_regions(...) or read a tagged mesh."
            )
        tag_id = self.resolve_region_tag(region)
        return tuple(
            np.flatnonzero(b.cell_tags == tag_id).astype(np.int32)
            if b.cell_tags is not None
            else np.empty((0,), dtype=np.int32)
            for b in self._cell_blocks
        )

    def resolve_boundary_tag(self, boundary: str | int) -> int:
        """Resolve a boundary name or integer tag ID to its integer facet tag value."""
        if isinstance(boundary, (int, np.integer)):
            return int(boundary)
        if boundary in self._boundary_names:
            return int(self._boundary_names[boundary])
        raise KeyError(
            f"Unknown boundary {boundary!r}; available named boundaries: {tuple(self._boundary_names.keys())}."
        )

    def facets_with_tag_blocks(self, boundary: str | int) -> tuple[FacetBlock, ...]:
        """Return tagged :class:`FacetBlock`s matching ``boundary``."""
        if not self._facet_blocks:
            raise ValueError("Mesh has no facet_tags / facet_blocks.")
        tag_id = self.resolve_boundary_tag(boundary)
        out: list[FacetBlock] = []
        for fb in self._facet_blocks:
            if fb.tags is None:
                continue
            mask = fb.tags == tag_id
            if np.any(mask):
                out.append(
                    FacetBlock(
                        cell_type=fb.cell_type,
                        degree=fb.degree,
                        facets=fb.facets[mask].astype(np.int32),
                        tags=fb.tags[mask].astype(np.int32),
                    )
                )
        return tuple(out)

    def facets_with_tag(self, boundary: str | int) -> np.ndarray:
        """Return tagged facet connectivity ``(F_b, N_f)`` matching ``boundary``."""
        matched = self.facets_with_tag_blocks(boundary)
        if len(matched) == 1:
            return matched[0].facets
        if len(matched) == 0:
            shapes = {(fb.cell_type, fb.degree, fb.n_nodes_per_facet) for fb in self._facet_blocks}
            if len(shapes) == 1:
                n_f = self._facet_blocks[0].n_nodes_per_facet
                return np.empty((0, n_f), dtype=np.int32)
            raise ValueError(
                "Mesh has multiple facet block shapes; use mesh.facets_with_tag_blocks() instead."
            )
        raise ValueError(
            "Tagged boundary spans multiple facet shapes; use mesh.facets_with_tag_blocks() instead."
        )

    # ------------------------------------------------------------------
    # Cross-block boundary facet extraction & location
    # ------------------------------------------------------------------

    def boundary_facet_blocks(self) -> tuple[FacetBlock, ...]:
        """Return unique outward-oriented exterior boundary facets grouped into :class:`FacetBlock`s.

        Deduplicates shared internal facets across all :attr:`cell_blocks` jointly
        by sorted corner-vertex tuples, and cancels 3D quad-to-2-triangle stitched
        internal interfaces so interior interfaces are never misclassified as
        exterior boundary.
        """
        # Bucket extracted facets by corner count so cross-block shared facets
        # (e.g. 2D tri+quad edges) cancel cleanly in one vectorized pass.
        buckets: dict[int, list[tuple[CellType | None, int, np.ndarray]]] = {}
        key_order: list[tuple[CellType | None, int]] = []

        for blk in self._cell_blocks:
            ref = get_reference_element(blk.cell_type, blk.degree)
            floc = np.asarray(ref.facet_local_nodes, dtype=np.intp)
            fct = blk.cell_type.facet_cell_type
            fkey = (fct, blk.degree)
            if fkey not in key_order:
                key_order.append(fkey)
            if blk.n_cells == 0:
                continue
            all_f = blk.cells[:, floc].reshape(-1, floc.shape[1]).astype(np.int32)
            n_fc = 1 if fct is None else fct.n_vertices
            buckets.setdefault(n_fc, []).append((fct, blk.degree, all_f))

        # Surviving count==1 facets per corner-count bucket:
        # list of (fct, deg, facet_rows_array)
        surviving_by_nc: dict[int, list[tuple[CellType | None, int, np.ndarray]]] = {}
        for n_fc, entries in buckets.items():
            corner_keys = np.vstack(
                [np.sort(arr[:, :n_fc], axis=1) for _, _, arr in entries]
            )
            _, first_idx, counts = np.unique(
                corner_keys, axis=0, return_index=True, return_counts=True
            )
            b_idx = np.sort(first_idx[counts == 1])
            if b_idx.size == 0:
                continue

            # Partition surviving global indices back into their originating entries.
            offsets = np.cumsum([0] + [arr.shape[0] for _, _, arr in entries])
            surv_entries: list[tuple[CellType | None, int, np.ndarray]] = []
            for e_i, (fct, deg, arr) in enumerate(entries):
                lo, hi = int(offsets[e_i]), int(offsets[e_i + 1])
                sel = b_idx[(b_idx >= lo) & (b_idx < hi)] - lo
                if sel.size > 0:
                    surv_entries.append((fct, deg, arr[sel]))
            if surv_entries:
                surviving_by_nc[n_fc] = surv_entries

        # 3D quad-to-2-triangle internal interface cancellation:
        # Match any surviving QUAD facet (c0, c1, c2, c3) against two surviving
        # TRIANGLE facets {c0, c1, c2} + {c0, c2, c3} or {c0, c1, c3} + {c1, c2, c3}.
        if self._topological_dim == 3 and 3 in surviving_by_nc and 4 in surviving_by_nc:
            tri_entries = surviving_by_nc[3]
            quad_entries = surviving_by_nc[4]

            # Build lookup: sorted 3-corner tuple -> (entry_idx, row_idx)
            tri_map: dict[tuple[int, int, int], tuple[int, int]] = {}
            tri_keep: list[np.ndarray] = [
                np.ones((arr.shape[0],), dtype=bool) for _, _, arr in tri_entries
            ]
            for e_i, (_, _, arr) in enumerate(tri_entries):
                corners = arr[:, :3]
                for r_i in range(corners.shape[0]):
                    c = corners[r_i]
                    a, b, d = int(c[0]), int(c[1]), int(c[2])
                    if a > b:
                        a, b = b, a
                    if b > d:
                        b, d = d, b
                    if a > b:
                        a, b = b, a
                    tri_map[(a, b, d)] = (e_i, r_i)

            quad_keep: list[np.ndarray] = [
                np.ones((arr.shape[0],), dtype=bool) for _, _, arr in quad_entries
            ]
            for qe_i, (_, _, qarr) in enumerate(quad_entries):
                qcorners = qarr[:, :4]
                for qr_i in range(qcorners.shape[0]):
                    c0 = int(qcorners[qr_i, 0])
                    c1 = int(qcorners[qr_i, 1])
                    c2 = int(qcorners[qr_i, 2])
                    c3 = int(qcorners[qr_i, 3])
                    t1_key = tuple(sorted((c0, c1, c2)))
                    t2_key = tuple(sorted((c0, c2, c3)))
                    hit1 = tri_map.get(t1_key)
                    hit2 = tri_map.get(t2_key)
                    if (
                        hit1 is not None
                        and hit2 is not None
                        and tri_keep[hit1[0]][hit1[1]]
                        and tri_keep[hit2[0]][hit2[1]]
                    ):
                        quad_keep[qe_i][qr_i] = False
                        tri_keep[hit1[0]][hit1[1]] = False
                        tri_keep[hit2[0]][hit2[1]] = False
                        continue
                    t3_key = tuple(sorted((c0, c1, c3)))
                    t4_key = tuple(sorted((c1, c2, c3)))
                    hit3 = tri_map.get(t3_key)
                    hit4 = tri_map.get(t4_key)
                    if (
                        hit3 is not None
                        and hit4 is not None
                        and tri_keep[hit3[0]][hit3[1]]
                        and tri_keep[hit4[0]][hit4[1]]
                    ):
                        quad_keep[qe_i][qr_i] = False
                        tri_keep[hit3[0]][hit3[1]] = False
                        tri_keep[hit4[0]][hit4[1]] = False

            surviving_by_nc[3] = [
                (fct, deg, arr[keep])
                for (fct, deg, arr), keep in zip(tri_entries, tri_keep)
                if np.any(keep)
            ]
            surviving_by_nc[4] = [
                (fct, deg, arr[keep])
                for (fct, deg, arr), keep in zip(quad_entries, quad_keep)
                if np.any(keep)
            ]

        # Group surviving facets by (fct, degree) in deterministic first-seen order.
        grouped_out: dict[tuple[CellType | None, int], list[np.ndarray]] = {}
        for entries in surviving_by_nc.values():
            for fct, deg, arr in entries:
                if arr.shape[0] > 0:
                    grouped_out.setdefault((fct, deg), []).append(arr)

        blocks: list[FacetBlock] = []
        for fkey in key_order:
            parts = grouped_out.get(fkey)
            if parts:
                fct, deg = fkey
                merged = np.vstack(parts).astype(np.int32) if len(parts) > 1 else parts[0]
                blocks.append(FacetBlock(cell_type=fct, degree=deg, facets=merged))
        return tuple(blocks)

    def _single_facet_node_count(self) -> int | None:
        """Return unique facet node count if all cell blocks share one facet shape, else None."""
        shapes: set[tuple[CellType | None, int, int]] = set()
        for blk in self._cell_blocks:
            fct = blk.cell_type.facet_cell_type
            ref = get_reference_element(blk.cell_type, blk.degree)
            n_f = len(ref.facet_local_nodes[0])
            shapes.add((fct, blk.degree, n_f))
        if len(shapes) == 1:
            return next(iter(shapes))[2]
        return None

    def boundary_facets(self) -> np.ndarray:
        """Return unique outward-oriented exterior boundary facets of shape ``(F_b, N_facet)``."""
        blocks = self.boundary_facet_blocks()
        if len(blocks) == 1:
            return blocks[0].facets
        if len(blocks) == 0:
            n_f = self._single_facet_node_count()
            if n_f is not None:
                return np.empty((0, n_f), dtype=np.int32)
            raise ValueError(
                "Mesh has multiple boundary facet shapes; use mesh.boundary_facet_blocks() instead."
            )
        raise ValueError(
            "Mesh has multiple exterior boundary facet shapes; use mesh.boundary_facet_blocks() instead."
        )

    def boundary_vertices(self) -> np.ndarray:
        """Return sorted unique exterior boundary node indices (``int32``)."""
        blocks = self.boundary_facet_blocks()
        if not blocks:
            return np.empty((0,), dtype=np.int32)
        all_nodes = np.concatenate([fb.facets.ravel() for fb in blocks])
        if all_nodes.size == 0:
            return np.empty((0,), dtype=np.int32)
        return np.unique(all_nodes).astype(np.int32)

    def locate_vertices(
        self, predicate: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """Return sorted ``int32`` vertex indices where ``predicate(vertices)`` is True."""
        mask = np.asarray(predicate(self._vertices), dtype=bool)
        if mask.ndim == 2 and mask.shape[1] == 1:
            mask = mask[:, 0]
        if mask.shape != (self.n_vertices,):
            raise ValueError(
                f"predicate must return boolean array of shape ({self.n_vertices},), "
                f"got {mask.shape}."
            )
        return np.flatnonzero(mask).astype(np.int32)

    def locate_boundary_facet_blocks(
        self,
        predicate: Callable[[np.ndarray], np.ndarray],
        *,
        on_midpoint: bool = True,
    ) -> tuple[FacetBlock, ...]:
        """Return exterior boundary :class:`FacetBlock`s satisfying ``predicate``.

        Parameters
        ----------
        predicate : callable mapping coordinates ``(M, D) -> (M,)`` bool
        on_midpoint : bool, default True
            If True, evaluate ``predicate`` at each facet's corner midpoint.
            If False, require ``predicate`` to hold at all nodes of the facet.
        """
        out: list[FacetBlock] = []
        for fb in self.boundary_facet_blocks():
            bfacets = fb.facets
            if bfacets.shape[0] == 0:
                continue
            if on_midpoint:
                n_corners = 1 if fb.cell_type is None else fb.cell_type.n_vertices
                midpoints = self._vertices[bfacets[:, :n_corners]].mean(axis=1)
                mask = np.asarray(predicate(midpoints), dtype=bool)
                if mask.ndim == 2 and mask.shape[1] == 1:
                    mask = mask[:, 0]
                if mask.shape != (bfacets.shape[0],):
                    raise ValueError(
                        f"predicate must return shape ({bfacets.shape[0]},), got {mask.shape}."
                    )
            else:
                coords = self._vertices[bfacets].reshape(-1, self.dim)
                node_mask = np.asarray(predicate(coords), dtype=bool)
                if node_mask.ndim == 2 and node_mask.shape[1] == 1:
                    node_mask = node_mask[:, 0]
                mask = node_mask.reshape(bfacets.shape[0], bfacets.shape[1]).all(axis=1)

            if np.any(mask):
                out.append(
                    FacetBlock(
                        cell_type=fb.cell_type,
                        degree=fb.degree,
                        facets=bfacets[mask].astype(np.int32),
                    )
                )
        return tuple(out)

    def locate_boundary_facets(
        self,
        predicate: Callable[[np.ndarray], np.ndarray],
        *,
        on_midpoint: bool = True,
    ) -> np.ndarray:
        """Return exterior boundary facets satisfying ``predicate`` (single facet shape)."""
        matched = self.locate_boundary_facet_blocks(predicate, on_midpoint=on_midpoint)
        if len(matched) == 1:
            return matched[0].facets
        if len(matched) == 0:
            n_f = self._single_facet_node_count()
            if n_f is not None:
                return np.empty((0, n_f), dtype=np.int32)
            raise ValueError(
                "Mesh has multiple boundary facet shapes; use mesh.locate_boundary_facet_blocks() instead."
            )
        raise ValueError(
            "Matched exterior boundary facets span multiple shapes; "
            "use mesh.locate_boundary_facet_blocks() instead."
        )

    # ------------------------------------------------------------------
    # Quadratic elevation & uniform refinement (single-shape & mixed)
    # ------------------------------------------------------------------

    def to_quadratic(self) -> Mesh:
        """Elevate a linear (``degree=1``) single-shape or mixed mesh to quadratic (``degree=2``).

        Deduplicates edge midpoints globally across all :attr:`cell_blocks` so
        shared edges across element shapes share identical midpoint node IDs.
        In 3D mixed ``HEXAHEDRON + TETRAHEDRON`` meshes, any hex quad face
        sharing a diagonal edge with a tetrahedron reuses that tet diagonal
        midpoint vertex ID as the quad face-center node.
        """
        degrees = {b.degree for b in self._cell_blocks}
        if degrees == {2}:
            return self
        if degrees != {1}:
            raise ValueError(
                f"Cannot elevate mesh with block degrees {sorted(degrees)} to quadratic; "
                f"expected all blocks to have degree=1."
            )

        vert_blocks: list[np.ndarray] = [self._vertices]
        offset = self.n_vertices

        # Pass 1: Collect and deduplicate ALL edges globally across all cell blocks.
        edge_arrays: list[np.ndarray] = []
        edge_slices: list[tuple[int, int, int]] = []  # (start, end, n_edges_per_cell)
        cursor = 0
        has_tet = any(b.cell_type == CellType.TETRAHEDRON for b in self._cell_blocks)
        has_hex = any(b.cell_type == CellType.HEXAHEDRON for b in self._cell_blocks)
        tet_edge_slice: tuple[int, int] | None = None

        for blk in self._cell_blocks:
            epairs = _CELL_EDGE_PAIRS.get(blk.cell_type)
            if epairs is None:
                raise ValueError(f"Unsupported cell type: {blk.cell_type}.")
            n_ep = len(epairs)
            if blk.n_cells > 0:
                edges_b = np.stack(
                    [blk.cells[:, list(ep)] for ep in epairs], axis=1
                ).reshape(-1, 2)
            else:
                edges_b = np.empty((0, 2), dtype=np.int32)
            edge_arrays.append(edges_b)
            edge_slices.append((cursor, cursor + edges_b.shape[0], n_ep))
            if blk.cell_type == CellType.TETRAHEDRON:
                tet_edge_slice = (cursor, cursor + edges_b.shape[0])
            cursor += edges_b.shape[0]

        all_edges = (
            np.vstack(edge_arrays).astype(np.int32)
            if edge_arrays
            else np.empty((0, 2), dtype=np.int32)
        )
        edge_coords, all_edge_ids = _unique_midpoints(self._vertices, all_edges, offset)
        if edge_coords.shape[0] > 0:
            vert_blocks.append(edge_coords)
            offset += edge_coords.shape[0]

        # Build tet edge midpoint lookup if both TETRAHEDRON and HEXAHEDRON blocks exist.
        tet_edge_lookup: dict[tuple[int, int], int] = {}
        if has_tet and has_hex and tet_edge_slice is not None:
            ts, te = tet_edge_slice
            tet_edges = np.sort(all_edges[ts:te], axis=1)
            tet_eids = all_edge_ids[ts:te]
            for r_i in range(tet_edges.shape[0]):
                tet_edge_lookup[(int(tet_edges[r_i, 0]), int(tet_edges[r_i, 1]))] = int(
                    tet_eids[r_i]
                )

        # Pass 2: Build quadratic connectivity per block (faces & cell centers).
        new_blocks: list[CellBlock] = []
        for blk, (es, ee, n_ep) in zip(self._cell_blocks, edge_slices):
            E_b = blk.n_cells
            c = blk.cells
            eids = all_edge_ids[es:ee].reshape(E_b, n_ep)

            if blk.cell_type in (
                CellType.INTERVAL,
                CellType.TRIANGLE,
                CellType.TETRAHEDRON,
            ):
                new_cells = np.hstack([c, eids]).astype(np.int32)

            elif blk.cell_type == CellType.QUAD:
                center_coords = (
                    self._vertices[c].mean(axis=1)
                    if E_b > 0
                    else np.empty((0, self.dim), dtype=np.float64)
                )
                center_ids = np.arange(offset, offset + E_b, dtype=np.int32)
                if E_b > 0:
                    vert_blocks.append(center_coords)
                    offset += E_b
                new_cells = np.hstack([c, eids, center_ids[:, None]]).astype(np.int32)

            elif blk.cell_type == CellType.HEXAHEDRON:
                if E_b > 0:
                    faces = np.stack(
                        [c[:, list(fq)] for fq in _HEX_FACE_QUADS], axis=1
                    ).reshape(-1, 4)
                    if tet_edge_lookup:
                        sorted_faces = np.sort(faces, axis=1)
                        uniq_keys, first_idx, inv = np.unique(
                            sorted_faces, axis=0, return_index=True, return_inverse=True
                        )
                        n_uf = uniq_keys.shape[0]
                        uniq_face_ids = np.empty((n_uf,), dtype=np.int32)
                        new_face_coords: list[np.ndarray] = []
                        for uf_i in range(n_uf):
                            ordered = faces[first_idx[uf_i]]
                            c0, c1, c2, c3 = (
                                int(ordered[0]),
                                int(ordered[1]),
                                int(ordered[2]),
                                int(ordered[3]),
                            )
                            d1 = (c0, c2) if c0 < c2 else (c2, c0)
                            d2 = (c1, c3) if c1 < c3 else (c3, c1)
                            if d1 in tet_edge_lookup:
                                uniq_face_ids[uf_i] = tet_edge_lookup[d1]
                            elif d2 in tet_edge_lookup:
                                uniq_face_ids[uf_i] = tet_edge_lookup[d2]
                            else:
                                uniq_face_ids[uf_i] = offset
                                offset += 1
                                new_face_coords.append(
                                    self._vertices[ordered].mean(axis=0)
                                )
                        if new_face_coords:
                            vert_blocks.append(
                                np.asarray(new_face_coords, dtype=np.float64)
                            )
                        face_ids = uniq_face_ids[inv]
                    else:
                        face_coords, face_ids = _unique_midpoints(
                            self._vertices, faces, offset
                        )
                        vert_blocks.append(face_coords)
                        offset += face_coords.shape[0]

                    center_coords = self._vertices[c].mean(axis=1)
                    center_ids = np.arange(offset, offset + E_b, dtype=np.int32)
                    vert_blocks.append(center_coords)
                    offset += E_b
                    new_cells = np.hstack(
                        [c, eids, face_ids.reshape(E_b, 6), center_ids[:, None]]
                    ).astype(np.int32)
                else:
                    new_cells = np.empty((0, 27), dtype=np.int32)
            else:
                raise ValueError(f"Unsupported cell type: {blk.cell_type}.")

            new_blocks.append(
                CellBlock(
                    cell_type=blk.cell_type,
                    degree=2,
                    cells=new_cells,
                    cell_tags=None if blk.cell_tags is None else blk.cell_tags.copy(),
                )
            )

        # Pass 3: Elevate tagged facet_blocks using the newly created degree-2 cells.
        new_fblocks: list[FacetBlock] = []
        if self._facet_blocks:
            facet_lookup: dict[tuple[CellType | None, tuple[int, ...]], np.ndarray] = {}
            for nb in new_blocks:
                ref2 = get_reference_element(nb.cell_type, 2)
                floc2 = np.asarray(ref2.facet_local_nodes, dtype=np.intp)
                fct = nb.cell_type.facet_cell_type
                n_fc = 1 if fct is None else fct.n_vertices
                all_f2 = nb.cells[:, floc2].reshape(-1, floc2.shape[1])
                for row in all_f2:
                    key = (fct, tuple(sorted(int(v) for v in row[:n_fc])))
                    facet_lookup[key] = row

            for fb in self._facet_blocks:
                n_fc = 1 if fb.cell_type is None else fb.cell_type.n_vertices
                n_f2 = (
                    1
                    if fb.cell_type is None
                    else get_reference_element(fb.cell_type, 2).n_nodes
                )
                elev_rows: list[np.ndarray] = []
                elev_tags: list[int] = []
                if fb.tags is not None:
                    for row, tid in zip(fb.facets, fb.tags):
                        key = (fb.cell_type, tuple(sorted(int(v) for v in row[:n_fc])))
                        if key in facet_lookup:
                            elev_rows.append(facet_lookup[key])
                            elev_tags.append(int(tid))
                    new_fblocks.append(
                        FacetBlock(
                            cell_type=fb.cell_type,
                            degree=2,
                            facets=np.asarray(elev_rows, dtype=np.int32)
                            if elev_rows
                            else np.empty((0, n_f2), dtype=np.int32),
                            tags=np.asarray(elev_tags, dtype=np.int32)
                            if elev_rows
                            else np.empty((0,), dtype=np.int32),
                        )
                    )
                else:
                    for row in fb.facets:
                        key = (fb.cell_type, tuple(sorted(int(v) for v in row[:n_fc])))
                        if key in facet_lookup:
                            elev_rows.append(facet_lookup[key])
                    new_fblocks.append(
                        FacetBlock(
                            cell_type=fb.cell_type,
                            degree=2,
                            facets=np.asarray(elev_rows, dtype=np.int32)
                            if elev_rows
                            else np.empty((0, n_f2), dtype=np.int32),
                            tags=None,
                        )
                    )

        return Mesh.from_blocks(
            vertices=np.vstack(vert_blocks),
            cell_blocks=new_blocks,
            region_names=dict(self._region_names),
            facet_blocks=new_fblocks or None,
            boundary_names=dict(self._boundary_names),
        )

    def refine(self, times: int = 1) -> Mesh:
        """Uniformly refine the mesh ``times`` levels, preserving orientation and tags."""
        if times < 0:
            raise ValueError(f"times must be non-negative, got {times}.")
        if times == 0:
            return self
        for blk in self._cell_blocks:
            if blk.cell_type == CellType.TETRAHEDRON:
                raise NotImplementedError(
                    "Use box_tet(nx, ny, nz) for refined 3D tetrahedral meshes."
                )
            if blk.cell_type not in _REFINE_SUBCELLS:
                raise NotImplementedError(
                    f"Uniform refinement is not implemented for {blk.cell_type.value}."
                )

        degrees = {b.degree for b in self._cell_blocks}
        if degrees == {2}:
            # Extract compact linear corner sub-mesh across all blocks jointly, refine, and re-elevate.
            corner_arrays = [
                b.cells[:, : b.cell_type.n_vertices] for b in self._cell_blocks
            ]
            all_corners = np.concatenate([ca.ravel() for ca in corner_arrays])
            used = np.unique(all_corners)
            lin_blocks = [
                CellBlock(
                    cell_type=b.cell_type,
                    degree=1,
                    cells=np.searchsorted(used, ca).astype(np.int32),
                    cell_tags=b.cell_tags,
                )
                for b, ca in zip(self._cell_blocks, corner_arrays)
            ]
            lin_fblocks: list[FacetBlock] = []
            for fb in self._facet_blocks:
                n_fc = 1 if fb.cell_type is None else fb.cell_type.n_vertices
                f_corners = fb.facets[:, :n_fc]
                remapped = np.searchsorted(used, f_corners).astype(np.int32)
                lin_fblocks.append(
                    FacetBlock(
                        cell_type=fb.cell_type,
                        degree=1,
                        facets=remapped,
                        tags=None if fb.tags is None else fb.tags.copy(),
                    )
                )
            linear_mesh = Mesh.from_blocks(
                vertices=self._vertices[used],
                cell_blocks=lin_blocks,
                region_names=dict(self._region_names),
                facet_blocks=lin_fblocks or None,
                boundary_names=dict(self._boundary_names),
            )
            return linear_mesh.refine(times).to_quadratic()

        if degrees != {1}:
            raise ValueError(
                f"Cannot refine mesh with mixed polynomial degrees {sorted(degrees)}."
            )

        mesh = self
        for _ in range(times):
            q2 = mesh.to_quadratic()
            new_blocks: list[CellBlock] = []
            for b2 in q2.cell_blocks:
                subcell_table = _REFINE_SUBCELLS[b2.cell_type]
                n_sub = subcell_table.shape[0]
                new_cells = (
                    b2.cells[:, subcell_table]
                    .reshape(-1, b2.cell_type.n_vertices)
                    .astype(np.int32)
                )
                new_tags = (
                    None
                    if b2.cell_tags is None
                    else np.repeat(b2.cell_tags, n_sub).astype(np.int32)
                )
                new_blocks.append(
                    CellBlock(
                        cell_type=b2.cell_type,
                        degree=1,
                        cells=new_cells,
                        cell_tags=new_tags,
                    )
                )

            new_fblocks: list[FacetBlock] = []
            for fb2 in q2.facet_blocks:
                if fb2.cell_type is None:
                    new_fblocks.append(
                        FacetBlock(
                            cell_type=None,
                            degree=1,
                            facets=fb2.facets.copy(),
                            tags=None if fb2.tags is None else fb2.tags.copy(),
                        )
                    )
                else:
                    fsub = _REFINE_SUBCELLS[fb2.cell_type]
                    new_fconn = (
                        fb2.facets[:, fsub]
                        .reshape(-1, fb2.cell_type.n_vertices)
                        .astype(np.int32)
                    )
                    new_ftags = (
                        None
                        if fb2.tags is None
                        else np.repeat(fb2.tags, fsub.shape[0]).astype(np.int32)
                    )
                    new_fblocks.append(
                        FacetBlock(
                            cell_type=fb2.cell_type,
                            degree=1,
                            facets=new_fconn,
                            tags=new_ftags,
                        )
                    )

            mesh = Mesh.from_blocks(
                vertices=q2.vertices,
                cell_blocks=new_blocks,
                region_names=dict(mesh.region_names),
                facet_blocks=new_fblocks or None,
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


def _validate_bounds(
    bounds: Sequence[tuple[float, float]], dim: int
) -> list[tuple[float, float]]:
    if len(bounds) != dim:
        raise ValueError(f"Expected {dim} coordinate bounds, got {len(bounds)}.")
    out: list[tuple[float, float]] = []
    for lo, hi in bounds:
        lo_f, hi_f = float(lo), float(hi)
        if not (hi_f > lo_f):
            raise ValueError(
                f"Invalid bound ({lo_f}, {hi_f}): upper must exceed lower."
            )
        out.append((lo_f, hi_f))
    return out


def _resolve_x_split(
    nx: int,
    x0: float,
    x1: float,
    split_x: int | float | None,
) -> tuple[int, np.ndarray]:
    """Compute column split index ``ix_split`` in ``[1, nx - 1]`` and x-grid coordinates."""
    if nx < 2:
        raise ValueError(f"Mixed x-split mesh requires nx >= 2, got {nx}.")
    if split_x is None:
        ix_split = nx // 2
        return ix_split, np.linspace(x0, x1, nx + 1, dtype=np.float64)
    if isinstance(split_x, (int, np.integer)) and not isinstance(split_x, bool):
        ix_split = int(split_x)
        if ix_split < 1 or ix_split >= nx:
            raise ValueError(
                f"Integer split_x must lie in [1, {nx - 1}], got {ix_split}."
            )
        return ix_split, np.linspace(x0, x1, nx + 1, dtype=np.float64)
    sx = float(split_x)
    if not (x0 < sx < x1):
        raise ValueError(
            f"Float split_x ({sx}) must lie strictly inside ({x0}, {x1})."
        )
    frac = (sx - x0) / (x1 - x0)
    ix_split = max(1, min(nx - 1, int(round(nx * frac))))
    xs_left = np.linspace(x0, sx, ix_split + 1, dtype=np.float64)[:-1]
    xs_right = np.linspace(sx, x1, nx - ix_split + 1, dtype=np.float64)
    return ix_split, np.concatenate([xs_left, xs_right])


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


def rectangle_mixed_tri_quad(
    nx: int,
    ny: int,
    bounds: Sequence[tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0)),
    degree: int = 1,
    split_x: int | float | None = None,
) -> Mesh:
    """Create a conforming 2D mixed mesh with ``QUAD`` on the left and ``TRIANGLE`` on the right.

    Parameters
    ----------
    nx, ny : int
        Number of grid subdivisions in x (``nx >= 2``) and y (``ny >= 1``).
    bounds : ((x0, x1), (y0, y1))
        Rectangular domain bounds.
    degree : int, default 1
        Polynomial degree (1 or 2).
    split_x : int or float, optional
        Column index in ``[1, nx - 1]`` or physical x-coordinate in ``(x0, x1)``
        where the quad/triangle interface is placed (defaults to ``nx // 2``).
    """
    _validate_positive_ints(nx, ny)
    (x0, x1), (y0, y1) = _validate_bounds(bounds, 2)
    if degree not in (1, 2):
        raise ValueError(f"Supported degrees are 1 and 2, got {degree}.")

    ix_split, xs = _resolve_x_split(nx, x0, x1, split_x)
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

    is_quad = ii.ravel() < ix_split
    is_tri = ~is_quad

    quad_cells = np.column_stack(
        [n00[is_quad], n10[is_quad], n11[is_quad], n01[is_quad]]
    ).astype(np.int32)

    t1 = np.column_stack([n00[is_tri], n10[is_tri], n11[is_tri]])
    t2 = np.column_stack([n00[is_tri], n11[is_tri], n01[is_tri]])
    tri_cells = np.empty((2 * t1.shape[0], 3), dtype=np.int32)
    tri_cells[0::2] = t1
    tri_cells[1::2] = t2

    mesh = Mesh.from_blocks(
        vertices=verts,
        cell_blocks=[
            CellBlock(cell_type=CellType.QUAD, degree=1, cells=quad_cells),
            CellBlock(cell_type=CellType.TRIANGLE, degree=1, cells=tri_cells),
        ],
    )
    return mesh.to_quadratic() if degree == 2 else mesh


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


def box_mixed_tet_hex(
    nx: int,
    ny: int,
    nz: int,
    bounds: Sequence[tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
    degree: int = 1,
    split_x: int | float | None = None,
) -> Mesh:
    """Create a 3D mixed mesh with ``HEXAHEDRON`` on the left x-slab and 6-tet ``TETRAHEDRON`` on the right.

    Shares all corner vertices (and edge midpoints plus quad face-center / tet
    diagonal-midpoint nodes for ``degree=2``) along the internal x-interface.
    """
    _validate_positive_ints(nx, ny, nz)
    (x0, x1), (y0, y1), (z0, z1) = _validate_bounds(bounds, 3)
    if degree not in (1, 2):
        raise ValueError(f"Supported degrees are 1 and 2, got {degree}.")

    ix_split, xs = _resolve_x_split(nx, x0, x1, split_x)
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

    is_hex = ii.ravel() < ix_split
    is_tet = ~is_hex

    hex_cells = np.column_stack(
        [
            n000[is_hex],
            n100[is_hex],
            n110[is_hex],
            n010[is_hex],
            n001[is_hex],
            n101[is_hex],
            n111[is_hex],
            n011[is_hex],
        ]
    ).astype(np.int32)

    t000, t100, t110, t010 = n000[is_tet], n100[is_tet], n110[is_tet], n010[is_tet]
    t001, t101, t111, t011 = n001[is_tet], n101[is_tet], n111[is_tet], n011[is_tet]
    tet_cells = np.stack(
        [
            np.column_stack([t000, t100, t110, t111]),
            np.column_stack([t000, t010, t011, t111]),
            np.column_stack([t000, t001, t101, t111]),
            np.column_stack([t000, t100, t111, t101]),
            np.column_stack([t000, t010, t111, t110]),
            np.column_stack([t000, t001, t111, t011]),
        ],
        axis=1,
    ).reshape(-1, 4).astype(np.int32)

    mesh = Mesh.from_blocks(
        vertices=verts,
        cell_blocks=[
            CellBlock(cell_type=CellType.HEXAHEDRON, degree=1, cells=hex_cells),
            CellBlock(cell_type=CellType.TETRAHEDRON, degree=1, cells=tet_cells),
        ],
    )
    return mesh.to_quadratic() if degree == 2 else mesh
