"""Forest-of-trees h-, p-, and hp-adaptive mesh hierarchy with 2:1 balance and coarsening.

Supports 1D (``INTERVAL``), 2D (``TRIANGLE``, ``QUAD``, mixed ``TRI+QUAD``), and
3D (``TETRAHEDRON``, ``HEXAHEDRON``, mixed ``TET+HEX``) meshes while preserving
monotonically stable leaf UIDs, physical region ``cell_tags``, and boundary
``facet_blocks`` across arbitrary refine, coarsen, and $p$-adaptation cycles.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..mesh.mesh import (
    _CELL_EDGE_PAIRS,
    _HEX_FACE_QUADS,
    _REFINE_SUBCELLS,
    _TET_SUBCELL_TABLES,
    CellBlock,
    FacetBlock,
    Mesh,
    _canonical_quad_corners,
)
from ..reference.elements import CellType, get_reference_element

CoarsenMode = Literal["all_siblings", "majority", "any_sibling"]


def _build_child_facet_maps() -> dict[
    tuple[CellType, int], tuple[tuple[tuple[int, int], ...], ...]
]:
    """Precompute ``(cell_type, diag_choice) -> per_parent_facet((child_slot, child_lf), ...)``."""
    out: dict[tuple[CellType, int], tuple[tuple[tuple[int, int], ...], ...]] = {}
    for ct in (
        CellType.INTERVAL,
        CellType.TRIANGLE,
        CellType.QUAD,
        CellType.TETRAHEDRON,
        CellType.HEXAHEDRON,
    ):
        ref1 = get_reference_element(ct, 1)
        ref2 = get_reference_element(ct, 2)
        fct = ct.facet_cell_type
        n_fc = 1 if fct is None else fct.n_vertices

        if ct == CellType.TETRAHEDRON:
            diag_choices = (0, 1, 2)
        else:
            diag_choices = (0,)

        for dc in diag_choices:
            sub_table = (
                _TET_SUBCELL_TABLES[dc]
                if ct == CellType.TETRAHEDRON
                else _REFINE_SUBCELLS[ct]
            )
            n_children = int(sub_table.shape[0])
            per_parent_lf: list[tuple[tuple[int, int], ...]] = []
            for p_lf, p_nodes2 in enumerate(ref2.facet_local_nodes):
                p_node_set = {int(v) for v in p_nodes2}
                matches: list[tuple[int, int]] = []
                for c_slot in range(n_children):
                    c_verts = sub_table[c_slot]
                    for c_lf, c_floc in enumerate(ref1.facet_local_nodes):
                        c_fcorners = [int(c_verts[i]) for i in c_floc[:n_fc]]
                        if all(v in p_node_set for v in c_fcorners):
                            matches.append((c_slot, c_lf))
                per_parent_lf.append(tuple(matches))
            out[(ct, dc)] = tuple(per_parent_lf)
    return out


_CHILD_FACET_MAP = _build_child_facet_maps()


@dataclass
class AdaptiveCellNode:
    """Persistent forest-of-trees cell node across AMR refinement and coarsening."""

    uid: int
    macro_cell_id: int
    cell_type: CellType
    level: int
    parent_uid: int | None
    child_uids: tuple[int, ...]
    corner_vertices: tuple[int, ...]
    degree: int
    cell_tag: int | None = None
    octahedron_diag: int | None = None

    @property
    def is_leaf(self) -> bool:
        return len(self.child_uids) == 0


@dataclass(frozen=True)
class _MacroFacetEntry:
    """Macro boundary facet descriptor anchored to a level-0 cell facet."""

    macro_uid: int
    macro_lf: int
    facet_cell_type: CellType | None
    tag: int | None
    orig_pool_corners: tuple[int, ...]


@dataclass(frozen=True)
class AdaptationResult:
    """Complete mapping and active :class:`Mesh` produced by :meth:`AdaptiveMesh.adapt`."""

    mesh: Mesh
    leaf_uids: np.ndarray
    leaf_levels: np.ndarray
    leaf_degrees: np.ndarray
    unchanged_map: tuple[tuple[int, int], ...]
    kept_old_cell_idx: np.ndarray
    kept_new_cell_idx: np.ndarray
    refined_parent_to_children: dict[int, tuple[int, ...]]
    coarsened_children_to_parent: dict[int, tuple[int, ...]]
    p_changed_map: dict[int, int]

    @property
    def n_unchanged(self) -> int:
        return int(self.kept_old_cell_idx.shape[0])

    @property
    def has_topology_or_degree_change(self) -> bool:
        return bool(
            self.refined_parent_to_children
            or self.coarsened_children_to_parent
            or self.p_changed_map
        )


AdaptationDelta = AdaptationResult


def _choose_tet_diagonal(coords_10: np.ndarray) -> int:
    """Select shortest interior octahedron diagonal with tie-break ``(5,7) < (4,9) < (6,8)``."""
    d_57 = float(np.sum((coords_10[5] - coords_10[7]) ** 2))
    d_49 = float(np.sum((coords_10[4] - coords_10[9]) ** 2))
    d_68 = float(np.sum((coords_10[6] - coords_10[8]) ** 2))
    d_min = min(d_57, d_49, d_68)
    tol_d = 1e-12 * max(d_min, 1e-30)
    if d_57 <= d_min + tol_d:
        return 0
    if d_49 <= d_min + tol_d:
        return 1
    return 2


def _face_key(cell_type: CellType, corners: tuple[int, ...], lf: int) -> tuple[int | str, ...]:
    ref1 = get_reference_element(cell_type, 1)
    floc = ref1.facet_local_nodes[lf]
    if len(floc) == 3:
        a, b, c = sorted((corners[floc[0]], corners[floc[1]], corners[floc[2]]))
        return ("tri", a, b, c)
    if len(floc) == 4:
        a, b, c, d = sorted(
            (corners[floc[0]], corners[floc[1]], corners[floc[2]], corners[floc[3]])
        )
        return ("quad", a, b, c, d)
    return ("pt", corners[floc[0]])


class AdaptiveMesh:
    """Forest-of-trees adaptive mesh manager supporting 1D, 2D, and 3D $hp$-AMR.

    Wraps any macro :class:`Mesh` (single-shape or mixed ``TRI+QUAD`` / ``TET+HEX``),
    assigning monotonically stable ``uid`` integers to tree nodes and enforcing optional
    2:1 refinement balance across shared facets and 3D edges.
    """

    def __init__(self, macro_mesh: Mesh) -> None:
        if not isinstance(macro_mesh, Mesh):
            raise TypeError(
                f"AdaptiveMesh requires a Mesh instance, got {type(macro_mesh).__name__}."
            )
        if macro_mesh.n_cells == 0:
            raise ValueError("AdaptiveMesh requires a non-empty macro_mesh.")

        self._macro_mesh = macro_mesh
        self._dim = macro_mesh.dim
        self._td = macro_mesh.topological_dim
        self._has_cell_tags = macro_mesh.cell_tags is not None
        self._region_names = dict(macro_mesh.region_names)
        self._boundary_names = dict(macro_mesh.boundary_names)

        # Extract compact corner vertex pool in exact macro order.
        if all(b.degree == 1 for b in macro_mesh.cell_blocks) and all(
            fb.degree == 1 for fb in macro_mesh.facet_blocks
        ):
            macro_corner_verts = macro_mesh.vertices.copy()
            orig_to_pool: np.ndarray | None = None
        else:
            corner_parts = [
                b.cells[:, : b.cell_type.n_vertices].ravel()
                for b in macro_mesh.cell_blocks
                if b.n_cells > 0
            ]
            for fb in macro_mesh.facet_blocks:
                n_fc = 1 if fb.cell_type is None else fb.cell_type.n_vertices
                if fb.facets.size > 0:
                    corner_parts.append(fb.facets[:, :n_fc].ravel())
            used = np.unique(np.concatenate(corner_parts)).astype(np.int32)
            macro_corner_verts = macro_mesh.vertices[used].copy()
            orig_to_pool = np.full((macro_mesh.n_vertices,), -1, dtype=np.int32)
            orig_to_pool[used] = np.arange(used.shape[0], dtype=np.int32)

        self._n_macro_vertices = int(macro_corner_verts.shape[0])
        self._pool_coords: dict[int, np.ndarray] = {
            i: macro_corner_verts[i].copy() for i in range(self._n_macro_vertices)
        }
        self._next_vertex_id: int = self._n_macro_vertices

        # Midpoint / center canonical registries on persistent corner vertex IDs.
        self._edge_midpoint_pool: dict[tuple[int, int], int] = {}
        self._edge_parent_of_mid: dict[int, tuple[int, int]] = {}
        self._quad_center_pool: dict[tuple[int, int, int, int], int] = {}
        self._diag_to_quad_center: dict[tuple[int, int], int] = {}
        self._hex_center_pool: dict[tuple[int, ...], int] = {}
        self._face_parent: dict[tuple[int | str, ...], tuple[int | str, ...]] = {}

        # Build level-0 macro cell tree nodes in macro_mesh global cell order.
        self._nodes: dict[int, AdaptiveCellNode] = {}
        self._cell_type_order: list[CellType] = []
        macro_uids: list[int] = []
        macro_degrees: list[int] = []

        uid_cursor = 0
        for blk in macro_mesh.cell_blocks:
            ct = blk.cell_type
            if ct not in self._cell_type_order:
                self._cell_type_order.append(ct)
            n_cv = ct.n_vertices
            c_corners = blk.cells[:, :n_cv]
            if orig_to_pool is not None:
                c_corners = orig_to_pool[c_corners]
            for e_loc in range(blk.n_cells):
                corners_tup = tuple(int(v) for v in c_corners[e_loc])
                tag_val = (
                    int(blk.cell_tags[e_loc]) if blk.cell_tags is not None else None
                )
                node = AdaptiveCellNode(
                    uid=uid_cursor,
                    macro_cell_id=uid_cursor,
                    cell_type=ct,
                    level=0,
                    parent_uid=None,
                    child_uids=(),
                    corner_vertices=corners_tup,
                    degree=int(blk.degree),
                    cell_tag=tag_val,
                    octahedron_diag=None,
                )
                self._nodes[uid_cursor] = node
                macro_uids.append(uid_cursor)
                macro_degrees.append(int(blk.degree))
                uid_cursor += 1

        self._n_macro_cells = uid_cursor
        self._next_uid: int = uid_cursor

        # Anchor macro boundary facet_blocks to level-0 (macro_uid, macro_lf).
        self._has_macro_facet_blocks = len(macro_mesh.facet_blocks) > 0
        self._has_macro_facet_tags = any(
            fb.tags is not None for fb in macro_mesh.facet_blocks
        )
        self._macro_facets: list[_MacroFacetEntry] = []
        if self._has_macro_facet_blocks:
            facet_owner: dict[
                tuple[CellType | None, tuple[int, ...]], tuple[int, int]
            ] = {}
            for m_uid in range(self._n_macro_cells):
                m_node = self._nodes[m_uid]
                ref1 = get_reference_element(m_node.cell_type, 1)
                fct = m_node.cell_type.facet_cell_type
                n_fc = 1 if fct is None else fct.n_vertices
                for lf, floc in enumerate(ref1.facet_local_nodes):
                    fc_sorted = tuple(
                        sorted(m_node.corner_vertices[floc[i]] for i in range(n_fc))
                    )
                    facet_owner.setdefault((fct, fc_sorted), (m_uid, lf))

            for fb in macro_mesh.facet_blocks:
                n_fc = 1 if fb.cell_type is None else fb.cell_type.n_vertices
                f_corners = fb.facets[:, :n_fc]
                if orig_to_pool is not None and f_corners.size > 0:
                    f_corners = orig_to_pool[f_corners]
                for r_idx in range(fb.n_facets):
                    orig_c = tuple(int(v) for v in f_corners[r_idx])
                    key = (fb.cell_type, tuple(sorted(orig_c)))
                    owner = facet_owner.get(key)
                    if owner is None:
                        raise ValueError(
                            f"Macro FacetBlock facet {orig_c} does not match any macro cell facet."
                        )
                    tid = None if fb.tags is None else int(fb.tags[r_idx])
                    self._macro_facets.append(
                        _MacroFacetEntry(
                            macro_uid=owner[0],
                            macro_lf=owner[1],
                            facet_cell_type=fb.cell_type,
                            tag=tid,
                            orig_pool_corners=orig_c,
                        )
                    )

        self._mesh: Mesh = macro_mesh
        self._leaf_uids: np.ndarray = np.asarray(macro_uids, dtype=np.int32)
        self._leaf_levels: np.ndarray = np.zeros((self._n_macro_cells,), dtype=np.int32)
        self._leaf_degrees: np.ndarray = np.asarray(macro_degrees, dtype=np.int32)

    # ------------------------------------------------------------------
    # Public Properties & Hierarchy Queries
    # ------------------------------------------------------------------

    @property
    def macro_mesh(self) -> Mesh:
        return self._macro_mesh

    @property
    def mesh(self) -> Mesh:
        return self._mesh

    @property
    def leaf_uids(self) -> np.ndarray:
        return self._leaf_uids

    @property
    def leaf_levels(self) -> np.ndarray:
        return self._leaf_levels

    @property
    def leaf_degrees(self) -> np.ndarray:
        return self._leaf_degrees

    @property
    def n_active_cells(self) -> int:
        return int(self._leaf_uids.shape[0])

    @property
    def nodes(self) -> Mapping[int, AdaptiveCellNode]:
        return self._nodes

    def sibling_groups(self) -> list[tuple[int, tuple[int, ...]]]:
        """Return ``(parent_uid, active_leaf_indices)`` for all collapsible sibling families."""
        uid_to_idx = {
            int(uid): idx for idx, uid in enumerate(self._leaf_uids.tolist())
        }
        seen_parents: set[int] = set()
        groups: list[tuple[int, tuple[int, ...]]] = []
        for uid in self._leaf_uids.tolist():
            node = self._nodes[int(uid)]
            p_uid = node.parent_uid
            if p_uid is None or p_uid in seen_parents:
                continue
            seen_parents.add(p_uid)
            p_node = self._nodes[p_uid]
            if p_node.child_uids and all(
                c_uid in uid_to_idx for c_uid in p_node.child_uids
            ):
                groups.append(
                    (p_uid, tuple(uid_to_idx[c_uid] for c_uid in p_node.child_uids))
                )
        return groups

    # ------------------------------------------------------------------
    # Persistent Vertex Pool & Subdivision Helpers
    # ------------------------------------------------------------------

    def _alloc_vertex(self, coord: np.ndarray) -> int:
        vid = self._next_vertex_id
        self._next_vertex_id += 1
        self._pool_coords[vid] = np.asarray(coord, dtype=np.float64).copy()
        return vid

    def _get_edge_midpoint(self, v0: int, v1: int) -> int:
        u0, u1 = (v0, v1) if v0 < v1 else (v1, v0)
        ekey = (u0, u1)
        mid = self._edge_midpoint_pool.get(ekey)
        if mid is not None:
            return mid
        # Check if this edge is a diagonal of an already-split 3D quad face.
        q_mid = self._diag_to_quad_center.get(ekey)
        if q_mid is not None:
            self._edge_midpoint_pool[ekey] = q_mid
            self._edge_parent_of_mid[q_mid] = ekey
            return q_mid
        coord = 0.5 * (self._pool_coords[u0] + self._pool_coords[u1])
        mid = self._alloc_vertex(coord)
        self._edge_midpoint_pool[ekey] = mid
        self._edge_parent_of_mid[mid] = ekey
        return mid

    def _get_quad_center(self, c0: int, c1: int, c2: int, c3: int) -> int:
        qkey = _canonical_quad_corners(c0, c1, c2, c3)
        cid = self._quad_center_pool.get(qkey)
        if cid is not None:
            return cid
        x0 = self._pool_coords[c0]
        x1 = self._pool_coords[c1]
        x2 = self._pool_coords[c2]
        x3 = self._pool_coords[c3]
        center = 0.25 * (x0 + x1 + x2 + x3)
        h_scale = max(
            float(np.linalg.norm(x2 - x0)),
            float(np.linalg.norm(x3 - x1)),
            1e-30,
        )
        d1 = (c0, c2) if c0 < c2 else (c2, c0)
        d2 = (c1, c3) if c1 < c3 else (c3, c1)
        for dkey in (d1, d2):
            emid = self._edge_midpoint_pool.get(dkey)
            if emid is not None:
                if float(np.linalg.norm(self._pool_coords[emid] - center)) <= 1e-11 * h_scale:
                    self._quad_center_pool[qkey] = emid
                    return emid

        cid = self._alloc_vertex(center)
        self._quad_center_pool[qkey] = cid
        if float(np.linalg.norm(0.5 * (x0 + x2) - center)) <= 1e-11 * h_scale:
            self._diag_to_quad_center[d1] = cid
        if float(np.linalg.norm(0.5 * (x1 + x3) - center)) <= 1e-11 * h_scale:
            self._diag_to_quad_center[d2] = cid
        return cid

    def _get_hex_center(self, corners: tuple[int, ...]) -> int:
        hkey = tuple(sorted(corners))
        cid = self._hex_center_pool.get(hkey)
        if cid is not None:
            return cid
        pts = np.stack([self._pool_coords[v] for v in corners], axis=0)
        cid = self._alloc_vertex(pts.mean(axis=0))
        self._hex_center_pool[hkey] = cid
        return cid

    def _refine_single_node(self, node: AdaptiveCellNode, child_degree: int) -> None:
        """Subdivide leaf ``node`` in-place into $2^d$ child nodes."""
        if not node.is_leaf:
            return
        ct = node.cell_type
        c = node.corner_vertices
        epairs = _CELL_EDGE_PAIRS[ct]
        edge_mids = [self._get_edge_midpoint(c[a], c[b]) for a, b in epairs]

        diag_choice = 0
        if ct in (CellType.INTERVAL, CellType.TRIANGLE):
            q2_nodes = list(c) + edge_mids
            sub_table = _REFINE_SUBCELLS[ct]
        elif ct == CellType.QUAD:
            qc = self._get_quad_center(c[0], c[1], c[2], c[3])
            q2_nodes = list(c) + edge_mids + [qc]
            sub_table = _REFINE_SUBCELLS[ct]
        elif ct == CellType.TETRAHEDRON:
            q2_nodes = list(c) + edge_mids
            coords_10 = np.stack([self._pool_coords[v] for v in q2_nodes], axis=0)
            diag_choice = _choose_tet_diagonal(coords_10)
            node.octahedron_diag = diag_choice
            sub_table = _TET_SUBCELL_TABLES[diag_choice]
        elif ct == CellType.HEXAHEDRON:
            f_centers = [
                self._get_quad_center(c[fq[0]], c[fq[1]], c[fq[2]], c[fq[3]])
                for fq in _HEX_FACE_QUADS
            ]
            hc = self._get_hex_center(c)
            q2_nodes = list(c) + edge_mids + f_centers + [hc]
            sub_table = _REFINE_SUBCELLS[ct]
        else:
            raise ValueError(f"Unsupported CellType {ct} in AdaptiveMesh.")

        child_uids: list[int] = []
        for row in sub_table:
            c_uid = self._next_uid
            self._next_uid += 1
            c_corners = tuple(int(q2_nodes[int(loc_i)]) for loc_i in row)
            c_node = AdaptiveCellNode(
                uid=c_uid,
                macro_cell_id=node.macro_cell_id,
                cell_type=ct,
                level=node.level + 1,
                parent_uid=node.uid,
                child_uids=(),
                corner_vertices=c_corners,
                degree=int(child_degree),
                cell_tag=node.cell_tag,
                octahedron_diag=None,
            )
            self._nodes[c_uid] = c_node
            child_uids.append(c_uid)

        node.child_uids = tuple(child_uids)

        # Record 3D parent-face ancestry for fast topological 2:1 face balance.
        if self._td == 3:
            fmap = _CHILD_FACET_MAP[(ct, diag_choice)]
            for p_lf, child_facets in enumerate(fmap):
                p_fkey = _face_key(ct, c, p_lf)
                for c_slot, c_lf in child_facets:
                    c_node = self._nodes[child_uids[c_slot]]
                    c_fkey = _face_key(ct, c_node.corner_vertices, c_lf)
                    self._face_parent[c_fkey] = p_fkey

    def _garbage_collect_unused_vertices(self) -> None:
        """Prune midpoint/center pool vertices no longer referenced by any tree node."""
        referenced: set[int] = set(range(self._n_macro_vertices))
        active_faces_3d: set[tuple[int | str, ...]] = set()
        for node in self._nodes.values():
            referenced.update(node.corner_vertices)
            if self._td == 3:
                ref1 = get_reference_element(node.cell_type, 1)
                for lf in range(len(ref1.facet_local_nodes)):
                    active_faces_3d.add(_face_key(node.cell_type, node.corner_vertices, lf))

        stale_verts = [v for v in self._pool_coords if v not in referenced]
        if stale_verts:
            stale_set = set(stale_verts)
            for v in stale_verts:
                self._pool_coords.pop(v, None)
                self._edge_parent_of_mid.pop(v, None)
            self._edge_midpoint_pool = {
                ek: mid
                for ek, mid in self._edge_midpoint_pool.items()
                if mid not in stale_set and ek[0] not in stale_set and ek[1] not in stale_set
            }
            self._quad_center_pool = {
                qk: cid
                for qk, cid in self._quad_center_pool.items()
                if cid not in stale_set and all(c not in stale_set for c in qk)
            }
            self._diag_to_quad_center = {
                dk: cid
                for dk, cid in self._diag_to_quad_center.items()
                if cid not in stale_set and dk[0] not in stale_set and dk[1] not in stale_set
            }
            self._hex_center_pool = {
                hk: cid
                for hk, cid in self._hex_center_pool.items()
                if cid not in stale_set and all(c not in stale_set for c in hk)
            }

        if self._td == 3 and self._face_parent:
            self._face_parent = {
                cf: pf
                for cf, pf in self._face_parent.items()
                if cf in active_faces_3d and pf in active_faces_3d
            }

    # ------------------------------------------------------------------
    # 2:1 Balance Discovery (1D Vertices, 2D Edges, 3D Faces & Edges)
    # ------------------------------------------------------------------

    def _parent_edge(self, u0: int, u1: int) -> tuple[int, int] | None:
        """If ``(u0, u1)`` is one half of a bisected coarser edge, return that parent edge."""
        lo, hi = (u0, u1) if u0 < u1 else (u1, u0)
        p_edge = self._edge_parent_of_mid.get(hi)
        if p_edge is not None and lo in p_edge:
            return p_edge
        p_edge_lo = self._edge_parent_of_mid.get(lo)
        if p_edge_lo is not None and hi in p_edge_lo:
            return p_edge_lo
        return None

    def _find_balance_violations(
        self, active_leaf_uids: list[int]
    ) -> list[int]:
        """Return ``coarse_uid`` list of leaves violating 2:1 balance (``L_fine - L_coarse > 1``)."""
        violating: set[int] = set()

        if self._td == 1:
            vert_to_leaves: dict[int, list[AdaptiveCellNode]] = {}
            for uid in active_leaf_uids:
                node = self._nodes[uid]
                for v in node.corner_vertices:
                    vert_to_leaves.setdefault(v, []).append(node)
            for leaves_at_v in vert_to_leaves.values():
                if len(leaves_at_v) >= 2:
                    max_lvl = max(n.level for n in leaves_at_v)
                    for n in leaves_at_v:
                        if max_lvl - n.level > 1:
                            violating.add(n.uid)
            return sorted(violating)

        # 2D & 3D shared edges (facets in 2D, edges in 3D).
        edge_owners: dict[tuple[int, int], list[AdaptiveCellNode]] = {}
        for uid in active_leaf_uids:
            node = self._nodes[uid]
            c = node.corner_vertices
            for a_i, b_i in _CELL_EDGE_PAIRS[node.cell_type]:
                va, vb = c[a_i], c[b_i]
                ekey = (va, vb) if va < vb else (vb, va)
                edge_owners.setdefault(ekey, []).append(node)
            # In 3D mixed HEX+TET, register HEX quad-face diagonals as virtual edges on the HEX
            # so fine TET edges along a split quad diagonal trigger 2:1 balance on the HEX.
            if self._td == 3 and node.cell_type == CellType.HEXAHEDRON:
                for fq in _HEX_FACE_QUADS:
                    c0, c1, c2, c3 = c[fq[0]], c[fq[1]], c[fq[2]], c[fq[3]]
                    d1 = (c0, c2) if c0 < c2 else (c2, c0)
                    d2 = (c1, c3) if c1 < c3 else (c3, c1)
                    edge_owners.setdefault(d1, []).append(node)
                    edge_owners.setdefault(d2, []).append(node)

        for uid in active_leaf_uids:
            fine_node = self._nodes[uid]
            if fine_node.level < 2:
                continue
            c = fine_node.corner_vertices
            for a_i, b_i in _CELL_EDGE_PAIRS[fine_node.cell_type]:
                va, vb = c[a_i], c[b_i]
                cur: tuple[int, int] | None = (va, vb) if va < vb else (vb, va)
                # Walk ancestor edges up to root
                while cur is not None:
                    owners = edge_owners.get(cur)
                    if owners:
                        for c_owner in owners:
                            if fine_node.level - c_owner.level > 1:
                                violating.add(c_owner.uid)
                    cur = self._parent_edge(cur[0], cur[1])

        if self._td == 3:
            face_owners: dict[tuple[int | str, ...], list[AdaptiveCellNode]] = {}
            tri_triple_to_quad: dict[tuple[int, int, int], list[AdaptiveCellNode]] = {}
            quad_to_tris: dict[tuple[int, int, int, int], list[AdaptiveCellNode]] = {}

            for uid in active_leaf_uids:
                node = self._nodes[uid]
                ref1 = get_reference_element(node.cell_type, 1)
                for lf in range(len(ref1.facet_local_nodes)):
                    fk = _face_key(node.cell_type, node.corner_vertices, lf)
                    face_owners.setdefault(fk, []).append(node)
                    if fk[0] == "quad":
                        q0, q1, q2, q3 = int(fk[1]), int(fk[2]), int(fk[3]), int(fk[4])
                        for trip in (
                            (q0, q1, q2),
                            (q0, q1, q3),
                            (q0, q2, q3),
                            (q1, q2, q3),
                        ):
                            tri_triple_to_quad.setdefault(trip, []).append(node)
                    elif fk[0] == "tri":
                        t_trip = (int(fk[1]), int(fk[2]), int(fk[3]))
                        # Matched below if needed via tri_triple_to_quad
                        _ = t_trip

            # Map split quad faces to coarse triangle owners when HEX is fine and TET is coarse.
            if tri_triple_to_quad:
                tri_faces = [fk for fk in face_owners if fk[0] == "tri"]
                tri_by_edge: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
                for fk in tri_faces:
                    t0, t1, t2 = int(fk[1]), int(fk[2]), int(fk[3])
                    trip = (t0, t1, t2)
                    for e_pair in ((t0, t1), (t1, t2), (t0, t2)):
                        tri_by_edge.setdefault(e_pair, []).append(trip)
                for diag_e, trips in tri_by_edge.items():
                    if len(trips) >= 2:
                        for i in range(len(trips)):
                            for j in range(i + 1, len(trips)):
                                union_4 = tuple(sorted(set(trips[i]) | set(trips[j])))
                                if len(union_4) == 4:
                                    q4 = (union_4[0], union_4[1], union_4[2], union_4[3])
                                    owners_ij = (
                                        face_owners[("tri", *trips[i])]
                                        + face_owners[("tri", *trips[j])]
                                    )
                                    quad_to_tris.setdefault(q4, []).extend(owners_ij)

            for uid in active_leaf_uids:
                fine_node = self._nodes[uid]
                if fine_node.level < 2:
                    continue
                ref1 = get_reference_element(fine_node.cell_type, 1)
                for lf in range(len(ref1.facet_local_nodes)):
                    cur_fk: tuple[int | str, ...] | None = _face_key(
                        fine_node.cell_type, fine_node.corner_vertices, lf
                    )
                    while cur_fk is not None:
                        owners_f = face_owners.get(cur_fk)
                        if owners_f:
                            for c_owner in owners_f:
                                if fine_node.level - c_owner.level > 1:
                                    violating.add(c_owner.uid)
                        if cur_fk[0] == "tri":
                            trip = (int(cur_fk[1]), int(cur_fk[2]), int(cur_fk[3]))
                            for q_owner in tri_triple_to_quad.get(trip, ()):
                                if fine_node.level - q_owner.level > 1:
                                    violating.add(q_owner.uid)
                        elif cur_fk[0] == "quad":
                            q4 = (
                                int(cur_fk[1]),
                                int(cur_fk[2]),
                                int(cur_fk[3]),
                                int(cur_fk[4]),
                            )
                            for t_owner in quad_to_tris.get(q4, ()):
                                if fine_node.level - t_owner.level > 1:
                                    violating.add(t_owner.uid)
                        cur_fk = self._face_parent.get(cur_fk)

        return sorted(violating)

    def _collect_all_leaf_uids(self) -> list[int]:
        out: list[int] = []

        def _walk(uid: int) -> None:
            node = self._nodes[uid]
            if node.is_leaf:
                out.append(uid)
            else:
                for c_uid in node.child_uids:
                    _walk(c_uid)

        for m_uid in range(self._n_macro_cells):
            _walk(m_uid)
        return out

    # ------------------------------------------------------------------
    # Active Mesh Construction
    # ------------------------------------------------------------------

    def _extract_active_macro_facets(
        self, pool_to_skel: dict[int, int]
    ) -> list[FacetBlock]:
        """Reconstruct degree-1 ``FacetBlock``s from ``_macro_facets`` on active leaves."""
        if not self._has_macro_facet_blocks:
            return []

        grouped: dict[CellType | None, tuple[list[tuple[int, ...]], list[int] | None]] = {}

        def _emit_subfacets(
            node: AdaptiveCellNode,
            lf: int,
            fct: CellType | None,
            tag: int | None,
            orig_corners: tuple[int, ...] | None,
        ) -> None:
            if node.is_leaf:
                if orig_corners is not None and node.level == 0:
                    mapped = tuple(pool_to_skel[v] for v in orig_corners)
                else:
                    ref1 = get_reference_element(node.cell_type, 1)
                    floc = ref1.facet_local_nodes[lf]
                    n_fc = 1 if fct is None else fct.n_vertices
                    mapped = tuple(
                        pool_to_skel[node.corner_vertices[floc[i]]]
                        for i in range(n_fc)
                    )
                if fct not in grouped:
                    grouped[fct] = ([], [] if self._has_macro_facet_tags else None)
                grouped[fct][0].append(mapped)
                if self._has_macro_facet_tags:
                    assert grouped[fct][1] is not None
                    grouped[fct][1].append(-1 if tag is None else int(tag))
                return

            dc = 0 if node.octahedron_diag is None else int(node.octahedron_diag)
            sub_specs = _CHILD_FACET_MAP[(node.cell_type, dc)][lf]
            for c_slot, c_lf in sub_specs:
                c_node = self._nodes[node.child_uids[c_slot]]
                _emit_subfacets(c_node, c_lf, fct, tag, None)

        for mf in self._macro_facets:
            m_node = self._nodes[mf.macro_uid]
            _emit_subfacets(
                m_node,
                mf.macro_lf,
                mf.facet_cell_type,
                mf.tag,
                mf.orig_pool_corners,
            )

        fblocks: list[FacetBlock] = []
        for fct, (rows, tids) in grouped.items():
            n_fc = 1 if fct is None else fct.n_vertices
            f_arr = (
                np.asarray(rows, dtype=np.int32)
                if rows
                else np.empty((0, n_fc), dtype=np.int32)
            )
            t_arr = None if tids is None else np.asarray(tids, dtype=np.int32)
            fblocks.append(FacetBlock(cell_type=fct, degree=1, facets=f_arr, tags=t_arr))
        return fblocks

    def _build_active_mesh(
        self, raw_leaf_uids: list[int]
    ) -> tuple[Mesh, list[AdaptiveCellNode]]:
        """Build compact active ``Mesh`` and return ``(mesh, leaves_in_mesh_cell_order)``."""
        ct_rank = {ct: i for i, ct in enumerate(self._cell_type_order)}
        skel_leaves = sorted(
            (self._nodes[uid] for uid in raw_leaf_uids),
            key=lambda n: (ct_rank[n.cell_type], n.macro_cell_id, n.uid),
        )

        # Collect active corner pool IDs in ascending order (preserving macro 0..V_macro-1 order).
        used_pool_ids_set: set[int] = set()
        for leaf in skel_leaves:
            used_pool_ids_set.update(leaf.corner_vertices)
        if self._has_macro_facet_blocks:
            for mf in self._macro_facets:
                m_node = self._nodes[mf.macro_uid]
                if m_node.is_leaf:
                    used_pool_ids_set.update(mf.orig_pool_corners)

        used_pool_ids = sorted(used_pool_ids_set)
        pool_to_skel = {pid: idx for idx, pid in enumerate(used_pool_ids)}
        skel_vertices = np.stack(
            [self._pool_coords[pid] for pid in used_pool_ids], axis=0
        ).astype(np.float64)

        by_ct: dict[CellType, tuple[list[tuple[int, ...]], list[int] | None]] = {}
        for leaf in skel_leaves:
            ct = leaf.cell_type
            if ct not in by_ct:
                by_ct[ct] = ([], [] if self._has_cell_tags else None)
            mapped_c = tuple(pool_to_skel[v] for v in leaf.corner_vertices)
            by_ct[ct][0].append(mapped_c)
            if self._has_cell_tags:
                assert by_ct[ct][1] is not None
                by_ct[ct][1].append(-1 if leaf.cell_tag is None else int(leaf.cell_tag))

        skel_blocks: list[CellBlock] = []
        for ct in self._cell_type_order:
            if ct not in by_ct:
                continue
            rows, tlist = by_ct[ct]
            c_arr = np.asarray(rows, dtype=np.int32)
            t_arr = None if tlist is None else np.asarray(tlist, dtype=np.int32)
            skel_blocks.append(
                CellBlock(cell_type=ct, degree=1, cells=c_arr, cell_tags=t_arr)
            )

        skel_fblocks = self._extract_active_macro_facets(pool_to_skel)
        skel_mesh = Mesh.from_blocks(
            vertices=skel_vertices,
            cell_blocks=skel_blocks,
            region_names=dict(self._region_names),
            facet_blocks=skel_fblocks or None,
            boundary_names=dict(self._boundary_names),
        )

        skel_degrees = np.asarray([leaf.degree for leaf in skel_leaves], dtype=np.int32)
        if np.all(skel_degrees == 1):
            return skel_mesh, skel_leaves

        # Match exact first-seen (cell_type, degree) coalescing order of Mesh.with_cell_degrees.
        bucketed: dict[tuple[CellType, int], list[AdaptiveCellNode]] = {}
        for leaf in skel_leaves:
            bucketed.setdefault((leaf.cell_type, leaf.degree), []).append(leaf)
        final_leaves: list[AdaptiveCellNode] = []
        for grp in bucketed.values():
            final_leaves.extend(grp)

        elevated_mesh = skel_mesh.with_cell_degrees(skel_degrees)
        return elevated_mesh, final_leaves

    # ------------------------------------------------------------------
    # Adaptation Driver (h-refine, sibling coarsen, p-adapt, 2:1 balance)
    # ------------------------------------------------------------------

    def _normalize_cell_selection(
        self, sel: Sequence[int] | Sequence[bool] | np.ndarray, name: str
    ) -> set[int]:
        n_cur = self.n_active_cells
        arr = np.asarray(sel)
        if arr.size == 0:
            return set()
        if arr.dtype == bool:
            mask = arr.ravel()
            if mask.shape != (n_cur,):
                raise ValueError(
                    f"{name} boolean mask must have shape ({n_cur},), got {arr.shape}."
                )
            idx = np.flatnonzero(mask)
        else:
            idx = np.asarray(arr, dtype=np.int64).ravel()
            if idx.min() < 0 or idx.max() >= n_cur:
                raise ValueError(
                    f"{name} indices out of range [0, {n_cur}); got [{idx.min()}, {idx.max()}]."
                )
        return {int(self._leaf_uids[int(i)]) for i in idx}

    def _normalize_p_changes(
        self,
        p_changes: Mapping[int, int] | Sequence[int] | np.ndarray | None,
        min_degree: int,
        max_degree: int,
    ) -> dict[int, int]:
        if p_changes is None:
            return {}
        n_cur = self.n_active_cells
        uid_p: dict[int, int] = {}
        if isinstance(p_changes, Mapping):
            for raw_idx, raw_deg in p_changes.items():
                idx = int(raw_idx)
                if idx < 0 or idx >= n_cur:
                    raise ValueError(
                        f"p_changes cell index {idx} out of range [0, {n_cur})."
                    )
                deg = max(min_degree, min(max_degree, int(raw_deg)))
                uid_p[int(self._leaf_uids[idx])] = deg
        else:
            arr = np.asarray(p_changes, dtype=np.int64).ravel()
            if arr.shape != (n_cur,):
                raise ValueError(
                    f"p_changes sequence must have length {n_cur}, got {arr.shape}."
                )
            for idx, raw_deg in enumerate(arr.tolist()):
                deg = max(min_degree, min(max_degree, int(raw_deg)))
                uid_p[int(self._leaf_uids[idx])] = deg
        return uid_p

    def adapt(
        self,
        refine_cells: Sequence[int] | Sequence[bool] | np.ndarray = (),
        coarsen_cells: Sequence[int] | Sequence[bool] | np.ndarray = (),
        p_changes: Mapping[int, int] | Sequence[int] | np.ndarray | None = None,
        *,
        balance: bool = True,
        max_level: int | None = None,
        min_degree: int = 1,
        max_degree: int = 8,
        coarsen_mode: CoarsenMode = "all_siblings",
    ) -> AdaptationResult:
        """Execute local $h$-refinement, sibling coarsening, $p$-adaptation, and 2:1 balancing."""
        if min_degree < 1:
            raise ValueError(f"min_degree must be >= 1, got {min_degree}.")
        if max_degree < min_degree:
            raise ValueError(
                f"max_degree ({max_degree}) must be >= min_degree ({min_degree})."
            )
        if max_level is not None and int(max_level) < 0:
            raise ValueError(f"max_level must be >= 0, got {max_level}.")
        if coarsen_mode not in ("all_siblings", "majority", "any_sibling"):
            raise ValueError(
                f"Unknown coarsen_mode {coarsen_mode!r}; expected "
                f"'all_siblings', 'majority', or 'any_sibling'."
            )

        old_leaf_uids = self._leaf_uids.copy()
        old_leaf_degrees = self._leaf_degrees.copy()

        refine_uids = self._normalize_cell_selection(refine_cells, "refine_cells")
        coarsen_uids = self._normalize_cell_selection(coarsen_cells, "coarsen_cells")
        # Refinement takes precedence over coarsening on the same element.
        coarsen_uids -= refine_uids
        uid_p_target = self._normalize_p_changes(p_changes, min_degree, max_degree)

        # Apply target p_changes to existing leaves first so refined children inherit updated p.
        any_p_applied = False
        for uid, target_deg in uid_p_target.items():
            node = self._nodes[uid]
            if node.degree != target_deg:
                node.degree = target_deg
                any_p_applied = True

        # 1. Refine requested active leaves (respecting max_level).
        any_h_refined = False
        for uid in sorted(refine_uids):
            node = self._nodes.get(uid)
            if node is None or not node.is_leaf:
                continue
            if max_level is not None and node.level >= int(max_level):
                continue
            self._refine_single_node(node, node.degree)
            any_h_refined = True

        # 2. Propagate 2:1 balance across facets and 3D edges if enabled.
        if balance:
            while True:
                cur_leaves = self._collect_all_leaf_uids()
                to_balance = self._find_balance_violations(cur_leaves)
                if max_level is not None:
                    to_balance = [
                        u for u in to_balance if self._nodes[u].level < int(max_level)
                    ]
                if not to_balance:
                    break
                for u in to_balance:
                    b_node = self._nodes[u]
                    if b_node.is_leaf:
                        self._refine_single_node(b_node, b_node.degree)
                        any_h_refined = True

        # 3. Identify candidate parent nodes for sibling coarsening (1 level per adapt call).
        any_h_coarsened = False
        if coarsen_uids:
            candidate_parents: set[int] = set()
            for c_uid in coarsen_uids:
                c_node = self._nodes.get(c_uid)
                if c_node is None or not c_node.is_leaf or c_node.parent_uid is None:
                    continue
                p_uid = c_node.parent_uid
                p_node = self._nodes[p_uid]
                if not all(self._nodes[s].is_leaf for s in p_node.child_uids):
                    continue
                n_sib = len(p_node.child_uids)
                n_marked = sum(1 for s in p_node.child_uids if s in coarsen_uids)
                if coarsen_mode == "all_siblings" and n_marked == n_sib:
                    candidate_parents.add(p_uid)
                elif coarsen_mode == "majority" and n_marked > n_sib // 2:
                    candidate_parents.add(p_uid)
                elif coarsen_mode == "any_sibling" and n_marked >= 1:
                    candidate_parents.add(p_uid)

            if candidate_parents:
                # Tentatively collapse candidate parents while keeping child nodes saved for veto.
                saved_children: dict[int, tuple[int, ...]] = {}
                saved_parent_deg: dict[int, int] = {}
                for p_uid in candidate_parents:
                    p_node = self._nodes[p_uid]
                    saved_children[p_uid] = p_node.child_uids
                    saved_parent_deg[p_uid] = p_node.degree
                    child_degs = [self._nodes[s].degree for s in p_node.child_uids]
                    p_node.degree = max(min_degree, min(max_degree, max(child_degs)))
                    p_node.child_uids = ()

                if balance:
                    while candidate_parents:
                        cur_leaves = self._collect_all_leaf_uids()
                        violators = self._find_balance_violations(cur_leaves)
                        vetoed = [v for v in violators if v in candidate_parents]
                        if not vetoed:
                            break
                        for v_uid in vetoed:
                            candidate_parents.remove(v_uid)
                            v_node = self._nodes[v_uid]
                            v_node.child_uids = saved_children.pop(v_uid)
                            v_node.degree = saved_parent_deg.pop(v_uid)

                # Permanently prune non-vetoed coarsened child nodes and stale midpoint vertices.
                if candidate_parents:
                    any_h_coarsened = True
                    for p_uid in candidate_parents:
                        p_node = self._nodes[p_uid]
                        p_node.octahedron_diag = None
                        for s_uid in saved_children[p_uid]:
                            self._nodes.pop(s_uid, None)
                    self._garbage_collect_unused_vertices()

        # Short-circuit if nothing changed at all.
        if not (any_h_refined or any_h_coarsened or any_p_applied):
            n_cur = self.n_active_cells
            idx_arr = np.arange(n_cur, dtype=np.int32)
            unchanged = tuple((int(i), int(i)) for i in range(n_cur))
            return AdaptationResult(
                mesh=self._mesh,
                leaf_uids=self._leaf_uids.copy(),
                leaf_levels=self._leaf_levels.copy(),
                leaf_degrees=self._leaf_degrees.copy(),
                unchanged_map=unchanged,
                kept_old_cell_idx=idx_arr,
                kept_new_cell_idx=idx_arr.copy(),
                refined_parent_to_children={},
                coarsened_children_to_parent={},
                p_changed_map={},
            )

        # 4. Rebuild active Mesh and exact old <-> new cell index maps.
        new_raw_uids = self._collect_all_leaf_uids()
        new_mesh, final_leaves = self._build_active_mesh(new_raw_uids)

        new_leaf_uids = np.asarray([n.uid for n in final_leaves], dtype=np.int32)
        new_leaf_levels = np.asarray([n.level for n in final_leaves], dtype=np.int32)
        new_leaf_degrees = np.asarray([n.degree for n in final_leaves], dtype=np.int32)
        uid_to_new_idx = {
            int(uid): new_i for new_i, uid in enumerate(new_leaf_uids.tolist())
        }

        unchanged_pairs: list[tuple[int, int]] = []
        refined_map: dict[int, tuple[int, ...]] = {}
        coarsened_lists: dict[int, list[int]] = {}
        p_changed: dict[int, int] = {}

        def _active_descendants(start_uid: int) -> list[int]:
            if start_uid in uid_to_new_idx:
                return [uid_to_new_idx[start_uid]]
            nd = self._nodes.get(start_uid)
            if nd is None or nd.is_leaf:
                return []
            res: list[int] = []
            for ch in nd.child_uids:
                res.extend(_active_descendants(ch))
            return res

        for old_i in range(old_leaf_uids.shape[0]):
            o_uid = int(old_leaf_uids[old_i])
            o_deg = int(old_leaf_degrees[old_i])

            if o_uid in uid_to_new_idx:
                new_i = uid_to_new_idx[o_uid]
                n_deg = int(new_leaf_degrees[new_i])
                if n_deg == o_deg:
                    unchanged_pairs.append((old_i, new_i))
                else:
                    p_changed[old_i] = new_i
                continue

            o_node = self._nodes.get(o_uid)
            if o_node is not None and not o_node.is_leaf:
                desc_new = _active_descendants(o_uid)
                refined_map[old_i] = tuple(desc_new)
                continue

            # Coarsened into an active ancestor parent node.
            # Note: o_node was pruned from _nodes, so locate the active ancestor covering macro_cell_id.
            # Faster: search active leaves or walk down from macro root.
            pass

        if any_h_coarsened:
            # Map coarsened old_i via saved_children (exact O(1) parent lookup).
            old_uid_to_idx = {
                int(uid): idx for idx, uid in enumerate(old_leaf_uids.tolist())
            }
            for p_uid in candidate_parents:
                new_parent_i = uid_to_new_idx[p_uid]
                old_child_indices = tuple(
                    old_uid_to_idx[s_uid] for s_uid in saved_children[p_uid]
                )
                coarsened_lists[new_parent_i] = list(old_child_indices)

        coarsened_map = {
            k: tuple(v) for k, v in sorted(coarsened_lists.items())
        }
        kept_old = np.asarray([p[0] for p in unchanged_pairs], dtype=np.int32)
        kept_new = np.asarray([p[1] for p in unchanged_pairs], dtype=np.int32)

        self._mesh = new_mesh
        self._leaf_uids = new_leaf_uids
        self._leaf_levels = new_leaf_levels
        self._leaf_degrees = new_leaf_degrees

        return AdaptationResult(
            mesh=new_mesh,
            leaf_uids=new_leaf_uids,
            leaf_levels=new_leaf_levels,
            leaf_degrees=new_leaf_degrees,
            unchanged_map=tuple(unchanged_pairs),
            kept_old_cell_idx=kept_old,
            kept_new_cell_idx=kept_new,
            refined_parent_to_children=refined_map,
            coarsened_children_to_parent=coarsened_map,
            p_changed_map=p_changed,
        )

    def refine(
        self,
        cells: Sequence[int] | Sequence[bool] | np.ndarray | None = None,
        *,
        balance: bool = True,
        max_level: int | None = None,
    ) -> AdaptationResult:
        """Convenience wrapper around :meth:`adapt` for pure $h$-refinement.

        When ``cells is None``, refines all currently active leaf cells uniformly.
        """
        if cells is None:
            sel: Sequence[int] | np.ndarray = np.ones(
                (self.n_active_cells,), dtype=bool
            )
        else:
            sel = cells
        return self.adapt(refine_cells=sel, balance=balance, max_level=max_level)

    def coarsen(
        self,
        cells: Sequence[int] | Sequence[bool] | np.ndarray | None = None,
        *,
        balance: bool = True,
        coarsen_mode: CoarsenMode = "all_siblings",
    ) -> AdaptationResult:
        """Convenience wrapper around :meth:`adapt` for pure sibling $h$-coarsening.

        When ``cells is None``, attempts to coarsen all level >= 1 sibling groups.
        """
        if cells is None:
            sel: Sequence[int] | np.ndarray = self._leaf_levels > 0
        else:
            sel = cells
        return self.adapt(
            coarsen_cells=sel, balance=balance, coarsen_mode=coarsen_mode
        )
