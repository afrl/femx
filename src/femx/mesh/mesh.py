"""First-principles finite element meshes, mixed-grid blocks, topology queries, refinement, and generators."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..reference.elements import (
    CellType,
    _gll_weights_01,
    get_reference_element,
)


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
    *,
    allowed_facet_types: set[CellType | None] | None = None,
) -> tuple[CellType | None, int]:
    """Infer ``(facet_cell_type, degree)`` from ``(topological_dim, n_nodes_per_facet)``."""
    n_f = int(n_nodes_per_facet)
    if topological_dim == 1:
        if n_f == 1:
            return None, int(default_degree)
    elif topological_dim == 2:
        if n_f >= 2:
            return CellType.INTERVAL, n_f - 1
    elif topological_dim == 3:
        candidates: list[tuple[CellType, int]] = []
        if n_f >= 3:
            disc = 1 + 8 * n_f
            s = int(round(math.isqrt(disc)))
            if s * s == disc and (s - 3) >= 0 and (s - 3) % 2 == 0:
                p_tri = (s - 3) // 2
                if p_tri >= 1:
                    candidates.append((CellType.TRIANGLE, p_tri))
        if n_f >= 4:
            sq = int(round(math.isqrt(n_f)))
            if sq * sq == n_f and (sq - 1) >= 1:
                candidates.append((CellType.QUAD, sq - 1))
        if allowed_facet_types:
            filtered = [c for c in candidates if c[0] in allowed_facet_types]
            if filtered:
                candidates = filtered
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            deg_matches = [c for c in candidates if c[1] == int(default_degree)]
            if len(deg_matches) == 1:
                return deg_matches[0]
            raise ValueError(
                f"Ambiguous 3D facet node count n_nodes_per_facet={n_f} "
                f"(matches {candidates}); construct explicit FacetBlock instances instead."
            )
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

# 1-to-8 TETRAHEDRON subdivision tables in Tet10 local numbering
# (0..3 corners; 4=(0,1), 5=(1,2), 6=(2,0), 7=(0,3), 8=(1,3), 9=(2,3)).
# Tie-breaking priority: (5, 7) < (4, 9) < (6, 8); every sub-tet has det(J_sub) = +1/8 det(J).
_TET_SUBCELL_TABLES = np.array(
    [
        # 0: Diagonal (5, 7)
        [
            [0, 4, 6, 7],
            [4, 1, 5, 8],
            [6, 5, 2, 9],
            [7, 8, 9, 3],
            [5, 7, 4, 8],
            [5, 7, 8, 9],
            [5, 7, 9, 6],
            [5, 7, 6, 4],
        ],
        # 1: Diagonal (4, 9)
        [
            [0, 4, 6, 7],
            [4, 1, 5, 8],
            [6, 5, 2, 9],
            [7, 8, 9, 3],
            [4, 9, 6, 7],
            [4, 9, 7, 8],
            [4, 9, 8, 5],
            [4, 9, 5, 6],
        ],
        # 2: Diagonal (6, 8)
        [
            [0, 4, 6, 7],
            [4, 1, 5, 8],
            [6, 5, 2, 9],
            [7, 8, 9, 3],
            [6, 8, 4, 5],
            [6, 8, 5, 9],
            [6, 8, 9, 7],
            [6, 8, 7, 4],
        ],
    ],
    dtype=np.int32,
)


def _canonical_quad_corners(
    c0: int, c1: int, c2: int, c3: int
) -> tuple[int, int, int, int]:
    """Return dihedral-invariant canonical cyclic corner tuple ``(q0, q1, q2, q3)``."""
    cyc = (c0, c1, c2, c3)
    m_idx = int(np.argmin(cyc))
    nxt = cyc[(m_idx + 1) % 4]
    prv = cyc[(m_idx - 1) % 4]
    if nxt < prv:
        return (
            cyc[m_idx],
            cyc[(m_idx + 1) % 4],
            cyc[(m_idx + 2) % 4],
            cyc[(m_idx + 3) % 4],
        )
    return (
        cyc[m_idx],
        cyc[(m_idx - 1) % 4],
        cyc[(m_idx - 2) % 4],
        cyc[(m_idx - 3) % 4],
    )


def _map_quad_face_interior_from_canonical(
    canon_grid: np.ndarray,
    canon_corners: tuple[int, int, int, int],
    local_corners: tuple[int, int, int, int],
) -> np.ndarray:
    """Permute canonical ``(m, m)`` quad interior node IDs to match ``local_corners``."""
    m = canon_grid.shape[0]
    if m == 0:
        return np.empty((0,), dtype=np.int32)
    if m == 1:
        return canon_grid.reshape(1)
    q0, q1, q2, q3 = canon_corners
    uv_map = {q0: (0, 0), q1: (1, 0), q2: (1, 1), q3: (0, 1)}
    u0, v0 = uv_map[local_corners[0]]
    u1, v1 = uv_map[local_corners[1]]
    u3, v3 = uv_map[local_corners[3]]
    n = m - 1
    out = np.empty((m * m,), dtype=np.int32)
    idx = 0
    for i in range(m):
        for j in range(m):
            a = u0 * n + i * (u1 - u0) + j * (u3 - u0)
            b = v0 * n + i * (v1 - v0) + j * (v3 - v0)
            out[idx] = canon_grid[a, b]
            idx += 1
    return out


def _cancel_nonconforming_facets_2d(
    vertices: np.ndarray,
    entries: list[tuple[CellType | None, int, np.ndarray]],
    tol: float = 1e-9,
) -> list[tuple[CellType | None, int, np.ndarray]]:
    """Cancel 2D internal parent edges covered by >= 2 collinear opposite-oriented child sub-edges."""
    total = sum(arr.shape[0] for _, _, arr in entries)
    if total < 3:
        return entries

    edges_c = np.vstack([arr[:, :2] for _, _, arr in entries])
    keep = np.ones((total,), dtype=bool)
    adj_from: dict[int, list[int]] = {}
    for r in range(total):
        adj_from.setdefault(int(edges_c[r, 0]), []).append(r)

    vecs = vertices[edges_c[:, 1]] - vertices[edges_c[:, 0]]
    lens_sq = np.sum(vecs * vecs, axis=1)
    order = np.argsort(-lens_sq)

    for r_c_raw in order:
        r_c = int(r_c_raw)
        if not keep[r_c]:
            continue
        h_sq = float(lens_sq[r_c])
        if h_sq <= 0.0:
            continue
        a = int(edges_c[r_c, 0])
        b = int(edges_c[r_c, 1])
        out_b = adj_from.get(b)
        if not out_b:
            continue
        xa = vertices[a]
        u = vecs[r_c]
        h = math.sqrt(h_sq)
        dist_tol_sq = (tol * h) ** 2

        cur = b
        s_cur = 1.0
        path: list[int] = []
        visited_v: set[int] = {b}
        found = False
        while True:
            cands = adj_from.get(cur, ())
            nxt_edge = -1
            nxt_v = -1
            nxt_s = 0.0
            for er in cands:
                if er == r_c or not keep[er]:
                    continue
                cand_v = int(edges_c[er, 1])
                if cand_v in visited_v:
                    continue
                d = vertices[cand_v] - xa
                s = float(np.dot(d, u)) / h_sq
                if s < -tol or s >= s_cur - tol:
                    continue
                perp = d - s * u
                if float(np.dot(perp, perp)) <= dist_tol_sq:
                    nxt_edge = er
                    nxt_v = cand_v
                    nxt_s = s
                    break
            if nxt_edge < 0:
                break
            path.append(nxt_edge)
            if nxt_v == a and abs(nxt_s) <= tol and len(path) >= 2:
                found = True
                break
            visited_v.add(nxt_v)
            cur = nxt_v
            s_cur = nxt_s

        if found:
            keep[r_c] = False
            for er in path:
                keep[er] = False

    if np.all(keep):
        return entries

    out: list[tuple[CellType | None, int, np.ndarray]] = []
    pos = 0
    for fct, deg, arr in entries:
        n = arr.shape[0]
        sel = keep[pos : pos + n]
        if np.any(sel):
            out.append((fct, deg, arr[sel]))
        pos += n
    return out


def _cancel_nonconforming_facets_3d(
    vertices: np.ndarray,
    surviving_by_nc: dict[int, list[tuple[CellType | None, int, np.ndarray]]],
    tol: float = 1e-8,
) -> dict[int, list[tuple[CellType | None, int, np.ndarray]]]:
    """Cancel 3D internal parent faces covered by >= 2 coplanar opposite-oriented child sub-faces."""
    flat_meta: list[tuple[int, int, int]] = []
    corners_list: list[tuple[int, ...]] = []
    normals_list: list[np.ndarray] = []
    areas_list: list[float] = []
    diams_list: list[float] = []
    centroids_list: list[np.ndarray] = []

    for nc in (3, 4):
        entries = surviving_by_nc.get(nc, ())
        for e_i, (_, _, arr) in enumerate(entries):
            for r_i in range(arr.shape[0]):
                c_tup = tuple(int(v) for v in arr[r_i, :nc])
                pts = vertices[list(c_tup)]
                if nc == 3:
                    e1 = pts[1] - pts[0]
                    e2 = pts[2] - pts[0]
                    w = np.cross(e1, e2)
                    area = 0.5 * float(np.linalg.norm(w))
                    diam = float(
                        max(
                            np.linalg.norm(e1),
                            np.linalg.norm(e2),
                            np.linalg.norm(pts[2] - pts[1]),
                        )
                    )
                else:
                    e01 = pts[1] - pts[0]
                    e02 = pts[2] - pts[0]
                    e03 = pts[3] - pts[0]
                    w1 = np.cross(e01, e02)
                    w2 = np.cross(e02, e03)
                    w = w1 + w2
                    area = 0.5 * (float(np.linalg.norm(w1)) + float(np.linalg.norm(w2)))
                    diam = float(max(np.linalg.norm(e02), np.linalg.norm(pts[3] - pts[1])))
                w_norm = float(np.linalg.norm(w))
                n_vec = w / w_norm if w_norm > 0.0 else np.zeros((3,), dtype=np.float64)
                flat_meta.append((nc, e_i, r_i))
                corners_list.append(c_tup)
                normals_list.append(n_vec)
                areas_list.append(area)
                diams_list.append(diam)
                centroids_list.append(pts.mean(axis=0))

    n_total = len(flat_meta)
    if n_total < 3:
        return surviving_by_nc

    keep = np.ones((n_total,), dtype=bool)
    areas = np.asarray(areas_list, dtype=np.float64)
    normals = np.asarray(normals_list, dtype=np.float64)
    centroids = np.asarray(centroids_list, dtype=np.float64)

    vert_to_faces: dict[int, list[int]] = {}
    for fid, c_tup in enumerate(corners_list):
        for v in c_tup:
            vert_to_faces.setdefault(v, []).append(fid)

    order = np.argsort(-areas)
    for fc_raw in order:
        fc = int(fc_raw)
        if not keep[fc]:
            continue
        area_c = float(areas[fc])
        hc = diams_list[fc]
        if area_c <= 0.0 or hc <= 0.0:
            continue
        c_corners = corners_list[fc]
        n_c = normals[fc]

        seed_candidates = [
            f
            for f in vert_to_faces.get(c_corners[0], ())
            if f != fc
            and keep[f]
            and areas[f] < area_c * (1.0 - 1e-6)
            and float(np.dot(normals[f], n_c)) <= -1.0 + 1e-5
        ]
        if not seed_candidates:
            continue

        nc_len = len(c_corners)
        pts_c = vertices[list(c_corners)]
        x0_c = pts_c[0]
        inward_normals: list[tuple[np.ndarray, np.ndarray, float]] = []
        for m in range(nc_len):
            p_m = pts_c[m]
            e_m = pts_c[(m + 1) % nc_len] - p_m
            em_len = float(np.linalg.norm(e_m))
            in_n = np.cross(n_c, e_m)
            inward_normals.append((p_m, in_n, em_len))

        def _inside_coarse(fid: int) -> bool:
            if abs(float(np.dot(centroids[fid] - x0_c, n_c))) > tol * hc:
                return False
            cent_f = centroids[fid]
            for p_m, in_n, em_len in inward_normals:
                if float(np.dot(cent_f - p_m, in_n)) <= 1e-7 * hc * em_len:
                    return False
            for vf in corners_list[fid]:
                pv = vertices[vf]
                if abs(float(np.dot(pv - x0_c, n_c))) > tol * hc:
                    return False
                for p_m, in_n, em_len in inward_normals:
                    if float(np.dot(pv - p_m, in_n)) < -tol * hc * em_len:
                        return False
            return True

        valid_seeds = [f for f in seed_candidates if _inside_coarse(f)]
        if not valid_seeds:
            continue

        comp: list[int] = []
        visited: set[int] = set()
        queue: list[int] = list(valid_seeds)
        for s_id in valid_seeds:
            visited.add(s_id)
        while queue:
            cur_f = queue.pop()
            comp.append(cur_f)
            for vf in corners_list[cur_f]:
                for nb_f in vert_to_faces.get(vf, ()):
                    if (
                        nb_f == fc
                        or nb_f in visited
                        or not keep[nb_f]
                        or areas[nb_f] >= area_c * (1.0 - 1e-6)
                        or float(np.dot(normals[nb_f], n_c)) > -1.0 + 1e-5
                    ):
                        continue
                    visited.add(nb_f)
                    if _inside_coarse(nb_f):
                        queue.append(nb_f)

        if len(comp) >= 2:
            covered_verts = {v for f in comp for v in corners_list[f]}
            if all(cv in covered_verts for cv in c_corners):
                area_sum = float(np.sum(areas[comp]))
                if abs(area_sum - area_c) <= 1e-6 * area_c:
                    keep[fc] = False
                    for f in comp:
                        keep[f] = False

    # Also cancel pairs of surviving coplanar coarse TRIANGLE faces (T1, T2) sharing a
    # diagonal edge whose convex macro-quadrilateral union is tiled by opposite-normal
    # fine sub-faces (e.g. 3D mixed TETRAHEDRON + refined HEXAHEDRON interfaces).
    dir_edge_to_tri: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for fid in range(n_total):
        if keep[fid] and len(corners_list[fid]) == 3:
            c_t = corners_list[fid]
            for i_e in range(3):
                dir_edge_to_tri.setdefault(
                    (c_t[i_e], c_t[(i_e + 1) % 3]), []
                ).append((fid, i_e))

    macro_pairs: list[tuple[float, int, int, tuple[int, int, int, int], float]] = []
    seen_t_pairs: set[tuple[int, int]] = set()
    for fid1 in range(n_total):
        if not (keep[fid1] and len(corners_list[fid1]) == 3):
            continue
        c1 = corners_list[fid1]
        n1 = normals[fid1]
        for i1 in range(3):
            a_v, b_v = c1[i1], c1[(i1 + 1) % 3]
            for fid2, i2 in dir_edge_to_tri.get((b_v, a_v), ()):
                if fid2 <= fid1 or not keep[fid2]:
                    continue
                pair_key = (fid1, fid2)
                if pair_key in seen_t_pairs:
                    continue
                seen_t_pairs.add(pair_key)
                if float(np.dot(n1, normals[fid2])) < 1.0 - 1e-5:
                    continue
                c2 = corners_list[fid2]
                q0 = b_v
                q1 = c1[(i1 + 2) % 3]
                q2 = a_v
                q3 = c2[(i2 + 2) % 3]
                if len({q0, q1, q2, q3}) != 4:
                    continue
                q_tup = (q0, q1, q2, q3)
                pts_q = vertices[list(q_tup)]
                hq = float(
                    max(
                        np.linalg.norm(pts_q[2] - pts_q[0]),
                        np.linalg.norm(pts_q[3] - pts_q[1]),
                    )
                )
                area_m = float(areas[fid1] + areas[fid2])
                if hq <= 0.0 or area_m <= 0.0:
                    continue
                if abs(float(np.dot(pts_q[3] - pts_q[0], n1))) > tol * hq:
                    continue
                is_convex = True
                for m in range(4):
                    e_prev = pts_q[m] - pts_q[(m - 1) % 4]
                    e_next = pts_q[(m + 1) % 4] - pts_q[m]
                    if float(np.dot(np.cross(e_prev, e_next), n1)) <= 1e-6 * area_m:
                        is_convex = False
                        break
                if is_convex:
                    macro_pairs.append((area_m, fid1, fid2, q_tup, hq))

    macro_pairs.sort(key=lambda item: -item[0])
    for area_m, fid1, fid2, q_corners, hq in macro_pairs:
        if not (keep[fid1] and keep[fid2]):
            continue
        n_m = normals[fid1]
        pts_q = vertices[list(q_corners)]
        x0_q = pts_q[0]
        inward_q: list[tuple[np.ndarray, np.ndarray, float]] = []
        for m in range(4):
            p_m = pts_q[m]
            e_m = pts_q[(m + 1) % 4] - p_m
            em_len = float(np.linalg.norm(e_m))
            inward_q.append((p_m, np.cross(n_m, e_m), em_len))

        def _inside_macro_quad(fid: int) -> bool:
            if abs(float(np.dot(centroids[fid] - x0_q, n_m))) > tol * hq:
                return False
            cent_f = centroids[fid]
            for p_m, in_n, em_len in inward_q:
                if float(np.dot(cent_f - p_m, in_n)) <= 1e-7 * hq * em_len:
                    return False
            for vf in corners_list[fid]:
                pv = vertices[vf]
                if abs(float(np.dot(pv - x0_q, n_m))) > tol * hq:
                    return False
                for p_m, in_n, em_len in inward_q:
                    if float(np.dot(pv - p_m, in_n)) < -tol * hq * em_len:
                        return False
            return True

        seeds_q = [
            f
            for f in vert_to_faces.get(q_corners[0], ())
            if f not in (fid1, fid2)
            and keep[f]
            and areas[f] < area_m * (1.0 - 1e-6)
            and float(np.dot(normals[f], n_m)) <= -1.0 + 1e-5
            and _inside_macro_quad(f)
        ]
        if not seeds_q:
            continue

        comp_q: list[int] = []
        visited_q: set[int] = set(seeds_q)
        queue_q: list[int] = list(seeds_q)
        while queue_q:
            cur_f = queue_q.pop()
            comp_q.append(cur_f)
            for vf in corners_list[cur_f]:
                for nb_f in vert_to_faces.get(vf, ()):
                    if (
                        nb_f in (fid1, fid2)
                        or nb_f in visited_q
                        or not keep[nb_f]
                        or areas[nb_f] >= area_m * (1.0 - 1e-6)
                        or float(np.dot(normals[nb_f], n_m)) > -1.0 + 1e-5
                    ):
                        continue
                    visited_q.add(nb_f)
                    if _inside_macro_quad(nb_f):
                        queue_q.append(nb_f)

        if len(comp_q) >= 2:
            cov_q = {v for f in comp_q for v in corners_list[f]}
            if all(cv in cov_q for cv in q_corners):
                area_sum_q = float(np.sum(areas[comp_q]))
                if abs(area_sum_q - area_m) <= 1e-6 * area_m:
                    keep[fid1] = False
                    keep[fid2] = False
                    for f in comp_q:
                        keep[f] = False

    if np.all(keep):
        return surviving_by_nc

    keep_masks: dict[int, list[np.ndarray]] = {
        nc: [np.ones((arr.shape[0],), dtype=bool) for _, _, arr in entries]
        for nc, entries in surviving_by_nc.items()
    }
    for fid in range(n_total):
        if not keep[fid]:
            nc, e_i, r_i = flat_meta[fid]
            keep_masks[nc][e_i][r_i] = False

    out_dict: dict[int, list[tuple[CellType | None, int, np.ndarray]]] = {}
    for nc, entries in surviving_by_nc.items():
        new_e = [
            (fct, deg, arr[km])
            for (fct, deg, arr), km in zip(entries, keep_masks[nc])
            if np.any(km)
        ]
        if new_e:
            out_dict[nc] = new_e
    return out_dict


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
            allowed_ft = {
                b.cell_type.facet_cell_type
                for b in cell_blocks_tuple
                if b.cell_type.facet_cell_type is not None
            }
            fct, fdeg = _infer_facet_type_and_degree(
                td,
                int(f_conn_arr.shape[1]),
                default_degree=default_deg,
                allowed_facet_types=allowed_ft or None,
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

        if self._topological_dim == 2 and 2 in surviving_by_nc:
            surviving_by_nc[2] = _cancel_nonconforming_facets_2d(
                self._vertices, surviving_by_nc[2]
            )
        elif self._topological_dim == 3 and surviving_by_nc:
            surviving_by_nc = _cancel_nonconforming_facets_3d(
                self._vertices, surviving_by_nc
            )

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
    # Arbitrary-degree elevation, mixed-p, & uniform refinement
    # ------------------------------------------------------------------

    def _to_linear_skeleton(self) -> Mesh:
        """Extract compact degree-1 corner skeleton preserving cell order and tags."""
        if all(b.degree == 1 for b in self._cell_blocks) and all(
            fb.degree == 1 for fb in self._facet_blocks
        ):
            return self
        corner_arrays = [
            b.cells[:, : b.cell_type.n_vertices] for b in self._cell_blocks
        ]
        non_empty = [ca.ravel() for ca in corner_arrays if ca.size > 0]
        used = (
            np.unique(np.concatenate(non_empty))
            if non_empty
            else np.empty((0,), dtype=np.int32)
        )
        lin_blocks = [
            CellBlock(
                cell_type=b.cell_type,
                degree=1,
                cells=np.searchsorted(used, ca).astype(np.int32),
                cell_tags=None if b.cell_tags is None else b.cell_tags.copy(),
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
        return Mesh.from_blocks(
            vertices=self._vertices[used].copy(),
            cell_blocks=lin_blocks,
            region_names=dict(self._region_names),
            facet_blocks=lin_fblocks or None,
            boundary_names=dict(self._boundary_names),
        )

    def _elevate_tagged_facets(
        self,
        skel_facet_blocks: tuple[FacetBlock, ...],
        new_blocks: Sequence[CellBlock],
    ) -> list[FacetBlock]:
        """Elevate linear tagged ``skel_facet_blocks`` to match ``new_blocks`` cell degrees."""
        if not skel_facet_blocks:
            return []
        # Map (fct, sorted_corners) -> (degree, elevated_row); if shared across mixed-p, prefer min degree.
        facet_lookup: dict[
            tuple[CellType | None, tuple[int, ...]], tuple[int, np.ndarray]
        ] = {}
        for nb in new_blocks:
            ref = get_reference_element(nb.cell_type, nb.degree)
            floc = np.asarray(ref.facet_local_nodes, dtype=np.intp)
            fct = nb.cell_type.facet_cell_type
            n_fc = 1 if fct is None else fct.n_vertices
            if nb.n_cells == 0:
                continue
            all_f = nb.cells[:, floc].reshape(-1, floc.shape[1])
            for row in all_f:
                key = (fct, tuple(sorted(int(v) for v in row[:n_fc])))
                prev = facet_lookup.get(key)
                if prev is None or nb.degree < prev[0]:
                    facet_lookup[key] = (nb.degree, row)

        grouped: dict[tuple[CellType | None, int], tuple[list[np.ndarray], list[int] | None]] = {}
        has_any_tags = any(fb.tags is not None for fb in skel_facet_blocks)
        for fb in skel_facet_blocks:
            n_fc = 1 if fb.cell_type is None else fb.cell_type.n_vertices
            for r_idx in range(fb.facets.shape[0]):
                row = fb.facets[r_idx]
                key = (fb.cell_type, tuple(sorted(int(v) for v in row[:n_fc])))
                hit = facet_lookup.get(key)
                if hit is None:
                    continue
                fdeg, erow = hit
                gkey = (fb.cell_type, fdeg)
                if gkey not in grouped:
                    grouped[gkey] = ([], [] if has_any_tags else None)
                grouped[gkey][0].append(erow)
                if has_any_tags:
                    assert grouped[gkey][1] is not None
                    tid = -1 if fb.tags is None else int(fb.tags[r_idx])
                    grouped[gkey][1].append(tid)

        out: list[FacetBlock] = []
        for (fct, fdeg), (rows, tids) in grouped.items():
            n_fn = 1 if fct is None else get_reference_element(fct, fdeg).n_nodes
            f_arr = (
                np.asarray(rows, dtype=np.int32)
                if rows
                else np.empty((0, n_fn), dtype=np.int32)
            )
            t_arr = (
                None
                if tids is None
                else np.asarray(tids, dtype=np.int32)
            )
            out.append(FacetBlock(cell_type=fct, degree=fdeg, facets=f_arr, tags=t_arr))
        return out

    def with_cell_degrees(
        self, degrees: int | Sequence[int] | np.ndarray
    ) -> Mesh:
        """Return a new :class:`Mesh` with each cell elevated/coarsened to ``degrees``.

        Conforming neighbors sharing an edge or 3D face with **equal** degree
        share identical orientation-permuted global interior node IDs; neighbors
        with **different** degrees allocate degree-specific entity interior nodes
        coupled by ``build_hp_constraints``.
        """
        if isinstance(degrees, (int, np.integer)) and not isinstance(degrees, bool):
            deg_int = int(degrees)
            if deg_int < 1:
                raise ValueError(f"Polynomial degree must be >= 1, got {degrees}.")
            deg_arr = np.full((self.n_cells,), deg_int, dtype=np.int32)
        else:
            deg_arr = np.asarray(degrees, dtype=np.int32).ravel()
            if deg_arr.shape != (self.n_cells,):
                raise ValueError(
                    f"degrees must have shape ({self.n_cells},), got {deg_arr.shape}."
                )
            if deg_arr.size > 0 and int(deg_arr.min()) < 1:
                raise ValueError(
                    f"All cell polynomial degrees must be >= 1, got min={int(deg_arr.min())}."
                )

        skel = self._to_linear_skeleton()
        if np.all(deg_arr == 1):
            return skel
        if np.all(deg_arr == 2):
            return skel._elevate_linear_to_quadratic()

        V0 = skel.vertices
        dim = skel.dim
        vert_chunks: list[np.ndarray] = [V0]
        offset = int(V0.shape[0])

        def _alloc(coords_2d: np.ndarray) -> np.ndarray:
            nonlocal offset
            k = int(coords_2d.shape[0])
            if k == 0:
                return np.empty((0,), dtype=np.int32)
            vert_chunks.append(np.asarray(coords_2d, dtype=np.float64))
            ids = np.arange(offset, offset + k, dtype=np.int32)
            offset += k
            return ids

        gll_cache: dict[int, np.ndarray] = {}

        def _get_g(p: int) -> np.ndarray:
            g = gll_cache.get(p)
            if g is None:
                g = _gll_weights_01(p)
                gll_cache[p] = g
            return g

        # Canonical caches keyed by (degree, canonical_corners...)
        edge_cache: dict[tuple[int, int, int], np.ndarray] = {}
        tri_face_cache: dict[tuple[int, int, int, int], dict[tuple[int, int, int], int]] = {}
        quad_face_cache: dict[tuple[int, int, int, int, int], np.ndarray] = {}
        tet_p2_edges: dict[tuple[int, int], int] = {}

        def _get_edge_nodes(p: int, v0: int, v1: int) -> np.ndarray:
            if p <= 1:
                return np.empty((0,), dtype=np.int32)
            u0, u1 = (v0, v1) if v0 < v1 else (v1, v0)
            ekey = (p, u0, u1)
            canon = edge_cache.get(ekey)
            if canon is None:
                g_int = _get_g(p)[1:-1]
                coords = (
                    (1.0 - g_int)[:, None] * V0[u0][None, :]
                    + g_int[:, None] * V0[u1][None, :]
                )
                canon = _alloc(coords)
                edge_cache[ekey] = canon
            return canon if v0 < v1 else canon[::-1]

        # Pre-populate tet_p2_edges if both TET(p=2) and HEX(p=2) exist.
        has_hex_p2 = False
        g_cursor = 0
        for blk in skel.cell_blocks:
            b_degs = deg_arr[g_cursor : g_cursor + blk.n_cells]
            if blk.cell_type == CellType.HEXAHEDRON and np.any(b_degs == 2):
                has_hex_p2 = True
            g_cursor += blk.n_cells

        if has_hex_p2:
            g_cursor = 0
            for blk in skel.cell_blocks:
                b_degs = deg_arr[g_cursor : g_cursor + blk.n_cells]
                if blk.cell_type == CellType.TETRAHEDRON:
                    for e_loc in np.flatnonzero(b_degs == 2):
                        c_row = blk.cells[int(e_loc)]
                        for a_i, b_i in _CELL_EDGE_PAIRS[CellType.TETRAHEDRON]:
                            va, vb = int(c_row[a_i]), int(c_row[b_i])
                            en = _get_edge_nodes(2, va, vb)
                            u0, u1 = (va, vb) if va < vb else (vb, va)
                            tet_p2_edges[(u0, u1)] = int(en[0])
                g_cursor += blk.n_cells

        def _get_tri_face_nodes(p: int, c0: int, c1: int, c2: int) -> list[int]:
            if p <= 2:
                return []
            u0, u1, u2 = sorted((c0, c1, c2))
            u_tup = (u0, u1, u2)
            fkey = (p, u0, u1, u2)
            fmap = tri_face_cache.get(fkey)
            if fmap is None:
                g = _get_g(p)
                pts_list: list[np.ndarray] = []
                mi_keys: list[tuple[int, int, int]] = []
                for I1 in range(1, p - 1):
                    for I2 in range(1, p - I1):
                        I0 = p - I1 - I2
                        w0, w1, w2 = g[I0], g[I1], g[I2]
                        pts_list.append(
                            (w0 * V0[u0] + w1 * V0[u1] + w2 * V0[u2]) / (w0 + w1 + w2)
                        )
                        mi_keys.append((I0, I1, I2))
                ids = _alloc(np.asarray(pts_list, dtype=np.float64))
                fmap = {mk: int(nid) for mk, nid in zip(mi_keys, ids)}
                tri_face_cache[fkey] = fmap

            pos0 = u_tup.index(c0)
            pos1 = u_tup.index(c1)
            pos2 = u_tup.index(c2)
            out_ids: list[int] = []
            for j1 in range(1, p - 1):
                for j2 in range(1, p - j1):
                    j0 = p - j1 - j2
                    I_arr = [0, 0, 0]
                    I_arr[pos0] = j0
                    I_arr[pos1] = j1
                    I_arr[pos2] = j2
                    out_ids.append(fmap[(I_arr[0], I_arr[1], I_arr[2])])
            return out_ids

        def _get_quad_face_nodes(
            p: int, c0: int, c1: int, c2: int, c3: int
        ) -> np.ndarray:
            if p <= 1:
                return np.empty((0,), dtype=np.int32)
            canon_c = _canonical_quad_corners(c0, c1, c2, c3)
            q0, q1, q2, q3 = canon_c
            qkey = (p, q0, q1, q2, q3)
            cgrid = quad_face_cache.get(qkey)
            if cgrid is None:
                if p == 2 and tet_p2_edges:
                    d1 = (q0, q2) if q0 < q2 else (q2, q0)
                    d2 = (q1, q3) if q1 < q3 else (q3, q1)
                    if d1 in tet_p2_edges:
                        cgrid = np.array([[tet_p2_edges[d1]]], dtype=np.int32)
                    elif d2 in tet_p2_edges:
                        cgrid = np.array([[tet_p2_edges[d2]]], dtype=np.int32)
                if cgrid is None:
                    g_int = _get_g(p)[1:-1]
                    m = p - 1
                    pts_list = []
                    for a in range(m):
                        ga = g_int[a]
                        for b in range(m):
                            gb = g_int[b]
                            pts_list.append(
                                (1.0 - ga) * (1.0 - gb) * V0[q0]
                                + ga * (1.0 - gb) * V0[q1]
                                + ga * gb * V0[q2]
                                + (1.0 - ga) * gb * V0[q3]
                            )
                    ids = _alloc(np.asarray(pts_list, dtype=np.float64))
                    cgrid = ids.reshape(m, m)
                quad_face_cache[qkey] = cgrid
            return _map_quad_face_interior_from_canonical(
                cgrid, canon_c, (c0, c1, c2, c3)
            )

        block_Accumulator: dict[
            tuple[CellType, int], tuple[list[np.ndarray], list[int] | None]
        ] = {}
        has_tags = skel.cell_tags is not None
        tet_faces = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2))

        g_cursor = 0
        for blk in skel.cell_blocks:
            ct = blk.cell_type
            epairs = _CELL_EDGE_PAIRS[ct]
            for e_loc in range(blk.n_cells):
                p = int(deg_arr[g_cursor])
                c_row = blk.cells[e_loc]
                tag_val = (
                    int(blk.cell_tags[e_loc]) if blk.cell_tags is not None else -1
                )
                g_cursor += 1

                if p == 1:
                    elev_row = c_row.astype(np.int32)
                else:
                    parts_row: list[np.ndarray] = [c_row.astype(np.int32)]
                    for a_i, b_i in epairs:
                        parts_row.append(
                            _get_edge_nodes(p, int(c_row[a_i]), int(c_row[b_i]))
                        )

                    if ct == CellType.INTERVAL:
                        pass
                    elif ct == CellType.TRIANGLE:
                        if p >= 3:
                            g = _get_g(p)
                            v0, v1, v2 = V0[int(c_row[0])], V0[int(c_row[1])], V0[int(c_row[2])]
                            int_pts = []
                            for i1 in range(1, p - 1):
                                for i2 in range(1, p - i1):
                                    i0 = p - i1 - i2
                                    w0, w1, w2 = g[i0], g[i1], g[i2]
                                    int_pts.append(
                                        (w0 * v0 + w1 * v1 + w2 * v2) / (w0 + w1 + w2)
                                    )
                            parts_row.append(_alloc(np.asarray(int_pts, dtype=np.float64)))
                    elif ct == CellType.QUAD:
                        g_int = _get_g(p)[1:-1]
                        v0, v1, v2, v3 = (
                            V0[int(c_row[0])],
                            V0[int(c_row[1])],
                            V0[int(c_row[2])],
                            V0[int(c_row[3])],
                        )
                        int_pts = []
                        for a in range(p - 1):
                            ga = g_int[a]
                            for b in range(p - 1):
                                gb = g_int[b]
                                int_pts.append(
                                    (1.0 - ga) * (1.0 - gb) * v0
                                    + ga * (1.0 - gb) * v1
                                    + ga * gb * v2
                                    + (1.0 - ga) * gb * v3
                                )
                        parts_row.append(_alloc(np.asarray(int_pts, dtype=np.float64)))
                    elif ct == CellType.TETRAHEDRON:
                        if p >= 3:
                            for f0, f1, f2 in tet_faces:
                                fn = _get_tri_face_nodes(
                                    p,
                                    int(c_row[f0]),
                                    int(c_row[f1]),
                                    int(c_row[f2]),
                                )
                                parts_row.append(np.asarray(fn, dtype=np.int32))
                        if p >= 4:
                            g = _get_g(p)
                            v0, v1, v2, v3 = (
                                V0[int(c_row[0])],
                                V0[int(c_row[1])],
                                V0[int(c_row[2])],
                                V0[int(c_row[3])],
                            )
                            int_pts = []
                            for i1 in range(1, p - 2):
                                for i2 in range(1, p - 1 - i1):
                                    for i3 in range(1, p - i1 - i2):
                                        i0 = p - i1 - i2 - i3
                                        w0, w1, w2, w3 = g[i0], g[i1], g[i2], g[i3]
                                        int_pts.append(
                                            (w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3)
                                            / (w0 + w1 + w2 + w3)
                                        )
                            parts_row.append(_alloc(np.asarray(int_pts, dtype=np.float64)))
                    elif ct == CellType.HEXAHEDRON:
                        for fq0, fq1, fq2, fq3 in _HEX_FACE_QUADS:
                            parts_row.append(
                                _get_quad_face_nodes(
                                    p,
                                    int(c_row[fq0]),
                                    int(c_row[fq1]),
                                    int(c_row[fq2]),
                                    int(c_row[fq3]),
                                )
                            )
                        g_int = _get_g(p)[1:-1]
                        vc = [V0[int(c_row[m])] for m in range(8)]
                        int_pts = []
                        for ix_i in range(p - 1):
                            gx = g_int[ix_i]
                            for iy_i in range(p - 1):
                                gy = g_int[iy_i]
                                bot = (
                                    (1.0 - gx) * (1.0 - gy) * vc[0]
                                    + gx * (1.0 - gy) * vc[1]
                                    + gx * gy * vc[2]
                                    + (1.0 - gx) * gy * vc[3]
                                )
                                top = (
                                    (1.0 - gx) * (1.0 - gy) * vc[4]
                                    + gx * (1.0 - gy) * vc[5]
                                    + gx * gy * vc[6]
                                    + (1.0 - gx) * gy * vc[7]
                                )
                                for iz_i in range(p - 1):
                                    gz = g_int[iz_i]
                                    int_pts.append((1.0 - gz) * bot + gz * top)
                        parts_row.append(_alloc(np.asarray(int_pts, dtype=np.float64)))
                    else:
                        raise ValueError(f"Unsupported cell type: {ct}.")

                    elev_row = np.concatenate(parts_row).astype(np.int32)

                bkey = (ct, p)
                if bkey not in block_Accumulator:
                    block_Accumulator[bkey] = ([], [] if has_tags else None)
                block_Accumulator[bkey][0].append(elev_row)
                if has_tags:
                    assert block_Accumulator[bkey][1] is not None
                    block_Accumulator[bkey][1].append(tag_val)

        new_blocks: list[CellBlock] = []
        for (ct, p), (rows, tlist) in block_Accumulator.items():
            cells_arr = np.vstack(rows).astype(np.int32)
            tags_arr = None if tlist is None else np.asarray(tlist, dtype=np.int32)
            new_blocks.append(
                CellBlock(cell_type=ct, degree=p, cells=cells_arr, cell_tags=tags_arr)
            )

        # Preserve empty blocks if skel had 0 cells
        if not new_blocks:
            for blk in skel.cell_blocks:
                new_blocks.append(blk)

        new_fblocks = self._elevate_tagged_facets(skel.facet_blocks, new_blocks)
        all_verts = (
            np.vstack(vert_chunks)
            if len(vert_chunks) > 1
            else vert_chunks[0].copy()
        )
        return Mesh.from_blocks(
            vertices=all_verts.reshape(-1, dim),
            cell_blocks=new_blocks,
            region_names=dict(self._region_names),
            facet_blocks=new_fblocks or None,
            boundary_names=dict(self._boundary_names),
        )

    def to_degree(self, degree: int) -> Mesh:
        """Elevate or coarsen all cells of the mesh to uniform polynomial ``degree >= 1``."""
        if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or int(degree) < 1:
            raise ValueError(f"Polynomial degree must be an integer >= 1, got {degree}.")
        deg = int(degree)
        cur_degrees = {b.degree for b in self._cell_blocks}
        if cur_degrees == {deg}:
            return self
        if deg == 2 and cur_degrees == {1}:
            return self._elevate_linear_to_quadratic()
        skel = self._to_linear_skeleton()
        if deg == 1:
            return skel
        if deg == 2:
            return skel._elevate_linear_to_quadratic()
        return skel.with_cell_degrees(deg)

    def to_quadratic(self) -> Mesh:
        """Elevate a linear (``degree=1``) single-shape or mixed mesh to quadratic (``degree=2``)."""
        degrees = {b.degree for b in self._cell_blocks}
        if degrees == {2}:
            return self
        if degrees != {1}:
            raise ValueError(
                f"Cannot elevate mesh with block degrees {sorted(degrees)} to quadratic; "
                f"expected all blocks to have degree=1."
            )
        return self._elevate_linear_to_quadratic()

    def _elevate_linear_to_quadratic(self) -> Mesh:
        """Fast vectorized ``degree=1 -> degree=2`` elevation preserving exact node ordering."""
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
            if (
                blk.cell_type != CellType.TETRAHEDRON
                and blk.cell_type not in _REFINE_SUBCELLS
            ):
                raise NotImplementedError(
                    f"Uniform refinement is not implemented for {blk.cell_type.value}."
                )

        degrees = {b.degree for b in self._cell_blocks}
        if len(degrees) != 1:
            raise ValueError(
                f"Cannot refine mesh with mixed polynomial degrees {sorted(degrees)}."
            )
        target_deg = next(iter(degrees))
        if target_deg >= 2:
            linear_mesh = self._to_linear_skeleton()
            return linear_mesh.refine(times).to_degree(target_deg)

        mesh = self
        for _ in range(times):
            q2 = mesh.to_quadratic()
            new_blocks: list[CellBlock] = []
            for b2 in q2.cell_blocks:
                if b2.cell_type == CellType.TETRAHEDRON:
                    n_sub = 8
                    if b2.n_cells == 0:
                        new_cells = np.empty((0, 4), dtype=np.int32)
                    else:
                        v = q2.vertices
                        c = b2.cells
                        d_57 = np.sum((v[c[:, 5]] - v[c[:, 7]]) ** 2, axis=1)
                        d_49 = np.sum((v[c[:, 4]] - v[c[:, 9]]) ** 2, axis=1)
                        d_68 = np.sum((v[c[:, 6]] - v[c[:, 8]]) ** 2, axis=1)
                        d_min = np.minimum(d_57, np.minimum(d_49, d_68))
                        tol_d = 1e-12 * np.maximum(d_min, 1e-30)
                        choice = np.where(
                            d_57 <= d_min + tol_d,
                            0,
                            np.where(d_49 <= d_min + tol_d, 1, 2),
                        )
                        sub_tables = _TET_SUBCELL_TABLES[choice]  # (E, 8, 4)
                        new_cells = np.take_along_axis(
                            c[:, None, :], sub_tables, axis=2
                        ).reshape(-1, 4).astype(np.int32)
                else:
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


def _validate_degree(degree: int) -> int:
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or int(degree) < 1:
        raise ValueError(f"Polynomial degree must be an integer >= 1, got {degree}.")
    return int(degree)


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
    deg = _validate_degree(degree)

    verts = np.linspace(float(x0), float(x1), nx + 1, dtype=np.float64)[:, None]
    idx = np.arange(nx, dtype=np.int32)
    cells = np.column_stack([idx, idx + 1])
    mesh = Mesh(vertices=verts, cells=cells, cell_type=CellType.INTERVAL, degree=1)
    return mesh.to_degree(deg) if deg > 1 else mesh


def rectangle_quad(
    nx: int,
    ny: int,
    bounds: Sequence[tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0)),
    degree: int = 1,
) -> Mesh:
    """Create a positively oriented structured 2D quadrilateral mesh."""
    _validate_positive_ints(nx, ny)
    (x0, x1), (y0, y1) = _validate_bounds(bounds, 2)
    deg = _validate_degree(degree)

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
    return mesh.to_degree(deg) if deg > 1 else mesh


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
    deg = _validate_degree(degree)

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
    return mesh.to_degree(deg) if deg > 1 else mesh


unit_square_tri = rectangle_tri


def rectangle_mixed_tri_quad(
    nx: int,
    ny: int,
    bounds: Sequence[tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0)),
    degree: int = 1,
    split_x: int | float | None = None,
) -> Mesh:
    """Create a conforming 2D mixed mesh with ``QUAD`` on the left and ``TRIANGLE`` on the right."""
    _validate_positive_ints(nx, ny)
    (x0, x1), (y0, y1) = _validate_bounds(bounds, 2)
    deg = _validate_degree(degree)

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
    return mesh.to_degree(deg) if deg > 1 else mesh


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
    deg = _validate_degree(degree)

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
    cells = np.column_stack([n000, n100, n110, n010, n001, n101, n111, n011])

    mesh = Mesh(vertices=verts, cells=cells, cell_type=CellType.HEXAHEDRON, degree=1)
    return mesh.to_degree(deg) if deg > 1 else mesh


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
    deg = _validate_degree(degree)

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

    tets = np.stack(
        [
            np.column_stack([n000, n100, n110, n111]),
            np.column_stack([n000, n010, n011, n111]),
            np.column_stack([n000, n001, n101, n111]),
            np.column_stack([n000, n100, n111, n101]),
            np.column_stack([n000, n010, n111, n110]),
            np.column_stack([n000, n001, t_n111 := n111, n011]),
        ],
        axis=1,
    ).reshape(-1, 4)

    mesh = Mesh(vertices=verts, cells=tets, cell_type=CellType.TETRAHEDRON, degree=1)
    return mesh.to_degree(deg) if deg > 1 else mesh


unit_cube_tet = box_tet


def box_mixed_tet_hex(
    nx: int,
    ny: int,
    nz: int,
    bounds: Sequence[tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
    degree: int = 1,
    split_x: int | float | None = None,
) -> Mesh:
    """Create a 3D mixed mesh with ``HEXAHEDRON`` on the left x-slab and 6-tet ``TETRAHEDRON`` on the right."""
    _validate_positive_ints(nx, ny, nz)
    (x0, x1), (y0, y1), (z0, z1) = _validate_bounds(bounds, 3)
    deg = _validate_degree(degree)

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
    return mesh.to_degree(deg) if deg > 1 else mesh
