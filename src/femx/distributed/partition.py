"""First-principles pure-NumPy mesh partitioner, pre-decomposed subdomains, and distributed topology queries."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np
from scipy.spatial import cKDTree

from ..fem.bcs import PeriodicBC
from ..mesh.mesh import (
    CellBlock,
    FacetBlock,
    Mesh,
    _cancel_nonconforming_facets_2d,
    _cancel_nonconforming_facets_3d,
)
from ..reference.elements import CellType, get_reference_element

PartitionMethod = Literal["graph", "inertial", "rcb", "greedy"]
_VALID_PARTITION_METHODS: tuple[str, ...] = ("graph", "inertial", "rcb", "greedy")


# ---------------------------------------------------------------------------
# Collective Python-object helper using only Communicator.bcast_pyobj
# ---------------------------------------------------------------------------


def _allgather_pyobj(comm: Any, obj: Any) -> list[Any]:
    """Gather a Python object from every rank using ``comm.bcast_pyobj``."""
    size = int(comm.size)
    if size == 1:
        return [obj]
    my_rank = int(comm.rank)
    return [
        comm.bcast_pyobj(obj if my_rank == r else None, root=r)
        for r in range(size)
    ]


# ---------------------------------------------------------------------------
# Contribution vertex extraction helper
# ---------------------------------------------------------------------------


def _extract_contribution_vertex_groups(
    mesh: Mesh,
    contributions: Sequence[Any],
) -> list[np.ndarray]:
    """Extract ``(E_c, K_c)`` global vertex connectivity arrays from ``contributions``."""
    n_verts = mesh.n_vertices
    if n_verts == 0 or not contributions:
        return []

    expanded_contribs: list[Any] = []
    for c in contributions:
        if c is None:
            continue
        if hasattr(c, "to_batch_contributions"):
            expanded_contribs.extend(c.to_batch_contributions())
        else:
            expanded_contribs.append(c)

    groups: list[np.ndarray] = []
    for c in expanded_contribs:
        if c is None:
            continue
        if hasattr(c, "interface_cells"):
            ic = np.asarray(c.interface_cells, dtype=np.int32)
            if ic.ndim == 2 and ic.size > 0:
                groups.append(ic)
            continue
        c_batch = getattr(c, "batch", None)
        if c_batch is not None and hasattr(c_batch, "cells_np"):
            bc = np.asarray(c_batch.cells_np, dtype=np.int32)
            if bc.ndim == 2 and bc.size > 0:
                groups.append(bc)
            continue
        if hasattr(c, "cells_np"):
            cn = np.asarray(c.cells_np, dtype=np.int32)
            if cn.ndim == 2 and cn.size > 0:
                groups.append(cn)
            continue
        if hasattr(c, "elem_dofs_np"):
            edofs = np.asarray(c.elem_dofs_np, dtype=np.int64)
            if edofs.ndim != 2 or edofs.size == 0:
                continue
            max_dof = int(edofs.max())
            if hasattr(c, "n_components") and int(c.n_components) >= 1 and max_dof < n_verts * int(c.n_components):
                u_stride = int(c.n_components)
            elif hasattr(c, "dim") and int(c.dim) >= 1 and max_dof < n_verts * int(c.dim):
                u_stride = int(c.dim)
            elif max_dof < n_verts:
                u_stride = 1
            else:
                u_stride = (max_dof // n_verts) + 1
            v_arr = (edofs // u_stride).astype(np.int32)
            v_arr = np.clip(v_arr, 0, n_verts - 1)
            groups.append(v_arr)
    return groups


def _discover_nonconforming_dual_edges(
    mesh: Mesh,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Discover parent-vs-child non-conforming cell pairs (including 0-shared-corner sub-cells)."""
    td = mesh.topological_dim
    if td not in (2, 3) or mesh.n_cells <= 1:
        e = np.empty((0,), dtype=np.int32)
        return e, e, e

    verts = mesh.vertices
    by_nc: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
    for b_idx, blk in enumerate(mesh.cell_blocks):
        if blk.n_cells == 0:
            continue
        off = mesh.block_offsets[b_idx]
        ref = get_reference_element(blk.cell_type, blk.degree)
        floc = ref.facet_local_nodes
        fct = blk.cell_type.facet_cell_type
        n_fc = 1 if fct is None else fct.n_vertices
        lst = by_nc.setdefault(n_fc, [])
        cells = blk.cells
        for e_loc in range(blk.n_cells):
            row = cells[e_loc]
            g_cid = off + e_loc
            for ln in floc:
                lst.append((g_cid, tuple(int(row[ln[i]]) for i in range(n_fc))))

    unmatched: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
    for n_fc, items in by_nc.items():
        grouped: dict[tuple[int, ...], list[tuple[int, tuple[int, ...]]]] = {}
        for cid, corners in items:
            grouped.setdefault(tuple(sorted(corners)), []).append((cid, corners))
        rem = [grp[0] for grp in grouped.values() if len(grp) == 1]
        if rem:
            unmatched[n_fc] = rem

    pair_a: list[int] = []
    pair_b: list[int] = []
    pair_w: list[int] = []

    if td == 2 and len(unmatched.get(2, ())) >= 3:
        rem2 = unmatched[2]
        n_r = len(rem2)
        keep2 = np.ones((n_r,), dtype=bool)
        edges_c = np.asarray([c for _, c in rem2], dtype=np.int32)
        adj_from: dict[int, list[int]] = {}
        for idx_r in range(n_r):
            adj_from.setdefault(int(edges_c[idx_r, 0]), []).append(idx_r)

        vecs = verts[edges_c[:, 1]] - verts[edges_c[:, 0]]
        lens_sq = np.sum(vecs * vecs, axis=1)
        tol2 = 1e-9

        for rc_raw in np.argsort(-lens_sq):
            rc = int(rc_raw)
            if not keep2[rc] or lens_sq[rc] <= 0.0:
                continue
            a = int(edges_c[rc, 0])
            b = int(edges_c[rc, 1])
            if b not in adj_from:
                continue
            xa = verts[a]
            u = vecs[rc]
            h_sq = float(lens_sq[rc])
            dist_tol_sq = (tol2 * math.sqrt(h_sq)) ** 2

            cur = b
            s_cur = 1.0
            path: list[int] = []
            visited_v: set[int] = {b}
            found = False
            while True:
                nxt_edge = -1
                nxt_v = -1
                nxt_s = 0.0
                for er in adj_from.get(cur, ()):
                    if er == rc or not keep2[er]:
                        continue
                    cand_v = int(edges_c[er, 1])
                    if cand_v in visited_v:
                        continue
                    d = verts[cand_v] - xa
                    s = float(np.dot(d, u)) / h_sq
                    if s < -tol2 or s >= s_cur - tol2:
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
                if nxt_v == a and abs(nxt_s) <= tol2 and len(path) >= 2:
                    found = True
                    break
                visited_v.add(nxt_v)
                cur = nxt_v
                s_cur = nxt_s

            if found:
                keep2[rc] = False
                c_coarse = rem2[rc][0]
                for er in path:
                    keep2[er] = False
                    c_fine = rem2[er][0]
                    if c_fine != c_coarse:
                        pair_a.extend((c_coarse, c_fine))
                        pair_b.extend((c_fine, c_coarse))
                        pair_w.extend((4, 4))

    elif td == 3:
        # Remove 3D quad-to-2-tri stitched conforming pairs first
        if 3 in unmatched and 4 in unmatched:
            tri_rem = unmatched[3]
            quad_rem = unmatched[4]
            tri_map: dict[tuple[int, int, int], int] = {
                tuple(sorted(c)): ti  # type: ignore[misc]
                for ti, (_, c) in enumerate(tri_rem)
            }
            tk = np.ones((len(tri_rem),), dtype=bool)
            qk = np.ones((len(quad_rem),), dtype=bool)
            for qi, (qc_id, (c0, c1, c2, c3)) in enumerate(quad_rem):
                for t1k, t2k in (
                    (tuple(sorted((c0, c1, c2))), tuple(sorted((c0, c2, c3)))),
                    (tuple(sorted((c0, c1, c3))), tuple(sorted((c1, c2, c3)))),
                ):
                    i1 = tri_map.get(t1k)  # type: ignore[arg-type]
                    i2 = tri_map.get(t2k)  # type: ignore[arg-type]
                    if i1 is not None and i2 is not None and tk[i1] and tk[i2]:
                        qk[qi] = False
                        tk[i1] = False
                        tk[i2] = False
                        for tc_id in (tri_rem[i1][0], tri_rem[i2][0]):
                            if tc_id != qc_id:
                                pair_a.extend((qc_id, tc_id))
                                pair_b.extend((tc_id, qc_id))
                                pair_w.extend((4, 4))
                        break
            unmatched[3] = [r for r, k in zip(tri_rem, tk) if k]
            unmatched[4] = [r for r, k in zip(quad_rem, qk) if k]

        rem3d = unmatched.get(3, []) + unmatched.get(4, [])
        n_f = len(rem3d)
        if n_f >= 3:
            keep3 = np.ones((n_f,), dtype=bool)
            normals = np.zeros((n_f, 3), dtype=np.float64)
            areas = np.zeros((n_f,), dtype=np.float64)
            diams = np.zeros((n_f,), dtype=np.float64)
            centroids = np.zeros((n_f, 3), dtype=np.float64)
            vert_to_faces: dict[int, list[int]] = {}

            for fid, (_, c_tup) in enumerate(rem3d):
                for v in c_tup:
                    vert_to_faces.setdefault(v, []).append(fid)
                pts = verts[list(c_tup)]
                if len(c_tup) == 3:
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
                wn = float(np.linalg.norm(w))
                if wn > 0.0:
                    normals[fid] = w / wn
                areas[fid] = area
                diams[fid] = diam
                centroids[fid] = pts.mean(axis=0)

            tol3 = 1e-8
            for fc_raw in np.argsort(-areas):
                fc = int(fc_raw)
                if not keep3[fc] or areas[fc] <= 0.0 or diams[fc] <= 0.0:
                    continue
                area_c = float(areas[fc])
                hc = float(diams[fc])
                c_corners = rem3d[fc][1]
                n_c = normals[fc]

                seeds = [
                    f
                    for f in vert_to_faces.get(c_corners[0], ())
                    if f != fc
                    and keep3[f]
                    and areas[f] < area_c * (1.0 - 1e-6)
                    and float(np.dot(normals[f], n_c)) <= -1.0 + 1e-5
                ]
                if not seeds:
                    continue

                nc_len = len(c_corners)
                pts_c = verts[list(c_corners)]
                x0_c = pts_c[0]
                inward = [
                    (
                        pts_c[m],
                        np.cross(n_c, pts_c[(m + 1) % nc_len] - pts_c[m]),
                        float(np.linalg.norm(pts_c[(m + 1) % nc_len] - pts_c[m])),
                    )
                    for m in range(nc_len)
                ]

                def _inside(fid_cand: int) -> bool:
                    if abs(float(np.dot(centroids[fid_cand] - x0_c, n_c))) > tol3 * hc:
                        return False
                    cf = centroids[fid_cand]
                    for pm, in_n, eml in inward:
                        if float(np.dot(cf - pm, in_n)) <= 1e-7 * hc * eml:
                            return False
                    for vf in rem3d[fid_cand][1]:
                        pv = verts[vf]
                        if abs(float(np.dot(pv - x0_c, n_c))) > tol3 * hc:
                            return False
                        for pm, in_n, eml in inward:
                            if float(np.dot(pv - pm, in_n)) < -tol3 * hc * eml:
                                return False
                    return True

                valid_seeds = [f for f in seeds if _inside(f)]
                if not valid_seeds:
                    continue

                comp: list[int] = []
                visited: set[int] = set(valid_seeds)
                queue = list(valid_seeds)
                while queue:
                    cur_f = queue.pop()
                    comp.append(cur_f)
                    for vf in rem3d[cur_f][1]:
                        for nb_f in vert_to_faces.get(vf, ()):
                            if (
                                nb_f == fc
                                or nb_f in visited
                                or not keep3[nb_f]
                                or areas[nb_f] >= area_c * (1.0 - 1e-6)
                                or float(np.dot(normals[nb_f], n_c)) > -1.0 + 1e-5
                            ):
                                continue
                            visited.add(nb_f)
                            if _inside(nb_f):
                                queue.append(nb_f)

                if len(comp) >= 2:
                    cov = {v for f in comp for v in rem3d[f][1]}
                    if all(cv in cov for cv in c_corners):
                        if abs(float(np.sum(areas[comp])) - area_c) <= 1e-5 * area_c:
                            keep3[fc] = False
                            c_coarse = rem3d[fc][0]
                            for f in comp:
                                keep3[f] = False
                                c_fine = rem3d[f][0]
                                if c_fine != c_coarse:
                                    pair_a.extend((c_coarse, c_fine))
                                    pair_b.extend((c_fine, c_coarse))
                                    pair_w.extend((6, 6))

    if not pair_a:
        e = np.empty((0,), dtype=np.int32)
        return e, e, e
    return (
        np.asarray(pair_a, dtype=np.int32),
        np.asarray(pair_b, dtype=np.int32),
        np.asarray(pair_w, dtype=np.int32),
    )


# ---------------------------------------------------------------------------
# First-principles weighted dual graph & pure-NumPy partitioners
# ---------------------------------------------------------------------------


def _build_cell_dual_graph(
    mesh: Mesh,
    contributions: Sequence[Any] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build weighted undirected cell dual CSR graph ``(indptr, indices, weights)``.

    Cells sharing ``k`` corner vertices receive edge weight ``k`` (so shared
    3D faces have weight 3 or 4, shared 2D edges have weight 2, and point-only
    contacts have weight 1). Paired vertices in ``contributions`` (such as split
    cohesive interface faces) inject strong weight-6 coupling edges between their
    incident bulk cells.
    """
    n_cells = mesh.n_cells
    n_verts = mesh.n_vertices
    if n_cells <= 1 or n_verts == 0:
        return (
            np.zeros((n_cells + 1,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
        )

    # 1. Build vertex -> incident cell CSR table from corner vertices of all cell blocks.
    cell_parts: list[np.ndarray] = []
    vert_parts: list[np.ndarray] = []
    for b_idx, blk in enumerate(mesh.cell_blocks):
        if blk.n_cells == 0:
            continue
        off = mesh.block_offsets[b_idx]
        n_c = blk.cell_type.n_vertices
        corners = blk.cells[:, :n_c]
        c_ids = np.repeat(
            np.arange(off, off + blk.n_cells, dtype=np.int32), n_c
        )
        cell_parts.append(c_ids)
        vert_parts.append(corners.ravel().astype(np.int32))

    if not cell_parts:
        return (
            np.zeros((n_cells + 1,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
        )

    inc_cells = np.concatenate(cell_parts)
    inc_verts = np.concatenate(vert_parts)
    order = np.argsort(inc_verts, kind="mergesort")
    v_sorted = inc_verts[order]
    c_sorted = inc_cells[order]

    v_counts = np.bincount(v_sorted, minlength=n_verts).astype(np.int32)
    v_indptr = np.zeros((n_verts + 1,), dtype=np.int32)
    np.cumsum(v_counts, out=v_indptr[1:])

    u_chunks: list[np.ndarray] = []
    v_chunks: list[np.ndarray] = []
    w_chunks: list[np.ndarray] = []

    # Vectorized generation of clique pairs for normal-degree vertices; star-chain for high-degree hubs.
    deg_mask_small = (v_counts >= 2) & (v_counts <= 32)
    for deg in np.unique(v_counts[deg_mask_small]):
        d = int(deg)
        vs = np.flatnonzero(v_counts == d)
        starts = v_indptr[vs]
        # Gather (M, d) cell matrix
        mat = c_sorted[starts[:, None] + np.arange(d, dtype=np.int32)[None, :]]
        ii, jj = np.triu_indices(d, k=1)
        ca = mat[:, ii].ravel()
        cb = mat[:, jj].ravel()
        diff = ca != cb
        if np.any(diff):
            ca_d = ca[diff]
            cb_d = cb[diff]
            u_chunks.append(np.concatenate([ca_d, cb_d]))
            v_chunks.append(np.concatenate([cb_d, ca_d]))
            w_chunks.append(np.ones((2 * ca_d.shape[0],), dtype=np.int32))

    large_vs = np.flatnonzero(v_counts > 32)
    for v_id in large_vs:
        s, e = int(v_indptr[v_id]), int(v_indptr[v_id + 1])
        cs = np.unique(c_sorted[s:e])
        if cs.size >= 2:
            ca_d = cs[:-1]
            cb_d = cs[1:]
            u_chunks.append(np.concatenate([ca_d, cb_d]))
            v_chunks.append(np.concatenate([cb_d, ca_d]))
            w_chunks.append(np.ones((2 * ca_d.shape[0],), dtype=np.int32))

    # 2. Inject strong coupling edges across non-conforming parent-child facets.
    nc_u, nc_v, nc_w = _discover_nonconforming_dual_edges(mesh)
    if nc_u.size > 0:
        u_chunks.append(nc_u)
        v_chunks.append(nc_v)
        w_chunks.append(nc_w)

    # 3. Inject strong coupling edges across paired contribution vertices (e.g. cohesive faces).
    for v_grp in _extract_contribution_vertex_groups(mesh, contributions):
        for e_c in range(v_grp.shape[0]):
            v_row = np.unique(v_grp[e_c])
            inc_list = [
                c_sorted[v_indptr[v] : v_indptr[v + 1]]
                for v in v_row
                if 0 <= int(v) < n_verts and v_indptr[v + 1] > v_indptr[v]
            ]
            if not inc_list:
                continue
            cs = np.unique(np.concatenate(inc_list))
            if cs.size < 2:
                continue
            if cs.size <= 32:
                ii, jj = np.triu_indices(cs.size, k=1)
                ca_d = cs[ii]
                cb_d = cs[jj]
            else:
                ca_d = cs[:-1]
                cb_d = cs[1:]
            u_chunks.append(np.concatenate([ca_d, cb_d]))
            v_chunks.append(np.concatenate([cb_d, ca_d]))
            w_chunks.append(np.full((2 * ca_d.shape[0],), 6, dtype=np.int32))

    if not u_chunks:
        return (
            np.zeros((n_cells + 1,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
        )

    u_all = np.concatenate(u_chunks).astype(np.int64)
    v_all = np.concatenate(v_chunks).astype(np.int64)
    w_all = np.concatenate(w_chunks).astype(np.int32)

    stride = np.int64(n_cells)
    keys = u_all * stride + v_all
    uniq_keys, inv = np.unique(keys, return_inverse=True)
    weights = np.bincount(inv, weights=w_all).astype(np.int32)

    rows = (uniq_keys // stride).astype(np.int32)
    cols = (uniq_keys % stride).astype(np.int32)
    counts = np.bincount(rows, minlength=n_cells).astype(np.int32)
    indptr = np.zeros((n_cells + 1,), dtype=np.int32)
    np.cumsum(counts, out=indptr[1:])
    return indptr, cols, weights


def _principal_inertial_axis(coords: np.ndarray) -> np.ndarray:
    """Compute dominant principal inertia axis of ``(M, D)`` coordinates via pure NumPy."""
    dim = coords.shape[1]
    if coords.shape[0] <= 1 or dim == 1:
        return np.ones((dim,), dtype=np.float64)
    centered = coords - coords.mean(axis=0, keepdims=True)
    cov = centered.T @ centered  # (D, D)
    diag = np.diag(cov)
    max_var = float(np.max(diag))
    if max_var <= 1e-30:
        out = np.zeros((dim,), dtype=np.float64)
        out[0] = 1.0
        return out

    # Power iteration on tiny (2x2 or 3x3) symmetric covariance matrix.
    v = np.zeros((dim,), dtype=np.float64)
    v[int(np.argmax(diag))] = 1.0
    # Add tiny deterministic perturbation so degenerate equal-eigenvalue cases converge cleanly.
    v = v + 1e-6 * np.arange(1, dim + 1, dtype=np.float64)
    v = v / np.sqrt(float(np.dot(v, v)))
    for _ in range(32):
        w = cov @ v
        nrm = float(np.sqrt(np.dot(w, w)))
        if nrm <= 1e-30:
            break
        v_next = w / nrm
        if float(np.max(np.abs(v_next - v))) < 1e-13:
            v = v_next
            break
        v = v_next
    # Canonical sign: first significant component positive.
    sig = np.flatnonzero(np.abs(v) > 1e-10)
    if sig.size > 0 and v[int(sig[0])] < 0.0:
        v = -v
    return v


def _induced_subgraph(
    subset: np.ndarray,
    n_total: int,
    g_indptr: np.ndarray,
    g_indices: np.ndarray,
    g_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract CSR subgraph on ``subset`` mapped to local indices ``0 .. len(subset)-1``."""
    m = int(subset.shape[0])
    g2s = np.full((n_total,), -1, dtype=np.int32)
    g2s[subset] = np.arange(m, dtype=np.int32)

    indptr = np.zeros((m + 1,), dtype=np.int32)
    idx_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    cursor = 0
    for i in range(m):
        u = int(subset[i])
        s, e = int(g_indptr[u]), int(g_indptr[u + 1])
        nbrs_loc = g2s[g_indices[s:e]]
        valid = nbrs_loc >= 0
        if np.any(valid):
            nl = nbrs_loc[valid]
            wl = g_weights[s:e][valid]
            idx_list.append(nl)
            w_list.append(wl)
            cursor += int(nl.shape[0])
        indptr[i + 1] = cursor

    if not idx_list:
        return (
            indptr,
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
        )
    return indptr, np.concatenate(idx_list), np.concatenate(w_list)


def _bfs_component_and_farthest(
    start: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    visited: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Pure-NumPy BFS from ``start`` returning ``(component_nodes_in_bfs_order, last_node)``."""
    m = int(indptr.shape[0] - 1)
    queue = np.empty((m,), dtype=np.int32)
    queue[0] = int(start)
    visited[start] = True
    head = 0
    tail = 1
    while head < tail:
        u = int(queue[head])
        head += 1
        for p in range(int(indptr[u]), int(indptr[u + 1])):
            v = int(indices[p])
            if not visited[v]:
                visited[v] = True
                queue[tail] = v
                tail += 1
    comp = queue[:tail].copy()
    return comp, int(comp[-1])


def _pseudo_peripheral_bfs_order(
    indptr: np.ndarray,
    indices: np.ndarray,
    coords: np.ndarray,
) -> np.ndarray:
    """Order nodes of (possibly disconnected) graph via 2-sweep pseudo-peripheral BFS."""
    m = int(indptr.shape[0] - 1)
    if m <= 1:
        return np.arange(m, dtype=np.int32)

    degrees = np.diff(indptr)
    visited = np.zeros((m,), dtype=bool)
    components: list[np.ndarray] = []

    for seed_cand in range(m):
        if visited[seed_cand]:
            continue
        comp0, _ = _bfs_component_and_farthest(seed_cand, indptr, indices, visited)
        if comp0.shape[0] <= 2:
            components.append(comp0)
            continue
        # Start from minimum-degree node in this component and run 2-sweep BFS for peripheral root.
        min_deg_node = int(comp0[int(np.argmin(degrees[comp0]))])
        tmp_vis = np.zeros((m,), dtype=bool)
        _, far1 = _bfs_component_and_farthest(min_deg_node, indptr, indices, tmp_vis)
        tmp_vis.fill(False)
        comp_bfs, _ = _bfs_component_and_farthest(far1, indptr, indices, tmp_vis)
        components.append(comp_bfs)

    if len(components) == 1:
        return components[0]

    # Order multiple connected components along principal inertial axis so disconnected blocks group spatially.
    axis = _principal_inertial_axis(coords)
    comp_proj = np.array(
        [float(coords[c].mean(axis=0) @ axis) for c in components], dtype=np.float64
    )
    comp_order = np.argsort(comp_proj, kind="mergesort")
    return np.concatenate([components[int(i)] for i in comp_order])


def _cut_weight(
    side: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
) -> int:
    """Compute undirected edge cut weight for 0/1 partition ``side``."""
    total = 0
    m = int(side.shape[0])
    for u in range(m):
        su = int(side[u])
        s, e = int(indptr[u]), int(indptr[u + 1])
        if e > s:
            nbr_s = side[indices[s:e]]
            total += int(np.sum(weights[s:e][nbr_s != su]))
    return total // 2


def _fm_refine_bisection(
    side_in: np.ndarray,
    m_left: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    max_passes: int = 8,
) -> np.ndarray:
    """Fiduccia-Mattheyses boundary refinement maintaining exact ``sum(side == 0) == m_left``."""
    side = side_in.copy()
    m = int(side.shape[0])
    if m <= 2 or indices.size == 0 or m_left <= 0 or m_left >= m:
        return side

    max_moves = min(m, 512)
    for _ in range(max_passes):
        # Compute initial gain[u] = external_weight(u) - internal_weight(u)
        gain = np.zeros((m,), dtype=np.int64)
        ext_deg = np.zeros((m,), dtype=np.int32)
        for u in range(m):
            s, e = int(indptr[u]), int(indptr[u + 1])
            if e == s:
                continue
            su = side[u]
            nbrs = indices[s:e]
            ws = weights[s:e]
            diff = side[nbrs] != su
            ext_w = int(np.sum(ws[diff]))
            int_w = int(np.sum(ws[~diff]))
            gain[u] = ext_w - int_w
            ext_deg[u] = int(np.sum(diff))

        if not np.any(ext_deg > 0):
            break

        locked = np.zeros((m,), dtype=bool)
        cur_side = side.copy()
        cur_left = int(np.sum(cur_side == 0))
        cum_gain = 0
        best_gain = 0
        best_step = 0
        move_nodes: list[int] = []

        # Allow +/- 1 imbalance between paired swaps; record best prefix at exact balance cur_left == m_left.
        for step in range(1, max_moves + 1):
            if cur_left > m_left:
                target_from = 0
            elif cur_left < m_left:
                target_from = 1
            else:
                # Choose whichever side has the higher best boundary candidate.
                cand0 = np.flatnonzero((cur_side == 0) & (~locked) & (ext_deg > 0))
                cand1 = np.flatnonzero((cur_side == 1) & (~locked) & (ext_deg > 0))
                if cand0.size == 0 and cand1.size == 0:
                    break
                if cand0.size == 0:
                    target_from = 1
                elif cand1.size == 0:
                    target_from = 0
                else:
                    g0 = int(np.max(gain[cand0]))
                    g1 = int(np.max(gain[cand1]))
                    target_from = 0 if g0 >= g1 else 1

            cands = np.flatnonzero((cur_side == target_from) & (~locked) & (ext_deg > 0))
            if cands.size == 0:
                cands = np.flatnonzero((cur_side == target_from) & (~locked))
                if cands.size == 0:
                    break

            best_u = int(cands[int(np.argmax(gain[cands]))])
            locked[best_u] = True
            old_s = int(cur_side[best_u])
            new_s = 1 - old_s
            cur_side[best_u] = new_s
            cur_left += 1 if new_s == 0 else -1
            cum_gain += int(gain[best_u])
            move_nodes.append(best_u)

            # Update neighbor gains and external degrees incrementally.
            s, e = int(indptr[best_u]), int(indptr[best_u + 1])
            for p in range(s, e):
                v = int(indices[p])
                w = int(weights[p])
                if cur_side[v] == new_s:
                    # best_u moved onto v's side: edge became internal for v
                    gain[v] -= 2 * w
                    ext_deg[v] -= 1
                else:
                    # best_u moved away from v's side: edge became external for v
                    gain[v] += 2 * w
                    ext_deg[v] += 1

            if cur_left == m_left and cum_gain > best_gain:
                best_gain = cum_gain
                best_step = step

        if best_gain <= 0 or best_step == 0:
            break

        for u in move_nodes[:best_step]:
            side[u] = 1 - side[u]

    return side


def _greedy_partition(
    n_cells: int,
    n_parts: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    """Farhat-style greedy graph-growing partition into ``n_parts`` balanced subdomains."""
    owner = np.full((n_cells,), -1, dtype=np.int32)
    degrees = np.diff(indptr)
    axis = _principal_inertial_axis(centroids)
    proj = centroids @ axis
    proj_order = np.argsort(proj, kind="mergesort")
    proj_cursor = 0

    for part in range(n_parts):
        target = ((part + 1) * n_cells) // n_parts - (part * n_cells) // n_parts
        if target <= 0:
            continue
        if part == n_parts - 1:
            owner[owner < 0] = part
            break

        # Pick unassigned peripheral/boundary seed with smallest projection & degree.
        seed = -1
        while proj_cursor < n_cells:
            cand = int(proj_order[proj_cursor])
            if owner[cand] < 0:
                seed = cand
                break
            proj_cursor += 1
        if seed < 0:
            break

        conn_weight = np.zeros((n_cells,), dtype=np.int32)
        in_frontier = np.zeros((n_cells,), dtype=bool)
        frontier_list: list[int] = [seed]
        in_frontier[seed] = True
        count = 0

        while count < target:
            # Pop highest-affinity (and lowest-degree tie-break) unassigned node from frontier.
            best_idx = -1
            best_score = -10**9
            for idx_f, u in enumerate(frontier_list):
                if owner[u] >= 0:
                    continue
                score = int(conn_weight[u]) * 1024 - int(degrees[u])
                if score > best_score:
                    best_score = score
                    best_idx = idx_f

            if best_idx >= 0:
                chosen = frontier_list[best_idx]
                frontier_list[best_idx] = frontier_list[-1]
                frontier_list.pop()
            else:
                chosen = -1
                while proj_cursor < n_cells:
                    cand = int(proj_order[proj_cursor])
                    proj_cursor += 1
                    if owner[cand] < 0:
                        chosen = cand
                        break
                if chosen < 0:
                    break

            owner[chosen] = part
            count += 1
            for p in range(int(indptr[chosen]), int(indptr[chosen + 1])):
                v = int(indices[p])
                if owner[v] < 0:
                    conn_weight[v] += int(weights[p])
                    if not in_frontier[v]:
                        in_frontier[v] = True
                        frontier_list.append(v)

    owner[owner < 0] = n_parts - 1
    return owner


def partition_cells(
    mesh: Mesh,
    n_parts: int,
    *,
    method: PartitionMethod = "graph",
    contributions: Sequence[Any] = (),
) -> np.ndarray:
    """Partition ``mesh`` cells into ``n_parts`` balanced subdomains using pure NumPy.

    Parameters
    ----------
    mesh : Mesh
        Single-shape, mixed, manifold, tagged, or cohesive-split finite element mesh.
    n_parts : int
        Number of target subdomains (``>= 1``).
    method : {"graph", "inertial", "rcb", "greedy"}, default "graph"
        First-principles partitioning algorithm.
    contributions : sequence of ElementContribution, optional
        Auxiliary coupling elements (e.g. :class:`CohesiveInterface`) whose paired
        vertices induce strong coupling edges in the cell dual graph.

    Returns
    -------
    cell_owner : np.ndarray of shape ``(mesh.n_cells,)``, dtype ``int32``
        Subdomain rank ``0 <= r < n_parts`` owning each global cell.
    """
    if not isinstance(mesh, Mesh):
        raise TypeError(
            f"partition_cells expected a femx.Mesh instance, got {type(mesh).__name__}."
        )
    parts = int(n_parts)
    if parts < 1:
        raise ValueError(
            f"partition_cells requires n_parts >= 1, got {n_parts}. "
            f"Pass a positive integer subdomain count."
        )
    if method not in _VALID_PARTITION_METHODS:
        raise ValueError(
            f"Unsupported partition method={method!r}; expected one of {_VALID_PARTITION_METHODS}."
        )

    n_cells = mesh.n_cells
    if n_cells == 0:
        return np.empty((0,), dtype=np.int32)
    if parts == 1:
        return np.zeros((n_cells,), dtype=np.int32)
    if parts >= n_cells:
        return np.arange(n_cells, dtype=np.int32)

    centroids = mesh.cell_centroids()

    if method == "greedy":
        g_indptr, g_indices, g_weights = _build_cell_dual_graph(mesh, contributions)
        return _greedy_partition(
            n_cells, parts, g_indptr, g_indices, g_weights, centroids
        )

    if method == "graph":
        g_indptr, g_indices, g_weights = _build_cell_dual_graph(mesh, contributions)
    else:
        g_indptr = np.zeros((n_cells + 1,), dtype=np.int32)
        g_indices = np.empty((0,), dtype=np.int32)
        g_weights = np.empty((0,), dtype=np.int32)

    cell_owner = np.zeros((n_cells,), dtype=np.int32)

    def _recurse(subset: np.ndarray, rank_offset: int, k: int) -> None:
        m = int(subset.shape[0])
        if m == 0:
            return
        if k <= 1:
            cell_owner[subset] = rank_offset
            return
        if k >= m:
            for idx_loc in range(m):
                cell_owner[int(subset[idx_loc])] = rank_offset + idx_loc
            return

        k_left = k // 2
        k_right = k - k_left
        m_left = int(round(m * (k_left / k)))
        m_left = max(k_left, min(m - k_right, m_left))

        sub_coords = centroids[subset]

        if method == "rcb":
            spans = sub_coords.max(axis=0) - sub_coords.min(axis=0)
            ax = int(np.argmax(spans))
            order = np.argsort(sub_coords[:, ax], kind="mergesort")
            left_sub = np.sort(subset[order[:m_left]])
            right_sub = np.sort(subset[order[m_left:]])
        elif method == "inertial":
            axis = _principal_inertial_axis(sub_coords)
            proj = (sub_coords - sub_coords.mean(axis=0, keepdims=True)) @ axis
            order = np.argsort(proj, kind="mergesort")
            left_sub = np.sort(subset[order[:m_left]])
            right_sub = np.sort(subset[order[m_left:]])
        else:
            # Graph + Inertial + Fiduccia-Mattheyses boundary refinement
            s_indptr, s_indices, s_weights = _induced_subgraph(
                subset, n_cells, g_indptr, g_indices, g_weights
            )
            axis = _principal_inertial_axis(sub_coords)
            proj = (sub_coords - sub_coords.mean(axis=0, keepdims=True)) @ axis
            inert_order = np.argsort(proj, kind="mergesort")
            side_inert = np.ones((m,), dtype=np.int8)
            side_inert[inert_order[:m_left]] = 0
            side_inert = _fm_refine_bisection(
                side_inert, m_left, s_indptr, s_indices, s_weights
            )

            bfs_order = _pseudo_peripheral_bfs_order(s_indptr, s_indices, sub_coords)
            side_bfs = np.ones((m,), dtype=np.int8)
            side_bfs[bfs_order[:m_left]] = 0
            side_bfs = _fm_refine_bisection(
                side_bfs, m_left, s_indptr, s_indices, s_weights
            )

            cut_inert = _cut_weight(side_inert, s_indptr, s_indices, s_weights)
            cut_bfs = _cut_weight(side_bfs, s_indptr, s_indices, s_weights)
            chosen_side = side_bfs if cut_bfs < cut_inert else side_inert

            left_sub = subset[chosen_side == 0]
            right_sub = subset[chosen_side == 1]

        _recurse(left_sub, rank_offset, k_left)
        _recurse(right_sub, rank_offset + k_left, k_right)

    _recurse(np.arange(n_cells, dtype=np.int32), 0, parts)
    return cell_owner


# ---------------------------------------------------------------------------
# SubdomainMesh, DomainDecomposition, & Pre-Decomposed Domain Negotiation
# ---------------------------------------------------------------------------


def _permute_mesh_vertices(mesh: Mesh, perm: np.ndarray) -> Mesh:
    """Relabel ``mesh`` vertices according to ``new_vertices = mesh.vertices[perm]``.

    Preserves intra-cell local vertex order ``cell[e, 0 .. N-1]`` and all tags.
    """
    n_v = mesh.n_vertices
    inv_perm = np.empty((n_v,), dtype=np.int32)
    inv_perm[perm] = np.arange(n_v, dtype=np.int32)

    new_cblocks = [
        CellBlock(
            cell_type=b.cell_type,
            degree=b.degree,
            cells=inv_perm[b.cells].astype(np.int32),
            cell_tags=None if b.cell_tags is None else b.cell_tags.copy(),
        )
        for b in mesh.cell_blocks
    ]
    new_fblocks = [
        FacetBlock(
            cell_type=fb.cell_type,
            degree=fb.degree,
            facets=inv_perm[fb.facets].astype(np.int32),
            tags=None if fb.tags is None else fb.tags.copy(),
        )
        for fb in mesh.facet_blocks
    ]
    return Mesh.from_blocks(
        vertices=mesh.vertices[perm].copy(),
        cell_blocks=new_cblocks,
        region_names=dict(mesh.region_names),
        facet_blocks=new_fblocks or None,
        boundary_names=dict(mesh.boundary_names),
    )


def _append_halo_vertices_to_mesh(mesh: Mesh, extra_coords: np.ndarray) -> Mesh:
    """Append ``extra_coords`` ``(M, D)`` to ``mesh.vertices`` without modifying cells."""
    if extra_coords.shape[0] == 0:
        return mesh
    new_verts = np.vstack([mesh.vertices, np.asarray(extra_coords, dtype=np.float64)])
    new_cblocks = [
        CellBlock(
            cell_type=b.cell_type,
            degree=b.degree,
            cells=b.cells.copy(),
            cell_tags=None if b.cell_tags is None else b.cell_tags.copy(),
        )
        for b in mesh.cell_blocks
    ]
    new_fblocks = [
        FacetBlock(
            cell_type=fb.cell_type,
            degree=fb.degree,
            facets=fb.facets.copy(),
            tags=None if fb.tags is None else fb.tags.copy(),
        )
        for fb in mesh.facet_blocks
    ]
    return Mesh.from_blocks(
        vertices=new_verts,
        cell_blocks=new_cblocks,
        region_names=dict(mesh.region_names),
        facet_blocks=new_fblocks or None,
        boundary_names=dict(mesh.boundary_names),
    )


@dataclass(frozen=True, eq=False)
class SubdomainMesh:
    """Rank-local finite element subdomain with 1-ring halo and global entity maps.

    Uses object-identity ``__hash__`` and ``__eq__`` (``eq=False``) so instances
    can serve directly as static JAX PyTree metadata without array hashing errors.
    """

    rank: int
    n_parts: int
    mesh: Mesh
    global_vertex_ids: np.ndarray
    n_owned_vertices: int
    n_global_vertices: int
    global_cell_ids: np.ndarray
    n_global_cells: int
    vertex_owner: np.ndarray
    active_global_block_indices: tuple[int, ...]
    global_block_cell_ids: tuple[np.ndarray, ...]
    n_global_blocks: int
    _owner_provided: bool = True
    _cell_ids_provided: bool = True
    _block_indices_provided: bool = True
    _block_cell_ids_normalized: bool = True
    _negotiated: bool = False

    def __post_init__(self) -> None:
        rk = int(self.rank)
        np_cnt = int(self.n_parts)
        if np_cnt < 1:
            raise ValueError(f"SubdomainMesh requires n_parts >= 1, got {self.n_parts}.")
        if rk < 0 or rk >= np_cnt:
            raise ValueError(
                f"SubdomainMesh rank={rk} out of range [0, {np_cnt})."
            )
        if not isinstance(self.mesh, Mesh):
            raise TypeError(
                f"SubdomainMesh.mesh must be a Mesh, got {type(self.mesh).__name__}."
            )

        g_verts = np.asarray(self.global_vertex_ids, dtype=np.int32).ravel()
        v_owner = np.asarray(self.vertex_owner, dtype=np.int32).ravel()
        g_cells = np.asarray(self.global_cell_ids, dtype=np.int32).ravel()
        n_owned = int(self.n_owned_vertices)
        n_gverts = int(self.n_global_vertices)
        n_gcells = int(self.n_global_cells)
        n_gblocks = int(self.n_global_blocks)
        act_blocks = tuple(int(i) for i in self.active_global_block_indices)
        gb_cells = tuple(
            np.asarray(arr, dtype=np.int32).ravel()
            for arr in self.global_block_cell_ids
        )

        if g_verts.shape != (self.mesh.n_vertices,):
            raise ValueError(
                f"global_vertex_ids shape {g_verts.shape} does not match "
                f"mesh.n_vertices={self.mesh.n_vertices}."
            )
        if n_gverts < 0 or (g_verts.size > 0 and int(g_verts.max()) >= n_gverts):
            raise ValueError(
                f"n_global_vertices={n_gverts} incompatible with global_vertex_ids."
            )
        if v_owner.shape != (n_gverts,):
            raise ValueError(
                f"vertex_owner shape {v_owner.shape} does not match "
                f"n_global_vertices={n_gverts}."
            )
        if n_owned < 0 or n_owned > self.mesh.n_vertices:
            raise ValueError(
                f"n_owned_vertices={n_owned} out of range [0, {self.mesh.n_vertices}]."
            )
        if self._owner_provided:
            owned_gv = g_verts[:n_owned]
            halo_gv = g_verts[n_owned:]
            if not np.all(v_owner[owned_gv] == rk):
                raise ValueError(
                    f"Owned global vertices must have vertex_owner == rank={rk}."
                )
            if not np.all(v_owner[halo_gv] != rk):
                raise ValueError(
                    f"Halo global vertices must have vertex_owner != rank={rk}."
                )
        if g_cells.shape != (self.mesh.n_cells,):
            raise ValueError(
                f"global_cell_ids shape {g_cells.shape} does not match "
                f"mesh.n_cells={self.mesh.n_cells}."
            )
        if len(act_blocks) != len(self.mesh.cell_blocks) or len(gb_cells) != len(
            self.mesh.cell_blocks
        ):
            raise ValueError(
                f"active_global_block_indices ({len(act_blocks)}) and global_block_cell_ids "
                f"({len(gb_cells)}) must match len(mesh.cell_blocks)={len(self.mesh.cell_blocks)}."
            )
        if n_gblocks < 1:
            raise ValueError(f"n_global_blocks must be >= 1, got {n_gblocks}.")

        object.__setattr__(self, "rank", rk)
        object.__setattr__(self, "n_parts", np_cnt)
        object.__setattr__(self, "global_vertex_ids", g_verts)
        object.__setattr__(self, "n_owned_vertices", n_owned)
        object.__setattr__(self, "n_global_vertices", n_gverts)
        object.__setattr__(self, "global_cell_ids", g_cells)
        object.__setattr__(self, "n_global_cells", n_gcells)
        object.__setattr__(self, "vertex_owner", v_owner)
        object.__setattr__(self, "active_global_block_indices", act_blocks)
        object.__setattr__(self, "global_block_cell_ids", gb_cells)
        object.__setattr__(self, "n_global_blocks", n_gblocks)

    @property
    def n_halo_vertices(self) -> int:
        return int(self.mesh.n_vertices - self.n_owned_vertices)

    @property
    def owned_global_vertex_ids(self) -> np.ndarray:
        return self.global_vertex_ids[: self.n_owned_vertices]

    @property
    def halo_global_vertex_ids(self) -> np.ndarray:
        return self.global_vertex_ids[self.n_owned_vertices :]

    @property
    def local_vertex_owner(self) -> np.ndarray:
        return self.vertex_owner[self.global_vertex_ids]

    @classmethod
    def from_predecomposed(
        cls,
        local_mesh: Mesh,
        global_vertex_ids: Sequence[int] | np.ndarray,
        *,
        rank: int,
        n_parts: int,
        global_cell_ids: Sequence[int] | np.ndarray | None = None,
        n_global_vertices: int | None = None,
        n_global_cells: int | None = None,
        vertex_owner: Sequence[int] | np.ndarray | None = None,
        active_global_block_indices: Sequence[int] | None = None,
        n_global_blocks: int | None = None,
        global_block_cell_ids: Sequence[Sequence[int] | np.ndarray] | None = None,
    ) -> SubdomainMesh:
        """Construct a :class:`SubdomainMesh` from pre-decomposed rank-local mesh data."""
        if not isinstance(local_mesh, Mesh):
            raise TypeError(
                f"from_predecomposed expected local_mesh to be a Mesh, got {type(local_mesh).__name__}."
            )
        rk = int(rank)
        parts = int(n_parts)
        if parts < 1 or rk < 0 or rk >= parts:
            raise ValueError(
                f"Expected 0 <= rank < n_parts with n_parts >= 1, got rank={rank}, n_parts={n_parts}."
            )

        g_verts = np.asarray(global_vertex_ids, dtype=np.int32).ravel()
        if g_verts.shape != (local_mesh.n_vertices,):
            raise ValueError(
                f"global_vertex_ids length ({g_verts.shape[0]}) must match "
                f"local_mesh.n_vertices ({local_mesh.n_vertices})."
            )
        if g_verts.size > 0 and int(g_verts.min()) < 0:
            raise ValueError("global_vertex_ids must be non-negative.")
        if np.unique(g_verts).size != g_verts.size:
            raise ValueError(
                "global_vertex_ids on a single subdomain must not contain duplicate vertex IDs."
            )

        # Strip empty cell blocks if non-empty blocks exist on this rank.
        raw_act = (
            list(range(len(local_mesh.cell_blocks)))
            if active_global_block_indices is None
            else [int(i) for i in active_global_block_indices]
        )
        if len(raw_act) != len(local_mesh.cell_blocks):
            raise ValueError(
                f"active_global_block_indices length ({len(raw_act)}) must match "
                f"len(local_mesh.cell_blocks) ({len(local_mesh.cell_blocks)})."
            )
        if local_mesh.n_cells > 0 and any(b.n_cells == 0 for b in local_mesh.cell_blocks):
            non_empty_indices = [
                idx_b
                for idx_b, blk in enumerate(local_mesh.cell_blocks)
                if blk.n_cells > 0
            ]
            raw_act = [raw_act[idx_b] for idx_b in non_empty_indices]
            if global_block_cell_ids is not None:
                if len(global_block_cell_ids) != len(local_mesh.cell_blocks):
                    raise ValueError(
                        f"global_block_cell_ids length ({len(global_block_cell_ids)}) must match "
                        f"len(local_mesh.cell_blocks) ({len(local_mesh.cell_blocks)})."
                    )
                global_block_cell_ids = [
                    global_block_cell_ids[idx_b] for idx_b in non_empty_indices
                ]
            local_mesh = Mesh.from_blocks(
                vertices=local_mesh.vertices,
                cell_blocks=[local_mesh.cell_blocks[idx_b] for idx_b in non_empty_indices],
                region_names=dict(local_mesh.region_names),
                facet_blocks=local_mesh.facet_blocks or None,
                boundary_names=dict(local_mesh.boundary_names),
            )

        act_tuple = tuple(raw_act)
        n_gb = (
            (max(act_tuple) + 1 if act_tuple else 1)
            if n_global_blocks is None
            else int(n_global_blocks)
        )
        if any(i < 0 or i >= n_gb for i in act_tuple):
            raise ValueError(
                f"active_global_block_indices {act_tuple} out of range [0, {n_gb})."
            )

        n_gv = (
            (int(g_verts.max()) + 1 if g_verts.size > 0 else 0)
            if n_global_vertices is None
            else int(n_global_vertices)
        )
        if g_verts.size > 0 and n_gv <= int(g_verts.max()):
            raise ValueError(
                f"n_global_vertices ({n_gv}) must exceed max(global_vertex_ids) ({int(g_verts.max())})."
            )

        # Vertex ownership & [owned..., halo...] ordering
        if vertex_owner is not None:
            v_in = np.asarray(vertex_owner, dtype=np.int32).ravel()
            if v_in.shape == (n_gv,):
                loc_v_own = v_in[g_verts]
                v_own = v_in.copy()
            elif v_in.shape == (local_mesh.n_vertices,):
                loc_v_own = v_in
                v_own = np.full((n_gv,), -1, dtype=np.int32)
                v_own[g_verts] = loc_v_own
            else:
                raise ValueError(
                    f"vertex_owner length ({v_in.shape[0]}) must match either "
                    f"n_global_vertices ({n_gv}) or local_mesh.n_vertices ({local_mesh.n_vertices})."
                )
            if loc_v_own.size > 0 and (
                int(loc_v_own.min()) < 0 or int(loc_v_own.max()) >= parts
            ):
                raise ValueError(
                    f"vertex_owner entries must lie in [0, {parts}), got "
                    f"[{int(loc_v_own.min())}, {int(loc_v_own.max())}]."
                )
            owner_provided = True
            n_owned = int(np.sum(loc_v_own == rk))
            if not (
                np.all(loc_v_own[:n_owned] == rk)
                and np.all(loc_v_own[n_owned:] != rk)
            ):
                perm = np.concatenate(
                    [
                        np.flatnonzero(loc_v_own == rk),
                        np.flatnonzero(loc_v_own != rk),
                    ]
                ).astype(np.int32)
                local_mesh = _permute_mesh_vertices(local_mesh, perm)
                g_verts = g_verts[perm]
        elif parts == 1:
            v_own = np.zeros((n_gv,), dtype=np.int32)
            n_owned = local_mesh.n_vertices
            owner_provided = True
        else:
            v_own = np.full((n_gv,), -1, dtype=np.int32)
            v_own[g_verts] = rk
            n_owned = local_mesh.n_vertices
            owner_provided = False

        if global_cell_ids is not None:
            g_cells = np.asarray(global_cell_ids, dtype=np.int32).ravel()
            if g_cells.shape != (local_mesh.n_cells,):
                raise ValueError(
                    f"global_cell_ids length ({g_cells.shape[0]}) must match "
                    f"local_mesh.n_cells ({local_mesh.n_cells})."
                )
            cell_ids_provided = True
        else:
            g_cells = np.arange(local_mesh.n_cells, dtype=np.int32)
            cell_ids_provided = parts == 1

        if global_block_cell_ids is not None:
            gb_cells = tuple(
                np.asarray(arr, dtype=np.int32).ravel() for arr in global_block_cell_ids
            )
            if len(gb_cells) != len(local_mesh.cell_blocks):
                raise ValueError(
                    f"global_block_cell_ids length ({len(gb_cells)}) must match "
                    f"len(local_mesh.cell_blocks) ({len(local_mesh.cell_blocks)})."
                )
            block_ids_norm = True
        else:
            gb_cells = tuple(
                g_cells[s:e].copy()
                for s, e in zip(
                    local_mesh.block_offsets[:-1], local_mesh.block_offsets[1:]
                )
            )
            block_ids_norm = (n_gb == 1) and cell_ids_provided

        n_gc = (
            (int(g_cells.max()) + 1 if g_cells.size > 0 else 0)
            if n_global_cells is None
            else int(n_global_cells)
        )

        block_indices_provided = active_global_block_indices is not None
        return cls(
            rank=rk,
            n_parts=parts,
            mesh=local_mesh,
            global_vertex_ids=g_verts,
            n_owned_vertices=n_owned,
            n_global_vertices=n_gv,
            global_cell_ids=g_cells,
            n_global_cells=n_gc,
            vertex_owner=v_own,
            active_global_block_indices=act_tuple,
            global_block_cell_ids=gb_cells,
            n_global_blocks=n_gb,
            _owner_provided=owner_provided,
            _cell_ids_provided=cell_ids_provided,
            _block_indices_provided=block_indices_provided,
            _block_cell_ids_normalized=block_ids_norm,
            _negotiated=(parts == 1 and owner_provided and cell_ids_provided and block_ids_norm),
        )


@dataclass(frozen=True, eq=False)
class DomainDecomposition:
    """Complete ``n_parts`` domain decomposition of a global :class:`Mesh`."""

    subdomains: tuple[SubdomainMesh, ...]
    cell_owner: np.ndarray
    vertex_owner: np.ndarray

    @property
    def n_parts(self) -> int:
        return len(self.subdomains)

    def subdomain(self, rank: int) -> SubdomainMesh:
        rk = int(rank)
        if rk < 0 or rk >= len(self.subdomains):
            raise IndexError(
                f"Subdomain rank {rk} out of range [0, {len(self.subdomains)})."
            )
        return self.subdomains[rk]


def _assign_balanced_vertex_owners(
    n_verts: int,
    n_parts: int,
    rank_vertex_sets: Sequence[np.ndarray],
    *,
    vertex_owner_hint: np.ndarray | None = None,
) -> np.ndarray:
    """Assign each global vertex ``0 .. n_verts-1`` to a unique incident owner rank."""
    v_owner = np.full((n_verts,), -1, dtype=np.int32)
    owned_counts = np.zeros((n_parts,), dtype=np.int64)

    # Build CSR incidence: vertex -> ranks containing that vertex.
    r_tags: list[np.ndarray] = []
    v_tags: list[np.ndarray] = []
    for r, v_arr in enumerate(rank_vertex_sets):
        if v_arr.size > 0:
            uv = np.unique(v_arr)
            r_tags.append(np.full((uv.shape[0],), r, dtype=np.int32))
            v_tags.append(uv.astype(np.int32))

    if v_tags:
        all_v = np.concatenate(v_tags)
        all_r = np.concatenate(r_tags)
        order = np.argsort(all_v, kind="mergesort")
        v_s = all_v[order]
        r_s = all_r[order]
        counts = np.bincount(v_s, minlength=n_verts).astype(np.int32)
        indptr = np.zeros((n_verts + 1,), dtype=np.int32)
        np.cumsum(counts, out=indptr[1:])

        # Pass 1: interior vertices (touched by exactly 1 rank) must belong to that rank.
        interior_vs = np.flatnonzero(counts == 1)
        if interior_vs.size > 0:
            owners_int = r_s[indptr[interior_vs]]
            v_owner[interior_vs] = owners_int
            np.add.at(owned_counts, owners_int, 1)

        # Pass 2: shared interface vertices preserve valid vertex_owner_hint when provided,
        # else assigned to least-loaded incident rank.
        shared_vs = np.flatnonzero(counts > 1)
        if vertex_owner_hint is not None:
            for v in shared_vs:
                inc_rs = r_s[indptr[v] : indptr[v + 1]]
                h_r = int(vertex_owner_hint[v])
                if 0 <= h_r < n_parts and np.any(inc_rs == h_r):
                    v_owner[v] = h_r
                    owned_counts[h_r] += 1
        for v in shared_vs:
            if v_owner[v] >= 0:
                continue
            inc_rs = r_s[indptr[v] : indptr[v + 1]]
            best_r = int(inc_rs[int(np.argmin(owned_counts[inc_rs]))])
            v_owner[v] = best_r
            owned_counts[best_r] += 1

    # Pass 3: any isolated vertex not referenced by any cell/subdomain.
    isolated_vs = np.flatnonzero(v_owner < 0)
    for v in isolated_vs:
        best_r = int(np.argmin(owned_counts))
        v_owner[v] = best_r
        owned_counts[best_r] += 1

    return v_owner


def subdomains_from_cell_partition(
    mesh: Mesh,
    cell_owner: Sequence[int] | np.ndarray,
    n_parts: int | None = None,
    *,
    contributions: Sequence[Any] = (),
    vertex_owner_hint: Sequence[int] | np.ndarray | None = None,
    vertex_order_key: Sequence[int] | np.ndarray | None = None,
) -> tuple[SubdomainMesh, ...]:
    """Construct ``n_parts`` :class:`SubdomainMesh` instances from ``cell_owner``."""
    if not isinstance(mesh, Mesh):
        raise TypeError(
            f"subdomains_from_cell_partition expected a Mesh, got {type(mesh).__name__}."
        )
    owners = np.asarray(cell_owner, dtype=np.int32).ravel()
    if owners.shape != (mesh.n_cells,):
        raise ValueError(
            f"cell_owner shape {owners.shape} does not match mesh.n_cells={mesh.n_cells}."
        )
    if n_parts is None:
        parts = (int(owners.max()) + 1) if owners.size > 0 else 1
    else:
        parts = int(n_parts)
    if parts < 1:
        raise ValueError(f"n_parts must be >= 1, got {parts}.")
    if owners.size > 0 and (int(owners.min()) < 0 or int(owners.max()) >= parts):
        raise ValueError(
            f"cell_owner entries must lie in [0, {parts}), got "
            f"[{int(owners.min())}, {int(owners.max())}]."
        )

    n_gblocks = len(mesh.cell_blocks)
    n_gverts = mesh.n_vertices
    n_gcells = mesh.n_cells

    # Per-rank per-block local cell selections.
    per_rank_block_sel: list[list[np.ndarray]] = [
        [] for _ in range(parts)
    ]
    per_rank_bulk_verts: list[list[np.ndarray]] = [[] for _ in range(parts)]

    for b_idx, blk in enumerate(mesh.cell_blocks):
        off = mesh.block_offsets[b_idx]
        b_owners = owners[off : off + blk.n_cells]
        for r in range(parts):
            sel = np.flatnonzero(b_owners == r).astype(np.int32)
            per_rank_block_sel[r].append(sel)
            if sel.size > 0:
                per_rank_bulk_verts[r].append(blk.cells[sel].ravel())

    rank_bulk_sets = [
        np.unique(np.concatenate(vlist)).astype(np.int32)
        if vlist
        else np.empty((0,), dtype=np.int32)
        for vlist in per_rank_bulk_verts
    ]
    v_hint_arr = (
        None
        if vertex_owner_hint is None
        else np.asarray(vertex_owner_hint, dtype=np.int32).ravel()
    )
    global_v_owner = _assign_balanced_vertex_owners(
        n_gverts, parts, rank_bulk_sets, vertex_owner_hint=v_hint_arr
    )

    # Contribution elements e_c are owned by global_v_owner[v_first]; add all vertices of e_c to that rank's halo.
    per_rank_extra_verts: list[list[np.ndarray]] = [[] for _ in range(parts)]
    for v_grp in _extract_contribution_vertex_groups(mesh, contributions):
        if v_grp.shape[0] == 0:
            continue
        c_owners = global_v_owner[v_grp[:, 0]]
        for r in range(parts):
            c_sel = np.flatnonzero(c_owners == r)
            if c_sel.size > 0:
                per_rank_extra_verts[r].append(v_grp[c_sel].ravel())

    # Assign tagged mesh.facet_blocks uniquely to the owner of each facet's parent bulk cell.
    facet_parent_owner: list[np.ndarray] = []
    if mesh.facet_blocks:
        deg_corner_to_owner: dict[tuple[int, tuple[int, ...]], int] = {}
        corner_to_cell_owner: dict[tuple[int, ...], int] = {}
        for b_idx, blk in enumerate(mesh.cell_blocks):
            if blk.n_cells == 0:
                continue
            off = mesh.block_offsets[b_idx]
            ref = get_reference_element(blk.cell_type, blk.degree)
            floc = np.asarray(ref.facet_local_nodes, dtype=np.intp)
            fct = blk.cell_type.facet_cell_type
            n_fc = 1 if fct is None else fct.n_vertices
            all_f = blk.cells[:, floc]
            for e_loc in range(blk.n_cells):
                r_cell = int(owners[off + e_loc])
                for lf in range(floc.shape[0]):
                    key = tuple(sorted(int(v) for v in all_f[e_loc, lf, :n_fc]))
                    if (blk.degree, key) not in deg_corner_to_owner:
                        deg_corner_to_owner[(blk.degree, key)] = r_cell
                    if key not in corner_to_cell_owner:
                        corner_to_cell_owner[key] = r_cell

        for fb in mesh.facet_blocks:
            n_fc = 1 if fb.cell_type is None else fb.cell_type.n_vertices
            fb_owners = np.empty((fb.n_facets,), dtype=np.int32)
            for f_i in range(fb.n_facets):
                row = fb.facets[f_i]
                key = tuple(sorted(int(v) for v in row[:n_fc]))
                r_f = deg_corner_to_owner.get((fb.degree, key))
                if r_f is None:
                    r_f = corner_to_cell_owner.get(key)
                if r_f is None:
                    r_f = int(global_v_owner[int(row[0])])
                per_rank_extra_verts[r_f].append(row)
                fb_owners[f_i] = r_f
            facet_parent_owner.append(fb_owners)

    # Construct each rank's SubdomainMesh.
    g2l = np.full((n_gverts,), -1, dtype=np.int32)
    subdomains: list[SubdomainMesh] = []

    v_order_arr = (
        None
        if vertex_order_key is None
        else np.asarray(vertex_order_key, dtype=np.int64).ravel()
    )
    for r in range(parts):
        owned_gverts = np.flatnonzero(global_v_owner == r).astype(np.int32)
        needed_parts = [owned_gverts, rank_bulk_sets[r], *per_rank_extra_verts[r]]
        all_needed = np.unique(np.concatenate(needed_parts)).astype(np.int32)
        halo_gverts = all_needed[global_v_owner[all_needed] != r]
        if v_order_arr is not None:
            if owned_gverts.size > 1:
                owned_gverts = owned_gverts[
                    np.argsort(v_order_arr[owned_gverts], kind="mergesort")
                ]
            if halo_gverts.size > 1:
                halo_gverts = halo_gverts[
                    np.argsort(v_order_arr[halo_gverts], kind="mergesort")
                ]
        g_verts_r = np.concatenate([owned_gverts, halo_gverts]).astype(np.int32)
        n_owned_r = int(owned_gverts.shape[0])
        v_owner_r = global_v_owner.copy()

        g2l[g_verts_r] = np.arange(g_verts_r.shape[0], dtype=np.int32)

        cblocks_r: list[CellBlock] = []
        act_indices_r: list[int] = []
        gb_cell_ids_r: list[np.ndarray] = []
        g_cell_parts_r: list[np.ndarray] = []

        for b_idx, blk in enumerate(mesh.cell_blocks):
            sel = per_rank_block_sel[r][b_idx]
            if sel.size == 0:
                continue
            off = mesh.block_offsets[b_idx]
            loc_cells = g2l[blk.cells[sel]].astype(np.int32)
            loc_tags = None if blk.cell_tags is None else blk.cell_tags[sel].copy()
            cblocks_r.append(
                CellBlock(
                    cell_type=blk.cell_type,
                    degree=blk.degree,
                    cells=loc_cells,
                    cell_tags=loc_tags,
                )
            )
            act_indices_r.append(b_idx)
            gb_cell_ids_r.append(sel)
            g_cell_parts_r.append((off + sel).astype(np.int32))

        if not cblocks_r:
            # Extreme case n_parts > n_global_cells: provide 1 empty CellBlock matching block 0.
            b0 = mesh.cell_blocks[0]
            empty_tags = (
                np.empty((0,), dtype=np.int32) if mesh.cell_tags is not None else None
            )
            cblocks_r.append(
                CellBlock(
                    cell_type=b0.cell_type,
                    degree=b0.degree,
                    cells=np.empty((0, b0.n_nodes_per_cell), dtype=np.int32),
                    cell_tags=empty_tags,
                )
            )
            act_indices_r.append(0)
            gb_cell_ids_r.append(np.empty((0,), dtype=np.int32))

        fblocks_r: list[FacetBlock] = []
        for fb, fb_own in zip(mesh.facet_blocks, facet_parent_owner):
            f_sel = np.flatnonzero(fb_own == r)
            if f_sel.size > 0:
                fblocks_r.append(
                    FacetBlock(
                        cell_type=fb.cell_type,
                        degree=fb.degree,
                        facets=g2l[fb.facets[f_sel]].astype(np.int32),
                        tags=None if fb.tags is None else fb.tags[f_sel].copy(),
                    )
                )
        if mesh.facet_blocks and not fblocks_r:
            fb0 = mesh.facet_blocks[0]
            has_any_ftags = any(fb.tags is not None for fb in mesh.facet_blocks)
            fblocks_r.append(
                FacetBlock(
                    cell_type=fb0.cell_type,
                    degree=fb0.degree,
                    facets=np.empty((0, fb0.n_nodes_per_facet), dtype=np.int32),
                    tags=np.empty((0,), dtype=np.int32) if has_any_ftags else None,
                )
            )

        local_mesh_r = Mesh.from_blocks(
            vertices=mesh.vertices[g_verts_r].copy(),
            cell_blocks=cblocks_r,
            region_names=dict(mesh.region_names),
            facet_blocks=fblocks_r or None,
            boundary_names=dict(mesh.boundary_names),
        )
        g_cells_r = (
            np.concatenate(g_cell_parts_r).astype(np.int32)
            if g_cell_parts_r
            else np.empty((0,), dtype=np.int32)
        )

        g2l[g_verts_r] = -1

        subdomains.append(
            SubdomainMesh(
                rank=r,
                n_parts=parts,
                mesh=local_mesh_r,
                global_vertex_ids=g_verts_r,
                n_owned_vertices=n_owned_r,
                n_global_vertices=n_gverts,
                global_cell_ids=g_cells_r,
                n_global_cells=n_gcells,
                vertex_owner=v_owner_r,
                active_global_block_indices=tuple(act_indices_r),
                global_block_cell_ids=tuple(gb_cell_ids_r),
                n_global_blocks=n_gblocks,
                _owner_provided=True,
                _cell_ids_provided=True,
                _block_cell_ids_normalized=True,
                _negotiated=True,
            )
        )

    return tuple(subdomains)


def decompose_mesh(
    mesh: Mesh,
    n_parts: int,
    *,
    method: PartitionMethod = "graph",
    contributions: Sequence[Any] = (),
) -> DomainDecomposition:
    """Partition ``mesh`` into ``n_parts`` subdomains at startup."""
    cell_owner = partition_cells(
        mesh, n_parts, method=method, contributions=contributions
    )
    subdomains = subdomains_from_cell_partition(
        mesh, cell_owner, n_parts=int(n_parts), contributions=contributions
    )
    global_v_owner = np.full((mesh.n_vertices,), -1, dtype=np.int32)
    for sub in subdomains:
        global_v_owner[sub.owned_global_vertex_ids] = sub.rank
    return DomainDecomposition(
        subdomains=subdomains,
        cell_owner=cell_owner,
        vertex_owner=global_v_owner,
    )


def negotiate_subdomain_mesh(
    subdomain: SubdomainMesh,
    comm: Any,
    *,
    extra_halo_global_vertices: Sequence[int] | np.ndarray | None = None,
) -> SubdomainMesh:
    """Reconcile vertex ownership, global counts, block cell IDs, and extra halo vertices across ``comm``."""
    rk = int(comm.rank)
    size = int(comm.size)
    if subdomain.rank != rk or subdomain.n_parts != size:
        raise ValueError(
            f"SubdomainMesh (rank={subdomain.rank}, n_parts={subdomain.n_parts}) "
            f"does not match communicator (rank={rk}, size={size})."
        )

    extra_req = (
        np.empty((0,), dtype=np.int32)
        if extra_halo_global_vertices is None
        else np.unique(
            np.atleast_1d(np.asarray(extra_halo_global_vertices, dtype=np.int32)).ravel()
        )
    )

    # Fast return when already fully negotiated and no rank requests extra halo vertices.
    if size == 1 and subdomain._negotiated and extra_req.size == 0:
        return subdomain

    local_block_sigs = tuple(
        (cb.cell_type, int(cb.degree), int(cb.n_cells))
        for cb in subdomain.mesh.cell_blocks
    )
    local_meta = (
        subdomain.global_vertex_ids,
        subdomain.vertex_owner[subdomain.global_vertex_ids],
        bool(subdomain._owner_provided),
        subdomain.global_cell_ids,
        bool(subdomain._cell_ids_provided),
        subdomain.active_global_block_indices,
        subdomain.global_block_cell_ids,
        bool(subdomain._block_cell_ids_normalized),
        int(subdomain.n_global_blocks),
        int(subdomain.n_global_vertices),
        int(subdomain.n_global_cells),
        extra_req,
        bool(subdomain._block_indices_provided),
        local_block_sigs,
    )
    all_meta = _allgather_pyobj(comm, local_meta)

    # 1. Global vertex count & global vertex ownership
    max_vid_seen = 0
    for m_item in all_meta:
        gv_r = m_item[0]
        er_r = m_item[11]
        if gv_r.size > 0:
            max_vid_seen = max(max_vid_seen, int(gv_r.max()) + 1)
        if er_r.size > 0:
            max_vid_seen = max(max_vid_seen, int(er_r.max()) + 1)
        max_vid_seen = max(max_vid_seen, int(m_item[9]))
    n_gverts = max_vid_seen

    all_owners_provided = all(m_item[2] for m_item in all_meta)
    if all_owners_provided:
        global_v_owner = np.full((n_gverts,), -1, dtype=np.int32)
        for r_i, m_item in enumerate(all_meta):
            gv_r, vo_r = m_item[0], m_item[1]
            if gv_r.size == 0:
                continue
            prev = global_v_owner[gv_r]
            conflict = (prev >= 0) & (prev != vo_r)
            if np.any(conflict):
                bad_v = int(gv_r[np.flatnonzero(conflict)[0]])
                raise ValueError(
                    f"Inconsistent vertex_owner across ranks for global vertex {bad_v}."
                )
            global_v_owner[gv_r] = vo_r
        if np.any(global_v_owner < 0):
            # Fill any unreferenced vertices deterministically.
            fallback = _assign_balanced_vertex_owners(
                n_gverts, size, [m_item[0] for m_item in all_meta]
            )
            unassigned = global_v_owner < 0
            global_v_owner[unassigned] = fallback[unassigned]
    else:
        global_v_owner = _assign_balanced_vertex_owners(
            n_gverts, size, [m_item[0] for m_item in all_meta]
        )

    # Ensure every rank holds all vertices it owns PLUS any requested extra_halo_global_vertices!
    g_verts_cur = subdomain.global_vertex_ids
    local_vset = set(int(v) for v in g_verts_cur.tolist())
    must_have_owned = np.flatnonzero(global_v_owner == rk).astype(np.int32)
    wanted_gids = np.unique(np.concatenate([must_have_owned, extra_req])).astype(
        np.int32
    )
    missing_local = np.array(
        [int(v) for v in wanted_gids if int(v) not in local_vset], dtype=np.int32
    )

    all_missing = _allgather_pyobj(comm, missing_local)
    any_missing = any(arr.size > 0 for arr in all_missing)

    local_mesh = subdomain.mesh
    if any_missing:
        needed_union = np.unique(np.concatenate(all_missing)).astype(np.int32)
        # Each rank contributes coordinates for vertices in needed_union that it currently holds.
        present_mask = np.isin(g_verts_cur, needed_union)
        contrib_ids = g_verts_cur[present_mask]
        contrib_coords = local_mesh.vertices[present_mask]
        coord_packets = _allgather_pyobj(comm, (contrib_ids, contrib_coords))
        coord_lookup: dict[int, np.ndarray] = {}
        for c_ids, c_xyz in coord_packets:
            for idx_k, vid in enumerate(c_ids):
                v_int = int(vid)
                if v_int not in coord_lookup:
                    coord_lookup[v_int] = c_xyz[idx_k]

        if missing_local.size > 0:
            for vid in missing_local:
                if int(vid) not in coord_lookup:
                    raise ValueError(
                        f"Requested global vertex {int(vid)} does not exist on any rank."
                    )
            extra_xyz = np.vstack([coord_lookup[int(vid)] for vid in missing_local])
            local_mesh = _append_halo_vertices_to_mesh(local_mesh, extra_xyz)
            g_verts_cur = np.concatenate([g_verts_cur, missing_local]).astype(np.int32)

    v_owner_cur = global_v_owner[g_verts_cur].astype(np.int32)
    n_owned_cur = int(np.sum(v_owner_cur == rk))
    if not (
        np.all(v_owner_cur[:n_owned_cur] == rk)
        and np.all(v_owner_cur[n_owned_cur:] != rk)
    ):
        perm = np.concatenate(
            [
                np.flatnonzero(v_owner_cur == rk),
                np.flatnonzero(v_owner_cur != rk),
            ]
        ).astype(np.int32)
        local_mesh = _permute_mesh_vertices(local_mesh, perm)
        g_verts_cur = g_verts_cur[perm]
        v_owner_cur = v_owner_cur[perm]

    # 2. Global block counts, global cell count, and normalized per-block cell IDs
    all_blocks_provided = all(bool(m_item[12]) for m_item in all_meta)
    sig_by_gb: dict[int, tuple[CellType, int]] = {}
    has_block_sig_conflict = False
    for m_item in all_meta:
        for bg_r, (ct_r, deg_r, nc_r) in zip(m_item[5], m_item[13]):
            if nc_r == 0 and int(bg_r) in sig_by_gb:
                continue
            sig_r = (ct_r, int(deg_r))
            prev_sig = sig_by_gb.get(int(bg_r))
            if prev_sig is None:
                sig_by_gb[int(bg_r)] = sig_r
            elif prev_sig != sig_r:
                has_block_sig_conflict = True
                break
        if has_block_sig_conflict:
            break

    reconcile_blocks = (not all_blocks_provided) or has_block_sig_conflict
    if reconcile_blocks:
        per_rank_keys: list[list[tuple[str, int, int]]] = []
        all_keys_set: set[tuple[str, int, int]] = set()
        for m_item in all_meta:
            occ_counts: dict[tuple[str, int], int] = {}
            r_keys: list[tuple[str, int, int]] = []
            for ct_r, deg_r, _ in m_item[13]:
                base_k = (str(ct_r.value), int(deg_r))
                occ = occ_counts.get(base_k, 0)
                occ_counts[base_k] = occ + 1
                full_k = (base_k[0], base_k[1], occ)
                r_keys.append(full_k)
                all_keys_set.add(full_k)
            per_rank_keys.append(r_keys)
        canon_keys = sorted(all_keys_set)
        key_to_gb = {k: idx for idx, k in enumerate(canon_keys)}
        n_gblocks = max(1, len(canon_keys))
        per_rank_act = [
            tuple(key_to_gb[k] for k in r_keys) for r_keys in per_rank_keys
        ]
        act_local = per_rank_act[rk]
    else:
        n_gblocks = max(int(m_item[8]) for m_item in all_meta)
        for m_item in all_meta:
            if m_item[5]:
                n_gblocks = max(n_gblocks, max(m_item[5]) + 1)
        per_rank_act = [tuple(int(i) for i in m_item[5]) for m_item in all_meta]
        act_local = subdomain.active_global_block_indices

    block_counts_matrix = np.zeros((size, n_gblocks), dtype=np.int64)
    for r_i, m_item in enumerate(all_meta):
        act_r, gbc_r = per_rank_act[r_i], m_item[6]
        for b_glob, arr_b in zip(act_r, gbc_r):
            block_counts_matrix[r_i, int(b_glob)] += int(arr_b.shape[0])

    block_totals = block_counts_matrix.sum(axis=0).astype(np.int64)
    block_offsets = np.zeros((n_gblocks + 1,), dtype=np.int64)
    np.cumsum(block_totals, out=block_offsets[1:])
    total_cells = int(block_offsets[-1])

    all_cells_provided = all(m_item[4] for m_item in all_meta)

    if all_cells_provided and not reconcile_blocks:
        n_gcells = max(total_cells, max(int(m_item[10]) for m_item in all_meta))
        g_cells_out = subdomain.global_cell_ids.copy()
        gb_cells_list: list[np.ndarray] = []
        for idx_loc, b_glob in enumerate(act_local):
            arr_loc = subdomain.global_block_cell_ids[idx_loc].copy()
            off_b = int(block_offsets[b_glob])
            if not subdomain._block_cell_ids_normalized and off_b > 0 and arr_loc.size > 0:
                # Check across ranks whether block b_glob IDs were passed as mesh-wide [off_b, off_{b+1})
                b_mins = [
                    int(arr_r.min())
                    for r_i, m_item in enumerate(all_meta)
                    for bg_r, arr_r in zip(per_rank_act[r_i], m_item[6])
                    if bg_r == b_glob and arr_r.size > 0
                ]
                if b_mins and min(b_mins) >= off_b:
                    arr_loc = (arr_loc - off_b).astype(np.int32)
            gb_cells_list.append(arr_loc)
        gb_cells_out = tuple(gb_cells_list)
    elif all_cells_provided and reconcile_blocks:
        n_gcells = max(total_cells, max(int(m_item[10]) for m_item in all_meta))
        g_cells_out = subdomain.global_cell_ids.copy()
        gb_cells_list = []
        for idx_loc, b_glob in enumerate(act_local):
            cnt_loc = local_mesh.cell_blocks[idx_loc].n_cells
            if cnt_loc == 0:
                gb_cells_list.append(np.empty((0,), dtype=np.int32))
                continue
            s_loc = int(local_mesh.block_offsets[idx_loc])
            e_loc = int(local_mesh.block_offsets[idx_loc + 1])
            my_gc_b = g_cells_out[s_loc:e_loc]
            # Gather all global cell IDs assigned to canonical block b_glob across ranks
            all_gc_parts: list[np.ndarray] = []
            for r_i, m_item in enumerate(all_meta):
                gc_r = m_item[3]
                cur_s = 0
                for bg_r, (_, _, nc_r) in zip(per_rank_act[r_i], m_item[13]):
                    if int(bg_r) == int(b_glob) and nc_r > 0:
                        all_gc_parts.append(gc_r[cur_s : cur_s + nc_r])
                    cur_s += nc_r
            all_gc_b = (
                np.sort(np.concatenate(all_gc_parts))
                if all_gc_parts
                else np.empty((0,), dtype=np.int32)
            )
            if (
                all_gc_b.size == int(block_totals[b_glob])
                and np.unique(all_gc_b).size == all_gc_b.size
            ):
                arr_loc = np.searchsorted(all_gc_b, my_gc_b).astype(np.int32)
            else:
                rank_start = int(block_counts_matrix[:rk, b_glob].sum())
                arr_loc = np.arange(rank_start, rank_start + cnt_loc, dtype=np.int32)
            gb_cells_list.append(arr_loc)
        gb_cells_out = tuple(gb_cells_list)
    else:
        n_gcells = total_cells
        gb_cells_list = []
        g_cell_parts: list[np.ndarray] = []
        for idx_loc, b_glob in enumerate(act_local):
            cnt_loc = local_mesh.cell_blocks[idx_loc].n_cells
            if cnt_loc == 0:
                gb_cells_list.append(np.empty((0,), dtype=np.int32))
                continue
            rank_start = int(block_counts_matrix[:rk, b_glob].sum())
            arr_loc = np.arange(rank_start, rank_start + cnt_loc, dtype=np.int32)
            gb_cells_list.append(arr_loc)
            g_cell_parts.append((int(block_offsets[b_glob]) + arr_loc).astype(np.int32))
        gb_cells_out = tuple(gb_cells_list)
        g_cells_out = (
            np.concatenate(g_cell_parts).astype(np.int32)
            if g_cell_parts
            else np.empty((0,), dtype=np.int32)
        )

    return SubdomainMesh(
        rank=rk,
        n_parts=size,
        mesh=local_mesh,
        global_vertex_ids=g_verts_cur,
        n_owned_vertices=n_owned_cur,
        n_global_vertices=n_gverts,
        global_cell_ids=g_cells_out,
        n_global_cells=n_gcells,
        vertex_owner=global_v_owner,
        active_global_block_indices=act_local,
        global_block_cell_ids=gb_cells_out,
        n_global_blocks=n_gblocks,
        _owner_provided=True,
        _cell_ids_provided=True,
        _block_indices_provided=True,
        _block_cell_ids_normalized=True,
        _negotiated=True,
    )


# ---------------------------------------------------------------------------
# Distributed Exterior Boundary & Cross-Rank Periodic Matching
# ---------------------------------------------------------------------------


def _true_exterior_facets_and_global_vertices(
    subdomain: SubdomainMesh,
    comm: Any,
) -> tuple[tuple[FacetBlock, ...], np.ndarray]:
    """Cancel inter-rank cut facets (including 3D quad-to-2-tri and non-conforming cuts) across ``comm``.

    Returns ``(local_exterior_facet_blocks, all_global_exterior_vertex_ids)``.
    """
    local_fblocks = subdomain.mesh.boundary_facet_blocks()
    g_verts = subdomain.global_vertex_ids
    td = subdomain.mesh.topological_dim
    dim = subdomain.mesh.dim

    # Build serializable facet descriptors + candidate boundary vertex coordinates per rank:
    # list of (fct, deg, n_fc, cyclic_global_corners, all_global_nodes)
    local_desc: list[tuple[CellType | None, int, int, np.ndarray, np.ndarray]] = []
    cand_loc_parts: list[np.ndarray] = []
    for fb in local_fblocks:
        n_fc = 1 if fb.cell_type is None else fb.cell_type.n_vertices
        cyc_g = g_verts[fb.facets[:, :n_fc]].astype(np.int32)
        all_g = g_verts[fb.facets].astype(np.int32)
        local_desc.append((fb.cell_type, int(fb.degree), n_fc, cyc_g, all_g))
        if fb.facets.size > 0:
            cand_loc_parts.append(fb.facets[:, :n_fc].ravel())

    if int(comm.size) == 1:
        all_g_nodes = (
            np.unique(np.concatenate([d[4].ravel() for d in local_desc])).astype(
                np.int32
            )
            if local_desc
            else np.empty((0,), dtype=np.int32)
        )
        return local_fblocks, all_g_nodes

    if cand_loc_parts:
        uniq_loc_c = np.unique(np.concatenate(cand_loc_parts)).astype(np.int32)
        cand_gids = g_verts[uniq_loc_c].astype(np.int32)
        cand_xyz = subdomain.mesh.vertices[uniq_loc_c].astype(np.float64)
    else:
        cand_gids = np.empty((0,), dtype=np.int32)
        cand_xyz = np.empty((0, dim), dtype=np.float64)

    all_packets = _allgather_pyobj(comm, (local_desc, cand_gids, cand_xyz))
    all_descs = [pkt[0] for pkt in all_packets]

    # Count occurrences of sorted corner-vertex tuples across all ranks.
    key_counts: dict[tuple[int, ...], int] = {}
    for r_desc in all_descs:
        for _, _, _, cyc_g, _ in r_desc:
            s_keys = np.sort(cyc_g, axis=1)
            for row in s_keys:
                k = tuple(int(v) for v in row)
                key_counts[k] = key_counts.get(k, 0) + 1

    cancelled_keys: set[tuple[int, ...]] = {
        k for k, cnt in key_counts.items() if cnt > 1
    }

    if td == 3:
        surviving_tris: set[tuple[int, int, int]] = set()
        surviving_quads: list[tuple[tuple[int, ...], tuple[int, int, int, int]]] = []
        for r_desc in all_descs:
            for _, _, n_fc, cyc_g, _ in r_desc:
                if n_fc == 3:
                    for row in cyc_g:
                        k3 = tuple(sorted((int(row[0]), int(row[1]), int(row[2]))))
                        if k3 not in cancelled_keys:
                            surviving_tris.add(k3)  # type: ignore[arg-type]
                elif n_fc == 4:
                    for row in cyc_g:
                        c0, c1, c2, c3 = (
                            int(row[0]),
                            int(row[1]),
                            int(row[2]),
                            int(row[3]),
                        )
                        k4 = tuple(sorted((c0, c1, c2, c3)))
                        if k4 not in cancelled_keys:
                            surviving_quads.append((k4, (c0, c1, c2, c3)))

        if surviving_tris and surviving_quads:
            for k4, (c0, c1, c2, c3) in surviving_quads:
                t1 = tuple(sorted((c0, c1, c2)))
                t2 = tuple(sorted((c0, c2, c3)))
                if t1 in surviving_tris and t2 in surviving_tris:
                    cancelled_keys.add(k4)
                    cancelled_keys.add(t1)
                    cancelled_keys.add(t2)
                    surviving_tris.discard(t1)  # type: ignore[arg-type]
                    surviving_tris.discard(t2)  # type: ignore[arg-type]
                    continue
                t3 = tuple(sorted((c0, c1, c3)))
                t4 = tuple(sorted((c1, c2, c3)))
                if t3 in surviving_tris and t4 in surviving_tris:
                    cancelled_keys.add(k4)
                    cancelled_keys.add(t3)
                    cancelled_keys.add(t4)
                    surviving_tris.discard(t3)  # type: ignore[arg-type]
                    surviving_tris.discard(t4)  # type: ignore[arg-type]

    # Geometrically verified non-conforming parent-vs-child inter-rank cut facet cancellation!
    if td in (2, 3):
        coord_map: dict[int, np.ndarray] = {}
        for _, cg_r, cx_r in all_packets:
            for idx_k, gv in enumerate(cg_r.tolist()):
                if gv not in coord_map:
                    coord_map[gv] = cx_r[idx_k]

        if coord_map:
            sorted_gvs = sorted(coord_map.keys())
            gv_to_comp = {gv: i for i, gv in enumerate(sorted_gvs)}
            comp_verts = np.vstack([coord_map[gv] for gv in sorted_gvs])

            if td == 2:
                surv2_rows: list[np.ndarray] = []
                surv2_keys: list[tuple[int, ...]] = []
                for r_desc in all_descs:
                    for _, _, n_fc, cyc_g, _ in r_desc:
                        if n_fc != 2 or cyc_g.shape[0] == 0:
                            continue
                        for row in cyc_g:
                            k2 = tuple(sorted((int(row[0]), int(row[1]))))
                            if k2 not in cancelled_keys:
                                surv2_keys.append(k2)
                                surv2_rows.append(
                                    np.array(
                                        [gv_to_comp[int(row[0])], gv_to_comp[int(row[1])]],
                                        dtype=np.int32,
                                    )
                                )
                if len(surv2_rows) >= 3:
                    all_c2 = np.vstack(surv2_rows)
                    rem_e2 = _cancel_nonconforming_facets_2d(
                        comp_verts, [(CellType.INTERVAL, 1, all_c2)]
                    )
                    kept_set_2d: set[tuple[int, int]] = set()
                    for _, _, arr2 in rem_e2:
                        for r2 in arr2:
                            g0, g1 = sorted_gvs[int(r2[0])], sorted_gvs[int(r2[1])]
                            kept_set_2d.add((min(g0, g1), max(g0, g1)))
                    for k2 in surv2_keys:
                        if k2 not in kept_set_2d:  # type: ignore[comparison-overlap]
                            cancelled_keys.add(k2)
            else:
                surv3_by_nc: dict[int, list[np.ndarray]] = {}
                surv3_keys: list[tuple[int, ...]] = []
                for r_desc in all_descs:
                    for _, _, n_fc, cyc_g, _ in r_desc:
                        if n_fc not in (3, 4) or cyc_g.shape[0] == 0:
                            continue
                        for row in cyc_g:
                            k34 = tuple(sorted(int(v) for v in row))
                            if k34 not in cancelled_keys:
                                surv3_keys.append(k34)
                                surv3_by_nc.setdefault(n_fc, []).append(
                                    np.array(
                                        [gv_to_comp[int(v)] for v in row],
                                        dtype=np.int32,
                                    )
                                )
                if sum(len(v) for v in surv3_by_nc.values()) >= 3:
                    in_nc: dict[int, list[tuple[CellType | None, int, np.ndarray]]] = {}
                    if 3 in surv3_by_nc:
                        in_nc[3] = [(CellType.TRIANGLE, 1, np.vstack(surv3_by_nc[3]))]
                    if 4 in surv3_by_nc:
                        in_nc[4] = [(CellType.QUAD, 1, np.vstack(surv3_by_nc[4]))]
                    rem_nc = _cancel_nonconforming_facets_3d(comp_verts, in_nc)
                    kept_set_3d: set[tuple[int, ...]] = set()
                    for nc_k, entries_k in rem_nc.items():
                        for _, _, arr_k in entries_k:
                            for rk_row in arr_k[:, :nc_k]:
                                kept_set_3d.add(
                                    tuple(sorted(sorted_gvs[int(c)] for c in rk_row))
                                )
                    for k34 in surv3_keys:
                        if k34 not in kept_set_3d:
                            cancelled_keys.add(k34)

    # Collect global exterior boundary vertex IDs across all ranks.
    ext_gvert_parts: list[np.ndarray] = []
    for r_desc in all_descs:
        for _, _, _, cyc_g, all_g in r_desc:
            if cyc_g.shape[0] == 0:
                continue
            s_keys = np.sort(cyc_g, axis=1)
            keep = np.array(
                [tuple(int(v) for v in row) not in cancelled_keys for row in s_keys],
                dtype=bool,
            )
            if np.any(keep):
                ext_gvert_parts.append(all_g[keep].ravel())

    all_ext_gverts = (
        np.unique(np.concatenate(ext_gvert_parts)).astype(np.int32)
        if ext_gvert_parts
        else np.empty((0,), dtype=np.int32)
    )

    # Filter this rank's local FacetBlocks.
    my_surviving: list[FacetBlock] = []
    for fb, (_, _, _, cyc_g, _) in zip(local_fblocks, local_desc):
        if cyc_g.shape[0] == 0:
            continue
        s_keys = np.sort(cyc_g, axis=1)
        keep = np.array(
            [tuple(int(v) for v in row) not in cancelled_keys for row in s_keys],
            dtype=bool,
        )
        if np.any(keep):
            my_surviving.append(
                FacetBlock(
                    cell_type=fb.cell_type,
                    degree=fb.degree,
                    facets=fb.facets[keep].astype(np.int32),
                )
            )

    return tuple(my_surviving), all_ext_gverts


def exterior_boundary_facet_blocks(
    subdomain: SubdomainMesh,
    comm: Any,
    predicate: Callable[[np.ndarray], np.ndarray] | None = None,
    *,
    on_midpoint: bool = True,
) -> tuple[FacetBlock, ...]:
    """Return true global exterior boundary :class:`FacetBlock`s owned by ``subdomain``.

    Cancels inter-rank partition cut facets (including 3D quad-to-2-triangle cuts)
    across ``comm`` and returns local-vertex-indexed :class:`FacetBlock`s ready for
    rank-local :class:`NeumannBC` integration.
    """
    ext_blocks, _ = _true_exterior_facets_and_global_vertices(subdomain, comm)
    if predicate is None or not ext_blocks:
        return ext_blocks

    verts = subdomain.mesh.vertices
    dim = subdomain.mesh.dim
    filtered: list[FacetBlock] = []
    for fb in ext_blocks:
        bfacets = fb.facets
        if bfacets.shape[0] == 0:
            continue
        if on_midpoint:
            n_corners = 1 if fb.cell_type is None else fb.cell_type.n_vertices
            midpoints = verts[bfacets[:, :n_corners]].mean(axis=1)
            mask = np.asarray(predicate(midpoints), dtype=bool)
            if mask.ndim == 2 and mask.shape[1] == 1:
                mask = mask[:, 0]
            if mask.shape != (bfacets.shape[0],):
                raise ValueError(
                    f"predicate must return shape ({bfacets.shape[0]},), got {mask.shape}."
                )
        else:
            coords = verts[bfacets].reshape(-1, dim)
            node_mask = np.asarray(predicate(coords), dtype=bool)
            if node_mask.ndim == 2 and node_mask.shape[1] == 1:
                node_mask = node_mask[:, 0]
            mask = node_mask.reshape(bfacets.shape[0], bfacets.shape[1]).all(axis=1)

        if np.any(mask):
            filtered.append(
                FacetBlock(
                    cell_type=fb.cell_type,
                    degree=fb.degree,
                    facets=bfacets[mask].astype(np.int32),
                )
            )
    return tuple(filtered)


def exterior_boundary_vertices(
    subdomain: SubdomainMesh,
    comm: Any,
    predicate: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Return sorted rank-local vertex indices lying on the true global exterior boundary."""
    _, all_ext_gverts = _true_exterior_facets_and_global_vertices(subdomain, comm)
    if all_ext_gverts.size == 0 or subdomain.mesh.n_vertices == 0:
        return np.empty((0,), dtype=np.int32)

    is_ext_local = np.isin(subdomain.global_vertex_ids, all_ext_gverts)
    loc_nodes = np.flatnonzero(is_ext_local).astype(np.int32)
    if loc_nodes.size == 0 or predicate is None:
        return loc_nodes

    coords = subdomain.mesh.vertices[loc_nodes]
    mask = np.asarray(predicate(coords), dtype=bool)
    if mask.ndim == 2 and mask.shape[1] == 1:
        mask = mask[:, 0]
    if mask.shape != (loc_nodes.shape[0],):
        raise ValueError(
            f"predicate must return shape ({loc_nodes.shape[0]},), got {mask.shape}."
        )
    return loc_nodes[mask].astype(np.int32)


def match_periodic_boundaries_distributed(
    subdomain: SubdomainMesh,
    comm: Any,
    master_predicate: Callable[[np.ndarray], np.ndarray],
    slave_predicate: Callable[[np.ndarray], np.ndarray],
    shift: Sequence[float] | np.ndarray,
    *,
    components: Sequence[int] | None = None,
    offset: float | np.ndarray = 0.0,
    tol: float = 1e-8,
) -> PeriodicBC:
    """Match master/slave periodic boundary vertices across ranks into a global-vertex :class:`PeriodicBC`."""
    sub_neg = (
        subdomain
        if subdomain._owner_provided
        else negotiate_subdomain_mesh(subdomain, comm)
    )
    dim = sub_neg.mesh.dim
    n_owned = sub_neg.n_owned_vertices
    owned_gids = sub_neg.global_vertex_ids[:n_owned]
    owned_xyz = sub_neg.mesh.vertices[:n_owned]

    if n_owned > 0:
        m_mask = np.asarray(master_predicate(owned_xyz), dtype=bool)
        if m_mask.ndim == 2 and m_mask.shape[1] == 1:
            m_mask = m_mask[:, 0]
        s_mask = np.asarray(slave_predicate(owned_xyz), dtype=bool)
        if s_mask.ndim == 2 and s_mask.shape[1] == 1:
            s_mask = s_mask[:, 0]
        m_gids_loc = owned_gids[m_mask]
        m_xyz_loc = owned_xyz[m_mask]
        s_gids_loc = owned_gids[s_mask]
        s_xyz_loc = owned_xyz[s_mask]
    else:
        m_gids_loc = np.empty((0,), dtype=np.int32)
        m_xyz_loc = np.empty((0, dim), dtype=np.float64)
        s_gids_loc = np.empty((0,), dtype=np.int32)
        s_xyz_loc = np.empty((0, dim), dtype=np.float64)

    gathered = _allgather_pyobj(
        comm, (m_gids_loc, m_xyz_loc, s_gids_loc, s_xyz_loc)
    )

    m_gid_parts = [g[0] for g in gathered if g[0].size > 0]
    m_xyz_parts = [g[1] for g in gathered if g[0].size > 0]
    s_gid_parts = [g[2] for g in gathered if g[2].size > 0]
    s_xyz_parts = [g[3] for g in gathered if g[2].size > 0]

    if not m_gid_parts or not s_gid_parts:
        raise ValueError(
            "Periodic boundary predicate matched zero global vertices across ranks."
        )

    master_gids = np.concatenate(m_gid_parts).astype(np.int32)
    master_xyz = np.vstack(m_xyz_parts)
    slave_gids = np.concatenate(s_gid_parts).astype(np.int32)
    slave_xyz = np.vstack(s_xyz_parts)

    # Sort canonically by global vertex ID to match single-process PeriodicBC.from_matching_boundaries.
    m_ord = np.argsort(master_gids, kind="mergesort")
    master_gids = master_gids[m_ord]
    master_xyz = master_xyz[m_ord]

    s_ord = np.argsort(slave_gids, kind="mergesort")
    slave_gids = slave_gids[s_ord]
    slave_xyz = slave_xyz[s_ord]

    if master_gids.shape[0] != slave_gids.shape[0]:
        raise ValueError(
            f"Periodic boundaries have mismatched global node counts across ranks: "
            f"master={master_gids.shape[0]}, slave={slave_gids.shape[0]}."
        )

    shift_vec = np.asarray(shift, dtype=np.float64).reshape(1, dim)
    tree = cKDTree(master_xyz + shift_vec)
    dists, match_idx = tree.query(slave_xyz, k=1)
    if float(np.max(dists)) > tol:
        raise ValueError(
            f"Failed to match distributed periodic boundary nodes within tol={tol} "
            f"(max mismatch={float(np.max(dists)):.3e})."
        )
    if np.unique(match_idx).size != master_gids.shape[0]:
        raise ValueError("Distributed periodic boundary node matching is not one-to-one.")

    matched_masters = master_gids[match_idx]
    pbc = PeriodicBC(
        slave_nodes=slave_gids,
        master_nodes=matched_masters,
        components=None if components is None else tuple(int(c) for c in components),
        offset=offset,
    )
    object.__setattr__(pbc, "_is_global_vertices", True)
    return pbc


__all__ = [
    "PartitionMethod",
    "SubdomainMesh",
    "DomainDecomposition",
    "partition_cells",
    "decompose_mesh",
    "subdomains_from_cell_partition",
    "negotiate_subdomain_mesh",
    "exterior_boundary_facet_blocks",
    "exterior_boundary_vertices",
    "match_periodic_boundaries_distributed",
]
