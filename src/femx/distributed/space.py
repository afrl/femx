"""Distributed finite element function space wrapping rank-local ``FunctionSpace`` and ``DistributedPartition``."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from jetsci.distributed import (
    Communicator,
    DistributedPartition,
    gather_distributed_vector,
    halo_exchange_reverse_add,
    scatter_global_vector,
)
from jetsci.distributed.primitives import _raw_halo_exchange_with_anchor

from ..fem.bcs import MultiPointConstraint
from ..fem.hanging import (
    _EdgeEntity,
    _FaceEntity,
    _discover_edge_hierarchy,
    _discover_face_hierarchy_3d,
    _get_modal_restriction_rule,
    _get_quad_total_degree_restriction_rule,
    _invert_edge_xi,
    _invert_face_xi,
    _orient_quad_face_to_canonical,
    _orient_tri_face_to_canonical,
)
from ..fem.space import ElementBatch, FunctionSpace
from ..mesh.mesh import CellBlock, _CELL_EDGE_PAIRS
from ..reference.basis import TrialBasis
from ..reference.elements import CellType, ReferenceElement, get_reference_element
from ..reference.learned_quadrature import LearnedQuadrature
from ..reference.quadrature import QuadratureRule
from .partition import SubdomainMesh, _allgather_pyobj, negotiate_subdomain_mesh

_T = TypeVar("_T")
_BatchKey = CellType | tuple[CellType, int]


def _filter_mapping_for_blocks(
    arg: _T | Mapping[_BatchKey, _T] | None,
    blocks: tuple[CellBlock, ...],
) -> _T | Mapping[_BatchKey, _T] | None:
    """Filter a mixed-mesh batch ``Mapping`` down to keys present on ``blocks``."""
    if arg is None or not isinstance(arg, Mapping):
        return arg
    valid_keys: set[Any] = set()
    for blk in blocks:
        valid_keys.add(blk.cell_type)
        valid_keys.add((blk.cell_type, blk.degree))
    return {k: v for k, v in arg.items() if k in valid_keys}


def _collect_peer_coupled_halo_dofs(
    comm: Any,
    global_dof_owner: np.ndarray,
    global_dof_blocks: Sequence[np.ndarray],
    extra_needed_gids: np.ndarray | None = None,
) -> np.ndarray:
    """Discover all non-owned global DOFs coupled to each rank's owned rows by peer elements."""
    size = int(comm.size)
    my_rank = int(comm.rank)
    if size <= 1:
        return np.empty((0,), dtype=np.int32)

    for_peer: dict[int, list[np.ndarray]] = {}
    for blk in global_dof_blocks:
        arr = np.asarray(blk, dtype=np.int32)
        if arr.ndim != 2 or arr.size == 0:
            continue
        valid_rows = np.all(arr >= 0, axis=1)
        if not np.all(valid_rows):
            # Handle rows with negative padding individually if present
            for row in arr[~valid_rows]:
                v_row = row[row >= 0]
                if v_row.size < 2:
                    continue
                ow = global_dof_owner[v_row]
                for q in np.unique(ow):
                    q_int = int(q)
                    if q_int == my_rank:
                        continue
                    non_q = v_row[ow != q_int]
                    if non_q.size > 0:
                        for_peer.setdefault(q_int, []).append(non_q)
            arr = arr[valid_rows]
            if arr.size == 0:
                continue

        owners = global_dof_owner[arr]
        border_mask = np.any(owners != my_rank, axis=1)
        if not np.any(border_mask):
            continue
        b_elems = arr[border_mask]
        b_owners = owners[border_mask]
        peer_ranks = np.unique(b_owners)
        for q in peer_ranks:
            q_int = int(q)
            if q_int == my_rank:
                continue
            sel_q = np.any(b_owners == q_int, axis=1)
            cands = np.unique(b_elems[sel_q])
            non_q = cands[global_dof_owner[cands] != q_int]
            if non_q.size > 0:
                for_peer.setdefault(q_int, []).append(non_q.astype(np.int32))

    packed_out: dict[int, np.ndarray] = {
        q: np.unique(np.concatenate(parts)).astype(np.int32)
        for q, parts in for_peer.items()
    }
    all_packed = _allgather_pyobj(comm, packed_out)

    incoming: list[np.ndarray] = []
    if extra_needed_gids is not None and extra_needed_gids.size > 0:
        ext = np.asarray(extra_needed_gids, dtype=np.int32).ravel()
        ext = ext[(ext >= 0) & (global_dof_owner[ext] != my_rank)]
        if ext.size > 0:
            incoming.append(ext)
    for r_dict in all_packed:
        arr_in = r_dict.get(my_rank)
        if arr_in is not None and arr_in.size > 0:
            incoming.append(arr_in)

    if not incoming:
        return np.empty((0,), dtype=np.int32)
    return np.unique(np.concatenate(incoming)).astype(np.int32)


def _build_collective_hp_constraints(
    subdomain: SubdomainMesh,
    comm: Any,
    n_components: int,
    n_dofs_per_node: int,
    *,
    tol: float = 1e-10,
) -> tuple[MultiPointConstraint, ...]:
    """Collectively discover intra-rank and inter-rank hanging / mixed-$p$ MPCs in global DOFs."""
    mesh = subdomain.mesh
    td = mesh.topological_dim
    if td <= 1:
        return ()

    g_verts = subdomain.global_vertex_ids
    verts_loc = mesh.vertices
    dim = mesh.dim

    # Extract local edge and face maps keyed by GLOBAL vertex IDs, plus raw facet counts.
    loc_edge_map: dict[tuple[int, int], _EdgeEntity] = {}
    loc_face_map: dict[tuple[Any, ...], _FaceEntity] = {}
    raw_facet_counts: dict[tuple[int, ...], int] = {}

    for blk in mesh.cell_blocks:
        if blk.n_cells == 0:
            continue
        ct = blk.cell_type
        deg = blk.degree
        ref = get_reference_element(ct, deg)
        epairs = _CELL_EDGE_PAIRS[ct]
        eloc = ref.edge_local_nodes
        g_cells = g_verts[blk.cells]
        fct = ct.facet_cell_type
        n_fc = 1 if fct is None else fct.n_vertices

        for e_idx in range(blk.n_cells):
            row = g_cells[e_idx]
            for lf_nodes in ref.facet_local_nodes:
                s_fc = tuple(sorted(int(row[lf_nodes[i]]) for i in range(n_fc)))
                raw_facet_counts[s_fc] = raw_facet_counts.get(s_fc, 0) + 1

            for ep_i, (a_i, b_i) in enumerate(epairs):
                v0, v1 = int(row[a_i]), int(row[b_i])
                int_loc = eloc[ep_i]
                if v0 < v1:
                    ekey = (v0, v1)
                    enodes = (v0, v1, *(int(row[k]) for k in int_loc))
                else:
                    ekey = (v1, v0)
                    enodes = (v1, v0, *(int(row[k]) for k in reversed(int_loc)))
                ent = loc_edge_map.get(ekey)
                if ent is None:
                    ent = _EdgeEntity(corners=ekey, min_cell_degree=deg)
                    loc_edge_map[ekey] = ent
                ent.add_rep(deg, enodes, deg)

            if td == 3 and fct is not None:
                for lf_nodes in ref.facet_local_nodes:
                    raw_f = [int(row[k]) for k in lf_nodes]
                    if fct == CellType.TRIANGLE:
                        canon_c, canon_nodes = _orient_tri_face_to_canonical(raw_f, deg)
                        u0, u1, u2 = canon_c
                        fkey: tuple[Any, ...] = ("tri", u0, u1, u2)
                        f_edges: tuple[tuple[int, int], ...] = ((u0, u1), (u1, u2), (u0, u2))
                    else:
                        canon_q, canon_nodes = _orient_quad_face_to_canonical(raw_f, deg)
                        q0, q1, q2, q3 = canon_q
                        fkey = ("quad", q0, q1, q2, q3)
                        f_edges = (
                            (min(q0, q1), max(q0, q1)),
                            (min(q1, q2), max(q1, q2)),
                            (min(q2, q3), max(q2, q3)),
                            (min(q3, q0), max(q3, q0)),
                        )
                        canon_c = canon_q  # type: ignore[assignment]
                    fent = loc_face_map.get(fkey)
                    if fent is None:
                        fent = _FaceEntity(
                            fkey=fkey,
                            cell_type=fct,
                            corners=canon_c,
                            bounding_edges=f_edges,
                            min_cell_degree=deg,
                        )
                        loc_face_map[fkey] = fent
                    fent.add_rep(deg, canon_nodes, deg)

    # Select candidate interface / non-conforming / mixed-p entities on this rank.
    cand_fkeys: set[tuple[Any, ...]] = set()
    cand_ekeys: set[tuple[int, int]] = set()
    single_facets = {k for k, cnt in raw_facet_counts.items() if cnt == 1}

    if td == 2:
        for ek, ent in loc_edge_map.items():
            is_mixed = len(ent.reps_by_degree) > 1 or any(
                len(v) > 1 for v in ent.reps_by_degree.values()
            )
            if ek in single_facets or is_mixed:
                cand_ekeys.add(ek)
    else:
        for fk, fent in loc_face_map.items():
            s_fc = tuple(sorted(fent.corners))
            is_mixed_f = len(fent.reps_by_degree) > 1 or any(
                len(v) > 1 for v in fent.reps_by_degree.values()
            )
            if s_fc in single_facets or is_mixed_f:
                cand_fkeys.add(fk)
                cand_ekeys.update(fent.bounding_edges)
        for ek, ent in loc_edge_map.items():
            is_mixed_e = len(ent.reps_by_degree) > 1 or any(
                len(v) > 1 for v in ent.reps_by_degree.values()
            )
            if is_mixed_e:
                cand_ekeys.add(ek)
        # Propagate sub-entity degree dominance from any local face touching a candidate edge
        for fk, fent in loc_face_map.items():
            if fk not in cand_fkeys and any(be in cand_ekeys for be in fent.bounding_edges):
                cand_fkeys.add(fk)
                cand_ekeys.update(fent.bounding_edges)

    ref_gvs: set[int] = set()
    edges_pkt: list[tuple[tuple[int, int], int, dict[int, list[tuple[int, ...]]]]] = []
    for ek in sorted(cand_ekeys):
        ent = loc_edge_map[ek]
        edges_pkt.append((ek, ent.min_cell_degree, ent.reps_by_degree))
        for rlist in ent.reps_by_degree.values():
            for rep in rlist:
                ref_gvs.update(rep)

    faces_pkt: list[
        tuple[tuple[Any, ...], CellType, tuple[int, ...], tuple[tuple[int, int], ...], int, dict[int, list[tuple[int, ...]]]]
    ] = []
    for fk in sorted(cand_fkeys):
        fent = loc_face_map[fk]
        faces_pkt.append(
            (fk, fent.cell_type, fent.corners, fent.bounding_edges, fent.min_cell_degree, fent.reps_by_degree)
        )
        for rlist in fent.reps_by_degree.values():
            for rep in rlist:
                ref_gvs.update(rep)

    if ref_gvs:
        g2l = np.full((subdomain.n_global_vertices,), -1, dtype=np.int32)
        if g_verts.size > 0:
            g2l[g_verts] = np.arange(g_verts.shape[0], dtype=np.int32)
        ref_arr = np.asarray(sorted(ref_gvs), dtype=np.int32)
        loc_idx = g2l[ref_arr]
        valid = loc_idx >= 0
        pkt_gids = ref_arr[valid]
        pkt_xyz = verts_loc[loc_idx[valid]].astype(np.float64)
    else:
        pkt_gids = np.empty((0,), dtype=np.int32)
        pkt_xyz = np.empty((0, dim), dtype=np.float64)

    all_pkts = _allgather_pyobj(comm, (edges_pkt, faces_pkt, pkt_gids, pkt_xyz))

    coord_lu: dict[int, np.ndarray] = {}
    for _, _, gids_r, xyz_r in all_pkts:
        for idx_k, gv in enumerate(gids_r.tolist()):
            if gv not in coord_lu:
                coord_lu[gv] = xyz_r[idx_k]
    if not coord_lu:
        return ()

    # Order-preserving compact vertex map (gv_a < gv_b <=> comp_a < comp_b)
    sorted_gvs = np.asarray(sorted(coord_lu.keys()), dtype=np.int32)
    gv_to_c = {int(gv): i for i, gv in enumerate(sorted_gvs.tolist())}
    comp_verts = np.vstack([coord_lu[int(gv)] for gv in sorted_gvs.tolist()])

    edge_map: dict[tuple[int, int], _EdgeEntity] = {}
    face_map: dict[tuple[Any, ...], _FaceEntity] = {}

    for e_list, f_list, _, _ in all_pkts:
        for (u0, u1), min_deg, reps_dict in e_list:
            ek_c = (gv_to_c[u0], gv_to_c[u1])
            ent_m = edge_map.get(ek_c)
            if ent_m is None:
                ent_m = _EdgeEntity(corners=ek_c, min_cell_degree=min_deg)
                edge_map[ek_c] = ent_m
            elif min_deg < ent_m.min_cell_degree:
                ent_m.min_cell_degree = min_deg
            for deg_r, rlist in sorted(reps_dict.items()):
                for rep in rlist:
                    ent_m.add_rep(deg_r, tuple(gv_to_c[v] for v in rep), min_deg)

        for fk_orig, fct, corners_o, bedges_o, min_deg, reps_dict in f_list:
            corners_c = tuple(gv_to_c[v] for v in corners_o)
            fk_c: tuple[Any, ...] = (fk_orig[0], *corners_c)
            bedges_c = tuple((gv_to_c[a], gv_to_c[b]) for a, b in bedges_o)
            fent_m = face_map.get(fk_c)
            if fent_m is None:
                fent_m = _FaceEntity(
                    fkey=fk_c,
                    cell_type=fct,
                    corners=corners_c,
                    bounding_edges=bedges_c,
                    min_cell_degree=min_deg,
                )
                face_map[fk_c] = fent_m
            elif min_deg < fent_m.min_cell_degree:
                fent_m.min_cell_degree = min_deg
            for deg_r, rlist in sorted(reps_dict.items()):
                for rep in rlist:
                    fent_m.add_rep(deg_r, tuple(gv_to_c[v] for v in rep), min_deg)

    return _solve_hp_mpcs_from_compact_maps(
        td=td,
        vertices=comp_verts,
        comp_to_global_vid=sorted_gvs,
        edge_map=edge_map,
        face_map=face_map,
        n_comp=int(n_components),
        n_dpn=int(n_dofs_per_node),
        tol=tol,
    )


def _solve_hp_mpcs_from_compact_maps(
    *,
    td: int,
    vertices: np.ndarray,
    comp_to_global_vid: np.ndarray,
    edge_map: dict[tuple[int, int], _EdgeEntity],
    face_map: dict[tuple[Any, ...], _FaceEntity],
    n_comp: int,
    n_dpn: int,
    tol: float,
) -> tuple[MultiPointConstraint, ...]:
    """Run Steps 1-5 of ``build_hp_constraints`` over order-preserving compact entities."""
    edge_descendants, edge_root = _discover_edge_hierarchy(vertices, edge_map, tol)

    quad_two_tri_splits: list[
        tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...], tuple[int, int]]
    ] = []
    split_tri_fkeys: set[tuple[Any, ...]] = set()
    stitched_skip_fkeys: set[tuple[Any, ...]] = set()
    if td == 3:
        for fk, fent in face_map.items():
            if fent.cell_type != CellType.QUAD:
                continue
            q0, q1, q2, q3 = fent.corners
            t_a1 = ("tri", *sorted((q0, q1, q2)))
            t_a2 = ("tri", *sorted((q0, q2, q3)))
            t_b1 = ("tri", *sorted((q0, q1, q3)))
            t_b2 = ("tri", *sorted((q1, q2, q3)))
            pair: tuple[tuple[Any, ...], tuple[Any, ...], tuple[int, int]] | None = None
            if t_a1 in face_map and t_a2 in face_map:
                pair = (t_a1, t_a2, (min(q0, q2), max(q0, q2)))
            elif t_b1 in face_map and t_b2 in face_map:
                pair = (t_b1, t_b2, (min(q1, q3), max(q1, q3)))
            if pair is None:
                continue
            ft1, ft2, diag_ek = pair
            stitched_skip_fkeys.update((fk, ft1, ft2))
            all_d = (
                set(fent.reps_by_degree.keys())
                | set(face_map[ft1].reps_by_degree.keys())
                | set(face_map[ft2].reps_by_degree.keys())
            )
            if all_d == {1}:
                continue
            quad_two_tri_splits.append((fk, ft1, ft2, diag_ek))
            split_tri_fkeys.update((ft1, ft2))

        face_descendants, face_root, face_cross_edges = _discover_face_hierarchy_3d(
            vertices, face_map, edge_map, edge_root, tol, skip_fkeys=stitched_skip_fkeys
        )
    else:
        face_descendants, face_root, face_cross_edges = {}, {}, {}

    has_mixed_e = any(
        len(ent.reps_by_degree) > 1 or any(len(v) > 1 for v in ent.reps_by_degree.values())
        for ent in edge_map.values()
    )
    has_mixed_f = any(
        len(fent.reps_by_degree) > 1 or any(len(v) > 1 for v in fent.reps_by_degree.values())
        for fent in face_map.values()
    )
    if (
        not edge_descendants
        and not face_descendants
        and not quad_two_tri_splits
        and not has_mixed_e
        and not has_mixed_f
    ):
        return ()

    face_p_eff: dict[tuple[Any, ...], int] = {}
    split_quad_p_eff: dict[tuple[Any, ...], int] = {}
    if td == 3:
        for fk, fent in face_map.items():
            if fk in face_root or fk in split_tri_fkeys:
                continue
            p_m = fent.min_cell_degree
            for df in face_descendants.get(fk, ()):
                p_m = min(p_m, face_map[df].min_cell_degree)
            for ce in face_cross_edges.get(fk, ()):
                p_m = min(p_m, edge_map[ce].min_cell_degree)
            face_p_eff[fk] = p_m
        for fq, ft1, ft2, diag_ek in quad_two_tri_splits:
            p_m = min(
                face_map[fq].min_cell_degree,
                face_map[ft1].min_cell_degree,
                face_map[ft2].min_cell_degree,
            )
            if diag_ek in edge_map:
                p_m = min(p_m, edge_map[diag_ek].min_cell_degree)
            split_quad_p_eff[fq] = p_m
            face_p_eff[fq] = p_m

    edge_p_eff: dict[tuple[int, int], int] = {}
    for ek, ent in edge_map.items():
        if ek in edge_root:
            continue
        p_m = ent.min_cell_degree
        for de in edge_descendants.get(ek, ()):
            p_m = min(p_m, edge_map[de].min_cell_degree)
        edge_p_eff[ek] = p_m

    split_diag_min_p: dict[tuple[int, int], int] = {}
    if td == 3:
        for fk, p_f in face_p_eff.items():
            for be in face_map[fk].bounding_edges:
                r_be = edge_root.get(be, be)
                if r_be in edge_p_eff and p_f < edge_p_eff[r_be]:
                    edge_p_eff[r_be] = p_f
        for fq, _, _, diag_ek in quad_two_tri_splits:
            p_f = split_quad_p_eff[fq]
            r_diag = edge_root.get(diag_ek, diag_ek)
            if r_diag in edge_p_eff and p_f < edge_p_eff[r_diag]:
                edge_p_eff[r_diag] = p_f
            prev_p = split_diag_min_p.get(diag_ek)
            if prev_p is None or p_f < prev_p:
                split_diag_min_p[diag_ek] = p_f

    stride = n_dpn * n_comp
    mpcs: list[MultiPointConstraint] = []
    assigned_nodes: set[int] = set()

    def _emit_node_mpc(
        dep_c: int,
        indep_cs: Sequence[int],
        weights: Sequence[float],
        *,
        allow_shared_pivot: bool = False,
    ) -> None:
        if (not allow_shared_pivot) and dep_c in assigned_nodes:
            return
        merged: dict[int, float] = {}
        for in_c, w in zip(indep_cs, weights):
            if abs(float(w)) > 1e-14:
                merged[int(in_c)] = merged.get(int(in_c), 0.0) + float(w)
        ind_clean = tuple(k for k, v in merged.items() if abs(v) > 1e-14)
        wts_clean = tuple(merged[k] for k in ind_clean)
        if len(ind_clean) == 1 and ind_clean[0] == dep_c and abs(wts_clean[0] - 1.0) <= 1e-13:
            return
        assigned_nodes.add(dep_c)
        dep_gv = int(comp_to_global_vid[dep_c])
        ind_gvs = tuple(int(comp_to_global_vid[k]) for k in ind_clean)
        for slot in range(n_dpn):
            for comp in range(n_comp):
                d_dof = dep_gv * stride + slot * n_comp + comp
                if slot == 0:
                    i_dofs = tuple(igv * stride + comp for igv in ind_gvs)
                    mpcs.append(
                        MultiPointConstraint(
                            dependent_dof=d_dof,
                            independent_dofs=i_dofs,
                            weights=wts_clean,
                            offset=0.0,
                        )
                    )
                else:
                    mpcs.append(
                        MultiPointConstraint(
                            dependent_dof=d_dof,
                            independent_dofs=(),
                            weights=(),
                            offset=0.0,
                        )
                    )

    for ek in sorted(edge_p_eff.keys()):
        ent = edge_map[ek]
        p_eff = edge_p_eff[ek]
        p_c = min(ent.reps_by_degree.keys())
        if ek in split_diag_min_p and p_c > split_diag_min_p[ek]:
            continue
        master_nodes = ent.reps_by_degree[p_c][0]
        master_set = set(master_nodes)
        if p_c > p_eff:
            rule = _get_modal_restriction_rule(CellType.INTERVAL, p_c, p_eff)
            if rule is not None:
                dep_loc, indep_loc, W = rule
                indep_g = [master_nodes[i] for i in indep_loc]
                for r_i, dl in enumerate(dep_loc):
                    _emit_node_mpc(master_nodes[dl], indep_g, W[r_i])

        slaves: list[int] = []
        for deg_r, rep_list in sorted(ent.reps_by_degree.items()):
            for rep in rep_list[(1 if deg_r == p_c else 0) :]:
                for nid in rep:
                    if nid not in master_set and nid not in assigned_nodes:
                        slaves.append(nid)
        for de in edge_descendants.get(ek, ()):
            for _, rep_list in sorted(edge_map[de].reps_by_degree.items()):
                for rep in rep_list:
                    for nid in rep:
                        if nid not in master_set and nid not in assigned_nodes:
                            slaves.append(nid)
        if slaves:
            uniq_s = list(dict.fromkeys(slaves))
            xi_s = _invert_edge_xi(vertices[list(master_nodes)], p_c, vertices[uniq_s])
            phi_s, _ = get_reference_element(CellType.INTERVAL, p_c).tabulate(xi_s)
            for s_i, snid in enumerate(uniq_s):
                _emit_node_mpc(snid, master_nodes, phi_s[s_i])

    split_quad_fkeys = {fq for fq, _, _, _ in quad_two_tri_splits}
    if td == 3 and quad_two_tri_splits:
        for fq, ft1, ft2, diag_ek in quad_two_tri_splits:
            qent = face_map[fq]
            p_eff = split_quad_p_eff[fq]
            p_q = min(qent.reps_by_degree.keys())
            q_master = qent.reps_by_degree[p_q][0]
            q_master_set = set(q_master)
            q_rule = _get_quad_total_degree_restriction_rule(p_q, p_eff)
            if q_rule is not None:
                dep_loc, indep_loc, W = q_rule
                indep_g = [q_master[i] for i in indep_loc]
                for r_i, dl in enumerate(dep_loc):
                    _emit_node_mpc(
                        q_master[dl], indep_g, W[r_i], allow_shared_pivot=True
                    )
            slaves_q: list[int] = []
            for deg_r, rep_list in sorted(qent.reps_by_degree.items()):
                for rep in rep_list[(1 if deg_r == p_q else 0) :]:
                    for nid in rep:
                        if nid not in q_master_set and nid not in assigned_nodes:
                            slaves_q.append(nid)
            if diag_ek in edge_map:
                for _, rep_list in sorted(edge_map[diag_ek].reps_by_degree.items()):
                    for rep in rep_list:
                        for nid in rep:
                            if nid not in q_master_set and nid not in assigned_nodes:
                                slaves_q.append(nid)
            for ft in (ft1, ft2):
                for _, rep_list in sorted(face_map[ft].reps_by_degree.items()):
                    for rep in rep_list:
                        for nid in rep:
                            if nid not in q_master_set and nid not in assigned_nodes:
                                slaves_q.append(nid)
            if slaves_q:
                uniq_s = list(dict.fromkeys(slaves_q))
                xi_s = _invert_face_xi(
                    CellType.QUAD, vertices[list(q_master)], p_q, vertices[uniq_s]
                )
                phi_s, _ = get_reference_element(CellType.QUAD, p_q).tabulate(xi_s)
                for s_i, snid in enumerate(uniq_s):
                    _emit_node_mpc(snid, q_master, phi_s[s_i])

    if td == 3:
        for fk in sorted(face_p_eff.keys()):
            if fk in split_quad_fkeys:
                continue
            fent = face_map[fk]
            p_eff = face_p_eff[fk]
            p_c = min(fent.reps_by_degree.keys())
            master_nodes = fent.reps_by_degree[p_c][0]
            master_set = set(master_nodes)
            if p_c > p_eff:
                rule = _get_modal_restriction_rule(fent.cell_type, p_c, p_eff)
                if rule is not None:
                    dep_loc, indep_loc, W = rule
                    indep_g = [master_nodes[i] for i in indep_loc]
                    for r_i, dl in enumerate(dep_loc):
                        _emit_node_mpc(master_nodes[dl], indep_g, W[r_i])
            slaves_f: list[int] = []
            for deg_r, rep_list in sorted(fent.reps_by_degree.items()):
                for rep in rep_list[(1 if deg_r == p_c else 0) :]:
                    for nid in rep:
                        if nid not in master_set and nid not in assigned_nodes:
                            slaves_f.append(nid)
            for ce in face_cross_edges.get(fk, ()):
                for _, rep_list in sorted(edge_map[ce].reps_by_degree.items()):
                    for rep in rep_list:
                        for nid in rep:
                            if nid not in master_set and nid not in assigned_nodes:
                                slaves_f.append(nid)
            for df in face_descendants.get(fk, ()):
                for _, rep_list in sorted(face_map[df].reps_by_degree.items()):
                    for rep in rep_list:
                        for nid in rep:
                            if nid not in master_set and nid not in assigned_nodes:
                                slaves_f.append(nid)
            if slaves_f:
                uniq_s = list(dict.fromkeys(slaves_f))
                xi_s = _invert_face_xi(
                    fent.cell_type, vertices[list(master_nodes)], p_c, vertices[uniq_s]
                )
                phi_s, _ = get_reference_element(fent.cell_type, p_c).tabulate(xi_s)
                for s_i, snid in enumerate(uniq_s):
                    _emit_node_mpc(snid, master_nodes, phi_s[s_i])

    return tuple(mpcs)


def _build_distributed_xfem_local_space(
    subdomain: SubdomainMesh,
    comm: Any,
    base_local_space: FunctionSpace,
    enrichments: Sequence[Any],
    *,
    level_set: Any = None,
    quadrature_degree: Any = None,
    n_subrefinements: int | None = None,
    snap_tol: float = 1e-12,
    enforce_hanging_constraints: bool = True,
    hierarchy: Any = None,
    global_xfem_space: Any = None,
    elements_are_global: bool = False,
) -> tuple[Any, int, np.ndarray, np.ndarray, np.ndarray, tuple[Any, ...], Any]:
    """Build rank-local ``XFEMSpace`` with globally synchronized enrichment records and DOF IDs."""
    from ..xfem.cut_quadrature import build_cut_quadrature
    from ..xfem.enrichment import (
        CrackTipBranchEnrichment,
        CustomEnrichment,
        EnrichmentRecord,
        HEX_FACE_SPECS,
        HeavisideEnrichment,
        RidgeEnrichment,
    )
    from ..xfem.levelset import (
        CUT,
        TIP,
        UNCUT_NEG,
        UNCUT_POS,
        CrackLevelSet,
        ElementClassification,
        LevelSetGeometry,
    )
    from ..xfem.space import XFEMSpace, _build_multi_levelset_cut_quadrature

    rk = int(comm.rank)
    u_comp = int(base_local_space.n_components)
    loc_mesh = subdomain.mesh
    g_verts = subdomain.global_vertex_ids
    g_cids = subdomain.global_cell_ids
    n_gverts = int(subdomain.n_global_vertices)
    n_gcells = int(subdomain.n_global_cells)
    v_owner = subdomain.vertex_owner

    src_enrs = global_xfem_space.enrichments if global_xfem_space is not None else enrichments
    copied_enrs: list[Any] = []
    for orig_e, cur_e in zip(src_enrs, enrichments):
        copy_e = copy.copy(cur_e)
        copy_e._source_enrichment_id = getattr(
            orig_e, "_source_enrichment_id", id(orig_e)
        )
        copied_enrs.append(copy_e)
    enr_tuple = tuple(copied_enrs)

    ls_list: list[Any] = []
    ls_id_to_idx: dict[int, int] = {}
    if level_set is not None:
        ls_inputs = (
            (level_set,)
            if isinstance(level_set, LevelSetGeometry) or not isinstance(level_set, Sequence)
            else tuple(level_set)
        )
        for ls_in in ls_inputs:
            if ls_in is not None and id(ls_in) not in ls_id_to_idx:
                ls_id_to_idx[id(ls_in)] = len(ls_list)
                ls_list.append(ls_in)
    for orig_e, copy_e in zip(src_enrs, enr_tuple):
        if orig_e.level_set is not None and id(orig_e.level_set) not in ls_id_to_idx:
            ls_id_to_idx[id(orig_e.level_set)] = len(ls_list)
            ls_list.append(orig_e.level_set)
        if copy_e.level_set is not None and id(copy_e.level_set) not in ls_id_to_idx:
            ls_id_to_idx[id(copy_e.level_set)] = ls_id_to_idx[id(orig_e.level_set)]
    level_sets = tuple(ls_list)

    # 1. Synchronize global vertex coordinates, global h_vert, cell owners, & 3D HEX-TET splits
    owned_gv = subdomain.owned_global_vertex_ids
    owned_xyz = np.asarray(loc_mesh.vertices[: subdomain.n_owned_vertices], dtype=np.float64)
    h_sum_loc = np.zeros((loc_mesh.n_vertices,), dtype=np.float64)
    h_cnt_loc = np.zeros((loc_mesh.n_vertices,), dtype=np.int32)
    tet_faces_loc: list[tuple[int, int, int]] = []
    for blk in loc_mesh.cell_blocks:
        if blk.n_cells == 0:
            continue
        nc = blk.cell_type.n_vertices
        cc = loc_mesh.vertices[blk.cells[:, :nc]]
        hc = np.linalg.norm(np.max(cc, axis=1) - np.min(cc, axis=1), axis=-1)
        for a in range(blk.n_nodes_per_cell):
            np.add.at(h_sum_loc, blk.cells[:, a], hc)
            np.add.at(h_cnt_loc, blk.cells[:, a], 1)
        if loc_mesh.topological_dim == 3 and blk.cell_type == CellType.TETRAHEDRON:
            gc4 = g_verts[blk.cells[:, :4]]
            for r4 in gc4:
                p0, p1, p2, p3 = int(r4[0]), int(r4[1]), int(r4[2]), int(r4[3])
                for fa, fb, fc in ((p0, p1, p2), (p0, p1, p3), (p1, p2, p3), (p0, p2, p3)):
                    u0, u1, u2 = sorted((fa, fb, fc))
                    tet_faces_loc.append((u0, u1, u2))

    geom_pkts = _allgather_pyobj(
        comm, (owned_gv, owned_xyz, g_verts, h_sum_loc, h_cnt_loc, g_cids, tet_faces_loc)
    )
    dim = loc_mesh.dim
    g_coords = np.zeros((n_gverts, dim), dtype=np.float64)
    h_sum_g = np.zeros((n_gverts,), dtype=np.float64)
    h_cnt_g = np.zeros((n_gverts,), dtype=np.int32)
    g_cell_owner = np.zeros((max(n_gcells, 1),), dtype=np.int32)
    all_tet_faces: set[tuple[int, int, int]] = set()
    for r_i, (ogv_r, oxyz_r, gv_r, hs_r, hc_r, gc_r, tf_r) in enumerate(geom_pkts):
        if ogv_r.size > 0:
            g_coords[ogv_r] = oxyz_r
        if gv_r.size > 0:
            np.add.at(h_sum_g, gv_r, hs_r)
            np.add.at(h_cnt_g, gv_r, hc_r)
        if gc_r.size > 0:
            g_cell_owner[gc_r] = r_i
        if tf_r:
            all_tet_faces.update(tf_r)

    pos_h = h_cnt_g > 0
    h_vert_glob = np.ones((n_gverts,), dtype=np.float64)
    if np.any(pos_h):
        h_vert_glob[pos_h] = h_sum_g[pos_h] / h_cnt_g[pos_h]
        med_h = float(np.median(h_vert_glob[pos_h]))
        h_vert_glob[~pos_h] = med_h if med_h > 0.0 else 1.0
    h_vert_loc = h_vert_glob[g_verts] if g_verts.size > 0 else np.empty((0,), dtype=np.float64)

    loc_hex_split: dict[tuple[int, ...], tuple[int, int, int, int, int, int]] = {}
    if all_tet_faces and loc_mesh.topological_dim == 3:
        for cb in loc_mesh.cell_blocks:
            if cb.cell_type != CellType.HEXAHEDRON or cb.n_cells == 0:
                continue
            for row in cb.cells[:, :8]:
                loc_k8 = tuple(int(v) for v in row)
                gk8 = tuple(int(g_verts[v]) for v in row)
                codes: list[int] = []
                any_sp = False
                for c0, c1, c2, c3, _, _, _, _ in HEX_FACE_SPECS:
                    q0, q1, q2, q3 = gk8[c0], gk8[c1], gk8[c2], gk8[c3]
                    if tuple(sorted((q0, q1, q2))) in all_tet_faces and tuple(sorted((q0, q2, q3))) in all_tet_faces:
                        codes.append(1)
                        any_sp = True
                    elif tuple(sorted((q0, q1, q3))) in all_tet_faces and tuple(sorted((q1, q2, q3))) in all_tet_faces:
                        codes.append(-1)
                        any_sp = True
                    else:
                        codes.append(0)
                if any_sp:
                    loc_hex_split[loc_k8] = (codes[0], codes[1], codes[2], codes[3], codes[4], codes[5])

    # 2. Classify elements locally & synchronize global cell statuses
    loc_classifications: list[ElementClassification] = []
    glob_nodal_phis: list[np.ndarray] = []
    glob_cell_statuses: list[np.ndarray] = []
    is_cut_loc = np.zeros((loc_mesh.n_cells,), dtype=bool)
    is_tip_loc = np.zeros((loc_mesh.n_cells,), dtype=bool)

    for ls in level_sets:
        phi_raw_g = ls.evaluate_host(g_coords).ravel() if n_gverts > 0 else np.empty((0,), dtype=np.float64)
        n_phi_g = np.where(np.abs(phi_raw_g) <= float(snap_tol) * h_vert_glob, 0.0, phi_raw_g)
        n_phi_loc = n_phi_g[g_verts] if g_verts.size > 0 else np.empty((0,), dtype=np.float64)
        n_psi_g: np.ndarray | None = None
        n_psi_loc: np.ndarray | None = None
        if isinstance(ls, CrackLevelSet):
            psi_raw_g = ls.evaluate_front_host(g_coords).ravel() if n_gverts > 0 else np.empty((0,), dtype=np.float64)
            n_psi_g = np.where(np.abs(psi_raw_g) <= float(snap_tol) * h_vert_glob, 0.0, psi_raw_g)
            n_psi_loc = n_psi_g[g_verts] if g_verts.size > 0 else np.empty((0,), dtype=np.float64)

        st_loc = np.empty((loc_mesh.n_cells,), dtype=np.int32)
        for b_idx, blk in enumerate(loc_mesh.cell_blocks):
            s_off, e_off = loc_mesh.block_offsets[b_idx], loc_mesh.block_offsets[b_idx + 1]
            if blk.n_cells == 0:
                continue
            phi_e = n_phi_loc[blk.cells]
            nc = blk.cell_type.n_vertices
            cents = np.mean(loc_mesh.vertices[blk.cells[:, :nc]], axis=1)
            phi_c = ls.evaluate_host(cents).ravel()
            hc = np.mean(h_vert_loc[blk.cells[:, :nc]], axis=1)
            phi_c = np.where(np.abs(phi_c) <= float(snap_tol) * hc, 0.0, phi_c)
            pmin = np.minimum(np.min(phi_e, axis=1), phi_c)
            pmax = np.maximum(np.max(phi_e, axis=1), phi_c)
            sb = np.where(pmin < 0.0, np.where(pmax > 0.0, CUT, UNCUT_NEG), UNCUT_POS)
            if isinstance(ls, CrackLevelSet) and n_psi_loc is not None:
                psi_e = n_psi_loc[blk.cells]
                psi_c = ls.evaluate_front_host(cents).ravel()
                psi_c = np.where(np.abs(psi_c) <= float(snap_tol) * hc, 0.0, psi_c)
                smin = np.minimum(np.min(psi_e, axis=1), psi_c)
                smax = np.maximum(np.max(psi_e, axis=1), psi_c)
                strad = sb == CUT
                ahead_only = smin >= 0.0
                straddles_front = strad & (smin <= 0.0) & (smax >= 0.0)
                uncut_fallback = np.where(phi_c < 0.0, UNCUT_NEG, UNCUT_POS)
                sb = np.where(
                    straddles_front,
                    TIP,
                    np.where(ahead_only & strad, uncut_fallback, sb),
                )
            st_loc[s_off:e_off] = sb.astype(np.int32)

        is_cut_loc |= (st_loc == CUT) | (st_loc == TIP)
        is_tip_loc |= st_loc == TIP
        loc_classifications.append(
            ElementClassification(
                cell_status=st_loc, nodal_phi=n_phi_loc, nodal_psi=n_psi_loc, vertex_h=h_vert_loc
            )
        )
        glob_nodal_phis.append(n_phi_g)
        st_g = np.ones((n_gcells,), dtype=np.int32)
        for gc_r, st_r in _allgather_pyobj(comm, (g_cids, st_loc)):
            if gc_r.size > 0:
                st_g[gc_r] = st_r
        glob_cell_statuses.append(st_g)

    # 3. Build CutElementQuadrature strictly on this rank's local cut cells
    any_curved = any(ls.is_curved for ls in level_sets)
    any_branch = any(isinstance(e, CrackTipBranchEnrichment) for e in enr_tuple)
    eff_subref = (
        (2 if (any_curved and loc_mesh.dim <= 2) else (1 if (any_curved or any_branch) else 0))
        if n_subrefinements is None
        else int(n_subrefinements)
    )
    verts_np = np.asarray(loc_mesh.vertices, dtype=np.float64)
    block_cut_loc_idx: list[np.ndarray] = []
    block_cut_quads: list[Any] = []
    for b_idx, base_batch in enumerate(base_local_space.batches):
        s_off, e_off = loc_mesh.block_offsets[b_idx], loc_mesh.block_offsets[b_idx + 1]
        cut_loc = np.flatnonzero(is_cut_loc[s_off:e_off]).astype(np.int32)
        block_cut_loc_idx.append(cut_loc)
        if cut_loc.size == 0 or not level_sets:
            block_cut_quads.append(None)
            continue
        qdeg_b: int | None = None
        if isinstance(quadrature_degree, Mapping):
            kp = (base_batch.cell_type, base_batch.degree)
            qdeg_b = int(quadrature_degree[kp]) if kp in quadrature_degree else (
                int(quadrature_degree[base_batch.cell_type]) if base_batch.cell_type in quadrature_degree else None
            )
        elif quadrature_degree is not None:
            qdeg_b = int(quadrature_degree)
        if any_branch and qdeg_b is None:
            qdeg_b = max(base_batch.element.default_quadrature_degree() + 4, 6)
        subref_b = (
            0
            if (n_subrefinements is None and base_batch.cell_type == CellType.HEXAHEDRON and not any_branch)
            else eff_subref
        )
        if len(level_sets) == 1:
            cq_b = build_cut_quadrature(
                verts_np, base_batch.cells_np[cut_loc], base_batch.element, level_sets[0],
                quadrature_degree=qdeg_b, n_subrefinements=subref_b, snap_tol=snap_tol,
                is_tip_mask=is_tip_loc[s_off:e_off][cut_loc],
            )
        else:
            cq_b = _build_multi_levelset_cut_quadrature(
                verts_np, base_batch.cells_np[cut_loc], base_batch.element, level_sets,
                quadrature_degree=qdeg_b, n_subrefinements=subref_b, snap_tol=snap_tol,
            )
        block_cut_quads.append(cq_b)

    return _finalize_distributed_xfem_space(
        subdomain=subdomain,
        comm=comm,
        rk=rk,
        u_comp=u_comp,
        base_local_space=base_local_space,
        enr_tuple=enr_tuple,
        level_sets=level_sets,
        ls_id_to_idx=ls_id_to_idx,
        eff_subref=eff_subref,
        snap_tol=snap_tol,
        enforce_hanging_constraints=enforce_hanging_constraints,
        hierarchy=hierarchy,
        g_coords=g_coords,
        h_vert_glob=h_vert_glob,
        h_vert_loc=h_vert_loc,
        g_cell_owner=g_cell_owner,
        v_owner=v_owner,
        loc_hex_split=loc_hex_split,
        loc_classifications=tuple(loc_classifications),
        glob_nodal_phis=glob_nodal_phis,
        glob_cell_statuses=glob_cell_statuses,
        is_cut_loc=is_cut_loc,
        block_cut_loc_idx=block_cut_loc_idx,
        block_cut_quads=block_cut_quads,
        global_xfem_space=global_xfem_space,
        elements_are_global=elements_are_global,
    )


def _finalize_distributed_xfem_space(
    *,
    subdomain: SubdomainMesh,
    comm: Any,
    rk: int,
    u_comp: int,
    base_local_space: FunctionSpace,
    enr_tuple: tuple[Any, ...],
    level_sets: tuple[Any, ...],
    ls_id_to_idx: dict[int, int],
    eff_subref: int,
    snap_tol: float,
    enforce_hanging_constraints: bool,
    hierarchy: Any,
    g_coords: np.ndarray,
    h_vert_glob: np.ndarray,
    h_vert_loc: np.ndarray,
    g_cell_owner: np.ndarray,
    v_owner: np.ndarray,
    loc_hex_split: dict[tuple[int, ...], tuple[int, int, int, int, int, int]],
    loc_classifications: tuple[Any, ...],
    glob_nodal_phis: list[np.ndarray],
    glob_cell_statuses: list[np.ndarray],
    is_cut_loc: np.ndarray,
    block_cut_loc_idx: list[np.ndarray],
    block_cut_quads: list[Any],
    global_xfem_space: Any,
    elements_are_global: bool,
) -> tuple[Any, int, np.ndarray, np.ndarray, np.ndarray, tuple[Any, ...], Any]:
    from ..xfem.cohesive_crack import CohesiveHeavisideEnrichment
    from ..xfem.enrichment import (
        CrackTipBranchEnrichment,
        CustomEnrichment,
        EnrichmentRecord,
        HeavisideEnrichment,
        RidgeEnrichment,
    )
    from ..xfem.levelset import CUT, TIP, CrackLevelSet
    from ..xfem.space import XFEMSpace

    loc_mesh = subdomain.mesh
    g_verts = subdomain.global_vertex_ids
    g_cids = subdomain.global_cell_ids
    n_gverts = int(subdomain.n_global_vertices)
    n_gcells = int(subdomain.n_global_cells)
    g2l_v = np.full((n_gverts,), -1, dtype=np.int32)
    if g_verts.size > 0:
        g2l_v[g_verts] = np.arange(g_verts.shape[0], dtype=np.int32)
    g2l_c = np.full((max(n_gcells, 1),), -1, dtype=np.int32)
    if g_cids.size > 0:
        g2l_c[g_cids] = np.arange(g_cids.shape[0], dtype=np.int32)

    # Configure RidgeEnrichment rank-local masks consistently across ranks
    glob_ridge_cut_corners: dict[int, np.ndarray] = {}
    for e_i, enr in enumerate(enr_tuple):
        if isinstance(enr, RidgeEnrichment):
            ls_idx = ls_id_to_idx[id(enr.level_set)]
            loc_st = loc_classifications[ls_idx].cell_status
            loc_cc_parts: list[np.ndarray] = []
            for b_idx, blk in enumerate(loc_mesh.cell_blocks):
                s_off, e_off = loc_mesh.block_offsets[b_idx], loc_mesh.block_offsets[b_idx + 1]
                cl = np.flatnonzero((loc_st[s_off:e_off] == CUT) | (loc_st[s_off:e_off] == TIP))
                if cl.size > 0:
                    loc_cc_parts.append(g_verts[blk.cells[cl, : blk.cell_type.n_vertices]].ravel())
            loc_cc = np.unique(np.concatenate(loc_cc_parts)).astype(np.int32) if loc_cc_parts else np.empty((0,), dtype=np.int32)
            cc_mask_g = np.zeros((n_gverts,), dtype=bool)
            for cc_r in _allgather_pyobj(comm, loc_cc):
                if cc_r.size > 0:
                    cc_mask_g[cc_r] = True
            glob_ridge_cut_corners[e_i] = cc_mask_g
            cc_mask_loc = cc_mask_g[g_verts] if g_verts.size > 0 else np.empty((0,), dtype=bool)
            act_elem_loc = np.zeros((loc_mesh.n_cells,), dtype=bool)
            if enr.mode == "moes":
                act_elem_loc[:] = (loc_st == CUT) | (loc_st == TIP)
            else:
                for b_idx, blk in enumerate(loc_mesh.cell_blocks):
                    s_off = loc_mesh.block_offsets[b_idx]
                    if blk.n_cells > 0:
                        has_cc = np.any(cc_mask_loc[blk.cells[:, : blk.cell_type.n_vertices]], axis=1)
                        act_elem_loc[s_off : s_off + blk.n_cells] = has_cc
            enr._cut_corner_mask = cc_mask_loc
            enr._active_elem_mask = act_elem_loc
            enr._hex_split_map = loc_hex_split if enr.mode == "moes" else {}

    std_glob_count = n_gverts * u_comp

    if global_xfem_space is not None:
        global_records = tuple(global_xfem_space.enrichment_records)
    else:
        # Collective candidate selection + collective support-volume / Gram Schur filtering
        branch_by_ls: dict[int, np.ndarray] = {}
        raw_cands_g: list[np.ndarray] = [np.empty((0,), dtype=np.int32)] * len(enr_tuple)

        for e_i, enr in enumerate(enr_tuple):
            if isinstance(enr, CrackTipBranchEnrichment):
                ls_idx = ls_id_to_idx[id(enr.level_set)]
                if enr.cutoff_radius is not None:
                    r_v, _ = enr.level_set.polar_coordinates(g_coords)
                    cg = np.flatnonzero(np.asarray(r_v) <= enr.cutoff_radius + 1e-14).astype(np.int32)
                else:
                    loc_st = loc_classifications[ls_idx].cell_status
                    tp = [
                        g_verts[blk.cells[np.flatnonzero(loc_st[loc_mesh.block_offsets[bi] : loc_mesh.block_offsets[bi + 1]] == TIP)]].ravel()
                        for bi, blk in enumerate(loc_mesh.cell_blocks) if blk.n_cells > 0
                    ]
                    loc_tp = np.unique(np.concatenate(tp)).astype(np.int32) if tp else np.empty((0,), dtype=np.int32)
                    all_tp = [a for a in _allgather_pyobj(comm, loc_tp) if a.size > 0]
                    if all_tp:
                        cg = np.unique(np.concatenate(all_tp)).astype(np.int32)
                    else:
                        r_v, _ = enr.level_set.polar_coordinates(g_coords)
                        min_h = float(np.min(h_vert_glob)) if h_vert_glob.size > 0 else 1.0
                        cg = np.flatnonzero(np.asarray(r_v) <= 0.75 * min_h).astype(np.int32)
                raw_cands_g[e_i] = cg
                prev_b = branch_by_ls.get(id(enr.level_set))
                branch_by_ls[id(enr.level_set)] = cg if prev_b is None else np.unique(np.concatenate([prev_b, cg]))

        for e_i, enr in enumerate(enr_tuple):
            if isinstance(enr, CrackTipBranchEnrichment):
                continue
            if isinstance(enr, CohesiveHeavisideEnrichment):
                ls_idx = ls_id_to_idx[id(enr.level_set)]
                loc_st = loc_classifications[ls_idx].cell_status
                cp = [
                    g_verts[
                        blk.cells[
                            np.flatnonzero(
                                (loc_st[loc_mesh.block_offsets[bi] : loc_mesh.block_offsets[bi + 1]] == CUT)
                                | (loc_st[loc_mesh.block_offsets[bi] : loc_mesh.block_offsets[bi + 1]] == TIP)
                            )
                        ]
                    ].ravel()
                    for bi, blk in enumerate(loc_mesh.cell_blocks)
                    if blk.n_cells > 0
                ]
                loc_c = np.unique(np.concatenate(cp)).astype(np.int32) if cp else np.empty((0,), dtype=np.int32)
                all_c = [a for a in _allgather_pyobj(comm, loc_c) if a.size > 0]
                cg = np.unique(np.concatenate(all_c)).astype(np.int32) if all_c else np.empty((0,), dtype=np.int32)
                if cg.size > 0 and isinstance(enr.level_set, CrackLevelSet):
                    psi_cands = enr.level_set.evaluate_front_host(g_coords[cg]).ravel()
                    cg = cg[psi_cands < -float(enr.snap_tol) * h_vert_glob[cg]].astype(np.int32)
                excl = branch_by_ls.get(id(enr.level_set))
                if excl is not None and excl.size > 0 and cg.size > 0:
                    cg = np.setdiff1d(cg, excl, assume_unique=True).astype(np.int32)
                raw_cands_g[e_i] = cg
            elif isinstance(enr, HeavisideEnrichment):
                ls_idx = ls_id_to_idx[id(enr.level_set)]
                loc_st = loc_classifications[ls_idx].cell_status
                cp = [
                    g_verts[blk.cells[np.flatnonzero(loc_st[loc_mesh.block_offsets[bi] : loc_mesh.block_offsets[bi + 1]] == CUT)]].ravel()
                    for bi, blk in enumerate(loc_mesh.cell_blocks) if blk.n_cells > 0
                ]
                loc_c = np.unique(np.concatenate(cp)).astype(np.int32) if cp else np.empty((0,), dtype=np.int32)
                all_c = [a for a in _allgather_pyobj(comm, loc_c) if a.size > 0]
                cg = np.unique(np.concatenate(all_c)).astype(np.int32) if all_c else np.empty((0,), dtype=np.int32)
                excl = branch_by_ls.get(id(enr.level_set))
                if excl is not None and excl.size > 0:
                    cg = np.setdiff1d(cg, excl, assume_unique=True).astype(np.int32)
                raw_cands_g[e_i] = cg
            elif isinstance(enr, RidgeEnrichment):
                act_loc = enr._active_elem_mask
                assert act_loc is not None
                rp = []
                for bi, blk in enumerate(loc_mesh.cell_blocks):
                    al = np.flatnonzero(act_loc[loc_mesh.block_offsets[bi] : loc_mesh.block_offsets[bi + 1]])
                    if al.size > 0:
                        cols = blk.cells[al, : blk.cell_type.n_vertices] if enr.mode == "moes" else blk.cells[al]
                        rp.append(g_verts[cols].ravel())
                loc_r = np.unique(np.concatenate(rp)).astype(np.int32) if rp else np.empty((0,), dtype=np.int32)
                all_r = [a for a in _allgather_pyobj(comm, loc_r) if a.size > 0]
                raw_cands_g[e_i] = np.unique(np.concatenate(all_r)).astype(np.int32) if all_r else np.empty((0,), dtype=np.int32)
            elif isinstance(enr, CustomEnrichment):
                if enr.is_cell_local:
                    if enr.elements is not None:
                        if elements_are_global or int(comm.size) == 1:
                            cg = enr.elements[(enr.elements >= 0) & (enr.elements < n_gcells)].astype(np.int32)
                        else:
                            el_loc = enr.elements[(enr.elements >= 0) & (enr.elements < loc_mesh.n_cells)]
                            my_gc = g_cids[el_loc]
                            all_gc = [a for a in _allgather_pyobj(comm, my_gc) if a.size > 0]
                            cg = np.unique(np.concatenate(all_gc)).astype(np.int32) if all_gc else np.empty((0,), dtype=np.int32)
                    else:
                        cg = np.arange(n_gcells, dtype=np.int32)
                    raw_cands_g[e_i] = cg
                else:
                    if enr.node_selector is not None:
                        if callable(enr.node_selector):
                            m_g = np.asarray(enr.node_selector(g_coords), dtype=bool).ravel()
                            cg = np.flatnonzero(m_g).astype(np.int32)
                        else:
                            ns = np.unique(np.atleast_1d(np.asarray(enr.node_selector, dtype=np.int32)).ravel())
                            if elements_are_global or int(comm.size) == 1:
                                cg = ns[(ns >= 0) & (ns < n_gverts)].astype(np.int32)
                            else:
                                ns_v = g_verts[ns[(ns >= 0) & (ns < loc_mesh.n_vertices)]]
                                all_ns = [a for a in _allgather_pyobj(comm, ns_v) if a.size > 0]
                                cg = np.unique(np.concatenate(all_ns)).astype(np.int32) if all_ns else np.empty((0,), dtype=np.int32)
                    elif enr.elements is not None:
                        if elements_are_global or int(comm.size) == 1:
                            loc_sel = np.flatnonzero(np.isin(g_cids, enr.elements))
                        else:
                            loc_sel = enr.elements[(enr.elements >= 0) & (enr.elements < loc_mesh.n_cells)]
                        np_list = []
                        for bi, blk in enumerate(loc_mesh.cell_blocks):
                            s_o, e_o = loc_mesh.block_offsets[bi], loc_mesh.block_offsets[bi + 1]
                            bl = loc_sel[(loc_sel >= s_o) & (loc_sel < e_o)] - s_o
                            if bl.size > 0:
                                np_list.append(g_verts[blk.cells[bl]].ravel())
                        my_nv = np.unique(np.concatenate(np_list)).astype(np.int32) if np_list else np.empty((0,), dtype=np.int32)
                        all_nv = [a for a in _allgather_pyobj(comm, my_nv) if a.size > 0]
                        cg = np.unique(np.concatenate(all_nv)).astype(np.int32) if all_nv else np.empty((0,), dtype=np.int32)
                    else:
                        cg = np.arange(n_gverts, dtype=np.int32)
                    raw_cands_g[e_i] = cg

        global_records = _filter_global_xfem_candidates_collective(
            comm=comm,
            loc_mesh=loc_mesh,
            base_local_space=base_local_space,
            g_verts=g_verts,
            g_cids=g_cids,
            n_gverts=n_gverts,
            u_comp=u_comp,
            std_glob_count=std_glob_count,
            enr_tuple=enr_tuple,
            level_sets=level_sets,
            ls_id_to_idx=ls_id_to_idx,
            loc_classifications=loc_classifications,
            h_vert_glob=h_vert_glob,
            h_vert_loc=h_vert_loc,
            block_cut_loc_idx=block_cut_loc_idx,
            block_cut_quads=block_cut_quads,
            raw_cands_g=raw_cands_g,
        )

    # Assemble rank-local XFEMSpace instance with exact global-to-local record mapping
    space_loc = object.__new__(XFEMSpace)
    space_loc._mesh = loc_mesh
    space_loc._n_components = u_comp
    space_loc._snap_tol = float(snap_tol)
    space_loc._enforce_hanging_constraints = bool(enforce_hanging_constraints)
    space_loc._hierarchy = hierarchy
    space_loc._enrichments = enr_tuple
    space_loc._base_space = base_local_space
    space_loc._vertices_jax = base_local_space.vertices
    space_loc._level_sets = level_sets
    space_loc._classifications = loc_classifications
    space_loc._n_subrefinements = eff_subref
    space_loc._ls_id_to_idx = dict(ls_id_to_idx)
    space_loc._h_vert = h_vert_loc
    space_loc._hex_split_map = loc_hex_split
    space_loc._block_cut_local_idx = block_cut_loc_idx
    space_loc._block_cut_quads = block_cut_quads

    loc_records: list[Any] = []
    loc_enr_gids_parts: list[np.ndarray] = []
    owned_enr_gids_parts: list[np.ndarray] = []
    halo_enr_gids_parts: list[np.ndarray] = []
    std_loc_count = loc_mesh.n_vertices * u_comp

    for grec in global_records:
        g_dofs = np.arange(grec.dof_offset, grec.dof_offset + u_comp, dtype=np.int32)
        if grec.node_id >= 0:
            lnid = int(g2l_v[grec.node_id]) if grec.node_id < n_gverts else -1
            is_own = int(v_owner[grec.node_id]) == rk
            if is_own:
                owned_enr_gids_parts.append(g_dofs)
            elif lnid >= 0:
                halo_enr_gids_parts.append(g_dofs)
            if lnid >= 0:
                lrid = len(loc_records)
                loc_records.append(
                    EnrichmentRecord(
                        record_id=lrid,
                        enrichment_index=grec.enrichment_index,
                        mode_index=grec.mode_index,
                        node_id=lnid,
                        element_id=-1,
                        dof_offset=std_loc_count + lrid * u_comp,
                    )
                )
                loc_enr_gids_parts.append(g_dofs)
        else:
            lcid = int(g2l_c[grec.element_id]) if grec.element_id < n_gcells else -1
            is_own = int(g_cell_owner[grec.element_id]) == rk
            if is_own and lcid >= 0:
                owned_enr_gids_parts.append(g_dofs)
                lrid = len(loc_records)
                loc_records.append(
                    EnrichmentRecord(
                        record_id=lrid,
                        enrichment_index=grec.enrichment_index,
                        mode_index=grec.mode_index,
                        node_id=-1,
                        element_id=lcid,
                        dof_offset=std_loc_count + lrid * u_comp,
                    )
                )
                loc_enr_gids_parts.append(g_dofs)

    space_loc._enrichment_records = tuple(loc_records)
    space_loc._n_std_dofs = std_loc_count
    space_loc._n_enr_dofs = len(loc_records) * u_comp
    space_loc._n_dofs = space_loc._n_std_dofs + space_loc._n_enr_dofs

    dof_owner_nodes = np.full((space_loc._n_dofs,), -1, dtype=np.int32)
    dof_owner_elems = np.full((space_loc._n_dofs,), -1, dtype=np.int32)
    if loc_mesh.n_vertices > 0:
        dof_owner_nodes[:std_loc_count] = np.repeat(
            np.arange(loc_mesh.n_vertices, dtype=np.int32), u_comp
        )
    node_to_recs: dict[int, list[Any]] = {}
    cell_to_recs: dict[int, list[Any]] = {}
    for rec in loc_records:
        s, e = rec.dof_offset, rec.dof_offset + u_comp
        if rec.node_id >= 0:
            dof_owner_nodes[s:e] = rec.node_id
            node_to_recs.setdefault(rec.node_id, []).append(rec)
        else:
            dof_owner_elems[s:e] = rec.element_id
            cell_to_recs.setdefault(rec.element_id, []).append(rec)

    space_loc._dof_owner_nodes = dof_owner_nodes
    space_loc._dof_owner_elements = dof_owner_elems
    space_loc._node_to_enrichment_records = {nid: tuple(rl) for nid, rl in node_to_recs.items()}

    n_loc_cells = loc_mesh.n_cells
    elem_active_recs: list[tuple[Any, ...]] = [()] * n_loc_cells
    elem_active_slots: list[list[tuple[Any, int]]] = [[] for _ in range(n_loc_cells)]
    for b_idx, base_batch in enumerate(base_local_space.batches):
        s_off = loc_mesh.block_offsets[b_idx]
        for loc_e in range(base_batch.n_elements):
            g_e_loc = s_off + loc_e
            act_e: list[tuple[Any, int]] = []
            for lslot, nid in enumerate(base_batch.cells_np[loc_e]):
                for rec in node_to_recs.get(int(nid), ()):
                    if space_loc._is_record_nonzero_on_element(rec, g_e_loc, b_idx, loc_e, ls_id_to_idx):
                        act_e.append((rec, lslot))
            for rec in cell_to_recs.get(g_e_loc, ()):
                act_e.append((rec, 0))
            act_e.sort(key=lambda p: (p[0].enrichment_index, p[1], p[0].mode_index, p[0].record_id))
            elem_active_slots[g_e_loc] = act_e
            elem_active_recs[g_e_loc] = tuple(p[0] for p in act_e)

    space_loc._element_to_enrichment_records = tuple(elem_active_recs)
    uncut_l, cut_l, blend_l = [], [], []
    for g_e_loc in range(n_loc_cells):
        if is_cut_loc[g_e_loc]:
            cut_l.append(g_e_loc)
        elif elem_active_recs[g_e_loc]:
            blend_l.append(g_e_loc)
        else:
            uncut_l.append(g_e_loc)
    space_loc._uncut_std_indices = np.asarray(uncut_l, dtype=np.int32)
    space_loc._cut_element_indices = np.asarray(cut_l, dtype=np.int32)
    space_loc._blending_element_indices = np.asarray(blend_l, dtype=np.int32)
    space_loc._modified_element_indices = np.union1d(
        space_loc._cut_element_indices, space_loc._blending_element_indices
    ).astype(np.int32)

    batches_out: list[Any] = []
    g_off_cur = 0
    for b_idx, base_batch in enumerate(base_local_space.batches):
        s_off = loc_mesh.block_offsets[b_idx]
        cut_loc_b = block_cut_loc_idx[b_idx]
        cq_b = block_cut_quads[b_idx]
        cpos_map = {int(le): pos for pos, le in enumerate(cut_loc_b)}
        is_hex_p1 = (
            base_batch.cell_type == CellType.HEXAHEDRON
            and base_batch.degree == 1
            and bool(loc_hex_split)
        )
        groups: dict[tuple[bool, bool, tuple[int, ...]], list[int]] = {}
        for loc_e in range(base_batch.n_elements):
            ge = s_off + loc_e
            cf = bool(is_cut_loc[ge])
            sf = tuple(int(v) for v in base_batch.cells_np[loc_e, :8]) in loc_hex_split if is_hex_p1 else False
            cnts = [0] * len(enr_tuple)
            for rec, _ in elem_active_slots[ge]:
                cnts[rec.enrichment_index] += 1
            groups.setdefault((cf, sf, tuple(cnts)), []).append(loc_e)
        for key in sorted(groups.keys(), key=lambda k: (k[0], sum(k[2]), k[1], k[2])):
            loc_arr = np.asarray(groups[key], dtype=np.int32)
            xb = space_loc._build_xfem_batch(
                b_idx=b_idx,
                base_batch=base_batch,
                loc_arr=loc_arr,
                g_arr=(s_off + loc_arr).astype(np.int32),
                is_cut=key[0],
                counts_sig=key[2],
                elem_active_slots=elem_active_slots,
                cut_pos_map=cpos_map,
                block_cut_quad=cq_b,
                global_cell_offset=g_off_cur,
            )
            batches_out.append(xb)
            g_off_cur += xb.n_elements

    space_loc._batches = tuple(batches_out)
    space_loc._hanging_constraints = None
    space_loc._sparsity_pattern = None
    space_loc._lumped_mass_diag = None
    space_loc._consistent_mass_diag = None
    space_loc._has_positive_lumped_mass = None
    space_loc._projection_cache = {}

    loc_enr_gids = np.concatenate(loc_enr_gids_parts).astype(np.int32) if loc_enr_gids_parts else np.empty((0,), dtype=np.int32)
    owned_enr_gids = np.concatenate(owned_enr_gids_parts).astype(np.int32) if owned_enr_gids_parts else np.empty((0,), dtype=np.int32)
    halo_enr_gids = np.concatenate(halo_enr_gids_parts).astype(np.int32) if halo_enr_gids_parts else np.empty((0,), dtype=np.int32)
    n_enr_glob = len(global_records) * u_comp
    xfem_hang_ctx = (g_coords, glob_nodal_phis, glob_ridge_cut_corners)
    return (
        space_loc,
        n_enr_glob,
        loc_enr_gids,
        owned_enr_gids,
        halo_enr_gids,
        global_records,
        xfem_hang_ctx,
    )


def _filter_global_xfem_candidates_collective(
    *,
    comm: Any,
    loc_mesh: Any,
    base_local_space: FunctionSpace,
    g_verts: np.ndarray,
    g_cids: np.ndarray,
    n_gverts: int,
    u_comp: int,
    std_glob_count: int,
    enr_tuple: tuple[Any, ...],
    level_sets: tuple[Any, ...],
    ls_id_to_idx: Mapping[int, int],
    loc_classifications: tuple[Any, ...],
    h_vert_glob: np.ndarray,
    h_vert_loc: np.ndarray,
    block_cut_loc_idx: list[np.ndarray],
    block_cut_quads: list[Any],
    raw_cands_g: list[np.ndarray],
) -> tuple[Any, ...]:
    """Collectively evaluate XFEM support-volume & Schur energy guards across ``comm``."""
    from ..xfem.enrichment import (
        CrackTipBranchEnrichment,
        EnrichmentRecord,
        HeavisideEnrichment,
        RidgeEnrichment,
    )
    from ..xfem.levelset import CUT, TIP

    verts_np = np.asarray(loc_mesh.vertices, dtype=np.float64)
    verts_jax = base_local_space.vertices
    filtered: list[Any] = []

    for e_i, enr in enumerate(enr_tuple):
        cands = raw_cands_g[e_i]
        n_cands = int(cands.shape[0])
        if n_cands == 0:
            continue
        n_modes = int(enr.n_modes)
        tol = float(enr.support_tol)

        if tol <= 0.0:
            keep = np.ones((n_cands, n_modes), dtype=bool)
        elif enr.is_cell_local:
            cand_map = {int(gc): idx for idx, gc in enumerate(cands.tolist())}
            loc_keep = np.ones((n_cands, n_modes), dtype=bool)
            for b_idx, base_batch in enumerate(base_local_space.batches):
                s_off = loc_mesh.block_offsets[b_idx]
                hits = [le for le in range(base_batch.n_elements) if int(g_cids[s_off + le]) in cand_map]
                if not hits:
                    continue
                loc_arr = np.asarray(hits, dtype=np.int32)
                lj = jnp.asarray(loc_arr, dtype=jnp.int32)
                gb = base_batch.geometry
                phi_s = gb.phi if gb.phi.ndim == 2 else gb.phi[lj]
                xi_s = base_batch.quad_points if base_batch.quad_points.ndim == 2 else base_batch.quad_points[lj]
                cc_s = verts_jax[base_batch.cells[lj]]
                slots = np.zeros((loc_arr.shape[0], 1), dtype=np.int32)
                vol_s = np.asarray(jnp.sum(gb.JxW[lj], axis=1))
                for m_idx in range(n_modes):
                    modes = np.full((loc_arr.shape[0], 1), m_idx, dtype=np.int32)
                    p_e, dp_e = enr.evaluate_on_element_batch(
                        base_batch.cell_type, base_batch.degree, cc_s, xi_s, gb.x_q[lj],
                        gb.inv_J[lj], phi_s, gb.dphi_dx[lj], slots, modes,
                    )
                    e_nrm = np.asarray(
                        jnp.sum((jnp.sum(dp_e[:, :, 0, :] ** 2, axis=-1) + p_e[:, :, 0] ** 2) * gb.JxW[lj], axis=1)
                    )
                    for k_p, le in enumerate(hits):
                        c_pos = cand_map[int(g_cids[s_off + le])]
                        if e_nrm[k_p] <= tol * max(float(vol_s[k_p]), 1e-30):
                            loc_keep[c_pos, m_idx] = False
            keep = np.ones((n_cands, n_modes), dtype=bool)
            for lk in _allgather_pyobj(comm, loc_keep):
                keep &= lk
        else:
            cand_pos_g = np.full((n_gverts,), -1, dtype=np.int32)
            cand_pos_g[cands] = np.arange(n_cands, dtype=np.int32)
            cand_pos_loc = cand_pos_g[g_verts] if g_verts.size > 0 else np.empty((0,), dtype=np.int32)

            mu_neg_loc = np.zeros((n_cands,), dtype=np.float64)
            mu_pos_loc = np.zeros((n_cands,), dtype=np.float64)
            on_cut_loc = np.zeros((n_cands,), dtype=bool)

            if isinstance(enr, (HeavisideEnrichment, RidgeEnrichment)) and enr.level_set is not None:
                ls_idx = ls_id_to_idx[id(enr.level_set)]
                cls_loc = loc_classifications[ls_idx]
                only_cut = isinstance(enr, RidgeEnrichment) and enr.mode == "moes"
                for b_idx, base_batch in enumerate(base_local_space.batches):
                    s_off = loc_mesh.block_offsets[b_idx]
                    cut_loc = block_cut_loc_idx[b_idx]
                    cq_b = block_cut_quads[b_idx]
                    cut_lu = {int(le): idx for idx, le in enumerate(cut_loc)}
                    evols = np.asarray(base_batch.geometry.element_volumes, dtype=np.float64)
                    if cq_b is not None:
                        if len(level_sets) == 1 and ls_idx == 0:
                            vn_np = np.asarray(cq_b.vol_neg, dtype=np.float64)
                            vp_np = np.asarray(cq_b.vol_pos, dtype=np.float64)
                        else:
                            pcq = enr.level_set.evaluate(cq_b.geometry.x_q)
                            vn_np = np.asarray(jnp.sum(jnp.where(pcq < 0.0, cq_b.geometry.JxW, 0.0), axis=1))
                            vp_np = np.asarray(jnp.sum(jnp.where(pcq >= 0.0, cq_b.geometry.JxW, 0.0), axis=1))
                    else:
                        vn_np = vp_np = np.empty((0,), dtype=np.float64)
                    for le in range(base_batch.n_elements):
                        st_e = int(cls_loc.cell_status[s_off + le])
                        if only_cut and st_e not in (CUT, TIP):
                            continue
                        vc = cand_pos_loc[base_batch.cells_np[le]]
                        vc = vc[vc >= 0]
                        if vc.size == 0:
                            continue
                        if st_e in (CUT, TIP):
                            on_cut_loc[vc] = True
                        if le in cut_lu:
                            vn_e, vp_e = float(vn_np[cut_lu[le]]), float(vp_np[cut_lu[le]])
                        elif st_e < 0:
                            vn_e, vp_e = float(evols[le]), 0.0
                        else:
                            vn_e, vp_e = 0.0, float(evols[le])
                        mu_neg_loc[vc] += vn_e
                        mu_pos_loc[vc] += vp_e

            g_ss_loc = np.zeros((n_cands,), dtype=np.float64)
            g_ee_loc = np.zeros((n_cands, n_modes), dtype=np.float64)
            g_es_loc = np.zeros((n_cands, n_modes), dtype=np.float64)

            for b_idx, base_batch in enumerate(base_local_space.batches):
                s_off = loc_mesh.block_offsets[b_idx]
                cells_b = base_batch.cells_np
                n_std = base_batch.element.n_nodes
                cut_loc = block_cut_loc_idx[b_idx]
                cq_b = block_cut_quads[b_idx]
                cut_set = {int(x) for x in cut_loc}
                uncut_star = [
                    le for le in range(base_batch.n_elements)
                    if (le not in cut_set)
                    and np.any(cand_pos_loc[cells_b[le]] >= 0)
                    and (not isinstance(enr, RidgeEnrichment) or enr.is_element_active(s_off + le))
                ]
                for is_sc, slocs in ((False, uncut_star), (True, list(cut_loc))):
                    if not slocs:
                        continue
                    larr = np.asarray(slocs, dtype=np.int32)
                    scells = cells_b[larr]
                    scpos = cand_pos_loc[scells]
                    if not np.any(scpos >= 0):
                        continue
                    lj = jnp.asarray(larr, dtype=jnp.int32)
                    cc_s = jnp.asarray(verts_np[scells], dtype=jnp.float64)
                    hc_s = h_vert_loc[scells]
                    if not is_sc:
                        gb = base_batch.geometry
                        ps_np = (
                            np.broadcast_to(np.asarray(gb.phi)[None, :, :], (larr.shape[0], gb.phi.shape[0], n_std))
                            if gb.phi.ndim == 2 else np.asarray(gb.phi)[larr]
                        )
                        dps_np = np.asarray(gb.dphi_dx)[larr]
                        jxw_np = np.asarray(gb.JxW)[larr]
                        ps_j, dps_j = jnp.asarray(ps_np, dtype=jnp.float64), jnp.asarray(dps_np, dtype=jnp.float64)
                        xq_s, invj_s = gb.x_q[lj], gb.inv_J[lj]
                        xi_s = base_batch.quad_points if base_batch.quad_points.ndim == 2 else base_batch.quad_points[lj]
                        side_s = None
                    else:
                        assert cq_b is not None
                        ps_j, dps_j = cq_b.geometry.phi, cq_b.geometry.dphi_dx
                        ps_np, dps_np = np.asarray(ps_j, dtype=np.float64), np.asarray(dps_j, dtype=np.float64)
                        jxw_np = np.asarray(cq_b.geometry.JxW, dtype=np.float64)
                        xq_s, invj_s, xi_s = cq_b.geometry.x_q, cq_b.geometry.inv_J, cq_b.xi_q
                        side_s = cq_b.side_sign if (len(level_sets) == 1 and enr.level_set is level_sets[0]) else None

                    e_std = np.sum((hc_s[:, None, :] ** 2 * np.sum(dps_np * dps_np, axis=-1) + ps_np * ps_np) * jxw_np[:, :, None], axis=1)
                    vm2 = scpos >= 0
                    np.add.at(g_ss_loc, scpos[vm2], e_std[vm2])
                    if isinstance(enr, RidgeEnrichment) and enr.mode == "moes" and not is_sc:
                        continue
                    smat = np.where(vm2, np.broadcast_to(np.arange(n_std, dtype=np.int32)[None, :], scpos.shape), -1)
                    for m_idx in range(n_modes):
                        mmat = np.full(smat.shape, m_idx, dtype=np.int32)
                        pe_j, dpe_j = enr.evaluate_on_element_batch(
                            base_batch.cell_type, base_batch.degree, cc_s, xi_s, xq_s, invj_s,
                            ps_j, dps_j, smat, mmat, side=side_s, cell_vertex_ids=scells,
                        )
                        pe_np, dpe_np = np.asarray(pe_j, dtype=np.float64), np.asarray(dpe_j, dtype=np.float64)
                        ee_a = np.sum((hc_s[:, None, :] ** 2 * np.sum(dpe_np * dpe_np, axis=-1) + pe_np * pe_np) * jxw_np[:, :, None], axis=1)
                        es_a = np.sum((hc_s[:, None, :] ** 2 * np.sum(dpe_np * dps_np, axis=-1) + pe_np * ps_np) * jxw_np[:, :, None], axis=1)
                        np.add.at(g_ee_loc[:, m_idx], scpos[vm2], ee_a[vm2])
                        np.add.at(g_es_loc[:, m_idx], scpos[vm2], es_a[vm2])

            gram_pkts = _allgather_pyobj(
                comm, (mu_neg_loc, mu_pos_loc, on_cut_loc, g_ss_loc, g_ee_loc, g_es_loc)
            )
            mu_neg = sum(p[0] for p in gram_pkts)
            mu_pos = sum(p[1] for p in gram_pkts)
            on_cut = np.zeros((n_cands,), dtype=bool)
            for p in gram_pkts:
                on_cut |= p[2]
            g_ss = sum(p[3] for p in gram_pkts)
            g_ee = sum(p[4] for p in gram_pkts)
            g_es = sum(p[5] for p in gram_pkts)

            if isinstance(enr, (HeavisideEnrichment, RidgeEnrichment)) and enr.level_set is not None:
                den = mu_neg + mu_pos
                rat = np.where(den > 0.0, np.minimum(mu_neg, mu_pos) / np.maximum(den, 1e-30), 0.0)
                vol_ok = np.where(on_cut, rat >= tol, True)
            else:
                vol_ok = np.ones((n_cands,), dtype=bool)

            safe_gss = np.maximum(g_ss[:, None], 1e-30)
            if isinstance(enr, HeavisideEnrichment):
                eff_ee, dscale = np.maximum(0.0, g_ee - (g_es * g_es) / safe_gss), 1.0
            elif isinstance(enr, RidgeEnrichment):
                eff_ee, dscale = g_ee, np.maximum(h_vert_glob[cands][:, None] ** 2, 1e-30)
            elif isinstance(enr, CrackTipBranchEnrichment):
                eff_ee, dscale = g_ee, np.maximum(h_vert_glob[cands][:, None], 1e-30)
            else:
                eff_ee, dscale = g_ee, 1.0
            rho = np.where(g_ss[:, None] > 0.0, eff_ee / (dscale * safe_gss), 0.0)
            keep = vol_ok[:, None] & (rho >= tol)

        for c_pos, ent_id in enumerate(cands.tolist()):
            for m_idx in range(n_modes):
                if not keep[c_pos, m_idx]:
                    continue
                rid = len(filtered)
                filtered.append(
                    EnrichmentRecord(
                        record_id=rid,
                        enrichment_index=e_i,
                        mode_index=m_idx,
                        node_id=-1 if enr.is_cell_local else int(ent_id),
                        element_id=int(ent_id) if enr.is_cell_local else -1,
                        dof_offset=std_glob_count + rid * u_comp,
                    )
                )

    return tuple(filtered)


def _extend_xfem_global_hanging_mpcs(
    subdomain: SubdomainMesh,
    comm: Any,
    base_mpcs: tuple[MultiPointConstraint, ...],
    u_comp: int,
    n_std_glob: int,
    enr_tuple: tuple[Any, ...],
    ls_id_to_idx: Mapping[int, int],
    global_records: tuple[Any, ...],
    xfem_hang_ctx: tuple[np.ndarray, list[np.ndarray], dict[int, np.ndarray]],
) -> tuple[MultiPointConstraint, ...]:
    """Extend global-DOF ``base_mpcs`` with XFEM shift & enriched-DOF continuity."""
    if not base_mpcs or not global_records:
        return base_mpcs
    from ..xfem.enrichment import (
        CrackTipBranchEnrichment,
        CustomEnrichment,
        HeavisideEnrichment,
        RidgeEnrichment,
        _eval_crack_branch_modes_and_grads,
    )

    g_coords, glob_nodal_phis, glob_ridge_cut_corners = xfem_hang_ctx
    n_gverts = int(subdomain.n_global_vertices)
    loc_corners = [
        subdomain.global_vertex_ids[cb.cells[:, : cb.cell_type.n_vertices]].ravel()
        for cb in subdomain.mesh.cell_blocks if cb.n_cells > 0
    ]
    my_c = np.unique(np.concatenate(loc_corners)).astype(np.int32) if loc_corners else np.empty((0,), dtype=np.int32)
    is_corner = np.zeros((n_gverts,), dtype=bool)
    for cr in _allgather_pyobj(comm, my_c):
        if cr.size > 0:
            is_corner[cr] = True

    node_rules: list[tuple[int, tuple[int, ...], tuple[float, ...], float]] = []
    for mpc in base_mpcs:
        if mpc.dependent_dof < n_std_glob and (mpc.dependent_dof % u_comp == 0):
            node_rules.append(
                (
                    mpc.dependent_dof // u_comp,
                    tuple(ind // u_comp for ind in mpc.independent_dofs),
                    mpc.weights,
                    mpc.offset,
                )
            )
    if not node_rules:
        return base_mpcs

    def _p1_corner_weights(pt: np.ndarray, corner_ids: tuple[int, ...]) -> np.ndarray:
        k = len(corner_ids)
        if k == 0:
            return np.zeros((0,), dtype=np.float64)
        if k == 1:
            return np.ones((1,), dtype=np.float64)
        c_pts = g_coords[list(corner_ids)]
        if k == 2:
            dv = c_pts[1] - c_pts[0]
            den = float(np.dot(dv, dv))
            t = 0.5 if den <= 1e-30 else float(np.clip(np.dot(pt - c_pts[0], dv) / den, 0.0, 1.0))
            return np.array([1.0 - t, t], dtype=np.float64)
        if k == 4:
            xi_2d = _invert_face_xi(CellType.QUAD, c_pts, 1, pt[None, :])
            phi_q1, _ = get_reference_element(CellType.QUAD, 1).tabulate(xi_2d)
            return phi_q1[0]
        A = np.vstack([c_pts.T, np.ones((1, k), dtype=np.float64)])
        w, _, _, _ = np.linalg.lstsq(A, np.append(pt, 1.0), rcond=None)
        return w

    std_extra: dict[int, dict[int, float]] = {s: {} for s, _, _, _ in node_rules}
    enr_eqs: list[tuple[int, dict[int, float]]] = []

    for e_i, enr in enumerate(enr_tuple):
        if enr.is_cell_local:
            continue
        rec_map = {
            (r.node_id, r.mode_index): r
            for r in global_records if r.enrichment_index == e_i and r.node_id >= 0
        }
        if not rec_map:
            continue
        if isinstance(enr, RidgeEnrichment) and enr.mode == "moes":
            n_phi = glob_nodal_phis[ls_id_to_idx[id(enr.level_set)]]
            for s_node, m_nodes, m_wts, _ in node_rules:
                c_m = tuple(n for n in m_nodes if is_corner[n])
                if len(c_m) < 2:
                    continue
                c_phis = n_phi[list(c_m)]
                if not (np.min(c_phis) < 0.0 and np.max(c_phis) > 0.0):
                    continue
                w1_s = np.asarray(m_wts, dtype=np.float64) if len(c_m) == len(m_nodes) else _p1_corner_weights(g_coords[s_node], c_m)
                abs_cp = np.abs(c_phis)
                phi_enr_s = w1_s * (float(np.dot(w1_s, abs_cp)) - abs(float(n_phi[s_node])))
                if len(m_nodes) > len(c_m):
                    for i_p, mn in enumerate(m_nodes):
                        if mn not in c_m:
                            w1_m = _p1_corner_weights(g_coords[mn], c_m)
                            phi_enr_s = phi_enr_s - float(m_wts[i_p]) * w1_m * (float(np.dot(w1_m, abs_cp)) - abs(float(n_phi[mn])))
                act_cr: list[Any] = []
                for c_p, cn in enumerate(c_m):
                    rc = rec_map.get((cn, 0))
                    if rc is not None:
                        act_cr.append(rc)
                        if abs(float(phi_enr_s[c_p])) > 1e-15:
                            std_extra[s_node][rc.record_id] = std_extra[s_node].get(rc.record_id, 0.0) + float(phi_enr_s[c_p])
                if act_cr:
                    root_r = act_cr[0]
                    for orc in act_cr[1:]:
                        if orc.record_id != root_r.record_id:
                            enr_eqs.append((orc.record_id, {root_r.record_id: 1.0}))
                    rs = rec_map.get((s_node, 0))
                    if rs is not None and rs.record_id != root_r.record_id:
                        enr_eqs.append((rs.record_id, {root_r.record_id: 1.0}))
            continue

        if isinstance(enr, HeavisideEnrichment):
            n_phi = glob_nodal_phis[ls_id_to_idx[id(enr.level_set)]]
            psi_nodes = np.where(n_phi < 0.0, -0.5, 0.5)[:, None]
        elif isinstance(enr, RidgeEnrichment):
            n_phi = glob_nodal_phis[ls_id_to_idx[id(enr.level_set)]]
            psi_nodes = np.abs(n_phi)[:, None]
        elif isinstance(enr, CrackTipBranchEnrichment):
            with jax.ensure_compile_time_eval():
                f_all, _ = _eval_crack_branch_modes_and_grads(
                    enr.level_set, jnp.asarray(g_coords, dtype=jnp.float64)
                )
            psi_nodes = np.asarray(f_all, dtype=np.float64)
        elif isinstance(enr, CustomEnrichment):
            with jax.ensure_compile_time_eval():
                psi_nodes = np.asarray(enr._eval_fn(jnp.asarray(g_coords, dtype=jnp.float64)), dtype=np.float64)[:, None]
        else:
            continue

        cc_mask_r = glob_ridge_cut_corners.get(e_i)
        for s_node, m_nodes, m_wts, _ in node_rules:
            ramp_s = 1.0
            if isinstance(enr, RidgeEnrichment) and enr.mode == "abs" and cc_mask_r is not None:
                c_m = tuple(n for n in m_nodes if is_corner[n])
                w1_s = np.asarray(m_wts, dtype=np.float64) if len(c_m) == len(m_nodes) else _p1_corner_weights(g_coords[s_node], c_m)
                ramp_s = float(np.dot(w1_s, cc_mask_r[list(c_m)].astype(np.float64)))
            for m_idx in range(enr.n_modes):
                psi_s = float(psi_nodes[s_node, m_idx])
                rhs_e: dict[int, float] = {}
                for mn, wv in zip(m_nodes, m_wts):
                    rm = rec_map.get((mn, m_idx))
                    if rm is None:
                        continue
                    sw = float(wv) * ramp_s * (psi_s - float(psi_nodes[mn, m_idx]))
                    if abs(sw) > 1e-15:
                        std_extra[s_node][rm.record_id] = std_extra[s_node].get(rm.record_id, 0.0) + sw
                    if abs(float(wv)) > 1e-15:
                        rhs_e[rm.record_id] = rhs_e.get(rm.record_id, 0.0) + float(wv)
                rs = rec_map.get((s_node, m_idx))
                if rs is not None:
                    if isinstance(enr, HeavisideEnrichment):
                        m_phis = glob_nodal_phis[ls_id_to_idx[id(enr.level_set)]][list(m_nodes)]
                        if np.min(m_phis) < 0.0 and np.max(m_phis) > 0.0:
                            enr_eqs.append((rs.record_id, rhs_e))
                    elif isinstance(enr, RidgeEnrichment) and enr.mode == "abs":
                        if ramp_s > 1e-14:
                            enr_eqs.append((rs.record_id, rhs_e))
                    else:
                        enr_eqs.append((rs.record_id, rhs_e))

    out_mpcs: list[MultiPointConstraint] = []
    for s_node, m_nodes, m_wts, m_off in node_rules:
        sex = [(rid, c) for rid, c in sorted(std_extra[s_node].items()) if abs(c) > 1e-15]
        for comp in range(u_comp):
            idofs = [mn * u_comp + comp for mn in m_nodes] + [global_records[rid].dof_offset + comp for rid, _ in sex]
            wts = [float(w) for w in m_wts] + [c for _, c in sex]
            out_mpcs.append(MultiPointConstraint(s_node * u_comp + comp, tuple(idofs), tuple(wts), float(m_off)))
    handled = {s * u_comp + c for s, _, _, _ in node_rules for c in range(u_comp)}
    for mpc in base_mpcs:
        if mpc.dependent_dof not in handled:
            out_mpcs.append(mpc)
    for drid, rhs_r in enr_eqs:
        cr = [(rid, w) for rid, w in sorted(rhs_r.items()) if abs(w) > 1e-15]
        for comp in range(u_comp):
            out_mpcs.append(
                MultiPointConstraint(
                    global_records[drid].dof_offset + comp,
                    tuple(global_records[rid].dof_offset + comp for rid, _ in cr),
                    tuple(w for _, w in cr),
                    0.0,
                )
            )
    return tuple(out_mpcs)


class DistributedFunctionSpace:
    """SPMD distributed finite element function space over a :class:`SubdomainMesh`.

    Maintains both the rank-local :class:`~femx.fem.space.FunctionSpace` (ordered
    ``[owned_nodal, halo_nodal, owned_bubbles]``) and the :mod:`jetsci.distributed`
    :class:`~jetsci.distributed.DistributedPartition` (ordered
    ``[owned_nodal, owned_bubbles, halo_nodal, alg_halo...]``), along with compile-time
    ``int32`` index maps ``part_to_local_space_dofs`` and ``local_space_to_part_dofs``.
    """

    def __init__(
        self,
        subdomain: SubdomainMesh,
        comm: Communicator,
        n_components: int = 1,
        element: ReferenceElement | Mapping[_BatchKey, ReferenceElement] | None = None,
        quadrature: (
            QuadratureRule
            | LearnedQuadrature
            | Mapping[_BatchKey, QuadratureRule | LearnedQuadrature]
            | None
        ) = None,
        quadrature_degree: int | Mapping[_BatchKey, int] | None = None,
        *,
        trial_basis: TrialBasis | Mapping[_BatchKey, TrialBasis] | None = None,
        test_basis: TrialBasis | Mapping[_BatchKey, TrialBasis] | None = None,
        condense_interior: bool = True,
        cell_features: np.ndarray | jax.Array | None = None,
        cell_features_are_global: bool | None = None,
        validate_basis: bool = True,
        validate_quadrature: bool = True,
        hessian_tol: float = 1e-8,
        enrichments: Any = (),
        level_set: Any = None,
        n_subrefinements: int | None = None,
        snap_tol: float = 1e-12,
        enforce_hanging_constraints: bool = True,
        hierarchy: Any = None,
        global_xfem_space: Any = None,
        elements_are_global: bool = False,
    ) -> None:
        if not isinstance(subdomain, SubdomainMesh):
            raise TypeError(
                f"DistributedFunctionSpace expected a SubdomainMesh, got {type(subdomain).__name__}."
            )
        if subdomain.rank != int(comm.rank) or subdomain.n_parts != int(comm.size):
            raise ValueError(
                f"SubdomainMesh (rank={subdomain.rank}, n_parts={subdomain.n_parts}) "
                f"does not match communicator (rank={comm.rank}, size={comm.size})."
            )
        if not subdomain._negotiated:
            subdomain = negotiate_subdomain_mesh(subdomain, comm)

        self._subdomain: SubdomainMesh = subdomain
        self._comm: Communicator = comm
        local_blocks = subdomain.mesh.cell_blocks

        elem_filt = _filter_mapping_for_blocks(element, local_blocks)
        quad_filt = _filter_mapping_for_blocks(quadrature, local_blocks)
        qdeg_filt = _filter_mapping_for_blocks(quadrature_degree, local_blocks)
        tb_filt = _filter_mapping_for_blocks(trial_basis, local_blocks)
        vb_filt = _filter_mapping_for_blocks(test_basis, local_blocks)

        # Resolve local vs global cell_features cleanly.
        cf_local: jax.Array | None = None
        if cell_features is not None:
            cf_arr = jnp.asarray(cell_features, dtype=jnp.float64)
            if cf_arr.ndim == 1:
                cf_arr = cf_arr[:, None]
            if cf_arr.ndim != 2:
                raise ValueError(
                    f"cell_features must be 1D or 2D, got shape {cf_arr.shape}."
                )
            n_loc_cells = subdomain.mesh.n_cells
            n_glob_cells = subdomain.n_global_cells
            g_cids_jax = jnp.asarray(subdomain.global_cell_ids, dtype=jnp.int32)
            if cell_features_are_global is True:
                if cf_arr.shape[0] != n_glob_cells:
                    raise ValueError(
                        f"Global cell_features must have shape ({n_glob_cells}, F), got {cf_arr.shape}."
                    )
                cf_local = cf_arr[g_cids_jax]
            elif cell_features_are_global is False:
                if cf_arr.shape[0] != n_loc_cells:
                    raise ValueError(
                        f"Local cell_features must have shape ({n_loc_cells}, F), got {cf_arr.shape}."
                    )
                cf_local = cf_arr
            else:
                if cf_arr.shape[0] == n_glob_cells and n_glob_cells != n_loc_cells:
                    cf_local = cf_arr[g_cids_jax]
                elif cf_arr.shape[0] == n_loc_cells:
                    cf_local = cf_arr
                else:
                    raise ValueError(
                        f"cell_features first dimension ({cf_arr.shape[0]}) matches neither "
                        f"local n_cells ({n_loc_cells}) nor global n_cells ({n_glob_cells})."
                    )

        base_local_space = FunctionSpace(
            subdomain.mesh,
            n_components=n_components,
            element=elem_filt,
            quadrature=quad_filt,
            quadrature_degree=qdeg_filt,
            trial_basis=tb_filt,
            test_basis=vb_filt,
            condense_interior=condense_interior,
            cell_features=cf_local,
            validate_basis=validate_basis,
            validate_quadrature=validate_quadrature,
            hessian_tol=hessian_tol,
            enforce_hanging_constraints=False,
        )

        from ..xfem.enrichment import XFEMEnrichment
        from ..xfem.levelset import LevelSetGeometry

        if global_xfem_space is not None:
            enr_seq: tuple[Any, ...] = tuple(global_xfem_space.enrichments)
            is_xfem = True
        elif isinstance(enrichments, XFEMEnrichment):
            enr_seq = (enrichments,)
            is_xfem = True
        else:
            enr_seq = tuple(enrichments) if enrichments else ()
            has_ls = (
                len(level_set) > 0
                if (
                    level_set is not None
                    and isinstance(level_set, Sequence)
                    and not isinstance(level_set, LevelSetGeometry)
                )
                else (level_set is not None)
            )
            is_xfem = len(enr_seq) > 0 or has_ls

        is_xfem = any(bool(f) for f in _allgather_pyobj(comm, is_xfem))
        self._is_xfem: bool = is_xfem
        self._enforce_hanging_constraints: bool = bool(enforce_hanging_constraints)
        self._hierarchy: Any = hierarchy

        if is_xfem:
            (
                xfem_loc,
                n_enr_glob,
                loc_enr_gids,
                owned_enr_gids,
                halo_enr_gids,
                global_enr_records,
                xfem_hang_ctx,
            ) = _build_distributed_xfem_local_space(
                subdomain,
                comm,
                base_local_space,
                enr_seq,
                level_set=level_set,
                quadrature_degree=quadrature_degree,
                n_subrefinements=n_subrefinements,
                snap_tol=snap_tol,
                enforce_hanging_constraints=enforce_hanging_constraints,
                hierarchy=hierarchy,
                global_xfem_space=global_xfem_space,
                elements_are_global=elements_are_global,
            )
            self._local_space: Any = xfem_loc
            self._base_local_space: FunctionSpace = base_local_space
            self._global_enr_records: tuple[Any, ...] = global_enr_records
            self._n_enr_global_dofs: int = n_enr_glob
            self._xfem_hang_ctx: Any = xfem_hang_ctx
            self._global_xfem_space: Any = global_xfem_space
        else:
            self._local_space = base_local_space
            self._base_local_space = base_local_space
            self._global_enr_records = ()
            self._n_enr_global_dofs = 0
            self._xfem_hang_ctx = None
            self._global_xfem_space = None
            loc_enr_gids = np.empty((0,), dtype=np.int32)
            owned_enr_gids = np.empty((0,), dtype=np.int32)
            halo_enr_gids = np.empty((0,), dtype=np.int32)

        u = self._local_space.n_components
        local_batch_meta = [
            (
                int(g_bidx),
                int(batch.n_elements),
                int(batch.n_interior_bubbles if not batch.condense_interior else 0),
                bool(batch.has_condensed_interior),
                bool(
                    batch.trial_basis is not None
                    and batch.trial_basis.is_solution_dependent
                ),
                bool(batch.trial_basis is not None and batch.trial_basis.is_learned),
                bool(batch.learned_quadrature is not None),
            )
            for g_bidx, batch in zip(
                subdomain.active_global_block_indices, self._base_local_space.batches
            )
        ]

        raw_m_nodes: set[int] = set()
        if isinstance(trial_basis, Mapping):
            for tb_v in trial_basis.values():
                if tb_v is not None:
                    raw_m_nodes.add(int(tb_v.n_nodal_enrichments))
        elif trial_basis is not None:
            raw_m_nodes.add(int(trial_basis.n_nodal_enrichments))

        local_space_meta = (
            int(self._local_space.n_dofs_per_node),
            int(subdomain.mesh.n_cells),
            local_batch_meta,
            tuple(sorted(raw_m_nodes)),
        )
        all_space_meta = _allgather_pyobj(comm, local_space_meta)

        nonempty_dpns = {m[0] for m in all_space_meta if m[1] > 0}
        if not nonempty_dpns:
            nonempty_dpns = {m[0] for m in all_space_meta}
        if len(nonempty_dpns) > 1:
            raise ValueError(
                f"Inconsistent n_dofs_per_node across ranks: {sorted(nonempty_dpns)}. "
                f"All ranks and element shapes must share identical nodal enrichment counts."
            )
        n_dpn = next(iter(nonempty_dpns))
        if self._local_space.n_dofs_per_node != n_dpn:
            raise ValueError(
                f"Rank {comm.rank} local_space has n_dofs_per_node={self._local_space.n_dofs_per_node}, "
                f"expected global n_dofs_per_node={n_dpn}."
            )

        n_gblocks = subdomain.n_global_blocks
        g_block_counts = [0] * n_gblocks
        g_block_uncond_m = [0] * n_gblocks
        g_has_cond = False
        g_has_sol_dep = False
        g_has_learned_b = False
        g_has_learned_q = False

        for _, _, b_list, _ in all_space_meta:
            for (
                gb_idx,
                n_el_b,
                m_uncond_b,
                has_cond_b,
                sol_dep_b,
                learned_b,
                learned_q,
            ) in b_list:
                g_block_counts[gb_idx] += n_el_b
                if n_el_b > 0 or g_block_uncond_m[gb_idx] == 0:
                    if m_uncond_b > g_block_uncond_m[gb_idx]:
                        g_block_uncond_m[gb_idx] = m_uncond_b
                g_has_cond = g_has_cond or has_cond_b
                g_has_sol_dep = g_has_sol_dep or sol_dep_b
                g_has_learned_b = g_has_learned_b or learned_b
                g_has_learned_q = g_has_learned_q or learned_q

        g_bubble_offsets: list[int] = []
        b_cursor = 0
        for gb_idx in range(n_gblocks):
            g_bubble_offsets.append(b_cursor)
            b_cursor += g_block_counts[gb_idx] * g_block_uncond_m[gb_idx] * u

        self._global_block_cell_counts: tuple[int, ...] = tuple(g_block_counts)
        self._global_batch_bubble_offsets: tuple[int, ...] = tuple(g_bubble_offsets)
        self._n_nodal_global_dofs: int = subdomain.n_global_vertices * n_dpn * u
        self._n_interior_global_dofs: int = b_cursor
        self._n_dofs_global: int = (
            self._n_nodal_global_dofs
            + self._n_interior_global_dofs
            + self._n_enr_global_dofs
        )
        self._global_has_condensed_interior: bool = g_has_cond
        self._global_has_solution_dependent_basis: bool = g_has_sol_dep
        self._global_has_learned_basis: bool = g_has_learned_b
        self._global_has_learned_quadrature: bool = g_has_learned_q

        # Build canonical global DOF IDs for owned_nodal, halo_nodal, owned_bubbles, & XFEM enrichments.
        stride = n_dpn * u
        slots_u = np.arange(stride, dtype=np.int32)[None, :]
        owned_gverts = subdomain.owned_global_vertex_ids
        halo_gverts = subdomain.halo_global_vertex_ids

        owned_nodal_gids = (
            (owned_gverts[:, None] * stride + slots_u).ravel().astype(np.int32)
            if owned_gverts.size > 0
            else np.empty((0,), dtype=np.int32)
        )
        halo_nodal_gids = (
            (halo_gverts[:, None] * stride + slots_u).ravel().astype(np.int32)
            if halo_gverts.size > 0
            else np.empty((0,), dtype=np.int32)
        )

        bubble_gid_parts: list[np.ndarray] = []
        if not is_xfem:
            for idx_loc, batch in enumerate(self._local_space.batches):
                if batch.n_interior_bubbles > 0 and not batch.condense_interior:
                    gb_idx = subdomain.active_global_block_indices[idx_loc]
                    gb_cids = subdomain.global_block_cell_ids[idx_loc]
                    m_u = batch.n_interior_bubbles * u
                    base_off = self._n_nodal_global_dofs + g_bubble_offsets[gb_idx]
                    if gb_cids.size > 0:
                        b_gids = (
                            base_off
                            + gb_cids[:, None] * m_u
                            + np.arange(m_u, dtype=np.int32)[None, :]
                        ).ravel().astype(np.int32)
                        bubble_gid_parts.append(b_gids)

        owned_bubble_gids = (
            np.concatenate(bubble_gid_parts).astype(np.int32)
            if bubble_gid_parts
            else np.empty((0,), dtype=np.int32)
        )

        n_on = int(owned_nodal_gids.shape[0])
        n_hn = int(halo_nodal_gids.shape[0])
        n_ob = int(owned_bubble_gids.shape[0])

        self._n_owned_nodal_dofs: int = n_on
        self._n_halo_nodal_dofs: int = n_hn
        self._n_owned_bubble_dofs: int = n_ob
        self._n_owned_enr_dofs: int = int(owned_enr_gids.shape[0])
        self._n_halo_enr_dofs: int = int(halo_enr_gids.shape[0])

        # Canonical global DOF IDs of local_space DOFs [0 .. n_local_dofs)
        self._local_space_global_dof_ids: np.ndarray = np.concatenate(
            [owned_nodal_gids, halo_nodal_gids, owned_bubble_gids, loc_enr_gids]
        ).astype(np.int32)

        owned_global_ids = np.concatenate(
            [owned_nodal_gids, owned_bubble_gids, owned_enr_gids]
        ).astype(np.int32)
        geom_halo_global_ids = np.concatenate(
            [halo_nodal_gids, halo_enr_gids]
        ).astype(np.int32)
        self._owned_global_ids_np: np.ndarray = owned_global_ids
        self._geom_halo_global_ids_np: np.ndarray = geom_halo_global_ids

        # Build global DOF owner lookup across ranks to discover algebraic peer-coupled halo DOFs.
        all_owned_gids = _allgather_pyobj(comm, owned_global_ids)
        global_dof_owner = np.full((self._n_dofs_global,), -1, dtype=np.int32)
        for r_i, og_r in enumerate(all_owned_gids):
            if og_r.size > 0:
                global_dof_owner[og_r] = r_i
        self._global_dof_owner: np.ndarray = global_dof_owner

        # Compute collective hanging & mixed-p constraints in canonical global DOFs.
        if self._enforce_hanging_constraints:
            base_hang = _build_collective_hp_constraints(
                subdomain, comm, u, n_dpn
            )
            if is_xfem and len(base_hang) > 0 and self._n_enr_global_dofs > 0:
                self._hanging_constraints: tuple[MultiPointConstraint, ...] = (
                    _extend_xfem_global_hanging_mpcs(
                        subdomain,
                        comm,
                        base_hang,
                        u,
                        self._n_nodal_global_dofs,
                        self._local_space.enrichments,
                        self._local_space._ls_id_to_idx,
                        self._global_enr_records,
                        self._xfem_hang_ctx,
                    )
                )
            else:
                self._hanging_constraints = base_hang
        else:
            self._hanging_constraints = ()

        # Ensure any off-rank master DOFs of owned dependent hanging DOFs are in halo
        hang_extra_gids: list[int] = []
        if self._hanging_constraints:
            rk_int = int(comm.rank)
            for mpc in self._hanging_constraints:
                if int(global_dof_owner[mpc.dependent_dof]) == rk_int:
                    for ind_d in mpc.independent_dofs:
                        if int(global_dof_owner[ind_d]) != rk_int:
                            hang_extra_gids.append(int(ind_d))
        hang_extra_arr = (
            np.unique(np.asarray(hang_extra_gids, dtype=np.int32))
            if hang_extra_gids
            else None
        )

        bulk_global_blocks = [
            self._local_space_global_dof_ids[batch.elem_dofs_np]
            for batch in self._local_space.batches
        ]
        peer_coupled_gids = _collect_peer_coupled_halo_dofs(
            comm,
            global_dof_owner,
            bulk_global_blocks,
            extra_needed_gids=hang_extra_arr,
        )
        if peer_coupled_gids.size > 0:
            already_present = np.concatenate([owned_global_ids, geom_halo_global_ids])
            alg_halo_gids = peer_coupled_gids[
                ~np.isin(peer_coupled_gids, already_present)
            ]
        else:
            alg_halo_gids = np.empty((0,), dtype=np.int32)

        self._alg_halo_global_ids_np: np.ndarray = alg_halo_gids
        self._n_alg_halo_dofs: int = int(alg_halo_gids.shape[0])

        full_halo_global_ids = np.concatenate(
            [geom_halo_global_ids, alg_halo_gids]
        ).astype(np.int32)

        self._dof_partition = DistributedPartition.from_global_ids(
            owned_global_ids, full_halo_global_ids, self._n_dofs_global, comm
        )

        # General bijective index maps between local_space [0..N_ls) and dof_partition [0..N_own+N_halo)
        n_ls = int(self._local_space_global_dof_ids.shape[0])
        part_all_gids = np.concatenate([owned_global_ids, full_halo_global_ids])
        g2part_all = np.full((self._n_dofs_global,), -1, dtype=np.int32)
        if part_all_gids.size > 0:
            g2part_all[part_all_gids] = np.arange(part_all_gids.shape[0], dtype=np.int32)

        ls_to_part_np = (
            g2part_all[self._local_space_global_dof_ids].astype(np.int32)
            if n_ls > 0
            else np.empty((0,), dtype=np.int32)
        )
        # Note: owned_enr_gids may contain enriched DOFs on isolated owned vertices not in local_space
        n_part_prefix = int(owned_global_ids.shape[0] + geom_halo_global_ids.shape[0])
        if n_part_prefix == n_ls:
            part_to_ls_np = np.empty((n_ls,), dtype=np.int32)
            if n_ls > 0:
                part_to_ls_np[ls_to_part_np] = np.arange(n_ls, dtype=np.int32)
            self._has_extra_part_prefix_dofs = False
        else:
            part_to_ls_np = np.full((n_part_prefix,), -1, dtype=np.int32)
            if n_ls > 0:
                part_to_ls_np[ls_to_part_np] = np.arange(n_ls, dtype=np.int32)
            self._has_extra_part_prefix_dofs = True

        self._is_identity_part_map: bool = (
            not self._has_extra_part_prefix_dofs
            and bool(np.array_equal(ls_to_part_np, np.arange(n_ls, dtype=np.int32)))
        )

        self._part_to_local_space_dofs_np: np.ndarray = part_to_ls_np
        self._local_space_to_part_dofs_np: np.ndarray = ls_to_part_np
        with jax.ensure_compile_time_eval():
            self._part_to_local_space_dofs: jax.Array = jnp.asarray(
                part_to_ls_np, dtype=jnp.int32
            )
            self._local_space_to_part_dofs: jax.Array = jnp.asarray(
                ls_to_part_np, dtype=jnp.int32
            )

        self._can_assemble_nodal_blocks: bool = all(
            bool(f)
            for f in _allgather_pyobj(
                comm, self._compute_local_can_assemble_nodal_blocks()
            )
        )
        self._vertex_partition: DistributedPartition | None = None
        self._eager_halo_cache: dict[tuple[Any, ...], Callable[..., jax.Array]] = {}

    def _compute_local_can_assemble_nodal_blocks(self) -> bool:
        return (
            not self._local_space.is_petrov_galerkin
            and not self.global_has_uncondensed_bubbles
            and not self._is_xfem
            and self._is_identity_part_map
            and self._n_alg_halo_dofs == 0
        )

    def ensure_coupled_global_dof_blocks(
        self,
        extra_global_dof_blocks: Sequence[np.ndarray] = (),
        *,
        extra_needed_halo_gids: np.ndarray | None = None,
    ) -> DistributedPartition:
        """Ensure ``dof_partition.halo_global_ids`` covers all peer-coupled DOFs from auxiliary blocks."""
        if int(self._comm.size) <= 1:
            return self._dof_partition

        peer_gids = _collect_peer_coupled_halo_dofs(
            self._comm,
            self._global_dof_owner,
            extra_global_dof_blocks,
            extra_needed_gids=extra_needed_halo_gids,
        )
        cur_all = np.concatenate(
            [
                self._owned_global_ids_np,
                self._geom_halo_global_ids_np,
                self._alg_halo_global_ids_np,
            ]
        )
        new_alg = (
            peer_gids[~np.isin(peer_gids, cur_all)]
            if peer_gids.size > 0
            else np.empty((0,), dtype=np.int32)
        )
        any_new = any(int(cnt) > 0 for cnt in _allgather_pyobj(self._comm, int(new_alg.shape[0])))
        if not any_new:
            return self._dof_partition

        self._alg_halo_global_ids_np = np.unique(
            np.concatenate([self._alg_halo_global_ids_np, new_alg])
        ).astype(np.int32)
        self._n_alg_halo_dofs = int(self._alg_halo_global_ids_np.shape[0])
        full_halo = np.concatenate(
            [self._geom_halo_global_ids_np, self._alg_halo_global_ids_np]
        ).astype(np.int32)
        self._dof_partition = DistributedPartition.from_global_ids(
            self._owned_global_ids_np, full_halo, self._n_dofs_global, self._comm
        )
        self._eager_halo_cache.clear()
        self._can_assemble_nodal_blocks = all(
            bool(f)
            for f in _allgather_pyobj(
                self._comm, self._compute_local_can_assemble_nodal_blocks()
            )
        )
        return self._dof_partition

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def subdomain(self) -> SubdomainMesh:
        return self._subdomain

    @property
    def comm(self) -> Communicator:
        return self._comm

    @property
    def local_space(self) -> FunctionSpace:
        return self._local_space

    @property
    def dof_partition(self) -> DistributedPartition:
        return self._dof_partition

    @property
    def partition(self) -> DistributedPartition:
        return self._dof_partition

    @property
    def vertex_partition(self) -> DistributedPartition:
        """Lazily constructed scalar vertex :class:`DistributedPartition` for nodal projections."""
        if self._vertex_partition is None:
            # Also include peer-coupled neighbor vertices so vertex CSR / consistent L2 works if needed.
            v_owner_global = np.full(
                (self._subdomain.n_global_vertices,), -1, dtype=np.int32
            )
            for r_i, ov_r in enumerate(
                _allgather_pyobj(self._comm, self._subdomain.owned_global_vertex_ids)
            ):
                if ov_r.size > 0:
                    v_owner_global[ov_r] = r_i
            v_blocks = [
                self._subdomain.global_vertex_ids[blk.cells]
                for blk in self._subdomain.mesh.cell_blocks
                if blk.n_cells > 0
            ]
            peer_v = _collect_peer_coupled_halo_dofs(
                self._comm, v_owner_global, v_blocks
            )
            cur_v = self._subdomain.global_vertex_ids
            alg_v = (
                peer_v[~np.isin(peer_v, cur_v)]
                if peer_v.size > 0
                else np.empty((0,), dtype=np.int32)
            )
            halo_v = np.concatenate(
                [self._subdomain.halo_global_vertex_ids, alg_v]
            ).astype(np.int32)
            self._vertex_partition = DistributedPartition.from_global_ids(
                self._subdomain.owned_global_vertex_ids,
                halo_v,
                self._subdomain.n_global_vertices,
                self._comm,
            )
        return self._vertex_partition

    @property
    def batches(self) -> tuple[Any, ...]:
        return self._local_space.batches

    @property
    def base_batches(self) -> tuple[ElementBatch, ...]:
        return self._base_local_space.batches

    @property
    def is_xfem(self) -> bool:
        return self._is_xfem

    @property
    def enrichments(self) -> tuple[Any, ...]:
        return self._local_space.enrichments if self._is_xfem else ()

    @property
    def global_enrichment_records(self) -> tuple[Any, ...]:
        return self._global_enr_records

    @property
    def n_enr_dofs_global(self) -> int:
        return self._n_enr_global_dofs

    @property
    def n_std_dofs_global(self) -> int:
        return self._n_nodal_global_dofs

    @property
    def enforce_hanging_constraints(self) -> bool:
        return self._enforce_hanging_constraints

    @property
    def hierarchy(self) -> Any:
        return self._hierarchy

    @property
    def hanging_constraints(self) -> tuple[MultiPointConstraint, ...]:
        return self._hanging_constraints

    @property
    def dim(self) -> int:
        return self._local_space.dim

    @property
    def n_components(self) -> int:
        return self._local_space.n_components

    @property
    def n_nodal_enrichments(self) -> int:
        return self._local_space.n_nodal_enrichments

    @property
    def n_dofs_per_node(self) -> int:
        return self._local_space.n_dofs_per_node

    @property
    def node_block_size(self) -> int:
        """Global-consistent nodal block size (``1`` if any rank has uncondensed bubbles)."""
        if self._n_interior_global_dofs > 0:
            return 1
        return self._local_space.n_dofs_per_node * self._local_space.n_components

    @property
    def n_owned(self) -> int:
        return self._dof_partition.n_owned

    @property
    def n_halo(self) -> int:
        return self._dof_partition.n_halo

    @property
    def n_alg_halo_dofs(self) -> int:
        return self._n_alg_halo_dofs

    @property
    def can_assemble_nodal_blocks(self) -> bool:
        return self._can_assemble_nodal_blocks

    @property
    def n_local_dofs(self) -> int:
        return self._local_space.n_dofs

    @property
    def n_dofs_global(self) -> int:
        return self._n_dofs_global

    @property
    def n_global_dofs(self) -> int:
        return self._n_dofs_global

    @property
    def n_nodal_global_dofs(self) -> int:
        return self._n_nodal_global_dofs

    @property
    def n_interior_global_dofs(self) -> int:
        return self._n_interior_global_dofs

    @property
    def n_owned_nodal_dofs(self) -> int:
        return self._n_owned_nodal_dofs

    @property
    def n_halo_nodal_dofs(self) -> int:
        return self._n_halo_nodal_dofs

    @property
    def n_owned_bubble_dofs(self) -> int:
        return self._n_owned_bubble_dofs

    @property
    def has_uncondensed_bubbles(self) -> bool:
        return self._n_owned_bubble_dofs > 0

    @property
    def global_has_uncondensed_bubbles(self) -> bool:
        return self._n_interior_global_dofs > 0

    @property
    def has_condensed_interior(self) -> bool:
        return self._global_has_condensed_interior

    @property
    def has_solution_dependent_basis(self) -> bool:
        return self._global_has_solution_dependent_basis

    @property
    def has_learned_basis(self) -> bool:
        return self._global_has_learned_basis

    @property
    def has_learned_quadrature(self) -> bool:
        return self._global_has_learned_quadrature

    @property
    def global_block_cell_counts(self) -> tuple[int, ...]:
        return self._global_block_cell_counts

    @property
    def global_batch_bubble_offsets(self) -> tuple[int, ...]:
        return self._global_batch_bubble_offsets

    @property
    def local_space_global_dof_ids(self) -> np.ndarray:
        return self._local_space_global_dof_ids

    @property
    def global_dof_owner(self) -> np.ndarray:
        return self._global_dof_owner

    @property
    def part_to_local_space_dofs(self) -> jax.Array:
        return self._part_to_local_space_dofs

    @property
    def local_space_to_part_dofs(self) -> jax.Array:
        return self._local_space_to_part_dofs

    @property
    def part_to_local_space_dofs_np(self) -> np.ndarray:
        return self._part_to_local_space_dofs_np

    @property
    def local_space_to_part_dofs_np(self) -> np.ndarray:
        return self._local_space_to_part_dofs_np

    # ------------------------------------------------------------------
    # Vector layout & halo exchange helpers (100% JIT & AD traceable)
    # ------------------------------------------------------------------

    def zeros_owned(self) -> jax.Array:
        """Return a zero vector of owned DOFs on this rank, shape ``(n_owned,)``."""
        return jnp.zeros((self.n_owned,), dtype=jnp.float64)

    def zeros_local(self) -> jax.Array:
        """Return a zero vector on ``local_space``, shape ``(n_local_dofs,)``."""
        return self._local_space.zeros()

    def part_local_to_space_dofs(self, u_part_local: jax.Array) -> jax.Array:
        """Map ``[owned..., halo..., alg_halo...]`` -> ``local_space`` DOFs."""
        if self._is_identity_part_map:
            return u_part_local[: self.n_local_dofs]
        return u_part_local[self._local_space_to_part_dofs]

    def space_to_part_local_dofs(self, r_local_space: jax.Array) -> jax.Array:
        """Map ``local_space`` DOFs -> ``[owned..., halo..., alg_halo...]``."""
        if self._is_identity_part_map:
            r_prefix = r_local_space
        elif not self._has_extra_part_prefix_dofs:
            r_prefix = r_local_space[self._part_to_local_space_dofs]
        else:
            n_pref = int(self._part_to_local_space_dofs_np.shape[0])
            r_prefix = (
                jnp.zeros((n_pref,), dtype=r_local_space.dtype)
                .at[self._local_space_to_part_dofs]
                .add(r_local_space)
            )
        if self._n_alg_halo_dofs == 0:
            return r_prefix
        return jnp.concatenate(
            [r_prefix, jnp.zeros((self._n_alg_halo_dofs,), dtype=r_prefix.dtype)],
            axis=0,
        )

    def owned_to_part_local(self, u_owned: jax.Array) -> jax.Array:
        """Exchange halo DOFs and return ``[u_owned, u_halo]`` in ``dof_partition`` layout."""
        plan = self._dof_partition.halo_plan
        x_arr = jnp.asarray(u_owned)
        if x_arr.ndim == 0 or x_arr.shape[0] != plan.n_owned:
            raise ValueError(
                f"owned_to_part_local expected u_owned with leading dimension "
                f"plan.n_owned={plan.n_owned}, got shape {x_arr.shape}."
            )
        if self._comm.size == 1 and plan.n_halo == 0:
            return x_arr

        def _halo_body(x_in: jax.Array) -> jax.Array:
            send_buf = x_in[plan.send_indices]
            anc_dtype = x_in.dtype if jnp.issubdtype(x_in.dtype, jnp.inexact) else jnp.float32
            anc = jnp.sum(x_in.astype(anc_dtype))
            recv_buf, out_anc = _raw_halo_exchange_with_anchor(
                send_buf,
                anc,
                send_ranks=plan.send_ranks,
                send_counts=plan.send_counts,
                send_displs=plan.send_displs,
                recv_ranks=plan.recv_ranks,
                recv_counts=plan.recv_counts,
                recv_displs=plan.recv_displs,
                comm=self._comm,
            )
            u_halo = recv_buf if plan.recv_perm is None else recv_buf[plan.recv_perm]
            u_part = jnp.concatenate([x_in, u_halo], axis=0)
            if jnp.issubdtype(x_in.dtype, jnp.inexact):
                u_part = u_part + out_anc.astype(x_in.dtype)
            return u_part

        if isinstance(jnp.zeros((), dtype=jnp.float32), jax.core.Tracer) or isinstance(
            x_arr, jax.core.Tracer
        ):
            return _halo_body(x_arr)

        cache_key = (tuple(int(s) for s in x_arr.shape), str(x_arr.dtype))
        compiled = self._eager_halo_cache.get(cache_key)
        barrier_fn = getattr(self._comm, "barrier", None)
        do_sync = int(self._comm.size) > 1 and callable(barrier_fn)
        if compiled is None:
            lowered = jax.jit(_halo_body).lower(x_arr)
            if do_sync:
                barrier_fn()
            lock = getattr(self._comm, "compile_lock", None)
            if lock is not None:
                with lock:
                    compiled = lowered.compile()
            else:
                compiled = lowered.compile()
            if do_sync:
                barrier_fn()
            self._eager_halo_cache[cache_key] = compiled
        elif do_sync:
            barrier_fn()
        return compiled(x_arr)

    def owned_to_local_space(self, u_owned: jax.Array) -> jax.Array:
        """Exchange halo DOFs and return ``u_local`` in ``local_space`` DOF layout."""
        u_part = self.owned_to_part_local(u_owned)
        return self.part_local_to_space_dofs(u_part)

    def accumulate_part_local_to_owned(self, r_part_local: jax.Array) -> jax.Array:
        """Accumulate ``[r_owned_partial, r_halo_partial]`` into owned DOFs via reverse halo add."""
        r_own = r_part_local[: self.n_owned]
        r_halo = r_part_local[self.n_owned :]
        return r_own + halo_exchange_reverse_add(
            r_halo, self._dof_partition.halo_plan, self._comm
        )

    def accumulate_local_space_to_owned(self, r_local_space: jax.Array) -> jax.Array:
        """Accumulate a ``local_space`` residual/load vector into owned DOFs via reverse halo add."""
        r_part = self.space_to_part_local_dofs(r_local_space)
        return self.accumulate_part_local_to_owned(r_part)

    def gather_to_global(self, u_owned: jax.Array) -> jax.Array:
        """Allgather ``u_owned`` into canonical global ``FunctionSpace`` DOF order ``(n_dofs_global,)``."""
        return gather_distributed_vector(u_owned, self._dof_partition, self._comm)

    def scatter_from_global(self, u_global: jax.Array) -> jax.Array:
        """Extract this rank's ``u_owned`` from a canonical global DOF vector ``(n_dofs_global,)``."""
        return scatter_global_vector(u_global, self._dof_partition)

    def interpolate_owned(
        self,
        fn: Callable[[np.ndarray], np.ndarray | jax.Array],
    ) -> jax.Array:
        """Interpolate a spatial callable ``fn(x)`` directly to this rank's ``u_owned`` vector."""
        u_ls = self._local_space.interpolate(fn)
        u_part = self.space_to_part_local_dofs(u_ls)
        return u_part[: self.n_owned]

    def partition_dof_blocks(
        self,
        extra_local_space_dof_blocks: Sequence[np.ndarray] = (),
    ) -> tuple[np.ndarray, ...]:
        """Return element DOF connectivity blocks mapped to ``dof_partition`` local indices ``[0, n_owned + n_halo)``."""
        ls_to_part = self._local_space_to_part_dofs_np
        out: list[np.ndarray] = []
        for batch in self._local_space.batches:
            out.append(ls_to_part[batch.elem_dofs_np].astype(np.int32))
        for blk in extra_local_space_dof_blocks:
            arr = np.asarray(blk, dtype=np.int32)
            out.append(ls_to_part[arr].astype(np.int32))
        return tuple(out)


__all__ = [
    "DistributedFunctionSpace",
]
