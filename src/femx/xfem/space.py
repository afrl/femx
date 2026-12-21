"""XFEM function space with selective shifted enrichments, cut quadrature, and homogeneous DOF batching."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from ..fem.bcs import MultiPointConstraint
from ..fem.geometry import (
    ElementGeometry,
    compute_element_geometry_from_tabulated,
)
from ..fem.space import FunctionSpace
from ..fem.sparse import SparsityPattern, build_coupled_sparsity_pattern
from ..mesh.mesh import Mesh
from ..reference.elements import CellType, ReferenceElement
from ..reference.quadrature import QuadratureRule, make_quadrature
from .cut_quadrature import (
    CutElementQuadrature,
    InterfaceQuadrature,
    _clip_interface_simplex_against_psi,
    _clip_simplex_1d,
    _clip_simplex_2d,
    _clip_simplex_3d,
    _map_simplex_quadrature_to_ref,
    _simplex_cell_type,
    build_cut_quadrature,
    build_split_hex_24tet_quadrature,
    get_reference_simplex_decomposition,
)
from .enrichment import (
    CrackTipBranchEnrichment,
    CustomEnrichment,
    EnrichmentRecord,
    HeavisideEnrichment,
    RidgeEnrichment,
    XFEMEnrichment,
    _eval_crack_branch_modes_and_grads,
    apply_hex_split_face_correction_jax,
    detect_hex_split_face_diagonals,
    lookup_hex_diag_codes,
)
from .levelset import (
    CUT,
    TIP,
    CrackLevelSet,
    ElementClassification,
    LevelSetGeometry,
    classify_elements,
    compute_vertex_length_scales,
)


@dataclass(frozen=True)
class XFEMBatch:
    """Homogeneous element batch in an :class:`XFEMSpace` (compatible with ``ElementBatch`` duck-typing).

    Every element in an :class:`XFEMBatch` shares identical ``(cell_type, degree)``,
    identical ``is_cut`` status, and identical assembled local DOF count ``n_edofs_b``
    with **zero** ``-1`` or dummy-``0`` DOF padding.
    """

    cell_type: CellType
    degree: int
    element: ReferenceElement
    quadrature: QuadratureRule
    cells_np: np.ndarray
    cells: jax.Array
    elem_dofs_np: np.ndarray
    elem_dofs: jax.Array
    nodal_elem_dofs_np: np.ndarray
    nodal_elem_dofs: jax.Array
    global_cell_indices: np.ndarray
    base_block_index: int
    base_block_local_indices: np.ndarray
    global_cell_offset: int
    geometry: ElementGeometry
    phi_ref: jax.Array
    dphi_dxi_ref: jax.Array
    quad_points: jax.Array
    quad_weights: jax.Array
    test_phi: jax.Array
    test_dphi_dx: jax.Array
    trial_phi: jax.Array
    trial_dphi_dx: jax.Array
    is_cut: bool = False
    n_std_shape_functions: int = 0
    n_enr_shape_functions: int = 0
    cut_quadrature: CutElementQuadrature | None = None
    enrichment_column_specs: tuple[tuple[int, np.ndarray, np.ndarray], ...] = ()
    trial_basis: None = None
    test_basis: None = None
    learned_quadrature: None = None
    cell_features: None = None
    condense_interior: bool = False
    interior_dof_offset: int = 0

    @property
    def n_elements(self) -> int:
        return int(self.cells_np.shape[0])

    @property
    def n_nodes_per_cell(self) -> int:
        return int(self.element.n_nodes)

    @property
    def n_quad_points(self) -> int:
        return int(self.geometry.JxW.shape[1])

    @property
    def is_enriched(self) -> bool:
        return self.n_enr_shape_functions > 0

    @property
    def n_nodal_enrichments(self) -> int:
        return 0

    @property
    def n_dofs_per_node(self) -> int:
        return 1

    @property
    def n_interior_bubbles(self) -> int:
        return 0

    @property
    def has_condensed_interior(self) -> bool:
        return False

    @property
    def n_local_nodal_shape_functions(self) -> int:
        return self.n_std_shape_functions + self.n_enr_shape_functions

    @property
    def n_local_shape_functions(self) -> int:
        return self.n_std_shape_functions + self.n_enr_shape_functions

    @property
    def n_assembled_local_shape_functions(self) -> int:
        return self.n_std_shape_functions + self.n_enr_shape_functions


def _build_multi_levelset_cut_quadrature(
    vertices: np.ndarray,
    cells: np.ndarray,
    ref_element: ReferenceElement,
    level_sets: Sequence[LevelSetGeometry],
    *,
    quadrature_degree: int | None = None,
    n_subrefinements: int = 0,
    snap_tol: float = 1e-12,
    primary_ls_index: int = 0,
) -> CutElementQuadrature:
    """Build cut quadrature when elements may be intersected by >= 2 distinct level sets."""
    if len(level_sets) == 1:
        return build_cut_quadrature(
            vertices,
            cells,
            ref_element,
            level_sets[0],
            quadrature_degree=quadrature_degree,
            n_subrefinements=n_subrefinements,
            snap_tol=snap_tol,
        )

    verts_np = np.asarray(vertices, dtype=np.float64)
    cells_np = np.asarray(cells, dtype=np.int32)
    n_cut = int(cells_np.shape[0])
    p_dim = ref_element.parametric_dim
    dim = verts_np.shape[1]
    n_nodes = ref_element.n_nodes

    extra = 2 if ref_element.cell_type in (CellType.QUAD, CellType.HEXAHEDRON) else 0
    qdeg = (
        max(ref_element.default_quadrature_degree() + extra, 2)
        if quadrature_degree is None
        else int(quadrature_degree)
    )
    vol_rule = make_quadrature(_simplex_cell_type(p_dim), qdeg)
    s_pts = np.asarray(vol_rule.points, dtype=np.float64)
    s_wts = np.asarray(vol_rule.weights, dtype=np.float64)

    tmpl_verts, tmpl_simplices = get_reference_simplex_decomposition(
        ref_element.cell_type, n_subrefinements=n_subrefinements
    )
    clip_fn = (
        _clip_simplex_1d
        if p_dim == 1
        else (_clip_simplex_2d if p_dim == 2 else _clip_simplex_3d)
    )
    safe_pad_xi = tmpl_verts.mean(axis=0)

    # Build primary interface quadrature via build_cut_quadrature on primary_ls
    prim_ls = level_sets[primary_ls_index]
    prim_cq = build_cut_quadrature(
        verts_np,
        cells_np,
        ref_element,
        prim_ls,
        quadrature_degree=qdeg,
        n_subrefinements=n_subrefinements,
        snap_tol=snap_tol,
    )

    elem_vol_xi: list[np.ndarray] = []
    elem_vol_w: list[np.ndarray] = []
    elem_vol_sgn: list[np.ndarray] = []

    cell_coords_all = verts_np[cells_np]
    n_corners = ref_element.cell_type.n_vertices
    spans = np.max(cell_coords_all[:, :n_corners, :], axis=1) - np.min(
        cell_coords_all[:, :n_corners, :], axis=1
    )
    h_elems = np.linalg.norm(spans, axis=-1)

    for e in range(n_cut):
        x_e = cell_coords_all[e]
        cur_simplices = [tmpl_verts[s_conn] for s_conn in tmpl_simplices]

        for ls in level_sets:
            next_simplices: list[np.ndarray] = []
            for s_pts_ref in cur_simplices:
                phi_n, _ = ref_element.tabulate(s_pts_ref)
                x_s = phi_n @ x_e
                phis = ls.evaluate_host(x_s).ravel()
                phis = np.where(np.abs(phis) <= snap_tol * h_elems[e], 0.0, phis)
                sub_v, _ = clip_fn(s_pts_ref, phis, None)
                for sv_pts, _ in sub_v:
                    next_simplices.append(sv_pts)
                if isinstance(ls, CrackLevelSet):
                    # Also clip along psi = 0 if straddling crack front
                    refined_v: list[np.ndarray] = []
                    for sv_pts in next_simplices[-len(sub_v) :] if sub_v else []:
                        p_n2, _ = ref_element.tabulate(sv_pts)
                        psis = ls.evaluate_front_host(p_n2 @ x_e).ravel()
                        psis = np.where(np.abs(psis) <= snap_tol * h_elems[e], 0.0, psis)
                        if np.min(psis) < 0.0 and np.max(psis) > 0.0:
                            sub2, _ = clip_fn(sv_pts, psis, None)
                            refined_v.extend(sv2 for sv2, _ in sub2)
                        else:
                            refined_v.append(sv_pts)
                    if sub_v:
                        next_simplices = next_simplices[: -len(sub_v)] + refined_v
            cur_simplices = next_simplices

        v_xi_parts: list[np.ndarray] = []
        v_w_parts: list[np.ndarray] = []
        v_s_parts: list[np.ndarray] = []
        for sv_pts in cur_simplices:
            q_xi, q_w = _map_simplex_quadrature_to_ref(sv_pts, s_pts, s_wts)
            p_n, _ = ref_element.tabulate(q_xi)
            x_q_sub = p_n @ x_e
            prim_phi = np.asarray(prim_ls.evaluate(x_q_sub), dtype=np.float64).ravel()
            sgn_sub = np.where(prim_phi < 0.0, -1.0, 1.0)
            v_xi_parts.append(q_xi)
            v_w_parts.append(q_w)
            v_s_parts.append(sgn_sub)

        if v_xi_parts:
            elem_vol_xi.append(np.vstack(v_xi_parts))
            elem_vol_w.append(np.concatenate(v_w_parts))
            elem_vol_sgn.append(np.concatenate(v_s_parts))
        else:
            elem_vol_xi.append(safe_pad_xi[None, :].copy())
            elem_vol_w.append(np.zeros((1,), dtype=np.float64))
            elem_vol_sgn.append(np.ones((1,), dtype=np.float64))

    q_max = max(a.shape[0] for a in elem_vol_xi)
    xi_pad = np.broadcast_to(safe_pad_xi[None, None, :], (n_cut, q_max, p_dim)).copy()
    w_pad = np.zeros((n_cut, q_max), dtype=np.float64)
    s_pad = np.ones((n_cut, q_max), dtype=np.float64)
    m_pad = np.zeros((n_cut, q_max), dtype=bool)
    for e in range(n_cut):
        m = elem_vol_xi[e].shape[0]
        xi_pad[e, :m] = elem_vol_xi[e]
        w_pad[e, :m] = elem_vol_w[e]
        s_pad[e, :m] = elem_vol_sgn[e]
        m_pad[e, :m] = elem_vol_w[e] > 0.0

    phi_np, dphi_np = ref_element.tabulate(xi_pad.reshape(-1, p_dim))
    phi_np = phi_np.reshape(n_cut, q_max, n_nodes)
    dphi_np = dphi_np.reshape(n_cut, q_max, n_nodes, p_dim)

    with jax.ensure_compile_time_eval():
        geom = compute_element_geometry_from_tabulated(
            jnp.asarray(verts_np, dtype=jnp.float64),
            jnp.asarray(cells_np, dtype=jnp.int32),
            phi_np,
            dphi_np,
            w_pad,
            p_dim,
        )
        s_jax = jnp.asarray(s_pad, dtype=jnp.float64)
        vol_neg = jnp.sum(jnp.where(s_jax < 0.0, geom.JxW, 0.0), axis=1)
        vol_pos = jnp.sum(jnp.where(s_jax > 0.0, geom.JxW, 0.0), axis=1)
        return CutElementQuadrature(
            geometry=geom,
            xi_q=jnp.asarray(xi_pad, dtype=jnp.float64),
            weights_ref=jnp.asarray(w_pad, dtype=jnp.float64),
            side_sign=s_jax,
            valid_mask=jnp.asarray(m_pad, dtype=jnp.bool_),
            vol_neg=vol_neg,
            vol_pos=vol_pos,
            interface=prim_cq.interface,
        )


class XFEMSpace:
    """Extended Finite Element Function Space in 1D, 2D, and 3D across all 5 cell shapes.

    Global DOF layout:
    - ``0 .. V*U - 1``: standard Lagrange nodal DOFs ``node * U + comp`` (identical to ``base_space``).
    - ``V*U .. V*U + N_enr - 1``: active XFEM enrichment DOFs ``V*U + rec.record_id * U + comp``
      (always an exact multiple of ``U``).
    """

    def __init__(
        self,
        mesh: Mesh,
        n_components: int = 1,
        enrichments: XFEMEnrichment | Sequence[XFEMEnrichment] = (),
        *,
        level_set: LevelSetGeometry | None = None,
        quadrature_degree: int | Mapping[Any, int] | None = None,
        n_subrefinements: int | None = None,
        snap_tol: float = 1e-12,
        enforce_hanging_constraints: bool = True,
        hierarchy: Any = None,
    ) -> None:
        if int(n_components) < 1:
            raise ValueError(f"n_components must be >= 1, got {n_components}.")
        self._mesh = mesh
        self._n_components = int(n_components)
        self._snap_tol = float(snap_tol)
        self._enforce_hanging_constraints = bool(enforce_hanging_constraints)
        self._hierarchy = hierarchy

        if isinstance(enrichments, XFEMEnrichment):
            enr_tuple: tuple[XFEMEnrichment, ...] = (enrichments,)
        else:
            enr_tuple = tuple(enrichments)
            for item in enr_tuple:
                if not isinstance(item, XFEMEnrichment):
                    raise TypeError(
                        f"enrichments entries must be XFEMEnrichment instances, got {type(item).__name__}."
                    )
        self._enrichments: tuple[XFEMEnrichment, ...] = enr_tuple

        # Underlying standard Lagrange space (reused for standard geometry, hanging constraints, etc.)
        self._base_space = FunctionSpace(
            mesh,
            n_components=self._n_components,
            quadrature_degree=quadrature_degree,
            enforce_hanging_constraints=enforce_hanging_constraints,
            hierarchy=hierarchy,
        )
        self._vertices_jax = self._base_space.vertices

        # Deduplicate active level sets preserving first-seen order
        ls_list: list[LevelSetGeometry] = []
        ls_id_to_idx: dict[int, int] = {}
        if level_set is not None:
            ls_id_to_idx[id(level_set)] = 0
            ls_list.append(level_set)
        for enr in enr_tuple:
            if enr.level_set is not None and id(enr.level_set) not in ls_id_to_idx:
                ls_id_to_idx[id(enr.level_set)] = len(ls_list)
                ls_list.append(enr.level_set)
        self._level_sets: tuple[LevelSetGeometry, ...] = tuple(ls_list)

        # Classify mesh elements for each active level set
        self._classifications: tuple[ElementClassification, ...] = tuple(
            classify_elements(mesh, ls, snap_tol=self._snap_tol) for ls in self._level_sets
        )
        h_vert = (
            self._classifications[0].vertex_h
            if self._classifications
            else compute_vertex_length_scales(mesh)
        )

        # Determine cut status per global element across all level sets
        n_total_cells = mesh.n_cells
        is_cut_global = np.zeros((n_total_cells,), dtype=bool)
        is_tip_global = np.zeros((n_total_cells,), dtype=bool)
        for cls_res in self._classifications:
            is_cut_global |= (cls_res.cell_status == CUT) | (cls_res.cell_status == TIP)
            is_tip_global |= cls_res.cell_status == TIP

        # Resolve default n_subrefinements
        any_curved = any(ls.is_curved for ls in self._level_sets)
        any_branch = any(isinstance(e, CrackTipBranchEnrichment) for e in enr_tuple)
        if n_subrefinements is None:
            if any_curved:
                eff_subref = 2 if mesh.dim <= 2 else 1
            elif any_branch:
                eff_subref = 1
            else:
                eff_subref = 0
        else:
            eff_subref = int(n_subrefinements)
            if eff_subref < 0:
                raise ValueError(f"n_subrefinements must be >= 0, got {n_subrefinements}.")
        self._n_subrefinements = eff_subref
        self._ls_id_to_idx: dict[int, int] = dict(ls_id_to_idx)
        self._h_vert: np.ndarray = h_vert
        self._hex_split_map = detect_hex_split_face_diagonals(mesh)

        # Build CutElementQuadrature per mesh CellBlock for all cut cells in that block
        verts_np = np.asarray(mesh.vertices, dtype=np.float64)
        self._block_cut_local_idx: list[np.ndarray] = []
        self._block_cut_quads: list[CutElementQuadrature | None] = []

        for b_idx, base_batch in enumerate(self._base_space.batches):
            s_off = mesh.block_offsets[b_idx]
            e_off = mesh.block_offsets[b_idx + 1]
            cut_loc = np.flatnonzero(is_cut_global[s_off:e_off]).astype(np.int32)
            self._block_cut_local_idx.append(cut_loc)
            if cut_loc.size == 0 or not self._level_sets:
                self._block_cut_quads.append(None)
                continue

            qdeg_b: int | None = None
            if isinstance(quadrature_degree, Mapping):
                key_pair = (base_batch.cell_type, base_batch.degree)
                if key_pair in quadrature_degree:
                    qdeg_b = int(quadrature_degree[key_pair])
                elif base_batch.cell_type in quadrature_degree:
                    qdeg_b = int(quadrature_degree[base_batch.cell_type])
            elif quadrature_degree is not None:
                qdeg_b = int(quadrature_degree)
            if any_branch and qdeg_b is None:
                qdeg_b = max(base_batch.element.default_quadrature_degree() + 4, 6)

            # HEXAHEDRON already decomposes 1-to-24 sub-tetrahedra at n_subrefinements=0,
            # so avoid automatic 8x subrefinement inflation on HEXAHEDRON unless explicitly requested!
            subref_b = (
                0
                if (
                    n_subrefinements is None
                    and base_batch.cell_type == CellType.HEXAHEDRON
                    and not any_branch
                )
                else eff_subref
            )

            if len(self._level_sets) == 1:
                tip_mask_b = is_tip_global[s_off:e_off][cut_loc]
                cq_b = build_cut_quadrature(
                    verts_np,
                    base_batch.cells_np[cut_loc],
                    base_batch.element,
                    self._level_sets[0],
                    quadrature_degree=qdeg_b,
                    n_subrefinements=subref_b,
                    snap_tol=self._snap_tol,
                    is_tip_mask=tip_mask_b,
                )
            else:
                cq_b = _build_multi_levelset_cut_quadrature(
                    verts_np,
                    base_batch.cells_np[cut_loc],
                    base_batch.element,
                    self._level_sets,
                    quadrature_degree=qdeg_b,
                    n_subrefinements=subref_b,
                    snap_tol=self._snap_tol,
                )
            self._block_cut_quads.append(cq_b)

        # Select candidate entities per enrichment (excluding crack-tip nodes from Heaviside on same crack)
        branch_nodes_by_ls: dict[int, np.ndarray] = {}
        raw_candidates: list[np.ndarray] = [np.empty((0,), dtype=np.int32)] * len(enr_tuple)

        for e_i, enr in enumerate(enr_tuple):
            if isinstance(enr, CrackTipBranchEnrichment):
                ls_idx = ls_id_to_idx[id(enr.level_set)]
                cands = enr.select_candidate_entities(mesh, self._classifications[ls_idx])
                raw_candidates[e_i] = cands
                prev = branch_nodes_by_ls.get(id(enr.level_set))
                branch_nodes_by_ls[id(enr.level_set)] = (
                    cands if prev is None else np.unique(np.concatenate([prev, cands]))
                )

        for e_i, enr in enumerate(enr_tuple):
            if isinstance(enr, CrackTipBranchEnrichment):
                continue
            cls_e = (
                self._classifications[ls_id_to_idx[id(enr.level_set)]]
                if enr.level_set is not None
                else None
            )
            excl = (
                branch_nodes_by_ls.get(id(enr.level_set))
                if isinstance(enr, HeavisideEnrichment) and enr.level_set is not None
                else None
            )
            raw_candidates[e_i] = enr.select_candidate_entities(
                mesh, cls_e, excluded_nodes=excl
            )

        # Apply support-volume & orthogonalized H1 energy conditioning guard (support_tol)
        filtered_records: list[EnrichmentRecord] = []
        u_comp = self._n_components
        std_dof_count = mesh.n_vertices * u_comp

        for e_i, enr in enumerate(enr_tuple):
            cands = raw_candidates[e_i]
            if cands.size == 0:
                continue
            keep_mask = self._filter_enrichment_candidates(
                enr, e_i, cands, ls_id_to_idx, h_vert, is_cut_global
            )
            # keep_mask has shape (len(cands), enr.n_modes), bool
            for c_pos, ent_id in enumerate(cands):
                for m_idx in range(enr.n_modes):
                    if not keep_mask[c_pos, m_idx]:
                        continue
                    rec_id = len(filtered_records)
                    dof_off = std_dof_count + rec_id * u_comp
                    if enr.is_cell_local:
                        filtered_records.append(
                            EnrichmentRecord(
                                record_id=rec_id,
                                enrichment_index=e_i,
                                mode_index=m_idx,
                                node_id=-1,
                                element_id=int(ent_id),
                                dof_offset=dof_off,
                            )
                        )
                    else:
                        filtered_records.append(
                            EnrichmentRecord(
                                record_id=rec_id,
                                enrichment_index=e_i,
                                mode_index=m_idx,
                                node_id=int(ent_id),
                                element_id=-1,
                                dof_offset=dof_off,
                            )
                        )

        self._enrichment_records: tuple[EnrichmentRecord, ...] = tuple(filtered_records)
        self._n_std_dofs: int = std_dof_count
        self._n_enr_dofs: int = len(filtered_records) * u_comp
        self._n_dofs: int = self._n_std_dofs + self._n_enr_dofs

        # Build fast ownership lookup tables for M5 & M6
        dof_owner_nodes = np.full((self._n_dofs,), -1, dtype=np.int32)
        dof_owner_elems = np.full((self._n_dofs,), -1, dtype=np.int32)
        if mesh.n_vertices > 0:
            dof_owner_nodes[:std_dof_count] = np.repeat(
                np.arange(mesh.n_vertices, dtype=np.int32), u_comp
            )
        node_to_recs: dict[int, list[EnrichmentRecord]] = {}
        cell_local_to_recs: dict[int, list[EnrichmentRecord]] = {}
        for rec in self._enrichment_records:
            s = rec.dof_offset
            e = s + u_comp
            if rec.node_id >= 0:
                dof_owner_nodes[s:e] = rec.node_id
                node_to_recs.setdefault(rec.node_id, []).append(rec)
            else:
                dof_owner_elems[s:e] = rec.element_id
                cell_local_to_recs.setdefault(rec.element_id, []).append(rec)

        self._dof_owner_nodes: np.ndarray = dof_owner_nodes
        self._dof_owner_elements: np.ndarray = dof_owner_elems
        self._node_to_enrichment_records: dict[int, tuple[EnrichmentRecord, ...]] = {
            nid: tuple(rlist) for nid, rlist in node_to_recs.items()
        }

        # Determine active nonzero EnrichmentRecords per global element and partition into homogeneous batches
        elem_active_recs: list[tuple[EnrichmentRecord, ...]] = [()] * n_total_cells
        elem_active_slots: list[list[tuple[EnrichmentRecord, int]]] = [
            [] for _ in range(n_total_cells)
        ]

        for b_idx, base_batch in enumerate(self._base_space.batches):
            s_off = mesh.block_offsets[b_idx]
            cells_b = base_batch.cells_np
            for loc_e in range(base_batch.n_elements):
                g_e = s_off + loc_e
                active_e: list[tuple[EnrichmentRecord, int]] = []
                # 1. Node-owned PU enrichments on nodes of element g_e
                for local_slot, nid in enumerate(cells_b[loc_e]):
                    recs_n = node_to_recs.get(int(nid))
                    if not recs_n:
                        continue
                    for rec in recs_n:
                        if self._is_record_nonzero_on_element(
                            rec, g_e, b_idx, loc_e, ls_id_to_idx
                        ):
                            active_e.append((rec, local_slot))
                # 2. Cell-local bubble enrichments on element g_e
                recs_c = cell_local_to_recs.get(g_e)
                if recs_c:
                    for rec in recs_c:
                        active_e.append((rec, 0))
                # Canonical order: (enrichment_index, local_slot, mode_index, record_id)
                active_e.sort(
                    key=lambda pair: (
                        pair[0].enrichment_index,
                        pair[1],
                        pair[0].mode_index,
                        pair[0].record_id,
                    )
                )
                elem_active_slots[g_e] = active_e
                elem_active_recs[g_e] = tuple(p[0] for p in active_e)

        self._element_to_enrichment_records: tuple[tuple[EnrichmentRecord, ...], ...] = tuple(
            elem_active_recs
        )

        # Partition elements into:
        # - uncut_std_indices: strictly uncut AND zero active nonzero enrichments
        # - cut_element_indices: is_cut_global == True
        # - blending_element_indices: uncut AND >= 1 active nonzero enrichment
        uncut_std_list: list[int] = []
        cut_elem_list: list[int] = []
        blending_elem_list: list[int] = []

        for g_e in range(n_total_cells):
            if is_cut_global[g_e]:
                cut_elem_list.append(g_e)
            elif len(elem_active_recs[g_e]) > 0:
                blending_elem_list.append(g_e)
            else:
                uncut_std_list.append(g_e)

        self._uncut_std_indices = np.asarray(uncut_std_list, dtype=np.int32)
        self._cut_element_indices = np.asarray(cut_elem_list, dtype=np.int32)
        self._blending_element_indices = np.asarray(blending_elem_list, dtype=np.int32)
        self._modified_element_indices = np.union1d(
            self._cut_element_indices, self._blending_element_indices
        ).astype(np.int32)

        # Build homogeneous XFEMBatch instances
        batches_out: list[XFEMBatch] = []
        global_offset_cursor = 0

        for b_idx, base_batch in enumerate(self._base_space.batches):
            s_off = mesh.block_offsets[b_idx]
            cut_loc_b = self._block_cut_local_idx[b_idx]
            cq_b = self._block_cut_quads[b_idx]
            cut_pos_map: dict[int, int] = {
                int(loc_e): pos for pos, loc_e in enumerate(cut_loc_b)
            }

            # Group local elements in base_batch by (is_cut, has_hex_split, per_enrichment_count_signature)
            is_hex_p1_mixed = (
                base_batch.cell_type == CellType.HEXAHEDRON
                and base_batch.degree == 1
                and bool(self._hex_split_map)
            )
            groups: dict[tuple[bool, bool, tuple[int, ...]], list[int]] = {}
            for loc_e in range(base_batch.n_elements):
                g_e = s_off + loc_e
                c_flag = bool(is_cut_global[g_e])
                split_flag = (
                    tuple(int(v) for v in base_batch.cells_np[loc_e, :8]) in self._hex_split_map
                    if is_hex_p1_mixed
                    else False
                )
                counts_per_enr = [0] * len(enr_tuple)
                for rec, _ in elem_active_slots[g_e]:
                    counts_per_enr[rec.enrichment_index] += 1
                key = (c_flag, split_flag, tuple(counts_per_enr))
                groups.setdefault(key, []).append(loc_e)

            # Emit uncut_std groups first, then blending groups, then cut groups
            sorted_keys = sorted(
                groups.keys(), key=lambda k: (k[0], sum(k[2]), k[1], k[2])
            )
            for (c_flag, _, counts_sig) in sorted_keys:
                loc_list = groups[(c_flag, _, counts_sig)]
                loc_arr = np.asarray(loc_list, dtype=np.int32)
                g_arr = (s_off + loc_arr).astype(np.int32)
                xb = self._build_xfem_batch(
                    b_idx=b_idx,
                    base_batch=base_batch,
                    loc_arr=loc_arr,
                    g_arr=g_arr,
                    is_cut=c_flag,
                    counts_sig=counts_sig,
                    elem_active_slots=elem_active_slots,
                    cut_pos_map=cut_pos_map,
                    block_cut_quad=cq_b,
                    global_cell_offset=global_offset_cursor,
                )
                batches_out.append(xb)
                global_offset_cursor += xb.n_elements

        self._batches: tuple[XFEMBatch, ...] = tuple(batches_out)
        self._hanging_constraints: tuple[MultiPointConstraint, ...] | None = None
        self._sparsity_pattern: SparsityPattern | None = None
        self._lumped_mass_diag: jax.Array | None = None
        self._consistent_mass_diag: jax.Array | None = None
        self._has_positive_lumped_mass: bool | None = None
        self._projection_cache: dict[str, Any] = {}

    def _is_record_nonzero_on_element(
        self,
        rec: EnrichmentRecord,
        g_e: int,
        b_idx: int,
        loc_e: int,
        ls_id_to_idx: Mapping[int, int],
    ) -> bool:
        enr = self._enrichments[rec.enrichment_index]
        if enr.is_cell_local:
            return rec.element_id == g_e
        if isinstance(enr, RidgeEnrichment):
            if enr.mode == "moes":
                ls_idx = ls_id_to_idx[id(enr.level_set)]
                st = int(self._classifications[ls_idx].cell_status[g_e])
                return st in (CUT, TIP)
            return enr.is_element_active(g_e)
        if isinstance(enr, HeavisideEnrichment):
            ls_idx = ls_id_to_idx[id(enr.level_set)]
            cls_res = self._classifications[ls_idx]
            st = int(cls_res.cell_status[g_e])
            if st in (CUT, TIP):
                return True
            # On an UNCUT element, H(phi(x)) is constant (+1 on UNCUT_POS, -1 on UNCUT_NEG);
            # shifted 0.5*(H(phi(x)) - H(phi(x_I))) is identically 0 iff node I has the same sign!
            elem_sgn = -1.0 if st < 0 else 1.0
            node_phi = float(cls_res.nodal_phi[rec.node_id])
            node_sgn = -1.0 if node_phi < 0.0 else 1.0
            del b_idx, loc_e
            return node_sgn != elem_sgn
        return True

    def _filter_enrichment_candidates(
        self,
        enr: XFEMEnrichment,
        enr_idx: int,
        cands: np.ndarray,
        ls_id_to_idx: Mapping[int, int],
        h_vert: np.ndarray,
        is_cut_global: np.ndarray,
    ) -> np.ndarray:
        """Apply support-volume fraction & orthogonalized H1 energy conditioning guard."""
        del enr_idx
        n_cands = int(cands.shape[0])
        n_modes = int(enr.n_modes)
        tol = float(enr.support_tol)
        if tol <= 0.0 or n_cands == 0:
            return np.ones((n_cands, n_modes), dtype=bool)

        if enr.is_cell_local:
            # Cell-local enrichment: check integrated H1+L2 norm against standard cell norm
            keep = np.ones((n_cands, n_modes), dtype=bool)
            cand_map = {int(cid): idx for idx, cid in enumerate(cands)}
            for b_idx, base_batch in enumerate(self._base_space.batches):
                s_off = self._mesh.block_offsets[b_idx]
                loc_hits = [
                    loc_e
                    for loc_e in range(base_batch.n_elements)
                    if (s_off + loc_e) in cand_map
                ]
                if not loc_hits:
                    continue
                loc_arr = np.asarray(loc_hits, dtype=np.int32)
                loc_jax = jnp.asarray(loc_arr, dtype=jnp.int32)
                g_std = base_batch.geometry
                phi_s = g_std.phi if g_std.phi.ndim == 2 else g_std.phi[loc_jax]
                dphi_s = g_std.dphi_dx[loc_jax]
                xq_s = g_std.x_q[loc_jax]
                jxw_s = g_std.JxW[loc_jax]
                invj_s = g_std.inv_J[loc_jax]
                xi_s = (
                    base_batch.quad_points
                    if base_batch.quad_points.ndim == 2
                    else base_batch.quad_points[loc_jax]
                )
                cc_s = self._vertices_jax[base_batch.cells[loc_jax]]
                slots = np.zeros((loc_arr.shape[0], 1), dtype=np.int32)
                for m_idx in range(n_modes):
                    modes = np.full((loc_arr.shape[0], 1), m_idx, dtype=np.int32)
                    p_e, dp_e = enr.evaluate_on_element_batch(
                        base_batch.cell_type,
                        base_batch.degree,
                        cc_s,
                        xi_s,
                        xq_s,
                        invj_s,
                        phi_s,
                        dphi_s,
                        slots,
                        modes,
                    )
                    e_nrm = np.asarray(
                        jnp.sum(
                            (jnp.sum(dp_e[:, :, 0, :] ** 2, axis=-1) + p_e[:, :, 0] ** 2) * jxw_s,
                            axis=1,
                        )
                    )
                    vol_s = np.asarray(jnp.sum(jxw_s, axis=1))
                    for k_pos, loc_e in enumerate(loc_hits):
                        c_pos = cand_map[s_off + loc_e]
                        if e_nrm[k_pos] <= tol * max(vol_s[k_pos], 1e-30):
                            keep[c_pos, m_idx] = False
            return keep

        # Node-owned PU enrichment:
        n_verts = self._mesh.n_vertices
        cand_pos = np.full((n_verts,), -1, dtype=np.int32)
        cand_pos[cands] = np.arange(n_cands, dtype=np.int32)

        # 1. Sub-volume support fraction min(mu_I^-, mu_I^+) / (mu_I^- + mu_I^+) for step/ridge
        vol_ratio_ok = np.ones((n_cands,), dtype=bool)
        if isinstance(enr, (HeavisideEnrichment, RidgeEnrichment)) and enr.level_set is not None:
            ls_idx = ls_id_to_idx[id(enr.level_set)]
            cls_res = self._classifications[ls_idx]
            only_cut_support = isinstance(enr, RidgeEnrichment) and enr.mode == "moes"
            mu_neg = np.zeros((n_cands,), dtype=np.float64)
            mu_pos = np.zeros((n_cands,), dtype=np.float64)
            on_cut_elem = np.zeros((n_cands,), dtype=bool)

            for b_idx, base_batch in enumerate(self._base_space.batches):
                s_off = self._mesh.block_offsets[b_idx]
                cut_loc = self._block_cut_local_idx[b_idx]
                cq_b = self._block_cut_quads[b_idx]
                cut_lookup = {int(le): idx for idx, le in enumerate(cut_loc)}
                elem_vols_np = np.asarray(base_batch.geometry.element_volumes, dtype=np.float64)
                if cq_b is not None:
                    # Evaluate sub-volumes with respect to enr.level_set specifically
                    xq_cut = cq_b.geometry.x_q
                    jxw_cut = cq_b.geometry.JxW
                    if len(self._level_sets) == 1 and ls_idx == 0:
                        vn_np = np.asarray(cq_b.vol_neg, dtype=np.float64)
                        vp_np = np.asarray(cq_b.vol_pos, dtype=np.float64)
                    else:
                        phi_cq = enr.level_set.evaluate(xq_cut)
                        vn_np = np.asarray(jnp.sum(jnp.where(phi_cq < 0.0, jxw_cut, 0.0), axis=1))
                        vp_np = np.asarray(jnp.sum(jnp.where(phi_cq >= 0.0, jxw_cut, 0.0), axis=1))
                else:
                    vn_np = np.empty((0,), dtype=np.float64)
                    vp_np = np.empty((0,), dtype=np.float64)

                cells_b = base_batch.cells_np
                for loc_e in range(base_batch.n_elements):
                    g_e = s_off + loc_e
                    st_e = int(cls_res.cell_status[g_e])
                    if only_cut_support and st_e not in (CUT, TIP):
                        continue
                    c_indices = cand_pos[cells_b[loc_e]]
                    valid_c = c_indices[c_indices >= 0]
                    if valid_c.size == 0:
                        continue
                    if st_e in (CUT, TIP):
                        on_cut_elem[valid_c] = True
                    if loc_e in cut_lookup:
                        cp_i = cut_lookup[loc_e]
                        vn_e, vp_e = float(vn_np[cp_i]), float(vp_np[cp_i])
                    elif st_e < 0:
                        vn_e, vp_e = float(elem_vols_np[loc_e]), 0.0
                    else:
                        vn_e, vp_e = 0.0, float(elem_vols_np[loc_e])
                    mu_neg[valid_c] += vn_e
                    mu_pos[valid_c] += vp_e

            denom = mu_neg + mu_pos
            ratio = np.where(denom > 0.0, np.minimum(mu_neg, mu_pos) / np.maximum(denom, 1e-30), 0.0)
            vol_ratio_ok = np.where(on_cut_elem, ratio >= tol, True)

        # 2. Orthogonalized H1+L2 Gram Schur ratio against N_I across star(I):
        #    rho_{I, m} = (g_ee - g_es^2 / g_ss) / g_ss >= tol
        g_ss = np.zeros((n_cands,), dtype=np.float64)
        g_ee = np.zeros((n_cands, n_modes), dtype=np.float64)
        g_es = np.zeros((n_cands, n_modes), dtype=np.float64)
        verts_np = np.asarray(self._mesh.vertices, dtype=np.float64)

        for b_idx, base_batch in enumerate(self._base_space.batches):
            s_off = self._mesh.block_offsets[b_idx]
            cells_b = base_batch.cells_np
            n_std = base_batch.element.n_nodes
            cut_loc = self._block_cut_local_idx[b_idx]
            cq_b = self._block_cut_quads[b_idx]
            cut_set = set(int(x) for x in cut_loc)

            # Evaluate separately on uncut star elements and cut star elements in this block
            uncut_star_loc = [
                loc_e
                for loc_e in range(base_batch.n_elements)
                if (loc_e not in cut_set)
                and np.any(cand_pos[cells_b[loc_e]] >= 0)
                and (not isinstance(enr, RidgeEnrichment) or enr.is_element_active(s_off + loc_e))
            ]
            for is_sub_cut, sub_locs in ((False, uncut_star_loc), (True, list(cut_loc))):
                if not sub_locs:
                    continue
                loc_arr = np.asarray(sub_locs, dtype=np.int32)
                sub_cells = cells_b[loc_arr]  # (E_s, N_std)
                sub_cpos = cand_pos[sub_cells]  # (E_s, N_std), >= 0 where candidate
                if not np.any(sub_cpos >= 0):
                    continue

                loc_jax = jnp.asarray(loc_arr, dtype=jnp.int32)
                cc_s = jnp.asarray(verts_np[sub_cells], dtype=jnp.float64)
                h_c_s_np = h_vert[sub_cells]  # (E_s, N_std)

                if not is_sub_cut:
                    g_b = base_batch.geometry
                    phi_s_np = (
                        np.broadcast_to(
                            np.asarray(g_b.phi)[None, :, :],
                            (loc_arr.shape[0], g_b.phi.shape[0], n_std),
                        )
                        if g_b.phi.ndim == 2
                        else np.asarray(g_b.phi)[loc_arr]
                    )
                    dphi_s_np = np.asarray(g_b.dphi_dx)[loc_arr]
                    jxw_s_np = np.asarray(g_b.JxW)[loc_arr]
                    phi_s = jnp.asarray(phi_s_np, dtype=jnp.float64)
                    dphi_s = jnp.asarray(dphi_s_np, dtype=jnp.float64)
                    xq_s = g_b.x_q[loc_jax]
                    invj_s = g_b.inv_J[loc_jax]
                    xi_s = (
                        base_batch.quad_points
                        if base_batch.quad_points.ndim == 2
                        else base_batch.quad_points[loc_jax]
                    )
                    side_s = None
                else:
                    assert cq_b is not None
                    phi_s = cq_b.geometry.phi
                    dphi_s = cq_b.geometry.dphi_dx
                    phi_s_np = np.asarray(phi_s, dtype=np.float64)
                    dphi_s_np = np.asarray(dphi_s, dtype=np.float64)
                    jxw_s_np = np.asarray(cq_b.geometry.JxW, dtype=np.float64)
                    xq_s = cq_b.geometry.x_q
                    invj_s = cq_b.geometry.inv_J
                    xi_s = cq_b.xi_q
                    side_s = (
                        cq_b.side_sign
                        if (len(self._level_sets) == 1 and enr.level_set is self._level_sets[0])
                        else None
                    )

                # Standard basis H1+L2 energy per local slot in fast NumPy: (E_s, N_std)
                grad_std_sq = np.sum(dphi_s_np * dphi_s_np, axis=-1)
                e_std = np.sum(
                    (h_c_s_np[:, None, :] ** 2 * grad_std_sq + phi_s_np * phi_s_np)
                    * jxw_s_np[:, :, None],
                    axis=1,
                )
                valid_mask_2d = sub_cpos >= 0
                np.add.at(g_ss, sub_cpos[valid_mask_2d], e_std[valid_mask_2d])

                # Mask out uncut elements if Ridge(moes)
                if isinstance(enr, RidgeEnrichment) and enr.mode == "moes" and not is_sub_cut:
                    continue

                slots_mat = np.where(
                    valid_mask_2d,
                    np.broadcast_to(np.arange(n_std, dtype=np.int32)[None, :], sub_cpos.shape),
                    -1,
                )
                for m_idx in range(n_modes):
                    modes_mat = np.full(slots_mat.shape, m_idx, dtype=np.int32)
                    p_enr_j, dp_enr_j = enr.evaluate_on_element_batch(
                        base_batch.cell_type,
                        base_batch.degree,
                        cc_s,
                        xi_s,
                        xq_s,
                        invj_s,
                        phi_s,
                        dphi_s,
                        slots_mat,
                        modes_mat,
                        side=side_s,
                        cell_vertex_ids=sub_cells,
                    )
                    p_enr = np.asarray(p_enr_j, dtype=np.float64)
                    dp_enr = np.asarray(dp_enr_j, dtype=np.float64)
                    grad_enr_sq = np.sum(dp_enr * dp_enr, axis=-1)
                    grad_dot = np.sum(dp_enr * dphi_s_np, axis=-1)
                    ee_arr = np.sum(
                        (h_c_s_np[:, None, :] ** 2 * grad_enr_sq + p_enr * p_enr)
                        * jxw_s_np[:, :, None],
                        axis=1,
                    )
                    es_arr = np.sum(
                        (h_c_s_np[:, None, :] ** 2 * grad_dot + p_enr * phi_s_np)
                        * jxw_s_np[:, :, None],
                        axis=1,
                    )
                    np.add.at(g_ee[:, m_idx], sub_cpos[valid_mask_2d], ee_arr[valid_mask_2d])
                    np.add.at(g_es[:, m_idx], sub_cpos[valid_mask_2d], es_arr[valid_mask_2d])
            del s_off

        safe_gss = np.maximum(g_ss[:, None], 1e-30)
        if isinstance(enr, HeavisideEnrichment):
            # Shifted Heaviside equals +-N_I on one side of Gamma and 0 on the other, so when
            # all support lies on one side (boundary sliver) it becomes collinear with N_I.
            eff_ee = np.maximum(0.0, g_ee - (g_es * g_es) / safe_gss)
            dim_scale = 1.0
        elif isinstance(enr, RidgeEnrichment):
            eff_ee = g_ee
            dim_scale = np.maximum(h_vert[cands][:, None] ** 2, 1e-30)
        elif isinstance(enr, CrackTipBranchEnrichment):
            eff_ee = g_ee
            dim_scale = np.maximum(h_vert[cands][:, None], 1e-30)
        else:
            eff_ee = g_ee
            dim_scale = 1.0
        rho = np.where(g_ss[:, None] > 0.0, eff_ee / (dim_scale * safe_gss), 0.0)
        energy_ok = rho >= tol
        keep_out = vol_ratio_ok[:, None] & energy_ok
        if (
            isinstance(enr, RidgeEnrichment)
            and enr.mode == "abs"
            and enr.level_set is not None
            and not enr.level_set.is_curved
            and not self._base_space.hanging_constraints
            and any(b.degree >= 2 for b in self._base_space.batches)
        ):
            ls_idx_r = ls_id_to_idx[id(enr.level_set)]
            nonred = self._prune_affine_abs_ridge_nullspace(
                enr, cands, cand_pos, self._classifications[ls_idx_r], verts_np
            )
            keep_out = keep_out & nonred[:, None]
        return keep_out

    def _prune_affine_abs_ridge_nullspace(
        self,
        enr: RidgeEnrichment,
        cands: np.ndarray,
        cand_pos: np.ndarray,
        cls_res: ElementClassification,
        verts_np: np.ndarray,
    ) -> np.ndarray:
        """Eliminate exact ``V_{p-1}`` blending polynomial nullspace for affine ``Ridge(abs)``.

        On uncut degree-``p >= 2`` blending elements with affine ``phi(x)``,
        ``sum_I v(x_I) N_I^(p)(x) (phi(x) - phi(x_I)) == phi(x) v(x) - I_p(phi v)(x) == 0``
        identically for every ``v in V_{p-1}`` vanishing on all cut elements. Removing a
        block-triangular unisolvent pivot set across outer topological entities (vertices,
        open edges, open faces, open cell interiors) preserves the exact function space
        span pointwise everywhere while restoring strict positive-definiteness.
        """
        n_verts = self._mesh.n_vertices
        n_cands = int(cands.shape[0])
        keep = np.ones((n_cands,), dtype=bool)

        cut_node_mask = np.zeros((n_verts,), dtype=bool)
        min_act_deg = np.full((n_verts,), 999, dtype=np.int32)
        for b_idx, base_batch in enumerate(self._base_space.batches):
            s_off = self._mesh.block_offsets[b_idx]
            cells_b = base_batch.cells_np
            deg_b = int(base_batch.degree)
            for loc_e in range(base_batch.n_elements):
                g_e = s_off + loc_e
                st_e = int(cls_res.cell_status[g_e])
                if st_e in (CUT, TIP):
                    cut_node_mask[cells_b[loc_e]] = True
                if st_e in (CUT, TIP) or enr.is_element_active(g_e):
                    min_act_deg[cells_b[loc_e]] = np.minimum(
                        min_act_deg[cells_b[loc_e]], deg_b
                    )

        def _pick_pivots(
            gnodes: np.ndarray, k_drop: int, d_ent: int, tensor_prod: bool, deg_m3: int
        ) -> np.ndarray:
            if k_drop <= 0 or gnodes.size == 0:
                return np.empty((0,), dtype=np.int32)
            order = np.lexsort(verts_np[gnodes].T[::-1])
            gs = gnodes[order]
            if k_drop == 1 or d_ent <= 1 or deg_m3 <= 0:
                return gs[:k_drop]
            pts = verts_np[gs] - np.mean(verts_np[gs], axis=0, keepdims=True)
            if pts.shape[1] > d_ent:
                _, _, vt = np.linalg.svd(pts, full_matrices=False)
                # Canonical sign per tangent axis so shared faces pick identical coordinates
                axes = vt[:d_ent].copy()
                for a_i in range(d_ent):
                    nz = np.flatnonzero(np.abs(axes[a_i]) > 1e-12)
                    if nz.size > 0 and axes[a_i, nz[0]] < 0.0:
                        axes[a_i] = -axes[a_i]
                u = pts @ axes.T
            else:
                u = pts[:, :d_ent]
            scale = np.maximum(np.max(np.abs(u), axis=0, keepdims=True), 1e-30)
            u = u / scale
            exps: list[tuple[int, ...]] = []
            if d_ent == 2:
                for i in range(deg_m3 + 1):
                    for j in range(deg_m3 + 1):
                        if tensor_prod or (i + j <= deg_m3):
                            exps.append((i, j))
            else:
                for i in range(deg_m3 + 1):
                    for j in range(deg_m3 + 1):
                        for k in range(deg_m3 + 1):
                            if tensor_prod or (i + j + k <= deg_m3):
                                exps.append((i, j, k))
            V = np.empty((len(exps), gs.size), dtype=np.float64)
            for r_i, ex in enumerate(exps):
                mon = np.ones((gs.size,), dtype=np.float64)
                for ax_i, p_e in enumerate(ex):
                    if p_e > 0:
                        mon = mon * (u[:, ax_i] ** p_e)
                V[r_i] = mon
            used = np.zeros((gs.size,), dtype=bool)
            picked: list[int] = []
            for r_i in range(min(k_drop, V.shape[0])):
                row_abs = np.where(used, -1.0, np.abs(V[r_i]))
                c_piv = int(np.argmax(row_abs))
                piv_val = float(V[r_i, c_piv])
                if abs(piv_val) <= 1e-14:
                    continue
                used[c_piv] = True
                picked.append(int(gs[c_piv]))
                if r_i + 1 < V.shape[0]:
                    factors = V[r_i + 1 :, c_piv] / piv_val
                    V[r_i + 1 :] -= factors[:, None] * V[r_i : r_i + 1, :]
            return np.asarray(picked, dtype=np.int32)

        dropped_verts = np.zeros((n_verts,), dtype=bool)
        seen_edges: set[tuple[int, ...]] = set()
        seen_faces: set[tuple[int, ...]] = set()

        for b_idx, base_batch in enumerate(self._base_space.batches):
            p = int(base_batch.degree)
            if p < 2:
                continue
            s_off = self._mesh.block_offsets[b_idx]
            cells_b = base_batch.cells_np
            elem = base_batch.element
            ct = base_batch.cell_type
            tdim = ct.topological_dim
            n_corners = ct.n_vertices

            for loc_e in range(base_batch.n_elements):
                g_e = s_off + loc_e
                if int(cls_res.cell_status[g_e]) in (CUT, TIP):
                    continue
                if not enr.is_element_active(g_e):
                    continue
                cell_row = cells_b[loc_e]

                # 1. Outer 0D corners
                for nid in cell_row[:n_corners]:
                    nid_i = int(nid)
                    if not cut_node_mask[nid_i] and int(min_act_deg[nid_i]) >= 2:
                        dropped_verts[nid_i] = True

                # 2. Outer 1D open edges (for 2D/3D cells)
                if tdim >= 2 and elem.edge_local_nodes:
                    for eloc in elem.edge_local_nodes:
                        if not eloc:
                            continue
                        gnodes = cell_row[list(eloc)].astype(np.int32)
                        if np.any(cut_node_mask[gnodes]):
                            continue
                        ekey = tuple(sorted(int(v) for v in gnodes))
                        if ekey in seen_edges:
                            continue
                        seen_edges.add(ekey)
                        p_eff = int(np.min(min_act_deg[gnodes]))
                        if p_eff >= 3:
                            pivs = _pick_pivots(gnodes, p_eff - 2, 1, False, p_eff - 3)
                            dropped_verts[pivs] = True

                # 3. Outer 2D open faces (for 3D cells)
                if tdim == 3 and elem.face_interior_local_nodes:
                    is_quad_f = ct == CellType.HEXAHEDRON
                    for floc in elem.face_interior_local_nodes:
                        if not floc:
                            continue
                        gnodes = cell_row[list(floc)].astype(np.int32)
                        if np.any(cut_node_mask[gnodes]):
                            continue
                        fkey = tuple(sorted(int(v) for v in gnodes))
                        if fkey in seen_faces:
                            continue
                        seen_faces.add(fkey)
                        p_eff = int(np.min(min_act_deg[gnodes]))
                        if is_quad_f and p_eff >= 3:
                            k_f = (p_eff - 2) ** 2
                            pivs = _pick_pivots(gnodes, k_f, 2, True, p_eff - 3)
                            dropped_verts[pivs] = True
                        elif (not is_quad_f) and p_eff >= 4:
                            k_f = (p_eff - 2) * (p_eff - 3) // 2
                            pivs = _pick_pivots(gnodes, k_f, 2, False, p_eff - 4)
                            dropped_verts[pivs] = True

                # 4. Open cell interiors
                if elem.cell_interior_local_nodes:
                    gnodes = cell_row[list(elem.cell_interior_local_nodes)].astype(np.int32)
                    if not np.any(cut_node_mask[gnodes]):
                        if ct == CellType.INTERVAL and p >= 3:
                            pivs = _pick_pivots(gnodes, p - 2, 1, False, p - 3)
                            dropped_verts[pivs] = True
                        elif ct == CellType.QUAD and p >= 3:
                            pivs = _pick_pivots(gnodes, (p - 2) ** 2, 2, True, p - 3)
                            dropped_verts[pivs] = True
                        elif ct == CellType.TRIANGLE and p >= 4:
                            pivs = _pick_pivots(
                                gnodes, (p - 2) * (p - 3) // 2, 2, False, p - 4
                            )
                            dropped_verts[pivs] = True
                        elif ct == CellType.HEXAHEDRON and p >= 3:
                            pivs = _pick_pivots(gnodes, (p - 2) ** 3, 3, True, p - 3)
                            dropped_verts[pivs] = True
                        elif ct == CellType.TETRAHEDRON and p >= 5:
                            pivs = _pick_pivots(
                                gnodes,
                                (p - 2) * (p - 3) * (p - 4) // 6,
                                3,
                                False,
                                p - 5,
                            )
                            dropped_verts[pivs] = True

        drop_cpos = cand_pos[np.flatnonzero(dropped_verts)]
        drop_cpos = drop_cpos[drop_cpos >= 0]
        keep[drop_cpos] = False
        return keep

    def _build_xfem_batch(
        self,
        *,
        b_idx: int,
        base_batch: Any,
        loc_arr: np.ndarray,
        g_arr: np.ndarray,
        is_cut: bool,
        counts_sig: tuple[int, ...],
        elem_active_slots: list[list[tuple[EnrichmentRecord, int]]],
        cut_pos_map: Mapping[int, int],
        block_cut_quad: CutElementQuadrature | None,
        global_cell_offset: int,
    ) -> XFEMBatch:
        u = self._n_components
        n_eb = int(loc_arr.shape[0])
        n_std = int(base_batch.element.n_nodes)
        n_enr = int(sum(counts_sig))
        cells_np = base_batch.cells_np[loc_arr].copy()
        cells_jax = jnp.asarray(cells_np, dtype=jnp.int32)
        loc_jax = jnp.asarray(loc_arr, dtype=jnp.int32)

        # Standard nodal DOFs: (E_b, N_std * U)
        std_dofs_np = base_batch.nodal_elem_dofs_np[loc_arr].copy()

        # Enriched DOFs: (E_b, n_enr * U), grouped per enrichment index so batch evaluation is vectorized
        enr_col_specs: list[tuple[int, np.ndarray, np.ndarray]] = []
        if n_enr > 0:
            enr_dofs_np = np.empty((n_eb, n_enr * u), dtype=np.int32)
            # Organize columns by enrichment_index in counts_sig order
            col_offsets = [0]
            for cnt in counts_sig:
                col_offsets.append(col_offsets[-1] + cnt)

            for e_i, cnt in enumerate(counts_sig):
                if cnt == 0:
                    continue
                slots_ei = np.empty((n_eb, cnt), dtype=np.int32)
                modes_ei = np.empty((n_eb, cnt), dtype=np.int32)
                c_start = col_offsets[e_i]
                for row_pos, g_e in enumerate(g_arr):
                    items_ei = [
                        (rec, lslot)
                        for rec, lslot in elem_active_slots[int(g_e)]
                        if rec.enrichment_index == e_i
                    ]
                    for k_loc, (rec, lslot) in enumerate(items_ei):
                        slots_ei[row_pos, k_loc] = lslot
                        modes_ei[row_pos, k_loc] = rec.mode_index
                        col_k = c_start + k_loc
                        for c_u in range(u):
                            enr_dofs_np[row_pos, col_k * u + c_u] = rec.dof_offset + c_u
                enr_col_specs.append((e_i, slots_ei, modes_ei))

            elem_dofs_np = np.concatenate([std_dofs_np, enr_dofs_np], axis=1).astype(np.int32)
        else:
            elem_dofs_np = std_dofs_np

        elem_dofs_jax = jnp.asarray(elem_dofs_np, dtype=jnp.int32)
        std_dofs_jax = jnp.asarray(std_dofs_np, dtype=jnp.int32)

        hex_split_codes = (
            lookup_hex_diag_codes(cells_np, self._hex_split_map)
            if (
                base_batch.cell_type == CellType.HEXAHEDRON
                and base_batch.degree == 1
                and bool(self._hex_split_map)
            )
            else np.zeros((n_eb, 6), dtype=np.int32)
        )
        has_hex_split = bool(np.any(hex_split_codes != 0))

        # Extract or slice volumetric geometry & quadrature
        cut_quad_sub: CutElementQuadrature | None = None
        if not is_cut:
            if has_hex_split:
                xi_24_np, w_24_np = build_split_hex_24tet_quadrature(1)
                n_q24 = xi_24_np.shape[0]
                p_24_np, dp_24_np = base_batch.element.tabulate(xi_24_np)
                with jax.ensure_compile_time_eval():
                    q_pts_b = jnp.asarray(xi_24_np, dtype=jnp.float64)
                    q_wts_b = jnp.asarray(w_24_np, dtype=jnp.float64)
                    quad_rule_b = QuadratureRule(
                        points=q_pts_b,
                        weights=q_wts_b,
                        degree=4,
                        cell_type=CellType.HEXAHEDRON,
                    )
                    geom_iso = compute_element_geometry_from_tabulated(
                        self._vertices_jax,
                        cells_jax,
                        p_24_np,
                        dp_24_np,
                        w_24_np,
                        base_batch.element.parametric_dim,
                    )
                    xi_3d_s = jnp.broadcast_to(q_pts_b[None, :, :], (n_eb, n_q24, 3))
                    p_3d_s = jnp.broadcast_to(
                        jnp.asarray(p_24_np, dtype=jnp.float64)[None, :, :],
                        (n_eb, n_q24, n_std),
                    )
                    dp_3d_s = jnp.broadcast_to(
                        jnp.asarray(dp_24_np, dtype=jnp.float64)[None, :, :, :],
                        (n_eb, n_q24, n_std, 3),
                    )
                    phi_ref_b, dphi_dxi_ref_b = apply_hex_split_face_correction_jax(
                        xi_3d_s, p_3d_s, dp_3d_s, hex_split_codes
                    )
                    assert geom_iso.inv_J is not None
                    dphi_dx_corr = jnp.einsum(
                        "eqnp,eqdp->eqnd", dphi_dxi_ref_b, geom_iso.inv_J
                    )
                    geom_b = ElementGeometry(
                        phi=phi_ref_b,
                        dphi_dx=dphi_dx_corr,
                        JxW=geom_iso.JxW,
                        det_J=geom_iso.det_J,
                        x_q=geom_iso.x_q,
                        element_volumes=geom_iso.element_volumes,
                        inv_J=geom_iso.inv_J,
                    )
            else:
                needs_abs_blend_quad = (
                    n_enr > 0
                    and base_batch.degree >= 2
                    and any(
                        cnt > 0
                        and isinstance(self._enrichments[e_i], RidgeEnrichment)
                        and self._enrichments[e_i].mode == "abs"
                        for e_i, cnt in enumerate(counts_sig)
                    )
                )
                if needs_abs_blend_quad:
                    with jax.ensure_compile_time_eval():
                        qdeg_blend = max(int(base_batch.quadrature.degree) + 4, 6)
                        quad_rule_b = make_quadrature(base_batch.cell_type, qdeg_blend)
                        p_bl_np, dp_bl_np = base_batch.element.tabulate(
                            np.asarray(quad_rule_b.points, dtype=np.float64)
                        )
                        geom_b = compute_element_geometry_from_tabulated(
                            self._vertices_jax,
                            cells_jax,
                            p_bl_np,
                            dp_bl_np,
                            quad_rule_b.weights,
                            base_batch.element.parametric_dim,
                        )
                        phi_ref_b = jnp.asarray(p_bl_np, dtype=jnp.float64)
                        dphi_dxi_ref_b = jnp.asarray(dp_bl_np, dtype=jnp.float64)
                        q_pts_b = quad_rule_b.points
                        q_wts_b = quad_rule_b.weights
                else:
                    g_base = base_batch.geometry
                    phi_b = g_base.phi if g_base.phi.ndim == 2 else g_base.phi[loc_jax]
                    geom_b = ElementGeometry(
                        phi=phi_b,
                        dphi_dx=g_base.dphi_dx[loc_jax],
                        JxW=g_base.JxW[loc_jax],
                        det_J=g_base.det_J[loc_jax],
                        x_q=g_base.x_q[loc_jax],
                        element_volumes=g_base.element_volumes[loc_jax],
                        inv_J=None if g_base.inv_J is None else g_base.inv_J[loc_jax],
                    )
                    phi_ref_b = base_batch.phi_ref
                    dphi_dxi_ref_b = base_batch.dphi_dxi_ref
                    q_pts_b = base_batch.quad_points
                    q_wts_b = base_batch.quad_weights
                    quad_rule_b = base_batch.quadrature
        else:
            assert block_cut_quad is not None
            cpos_np = np.asarray([cut_pos_map[int(le)] for le in loc_arr], dtype=np.int32)
            cpos_jax = jnp.asarray(cpos_np, dtype=jnp.int32)
            gc = block_cut_quad.geometry
            geom_b = ElementGeometry(
                phi=gc.phi[cpos_jax],
                dphi_dx=gc.dphi_dx[cpos_jax],
                JxW=gc.JxW[cpos_jax],
                det_J=gc.det_J[cpos_jax],
                x_q=gc.x_q[cpos_jax],
                element_volumes=gc.element_volumes[cpos_jax],
                inv_J=None if gc.inv_J is None else gc.inv_J[cpos_jax],
            )
            if_full = block_cut_quad.interface
            if_sub = InterfaceQuadrature(
                xi_q=if_full.xi_q[cpos_jax],
                x_q=if_full.x_q[cpos_jax],
                dsW=if_full.dsW[cpos_jax],
                normals=if_full.normals[cpos_jax],
                phi_ref=if_full.phi_ref[cpos_jax],
                dphi_dx=if_full.dphi_dx[cpos_jax],
                valid_mask=if_full.valid_mask[cpos_jax],
            )
            p_dim = base_batch.element.parametric_dim
            xi_sub_np = np.asarray(block_cut_quad.xi_q[cpos_jax], dtype=np.float64)
            _, dphi_sub_np = base_batch.element.tabulate(xi_sub_np.reshape(-1, p_dim))
            phi_ref_b = geom_b.phi
            dphi_dxi_ref_b = jnp.asarray(
                dphi_sub_np.reshape(n_eb, xi_sub_np.shape[1], n_std, p_dim),
                dtype=jnp.float64,
            )
            if has_hex_split:
                with jax.ensure_compile_time_eval():
                    assert geom_b.inv_J is not None
                    phi_ref_b, dphi_dxi_ref_b = apply_hex_split_face_correction_jax(
                        block_cut_quad.xi_q[cpos_jax],
                        phi_ref_b,
                        dphi_dxi_ref_b,
                        hex_split_codes,
                    )
                    dphi_dx_c = jnp.einsum(
                        "eqnp,eqdp->eqnd", dphi_dxi_ref_b, geom_b.inv_J
                    )
                    geom_b = ElementGeometry(
                        phi=phi_ref_b,
                        dphi_dx=dphi_dx_c,
                        JxW=geom_b.JxW,
                        det_J=geom_b.det_J,
                        x_q=geom_b.x_q,
                        element_volumes=geom_b.element_volumes,
                        inv_J=geom_b.inv_J,
                    )
                    # Also conform interface trace phi_ref & dphi_dx on Gamma cap K_e
                    xi_if_np = np.asarray(if_sub.xi_q, dtype=np.float64)
                    _, dphi_if_np = base_batch.element.tabulate(xi_if_np.reshape(-1, p_dim))
                    dphi_dxi_if = jnp.asarray(
                        dphi_if_np.reshape(n_eb, xi_if_np.shape[1], n_std, p_dim),
                        dtype=jnp.float64,
                    )
                    geom_if_iso = compute_element_geometry_from_tabulated(
                        self._vertices_jax,
                        cells_jax,
                        if_sub.phi_ref,
                        dphi_dxi_if,
                        jnp.ones_like(if_sub.dsW),
                        p_dim,
                    )
                    assert geom_if_iso.inv_J is not None
                    phi_if_c, dphi_dxi_if_c = apply_hex_split_face_correction_jax(
                        if_sub.xi_q, if_sub.phi_ref, dphi_dxi_if, hex_split_codes
                    )
                    dphi_dx_if_c = jnp.einsum(
                        "eqnp,eqdp->eqnd", dphi_dxi_if_c, geom_if_iso.inv_J
                    )
                    if_sub = InterfaceQuadrature(
                        xi_q=if_sub.xi_q,
                        x_q=if_sub.x_q,
                        dsW=if_sub.dsW,
                        normals=if_sub.normals,
                        phi_ref=phi_if_c,
                        dphi_dx=dphi_dx_if_c,
                        valid_mask=if_sub.valid_mask,
                    )
            cut_quad_sub = CutElementQuadrature(
                geometry=geom_b,
                xi_q=block_cut_quad.xi_q[cpos_jax],
                weights_ref=block_cut_quad.weights_ref[cpos_jax],
                side_sign=block_cut_quad.side_sign[cpos_jax],
                valid_mask=block_cut_quad.valid_mask[cpos_jax],
                vol_neg=block_cut_quad.vol_neg[cpos_jax],
                vol_pos=block_cut_quad.vol_pos[cpos_jax],
                interface=if_sub,
            )
            q_pts_b = cut_quad_sub.xi_q
            q_wts_b = cut_quad_sub.weights_ref
            quad_rule_b = base_batch.quadrature

        # Precompute combined [std, enr] physical basis on default vertices
        full_phi, full_dphi_dx = self._eval_combined_basis_on_geom(
            cell_type=base_batch.cell_type,
            degree=base_batch.degree,
            cells_jax=cells_jax,
            cells_np=cells_np,
            verts_jax=self._vertices_jax,
            geom=geom_b,
            xi_q=q_pts_b,
            enr_col_specs=tuple(enr_col_specs),
            cut_quad=cut_quad_sub,
        )

        return XFEMBatch(
            cell_type=base_batch.cell_type,
            degree=base_batch.degree,
            element=base_batch.element,
            quadrature=quad_rule_b,
            cells_np=cells_np,
            cells=cells_jax,
            elem_dofs_np=elem_dofs_np,
            elem_dofs=elem_dofs_jax,
            nodal_elem_dofs_np=elem_dofs_np,
            nodal_elem_dofs=elem_dofs_jax,
            global_cell_indices=g_arr,
            base_block_index=b_idx,
            base_block_local_indices=loc_arr,
            global_cell_offset=global_cell_offset,
            geometry=geom_b,
            phi_ref=phi_ref_b,
            dphi_dxi_ref=dphi_dxi_ref_b,
            quad_points=q_pts_b,
            quad_weights=q_wts_b,
            test_phi=full_phi,
            test_dphi_dx=full_dphi_dx,
            trial_phi=full_phi,
            trial_dphi_dx=full_dphi_dx,
            is_cut=is_cut,
            n_std_shape_functions=n_std,
            n_enr_shape_functions=n_enr,
            cut_quadrature=cut_quad_sub,
            enrichment_column_specs=tuple(enr_col_specs),
        )

    def _eval_combined_basis_on_geom(
        self,
        *,
        cell_type: CellType,
        degree: int,
        cells_jax: jax.Array,
        cells_np: np.ndarray | None = None,
        verts_jax: jax.Array,
        geom: ElementGeometry,
        xi_q: jax.Array,
        enr_col_specs: tuple[tuple[int, np.ndarray, np.ndarray], ...],
        cut_quad: CutElementQuadrature | None,
    ) -> tuple[jax.Array, jax.Array]:
        if not enr_col_specs:
            return geom.phi, geom.dphi_dx

        n_eb = int(cells_jax.shape[0])
        q_cnt = int(geom.x_q.shape[1])
        phi_std_3d = (
            jnp.broadcast_to(geom.phi[None, :, :], (n_eb, q_cnt, geom.phi.shape[1]))
            if geom.phi.ndim == 2
            else geom.phi
        )
        assert geom.inv_J is not None
        cc = verts_jax[cells_jax]

        phi_parts = [phi_std_3d]
        dphi_parts = [geom.dphi_dx]

        for e_i, slots_ei, modes_ei in enr_col_specs:
            enr = self._enrichments[e_i]
            side_ei = None
            if (
                cut_quad is not None
                and len(self._level_sets) == 1
                and enr.level_set is self._level_sets[0]
            ):
                side_ei = cut_quad.side_sign
            p_ei, dp_ei = enr.evaluate_on_element_batch(
                cell_type,
                degree,
                cc,
                xi_q,
                geom.x_q,
                geom.inv_J,
                phi_std_3d,
                geom.dphi_dx,
                slots_ei,
                modes_ei,
                side=side_ei,
                cell_vertex_ids=cells_np,
            )
            phi_parts.append(p_ei)
            dphi_parts.append(dp_ei)

        return jnp.concatenate(phi_parts, axis=2), jnp.concatenate(dphi_parts, axis=2)

    # ------------------------------------------------------------------
    # Properties & Metadata (for Problem, Solution, M5 Incremental, & M6 Distributed)
    # ------------------------------------------------------------------

    @property
    def base_space(self) -> FunctionSpace:
        return self._base_space

    @property
    def mesh(self) -> Mesh:
        return self._mesh

    @property
    def enrichments(self) -> tuple[XFEMEnrichment, ...]:
        return self._enrichments

    @property
    def level_sets(self) -> tuple[LevelSetGeometry, ...]:
        return self._level_sets

    @property
    def classifications(self) -> tuple[ElementClassification, ...]:
        return self._classifications

    @property
    def enrichment_records(self) -> tuple[EnrichmentRecord, ...]:
        return self._enrichment_records

    @property
    def dof_owner_nodes(self) -> np.ndarray:
        return self._dof_owner_nodes

    @property
    def dof_owner_elements(self) -> np.ndarray:
        return self._dof_owner_elements

    @property
    def node_to_enrichment_records(self) -> dict[int, tuple[EnrichmentRecord, ...]]:
        return self._node_to_enrichment_records

    @property
    def element_to_enrichment_records(self) -> tuple[tuple[EnrichmentRecord, ...], ...]:
        return self._element_to_enrichment_records

    @property
    def uncut_std_indices(self) -> np.ndarray:
        return self._uncut_std_indices

    @property
    def cut_element_indices(self) -> np.ndarray:
        return self._cut_element_indices

    @property
    def blending_element_indices(self) -> np.ndarray:
        return self._blending_element_indices

    @property
    def modified_element_indices(self) -> np.ndarray:
        return self._modified_element_indices

    @property
    def n_subrefinements(self) -> int:
        return self._n_subrefinements

    @property
    def batches(self) -> tuple[XFEMBatch, ...]:
        return self._batches

    @property
    def cut_batches(self) -> tuple[XFEMBatch, ...]:
        return tuple(b for b in self._batches if b.is_cut)

    @property
    def enriched_or_cut_batches(self) -> tuple[XFEMBatch, ...]:
        return tuple(b for b in self._batches if b.is_cut or b.is_enriched)

    @property
    def is_mixed(self) -> bool:
        return len(self._batches) > 1

    @property
    def vertices(self) -> jax.Array:
        return self._vertices_jax

    @property
    def n_components(self) -> int:
        return self._n_components

    @property
    def n_nodes(self) -> int:
        return self._mesh.n_vertices

    @property
    def n_elements(self) -> int:
        return self._mesh.n_cells

    @property
    def n_std_dofs(self) -> int:
        return self._n_std_dofs

    @property
    def n_enr_dofs(self) -> int:
        return self._n_enr_dofs

    @property
    def n_dofs(self) -> int:
        return self._n_dofs

    @property
    def n_nodal_global_dofs(self) -> int:
        return self._n_std_dofs

    @property
    def n_nodal_enrichments(self) -> int:
        return 0

    @property
    def n_dofs_per_node(self) -> int:
        return 1

    @property
    def node_block_size(self) -> int:
        return self._n_components

    @property
    def dim(self) -> int:
        return self._mesh.dim

    @property
    def is_petrov_galerkin(self) -> bool:
        # Routes femx.fem.assembly through general per-batch (elem_dofs, test_phi, trial_phi) kernels!
        return True

    @property
    def has_learned_basis(self) -> bool:
        return False

    @property
    def has_solution_dependent_basis(self) -> bool:
        return False

    @property
    def has_learned_quadrature(self) -> bool:
        return False

    @property
    def has_per_element_quadrature(self) -> bool:
        return any(b.is_cut or b.phi_ref.ndim == 3 for b in self._batches)

    @property
    def condense_interior(self) -> bool:
        return False

    @property
    def has_condensed_interior(self) -> bool:
        return False

    @property
    def hessian_tol(self) -> float:
        return 1e-8

    @property
    def enforce_hanging_constraints(self) -> bool:
        return self._enforce_hanging_constraints

    @property
    def hierarchy(self) -> Any:
        return self._hierarchy

    @property
    def hanging_constraints(self) -> tuple[MultiPointConstraint, ...]:
        if self._hanging_constraints is None:
            self._hanging_constraints = self._build_xfem_hanging_constraints()
        return self._hanging_constraints

    def _build_xfem_hanging_constraints(self) -> tuple[MultiPointConstraint, ...]:
        """Extend standard hanging constraints with exact XFEM shift & enriched-DOF continuity."""
        if not self._enforce_hanging_constraints:
            return ()
        base_mpcs = tuple(self._base_space.hanging_constraints)
        if not base_mpcs or self._n_enr_dofs == 0:
            return base_mpcs

        from ..fem.hanging import (
            _EdgeEntity,
            _FaceEntity,
            _discover_edge_hierarchy,
            _discover_face_hierarchy_3d,
            _invert_edge_xi,
            _invert_face_xi,
            _orient_quad_face_to_canonical,
            _orient_tri_face_to_canonical,
        )
        from ..mesh.mesh import _CELL_EDGE_PAIRS
        from ..reference.elements import get_reference_element

        u_comp = self._n_components
        verts_np = np.asarray(self._mesh.vertices, dtype=np.float64)
        n_verts = self._mesh.n_vertices
        td = self._mesh.topological_dim

        # Identify topological corner vertices across all cell blocks (fallback only)
        is_corner = np.zeros((n_verts,), dtype=bool)
        for cb in self._mesh.cell_blocks:
            if cb.n_cells > 0:
                n_c = cb.cell_type.n_vertices
                is_corner[cb.cells[:, :n_c].ravel()] = True

        # Extract scalar node-level hanging rules from component 0 of base_mpcs
        node_hang_rules: list[tuple[int, tuple[int, ...], tuple[float, ...], float]] = []
        for mpc in base_mpcs:
            if mpc.dependent_dof < self._n_std_dofs and (mpc.dependent_dof % u_comp == 0):
                s_node = mpc.dependent_dof // u_comp
                m_nodes = tuple(ind // u_comp for ind in mpc.independent_dofs)
                node_hang_rules.append((s_node, m_nodes, mpc.weights, mpc.offset))

        if not node_hang_rules:
            return base_mpcs

        # Detect 1-master coincident duplicate-node ties (e.g. p >= 2 AdaptiveMesh
        # where a fine sub-cell corner coincides with a coarse edge/face interior node).
        coincident_master_of: dict[int, int] = {}
        coincident_slaves_of: dict[int, list[int]] = {}
        for s_node, m_nodes, m_wts, m_off in node_hang_rules:
            if (
                len(m_nodes) == 1
                and abs(float(m_wts[0]) - 1.0) <= 1e-12
                and abs(float(m_off)) <= 1e-14
            ):
                m0 = int(m_nodes[0])
                h_scale = max(float(self._h_vert[s_node]), 1.0)
                if float(np.linalg.norm(verts_np[s_node] - verts_np[m0])) <= 1e-8 * h_scale:
                    coincident_master_of[s_node] = m0
                    coincident_slaves_of.setdefault(m0, []).append(s_node)

        # Build exact coarse-to-fine edge (2D/3D) and face (3D) entity hierarchy
        tol = 1e-10
        edge_map: dict[tuple[int, int], _EdgeEntity] = {}
        face_map: dict[tuple[Any, ...], _FaceEntity] = {}

        if td >= 2:
            for blk in self._mesh.cell_blocks:
                if blk.n_cells == 0:
                    continue
                ct = blk.cell_type
                deg = blk.degree
                ref = get_reference_element(ct, deg)
                epairs = _CELL_EDGE_PAIRS[ct]
                eloc = ref.edge_local_nodes
                cells = blk.cells

                for e_idx in range(blk.n_cells):
                    row = cells[e_idx]
                    for ep_i, (a_i, b_i) in enumerate(epairs):
                        v0, v1 = int(row[a_i]), int(row[b_i])
                        int_loc = eloc[ep_i]
                        if v0 < v1:
                            ekey = (v0, v1)
                            enodes = (v0, v1, *(int(row[k]) for k in int_loc))
                        else:
                            ekey = (v1, v0)
                            enodes = (v1, v0, *(int(row[k]) for k in reversed(int_loc)))
                        ent = edge_map.get(ekey)
                        if ent is None:
                            ent = _EdgeEntity(corners=ekey, min_cell_degree=deg)
                            edge_map[ekey] = ent
                        ent.add_rep(deg, enodes, deg)

                    if td == 3:
                        fct = ct.facet_cell_type
                        assert fct is not None
                        for lf_nodes in ref.facet_local_nodes:
                            raw_f = [int(row[k]) for k in lf_nodes]
                            if fct == CellType.TRIANGLE:
                                canon_c, canon_nodes = _orient_tri_face_to_canonical(raw_f, deg)
                                u0, u1, u2 = canon_c
                                fkey: tuple[Any, ...] = ("tri", u0, u1, u2)
                                f_edges: tuple[tuple[int, int], ...] = (
                                    (u0, u1),
                                    (u1, u2),
                                    (u0, u2),
                                )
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

                            fent = face_map.get(fkey)
                            if fent is None:
                                fent = _FaceEntity(
                                    fkey=fkey,
                                    cell_type=fct,
                                    corners=canon_c,
                                    bounding_edges=f_edges,
                                    min_cell_degree=deg,
                                )
                                face_map[fkey] = fent
                            fent.add_rep(deg, canon_nodes, deg)

        edge_descendants, edge_root = (
            _discover_edge_hierarchy(verts_np, edge_map, tol) if edge_map else ({}, {})
        )

        quad_two_tri_splits: list[
            tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...], tuple[int, int]]
        ] = []
        split_tri_fkeys: set[tuple[Any, ...]] = set()
        stitched_skip_fkeys: set[tuple[Any, ...]] = set()
        if td == 3 and face_map:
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
                q_degs = set(fent.reps_by_degree.keys())
                t1_degs = set(face_map[ft1].reps_by_degree.keys())
                t2_degs = set(face_map[ft2].reps_by_degree.keys())
                if (q_degs | t1_degs | t2_degs) == {1}:
                    continue
                quad_two_tri_splits.append((fk, ft1, ft2, diag_ek))
                split_tri_fkeys.add(ft1)
                split_tri_fkeys.add(ft2)

        if td == 3 and face_map:
            face_descendants, face_root, face_cross_edges = _discover_face_hierarchy_3d(
                verts_np,
                face_map,
                edge_map,
                edge_root,
                tol,
                skip_fkeys=stitched_skip_fkeys,
            )
        else:
            face_descendants, face_root, face_cross_edges = {}, {}, {}

        def _expand_with_coincident(node_set: set[int]) -> set[int]:
            out = set(node_set)
            for nid in list(node_set):
                for slv in coincident_slaves_of.get(nid, ()):
                    out.add(slv)
                mst = coincident_master_of.get(nid)
                if mst is not None:
                    out.add(mst)
            return out

        # Collect non-conforming / hp root edges & 3D root faces and per-node incident fine sub-entities
        # Entity info tuple: (cell_type, p_c, corners, master_rep, all_entity_nodes)
        nc_edge_infos: list[tuple[CellType, int, tuple[int, ...], tuple[int, ...], set[int]]] = []
        nc_face_infos: list[tuple[CellType, int, tuple[int, ...], tuple[int, ...], set[int]]] = []
        # Per-node list of fine sub-entity node tuples (corners_tuple, full_rep_tuple) on NC interfaces
        node_nc_subentities: dict[int, list[tuple[tuple[int, ...], tuple[int, ...]]]] = {}

        def _register_subentity(corners_t: tuple[int, ...], rep_t: tuple[int, ...]) -> None:
            exp_nodes = _expand_with_coincident(set(rep_t))
            for nid in exp_nodes:
                node_nc_subentities.setdefault(nid, []).append((corners_t, rep_t))

        for ek, ent in sorted(edge_map.items()):
            if ek in edge_root:
                continue
            desc_es = edge_descendants.get(ek, [])
            is_nc_or_hp = (
                bool(desc_es)
                or len(ent.reps_by_degree) > 1
                or any(len(v) > 1 for v in ent.reps_by_degree.values())
            )
            if not is_nc_or_hp:
                continue
            p_c = min(ent.reps_by_degree.keys())
            master_rep = ent.reps_by_degree[p_c][0]
            nodes_e: set[int] = set()
            for rep_list in ent.reps_by_degree.values():
                for rep in rep_list:
                    nodes_e.update(rep)
                    if not desc_es:
                        _register_subentity(ek, rep)
            for de in desc_es:
                dent = edge_map[de]
                for rep_list in dent.reps_by_degree.values():
                    for rep in rep_list:
                        nodes_e.update(rep)
                        _register_subentity(de, rep)
            nodes_e = _expand_with_coincident(nodes_e)
            nc_edge_infos.append((CellType.INTERVAL, p_c, ek, master_rep, nodes_e))

        split_quad_set = {fq for fq, _, _, _ in quad_two_tri_splits}
        if td == 3:
            for fq, ft1, ft2, diag_ek in quad_two_tri_splits:
                qent = face_map[fq]
                p_q = min(qent.reps_by_degree.keys())
                q_master = qent.reps_by_degree[p_q][0]
                nodes_q: set[int] = set()
                for rep_list in qent.reps_by_degree.values():
                    for rep in rep_list:
                        nodes_q.update(rep)
                if diag_ek in edge_map:
                    for rep_list in edge_map[diag_ek].reps_by_degree.values():
                        for rep in rep_list:
                            nodes_q.update(rep)
                for ft in (ft1, ft2):
                    tent = face_map[ft]
                    for rep_list in tent.reps_by_degree.values():
                        for rep in rep_list:
                            nodes_q.update(rep)
                            _register_subentity(tent.corners, rep)
                nodes_q = _expand_with_coincident(nodes_q)
                nc_face_infos.append((CellType.QUAD, p_q, qent.corners, q_master, nodes_q))

            for fk, fent in sorted(face_map.items()):
                if fk in face_root or fk in split_tri_fkeys or fk in split_quad_set:
                    continue
                desc_fs = face_descendants.get(fk, [])
                is_nc_or_hp_f = (
                    bool(desc_fs)
                    or len(fent.reps_by_degree) > 1
                    or any(len(v) > 1 for v in fent.reps_by_degree.values())
                )
                if not is_nc_or_hp_f:
                    continue
                p_c = min(fent.reps_by_degree.keys())
                master_rep = fent.reps_by_degree[p_c][0]
                nodes_f: set[int] = set()
                for rep_list in fent.reps_by_degree.values():
                    for rep in rep_list:
                        nodes_f.update(rep)
                        if not desc_fs:
                            _register_subentity(fent.corners, rep)
                for ce in face_cross_edges.get(fk, ()):
                    if ce in edge_map:
                        for rep_list in edge_map[ce].reps_by_degree.values():
                            for rep in rep_list:
                                nodes_f.update(rep)
                for be in fent.bounding_edges:
                    r_be = edge_root.get(be, be)
                    if r_be in edge_map:
                        for rep_list in edge_map[r_be].reps_by_degree.values():
                            for rep in rep_list:
                                nodes_f.update(rep)
                    for d_be in edge_descendants.get(r_be, ()):
                        for rep_list in edge_map[d_be].reps_by_degree.values():
                            for rep in rep_list:
                                nodes_f.update(rep)
                for df in desc_fs:
                    dfent = face_map[df]
                    for rep_list in dfent.reps_by_degree.values():
                        for rep in rep_list:
                            nodes_f.update(rep)
                            _register_subentity(dfent.corners, rep)
                nodes_f = _expand_with_coincident(nodes_f)
                nc_face_infos.append((fent.cell_type, p_c, fent.corners, master_rep, nodes_f))

        # Match each non-coincident slave rule (s_node, m_nodes) to its coarse master entity
        slave_coarse_entity: dict[int, tuple[CellType, int, tuple[int, ...], tuple[int, ...]]] = {}
        for s_node, m_nodes, _, _ in node_hang_rules:
            if s_node in coincident_master_of:
                continue
            m_set = set(m_nodes)
            matched: tuple[CellType, int, tuple[int, ...], tuple[int, ...]] | None = None
            for ent_ct, p_c, c_tup, m_rep, all_n in nc_edge_infos:
                if s_node in all_n and m_set.issubset(m_rep):
                    matched = (ent_ct, p_c, c_tup, m_rep)
                    break
            if matched is None:
                for ent_ct, p_c, c_tup, m_rep, all_n in nc_face_infos:
                    if s_node in all_n and m_set.issubset(m_rep):
                        matched = (ent_ct, p_c, c_tup, m_rep)
                        break
            if matched is not None:
                slave_coarse_entity[s_node] = matched

        def _eval_coarse_p1_weights(
            ent_ct: CellType,
            p_c: int,
            m_rep: tuple[int, ...],
            pts: np.ndarray,
        ) -> np.ndarray:
            m_coords = verts_np[list(m_rep)]
            if ent_ct == CellType.INTERVAL:
                xi = _invert_edge_xi(m_coords, p_c, pts)
            else:
                xi = _invert_face_xi(ent_ct, m_coords, p_c, pts)
            phi1, _ = get_reference_element(ent_ct, 1).tabulate(xi)
            return phi1

        def _p1_corner_weights_fallback(pt: np.ndarray, corner_ids: tuple[int, ...]) -> np.ndarray:
            k = len(corner_ids)
            if k == 0:
                return np.zeros((0,), dtype=np.float64)
            if k == 1:
                return np.ones((1,), dtype=np.float64)
            c_pts = verts_np[list(corner_ids)]
            if k == 2:
                d_vec = c_pts[1] - c_pts[0]
                denom = float(np.dot(d_vec, d_vec))
                t = 0.5 if denom <= 1e-30 else float(np.clip(np.dot(pt - c_pts[0], d_vec) / denom, 0.0, 1.0))
                return np.array([1.0 - t, t], dtype=np.float64)
            if k == 4:
                xi_2d = _invert_face_xi(CellType.QUAD, c_pts, 1, pt[None, :])
                phi_q1, _ = get_reference_element(CellType.QUAD, 1).tabulate(xi_2d)
                return phi_q1[0]
            A = np.vstack([c_pts.T, np.ones((1, k), dtype=np.float64)])
            b = np.append(pt, 1.0)
            w, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
            return w

        # Accumulate extra (enr_record_id, weight) terms per slave_node's standard DOF
        std_extra_by_slave: dict[int, dict[int, float]] = {
            s_node: {} for s_node, _, _, _ in node_hang_rules
        }
        # Deduplicated enriched scalar record equations: dep_rec_id -> dict[ind_rec_id, weight]
        enr_eq_by_dep: dict[int, dict[int, float]] = {}

        for e_i, enr in enumerate(self._enrichments):
            if enr.is_cell_local:
                continue
            rec_map: dict[tuple[int, int], EnrichmentRecord] = {
                (r.node_id, r.mode_index): r
                for r in self._enrichment_records
                if r.enrichment_index == e_i and r.node_id >= 0
            }
            if not rec_map:
                continue

            if isinstance(enr, RidgeEnrichment) and enr.mode == "moes":
                ls_idx = self._ls_id_to_idx[id(enr.level_set)]
                nodal_phi = self._classifications[ls_idx].nodal_phi

                # 1. Standard slave DOF Moës ridge shift u_std[s] += sum_c phi_enr_coarse(x_s) * a_c
                for s_node, m_nodes, m_wts, _ in node_hang_rules:
                    if s_node in coincident_master_of:
                        # Coincident node on p >= 2 mesh: shifted Moës basis vanishes at both nodes
                        continue
                    ce_info = slave_coarse_entity.get(s_node)
                    if ce_info is not None:
                        ent_ct, p_c, c_masters, m_rep = ce_info
                    else:
                        c_masters = tuple(n for n in m_nodes if is_corner[n])
                        ent_ct = None  # type: ignore[assignment]
                        p_c = 1
                        m_rep = c_masters
                    if len(c_masters) < 2:
                        continue
                    c_phis = nodal_phi[list(c_masters)]
                    if not (np.min(c_phis) < 0.0 and np.max(c_phis) > 0.0):
                        continue

                    abs_c_phis = np.abs(c_phis)
                    if ent_ct is not None:
                        pts_eval = verts_np[[s_node, *m_nodes]]
                        phi1_all = _eval_coarse_p1_weights(ent_ct, p_c, m_rep, pts_eval)
                        w1_s = phi1_all[0]
                    else:
                        phi1_all = None
                        w1_s = (
                            np.asarray(m_wts, dtype=np.float64)
                            if len(c_masters) == len(m_nodes)
                            else _p1_corner_weights_fallback(verts_np[s_node], c_masters)
                        )
                    chi_s = float(np.dot(w1_s, abs_c_phis)) - abs(float(np.dot(w1_s, c_phis)))
                    phi_enr_at_s = w1_s * chi_s

                    c_master_set = set(c_masters)
                    if any(m_nid not in c_master_set for m_nid in m_nodes):
                        for i_pos, m_nid in enumerate(m_nodes):
                            if m_nid in c_master_set:
                                continue
                            w1_m = (
                                phi1_all[1 + i_pos]
                                if phi1_all is not None
                                else _p1_corner_weights_fallback(verts_np[m_nid], c_masters)
                            )
                            chi_m = float(np.dot(w1_m, abs_c_phis)) - abs(
                                float(np.dot(w1_m, c_phis))
                            )
                            phi_enr_at_s = phi_enr_at_s - float(m_wts[i_pos]) * w1_m * chi_m

                    for c_pos, c_nid in enumerate(c_masters):
                        rec_c = rec_map.get((c_nid, 0))
                        if rec_c is not None:
                            coeff = float(phi_enr_at_s[c_pos])
                            if abs(coeff) > 1e-15:
                                dmap = std_extra_by_slave[s_node]
                                dmap[rec_c.record_id] = dmap.get(rec_c.record_id, 0.0) + coeff

                # 2. Enriched DOF continuity across all cut non-conforming edges AND 3D cut faces
                #    via Union-Find so overlapping cut edges/faces produce cycle-free unique pivots.
                uf_parent: dict[int, int] = {}

                def _uf_find(x: int) -> int:
                    root = x
                    while uf_parent.get(root, root) != root:
                        root = uf_parent[root]
                    cur = x
                    while cur != root:
                        nxt = uf_parent[cur]
                        uf_parent[cur] = root
                        cur = nxt
                    return root

                def _uf_union_group(rids: Sequence[int]) -> None:
                    if len(rids) < 2:
                        return
                    r0 = _uf_find(rids[0])
                    for rx in rids[1:]:
                        ry = _uf_find(rx)
                        if r0 != ry:
                            if r0 < ry:
                                uf_parent[ry] = r0
                            else:
                                uf_parent[r0] = ry
                                r0 = ry

                for _, _, c_tup, _, all_n in nc_edge_infos:
                    c_phis = nodal_phi[list(c_tup)]
                    if np.min(c_phis) < 0.0 and np.max(c_phis) > 0.0:
                        act_rids = sorted(
                            rec_map[(nid, 0)].record_id
                            for nid in all_n
                            if (nid, 0) in rec_map
                        )
                        _uf_union_group(act_rids)

                for _, _, c_tup, _, all_n in nc_face_infos:
                    c_phis = nodal_phi[list(c_tup)]
                    if np.min(c_phis) < 0.0 and np.max(c_phis) > 0.0:
                        act_rids = sorted(
                            rec_map[(nid, 0)].record_id
                            for nid in all_n
                            if (nid, 0) in rec_map
                        )
                        _uf_union_group(act_rids)

                for s_nid, m0_nid in coincident_master_of.items():
                    rs = rec_map.get((s_nid, 0))
                    rm = rec_map.get((m0_nid, 0))
                    if rs is not None and rm is not None:
                        _uf_union_group((rs.record_id, rm.record_id))

                comp_groups: dict[int, list[int]] = {}
                for rid in list(uf_parent.keys()):
                    root = _uf_find(rid)
                    comp_groups.setdefault(root, []).append(rid)
                for root, members in comp_groups.items():
                    comp_all = sorted(set(members) | {root})
                    canon_root = comp_all[0]
                    for rid in comp_all[1:]:
                        enr_eq_by_dep[rid] = {canon_root: 1.0}
                continue

            # Shifted nodal PU enrichments: Heaviside, Ridge(abs), CrackTipBranch, Custom(cell_local=False)
            if isinstance(enr, HeavisideEnrichment):
                ls_idx = self._ls_id_to_idx[id(enr.level_set)]
                n_phi = self._classifications[ls_idx].nodal_phi
                psi_nodes = np.where(n_phi < 0.0, -0.5, 0.5)[:, None]
            elif isinstance(enr, RidgeEnrichment):
                ls_idx = self._ls_id_to_idx[id(enr.level_set)]
                n_phi = self._classifications[ls_idx].nodal_phi
                psi_nodes = np.abs(n_phi)[:, None]
            elif isinstance(enr, CrackTipBranchEnrichment):
                with jax.ensure_compile_time_eval():
                    f_all, _ = _eval_crack_branch_modes_and_grads(
                        enr.level_set, self._vertices_jax
                    )
                psi_nodes = np.asarray(f_all, dtype=np.float64)
            elif isinstance(enr, CustomEnrichment):
                with jax.ensure_compile_time_eval():
                    psi_nodes = np.asarray(
                        enr._eval_fn(self._vertices_jax), dtype=np.float64
                    )[:, None]
            else:
                continue

            for s_node, m_nodes, m_wts, _ in node_hang_rules:
                if s_node in coincident_master_of:
                    m0 = coincident_master_of[s_node]
                    for m_idx in range(enr.n_modes):
                        rec_s = rec_map.get((s_node, m_idx))
                        if rec_s is None or rec_s.record_id in enr_eq_by_dep:
                            continue
                        rec_m0 = rec_map.get((m0, m_idx))
                        if rec_m0 is not None:
                            if rec_s.record_id != rec_m0.record_id:
                                enr_eq_by_dep[rec_s.record_id] = {rec_m0.record_id: 1.0}
                        else:
                            # Master lacks enrichment; zero fine enrichment if active on NC interface
                            sub_list = node_nc_subentities.get(s_node, [])
                            active_on_nc = False
                            if isinstance(enr, HeavisideEnrichment):
                                ls_idx = self._ls_id_to_idx[id(enr.level_set)]
                                n_phi = self._classifications[ls_idx].nodal_phi
                                for _, rep_t in sub_list:
                                    sp_vals = n_phi[list(rep_t)]
                                    if np.min(sp_vals) < 0.0 and np.max(sp_vals) > 0.0:
                                        active_on_nc = True
                                        break
                            elif (
                                isinstance(enr, RidgeEnrichment)
                                and enr.mode == "abs"
                                and enr._cut_corner_mask is not None
                            ):
                                for c_t, _ in sub_list:
                                    if np.any(enr._cut_corner_mask[list(c_t)]):
                                        active_on_nc = True
                                        break
                            else:
                                active_on_nc = True
                            if active_on_nc:
                                enr_eq_by_dep[rec_s.record_id] = {}
                    continue

                ramp_s = 1.0
                if (
                    isinstance(enr, RidgeEnrichment)
                    and enr.mode == "abs"
                    and enr._cut_corner_mask is not None
                ):
                    ce_info = slave_coarse_entity.get(s_node)
                    if ce_info is not None:
                        ent_ct, p_c, c_masters, m_rep = ce_info
                        w1_s = _eval_coarse_p1_weights(
                            ent_ct, p_c, m_rep, verts_np[s_node : s_node + 1]
                        )[0]
                    else:
                        c_masters = tuple(n for n in m_nodes if is_corner[n])
                        w1_s = (
                            np.asarray(m_wts, dtype=np.float64)
                            if len(c_masters) == len(m_nodes)
                            else _p1_corner_weights_fallback(verts_np[s_node], c_masters)
                        )
                    if len(c_masters) > 0:
                        m_flags = enr._cut_corner_mask[list(c_masters)].astype(np.float64)
                        ramp_s = float(np.dot(w1_s, m_flags))
                    else:
                        ramp_s = 0.0

                for m_idx in range(enr.n_modes):
                    psi_s = float(psi_nodes[s_node, m_idx])
                    rhs_enr: dict[int, float] = {}
                    for m_nid, w_val in zip(m_nodes, m_wts):
                        rec_m = rec_map.get((m_nid, m_idx))
                        if rec_m is None:
                            continue
                        psi_m = float(psi_nodes[m_nid, m_idx])
                        shift_w = float(w_val) * ramp_s * (psi_s - psi_m)
                        if abs(shift_w) > 1e-15:
                            dmap = std_extra_by_slave[s_node]
                            dmap[rec_m.record_id] = dmap.get(rec_m.record_id, 0.0) + shift_w
                        if abs(float(w_val)) > 1e-15:
                            rhs_enr[rec_m.record_id] = rhs_enr.get(rec_m.record_id, 0.0) + float(w_val)

                    rec_s = rec_map.get((s_node, m_idx))
                    if rec_s is not None and rec_s.record_id not in enr_eq_by_dep:
                        if isinstance(enr, HeavisideEnrichment):
                            ls_idx = self._ls_id_to_idx[id(enr.level_set)]
                            n_phi = self._classifications[ls_idx].nodal_phi
                            sub_list = node_nc_subentities.get(s_node, [])
                            if sub_list:
                                is_active_nc = any(
                                    np.min(n_phi[list(rep_t)]) < 0.0
                                    and np.max(n_phi[list(rep_t)]) > 0.0
                                    for _, rep_t in sub_list
                                )
                            else:
                                m_phis = n_phi[list(m_nodes)]
                                is_active_nc = bool(
                                    np.min(m_phis) < 0.0 and np.max(m_phis) > 0.0
                                )
                            if is_active_nc:
                                enr_eq_by_dep[rec_s.record_id] = rhs_enr
                        elif isinstance(enr, RidgeEnrichment) and enr.mode == "abs":
                            active_abs = ramp_s > 1e-14
                            if not active_abs and enr._cut_corner_mask is not None:
                                sub_list = node_nc_subentities.get(s_node, [])
                                active_abs = any(
                                    bool(np.any(enr._cut_corner_mask[list(c_t)]))
                                    for c_t, _ in sub_list
                                )
                            if active_abs:
                                enr_eq_by_dep[rec_s.record_id] = rhs_enr
                        else:
                            enr_eq_by_dep[rec_s.record_id] = rhs_enr

        enr_rec_eqs = list(enr_eq_by_dep.items())

        # Assemble updated MultiPointConstraint tuple across all components 0..U-1
        out_mpcs: list[MultiPointConstraint] = []
        for s_node, m_nodes, m_wts, m_off in node_hang_rules:
            extra_recs = std_extra_by_slave[s_node]
            sorted_extra = [
                (rid, coeff)
                for rid, coeff in sorted(extra_recs.items())
                if abs(coeff) > 1e-15
            ]
            for comp in range(u_comp):
                dep_dof = s_node * u_comp + comp
                ind_dofs = [m_nid * u_comp + comp for m_nid in m_nodes]
                wts_list = [float(w) for w in m_wts]
                for rid, coeff in sorted_extra:
                    rec_obj = self._enrichment_records[rid]
                    ind_dofs.append(rec_obj.dof_offset + comp)
                    wts_list.append(coeff)
                out_mpcs.append(
                    MultiPointConstraint(
                        dependent_dof=dep_dof,
                        independent_dofs=tuple(ind_dofs),
                        weights=tuple(wts_list),
                        offset=float(m_off),
                    )
                )

        # Also preserve any base_mpcs that weren't uniform across components (if any)
        handled_std_deps = {
            s_node * u_comp + comp
            for s_node, _, _, _ in node_hang_rules
            for comp in range(u_comp)
        }
        for mpc in base_mpcs:
            if mpc.dependent_dof not in handled_std_deps:
                out_mpcs.append(mpc)

        # Emit enriched record MPCs across all components 0..U-1
        for dep_rid, rhs_recs in enr_rec_eqs:
            dep_rec = self._enrichment_records[dep_rid]
            clean_rhs = [
                (rid, w) for rid, w in sorted(rhs_recs.items()) if abs(w) > 1e-15
            ]
            for comp in range(u_comp):
                out_mpcs.append(
                    MultiPointConstraint(
                        dependent_dof=dep_rec.dof_offset + comp,
                        independent_dofs=tuple(
                            self._enrichment_records[rid].dof_offset + comp
                            for rid, _ in clean_rhs
                        ),
                        weights=tuple(w for _, w in clean_rhs),
                        offset=0.0,
                    )
                )

        return tuple(out_mpcs)

    @property
    def sparsity_pattern(self) -> SparsityPattern:
        if self._sparsity_pattern is None:
            with jax.ensure_compile_time_eval():
                pat = build_coupled_sparsity_pattern(
                    [b.elem_dofs_np for b in self._batches], self._n_dofs
                )
            self._sparsity_pattern = pat
        return self._sparsity_pattern

    @property
    def lumped_mass_diag(self) -> jax.Array:
        if self._lumped_mass_diag is None:
            with jax.ensure_compile_time_eval():
                val = jnp.zeros((self.n_nodes,), dtype=jnp.float64)
                for b in self._batches:
                    if b.geometry.phi.ndim == 2:
                        m_e = jnp.einsum("qn,eq->en", b.geometry.phi, b.geometry.JxW)
                    else:
                        m_e = jnp.einsum("eqn,eq->en", b.geometry.phi, b.geometry.JxW)
                    val = val.at[b.cells].add(m_e)
            if not isinstance(val, jax.core.Tracer):
                self._lumped_mass_diag = val
            return val
        return self._lumped_mass_diag

    @property
    def consistent_mass_diag(self) -> jax.Array:
        if self._consistent_mass_diag is None:
            with jax.ensure_compile_time_eval():
                val = jnp.zeros((self.n_nodes,), dtype=jnp.float64)
                for b in self._batches:
                    if b.geometry.phi.ndim == 2:
                        m_e = jnp.einsum(
                            "qn,qn,eq->en", b.geometry.phi, b.geometry.phi, b.geometry.JxW
                        )
                    else:
                        m_e = jnp.einsum(
                            "eqn,eqn,eq->en", b.geometry.phi, b.geometry.phi, b.geometry.JxW
                        )
                    val = val.at[b.cells].add(m_e)
            if not isinstance(val, jax.core.Tracer):
                self._consistent_mass_diag = val
            return val
        return self._consistent_mass_diag

    @property
    def has_positive_lumped_mass(self) -> bool:
        if self._has_positive_lumped_mass is None:
            if self.n_nodes == 0:
                self._has_positive_lumped_mass = True
            else:
                with jax.ensure_compile_time_eval():
                    m = self.lumped_mass_diag
                    max_abs = float(jnp.max(jnp.abs(m)))
                    min_val = float(jnp.min(m))
                self._has_positive_lumped_mass = bool(
                    max_abs > 0.0 and min_val > 1e-12 * max_abs
                )
        return self._has_positive_lumped_mass

    def _single_batch(self, attr_name: str) -> XFEMBatch:
        if len(self._batches) != 1:
            raise ValueError(
                f"XFEMSpace has {len(self._batches)} element batches; "
                f"use space.batches instead of space.{attr_name}."
            )
        return self._batches[0]

    @property
    def geometry(self) -> ElementGeometry:
        return self._single_batch("geometry").geometry

    @property
    def elem_dofs(self) -> jax.Array:
        return self._single_batch("elem_dofs").elem_dofs

    @property
    def cells(self) -> jax.Array:
        return self._single_batch("cells").cells

    # ------------------------------------------------------------------
    # Geometry, Basis, DOF Gather/Scatter, & Solution Quadrature Hook
    # ------------------------------------------------------------------

    def evaluate_batch_geometry(
        self,
        batch: XFEMBatch,
        *,
        vertices: jax.Array | None = None,
        quad_params: Any = None,
    ) -> tuple[ElementGeometry, jax.Array, jax.Array, jax.Array]:
        del quad_params
        if vertices is None:
            return (
                batch.geometry,
                batch.quad_points,
                batch.test_phi,
                batch.test_dphi_dx,
            )

        verts_eff = jnp.asarray(vertices, dtype=jnp.float64)
        geom = compute_element_geometry_from_tabulated(
            verts_eff,
            batch.cells,
            batch.phi_ref,
            batch.dphi_dxi_ref,
            batch.quad_weights,
            batch.element.parametric_dim,
        )
        t_phi, t_dphi_dx = self._eval_combined_basis_on_geom(
            cell_type=batch.cell_type,
            degree=batch.degree,
            cells_jax=batch.cells,
            cells_np=batch.cells_np,
            verts_jax=verts_eff,
            geom=geom,
            xi_q=batch.quad_points,
            enr_col_specs=batch.enrichment_column_specs,
            cut_quad=batch.cut_quadrature,
        )
        return geom, batch.quad_points, t_phi, t_dphi_dx

    def evaluate_batch_trial_basis(
        self,
        batch: XFEMBatch,
        basis_params: Any = None,
        u_flat: jax.Array | None = None,
        *,
        vertices: jax.Array | None = None,
        quad_params: Any = None,
        geom: ElementGeometry | None = None,
        quad_points: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        del basis_params, u_flat, quad_params, quad_points
        if vertices is None and (geom is None or geom is batch.geometry):
            return batch.trial_phi, batch.trial_dphi_dx
        verts_eff = (
            self._vertices_jax
            if vertices is None
            else jnp.asarray(vertices, dtype=jnp.float64)
        )
        g_eff = (
            self.evaluate_batch_geometry(batch, vertices=verts_eff)[0]
            if geom is None
            else geom
        )
        return self._eval_combined_basis_on_geom(
            cell_type=batch.cell_type,
            degree=batch.degree,
            cells_jax=batch.cells,
            cells_np=batch.cells_np,
            verts_jax=verts_eff,
            geom=g_eff,
            xi_q=batch.quad_points,
            enr_col_specs=batch.enrichment_column_specs,
            cut_quad=batch.cut_quadrature,
        )

    def evaluate_batch_interface_basis(
        self,
        batch: XFEMBatch,
        side: Literal["neg", "pos"] | float,
        *,
        vertices: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Evaluate combined ``(phi_gamma, dphi_dx_gamma)`` on $\\Gamma \\cap K_e$ for ``side``."""
        if not batch.is_cut or batch.cut_quadrature is None:
            raise ValueError("evaluate_batch_interface_basis requires a cut XFEMBatch.")
        side_val = -1.0 if side == "neg" else (1.0 if side == "pos" else float(side))
        ifq = batch.cut_quadrature.interface
        verts_eff = (
            self._vertices_jax
            if vertices is None
            else jnp.asarray(vertices, dtype=jnp.float64)
        )

        # Recompute parent physical gradients at xi_q if dynamic vertices provided
        if vertices is None:
            phi_std = ifq.phi_ref
            dphi_dx_std = ifq.dphi_dx
            x_if = ifq.x_q
            p_dim = batch.element.parametric_dim
            xi_np = np.asarray(ifq.xi_q, dtype=np.float64)
            _, dphi_dxi_np = batch.element.tabulate(xi_np.reshape(-1, p_dim))
            dphi_dxi_if = jnp.asarray(
                dphi_dxi_np.reshape(batch.n_elements, xi_np.shape[1], batch.n_std_shape_functions, p_dim),
                dtype=jnp.float64,
            )
            geom_if = compute_element_geometry_from_tabulated(
                verts_eff,
                batch.cells,
                phi_std,
                dphi_dxi_if,
                jnp.ones_like(ifq.dsW),
                p_dim,
            )
            inv_J_if = geom_if.inv_J
        else:
            p_dim = batch.element.parametric_dim
            xi_np = np.asarray(ifq.xi_q, dtype=np.float64)
            _, dphi_dxi_np = batch.element.tabulate(xi_np.reshape(-1, p_dim))
            dphi_dxi_if = jnp.asarray(
                dphi_dxi_np.reshape(batch.n_elements, xi_np.shape[1], batch.n_std_shape_functions, p_dim),
                dtype=jnp.float64,
            )
            geom_if = compute_element_geometry_from_tabulated(
                verts_eff,
                batch.cells,
                ifq.phi_ref,
                dphi_dxi_if,
                jnp.ones_like(ifq.dsW),
                p_dim,
            )
            phi_std = geom_if.phi
            dphi_dx_std = geom_if.dphi_dx
            x_if = geom_if.x_q
            inv_J_if = geom_if.inv_J

        if not batch.enrichment_column_specs:
            return phi_std, dphi_dx_std

        assert inv_J_if is not None
        cc = verts_eff[batch.cells]
        phi_parts = [phi_std]
        dphi_parts = [dphi_dx_std]
        for e_i, slots_ei, modes_ei in batch.enrichment_column_specs:
            enr = self._enrichments[e_i]
            p_ei, dp_ei = enr.evaluate_on_element_batch(
                batch.cell_type,
                batch.degree,
                cc,
                ifq.xi_q,
                x_if,
                inv_J_if,
                phi_std,
                dphi_dx_std,
                slots_ei,
                modes_ei,
                side=side_val,
                cell_vertex_ids=batch.cells_np,
            )
            phi_parts.append(p_ei)
            dphi_parts.append(dp_ei)

        return jnp.concatenate(phi_parts, axis=2), jnp.concatenate(dphi_parts, axis=2)

    def extract_batch_dofs(self, batch: XFEMBatch, u_flat: jax.Array) -> jax.Array:
        return u_flat[batch.elem_dofs].reshape(
            batch.n_elements,
            batch.n_assembled_local_shape_functions,
            self._n_components,
        )

    def extract_batch_nodal_dofs(self, batch: XFEMBatch, u_flat: jax.Array) -> jax.Array:
        return self.extract_batch_dofs(batch, u_flat)

    def scatter_batch_vector(self, batch: XFEMBatch, r_e: jax.Array) -> jax.Array:
        r_flat = r_e.reshape(batch.n_elements, -1)
        return (
            jnp.zeros((self._n_dofs,), dtype=r_flat.dtype)
            .at[batch.elem_dofs]
            .add(r_flat)
        )

    def primary_nodal_values(self, u_flat: jax.Array) -> jax.Array:
        """Return standard nodal values ``(V, U)`` (equals $u_h(\\mathbf{x}_I)$ at all nodes!)."""
        return u_flat[: self._n_std_dofs].reshape(self.n_nodes, self._n_components)

    def dof_index(
        self,
        nodes: int | Sequence[int] | np.ndarray,
        component: int | None = None,
        *,
        enrichment: int | Literal["all"] = 0,
    ) -> np.ndarray:
        node_arr = np.atleast_1d(np.asarray(nodes, dtype=np.int32)).ravel()
        if enrichment == 0:
            return self._base_space.dof_index(node_arr, component=component, enrichment=0)

        u = self._n_components
        comps = (
            np.arange(u, dtype=np.int32)
            if component is None
            else np.array([int(component)], dtype=np.int32)
        )
        out: list[int] = []
        for nid in node_arr:
            nid_int = int(nid)
            if enrichment == "all":
                for c in comps:
                    out.append(nid_int * u + int(c))
                for rec in self._node_to_enrichment_records.get(nid_int, ()):
                    for c in comps:
                        out.append(rec.dof_offset + int(c))
            else:
                slot = int(enrichment)
                recs = self._node_to_enrichment_records.get(nid_int, ())
                if 1 <= slot <= len(recs):
                    rec = recs[slot - 1]
                    for c in comps:
                        out.append(rec.dof_offset + int(c))
        return np.asarray(out, dtype=np.int32)

    def enrichment_dof_index(
        self,
        nodes: int | Sequence[int] | np.ndarray,
        component: int | None = None,
    ) -> np.ndarray:
        node_arr = np.atleast_1d(np.asarray(nodes, dtype=np.int32)).ravel()
        u = self._n_components
        comps = (
            np.arange(u, dtype=np.int32)
            if component is None
            else np.array([int(component)], dtype=np.int32)
        )
        out: list[int] = []
        for nid in node_arr:
            for rec in self._node_to_enrichment_records.get(int(nid), ()):
                for c in comps:
                    out.append(rec.dof_offset + int(c))
        return np.asarray(out, dtype=np.int32)

    def zeros(self) -> jax.Array:
        return jnp.zeros((self._n_dofs,), dtype=jnp.float64)

    def interpolate(
        self,
        fn: Callable[[np.ndarray], np.ndarray | jax.Array],
    ) -> jax.Array:
        std_vals = self._base_space.interpolate(fn)
        if self._n_enr_dofs == 0:
            return std_vals
        return jnp.concatenate(
            [std_vals, jnp.zeros((self._n_enr_dofs,), dtype=jnp.float64)], axis=0
        )

    def quadrature_primary_fields_batches(
        self,
        u_flat: jax.Array,
        *,
        vertices: jax.Array | None = None,
        basis_params: Any = None,
        quad_params: Any = None,
    ) -> tuple[tuple[jax.Array, jax.Array, ElementGeometry], ...]:
        """Evaluate ``(u_q_b, grad_u_q_b, geom_b)`` across all ``batches`` for ``Solution``."""
        del basis_params, quad_params
        out: list[tuple[jax.Array, jax.Array, ElementGeometry]] = []
        for batch in self._batches:
            geom, _, _, _ = self.evaluate_batch_geometry(batch, vertices=vertices)
            phi_tr, dphi_dx_tr = self.evaluate_batch_trial_basis(
                batch, u_flat=u_flat, vertices=vertices, geom=geom
            )
            u_e = self.extract_batch_dofs(batch, u_flat)
            if phi_tr.ndim == 2:
                u_q = jnp.einsum("qn,enu->equ", phi_tr, u_e)
            else:
                u_q = jnp.einsum("eqn,enu->equ", phi_tr, u_e)
            grad_u_q = jnp.einsum("eqnd,enu->equd", dphi_dx_tr, u_e)
            out.append((u_q, grad_u_q, geom))
        return tuple(out)
