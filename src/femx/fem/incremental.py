"""Single-process changing-DoF incremental recomputation and reuse engine.

Reuses per-element geometry, element stiffness matrices, volumetric body loads,
global CSR matrix entries (via ``jetsci.jax_linear.IncrementalCSRPlan``), and
nodal/diagonal preconditioner inverse blocks across localized XFEM enrichments
and $h$-, $p$-, and $hp$-adaptive mesh transitions.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree
from jetsci.jax_linear import (
    AMGSymbolicHierarchy,
    BlockJacobiPreconditioner,
    CSRMatrix,
    IncrementalCSRPlan,
    JacobiPreconditioner,
    LinearSolveInfo,
    LinearSolverConfig,
    assemble_incremental_csr,
    build_incremental_csr_plan,
    build_jax_preconditioner,
    linear_solve as _jetsci_linear_solve,
    resolve_solver_choices,
    solve_cg as _jetsci_solve_cg,
    solve_direct as _jetsci_solve_direct,
    solve_gmres as _jetsci_solve_gmres,
)
from jetsci.options import (
    LinearSolverOptions as _JetOptLinearOptions,
    LinearSolverType as _JetOptLinearType,
    PreconditionerType as _JetOptPrecType,
)

from ..mesh.mesh import FacetBlock, Mesh, _infer_facet_type_and_degree
from ..physics.base import PhysicsModel
from ..physics.regions import RegionPhysics
from ..reference.elements import CellType, get_reference_element
from ..reference.quadrature import QuadratureRule, make_quadrature
from .hanging import _invert_edge_xi, _invert_face_xi
from .assembly import (
    ElementContribution,
    _assemble_block_stiffness,
    _contract_test_value_flux,
    _eval_body_force,
    _pg_block_element_stiffness,
    _resolve_batch_body_force,
    assemble_external_load,
    assemble_interior_body_load,
    assemble_internal_residual,
    make_matrix_free_operator,
)
from .bcs import (
    CompiledDirichletBC,
    ConstraintReductionPlan,
    ConstraintSystem,
    DirichletBC,
    MultiPointConstraint,
    NeumannBC,
    PeriodicBC,
    compile_dirichlet_bcs,
)
from .geometry import ElementGeometry, compute_element_geometry_from_tabulated
from .space import ElementBatch, FunctionSpace
from .sparse import SparsityPattern, apply_dirichlet_csr, build_coupled_sparsity_pattern

if TYPE_CHECKING:
    from ..amr.hierarchy import AdaptationResult, AdaptiveMesh, CoarsenMode
    from ..problem import Problem, Solution, SolverConfig
    from ..xfem.enrichment import XFEMEnrichment
    from ..xfem.levelset import LevelSetGeometry
    from ..xfem.space import XFEMSpace


@dataclass(frozen=True)
class ReuseStats:
    """Telemetry for incremental geometry, assembly, CSR, and preconditioner reuse."""

    total_elements: int
    recomputed_elements: int
    reused_elements: int
    geometry_evaluations: int
    stiffness_evaluations: int
    residual_evaluations: int
    reused_preconditioner_blocks: int = 0
    recomputed_preconditioner_blocks: int = 0

    @property
    def cache_hit_ratio(self) -> float:
        """Fraction of active elements reused without recomputation."""
        return float(self.reused_elements) / float(max(int(self.total_elements), 1))


def _mesh_facet_cell_centroids(
    mesh: Mesh, verts_np: np.ndarray
) -> dict[tuple[Any, tuple[int, ...]], np.ndarray]:
    """Map ``(facet_cell_type, sorted_corners)`` to owning cell vertex centroid."""
    out: dict[tuple[Any, tuple[int, ...]], np.ndarray] = {}
    for blk in mesh.cell_blocks:
        if blk.n_cells == 0:
            continue
        fct = blk.cell_type.facet_cell_type
        n_fc = 1 if fct is None else fct.n_vertices
        n_cv = blk.cell_type.n_vertices
        ref = get_reference_element(blk.cell_type, blk.degree)
        floc = ref.facet_local_nodes
        for e in range(blk.n_cells):
            row = blk.cells[e]
            cent = np.mean(verts_np[row[:n_cv]], axis=0)
            for ln in floc:
                corners = tuple(sorted(int(row[k]) for k in ln[:n_fc]))
                out[(fct, corners)] = cent
    return out


def _remap_boundary_facet_blocks_geometrically(
    old_mesh: Mesh,
    old_fblocks: Sequence[FacetBlock],
    new_mesh: Mesh,
) -> tuple[FacetBlock, ...]:
    """Select boundary facets on ``new_mesh`` whose interior lies on ``old_fblocks``."""
    new_bnd_fbs = new_mesh.boundary_facet_blocks()
    if not new_bnd_fbs or not old_fblocks:
        return ()

    old_verts = np.asarray(old_mesh.vertices, dtype=np.float64)
    new_verts = np.asarray(new_mesh.vertices, dtype=np.float64)
    td = old_mesh.topological_dim
    span = np.maximum(np.max(old_verts, axis=0) - np.min(old_verts, axis=0), 1e-12)
    h_span = float(np.max(span))

    old_cent_map = _mesh_facet_cell_centroids(old_mesh, old_verts)
    new_cent_map = _mesh_facet_cell_centroids(new_mesh, new_verts)

    if td == 1:
        old_pts_1d: list[tuple[np.ndarray, int]] = []
        for fb_o in old_fblocks:
            for r_o in range(fb_o.n_facets):
                v_o = int(fb_o.facets[r_o, 0])
                c_o = old_cent_map.get((None, (v_o,)))
                sgn_o = (
                    0
                    if c_o is None
                    else (1 if old_verts[v_o, 0] >= c_o[0] else -1)
                )
                old_pts_1d.append((old_verts[v_o], sgn_o))
        if not old_pts_1d:
            return ()
        out_1d: list[FacetBlock] = []
        for fb_n in new_bnd_fbs:
            keep_n = np.zeros((fb_n.n_facets,), dtype=bool)
            for r_n in range(fb_n.n_facets):
                v_n = int(fb_n.facets[r_n, 0])
                x_n = new_verts[v_n]
                c_n = new_cent_map.get((None, (v_n,)))
                sgn_n = (
                    0
                    if c_n is None
                    else (1 if x_n[0] >= c_n[0] else -1)
                )
                for pt_o, sgn_o in old_pts_1d:
                    if float(np.linalg.norm(x_n - pt_o)) <= 1e-8 * h_span and (
                        sgn_o == 0 or sgn_n == 0 or sgn_o == sgn_n
                    ):
                        keep_n[r_n] = True
                        break
            if np.any(keep_n):
                out_1d.append(
                    FacetBlock(
                        cell_type=fb_n.cell_type,
                        degree=fb_n.degree,
                        facets=fb_n.facets[keep_n],
                    )
                )
        return tuple(out_1d)

    if td == 2:
        old_segs: list[
            tuple[int, np.ndarray, np.ndarray, np.ndarray, float, float]
        ] = []
        ref_cache_1d: dict[int, Any] = {}
        xi_mid_1d = np.array([[0.0]], dtype=np.float64)
        for fb_o in old_fblocks:
            if fb_o.n_facets == 0:
                continue
            deg_o = int(fb_o.degree)
            if get_reference_element(CellType.INTERVAL, deg_o).n_nodes != int(
                fb_o.facets.shape[1]
            ):
                _, deg_o = _infer_facet_type_and_degree(
                    2,
                    int(fb_o.facets.shape[1]),
                    default_degree=deg_o,
                    allowed_facet_types={CellType.INTERVAL},
                )
            fref_o = ref_cache_1d.setdefault(
                deg_o, get_reference_element(CellType.INTERVAL, deg_o)
            )
            phi_m, dphi_m = fref_o.tabulate(xi_mid_1d)
            for r_o in range(fb_o.n_facets):
                f_row = fb_o.facets[r_o]
                coords_o = old_verts[f_row]
                x_m = (phi_m @ coords_o)[0]
                t_m = dphi_m[0, :, 0] @ coords_o
                n_raw = (
                    np.array([t_m[1], -t_m[0]], dtype=np.float64)
                    if old_verts.shape[1] == 2
                    else t_m
                )
                n_len = float(np.linalg.norm(n_raw))
                n_unit = n_raw / n_len if n_len > 0.0 else n_raw
                ckey = (CellType.INTERVAL, tuple(sorted((int(f_row[0]), int(f_row[1])))))
                c_o = old_cent_map.get(ckey)
                sgn_flip = 1.0
                if c_o is not None and old_verts.shape[1] == 2:
                    if float(np.dot(n_unit, x_m - c_o)) < 0.0:
                        sgn_flip = -1.0
                        n_unit = -n_unit
                h_o = max(float(np.linalg.norm(coords_o[1] - coords_o[0])), 1e-12)
                bmin_o = np.min(coords_o, axis=0) - 1e-6 * h_o
                bmax_o = np.max(coords_o, axis=0) + 1e-6 * h_o
                old_segs.append((deg_o, coords_o, n_unit, np.stack([bmin_o, bmax_o]), h_o, sgn_flip))
        if not old_segs:
            return ()

        s_xi_1d = np.array(
            [[-0.7745966692414834], [0.0], [0.7745966692414834]], dtype=np.float64
        )
        out_2d: list[FacetBlock] = []
        for fb_n in new_bnd_fbs:
            if fb_n.n_facets == 0:
                continue
            deg_n = int(fb_n.degree)
            fref_n = ref_cache_1d.setdefault(
                deg_n, get_reference_element(CellType.INTERVAL, deg_n)
            )
            phi_s, dphi_s = fref_n.tabulate(s_xi_1d)
            keep_n = np.zeros((fb_n.n_facets,), dtype=bool)
            for r_n in range(fb_n.n_facets):
                f_row_n = fb_n.facets[r_n]
                coords_n = new_verts[f_row_n]
                x_s = phi_s @ coords_n  # (3, D)
                t_s = np.einsum("qn,nd->qd", dphi_s[:, :, 0], coords_n)
                if new_verts.shape[1] == 2:
                    n_s_raw = np.stack([t_s[:, 1], -t_s[:, 0]], axis=-1)
                else:
                    n_s_raw = t_s
                n_s_len = np.maximum(np.linalg.norm(n_s_raw, axis=-1, keepdims=True), 1e-30)
                n_s = n_s_raw / n_s_len
                ckey_n = (
                    CellType.INTERVAL,
                    tuple(sorted((int(f_row_n[0]), int(f_row_n[1])))),
                )
                c_n = new_cent_map.get(ckey_n)
                if c_n is not None and new_verts.shape[1] == 2:
                    if float(np.dot(n_s[1], x_s[1] - c_n)) < 0.0:
                        n_s = -n_s

                all_q_ok = True
                for q in range(3):
                    p_q = x_s[q]
                    n_q = n_s[q]
                    q_matched = False
                    for deg_o, coords_o, n_o, bbox_o, h_o, sgn_flip in old_segs:
                        if np.any(p_q < bbox_o[0]) or np.any(p_q > bbox_o[1]):
                            continue
                        if deg_o == 1:
                            if (
                                new_verts.shape[1] == 2
                                and float(np.dot(n_q, n_o)) < 1.0 - 1e-4
                            ):
                                continue
                            u_vec = coords_o[1] - coords_o[0]
                            t_proj = float(
                                np.clip(
                                    np.dot(p_q - coords_o[0], u_vec) / (h_o * h_o),
                                    0.0,
                                    1.0,
                                )
                            )
                            if (
                                float(np.linalg.norm(p_q - (coords_o[0] + t_proj * u_vec)))
                                <= 1e-8 * h_o
                            ):
                                q_matched = True
                                break
                        else:
                            xi_est = _invert_edge_xi(coords_o, deg_o, p_q[None, :])
                            fref_o = ref_cache_1d[deg_o]
                            phi_o, dphi_o = fref_o.tabulate(xi_est)
                            proj = (phi_o @ coords_o)[0]
                            if float(np.linalg.norm(p_q - proj)) > 1e-7 * h_o:
                                continue
                            if new_verts.shape[1] == 2:
                                t_o = dphi_o[0, :, 0] @ coords_o
                                n_ro = sgn_flip * np.array([t_o[1], -t_o[0]], dtype=np.float64)
                                nl_o = float(np.linalg.norm(n_ro))
                                n_uo = n_ro / nl_o if nl_o > 0.0 else n_q
                                if float(np.dot(n_q, n_uo)) < 1.0 - 1e-3:
                                    continue
                            q_matched = True
                            break
                    if not q_matched:
                        all_q_ok = False
                        break
                keep_n[r_n] = all_q_ok
            if np.any(keep_n):
                out_2d.append(
                    FacetBlock(
                        cell_type=fb_n.cell_type,
                        degree=fb_n.degree,
                        facets=fb_n.facets[keep_n],
                    )
                )
        return tuple(out_2d)

    # td == 3: 2D surface facets (TRIANGLE / QUAD)
    old_faces: list[tuple[CellType, int, np.ndarray, np.ndarray, float, float]] = []
    ref_cache_2d: dict[tuple[CellType, int], Any] = {}
    for fb_o in old_fblocks:
        if fb_o.n_facets == 0 or fb_o.cell_type is None:
            continue
        fct_o = fb_o.cell_type
        deg_o = int(fb_o.degree)
        if get_reference_element(fct_o, deg_o).n_nodes != int(fb_o.facets.shape[1]):
            fct_o, deg_o = _infer_facet_type_and_degree(
                3,
                int(fb_o.facets.shape[1]),
                default_degree=deg_o,
                allowed_facet_types={CellType.TRIANGLE, CellType.QUAD},
            )
        fref_o = ref_cache_2d.setdefault(
            (fct_o, deg_o), get_reference_element(fct_o, deg_o)
        )
        xi_c = (
            np.array([[1.0 / 3.0, 1.0 / 3.0]], dtype=np.float64)
            if fct_o == CellType.TRIANGLE
            else np.array([[0.0, 0.0]], dtype=np.float64)
        )
        phi_c, dphi_c = fref_o.tabulate(xi_c)
        n_fc_o = fct_o.n_vertices
        for r_o in range(fb_o.n_facets):
            f_row = fb_o.facets[r_o]
            coords_o = old_verts[f_row]
            x_c = (phi_c @ coords_o)[0]
            t0 = dphi_c[0, :, 0] @ coords_o
            t1 = dphi_c[0, :, 1] @ coords_o
            w_raw = np.cross(t0, t1)
            w_len = float(np.linalg.norm(w_raw))
            n_unit = w_raw / w_len if w_len > 0.0 else w_raw
            ckey = (fct_o, tuple(sorted(int(v) for v in f_row[:n_fc_o])))
            c_o = old_cent_map.get(ckey)
            sgn_flip = 1.0
            if c_o is not None and float(np.dot(n_unit, x_c - c_o)) < 0.0:
                sgn_flip = -1.0
            c_pts = coords_o[:n_fc_o]
            df_c = c_pts[:, None, :] - c_pts[None, :, :]
            h_o = max(float(np.sqrt(np.max(np.sum(df_c * df_c, axis=-1)))), 1e-12)
            bmin_o = np.min(coords_o, axis=0) - 1e-6 * h_o
            bmax_o = np.max(coords_o, axis=0) + 1e-6 * h_o
            old_faces.append(
                (fct_o, deg_o, coords_o, np.stack([bmin_o, bmax_o]), h_o, sgn_flip)
            )
    if not old_faces:
        return ()

    s_tri = np.array(
        [[1.0 / 3.0, 1.0 / 3.0], [0.6, 0.2], [0.2, 0.6], [0.2, 0.2]], dtype=np.float64
    )
    g3 = 1.0 / np.sqrt(3.0)
    s_quad = np.array([[-g3, -g3], [g3, -g3], [g3, g3], [-g3, g3]], dtype=np.float64)

    out_3d: list[FacetBlock] = []
    for fb_n in new_bnd_fbs:
        if fb_n.n_facets == 0 or fb_n.cell_type is None:
            continue
        fct_n = fb_n.cell_type
        deg_n = int(fb_n.degree)
        fref_n = ref_cache_2d.setdefault(
            (fct_n, deg_n), get_reference_element(fct_n, deg_n)
        )
        s_pts = s_tri if fct_n == CellType.TRIANGLE else s_quad
        phi_s, dphi_s = fref_n.tabulate(s_pts)
        n_fc_n = fct_n.n_vertices
        keep_n = np.zeros((fb_n.n_facets,), dtype=bool)

        for r_n in range(fb_n.n_facets):
            f_row_n = fb_n.facets[r_n]
            coords_n = new_verts[f_row_n]
            x_s = phi_s @ coords_n  # (4, 3)
            t0_s = np.einsum("qn,nd->qd", dphi_s[:, :, 0], coords_n)
            t1_s = np.einsum("qn,nd->qd", dphi_s[:, :, 1], coords_n)
            w_s = np.cross(t0_s, t1_s)
            n_s = w_s / np.maximum(np.linalg.norm(w_s, axis=-1, keepdims=True), 1e-30)
            ckey_n = (fct_n, tuple(sorted(int(v) for v in f_row_n[:n_fc_n])))
            c_n = new_cent_map.get(ckey_n)
            if c_n is not None and float(np.dot(n_s[0], x_s[0] - c_n)) < 0.0:
                n_s = -n_s

            all_q_ok = True
            for q in range(4):
                p_q = x_s[q]
                n_q = n_s[q]
                q_matched = False
                for fct_o, deg_o, coords_o, bbox_o, h_o, sgn_flip in old_faces:
                    if np.any(p_q < bbox_o[0]) or np.any(p_q > bbox_o[1]):
                        continue
                    xi_est = _invert_face_xi(fct_o, coords_o, deg_o, p_q[None, :])
                    u_e, v_e = float(xi_est[0, 0]), float(xi_est[0, 1])
                    if fct_o == CellType.TRIANGLE:
                        if u_e < -1e-7 or v_e < -1e-7 or (1.0 - u_e - v_e) < -1e-7:
                            continue
                    else:
                        if abs(u_e) > 1.0 + 1e-7 or abs(v_e) > 1.0 + 1e-7:
                            continue
                    fref_o = ref_cache_2d[(fct_o, deg_o)]
                    phi_o, dphi_o = fref_o.tabulate(xi_est)
                    proj = (phi_o @ coords_o)[0]
                    dist_tol = (1e-8 if deg_o == 1 else 1e-7) * h_o
                    if float(np.linalg.norm(p_q - proj)) > dist_tol:
                        continue
                    t0_o = dphi_o[0, :, 0] @ coords_o
                    t1_o = dphi_o[0, :, 1] @ coords_o
                    w_o = sgn_flip * np.cross(t0_o, t1_o)
                    wl_o = float(np.linalg.norm(w_o))
                    n_uo = w_o / wl_o if wl_o > 0.0 else n_q
                    if float(np.dot(n_q, n_uo)) < 1.0 - (1e-4 if deg_o == 1 else 1e-3):
                        continue
                    q_matched = True
                    break
                if not q_matched:
                    all_q_ok = False
                    break
            keep_n[r_n] = all_q_ok
        if np.any(keep_n):
            out_3d.append(
                FacetBlock(
                    cell_type=fb_n.cell_type,
                    degree=fb_n.degree,
                    facets=fb_n.facets[keep_n],
                )
            )
    return tuple(out_3d)


def _remap_dirichlet_bcs_for_mesh(
    old_bcs: Sequence[DirichletBC],
    old_mesh: Mesh,
    new_mesh: Mesh,
) -> tuple[DirichletBC, ...]:
    """Automatically transfer boundary/predicate/nodal ``DirichletBC``s onto ``new_mesh``."""
    if not old_bcs:
        return ()
    old_verts = np.asarray(old_mesh.vertices, dtype=np.float64)
    new_verts = np.asarray(new_mesh.vertices, dtype=np.float64)
    old_bnd = old_mesh.boundary_vertices()
    dim = old_verts.shape[1]
    bbox_min = np.min(old_verts, axis=0)
    bbox_max = np.max(old_verts, axis=0)
    span = np.maximum(bbox_max - bbox_min, 1e-12)

    old_tag_nodes: dict[int | str, np.ndarray] = {}
    for fb in old_mesh.facet_blocks:
        if fb.tags is not None:
            for t in np.unique(fb.tags):
                t_int = int(t)
                if t_int >= 0 and t_int not in old_tag_nodes:
                    old_tag_nodes[t_int] = DirichletBC.from_tag(old_mesh, t_int, 0.0).nodes

    old_bnd_fblocks: tuple[FacetBlock, ...] | None = None
    tree: cKDTree | None = None
    remapped: list[DirichletBC] = []
    for bc in old_bcs:
        if bc.nodes.size == 0:
            remapped.append(bc)
            continue
        if np.array_equal(bc.nodes, old_bnd):
            remapped.append(
                DirichletBC.on_boundary(new_mesh, bc.value, component=bc.component)
            )
            continue
        matched_tag: int | str | None = None
        for t_key, t_nodes in old_tag_nodes.items():
            if np.array_equal(bc.nodes, t_nodes):
                matched_tag = t_key
                break
        if matched_tag is not None:
            remapped.append(
                DirichletBC.from_tag(
                    new_mesh, matched_tag, bc.value, component=bc.component
                )
            )
            continue

        # Check axis-aligned bounding-box hyperplane match (e.g. x[:, d] == xmin/xmax).
        pts_bc = old_verts[bc.nodes]
        plane_matched = False
        for d in range(dim):
            tol_d = 1e-10 * float(span[d])
            for bound_val in (float(bbox_min[d]), float(bbox_max[d])):
                if np.all(np.abs(pts_bc[:, d] - bound_val) <= tol_d):
                    cand_old = old_mesh.locate_vertices(
                        lambda x, dd=d, bv=bound_val, td=tol_d: np.abs(x[:, dd] - bv) <= td
                    )
                    if np.array_equal(bc.nodes, cand_old):
                        new_nodes = new_mesh.locate_vertices(
                            lambda x, dd=d, bv=bound_val, td=tol_d: np.abs(x[:, dd] - bv) <= td
                        )
                        remapped.append(
                            DirichletBC(
                                nodes=new_nodes, value=bc.value, component=bc.component
                            )
                        )
                        plane_matched = True
                        break
            if plane_matched:
                break
        if plane_matched:
            continue

        # Partial / non-bbox boundary segment + persistent nodal coordinate match:
        if old_bnd_fblocks is None:
            old_bnd_fblocks = old_mesh.boundary_facet_blocks()
        in_bc = np.zeros((old_mesh.n_vertices,), dtype=bool)
        in_bc[bc.nodes] = True
        active_old_fbs: list[FacetBlock] = []
        for fb_o in old_bnd_fblocks:
            if fb_o.n_facets == 0:
                continue
            f_mask = np.all(in_bc[fb_o.facets], axis=1)
            if np.any(f_mask):
                active_old_fbs.append(
                    FacetBlock(
                        cell_type=fb_o.cell_type,
                        degree=fb_o.degree,
                        facets=fb_o.facets[f_mask],
                    )
                )
        facet_new_parts: list[np.ndarray] = []
        if active_old_fbs:
            mapped_fbs = _remap_boundary_facet_blocks_geometrically(
                old_mesh, active_old_fbs, new_mesh
            )
            for mfb in mapped_fbs:
                if mfb.facets.size > 0:
                    facet_new_parts.append(mfb.facets.ravel())

        if tree is None:
            tree = cKDTree(new_verts)
        dists, idxs = tree.query(pts_bc)
        keep = dists <= 1e-10 * float(np.max(span))
        coord_nodes = np.asarray(idxs[keep], dtype=np.int32)
        if facet_new_parts:
            new_nodes_fallback = np.unique(
                np.concatenate([coord_nodes, *facet_new_parts]).astype(np.int32)
            )
        else:
            new_nodes_fallback = np.unique(coord_nodes)

        val_new = bc.value
        if (
            not callable(val_new)
            and isinstance(val_new, (np.ndarray, jax.Array))
            and np.ndim(val_new) >= 1
            and int(np.shape(val_new)[0]) == int(bc.nodes.size)
            and int(new_nodes_fallback.size) != int(bc.nodes.size)
            and int(bc.nodes.size) > 0
        ):
            arr_v = np.asarray(val_new, dtype=np.float64)
            if np.allclose(arr_v, arr_v[0:1], rtol=1e-13, atol=1e-14):
                val_new = arr_v[0]
            elif new_nodes_fallback.size > 0:
                old_tree = cKDTree(pts_bc)
                _, nn_i = old_tree.query(new_verts[new_nodes_fallback])
                val_new = arr_v[np.asarray(nn_i, dtype=np.int32)]

        remapped.append(
            DirichletBC(nodes=new_nodes_fallback, value=val_new, component=bc.component)
        )
    return tuple(remapped)


def _remap_neumann_bcs_for_mesh(
    old_bcs: Sequence[NeumannBC],
    old_mesh: Mesh,
    new_mesh: Mesh,
) -> tuple[NeumannBC, ...]:
    """Automatically transfer boundary/nodal ``NeumannBC``s onto ``new_mesh``."""
    if not old_bcs:
        return ()
    old_verts = np.asarray(old_mesh.vertices, dtype=np.float64)
    new_verts = np.asarray(new_mesh.vertices, dtype=np.float64)
    dim = old_verts.shape[1]
    bbox_min = np.min(old_verts, axis=0)
    bbox_max = np.max(old_verts, axis=0)
    span = np.maximum(bbox_max - bbox_min, 1e-12)
    tree: cKDTree | None = None

    old_tag_fblocks: dict[int, tuple[FacetBlock, ...]] = {}
    for fb in old_mesh.facet_blocks:
        if fb.tags is not None:
            for t in np.unique(fb.tags):
                t_int = int(t)
                if t_int >= 0 and t_int not in old_tag_fblocks:
                    old_tag_fblocks[t_int] = old_mesh.facets_with_tag_blocks(t_int)

    remapped: list[NeumannBC] = []
    for bc in old_bcs:
        if bc.kind == "nodal":
            if bc.nodes is None or bc.nodes.size == 0:
                remapped.append(bc)
                continue
            if tree is None:
                tree = cKDTree(new_verts)
            dists, idxs = tree.query(old_verts[bc.nodes])
            keep = dists <= 1e-10 * float(np.max(span))
            remapped.append(
                NeumannBC(
                    kind="nodal",
                    value=bc.value,
                    component=bc.component,
                    nodes=np.asarray(idxs[keep], dtype=np.int32),
                )
            )
            continue

        # Boundary facet NeumannBC: check tag match, bbox hyperplane, or geometric facet map.
        if bc.facet_blocks is not None:
            bc_fblocks = bc.facet_blocks
        elif bc.facets is not None and bc.facets.size > 0:
            f_arr = (
                bc.facets[:, None] if bc.facets.ndim == 1 else np.asarray(bc.facets, dtype=np.int32)
            )
            allowed_ft = {
                b.cell_type.facet_cell_type
                for b in old_mesh.cell_blocks
                if b.cell_type.facet_cell_type is not None
            }
            fct_inf, fdeg_inf = _infer_facet_type_and_degree(
                old_mesh.topological_dim,
                int(f_arr.shape[1]),
                default_degree=old_mesh.cell_blocks[0].degree,
                allowed_facet_types=allowed_ft or None,
            )
            bc_fblocks = (FacetBlock(cell_type=fct_inf, degree=fdeg_inf, facets=f_arr),)
        else:
            bc_fblocks = ()

        matched_tag: int | None = None
        for t_int, t_fbs in old_tag_fblocks.items():
            if len(t_fbs) == len(bc_fblocks) and all(
                np.array_equal(a.facets, b.facets) for a, b in zip(t_fbs, bc_fblocks)
            ):
                matched_tag = t_int
                break
        if matched_tag is not None:
            remapped.append(
                NeumannBC.from_tag(
                    new_mesh, matched_tag, bc.value, component=bc.component
                )
            )
            continue

        all_f_nodes = [fb.facets.ravel() for fb in bc_fblocks if fb.facets.size > 0]
        if not all_f_nodes:
            remapped.append(
                NeumannBC(
                    kind="boundary", value=bc.value, component=bc.component, facet_blocks=()
                )
            )
            continue
        f_pts = old_verts[np.unique(np.concatenate(all_f_nodes))]
        plane_matched = False
        for d in range(dim):
            tol_d = 1e-10 * float(span[d])
            for bound_val in (float(bbox_min[d]), float(bbox_max[d])):
                if np.all(np.abs(f_pts[:, d] - bound_val) <= tol_d):
                    pred = lambda x, dd=d, bv=bound_val, td=tol_d: np.abs(x[:, dd] - bv) <= td
                    cand_old_fbs = old_mesh.locate_boundary_facet_blocks(pred)
                    if len(cand_old_fbs) == len(bc_fblocks) and all(
                        np.array_equal(a.facets, b.facets) for a, b in zip(cand_old_fbs, bc_fblocks)
                    ):
                        remapped.append(
                            NeumannBC.on_boundary(
                                new_mesh, pred, bc.value, component=bc.component
                            )
                        )
                        plane_matched = True
                        break
            if plane_matched:
                break
        if not plane_matched:
            mapped_fbs = _remap_boundary_facet_blocks_geometrically(
                old_mesh, bc_fblocks, new_mesh
            )
            remapped.append(
                NeumannBC(
                    kind="boundary",
                    value=bc.value,
                    component=bc.component,
                    facet_blocks=mapped_fbs,
                )
            )
    return tuple(remapped)


def _build_global_cell_locator(space: Any) -> tuple[np.ndarray, np.ndarray]:
    """Map global cell index ``0 .. E - 1`` to ``(batch_idx, local_elem_idx)``."""
    n_cells = int(space.n_elements)
    b_of = np.empty((n_cells,), dtype=np.int32)
    loc_of = np.empty((n_cells,), dtype=np.int32)
    for b_idx, batch in enumerate(space.batches):
        g_idx = getattr(batch, "global_cell_indices", None)
        if g_idx is not None:
            g_arr = np.asarray(g_idx, dtype=np.int32)
            b_of[g_arr] = b_idx
            loc_of[g_arr] = np.arange(batch.n_elements, dtype=np.int32)
        else:
            s = int(batch.global_cell_offset)
            e = s + int(batch.n_elements)
            b_of[s:e] = b_idx
            loc_of[s:e] = np.arange(batch.n_elements, dtype=np.int32)
    return b_of, loc_of


def _resolve_qdeg_for_block(
    quadrature_degree: int | Mapping[Any, int] | None,
    cell_type: Any,
    degree: int,
    default_deg: int,
) -> int:
    if quadrature_degree is None:
        return int(default_deg)
    if isinstance(quadrature_degree, Mapping):
        if (cell_type, degree) in quadrature_degree:
            return int(quadrature_degree[(cell_type, degree)])
        if cell_type in quadrature_degree:
            return int(quadrature_degree[cell_type])
        return int(default_deg)
    return int(quadrature_degree)


def _build_function_space_incremental(
    old_base_space: FunctionSpace,
    new_mesh: Mesh,
    kept_old_cells: np.ndarray,
    kept_new_cells: np.ndarray,
    *,
    quadrature_degree: int | Mapping[Any, int] | None = None,
    enforce_hanging_constraints: bool = True,
    hierarchy: Any = None,
) -> tuple[FunctionSpace, np.ndarray, np.ndarray, int]:
    """Build ``FunctionSpace`` on ``new_mesh`` reusing cached ``ElementGeometry`` on unchanged cells."""
    u = int(old_base_space.n_components)
    verts_jax = jnp.asarray(new_mesh.vertices, dtype=jnp.float64)
    old_verts_np = np.asarray(old_base_space.mesh.vertices, dtype=np.float64)
    new_verts_np = np.asarray(new_mesh.vertices, dtype=np.float64)

    old_b_of, old_loc_of = _build_global_cell_locator(old_base_space)
    new_cell_b_of = np.empty((new_mesh.n_cells,), dtype=np.int32)
    new_cell_loc_of = np.empty((new_mesh.n_cells,), dtype=np.int32)
    for b_idx, blk in enumerate(new_mesh.cell_blocks):
        s, e = new_mesh.block_offsets[b_idx], new_mesh.block_offsets[b_idx + 1]
        new_cell_b_of[s:e] = b_idx
        new_cell_loc_of[s:e] = np.arange(blk.n_cells, dtype=np.int32)

    # Verify exact (cell_type, degree) and physical node coordinate match on kept cells.
    valid_old_list: list[int] = []
    valid_new_list: list[int] = []
    new_to_old_kept = np.full((new_mesh.n_cells,), -1, dtype=np.int32)
    for o_c, n_c in zip(kept_old_cells.tolist(), kept_new_cells.tolist()):
        ob = old_base_space.batches[int(old_b_of[o_c])]
        nb_blk = new_mesh.cell_blocks[int(new_cell_b_of[n_c])]
        if ob.cell_type != nb_blk.cell_type or ob.degree != nb_blk.degree:
            continue
        o_nodes = ob.cells_np[int(old_loc_of[o_c])]
        n_nodes = nb_blk.cells[int(new_cell_loc_of[n_c])]
        if float(np.max(np.abs(old_verts_np[o_nodes] - new_verts_np[n_nodes]))) <= 1e-11:
            valid_old_list.append(int(o_c))
            valid_new_list.append(int(n_c))
            new_to_old_kept[int(n_c)] = int(o_c)

    verified_old = np.asarray(valid_old_list, dtype=np.int32)
    verified_new = np.asarray(valid_new_list, dtype=np.int32)

    # Group old batches by (cell_type, degree) for fast vectorized gather.
    old_batch_by_key: dict[tuple[Any, int], ElementBatch] = {
        (b.cell_type, b.degree): b for b in old_base_space.batches
    }
    comps = np.arange(u, dtype=np.int32)
    batches: list[ElementBatch] = []
    n_geom_evals = 0

    for b_idx, blk in enumerate(new_mesh.cell_blocks):
        s_off = new_mesh.block_offsets[b_idx]
        e_off = new_mesh.block_offsets[b_idx + 1]
        elem_b = get_reference_element(blk.cell_type, blk.degree)
        n_eb = blk.n_cells
        cells_jax_b = jnp.asarray(blk.cells, dtype=jnp.int32)

        old_match = old_batch_by_key.get((blk.cell_type, blk.degree))
        if old_match is not None:
            quad_rule_b = old_match.quadrature
            q_pts_b = old_match.quad_points
            q_wts_b = old_match.quad_weights
            phi_ref_b = old_match.phi_ref
            dphi_dxi_ref_b = old_match.dphi_dxi_ref
        else:
            qdeg_eff = _resolve_qdeg_for_block(
                quadrature_degree, blk.cell_type, blk.degree, elem_b.default_quadrature_degree()
            )
            quad_rule_b = make_quadrature(blk.cell_type, qdeg_eff)
            pts_arr = jnp.asarray(quad_rule_b.points, dtype=jnp.float64)
            if pts_arr.ndim == 1 and elem_b.parametric_dim == 1:
                pts_arr = pts_arr[:, None]
            q_pts_b = pts_arr
            q_wts_b = jnp.asarray(quad_rule_b.weights, dtype=jnp.float64)
            phi_np, dphi_dxi_np = elem_b.tabulate(quad_rule_b.points)
            phi_ref_b = jnp.asarray(phi_np, dtype=jnp.float64)
            dphi_dxi_ref_b = jnp.asarray(dphi_dxi_np, dtype=jnp.float64)

        old_g_blk = new_to_old_kept[s_off:e_off]
        kept_loc = np.flatnonzero(old_g_blk >= 0).astype(np.int32)
        dirty_loc = np.flatnonzero(old_g_blk < 0).astype(np.int32)

        if kept_loc.size == n_eb and old_match is not None:
            old_rows_j = jnp.asarray(old_loc_of[old_g_blk], dtype=jnp.int32)
            og = old_match.geometry
            geom_b = ElementGeometry(
                phi=og.phi if og.phi.ndim == 2 else og.phi[old_rows_j],
                dphi_dx=og.dphi_dx[old_rows_j],
                JxW=og.JxW[old_rows_j],
                det_J=og.det_J[old_rows_j],
                x_q=og.x_q[old_rows_j],
                element_volumes=og.element_volumes[old_rows_j],
                inv_J=None if og.inv_J is None else og.inv_J[old_rows_j],
            )
        elif kept_loc.size == 0 or old_match is None:
            geom_b = compute_element_geometry_from_tabulated(
                verts_jax, cells_jax_b, phi_ref_b, dphi_dxi_ref_b, q_wts_b, elem_b.parametric_dim
            )
            n_geom_evals += int(n_eb)
        else:
            dirty_j = jnp.asarray(dirty_loc, dtype=jnp.int32)
            kept_j = jnp.asarray(kept_loc, dtype=jnp.int32)
            old_rows_j = jnp.asarray(old_loc_of[old_g_blk[kept_loc]], dtype=jnp.int32)
            og = old_match.geometry
            dg = compute_element_geometry_from_tabulated(
                verts_jax,
                cells_jax_b[dirty_j],
                phi_ref_b,
                dphi_dxi_ref_b,
                q_wts_b,
                elem_b.parametric_dim,
            )
            n_geom_evals += int(dirty_loc.size)
            q_cnt = int(q_wts_b.shape[0])
            dim = new_mesh.dim
            p_dim = elem_b.parametric_dim
            n_nd = elem_b.n_nodes
            dphi_dx = (
                jnp.zeros((n_eb, q_cnt, n_nd, dim), dtype=jnp.float64)
                .at[kept_j].set(og.dphi_dx[old_rows_j])
                .at[dirty_j].set(dg.dphi_dx)
            )
            jxw = (
                jnp.zeros((n_eb, q_cnt), dtype=jnp.float64)
                .at[kept_j].set(og.JxW[old_rows_j])
                .at[dirty_j].set(dg.JxW)
            )
            det_j = (
                jnp.zeros((n_eb, q_cnt), dtype=jnp.float64)
                .at[kept_j].set(og.det_J[old_rows_j])
                .at[dirty_j].set(dg.det_J)
            )
            xq = (
                jnp.zeros((n_eb, q_cnt, dim), dtype=jnp.float64)
                .at[kept_j].set(og.x_q[old_rows_j])
                .at[dirty_j].set(dg.x_q)
            )
            evol = (
                jnp.zeros((n_eb,), dtype=jnp.float64)
                .at[kept_j].set(og.element_volumes[old_rows_j])
                .at[dirty_j].set(dg.element_volumes)
            )
            inv_j = (
                None
                if (og.inv_J is None or dg.inv_J is None)
                else jnp.zeros((n_eb, q_cnt, dim, p_dim), dtype=jnp.float64)
                .at[kept_j].set(og.inv_J[old_rows_j])
                .at[dirty_j].set(dg.inv_J)
            )
            geom_b = ElementGeometry(
                phi=phi_ref_b,
                dphi_dx=dphi_dx,
                JxW=jxw,
                det_J=det_j,
                x_q=xq,
                element_volumes=evol,
                inv_J=inv_j,
            )

        nodal_dofs_np = (
            blk.cells[:, :, None] * u + comps[None, None, :]
        ).reshape(n_eb, elem_b.n_nodes * u).astype(np.int32)
        nodal_dofs_jax = jnp.asarray(nodal_dofs_np, dtype=jnp.int32)
        batches.append(
            ElementBatch(
                cell_type=blk.cell_type,
                degree=blk.degree,
                element=elem_b,
                quadrature=quad_rule_b,
                cells_np=blk.cells,
                cells=cells_jax_b,
                elem_dofs_np=nodal_dofs_np,
                elem_dofs=nodal_dofs_jax,
                nodal_elem_dofs_np=nodal_dofs_np,
                nodal_elem_dofs=nodal_dofs_jax,
                global_cell_offset=s_off,
                geometry=geom_b,
                phi_ref=phi_ref_b,
                dphi_dxi_ref=dphi_dxi_ref_b,
                quad_points=q_pts_b,
                quad_weights=q_wts_b,
                test_phi=geom_b.phi,
                test_dphi_dx=geom_b.dphi_dx,
                trial_basis=None,
                test_basis=None,
                learned_quadrature=None,
                cell_features=None,
                condense_interior=False,
                interior_dof_offset=0,
            )
        )

    space = object.__new__(FunctionSpace)
    space._mesh = new_mesh
    space._n_components = u
    space._hessian_tol = old_base_space.hessian_tol
    space._enforce_hanging_constraints = bool(enforce_hanging_constraints)
    space._hierarchy = hierarchy
    space._vertices_jax = verts_jax
    space._n_nodal_enrichments = 0
    space._n_dofs_per_node = 1
    space._n_nodal_global_dofs = new_mesh.n_vertices * u
    space._batches = tuple(batches)
    space._n_interior_global_dofs = 0
    space._n_dofs = new_mesh.n_vertices * u
    space._cell_features_global = None
    space._cell_coords_jax = None
    space._sparsity_pattern = None
    space._lumped_mass_diag = None
    space._consistent_mass_diag = None
    space._has_positive_lumped_mass = None
    space._projection_cache = {}
    space._hanging_constraints = None if space._enforce_hanging_constraints else ()
    return space, verified_old, verified_new, n_geom_evals


def _build_xfem_space_incremental(
    base_space: FunctionSpace,
    enrichments: Sequence[Any],
    *,
    level_set: Any = None,
    quadrature_degree: int | Mapping[Any, int] | None = None,
    n_subrefinements: int | None = None,
    snap_tol: float = 1e-12,
    enforce_hanging_constraints: bool = True,
    hierarchy: Any = None,
    prev_xfem_space: Any = None,
) -> tuple[Any, int]:
    """Build ``XFEMSpace`` reusing ``base_space`` without recomputing untouched geometry."""
    from ..reference.elements import CellType
    from ..xfem.cut_quadrature import build_cut_quadrature
    from ..xfem.enrichment import (
        CrackTipBranchEnrichment,
        EnrichmentRecord,
        HeavisideEnrichment,
        XFEMEnrichment,
        detect_hex_split_face_diagonals,
    )
    from ..xfem.levelset import (
        CUT,
        TIP,
        classify_elements,
        compute_vertex_length_scales,
    )
    from ..xfem.space import XFEMBatch, XFEMSpace, _build_multi_levelset_cut_quadrature

    mesh = base_space.mesh
    u_comp = base_space.n_components
    enr_tuple = tuple(enrichments)
    for item in enr_tuple:
        if not isinstance(item, XFEMEnrichment):
            raise TypeError(
                f"enrichments entries must be XFEMEnrichment instances, got {type(item).__name__}."
            )

    space = object.__new__(XFEMSpace)
    space._mesh = mesh
    space._n_components = u_comp
    space._snap_tol = float(snap_tol)
    space._enforce_hanging_constraints = bool(enforce_hanging_constraints)
    space._hierarchy = hierarchy
    space._enrichments = enr_tuple
    space._base_space = base_space
    space._vertices_jax = base_space.vertices

    ls_list: list[Any] = []
    ls_id_to_idx: dict[int, int] = {}
    if level_set is not None:
        ls_id_to_idx[id(level_set)] = 0
        ls_list.append(level_set)
    for enr in enr_tuple:
        if enr.level_set is not None and id(enr.level_set) not in ls_id_to_idx:
            ls_id_to_idx[id(enr.level_set)] = len(ls_list)
            ls_list.append(enr.level_set)
    space._level_sets = tuple(ls_list)

    prev_cls_by_ls: dict[int, Any] = {}
    if prev_xfem_space is not None and prev_xfem_space.mesh is mesh:
        for pls, pcls in zip(prev_xfem_space.level_sets, prev_xfem_space.classifications):
            prev_cls_by_ls[id(pls)] = pcls

    space._classifications = tuple(
        prev_cls_by_ls[id(ls)]
        if id(ls) in prev_cls_by_ls
        else classify_elements(mesh, ls, snap_tol=space._snap_tol)
        for ls in space._level_sets
    )
    h_vert = (
        space._classifications[0].vertex_h
        if space._classifications
        else (
            prev_xfem_space._h_vert
            if (prev_xfem_space is not None and prev_xfem_space.mesh is mesh)
            else compute_vertex_length_scales(mesh)
        )
    )

    n_total_cells = mesh.n_cells
    is_cut_global = np.zeros((n_total_cells,), dtype=bool)
    is_tip_global = np.zeros((n_total_cells,), dtype=bool)
    for cls_res in space._classifications:
        is_cut_global |= (cls_res.cell_status == CUT) | (cls_res.cell_status == TIP)
        is_tip_global |= cls_res.cell_status == TIP

    any_curved = any(ls.is_curved for ls in space._level_sets)
    any_branch = any(isinstance(e, CrackTipBranchEnrichment) for e in enr_tuple)
    if n_subrefinements is None:
        eff_subref = 2 if (any_curved and mesh.dim <= 2) else (1 if (any_curved or any_branch) else 0)
    else:
        eff_subref = int(n_subrefinements)
    space._n_subrefinements = eff_subref
    space._ls_id_to_idx = dict(ls_id_to_idx)
    space._h_vert = h_vert
    space._hex_split_map = (
        prev_xfem_space._hex_split_map
        if (prev_xfem_space is not None and prev_xfem_space.mesh is mesh)
        else detect_hex_split_face_diagonals(mesh)
    )

    verts_np = np.asarray(mesh.vertices, dtype=np.float64)
    space._block_cut_local_idx = []
    space._block_cut_quads = []
    n_geom_evals = 0

    same_ls_prev = (
        prev_xfem_space is not None
        and prev_xfem_space.mesh is mesh
        and prev_xfem_space.level_sets == space._level_sets
        and prev_xfem_space.n_subrefinements == eff_subref
        and quadrature_degree is None
    )

    for b_idx, base_batch in enumerate(base_space.batches):
        s_off = mesh.block_offsets[b_idx]
        e_off = mesh.block_offsets[b_idx + 1]
        cut_loc = np.flatnonzero(is_cut_global[s_off:e_off]).astype(np.int32)
        space._block_cut_local_idx.append(cut_loc)
        if cut_loc.size == 0 or not space._level_sets:
            space._block_cut_quads.append(None)
            continue
        if same_ls_prev and np.array_equal(cut_loc, prev_xfem_space._block_cut_local_idx[b_idx]):
            space._block_cut_quads.append(prev_xfem_space._block_cut_quads[b_idx])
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

        subref_b = (
            0
            if (n_subrefinements is None and base_batch.cell_type == CellType.HEXAHEDRON and not any_branch)
            else eff_subref
        )
        if len(space._level_sets) == 1:
            tip_mask_b = is_tip_global[s_off:e_off][cut_loc]
            cq_b = build_cut_quadrature(
                verts_np,
                base_batch.cells_np[cut_loc],
                base_batch.element,
                space._level_sets[0],
                quadrature_degree=qdeg_b,
                n_subrefinements=subref_b,
                snap_tol=space._snap_tol,
                is_tip_mask=tip_mask_b,
            )
        else:
            cq_b = _build_multi_levelset_cut_quadrature(
                verts_np,
                base_batch.cells_np[cut_loc],
                base_batch.element,
                space._level_sets,
                quadrature_degree=qdeg_b,
                n_subrefinements=subref_b,
                snap_tol=space._snap_tol,
            )
        space._block_cut_quads.append(cq_b)
        n_geom_evals += int(cut_loc.size)

    branch_nodes_by_ls: dict[int, np.ndarray] = {}
    raw_candidates: list[np.ndarray] = [np.empty((0,), dtype=np.int32)] * len(enr_tuple)
    for e_i, enr in enumerate(enr_tuple):
        if isinstance(enr, CrackTipBranchEnrichment):
            ls_idx = ls_id_to_idx[id(enr.level_set)]
            cands = enr.select_candidate_entities(mesh, space._classifications[ls_idx])
            raw_candidates[e_i] = cands
            prev = branch_nodes_by_ls.get(id(enr.level_set))
            branch_nodes_by_ls[id(enr.level_set)] = (
                cands if prev is None else np.unique(np.concatenate([prev, cands]))
            )
    for e_i, enr in enumerate(enr_tuple):
        if isinstance(enr, CrackTipBranchEnrichment):
            continue
        cls_e = space._classifications[ls_id_to_idx[id(enr.level_set)]] if enr.level_set is not None else None
        excl = (
            branch_nodes_by_ls.get(id(enr.level_set))
            if isinstance(enr, HeavisideEnrichment) and enr.level_set is not None
            else None
        )
        raw_candidates[e_i] = enr.select_candidate_entities(mesh, cls_e, excluded_nodes=excl)

    filtered_records: list[Any] = []
    std_dof_count = mesh.n_vertices * u_comp
    for e_i, enr in enumerate(enr_tuple):
        cands = raw_candidates[e_i]
        if cands.size == 0:
            continue
        keep_mask = space._filter_enrichment_candidates(
            enr, e_i, cands, ls_id_to_idx, h_vert, is_cut_global
        )
        for c_pos, ent_id in enumerate(cands):
            for m_idx in range(enr.n_modes):
                if not keep_mask[c_pos, m_idx]:
                    continue
                rec_id = len(filtered_records)
                dof_off = std_dof_count + rec_id * u_comp
                filtered_records.append(
                    EnrichmentRecord(
                        record_id=rec_id,
                        enrichment_index=e_i,
                        mode_index=m_idx,
                        node_id=-1 if enr.is_cell_local else int(ent_id),
                        element_id=int(ent_id) if enr.is_cell_local else -1,
                        dof_offset=dof_off,
                    )
                )

    space._enrichment_records = tuple(filtered_records)
    space._n_std_dofs = std_dof_count
    space._n_enr_dofs = len(filtered_records) * u_comp
    space._n_dofs = space._n_std_dofs + space._n_enr_dofs

    dof_owner_nodes = np.full((space._n_dofs,), -1, dtype=np.int32)
    dof_owner_elems = np.full((space._n_dofs,), -1, dtype=np.int32)
    if mesh.n_vertices > 0:
        dof_owner_nodes[:std_dof_count] = np.repeat(np.arange(mesh.n_vertices, dtype=np.int32), u_comp)
    node_to_recs: dict[int, list[Any]] = {}
    cell_local_to_recs: dict[int, list[Any]] = {}
    for rec in space._enrichment_records:
        s, e = rec.dof_offset, rec.dof_offset + u_comp
        if rec.node_id >= 0:
            dof_owner_nodes[s:e] = rec.node_id
            node_to_recs.setdefault(rec.node_id, []).append(rec)
        else:
            dof_owner_elems[s:e] = rec.element_id
            cell_local_to_recs.setdefault(rec.element_id, []).append(rec)

    space._dof_owner_nodes = dof_owner_nodes
    space._dof_owner_elements = dof_owner_elems
    space._node_to_enrichment_records = {nid: tuple(rlist) for nid, rlist in node_to_recs.items()}

    elem_active_recs: list[tuple[Any, ...]] = [()] * n_total_cells
    elem_active_slots: list[list[tuple[Any, int]]] = [[] for _ in range(n_total_cells)]
    for b_idx, base_batch in enumerate(base_space.batches):
        s_off = mesh.block_offsets[b_idx]
        cells_b = base_batch.cells_np
        for loc_e in range(base_batch.n_elements):
            g_e = s_off + loc_e
            active_e: list[tuple[Any, int]] = []
            for local_slot, nid in enumerate(cells_b[loc_e]):
                for rec in node_to_recs.get(int(nid), ()):
                    if space._is_record_nonzero_on_element(rec, g_e, b_idx, loc_e, ls_id_to_idx):
                        active_e.append((rec, local_slot))
            for rec in cell_local_to_recs.get(g_e, ()):
                active_e.append((rec, 0))
            active_e.sort(key=lambda p: (p[0].enrichment_index, p[1], p[0].mode_index, p[0].record_id))
            elem_active_slots[g_e] = active_e
            elem_active_recs[g_e] = tuple(p[0] for p in active_e)

    space._element_to_enrichment_records = tuple(elem_active_recs)
    uncut_std_list, cut_elem_list, blending_elem_list = [], [], []
    for g_e in range(n_total_cells):
        if is_cut_global[g_e]:
            cut_elem_list.append(g_e)
        elif len(elem_active_recs[g_e]) > 0:
            blending_elem_list.append(g_e)
        else:
            uncut_std_list.append(g_e)

    space._uncut_std_indices = np.asarray(uncut_std_list, dtype=np.int32)
    space._cut_element_indices = np.asarray(cut_elem_list, dtype=np.int32)
    space._blending_element_indices = np.asarray(blending_elem_list, dtype=np.int32)
    space._modified_element_indices = np.union1d(
        space._cut_element_indices, space._blending_element_indices
    ).astype(np.int32)

    batches_out: list[XFEMBatch] = []
    global_offset_cursor = 0
    for b_idx, base_batch in enumerate(base_space.batches):
        s_off = mesh.block_offsets[b_idx]
        cut_loc_b = space._block_cut_local_idx[b_idx]
        cq_b = space._block_cut_quads[b_idx]
        cut_pos_map = {int(loc_e): pos for pos, loc_e in enumerate(cut_loc_b)}
        is_hex_p1_mixed = (
            base_batch.cell_type == CellType.HEXAHEDRON
            and base_batch.degree == 1
            and bool(space._hex_split_map)
        )
        groups: dict[tuple[bool, bool, tuple[int, ...]], list[int]] = {}
        for loc_e in range(base_batch.n_elements):
            g_e = s_off + loc_e
            c_flag = bool(is_cut_global[g_e])
            split_flag = (
                tuple(int(v) for v in base_batch.cells_np[loc_e, :8]) in space._hex_split_map
                if is_hex_p1_mixed
                else False
            )
            counts_per_enr = [0] * len(enr_tuple)
            for rec, _ in elem_active_slots[g_e]:
                counts_per_enr[rec.enrichment_index] += 1
            groups.setdefault((c_flag, split_flag, tuple(counts_per_enr)), []).append(loc_e)

        for key in sorted(groups.keys(), key=lambda k: (k[0], sum(k[2]), k[1], k[2])):
            loc_arr = np.asarray(groups[key], dtype=np.int32)
            g_arr = (s_off + loc_arr).astype(np.int32)
            xb = space._build_xfem_batch(
                b_idx=b_idx,
                base_batch=base_batch,
                loc_arr=loc_arr,
                g_arr=g_arr,
                is_cut=key[0],
                counts_sig=key[2],
                elem_active_slots=elem_active_slots,
                cut_pos_map=cut_pos_map,
                block_cut_quad=cq_b,
                global_cell_offset=global_offset_cursor,
            )
            batches_out.append(xb)
            global_offset_cursor += xb.n_elements

    space._batches = tuple(batches_out)
    space._hanging_constraints = None
    space._sparsity_pattern = None
    space._lumped_mass_diag = None
    space._consistent_mass_diag = None
    space._has_positive_lumped_mass = None
    space._projection_cache = {}
    return space, n_geom_evals


def _batch_global_cell_indices(batch: Any) -> np.ndarray:
    g_idx = getattr(batch, "global_cell_indices", None)
    if g_idx is not None:
        return np.asarray(g_idx, dtype=np.int32)
    return np.arange(
        int(batch.global_cell_offset),
        int(batch.global_cell_offset) + int(batch.n_elements),
        dtype=np.int32,
    )


def _slice_params_for_subset(
    physics_b: PhysicsModel,
    params_b: Any,
    subset_jax: jax.Array,
    n_full_elem: int,
    n_quad: int,
) -> Any:
    if params_b is None:
        return None
    axes = physics_b.param_element_axes(params_b, n_full_elem, n_quad)
    return jax.tree_util.tree_map(
        lambda leaf, ax: leaf[subset_jax] if ax == 0 else leaf,
        params_b,
        axes,
        is_leaf=lambda x: x is None,
    )


def _assemble_subset_element_stiffness(
    space: Any,
    batch: Any,
    b_idx: int,
    physics: PhysicsModel,
    params: Any,
    subset_loc_np: np.ndarray,
) -> jax.Array:
    """Assemble ``(M, n_edofs_b, n_edofs_b)`` strictly on ``subset_loc_np`` elements."""
    del b_idx
    m = int(subset_loc_np.shape[0])
    u_comp = int(space.n_components)
    n_loc = int(batch.n_assembled_local_shape_functions)
    n_edofs = n_loc * u_comp
    if m == 0:
        return jnp.zeros((0, n_edofs, n_edofs), dtype=jnp.float64)

    sub_jax = jnp.asarray(subset_loc_np, dtype=jnp.int32)
    geom = batch.geometry
    n_full = int(batch.n_elements)
    n_quad = int(geom.x_q.shape[1])

    jxw_sub = geom.JxW[sub_jax]
    xq_sub = geom.x_q[sub_jax]
    cells_sub = batch.cells[sub_jax]
    x_e_sub = space.vertices[cells_sub]

    is_pg = bool(space.is_petrov_galerkin)
    if is_pg:
        phi_te = batch.test_phi[sub_jax] if batch.test_phi.ndim == 3 else batch.test_phi
        dphi_te = batch.test_dphi_dx[sub_jax]
        phi_tr = batch.trial_phi[sub_jax] if batch.trial_phi.ndim == 3 else batch.trial_phi
        dphi_tr = batch.trial_dphi_dx[sub_jax]
        u_zeros = jnp.zeros((m, n_loc, u_comp), dtype=jnp.float64)
    else:
        phi_std = geom.phi[sub_jax] if geom.phi.ndim == 3 else geom.phi
        dphi_std = geom.dphi_dx[sub_jax]

    if isinstance(physics, RegionPhysics):
        p_map = physics._unpack_block_params(params)
        g_cells_sub = _batch_global_cell_indices(batch)[subset_loc_np]
        tags_all = np.asarray(space.mesh.cell_tags, dtype=np.int32)
        sub_tags = tags_all[g_cells_sub]
        K_sub = jnp.zeros((m, n_edofs, n_edofs), dtype=jnp.float64)
        for rb in physics.blocks:
            r_pos_np = np.flatnonzero(sub_tags == rb.tag).astype(np.int32)
            if r_pos_np.size == 0:
                continue
            r_pos_j = jnp.asarray(r_pos_np, dtype=jnp.int32)
            # Map subset positions back to region-local indices if per-element region params exist.
            g_rb = g_cells_sub[r_pos_np]
            rb_loc_np = np.searchsorted(rb.elem_idx_np, g_rb).astype(np.int32)
            p_rb = _slice_params_for_subset(
                rb.physics,
                p_map[rb.key],
                jnp.asarray(rb_loc_np, dtype=jnp.int32),
                rb.n_elements,
                n_quad,
            )
            if is_pg:
                K_rb = _pg_block_element_stiffness(
                    rb.physics,
                    phi_te[r_pos_j] if phi_te.ndim == 3 else phi_te,
                    dphi_te[r_pos_j],
                    phi_tr[r_pos_j] if phi_tr.ndim == 3 else phi_tr,
                    dphi_tr[r_pos_j],
                    jxw_sub[r_pos_j],
                    xq_sub[r_pos_j],
                    u_zeros[r_pos_j],
                    p_rb,
                )
            else:
                K_rb = _assemble_block_stiffness(
                    rb.physics,
                    phi_std[r_pos_j] if phi_std.ndim == 3 else phi_std,
                    dphi_std[r_pos_j],
                    jxw_sub[r_pos_j],
                    xq_sub[r_pos_j],
                    None,
                    p_rb,
                    x_e_b=x_e_sub[r_pos_j],
                )
            K_sub = K_sub.at[r_pos_j].set(K_rb)
        return K_sub

    p_eff = physics.default_params() if params is None else params
    g_cells_sub = _batch_global_cell_indices(batch)[subset_loc_np]
    p_sub = _slice_params_for_subset(
        physics,
        p_eff,
        jnp.asarray(g_cells_sub, dtype=jnp.int32) if space.is_mixed else sub_jax,
        int(space.n_elements) if space.is_mixed else n_full,
        n_quad,
    )
    if is_pg:
        return _pg_block_element_stiffness(
            physics,
            phi_te,
            dphi_te,
            phi_tr,
            dphi_tr,
            jxw_sub,
            xq_sub,
            u_zeros,
            p_sub,
        )
    return _assemble_block_stiffness(
        physics,
        phi_std,
        dphi_std,
        jxw_sub,
        xq_sub,
        None,
        p_sub,
        x_e_b=x_e_sub,
    )


def _assemble_subset_body_load(
    space: Any,
    batch: Any,
    b_idx: int,
    body_force: Any,
    subset_loc_np: np.ndarray,
) -> jax.Array:
    """Assemble ``(M, n_edofs_b)`` element volumetric body load strictly on ``subset_loc_np``."""
    m = int(subset_loc_np.shape[0])
    u_comp = int(space.n_components)
    n_asm = int(batch.n_assembled_local_shape_functions)
    n_edofs = n_asm * u_comp
    if m == 0 or body_force is None:
        return jnp.zeros((m, n_edofs), dtype=jnp.float64)

    bf_b = _resolve_batch_body_force(
        body_force, b_idx, len(space.batches), is_mixed=space.is_mixed
    )
    if bf_b is None:
        return jnp.zeros((m, n_edofs), dtype=jnp.float64)

    sub_jax = jnp.asarray(subset_loc_np, dtype=jnp.int32)
    geom = batch.geometry
    sub_geom = ElementGeometry(
        phi=geom.phi[sub_jax] if geom.phi.ndim == 3 else geom.phi,
        dphi_dx=geom.dphi_dx[sub_jax],
        JxW=geom.JxW[sub_jax],
        det_J=geom.det_J[sub_jax],
        x_q=geom.x_q[sub_jax],
        element_volumes=geom.element_volumes[sub_jax],
        inv_J=None if geom.inv_J is None else geom.inv_J[sub_jax],
    )
    if not callable(bf_b):
        arr = jnp.asarray(bf_b, dtype=jnp.float64)
        if arr.ndim >= 2 and arr.shape[0] == batch.n_elements:
            bf_b = arr[sub_jax]
    b_q = _eval_body_force(space, bf_b, geom=sub_geom)
    phi_te = batch.test_phi[..., :n_asm]
    phi_te_sub = phi_te[sub_jax] if phi_te.ndim == 3 else phi_te
    f_e = _contract_test_value_flux(phi_te_sub, b_q, sub_geom.JxW)
    return f_e.reshape(m, n_edofs)


def _solve_csr_linear_system(
    K_mat: CSRMatrix,
    rhs: jax.Array,
    prec: Any,
    method: str,
    prec_name: str,
    lin_cfg: LinearSolverConfig,
    *,
    symmetric: bool,
    x0: jax.Array | None = None,
) -> tuple[jax.Array, LinearSolveInfo]:
    """Dispatch linear CSR solve across ``direct``, ``cg``, ``gmres``, and ``bicgstab``."""
    if method == "direct":
        return _jetsci_solve_direct(K_mat, rhs, symmetric=symmetric)
    if method == "cg":
        return _jetsci_solve_cg(
            K_mat.matvec,
            rhs,
            x0=x0,
            M=prec,
            rtol=lin_cfg.rtol,
            atol=lin_cfg.atol,
            max_iter=lin_cfg.max_iter,
            preconditioner_name=prec_name,
        )
    if method == "gmres":
        return _jetsci_solve_gmres(
            K_mat.matvec,
            rhs,
            x0=x0,
            M=prec,
            rtol=lin_cfg.rtol,
            atol=lin_cfg.atol,
            restart=lin_cfg.gmres_restart,
            max_iter=lin_cfg.max_iter,
            transpose_matvec=K_mat.rmatvec,
            preconditioner_name=prec_name,
        )
    if method == "bicgstab":
        opt_cfg = _JetOptLinearOptions(
            linear_solver_type=_JetOptLinearType.JAX_BICGSTAB_SCIPY,
            linear_preconditioner_type=_JetOptPrecType.JAX_NONE,
            linear_relative_tol=lin_cfg.rtol,
            linear_absolute_tol=lin_cfg.atol,
            linear_max_iter=lin_cfg.max_iter,
        )
        m_fn = prec.apply if (prec is not None and hasattr(prec, "apply")) else prec
        x_sol, _ = _jetsci_linear_solve(
            K_mat, rhs, solver_options=opt_cfg, x0=x0, preconditioner=m_fn
        )
        r_nrm = jnp.linalg.norm(rhs - K_mat.matvec(x_sol))
        b_nrm = jnp.maximum(jnp.linalg.norm(rhs), 1e-30)
        rel = r_nrm / b_nrm
        conv = (r_nrm <= lin_cfg.atol) | (rel <= lin_cfg.rtol)
        info = LinearSolveInfo(
            iterations=jnp.asarray(1, dtype=jnp.int32),
            residual_norm=r_nrm,
            relative_residual=rel,
            converged=conv,
            method="bicgstab",
            preconditioner=prec_name,
        )
        return x_sol, info
    raise ValueError(f"Unsupported linear method: {method!r}.")


def _extract_master_dof_mask(
    space: Any,
    constraints: Sequence[MultiPointConstraint | PeriodicBC],
    cs: ConstraintSystem | None = None,
) -> np.ndarray:
    """Return boolean mask ``(n_dofs,)`` of independent DOFs receiving $C^\\top K C$ coupling."""
    mask = np.zeros((int(space.n_dofs),), dtype=bool)
    if cs is not None and cs.n_reduced > 0:
        coupled_red = np.diff(cs.T_T_scipy.indptr) > 1
        if np.any(coupled_red):
            mask[np.asarray(cs.independent_dofs, dtype=np.int32)[coupled_red]] = True
        return mask
    u_comp = int(space.n_components)
    for c in constraints:
        if isinstance(c, MultiPointConstraint):
            for ind in c.independent_dofs:
                if 0 <= int(ind) < mask.shape[0]:
                    mask[int(ind)] = True
        elif isinstance(c, PeriodicBC):
            m_nodes = np.asarray(c.master_nodes, dtype=np.int32).ravel()
            comps = (
                tuple(range(u_comp))
                if c.components is None
                else tuple(int(x) for x in c.components)
            )
            for comp in comps:
                dofs = m_nodes * u_comp + comp
                valid = dofs[(dofs >= 0) & (dofs < mask.shape[0])]
                mask[valid] = True
    return mask


def _pytrees_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    treedef_a = jax.tree_util.tree_structure(a)
    treedef_b = jax.tree_util.tree_structure(b)
    if treedef_a != treedef_b:
        return False
    for la, lb in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        if type(la) is not type(lb) and not (
            isinstance(la, (np.ndarray, jax.Array, float, int))
            and isinstance(lb, (np.ndarray, jax.Array, float, int))
        ):
            return False
        if not np.array_equal(np.asarray(la), np.asarray(lb)):
            return False
    return True


@dataclass
class _LinearCacheAnchor:
    """Snapshot of assembled linear state for changing-DoF incremental updates."""

    space: Any
    physics_sig: Any
    params: Any
    body_force: Any
    contributions: tuple[ElementContribution, ...]
    contrib_params: tuple[Any, ...]
    batch_Ke: tuple[jax.Array, ...]
    batch_fe: tuple[jax.Array, ...]
    contrib_Ke: tuple[jax.Array, ...]
    sparsity: SparsityPattern
    K_raw: CSRMatrix
    f_body_global: jax.Array
    dirichlet_mask_np: np.ndarray
    constraint_system: ConstraintSystem | None
    master_dof_mask_np: np.ndarray
    preconditioner: Any = None
    prec_name: str = ""
    prec_was_reduced: bool = False


def _physics_signature(physics: PhysicsModel) -> Any:
    if isinstance(physics, RegionPhysics):
        return ("RegionPhysics", tuple((k, id(m)) for k, m in physics.regions.items()))
    return ("SinglePhysics", id(physics))


def _update_or_build_preconditioner(
    prec_name: str,
    K_mat: CSRMatrix,
    *,
    block_size: int,
    diag_idx: jax.Array | None,
    rows: jax.Array | None,
    constrained_mask: jax.Array | None,
    cs_new: ConstraintSystem | None,
    master_new_mask: np.ndarray,
    problem_obj: Any,
    anchor: _LinearCacheAnchor | None,
    kept_old_dofs: np.ndarray,
    kept_new_dofs: np.ndarray,
    raw_dirty_new_mask: np.ndarray,
) -> tuple[Any, int, int]:
    """Build or incrementally update preconditioner, returning ``(prec, n_reused, n_recomputed)``."""
    n_mat = int(K_mat.shape[0])
    if prec_name == "none" or n_mat == 0:
        prec = build_jax_preconditioner("none", K_mat)
        return prec, 0, 0

    if prec_name == "amg":
        amg_hier: AMGSymbolicHierarchy = problem_obj._get_amg_hierarchy(
            constrained=(cs_new is not None)
        )
        prec = amg_hier.build_amg(
            K_mat, constrained_mask=(None if cs_new is not None else constrained_mask)
        )
        return prec, 0, max(1, n_mat // max(block_size, 1))

    if prec_name == "chebyshev":
        prec = build_jax_preconditioner(
            "chebyshev",
            K_mat,
            block_size=block_size,
            diag_idx=diag_idx,
            rows=rows,
            constrained_mask=(None if cs_new is not None else constrained_mask),
        )
        return prec, 0, n_mat

    prev_prec = None if anchor is None else anchor.preconditioner

    # Case 1: Unconstrained system (K_mat == K_bc of size n_dofs_new)
    if cs_new is None:
        mask_new_np = (
            np.zeros((n_mat,), dtype=bool)
            if constrained_mask is None
            else np.asarray(constrained_mask, dtype=bool)
        )
        if (
            anchor is not None
            and prev_prec is not None
            and not anchor.prec_was_reduced
            and anchor.constraint_system is None
        ):
            dirty_dof_mask = raw_dirty_new_mask.copy()
            if kept_old_dofs.size > 0:
                bc_changed = anchor.dirichlet_mask_np[kept_old_dofs] != mask_new_np[kept_new_dofs]
                dirty_dof_mask[kept_new_dofs[bc_changed]] = True

            if (prec_name == "jacobi" or block_size == 1) and isinstance(
                prev_prec, JacobiPreconditioner
            ):
                dirty_idx = np.flatnonzero(dirty_dof_mask).astype(np.int32)
                return prev_prec.update_incremental(
                    K_mat,
                    kept_old_dofs,
                    kept_new_dofs,
                    dirty_idx,
                    diag_idx=diag_idx,
                    constrained_mask=constrained_mask,
                )

            if (
                prec_name == "block_jacobi"
                and block_size > 1
                and isinstance(prev_prec, BlockJacobiPreconditioner)
                and prev_prec.block_size == block_size
            ):
                u = block_size
                n_blk_old = int(prev_prec.inv_blocks.shape[0])
                n_blk_new = n_mat // u
                new_to_old_dof = np.full((n_mat,), -1, dtype=np.int32)
                if kept_old_dofs.size > 0:
                    new_to_old_dof[kept_new_dofs] = kept_old_dofs
                kept_ob: list[int] = []
                kept_nb: list[int] = []
                for nb in range(n_blk_new):
                    od0 = int(new_to_old_dof[nb * u])
                    if od0 < 0 or (od0 % u) != 0:
                        continue
                    ob = od0 // u
                    if ob >= n_blk_old:
                        continue
                    if all(int(new_to_old_dof[nb * u + c]) == ob * u + c for c in range(u)):
                        kept_ob.append(ob)
                        kept_nb.append(nb)
                dirty_blk_mask = np.any(
                    dirty_dof_mask[: n_blk_new * u].reshape(n_blk_new, u), axis=1
                )
                return prev_prec.update_incremental(
                    K_mat,
                    np.asarray(kept_ob, dtype=np.int32),
                    np.asarray(kept_nb, dtype=np.int32),
                    np.flatnonzero(dirty_blk_mask).astype(np.int32),
                    rows=rows,
                    constrained_mask=constrained_mask,
                )

        if prec_name == "block_jacobi" and block_size > 1:
            prec = BlockJacobiPreconditioner.from_csr(
                K_mat, block_size=block_size, rows=rows, constrained_mask=constrained_mask
            )
            return prec, 0, n_mat // block_size
        prec = JacobiPreconditioner.from_csr(
            K_mat, diag_idx=diag_idx, constrained_mask=constrained_mask
        )
        return prec, 0, n_mat

    # Case 2: Constrained system (K_mat == K_red of size cs_new.n_reduced)
    free_new = np.asarray(cs_new.independent_dofs, dtype=np.int32)
    new_to_old_dof = np.full((int(problem_obj.space.n_dofs),), -1, dtype=np.int32)
    if kept_old_dofs.size > 0:
        new_to_old_dof[kept_new_dofs] = kept_old_dofs

    if anchor is not None and isinstance(prev_prec, JacobiPreconditioner):
        if anchor.constraint_system is not None and anchor.prec_was_reduced:
            old_dof_to_prev_idx = np.full((anchor.K_raw.shape[0],), -1, dtype=np.int32)
            free_old = np.asarray(anchor.constraint_system.independent_dofs, dtype=np.int32)
            old_dof_to_prev_idx[free_old] = np.arange(free_old.shape[0], dtype=np.int32)
        else:
            old_dof_to_prev_idx = np.where(
                ~anchor.dirichlet_mask_np,
                np.arange(anchor.K_raw.shape[0], dtype=np.int32),
                -1,
            )

        kept_prev: list[int] = []
        kept_rnew: list[int] = []
        dirty_rnew: list[int] = []
        for r_new, d_new in enumerate(free_new.tolist()):
            d_old = int(new_to_old_dof[d_new])
            if d_old < 0:
                dirty_rnew.append(r_new)
                continue
            p_idx = int(old_dof_to_prev_idx[d_old])
            if p_idx < 0:
                dirty_rnew.append(r_new)
                continue
            kept_prev.append(p_idx)
            kept_rnew.append(r_new)
            if (
                raw_dirty_new_mask[d_new]
                or master_new_mask[d_new]
                or anchor.master_dof_mask_np[d_old]
            ):
                dirty_rnew.append(r_new)
        return prev_prec.update_incremental(
            K_mat,
            np.asarray(kept_prev, dtype=np.int32),
            np.asarray(kept_rnew, dtype=np.int32),
            np.asarray(dirty_rnew, dtype=np.int32),
            diag_idx=diag_idx,
        )

    if (
        prec_name == "block_jacobi"
        and block_size > 1
        and anchor is not None
        and isinstance(prev_prec, BlockJacobiPreconditioner)
        and prev_prec.block_size == block_size
    ):
        u = block_size
        n_rb_new = n_mat // u
        n_pb_old = int(prev_prec.inv_blocks.shape[0])
        if anchor.constraint_system is not None and anchor.prec_was_reduced:
            free_old = np.asarray(anchor.constraint_system.independent_dofs, dtype=np.int32)
            old_dof_to_r = np.full((anchor.K_raw.shape[0],), -1, dtype=np.int32)
            old_dof_to_r[free_old] = np.arange(free_old.shape[0], dtype=np.int32)
        else:
            old_dof_to_r = np.where(
                ~anchor.dirichlet_mask_np,
                np.arange(anchor.K_raw.shape[0], dtype=np.int32),
                -1,
            )
        kept_pb: list[int] = []
        kept_rb: list[int] = []
        dirty_rb: list[int] = []
        for rb in range(n_rb_new):
            d_news = free_new[rb * u : (rb + 1) * u]
            d_olds = new_to_old_dof[d_news]
            if np.any(d_olds < 0):
                dirty_rb.append(rb)
                continue
            r_olds = old_dof_to_r[d_olds]
            pb0 = int(r_olds[0]) // u
            if (
                np.any(r_olds < 0)
                or (int(r_olds[0]) % u) != 0
                or pb0 >= n_pb_old
                or not all(int(r_olds[c]) == pb0 * u + c for c in range(u))
            ):
                dirty_rb.append(rb)
                continue
            kept_pb.append(pb0)
            kept_rb.append(rb)
            if (
                np.any(raw_dirty_new_mask[d_news])
                or np.any(master_new_mask[d_news])
                or np.any(anchor.master_dof_mask_np[d_olds])
            ):
                dirty_rb.append(rb)
        return prev_prec.update_incremental(
            K_mat,
            np.asarray(kept_pb, dtype=np.int32),
            np.asarray(kept_rb, dtype=np.int32),
            np.asarray(dirty_rb, dtype=np.int32),
            rows=rows,
        )

    if prec_name == "block_jacobi" and block_size > 1:
        prec = BlockJacobiPreconditioner.from_csr(K_mat, block_size=block_size, rows=rows)
        return prec, 0, max(1, n_mat // block_size)
    prec = JacobiPreconditioner.from_csr(K_mat, diag_idx=diag_idx)
    return prec, 0, n_mat


def _split_incremental_contributions(
    contributions: Sequence[Any],
) -> tuple[tuple[ElementContribution, ...], tuple[Any, ...]]:
    """Partition contributions into ``(base_contributions, raw_interface_contributions)``."""
    if not contributions:
        return (), ()
    from ..xfem.interface import (
        InterfaceJumpContribution,
        NitscheInterfaceContribution,
        _SingleBatchInterfaceJumpContribution,
        _SingleBatchNitscheInterfaceContribution,
    )

    xfem_if_types = (
        InterfaceJumpContribution,
        NitscheInterfaceContribution,
        _SingleBatchInterfaceJumpContribution,
        _SingleBatchNitscheInterfaceContribution,
    )
    base_list: list[ElementContribution] = []
    if_list: list[Any] = []
    seen_rebind_parents: set[int] = set()
    for c in contributions:
        if hasattr(c, "rebind_xfem_space"):
            parent_c = getattr(c, "_parent_xfem_cohesive", c)
            if id(parent_c) not in seen_rebind_parents:
                seen_rebind_parents.add(id(parent_c))
                if_list.append(parent_c)
        elif isinstance(c, xfem_if_types) or (
            callable(c) and not isinstance(c, ElementContribution)
        ):
            if_list.append(c)
        elif isinstance(c, ElementContribution):
            base_list.append(c)
    return tuple(base_list), tuple(if_list)


def _resolve_interface_contributions(
    raw_contribs: Sequence[Any],
    xfem_space: Any,
    physics: PhysicsModel,
) -> tuple[ElementContribution, ...]:
    """Bind or rebind XFEM interface contributions onto ``xfem_space`` and ``physics``."""
    if not raw_contribs:
        return ()
    from ..xfem.interface import (
        InterfaceJumpContribution,
        NitscheInterfaceContribution,
        _SingleBatchInterfaceJumpContribution,
        _SingleBatchNitscheInterfaceContribution,
    )

    resolved: list[ElementContribution] = []
    seen_sb_batches: dict[tuple[Any, ...], set[int]] = {}
    seen_rebind_parents: set[int] = set()
    for item in raw_contribs:
        if callable(item) and not isinstance(item, ElementContribution):
            import inspect

            n_pos = sum(
                1
                for p in inspect.signature(item).parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            )
            obj = item(xfem_space, physics) if n_pos >= 2 else item(xfem_space)
        elif hasattr(item, "rebind_xfem_space"):
            parent_item = getattr(item, "_parent_xfem_cohesive", item)
            if id(parent_item) in seen_rebind_parents:
                continue
            seen_rebind_parents.add(id(parent_item))
            obj = (
                parent_item
                if getattr(parent_item, "space", None) is xfem_space
                else parent_item.rebind_xfem_space(xfem_space)
            )
        elif isinstance(item, InterfaceJumpContribution) and (
            item.space is not xfem_space or item.physics is not physics
        ):
            fixed_p = (
                item._sub_contribs[0]._fixed_physics_params
                if item._sub_contribs
                else None
            )
            obj = InterfaceJumpContribution(
                xfem_space,
                physics,
                jump_value=item.jump_value,
                flux_jump=item.flux_jump,
                penalty=item.penalty,
                enforce_jump=item.enforce_jump,
                cohesive_fn=item.cohesive_fn,
                physics_params=fixed_p,
            )
        elif isinstance(item, NitscheInterfaceContribution) and (
            item.space is not xfem_space or item.physics is not physics
        ):
            fixed_p = (
                item._sub_contribs[0]._fixed_physics_params
                if item._sub_contribs
                else None
            )
            obj = NitscheInterfaceContribution(
                xfem_space,
                physics,
                value=item.value,
                penalty=item.penalty,
                side=item.side,
                physics_params=fixed_p,
            )
        elif isinstance(item, _SingleBatchInterfaceJumpContribution):
            if item.space is xfem_space and item.physics is physics:
                obj = item
            else:
                g_key = (
                    "sb_jump",
                    id(item.space),
                    id(item.physics),
                    id(item.jump_value),
                    id(item.flux_jump),
                    float(item.penalty),
                    bool(item.enforce_jump),
                    id(item.cohesive_fn),
                    id(item._fixed_physics_params),
                )
                b_set = seen_sb_batches.get(g_key)
                if b_set is not None and id(item.batch) not in b_set:
                    b_set.add(id(item.batch))
                    continue
                seen_sb_batches[g_key] = {id(item.batch)}
                obj = InterfaceJumpContribution(
                    xfem_space,
                    physics,
                    jump_value=item.jump_value,
                    flux_jump=item.flux_jump,
                    penalty=item.penalty,
                    enforce_jump=item.enforce_jump,
                    cohesive_fn=item.cohesive_fn,
                    physics_params=item._fixed_physics_params,
                )
        elif isinstance(item, _SingleBatchNitscheInterfaceContribution):
            if item.space is xfem_space and item.physics is physics:
                obj = item
            else:
                g_key = (
                    "sb_nitsche",
                    id(item.space),
                    id(item.physics),
                    id(item.value),
                    float(item.penalty),
                    item.side,
                    id(item._fixed_physics_params),
                )
                b_set = seen_sb_batches.get(g_key)
                if b_set is not None and id(item.batch) not in b_set:
                    b_set.add(id(item.batch))
                    continue
                seen_sb_batches[g_key] = {id(item.batch)}
                obj = NitscheInterfaceContribution(
                    xfem_space,
                    physics,
                    value=item.value,
                    penalty=item.penalty,
                    side=item.side,
                    physics_params=item._fixed_physics_params,
                )
        else:
            obj = item
        resolved.append(obj)
    return tuple(resolved)


def _invoke_project_state_from(
    new_contrib: Any,
    old_contrib: Any,
    old_state: Any,
    *,
    delta: Any = None,
    params: Any = None,
) -> Any:
    """Invoke ``new_contrib.project_state_from(...)``, forwarding ``params`` when supported."""
    if params is not None:
        import inspect

        sig = inspect.signature(new_contrib.project_state_from)
        if "params" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        ):
            return new_contrib.project_state_from(
                old_contrib, old_state, delta=delta, params=params
            )
    return new_contrib.project_state_from(old_contrib, old_state, delta=delta)


def _prepare_bulk_state_for_physics_transition(
    old_state: Any,
    old_params: Any,
    old_space: Any,
    old_physics: PhysicsModel,
    new_physics: PhysicsModel,
) -> tuple[Any, Any, bool]:
    """Return ``(effective_old_state, effective_params, can_project)`` across ``old_physics -> new_physics``."""
    old_is_bm = hasattr(old_physics, "physics_neg") and hasattr(
        old_physics, "physics_pos"
    )
    new_is_bm = hasattr(new_physics, "physics_neg") and hasattr(
        new_physics, "physics_pos"
    )

    if old_physics is new_physics or (
        type(old_physics) is type(new_physics)
        and not isinstance(old_physics, RegionPhysics)
        and (
            not old_is_bm
            or (
                type(old_physics.physics_neg) is type(new_physics.physics_neg)
                and type(old_physics.physics_pos) is type(new_physics.physics_pos)
            )
        )
    ):
        can_proj = bool(
            old_state is not None
            and new_physics.is_stateful
            and old_physics.is_stateful
        )
        return (old_state if can_proj else None), old_params, can_proj

    if isinstance(old_physics, RegionPhysics) and isinstance(
        new_physics, RegionPhysics
    ):
        if set(old_physics.region_keys) != set(new_physics.region_keys):
            return None, None, False
        for k in new_physics.region_keys:
            if type(old_physics.regions[k]) is not type(new_physics.regions[k]):
                return None, None, False
        can_proj = bool(
            old_state is not None
            and new_physics.is_stateful
            and old_physics.is_stateful
        )
        return (old_state if can_proj else None), old_params, can_proj

    if new_is_bm and not old_is_bm:
        match_neg = new_physics.physics_neg is old_physics
        match_pos = new_physics.physics_pos is old_physics
        if match_neg or match_pos:
            eff_params = (
                None
                if old_params is None
                else {
                    "neg": (
                        old_params
                        if match_neg
                        else new_physics.physics_neg.default_params()
                    ),
                    "pos": (
                        old_params
                        if match_pos
                        else new_physics.physics_pos.default_params()
                    ),
                }
            )
            can_proj = bool(
                old_state is not None
                and new_physics.is_stateful
                and old_physics.is_stateful
            )
            if not can_proj:
                return None, eff_params, False
            if old_space.is_mixed:
                wrapped = tuple(
                    {
                        "neg": (sb if match_neg else None),
                        "pos": (sb if match_pos else None),
                    }
                    for sb in old_state
                )
            else:
                wrapped = {
                    "neg": (old_state if match_neg else None),
                    "pos": (old_state if match_pos else None),
                }
            return wrapped, eff_params, True

    if old_is_bm and not new_is_bm:
        match_neg = old_physics.physics_neg is new_physics
        match_pos = old_physics.physics_pos is new_physics
        if match_neg or match_pos:
            key = "neg" if match_neg else "pos"
            eff_p_sub = None
            if isinstance(old_params, Mapping) and key in old_params:
                eff_p_sub = old_params[key]
            elif isinstance(old_params, tuple) and len(old_params) == 2:
                eff_p_sub = old_params[0 if match_neg else 1]
            can_proj = bool(
                old_state is not None
                and new_physics.is_stateful
                and old_physics.is_stateful
            )
            if not can_proj:
                return None, eff_p_sub, False
            if old_space.is_mixed:
                unwrapped = tuple(
                    (None if sb is None else sb.get(key)) for sb in old_state
                )
            else:
                unwrapped = (
                    old_state.get(key) if isinstance(old_state, Mapping) else None
                )
            return unwrapped, eff_p_sub, unwrapped is not None

    return None, None, False


def _project_problem_contrib_states(
    old_problem: Any,
    old_contrib_states: Sequence[Any],
    new_problem: Any,
    *,
    delta: Any = None,
    old_contrib_params: Sequence[Any] | None = None,
) -> tuple[Any, ...]:
    """Project or reinitialize contribution states from ``old_problem`` onto ``new_problem``."""
    old_base_pairs: list[tuple[Any, Any, Any]] = []
    old_if_pairs: list[tuple[Any, Any, Any]] = []

    if hasattr(old_problem, "_raw_contributions") and hasattr(
        old_problem, "_raw_contrib_counts"
    ):
        n_raw = len(old_problem._raw_contributions)
        raw_cp: list[Any] = [None] * n_raw
        if old_contrib_params is not None:
            if len(old_contrib_params) == n_raw:
                raw_cp = list(old_contrib_params)
            elif len(old_contrib_params) == len(old_problem.contributions):
                cp_off = 0
                raw_cp = []
                for cnt_r in old_problem._raw_contrib_counts:
                    c_int = int(cnt_r)
                    raw_cp.append(
                        old_contrib_params[cp_off] if c_int > 0 else None
                    )
                    cp_off += c_int
        off = 0
        for rc, cnt_raw, cp_r in zip(
            old_problem._raw_contributions,
            old_problem._raw_contrib_counts,
            raw_cp,
        ):
            cnt = int(cnt_raw)
            sl = tuple(old_contrib_states[off : off + cnt])
            off += cnt
            if hasattr(rc, "project_state_from") or hasattr(
                rc, "to_batch_contributions"
            ):
                old_if_pairs.append((rc, sl, cp_r))
            else:
                old_base_pairs.append((rc, sl[0] if len(sl) == 1 else None, cp_r))
    else:
        for idx, rc in enumerate(old_problem.contributions):
            st_i = old_contrib_states[idx] if idx < len(old_contrib_states) else None
            cp_i = (
                old_contrib_params[idx]
                if (old_contrib_params is not None and idx < len(old_contrib_params))
                else None
            )
            if hasattr(rc, "project_state_from") or hasattr(
                rc, "to_batch_contributions"
            ):
                old_if_pairs.append((rc, (st_i,), cp_i))
            else:
                old_base_pairs.append((rc, st_i, cp_i))

    if not hasattr(new_problem, "_raw_contributions") or not hasattr(
        new_problem, "_raw_contrib_counts"
    ):
        out_std: list[Any] = []
        used_base: set[int] = set()
        for nc in new_problem.contributions:
            if not getattr(nc, "is_stateful", False):
                out_std.append(None)
                continue
            matched_st = None
            if delta is None:
                for bi, (oc, ost, _) in enumerate(old_base_pairs):
                    if bi not in used_base and oc is nc:
                        used_base.add(bi)
                        matched_st = ost
                        break
            if matched_st is not None:
                out_std.append(matched_st)
            elif hasattr(nc, "project_state_from"):
                proj_done = False
                for ii, (oc, ost, ocp) in enumerate(old_if_pairs):
                    if ii not in used_base and type(oc) is type(nc):
                        used_base.add(ii)
                        res = _invoke_project_state_from(
                            nc, oc, ost, delta=delta, params=ocp
                        )
                        out_std.append(
                            res[0] if isinstance(res, tuple) and len(res) == 1 else res
                        )
                        proj_done = True
                        break
                if not proj_done:
                    out_std.append(nc.init_state())
            else:
                out_std.append(nc.init_state())
        return tuple(out_std)

    out_xfem: list[Any] = []
    used_old_if: set[int] = set()
    used_old_base: set[int] = set()

    for new_rc, cnt_raw in zip(
        new_problem._raw_contributions, new_problem._raw_contrib_counts
    ):
        cnt = int(cnt_raw)
        if not getattr(new_rc, "is_stateful", False):
            out_xfem.extend([None] * cnt)
            continue

        if hasattr(new_rc, "project_state_from"):
            match_idx: int | None = None
            for ii, (old_rc, _, _) in enumerate(old_if_pairs):
                if ii in used_old_if:
                    continue
                if type(old_rc) is type(new_rc) and getattr(
                    old_rc, "law", None
                ) is getattr(new_rc, "law", None):
                    match_idx = ii
                    break
            if match_idx is None:
                for ii, (old_rc, _, _) in enumerate(old_if_pairs):
                    if ii not in used_old_if and hasattr(old_rc, "project_state_from"):
                        match_idx = ii
                        break
            if match_idx is not None:
                used_old_if.add(match_idx)
                old_rc, old_raw_st, old_raw_cp = old_if_pairs[match_idx]
                proj_tup = _invoke_project_state_from(
                    new_rc, old_rc, old_raw_st, delta=delta, params=old_raw_cp
                )
                out_xfem.extend(list(proj_tup))
            else:
                sub_cs = (
                    new_rc.to_batch_contributions()
                    if hasattr(new_rc, "to_batch_contributions")
                    else (new_rc,)
                )
                out_xfem.extend(
                    [sc.init_state() if sc.is_stateful else None for sc in sub_cs]
                )
        else:
            matched_b_st = None
            if delta is None:
                for bi, (old_rc, ost, _) in enumerate(old_base_pairs):
                    if bi not in used_old_base and old_rc is new_rc:
                        used_old_base.add(bi)
                        matched_b_st = ost
                        break
            if matched_b_st is not None:
                out_xfem.append(matched_b_st)
            else:
                out_xfem.append(new_rc.init_state())

    return tuple(out_xfem)


def _elem_xfem_signature(space: Any, g_e: int) -> Any:
    """Canonical signature of active enrichments and cuts on element ``g_e``."""
    if isinstance(space, FunctionSpace):
        return ("std",)
    is_cut = bool(np.isin(g_e, space.cut_element_indices))
    recs = space.element_to_enrichment_records[g_e]
    if not is_cut and len(recs) == 0:
        return ("std",)
    mesh = space.mesh
    b_idx = int(np.searchsorted(mesh.block_offsets[1:], g_e, side="right"))
    loc_e = int(g_e - mesh.block_offsets[b_idx])
    cell_nodes = mesh.cell_blocks[b_idx].cells[loc_e]
    node_to_slot = {int(nid): slot for slot, nid in enumerate(cell_nodes.tolist())}
    enrs = space.enrichments
    rec_sigs = tuple(
        (
            id(enrs[r.enrichment_index]),
            node_to_slot[int(r.node_id)] if r.node_id >= 0 else -1,
            int(r.mode_index),
        )
        for r in recs
    )
    ls_ids = tuple(id(ls) for ls in space.level_sets) if is_cut else ()
    phi_signs = (
        tuple(
            tuple(int(s) for s in np.sign(cls_res.nodal_phi[cell_nodes]).tolist())
            for cls_res in space.classifications
        )
        if space.classifications
        else ()
    )
    subref = int(space.n_subrefinements) if is_cut else 0
    hex_code: tuple[int, ...] = ()
    if (
        mesh.cell_blocks[b_idx].cell_type == CellType.HEXAHEDRON
        and getattr(space, "_hex_split_map", None)
    ):
        from ..xfem.enrichment import lookup_hex_diag_codes

        hex_code = tuple(
            int(c)
            for c in lookup_hex_diag_codes(
                cell_nodes[None, :8], space._hex_split_map
            )[0].tolist()
        )
    return ("xfem", is_cut, subref, ls_ids, phi_signs, hex_code, rec_sigs)


class IncrementalProblem:
    """Single-process changing-DoF FEM/AMR/XFEM workspace with incremental reuse."""

    def __init__(
        self,
        space_or_mesh: FunctionSpace | XFEMSpace | Mesh | AdaptiveMesh,
        physics: PhysicsModel,
        dirichlet_bcs: Sequence[DirichletBC] = (),
        neumann_bcs: Sequence[NeumannBC] = (),
        body_force: Any = None,
        constraints: Sequence[MultiPointConstraint | PeriodicBC] | None = None,
        *,
        dirichlet_bcs_fn: Callable[[Mesh], Sequence[DirichletBC]] | None = None,
        neumann_bcs_fn: Callable[[Mesh], Sequence[NeumannBC]] | None = None,
        contributions: Sequence[ElementContribution] = (),
        quadrature_degree: int | Mapping[Any, int] | None = None,
        enforce_hanging_constraints: bool = True,
        hierarchy: AdaptiveMesh | None = None,
    ) -> None:
        from ..amr.hierarchy import AdaptiveMesh as _AdaptiveMesh
        from ..xfem.space import XFEMSpace as _XFEMSpace

        self._quadrature_degree = quadrature_degree
        self._enforce_hanging_constraints = bool(enforce_hanging_constraints)
        self._dirichlet_bcs_fn = dirichlet_bcs_fn
        self._neumann_bcs_fn = neumann_bcs_fn

        if isinstance(space_or_mesh, _AdaptiveMesh):
            self._hierarchy: Any = space_or_mesh
            base_sp = FunctionSpace(
                space_or_mesh.mesh,
                n_components=physics.n_components,
                quadrature_degree=quadrature_degree,
                enforce_hanging_constraints=enforce_hanging_constraints,
                hierarchy=space_or_mesh,
            )
            self._space: Any = base_sp
            self._initial_geom_evals = int(base_sp.n_elements)
        elif isinstance(space_or_mesh, Mesh):
            self._hierarchy = hierarchy
            base_sp = FunctionSpace(
                space_or_mesh,
                n_components=physics.n_components,
                quadrature_degree=quadrature_degree,
                enforce_hanging_constraints=enforce_hanging_constraints,
                hierarchy=hierarchy,
            )
            self._space = base_sp
            self._initial_geom_evals = int(base_sp.n_elements)
        elif isinstance(space_or_mesh, (FunctionSpace, _XFEMSpace)):
            self._space = space_or_mesh
            sp_hier = getattr(space_or_mesh, "hierarchy", None)
            self._hierarchy = (
                hierarchy
                if hierarchy is not None
                else (sp_hier if isinstance(sp_hier, _AdaptiveMesh) else None)
            )
            self._initial_geom_evals = int(space_or_mesh.n_elements)
        else:
            raise TypeError(
                "space_or_mesh must be a FunctionSpace, XFEMSpace, Mesh, or AdaptiveMesh; "
                f"got {type(space_or_mesh).__name__}."
            )

        self.physics: PhysicsModel = physics
        cur_mesh = self._space.mesh
        self.dirichlet_bcs: tuple[DirichletBC, ...] = (
            tuple(dirichlet_bcs)
            if dirichlet_bcs or dirichlet_bcs_fn is None
            else tuple(dirichlet_bcs_fn(cur_mesh))
        )
        self.neumann_bcs: tuple[NeumannBC, ...] = (
            tuple(neumann_bcs)
            if neumann_bcs or neumann_bcs_fn is None
            else tuple(neumann_bcs_fn(cur_mesh))
        )
        self.body_force: Any = body_force
        hang_set = set(getattr(self._space, "hanging_constraints", ()))
        self._user_constraints: tuple[MultiPointConstraint | PeriodicBC, ...] = (
            ()
            if constraints is None
            else tuple(
                c
                for c in constraints
                if not (isinstance(c, MultiPointConstraint) and c in hang_set)
            )
        )
        base_c, if_c = _split_incremental_contributions(contributions)
        self._base_contributions: tuple[ElementContribution, ...] = base_c
        self._raw_interface_contributions: tuple[Any, ...] = if_c
        self._enrichments: tuple[Any, ...] = (
            tuple(self._space.enrichments) if isinstance(self._space, _XFEMSpace) else ()
        )
        self._cut_quadrature_degree: int | Mapping[Any, int] | None = None
        self._n_subrefinements: int | None = (
            self._space.n_subrefinements if isinstance(self._space, _XFEMSpace) else None
        )

        self._anchor: _LinearCacheAnchor | None = None
        self._cell_map_from_anchor: dict[int, int] = {}
        self._body_cell_map: dict[int, int] = {}
        self._cached_body_fe: tuple[jax.Array, ...] | None = None
        self._cached_body_global: jax.Array | None = None
        self._cached_body_space: Any = None
        self._cached_body_fn: Any = None
        self._pending_geom_evals: int = self._initial_geom_evals
        self._warm_u: jax.Array | None = None
        self._last_solution: Solution | None = None
        self._last_adaptation: AdaptationResult | None = None
        self._last_stats: ReuseStats | None = None
        self._last_params: Any = None
        self._last_contrib_params: Sequence[Any] | None = None
        self._problem: Any = self._build_problem_lazy_body()
        self._state: Any = self._problem.init_state()
        self._contrib_states: tuple[Any, ...] = self._problem.init_contrib_states()

    @classmethod
    def from_problem(
        cls,
        problem: Problem,
        *,
        hierarchy: AdaptiveMesh | None = None,
        dirichlet_bcs_fn: Callable[[Mesh], Sequence[DirichletBC]] | None = None,
        neumann_bcs_fn: Callable[[Mesh], Sequence[NeumannBC]] | None = None,
    ) -> IncrementalProblem:
        """Construct an :class:`IncrementalProblem` wrapping an existing :class:`Problem`."""
        raw_contribs = getattr(problem, "_raw_contributions", problem.contributions)
        return cls(
            space_or_mesh=problem.space,
            physics=problem.physics,
            dirichlet_bcs=problem.dirichlet_bcs,
            neumann_bcs=problem.neumann_bcs,
            body_force=problem.body_force,
            constraints=problem.constraints,
            dirichlet_bcs_fn=dirichlet_bcs_fn,
            neumann_bcs_fn=neumann_bcs_fn,
            contributions=raw_contribs,
            enforce_hanging_constraints=problem.enforce_hanging_constraints,
            hierarchy=hierarchy,
        )

    @property
    def space(self) -> Any:
        return self._space

    @property
    def base_space(self) -> FunctionSpace:
        return (
            self._space
            if isinstance(self._space, FunctionSpace)
            else self._space.base_space
        )

    @property
    def mesh(self) -> Mesh:
        return self._space.mesh

    @property
    def hierarchy(self) -> Any:
        return self._hierarchy

    @property
    def n_dofs(self) -> int:
        return int(self._space.n_dofs)

    @property
    def n_elements(self) -> int:
        return int(self._space.n_elements)

    @property
    def enrichments(self) -> tuple[Any, ...]:
        return self._enrichments

    @property
    def problem(self) -> Any:
        return self._problem

    @property
    def last_stats(self) -> ReuseStats | None:
        return self._last_stats

    @property
    def last_solution(self) -> Solution | None:
        return self._last_solution

    @property
    def last_adaptation(self) -> AdaptationResult | None:
        return self._last_adaptation

    @property
    def state(self) -> Any:
        return self._state

    @property
    def contrib_states(self) -> tuple[Any, ...]:
        return self._contrib_states

    def _normalize_contrib_states_input(
        self, contrib_states: Sequence[Any] | None
    ) -> tuple[Any, ...]:
        """Normalize expanded or raw contribution state sequences onto ``self._problem``."""
        if contrib_states is None:
            return self._problem.init_contrib_states()
        n_exp = len(self._problem.contributions)
        if len(contrib_states) == n_exp:
            return self._problem._resolve_contrib_states(contrib_states)
        if hasattr(self._problem, "_raw_contrib_counts") and len(
            contrib_states
        ) == len(self._problem._raw_contrib_counts):
            flat_cst: list[Any] = []
            for st_raw, cnt_raw in zip(
                contrib_states, self._problem._raw_contrib_counts
            ):
                cnt = int(cnt_raw)
                if isinstance(st_raw, tuple) and len(st_raw) == cnt:
                    flat_cst.extend(list(st_raw))
                elif st_raw is None:
                    flat_cst.extend([None] * cnt)
                else:
                    flat_cst.extend([st_raw] * cnt)
            return self._problem._resolve_contrib_states(tuple(flat_cst))
        return self._problem._resolve_contrib_states(contrib_states)

    def reset_state(
        self,
        state: Any = None,
        contrib_states: Sequence[Any] | None = None,
    ) -> None:
        """Reset or replace committed quadrature and contribution internal states."""
        self._state = self._problem.init_state() if state is None else state
        self._contrib_states = self._normalize_contrib_states_input(contrib_states)
        self._last_params = None
        self._last_contrib_params = None

    def _build_problem_lazy_body(self) -> Any:
        """Construct inner ``Problem`` / ``XFEMProblem`` without eager full-mesh ``body_force`` eval."""
        from ..problem import Problem as _Problem
        from ..xfem.interface import XFEMProblem as _XFEMProblem
        from ..xfem.space import XFEMSpace as _XFEMSpace

        if isinstance(self._space, _XFEMSpace):
            if_contribs = _resolve_interface_contributions(
                self._raw_interface_contributions, self._space, self.physics
            )
            all_contribs = (*self._base_contributions, *if_contribs)
            prob: Any = _XFEMProblem(
                space=self._space,
                physics=self.physics,
                dirichlet_bcs=self.dirichlet_bcs,
                neumann_bcs=self.neumann_bcs,
                body_force=None,
                constraints=self._user_constraints or None,
                contributions=all_contribs,
                enforce_hanging_constraints=self._enforce_hanging_constraints,
            )
        else:
            prob = _Problem(
                space=self._space,
                physics=self.physics,
                dirichlet_bcs=self.dirichlet_bcs,
                neumann_bcs=self.neumann_bcs,
                body_force=None,
                constraints=self._user_constraints or None,
                contributions=self._base_contributions,
                enforce_hanging_constraints=self._enforce_hanging_constraints,
            )
        prob.body_force = self.body_force
        return prob

    def _transfer_warm_u_for_xfem(
        self, old_space: Any, new_space: Any, u_old: jax.Array
    ) -> jax.Array:
        """Map previous solution vector onto ``new_space`` DOFs for solver warm-starting."""
        n_std = int(new_space.n_std_dofs)
        u_comp = int(new_space.n_components)
        std_part = jnp.asarray(u_old[:n_std], dtype=jnp.float64)
        if int(new_space.n_enr_dofs) == 0:
            return std_part

        enr_part = np.zeros((int(new_space.n_enr_dofs),), dtype=np.float64)
        if hasattr(old_space, "enrichment_records") and int(old_space.n_enr_dofs) > 0:
            u_old_np = np.asarray(u_old, dtype=np.float64)
            old_enrs = old_space.enrichments
            old_rec_map: dict[tuple[int, int, int, int], int] = {
                (id(old_enrs[r.enrichment_index]), r.mode_index, r.node_id, r.element_id): r.dof_offset
                for r in old_space.enrichment_records
            }
            old_slot_map: dict[tuple[int, int, int, int], int] = {
                (r.enrichment_index, r.mode_index, r.node_id, r.element_id): r.dof_offset
                for r in old_space.enrichment_records
            }
            new_enrs = new_space.enrichments
            for r_new in new_space.enrichment_records:
                key = (
                    id(new_enrs[r_new.enrichment_index]),
                    r_new.mode_index,
                    r_new.node_id,
                    r_new.element_id,
                )
                old_off = old_rec_map.get(key)
                if (
                    old_off is None
                    and r_new.enrichment_index < len(old_enrs)
                    and type(old_enrs[r_new.enrichment_index])
                    is type(new_enrs[r_new.enrichment_index])
                ):
                    old_off = old_slot_map.get(
                        (
                            r_new.enrichment_index,
                            r_new.mode_index,
                            r_new.node_id,
                            r_new.element_id,
                        )
                    )
                if old_off is not None:
                    rel_new = r_new.dof_offset - n_std
                    enr_part[rel_new : rel_new + u_comp] = u_old_np[old_off : old_off + u_comp]
        return jnp.concatenate([std_part, jnp.asarray(enr_part, dtype=jnp.float64)], axis=0)

    def enrich(
        self,
        enrichments: XFEMEnrichment | Sequence[XFEMEnrichment],
        *,
        physics: PhysicsModel | None = None,
        dirichlet_bcs: Sequence[DirichletBC] | None = None,
        neumann_bcs: Sequence[NeumannBC] | None = None,
        body_force: Any = None,
        interface_contributions: Sequence[Any] | None = None,
        cut_quadrature_degree: int | Mapping[Any, int] | None = None,
        n_subrefinements: int | None = None,
        level_set: LevelSetGeometry | None = None,
        append: bool = False,
    ) -> IncrementalProblem:
        """Transition to or update an ``XFEMSpace`` recomputing only dirty/cut elements."""
        from ..amr.transfer import transfer_xfem_state
        from ..xfem.enrichment import XFEMEnrichment as _XFEMEnrichment
        from ..xfem.interface import BimaterialPhysics as _BimaterialPhysics
        from ..xfem.space import XFEMSpace as _XFEMSpace

        enr_in = (
            (enrichments,)
            if isinstance(enrichments, _XFEMEnrichment)
            else tuple(enrichments)
        )
        enr_full = (*self._enrichments, *enr_in) if (append and self._enrichments) else enr_in

        old_space = self._space
        old_problem = self._problem
        old_state = self._state
        old_contrib_states = self._contrib_states
        prev_xfem = old_space if isinstance(old_space, _XFEMSpace) else None
        qdeg_eff = (
            cut_quadrature_degree
            if cut_quadrature_degree is not None
            else self._quadrature_degree
        )
        new_xfem, n_geom = _build_xfem_space_incremental(
            self.base_space,
            enr_full,
            level_set=level_set,
            quadrature_degree=qdeg_eff,
            n_subrefinements=n_subrefinements,
            enforce_hanging_constraints=self._enforce_hanging_constraints,
            hierarchy=self._hierarchy,
            prev_xfem_space=prev_xfem,
        )

        old_physics = self.physics
        if physics is not None and physics is not self.physics:
            self.physics = physics
        if dirichlet_bcs is not None:
            self.dirichlet_bcs = tuple(dirichlet_bcs)
        if neumann_bcs is not None:
            self.neumann_bcs = tuple(neumann_bcs)
        if body_force is not None:
            if body_force is not self.body_force:
                self._cached_body_fe = None
                self._cached_body_global = None
                self._cached_body_space = None
                self._body_cell_map = {}
            self.body_force = body_force

        self._enrichments = enr_full
        self._cut_quadrature_degree = cut_quadrature_degree
        self._n_subrefinements = n_subrefinements
        if interface_contributions is not None:
            if_tup = tuple(interface_contributions)
            if append and self._raw_interface_contributions and len(if_tup) > 0:
                self._raw_interface_contributions = (
                    *self._raw_interface_contributions,
                    *if_tup,
                )
            else:
                self._raw_interface_contributions = if_tup
        self._space = new_xfem
        self._pending_geom_evals += int(n_geom)

        # Update body load element reuse map for untouched elements.
        if self._body_cell_map and self._cached_body_space is not None:
            next_body_map: dict[int, int] = {}
            for g_e in range(new_xfem.n_elements):
                b_anc = self._body_cell_map.get(g_e)
                if b_anc is None:
                    continue
                if _elem_xfem_signature(new_xfem, g_e) == _elem_xfem_signature(
                    self._cached_body_space, b_anc
                ):
                    next_body_map[g_e] = b_anc
            self._body_cell_map = next_body_map

        # Update anchor element reuse map for untouched elements.
        if self._cell_map_from_anchor and self._last_solution is not None:
            anchor_sp = (
                self._anchor.space if self._anchor is not None else self._last_solution.space
            )
            phys_same = _physics_signature(self.physics) == _physics_signature(old_physics)
            bimat_match_neg = (
                isinstance(self.physics, _BimaterialPhysics)
                and self.physics.physics_neg is old_physics
            )
            bimat_match_pos = (
                isinstance(self.physics, _BimaterialPhysics)
                and self.physics.physics_pos is old_physics
            )
            next_map: dict[int, int] = {}
            for g_e in range(new_xfem.n_elements):
                anc_e = self._cell_map_from_anchor.get(g_e)
                if anc_e is None:
                    continue
                if _elem_xfem_signature(new_xfem, g_e) != _elem_xfem_signature(anchor_sp, anc_e):
                    continue
                if phys_same:
                    next_map[g_e] = anc_e
                elif isinstance(self.physics, _BimaterialPhysics) and new_xfem.classifications:
                    st_e = int(new_xfem.classifications[0].cell_status[g_e])
                    if (st_e < 0 and bimat_match_neg) or (st_e > 0 and bimat_match_pos):
                        next_map[g_e] = anc_e
            self._cell_map_from_anchor = next_map
            if not phys_same and not (bimat_match_neg or bimat_match_pos):
                self._anchor = None

        if self._warm_u is not None:
            self._warm_u = self._transfer_warm_u_for_xfem(old_space, new_xfem, self._warm_u)

        self._problem = self._build_problem_lazy_body()
        st_src, eff_params, can_proj = _prepare_bulk_state_for_physics_transition(
            old_state, self._last_params, old_space, old_physics, self.physics
        )
        self._last_params = eff_params
        if not self.physics.is_stateful:
            self._state = None
        elif can_proj and st_src is not None:
            self._state = transfer_xfem_state(
                st_src,
                old_space,
                new_xfem,
                self.physics,
                params=self._last_params,
            )
        else:
            self._state = self._problem.init_state()
        self._contrib_states = _project_problem_contrib_states(
            old_problem,
            old_contrib_states,
            self._problem,
            delta=None,
            old_contrib_params=self._last_contrib_params,
        )
        n_tot = new_xfem.n_elements
        n_reu = len(self._cell_map_from_anchor) if self._last_solution is not None else 0
        self._last_stats = ReuseStats(
            total_elements=n_tot,
            recomputed_elements=n_tot - n_reu,
            reused_elements=n_reu,
            geometry_evaluations=self._pending_geom_evals,
            stiffness_evaluations=0,
            residual_evaluations=0,
        )
        return self

    def enrich_elements(
        self,
        element_indices: Sequence[int] | np.ndarray,
        fn: Callable[[jax.Array], jax.Array],
        *,
        grad_fn: Callable[[jax.Array], jax.Array] | None = None,
        cell_local: bool = True,
        multiply_by_bubble: bool = True,
        support_tol: float = 0.0,
        append: bool = False,
        **enrich_kwargs: Any,
    ) -> IncrementalProblem:
        """Enrich specified ``element_indices`` with a custom localized function ``fn``."""
        from ..xfem.enrichment import CustomEnrichment

        custom_enr = CustomEnrichment(
            fn,
            grad_fn=grad_fn,
            elements=element_indices,
            cell_local=cell_local,
            multiply_by_bubble=multiply_by_bubble,
            support_tol=support_tol,
        )
        return self.enrich(custom_enr, append=append, **enrich_kwargs)

    def update_enrichment(
        self,
        enrichments: XFEMEnrichment | Sequence[XFEMEnrichment],
        **enrich_kwargs: Any,
    ) -> IncrementalProblem:
        """Replace active XFEM enrichments and incrementally update changed elements."""
        return self.enrich(enrichments, append=False, **enrich_kwargs)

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
        dirichlet_bcs_fn: Callable[[Mesh], Sequence[DirichletBC]] | None = None,
        neumann_bcs_fn: Callable[[Mesh], Sequence[NeumannBC]] | None = None,
    ) -> AdaptationResult:
        """Execute $h$-, $p$-, or $hp$-adaptation reusing unchanged element infrastructure."""
        from ..amr.hierarchy import AdaptiveMesh as _AdaptiveMesh
        from ..amr.transfer import transfer_solution, transfer_state

        if self._hierarchy is None:
            self._hierarchy = _AdaptiveMesh(self.mesh)
        old_mesh = self.mesh
        old_space = self._space
        old_base_space = self.base_space
        old_physics = self.physics
        old_problem = self._problem
        old_state = self._state
        old_contrib_states = self._contrib_states

        delta = self._hierarchy.adapt(
            refine_cells=refine_cells,
            coarsen_cells=coarsen_cells,
            p_changes=p_changes,
            balance=balance,
            max_level=max_level,
            min_degree=min_degree,
            max_degree=max_degree,
            coarsen_mode=coarsen_mode,
        )
        self._last_adaptation = delta
        if not delta.has_topology_or_degree_change and delta.mesh is old_mesh:
            return delta

        new_mesh = delta.mesh
        new_base_sp, ver_old, ver_new, n_geom_base = _build_function_space_incremental(
            old_base_space,
            new_mesh,
            delta.kept_old_cell_idx,
            delta.kept_new_cell_idx,
            quadrature_degree=self._quadrature_degree,
            enforce_hanging_constraints=self._enforce_hanging_constraints,
            hierarchy=self._hierarchy,
        )

        if isinstance(self.physics, RegionPhysics):
            self.physics = RegionPhysics(new_mesh, self.physics.regions)

        eff_dir_fn = dirichlet_bcs_fn if dirichlet_bcs_fn is not None else self._dirichlet_bcs_fn
        if eff_dir_fn is not None:
            self._dirichlet_bcs_fn = eff_dir_fn
            self.dirichlet_bcs = tuple(eff_dir_fn(new_mesh))
        else:
            self.dirichlet_bcs = _remap_dirichlet_bcs_for_mesh(
                self.dirichlet_bcs, old_mesh, new_mesh
            )

        eff_neu_fn = neumann_bcs_fn if neumann_bcs_fn is not None else self._neumann_bcs_fn
        if eff_neu_fn is not None:
            self._neumann_bcs_fn = eff_neu_fn
            self.neumann_bcs = tuple(eff_neu_fn(new_mesh))
        else:
            self.neumann_bcs = _remap_neumann_bcs_for_mesh(
                self.neumann_bcs, old_mesh, new_mesh
            )

        n_geom_xfem = 0
        if self._enrichments:
            new_sp, n_geom_xfem = _build_xfem_space_incremental(
                new_base_sp,
                self._enrichments,
                quadrature_degree=(
                    self._cut_quadrature_degree
                    if self._cut_quadrature_degree is not None
                    else self._quadrature_degree
                ),
                n_subrefinements=self._n_subrefinements,
                enforce_hanging_constraints=self._enforce_hanging_constraints,
                hierarchy=self._hierarchy,
            )
            self._space = new_sp
        else:
            self._space = new_base_sp

        self._pending_geom_evals += int(n_geom_base + n_geom_xfem)

        if self._body_cell_map and self._cached_body_space is not None:
            next_body_map: dict[int, int] = {}
            for o_c, n_c in zip(ver_old.tolist(), ver_new.tolist()):
                b_anc = self._body_cell_map.get(int(o_c))
                if b_anc is None:
                    continue
                if _elem_xfem_signature(self._space, int(n_c)) == _elem_xfem_signature(
                    self._cached_body_space, b_anc
                ):
                    next_body_map[int(n_c)] = b_anc
            self._body_cell_map = next_body_map

        if self._cell_map_from_anchor and self._last_solution is not None:
            anchor_sp = (
                self._anchor.space if self._anchor is not None else self._last_solution.space
            )
            next_map: dict[int, int] = {}
            for o_c, n_c in zip(ver_old.tolist(), ver_new.tolist()):
                anc_e = self._cell_map_from_anchor.get(int(o_c))
                if anc_e is None:
                    continue
                if _elem_xfem_signature(self._space, int(n_c)) == _elem_xfem_signature(
                    anchor_sp, anc_e
                ):
                    next_map[int(n_c)] = anc_e
            self._cell_map_from_anchor = next_map

        self._problem = self._build_problem_lazy_body()
        st_src, eff_params, can_proj = _prepare_bulk_state_for_physics_transition(
            old_state, self._last_params, old_space, old_physics, self.physics
        )
        self._last_params = eff_params
        if not self.physics.is_stateful:
            self._state = None
        elif can_proj and st_src is not None:
            self._state = transfer_state(
                st_src,
                old_space,
                self._space,
                self.physics,
                delta,
                params=self._last_params,
            )
        else:
            self._state = self._problem.init_state()
        self._contrib_states = _project_problem_contrib_states(
            old_problem,
            old_contrib_states,
            self._problem,
            delta=delta,
            old_contrib_params=self._last_contrib_params,
        )
        if self._warm_u is not None:
            u_old_std = self._warm_u[: old_base_space.n_dofs]
            u_new_std = transfer_solution(
                u_old_std,
                old_base_space,
                new_base_sp,
                delta,
                constraints=(
                    None if self._enrichments else self._problem.constraint_system
                ),
            )
            if self._enrichments:
                enr_zeros = jnp.zeros((int(self._space.n_enr_dofs),), dtype=jnp.float64)
                self._warm_u = jnp.concatenate([u_new_std, enr_zeros], axis=0)
            else:
                self._warm_u = u_new_std

        n_tot = int(self._space.n_elements)
        n_reu = len(self._cell_map_from_anchor) if self._last_solution is not None else 0
        self._last_stats = ReuseStats(
            total_elements=n_tot,
            recomputed_elements=n_tot - n_reu,
            reused_elements=n_reu,
            geometry_evaluations=self._pending_geom_evals,
            stiffness_evaluations=0,
            residual_evaluations=0,
        )
        return delta

    def update_bcs(
        self,
        dirichlet_bcs: Sequence[DirichletBC] | None = None,
        neumann_bcs: Sequence[NeumannBC] | None = None,
        *,
        body_force: Any = None,
        constraints: Sequence[MultiPointConstraint | PeriodicBC] | None = None,
    ) -> None:
        """Update boundary conditions, body force, or user constraints in-place."""
        if dirichlet_bcs is not None:
            self.dirichlet_bcs = tuple(dirichlet_bcs)
        if neumann_bcs is not None:
            self.neumann_bcs = tuple(neumann_bcs)
        if body_force is not None:
            if body_force is not self.body_force:
                self._cached_body_fe = None
                self._cached_body_global = None
                self._cached_body_space = None
                self._body_cell_map = {}
            self.body_force = body_force
        if constraints is not None:
            hang_set = set(getattr(self._space, "hanging_constraints", ()))
            self._user_constraints = tuple(
                c
                for c in constraints
                if not (isinstance(c, MultiPointConstraint) and c in hang_set)
            )
        self._problem = self._build_problem_lazy_body()

    def _compute_incremental_body_load(
        self,
        cell_map: Mapping[int, int] | None = None,
    ) -> tuple[tuple[jax.Array, ...], jax.Array]:
        """Assemble or incrementally update per-element and global volumetric body loads."""
        del cell_map
        if (
            self._cached_body_fe is not None
            and self._cached_body_global is not None
            and self._cached_body_space is self._space
            and self.body_force is self._cached_body_fn
        ):
            return self._cached_body_fe, self._cached_body_global

        u_comp = int(self._space.n_components)
        b_map = self._body_cell_map
        can_reuse = (
            self._cached_body_fe is not None
            and self._cached_body_space is not None
            and self.body_force is self._cached_body_fn
            and bool(b_map)
        )
        old_b_of: np.ndarray | None = None
        old_loc_of: np.ndarray | None = None
        if can_reuse:
            old_b_of, old_loc_of = _build_global_cell_locator(self._cached_body_space)

        new_fe_list: list[jax.Array] = []
        f_global = jnp.zeros((int(self._space.n_dofs),), dtype=jnp.float64)

        for b_idx, batch in enumerate(self._space.batches):
            n_eb = int(batch.n_elements)
            n_edofs = int(batch.n_assembled_local_shape_functions) * u_comp
            if self.body_force is None or n_eb == 0:
                fe_b = jnp.zeros((n_eb, n_edofs), dtype=jnp.float64)
                new_fe_list.append(fe_b)
                continue

            g_cells = _batch_global_cell_indices(batch)
            if can_reuse and old_b_of is not None and old_loc_of is not None:
                assert self._cached_body_fe is not None
                kept_loc_list: list[int] = []
                dirty_loc_list: list[int] = []
                old_src_pairs: list[tuple[int, int]] = []
                for loc_i, g_c in enumerate(g_cells.tolist()):
                    anc_c = b_map.get(int(g_c))
                    if anc_c is not None and 0 <= anc_c < old_b_of.shape[0]:
                        ob_i = int(old_b_of[anc_c])
                        ol_i = int(old_loc_of[anc_c])
                        if int(self._cached_body_fe[ob_i].shape[1]) == n_edofs:
                            kept_loc_list.append(loc_i)
                            old_src_pairs.append((ob_i, ol_i))
                            continue
                    dirty_loc_list.append(loc_i)

                dirty_loc = np.asarray(dirty_loc_list, dtype=np.int32)
                fe_dirty = _assemble_subset_body_load(
                    self._space, batch, b_idx, self.body_force, dirty_loc
                )
                if len(kept_loc_list) == 0:
                    fe_b = fe_dirty
                else:
                    fe_b = jnp.zeros((n_eb, n_edofs), dtype=jnp.float64)
                    if dirty_loc.size > 0:
                        fe_b = fe_b.at[jnp.asarray(dirty_loc, dtype=jnp.int32)].set(fe_dirty)
                    # Group kept elements by old batch index for vectorized gather.
                    by_ob: dict[int, tuple[list[int], list[int]]] = {}
                    for k_loc, (ob_i, ol_i) in zip(kept_loc_list, old_src_pairs):
                        pair = by_ob.setdefault(ob_i, ([], []))
                        pair[0].append(k_loc)
                        pair[1].append(ol_i)
                    for ob_i, (dst_locs, src_locs) in by_ob.items():
                        fe_b = fe_b.at[jnp.asarray(dst_locs, dtype=jnp.int32)].set(
                            self._cached_body_fe[ob_i][jnp.asarray(src_locs, dtype=jnp.int32)]
                        )
            else:
                all_loc = np.arange(n_eb, dtype=np.int32)
                fe_b = _assemble_subset_body_load(
                    self._space, batch, b_idx, self.body_force, all_loc
                )

            new_fe_list.append(fe_b)
            f_global = f_global.at[batch.elem_dofs].add(fe_b)

        new_fe_tup = tuple(new_fe_list)
        self._cached_body_fe = new_fe_tup
        self._cached_body_global = f_global
        self._cached_body_space = self._space
        self._cached_body_fn = self.body_force
        self._body_cell_map = {i: i for i in range(int(self._space.n_elements))}
        return new_fe_tup, f_global

    @staticmethod
    def _resolve_bijective_csr_kept_map(
        old_space: Any,
        new_space: Any,
        cell_map: Mapping[int, int],
    ) -> tuple[set[int], set[int], np.ndarray, np.ndarray]:
        """Extract 1-to-1 bijective DOF map and kept cell sets for ``IncrementalCSRPlan``."""
        n_old = int(old_space.n_dofs)
        n_new = int(new_space.n_dofs)
        old_to_new = np.full((n_old,), -1, dtype=np.int32)
        new_to_old = np.full((n_new,), -1, dtype=np.int32)

        old_b_of, old_loc_of = _build_global_cell_locator(old_space)
        new_b_of, new_loc_of = _build_global_cell_locator(new_space)

        kept_old_cells: set[int] = set()
        kept_new_cells: set[int] = set()

        for new_c, old_c in sorted(cell_map.items()):
            o_edofs = old_space.batches[int(old_b_of[old_c])].elem_dofs_np[int(old_loc_of[old_c])]
            n_edofs = new_space.batches[int(new_b_of[new_c])].elem_dofs_np[int(new_loc_of[new_c])]
            if o_edofs.shape != n_edofs.shape:
                continue
            cur_otn = old_to_new[o_edofs]
            cur_nto = new_to_old[n_edofs]
            if np.any((cur_otn >= 0) & (cur_otn != n_edofs)):
                continue
            if np.any((cur_nto >= 0) & (cur_nto != o_edofs)):
                continue
            old_to_new[o_edofs] = n_edofs
            new_to_old[n_edofs] = o_edofs
            kept_old_cells.add(int(old_c))
            kept_new_cells.add(int(new_c))

        # On identical underlying meshes (XFEM enrichment), preserve all unmapped standard DOFs.
        if old_space.mesh is new_space.mesh:
            n_std = int(new_space.mesh.n_vertices) * int(new_space.n_components)
            std_idx = np.arange(min(n_std, n_old, n_new), dtype=np.int32)
            free_both = (old_to_new[std_idx] < 0) & (new_to_old[std_idx] < 0)
            unmapped_std = std_idx[free_both]
            if unmapped_std.size > 0:
                old_to_new[unmapped_std] = unmapped_std
                new_to_old[unmapped_std] = unmapped_std

        ko = np.flatnonzero(old_to_new >= 0).astype(np.int32)
        kn = old_to_new[ko].astype(np.int32)
        return kept_old_cells, kept_new_cells, ko, kn

    def _resolve_bound_contrib_params(
        self, p: Any, contrib_params: Sequence[Any] | None
    ) -> tuple[Any, ...]:
        cp = self._problem._resolve_contrib_params(contrib_params)
        if hasattr(self._problem, "_bind_runtime_physics_to_contrib_params"):
            cp = self._problem._bind_runtime_physics_to_contrib_params(p, cp)
        return cp

    def _linear_contrib_r0(self, cp: tuple[Any, ...]) -> jax.Array | None:
        if not (
            self._problem.effective_is_linear
            and not self._problem.effective_is_stateful
            and self._problem.contributions
        ):
            return None
        if hasattr(self._problem, "_eval_linear_contrib_zero_residual"):
            return self._problem._eval_linear_contrib_zero_residual(cp)
        if hasattr(self._problem, "_linear_contrib_zero_residual"):
            return self._problem._linear_contrib_zero_residual()
        return None

    def _assemble_or_update_linear_csr(
        self,
        p: Any,
        cp: tuple[Any, ...],
    ) -> tuple[
        CSRMatrix,
        SparsityPattern,
        tuple[jax.Array, ...],
        tuple[jax.Array, ...],
        int,
        int,
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Incrementally update (or initially assemble) unconstrained ``K_raw``."""
        from .sparse import assemble_csr_data
        from ..xfem.interface import BimaterialPhysics as _BimaterialPhysics

        new_pattern = self._problem.sparsity_pattern
        n_elem_tot = int(self._space.n_elements)
        n_dofs_new = int(self._space.n_dofs)

        anchor = self._anchor
        phys_ok = False
        params_ok = False
        if anchor is not None:
            if _physics_signature(self.physics) == anchor.physics_sig:
                phys_ok = True
                params_ok = _pytrees_equal(p, anchor.params)
            elif isinstance(self.physics, _BimaterialPhysics) and bool(self._cell_map_from_anchor):
                p_neg, p_pos = self.physics._unpack_params(p)
                if _physics_signature(self.physics.physics_neg) == anchor.physics_sig:
                    phys_ok = True
                    params_ok = _pytrees_equal(p_neg, anchor.params)
                elif _physics_signature(self.physics.physics_pos) == anchor.physics_sig:
                    phys_ok = True
                    params_ok = _pytrees_equal(p_pos, anchor.params)
        can_inc = (
            anchor is not None
            and phys_ok
            and params_ok
            and bool(self._cell_map_from_anchor)
        )

        if can_inc and anchor is not None:
            kept_old_c, kept_new_c, ko_dofs, kn_dofs = self._resolve_bijective_csr_kept_map(
                anchor.space, self._space, self._cell_map_from_anchor
            )
            old_b_of, old_loc_of = _build_global_cell_locator(anchor.space)

            new_batch_Ke: list[jax.Array] = []
            added_dofs_list: list[np.ndarray] = []
            added_Ke_list: list[jax.Array] = []
            stiff_evals = 0
            u_comp = int(self._space.n_components)

            for b_idx, batch in enumerate(self._space.batches):
                n_eb = int(batch.n_elements)
                n_edofs = int(batch.n_assembled_local_shape_functions) * u_comp
                g_cells = _batch_global_cell_indices(batch)
                kept_locs: list[int] = []
                dirty_locs: list[int] = []
                old_srcs: list[tuple[int, int]] = []

                for loc_i, g_c in enumerate(g_cells.tolist()):
                    if int(g_c) in kept_new_c:
                        anc_c = self._cell_map_from_anchor[int(g_c)]
                        kept_locs.append(loc_i)
                        old_srcs.append((int(old_b_of[anc_c]), int(old_loc_of[anc_c])))
                    else:
                        dirty_locs.append(loc_i)

                dirty_arr = np.asarray(dirty_locs, dtype=np.int32)
                Ke_dirty = _assemble_subset_element_stiffness(
                    self._space, batch, b_idx, self.physics, p, dirty_arr
                )
                stiff_evals += int(dirty_arr.size)
                if dirty_arr.size > 0:
                    added_dofs_list.append(batch.elem_dofs_np[dirty_arr])
                    added_Ke_list.append(Ke_dirty)

                if len(kept_locs) == 0:
                    Ke_b = Ke_dirty
                else:
                    Ke_b = jnp.zeros((n_eb, n_edofs, n_edofs), dtype=jnp.float64)
                    if dirty_arr.size > 0:
                        Ke_b = Ke_b.at[jnp.asarray(dirty_arr, dtype=jnp.int32)].set(Ke_dirty)
                    by_ob: dict[int, tuple[list[int], list[int]]] = {}
                    for k_loc, (ob_i, ol_i) in zip(kept_locs, old_srcs):
                        grp = by_ob.setdefault(ob_i, ([], []))
                        grp[0].append(k_loc)
                        grp[1].append(ol_i)
                    for ob_i, (dst_l, src_l) in by_ob.items():
                        Ke_b = Ke_b.at[jnp.asarray(dst_l, dtype=jnp.int32)].set(
                            anchor.batch_Ke[ob_i][jnp.asarray(src_l, dtype=jnp.int32)]
                        )
                new_batch_Ke.append(Ke_b)

            removed_dofs_list: list[np.ndarray] = []
            removed_Ke_list: list[jax.Array] = []
            for ob_idx, obatch in enumerate(anchor.space.batches):
                og_cells = _batch_global_cell_indices(obatch)
                rem_locs = [
                    loc_i
                    for loc_i, og_c in enumerate(og_cells.tolist())
                    if int(og_c) not in kept_old_c
                ]
                if rem_locs:
                    rem_arr = np.asarray(rem_locs, dtype=np.int32)
                    removed_dofs_list.append(obatch.elem_dofs_np[rem_arr])
                    removed_Ke_list.append(
                        anchor.batch_Ke[ob_idx][jnp.asarray(rem_arr, dtype=jnp.int32)]
                    )

            same_contribs = (
                self._problem.contributions == anchor.contributions
                and _pytrees_equal(cp, anchor.contrib_params)
                and anchor.space is self._space
            )
            if same_contribs:
                new_contrib_Ke = anchor.contrib_Ke
            else:
                for oc, o_ke in zip(anchor.contributions, anchor.contrib_Ke):
                    if oc.elem_dofs_np.size > 0:
                        removed_dofs_list.append(oc.elem_dofs_np)
                        removed_Ke_list.append(o_ke)
                new_c_list: list[jax.Array] = []
                for nc, cp_i in zip(self._problem.contributions, cp):
                    ke_c = nc.assemble_element_stiffness(None, cp_i, None)
                    new_c_list.append(ke_c)
                    if nc.elem_dofs_np.size > 0:
                        added_dofs_list.append(nc.elem_dofs_np)
                        added_Ke_list.append(ke_c)
                new_contrib_Ke = tuple(new_c_list)

            if not removed_dofs_list and not added_dofs_list and anchor.space is self._space:
                K_raw = anchor.K_raw
                raw_dirty = np.zeros((n_dofs_new,), dtype=bool)
            else:
                inc_plan: IncrementalCSRPlan = build_incremental_csr_plan(
                    anchor.sparsity,
                    new_pattern,
                    ko_dofs,
                    kn_dofs,
                    removed_dofs_list,
                    added_dofs_list,
                )
                K_raw = assemble_incremental_csr(
                    anchor.K_raw, removed_Ke_list, added_Ke_list, inc_plan
                )
                in_kn = np.zeros((n_dofs_new,), dtype=bool)
                if kn_dofs.size > 0:
                    in_kn[kn_dofs] = True
                raw_dirty = ~in_kn
                for ad in added_dofs_list:
                    raw_dirty[ad.ravel()] = True
                if ko_dofs.size > 0 and removed_dofs_list:
                    otn = np.full((int(anchor.space.n_dofs),), -1, dtype=np.int32)
                    otn[ko_dofs] = kn_dofs
                    for rd in removed_dofs_list:
                        mapped_rd = otn[rd.ravel()]
                        raw_dirty[mapped_rd[mapped_rd >= 0]] = True

            reused_cnt = len(kept_new_c)
            return (
                K_raw,
                new_pattern,
                tuple(new_batch_Ke),
                new_contrib_Ke,
                reused_cnt,
                n_elem_tot - reused_cnt,
                stiff_evals,
                ko_dofs,
                kn_dofs,
                raw_dirty,
            )

        # Full cold assembly (initial step 0 or full parameter replacement)
        cold_Ke: list[jax.Array] = []
        flat_parts: list[jax.Array] = []
        for b_idx, batch in enumerate(self._space.batches):
            all_loc = np.arange(batch.n_elements, dtype=np.int32)
            Ke_b = _assemble_subset_element_stiffness(
                self._space, batch, b_idx, self.physics, p, all_loc
            )
            cold_Ke.append(Ke_b)
            flat_parts.append(Ke_b.reshape(-1))
        cold_c_Ke: list[jax.Array] = []
        for nc, cp_i in zip(self._problem.contributions, cp):
            ke_c = nc.assemble_element_stiffness(None, cp_i, None)
            cold_c_Ke.append(ke_c)
            flat_parts.append(ke_c.reshape(-1))
        flat_all = (
            jnp.concatenate(flat_parts, axis=0)
            if flat_parts
            else jnp.zeros((0,), dtype=jnp.float64)
        )
        K_raw = assemble_csr_data(flat_all, new_pattern)
        empty_i32 = np.zeros((0,), dtype=np.int32)
        return (
            K_raw,
            new_pattern,
            tuple(cold_Ke),
            tuple(cold_c_Ke),
            0,
            n_elem_tot,
            n_elem_tot,
            empty_i32,
            empty_i32,
            np.ones((n_dofs_new,), dtype=bool),
        )

    def assemble_system(
        self,
        params: Any = None,
        u: jax.Array | None = None,
        *,
        state: Any = None,
        contrib_params: Sequence[Any] | None = None,
        contrib_states: Sequence[Any] | None = None,
    ) -> tuple[CSRMatrix, jax.Array]:
        """Assemble or incrementally update constrained system ``(K, rhs)``."""
        p = self.physics.default_params() if params is None else params
        cp = self._resolve_bound_contrib_params(p, contrib_params)
        _, f_body_global = self._compute_incremental_body_load(self._cell_map_from_anchor)
        base_ext = f_body_global + self._problem._neumann_load
        self._problem._external_load = base_ext

        if self._problem.effective_is_linear and not self._problem.effective_is_stateful:
            r0_c = self._linear_contrib_r0(cp)
            ext_load = base_ext - r0_c if r0_c is not None else base_ext
            K_raw, pattern, _, _, _, _, _, _, _, _ = self._assemble_or_update_linear_csr(p, cp)
            cs = self._problem.constraint_system
            if cs is not None:
                plan = self._problem._get_constraint_reduction_plan()
                K_red = cs.reduce_matrix_csr_jax(K_raw, plan)
                b_red = cs.restrict_residual(ext_load - K_raw.matvec(cs.g))
                return K_red, b_red
            mask = self._problem.compiled_dirichlet.constrained_mask
            g_full = self._problem.compiled_dirichlet.full_values
            K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
            rhs_free = (
                ext_load - K_raw.matvec(g_full)
                if self._problem._has_nonzero_dirichlet
                else ext_load
            )
            return K_bc, jnp.where(mask, g_full, rhs_free)

        st_eff = self._state if state is None else state
        cst_eff = (
            self._contrib_states
            if contrib_states is None
            else self._normalize_contrib_states_input(contrib_states)
        )
        return self._problem.assemble_system(
            params=p,
            u=u,
            state=st_eff,
            contrib_params=contrib_params,
            contrib_states=cst_eff,
        )

    def solve(
        self,
        config: SolverConfig | None = None,
        params: Any = None,
        *,
        u0: jax.Array | None = None,
        state: Any = None,
        contrib_params: Sequence[Any] | None = None,
        contrib_states: Sequence[Any] | None = None,
        load_scale: float | jax.Array = 1.0,
    ) -> Solution:
        """Solve the current problem, reusing unchanged element/CSR/preconditioner state."""
        from ..problem import Solution as _Solution, SolverConfig as _SolverConfig, _zero_reduced_linear_info

        cfg = _SolverConfig() if config is None else config
        p = self.physics.default_params() if params is None else params
        cp = self._resolve_bound_contrib_params(p, contrib_params)
        u0_eff = u0 if u0 is not None else self._warm_u

        batch_fe, f_body_global = self._compute_incremental_body_load(
            self._cell_map_from_anchor
        )
        base_ext = f_body_global + self._problem._neumann_load
        self._problem._external_load = base_ext

        n_tot = int(self._space.n_elements)
        geom_evals = int(self._pending_geom_evals)

        if (
            self._problem.effective_is_linear
            and not self._problem.effective_is_stateful
            and cfg.operator == "csr"
        ):
            (
                K_raw,
                pattern,
                batch_Ke,
                contrib_Ke,
                n_reused,
                n_recomp,
                stiff_evals,
                ko_dofs,
                kn_dofs,
                raw_dirty,
            ) = self._assemble_or_update_linear_csr(p, cp)

            scale_arr = jnp.asarray(load_scale, dtype=jnp.float64)
            ext_load = base_ext * scale_arr
            r0_c = self._linear_contrib_r0(cp)
            if r0_c is not None:
                ext_load = ext_load - r0_c
            sym = self._problem.effective_is_symmetric
            blk_sz = int(self._space.node_block_size)
            cs = self._problem.constraint_system

            raw_m = str(cfg.method).lower()
            safe_cfg = (
                LinearSolverConfig(
                    method="gmres",
                    preconditioner=cfg.preconditioner,
                    operator=cfg.operator,
                    rtol=cfg.rtol,
                    atol=cfg.atol,
                    max_iter=cfg.max_iter,
                    gmres_restart=cfg.gmres_restart,
                )
                if raw_m == "bicgstab"
                else cfg.to_linear_config()
            )
            n_sys = int(cs.n_reduced) if cs is not None else int(self._space.n_dofs)
            res_m, res_prec = resolve_solver_choices(
                n_dofs=max(n_sys, 1),
                config=safe_cfg,
                is_csr=True,
                symmetric=sym,
                block_size=(1 if cs is not None else blk_sz),
                has_diag=True,
                has_nodal_blocks=(cs is None and blk_sz > 1),
                reuse_operator=True,
                traced=False,
            )
            method = "bicgstab" if raw_m == "bicgstab" else res_m
            prec_name = (
                "block_jacobi"
                if (cfg.preconditioner == "block_jacobi" and blk_sz > 1)
                else res_prec
            )

            if cs is not None:
                g_eff = cs.g
                master_mask = _extract_master_dof_mask(
                    self._space, self._problem.constraints, cs=cs
                )
                if cs.n_reduced == 0:
                    u_sol = g_eff
                    info = _zero_reduced_linear_info()
                    prec_obj, n_reu_p, n_rec_p = None, 0, 0
                else:
                    red_plan: ConstraintReductionPlan = (
                        self._problem._get_constraint_reduction_plan()
                    )
                    K_red = cs.reduce_matrix_csr_jax(K_raw, red_plan)
                    b_red = cs.restrict_residual(ext_load - K_raw.matvec(g_eff))
                    x0_red = (
                        None
                        if (u0_eff is None or method == "direct")
                        else cs.reduce_initial_guess(u0_eff)
                    )
                    if method == "direct":
                        prec_obj, n_reu_p, n_rec_p = None, 0, 0
                    else:
                        prec_obj, n_reu_p, n_rec_p = _update_or_build_preconditioner(
                            prec_name,
                            K_red,
                            block_size=(blk_sz if prec_name == "block_jacobi" else 1),
                            diag_idx=red_plan.red_pattern.diag_idx,
                            rows=red_plan.red_pattern.rows,
                            constrained_mask=None,
                            cs_new=cs,
                            master_new_mask=master_mask,
                            problem_obj=self._problem,
                            anchor=self._anchor,
                            kept_old_dofs=ko_dofs,
                            kept_new_dofs=kn_dofs,
                            raw_dirty_new_mask=raw_dirty,
                        )
                    u_red, info = _solve_csr_linear_system(
                        K_red,
                        b_red,
                        prec_obj,
                        method,
                        prec_name,
                        safe_cfg,
                        symmetric=sym,
                        x0=x0_red,
                    )
                    u_sol = cs.prolongate(u_red, g=g_eff)
                prec_was_red = True
            else:
                mask = self._problem.compiled_dirichlet.constrained_mask
                g_full = self._problem.compiled_dirichlet.full_values
                master_mask = np.zeros((int(self._space.n_dofs),), dtype=bool)
                K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
                rhs_free = (
                    ext_load - K_raw.matvec(g_full)
                    if self._problem._has_nonzero_dirichlet
                    else ext_load
                )
                b_lift = jnp.where(mask, 0.0, rhs_free)
                x0_lift = (
                    None
                    if (u0_eff is None or method == "direct")
                    else jnp.where(mask, 0.0, u0_eff - g_full)
                )
                if method == "direct":
                    prec_obj, n_reu_p, n_rec_p = None, 0, 0
                else:
                    prec_obj, n_reu_p, n_rec_p = _update_or_build_preconditioner(
                        prec_name,
                        K_bc,
                        block_size=blk_sz,
                        diag_idx=pattern.diag_idx,
                        rows=pattern.rows,
                        constrained_mask=mask,
                        cs_new=None,
                        master_new_mask=master_mask,
                        problem_obj=self._problem,
                        anchor=self._anchor,
                        kept_old_dofs=ko_dofs,
                        kept_new_dofs=kn_dofs,
                        raw_dirty_new_mask=raw_dirty,
                    )
                du, info = _solve_csr_linear_system(
                    K_bc,
                    b_lift,
                    prec_obj,
                    method,
                    prec_name,
                    safe_cfg,
                    symmetric=sym,
                    x0=x0_lift,
                )
                u_sol = jnp.where(mask, g_full, du)
                prec_was_red = False

            sol = _Solution(
                u_flat=u_sol,
                space=self._space,
                physics=self.physics,
                params=p,
                residual_norm=jnp.asarray(info.residual_norm, dtype=jnp.float64),
                solver_info=info,
                contrib_params=cp,
            )
            self._anchor = _LinearCacheAnchor(
                space=self._space,
                physics_sig=_physics_signature(self.physics),
                params=p,
                body_force=self.body_force,
                contributions=self._problem.contributions,
                contrib_params=cp,
                batch_Ke=batch_Ke,
                batch_fe=batch_fe,
                contrib_Ke=contrib_Ke,
                sparsity=pattern,
                K_raw=K_raw,
                f_body_global=f_body_global,
                dirichlet_mask_np=np.asarray(
                    self._problem.compiled_dirichlet.constrained_mask, dtype=bool
                ),
                constraint_system=cs,
                master_dof_mask_np=master_mask,
                preconditioner=prec_obj if prec_obj is not None else (
                    None if self._anchor is None else None
                ),
                prec_name=prec_name,
                prec_was_reduced=prec_was_red,
            )
            self._cell_map_from_anchor = {i: i for i in range(n_tot)}
            self._pending_geom_evals = 0
            self._warm_u = u_sol
            self._last_params = params
            self._last_contrib_params = contrib_params
            self._last_solution = sol
            self._last_stats = ReuseStats(
                total_elements=n_tot,
                recomputed_elements=n_recomp,
                reused_elements=n_reused,
                geometry_evaluations=geom_evals,
                stiffness_evaluations=stiff_evals,
                residual_evaluations=0,
                reused_preconditioner_blocks=n_reu_p,
                recomputed_preconditioner_blocks=n_rec_p,
            )
            return sol

        # Matrix-free linear or nonlinear (Newton / Picard) solve with warm-started u0
        eff_cfg = (
            _SolverConfig(
                method="gmres",
                preconditioner=cfg.preconditioner,
                operator=cfg.operator,
                rtol=cfg.rtol,
                atol=cfg.atol,
                max_iter=cfg.max_iter,
                gmres_restart=cfg.gmres_restart,
                nonlinear_max_iter=cfg.nonlinear_max_iter,
                nonlinear_rtol=cfg.nonlinear_rtol,
                nonlinear_atol=cfg.nonlinear_atol,
                line_search=cfg.line_search,
                line_search_c=cfg.line_search_c,
                line_search_max_steps=cfg.line_search_max_steps,
                nonlinear_method=cfg.nonlinear_method,
                picard_relaxation=cfg.picard_relaxation,
                picard_backtracking=cfg.picard_backtracking,
                picard_backtracking_max_steps=cfg.picard_backtracking_max_steps,
            )
            if str(cfg.method).lower() == "bicgstab"
            else cfg
        )
        n_reused_mf = len(self._cell_map_from_anchor) if self._last_solution is not None else 0
        n_recomp_mf = n_tot - n_reused_mf
        st_eff = self._state if state is None else state
        cst_eff = (
            self._contrib_states
            if contrib_states is None
            else self._normalize_contrib_states_input(contrib_states)
        )
        sol = self._problem.solve(
            eff_cfg,
            params=p,
            u0=u0_eff,
            state=st_eff,
            contrib_params=contrib_params,
            contrib_states=cst_eff,
            load_scale=load_scale,
        )
        n_iters = int(np.asarray(sol.solver_info.iterations))
        is_lin = self._problem.effective_is_linear and not self._problem.effective_is_stateful
        self._anchor = None
        self._cell_map_from_anchor = {i: i for i in range(n_tot)}
        self._pending_geom_evals = 0
        self._warm_u = sol.u_flat
        self._state = sol.state
        self._contrib_states = sol.contrib_states
        self._last_params = params
        self._last_contrib_params = contrib_params
        self._last_solution = sol
        self._last_stats = ReuseStats(
            total_elements=n_tot,
            recomputed_elements=n_recomp_mf,
            reused_elements=n_reused_mf,
            geometry_evaluations=geom_evals,
            stiffness_evaluations=(0 if is_lin else max(n_iters, 1) * n_tot),
            residual_evaluations=(max(n_iters, 1) * n_tot if is_lin else (n_iters + 1) * n_tot),
            reused_preconditioner_blocks=0,
            recomputed_preconditioner_blocks=n_tot,
        )
        return sol
