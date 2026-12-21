"""Distributed hp-refinement, AMR estimators/marking/transfer, XFEM, and incremental reuse."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import dataclass
import math
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jetsci.distributed import (
    Communicator,
    DistributedAdditiveSchwarzPreconditioner,
    DistributedAssemblyPlan,
    DistributedBlockJacobiPreconditioner,
    DistributedCSRMatrix,
    DistributedIncrementalCSRPlan,
    DistributedJacobiPreconditioner,
    DistributedPETScLinearSolver,
    DistributedPETScNonlinearSolver,
    DistributedPartition,
    assemble_distributed_csr,
    assemble_distributed_incremental_csr,
    build_distributed_assembly_plan,
    build_distributed_incremental_csr_plan,
    build_distributed_jax_preconditioner,
    distributed_norm,
    halo_exchange_forward,
    halo_exchange_reverse_add,
    mpi_allreduce,
    solve_distributed_cg,
    solve_distributed_linear,
    solve_distributed_petsc_linear,
)
from jetsci.jax_linear import LinearSolveInfo, solve_batched_direct

from ..amr.estimators import (
    _CellFacetRec,
    _STATEFUL_FLUX_KEYS,
    _compute_element_diameters,
    _compute_subblock_div_sigma,
    _eval_single_model_flux_no_advance,
    _extract_interior_facet_pairs,
    _facet_geometry_np,
    _get_modal_transform,
    _get_ref_quad_to_nodal_projector,
    _has_quad_point_array_params,
    _inv_jacobian_np,
    _map_conforming_xi_f2,
    _resolve_batch_state,
    _slice_params_for_elements,
)
from ..amr.hierarchy import AdaptationResult, AdaptiveMesh, CoarsenMode
from ..amr.marking import MarkingStrategy, mark_elements, mark_hp_elements
from ..amr.transfer import (
    _build_cell_batch_index,
    _det_jacobian_np,
    _get_p_transfer_matrix,
    _get_ref_quad_projector,
    _invert_cell_xi,
)
from ..fem.assembly import (
    ElementContribution,
    _eval_body_force,
    assemble_external_load,
)
from ..fem.bcs import (
    DirichletBC,
    MultiPointConstraint,
    NeumannBC,
    PeriodicBC,
    _evaluate_bc_values_jax,
    _split_multi_block_neumann_value,
)
from ..fem.geometry import compute_facet_geometry_from_tabulated
from ..fem.hanging import _invert_edge_xi, _invert_face_xi
from ..fem.incremental import (
    ReuseStats,
    _assemble_subset_body_load,
    _assemble_subset_element_stiffness,
    _remap_dirichlet_bcs_for_mesh,
    _remap_neumann_bcs_for_mesh,
)
from ..fem.space import ElementBatch, FunctionSpace
from ..mesh.mesh import CellType, Mesh
from ..physics.base import PhysicsModel
from ..physics.regions import RegionPhysics
from ..problem import Solution
from ..reference.elements import get_reference_element
from ..reference.quadrature import make_quadrature
from ..xfem.enrichment import XFEMEnrichment
from ..xfem.levelset import LevelSetGeometry
from .assembly import (
    CompiledDistributedDirichletBC,
    CompiledDistributedNeumannBC,
    DistributedConstraintPlan,
    SubdomainRegionPhysics,
    adapt_contributions_for_subdomain,
    adapt_physics_for_subdomain,
    adapt_subdomain_params,
    assemble_distributed_external_load,
    assemble_distributed_interior_body_load,
    assemble_distributed_internal_residual,
    assemble_distributed_residual,
    build_subdomain_csr_plan,
    collect_contribution_extra_halo_vertices,
    compile_distributed_dirichlet_bcs,
    compile_distributed_neumann_bcs,
    resolve_subdomain_vertices,
    unwrap_subdomain_batch_pytree,
    unwrap_subdomain_body_force,
)
from .partition import (
    DomainDecomposition,
    PartitionMethod,
    SubdomainMesh,
    _allgather_pyobj,
    decompose_mesh,
    negotiate_subdomain_mesh,
    subdomains_from_cell_partition,
)
from .problem import (
    DistributedProblem,
    DistributedSolution,
    DistributedSolverConfig,
)
from .space import DistributedFunctionSpace


# ---------------------------------------------------------------------------
# 1. Distributed Error Estimators (Kelly, ZZ, & hp-Smoothness)
# ---------------------------------------------------------------------------


def _gather_local_cell_indicators(
    eta_local: jax.Array,
    space: DistributedFunctionSpace,
) -> jax.Array:
    """Allgather per-rank cell indicators ``(E_local,)`` into canonical ``(E_global,)``."""
    comm = space.comm
    sub = space.subdomain
    n_glob = int(sub.n_global_cells)
    eta_np = np.asarray(eta_local, dtype=np.float64).ravel()
    g_cids = sub.global_cell_ids.astype(np.int32)
    packets = _allgather_pyobj(comm, (g_cids, eta_np))
    out = np.zeros((n_glob,), dtype=np.float64)
    for cids_r, vals_r in packets:
        if cids_r.size > 0:
            out[cids_r] = vals_r
    return jnp.asarray(out, dtype=jnp.float64)


def _evaluate_dist_solution_batch_fluxes(
    sol: DistributedSolution,
    batch_fields: tuple[tuple[jax.Array, jax.Array, Any], ...],
) -> tuple[list[jax.Array | None], list[jax.Array]]:
    """Evaluate ``(val_flux, grad_flux)`` per local batch without advancing history state."""
    from ..xfem.interface import BimaterialPhysics

    ls = sol.space.local_space
    physics = sol.physics
    p_loc = adapt_subdomain_params(physics, sol.params, sol.space)
    n_batches = len(ls.batches)
    is_mixed = ls.is_mixed

    val_fluxes: list[jax.Array | None] = []
    grad_fluxes: list[jax.Array] = []
    for b_idx, (batch, (u_q, grad_u_q, geom)) in enumerate(zip(ls.batches, batch_fields)):
        n_q = int(geom.JxW.shape[1])
        if batch.n_elements == 0:
            val_fluxes.append(None)
            grad_fluxes.append(
                jnp.zeros((0, n_q, ls.n_components, ls.dim), dtype=jnp.float64)
            )
            continue

        c_ids_np = (
            batch.global_cell_indices
            if hasattr(batch, "global_cell_indices")
            else np.arange(
                batch.global_cell_offset,
                batch.global_cell_offset + batch.n_elements,
                dtype=np.int32,
            )
        )

        if isinstance(physics, RegionPhysics):
            p_map = physics._unpack_block_params(p_loc)
            gf_b = jnp.zeros(
                (batch.n_elements, n_q, ls.n_components, ls.dim), dtype=jnp.float64
            )
            vf_b: jax.Array | None = None
            for rb, loc_np, loc_jax in physics.blocks_for_batch(b_idx):
                if loc_np.size == 0:
                    continue
                rb_params = p_map[rb.key]
                if is_mixed and rb_params is not None and rb.n_elements != int(loc_np.shape[0]):
                    rb_pos = jnp.asarray(
                        np.searchsorted(rb.elem_idx_np, c_ids_np[loc_np]),
                        dtype=jnp.int32,
                    )
                    rb_params_b = _slice_params_for_elements(
                        rb.physics, rb_params, rb.n_elements, n_q, rb_pos
                    )
                else:
                    rb_params_b = rb_params
                st_rb = physics._unpack_batch_block_state(
                    sol.state, ls, b_idx, rb, int(loc_np.shape[0]), n_q
                )
                vf_r, gf_r = _eval_single_model_flux_no_advance(
                    rb.physics,
                    u_q[loc_jax],
                    grad_u_q[loc_jax],
                    geom.x_q[loc_jax],
                    rb_params_b,
                    st_rb,
                )
                gf_b = gf_b.at[loc_jax].set(gf_r)
                if vf_r is not None:
                    if vf_b is None:
                        vf_b = jnp.zeros((batch.n_elements, n_q, ls.n_components), dtype=jnp.float64)
                    vf_b = vf_b.at[loc_jax].set(vf_r)
            val_fluxes.append(vf_b)
            grad_fluxes.append(gf_b)
            continue

        st_b = _resolve_batch_state(sol.state, b_idx, n_batches, is_mixed)
        if isinstance(physics, BimaterialPhysics):
            p_neg, p_pos = physics._unpack_params(p_loc)
            if is_mixed and p_neg is not None:
                p_neg = _slice_params_for_elements(
                    physics.physics_neg,
                    p_neg,
                    ls.n_elements,
                    n_q,
                    jnp.asarray(c_ids_np, dtype=jnp.int32),
                )
            if is_mixed and p_pos is not None:
                p_pos = _slice_params_for_elements(
                    physics.physics_pos,
                    p_pos,
                    ls.n_elements,
                    n_q,
                    jnp.asarray(c_ids_np, dtype=jnp.int32),
                )
            st_neg, st_pos = physics._unpack_state(st_b, batch.n_elements, n_q)
            vf_neg, gf_neg = _eval_single_model_flux_no_advance(
                physics.physics_neg, u_q, grad_u_q, geom.x_q, p_neg, st_neg
            )
            vf_pos, gf_pos = _eval_single_model_flux_no_advance(
                physics.physics_pos, u_q, grad_u_q, geom.x_q, p_pos, st_pos
            )
            is_neg = physics.level_set.evaluate(geom.x_q) < 0.0
            gf_b = jnp.where(is_neg[:, :, None, None], gf_neg, gf_pos)
            if vf_neg is None and vf_pos is None:
                vf_b = None
            else:
                z = jnp.zeros_like(u_q)
                vf_b = jnp.where(
                    is_neg[:, :, None],
                    z if vf_neg is None else vf_neg,
                    z if vf_pos is None else vf_pos,
                )
            val_fluxes.append(vf_b)
            grad_fluxes.append(gf_b)
            continue

        p_b = (
            _slice_params_for_elements(
                physics,
                p_loc,
                ls.n_elements,
                n_q,
                jnp.asarray(c_ids_np, dtype=jnp.int32),
            )
            if (is_mixed and p_loc is not None)
            else p_loc
        )
        vf_b, gf_b = _eval_single_model_flux_no_advance(
            physics, u_q, grad_u_q, geom.x_q, p_b, st_b
        )
        val_fluxes.append(vf_b)
        grad_fluxes.append(gf_b)
    return val_fluxes, grad_fluxes


def _project_vol_flux_to_std_nodes_jax(
    batch: Any,
    geom: Any,
    grad_flux_sub: jax.Array,
    elem_idx_jax: jax.Array | None = None,
) -> jax.Array:
    """Project ``(M, Q_vol, U, D)`` onto standard Lagrange nodes ``(M, N_std, U, D)``."""
    m = int(grad_flux_sub.shape[0])
    n_q = int(grad_flux_sub.shape[1])
    u_comp = int(grad_flux_sub.shape[2])
    dim = int(grad_flux_sub.shape[3])
    n_std = int(batch.element.n_nodes)
    if m == 0:
        return jnp.zeros((0, n_std, u_comp, dim), dtype=jnp.float64)

    if (
        not getattr(batch, "is_cut", False)
        and getattr(batch, "learned_quadrature", None) is None
    ):
        P_np = _get_ref_quad_to_nodal_projector(
            batch.cell_type, int(batch.degree), int(batch.quadrature.degree)
        )
        if int(P_np.shape[1]) == n_q:
            P_jax = jnp.asarray(P_np, dtype=jnp.float64)
            return jnp.einsum("nq,equd->enud", P_jax, grad_flux_sub)

    phi_raw = batch.phi_std if hasattr(batch, "phi_std") else geom.phi
    if phi_raw.ndim == 2:
        phi_e = jnp.broadcast_to(phi_raw[None, :, :n_std], (m, n_q, n_std))
    else:
        phi_sub = phi_raw if elem_idx_jax is None else phi_raw[elem_idx_jax]
        phi_e = phi_sub[:, :, :n_std]

    jxw_sub = geom.JxW if elem_idx_jax is None else geom.JxW[elem_idx_jax]
    w_e = jnp.maximum(jxw_sub, 0.0)
    G_raw = jnp.einsum("eqn,eq,eqk->enk", phi_e, w_e, phi_e)
    tr_scale = jnp.maximum(
        jnp.trace(G_raw, axis1=1, axis2=2) / float(max(n_std, 1)),
        1e-30,
    )
    reg = (
        (1e-12 * tr_scale)[:, None, None]
        * jnp.eye(n_std, dtype=jnp.float64)[None, :, :]
    )
    G_reg = G_raw + reg
    gf_flat = grad_flux_sub.reshape(m, n_q, u_comp * dim)
    rhs = jnp.einsum("eqn,eq,eqc->enc", phi_e, w_e, gf_flat)
    sol_flat = solve_batched_direct(G_reg, rhs)
    return sol_flat.reshape(m, n_std, u_comp, dim)


def _compute_dist_subblock_div_sigma(
    model: PhysicsModel,
    batch: Any,
    verts_eff: jax.Array,
    u_nodal: jax.Array,
    geom: Any,
    grad_flux_sub: jax.Array,
    params_sub: Any,
    elem_idx_jax: jax.Array | None,
    is_petrov_galerkin: bool,
) -> jax.Array:
    """Compute physical divergence ``(div grad_flux)[e, q, i]`` supporting cut/split batches."""
    n_sub = int(grad_flux_sub.shape[0])
    n_quad = int(grad_flux_sub.shape[1])
    u_comp = model.n_components
    if n_sub == 0:
        return jnp.zeros((0, n_quad, u_comp), dtype=jnp.float64)

    use_proj = (
        model.is_stateful
        or model.uses_element_kernel
        or is_petrov_galerkin
        or getattr(batch, "is_cut", False)
        or getattr(batch, "learned_quadrature", None) is not None
        or geom.inv_J is None
        or _has_quad_point_array_params(model, params_sub, n_sub, n_quad)
    )
    if use_proj:
        P_std_q = _get_ref_quad_to_nodal_projector(
            batch.cell_type, int(batch.degree), int(batch.quadrature.degree)
        ).shape[1]
        if (
            getattr(batch, "is_cut", False)
            or getattr(batch, "learned_quadrature", None) is not None
            or n_quad != int(P_std_q)
        ):
            sigma_nodal = _project_vol_flux_to_std_nodes_jax(
                batch, geom, grad_flux_sub, elem_idx_jax
            )
            n_std = int(batch.element.n_nodes)
            dphi_dx_sub = (
                geom.dphi_dx if elem_idx_jax is None else geom.dphi_dx[elem_idx_jax]
            )[:, :, :n_std, :]
            return jnp.einsum("eqnd,enud->equ", dphi_dx_sub, sigma_nodal)

    return _compute_subblock_div_sigma(
        model,
        batch,
        verts_eff,
        u_nodal,
        geom,
        grad_flux_sub,
        params_sub,
        elem_idx_jax,
        is_petrov_galerkin,
    )


def _eval_local_batch_flux_at_xi(
    sol: DistributedSolution,
    b_idx: int,
    batch: Any,
    verts_np: np.ndarray,
    u_nodal_np: np.ndarray,
    grad_flux_vol_b: jax.Array,
    elem_indices_np: np.ndarray,
    xi_cells_np: np.ndarray,
) -> jax.Array:
    """Evaluate constitutive flux ``(M, Q_f, U, D)`` at ``xi_cells_np`` on a local batch."""
    m, q_f, p_dim = xi_cells_np.shape
    ls = sol.space.local_space
    physics = sol.physics
    p_loc = adapt_subdomain_params(physics, sol.params, sol.space)
    u_comp = ls.n_components
    dim = ls.dim
    if m == 0:
        return jnp.zeros((0, q_f, u_comp, dim), dtype=jnp.float64)

    ref = batch.element
    xi_flat = xi_cells_np.reshape(m * q_f, p_dim)
    phi_flat, dphi_flat = ref.tabulate(xi_flat)
    n_loc = phi_flat.shape[1]
    phi_m_np = phi_flat.reshape(m, q_f, n_loc)
    dphi_m_np = dphi_flat.reshape(m, q_f, n_loc, p_dim)

    def _proj_sel_to_nodes_np(sel_np: np.ndarray) -> np.ndarray:
        sel_jax = jnp.asarray(sel_np, dtype=jnp.int32)
        gf_sub = jnp.asarray(grad_flux_vol_b, dtype=jnp.float64)[sel_jax]
        return np.asarray(
            _project_vol_flux_to_std_nodes_jax(batch, batch.geometry, gf_sub, sel_jax),
            dtype=np.float64,
        )

    use_proj = (
        physics.is_stateful
        or physics.uses_element_kernel
        or getattr(ls, "is_petrov_galerkin", False)
        or getattr(batch, "learned_quadrature", None) is not None
        or getattr(batch, "is_enriched", False)
        or getattr(batch, "is_cut", False)
    )
    if use_proj:
        sig_nod_np = _proj_sel_to_nodes_np(elem_indices_np)
        return jnp.asarray(
            np.einsum("mqn,mnud->mqud", phi_m_np, sig_nod_np), dtype=jnp.float64
        )

    cells_sel = batch.cells_np[elem_indices_np]
    x_e = verts_np[cells_sel]
    u_e = u_nodal_np[cells_sel]
    x_f_np = np.einsum("mqn,mnd->mqd", phi_m_np, x_e)
    u_f_np = np.einsum("mqn,mnu->mqu", phi_m_np, u_e)
    J_f_np = np.einsum("mnd,mqnp->mqpd", x_e, dphi_m_np)
    inv_J_f_np = _inv_jacobian_np(J_f_np, p_dim, dim)
    grad_u_f_np = np.einsum("mqnp,mnu,mqdp->mqud", dphi_m_np, u_e, inv_J_f_np)

    n_quad_vol = int(grad_flux_vol_b.shape[1])
    g_cells_np = (
        batch.global_cell_indices[elem_indices_np]
        if hasattr(batch, "global_cell_indices")
        else (elem_indices_np + batch.global_cell_offset)
    )

    if isinstance(physics, RegionPhysics):
        p_map = physics._unpack_block_params(p_loc)
        tags_np = np.asarray(ls.mesh.cell_tags, dtype=np.int32)
        facet_tags = tags_np[g_cells_np]
        out_np = np.zeros((m, q_f, u_comp, dim), dtype=np.float64)
        for rb in physics.blocks:
            hit_pos = np.flatnonzero(facet_tags == rb.tag)
            if hit_pos.size == 0:
                continue
            rb_params = p_map[rb.key]
            if _has_quad_point_array_params(
                rb.physics, rb_params, rb.n_elements, n_quad_vol
            ):
                sig_nod = _proj_sel_to_nodes_np(elem_indices_np[hit_pos])
                out_np[hit_pos] = np.einsum("mqn,mnud->mqud", phi_m_np[hit_pos], sig_nod)
            else:
                rb_pos = np.searchsorted(rb.elem_idx_np, g_cells_np[hit_pos])
                p_sub = _slice_params_for_elements(
                    rb.physics,
                    rb_params,
                    rb.n_elements,
                    n_quad_vol,
                    jnp.asarray(rb_pos, dtype=jnp.int32),
                )
                _, gf_hit = rb.physics.residual_integrand(
                    jnp.asarray(u_f_np[hit_pos], dtype=jnp.float64),
                    jnp.asarray(grad_u_f_np[hit_pos], dtype=jnp.float64),
                    jnp.asarray(x_f_np[hit_pos], dtype=jnp.float64),
                    p_sub,
                )
                out_np[hit_pos] = np.asarray(gf_hit, dtype=np.float64)
        return jnp.asarray(out_np, dtype=jnp.float64)

    n_total = ls.n_elements
    if _has_quad_point_array_params(physics, p_loc, n_total, n_quad_vol):
        sig_nod = _proj_sel_to_nodes_np(elem_indices_np)
        return jnp.asarray(
            np.einsum("mqn,mnud->mqud", phi_m_np, sig_nod), dtype=jnp.float64
        )

    p_sub = _slice_params_for_elements(
        physics, p_loc, n_total, n_quad_vol, jnp.asarray(g_cells_np, dtype=jnp.int32)
    )
    _, gf_out = physics.residual_integrand(
        jnp.asarray(u_f_np, dtype=jnp.float64),
        jnp.asarray(grad_u_f_np, dtype=jnp.float64),
        jnp.asarray(x_f_np, dtype=jnp.float64),
        p_sub,
    )
    return gf_out


@dataclass(frozen=True)
class _InterRankFacetDesc:
    rank: int
    loc_cell: int
    b_idx: int
    loc_e: int
    lf: int
    fct: CellType | None
    deg: int
    g_fnodes: tuple[int, ...]
    g_corners: tuple[int, ...]
    fcoords: np.ndarray
    cell_mid_1d: np.ndarray | None
    h_elem: float


def _match_inter_rank_cut_facets(
    all_descs: list[_InterRankFacetDesc],
    g_verts_coords: dict[int, np.ndarray],
    td: int,
) -> list[tuple[_InterRankFacetDesc, _InterRankFacetDesc, bool]]:
    """Deterministically pair inter-rank (and split non-conforming) facets across ``comm``."""
    buckets: dict[int, list[_InterRankFacetDesc]] = {}
    for d in all_descs:
        buckets.setdefault(len(d.g_corners), []).append(d)

    pairs: list[tuple[_InterRankFacetDesc, _InterRankFacetDesc, bool]] = []
    unmatched: dict[int, list[_InterRankFacetDesc]] = {}
    for n_fc, recs in buckets.items():
        by_skey: dict[tuple[int, ...], list[_InterRankFacetDesc]] = {}
        for r in recs:
            by_skey.setdefault(tuple(sorted(r.g_corners)), []).append(r)
        rem: list[_InterRankFacetDesc] = []
        for grp in by_skey.values():
            if len(grp) == 2:
                pairs.append((grp[0], grp[1], True))
            elif len(grp) == 1:
                rem.append(grp[0])
        if rem:
            unmatched[n_fc] = rem

    if td == 3 and 3 in unmatched and 4 in unmatched:
        tri_rem = unmatched[3]
        quad_rem = unmatched[4]
        tri_map = {tuple(sorted(tr.g_corners)): ti for ti, tr in enumerate(tri_rem)}
        tri_keep = np.ones((len(tri_rem),), dtype=bool)
        quad_keep = np.ones((len(quad_rem),), dtype=bool)
        for qi, qr in enumerate(quad_rem):
            c0, c1, c2, c3 = qr.g_corners
            for ka, kb in (((c0, c1, c2), (c0, c2, c3)), ((c0, c1, c3), (c1, c2, c3))):
                i1 = tri_map.get(tuple(sorted(ka)))
                i2 = tri_map.get(tuple(sorted(kb)))
                if i1 is not None and i2 is not None and tri_keep[i1] and tri_keep[i2]:
                    quad_keep[qi] = False
                    tri_keep[i1] = False
                    tri_keep[i2] = False
                    pairs.append((tri_rem[i1], qr, False))
                    pairs.append((tri_rem[i2], qr, False))
                    break
        unmatched[3] = [r for r, k in zip(tri_rem, tri_keep) if k]
        unmatched[4] = [r for r, k in zip(quad_rem, quad_keep) if k]

    if td == 2 and len(unmatched.get(2, ())) >= 3:
        rem2 = unmatched[2]
        n_r = len(rem2)
        keep2 = np.ones((n_r,), dtype=bool)
        edges_c = np.asarray([r.g_corners for r in rem2], dtype=np.int32)
        adj_from: dict[int, list[int]] = {}
        for idx_r in range(n_r):
            adj_from.setdefault(int(edges_c[idx_r, 0]), []).append(idx_r)
        vecs = np.asarray(
            [g_verts_coords[int(edges_c[i, 1])] - g_verts_coords[int(edges_c[i, 0])] for i in range(n_r)],
            dtype=np.float64,
        )
        lens_sq = np.sum(vecs * vecs, axis=1)
        tol = 1e-9
        for rc_raw in np.argsort(-lens_sq):
            rc = int(rc_raw)
            if not keep2[rc] or lens_sq[rc] <= 0.0:
                continue
            a, b = int(edges_c[rc, 0]), int(edges_c[rc, 1])
            if b not in adj_from:
                continue
            xa = g_verts_coords[a]
            u = vecs[rc]
            h_sq = float(lens_sq[rc])
            dist_tol_sq = (tol * math.sqrt(h_sq)) ** 2
            cur, s_cur = b, 1.0
            path: list[int] = []
            visited_v = {b}
            found = False
            while True:
                nxt_e, nxt_v, nxt_s = -1, -1, 0.0
                for er in adj_from.get(cur, ()):
                    if er == rc or not keep2[er]:
                        continue
                    cv = int(edges_c[er, 1])
                    if cv in visited_v:
                        continue
                    d = g_verts_coords[cv] - xa
                    s = float(np.dot(d, u)) / h_sq
                    if s < -tol or s >= s_cur - tol:
                        continue
                    perp = d - s * u
                    if float(np.dot(perp, perp)) <= dist_tol_sq:
                        nxt_e, nxt_v, nxt_s = er, cv, s
                        break
                if nxt_e < 0:
                    break
                path.append(nxt_e)
                if nxt_v == a and abs(nxt_s) <= tol and len(path) >= 2:
                    found = True
                    break
                visited_v.add(nxt_v)
                cur, s_cur = nxt_v, nxt_s
            if found:
                keep2[rc] = False
                for er in path:
                    keep2[er] = False
                    pairs.append((rem2[er], rem2[rc], False))
    elif td == 3:
        rem3d = unmatched.get(3, []) + unmatched.get(4, [])
        n_f = len(rem3d)
        if n_f >= 3:
            keep3 = np.ones((n_f,), dtype=bool)
            normals = np.zeros((n_f, 3), dtype=np.float64)
            areas = np.zeros((n_f,), dtype=np.float64)
            diams = np.zeros((n_f,), dtype=np.float64)
            centroids = np.zeros((n_f, 3), dtype=np.float64)
            vert_to_faces: dict[int, list[int]] = {}
            for fid, rec in enumerate(rem3d):
                c_tup = rec.g_corners
                for v in c_tup:
                    vert_to_faces.setdefault(v, []).append(fid)
                pts = np.asarray([g_verts_coords[v] for v in c_tup], dtype=np.float64)
                if len(c_tup) == 3:
                    e1, e2 = pts[1] - pts[0], pts[2] - pts[0]
                    w = np.cross(e1, e2)
                    area = 0.5 * float(np.linalg.norm(w))
                    diam = float(max(np.linalg.norm(e1), np.linalg.norm(e2), np.linalg.norm(pts[2] - pts[1])))
                else:
                    e01, e02, e03 = pts[1] - pts[0], pts[2] - pts[0], pts[3] - pts[0]
                    w1, w2 = np.cross(e01, e02), np.cross(e02, e03)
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
                area_c, hc = float(areas[fc]), float(diams[fc])
                c_corners = rem3d[fc].g_corners
                n_c = normals[fc]
                seeds = [
                    f
                    for f in vert_to_faces.get(c_corners[0], ())
                    if f != fc and keep3[f] and areas[f] < area_c * (1.0 - 1e-6)
                    and float(np.dot(normals[f], n_c)) <= -1.0 + 1e-5
                ]
                if not seeds:
                    continue
                pts_c = np.asarray([g_verts_coords[v] for v in c_corners], dtype=np.float64)
                x0_c = pts_c[0]
                nc_len = len(c_corners)
                inward = [
                    (pts_c[m_i], np.cross(n_c, pts_c[(m_i + 1) % nc_len] - pts_c[m_i]), float(np.linalg.norm(pts_c[(m_i + 1) % nc_len] - pts_c[m_i])))
                    for m_i in range(nc_len)
                ]

                def _inside(fid_cand: int) -> bool:
                    if abs(float(np.dot(centroids[fid_cand] - x0_c, n_c))) > tol3 * hc:
                        return False
                    cf = centroids[fid_cand]
                    for pm, in_n, eml in inward:
                        if float(np.dot(cf - pm, in_n)) <= 1e-7 * hc * eml:
                            return False
                    for vf in rem3d[fid_cand].g_corners:
                        pv = g_verts_coords[vf]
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
                visited = set(valid_seeds)
                queue = list(valid_seeds)
                while queue:
                    cur_f = queue.pop()
                    comp.append(cur_f)
                    for vf in rem3d[cur_f].g_corners:
                        for nb_f in vert_to_faces.get(vf, ()):
                            if (
                                nb_f == fc or nb_f in visited or not keep3[nb_f]
                                or areas[nb_f] >= area_c * (1.0 - 1e-6)
                                or float(np.dot(normals[nb_f], n_c)) > -1.0 + 1e-5
                            ):
                                continue
                            visited.add(nb_f)
                            if _inside(nb_f):
                                queue.append(nb_f)
                if len(comp) >= 2:
                    cov = {v for f in comp for v in rem3d[f].g_corners}
                    if all(cv in cov for cv in c_corners) and abs(float(np.sum(areas[comp])) - area_c) <= 1e-5 * area_c:
                        keep3[fc] = False
                        for f in comp:
                            keep3[f] = False
                            pairs.append((rem3d[f], rem3d[fc], False))
    return pairs


def distributed_kelly_error_estimator(
    sol: DistributedSolution,
    *,
    problem: DistributedProblem | None = None,
    body_force: Any = None,
    neumann_bcs: Sequence[NeumannBC] = (),
    dirichlet_bcs: Sequence[DirichletBC] = (),
    bcs_are_global: bool | None = None,
    include_interior_residual: bool | None = None,
    return_global: bool = False,
) -> jax.Array:
    """Compute distributed Kelly error indicators with exact inter-rank flux jump parity."""
    space = sol.space
    comm = space.comm
    rk = int(comm.rank)
    sub = space.subdomain
    ls = space.local_space

    raw_bf = body_force
    has_prob = problem is not None
    if problem is not None:
        if body_force is None:
            body_force = problem.body_force
        if len(neumann_bcs) == 0:
            neumann_bcs = problem.neumann_bcs
        if len(dirichlet_bcs) == 0:
            dirichlet_bcs = problem.dirichlet_bcs
        if bcs_are_global is None:
            bcs_are_global = problem._bcs_are_global
    if bcs_are_global is None:
        bcs_are_global = False

    loc_inc = (
        ((raw_bf is not None) or has_prob)
        if include_interior_residual is None
        else bool(include_interior_residual)
    )
    inc_res = any(bool(f) for f in _allgather_pyobj(comm, loc_inc))

    n_elem_loc = int(ls.n_elements)
    verts_eff = sol._effective_local_vertices()
    verts_np = np.asarray(verts_eff, dtype=np.float64)
    u_nodal, batch_fields = sol._quadrature_primary_fields_batches()
    u_nodal_np = np.asarray(u_nodal, dtype=np.float64)
    u_comp = space.n_components
    td = sub.mesh.topological_dim

    val_flux_list, grad_flux_list = _evaluate_dist_solution_batch_fluxes(sol, batch_fields)
    p_loc = adapt_subdomain_params(sol.physics, sol.params, space)
    bf_loc = unwrap_subdomain_body_force(body_force, space)

    h_elems = np.zeros((n_elem_loc,), dtype=np.float64)
    for batch in ls.batches:
        if batch.n_elements == 0:
            continue
        n_v = batch.cell_type.n_vertices
        c_coords = verts_np[batch.cells_np[:, :n_v]]
        diffs = c_coords[:, :, None, :] - c_coords[:, None, :, :]
        dists = np.sqrt(np.max(np.sum(diffs * diffs, axis=-1), axis=(1, 2)))
        c_ids = (
            batch.global_cell_indices
            if hasattr(batch, "global_cell_indices")
            else np.arange(batch.global_cell_offset, batch.global_cell_offset + batch.n_elements)
        )
        h_elems[c_ids] = dists

    eta_sq = jnp.zeros((n_elem_loc,), dtype=jnp.float64)

    # Part A: Element-interior strong residual
    if inc_res and n_elem_loc > 0:
        batches = ls.batches
        n_batches = len(batches)
        is_mixed = ls.is_mixed
        physics = sol.physics
        for b_idx, (batch, (_, _, geom)) in enumerate(zip(batches, batch_fields)):
            if batch.n_elements == 0:
                continue
            gf_b = grad_flux_list[b_idx]
            vf_b = val_flux_list[b_idx]
            n_q = int(geom.JxW.shape[1])
            c_ids_np = (
                batch.global_cell_indices
                if hasattr(batch, "global_cell_indices")
                else np.arange(
                    batch.global_cell_offset,
                    batch.global_cell_offset + batch.n_elements,
                    dtype=np.int32,
                )
            )
            if bf_loc is None:
                b_q = jnp.zeros((batch.n_elements, n_q, u_comp), dtype=jnp.float64)
            else:
                bf_b = (
                    bf_loc[b_idx]
                    if (
                        is_mixed
                        and not callable(bf_loc)
                        and isinstance(bf_loc, tuple)
                        and len(bf_loc) == n_batches
                        and any(isinstance(x, (jax.Array, np.ndarray)) for x in bf_loc)
                    )
                    else bf_loc
                )
                b_q = (
                    jnp.zeros((batch.n_elements, n_q, u_comp), dtype=jnp.float64)
                    if bf_b is None
                    else _eval_body_force(ls, bf_b, geom=geom)
                )

            is_pg_or_enr = bool(
                getattr(ls, "is_petrov_galerkin", False)
                or getattr(batch, "is_enriched", False)
                or getattr(batch, "is_cut", False)
            )
            if isinstance(physics, RegionPhysics):
                p_map = physics._unpack_block_params(p_loc)
                div_sig = jnp.zeros((batch.n_elements, n_q, u_comp), dtype=jnp.float64)
                for rb, loc_np, loc_jax in physics.blocks_for_batch(b_idx):
                    if loc_np.size == 0:
                        continue
                    rb_params = p_map[rb.key]
                    if is_mixed and rb_params is not None and rb.n_elements != int(loc_np.shape[0]):
                        rb_pos = jnp.asarray(
                            np.searchsorted(rb.elem_idx_np, c_ids_np[loc_np]), dtype=jnp.int32
                        )
                        rb_params_b = _slice_params_for_elements(
                            rb.physics, rb_params, rb.n_elements, n_q, rb_pos
                        )
                    else:
                        rb_params_b = rb_params
                    div_sub = _compute_dist_subblock_div_sigma(
                        rb.physics,
                        batch,
                        verts_eff,
                        u_nodal,
                        geom,
                        gf_b[loc_jax],
                        rb_params_b,
                        loc_jax,
                        is_pg_or_enr,
                    )
                    div_sig = div_sig.at[loc_jax].set(div_sub)
            else:
                params_b = (
                    _slice_params_for_elements(
                        physics, p_loc, n_elem_loc, n_q, jnp.asarray(c_ids_np, dtype=jnp.int32)
                    )
                    if (is_mixed and p_loc is not None)
                    else p_loc
                )
                div_sig = _compute_dist_subblock_div_sigma(
                    physics, batch, verts_eff, u_nodal, geom, gf_b, params_b, None, is_pg_or_enr
                )

            res_q = -div_sig - b_q + (0.0 if vf_b is None else vf_b)
            res_sq_e = jnp.sum(jnp.sum(res_q * res_q, axis=-1) * geom.JxW, axis=-1)
            h_b = jnp.asarray(h_elems[c_ids_np], dtype=jnp.float64)
            scale_int = (h_b / float(max(1, batch.degree))) ** 2
            eta_sq = eta_sq.at[jnp.asarray(c_ids_np, dtype=jnp.int32)].add(scale_int * res_sq_e)

    # Part B1: Intra-rank interior facet jumps
    local_pairs = _extract_interior_facet_pairs(ls, verts_np) if n_elem_loc > 0 else []
    paired_local_facets: set[tuple[int, int, int]] = set()
    for r1, r2, _ in local_pairs:
        paired_local_facets.add((r1.b_idx, r1.loc_e, r1.lf))
        paired_local_facets.add((r2.b_idx, r2.loc_e, r2.lf))

    if local_pairs:
        pair_groups: dict[tuple[int, int, CellType | None, int], list[tuple[_CellFacetRec, _CellFacetRec, bool]]] = {}
        for r1, r2, is_conf in local_pairs:
            pair_groups.setdefault((r1.b_idx, r2.b_idx, r1.fct, 2 * max(r1.deg, r2.deg)), []).append(
                (r1, r2, is_conf)
            )
        add_loc = np.zeros((n_elem_loc,), dtype=np.float64)
        for (b1, b2, fct1, qdeg_f), grp in pair_groups.items():
            m = len(grp)
            batch1, batch2 = ls.batches[b1], ls.batches[b2]
            ref_c1, ref_c2 = batch1.element, batch2.element
            c1_ids = (
                batch1.global_cell_indices
                if hasattr(batch1, "global_cell_indices")
                else np.arange(batch1.global_cell_offset, batch1.global_cell_offset + batch1.n_elements)
            )
            c2_ids = (
                batch2.global_cell_indices
                if hasattr(batch2, "global_cell_indices")
                else np.arange(batch2.global_cell_offset, batch2.global_cell_offset + batch2.n_elements)
            )
            g_c1 = np.asarray([c1_ids[r1.loc_e] for r1, _, _ in grp], dtype=np.int32)
            g_c2 = np.asarray([c2_ids[r2.loc_e] for _, r2, _ in grp], dtype=np.int32)
            loc_e1 = np.asarray([r1.loc_e for r1, _, _ in grp], dtype=np.int32)
            loc_e2 = np.asarray([r2.loc_e for _, r2, _ in grp], dtype=np.int32)
            p_eff_f = np.asarray([float(max(1, min(r1.deg, r2.deg))) for r1, r2, _ in grp], dtype=np.float64)

            if fct1 is None:
                xi_1 = np.empty((m, 1, 1), dtype=np.float64)
                xi_2 = np.empty((m, 1, 1), dtype=np.float64)
                normals_1 = np.empty((m, 1, verts_np.shape[1]), dtype=np.float64)
                dsW = np.ones((m, 1), dtype=np.float64)
                h_f = 0.5 * (h_elems[g_c1] + h_elems[g_c2])
                for k, (r1, r2, _) in enumerate(grp):
                    xi_1[k, 0, :] = ref_c1.reference_nodes[ref_c1.facet_local_nodes[r1.lf][0]]
                    xi_2[k, 0, :] = ref_c2.reference_nodes[ref_c2.facet_local_nodes[r2.lf][0]]
                    c1v = batch1.cells_np[r1.loc_e, :2]
                    v_dir = verts_np[r1.corners[0]] - 0.5 * (verts_np[c1v[0]] + verts_np[c1v[1]])
                    vn = float(np.linalg.norm(v_dir))
                    normals_1[k, 0, :] = v_dir / vn if vn > 0.0 else np.ones_like(v_dir)
            else:
                fquad = make_quadrature(fct1, qdeg_f)
                n_qf = int(fquad.weights.shape[0])
                xi_1 = np.empty((m, n_qf, ref_c1.parametric_dim), dtype=np.float64)
                xi_2 = np.empty((m, n_qf, ref_c2.parametric_dim), dtype=np.float64)
                dsW = np.empty((m, n_qf), dtype=np.float64)
                normals_1 = np.empty((m, n_qf, verts_np.shape[1]), dtype=np.float64)
                h_f = np.empty((m,), dtype=np.float64)
                by_deg1: dict[int, list[int]] = {}
                for k, (r1, _, _) in enumerate(grp):
                    by_deg1.setdefault(r1.deg, []).append(k)
                for deg1, k_list in by_deg1.items():
                    fref1 = get_reference_element(fct1, deg1)
                    phi_f1, dphi_f1 = fref1.tabulate(fquad.points)
                    f_arr = np.stack([grp[k][0].fnodes for k in k_list], axis=0)
                    xq_sub, dsW_sub, nrm_sub = _facet_geometry_np(
                        verts_np, f_arr, phi_f1, dphi_f1, fquad.weights, fref1.parametric_dim
                    )
                    for sub_i, k in enumerate(k_list):
                        r1, r2, is_conf = grp[k]
                        dsW[k], normals_1[k] = dsW_sub[sub_i], nrm_sub[sub_i]
                        if td == 2:
                            h_f[k] = float(np.sum(dsW_sub[sub_i]))
                        else:
                            pts_fc = verts_np[list(r1.corners)]
                            df_c = pts_fc[:, None, :] - pts_fc[None, :, :]
                            h_f[k] = float(np.sqrt(np.max(np.sum(df_c * df_c, axis=-1))))
                        xi_1[k] = phi_f1 @ ref_c1.reference_nodes[list(ref_c1.facet_local_nodes[r1.lf])]
                        assert r2.fct is not None
                        fref2 = get_reference_element(r2.fct, r2.deg)
                        if is_conf and r2.fct == fct1:
                            xi_f2 = _map_conforming_xi_f2(fct1, fquad.points, r1.corners, r2.corners)
                        elif td == 2:
                            xi_f2 = _invert_edge_xi(verts_np[r2.fnodes], r2.deg, xq_sub[sub_i])
                        else:
                            xi_f2 = _invert_face_xi(r2.fct, verts_np[r2.fnodes], r2.deg, xq_sub[sub_i])
                        phi_f2, _ = fref2.tabulate(xi_f2)
                        xi_2[k] = phi_f2 @ ref_c2.reference_nodes[list(ref_c2.facet_local_nodes[r2.lf])]

            sig_1_np = np.asarray(
                _eval_local_batch_flux_at_xi(sol, b1, batch1, verts_np, u_nodal_np, grad_flux_list[b1], loc_e1, xi_1),
                dtype=np.float64,
            )
            sig_2_np = np.asarray(
                _eval_local_batch_flux_at_xi(sol, b2, batch2, verts_np, u_nodal_np, grad_flux_list[b2], loc_e2, xi_2),
                dtype=np.float64,
            )
            jump_vec = np.einsum("mqud,mqd->mqu", sig_1_np - sig_2_np, normals_1)
            half_c = (0.25 * h_f / p_eff_f) * np.sum(np.sum(jump_vec * jump_vec, axis=-1) * dsW, axis=-1)
            np.add.at(add_loc, g_c1, half_c)
            np.add.at(add_loc, g_c2, half_c)
        eta_sq = eta_sq + jnp.asarray(add_loc, dtype=jnp.float64)

    return _finish_distributed_kelly_cut_and_neumann(
        sol,
        eta_sq,
        verts_eff,
        verts_np,
        u_nodal_np,
        grad_flux_list,
        h_elems,
        paired_local_facets,
        dirichlet_bcs=dirichlet_bcs,
        neumann_bcs=neumann_bcs,
        bcs_are_global=bcs_are_global,
        return_global=return_global,
    )


def _finish_distributed_kelly_cut_and_neumann(
    sol: DistributedSolution,
    eta_sq: jax.Array,
    verts_eff: jax.Array,
    verts_np: np.ndarray,
    u_nodal_np: np.ndarray,
    grad_flux_list: list[jax.Array],
    h_elems: np.ndarray,
    paired_local_facets: set[tuple[int, int, int]],
    *,
    dirichlet_bcs: Sequence[DirichletBC],
    neumann_bcs: Sequence[NeumannBC],
    bcs_are_global: bool,
    return_global: bool,
) -> jax.Array:
    space = sol.space
    comm = space.comm
    rk = int(comm.rank)
    sub = space.subdomain
    ls = space.local_space
    n_elem_loc = int(ls.n_elements)
    u_comp = space.n_components
    td = sub.mesh.topological_dim
    g_verts = sub.global_vertex_ids

    # Part B2: Inter-rank (and split non-conforming) cut-facet jumps in SPMD lockstep
    my_descs: list[_InterRankFacetDesc] = []
    my_vcoords: list[tuple[int, np.ndarray]] = []
    seen_lv: set[int] = set()
    for b_idx, batch in enumerate(ls.batches):
        if batch.n_elements == 0:
            continue
        fct = batch.cell_type.facet_cell_type
        n_fc = 1 if fct is None else fct.n_vertices
        floc = batch.element.facet_local_nodes
        c_ids = (
            batch.global_cell_indices
            if hasattr(batch, "global_cell_indices")
            else np.arange(batch.global_cell_offset, batch.global_cell_offset + batch.n_elements)
        )
        for e in range(batch.n_elements):
            row_e = batch.cells_np[e]
            loc_cell = int(c_ids[e])
            mid_1d = (
                0.5 * (verts_np[row_e[0]] + verts_np[row_e[1]]) if fct is None else None
            )
            for lf, ln in enumerate(floc):
                if (b_idx, e, lf) in paired_local_facets:
                    continue
                fnodes = row_e[list(ln)].astype(np.int32)
                g_fn = tuple(int(g_verts[v]) for v in fnodes)
                g_cn = tuple(int(g_verts[fnodes[i]]) for i in range(n_fc))
                for lv in fnodes[:n_fc]:
                    lv_i = int(lv)
                    if lv_i not in seen_lv:
                        seen_lv.add(lv_i)
                        my_vcoords.append((int(g_verts[lv_i]), verts_np[lv_i].copy()))
                my_descs.append(
                    _InterRankFacetDesc(
                        rank=rk,
                        loc_cell=loc_cell,
                        b_idx=b_idx,
                        loc_e=e,
                        lf=lf,
                        fct=fct,
                        deg=int(batch.degree),
                        g_fnodes=g_fn,
                        g_corners=g_cn,
                        fcoords=verts_np[fnodes].copy(),
                        cell_mid_1d=mid_1d,
                        h_elem=float(h_elems[loc_cell]),
                    )
                )

    all_desc_pkts = _allgather_pyobj(comm, (my_descs, my_vcoords))
    flat_descs: list[_InterRankFacetDesc] = []
    g_vcoords: dict[int, np.ndarray] = {}
    for d_list, vc_list in all_desc_pkts:
        flat_descs.extend(d_list)
        for gv_i, crd in vc_list:
            if gv_i not in g_vcoords:
                g_vcoords[gv_i] = crd

    inter_pairs = _match_inter_rank_cut_facets(flat_descs, g_vcoords, td)
    my_flux_evals: list[tuple[int, int, np.ndarray]] = []
    pair_geom_cache: dict[int, tuple[np.ndarray, np.ndarray, float, float]] = {}

    for p_id, (d1, d2, is_conf) in enumerate(inter_pairs):
        qdeg_f = 2 * max(d1.deg, d2.deg)
        p_eff = float(max(1, min(d1.deg, d2.deg)))
        if d1.fct is None:
            v_dir = d1.fcoords[0] - (d1.cell_mid_1d if d1.cell_mid_1d is not None else np.zeros_like(d1.fcoords[0]))
            vn = float(np.linalg.norm(v_dir))
            nrm_1 = (v_dir / vn if vn > 0.0 else np.ones_like(v_dir))[None, :]
            dsw_1 = np.ones((1,), dtype=np.float64)
            hf_val = 0.5 * (d1.h_elem + d2.h_elem)
            xq_1 = d1.fcoords[0:1]
        else:
            fquad = make_quadrature(d1.fct, qdeg_f)
            fref1 = get_reference_element(d1.fct, d1.deg)
            phi_f1, dphi_f1 = fref1.tabulate(fquad.points)
            xq_sub, dsw_sub, nrm_sub = _facet_geometry_np(
                d1.fcoords,
                np.arange(d1.fcoords.shape[0], dtype=np.int32)[None, :],
                phi_f1,
                dphi_f1,
                fquad.weights,
                fref1.parametric_dim,
            )
            xq_1, dsw_1, nrm_1 = xq_sub[0], dsw_sub[0], nrm_sub[0]
            if td == 2:
                hf_val = float(np.sum(dsw_1))
            else:
                pts_fc = d1.fcoords[: len(d1.g_corners)]
                df_c = pts_fc[:, None, :] - pts_fc[None, :, :]
                hf_val = float(np.sqrt(np.max(np.sum(df_c * df_c, axis=-1))))

        if d1.rank == rk or d2.rank == rk:
            pair_geom_cache[p_id] = (dsw_1, nrm_1, hf_val, p_eff)

        if d1.rank == rk:
            b1 = ls.batches[d1.b_idx]
            ref_c1 = b1.element
            if d1.fct is None:
                xi_1 = ref_c1.reference_nodes[ref_c1.facet_local_nodes[d1.lf][0]][None, None, :]
            else:
                xi_1 = (phi_f1 @ ref_c1.reference_nodes[list(ref_c1.facet_local_nodes[d1.lf])])[None, :, :]
            s1 = np.asarray(
                _eval_local_batch_flux_at_xi(
                    sol, d1.b_idx, b1, verts_np, u_nodal_np, grad_flux_list[d1.b_idx],
                    np.array([d1.loc_e], dtype=np.int32), xi_1,
                ),
                dtype=np.float64,
            )[0]
            my_flux_evals.append((p_id, 0, s1))

        if d2.rank == rk:
            b2 = ls.batches[d2.b_idx]
            ref_c2 = b2.element
            if d2.fct is None:
                xi_2 = ref_c2.reference_nodes[ref_c2.facet_local_nodes[d2.lf][0]][None, None, :]
            else:
                assert d1.fct is not None and d2.fct is not None
                fquad2 = make_quadrature(d1.fct, qdeg_f)
                fref2 = get_reference_element(d2.fct, d2.deg)
                if is_conf and d2.fct == d1.fct:
                    xi_f2 = _map_conforming_xi_f2(d1.fct, fquad2.points, d1.g_corners, d2.g_corners)
                elif td == 2:
                    xi_f2 = _invert_edge_xi(d2.fcoords, d2.deg, xq_1)
                else:
                    xi_f2 = _invert_face_xi(d2.fct, d2.fcoords, d2.deg, xq_1)
                phi_f2, _ = fref2.tabulate(xi_f2)
                xi_2 = (phi_f2 @ ref_c2.reference_nodes[list(ref_c2.facet_local_nodes[d2.lf])])[None, :, :]
            s2 = np.asarray(
                _eval_local_batch_flux_at_xi(
                    sol, d2.b_idx, b2, verts_np, u_nodal_np, grad_flux_list[d2.b_idx],
                    np.array([d2.loc_e], dtype=np.int32), xi_2,
                ),
                dtype=np.float64,
            )[0]
            my_flux_evals.append((p_id, 1, s2))

    all_flux_pkts = _allgather_pyobj(comm, my_flux_evals)
    if inter_pairs and n_elem_loc > 0:
        flux_map: dict[tuple[int, int], np.ndarray] = {}
        for r_ev in all_flux_pkts:
            for p_id, side_i, sig_arr in r_ev:
                flux_map[(p_id, side_i)] = sig_arr
        add_cut = np.zeros((n_elem_loc,), dtype=np.float64)
        for p_id, (d1, d2, _) in enumerate(inter_pairs):
            if d1.rank != rk and d2.rank != rk:
                continue
            dsw_1, nrm_1, hf_val, p_eff = pair_geom_cache[p_id]
            jv = np.einsum("qud,qd->qu", flux_map[(p_id, 0)] - flux_map[(p_id, 1)], nrm_1)
            hc = (0.25 * hf_val / p_eff) * float(np.sum(np.sum(jv * jv, axis=-1) * dsw_1))
            if d1.rank == rk:
                add_cut[d1.loc_cell] += hc
            if d2.rank == rk:
                add_cut[d2.loc_cell] += hc
        eta_sq = eta_sq + jnp.asarray(add_cut, dtype=jnp.float64)

    # Part C: Exterior Neumann boundary traction discrepancy (excluding Gamma_D)
    any_nbcs = any(int(c) > 0 for c in _allgather_pyobj(comm, len(neumann_bcs)))
    if any_nbcs:
        c_dir = compile_distributed_dirichlet_bcs(space, dirichlet_bcs, bcs_are_global=bcs_are_global)
        c_neu = compile_distributed_neumann_bcs(space, neumann_bcs, bcs_are_global=bcs_are_global)
        g_std_ass = np.zeros((sub.n_global_vertices, u_comp), dtype=bool)
        stride = space.n_dofs_per_node * u_comp
        for gd in c_dir.global_dep_dofs_np.tolist():
            if gd < sub.n_global_vertices * stride and (gd % stride) < u_comp:
                g_std_ass[gd // stride, gd % stride] = True
        dir_node_comp = g_std_ass[g_verts] if g_verts.size > 0 else np.zeros((0, u_comp), dtype=bool)
        eta_sq = _accumulate_local_neumann_kelly(
            sol, eta_sq, verts_eff, verts_np, u_nodal_np, grad_flux_list, h_elems, dir_node_comp, c_neu
        )

    eta_loc = jnp.sqrt(jnp.maximum(eta_sq, 0.0))
    return _gather_local_cell_indicators(eta_loc, space) if return_global else eta_loc


def _accumulate_local_neumann_kelly(
    sol: DistributedSolution,
    eta_sq: jax.Array,
    verts_eff: jax.Array,
    verts_np: np.ndarray,
    u_nodal_np: np.ndarray,
    grad_flux_list: list[jax.Array],
    h_elems: np.ndarray,
    dir_node_comp: np.ndarray,
    compiled_neumann: Sequence[CompiledDistributedNeumannBC],
) -> jax.Array:
    ls = sol.space.local_space
    if ls.n_elements == 0:
        return eta_sq
    u_comp = ls.n_components
    td = ls.mesh.topological_dim
    b_facet_lookup: dict[tuple[CellType | None, tuple[int, ...]], _CellFacetRec] = {}
    for b_idx, batch in enumerate(ls.batches):
        fct = batch.cell_type.facet_cell_type
        n_fc = 1 if fct is None else fct.n_vertices
        c_ids = (
            batch.global_cell_indices
            if hasattr(batch, "global_cell_indices")
            else np.arange(batch.global_cell_offset, batch.global_cell_offset + batch.n_elements)
        )
        for e in range(batch.n_elements):
            row_e = batch.cells_np[e]
            for lf, ln in enumerate(batch.element.facet_local_nodes):
                fnodes = row_e[list(ln)].astype(np.int32)
                corners = tuple(int(fnodes[i]) for i in range(n_fc))
                b_facet_lookup[(fct, tuple(sorted(corners)))] = _CellFacetRec(
                    g_cell=int(c_ids[e]),
                    b_idx=b_idx,
                    loc_e=e,
                    lf=lf,
                    fct=fct,
                    deg=int(batch.degree),
                    fnodes=fnodes,
                    corners=corners,
                )

    accum_facets: dict[
        tuple[CellType | None, tuple[int, ...]],
        tuple[_CellFacetRec, jax.Array, np.ndarray, jax.Array, jax.Array, float],
    ] = {}
    for c_nbc in compiled_neumann:
        if c_nbc.kind != "boundary" or not c_nbc.local_bc.facet_blocks:
            continue
        nbc = c_nbc.local_bc
        fblocks = nbc.facet_blocks
        assert fblocks is not None
        per_blk_vals = _split_multi_block_neumann_value(
            nbc.value, len(fblocks), u_comp, nbc.component
        )
        for fb, val_b in zip(fblocks, per_blk_vals):
            if fb.n_facets == 0:
                continue
            fct = fb.cell_type
            n_fc = 1 if fct is None else fct.n_vertices
            if fct is None:
                phi_f, dphi_f, wts_f, fp_dim, n_qf = None, None, None, 0, 1
            else:
                fref = get_reference_element(fct, fb.degree)
                fquad = make_quadrature(fct, 2 * fb.degree)
                phi_f, dphi_f = fref.tabulate(fquad.points)
                wts_f, fp_dim, n_qf = fquad.weights, fref.parametric_dim, int(fquad.weights.shape[0])
            fg = compute_facet_geometry_from_tabulated(
                verts_eff, jnp.asarray(fb.facets, dtype=jnp.int32), phi_f, dphi_f, wts_f, fp_dim
            )
            vals_eval = _evaluate_bc_values_jax(val_b, fg.x_q, u_comp, nbc.component)
            for r_i in range(fb.n_facets):
                f_row = fb.facets[r_i]
                fkey = (fct, tuple(sorted(int(v) for v in f_row[:n_fc])))
                rec = b_facet_lookup.get(fkey)
                if rec is None:
                    continue
                clamped_c = np.all(dir_node_comp[f_row], axis=0)
                if nbc.component is not None:
                    c_idx = int(nbc.component)
                    if clamped_c[c_idx]:
                        continue
                    comp_active = np.zeros((u_comp,), dtype=bool)
                    comp_active[c_idx] = True
                    t_add = jnp.zeros((n_qf, u_comp), dtype=jnp.float64).at[:, c_idx].set(vals_eval[r_i])
                else:
                    comp_active = ~clamped_c
                    if not np.any(comp_active):
                        continue
                    t_add = jnp.where(jnp.asarray(comp_active, dtype=jnp.bool_)[None, :], vals_eval[r_i], 0.0)
                if fkey in accum_facets:
                    pr, pt, pm, pdsw, pnrm, phf = accum_facets[fkey]
                    accum_facets[fkey] = (pr, pt + t_add, pm | comp_active, pdsw, pnrm, phf)
                else:
                    if fct is None:
                        hf_v = float(h_elems[rec.g_cell])
                    elif td == 2:
                        hf_v = float(jnp.sum(fg.dsW[r_i]))
                    else:
                        pts_fc = verts_np[list(rec.corners)]
                        df_c = pts_fc[:, None, :] - pts_fc[None, :, :]
                        hf_v = float(np.sqrt(np.max(np.sum(df_c * df_c, axis=-1))))
                    accum_facets[fkey] = (rec, t_add, comp_active.copy(), fg.dsW[r_i], fg.normals[r_i], hf_v)

    nb_groups: dict[tuple[int, CellType | None, int], list[Any]] = {}
    for entry in accum_facets.values():
        nb_groups.setdefault((entry[0].b_idx, entry[0].fct, entry[0].deg), []).append(entry)
    for (b_i, fct_n, deg_n), ngrp in nb_groups.items():
        m_n = len(ngrp)
        batch_n = ls.batches[b_i]
        ref_cn = batch_n.element
        loc_en = np.asarray([e[0].loc_e for e in ngrp], dtype=np.int32)
        g_cn = np.asarray([e[0].g_cell for e in ngrp], dtype=np.int32)
        hf_arr = np.asarray([e[5] for e in ngrp], dtype=np.float64)
        mask_arr = jnp.asarray(np.stack([e[2] for e in ngrp], axis=0), dtype=jnp.bool_)
        t_presc = jnp.stack([e[1] for e in ngrp], axis=0)
        dsw_n = jnp.stack([e[3] for e in ngrp], axis=0)
        nrm_n = jnp.stack([e[4] for e in ngrp], axis=0)
        if fct_n is None:
            xi_n = np.empty((m_n, 1, 1), dtype=np.float64)
            for k, e in enumerate(ngrp):
                xi_n[k, 0, :] = ref_cn.reference_nodes[ref_cn.facet_local_nodes[e[0].lf][0]]
        else:
            fref_n = get_reference_element(fct_n, deg_n)
            fquad_n = make_quadrature(fct_n, 2 * deg_n)
            phi_fn, _ = fref_n.tabulate(fquad_n.points)
            xi_n = np.empty((m_n, phi_fn.shape[0], ref_cn.parametric_dim), dtype=np.float64)
            for k, e in enumerate(ngrp):
                xi_n[k] = phi_fn @ ref_cn.reference_nodes[list(ref_cn.facet_local_nodes[e[0].lf])]
        sig_n = _eval_local_batch_flux_at_xi(
            sol, b_i, batch_n, verts_np, u_nodal_np, grad_flux_list[b_i], loc_en, xi_n
        )
        t_num = jnp.einsum("mqud,mqd->mqu", sig_n, nrm_n)
        diff_n = jnp.where(mask_arr[:, None, :], t_num - t_presc, 0.0)
        disc_int = jnp.sum(jnp.sum(diff_n * diff_n, axis=-1) * dsw_n, axis=-1)
        scale_n = jnp.asarray(hf_arr / float(max(1, deg_n)), dtype=jnp.float64)
        eta_sq = eta_sq.at[jnp.asarray(g_cn, dtype=jnp.int32)].add(scale_n * disc_int)
    return eta_sq


def _project_distributed_nodal_subset(
    scalar_space: DistributedFunctionSpace,
    ls: Any,
    q_flats: Sequence[jax.Array],
    JxWs: Sequence[jax.Array],
    block_local_indices: Sequence[np.ndarray] | None,
    projection_method: Literal["lumped_l2", "consistent_l2"],
    cp_node: DistributedConstraintPlan | None,
) -> jax.Array:
    """Project quadrature field ``q_flats`` onto ``(V_loc, K)`` in SPMD lockstep across ``comm``."""
    comm = scalar_space.comm
    n_v_loc = int(scalar_space.local_space.n_nodes)
    n_part = scalar_space.n_owned + scalar_space.n_halo
    n_own = scalar_space.n_owned
    k_comp = int(q_flats[0].shape[2]) if q_flats else 1

    loc_pos_lump = bool(scalar_space.local_space.has_positive_lumped_mass or ls.n_elements == 0)
    use_lumped = projection_method == "lumped_l2" and all(
        bool(f) for f in _allgather_pyobj(comm, loc_pos_lump)
    )

    rhs_loc = jnp.zeros((n_v_loc, k_comp), dtype=jnp.float64)
    m_loc = jnp.zeros((n_v_loc,), dtype=jnp.float64)
    M_e_specs: list[tuple[jax.Array, jax.Array]] = []

    for b_idx, (batch, qb, wb) in enumerate(zip(ls.batches, q_flats, JxWs)):
        if block_local_indices is not None:
            loc_np = block_local_indices[b_idx]
            if loc_np.size == 0:
                continue
            loc_j = jnp.asarray(loc_np, dtype=jnp.int32)
            cells_b = batch.cells[loc_j]
            qb_s = qb[loc_j]
            wb_s = wb[loc_j]
            phi_std = batch.phi_std if hasattr(batch, "phi_std") else batch.geometry.phi
            phi_b = phi_std if phi_std.ndim == 2 else phi_std[loc_j]
        else:
            if batch.n_elements == 0:
                continue
            cells_b = batch.cells
            qb_s = qb
            wb_s = wb
            phi_b = batch.phi_std if hasattr(batch, "phi_std") else batch.geometry.phi

        if phi_b.ndim == 2:
            rhs_e = jnp.einsum("qn,eqk,eq->enk", phi_b, qb_s, wb_s)
            m_e = jnp.einsum("qn,eq->en", phi_b, wb_s)
        else:
            rhs_e = jnp.einsum("eqn,eqk,eq->enk", phi_b, qb_s, wb_s)
            m_e = jnp.einsum("eqn,eq->en", phi_b, qb_s[..., 0] * 0.0 + wb_s)
        rhs_loc = rhs_loc.at[cells_b].add(rhs_e)
        if use_lumped:
            m_loc = m_loc.at[cells_b].add(m_e)
        else:
            M_e = (
                jnp.einsum("qn,qm,eq->enm", phi_b, phi_b, wb_s)
                if phi_b.ndim == 2
                else jnp.einsum("eqn,eqm,eq->enm", phi_b, phi_b, wb_s)
            )
            m_loc = m_loc.at[cells_b].add(jnp.diagonal(M_e, axis1=1, axis2=2))
            M_e_specs.append((M_e, cells_b))

    m_own = scalar_space.accumulate_local_space_to_owned(m_loc)
    rhs_cols = [
        scalar_space.accumulate_local_space_to_owned(rhs_loc[:, j]) for j in range(k_comp)
    ]

    if use_lumped:
        if cp_node is None:
            m_safe = jnp.where(m_own != 0.0, m_own, 1.0)
            vals_own = jnp.stack([rc / m_safe for rc in rhs_cols], axis=-1) if n_own > 0 else jnp.zeros((0, k_comp), dtype=jnp.float64)
        else:
            m_red = cp_node.restrict_residual(m_own)
            m_red_safe = jnp.where(m_red != 0.0, m_red, 1.0)
            cols_own = [
                cp_node.prolongate(cp_node.restrict_residual(rc) / m_red_safe)
                for rc in rhs_cols
            ]
            vals_own = jnp.stack(cols_own, axis=-1) if n_own > 0 else jnp.zeros((0, k_comp), dtype=jnp.float64)
    else:
        def _full_mass_mv(v_own: jax.Array) -> jax.Array:
            v_ls = scalar_space.owned_to_local_space(v_own)
            y_ls = jnp.zeros((n_v_loc,), dtype=v_own.dtype)
            for M_e, cells_b in M_e_specs:
                y_ls = y_ls.at[cells_b].add(jnp.einsum("enm,em->en", M_e, v_ls[cells_b]))
            return scalar_space.accumulate_local_space_to_owned(y_ls)

        if cp_node is None:
            unused = m_own <= 0.0
            unused_ls = scalar_space.owned_to_local_space(unused.astype(jnp.float64)) > 0.5
            prec = build_distributed_jax_preconditioner(
                "jacobi", None, scalar_space.dof_partition, comm,
                diag=jax.lax.stop_gradient(jnp.where(unused, 1.0, m_own)),
            )

            def _mv_std(v_o: jax.Array) -> jax.Array:
                v_ls = jnp.where(unused_ls, 0.0, scalar_space.owned_to_local_space(v_o))
                y_ls = jnp.zeros((n_v_loc,), dtype=v_o.dtype)
                for M_e, cells_b in M_e_specs:
                    y_ls = y_ls.at[cells_b].add(jnp.einsum("enm,em->en", M_e, v_ls[cells_b]))
                y_o = scalar_space.accumulate_local_space_to_owned(y_ls)
                return jnp.where(unused, v_o, y_o)

            cols_own = [
                solve_distributed_cg(
                    _mv_std, jnp.where(unused, 0.0, rc), comm, M=prec,
                    rtol=1e-14, atol=1e-16, max_iter=500, preconditioner_name="jacobi",
                )[0]
                for rc in rhs_cols
            ]
        else:
            diag_red = cp_node.reduce_diagonal(m_own)
            unused_r = diag_red <= 0.0
            prec_r = build_distributed_jax_preconditioner(
                "jacobi", None, cp_node.reduced_partition, comm,
                diag=jax.lax.stop_gradient(jnp.where(unused_r, 1.0, diag_red)),
            )
            red_mv_raw = cp_node.reduce_matvec(_full_mass_mv)

            def _mv_red(v_r: jax.Array) -> jax.Array:
                v_clean = jnp.where(unused_r, 0.0, v_r)
                return jnp.where(unused_r, v_r, red_mv_raw(v_clean))

            cols_own = []
            for rc in rhs_cols:
                b_r = jnp.where(unused_r, 0.0, cp_node.restrict_residual(rc))
                x_r, _ = solve_distributed_cg(
                    _mv_red, b_r, comm, M=prec_r,
                    rtol=1e-14, atol=1e-16, max_iter=500, preconditioner_name="jacobi",
                )
                cols_own.append(cp_node.prolongate(jnp.where(unused_r, 0.0, x_r)))
        vals_own = jnp.stack(cols_own, axis=-1) if n_own > 0 else jnp.zeros((0, k_comp), dtype=jnp.float64)

    cols_loc = [scalar_space.owned_to_local_space(vals_own[:, j]) for j in range(k_comp)]
    del n_part
    return jnp.stack(cols_loc, axis=-1) if n_v_loc > 0 else jnp.zeros((0, k_comp), dtype=jnp.float64)


def _distributed_recover_element_nodal_field(
    space: DistributedFunctionSpace,
    block_values: Sequence[jax.Array],
    block_JxW: Sequence[jax.Array],
    *,
    projection_method: Literal["lumped_l2", "consistent_l2"],
    by_region: bool,
    val_shape: tuple[int, ...],
) -> tuple[jax.Array, ...]:
    comm = space.comm
    sub = space.subdomain
    ls = space.local_space
    k_comp = math.prod(val_shape) if val_shape else 1

    elem_map = {
        (b.cell_type, int(b.degree)): b.element for b in space.base_batches
    }
    quad_map = {
        (b.cell_type, int(b.degree)): b.quadrature for b in space.base_batches
    }
    scalar_space = DistributedFunctionSpace(
        sub,
        comm,
        n_components=1,
        element=elem_map if elem_map else 1,
        quadrature=quad_map if quad_map else None,
        validate_basis=False,
        validate_quadrature=False,
        enforce_hanging_constraints=space.enforce_hanging_constraints,
        hierarchy=space.hierarchy,
    )
    cp_node = (
        DistributedConstraintPlan.from_bcs(
            scalar_space,
            compile_distributed_dirichlet_bcs(scalar_space, ()),
            (),
            hanging_constraints=scalar_space.hanging_constraints,
        )
        if len(scalar_space.hanging_constraints) > 0
        else None
    )

    q_flats = tuple(
        bv.reshape(bjxw.shape[0], bjxw.shape[1], k_comp)
        for bv, bjxw in zip(block_values, block_JxW)
    )

    if not by_region:
        nodal_flat = _project_distributed_nodal_subset(
            scalar_space, ls, q_flats, block_JxW, None, projection_method, cp_node
        )
        nodal = nodal_flat.reshape((scalar_space.local_space.n_nodes,) + val_shape)
        return tuple(nodal[b.cells] for b in ls.batches)

    loc_tags = (
        set(int(t) for t in np.unique(sub.mesh.cell_tags))
        if sub.mesh.cell_tags is not None and sub.mesh.n_cells > 0
        else set()
    )
    all_tags = sorted(set().union(*_allgather_pyobj(comm, loc_tags)))
    outs: list[jax.Array] = [
        jnp.zeros((b.n_elements, b.cells.shape[1]) + val_shape, dtype=jnp.float64)
        for b in ls.batches
    ]
    tags_arr = (
        np.empty((0,), dtype=np.int32)
        if sub.mesh.cell_tags is None
        else np.asarray(sub.mesh.cell_tags, dtype=np.int32)
    )
    for t_int in all_tags:
        block_loc: list[np.ndarray] = []
        for b in ls.batches:
            if b.n_elements == 0 or tags_arr.size == 0:
                block_loc.append(np.empty((0,), dtype=np.int32))
            else:
                c_ids = (
                    b.global_cell_indices
                    if hasattr(b, "global_cell_indices")
                    else np.arange(b.global_cell_offset, b.global_cell_offset + b.n_elements)
                )
                block_loc.append(np.flatnonzero(tags_arr[c_ids] == t_int).astype(np.int32))
        nodal_r_flat = _project_distributed_nodal_subset(
            scalar_space, ls, q_flats, block_JxW, block_loc, projection_method, cp_node
        )
        nodal_r = nodal_r_flat.reshape((scalar_space.local_space.n_nodes,) + val_shape)
        for b_idx, (b, loc) in enumerate(zip(ls.batches, block_loc)):
            if loc.size > 0:
                loc_j = jnp.asarray(loc, dtype=jnp.int32)
                outs[b_idx] = outs[b_idx].at[loc_j].set(nodal_r[b.cells[loc_j]])
    return tuple(outs)


def distributed_zz_error_estimator(
    sol: DistributedSolution,
    *,
    projection_method: Literal["lumped_l2", "consistent_l2"] = "consistent_l2",
    return_global: bool = False,
) -> jax.Array:
    """Distributed Zienkiewicz-Zhu recovered constitutive flux error estimator."""
    if projection_method not in ("lumped_l2", "consistent_l2"):
        raise ValueError(
            f"Unknown projection_method {projection_method!r}; expected 'consistent_l2' or 'lumped_l2'."
        )
    space = sol.space
    comm = space.comm
    ls = space.local_space
    _, batch_fields = sol._quadrature_primary_fields_batches()
    _, grad_flux_list = _evaluate_dist_solution_batch_fluxes(sol, batch_fields)
    b_jxw = [geom.JxW for _, _, geom in batch_fields]

    loc_by_reg = bool(
        ls.mesh.cell_tags is not None and isinstance(sol.physics, RegionPhysics)
    )
    use_by_reg = any(bool(f) for f in _allgather_pyobj(comm, loc_by_reg))
    val_shape = (space.n_components, space.dim)

    elem_nodal_sig = _distributed_recover_element_nodal_field(
        space,
        grad_flux_list,
        b_jxw,
        projection_method=projection_method,
        by_region=use_by_reg,
        val_shape=val_shape,
    )

    eta_loc = jnp.zeros((ls.n_elements,), dtype=jnp.float64)
    for batch, sig_h_b, sig_nod_b, (_, _, geom) in zip(
        ls.batches, grad_flux_list, elem_nodal_sig, batch_fields
    ):
        if batch.n_elements == 0:
            continue
        phi = batch.phi_std if hasattr(batch, "phi_std") else geom.phi
        sig_star_b = (
            jnp.einsum("qn,enud->equd", phi, sig_nod_b)
            if phi.ndim == 2
            else jnp.einsum("eqn,enud->equd", phi, sig_nod_b)
        )
        diff = sig_star_b - sig_h_b
        frob_sq = jnp.sum(diff * diff, axis=(-2, -1))
        eta_b = jnp.sqrt(jnp.maximum(jnp.sum(frob_sq * geom.JxW, axis=-1), 0.0))
        c_ids = (
            batch.global_cell_indices
            if hasattr(batch, "global_cell_indices")
            else np.arange(batch.global_cell_offset, batch.global_cell_offset + batch.n_elements)
        )
        eta_loc = eta_loc.at[jnp.asarray(c_ids, dtype=jnp.int32)].set(eta_b)

    return _gather_local_cell_indicators(eta_loc, space) if return_global else eta_loc


def distributed_estimate_hp_smoothness(
    sol: DistributedSolution,
    *,
    return_global: bool = False,
) -> jax.Array:
    """Distributed element smoothness indicator ``alpha_K in [0, 1]`` in SPMD lockstep."""
    space = sol.space
    comm = space.comm
    ls = space.local_space
    vpart = space.vertex_partition
    n_v_own = vpart.n_owned
    n_v_loc = int(ls.n_nodes)
    n_alg_v = (vpart.n_owned + vpart.n_halo) - n_v_loc

    u_nodal, batch_fields = sol._quadrature_primary_fields_batches()
    grad_list = [grad_u_q for _, grad_u_q, _ in batch_fields]
    b_jxw = [geom.JxW for _, _, geom in batch_fields]

    elem_nodal_grad = _distributed_recover_element_nodal_field(
        space,
        grad_list,
        b_jxw,
        projection_method="consistent_l2",
        by_region=False,
        val_shape=(space.n_components, space.dim),
    )

    def _sync_vertex_sum(loc_arr: jax.Array) -> jax.Array:
        part_a = (
            jnp.concatenate([loc_arr, jnp.zeros((n_alg_v,), dtype=loc_arr.dtype)], axis=0)
            if n_alg_v > 0
            else loc_arr
        )
        own_a = part_a[:n_v_own] + halo_exchange_reverse_add(
            part_a[n_v_own:], vpart.halo_plan, comm
        )
        halo_a = halo_exchange_forward(own_a, vpart.halo_plan, comm)
        return jnp.concatenate([own_a, halo_a], axis=0)[:n_v_loc]

    node_ge_loc = jnp.zeros((n_v_loc,), dtype=jnp.float64)
    node_cnt_loc = jnp.zeros((n_v_loc,), dtype=jnp.float64)
    me_by_key: dict[tuple[CellType, int], jax.Array] = {}
    mc_by_key: dict[tuple[CellType, int], jax.Array] = {}

    per_b_gh: list[jax.Array] = []
    per_b_gs: list[jax.Array] = []
    per_b_df: list[jax.Array] = []
    per_b_etot: list[jax.Array | None] = []
    per_b_ehigh: list[jax.Array | None] = []

    for batch, g_h, g_nod, (_, _, geom) in zip(
        ls.batches, grad_list, elem_nodal_grad, batch_fields
    ):
        if batch.n_elements == 0:
            z = jnp.zeros((0,), dtype=jnp.float64)
            per_b_gh.append(z)
            per_b_gs.append(z)
            per_b_df.append(z)
            per_b_etot.append(None)
            per_b_ehigh.append(None)
            continue
        phi = batch.phi_std if hasattr(batch, "phi_std") else geom.phi
        g_star = (
            jnp.einsum("qn,enud->equd", phi, g_nod)
            if phi.ndim == 2
            else jnp.einsum("eqn,enud->equd", phi, g_nod)
        )
        gh_sq = jnp.sum(jnp.sum(g_h * g_h, axis=(-2, -1)) * geom.JxW, axis=-1)
        gs_sq = jnp.sum(jnp.sum(g_star * g_star, axis=(-2, -1)) * geom.JxW, axis=-1)
        df = g_star - g_h
        df_sq = jnp.sum(jnp.sum(df * df, axis=(-2, -1)) * geom.JxW, axis=-1)
        per_b_gh.append(jnp.sqrt(jnp.maximum(gh_sq, 0.0)))
        per_b_gs.append(jnp.sqrt(jnp.maximum(gs_sq, 0.0)))
        per_b_df.append(jnp.sqrt(jnp.maximum(df_sq, 0.0)))

        n_v = batch.cell_type.n_vertices
        c_corners = batch.cells[:, :n_v]
        node_ge_loc = node_ge_loc.at[c_corners].add(gh_sq[:, None])
        node_cnt_loc = node_cnt_loc.at[c_corners].add(1.0)

        if batch.degree >= 2:
            C_np, mode_degs = _get_modal_transform(batch.cell_type, batch.degree)
            modes = jnp.einsum("mn,enu->emu", jnp.asarray(C_np, dtype=jnp.float64), u_nodal[batch.cells])
            mode_sq = jnp.sum(modes * modes, axis=-1)
            e_tot = jnp.sum(mode_sq * jnp.asarray(mode_degs >= 1, dtype=jnp.float64)[None, :], axis=-1)
            e_high = jnp.sum(
                mode_sq * jnp.asarray(mode_degs == batch.degree, dtype=jnp.float64)[None, :], axis=-1
            )
            per_b_etot.append(e_tot)
            per_b_ehigh.append(e_high)
            bkey = (batch.cell_type, int(batch.degree))
            me_cur = me_by_key.get(bkey, jnp.zeros((n_v_loc,), dtype=jnp.float64))
            mc_cur = mc_by_key.get(bkey, jnp.zeros((n_v_loc,), dtype=jnp.float64))
            me_by_key[bkey] = me_cur.at[c_corners].add(e_tot[:, None])
            mc_by_key[bkey] = mc_cur.at[c_corners].add(1.0)
        else:
            per_b_etot.append(None)
            per_b_ehigh.append(None)

    node_avg_gh_sq = _sync_vertex_sum(node_ge_loc) / jnp.maximum(_sync_vertex_sum(node_cnt_loc), 1.0)
    all_bkeys = sorted(
        set().union(*_allgather_pyobj(comm, set(me_by_key.keys()))),
        key=lambda k: (k[0].value, k[1]),
    )
    z_v = jnp.zeros((n_v_loc,), dtype=jnp.float64)
    node_avg_me_by_key = {
        bk: _sync_vertex_sum(me_by_key.get(bk, z_v))
        / jnp.maximum(_sync_vertex_sum(mc_by_key.get(bk, z_v)), 1.0)
        for bk in all_bkeys
    }

    alpha_loc = jnp.zeros((ls.n_elements,), dtype=jnp.float64)
    for batch, gh_n, gs_n, df_n, e_tot, e_high in zip(
        ls.batches, per_b_gh, per_b_gs, per_b_df, per_b_etot, per_b_ehigh
    ):
        if batch.n_elements == 0:
            continue
        n_v = batch.cell_type.n_vertices
        c_corners = batch.cells[:, :n_v]
        patch_gh_n = jnp.sqrt(jnp.maximum(jnp.mean(node_avg_gh_sq[c_corners], axis=-1), 0.0))
        rho_jump = jnp.where(
            gh_n + gs_n <= 1e-14, 0.0, df_n / (jnp.maximum(gh_n + gs_n, patch_gh_n) + 1e-15)
        )
        if e_tot is not None and e_high is not None:
            patch_e = jnp.mean(
                node_avg_me_by_key[(batch.cell_type, int(batch.degree))][c_corners], axis=-1
            )
            raw_mod = jnp.where(
                e_tot <= 1e-24, 0.0, jnp.sqrt(jnp.maximum(e_high / (e_tot + patch_e + 1e-30), 0.0))
            )
            rho = jnp.maximum(rho_jump, 0.55 * raw_mod)
        else:
            rho = rho_jump
        alpha_b = jnp.clip(1.0 / (1.0 + (3.0 * rho) ** 2), 0.0, 1.0)
        c_ids = (
            batch.global_cell_indices
            if hasattr(batch, "global_cell_indices")
            else np.arange(batch.global_cell_offset, batch.global_cell_offset + batch.n_elements)
        )
        alpha_loc = alpha_loc.at[jnp.asarray(c_ids, dtype=jnp.int32)].set(alpha_b)

    return _gather_local_cell_indicators(alpha_loc, space) if return_global else alpha_loc


# ---------------------------------------------------------------------------
# 2. Distributed AMR Marking & Exact Distributed Solution Transfer
# ---------------------------------------------------------------------------


def _resolve_global_cell_array(
    arr: np.ndarray | jax.Array | Sequence[float],
    space_or_subdomain: DistributedFunctionSpace | SubdomainMesh,
    comm: Communicator | None = None,
) -> np.ndarray:
    if isinstance(space_or_subdomain, DistributedFunctionSpace):
        sub = space_or_subdomain.subdomain
        comm_eff = space_or_subdomain.comm
    else:
        sub = space_or_subdomain
        if comm is None:
            raise ValueError("comm is required when passing a SubdomainMesh.")
        comm_eff = comm
    a_np = np.asarray(arr, dtype=np.float64).ravel()
    n_glob = int(sub.n_global_cells)
    n_loc = int(sub.mesh.n_cells)
    loc_is_loc = a_np.shape[0] == n_loc and (n_loc != n_glob or int(comm_eff.size) > 1)
    if any(bool(f) for f in _allgather_pyobj(comm_eff, loc_is_loc)):
        pkts = _allgather_pyobj(comm_eff, (sub.global_cell_ids.astype(np.int32), a_np))
        out = np.zeros((n_glob,), dtype=np.float64)
        for cids_r, vals_r in pkts:
            if cids_r.size > 0:
                out[cids_r] = vals_r
        return out
    return a_np


def mark_elements_distributed(
    indicators: np.ndarray | jax.Array | Sequence[float],
    space_or_subdomain: DistributedFunctionSpace | SubdomainMesh,
    comm: Communicator | None = None,
    *,
    strategy: MarkingStrategy = "dorfler",
    refine_fraction: float = 0.3,
    coarsen_fraction: float = 0.05,
    refine_threshold: float | None = None,
    coarsen_threshold: float | None = None,
    hierarchy: AdaptiveMesh | None = None,
    max_level: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Collectively mark global active cells ``(refine_mask, coarsen_mask)`` across ``comm``."""
    eta_glob = _resolve_global_cell_array(indicators, space_or_subdomain, comm)
    return mark_elements(
        eta_glob,
        strategy=strategy,
        refine_fraction=refine_fraction,
        coarsen_fraction=coarsen_fraction,
        refine_threshold=refine_threshold,
        coarsen_threshold=coarsen_threshold,
        hierarchy=hierarchy,
        max_level=max_level,
    )


def mark_hp_elements_distributed(
    indicators: np.ndarray | jax.Array | Sequence[float],
    smoothness: np.ndarray | jax.Array | Sequence[float],
    current_degrees: np.ndarray | jax.Array | Sequence[int] | int,
    space_or_subdomain: DistributedFunctionSpace | SubdomainMesh,
    comm: Communicator | None = None,
    *,
    smooth_threshold: float = 0.6,
    max_degree: int = 6,
    min_degree: int = 1,
    **mark_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Collectively mark global active cells for distributed $hp$-adaptation across ``comm``."""
    eta_glob = _resolve_global_cell_array(indicators, space_or_subdomain, comm)
    alpha_glob = _resolve_global_cell_array(smoothness, space_or_subdomain, comm)
    if isinstance(current_degrees, (int, np.integer)) and not isinstance(current_degrees, bool):
        degs_glob: Any = int(current_degrees)
    else:
        degs_arr = np.asarray(current_degrees, dtype=np.int32).ravel()
        if degs_arr.shape[0] != eta_glob.shape[0]:
            degs_glob = _resolve_global_cell_array(degs_arr, space_or_subdomain, comm).astype(np.int32)
        else:
            degs_glob = degs_arr
    return mark_hp_elements(
        eta_glob,
        alpha_glob,
        degs_glob,
        smooth_threshold=smooth_threshold,
        max_degree=max_degree,
        min_degree=min_degree,
        **mark_kwargs,
    )


def transfer_distributed_solution(
    u_old_or_sol: DistributedSolution | jax.Array,
    old_space_or_new: DistributedFunctionSpace,
    new_space_or_delta: DistributedFunctionSpace | AdaptationResult,
    delta: AdaptationResult | None = None,
    *,
    constraint_plan: DistributedConstraintPlan | None = None,
    dirichlet_bcs: Sequence[DirichletBC] = (),
    bcs_are_global: bool = False,
) -> jax.Array:
    """Transfer primary field ``u_owned`` across $h$-, $p$-, and $hp$-adaptation in SPMD lockstep."""
    if isinstance(u_old_or_sol, DistributedSolution) and isinstance(
        new_space_or_delta, AdaptationResult
    ):
        u_old_owned = u_old_or_sol.u_owned
        old_space = u_old_or_sol.space
        new_space = old_space_or_new
        delta_eff = new_space_or_delta
    else:
        if not isinstance(new_space_or_delta, DistributedFunctionSpace) or delta is None:
            raise TypeError(
                "Expected transfer_distributed_solution(sol, new_space, delta) or "
                "transfer_distributed_solution(u_old_owned, old_space, new_space, delta)."
            )
        u_old_owned = (
            u_old_or_sol.u_owned
            if isinstance(u_old_or_sol, DistributedSolution)
            else jnp.asarray(u_old_or_sol, dtype=jnp.float64)
        )
        old_space = old_space_or_new
        new_space = new_space_or_delta
        delta_eff = delta

    if old_space.n_components != new_space.n_components:
        raise ValueError(
            f"old_space.n_components ({old_space.n_components}) != new_space.n_components ({new_space.n_components})."
        )
    comm = new_space.comm
    u_comp = new_space.n_components
    old_ls = old_space.local_space
    new_ls = new_space.local_space
    old_sub = old_space.subdomain
    new_sub = new_space.subdomain

    u_old_nodal_loc = np.asarray(
        old_ls.primary_nodal_values(old_space.owned_to_local_space(u_old_owned)),
        dtype=np.float64,
    )
    old_verts_loc = np.asarray(old_ls.mesh.vertices, dtype=np.float64)
    new_verts_loc = np.asarray(new_ls.mesh.vertices, dtype=np.float64)

    # Gather per-old-global-cell (cell_type, degree, x_cell, u_cell) across comm
    my_old_cells: list[tuple[int, CellType, int, np.ndarray, np.ndarray]] = []
    for batch in old_space.base_batches:
        if batch.n_elements == 0:
            continue
        for e in range(batch.n_elements):
            loc_c = batch.global_cell_offset + e
            old_g = int(old_sub.global_cell_ids[loc_c])
            nodes_e = batch.cells_np[e]
            my_old_cells.append(
                (
                    old_g,
                    batch.cell_type,
                    int(batch.degree),
                    old_verts_loc[nodes_e].copy(),
                    u_old_nodal_loc[nodes_e].copy(),
                )
            )
    all_old_pkts = _allgather_pyobj(comm, my_old_cells)
    old_cell_db: dict[int, tuple[CellType, int, np.ndarray, np.ndarray]] = {}
    for r_cells in all_old_pkts:
        for old_g, ct, deg, xc, uc in r_cells:
            if old_g not in old_cell_db:
                old_cell_db[old_g] = (ct, deg, xc, uc)

    new_g_to_loc: dict[int, tuple[Any, int]] = {}
    for nb in new_space.base_batches:
        for e in range(nb.n_elements):
            loc_c = nb.global_cell_offset + e
            new_g_to_loc[int(new_sub.global_cell_ids[loc_c])] = (nb, e)

    v_new_loc = int(new_ls.n_nodes)
    u_accum_loc = np.zeros((v_new_loc, u_comp), dtype=np.float64)
    u_count_loc = np.zeros((v_new_loc,), dtype=np.float64)

    def _scatter_loc(n_nodes: np.ndarray, vals: np.ndarray) -> None:
        np.add.at(u_accum_loc, n_nodes, vals)
        np.add.at(u_count_loc, n_nodes, 1.0)

    for old_g_r, new_g_r in zip(
        delta_eff.kept_old_cell_idx.tolist(), delta_eff.kept_new_cell_idx.tolist()
    ):
        hit = new_g_to_loc.get(int(new_g_r))
        if hit is None:
            continue
        nb, loc_e = hit
        n_nodes = nb.cells_np[loc_e]
        o_ct, o_deg, x_old, u_old_c = old_cell_db[int(old_g_r)]
        if x_old.shape == new_verts_loc[n_nodes].shape and float(
            np.max(np.abs(x_old - new_verts_loc[n_nodes]))
        ) <= 1e-11:
            _scatter_loc(n_nodes, u_old_c)
        else:
            xi = _invert_cell_xi(o_ct, o_deg, x_old, new_verts_loc[n_nodes])
            phi_o, _ = get_reference_element(o_ct, o_deg).tabulate(xi)
            _scatter_loc(n_nodes, phi_o @ u_old_c)

    for old_g, new_g in delta_eff.p_changed_map.items():
        hit = new_g_to_loc.get(int(new_g))
        if hit is None:
            continue
        nb, loc_e = hit
        n_nodes = nb.cells_np[loc_e]
        o_ct, o_deg, x_old, u_old_c = old_cell_db[int(old_g)]
        n_cv = o_ct.n_vertices
        if float(np.max(np.abs(x_old[:n_cv] - new_verts_loc[n_nodes[:n_cv]]))) <= 1e-11:
            T_mat = _get_p_transfer_matrix(o_ct, o_deg, nb.degree)
            _scatter_loc(n_nodes, T_mat @ u_old_c)
        else:
            xi = _invert_cell_xi(o_ct, o_deg, x_old, new_verts_loc[n_nodes])
            phi_o, _ = get_reference_element(o_ct, o_deg).tabulate(xi)
            _scatter_loc(n_nodes, phi_o @ u_old_c)

    for old_g, child_list in delta_eff.refined_parent_to_children.items():
        o_ct, o_deg, x_par, u_par = old_cell_db[int(old_g)]
        o_ref = get_reference_element(o_ct, o_deg)
        for c_new in child_list:
            hit = new_g_to_loc.get(int(c_new))
            if hit is None:
                continue
            nb, loc_e = hit
            n_nodes = nb.cells_np[loc_e]
            x_ch = new_verts_loc[n_nodes]
            if nb.degree >= o_deg:
                xi_p = _invert_cell_xi(o_ct, o_deg, x_par, x_ch)
                phi_p, _ = o_ref.tabulate(xi_p)
                _scatter_loc(n_nodes, phi_p @ u_par)
            else:
                qdeg = o_deg + nb.degree
                qrule = make_quadrature(nb.cell_type, qdeg)
                phi_cq, _ = nb.element.tabulate(qrule.points)
                xi_qp = _invert_cell_xi(o_ct, o_deg, x_par, phi_cq @ x_ch)
                phi_pq, _ = o_ref.tabulate(xi_qp)
                P_proj = _get_ref_quad_projector(nb.cell_type, nb.degree, qdeg)
                _scatter_loc(n_nodes, P_proj @ (phi_pq @ u_par))

    for new_par_g, old_children in delta_eff.coarsened_children_to_parent.items():
        hit = new_g_to_loc.get(int(new_par_g))
        if hit is None:
            continue
        nb, loc_e = hit
        n_nodes = nb.cells_np[loc_e]
        x_par = new_verts_loc[n_nodes]
        n_ln = nb.element.n_nodes
        M_par = np.zeros((n_ln, n_ln), dtype=np.float64)
        B_par = np.zeros((n_ln, u_comp), dtype=np.float64)
        for old_c in old_children:
            o_ct, o_deg, x_ch, u_ch = old_cell_db[int(old_c)]
            o_ref = get_reference_element(o_ct, o_deg)
            qdeg = o_deg + nb.degree
            qrule = make_quadrature(o_ct, qdeg)
            phi_c, dphi_c = o_ref.tabulate(qrule.points)
            xq, uq = phi_c @ x_ch, phi_c @ u_ch
            jxw = _det_jacobian_np(np.einsum("nd,qnp->qpd", x_ch, dphi_c)) * qrule.weights
            xi_par = _invert_cell_xi(nb.cell_type, nb.degree, x_par, xq)
            phi_par, _ = nb.element.tabulate(xi_par)
            M_par += phi_par.T @ (jxw[:, None] * phi_par)
            B_par += phi_par.T @ (jxw[:, None] * uq)
        from ..reference.elements import _accurate_inv

        _scatter_loc(n_nodes, _accurate_inv(M_par) @ B_par)

    vpart = new_space.vertex_partition
    n_v_own = vpart.n_owned
    n_alg_v = (vpart.n_owned + vpart.n_halo) - v_new_loc
    cnt_part = jnp.asarray(
        np.concatenate([u_count_loc, np.zeros((max(n_alg_v, 0),), dtype=np.float64)]),
        dtype=jnp.float64,
    )
    cnt_own = cnt_part[:n_v_own] + halo_exchange_reverse_add(
        cnt_part[n_v_own:], vpart.halo_plan, comm
    )
    acc_cols_own = []
    for j in range(u_comp):
        col_p = jnp.asarray(
            np.concatenate([u_accum_loc[:, j], np.zeros((max(n_alg_v, 0),), dtype=np.float64)]),
            dtype=jnp.float64,
        )
        acc_cols_own.append(
            col_p[:n_v_own] + halo_exchange_reverse_add(col_p[n_v_own:], vpart.halo_plan, comm)
        )
    u_nodal_own = (
        jnp.stack(acc_cols_own, axis=-1) / jnp.maximum(cnt_own[:, None], 1.0)
        if n_v_own > 0
        else jnp.zeros((0, u_comp), dtype=jnp.float64)
    )

    n_dpn = new_space.n_dofs_per_node
    n_on = new_space.n_owned_nodal_dofs
    if n_v_own == 0:
        u_own_raw = jnp.zeros((new_space.n_owned,), dtype=jnp.float64)
    else:
        nodal_3d = jnp.zeros((n_v_own, n_dpn, u_comp), dtype=jnp.float64).at[:, 0, :].set(u_nodal_own)
        nodal_flat = nodal_3d.ravel()
        u_own_raw = (
            nodal_flat
            if new_space.n_owned == n_on
            else jnp.concatenate(
                [nodal_flat, jnp.zeros((new_space.n_owned - n_on,), dtype=jnp.float64)], axis=0
            )
        )

    cp_eff = constraint_plan
    if cp_eff is None and (len(new_space.hanging_constraints) > 0 or len(dirichlet_bcs) > 0):
        c_dir = compile_distributed_dirichlet_bcs(
            new_space, dirichlet_bcs, bcs_are_global=bcs_are_global
        )
        if len(new_space.hanging_constraints) > 0 or len(c_dir.global_trace_mpcs) > 0:
            cp_eff = DistributedConstraintPlan.from_bcs(
                new_space, c_dir, (), hanging_constraints=new_space.hanging_constraints
            )
        else:
            return jnp.where(c_dir.owned_constrained_mask, c_dir.owned_full_values, u_own_raw)

    if cp_eff is not None:
        return cp_eff.prolongate(cp_eff.reduce_initial_guess(u_own_raw))
    return u_own_raw


# ---------------------------------------------------------------------------
# 3. DistributedXFEMSpace, DistributedXFEMProblem, & DistributedAdaptiveProblem
# ---------------------------------------------------------------------------


class DistributedXFEMSpace(DistributedFunctionSpace):
    """Distributed Extended Finite Element space across ``comm``."""

    def __init__(
        self,
        subdomain: SubdomainMesh,
        comm: Communicator,
        *,
        n_components: int = 1,
        enrichments: XFEMEnrichment | Sequence[XFEMEnrichment] = (),
        level_set: LevelSetGeometry | Sequence[LevelSetGeometry] | None = None,
        quadrature_degree: int | Mapping[Any, int] | None = None,
        n_subrefinements: int | None = None,
        snap_tol: float = 1e-12,
        enforce_hanging_constraints: bool = True,
        hierarchy: Any = None,
        global_xfem_space: Any = None,
        elements_are_global: bool = False,
        **kwargs: Any,
    ) -> None:
        enr_tup = (enrichments,) if isinstance(enrichments, XFEMEnrichment) else tuple(enrichments)
        super().__init__(
            subdomain,
            comm,
            n_components=n_components,
            quadrature_degree=quadrature_degree,
            enrichments=enr_tup,
            level_set=level_set,
            n_subrefinements=n_subrefinements,
            snap_tol=snap_tol,
            enforce_hanging_constraints=enforce_hanging_constraints,
            hierarchy=hierarchy,
            global_xfem_space=global_xfem_space,
            elements_are_global=elements_are_global,
            **kwargs,
        )


class DistributedXFEMProblem(DistributedProblem):
    """Distributed Extended Finite Element boundary-value problem in 1D, 2D, and 3D."""

    def __init__(
        self,
        space: DistributedFunctionSpace,
        physics: PhysicsModel,
        dirichlet_bcs: Sequence[DirichletBC] = (),
        neumann_bcs: Sequence[NeumannBC] = (),
        body_force: Any = None,
        constraints: Sequence[MultiPointConstraint | PeriodicBC] | None = None,
        *,
        contributions: Sequence[ElementContribution] = (),
        initializer: Any = None,
        enforce_hanging_constraints: bool = True,
        bcs_are_global: bool = False,
        constraints_are_global: bool | None = None,
        contributions_are_global: bool | None = None,
        global_problem: Any = None,
    ) -> None:
        super().__init__(
            space,
            physics,
            dirichlet_bcs=dirichlet_bcs,
            neumann_bcs=neumann_bcs,
            body_force=body_force,
            constraints=constraints,
            contributions=contributions,
            initializer=initializer,
            enforce_hanging_constraints=enforce_hanging_constraints,
            bcs_are_global=bcs_are_global,
            constraints_are_global=constraints_are_global,
            contributions_are_global=contributions_are_global,
            global_problem=global_problem,
        )


def _derive_adapted_cell_owners(
    old_space: DistributedFunctionSpace,
    delta: AdaptationResult,
    n_new_cells: int,
) -> np.ndarray:
    """Assign new active cells to old owning ranks so untouched ranks stay unchanged."""
    comm = old_space.comm
    old_sub = old_space.subdomain
    n_old = int(old_sub.n_global_cells)
    pkts = _allgather_pyobj(comm, (int(comm.rank), old_sub.global_cell_ids.astype(np.int32)))
    old_owner = np.zeros((n_old,), dtype=np.int32)
    for r_i, cids_r in pkts:
        if cids_r.size > 0:
            old_owner[cids_r] = int(r_i)

    new_owner = np.zeros((n_new_cells,), dtype=np.int32)
    if delta.kept_old_cell_idx.size > 0:
        new_owner[delta.kept_new_cell_idx] = old_owner[delta.kept_old_cell_idx]
    for old_g, new_g in delta.p_changed_map.items():
        new_owner[int(new_g)] = old_owner[int(old_g)]
    for old_g, child_list in delta.refined_parent_to_children.items():
        ow = int(old_owner[int(old_g)])
        for c_new in child_list:
            new_owner[int(c_new)] = ow
    for new_par_g, old_children in delta.coarsened_children_to_parent.items():
        new_owner[int(new_par_g)] = int(min(old_owner[int(oc)] for oc in old_children))
    return new_owner


def _decompose_adapted_mesh(
    new_mesh: Mesh,
    comm: Communicator,
    *,
    old_mesh: Mesh | None = None,
    old_space: DistributedFunctionSpace | None,
    delta: AdaptationResult | None,
    repartition: bool,
    partition_method: PartitionMethod,
    contributions: Sequence[ElementContribution] = (),
) -> SubdomainMesh:
    n_parts = int(comm.size)
    if n_parts == 1:
        dd = decompose_mesh(new_mesh, 1, method=partition_method, contributions=contributions)
        return dd.subdomain(0)
    if not repartition and old_space is not None and delta is not None:
        cell_owner = _derive_adapted_cell_owners(old_space, delta, new_mesh.n_cells)
        v_pkts = _allgather_pyobj(
            comm,
            (
                int(comm.rank),
                old_space.subdomain.owned_global_vertex_ids.astype(np.int32),
            ),
        )
        old_n_gv = int(old_space.subdomain.n_global_vertices)
        old_v_owner = np.full((old_n_gv,), -1, dtype=np.int32)
        for r_i, ov_r in v_pkts:
            if ov_r.size > 0:
                old_v_owner[ov_r] = int(r_i)
        v_hint: np.ndarray | None = None
        v_order_key: np.ndarray | None = None
        if int(comm.rank) == 0 and old_mesh is not None and old_mesh.n_vertices > 0:
            from scipy.spatial import cKDTree

            old_v = np.asarray(old_mesh.vertices, dtype=np.float64)
            new_v = np.asarray(new_mesh.vertices, dtype=np.float64)
            span = float(np.max(np.maximum(np.max(old_v, axis=0) - np.min(old_v, axis=0), 1e-12)))
            dists, idxs = cKDTree(old_v).query(new_v)
            v_hint = np.full((new_mesh.n_vertices,), -1, dtype=np.int32)
            v_order_key = old_n_gv + np.arange(new_mesh.n_vertices, dtype=np.int64)
            keep = dists <= 1e-11 * span
            if np.any(keep):
                matched_old = idxs[keep].astype(np.int32)
                v_hint[keep] = old_v_owner[matched_old]
                v_order_key[keep] = matched_old.astype(np.int64)
        subs_root = (
            subdomains_from_cell_partition(
                new_mesh,
                cell_owner,
                n_parts,
                contributions=contributions,
                vertex_owner_hint=v_hint,
                vertex_order_key=v_order_key,
            )
            if int(comm.rank) == 0
            else None
        )
        subs = comm.bcast_pyobj(subs_root, root=0)
        return negotiate_subdomain_mesh(subs[int(comm.rank)], comm)

    dd_root = (
        decompose_mesh(
            new_mesh, n_parts, method=partition_method, contributions=contributions
        )
        if int(comm.rank) == 0
        else None
    )
    dd = comm.bcast_pyobj(dd_root, root=0)
    return negotiate_subdomain_mesh(dd.subdomain(int(comm.rank)), comm)


class DistributedAdaptiveProblem:
    """Synchronized distributed $hp$-AMR workflow driver over ``AdaptiveMesh`` & ``DistributedProblem``."""

    def __init__(
        self,
        hierarchy: AdaptiveMesh,
        physics: PhysicsModel,
        *,
        comm: Communicator,
        dirichlet_bcs: Sequence[DirichletBC] = (),
        neumann_bcs: Sequence[NeumannBC] = (),
        body_force: Any = None,
        constraints: Sequence[MultiPointConstraint | PeriodicBC] | None = None,
        contributions: Sequence[ElementContribution] = (),
        partition_method: PartitionMethod = "graph",
        quadrature_order_offset: int = 0,
    ) -> None:
        self.hierarchy = hierarchy
        self._comm = comm
        self._physics = physics
        self._dirichlet_bcs = tuple(dirichlet_bcs)
        self._neumann_bcs = tuple(neumann_bcs)
        self._body_force = body_force
        self._constraints = () if constraints is None else tuple(constraints)
        self._contributions = tuple(contributions)
        self._partition_method: PartitionMethod = partition_method
        self._quad_offset = int(quadrature_order_offset)
        self._global_mesh: Mesh = hierarchy.mesh
        self.problem: DistributedProblem = self._build_problem(
            self._global_mesh, old_space=None, delta=None, repartition=True
        )

    def _build_problem(
        self,
        g_mesh: Mesh,
        *,
        old_mesh: Mesh | None = None,
        old_space: DistributedFunctionSpace | None,
        delta: AdaptationResult | None,
        repartition: bool,
    ) -> DistributedProblem:
        if isinstance(self._physics, RegionPhysics):
            self._physics = RegionPhysics(g_mesh, self._physics.regions)
        sub = _decompose_adapted_mesh(
            g_mesh,
            self._comm,
            old_mesh=old_mesh,
            old_space=old_space,
            delta=delta,
            repartition=repartition,
            partition_method=self._partition_method,
            contributions=self._contributions,
        )
        quad_map = {
            (cb.cell_type, int(cb.degree)): make_quadrature(
                cb.cell_type, max(1, 2 * int(cb.degree) + self._quad_offset)
            )
            for cb in g_mesh.cell_blocks
        }
        dspace = DistributedFunctionSpace(
            sub,
            self._comm,
            n_components=self._physics.n_components,
            quadrature=quad_map if len(quad_map) > 1 else next(iter(quad_map.values())),
            enforce_hanging_constraints=True,
            hierarchy=self.hierarchy,
        )
        return DistributedProblem(
            dspace,
            self._physics,
            dirichlet_bcs=self._dirichlet_bcs,
            neumann_bcs=self._neumann_bcs,
            body_force=self._body_force,
            constraints=self._constraints,
            contributions=self._contributions,
            bcs_are_global=True,
            constraints_are_global=True,
            contributions_are_global=True,
        )

    @property
    def space(self) -> DistributedFunctionSpace:
        return self.problem.space

    @property
    def comm(self) -> Communicator:
        return self._comm

    def solve(
        self, solver: DistributedSolverConfig | None = None, params: Any = None, **kwargs: Any
    ) -> DistributedSolution:
        return self.problem.solve(solver=solver, params=params, **kwargs)

    def adapt(
        self,
        refine_cells: Sequence[int] | Sequence[bool] | np.ndarray = (),
        coarsen_cells: Sequence[int] | Sequence[bool] | np.ndarray = (),
        p_changes: Mapping[int, int] | Sequence[int] | np.ndarray | None = None,
        *,
        refine_mask: np.ndarray | Sequence[bool] | None = None,
        coarsen_mask: np.ndarray | Sequence[bool] | None = None,
        solution: DistributedSolution | jax.Array | None = None,
        repartition: bool = False,
        balance: bool = True,
        max_level: int | None = None,
        min_degree: int = 1,
        max_degree: int = 8,
        coarsen_mode: CoarsenMode = "all_siblings",
    ) -> tuple[AdaptationResult, jax.Array | None]:
        old_mesh = self._global_mesh
        old_space = self.problem.space
        ref_eff = refine_cells if refine_mask is None else refine_mask
        coar_eff = coarsen_cells if coarsen_mask is None else coarsen_mask
        delta = self.hierarchy.adapt(
            refine_cells=ref_eff,
            coarsen_cells=coar_eff,
            p_changes=p_changes,
            balance=balance,
            max_level=max_level,
            min_degree=min_degree,
            max_degree=max_degree,
            coarsen_mode=coarsen_mode,
        )
        new_mesh = delta.mesh
        self._dirichlet_bcs = _remap_dirichlet_bcs_for_mesh(self._dirichlet_bcs, old_mesh, new_mesh)
        self._neumann_bcs = _remap_neumann_bcs_for_mesh(self._neumann_bcs, old_mesh, new_mesh)
        self._global_mesh = new_mesh
        self.problem = self._build_problem(
            new_mesh, old_mesh=old_mesh, old_space=old_space, delta=delta, repartition=repartition
        )
        u_tr = (
            None
            if solution is None
            else transfer_distributed_solution(
                solution,
                old_space,
                self.problem.space,
                delta,
                constraint_plan=self.problem.constraint_plan,
                dirichlet_bcs=self._dirichlet_bcs,
                bcs_are_global=True,
            )
        )
        return delta, u_tr


# ---------------------------------------------------------------------------
# 4. DistributedIncrementalProblem (Changing-DoF SPMD Reuse Engine)
# ---------------------------------------------------------------------------


@dataclass
class _DistLinearCacheAnchor:
    """Per-rank snapshot of assembled linear state for changing-DoF distributed reuse."""

    space: DistributedFunctionSpace
    global_mesh: Mesh
    params: Any
    body_force: Any
    batch_Ke: tuple[jax.Array, ...]
    batch_fe: tuple[jax.Array, ...]
    contrib_edofs_part: tuple[np.ndarray, ...]
    contrib_Ke: tuple[jax.Array, ...]
    K_raw_no_ov: DistributedCSRMatrix
    K_raw_ov: DistributedCSRMatrix | None
    K_sys_last: DistributedCSRMatrix | None = None
    mask_sys_last: np.ndarray | None = None
    preconditioner: Any = None
    prec_key: str = ""
    prec_was_reduced: bool = False


def _enrichment_source_id(enr: Any) -> int:
    return int(getattr(enr, "_source_enrichment_id", id(enr)))


def _local_elem_xfem_sig(ls: Any, loc_c: int, g_vids: np.ndarray) -> Any:
    if not hasattr(ls, "element_to_enrichment_records"):
        return ("std",)
    is_cut = bool(np.isin(loc_c, ls.cut_element_indices))
    recs = ls.element_to_enrichment_records[loc_c]
    if not is_cut and len(recs) == 0:
        return ("std",)
    enrs = ls.enrichments
    rec_sigs = tuple(
        (
            _enrichment_source_id(enrs[r.enrichment_index]),
            int(r.mode_index),
            int(g_vids[r.node_id]) if r.node_id >= 0 else -1,
            bool(int(r.element_id) >= 0),
        )
        for r in recs
    )
    ls_ids = tuple(id(lset) for lset in ls.level_sets) if is_cut else ()
    return ("xfem", is_cut, ls_ids, rec_sigs)


def _compute_kept_global_dofs(
    old_space: DistributedFunctionSpace,
    old_gmesh: Mesh,
    new_space: DistributedFunctionSpace,
    new_gmesh: Mesh,
    kept_old_gcells: np.ndarray,
    kept_new_gcells: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Map persistent global DOFs ``(kept_old_gdofs, kept_new_gdofs, old_gdof_to_new_gdof)``."""
    u_comp = new_space.n_components
    stride = new_space.n_dofs_per_node * u_comp
    if old_space.n_dofs_per_node != new_space.n_dofs_per_node:
        return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int32), {}

    if old_gmesh is new_gmesh:
        kept_ov = np.arange(old_gmesh.n_vertices, dtype=np.int32)
        kept_nv = kept_ov.copy()
    else:
        from scipy.spatial import cKDTree

        old_v = np.asarray(old_gmesh.vertices, dtype=np.float64)
        new_v = np.asarray(new_gmesh.vertices, dtype=np.float64)
        span = float(np.max(np.maximum(np.max(old_v, axis=0) - np.min(old_v, axis=0), 1e-12)))
        dists, idxs = cKDTree(new_v).query(old_v)
        ok = dists <= 1e-11 * span
        kept_ov = np.flatnonzero(ok).astype(np.int32)
        kept_nv = np.asarray(idxs[ok], dtype=np.int32)

    ov_to_nv = {int(ov): int(nv) for ov, nv in zip(kept_ov.tolist(), kept_nv.tolist())}
    oc_to_nc = {
        int(oc): int(nc)
        for oc, nc in zip(kept_old_gcells.tolist(), kept_new_gcells.tolist())
    }

    ko_parts: list[np.ndarray] = []
    kn_parts: list[np.ndarray] = []
    if kept_ov.size > 0:
        slots = np.arange(stride, dtype=np.int32)[None, :]
        ko_parts.append((kept_ov[:, None] * stride + slots).ravel().astype(np.int32))
        kn_parts.append((kept_nv[:, None] * stride + slots).ravel().astype(np.int32))

    if old_space.is_xfem and new_space.is_xfem:
        old_enrs = old_space.local_space.enrichments  # type: ignore[attr-defined]
        new_enrs = new_space.local_space.enrichments  # type: ignore[attr-defined]
        old_rec_lookup: dict[tuple[int, int, int, int], int] = {}
        for r_old in old_space.global_enrichment_records:
            e_id = _enrichment_source_id(old_enrs[r_old.enrichment_index])
            if int(r_old.node_id) >= 0 and int(r_old.node_id) in ov_to_nv:
                old_rec_lookup[(e_id, int(r_old.mode_index), ov_to_nv[int(r_old.node_id)], -1)] = int(
                    r_old.dof_offset
                )
            elif int(r_old.element_id) >= 0 and int(r_old.element_id) in oc_to_nc:
                old_rec_lookup[(e_id, int(r_old.mode_index), -1, oc_to_nc[int(r_old.element_id)])] = int(
                    r_old.dof_offset
                )
        ko_enr: list[int] = []
        kn_enr: list[int] = []
        for r_new in new_space.global_enrichment_records:
            e_id_n = _enrichment_source_id(new_enrs[r_new.enrichment_index])
            key = (
                e_id_n,
                int(r_new.mode_index),
                int(r_new.node_id) if int(r_new.node_id) >= 0 else -1,
                int(r_new.element_id) if int(r_new.element_id) >= 0 else -1,
            )
            old_off = old_rec_lookup.get(key)
            if old_off is not None:
                for c in range(u_comp):
                    ko_enr.append(old_off + c)
                    kn_enr.append(int(r_new.dof_offset) + c)
        if ko_enr:
            ko_parts.append(np.asarray(ko_enr, dtype=np.int32))
            kn_parts.append(np.asarray(kn_enr, dtype=np.int32))

    ko_all = np.concatenate(ko_parts) if ko_parts else np.empty((0,), dtype=np.int32)
    kn_all = np.concatenate(kn_parts) if kn_parts else np.empty((0,), dtype=np.int32)
    gdof_map = {int(o): int(n) for o, n in zip(ko_all.tolist(), kn_all.tolist())}
    return ko_all, kn_all, gdof_map


def _update_or_build_distributed_preconditioner(
    prec_name: str,
    K_sys: DistributedCSRMatrix,
    part_sys: DistributedPartition,
    comm: Communicator,
    *,
    block_size: int,
    constrained_mask: jax.Array | None,
    was_reduced: bool,
    anchor: _DistLinearCacheAnchor | None,
) -> tuple[Any, int, int]:
    """Build or incrementally update a distributed JAX preconditioner after lockstep CSR assembly."""
    key = prec_name.strip().lower()
    if key == "auto":
        key = "block_jacobi" if int(block_size) > 1 else "jacobi"
    n_own = int(part_sys.n_owned)
    if key == "none":
        prec = build_distributed_jax_preconditioner("none", K_sys, part_sys, comm)
        return prec, 0, 0

    prev_prec = None if anchor is None else anchor.preconditioner
    prev_K = None if anchor is None else anchor.K_sys_last
    prev_mask = None if anchor is None else anchor.mask_sys_last
    mask_np = (
        np.zeros((n_own,), dtype=bool)
        if constrained_mask is None
        else np.asarray(constrained_mask, dtype=bool)
    )

    if (
        prev_prec is not None
        and prev_K is not None
        and anchor is not None
        and anchor.prec_key == key
    ):
        if key in ("subdomain_jacobi", "additive_schwarz", "ras") and isinstance(
            prev_prec, DistributedAdditiveSchwarzPreconditioner
        ):
            from jetsci.distributed.operators import _apply_dirichlet_square_csr

            ov_i = int(prev_prec.overlap)
            if ov_i == 0:
                sub_mat_c = K_sys.diag_csr
                sub_m_c = (
                    None
                    if constrained_mask is None
                    else jnp.asarray(constrained_mask, dtype=jnp.bool_)
                )
            else:
                if constrained_mask is not None:
                    own_m_j = jnp.asarray(constrained_mask, dtype=jnp.bool_)
                    hal_m_j = halo_exchange_forward(
                        own_m_j.astype(jnp.int32), part_sys.halo_plan, comm
                    ).astype(jnp.bool_)
                    sub_m_c = jnp.concatenate([own_m_j, hal_m_j], axis=0)
                else:
                    sub_m_c = None
                sub_mat_c = (
                    K_sys.local_overlap_csr
                    if K_sys.local_overlap_csr is not None
                    else K_sys.diag_csr
                )
            if sub_m_c is not None:
                sub_mat_c = _apply_dirichlet_square_csr(sub_mat_c, sub_m_c)
            prev_sub = prev_prec.sub_csr
            ov_changed = not (
                prev_sub is not None
                and part_sys.n_owned == prev_prec.partition.n_owned
                and (ov_i == 0 or part_sys.n_halo == prev_prec.partition.n_halo)
                and sub_mat_c.shape == prev_sub.shape
                and sub_mat_c.nnz == prev_sub.nnz
                and np.array_equal(np.asarray(sub_mat_c.indptr), np.asarray(prev_sub.indptr))
                and np.array_equal(np.asarray(sub_mat_c.indices), np.asarray(prev_sub.indices))
                and bool(
                    np.allclose(
                        np.asarray(sub_mat_c.data),
                        np.asarray(prev_sub.data),
                        rtol=0.0,
                        atol=1e-13,
                    )
                )
            )
            return prev_prec.update_incremental(
                K_sys,
                constrained_mask=constrained_mask,
                overlap_changed=ov_changed,
            )

    if (
        prev_prec is not None
        and prev_K is not None
        and anchor is not None
        and anchor.prec_key == key
        and anchor.prec_was_reduced == was_reduced
    ):
        old_gids = prev_K.partition.owned_global_ids
        new_gids = part_sys.owned_global_ids
        # Match owned partition DOFs when global IDs match or via exact diagonal/block equality
        if key == "jacobi" and isinstance(prev_prec, DistributedJacobiPreconditioner):
            old_diag = np.asarray(prev_K.diagonal(), dtype=np.float64)
            new_diag = np.asarray(K_sys.diagonal(), dtype=np.float64)
            old_pos = {int(g): i for i, g in enumerate(old_gids.tolist())}
            ko_b, kn_b, dirty_b = [], [], []
            for ni, ng in enumerate(new_gids.tolist()):
                oi = old_pos.get(int(ng))
                if (
                    oi is not None
                    and prev_mask is not None
                    and bool(prev_mask[oi]) == bool(mask_np[ni])
                    and abs(float(old_diag[oi]) - float(new_diag[ni])) <= 1e-13 * max(1.0, abs(float(new_diag[ni])))
                ):
                    ko_b.append(oi)
                    kn_b.append(ni)
                else:
                    dirty_b.append(ni)
            return prev_prec.update_incremental(
                K_sys,
                np.asarray(ko_b, dtype=np.int32),
                np.asarray(kn_b, dtype=np.int32),
                np.asarray(dirty_b, dtype=np.int32),
                constrained_mask=constrained_mask,
            )

        if (
            key == "block_jacobi"
            and isinstance(prev_prec, DistributedBlockJacobiPreconditioner)
            and prev_prec.block_size == int(block_size)
        ):
            u = int(block_size)
            old_blks = np.asarray(prev_K.extract_nodal_blocks(u), dtype=np.float64)
            new_blks = np.asarray(K_sys.extract_nodal_blocks(u), dtype=np.float64)
            old_pos = {int(g): i for i, g in enumerate(old_gids.tolist())}
            ko_b, kn_b, dirty_b = [], [], []
            for nb_i in range(new_blks.shape[0]):
                base_n = nb_i * u
                oi0 = old_pos.get(int(new_gids[base_n]))
                if (
                    oi0 is not None
                    and (oi0 % u) == 0
                    and (oi0 // u) < old_blks.shape[0]
                    and all(old_pos.get(int(new_gids[base_n + c])) == oi0 + c for c in range(u))
                    and prev_mask is not None
                    and np.array_equal(prev_mask[oi0 : oi0 + u], mask_np[base_n : base_n + u])
                    and np.allclose(old_blks[oi0 // u], new_blks[nb_i], rtol=0.0, atol=1e-13)
                ):
                    ko_b.append(oi0 // u)
                    kn_b.append(nb_i)
                else:
                    dirty_b.append(nb_i)
            return prev_prec.update_incremental(
                K_sys,
                np.asarray(ko_b, dtype=np.int32),
                np.asarray(kn_b, dtype=np.int32),
                np.asarray(dirty_b, dtype=np.int32),
                constrained_mask=constrained_mask,
            )

    prec = build_distributed_jax_preconditioner(
        key,
        K_sys,
        part_sys,
        comm,
        block_size=block_size,
        constrained_mask=constrained_mask,
    )
    n_comp = (
        1
        if key in ("subdomain_jacobi", "additive_schwarz", "ras")
        else (n_own // max(int(block_size), 1) if key == "block_jacobi" else n_own)
    )
    return prec, 0, int(n_comp)


def _split_xfem_interface_contributions(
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

    base_out: list[ElementContribution] = []
    if_out: list[Any] = []
    sb_jump_groups: dict[tuple[Any, ...], set[int]] = {}
    sb_nit_groups: dict[tuple[Any, ...], set[int]] = {}

    for c in contributions:
        if c is None:
            continue
        if callable(c) and not isinstance(c, ElementContribution):
            if_out.append(c)
        elif isinstance(c, (InterfaceJumpContribution, NitscheInterfaceContribution)):
            if_out.append(c)
        elif isinstance(c, _SingleBatchInterfaceJumpContribution):
            gkey = (
                id(c.space),
                id(c.physics),
                id(c.jump_value),
                id(c.flux_jump),
                float(c.penalty),
                bool(c.enforce_jump),
                id(c.cohesive_fn),
                id(c._fixed_physics_params),
            )
            seen_b = sb_jump_groups.get(gkey)
            if seen_b is None or id(c.batch) in seen_b:
                sb_jump_groups[gkey] = {id(c.batch)}
                if_out.append(c)
            else:
                seen_b.add(id(c.batch))
        elif isinstance(c, _SingleBatchNitscheInterfaceContribution):
            gkey = (
                id(c.space),
                id(c.physics),
                id(c.value),
                float(c.penalty),
                str(c.side),
                id(c._fixed_physics_params),
            )
            seen_b = sb_nit_groups.get(gkey)
            if seen_b is None or id(c.batch) in seen_b:
                sb_nit_groups[gkey] = {id(c.batch)}
                if_out.append(c)
            else:
                seen_b.add(id(c.batch))
        else:
            base_out.append(c)
    return tuple(base_out), tuple(if_out)


def _resolve_dist_interface_contribs(
    raw_contribs: Sequence[Any],
    dspace: DistributedFunctionSpace,
    physics: PhysicsModel,
) -> tuple[tuple[ElementContribution, ...], bool | None]:
    if not raw_contribs:
        return (), None
    import inspect

    from ..xfem.interface import (
        InterfaceJumpContribution,
        NitscheInterfaceContribution,
        _SingleBatchInterfaceJumpContribution,
        _SingleBatchNitscheInterfaceContribution,
    )

    ls = dspace.local_space
    adapted_phys = adapt_physics_for_subdomain(physics, dspace)
    resolved: list[ElementContribution] = []
    any_local = False
    for item in raw_contribs:
        if callable(item) and not isinstance(item, ElementContribution):
            n_pos = sum(
                1
                for p in inspect.signature(item).parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            )
            obj = item(ls, adapted_phys) if n_pos >= 2 else item(ls)
            any_local = True
        elif isinstance(item, InterfaceJumpContribution):
            if item.space is not ls or item.physics is not adapted_phys:
                obj = InterfaceJumpContribution(
                    ls,  # type: ignore[arg-type]
                    adapted_phys,
                    jump_value=item.jump_value,
                    flux_jump=item.flux_jump,
                    penalty=item.penalty,
                    enforce_jump=item.enforce_jump,
                    cohesive_fn=item.cohesive_fn,
                )
            else:
                obj = item
            any_local = True
        elif isinstance(item, NitscheInterfaceContribution):
            if item.space is not ls or item.physics is not adapted_phys:
                obj = NitscheInterfaceContribution(
                    ls,  # type: ignore[arg-type]
                    adapted_phys,
                    value=item.value,
                    penalty=item.penalty,
                    side=item.side,
                )
            else:
                obj = item
            any_local = True
        elif isinstance(item, _SingleBatchInterfaceJumpContribution):
            obj = InterfaceJumpContribution(
                ls,  # type: ignore[arg-type]
                adapted_phys,
                jump_value=item.jump_value,
                flux_jump=item.flux_jump,
                penalty=item.penalty,
                enforce_jump=item.enforce_jump,
                cohesive_fn=item.cohesive_fn,
                physics_params=item._fixed_physics_params,
            )
            any_local = True
        elif isinstance(item, _SingleBatchNitscheInterfaceContribution):
            obj = NitscheInterfaceContribution(
                ls,  # type: ignore[arg-type]
                adapted_phys,
                value=item.value,
                penalty=item.penalty,
                side=item.side,
                physics_params=item._fixed_physics_params,
            )
            any_local = True
        else:
            obj = item
            if getattr(obj, "space", None) is ls:
                any_local = True
        resolved.append(obj)
    return tuple(resolved), (False if any_local else None)


def _transfer_dist_warm_u_for_xfem(
    old_space: DistributedFunctionSpace,
    new_space: DistributedFunctionSpace,
    gmesh: Mesh,
    u_old_owned: jax.Array,
    prob: DistributedProblem,
) -> jax.Array:
    """Map ``u_old_owned`` across kept global DOFs onto ``new_space`` for warm-starting."""
    n_gc = int(new_space.subdomain.n_global_cells)
    c_id = np.arange(n_gc, dtype=np.int32)
    _, _, gdof_map = _compute_kept_global_dofs(
        old_space, gmesh, new_space, gmesh, c_id, c_id
    )
    my_pkt = (
        old_space.dof_partition.owned_global_ids.astype(np.int32),
        np.asarray(u_old_owned, dtype=np.float64),
    )
    all_pkts = _allgather_pyobj(new_space.comm, my_pkt)
    new_val_by_gdof: dict[int, float] = {}
    for ogids_r, uvals_r in all_pkts:
        for og, uv in zip(ogids_r.tolist(), uvals_r.tolist()):
            ng = gdof_map.get(int(og))
            if ng is not None:
                new_val_by_gdof[int(ng)] = float(uv)

    new_ogids = new_space.dof_partition.owned_global_ids
    u_new_np = np.zeros((new_space.n_owned,), dtype=np.float64)
    for ni, ng in enumerate(new_ogids.tolist()):
        v = new_val_by_gdof.get(int(ng))
        if v is not None:
            u_new_np[ni] = v
    u_own_raw = jnp.asarray(u_new_np, dtype=jnp.float64)
    if prob.constraint_plan is not None:
        return prob.constraint_plan.prolongate(
            prob.constraint_plan.reduce_initial_guess(u_own_raw)
        )
    return jnp.where(
        prob.compiled_dirichlet.owned_constrained_mask,
        prob.compiled_dirichlet.owned_full_values,
        u_own_raw,
    )


class DistributedIncrementalProblem:
    """Distributed changing-DoF FEM/AMR/XFEM workspace with SPMD lockstep incremental reuse."""

    def __init__(
        self,
        space: DistributedFunctionSpace,
        physics: PhysicsModel,
        dirichlet_bcs: Sequence[DirichletBC] = (),
        neumann_bcs: Sequence[NeumannBC] = (),
        body_force: Any = None,
        constraints: Sequence[MultiPointConstraint | PeriodicBC] | None = None,
        *,
        contributions: Sequence[ElementContribution] = (),
        bcs_are_global: bool = False,
        constraints_are_global: bool | None = None,
        contributions_are_global: bool | None = None,
        enforce_hanging_constraints: bool = True,
        hierarchy: AdaptiveMesh | None = None,
        global_mesh: Mesh | None = None,
    ) -> None:
        self._comm: Communicator = space.comm
        self._space: DistributedFunctionSpace = space
        self.physics: PhysicsModel = physics
        self.dirichlet_bcs: tuple[DirichletBC, ...] = tuple(dirichlet_bcs)
        self.neumann_bcs: tuple[NeumannBC, ...] = tuple(neumann_bcs)
        self.body_force: Any = body_force
        hang_set = set(space.hanging_constraints)
        self._user_constraints: tuple[MultiPointConstraint | PeriodicBC, ...] = (
            ()
            if constraints is None
            else tuple(
                c
                for c in constraints
                if not (isinstance(c, MultiPointConstraint) and c in hang_set)
            )
        )
        base_c, raw_if_c = _split_xfem_interface_contributions(contributions)
        self._base_contributions: tuple[ElementContribution, ...] = base_c
        self._raw_interface_contributions: tuple[Any, ...] = raw_if_c
        self._bcs_are_global: bool = bool(bcs_are_global)
        self._constraints_are_global: bool | None = constraints_are_global
        self._contributions_are_global: bool | None = contributions_are_global
        self._enforce_hanging_constraints: bool = bool(enforce_hanging_constraints)
        self._hierarchy: AdaptiveMesh | None = (
            hierarchy if hierarchy is not None else space.hierarchy
        )
        if global_mesh is not None:
            self._global_mesh: Mesh = global_mesh
        elif self._hierarchy is not None:
            self._global_mesh = self._hierarchy.mesh
        else:
            from .problem import _reconstruct_global_mesh_and_space

            self._global_mesh, _, _ = _reconstruct_global_mesh_and_space(space, None)

        self._enrichments: tuple[XFEMEnrichment, ...] = (
            tuple(space.local_space.enrichments) if space.is_xfem else ()  # type: ignore[attr-defined]
        )
        self._level_set: Any = (
            (
                space.local_space.level_sets[0]  # type: ignore[attr-defined]
                if space.local_space.level_sets  # type: ignore[attr-defined]
                else None
            )
            if space.is_xfem
            else None
        )
        self._cut_quad_degree: int | Mapping[Any, int] | None = None
        self._n_subrefinements: int | None = (
            int(space.local_space.n_subrefinements) if space.is_xfem else None  # type: ignore[attr-defined]
        )
        self._snap_tol: float = (
            float(space.local_space._snap_tol) if space.is_xfem else 1e-12  # type: ignore[attr-defined]
        )
        self._elements_are_global: bool = True

        self._problem: DistributedProblem = self._build_distributed_problem()
        self._anchor: _DistLinearCacheAnchor | None = None
        n_gc = int(space.subdomain.n_global_cells)
        self._kept_old_gcells: np.ndarray = np.arange(n_gc, dtype=np.int32)
        self._kept_new_gcells: np.ndarray = np.arange(n_gc, dtype=np.int32)
        self._pending_local_geom_evals: int = int(space.local_space.n_elements)
        self._warm_u: jax.Array | None = None
        self._local_stats: ReuseStats | None = None
        self._global_stats: ReuseStats | None = None
        self._last_solution: DistributedSolution | None = None
        self._last_adaptation: AdaptationResult | None = None
        self._petsc_linear_solver: DistributedPETScLinearSolver | None = None
        self._petsc_nonlinear_solver: DistributedPETScNonlinearSolver | None = None

    @classmethod
    def from_problem(
        cls,
        problem: Any,
        *,
        comm: Communicator,
        partition_method: PartitionMethod = "graph",
        decomposition: DomainDecomposition | None = None,
        hierarchy: AdaptiveMesh | None = None,
    ) -> DistributedIncrementalProblem:
        dprob = DistributedProblem.from_problem(
            problem,
            comm=comm,
            partition_method=partition_method,
            decomposition=decomposition,
        )
        orig_hang = set(getattr(problem.space, "hanging_constraints", ()))
        dspace_hang = set(dprob.space.hanging_constraints)
        all_hang = orig_hang | dspace_hang
        user_constraints = tuple(
            c
            for c in problem.constraints
            if not (isinstance(c, MultiPointConstraint) and c in all_hang)
        )
        raw_contribs = getattr(problem, "_raw_contributions", problem.contributions)
        return cls(
            dprob.space,
            problem.physics,
            dirichlet_bcs=problem.dirichlet_bcs,
            neumann_bcs=problem.neumann_bcs,
            body_force=problem.body_force,
            constraints=user_constraints,
            contributions=raw_contribs,
            bcs_are_global=True,
            constraints_are_global=True,
            contributions_are_global=True,
            enforce_hanging_constraints=getattr(problem, "enforce_hanging_constraints", True),
            hierarchy=hierarchy if hierarchy is not None else getattr(problem.space, "hierarchy", None),
            global_mesh=problem.space.mesh,
        )

    @classmethod
    def from_subdomain(
        cls,
        subdomain: SubdomainMesh,
        physics: PhysicsModel,
        *,
        comm: Communicator,
        n_components: int | None = None,
        dirichlet_bcs: Sequence[DirichletBC] = (),
        neumann_bcs: Sequence[NeumannBC] = (),
        body_force: Any = None,
        constraints: Sequence[MultiPointConstraint | PeriodicBC] | None = None,
        contributions: Sequence[ElementContribution] = (),
        bcs_are_global: bool = False,
        constraints_are_global: bool | None = None,
        contributions_are_global: bool | None = None,
        space_kwargs: Mapping[str, Any] | None = None,
        enforce_hanging_constraints: bool = True,
        hierarchy: AdaptiveMesh | None = None,
    ) -> DistributedIncrementalProblem:
        dprob = DistributedProblem.from_subdomain(
            subdomain,
            physics,
            comm=comm,
            n_components=n_components,
            dirichlet_bcs=dirichlet_bcs,
            neumann_bcs=neumann_bcs,
            body_force=body_force,
            constraints=constraints,
            contributions=contributions,
            enforce_hanging_constraints=enforce_hanging_constraints,
            bcs_are_global=bcs_are_global,
            constraints_are_global=constraints_are_global,
            contributions_are_global=contributions_are_global,
            space_kwargs=space_kwargs,
        )
        return cls(
            dprob.space,
            physics,
            dirichlet_bcs=dirichlet_bcs,
            neumann_bcs=neumann_bcs,
            body_force=body_force,
            constraints=constraints,
            contributions=contributions,
            bcs_are_global=bcs_are_global,
            constraints_are_global=constraints_are_global,
            contributions_are_global=contributions_are_global,
            enforce_hanging_constraints=enforce_hanging_constraints,
            hierarchy=hierarchy,
        )

    def _build_distributed_problem(self) -> DistributedProblem:
        if self._space.is_xfem and self._raw_interface_contributions:
            if_contribs, is_glob_if = _resolve_dist_interface_contribs(
                self._raw_interface_contributions, self._space, self.physics
            )
            all_contribs = (*self._base_contributions, *if_contribs)
            c_glob: bool | None = (
                None if is_glob_if is False else self._contributions_are_global
            )
        else:
            all_contribs = self._base_contributions
            c_glob = self._contributions_are_global
        return DistributedProblem(
            self._space,
            self.physics,
            dirichlet_bcs=self.dirichlet_bcs,
            neumann_bcs=self.neumann_bcs,
            body_force=self.body_force,
            constraints=self._user_constraints,
            contributions=all_contribs,
            enforce_hanging_constraints=self._enforce_hanging_constraints,
            bcs_are_global=self._bcs_are_global,
            constraints_are_global=self._constraints_are_global,
            contributions_are_global=c_glob,
        )


    @property
    def space(self) -> DistributedFunctionSpace:
        return self._space

    @property
    def comm(self) -> Communicator:
        return self._comm

    @property
    def problem(self) -> DistributedProblem:
        return self._problem

    @property
    def hierarchy(self) -> AdaptiveMesh | None:
        return self._hierarchy

    @property
    def n_dofs_global(self) -> int:
        return self._space.n_dofs_global

    @property
    def n_owned(self) -> int:
        return self._space.n_owned

    @property
    def reuse_stats(self) -> ReuseStats | None:
        return self._global_stats

    @property
    def last_stats(self) -> ReuseStats | None:
        return self._global_stats

    @property
    def local_reuse_stats(self) -> ReuseStats | None:
        return self._local_stats

    @property
    def last_solution(self) -> DistributedSolution | None:
        return self._last_solution

    @property
    def last_adaptation(self) -> AdaptationResult | None:
        return self._last_adaptation

    def _record_stats_collective(self, local_stats: ReuseStats) -> None:
        self._local_stats = local_stats
        pkts = _allgather_pyobj(
            self._comm,
            (
                int(local_stats.total_elements),
                int(local_stats.recomputed_elements),
                int(local_stats.reused_elements),
                int(local_stats.geometry_evaluations),
                int(local_stats.stiffness_evaluations),
                int(local_stats.residual_evaluations),
                int(local_stats.reused_preconditioner_blocks),
                int(local_stats.recomputed_preconditioner_blocks),
            ),
        )
        self._global_stats = ReuseStats(
            total_elements=sum(p[0] for p in pkts),
            recomputed_elements=sum(p[1] for p in pkts),
            reused_elements=sum(p[2] for p in pkts),
            geometry_evaluations=sum(p[3] for p in pkts),
            stiffness_evaluations=sum(p[4] for p in pkts),
            residual_evaluations=sum(p[5] for p in pkts),
            reused_preconditioner_blocks=sum(p[6] for p in pkts),
            recomputed_preconditioner_blocks=sum(p[7] for p in pkts),
        )

    def _compose_kept_gcells(
        self, step_old_gc: np.ndarray, step_new_gc: np.ndarray
    ) -> None:
        if self._anchor is None:
            self._kept_old_gcells = step_old_gc.astype(np.int32)
            self._kept_new_gcells = step_new_gc.astype(np.int32)
            return
        cur_new_to_anc = {
            int(nc): int(ac)
            for ac, nc in zip(self._kept_old_gcells.tolist(), self._kept_new_gcells.tolist())
        }
        next_anc: list[int] = []
        next_new: list[int] = []
        for o_step, n_step in zip(step_old_gc.tolist(), step_new_gc.tolist()):
            anc_c = cur_new_to_anc.get(int(o_step))
            if anc_c is not None:
                next_anc.append(anc_c)
                next_new.append(int(n_step))
        self._kept_old_gcells = np.asarray(next_anc, dtype=np.int32)
        self._kept_new_gcells = np.asarray(next_new, dtype=np.int32)

    def enrich(
        self,
        enrichments: XFEMEnrichment | Sequence[XFEMEnrichment],
        *,
        physics: PhysicsModel | None = None,
        dirichlet_bcs: Sequence[DirichletBC] | None = None,
        neumann_bcs: Sequence[NeumannBC] | None = None,
        body_force: Any = None,
        interface_contributions: Sequence[Any] | None = None,
        quadrature_degree: int | Mapping[Any, int] | None = None,
        cut_quadrature_degree: int | Mapping[Any, int] | None = None,
        n_subrefinements: int | None = None,
        snap_tol: float = 1e-12,
        level_set: LevelSetGeometry | Sequence[LevelSetGeometry] | None = None,
        elements_are_global: bool = True,
        append: bool = False,
    ) -> DistributedIncrementalProblem:
        """Transition to or update distributed ``XFEMSpace`` recomputing only dirty/cut elements."""
        old_space = self._space
        enr_in = (
            (enrichments,)
            if isinstance(enrichments, XFEMEnrichment)
            else tuple(enrichments)
        )
        enr_full = (*self._enrichments, *enr_in) if (append and self._enrichments) else enr_in
        qdeg_eff = cut_quadrature_degree if cut_quadrature_degree is not None else quadrature_degree

        if physics is not None and physics is not self.physics:
            self.physics = physics
            self._anchor = None
        if dirichlet_bcs is not None:
            self.dirichlet_bcs = tuple(dirichlet_bcs)
        if neumann_bcs is not None:
            self.neumann_bcs = tuple(neumann_bcs)
        if body_force is not None:
            self.body_force = body_force

        sub = self._space.subdomain
        quad_map = {
            (b.cell_type, int(b.degree)): b.quadrature for b in self._space.base_batches
        }
        new_space = DistributedFunctionSpace(
            sub,
            self._comm,
            n_components=self.physics.n_components,
            quadrature=quad_map if quad_map else None,
            quadrature_degree=qdeg_eff,
            enrichments=enr_full,
            level_set=level_set if level_set is not None else self._level_set,
            n_subrefinements=n_subrefinements,
            snap_tol=snap_tol,
            enforce_hanging_constraints=self._enforce_hanging_constraints,
            hierarchy=self._hierarchy,
            elements_are_global=elements_are_global,
            validate_basis=False,
            validate_quadrature=False,
        )
        n_mod_loc = (
            int(new_space.local_space.modified_element_indices.shape[0])  # type: ignore[attr-defined]
            if new_space.is_xfem
            else 0
        )
        self._enrichments = enr_full
        if level_set is not None:
            self._level_set = (
                level_set
                if isinstance(level_set, LevelSetGeometry) or not isinstance(level_set, Sequence)
                else (level_set[0] if len(level_set) == 1 else tuple(level_set))
            )
        elif new_space.is_xfem and self._level_set is None:
            ls_now = new_space.local_space.level_sets  # type: ignore[attr-defined]
            self._level_set = ls_now[0] if ls_now else None
        self._cut_quad_degree = qdeg_eff
        self._n_subrefinements = n_subrefinements
        self._snap_tol = float(snap_tol)
        self._elements_are_global = bool(elements_are_global)
        if interface_contributions is not None:
            if append and self._raw_interface_contributions and interface_contributions:
                self._raw_interface_contributions = (
                    *self._raw_interface_contributions,
                    *tuple(interface_contributions),
                )
            else:
                self._raw_interface_contributions = tuple(interface_contributions)
        self._space = new_space
        self._problem = self._build_distributed_problem()
        self._pending_local_geom_evals += n_mod_loc

        if self._warm_u is not None:
            self._warm_u = _transfer_dist_warm_u_for_xfem(
                old_space, new_space, self._global_mesh, self._warm_u, self._problem
            )
        elif self._last_solution is not None and self._last_solution.space is old_space:
            self._warm_u = _transfer_dist_warm_u_for_xfem(
                old_space,
                new_space,
                self._global_mesh,
                self._last_solution.u_owned,
                self._problem,
            )

        n_loc_tot = int(new_space.local_space.n_elements)
        n_loc_reu = max(0, n_loc_tot - n_mod_loc) if self._last_solution is not None else 0
        self._record_stats_collective(
            ReuseStats(
                total_elements=n_loc_tot,
                recomputed_elements=n_loc_tot - n_loc_reu,
                reused_elements=n_loc_reu,
                geometry_evaluations=self._pending_local_geom_evals,
                stiffness_evaluations=0,
                residual_evaluations=0,
            )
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
        elements_are_global: bool = True,
        append: bool = False,
        **enrich_kwargs: Any,
    ) -> DistributedIncrementalProblem:
        """Enrich specified global (or local) ``element_indices`` with custom localized ``fn``."""
        from ..xfem.enrichment import CustomEnrichment

        custom_enr = CustomEnrichment(
            fn,
            grad_fn=grad_fn,
            elements=element_indices,
            cell_local=cell_local,
            multiply_by_bubble=multiply_by_bubble,
            support_tol=support_tol,
        )
        return self.enrich(
            custom_enr,
            elements_are_global=elements_are_global,
            append=append,
            **enrich_kwargs,
        )

    def update_enrichment(
        self,
        enrichments: XFEMEnrichment | Sequence[XFEMEnrichment],
        **enrich_kwargs: Any,
    ) -> DistributedIncrementalProblem:
        """Replace active XFEM enrichments and incrementally update changed elements."""
        return self.enrich(enrichments, append=False, **enrich_kwargs)

    def adapt(
        self,
        refine_cells: Sequence[int] | Sequence[bool] | np.ndarray = (),
        coarsen_cells: Sequence[int] | Sequence[bool] | np.ndarray = (),
        p_changes: Mapping[int, int] | Sequence[int] | np.ndarray | None = None,
        *,
        refine_mask: np.ndarray | Sequence[bool] | None = None,
        coarsen_mask: np.ndarray | Sequence[bool] | None = None,
        repartition: bool = False,
        partition_method: PartitionMethod = "graph",
        balance: bool = True,
        max_level: int | None = None,
        min_degree: int = 1,
        max_degree: int = 8,
        coarsen_mode: CoarsenMode = "all_siblings",
        dirichlet_bcs: Sequence[DirichletBC] | None = None,
        neumann_bcs: Sequence[NeumannBC] | None = None,
    ) -> AdaptationResult:
        """Execute distributed $h$-/$p$-/$hp$-adaptation reusing untouched elements & ranks."""
        if self._hierarchy is None:
            self._hierarchy = AdaptiveMesh(self._global_mesh)
        old_gmesh = self._global_mesh
        old_space = self._space
        ref_eff = refine_cells if refine_mask is None else refine_mask
        coar_eff = coarsen_cells if coarsen_mask is None else coarsen_mask

        delta = self._hierarchy.adapt(
            refine_cells=ref_eff,
            coarsen_cells=coar_eff,
            p_changes=p_changes,
            balance=balance,
            max_level=max_level,
            min_degree=min_degree,
            max_degree=max_degree,
            coarsen_mode=coarsen_mode,
        )
        self._last_adaptation = delta
        if not delta.has_topology_or_degree_change and delta.mesh is old_gmesh:
            n_loc_same = int(old_space.local_space.n_elements)
            n_reu_same = n_loc_same if self._last_solution is not None else 0
            self._record_stats_collective(
                ReuseStats(
                    total_elements=n_loc_same,
                    recomputed_elements=n_loc_same - n_reu_same,
                    reused_elements=n_reu_same,
                    geometry_evaluations=self._pending_local_geom_evals,
                    stiffness_evaluations=0,
                    residual_evaluations=0,
                )
            )
            return delta

        new_gmesh = delta.mesh
        if isinstance(self.physics, RegionPhysics):
            self.physics = RegionPhysics(new_gmesh, self.physics.regions)

        if dirichlet_bcs is not None:
            self.dirichlet_bcs = tuple(dirichlet_bcs)
        elif self._bcs_are_global:
            self.dirichlet_bcs = _remap_dirichlet_bcs_for_mesh(
                self.dirichlet_bcs, old_gmesh, new_gmesh
            )
        if neumann_bcs is not None:
            self.neumann_bcs = tuple(neumann_bcs)
        elif self._bcs_are_global:
            self.neumann_bcs = _remap_neumann_bcs_for_mesh(
                self.neumann_bcs, old_gmesh, new_gmesh
            )

        new_sub = _decompose_adapted_mesh(
            new_gmesh,
            self._comm,
            old_mesh=old_gmesh,
            old_space=old_space,
            delta=delta,
            repartition=repartition,
            partition_method=partition_method,
            contributions=self._base_contributions if self._contributions_are_global else (),
        )
        new_space = DistributedFunctionSpace(
            new_sub,
            self._comm,
            n_components=self.physics.n_components,
            quadrature_degree=self._cut_quad_degree,
            enrichments=self._enrichments,
            level_set=self._level_set,
            n_subrefinements=self._n_subrefinements,
            snap_tol=self._snap_tol,
            enforce_hanging_constraints=self._enforce_hanging_constraints,
            hierarchy=self._hierarchy,
            elements_are_global=self._elements_are_global,
            validate_basis=False,
            validate_quadrature=False,
        )
        self._compose_kept_gcells(delta.kept_old_cell_idx, delta.kept_new_cell_idx)
        kept_new_set = set(delta.kept_new_cell_idx.tolist())
        n_dirty_loc = sum(
            1 for gc in new_sub.global_cell_ids.tolist() if int(gc) not in kept_new_set
        )
        self._pending_local_geom_evals += n_dirty_loc
        self._global_mesh = new_gmesh
        self._space = new_space
        self._problem = self._build_distributed_problem()

        if self._warm_u is not None:
            self._warm_u = transfer_distributed_solution(
                self._warm_u,
                old_space,
                new_space,
                delta,
                constraint_plan=self._problem.constraint_plan,
                dirichlet_bcs=self.dirichlet_bcs,
                bcs_are_global=self._bcs_are_global,
            )
        elif self._last_solution is not None:
            self._warm_u = transfer_distributed_solution(
                self._last_solution,
                old_space,
                new_space,
                delta,
                constraint_plan=self._problem.constraint_plan,
                dirichlet_bcs=self.dirichlet_bcs,
                bcs_are_global=self._bcs_are_global,
            )

        n_loc_tot = int(new_space.local_space.n_elements)
        n_loc_reu = max(0, n_loc_tot - n_dirty_loc) if self._last_solution is not None else 0
        self._record_stats_collective(
            ReuseStats(
                total_elements=n_loc_tot,
                recomputed_elements=n_loc_tot - n_loc_reu,
                reused_elements=n_loc_reu,
                geometry_evaluations=self._pending_local_geom_evals,
                stiffness_evaluations=0,
                residual_evaluations=0,
            )
        )
        return delta


    def _assemble_linear_incremental_core(
        self,
        params: Any,
        *,
        include_overlap: bool,
    ) -> tuple[DistributedCSRMatrix, jax.Array, int, int, int]:
        from ..fem.incremental import _pytrees_equal

        prob = self._problem
        space = self._space
        comm = self._comm
        ls = space.local_space
        sub = space.subdomain
        p_eff = self.physics.default_params() if params is None else params
        p_loc = adapt_subdomain_params(prob.adapted_physics, p_eff, space)
        bf_loc = unwrap_subdomain_body_force(self.body_force, space)

        loc_can_inc = (
            self._anchor is not None
            and not space.has_condensed_interior
            and _pytrees_equal(self._anchor.params, p_eff)
            and (
                self._anchor.body_force is self.body_force
                or (
                    not callable(self._anchor.body_force)
                    and not callable(self.body_force)
                    and _pytrees_equal(self._anchor.body_force, self.body_force)
                )
            )
        )
        can_inc = all(bool(f) for f in _allgather_pyobj(comm, loc_can_inc))

        n_loc_elems = int(ls.n_elements)
        u_comp = space.n_components
        cp_tup = prob.default_contrib_params()
        contrib_edofs = tuple(c.elem_dofs_np for c in prob.adapted_contributions)
        contrib_Ke = tuple(
            c.assemble_element_stiffness(None, cp_i, None)
            for c, cp_i in zip(prob.adapted_contributions, cp_tup)
        )

        if not can_inc:
            batch_Ke: list[jax.Array] = []
            batch_fe: list[jax.Array] = []
            for b_i, batch in enumerate(ls.batches):
                full_idx = np.arange(batch.n_elements, dtype=np.int32)
                batch_Ke.append(
                    _assemble_subset_element_stiffness(
                        ls, batch, b_i, prob.adapted_physics, p_loc, full_idx
                    )
                )
                batch_fe.append(_assemble_subset_body_load(ls, batch, b_i, bf_loc, full_idx))
            if include_overlap:
                K_raw_ov = assemble_distributed_csr(
                    (*batch_Ke, *contrib_Ke), prob._csr_plan_overlap, comm  # type: ignore[arg-type]
                )
                K_raw_no_ov = DistributedCSRMatrix(
                    diag_csr=K_raw_ov.diag_csr,
                    offd_csr=K_raw_ov.offd_csr,
                    partition=K_raw_ov.partition,
                    comm=comm,
                    local_overlap_csr=None,
                )
            else:
                K_raw_no_ov = assemble_distributed_csr(
                    (*batch_Ke, *contrib_Ke), prob._csr_plan_no_overlap, comm  # type: ignore[arg-type]
                )
                K_raw_ov = None
            n_reused = 0
            n_recomp = n_loc_elems
        else:
            anc = self._anchor
            assert anc is not None
            ko_gdofs, kn_gdofs, gdof_map = _compute_kept_global_dofs(
                anc.space,
                anc.global_mesh,
                space,
                self._global_mesh,
                self._kept_old_gcells,
                self._kept_new_gcells,
            )
            old_ls = anc.space.local_space
            old_sub = anc.space.subdomain
            old_verts = np.asarray(old_ls.mesh.vertices, dtype=np.float64)
            new_verts = np.asarray(ls.mesh.vertices, dtype=np.float64)
            old_tags = old_ls.mesh.cell_tags
            new_tags = ls.mesh.cell_tags

            old_gc_to_loc: dict[int, tuple[int, int, int]] = {}
            for ob_i, ob in enumerate(old_ls.batches):
                oc_ids = (
                    ob.global_cell_indices
                    if hasattr(ob, "global_cell_indices")
                    else np.arange(ob.global_cell_offset, ob.global_cell_offset + ob.n_elements)
                )
                for oe in range(ob.n_elements):
                    olc = int(oc_ids[oe])
                    old_gc_to_loc[int(old_sub.global_cell_ids[olc])] = (ob_i, oe, olc)

            new_gc_to_anc_gc = {
                int(nc): int(oc)
                for oc, nc in zip(self._kept_old_gcells.tolist(), self._kept_new_gcells.tolist())
            }
            old_ls_gids = anc.space.local_space_global_dof_ids
            new_ls_gids = space.local_space_global_dof_ids
            old_pblocks = anc.space.partition_dof_blocks()
            new_pblocks = space.partition_dof_blocks()

            kept_old_be: set[tuple[int, int]] = set()
            batch_Ke = []
            batch_fe = []
            add_edofs_list: list[np.ndarray] = []
            add_Ke_list: list[jax.Array] = []
            n_reused = 0

            for nb_i, nb in enumerate(ls.batches):
                nc_ids = (
                    nb.global_cell_indices
                    if hasattr(nb, "global_cell_indices")
                    else np.arange(nb.global_cell_offset, nb.global_cell_offset + nb.n_elements)
                )
                n_ed_b = int(nb.n_assembled_local_shape_functions) * u_comp
                kept_ne: list[int] = []
                kept_src_ob_oe: list[tuple[int, int]] = []
                dirty_ne: list[int] = []

                for ne in range(nb.n_elements):
                    nlc = int(nc_ids[ne])
                    ngc = int(sub.global_cell_ids[nlc])
                    ogc = new_gc_to_anc_gc.get(ngc)
                    ohit = old_gc_to_loc.get(ogc) if ogc is not None else None
                    if ohit is None:
                        dirty_ne.append(ne)
                        continue
                    ob_i, oe, olc = ohit
                    ob = old_ls.batches[ob_i]
                    if (
                        ob.cell_type != nb.cell_type
                        or ob.degree != nb.degree
                        or int(ob.n_assembled_local_shape_functions) != int(nb.n_assembled_local_shape_functions)
                        or float(np.max(np.abs(old_verts[ob.cells_np[oe]] - new_verts[nb.cells_np[ne]]))) > 1e-11
                        or ((old_tags is not None) != (new_tags is not None))
                        or (old_tags is not None and new_tags is not None and int(old_tags[olc]) != int(new_tags[nlc]))
                        or _local_elem_xfem_sig(old_ls, olc, old_sub.global_vertex_ids)
                        != _local_elem_xfem_sig(ls, nlc, sub.global_vertex_ids)
                    ):
                        dirty_ne.append(ne)
                        continue
                    og_row = old_ls_gids[ob.elem_dofs_np[oe]]
                    ng_row = new_ls_gids[nb.elem_dofs_np[ne]]
                    if not all(gdof_map.get(int(o_d)) == int(n_d) for o_d, n_d in zip(og_row, ng_row)):
                        dirty_ne.append(ne)
                        continue
                    kept_ne.append(ne)
                    kept_src_ob_oe.append((ob_i, oe))
                    kept_old_be.add((ob_i, oe))

                n_reused += len(kept_ne)
                dirty_np = np.asarray(dirty_ne, dtype=np.int32)
                K_dirty = _assemble_subset_element_stiffness(
                    ls, nb, nb_i, prob.adapted_physics, p_loc, dirty_np
                )
                f_dirty = _assemble_subset_body_load(ls, nb, nb_i, bf_loc, dirty_np)
                if dirty_np.size > 0:
                    add_edofs_list.append(new_pblocks[nb_i][dirty_np])
                    add_Ke_list.append(K_dirty)

                if len(kept_ne) == 0:
                    batch_Ke.append(K_dirty)
                    batch_fe.append(f_dirty)
                else:
                    K_full_b = jnp.zeros((nb.n_elements, n_ed_b, n_ed_b), dtype=jnp.float64)
                    f_full_b = jnp.zeros((nb.n_elements, n_ed_b), dtype=jnp.float64)
                    if dirty_np.size > 0:
                        dj = jnp.asarray(dirty_np, dtype=jnp.int32)
                        K_full_b = K_full_b.at[dj].set(K_dirty)
                        f_full_b = f_full_b.at[dj].set(f_dirty)
                    by_ob: dict[int, tuple[list[int], list[int]]] = {}
                    for ne_v, (ob_v, oe_v) in zip(kept_ne, kept_src_ob_oe):
                        by_ob.setdefault(ob_v, ([], []))[0].append(ne_v)
                        by_ob[ob_v][1].append(oe_v)
                    for ob_v, (ne_l, oe_l) in by_ob.items():
                        nj = jnp.asarray(ne_l, dtype=jnp.int32)
                        oj = jnp.asarray(oe_l, dtype=jnp.int32)
                        K_full_b = K_full_b.at[nj].set(anc.batch_Ke[ob_v][oj])
                        f_full_b = f_full_b.at[nj].set(anc.batch_fe[ob_v][oj])
                    batch_Ke.append(K_full_b)
                    batch_fe.append(f_full_b)

            rem_edofs_list: list[np.ndarray] = []
            rem_Ke_list: list[jax.Array] = []
            for ob_i, ob in enumerate(old_ls.batches):
                rem_oe = np.array(
                    [oe for oe in range(ob.n_elements) if (ob_i, oe) not in kept_old_be],
                    dtype=np.int32,
                )
                if rem_oe.size > 0:
                    rem_edofs_list.append(old_pblocks[ob_i][rem_oe])
                    rem_Ke_list.append(anc.batch_Ke[ob_i][jnp.asarray(rem_oe, dtype=jnp.int32)])
            for c_ed_old, c_K_old in zip(anc.contrib_edofs_part, anc.contrib_Ke):
                if c_ed_old.size > 0:
                    rem_edofs_list.append(c_ed_old)
                    rem_Ke_list.append(c_K_old)
            for c_ed_new, c_K_new in zip(contrib_edofs, contrib_Ke):
                if c_ed_new.size > 0:
                    add_edofs_list.append(c_ed_new)
                    add_Ke_list.append(c_K_new)

            target_plan = prob._csr_plan_overlap if include_overlap else prob._csr_plan_no_overlap
            assert target_plan is not None
            inc_plan = build_distributed_incremental_csr_plan(
                anc.K_raw_no_ov,
                target_plan,
                ko_gdofs,
                kn_gdofs,
                rem_edofs_list,
                add_edofs_list,
                comm,
                kept_dofs_are_global=True,
                include_overlap=include_overlap,
            )
            K_built = assemble_distributed_incremental_csr(
                anc.K_raw_no_ov, rem_Ke_list, add_Ke_list, inc_plan, comm
            )
            if include_overlap:
                K_raw_ov = K_built
                K_raw_no_ov = DistributedCSRMatrix(
                    diag_csr=K_built.diag_csr,
                    offd_csr=K_built.offd_csr,
                    partition=K_built.partition,
                    comm=comm,
                    local_overlap_csr=None,
                )
            else:
                K_raw_no_ov = K_built
                K_raw_ov = None
            n_recomp = n_loc_elems - n_reused

        # Assemble external load reusing cached per-element body loads + Neumann BCs
        f_ls = ls.zeros()
        for nb, f_b in zip(ls.batches, batch_fe):
            if nb.n_elements > 0:
                f_ls = f_ls.at[nb.elem_dofs[:, : f_b.shape[1]]].add(f_b)
        f_owned = space.accumulate_local_space_to_owned(f_ls) + prob._neumann_load_owned

        prev_prec = None if self._anchor is None else self._anchor.preconditioner
        prev_K_sys = None if self._anchor is None else self._anchor.K_sys_last
        prev_m_sys = None if self._anchor is None else self._anchor.mask_sys_last
        prev_pkey = "" if self._anchor is None else self._anchor.prec_key
        prev_pred = False if self._anchor is None else self._anchor.prec_was_reduced
        self._anchor = _DistLinearCacheAnchor(
            space=space,
            global_mesh=self._global_mesh,
            params=p_eff,
            body_force=self.body_force,
            batch_Ke=tuple(batch_Ke),
            batch_fe=tuple(batch_fe),
            contrib_edofs_part=contrib_edofs,
            contrib_Ke=contrib_Ke,
            K_raw_no_ov=K_raw_no_ov,
            K_raw_ov=K_raw_ov,
            K_sys_last=prev_K_sys,
            mask_sys_last=prev_m_sys,
            preconditioner=prev_prec,
            prec_key=prev_pkey,
            prec_was_reduced=prev_pred,
        )
        n_gc_now = int(sub.n_global_cells)
        self._kept_old_gcells = np.arange(n_gc_now, dtype=np.int32)
        self._kept_new_gcells = np.arange(n_gc_now, dtype=np.int32)
        n_geom = self._pending_local_geom_evals
        self._pending_local_geom_evals = 0

        if prob.constraint_plan is not None:
            cp_plan = prob.constraint_plan
            K_sys = cp_plan.reduce_csr(K_raw_no_ov, include_overlap=include_overlap)
            r_g = assemble_distributed_internal_residual(
                space,
                prob.adapted_physics,
                cp_plan.g_owned,
                p_eff,
                adapted_contributions=prob.adapted_contributions,
                contrib_params=cp_tup,
            )
            rhs_sys = cp_plan.restrict_residual(f_owned - r_g)
            return K_sys, rhs_sys, n_reused, n_recomp, n_geom

        from jetsci.distributed import apply_dirichlet_distributed_csr

        mask = prob.compiled_dirichlet.owned_constrained_mask
        g_masked = jnp.where(mask, prob.compiled_dirichlet.owned_full_values, 0.0)
        K_src = (
            K_raw_ov
            if (include_overlap and K_raw_ov is not None)
            else K_raw_no_ov
        )
        K_bc = apply_dirichlet_distributed_csr(
            K_src, mask, space.dof_partition, comm
        )
        if not prob._has_nonzero_dirichlet and not prob._has_contributions:
            rhs_free = f_owned
        else:
            r_g = assemble_distributed_internal_residual(
                space,
                prob.adapted_physics,
                g_masked,
                p_eff,
                adapted_contributions=prob.adapted_contributions,
                contrib_params=cp_tup,
            )
            rhs_free = f_owned - r_g
        rhs_bc = jnp.where(mask, g_masked, rhs_free)
        return K_bc, rhs_bc, n_reused, n_recomp, n_geom


    def assemble_system(
        self,
        params: Any = None,
        *,
        include_overlap: bool = True,
    ) -> tuple[DistributedCSRMatrix, jax.Array]:
        """Assemble constrained distributed linear system ``(K, rhs)`` incrementally."""
        prob = self._problem
        if not (prob.effective_is_linear and not prob.effective_is_stateful):
            return prob.assemble_system(params=params, include_overlap=include_overlap)
        K_sys, rhs_sys, n_reused, n_recomp, n_geom = self._assemble_linear_incremental_core(
            params, include_overlap=include_overlap
        )
        n_loc_tot = int(self._space.local_space.n_elements)
        self._record_stats_collective(
            ReuseStats(
                total_elements=n_loc_tot,
                recomputed_elements=n_recomp,
                reused_elements=n_reused,
                geometry_evaluations=n_geom,
                stiffness_evaluations=n_recomp,
                residual_evaluations=0,
            )
        )
        return K_sys, rhs_sys

    def solve(
        self,
        solver: DistributedSolverConfig | None = None,
        params: Any = None,
        *,
        u0: jax.Array | None = None,
        **kwargs: Any,
    ) -> DistributedSolution:
        """Solve incrementally, reusing untouched element assembly & subdomain preconditioners."""
        cfg = DistributedSolverConfig() if solver is None else solver
        prob = self._problem
        space = self._space
        comm = self._comm
        u0_eff = self._warm_u if u0 is None else u0

        if (
            not (prob.effective_is_linear and not prob.effective_is_stateful)
            or cfg.operator != "csr"
            or kwargs
        ):
            sol = prob.solve(solver=cfg, params=params, u0=u0_eff, **kwargs)
            n_loc = int(space.local_space.n_elements)
            n_g = self._pending_local_geom_evals
            self._pending_local_geom_evals = 0
            self._record_stats_collective(
                ReuseStats(
                    total_elements=n_loc,
                    recomputed_elements=n_loc,
                    reused_elements=0,
                    geometry_evaluations=n_g,
                    stiffness_evaluations=n_loc,
                    residual_evaluations=n_loc,
                )
            )
            self._warm_u = None
            self._last_solution = sol
            return sol

        p_eff = self.physics.default_params() if params is None else params
        p_low = cfg.effective_preconditioner.strip().lower()
        need_ov = cfg.backend == "jax" and p_low in ("additive_schwarz", "ras")
        K_sys, rhs_sys, n_reused, n_recomp, n_geom = self._assemble_linear_incremental_core(
            p_eff, include_overlap=need_ov
        )
        was_red = prob.constraint_plan is not None
        part_sys = (
            prob.constraint_plan.reduced_partition
            if prob.constraint_plan is not None
            else space.dof_partition
        )
        mask_sys = (
            None
            if prob.constraint_plan is not None
            else prob.compiled_dirichlet.owned_constrained_mask
        )
        blk_size = 1 if was_red else prob._effective_block_size()
        sym = prob.effective_is_symmetric
        u0_own = prob._normalize_u0_owned(u0_eff)
        x0_sys = (
            None
            if u0_own is None
            else (
                prob.constraint_plan.reduce_initial_guess(u0_own)
                if prob.constraint_plan is not None
                else jnp.where(
                    prob.compiled_dirichlet.owned_constrained_mask,
                    prob.compiled_dirichlet.owned_full_values,
                    u0_own,
                )
            )
        )

        if part_sys.n_global == 0:
            u_sys = jnp.zeros((0,), dtype=jnp.float64)
            info = LinearSolveInfo(
                iterations=jnp.asarray(0, dtype=jnp.int32),
                residual_norm=jnp.asarray(0.0, dtype=jnp.float64),
                relative_residual=jnp.asarray(0.0, dtype=jnp.float64),
                converged=jnp.asarray(True, dtype=jnp.bool_),
                method="direct",
                preconditioner="none",
            )
            prec_reu, prec_rec = 0, 0
        elif cfg.backend == "petsc":
            petsc_cfg = cfg.to_petsc_config(symmetric=sym)
            if self._petsc_linear_solver is None:
                self._petsc_linear_solver = DistributedPETScLinearSolver(
                    part_sys,
                    comm,
                    petsc_cfg,
                    A=K_sys,
                    symmetric=sym,
                    petsc_module=cfg.petsc_module,
                )
                prec_reu, prec_rec = 0, 1
            else:
                self._petsc_linear_solver.config = petsc_cfg
                self._petsc_linear_solver.symmetric = sym
                self._petsc_linear_solver.update_operator(
                    K_sys, partition=part_sys, warn_on_rebuild=False
                )
                prec_reu, prec_rec = 0, 1
            u_sys, info = self._petsc_linear_solver.solve(rhs_sys, x0=x0_sys)
        else:
            dist_lin_cfg = cfg.to_distributed_linear_config()
            prec_obj, prec_reu, prec_rec = _update_or_build_distributed_preconditioner(
                dist_lin_cfg.preconditioner,
                K_sys,
                part_sys,
                comm,
                block_size=blk_size,
                constrained_mask=mask_sys,
                was_reduced=was_red,
                anchor=self._anchor,
            )
            eff_key = dist_lin_cfg.preconditioner.strip().lower()
            if eff_key == "auto":
                eff_key = "block_jacobi" if blk_size > 1 else "jacobi"
            if self._anchor is not None:
                self._anchor.preconditioner = prec_obj
                self._anchor.prec_key = eff_key
                self._anchor.prec_was_reduced = was_red
                self._anchor.K_sys_last = K_sys
                self._anchor.mask_sys_last = (
                    np.zeros((part_sys.n_owned,), dtype=bool)
                    if mask_sys is None
                    else np.asarray(mask_sys, dtype=bool)
                )
            u_sys, info = solve_distributed_linear(
                K_sys,
                rhs_sys,
                part_sys,
                comm,
                dist_lin_cfg,
                x0=x0_sys,
                preconditioner=prec_obj,
                symmetric=sym,
                block_size=blk_size,
                constrained_mask=mask_sys,
                transpose_matvec=K_sys.rmatvec,
            )

        if prob.constraint_plan is not None:
            u_owned = prob.constraint_plan.prolongate(u_sys)
        else:
            g_masked = jnp.where(
                prob.compiled_dirichlet.owned_constrained_mask,
                prob.compiled_dirichlet.owned_full_values,
                0.0,
            )
            u_owned = jnp.where(
                prob.compiled_dirichlet.owned_constrained_mask, g_masked, u_sys
            )

        res_vec = K_sys.matvec(u_sys) - rhs_sys if part_sys.n_global > 0 else jnp.zeros((0,), dtype=jnp.float64)
        res_norm = float(distributed_norm(res_vec, comm)) if part_sys.n_global > 0 else 0.0
        sol = DistributedSolution(
            u_owned=u_owned,
            space=space,
            physics=prob.adapted_physics,
            params=p_eff,
            residual_norm=res_norm,
            solver_info=info,
            contrib_params=prob.default_contrib_params(),
            orig_physics=self.physics,
            global_problem=prob._global_problem,
        )
        n_loc_tot = int(space.local_space.n_elements)
        self._record_stats_collective(
            ReuseStats(
                total_elements=n_loc_tot,
                recomputed_elements=n_recomp,
                reused_elements=n_reused,
                geometry_evaluations=n_geom,
                stiffness_evaluations=n_recomp,
                residual_evaluations=0,
                reused_preconditioner_blocks=prec_reu,
                recomputed_preconditioner_blocks=prec_rec,
            )
        )
        self._warm_u = None
        self._last_solution = sol
        return sol

    def destroy(self) -> None:
        if self._petsc_linear_solver is not None:
            self._petsc_linear_solver.destroy()
            self._petsc_linear_solver = None
        if self._petsc_nonlinear_solver is not None:
            self._petsc_nonlinear_solver.destroy()
            self._petsc_nonlinear_solver = None


__all__ = [
    "DistributedAdaptiveProblem",
    "DistributedIncrementalProblem",
    "DistributedXFEMProblem",
    "DistributedXFEMSpace",
    "distributed_estimate_hp_smoothness",
    "distributed_kelly_error_estimator",
    "distributed_zz_error_estimator",
    "mark_elements_distributed",
    "mark_hp_elements_distributed",
    "transfer_distributed_solution",
]
