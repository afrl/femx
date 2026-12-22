"""Distributed subdomain physics/contribution adapters, BC compilers, constraint reduction, and GPU assembly."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import dataclass
import inspect
from typing import Any
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jetsci.distributed import (
    Communicator,
     DistributedAssemblyPlan,
    DistributedCSRMatrix,
    DistributedMatrixFreeOperator,
    DistributedPartition,
    apply_dirichlet_distributed_csr,
    assemble_distributed_csr,
    build_distributed_assembly_plan,
    halo_exchange_forward,
    halo_exchange_reverse_add,
)
from jetsci.distributed.operators import (
    _StaticCSRLayout,
    _build_static_csr_layout,
    _counts_to_displs,
    _make_csr_from_layout,
)
from jetsci.distributed.primitives import (
    _raw_halo_exchange,
    _raw_halo_exchange_with_anchor,
)
from jetsci.jax_linear import CSRMatrix, solve_direct as _jetsci_solve_direct

from ..cohesive.elements import (
    CohesiveInterface,
    _compute_midsurface_frame,
    _state_elem_axes,
)
from ..fem.assembly import (
    ElementContribution,
    assemble_element_stiffness_blocks,
    assemble_external_load,
    assemble_interior_body_load,
    assemble_internal_residual,
    assemble_nodal_diagonal_blocks,
    make_matrix_free_operator,
    recover_condensed_interior_dofs,
    update_quadrature_state,
)
from ..fem.bcs import (
    DirichletBC,
    MultiPointConstraint,
    NeumannBC,
    PeriodicBC,
    _evaluate_bc_values,
    _evaluate_bc_values_jax,
    _get_tabulated_facet_rule,
    _split_multi_block_neumann_value,
)
from ..fem.geometry import compute_facet_geometry_from_tabulated
from ..fem.space import ElementBatch, FunctionSpace
from ..mesh.mesh import CellType, FacetBlock, _infer_facet_type_and_degree
from ..physics.base import DerivedQuantitySpec, PhysicsModel
from ..physics.heterogeneous import (
    HeterogeneousPhysics,
    _ACTIVE_SUB_XQ_CTX,
    _ElementAnchorIndex,
    _StaticHetParams,
    _VALUE_SENTINEL_KEY,
    _invoke_spatial_callable,
)
from ..physics.regions import RegionBlock, RegionPhysics
from .partition import SubdomainMesh, _allgather_pyobj, exterior_boundary_facet_blocks
from .space import DistributedFunctionSpace, _collect_peer_coupled_halo_dofs


# ---------------------------------------------------------------------------
# 1. Mixed-Grid 1-Shape Unwrapping & Subdomain Input Resolution
# ---------------------------------------------------------------------------


_SUBDOMAIN_ADAPTED_SENTINEL = "__femx_subdomain_adapted__"
_MAX_DIST_CSR_RED_CACHE = 8


def _in_jax_trace() -> bool:
    return isinstance(jnp.zeros((), dtype=jnp.float32), jax.core.Tracer)


def _zero_inexact_touch(tree: Any) -> jax.Array:
    """Return a numerically-zero ``float64`` scalar coupling all inexact JAX leaves in ``tree``."""
    acc = jnp.zeros((), dtype=jnp.float64)
    for lf in jax.tree_util.tree_leaves(tree, is_leaf=lambda x: x is None):
        if isinstance(lf, (jax.Array, jax.core.Tracer)):
            arr = jnp.asarray(lf)
            if jnp.issubdtype(arr.dtype, jnp.inexact):
                acc = acc + jnp.asarray(0.0, dtype=jnp.float64) * jnp.sum(
                    arr.astype(jnp.float64)
                )
    return acc


def _attach_zero_scalar_to_nonempty_leaves(tree: Any, z_scalar: jax.Array) -> Any:
    """Attach a zero scalar ``z_scalar`` to all non-empty inexact array leaves of ``tree``."""
    def _map_leaf(lf: Any) -> Any:
        if lf is None:
            return None
        if isinstance(lf, (jax.Array, jax.core.Tracer)):
            arr = jnp.asarray(lf)
            if arr.size > 0 and jnp.issubdtype(arr.dtype, jnp.inexact):
                return arr + z_scalar.astype(arr.dtype)
        return lf

    return jax.tree_util.tree_map(_map_leaf, tree, is_leaf=lambda x: x is None)


def resolve_subdomain_vertices(
    vertices: jax.Array | np.ndarray | None,
    space: DistributedFunctionSpace,
) -> jax.Array | None:
    """Resolve optional dynamic ``vertices`` (rank-local ``(V_loc, D)`` or global ``(V_glob, D)``)."""
    if vertices is None:
        return None
    v_arr = jnp.asarray(vertices, dtype=jnp.float64)
    n_loc = space.local_space.n_nodes
    n_glob = space.subdomain.n_global_vertices
    if v_arr.ndim != 2 or v_arr.shape[1] != space.dim:
        raise ValueError(
            f"Expected vertices of shape ({n_loc}, {space.dim}) or "
            f"({n_glob}, {space.dim}), got {v_arr.shape}."
        )
    if v_arr.shape[0] == n_loc:
        return v_arr
    if v_arr.shape[0] == n_glob:
        with jax.ensure_compile_time_eval():
            g_vids = jnp.asarray(space.subdomain.global_vertex_ids, dtype=jnp.int32)
        return v_arr[g_vids]
    raise ValueError(
        f"vertices first dimension ({v_arr.shape[0]}) matches neither local "
        f"n_vertices ({n_loc}) nor global n_vertices ({n_glob})."
    )


def unwrap_subdomain_batch_pytree(
    arg: Any,
    space: DistributedFunctionSpace,
) -> Any:
    """Unwrap ``basis_params`` / ``quad_params`` for ranks owning a subset of global cell blocks."""
    if arg is None:
        return None
    batches = space.batches
    n_loc_batches = len(batches)
    n_glob_blocks = space.subdomain.n_global_blocks
    act_indices = space.subdomain.active_global_block_indices

    if n_loc_batches == 1:
        batch = batches[0]
        gb_idx = act_indices[0]
        if isinstance(arg, Mapping):
            key_pair = (batch.cell_type, batch.degree)
            if key_pair in arg:
                return arg[key_pair]
            if batch.cell_type in arg:
                return arg[batch.cell_type]
            if n_glob_blocks > 1 and gb_idx in arg:
                return arg[gb_idx]
            return arg
        if isinstance(arg, (tuple, list)) and n_glob_blocks > 1 and len(arg) == n_glob_blocks:
            return arg[gb_idx]
        return arg

    # Multiple active batches on this rank (1 < n_loc_batches <= n_glob_blocks)
    if isinstance(arg, Mapping):
        valid_keys: set[Any] = set()
        remapped: dict[Any, Any] = {}
        has_int_keys = any(isinstance(k, int) for k in arg.keys())
        if has_int_keys and n_loc_batches < n_glob_blocks:
            for loc_i, gb_idx in enumerate(act_indices):
                if gb_idx in arg:
                    remapped[loc_i] = arg[gb_idx]
            if remapped:
                return remapped
        for b in batches:
            valid_keys.add(b.cell_type)
            valid_keys.add((b.cell_type, b.degree))
        filt = {k: v for k, v in arg.items() if k in valid_keys}
        return filt if filt else arg

    if (
        isinstance(arg, (tuple, list))
        and n_loc_batches < n_glob_blocks
        and len(arg) == n_glob_blocks
    ):
        return tuple(arg[gb_idx] for gb_idx in act_indices)

    return arg


def _slice_block_body_force_entry(
    entry: Any,
    gb_cids: np.ndarray,
    n_glob_block_cells: int,
    u_comp: int,
) -> Any:
    if entry is None or callable(entry):
        return entry
    arr = jnp.asarray(entry, dtype=jnp.float64)
    if arr.ndim == 0 or (arr.ndim == 1 and arr.shape == (u_comp,) and n_glob_block_cells != u_comp):
        return arr
    if (
        arr.ndim >= 1
        and arr.shape[0] == n_glob_block_cells
        and gb_cids.shape[0] != n_glob_block_cells
    ):
        if arr.ndim == 1 and u_comp > 1 and arr.shape == (u_comp,):
            return arr
        with jax.ensure_compile_time_eval():
            cids_j = jnp.asarray(gb_cids, dtype=jnp.int32)
        return arr[cids_j]
    return entry


def unwrap_subdomain_body_force(
    body_force: Any,
    space: DistributedFunctionSpace,
) -> Any:
    """Resolve global or per-block ``body_force`` onto ``space.local_space``."""
    if body_force is None or callable(body_force):
        return body_force

    n_loc_batches = len(space.batches)
    n_glob_blocks = space.subdomain.n_global_blocks
    act_indices = space.subdomain.active_global_block_indices
    gb_counts = space.global_block_cell_counts
    u_comp = space.n_components

    if (
        isinstance(body_force, tuple)
        and n_glob_blocks > 1
        and len(body_force) == n_glob_blocks
        and any(isinstance(x, (jax.Array, np.ndarray)) or callable(x) or x is None for x in body_force)
    ):
        # Distinguish a constant U-component vector tuple (f_0, ..., f_{U-1}) from per-block tuple.
        is_plain_vec = (
            u_comp == n_glob_blocks
            and all(isinstance(x, (int, float, np.number)) for x in body_force)
        )
        if not is_plain_vec:
            sliced = [
                _slice_block_body_force_entry(
                    body_force[gb_idx],
                    space.subdomain.global_block_cell_ids[loc_i],
                    gb_counts[gb_idx],
                    u_comp,
                )
                for loc_i, gb_idx in enumerate(act_indices)
            ]
            return sliced[0] if n_loc_batches == 1 else tuple(sliced)

    if isinstance(body_force, (jax.Array, np.ndarray)) or (
        isinstance(body_force, Sequence) and not isinstance(body_force, (str, bytes))
    ):
        arr = jnp.asarray(body_force, dtype=jnp.float64)
        n_glob_cells = space.subdomain.n_global_cells
        n_loc_cells = space.local_space.n_elements
        if (
            space.is_xfem
            and arr.ndim >= 2
            and arr.shape[0] == n_glob_cells
            and not (arr.ndim == 1 and arr.shape == (u_comp,))
        ):
            sliced_xfem = []
            for xb in space.local_space.batches:
                with jax.ensure_compile_time_eval():
                    gc_j = jnp.asarray(
                        space.subdomain.global_cell_ids[xb.global_cell_indices],
                        dtype=jnp.int32,
                    )
                sliced_xfem.append(arr[gc_j])
            return sliced_xfem[0] if len(sliced_xfem) == 1 else tuple(sliced_xfem)
        if (
            not space.local_space.is_mixed
            and arr.ndim >= 1
            and arr.shape[0] == n_glob_cells
            and n_glob_cells != n_loc_cells
            and not (arr.ndim == 1 and arr.shape == (u_comp,))
        ):
            with jax.ensure_compile_time_eval():
                g_cids_j = jnp.asarray(space.subdomain.global_cell_ids, dtype=jnp.int32)
            return arr[g_cids_j]

    return body_force


def collect_contribution_extra_halo_vertices(
    subdomain: SubdomainMesh,
    contributions: Sequence[ElementContribution],
    *,
    n_components: int,
    n_dofs_per_node: int = 1,
    contributions_are_global: bool = True,
) -> np.ndarray:
    """Return global vertex IDs required in ``subdomain`` halo for owned contribution elements."""
    if not contributions or not contributions_are_global:
        return np.empty((0,), dtype=np.int32)
    if not subdomain._owner_provided and subdomain.n_parts > 1:
        return np.empty((0,), dtype=np.int32)

    rk = int(subdomain.rank)
    v_owner = subdomain.vertex_owner
    n_gverts = int(subdomain.n_global_vertices)
    stride = max(1, int(n_dofs_per_node) * int(n_components))

    extra_parts: list[np.ndarray] = []
    expanded_contribs: list[Any] = []
    for c in contributions:
        if c is None:
            continue
        if hasattr(c, "to_batch_contributions"):
            expanded_contribs.extend(c.to_batch_contributions())
        else:
            expanded_contribs.append(c)

    extra_parts: list[np.ndarray] = []
    for c in expanded_contribs:
        if c is None:
            continue
        if hasattr(c, "interface_cells"):
            ic = np.asarray(c.interface_cells, dtype=np.int32)
            if ic.ndim == 2 and ic.shape[0] > 0:
                owners = v_owner[ic[:, 0]]
                sel = owners == rk
                if np.any(sel):
                    extra_parts.append(ic[sel].ravel())
            continue
        c_batch = getattr(c, "batch", None)
        if c_batch is not None and hasattr(c_batch, "cells_np"):
            bc = np.asarray(c_batch.cells_np, dtype=np.int32)
            if bc.ndim == 2 and bc.shape[0] > 0:
                # Cells insubdomain.global_cell_ids belong to rk; include all their vertices
                g_cids_b = getattr(c_batch, "global_cell_indices", None)
                if g_cids_b is not None:
                    sel = np.isin(np.asarray(g_cids_b, dtype=np.int32), subdomain.global_cell_ids)
                else:
                    sel = v_owner[bc[:, 0]] == rk
                if np.any(sel):
                    extra_parts.append(bc[sel].ravel())
            continue
        edofs = np.asarray(c.elem_dofs_np, dtype=np.int64)
        if edofs.ndim != 2 or edofs.shape[0] == 0:
            continue
        v_arr = (edofs // stride).astype(np.int32)
        valid = (v_arr[:, 0] >= 0) & (v_arr[:, 0] < n_gverts)
        if not np.any(valid):
            continue
        v_valid = v_arr[valid]
        owners = v_owner[v_valid[:, 0]]
        sel = owners == rk
        if np.any(sel):
            vs = v_valid[sel].ravel()
            vs = vs[(vs >= 0) & (vs < n_gverts)]
            if vs.size > 0:
                extra_parts.append(vs)

    if not extra_parts:
        return np.empty((0,), dtype=np.int32)
    return np.unique(np.concatenate(extra_parts)).astype(np.int32)


# ---------------------------------------------------------------------------
# 2. Subdomain Physics Adapters (RegionPhysics, HeterogeneousPhysics, ElementKernel)
# ---------------------------------------------------------------------------


class SubdomainRegionPhysics(RegionPhysics):
    """Rank-local :class:`RegionPhysics` adapter supporting 0-cell regions with invariant state PyTrees."""

    def __init__(
        self,
        base_region_physics: RegionPhysics,
        space: DistributedFunctionSpace,
    ) -> None:
        local_mesh = space.subdomain.mesh
        local_space = space.local_space
        tags_arr = (
            np.empty((0,), dtype=np.int32)
            if local_mesh.cell_tags is None
            else np.asarray(local_mesh.cell_tags, dtype=np.int32)
        )

        blocks: list[RegionBlock] = []
        for orig_rb in base_region_physics.blocks:
            tag = int(orig_rb.tag)
            idx_np = (
                np.flatnonzero(tags_arr == tag).astype(np.int32)
                if local_mesh.cell_tags is not None
                else np.empty((0,), dtype=np.int32)
            )
            rb_glob_cids = (
                space.subdomain.global_cell_ids[idx_np]
                if idx_np.size > 0
                else np.empty((0,), dtype=np.int32)
            )
            adapted_sub = adapt_physics_for_subdomain(
                orig_rb.physics,
                space,
                region_global_cell_ids=rb_glob_cids,
                orig_region_elem_idx=orig_rb.elem_idx_np,
            )
            local_slices: list[tuple[int, np.ndarray, jax.Array]] = []
            with jax.ensure_compile_time_eval():
                idx_jax = jnp.asarray(idx_np, dtype=jnp.int32)
                if space.is_xfem and local_mesh.cell_tags is not None:
                    for b_idx, xbatch in enumerate(local_space.batches):
                        if xbatch.n_elements == 0:
                            continue
                        loc_np = np.flatnonzero(
                            tags_arr[xbatch.global_cell_indices] == tag
                        ).astype(np.int32)
                        if loc_np.size > 0:
                            local_slices.append(
                                (b_idx, loc_np, jnp.asarray(loc_np, dtype=jnp.int32))
                            )
                else:
                    for b_idx, cblk in enumerate(local_mesh.cell_blocks):
                        if cblk.cell_tags is None or cblk.n_cells == 0:
                            continue
                        loc_np = np.flatnonzero(cblk.cell_tags == tag).astype(np.int32)
                        if loc_np.size > 0:
                            local_slices.append(
                                (b_idx, loc_np, jnp.asarray(loc_np, dtype=jnp.int32))
                            )
            blocks.append(
                RegionBlock(
                    key=orig_rb.key,
                    tag=tag,
                    physics=adapted_sub,
                    elem_idx_np=idx_np,
                    elem_idx_jax=idx_jax,
                    batch_slices=tuple(local_slices),
                )
            )

        self.mesh = local_mesh
        self._local_space = local_space
        self.blocks = tuple(blocks)
        self.regions = {b.key: b.physics for b in self.blocks}
        self._dim = int(base_region_physics.dim)
        self._n_components = int(base_region_physics.n_components)
        self._block_by_key = {b.key: b for b in self.blocks}
        self._block_by_tag = {b.tag: b for b in self.blocks}

        n_b_slots = (
            len(local_space.batches)
            if space.is_xfem
            else len(local_mesh.cell_blocks)
        )
        per_batch: list[list[tuple[RegionBlock, np.ndarray, jax.Array]]] = [
            [] for _ in range(n_b_slots)
        ]
        for rb in self.blocks:
            for b_idx, loc_np, loc_jax in rb.batch_slices:
                per_batch[b_idx].append((rb, loc_np, loc_jax))
        self._blocks_by_batch = tuple(tuple(items) for items in per_batch)

    def init_state_for_space(self, space: FunctionSpace) -> dict[str | int, Any]:
        """Allocate per-region quadrature state preserving empty ``(0, Q, ...)`` leaves on 0-cell regions."""
        if not space.is_mixed:
            q0 = space.batches[0].n_quad_points if len(space.batches) > 0 else 1
            return {
                b.key: (
                    b.physics.init_state(b.n_elements, q0)
                    if b.physics.is_stateful
                    else None
                )
                for b in self.blocks
            }

        out: dict[str | int, Any] = {}
        for b in self.blocks:
            if not b.physics.is_stateful:
                out[b.key] = None
            else:
                slice_lookup = {b_idx: int(loc_np.shape[0]) for b_idx, loc_np, _ in b.batch_slices}
                out[b.key] = {
                    b_idx: b.physics.init_state(
                        slice_lookup.get(b_idx, 0), space.batches[b_idx].n_quad_points
                    )
                    for b_idx in range(len(space.batches))
                }
        return out

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[jax.Array | None, jax.Array]:
        p_map = self._unpack_block_params(params)
        n_elem, n_quad, u_comp, dim = grad_u_q.shape
        grad_flux = jnp.zeros((n_elem, n_quad, u_comp, dim), dtype=grad_u_q.dtype)
        val_flux: jax.Array | None = None

        for b in self.blocks:
            if b.n_elements == 0:
                continue
            idx = b.elem_idx_jax
            vf_b, gf_b = b.physics.residual_integrand(
                u_q[idx], grad_u_q[idx], x_q[idx], p_map[b.key]
            )
            grad_flux = grad_flux.at[idx].set(gf_b)
            if vf_b is not None:
                if val_flux is None:
                    val_flux = jnp.zeros((n_elem, n_quad, u_comp), dtype=u_q.dtype)
                val_flux = val_flux.at[idx].set(vf_b)
        return val_flux, grad_flux

    def constitutive_update(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        state: Any,
        params: Any,
    ) -> tuple[jax.Array | None, jax.Array, dict[str | int, Any]]:
        p_map = self._unpack_block_params(params)
        n_elem, n_quad, u_comp, dim = grad_u_q.shape
        s_map = self._unpack_block_state(state, n_quad)

        grad_flux = jnp.zeros((n_elem, n_quad, u_comp, dim), dtype=grad_u_q.dtype)
        val_flux: jax.Array | None = None
        new_state: dict[str | int, Any] = {}

        for b in self.blocks:
            if b.n_elements == 0:
                new_state[b.key] = (
                    (
                        b.physics.init_state(0, n_quad)
                        if s_map[b.key] is None
                        else s_map[b.key]
                    )
                    if b.physics.is_stateful
                    else None
                )
                continue
            idx = b.elem_idx_jax
            vf_b, gf_b, st_b = b.physics.constitutive_update(
                u_q[idx], grad_u_q[idx], x_q[idx], s_map[b.key], p_map[b.key]
            )
            grad_flux = grad_flux.at[idx].set(gf_b)
            if vf_b is not None:
                if val_flux is None:
                    val_flux = jnp.zeros((n_elem, n_quad, u_comp), dtype=u_q.dtype)
                val_flux = val_flux.at[idx].set(vf_b)
            new_state[b.key] = st_b

        return val_flux, grad_flux, new_state


def _slice_global_het_output(
    arr: jax.Array,
    x_q: jax.Array,
    n_glob_cells: int,
    n_loc_cells: int,
    g_cids_jax: jax.Array,
    local_anchor: _ElementAnchorIndex | None,
    batch_g_cids_by_shape: tuple[tuple[int, int, jax.Array], ...],
) -> jax.Array:
    """Slice a callable output of shape ``(E_global, ...)`` down to ``x_q``'s element slice."""
    if arr.ndim == 0 or arr.shape[0] != n_glob_cells or x_q.shape[0] == n_glob_cells:
        return arr

    e_sub = int(x_q.shape[0])
    q_sub = int(x_q.shape[1])

    # Mixed local space batch match
    if len(batch_g_cids_by_shape) > 1:
        for e_b, q_b, b_gcids in batch_g_cids_by_shape:
            if e_b == e_sub and q_b == q_sub:
                return arr[b_gcids]

    arr_loc = arr[g_cids_jax]
    if e_sub == n_loc_cells:
        return arr_loc
    if local_anchor is not None and 0 < e_sub < n_loc_cells and q_sub == local_anchor.n_quad:
        e_idx = local_anchor.lookup(x_q)
        return arr_loc[e_idx]
    return arr


def _wrap_heterogeneous_callable(
    fn: Callable[..., Any],
    *,
    n_glob_cells: int,
    n_loc_cells: int,
    g_cids_jax: jax.Array,
    local_anchor: _ElementAnchorIndex | None,
    batch_g_cids_by_shape: tuple[tuple[int, int, jax.Array], ...],
) -> Callable[[jax.Array, Any], Any]:
    """Wrap a user heterogeneous callable with ``_ACTIVE_SUB_XQ_CTX`` and global-output slicing."""

    def _wrapped(x_q: jax.Array, params: Any = None) -> Any:
        token = _ACTIVE_SUB_XQ_CTX.set(x_q)
        try:
            raw = _invoke_spatial_callable(fn, x_q, params)
        finally:
            _ACTIVE_SUB_XQ_CTX.reset(token)

        if isinstance(raw, Mapping):
            return {
                k: _slice_global_het_output(
                    jnp.asarray(v, dtype=jnp.float64),
                    x_q,
                    n_glob_cells,
                    n_loc_cells,
                    g_cids_jax,
                    local_anchor,
                    batch_g_cids_by_shape,
                )
                for k, v in raw.items()
            }
        arr = jnp.asarray(raw, dtype=jnp.float64)
        return _slice_global_het_output(
            arr,
            x_q,
            n_glob_cells,
            n_loc_cells,
            g_cids_jax,
            local_anchor,
            batch_g_cids_by_shape,
        )

    return _wrapped


class SubdomainHeterogeneousPhysics(HeterogeneousPhysics):
    """Rank-local :class:`HeterogeneousPhysics` adapter slicing static fields and global callables."""

    def __init__(
        self,
        base_het: HeterogeneousPhysics,
        space: DistributedFunctionSpace,
        *,
        region_global_cell_ids: np.ndarray | None = None,
        orig_region_elem_idx: np.ndarray | None = None,
    ) -> None:
        local_space = space.local_space
        sub = space.subdomain
        n_glob_cells = int(sub.n_global_cells)
        n_glob_verts = int(sub.n_global_vertices)
        n_loc_verts = int(local_space.n_nodes)

        target_g_cids_np = (
            sub.global_cell_ids
            if region_global_cell_ids is None
            else np.asarray(region_global_cell_ids, dtype=np.int32).ravel()
        )
        n_loc_cells = int(target_g_cids_np.shape[0])

        self._orig_space = base_het.space
        self._n_glob_cells = n_glob_cells
        self._n_glob_verts = n_glob_verts
        self._n_loc_cells = n_loc_cells
        self._is_identity_cell_map = (n_glob_cells == n_loc_cells) and bool(
            np.array_equal(target_g_cids_np, np.arange(n_loc_cells, dtype=np.int32))
        )
        self._is_identity_vert_map = (n_glob_verts == n_loc_verts) and bool(
            np.array_equal(sub.global_vertex_ids, np.arange(n_loc_verts, dtype=np.int32))
        )

        self._n_orig_reg_cells: int | None = None
        self._is_identity_reg_map: bool = True
        self._reg_in_orig_jax: jax.Array | None = None
        if orig_region_elem_idx is not None:
            orig_reg_np = np.asarray(orig_region_elem_idx, dtype=np.int32).ravel()
            self._n_orig_reg_cells = int(orig_reg_np.shape[0])
            orig_map = {int(gc): pos for pos, gc in enumerate(orig_reg_np.tolist())}
            reg_pos_np = np.array(
                [orig_map.get(int(gc), 0) for gc in target_g_cids_np.tolist()],
                dtype=np.int32,
            )
            self._is_identity_reg_map = (
                self._n_orig_reg_cells == n_loc_cells
                and bool(
                    np.array_equal(reg_pos_np, np.arange(n_loc_cells, dtype=np.int32))
                )
            )
        else:
            reg_pos_np = None

        with jax.ensure_compile_time_eval():
            g_cids_jax = jnp.asarray(target_g_cids_np, dtype=jnp.int32)
            g_vids_jax = jnp.asarray(sub.global_vertex_ids, dtype=jnp.int32)
            if reg_pos_np is not None:
                self._reg_in_orig_jax = jnp.asarray(reg_pos_np, dtype=jnp.int32)
            batch_g_cids: list[tuple[int, int, jax.Array]] = []
            if region_global_cell_ids is None:
                offset = 0
                for batch in local_space.batches:
                    ne = batch.n_elements
                    nq = batch.n_quad_points
                    batch_g_cids.append(
                        (
                            ne,
                            nq,
                            jnp.asarray(
                                sub.global_cell_ids[offset : offset + ne],
                                dtype=jnp.int32,
                            ),
                        )
                    )
                    offset += ne
            batch_g_cids_tup = tuple(batch_g_cids)

        self._g_cids_jax = g_cids_jax
        self._g_vids_jax = g_vids_jax
        local_anchor = (
            _ElementAnchorIndex.from_x_q(local_space.geometry.x_q)
            if (
                region_global_cell_ids is None
                and not local_space.is_mixed
                and int(local_space.n_elements) > 0
            )
            else None
        )

        def _adapt_static_array(arr: jax.Array, is_spatial: bool) -> jax.Array:
            if not is_spatial or arr.ndim == 0:
                return arr
            if base_het.space is local_space and region_global_cell_ids is None:
                return arr
            if (
                self._n_orig_reg_cells is not None
                and self._reg_in_orig_jax is not None
                and arr.shape[0] == self._n_orig_reg_cells
            ):
                return arr if self._is_identity_reg_map else arr[self._reg_in_orig_jax]
            if arr.shape[0] == n_glob_cells:
                return arr if self._is_identity_cell_map else arr[g_cids_jax]
            if (
                base_het.space is None
                and arr.shape[0] == n_glob_verts
                and n_glob_verts != n_glob_cells
            ):
                return arr if self._is_identity_vert_map else arr[g_vids_jax]
            return arr

        if isinstance(base_het.property_map, Mapping):
            adapted_map: Any = {}
            for raw_k in base_het.property_map.keys():
                k = str(raw_k)
                if k in base_het._callable_fields:
                    adapted_map[k] = _wrap_heterogeneous_callable(
                        base_het._callable_fields[k],
                        n_glob_cells=n_glob_cells,
                        n_loc_cells=n_loc_cells,
                        g_cids_jax=g_cids_jax,
                        local_anchor=local_anchor,
                        batch_g_cids_by_shape=batch_g_cids_tup,
                    )
                else:
                    adapted_map[k] = _adapt_static_array(
                        base_het._static_fields[k],
                        k in base_het._static_spatial_keys,
                    )
        elif callable(base_het.property_map):
            adapted_map = _wrap_heterogeneous_callable(
                base_het.property_map,
                n_glob_cells=n_glob_cells,
                n_loc_cells=n_loc_cells,
                g_cids_jax=g_cids_jax,
                local_anchor=local_anchor,
                batch_g_cids_by_shape=batch_g_cids_tup,
            )
        else:
            adapted_map = _adapt_static_array(
                base_het._static_fields[_VALUE_SENTINEL_KEY],
                _VALUE_SENTINEL_KEY in base_het._static_spatial_keys,
            )

        adapted_base = adapt_physics_for_subdomain(
            base_het.base_physics,
            space,
            region_global_cell_ids=region_global_cell_ids,
            orig_region_elem_idx=orig_region_elem_idx,
        )
        super().__init__(
            adapted_base,
            adapted_map,
            space=(
                None
                if (local_space.is_mixed or region_global_cell_ids is not None)
                else local_space
            ),
            default_params=base_het._default_params,
            vectorized_base=base_het._use_native_batch,
        )
        if self._static_params_carrier is not None:
            self._static_params_carrier = _StaticHetParams(
                self._static_params_carrier.fields,
                self._static_params_carrier.spatial_keys | {_SUBDOMAIN_ADAPTED_SENTINEL},
            )
        self._local_n_quad: int = (
            int(local_space.batches[0].n_quad_points)
            if len(local_space.batches) > 0
            else 1
        )

    def _slice_static_field_leaf(self, v: jax.Array) -> jax.Array:
        if v.ndim == 0:
            return v
        if (
            self._n_orig_reg_cells is not None
            and self._reg_in_orig_jax is not None
            and v.shape[0] == self._n_orig_reg_cells
        ):
            return v if self._is_identity_reg_map else v[self._reg_in_orig_jax]
        if v.shape[0] == self._n_glob_cells:
            return v if self._is_identity_cell_map else v[self._g_cids_jax]
        if (
            self._orig_space is None
            and v.shape[0] == self._n_glob_verts
            and self._n_glob_verts != self._n_glob_cells
        ):
            return v if self._is_identity_vert_map else v[self._g_vids_jax]
        return v

    def _adapt_dynamic_params(self, params: Any, *, allow_nonstatic_slice: bool = False) -> Any:
        if params is None:
            return None
        if isinstance(params, _StaticHetParams):
            if _SUBDOMAIN_ADAPTED_SENTINEL in params.spatial_keys:
                return params
            new_fields = {
                k: (
                    self._slice_static_field_leaf(v)
                    if (k in params.spatial_keys and v.ndim >= 1)
                    else v
                )
                for k, v in params.fields.items()
            }
            return _StaticHetParams(
                new_fields, params.spatial_keys | {_SUBDOMAIN_ADAPTED_SENTINEL}
            )
        if allow_nonstatic_slice and self._orig_space is None:
            if (
                self._n_orig_reg_cells is not None
                and self._reg_in_orig_jax is not None
                and self._n_orig_reg_cells > 1
                and not self._is_identity_reg_map
            ):
                reg_axes = PhysicsModel.param_element_axes(
                    self, params, self._n_orig_reg_cells, 0
                )
                reg_idx = self._reg_in_orig_jax
                params = jax.tree_util.tree_map(
                    lambda lf, ax: jnp.asarray(lf, dtype=jnp.float64)[reg_idx]
                    if ax == 0
                    else lf,
                    params,
                    reg_axes,
                    is_leaf=lambda x: x is None,
                )
            elif self._n_glob_cells > 1 and not self._is_identity_cell_map:
                glob_axes = PhysicsModel.param_element_axes(
                    self, params, self._n_glob_cells, 0
                )
                g_idx = self._g_cids_jax
                params = jax.tree_util.tree_map(
                    lambda lf, ax: jnp.asarray(lf, dtype=jnp.float64)[g_idx]
                    if ax == 0
                    else lf,
                    params,
                    glob_axes,
                    is_leaf=lambda x: x is None,
                )
        return params

    def param_element_axes(
        self,
        params: Any,
        n_elements: int,
        n_quad: int,
    ) -> Any:
        if params is None:
            return None
        if isinstance(params, _StaticHetParams):
            return super().param_element_axes(params, n_elements, n_quad)
        # User parameters passed into global spatial callables are global/replicated, NOT local-element-sliced!
        if self._orig_space is not None:
            return jax.tree_util.tree_map(lambda _: None, params)
        return super().param_element_axes(params, n_elements, n_quad)

    def _coerce_probe_static_leaf(self, k: str, v: jax.Array) -> jax.Array:
        if v.ndim == 0 or v.shape[:2] == (1, 1):
            return v
        base_defs = self.base_physics.default_params()
        def_ndim = (
            jnp.asarray(base_defs[k]).ndim
            if (isinstance(base_defs, Mapping) and k in base_defs and base_defs[k] is not None)
            else None
        )
        if self._orig_space is not None and v.ndim >= 2:
            val_sh = v.shape[2:]
        elif def_ndim is not None:
            if v.ndim == 2 + def_ndim and v.shape[1] == self._local_n_quad:
                val_sh = v.shape[2:]
            elif v.ndim == 1 + def_ndim:
                val_sh = v.shape[1:]
            else:
                val_sh = v.shape[2:] if v.ndim >= 2 else ()
        elif v.ndim >= 2 and v.shape[1] == self._local_n_quad and self._local_n_quad > 1:
            val_sh = v.shape[2:]
        else:
            val_sh = v.shape[1:]
        return (
            v[:1, :1]
            if (v.ndim == 2 + len(val_sh) and v.shape[0] >= 1 and v.shape[1] >= 1)
            else (
                v[:1, None, ...]
                if (v.ndim == 1 + len(val_sh) and v.shape[0] >= 1)
                else jnp.zeros((1, 1, *val_sh), dtype=v.dtype)
            )
        )

    def _evaluate_raw_dict_or_value(
        self,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[dict[str, jax.Array] | None, jax.Array | None]:
        p_eff = self._adapt_dynamic_params(params)
        is_probe_11 = (
            isinstance(x_q, jax.core.Tracer)
            and x_q.ndim == 3
            and x_q.shape[:2] == (1, 1)
            and self._local_n_quad != 1
        ) or (
            isinstance(x_q, jax.core.Tracer)
            and x_q.ndim == 3
            and x_q.shape[:2] == (1, 1)
            and self._n_loc_cells == 0
        )
        if not is_probe_11:
            return super()._evaluate_raw_dict_or_value(x_q, p_eff)

        saved_state = (
            self._disable_anchor_index,
            self._anchor_index,
            self._total_elements,
        )
        if isinstance(p_eff, _StaticHetParams):
            probe_fields = {
                k: (
                    self._coerce_probe_static_leaf(k, v)
                    if (k in p_eff.spatial_keys and v.ndim >= 1)
                    else v
                )
                for k, v in p_eff.fields.items()
            }
            p_probe: Any = _StaticHetParams(probe_fields, p_eff.spatial_keys)
        elif p_eff is None and len(self._static_spatial_keys) > 0:
            probe_fields = {
                k: (
                    self._coerce_probe_static_leaf(k, v)
                    if (k in self._static_spatial_keys and v.ndim >= 1)
                    else v
                )
                for k, v in self._static_fields.items()
            }
            p_probe = _StaticHetParams(
                probe_fields, frozenset(self._static_spatial_keys)
            )
        else:
            p_probe = p_eff
        try:
            return super()._evaluate_raw_dict_or_value(x_q, p_probe)
        finally:
            (
                self._disable_anchor_index,
                self._anchor_index,
                self._total_elements,
            ) = saved_state


class SubdomainElementKernelPhysics(PhysicsModel):
    """Rank-local wrapper for ``uses_element_kernel=True`` physics (trusses, beams, custom elements)."""

    uses_element_kernel: bool = True

    def __init__(
        self,
        base_physics: PhysicsModel,
        space: DistributedFunctionSpace,
        *,
        region_global_cell_ids: np.ndarray | None = None,
        orig_region_elem_idx: np.ndarray | None = None,
    ) -> None:
        self.base_physics = base_physics
        self._n_glob_cells = int(space.subdomain.n_global_cells)
        target_g_cids_np = (
            space.subdomain.global_cell_ids
            if region_global_cell_ids is None
            else np.asarray(region_global_cell_ids, dtype=np.int32).ravel()
        )
        self._n_loc_cells = int(target_g_cids_np.shape[0])
        self._is_identity_cell_map = (self._n_glob_cells == self._n_loc_cells) and bool(
            np.array_equal(
                target_g_cids_np, np.arange(self._n_loc_cells, dtype=np.int32)
            )
        )

        self._n_orig_reg_cells: int | None = None
        self._is_identity_reg_map: bool = True
        self._reg_in_orig_jax: jax.Array | None = None
        if orig_region_elem_idx is not None:
            orig_reg_np = np.asarray(orig_region_elem_idx, dtype=np.int32).ravel()
            self._n_orig_reg_cells = int(orig_reg_np.shape[0])
            orig_map = {int(gc): pos for pos, gc in enumerate(orig_reg_np.tolist())}
            reg_pos_np = np.array(
                [orig_map.get(int(gc), 0) for gc in target_g_cids_np.tolist()],
                dtype=np.int32,
            )
            self._is_identity_reg_map = (
                self._n_orig_reg_cells == self._n_loc_cells
                and bool(
                    np.array_equal(
                        reg_pos_np, np.arange(self._n_loc_cells, dtype=np.int32)
                    )
                )
            )
        else:
            reg_pos_np = None

        with jax.ensure_compile_time_eval():
            self._g_cids_jax = jnp.asarray(target_g_cids_np, dtype=jnp.int32)
            if reg_pos_np is not None:
                self._reg_in_orig_jax = jnp.asarray(reg_pos_np, dtype=jnp.int32)

        self.dim = base_physics.dim
        self.n_components = base_physics.n_components
        self.is_linear = base_physics.is_linear
        self.is_symmetric = base_physics.is_symmetric
        self.is_stateful = base_physics.is_stateful
        self.uses_element_kernel = True

    def adapt_params_from_global(self, params: Any) -> Any:
        """Slice global or region-wide per-cell parameter leaves to this rank's local element order."""
        if params is None:
            return None
        if (
            self._n_orig_reg_cells is not None
            and self._reg_in_orig_jax is not None
            and not self._is_identity_reg_map
        ):
            reg_axes = self.base_physics.param_element_axes(
                params, self._n_orig_reg_cells, 0
            )
            reg_idx = self._reg_in_orig_jax
            return jax.tree_util.tree_map(
                lambda lf, ax: jnp.asarray(lf, dtype=jnp.float64)[reg_idx]
                if ax == 0
                else lf,
                params,
                reg_axes,
                is_leaf=lambda x: x is None,
            )
        if not self._is_identity_cell_map:
            glob_axes = self.base_physics.param_element_axes(
                params, self._n_glob_cells, 0
            )
            g_idx = self._g_cids_jax
            return jax.tree_util.tree_map(
                lambda lf, ax: jnp.asarray(lf, dtype=jnp.float64)[g_idx]
                if ax == 0
                else lf,
                params,
                glob_axes,
                is_leaf=lambda x: x is None,
            )
        return params

    def _slice_elem_params_if_unadapted(self, params: Any, n_elem: int) -> Any:
        if params is None:
            return None
        if (
            self._n_orig_reg_cells is not None
            and self._reg_in_orig_jax is not None
            and n_elem == self._n_loc_cells
            and n_elem != self._n_orig_reg_cells
        ):
            return self.adapt_params_from_global(params)
        if n_elem == self._n_loc_cells and n_elem != self._n_glob_cells:
            return self.adapt_params_from_global(params)
        return params

    def default_params(self) -> Any:
        return self.adapt_params_from_global(self.base_physics.default_params())

    def init_state(self, n_elements: int, n_quad: int) -> Any:
        return self.base_physics.init_state(n_elements, n_quad)

    def param_element_axes(self, params: Any, n_elements: int, n_quad: int) -> Any:
        return self.base_physics.param_element_axes(params, n_elements, n_quad)

    def element_residual(
        self,
        u_e: jax.Array,
        x_e: jax.Array,
        params: Any,
        state: Any = None,
    ) -> tuple[jax.Array, Any]:
        n_elem = int(x_e.shape[0])
        if n_elem == 0:
            n_loc = int(x_e.shape[1])
            z_t = _zero_inexact_touch((u_e, x_e, params, state))
            return jnp.zeros((0, n_loc, self.n_components), dtype=jnp.float64) + z_t, state
        p_loc = self._slice_elem_params_if_unadapted(params, n_elem)
        return self.base_physics.element_residual(u_e, x_e, p_loc, state)

    def element_stiffness(
        self,
        u_e: jax.Array | None,
        x_e: jax.Array,
        params: Any,
        state: Any = None,
    ) -> jax.Array | None:
        n_elem = int(x_e.shape[0])
        if n_elem == 0:
            n_edofs = int(x_e.shape[1]) * self.n_components
            z_t = _zero_inexact_touch((u_e, x_e, params, state))
            return jnp.zeros((0, n_edofs, n_edofs), dtype=jnp.float64) + z_t
        p_loc = self._slice_elem_params_if_unadapted(params, n_elem)
        return self.base_physics.element_stiffness(u_e, x_e, p_loc, state)

    def evaluate_element_derived(
        self,
        name: str,
        u_e: jax.Array,
        x_e: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_quad: int = 2,
    ) -> jax.Array:
        n_elem = int(x_e.shape[0])
        p_loc = (
            self.adapt_params_from_global(params)
            if n_elem == self._n_loc_cells
            else self._slice_elem_params_if_unadapted(params, n_elem)
        )
        sig = inspect.signature(self.base_physics.evaluate_element_derived)
        accepts_nq = "n_quad" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if accepts_nq:
            return self.base_physics.evaluate_element_derived(
                name, u_e, x_e, p_loc, state, n_quad=n_quad
            )
        return self.base_physics.evaluate_element_derived(name, u_e, x_e, p_loc, state)

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        return self.base_physics.derived_quantities()


def adapt_physics_for_subdomain(
    physics: PhysicsModel,
    space: DistributedFunctionSpace,
    *,
    region_global_cell_ids: np.ndarray | None = None,
    orig_region_elem_idx: np.ndarray | None = None,
) -> PhysicsModel:
    """Adapt any :class:`PhysicsModel` cleanly onto ``space``."""
    if isinstance(
        physics,
        (SubdomainRegionPhysics, SubdomainHeterogeneousPhysics, SubdomainElementKernelPhysics),
    ):
        return physics
    from ..xfem.interface import BimaterialPhysics

    if isinstance(physics, BimaterialPhysics):
        neg_sub = adapt_physics_for_subdomain(
            physics.physics_neg,
            space,
            region_global_cell_ids=region_global_cell_ids,
            orig_region_elem_idx=orig_region_elem_idx,
        )
        pos_sub = adapt_physics_for_subdomain(
            physics.physics_pos,
            space,
            region_global_cell_ids=region_global_cell_ids,
            orig_region_elem_idx=orig_region_elem_idx,
        )
        if neg_sub is physics.physics_neg and pos_sub is physics.physics_pos:
            return physics
        return BimaterialPhysics(neg_sub, pos_sub, physics.level_set)
    if isinstance(physics, RegionPhysics):
        return SubdomainRegionPhysics(physics, space)
    if isinstance(physics, HeterogeneousPhysics):
        return SubdomainHeterogeneousPhysics(
            physics,
            space,
            region_global_cell_ids=region_global_cell_ids,
            orig_region_elem_idx=orig_region_elem_idx,
        )
    if physics.uses_element_kernel:
        return SubdomainElementKernelPhysics(
            physics,
            space,
            region_global_cell_ids=region_global_cell_ids,
            orig_region_elem_idx=orig_region_elem_idx,
        )
    return physics


def adapt_subdomain_params(
    adapted_physics: PhysicsModel,
    params: Any,
    space: DistributedFunctionSpace | None = None,
    *,
    _target_g_cids_np: np.ndarray | None = None,
) -> Any:
    """Slice global ``_StaticHetParams`` and per-cell ``(E_global, ...)`` params to subdomain local order."""
    if params is None:
        return None
    if isinstance(adapted_physics, SubdomainRegionPhysics):
        if not isinstance(params, Mapping):
            return params
        sub_g_cids = (
            space.subdomain.global_cell_ids if space is not None else None
        )
        out_reg: dict[Any, Any] = {}
        for k, v in params.items():
            rb = adapted_physics._block_by_key.get(k)
            if rb is None:
                out_reg[k] = v
                continue
            rb_gc = (
                sub_g_cids[rb.elem_idx_np]
                if (sub_g_cids is not None and rb.elem_idx_np.size > 0)
                else (np.empty((0,), dtype=np.int32) if sub_g_cids is not None else None)
            )
            out_reg[k] = adapt_subdomain_params(
                rb.physics, v, space, _target_g_cids_np=rb_gc
            )
        return out_reg
    if isinstance(adapted_physics, SubdomainHeterogeneousPhysics):
        return adapted_physics._adapt_dynamic_params(params, allow_nonstatic_slice=True)
    if isinstance(adapted_physics, SubdomainElementKernelPhysics):
        return adapted_physics.adapt_params_from_global(params)
    if space is not None and not isinstance(adapted_physics, HeterogeneousPhysics):
        n_glob = int(space.subdomain.n_global_cells)
        g_cids_np = (
            space.subdomain.global_cell_ids
            if _target_g_cids_np is None
            else _target_g_cids_np
        )
        n_loc = int(g_cids_np.shape[0])
        is_id = (n_glob == n_loc) and bool(
            np.array_equal(g_cids_np, np.arange(n_loc, dtype=np.int32))
        )
        if n_glob > 1 and not is_id:
            dim = adapted_physics.dim
            u_c = adapted_physics.n_components
            with jax.ensure_compile_time_eval():
                g_cids_j = jnp.asarray(g_cids_np, dtype=jnp.int32)

            def _slice_plain_leaf(lf: Any) -> Any:
                if not isinstance(lf, (jax.Array, np.ndarray)):
                    return lf
                sh = lf.shape
                nd = lf.ndim
                if nd == 0 or sh[0] != n_glob:
                    return lf
                if nd == 1 and (sh == (dim,) or sh == (u_c,)):
                    return lf
                if nd == 2 and (sh == (dim, dim) or sh == (u_c, u_c)):
                    return lf
                if nd == 4 and sh == (u_c, dim, u_c, dim):
                    return lf
                return jnp.asarray(lf, dtype=jnp.float64)[g_cids_j]

            return jax.tree_util.tree_map(
                _slice_plain_leaf, params, is_leaf=lambda x: x is None
            )
    return params


def init_subdomain_physics_state(
    space: DistributedFunctionSpace,
    adapted_physics: PhysicsModel,
) -> Any:
    """Allocate rank-local initial quadrature state with cross-rank consistent PyTree structure."""
    if not adapted_physics.is_stateful:
        return None
    local_space = space.local_space
    if isinstance(adapted_physics, RegionPhysics):
        return adapted_physics.init_state_for_space(local_space)
    if not local_space.is_mixed:
        q0 = local_space.batches[0].n_quad_points if len(local_space.batches) > 0 else 1
        return adapted_physics.init_state(local_space.n_elements, q0)
    return tuple(
        adapted_physics.init_state(b.n_elements, b.n_quad_points)
        for b in local_space.batches
    )


def update_subdomain_quadrature_state(
    space: DistributedFunctionSpace,
    adapted_physics: PhysicsModel,
    u_owned: jax.Array,
    state_old: Any,
    params: Any,
    *,
    u_local_space: jax.Array | None = None,
    basis_params: Any = None,
    quad_params: Any = None,
    interior_body_load: jax.Array | tuple[jax.Array, ...] | None = None,
    vertices: jax.Array | None = None,
) -> Any:
    """Advance rank-local quadrature state while preserving 0-cell region PyTree leaves."""
    if not adapted_physics.is_stateful:
        return None
    local_space = space.local_space
    u_ls = space.owned_to_local_space(u_owned) if u_local_space is None else u_local_space
    p_loc = adapt_subdomain_params(adapted_physics, params, space)
    bp_loc = unwrap_subdomain_batch_pytree(basis_params, space)
    qp_loc = unwrap_subdomain_batch_pytree(quad_params, space)
    verts_loc = resolve_subdomain_vertices(vertices, space)
    z_u = jnp.asarray(0.0, dtype=u_ls.dtype) * jnp.sum(u_ls) + _zero_inexact_touch(
        (p_loc, bp_loc, qp_loc, interior_body_load, verts_loc)
    )

    st_prev = (
        init_subdomain_physics_state(space, adapted_physics)
        if state_old is None
        else state_old
    )
    if local_space.n_elements == 0:
        st_updated = st_prev
    else:
        st_updated = update_quadrature_state(
            local_space,
            adapted_physics,
            u_ls,
            st_prev,
            p_loc,
            basis_params=bp_loc,
            quad_params=qp_loc,
            interior_body_load=interior_body_load,
            vertices=verts_loc,
        )

    # Preserve empty (0, Q, ...) state leaves for 0-cell regions on this rank!
    if isinstance(adapted_physics, RegionPhysics):
        if not local_space.is_mixed:
            q0 = local_space.batches[0].n_quad_points if len(local_space.batches) > 0 else 1
            repaired_single: dict[str | int, Any] = {}
            for rb in adapted_physics.blocks:
                if not rb.physics.is_stateful:
                    repaired_single[rb.key] = None
                elif isinstance(st_updated, Mapping) and st_updated.get(rb.key) is not None:
                    repaired_single[rb.key] = st_updated[rb.key]
                elif isinstance(st_prev, Mapping) and st_prev.get(rb.key) is not None:
                    repaired_single[rb.key] = st_prev[rb.key]
                else:
                    repaired_single[rb.key] = rb.physics.init_state(0, q0)
            return _attach_zero_scalar_to_nonempty_leaves(repaired_single, z_u)

        repaired_mixed: dict[str | int, Any] = {}
        for rb in adapted_physics.blocks:
            if not rb.physics.is_stateful:
                repaired_mixed[rb.key] = None
                continue
            cur_bmap = (
                (st_updated.get(rb.key) if isinstance(st_updated, Mapping) else None) or {}
            )
            prev_bmap = (st_prev.get(rb.key) if isinstance(st_prev, Mapping) else None) or {}
            out_bmap: dict[int, Any] = {}
            for b_idx, batch in enumerate(local_space.batches):
                if b_idx in cur_bmap and cur_bmap[b_idx] is not None:
                    out_bmap[b_idx] = cur_bmap[b_idx]
                elif b_idx in prev_bmap and prev_bmap[b_idx] is not None:
                    out_bmap[b_idx] = prev_bmap[b_idx]
                else:
                    out_bmap[b_idx] = rb.physics.init_state(0, batch.n_quad_points)
            repaired_mixed[rb.key] = out_bmap
        return _attach_zero_scalar_to_nonempty_leaves(repaired_mixed, z_u)

    return _attach_zero_scalar_to_nonempty_leaves(st_updated, z_u)


# ---------------------------------------------------------------------------
# 3. Subdomain ElementContribution Adapters (CohesiveInterface & Custom)
# ---------------------------------------------------------------------------


class SubdomainCohesiveContribution(ElementContribution):
    """Rank-owned slice of a :class:`CohesiveInterface` indexed in ``dof_partition`` local DOFs."""

    def __init__(
        self,
        base_coh: CohesiveInterface,
        idx_c: np.ndarray,
        elem_dofs_part_np: np.ndarray,
        n_global_elements: int,
    ) -> None:
        idx_np = np.asarray(idx_c, dtype=np.int32).ravel()
        edofs_np = np.asarray(elem_dofs_part_np, dtype=np.int32)
        n_sub = int(idx_np.shape[0])

        self._base_coh = base_coh
        self._n_global_elements = int(n_global_elements)
        self._idx_np = idx_np
        self.law = base_coh.law
        self.dim = int(base_coh.dim)
        self.face_element = base_coh.face_element
        self.quadrature = base_coh.quadrature
        self.quadrature_scheme = base_coh.quadrature_scheme
        self.corotational = bool(base_coh.corotational)
        self.thickness = float(base_coh.thickness)
        self.n_elements = n_sub
        self.n_face_nodes = int(base_coh.n_face_nodes)
        self.n_quad = int(base_coh.n_quad)
        self.n_edofs = int(base_coh.n_edofs)

        self.is_linear = bool(base_coh.is_linear)
        self.is_stateful = bool(base_coh.is_stateful)
        self.is_symmetric = bool(base_coh.is_symmetric)
        self.cache_token = getattr(base_coh, "cache_token", 0)

        self._interface_cells_np = base_coh._interface_cells_np[idx_np].copy()
        self._elem_dofs_np = edofs_np
        with jax.ensure_compile_time_eval():
            idx_jax = jnp.asarray(idx_np, dtype=jnp.int32)
            self._idx_jax = idx_jax
            self._elem_dofs_jax = jnp.asarray(edofs_np, dtype=jnp.int32)
            self._X_minus = base_coh._X_minus[idx_jax]
            self._X_plus = base_coh._X_plus[idx_jax]
            self._phi = base_coh._phi
            self._dphi_dxi = base_coh._dphi_dxi
            self._weights = base_coh._weights
            self._orient_signs = base_coh._orient_signs[idx_jax]
            self._R_ref = base_coh._R_ref[idx_jax]
            self._x_q_ref = base_coh._x_q_ref[idx_jax]
            self._dsW_ref = base_coh._dsW_ref[idx_jax]

    @property
    def elem_dofs_np(self) -> np.ndarray:
        return self._elem_dofs_np

    @property
    def elem_dofs(self) -> jax.Array:
        return self._elem_dofs_jax

    def _slice_params(self, params: Any) -> Any:
        if params is None:
            p_in = self.law.default_params()
        else:
            p_in = params
        if self._n_global_elements == self.n_elements or self._n_global_elements == 0:
            return p_in
        g_axes = self.law.param_element_axes(p_in, self._n_global_elements)
        return jax.tree_util.tree_map(
            lambda leaf, ax: leaf[self._idx_jax] if ax == 0 else leaf,
            p_in,
            g_axes,
            is_leaf=lambda x: x is None,
        )

    def default_params(self) -> Any:
        return self.law.default_params()

    def init_state(self) -> Any:
        if not self.is_stateful:
            return None
        return self.law.init_state(self.n_elements, self.n_quad)

    def _extract_face_displacements(
        self, u_part_local: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        u_e = jnp.asarray(u_part_local, dtype=jnp.float64)[self._elem_dofs_jax]
        u_e_3d = u_e.reshape(self.n_elements, 2 * self.n_face_nodes, self.dim)
        return u_e_3d[:, : self.n_face_nodes, :], u_e_3d[:, self.n_face_nodes :, :]

    def _element_forces_and_state(
        self,
        u_minus: jax.Array,
        u_plus: jax.Array,
        params: Any,
        state_old: Any,
    ) -> tuple[jax.Array, Any]:
        p_eff = self._slice_params(params)
        st_in = self.init_state() if (self.is_stateful and state_old is None) else state_old
        if self.corotational:
            x_mid = 0.5 * ((self._X_minus + u_minus) + (self._X_plus + u_plus))
            R, _, dsW = _compute_midsurface_frame(
                x_mid,
                self._phi,
                self._dphi_dxi,
                self._weights,
                self._orient_signs,
                self.thickness,
            )
        else:
            R = self._R_ref
            dsW = self._dsW_ref

        u_jump_q = jnp.einsum("qn,end->eqd", self._phi, u_plus - u_minus)
        delta_loc = jnp.einsum("eqij,eqj->eqi", R, u_jump_q)
        traction_loc, state_new = self.law.evaluate(delta_loc, st_in, p_eff)
        traction_glob = jnp.einsum("eqji,eqj->eqi", R, traction_loc)
        f_plus = jnp.einsum("qn,eqd,eq->end", self._phi, traction_glob, dsW)
        r_elem = jnp.concatenate([-f_plus, f_plus], axis=1)
        return r_elem, state_new

    def assemble_residual(
        self,
        u_flat: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_dofs: int,
    ) -> jax.Array:
        if self.n_elements == 0:
            z_t = _zero_inexact_touch((u_flat, params, state))
            return jnp.zeros((n_dofs,), dtype=jnp.float64) + z_t
        u_minus, u_plus = self._extract_face_displacements(u_flat)
        r_elem, _ = self._element_forces_and_state(u_minus, u_plus, params, state)
        r_flat_e = r_elem.reshape(self.n_elements, self.n_edofs)
        return (
            jnp.zeros((n_dofs,), dtype=jnp.float64)
            .at[self._elem_dofs_jax]
            .add(r_flat_e)
        )

    def assemble_element_stiffness(
        self,
        u_flat: jax.Array | None,
        params: Any,
        state: Any = None,
    ) -> jax.Array:
        if self.n_elements == 0:
            z_t = _zero_inexact_touch((u_flat, params, state))
            return jnp.zeros((0, self.n_edofs, self.n_edofs), dtype=jnp.float64) + z_t

        u_e_flat = (
            jnp.zeros((self.n_elements, self.n_edofs), dtype=jnp.float64)
            if u_flat is None
            else jnp.asarray(u_flat, dtype=jnp.float64)[self._elem_dofs_jax]
        )
        p_eff = self._slice_params(params)
        p_axes = self.law.param_element_axes(p_eff, self.n_elements)
        n_f = self.n_face_nodes
        dim = self.dim

        if self.is_stateful:
            st_eff = self.init_state() if state is None else state
            st_axes = _state_elem_axes(st_eff, self.n_elements)
            if self.corotational:
                def _single_corot_st(
                    u_el_flat: jax.Array,
                    xm_el: jax.Array,
                    xp_el: jax.Array,
                    s_el: jax.Array,
                    p_el: Any,
                    st_el: Any,
                ) -> jax.Array:
                    u_3d = u_el_flat.reshape(2 * n_f, dim)
                    um = u_3d[:n_f][None, ...]
                    up = u_3d[n_f:][None, ...]
                    x_mid = 0.5 * ((xm_el[None, ...] + um) + (xp_el[None, ...] + up))
                    R_e, _, dsW_e = _compute_midsurface_frame(
                        x_mid, self._phi, self._dphi_dxi, self._weights, s_el[None], self.thickness
                    )
                    jump_q = jnp.einsum("qn,end->eqd", self._phi, up - um)
                    d_loc = jnp.einsum("eqij,eqj->eqi", R_e, jump_q)
                    p_b = jax.tree_util.tree_map(
                        lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                        p_el, p_axes, is_leaf=lambda x: x is None,
                    )
                    st_b = jax.tree_util.tree_map(
                        lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                        st_el, st_axes, is_leaf=lambda x: x is None,
                    )
                    t_loc, _ = self.law.evaluate(d_loc, st_b, p_b)
                    t_glob = jnp.einsum("eqji,eqj->eqi", R_e, t_loc)
                    fp = jnp.einsum("qn,eqd,eq->end", self._phi, t_glob, dsW_e)
                    return jnp.concatenate([-fp[0], fp[0]], axis=0).ravel()

                return jax.vmap(
                    jax.jacfwd(_single_corot_st, argnums=0),
                    in_axes=(0, 0, 0, 0, p_axes, st_axes),
                )(u_e_flat, self._X_minus, self._X_plus, self._orient_signs, p_eff, st_eff)

            def _single_ref_st(
                u_el_flat: jax.Array,
                R_el: jax.Array,
                dsW_el: jax.Array,
                p_el: Any,
                st_el: Any,
            ) -> jax.Array:
                u_3d = u_el_flat.reshape(2 * n_f, dim)
                jump_nodal = (u_3d[n_f:] - u_3d[:n_f])[None, ...]
                jump_q = jnp.einsum("qn,end->eqd", self._phi, jump_nodal)
                d_loc = jnp.einsum("qij,eqj->eqi", R_el, jump_q)
                p_b = jax.tree_util.tree_map(
                    lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                    p_el, p_axes, is_leaf=lambda x: x is None,
                )
                st_b = jax.tree_util.tree_map(
                    lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                    st_el, st_axes, is_leaf=lambda x: x is None,
                )
                t_loc, _ = self.law.evaluate(d_loc, st_b, p_b)
                t_glob = jnp.einsum("qji,qj->qi", R_el, t_loc[0])
                fp = jnp.einsum("qn,qd,q->nd", self._phi, t_glob, dsW_el)
                return jnp.concatenate([-fp, fp], axis=0).ravel()

            return jax.vmap(
                jax.jacfwd(_single_ref_st, argnums=0),
                in_axes=(0, 0, 0, p_axes, st_axes),
            )(u_e_flat, self._R_ref, self._dsW_ref, p_eff, st_eff)

        if self.corotational:
            def _single_corot(
                u_el_flat: jax.Array,
                xm_el: jax.Array,
                xp_el: jax.Array,
                s_el: jax.Array,
                p_el: Any,
            ) -> jax.Array:
                u_3d = u_el_flat.reshape(2 * n_f, dim)
                um = u_3d[:n_f][None, ...]
                up = u_3d[n_f:][None, ...]
                x_mid = 0.5 * ((xm_el[None, ...] + um) + (xp_el[None, ...] + up))
                R_e, _, dsW_e = _compute_midsurface_frame(
                    x_mid, self._phi, self._dphi_dxi, self._weights, s_el[None], self.thickness
                )
                jump_q = jnp.einsum("qn,end->eqd", self._phi, up - um)
                d_loc = jnp.einsum("eqij,eqj->eqi", R_e, jump_q)
                p_b = jax.tree_util.tree_map(
                    lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                    p_el, p_axes, is_leaf=lambda x: x is None,
                )
                t_loc, _ = self.law.evaluate(d_loc, None, p_b)
                t_glob = jnp.einsum("eqji,eqj->eqi", R_e, t_loc)
                fp = jnp.einsum("qn,eqd,eq->end", self._phi, t_glob, dsW_e)
                return jnp.concatenate([-fp[0], fp[0]], axis=0).ravel()

            return jax.vmap(
                jax.jacfwd(_single_corot, argnums=0),
                in_axes=(0, 0, 0, 0, p_axes),
            )(u_e_flat, self._X_minus, self._X_plus, self._orient_signs, p_eff)

        def _single_ref(
            u_el_flat: jax.Array,
            R_el: jax.Array,
            dsW_el: jax.Array,
            p_el: Any,
        ) -> jax.Array:
            u_3d = u_el_flat.reshape(2 * n_f, dim)
            jump_nodal = (u_3d[n_f:] - u_3d[:n_f])[None, ...]
            jump_q = jnp.einsum("qn,end->eqd", self._phi, jump_nodal)
            d_loc = jnp.einsum("qij,eqj->eqi", R_el, jump_q)
            p_b = jax.tree_util.tree_map(
                lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                p_el, p_axes, is_leaf=lambda x: x is None,
            )
            t_loc, _ = self.law.evaluate(d_loc, None, p_b)
            t_glob = jnp.einsum("qji,qj->qi", R_el, t_loc[0])
            fp = jnp.einsum("qn,qd,q->nd", self._phi, t_glob, dsW_el)
            return jnp.concatenate([-fp, fp], axis=0).ravel()

        return jax.vmap(
            jax.jacfwd(_single_ref, argnums=0),
            in_axes=(0, 0, 0, p_axes),
        )(u_e_flat, self._R_ref, self._dsW_ref, p_eff)

    def update_state(
        self,
        u_flat: jax.Array,
        state_old: Any,
        params: Any,
    ) -> Any:
        if not self.is_stateful:
            return None
        if self.n_elements == 0:
            return self.init_state() if state_old is None else state_old
        u_minus, u_plus = self._extract_face_displacements(u_flat)
        _, state_new = self._element_forces_and_state(u_minus, u_plus, params, state_old)
        z_u = jnp.asarray(0.0, dtype=u_minus.dtype) * (
            jnp.sum(u_minus) + jnp.sum(u_plus)
        )
        return _attach_zero_scalar_to_nonempty_leaves(state_new, z_u)


class SubdomainGenericContribution(ElementContribution):
    """Subdomain adapter for arbitrary custom :class:`ElementContribution` subclasses."""

    def __init__(
        self,
        base_contrib: ElementContribution,
        space: DistributedFunctionSpace,
        *,
        is_global: bool,
        idx_c: np.ndarray,
        elem_dofs_part_np: np.ndarray,
    ) -> None:
        self._base = base_contrib
        self._space = space
        self._is_global = bool(is_global)
        self._idx_np = np.asarray(idx_c, dtype=np.int32).ravel()
        self._elem_dofs_np = np.asarray(elem_dofs_part_np, dtype=np.int32)

        self.is_linear = bool(base_contrib.is_linear)
        self.is_symmetric = bool(base_contrib.is_symmetric)
        self.is_stateful = bool(base_contrib.is_stateful)
        self.cache_token = getattr(base_contrib, "cache_token", 0)

        with jax.ensure_compile_time_eval():
            self._idx_jax = jnp.asarray(self._idx_np, dtype=jnp.int32)
            self._elem_dofs_jax = jnp.asarray(self._elem_dofs_np, dtype=jnp.int32)

    @property
    def elem_dofs_np(self) -> np.ndarray:
        return self._elem_dofs_np

    @property
    def elem_dofs(self) -> jax.Array:
        return self._elem_dofs_jax

    def default_params(self) -> Any:
        return self._base.default_params()

    def init_state(self) -> Any:
        return self._base.init_state()

    def assemble_residual(
        self,
        u_flat: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_dofs: int,
    ) -> jax.Array:
        if not self._is_global:
            u_ls = self._space.part_local_to_space_dofs(u_flat)
            r_ls = self._base.assemble_residual(
                u_ls, params, state, n_dofs=self._space.n_local_dofs
            )
            r_part = self._space.space_to_part_local_dofs(r_ls)
            if int(r_part.shape[0]) == n_dofs:
                return r_part
            return jnp.pad(r_part, (0, n_dofs - int(r_part.shape[0])))

        u_owned = u_flat[: self._space.n_owned]
        u_glob = self._space.gather_to_global(u_owned)
        r_glob = self._base.assemble_residual(
            u_glob, params, state, n_dofs=self._space.n_dofs_global
        )
        r_owned = self._space.scatter_from_global(r_glob)
        return jnp.concatenate(
            [r_owned, jnp.zeros((n_dofs - self._space.n_owned,), dtype=r_owned.dtype)],
            axis=0,
        )

    def assemble_element_stiffness(
        self,
        u_flat: jax.Array | None,
        params: Any,
        state: Any = None,
    ) -> jax.Array:
        if not self._is_global:
            u_ls = None if u_flat is None else self._space.part_local_to_space_dofs(u_flat)
            K_all = self._base.assemble_element_stiffness(u_ls, params, state)
            return K_all[self._idx_jax]

        u_glob = (
            None
            if u_flat is None
            else self._space.gather_to_global(u_flat[: self._space.n_owned])
        )
        K_all = self._base.assemble_element_stiffness(u_glob, params, state)
        return K_all[self._idx_jax]

    def update_state(
        self,
        u_flat: jax.Array,
        state_old: Any,
        params: Any,
    ) -> Any:
        if not self.is_stateful:
            return state_old
        if not self._is_global:
            u_ls = self._space.part_local_to_space_dofs(u_flat)
            return self._base.update_state(u_ls, state_old, params)
        u_glob = self._space.gather_to_global(u_flat[: self._space.n_owned])
        return self._base.update_state(u_glob, state_old, params)


class SubdomainXFEMInterfaceContribution(ElementContribution):
    """Rank-local slice (or 0-element placeholder) of an XFEM interface contribution."""

    is_stateful: bool = False

    def __init__(
        self,
        base_contrib: ElementContribution | None,
        idx_c: np.ndarray,
        elem_dofs_part_np: np.ndarray,
        u_comp: int,
        *,
        fallback_default_params: Any = None,
        fallback_is_linear: bool = True,
        fallback_is_symmetric: bool = True,
    ) -> None:
        idx_np = np.asarray(idx_c, dtype=np.int32).ravel()
        edofs_np = np.asarray(elem_dofs_part_np, dtype=np.int32)
        self._elem_dofs_np = edofs_np
        self._n_elements = int(edofs_np.shape[0])
        self._n_edofs = int(edofs_np.shape[1]) if edofs_np.ndim == 2 else 0
        self._u_comp = int(u_comp)
        self._n_loc = self._n_edofs // max(self._u_comp, 1)

        if base_contrib is None or self._n_elements == 0:
            self._sliced: Any = None
            self._default_params = (
                base_contrib.default_params()
                if base_contrib is not None
                else fallback_default_params
            )
            self.is_linear = (
                bool(base_contrib.is_linear) if base_contrib is not None else bool(fallback_is_linear)
            )
            self.is_symmetric = (
                bool(base_contrib.is_symmetric) if base_contrib is not None else bool(fallback_is_symmetric)
            )
            self.cache_token = getattr(base_contrib, "cache_token", 0)
            with jax.ensure_compile_time_eval():
                self._elem_dofs_jax = jnp.asarray(edofs_np, dtype=jnp.int32)
            return

        self.is_linear = bool(base_contrib.is_linear)
        self.is_symmetric = bool(base_contrib.is_symmetric)
        self.cache_token = getattr(base_contrib, "cache_token", 0)
        self._default_params = base_contrib.default_params()

        full_n = int(base_contrib.batch.n_elements)  # type: ignore[attr-defined]
        is_full = (self._n_elements == full_n) and bool(
            np.array_equal(idx_np, np.arange(full_n, dtype=np.int32))
        )
        with jax.ensure_compile_time_eval():
            self._elem_dofs_jax = jnp.asarray(edofs_np, dtype=jnp.int32)
            if is_full:
                self._sliced = base_contrib
            else:
                from ..xfem.cut_quadrature import CutElementQuadrature, InterfaceQuadrature

                ij = jnp.asarray(idx_np, dtype=jnp.int32)
                sc = copy.copy(base_contrib)
                sb = copy.copy(base_contrib.batch)  # type: ignore[attr-defined]
                cq = sb.cut_quadrature
                ifq = cq.interface
                ifq_sub = InterfaceQuadrature(
                    xi_q=ifq.xi_q[ij],
                    x_q=ifq.x_q[ij],
                    dsW=ifq.dsW[ij],
                    normals=ifq.normals[ij],
                    phi_ref=ifq.phi_ref[ij],
                    dphi_dx=ifq.dphi_dx[ij],
                    valid_mask=ifq.valid_mask[ij],
                )
                object.__setattr__(
                    sb,
                    "cut_quadrature",
                    CutElementQuadrature(
                        geometry=cq.geometry,
                        xi_q=cq.xi_q[ij],
                        weights_ref=cq.weights_ref[ij],
                        side_sign=cq.side_sign[ij],
                        valid_mask=cq.valid_mask[ij],
                        vol_neg=cq.vol_neg[ij],
                        vol_pos=cq.vol_pos[ij],
                        interface=ifq_sub,
                    ),
                )
                sc.batch = sb  # type: ignore[attr-defined]
                for attr in (
                    "_phi_neg",
                    "_dphi_dx_neg",
                    "_phi_pos",
                    "_dphi_dx_pos",
                    "_vol_neg",
                    "_vol_pos",
                    "_vol_tot",
                    "_inv_h_eff",
                    "hansbo_vol_frac_neg",
                    "hansbo_vol_frac_pos",
                    "_active_neg",
                    "_active_pos",
                    "_inv_h_neg",
                    "_inv_h_pos",
                    "_kap_neg",
                    "_kap_pos",
                ):
                    if hasattr(sc, attr):
                        setattr(sc, attr, getattr(sc, attr)[ij])
                self._sliced = sc

    @property
    def elem_dofs_np(self) -> np.ndarray:
        return self._elem_dofs_np

    @property
    def elem_dofs(self) -> jax.Array:
        return self._elem_dofs_jax

    def default_params(self) -> Any:
        return self._default_params

    def assemble_residual(
        self,
        u_flat: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_dofs: int,
    ) -> jax.Array:
        del state
        if self._n_elements == 0 or self._sliced is None:
            z_t = _zero_inexact_touch((u_flat, params))
            return jnp.zeros((n_dofs,), dtype=jnp.float64) + z_t
        u_e = jnp.asarray(u_flat, dtype=jnp.float64)[self._elem_dofs_jax].reshape(
            self._n_elements, self._n_loc, self._u_comp
        )
        r_e = self._sliced._element_residuals(u_e, params)
        return (
            jnp.zeros((n_dofs,), dtype=r_e.dtype)
            .at[self._elem_dofs_jax]
            .add(r_e.reshape(self._n_elements, self._n_edofs))
        )

    def assemble_element_stiffness(
        self,
        u_flat: jax.Array | None,
        params: Any,
        state: Any = None,
    ) -> jax.Array:
        del state
        if self._n_elements == 0 or self._sliced is None:
            z_t = _zero_inexact_touch((u_flat, params))
            return jnp.zeros((0, self._n_edofs, self._n_edofs), dtype=jnp.float64) + z_t
        u_e = (
            jnp.zeros((self._n_elements, self._n_loc, self._u_comp), dtype=jnp.float64)
            if u_flat is None
            else jnp.asarray(u_flat, dtype=jnp.float64)[self._elem_dofs_jax].reshape(
                self._n_elements, self._n_loc, self._u_comp
            )
        )
        eye_cols = jnp.eye(self._n_edofs, dtype=jnp.float64)

        def _jvp_col(col_vec: jax.Array) -> jax.Array:
            tang_e = jnp.broadcast_to(
                col_vec.reshape(1, self._n_loc, self._u_comp),
                (self._n_elements, self._n_loc, self._u_comp),
            )
            _, dr_e = jax.jvp(
                lambda ue_in: self._sliced._element_residuals(ue_in, params),
                (u_e,),
                (tang_e,),
            )
            return dr_e.reshape(self._n_elements, self._n_edofs)

        return jnp.moveaxis(jax.vmap(_jvp_col)(eye_cols), 0, 2)


class SubdomainXFEMCohesiveContribution(ElementContribution):
    """Rank-local slice (or 0-element lockstep placeholder) of an XFEM cohesive contribution."""

    def __init__(
        self,
        base_contrib: ElementContribution | None,
        idx_c: np.ndarray,
        elem_dofs_part_np: np.ndarray,
        u_comp: int,
        *,
        is_global_cells: bool = False,
        fallback_default_params: Any = None,
        fallback_is_linear: bool = False,
        fallback_is_symmetric: bool = False,
        fallback_is_stateful: bool = False,
        fallback_law: Any = None,
    ) -> None:
        idx_np = np.asarray(idx_c, dtype=np.int32).ravel()
        edofs_np = np.asarray(elem_dofs_part_np, dtype=np.int32)
        self._base_contrib = base_contrib
        self._idx_np = idx_np
        self._elem_dofs_np = edofs_np
        self._n_elements = int(edofs_np.shape[0])
        self._n_edofs = int(edofs_np.shape[1]) if edofs_np.ndim == 2 else 0
        self._u_comp = int(u_comp)
        self._n_loc = self._n_edofs // max(self._u_comp, 1)
        self.cells_are_global = bool(is_global_cells)

        self.law = getattr(base_contrib, "law", None) if base_contrib is not None else fallback_law
        self.crack_level_set = (
            getattr(base_contrib, "crack_level_set", None) if base_contrib is not None else None
        )
        self.is_linear = (
            bool(base_contrib.is_linear) if base_contrib is not None else bool(fallback_is_linear)
        )
        self.is_symmetric = (
            bool(base_contrib.is_symmetric)
            if base_contrib is not None
            else bool(fallback_is_symmetric)
        )
        if self.law is not None:
            self.is_stateful = bool(self.law.is_stateful)
        elif base_contrib is not None:
            self.is_stateful = bool(base_contrib.is_stateful)
        else:
            self.is_stateful = bool(fallback_is_stateful)

        self.cache_token = getattr(base_contrib, "cache_token", 0)
        self._default_params = (
            base_contrib.default_params()
            if base_contrib is not None
            else (self.law.default_params() if self.law is not None else fallback_default_params)
        )

        with jax.ensure_compile_time_eval():
            self._idx_jax = jnp.asarray(idx_np, dtype=jnp.int32)
            self._elem_dofs_jax = jnp.asarray(edofs_np, dtype=jnp.int32)
            if base_contrib is None or self._n_elements == 0:
                self._sliced: Any = None
                self._n_quad = (
                    int(getattr(base_contrib, "_n_quad", 1))
                    if base_contrib is not None
                    else 1
                )
            else:
                self._sliced = base_contrib.slice_elements(idx_np, elem_dofs_np=edofs_np)  # type: ignore[attr-defined]
                self._n_quad = int(self._sliced._n_quad)

    @property
    def sliced_contrib(self) -> Any:
        return self._sliced

    @property
    def elem_dofs_np(self) -> np.ndarray:
        return self._elem_dofs_np

    @property
    def elem_dofs(self) -> jax.Array:
        return self._elem_dofs_jax

    def default_params(self) -> Any:
        return self.law.default_params() if self.law is not None else self._default_params

    def init_state(self) -> Any:
        if not self.is_stateful:
            return None
        if self._sliced is not None and self._n_elements > 0:
            return self._sliced.init_state()
        if self.law is not None:
            return self.law.init_state(0, 1)
        return None

    def assemble_residual(
        self,
        u_flat: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_dofs: int,
    ) -> jax.Array:
        if self._n_elements == 0 or self._sliced is None:
            z_t = _zero_inexact_touch((u_flat, params, state))
            return jnp.zeros((n_dofs,), dtype=jnp.float64) + z_t
        r_out = self._sliced.assemble_residual(u_flat, params, state, n_dofs=n_dofs)
        z_t = _zero_inexact_touch((params, state))
        return r_out + z_t.astype(r_out.dtype)

    def assemble_element_stiffness(
        self,
        u_flat: jax.Array | None,
        params: Any,
        state: Any = None,
    ) -> jax.Array:
        if self._n_elements == 0 or self._sliced is None:
            z_t = _zero_inexact_touch((u_flat, params, state))
            return jnp.zeros((0, self._n_edofs, self._n_edofs), dtype=jnp.float64) + z_t
        K_out = self._sliced.assemble_element_stiffness(u_flat, params, state)
        z_t = _zero_inexact_touch((params, state))
        return K_out + z_t.astype(K_out.dtype)

    def update_state(
        self,
        u_flat: jax.Array,
        state_old: Any,
        params: Any,
    ) -> Any:
        if not self.is_stateful:
            return None
        if self._n_elements == 0 or self._sliced is None:
            st_out = self.init_state() if state_old is None else state_old
            z_t = _zero_inexact_touch((u_flat, params, state_old))
            return _attach_zero_scalar_to_nonempty_leaves(st_out, z_t)
        st_new = self._sliced.update_state(u_flat, state_old, params)
        z_t = _zero_inexact_touch((u_flat, params, state_old))
        return _attach_zero_scalar_to_nonempty_leaves(st_new, z_t)


def adapt_contributions_for_subdomain(
    space: DistributedFunctionSpace,
    contributions: Sequence[ElementContribution],
    *,
    contributions_are_global: bool | None = None,
) -> tuple[ElementContribution, ...]:
    """Partition and adapt ``contributions`` onto ``space`` and update algebraic halo DOFs."""
    from ..xfem.cohesive_crack import _SingleBatchXFEMCohesiveContribution
    from ..xfem.interface import (
        _SingleBatchInterfaceJumpContribution,
        _SingleBatchNitscheInterfaceContribution,
    )

    raw_list = [c_in for c_in in contributions if c_in is not None]
    all_raw_counts = _allgather_pyobj(space.comm, len(raw_list))
    max_raw = max(all_raw_counts) if all_raw_counts else 0
    if max_raw == 0:
        return ()

    per_raw_sublists: list[list[ElementContribution | None]] = []
    for r_idx in range(max_raw):
        c_in = raw_list[r_idx] if r_idx < len(raw_list) else None
        if c_in is None:
            per_raw_sublists.append([])
        elif hasattr(c_in, "to_batch_contributions"):
            per_raw_sublists.append(list(c_in.to_batch_contributions()))  # type: ignore[attr-defined]
        else:
            per_raw_sublists.append([c_in])

    all_slot_subcounts = _allgather_pyobj(
        space.comm, [len(s) for s in per_raw_sublists]
    )
    expanded_aligned: list[ElementContribution | None] = []
    for r_idx in range(max_raw):
        max_sub_r = max(rc[r_idx] for rc in all_slot_subcounts) if all_slot_subcounts else 0
        s_list = per_raw_sublists[r_idx]
        expanded_aligned.extend(s_list)
        if len(s_list) < max_sub_r:
            expanded_aligned.extend([None] * (max_sub_r - len(s_list)))

    contribs_tup = tuple(expanded_aligned)
    max_contribs = len(contribs_tup)
    if max_contribs == 0:
        return ()

    rk = int(space.comm.rank)
    g_dof_owner = space.global_dof_owner
    my_gcell_set = set(int(gc) for gc in space.subdomain.global_cell_ids.tolist())

    per_contrib_specs: list[tuple[ElementContribution | None, bool, np.ndarray, np.ndarray, Any]] = []
    extra_global_blocks: list[np.ndarray] = []
    extra_needed_gids_parts: list[np.ndarray] = []

    for k_c in range(max_contribs):
        c = contribs_tup[k_c] if k_c < len(contribs_tup) else None
        if c is None or isinstance(
            c,
            (
                SubdomainCohesiveContribution,
                SubdomainGenericContribution,
                SubdomainXFEMInterfaceContribution,
                SubdomainXFEMCohesiveContribution,
            ),
        ):
            fb_self = (
                None
                if c is None
                else (
                    int(c.elem_dofs_np.shape[1]) if c.elem_dofs_np.ndim == 2 else 0,
                    c.default_params(),
                    bool(c.is_linear),
                    bool(c.is_symmetric),
                    bool(c.is_stateful),
                    getattr(c, "law", None),
                )
            )
            meta_none = _allgather_pyobj(space.comm, (False, [], fb_self))
            if c is not None:
                per_contrib_specs.append((c, False, np.empty((0,), dtype=np.int32), c.elem_dofs_np, fb_self))
            else:
                fb_info = next((m[2] for m in meta_none if m[2] is not None), None)
                if fb_info is not None:
                    n_ed_fb = int(fb_info[0])
                    per_contrib_specs.append(
                        (None, False, np.empty((0,), dtype=np.int32), np.empty((0, n_ed_fb), dtype=np.int32), fb_info)
                    )
            continue

        is_xfem_coh = isinstance(c, _SingleBatchXFEMCohesiveContribution)
        is_xfem_sb = is_xfem_coh or isinstance(
            c, (_SingleBatchInterfaceJumpContribution, _SingleBatchNitscheInterfaceContribution)
        )
        edofs_raw = np.asarray(c.elem_dofs_np, dtype=np.int32)
        if contributions_are_global is not None:
            is_glob_cand = bool(contributions_are_global)
        elif is_xfem_sb and getattr(c, "space", None) is space.local_space:
            is_glob_cand = False
        elif is_xfem_sb and getattr(c, "space", None) is not space.local_space:
            is_glob_cand = True
        else:
            c_mesh = getattr(c, "mesh", None)
            c_space = getattr(c, "space", None)
            if c_mesh is not None and c_mesh is space.subdomain.mesh:
                is_glob_cand = False
            elif c_space is not None and c_space is space.local_space:
                is_glob_cand = False
            elif c_space is not None and c_space is not space.local_space:
                is_glob_cand = True
            elif edofs_raw.size > 0 and int(edofs_raw.max()) >= space.n_local_dofs:
                is_glob_cand = True
            elif (
                c_mesh is not None
                and c_mesh.n_vertices == space.subdomain.n_global_vertices
                and space.subdomain.n_global_vertices != space.subdomain.mesh.n_vertices
            ):
                is_glob_cand = True
            else:
                is_glob_cand = int(space.comm.size) == 1

        ls_gids = space.local_space_global_dof_ids
        g_edofs_loc = (
            ls_gids[edofs_raw]
            if (not is_glob_cand and edofs_raw.size > 0 and int(edofs_raw.max()) < ls_gids.shape[0])
            else np.empty((0, edofs_raw.shape[1] if edofs_raw.ndim == 2 else 0), dtype=np.int32)
        )
        my_row_keys = [tuple(sorted(int(d) for d in row)) for row in g_edofs_loc]
        fb_meta = (
            int(edofs_raw.shape[1]) if edofs_raw.ndim == 2 else 0,
            c.default_params(),
            bool(c.is_linear),
            bool(c.is_symmetric),
            bool(c.is_stateful),
            getattr(c, "law", None) if is_xfem_coh else None,
        )

        all_c_meta = _allgather_pyobj(space.comm, (is_glob_cand, my_row_keys, fb_meta))
        is_glob = any(bool(m[0]) for m in all_c_meta)

        if is_glob:
            if edofs_raw.shape[0] > 0:
                if is_xfem_sb:
                    gc_batch = np.asarray(
                        getattr(c, "global_cell_indices", c.batch.global_cell_indices),  # type: ignore[attr-defined]
                        dtype=np.int32,
                    )
                    idx_c = np.array(
                        [i for i, gc in enumerate(gc_batch.tolist()) if gc in my_gcell_set],
                        dtype=np.int32,
                    )
                else:
                    owners = g_dof_owner[edofs_raw[:, 0]]
                    idx_c = np.flatnonzero(owners == rk).astype(np.int32)
                g_edofs_sub = edofs_raw[idx_c]
            else:
                idx_c = np.empty((0,), dtype=np.int32)
                g_edofs_sub = np.empty((0, edofs_raw.shape[1] if edofs_raw.ndim == 2 else 0), dtype=np.int32)
        else:
            g_edofs_loc = (
                ls_gids[edofs_raw]
                if edofs_raw.size > 0
                else np.empty_like(edofs_raw, dtype=np.int32)
            )
            my_keys_actual = [tuple(sorted(int(d) for d in row)) for row in g_edofs_loc]
            seen_earlier: set[tuple[int, ...]] = set()
            for prev_r in range(rk):
                seen_earlier.update(all_c_meta[prev_r][1])
            keep_rows = [
                e_i
                for e_i, k_tup in enumerate(my_keys_actual)
                if k_tup not in seen_earlier
            ]
            idx_c = np.asarray(keep_rows, dtype=np.int32)
            g_edofs_sub = (
                g_edofs_loc[idx_c]
                if idx_c.size > 0
                else np.empty((0, edofs_raw.shape[1] if edofs_raw.ndim == 2 else 0), dtype=np.int32)
            )

        if g_edofs_sub.size > 0:
            extra_global_blocks.append(g_edofs_sub)
            extra_needed_gids_parts.append(g_edofs_sub.ravel())
        per_contrib_specs.append((c, is_glob, idx_c, g_edofs_sub, fb_meta))

    needed_gids = (
        np.unique(np.concatenate(extra_needed_gids_parts)).astype(np.int32)
        if extra_needed_gids_parts
        else None
    )
    part = space.ensure_coupled_global_dof_blocks(
        extra_global_blocks, extra_needed_halo_gids=needed_gids
    )

    # Build global DOF -> dof_partition local index [0, n_owned + n_halo)
    n_tot_loc = part.n_owned + part.n_halo
    g2part = np.full((space.n_dofs_global,), -1, dtype=np.int32)
    if part.n_owned > 0:
        g2part[part.owned_global_ids] = np.arange(part.n_owned, dtype=np.int32)
    if part.n_halo > 0:
        g2part[part.halo_global_ids] = np.arange(
            part.n_owned, n_tot_loc, dtype=np.int32
        )

    adapted: list[ElementContribution] = []
    for c, is_glob, idx_c, g_edofs_sub, fb_meta in per_contrib_specs:
        if isinstance(
            c,
            (
                SubdomainCohesiveContribution,
                SubdomainGenericContribution,
                SubdomainXFEMInterfaceContribution,
                SubdomainXFEMCohesiveContribution,
            ),
        ):
            adapted.append(c)
            continue
        if g_edofs_sub.size > 0:
            edofs_part = g2part[g_edofs_sub].astype(np.int32)
            if np.any(edofs_part < 0):
                raise RuntimeError(
                    f"Rank {rk}: contribution global DOFs failed to map into dof_partition."
                )
        else:
            edofs_part = np.empty(g_edofs_sub.shape, dtype=np.int32)

        _, fb_def_p, fb_lin, fb_sym, fb_st, fb_law = (
            fb_meta if fb_meta is not None else (0, None, True, True, False, None)
        )
        if isinstance(c, _SingleBatchXFEMCohesiveContribution) or (
            c is None and fb_law is not None
        ):
            adapted.append(
                SubdomainXFEMCohesiveContribution(
                    c,
                    idx_c,
                    edofs_part,
                    space.n_components,
                    is_global_cells=is_glob,
                    fallback_default_params=fb_def_p,
                    fallback_is_linear=fb_lin,
                    fallback_is_symmetric=fb_sym,
                    fallback_is_stateful=fb_st,
                    fallback_law=fb_law,
                )
            )
        elif c is None or isinstance(
            c,
            (
                _SingleBatchInterfaceJumpContribution,
                _SingleBatchNitscheInterfaceContribution,
            ),
        ):
            adapted.append(
                SubdomainXFEMInterfaceContribution(
                    c,
                    idx_c,
                    edofs_part,
                    space.n_components,
                    fallback_default_params=fb_def_p,
                    fallback_is_linear=fb_lin,
                    fallback_is_symmetric=fb_sym,
                )
            )
        elif isinstance(c, CohesiveInterface):
            adapted.append(
                SubdomainCohesiveContribution(
                    c,
                    idx_c,
                    edofs_part,
                    n_global_elements=int(c.n_elements),
                )
            )
        else:
            adapted.append(
                SubdomainGenericContribution(
                    c,
                    space,
                    is_global=is_glob,
                    idx_c=idx_c,
                    elem_dofs_part_np=edofs_part,
                )
            )

    return tuple(adapted)


# ---------------------------------------------------------------------------
# 4. Distributed DirichletBC & NeumannBC Compilation (bcs_are_global: bool)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _DirichletPeerTransferPlan:
    """Static peer transfer plan for non-owner halo :class:`DirichletBC` dynamic overrides."""

    n_send: int
    send_ranks: tuple[int, ...]
    send_counts: tuple[int, ...]
    send_displs: tuple[int, ...]
    recv_ranks: tuple[int, ...]
    recv_counts: tuple[int, ...]
    recv_displs: tuple[int, ...]
    recv_owned_dofs: jax.Array


@dataclass(frozen=True)
class _DirichletLocalSpec:
    """Per-BC rank-local evaluation metadata for pure-JAX dynamic Dirichlet updates."""

    bc: DirichletBC
    local_owned_nodes: np.ndarray
    global_value_slice_idx: jax.Array | None
    n_source_nodes: int
    owned_target_dofs: jax.Array
    owned_enrich_dofs: jax.Array
    send_halo_local_nodes: np.ndarray
    send_halo_src_sel_jax: jax.Array | None
    send_buf_slots: jax.Array
    send_val_pick_idx: jax.Array


@dataclass(frozen=True)
class CompiledDistributedDirichletBC:
    """Globally deduplicated (last-BC-wins) distributed Dirichlet constraint buffers."""

    owned_dep_dofs: jax.Array
    owned_values: jax.Array
    owned_constrained_mask: jax.Array
    owned_full_values: jax.Array
    owned_all_enrich_dofs: jax.Array
    global_dep_dofs_np: np.ndarray
    global_dep_values_np: np.ndarray
    n_global_constrained: int
    has_nonzero_global: bool
    bcs_are_global: bool
    n_input_bcs: int
    max_input_bcs: int
    has_callable_bc: bool
    can_eval_purely_local: bool
    local_specs: tuple[_DirichletLocalSpec, ...]
    peer_transfer_plan: _DirichletPeerTransferPlan | None = None
    owned_xfem_trace_mask: jax.Array | None = None
    global_trace_mpcs: tuple[MultiPointConstraint, ...] = ()

    @property
    def n_owned_constrained(self) -> int:
        return int(self.owned_dep_dofs.shape[0])


def _project_distributed_xfem_cut_dirichlet_traces(
    space: DistributedFunctionSpace,
    bcs_tup: tuple[DirichletBC, ...],
    *,
    bcs_are_global: bool,
    global_assigned: np.ndarray,
    global_val_buf: np.ndarray,
    global_winner_rank: np.ndarray,
    global_winner_step: np.ndarray,
    trace_tol: float = 1e-24,
    eig_rtol: float = 1e-11,
) -> tuple[MultiPointConstraint, ...]:
    """Collectively solve cut-boundary $L^2(\\partial\\Omega_D)$ trace projection for global XFEM DOFs."""
    from ..fem.bcs import _map_facets_to_parent_cells_batched
    from ..xfem.interface import (
        _connected_components_symmetric,
        _evaluate_xfem_on_boundary_facet,
    )

    comm = space.comm
    rk = int(comm.rank)
    sub = space.subdomain
    ls = space.local_space
    u_comp = space.n_components
    n_std_glob = int(space.n_std_dofs_global)
    n_enr_recs_glob = int(space.n_enr_dofs_global) // max(u_comp, 1)
    if n_enr_recs_glob == 0:
        return ()

    fblocks_ext = exterior_boundary_facet_blocks(sub, comm)
    g_verts = sub.global_vertex_ids
    ls_gids = space.local_space_global_dof_ids

    my_block_fkeys: list[list[tuple[int, ...]]] = []
    for fb in fblocks_ext:
        n_fc = 1 if fb.cell_type is None else fb.cell_type.n_vertices
        my_block_fkeys.append(
            [
                tuple(sorted(int(g_verts[v]) for v in fb.facets[i, :n_fc]))
                for i in range(fb.n_facets)
            ]
        )
    all_fkeys = _allgather_pyobj(comm, my_block_fkeys)
    seen_prev: set[tuple[int, ...]] = set()
    for prev_r in range(rk):
        for blk_keys in all_fkeys[prev_r]:
            seen_prev.update(blk_keys)

    gnode_comp_ass = global_assigned[:n_std_glob].reshape(sub.n_global_vertices, u_comp)
    gnode_comp_step = global_winner_step[:n_std_glob].reshape(
        sub.n_global_vertices, u_comp
    )

    loc_node_comp_bc = np.full((ls.n_nodes, u_comp), -1, dtype=np.int32)
    if not bcs_are_global:
        for bc_i, bc in enumerate(bcs_tup):
            if bc.nodes.size == 0:
                continue
            if bc.component is not None:
                loc_node_comp_bc[bc.nodes, int(bc.component)] = bc_i
            else:
                loc_node_comp_bc[bc.nodes, :] = bc_i

    M_tr_loc = np.zeros((u_comp, n_enr_recs_glob, n_enr_recs_glob), dtype=np.float64)
    b_tr_loc = np.zeros((u_comp, n_enr_recs_glob), dtype=np.float64)
    f_meas_loc = np.zeros((u_comp, n_enr_recs_glob), dtype=np.float64)

    if getattr(ls, "n_enr_dofs", 0) > 0 and fblocks_ext:
        facet_eval_cache: dict[
            tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        for comp in range(u_comp):
            for fb_idx, (fb, f_keys) in enumerate(zip(fblocks_ext, my_block_fkeys)):
                if fb.n_facets == 0 or fb.cell_type is None:
                    continue
                gf_conn = g_verts[fb.facets]
                full_dir = np.all(gnode_comp_ass[gf_conn, comp], axis=1)
                cand_f = np.array(
                    [
                        i
                        for i in np.flatnonzero(full_dir).tolist()
                        if f_keys[i] not in seen_prev
                    ],
                    dtype=np.int32,
                )
                if cand_f.size == 0:
                    continue

                sub_facets = fb.facets[cand_f]
                b_ids, p_cells, l_fidx = _map_facets_to_parent_cells_batched(
                    ls, sub_facets  # type: ignore[arg-type]
                )
                for pos, f_orig in enumerate(cand_f.tolist()):
                    b_i = int(b_ids[pos])
                    row_e = int(p_cells[pos])
                    batch = ls.batches[b_i]
                    if not getattr(batch, "is_enriched", False):
                        continue

                    cache_key = (fb_idx, f_orig)
                    cached_fe = facet_eval_cache.get(cache_key)
                    if cached_fe is None:
                        cached_fe = _evaluate_xfem_on_boundary_facet(
                            ls, fb, f_orig, b_i, row_e, int(l_fidx[pos])  # type: ignore[arg-type]
                        )
                        facet_eval_cache[cache_key] = cached_fe
                    x_q, dsW, phi_std_q, phi_enr_q = cached_fe
                    if phi_enr_q.shape[1] == 0:
                        continue

                    dom_bc: DirichletBC | None = None
                    if bcs_are_global:
                        dom_step = int(np.max(gnode_comp_step[gf_conn[f_orig], comp]))
                        if 0 <= dom_step < len(bcs_tup):
                            dom_bc = bcs_tup[dom_step]
                    else:
                        loc_steps = loc_node_comp_bc[fb.facets[f_orig], comp]
                        max_loc = int(np.max(loc_steps)) if loc_steps.size > 0 else -1
                        if 0 <= max_loc < len(bcs_tup):
                            dom_bc = bcs_tup[max_loc]
                        else:
                            dom_step = int(np.max(gnode_comp_step[gf_conn[f_orig], comp]))
                            if 0 <= dom_step < len(bcs_tup):
                                dom_bc = bcs_tup[dom_step]

                    if dom_bc is None:
                        g_q = np.zeros((x_q.shape[0],), dtype=np.float64)
                    elif dom_bc.component is not None:
                        g_q = _evaluate_bc_values(
                            dom_bc.value, x_q, u_comp, dom_bc.component
                        )
                    else:
                        g_q = _evaluate_bc_values(dom_bc.value, x_q, u_comp, None)[
                            :, comp
                        ]

                    g_cell_nodes = g_verts[batch.cells_np[row_e]]
                    u_std_e = global_val_buf[g_cell_nodes * u_comp + comp]
                    g_rem = g_q - (phi_std_q @ u_std_e)

                    n_std_ed = batch.n_std_shape_functions * u_comp  # type: ignore[attr-defined]
                    loc_enr_dofs = batch.elem_dofs_np[row_e, n_std_ed + comp :: u_comp]
                    g_enr_dofs = ls_gids[loc_enr_dofs]
                    rec_ids = ((g_enr_dofs - n_std_glob) // u_comp).astype(np.int32)

                    w_phi_e = phi_enr_q * dsW[:, None]
                    M_tr_loc[comp][np.ix_(rec_ids, rec_ids)] += phi_enr_q.T @ w_phi_e
                    b_tr_loc[comp, rec_ids] += w_phi_e.T @ g_rem
                    f_meas_loc[comp, rec_ids] += float(np.sum(dsW))

    all_tr = _allgather_pyobj(comm, (M_tr_loc, b_tr_loc, f_meas_loc))
    M_tr_glob = sum(t[0] for t in all_tr)
    b_tr_glob = sum(t[1] for t in all_tr)
    f_meas_glob = sum(t[2] for t in all_tr)
    g_dof_owner = space.global_dof_owner

    trace_mpcs: list[MultiPointConstraint] = []
    for comp in range(u_comp):
        M_c = M_tr_glob[comp]
        b_c = b_tr_glob[comp]
        fm_c = f_meas_glob[comp]
        diag = np.diag(M_c)
        active_recs = np.flatnonzero(diag > trace_tol * np.maximum(fm_c, 1e-30))
        if active_recs.size == 0:
            continue
        M_sub = M_c[np.ix_(active_recs, active_recs)]
        b_sub = b_c[active_recs]
        d_all = np.sqrt(np.maximum(np.diag(M_sub), 1e-30))
        M_eq_all = (M_sub / d_all[:, None]) / d_all[None, :]
        M_eq_all = 0.5 * (M_eq_all + M_eq_all.T)
        comps = _connected_components_symmetric(np.abs(M_eq_all) > 1e-14)

        for comp_loc in comps:
            m = int(comp_loc.shape[0])
            recs_c = active_recs[comp_loc]
            d_c = d_all[comp_loc]
            M_eq = M_eq_all[np.ix_(comp_loc, comp_loc)]
            b_eq = b_sub[comp_loc] / d_c
            target_gdofs = (n_std_glob + recs_c * u_comp + comp).astype(np.int32)

            eigvals, eigvecs = np.linalg.eigh(M_eq)
            lam_max = float(np.max(eigvals))
            if lam_max <= 1e-14:
                continue
            keep = eigvals > eig_rtol * lam_max
            rank = int(np.sum(keep))
            if rank <= 0:
                continue

            if rank == m:
                with jax.ensure_compile_time_eval():
                    y_sol_jax, _ = _jetsci_solve_direct(
                        jnp.asarray(M_eq, dtype=jnp.float64),
                        jnp.asarray(b_eq, dtype=jnp.float64),
                        symmetric=True,
                    )
                a_sol = np.asarray(y_sol_jax, dtype=np.float64) / d_c
                global_assigned[target_gdofs] = True
                global_val_buf[target_gdofs] = a_sol
                global_winner_rank[target_gdofs] = g_dof_owner[target_gdofs]
                global_winner_step[target_gdofs] = -3
                continue

            V_r = eigvecs[:, keep]
            lam_r = eigvals[keep]
            c_r = (V_r.T @ b_eq) / lam_r

            A = V_r.T.copy()
            rhs = c_r.copy()
            perm = list(range(m))
            eff_rank = rank
            for r in range(rank):
                sub_m = np.abs(A[r:, r:])
                pr_off, pc_off = divmod(int(np.argmax(sub_m)), m - r)
                pr = r + pr_off
                pc = r + pc_off
                piv = float(A[pr, pc])
                if abs(piv) <= 1e-12:
                    eff_rank = r
                    break
                if pr != r:
                    A[[r, pr]] = A[[pr, r]]
                    rhs[[r, pr]] = rhs[[pr, r]]
                if pc != r:
                    A[:, [r, pc]] = A[:, [pc, r]]
                    perm[r], perm[pc] = perm[pc], perm[r]
                A[r] /= piv
                rhs[r] /= piv
                for row in range(rank):
                    if row != r and abs(A[row, r]) > 0.0:
                        fac = A[row, r]
                        A[row] -= fac * A[r]
                        rhs[row] -= fac * rhs[r]

            for r in range(eff_rank):
                piv_pos = perm[r]
                dep_dof = int(target_gdofs[piv_pos])
                d_piv = float(d_c[piv_pos])
                off_val = float(rhs[r]) / d_piv
                ind_pairs: list[tuple[int, float]] = []
                for j in range(eff_rank, m):
                    free_pos = perm[j]
                    w_j = -float(A[r, j]) * float(d_c[free_pos]) / d_piv
                    if abs(w_j) > 1e-13:
                        ind_pairs.append((int(target_gdofs[free_pos]), w_j))
                if not ind_pairs:
                    global_assigned[dep_dof] = True
                    global_val_buf[dep_dof] = off_val
                    global_winner_rank[dep_dof] = g_dof_owner[dep_dof]
                    global_winner_step[dep_dof] = -3
                else:
                    trace_mpcs.append(
                        MultiPointConstraint(
                            dependent_dof=dep_dof,
                            independent_dofs=tuple(d for d, _ in ind_pairs),
                            weights=tuple(w for _, w in ind_pairs),
                            offset=off_val,
                        )
                    )
    return tuple(trace_mpcs)


def compile_distributed_dirichlet_bcs(
    space: DistributedFunctionSpace,
    dirichlet_bcs: Sequence[DirichletBC],
    *,
    bcs_are_global: bool = False,
) -> CompiledDistributedDirichletBC:
    """Compile and globally deduplicate (last-BC-wins) :class:`DirichletBC`s across ``space.comm``."""
    comm = space.comm
    rk = int(comm.rank)
    size = int(comm.size)
    sub = space.subdomain
    ls = space.local_space
    u_comp = space.n_components
    n_dpn = space.n_dofs_per_node
    stride = n_dpn * u_comp
    n_owned_verts = int(sub.n_owned_vertices)
    owned_gverts = sub.owned_global_vertex_ids

    gvert_to_owned_loc = np.full((sub.n_global_vertices,), -1, dtype=np.int32)
    if n_owned_verts > 0:
        gvert_to_owned_loc[owned_gverts] = np.arange(n_owned_verts, dtype=np.int32)

    bcs_tup = tuple(dirichlet_bcs)
    n_bcs = len(bcs_tup)

    all_bc_counts = _allgather_pyobj(comm, n_bcs)
    same_bc_count = len(set(all_bc_counts)) == 1
    max_k = max(all_bc_counts) if all_bc_counts else 0

    global_assigned = np.zeros((space.n_dofs_global,), dtype=bool)
    global_val_buf = np.zeros((space.n_dofs_global,), dtype=np.float64)
    global_winner_rank = np.full((space.n_dofs_global,), -1, dtype=np.int32)
    global_winner_step = np.full((space.n_dofs_global,), -1, dtype=np.int32)
    global_winner_pos = np.full((space.n_dofs_global,), -1, dtype=np.int32)

    raw_local_step_data: list[tuple[DirichletBC, np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]] = []

    for k in range(max_k):
        has_k = k < n_bcs
        bc_k = bcs_tup[k] if has_k else None

        if bcs_are_global:
            assert bc_k is not None
            g_nodes_k = bc_k.nodes
            n_src_k = int(g_nodes_k.shape[0])
            in_owned_mask = (g_nodes_k >= 0) & (g_nodes_k < sub.n_global_vertices)
            owned_loc_for_src = np.where(
                in_owned_mask,
                gvert_to_owned_loc[
                    np.clip(g_nodes_k, 0, max(sub.n_global_vertices - 1, 0))
                ],
                -1,
            )
            sel_src = np.flatnonzero(owned_loc_for_src >= 0).astype(np.int32)
            my_owned_loc_nodes = owned_loc_for_src[sel_src].astype(np.int32)
            coords_owned = sub.mesh.vertices[my_owned_loc_nodes]

            if sel_src.size == 0:
                vals_owned_np = (
                    np.zeros((0,), dtype=np.float64)
                    if bc_k.component is not None
                    else np.zeros((0, u_comp), dtype=np.float64)
                )
            elif callable(bc_k.value):
                vals_owned_np = _evaluate_bc_values(
                    bc_k.value, coords_owned, u_comp, bc_k.component
                )
            else:
                arr_v = np.asarray(bc_k.value, dtype=np.float64)
                if (
                    arr_v.ndim >= 1
                    and arr_v.shape[0] == n_src_k
                    and not (
                        bc_k.component is None
                        and arr_v.shape == (u_comp,)
                        and n_src_k != sel_src.size
                    )
                ):
                    if (
                        bc_k.component is None
                        and arr_v.shape == (u_comp,)
                        and n_src_k == u_comp
                    ):
                        vals_owned_np = _evaluate_bc_values(
                            arr_v, coords_owned, u_comp, None
                        )
                    else:
                        vals_owned_np = _evaluate_bc_values(
                            arr_v[sel_src], coords_owned, u_comp, bc_k.component
                        )
                else:
                    vals_owned_np = _evaluate_bc_values(
                        bc_k.value, coords_owned, u_comp, bc_k.component
                    )

            my_owned_gnodes = sub.global_vertex_ids[my_owned_loc_nodes]
            if bc_k.component is not None:
                c_int = int(bc_k.component)
                gdofs_k = (my_owned_gnodes * stride + c_int).astype(np.int32)
                gvals_k = vals_owned_np.ravel().astype(np.float64)
                genrich_k = (
                    (
                        my_owned_gnodes[:, None] * stride
                        + np.arange(1, n_dpn, dtype=np.int32)[None, :] * u_comp
                        + c_int
                    ).ravel().astype(np.int32)
                    if n_dpn > 1 and my_owned_gnodes.size > 0
                    else np.empty((0,), dtype=np.int32)
                )
            else:
                gdofs_k = (
                    my_owned_gnodes[:, None] * stride
                    + np.arange(u_comp, dtype=np.int32)[None, :]
                ).ravel().astype(np.int32)
                gvals_k = vals_owned_np.ravel().astype(np.float64)
                if n_dpn > 1 and my_owned_gnodes.size > 0:
                    slots_e = (
                        np.arange(1, n_dpn, dtype=np.int32)[:, None] * u_comp
                        + np.arange(u_comp, dtype=np.int32)[None, :]
                    ).ravel()
                    genrich_k = (
                        my_owned_gnodes[:, None] * stride + slots_e[None, :]
                    ).ravel().astype(np.int32)
                else:
                    genrich_k = np.empty((0,), dtype=np.int32)

            packets_k = _allgather_pyobj(comm, (gdofs_k, gvals_k, genrich_k))
            for s_rank, (gd_r, gv_r, ge_r) in enumerate(packets_k):
                if gd_r.size > 0:
                    global_assigned[gd_r] = True
                    global_val_buf[gd_r] = gv_r
                    global_winner_rank[gd_r] = s_rank
                    global_winner_step[gd_r] = k
                    global_winner_pos[gd_r] = np.arange(gd_r.shape[0], dtype=np.int32)
                if ge_r.size > 0:
                    global_assigned[ge_r] = True
                    global_val_buf[ge_r] = 0.0
                    global_winner_rank[ge_r] = s_rank
                    global_winner_step[ge_r] = -2
                    global_winner_pos[ge_r] = -1

            owned_tdofs_np = ls.dof_index(
                my_owned_loc_nodes, component=bc_k.component, enrichment=0
            ).astype(np.int32)
            owned_edofs_np = (
                ls.enrichment_dof_index(
                    my_owned_loc_nodes, component=bc_k.component
                ).astype(np.int32)
                if n_dpn > 1 and my_owned_loc_nodes.size > 0
                else np.empty((0,), dtype=np.int32)
            )
            raw_local_step_data.append(
                (
                    bc_k,
                    my_owned_loc_nodes,
                    sel_src,
                    n_src_k,
                    owned_tdofs_np,
                    owned_edofs_np,
                )
            )
        else:
            # Rank-local Dirichlet BCs
            if has_k and bc_k is not None and bc_k.nodes.size > 0:
                loc_nodes = bc_k.nodes
                coords_loc = sub.mesh.vertices[loc_nodes]
                vals_loc_np = _evaluate_bc_values(
                    bc_k.value, coords_loc, u_comp, bc_k.component
                )
                gnodes_loc = sub.global_vertex_ids[loc_nodes]
                is_owner_mask = loc_nodes < n_owned_verts
                if bc_k.component is not None:
                    c_int = int(bc_k.component)
                    gdofs_loc = (gnodes_loc * stride + c_int).astype(np.int32)
                    gvals_loc = vals_loc_np.ravel().astype(np.float64)
                    own_flags = is_owner_mask
                    genrich_loc = (
                        (
                            gnodes_loc[:, None] * stride
                            + np.arange(1, n_dpn, dtype=np.int32)[None, :] * u_comp
                            + c_int
                        ).ravel().astype(np.int32)
                        if n_dpn > 1
                        else np.empty((0,), dtype=np.int32)
                    )
                else:
                    gdofs_loc = (
                        gnodes_loc[:, None] * stride
                        + np.arange(u_comp, dtype=np.int32)[None, :]
                    ).ravel().astype(np.int32)
                    gvals_loc = vals_loc_np.ravel().astype(np.float64)
                    own_flags = np.repeat(is_owner_mask, u_comp)
                    if n_dpn > 1:
                        slots_e = (
                            np.arange(1, n_dpn, dtype=np.int32)[:, None] * u_comp
                            + np.arange(u_comp, dtype=np.int32)[None, :]
                        ).ravel()
                        genrich_loc = (
                            gnodes_loc[:, None] * stride + slots_e[None, :]
                        ).ravel().astype(np.int32)
                    else:
                        genrich_loc = np.empty((0,), dtype=np.int32)
            else:
                gdofs_loc = np.empty((0,), dtype=np.int32)
                gvals_loc = np.empty((0,), dtype=np.float64)
                own_flags = np.empty((0,), dtype=bool)
                genrich_loc = np.empty((0,), dtype=np.int32)

            packets_k = _allgather_pyobj(
                comm, (gdofs_loc, gvals_loc, own_flags, genrich_loc, has_k)
            )
            # Non-owner assignments first, then owner assignments (so owner wins same-step ties)
            for s_rank, (gd_r, gv_r, of_r, ge_r, _) in enumerate(packets_k):
                if gd_r.size > 0:
                    non_idx = np.flatnonzero(~of_r).astype(np.int32)
                    if non_idx.size > 0:
                        gd_sub = gd_r[non_idx]
                        global_assigned[gd_sub] = True
                        global_val_buf[gd_sub] = gv_r[non_idx]
                        global_winner_rank[gd_sub] = s_rank
                        global_winner_step[gd_sub] = k
                        global_winner_pos[gd_sub] = non_idx
                if ge_r.size > 0:
                    global_assigned[ge_r] = True
                    global_val_buf[ge_r] = 0.0
                    global_winner_rank[ge_r] = s_rank
                    global_winner_step[ge_r] = -2
                    global_winner_pos[ge_r] = -1
            for s_rank, (gd_r, gv_r, of_r, _, _) in enumerate(packets_k):
                if gd_r.size > 0:
                    own_idx = np.flatnonzero(of_r).astype(np.int32)
                    if own_idx.size > 0:
                        gd_sub = gd_r[own_idx]
                        global_assigned[gd_sub] = True
                        global_val_buf[gd_sub] = gv_r[own_idx]
                        global_winner_rank[gd_sub] = s_rank
                        global_winner_step[gd_sub] = k
                        global_winner_pos[gd_sub] = own_idx

            if has_k and bc_k is not None:
                in_owned_sel = np.flatnonzero(bc_k.nodes < n_owned_verts).astype(
                    np.int32
                )
                my_owned_loc_nodes = bc_k.nodes[in_owned_sel].astype(np.int32)
                owned_tdofs_np = ls.dof_index(
                    my_owned_loc_nodes, component=bc_k.component, enrichment=0
                ).astype(np.int32)
                owned_edofs_np = (
                    ls.enrichment_dof_index(
                        my_owned_loc_nodes, component=bc_k.component
                    ).astype(np.int32)
                    if n_dpn > 1 and my_owned_loc_nodes.size > 0
                    else np.empty((0,), dtype=np.int32)
                )
                raw_local_step_data.append(
                    (
                        bc_k,
                        my_owned_loc_nodes,
                        in_owned_sel,
                        int(bc_k.nodes.shape[0]),
                        owned_tdofs_np,
                        owned_edofs_np,
                    )
                )

    g_dof_owner = space.global_dof_owner
    cross_gdofs = np.flatnonzero(
        global_assigned & (global_winner_step >= 0) & (global_winner_rank != g_dof_owner)
    ).astype(np.int32)
    can_eval_local = bool(bcs_are_global or (cross_gdofs.size == 0 and same_bc_count))

    per_step_send_entries: dict[int, list[tuple[int, int]]] = {}
    peer_plan: _DirichletPeerTransferPlan | None = None

    owned_gids = space.dof_partition.owned_global_ids
    g2owned_dof = np.full((space.n_dofs_global,), -1, dtype=np.int32)
    if owned_gids.size > 0:
        g2owned_dof[owned_gids] = np.arange(owned_gids.shape[0], dtype=np.int32)

    if not can_eval_local and size > 1:
        my_send_gd = cross_gdofs[global_winner_rank[cross_gdofs] == rk]
        if my_send_gd.size > 0:
            s_owners = g_dof_owner[my_send_gd]
            ord_s = np.lexsort((my_send_gd, s_owners))
            my_send_gd = my_send_gd[ord_s]
            s_owners = s_owners[ord_s]
            u_sr, u_sc = np.unique(s_owners, return_counts=True)
            s_ranks = tuple(int(r) for r in u_sr)
            s_counts = tuple(int(c) for c in u_sc)
            s_displs = _counts_to_displs(s_counts)
            for slot_s, gd_val in enumerate(my_send_gd.tolist()):
                st_k = int(global_winner_step[gd_val])
                pos_p = int(global_winner_pos[gd_val])
                per_step_send_entries.setdefault(st_k, []).append((pos_p, slot_s))
            n_send = int(my_send_gd.shape[0])
        else:
            s_ranks = ()
            s_counts = ()
            s_displs = ()
            n_send = 0

        my_recv_gd = cross_gdofs[g_dof_owner[cross_gdofs] == rk]
        if my_recv_gd.size > 0:
            r_senders = global_winner_rank[my_recv_gd]
            ord_r = np.lexsort((my_recv_gd, r_senders))
            my_recv_gd = my_recv_gd[ord_r]
            r_senders = r_senders[ord_r]
            u_rr, u_rc = np.unique(r_senders, return_counts=True)
            r_ranks = tuple(int(r) for r in u_rr)
            r_counts = tuple(int(c) for c in u_rc)
            r_displs = _counts_to_displs(r_counts)
            recv_owned_np = g2owned_dof[my_recv_gd].astype(np.int32)
        else:
            r_ranks = ()
            r_counts = ()
            r_displs = ()
            recv_owned_np = np.empty((0,), dtype=np.int32)

        with jax.ensure_compile_time_eval():
            recv_owned_j = jnp.asarray(recv_owned_np, dtype=jnp.int32)
        peer_plan = _DirichletPeerTransferPlan(
            n_send=n_send,
            send_ranks=s_ranks,
            send_counts=s_counts,
            send_displs=s_displs,
            recv_ranks=r_ranks,
            recv_counts=r_counts,
            recv_displs=r_displs,
            recv_owned_dofs=recv_owned_j,
        )

    local_specs_list: list[_DirichletLocalSpec] = []
    for k_loc, (
        bc_k,
        my_owned_loc_nodes,
        sel_np,
        n_src_k,
        owned_tdofs_np,
        owned_edofs_np,
    ) in enumerate(raw_local_step_data):
        s_entries = per_step_send_entries.get(k_loc, [])
        if s_entries:
            if bc_k.component is not None:
                src_node_list = sorted({pos_p for pos_p, _ in s_entries})
                rel_map = {ni: idx_i for idx_i, ni in enumerate(src_node_list)}
                pick_np = np.array(
                    [rel_map[pos_p] for pos_p, _ in s_entries], dtype=np.int32
                )
            else:
                src_node_list = sorted({pos_p // u_comp for pos_p, _ in s_entries})
                rel_map = {ni: idx_i for idx_i, ni in enumerate(src_node_list)}
                pick_np = np.array(
                    [
                        rel_map[pos_p // u_comp] * u_comp + (pos_p % u_comp)
                        for pos_p, _ in s_entries
                    ],
                    dtype=np.int32,
                )
            slots_np = np.array([slot_s for _, slot_s in s_entries], dtype=np.int32)
            sh_src_sel_np = np.asarray(src_node_list, dtype=np.int32)
            sh_loc_nodes_np = bc_k.nodes[sh_src_sel_np].astype(np.int32)
        else:
            sh_src_sel_np = np.empty((0,), dtype=np.int32)
            sh_loc_nodes_np = np.empty((0,), dtype=np.int32)
            slots_np = np.empty((0,), dtype=np.int32)
            pick_np = np.empty((0,), dtype=np.int32)

        with jax.ensure_compile_time_eval():
            sel_j = jnp.asarray(sel_np, dtype=jnp.int32)
            tdofs_j = jnp.asarray(owned_tdofs_np, dtype=jnp.int32)
            edofs_j = jnp.asarray(owned_edofs_np, dtype=jnp.int32)
            sh_sel_j = jnp.asarray(sh_src_sel_np, dtype=jnp.int32)
            sh_slots_j = jnp.asarray(slots_np, dtype=jnp.int32)
            sh_pick_j = jnp.asarray(pick_np, dtype=jnp.int32)
        local_specs_list.append(
            _DirichletLocalSpec(
                bc=bc_k,
                local_owned_nodes=my_owned_loc_nodes,
                global_value_slice_idx=sel_j,
                n_source_nodes=n_src_k,
                owned_target_dofs=tdofs_j,
                owned_enrich_dofs=edofs_j,
                send_halo_local_nodes=sh_loc_nodes_np,
                send_halo_src_sel_jax=sh_sel_j,
                send_buf_slots=sh_slots_j,
                send_val_pick_idx=sh_pick_j,
            )
        )

    global_trace_mpcs: tuple[MultiPointConstraint, ...] = ()
    if (
        space.is_xfem
        and space.n_enr_dofs_global > 0
        and sub.mesh.topological_dim >= 2
        and max_k > 0
    ):
        global_trace_mpcs = _project_distributed_xfem_cut_dirichlet_traces(
            space,
            bcs_tup,
            bcs_are_global=bcs_are_global,
            global_assigned=global_assigned,
            global_val_buf=global_val_buf,
            global_winner_rank=global_winner_rank,
            global_winner_step=global_winner_step,
        )

    global_dep_dofs = np.flatnonzero(global_assigned).astype(np.int32)
    global_dep_vals = global_val_buf[global_dep_dofs]
    has_nonzero_glob = bool(
        global_dep_dofs.size > 0 and np.any(global_dep_vals != 0.0)
    )

    owned_mask_np = global_assigned[owned_gids]
    owned_full_np = global_val_buf[owned_gids]
    owned_dep_np = np.flatnonzero(owned_mask_np).astype(np.int32)
    owned_vals_np = owned_full_np[owned_dep_np]
    owned_all_enrich_np = np.flatnonzero(global_winner_step[owned_gids] == -2).astype(
        np.int32
    )
    owned_xfem_tr_mask_np = global_winner_step[owned_gids] == -3

    has_callable = any(callable(bc.value) for bc in bcs_tup)
    has_callable = any(bool(f) for f in _allgather_pyobj(comm, has_callable))

    with jax.ensure_compile_time_eval():
        owned_dep_j = jnp.asarray(owned_dep_np, dtype=jnp.int32)
        owned_vals_j = jnp.asarray(owned_vals_np, dtype=jnp.float64)
        owned_mask_j = jnp.asarray(owned_mask_np, dtype=jnp.bool_)
        owned_full_j = jnp.asarray(owned_full_np, dtype=jnp.float64)
        owned_all_enrich_j = jnp.asarray(owned_all_enrich_np, dtype=jnp.int32)
        owned_xfem_tr_mask_j = (
            jnp.asarray(owned_xfem_tr_mask_np, dtype=jnp.bool_)
            if np.any(owned_xfem_tr_mask_np)
            else None
        )

    return CompiledDistributedDirichletBC(
        owned_dep_dofs=owned_dep_j,
        owned_values=owned_vals_j,
        owned_constrained_mask=owned_mask_j,
        owned_full_values=owned_full_j,
        owned_all_enrich_dofs=owned_all_enrich_j,
        global_dep_dofs_np=global_dep_dofs,
        global_dep_values_np=global_dep_vals,
        n_global_constrained=int(global_dep_dofs.shape[0]),
        has_nonzero_global=has_nonzero_glob,
        bcs_are_global=bool(bcs_are_global),
        n_input_bcs=n_bcs,
        max_input_bcs=max_k,
        has_callable_bc=has_callable,
        can_eval_purely_local=can_eval_local,
        local_specs=tuple(local_specs_list),
        peer_transfer_plan=peer_plan,
        owned_xfem_trace_mask=owned_xfem_tr_mask_j,
        global_trace_mpcs=global_trace_mpcs,
    )


def _zero_owned_enrichment_dofs_jax(
    compiled: CompiledDistributedDirichletBC,
    owned_vals: jax.Array,
) -> jax.Array:
    if int(compiled.owned_all_enrich_dofs.shape[0]) > 0:
        owned_vals = owned_vals.at[compiled.owned_all_enrich_dofs].set(0.0)
    return owned_vals


def _eval_spec_nodes_jax(
    space: DistributedFunctionSpace,
    bc: DirichletBC,
    ov: Any,
    verts_loc: jax.Array | None,
    verts_eff: jax.Array,
    loc_nodes: np.ndarray,
    slice_idx_jax: jax.Array | None,
    n_source_nodes: int,
    u_comp: int,
) -> jax.Array:
    m_sub = int(loc_nodes.shape[0])
    val_spec = bc.value if ov is None else ov
    if verts_loc is None and ov is None and callable(bc.value):
        with jax.ensure_compile_time_eval():
            coords_host = space.subdomain.mesh.vertices[loc_nodes]
            return _evaluate_bc_values_jax(
                bc.value, coords_host, u_comp, bc.component
            )
    with jax.ensure_compile_time_eval():
        nodes_jax = jnp.asarray(loc_nodes, dtype=jnp.int32)
    coords = verts_eff[nodes_jax]
    if not callable(val_spec):
        arr_v = jnp.asarray(val_spec, dtype=jnp.float64)
        if (
            slice_idx_jax is not None
            and arr_v.ndim >= 1
            and arr_v.shape[0] == n_source_nodes
            and n_source_nodes != m_sub
            and not (bc.component is None and arr_v.shape == (u_comp,))
        ):
            val_spec = arr_v[slice_idx_jax]
    return _evaluate_bc_values_jax(val_spec, coords, u_comp, bc.component)


def compile_distributed_dirichlet_values_jax(
    space: DistributedFunctionSpace,
    compiled: CompiledDistributedDirichletBC,
    overrides: Any = None,
    vertices: jax.Array | None = None,
) -> jax.Array:
    """Evaluate dynamic ``owned_full_values`` ``(space.n_owned,)`` purely in JAX."""
    if overrides is None and vertices is None:
        return compiled.owned_full_values

    verts_loc = resolve_subdomain_vertices(vertices, space)
    if overrides is None and not compiled.has_callable_bc:
        return compiled.owned_full_values

    n_bcs = compiled.n_input_bcs
    max_bcs = compiled.max_input_bcs
    n_owned = space.n_owned
    n_loc_dofs = space.n_local_dofs
    n_glob_dofs = space.n_dofs_global
    u_comp = space.n_components

    def _try_direct_vector_override(arr: jax.Array) -> jax.Array | None:
        if arr.ndim != 1:
            return None
        len_a = int(arr.shape[0])
        if len_a == n_owned and not (n_bcs == 1 and u_comp == n_owned and n_owned <= 6):
            out = jnp.where(compiled.owned_constrained_mask, arr, 0.0)
            return _zero_owned_enrichment_dofs_jax(compiled, out)
        if len_a == n_glob_dofs and n_glob_dofs != n_owned:
            owned_slice = space.scatter_from_global(arr)
            out = jnp.where(compiled.owned_constrained_mask, owned_slice, 0.0)
            return _zero_owned_enrichment_dofs_jax(compiled, out)
        if len_a == n_loc_dofs and n_loc_dofs != n_owned:
            part_v = space.space_to_part_local_dofs(arr)[:n_owned]
            out = jnp.where(compiled.owned_constrained_mask, part_v, 0.0)
            return _zero_owned_enrichment_dofs_jax(compiled, out)
        if (
            compiled.peer_transfer_plan is None
            and len_a == compiled.n_owned_constrained
            and not (n_bcs == 1 and len_a == u_comp)
        ):
            out = jnp.zeros((n_owned,), dtype=jnp.float64).at[
                compiled.owned_dep_dofs
            ].set(arr)
            return _zero_owned_enrichment_dofs_jax(compiled, out)
        return None

    if overrides is None:
        per_bc_overrides: list[Any] = [None] * n_bcs
    elif isinstance(overrides, Mapping):
        per_bc_overrides = [None] * n_bcs
        for raw_k, v in overrides.items():
            idx = int(raw_k)
            if idx < 0 or idx >= max(n_bcs, max_bcs):
                raise IndexError(
                    f"dirichlet_values key {idx} out of range for {max(n_bcs, max_bcs)} Dirichlet BCs."
                )
            if idx < n_bcs:
                per_bc_overrides[idx] = v
    elif isinstance(overrides, (tuple, list)):
        if len(overrides) == n_bcs:
            per_bc_overrides = list(overrides)
        elif max_bcs > n_bcs and len(overrides) == max_bcs:
            per_bc_overrides = list(overrides[:n_bcs])
        elif n_bcs == 1:
            per_bc_overrides = [overrides]
        elif n_bcs == 0 and compiled.peer_transfer_plan is not None:
            per_bc_overrides = []
        else:
            arr_cand = jnp.asarray(overrides, dtype=jnp.float64)
            direct = _try_direct_vector_override(arr_cand)
            if direct is not None:
                return direct
            raise ValueError(
                f"dirichlet_values sequence length {len(overrides)} incompatible with "
                f"len(dirichlet_bcs)={n_bcs} and n_owned={n_owned}."
            )
    elif callable(overrides):
        if max_bcs != 1 and n_bcs != 1:
            raise ValueError(
                f"Single callable dirichlet_values requires len(dirichlet_bcs) == 1 (got {n_bcs})."
            )
        per_bc_overrides = [overrides] if n_bcs == 1 else []
    else:
        arr_cand = jnp.asarray(overrides, dtype=jnp.float64)
        direct = (
            None
            if max(n_bcs, max_bcs) == 1 and arr_cand.shape in ((), (u_comp,))
            else _try_direct_vector_override(arr_cand)
        )
        if direct is not None:
            return direct
        if n_bcs == 1:
            per_bc_overrides = [arr_cand]
        elif n_bcs == 0 and max_bcs == 1 and compiled.peer_transfer_plan is not None:
            per_bc_overrides = []
        else:
            direct2 = _try_direct_vector_override(arr_cand)
            if direct2 is not None:
                return direct2
            raise ValueError(
                f"Single-array dirichlet_values of shape {arr_cand.shape} incompatible with "
                f"n_owned={n_owned} and len(dirichlet_bcs)={n_bcs}."
            )

    verts_eff = space.local_space.vertices if verts_loc is None else verts_loc
    val_buf = (
        jnp.where(compiled.owned_xfem_trace_mask, compiled.owned_full_values, 0.0)
        if compiled.owned_xfem_trace_mask is not None
        else jnp.zeros((n_owned,), dtype=jnp.float64)
    )
    p_plan = compiled.peer_transfer_plan
    send_buf = (
        jnp.zeros((p_plan.n_send,), dtype=jnp.float64)
        if p_plan is not None
        else None
    )

    for spec, ov in zip(compiled.local_specs, per_bc_overrides):
        bc = spec.bc
        m_loc = int(spec.local_owned_nodes.shape[0])
        if m_loc > 0:
            vals = _eval_spec_nodes_jax(
                space,
                bc,
                ov,
                verts_loc,
                verts_eff,
                spec.local_owned_nodes,
                spec.global_value_slice_idx,
                spec.n_source_nodes,
                u_comp,
            )
            val_buf = val_buf.at[spec.owned_target_dofs].set(vals.ravel())
            if int(spec.owned_enrich_dofs.shape[0]) > 0:
                val_buf = val_buf.at[spec.owned_enrich_dofs].set(0.0)

        if send_buf is not None and int(spec.send_halo_local_nodes.shape[0]) > 0:
            vals_h = _eval_spec_nodes_jax(
                space,
                bc,
                ov,
                verts_loc,
                verts_eff,
                spec.send_halo_local_nodes,
                spec.send_halo_src_sel_jax,
                spec.n_source_nodes,
                u_comp,
            ).ravel()
            send_buf = send_buf.at[spec.send_buf_slots].set(
                vals_h[spec.send_val_pick_idx]
            )

    if p_plan is not None and send_buf is not None:
        z_touch = _zero_inexact_touch((overrides, verts_loc))
        s_in = send_buf + z_touch
        anc_in = jnp.sum(s_in) + z_touch
        recv_buf, out_anc = _raw_halo_exchange_with_anchor(
            s_in,
            anc_in,
            send_ranks=p_plan.send_ranks,
            send_counts=p_plan.send_counts,
            send_displs=p_plan.send_displs,
            recv_ranks=p_plan.recv_ranks,
            recv_counts=p_plan.recv_counts,
            recv_displs=p_plan.recv_displs,
            comm=space.comm,
        )
        val_buf = (
            val_buf
            + out_anc.astype(jnp.float64)
            + jnp.asarray(0.0, dtype=jnp.float64)
            * (jnp.sum(s_in) + jnp.sum(recv_buf))
            + z_touch
        )
        if int(p_plan.recv_owned_dofs.shape[0]) > 0:
            val_buf = val_buf.at[p_plan.recv_owned_dofs].set(recv_buf)

    return _zero_owned_enrichment_dofs_jax(compiled, val_buf)


@dataclass(frozen=True)
class CompiledDistributedNeumannBC:
    """Rank-partitioned :class:`NeumannBC` with parent-cell facet ownership and slice maps."""

    local_bc: NeumannBC
    kind: str
    component: int | None
    n_source_nodes: int = 0
    node_slice_idx: jax.Array | None = None
    source_block_facet_counts: tuple[int, ...] = ()
    block_slice_indices: tuple[jax.Array, ...] = ()


def _extract_raw_neumann_fblocks(
    bc: NeumannBC,
    topological_dim: int,
    default_degree: int,
) -> tuple[FacetBlock, ...]:
    if bc.facet_blocks is not None:
        return bc.facet_blocks
    assert bc._facets is not None
    facets = bc._facets
    if facets.ndim == 1:
        facets = facets[:, None]
    if facets.shape[0] == 0:
        return ()
    fct, fdeg = _infer_facet_type_and_degree(
        topological_dim, int(facets.shape[1]), default_degree=default_degree
    )
    return (FacetBlock(cell_type=fct, degree=fdeg, facets=facets),)


def compile_distributed_neumann_bcs(
    space: DistributedFunctionSpace,
    neumann_bcs: Sequence[NeumannBC],
    *,
    bcs_are_global: bool = False,
) -> tuple[CompiledDistributedNeumannBC, ...]:
    """Partition :class:`NeumannBC`s uniquely across ``space.comm`` using parent-cell facet ownership."""
    comm = space.comm
    bcs_tup = tuple(neumann_bcs)
    all_bc_counts = _allgather_pyobj(comm, len(bcs_tup))
    max_bcs = max(all_bc_counts) if all_bc_counts else 0
    if max_bcs == 0:
        return ()

    rk = int(comm.rank)
    sub = space.subdomain
    ls = space.local_space
    g_verts = sub.global_vertex_ids
    v_owner = sub.vertex_owner
    td = sub.mesh.topological_dim
    def_deg = sub.mesh.cell_blocks[0].degree if sub.mesh.cell_blocks else 1

    g2l = np.full((sub.n_global_vertices,), -1, dtype=np.int32)
    if g_verts.size > 0:
        g2l[g_verts] = np.arange(g_verts.shape[0], dtype=np.int32)

    # Build local parent-cell facet corner set on this rank (global sorted corner-vertex tuples)
    my_parent_facet_keys: set[tuple[int, ...]] = set()
    for batch in ls.batches:
        if batch.n_elements == 0:
            continue
        floc = batch.element.facet_local_nodes
        fct_b = batch.cell_type.facet_cell_type
        n_fc_b = 1 if fct_b is None else fct_b.n_vertices
        g_cells_b = g_verts[batch.cells_np]
        for e in range(batch.n_elements):
            row_e = g_cells_b[e]
            for lnodes in floc:
                key = tuple(sorted(int(row_e[lnodes[i]]) for i in range(n_fc_b)))
                my_parent_facet_keys.add(key)

    compiled_list: list[CompiledDistributedNeumannBC] = []

    for k_bc in range(max_bcs):
        bc = bcs_tup[k_bc] if k_bc < len(bcs_tup) else None
        if bc is not None and bc.kind not in ("nodal", "boundary"):
            raise ValueError(f"Unknown NeumannBC kind: {bc.kind!r}")

        if bcs_are_global:
            assert bc is not None
            if bc.kind == "nodal":
                assert bc.nodes is not None
                raw_nodes = bc.nodes
                n_src = int(raw_nodes.shape[0])
                keep_idx = np.flatnonzero(v_owner[raw_nodes] == rk).astype(np.int32)
                loc_nodes = g2l[raw_nodes[keep_idx]].astype(np.int32)
                with jax.ensure_compile_time_eval():
                    keep_j = jnp.asarray(keep_idx, dtype=jnp.int32)
                val_loc = bc.value
                if not callable(val_loc) and n_src != int(keep_idx.shape[0]):
                    arr_v = np.asarray(val_loc, dtype=np.float64)
                    if (
                        arr_v.ndim >= 1
                        and arr_v.shape[0] == n_src
                        and not (bc.component is None and arr_v.shape == (space.n_components,))
                    ):
                        val_loc = arr_v[keep_idx]
                compiled_list.append(
                    CompiledDistributedNeumannBC(
                        local_bc=NeumannBC(
                            kind="nodal",
                            value=val_loc,
                            component=bc.component,
                            nodes=loc_nodes,
                        ),
                        kind="nodal",
                        component=bc.component,
                        n_source_nodes=n_src,
                        node_slice_idx=keep_j,
                    )
                )
                continue

            # Global boundary NeumannBC: single unconditional _allgather_pyobj across all FacetBlocks
            raw_fblocks = _extract_raw_neumann_fblocks(bc, td, def_deg)
            src_counts = tuple(int(fb.n_facets) for fb in raw_fblocks)
            per_src_vals = _split_multi_block_neumann_value(
                bc.value, len(raw_fblocks), space.n_components, bc.component
            )
            my_has_blocks: list[np.ndarray] = []
            for fb in raw_fblocks:
                n_f = int(fb.n_facets)
                n_fc = 1 if fb.cell_type is None else fb.cell_type.n_vertices
                f_keys = [
                    tuple(sorted(int(v) for v in fb.facets[i, :n_fc]))
                    for i in range(n_f)
                ]
                my_has_blocks.append(
                    np.array([k_tup in my_parent_facet_keys for k_tup in f_keys], dtype=bool)
                )
            all_has_blocks = _allgather_pyobj(comm, my_has_blocks)

            loc_fblocks: list[FacetBlock] = []
            loc_bvals: list[Any] = []
            slice_j_list: list[jax.Array] = []
            for b_i, (fb, val_b) in enumerate(zip(raw_fblocks, per_src_vals)):
                n_f = int(fb.n_facets)
                owners_f = np.full((n_f,), -1, dtype=np.int32)
                for r_i in range(int(comm.size)):
                    has_r = all_has_blocks[r_i][b_i]
                    unclaimed = (owners_f < 0) & has_r
                    owners_f[unclaimed] = r_i
                if np.any(owners_f < 0):
                    bad_i = int(np.flatnonzero(owners_f < 0)[0])
                    raise ValueError(
                        f"Global NeumannBC facet {fb.facets[bad_i].tolist()} not found "
                        f"in any subdomain's bulk cells."
                    )
                sel_idx = np.flatnonzero(owners_f == rk).astype(np.int32)
                loc_facets = (
                    g2l[fb.facets[sel_idx]].astype(np.int32)
                    if sel_idx.size > 0
                    else np.empty((0, fb.facets.shape[1]), dtype=np.int32)
                )
                with jax.ensure_compile_time_eval():
                    sel_j = jnp.asarray(sel_idx, dtype=jnp.int32)
                slice_j_list.append(sel_j)

                val_b_loc = val_b
                if not callable(val_b_loc) and n_f != int(sel_idx.shape[0]):
                    arr_vb = np.asarray(val_b_loc, dtype=np.float64)
                    if (
                        arr_vb.ndim >= 1
                        and arr_vb.shape[0] == n_f
                        and not (bc.component is None and arr_vb.shape == (space.n_components,))
                    ):
                        val_b_loc = arr_vb[sel_idx]

                loc_fblocks.append(
                    FacetBlock(
                        cell_type=fb.cell_type,
                        degree=fb.degree,
                        facets=loc_facets,
                        tags=None if fb.tags is None else fb.tags[sel_idx].copy(),
                    )
                )
                loc_bvals.append(val_b_loc)

            val_combined: Any
            if len(loc_bvals) == 0:
                val_combined = bc.value
            elif len(loc_bvals) == 1:
                val_combined = loc_bvals[0]
            else:
                val_combined = tuple(loc_bvals)

            compiled_list.append(
                CompiledDistributedNeumannBC(
                    local_bc=NeumannBC(
                        kind="boundary",
                        value=val_combined,
                        component=bc.component,
                        facet_blocks=tuple(loc_fblocks),
                    ),
                    kind="boundary",
                    component=bc.component,
                    source_block_facet_counts=src_counts,
                    block_slice_indices=tuple(slice_j_list),
                )
            )
            continue

        # Rank-local NeumannBCs (bcs_are_global=False): strictly ONE _allgather_pyobj per k_bc!
        raw_fblocks_loc: tuple[FacetBlock, ...] = ()
        my_block_keys_loc: list[list[tuple[int, ...]]] = []
        if bc is None:
            my_packet: tuple[str, Any] = ("none", None)
        elif bc.kind == "nodal":
            assert bc.nodes is not None
            my_packet = ("nodal", g_verts[bc.nodes])
        else:
            raw_fblocks_loc = _extract_raw_neumann_fblocks(bc, td, def_deg)
            for fb in raw_fblocks_loc:
                n_f = int(fb.n_facets)
                n_fc = 1 if fb.cell_type is None else fb.cell_type.n_vertices
                my_block_keys_loc.append(
                    [
                        tuple(sorted(int(g_verts[v]) for v in fb.facets[i, :n_fc]))
                        for i in range(n_f)
                    ]
                )
            my_packet = ("boundary", my_block_keys_loc)

        all_packets = _allgather_pyobj(comm, my_packet)

        if bc is None:
            continue

        if bc.kind == "nodal":
            assert bc.nodes is not None
            raw_nodes = bc.nodes
            n_src = int(raw_nodes.shape[0])
            gnodes_my = my_packet[1]
            owner_has: set[int] = set()
            first_rank_for_gv: dict[int, int] = {}
            for r_i, (p_kind, p_data) in enumerate(all_packets):
                if p_kind != "nodal" or p_data is None:
                    continue
                for gv in p_data:
                    gv_int = int(gv)
                    if gv_int not in first_rank_for_gv:
                        first_rank_for_gv[gv_int] = r_i
                    if int(v_owner[gv_int]) == r_i:
                        owner_has.add(gv_int)
            keep_list = [
                idx_i
                for idx_i, gv in enumerate(gnodes_my)
                if (int(gv) in owner_has and int(v_owner[int(gv)]) == rk)
                or (int(gv) not in owner_has and first_rank_for_gv.get(int(gv)) == rk)
            ]
            keep_idx = np.asarray(keep_list, dtype=np.int32)
            loc_nodes = raw_nodes[keep_idx].astype(np.int32)
            with jax.ensure_compile_time_eval():
                keep_j = jnp.asarray(keep_idx, dtype=jnp.int32)
            val_loc = bc.value
            if not callable(val_loc) and n_src != int(keep_idx.shape[0]):
                arr_v = np.asarray(val_loc, dtype=np.float64)
                if (
                    arr_v.ndim >= 1
                    and arr_v.shape[0] == n_src
                    and not (bc.component is None and arr_v.shape == (space.n_components,))
                ):
                    val_loc = arr_v[keep_idx]
            compiled_list.append(
                CompiledDistributedNeumannBC(
                    local_bc=NeumannBC(
                        kind="nodal",
                        value=val_loc,
                        component=bc.component,
                        nodes=loc_nodes,
                    ),
                    kind="nodal",
                    component=bc.component,
                    n_source_nodes=n_src,
                    node_slice_idx=keep_j,
                )
            )
            continue

        # Rank-local boundary NeumannBC: deduplicate shared cut facets across all blocks of prev_r < rk
        seen_prev: set[tuple[int, ...]] = set()
        for prev_r in range(rk):
            p_kind, p_blocks = all_packets[prev_r]
            if p_kind == "boundary" and p_blocks is not None:
                for blk_keys in p_blocks:
                    seen_prev.update(blk_keys)

        src_counts = tuple(int(fb.n_facets) for fb in raw_fblocks_loc)
        per_src_vals = _split_multi_block_neumann_value(
            bc.value, len(raw_fblocks_loc), space.n_components, bc.component
        )
        loc_fblocks = []
        loc_bvals = []
        slice_j_list = []

        for fb, val_b, my_keys in zip(raw_fblocks_loc, per_src_vals, my_block_keys_loc):
            n_f = int(fb.n_facets)
            sel_idx = np.array(
                [i for i, k_tup in enumerate(my_keys) if k_tup not in seen_prev],
                dtype=np.int32,
            )
            loc_facets = (
                fb.facets[sel_idx].astype(np.int32)
                if sel_idx.size > 0
                else np.empty((0, fb.facets.shape[1]), dtype=np.int32)
            )
            with jax.ensure_compile_time_eval():
                sel_j = jnp.asarray(sel_idx, dtype=jnp.int32)
            slice_j_list.append(sel_j)

            val_b_loc = val_b
            if not callable(val_b_loc) and n_f != int(sel_idx.shape[0]):
                arr_vb = np.asarray(val_b_loc, dtype=np.float64)
                if (
                    arr_vb.ndim >= 1
                    and arr_vb.shape[0] == n_f
                    and not (bc.component is None and arr_vb.shape == (space.n_components,))
                ):
                    val_b_loc = arr_vb[sel_idx]

            loc_fblocks.append(
                FacetBlock(
                    cell_type=fb.cell_type,
                    degree=fb.degree,
                    facets=loc_facets,
                    tags=None if fb.tags is None else fb.tags[sel_idx].copy(),
                )
            )
            loc_bvals.append(val_b_loc)

        if len(loc_bvals) == 0:
            val_combined = bc.value
        elif len(loc_bvals) == 1:
            val_combined = loc_bvals[0]
        else:
            val_combined = tuple(loc_bvals)

        compiled_list.append(
            CompiledDistributedNeumannBC(
                local_bc=NeumannBC(
                    kind="boundary",
                    value=val_combined,
                    component=bc.component,
                    facet_blocks=tuple(loc_fblocks),
                ),
                kind="boundary",
                component=bc.component,
                source_block_facet_counts=src_counts,
                block_slice_indices=tuple(slice_j_list),
            )
        )

    return tuple(compiled_list)



# ---------------------------------------------------------------------------
# 5. DistributedConstraintPlan (PeriodicBC & MultiPointConstraint Reduction)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _DistributedCSRReductionPlan:
    """Static GPU scatter + MPI exchange plan for ``K_red = T^T @ K_full @ T``."""

    include_overlap: bool
    diag_layout: _StaticCSRLayout
    offd_layout: _StaticCSRLayout
    # Local owned reduced row terms
    loc_diag_src_pos: jax.Array
    loc_diag_dst_idx: jax.Array
    loc_diag_weight: jax.Array
    loc_offd_src_pos: jax.Array
    loc_offd_dst_idx: jax.Array
    loc_offd_weight: jax.Array
    # Cross-rank reduced row exchange (slave rows on rank r -> master owner q)
    send_src_pos: jax.Array
    send_slot: jax.Array
    send_weight: jax.Array
    n_send: int
    send_ranks: tuple[int, ...]
    send_counts: tuple[int, ...]
    send_displs: tuple[int, ...]
    recv_ranks: tuple[int, ...]
    recv_counts: tuple[int, ...]
    recv_displs: tuple[int, ...]
    recv_diag_pos: jax.Array
    recv_diag_dst_idx: jax.Array
    recv_offd_pos: jax.Array
    recv_offd_dst_idx: jax.Array
    # Optional overlap R_r K_red R_r^T exchange
    overlap_layout: _StaticCSRLayout | None = None
    ov_diag_to_ov_idx: jax.Array | None = None
    ov_offd_to_ov_idx: jax.Array | None = None
    ov_send_from_offd: jax.Array | None = None
    ov_send_src_idx: jax.Array | None = None
    ov_send_ranks: tuple[int, ...] = ()
    ov_send_counts: tuple[int, ...] = ()
    ov_send_displs: tuple[int, ...] = ()
    ov_recv_ranks: tuple[int, ...] = ()
    ov_recv_counts: tuple[int, ...] = ()
    ov_recv_displs: tuple[int, ...] = ()
    ov_recv_to_ov_idx: jax.Array | None = None


def _expand_periodic_bc_to_global_mpcs(
    pbc: PeriodicBC,
    space: DistributedFunctionSpace,
    *,
    is_global_vertices: bool,
) -> list[MultiPointConstraint]:
    sub = space.subdomain
    u_comp = space.n_components
    n_dpn = space.n_dofs_per_node
    stride = n_dpn * u_comp

    s_gverts = (
        pbc.slave_nodes
        if is_global_vertices
        else sub.global_vertex_ids[pbc.slave_nodes]
    )
    m_gverts = (
        pbc.master_nodes
        if is_global_vertices
        else sub.global_vertex_ids[pbc.master_nodes]
    )
    comps = tuple(range(u_comp)) if pbc.components is None else pbc.components
    off_arr = np.asarray(pbc.offset, dtype=np.float64)

    mpcs: list[MultiPointConstraint] = []
    for idx, (s_gv, m_gv) in enumerate(zip(s_gverts, m_gverts)):
        if int(s_gv) == int(m_gv):
            continue
        for c_pos, comp in enumerate(comps):
            if off_arr.ndim == 0:
                off_val = float(off_arr)
            elif off_arr.ndim == 1 and off_arr.shape[0] == len(comps):
                off_val = float(off_arr[c_pos])
            elif off_arr.ndim == 1 and off_arr.shape[0] == u_comp:
                off_val = float(off_arr[int(comp)])
            elif off_arr.ndim == 2:
                off_val = float(off_arr[idx, c_pos])
            else:
                raise ValueError(f"Unsupported PeriodicBC offset shape {off_arr.shape}.")
            for slot in range(n_dpn):
                s_dof = int(int(s_gv) * stride + slot * u_comp + int(comp))
                m_dof = int(int(m_gv) * stride + slot * u_comp + int(comp))
                mpcs.append(
                    MultiPointConstraint(
                        dependent_dof=s_dof,
                        independent_dofs=(m_dof,),
                        weights=(1.0,),
                        offset=off_val if slot == 0 else 0.0,
                    )
                )
    return mpcs


class DistributedConstraintPlan:
    """Distributed linear constraint elimination ``u = T @ u_red + g`` across ``comm``.

    Compiles :class:`PeriodicBC` and :class:`MultiPointConstraint` (in either rank-local
    or canonical global indexing) alongside :class:`CompiledDistributedDirichletBC` into
    a reduced :class:`~jetsci.distributed.DistributedPartition` over independent DOFs,
    with 100% JIT- and AD-compatible prolongation, residual restriction, matrix-free
    reduced operators, and sparse ``T^T K T`` :class:`DistributedCSRMatrix` reduction.
    """

    def __init__(
        self,
        space: DistributedFunctionSpace,
        compiled_dirichlet: CompiledDistributedDirichletBC,
        constraints: Sequence[MultiPointConstraint | PeriodicBC],
        *,
        hanging_constraints: Sequence[MultiPointConstraint] = (),
        constraints_are_global: bool | None = None,
        extra_part_dof_blocks: Sequence[np.ndarray] = (),
    ) -> None:
        self._space = space
        self._comm = space.comm
        self._compiled_dirichlet = compiled_dirichlet
        rk = int(self._comm.rank)
        size = int(self._comm.size)
        sub = space.subdomain
        n_full = int(space.n_dofs_global)

        # 1. Convert local/global PeriodicBC & MultiPointConstraint items to global MPCs
        #    using a single unconditional collective (safe even if len(constraints) varies by rank).
        hang_tup = tuple(hanging_constraints)
        for hm in hang_tup:
            if not isinstance(hm, MultiPointConstraint):
                raise TypeError(
                    f"Expected MultiPointConstraint in hanging_constraints, got {type(hm).__name__}."
                )
        constraints_tup = tuple(constraints)
        for item in constraints_tup:
            if not isinstance(item, (PeriodicBC, MultiPointConstraint)):
                raise TypeError(
                    f"Expected MultiPointConstraint or PeriodicBC, got {type(item).__name__}."
                )

        if constraints_are_global is not None:
            default_is_global = bool(constraints_are_global)
        else:
            loc_needs_global = size == 1
            for item in constraints_tup:
                if isinstance(item, PeriodicBC) and not getattr(
                    item, "_is_global_vertices", False
                ):
                    if item.slave_nodes.size > 0 and (
                        int(item.slave_nodes.max()) >= sub.mesh.n_vertices
                        or int(item.master_nodes.max()) >= sub.mesh.n_vertices
                    ):
                        loc_needs_global = True
                elif isinstance(item, MultiPointConstraint):
                    all_d = (item.dependent_dof, *item.independent_dofs)
                    if any(int(d) >= space.n_local_dofs for d in all_d):
                        loc_needs_global = True
            default_is_global = any(
                bool(f) for f in _allgather_pyobj(self._comm, loc_needs_global)
            )

        local_mpcs: list[MultiPointConstraint] = []
        ls_gids = space.local_space_global_dof_ids
        for item in constraints_tup:
            if isinstance(item, PeriodicBC):
                is_gv = bool(getattr(item, "_is_global_vertices", False)) or default_is_global
                local_mpcs.extend(
                    _expand_periodic_bc_to_global_mpcs(
                        item, space, is_global_vertices=is_gv
                    )
                )
            elif isinstance(item, MultiPointConstraint):
                if default_is_global:
                    local_mpcs.append(item)
                else:
                    local_mpcs.append(
                        MultiPointConstraint(
                            dependent_dof=int(ls_gids[item.dependent_dof]),
                            independent_dofs=tuple(
                                int(ls_gids[i]) for i in item.independent_dofs
                            ),
                            weights=item.weights,
                            offset=item.offset,
                        )
                    )

        # Gather & deduplicate global hanging + user MPCs across all ranks in canonical order
        all_rank_packets = _allgather_pyobj(self._comm, (hang_tup, local_mpcs))
        seen_hang_keys: set[tuple[int, tuple[int, ...], tuple[float, ...], float]] = set()
        global_hang_mpcs: list[MultiPointConstraint] = []
        for r_hang, _ in all_rank_packets:
            for hm in r_hang:
                h_key = (hm.dependent_dof, hm.independent_dofs, hm.weights, hm.offset)
                if h_key not in seen_hang_keys:
                    seen_hang_keys.add(h_key)
                    global_hang_mpcs.append(hm)

        seen_mpc_keys: set[tuple[int, tuple[int, ...], tuple[float, ...], float]] = set(
            seen_hang_keys
        )
        global_mpcs: list[MultiPointConstraint] = []
        for tm in compiled_dirichlet.global_trace_mpcs:
            t_key = (tm.dependent_dof, tm.independent_dofs, tm.weights, tm.offset)
            if t_key not in seen_mpc_keys:
                seen_mpc_keys.add(t_key)
                global_mpcs.append(tm)
        for _, r_list in all_rank_packets:
            for mpc in r_list:
                m_key = (mpc.dependent_dof, mpc.independent_dofs, mpc.weights, mpc.offset)
                if m_key not in seen_mpc_keys:
                    seen_mpc_keys.add(m_key)
                    global_mpcs.append(mpc)

        # 2. Exact Gaussian-substitution constraint elimination (matching ConstraintSystem.from_bcs)
        dir_full_np = np.zeros((n_full,), dtype=np.float64)
        if compiled_dirichlet.global_dep_dofs_np.size > 0:
            dir_full_np[compiled_dirichlet.global_dep_dofs_np] = (
                compiled_dirichlet.global_dep_values_np
            )

        rules: dict[int, tuple[dict[int, float], float, dict[int, float]]] = {}

        def _expand(
            expr: dict[int, float],
            mpc_off: float,
            dir_terms: dict[int, float],
        ) -> tuple[dict[int, float], float, dict[int, float]]:
            cur = dict(expr)
            cur_mpc = float(mpc_off)
            cur_dir = dict(dir_terms)
            for _ in range(len(rules) + 4):
                dep_in_cur = [d for d in cur if d in rules]
                if not dep_in_cur:
                    break
                for d in dep_in_cur:
                    w = cur.pop(d)
                    if abs(w) <= 1e-15:
                        continue
                    r_terms, r_mpc, r_dir = rules[d]
                    cur_mpc += w * r_mpc
                    for dd, dc in r_dir.items():
                        nv_d = cur_dir.get(dd, 0.0) + w * dc
                        if abs(nv_d) <= 1e-15:
                            cur_dir.pop(dd, None)
                        else:
                            cur_dir[dd] = nv_d
                    for k, rk_w in r_terms.items():
                        nv_k = cur.get(k, 0.0) + w * rk_w
                        if abs(nv_k) <= 1e-15:
                            cur.pop(k, None)
                        else:
                            cur[k] = nv_k
            else:
                raise ValueError("Cyclic dependency detected in distributed linear constraints.")
            return cur, cur_mpc, cur_dir

        def _add_equation(
            dep_dof: int,
            rhs_map: dict[int, float],
            offset_val: float,
        ) -> None:
            eq: dict[int, float] = {dep_dof: 1.0}
            for k, w in rhs_map.items():
                eq[k] = eq.get(k, 0.0) - float(w)
            eq, mpc_sub, dir_sub = _expand(eq, -float(offset_val), {})
            rhs_mpc = -mpc_sub
            rhs_dir = {dd: -dc for dd, dc in dir_sub.items() if abs(dc) > 1e-15}
            rhs_val = rhs_mpc + sum(dc * float(dir_full_np[dd]) for dd, dc in rhs_dir.items())
            eq = {k: v for k, v in eq.items() if abs(v) > 1e-13}
            if not eq:
                if abs(rhs_val) > 1e-10:
                    raise ValueError(
                        f"Inconsistent distributed linear constraints (residual={rhs_val:.3e})."
                    )
                return
            if dep_dof in eq and abs(eq[dep_dof]) > 1e-13:
                pivot = dep_dof
            else:
                pivot = max(eq.keys(), key=lambda k: (abs(eq[k]) > 1e-8, k))
            piv_val = eq.pop(pivot)
            new_terms = {k: -v / piv_val for k, v in eq.items()}
            new_mpc = rhs_mpc / piv_val
            new_dir = {dd: dc / piv_val for dd, dc in rhs_dir.items()}
            rules[pivot] = (new_terms, new_mpc, new_dir)

            for dep in list(rules.keys()):
                if dep == pivot:
                    continue
                t_map, t_mpc, t_dir = rules[dep]
                if pivot in t_map:
                    w = t_map.pop(pivot)
                    t_mpc += w * new_mpc
                    for dd, dc in new_dir.items():
                        nv_d = t_dir.get(dd, 0.0) + w * dc
                        if abs(nv_d) <= 1e-15:
                            t_dir.pop(dd, None)
                        else:
                            t_dir[dd] = nv_d
                    for k, rk_w in new_terms.items():
                        nv_k = t_map.get(k, 0.0) + w * rk_w
                        if abs(nv_k) <= 1e-15:
                            t_map.pop(k, None)
                        else:
                            t_map[k] = nv_k
                    rules[dep] = (t_map, t_mpc, t_dir)

        # 2a. Eliminate hanging_constraints first so hanging-dependent DOFs take priority
        # over redundant boundary Dirichlet clamping (matching ConstraintSystem.from_bcs).
        for hm in global_hang_mpcs:
            rhs_h: dict[int, float] = {}
            for ind_dof, w in zip(hm.independent_dofs, hm.weights):
                rhs_h[ind_dof] = rhs_h.get(ind_dof, 0.0) + w
            _add_equation(hm.dependent_dof, rhs_h, hm.offset)

        hang_reduced_deps = tuple(rules.keys())
        hang_reduced_set = set(hang_reduced_deps)

        # 2b. Insert Dirichlet BCs on non-hanging-dependent DOFs and back-substitute into hanging rules.
        for dof in compiled_dirichlet.global_dep_dofs_np:
            d_int = int(dof)
            if d_int in hang_reduced_set:
                continue
            rules[d_int] = ({}, 0.0, {d_int: 1.0})
            for dep in hang_reduced_deps:
                t_map, t_mpc, t_dir = rules[dep]
                if d_int in t_map:
                    w = t_map.pop(d_int)
                    nv_d = t_dir.get(d_int, 0.0) + w
                    if abs(nv_d) <= 1e-15:
                        t_dir.pop(d_int, None)
                    else:
                        t_dir[d_int] = nv_d
                    rules[dep] = (t_map, t_mpc, t_dir)

        # 2c. Eliminate user PeriodicBC and MultiPointConstraint items.
        for mpc in global_mpcs:
            rhs_u: dict[int, float] = {}
            for ind_dof, w in zip(mpc.independent_dofs, mpc.weights):
                rhs_u[ind_dof] = rhs_u.get(ind_dof, 0.0) + w
            _add_equation(mpc.dependent_dof, rhs_u, mpc.offset)

        is_dep = np.zeros(n_full, dtype=bool)
        if rules:
            is_dep[list(rules.keys())] = True
        indep_dofs = np.flatnonzero(~is_dep).astype(np.int32)
        n_red = int(indep_dofs.shape[0])
        dof_to_red = np.full(n_full, -1, dtype=np.int32)
        dof_to_red[indep_dofs] = np.arange(n_red, dtype=np.int32)

        rows_t: list[int] = indep_dofs.tolist()
        cols_t: list[int] = list(range(n_red))
        vals_t: list[float] = [1.0] * n_red
        g_mpc_glob = np.zeros(n_full, dtype=np.float64)
        mdir_r: list[int] = []
        mdir_c: list[int] = []
        mdir_v: list[float] = []

        for dep, (terms, mpc_off, dir_terms) in rules.items():
            g_mpc_glob[dep] = mpc_off
            for k, w in terms.items():
                rows_t.append(dep)
                cols_t.append(int(dof_to_red[k]))
                vals_t.append(w)
            for dd, dc in dir_terms.items():
                if abs(dc) > 1e-15:
                    mdir_r.append(dep)
                    mdir_c.append(dd)
                    mdir_v.append(dc)

        T_scipy = sp.coo_matrix(
            (
                np.asarray(vals_t, dtype=np.float64),
                (np.asarray(rows_t, dtype=np.int32), np.asarray(cols_t, dtype=np.int32)),
            ),
            shape=(n_full, n_red),
            dtype=np.float64,
        ).tocsr()
        T_scipy.sum_duplicates()
        T_scipy.eliminate_zeros()
        T_scipy.sort_indices()

        M_dir_scipy = sp.coo_matrix(
            (
                np.asarray(mdir_v, dtype=np.float64),
                (np.asarray(mdir_r, dtype=np.int32), np.asarray(mdir_c, dtype=np.int32)),
            ),
            shape=(n_full, n_full),
            dtype=np.float64,
        ).tocsr()
        M_dir_scipy.sum_duplicates()
        M_dir_scipy.eliminate_zeros()
        M_dir_scipy.sort_indices()

        g_glob = (M_dir_scipy @ dir_full_np) + g_mpc_glob

        # Ensure full_partition halo covers any off-rank Dirichlet DOFs referenced by M_dir[owned_full, :]
        mdir_owned_rows = M_dir_scipy[space.dof_partition.owned_global_ids, :]
        mdir_needed_gids = np.unique(mdir_owned_rows.indices).astype(np.int32)
        full_part = space.ensure_coupled_global_dof_blocks(
            (), extra_needed_halo_gids=mdir_needed_gids
        )
        self._full_partition = full_part
        self._T_scipy = T_scipy
        self._M_dir_scipy = M_dir_scipy

        # 3. Build reduced DistributedPartition over independent DOFs
        owned_full_gids = full_part.owned_global_ids
        owned_red_candidates = dof_to_red[owned_full_gids]
        owned_red_loc_pos = np.flatnonzero(owned_red_candidates >= 0).astype(np.int32)
        owned_red_gids = owned_red_candidates[owned_red_loc_pos].astype(np.int32)

        red_dof_owner = space.global_dof_owner[indep_dofs].astype(np.int32)

        # Discover all coupled reduced DOFs across bulk + contribution element blocks for T^T K T AND T[owned_full, :]
        part_to_glob = np.concatenate(
            [full_part.owned_global_ids, full_part.halo_global_ids]
        ).astype(np.int32)
        all_part_blocks = [
            *space.partition_dof_blocks(),
            *(np.asarray(b, dtype=np.int32) for b in extra_part_dof_blocks),
        ]
        t_indptr = T_scipy.indptr
        t_indices = T_scipy.indices

        red_elem_blocks: list[np.ndarray] = []
        row_nnz = np.diff(t_indptr)
        max_row_nnz = int(row_nnz.max()) if row_nnz.size > 0 else 0

        if n_red > 0:
            if max_row_nnz <= 1:
                single_col = np.full(n_full, -1, dtype=np.int32)
                act = np.flatnonzero(row_nnz == 1)
                if act.size > 0:
                    single_col[act] = t_indices[t_indptr[act]]
                for pblk in all_part_blocks:
                    if pblk.size > 0:
                        g_blk = part_to_glob[pblk]
                        red_elem_blocks.append(single_col[g_blk].astype(np.int32))
            else:
                for pblk in all_part_blocks:
                    if pblk.size == 0:
                        continue
                    g_blk = part_to_glob[pblk]
                    rows_list_red: list[np.ndarray] = []
                    max_w = 0
                    for e_i in range(g_blk.shape[0]):
                        cols_e = [
                            t_indices[t_indptr[gd] : t_indptr[gd + 1]]
                            for gd in g_blk[e_i]
                            if t_indptr[gd + 1] > t_indptr[gd]
                        ]
                        if cols_e:
                            u_cols = np.unique(np.concatenate(cols_e)).astype(np.int32)
                            if u_cols.size >= 1:
                                rows_list_red.append(u_cols)
                                if u_cols.size > max_w:
                                    max_w = int(u_cols.size)
                    if rows_list_red and max_w >= 1:
                        padded = np.full((len(rows_list_red), max_w), -1, dtype=np.int32)
                        for idx_r, r_arr in enumerate(rows_list_red):
                            padded[idx_r, : r_arr.size] = r_arr
                        red_elem_blocks.append(padded)

        T_owned_rows = T_scipy[owned_full_gids, :]
        t_needed_red = np.unique(T_owned_rows.indices).astype(np.int32)

        # Also include local element reduced columns whose reduced rows are owned by this rank!
        local_coupled_red_parts: list[np.ndarray] = [t_needed_red]
        for rblk in red_elem_blocks:
            for row in rblk:
                v_row = row[row >= 0]
                if v_row.size >= 2 and np.any(red_dof_owner[v_row] == rk):
                    local_coupled_red_parts.append(v_row[red_dof_owner[v_row] != rk])
        extra_red_needed = (
            np.unique(np.concatenate(local_coupled_red_parts)).astype(np.int32)
            if local_coupled_red_parts
            else np.empty((0,), dtype=np.int32)
        )

        peer_red_halo = _collect_peer_coupled_halo_dofs(
            self._comm, red_dof_owner, red_elem_blocks, extra_needed_gids=extra_red_needed
        )
        if size == 1:
            halo_red_gids = np.empty((0,), dtype=np.int32)
        else:
            cand_halo = np.unique(
                np.concatenate([extra_red_needed, peer_red_halo])
            ).astype(np.int32)
            cand_halo = cand_halo[~np.isin(cand_halo, owned_red_gids)]
            halo_full_red = dof_to_red[full_part.halo_global_ids]
            halo_full_red = halo_full_red[halo_full_red >= 0]
            if halo_full_red.size > 0 and cand_halo.size > 0:
                in_cand = halo_full_red[np.isin(halo_full_red, cand_halo)]
                # Deduplicate while preserving full_part.halo_global_ids order, then append algebraic extras
                _, first_idx = np.unique(in_cand, return_index=True)
                pref_h = in_cand[np.sort(first_idx)]
                rem_h = cand_halo[~np.isin(cand_halo, pref_h)]
                halo_red_gids = np.concatenate([pref_h, rem_h]).astype(np.int32)
            else:
                halo_red_gids = cand_halo

        self._reduced_partition = DistributedPartition.from_global_ids(
            owned_red_gids, halo_red_gids, n_red, self._comm
        )
        self._red_dof_owner = red_dof_owner

        # 4. Build device CSR blocks for prolongation (T_diag, T_offd), restriction, diagonal, & M_dir
        red_part = self._reduced_partition
        T_diag_sc = sp.csr_matrix(T_owned_rows[:, owned_red_gids], dtype=np.float64)
        T_offd_sc = sp.csr_matrix(T_owned_rows[:, halo_red_gids], dtype=np.float64)
        T_diag_T_sc = T_diag_sc.T.tocsr()
        T_offd_T_sc = T_offd_sc.T.tocsr()
        T_sq_diag_T_sc = T_diag_sc.multiply(T_diag_sc).T.tocsr()
        T_sq_offd_T_sc = T_offd_sc.multiply(T_offd_sc).T.tocsr()

        M_dir_diag_sc = sp.csr_matrix(
            mdir_owned_rows[:, full_part.owned_global_ids], dtype=np.float64
        )
        M_dir_offd_sc = sp.csr_matrix(
            mdir_owned_rows[:, full_part.halo_global_ids], dtype=np.float64
        )

        with jax.ensure_compile_time_eval():
            self._T_diag = CSRMatrix.from_scipy(T_diag_sc, dtype=jnp.float64)
            self._T_offd = CSRMatrix.from_scipy(T_offd_sc, dtype=jnp.float64)
            self._T_diag_T = CSRMatrix.from_scipy(T_diag_T_sc, dtype=jnp.float64)
            self._T_offd_T = CSRMatrix.from_scipy(T_offd_T_sc, dtype=jnp.float64)
            self._T_sq_diag_T = CSRMatrix.from_scipy(T_sq_diag_T_sc, dtype=jnp.float64)
            self._T_sq_offd_T = CSRMatrix.from_scipy(T_sq_offd_T_sc, dtype=jnp.float64)
            self._M_dir_diag = CSRMatrix.from_scipy(M_dir_diag_sc, dtype=jnp.float64)
            self._M_dir_offd = CSRMatrix.from_scipy(M_dir_offd_sc, dtype=jnp.float64)
            self._g_owned_static = jnp.asarray(
                g_glob[owned_full_gids], dtype=jnp.float64
            )
            self._g_mpc_owned = jnp.asarray(
                g_mpc_glob[owned_full_gids], dtype=jnp.float64
            )
            self._owned_indep_local_idx = jnp.asarray(
                owned_red_loc_pos, dtype=jnp.int32
            )

        self._csr_red_cache: dict[
            tuple[Any, ...],
            tuple[
                Any,
                tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
                _DistributedCSRReductionPlan,
            ],
        ] = {}

    @classmethod
    def from_bcs(
        cls,
        space: DistributedFunctionSpace,
        compiled_dirichlet: CompiledDistributedDirichletBC,
        constraints: Sequence[MultiPointConstraint | PeriodicBC],
        *,
        hanging_constraints: Sequence[MultiPointConstraint] = (),
        constraints_are_global: bool | None = None,
        extra_part_dof_blocks: Sequence[np.ndarray] = (),
    ) -> DistributedConstraintPlan:
        return cls(
            space,
            compiled_dirichlet,
            constraints,
            hanging_constraints=hanging_constraints,
            constraints_are_global=constraints_are_global,
            extra_part_dof_blocks=extra_part_dof_blocks,
        )

    @property
    def space(self) -> DistributedFunctionSpace:
        return self._space

    @property
    def comm(self) -> Communicator:
        return self._comm

    @property
    def full_partition(self) -> DistributedPartition:
        return self._full_partition

    @property
    def reduced_partition(self) -> DistributedPartition:
        return self._reduced_partition

    @property
    def n_full_global(self) -> int:
        return self._full_partition.n_global

    @property
    def n_reduced_global(self) -> int:
        return self._reduced_partition.n_global

    @property
    def n_owned_reduced(self) -> int:
        return self._reduced_partition.n_owned

    @property
    def n_halo_reduced(self) -> int:
        return self._reduced_partition.n_halo

    @property
    def g_owned(self) -> jax.Array:
        return self._g_owned_static

    @staticmethod
    def _halo_forward_with_anchor(
        x_owned: jax.Array,
        plan: Any,
        comm: Communicator,
    ) -> tuple[jax.Array, jax.Array]:
        x_arr = jnp.asarray(x_owned)
        if int(comm.size) <= 1 and int(plan.n_halo) == 0:
            return (
                jnp.zeros((0, *x_arr.shape[1:]), dtype=x_arr.dtype),
                jnp.zeros((), dtype=x_arr.dtype),
            )
        send_buf = x_arr[plan.send_indices]
        anc_dtype = (
            x_arr.dtype if jnp.issubdtype(x_arr.dtype, jnp.inexact) else jnp.float32
        )
        anc = jnp.sum(x_arr.astype(anc_dtype))
        recv_buf, out_anc = _raw_halo_exchange_with_anchor(
            send_buf,
            anc,
            send_ranks=plan.send_ranks,
            send_counts=plan.send_counts,
            send_displs=plan.send_displs,
            recv_ranks=plan.recv_ranks,
            recv_counts=plan.recv_counts,
            recv_displs=plan.recv_displs,
            comm=comm,
        )
        x_halo = recv_buf if plan.recv_perm is None else recv_buf[plan.recv_perm]
        return x_halo, out_anc.astype(x_arr.dtype)

    def compute_owned_offset(
        self,
        dir_owned_values: jax.Array | None = None,
        *,
        offset_scale: float | jax.Array = 1.0,
    ) -> jax.Array:
        """Compute owned constraint offset ``g_owned = M_dir @ dir_values + offset_scale * g_mpc``."""
        scale = jnp.asarray(offset_scale, dtype=jnp.float64)
        if dir_owned_values is None:
            if not isinstance(offset_scale, jax.core.Tracer) and float(offset_scale) == 1.0:
                return self._g_owned_static
            dir_owned_values = self._compiled_dirichlet.owned_full_values

        d_arr = jnp.asarray(dir_owned_values, dtype=jnp.float64)
        d_halo, d_anc = self._halo_forward_with_anchor(
            d_arr, self._full_partition.halo_plan, self._comm
        )
        zero_d = d_anc + jnp.asarray(0.0, dtype=d_arr.dtype) * (
            jnp.sum(d_arr) + jnp.sum(d_halo)
        )
        out = scale * self._g_mpc_owned + zero_d
        if self._full_partition.n_owned == 0:
            return out
        if self._M_dir_diag.nnz > 0:
            out = out + self._M_dir_diag.matvec(d_arr)
        if self._full_partition.n_halo > 0 and self._M_dir_offd.nnz > 0:
            out = out + self._M_dir_offd.matvec(d_halo)
        return out

    def prolongate_homogeneous(self, v_red_owned: jax.Array) -> jax.Array:
        """Evaluate homogeneous prolongation ``u_full_owned = (T @ v_red)_owned`` in SPMD lockstep."""
        v_arr = jnp.asarray(v_red_owned, dtype=jnp.float64)
        v_halo, v_anc = self._halo_forward_with_anchor(
            v_arr, self._reduced_partition.halo_plan, self._comm
        )
        zero_v = v_anc + jnp.asarray(0.0, dtype=v_arr.dtype) * (
            jnp.sum(v_arr) + jnp.sum(v_halo)
        )
        n_full_own = self._full_partition.n_owned
        if n_full_own == 0:
            return jnp.zeros((0,), dtype=v_arr.dtype) + zero_v

        y = jnp.zeros((n_full_own,), dtype=v_arr.dtype) + zero_v
        if self._reduced_partition.n_owned > 0 and self._T_diag.nnz > 0:
            y = y + self._T_diag.matvec(v_arr)
        if self._reduced_partition.n_halo > 0 and self._T_offd.nnz > 0:
            y = y + self._T_offd.matvec(v_halo)
        return y

    def prolongate(
        self,
        u_red_owned: jax.Array,
        offset_scale: float | jax.Array = 1.0,
        *,
        dir_owned_values: jax.Array | None = None,
        g_owned: jax.Array | None = None,
    ) -> jax.Array:
        """Reconstruct ``u_full_owned = (T @ u_red)_owned + g_owned`` on GPU."""
        hom = self.prolongate_homogeneous(u_red_owned)
        if g_owned is not None:
            return hom + jnp.asarray(g_owned, dtype=hom.dtype) * jnp.asarray(
                offset_scale, dtype=hom.dtype
            )
        off = self.compute_owned_offset(
            dir_owned_values=dir_owned_values, offset_scale=offset_scale
        )
        return hom + off

    def restrict_residual(self, r_full_owned: jax.Array) -> jax.Array:
        """Restrict full owned residual ``r_red_owned = (T^T @ r_full)_owned`` in SPMD lockstep."""
        r_arr = jnp.asarray(r_full_owned, dtype=jnp.float64)
        zero_t = jnp.asarray(0.0, dtype=r_arr.dtype) * jnp.sum(r_arr)

        if self._reduced_partition.n_owned == 0 or self._T_diag_T.nnz == 0:
            r_diag = (
                jnp.zeros((self._reduced_partition.n_owned,), dtype=r_arr.dtype) + zero_t
            )
        else:
            r_diag = self._T_diag_T.matvec(r_arr)

        if self._reduced_partition.n_halo == 0 or self._T_offd_T.nnz == 0:
            r_halo = (
                jnp.zeros((self._reduced_partition.n_halo,), dtype=r_arr.dtype) + zero_t
            )
        else:
            r_halo = self._T_offd_T.matvec(r_arr)

        r_recv = halo_exchange_reverse_add(
            r_halo, self._reduced_partition.halo_plan, self._comm
        )
        return r_diag + r_recv

    def reduce_initial_guess(self, u0_full_owned: jax.Array) -> jax.Array:
        """Extract reduced independent owned initial guess from ``u0_full_owned``."""
        u_arr = jnp.asarray(u0_full_owned, dtype=jnp.float64)
        if self._reduced_partition.n_owned == 0:
            return jnp.zeros((0,), dtype=u_arr.dtype)
        return u_arr[self._owned_indep_local_idx]

    def reduce_diagonal(self, diag_full_owned: jax.Array) -> jax.Array:
        """Compute reduced diagonal ``((T * T)^T @ diag_full)_owned`` in SPMD lockstep."""
        d_arr = jnp.asarray(diag_full_owned, dtype=jnp.float64)
        zero_t = jnp.asarray(0.0, dtype=d_arr.dtype) * jnp.sum(d_arr)

        if self._reduced_partition.n_owned == 0 or self._T_sq_diag_T.nnz == 0:
            d_diag = (
                jnp.zeros((self._reduced_partition.n_owned,), dtype=d_arr.dtype) + zero_t
            )
        else:
            d_diag = self._T_sq_diag_T.matvec(d_arr)

        if self._reduced_partition.n_halo == 0 or self._T_sq_offd_T.nnz == 0:
            d_halo = (
                jnp.zeros((self._reduced_partition.n_halo,), dtype=d_arr.dtype) + zero_t
            )
        else:
            d_halo = self._T_sq_offd_T.matvec(d_arr)

        d_recv = halo_exchange_reverse_add(
            d_halo, self._reduced_partition.halo_plan, self._comm
        )
        return d_diag + d_recv

    def reduce_matvec(
        self,
        full_matvec: Callable[[jax.Array], jax.Array],
    ) -> Callable[[jax.Array], jax.Array]:
        """Wrap ``full_matvec(v_full_owned)`` into ``v_red_owned -> T^T @ full_matvec(T @ v_red_owned)``."""
        def _reduced_mv(v_red_owned: jax.Array) -> jax.Array:
            v_full = self.prolongate_homogeneous(v_red_owned)
            y_full = full_matvec(v_full)
            return self.restrict_residual(y_full)

        return _reduced_mv

    def _get_or_build_csr_reduction_plan(
        self,
        K_full: DistributedCSRMatrix,
        *,
        include_overlap: bool = True,
    ) -> _DistributedCSRReductionPlan:
        key = (
            bool(include_overlap),
            K_full.diag_csr.shape,
            int(K_full.diag_csr.data.shape[0]),
            K_full.offd_csr.shape,
            int(K_full.offd_csr.data.shape[0]),
            id(K_full.diag_csr.indptr),
            id(K_full.diag_csr.indices),
            id(K_full.offd_csr.indptr),
            id(K_full.offd_csr.indices),
        )
        entry = self._csr_red_cache.get(key)
        if entry is not None:
            refs_tup, snap_tup, cached_plan = entry
            if refs_tup is not None:
                d_ip_r, d_ix_r, o_ip_r, o_ix_r = refs_tup
                if (
                    d_ip_r() is K_full.diag_csr.indptr
                    and d_ix_r() is K_full.diag_csr.indices
                    and o_ip_r() is K_full.offd_csr.indptr
                    and o_ix_r() is K_full.offd_csr.indices
                ):
                    return cached_plan
            elif snap_tup is not None and not _in_jax_trace():
                s_dip, s_dix, s_oip, s_oix = snap_tup
                if (
                    np.array_equal(s_dip, np.asarray(K_full.diag_csr.indptr))
                    and np.array_equal(s_dix, np.asarray(K_full.diag_csr.indices))
                    and np.array_equal(s_oip, np.asarray(K_full.offd_csr.indptr))
                    and np.array_equal(s_oix, np.asarray(K_full.offd_csr.indices))
                ):
                    return cached_plan

        with jax.ensure_compile_time_eval():
            rk = int(self._comm.rank)
            size = int(self._comm.size)
            full_part = self._full_partition
            red_part = self._reduced_partition
            n_red_own = red_part.n_owned
            n_red_halo = red_part.n_halo
            n_red_loc = n_red_own + n_red_halo
            n_red_glob = red_part.n_global

            d_indptr = np.asarray(K_full.diag_csr.indptr, dtype=np.int64)
            d_cols = np.asarray(K_full.diag_csr.indices, dtype=np.int64)
            d_rows = np.repeat(
                np.arange(full_part.n_owned, dtype=np.int64), np.diff(d_indptr)
            )
            n_d = int(d_cols.shape[0])

            o_indptr = np.asarray(K_full.offd_csr.indptr, dtype=np.int64)
            o_cols = np.asarray(K_full.offd_csr.indices, dtype=np.int64)
            o_rows = np.repeat(
                np.arange(full_part.n_owned, dtype=np.int64), np.diff(o_indptr)
            )
            n_o = int(o_cols.shape[0])

            gr_all = np.concatenate(
                [full_part.owned_global_ids[d_rows], full_part.owned_global_ids[o_rows]]
            ).astype(np.int64)
            gc_all = np.concatenate(
                [full_part.owned_global_ids[d_cols], full_part.halo_global_ids[o_cols]]
            ).astype(np.int64)

            t_indptr = np.asarray(self._T_scipy.indptr, dtype=np.int64)
            t_indices = np.asarray(self._T_scipy.indices, dtype=np.int64)
            t_data = np.asarray(self._T_scipy.data, dtype=np.float64)
            row_nnz = np.diff(t_indptr)

            di = row_nnz[gr_all] if gr_all.size > 0 else np.empty((0,), dtype=np.int64)
            dj = row_nnz[gc_all] if gc_all.size > 0 else np.empty((0,), dtype=np.int64)
            pairs_per_e = di * dj
            nz_e = np.flatnonzero(pairs_per_e > 0)

            if nz_e.size == 0 or n_red_glob == 0:
                src_pos_np = np.empty((0,), dtype=np.int32)
                p_glob = np.empty((0,), dtype=np.int64)
                q_glob = np.empty((0,), dtype=np.int64)
                w_all = np.empty((0,), dtype=np.float64)
            else:
                cnt = pairs_per_e[nz_e]
                dj_nz = dj[nz_e]
                n_pairs = int(cnt.sum())
                src_pos_np = np.repeat(nz_e, cnt).astype(np.int32)
                offsets = np.cumsum(cnt) - cnt
                k_local = np.arange(n_pairs, dtype=np.int64) - np.repeat(offsets, cnt)
                dj_rep = np.repeat(dj_nz, cnt)
                local_a = k_local // dj_rep
                local_b = k_local % dj_rep
                ptr_i = np.repeat(t_indptr[gr_all[nz_e]], cnt) + local_a
                ptr_j = np.repeat(t_indptr[gc_all[nz_e]], cnt) + local_b
                p_glob = t_indices[ptr_i]
                q_glob = t_indices[ptr_j]
                w_all = t_data[ptr_i] * t_data[ptr_j]

            red_glob_to_my_loc = np.full(n_red_glob, -1, dtype=np.int32)
            red_loc_to_glob = np.concatenate(
                [red_part.owned_global_ids, red_part.halo_global_ids]
            ).astype(np.int64)
            if n_red_loc > 0:
                red_glob_to_my_loc[red_loc_to_glob] = np.arange(n_red_loc, dtype=np.int32)

            p_owners = self._red_dof_owner[p_glob] if p_glob.size > 0 else np.empty((0,), dtype=np.int32)
            is_my_row = p_owners == rk

            my_pos = src_pos_np[is_my_row]
            my_lr = red_glob_to_my_loc[p_glob[is_my_row]]
            my_lc = red_glob_to_my_loc[q_glob[is_my_row]]
            my_w = w_all[is_my_row]
            if np.any(my_lc < 0):
                raise RuntimeError(
                    f"Rank {rk}: reduced column missing from reduced_partition halo."
                )

            my_is_diag = my_lc < n_red_own
            loc_diag_src = my_pos[my_is_diag]
            loc_diag_r = my_lr[my_is_diag]
            loc_diag_c = my_lc[my_is_diag]
            loc_diag_w = my_w[my_is_diag]

            loc_offd_src = my_pos[~my_is_diag]
            loc_offd_r = my_lr[~my_is_diag]
            loc_offd_c = my_lc[~my_is_diag] - n_red_own
            loc_offd_w = my_w[~my_is_diag]

            # Off-rank reduced rows (slave DOFs on rank rk -> master owner)
            send_per_rank = np.zeros(size, dtype=np.int32)
            rem_mask = ~is_my_row
            if np.any(rem_mask) and size > 1:
                rem_pos = src_pos_np[rem_mask]
                rem_p = p_glob[rem_mask]
                rem_q = q_glob[rem_mask]
                rem_w = w_all[rem_mask]
                rem_own = p_owners[rem_mask].astype(np.int64)

                stride_rg = np.int64(max(n_red_glob, 1))
                ord_rem = np.lexsort((rem_q, rem_p, rem_own))
                rem_pos_s = rem_pos[ord_rem]
                rem_w_s = rem_w[ord_rem]
                rem_own_s = rem_own[ord_rem]
                rem_keys_s = rem_p[ord_rem] * stride_rg + rem_q[ord_rem]

                is_new = np.empty(rem_pos_s.shape[0], dtype=bool)
                is_new[0] = True
                if rem_pos_s.shape[0] > 1:
                    is_new[1:] = (rem_own_s[1:] != rem_own_s[:-1]) | (
                        rem_keys_s[1:] != rem_keys_s[:-1]
                    )
                send_slot_np = (np.cumsum(is_new) - 1).astype(np.int32)
                send_src_pos_np = rem_pos_s.astype(np.int32)
                send_weight_np = rem_w_s
                uniq_owners = rem_own_s[is_new].astype(np.int32)
                uniq_keys = rem_keys_s[is_new]
                n_send = int(uniq_keys.shape[0])
                u_q, u_cnt = np.unique(uniq_owners, return_counts=True)
                send_per_rank[u_q] = u_cnt.astype(np.int32)
            else:
                send_src_pos_np = np.zeros((0,), dtype=np.int32)
                send_slot_np = np.zeros((0,), dtype=np.int32)
                send_weight_np = np.zeros((0,), dtype=np.float64)
                uniq_keys = np.zeros((0,), dtype=np.int64)
                n_send = 0

            if size > 1:
                s_mat = np.asarray(
                    self._comm.allgather_array(send_per_rank), dtype=np.int32
                ).reshape(size, size)
                s_ranks = tuple(int(q) for q in range(size) if int(s_mat[rk, q]) > 0)
                s_counts = tuple(int(s_mat[rk, q]) for q in s_ranks)
                s_displs = _counts_to_displs(s_counts)
                r_ranks = tuple(int(p) for p in range(size) if int(s_mat[p, rk]) > 0)
                r_counts = tuple(int(s_mat[p, rk]) for p in r_ranks)
                r_displs = _counts_to_displs(r_counts)

                recv_keys = np.asarray(
                    self._comm.halo_exchange_arrays(
                        uniq_keys, s_counts, s_displs, s_ranks, r_counts, r_displs, r_ranks
                    ),
                    dtype=np.int64,
                ).reshape(-1)
            else:
                s_ranks = ()
                s_counts = ()
                s_displs = ()
                r_ranks = ()
                r_counts = ()
                r_displs = ()
                recv_keys = np.zeros((0,), dtype=np.int64)

            if recv_keys.shape[0] > 0:
                stride_rg = np.int64(max(n_red_glob, 1))
                r_pg = (recv_keys // stride_rg).astype(np.int32)
                r_qg = (recv_keys % stride_rg).astype(np.int32)
                r_lr = red_glob_to_my_loc[r_pg]
                r_lc = red_glob_to_my_loc[r_qg]
                if np.any(r_lc < 0):
                    raise RuntimeError(
                        f"Rank {rk}: received off-rank reduced column missing from halo."
                    )
                r_pos_all = np.arange(recv_keys.shape[0], dtype=np.int32)
                r_is_d = r_lc < n_red_own
                recv_diag_pos_np = r_pos_all[r_is_d]
                recv_diag_r = r_lr[r_is_d]
                recv_diag_c = r_lc[r_is_d]
                recv_offd_pos_np = r_pos_all[~r_is_d]
                recv_offd_r = r_lr[~r_is_d]
                recv_offd_c = r_lc[~r_is_d] - n_red_own
            else:
                recv_diag_pos_np = np.zeros((0,), dtype=np.int32)
                recv_diag_r = np.zeros((0,), dtype=np.int32)
                recv_diag_c = np.zeros((0,), dtype=np.int32)
                recv_offd_pos_np = np.zeros((0,), dtype=np.int32)
                recv_offd_r = np.zeros((0,), dtype=np.int32)
                recv_offd_c = np.zeros((0,), dtype=np.int32)

            all_dr = np.concatenate([loc_diag_r, recv_diag_r])
            all_dc = np.concatenate([loc_diag_c, recv_diag_c])
            diag_layout, diag_inv = _build_static_csr_layout(
                all_dr, all_dc, n_red_own, n_red_own, ensure_square_diag=True
            )
            n_ld = int(loc_diag_r.shape[0])
            loc_diag_dst_np = diag_inv[:n_ld]
            recv_diag_dst_np = diag_inv[n_ld:]

            all_or = np.concatenate([loc_offd_r, recv_offd_r])
            all_oc = np.concatenate([loc_offd_c, recv_offd_c])
            offd_layout, offd_inv = _build_static_csr_layout(
                all_or, all_oc, n_red_own, n_red_halo, ensure_square_diag=False
            )
            n_lo = int(loc_offd_r.shape[0])
            loc_offd_dst_np = offd_inv[:n_lo]
            recv_offd_dst_np = offd_inv[n_lo:]

            # Optional overlap plan on reduced_partition
            overlap_layout: _StaticCSRLayout | None = None
            ov_diag_to_ov_j: jax.Array | None = None
            ov_offd_to_ov_j: jax.Array | None = None
            ov_send_from_offd_j: jax.Array | None = None
            ov_send_src_j: jax.Array | None = None
            ov_s_ranks: tuple[int, ...] = ()
            ov_s_counts: tuple[int, ...] = ()
            ov_s_displs: tuple[int, ...] = ()
            ov_r_ranks: tuple[int, ...] = ()
            ov_r_counts: tuple[int, ...] = ()
            ov_r_displs: tuple[int, ...] = ()
            ov_recv_to_ov_j: jax.Array | None = None

            if include_overlap:
                d_ip_np = np.asarray(diag_layout.indptr, dtype=np.int32)
                d_ix_np = np.asarray(diag_layout.indices, dtype=np.int32)
                d_rw_np = np.asarray(diag_layout.rows, dtype=np.int32)
                o_ip_np = np.asarray(offd_layout.indptr, dtype=np.int32)
                o_ix_np = np.asarray(offd_layout.indices, dtype=np.int32)
                o_rw_np = np.asarray(offd_layout.rows, dtype=np.int32)

                if size == 1:
                    ov_r_in = np.concatenate([d_rw_np, o_rw_np])
                    ov_c_in = np.concatenate([d_ix_np, o_ix_np + n_red_own])
                    overlap_layout, ov_inv = _build_static_csr_layout(
                        ov_r_in, ov_c_in, n_red_loc, n_red_loc, ensure_square_diag=True
                    )
                    nd_nnz = int(d_rw_np.shape[0])
                    ov_diag_to_ov_j = jnp.asarray(ov_inv[:nd_nnz], dtype=jnp.int32)
                    ov_offd_to_ov_j = jnp.asarray(ov_inv[nd_nnz:], dtype=jnp.int32)
                    ov_send_from_offd_j = jnp.zeros((0,), dtype=jnp.bool_)
                    ov_send_src_j = jnp.zeros((0,), dtype=jnp.int32)
                    ov_recv_to_ov_j = jnp.zeros((0,), dtype=jnp.int32)
                else:
                    loc_cnt_arr = np.asarray(
                        self._comm.allgather_array(np.array([n_red_loc], dtype=np.int32)),
                        dtype=np.int32,
                    ).reshape(-1)
                    loc_cnt_tup = tuple(int(c) for c in loc_cnt_arr)
                    loc_off_tup = _counts_to_displs(loc_cnt_tup)
                    all_L = np.asarray(
                        self._comm.allgather_array(
                            red_loc_to_glob.astype(np.int32), counts=loc_cnt_tup
                        ),
                        dtype=np.int32,
                    ).reshape(-1)

                    sf_list: list[np.ndarray] = []
                    ss_list: list[np.ndarray] = []
                    sk_list: list[np.ndarray] = []
                    ov_send_per = np.zeros(size, dtype=np.int32)
                    stride_ov = np.int64(max(int(loc_cnt_arr.max()), 1))

                    for p in range(size):
                        if p == rk:
                            continue
                        cnt_p = loc_cnt_tup[p]
                        n_own_p = red_part.rank_counts[p]
                        if cnt_p - n_own_p <= 0:
                            continue
                        L_p = all_L[loc_off_tup[p] : loc_off_tup[p] + cnt_p]
                        halo_p = L_p[n_own_p:]
                        owned_by_me = np.flatnonzero(self._red_dof_owner[halo_p] == rk)
                        if owned_by_me.size == 0:
                            continue
                        sort_Lp = np.argsort(L_p)
                        Lp_s = L_p[sort_Lp]
                        p_fo: list[bool] = []
                        p_si: list[int] = []
                        p_ks: list[int] = []

                        for h_idx in owned_by_me:
                            g_row = int(halo_p[h_idx])
                            lr_me = int(red_glob_to_my_loc[g_row])
                            ov_row_p = int(n_own_p + h_idx)
                            ds, de = int(d_ip_np[lr_me]), int(d_ip_np[lr_me + 1])
                            if de > ds:
                                dc_g = red_part.owned_global_ids[d_ix_np[ds:de]]
                                pos_s = np.searchsorted(Lp_s, dc_g)
                                pos_safe = np.minimum(pos_s, Lp_s.shape[0] - 1)
                                hit = (pos_s < Lp_s.shape[0]) & (Lp_s[pos_safe] == dc_g)
                                for rel_k in np.flatnonzero(hit):
                                    p_fo.append(False)
                                    p_si.append(ds + int(rel_k))
                                    p_ks.append(int(ov_row_p * stride_ov + int(sort_Lp[pos_safe[rel_k]])))
                            os_, oe = int(o_ip_np[lr_me]), int(o_ip_np[lr_me + 1])
                            if oe > os_:
                                oc_g = red_part.halo_global_ids[o_ix_np[os_:oe]]
                                pos_s = np.searchsorted(Lp_s, oc_g)
                                pos_safe = np.minimum(pos_s, Lp_s.shape[0] - 1)
                                hit = (pos_s < Lp_s.shape[0]) & (Lp_s[pos_safe] == oc_g)
                                for rel_k in np.flatnonzero(hit):
                                    p_fo.append(True)
                                    p_si.append(os_ + int(rel_k))
                                    p_ks.append(int(ov_row_p * stride_ov + int(sort_Lp[pos_safe[rel_k]])))

                        if p_ks:
                            ov_send_per[p] = len(p_ks)
                            sf_list.append(np.asarray(p_fo, dtype=bool))
                            ss_list.append(np.asarray(p_si, dtype=np.int32))
                            sk_list.append(np.asarray(p_ks, dtype=np.int64))

                    ov_mat = np.asarray(
                        self._comm.allgather_array(ov_send_per), dtype=np.int32
                    ).reshape(size, size)
                    ov_s_ranks = tuple(int(p) for p in range(size) if int(ov_mat[rk, p]) > 0)
                    ov_s_counts = tuple(int(ov_mat[rk, p]) for p in ov_s_ranks)
                    ov_s_displs = _counts_to_displs(ov_s_counts)
                    ov_r_ranks = tuple(int(q) for q in range(size) if int(ov_mat[q, rk]) > 0)
                    ov_r_counts = tuple(int(ov_mat[q, rk]) for q in ov_r_ranks)
                    ov_r_displs = _counts_to_displs(ov_r_counts)

                    sf_np = np.concatenate(sf_list) if sf_list else np.zeros((0,), dtype=bool)
                    ss_np = np.concatenate(ss_list) if ss_list else np.zeros((0,), dtype=np.int32)
                    sk_np = np.concatenate(sk_list) if sk_list else np.zeros((0,), dtype=np.int64)

                    ov_rk_np = np.asarray(
                        self._comm.halo_exchange_arrays(
                            sk_np, ov_s_counts, ov_s_displs, ov_s_ranks, ov_r_counts, ov_r_displs, ov_r_ranks
                        ),
                        dtype=np.int64,
                    ).reshape(-1)
                    if ov_rk_np.shape[0] > 0:
                        ov_rr = (ov_rk_np // stride_ov).astype(np.int32)
                        ov_rc = (ov_rk_np % stride_ov).astype(np.int32)
                    else:
                        ov_rr = np.zeros((0,), dtype=np.int32)
                        ov_rc = np.zeros((0,), dtype=np.int32)

                    ov_r_in = np.concatenate([d_rw_np, o_rw_np, ov_rr])
                    ov_c_in = np.concatenate([d_ix_np, o_ix_np + n_red_own, ov_rc])
                    overlap_layout, ov_inv = _build_static_csr_layout(
                        ov_r_in, ov_c_in, n_red_loc, n_red_loc, ensure_square_diag=True
                    )
                    nd_nnz = int(d_rw_np.shape[0])
                    no_nnz = int(o_rw_np.shape[0])
                    ov_diag_to_ov_j = jnp.asarray(ov_inv[:nd_nnz], dtype=jnp.int32)
                    ov_offd_to_ov_j = jnp.asarray(ov_inv[nd_nnz : nd_nnz + no_nnz], dtype=jnp.int32)
                    ov_recv_to_ov_j = jnp.asarray(ov_inv[nd_nnz + no_nnz :], dtype=jnp.int32)
                    ov_send_from_offd_j = jnp.asarray(sf_np, dtype=jnp.bool_)
                    ov_send_src_j = jnp.asarray(ss_np, dtype=jnp.int32)

            plan = _DistributedCSRReductionPlan(
                include_overlap=bool(include_overlap),
                diag_layout=diag_layout,
                offd_layout=offd_layout,
                loc_diag_src_pos=jnp.asarray(loc_diag_src, dtype=jnp.int32),
                loc_diag_dst_idx=jnp.asarray(loc_diag_dst_np, dtype=jnp.int32),
                loc_diag_weight=jnp.asarray(loc_diag_w, dtype=jnp.float64),
                loc_offd_src_pos=jnp.asarray(loc_offd_src, dtype=jnp.int32),
                loc_offd_dst_idx=jnp.asarray(loc_offd_dst_np, dtype=jnp.int32),
                loc_offd_weight=jnp.asarray(loc_offd_w, dtype=jnp.float64),
                send_src_pos=jnp.asarray(send_src_pos_np, dtype=jnp.int32),
                send_slot=jnp.asarray(send_slot_np, dtype=jnp.int32),
                send_weight=jnp.asarray(send_weight_np, dtype=jnp.float64),
                n_send=n_send,
                send_ranks=s_ranks,
                send_counts=s_counts,
                send_displs=s_displs,
                recv_ranks=r_ranks,
                recv_counts=r_counts,
                recv_displs=r_displs,
                recv_diag_pos=jnp.asarray(recv_diag_pos_np, dtype=jnp.int32),
                recv_diag_dst_idx=jnp.asarray(recv_diag_dst_np, dtype=jnp.int32),
                recv_offd_pos=jnp.asarray(recv_offd_pos_np, dtype=jnp.int32),
                recv_offd_dst_idx=jnp.asarray(recv_offd_dst_np, dtype=jnp.int32),
                overlap_layout=overlap_layout,
                ov_diag_to_ov_idx=ov_diag_to_ov_j,
                ov_offd_to_ov_idx=ov_offd_to_ov_j,
                ov_send_from_offd=ov_send_from_offd_j,
                ov_send_src_idx=ov_send_src_j,
                ov_send_ranks=ov_s_ranks,
                ov_send_counts=ov_s_counts,
                ov_send_displs=ov_s_displs,
                ov_recv_ranks=ov_r_ranks,
                ov_recv_counts=ov_r_counts,
                ov_recv_displs=ov_r_displs,
                ov_recv_to_ov_idx=ov_recv_to_ov_j,
            )

        if not _in_jax_trace():
            refs_out: tuple[Any, Any, Any, Any] | None = None
            snap_out: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
            try:
                self_ref = weakref.ref(self)

                def _evict_red_csr(
                    ref: weakref.ref[Any], _key: tuple[Any, ...] = key
                ) -> None:
                    inst = self_ref()
                    if inst is not None:
                        cur = inst._csr_red_cache.get(_key)
                        if cur is not None and cur[0] is not None and ref in cur[0]:
                            inst._csr_red_cache.pop(_key, None)

                refs_out = (
                    weakref.ref(K_full.diag_csr.indptr, _evict_red_csr),
                    weakref.ref(K_full.diag_csr.indices, _evict_red_csr),
                    weakref.ref(K_full.offd_csr.indptr, _evict_red_csr),
                    weakref.ref(K_full.offd_csr.indices, _evict_red_csr),
                )
            except TypeError:
                refs_out = None
                snap_out = (
                    d_indptr.copy(),
                    d_cols.copy(),
                    o_indptr.copy(),
                    o_cols.copy(),
                )

            while len(self._csr_red_cache) >= _MAX_DIST_CSR_RED_CACHE:
                oldest_k = next(iter(self._csr_red_cache))
                self._csr_red_cache.pop(oldest_k, None)
            self._csr_red_cache[key] = (refs_out, snap_out, plan)
        return plan

    def reduce_csr(
        self,
        K_full: DistributedCSRMatrix,
        *,
        include_overlap: bool = True,
    ) -> DistributedCSRMatrix:
        """Pure-JAX distributed sparse reduction ``K_red = T^T @ K_full @ T``."""
        plan = self._get_or_build_csr_reduction_plan(
            K_full, include_overlap=include_overlap
        )
        k_vals = jnp.concatenate(
            [K_full.diag_csr.data, K_full.offd_csr.data], axis=0
        )
        dtype = k_vals.dtype
        zero_touch = jnp.asarray(0.0, dtype=dtype) * jnp.sum(k_vals)

        send_buf = jnp.zeros((plan.n_send,), dtype=dtype) + zero_touch
        if plan.n_send > 0 and int(plan.send_src_pos.shape[0]) > 0:
            send_buf = send_buf.at[plan.send_slot].add(
                plan.send_weight * k_vals[plan.send_src_pos]
            )
        recv_buf, red_anc = _raw_halo_exchange_with_anchor(
            send_buf,
            jnp.sum(k_vals),
            send_ranks=plan.send_ranks,
            send_counts=plan.send_counts,
            send_displs=plan.send_displs,
            recv_ranks=plan.recv_ranks,
            recv_counts=plan.recv_counts,
            recv_displs=plan.recv_displs,
            comm=self._comm,
        )
        red_zero_anchor = red_anc.astype(dtype) + zero_touch

        diag_data = jnp.zeros((plan.diag_layout.nnz,), dtype=dtype) + red_zero_anchor
        if plan.diag_layout.nnz > 0:
            if int(plan.loc_diag_src_pos.shape[0]) > 0:
                diag_data = diag_data.at[plan.loc_diag_dst_idx].add(
                    plan.loc_diag_weight * k_vals[plan.loc_diag_src_pos]
                )
            if int(plan.recv_diag_pos.shape[0]) > 0:
                diag_data = diag_data.at[plan.recv_diag_dst_idx].add(
                    recv_buf[plan.recv_diag_pos]
                )

        offd_data = jnp.zeros((plan.offd_layout.nnz,), dtype=dtype) + red_zero_anchor
        if plan.offd_layout.nnz > 0:
            if int(plan.loc_offd_src_pos.shape[0]) > 0:
                offd_data = offd_data.at[plan.loc_offd_dst_idx].add(
                    plan.loc_offd_weight * k_vals[plan.loc_offd_src_pos]
                )
            if int(plan.recv_offd_pos.shape[0]) > 0:
                offd_data = offd_data.at[plan.recv_offd_dst_idx].add(
                    recv_buf[plan.recv_offd_pos]
                )

        diag_csr = _make_csr_from_layout(diag_data, plan.diag_layout)
        offd_csr = _make_csr_from_layout(offd_data, plan.offd_layout)

        if plan.include_overlap and plan.overlap_layout is not None:
            assert (
                plan.ov_diag_to_ov_idx is not None
                and plan.ov_offd_to_ov_idx is not None
                and plan.ov_send_from_offd is not None
                and plan.ov_send_src_idx is not None
                and plan.ov_recv_to_ov_idx is not None
            )
            diag_sg = jax.lax.stop_gradient(diag_csr.data)
            offd_sg = jax.lax.stop_gradient(offd_csr.data)
            n_ov_s = int(plan.ov_send_src_idx.shape[0])
            if n_ov_s > 0:
                safe_d = (
                    jnp.where(plan.ov_send_from_offd, 0, plan.ov_send_src_idx)
                    if diag_csr.nnz > 0
                    else jnp.zeros_like(plan.ov_send_src_idx)
                )
                safe_o = (
                    jnp.where(plan.ov_send_from_offd, plan.ov_send_src_idx, 0)
                    if offd_csr.nnz > 0
                    else jnp.zeros_like(plan.ov_send_src_idx)
                )
                dv = (
                    diag_sg[safe_d]
                    if diag_csr.nnz > 0
                    else jnp.zeros((n_ov_s,), dtype=dtype)
                )
                ov = (
                    offd_sg[safe_o]
                    if offd_csr.nnz > 0
                    else jnp.zeros((n_ov_s,), dtype=dtype)
                )
                ov_send_v = jnp.where(plan.ov_send_from_offd, ov, dv)
            else:
                ov_send_v = jnp.zeros((0,), dtype=dtype)

            ov_recv_v = _raw_halo_exchange(
                ov_send_v,
                send_ranks=plan.ov_send_ranks,
                send_counts=plan.ov_send_counts,
                send_displs=plan.ov_send_displs,
                recv_ranks=plan.ov_recv_ranks,
                recv_counts=plan.ov_recv_counts,
                recv_displs=plan.ov_recv_displs,
                comm=self._comm,
                anchor=jnp.sum(diag_sg) + jnp.sum(offd_sg),
            )
            ov_data = jnp.zeros((plan.overlap_layout.nnz,), dtype=dtype)
            if plan.overlap_layout.nnz > 0:
                if diag_csr.nnz > 0:
                    ov_data = ov_data.at[plan.ov_diag_to_ov_idx].add(diag_sg)
                if offd_csr.nnz > 0:
                    ov_data = ov_data.at[plan.ov_offd_to_ov_idx].add(offd_sg)
                if int(plan.ov_recv_to_ov_idx.shape[0]) > 0:
                    ov_data = ov_data.at[plan.ov_recv_to_ov_idx].add(ov_recv_v)
            ov_csr = _make_csr_from_layout(ov_data, plan.overlap_layout)
        else:
            ov_csr = None

        return DistributedCSRMatrix(
            diag_csr=diag_csr,
            offd_csr=offd_csr,
            partition=self._reduced_partition,
            comm=self._comm,
            local_overlap_csr=ov_csr,
        )


# ---------------------------------------------------------------------------
# 6. High-Level Subdomain Assembly Kernels (Loads, Residuals, CSR, Matrix-Free)
# ---------------------------------------------------------------------------


def _slice_dynamic_neumann_override(
    c_nbc: CompiledDistributedNeumannBC,
    ov: Any,
    u_comp: int,
) -> Any:
    if ov is None or callable(ov):
        return ov
    if c_nbc.kind == "nodal":
        m_loc = int(c_nbc.local_bc.nodes.shape[0]) if c_nbc.local_bc.nodes is not None else 0
        arr = jnp.asarray(ov, dtype=jnp.float64)
        if (
            c_nbc.node_slice_idx is not None
            and arr.ndim >= 1
            and arr.shape[0] == c_nbc.n_source_nodes
            and c_nbc.n_source_nodes != m_loc
            and not (c_nbc.component is None and arr.shape == (u_comp,))
        ):
            return arr[c_nbc.node_slice_idx]
        return ov

    if c_nbc.kind == "boundary":
        src_counts = c_nbc.source_block_facet_counts
        if not src_counts:
            return ov
        per_src = _split_multi_block_neumann_value(
            ov, len(src_counts), u_comp, c_nbc.component
        )
        sliced_blocks: list[Any] = []
        assert c_nbc.local_bc.facet_blocks is not None
        for v_b, src_nf, sel_j, fb_loc in zip(
            per_src, src_counts, c_nbc.block_slice_indices, c_nbc.local_bc.facet_blocks
        ):
            if v_b is None or callable(v_b):
                sliced_blocks.append(v_b)
                continue
            arr_b = jnp.asarray(v_b, dtype=jnp.float64)
            loc_nf = int(fb_loc.n_facets)
            if (
                arr_b.ndim >= 1
                and arr_b.shape[0] == src_nf
                and src_nf != loc_nf
                and not (c_nbc.component is None and arr_b.shape == (u_comp,))
            ):
                sliced_blocks.append(arr_b[sel_j])
            else:
                sliced_blocks.append(v_b)
        if len(sliced_blocks) == 1:
            return sliced_blocks[0]
        return tuple(sliced_blocks)

    return ov


def assemble_distributed_interior_body_load(
    space: DistributedFunctionSpace,
    body_force: Any = None,
    *,
    quad_params: Any = None,
    vertices: jax.Array | None = None,
) -> jax.Array | tuple[jax.Array, ...]:
    """Assemble rank-local condensed bubble interior body load ``f_b``."""
    ls = space.local_space
    bf_loc = unwrap_subdomain_body_force(body_force, space)
    qp_loc = unwrap_subdomain_batch_pytree(quad_params, space)
    verts_loc = resolve_subdomain_vertices(vertices, space)
    if ls.n_elements == 0 or any(b.n_elements == 0 for b in ls.batches):
        z_t = _zero_inexact_touch((bf_loc, qp_loc, verts_loc))
        u_comp = ls.n_components
        if ls.n_elements == 0:
            empty_blocks = tuple(
                jnp.zeros((0, b.n_interior_bubbles * u_comp), dtype=jnp.float64) + z_t
                for b in ls.batches
            )
            return empty_blocks[0] if not ls.is_mixed else empty_blocks
    return assemble_interior_body_load(
        ls,
        body_force=bf_loc,
        quad_params=qp_loc,
        vertices=verts_loc,
    )


def assemble_distributed_external_load(
    space: DistributedFunctionSpace,
    body_force: Any = None,
    compiled_neumann_bcs: Sequence[CompiledDistributedNeumannBC] = (),
    *,
    quad_params: Any = None,
    vertices: jax.Array | None = None,
    neumann_values: Any = None,
) -> jax.Array:
    """Assemble volumetric body forces and partitioned Neumann loads into ``f_owned`` ``(n_owned,)``."""
    ls = space.local_space
    bf_loc = unwrap_subdomain_body_force(body_force, space)
    qp_loc = unwrap_subdomain_batch_pytree(quad_params, space)
    verts_loc = resolve_subdomain_vertices(vertices, space)

    f_ls = ls.zeros()
    if bf_loc is not None:
        if ls.n_elements == 0:
            f_ls = f_ls + _zero_inexact_touch((bf_loc, qp_loc, verts_loc))
        else:
            f_ls = f_ls + assemble_external_load(
                ls, body_force=bf_loc, quad_params=qp_loc, vertices=verts_loc
            )

    n_bcs = len(compiled_neumann_bcs)
    direct_owned: jax.Array | None = None
    if neumann_values is not None or n_bcs > 0:
        if neumann_values is None:
            per_bc_ov: list[Any] = [None] * n_bcs
        elif isinstance(neumann_values, Mapping):
            per_bc_ov = [None] * n_bcs
            for raw_k, v in neumann_values.items():
                idx = int(raw_k)
                if idx < 0 or idx >= n_bcs:
                    raise IndexError(
                        f"neumann_values key {idx} out of range for {n_bcs} Neumann BCs."
                    )
                per_bc_ov[idx] = v
        elif isinstance(neumann_values, (tuple, list)):
            if len(neumann_values) == n_bcs:
                per_bc_ov = list(neumann_values)
            elif n_bcs == 1:
                per_bc_ov = [neumann_values]
            else:
                arr_nv = jnp.asarray(neumann_values, dtype=jnp.float64)
                if arr_nv.ndim == 1 and arr_nv.shape[0] == space.n_owned:
                    direct_owned = arr_nv
                    per_bc_ov = []
                elif arr_nv.ndim == 1 and arr_nv.shape[0] == space.n_dofs_global:
                    direct_owned = space.scatter_from_global(arr_nv)
                    per_bc_ov = []
                else:
                    raise ValueError(
                        f"neumann_values sequence length {len(neumann_values)} incompatible with "
                        f"len(neumann_bcs)={n_bcs} and n_owned={space.n_owned}."
                    )
        else:
            if n_bcs == 1:
                if not callable(neumann_values):
                    arr_nv = jnp.asarray(neumann_values, dtype=jnp.float64)
                    if (
                        arr_nv.ndim == 1
                        and arr_nv.shape[0] == space.n_owned
                        and space.n_owned != space.n_components
                    ):
                        direct_owned = arr_nv
                        per_bc_ov = []
                    elif (
                        arr_nv.ndim == 1
                        and arr_nv.shape[0] == space.n_dofs_global
                        and space.n_dofs_global != space.n_components
                    ):
                        direct_owned = space.scatter_from_global(arr_nv)
                        per_bc_ov = []
                    else:
                        per_bc_ov = [neumann_values]
                else:
                    per_bc_ov = [neumann_values]
            else:
                arr_nv = jnp.asarray(neumann_values, dtype=jnp.float64)
                if arr_nv.ndim == 1 and arr_nv.shape[0] == space.n_owned:
                    direct_owned = arr_nv
                    per_bc_ov = []
                elif arr_nv.ndim == 1 and arr_nv.shape[0] == space.n_dofs_global:
                    direct_owned = space.scatter_from_global(arr_nv)
                    per_bc_ov = []
                else:
                    raise ValueError(
                        f"neumann_values of shape {arr_nv.shape} incompatible with "
                        f"len(neumann_bcs)={n_bcs} and n_owned={space.n_owned}."
                    )

        for c_nbc, ov in zip(compiled_neumann_bcs, per_bc_ov):
            ov_loc = _slice_dynamic_neumann_override(c_nbc, ov, space.n_components)
            f_ls = f_ls + assemble_external_load(
                ls,
                neumann_bcs=(c_nbc.local_bc,),
                vertices=verts_loc,
                neumann_values=(ov_loc,) if ov_loc is not None else None,
            )
            if (
                space.is_xfem
                and getattr(ls, "n_enr_dofs", 0) > 0
                and ls.mesh.topological_dim >= 2
                and c_nbc.kind == "boundary"
                and c_nbc.local_bc.facet_blocks
            ):
                from ..fem.bcs import _map_facets_to_parent_cells_batched
                from ..xfem.interface import _evaluate_xfem_on_boundary_facet

                val_eff = c_nbc.local_bc.value if ov_loc is None else ov_loc
                fblocks_n = c_nbc.local_bc.facet_blocks
                per_b_vals = _split_multi_block_neumann_value(
                    val_eff, len(fblocks_n), space.n_components, c_nbc.component
                )
                u_c = space.n_components
                for fb_n, vb_n in zip(fblocks_n, per_b_vals):
                    if fb_n.n_facets == 0 or fb_n.cell_type is None:
                        continue
                    with jax.ensure_compile_time_eval():
                        b_ids, p_cells, l_fidx = _map_facets_to_parent_cells_batched(
                            ls, fb_n.facets  # type: ignore[arg-type]
                        )
                    for f_i in range(fb_n.n_facets):
                        b_idx = int(b_ids[f_i])
                        row_e = int(p_cells[f_i])
                        batch_n = ls.batches[b_idx]
                        if not getattr(batch_n, "is_enriched", False):
                            continue
                        with jax.ensure_compile_time_eval():
                            x_q_np, dsW_np, _, phi_enr_np = _evaluate_xfem_on_boundary_facet(
                                ls, fb_n, f_i, b_idx, row_e, int(l_fidx[f_i])  # type: ignore[arg-type]
                            )
                        if phi_enr_np.shape[1] == 0:
                            continue
                        with jax.ensure_compile_time_eval():
                            x_q_j = jnp.asarray(x_q_np, dtype=jnp.float64)
                            dsW_j = jnp.asarray(dsW_np, dtype=jnp.float64)
                            phi_enr_j = jnp.asarray(phi_enr_np, dtype=jnp.float64)
                            n_std_ed = batch_n.n_std_shape_functions * u_c  # type: ignore[attr-defined]
                            enr_dofs_j = jnp.asarray(
                                batch_n.elem_dofs_np[row_e, n_std_ed:], dtype=jnp.int32
                            )
                        vals_j = _evaluate_bc_values_jax(
                            vb_n, x_q_j, u_c, c_nbc.component
                        )
                        if c_nbc.component is not None:
                            t_q = (
                                jnp.zeros((x_q_np.shape[0], u_c), dtype=jnp.float64)
                                .at[:, int(c_nbc.component)]
                                .set(vals_j.ravel())
                            )
                        else:
                            t_q = vals_j.reshape(x_q_np.shape[0], u_c)
                        f_enr_loc = jnp.einsum(
                            "qk,qu,q->ku", phi_enr_j, t_q, dsW_j
                        ).ravel()
                        f_ls = f_ls.at[enr_dofs_j].add(f_enr_loc)

    f_owned = space.accumulate_local_space_to_owned(f_ls)
    if direct_owned is not None:
        f_owned = f_owned + direct_owned
    return f_owned


def _normalize_subdomain_contrib_args(
    adapted_contributions: Sequence[ElementContribution],
    contrib_params: Sequence[Any] = (),
    contrib_states: Sequence[Any] = (),
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    n_c = len(adapted_contributions)
    if n_c == 0:
        return (), ()
    cp_tup = (
        tuple(c.default_params() for c in adapted_contributions)
        if len(contrib_params) == 0
        else tuple(
            c.default_params() if p is None else p
            for c, p in zip(adapted_contributions, contrib_params)
        )
    )
    cs_tup = (
        tuple(c.init_state() if c.is_stateful else None for c in adapted_contributions)
        if len(contrib_states) == 0
        else tuple(
            (c.init_state() if (c.is_stateful and s is None) else s)
            for c, s in zip(adapted_contributions, contrib_states)
        )
    )
    return cp_tup, cs_tup


def assemble_distributed_internal_residual(
    space: DistributedFunctionSpace,
    adapted_physics: PhysicsModel,
    u_owned: jax.Array,
    params: Any,
    *,
    state: Any = None,
    basis_params: Any = None,
    quad_params: Any = None,
    interior_body_load: jax.Array | tuple[jax.Array, ...] | None = None,
    adapted_contributions: Sequence[ElementContribution] = (),
    contrib_params: Sequence[Any] = (),
    contrib_states: Sequence[Any] = (),
    vertices: jax.Array | None = None,
) -> jax.Array:
    """Assemble internal weak-form residual ``R_int_owned(u_owned)`` of shape ``(space.n_owned,)``."""
    u_part = space.owned_to_part_local(u_owned)
    u_ls = space.part_local_to_space_dofs(u_part)
    p_loc = adapt_subdomain_params(adapted_physics, params, space)
    bp_loc = unwrap_subdomain_batch_pytree(basis_params, space)
    qp_loc = unwrap_subdomain_batch_pytree(quad_params, space)
    verts_loc = resolve_subdomain_vertices(vertices, space)

    if space.local_space.n_elements == 0:
        z_t = jnp.asarray(0.0, dtype=u_part.dtype) * jnp.sum(u_part) + _zero_inexact_touch(
            (p_loc, state, bp_loc, qp_loc, interior_body_load, verts_loc)
        )
        r_ls = space.local_space.zeros() + z_t
    else:
        r_ls = assemble_internal_residual(
            space.local_space,
            adapted_physics,
            u_ls,
            p_loc,
            state=state,
            basis_params=bp_loc,
            quad_params=qp_loc,
            interior_body_load=interior_body_load,
            vertices=verts_loc,
        )
    r_part = space.space_to_part_local_dofs(r_ls)

    if adapted_contributions:
        cp_tup, cs_tup = _normalize_subdomain_contrib_args(
            adapted_contributions, contrib_params, contrib_states
        )
        n_part = space.n_owned + space.n_halo
        for c, cp, cst in zip(adapted_contributions, cp_tup, cs_tup):
            r_part = r_part + c.assemble_residual(u_part, cp, cst, n_dofs=n_part)

    return space.accumulate_part_local_to_owned(r_part)


def assemble_distributed_residual(
    space: DistributedFunctionSpace,
    adapted_physics: PhysicsModel,
    u_owned: jax.Array,
    params: Any,
    *,
    external_load_owned: jax.Array | None = None,
    body_force: Any = None,
    compiled_neumann_bcs: Sequence[CompiledDistributedNeumannBC] = (),
    state: Any = None,
    basis_params: Any = None,
    quad_params: Any = None,
    interior_body_load: jax.Array | tuple[jax.Array, ...] | None = None,
    adapted_contributions: Sequence[ElementContribution] = (),
    contrib_params: Sequence[Any] = (),
    contrib_states: Sequence[Any] = (),
    vertices: jax.Array | None = None,
    neumann_values: Any = None,
) -> jax.Array:
    """Assemble full distributed residual ``R_owned = R_int_owned - f_ext_owned``."""
    f_b = (
        assemble_distributed_interior_body_load(
            space, body_force=body_force, quad_params=quad_params, vertices=vertices
        )
        if (
            interior_body_load is None
            and space.has_condensed_interior
            and body_force is not None
        )
        else interior_body_load
    )
    r_int = assemble_distributed_internal_residual(
        space,
        adapted_physics,
        u_owned,
        params,
        state=state,
        basis_params=basis_params,
        quad_params=quad_params,
        interior_body_load=f_b,
        adapted_contributions=adapted_contributions,
        contrib_params=contrib_params,
        contrib_states=contrib_states,
        vertices=vertices,
    )
    if external_load_owned is not None:
        return r_int - external_load_owned
    f_ext = assemble_distributed_external_load(
        space,
        body_force=body_force,
        compiled_neumann_bcs=compiled_neumann_bcs,
        quad_params=quad_params,
        vertices=vertices,
        neumann_values=neumann_values,
    )
    return r_int - f_ext


def build_subdomain_csr_plan(
    space: DistributedFunctionSpace,
    adapted_contributions: Sequence[ElementContribution] = (),
    *,
    include_overlap: bool = True,
) -> DistributedAssemblyPlan:
    """Build static :class:`DistributedAssemblyPlan` for bulk + adapted contribution element blocks."""
    dof_blocks = [
        *space.partition_dof_blocks(),
        *(c.elem_dofs_np for c in adapted_contributions),
    ]
    return build_distributed_assembly_plan(
        dof_blocks,
        space.dof_partition,
        space.comm,
        include_overlap=include_overlap,
    )


def assemble_distributed_element_stiffness_blocks(
    space: DistributedFunctionSpace,
    adapted_physics: PhysicsModel,
    u_owned: jax.Array | None,
    params: Any,
    *,
    state: Any = None,
    basis_params: Any = None,
    quad_params: Any = None,
    interior_body_load: jax.Array | tuple[jax.Array, ...] | None = None,
    adapted_contributions: Sequence[ElementContribution] = (),
    contrib_params: Sequence[Any] = (),
    contrib_states: Sequence[Any] = (),
    vertices: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """Assemble per-batch bulk + contribution element tangent stiffness blocks on GPU."""
    if u_owned is None:
        u_part = None
        u_ls = None
    else:
        u_part = space.owned_to_part_local(u_owned)
        u_ls = space.part_local_to_space_dofs(u_part)

    p_loc = adapt_subdomain_params(adapted_physics, params, space)
    bp_loc = unwrap_subdomain_batch_pytree(basis_params, space)
    qp_loc = unwrap_subdomain_batch_pytree(quad_params, space)
    verts_loc = resolve_subdomain_vertices(vertices, space)

    cp_tup, cs_tup = _normalize_subdomain_contrib_args(
        adapted_contributions, contrib_params, contrib_states
    )
    z_all = _zero_inexact_touch(
        (u_part, p_loc, state, bp_loc, qp_loc, interior_body_load, cp_tup, cs_tup, verts_loc)
    )
    ls = space.local_space
    if ls.n_elements == 0:
        u_comp = ls.n_components
        K_bulk = tuple(
            jnp.zeros(
                (
                    0,
                    b.n_assembled_local_shape_functions * u_comp,
                    b.n_assembled_local_shape_functions * u_comp,
                ),
                dtype=jnp.float64,
            )
            + z_all
            for b in ls.batches
        )
    else:
        raw_bulk = assemble_element_stiffness_blocks(
            ls,
            adapted_physics,
            u_ls,
            p_loc,
            state=state,
            basis_params=bp_loc,
            quad_params=qp_loc,
            interior_body_load=interior_body_load,
            vertices=verts_loc,
        )
        K_bulk = tuple(Kb + z_all.astype(Kb.dtype) for Kb in raw_bulk)
    if not adapted_contributions:
        return K_bulk

    K_contribs = tuple(
        c.assemble_element_stiffness(u_part, cp, cst) + z_all
        for c, cp, cst in zip(adapted_contributions, cp_tup, cs_tup)
    )
    return (*K_bulk, *K_contribs)


def assemble_distributed_tangent_csr(
    space: DistributedFunctionSpace,
    adapted_physics: PhysicsModel,
    u_owned: jax.Array | None,
    params: Any,
    csr_plan: DistributedAssemblyPlan,
    *,
    owned_constrained_mask: jax.Array | None = None,
    state: Any = None,
    basis_params: Any = None,
    quad_params: Any = None,
    interior_body_load: jax.Array | tuple[jax.Array, ...] | None = None,
    adapted_contributions: Sequence[ElementContribution] = (),
    contrib_params: Sequence[Any] = (),
    contrib_states: Sequence[Any] = (),
    vertices: jax.Array | None = None,
) -> DistributedCSRMatrix:
    """Assemble distributed tangent :class:`DistributedCSRMatrix` (with optional Dirichlet elimination)."""
    elem_blocks = assemble_distributed_element_stiffness_blocks(
        space,
        adapted_physics,
        u_owned,
        params,
        state=state,
        basis_params=basis_params,
        quad_params=quad_params,
        interior_body_load=interior_body_load,
        adapted_contributions=adapted_contributions,
        contrib_params=contrib_params,
        contrib_states=contrib_states,
        vertices=vertices,
    )
    return assemble_distributed_csr(
        elem_blocks,
        csr_plan,
        space.comm,
        owned_constrained_mask=owned_constrained_mask,
    )


def make_distributed_matrix_free_operator(
    space: DistributedFunctionSpace,
    adapted_physics: PhysicsModel,
    u_owned: jax.Array | None,
    params: Any,
    *,
    owned_constrained_mask: jax.Array | None = None,
    state: Any = None,
    basis_params: Any = None,
    quad_params: Any = None,
    interior_body_load: jax.Array | tuple[jax.Array, ...] | None = None,
    adapted_contributions: Sequence[ElementContribution] = (),
    contrib_params: Sequence[Any] = (),
    contrib_states: Sequence[Any] = (),
    vertices: jax.Array | None = None,
) -> DistributedMatrixFreeOperator:
    """Build a :class:`DistributedMatrixFreeOperator` with exact non-double-counted Dirichlet masking."""
    if u_owned is None:
        u_part_base = jnp.zeros((space.n_owned + space.n_halo,), dtype=jnp.float64)
        u_ls_base = None
    else:
        u_part_base = space.owned_to_part_local(u_owned)
        u_ls_base = space.part_local_to_space_dofs(u_part_base)

    p_loc = adapt_subdomain_params(adapted_physics, params, space)
    bp_loc = unwrap_subdomain_batch_pytree(basis_params, space)
    qp_loc = unwrap_subdomain_batch_pytree(quad_params, space)
    verts_loc = resolve_subdomain_vertices(vertices, space)

    if space.local_space.n_elements == 0:
        z_t = _zero_inexact_touch(
            (u_part_base, p_loc, state, bp_loc, qp_loc, interior_body_load, verts_loc)
        )

        def raw_ls_mv(v_ls: jax.Array) -> jax.Array:
            return jnp.zeros_like(v_ls) + jnp.asarray(0.0, dtype=v_ls.dtype) * v_ls + z_t.astype(v_ls.dtype)
    else:
        raw_ls_mv = make_matrix_free_operator(
            space.local_space,
            adapted_physics,
            u_ls_base,
            p_loc,
            None,
            state=state,
            basis_params=bp_loc,
            quad_params=qp_loc,
            interior_body_load=interior_body_load,
            vertices=verts_loc,
        )
    cp_tup, cs_tup = _normalize_subdomain_contrib_args(
        adapted_contributions, contrib_params, contrib_states
    )
    n_part = space.n_owned + space.n_halo
    n_owned = space.n_owned

    def _unmasked_part_mv(v_part: jax.Array) -> jax.Array:
        v_ls = space.part_local_to_space_dofs(v_part)
        y_ls = raw_ls_mv(v_ls)
        y_part = space.space_to_part_local_dofs(y_ls)
        for c, cp, cst in zip(adapted_contributions, cp_tup, cs_tup):
            _, dy_c = jax.jvp(
                lambda up_, _c=c, _cp=cp, _cst=cst: _c.assemble_residual(
                    up_, _cp, _cst, n_dofs=n_part
                ),
                (u_part_base,),
                (v_part,),
            )
            y_part = y_part + dy_c
        return y_part

    if owned_constrained_mask is None:
        local_mv = _unmasked_part_mv
    else:
        own_m = jnp.asarray(owned_constrained_mask, dtype=jnp.bool_)
        halo_m = halo_exchange_forward(
            own_m.astype(jnp.int32), space.dof_partition.halo_plan, space.comm
        ).astype(jnp.bool_)
        part_m = jnp.concatenate([own_m, halo_m], axis=0)

        def local_mv(v_part: jax.Array) -> jax.Array:
            zero = jnp.asarray(0.0, dtype=v_part.dtype)
            v_free = jnp.where(part_m, zero, v_part)
            y_raw = _unmasked_part_mv(v_free)
            y_zeroed = jnp.where(part_m, zero, y_raw)
            if n_owned == 0:
                return y_zeroed
            y_own = jnp.where(own_m, v_part[:n_owned], y_zeroed[:n_owned])
            return jnp.concatenate([y_own, y_zeroed[n_owned:]], axis=0)

    return DistributedMatrixFreeOperator(
        local_matvec=local_mv,
        partition=space.dof_partition,
        comm=space.comm,
    )


def _accumulate_part_contrib_nodal_blocks(
    blocks_part: jax.Array,
    contrib: ElementContribution,
    K_c: jax.Array,
    n_nodes_part: int,
    u_comp: int,
) -> jax.Array:
    edofs_np = np.asarray(contrib.elem_dofs_np, dtype=np.int64)
    n_ec, n_edofs_c = edofs_np.shape
    if n_ec == 0 or n_edofs_c == 0:
        return blocks_part
    max_dof = n_nodes_part * u_comp
    valid = (edofs_np >= 0) & (edofs_np < max_dof)
    node_ids = np.where(valid, edofs_np // u_comp, -1)
    comp_ids = np.where(valid, edofs_np % u_comp, 0)
    same_mask = (
        valid[:, :, None]
        & valid[:, None, :]
        & (node_ids[:, :, None] == node_ids[:, None, :])
    )
    e_idx, a_idx, b_idx = np.nonzero(same_mask)
    if e_idx.size == 0:
        return blocks_part
    with jax.ensure_compile_time_eval():
        tgt_n = jnp.asarray(node_ids[e_idx, a_idx], dtype=jnp.int32)
        tgt_r = jnp.asarray(comp_ids[e_idx, a_idx], dtype=jnp.int32)
        tgt_c = jnp.asarray(comp_ids[e_idx, b_idx], dtype=jnp.int32)
        ei_j = jnp.asarray(e_idx, dtype=jnp.int32)
        ai_j = jnp.asarray(a_idx, dtype=jnp.int32)
        bi_j = jnp.asarray(b_idx, dtype=jnp.int32)
    return blocks_part.at[tgt_n, tgt_r, tgt_c].add(K_c[ei_j, ai_j, bi_j])


def assemble_distributed_diag_and_nodal_blocks(
    space: DistributedFunctionSpace,
    adapted_physics: PhysicsModel,
    u_owned: jax.Array | None,
    params: Any,
    *,
    owned_constrained_mask: jax.Array | None = None,
    state: Any = None,
    basis_params: Any = None,
    quad_params: Any = None,
    interior_body_load: jax.Array | tuple[jax.Array, ...] | None = None,
    adapted_contributions: Sequence[ElementContribution] = (),
    contrib_params: Sequence[Any] = (),
    contrib_states: Sequence[Any] = (),
    vertices: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array | None]:
    """Assemble exact owned diagonal ``(n_owned,)`` and optional ``(n_owned // U, U, U)`` nodal blocks."""
    u_comp = space.n_components
    n_part = space.n_owned + space.n_halo

    if space.can_assemble_nodal_blocks:
        if u_owned is None:
            u_part = None
            u_ls = None
        else:
            u_part = space.owned_to_part_local(u_owned)
            u_ls = space.part_local_to_space_dofs(u_part)
        p_loc = adapt_subdomain_params(adapted_physics, params, space)
        qp_loc = unwrap_subdomain_batch_pytree(quad_params, space)
        verts_loc = resolve_subdomain_vertices(vertices, space)

        if space.local_space.n_elements == 0:
            z_t = _zero_inexact_touch((u_part, p_loc, state, qp_loc, verts_loc))
            ls_blocks = (
                jnp.zeros(
                    (space.local_space.n_nodes, u_comp, u_comp), dtype=jnp.float64
                )
                + z_t
            )
        else:
            ls_blocks = assemble_nodal_diagonal_blocks(
                space.local_space,
                adapted_physics,
                u_ls,
                p_loc,
                constrained_mask=None,
                state=state,
                quad_params=qp_loc,
                vertices=verts_loc,
            )  # (V_loc, U, U)

        n_nodes_part = n_part // u_comp
        n_alg_nodes = n_nodes_part - space.local_space.n_nodes
        if n_alg_nodes > 0:
            blocks_part = jnp.concatenate(
                [
                    ls_blocks,
                    jnp.zeros((n_alg_nodes, u_comp, u_comp), dtype=ls_blocks.dtype),
                ],
                axis=0,
            )
        else:
            blocks_part = ls_blocks

        if adapted_contributions:
            cp_tup, cs_tup = _normalize_subdomain_contrib_args(
                adapted_contributions, contrib_params, contrib_states
            )
            for c, cp, cst in zip(adapted_contributions, cp_tup, cs_tup):
                K_c = c.assemble_element_stiffness(u_part, cp, cst)
                blocks_part = _accumulate_part_contrib_nodal_blocks(
                    blocks_part, c, K_c, n_nodes_part, u_comp
                )

        # Accumulate halo nodal (U, U) blocks onto owner ranks via dof_partition.halo_plan
        cols_owned = [
            space.accumulate_part_local_to_owned(
                blocks_part[:, :, col_b].reshape(n_part)
            )
            for col_b in range(u_comp)
        ]
        n_owned_nodes = space.n_owned // u_comp
        owned_blocks = jnp.stack(cols_owned, axis=-1).reshape(
            n_owned_nodes, u_comp, u_comp
        )

        if owned_constrained_mask is not None and n_owned_nodes > 0:
            m_2d = jnp.asarray(owned_constrained_mask, dtype=jnp.bool_).reshape(
                n_owned_nodes, u_comp
            )
            keep = ~(m_2d[:, :, None] | m_2d[:, None, :])
            owned_blocks = jnp.where(keep, owned_blocks, 0.0)
            eye_b = jnp.eye(u_comp, dtype=jnp.bool_)[None, :, :]
            owned_blocks = jnp.where(m_2d[:, :, None] & eye_b, 1.0, owned_blocks)

        diag_owned = jnp.diagonal(owned_blocks, axis1=1, axis2=2).ravel()
        return diag_owned, (owned_blocks if u_comp > 1 else None)

    # General Petrov-Galerkin / uncondensed bubble path: extract element diagonals & reverse-halo-add
    K_blocks = assemble_distributed_element_stiffness_blocks(
        space,
        adapted_physics,
        u_owned,
        params,
        state=state,
        basis_params=basis_params,
        quad_params=quad_params,
        interior_body_load=interior_body_load,
        adapted_contributions=adapted_contributions,
        contrib_params=contrib_params,
        contrib_states=contrib_states,
        vertices=vertices,
    )
    dof_blocks = [
        *space.partition_dof_blocks(),
        *(c.elem_dofs_np for c in adapted_contributions),
    ]
    diag_part = jnp.zeros((n_part,), dtype=jnp.float64)
    for edofs_np, K_e in zip(dof_blocks, K_blocks):
        if edofs_np.size == 0:
            continue
        with jax.ensure_compile_time_eval():
            edofs_j = jnp.asarray(edofs_np, dtype=jnp.int32)
        diag_part = diag_part.at[edofs_j].add(jnp.diagonal(K_e, axis1=1, axis2=2))

    diag_owned = space.accumulate_part_local_to_owned(diag_part)
    if owned_constrained_mask is not None:
        diag_owned = jnp.where(
            jnp.asarray(owned_constrained_mask, dtype=jnp.bool_), 1.0, diag_owned
        )
    return diag_owned, None


def recover_distributed_condensed_interior_dofs(
    space: DistributedFunctionSpace,
    adapted_physics: PhysicsModel,
    u_owned: jax.Array,
    params: Any,
    *,
    u_local_space: jax.Array | None = None,
    basis_params: Any = None,
    quad_params: Any = None,
    body_force: Any = None,
    interior_body_load: jax.Array | tuple[jax.Array, ...] | None = None,
    state: Any = None,
    vertices: jax.Array | None = None,
) -> jax.Array | tuple[jax.Array | None, ...] | None:
    """Recover rank-local condensed interior bubble DOFs when ``condense_interior=True``."""
    if not space.has_condensed_interior:
        return None
    u_ls = space.owned_to_local_space(u_owned) if u_local_space is None else u_local_space
    ls = space.local_space
    if not ls.has_condensed_interior:
        return None
    p_loc = adapt_subdomain_params(adapted_physics, params, space)
    bp_loc = unwrap_subdomain_batch_pytree(basis_params, space)
    qp_loc = unwrap_subdomain_batch_pytree(quad_params, space)
    bf_loc = unwrap_subdomain_body_force(body_force, space)
    verts_loc = resolve_subdomain_vertices(vertices, space)
    if ls.n_elements == 0:
        z_t = jnp.asarray(0.0, dtype=u_ls.dtype) * jnp.sum(u_ls) + _zero_inexact_touch(
            (p_loc, bp_loc, qp_loc, bf_loc, interior_body_load, state, verts_loc)
        )
        u_comp = ls.n_components
        rec = tuple(
            (
                jnp.zeros((0, b.n_interior_bubbles, u_comp), dtype=jnp.float64) + z_t
                if b.has_condensed_interior
                else None
            )
            for b in ls.batches
        )
        return rec[0] if not ls.is_mixed else rec
    return recover_condensed_interior_dofs(
        ls,
        adapted_physics,
        u_ls,
        p_loc,
        basis_params=bp_loc,
        quad_params=qp_loc,
        body_force=bf_loc,
        interior_body_load=interior_body_load,
        state=state,
        vertices=verts_loc,
    )


__all__ = [
    "CompiledDistributedDirichletBC",
    "CompiledDistributedNeumannBC",
    "DistributedConstraintPlan",
    "SubdomainCohesiveContribution",
    "SubdomainElementKernelPhysics",
    "SubdomainGenericContribution",
    "SubdomainHeterogeneousPhysics",
    "SubdomainRegionPhysics",
    "SubdomainXFEMCohesiveContribution",
    "SubdomainXFEMInterfaceContribution",
    "adapt_contributions_for_subdomain",
    "adapt_physics_for_subdomain",
    "adapt_subdomain_params",
    "assemble_distributed_diag_and_nodal_blocks",
    "assemble_distributed_element_stiffness_blocks",
    "assemble_distributed_external_load",
    "assemble_distributed_interior_body_load",
    "assemble_distributed_internal_residual",
    "assemble_distributed_residual",
    "assemble_distributed_tangent_csr",
    "build_subdomain_csr_plan",
    "collect_contribution_extra_halo_vertices",
    "compile_distributed_dirichlet_bcs",
    "compile_distributed_dirichlet_values_jax",
    "compile_distributed_neumann_bcs",
    "init_subdomain_physics_state",
    "make_distributed_matrix_free_operator",
    "recover_distributed_condensed_interior_dofs",
    "resolve_subdomain_vertices",
    "unwrap_subdomain_batch_pytree",
    "unwrap_subdomain_body_force",
    "update_subdomain_quadrature_state",
]
