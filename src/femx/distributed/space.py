"""Distributed finite element function space wrapping rank-local ``FunctionSpace`` and ``DistributedPartition``."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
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

from ..fem.space import ElementBatch, FunctionSpace
from ..mesh.mesh import CellBlock
from ..reference.basis import TrialBasis
from ..reference.elements import CellType, ReferenceElement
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

        self._local_space = FunctionSpace(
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
        )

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
                subdomain.active_global_block_indices, self._local_space.batches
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
            self._n_nodal_global_dofs + self._n_interior_global_dofs
        )
        self._global_has_condensed_interior: bool = g_has_cond
        self._global_has_solution_dependent_basis: bool = g_has_sol_dep
        self._global_has_learned_basis: bool = g_has_learned_b
        self._global_has_learned_quadrature: bool = g_has_learned_q

        # Build canonical global DOF IDs for owned_nodal, halo_nodal, and owned_bubbles.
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

        # Canonical global DOF IDs of local_space DOFs [0 .. n_local_dofs)
        self._local_space_global_dof_ids: np.ndarray = np.concatenate(
            [owned_nodal_gids, halo_nodal_gids, owned_bubble_gids]
        ).astype(np.int32)

        owned_global_ids = np.concatenate(
            [owned_nodal_gids, owned_bubble_gids]
        ).astype(np.int32)
        self._owned_global_ids_np: np.ndarray = owned_global_ids
        self._geom_halo_global_ids_np: np.ndarray = halo_nodal_gids

        # Build global DOF owner lookup across ranks to discover algebraic peer-coupled halo DOFs.
        all_owned_gids = _allgather_pyobj(comm, owned_global_ids)
        global_dof_owner = np.full((self._n_dofs_global,), -1, dtype=np.int32)
        for r_i, og_r in enumerate(all_owned_gids):
            if og_r.size > 0:
                global_dof_owner[og_r] = r_i
        self._global_dof_owner: np.ndarray = global_dof_owner

        bulk_global_blocks = [
            self._local_space_global_dof_ids[batch.elem_dofs_np]
            for batch in self._local_space.batches
        ]
        peer_coupled_gids = _collect_peer_coupled_halo_dofs(
            comm, global_dof_owner, bulk_global_blocks
        )
        if peer_coupled_gids.size > 0:
            already_present = np.concatenate([owned_global_ids, halo_nodal_gids])
            alg_halo_gids = peer_coupled_gids[
                ~np.isin(peer_coupled_gids, already_present)
            ]
        else:
            alg_halo_gids = np.empty((0,), dtype=np.int32)

        self._alg_halo_global_ids_np: np.ndarray = alg_halo_gids
        self._n_alg_halo_dofs: int = int(alg_halo_gids.shape[0])

        full_halo_global_ids = np.concatenate(
            [halo_nodal_gids, alg_halo_gids]
        ).astype(np.int32)

        self._dof_partition = DistributedPartition.from_global_ids(
            owned_global_ids, full_halo_global_ids, self._n_dofs_global, comm
        )

        # Bijective index maps on the local_space prefix (length n_on + n_hn + n_ob):
        #   local_space layout:    [owned_nodal (n_on), halo_nodal (n_hn), owned_bubbles (n_ob)]
        #   dof_partition prefix:  [owned_nodal (n_on), owned_bubbles (n_ob), halo_nodal (n_hn)]
        #   (followed by _n_alg_halo_dofs algebraic-only off-rank column DOFs in dof_partition)
        part_to_ls_np = np.concatenate(
            [
                np.arange(0, n_on, dtype=np.int32),
                np.arange(n_on + n_hn, n_on + n_hn + n_ob, dtype=np.int32),
                np.arange(n_on, n_on + n_hn, dtype=np.int32),
            ]
        ).astype(np.int32)
        ls_to_part_np = np.concatenate(
            [
                np.arange(0, n_on, dtype=np.int32),
                np.arange(n_on + n_ob, n_on + n_ob + n_hn, dtype=np.int32),
                np.arange(n_on, n_on + n_ob, dtype=np.int32),
            ]
        ).astype(np.int32)

        self._part_to_local_space_dofs_np: np.ndarray = part_to_ls_np
        self._local_space_to_part_dofs_np: np.ndarray = ls_to_part_np
        with jax.ensure_compile_time_eval():
            self._part_to_local_space_dofs: jax.Array = jnp.asarray(
                part_to_ls_np, dtype=jnp.int32
            )
            self._local_space_to_part_dofs: jax.Array = jnp.asarray(
                ls_to_part_np, dtype=jnp.int32
            )

        self._vertex_partition: DistributedPartition | None = None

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
    def batches(self) -> tuple[ElementBatch, ...]:
        return self._local_space.batches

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
        """Map ``[owned_nodal, owned_bubbles, halo_nodal, alg_halo...]`` -> ``local_space`` DOFs."""
        if not self.has_uncondensed_bubbles:
            return u_part_local[: self.n_local_dofs]
        return u_part_local[self._local_space_to_part_dofs]

    def space_to_part_local_dofs(self, r_local_space: jax.Array) -> jax.Array:
        """Map ``local_space`` DOFs -> ``[owned_nodal, owned_bubbles, halo_nodal, alg_halo...]``."""
        r_prefix = (
            r_local_space
            if not self.has_uncondensed_bubbles
            else r_local_space[self._part_to_local_space_dofs]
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
        send_buf = x_arr[plan.send_indices]
        anc_dtype = x_arr.dtype if jnp.issubdtype(x_arr.dtype, jnp.inexact) else jnp.float32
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
            comm=self._comm,
        )
        u_halo = recv_buf if plan.recv_perm is None else recv_buf[plan.recv_perm]
        u_part = jnp.concatenate([x_arr, u_halo], axis=0)
        if jnp.issubdtype(x_arr.dtype, jnp.inexact):
            u_part = u_part + out_anc.astype(x_arr.dtype)
        return u_part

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
