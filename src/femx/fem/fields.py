"""Derived-quantity field container with multi-batch cell averaging, nodal L2 projection, and L2 error."""

from __future__ import annotations

import math
from typing import Any, Callable, Literal, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jetsci.jax_linear import JacobiPreconditioner, solve_cg

from .space import FunctionSpace


def _in_jax_trace() -> bool:
    return isinstance(jnp.zeros((), dtype=jnp.float32), jax.core.Tracer)


def _has_batch_global_cell_indices(space: FunctionSpace) -> bool:
    return any(hasattr(b, "global_cell_indices") for b in space.batches)


def _batch_cells_in_region(
    space: FunctionSpace, region: str | int
) -> tuple[np.ndarray, ...]:
    """Return per-batch local ``int32`` indices of elements belonging to ``region``."""
    if not _has_batch_global_cell_indices(space):
        return space.mesh.block_cells_in_region(region)
    if space.mesh.cell_tags is None:
        raise ValueError("Mesh has no cell_tags.")
    tag = space.mesh.resolve_region_tag(region)
    tags_all = np.asarray(space.mesh.cell_tags, dtype=np.int32)
    return tuple(
        np.flatnonzero(
            tags_all[np.asarray(b.global_cell_indices, dtype=np.int64)] == tag
        ).astype(np.int32)
        for b in space.batches
    )


def _split_global_elem_indices(
    space: FunctionSpace, elem_indices: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Split global element indices into per-batch local ``int32`` index arrays."""
    idx = np.asarray(elem_indices, dtype=np.int32).ravel()
    if _has_batch_global_cell_indices(space):
        idx_set = set(int(v) for v in idx.tolist())
        out_xfem: list[np.ndarray] = []
        for b in space.batches:
            g_b = np.asarray(b.global_cell_indices, dtype=np.int32)
            sel = np.asarray(
                [loc_i for loc_i, g_val in enumerate(g_b.tolist()) if g_val in idx_set],
                dtype=np.int32,
            )
            out_xfem.append(sel)
        return tuple(out_xfem)
    offsets = space.mesh.block_offsets
    out: list[np.ndarray] = []
    for s, e in zip(offsets[:-1], offsets[1:]):
        sel = idx[(idx >= s) & (idx < e)] - s
        out.append(sel.astype(np.int32))
    return tuple(out)


def _get_lumped_project_fn(
    space: FunctionSpace,
) -> Callable[[tuple[jax.Array, ...], tuple[jax.Array, ...]], jax.Array]:
    in_trace = _in_jax_trace()
    cache = space._projection_cache
    if not in_trace:
        fn = cache.get("lumped_l2")
        if fn is not None:
            return fn

    with jax.ensure_compile_time_eval():
        phis = tuple(b.geometry.phi for b in space.batches)
        cells_list = tuple(b.cells for b in space.batches)
        n_nodes = space.n_nodes

    def _project_lumped(
        q_flats: tuple[jax.Array, ...], JxWs: tuple[jax.Array, ...]
    ) -> jax.Array:
        k_comp = q_flats[0].shape[2]
        rhs = jnp.zeros((n_nodes, k_comp), dtype=jnp.float64)
        m_lump = jnp.zeros((n_nodes,), dtype=jnp.float64)
        for phi_b, cells_b, q_b, jxw_b in zip(phis, cells_list, q_flats, JxWs):
            if q_b.shape[0] == 0:
                continue
            if phi_b.ndim == 2:
                rhs_e = jnp.einsum("qn,eqk,eq->enk", phi_b, q_b, jxw_b)
                m_e = jnp.einsum("qn,eq->en", phi_b, jxw_b)
            else:
                rhs_e = jnp.einsum("eqn,eqk,eq->enk", phi_b, q_b, jxw_b)
                m_e = jnp.einsum("eqn,eq->en", phi_b, jxw_b)
            rhs = rhs.at[cells_b].add(rhs_e)
            m_lump = m_lump.at[cells_b].add(m_e)
        m_safe = jnp.where(m_lump != 0.0, m_lump, 1.0)
        return rhs / m_safe[:, None]

    if in_trace:
        return _project_lumped

    jitted = jax.jit(_project_lumped)
    cache["lumped_l2"] = jitted
    return jitted


def _get_consistent_project_fn(
    space: FunctionSpace,
) -> Callable[[tuple[jax.Array, ...], tuple[jax.Array, ...]], jax.Array]:
    in_trace = _in_jax_trace()
    cache = space._projection_cache
    if not in_trace:
        fn = cache.get("consistent_l2")
        if fn is not None:
            return fn

    with jax.ensure_compile_time_eval():
        phis = tuple(b.geometry.phi for b in space.batches)
        cells_list = tuple(b.cells for b in space.batches)
        n_nodes = space.n_nodes

    def _project_consistent(
        q_flats: tuple[jax.Array, ...], JxWs: tuple[jax.Array, ...]
    ) -> jax.Array:
        k_comp = q_flats[0].shape[2]
        rhs = jnp.zeros((n_nodes, k_comp), dtype=jnp.float64)
        diag = jnp.zeros((n_nodes,), dtype=jnp.float64)
        M_e_list: list[jax.Array] = []
        for phi_b, cells_b, q_b, jxw_b in zip(phis, cells_list, q_flats, JxWs):
            if q_b.shape[0] == 0:
                n_loc = int(phi_b.shape[-1])
                M_e_list.append(jnp.empty((0, n_loc, n_loc), dtype=jnp.float64))
                continue
            if phi_b.ndim == 2:
                rhs_e = jnp.einsum("qn,eqk,eq->enk", phi_b, q_b, jxw_b)
                M_e_b = jnp.einsum("qn,qm,eq->enm", phi_b, phi_b, jxw_b)
            else:
                rhs_e = jnp.einsum("eqn,eqk,eq->enk", phi_b, q_b, jxw_b)
                M_e_b = jnp.einsum("eqn,eqm,eq->enm", phi_b, phi_b, jxw_b)
            rhs = rhs.at[cells_b].add(rhs_e)
            diag_e = jnp.diagonal(M_e_b, axis1=1, axis2=2)
            diag = diag.at[cells_b].add(diag_e)
            M_e_list.append(M_e_b)

        M_e_tuple = tuple(M_e_list)
        unused_mask = diag <= 0.0
        diag_safe = jnp.where(unused_mask, 1.0, diag)
        prec = JacobiPreconditioner.from_diagonal(jax.lax.stop_gradient(diag_safe))

        def _mass_matvec(v: jax.Array) -> jax.Array:
            y = jnp.zeros((n_nodes,), dtype=v.dtype)
            for M_e_b, cells_b in zip(M_e_tuple, cells_list):
                if cells_b.shape[0] == 0:
                    continue
                y_e = jnp.einsum("enm,em->en", M_e_b, v[cells_b])
                y = y.at[cells_b].add(y_e)
            return jnp.where(unused_mask, v, y)

        def _solve_one_comp(b_col: jax.Array) -> jax.Array:
            x_col, _ = solve_cg(
                _mass_matvec,
                b_col,
                M=prec,
                rtol=1e-14,
                atol=1e-16,
                max_iter=500,
                preconditioner_name="jacobi",
            )
            return x_col

        return jax.vmap(_solve_one_comp, in_axes=1, out_axes=1)(rhs)

    if in_trace:
        return _project_consistent

    jitted = jax.jit(_project_consistent)
    cache["consistent_l2"] = jitted
    return jitted


def _get_subset_project_fn(
    space: FunctionSpace,
    block_local_indices: tuple[np.ndarray, ...],
    method: Literal["lumped_l2", "consistent_l2"],
    cache_key: Any = None,
) -> Callable[[tuple[jax.Array, ...], tuple[jax.Array, ...]], jax.Array]:
    """Build (and optionally cache) a multi-batch L2 projector restricted to ``block_local_indices``."""
    in_trace = _in_jax_trace()
    use_lumped = method == "lumped_l2" and space.has_positive_lumped_mass
    eff_method = "lumped_l2" if use_lumped else "consistent_l2"
    full_key = ("subset", eff_method, cache_key) if cache_key is not None else None
    if not in_trace and full_key is not None and full_key in space._projection_cache:
        return space._projection_cache[full_key]

    n_nodes = space.n_nodes
    active_node_parts: list[np.ndarray] = []
    for batch, loc_idx in zip(space.batches, block_local_indices):
        if loc_idx.size > 0:
            active_node_parts.append(batch.cells_np[loc_idx].ravel())

    if not active_node_parts:
        def _empty_proj(
            q_flats: tuple[jax.Array, ...], JxWs: tuple[jax.Array, ...]
        ) -> jax.Array:
            k_comp = q_flats[0].shape[2]
            return jnp.full((n_nodes, k_comp), jnp.nan, dtype=jnp.float64)

        return _empty_proj

    uniq_nodes_np = np.unique(np.concatenate(active_node_parts)).astype(np.int32)
    n_local = int(uniq_nodes_np.shape[0])

    with jax.ensure_compile_time_eval():
        uniq_nodes = jnp.asarray(uniq_nodes_np, dtype=jnp.int32)
        active_specs: list[tuple[int, jax.Array, jax.Array]] = []
        for b_idx, (batch, loc_idx) in enumerate(
            zip(space.batches, block_local_indices)
        ):
            if loc_idx.size == 0:
                continue
            cells_r_np = batch.cells_np[loc_idx]
            local_cells_r = jnp.asarray(
                np.searchsorted(uniq_nodes_np, cells_r_np), dtype=jnp.int32
            )
            loc_idx_jax = jnp.asarray(loc_idx, dtype=jnp.int32)
            phi_r = (
                batch.geometry.phi
                if batch.geometry.phi.ndim == 2
                else batch.geometry.phi[loc_idx_jax]
            )
            active_specs.append((b_idx, local_cells_r, phi_r))

    if use_lumped:
        def _project_sub_lumped(
            q_flats_r: tuple[jax.Array, ...], JxWs_r: tuple[jax.Array, ...]
        ) -> jax.Array:
            k_comp = q_flats_r[0].shape[2]
            rhs_r = jnp.zeros((n_local, k_comp), dtype=jnp.float64)
            m_lump_r = jnp.zeros((n_local,), dtype=jnp.float64)
            for b_idx, local_cells_r, phi_r in active_specs:
                q_r = q_flats_r[b_idx]
                w_r = JxWs_r[b_idx]
                if phi_r.ndim == 2:
                    rhs_e = jnp.einsum("qn,eqk,eq->enk", phi_r, q_r, w_r)
                    m_e = jnp.einsum("qn,eq->en", phi_r, w_r)
                else:
                    rhs_e = jnp.einsum("eqn,eqk,eq->enk", phi_r, q_r, w_r)
                    m_e = jnp.einsum("eqn,eq->en", phi_r, w_r)
                rhs_r = rhs_r.at[local_cells_r].add(rhs_e)
                m_lump_r = m_lump_r.at[local_cells_r].add(m_e)
            m_lump_safe = jnp.where(m_lump_r != 0.0, m_lump_r, 1.0)
            vals_r = rhs_r / m_lump_safe[:, None]
            out = jnp.full((n_nodes, k_comp), jnp.nan, dtype=jnp.float64)
            return out.at[uniq_nodes].set(vals_r)

        if in_trace:
            return _project_sub_lumped
        jitted = jax.jit(_project_sub_lumped)
        if full_key is not None:
            space._projection_cache[full_key] = jitted
        return jitted

    def _project_sub_consistent(
        q_flats_r: tuple[jax.Array, ...], JxWs_r: tuple[jax.Array, ...]
    ) -> jax.Array:
        k_comp = q_flats_r[0].shape[2]
        rhs_r = jnp.zeros((n_local, k_comp), dtype=jnp.float64)
        diag_r = jnp.zeros((n_local,), dtype=jnp.float64)
        M_e_specs: list[tuple[jax.Array, jax.Array]] = []
        for b_idx, local_cells_r, phi_r in active_specs:
            q_r = q_flats_r[b_idx]
            w_r = JxWs_r[b_idx]
            if phi_r.ndim == 2:
                rhs_e = jnp.einsum("qn,eqk,eq->enk", phi_r, q_r, w_r)
                M_e_r = jnp.einsum("qn,qm,eq->enm", phi_r, phi_r, w_r)
            else:
                rhs_e = jnp.einsum("eqn,eqk,eq->enk", phi_r, q_r, w_r)
                M_e_r = jnp.einsum("eqn,eqm,eq->enm", phi_r, phi_r, w_r)
            rhs_r = rhs_r.at[local_cells_r].add(rhs_e)
            diag_e_r = jnp.diagonal(M_e_r, axis1=1, axis2=2)
            diag_r = diag_r.at[local_cells_r].add(diag_e_r)
            M_e_specs.append((M_e_r, local_cells_r))

        unused_mask_r = diag_r <= 0.0
        diag_r_safe = jnp.where(unused_mask_r, 1.0, diag_r)
        prec_r = JacobiPreconditioner.from_diagonal(jax.lax.stop_gradient(diag_r_safe))

        def _mass_matvec_r(v: jax.Array) -> jax.Array:
            y = jnp.zeros((n_local,), dtype=v.dtype)
            for M_e_r, local_cells_r in M_e_specs:
                y_e = jnp.einsum("enm,em->en", M_e_r, v[local_cells_r])
                y = y.at[local_cells_r].add(y_e)
            return jnp.where(unused_mask_r, v, y)

        def _solve_one_comp_r(b_col: jax.Array) -> jax.Array:
            x_col, _ = solve_cg(
                _mass_matvec_r,
                b_col,
                M=prec_r,
                rtol=1e-14,
                atol=1e-16,
                max_iter=500,
                preconditioner_name="jacobi",
            )
            return x_col

        vals_r = jax.vmap(_solve_one_comp_r, in_axes=1, out_axes=1)(rhs_r)
        out = jnp.full((n_nodes, k_comp), jnp.nan, dtype=jnp.float64)
        return out.at[uniq_nodes].set(vals_r)

    if in_trace:
        return _project_sub_consistent
    jitted = jax.jit(_project_sub_consistent)
    if full_key is not None:
        space._projection_cache[full_key] = jitted
    return jitted


class FieldOutput:
    """Quadrature-point derived field supporting single-shape and mixed-grid meshes.

    Can be constructed either with legacy single-block arrays::

        FieldOutput(name, quadrature_values, quadrature_coords, JxW, space, element_indices=None)

    or with per-batch tuples for mixed-grid spaces::

        FieldOutput(
            name=name,
            space=space,
            block_values=(vals_0, vals_1),
            block_coords=(coords_0, coords_1),
            block_JxW=(jxw_0, jxw_1),
            block_element_indices=...,
        )
    """

    def __init__(
        self,
        name: str,
        quadrature_values: jax.Array | None = None,
        quadrature_coords: jax.Array | None = None,
        JxW: jax.Array | None = None,
        space: FunctionSpace | None = None,
        element_indices: np.ndarray | None = None,
        *,
        block_values: Sequence[jax.Array] | None = None,
        block_coords: Sequence[jax.Array] | None = None,
        block_JxW: Sequence[jax.Array] | None = None,
        block_element_indices: Sequence[np.ndarray | None] | None = None,
    ) -> None:
        if space is None:
            raise ValueError("FieldOutput requires a FunctionSpace.")

        n_batches = len(space.batches)

        if block_values is not None:
            if quadrature_values is not None or quadrature_coords is not None or JxW is not None:
                raise ValueError(
                    "Pass either (quadrature_values, quadrature_coords, JxW) or "
                    "(block_values, block_coords, block_JxW), not both."
                )
            if block_coords is None or block_JxW is None:
                raise ValueError(
                    "block_coords and block_JxW must be provided alongside block_values."
                )
            b_vals = tuple(block_values)
            b_coords = tuple(block_coords)
            b_jxw = tuple(block_JxW)
            if not (len(b_vals) == len(b_coords) == len(b_jxw) == n_batches):
                raise ValueError(
                    f"Expected {n_batches} blocks matching space.batches, got "
                    f"({len(b_vals)}, {len(b_coords)}, {len(b_jxw)})."
                )
        else:
            if quadrature_values is None or quadrature_coords is None or JxW is None:
                raise ValueError(
                    "FieldOutput requires (quadrature_values, quadrature_coords, JxW) "
                    "or (block_values, block_coords, block_JxW)."
                )
            if n_batches != 1:
                raise ValueError(
                    "Single-array FieldOutput constructor cannot be used with a mixed "
                    "FunctionSpace; pass block_values, block_coords, and block_JxW."
                )
            b_vals = (quadrature_values,)
            b_coords = (quadrature_coords,)
            b_jxw = (JxW,)

        val_shapes = {tuple(int(s) for s in bv.shape[2:]) for bv in b_vals}
        if len(val_shapes) != 1:
            raise ValueError(
                f"All blocks in FieldOutput must share the same value shape; got {val_shapes}."
            )
        val_shape = next(iter(val_shapes))

        if block_element_indices is not None and element_indices is not None:
            raise ValueError(
                "Specify either element_indices or block_element_indices, not both."
            )

        b_elem_idx: tuple[np.ndarray, ...] | None = None
        g_elem_idx: np.ndarray | None = None
        cell_order: np.ndarray | None = None
        has_gci = _has_batch_global_cell_indices(space)
        if block_element_indices is not None:
            if len(block_element_indices) != n_batches:
                raise ValueError(
                    f"block_element_indices length ({len(block_element_indices)}) must match "
                    f"len(space.batches) ({n_batches})."
                )
            b_elem_idx = tuple(
                np.empty((0,), dtype=np.int32)
                if arr is None
                else np.asarray(arr, dtype=np.int32).ravel()
                for arr in block_element_indices
            )
            if has_gci:
                g_parts = [
                    np.asarray(space.batches[i].global_cell_indices, dtype=np.int32)[loc]
                    for i, loc in enumerate(b_elem_idx)
                    if loc.size > 0
                ]
                g_raw = (
                    np.concatenate(g_parts).astype(np.int32)
                    if g_parts
                    else np.empty((0,), dtype=np.int32)
                )
                if g_raw.size > 1:
                    perm = np.argsort(g_raw, kind="stable").astype(np.int32)
                    g_elem_idx = g_raw[perm]
                    if not np.array_equal(perm, np.arange(g_raw.size, dtype=np.int32)):
                        cell_order = perm
                else:
                    g_elem_idx = g_raw
            else:
                offsets = space.mesh.block_offsets
                g_parts = [
                    (loc + offsets[i]).astype(np.int32)
                    for i, loc in enumerate(b_elem_idx)
                    if loc.size > 0
                ]
                g_elem_idx = (
                    np.concatenate(g_parts).astype(np.int32)
                    if g_parts
                    else np.empty((0,), dtype=np.int32)
                )
        elif element_indices is not None:
            g_elem_idx = np.asarray(element_indices, dtype=np.int32).ravel()
            b_elem_idx = _split_global_elem_indices(space, g_elem_idx)
            if has_gci and block_values is not None:
                g_parts = [
                    np.asarray(space.batches[i].global_cell_indices, dtype=np.int32)[loc]
                    for i, loc in enumerate(b_elem_idx)
                    if loc.size > 0
                ]
                g_raw = (
                    np.concatenate(g_parts).astype(np.int32)
                    if g_parts
                    else np.empty((0,), dtype=np.int32)
                )
                if g_raw.shape == g_elem_idx.shape and not np.array_equal(
                    g_raw, g_elem_idx
                ):
                    pos_of = {int(g): k for k, g in enumerate(g_raw.tolist())}
                    cell_order = np.asarray(
                        [pos_of[int(g)] for g in g_elem_idx.tolist()], dtype=np.int32
                    )

        object.__setattr__(self, "_name", str(name))
        object.__setattr__(self, "_space", space)
        object.__setattr__(self, "_block_values", b_vals)
        object.__setattr__(self, "_block_coords", b_coords)
        object.__setattr__(self, "_block_JxW", b_jxw)
        object.__setattr__(self, "_val_shape", val_shape)
        object.__setattr__(self, "_element_indices", g_elem_idx)
        object.__setattr__(self, "_block_element_indices", b_elem_idx)
        object.__setattr__(self, "_cell_order", cell_order)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"FieldOutput is immutable; cannot set attribute {name!r}.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"FieldOutput is immutable; cannot delete attribute {name!r}.")

    def __repr__(self) -> str:
        shapes = [tuple(int(s) for s in bv.shape) for bv in self._block_values]
        return f"FieldOutput(name={self._name!r}, val_shape={self._val_shape}, blocks={shapes})"

    # ------------------------------------------------------------------
    # Multi-batch and single-shape compatibility properties
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return self._name

    @property
    def space(self) -> FunctionSpace:
        return self._space

    @property
    def block_values(self) -> tuple[jax.Array, ...]:
        return self._block_values

    @property
    def block_coords(self) -> tuple[jax.Array, ...]:
        return self._block_coords

    @property
    def block_JxW(self) -> tuple[jax.Array, ...]:
        return self._block_JxW

    @property
    def element_indices(self) -> np.ndarray | None:
        return self._element_indices

    @property
    def block_element_indices(self) -> tuple[np.ndarray, ...] | None:
        return self._block_element_indices

    @property
    def quadrature_values(self) -> jax.Array:
        if len(self._block_values) != 1:
            raise ValueError(
                "FieldOutput spans multiple element batches; use block_values instead of quadrature_values."
            )
        return self._block_values[0]

    @property
    def quadrature_coords(self) -> jax.Array:
        if len(self._block_coords) != 1:
            raise ValueError(
                "FieldOutput spans multiple element batches; use block_coords instead of quadrature_coords."
            )
        return self._block_coords[0]

    @property
    def JxW(self) -> jax.Array:
        if len(self._block_JxW) != 1:
            raise ValueError(
                "FieldOutput spans multiple element batches; use block_JxW instead of JxW."
            )
        return self._block_JxW[0]

    @property
    def val_shape(self) -> tuple[int, ...]:
        return self._val_shape

    # ------------------------------------------------------------------
    # Cell averages, nodal L2 projections, and L2 errors/norms
    # ------------------------------------------------------------------

    @property
    def cell_values(self) -> jax.Array:
        """Volume-weighted element average of shape ``(E_total, *val_shape)``."""
        extra = (1,) * len(self._val_shape)
        parts: list[jax.Array] = []
        for bv, bjxw in zip(self._block_values, self._block_JxW):
            n_elem, n_quad = bjxw.shape
            if n_elem == 0:
                parts.append(jnp.empty((0,) + self._val_shape, dtype=jnp.float64))
                continue
            w = bjxw.reshape((n_elem, n_quad) + extra)
            num = jnp.sum(bv * w, axis=1)
            vol = jnp.sum(bjxw, axis=1).reshape((n_elem,) + extra)
            parts.append(num / vol)
        if self._element_indices is None and _has_batch_global_cell_indices(self._space):
            out = jnp.zeros(
                (self._space.mesh.n_cells,) + self._val_shape, dtype=jnp.float64
            )
            for b, part in zip(self._space.batches, parts):
                if part.shape[0] == 0:
                    continue
                g_idx = jnp.asarray(b.global_cell_indices, dtype=jnp.int32)
                out = out.at[g_idx].set(part)
            return out
        raw = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)
        if self._cell_order is not None:
            return raw[jnp.asarray(self._cell_order, dtype=jnp.int32)]
        return raw

    def nodal_values(
        self,
        method: Literal["lumped_l2", "consistent_l2"] = "lumped_l2",
        *,
        by_region: bool = False,
    ) -> jax.Array | dict[str | int, jax.Array]:
        """Project quadrature-point field to mesh nodes of shape ``(V, *val_shape)``.

        Accumulates RHS and lumped or exact consistent mass operators across
        all :attr:`FunctionSpace.batches`.
        """
        if method not in ("lumped_l2", "consistent_l2"):
            raise ValueError(
                f"Unknown nodal projection method {method!r}; expected 'lumped_l2' or 'consistent_l2'."
            )

        n_nodes = self._space.n_nodes
        val_shape = self._val_shape
        k_comp = math.prod(val_shape) if val_shape else 1
        q_flats = tuple(
            bv.reshape(bjxw.shape[0], bjxw.shape[1], k_comp)
            for bv, bjxw in zip(self._block_values, self._block_JxW)
        )

        if self._block_element_indices is not None:
            if by_region:
                raise ValueError(
                    "by_region=True cannot be used on a FieldOutput already restricted to a single region."
                )
            proj = _get_subset_project_fn(
                self._space, self._block_element_indices, method
            )
            nodal = proj(q_flats, self._block_JxW)
            return nodal.reshape((n_nodes,) + val_shape)

        if by_region:
            mesh = self._space.mesh
            if mesh.cell_tags is None:
                raise ValueError(
                    "by_region=True requires mesh.cell_tags to be populated."
                )
            tags_arr = np.asarray(mesh.cell_tags, dtype=np.int32)
            tag_to_name: dict[int, str] = {}
            if mesh.region_names:
                for rname, rtag in mesh.region_names.items():
                    tag_to_name.setdefault(int(rtag), str(rname))

            result: dict[str | int, jax.Array] = {}
            for tag_val in np.unique(tags_arr):
                t_int = int(tag_val)
                label: str | int = tag_to_name.get(t_int, t_int)
                block_loc = _batch_cells_in_region(self._space, t_int)
                q_sub = tuple(
                    qf[jnp.asarray(loc, dtype=jnp.int32)]
                    for qf, loc in zip(q_flats, block_loc)
                )
                w_sub = tuple(
                    w[jnp.asarray(loc, dtype=jnp.int32)]
                    for w, loc in zip(self._block_JxW, block_loc)
                )
                proj = _get_subset_project_fn(
                    self._space, block_loc, method, cache_key=("tag", t_int)
                )
                nodal_r = proj(q_sub, w_sub)
                result[label] = nodal_r.reshape((n_nodes,) + val_shape)
            return result

        if method == "lumped_l2" and self._space.has_positive_lumped_mass:
            project_lumped = _get_lumped_project_fn(self._space)
            nodal = project_lumped(q_flats, self._block_JxW)
            return nodal.reshape((n_nodes,) + val_shape)

        project_consistent = _get_consistent_project_fn(self._space)
        nodal = project_consistent(q_flats, self._block_JxW)
        return nodal.reshape((n_nodes,) + val_shape)

    def block_element_nodal_values(
        self,
        method: Literal["lumped_l2", "consistent_l2"] = "consistent_l2",
    ) -> tuple[jax.Array, ...]:
        """Return discontinuous element-nodal values ``(E_b, N_b, *val_shape)`` per batch."""
        val_shape = self._val_shape
        if self._block_element_indices is not None:
            nodal = self.nodal_values(method=method, by_region=False)
            assert isinstance(nodal, jax.Array)
            return tuple(
                nodal[b.cells[jnp.asarray(loc, dtype=jnp.int32)]]
                for b, loc in zip(self._space.batches, self._block_element_indices)
            )

        mesh = self._space.mesh
        if mesh.cell_tags is None:
            nodal = self.nodal_values(method=method, by_region=False)
            assert isinstance(nodal, jax.Array)
            return tuple(nodal[b.cells] for b in self._space.batches)

        by_reg = self.nodal_values(method=method, by_region=True)
        assert isinstance(by_reg, dict)
        tags_arr = np.asarray(mesh.cell_tags, dtype=np.int32)
        tag_to_name: dict[int, str] = {}
        if mesh.region_names:
            for rname, rtag in mesh.region_names.items():
                tag_to_name.setdefault(int(rtag), str(rname))

        outs: list[jax.Array] = [
            jnp.zeros((b.n_elements, b.n_nodes_per_cell) + val_shape, dtype=jnp.float64)
            for b in self._space.batches
        ]
        for tag_val in np.unique(tags_arr):
            t_int = int(tag_val)
            label: str | int = tag_to_name.get(t_int, t_int)
            nodal_r = by_reg[label]
            block_loc = _batch_cells_in_region(self._space, t_int)
            for b_idx, (b, loc) in enumerate(zip(self._space.batches, block_loc)):
                if loc.size == 0:
                    continue
                loc_jax = jnp.asarray(loc, dtype=jnp.int32)
                outs[b_idx] = outs[b_idx].at[loc_jax].set(nodal_r[b.cells[loc_jax]])
        return tuple(outs)

    def element_nodal_values(
        self,
        method: Literal["lumped_l2", "consistent_l2"] = "consistent_l2",
    ) -> jax.Array:
        """Return discontinuous element-nodal values of shape ``(E, N, *val_shape)`` (single-shape)."""
        if self._space.mesh.is_mixed:
            raise ValueError(
                "FieldOutput spans multiple element shapes; use block_element_nodal_values() instead."
            )
        b_outs = self.block_element_nodal_values(method=method)
        if len(b_outs) == 1:
            return b_outs[0]
        if self._element_indices is None and _has_batch_global_cell_indices(self._space):
            n_nodes_cell = self._space.mesh.cell_blocks[0].n_nodes_per_cell
            out = jnp.zeros(
                (self._space.mesh.n_cells, n_nodes_cell) + self._val_shape,
                dtype=jnp.float64,
            )
            for b, part in zip(self._space.batches, b_outs):
                if part.shape[0] == 0:
                    continue
                g_idx = jnp.asarray(b.global_cell_indices, dtype=jnp.int32)
                out = out.at[g_idx].set(part)
            return out
        raw = jnp.concatenate(b_outs, axis=0)
        if self._cell_order is not None:
            return raw[jnp.asarray(self._cell_order, dtype=jnp.int32)]
        return raw

    def l2_error(self, exact_fn: Callable[[jax.Array], Any]) -> float:
        """Compute exact quadrature $L^2(\\Omega)$ error against ``exact_fn(x)`` (receiving ``(M, D)``)."""
        total_sq = jnp.asarray(0.0, dtype=jnp.float64)
        for bv, bc, bjxw in zip(
            self._block_values, self._block_coords, self._block_JxW
        ):
            n_elem, n_quad, dim = bc.shape
            if n_elem == 0:
                continue
            x_flat = bc.reshape(n_elem * n_quad, dim)
            exact = jnp.asarray(exact_fn(x_flat), dtype=jnp.float64)
            target_shape = bv.shape
            if self._val_shape == () and exact.shape == (n_elem * n_quad, 1):
                exact = exact[:, 0]
            elif self._val_shape == (1,) and exact.shape == (n_elem * n_quad,):
                exact = exact[:, None]
            exact = exact.reshape(target_shape)

            diff = bv - exact
            if diff.ndim == 2:
                sq = diff * diff
            else:
                sq = jnp.sum(diff * diff, axis=tuple(range(2, diff.ndim)))
            total_sq = total_sq + jnp.sum(sq * bjxw)
        return float(jnp.sqrt(total_sq))

    def l2_norm(self) -> float:
        """Compute exact quadrature $L^2(\\Omega)$ norm of this field."""
        total_sq = jnp.asarray(0.0, dtype=jnp.float64)
        for bv, bjxw in zip(self._block_values, self._block_JxW):
            if bv.shape[0] == 0:
                continue
            if bv.ndim == 2:
                sq = bv * bv
            else:
                sq = jnp.sum(bv * bv, axis=tuple(range(2, bv.ndim)))
            total_sq = total_sq + jnp.sum(sq * bjxw)
        return float(jnp.sqrt(total_sq))
