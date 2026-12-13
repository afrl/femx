"""Finite-element CSR sparsity pattern, vectorized scatter-add assembly, and Dirichlet BC elimination.

All sparse connectivity and index arrays use ``int32`` for optimal GPU memory
bandwidth, while matrix values default to ``float64`` (respecting input dtype).
The underlying sparse matrix container (:class:`jetsci.jax_linear.CSRMatrix`)
is provided by ``jetsci``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jetsci.jax_linear import CSRMatrix, build_ell_map_numpy


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SparsityPattern:
    """Precomputed CSR sparsity graph, element scatter map, and optional coalesced ELLPACK map.

    Built once per finite-element discretization on host NumPy and uploaded as
    ``int32`` JAX arrays on GPU so every matrix assembly and Dirichlet BC
    elimination executes as $O(\\text{nnz})$ fused GPU kernels.
    """

    n_dofs: int
    nnz: int
    indptr: jax.Array
    indices: jax.Array
    rows: jax.Array
    diag_idx: jax.Array
    elem_to_csr: jax.Array
    ell_csr_idx: jax.Array | None = None
    ell_indices: jax.Array | None = None
    ell_mask: jax.Array | None = None

    def tree_flatten(self):
        children = (
            self.indptr,
            self.indices,
            self.rows,
            self.diag_idx,
            self.elem_to_csr,
            self.ell_csr_idx,
            self.ell_indices,
            self.ell_mask,
        )
        aux_data = (int(self.n_dofs), int(self.nnz))
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        n_dofs, nnz = aux_data
        (
            indptr,
            indices,
            rows,
            diag_idx,
            elem_to_csr,
            ell_csr_idx,
            ell_indices,
            ell_mask,
        ) = children
        return cls(
            n_dofs=n_dofs,
            nnz=nnz,
            indptr=indptr,
            indices=indices,
            rows=rows,
            diag_idx=diag_idx,
            elem_to_csr=elem_to_csr,
            ell_csr_idx=ell_csr_idx,
            ell_indices=ell_indices,
            ell_mask=ell_mask,
        )


def build_coupled_sparsity_pattern(
    dof_blocks: Sequence[np.ndarray | jax.Array],
    n_dofs: int,
) -> SparsityPattern:
    """Build a multi-block CSR :class:`SparsityPattern` from a sequence of element DOF blocks.

    Each block ``b`` has shape ``(E_b, n_edofs_b)``. The resulting ``elem_to_csr``
    has length ``sum_b E_b * n_edofs_b**2``, allowing bulk and auxiliary
    interface/contact element matrices to be assembled into a single GPU
    :class:`CSRMatrix` in one fused scatter-add.
    """
    n_dofs = int(n_dofs)
    if n_dofs < 0:
        raise ValueError(f"n_dofs must be non-negative, got {n_dofs}")

    parsed_blocks: list[np.ndarray] = []
    for block in dof_blocks:
        edofs = np.asarray(block, dtype=np.int64)
        if edofs.ndim != 2:
            raise ValueError(
                f"elem_dofs must be a 2D array of shape (E, n_edofs), got shape {edofs.shape}"
            )
        parsed_blocks.append(edofs)

    if n_dofs == 0:
        empty_i32 = jnp.zeros((0,), dtype=jnp.int32)
        return SparsityPattern(
            n_dofs=0,
            nnz=0,
            indptr=jnp.zeros((1,), dtype=jnp.int32),
            indices=empty_i32,
            rows=empty_i32,
            diag_idx=empty_i32,
            elem_to_csr=empty_i32,
        )

    r_parts: list[np.ndarray] = []
    c_parts: list[np.ndarray] = []
    n_elem_entries = 0

    for edofs in parsed_blocks:
        if edofs.size > 0:
            if edofs.min() < 0 or edofs.max() >= n_dofs:
                raise ValueError(
                    f"elem_dofs entries must lie in [0, {n_dofs}), "
                    f"got range [{int(edofs.min())}, {int(edofs.max())}]"
                )
        n_elems_b, n_edofs_b = edofs.shape
        n_entries_b = n_elems_b * n_edofs_b * n_edofs_b
        if n_entries_b > 0:
            r_parts.append(np.repeat(edofs, n_edofs_b, axis=1).ravel())
            c_parts.append(np.tile(edofs, (1, n_edofs_b)).ravel())
            n_elem_entries += n_entries_b

    diag_dofs = np.arange(n_dofs, dtype=np.int64)
    r_all = np.concatenate((*r_parts, diag_dofs)) if r_parts else diag_dofs
    c_all = np.concatenate((*c_parts, diag_dofs)) if c_parts else diag_dofs

    # Row-major 64-bit pair encoding guarantees sorted (row, col) order from np.unique.
    stride = np.int64(n_dofs)
    keys = r_all * stride + c_all
    unique_keys, inv = np.unique(keys, return_inverse=True)

    unique_rows = (unique_keys // stride).astype(np.int32)
    unique_cols = (unique_keys % stride).astype(np.int32)
    nnz = int(unique_keys.shape[0])

    indptr = np.zeros(n_dofs + 1, dtype=np.int32)
    counts = np.bincount(unique_rows, minlength=n_dofs)
    np.cumsum(counts, out=indptr[1:])

    elem_to_csr = inv[:n_elem_entries].astype(np.int32)
    diag_idx = inv[n_elem_entries:].astype(np.int32)

    ell_maps = build_ell_map_numpy(indptr, unique_cols, n_dofs)
    if ell_maps is not None:
        ell_csr_idx_np, ell_indices_np, ell_mask_np = ell_maps
        ell_csr_idx = jnp.asarray(ell_csr_idx_np, dtype=jnp.int32)
        ell_indices = jnp.asarray(ell_indices_np, dtype=jnp.int32)
        ell_mask = jnp.asarray(ell_mask_np, dtype=jnp.bool_)
    else:
        ell_csr_idx = None
        ell_indices = None
        ell_mask = None

    return SparsityPattern(
        n_dofs=n_dofs,
        nnz=nnz,
        indptr=jnp.asarray(indptr, dtype=jnp.int32),
        indices=jnp.asarray(unique_cols, dtype=jnp.int32),
        rows=jnp.asarray(unique_rows, dtype=jnp.int32),
        diag_idx=jnp.asarray(diag_idx, dtype=jnp.int32),
        elem_to_csr=jnp.asarray(elem_to_csr, dtype=jnp.int32),
        ell_csr_idx=ell_csr_idx,
        ell_indices=ell_indices,
        ell_mask=ell_mask,
    )


def build_sparsity_pattern(
    elem_dofs: np.ndarray | jax.Array,
    n_dofs: int,
) -> SparsityPattern:
    """Build a CSR :class:`SparsityPattern` from element DOF connectivity.

    Guarantees that every diagonal entry ``(i, i)`` for ``0 <= i < n_dofs``
    is present in the sparsity graph (even for isolated DOFs) and that column
    indices are strictly sorted ascending within every row.
    """
    return build_coupled_sparsity_pattern((elem_dofs,), n_dofs)


def _gather_ell_data(
    data: jax.Array,
    pattern: SparsityPattern,
) -> tuple[jax.Array | None, jax.Array | None]:
    if pattern.ell_csr_idx is None or pattern.ell_indices is None or pattern.ell_mask is None:
        return None, None
    zero = jnp.asarray(0.0, dtype=data.dtype)
    ell_data = jnp.where(pattern.ell_mask, data[pattern.ell_csr_idx], zero)
    return ell_data, pattern.ell_indices


def assemble_csr_data(
    elem_matrices: jax.Array,
    pattern: SparsityPattern,
) -> CSRMatrix:
    """Assemble batched element matrices into a :class:`CSRMatrix` in one fused GPU scatter-add."""
    flat_vals = jnp.ravel(elem_matrices)
    if flat_vals.shape[0] != pattern.elem_to_csr.shape[0]:
        raise ValueError(
            f"Flattened elem_matrices size ({flat_vals.shape[0]}) does not match "
            f"pattern.elem_to_csr size ({pattern.elem_to_csr.shape[0]})."
        )
    data = jnp.zeros((pattern.nnz,), dtype=flat_vals.dtype).at[pattern.elem_to_csr].add(
        flat_vals
    )
    ell_data, ell_indices = _gather_ell_data(data, pattern)
    return CSRMatrix(
        data=data,
        indices=pattern.indices,
        indptr=pattern.indptr,
        shape=(pattern.n_dofs, pattern.n_dofs),
        ell_data=ell_data,
        ell_indices=ell_indices,
    )


def apply_dirichlet_csr(
    A: CSRMatrix,
    pattern: SparsityPattern,
    constrained_mask: jax.Array,
) -> CSRMatrix:
    """Apply symmetric Dirichlet boundary condition elimination in $O(\\text{nnz})$ on GPU."""
    mask = jnp.asarray(constrained_mask, dtype=jnp.bool_)
    keep = ~(mask[pattern.rows] | mask[pattern.indices])
    zero = jnp.asarray(0.0, dtype=A.data.dtype)
    one = jnp.asarray(1.0, dtype=A.data.dtype)
    data = jnp.where(keep, A.data, zero)
    data = data.at[pattern.diag_idx].set(
        jnp.where(mask, one, data[pattern.diag_idx])
    )
    ell_data, ell_indices = _gather_ell_data(data, pattern)
    return CSRMatrix(
        data=data,
        indices=A.indices,
        indptr=A.indptr,
        shape=A.shape,
        ell_data=ell_data,
        ell_indices=ell_indices,
    )
