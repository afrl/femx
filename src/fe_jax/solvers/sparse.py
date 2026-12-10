"""GPU-native sparse matrix structures and vectorized assembly primitives.

All sparse connectivity and index arrays use ``int32`` for optimal GPU memory
bandwidth, while matrix values default to ``float64`` (respecting input dtype).
For bounded-degree finite-element graphs (``max_nnz_per_row <= 96``), matrices
automatically carry a coalesced column-major ``(K, N)`` ELLPACK view so GPU
SpMV compiles to a single warp-coalesced XLA kernel with zero cuSPARSE FFI
dispatch overhead and automatic JAX differentiation/transposition.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jax.experimental import sparse as jsparse

# Maximum nonzeros per row for building the coalesced (K, N) ELLPACK view.
_DEFAULT_MAX_ELL_WIDTH = 96


def _build_ell_map_numpy(
    indptr: np.ndarray,
    indices: np.ndarray,
    n_rows: int,
    max_ell_width: int = _DEFAULT_MAX_ELL_WIDTH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build transposed ``(K, N)`` ELLPACK gather maps from CSR ``(indptr, indices)``.

    Returns ``(ell_csr_idx, ell_indices, ell_mask)`` with shapes ``(K, n_rows)``
    when ``1 <= max_nnz_per_row <= max_ell_width`` and padding overhead is
    reasonable; otherwise returns ``None`` (caller falls back to ``BCSR``).
    """
    if n_rows == 0:
        return None
    counts = np.diff(indptr)
    if counts.size == 0:
        return None
    max_k = int(counts.max())
    if max_k == 0 or max_k > max_ell_width:
        return None
    nnz = int(indices.shape[0])
    # Avoid excessive memory blow-up on highly skewed graphs (e.g. star/dense row).
    if max_k * n_rows > max(6 * max(nnz, 1), 4096):
        return None

    rows = np.repeat(np.arange(n_rows, dtype=np.int32), counts)
    pos = np.arange(nnz, dtype=np.int32) - np.repeat(indptr[:-1].astype(np.int32), counts)

    ell_csr_idx = np.zeros((max_k, n_rows), dtype=np.int32)
    ell_indices = np.zeros((max_k, n_rows), dtype=np.int32)
    ell_mask = np.zeros((max_k, n_rows), dtype=bool)

    ell_csr_idx[pos, rows] = np.arange(nnz, dtype=np.int32)
    ell_indices[pos, rows] = indices.astype(np.int32, copy=False)
    ell_mask[pos, rows] = True
    return ell_csr_idx, ell_indices, ell_mask


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SparsityPattern:
    """Precomputed CSR sparsity graph, element scatter map, and optional coalesced ELLPACK map.

    Built once per finite-element discretization on host NumPy and uploaded as
    ``int32`` JAX arrays on GPU so every matrix assembly and Dirichlet BC
    elimination executes as $O(\text{nnz})$ fused GPU kernels.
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


def build_sparsity_pattern(
    elem_dofs: np.ndarray | jax.Array,
    n_dofs: int,
) -> SparsityPattern:
    """Build a CSR :class:`SparsityPattern` from element DOF connectivity.

    Guarantees that every diagonal entry ``(i, i)`` for ``0 <= i < n_dofs``
    is present in the sparsity graph (even for isolated DOFs) and that column
    indices are strictly sorted ascending within every row.
    """
    n_dofs = int(n_dofs)
    if n_dofs < 0:
        raise ValueError(f"n_dofs must be non-negative, got {n_dofs}")

    edofs = np.asarray(elem_dofs, dtype=np.int64)
    if edofs.ndim != 2:
        raise ValueError(
            f"elem_dofs must be a 2D array of shape (E, n_edofs), got shape {edofs.shape}"
        )

    n_elems, n_edofs = edofs.shape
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

    if edofs.size > 0:
        if edofs.min() < 0 or edofs.max() >= n_dofs:
            raise ValueError(
                f"elem_dofs entries must lie in [0, {n_dofs}), "
                f"got range [{int(edofs.min())}, {int(edofs.max())}]"
            )

    n_elem_entries = n_elems * n_edofs * n_edofs
    if n_elem_entries > 0:
        r_elem = np.repeat(edofs, n_edofs, axis=1).ravel()
        c_elem = np.tile(edofs, (1, n_edofs)).ravel()
    else:
        r_elem = np.empty((0,), dtype=np.int64)
        c_elem = np.empty((0,), dtype=np.int64)

    diag_dofs = np.arange(n_dofs, dtype=np.int64)
    r_all = np.concatenate((r_elem, diag_dofs))
    c_all = np.concatenate((c_elem, diag_dofs))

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

    ell_maps = _build_ell_map_numpy(indptr, unique_cols, n_dofs)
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


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CSRMatrix:
    """JAX-pytree Compressed Sparse Row matrix with optional coalesced ELLPACK SpMV.

    When ``ell_data`` and ``ell_indices`` are present (populated automatically by
    :func:`assemble_csr_data`, :func:`apply_dirichlet_csr`, and
    :meth:`CSRMatrix.from_scipy` for bounded-degree graphs), :meth:`matvec`
    executes a warp-coalesced ``(K, N)`` XLA reduction kernel that is 3x-6x
    faster than cuSPARSE ``BCSR`` on medium-to-large meshes and fuses cleanly
    inside ``jax.lax.while_loop``.
    """

    data: jax.Array
    indices: jax.Array
    indptr: jax.Array
    shape: tuple[int, int]
    ell_data: jax.Array | None = None
    ell_indices: jax.Array | None = None

    def tree_flatten(self):
        children = (
            self.data,
            self.indices,
            self.indptr,
            self.ell_data,
            self.ell_indices,
        )
        aux_data = (int(self.shape[0]), int(self.shape[1]))
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        data, indices, indptr, ell_data, ell_indices = children
        return cls(
            data=data,
            indices=indices,
            indptr=indptr,
            shape=aux_data,
            ell_data=ell_data,
            ell_indices=ell_indices,
        )

    @property
    def nnz(self) -> int:
        return int(self.data.shape[0])

    @property
    def dtype(self):
        return self.data.dtype

    def to_bcsr(self) -> jsparse.BCSR:
        """Zero-copy view as a JAX ``BCSR`` sparse matrix."""
        return jsparse.BCSR(
            (self.data, self.indices, self.indptr),
            shape=self.shape,
            indices_sorted=True,
            unique_indices=True,
        )

    def astype(self, dtype) -> CSRMatrix:
        """Return a view/copy with ``data`` (and ``ell_data`` if present) cast to ``dtype``."""
        if self.data.dtype == dtype:
            return self
        return CSRMatrix(
            data=self.data.astype(dtype),
            indices=self.indices,
            indptr=self.indptr,
            shape=self.shape,
            ell_data=None if self.ell_data is None else self.ell_data.astype(dtype),
            ell_indices=self.ell_indices,
        )

    def scaled(self, factor: jax.Array) -> CSRMatrix:
        """Return ``factor * self`` preserving the coalesced ELLPACK view."""
        f = jnp.asarray(factor, dtype=self.data.dtype)
        return CSRMatrix(
            data=self.data * f,
            indices=self.indices,
            indptr=self.indptr,
            shape=self.shape,
            ell_data=None if self.ell_data is None else self.ell_data * f,
            ell_indices=self.ell_indices,
        )

    def matvec(self, x: jax.Array) -> jax.Array:
        """Compute matrix-vector product ``A @ x`` on device."""
        if self.ell_data is not None and self.ell_indices is not None:
            return jnp.sum(self.ell_data * x[self.ell_indices], axis=0)
        return self.to_bcsr() @ x

    def rmatvec(self, x: jax.Array) -> jax.Array:
        """Compute transposed matrix-vector product ``A.T @ x`` on device."""
        zero_x = jnp.zeros((self.shape[1],), dtype=x.dtype)
        (y,) = jax.linear_transpose(self.matvec, zero_x)(x)
        return y

    def __matmul__(self, x: jax.Array) -> jax.Array:
        return self.matvec(x)

    def row_indices(self) -> jax.Array:
        """Return expanded row indices of shape ``(nnz,)``, ``int32``."""
        n_rows = self.shape[0]
        nnz = int(self.indices.shape[0])
        if n_rows == 0 or nnz == 0:
            return jnp.zeros((0,), dtype=jnp.int32)
        counts = jnp.diff(self.indptr)
        return jnp.repeat(
            jnp.arange(n_rows, dtype=jnp.int32),
            counts,
            total_repeat_length=nnz,
        )

    def diagonal(self, diag_idx: jax.Array | None = None) -> jax.Array:
        """Extract the main diagonal of the matrix.

        Uses an $O(N)$ gather when ``diag_idx`` is provided; otherwise falls
        back to a JIT-compatible $O(\text{nnz})$ vectorized extraction.
        """
        if diag_idx is not None:
            return self.data[diag_idx]
        n_diag = min(self.shape[0], self.shape[1])
        if n_diag == 0:
            return jnp.zeros((0,), dtype=self.data.dtype)
        rows = self.row_indices()
        is_diag = (rows == self.indices) & (rows < n_diag)
        safe_rows = jnp.where(is_diag, rows, 0)
        vals = jnp.where(is_diag, self.data, jnp.asarray(0.0, dtype=self.data.dtype))
        return jnp.zeros((n_diag,), dtype=self.data.dtype).at[safe_rows].add(vals)

    def todense(self) -> jax.Array:
        """Convert to a dense JAX array of shape ``self.shape``."""
        return self.to_bcsr().todense()

    def to_scipy_csr(self) -> sp.csr_matrix:
        """Transfer CSR buffers to host as a ``scipy.sparse.csr_matrix``."""
        return sp.csr_matrix(
            (
                np.asarray(self.data, dtype=np.float64),
                np.asarray(self.indices, dtype=np.int32),
                np.asarray(self.indptr, dtype=np.int32),
            ),
            shape=self.shape,
        )

    @classmethod
    def from_scipy(
        cls,
        matrix: sp.spmatrix,
        dtype: jnp.dtype | type = jnp.float64,
        *,
        build_ell: bool = False,
        max_ell_width: int = _DEFAULT_MAX_ELL_WIDTH,
    ) -> CSRMatrix:
        """Create a device :class:`CSRMatrix` from a SciPy sparse matrix."""
        csr = sp.csr_matrix(matrix)
        if not csr.has_canonical_format:
            csr.sum_duplicates()
            csr.sort_indices()
        indptr_np = csr.indptr.astype(np.int32, copy=False)
        indices_np = csr.indices.astype(np.int32, copy=False)
        np_dtype = np.float32 if dtype == jnp.float32 else np.float64
        data_np = csr.data.astype(np_dtype, copy=False)

        ell_data = None
        ell_indices = None
        if build_ell:
            ell_maps = _build_ell_map_numpy(
                indptr_np, indices_np, int(csr.shape[0]), max_ell_width=max_ell_width
            )
            if ell_maps is not None:
                ell_csr_idx_np, ell_indices_np, ell_mask_np = ell_maps
                ell_data_np = np.where(ell_mask_np, data_np[ell_csr_idx_np], np_dtype(0.0))
                ell_data = jnp.asarray(ell_data_np, dtype=dtype)
                ell_indices = jnp.asarray(ell_indices_np, dtype=jnp.int32)

        return cls(
            data=jnp.asarray(data_np, dtype=dtype),
            indices=jnp.asarray(indices_np, dtype=jnp.int32),
            indptr=jnp.asarray(indptr_np, dtype=jnp.int32),
            shape=(int(csr.shape[0]), int(csr.shape[1])),
            ell_data=ell_data,
            ell_indices=ell_indices,
        )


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
    """Apply symmetric Dirichlet boundary condition elimination in $O(\text{nnz})$ on GPU."""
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


def extract_nodal_blocks_csr(
    A: CSRMatrix,
    block_size: int,
    rows: jax.Array | None = None,
) -> jax.Array:
    """Extract dense ``(V, U, U)`` nodal diagonal blocks from a :class:`CSRMatrix`."""
    u = int(block_size)
    if u < 1:
        raise ValueError(f"block_size must be >= 1, got {u}")
    n_dofs = A.shape[0]
    if n_dofs != A.shape[1] or (n_dofs % u) != 0:
        raise ValueError(
            f"Matrix shape {A.shape} must be square and divisible by block_size={u}"
        )
    n_nodes = n_dofs // u
    if n_nodes == 0:
        return jnp.zeros((0, u, u), dtype=A.data.dtype)

    r = A.row_indices() if rows is None else rows
    c = A.indices
    node_r = r // u
    node_c = c // u
    in_block = node_r == node_c
    li = r - node_r * u
    lj = c - node_c * u

    safe_node = jnp.where(in_block, node_r, 0)
    safe_li = jnp.where(in_block, li, 0)
    safe_lj = jnp.where(in_block, lj, 0)
    vals = jnp.where(in_block, A.data, jnp.asarray(0.0, dtype=A.data.dtype))

    return (
        jnp.zeros((n_nodes, u, u), dtype=A.data.dtype)
        .at[safe_node, safe_li, safe_lj]
        .add(vals)
    )
