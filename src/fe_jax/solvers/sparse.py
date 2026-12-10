"""GPU-native sparse matrix structures and vectorized assembly primitives.

All sparse connectivity and index arrays use ``int32`` for optimal GPU memory
bandwidth, while matrix values default to ``float64`` (respecting input dtype).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jax.experimental import sparse as jsparse


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SparsityPattern:
    """Precomputed CSR sparsity graph and element-to-CSR scatter map.

    Built once per finite-element discretization on host NumPy and uploaded as
    ``int32`` JAX arrays on GPU so every matrix assembly and Dirichlet BC
    elimination executes as $O(\text{nnz})$ fused GPU kernels.

    Attributes
    ----------
    n_dofs : int
        Total number of degrees of freedom (square matrix dimension).
    nnz : int
        Number of structural nonzeros in the CSR graph.
    indptr : jax.Array
        Row pointer array of shape ``(n_dofs + 1,)``, ``int32``.
    indices : jax.Array
        Column index array of shape ``(nnz,)``, ``int32``, sorted ascending
        within each row.
    rows : jax.Array
        Expanded row index per nonzero, shape ``(nnz,)``, ``int32``.
    diag_idx : jax.Array
        Index into CSR ``data`` for every diagonal entry ``(i, i)``,
        shape ``(n_dofs,)``, ``int32``.
    elem_to_csr : jax.Array
        Scatter-add target indices mapping flattened element matrices
        ``(E, n_edofs, n_edofs)`` directly into CSR ``data``, shape
        ``(E * n_edofs * n_edofs,)``, ``int32``.
    """

    n_dofs: int
    nnz: int
    indptr: jax.Array
    indices: jax.Array
    rows: jax.Array
    diag_idx: jax.Array
    elem_to_csr: jax.Array

    def tree_flatten(self):
        children = (
            self.indptr,
            self.indices,
            self.rows,
            self.diag_idx,
            self.elem_to_csr,
        )
        aux_data = (int(self.n_dofs), int(self.nnz))
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        n_dofs, nnz = aux_data
        indptr, indices, rows, diag_idx, elem_to_csr = children
        return cls(
            n_dofs=n_dofs,
            nnz=nnz,
            indptr=indptr,
            indices=indices,
            rows=rows,
            diag_idx=diag_idx,
            elem_to_csr=elem_to_csr,
        )


def build_sparsity_pattern(
    elem_dofs: np.ndarray | jax.Array,
    n_dofs: int,
) -> SparsityPattern:
    """Build a CSR :class:`SparsityPattern` from element DOF connectivity.

    Guarantees that every diagonal entry ``(i, i)`` for ``0 <= i < n_dofs``
    is present in the sparsity graph (even for isolated DOFs) and that column
    indices are strictly sorted ascending within every row.

    Parameters
    ----------
    elem_dofs : array-like of shape ``(E, n_edofs)``
        Global DOF indices for each element.
    n_dofs : int
        Total number of global degrees of freedom.

    Returns
    -------
    SparsityPattern
        Precomputed CSR pattern with ``int32`` JAX arrays on the active device.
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

    return SparsityPattern(
        n_dofs=n_dofs,
        nnz=nnz,
        indptr=jnp.asarray(indptr, dtype=jnp.int32),
        indices=jnp.asarray(unique_cols, dtype=jnp.int32),
        rows=jnp.asarray(unique_rows, dtype=jnp.int32),
        diag_idx=jnp.asarray(diag_idx, dtype=jnp.int32),
        elem_to_csr=jnp.asarray(elem_to_csr, dtype=jnp.int32),
    )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CSRMatrix:
    """JAX-pytree Compressed Sparse Row matrix backed by GPU ``BCSR`` SpMV.

    Attributes
    ----------
    data : jax.Array
        Nonzero values of shape ``(nnz,)`` (typically ``float64``).
    indices : jax.Array
        Column indices of shape ``(nnz,)``, ``int32``.
    indptr : jax.Array
        Row pointers of shape ``(n_rows + 1,)``, ``int32``.
    shape : tuple[int, int]
        Matrix dimensions ``(n_rows, n_cols)``.
    """

    data: jax.Array
    indices: jax.Array
    indptr: jax.Array
    shape: tuple[int, int]

    def tree_flatten(self):
        children = (self.data, self.indices, self.indptr)
        aux_data = (int(self.shape[0]), int(self.shape[1]))
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        data, indices, indptr = children
        return cls(data=data, indices=indices, indptr=indptr, shape=aux_data)

    @property
    def nnz(self) -> int:
        return int(self.data.shape[0])

    @property
    def dtype(self):
        return self.data.dtype

    def to_bcsr(self) -> jsparse.BCSR:
        """Zero-copy view as a JAX ``BCSR`` sparse matrix for GPU cuSPARSE SpMV."""
        return jsparse.BCSR(
            (self.data, self.indices, self.indptr),
            shape=self.shape,
            indices_sorted=True,
            unique_indices=True,
        )

    def matvec(self, x: jax.Array) -> jax.Array:
        """Compute matrix-vector product ``A @ x`` on device."""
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
    ) -> CSRMatrix:
        """Create a device :class:`CSRMatrix` from a SciPy sparse matrix."""
        csr = sp.csr_matrix(matrix)
        csr.sum_duplicates()
        csr.sort_indices()
        return cls(
            data=jnp.asarray(csr.data, dtype=dtype),
            indices=jnp.asarray(csr.indices, dtype=jnp.int32),
            indptr=jnp.asarray(csr.indptr, dtype=jnp.int32),
            shape=(int(csr.shape[0]), int(csr.shape[1])),
        )


def assemble_csr_data(
    elem_matrices: jax.Array,
    pattern: SparsityPattern,
) -> CSRMatrix:
    """Assemble batched element matrices into a :class:`CSRMatrix` in one fused GPU scatter-add.

    Parameters
    ----------
    elem_matrices : jax.Array
        Batched element stiffness/tangent matrices of shape ``(E, n_edofs, n_edofs)``
        (or already flattened to ``(E * n_edofs * n_edofs,)``).
    pattern : SparsityPattern
        Precomputed CSR pattern matching the element DOF connectivity.

    Returns
    -------
    CSRMatrix
        Assembled sparse matrix on device.
    """
    flat_vals = jnp.ravel(elem_matrices)
    if flat_vals.shape[0] != pattern.elem_to_csr.shape[0]:
        raise ValueError(
            f"Flattened elem_matrices size ({flat_vals.shape[0]}) does not match "
            f"pattern.elem_to_csr size ({pattern.elem_to_csr.shape[0]})."
        )
    data = jnp.zeros((pattern.nnz,), dtype=flat_vals.dtype).at[pattern.elem_to_csr].add(
        flat_vals
    )
    return CSRMatrix(
        data=data,
        indices=pattern.indices,
        indptr=pattern.indptr,
        shape=(pattern.n_dofs, pattern.n_dofs),
    )


def apply_dirichlet_csr(
    A: CSRMatrix,
    pattern: SparsityPattern,
    constrained_mask: jax.Array,
) -> CSRMatrix:
    """Apply symmetric Dirichlet boundary condition elimination in $O(\text{nnz})$ on GPU.

    Zeros all rows and columns corresponding to constrained DOFs and sets their
    diagonal entries to ``1.0``, preserving exact symmetry ($A = A^T$) and
    positive-definiteness for PCG.

    Parameters
    ----------
    A : CSRMatrix
        Unconstrained assembled matrix sharing ``pattern``.
    pattern : SparsityPattern
        CSR sparsity pattern providing ``rows`` and ``diag_idx``.
    constrained_mask : jax.Array
        Boolean mask of shape ``(n_dofs,)`` where ``True`` marks Dirichlet DOFs.

    Returns
    -------
    CSRMatrix
        Symmetrically eliminated sparse matrix with identical sparsity pattern.
    """
    mask = jnp.asarray(constrained_mask, dtype=jnp.bool_)
    keep = ~(mask[pattern.rows] | mask[pattern.indices])
    zero = jnp.asarray(0.0, dtype=A.data.dtype)
    one = jnp.asarray(1.0, dtype=A.data.dtype)
    data = jnp.where(keep, A.data, zero)
    data = data.at[pattern.diag_idx].set(
        jnp.where(mask, one, data[pattern.diag_idx])
    )
    return CSRMatrix(
        data=data,
        indices=A.indices,
        indptr=A.indptr,
        shape=A.shape,
    )


def extract_nodal_blocks_csr(
    A: CSRMatrix,
    block_size: int,
    rows: jax.Array | None = None,
) -> jax.Array:
    """Extract dense ``(V, U, U)`` nodal diagonal blocks from a :class:`CSRMatrix`.

    Runs in $O(\text{nnz})$ entirely on GPU and is fully JIT- and AD-compatible.
    """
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
