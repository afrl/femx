"""GPU-native preconditioners for symmetric and general sparse linear systems.

Every preconditioner exposes a pure-JAX ``apply(r) -> z`` method (and callable
``__call__``) that runs 100% on device inside ``jax.jit``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as spla
import scipy.sparse as sp

from .sparse import CSRMatrix, extract_nodal_blocks_csr


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class IdentityPreconditioner:
    """No-op preconditioner: ``M(r) = r``."""

    def tree_flatten(self):
        return (), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls()

    def apply(self, r: jax.Array) -> jax.Array:
        return r

    def __call__(self, r: jax.Array) -> jax.Array:
        return self.apply(r)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class JacobiPreconditioner:
    """Diagonal (Jacobi) preconditioner with inverse diagonal precomputed once on GPU."""

    inv_diag: jax.Array

    def tree_flatten(self):
        return (self.inv_diag,), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (inv_diag,) = children
        return cls(inv_diag=inv_diag)

    @classmethod
    def from_diagonal(
        cls,
        diag: jax.Array,
        constrained_mask: jax.Array | None = None,
    ) -> JacobiPreconditioner:
        d = jnp.asarray(diag)
        one = jnp.asarray(1.0, dtype=d.dtype)
        if constrained_mask is not None:
            mask = jnp.asarray(constrained_mask, dtype=jnp.bool_)
            d = jnp.where(mask, one, d)
        inv_diag = jnp.where(jnp.abs(d) > 1e-30, one / jnp.where(jnp.abs(d) > 1e-30, d, one), one)
        return cls(inv_diag=inv_diag)

    @classmethod
    def from_csr(
        cls,
        A: CSRMatrix,
        diag_idx: jax.Array | None = None,
        constrained_mask: jax.Array | None = None,
    ) -> JacobiPreconditioner:
        diag = A.diagonal(diag_idx=diag_idx)
        return cls.from_diagonal(diag, constrained_mask=constrained_mask)

    def apply(self, r: jax.Array) -> jax.Array:
        return self.inv_diag * r

    def __call__(self, r: jax.Array) -> jax.Array:
        return self.apply(r)


def _invert_blocks_2x2(blocks: jax.Array) -> jax.Array:
    """Closed-form batched analytical inverse for ``(V, 2, 2)`` blocks on GPU."""
    a00 = blocks[:, 0, 0]
    a01 = blocks[:, 0, 1]
    a10 = blocks[:, 1, 0]
    a11 = blocks[:, 1, 1]
    det = a00 * a11 - a01 * a10
    scale = jnp.maximum(jnp.abs(a00 * a11) + jnp.abs(a01 * a10), 1.0)
    ok = jnp.abs(det) > 1e-30 * scale
    safe_det = jnp.where(ok, det, 1.0)
    inv_det = 1.0 / safe_det

    inv = jnp.stack(
        [
            jnp.stack([a11 * inv_det, -a01 * inv_det], axis=-1),
            jnp.stack([-a10 * inv_det, a00 * inv_det], axis=-1),
        ],
        axis=-2,
    )
    diag = jnp.diagonal(blocks, axis1=-2, axis2=-1)
    safe_diag = jnp.where(jnp.abs(diag) > 1e-30, 1.0 / jnp.where(jnp.abs(diag) > 1e-30, diag, 1.0), 1.0)
    diag_fallback = jnp.einsum("ni,ij->nij", safe_diag, jnp.eye(2, dtype=blocks.dtype))
    return jnp.where(ok[:, None, None], inv, diag_fallback)


def _invert_blocks_3x3(blocks: jax.Array) -> jax.Array:
    """Closed-form batched analytical cofactor inverse for ``(V, 3, 3)`` blocks on GPU."""
    a00, a01, a02 = blocks[:, 0, 0], blocks[:, 0, 1], blocks[:, 0, 2]
    a10, a11, a12 = blocks[:, 1, 0], blocks[:, 1, 1], blocks[:, 1, 2]
    a20, a21, a22 = blocks[:, 2, 0], blocks[:, 2, 1], blocks[:, 2, 2]

    c00 = a11 * a22 - a12 * a21
    c01 = -(a10 * a22 - a12 * a20)
    c02 = a10 * a21 - a11 * a20

    c10 = -(a01 * a22 - a02 * a21)
    c11 = a00 * a22 - a02 * a20
    c12 = -(a00 * a21 - a01 * a20)

    c20 = a01 * a12 - a02 * a11
    c21 = -(a00 * a12 - a02 * a10)
    c22 = a00 * a11 - a01 * a10

    det = a00 * c00 + a01 * c01 + a02 * c02
    scale = jnp.maximum(jnp.max(jnp.abs(blocks), axis=(-2, -1)) ** 3, 1.0)
    ok = jnp.abs(det) > 1e-30 * scale
    safe_det = jnp.where(ok, det, 1.0)
    inv_det = 1.0 / safe_det

    # Adjugate is transpose of cofactor matrix.
    inv = jnp.stack(
        [
            jnp.stack([c00 * inv_det, c10 * inv_det, c20 * inv_det], axis=-1),
            jnp.stack([c01 * inv_det, c11 * inv_det, c21 * inv_det], axis=-1),
            jnp.stack([c02 * inv_det, c12 * inv_det, c22 * inv_det], axis=-1),
        ],
        axis=-2,
    )
    diag = jnp.diagonal(blocks, axis1=-2, axis2=-1)
    safe_diag = jnp.where(jnp.abs(diag) > 1e-30, 1.0 / jnp.where(jnp.abs(diag) > 1e-30, diag, 1.0), 1.0)
    diag_fallback = jnp.einsum("ni,ij->nij", safe_diag, jnp.eye(3, dtype=blocks.dtype))
    return jnp.where(ok[:, None, None], inv, diag_fallback)


@partial(jax.jit, static_argnums=(1,))
def _block_jacobi_from_csr_jit(
    A: CSRMatrix,
    block_size: int,
    rows: jax.Array | None,
    constrained_mask: jax.Array | None,
) -> jax.Array:
    blocks = extract_nodal_blocks_csr(A, block_size, rows=rows)
    n_nodes = blocks.shape[0]
    u = block_size
    if constrained_mask is not None:
        mask_2d = jnp.asarray(constrained_mask, dtype=jnp.bool_).reshape(n_nodes, u)
        keep = ~(mask_2d[:, :, None] | mask_2d[:, None, :])
        blocks = jnp.where(keep, blocks, jnp.asarray(0.0, dtype=blocks.dtype))
        eye_bool = jnp.eye(u, dtype=jnp.bool_)[None, :, :]
        diag_mask = mask_2d[:, :, None] & eye_bool
        blocks = jnp.where(diag_mask, jnp.asarray(1.0, dtype=blocks.dtype), blocks)
    if u == 2:
        return _invert_blocks_2x2(blocks)
    if u == 3:
        return _invert_blocks_3x3(blocks)
    return jnp.linalg.inv(blocks)


@partial(jax.jit, static_argnums=(3, 4, 5))
def _chebyshev_csr_setup_jit(
    A: CSRMatrix,
    diag_idx: jax.Array | None,
    constrained_mask: jax.Array | None,
    power_iters: int,
    safety_factor: float,
    eig_ratio: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    d = A.diagonal(diag_idx=diag_idx)
    one = jnp.asarray(1.0, dtype=d.dtype)
    mask = None if constrained_mask is None else jnp.asarray(constrained_mask, dtype=jnp.bool_)
    if mask is not None:
        d = jnp.where(mask, one, d)
    inv_diag = jnp.where(jnp.abs(d) > 1e-30, one / jnp.where(jnp.abs(d) > 1e-30, d, one), one)
    lam_raw = _estimate_lambda_max_jax(
        A.matvec, d, inv_diag, n_iters=power_iters, constrained_mask=mask
    )
    lam_max = lam_raw * jnp.asarray(safety_factor, dtype=d.dtype)
    lam_min = lam_max * jnp.asarray(eig_ratio, dtype=d.dtype)
    return inv_diag, lam_min, lam_max


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class BlockJacobiPreconditioner:
    """Nodal block-Jacobi preconditioner for vector fields ($U \\in \\{2, 3\\}$).

    Applies Dirichlet ``constrained_mask`` inside each $U \\times U$ nodal block
    before inversion (zeroing constrained rows/columns and setting constrained
    diagonal entries to ``1.0``) so roller and mixed nodal BCs invert cleanly.
    """

    inv_blocks: jax.Array

    def tree_flatten(self):
        return (self.inv_blocks,), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (inv_blocks,) = children
        return cls(inv_blocks=inv_blocks)

    @property
    def block_size(self) -> int:
        return int(self.inv_blocks.shape[-1])

    @classmethod
    def from_blocks(
        cls,
        blocks: jax.Array,
        constrained_mask: jax.Array | None = None,
    ) -> BlockJacobiPreconditioner | JacobiPreconditioner:
        """Build from nodal diagonal blocks of shape ``(V, U, U)``.

        Falls back to :class:`JacobiPreconditioner` when ``U == 1``.
        """
        blk = jnp.asarray(blocks)
        if blk.ndim != 3 or blk.shape[1] != blk.shape[2]:
            raise ValueError(f"blocks must have shape (V, U, U), got {blk.shape}")
        n_nodes, u, _ = blk.shape

        if u == 1:
            return JacobiPreconditioner.from_diagonal(
                blk[:, 0, 0], constrained_mask=constrained_mask
            )

        if constrained_mask is not None:
            mask_2d = jnp.asarray(constrained_mask, dtype=jnp.bool_).reshape(n_nodes, u)
            keep = ~(mask_2d[:, :, None] | mask_2d[:, None, :])
            blk = jnp.where(keep, blk, jnp.asarray(0.0, dtype=blk.dtype))
            eye_bool = jnp.eye(u, dtype=jnp.bool_)[None, :, :]
            diag_mask = mask_2d[:, :, None] & eye_bool
            blk = jnp.where(diag_mask, jnp.asarray(1.0, dtype=blk.dtype), blk)

        if u == 2:
            inv_blocks = _invert_blocks_2x2(blk)
        elif u == 3:
            inv_blocks = _invert_blocks_3x3(blk)
        else:
            inv_blocks = jnp.linalg.inv(blk)

        return cls(inv_blocks=inv_blocks)

    @classmethod
    def from_csr(
        cls,
        A: CSRMatrix,
        block_size: int = 1,
        rows: jax.Array | None = None,
        constrained_mask: jax.Array | None = None,
    ) -> BlockJacobiPreconditioner | JacobiPreconditioner:
        """Extract ``(V, U, U)`` nodal blocks from ``A`` and invert on GPU.

        Falls back to :class:`JacobiPreconditioner` when ``block_size == 1``.
        """
        u = int(block_size)
        if u == 1:
            return JacobiPreconditioner.from_csr(A, constrained_mask=constrained_mask)
        mask = None if constrained_mask is None else jnp.asarray(constrained_mask, dtype=jnp.bool_)
        inv_blocks = _block_jacobi_from_csr_jit(A, u, rows, mask)
        return cls(inv_blocks=inv_blocks)

    def apply(self, r: jax.Array) -> jax.Array:
        u = self.block_size
        return jnp.einsum("nij,nj->ni", self.inv_blocks, r.reshape(-1, u)).ravel()

    def __call__(self, r: jax.Array) -> jax.Array:
        return self.apply(r)


def _estimate_lambda_max_jax(
    matvec: Callable[[jax.Array], jax.Array],
    diag: jax.Array,
    inv_diag: jax.Array,
    n_iters: int = 12,
    constrained_mask: jax.Array | None = None,
) -> jax.Array:
    """Estimate $\\lambda_{\\max}(D^{-1} A)$ on GPU via symmetric Lanczos on $D^{-1/2} A D^{-1/2}$."""
    n = int(diag.shape[0])
    dtype = diag.dtype
    if n == 0:
        return jnp.asarray(1.0, dtype=dtype)

    m = max(1, min(int(n_iters), n))
    # Deterministic high-frequency pseudo-random starting vector covering all grid frequencies.
    idx = jnp.arange(n, dtype=jnp.uint32)
    h = (idx * jnp.uint32(2654435761)) ^ ((idx >> jnp.uint32(7)) * jnp.uint32(2246822519))
    v0 = (h & jnp.uint32(0xFFFF)).astype(dtype) / jnp.asarray(32768.0, dtype=dtype) - jnp.asarray(
        1.0, dtype=dtype
    )

    if constrained_mask is not None:
        mask = jnp.asarray(constrained_mask, dtype=jnp.bool_)
        v0 = jnp.where(mask, jnp.asarray(0.0, dtype=dtype), v0)

    d_abs = jnp.maximum(jnp.abs(diag), jnp.asarray(1e-30, dtype=dtype))
    inv_sqrt_d = jnp.sqrt(jnp.where(jnp.abs(diag) > 1e-30, 1.0 / d_abs, 1.0))
    if constrained_mask is not None:
        inv_sqrt_d = jnp.where(mask, jnp.asarray(0.0, dtype=dtype), inv_sqrt_d)

    v0_norm = jnp.linalg.norm(v0)
    has_free = v0_norm > jnp.asarray(1e-30, dtype=dtype)
    q0 = jnp.where(has_free, v0 / jnp.where(has_free, v0_norm, jnp.asarray(1.0, dtype=dtype)), jnp.zeros_like(v0))

    alphas = jnp.zeros((m,), dtype=dtype)
    betas = jnp.zeros((m,), dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    def body(j, state):
        q_prev, q_curr, beta_prev, a_arr, b_arr, stopped = state
        # Symmetrically scaled matvec: D^{-1/2} A D^{-1/2} q_curr
        w = inv_sqrt_d * matvec(inv_sqrt_d * q_curr)
        w = w - beta_prev * q_prev
        alpha = jnp.where(stopped, zero, jnp.dot(q_curr, w))
        w = w - alpha * q_curr
        beta = jnp.where(stopped, zero, jnp.linalg.norm(w))
        stop_next = stopped | (beta <= jnp.asarray(1e-14, dtype=dtype)) | (~jnp.isfinite(beta))
        safe_beta = jnp.where(stop_next, one, beta)
        q_next = jnp.where(stop_next, jnp.zeros_like(w), w / safe_beta)
        a_arr = a_arr.at[j].set(alpha)
        b_arr = b_arr.at[j].set(jnp.where(stop_next, zero, beta))
        return (q_curr, q_next, jnp.where(stop_next, zero, beta), a_arr, b_arr, stop_next)

    _, _, _, alphas, betas, _ = jax.lax.fori_loop(
        0, m, body, (jnp.zeros_like(q0), q0, zero, alphas, betas, ~has_free)
    )

    # Assemble tiny (m, m) symmetric tridiagonal Lanczos matrix and take max eigenvalue.
    T = jnp.diag(alphas)
    if m > 1:
        off = betas[:-1]
        T = T + jnp.diag(off, k=1) + jnp.diag(off, k=-1)
    eigvals = jnp.linalg.eigvalsh(T)
    lam_est = jnp.max(eigvals)
    lam_safe = jnp.where(
        has_free & jnp.isfinite(lam_est) & (lam_est > zero), lam_est, one
    )
    return jax.lax.stop_gradient(jnp.maximum(lam_safe, jnp.asarray(1e-12, dtype=dtype)))


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ChebyshevPreconditioner:
    """Symmetric degree-$k$ Chebyshev polynomial preconditioner for SPD operators.

    100% on-device and JAX-traceable (zero host transfers), supporting both
    :class:`CSRMatrix` and matrix-free callables. Because the polynomial
    $q_{k-1}(D^{-1}A) D^{-1}$ is strictly positive on $(0, \\beta]$ whenever
    $\\beta \\ge \\lambda_{\\max}(D^{-1}A)$, this preconditioner is provably SPD
    for PCG.
    """

    inv_diag: jax.Array
    lambda_min: jax.Array
    lambda_max: jax.Array
    degree: int = 3
    csr_matrix: CSRMatrix | None = None
    constrained_mask: jax.Array | None = None
    _matvec_fn: Callable[[jax.Array], jax.Array] | None = None

    def tree_flatten(self):
        children = (
            self.inv_diag,
            self.lambda_min,
            self.lambda_max,
            self.csr_matrix,
            self.constrained_mask,
        )
        aux_data = (int(self.degree), self._matvec_fn)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        degree, matvec_fn = aux_data
        inv_diag, lambda_min, lambda_max, csr_matrix, constrained_mask = children
        return cls(
            inv_diag=inv_diag,
            lambda_min=lambda_min,
            lambda_max=lambda_max,
            degree=degree,
            csr_matrix=csr_matrix,
            constrained_mask=constrained_mask,
            _matvec_fn=matvec_fn,
        )

    @classmethod
    def from_operator(
        cls,
        matvec: Callable[[jax.Array], jax.Array],
        diag: jax.Array,
        *,
        degree: int = 3,
        power_iters: int = 12,
        safety_factor: float = 1.1,
        eig_ratio: float = 0.06,
        constrained_mask: jax.Array | None = None,
    ) -> ChebyshevPreconditioner:
        """Build a Chebyshev preconditioner for a matrix-free SPD operator."""
        if degree < 1:
            raise ValueError(f"Chebyshev degree must be >= 1, got {degree}")
        d = jnp.asarray(diag)
        one = jnp.asarray(1.0, dtype=d.dtype)
        mask = None if constrained_mask is None else jnp.asarray(constrained_mask, dtype=jnp.bool_)
        if mask is not None:
            d = jnp.where(mask, one, d)
        inv_diag = jnp.where(jnp.abs(d) > 1e-30, one / jnp.where(jnp.abs(d) > 1e-30, d, one), one)
        lam_raw = _estimate_lambda_max_jax(
            matvec, d, inv_diag, n_iters=power_iters, constrained_mask=mask
        )
        lam_max = lam_raw * jnp.asarray(safety_factor, dtype=d.dtype)
        lam_min = lam_max * jnp.asarray(eig_ratio, dtype=d.dtype)
        return cls(
            inv_diag=inv_diag,
            lambda_min=lam_min,
            lambda_max=lam_max,
            degree=int(degree),
            csr_matrix=None,
            constrained_mask=mask,
            _matvec_fn=matvec,
        )

    @classmethod
    def from_csr(
        cls,
        A: CSRMatrix,
        diag_idx: jax.Array | None = None,
        *,
        degree: int = 3,
        power_iters: int = 12,
        safety_factor: float = 1.1,
        eig_ratio: float = 0.06,
        constrained_mask: jax.Array | None = None,
    ) -> ChebyshevPreconditioner:
        """Build a Chebyshev preconditioner directly on GPU from a :class:`CSRMatrix`."""
        if degree < 1:
            raise ValueError(f"Chebyshev degree must be >= 1, got {degree}")
        mask = None if constrained_mask is None else jnp.asarray(constrained_mask, dtype=jnp.bool_)
        inv_diag, lam_min, lam_max = _chebyshev_csr_setup_jit(
            A, diag_idx, mask, int(power_iters), float(safety_factor), float(eig_ratio)
        )
        return cls(
            inv_diag=inv_diag,
            lambda_min=lam_min,
            lambda_max=lam_max,
            degree=int(degree),
            csr_matrix=A,
            constrained_mask=mask,
            _matvec_fn=None,
        )

    def _matvec(self, x: jax.Array) -> jax.Array:
        if self.csr_matrix is not None:
            return self.csr_matrix.matvec(x)
        assert self._matvec_fn is not None
        return self._matvec_fn(x)

    def apply(self, r: jax.Array) -> jax.Array:
        """Apply degree-$k$ Chebyshev polynomial approximation of $A^{-1} r$."""
        dtype = r.dtype
        center = 0.5 * (self.lambda_max + self.lambda_min)
        half_width = 0.5 * (self.lambda_max - self.lambda_min)
        sigma1 = center / jnp.maximum(half_width, 1e-30)

        r_work = r if self.constrained_mask is None else jnp.where(self.constrained_mask, 0.0, r)

        # Degree 1 step: x_1 = (1 / center) D^{-1} r
        x_prev = jnp.zeros_like(r_work)
        x_curr = (self.inv_diag * r_work) / center

        rho_prev = jnp.asarray(1.0, dtype=dtype) / sigma1
        for _ in range(1, self.degree):
            rho_curr = 1.0 / (2.0 * sigma1 - rho_prev)
            res = r_work - self._matvec(x_curr)
            if self.constrained_mask is not None:
                res = jnp.where(self.constrained_mask, 0.0, res)
            x_next = (
                x_curr
                + (2.0 * rho_curr / half_width) * (self.inv_diag * res)
                + (rho_curr * rho_prev) * (x_curr - x_prev)
            )
            x_prev, x_curr = x_curr, x_next
            rho_prev = rho_curr

        if self.constrained_mask is not None:
            return jnp.where(self.constrained_mask, r * self.inv_diag, x_curr)
        return x_curr

    def __call__(self, r: jax.Array) -> jax.Array:
        return self.apply(r)


# ---------------------------------------------------------------------------
# First-Principles Smoothed Aggregation AMG (Vectorized Setup + GPU V-Cycle)
# ---------------------------------------------------------------------------


def _estimate_lambda_max_scipy(
    A: sp.csr_matrix,
    inv_diag: np.ndarray,
    n_iters: int = 15,
) -> float:
    """Fast host power iteration estimating $\\lambda_{\\max}(D^{-1} A)$."""
    n = A.shape[0]
    if n == 0:
        return 1.0
    active = inv_diag > 0.0
    if not np.any(active):
        return 1.0

    idx = np.arange(n, dtype=np.float64)
    v = np.sin(idx * 1.618033988749895 + 0.37) + 0.5 * np.cos(idx * 2.718281828459045)
    v[~active] = 0.0
    diag_abs = np.where(active, 1.0 / np.where(active, inv_diag, 1.0), 1.0)

    nrm = np.sqrt(float(np.dot(v, diag_abs * v)))
    if nrm <= 1e-30:
        return 1.0
    v /= nrm

    lam = 1.0
    for _ in range(n_iters):
        av = A @ v
        av[~active] = 0.0
        denom = float(np.dot(v, diag_abs * v))
        if denom > 1e-30:
            lam = abs(float(np.dot(v, av))) / denom
        y = inv_diag * av
        y_nrm = np.sqrt(max(float(np.dot(y, diag_abs * y)), 0.0))
        if y_nrm <= 1e-30:
            break
        v = y / y_nrm

    av = A @ v
    av[~active] = 0.0
    denom = float(np.dot(v, diag_abs * v))
    if denom > 1e-30:
        lam = abs(float(np.dot(v, av))) / denom
    return float(max(lam, 1e-12))


def _build_nodal_strength_graph(
    A: sp.csr_matrix,
    block_size: int,
    active_nodes: np.ndarray,
    theta: float,
    build_filtered: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, sp.csr_matrix]:
    """Return undirected strong nodal edges ``(u, v, weight)`` and optional filtered ``A_filt``."""
    n_dofs = A.shape[0]
    n_nodes = n_dofs // block_size
    if n_nodes <= 1 or A.nnz == 0:
        empty_i = np.empty((0,), dtype=np.int32)
        empty_f = np.empty((0,), dtype=np.float64)
        return empty_i, empty_i, empty_f, A

    rows = np.repeat(np.arange(n_dofs, dtype=np.int32), np.diff(A.indptr))
    cols = A.indices.astype(np.int32, copy=False)

    if block_size == 1:
        diag = np.abs(A.diagonal())
        vals = np.abs(A.data)
        off_active = (
            (rows != cols)
            & active_nodes[rows]
            & active_nodes[cols]
            & (diag[rows] > 0.0)
            & (diag[cols] > 0.0)
        )
        u = rows[off_active]
        v = cols[off_active]
        w = vals[off_active] / np.sqrt(diag[u] * diag[v])
        strong_off = w >= theta

        A_filt = A
        if build_filtered:
            weak_idx = np.flatnonzero(off_active)[~strong_off]
            if weak_idx.size > 0:
                keep_entry = np.ones(A.nnz, dtype=bool)
                keep_entry[weak_idx] = False
                lump = np.bincount(rows[weak_idx], weights=A.data[weak_idx], minlength=n_dofs)
                A_filt = sp.coo_matrix(
                    (A.data[keep_entry], (rows[keep_entry], cols[keep_entry])),
                    shape=A.shape,
                ).tocsr() + sp.diags(lump, format="csr")
                A_filt.eliminate_zeros()
        return u[strong_off], v[strong_off], w[strong_off], A_filt

    # Vector problem: compute Frobenius norm of each nodal U x U block in C/SciPy.
    r_blk = rows // block_size
    c_blk = cols // block_size
    B = sp.coo_matrix(
        (A.data * A.data, (r_blk, c_blk)), shape=(n_nodes, n_nodes)
    ).tocsr()
    B.sum_duplicates()
    B.data = np.sqrt(B.data)

    diag = B.diagonal()
    b_rows = np.repeat(np.arange(n_nodes, dtype=np.int32), np.diff(B.indptr))
    b_cols = B.indices.astype(np.int32, copy=False)
    mask = (
        (b_rows != b_cols)
        & active_nodes[b_rows]
        & active_nodes[b_cols]
        & (diag[b_rows] > 0.0)
        & (diag[b_cols] > 0.0)
    )
    u = b_rows[mask]
    v = b_cols[mask]
    w = B.data[mask] / np.sqrt(diag[u] * diag[v])
    strong = w >= theta

    A_filt = A
    if build_filtered and not np.all(strong):
        S_ind = sp.coo_matrix(
            (np.ones(int(np.count_nonzero(strong)), dtype=np.int8), (u[strong], v[strong])),
            shape=(n_nodes, n_nodes),
        ).tocsr()
        is_diag_blk = r_blk == c_blk
        off_nz = np.flatnonzero(~is_diag_blk)
        is_strong_nz = np.ones(A.nnz, dtype=bool)
        if off_nz.size > 0:
            is_strong_off = np.asarray(S_ind[r_blk[off_nz], c_blk[off_nz]]).ravel() != 0
            is_strong_nz[off_nz] = is_strong_off

        weak_nz = np.flatnonzero(~is_strong_nz)
        if weak_nz.size > 0:
            lump_r = rows[weak_nz]
            lump_c = r_blk[weak_nz] * block_size + (cols[weak_nz] % block_size)
            lump_v = A.data[weak_nz]
            keep_r = np.concatenate([rows[is_strong_nz], lump_r])
            keep_c = np.concatenate([cols[is_strong_nz], lump_c])
            keep_v = np.concatenate([A.data[is_strong_nz], lump_v])
            A_filt = sp.coo_matrix((keep_v, (keep_r, keep_c)), shape=A.shape).tocsr()
            A_filt.sum_duplicates()
            A_filt.eliminate_zeros()

    return u[strong], v[strong], w[strong], A_filt


def _vectorized_pairwise_matching(
    n_nodes: int,
    active_mask: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    max_rounds: int = 5,
) -> tuple[np.ndarray, int]:
    """Fast vectorized heavy-edge mutual-best-neighbor pairwise matching.

    Returns ``(agg_id, n_agg)`` where inactive nodes have ``agg_id == -1`` and
    active nodes are assigned compact aggregate IDs in ``0..n_agg - 1``.
    """
    partner = np.full(n_nodes, -1, dtype=np.int32)
    unmatched = active_mask.copy()

    if u.size > 0:
        # Symmetric deterministic tie-breaker guarantees w_tie(u, v) == w_tie(v, u)
        # so equal-weight grids always yield mutual local maxima with zero cycles.
        lo = np.minimum(u, v).astype(np.uint64)
        hi = np.maximum(u, v).astype(np.uint64)
        h = ((lo * np.uint64(2654435761)) ^ (hi * np.uint64(2246822519))) & np.uint64(0xFFFFFF)
        w_tie = w + 1e-8 * (h.astype(np.float64) / float(0x1000000))

        eu, ev, ew = u, v, w_tie
        for _ in range(max_rounds):
            keep = unmatched[eu] & unmatched[ev]
            if not np.any(keep):
                break
            eu = eu[keep]
            ev = ev[keep]
            ew = ew[keep]

            # Sort by (eu asc, ew desc) so first occurrence of each eu is its best neighbor.
            order = np.lexsort((-ew, eu))
            su = eu[order]
            sv = ev[order]
            first = np.empty(su.shape[0], dtype=bool)
            first[0] = True
            first[1:] = su[1:] != su[:-1]

            best_u = su[first]
            best_v = sv[first]

            best = np.full(n_nodes, -1, dtype=np.int32)
            best[best_u] = best_v

            # Mutual best pairs: best[u] == v and best[v] == u; take u < v once.
            mutual = (best[best_v] == best_u) & (best_u < best_v)
            if not np.any(mutual):
                break
            mu = best_u[mutual]
            mv = best_v[mutual]
            partner[mu] = mv
            partner[mv] = mu
            unmatched[mu] = False
            unmatched[mv] = False

    # Assign compact aggregate IDs to matched pairs and remaining active singletons.
    agg_id = np.full(n_nodes, -1, dtype=np.int32)
    active_idx = np.flatnonzero(active_mask)
    if active_idx.size == 0:
        return agg_id, 0

    is_pair_rep = active_mask & (partner > np.arange(n_nodes, dtype=np.int32))
    is_singleton = active_mask & (partner == -1)

    reps = np.flatnonzero(is_pair_rep | is_singleton)
    n_agg = int(reps.shape[0])
    agg_id[reps] = np.arange(n_agg, dtype=np.int32)

    pair_reps = np.flatnonzero(is_pair_rep)
    if pair_reps.size > 0:
        agg_id[partner[pair_reps]] = agg_id[pair_reps]

    return agg_id, n_agg


def _double_pairwise_aggregation(
    n_nodes: int,
    active_mask: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Two-pass vectorized heavy-edge pairwise aggregation (~4x coarsening)."""
    # Pass 1: pair fine nodes -> size-2 supernodes.
    g1, n1 = _vectorized_pairwise_matching(n_nodes, active_mask, u, v, w)
    if n1 <= 1 or u.size == 0:
        return g1, n1

    # Contract graph to Pass-1 supernodes in C/SciPy.
    gu = g1[u]
    gv = g1[v]
    inter = (gu >= 0) & (gv >= 0) & (gu != gv)
    if not np.any(inter):
        return g1, n1

    G1 = sp.coo_matrix((w[inter], (gu[inter], gv[inter])), shape=(n1, n1)).tocsr()
    G1.sum_duplicates()
    # Favor merging smaller supernodes (e.g. pass-1 singletons) for uniform size ~4.
    sizes1 = np.bincount(g1[active_mask], minlength=n1).astype(np.float64)
    g1_rows = np.repeat(np.arange(n1, dtype=np.int32), np.diff(G1.indptr))
    g1_cols = G1.indices.astype(np.int32, copy=False)
    g1_w = G1.data / np.sqrt(np.maximum(sizes1[g1_rows] * sizes1[g1_cols], 1.0))

    # Pass 2: pair supernodes -> size-3..4 aggregates.
    g2, n2 = _vectorized_pairwise_matching(
        n1, np.ones(n1, dtype=bool), g1_rows, g1_cols, g1_w
    )
    agg = np.full(n_nodes, -1, dtype=np.int32)
    agg[active_mask] = g2[g1[active_mask]]

    # Absorb any remaining singleton node into its strongest active neighbor's aggregate.
    sizes = np.bincount(agg[active_mask], minlength=n2)
    singleton_mask = active_mask & (sizes[np.maximum(agg, 0)] == 1)
    if np.any(singleton_mask) and u.size > 0:
        cand = singleton_mask[u] & (~singleton_mask[v]) & (agg[v] >= 0)
        if np.any(cand):
            cu = u[cand]
            cv = v[cand]
            cw = w[cand]
            order = np.lexsort((-cw, cu))
            scu = cu[order]
            scv = cv[order]
            first = np.empty(scu.shape[0], dtype=bool)
            first[0] = True
            first[1:] = scu[1:] != scu[:-1]
            agg[scu[first]] = agg[scv[first]]

            # Re-compact aggregate IDs after singleton absorption.
            used = np.unique(agg[active_mask])
            remap = np.full(n2, -1, dtype=np.int32)
            remap[used] = np.arange(used.shape[0], dtype=np.int32)
            agg[active_mask] = remap[agg[active_mask]]
            n2 = int(used.shape[0])

    return agg, n2


def _build_tentative_prolongator(
    agg_nodes: np.ndarray,
    n_agg: int,
    block_size: int,
    B: np.ndarray,
    dir_mask: np.ndarray | None = None,
) -> tuple[sp.csr_matrix, np.ndarray, int, np.ndarray | None]:
    """Construct orthonormalized tentative prolongator $P_0$ and coarse near-nullspace $B_c$.

    Uses vectorized per-aggregate Modified Gram-Schmidt via ``np.bincount``
    (zero Python loops over nodes or aggregates). Always preserves nodal
    ``block_size = k`` on coarse levels by marking any degenerate zero-norm
    coarse component (e.g. a pure roller-BC boundary aggregate) as an isolated
    inactive DOF in ``coarse_dir_mask`` rather than collapsing block structure.
    """
    n_dofs, k = B.shape
    B_work = B.astype(np.float64, copy=True)
    if dir_mask is not None:
        B_work[dir_mask, :] = 0.0

    dof_agg = np.repeat(agg_nodes, block_size)
    active_dof = dof_agg >= 0
    safe_agg = np.where(active_dof, dof_agg, 0)

    B_work[~active_dof, :] = 0.0

    Q = np.zeros_like(B_work)
    R = np.zeros((n_agg, k, k), dtype=np.float64)

    for j in range(k):
        v = B_work[:, j].copy()
        for i in range(j):
            dot = np.bincount(safe_agg, weights=Q[:, i] * v, minlength=n_agg)
            R[:, i, j] = dot
            v -= np.where(active_dof, dot[safe_agg] * Q[:, i], 0.0)
        nrm = np.sqrt(np.bincount(safe_agg, weights=v * v, minlength=n_agg))
        R[:, j, j] = nrm
        denom = nrm[safe_agg]
        Q[:, j] = np.where(
            active_dof & (denom > 1e-12),
            v / np.where(denom > 1e-12, denom, 1.0),
            0.0,
        )

    n_coarse = n_agg * k
    B_coarse = R.reshape(n_coarse, k)
    col_norms = np.diagonal(R, axis1=1, axis2=2).ravel()
    inactive_coarse = col_norms <= 1e-12
    coarse_dir_mask = inactive_coarse if np.any(inactive_coarse) else None

    active_rows = np.flatnonzero(active_dof)
    if active_rows.size == 0 or n_coarse == 0 or np.all(inactive_coarse):
        return (
            sp.csr_matrix((n_dofs, 0), dtype=np.float64),
            np.zeros((0, k), dtype=np.float64),
            k,
            None,
        )

    row_list = []
    col_list = []
    val_list = []
    base_col = dof_agg[active_rows] * k
    for j in range(k):
        qj = Q[active_rows, j]
        nz = np.abs(qj) > 1e-15
        if not np.any(nz):
            continue
        row_list.append(active_rows[nz])
        col_list.append(base_col[nz] + j)
        val_list.append(qj[nz])

    if not row_list:
        return (
            sp.csr_matrix((n_dofs, 0), dtype=np.float64),
            np.zeros((0, k), dtype=np.float64),
            k,
            None,
        )

    P0 = sp.coo_matrix(
        (
            np.concatenate(val_list),
            (np.concatenate(row_list), np.concatenate(col_list)),
        ),
        shape=(n_dofs, n_coarse),
        dtype=np.float64,
    ).tocsr()
    P0.sum_duplicates()
    return P0, B_coarse, k, coarse_dir_mask


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _AMGLevel:
    """Single GPU level in a :class:`SmoothedAggregationAMG` V-cycle hierarchy."""

    A: CSRMatrix
    P: CSRMatrix
    R: CSRMatrix
    omega_inv_diag: jax.Array

    def tree_flatten(self):
        return (self.A, self.P, self.R, self.omega_inv_diag), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SmoothedAggregationAMG:
    """First-principles Smoothed Aggregation Algebraic Multigrid V-cycle preconditioner.

    Setup runs in vectorized NumPy/SciPy (zero Python per-node loops) and
    uploads the entire hierarchy + pre-factored coarsest Cholesky factor to GPU.
    Application ``apply(r)`` executes a strictly SPD symmetric V-cycle 100% on
    GPU inside ``jax.jit`` with zero host transfers.
    """

    levels: tuple[_AMGLevel, ...]
    coarse_cho_factor: jax.Array
    dirichlet_mask: jax.Array
    dirichlet_inv_diag: jax.Array
    smooth_steps: int = 1

    def tree_flatten(self):
        children = (
            self.levels,
            self.coarse_cho_factor,
            self.dirichlet_mask,
            self.dirichlet_inv_diag,
        )
        aux_data = (int(self.smooth_steps),)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (smooth_steps,) = aux_data
        levels, coarse_cho_factor, dirichlet_mask, dirichlet_inv_diag = children
        return cls(
            levels=levels,
            coarse_cho_factor=coarse_cho_factor,
            dirichlet_mask=dirichlet_mask,
            dirichlet_inv_diag=dirichlet_inv_diag,
            smooth_steps=smooth_steps,
        )

    @property
    def num_levels(self) -> int:
        return len(self.levels) + 1

    @classmethod
    def from_csr(
        cls,
        A: CSRMatrix,
        block_size: int = 1,
        constrained_mask: np.ndarray | jax.Array | None = None,
        near_nullspace: np.ndarray | None = None,
        max_coarse_size: int = 256,
        theta: float = 0.08,
        smooth_steps: int = 1,
        omega: float = 4.0 / 3.0,
        max_levels: int = 12,
    ) -> SmoothedAggregationAMG:
        """Build a Smoothed Aggregation AMG hierarchy from a symmetric SPD :class:`CSRMatrix`.

        Parameters
        ----------
        A : CSRMatrix
            Symmetric positive-definite sparse matrix (may contain in-place
            zeroed Dirichlet rows/columns).
        block_size : int, default 1
            Number of DOFs per mesh node ($U = 1$ scalar, $U \\in \\{2, 3\\}$ vector).
        constrained_mask : array-like of bool, optional
            Explicit boolean mask of Dirichlet DOFs. In addition to this mask,
            structurally isolated diagonal-only rows after ``eliminate_zeros()``
            are automatically detected and isolated.
        near_nullspace : np.ndarray, optional
            Near-nullspace matrix of shape ``(n_dofs, k)``. Defaults to
            per-component constant vectors (translations).
        max_coarse_size : int, default 256
            Coarsen until coarse size ``<= max_coarse_size`` (or coarsening stalls).
        theta : float, default 0.08
            Symmetric strength-of-connection threshold.
        smooth_steps : int, default 1
            Number of symmetric pre- and post-smoothing damped-Jacobi steps.
        omega : float, default 4/3
            Prolongator smoothing and damped-Jacobi damping parameter
            (clamped safely $< 1.8$ for guaranteed SPD V-cycle).
        """
        block_size = int(block_size)
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if smooth_steps < 1:
            raise ValueError(f"smooth_steps must be >= 1, got {smooth_steps}")

        A_sc = A.to_scipy_csr().astype(np.float64)
        A_sc.sum_duplicates()
        A_sc.eliminate_zeros()
        A_sc.sort_indices()
        n_dofs = A_sc.shape[0]

        if n_dofs % block_size != 0:
            raise ValueError(
                f"n_dofs ({n_dofs}) must be divisible by block_size ({block_size})"
            )

        # Detect Dirichlet DOFs from both explicit mask and structural isolation.
        dir_mask = np.zeros(n_dofs, dtype=bool)
        if constrained_mask is not None:
            dir_mask |= np.asarray(constrained_mask, dtype=bool).ravel()

        row_nnz = np.diff(A_sc.indptr)
        diag_0 = A_sc.diagonal()
        # A row with <= 1 nonzero whose sole entry is on the diagonal is decoupled (Dirichlet).
        isolated = row_nnz == 0
        single_nz = np.flatnonzero(row_nnz == 1)
        if single_nz.size > 0:
            sole_col = A_sc.indices[A_sc.indptr[single_nz]]
            isolated[single_nz] = sole_col == single_nz
        dir_mask |= isolated

        dir_inv_diag = np.where(
            dir_mask & (np.abs(diag_0) > 1e-30),
            1.0 / np.where(np.abs(diag_0) > 1e-30, diag_0, 1.0),
            1.0,
        )

        # Zero out Dirichlet rows/cols in working fine operator so P has exact 0 on Dirichlet rows.
        if np.any(dir_mask):
            free_indicator = (~dir_mask).astype(np.float64)
            F_diag = sp.diags(free_indicator, format="csr")
            A_work = (F_diag @ A_sc @ F_diag).tocsr()
            A_work.eliminate_zeros()
            A_work.sort_indices()
        else:
            A_work = A_sc

        # Initialize near-nullspace B (n_dofs, k).
        if near_nullspace is not None:
            B = np.asarray(near_nullspace, dtype=np.float64)
            if B.ndim == 1:
                B = B[:, None]
            if B.shape[0] != n_dofs:
                raise ValueError(
                    f"near_nullspace must have {n_dofs} rows, got {B.shape[0]}"
                )
        else:
            B = np.zeros((n_dofs, block_size), dtype=np.float64)
            for c in range(block_size):
                B[c::block_size, c] = 1.0

        # Build hierarchy levels.
        gpu_levels: list[_AMGLevel] = []
        A_curr = A_work
        b_curr = block_size
        dir_curr: np.ndarray | None = dir_mask
        omega_smooth = float(np.clip(omega, 0.1, 1.75))

        for level_idx in range(max_levels - 1):
            n_curr = A_curr.shape[0]
            if dir_curr is not None:
                n_free = int(np.count_nonzero(~dir_curr))
            else:
                n_free = n_curr

            if n_free <= max_coarse_size or n_curr <= max_coarse_size:
                break

            diag_curr = A_curr.diagonal()
            if dir_curr is not None:
                free_dof = (~dir_curr) & (diag_curr > 1e-30)
            else:
                free_dof = diag_curr > 1e-30

            inv_diag_curr = np.where(
                free_dof, 1.0 / np.where(free_dof, diag_curr, 1.0), 0.0
            )
            lam_max = _estimate_lambda_max_scipy(A_curr, inv_diag_curr, n_iters=15)
            # Safety factor 1.05 guarantees omega_s * lambda_max < 2 -> strictly SPD smoother.
            omega_eff = omega_smooth / (1.05 * lam_max)

            n_nodes_curr = n_curr // b_curr
            active_nodes = free_dof.reshape(n_nodes_curr, b_curr).any(axis=1)

            # Filter prolongator smoother only on denser coarse stencils to cap fill-in
            # without sacrificing fine-level Q1 diagonal couplings.
            avg_nnz_per_dof = A_curr.nnz / max(n_free, 1)
            need_filter = (level_idx >= 1) and (avg_nnz_per_dof > 22.0 * b_curr)
            u_e, v_e, w_e, A_filt = _build_nodal_strength_graph(
                A_curr, b_curr, active_nodes, theta=theta, build_filtered=need_filter
            )
            agg_nodes, n_agg = _double_pairwise_aggregation(
                n_nodes_curr, active_nodes, u_e, v_e, w_e
            )
            if n_agg == 0:
                break

            P0, B_next, b_next, dir_next = _build_tentative_prolongator(
                agg_nodes, n_agg, b_curr, B, dir_mask=dir_curr
            )
            n_coarse = P0.shape[1]
            n_coarse_free = (
                n_coarse
                if dir_next is None
                else int(np.count_nonzero(~dir_next))
            )
            if n_coarse == 0 or n_coarse_free == 0 or n_coarse_free >= int(0.85 * n_free):
                break

            # Prolongator smoothing using strength-filtered A_filt to prevent coarse fill-in.
            lam_filt = (
                lam_max
                if A_filt is A_curr
                else _estimate_lambda_max_scipy(A_filt, inv_diag_curr, n_iters=12)
            )
            omega_prol = omega_smooth / (1.05 * lam_filt)
            D_inv_sp = sp.diags(inv_diag_curr, format="csr")
            P = (P0 - omega_prol * (D_inv_sp @ (A_filt @ P0))).tocsr()
            P.eliminate_zeros()

            R = P.T.tocsr()
            A_next = (R @ (A_curr @ P)).tocsr()
            A_next = 0.5 * (A_next + A_next.T)
            A_next.eliminate_zeros()

            # Upload level operators to GPU.
            gpu_levels.append(
                _AMGLevel(
                    A=CSRMatrix.from_scipy(A_curr, dtype=jnp.float64),
                    P=CSRMatrix.from_scipy(P, dtype=jnp.float64),
                    R=CSRMatrix.from_scipy(R, dtype=jnp.float64),
                    omega_inv_diag=jnp.asarray(omega_eff * inv_diag_curr, dtype=jnp.float64),
                )
            )

            A_curr = A_next
            B = B_next
            b_curr = b_next
            dir_curr = dir_next

        # Pre-factor coarsest operator with Cholesky on host (tiny matrix <= max_coarse_size),
        # then upload the Cholesky factor L to GPU for instant triangular solves.
        A_coarse_dense = A_curr.toarray().astype(np.float64, copy=False)
        A_coarse_dense = 0.5 * (A_coarse_dense + A_coarse_dense.T)
        if dir_curr is not None and np.any(dir_curr):
            A_coarse_dense[dir_curr, :] = 0.0
            A_coarse_dense[:, dir_curr] = 0.0
            A_coarse_dense[dir_curr, dir_curr] = 1.0

        n_c = A_coarse_dense.shape[0]
        if n_c == 0:
            L_coarse = np.zeros((0, 0), dtype=np.float64)
        else:
            L_coarse = _safe_cholesky_lower(A_coarse_dense)

        return cls(
            levels=tuple(gpu_levels),
            coarse_cho_factor=jnp.asarray(L_coarse, dtype=jnp.float64),
            dirichlet_mask=jnp.asarray(dir_mask, dtype=jnp.bool_),
            dirichlet_inv_diag=jnp.asarray(dir_inv_diag, dtype=jnp.float64),
            smooth_steps=int(smooth_steps),
        )

    def _vcycle(self, level_idx: int, r: jax.Array) -> jax.Array:
        if level_idx == len(self.levels):
            if self.coarse_cho_factor.shape[0] == 0:
                return jnp.zeros_like(r)
            return jax.scipy.linalg.cho_solve((self.coarse_cho_factor, True), r)

        lvl = self.levels[level_idx]
        w_inv_d = lvl.omega_inv_diag

        # Pre-smoothing (nu steps starting from x = 0).
        x = w_inv_d * r
        for _ in range(1, self.smooth_steps):
            x = x + w_inv_d * (r - lvl.A.matvec(x))

        # Coarse-grid correction.
        res = r - lvl.A.matvec(x)
        r_c = lvl.R.matvec(res)
        e_c = self._vcycle(level_idx + 1, r_c)
        x = x + lvl.P.matvec(e_c)

        # Post-smoothing (nu steps, strictly symmetric with pre-smoothing).
        for _ in range(self.smooth_steps):
            x = x + w_inv_d * (r - lvl.A.matvec(x))

        return x

    def apply(self, r: jax.Array) -> jax.Array:
        """Apply one symmetric SPD AMG V-cycle completely on GPU."""
        r_free = jnp.where(self.dirichlet_mask, jnp.asarray(0.0, dtype=r.dtype), r)
        z_free = self._vcycle(0, r_free)
        return jnp.where(self.dirichlet_mask, r * self.dirichlet_inv_diag, z_free)

    def __call__(self, r: jax.Array) -> jax.Array:
        return self.apply(r)


def _safe_cholesky_lower(A_dense: np.ndarray) -> np.ndarray:
    """Compute lower Cholesky factor with progressive diagonal regularization fallback."""
    max_diag = float(np.max(np.abs(np.diag(A_dense)))) if A_dense.size else 1.0
    scale = max(max_diag, 1.0)
    for reg in (0.0, 1e-12, 1e-10, 1e-8, 1e-6):
        try:
            mat = A_dense if reg == 0.0 else A_dense + (reg * scale) * np.eye(A_dense.shape[0])
            L, _ = spla.cho_factor(mat, lower=True, check_finite=False)
            return np.tril(L)
        except spla.LinAlgError:
            continue
    # Ultimate SPD fallback via eigendecomposition clipping.
    eigvals, eigvecs = np.linalg.eigh(A_dense)
    eigvals = np.maximum(eigvals, 1e-12 * scale)
    spd = (eigvecs * eigvals) @ eigvecs.T
    L, _ = spla.cho_factor(spd, lower=True, check_finite=False)
    return np.tril(L)
