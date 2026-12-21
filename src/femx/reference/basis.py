"""Pure-JAX trial and test finite element bases, ML basis parameterizations, and C^2 validation.

Supports both standard Lagrange elements and machine-learned Petrov-Galerkin trial
spaces (a-priori, element-feature conditioned, or solution-dependent) with:
- 1-to-1 nodal bubble enrichment (exact C^0 conformity, Kronecker delta, partition of unity)
- Element-interior bubble enrichment DOFs (compatible with local Schur static condensation)
- Vertex-shifted nodal Partition-of-Unity (PU) enrichment DOFs
- Analytical mock learned bases via ``MockLearnedBasis`` (exact polynomial/multiscale reproduction)
- Framework-agnostic custom JAX callables via ``CustomTrialBasis``
- Strict second-order parametric derivative validation (``validate_learned_basis``)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import inspect
import math
from typing import Any, Callable, Literal, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .elements import (
    CellType,
    ReferenceElement,
    _get_1d_vandermonde_inv,
    _get_hex_node_indices,
    _get_quad_node_indices,
    _get_simplex_vandermonde_inv,
    _homogenized_jacobi_coeffs,
    get_reference_element,
)
from .quadrature import make_quadrature


# ---------------------------------------------------------------------------
# Pure-JAX reference Lagrange evaluators (single point xi: (P,) -> (N,))
# ---------------------------------------------------------------------------

def _lagrange_1d_p1_pt(t: jax.Array) -> jax.Array:
    return jnp.stack([0.5 * (1.0 - t), 0.5 * (1.0 + t)])


def _lagrange_1d_p2_pt(t: jax.Array) -> jax.Array:
    # VTK ordering: [-1, +1, 0]
    return jnp.stack([0.5 * t * (t - 1.0), 0.5 * t * (t + 1.0), 1.0 - t * t])


def _lagrange_1d_general_pt(t: jax.Array, degree: int) -> jax.Array:
    p = int(degree)
    if p == 1:
        return _lagrange_1d_p1_pt(t)
    if p == 2:
        return _lagrange_1d_p2_pt(t)
    vals: list[jax.Array] = [
        jnp.asarray(math.sqrt(0.5), dtype=t.dtype),
        t * math.sqrt(1.5),
    ]
    p_prev2 = jnp.asarray(1.0, dtype=t.dtype)
    p_prev1 = t
    for k in range(2, p + 1):
        c1 = (2.0 * k - 1.0) / k
        c2 = (k - 1.0) / k
        p_cur = c1 * t * p_prev1 - c2 * p_prev2
        vals.append(p_cur * math.sqrt((2.0 * k + 1.0) * 0.5))
        p_prev2, p_prev1 = p_prev1, p_cur
    V_pt = jnp.stack(vals)
    C_np = _get_1d_vandermonde_inv(p)
    return jnp.dot(V_pt, jnp.asarray(C_np, dtype=t.dtype))


def _eval_homogenized_jacobi_pt_jax(
    a: jax.Array, b: jax.Array, max_deg: int, alpha: int, beta: int = 0
) -> list[jax.Array]:
    m = int(max_deg)
    one = jnp.asarray(1.0, dtype=a.dtype)
    if m == 0:
        return [one]
    c_a = 0.5 * (alpha + beta + 2.0)
    c_b = 0.5 * (alpha - beta)
    p1 = c_a * a + c_b * b
    out: list[jax.Array] = [one, p1]
    b2 = b * b
    for idx, (ka, kb, kc) in enumerate(_homogenized_jacobi_coeffs(m, alpha, beta), start=1):
        p_next = (ka * a + kb * b) * out[idx] - kc * b2 * out[idx - 1]
        out.append(p_next)
    return out


def _eval_pkd_triangle_pt_jax(xi: jax.Array, degree: int) -> jax.Array:
    p = int(degree)
    r, s = xi[0], xi[1]
    a1 = 2.0 * r + s - 1.0
    b1 = 1.0 - s
    a2 = 2.0 * s - 1.0
    one = jnp.asarray(1.0, dtype=xi.dtype)

    P1 = _eval_homogenized_jacobi_pt_jax(a1, b1, p, 0, 0)
    modes: list[jax.Array] = []
    for i in range(p + 1):
        max_j = p - i
        P2 = _eval_homogenized_jacobi_pt_jax(a2, one, max_j, 2 * i + 1, 0)
        p1_i = P1[i]
        for j in range(max_j + 1):
            norm = math.sqrt(2.0 * (2 * i + 1) * (i + j + 1))
            modes.append(norm * p1_i * P2[j])
    return jnp.stack(modes)


def _eval_pkd_tet_pt_jax(xi: jax.Array, degree: int) -> jax.Array:
    p = int(degree)
    r, s, t = xi[0], xi[1], xi[2]
    a1 = 2.0 * r + s + t - 1.0
    b1 = 1.0 - s - t
    a2 = 2.0 * s + t - 1.0
    b2 = 1.0 - t
    a3 = 2.0 * t - 1.0
    one = jnp.asarray(1.0, dtype=xi.dtype)

    P1 = _eval_homogenized_jacobi_pt_jax(a1, b1, p, 0, 0)
    P3_by_sum = [
        _eval_homogenized_jacobi_pt_jax(a3, one, p - m, 2 * m + 2, 0)
        for m in range(p + 1)
    ]
    modes: list[jax.Array] = []
    for i in range(p + 1):
        max_jk = p - i
        P2 = _eval_homogenized_jacobi_pt_jax(a2, b2, max_jk, 2 * i + 1, 0)
        p1_i = P1[i]
        for j in range(max_jk + 1):
            max_k = max_jk - j
            P3 = P3_by_sum[i + j]
            p12 = p1_i * P2[j]
            for k in range(max_k + 1):
                norm = math.sqrt(2.0 * (2 * i + 1) * (i + j + 1) * (2 * i + 2 * j + 2 * k + 3))
                modes.append(norm * p12 * P3[k])
    return jnp.stack(modes)


_QUAD_P1_IX = (0, 1, 1, 0)
_QUAD_P1_IY = (0, 0, 1, 1)
_QUAD_P2_IX = (0, 1, 1, 0, 2, 1, 2, 0, 2)
_QUAD_P2_IY = (0, 0, 1, 1, 0, 2, 1, 2, 2)

_HEX_P1_IX = (0, 1, 1, 0, 0, 1, 1, 0)
_HEX_P1_IY = (0, 0, 1, 1, 0, 0, 1, 1)
_HEX_P1_IZ = (0, 0, 0, 0, 1, 1, 1, 1)

_HEX_P2_IX = (
    0, 1, 1, 0, 0, 1, 1, 0,
    2, 1, 2, 0, 2, 1, 2, 0, 0, 1, 1, 0,
    0, 1, 2, 2, 2, 2, 2,
)
_HEX_P2_IY = (
    0, 0, 1, 1, 0, 0, 1, 1,
    0, 2, 1, 2, 0, 2, 1, 2, 0, 0, 1, 1,
    2, 2, 0, 1, 2, 2, 2,
)
_HEX_P2_IZ = (
    0, 0, 0, 0, 1, 1, 1, 1,
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    2, 2, 2, 2, 0, 1, 2,
)


def lagrange_phi_point_jax(cell_type: CellType, degree: int, xi: jax.Array) -> jax.Array:
    """Evaluate Lagrange shape functions at a single reference point ``xi`` of shape ``(P,)``."""
    deg = int(degree)
    if deg < 1:
        raise ValueError(f"Expected degree >= 1, got {degree}.")

    if cell_type == CellType.INTERVAL:
        return _lagrange_1d_general_pt(xi[0], deg)

    if cell_type == CellType.TRIANGLE:
        if deg == 1:
            r, s = xi[0], xi[1]
            return jnp.stack([1.0 - r - s, r, s])
        if deg == 2:
            r, s = xi[0], xi[1]
            l0 = 1.0 - r - s
            l1 = r
            l2 = s
            return jnp.stack([
                l0 * (2.0 * l0 - 1.0),
                l1 * (2.0 * l1 - 1.0),
                l2 * (2.0 * l2 - 1.0),
                4.0 * l0 * l1,
                4.0 * l1 * l2,
                4.0 * l2 * l0,
            ])
        V_pt = _eval_pkd_triangle_pt_jax(xi, deg)
        C_np = _get_simplex_vandermonde_inv(CellType.TRIANGLE, deg)
        return jnp.dot(V_pt, jnp.asarray(C_np, dtype=xi.dtype))

    if cell_type == CellType.QUAD:
        if deg == 1:
            px = _lagrange_1d_p1_pt(xi[0])
            py = _lagrange_1d_p1_pt(xi[1])
            return px[jnp.asarray(_QUAD_P1_IX)] * py[jnp.asarray(_QUAD_P1_IY)]
        if deg == 2:
            px = _lagrange_1d_p2_pt(xi[0])
            py = _lagrange_1d_p2_pt(xi[1])
            return px[jnp.asarray(_QUAD_P2_IX)] * py[jnp.asarray(_QUAD_P2_IY)]
        ix, iy, _, _, _ = _get_quad_node_indices(deg)
        px = _lagrange_1d_general_pt(xi[0], deg)
        py = _lagrange_1d_general_pt(xi[1], deg)
        return px[jnp.asarray(ix)] * py[jnp.asarray(iy)]

    if cell_type == CellType.TETRAHEDRON:
        if deg == 1:
            r, s, t = xi[0], xi[1], xi[2]
            return jnp.stack([1.0 - r - s - t, r, s, t])
        if deg == 2:
            r, s, t = xi[0], xi[1], xi[2]
            l0 = 1.0 - r - s - t
            l1, l2, l3 = r, s, t
            return jnp.stack([
                l0 * (2.0 * l0 - 1.0),
                l1 * (2.0 * l1 - 1.0),
                l2 * (2.0 * l2 - 1.0),
                l3 * (2.0 * l3 - 1.0),
                4.0 * l0 * l1,
                4.0 * l1 * l2,
                4.0 * l2 * l0,
                4.0 * l0 * l3,
                4.0 * l1 * l3,
                4.0 * l2 * l3,
            ])
        V_pt = _eval_pkd_tet_pt_jax(xi, deg)
        C_np = _get_simplex_vandermonde_inv(CellType.TETRAHEDRON, deg)
        return jnp.dot(V_pt, jnp.asarray(C_np, dtype=xi.dtype))

    if cell_type == CellType.HEXAHEDRON:
        if deg == 1:
            px = _lagrange_1d_p1_pt(xi[0])
            py = _lagrange_1d_p1_pt(xi[1])
            pz = _lagrange_1d_p1_pt(xi[2])
            return (
                px[jnp.asarray(_HEX_P1_IX)]
                * py[jnp.asarray(_HEX_P1_IY)]
                * pz[jnp.asarray(_HEX_P1_IZ)]
            )
        if deg == 2:
            px = _lagrange_1d_p2_pt(xi[0])
            py = _lagrange_1d_p2_pt(xi[1])
            pz = _lagrange_1d_p2_pt(xi[2])
            return (
                px[jnp.asarray(_HEX_P2_IX)]
                * py[jnp.asarray(_HEX_P2_IY)]
                * pz[jnp.asarray(_HEX_P2_IZ)]
            )
        ix, iy, iz, _, _, _, _ = _get_hex_node_indices(deg)
        px = _lagrange_1d_general_pt(xi[0], deg)
        py = _lagrange_1d_general_pt(xi[1], deg)
        pz = _lagrange_1d_general_pt(xi[2], deg)
        return (
            px[jnp.asarray(ix)]
            * py[jnp.asarray(iy)]
            * pz[jnp.asarray(iz)]
        )

    raise ValueError(f"Unsupported cell_type={cell_type}, degree={degree}.")


def reference_bubble_jax(cell_type: CellType, xi: jax.Array) -> jax.Array:
    """Smooth interior bubble function ``b(xi)`` vanishing identically on ``dK_hat`` with ``max b = 1``."""
    if cell_type == CellType.INTERVAL:
        return 1.0 - xi[0] * xi[0]
    if cell_type == CellType.QUAD:
        return (1.0 - xi[0] * xi[0]) * (1.0 - xi[1] * xi[1])
    if cell_type == CellType.HEXAHEDRON:
        return (
            (1.0 - xi[0] * xi[0])
            * (1.0 - xi[1] * xi[1])
            * (1.0 - xi[2] * xi[2])
        )
    if cell_type == CellType.TRIANGLE:
        l0 = 1.0 - xi[0] - xi[1]
        return 27.0 * l0 * xi[0] * xi[1]
    if cell_type == CellType.TETRAHEDRON:
        l0 = 1.0 - xi[0] - xi[1] - xi[2]
        return 256.0 * l0 * xi[0] * xi[1] * xi[2]
    raise ValueError(f"Unsupported cell_type: {cell_type}.")


def nodal_bubble_jax(cell_type: CellType, degree: int, xi: jax.Array) -> jax.Array:
    """Bubble vanishing on ``dK_hat`` AND at any interior reference node."""
    b = reference_bubble_jax(cell_type, xi)
    if degree == 2 and cell_type in (CellType.INTERVAL, CellType.QUAD, CellType.HEXAHEDRON):
        return b * jnp.sum(xi * xi)
    if degree >= 3:
        ref = get_reference_element(cell_type, degree)
        if ref.cell_interior_local_nodes:
            int_pts = jnp.asarray(
                ref.reference_nodes[list(ref.cell_interior_local_nodes)], dtype=xi.dtype
            )
            diff_sq = jnp.sum((xi[None, :] - int_pts) ** 2, axis=-1)
            return b * jnp.prod(diff_sq)
    return b


def _centered_coords(cell_type: CellType, xi: jax.Array) -> jax.Array:
    """Shift reference coordinates so the cell centroid sits at the origin."""
    if cell_type == CellType.TRIANGLE:
        return 3.0 * (xi - jnp.array([1.0 / 3.0, 1.0 / 3.0], dtype=jnp.float64))
    if cell_type == CellType.TETRAHEDRON:
        return 4.0 * (xi - jnp.array([0.25, 0.25, 0.25], dtype=jnp.float64))
    return xi


def _monomial_exponents(
    dim: int,
    count: int,
    *,
    include_constant: bool = False,
    min_degree: int | None = None,
    min_max_coord_degree: int = 0,
) -> tuple[tuple[int, ...], ...]:
    """Generate ``count`` multi-indices of increasing total degree in ``dim`` variables."""
    if count <= 0:
        return ()
    exps: list[tuple[int, ...]] = []
    deg = (0 if include_constant else 1) if min_degree is None else int(min_degree)
    min_coord = int(min_max_coord_degree)
    while len(exps) < count:
        if dim == 1:
            cand = (deg,)
            if max(cand) >= min_coord:
                exps.append(cand)
        elif dim == 2:
            for i in range(deg, -1, -1):
                cand = (i, deg - i)
                if max(cand) >= min_coord:
                    exps.append(cand)
                    if len(exps) >= count:
                        break
        elif dim == 3:
            for i in range(deg, -1, -1):
                for j in range(deg - i, -1, -1):
                    cand = (i, j, deg - i - j)
                    if max(cand) >= min_coord:
                        exps.append(cand)
                        if len(exps) >= count:
                            break
                if len(exps) >= count:
                    break
        else:
            raise ValueError(f"Unsupported dim={dim}.")
        deg += 1
    return tuple(exps[:count])


def _eval_monomials(x: jax.Array, exponents: tuple[tuple[int, ...], ...]) -> jax.Array:
    """Evaluate monomial basis at a single point ``x`` of shape ``(P,)`` -> ``(K,)``."""
    vals = []
    for exp in exponents:
        term = jnp.asarray(1.0, dtype=jnp.float64)
        for d, power in enumerate(exp):
            if power == 1:
                term = term * x[d]
            elif power > 1:
                term = term * (x[d] ** power)
        vals.append(term)
    return jnp.stack(vals)


def _build_completeness_projector(
    ref_nodes: np.ndarray,
    *,
    enforce_linear: bool,
) -> jax.Array:
    """Build ``(N, N)`` orthogonal projector enforcing PU (and optionally linear completeness)."""
    n_nodes, dim = ref_nodes.shape
    cols = [np.ones((n_nodes, 1), dtype=np.float64)]
    if enforce_linear:
        if n_nodes <= dim + 1:
            raise ValueError(
                f"Cannot enforce linear completeness on a cell with N={n_nodes} nodes in D={dim} "
                f"(requires N > D + 1; use Q1/Q2/P2 or add interior bubbles instead)."
            )
        cols.append(ref_nodes.astype(np.float64))
    A = np.hstack(cols)  # (N, 1) or (N, 1 + D)
    Q, _ = np.linalg.qr(A, mode="reduced")
    P = np.eye(n_nodes, dtype=np.float64) - Q @ Q.T
    return jnp.asarray(P, dtype=jnp.float64)


# ---------------------------------------------------------------------------
# Pure-JAX MLP helper (framework-agnostic pytree, zero external dependencies)
# ---------------------------------------------------------------------------

def _init_mlp_params(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    *,
    seed: int = 0,
    output_scale: float = 0.05,
) -> dict[str, Any]:
    """Initialize a smooth pure-JAX MLP with small non-zero output weights (C^2 Hessian > 0)."""
    rng = np.random.default_rng(seed)
    dims = [int(in_dim), *(int(h) for h in hidden_dims), int(out_dim)]
    layers: list[dict[str, jax.Array]] = []
    for idx in range(len(dims) - 1):
        fan_in, fan_out = dims[idx], dims[idx + 1]
        is_last = idx == len(dims) - 2
        std = (
            float(output_scale) / np.sqrt(max(fan_in, 1))
            if is_last
            else np.sqrt(2.0 / max(fan_in + fan_out, 1))
        )
        W = rng.normal(0.0, std, size=(fan_in, fan_out)).astype(np.float64)
        # Small non-zero hidden biases ensure asymmetric curvature across symmetric quadrature points.
        b = (
            rng.normal(0.0, 0.1 * std, size=(fan_out,)).astype(np.float64)
            if is_last
            else rng.uniform(-0.25, 0.25, size=(fan_out,)).astype(np.float64)
        )
        layers.append({"W": jnp.asarray(W, dtype=jnp.float64), "b": jnp.asarray(b, dtype=jnp.float64)})
    return {"layers": layers}


def _apply_mlp(
    x: jax.Array,
    params: dict[str, Any],
    activation: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    h = x
    layers = params["layers"]
    for layer in layers[:-1]:
        h = activation(h @ layer["W"] + layer["b"])
    last = layers[-1]
    return h @ last["W"] + last["b"]


def _extract_solution_features(
    u_e: jax.Array | None, n_lagrange: int, n_dofs_per_node: int, n_components: int
) -> jax.Array:
    """Extract smooth, bounded element-level solution features from ``u_e`` of shape ``(N_nodal, U)``."""
    feat_dim = n_lagrange * n_components + 1
    if u_e is None:
        return jnp.zeros((feat_dim,), dtype=jnp.float64)
    # Use only the primary nodal DOFs (slot 0 of each node) for clean, scale-bounded features.
    u_prim = u_e[::n_dofs_per_node]  # (N, U)
    u_mean = jnp.mean(u_prim, axis=0, keepdims=True)
    u_centered = u_prim - u_mean
    scale = jnp.sqrt(jnp.mean(u_centered * u_centered) + 1e-6)
    norm_indicator = jnp.tanh(scale)
    u_scaled = jnp.tanh(u_centered / (1.0 + scale))
    return jnp.concatenate([u_scaled.ravel(), jnp.array([norm_indicator], dtype=jnp.float64)])


# ---------------------------------------------------------------------------
# Abstract TrialBasis protocol
# ---------------------------------------------------------------------------

class TrialBasis(ABC):
    """Abstract base class for pure-JAX finite element trial and test bases.

    Canonical local scalar shape-function ordering (length ``N_loc``):
    1. Nodal block (length ``N * (1 + M_node)``), node-interleaved:
       ``slot = a * (1 + M_node) + m``, where ``m = 0`` is the primary nodal
       basis ``Phi_a^(0)`` and ``m = 1..M_node`` are vertex-shifted PU modes.
    2. Interior bubble block (length ``M_int``):
       ``slot = N * (1 + M_node) + beta``, strictly vanishing on ``dK_hat``.
    """

    cell_type: CellType
    degree: int
    n_nodal_enrichments: int = 0
    n_interior_bubbles: int = 0
    n_cell_features: int = 0
    n_solution_components: int = 1
    is_learned: bool = False
    is_solution_dependent: bool = False

    @property
    def ref_element(self) -> ReferenceElement:
        return get_reference_element(self.cell_type, self.degree)

    @property
    def parametric_dim(self) -> int:
        return self.ref_element.parametric_dim

    @property
    def n_lagrange_nodes(self) -> int:
        return self.ref_element.n_nodes

    @property
    def n_dofs_per_node(self) -> int:
        return 1 + int(self.n_nodal_enrichments)

    @property
    def n_nodal_shape_functions(self) -> int:
        return self.n_lagrange_nodes * self.n_dofs_per_node

    @property
    def n_local_shape_functions(self) -> int:
        return self.n_nodal_shape_functions + int(self.n_interior_bubbles)

    def default_params(self) -> Any:
        return None

    def default_quadrature_degree(self) -> int:
        base = self.ref_element.default_quadrature_degree()
        if self.is_learned or self.n_interior_bubbles > 0 or self.n_nodal_enrichments > 0:
            return max(base + 2, 4)
        return base

    def eval_raw_network(
        self,
        xi: jax.Array,
        basis_params: Any,
        u_e: jax.Array | None = None,
        cell_features: jax.Array | None = None,
    ) -> jax.Array | None:
        """Evaluate the raw learned network output at ``xi`` of shape ``(P,)``.

        Returns ``None`` for non-learned polynomial bases. Used by
        :func:`validate_learned_basis` to verify nontrivial second-order
        derivatives directly on the learned map (unmasked by Q1/Q2/bubbles).
        """
        return None

    @abstractmethod
    def eval_point(
        self,
        xi: jax.Array,
        basis_params: Any = None,
        u_e: jax.Array | None = None,
        cell_features: jax.Array | None = None,
    ) -> jax.Array:
        """Evaluate all ``N_loc`` local basis functions at a single ``xi`` of shape ``(P,)``."""

    def tabulate_jax(
        self,
        xi: jax.Array | np.ndarray,
        basis_params: Any = None,
        u_e: jax.Array | None = None,
        cell_features: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Evaluate ``(phi, dphi_dxi)`` at reference points ``xi`` of shape ``(Q, P)``.

        Returns
        -------
        - When ``u_e is None`` and ``cell_features is None``:
          ``phi`` of shape ``(Q, N_loc)`` and ``dphi_dxi`` of shape ``(Q, N_loc, P)``.
        - When ``u_e`` (shape ``(E, N_nodal, U)``) or ``cell_features`` (shape ``(E, F)``)
          is provided:
          ``phi`` of shape ``(E, Q, N_loc)`` and ``dphi_dxi`` of shape ``(E, Q, N_loc, P)``.
        """
        pts = jnp.asarray(xi, dtype=jnp.float64)
        if pts.ndim == 1 and self.parametric_dim == 1:
            pts = pts[:, None]
        p = self.default_params() if basis_params is None else basis_params

        if pts.ndim == 2 and u_e is None and cell_features is None:
            fn_static = getattr(self, "_tabulate_static_jit", None)
            if fn_static is None:
                @jax.jit
                def fn_static(pts_in: jax.Array, p_in: Any) -> tuple[jax.Array, jax.Array]:
                    def _one_pt(pt: jax.Array) -> tuple[jax.Array, jax.Array]:
                        val = self.eval_point(pt, p_in, None, None)
                        grad = jax.jacfwd(lambda x: self.eval_point(x, p_in, None, None))(pt)
                        return val, grad

                    return jax.vmap(_one_pt)(pts_in)

                self._tabulate_static_jit = fn_static
            return fn_static(pts, p)

        in_pts = 0 if pts.ndim == 3 else None
        in_u = 0 if u_e is not None else None
        in_z = 0 if cell_features is not None else None
        key = ("_tabulate_elem_jit", in_pts, in_u, in_z)
        cache = getattr(self, "_jit_cache", None)
        if cache is None:
            cache = {}
            self._jit_cache = cache
        fn_elem = cache.get(key)
        if fn_elem is None:
            @jax.jit
            def fn_elem(
                pts_in: jax.Array, p_in: Any, u_in: Any, z_in: Any
            ) -> tuple[jax.Array, jax.Array]:
                def _one_elem(pts_el: jax.Array, u_el: Any, z_el: Any) -> tuple[jax.Array, jax.Array]:
                    def _one_pt(pt: jax.Array) -> tuple[jax.Array, jax.Array]:
                        val = self.eval_point(pt, p_in, u_el, z_el)
                        grad = jax.jacfwd(lambda x: self.eval_point(x, p_in, u_el, z_el))(pt)
                        return val, grad

                    return jax.vmap(_one_pt)(pts_el)

                return jax.vmap(_one_elem, in_axes=(in_pts, in_u, in_z))(pts_in, u_in, z_in)

            cache[key] = fn_elem
        return fn_elem(pts, p, u_e, cell_features)


# ---------------------------------------------------------------------------
# Standard Lagrange & Hierarchical Petrov-Galerkin Test Bases
# ---------------------------------------------------------------------------

class LagrangeBasis(TrialBasis):
    """Pure-JAX standard isoparametric Lagrange basis (degrees 1 and 2)."""

    is_learned: bool = False
    is_solution_dependent: bool = False

    def __init__(self, cell_type: CellType, degree: int = 1) -> None:
        _ = get_reference_element(cell_type, degree)
        self.cell_type = cell_type
        self.degree = int(degree)
        self.n_nodal_enrichments = 0
        self.n_interior_bubbles = 0

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, LagrangeBasis)
            and self.cell_type == other.cell_type
            and self.degree == other.degree
        )

    def eval_point(
        self,
        xi: jax.Array,
        basis_params: Any = None,
        u_e: jax.Array | None = None,
        cell_features: jax.Array | None = None,
    ) -> jax.Array:
        return lagrange_phi_point_jax(self.cell_type, self.degree, xi)


_HIERARCHICAL_EXPS_CACHE: dict[
    tuple[CellType, int, int, int],
    tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]],
] = {}


def _degree_multi_indices(
    dim: int, deg: int, *, min_max_coord_degree: int = 0
) -> list[tuple[int, ...]]:
    """All ``dim``-tuples of non-negative integers summing to ``deg``, pure-axis powers first."""
    raw: list[tuple[int, ...]] = []
    if dim == 1:
        raw.append((deg,))
    elif dim == 2:
        for i in range(deg, -1, -1):
            raw.append((i, deg - i))
    elif dim == 3:
        for i in range(deg, -1, -1):
            for j in range(deg - i, -1, -1):
                raw.append((i, j, deg - i - j))
    else:
        raise ValueError(f"Unsupported dim={dim}.")
    filtered = [e for e in raw if (deg == 0 or max(e) >= min_max_coord_degree)]
    # Prefer pure coordinate powers (e.g. x^2, y^2) before mixed terms (x*y) to avoid Koszul syzygies.
    filtered.sort(key=lambda e: (sum(1 for k in e if k > 0), tuple(-k for k in e)))
    return filtered


def _sample_interior_reference_points(cell_type: CellType, n_samples: int) -> np.ndarray:
    """Deterministic strictly-interior points on ``K_hat`` for polynomial rank selection."""
    rng = np.random.default_rng(1729)
    if cell_type == CellType.INTERVAL:
        return rng.uniform(-0.95, 0.95, size=(n_samples, 1))
    if cell_type == CellType.QUAD:
        return rng.uniform(-0.95, 0.95, size=(n_samples, 2))
    if cell_type == CellType.HEXAHEDRON:
        return rng.uniform(-0.95, 0.95, size=(n_samples, 3))
    if cell_type == CellType.TRIANGLE:
        bary = rng.dirichlet([1.5, 1.5, 1.5], size=n_samples)
        return bary[:, 1:3].astype(np.float64)
    if cell_type == CellType.TETRAHEDRON:
        bary = rng.dirichlet([1.5, 1.5, 1.5, 1.5], size=n_samples)
        return bary[:, 1:4].astype(np.float64)
    raise ValueError(f"Unsupported cell_type: {cell_type}.")


def _eval_monomial_np(pts: np.ndarray, exp: tuple[int, ...]) -> np.ndarray:
    out = np.ones((pts.shape[0],), dtype=np.float64)
    for d, power in enumerate(exp):
        if power == 1:
            out = out * pts[:, d]
        elif power > 1:
            out = out * (pts[:, d] ** power)
    return out


def _select_independent_test_exponents(
    cell_type: CellType,
    degree: int,
    n_nodal_enrichments: int,
    n_interior_bubbles: int,
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Select linearly independent monomial exponents for nodal PU and interior bubble modes."""
    ref = get_reference_element(cell_type, degree)
    dim = ref.parametric_dim
    if n_nodal_enrichments == 0:
        int_exps = (
            _monomial_exponents(dim, n_interior_bubbles, include_constant=True)
            if n_interior_bubbles > 0
            else ()
        )
        return (), int_exps

    key = (cell_type, int(degree), int(n_nodal_enrichments), int(n_interior_bubbles))
    cached = _HIERARCHICAL_EXPS_CACHE.get(key)
    if cached is not None:
        return cached

    n_nodes = ref.n_nodes
    total_funcs = n_nodes * (1 + n_nodal_enrichments) + n_interior_bubbles
    n_samples = max(256, 6 * total_funcs)
    pts_np = _sample_interior_reference_points(cell_type, n_samples)

    with jax.ensure_compile_time_eval():
        pts_jax = jnp.asarray(pts_np, dtype=jnp.float64)
        nodes_jax = jnp.asarray(ref.reference_nodes, dtype=jnp.float64)
        phi_lag = np.asarray(
            jax.vmap(lambda x: lagrange_phi_point_jax(cell_type, degree, x))(pts_jax),
            dtype=np.float64,
        )
        xc_pts = np.asarray(
            jax.vmap(lambda x: _centered_coords(cell_type, x))(pts_jax),
            dtype=np.float64,
        )
        xc_nodes = np.asarray(
            jax.vmap(lambda x: _centered_coords(cell_type, x))(nodes_jax),
            dtype=np.float64,
        )
        b_pts = (
            np.asarray(
                jax.vmap(lambda x: reference_bubble_jax(cell_type, x))(pts_jax),
                dtype=np.float64,
            )
            if n_interior_bubbles > 0
            else np.ones((n_samples,), dtype=np.float64)
        )

    Q_orth, _ = np.linalg.qr(phi_lag, mode="reduced")
    min_pu_deg = int(degree) + 1
    min_coord = min_pu_deg if cell_type in (CellType.QUAD, CellType.HEXAHEDRON) else 0

    pu_selected: list[tuple[int, ...]] = []
    deg = min_pu_deg
    while len(pu_selected) < n_nodal_enrichments:
        for exp in _degree_multi_indices(dim, deg, min_max_coord_degree=min_coord):
            q_p = _eval_monomial_np(xc_pts, exp)
            q_n = _eval_monomial_np(xc_nodes, exp)
            C = phi_lag * (q_p[:, None] - q_n[None, :])
            col_norms = np.linalg.norm(C, axis=0, keepdims=True)
            if float(np.min(col_norms)) < 1e-12:
                continue
            C_unit = C / col_norms
            R_proj = C_unit - Q_orth @ (Q_orth.T @ C_unit)
            sv = np.linalg.svd(R_proj, compute_uv=False)
            if sv.shape[0] == n_nodes and float(np.min(sv)) > 1e-6:
                pu_selected.append(exp)
                Q_new, _ = np.linalg.qr(R_proj, mode="reduced")
                Q_orth = np.concatenate([Q_orth, Q_new], axis=1)
                if len(pu_selected) >= n_nodal_enrichments:
                    break
        deg += 1

    int_selected: list[tuple[int, ...]] = []
    deg_b = 0
    while len(int_selected) < n_interior_bubbles:
        for exp in _degree_multi_indices(dim, deg_b, min_max_coord_degree=0):
            c = b_pts * _eval_monomial_np(xc_pts, exp)
            c_norm = float(np.linalg.norm(c))
            if c_norm < 1e-12:
                continue
            c_unit = c / c_norm
            r_proj = c_unit - Q_orth @ (Q_orth.T @ c_unit)
            r_norm = float(np.linalg.norm(r_proj))
            if r_norm > 1e-6:
                int_selected.append(exp)
                Q_orth = np.concatenate([Q_orth, (r_proj / r_norm)[:, None]], axis=1)
                if len(int_selected) >= n_interior_bubbles:
                    break
        deg_b += 1

    res = (tuple(pu_selected), tuple(int_selected))
    _HIERARCHICAL_EXPS_CACHE[key] = res
    return res


class HierarchicalTestBasis(TrialBasis):
    """Fixed polynomial Petrov-Galerkin test basis matching enriched trial spaces.

    Constructs ``N_loc = N * (1 + M_node) + M_int`` fixed test functions:
    - Primary nodal block: standard Lagrange ``phi_a^Lag(xi)``.
    - Shifted nodal PU block (``M_node`` per node):
      ``phi_a^Lag(xi) * (q_k(xi) - q_k(xi_a))``, vanishing at every mesh node.
    - Interior bubble block (``M_int`` per cell):
      ``b(xi) * P_beta(xi)``, vanishing identically on ``dK_hat``.
    """

    is_learned: bool = False
    is_solution_dependent: bool = False

    def __init__(
        self,
        cell_type: CellType,
        degree: int = 1,
        *,
        n_nodal_enrichments: int = 0,
        n_interior_bubbles: int = 0,
    ) -> None:
        ref = get_reference_element(cell_type, degree)
        if int(n_nodal_enrichments) < 0 or int(n_interior_bubbles) < 0:
            raise ValueError("n_nodal_enrichments and n_interior_bubbles must be >= 0.")
        self.cell_type = cell_type
        self.degree = int(degree)
        self.n_nodal_enrichments = int(n_nodal_enrichments)
        self.n_interior_bubbles = int(n_interior_bubbles)

        self._ref_nodes = jnp.asarray(ref.reference_nodes, dtype=jnp.float64)
        self._pu_exps, self._int_exps = _select_independent_test_exponents(
            cell_type,
            self.degree,
            self.n_nodal_enrichments,
            self.n_interior_bubbles,
        )
        if self.n_nodal_enrichments > 0:
            self._q_at_nodes = jax.vmap(
                lambda x: _eval_monomials(_centered_coords(cell_type, x), self._pu_exps)
            )(self._ref_nodes)  # (N, M_node)
        else:
            self._q_at_nodes = None

    def default_quadrature_degree(self) -> int:
        base = super().default_quadrature_degree()
        if not self._pu_exps and self.n_nodal_enrichments == 0:
            return base
        dim = self.parametric_dim
        is_tensor = self.cell_type in (CellType.QUAD, CellType.HEXAHEDRON)
        lag_deg = dim * self.degree if is_tensor else self.degree
        max_deg = lag_deg
        if self._pu_exps:
            max_deg = max(max_deg, lag_deg + max(sum(e) for e in self._pu_exps))
        if self._int_exps:
            bubble_deg = 2 * dim if is_tensor else (dim + 1)
            max_deg = max(max_deg, bubble_deg + max(sum(e) for e in self._int_exps))
        return max(base, 2 * max_deg)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, HierarchicalTestBasis)
            and self.cell_type == other.cell_type
            and self.degree == other.degree
            and self.n_nodal_enrichments == other.n_nodal_enrichments
            and self.n_interior_bubbles == other.n_interior_bubbles
        )

    @classmethod
    def matching(cls, trial_basis: TrialBasis) -> HierarchicalTestBasis:
        """Build a fixed polynomial test basis matching ``trial_basis``'s exact DOF layout."""
        return cls(
            cell_type=trial_basis.cell_type,
            degree=trial_basis.degree,
            n_nodal_enrichments=trial_basis.n_nodal_enrichments,
            n_interior_bubbles=trial_basis.n_interior_bubbles,
        )

    def eval_point(
        self,
        xi: jax.Array,
        basis_params: Any = None,
        u_e: jax.Array | None = None,
        cell_features: jax.Array | None = None,
    ) -> jax.Array:
        phi_lag = lagrange_phi_point_jax(self.cell_type, self.degree, xi)  # (N,)
        xc = _centered_coords(self.cell_type, xi)

        if self.n_nodal_enrichments > 0:
            assert self._q_at_nodes is not None
            q_pt = _eval_monomials(xc, self._pu_exps)  # (M_node,)
            # Shifted PU modes: (N, M_node)
            pu_modes = phi_lag[:, None] * (q_pt[None, :] - self._q_at_nodes)
            nodal_block = jnp.concatenate([phi_lag[:, None], pu_modes], axis=1).ravel()
        else:
            nodal_block = phi_lag

        if self.n_interior_bubbles > 0:
            b = reference_bubble_jax(self.cell_type, xi)
            int_modes = b * _eval_monomials(xc, self._int_exps)  # (M_int,)
            return jnp.concatenate([nodal_block, int_modes])
        return nodal_block


# ---------------------------------------------------------------------------
# Built-in Learned Trial Bases (Pure JAX, Zero Extra Dependencies)
# ---------------------------------------------------------------------------

class BubbleMLPBasis(TrialBasis):
    """Pure-JAX C^0 bubble-enriched MLP trial basis (a-priori or solution-dependent).

    Constructs:
    - Primary nodal functions (``a = 1..N``):
      ``Phi_a(xi; u_e, z_e, theta) = phi_a^Lag(xi) + b(xi) * (P @ N_nodal(xi; u_e, z_e, theta))_a``
      where ``P`` enforces exact partition of unity (and optionally linear completeness),
      and ``b(xi) = 0`` on ``dK_hat`` guarantees exact C^0 conformity and Kronecker-delta
      vertex interpolation for arbitrary dependence on ``u_e`` and ``z_e``.
    - Optional extra element-interior bubble modes (``beta = 1..M_int``):
      ``Phi_beta^int(xi; u_e, z_e, theta) = b(xi) * N_int_beta(xi; u_e, z_e, theta)``.
    """

    is_learned: bool = True

    def __init__(
        self,
        cell_type: CellType,
        degree: int = 1,
        *,
        hidden_dims: Sequence[int] = (24, 24),
        activation: Callable[[jax.Array], jax.Array] = jax.nn.tanh,
        solution_dependent: bool = False,
        n_solution_components: int = 1,
        n_cell_features: int = 0,
        n_interior_bubbles: int = 0,
        enforce_linear_completeness: bool = False,
        seed: int = 0,
        output_scale: float = 0.05,
    ) -> None:
        ref = get_reference_element(cell_type, degree)
        if int(n_interior_bubbles) < 0:
            raise ValueError("n_interior_bubbles must be >= 0.")
        self.cell_type = cell_type
        self.degree = int(degree)
        self.n_nodal_enrichments = 0
        self.n_interior_bubbles = int(n_interior_bubbles)
        self.n_cell_features = int(n_cell_features)
        self.n_solution_components = int(n_solution_components)
        self.is_solution_dependent = bool(solution_dependent)
        self.enforce_linear_completeness = bool(enforce_linear_completeness)
        self._activation = activation
        self._hidden_dims = tuple(int(h) for h in hidden_dims)
        self._seed = int(seed)
        self._output_scale = float(output_scale)

        self._projector = _build_completeness_projector(
            ref.reference_nodes,
            enforce_linear=self.enforce_linear_completeness,
        )

        self._sol_feat_dim = (
            ref.n_nodes * self.n_solution_components + 1
            if self.is_solution_dependent
            else 0
        )
        self._in_dim = ref.parametric_dim + self._sol_feat_dim + self.n_cell_features
        self._out_dim = ref.n_nodes + self.n_interior_bubbles
        self._default_params = self.init_params(seed=self._seed, output_scale=self._output_scale)

    def init_params(self, *, seed: int | None = None, output_scale: float | None = None) -> dict[str, Any]:
        """Return freshly initialized pure-JAX MLP parameters."""
        return _init_mlp_params(
            self._in_dim,
            self._hidden_dims,
            self._out_dim,
            seed=self._seed if seed is None else int(seed),
            output_scale=self._output_scale if output_scale is None else float(output_scale),
        )

    def default_params(self) -> dict[str, Any]:
        return self._default_params

    def _assemble_features(
        self,
        xi: jax.Array,
        u_e: jax.Array | None,
        cell_features: jax.Array | None,
    ) -> jax.Array:
        parts = [_centered_coords(self.cell_type, xi)]
        if self.is_solution_dependent:
            parts.append(
                _extract_solution_features(
                    u_e, self.n_lagrange_nodes, self.n_dofs_per_node, self.n_solution_components
                )
            )
        if self.n_cell_features > 0:
            if cell_features is None:
                parts.append(jnp.zeros((self.n_cell_features,), dtype=jnp.float64))
            else:
                parts.append(jnp.asarray(cell_features, dtype=jnp.float64).ravel())
        return jnp.concatenate(parts)

    def eval_raw_network(
        self,
        xi: jax.Array,
        basis_params: Any,
        u_e: jax.Array | None = None,
        cell_features: jax.Array | None = None,
    ) -> jax.Array:
        p = self._default_params if basis_params is None else basis_params
        feats = self._assemble_features(xi, u_e, cell_features)
        return _apply_mlp(feats, p, self._activation)

    def eval_point(
        self,
        xi: jax.Array,
        basis_params: Any = None,
        u_e: jax.Array | None = None,
        cell_features: jax.Array | None = None,
    ) -> jax.Array:
        raw = self.eval_raw_network(xi, basis_params, u_e, cell_features)
        phi_lag = lagrange_phi_point_jax(self.cell_type, self.degree, xi)
        b_nodal = nodal_bubble_jax(self.cell_type, self.degree, xi)

        n = self.n_lagrange_nodes
        nodal_corr = self._projector @ raw[:n]
        phi_nodal = phi_lag + b_nodal * nodal_corr
        if self.n_interior_bubbles > 0:
            b = reference_bubble_jax(self.cell_type, xi)
            phi_int = b * raw[n:]
            return jnp.concatenate([phi_nodal, phi_int])
        return phi_nodal


class PartitionOfUnityMLPBasis(TrialBasis):
    """Vertex-shifted nodal Partition-of-Unity MLP trial basis (+ optional interior bubbles).

    At each node ``a`` and enrichment mode ``k = 1..M_node``:
    ``Phi_{(a,k)}^PU(xi) = phi_a^Lag(xi) * (psi_k(xi; s_a, theta) - psi_k(xi_a; s_a, theta))``.

    - Shifting by ``psi_k(xi_a)`` forces every enrichment mode to vanish at all
      mesh vertices, preserving exact nodal meaning ``u_h(x_a) = u_a^(0)``.
    - When ``solution_dependent=True``, ``s_a`` depends strictly on node ``a``'s
      own primary value ``u_a^(0)`` (never interior/opposite nodes of one cell),
      preserving exact C^0 inter-element conformity across shared facets!
    """

    is_learned: bool = True

    def __init__(
        self,
        cell_type: CellType,
        degree: int = 1,
        *,
        n_nodal_enrichments: int = 1,
        n_interior_bubbles: int = 0,
        hidden_dims: Sequence[int] = (24, 24),
        activation: Callable[[jax.Array], jax.Array] = jax.nn.tanh,
        solution_dependent: bool = False,
        n_solution_components: int = 1,
        n_cell_features: int = 0,
        seed: int = 0,
        output_scale: float = 0.1,
    ) -> None:
        ref = get_reference_element(cell_type, degree)
        if int(n_nodal_enrichments) < 1:
            raise ValueError("PartitionOfUnityMLPBasis requires n_nodal_enrichments >= 1.")
        if int(n_interior_bubbles) < 0:
            raise ValueError("n_interior_bubbles must be >= 0.")

        self.cell_type = cell_type
        self.degree = int(degree)
        self.n_nodal_enrichments = int(n_nodal_enrichments)
        self.n_interior_bubbles = int(n_interior_bubbles)
        self.n_cell_features = int(n_cell_features)
        self.n_solution_components = int(n_solution_components)
        self.is_solution_dependent = bool(solution_dependent)
        self._activation = activation
        self._hidden_dims = tuple(int(h) for h in hidden_dims)
        self._seed = int(seed)
        self._output_scale = float(output_scale)
        self._ref_nodes = jnp.asarray(ref.reference_nodes, dtype=jnp.float64)

        # Nodal PU MLP input: centered xi + (optional) single-node primary u_a
        self._pu_in_dim = ref.parametric_dim + (
            self.n_solution_components if self.is_solution_dependent else 0
        )
        self._int_in_dim = (
            ref.parametric_dim
            + (ref.n_nodes * self.n_solution_components + 1 if self.is_solution_dependent else 0)
            + self.n_cell_features
        )
        self._default_params = self.init_params(seed=self._seed, output_scale=self._output_scale)

    def init_params(self, *, seed: int | None = None, output_scale: float | None = None) -> dict[str, Any]:
        s = self._seed if seed is None else int(seed)
        sc = self._output_scale if output_scale is None else float(output_scale)
        params: dict[str, Any] = {
            "pu": _init_mlp_params(
                self._pu_in_dim,
                self._hidden_dims,
                self.n_nodal_enrichments,
                seed=s,
                output_scale=sc,
            )
        }
        if self.n_interior_bubbles > 0:
            params["interior"] = _init_mlp_params(
                self._int_in_dim,
                self._hidden_dims,
                self.n_interior_bubbles,
                seed=s + 101,
                output_scale=sc,
            )
        return params

    def default_params(self) -> dict[str, Any]:
        return self._default_params

    def _eval_pu_mlp(self, xi: jax.Array, u_node: jax.Array | None, pu_params: dict[str, Any]) -> jax.Array:
        parts = [_centered_coords(self.cell_type, xi)]
        if self.is_solution_dependent:
            if u_node is None:
                parts.append(jnp.zeros((self.n_solution_components,), dtype=jnp.float64))
            else:
                parts.append(jnp.tanh(u_node))
        return _apply_mlp(jnp.concatenate(parts), pu_params, self._activation)

    def eval_raw_network(
        self,
        xi: jax.Array,
        basis_params: Any,
        u_e: jax.Array | None = None,
        cell_features: jax.Array | None = None,
    ) -> jax.Array:
        p = self._default_params if basis_params is None else basis_params
        u_node0 = None if u_e is None else u_e[0]
        pu_out = self._eval_pu_mlp(xi, u_node0, p["pu"])
        if self.n_interior_bubbles > 0:
            int_parts = [_centered_coords(self.cell_type, xi)]
            if self.is_solution_dependent:
                int_parts.append(
                    _extract_solution_features(
                        u_e, self.n_lagrange_nodes, self.n_dofs_per_node, self.n_solution_components
                    )
                )
            if self.n_cell_features > 0:
                int_parts.append(
                    jnp.zeros((self.n_cell_features,), dtype=jnp.float64)
                    if cell_features is None
                    else jnp.asarray(cell_features, dtype=jnp.float64).ravel()
                )
            int_out = _apply_mlp(jnp.concatenate(int_parts), p["interior"], self._activation)
            return jnp.concatenate([pu_out, int_out])
        return pu_out

    def eval_point(
        self,
        xi: jax.Array,
        basis_params: Any = None,
        u_e: jax.Array | None = None,
        cell_features: jax.Array | None = None,
    ) -> jax.Array:
        p = self._default_params if basis_params is None else basis_params
        phi_lag = lagrange_phi_point_jax(self.cell_type, self.degree, xi)  # (N,)

        if self.is_solution_dependent:
            u_prim = (
                jnp.zeros((self.n_lagrange_nodes, self.n_solution_components), dtype=jnp.float64)
                if u_e is None
                else u_e[:: self.n_dofs_per_node]
            )

            def _node_shifted(xi_a: jax.Array, u_a: jax.Array) -> jax.Array:
                return self._eval_pu_mlp(xi, u_a, p["pu"]) - self._eval_pu_mlp(xi_a, u_a, p["pu"])

            shifted = jax.vmap(_node_shifted)(self._ref_nodes, u_prim)  # (N, M_node)
        else:
            psi_xi = self._eval_pu_mlp(xi, None, p["pu"])  # (M_node,)
            psi_nodes = jax.vmap(lambda x_a: self._eval_pu_mlp(x_a, None, p["pu"]))(self._ref_nodes)
            shifted = psi_xi[None, :] - psi_nodes  # (N, M_node)

        pu_modes = phi_lag[:, None] * shifted  # (N, M_node)
        nodal_block = jnp.concatenate([phi_lag[:, None], pu_modes], axis=1).ravel()

        if self.n_interior_bubbles > 0:
            b = reference_bubble_jax(self.cell_type, xi)
            int_parts = [_centered_coords(self.cell_type, xi)]
            if self.is_solution_dependent:
                int_parts.append(
                    _extract_solution_features(
                        u_e, self.n_lagrange_nodes, self.n_dofs_per_node, self.n_solution_components
                    )
                )
            if self.n_cell_features > 0:
                int_parts.append(
                    jnp.zeros((self.n_cell_features,), dtype=jnp.float64)
                    if cell_features is None
                    else jnp.asarray(cell_features, dtype=jnp.float64).ravel()
                )
            int_out = _apply_mlp(jnp.concatenate(int_parts), p["interior"], self._activation)
            return jnp.concatenate([nodal_block, b * int_out])
        return nodal_block


class CustomTrialBasis(TrialBasis):
    """Framework-agnostic adapter wrapping any pure-JAX callable as a ``TrialBasis``.

    Parameters
    ----------
    raw_network_fn : callable
        Pure-JAX callable ``(xi, basis_params, u_e, cell_features) -> jax.Array``.
        Expected output shape depends on ``ansatz``:
        - ``"bubble"``: ``(N + M_int,)`` (first ``N`` projected to PU and multiplied by ``b(xi)``;
          last ``M_int`` multiplied by ``b(xi)``).
        - ``"nodal_pu"``: ``(M_node + M_int,)`` (first ``M_node`` vertex-shifted and multiplied by
          ``phi_a^Lag``; last ``M_int`` multiplied by ``b(xi)``).
        - ``"direct"``: ``(N_loc,)`` returned directly as ``Phi(xi)``.
    """

    is_learned: bool = True

    def __init__(
        self,
        cell_type: CellType,
        degree: int,
        raw_network_fn: Callable[[jax.Array, Any, jax.Array | None, jax.Array | None], jax.Array],
        *,
        default_params: Any = None,
        ansatz: Literal["bubble", "nodal_pu", "direct"] = "bubble",
        n_nodal_enrichments: int = 0,
        n_interior_bubbles: int = 0,
        solution_dependent: bool = False,
        n_solution_components: int = 1,
        n_cell_features: int = 0,
        enforce_linear_completeness: bool = False,
    ) -> None:
        ref = get_reference_element(cell_type, degree)
        if ansatz not in ("bubble", "nodal_pu", "direct"):
            raise ValueError(f"Unknown ansatz {ansatz!r}; expected 'bubble', 'nodal_pu', or 'direct'.")
        if ansatz == "bubble" and n_nodal_enrichments != 0:
            raise ValueError("ansatz='bubble' does not use n_nodal_enrichments; use 'nodal_pu'.")
        if ansatz == "nodal_pu" and n_nodal_enrichments < 1:
            raise ValueError("ansatz='nodal_pu' requires n_nodal_enrichments >= 1.")

        self.cell_type = cell_type
        self.degree = int(degree)
        self._raw_network_fn = raw_network_fn
        self._default_params = default_params
        self.ansatz = ansatz
        self.n_nodal_enrichments = int(n_nodal_enrichments)
        self.n_interior_bubbles = int(n_interior_bubbles)
        self.is_solution_dependent = bool(solution_dependent)
        self.n_solution_components = int(n_solution_components)
        self.n_cell_features = int(n_cell_features)
        self._ref_nodes = jnp.asarray(ref.reference_nodes, dtype=jnp.float64)
        self._projector = (
            _build_completeness_projector(
                ref.reference_nodes,
                enforce_linear=enforce_linear_completeness,
            )
            if ansatz == "bubble"
            else None
        )

    def default_params(self) -> Any:
        return self._default_params

    def eval_raw_network(
        self,
        xi: jax.Array,
        basis_params: Any,
        u_e: jax.Array | None = None,
        cell_features: jax.Array | None = None,
    ) -> jax.Array:
        p = self._default_params if basis_params is None else basis_params
        return jnp.asarray(self._raw_network_fn(xi, p, u_e, cell_features), dtype=jnp.float64)

    def eval_point(
        self,
        xi: jax.Array,
        basis_params: Any = None,
        u_e: jax.Array | None = None,
        cell_features: jax.Array | None = None,
    ) -> jax.Array:
        raw = self.eval_raw_network(xi, basis_params, u_e, cell_features)
        if self.ansatz == "direct":
            return raw

        phi_lag = lagrange_phi_point_jax(self.cell_type, self.degree, xi)
        b = reference_bubble_jax(self.cell_type, xi)

        if self.ansatz == "bubble":
            assert self._projector is not None
            n = self.n_lagrange_nodes
            b_nodal = nodal_bubble_jax(self.cell_type, self.degree, xi)
            phi_nodal = phi_lag + b_nodal * (self._projector @ raw[:n])
            if self.n_interior_bubbles > 0:
                return jnp.concatenate([phi_nodal, b * raw[n:]])
            return phi_nodal

        # ansatz == "nodal_pu"
        m = self.n_nodal_enrichments
        psi_xi = raw[:m]
        psi_nodes = jax.vmap(
            lambda x_a: self.eval_raw_network(x_a, basis_params, u_e, cell_features)[:m]
        )(self._ref_nodes)
        pu_modes = phi_lag[:, None] * (psi_xi[None, :] - psi_nodes)
        nodal_block = jnp.concatenate([phi_lag[:, None], pu_modes], axis=1).ravel()
        if self.n_interior_bubbles > 0:
            return jnp.concatenate([nodal_block, b * raw[m:]])
        return nodal_block


def _resolve_fn_arity(fn: Callable[..., Any]) -> int:
    """Determine how many positional arguments (1..4) ``fn`` accepts."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 4
    count = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return 4
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            count += 1
    return max(1, min(count, 4))


class MockLearnedBasis(TrialBasis):
    """Analytical/polynomial enrichment wrapped as a learned ``TrialBasis`` (``is_learned = True``).

    Provides exact ground-truth verification for the learned-basis pipeline
    (``validate_learned_basis``, local Schur static condensation, Petrov-Galerkin
    assembly, and ``Problem.differentiable_solve(wrt="basis")``):

    - :meth:`quadratic_bubble`: wraps the exact hierarchical bubble
      ``theta * b_ref(xi)`` directly inside :meth:`eval_raw_network` and places it
      directly into the interior bubble slot in :meth:`eval_point` (never multiplying
      by ``b_ref(xi)`` a second time). On 1D ``INTERVAL`` ``degree=1`` with
      ``n_interior_bubbles=1`` (``theta != 0``), this spans the exact :math:`P_2`
      polynomial space so a coarse :math:`P_1` mesh reproduces the exact :math:`P_2`
      finite element solution to machine precision (:math:`\\le 10^{-11}`). Also
      supports 2D ``QUAD`` / ``TRIANGLE`` and 3D ``TETRAHEDRON`` / ``HEXAHEDRON``
      hierarchical bubble enrichments.
    - :meth:`from_analytical`: wraps an arbitrary smooth analytical enrichment
      callable ``enrichment_fn(xi, params[, u_e[, cell_features]])`` with trainable
      parameters ``default_params``.
    """

    is_learned: bool = True

    def __init__(
        self,
        cell_type: CellType = CellType.INTERVAL,
        degree: int = 1,
        enrichment_fn: Callable[..., jax.Array] | None = None,
        default_params: Any = None,
        *,
        n_interior_bubbles: int = 1,
        n_nodal_enrichments: int = 0,
        solution_dependent: bool = False,
        n_solution_components: int = 1,
        n_cell_features: int = 0,
        multiply_by_bubble: bool | Literal["auto"] = "auto",
        scale: float = 1.0,
    ) -> None:
        ref = get_reference_element(cell_type, degree)
        if int(n_interior_bubbles) < 0 or int(n_nodal_enrichments) < 0:
            raise ValueError("n_interior_bubbles and n_nodal_enrichments must be >= 0.")
        if int(n_interior_bubbles) == 0 and int(n_nodal_enrichments) == 0:
            raise ValueError(
                "MockLearnedBasis requires n_interior_bubbles >= 1 or n_nodal_enrichments >= 1."
            )

        self.cell_type = cell_type
        self.degree = int(degree)
        self.n_nodal_enrichments = int(n_nodal_enrichments)
        self.n_interior_bubbles = int(n_interior_bubbles)
        self.is_solution_dependent = bool(solution_dependent)
        self.n_solution_components = int(n_solution_components)
        self.n_cell_features = int(n_cell_features)
        self._ref_nodes = jnp.asarray(ref.reference_nodes, dtype=jnp.float64)

        total_modes = self.n_nodal_enrichments + self.n_interior_bubbles
        if enrichment_fn is None:
            pu_exps, int_exps = _select_independent_test_exponents(
                cell_type,
                self.degree,
                self.n_nodal_enrichments,
                self.n_interior_bubbles,
            )

            def _default_enrichment(xi: jax.Array, params: Any) -> jax.Array:
                theta = params["theta"] if isinstance(params, Mapping) else jnp.asarray(params, dtype=jnp.float64)
                theta_vec = jnp.broadcast_to(jnp.atleast_1d(theta), (total_modes,))
                xc = _centered_coords(cell_type, xi)
                parts: list[jax.Array] = []
                if pu_exps:
                    q_modes = _eval_monomials(xc, pu_exps)
                    parts.append(theta_vec[: len(pu_exps)] * q_modes)
                if int_exps:
                    b_val = reference_bubble_jax(cell_type, xi)
                    b_modes = b_val * _eval_monomials(xc, int_exps)
                    parts.append(theta_vec[len(pu_exps) :] * b_modes)
                return jnp.concatenate(parts)

            self._enrichment_fn = _default_enrichment
            self._arity = 2
            if default_params is None:
                default_params = {
                    "theta": jnp.full((total_modes,), float(scale), dtype=jnp.float64)
                }
            use_bubble_mult = False
        else:
            self._enrichment_fn = enrichment_fn
            self._arity = _resolve_fn_arity(enrichment_fn)
            if default_params is None:
                default_params = {
                    "theta": jnp.full((total_modes,), float(scale), dtype=jnp.float64)
                }
            if multiply_by_bubble == "auto":
                if self.n_interior_bubbles == 0:
                    use_bubble_mult = False
                else:
                    # Probe boundary facets (midpoints and vertices) to check if enrichment_fn
                    # already vanishes on dK_hat; if so, avoid multiplying by b_ref a second time.
                    u_probe = (
                        jnp.zeros((self.n_nodal_shape_functions, self.n_solution_components), dtype=jnp.float64)
                        if self.is_solution_dependent
                        else None
                    )
                    z_probe = (
                        jnp.zeros((self.n_cell_features,), dtype=jnp.float64)
                        if self.n_cell_features > 0
                        else None
                    )
                    probe_pts: list[jax.Array] = []
                    bnd_node_ids = sorted({idx for facet in ref.facet_local_nodes for idx in facet})
                    for nid in bnd_node_ids:
                        probe_pts.append(self._ref_nodes[nid])
                    for facet in ref.facet_local_nodes:
                        probe_pts.append(jnp.mean(self._ref_nodes[jnp.asarray(facet)], axis=0))
                    max_bnd = 0.0
                    for pt in probe_pts:
                        v = jnp.atleast_1d(self._invoke_fn(pt, default_params, u_probe, z_probe))
                        int_v = v[self.n_nodal_enrichments :]
                        max_bnd = max(max_bnd, float(jnp.max(jnp.abs(int_v))))
                    use_bubble_mult = max_bnd > 1e-10
            else:
                use_bubble_mult = bool(multiply_by_bubble)

        self._default_params = default_params
        self._multiply_by_bubble: bool = use_bubble_mult

    @classmethod
    def quadratic_bubble(
        cls,
        cell_type: CellType = CellType.INTERVAL,
        scale: float = 1.0,
        *,
        degree: int = 1,
        n_interior_bubbles: int = 1,
    ) -> MockLearnedBasis:
        """Create an analytical bubble basis whose raw map returns ``theta * b_ref(xi)`` directly."""
        return cls(
            cell_type=cell_type,
            degree=degree,
            enrichment_fn=None,
            default_params={
                "theta": jnp.full((int(n_interior_bubbles),), float(scale), dtype=jnp.float64)
            },
            n_interior_bubbles=n_interior_bubbles,
            n_nodal_enrichments=0,
            multiply_by_bubble=False,
            scale=scale,
        )

    @classmethod
    def from_analytical(
        cls,
        cell_type: CellType,
        degree: int = 1,
        enrichment_fn: Callable[..., jax.Array] | None = None,
        default_params: Any = None,
        *,
        n_interior_bubbles: int = 1,
        n_nodal_enrichments: int = 0,
        solution_dependent: bool = False,
        n_solution_components: int = 1,
        n_cell_features: int = 0,
        multiply_by_bubble: bool | Literal["auto"] = "auto",
    ) -> MockLearnedBasis:
        """Wrap an analytical enrichment callable as a learned ``TrialBasis``."""
        if enrichment_fn is None:
            raise ValueError("MockLearnedBasis.from_analytical requires enrichment_fn.")
        return cls(
            cell_type=cell_type,
            degree=degree,
            enrichment_fn=enrichment_fn,
            default_params=default_params,
            n_interior_bubbles=n_interior_bubbles,
            n_nodal_enrichments=n_nodal_enrichments,
            solution_dependent=solution_dependent,
            n_solution_components=n_solution_components,
            n_cell_features=n_cell_features,
            multiply_by_bubble=multiply_by_bubble,
        )

    def default_params(self) -> Any:
        return self._default_params

    def _invoke_fn(
        self,
        xi: jax.Array,
        p: Any,
        u_e: jax.Array | None,
        cell_features: jax.Array | None,
    ) -> jax.Array:
        if self._arity >= 4:
            out = self._enrichment_fn(xi, p, u_e, cell_features)
        elif self._arity == 3:
            out = self._enrichment_fn(xi, p, u_e)
        elif self._arity == 2:
            out = self._enrichment_fn(xi, p)
        else:
            out = self._enrichment_fn(xi)
        return jnp.atleast_1d(jnp.asarray(out, dtype=jnp.float64)).ravel()

    def eval_raw_network(
        self,
        xi: jax.Array,
        basis_params: Any,
        u_e: jax.Array | None = None,
        cell_features: jax.Array | None = None,
    ) -> jax.Array:
        p = self._default_params if basis_params is None else basis_params
        raw = self._invoke_fn(xi, p, u_e, cell_features)
        m = self.n_nodal_enrichments
        if self._multiply_by_bubble and self.n_interior_bubbles > 0:
            b = reference_bubble_jax(self.cell_type, xi)
            if m > 0:
                return jnp.concatenate([raw[:m], b * raw[m:]])
            return b * raw
        return raw

    def eval_point(
        self,
        xi: jax.Array,
        basis_params: Any = None,
        u_e: jax.Array | None = None,
        cell_features: jax.Array | None = None,
    ) -> jax.Array:
        phi_lag = lagrange_phi_point_jax(self.cell_type, self.degree, xi)
        raw = self.eval_raw_network(xi, basis_params, u_e, cell_features)
        m = self.n_nodal_enrichments

        if m > 0:
            psi_xi = raw[:m]
            psi_nodes = jax.vmap(
                lambda x_a: self.eval_raw_network(x_a, basis_params, u_e, cell_features)[:m]
            )(self._ref_nodes)
            pu_modes = phi_lag[:, None] * (psi_xi[None, :] - psi_nodes)
            nodal_block = jnp.concatenate([phi_lag[:, None], pu_modes], axis=1).ravel()
        else:
            nodal_block = phi_lag

        if self.n_interior_bubbles > 0:
            # Place raw interior bubble modes directly into the interior slot
            # without multiplying by reference_bubble_jax a second time!
            return jnp.concatenate([nodal_block, raw[m : m + self.n_interior_bubbles]])
        return nodal_block


# ---------------------------------------------------------------------------
# Strict C^2 Second-Order Derivative & Structural Validation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BasisValidationReport:
    """Diagnostic summary produced by :func:`validate_learned_basis`."""

    raw_hessian_norm: float
    basis_hessian_norm: float
    partition_of_unity_error: float
    vertex_shift_error: float
    passed: bool


def _is_traced_tree(obj: Any) -> bool:
    for leaf in jax.tree_util.tree_leaves(obj):
        if isinstance(leaf, jax.core.Tracer):
            return True
    return False


def validate_learned_basis(
    basis: TrialBasis,
    basis_params: Any = None,
    *,
    u_sample: jax.Array | None = None,
    cell_features_sample: jax.Array | None = None,
    hessian_tol: float = 1e-8,
    check_partition_of_unity: bool = True,
) -> BasisValidationReport:
    """Validate that a learned basis has nontrivial C^2 second-order derivatives and valid structure.

    Checks BOTH:
    1. Raw learned network Hessian ``max_q ||d^2 N_theta(xi_q) / d xi^2||_F > hessian_tol``
       (catches ReLU / piecewise-linear / affine / zero-initialized networks even when
       multiplied by quadratic bubbles or added to Q1/Q2 Lagrange bases).
    2. Full trial basis Hessian ``max_{q, A} ||d^2 Phi_A(xi_q) / d xi^2||_F > hessian_tol``.
    3. Partition of unity on primary nodal functions and vertex vanishing of shifted PU modes.

    Raises ``ValueError`` with actionable diagnostics if any check fails.
    """
    p = basis.default_params() if basis_params is None else basis_params
    if _is_traced_tree(p) or _is_traced_tree(u_sample) or _is_traced_tree(cell_features_sample):
        return BasisValidationReport(
            raw_hessian_norm=float("nan"),
            basis_hessian_norm=float("nan"),
            partition_of_unity_error=0.0,
            vertex_shift_error=0.0,
            passed=True,
        )

    quad = make_quadrature(basis.cell_type, max(basis.default_quadrature_degree(), 4))
    pts = jnp.asarray(quad.points, dtype=jnp.float64)
    if pts.ndim == 1:
        pts = pts[:, None]

    # Deterministic non-zero sample solution / cell features when needed.
    u_s = u_sample
    if basis.is_solution_dependent and u_s is None:
        rng = np.random.default_rng(12345)
        u_s = jnp.asarray(
            rng.uniform(-0.5, 0.5, size=(basis.n_nodal_shape_functions, basis.n_solution_components)),
            dtype=jnp.float64,
        )
    z_s = cell_features_sample
    if basis.n_cell_features > 0 and z_s is None:
        z_s = jnp.linspace(0.25, 1.0, basis.n_cell_features, dtype=jnp.float64)

    # Fuse all Hessian and structural checks into a single cached JIT kernel per basis instance.
    has_raw = basis.eval_raw_network(pts[0], p, u_s, z_s) is not None
    has_pu_enrich = basis.n_nodal_enrichments > 0
    ref_nodes = (
        jnp.asarray(basis.ref_element.reference_nodes, dtype=jnp.float64)
        if has_pu_enrich
        else pts[:1]
    )
    val_key = ("_validate_jit", has_raw, has_pu_enrich, int(pts.shape[0]))
    cache = getattr(basis, "_jit_cache", None)
    if cache is None:
        cache = {}
        basis._jit_cache = cache
    val_fn = cache.get(val_key)
    if val_fn is None:
        n_loc = basis.n_local_shape_functions
        n_nodal = basis.n_nodal_shape_functions
        n_dpn = basis.n_dofs_per_node
        n_lag = basis.n_lagrange_nodes

        @jax.jit
        def val_fn(pts_in, ref_nodes_in, p_in, u_in, z_in):
            if has_raw:
                raw_H = jax.vmap(
                    jax.jacfwd(jax.jacfwd(lambda x: basis.eval_raw_network(x, p_in, u_in, z_in)))
                )(pts_in)
                raw_finite = jnp.all(jnp.isfinite(raw_H))
                raw_norm = jnp.max(jnp.linalg.norm(raw_H.reshape(pts_in.shape[0], -1), axis=-1))
            else:
                raw_finite = jnp.asarray(True)
                raw_norm = jnp.asarray(jnp.inf, dtype=jnp.float64)

            phi_H = jax.vmap(
                jax.jacfwd(jax.jacfwd(lambda x: basis.eval_point(x, p_in, u_in, z_in)))
            )(pts_in)
            phi_finite = jnp.all(jnp.isfinite(phi_H))
            phi_norm = jnp.max(
                jnp.linalg.norm(phi_H.reshape(pts_in.shape[0], n_loc, -1), axis=-1)
            )

            phi_vals = jax.vmap(lambda x: basis.eval_point(x, p_in, u_in, z_in))(pts_in)
            primary_phi = phi_vals[:, :n_nodal:n_dpn]
            pu_error = jnp.max(jnp.abs(jnp.sum(primary_phi, axis=-1) - 1.0))

            if has_pu_enrich:
                at_nodes = jax.vmap(lambda x: basis.eval_point(x, p_in, u_in, z_in))(ref_nodes_in)
                nodal_view = at_nodes[:, :n_nodal].reshape(n_lag, n_lag, n_dpn)
                vs_error = jnp.max(jnp.abs(nodal_view[:, :, 1:]))
            else:
                vs_error = jnp.asarray(0.0, dtype=jnp.float64)

            return raw_finite, raw_norm, phi_finite, phi_norm, pu_error, vs_error

        cache[val_key] = val_fn

    raw_fin_a, raw_h_a, phi_fin_a, phi_h_a, pu_err_a, vs_err_a = val_fn(
        pts, ref_nodes, p, u_s, z_s
    )
    raw_hess_norm = float(raw_h_a)
    phi_hess_norm = float(phi_h_a)
    pu_err = float(pu_err_a)
    vertex_shift_err = float(vs_err_a)

    if has_raw:
        if not bool(raw_fin_a):
            raise ValueError(
                f"{type(basis).__name__} produced non-finite second-order derivatives "
                f"d^2 N_theta / d xi^2. Use smooth C^2 activations (e.g., jax.nn.tanh, gelu, silu)."
            )
        if raw_hess_norm <= float(hessian_tol):
            raise ValueError(
                f"Learned basis {type(basis).__name__} has trivial second-order derivative on its "
                f"raw network output: max ||d^2 N_theta / d xi^2||_F = {raw_hess_norm:.3e} <= {hessian_tol:.3e}. "
                f"Piecewise-linear activations (e.g., ReLU/LeakyReLU), purely affine maps, or "
                f"zero-initialized output weights are not permitted; use a C^2 activation "
                f"(tanh/gelu/silu) with small non-zero weight initialization."
            )

    if not bool(phi_fin_a):
        raise ValueError(
            f"{type(basis).__name__} produced non-finite second-order basis derivatives d^2 Phi / d xi^2."
        )
    if phi_hess_norm <= float(hessian_tol):
        raise ValueError(
            f"Learned basis {type(basis).__name__} has trivial second-order basis derivative: "
            f"max ||d^2 Phi / d xi^2||_F = {phi_hess_norm:.3e} <= {hessian_tol:.3e}."
        )

    if check_partition_of_unity and pu_err > 1e-9:
        raise ValueError(
            f"Primary nodal basis of {type(basis).__name__} violates partition of unity: "
            f"max |sum_a Phi_a^(0) - 1| = {pu_err:.3e} > 1e-9."
        )

    if has_pu_enrich and vertex_shift_err > 1e-9:
        raise ValueError(
            f"Shifted nodal PU enrichments of {type(basis).__name__} must vanish at mesh vertices "
            f"(got max |Phi_PU(xi_b)| = {vertex_shift_err:.3e} > 1e-9)."
        )

    return BasisValidationReport(
        raw_hessian_norm=raw_hess_norm,
        basis_hessian_norm=phi_hess_norm,
        partition_of_unity_error=pu_err,
        vertex_shift_error=vertex_shift_err,
        passed=True,
    )
