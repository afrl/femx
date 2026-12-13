"""Pure-JAX differentiable and machine-learned numerical quadrature rules.

Provides a clean protocol (:class:`LearnedQuadrature`) and concrete implementations
for both shared reference quadrature ``(Q, P) / (Q,)`` and element-adaptive,
feature-conditioned neural quadrature ``(E, Q, P) / (E, Q)``:

- :class:`MockLearnedQuadrature`: wraps a known analytical :class:`QuadratureRule`
  as a differentiable learned quadrature (exact reproduction at default parameters,
  with optional per-element feature conditioning for mock-up tests and benchmarks).
- :class:`ParameterizedQuadrature`: directly optimizes reference quadrature points
  and weights ``(xi_q, w_q)`` end-to-end via ``jax.grad`` through PDE solves.
- :class:`AdaptiveMLPQuadrature`: per-element MLP conditioned on ``cell_features``
  ``(E, F)`` predicting strictly interior points and strictly positive, volume-
  preserving weights for heterogeneous/interface-rich elements.
- :class:`CustomLearnedQuadrature`: framework-agnostic wrapper for arbitrary
  pure-JAX callables (Flax, Equinox, Haiku, or analytical parameterizations).
- :func:`validate_learned_quadrature`: fail-fast physics and numerical validation
  enforcing strict domain confinement, positive weights, exact reference volume,
  centroid moment reporting, and finite parameter gradients.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .elements import CellType
from .quadrature import QuadratureRule, make_quadrature


# ---------------------------------------------------------------------------
# Reference-cell geometry & smooth constrained <-> unconstrained maps
# ---------------------------------------------------------------------------

def reference_cell_volume(cell_type: CellType) -> float:
    """Exact measure ``|K_hat|`` of the reference cell."""
    if cell_type == CellType.INTERVAL:
        return 2.0
    if cell_type == CellType.QUAD:
        return 4.0
    if cell_type == CellType.HEXAHEDRON:
        return 8.0
    if cell_type == CellType.TRIANGLE:
        return 0.5
    if cell_type == CellType.TETRAHEDRON:
        return 1.0 / 6.0
    raise ValueError(f"Unsupported cell_type: {cell_type}.")


def reference_cell_centroid(cell_type: CellType) -> np.ndarray:
    """Centroid of the reference cell, shape ``(P,)``."""
    if cell_type == CellType.INTERVAL:
        return np.array([0.0], dtype=np.float64)
    if cell_type == CellType.QUAD:
        return np.array([0.0, 0.0], dtype=np.float64)
    if cell_type == CellType.HEXAHEDRON:
        return np.array([0.0, 0.0, 0.0], dtype=np.float64)
    if cell_type == CellType.TRIANGLE:
        return np.array([1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
    if cell_type == CellType.TETRAHEDRON:
        return np.array([0.25, 0.25, 0.25], dtype=np.float64)
    raise ValueError(f"Unsupported cell_type: {cell_type}.")


def map_unconstrained_to_cell(
    cell_type: CellType,
    raw: jax.Array,
    *,
    margin: float = 1e-6,
) -> jax.Array:
    """Smoothly map unconstrained coordinates ``(..., P)`` into the strict interior of ``K_hat``."""
    raw = jnp.asarray(raw, dtype=jnp.float64)
    if not (0.0 <= float(margin) < 0.25):
        raise ValueError(f"margin must lie in [0, 0.25), got {margin}.")
    scale = jnp.asarray(1.0 - float(margin), dtype=jnp.float64)

    if cell_type in (CellType.INTERVAL, CellType.QUAD, CellType.HEXAHEDRON):
        return scale * jnp.tanh(raw)

    if cell_type in (CellType.TRIANGLE, CellType.TETRAHEDRON):
        p_dim = cell_type.topological_dim
        zeros = jnp.zeros(raw.shape[:-1] + (1,), dtype=jnp.float64)
        logits = jnp.concatenate([raw, zeros], axis=-1)
        b_raw = jax.nn.softmax(logits, axis=-1)
        b = scale * b_raw + jnp.asarray(float(margin) / (p_dim + 1), dtype=jnp.float64)
        return b[..., :-1]

    raise ValueError(f"Unsupported cell_type: {cell_type}.")


def map_cell_to_unconstrained(
    cell_type: CellType,
    xi: np.ndarray | jax.Array,
    *,
    margin: float = 1e-6,
) -> jax.Array:
    """Exact inverse of :func:`map_unconstrained_to_cell` for warm-starting from known rules."""
    pts = jnp.asarray(xi, dtype=jnp.float64)
    if pts.ndim == 1 and cell_type.topological_dim == 1:
        pts = pts[:, None]
    scale = jnp.asarray(1.0 - float(margin), dtype=jnp.float64)
    eps = jnp.asarray(1e-12, dtype=jnp.float64)

    if cell_type in (CellType.INTERVAL, CellType.QUAD, CellType.HEXAHEDRON):
        u = jnp.clip(pts / scale, -1.0 + eps, 1.0 - eps)
        return jnp.arctanh(u)

    if cell_type in (CellType.TRIANGLE, CellType.TETRAHEDRON):
        p_dim = cell_type.topological_dim
        b_last = 1.0 - jnp.sum(pts, axis=-1, keepdims=True)
        b = jnp.concatenate([pts, b_last], axis=-1)
        b_raw = (b - jnp.asarray(float(margin) / (p_dim + 1), dtype=jnp.float64)) / scale
        b_raw = jnp.clip(b_raw, eps, 1.0)
        return jnp.log(b_raw[..., :-1] / b_raw[..., -1:])

    raise ValueError(f"Unsupported cell_type: {cell_type}.")


def map_unconstrained_to_weights(cell_type: CellType, raw_w: jax.Array) -> jax.Array:
    """Map unconstrained logits ``(..., Q)`` to strictly positive weights summing to ``|K_hat|``."""
    raw_w = jnp.asarray(raw_w, dtype=jnp.float64)
    vol = jnp.asarray(reference_cell_volume(cell_type), dtype=jnp.float64)
    return jax.nn.softmax(raw_w, axis=-1) * vol


def map_weights_to_unconstrained(
    cell_type: CellType,
    weights: np.ndarray | jax.Array,
) -> jax.Array:
    """Inverse of :func:`map_unconstrained_to_weights` up to an additive constant."""
    w = jnp.asarray(weights, dtype=jnp.float64)
    vol = jnp.asarray(reference_cell_volume(cell_type), dtype=jnp.float64)
    frac = jnp.maximum(w / vol, jnp.asarray(1e-30, dtype=jnp.float64))
    log_w = jnp.log(frac)
    return log_w - jnp.mean(log_w, axis=-1, keepdims=True)


def project_centroid_exact(
    cell_type: CellType,
    points: jax.Array,
    weights: jax.Array,
    *,
    margin: float = 1e-6,
) -> jax.Array:
    """Project interior points so ``sum_q w_q xi_q == |K_hat| * centroid(K_hat)`` identically.

    Uses a smooth convex contraction toward the cell centroid only when shifting would
    otherwise approach the boundary, guaranteeing:
    1. Exact first-moment (linear polynomial) integration on every element (so Q1/H1
       constant-strain patch tests pass to machine precision).
    2. Strict interior confinement inside ``K_hat``.
    3. Exact identity map on any already centroid-exact rule (such as all Gauss rules).
    """
    pts = jnp.asarray(points, dtype=jnp.float64)
    wts = jnp.asarray(weights, dtype=jnp.float64)
    vol = jnp.asarray(reference_cell_volume(cell_type), dtype=jnp.float64)

    if cell_type in (CellType.INTERVAL, CellType.QUAD, CellType.HEXAHEDRON):
        bar = jnp.einsum("...q,...qp->...p", wts, pts) / vol
        shifted = pts - bar[..., None, :]
        r_max = jnp.max(jnp.abs(shifted), axis=(-2, -1), keepdims=True)
        limit = jnp.asarray(1.0 - float(margin), dtype=jnp.float64)
        tau = limit / jnp.maximum(limit, r_max)
        return tau * shifted

    if cell_type in (CellType.TRIANGLE, CellType.TETRAHEDRON):
        p_dim = cell_type.topological_dim
        b_last = 1.0 - jnp.sum(pts, axis=-1, keepdims=True)
        b = jnp.concatenate([pts, b_last], axis=-1)
        b_bar = jnp.einsum("...q,...qi->...i", wts, b) / vol
        diff = b - b_bar[..., None, :]
        c_val = jnp.asarray(1.0 / (p_dim + 1), dtype=jnp.float64)
        min_b = jnp.asarray(float(margin) / (p_dim + 1), dtype=jnp.float64)
        d_min = jnp.min(diff, axis=(-2, -1), keepdims=True)
        tau = jnp.minimum(
            jnp.asarray(1.0, dtype=jnp.float64),
            (c_val - min_b) / jnp.maximum(-d_min, jnp.asarray(1e-30, dtype=jnp.float64)),
        )
        b_out = c_val + tau * diff
        return b_out[..., :-1]

    raise ValueError(f"Unsupported cell_type: {cell_type}.")


def _cell_boundary_violation(cell_type: CellType, pts: np.ndarray) -> float:
    """Return max violation > 0 if any point lies on/outside ``K_hat`` (<= 0 means strictly interior)."""
    if cell_type in (CellType.INTERVAL, CellType.QUAD, CellType.HEXAHEDRON):
        return float(np.max(np.abs(pts) - 1.0))
    if cell_type in (CellType.TRIANGLE, CellType.TETRAHEDRON):
        v_low = float(np.max(-pts))
        v_sum = float(np.max(np.sum(pts, axis=-1) - 1.0))
        return max(v_low, v_sum)
    raise ValueError(f"Unsupported cell_type: {cell_type}.")


def _init_mlp_params(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    *,
    seed: int = 0,
    output_scale: float = 0.0,
) -> list[dict[str, jax.Array]]:
    """Deterministic float64 MLP parameter list with Xavier hidden init and scaled output init."""
    rng = np.random.default_rng(int(seed))
    dims = [int(in_dim), *(int(h) for h in hidden_dims), int(out_dim)]
    layers: list[dict[str, jax.Array]] = []
    for i in range(len(dims) - 1):
        fan_in, fan_out = dims[i], dims[i + 1]
        is_last = i == len(dims) - 2
        if is_last:
            std = float(output_scale) / max(np.sqrt(fan_in), 1.0)
        else:
            std = np.sqrt(2.0 / (fan_in + fan_out))
        W = rng.normal(0.0, std, size=(fan_in, fan_out)).astype(np.float64)
        b = np.zeros((fan_out,), dtype=np.float64)
        layers.append({"W": jnp.asarray(W), "b": jnp.asarray(b)})
    return layers


def _eval_mlp(
    layers: Sequence[dict[str, jax.Array]],
    x: jax.Array,
    activation: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    h = x
    for layer in layers[:-1]:
        h = activation(h @ layer["W"] + layer["b"])
    last = layers[-1]
    return h @ last["W"] + last["b"]


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class LearnedQuadrature(ABC):
    """Protocol for pure-JAX differentiable and machine-learned quadrature rules."""

    is_learned: bool = True

    def __init__(
        self,
        cell_type: CellType,
        n_points: int,
        *,
        degree: int = 1,
        n_cell_features: int = 0,
        per_element: bool = False,
    ) -> None:
        if int(n_points) < 1:
            raise ValueError(f"n_points must be >= 1, got {n_points}.")
        if int(n_cell_features) < 0:
            raise ValueError(f"n_cell_features must be >= 0, got {n_cell_features}.")
        if int(n_cell_features) > 0 and not per_element:
            raise ValueError("per_element must be True when n_cell_features > 0.")
        self._cell_type = cell_type
        self._n_points = int(n_points)
        self._degree = int(degree)
        self._n_cell_features = int(n_cell_features)
        self._per_element = bool(per_element)

    @property
    def cell_type(self) -> CellType:
        return self._cell_type

    @property
    def parametric_dim(self) -> int:
        return self._cell_type.topological_dim

    @property
    def n_points(self) -> int:
        return self._n_points

    @property
    def degree(self) -> int:
        return self._degree

    @property
    def n_cell_features(self) -> int:
        return self._n_cell_features

    @property
    def is_per_element(self) -> bool:
        return self._per_element

    @abstractmethod
    def default_params(self) -> Any:
        """Return default JAX PyTree of learnable quadrature parameters."""

    @abstractmethod
    def evaluate_jax(
        self,
        quad_params: Any = None,
        cell_features: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Evaluate ``(points, weights)`` in pure JAX (float64).

        Returns
        -------
        points : jax.Array
            Shape ``(Q, P)`` for shared rules or ``(E, Q, P)`` for per-element rules.
        weights : jax.Array
            Shape ``(Q,)`` for shared rules or ``(E, Q)`` for per-element rules.
        """

    def to_quadrature_rule(self, quad_params: Any = None) -> QuadratureRule:
        """Materialize a static :class:`QuadratureRule` snapshot (shared rules only)."""
        if self.is_per_element:
            raise ValueError(
                "Per-element LearnedQuadrature cannot be converted to a single static "
                "QuadratureRule; evaluate it via evaluate_jax(quad_params, cell_features)."
            )
        pts, wts = self.evaluate_jax(quad_params=quad_params, cell_features=None)
        pts_np = np.asarray(pts, dtype=np.float64).copy()
        wts_np = np.asarray(wts, dtype=np.float64).copy()
        pts_np.setflags(write=False)
        wts_np.setflags(write=False)
        return QuadratureRule(
            points=pts_np,
            weights=wts_np,
            degree=self.degree,
            cell_type=self.cell_type,
        )


# ---------------------------------------------------------------------------
# Concrete Implementations
# ---------------------------------------------------------------------------

class MockLearnedQuadrature(LearnedQuadrature):
    """Wraps a known analytical :class:`QuadratureRule` as a differentiable ML quadrature.

    At default parameters (zero residual perturbations), reproduces the wrapped
    known rule to machine precision (``~1e-15``) while exposing smooth,
    constrained parameters ``quad_params`` for end-to-end AD, sensitivity checks,
    and mock-up workflows.

    When ``per_element=True`` and ``n_cell_features > 0``, also exposes linear
    feature-conditioned residual maps ``(W_points, W_weights)`` (initialized to
    zero or optional ``feature_blend_rule``) so per-element adaptive ML quadrature
    can be tested against known exact rules.
    """

    def __init__(
        self,
        base_rule: QuadratureRule | None = None,
        *,
        cell_type: CellType | None = None,
        degree: int | None = None,
        per_element: bool = False,
        n_cell_features: int = 0,
        margin: float = 1e-6,
    ) -> None:
        if base_rule is None:
            if cell_type is None or degree is None:
                raise ValueError(
                    "Provide either `base_rule` or both `cell_type` and `degree`."
                )
            base_rule = make_quadrature(cell_type, int(degree))
        self._base_rule = base_rule
        self._margin = float(margin)
        pts_np = np.asarray(base_rule.points, dtype=np.float64)
        if pts_np.ndim == 1:
            pts_np = pts_np[:, None]
        super().__init__(
            base_rule.cell_type,
            int(base_rule.n_points),
            degree=int(base_rule.degree),
            n_cell_features=int(n_cell_features),
            per_element=bool(per_element or int(n_cell_features) > 0),
        )
        self._base_raw_points = map_cell_to_unconstrained(
            self.cell_type, pts_np, margin=self._margin
        )
        self._base_raw_weights = map_weights_to_unconstrained(
            self.cell_type, base_rule.weights
        )

    @property
    def base_rule(self) -> QuadratureRule:
        return self._base_rule

    def default_params(self) -> dict[str, jax.Array]:
        p: dict[str, jax.Array] = {
            "delta_points": jnp.zeros((self.n_points, self.parametric_dim), dtype=jnp.float64),
            "delta_weights": jnp.zeros((self.n_points,), dtype=jnp.float64),
        }
        if self.n_cell_features > 0:
            p["W_points"] = jnp.zeros(
                (self.n_cell_features, self.n_points, self.parametric_dim),
                dtype=jnp.float64,
            )
            p["W_weights"] = jnp.zeros(
                (self.n_cell_features, self.n_points),
                dtype=jnp.float64,
            )
        return p

    def evaluate_jax(
        self,
        quad_params: Any = None,
        cell_features: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        p = self.default_params() if quad_params is None else quad_params
        raw_pts = self._base_raw_points + jnp.asarray(p["delta_points"], dtype=jnp.float64)
        raw_wts = self._base_raw_weights + jnp.asarray(p["delta_weights"], dtype=jnp.float64)

        if self.is_per_element:
            if cell_features is None:
                raise ValueError(
                    "Per-element MockLearnedQuadrature requires `cell_features` of shape (E, F)."
                )
            z = jnp.asarray(cell_features, dtype=jnp.float64)
            if z.ndim == 1:
                z = z[:, None]
            if self.n_cell_features > 0:
                if z.shape[1] != self.n_cell_features:
                    raise ValueError(
                        f"Expected cell_features with F={self.n_cell_features}, got {z.shape}."
                    )
                dp_e = jnp.einsum("ef,fqp->eqp", z, jnp.asarray(p["W_points"], dtype=jnp.float64))
                dw_e = jnp.einsum("ef,fq->eq", z, jnp.asarray(p["W_weights"], dtype=jnp.float64))
                raw_pts_e = raw_pts[None, :, :] + dp_e
                raw_wts_e = raw_wts[None, :] + dw_e
            else:
                n_e = z.shape[0]
                raw_pts_e = jnp.broadcast_to(raw_pts[None, :, :], (n_e, self.n_points, self.parametric_dim))
                raw_wts_e = jnp.broadcast_to(raw_wts[None, :], (n_e, self.n_points))
            pts = map_unconstrained_to_cell(self.cell_type, raw_pts_e, margin=self._margin)
            wts = map_unconstrained_to_weights(self.cell_type, raw_wts_e)
            return pts, wts

        pts = map_unconstrained_to_cell(self.cell_type, raw_pts, margin=self._margin)
        wts = map_unconstrained_to_weights(self.cell_type, raw_wts)
        return pts, wts


class ParameterizedQuadrature(LearnedQuadrature):
    """Directly parameterized differentiable reference quadrature ``(xi_q, w_q)``.

    Enforces strict interior confinement (via ``tanh`` or simplex ``softmax``) and
    strictly positive, volume-preserving weights (via ``softmax * |K_hat|``).
    """

    def __init__(
        self,
        cell_type: CellType,
        n_points: int | None = None,
        *,
        init_rule: QuadratureRule | None = None,
        init_degree: int | None = None,
        enforce_centroid_exactness: bool = False,
        seed: int = 0,
        margin: float = 1e-6,
    ) -> None:
        self._margin = float(margin)
        self._enforce_centroid_exactness = bool(enforce_centroid_exactness)
        if init_rule is None and init_degree is not None:
            init_rule = make_quadrature(cell_type, int(init_degree))

        if init_rule is not None:
            if init_rule.cell_type != cell_type:
                raise ValueError(
                    f"init_rule.cell_type ({init_rule.cell_type}) does not match {cell_type}."
                )
            pts_np = np.asarray(init_rule.points, dtype=np.float64)
            if pts_np.ndim == 1:
                pts_np = pts_np[:, None]
            q_eff = int(init_rule.n_points)
            if n_points is not None and int(n_points) != q_eff:
                raise ValueError(
                    f"n_points={n_points} conflicts with init_rule.n_points={q_eff}."
                )
            deg_eff = int(init_rule.degree)
            raw_pts0 = map_cell_to_unconstrained(cell_type, pts_np, margin=self._margin)
            raw_wts0 = map_weights_to_unconstrained(cell_type, init_rule.weights)
        else:
            if n_points is None:
                raise ValueError(
                    "Provide `n_points`, `init_rule`, or `init_degree` for ParameterizedQuadrature."
                )
            q_eff = int(n_points)
            deg_eff = max(1, q_eff)
            rng = np.random.default_rng(int(seed))
            p_dim = cell_type.topological_dim
            raw_pts0 = jnp.asarray(rng.normal(0.0, 0.5, size=(q_eff, p_dim)), dtype=jnp.float64)
            raw_wts0 = jnp.zeros((q_eff,), dtype=jnp.float64)

        super().__init__(cell_type, q_eff, degree=deg_eff, n_cell_features=0, per_element=False)
        self._default_params = {"raw_points": raw_pts0, "raw_weights": raw_wts0}

    def default_params(self) -> dict[str, jax.Array]:
        return self._default_params

    def evaluate_jax(
        self,
        quad_params: Any = None,
        cell_features: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        p = self._default_params if quad_params is None else quad_params
        pts = map_unconstrained_to_cell(
            self.cell_type, jnp.asarray(p["raw_points"], dtype=jnp.float64), margin=self._margin
        )
        wts = map_unconstrained_to_weights(
            self.cell_type, jnp.asarray(p["raw_weights"], dtype=jnp.float64)
        )
        if self._enforce_centroid_exactness:
            pts = project_centroid_exact(self.cell_type, pts, wts, margin=self._margin)
        return pts, wts


class AdaptiveMLPQuadrature(LearnedQuadrature):
    """Per-element feature-conditioned neural quadrature ``z_e -> (xi_{e,q}, w_{e,q})``.

    Predicts smooth bounded residual shifts in unconstrained coordinates around a
    positive base reference rule, guaranteeing strictly interior points and
    strictly positive, volume-preserving weights on every element.
    """

    def __init__(
        self,
        cell_type: CellType,
        n_cell_features: int,
        *,
        base_rule: QuadratureRule | None = None,
        base_degree: int = 2,
        hidden_dims: Sequence[int] = (16, 16),
        activation: Callable[[jax.Array], jax.Array] = jax.nn.tanh,
        max_point_shift: float = 1.5,
        max_weight_shift: float = 2.0,
        enforce_centroid_exactness: bool = True,
        output_scale: float = 0.0,
        seed: int = 0,
        margin: float = 1e-6,
    ) -> None:
        if int(n_cell_features) < 1:
            raise ValueError(
                f"AdaptiveMLPQuadrature requires n_cell_features >= 1, got {n_cell_features}."
            )
        if float(max_point_shift) <= 0.0 or float(max_weight_shift) <= 0.0:
            raise ValueError("max_point_shift and max_weight_shift must be > 0.")

        if base_rule is None:
            base_rule = make_quadrature(cell_type, int(base_degree))
        if base_rule.cell_type != cell_type:
            raise ValueError(
                f"base_rule.cell_type ({base_rule.cell_type}) does not match {cell_type}."
            )

        self._base_rule = base_rule
        self._activation = activation
        self._hidden_dims = tuple(int(h) for h in hidden_dims)
        self._max_point_shift = float(max_point_shift)
        self._max_weight_shift = float(max_weight_shift)
        self._enforce_centroid_exactness = bool(enforce_centroid_exactness)
        self._margin = float(margin)

        pts_np = np.asarray(base_rule.points, dtype=np.float64)
        if pts_np.ndim == 1:
            pts_np = pts_np[:, None]
        super().__init__(
            cell_type,
            int(base_rule.n_points),
            degree=int(base_rule.degree),
            n_cell_features=int(n_cell_features),
            per_element=True,
        )
        self._base_raw_points = map_cell_to_unconstrained(
            cell_type, pts_np, margin=self._margin
        )
        self._base_raw_weights = map_weights_to_unconstrained(cell_type, base_rule.weights)
        out_dim = self.n_points * (self.parametric_dim + 1)
        self._default_params = {
            "mlp": _init_mlp_params(
                self.n_cell_features,
                self._hidden_dims,
                out_dim,
                seed=seed,
                output_scale=output_scale,
            ),
            "base_delta_points": jnp.zeros(
                (self.n_points, self.parametric_dim), dtype=jnp.float64
            ),
            "base_delta_weights": jnp.zeros((self.n_points,), dtype=jnp.float64),
        }

    def init_params(self, *, seed: int = 0, output_scale: float = 0.05) -> dict[str, Any]:
        out_dim = self.n_points * (self.parametric_dim + 1)
        return {
            "mlp": _init_mlp_params(
                self.n_cell_features,
                self._hidden_dims,
                out_dim,
                seed=seed,
                output_scale=output_scale,
            ),
            "base_delta_points": jnp.zeros(
                (self.n_points, self.parametric_dim), dtype=jnp.float64
            ),
            "base_delta_weights": jnp.zeros((self.n_points,), dtype=jnp.float64),
        }

    def default_params(self) -> dict[str, Any]:
        return self._default_params

    def evaluate_jax(
        self,
        quad_params: Any = None,
        cell_features: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        if cell_features is None:
            raise ValueError(
                "AdaptiveMLPQuadrature requires `cell_features` of shape (E, F)."
            )
        z = jnp.asarray(cell_features, dtype=jnp.float64)
        if z.ndim == 1:
            z = z[:, None]
        if z.ndim != 2 or z.shape[1] != self.n_cell_features:
            raise ValueError(
                f"Expected cell_features of shape (E, {self.n_cell_features}), got {z.shape}."
            )
        p = self._default_params if quad_params is None else quad_params
        n_e = z.shape[0]
        q_cnt = self.n_points
        p_dim = self.parametric_dim

        raw_out = _eval_mlp(p["mlp"], z, self._activation)  # (E, Q*(P+1))
        n_pt_out = q_cnt * p_dim
        dp = self._max_point_shift * jnp.tanh(raw_out[:, :n_pt_out]).reshape(n_e, q_cnt, p_dim)
        dw = self._max_weight_shift * jnp.tanh(raw_out[:, n_pt_out:]).reshape(n_e, q_cnt)

        base_pts = self._base_raw_points + jnp.asarray(p["base_delta_points"], dtype=jnp.float64)
        base_wts = self._base_raw_weights + jnp.asarray(p["base_delta_weights"], dtype=jnp.float64)

        pts = map_unconstrained_to_cell(self.cell_type, base_pts[None, :, :] + dp, margin=self._margin)
        wts = map_unconstrained_to_weights(self.cell_type, base_wts[None, :] + dw)
        if self._enforce_centroid_exactness:
            pts = project_centroid_exact(self.cell_type, pts, wts, margin=self._margin)
        return pts, wts


class CustomLearnedQuadrature(LearnedQuadrature):
    """Framework-agnostic wrapper for any pure-JAX quadrature callable.

    ``eval_fn(quad_params, cell_features) -> (points, weights)`` must return:
    - ``points`` of shape ``(Q, P)`` and ``weights`` of shape ``(Q,)`` when ``per_element=False``
    - ``points`` of shape ``(E, Q, P)`` and ``weights`` of shape ``(E, Q)`` when ``per_element=True``
    """

    def __init__(
        self,
        cell_type: CellType,
        n_points: int,
        eval_fn: Callable[[Any, jax.Array | None], tuple[jax.Array, jax.Array]],
        default_params: Any,
        *,
        degree: int = 1,
        n_cell_features: int = 0,
        per_element: bool = False,
    ) -> None:
        super().__init__(
            cell_type,
            n_points,
            degree=degree,
            n_cell_features=n_cell_features,
            per_element=per_element,
        )
        if not callable(eval_fn):
            raise TypeError("CustomLearnedQuadrature eval_fn must be callable.")
        self._eval_fn = eval_fn
        self._default_params = default_params

    def default_params(self) -> Any:
        return self._default_params

    def evaluate_jax(
        self,
        quad_params: Any = None,
        cell_features: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        p = self._default_params if quad_params is None else quad_params
        pts, wts = self._eval_fn(p, cell_features)
        pts_arr = jnp.asarray(pts, dtype=jnp.float64)
        wts_arr = jnp.asarray(wts, dtype=jnp.float64)
        return pts_arr, wts_arr


# ---------------------------------------------------------------------------
# Fail-Fast Physics & Numerical Validation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QuadratureValidationReport:
    """Diagnostic summary returned by :func:`validate_learned_quadrature`."""

    passed: bool
    min_weight: float
    max_volume_error: float
    max_boundary_violation: float
    max_centroid_error: float
    grad_finite: bool
    n_points: int
    is_per_element: bool


def validate_learned_quadrature(
    quad: LearnedQuadrature,
    quad_params: Any = None,
    *,
    cell_features_sample: np.ndarray | jax.Array | None = None,
    vol_tol: float = 1e-10,
    min_weight: float = 1e-12,
    require_linear_exactness: bool = False,
    centroid_tol: float = 1e-10,
    check_grad: bool = True,
) -> QuadratureValidationReport:
    """Validate positivity, domain confinement, volume exactness, and AD finiteness.

    Raises :class:`ValueError` with an actionable message if any check fails.
    """
    p = quad.default_params() if quad_params is None else quad_params
    p_dim = quad.parametric_dim
    q_cnt = quad.n_points

    z_eval: jax.Array | None = None
    if quad.is_per_element:
        if cell_features_sample is not None:
            z_arr = jnp.asarray(cell_features_sample, dtype=jnp.float64)
            if z_arr.ndim == 1:
                z_arr = z_arr[None, :]
            z_eval = z_arr
        else:
            f_dim = max(quad.n_cell_features, 1)
            z_eval = jnp.zeros((2, f_dim), dtype=jnp.float64)

    pts_j, wts_j = quad.evaluate_jax(p, cell_features=z_eval)
    if isinstance(pts_j, jax.core.Tracer) or isinstance(wts_j, jax.core.Tracer):
        return QuadratureValidationReport(
            passed=True,
            min_weight=float("nan"),
            max_volume_error=float("nan"),
            max_boundary_violation=float("nan"),
            max_centroid_error=float("nan"),
            grad_finite=True,
            n_points=q_cnt,
            is_per_element=quad.is_per_element,
        )

    pts = np.asarray(pts_j, dtype=np.float64)
    wts = np.asarray(wts_j, dtype=np.float64)

    if quad.is_per_element:
        assert z_eval is not None
        expected_p = (int(z_eval.shape[0]), q_cnt, p_dim)
        expected_w = (int(z_eval.shape[0]), q_cnt)
    else:
        expected_p = (q_cnt, p_dim)
        expected_w = (q_cnt,)

    if pts.shape != expected_p:
        raise ValueError(
            f"LearnedQuadrature points must have shape {expected_p}, got {pts.shape}."
        )
    if wts.shape != expected_w:
        raise ValueError(
            f"LearnedQuadrature weights must have shape {expected_w}, got {wts.shape}."
        )
    if not (np.all(np.isfinite(pts)) and np.all(np.isfinite(wts))):
        raise ValueError("LearnedQuadrature produced non-finite (NaN/Inf) points or weights.")

    min_w = float(np.min(wts))
    if min_w < float(min_weight):
        raise ValueError(
            f"LearnedQuadrature weights must be strictly positive (>= {min_weight:.1e}), "
            f"got min(w) = {min_w:.6e}. Use softmax/softplus weight parameterization to "
            "prevent indefinite stiffness matrices and hourglass modes."
        )

    vol_exact = reference_cell_volume(quad.cell_type)
    vol_sums = np.sum(wts, axis=-1)
    max_vol_err = float(np.max(np.abs(vol_sums - vol_exact)))
    if max_vol_err > float(vol_tol):
        raise ValueError(
            f"LearnedQuadrature weights must sum to reference cell volume |K_hat|={vol_exact} "
            f"(max error = {max_vol_err:.3e} > tol {vol_tol:.1e}). Normalize weights via "
            "map_unconstrained_to_weights so constant-strain patch tests hold."
        )

    max_bndry_viol = _cell_boundary_violation(quad.cell_type, pts)
    if max_bndry_viol >= 0.0:
        raise ValueError(
            f"LearnedQuadrature points must lie strictly inside reference cell {quad.cell_type} "
            f"(max boundary violation = {max_bndry_viol:.3e} >= 0). Use map_unconstrained_to_cell."
        )

    centroid_exact = reference_cell_centroid(quad.cell_type)
    first_moment = np.einsum("...q,...qp->...p", wts, pts) / vol_exact
    max_cent_err = float(np.max(np.abs(first_moment - centroid_exact)))
    if require_linear_exactness and max_cent_err > float(centroid_tol):
        raise ValueError(
            f"LearnedQuadrature failed first-moment (centroid) exactness: "
            f"max error = {max_cent_err:.3e} > tol {centroid_tol:.1e}."
        )

    grad_finite = True
    if check_grad and jax.tree_util.tree_leaves(p):
        def _probe_loss(p_in: Any) -> jax.Array:
            pt_t, wt_t = quad.evaluate_jax(p_in, cell_features=z_eval)
            return jnp.sum(wt_t * jnp.sum(pt_t * pt_t, axis=-1))

        grads = jax.grad(_probe_loss)(p)
        leaves = jax.tree_util.tree_leaves(grads)
        grad_finite = all(
            bool(jnp.all(jnp.isfinite(jnp.asarray(g))))
            for g in leaves
            if jnp.issubdtype(jnp.asarray(g).dtype, jnp.inexact)
        )
        if not grad_finite:
            raise ValueError(
                "LearnedQuadrature produced non-finite gradients with respect to quad_params."
            )

    return QuadratureValidationReport(
        passed=True,
        min_weight=min_w,
        max_volume_error=max_vol_err,
        max_boundary_violation=max_bndry_viol,
        max_centroid_error=max_cent_err,
        grad_finite=grad_finite,
        n_points=q_cnt,
        is_per_element=quad.is_per_element,
    )
