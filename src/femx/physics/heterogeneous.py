"""Heterogeneous material fields, micromechanics helpers, and compositional physics wrapper.

Provides:
- :func:`evaluate_spatial_field`: evaluates scalar, cell-wise, quadrature-wise,
  nodal/vertex (Lagrange-interpolated), or callable spatial specifications onto
  quadrature points ``(E, Q, *val_shape)`` in ``float64`` with full JAX AD support
  and $O(1)$ per-element memory inside ``vmap(jacfwd)`` tangent assembly.
- :func:`simp_penalized_modulus`: Solid Isotropic Material with Penalization (SIMP)
  density-to-modulus interpolation for topology optimization.
- :func:`halpin_tsai_orthotropic`: Halpin-Tsai micromechanics mapping local fiber
  volume fraction ``v_f(x)`` and fiber orientation ``angle_deg(x)`` to 2D or 3D
  orthotropic engineering constants.
- :class:`HeterogeneousPhysics`: compositional :class:`PhysicsModel` binding any
  base constitutive model (``LinearElasticity``, ``Hyperelasticity``,
  ``HeatDiffusion``, ``OrthotropicPlasticity``, composite plasticity/damage, etc.)
  to spatially varying material properties, automatically using point-wise
  ``jax.vmap`` dispatch over quadrature points when the wrapped model expects 0D
  scalar parameter leaves.
"""

from __future__ import annotations

from collections.abc import Mapping
import contextvars
from dataclasses import dataclass
import inspect
from typing import TYPE_CHECKING, Any, Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np

from .base import DerivedQuantitySpec, PhysicsModel
from .elasticity import Hyperelasticity, LinearElasticity
from .heat import HeatDiffusion

if TYPE_CHECKING:
    from ..fem.space import FunctionSpace


_ACTIVE_SUB_XQ_CTX: contextvars.ContextVar[jax.Array | None] = contextvars.ContextVar(
    "_femx_heterogeneous_active_sub_xq",
    default=None,
)

_VALUE_SENTINEL_KEY = "__femx_single_value__"


def _is_concrete(x: Any) -> bool:
    return not isinstance(x, jax.core.Tracer)


@dataclass(frozen=True)
class _ElementAnchorIndex:
    """$O(\\log E)$ 1D-projected binary-search index mapping ``x_q[:, 0, :]`` to element IDs in $O(1)$ memory per query."""

    anchors: jax.Array       # (E, D) float64
    proj_vec: jax.Array      # (D,) float64
    sorted_keys: jax.Array   # (E,) float64
    perm: jax.Array          # (E,) int32
    n_elements: int
    n_quad: int
    dim: int

    @classmethod
    def from_x_q(cls, x_q: np.ndarray | jax.Array) -> _ElementAnchorIndex:
        xq_np = np.asarray(x_q, dtype=np.float64)
        n_elem, n_quad, dim = xq_np.shape
        anchors_np = xq_np[:, 0, :]

        candidate_dirs = (
            np.array([1.0, 1.3141592653589793, 1.718281828459045][:dim], dtype=np.float64),
            np.array([1.4142135623730951, -0.7320508075688772, 2.23606797749979][:dim], dtype=np.float64),
            np.array([0.8660254037844386, 1.618033988749895, -1.141592653589793][:dim], dtype=np.float64),
            np.array([-1.2360679774997898, 0.915965594177219, 1.5772156649015328][:dim], dtype=np.float64),
        )
        chosen_w = candidate_dirs[0]
        for w_cand in candidate_dirs:
            keys_cand = anchors_np @ w_cand
            perm_cand = np.argsort(keys_cand, kind="mergesort")
            s_cand = keys_cand[perm_cand]
            span = max(1.0, float(s_cand[-1] - s_cand[0])) if n_elem > 1 else 1.0
            if n_elem <= 1 or float(np.min(np.diff(s_cand))) > 1e-12 * span:
                chosen_w = w_cand
                break

        keys_np = anchors_np @ chosen_w
        perm_np = np.argsort(keys_np, kind="mergesort").astype(np.int32)
        sorted_keys_np = keys_np[perm_np]
        with jax.ensure_compile_time_eval():
            anchors_jax = jnp.asarray(anchors_np, dtype=jnp.float64)
            proj_jax = jnp.asarray(chosen_w, dtype=jnp.float64)
            skeys_jax = jnp.asarray(sorted_keys_np, dtype=jnp.float64)
            perm_jax = jnp.asarray(perm_np, dtype=jnp.int32)
        return cls(
            anchors=anchors_jax,
            proj_vec=proj_jax,
            sorted_keys=skeys_jax,
            perm=perm_jax,
            n_elements=int(n_elem),
            n_quad=int(n_quad),
            dim=int(dim),
        )

    def lookup(self, x_q_sub: jax.Array) -> jax.Array:
        """Map ``x_q_sub`` of shape ``(E_sub, Q, D)`` to element indices ``(E_sub,)``."""
        pts = jax.lax.stop_gradient(x_q_sub[:, 0, :])  # (E_sub, D)
        q_keys = pts @ self.proj_vec  # (E_sub,)
        pos = jnp.searchsorted(self.sorted_keys, q_keys)  # (E_sub,)
        offsets = jnp.array([-2, -1, 0, 1], dtype=jnp.int32)
        cand_ranks = jnp.clip(pos[:, None] + offsets[None, :], 0, self.n_elements - 1)  # (E_sub, 4)
        cand_elems = self.perm[cand_ranks]  # (E_sub, 4)
        cand_anchors = self.anchors[cand_elems]  # (E_sub, 4, D)
        d2 = jnp.sum((cand_anchors - pts[:, None, :]) ** 2, axis=-1)  # (E_sub, 4)
        best_local = jnp.argmin(d2, axis=-1)  # (E_sub,)
        return jnp.take_along_axis(cand_elems, best_local[:, None], axis=-1)[:, 0]


def _get_space_anchor_index(space: FunctionSpace) -> _ElementAnchorIndex:
    cached = getattr(space, "_het_anchor_index", None)
    if cached is not None:
        return cached
    idx = _ElementAnchorIndex.from_x_q(space.geometry.x_q)
    if not isinstance(idx.proj_vec, jax.core.Tracer):
        try:
            setattr(space, "_het_anchor_index", idx)
        except AttributeError:
            pass
    return idx


@jax.tree_util.register_pytree_node_class
class _StaticHetParams:
    """Internal PyTree carrier enabling $O(1)$ per-element ``vmap`` slicing of static fields."""

    def __init__(self, fields: dict[str, jax.Array], spatial_keys: frozenset[str]) -> None:
        self.fields = fields
        self.spatial_keys = spatial_keys

    def tree_flatten(self) -> tuple[tuple[dict[str, jax.Array]], frozenset[str]]:
        return ((self.fields,), self.spatial_keys)

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: frozenset[str],
        children: tuple[dict[str, jax.Array]],
    ) -> _StaticHetParams:
        return cls(children[0], aux_data)


def _callable_arity(fn: Callable[..., Any]) -> tuple[int, int, bool]:
    """Return ``(min_positional, max_positional, has_varargs)`` for ``fn``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return (1, 2, True)

    min_pos = 0
    max_pos = 0
    has_varargs = False
    for p in sig.parameters.values():
        if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            max_pos += 1
            if p.default is inspect.Parameter.empty:
                min_pos += 1
        elif p.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True
    return min_pos, max_pos, has_varargs


def _invoke_spatial_callable(fn: Callable[..., Any], x_q: jax.Array, params: Any) -> Any:
    """Invoke ``fn(x_q)`` or ``fn(x_q, params)`` based on signature inspection."""
    min_pos, max_pos, has_varargs = _callable_arity(fn)
    if params is None:
        if min_pos >= 2:
            return fn(x_q, None)
        return fn(x_q)
    if max_pos >= 2 or has_varargs:
        return fn(x_q, params)
    return fn(x_q)


def _normalize_to_eq(
    arr: jax.Array,
    n_elem: int,
    n_quad: int,
) -> jax.Array:
    """Broadcast a 0D, ``(E, *s)``, or ``(E, Q, *s)`` array to ``(E, Q, *s)``."""
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, (n_elem, n_quad))
    if arr.ndim >= 2 and arr.shape[0] == n_elem and arr.shape[1] == n_quad:
        return arr
    if arr.ndim >= 1 and arr.shape[0] == n_elem:
        return jnp.broadcast_to(arr[:, None, ...], (n_elem, n_quad, *arr.shape[1:]))
    raise ValueError(
        f"Cannot broadcast array of shape {arr.shape} to quadrature grid (E={n_elem}, Q={n_quad})."
    )


def _resolve_sub_xq_for_space(
    space: FunctionSpace,
    explicit_x_q: jax.Array | None,
) -> jax.Array | None:
    """Return active subdomain/single-element ``x_q`` if ``0 < E_sub < space.n_elements``, else ``None``."""
    if space.is_mixed:
        return None
    cand = explicit_x_q if explicit_x_q is not None else _ACTIVE_SUB_XQ_CTX.get(None)
    if cand is None:
        return None
    n_elem, n_quad, dim = space.geometry.x_q.shape
    if cand.ndim == 3 and 0 < cand.shape[0] < n_elem and cand.shape[1:] == (n_quad, dim):
        return cand
    return None


def evaluate_spatial_field(
    space: FunctionSpace,
    spec: Any,
    params: Any = None,
    *,
    layout: Literal["auto", "scalar", "cell", "quad", "nodal"] = "auto",
    x_q: jax.Array | None = None,
) -> jax.Array:
    """Evaluate a material property specification onto quadrature points ``(E, Q, *val_shape)``.

    Supports:
    - Scalar ``float`` / 0D array -> ``(E, Q)``
    - Cell-wise array ``(E, *val_shape)`` -> ``(E, Q, *val_shape)``
    - Quadrature-wise array ``(E, Q, *val_shape)`` -> ``(E, Q, *val_shape)``
    - Vertex/nodal array ``(V, *val_shape)`` -> smoothly interpolated via the
      primary Lagrange basis ``space.geometry.phi`` to ``(E, Q, *val_shape)``
      (differentiable wrt nodal values)
    - Callable ``fn(x_q)`` or ``fn(x_q, params)`` receiving ``(E, Q, D)`` physical
      quadrature coordinates -> ``(E, Q, *val_shape)`` (differentiable wrt ``params``).

    When invoked inside ``HeterogeneousPhysics`` per-element ``vmap(jacfwd)`` or
    ``RegionPhysics`` subdomain dispatch, automatically evaluates only the active
    element/subdomain slice in $O(1)$ memory per element.
    """
    geom = space.geometry
    n_elem, n_quad, _ = geom.x_q.shape
    n_verts = space.n_nodes
    sub_xq = _resolve_sub_xq_for_space(space, x_q)
    target_xq = geom.x_q if sub_xq is None else sub_xq
    target_e = int(target_xq.shape[0])

    if callable(spec):
        raw = _invoke_spatial_callable(spec, target_xq, params)
        arr = jnp.asarray(raw, dtype=jnp.float64)
        if sub_xq is not None and arr.ndim >= 1 and arr.shape[0] == n_elem:
            e_idx = _get_space_anchor_index(space).lookup(sub_xq)
            arr = arr[e_idx]
        return _normalize_to_eq(arr, target_e, n_quad)

    arr = jnp.asarray(spec, dtype=jnp.float64)

    if layout == "scalar":
        if arr.ndim != 0:
            raise ValueError(f"Expected 0D scalar for layout='scalar', got shape {arr.shape}.")
        return jnp.broadcast_to(arr, (target_e, n_quad))

    if layout == "quad":
        if arr.ndim >= 2 and arr.shape[1] == n_quad:
            if arr.shape[0] == n_elem:
                if sub_xq is not None:
                    e_idx = _get_space_anchor_index(space).lookup(sub_xq)
                    return arr[e_idx]
                return arr
            if n_elem > 1 and arr.shape[0] == 1:
                return arr
            if sub_xq is not None and arr.shape[0] == target_e:
                return arr
        raise ValueError(
            f"Expected quadrature array of shape ({n_elem}, {n_quad}, *val_shape), got {arr.shape}."
        )

    if layout == "cell":
        if arr.ndim >= 1:
            if arr.shape[0] == n_elem:
                if sub_xq is not None:
                    e_idx = _get_space_anchor_index(space).lookup(sub_xq)
                    arr_sub = arr[e_idx]
                    return jnp.broadcast_to(
                        arr_sub[:, None, ...], (target_e, n_quad, *arr_sub.shape[1:])
                    )
                return jnp.broadcast_to(arr[:, None, ...], (n_elem, n_quad, *arr.shape[1:]))
            if n_elem > 1 and arr.shape[0] == 1:
                return jnp.broadcast_to(arr[:, None, ...], (1, n_quad, *arr.shape[1:]))
            if sub_xq is not None and arr.shape[0] == target_e:
                return jnp.broadcast_to(arr[:, None, ...], (target_e, n_quad, *arr.shape[1:]))
        raise ValueError(
            f"Expected cell array of shape ({n_elem}, *val_shape), got {arr.shape}."
        )

    if layout == "nodal":
        if arr.ndim < 1 or arr.shape[0] != n_verts:
            raise ValueError(
                f"Expected nodal array of shape ({n_verts}, *val_shape), got {arr.shape}."
            )
        if sub_xq is not None and n_elem > 0:
            e_idx = _get_space_anchor_index(space).lookup(sub_xq)
            arr_e = arr[space.cells[e_idx]]
            return jnp.einsum("qn,en...->eq...", geom.phi, arr_e)
        arr_e = arr[space.cells]
        return jnp.einsum("qn,en...->eq...", geom.phi, arr_e)

    if layout != "auto":
        raise ValueError(
            f"Unknown layout={layout!r}; expected 'auto', 'scalar', 'cell', 'quad', or 'nodal'."
        )

    # Automatic shape disambiguation (with O(1) subdomain/single-element support).
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, (target_e, n_quad))

    if arr.ndim >= 2 and arr.shape[0] == n_elem and arr.shape[1] == n_quad:
        if sub_xq is not None:
            e_idx = _get_space_anchor_index(space).lookup(sub_xq)
            return arr[e_idx]
        return arr

    if arr.shape[0] == n_elem and arr.shape[0] != n_verts:
        if sub_xq is not None:
            e_idx = _get_space_anchor_index(space).lookup(sub_xq)
            arr_sub = arr[e_idx]
            return jnp.broadcast_to(arr_sub[:, None, ...], (target_e, n_quad, *arr_sub.shape[1:]))
        return jnp.broadcast_to(arr[:, None, ...], (n_elem, n_quad, *arr.shape[1:]))

    if arr.shape[0] == n_verts and arr.shape[0] != n_elem:
        if sub_xq is not None and n_elem > 0:
            e_idx = _get_space_anchor_index(space).lookup(sub_xq)
            arr_e = arr[space.cells[e_idx]]
            return jnp.einsum("qn,en...->eq...", geom.phi, arr_e)
        arr_e = arr[space.cells]
        return jnp.einsum("qn,en...->eq...", geom.phi, arr_e)

    if arr.shape[0] == n_elem:
        if sub_xq is not None:
            e_idx = _get_space_anchor_index(space).lookup(sub_xq)
            arr_sub = arr[e_idx]
            return jnp.broadcast_to(arr_sub[:, None, ...], (target_e, n_quad, *arr_sub.shape[1:]))
        return jnp.broadcast_to(arr[:, None, ...], (n_elem, n_quad, *arr.shape[1:]))

    if n_elem > 1 and arr.shape[0] == 1:
        if arr.ndim >= 2 and arr.shape[1] == n_quad:
            return arr
        return jnp.broadcast_to(arr[:, None, ...], (1, n_quad, *arr.shape[1:]))

    if sub_xq is not None and arr.shape[0] == target_e:
        if arr.ndim >= 2 and arr.shape[1] == n_quad:
            return arr
        return jnp.broadcast_to(arr[:, None, ...], (target_e, n_quad, *arr.shape[1:]))

    raise ValueError(
        f"Spatial field shape {arr.shape} does not match scalar (), cell ({n_elem}, ...), "
        f"quadrature ({n_elem}, {n_quad}, ...), or nodal ({n_verts}, ...)."
    )


def simp_penalized_modulus(
    rho: jax.Array | float,
    E0: float | jax.Array,
    Emin: float = 1e-6,
    penal: float = 3.0,
) -> jax.Array:
    """Compute SIMP penalized modulus ``E(rho) = Emin + rho**penal * (E0 - Emin)``."""
    rho_arr = jnp.asarray(rho, dtype=jnp.float64)
    E0_arr = jnp.asarray(E0, dtype=jnp.float64)
    Emin_arr = jnp.asarray(Emin, dtype=jnp.float64)
    p_arr = jnp.asarray(penal, dtype=jnp.float64)
    return Emin_arr + jnp.power(rho_arr, p_arr) * (E0_arr - Emin_arr)


def halpin_tsai_orthotropic(
    v_f: float | jax.Array,
    *,
    E_f: float,
    nu_f: float,
    E_m: float,
    nu_m: float,
    dim: int = 2,
    xi_E2: float = 2.0,
    xi_G12: float = 1.0,
    angle_deg: float | jax.Array = 0.0,
) -> dict[str, jax.Array]:
    """Compute 2D or 3D Halpin-Tsai orthotropic engineering constants from fiber volume fraction."""
    if dim not in (2, 3):
        raise ValueError(f"halpin_tsai_orthotropic requires dim in (2, 3), got {dim}.")

    ef = jnp.asarray(E_f, dtype=jnp.float64)
    nuf = jnp.asarray(nu_f, dtype=jnp.float64)
    em = jnp.asarray(E_m, dtype=jnp.float64)
    num = jnp.asarray(nu_m, dtype=jnp.float64)
    xi_e = jnp.asarray(xi_E2, dtype=jnp.float64)
    xi_g = jnp.asarray(xi_G12, dtype=jnp.float64)

    if _is_concrete(ef) and float(ef) <= 0.0:
        raise ValueError(f"Fiber modulus E_f must be positive, got {E_f}.")
    if _is_concrete(em) and float(em) <= 0.0:
        raise ValueError(f"Matrix modulus E_m must be positive, got {E_m}.")
    if _is_concrete(nuf) and not (-1.0 < float(nuf) < 0.5):
        raise ValueError(f"Fiber Poisson ratio nu_f must be in (-1, 0.5), got {nu_f}.")
    if _is_concrete(num) and not (-1.0 < float(num) < 0.5):
        raise ValueError(f"Matrix Poisson ratio nu_m must be in (-1, 0.5), got {nu_m}.")

    vf_arr = jnp.asarray(v_f, dtype=jnp.float64)
    ang_arr = jnp.asarray(angle_deg, dtype=jnp.float64)
    if _is_concrete(vf_arr) and bool(jnp.any((vf_arr < -1e-12) | (vf_arr > 1.0 + 1e-12))):
        raise ValueError("Fiber volume fraction v_f must lie in [0, 1].")

    vf_b, ang_b = jnp.broadcast_arrays(vf_arr, ang_arr)
    vm_b = 1.0 - vf_b

    gf = ef / (2.0 * (1.0 + nuf))
    gm = em / (2.0 * (1.0 + num))

    E_x = vf_b * ef + vm_b * em
    nu_xy = vf_b * nuf + vm_b * num

    eta_E2 = (ef / em - 1.0) / (ef / em + xi_e)
    E_y = em * (1.0 + xi_e * eta_E2 * vf_b) / (1.0 - eta_E2 * vf_b)

    eta_G12 = (gf / gm - 1.0) / (gf / gm + xi_g)
    G_xy = gm * (1.0 + xi_g * eta_G12 * vf_b) / (1.0 - eta_G12 * vf_b)

    if dim == 2:
        return {
            "E_x": E_x,
            "E_y": E_y,
            "nu_xy": nu_xy,
            "G_xy": G_xy,
            "angle_deg": ang_b,
        }

    # Transversely isotropic 3D unidirectional ply (isotropic 2-3 plane).
    E_z = E_y
    nu_xz = nu_xy
    nu_yz_rom = vf_b * nuf + vm_b * num
    pd_upper = 1.0 - 2.0 * (nu_xy * nu_xy) * (E_y / E_x) - 1e-6
    nu_yz = jnp.minimum(nu_yz_rom, pd_upper)
    G_yz = E_y / (2.0 * (1.0 + nu_yz))
    G_xz = G_xy
    return {
        "E_x": E_x,
        "E_y": E_y,
        "E_z": E_z,
        "nu_xy": nu_xy,
        "nu_yz": nu_yz,
        "nu_xz": nu_xz,
        "G_xy": G_xy,
        "G_yz": G_yz,
        "G_xz": G_xz,
        "angle_deg": ang_b,
    }


class HeterogeneousPhysics(PhysicsModel):
    """Compositional wrapper binding any :class:`PhysicsModel` to spatially varying properties."""

    def __init__(
        self,
        base_physics: PhysicsModel,
        property_map: Callable[..., Any] | Mapping[str, Any] | Any,
        *,
        space: FunctionSpace | None = None,
        default_params: Any = None,
        vectorized_base: bool | None = None,
    ) -> None:
        if base_physics.uses_element_kernel:
            raise ValueError(
                "HeterogeneousPhysics wraps quadrature-based continuum PhysicsModel instances "
                "(uses_element_kernel=False)."
            )

        self.base_physics = base_physics
        self.property_map = property_map
        self.space = space
        self._default_params = default_params

        self.dim = base_physics.dim
        self.n_components = base_physics.n_components
        self.is_linear = base_physics.is_linear
        self.is_symmetric = base_physics.is_symmetric
        self.is_stateful = base_physics.is_stateful
        self.uses_element_kernel = False

        if vectorized_base is None:
            self._use_native_batch = isinstance(
                base_physics, (LinearElasticity, Hyperelasticity)
            )
        else:
            self._use_native_batch = bool(vectorized_base)

        self._disable_anchor_index: bool = bool(space is not None and space.is_mixed)
        self._anchor_index: _ElementAnchorIndex | None = (
            _get_space_anchor_index(space)
            if (space is not None and not space.is_mixed and space.n_elements > 0)
            else None
        )
        self._total_elements: int | None = (
            space.n_elements if (space is not None and not space.is_mixed) else None
        )

        # Pre-resolve static non-callable property specs (including nodal (V, ...) -> (E, Q, ...)
        # once at construction when space is provided) so vmap(jacfwd) slices them in O(1).
        self._static_fields: dict[str, jax.Array] = {}
        self._static_spatial_keys: set[str] = set()
        self._callable_fields: dict[str, Callable[..., Any]] = {}
        self._init_static_and_callable_specs()

        self._static_params_carrier: _StaticHetParams | None = (
            _StaticHetParams(dict(self._static_fields), frozenset(self._static_spatial_keys))
            if (self._default_params is None and len(self._static_spatial_keys) > 0)
            else None
        )
        self._material_keys: tuple[str, ...] = self._discover_material_keys()

    def _pre_resolve_static_spec(self, spec: Any) -> tuple[jax.Array, bool]:
        """Convert a non-callable spec into a static ``float64`` array and ``is_spatial`` flag."""
        if isinstance(spec, (float, int)):
            return jnp.asarray(spec, dtype=jnp.float64), False

        arr_in = jnp.asarray(spec, dtype=jnp.float64)
        if arr_in.ndim == 0:
            return arr_in, False

        if self.space is not None:
            if self.space.is_mixed:
                if (
                    isinstance(self.base_physics, HeatDiffusion)
                    and arr_in.shape == (self.dim, self.dim)
                    and self.base_physics._mode == "anisotropic_tensor"
                ):
                    return arr_in, False
                raise ValueError(
                    f"Ambiguous single-block spatial array of shape {arr_in.shape} passed to "
                    f"HeterogeneousPhysics on a mixed FunctionSpace ({len(self.space.batches)} "
                    f"element batches). Pass a spatial callable property_map(x_q[, params]) or "
                    f"scalar property value instead."
                )
            resolved = evaluate_spatial_field(self.space, arr_in)
            return resolved, True

        # space is None: arr_in is cell-wise (E, *s) or quad-wise (E, Q, *s) (or a uniform tensor
        # only when HeatDiffusion anisotropic (D, D) is passed directly, handled via base_physics).
        if (
            isinstance(self.base_physics, HeatDiffusion)
            and arr_in.shape == (self.dim, self.dim)
            and self.base_physics._mode == "anisotropic_tensor"
        ):
            return arr_in, False

        if self._total_elements is None:
            self._total_elements = int(arr_in.shape[0])
        return arr_in, True

    def _init_static_and_callable_specs(self) -> None:
        if isinstance(self.property_map, Mapping):
            for raw_k, spec in self.property_map.items():
                k = str(raw_k)
                if callable(spec):
                    self._callable_fields[k] = spec
                else:
                    arr, is_sp = self._pre_resolve_static_spec(spec)
                    self._static_fields[k] = arr
                    if is_sp:
                        self._static_spatial_keys.add(k)
        elif not callable(self.property_map):
            arr, is_sp = self._pre_resolve_static_spec(self.property_map)
            self._static_fields[_VALUE_SENTINEL_KEY] = arr
            if is_sp:
                self._static_spatial_keys.add(_VALUE_SENTINEL_KEY)

    def _discover_material_keys(self) -> tuple[str, ...]:
        """Discover mapped property names for ``material_<key>`` derived quantities."""
        if isinstance(self.property_map, Mapping):
            return tuple(str(k) for k in self.property_map.keys())
        if not callable(self.property_map):
            if isinstance(self.base_physics, HeatDiffusion):
                return ("conductivity",)
            return ("property",)

        if self.space is not None and self.space.n_elements > 0:
            xq_probe = self.space.batches[0].geometry.x_q
        else:
            xq_probe = jnp.zeros((1, 1, self.dim), dtype=jnp.float64)
        try:
            probe_out = jax.eval_shape(
                lambda xq, p: _invoke_spatial_callable(self.property_map, xq, p),
                xq_probe,
                self._default_params,
            )
            if isinstance(probe_out, Mapping):
                return tuple(str(k) for k in probe_out.keys())
        except Exception:
            pass

        if isinstance(self.base_physics, HeatDiffusion):
            return ("conductivity",)
        return ("property",)

    def default_params(self) -> Any:
        if self._static_params_carrier is not None:
            return self._static_params_carrier
        return self._default_params

    def init_state(self, n_elements: int, n_quad: int) -> Any:
        return self.base_physics.init_state(n_elements, n_quad)

    def param_element_axes(
        self,
        params: Any,
        n_elements: int,
        n_quad: int,
    ) -> Any:
        if params is None:
            return None
        if isinstance(params, _StaticHetParams):
            axes_dict = {
                k: (
                    0
                    if (k in params.spatial_keys and v.ndim >= 1 and v.shape[0] == n_elements)
                    else None
                )
                for k, v in params.fields.items()
            }
            return _StaticHetParams(axes_dict, params.spatial_keys)  # type: ignore[arg-type]

        if self.space is not None and self.space.n_nodes == n_elements:
            return jax.tree_util.tree_map(lambda _: None, params)
        return super().param_element_axes(params, n_elements, n_quad)

    def _maybe_ensure_anchor_index(self, x_q: jax.Array) -> _ElementAnchorIndex | None:
        """Lazily build ``_ElementAnchorIndex`` on concrete full-mesh ``x_q`` when ``space=None``.

        Automatically disabled on mixed spaces or when heterogeneous ``(E_b, Q_b)`` batch
        shapes are observed.
        """
        if self._disable_anchor_index:
            return None
        if self._anchor_index is not None:
            if x_q.ndim == 3 and (
                int(x_q.shape[1]) != self._anchor_index.n_quad
                or int(x_q.shape[0]) > self._anchor_index.n_elements
            ):
                self._disable_anchor_index = True
                self._anchor_index = None
                self._total_elements = None
                return None
            return self._anchor_index
        if (
            _is_concrete(x_q)
            and x_q.ndim == 3
            and x_q.shape[0] > 1
            and (self._total_elements is None or x_q.shape[0] == self._total_elements)
        ):
            idx = _ElementAnchorIndex.from_x_q(x_q)
            if not isinstance(idx.proj_vec, jax.core.Tracer):
                self._anchor_index = idx
                if self._total_elements is None:
                    self._total_elements = int(x_q.shape[0])
            return idx
        return None

    def _lookup_element_indices(self, x_q: jax.Array) -> jax.Array | None:
        """If ``x_q`` is a strict subset ``0 < E_b < E``, map to parent element indices in $O(E_b \\log E)$."""
        idx = self._maybe_ensure_anchor_index(x_q)
        if idx is None:
            return None
        n_total = idx.n_elements
        n_sub = int(x_q.shape[0])
        if n_total <= 1 or n_sub >= n_total or n_sub == 0:
            return None
        return idx.lookup(x_q)

    def _slice_if_full_mesh(
        self,
        arr: jax.Array,
        n_elem_b: int,
        n_quad: int,
        x_q: jax.Array,
        cached_e_idx: list[jax.Array | None],
    ) -> jax.Array:
        if arr.ndim == 0:
            return arr
        if arr.shape[0] == n_elem_b:
            return _normalize_to_eq(arr, n_elem_b, n_quad)

        n_total = (
            self._anchor_index.n_elements
            if self._anchor_index is not None
            else self._total_elements
        )
        if n_total is not None and arr.shape[0] == n_total and n_elem_b < n_total:
            if not cached_e_idx:
                cached_e_idx.append(self._lookup_element_indices(x_q))
            e_idx = cached_e_idx[0]
            if e_idx is not None:
                return _normalize_to_eq(arr[e_idx], n_elem_b, n_quad)

        return _normalize_to_eq(arr, n_elem_b, n_quad)

    def _evaluate_raw_dict_or_value(
        self,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[dict[str, jax.Array] | None, jax.Array | None]:
        """Evaluate ``property_map`` at ``(x_q, params)`` in $O(1)$ per element."""
        self._maybe_ensure_anchor_index(x_q)
        n_elem_b, n_quad, _ = x_q.shape

        if isinstance(params, _StaticHetParams):
            static_source = params.fields
            p_user = self._default_params
        else:
            static_source = self._static_fields
            p_user = self._default_params if params is None else params

        cached_e_idx: list[jax.Array | None] = []

        # Set subdomain/single-element x_q context so any evaluate_spatial_field(space, ...)
        # call inside a user callable evaluates only the active element(s) in O(1) memory.
        n_total_known = (
            self._anchor_index.n_elements
            if self._anchor_index is not None
            else self._total_elements
        )
        set_ctx = (n_total_known is None and n_elem_b == 1) or (
            n_total_known is not None and n_elem_b < n_total_known
        )
        ctx_token = _ACTIVE_SUB_XQ_CTX.set(x_q) if set_ctx else None
        try:
            if isinstance(self.property_map, Mapping):
                out: dict[str, jax.Array] = {}
                for raw_k in self.property_map.keys():
                    k = str(raw_k)
                    if k in self._callable_fields:
                        raw_v = _invoke_spatial_callable(self._callable_fields[k], x_q, p_user)
                        arr = jnp.asarray(raw_v, dtype=jnp.float64)
                    else:
                        arr = static_source[k]
                    out[k] = self._slice_if_full_mesh(arr, n_elem_b, n_quad, x_q, cached_e_idx)
                return out, None

            if callable(self.property_map):
                raw = _invoke_spatial_callable(self.property_map, x_q, p_user)
                if isinstance(raw, Mapping):
                    out = {}
                    for k, val in raw.items():
                        arr = jnp.asarray(val, dtype=jnp.float64)
                        out[str(k)] = self._slice_if_full_mesh(
                            arr, n_elem_b, n_quad, x_q, cached_e_idx
                        )
                    return out, None
                arr = jnp.asarray(raw, dtype=jnp.float64)
                val_norm = self._slice_if_full_mesh(arr, n_elem_b, n_quad, x_q, cached_e_idx)
                return None, val_norm

            arr = static_source[_VALUE_SENTINEL_KEY]
            if _VALUE_SENTINEL_KEY not in self._static_spatial_keys and arr.ndim > 0:
                return None, arr
            val_norm = self._slice_if_full_mesh(arr, n_elem_b, n_quad, x_q, cached_e_idx)
            return None, val_norm
        finally:
            if ctx_token is not None:
                _ACTIVE_SUB_XQ_CTX.reset(ctx_token)

    def _resolve_base_params_and_spatial_flags(
        self,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[Any, Any, bool]:
        """Return ``(base_params, spatial_flag_pytree, has_any_spatial)`` for ``base_physics``."""
        mapped_dict, mapped_val = self._evaluate_raw_dict_or_value(x_q, params)
        base_defaults = self.base_physics.default_params()

        if isinstance(self.base_physics, HeatDiffusion):
            if mapped_dict is not None:
                if "conductivity" in mapped_dict:
                    k_val = mapped_dict["conductivity"]
                elif "k" in mapped_dict:
                    k_val = mapped_dict["k"]
                elif len(mapped_dict) == 1:
                    k_val = next(iter(mapped_dict.values()))
                else:
                    raise KeyError(
                        f"HeterogeneousPhysics wrapping HeatDiffusion expected 'conductivity' "
                        f"or 'k' in property_map, got keys {tuple(mapped_dict.keys())}."
                    )
            else:
                assert mapped_val is not None
                k_val = mapped_val
            is_sp = (
                k_val.ndim >= 2
                and k_val.shape[:2] == x_q.shape[:2]
                and (
                    mapped_dict is not None
                    or callable(self.property_map)
                    or (_VALUE_SENTINEL_KEY in self._static_spatial_keys)
                )
            )
            return k_val, bool(is_sp), bool(is_sp)

        if mapped_dict is not None:
            if isinstance(base_defaults, Mapping):
                merged: dict[str, Any] = {}
                flags: dict[str, bool] = {}
                has_sp = False
                for k, def_v in base_defaults.items():
                    if k in mapped_dict:
                        v = mapped_dict[k]
                        sp = v.ndim >= 2 and v.shape[:2] == x_q.shape[:2]
                        merged[k] = v
                        flags[k] = bool(sp)
                        has_sp = has_sp or bool(sp)
                    else:
                        merged[k] = def_v
                        flags[k] = False
                for k, v in mapped_dict.items():
                    if k not in merged:
                        sp = v.ndim >= 2 and v.shape[:2] == x_q.shape[:2]
                        merged[k] = v
                        flags[k] = bool(sp)
                        has_sp = has_sp or bool(sp)
                return merged, flags, has_sp

            flags = {
                k: bool(v.ndim >= 2 and v.shape[:2] == x_q.shape[:2])
                for k, v in mapped_dict.items()
            }
            return mapped_dict, flags, any(flags.values())

        assert mapped_val is not None
        is_sp = mapped_val.ndim >= 2 and mapped_val.shape[:2] == x_q.shape[:2]
        return mapped_val, bool(is_sp), bool(is_sp)

    @staticmethod
    def _flatten_pointwise_params(
        base_params: Any,
        spatial_flags: Any,
        n_pts: int,
    ) -> tuple[Any, Any]:
        """Flatten ``(E_b, Q, *s)`` leaves to ``(E_b * Q, *s)`` and build ``vmap`` ``in_axes``."""
        flat_params = jax.tree_util.tree_map(
            lambda leaf, sp: leaf.reshape((n_pts, *leaf.shape[2:])) if sp else leaf,
            base_params,
            spatial_flags,
        )
        p_axes = jax.tree_util.tree_map(
            lambda sp: 0 if sp else None,
            spatial_flags,
        )
        return flat_params, p_axes

    @staticmethod
    def _flatten_pointwise_state(
        state: Any,
        n_elem_b: int,
        n_quad: int,
    ) -> tuple[Any, Any]:
        """Reshape ``(E_b, Q, *s)`` state leaves to ``(E_b * Q, 1, 1, *s)`` for point-wise ``vmap``."""
        if state is None:
            return None, None
        n_pts = n_elem_b * n_quad

        def _prep_leaf(leaf: Any) -> Any:
            if leaf is None:
                return None
            arr = jnp.asarray(leaf)
            if arr.ndim >= 2 and arr.shape[0] == n_elem_b and arr.shape[1] == n_quad:
                return arr.reshape((n_pts, 1, 1, *arr.shape[2:]))
            return arr

        def _axis_leaf(leaf: Any) -> int | None:
            if leaf is None:
                return None
            arr = jnp.asarray(leaf)
            if arr.ndim >= 3 and arr.shape[0] == n_pts and arr.shape[1:3] == (1, 1):
                return 0
            return None

        st_flat = jax.tree_util.tree_map(_prep_leaf, state, is_leaf=lambda x: x is None)
        st_axes = jax.tree_util.tree_map(_axis_leaf, st_flat, is_leaf=lambda x: x is None)
        return st_flat, st_axes

    def material_tangent(
        self,
        x_q: jax.Array,
        params: Any,
    ) -> jax.Array | None:
        if self.is_stateful:
            return None
        base_p, sp_flags, has_sp = self._resolve_base_params_and_spatial_flags(x_q, params)
        if self._use_native_batch or not has_sp:
            return self.base_physics.material_tangent(x_q, base_p)

        n_elem_b, n_quad, dim = x_q.shape
        n_pts = n_elem_b * n_quad
        p_flat, p_axes = self._flatten_pointwise_params(base_p, sp_flags, n_pts)
        xq_flat = x_q.reshape(n_pts, 1, 1, dim)

        p0 = jax.tree_util.tree_map(
            lambda leaf, ax: leaf[0] if ax == 0 else leaf,
            p_flat,
            p_axes,
        )
        c_probe = jax.eval_shape(
            lambda x11, pp: self.base_physics.material_tangent(x11, pp),
            xq_flat[0],
            p0,
        )
        if c_probe is None:
            return None

        def _pt_tangent(xq_11: jax.Array, p_pt: Any) -> jax.Array:
            c_pt = self.base_physics.material_tangent(xq_11, p_pt)
            assert c_pt is not None
            if c_pt.ndim == 6:
                return c_pt[0, 0]
            return c_pt

        c_all = jax.vmap(_pt_tangent, in_axes=(0, p_axes))(xq_flat, p_flat)
        u = self.n_components
        return c_all.reshape(n_elem_b, n_quad, u, dim, u, dim)

    def reaction_tangent(
        self,
        x_q: jax.Array,
        params: Any,
    ) -> jax.Array | None:
        if self.is_stateful:
            return None
        base_p, sp_flags, has_sp = self._resolve_base_params_and_spatial_flags(x_q, params)
        if self._use_native_batch or not has_sp:
            return self.base_physics.reaction_tangent(x_q, base_p)

        n_elem_b, n_quad, dim = x_q.shape
        n_pts = n_elem_b * n_quad
        p_flat, p_axes = self._flatten_pointwise_params(base_p, sp_flags, n_pts)
        xq_flat = x_q.reshape(n_pts, 1, 1, dim)

        p0 = jax.tree_util.tree_map(
            lambda leaf, ax: leaf[0] if ax == 0 else leaf,
            p_flat,
            p_axes,
        )
        m_probe = jax.eval_shape(
            lambda x11, pp: self.base_physics.reaction_tangent(x11, pp),
            xq_flat[0],
            p0,
        )
        if m_probe is None:
            return None

        def _pt_reaction(xq_11: jax.Array, p_pt: Any) -> jax.Array:
            m_pt = self.base_physics.reaction_tangent(xq_11, p_pt)
            assert m_pt is not None
            if m_pt.ndim == 4:
                return m_pt[0, 0]
            return m_pt

        m_all = jax.vmap(_pt_reaction, in_axes=(0, p_axes))(xq_flat, p_flat)
        u = self.n_components
        return m_all.reshape(n_elem_b, n_quad, u, u)

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[jax.Array | None, jax.Array]:
        base_p, sp_flags, has_sp = self._resolve_base_params_and_spatial_flags(x_q, params)
        if self._use_native_batch or not has_sp:
            return self.base_physics.residual_integrand(u_q, grad_u_q, x_q, base_p)

        n_elem_b, n_quad, dim = x_q.shape
        u_comp = self.n_components
        n_pts = n_elem_b * n_quad
        p_flat, p_axes = self._flatten_pointwise_params(base_p, sp_flags, n_pts)

        u_flat = u_q.reshape(n_pts, 1, 1, u_comp)
        gu_flat = grad_u_q.reshape(n_pts, 1, 1, u_comp, dim)
        xq_flat = x_q.reshape(n_pts, 1, 1, dim)

        def _pt_res(
            u_11: jax.Array,
            gu_11: jax.Array,
            x_11: jax.Array,
            p_pt: Any,
        ) -> tuple[jax.Array | None, jax.Array]:
            vf, gf = self.base_physics.residual_integrand(u_11, gu_11, x_11, p_pt)
            vf_out = None if vf is None else vf[0, 0]
            return vf_out, gf[0, 0]

        vf_all, gf_all = jax.vmap(_pt_res, in_axes=(0, 0, 0, p_axes))(
            u_flat, gu_flat, xq_flat, p_flat
        )
        gf_eq = gf_all.reshape(n_elem_b, n_quad, u_comp, dim)
        vf_eq = None if vf_all is None else vf_all.reshape(n_elem_b, n_quad, u_comp)
        return vf_eq, gf_eq

    def constitutive_update(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        state_old: Any,
        params: Any,
    ) -> tuple[jax.Array | None, jax.Array, Any]:
        if not self.is_stateful:
            vf, gf = self.residual_integrand(u_q, grad_u_q, x_q, params)
            return vf, gf, state_old

        base_p, sp_flags, has_sp = self._resolve_base_params_and_spatial_flags(x_q, params)
        n_elem_b, n_quad, dim = x_q.shape
        st_in = self.init_state(n_elem_b, n_quad) if state_old is None else state_old

        if self._use_native_batch or not has_sp:
            return self.base_physics.constitutive_update(u_q, grad_u_q, x_q, st_in, base_p)

        u_comp = self.n_components
        n_pts = n_elem_b * n_quad
        p_flat, p_axes = self._flatten_pointwise_params(base_p, sp_flags, n_pts)
        st_flat, st_axes = self._flatten_pointwise_state(st_in, n_elem_b, n_quad)

        u_flat = u_q.reshape(n_pts, 1, 1, u_comp)
        gu_flat = grad_u_q.reshape(n_pts, 1, 1, u_comp, dim)
        xq_flat = x_q.reshape(n_pts, 1, 1, dim)

        def _pt_update(
            u_11: jax.Array,
            gu_11: jax.Array,
            x_11: jax.Array,
            st_11: Any,
            p_pt: Any,
        ) -> tuple[jax.Array | None, jax.Array, Any]:
            vf, gf, st_new_11 = self.base_physics.constitutive_update(
                u_11, gu_11, x_11, st_11, p_pt
            )
            vf_out = None if vf is None else vf[0, 0]
            st_sq = jax.tree_util.tree_map(
                lambda leaf: None if leaf is None else leaf[0, 0],
                st_new_11,
                is_leaf=lambda x: x is None,
            )
            return vf_out, gf[0, 0], st_sq

        vf_all, gf_all, st_all = jax.vmap(
            _pt_update, in_axes=(0, 0, 0, st_axes, p_axes)
        )(u_flat, gu_flat, xq_flat, st_flat, p_flat)

        gf_eq = gf_all.reshape(n_elem_b, n_quad, u_comp, dim)
        vf_eq = None if vf_all is None else vf_all.reshape(n_elem_b, n_quad, u_comp)
        st_new = jax.tree_util.tree_map(
            lambda leaf: None
            if leaf is None
            else leaf.reshape((n_elem_b, n_quad, *leaf.shape[1:])),
            st_all,
            is_leaf=lambda x: x is None,
        )
        return vf_eq, gf_eq, st_new

    def _eval_base_derived(
        self,
        base_spec: DerivedQuantitySpec,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        state: Any,
        params: Any,
    ) -> jax.Array:
        base_p, sp_flags, has_sp = self._resolve_base_params_and_spatial_flags(x_q, params)
        if self._use_native_batch or not has_sp:
            return base_spec.evaluate(u_q, grad_u_q, x_q, base_p, state)

        n_elem_b, n_quad, dim = x_q.shape
        u_comp = self.n_components
        n_pts = n_elem_b * n_quad
        p_flat, p_axes = self._flatten_pointwise_params(base_p, sp_flags, n_pts)
        st_flat, st_axes = self._flatten_pointwise_state(state, n_elem_b, n_quad)

        u_flat = u_q.reshape(n_pts, 1, 1, u_comp)
        gu_flat = grad_u_q.reshape(n_pts, 1, 1, u_comp, dim)
        xq_flat = x_q.reshape(n_pts, 1, 1, dim)

        if state is None:
            def _pt_eval_stateless(
                u_11: jax.Array,
                gu_11: jax.Array,
                x_11: jax.Array,
                p_pt: Any,
            ) -> jax.Array:
                out = base_spec.evaluate(u_11, gu_11, x_11, p_pt, None)
                return out[0, 0]

            vals_all = jax.vmap(_pt_eval_stateless, in_axes=(0, 0, 0, p_axes))(
                u_flat, gu_flat, xq_flat, p_flat
            )
        else:
            def _pt_eval_stateful(
                u_11: jax.Array,
                gu_11: jax.Array,
                x_11: jax.Array,
                st_11: Any,
                p_pt: Any,
            ) -> jax.Array:
                out = base_spec.evaluate(u_11, gu_11, x_11, p_pt, st_11)
                return out[0, 0]

            vals_all = jax.vmap(
                _pt_eval_stateful, in_axes=(0, 0, 0, st_axes, p_axes)
            )(u_flat, gu_flat, xq_flat, st_flat, p_flat)

        return vals_all.reshape((n_elem_b, n_quad, *vals_all.shape[1:]))

    def _eval_material_property(
        self,
        key: str,
        x_q: jax.Array,
        params: Any,
    ) -> jax.Array:
        n_elem_b, n_quad, _ = x_q.shape
        mapped_dict, mapped_val = self._evaluate_raw_dict_or_value(x_q, params)
        if mapped_dict is not None:
            if key not in mapped_dict:
                base_def = self.base_physics.default_params()
                if isinstance(base_def, Mapping) and key in base_def:
                    val = jnp.asarray(base_def[key], dtype=jnp.float64)
                else:
                    raise KeyError(
                        f"Material property {key!r} not found in mapped properties "
                        f"{tuple(mapped_dict.keys())}."
                    )
            else:
                val = mapped_dict[key]
        else:
            assert mapped_val is not None
            val = mapped_val
        return _normalize_to_eq(val, n_elem_b, n_quad)

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        specs: dict[str, DerivedQuantitySpec] = {}

        for name, base_spec in self.base_physics.derived_quantities().items():
            if base_spec.stateful_evaluator is not None or self.is_stateful:
                specs[name] = DerivedQuantitySpec(
                    name=name,
                    evaluator=lambda u, g, x, p, _bs=base_spec: self._eval_base_derived(
                        _bs, u, g, x, None, p
                    ),
                    stateful_evaluator=lambda u, g, x, st, p, _bs=base_spec: self._eval_base_derived(
                        _bs, u, g, x, st, p
                    ),
                    description=base_spec.description,
                )
            else:
                specs[name] = DerivedQuantitySpec(
                    name=name,
                    evaluator=lambda u, g, x, p, _bs=base_spec: self._eval_base_derived(
                        _bs, u, g, x, None, p
                    ),
                    description=base_spec.description,
                )

        for mkey in self._material_keys:
            dname = f"material_{mkey}"
            if dname not in specs:
                specs[dname] = DerivedQuantitySpec(
                    name=dname,
                    evaluator=lambda u, g, x, p, _k=mkey: self._eval_material_property(_k, x, p),
                    description=f"Spatially mapped heterogeneous material field '{mkey}'.",
                )

        return specs
