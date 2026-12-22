"""Standard and machine-learned traction-separation laws (TSLs) for cohesive zones.

Local interface frame convention in ``D in {2, 3}``:
- ``delta_loc[..., 0]`` is normal opening ``delta_n`` (``delta_n > 0`` Mode-I opening,
  ``delta_n < 0`` interpenetration resisted by undamaged penalty stiffness).
- ``delta_loc[..., 1:]`` is tangential shear slip ``delta_t`` with magnitude
  ``delta_s = ||delta_t||_2``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import inspect
import math
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp


def _validate_dim(dim: int) -> int:
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"Cohesive law spatial dimension must be 2 or 3, got {dim}.")
    return d


def _normalize_delta_shape(delta_loc: jax.Array, dim: int) -> tuple[jax.Array, tuple[int, ...]]:
    """Reshape arbitrary ``(..., D)`` separation array to ``(E_c, Q_c, D)``."""
    arr = jnp.asarray(delta_loc, dtype=jnp.float64)
    if arr.ndim == 0 or arr.shape[-1] != dim:
        raise ValueError(
            f"Expected delta_loc with trailing dimension D={dim}, got shape {arr.shape}."
        )
    orig_batch = arr.shape[:-1]
    if arr.ndim == 1:
        return arr[None, None, :], orig_batch
    if arr.ndim == 2:
        return arr[None, :, :], orig_batch
    if arr.ndim == 3:
        return arr, orig_batch
    flat_n = 1
    for s in orig_batch:
        flat_n *= int(s)
    return arr.reshape(flat_n, 1, dim), orig_batch


def _restore_batch_shape(
    traction_3d: jax.Array,
    state_3d: Any,
    orig_batch: tuple[int, ...],
) -> tuple[jax.Array, Any]:
    """Restore ``(E_c, Q_c, ...)`` outputs to ``(*orig_batch, ...)``."""
    if len(orig_batch) == 2:
        return traction_3d, state_3d
    dim = traction_3d.shape[-1]
    t_out = traction_3d.reshape(*orig_batch, dim)
    if state_3d is None:
        return t_out, None

    def _reshape_leaf(leaf: Any) -> Any:
        if leaf is None or not hasattr(leaf, "shape"):
            return leaf
        if leaf.ndim >= 2 and leaf.shape[0] * leaf.shape[1] == max(1, math.prod(orig_batch)):
            tail = leaf.shape[2:]
            return leaf.reshape(*orig_batch, *tail)
        return leaf

    return t_out, jax.tree_util.tree_map(_reshape_leaf, state_3d, is_leaf=lambda x: x is None)


def _broadcast_state_to_3d(
    state: Any,
    n_elem: int,
    n_quad: int,
    init_fn: Callable[[int, int], Any],
) -> Any:
    if state is None:
        return init_fn(n_elem, n_quad)

    def _norm_leaf(leaf: Any) -> Any:
        if leaf is None:
            return None
        arr = jnp.asarray(leaf, dtype=jnp.float64)
        if arr.ndim == 0:
            return jnp.broadcast_to(arr, (n_elem, n_quad))
        if arr.ndim == 1 and n_elem == 1 and arr.shape[0] == n_quad:
            return arr[None, :]
        if arr.ndim == 1 and n_quad == 1 and arr.shape[0] == n_elem:
            return arr[:, None]
        if arr.ndim >= 2 and arr.shape[0] == n_elem and arr.shape[1] == n_quad:
            return arr
        if arr.size == n_elem * n_quad:
            return arr.reshape(n_elem, n_quad)
        return arr

    return jax.tree_util.tree_map(_norm_leaf, state, is_leaf=lambda x: x is None)


def _broadcast_param_eq(
    val: Any,
    default_val: jax.Array,
    n_elem: int,
    n_quad: int,
) -> jax.Array:
    """Normalize a scalar, ``(E_c,)``, or ``(E_c, Q_c)`` parameter leaf for ``(E_c, Q_c)`` broadcasting."""
    arr = jnp.asarray(default_val if val is None else val, dtype=jnp.float64)
    if arr.ndim == 0:
        return arr
    if arr.ndim == 1:
        if arr.shape == (n_elem,):
            return arr[:, None]
        raise ValueError(
            f"Expected 1D per-element cohesive parameter of shape ({n_elem},), got {arr.shape}."
        )
    if arr.ndim == 2:
        if arr.shape in ((n_elem, n_quad), (n_elem, 1)):
            return arr
        raise ValueError(
            f"Expected 2D cohesive parameter of shape ({n_elem}, {n_quad}) or ({n_elem}, 1), "
            f"got {arr.shape}."
        )
    raise ValueError(
        f"Cohesive parameter leaf must be 0D, 1D ({n_elem},), or 2D ({n_elem}, {n_quad}), "
        f"got shape {arr.shape}."
    )


def _param_point_axes(params: Any, n_elem: int, n_quad: int) -> tuple[Any, Any]:
    """Prepare spatial ``params`` (1D ``(E_c,)`` or 2D ``(E_c, Q_c)``) and ``in_axes`` for ``vmap``."""
    m_pts = n_elem * n_quad

    def _prep_leaf(leaf: Any) -> Any:
        if leaf is None or not hasattr(leaf, "ndim"):
            return leaf
        arr = jnp.asarray(leaf)
        if arr.ndim == 2 and arr.shape == (n_elem, n_quad):
            return arr.reshape(m_pts)
        if arr.ndim == 2 and arr.shape == (n_elem, 1):
            return jnp.broadcast_to(arr, (n_elem, n_quad)).reshape(m_pts)
        if arr.ndim == 1 and arr.shape == (n_elem,) and n_elem >= 1:
            return jnp.broadcast_to(arr[:, None], (n_elem, n_quad)).reshape(m_pts)
        return arr

    prepped = jax.tree_util.tree_map(_prep_leaf, params, is_leaf=lambda x: x is None)
    axes = jax.tree_util.tree_map(
        lambda leaf: 0
        if (
            leaf is not None
            and hasattr(leaf, "ndim")
            and leaf.ndim == 1
            and m_pts >= 1
            and leaf.shape == (m_pts,)
        )
        else None,
        prepped,
        is_leaf=lambda x: x is None,
    )
    return prepped, axes


class TractionSeparationLaw(ABC):
    """Abstract base class for standard and machine-learned traction-separation laws."""

    dim: int = 2
    is_stateful: bool = True
    is_symmetric: bool = False

    @abstractmethod
    def default_params(self) -> Any:
        """Return default differentiable parameter pytree."""

    def init_state(self, n_elements: int, n_quad: int) -> Any:
        """Allocate initial quadrature state for ``(n_elements, n_quad)`` interface points."""
        return None

    def sanitize_projected_state(
        self,
        state: Any,
        params: Any = None,
    ) -> Any:
        """Enforce physical bounds and algebraic invariants on a projected cohesive state PyTree."""
        del params
        return state

    def initiation_opening(self, params: Any = None) -> float:
        """Return characteristic damage-initiation / peak-traction opening $\\delta_0$."""
        del params
        raise ValueError(
            f"Cannot infer default initiation_opening for {type(self).__name__}; "
            "specify CrackPropagationConfig(opening_threshold=...) explicitly."
        )

    def param_element_axes(self, params: Any, n_elem: int) -> Any:
        """Return ``vmap`` ``in_axes`` over elements ``0 .. n_elem - 1`` for ``params``."""
        return jax.tree_util.tree_map(
            lambda leaf: 0
            if (
                leaf is not None
                and hasattr(leaf, "ndim")
                and leaf.ndim in (1, 2)
                and n_elem >= 1
                and leaf.shape[0] == n_elem
            )
            else None,
            params,
            is_leaf=lambda x: x is None,
        )

    def param_point_axes(self, params: Any, n_elem: int, n_quad: int) -> tuple[Any, Any]:
        """Prepare ``params`` and ``in_axes`` for ``vmap`` over ``n_elem * n_quad`` quadrature points."""
        return _param_point_axes(params, n_elem, n_quad)

    @abstractmethod
    def evaluate(
        self,
        delta_loc: jax.Array,
        state_old: Any = None,
        params: Any = None,
    ) -> tuple[jax.Array, Any]:
        """Evaluate local traction and updated history state at ``delta_loc``.

        Parameters
        ----------
        delta_loc : jax.Array of shape ``(E_c, Q_c, D)`` (or ``(..., D)``)
            Local separation jump ``[delta_n, delta_t...]``.
        state_old : pytree or None
            Pre-step quadrature history state.
        params : pytree or None
            Constitutive parameter pytree (defaults to :meth:`default_params`).

        Returns
        -------
        traction_loc : jax.Array of same shape as ``delta_loc``
        state_new : pytree or None
        """

    def evaluate_committed(
        self,
        delta_loc: jax.Array,
        state_committed: Any,
        params: Any = None,
    ) -> jax.Array:
        """Evaluate local traction at already-committed post-step ``state_committed``.

        Used by post-processing (:meth:`CohesiveInterface.evaluate_fields`) so
        viscous or history-dependent states are never advanced a second time.
        """
        t_loc, _ = self.evaluate(delta_loc, state_committed, params)
        return t_loc

    def tangent(
        self,
        delta_loc: jax.Array,
        state_old: Any = None,
        params: Any = None,
    ) -> jax.Array:
        """Compute algorithmic tangent ``dt_loc / ddelta_loc`` of shape ``(..., D, D)`` via ``vmap(jacfwd)``."""
        d3, orig_batch = _normalize_delta_shape(delta_loc, self.dim)
        n_elem, n_quad, dim = d3.shape
        m_pts = n_elem * n_quad
        p_eff = self.default_params() if params is None else params

        d_flat = d3.reshape(m_pts, dim)
        p_flat, p_axes = self.param_point_axes(p_eff, n_elem, n_quad)

        if self.is_stateful:
            st3 = _broadcast_state_to_3d(state_old, n_elem, n_quad, self.init_state)
            st_flat = jax.tree_util.tree_map(
                lambda leaf: leaf.reshape(m_pts, *leaf.shape[2:])
                if (leaf is not None and hasattr(leaf, "ndim") and leaf.ndim >= 2)
                else leaf,
                st3,
                is_leaf=lambda x: x is None,
            )
            st_axes = jax.tree_util.tree_map(
                lambda leaf: 0
                if (leaf is not None and hasattr(leaf, "ndim") and leaf.ndim >= 1 and leaf.shape[0] == m_pts)
                else None,
                st_flat,
                is_leaf=lambda x: x is None,
            )

            def _pt_eval_stateful(d_pt: jax.Array, st_pt: Any, p_pt: Any) -> jax.Array:
                st_b = jax.tree_util.tree_map(
                    lambda leaf, ax: leaf[None, None, ...] if ax == 0 else leaf,
                    st_pt,
                    st_axes,
                    is_leaf=lambda x: x is None,
                )
                p_b = jax.tree_util.tree_map(
                    lambda leaf, ax: leaf[None, None, ...] if ax == 0 else leaf,
                    p_pt,
                    p_axes,
                    is_leaf=lambda x: x is None,
                )
                t_b, _ = self.evaluate(d_pt[None, None, :], st_b, p_b)
                return t_b[0, 0]

            J_flat = jax.vmap(
                jax.jacfwd(_pt_eval_stateful, argnums=0),
                in_axes=(0, st_axes, p_axes),
            )(d_flat, st_flat, p_flat)
        else:
            def _pt_eval(d_pt: jax.Array, p_pt: Any) -> jax.Array:
                p_b = jax.tree_util.tree_map(
                    lambda leaf, ax: leaf[None, None, ...] if ax == 0 else leaf,
                    p_pt,
                    p_axes,
                    is_leaf=lambda x: x is None,
                )
                t_b, _ = self.evaluate(d_pt[None, None, :], None, p_b)
                return t_b[0, 0]

            J_flat = jax.vmap(
                jax.jacfwd(_pt_eval, argnums=0),
                in_axes=(0, p_axes),
            )(d_flat, p_flat)

        return J_flat.reshape(*orig_batch, dim, dim)


class BilinearCohesiveLaw(TractionSeparationLaw):
    """Mixed-Mode Camanho-Davila / Benzeggagh-Kenane (BK) bilinear traction-separation law.

    Enforces quadratic nominal-stress damage initiation, BK mixed-mode fracture
    energy propagation ``G_c = G_Ic + (G_IIc - G_Ic) * B ** eta_bk``, irreversible
    secant unloading toward the origin, intact penalty resistance in compression
    (``delta_n < 0``), and optional Duvaut-Lions viscous regularization.
    """

    is_stateful: bool = True
    is_symmetric: bool = False

    def __init__(
        self,
        K_n: float = 1.0e5,
        K_t: float | None = None,
        sigma_max: float = 30.0,
        tau_max: float = 60.0,
        G_Ic: float = 0.3,
        G_IIc: float = 1.0,
        eta_bk: float = 1.45,
        eta_visc: float = 0.0,
        max_damage: float = 1.0 - 1e-7,
        *,
        dim: int = 2,
        dt: float = 1.0,
    ) -> None:
        self.dim = _validate_dim(dim)
        kt_val = float(K_n if K_t is None else K_t)
        kn_val = float(K_n)
        smax = float(sigma_max)
        tmax = float(tau_max)
        gic = float(G_Ic)
        giic = float(G_IIc)
        ebk = float(eta_bk)
        evisc = float(eta_visc)
        dmax = float(max_damage)
        dt_val = float(dt)

        if kn_val <= 0.0 or kt_val <= 0.0:
            raise ValueError(f"Penalty stiffnesses K_n, K_t must be positive, got ({kn_val}, {kt_val}).")
        if smax <= 0.0 or tmax <= 0.0:
            raise ValueError(f"Strengths sigma_max, tau_max must be positive, got ({smax}, {tmax}).")
        if gic <= 0.0 or giic <= 0.0:
            raise ValueError(f"Fracture energies G_Ic, G_IIc must be positive, got ({gic}, {giic}).")
        if ebk <= 0.0:
            raise ValueError(f"BK exponent eta_bk must be positive, got {ebk}.")
        if evisc < 0.0:
            raise ValueError(f"Viscosity eta_visc must be non-negative, got {evisc}.")
        if dt_val <= 0.0:
            raise ValueError(f"Pseudo-time increment dt must be positive, got {dt_val}.")
        if not (0.0 < dmax <= 1.0):
            raise ValueError(f"max_damage must lie in (0, 1], got {dmax}.")

        dn0 = smax / kn_val
        dnf = 2.0 * gic / smax
        if not (dnf > dn0):
            raise ValueError(
                f"Invalid Mode-I bilinear parameters: delta_n^f = 2*G_Ic/sigma_max ({dnf:.6e}) "
                f"must exceed delta_n^0 = sigma_max/K_n ({dn0:.6e})."
            )
        dt0 = tmax / kt_val
        dtf = 2.0 * giic / tmax
        if not (dtf > dt0):
            raise ValueError(
                f"Invalid Mode-II bilinear parameters: delta_t^f = 2*G_IIc/tau_max ({dtf:.6e}) "
                f"must exceed delta_t^0 = tau_max/K_t ({dt0:.6e})."
            )

        self._dt = dt_val
        self._default_params: dict[str, jax.Array] = {
            "K_n": jnp.asarray(kn_val, dtype=jnp.float64),
            "K_t": jnp.asarray(kt_val, dtype=jnp.float64),
            "sigma_max": jnp.asarray(smax, dtype=jnp.float64),
            "tau_max": jnp.asarray(tmax, dtype=jnp.float64),
            "G_Ic": jnp.asarray(gic, dtype=jnp.float64),
            "G_IIc": jnp.asarray(giic, dtype=jnp.float64),
            "eta_bk": jnp.asarray(ebk, dtype=jnp.float64),
            "eta_visc": jnp.asarray(evisc, dtype=jnp.float64),
            "max_damage": jnp.asarray(dmax, dtype=jnp.float64),
        }

    def default_params(self) -> dict[str, jax.Array]:
        return dict(self._default_params)

    def init_state(self, n_elements: int, n_quad: int) -> dict[str, jax.Array]:
        shape = (int(n_elements), int(n_quad))
        return {
            "kappa": jnp.zeros(shape, dtype=jnp.float64),
            "damage": jnp.zeros(shape, dtype=jnp.float64),
        }

    def _unpack_params(self, params: Any, n_elem: int, n_quad: int) -> tuple[jax.Array, ...]:
        p = self._default_params if params is None else params
        d = self._default_params
        return (
            _broadcast_param_eq(p.get("K_n"), d["K_n"], n_elem, n_quad),
            _broadcast_param_eq(p.get("K_t"), d["K_t"], n_elem, n_quad),
            _broadcast_param_eq(p.get("sigma_max"), d["sigma_max"], n_elem, n_quad),
            _broadcast_param_eq(p.get("tau_max"), d["tau_max"], n_elem, n_quad),
            _broadcast_param_eq(p.get("G_Ic"), d["G_Ic"], n_elem, n_quad),
            _broadcast_param_eq(p.get("G_IIc"), d["G_IIc"], n_elem, n_quad),
            _broadcast_param_eq(p.get("eta_bk"), d["eta_bk"], n_elem, n_quad),
            _broadcast_param_eq(p.get("eta_visc"), d["eta_visc"], n_elem, n_quad),
            _broadcast_param_eq(p.get("max_damage"), d["max_damage"], n_elem, n_quad),
        )

    def evaluate(
        self,
        delta_loc: jax.Array,
        state_old: Any = None,
        params: Any = None,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        d3, orig_batch = _normalize_delta_shape(delta_loc, self.dim)
        n_elem, n_quad, _ = d3.shape
        st_in = _broadcast_state_to_3d(state_old, n_elem, n_quad, self.init_state)
        kappa_old = st_in["kappa"]
        d_old = st_in["damage"]

        K_n, K_t, sigma_max, tau_max, G_Ic, G_IIc, eta_bk, eta_visc, max_damage = (
            self._unpack_params(params, n_elem, n_quad)
        )

        delta_n = d3[..., 0]
        delta_t = d3[..., 1:]
        delta_n_pos = jnp.where(delta_n >= 0.0, delta_n, 0.0)
        delta_s_sq = jnp.sum(delta_t * delta_t, axis=-1)
        delta_m_sq = delta_n_pos * delta_n_pos + delta_s_sq

        has_sep = delta_m_sq > 0.0
        dm_sq_safe = jnp.where(has_sep, delta_m_sq, 1.0)
        delta_m = jnp.where(has_sep, jnp.sqrt(dm_sq_safe), 0.0)

        cos2 = jnp.where(has_sep, (delta_n_pos * delta_n_pos) / dm_sq_safe, 1.0)
        sin2 = jnp.where(has_sep, delta_s_sq / dm_sq_safe, 0.0)

        dn0 = sigma_max / K_n
        dt0 = tau_max / K_t

        # Quadratic nominal-stress onset: (K_n cos(theta) dm0 / sigma_max)^2 + (K_t sin(theta) dm0 / tau_max)^2 = 1
        inv_dm0_sq = cos2 / (dn0 * dn0) + sin2 / (dt0 * dt0)
        dm0 = 1.0 / jnp.sqrt(inv_dm0_sq)

        # Energy mode-mixity ratio B = G_shear / (G_I + G_shear)
        K_eff = K_n * cos2 + K_t * sin2
        B_raw = (K_t * sin2) / K_eff
        B_safe = jnp.where(B_raw > 0.0, B_raw, 1.0)
        B_pow = jnp.where(B_raw > 0.0, B_safe ** eta_bk, 0.0)
        G_c = G_Ic + (G_IIc - G_Ic) * B_pow

        # Exact BK failure separation guaranteeing int_0^{dmf} t . d(delta) == G_c(B)
        dmf_raw = (2.0 * G_c) / (K_eff * dm0)
        dmf = jnp.maximum(dmf_raw, dm0 * (1.0 + 1e-6))

        is_loading = delta_m >= kappa_old
        kappa_new = jnp.where(is_loading, delta_m, kappa_old)
        kappa_safe = jnp.where(kappa_new > dm0, kappa_new, dm0 * (1.0 + 1e-6))
        d_onset = (dmf * (kappa_safe - dm0)) / (kappa_safe * (dmf - dm0))
        d_inv_loading = jnp.where(
            kappa_new > dm0,
            jnp.minimum(max_damage, jnp.maximum(0.0, d_onset)),
            0.0,
        )

        # Preserve committed damage on unloading/reloading below kappa_old; monotonic non-decreasing on loading
        d_target = jnp.where(
            is_loading,
            jnp.where(d_inv_loading >= d_old, d_inv_loading, d_old),
            d_old,
        )

        dt_f = jnp.asarray(self._dt, dtype=jnp.float64)
        d_new = jnp.where(
            eta_visc > 0.0,
            (dt_f * d_target + eta_visc * d_old) / (dt_f + eta_visc),
            d_target,
        )
        d_new = jnp.clip(d_new, 0.0, max_damage)

        t_n = jnp.where(delta_n >= 0.0, (1.0 - d_new) * K_n * delta_n, K_n * delta_n)
        t_t = ((1.0 - d_new) * K_t)[..., None] * delta_t
        t3 = jnp.concatenate([t_n[..., None], t_t], axis=-1)
        st_new = {"kappa": kappa_new, "damage": d_new}
        return _restore_batch_shape(t3, st_new, orig_batch)

    def evaluate_committed(
        self,
        delta_loc: jax.Array,
        state_committed: Any,
        params: Any = None,
    ) -> jax.Array:
        if state_committed is None:
            t_loc, _ = self.evaluate(delta_loc, None, params)
            return t_loc
        d3, orig_batch = _normalize_delta_shape(delta_loc, self.dim)
        n_elem, n_quad, _ = d3.shape
        st_c = _broadcast_state_to_3d(state_committed, n_elem, n_quad, self.init_state)
        d_comm = st_c["damage"]
        K_n, K_t, *_ = self._unpack_params(params, n_elem, n_quad)

        delta_n = d3[..., 0]
        delta_t = d3[..., 1:]
        t_n = jnp.where(delta_n >= 0.0, (1.0 - d_comm) * K_n * delta_n, K_n * delta_n)
        t_t = ((1.0 - d_comm) * K_t)[..., None] * delta_t
        t3 = jnp.concatenate([t_n[..., None], t_t], axis=-1)
        t_out, _ = _restore_batch_shape(t3, None, orig_batch)
        return t_out

    def initiation_opening(self, params: Any = None) -> float:
        p = self._default_params if params is None else params
        kn = float(jnp.mean(jnp.asarray(p.get("K_n", self._default_params["K_n"]), dtype=jnp.float64)))
        smax = float(
            jnp.mean(jnp.asarray(p.get("sigma_max", self._default_params["sigma_max"]), dtype=jnp.float64))
        )
        return float(smax / kn)

    def sanitize_projected_state(
        self,
        state: Any,
        params: Any = None,
    ) -> Any:
        if state is None:
            return None
        kappa = jnp.maximum(jnp.asarray(state["kappa"], dtype=jnp.float64), 0.0)
        damage = jnp.asarray(state["damage"], dtype=jnp.float64)
        p = self._default_params if params is None else params
        d = self._default_params
        if kappa.ndim == 2:
            n_elem, n_quad = int(kappa.shape[0]), int(kappa.shape[1])
            K_n, K_t, sigma_max, tau_max, G_Ic, G_IIc, _, eta_visc, max_damage = (
                self._unpack_params(params, n_elem, n_quad)
            )
        else:
            K_n = jnp.asarray(p.get("K_n", d["K_n"]), dtype=jnp.float64)
            K_t = jnp.asarray(p.get("K_t", d["K_t"]), dtype=jnp.float64)
            sigma_max = jnp.asarray(p.get("sigma_max", d["sigma_max"]), dtype=jnp.float64)
            tau_max = jnp.asarray(p.get("tau_max", d["tau_max"]), dtype=jnp.float64)
            G_Ic = jnp.asarray(p.get("G_Ic", d["G_Ic"]), dtype=jnp.float64)
            G_IIc = jnp.asarray(p.get("G_IIc", d["G_IIc"]), dtype=jnp.float64)
            eta_visc = jnp.asarray(p.get("eta_visc", d["eta_visc"]), dtype=jnp.float64)
            max_damage = jnp.asarray(p.get("max_damage", d["max_damage"]), dtype=jnp.float64)

        dn0 = sigma_max / K_n
        dt0 = tau_max / K_t
        dm0_lo = jnp.minimum(dn0, dt0)
        dmf_lo = jnp.maximum(
            dm0_lo * (1.0 + 1e-6),
            2.0 * jnp.minimum(G_Ic, G_IIc) / jnp.maximum(sigma_max, tau_max),
        )
        kappa_safe = jnp.where(kappa > dm0_lo, kappa, dm0_lo * (1.0 + 1e-6))
        d_upper_inv = jnp.where(
            kappa > dm0_lo,
            jnp.minimum(
                max_damage,
                jnp.maximum(0.0, (dmf_lo * (kappa_safe - dm0_lo)) / (kappa_safe * (dmf_lo - dm0_lo))),
            ),
            0.0,
        )
        del eta_visc
        damage_clean = jnp.clip(damage, 0.0, jnp.minimum(max_damage, d_upper_inv))
        damage_clean = jnp.where(kappa <= dm0_lo, 0.0, damage_clean)
        return {"kappa": kappa, "damage": damage_clean}


def _ortiz_pandolfi_g_from_usq(u_sq: jax.Array) -> jax.Array:
    """Evaluate ``1 - (1 + u) * exp(-u)`` from ``u_sq = u^2`` with exact C^2 Hessian at ``u = 0``."""
    has_s = u_sq > 0.0
    u_sq_safe = jnp.where(has_s, u_sq, 1.0)
    u = jnp.where(has_s, jnp.sqrt(u_sq_safe), 0.0)
    u4 = u_sq * u_sq
    u6 = u4 * u_sq
    series = 0.5 * u_sq - (u_sq * u) / 3.0 + 0.125 * u4 - (u4 * u) / 30.0 + u6 / 144.0
    exact = 1.0 - (1.0 + u) * jnp.exp(-u)
    return jnp.where(u < 1.0e-3, series, exact)


class ExponentialCohesiveLaw(TractionSeparationLaw):
    """Ortiz-Pandolfi (1999) / Xu-Needleman exponential traction-separation law.

    Effective traction ``t_eff(delta_m) = e * sigma_c * (delta_m / delta_c) * exp(-delta_m / delta_c)``
    with fracture energy ``G_c = e * sigma_c * delta_c``. Supports irreversible history
    ``kappa = max(kappa_old, delta_m)`` with secant unloading (``irreversible=True``)
    as well as reversible free-energy potential behavior (``irreversible=False``).
    """

    is_symmetric: bool = False

    def __init__(
        self,
        sigma_c: float = 30.0,
        delta_c: float = 0.01,
        beta: float = 1.0,
        K_p: float | None = None,
        *,
        irreversible: bool = True,
        dim: int = 2,
    ) -> None:
        self.dim = _validate_dim(dim)
        sc = float(sigma_c)
        dc = float(delta_c)
        bt = float(beta)
        if sc <= 0.0 or dc <= 0.0:
            raise ValueError(f"sigma_c and delta_c must be positive, got ({sc}, {dc}).")
        if bt < 0.0:
            raise ValueError(f"Shear weighting beta must be non-negative, got {bt}.")
        kp = float(math.e * sc / dc if K_p is None else K_p)
        if kp <= 0.0:
            raise ValueError(f"Compression penalty K_p must be positive, got {kp}.")

        self.irreversible = bool(irreversible)
        self.is_stateful = self.irreversible
        self.is_symmetric = False
        self._default_params: dict[str, jax.Array] = {
            "sigma_c": jnp.asarray(sc, dtype=jnp.float64),
            "delta_c": jnp.asarray(dc, dtype=jnp.float64),
            "beta": jnp.asarray(bt, dtype=jnp.float64),
            "K_p": jnp.asarray(kp, dtype=jnp.float64),
        }

    @classmethod
    def from_fracture_energy(
        cls,
        sigma_c: float,
        G_c: float,
        beta: float = 1.0,
        dim: int = 2,
        *,
        K_p: float | None = None,
        irreversible: bool = True,
    ) -> ExponentialCohesiveLaw:
        """Construct an :class:`ExponentialCohesiveLaw` with ``delta_c = G_c / (e * sigma_c)``."""
        sc = float(sigma_c)
        gc = float(G_c)
        if sc <= 0.0 or gc <= 0.0:
            raise ValueError(f"sigma_c and G_c must be positive, got ({sc}, {gc}).")
        delta_c = gc / (math.e * sc)
        return cls(
            sigma_c=sc,
            delta_c=delta_c,
            beta=beta,
            K_p=K_p,
            irreversible=irreversible,
            dim=dim,
        )

    @property
    def G_c(self) -> float:
        """Analytical fracture energy ``e * sigma_c * delta_c``."""
        return float(math.e * self._default_params["sigma_c"] * self._default_params["delta_c"])

    @property
    def beta(self) -> float:
        """Shear mode-mixity weighting parameter ``beta``."""
        return float(self._default_params["beta"])

    def default_params(self) -> dict[str, jax.Array]:
        return dict(self._default_params)

    def init_state(self, n_elements: int, n_quad: int) -> dict[str, jax.Array] | None:
        if not self.is_stateful:
            return None
        return {"kappa": jnp.zeros((int(n_elements), int(n_quad)), dtype=jnp.float64)}

    def _unpack_params(
        self, params: Any, n_elem: int, n_quad: int
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        p = self._default_params if params is None else params
        d = self._default_params
        return (
            _broadcast_param_eq(p.get("sigma_c"), d["sigma_c"], n_elem, n_quad),
            _broadcast_param_eq(p.get("delta_c"), d["delta_c"], n_elem, n_quad),
            _broadcast_param_eq(p.get("beta"), d["beta"], n_elem, n_quad),
            _broadcast_param_eq(p.get("K_p"), d["K_p"], n_elem, n_quad),
        )

    def evaluate(
        self,
        delta_loc: jax.Array,
        state_old: Any = None,
        params: Any = None,
    ) -> tuple[jax.Array, dict[str, jax.Array] | None]:
        d3, orig_batch = _normalize_delta_shape(delta_loc, self.dim)
        n_elem, n_quad, _ = d3.shape
        sigma_c, delta_c, beta, K_p = self._unpack_params(params, n_elem, n_quad)

        delta_n = d3[..., 0]
        delta_t = d3[..., 1:]
        delta_n_pos = jnp.where(delta_n >= 0.0, delta_n, 0.0)
        delta_n_neg = jnp.where(delta_n < 0.0, delta_n, 0.0)
        s_sq = delta_n_pos * delta_n_pos + (beta * beta) * jnp.sum(delta_t * delta_t, axis=-1)

        has_sep = s_sq > 0.0
        s_sq_safe = jnp.where(has_sep, s_sq, 1.0)
        delta_m = jnp.where(has_sep, jnp.sqrt(s_sq_safe), 0.0)

        if self.irreversible:
            st_in = _broadcast_state_to_3d(state_old, n_elem, n_quad, self.init_state)
            kappa_old = st_in["kappa"]
            kappa_new = jnp.where(delta_m >= kappa_old, delta_m, kappa_old)
            secant = (math.e * sigma_c / delta_c) * jnp.exp(-kappa_new / delta_c)
            st_new: dict[str, jax.Array] | None = {"kappa": kappa_new}
        else:
            secant = (math.e * sigma_c / delta_c) * jnp.exp(-delta_m / delta_c)
            st_new = None

        t_n = secant * delta_n_pos + K_p * delta_n_neg
        t_t = (beta * beta * secant)[..., None] * delta_t
        t3 = jnp.concatenate([t_n[..., None], t_t], axis=-1)
        return _restore_batch_shape(t3, st_new, orig_batch)

    def initiation_opening(self, params: Any = None) -> float:
        p = self._default_params if params is None else params
        return float(
            jnp.mean(jnp.asarray(p.get("delta_c", self._default_params["delta_c"]), dtype=jnp.float64))
        )

    def sanitize_projected_state(
        self,
        state: Any,
        params: Any = None,
    ) -> Any:
        del params
        if state is None or not self.is_stateful:
            return None
        return {"kappa": jnp.maximum(jnp.asarray(state["kappa"], dtype=jnp.float64), 0.0)}


def _smooth_ramp_over_kappa(kappa: jax.Array, center: jax.Array, eps: jax.Array) -> jax.Array:
    """Evaluate ``phi_eps(kappa; center) / kappa`` with zero singularity at ``kappa = 0``.

    ``phi_eps(kappa; c) = 0.5 * ((kappa - c) + sqrt((kappa - c)^2 + eps^2) + c - sqrt(c^2 + eps^2))``
    satisfies ``phi_eps(0; c) == 0`` exactly and rationalizes cleanly by ``kappa``.
    """
    diff = kappa - center
    denom = jnp.sqrt(diff * diff + eps * eps) + jnp.sqrt(center * center + eps * eps)
    return 0.5 * (1.0 + (kappa - 2.0 * center) / denom)


class TrapezoidalCohesiveLaw(TractionSeparationLaw):
    """Tvergaard-Hutchinson (1992) ductile/adhesive trapezoidal traction-separation law.

    Requires ``0 < delta_1 < delta_2 < delta_f`` with exact Mode-I fracture energy
    ``G_Ic = 0.5 * sigma_max * (delta_f + delta_2 - delta_1)``, optional ``C^inf``
    corner smoothing ``smooth_eps >= 0``, irreversible history ``kappa = max(kappa_old, delta_m)``,
    secant unloading toward the origin, and compression penalty ``K_p``.
    """

    is_stateful: bool = True
    is_symmetric: bool = False

    def __init__(
        self,
        sigma_max: float = 30.0,
        tau_max: float | None = None,
        delta_1: float = 0.002,
        delta_2: float = 0.010,
        delta_f: float = 0.020,
        K_p: float | None = None,
        smooth_eps: float = 0.0,
        *,
        dim: int = 2,
    ) -> None:
        self.dim = _validate_dim(dim)
        smax = float(sigma_max)
        tmax = float(sigma_max if tau_max is None else tau_max)
        d1 = float(delta_1)
        d2 = float(delta_2)
        df = float(delta_f)
        seps = float(smooth_eps)

        if smax <= 0.0 or tmax <= 0.0:
            raise ValueError(f"sigma_max and tau_max must be positive, got ({smax}, {tmax}).")
        if not (0.0 < d1 < d2 < df):
            raise ValueError(
                f"TrapezoidalCohesiveLaw requires 0 < delta_1 < delta_2 < delta_f, "
                f"got ({d1}, {d2}, {df})."
            )
        if seps < 0.0:
            raise ValueError(f"smooth_eps must be non-negative, got {seps}.")
        kp = float((smax / d1) if K_p is None else K_p)
        if kp <= 0.0:
            raise ValueError(f"Compression penalty K_p must be positive, got {kp}.")

        self._default_params: dict[str, jax.Array] = {
            "sigma_max": jnp.asarray(smax, dtype=jnp.float64),
            "tau_max": jnp.asarray(tmax, dtype=jnp.float64),
            "delta_1": jnp.asarray(d1, dtype=jnp.float64),
            "delta_2": jnp.asarray(d2, dtype=jnp.float64),
            "delta_f": jnp.asarray(df, dtype=jnp.float64),
            "K_p": jnp.asarray(kp, dtype=jnp.float64),
            "smooth_eps": jnp.asarray(seps, dtype=jnp.float64),
        }

    @property
    def G_Ic(self) -> float:
        """Exact Mode-I fracture energy ``0.5 * sigma_max * (delta_f + delta_2 - delta_1)``."""
        p = self._default_params
        return float(0.5 * p["sigma_max"] * (p["delta_f"] + p["delta_2"] - p["delta_1"]))

    @property
    def G_IIc(self) -> float:
        """Exact Mode-II fracture energy ``0.5 * tau_max * (delta_f + delta_2 - delta_1)``."""
        p = self._default_params
        return float(0.5 * p["tau_max"] * (p["delta_f"] + p["delta_2"] - p["delta_1"]))

    def default_params(self) -> dict[str, jax.Array]:
        return dict(self._default_params)

    def init_state(self, n_elements: int, n_quad: int) -> dict[str, jax.Array]:
        return {"kappa": jnp.zeros((int(n_elements), int(n_quad)), dtype=jnp.float64)}

    def _unpack_params(self, params: Any, n_elem: int, n_quad: int) -> tuple[jax.Array, ...]:
        p = self._default_params if params is None else params
        d = self._default_params
        return (
            _broadcast_param_eq(p.get("sigma_max"), d["sigma_max"], n_elem, n_quad),
            _broadcast_param_eq(p.get("tau_max"), d["tau_max"], n_elem, n_quad),
            _broadcast_param_eq(p.get("delta_1"), d["delta_1"], n_elem, n_quad),
            _broadcast_param_eq(p.get("delta_2"), d["delta_2"], n_elem, n_quad),
            _broadcast_param_eq(p.get("delta_f"), d["delta_f"], n_elem, n_quad),
            _broadcast_param_eq(p.get("K_p"), d["K_p"], n_elem, n_quad),
            _broadcast_param_eq(p.get("smooth_eps"), d["smooth_eps"], n_elem, n_quad),
        )

    def evaluate(
        self,
        delta_loc: jax.Array,
        state_old: Any = None,
        params: Any = None,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        d3, orig_batch = _normalize_delta_shape(delta_loc, self.dim)
        n_elem, n_quad, _ = d3.shape
        st_in = _broadcast_state_to_3d(state_old, n_elem, n_quad, self.init_state)
        kappa_old = st_in["kappa"]

        sigma_max, tau_max, d1, d2, df, K_p, smooth_eps = self._unpack_params(params, n_elem, n_quad)

        delta_n = d3[..., 0]
        delta_t = d3[..., 1:]
        delta_n_pos = jnp.where(delta_n >= 0.0, delta_n, 0.0)
        delta_n_neg = jnp.where(delta_n < 0.0, delta_n, 0.0)
        s_sq = delta_n_pos * delta_n_pos + jnp.sum(delta_t * delta_t, axis=-1)

        has_sep = s_sq > 0.0
        s_sq_safe = jnp.where(has_sep, s_sq, 1.0)
        delta_m = jnp.where(has_sep, jnp.sqrt(s_sq_safe), 0.0)
        kappa_new = jnp.where(delta_m >= kappa_old, delta_m, kappa_old)

        # Sharp piecewise-linear secant ratio omega_sharp(kappa) in [0, 1]
        k_safe = jnp.where(kappa_new > d1, kappa_new, d1)
        omega_plat = d1 / k_safe
        omega_soft = (d1 / k_safe) * ((df - kappa_new) / (df - d2))
        omega_sharp = jnp.where(
            kappa_new <= d1,
            1.0,
            jnp.where(
                kappa_new <= d2,
                omega_plat,
                jnp.where(kappa_new < df, omega_soft, 0.0),
            ),
        )

        # Hyperbolic smooth-corner secant ratio omega_smooth(kappa) (exact C^inf for smooth_eps > 0)
        eps_safe = jnp.where(smooth_eps > 0.0, smooth_eps, 1.0e-6 * d1)
        r1 = _smooth_ramp_over_kappa(kappa_new, d1, eps_safe)
        r2 = _smooth_ramp_over_kappa(kappa_new, d2, eps_safe)
        rf = _smooth_ramp_over_kappa(kappa_new, df, eps_safe)
        omega_smooth = jnp.maximum(0.0, 1.0 - r1 - (d1 / (df - d2)) * (r2 - rf))

        omega = jnp.where(smooth_eps > 0.0, omega_smooth, omega_sharp)

        K_n0 = sigma_max / d1
        K_t0 = tau_max / d1
        t_n = omega * K_n0 * delta_n_pos + K_p * delta_n_neg
        t_t = (omega * K_t0)[..., None] * delta_t
        t3 = jnp.concatenate([t_n[..., None], t_t], axis=-1)
        return _restore_batch_shape(t3, {"kappa": kappa_new}, orig_batch)

    def initiation_opening(self, params: Any = None) -> float:
        p = self._default_params if params is None else params
        return float(
            jnp.mean(jnp.asarray(p.get("delta_1", self._default_params["delta_1"]), dtype=jnp.float64))
        )

    def sanitize_projected_state(
        self,
        state: Any,
        params: Any = None,
    ) -> Any:
        del params
        if state is None:
            return None
        return {"kappa": jnp.maximum(jnp.asarray(state["kappa"], dtype=jnp.float64), 0.0)}


def _adapt_ml_fn_3args(fn: Callable[..., Any], *, is_potential: bool) -> Callable[[jax.Array, Any, Any], tuple[jax.Array, Any]]:
    """Normalize a 2-arg ``(delta, params) -> val`` or 3-arg ``(delta, state, params) -> (val, state_new)`` callable."""
    try:
        sig = inspect.signature(fn)
        params_list = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        n_pos = 3 if has_varargs else len(params_list)
    except (TypeError, ValueError):
        n_pos = 3

    if n_pos == 2:
        def _wrapped_2(delta_pt: jax.Array, state_pt: Any, model_params: Any) -> tuple[jax.Array, Any]:
            out = fn(delta_pt, model_params)
            if isinstance(out, tuple) and len(out) == 2:
                return out[0], out[1]
            return out, state_pt

        return _wrapped_2

    def _wrapped_3(delta_pt: jax.Array, state_pt: Any, model_params: Any) -> tuple[jax.Array, Any]:
        out = fn(delta_pt, state_pt, model_params)
        if isinstance(out, tuple) and len(out) == 2:
            return out[0], out[1]
        return out, state_pt

    return _wrapped_3


class MLTractionSeparationLaw(TractionSeparationLaw):
    """Machine-learned traction-separation law backed by a pure-JAX potential or direct traction map.

    Supports:
    - Potential mode: ``potential_fn(delta_loc, state_old, model_params) -> (psi_scalar, state_new)``
      computing ``t_loc = d(psi) / d(delta_loc)`` via ``jax.grad`` (default ``is_symmetric=True``,
      overridable via ``is_symmetric=False`` for softening potentials).
    - Direct traction mode: ``traction_fn(delta_loc, state_old, model_params) -> (t_loc, state_new)``
      (default ``is_symmetric=False``).
    - Pure-JAX neural constructor :meth:`mlp` guaranteeing exact ``t(0) = 0``.
    """

    def __init__(
        self,
        *,
        dim: int = 2,
        potential_fn: Callable[..., Any] | None = None,
        traction_fn: Callable[..., Any] | None = None,
        default_params: Any = None,
        init_state_fn: Callable[[int, int], Any] | None = None,
        is_stateful: bool | None = None,
        is_symmetric: bool | None = None,
        batched: bool = False,
        committed_fn: Callable[[jax.Array, Any, Any], jax.Array] | None = None,
    ) -> None:
        self.dim = _validate_dim(dim)
        if (potential_fn is None) == (traction_fn is None):
            raise ValueError(
                "Provide exactly one of potential_fn or traction_fn to MLTractionSeparationLaw."
            )

        self._has_potential = potential_fn is not None
        self._potential_fn = (
            None if potential_fn is None else _adapt_ml_fn_3args(potential_fn, is_potential=True)
        )
        self._traction_fn = (
            None if traction_fn is None else _adapt_ml_fn_3args(traction_fn, is_potential=False)
        )
        self._default_params = default_params
        self._init_state_fn = init_state_fn
        self._batched = bool(batched)
        self._committed_fn = committed_fn

        if is_stateful is None:
            self.is_stateful = init_state_fn is not None
        else:
            self.is_stateful = bool(is_stateful)

        if is_symmetric is None:
            self.is_symmetric = True if self._has_potential else False
        else:
            self.is_symmetric = bool(is_symmetric)

    @classmethod
    def from_potential(
        cls,
        potential_fn: Callable[..., Any],
        default_params: Any = None,
        *,
        dim: int = 2,
        init_state_fn: Callable[[int, int], Any] | None = None,
        is_stateful: bool | None = None,
        is_symmetric: bool = True,
    ) -> MLTractionSeparationLaw:
        """Construct an :class:`MLTractionSeparationLaw` from a scalar cohesive potential."""
        return cls(
            dim=dim,
            potential_fn=potential_fn,
            default_params=default_params,
            init_state_fn=init_state_fn,
            is_stateful=is_stateful,
            is_symmetric=is_symmetric,
        )

    @classmethod
    def from_traction(
        cls,
        traction_fn: Callable[..., Any],
        default_params: Any = None,
        *,
        dim: int = 2,
        init_state_fn: Callable[[int, int], Any] | None = None,
        is_stateful: bool | None = None,
        is_symmetric: bool = False,
        batched: bool = False,
        committed_fn: Callable[[jax.Array, Any, Any], jax.Array] | None = None,
    ) -> MLTractionSeparationLaw:
        """Construct an :class:`MLTractionSeparationLaw` from a direct traction mapping."""
        return cls(
            dim=dim,
            traction_fn=traction_fn,
            default_params=default_params,
            init_state_fn=init_state_fn,
            is_stateful=is_stateful,
            is_symmetric=is_symmetric,
            batched=batched,
            committed_fn=committed_fn,
        )

    @classmethod
    def mlp(
        cls,
        dim: int = 2,
        hidden_dims: Sequence[int] = (24, 24),
        seed: int = 0,
        *,
        K_n: float = 1.0e3,
        K_t: float = 1.0e3,
        K_p: float = 1.0e4,
        delta_c: float = 0.05,
        softening: bool = False,
        is_symmetric: bool | None = None,
    ) -> MLTractionSeparationLaw:
        """Create a pure-JAX smooth cohesive potential MLP guaranteeing exact ``t(0) = 0``."""
        d = _validate_dim(dim)
        h_dims = tuple(int(h) for h in hidden_dims)
        if len(h_dims) == 0 or any(h <= 0 for h in h_dims):
            raise ValueError(f"hidden_dims must be non-empty positive integers, got {hidden_dims}.")

        key = jax.random.PRNGKey(int(seed))
        layer_sizes = (d, *h_dims, 1)
        weights: list[dict[str, jax.Array]] = []
        for l_idx, (in_sz, out_sz) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
            key, subk = jax.random.split(key)
            scale = 0.5 / math.sqrt(in_sz)
            w = scale * jax.random.normal(subk, (in_sz, out_sz), dtype=jnp.float64)
            if l_idx > 0:
                # Initialize positive-mapped upper ICNN weights near moderate positive values
                w = w - 0.5
            b = jnp.zeros((out_sz,), dtype=jnp.float64)
            weights.append({"W": w, "b": b})

        init_params: dict[str, Any] = {
            "layers": weights,
            "log_K_n": jnp.log(jnp.asarray(float(K_n), dtype=jnp.float64)),
            "log_K_t": jnp.log(jnp.asarray(float(K_t), dtype=jnp.float64)),
            "log_K_p": jnp.log(jnp.asarray(float(K_p), dtype=jnp.float64)),
            "log_delta_c": jnp.log(jnp.asarray(float(delta_c), dtype=jnp.float64)),
        }

        def _raw_net(x_hat: jax.Array, layers: list[dict[str, jax.Array]]) -> jax.Array:
            # Input-convex neural network (ICNN): unconstrained first layer, non-negative upper layers
            h = jax.nn.softplus(x_hat @ layers[0]["W"] + layers[0]["b"])
            for layer in layers[1:-1]:
                w_pos = jax.nn.softplus(layer["W"])
                h = jax.nn.softplus(h @ w_pos + layer["b"])
            last = layers[-1]
            w_last_pos = jax.nn.softplus(last["W"])
            return (h @ w_last_pos + last["b"])[0]

        def _sym_net(delta_in: jax.Array, layers: list[dict[str, jax.Array]], dc_val: jax.Array) -> jax.Array:
            # Symmetrize over tangential slip +-delta_t so pure Mode-I opening induces zero spurious shear
            x_plus = delta_in / dc_val
            x_minus = jnp.concatenate([delta_in[:1], -delta_in[1:]], axis=0) / dc_val
            return 0.5 * (_raw_net(x_plus, layers) + _raw_net(x_minus, layers))

        zero_vec = jnp.zeros((d,), dtype=jnp.float64)

        def _mlp_potential(
            delta_pt: jax.Array,
            state_pt: Any,
            model_params: dict[str, Any],
        ) -> tuple[jax.Array, Any]:
            layers = model_params["layers"]
            kn = jnp.exp(model_params["log_K_n"])
            kt = jnp.exp(model_params["log_K_t"])
            kp = jnp.exp(model_params["log_K_p"])
            dc = jnp.exp(model_params["log_delta_c"])

            n_val = _sym_net(delta_pt, layers, dc)
            n_zero, g_zero = jax.value_and_grad(lambda d0: _sym_net(d0, layers, dc))(zero_vec)
            # Supporting-hyperplane subtraction guarantees psi_nn >= 0, psi_nn(0)=0, and grad psi_nn(0)=0
            psi_nn = (0.25 * kn * dc * dc) * (n_val - n_zero - jnp.dot(g_zero, delta_pt))

            dn = delta_pt[0]
            dt_vec = delta_pt[1:]
            dn_pos = jnp.where(dn >= 0.0, dn, 0.0)
            dn_neg = jnp.where(dn < 0.0, dn, 0.0)
            psi_quad = 0.5 * kn * (dn_pos * dn_pos) + 0.5 * kt * jnp.sum(dt_vec * dt_vec)
            psi_open = psi_quad + psi_nn

            if softening:
                s_sq = dn_pos * dn_pos + jnp.sum(dt_vec * dt_vec)
                u_sq = s_sq / (dc * dc)
                has_s = u_sq > 0.0
                u_sq_safe = jnp.where(has_s, u_sq, 1.0)
                u_cub = jnp.where(has_s, u_sq * jnp.sqrt(u_sq_safe), 0.0)
                psi_env = (kn * dc * dc) * _ortiz_pandolfi_g_from_usq(u_sq)
                # Anisotropic shear ratio when kt != kn
                psi_shear_corr = 0.5 * (kt - kn) * jnp.sum(dt_vec * dt_vec) / (1.0 + u_sq + u_cub)
                psi_open = psi_env + psi_shear_corr + psi_nn / (1.0 + u_sq + u_cub)

            psi_comp = 0.5 * kp * (dn_neg * dn_neg)
            return psi_open + psi_comp, state_pt

        sym_flag = (not softening) if is_symmetric is None else bool(is_symmetric)
        return cls(
            dim=d,
            potential_fn=_mlp_potential,
            default_params=init_params,
            is_stateful=False,
            is_symmetric=sym_flag,
        )

    def default_params(self) -> Any:
        return self._default_params

    def param_element_axes(self, params: Any, n_elem: int) -> Any:
        # Neural network weights/biases are global shared model parameters (never element-sliced)
        return jax.tree_util.tree_map(lambda _: None, params, is_leaf=lambda x: x is None)

    def param_point_axes(self, params: Any, n_elem: int, n_quad: int) -> tuple[Any, Any]:
        return params, jax.tree_util.tree_map(lambda _: None, params, is_leaf=lambda x: x is None)

    def init_state(self, n_elements: int, n_quad: int) -> Any:
        if not self.is_stateful or self._init_state_fn is None:
            return None
        return self._init_state_fn(int(n_elements), int(n_quad))

    def potential(
        self,
        delta_loc: jax.Array,
        state_old: Any = None,
        params: Any = None,
    ) -> tuple[jax.Array, Any]:
        """Evaluate cohesive free-energy density ``psi`` of shape ``(E_c, Q_c)`` (potential mode only)."""
        if not self._has_potential or self._potential_fn is None:
            raise TypeError("MLTractionSeparationLaw was constructed with traction_fn, not potential_fn.")
        d3, orig_batch = _normalize_delta_shape(delta_loc, self.dim)
        n_elem, n_quad, dim = d3.shape
        m_pts = n_elem * n_quad
        p_eff = self._default_params if params is None else params
        p_flat, p_axes = self.param_point_axes(p_eff, n_elem, n_quad)
        d_flat = d3.reshape(m_pts, dim)

        if self.is_stateful:
            st3 = _broadcast_state_to_3d(state_old, n_elem, n_quad, self.init_state)
            st_flat = jax.tree_util.tree_map(
                lambda leaf: leaf.reshape(m_pts, *leaf.shape[2:])
                if (leaf is not None and hasattr(leaf, "ndim") and leaf.ndim >= 2)
                else leaf,
                st3,
                is_leaf=lambda x: x is None,
            )
            st_axes = jax.tree_util.tree_map(
                lambda leaf: 0
                if (leaf is not None and hasattr(leaf, "ndim") and leaf.ndim >= 1 and leaf.shape[0] == m_pts)
                else None,
                st_flat,
                is_leaf=lambda x: x is None,
            )
            psi_flat, st_new_flat = jax.vmap(
                self._potential_fn, in_axes=(0, st_axes, p_axes)
            )(d_flat, st_flat, p_flat)
            st_new_3d = jax.tree_util.tree_map(
                lambda leaf: leaf.reshape(n_elem, n_quad, *leaf.shape[1:])
                if (leaf is not None and hasattr(leaf, "ndim") and leaf.ndim >= 1 and leaf.shape[0] == m_pts)
                else leaf,
                st_new_flat,
                is_leaf=lambda x: x is None,
            )
        else:
            psi_flat, _ = jax.vmap(
                lambda dp, pp: self._potential_fn(dp, None, pp),
                in_axes=(0, p_axes),
            )(d_flat, p_flat)
            st_new_3d = None

        psi_out = psi_flat.reshape(*orig_batch)
        _, st_out = _restore_batch_shape(d3, st_new_3d, orig_batch)
        return psi_out, st_out

    def evaluate(
        self,
        delta_loc: jax.Array,
        state_old: Any = None,
        params: Any = None,
    ) -> tuple[jax.Array, Any]:
        p_eff = self._default_params if params is None else params
        if not self._has_potential and self._batched:
            assert self._traction_fn is not None
            return self._traction_fn(delta_loc, state_old, p_eff)

        d3, orig_batch = _normalize_delta_shape(delta_loc, self.dim)
        n_elem, n_quad, dim = d3.shape
        m_pts = n_elem * n_quad
        d_flat = d3.reshape(m_pts, dim)
        p_flat, p_axes = self.param_point_axes(p_eff, n_elem, n_quad)

        if self._has_potential:
            assert self._potential_fn is not None
            grad_fn = jax.grad(self._potential_fn, argnums=0, has_aux=True)
            pt_fn = grad_fn
        else:
            assert self._traction_fn is not None
            pt_fn = self._traction_fn

        if self.is_stateful:
            st3 = _broadcast_state_to_3d(state_old, n_elem, n_quad, self.init_state)
            st_flat = jax.tree_util.tree_map(
                lambda leaf: leaf.reshape(m_pts, *leaf.shape[2:])
                if (leaf is not None and hasattr(leaf, "ndim") and leaf.ndim >= 2)
                else leaf,
                st3,
                is_leaf=lambda x: x is None,
            )
            st_axes = jax.tree_util.tree_map(
                lambda leaf: 0
                if (leaf is not None and hasattr(leaf, "ndim") and leaf.ndim >= 1 and leaf.shape[0] == m_pts)
                else None,
                st_flat,
                is_leaf=lambda x: x is None,
            )
            t_flat, st_new_flat = jax.vmap(pt_fn, in_axes=(0, st_axes, p_axes))(
                d_flat, st_flat, p_flat
            )
            st_new_3d = jax.tree_util.tree_map(
                lambda leaf: leaf.reshape(n_elem, n_quad, *leaf.shape[1:])
                if (leaf is not None and hasattr(leaf, "ndim") and leaf.ndim >= 1 and leaf.shape[0] == m_pts)
                else leaf,
                st_new_flat,
                is_leaf=lambda x: x is None,
            )
        else:
            t_flat, _ = jax.vmap(
                lambda dp, pp: pt_fn(dp, None, pp),
                in_axes=(0, p_axes),
            )(d_flat, p_flat)
            st_new_3d = None

        t3 = t_flat.reshape(n_elem, n_quad, dim)
        return _restore_batch_shape(t3, st_new_3d, orig_batch)

    def evaluate_committed(
        self,
        delta_loc: jax.Array,
        state_committed: Any,
        params: Any = None,
    ) -> jax.Array:
        if self._committed_fn is not None and state_committed is not None:
            p_eff = self._default_params if params is None else params
            return self._committed_fn(delta_loc, state_committed, p_eff)
        t_loc, _ = self.evaluate(delta_loc, state_committed, params)
        return t_loc


class MockMLTractionSeparationLaw(MLTractionSeparationLaw):
    """Analytical and standard traction-separation laws wrapped as machine-learned TSLs."""

    def param_element_axes(self, params: Any, n_elem: int) -> Any:
        base = getattr(self, "underlying_law", None)
        if base is not None:
            return base.param_element_axes(params, n_elem)
        return TractionSeparationLaw.param_element_axes(self, params, n_elem)

    def param_point_axes(self, params: Any, n_elem: int, n_quad: int) -> tuple[Any, Any]:
        base = getattr(self, "underlying_law", None)
        if base is not None:
            return base.param_point_axes(params, n_elem, n_quad)
        return _param_point_axes(params, n_elem, n_quad)

    @classmethod
    def from_exponential(
        cls,
        sigma_c: float = 30.0,
        delta_c: float = 0.01,
        beta: float = 1.0,
        dim: int = 2,
        irreversible: bool = False,
        *,
        K_p: float | None = None,
    ) -> MockMLTractionSeparationLaw:
        """Wrap the analytical Ortiz-Pandolfi exponential potential inside :class:`MLTractionSeparationLaw`."""
        d = _validate_dim(dim)
        sc = float(sigma_c)
        dc = float(delta_c)
        bt = float(beta)
        if sc <= 0.0 or dc <= 0.0:
            raise ValueError(f"sigma_c and delta_c must be positive, got ({sc}, {dc}).")
        if bt < 0.0:
            raise ValueError(f"beta must be non-negative, got {bt}.")
        kp = float((math.e * sc / dc) if K_p is None else K_p)
        if kp <= 0.0:
            raise ValueError(f"Compression penalty K_p must be positive, got {kp}.")

        default_p: dict[str, jax.Array] = {
            "sigma_c": jnp.asarray(sc, dtype=jnp.float64),
            "delta_c": jnp.asarray(dc, dtype=jnp.float64),
            "beta": jnp.asarray(bt, dtype=jnp.float64),
            "K_p": jnp.asarray(kp, dtype=jnp.float64),
        }
        irrev = bool(irreversible)

        def _exp_potential(
            delta_pt: jax.Array,
            state_pt: Any,
            model_params: dict[str, jax.Array],
        ) -> tuple[jax.Array, Any]:
            sig = jnp.asarray(model_params.get("sigma_c", default_p["sigma_c"]), dtype=jnp.float64)
            del_c = jnp.asarray(model_params.get("delta_c", default_p["delta_c"]), dtype=jnp.float64)
            bet = jnp.asarray(model_params.get("beta", default_p["beta"]), dtype=jnp.float64)
            kp_p = jnp.asarray(model_params.get("K_p", default_p["K_p"]), dtype=jnp.float64)

            dn = delta_pt[0]
            dt_v = delta_pt[1:]
            dn_pos = jnp.where(dn >= 0.0, dn, 0.0)
            dn_neg = jnp.where(dn < 0.0, dn, 0.0)
            s_sq = dn_pos * dn_pos + (bet * bet) * jnp.sum(dt_v * dt_v)

            # Cancellation-free and C^2-at-origin Ortiz-Pandolfi potential
            u_sq = s_sq / (del_c * del_c)
            has_s = u_sq > 0.0
            u_sq_safe = jnp.where(has_s, u_sq, 1.0)
            u = jnp.where(has_s, jnp.sqrt(u_sq_safe), 0.0)
            psi_env = (math.e * sig * del_c) * _ortiz_pandolfi_g_from_usq(u_sq)
            psi_comp = 0.5 * kp_p * (dn_neg * dn_neg)

            if not irrev:
                return psi_env + psi_comp, None

            delta_m = u * del_c
            kappa_old = state_pt["kappa"]
            is_loading = delta_m >= kappa_old
            kappa_new = jnp.where(is_loading, delta_m, kappa_old)
            secant_old = (math.e * sig / del_c) * jnp.exp(-kappa_old / del_c)
            psi_sec = 0.5 * secant_old * s_sq
            psi_open = jnp.where(is_loading, psi_env, psi_sec)
            return psi_open + psi_comp, {"kappa": kappa_new}

        init_st = (
            (lambda ne, nq: {"kappa": jnp.zeros((int(ne), int(nq)), dtype=jnp.float64)})
            if irrev
            else None
        )
        return cls(
            dim=d,
            potential_fn=_exp_potential,
            default_params=default_p,
            init_state_fn=init_st,
            is_stateful=irrev,
            is_symmetric=False,
        )

    @classmethod
    def from_law(cls, law: TractionSeparationLaw) -> MockMLTractionSeparationLaw:
        """Wrap any standard :class:`TractionSeparationLaw` inside :class:`MLTractionSeparationLaw`."""
        if not isinstance(law, TractionSeparationLaw):
            raise TypeError(f"Expected TractionSeparationLaw instance, got {type(law).__name__}.")

        def _batched_traction(
            delta_loc: jax.Array,
            state_old: Any,
            model_params: Any,
        ) -> tuple[jax.Array, Any]:
            return law.evaluate(delta_loc, state_old, model_params)

        def _committed(delta_loc: jax.Array, state_comm: Any, model_params: Any) -> jax.Array:
            return law.evaluate_committed(delta_loc, state_comm, model_params)

        init_st = law.init_state if law.is_stateful else None
        inst = cls(
            dim=law.dim,
            traction_fn=_batched_traction,
            default_params=law.default_params(),
            init_state_fn=init_st,
            is_stateful=law.is_stateful,
            is_symmetric=law.is_symmetric,
            batched=True,
            committed_fn=_committed,
        )
        inst.underlying_law = law  # type: ignore[attr-defined]
        return inst
