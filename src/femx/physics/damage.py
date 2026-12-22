"""Continuum damage models for polymer matrices, orthotropic composite plies, and isotropic solids.

Provides:
- :class:`ChennieMatrixDamage`: Coupled Raghava pressure-sensitive epoxy continuum
  damage + Ramberg-Osgood plasticity + Duvaut-Lions viscosity ported and generalized
  from ``origin/chennie``, including Chennie's event-resolving quadratic path
  crossing formulation (``event_resolved=True``) for continuous, FD-exact multi-step
  automatic differentiation alongside ``event_resolved=False`` for direct comparison.
- :class:`CompositeContinuumDamage`: Intralaminar Hashin / Matzenmiller-Lubliner-Taylor
  (MLT) orthotropic composite continuum damage with tensile/compressive fiber and
  matrix modes, fracture-energy crack-band regularization, smooth tension/compression
  closure, and optional Duvaut-Lions viscosity (``is_symmetric=False``).
- :class:`IsotropicContinuumDamage`: Simo & Ju (1987) scalar energy-norm continuum
  damage with exponential or linear softening and optional viscosity (``is_symmetric=False``).
"""

from __future__ import annotations

from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from .base import DerivedQuantitySpec, PhysicsModel
from .composite_plasticity import (
    _INV_SQRT2,
    _SQRT2,
    _broadcast_field,
    _build_material_kelvin3_C,
    _build_material_kelvin6_C,
    _inv_3x3,
    _is_concrete,
    _kelvin3_rotation_z,
    _kelvin3_to_tensor,
    _kelvin6_rotation_z,
    _kelvin6_to_tensor,
    _safe_sqrt,
    _scalar_param_element_axes,
    _strain_to_kelvin3,
    _strain_to_kelvin6,
    _von_mises_from_kelvin3,
    _von_mises_from_kelvin6,
)


# ---------------------------------------------------------------------------
# Voigt & tensor helpers for ChennieMatrixDamage
# ---------------------------------------------------------------------------


def _sym_strain(grad_u: jax.Array) -> jax.Array:
    return 0.5 * (grad_u + jnp.swapaxes(grad_u, -1, -2))


def _safe_broadcast_param_field(
    p: Any,
    defaults: dict[str, jax.Array],
    key: str,
    n_elem: int,
    n_quad: int,
) -> jax.Array:
    """Broadcast scalar, ``(E,)``, or ``(E, Q)`` parameter leaf safely onto ``(n_elem, n_quad)``."""
    raw = p[key] if (isinstance(p, dict) and key in p) else defaults[key]
    arr = jnp.asarray(raw, dtype=jnp.float64)
    if (
        arr.ndim == 0
        or (arr.ndim == 1 and arr.shape[0] == n_elem)
        or (arr.ndim == 2 and arr.shape == (n_elem, n_quad))
    ):
        return _broadcast_field(arr, n_elem, n_quad)
    if _is_concrete(arr) and arr.size > 0:
        arr_np = np.asarray(arr, dtype=np.float64)
        if float(np.max(np.abs(arr_np - float(arr_np.flat[0])))) <= 1e-14:
            return _broadcast_field(float(arr_np.flat[0]), n_elem, n_quad)
    fb = jnp.asarray(defaults[key], dtype=jnp.float64)
    if (
        fb.ndim == 0
        or (fb.ndim == 1 and fb.shape[0] == n_elem)
        or (fb.ndim == 2 and fb.shape == (n_elem, n_quad))
    ):
        return _broadcast_field(fb, n_elem, n_quad)
    return _broadcast_field(fb.reshape(-1)[0], n_elem, n_quad)


def _strain_to_voigt(eps_dd: jax.Array, dim: int) -> jax.Array:
    """Convert symmetric strain ``(..., D, D)`` to engineering Voigt strain ``(..., S)``."""
    if dim == 2:
        # [e11, e22, 2*e12] matching origin/chennie
        return jnp.stack(
            [eps_dd[..., 0, 0], eps_dd[..., 1, 1], 2.0 * eps_dd[..., 0, 1]],
            axis=-1,
        )
    # 3D: [e11, e22, e33, 2*e23, 2*e13, 2*e12]
    return jnp.stack(
        [
            eps_dd[..., 0, 0],
            eps_dd[..., 1, 1],
            eps_dd[..., 2, 2],
            2.0 * eps_dd[..., 1, 2],
            2.0 * eps_dd[..., 0, 2],
            2.0 * eps_dd[..., 0, 1],
        ],
        axis=-1,
    )


def _voigt_stress_to_tensor(sig_v: jax.Array, dim: int) -> jax.Array:
    """Convert Voigt stress ``(..., S)`` to symmetric tensor ``(..., D, D)``."""
    if dim == 2:
        s11, s22, s12 = sig_v[..., 0], sig_v[..., 1], sig_v[..., 2]
        return jnp.stack(
            [jnp.stack([s11, s12], axis=-1), jnp.stack([s12, s22], axis=-1)],
            axis=-2,
        )
    s11, s22, s33 = sig_v[..., 0], sig_v[..., 1], sig_v[..., 2]
    s23, s13, s12 = sig_v[..., 3], sig_v[..., 4], sig_v[..., 5]
    return jnp.stack(
        [
            jnp.stack([s11, s12, s13], axis=-1),
            jnp.stack([s12, s22, s23], axis=-1),
            jnp.stack([s13, s23, s33], axis=-1),
        ],
        axis=-2,
    )


def _von_mises_tensor(sig_dd: jax.Array, dim: int) -> jax.Array:
    s11 = sig_dd[..., 0, 0]
    s22 = sig_dd[..., 1, 1]
    s12 = sig_dd[..., 0, 1]
    if dim == 2:
        return _safe_sqrt(s11 * s11 - s11 * s22 + s22 * s22 + 3.0 * s12 * s12)
    s33 = sig_dd[..., 2, 2]
    s23 = sig_dd[..., 1, 2]
    s13 = sig_dd[..., 0, 2]
    vm2 = 0.5 * ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2) + 3.0 * (
        s12 * s12 + s23 * s23 + s13 * s13
    )
    return _safe_sqrt(vm2)


def _build_isotropic_voigt_C(
    E: jax.Array, nu: jax.Array, dim: int, formulation: str
) -> jax.Array:
    """Analytical isotropic Voigt stiffness matrix ``(..., S, S)`` (zero matrix inversions)."""
    z = jnp.zeros_like(E)
    if dim == 2:
        if formulation == "plane_stress":
            coef = E / (1.0 - nu * nu)
            c11 = coef
            c12 = coef * nu
            c66 = 0.5 * E / (1.0 + nu)
        else:
            coef = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
            c11 = coef * (1.0 - nu)
            c12 = coef * nu
            c66 = 0.5 * E / (1.0 + nu)
        return jnp.stack(
            [
                jnp.stack([c11, c12, z], axis=-1),
                jnp.stack([c12, c11, z], axis=-1),
                jnp.stack([z, z, c66], axis=-1),
            ],
            axis=-2,
        )

    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    G = 0.5 * E / (1.0 + nu)
    d = lam + 2.0 * G
    return jnp.stack(
        [
            jnp.stack([d, lam, lam, z, z, z], axis=-1),
            jnp.stack([lam, d, lam, z, z, z], axis=-1),
            jnp.stack([lam, lam, d, z, z, z], axis=-1),
            jnp.stack([z, z, z, G, z, z], axis=-1),
            jnp.stack([z, z, z, z, G, z], axis=-1),
            jnp.stack([z, z, z, z, z, G], axis=-1),
        ],
        axis=-2,
    )


def _crossing(
    criterion_fn: Any,
    x_prev2: jax.Array,
    x_prev: jax.Array,
    val_c: jax.Array,
    val_t: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Locate quadratic sign change along straight segment from ``x_prev2`` to ``x_prev``.

    Faithfully ports Chennie's ``_crossing`` (``linear_elasticity_dmg_resolved.py``)
    over arbitrary batch axes ``(E, Q)`` with double-where finite-AD guards.
    """
    c0 = criterion_fn(x_prev2, val_c, val_t)
    c_mid = criterion_fn(0.5 * (x_prev2 + x_prev), val_c, val_t)
    c1 = criterion_fn(x_prev, val_c, val_t)
    crossed = (c0 > 0.0) != (c1 > 0.0)

    # c(s) = a * s^2 + b * s + c0 along s in [0, 1]
    a = 2.0 * (c0 + c1 - 2.0 * c_mid)
    b = c1 - c0 - a
    disc = jnp.where(crossed, jnp.maximum(b * b - 4.0 * a * c0, 1e-30), 1.0)
    q = -0.5 * (b + jnp.where(b >= 0.0, 1.0, -1.0) * jnp.sqrt(disc))
    safe_q = jnp.where(jnp.abs(q) > 1e-30, q, -1.0)
    root_1 = c0 / safe_q
    a_nonzero = jnp.abs(a) > 1e-12 * jnp.abs(safe_q)
    root_2 = jnp.where(a_nonzero, safe_q / jnp.where(a_nonzero, a, 1.0), 2.0)
    s = jnp.where((root_1 >= 0.0) & (root_1 <= 1.0), root_1, root_2)
    s = jnp.where(crossed, jnp.clip(s, 0.0, 1.0), 0.0)
    on_fraction = jnp.where(c1 > 0.0, 1.0 - s, s)
    return crossed, s, on_fraction


def _resolved_switch(
    on_flag: jax.Array,
    crossed: jax.Array,
    on_fraction: jax.Array,
    on_val: Any,
    off_val: Any,
) -> Any:
    """Partial-interval active weighting on threshold-crossing steps (Chennie's ``_resolved_switch``)."""
    def _blend(a: jax.Array, b: jax.Array) -> jax.Array:
        extra = a.ndim - crossed.ndim
        flag_b = jnp.reshape(on_flag, on_flag.shape + (1,) * extra)
        cross_b = jnp.reshape(crossed, crossed.shape + (1,) * extra)
        frac_b = jnp.reshape(on_fraction, on_fraction.shape + (1,) * extra)
        return jnp.where(cross_b, b + frac_b * (a - b), jnp.where(flag_b, a, b))

    return jax.tree_util.tree_map(_blend, on_val, off_val)


# ---------------------------------------------------------------------------
# 1. ChennieMatrixDamage (Integrated & Generalized from origin/chennie)
# ---------------------------------------------------------------------------


class ChennieMatrixDamage(PhysicsModel):
    """Coupled pressure-sensitive Raghava epoxy damage + Ramberg-Osgood plasticity.

    Ports and generalizes ``origin/chennie`` (``dmg_eqs_vmap.py``,
    ``linear_elasticity_dmg.py``, ``linear_elasticity_dmg_resolved.py``) to 2D
    (``plane_strain`` / ``plane_stress``) and 3D (``3d``):

    - Lagged onset criteria keep within-step stiffness ``(1 - d_new) * (C_0 + delta_C)``
      strictly symmetric SPD (``is_symmetric = True``).
    - ``event_resolved=True`` (default) resolves mid-step threshold crossings via
      exact 3-point quadratic root-finding (``_crossing``), partial-step weighting
      (``_resolved_switch``), and crossing-latched ``tau0`` & ``vM0``, making
      multi-step ``jax.lax.scan`` and ``Problem.differentiable_step`` sensitivities
      continuous and accurate against central finite differences.
    - ``event_resolved=False`` reproduces the unsmoothed step-switched model for
      direct plain-vs-resolved AD comparison.
    """

    is_linear: bool = False
    is_symmetric: bool = True
    is_stateful: bool = True

    def __init__(
        self,
        *,
        E: float | jax.Array = 3900.0,
        nu: float | jax.Array = 0.39,
        A: float | jax.Array = 0.95,
        B: float | jax.Array = 2.0,
        mu_visc: float | jax.Array = 10.0,
        eps_c: float | jax.Array = 0.35,
        eps_t: float | jax.Array = 0.04,
        sigmay_c: float | jax.Array = 79.0,
        sigmay_t: float | jax.Array = 62.0,
        H_ro: float | jax.Array = 2.0e4,
        n_ro: float | jax.Array = 12.0,
        dt: float | jax.Array = 0.02,
        max_damage: float | jax.Array = 0.999,
        dim: int = 2,
        formulation: Literal["plane_strain", "plane_stress", "3d"] | None = None,
        event_resolved: bool = True,
    ) -> None:
        if dim not in (2, 3):
            raise ValueError(f"ChennieMatrixDamage supports dim=2 or dim=3, got {dim}.")
        if formulation is None:
            formulation = "plane_strain" if dim == 2 else "3d"
        valid_forms = ("plane_strain", "plane_stress") if dim == 2 else ("3d",)
        if formulation not in valid_forms:
            raise ValueError(
                f"Invalid formulation '{formulation}' for dim={dim}; expected one of {valid_forms}."
            )

        self.dim = int(dim)
        self.n_components = int(dim)
        self.formulation = formulation
        self.event_resolved = bool(event_resolved)
        self._n_voigt = 3 if dim == 2 else 6

        params = {
            "E": jnp.asarray(E, dtype=jnp.float64),
            "nu": jnp.asarray(nu, dtype=jnp.float64),
            "A": jnp.asarray(A, dtype=jnp.float64),
            "B": jnp.asarray(B, dtype=jnp.float64),
            "mu_visc": jnp.asarray(mu_visc, dtype=jnp.float64),
            "eps_c": jnp.asarray(eps_c, dtype=jnp.float64),
            "eps_t": jnp.asarray(eps_t, dtype=jnp.float64),
            "sigmay_c": jnp.asarray(sigmay_c, dtype=jnp.float64),
            "sigmay_t": jnp.asarray(sigmay_t, dtype=jnp.float64),
            "H_ro": jnp.asarray(H_ro, dtype=jnp.float64),
            "n_ro": jnp.asarray(n_ro, dtype=jnp.float64),
            "dt": jnp.asarray(dt, dtype=jnp.float64),
            "max_damage": jnp.asarray(max_damage, dtype=jnp.float64),
        }

        if all(_is_concrete(v) and v.ndim == 0 for v in params.values()):
            if float(params["E"]) <= 0.0:
                raise ValueError("Young's modulus E must be positive.")
            nu_max = 1.0 if formulation == "plane_stress" else 0.5
            if not (-1.0 < float(params["nu"]) < nu_max):
                raise ValueError(f"Poisson's ratio nu must be in (-1, {nu_max}).")
            for k in ("eps_c", "eps_t", "sigmay_c", "sigmay_t", "H_ro", "dt"):
                if float(params[k]) <= 0.0:
                    raise ValueError(f"{k} must be strictly positive.")
            if not (0.0 < float(params["max_damage"]) < 1.0):
                raise ValueError("max_damage must be in (0, 1).")

        self._default_params = params

    def default_params(self) -> dict[str, jax.Array]:
        return dict(self._default_params)

    def param_element_axes(self, params: Any, n_elements: int, n_quad: int) -> Any:
        return _scalar_param_element_axes(params, n_elements)

    def init_state(self, n_elements: int, n_quad: int) -> dict[str, jax.Array]:
        s = self._n_voigt
        d = self.dim
        return {
            "eps_prev": jnp.zeros((n_elements, n_quad, s), dtype=jnp.float64),
            "stress_prev": jnp.zeros((n_elements, n_quad, s), dtype=jnp.float64),
            "eps_prev2": jnp.zeros((n_elements, n_quad, s), dtype=jnp.float64),
            "stress_prev2": jnp.zeros((n_elements, n_quad, s), dtype=jnp.float64),
            "d": jnp.zeros((n_elements, n_quad), dtype=jnp.float64),
            "Y": jnp.zeros((n_elements, n_quad), dtype=jnp.float64),
            "tau0": jnp.zeros((n_elements, n_quad), dtype=jnp.float64),
            "vM0": jnp.zeros((n_elements, n_quad), dtype=jnp.float64),
            "stress_curr": jnp.zeros((n_elements, n_quad, d, d), dtype=jnp.float64),
        }

    def sanitize_projected_state(
        self,
        state: Any,
        params: Any = None,
    ) -> dict[str, jax.Array] | None:
        """Enforce damage/threshold bounds, sentinel protection, onset floors, and stress consistency."""
        if state is None:
            return None
        p = self._default_params if params is None else params
        eps_prev = jnp.asarray(state["eps_prev"], dtype=jnp.float64)
        stress_prev = jnp.asarray(state["stress_prev"], dtype=jnp.float64)
        eps_prev2 = jnp.asarray(state["eps_prev2"], dtype=jnp.float64)
        stress_prev2 = jnp.asarray(state["stress_prev2"], dtype=jnp.float64)
        d_raw = jnp.asarray(state["d"], dtype=jnp.float64)
        Y_raw = jnp.asarray(state["Y"], dtype=jnp.float64)
        tau0_raw = jnp.asarray(state["tau0"], dtype=jnp.float64)
        vM0_raw = jnp.asarray(state["vM0"], dtype=jnp.float64)

        n_elem, n_quad = int(d_raw.shape[0]), int(d_raw.shape[1])
        defs = self._default_params
        E = _safe_broadcast_param_field(p, defs, "E", n_elem, n_quad)
        nu = _safe_broadcast_param_field(p, defs, "nu", n_elem, n_quad)
        eps_c = _safe_broadcast_param_field(p, defs, "eps_c", n_elem, n_quad)
        eps_t = _safe_broadcast_param_field(p, defs, "eps_t", n_elem, n_quad)
        sig_c = _safe_broadcast_param_field(p, defs, "sigmay_c", n_elem, n_quad)
        sig_t = _safe_broadcast_param_field(p, defs, "sigmay_t", n_elem, n_quad)
        max_dmg = _safe_broadcast_param_field(p, defs, "max_damage", n_elem, n_quad)

        C_ss = _build_isotropic_voigt_C(E, nu, self.dim, self.formulation)
        c11 = C_ss[..., 0, 0]
        tau_min_phys = 0.999 * jnp.minimum(eps_t, eps_c) * jnp.sqrt(jnp.maximum(c11, 0.0))

        d = jnp.clip(d_raw, 0.0, max_dmg)
        Y = jnp.maximum(Y_raw, 0.0)
        tau0 = jnp.maximum(tau0_raw, 0.0)

        # Protect exact tau0 == 0.0 undamaged sentinel; floor latched tau0 > 0.0.
        undamaged = (d <= 1e-12) & (Y <= 1e-12)
        d = jnp.where(undamaged, 0.0, d)
        Y = jnp.where(undamaged, 0.0, Y)
        tau0 = jnp.where(undamaged, 0.0, jnp.maximum(tau0, tau_min_phys))

        # Protect exact vM0 == 0.0 unyielded sentinel; floor latched vM0 > 0.0.
        vm_min_phys = 0.5 * jnp.minimum(sig_t, sig_c)
        vM0 = jnp.maximum(vM0_raw, 0.0)
        unyielded_snap = (self._yield_criterion(stress_prev, sig_c, sig_t) <= 0.0) & (
            vM0 < vm_min_phys
        )
        vM0 = jnp.where(unyielded_snap, 0.0, vM0)
        vM0 = jnp.where(vM0 > 0.0, jnp.maximum(vM0, vm_min_phys), 0.0)

        stress_dmg_v = (1.0 - d)[..., None] * stress_prev
        stress_curr = _voigt_stress_to_tensor(stress_dmg_v, self.dim)

        return {
            "eps_prev": eps_prev,
            "stress_prev": stress_prev,
            "eps_prev2": eps_prev2,
            "stress_prev2": stress_prev2,
            "d": d,
            "Y": Y,
            "tau0": tau0,
            "vM0": vM0,
            "stress_curr": stress_curr,
        }

    def _dmg_criterion(
        self, eps_v: jax.Array, eps_c: jax.Array, eps_t: jax.Array
    ) -> jax.Array:
        if self.dim == 2:
            # Exact reproduction of origin/chennie:dmg_eqs_vmap.py::calc_dmg_crit
            e11, e22, g12 = eps_v[..., 0], eps_v[..., 1], eps_v[..., 2]
            I1 = e11 + e22
            J2 = ((e11 - e22) ** 2 + e11 * e11 + e22 * e22) / 6.0 + g12 * g12
            return 6.0 * J2 + 2.0 * I1 * (eps_c - eps_t) - 2.0 * eps_c * eps_t

        e11, e22, e33 = eps_v[..., 0], eps_v[..., 1], eps_v[..., 2]
        e23 = 0.5 * eps_v[..., 3]
        e13 = 0.5 * eps_v[..., 4]
        e12 = 0.5 * eps_v[..., 5]
        I1 = e11 + e22 + e33
        J2 = ((e11 - e22) ** 2 + (e22 - e33) ** 2 + (e33 - e11) ** 2) / 6.0 + (
            e23 * e23 + e13 * e13 + e12 * e12
        )
        return 6.0 * J2 + 2.0 * I1 * (eps_c - eps_t) - 2.0 * eps_c * eps_t

    def _yield_criterion(
        self, sig_v: jax.Array, sig_c: jax.Array, sig_t: jax.Array
    ) -> jax.Array:
        if self.dim == 2:
            s11, s22, s12 = sig_v[..., 0], sig_v[..., 1], sig_v[..., 2]
            I1 = s11 + s22
            J2 = ((s11 - s22) ** 2 + s11 * s11 + s22 * s22) / 6.0 + s12 * s12
            return 6.0 * J2 + 2.0 * I1 * (sig_c - sig_t) - 2.0 * sig_c * sig_t

        s11, s22, s33 = sig_v[..., 0], sig_v[..., 1], sig_v[..., 2]
        s23, s13, s12 = sig_v[..., 3], sig_v[..., 4], sig_v[..., 5]
        I1 = s11 + s22 + s33
        J2 = ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2) / 6.0 + (
            s23 * s23 + s13 * s13 + s12 * s12
        )
        return 6.0 * J2 + 2.0 * I1 * (sig_c - sig_t) - 2.0 * sig_c * sig_t

    def _voigt_vm_and_grad(self, sig_v: jax.Array) -> tuple[jax.Array, jax.Array]:
        if self.dim == 2:
            s11, s22, s12 = sig_v[..., 0], sig_v[..., 1], sig_v[..., 2]
            vm = _safe_sqrt(s11 * s11 + s22 * s22 - s11 * s22 + 3.0 * s12 * s12)
            vm_safe = jnp.maximum(vm, 1e-12)
            df = jnp.stack(
                [
                    (2.0 * s11 - s22) / (2.0 * vm_safe),
                    (2.0 * s22 - s11) / (2.0 * vm_safe),
                    (6.0 * s12) / (2.0 * vm_safe),
                ],
                axis=-1,
            )
            return vm, df

        s11, s22, s33 = sig_v[..., 0], sig_v[..., 1], sig_v[..., 2]
        s23, s13, s12 = sig_v[..., 3], sig_v[..., 4], sig_v[..., 5]
        vm = _safe_sqrt(
            0.5 * ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2)
            + 3.0 * (s23 * s23 + s13 * s13 + s12 * s12)
        )
        vm_safe = jnp.maximum(vm, 1e-12)
        df = jnp.stack(
            [
                (2.0 * s11 - s22 - s33) / (2.0 * vm_safe),
                (2.0 * s22 - s33 - s11) / (2.0 * vm_safe),
                (2.0 * s33 - s11 - s22) / (2.0 * vm_safe),
                (6.0 * s23) / (2.0 * vm_safe),
                (6.0 * s13) / (2.0 * vm_safe),
                (6.0 * s12) / (2.0 * vm_safe),
            ],
            axis=-1,
        )
        return vm, df

    def _step_update(
        self, grad_u_q: jax.Array, state_old: Any, params: Any
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        p = self._default_params if params is None else params
        n_elem, n_quad = grad_u_q.shape[0], grad_u_q.shape[1]
        st = self.init_state(n_elem, n_quad) if state_old is None else state_old

        prev_eps = st["eps_prev"]  # (E, Q, S)
        prev_stress = st["stress_prev"]  # (E, Q, S)
        prev2_eps = st["eps_prev2"]  # (E, Q, S)
        prev2_stress = st["stress_prev2"]  # (E, Q, S)
        d_old = st["d"]  # (E, Q)
        Y_old = st["Y"]  # (E, Q)
        tau0_old = st["tau0"]  # (E, Q)
        vM0_old = st["vM0"]  # (E, Q)

        E = _broadcast_field(p["E"], n_elem, n_quad)
        nu = _broadcast_field(p["nu"], n_elem, n_quad)
        A = _broadcast_field(p["A"], n_elem, n_quad)
        B = _broadcast_field(p["B"], n_elem, n_quad)
        mu = _broadcast_field(p["mu_visc"], n_elem, n_quad)
        eps_c = _broadcast_field(p["eps_c"], n_elem, n_quad)
        eps_t = _broadcast_field(p["eps_t"], n_elem, n_quad)
        sig_c = _broadcast_field(p["sigmay_c"], n_elem, n_quad)
        sig_t = _broadcast_field(p["sigmay_t"], n_elem, n_quad)
        H_ro = _broadcast_field(p["H_ro"], n_elem, n_quad)
        n_ro = _broadcast_field(p["n_ro"], n_elem, n_quad)
        dt = _broadcast_field(p["dt"], n_elem, n_quad)
        max_dmg = _broadcast_field(p["max_damage"], n_elem, n_quad)

        C_ss = _build_isotropic_voigt_C(E, nu, self.dim, self.formulation)  # (E, Q, S, S)

        # === 1. DAMAGE UPDATE (lagged on prev_eps) ===
        dmg_on = self._dmg_criterion(prev_eps, eps_c, eps_t) > 0.0
        DE_prev = jnp.einsum("eqij,eqj->eqi", C_ss, prev_eps)
        tau = _safe_sqrt(jnp.sum(prev_eps * DE_prev, axis=-1))
        tau_den = jnp.where(tau > 0.0, tau, 1.0)

        if self.event_resolved:
            dmg_crossed, s_dmg, on_dmg = _crossing(
                self._dmg_criterion, prev2_eps, prev_eps, eps_c, eps_t
            )
            eps_cross = prev2_eps + s_dmg[..., None] * (prev_eps - prev2_eps)
            DE_cross = jnp.einsum("eqij,eqj->eqi", C_ss, eps_cross)
            tau_cross = _safe_sqrt(jnp.sum(eps_cross * DE_cross, axis=-1))
            tau_latch = jnp.where(dmg_crossed, tau_cross, tau) * 0.999
        else:
            tau_latch = tau * 0.999

        tau0_on = jnp.where(tau0_old == 0.0, tau_latch, tau0_old)
        exp_arg = jnp.clip(B * (tau0_on - tau), -80.0, 80.0)
        G_val = 1.0 - (tau0_on / tau_den) * (1.0 - A) - A * jnp.exp(exp_arg)

        visc_w = (mu * dt) / (1.0 + mu * dt)
        d_on = jnp.where(G_val - Y_old >= 0.0, d_old + visc_w * (G_val - Y_old), d_old)
        curr_Y = (Y_old + mu * dt * G_val) / (1.0 + mu * dt)
        Y_on = jnp.where(curr_Y > Y_old, curr_Y, Y_old)

        if self.event_resolved:
            update_Y, update_d_raw = _resolved_switch(
                dmg_on, dmg_crossed, on_dmg, (Y_on, d_on), (Y_old, d_old)
            )
            update_tau0 = jnp.where(dmg_on, tau0_on, tau0_old)
        else:
            update_Y = jnp.where(dmg_on, Y_on, Y_old)
            update_d_raw = jnp.where(dmg_on, d_on, d_old)
            update_tau0 = jnp.where(dmg_on, tau0_on, tau0_old)

        update_d = jnp.clip(update_d_raw, 0.0, max_dmg)

        # === 2. PLASTIC TANGENT INCREMENT (lagged on prev_stress) ===
        yield_on = self._yield_criterion(prev_stress, sig_c, sig_t) > 0.0
        nonzero_sig = jnp.any(prev_stress != 0.0, axis=-1)
        placeholder = jnp.zeros_like(prev_stress).at[..., 0].set(1.0)
        stress_safe = jnp.where(nonzero_sig[..., None], prev_stress, placeholder)
        vm_prev, df_dsig = self._voigt_vm_and_grad(stress_safe)
        vm_prev_pos = jnp.maximum(vm_prev, 1e-12)

        if self.event_resolved:
            yield_crossed, s_yield, on_yield = _crossing(
                self._yield_criterion, prev2_stress, prev_stress, sig_c, sig_t
            )
            sig_cross = prev2_stress + s_yield[..., None] * (prev_stress - prev2_stress)
            vm_cross, _ = self._voigt_vm_and_grad(sig_cross)
            vm_latch = jnp.where(yield_crossed, jnp.maximum(vm_cross, 1e-12), vm_prev_pos)
        else:
            vm_latch = vm_prev_pos

        vM0_on = jnp.where(vM0_old == 0.0, vm_latch, vM0_old)
        vM0_pos = jnp.maximum(vM0_on, 1e-12)
        H_val = H_ro * jnp.power(vM0_pos / vm_prev_pos, n_ro)

        C_df = jnp.einsum("eqij,eqj->eqi", C_ss, df_dsig)
        temp_scalar = jnp.sum(df_dsig * C_df, axis=-1)
        delta_C_on = -jnp.einsum("eqi,eqj->eqij", C_df, C_df) / (
            H_val + temp_scalar
        )[..., None, None]

        if self.event_resolved:
            delta_C = _resolved_switch(
                yield_on, yield_crossed, on_yield, delta_C_on, jnp.zeros_like(C_ss)
            )
            update_vM0 = jnp.where(yield_on, vM0_on, vM0_old)
        else:
            delta_C = jnp.where(yield_on[..., None, None], delta_C_on, 0.0)
            update_vM0 = jnp.where(yield_on, vM0_on, vM0_old)

        # === 3. STRESS & COMMITTED STATE ===
        eps_dd = _sym_strain(grad_u_q)
        eps_voigt = _strain_to_voigt(eps_dd, self.dim)
        d_eps_voigt = eps_voigt - prev_eps
        d_sig_voigt = jnp.einsum("eqij,eqj->eqi", C_ss + delta_C, d_eps_voigt)
        stress_undamaged_v = prev_stress + d_sig_voigt
        stress_dmg_v = (1.0 - update_d)[..., None] * stress_undamaged_v
        stress_dd = _voigt_stress_to_tensor(stress_dmg_v, self.dim)

        state_new = {
            "eps_prev": eps_voigt,
            "stress_prev": stress_undamaged_v,
            "eps_prev2": prev_eps,
            "stress_prev2": prev_stress,
            "d": update_d,
            "Y": update_Y,
            "tau0": update_tau0,
            "vM0": update_vM0,
            "stress_curr": stress_dd,
        }
        return stress_dd, state_new

    def rollout_strain_path(
        self,
        strain_history: jax.Array,
        params: Any = None,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Scan constitutive response across a strain trajectory ``(T, D, D)``, ``(T, Q, D, D)``, or ``(T, E, Q, D, D)``."""
        p = self._default_params if params is None else params
        eps_hist = jnp.asarray(strain_history, dtype=jnp.float64)
        orig_ndim = eps_hist.ndim
        if orig_ndim == 3:
            eps_5d = eps_hist[:, None, None, :, :]
        elif orig_ndim == 4:
            eps_5d = eps_hist[:, None, :, :, :]
        elif orig_ndim == 5:
            eps_5d = eps_hist
        else:
            raise ValueError(
                f"strain_history must have shape (T, D, D), (T, Q, D, D), or (T, E, Q, D, D); got {eps_hist.shape}."
            )

        n_elem, n_quad = int(eps_5d.shape[1]), int(eps_5d.shape[2])
        st0 = self.init_state(n_elem, n_quad)

        def _scan_step(st_carry, eps_step):
            sig_step, st_next = self._step_update(eps_step, st_carry, p)
            return st_next, (sig_step, st_next)

        _, (sig_hist, st_hist) = jax.lax.scan(_scan_step, st0, eps_5d)

        if orig_ndim == 3:
            sig_out = sig_hist[:, 0, 0, :, :]
            st_out = jax.tree_util.tree_map(lambda a: a[:, 0, 0, ...], st_hist)
            return sig_out, st_out
        if orig_ndim == 4:
            sig_out = sig_hist[:, 0, :, :, :]
            st_out = jax.tree_util.tree_map(lambda a: a[:, 0, ...], st_hist)
            return sig_out, st_out
        return sig_hist, st_hist

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[None, jax.Array]:
        sig_dd, _ = self._step_update(grad_u_q, None, params)
        return None, sig_dd

    def constitutive_update(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        state_old: Any,
        params: Any,
    ) -> tuple[None, jax.Array, dict[str, jax.Array]]:
        sig_dd, state_new = self._step_update(grad_u_q, state_old, params)
        return None, sig_dd, state_new

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        def _strain(u_q, grad_u_q, x_q, params):
            return _sym_strain(grad_u_q)

        def _committed_state(grad_u_q, state, params):
            if state is not None:
                return state
            _, st_1 = self._step_update(grad_u_q, None, params)
            return st_1

        def _stress_sf(u_q, grad_u_q, x_q, state, params):
            return _committed_state(grad_u_q, state, params)["stress_curr"]

        def _undamaged_sf(u_q, grad_u_q, x_q, state, params):
            st = _committed_state(grad_u_q, state, params)
            return _voigt_stress_to_tensor(st["stress_prev"], self.dim)

        def _vm_sf(u_q, grad_u_q, x_q, state, params):
            sig = _committed_state(grad_u_q, state, params)["stress_curr"]
            return _von_mises_tensor(sig, self.dim)

        def _dmg_sf(u_q, grad_u_q, x_q, state, params):
            return _committed_state(grad_u_q, state, params)["d"]

        def _thresh_sf(u_q, grad_u_q, x_q, state, params):
            return _committed_state(grad_u_q, state, params)["Y"]

        return {
            "strain": DerivedQuantitySpec(
                name="strain",
                evaluator=_strain,
                description="Infinitesimal symmetric strain tensor.",
            ),
            "stress": DerivedQuantitySpec(
                name="stress",
                evaluator=lambda u, g, x, p: _stress_sf(u, g, x, None, p),
                stateful_evaluator=_stress_sf,
                description="Damaged Cauchy stress tensor (1 - d) * sigma_undamaged.",
            ),
            "undamaged_stress": DerivedQuantitySpec(
                name="undamaged_stress",
                evaluator=lambda u, g, x, p: _undamaged_sf(u, g, x, None, p),
                stateful_evaluator=_undamaged_sf,
                description="Effective undamaged stress tensor.",
            ),
            "von_mises": DerivedQuantitySpec(
                name="von_mises",
                evaluator=lambda u, g, x, p: _vm_sf(u, g, x, None, p),
                stateful_evaluator=_vm_sf,
                description="Von Mises equivalent damaged stress.",
            ),
            "damage": DerivedQuantitySpec(
                name="damage",
                evaluator=lambda u, g, x, p: _dmg_sf(u, g, x, None, p),
                stateful_evaluator=_dmg_sf,
                description="Scalar continuum damage variable d in [0, max_damage].",
            ),
            "damage_threshold": DerivedQuantitySpec(
                name="damage_threshold",
                evaluator=lambda u, g, x, p: _thresh_sf(u, g, x, None, p),
                stateful_evaluator=_thresh_sf,
                description="Internal viscous damage threshold variable Y.",
            ),
        }


# ---------------------------------------------------------------------------
# 2. CompositeContinuumDamage (Hashin / MLT Orthotropic Ply Continuum Damage)
# ---------------------------------------------------------------------------


def _smooth_pos(x: jax.Array, eps: jax.Array) -> jax.Array:
    """Smooth Macaulay ramp ``<x>_+`` with exact zero at ``x = 0``."""
    return 0.5 * (x + jnp.sqrt(x * x + eps * eps) - eps)


def _smooth_tension_weight(x: jax.Array, eps: jax.Array) -> jax.Array:
    """Smooth tension indicator ``w_+(x) in (0, 1)`` for bilateral crack closure."""
    return 0.5 * (1.0 + x / jnp.sqrt(x * x + eps * eps))


class CompositeContinuumDamage(PhysicsModel):
    """Orthotropic intralaminar Hashin / Matzenmiller-Lubliner-Taylor (MLT) ply damage.

    Tracks four irreversible mode thresholds ``(kappa_1t, kappa_1c, kappa_2t, kappa_2c)``
    and mode damage variables ``(d_1t, d_1c, d_2t, d_2c)`` with fracture-energy
    crack-band softening ``(G_f1t, G_f1c, G_f2t, G_f2c, l_char)``, optional
    Duvaut-Lions viscosity ``eta_visc``, smooth tension/compression stiffness
    recovery under compression closure, and ``is_symmetric = False`` so softening
    tangents route cleanly to GMRES and transpose IFT AD.
    """

    is_linear: bool = False
    is_symmetric: bool = False
    is_stateful: bool = True

    def __init__(
        self,
        *,
        E_x: float | jax.Array,
        E_y: float | jax.Array,
        nu_xy: float | jax.Array,
        G_xy: float | jax.Array,
        X_t: float | jax.Array,
        X_c: float | jax.Array,
        Y_t: float | jax.Array,
        Y_c: float | jax.Array,
        S_12: float | jax.Array,
        G_f1t: float | jax.Array,
        G_f1c: float | jax.Array,
        G_f2t: float | jax.Array,
        G_f2c: float | jax.Array,
        l_char: float | jax.Array = 1.0,
        E_z: float | jax.Array | None = None,
        nu_yz: float | jax.Array | None = None,
        nu_xz: float | jax.Array | None = None,
        G_yz: float | jax.Array | None = None,
        G_xz: float | jax.Array | None = None,
        Z_t: float | jax.Array | None = None,
        Z_c: float | jax.Array | None = None,
        S_23: float | jax.Array | None = None,
        S_13: float | jax.Array | None = None,
        alpha_hashin: float | jax.Array = 1.0,
        eta_visc: float | jax.Array = 0.0,
        dt: float | jax.Array = 1.0,
        residual_stiffness: float | jax.Array = 1e-4,
        smooth_eps: float | jax.Array = 1e-3,
        angle_deg: float | jax.Array = 0.0,
        dim: int = 2,
        formulation: Literal["plane_stress", "3d"] | None = None,
    ) -> None:
        if dim not in (2, 3):
            raise ValueError(f"CompositeContinuumDamage supports dim=2 or dim=3, got {dim}.")
        expected_form = "plane_stress" if dim == 2 else "3d"
        if formulation is None:
            formulation = expected_form
        if formulation != expected_form:
            raise ValueError(
                f"CompositeContinuumDamage for dim={dim} requires formulation='{expected_form}', "
                f"got '{formulation}'."
            )

        self.dim = int(dim)
        self.n_components = int(dim)
        self.formulation = formulation

        ex = jnp.asarray(E_x, dtype=jnp.float64)
        ey = jnp.asarray(E_y, dtype=jnp.float64)
        nxy = jnp.asarray(nu_xy, dtype=jnp.float64)
        gxy = jnp.asarray(G_xy, dtype=jnp.float64)
        xt = jnp.asarray(X_t, dtype=jnp.float64)
        xc = jnp.asarray(X_c, dtype=jnp.float64)
        yt = jnp.asarray(Y_t, dtype=jnp.float64)
        yc = jnp.asarray(Y_c, dtype=jnp.float64)
        s12 = jnp.asarray(S_12, dtype=jnp.float64)

        params: dict[str, jax.Array] = {
            "E_x": ex,
            "E_y": ey,
            "nu_xy": nxy,
            "G_xy": gxy,
            "X_t": xt,
            "X_c": xc,
            "Y_t": yt,
            "Y_c": yc,
            "S_12": s12,
            "G_f1t": jnp.asarray(G_f1t, dtype=jnp.float64),
            "G_f1c": jnp.asarray(G_f1c, dtype=jnp.float64),
            "G_f2t": jnp.asarray(G_f2t, dtype=jnp.float64),
            "G_f2c": jnp.asarray(G_f2c, dtype=jnp.float64),
            "l_char": jnp.asarray(l_char, dtype=jnp.float64),
            "alpha_hashin": jnp.asarray(alpha_hashin, dtype=jnp.float64),
            "eta_visc": jnp.asarray(eta_visc, dtype=jnp.float64),
            "dt": jnp.asarray(dt, dtype=jnp.float64),
            "residual_stiffness": jnp.asarray(residual_stiffness, dtype=jnp.float64),
            "smooth_eps": jnp.asarray(smooth_eps, dtype=jnp.float64),
            "angle_deg": jnp.asarray(angle_deg, dtype=jnp.float64),
        }

        if dim == 3:
            ez = ey if E_z is None else jnp.asarray(E_z, dtype=jnp.float64)
            nyz = nxy if nu_yz is None else jnp.asarray(nu_yz, dtype=jnp.float64)
            nxz = nxy if nu_xz is None else jnp.asarray(nu_xz, dtype=jnp.float64)
            gyz = (
                ey / (2.0 * (1.0 + nyz))
                if G_yz is None
                else jnp.asarray(G_yz, dtype=jnp.float64)
            )
            gxz = gxy if G_xz is None else jnp.asarray(G_xz, dtype=jnp.float64)
            zt = yt if Z_t is None else jnp.asarray(Z_t, dtype=jnp.float64)
            zc = yc if Z_c is None else jnp.asarray(Z_c, dtype=jnp.float64)
            s23 = s12 if S_23 is None else jnp.asarray(S_23, dtype=jnp.float64)
            s13 = s12 if S_13 is None else jnp.asarray(S_13, dtype=jnp.float64)
            params.update(
                {
                    "E_z": ez,
                    "nu_yz": nyz,
                    "nu_xz": nxz,
                    "G_yz": gyz,
                    "G_xz": gxz,
                    "Z_t": zt,
                    "Z_c": zc,
                    "S_23": s23,
                    "S_13": s13,
                }
            )

        if all(_is_concrete(v) and v.ndim == 0 for v in params.values()):
            for k in (
                "E_x",
                "E_y",
                "G_xy",
                "X_t",
                "X_c",
                "Y_t",
                "Y_c",
                "S_12",
                "G_f1t",
                "G_f1c",
                "G_f2t",
                "G_f2c",
                "l_char",
            ):
                if float(params[k]) <= 0.0:
                    raise ValueError(f"{k} must be strictly positive, got {float(params[k])}.")
            if not (0.0 < float(params["residual_stiffness"]) < 1.0):
                raise ValueError("residual_stiffness must be in (0, 1).")

        self._default_params = params

    def default_params(self) -> dict[str, jax.Array]:
        return dict(self._default_params)

    def param_element_axes(self, params: Any, n_elements: int, n_quad: int) -> Any:
        return _scalar_param_element_axes(params, n_elements)

    def init_state(self, n_elements: int, n_quad: int) -> dict[str, jax.Array]:
        ones = jnp.ones((n_elements, n_quad), dtype=jnp.float64)
        zeros = jnp.zeros((n_elements, n_quad), dtype=jnp.float64)
        return {
            "kappa_1t": ones,
            "kappa_1c": ones,
            "kappa_2t": ones,
            "kappa_2c": ones,
            "d_1t": zeros,
            "d_1c": zeros,
            "d_2t": zeros,
            "d_2c": zeros,
        }

    def sanitize_projected_state(
        self,
        state: Any,
        params: Any = None,
    ) -> dict[str, jax.Array] | None:
        """Enforce ``kappa_m >= 1``, ``d_m in [0, 1 - residual_stiffness]``, and softening consistency."""
        if state is None:
            return None
        p = self._default_params if params is None else params
        k_1t = jnp.maximum(jnp.asarray(state["kappa_1t"], dtype=jnp.float64), 1.0)
        k_1c = jnp.maximum(jnp.asarray(state["kappa_1c"], dtype=jnp.float64), 1.0)
        k_2t = jnp.maximum(jnp.asarray(state["kappa_2t"], dtype=jnp.float64), 1.0)
        k_2c = jnp.maximum(jnp.asarray(state["kappa_2c"], dtype=jnp.float64), 1.0)

        n_elem, n_quad = int(k_1t.shape[0]), int(k_1t.shape[1])
        defs = self._default_params
        ex = _safe_broadcast_param_field(p, defs, "E_x", n_elem, n_quad)
        ey = _safe_broadcast_param_field(p, defs, "E_y", n_elem, n_quad)
        xt = _safe_broadcast_param_field(p, defs, "X_t", n_elem, n_quad)
        xc = _safe_broadcast_param_field(p, defs, "X_c", n_elem, n_quad)
        yt = _safe_broadcast_param_field(p, defs, "Y_t", n_elem, n_quad)
        yc = _safe_broadcast_param_field(p, defs, "Y_c", n_elem, n_quad)
        gf1t = _safe_broadcast_param_field(p, defs, "G_f1t", n_elem, n_quad)
        gf1c = _safe_broadcast_param_field(p, defs, "G_f1c", n_elem, n_quad)
        gf2t = _safe_broadcast_param_field(p, defs, "G_f2t", n_elem, n_quad)
        gf2c = _safe_broadcast_param_field(p, defs, "G_f2c", n_elem, n_quad)
        l_ch = _safe_broadcast_param_field(p, defs, "l_char", n_elem, n_quad)
        eta = _safe_broadcast_param_field(p, defs, "eta_visc", n_elem, n_quad)
        res_stiff = _safe_broadcast_param_field(p, defs, "residual_stiffness", n_elem, n_quad)
        max_dmg = 1.0 - res_stiff

        d1t_inv = self._exp_mode_damage(k_1t, ex, xt, gf1t, l_ch, max_dmg)
        d1c_inv = self._exp_mode_damage(k_1c, ex, xc, gf1c, l_ch, max_dmg)
        d2t_inv = self._exp_mode_damage(k_2t, ey, yt, gf2t, l_ch, max_dmg)
        d2c_inv = self._exp_mode_damage(k_2c, ey, yc, gf2c, l_ch, max_dmg)

        def _clean_mode_d(d_key: str, d_inv_m: jax.Array) -> jax.Array:
            d_c = jnp.clip(jnp.asarray(state[d_key], dtype=jnp.float64), 0.0, max_dmg)
            return jnp.where(
                eta > 0.0,
                d_c,
                jnp.clip(jnp.maximum(d_c, d_inv_m), 0.0, max_dmg),
            )

        return {
            "kappa_1t": k_1t,
            "kappa_1c": k_1c,
            "kappa_2t": k_2t,
            "kappa_2c": k_2c,
            "d_1t": _clean_mode_d("d_1t", d1t_inv),
            "d_1c": _clean_mode_d("d_1c", d1c_inv),
            "d_2t": _clean_mode_d("d_2t", d2t_inv),
            "d_2c": _clean_mode_d("d_2c", d2c_inv),
        }

    @staticmethod
    def _exp_mode_damage(
        kappa: jax.Array,
        E_m: jax.Array,
        X_m: jax.Array,
        G_fm: jax.Array,
        l_char: jax.Array,
        max_dmg: jax.Array,
    ) -> jax.Array:
        """Fracture-energy regularized exponential crack-band damage ``d(kappa)`` for ``kappa >= 1``."""
        g_el = 0.5 * (X_m * X_m) / E_m
        g_frac = G_fm / l_char
        denom_energy = jnp.maximum(g_frac - g_el, 0.25 * g_frac)
        gamma_m = (2.0 * g_el) / denom_energy
        exp_term = jnp.exp(jnp.clip(-gamma_m * (kappa - 1.0), -80.0, 0.0))
        d_raw = 1.0 - exp_term / jnp.maximum(kappa, 1.0)
        return jnp.clip(d_raw, 0.0, max_dmg)

    def _damaged_stress_from_mode_damages(
        self,
        eps_mat: jax.Array,
        sig_eff_mat: jax.Array,
        R_k: jax.Array,
        p: dict[str, jax.Array],
        d_1t: jax.Array,
        d_1c: jax.Array,
        d_2t: jax.Array,
        d_2c: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Compute ``(sig_glob_k, eps_glob_k, d1, d2, d6)`` from mode damage variables."""
        n_elem, n_quad = eps_mat.shape[0], eps_mat.shape[1]
        ex = _broadcast_field(p["E_x"], n_elem, n_quad)
        ey = _broadcast_field(p["E_y"], n_elem, n_quad)
        nxy = _broadcast_field(p["nu_xy"], n_elem, n_quad)
        gxy = _broadcast_field(p["G_xy"], n_elem, n_quad)
        res_stiff = _broadcast_field(p["residual_stiffness"], n_elem, n_quad)
        sm_eps = _broadcast_field(p["smooth_eps"], n_elem, n_quad)
        max_dmg = 1.0 - res_stiff

        w1_t = _smooth_tension_weight(sig_eff_mat[..., 0], sm_eps)
        sig_trans = (
            sig_eff_mat[..., 1]
            if self.dim == 2
            else (sig_eff_mat[..., 1] + sig_eff_mat[..., 2])
        )
        w2_t = _smooth_tension_weight(sig_trans, sm_eps)

        d1 = jnp.clip(w1_t * d_1t + (1.0 - w1_t) * d_1c, 0.0, max_dmg)
        d2 = jnp.clip(w2_t * d_2t + (1.0 - w2_t) * d_2c, 0.0, max_dmg)
        d6 = jnp.clip(
            1.0 - (1.0 - d_1t) * (1.0 - d_1c) * (1.0 - d_2t) * (1.0 - d_2c),
            0.0,
            max_dmg,
        )

        if self.dim == 2:
            nu_yx = nxy * (ey / ex)
            w1 = 1.0 - d1
            w2 = 1.0 - d2
            w6 = 1.0 - d6
            denom = 1.0 - w1 * w2 * nxy * nu_yx
            c11 = w1 * ex / denom
            c22 = w2 * ey / denom
            c12 = w1 * w2 * nxy * ey / denom
            z = jnp.zeros_like(ex)
            C_d = jnp.stack(
                [
                    jnp.stack([c11, c12, z], axis=-1),
                    jnp.stack([c12, c22, z], axis=-1),
                    jnp.stack([z, z, 2.0 * w6 * gxy], axis=-1),
                ],
                axis=-2,
            )
            sig_mat = jnp.einsum("eqij,eqj->eqi", C_d, eps_mat)
            sig_glob = jnp.einsum("eqij,eqj->eqi", R_k, sig_mat)
            eps_glob = jnp.einsum("eqij,eqj->eqi", R_k, eps_mat)
            return sig_glob, eps_glob, d1, d2, d6

        ez = _broadcast_field(p["E_z"], n_elem, n_quad)
        nyz = _broadcast_field(p["nu_yz"], n_elem, n_quad)
        nxz = _broadcast_field(p["nu_xz"], n_elem, n_quad)
        gyz = _broadcast_field(p["G_yz"], n_elem, n_quad)
        gxz = _broadcast_field(p["G_xz"], n_elem, n_quad)

        w1 = 1.0 - d1
        w2 = 1.0 - d2
        w6 = 1.0 - d6
        # Degraded 3x3 normal compliance remains strictly SPD since diagonals >= undamaged diagonals.
        s0 = jnp.stack([1.0 / (w1 * ex), -nxy / ex, -nxz / ex], axis=-1)
        s1 = jnp.stack([-nxy / ex, 1.0 / (w2 * ey), -nyz / ey], axis=-1)
        s2 = jnp.stack([-nxz / ex, -nyz / ey, 1.0 / (w2 * ez)], axis=-1)
        D_norm = _inv_3x3(jnp.stack([s0, s1, s2], axis=-2))

        C_d = jnp.zeros((n_elem, n_quad, 6, 6), dtype=jnp.float64)
        C_d = C_d.at[..., :3, :3].set(D_norm)
        C_d = C_d.at[..., 3, 3].set(2.0 * w6 * gxy)
        C_d = C_d.at[..., 4, 4].set(2.0 * w6 * gyz)
        C_d = C_d.at[..., 5, 5].set(2.0 * w6 * gxz)

        sig_mat = jnp.einsum("eqij,eqj->eqi", C_d, eps_mat)
        sig_glob = jnp.einsum("eqij,eqj->eqi", R_k, sig_mat)
        eps_glob = jnp.einsum("eqij,eqj->eqi", R_k, eps_mat)
        return sig_glob, eps_glob, d1, d2, d6

    def _kinematics_and_effective_stress(
        self, grad_u_q: jax.Array, p: dict[str, jax.Array]
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        n_elem, n_quad = grad_u_q.shape[0], grad_u_q.shape[1]
        ex = _broadcast_field(p["E_x"], n_elem, n_quad)
        ey = _broadcast_field(p["E_y"], n_elem, n_quad)
        nxy = _broadcast_field(p["nu_xy"], n_elem, n_quad)
        gxy = _broadcast_field(p["G_xy"], n_elem, n_quad)
        ang = _broadcast_field(p["angle_deg"], n_elem, n_quad)

        if self.dim == 2:
            C0 = _build_material_kelvin3_C(ex, ey, nxy, gxy)
            R_k = _kelvin3_rotation_z(ang)
            eps_glob = _strain_to_kelvin3(grad_u_q)
        else:
            ez = _broadcast_field(p["E_z"], n_elem, n_quad)
            nyz = _broadcast_field(p["nu_yz"], n_elem, n_quad)
            nxz = _broadcast_field(p["nu_xz"], n_elem, n_quad)
            gyz = _broadcast_field(p["G_yz"], n_elem, n_quad)
            gxz = _broadcast_field(p["G_xz"], n_elem, n_quad)
            C0 = _build_material_kelvin6_C(ex, ey, ez, nxy, nyz, nxz, gxy, gyz, gxz)
            R_k = _kelvin6_rotation_z(ang)
            eps_glob = _strain_to_kelvin6(grad_u_q, 3)

        eps_mat = jnp.einsum("eqji,eqj->eqi", R_k, eps_glob)
        sig_eff_mat = jnp.einsum("eqij,eqj->eqi", C0, eps_mat)
        return eps_mat, sig_eff_mat, R_k

    def _update(
        self, grad_u_q: jax.Array, state_old: Any, params: Any
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        p = self._default_params if params is None else params
        n_elem, n_quad = grad_u_q.shape[0], grad_u_q.shape[1]
        st = self.init_state(n_elem, n_quad) if state_old is None else state_old

        eps_mat, sig_eff, R_k = self._kinematics_and_effective_stress(grad_u_q, p)

        ex = _broadcast_field(p["E_x"], n_elem, n_quad)
        ey = _broadcast_field(p["E_y"], n_elem, n_quad)
        xt = _broadcast_field(p["X_t"], n_elem, n_quad)
        xc = _broadcast_field(p["X_c"], n_elem, n_quad)
        yt = _broadcast_field(p["Y_t"], n_elem, n_quad)
        yc = _broadcast_field(p["Y_c"], n_elem, n_quad)
        s12 = _broadcast_field(p["S_12"], n_elem, n_quad)
        gf1t = _broadcast_field(p["G_f1t"], n_elem, n_quad)
        gf1c = _broadcast_field(p["G_f1c"], n_elem, n_quad)
        gf2t = _broadcast_field(p["G_f2t"], n_elem, n_quad)
        gf2c = _broadcast_field(p["G_f2c"], n_elem, n_quad)
        l_ch = _broadcast_field(p["l_char"], n_elem, n_quad)
        alpha_h = _broadcast_field(p["alpha_hashin"], n_elem, n_quad)
        eta = _broadcast_field(p["eta_visc"], n_elem, n_quad)
        dt = _broadcast_field(p["dt"], n_elem, n_quad)
        res_stiff = _broadcast_field(p["residual_stiffness"], n_elem, n_quad)
        sm_eps = _broadcast_field(p["smooth_eps"], n_elem, n_quad)
        max_dmg = 1.0 - res_stiff

        reg_r = 1e-8
        s11 = sig_eff[..., 0]
        s11_pos = _smooth_pos(s11, sm_eps)
        s11_neg = _smooth_pos(-s11, sm_eps)

        if self.dim == 2:
            s22 = sig_eff[..., 1]
            tau12 = _INV_SQRT2 * sig_eff[..., 2]
            s2_pos = _smooth_pos(s22, sm_eps)
            s2_neg = _smooth_pos(-s22, sm_eps)
            sh_1 = (tau12 / s12) ** 2
            sh_2 = (tau12 / s12) ** 2
        else:
            s23_sum = sig_eff[..., 1] + sig_eff[..., 2]
            tau12 = _INV_SQRT2 * sig_eff[..., 3]
            tau23 = _INV_SQRT2 * sig_eff[..., 4]
            tau13 = _INV_SQRT2 * sig_eff[..., 5]
            s23_lim = _broadcast_field(p["S_23"], n_elem, n_quad)
            s13_lim = _broadcast_field(p["S_13"], n_elem, n_quad)
            s2_pos = _smooth_pos(s23_sum, sm_eps)
            s2_neg = _smooth_pos(-s23_sum, sm_eps)
            sh_1 = (tau12 / s12) ** 2 + (tau13 / s13_lim) ** 2
            sh_2 = (tau23 / s23_lim) ** 2 + sh_1

        r_1t = jnp.sqrt((s11_pos / xt) ** 2 + alpha_h * sh_1 + reg_r * reg_r) - reg_r
        r_1c = s11_neg / xc
        r_2t = jnp.sqrt((s2_pos / yt) ** 2 + sh_2 + reg_r * reg_r) - reg_r
        r_2c = jnp.sqrt((s2_neg / yc) ** 2 + sh_2 + reg_r * reg_r) - reg_r

        k_1t = jnp.maximum(st["kappa_1t"], jnp.maximum(1.0, r_1t))
        k_1c = jnp.maximum(st["kappa_1c"], jnp.maximum(1.0, r_1c))
        k_2t = jnp.maximum(st["kappa_2t"], jnp.maximum(1.0, r_2t))
        k_2c = jnp.maximum(st["kappa_2c"], jnp.maximum(1.0, r_2c))

        d1t_inv = self._exp_mode_damage(k_1t, ex, xt, gf1t, l_ch, max_dmg)
        d1c_inv = self._exp_mode_damage(k_1c, ex, xc, gf1c, l_ch, max_dmg)
        d2t_inv = self._exp_mode_damage(k_2t, ey, yt, gf2t, l_ch, max_dmg)
        d2c_inv = self._exp_mode_damage(k_2c, ey, yc, gf2c, l_ch, max_dmg)

        def _visc_blend(d_old_m, d_inv_m):
            d_visc = (eta * d_old_m + dt * d_inv_m) / (eta + dt)
            return jnp.clip(jnp.maximum(d_old_m, jnp.where(eta > 0.0, d_visc, d_inv_m)), 0.0, max_dmg)

        d_1t = _visc_blend(st["d_1t"], d1t_inv)
        d_1c = _visc_blend(st["d_1c"], d1c_inv)
        d_2t = _visc_blend(st["d_2t"], d2t_inv)
        d_2c = _visc_blend(st["d_2c"], d2c_inv)

        sig_glob_k, _, _, _, _ = self._damaged_stress_from_mode_damages(
            eps_mat, sig_eff, R_k, p, d_1t, d_1c, d_2t, d_2c
        )
        sig_dd = _kelvin3_to_tensor(sig_glob_k) if self.dim == 2 else _kelvin6_to_tensor(sig_glob_k, 3)

        state_new = {
            "kappa_1t": k_1t,
            "kappa_1c": k_1c,
            "kappa_2t": k_2t,
            "kappa_2c": k_2c,
            "d_1t": d_1t,
            "d_1c": d_1c,
            "d_2t": d_2t,
            "d_2c": d_2c,
        }
        return sig_dd, state_new

    def _post_commit_fields(
        self, grad_u_q: jax.Array, state: Any, params: Any
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        p = self._default_params if params is None else params
        st = state if state is not None else self._update(grad_u_q, None, p)[1]
        eps_mat, sig_eff, R_k = self._kinematics_and_effective_stress(grad_u_q, p)
        return self._damaged_stress_from_mode_damages(
            eps_mat, sig_eff, R_k, p, st["d_1t"], st["d_1c"], st["d_2t"], st["d_2c"]
        )

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[None, jax.Array]:
        sig_dd, _ = self._update(grad_u_q, None, params)
        return None, sig_dd

    def constitutive_update(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        state_old: Any,
        params: Any,
    ) -> tuple[None, jax.Array, dict[str, jax.Array]]:
        sig_dd, state_new = self._update(grad_u_q, state_old, params)
        return None, sig_dd, state_new

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        def _strain(u_q, grad_u_q, x_q, params):
            return _sym_strain(grad_u_q)

        def _stress_sf(u_q, grad_u_q, x_q, state, params):
            sig_k, _, _, _, _ = self._post_commit_fields(grad_u_q, state, params)
            return _kelvin3_to_tensor(sig_k) if self.dim == 2 else _kelvin6_to_tensor(sig_k, 3)

        def _vm_sf(u_q, grad_u_q, x_q, state, params):
            sig_k, _, _, _, _ = self._post_commit_fields(grad_u_q, state, params)
            return _von_mises_from_kelvin3(sig_k) if self.dim == 2 else _von_mises_from_kelvin6(sig_k)

        def _dfib_sf(u_q, grad_u_q, x_q, state, params):
            _, _, d1, _, _ = self._post_commit_fields(grad_u_q, state, params)
            return d1

        def _dmat_sf(u_q, grad_u_q, x_q, state, params):
            _, _, _, d2, _ = self._post_commit_fields(grad_u_q, state, params)
            return d2

        def _dsh_sf(u_q, grad_u_q, x_q, state, params):
            _, _, _, _, d6 = self._post_commit_fields(grad_u_q, state, params)
            return d6

        def _energy_sf(u_q, grad_u_q, x_q, state, params):
            sig_k, eps_k, _, _, _ = self._post_commit_fields(grad_u_q, state, params)
            return 0.5 * jnp.sum(sig_k * eps_k, axis=-1)

        return {
            "strain": DerivedQuantitySpec(
                name="strain",
                evaluator=_strain,
                description="Infinitesimal symmetric strain tensor.",
            ),
            "stress": DerivedQuantitySpec(
                name="stress",
                evaluator=lambda u, g, x, p: _stress_sf(u, g, x, None, p),
                stateful_evaluator=_stress_sf,
                description="Damaged orthotropic Cauchy stress tensor.",
            ),
            "von_mises": DerivedQuantitySpec(
                name="von_mises",
                evaluator=lambda u, g, x, p: _vm_sf(u, g, x, None, p),
                stateful_evaluator=_vm_sf,
                description="Von Mises equivalent stress.",
            ),
            "fiber_damage": DerivedQuantitySpec(
                name="fiber_damage",
                evaluator=lambda u, g, x, p: _dfib_sf(u, g, x, None, p),
                stateful_evaluator=_dfib_sf,
                description="Active longitudinal fiber damage variable d_1.",
            ),
            "matrix_damage": DerivedQuantitySpec(
                name="matrix_damage",
                evaluator=lambda u, g, x, p: _dmat_sf(u, g, x, None, p),
                stateful_evaluator=_dmat_sf,
                description="Active transverse matrix damage variable d_2.",
            ),
            "shear_damage": DerivedQuantitySpec(
                name="shear_damage",
                evaluator=lambda u, g, x, p: _dsh_sf(u, g, x, None, p),
                stateful_evaluator=_dsh_sf,
                description="Active Matzenmiller-Lubliner-Taylor shear damage variable d_6.",
            ),
            "strain_energy_density": DerivedQuantitySpec(
                name="strain_energy_density",
                evaluator=lambda u, g, x, p: _energy_sf(u, g, x, None, p),
                stateful_evaluator=_energy_sf,
                description="Damaged elastic free energy density 0.5 * sigma : eps.",
            ),
        }


# ---------------------------------------------------------------------------
# 3. IsotropicContinuumDamage (Simo & Ju 1987 Scalar Continuum Damage)
# ---------------------------------------------------------------------------


class IsotropicContinuumDamage(PhysicsModel):
    """Simo & Ju (1987) isotropic energy-norm scalar continuum damage model.

    Tracks the irreversible energy-norm history threshold ``kappa = max(kappa_old, tau)``
    where ``tau = sqrt(2 * psi_0(eps))``, supporting ``softening="exponential"`` and
    ``softening="linear"`` plus optional Duvaut-Lions viscosity ``eta_visc``.
    Sets ``is_symmetric = False`` so softening tangents route cleanly to GMRES and
    transpose IFT AD on arbitrary mesh sizes.
    """

    is_linear: bool = False
    is_symmetric: bool = False
    is_stateful: bool = True

    def __init__(
        self,
        *,
        E: float | jax.Array,
        nu: float | jax.Array,
        kappa_0: float | jax.Array,
        softening: Literal["exponential", "linear"] = "exponential",
        B_soft: float | jax.Array = 1.0,
        A_soft: float | jax.Array = 1.0,
        kappa_f: float | jax.Array | None = None,
        eta_visc: float | jax.Array = 0.0,
        dt: float | jax.Array = 1.0,
        residual_stiffness: float | jax.Array = 1e-4,
        dim: int = 2,
        formulation: Literal["plane_strain", "plane_stress", "3d"] | None = None,
    ) -> None:
        if dim not in (2, 3):
            raise ValueError(f"IsotropicContinuumDamage supports dim=2 or dim=3, got {dim}.")
        if formulation is None:
            formulation = "plane_strain" if dim == 2 else "3d"
        valid_forms = ("plane_strain", "plane_stress") if dim == 2 else ("3d",)
        if formulation not in valid_forms:
            raise ValueError(
                f"Invalid formulation '{formulation}' for dim={dim}; expected one of {valid_forms}."
            )
        if softening not in ("exponential", "linear"):
            raise ValueError(
                f"softening must be 'exponential' or 'linear', got {softening!r}."
            )

        self.dim = int(dim)
        self.n_components = int(dim)
        self.formulation = formulation
        self.softening = softening

        k0 = jnp.asarray(kappa_0, dtype=jnp.float64)
        kf = (4.0 * k0) if kappa_f is None else jnp.asarray(kappa_f, dtype=jnp.float64)

        params = {
            "E": jnp.asarray(E, dtype=jnp.float64),
            "nu": jnp.asarray(nu, dtype=jnp.float64),
            "kappa_0": k0,
            "B_soft": jnp.asarray(B_soft, dtype=jnp.float64),
            "A_soft": jnp.asarray(A_soft, dtype=jnp.float64),
            "kappa_f": kf,
            "eta_visc": jnp.asarray(eta_visc, dtype=jnp.float64),
            "dt": jnp.asarray(dt, dtype=jnp.float64),
            "residual_stiffness": jnp.asarray(residual_stiffness, dtype=jnp.float64),
        }

        if all(_is_concrete(v) and v.ndim == 0 for v in params.values()):
            if float(params["E"]) <= 0.0 or float(params["kappa_0"]) <= 0.0:
                raise ValueError("E and kappa_0 must be strictly positive.")
            nu_max = 1.0 if formulation == "plane_stress" else 0.5
            if not (-1.0 < float(params["nu"]) < nu_max):
                raise ValueError(f"nu must be in (-1, {nu_max}).")
            if softening == "linear" and float(params["kappa_f"]) <= float(params["kappa_0"]):
                raise ValueError("Linear softening requires kappa_f > kappa_0.")
            if not (0.0 < float(params["residual_stiffness"]) < 1.0):
                raise ValueError("residual_stiffness must be in (0, 1).")

        self._default_params = params

    @classmethod
    def from_strength(
        cls,
        *,
        E: float | jax.Array,
        nu: float | jax.Array,
        sigma_0: float | jax.Array,
        **kwargs: Any,
    ) -> IsotropicContinuumDamage:
        """Construct from uniaxial tensile damage initiation stress ``sigma_0`` (``kappa_0 = sigma_0 / sqrt(E)``)."""
        E_arr = jnp.asarray(E, dtype=jnp.float64)
        s0_arr = jnp.asarray(sigma_0, dtype=jnp.float64)
        return cls(E=E_arr, nu=nu, kappa_0=s0_arr / jnp.sqrt(E_arr), **kwargs)

    def default_params(self) -> dict[str, jax.Array]:
        return dict(self._default_params)

    def param_element_axes(self, params: Any, n_elements: int, n_quad: int) -> Any:
        return _scalar_param_element_axes(params, n_elements)

    def init_state(self, n_elements: int, n_quad: int) -> dict[str, jax.Array]:
        k0 = _broadcast_field(self._default_params["kappa_0"], n_elements, n_quad)
        return {
            "kappa": k0,
            "d": jnp.zeros((n_elements, n_quad), dtype=jnp.float64),
        }

    def sanitize_projected_state(
        self,
        state: Any,
        params: Any = None,
    ) -> dict[str, jax.Array] | None:
        """Enforce ``kappa >= kappa_0``, ``d in [0, 1 - residual_stiffness]``, and softening consistency."""
        if state is None:
            return None
        p = self._default_params if params is None else params
        kappa_raw = jnp.asarray(state["kappa"], dtype=jnp.float64)
        d_raw = jnp.asarray(state["d"], dtype=jnp.float64)
        n_elem, n_quad = int(kappa_raw.shape[0]), int(kappa_raw.shape[1])

        defs = self._default_params
        k0 = _safe_broadcast_param_field(p, defs, "kappa_0", n_elem, n_quad)
        eta = _safe_broadcast_param_field(p, defs, "eta_visc", n_elem, n_quad)
        res_stiff = _safe_broadcast_param_field(p, defs, "residual_stiffness", n_elem, n_quad)
        max_dmg = 1.0 - res_stiff

        kappa = jnp.maximum(kappa_raw, k0)
        if self.softening == "exponential":
            A_s = _safe_broadcast_param_field(p, defs, "A_soft", n_elem, n_quad)
            B_s = _safe_broadcast_param_field(p, defs, "B_soft", n_elem, n_quad)
            exp_t = jnp.exp(jnp.clip(-B_s * (kappa - k0), -80.0, 0.0))
            d_inv = 1.0 - (k0 / kappa) * (1.0 - A_s + A_s * exp_t)
        else:
            kf = _safe_broadcast_param_field(p, defs, "kappa_f", n_elem, n_quad)
            denom = jnp.maximum(kf - k0, 1e-15)
            d_lin = (kf * (kappa - k0)) / (kappa * denom)
            d_inv = jnp.where(kappa >= kf, 1.0, d_lin)

        d_inv = jnp.clip(d_inv, 0.0, max_dmg)
        d_clip = jnp.clip(d_raw, 0.0, max_dmg)
        d = jnp.where(
            eta > 0.0,
            d_clip,
            jnp.clip(jnp.maximum(d_clip, d_inv), 0.0, max_dmg),
        )
        return {
            "kappa": kappa,
            "d": d,
        }

    def _undamaged_stress_and_energy(
        self, grad_u_q: jax.Array, p: dict[str, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        n_elem, n_quad = grad_u_q.shape[0], grad_u_q.shape[1]
        E = _broadcast_field(p["E"], n_elem, n_quad)
        nu = _broadcast_field(p["nu"], n_elem, n_quad)
        C_v = _build_isotropic_voigt_C(E, nu, self.dim, self.formulation)
        eps_dd = _sym_strain(grad_u_q)
        eps_v = _strain_to_voigt(eps_dd, self.dim)
        sig0_v = jnp.einsum("eqij,eqj->eqi", C_v, eps_v)
        psi0 = 0.5 * jnp.sum(eps_v * sig0_v, axis=-1)
        sig0_dd = _voigt_stress_to_tensor(sig0_v, self.dim)
        return sig0_dd, psi0

    def _update(
        self, grad_u_q: jax.Array, state_old: Any, params: Any
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        p = self._default_params if params is None else params
        n_elem, n_quad = grad_u_q.shape[0], grad_u_q.shape[1]
        k0 = _broadcast_field(p["kappa_0"], n_elem, n_quad)
        if state_old is None:
            kappa_old = k0
            d_old = jnp.zeros((n_elem, n_quad), dtype=jnp.float64)
        else:
            kappa_old = jnp.maximum(state_old["kappa"], k0)
            d_old = state_old["d"]

        sig0_dd, psi0 = self._undamaged_stress_and_energy(grad_u_q, p)
        reg = 1e-14
        tau = jnp.sqrt(2.0 * psi0 + reg * reg) - reg
        kappa_new = jnp.maximum(kappa_old, jnp.maximum(k0, tau))

        res_stiff = _broadcast_field(p["residual_stiffness"], n_elem, n_quad)
        max_dmg = 1.0 - res_stiff

        if self.softening == "exponential":
            A_s = _broadcast_field(p["A_soft"], n_elem, n_quad)
            B_s = _broadcast_field(p["B_soft"], n_elem, n_quad)
            exp_t = jnp.exp(jnp.clip(-B_s * (kappa_new - k0), -80.0, 0.0))
            d_inv = 1.0 - (k0 / kappa_new) * (1.0 - A_s + A_s * exp_t)
        else:
            kf = _broadcast_field(p["kappa_f"], n_elem, n_quad)
            denom = jnp.maximum(kf - k0, 1e-15)
            d_lin = (kf * (kappa_new - k0)) / (kappa_new * denom)
            d_inv = jnp.where(kappa_new >= kf, 1.0, d_lin)

        d_inv = jnp.clip(d_inv, 0.0, max_dmg)
        eta = _broadcast_field(p["eta_visc"], n_elem, n_quad)
        dt = _broadcast_field(p["dt"], n_elem, n_quad)
        d_visc = (eta * d_old + dt * d_inv) / (eta + dt)
        d_new = jnp.clip(
            jnp.maximum(d_old, jnp.where(eta > 0.0, d_visc, d_inv)),
            0.0,
            max_dmg,
        )

        sig_dd = (1.0 - d_new)[..., None, None] * sig0_dd
        return sig_dd, {"kappa": kappa_new, "d": d_new}

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[None, jax.Array]:
        sig_dd, _ = self._update(grad_u_q, None, params)
        return None, sig_dd

    def constitutive_update(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        state_old: Any,
        params: Any,
    ) -> tuple[None, jax.Array, dict[str, jax.Array]]:
        sig_dd, state_new = self._update(grad_u_q, state_old, params)
        return None, sig_dd, state_new

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        def _strain(u_q, grad_u_q, x_q, params):
            return _sym_strain(grad_u_q)

        def _post_d_and_sig0(grad_u_q, state, params):
            p = self._default_params if params is None else params
            sig0_dd, psi0 = self._undamaged_stress_and_energy(grad_u_q, p)
            if state is None:
                _, st_1 = self._update(grad_u_q, None, p)
                d_val = st_1["d"]
            else:
                d_val = state["d"]
            return d_val, sig0_dd, psi0

        def _stress_sf(u_q, grad_u_q, x_q, state, params):
            d_val, sig0_dd, _ = _post_d_and_sig0(grad_u_q, state, params)
            return (1.0 - d_val)[..., None, None] * sig0_dd

        def _vm_sf(u_q, grad_u_q, x_q, state, params):
            sig = _stress_sf(u_q, grad_u_q, x_q, state, params)
            return _von_mises_tensor(sig, self.dim)

        def _dmg_sf(u_q, grad_u_q, x_q, state, params):
            d_val, _, _ = _post_d_and_sig0(grad_u_q, state, params)
            return d_val

        def _energy_sf(u_q, grad_u_q, x_q, state, params):
            d_val, _, psi0 = _post_d_and_sig0(grad_u_q, state, params)
            return (1.0 - d_val) * psi0

        return {
            "strain": DerivedQuantitySpec(
                name="strain",
                evaluator=_strain,
                description="Infinitesimal symmetric strain tensor.",
            ),
            "stress": DerivedQuantitySpec(
                name="stress",
                evaluator=lambda u, g, x, p: _stress_sf(u, g, x, None, p),
                stateful_evaluator=_stress_sf,
                description="Damaged Cauchy stress (1 - d) * C_0 : eps.",
            ),
            "von_mises": DerivedQuantitySpec(
                name="von_mises",
                evaluator=lambda u, g, x, p: _vm_sf(u, g, x, None, p),
                stateful_evaluator=_vm_sf,
                description="Von Mises equivalent stress.",
            ),
            "damage": DerivedQuantitySpec(
                name="damage",
                evaluator=lambda u, g, x, p: _dmg_sf(u, g, x, None, p),
                stateful_evaluator=_dmg_sf,
                description="Scalar isotropic damage variable d.",
            ),
            "strain_energy_density": DerivedQuantitySpec(
                name="strain_energy_density",
                evaluator=lambda u, g, x, p: _energy_sf(u, g, x, None, p),
                stateful_evaluator=_energy_sf,
                description="Damaged elastic free energy density (1 - d) * psi_0.",
            ),
        }
