"""Composite and polymer-matrix elastoplasticity models.

Provides:
- :class:`SunChenCompositePlasticity`: One-parameter 2D (Sun & Chen 1989) and
  transversely isotropic 3D (Weeks & Sun 1998) unidirectional PMC plasticity
  where fiber direction 1 remains strictly linear-elastic (``d_eps_p_11 == 0``)
  while matrix-dominated transverse and shear stresses undergo plastic flow.
- :class:`TsaiWuPlasticity`: Tension-compression asymmetric orthotropic composite
  and pressure-sensitive Raghava polymer plasticity with associative or
  non-dilatant plastic potential options.

All local return-mapping kernels use closed-form block inversions and fixed-count
``jax.lax.fori_loop`` scalar/2x2 Newton updates with zero ``.linalg.solve`` calls,
yielding exact ``vmap(jacfwd)`` consistent tangents and smooth parameter AD.
"""

from __future__ import annotations

from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from .base import DerivedQuantitySpec, PhysicsModel

_SQRT2 = float(np.sqrt(2.0))
_INV_SQRT2 = float(1.0 / np.sqrt(2.0))


def _is_concrete(x: Any) -> bool:
    return not isinstance(x, jax.core.Tracer)


def _safe_sqrt(x: jax.Array) -> jax.Array:
    """AD-safe square root with zero value and finite zero derivative at ``x <= 0``."""
    pos = x > 0.0
    safe_x = jnp.where(pos, x, 1.0)
    return jnp.where(pos, jnp.sqrt(safe_x), 0.0)


def _broadcast_field(val: Any, n_elem: int, n_quad: int) -> jax.Array:
    """Broadcast scalar ``()``, cell-wise ``(E,)``, or quad-wise ``(E, Q)`` parameter to ``(E, Q)``."""
    arr = jnp.asarray(val, dtype=jnp.float64)
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, (n_elem, n_quad))
    if arr.ndim == 1:
        return jnp.broadcast_to(arr[:, None], (n_elem, n_quad))
    if arr.ndim == 2:
        return jnp.broadcast_to(arr, (n_elem, n_quad))
    raise ValueError(
        f"Material parameter must be scalar (), per-element (E,), or per-quad (E, Q); got shape {arr.shape}."
    )


def _scalar_param_element_axes(params: Any, n_elements: int) -> Any:
    """Map per-element ``(E, ...)`` parameter leaves to axis ``0`` and scalar leaves to ``None``."""
    def _leaf_axis(leaf: Any) -> int | None:
        if not isinstance(leaf, (jax.Array, np.ndarray)):
            return None
        if leaf.ndim >= 1 and leaf.shape[0] == n_elements:
            return 0
        return None

    return jax.tree_util.tree_map(_leaf_axis, params)


def _inv_2x2(A: jax.Array) -> jax.Array:
    """Exact closed-form inverse of batched ``(..., 2, 2)`` matrices."""
    a00, a01 = A[..., 0, 0], A[..., 0, 1]
    a10, a11 = A[..., 1, 0], A[..., 1, 1]
    inv_det = 1.0 / (a00 * a11 - a01 * a10)
    row0 = jnp.stack([a11 * inv_det, -a01 * inv_det], axis=-1)
    row1 = jnp.stack([-a10 * inv_det, a00 * inv_det], axis=-1)
    return jnp.stack([row0, row1], axis=-2)


def _inv_3x3(A: jax.Array) -> jax.Array:
    """Exact closed-form adjugate inverse of batched ``(..., 3, 3)`` matrices."""
    a00, a01, a02 = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    a10, a11, a12 = A[..., 1, 0], A[..., 1, 1], A[..., 1, 2]
    a20, a21, a22 = A[..., 2, 0], A[..., 2, 1], A[..., 2, 2]

    c00 = a11 * a22 - a12 * a21
    c01 = -(a10 * a22 - a12 * a20)
    c02 = a10 * a21 - a11 * a20

    c10 = -(a01 * a22 - a02 * a21)
    c11 = a00 * a22 - a02 * a20
    c12 = -(a00 * a21 - a01 * a20)

    c20 = a01 * a12 - a02 * a11
    c21 = -(a00 * a12 - a02 * a10)
    c22 = a00 * a11 - a01 * a10

    inv_det = 1.0 / (a00 * c00 + a01 * c01 + a02 * c02)
    row0 = jnp.stack([c00 * inv_det, c10 * inv_det, c20 * inv_det], axis=-1)
    row1 = jnp.stack([c01 * inv_det, c11 * inv_det, c21 * inv_det], axis=-1)
    row2 = jnp.stack([c02 * inv_det, c12 * inv_det, c22 * inv_det], axis=-1)
    return jnp.stack([row0, row1, row2], axis=-2)


def _strain_to_kelvin3(grad_u_q: jax.Array) -> jax.Array:
    """Convert 2D ``grad_u_q`` ``(E, Q, 2, 2)`` to 3D Kelvin ``[e11, e22, sqrt2*e12]``."""
    eps = 0.5 * (grad_u_q + jnp.swapaxes(grad_u_q, -1, -2))
    return jnp.stack([eps[..., 0, 0], eps[..., 1, 1], _SQRT2 * eps[..., 0, 1]], axis=-1)


def _kelvin3_to_tensor(v3: jax.Array) -> jax.Array:
    """Convert 3D Kelvin ``(..., 3)`` to symmetric ``(..., 2, 2)`` tensor."""
    s11, s22 = v3[..., 0], v3[..., 1]
    s12 = _INV_SQRT2 * v3[..., 2]
    return jnp.stack(
        [jnp.stack([s11, s12], axis=-1), jnp.stack([s12, s22], axis=-1)],
        axis=-2,
    )


def _strain_to_kelvin6(grad_u_q: jax.Array, dim: int) -> jax.Array:
    """Convert ``grad_u_q`` ``(E, Q, D, D)`` to 6D Kelvin ``[e11, e22, e33, sqrt2*e12, sqrt2*e23, sqrt2*e13]``."""
    eps = 0.5 * (grad_u_q + jnp.swapaxes(grad_u_q, -1, -2))
    zeros = jnp.zeros(eps.shape[:-2], dtype=jnp.float64)
    if dim == 2:
        return jnp.stack(
            [eps[..., 0, 0], eps[..., 1, 1], zeros, _SQRT2 * eps[..., 0, 1], zeros, zeros],
            axis=-1,
        )
    return jnp.stack(
        [
            eps[..., 0, 0],
            eps[..., 1, 1],
            eps[..., 2, 2],
            _SQRT2 * eps[..., 0, 1],
            _SQRT2 * eps[..., 1, 2],
            _SQRT2 * eps[..., 0, 2],
        ],
        axis=-1,
    )


def _kelvin6_to_tensor(v6: jax.Array, dim: int) -> jax.Array:
    """Convert 6D Kelvin ``(..., 6)`` to symmetric ``(..., D, D)`` tensor."""
    if dim == 2:
        s11, s22 = v6[..., 0], v6[..., 1]
        s12 = _INV_SQRT2 * v6[..., 3]
        return jnp.stack(
            [jnp.stack([s11, s12], axis=-1), jnp.stack([s12, s22], axis=-1)],
            axis=-2,
        )
    s11, s22, s33 = v6[..., 0], v6[..., 1], v6[..., 2]
    s12 = _INV_SQRT2 * v6[..., 3]
    s23 = _INV_SQRT2 * v6[..., 4]
    s13 = _INV_SQRT2 * v6[..., 5]
    return jnp.stack(
        [
            jnp.stack([s11, s12, s13], axis=-1),
            jnp.stack([s12, s22, s23], axis=-1),
            jnp.stack([s13, s23, s33], axis=-1),
        ],
        axis=-2,
    )


def _kelvin3_rotation_z(angle_deg: jax.Array) -> jax.Array:
    """Orthogonal ``(..., 3, 3)`` Kelvin rotation mapping material -> global frame."""
    th = jnp.deg2rad(angle_deg)
    c = jnp.cos(th)
    s = jnp.sin(th)
    c2 = c * c
    s2 = s * s
    cs = c * s
    r2 = _SQRT2
    row0 = jnp.stack([c2, s2, -r2 * cs], axis=-1)
    row1 = jnp.stack([s2, c2, r2 * cs], axis=-1)
    row2 = jnp.stack([r2 * cs, -r2 * cs, c2 - s2], axis=-1)
    return jnp.stack([row0, row1, row2], axis=-2)


def _kelvin6_rotation_z(angle_deg: jax.Array) -> jax.Array:
    """Orthogonal ``(..., 6, 6)`` Kelvin rotation mapping material -> global frame."""
    th = jnp.deg2rad(angle_deg)
    c = jnp.cos(th)
    s = jnp.sin(th)
    c2 = c * c
    s2 = s * s
    cs = c * s
    r2 = _SQRT2
    z = jnp.zeros_like(c)
    o = jnp.ones_like(c)
    row0 = jnp.stack([c2, s2, z, -r2 * cs, z, z], axis=-1)
    row1 = jnp.stack([s2, c2, z, r2 * cs, z, z], axis=-1)
    row2 = jnp.stack([z, z, o, z, z, z], axis=-1)
    row3 = jnp.stack([r2 * cs, -r2 * cs, z, c2 - s2, z, z], axis=-1)
    row4 = jnp.stack([z, z, z, z, c, s], axis=-1)
    row5 = jnp.stack([z, z, z, z, -s, c], axis=-1)
    return jnp.stack([row0, row1, row2, row3, row4, row5], axis=-2)


def _build_material_kelvin3_C(
    E_x: jax.Array, E_y: jax.Array, nu_xy: jax.Array, G_xy: jax.Array
) -> jax.Array:
    """Build ``(..., 3, 3)`` plane-stress Kelvin stiffness in material coordinates."""
    nu_yx = nu_xy * (E_y / E_x)
    denom = 1.0 - nu_xy * nu_yx
    c11 = E_x / denom
    c22 = E_y / denom
    c12 = nu_xy * E_y / denom
    z = jnp.zeros_like(E_x)
    row0 = jnp.stack([c11, c12, z], axis=-1)
    row1 = jnp.stack([c12, c22, z], axis=-1)
    row2 = jnp.stack([z, z, 2.0 * G_xy], axis=-1)
    return jnp.stack([row0, row1, row2], axis=-2)


def _build_material_kelvin6_C(
    E_x: jax.Array,
    E_y: jax.Array,
    E_z: jax.Array,
    nu_xy: jax.Array,
    nu_yz: jax.Array,
    nu_xz: jax.Array,
    G_xy: jax.Array,
    G_yz: jax.Array,
    G_xz: jax.Array,
) -> jax.Array:
    """Build ``(..., 6, 6)`` 3D orthotropic Kelvin stiffness in material coordinates."""
    s0 = jnp.stack([1.0 / E_x, -nu_xy / E_x, -nu_xz / E_x], axis=-1)
    s1 = jnp.stack([-nu_xy / E_x, 1.0 / E_y, -nu_yz / E_y], axis=-1)
    s2 = jnp.stack([-nu_xz / E_x, -nu_yz / E_y, 1.0 / E_z], axis=-1)
    S_norm = jnp.stack([s0, s1, s2], axis=-2)
    D_norm = _inv_3x3(S_norm)

    C = jnp.zeros(E_x.shape + (6, 6), dtype=jnp.float64)
    C = C.at[..., :3, :3].set(D_norm)
    C = C.at[..., 3, 3].set(2.0 * G_xy)
    C = C.at[..., 4, 4].set(2.0 * G_yz)
    C = C.at[..., 5, 5].set(2.0 * G_xz)
    return C


def _von_mises_from_kelvin3(s3: jax.Array) -> jax.Array:
    s11, s22 = s3[..., 0], s3[..., 1]
    s12 = _INV_SQRT2 * s3[..., 2]
    vm2 = s11 * s11 - s11 * s22 + s22 * s22 + 3.0 * s12 * s12
    return _safe_sqrt(vm2)


def _von_mises_from_kelvin6(s6: jax.Array) -> jax.Array:
    s11, s22, s33 = s6[..., 0], s6[..., 1], s6[..., 2]
    s12 = _INV_SQRT2 * s6[..., 3]
    s23 = _INV_SQRT2 * s6[..., 4]
    s13 = _INV_SQRT2 * s6[..., 5]
    vm2 = 0.5 * ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2) + 3.0 * (
        s12 * s12 + s23 * s23 + s13 * s13
    )
    return _safe_sqrt(vm2)


def _hardening_stress_and_slope(
    epbar: jax.Array,
    sigma_y0: jax.Array,
    H_iso: jax.Array,
    sigma_inf: jax.Array,
    delta_voce: jax.Array,
    K_sc: jax.Array | None = None,
    m_sc: jax.Array | None = None,
    eps_0: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate isotropic linear + Voce + optional Sun-Chen power-law yield stress and slope."""
    ep = jnp.maximum(epbar, 0.0)
    exp_term = jnp.exp(-delta_voce * ep)
    sat = sigma_inf - sigma_y0
    sy = sigma_y0 + H_iso * ep + sat * (1.0 - exp_term)
    dsy = H_iso + sat * delta_voce * exp_term
    if K_sc is not None and m_sc is not None and eps_0 is not None:
        e_shift = jnp.maximum(ep + eps_0, 1e-15)
        e0_safe = jnp.maximum(eps_0, 1e-15)
        sy = sy + K_sc * (jnp.power(e_shift, m_sc) - jnp.power(e0_safe, m_sc))
        dsy = dsy + K_sc * m_sc * jnp.power(e_shift, m_sc - 1.0)
    return sy, dsy


# ---------------------------------------------------------------------------
# 1. Sun & Chen (1989) / Weeks & Sun (1998) Composite Plasticity
# ---------------------------------------------------------------------------


class SunChenCompositePlasticity(PhysicsModel):
    """Unidirectional PMC elastoplasticity (Sun & Chen 1989; Weeks & Sun 1998).

    Fiber axis 1 remains strictly linear-elastic (``dot(eps_p_11) == 0`` in ply
    material coordinates) while transverse and shear stresses flow plastically:

    - 2D plane stress (``dim=2``):
      ``f = sqrt(1.5 * (sigma_22^2 + 2 * a_66 * tau_12^2)) - sigma_y(epbar) <= 0``
    - 3D transversely isotropic (``dim=3``):
      ``f = sqrt(1.5 * [(sigma_22 - sigma_33)^2 + beta_22 * (sigma_22 + sigma_33)^2
                       + 2 * a_44 * tau_23^2 + 2 * a_66 * (tau_12^2 + tau_13^2)]) - sigma_y(epbar) <= 0``

    Supports linear + Voce hardening as well as Sun-Chen power-law hardening
    (via ``K_sc, m_sc, eps_0`` or :meth:`from_power_law`).
    """

    is_linear: bool = False
    is_symmetric: bool = True
    is_stateful: bool = True

    def __init__(
        self,
        *,
        E_x: float | jax.Array,
        E_y: float | jax.Array,
        nu_xy: float | jax.Array,
        G_xy: float | jax.Array,
        sigma_y0: float | jax.Array,
        E_z: float | jax.Array | None = None,
        nu_yz: float | jax.Array | None = None,
        nu_xz: float | jax.Array | None = None,
        G_yz: float | jax.Array | None = None,
        G_xz: float | jax.Array | None = None,
        a_66: float | jax.Array = 1.5,
        a_44: float | jax.Array = 1.5,
        beta_22: float | jax.Array = 0.0,
        H_iso: float | jax.Array = 0.0,
        sigma_inf: float | jax.Array | None = None,
        delta_voce: float | jax.Array = 0.0,
        K_sc: float | jax.Array = 0.0,
        m_sc: float | jax.Array = 0.5,
        eps_0: float | jax.Array = 1e-4,
        angle_deg: float | jax.Array = 0.0,
        dim: int = 2,
        formulation: Literal["plane_stress", "3d"] | None = None,
        return_map_iters: int = 14,
    ) -> None:
        if dim not in (2, 3):
            raise ValueError(f"SunChenCompositePlasticity supports dim=2 or dim=3, got {dim}.")
        expected_form = "plane_stress" if dim == 2 else "3d"
        if formulation is None:
            formulation = expected_form
        if formulation != expected_form:
            raise ValueError(
                f"SunChenCompositePlasticity for dim={dim} requires formulation='{expected_form}', "
                f"got '{formulation}'."
            )

        self.dim = int(dim)
        self.n_components = int(dim)
        self.formulation = formulation
        self._return_map_iters = int(return_map_iters)
        self._n_kelvin = 3 if dim == 2 else 6

        ex = jnp.asarray(E_x, dtype=jnp.float64)
        ey = jnp.asarray(E_y, dtype=jnp.float64)
        nxy = jnp.asarray(nu_xy, dtype=jnp.float64)
        gxy = jnp.asarray(G_xy, dtype=jnp.float64)
        sy0 = jnp.asarray(sigma_y0, dtype=jnp.float64)
        s_inf = sy0 if sigma_inf is None else jnp.asarray(sigma_inf, dtype=jnp.float64)

        params: dict[str, jax.Array] = {
            "E_x": ex,
            "E_y": ey,
            "nu_xy": nxy,
            "G_xy": gxy,
            "sigma_y0": sy0,
            "a_66": jnp.asarray(a_66, dtype=jnp.float64),
            "H_iso": jnp.asarray(H_iso, dtype=jnp.float64),
            "sigma_inf": s_inf,
            "delta_voce": jnp.asarray(delta_voce, dtype=jnp.float64),
            "K_sc": jnp.asarray(K_sc, dtype=jnp.float64),
            "m_sc": jnp.asarray(m_sc, dtype=jnp.float64),
            "eps_0": jnp.asarray(eps_0, dtype=jnp.float64),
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
            params.update(
                {
                    "E_z": ez,
                    "nu_yz": nyz,
                    "nu_xz": nxz,
                    "G_yz": gyz,
                    "G_xz": gxz,
                    "a_44": jnp.asarray(a_44, dtype=jnp.float64),
                    "beta_22": jnp.asarray(beta_22, dtype=jnp.float64),
                }
            )

        if all(_is_concrete(v) and v.ndim == 0 for v in params.values()):
            for k in ("E_x", "E_y", "G_xy", "sigma_y0", "a_66", "eps_0"):
                if float(params[k]) <= 0.0:
                    raise ValueError(f"{k} must be strictly positive, got {float(params[k])}.")
            if float(params["H_iso"]) < 0.0 or float(params["K_sc"]) < 0.0:
                raise ValueError("Hardening moduli H_iso and K_sc must be >= 0.")
            if dim == 2:
                if 1.0 - float(nxy) ** 2 * (float(ey) / float(ex)) <= 0.0:
                    raise ValueError("2D orthotropic constants violate positive-definiteness.")
            else:
                for k in ("E_z", "G_yz", "G_xz", "a_44"):
                    if float(params[k]) <= 0.0:
                        raise ValueError(f"{k} must be strictly positive, got {float(params[k])}.")
                if float(params["beta_22"]) < 0.0:
                    raise ValueError("beta_22 must be >= 0.")
                C3_chk = _build_material_kelvin6_C(
                    params["E_x"],
                    params["E_y"],
                    params["E_z"],
                    params["nu_xy"],
                    params["nu_yz"],
                    params["nu_xz"],
                    params["G_xy"],
                    params["G_yz"],
                    params["G_xz"],
                )
                if float(np.min(np.linalg.eigvalsh(np.asarray(C3_chk)))) <= 0.0:
                    raise ValueError("3D orthotropic stiffness matrix C is not positive definite.")

        self._default_params = params

    @classmethod
    def from_power_law(
        cls,
        *,
        E_x: float | jax.Array,
        E_y: float | jax.Array,
        nu_xy: float | jax.Array,
        G_xy: float | jax.Array,
        A_sc: float | jax.Array,
        n_sc: float | jax.Array,
        sigma_y0: float | jax.Array = 10.0,
        a_66: float | jax.Array = 1.5,
        angle_deg: float | jax.Array = 0.0,
        dim: int = 2,
        **kwargs: Any,
    ) -> SunChenCompositePlasticity:
        """Construct Sun-Chen power-law plasticity ``epbar + eps_0 = A_sc * sigma_eq^{n_sc}``."""
        A_arr = jnp.asarray(A_sc, dtype=jnp.float64)
        n_arr = jnp.asarray(n_sc, dtype=jnp.float64)
        sy0 = jnp.asarray(sigma_y0, dtype=jnp.float64)
        m_sc = 1.0 / n_arr
        K_sc = jnp.power(A_arr, -m_sc)
        eps_0 = A_arr * jnp.power(sy0, n_arr)
        return cls(
            E_x=E_x,
            E_y=E_y,
            nu_xy=nu_xy,
            G_xy=G_xy,
            sigma_y0=sy0,
            a_66=a_66,
            K_sc=K_sc,
            m_sc=m_sc,
            eps_0=eps_0,
            angle_deg=angle_deg,
            dim=dim,
            **kwargs,
        )

    def default_params(self) -> dict[str, jax.Array]:
        return dict(self._default_params)

    def param_element_axes(self, params: Any, n_elements: int, n_quad: int) -> Any:
        return _scalar_param_element_axes(params, n_elements)

    def init_state(self, n_elements: int, n_quad: int) -> dict[str, jax.Array]:
        return {
            "eps_p": jnp.zeros((n_elements, n_quad, self._n_kelvin), dtype=jnp.float64),
            "epbar": jnp.zeros((n_elements, n_quad), dtype=jnp.float64),
        }

    def sanitize_projected_state(
        self,
        state: Any,
        params: Any = None,
    ) -> dict[str, jax.Array] | None:
        """Enforce ``epbar >= 0`` and zero fiber-direction plastic strain in ply frame."""
        if state is None:
            return None
        eps_p = jnp.asarray(state["eps_p"], dtype=jnp.float64)
        epbar = jnp.maximum(jnp.asarray(state["epbar"], dtype=jnp.float64), 0.0)
        n_elem, n_quad = int(eps_p.shape[0]), int(eps_p.shape[1])

        p = self._default_params if params is None else params
        ang_src = p.get("angle_deg", self._default_params["angle_deg"]) if isinstance(p, dict) else self._default_params["angle_deg"]
        ang_arr = jnp.asarray(ang_src, dtype=jnp.float64)
        ang_eq: jax.Array | None = None
        if ang_arr.ndim == 0 or (ang_arr.ndim == 1 and ang_arr.shape[0] == n_elem) or (
            ang_arr.ndim == 2 and ang_arr.shape == (n_elem, n_quad)
        ):
            ang_eq = _broadcast_field(ang_arr, n_elem, n_quad)
        elif _is_concrete(ang_arr) and ang_arr.size > 0:
            ang_np = np.asarray(ang_arr, dtype=np.float64)
            if float(np.max(np.abs(ang_np - float(ang_np.flat[0])))) <= 1e-14:
                ang_eq = _broadcast_field(float(ang_np.flat[0]), n_elem, n_quad)

        if ang_eq is not None:
            R_k = (
                _kelvin3_rotation_z(ang_eq)
                if self.dim == 2
                else _kelvin6_rotation_z(ang_eq)
            )
            eps_p_mat = jnp.einsum("eqji,eqj->eqi", R_k, eps_p)
            eps_p_mat = eps_p_mat.at[..., 0].set(0.0)
            eps_p = jnp.einsum("eqij,eqj->eqi", R_k, eps_p_mat)

        return {
            "eps_p": eps_p,
            "epbar": epbar,
        }

    def _return_map_2d(
        self,
        grad_u_q: jax.Array,
        state_old: Any,
        p: dict[str, jax.Array],
    ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
        n_elem, n_quad = grad_u_q.shape[0], grad_u_q.shape[1]
        st = self.init_state(n_elem, n_quad) if state_old is None else state_old
        eps_p_old_glob = st["eps_p"]  # (E, Q, 3)
        epbar_old = st["epbar"]  # (E, Q)

        ex = _broadcast_field(p["E_x"], n_elem, n_quad)
        ey = _broadcast_field(p["E_y"], n_elem, n_quad)
        nxy = _broadcast_field(p["nu_xy"], n_elem, n_quad)
        gxy = _broadcast_field(p["G_xy"], n_elem, n_quad)
        a66 = _broadcast_field(p["a_66"], n_elem, n_quad)
        ang = _broadcast_field(p["angle_deg"], n_elem, n_quad)
        sy0 = _broadcast_field(p["sigma_y0"], n_elem, n_quad)
        H_iso = _broadcast_field(p["H_iso"], n_elem, n_quad)
        s_inf = _broadcast_field(p["sigma_inf"], n_elem, n_quad)
        d_voce = _broadcast_field(p["delta_voce"], n_elem, n_quad)
        K_sc = _broadcast_field(p["K_sc"], n_elem, n_quad)
        m_sc = _broadcast_field(p["m_sc"], n_elem, n_quad)
        eps_0 = _broadcast_field(p["eps_0"], n_elem, n_quad)

        C_mat = _build_material_kelvin3_C(ex, ey, nxy, gxy)  # (E, Q, 3, 3)
        R_k = _kelvin3_rotation_z(ang)  # (E, Q, 3, 3)

        eps_glob = _strain_to_kelvin3(grad_u_q)  # (E, Q, 3)
        eps_e_trial_glob = eps_glob - eps_p_old_glob
        eps_e_trial_mat = jnp.einsum("eqji,eqj->eqi", R_k, eps_e_trial_glob)
        sig_tr = jnp.einsum("eqij,eqj->eqi", C_mat, eps_e_trial_mat)  # (E, Q, 3)

        # Material-frame P_SC = diag(0, 1.5, 1.5 * a_66): exact closed-form diagonal return map!
        P22 = 1.5
        P66 = 1.5 * a66
        c12 = C_mat[..., 0, 1]
        c22 = C_mat[..., 1, 1]
        c66 = C_mat[..., 2, 2]  # 2 * G_xy
        lam2 = P22 * c22
        lam6 = P66 * c66

        s2_tr = sig_tr[..., 1]
        s6_tr = sig_tr[..., 2]
        n2_sq = P22 * s2_tr * s2_tr
        n6_sq = P66 * s6_tr * s6_tr
        eq_trial = _safe_sqrt(n2_sq + n6_sq)

        sy_old, _ = _hardening_stress_and_slope(
            epbar_old, sy0, H_iso, s_inf, d_voce, K_sc, m_sc, eps_0
        )
        plastic = (eq_trial - sy_old) > 0.0

        def _newton_body(_, beta_cur):
            d2 = 1.0 + beta_cur * lam2
            d6 = 1.0 + beta_cur * lam6
            d2_2, d6_2 = d2 * d2, d6 * d6
            d2_3, d6_3 = d2_2 * d2, d6_2 * d6
            sb_sq = n2_sq / d2_2 + n6_sq / d6_2
            safe_sb = jnp.sqrt(jnp.where(plastic, jnp.maximum(sb_sq, 1e-30), 1.0))
            dsb_dbeta = -(lam2 * n2_sq / d2_3 + lam6 * n6_sq / d6_3) / safe_sb
            dgam = beta_cur * safe_sb
            ddgam_dbeta = (n2_sq / d2_3 + n6_sq / d6_3) / safe_sb
            sy_cur, dsy_dep = _hardening_stress_and_slope(
                epbar_old + dgam, sy0, H_iso, s_inf, d_voce, K_sc, m_sc, eps_0
            )
            r_val = safe_sb - sy_cur
            dr_val = dsb_dbeta - dsy_dep * ddgam_dbeta
            safe_dr = jnp.where(plastic & (jnp.abs(dr_val) > 1e-30), dr_val, -1.0)
            step = jnp.where(plastic, -r_val / safe_dr, 0.0)
            return jnp.maximum(beta_cur + step, 0.0)

        beta_loop = jax.lax.stop_gradient(
            jax.lax.fori_loop(
                0,
                self._return_map_iters,
                _newton_body,
                jnp.zeros((n_elem, n_quad), dtype=jnp.float64),
            )
        )

        # Two unconstrained Newton steps from converged stop_gradient root give exact
        # Implicit Function Theorem 1st & 2nd derivatives with zero loop-unrolling overhead!
        def _polish_2d(beta_cur):
            d2 = 1.0 + beta_cur * lam2
            d6 = 1.0 + beta_cur * lam6
            d2_2, d6_2 = d2 * d2, d6 * d6
            d2_3, d6_3 = d2_2 * d2, d6_2 * d6
            sb_sq = n2_sq / d2_2 + n6_sq / d6_2
            safe_sb = jnp.sqrt(jnp.where(plastic, jnp.maximum(sb_sq, 1e-30), 1.0))
            dsb_dbeta = -(lam2 * n2_sq / d2_3 + lam6 * n6_sq / d6_3) / safe_sb
            dgam = beta_cur * safe_sb
            ddgam_dbeta = (n2_sq / d2_3 + n6_sq / d6_3) / safe_sb
            sy_cur, dsy_dep = _hardening_stress_and_slope(
                epbar_old + dgam, sy0, H_iso, s_inf, d_voce, K_sc, m_sc, eps_0
            )
            r_val = safe_sb - sy_cur
            dr_val = dsb_dbeta - dsy_dep * ddgam_dbeta
            safe_dr = jnp.where(plastic & (jnp.abs(dr_val) > 1e-30), dr_val, -1.0)
            return jnp.where(plastic, beta_cur - r_val / safe_dr, 0.0)

        beta_eff = _polish_2d(beta_loop)

        s2_new = s2_tr / (1.0 + beta_eff * lam2)
        s6_new = s6_tr / (1.0 + beta_eff * lam6)
        d_ep2 = jnp.where(plastic, beta_eff * P22 * s2_new, 0.0)
        d_ep6 = jnp.where(plastic, beta_eff * P66 * s6_new, 0.0)
        d_ep1 = jnp.zeros_like(d_ep2)  # Strictly zero plastic strain along fiber axis 1!

        s1_new = sig_tr[..., 0] - c12 * d_ep2
        sig_mat_new = jnp.where(
            plastic[..., None],
            jnp.stack([s1_new, s2_new, s6_new], axis=-1),
            sig_tr,
        )
        eq_new = jnp.where(
            plastic,
            _safe_sqrt(P22 * s2_new * s2_new + P66 * s6_new * s6_new),
            eq_trial,
        )
        d_epbar = jnp.where(plastic, beta_eff * eq_new, 0.0)

        d_eps_p_mat = jnp.stack([d_ep1, d_ep2, d_ep6], axis=-1)
        d_eps_p_glob = jnp.einsum("eqij,eqj->eqi", R_k, d_eps_p_mat)
        sig_glob_new = jnp.einsum("eqij,eqj->eqi", R_k, sig_mat_new)

        state_new = {
            "eps_p": eps_p_old_glob + d_eps_p_glob,
            "epbar": epbar_old + d_epbar,
        }
        return sig_glob_new, state_new, eq_new

    def _return_map_3d(
        self,
        grad_u_q: jax.Array,
        state_old: Any,
        p: dict[str, jax.Array],
    ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
        n_elem, n_quad = grad_u_q.shape[0], grad_u_q.shape[1]
        st = self.init_state(n_elem, n_quad) if state_old is None else state_old
        eps_p_old_glob = st["eps_p"]  # (E, Q, 6)
        epbar_old = st["epbar"]  # (E, Q)

        ex = _broadcast_field(p["E_x"], n_elem, n_quad)
        ey = _broadcast_field(p["E_y"], n_elem, n_quad)
        ez = _broadcast_field(p["E_z"], n_elem, n_quad)
        nxy = _broadcast_field(p["nu_xy"], n_elem, n_quad)
        nyz = _broadcast_field(p["nu_yz"], n_elem, n_quad)
        nxz = _broadcast_field(p["nu_xz"], n_elem, n_quad)
        gxy = _broadcast_field(p["G_xy"], n_elem, n_quad)
        gyz = _broadcast_field(p["G_yz"], n_elem, n_quad)
        gxz = _broadcast_field(p["G_xz"], n_elem, n_quad)
        a66 = _broadcast_field(p["a_66"], n_elem, n_quad)
        a44 = _broadcast_field(p["a_44"], n_elem, n_quad)
        b22 = _broadcast_field(p["beta_22"], n_elem, n_quad)
        ang = _broadcast_field(p["angle_deg"], n_elem, n_quad)
        sy0 = _broadcast_field(p["sigma_y0"], n_elem, n_quad)
        H_iso = _broadcast_field(p["H_iso"], n_elem, n_quad)
        s_inf = _broadcast_field(p["sigma_inf"], n_elem, n_quad)
        d_voce = _broadcast_field(p["delta_voce"], n_elem, n_quad)
        K_sc = _broadcast_field(p["K_sc"], n_elem, n_quad)
        m_sc = _broadcast_field(p["m_sc"], n_elem, n_quad)
        eps_0 = _broadcast_field(p["eps_0"], n_elem, n_quad)

        C_mat = _build_material_kelvin6_C(ex, ey, ez, nxy, nyz, nxz, gxy, gyz, gxz)
        R_k = _kelvin6_rotation_z(ang)

        eps_glob = _strain_to_kelvin6(grad_u_q, 3)
        eps_e_trial_mat = jnp.einsum("eqji,eqj->eqi", R_k, eps_glob - eps_p_old_glob)
        sig_tr = jnp.einsum("eqij,eqj->eqi", C_mat, eps_e_trial_mat)  # (E, Q, 6)

        # 2x2 transverse normal block (indices 1, 2) + 3 decoupled shear scalars (indices 3, 4, 5).
        P_23 = 1.5 * jnp.stack(
            [
                jnp.stack([1.0 + b22, b22 - 1.0], axis=-1),
                jnp.stack([b22 - 1.0, 1.0 + b22], axis=-1),
            ],
            axis=-2,
        )  # (E, Q, 2, 2)
        C_23 = C_mat[..., 1:3, 1:3]  # (E, Q, 2, 2)
        M_23 = jnp.einsum("eqij,eqjk->eqik", C_23, P_23)  # (E, Q, 2, 2)
        eye2 = jnp.eye(2, dtype=jnp.float64)[None, None, :, :]

        P_sh = jnp.stack([1.5 * a66, 1.5 * a44, 1.5 * a66], axis=-1)  # (E, Q, 3) for [12, 23, 13]
        C_sh = jnp.stack([C_mat[..., 3, 3], C_mat[..., 4, 4], C_mat[..., 5, 5]], axis=-1)
        lam_sh = P_sh * C_sh  # (E, Q, 3)

        s23_tr = sig_tr[..., 1:3]  # (E, Q, 2)
        ssh_tr = sig_tr[..., 3:6]  # (E, Q, 3)

        eq_tr_sq = jnp.einsum("eqi,eqij,eqj->eq", s23_tr, P_23, s23_tr) + jnp.sum(
            P_sh * ssh_tr * ssh_tr, axis=-1
        )
        eq_trial = _safe_sqrt(eq_tr_sq)
        sy_old, _ = _hardening_stress_and_slope(
            epbar_old, sy0, H_iso, s_inf, d_voce, K_sc, m_sc, eps_0
        )
        plastic = (eq_trial - sy_old) > 0.0

        def _eval_s(beta_cur):
            K2 = eye2 + beta_cur[..., None, None] * M_23
            K2_inv = _inv_2x2(K2)
            s23 = jnp.einsum("eqij,eqj->eqi", K2_inv, s23_tr)
            ms23 = jnp.einsum("eqij,eqj->eqi", M_23, s23)
            ds23 = -jnp.einsum("eqij,eqj->eqi", K2_inv, ms23)

            d_sh = 1.0 + beta_cur[..., None] * lam_sh
            ssh = ssh_tr / d_sh
            dssh = -(lam_sh * ssh_tr) / (d_sh * d_sh)
            return s23, ds23, ssh, dssh

        def _newton_body(_, beta_cur):
            s23, ds23, ssh, dssh = _eval_s(beta_cur)
            sb_sq = jnp.einsum("eqi,eqij,eqj->eq", s23, P_23, s23) + jnp.sum(
                P_sh * ssh * ssh, axis=-1
            )
            safe_sb = jnp.sqrt(jnp.where(plastic, jnp.maximum(sb_sq, 1e-30), 1.0))
            dsb_num = jnp.einsum("eqi,eqij,eqj->eq", s23, P_23, ds23) + jnp.sum(
                P_sh * ssh * dssh, axis=-1
            )
            dsb_dbeta = dsb_num / safe_sb
            dgam = beta_cur * safe_sb
            ddgam_dbeta = safe_sb + beta_cur * dsb_dbeta
            sy_cur, dsy_dep = _hardening_stress_and_slope(
                epbar_old + dgam, sy0, H_iso, s_inf, d_voce, K_sc, m_sc, eps_0
            )
            r_val = safe_sb - sy_cur
            dr_val = dsb_dbeta - dsy_dep * ddgam_dbeta
            safe_dr = jnp.where(plastic & (jnp.abs(dr_val) > 1e-30), dr_val, -1.0)
            step = jnp.where(plastic, -r_val / safe_dr, 0.0)
            return jnp.maximum(beta_cur + step, 0.0)

        beta_loop = jax.lax.stop_gradient(
            jax.lax.fori_loop(
                0,
                self._return_map_iters,
                _newton_body,
                jnp.zeros((n_elem, n_quad), dtype=jnp.float64),
            )
        )

        def _polish_3d(beta_cur):
            s23, ds23, ssh, dssh = _eval_s(beta_cur)
            sb_sq = jnp.einsum("eqi,eqij,eqj->eq", s23, P_23, s23) + jnp.sum(
                P_sh * ssh * ssh, axis=-1
            )
            safe_sb = jnp.sqrt(jnp.where(plastic, jnp.maximum(sb_sq, 1e-30), 1.0))
            dsb_num = jnp.einsum("eqi,eqij,eqj->eq", s23, P_23, ds23) + jnp.sum(
                P_sh * ssh * dssh, axis=-1
            )
            dsb_dbeta = dsb_num / safe_sb
            dgam = beta_cur * safe_sb
            ddgam_dbeta = safe_sb + beta_cur * dsb_dbeta
            sy_cur, dsy_dep = _hardening_stress_and_slope(
                epbar_old + dgam, sy0, H_iso, s_inf, d_voce, K_sc, m_sc, eps_0
            )
            r_val = safe_sb - sy_cur
            dr_val = dsb_dbeta - dsy_dep * ddgam_dbeta
            safe_dr = jnp.where(plastic & (jnp.abs(dr_val) > 1e-30), dr_val, -1.0)
            return jnp.where(plastic, beta_cur - r_val / safe_dr, 0.0)

        beta_eff = _polish_3d(beta_loop)
        s23_new, _, ssh_new, _ = _eval_s(beta_eff)

        d_ep23 = jnp.where(
            plastic[..., None],
            beta_eff[..., None] * jnp.einsum("eqij,eqj->eqi", P_23, s23_new),
            0.0,
        )
        d_epsh = jnp.where(plastic[..., None], beta_eff[..., None] * P_sh * ssh_new, 0.0)
        d_ep1 = jnp.zeros((n_elem, n_quad, 1), dtype=jnp.float64)  # Fiber axis 1 strictly elastic!

        s1_new = (
            sig_tr[..., 0]
            - C_mat[..., 0, 1] * d_ep23[..., 0]
            - C_mat[..., 0, 2] * d_ep23[..., 1]
        )
        sig_mat_cand = jnp.concatenate([s1_new[..., None], s23_new, ssh_new], axis=-1)
        sig_mat_new = jnp.where(plastic[..., None], sig_mat_cand, sig_tr)

        eq_new_sq = jnp.einsum("eqi,eqij,eqj->eq", s23_new, P_23, s23_new) + jnp.sum(
            P_sh * ssh_new * ssh_new, axis=-1
        )
        eq_new = jnp.where(plastic, _safe_sqrt(eq_new_sq), eq_trial)
        d_epbar = jnp.where(plastic, beta_eff * eq_new, 0.0)

        d_eps_p_mat = jnp.concatenate([d_ep1, d_ep23, d_epsh], axis=-1)
        d_eps_p_glob = jnp.einsum("eqij,eqj->eqi", R_k, d_eps_p_mat)
        sig_glob_new = jnp.einsum("eqij,eqj->eqi", R_k, sig_mat_new)

        state_new = {
            "eps_p": eps_p_old_glob + d_eps_p_glob,
            "epbar": epbar_old + d_epbar,
        }
        return sig_glob_new, state_new, eq_new

    def _return_map(
        self, grad_u_q: jax.Array, state_old: Any, params: Any
    ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
        p = self._default_params if params is None else params
        if self.dim == 2:
            return self._return_map_2d(grad_u_q, state_old, p)
        return self._return_map_3d(grad_u_q, state_old, p)

    def _post_commit_stress_and_eq(
        self, grad_u_q: jax.Array, state: Any, params: Any
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Evaluate post-commit ``(sig_glob_kelvin, eps_e_glob_kelvin, sc_eq_stress)``."""
        p = self._default_params if params is None else params
        if state is None:
            sig_k, st_1, eq_s = self._return_map(grad_u_q, None, p)
            eps_k = (
                _strain_to_kelvin3(grad_u_q)
                if self.dim == 2
                else _strain_to_kelvin6(grad_u_q, 3)
            )
            return sig_k, eps_k - st_1["eps_p"], eq_s

        n_elem, n_quad = grad_u_q.shape[0], grad_u_q.shape[1]
        ex = _broadcast_field(p["E_x"], n_elem, n_quad)
        ey = _broadcast_field(p["E_y"], n_elem, n_quad)
        nxy = _broadcast_field(p["nu_xy"], n_elem, n_quad)
        gxy = _broadcast_field(p["G_xy"], n_elem, n_quad)
        a66 = _broadcast_field(p["a_66"], n_elem, n_quad)
        ang = _broadcast_field(p["angle_deg"], n_elem, n_quad)

        if self.dim == 2:
            C_mat = _build_material_kelvin3_C(ex, ey, nxy, gxy)
            R_k = _kelvin3_rotation_z(ang)
            eps_k = _strain_to_kelvin3(grad_u_q)
            eps_e_glob = eps_k - state["eps_p"]
            eps_e_mat = jnp.einsum("eqji,eqj->eqi", R_k, eps_e_glob)
            sig_mat = jnp.einsum("eqij,eqj->eqi", C_mat, eps_e_mat)
            sig_glob = jnp.einsum("eqij,eqj->eqi", R_k, sig_mat)
            eq_s = _safe_sqrt(1.5 * sig_mat[..., 1] ** 2 + 1.5 * a66 * sig_mat[..., 2] ** 2)
            return sig_glob, eps_e_glob, eq_s

        ez = _broadcast_field(p["E_z"], n_elem, n_quad)
        nyz = _broadcast_field(p["nu_yz"], n_elem, n_quad)
        nxz = _broadcast_field(p["nu_xz"], n_elem, n_quad)
        gyz = _broadcast_field(p["G_yz"], n_elem, n_quad)
        gxz = _broadcast_field(p["G_xz"], n_elem, n_quad)
        a44 = _broadcast_field(p["a_44"], n_elem, n_quad)
        b22 = _broadcast_field(p["beta_22"], n_elem, n_quad)

        C_mat = _build_material_kelvin6_C(ex, ey, ez, nxy, nyz, nxz, gxy, gyz, gxz)
        R_k = _kelvin6_rotation_z(ang)
        eps_k = _strain_to_kelvin6(grad_u_q, 3)
        eps_e_glob = eps_k - state["eps_p"]
        eps_e_mat = jnp.einsum("eqji,eqj->eqi", R_k, eps_e_glob)
        sig_mat = jnp.einsum("eqij,eqj->eqi", C_mat, eps_e_mat)
        sig_glob = jnp.einsum("eqij,eqj->eqi", R_k, sig_mat)

        s22, s33 = sig_mat[..., 1], sig_mat[..., 2]
        eq_sq = 1.5 * (
            (s22 - s33) ** 2
            + b22 * (s22 + s33) ** 2
            + a44 * sig_mat[..., 4] ** 2
            + a66 * (sig_mat[..., 3] ** 2 + sig_mat[..., 5] ** 2)
        )
        return sig_glob, eps_e_glob, _safe_sqrt(eq_sq)

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[None, jax.Array]:
        sig_k, _, _ = self._return_map(grad_u_q, None, params)
        sig_dd = _kelvin3_to_tensor(sig_k) if self.dim == 2 else _kelvin6_to_tensor(sig_k, 3)
        return None, sig_dd

    def constitutive_update(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        state_old: Any,
        params: Any,
    ) -> tuple[None, jax.Array, dict[str, jax.Array]]:
        sig_k, state_new, _ = self._return_map(grad_u_q, state_old, params)
        sig_dd = _kelvin3_to_tensor(sig_k) if self.dim == 2 else _kelvin6_to_tensor(sig_k, 3)
        return None, sig_dd, state_new

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        def _strain(u_q, grad_u_q, x_q, params):
            return 0.5 * (grad_u_q + jnp.swapaxes(grad_u_q, -1, -2))

        def _stress_sf(u_q, grad_u_q, x_q, state, params):
            sig_k, _, _ = self._post_commit_stress_and_eq(grad_u_q, state, params)
            return _kelvin3_to_tensor(sig_k) if self.dim == 2 else _kelvin6_to_tensor(sig_k, 3)

        def _von_mises_sf(u_q, grad_u_q, x_q, state, params):
            sig_k, _, _ = self._post_commit_stress_and_eq(grad_u_q, state, params)
            return _von_mises_from_kelvin3(sig_k) if self.dim == 2 else _von_mises_from_kelvin6(sig_k)

        def _sc_eq_sf(u_q, grad_u_q, x_q, state, params):
            _, _, eq_s = self._post_commit_stress_and_eq(grad_u_q, state, params)
            return eq_s

        def _plastic_strain_sf(u_q, grad_u_q, x_q, state, params):
            if state is None:
                _, st_1, _ = self._return_map(grad_u_q, None, params)
                ep = st_1["eps_p"]
            else:
                ep = state["eps_p"]
            return _kelvin3_to_tensor(ep) if self.dim == 2 else _kelvin6_to_tensor(ep, 3)

        def _epbar_sf(u_q, grad_u_q, x_q, state, params):
            if state is None:
                _, st_1, _ = self._return_map(grad_u_q, None, params)
                return st_1["epbar"]
            return state["epbar"]

        def _energy_sf(u_q, grad_u_q, x_q, state, params):
            sig_k, eps_e_k, _ = self._post_commit_stress_and_eq(grad_u_q, state, params)
            return 0.5 * jnp.sum(sig_k * eps_e_k, axis=-1)

        return {
            "strain": DerivedQuantitySpec(
                name="strain",
                evaluator=_strain,
                description="Infinitesimal symmetric total strain tensor.",
            ),
            "stress": DerivedQuantitySpec(
                name="stress",
                evaluator=lambda u, g, x, p: _stress_sf(u, g, x, None, p),
                stateful_evaluator=_stress_sf,
                description="Elastoplastic Cauchy stress tensor.",
            ),
            "von_mises": DerivedQuantitySpec(
                name="von_mises",
                evaluator=lambda u, g, x, p: _von_mises_sf(u, g, x, None, p),
                stateful_evaluator=_von_mises_sf,
                description="Von Mises equivalent stress.",
            ),
            "sun_chen_eq_stress": DerivedQuantitySpec(
                name="sun_chen_eq_stress",
                evaluator=lambda u, g, x, p: _sc_eq_sf(u, g, x, None, p),
                stateful_evaluator=_sc_eq_sf,
                description="Sun-Chen plastic effective stress.",
            ),
            "plastic_strain": DerivedQuantitySpec(
                name="plastic_strain",
                evaluator=lambda u, g, x, p: _plastic_strain_sf(u, g, x, None, p),
                stateful_evaluator=_plastic_strain_sf,
                description="Symmetric plastic strain tensor (fiber 11 component remains zero in ply frame).",
            ),
            "equivalent_plastic_strain": DerivedQuantitySpec(
                name="equivalent_plastic_strain",
                evaluator=lambda u, g, x, p: _epbar_sf(u, g, x, None, p),
                stateful_evaluator=_epbar_sf,
                description="Work-equivalent accumulated plastic strain.",
            ),
            "strain_energy_density": DerivedQuantitySpec(
                name="strain_energy_density",
                evaluator=lambda u, g, x, p: _energy_sf(u, g, x, None, p),
                stateful_evaluator=_energy_sf,
                description="Stored elastic strain energy density 0.5 * sigma : eps_e.",
            ),
        }


# ---------------------------------------------------------------------------
# 2. Tsai-Wu / Raghava Tension-Compression Asymmetric Plasticity
# ---------------------------------------------------------------------------


class TsaiWuPlasticity(PhysicsModel):
    """Pressure-sensitive tension-compression asymmetric composite & polymer plasticity.

    Yield criterion in material coordinates:
      ``f(sigma, epbar) = sqrt(sigma^T P sigma + eps_reg^2) - eps_reg + q^T sigma - sigma_y(epbar) <= 0``

    Calibrated directly from directional tensile/compressive/shear yield strengths
    ``(X_t, X_c, Y_t, Y_c, [Z_t, Z_c], S_12, [S_23, S_13])``.  Supports both
    associative plastic flow (``associative=True``, ``is_symmetric=True``) and
    non-dilatant plastic potential flow (``associative=False``, ``is_symmetric=False``,
    routing solves to GMRES and transpose IFT AD).
    """

    is_linear: bool = False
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
        E_z: float | jax.Array | None = None,
        nu_yz: float | jax.Array | None = None,
        nu_xz: float | jax.Array | None = None,
        G_yz: float | jax.Array | None = None,
        G_xz: float | jax.Array | None = None,
        Z_t: float | jax.Array | None = None,
        Z_c: float | jax.Array | None = None,
        S_23: float | jax.Array | None = None,
        S_13: float | jax.Array | None = None,
        sigma_y0: float | jax.Array | None = None,
        f12_star: float | jax.Array = -0.5,
        f23_star: float | jax.Array = -0.5,
        f13_star: float | jax.Array = -0.5,
        H_iso: float | jax.Array = 0.0,
        sigma_inf: float | jax.Array | None = None,
        delta_voce: float | jax.Array = 0.0,
        eps_reg: float | jax.Array = 1e-4,
        angle_deg: float | jax.Array = 0.0,
        associative: bool = True,
        dim: int = 2,
        formulation: Literal["plane_stress", "plane_strain", "3d"] | None = None,
        return_map_iters: int = 16,
    ) -> None:
        if dim not in (2, 3):
            raise ValueError(f"TsaiWuPlasticity supports dim=2 or dim=3, got {dim}.")
        if formulation is None:
            formulation = "plane_stress" if dim == 2 else "3d"
        valid_forms = ("plane_stress", "plane_strain") if dim == 2 else ("3d",)
        if formulation not in valid_forms:
            raise ValueError(
                f"Invalid formulation '{formulation}' for dim={dim}; expected one of {valid_forms}."
            )

        self.dim = int(dim)
        self.n_components = int(dim)
        self.formulation = formulation
        self.associative = bool(associative)
        self.is_symmetric = bool(associative)
        self._return_map_iters = int(return_map_iters)
        self._use_kelvin6 = (dim == 3) or (formulation == "plane_strain")
        self._n_kelvin = 6 if self._use_kelvin6 else 3

        ex = jnp.asarray(E_x, dtype=jnp.float64)
        ey = jnp.asarray(E_y, dtype=jnp.float64)
        nxy = jnp.asarray(nu_xy, dtype=jnp.float64)
        gxy = jnp.asarray(G_xy, dtype=jnp.float64)
        xt = jnp.asarray(X_t, dtype=jnp.float64)
        xc = jnp.asarray(X_c, dtype=jnp.float64)
        yt = jnp.asarray(Y_t, dtype=jnp.float64)
        yc = jnp.asarray(Y_c, dtype=jnp.float64)
        s12 = jnp.asarray(S_12, dtype=jnp.float64)

        sy0 = (
            2.0 * xt * xc / (xt + xc)
            if sigma_y0 is None
            else jnp.asarray(sigma_y0, dtype=jnp.float64)
        )
        s_inf = sy0 if sigma_inf is None else jnp.asarray(sigma_inf, dtype=jnp.float64)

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
            "sigma_y0": sy0,
            "f12_star": jnp.asarray(f12_star, dtype=jnp.float64),
            "H_iso": jnp.asarray(H_iso, dtype=jnp.float64),
            "sigma_inf": s_inf,
            "delta_voce": jnp.asarray(delta_voce, dtype=jnp.float64),
            "eps_reg": jnp.asarray(eps_reg, dtype=jnp.float64),
            "angle_deg": jnp.asarray(angle_deg, dtype=jnp.float64),
        }

        if self._use_kelvin6:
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
                    "f23_star": jnp.asarray(f23_star, dtype=jnp.float64),
                    "f13_star": jnp.asarray(f13_star, dtype=jnp.float64),
                }
            )

        if all(_is_concrete(v) and v.ndim == 0 for v in params.values()):
            for k in ("E_x", "E_y", "G_xy", "X_t", "X_c", "Y_t", "Y_c", "S_12", "sigma_y0", "eps_reg"):
                if float(params[k]) <= 0.0:
                    raise ValueError(f"{k} must be strictly positive, got {float(params[k])}.")
            if float(params["H_iso"]) < 0.0:
                raise ValueError("H_iso must be >= 0.")
            if abs(float(params["f12_star"])) >= 1.0:
                raise ValueError("Interaction coefficient f12_star must satisfy |f12_star| < 1.")

        self._default_params = params

    @classmethod
    def polymer_raghava(
        cls,
        *,
        E: float | jax.Array,
        nu: float | jax.Array,
        sigmay_t: float | jax.Array,
        sigmay_c: float | jax.Array,
        H_iso: float | jax.Array = 0.0,
        sigma_inf: float | jax.Array | None = None,
        delta_voce: float | jax.Array = 0.0,
        associative: bool = True,
        dim: int = 2,
        formulation: Literal["plane_stress", "plane_strain", "3d"] | None = None,
        eps_reg: float | jax.Array = 1e-4,
    ) -> TsaiWuPlasticity:
        """Construct isotropic pressure-sensitive Raghava / Drucker-Prager polymer plasticity."""
        if formulation is None:
            formulation = "plane_strain" if dim == 2 else "3d"
        E_arr = jnp.asarray(E, dtype=jnp.float64)
        nu_arr = jnp.asarray(nu, dtype=jnp.float64)
        G_arr = E_arr / (2.0 * (1.0 + nu_arr))
        st = jnp.asarray(sigmay_t, dtype=jnp.float64)
        sc = jnp.asarray(sigmay_c, dtype=jnp.float64)
        sy0 = 2.0 * st * sc / (st + sc)
        s_sh = sy0 / jnp.sqrt(3.0)
        return cls(
            E_x=E_arr,
            E_y=E_arr,
            E_z=E_arr,
            nu_xy=nu_arr,
            nu_yz=nu_arr,
            nu_xz=nu_arr,
            G_xy=G_arr,
            G_yz=G_arr,
            G_xz=G_arr,
            X_t=st,
            X_c=sc,
            Y_t=st,
            Y_c=sc,
            Z_t=st,
            Z_c=sc,
            S_12=s_sh,
            S_23=s_sh,
            S_13=s_sh,
            sigma_y0=sy0,
            f12_star=-0.5,
            f23_star=-0.5,
            f13_star=-0.5,
            H_iso=H_iso,
            sigma_inf=sigma_inf,
            delta_voce=delta_voce,
            eps_reg=eps_reg,
            associative=associative,
            dim=dim,
            formulation=formulation,
        )

    def default_params(self) -> dict[str, jax.Array]:
        return dict(self._default_params)

    def param_element_axes(self, params: Any, n_elements: int, n_quad: int) -> Any:
        return _scalar_param_element_axes(params, n_elements)

    def init_state(self, n_elements: int, n_quad: int) -> dict[str, jax.Array]:
        return {
            "eps_p": jnp.zeros((n_elements, n_quad, self._n_kelvin), dtype=jnp.float64),
            "epbar": jnp.zeros((n_elements, n_quad), dtype=jnp.float64),
        }

    def sanitize_projected_state(
        self,
        state: Any,
        params: Any = None,
    ) -> dict[str, jax.Array] | None:
        """Enforce ``epbar >= 0`` on projected Tsai-Wu plastic state."""
        del params
        if state is None:
            return None
        return {
            "eps_p": jnp.asarray(state["eps_p"], dtype=jnp.float64),
            "epbar": jnp.maximum(jnp.asarray(state["epbar"], dtype=jnp.float64), 0.0),
        }

    def _build_operators(
        self, p: dict[str, jax.Array], n_elem: int, n_quad: int
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Build ``(C_mat, P_mat, q_vec, R_k, sy0)`` at ``(E, Q)``."""
        ex = _broadcast_field(p["E_x"], n_elem, n_quad)
        ey = _broadcast_field(p["E_y"], n_elem, n_quad)
        nxy = _broadcast_field(p["nu_xy"], n_elem, n_quad)
        gxy = _broadcast_field(p["G_xy"], n_elem, n_quad)
        xt = _broadcast_field(p["X_t"], n_elem, n_quad)
        xc = _broadcast_field(p["X_c"], n_elem, n_quad)
        yt = _broadcast_field(p["Y_t"], n_elem, n_quad)
        yc = _broadcast_field(p["Y_c"], n_elem, n_quad)
        s12 = _broadcast_field(p["S_12"], n_elem, n_quad)
        sy0 = _broadcast_field(p["sigma_y0"], n_elem, n_quad)
        f12s = _broadcast_field(p["f12_star"], n_elem, n_quad)
        ang = _broadcast_field(p["angle_deg"], n_elem, n_quad)

        sp1 = 0.5 * sy0 * (1.0 / xt + 1.0 / xc)
        sp2 = 0.5 * sy0 * (1.0 / yt + 1.0 / yc)
        q1 = 0.5 * sy0 * (1.0 / xt - 1.0 / xc)
        q2 = 0.5 * sy0 * (1.0 / yt - 1.0 / yc)
        p44 = 0.5 * (sy0 / s12) ** 2
        z = jnp.zeros_like(sy0)

        if not self._use_kelvin6:
            C_mat = _build_material_kelvin3_C(ex, ey, nxy, gxy)
            R_k = _kelvin3_rotation_z(ang)
            p11 = sp1 * sp1
            p22 = sp2 * sp2
            p12 = f12s * sp1 * sp2
            P_mat = jnp.stack(
                [
                    jnp.stack([p11, p12, z], axis=-1),
                    jnp.stack([p12, p22, z], axis=-1),
                    jnp.stack([z, z, p44], axis=-1),
                ],
                axis=-2,
            )
            q_vec = jnp.stack([q1, q2, z], axis=-1)
            return C_mat, P_mat, q_vec, R_k, sy0

        ez = _broadcast_field(p["E_z"], n_elem, n_quad)
        nyz = _broadcast_field(p["nu_yz"], n_elem, n_quad)
        nxz = _broadcast_field(p["nu_xz"], n_elem, n_quad)
        gyz = _broadcast_field(p["G_yz"], n_elem, n_quad)
        gxz = _broadcast_field(p["G_xz"], n_elem, n_quad)
        zt = _broadcast_field(p["Z_t"], n_elem, n_quad)
        zc = _broadcast_field(p["Z_c"], n_elem, n_quad)
        s23 = _broadcast_field(p["S_23"], n_elem, n_quad)
        s13 = _broadcast_field(p["S_13"], n_elem, n_quad)
        f23s = _broadcast_field(p["f23_star"], n_elem, n_quad)
        f13s = _broadcast_field(p["f13_star"], n_elem, n_quad)

        C_mat = _build_material_kelvin6_C(ex, ey, ez, nxy, nyz, nxz, gxy, gyz, gxz)
        R_k = _kelvin6_rotation_z(ang)
        sp3 = 0.5 * sy0 * (1.0 / zt + 1.0 / zc)
        q3 = 0.5 * sy0 * (1.0 / zt - 1.0 / zc)
        p55 = 0.5 * (sy0 / s23) ** 2
        p66 = 0.5 * (sy0 / s13) ** 2

        P_norm = jnp.stack(
            [
                jnp.stack([sp1 * sp1, f12s * sp1 * sp2, f13s * sp1 * sp3], axis=-1),
                jnp.stack([f12s * sp1 * sp2, sp2 * sp2, f23s * sp2 * sp3], axis=-1),
                jnp.stack([f13s * sp1 * sp3, f23s * sp2 * sp3, sp3 * sp3], axis=-1),
            ],
            axis=-2,
        )
        P_mat = jnp.zeros((n_elem, n_quad, 6, 6), dtype=jnp.float64)
        P_mat = P_mat.at[..., :3, :3].set(P_norm)
        P_mat = P_mat.at[..., 3, 3].set(p44)
        P_mat = P_mat.at[..., 4, 4].set(p55)
        P_mat = P_mat.at[..., 5, 5].set(p66)
        q_vec = jnp.stack([q1, q2, q3, z, z, z], axis=-1)
        return C_mat, P_mat, q_vec, R_k, sy0

    def _resolvent_factors(
        self, beta: jax.Array, C_mat: jax.Array, P_mat: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Compute ``(K_norm_inv, inv_d_sh)`` once for a given ``beta``."""
        if not self._use_kelvin6:
            eye2 = jnp.eye(2, dtype=jnp.float64)[None, None, :, :]
            M2 = jnp.einsum("eqij,eqjk->eqik", C_mat[..., :2, :2], P_mat[..., :2, :2])
            K2_inv = _inv_2x2(eye2 + beta[..., None, None] * M2)
            inv_d_sh = 1.0 / (
                1.0 + beta[..., None] * C_mat[..., 2:3, 2:3][..., 0] * P_mat[..., 2:3, 2:3][..., 0]
            )
            return K2_inv, inv_d_sh

        eye3 = jnp.eye(3, dtype=jnp.float64)[None, None, :, :]
        M3 = jnp.einsum("eqij,eqjk->eqik", C_mat[..., :3, :3], P_mat[..., :3, :3])
        K3_inv = _inv_3x3(eye3 + beta[..., None, None] * M3)
        lam_sh = jnp.diagonal(C_mat[..., 3:, 3:], axis1=-2, axis2=-1) * jnp.diagonal(
            P_mat[..., 3:, 3:], axis1=-2, axis2=-1
        )
        inv_d_sh = 1.0 / (1.0 + beta[..., None] * lam_sh)
        return K3_inv, inv_d_sh

    def _apply_resolvent_factored(
        self, K_norm_inv: jax.Array, inv_d_sh: jax.Array, rhs: jax.Array
    ) -> jax.Array:
        k = 2 if not self._use_kelvin6 else 3
        s_norm = jnp.einsum("eqij,eqj->eqi", K_norm_inv, rhs[..., :k])
        s_sh = inv_d_sh * rhs[..., k:]
        return jnp.concatenate([s_norm, s_sh], axis=-1)

    def _return_map(
        self, grad_u_q: jax.Array, state_old: Any, params: Any
    ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
        p = self._default_params if params is None else params
        n_elem, n_quad = grad_u_q.shape[0], grad_u_q.shape[1]
        st = self.init_state(n_elem, n_quad) if state_old is None else state_old
        eps_p_old_glob = st["eps_p"]
        epbar_old = st["epbar"]

        C_mat, P_mat, q_vec, R_k, sy0 = self._build_operators(p, n_elem, n_quad)
        H_iso = _broadcast_field(p["H_iso"], n_elem, n_quad)
        s_inf = _broadcast_field(p["sigma_inf"], n_elem, n_quad)
        d_voce = _broadcast_field(p["delta_voce"], n_elem, n_quad)
        eps_reg = _broadcast_field(p["eps_reg"], n_elem, n_quad)
        reg2 = eps_reg * eps_reg

        eps_glob = (
            _strain_to_kelvin6(grad_u_q, self.dim)
            if self._use_kelvin6
            else _strain_to_kelvin3(grad_u_q)
        )
        eps_e_tr_mat = jnp.einsum("eqji,eqj->eqi", R_k, eps_glob - eps_p_old_glob)
        sig_tr = jnp.einsum("eqij,eqj->eqi", C_mat, eps_e_tr_mat)

        r_tr = jnp.sqrt(jnp.einsum("eqi,eqij,eqj->eq", sig_tr, P_mat, sig_tr) + reg2)
        tw_eq_tr = (r_tr - eps_reg) + jnp.sum(q_vec * sig_tr, axis=-1)
        sy_old, dsy0 = _hardening_stress_and_slope(epbar_old, sy0, H_iso, s_inf, d_voce)
        f_tr = tw_eq_tr - sy_old
        plastic = f_tr > 0.0

        q_g = q_vec if self.associative else jnp.zeros_like(q_vec)
        Cq_g = jnp.einsum("eqij,eqj->eqi", C_mat, q_g)

        # Positive trial step initialization for (beta, dgam).
        Ps_tr = jnp.einsum("eqij,eqj->eqi", P_mat, sig_tr)
        nf_tr = Ps_tr / r_tr[..., None] + q_vec
        ng_tr = Ps_tr / r_tr[..., None] + q_g
        denom0 = jnp.einsum("eqi,eqij,eqj->eq", nf_tr, C_mat, ng_tr) + dsy0
        safe_denom0 = jnp.where(denom0 > 1e-12, denom0, 1.0)
        dgam_init = jnp.where(plastic, jnp.maximum(f_tr / safe_denom0, 0.0), 0.0)
        beta_init = jnp.where(plastic, dgam_init / r_tr, 0.0)

        def _res_and_jac(beta_c, dgam_c):
            K_n_inv, inv_d_sh = self._resolvent_factors(beta_c, C_mat, P_mat)
            rhs = sig_tr - dgam_c[..., None] * Cq_g
            sig = self._apply_resolvent_factored(K_n_inv, inv_d_sh, rhs)
            Ps = jnp.einsum("eqij,eqj->eqi", P_mat, sig)
            CPs = jnp.einsum("eqij,eqj->eqi", C_mat, Ps)
            sig_beta = -self._apply_resolvent_factored(K_n_inv, inv_d_sh, CPs)
            sig_gam = -self._apply_resolvent_factored(K_n_inv, inv_d_sh, Cq_g)

            r_val = jnp.sqrt(jnp.maximum(jnp.sum(sig * Ps, axis=-1) + reg2, 1e-30))
            r_beta = jnp.sum(Ps * sig_beta, axis=-1) / r_val
            r_gam = jnp.sum(Ps * sig_gam, axis=-1) / r_val

            sy_c, dsy_c = _hardening_stress_and_slope(
                epbar_old + dgam_c, sy0, H_iso, s_inf, d_voce
            )
            R1 = beta_c * r_val - dgam_c
            R2 = (r_val - eps_reg) + jnp.sum(q_vec * sig, axis=-1) - sy_c

            J11 = r_val + beta_c * r_beta
            J12 = beta_c * r_gam - 1.0
            J21 = r_beta + jnp.sum(q_vec * sig_beta, axis=-1)
            J22 = r_gam + jnp.sum(q_vec * sig_gam, axis=-1) - dsy_c
            return R1, R2, J11, J12, J21, J22

        def _newton_body(_, state_pair):
            beta_c, dgam_c = state_pair
            R1, R2, J11, J12, J21, J22 = _res_and_jac(beta_c, dgam_c)
            det = J11 * J22 - J12 * J21
            safe_det = jnp.where(plastic & (jnp.abs(det) > 1e-30), det, -1.0)
            dbeta = jnp.where(plastic, -(J22 * R1 - J12 * R2) / safe_det, 0.0)
            ddgam = jnp.where(plastic, -(-J21 * R1 + J11 * R2) / safe_det, 0.0)
            return jnp.maximum(beta_c + dbeta, 0.0), jnp.maximum(dgam_c + ddgam, 0.0)

        beta_loop, dgam_loop = jax.lax.stop_gradient(
            jax.lax.fori_loop(0, self._return_map_iters, _newton_body, (beta_init, dgam_init))
        )

        def _polish_tw(pair):
            beta_c, dgam_c = pair
            R1, R2, J11, J12, J21, J22 = _res_and_jac(beta_c, dgam_c)
            det = J11 * J22 - J12 * J21
            safe_det = jnp.where(plastic & (jnp.abs(det) > 1e-30), det, -1.0)
            dbeta = -(J22 * R1 - J12 * R2) / safe_det
            ddgam = -(-J21 * R1 + J11 * R2) / safe_det
            return (
                jnp.where(plastic, beta_c + dbeta, 0.0),
                jnp.where(plastic, dgam_c + ddgam, 0.0),
            )

        beta_eff, dgam_eff = _polish_tw((beta_loop, dgam_loop))

        K_n_f, inv_d_sh_f = self._resolvent_factors(beta_eff, C_mat, P_mat)
        sig_cand = self._apply_resolvent_factored(
            K_n_f, inv_d_sh_f, sig_tr - dgam_eff[..., None] * Cq_g
        )
        sig_mat_new = jnp.where(plastic[..., None], sig_cand, sig_tr)

        Ps_new = jnp.einsum("eqij,eqj->eqi", P_mat, sig_mat_new)
        d_eps_p_mat = jnp.where(
            plastic[..., None],
            beta_eff[..., None] * Ps_new + dgam_eff[..., None] * q_g,
            0.0,
        )
        d_eps_p_glob = jnp.einsum("eqij,eqj->eqi", R_k, d_eps_p_mat)
        sig_glob_new = jnp.einsum("eqij,eqj->eqi", R_k, sig_mat_new)

        r_new = jnp.sqrt(jnp.maximum(jnp.sum(sig_mat_new * Ps_new, axis=-1) + reg2, 1e-30))
        tw_idx = ((r_new - eps_reg) + jnp.sum(q_vec * sig_mat_new, axis=-1)) / sy0

        state_new = {
            "eps_p": eps_p_old_glob + d_eps_p_glob,
            "epbar": epbar_old + dgam_eff,
        }
        return sig_glob_new, state_new, tw_idx

    def _post_commit_fields(
        self, grad_u_q: jax.Array, state: Any, params: Any
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        p = self._default_params if params is None else params
        if state is None:
            sig_k, st_1, tw_idx = self._return_map(grad_u_q, None, p)
            eps_k = (
                _strain_to_kelvin6(grad_u_q, self.dim)
                if self._use_kelvin6
                else _strain_to_kelvin3(grad_u_q)
            )
            return sig_k, eps_k - st_1["eps_p"], tw_idx

        n_elem, n_quad = grad_u_q.shape[0], grad_u_q.shape[1]
        C_mat, P_mat, q_vec, R_k, sy0 = self._build_operators(p, n_elem, n_quad)
        eps_reg = _broadcast_field(p["eps_reg"], n_elem, n_quad)
        eps_k = (
            _strain_to_kelvin6(grad_u_q, self.dim)
            if self._use_kelvin6
            else _strain_to_kelvin3(grad_u_q)
        )
        eps_e_glob = eps_k - state["eps_p"]
        eps_e_mat = jnp.einsum("eqji,eqj->eqi", R_k, eps_e_glob)
        sig_mat = jnp.einsum("eqij,eqj->eqi", C_mat, eps_e_mat)
        sig_glob = jnp.einsum("eqij,eqj->eqi", R_k, sig_mat)
        r_val = jnp.sqrt(
            jnp.maximum(
                jnp.einsum("eqi,eqij,eqj->eq", sig_mat, P_mat, sig_mat) + eps_reg * eps_reg,
                1e-30,
            )
        )
        tw_idx = ((r_val - eps_reg) + jnp.sum(q_vec * sig_mat, axis=-1)) / sy0
        return sig_glob, eps_e_glob, tw_idx

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[None, jax.Array]:
        sig_k, _, _ = self._return_map(grad_u_q, None, params)
        sig_dd = (
            _kelvin6_to_tensor(sig_k, self.dim)
            if self._use_kelvin6
            else _kelvin3_to_tensor(sig_k)
        )
        return None, sig_dd

    def constitutive_update(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        state_old: Any,
        params: Any,
    ) -> tuple[None, jax.Array, dict[str, jax.Array]]:
        sig_k, state_new, _ = self._return_map(grad_u_q, state_old, params)
        sig_dd = (
            _kelvin6_to_tensor(sig_k, self.dim)
            if self._use_kelvin6
            else _kelvin3_to_tensor(sig_k)
        )
        return None, sig_dd, state_new

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        def _strain(u_q, grad_u_q, x_q, params):
            return 0.5 * (grad_u_q + jnp.swapaxes(grad_u_q, -1, -2))

        def _stress_sf(u_q, grad_u_q, x_q, state, params):
            sig_k, _, _ = self._post_commit_fields(grad_u_q, state, params)
            return (
                _kelvin6_to_tensor(sig_k, self.dim)
                if self._use_kelvin6
                else _kelvin3_to_tensor(sig_k)
            )

        def _vm_sf(u_q, grad_u_q, x_q, state, params):
            sig_k, _, _ = self._post_commit_fields(grad_u_q, state, params)
            return (
                _von_mises_from_kelvin6(sig_k)
                if self._use_kelvin6
                else _von_mises_from_kelvin3(sig_k)
            )

        def _tw_sf(u_q, grad_u_q, x_q, state, params):
            _, _, tw_idx = self._post_commit_fields(grad_u_q, state, params)
            return tw_idx

        def _ep_sf(u_q, grad_u_q, x_q, state, params):
            if state is None:
                _, st_1, _ = self._return_map(grad_u_q, None, params)
                ep = st_1["eps_p"]
            else:
                ep = state["eps_p"]
            return (
                _kelvin6_to_tensor(ep, self.dim)
                if self._use_kelvin6
                else _kelvin3_to_tensor(ep)
            )

        def _epbar_sf(u_q, grad_u_q, x_q, state, params):
            if state is None:
                _, st_1, _ = self._return_map(grad_u_q, None, params)
                return st_1["epbar"]
            return state["epbar"]

        def _energy_sf(u_q, grad_u_q, x_q, state, params):
            sig_k, eps_e_k, _ = self._post_commit_fields(grad_u_q, state, params)
            return 0.5 * jnp.sum(sig_k * eps_e_k, axis=-1)

        return {
            "strain": DerivedQuantitySpec(
                name="strain",
                evaluator=_strain,
                description="Infinitesimal symmetric total strain tensor.",
            ),
            "stress": DerivedQuantitySpec(
                name="stress",
                evaluator=lambda u, g, x, p: _stress_sf(u, g, x, None, p),
                stateful_evaluator=_stress_sf,
                description="Elastoplastic Cauchy stress tensor.",
            ),
            "von_mises": DerivedQuantitySpec(
                name="von_mises",
                evaluator=lambda u, g, x, p: _vm_sf(u, g, x, None, p),
                stateful_evaluator=_vm_sf,
                description="Von Mises equivalent stress.",
            ),
            "tsai_wu_index": DerivedQuantitySpec(
                name="tsai_wu_index",
                evaluator=lambda u, g, x, p: _tw_sf(u, g, x, None, p),
                stateful_evaluator=_tw_sf,
                description="Dimensionless Tsai-Wu yield index (1.0 at initial yield).",
            ),
            "plastic_strain": DerivedQuantitySpec(
                name="plastic_strain",
                evaluator=lambda u, g, x, p: _ep_sf(u, g, x, None, p),
                stateful_evaluator=_ep_sf,
                description="Symmetric plastic strain tensor.",
            ),
            "equivalent_plastic_strain": DerivedQuantitySpec(
                name="equivalent_plastic_strain",
                evaluator=lambda u, g, x, p: _epbar_sf(u, g, x, None, p),
                stateful_evaluator=_epbar_sf,
                description="Accumulated plastic multiplier.",
            ),
            "strain_energy_density": DerivedQuantitySpec(
                name="strain_energy_density",
                evaluator=lambda u, g, x, p: _energy_sf(u, g, x, None, p),
                stateful_evaluator=_energy_sf,
                description="Stored elastic strain energy density 0.5 * sigma : eps_e.",
            ),
        }
