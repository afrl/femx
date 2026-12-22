"""Associative Hill (1948) orthotropic elastoplasticity with isotropic linear + Voce hardening.

Implemented in 6D Kelvin/Mandel notation in the local material frame using a
closed-form 3x3 normal-subspace block resolvent plus 3 decoupled scalar shear
denominators, reducing the 6D closest-point projection return-mapping at every
quadrature point to an unconditionally convergent 1D monotone scalar Newton solve
with zero ``eigh`` repeated-eigenvalue AD singularities and exact ``vmap(jacfwd)``
consistent elastoplastic tangents.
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


def _inv_3x3(A: jax.Array) -> jax.Array:
    """Exact closed-form adjugate inverse of ``(..., 3, 3)`` matrices."""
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


def _strain_tensor_to_kelvin6(grad_u_q: jax.Array, dim: int) -> jax.Array:
    """Convert ``grad_u_q`` ``(E, Q, D, D)`` to 6D Kelvin strain ``[e11, e22, e33, sqrt2*e12, sqrt2*e23, sqrt2*e13]``."""
    eps = 0.5 * (grad_u_q + jnp.swapaxes(grad_u_q, -1, -2))
    zeros = jnp.zeros(eps.shape[:-2], dtype=jnp.float64)
    if dim == 2:
        return jnp.stack(
            [
                eps[..., 0, 0],
                eps[..., 1, 1],
                zeros,
                _SQRT2 * eps[..., 0, 1],
                zeros,
                zeros,
            ],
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
    """Convert 6D Kelvin vector ``(..., 6)`` to symmetric ``(..., D, D)`` tensor."""
    if dim == 2:
        s11 = v6[..., 0]
        s22 = v6[..., 1]
        s12 = _INV_SQRT2 * v6[..., 3]
        row0 = jnp.stack([s11, s12], axis=-1)
        row1 = jnp.stack([s12, s22], axis=-1)
        return jnp.stack([row0, row1], axis=-2)
    s11, s22, s33 = v6[..., 0], v6[..., 1], v6[..., 2]
    s12 = _INV_SQRT2 * v6[..., 3]
    s23 = _INV_SQRT2 * v6[..., 4]
    s13 = _INV_SQRT2 * v6[..., 5]
    row0 = jnp.stack([s11, s12, s13], axis=-1)
    row1 = jnp.stack([s12, s22, s23], axis=-1)
    row2 = jnp.stack([s13, s23, s33], axis=-1)
    return jnp.stack([row0, row1, row2], axis=-2)


def _kelvin6_rotation_z(angle_deg: jax.Array) -> jax.Array:
    """``(..., 6, 6)`` orthogonal Kelvin rotation matrix for in-plane rotation by ``angle_deg`` about z."""
    th = jnp.deg2rad(angle_deg)
    c = jnp.cos(th)
    s = jnp.sin(th)
    c2 = c * c
    s2 = s * s
    cs = c * s
    r2 = _SQRT2
    z = jnp.zeros_like(c)
    o = jnp.ones_like(c)
    # Maps material-frame Kelvin vector to global-frame Kelvin vector: v_glob = R_k @ v_mat
    row0 = jnp.stack([c2, s2, z, -r2 * cs, z, z], axis=-1)
    row1 = jnp.stack([s2, c2, z, r2 * cs, z, z], axis=-1)
    row2 = jnp.stack([z, z, o, z, z, z], axis=-1)
    row3 = jnp.stack([r2 * cs, -r2 * cs, z, c2 - s2, z, z], axis=-1)
    row4 = jnp.stack([z, z, z, z, c, s], axis=-1)
    row5 = jnp.stack([z, z, z, z, -s, c], axis=-1)
    return jnp.stack([row0, row1, row2, row3, row4, row5], axis=-2)


def _build_material_hill_blocks(
    params: dict[str, jax.Array], n_elem: int | None = None, n_quad: int | None = None
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build material-frame ``(D_norm, C_sh, P_norm, P_sh, R_k)`` (scalar or ``(E, Q, ...)``)."""
    if n_elem is None or n_quad is None:
        E_x = jnp.asarray(params["E_x"], dtype=jnp.float64)
        E_y = jnp.asarray(params["E_y"], dtype=jnp.float64)
        E_z = jnp.asarray(params["E_z"], dtype=jnp.float64)
        nu_xy = jnp.asarray(params["nu_xy"], dtype=jnp.float64)
        nu_yz = jnp.asarray(params["nu_yz"], dtype=jnp.float64)
        nu_xz = jnp.asarray(params["nu_xz"], dtype=jnp.float64)
        G_xy = jnp.asarray(params["G_xy"], dtype=jnp.float64)
        G_yz = jnp.asarray(params["G_yz"], dtype=jnp.float64)
        G_xz = jnp.asarray(params["G_xz"], dtype=jnp.float64)
        F_h = jnp.asarray(params["hill_F"], dtype=jnp.float64)
        G_h = jnp.asarray(params["hill_G"], dtype=jnp.float64)
        H_h = jnp.asarray(params["hill_H"], dtype=jnp.float64)
        L_h = jnp.asarray(params["hill_L"], dtype=jnp.float64)
        M_h = jnp.asarray(params["hill_M"], dtype=jnp.float64)
        N_h = jnp.asarray(params["hill_N"], dtype=jnp.float64)
        ang = jnp.asarray(params["angle_deg"], dtype=jnp.float64)
    else:
        E_x = _broadcast_field(params["E_x"], n_elem, n_quad)
        E_y = _broadcast_field(params["E_y"], n_elem, n_quad)
        E_z = _broadcast_field(params["E_z"], n_elem, n_quad)
        nu_xy = _broadcast_field(params["nu_xy"], n_elem, n_quad)
        nu_yz = _broadcast_field(params["nu_yz"], n_elem, n_quad)
        nu_xz = _broadcast_field(params["nu_xz"], n_elem, n_quad)
        G_xy = _broadcast_field(params["G_xy"], n_elem, n_quad)
        G_yz = _broadcast_field(params["G_yz"], n_elem, n_quad)
        G_xz = _broadcast_field(params["G_xz"], n_elem, n_quad)
        F_h = _broadcast_field(params["hill_F"], n_elem, n_quad)
        G_h = _broadcast_field(params["hill_G"], n_elem, n_quad)
        H_h = _broadcast_field(params["hill_H"], n_elem, n_quad)
        L_h = _broadcast_field(params["hill_L"], n_elem, n_quad)
        M_h = _broadcast_field(params["hill_M"], n_elem, n_quad)
        N_h = _broadcast_field(params["hill_N"], n_elem, n_quad)
        ang = _broadcast_field(params["angle_deg"], n_elem, n_quad)

    s0 = jnp.stack([1.0 / E_x, -nu_xy / E_x, -nu_xz / E_x], axis=-1)
    s1 = jnp.stack([-nu_xy / E_x, 1.0 / E_y, -nu_yz / E_y], axis=-1)
    s2 = jnp.stack([-nu_xz / E_x, -nu_yz / E_y, 1.0 / E_z], axis=-1)
    D_norm = _inv_3x3(jnp.stack([s0, s1, s2], axis=-2))
    C_sh = jnp.stack([2.0 * G_xy, 2.0 * G_yz, 2.0 * G_xz], axis=-1)

    p0 = jnp.stack([G_h + H_h, -H_h, -G_h], axis=-1)
    p1 = jnp.stack([-H_h, F_h + H_h, -F_h], axis=-1)
    p2 = jnp.stack([-G_h, -F_h, F_h + G_h], axis=-1)
    P_norm = jnp.stack([p0, p1, p2], axis=-2)
    P_sh = jnp.stack([N_h, L_h, M_h], axis=-1)

    R_k = _kelvin6_rotation_z(ang)
    return D_norm, C_sh, P_norm, P_sh, R_k


def _build_kelvin_stiffness_and_hill(params: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
    """Build global-frame 6x6 Kelvin elasticity matrix ``C`` and Hill operator ``P``."""
    D_norm, C_sh, P_norm, P_sh, R_k = _build_material_hill_blocks(params)

    C_mat = jnp.zeros(D_norm.shape[:-2] + (6, 6), dtype=jnp.float64)
    C_mat = C_mat.at[..., :3, :3].set(D_norm)
    C_mat = C_mat.at[..., 3, 3].set(C_sh[..., 0])
    C_mat = C_mat.at[..., 4, 4].set(C_sh[..., 1])
    C_mat = C_mat.at[..., 5, 5].set(C_sh[..., 2])

    P_mat = jnp.zeros(P_norm.shape[:-2] + (6, 6), dtype=jnp.float64)
    P_mat = P_mat.at[..., :3, :3].set(P_norm)
    P_mat = P_mat.at[..., 3, 3].set(P_sh[..., 0])
    P_mat = P_mat.at[..., 4, 4].set(P_sh[..., 1])
    P_mat = P_mat.at[..., 5, 5].set(P_sh[..., 2])

    C_glob = jnp.einsum("...ik,...kl,...jl->...ij", R_k, C_mat, R_k)
    P_glob = jnp.einsum("...ik,...kl,...jl->...ij", R_k, P_mat, R_k)
    C_glob = 0.5 * (C_glob + jnp.swapaxes(C_glob, -1, -2))
    P_glob = 0.5 * (P_glob + jnp.swapaxes(P_glob, -1, -2))
    return C_glob, P_glob


def _yield_stress_and_slope(
    epbar: jax.Array,
    sigma_y0: jax.Array,
    H_iso: jax.Array,
    sigma_inf: jax.Array,
    delta_voce: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    exp_term = jnp.exp(-delta_voce * epbar)
    sat = sigma_inf - sigma_y0
    sy = sigma_y0 + H_iso * epbar + sat * (1.0 - exp_term)
    dsy = H_iso + sat * delta_voce * exp_term
    return sy, dsy


class OrthotropicPlasticity(PhysicsModel):
    """Small-strain associative Hill (1948) orthotropic elastoplasticity.

    Supports 2D plane strain (``dim=2, formulation="plane_strain"``) and 3D
    (``dim=3, formulation="3d"``) with linear + Voce isotropic hardening and
    optional in-plane material rotation ``angle_deg``.

    The isotropic von Mises (J2) special case is available via
    :meth:`OrthotropicPlasticity.isotropic`.
    """

    is_linear: bool = False
    is_symmetric: bool = True
    is_stateful: bool = True

    def __init__(
        self,
        *,
        E_x: float | jax.Array,
        E_y: float | jax.Array,
        E_z: float | jax.Array,
        nu_xy: float | jax.Array,
        nu_yz: float | jax.Array,
        nu_xz: float | jax.Array,
        G_xy: float | jax.Array,
        G_yz: float | jax.Array,
        G_xz: float | jax.Array,
        sigma_y0: float | jax.Array,
        H_iso: float | jax.Array = 0.0,
        sigma_inf: float | jax.Array | None = None,
        delta_voce: float | jax.Array = 0.0,
        hill_F: float | jax.Array = 0.5,
        hill_G: float | jax.Array = 0.5,
        hill_H: float | jax.Array = 0.5,
        hill_L: float | jax.Array = 1.5,
        hill_M: float | jax.Array = 1.5,
        hill_N: float | jax.Array = 1.5,
        angle_deg: float | jax.Array = 0.0,
        dim: int = 2,
        formulation: Literal["plane_strain", "3d"] | None = None,
        return_map_iters: int = 12,
    ) -> None:
        if dim not in (2, 3):
            raise ValueError(f"OrthotropicPlasticity supports dim=2 or dim=3, got {dim}.")
        expected_form = "plane_strain" if dim == 2 else "3d"
        if formulation is None:
            formulation = expected_form
        if formulation != expected_form:
            raise ValueError(
                f"OrthotropicPlasticity for dim={dim} requires formulation='{expected_form}', "
                f"got '{formulation}'."
            )

        self.dim = int(dim)
        self.n_components = int(dim)
        self.formulation = formulation
        self._return_map_iters = int(return_map_iters)

        sy0 = jnp.asarray(sigma_y0, dtype=jnp.float64)
        s_inf = sy0 if sigma_inf is None else jnp.asarray(sigma_inf, dtype=jnp.float64)
        params = {
            "E_x": jnp.asarray(E_x, dtype=jnp.float64),
            "E_y": jnp.asarray(E_y, dtype=jnp.float64),
            "E_z": jnp.asarray(E_z, dtype=jnp.float64),
            "nu_xy": jnp.asarray(nu_xy, dtype=jnp.float64),
            "nu_yz": jnp.asarray(nu_yz, dtype=jnp.float64),
            "nu_xz": jnp.asarray(nu_xz, dtype=jnp.float64),
            "G_xy": jnp.asarray(G_xy, dtype=jnp.float64),
            "G_yz": jnp.asarray(G_yz, dtype=jnp.float64),
            "G_xz": jnp.asarray(G_xz, dtype=jnp.float64),
            "sigma_y0": sy0,
            "H_iso": jnp.asarray(H_iso, dtype=jnp.float64),
            "sigma_inf": s_inf,
            "delta_voce": jnp.asarray(delta_voce, dtype=jnp.float64),
            "hill_F": jnp.asarray(hill_F, dtype=jnp.float64),
            "hill_G": jnp.asarray(hill_G, dtype=jnp.float64),
            "hill_H": jnp.asarray(hill_H, dtype=jnp.float64),
            "hill_L": jnp.asarray(hill_L, dtype=jnp.float64),
            "hill_M": jnp.asarray(hill_M, dtype=jnp.float64),
            "hill_N": jnp.asarray(hill_N, dtype=jnp.float64),
            "angle_deg": jnp.asarray(angle_deg, dtype=jnp.float64),
        }

        if all(_is_concrete(v) and v.ndim == 0 for v in params.values()):
            for k in ("E_x", "E_y", "E_z", "G_xy", "G_yz", "G_xz", "sigma_y0"):
                if float(params[k]) <= 0.0:
                    raise ValueError(f"{k} must be strictly positive, got {float(params[k])}.")
            if float(params["H_iso"]) < 0.0 or float(params["delta_voce"]) < 0.0:
                raise ValueError("Hardening parameters H_iso and delta_voce must be >= 0.")
            C_np, P_np = _build_kelvin_stiffness_and_hill(params)
            if float(np.min(np.linalg.eigvalsh(np.asarray(C_np)))) <= 0.0:
                raise ValueError("Orthotropic elasticity stiffness matrix C is not positive definite.")
            p_eigs = np.sort(np.linalg.eigvalsh(np.asarray(P_np)))
            # Hydrostatic mode gives 1 zero eigenvalue; the remaining 5 deviatoric modes must be > 0.
            if float(p_eigs[1]) <= 0.0:
                raise ValueError(
                    "Hill (1948) yield operator P must be strictly positive on deviatoric stresses."
                )

        self._default_params = params

    @classmethod
    def isotropic(
        cls,
        *,
        E: float | jax.Array,
        nu: float | jax.Array,
        sigma_y0: float | jax.Array,
        H_iso: float | jax.Array = 0.0,
        sigma_inf: float | jax.Array | None = None,
        delta_voce: float | jax.Array = 0.0,
        dim: int = 2,
        formulation: Literal["plane_strain", "3d"] | None = None,
    ) -> OrthotropicPlasticity:
        """Construct isotropic J2 (von Mises) elastoplasticity as a Hill special case."""
        G = jnp.asarray(E, dtype=jnp.float64) / (2.0 * (1.0 + jnp.asarray(nu, dtype=jnp.float64)))
        return cls(
            E_x=E,
            E_y=E,
            E_z=E,
            nu_xy=nu,
            nu_yz=nu,
            nu_xz=nu,
            G_xy=G,
            G_yz=G,
            G_xz=G,
            sigma_y0=sigma_y0,
            H_iso=H_iso,
            sigma_inf=sigma_inf,
            delta_voce=delta_voce,
            hill_F=0.5,
            hill_G=0.5,
            hill_H=0.5,
            hill_L=1.5,
            hill_M=1.5,
            hill_N=1.5,
            angle_deg=0.0,
            dim=dim,
            formulation=formulation,
        )

    @classmethod
    def from_yield_ratios(
        cls,
        *,
        E_x: float | jax.Array,
        E_y: float | jax.Array,
        E_z: float | jax.Array,
        nu_xy: float | jax.Array,
        nu_yz: float | jax.Array,
        nu_xz: float | jax.Array,
        G_xy: float | jax.Array,
        G_yz: float | jax.Array,
        G_xz: float | jax.Array,
        sigma_y0: float | jax.Array,
        R11: float = 1.0,
        R22: float = 1.0,
        R33: float = 1.0,
        R12: float = 1.0,
        R23: float = 1.0,
        R13: float = 1.0,
        H_iso: float | jax.Array = 0.0,
        sigma_inf: float | jax.Array | None = None,
        delta_voce: float | jax.Array = 0.0,
        angle_deg: float | jax.Array = 0.0,
        dim: int = 2,
    ) -> OrthotropicPlasticity:
        """Construct Hill (1948) plasticity from standard Abaqus/engineering yield ratios ``R_ij``.

        ``R11 = sigma_y,11 / sigma_y0``, ``R12 = sqrt(3) * tau_y,12 / sigma_y0``, etc.
        """
        inv11 = 1.0 / (R11 * R11)
        inv22 = 1.0 / (R22 * R22)
        inv33 = 1.0 / (R33 * R33)
        F_h = 0.5 * (inv22 + inv33 - inv11)
        G_h = 0.5 * (inv33 + inv11 - inv22)
        H_h = 0.5 * (inv11 + inv22 - inv33)
        L_h = 1.5 / (R23 * R23)
        M_h = 1.5 / (R13 * R13)
        N_h = 1.5 / (R12 * R12)
        return cls(
            E_x=E_x,
            E_y=E_y,
            E_z=E_z,
            nu_xy=nu_xy,
            nu_yz=nu_yz,
            nu_xz=nu_xz,
            G_xy=G_xy,
            G_yz=G_yz,
            G_xz=G_xz,
            sigma_y0=sigma_y0,
            H_iso=H_iso,
            sigma_inf=sigma_inf,
            delta_voce=delta_voce,
            hill_F=F_h,
            hill_G=G_h,
            hill_H=H_h,
            hill_L=L_h,
            hill_M=M_h,
            hill_N=N_h,
            angle_deg=angle_deg,
            dim=dim,
        )

    def default_params(self) -> dict[str, jax.Array]:
        return dict(self._default_params)

    def param_element_axes(self, params: Any, n_elements: int, n_quad: int) -> Any:
        def _leaf_axis(leaf: Any) -> int | None:
            if not isinstance(leaf, (jax.Array, np.ndarray)):
                return None
            if leaf.ndim >= 1 and leaf.shape[0] == n_elements:
                return 0
            return None

        return jax.tree_util.tree_map(_leaf_axis, params)

    def init_state(self, n_elements: int, n_quad: int) -> dict[str, jax.Array]:
        return {
            "eps_p": jnp.zeros((n_elements, n_quad, 6), dtype=jnp.float64),
            "epbar": jnp.zeros((n_elements, n_quad), dtype=jnp.float64),
        }

    def sanitize_projected_state(
        self,
        state: Any,
        params: Any = None,
    ) -> dict[str, jax.Array] | None:
        """Enforce ``epbar >= 0`` and zero volumetric plastic trace across all Hill parameters."""
        del params
        if state is None:
            return None
        eps_p = jnp.asarray(state["eps_p"], dtype=jnp.float64)
        epbar = jnp.maximum(jnp.asarray(state["epbar"], dtype=jnp.float64), 0.0)
        vol_third = jnp.sum(eps_p[..., :3], axis=-1, keepdims=True) / 3.0
        eps_p_dev = eps_p.at[..., :3].set(eps_p[..., :3] - vol_third)
        return {
            "eps_p": eps_p_dev,
            "epbar": epbar,
        }

    def _return_map(
        self,
        grad_u_q: jax.Array,
        state_old: Any,
        params: Any,
    ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
        """Execute ``eigh``-free material-frame Hill return-mapping at all ``(E, Q)`` points.

        Returns ``(sigma6_new, state_new, hill_eq_stress)``.
        """
        p = self._default_params if params is None else params
        n_elem, n_quad = grad_u_q.shape[0], grad_u_q.shape[1]
        st = self.init_state(n_elem, n_quad) if state_old is None else state_old
        eps_p_old = st["eps_p"]  # (E, Q, 6)
        epbar_old = st["epbar"]  # (E, Q)

        D_norm, C_sh, P_norm, P_sh, R_k = _build_material_hill_blocks(p, n_elem, n_quad)
        M_norm = jnp.einsum("eqij,eqjk->eqik", D_norm, P_norm)  # (E, Q, 3, 3)
        lam_sh = C_sh * P_sh  # (E, Q, 3)
        eye3 = jnp.eye(3, dtype=jnp.float64)[None, None, :, :]

        eps6 = _strain_tensor_to_kelvin6(grad_u_q, self.dim)  # (E, Q, 6)
        eps_e_tr_mat = jnp.einsum("eqji,eqj->eqi", R_k, eps6 - eps_p_old)  # (E, Q, 6)
        s_norm_tr = jnp.einsum("eqij,eqj->eqi", D_norm, eps_e_tr_mat[..., :3])  # (E, Q, 3)
        s_sh_tr = C_sh * eps_e_tr_mat[..., 3:]  # (E, Q, 3)
        sig_tr_mat = jnp.concatenate([s_norm_tr, s_sh_tr], axis=-1)

        hill_trial_sq = jnp.einsum("eqi,eqij,eqj->eq", s_norm_tr, P_norm, s_norm_tr) + jnp.sum(
            P_sh * s_sh_tr * s_sh_tr, axis=-1
        )
        hill_trial = _safe_sqrt(hill_trial_sq)

        sy0 = _broadcast_field(p["sigma_y0"], n_elem, n_quad)
        H_iso = _broadcast_field(p["H_iso"], n_elem, n_quad)
        s_inf = _broadcast_field(p["sigma_inf"], n_elem, n_quad)
        d_voce = _broadcast_field(p["delta_voce"], n_elem, n_quad)

        sy_old, _ = _yield_stress_and_slope(epbar_old, sy0, H_iso, s_inf, d_voce)
        plastic = (hill_trial - sy_old) > 1e-12 * jnp.maximum(sy_old, 1.0)

        def _eval_s(beta_cur):
            K3 = eye3 + beta_cur[..., None, None] * M_norm
            K3_inv = _inv_3x3(K3)
            sn = jnp.einsum("eqij,eqj->eqi", K3_inv, s_norm_tr)
            msn = jnp.einsum("eqij,eqj->eqi", M_norm, sn)
            dsn = -jnp.einsum("eqij,eqj->eqi", K3_inv, msn)

            d_sh = 1.0 + beta_cur[..., None] * lam_sh
            ssh = s_sh_tr / d_sh
            dssh = -(lam_sh * s_sh_tr) / (d_sh * d_sh)
            return sn, dsn, ssh, dssh

        def _newton_body(_, beta_cur):
            sn, dsn, ssh, dssh = _eval_s(beta_cur)
            sb_sq = jnp.einsum("eqi,eqij,eqj->eq", sn, P_norm, sn) + jnp.sum(
                P_sh * ssh * ssh, axis=-1
            )
            safe_sb = jnp.sqrt(jnp.where(plastic, jnp.maximum(sb_sq, 1e-30), 1.0))
            dsb_num = jnp.einsum("eqi,eqij,eqj->eq", sn, P_norm, dsn) + jnp.sum(
                P_sh * ssh * dssh, axis=-1
            )
            dsb_dbeta = dsb_num / safe_sb
            dgam = beta_cur * safe_sb
            ddgam_dbeta = safe_sb + beta_cur * dsb_dbeta
            sy_cur, dsy_dep = _yield_stress_and_slope(
                epbar_old + dgam, sy0, H_iso, s_inf, d_voce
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

        # Single unconstrained Newton polish from converged stop_gradient root gives
        # exact Implicit Function Theorem derivatives with zero loop-unrolling overhead.
        def _polish(beta_cur):
            sn, dsn, ssh, dssh = _eval_s(beta_cur)
            sb_sq = jnp.einsum("eqi,eqij,eqj->eq", sn, P_norm, sn) + jnp.sum(
                P_sh * ssh * ssh, axis=-1
            )
            safe_sb = jnp.sqrt(jnp.where(plastic, jnp.maximum(sb_sq, 1e-30), 1.0))
            dsb_num = jnp.einsum("eqi,eqij,eqj->eq", sn, P_norm, dsn) + jnp.sum(
                P_sh * ssh * dssh, axis=-1
            )
            dsb_dbeta = dsb_num / safe_sb
            dgam = beta_cur * safe_sb
            ddgam_dbeta = safe_sb + beta_cur * dsb_dbeta
            sy_cur, dsy_dep = _yield_stress_and_slope(
                epbar_old + dgam, sy0, H_iso, s_inf, d_voce
            )
            r_val = safe_sb - sy_cur
            dr_val = dsb_dbeta - dsy_dep * ddgam_dbeta
            safe_dr = jnp.where(plastic & (jnp.abs(dr_val) > 1e-30), dr_val, -1.0)
            return jnp.where(plastic, beta_cur - r_val / safe_dr, 0.0)

        beta_eff = _polish(beta_loop)
        sn_new, _, ssh_new, _ = _eval_s(beta_eff)

        sig_mat_cand = jnp.concatenate([sn_new, ssh_new], axis=-1)
        sig_mat_new = jnp.where(plastic[..., None], sig_mat_cand, sig_tr_mat)
        sig6_new = jnp.einsum("eqij,eqj->eqi", R_k, sig_mat_new)

        sb_new_sq = jnp.einsum("eqi,eqij,eqj->eq", sn_new, P_norm, sn_new) + jnp.sum(
            P_sh * ssh_new * ssh_new, axis=-1
        )
        hill_new = jnp.where(plastic, _safe_sqrt(sb_new_sq), hill_trial)
        d_epbar = jnp.where(plastic, beta_eff * hill_new, 0.0)

        d_ep_norm = beta_eff[..., None] * jnp.einsum("eqij,eqj->eqi", P_norm, sn_new)
        d_ep_sh = beta_eff[..., None] * P_sh * ssh_new
        d_eps_p_mat = jnp.where(
            plastic[..., None], jnp.concatenate([d_ep_norm, d_ep_sh], axis=-1), 0.0
        )
        d_eps_p = jnp.einsum("eqij,eqj->eqi", R_k, d_eps_p_mat)

        state_new = {
            "eps_p": eps_p_old + d_eps_p,
            "epbar": epbar_old + d_epbar,
        }
        return sig6_new, state_new, hill_new

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[None, jax.Array]:
        sig6, _, _ = self._return_map(grad_u_q, None, params)
        return None, _kelvin6_to_tensor(sig6, self.dim)

    def constitutive_update(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        state_old: Any,
        params: Any,
    ) -> tuple[None, jax.Array, dict[str, jax.Array]]:
        sig6, state_new, _ = self._return_map(grad_u_q, state_old, params)
        return None, _kelvin6_to_tensor(sig6, self.dim), state_new

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        def _strain(u_q, grad_u_q, x_q, params):
            return 0.5 * (grad_u_q + jnp.swapaxes(grad_u_q, -1, -2))

        def _post_commit_stress6_and_hill(grad_u_q, state, params):
            p = self._default_params if params is None else params
            eps6 = _strain_tensor_to_kelvin6(grad_u_q, self.dim)
            if state is None:
                sig6, st_1, hs = self._return_map(grad_u_q, None, p)
                return sig6, eps6 - st_1["eps_p"], hs
            n_elem, n_quad = grad_u_q.shape[0], grad_u_q.shape[1]
            D_norm, C_sh, P_norm, P_sh, R_k = _build_material_hill_blocks(p, n_elem, n_quad)
            eps_e_glob = eps6 - state["eps_p"]
            eps_e_mat = jnp.einsum("eqji,eqj->eqi", R_k, eps_e_glob)
            sn = jnp.einsum("eqij,eqj->eqi", D_norm, eps_e_mat[..., :3])
            ssh = C_sh * eps_e_mat[..., 3:]
            sig_mat = jnp.concatenate([sn, ssh], axis=-1)
            sig6 = jnp.einsum("eqij,eqj->eqi", R_k, sig_mat)
            hs_sq = jnp.einsum("eqi,eqij,eqj->eq", sn, P_norm, sn) + jnp.sum(
                P_sh * ssh * ssh, axis=-1
            )
            return sig6, eps_e_glob, _safe_sqrt(hs_sq)

        def _stress_sf(u_q, grad_u_q, x_q, state, params):
            sig6, _, _ = _post_commit_stress6_and_hill(grad_u_q, state, params)
            return _kelvin6_to_tensor(sig6, self.dim)

        def _von_mises_sf(u_q, grad_u_q, x_q, state, params):
            s6, _, _ = _post_commit_stress6_and_hill(grad_u_q, state, params)
            s11, s22, s33 = s6[..., 0], s6[..., 1], s6[..., 2]
            s12 = _INV_SQRT2 * s6[..., 3]
            s23 = _INV_SQRT2 * s6[..., 4]
            s13 = _INV_SQRT2 * s6[..., 5]
            vm2 = 0.5 * ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2) + 3.0 * (
                s12**2 + s23**2 + s13**2
            )
            return _safe_sqrt(vm2)

        def _hill_stress_sf(u_q, grad_u_q, x_q, state, params):
            _, _, hs = _post_commit_stress6_and_hill(grad_u_q, state, params)
            return hs

        def _plastic_strain_sf(u_q, grad_u_q, x_q, state, params):
            if state is None:
                _, st_1, _ = self._return_map(grad_u_q, None, params)
                return _kelvin6_to_tensor(st_1["eps_p"], self.dim)
            return _kelvin6_to_tensor(state["eps_p"], self.dim)

        def _epbar_sf(u_q, grad_u_q, x_q, state, params):
            if state is None:
                _, st_1, _ = self._return_map(grad_u_q, None, params)
                return st_1["epbar"]
            return state["epbar"]

        def _strain_energy_sf(u_q, grad_u_q, x_q, state, params):
            sig6, eps_e, _ = _post_commit_stress6_and_hill(grad_u_q, state, params)
            return 0.5 * jnp.sum(sig6 * eps_e, axis=-1)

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
            "hill_stress": DerivedQuantitySpec(
                name="hill_stress",
                evaluator=lambda u, g, x, p: _hill_stress_sf(u, g, x, None, p),
                stateful_evaluator=_hill_stress_sf,
                description="Hill (1948) orthotropic equivalent stress.",
            ),
            "plastic_strain": DerivedQuantitySpec(
                name="plastic_strain",
                evaluator=lambda u, g, x, p: _plastic_strain_sf(u, g, x, None, p),
                stateful_evaluator=_plastic_strain_sf,
                description="Symmetric plastic strain tensor.",
            ),
            "equivalent_plastic_strain": DerivedQuantitySpec(
                name="equivalent_plastic_strain",
                evaluator=lambda u, g, x, p: _epbar_sf(u, g, x, None, p),
                stateful_evaluator=_epbar_sf,
                description="Work-equivalent accumulated plastic strain epbar.",
            ),
            "strain_energy_density": DerivedQuantitySpec(
                name="strain_energy_density",
                evaluator=lambda u, g, x, p: _strain_energy_sf(u, g, x, None, p),
                stateful_evaluator=_strain_energy_sf,
                description="Stored elastic strain energy density 0.5 * sigma : eps_e.",
            ),
        }
