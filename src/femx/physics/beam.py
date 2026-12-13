"""3D linear, Bhamidipati frozen-frame, and variational corotational beam elements (Euler-Bernoulli & Timoshenko)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from .base import DerivedQuantitySpec, PhysicsModel

BeamFormulation = Literal["linear", "bhamidipati", "corotational"]
_VALID_BEAM_FORMULATIONS: tuple[str, ...] = ("linear", "bhamidipati", "corotational")


class BeamDof(IntEnum):
    """Per-node 6-DOF ordering for 3D structural beam elements."""

    U_X = 0
    U_Y = 1
    U_Z = 2
    THETA_X = 3
    THETA_Y = 4
    THETA_Z = 5


@dataclass(frozen=True)
class BeamSection:
    """Geometric cross-section properties for 3D beam elements."""

    A: float
    Iy: float
    Iz: float
    J: float

    @classmethod
    def circular(cls, diameter: float) -> BeamSection:
        """Solid circular cross-section of given ``diameter``."""
        d = float(diameter)
        if d <= 0.0:
            raise ValueError(f"Beam diameter must be positive, got {diameter}.")
        area = 0.25 * math.pi * d * d
        inertia = (math.pi * (d**4)) / 64.0
        return cls(A=area, Iy=inertia, Iz=inertia, J=2.0 * inertia)

    @classmethod
    def rectangular(cls, width: float, height: float) -> BeamSection:
        """Solid rectangular cross-section with ``width`` along local y and ``height`` along local z."""
        b = float(width)
        h = float(height)
        if b <= 0.0 or h <= 0.0:
            raise ValueError(
                f"Rectangular beam width and height must be positive, got ({width}, {height})."
            )
        area = b * h
        Iy = (b * (h**3)) / 12.0
        Iz = (h * (b**3)) / 12.0
        # Exact Saint-Venant torsion constant for rectangular cross-sections.
        a_long = max(b, h)
        c_short = min(b, h)
        series = sum(
            math.tanh(0.5 * (2 * n + 1) * math.pi * a_long / c_short) / ((2 * n + 1) ** 5)
            for n in range(8)
        )
        J_sv = a_long * (c_short**3) * (
            (1.0 / 3.0) - (64.0 / (math.pi**5)) * (c_short / a_long) * series
        )
        return cls(A=area, Iy=Iy, Iz=Iz, J=J_sv)


def _is_concrete_zero(val: Any) -> bool:
    if isinstance(val, jax.core.Tracer):
        return False
    arr = np.asarray(val, dtype=np.float64)
    return bool(np.all(arr == 0.0))


def _broadcast_elem_param(val: Any, n_elem: int) -> jax.Array:
    arr = jnp.asarray(val, dtype=jnp.float64)
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, (n_elem,))
    if arr.shape == (n_elem,):
        return arr
    if arr.size == 1:
        return jnp.broadcast_to(arr.reshape(()), (n_elem,))
    if arr.shape[0] == n_elem and arr.size == n_elem:
        return arr.reshape(n_elem)
    raise ValueError(
        f"Expected scalar or per-element ({n_elem},) beam parameter, got shape {arr.shape}."
    )


def compute_frozen_frame_triad(x_nd: jax.Array | np.ndarray) -> jax.Array:
    """Construct orthonormal local frame triad ``R_loc = [e1, e2, e3]^T`` from reference endpoints.

    Supports both single-element ``(2, 3) -> (3, 3)`` and batched ``(E, 2, 3) -> (E, 3, 3)`` inputs.
    Uses ``stop_gradient`` on ``x_nd`` so displacement derivatives never perturb the reference frame.
    """
    x_ref = jax.lax.stop_gradient(jnp.asarray(x_nd, dtype=jnp.float64))
    single = x_ref.ndim == 2
    if single:
        x_ref = x_ref[None, :, :]
    if x_ref.ndim != 3 or x_ref.shape[1] != 2 or x_ref.shape[2] != 3:
        raise ValueError(f"Expected x_nd of shape (2, 3) or (E, 2, 3), got {x_nd.shape}.")

    dx_ref = x_ref[:, 1, :] - x_ref[:, 0, :]  # (E, 3)
    L_ref = jnp.sqrt(jnp.maximum(jnp.sum(dx_ref * dx_ref, axis=-1, keepdims=True), 1e-60))
    e1 = dx_ref / L_ref

    z_up = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float64)
    y_up = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float64)
    use_z = (jnp.abs(e1[:, 2]) < 0.9)[:, None]
    p = jnp.where(use_z, z_up[None, :], y_up[None, :])

    p_cross_e1 = jnp.cross(p, e1)
    norm_p = jnp.sqrt(
        jnp.maximum(jnp.sum(p_cross_e1 * p_cross_e1, axis=-1, keepdims=True), 1e-60)
    )
    e2 = p_cross_e1 / norm_p
    e3 = jnp.cross(e1, e2)
    R_loc = jnp.stack([e1, e2, e3], axis=1)  # (E, 3, 3), rows are e1, e2, e3
    return R_loc[0] if single else R_loc


def _skew(v: jax.Array) -> jax.Array:
    """Skew-symmetric matrix ``hat(v)`` for ``v`` of shape ``(3,)``."""
    z = jnp.zeros((), dtype=v.dtype)
    return jnp.array(
        [
            [z, -v[2], v[1]],
            [v[2], z, -v[0]],
            [-v[1], v[0], z],
        ],
        dtype=v.dtype,
    )


def _rodrigues_exp(theta: jax.Array) -> jax.Array:
    """Singularity-free ``SO(3)`` exponential map ``exp(hat(theta))`` with analytic Taylor branch at ``0``."""
    s = jnp.dot(theta, theta)
    ang_safe = jnp.sqrt(jnp.maximum(s, 1e-24))

    c1_taylor = 1.0 - s / 6.0 + (s * s) / 120.0 - (s * s * s) / 5040.0
    c2_taylor = 0.5 - s / 24.0 + (s * s) / 720.0 - (s * s * s) / 40320.0

    c1 = jnp.where(s > 1e-8, jnp.sin(ang_safe) / ang_safe, c1_taylor)
    c2 = jnp.where(s > 1e-8, (1.0 - jnp.cos(ang_safe)) / (ang_safe * ang_safe), c2_taylor)

    # Use hat(theta)^2 = theta @ theta^T - ||theta||^2 I_3 to avoid 3x3 matmul.
    eye3 = jnp.eye(3, dtype=theta.dtype)
    W2 = jnp.outer(theta, theta) - s * eye3
    return eye3 + c1 * _skew(theta) + c2 * W2


def _so3_log(R: jax.Array) -> jax.Array:
    """Smooth ``SO(3)`` logarithmic map returning axial vector ``theta`` for ``||theta|| < pi``."""
    v = 0.5 * jnp.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=R.dtype,
    )
    one_plus_c = jnp.maximum(1.0 + 0.5 * (jnp.trace(R) - 1.0), 1e-12)
    v_tan = v / one_plus_c  # tan(theta / 2) * axis
    q = jnp.dot(v_tan, v_tan)
    r_safe = jnp.sqrt(jnp.maximum(q, 1e-24))

    scale_taylor = 2.0 * (1.0 - q / 3.0 + (q * q) / 5.0 - (q * q * q) / 7.0)
    scale_trig = (2.0 * jnp.arctan(r_safe)) / r_safe
    return jnp.where(q > 1e-8, scale_trig, scale_taylor) * v_tan


def beam_local_stiffness(
    E: jax.Array | float,
    G: jax.Array | float,
    A: jax.Array | float,
    Iy: jax.Array | float,
    Iz: jax.Array | float,
    J: jax.Array | float,
    L: jax.Array | float,
    *,
    kappa_shear: float | None = None,
) -> jax.Array:
    """Construct exact ``12x12`` (or ``(E, 12, 12)``) local Euler-Bernoulli or Timoshenko stiffness.

    Local nodal DOF ordering: ``[u_x, u_y, u_z, theta_x, theta_y, theta_z]`` at nodes 0 and 1.
    """
    E_a = jnp.asarray(E, dtype=jnp.float64)
    G_a = jnp.asarray(G, dtype=jnp.float64)
    A_a = jnp.asarray(A, dtype=jnp.float64)
    Iy_a = jnp.asarray(Iy, dtype=jnp.float64)
    Iz_a = jnp.asarray(Iz, dtype=jnp.float64)
    J_a = jnp.asarray(J, dtype=jnp.float64)
    L_a = jnp.asarray(L, dtype=jnp.float64)

    scalar = (
        E_a.ndim == 0
        and G_a.ndim == 0
        and A_a.ndim == 0
        and Iy_a.ndim == 0
        and Iz_a.ndim == 0
        and J_a.ndim == 0
        and L_a.ndim == 0
    )
    if scalar:
        E_a, G_a, A_a, Iy_a, Iz_a, J_a, L_a = (
            x[None] for x in (E_a, G_a, A_a, Iy_a, Iz_a, J_a, L_a)
        )

    n_elem = L_a.shape[0]
    L2 = L_a * L_a
    L3 = L2 * L_a

    if kappa_shear is None:
        phi_y = jnp.zeros_like(L_a)
        phi_z = jnp.zeros_like(L_a)
    else:
        ks = float(kappa_shear)
        if ks <= 0.0:
            raise ValueError(f"kappa_shear must be positive when provided, got {kappa_shear}.")
        kGA = jnp.maximum(ks * G_a * A_a, 1e-60)
        phi_z = (12.0 * E_a * Iz_a) / (kGA * L2)
        phi_y = (12.0 * E_a * Iy_a) / (kGA * L2)

    denom_z = (1.0 + phi_z) * L3
    denom_y = (1.0 + phi_y) * L3

    k_ax = E_a * A_a / L_a
    k_tor = G_a * J_a / L_a

    kz_12 = 12.0 * E_a * Iz_a / denom_z
    kz_6 = 6.0 * E_a * Iz_a * L_a / denom_z
    kz_4 = (4.0 + phi_z) * E_a * Iz_a * L2 / denom_z
    kz_2 = (2.0 - phi_z) * E_a * Iz_a * L2 / denom_z

    ky_12 = 12.0 * E_a * Iy_a / denom_y
    ky_6 = 6.0 * E_a * Iy_a * L_a / denom_y
    ky_4 = (4.0 + phi_y) * E_a * Iy_a * L2 / denom_y
    ky_2 = (2.0 - phi_y) * E_a * Iy_a * L2 / denom_y

    K = jnp.zeros((n_elem, 12, 12), dtype=jnp.float64)
    # Axial (0, 6)
    K = K.at[:, 0, 0].set(k_ax).at[:, 0, 6].set(-k_ax).at[:, 6, 0].set(-k_ax).at[:, 6, 6].set(k_ax)
    # Torsion (3, 9)
    K = (
        K.at[:, 3, 3]
        .set(k_tor)
        .at[:, 3, 9]
        .set(-k_tor)
        .at[:, 9, 3]
        .set(-k_tor)
        .at[:, 9, 9]
        .set(k_tor)
    )
    # Bending in local (x, y) around z: DOFs (1, 5, 7, 11)
    K = (
        K.at[:, 1, 1]
        .set(kz_12)
        .at[:, 1, 5]
        .set(kz_6)
        .at[:, 1, 7]
        .set(-kz_12)
        .at[:, 1, 11]
        .set(kz_6)
        .at[:, 5, 1]
        .set(kz_6)
        .at[:, 5, 5]
        .set(kz_4)
        .at[:, 5, 7]
        .set(-kz_6)
        .at[:, 5, 11]
        .set(kz_2)
        .at[:, 7, 1]
        .set(-kz_12)
        .at[:, 7, 5]
        .set(-kz_6)
        .at[:, 7, 7]
        .set(kz_12)
        .at[:, 7, 11]
        .set(-kz_6)
        .at[:, 11, 1]
        .set(kz_6)
        .at[:, 11, 5]
        .set(kz_2)
        .at[:, 11, 7]
        .set(-kz_6)
        .at[:, 11, 11]
        .set(kz_4)
    )
    # Bending in local (x, z) around y: DOFs (2, 4, 8, 10)
    K = (
        K.at[:, 2, 2]
        .set(ky_12)
        .at[:, 2, 4]
        .set(-ky_6)
        .at[:, 2, 8]
        .set(-ky_12)
        .at[:, 2, 10]
        .set(-ky_6)
        .at[:, 4, 2]
        .set(-ky_6)
        .at[:, 4, 4]
        .set(ky_4)
        .at[:, 4, 8]
        .set(ky_6)
        .at[:, 4, 10]
        .set(ky_2)
        .at[:, 8, 2]
        .set(-ky_12)
        .at[:, 8, 4]
        .set(ky_6)
        .at[:, 8, 8]
        .set(ky_12)
        .at[:, 8, 10]
        .set(ky_6)
        .at[:, 10, 2]
        .set(-ky_6)
        .at[:, 10, 4]
        .set(ky_2)
        .at[:, 10, 8]
        .set(ky_6)
        .at[:, 10, 10]
        .set(ky_4)
    )
    return K[0] if scalar else K


def _bhamidipati_quadrature_bending_torsion_force(
    E: jax.Array,
    G: jax.Array,
    Iy: jax.Array,
    Iz: jax.Array,
    J: jax.Array,
    L: jax.Array,
    d_loc: jax.Array,
) -> jax.Array:
    """2-point Gauss quadrature local bending + torsion internal force ``(E, 12)`` on ``[0, 1]``."""
    inv_sqrt3 = 1.0 / math.sqrt(3.0)
    xi_q = jnp.array([0.5 - 0.5 * inv_sqrt3, 0.5 + 0.5 * inv_sqrt3], dtype=jnp.float64)
    w_q = jnp.array([0.5, 0.5], dtype=jnp.float64)

    L2 = L * L  # (E,)
    inv_L = 1.0 / L
    inv_L2 = 1.0 / L2
    D_diag = jnp.stack([E * Iz, E * Iy, G * J], axis=-1)  # (E, 3)

    f_acc = jnp.zeros_like(d_loc)
    for q in range(2):
        xi = xi_q[q]
        w = w_q[q]
        H1_pp = -6.0 + 12.0 * xi
        H2_pp = -4.0 + 6.0 * xi
        H3_pp = 6.0 - 12.0 * xi
        H4_pp = -2.0 + 6.0 * xi

        z = jnp.zeros_like(L)
        B0 = jnp.stack(
            [
                z,
                H1_pp * inv_L2,
                z,
                z,
                z,
                H2_pp * inv_L,
                z,
                H3_pp * inv_L2,
                z,
                z,
                z,
                H4_pp * inv_L,
            ],
            axis=-1,
        )
        B1 = jnp.stack(
            [
                z,
                z,
                H1_pp * inv_L2,
                z,
                -H2_pp * inv_L,
                z,
                z,
                z,
                H3_pp * inv_L2,
                z,
                -H4_pp * inv_L,
                z,
            ],
            axis=-1,
        )
        B2 = jnp.stack(
            [z, z, z, -inv_L, z, z, z, z, z, inv_L, z, z],
            axis=-1,
        )
        B = jnp.stack([B0, B1, B2], axis=1)  # (E, 3, 12)
        gen_strain = jnp.einsum("esj,ej->es", B, d_loc)  # (E, 3)
        gen_stress = D_diag * gen_strain  # (E, 3)
        f_acc = f_acc + (w * L)[:, None] * jnp.einsum("esj,es->ej", B, gen_stress)
    return f_acc


def _rotate_12_to_local(R_loc: jax.Array, vec_12: jax.Array) -> jax.Array:
    """Apply ``diag(R_loc, R_loc, R_loc, R_loc)`` to ``(E, 12)``."""
    v4 = vec_12.reshape(vec_12.shape[0], 4, 3)
    return jnp.einsum("eij,ebj->ebi", R_loc, v4).reshape(vec_12.shape[0], 12)


def _rotate_12_to_global(R_loc: jax.Array, vec_12_loc: jax.Array) -> jax.Array:
    """Apply ``diag(R_loc^T, R_loc^T, R_loc^T, R_loc^T)`` to ``(E, 12)``."""
    v4 = vec_12_loc.reshape(vec_12_loc.shape[0], 4, 3)
    return jnp.einsum("eji,ebj->ebi", R_loc, v4).reshape(vec_12_loc.shape[0], 12)


def _rotate_K12_to_global(R_loc: jax.Array, K_loc: jax.Array) -> jax.Array:
    """Compute ``T^T K_loc T`` for ``K_loc`` of shape ``(E, 12, 12)`` and ``R_loc`` of shape ``(E, 3, 3)``."""
    n_elem = K_loc.shape[0]
    K_blk = K_loc.reshape(n_elem, 4, 3, 4, 3)
    K_glob = jnp.einsum("eia,ebicd,edj->ebacj", R_loc, K_blk, R_loc)
    return K_glob.reshape(n_elem, 12, 12)


def _corotational_deformational_kinematics(
    u_el_12: jax.Array,
    x_el_23: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return ``(L0, L_cur, th_loc0, th_loc1)`` in the geodesic corotated chord frame."""
    R_ref = compute_frozen_frame_triad(x_el_23)  # (3, 3), rows = e1_0, e2_0, e3_0
    E0 = R_ref.T  # columns = [e1_0, e2_0, e3_0]

    dx_ref = jax.lax.stop_gradient(x_el_23[1] - x_el_23[0])
    L0 = jnp.sqrt(jnp.maximum(jnp.dot(dx_ref, dx_ref), 1e-60))

    u0 = u_el_12[0:3]
    th0 = u_el_12[3:6]
    u1 = u_el_12[6:9]
    th1 = u_el_12[9:12]

    dx_cur = dx_ref + (u1 - u0)
    L_cur = jnp.sqrt(jnp.maximum(jnp.dot(dx_cur, dx_cur), 1e-60))
    r1 = dx_cur / L_cur

    E_cur0 = _rodrigues_exp(th0) @ E0
    E_cur1 = _rodrigues_exp(th1) @ E0

    # Midpoint nodal triad on SO(3) transported onto deformed chord r1 via Crisfield smallest-rotation.
    E_mid = _rodrigues_exp(0.5 * (th0 + th1)) @ E0
    e1_m = E_mid[:, 0]
    e2_m = E_mid[:, 1]
    e3_m = E_mid[:, 2]
    one_plus_c = jnp.maximum(1.0 + jnp.dot(e1_m, r1), 1e-12)
    sum_axis = e1_m + r1
    r2 = e2_m - (jnp.dot(e2_m, r1) / one_plus_c) * sum_axis
    r3 = e3_m - (jnp.dot(e3_m, r1) / one_plus_c) * sum_axis
    E_r = jnp.stack([r1, r2, r3], axis=1)

    th_loc0 = _so3_log(E_r.T @ E_cur0)
    th_loc1 = _so3_log(E_r.T @ E_cur1)
    return L0, L_cur, th_loc0, th_loc1


class Beam3DPhysics(PhysicsModel):
    """3D 2-node structural beam physics (6 DOFs/node: ``[u_x, u_y, u_z, theta_x, theta_y, theta_z]``).

    Supports:
    - ``formulation="linear"``: analytical ``12x12`` local Euler-Bernoulli or Timoshenko
      stiffness rotated via :func:`compute_frozen_frame_triad` (``is_linear=True`` when
      ``pre_strain == 0``, ``is_symmetric=True``).
    - ``formulation="bhamidipati"``: frozen-triad 2-point Gauss cubic Hermite bending +
      torsion + Green-Lagrange axial force along deformed chord (``is_linear=False``,
      ``is_symmetric=False``).
    - ``formulation="corotational"``: 3D geodesic corotational beam kinematics derived
      from a scalar element strain energy :math:`\\Pi_e(\\mathbf{u}_e, \\mathbf{x}_e)` via
      ``jax.grad``, yielding strictly symmetric tangents :math:`\\mathbf{K}_e = \\mathbf{K}_e^T`
      (``is_linear=False``, ``is_symmetric=True``) and accurate finite-rotation elastica roll-up.
    """

    uses_element_kernel: bool = True
    is_stateful: bool = False

    def __init__(
        self,
        E: float | np.ndarray | jax.Array = 1.0,
        G: float | np.ndarray | jax.Array | None = None,
        *,
        nu: float | np.ndarray | jax.Array = 0.3,
        section: BeamSection | None = None,
        A: float | np.ndarray | jax.Array | None = None,
        Iy: float | np.ndarray | jax.Array | None = None,
        Iz: float | np.ndarray | jax.Array | None = None,
        J: float | np.ndarray | jax.Array | None = None,
        pre_strain: float | np.ndarray | jax.Array = 0.0,
        kappa_shear: float | None = None,
        formulation: BeamFormulation = "corotational",
    ) -> None:
        if formulation not in _VALID_BEAM_FORMULATIONS:
            raise ValueError(
                f"Unsupported beam formulation={formulation!r}; expected one of {_VALID_BEAM_FORMULATIONS}."
            )
        if kappa_shear is not None and float(kappa_shear) <= 0.0:
            raise ValueError(f"kappa_shear must be positive when provided, got {kappa_shear}.")

        self.dim = 3
        self.n_components = 6
        self.formulation: BeamFormulation = formulation
        self.kappa_shear: float | None = None if kappa_shear is None else float(kappa_shear)
        self.is_stateful = False

        if formulation == "linear":
            self.is_linear = _is_concrete_zero(pre_strain)
            self.is_symmetric = True
        elif formulation == "bhamidipati":
            self.is_linear = False
            self.is_symmetric = False
        else:
            self.is_linear = False
            self.is_symmetric = True

        E_arr = jnp.asarray(E, dtype=jnp.float64)
        if G is None:
            nu_arr = jnp.asarray(nu, dtype=jnp.float64)
            G_arr = E_arr / (2.0 * (1.0 + nu_arr))
        else:
            G_arr = jnp.asarray(G, dtype=jnp.float64)

        A_val = (section.A if section is not None else 1.0) if A is None else A
        Iy_val = (section.Iy if section is not None else 1.0) if Iy is None else Iy
        Iz_val = (section.Iz if section is not None else 1.0) if Iz is None else Iz
        if J is not None:
            J_val: Any = J
        elif section is not None:
            J_val = section.J
        else:
            J_val = jnp.asarray(Iy_val, dtype=jnp.float64) + jnp.asarray(Iz_val, dtype=jnp.float64)

        self._default_params: dict[str, jax.Array] = {
            "E": E_arr,
            "G": G_arr,
            "A": jnp.asarray(A_val, dtype=jnp.float64),
            "Iy": jnp.asarray(Iy_val, dtype=jnp.float64),
            "Iz": jnp.asarray(Iz_val, dtype=jnp.float64),
            "J": jnp.asarray(J_val, dtype=jnp.float64),
            "pre_strain": jnp.asarray(pre_strain, dtype=jnp.float64),
        }

    def default_params(self) -> dict[str, jax.Array]:
        return dict(self._default_params)

    def _unpack_params(
        self, params: Any, n_elem: int
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        p_src = self._default_params if params is None else params
        if isinstance(p_src, Mapping):
            keys = ("E", "G", "A", "Iy", "Iz", "J", "pre_strain")
            vals = [
                _broadcast_elem_param(p_src.get(k, self._default_params[k]), n_elem)
                for k in keys
            ]
            return vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6]

        arr = jnp.asarray(p_src, dtype=jnp.float64)
        if arr.ndim == 1 and arr.shape[0] in (6, 7):
            cols = [_broadcast_elem_param(arr[i], n_elem) for i in range(6)]
            pre = (
                _broadcast_elem_param(arr[6], n_elem)
                if arr.shape[0] == 7
                else _broadcast_elem_param(self._default_params["pre_strain"], n_elem)
            )
            return cols[0], cols[1], cols[2], cols[3], cols[4], cols[5], pre
        if arr.ndim == 2 and arr.shape[0] == n_elem and arr.shape[1] in (6, 7):
            pre = (
                arr[:, 6]
                if arr.shape[1] == 7
                else _broadcast_elem_param(self._default_params["pre_strain"], n_elem)
            )
            return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5], pre
        raise TypeError(
            f"Unsupported Beam3DPhysics params of type {type(p_src).__name__}; expected Mapping or (E, 6|7) array."
        )

    def _corotational_energy_single(
        self,
        u_el_12: jax.Array,
        x_el_23: jax.Array,
        E_el: jax.Array,
        G_el: jax.Array,
        A_el: jax.Array,
        Iy_el: jax.Array,
        Iz_el: jax.Array,
        J_el: jax.Array,
        eps_pre_el: jax.Array,
    ) -> jax.Array:
        L0, L_cur, th_loc0, th_loc1 = _corotational_deformational_kinematics(u_el_12, x_el_23)
        L2 = L0 * L0
        if self.kappa_shear is None:
            phi_y = jnp.zeros((), dtype=jnp.float64)
            phi_z = jnp.zeros((), dtype=jnp.float64)
        else:
            kGA = jnp.maximum(self.kappa_shear * G_el * A_el, 1e-60)
            phi_z = (12.0 * E_el * Iz_el) / (kGA * L2)
            phi_y = (12.0 * E_el * Iy_el) / (kGA * L2)

        tx0, ty0, tz0 = th_loc0[0], th_loc0[1], th_loc0[2]
        tx1, ty1, tz1 = th_loc1[0], th_loc1[1], th_loc1[2]

        # Crisfield cubic-Hermite neutral-axis bowing correction (exact circular arc chord-length match).
        bow_y = (2.0 * ty0 * ty0 - ty0 * ty1 + 2.0 * ty1 * ty1) / ((1.0 + phi_y) ** 2)
        bow_z = (2.0 * tz0 * tz0 - tz0 * tz1 + 2.0 * tz1 * tz1) / ((1.0 + phi_z) ** 2)
        eps_ax = (L_cur - L0) / L0 + (bow_y + bow_z) / 30.0
        eps_tot = eps_ax + eps_pre_el
        pi_ax = 0.5 * E_el * A_el * L0 * (eps_tot * eps_tot)

        # Direct scalar quadratic form for torsion + biaxial bending (zero 12x12 scatter overhead!).
        dtx = tx1 - tx0
        pi_tor = 0.5 * (G_el * J_el / L0) * (dtx * dtx)
        pi_by = (
            0.5
            * (E_el * Iy_el / ((1.0 + phi_y) * L0))
            * ((4.0 + phi_y) * (ty0 * ty0 + ty1 * ty1) + 2.0 * (2.0 - phi_y) * ty0 * ty1)
        )
        pi_bz = (
            0.5
            * (E_el * Iz_el / ((1.0 + phi_z) * L0))
            * ((4.0 + phi_z) * (tz0 * tz0 + tz1 * tz1) + 2.0 * (2.0 - phi_z) * tz0 * tz1)
        )
        return pi_ax + pi_tor + pi_by + pi_bz

    def element_residual(
        self,
        u_e: jax.Array,
        x_e: jax.Array,
        params: Any,
        state: Any = None,
    ) -> tuple[jax.Array, Any]:
        """Compute 2-node 3D beam internal force/moment residual ``(E, 2, 6)``."""
        if x_e.ndim != 3 or x_e.shape[1:] != (2, 3):
            raise ValueError(f"Beam3DPhysics expects x_e of shape (E, 2, 3), got {x_e.shape}.")
        n_elem = x_e.shape[0]
        E, G, A, Iy, Iz, J, eps_pre = self._unpack_params(params, n_elem)
        u_12 = u_e.reshape(n_elem, 12)

        if self.formulation == "linear":
            R_loc = compute_frozen_frame_triad(x_e)  # (E, 3, 3)
            dx_ref = jax.lax.stop_gradient(x_e[:, 1, :] - x_e[:, 0, :])
            L0 = jnp.sqrt(jnp.maximum(jnp.sum(dx_ref * dx_ref, axis=-1), 1e-60))
            K_loc = beam_local_stiffness(
                E, G, A, Iy, Iz, J, L0, kappa_shear=self.kappa_shear
            )  # (E, 12, 12)
            d_loc = _rotate_12_to_local(R_loc, u_12)
            f_loc = jnp.einsum("eij,ej->ei", K_loc, d_loc)
            N_pre = E * A * eps_pre
            f_loc = f_loc.at[:, 0].add(-N_pre).at[:, 6].add(N_pre)
            f_glob = _rotate_12_to_global(R_loc, f_loc)
            return f_glob.reshape(n_elem, 2, 6), state

        if self.formulation == "bhamidipati":
            R_loc = compute_frozen_frame_triad(x_e)
            dx_ref = jax.lax.stop_gradient(x_e[:, 1, :] - x_e[:, 0, :])
            L0_sq = jnp.maximum(jnp.sum(dx_ref * dx_ref, axis=-1), 1e-60)
            L0 = jnp.sqrt(L0_sq)

            dx_cur = dx_ref + (u_e[:, 1, :3] - u_e[:, 0, :3])
            L_cur_sq = jnp.maximum(jnp.sum(dx_cur * dx_cur, axis=-1), 1e-60)
            L_cur = jnp.sqrt(L_cur_sq)
            e1_cur = dx_cur / L_cur[:, None]

            eps_gl = 0.5 * (L_cur_sq - L0_sq) / L0_sq
            N_ax = E * A * (eps_gl + eps_pre)
            f0_ax = -N_ax[:, None] * e1_cur
            f1_ax = N_ax[:, None] * e1_cur

            d_loc = _rotate_12_to_local(R_loc, u_12)
            if self.kappa_shear is None:
                f_loc_bt = _bhamidipati_quadrature_bending_torsion_force(
                    E, G, Iy, Iz, J, L0, d_loc
                )
            else:
                K_loc = beam_local_stiffness(
                    E, G, A, Iy, Iz, J, L0, kappa_shear=self.kappa_shear
                )
                K_bt = (
                    K_loc.at[:, 0, :]
                    .set(0.0)
                    .at[:, 6, :]
                    .set(0.0)
                    .at[:, :, 0]
                    .set(0.0)
                    .at[:, :, 6]
                    .set(0.0)
                )
                f_loc_bt = jnp.einsum("eij,ej->ei", K_bt, d_loc)

            f_bt_glob = _rotate_12_to_global(R_loc, f_loc_bt).reshape(n_elem, 2, 6)
            r0 = jnp.concatenate([f0_ax + f_bt_glob[:, 0, :3], f_bt_glob[:, 0, 3:]], axis=-1)
            r1 = jnp.concatenate([f1_ax + f_bt_glob[:, 1, :3], f_bt_glob[:, 1, 3:]], axis=-1)
            return jnp.stack([r0, r1], axis=1), state

        # Variational corotational formulation: exact energy gradient -> symmetric tangent.
        grad_fn = jax.grad(self._corotational_energy_single, argnums=0)
        r_12 = jax.vmap(grad_fn)(u_12, x_e, E, G, A, Iy, Iz, J, eps_pre)
        return r_12.reshape(n_elem, 2, 6), state

    def element_stiffness(
        self,
        u_e: jax.Array | None,
        x_e: jax.Array,
        params: Any,
        state: Any = None,
    ) -> jax.Array | None:
        """Compute element tangent stiffness ``(E, 12, 12)``."""
        n_elem = x_e.shape[0]
        E, G, A, Iy, Iz, J, eps_pre = self._unpack_params(params, n_elem)

        if self.formulation == "linear":
            R_loc = compute_frozen_frame_triad(x_e)
            dx_ref = jax.lax.stop_gradient(x_e[:, 1, :] - x_e[:, 0, :])
            L0 = jnp.sqrt(jnp.maximum(jnp.sum(dx_ref * dx_ref, axis=-1), 1e-60))
            K_loc = beam_local_stiffness(
                E, G, A, Iy, Iz, J, L0, kappa_shear=self.kappa_shear
            )
            return _rotate_K12_to_global(R_loc, K_loc)

        if self.formulation == "corotational":
            u_12 = (
                jnp.zeros((n_elem, 12), dtype=jnp.float64)
                if u_e is None
                else jnp.asarray(u_e, dtype=jnp.float64).reshape(n_elem, 12)
            )
            hess_fn = jax.jacfwd(
                jax.jacfwd(self._corotational_energy_single, argnums=0), argnums=0
            )
            K_e = jax.vmap(hess_fn)(u_12, x_e, E, G, A, Iy, Iz, J, eps_pre)
            return 0.5 * (K_e + jnp.swapaxes(K_e, -1, -2))

        # Exact analytical 12x12 Jacobian for Bhamidipati frozen-frame + deformed-chord GL axial beam.
        u_eff = (
            jnp.zeros((n_elem, 2, 6), dtype=jnp.float64)
            if u_e is None
            else jnp.asarray(u_e, dtype=jnp.float64)
        )
        R_loc = compute_frozen_frame_triad(x_e)
        dx_ref = jax.lax.stop_gradient(x_e[:, 1, :] - x_e[:, 0, :])
        L0_sq = jnp.maximum(jnp.sum(dx_ref * dx_ref, axis=-1), 1e-60)
        L0 = jnp.sqrt(L0_sq)

        K_loc = beam_local_stiffness(
            E, G, A, Iy, Iz, J, L0, kappa_shear=self.kappa_shear
        )
        K_bt_loc = (
            K_loc.at[:, 0, :]
            .set(0.0)
            .at[:, 6, :]
            .set(0.0)
            .at[:, :, 0]
            .set(0.0)
            .at[:, :, 6]
            .set(0.0)
        )
        K_bt_glob = _rotate_K12_to_global(R_loc, K_bt_loc)

        dx_cur = dx_ref + (u_eff[:, 1, :3] - u_eff[:, 0, :3])
        L_cur_sq = jnp.maximum(jnp.sum(dx_cur * dx_cur, axis=-1), 1e-60)
        L_cur = jnp.sqrt(L_cur_sq)
        e1_cur = dx_cur / L_cur[:, None]
        eps_gl = 0.5 * (L_cur_sq - L0_sq) / L0_sq
        N_ax = E * A * (eps_gl + eps_pre)

        eeT = e1_cur[:, :, None] * e1_cur[:, None, :]
        eye3 = jnp.eye(3, dtype=jnp.float64)[None, :, :]
        k_ax = (
            (E * A * L_cur / L0_sq)[:, None, None] * eeT
            + (N_ax / jnp.maximum(L_cur, 1e-30))[:, None, None] * (eye3 - eeT)
        )
        K_tot = (
            K_bt_glob.at[:, 0:3, 0:3]
            .add(k_ax)
            .at[:, 0:3, 6:9]
            .add(-k_ax)
            .at[:, 6:9, 0:3]
            .add(-k_ax)
            .at[:, 6:9, 6:9]
            .add(k_ax)
        )
        return K_tot

    def evaluate_element_derived(
        self,
        name: str,
        u_e: jax.Array,
        x_e: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_quad: int | None = 2,
    ) -> jax.Array:
        """Evaluate beam derived quantity of shape ``(E, Q)`` at ``n_quad`` Gauss-Legendre points."""
        q_cnt = 2 if n_quad is None else int(n_quad)
        if q_cnt < 1:
            raise ValueError(f"n_quad must be >= 1, got {n_quad}.")
        n_elem = x_e.shape[0]
        E, G, A, Iy, Iz, J, eps_pre = self._unpack_params(params, n_elem)
        u_12 = u_e.reshape(n_elem, 12)

        dx_ref = jax.lax.stop_gradient(x_e[:, 1, :] - x_e[:, 0, :])
        L0_sq = jnp.maximum(jnp.sum(dx_ref * dx_ref, axis=-1), 1e-60)
        L0 = jnp.sqrt(L0_sq)
        K_loc = beam_local_stiffness(
            E, G, A, Iy, Iz, J, L0, kappa_shear=self.kappa_shear
        )

        if self.formulation == "corotational":
            _, L_cur, th_loc0, th_loc1 = jax.vmap(_corotational_deformational_kinematics)(
                u_12, x_e
            )
            L2 = L0 * L0
            if self.kappa_shear is None:
                phi_y = jnp.zeros_like(L0)
                phi_z = jnp.zeros_like(L0)
            else:
                kGA = jnp.maximum(self.kappa_shear * G * A, 1e-60)
                phi_z = (12.0 * E * Iz) / (kGA * L2)
                phi_y = (12.0 * E * Iy) / (kGA * L2)
            ty0, tz0 = th_loc0[:, 1], th_loc0[:, 2]
            ty1, tz1 = th_loc1[:, 1], th_loc1[:, 2]
            bow_y = (2.0 * ty0 * ty0 - ty0 * ty1 + 2.0 * ty1 * ty1) / ((1.0 + phi_y) ** 2)
            bow_z = (2.0 * tz0 * tz0 - tz0 * tz1 + 2.0 * tz1 * tz1) / ((1.0 + phi_z) ** 2)
            eps_ax = (L_cur - L0) / L0 + (bow_y + bow_z) / 30.0
            z = jnp.zeros((n_elem, 3), dtype=jnp.float64)
            d_bt = jnp.concatenate([z, th_loc0, z, th_loc1], axis=-1)
        else:
            R_loc = compute_frozen_frame_triad(x_e)
            d_loc = _rotate_12_to_local(R_loc, u_12)
            if self.formulation == "linear":
                eps_ax = (d_loc[:, 6] - d_loc[:, 0]) / L0
            else:
                dx_cur = dx_ref + (u_e[:, 1, :3] - u_e[:, 0, :3])
                L_cur_sq = jnp.maximum(jnp.sum(dx_cur * dx_cur, axis=-1), 1e-60)
                eps_ax = 0.5 * (L_cur_sq - L0_sq) / L0_sq
            d_bt = d_loc.at[:, 0].set(0.0).at[:, 6].set(0.0)

        eps_tot = eps_ax + eps_pre
        N_ax = E * A * eps_tot
        f_bt = jnp.einsum("eij,ej->ei", K_loc, d_bt)
        torsion_T = f_bt[:, 9]

        pts_np, _ = np.polynomial.legendre.leggauss(q_cnt)
        xi_pts = jnp.asarray(0.5 * (1.0 + pts_np), dtype=jnp.float64)

        if name == "axial_strain":
            return jnp.broadcast_to(eps_ax[:, None], (n_elem, q_cnt))
        if name == "axial_force":
            return jnp.broadcast_to(N_ax[:, None], (n_elem, q_cnt))
        if name == "torsion_moment":
            return jnp.broadcast_to(torsion_T[:, None], (n_elem, q_cnt))
        if name == "bending_moment_y":
            my_0 = -f_bt[:, 4]
            my_1 = f_bt[:, 10]
            return my_0[:, None] * (1.0 - xi_pts[None, :]) + my_1[:, None] * xi_pts[None, :]
        if name == "bending_moment_z":
            mz_0 = -f_bt[:, 5]
            mz_1 = f_bt[:, 11]
            return mz_0[:, None] * (1.0 - xi_pts[None, :]) + mz_1[:, None] * xi_pts[None, :]
        if name == "strain_energy":
            e_ax = 0.5 * E * A * (eps_tot * eps_tot)
            e_bt = 0.5 * jnp.sum(d_bt * f_bt, axis=-1) / L0
            return jnp.broadcast_to((e_ax + e_bt)[:, None], (n_elem, q_cnt))

        raise KeyError(
            f"Unknown derived quantity {name!r} for Beam3DPhysics. "
            f"Available: {tuple(self.derived_quantities().keys())}."
        )

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        def _unused(u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any) -> jax.Array:
            raise NotImplementedError("Beam3DPhysics dispatches derived quantities via evaluate_element_derived.")

        return {
            "axial_strain": DerivedQuantitySpec(
                name="axial_strain",
                evaluator=_unused,
                description="Beam axial strain along the element chord.",
            ),
            "axial_force": DerivedQuantitySpec(
                name="axial_force",
                evaluator=_unused,
                description="Sectional axial force N = E * A * (eps + pre_strain).",
            ),
            "bending_moment_y": DerivedQuantitySpec(
                name="bending_moment_y",
                evaluator=_unused,
                description="Local sectional bending moment M_y about local y-axis.",
            ),
            "bending_moment_z": DerivedQuantitySpec(
                name="bending_moment_z",
                evaluator=_unused,
                description="Local sectional bending moment M_z about local z-axis.",
            ),
            "torsion_moment": DerivedQuantitySpec(
                name="torsion_moment",
                evaluator=_unused,
                description="Local Saint-Venant torsional moment T = G * J * twist.",
            ),
            "strain_energy": DerivedQuantitySpec(
                name="strain_energy",
                evaluator=_unused,
                description="Total beam strain energy density per unit reference length.",
            ),
        }


__all__ = [
    "Beam3DPhysics",
    "BeamDof",
    "BeamFormulation",
    "BeamSection",
    "beam_local_stiffness",
    "compute_frozen_frame_triad",
]
