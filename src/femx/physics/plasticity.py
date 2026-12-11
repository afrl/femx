"""Associative Hill (1948) orthotropic elastoplasticity with isotropic linear + Voce hardening.

Implemented in 6D Kelvin/Mandel notation using spectral diagonalization of
``C^{1/2} P_Hill C^{1/2}``, reducing the 6D closest-point projection return-mapping
at every quadrature point to an unconditionally convergent 1D monotone scalar
Newton solve with zero per-point matrix inversions and exact ``vmap(jacfwd)``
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
    """6x6 orthogonal Kelvin rotation matrix for in-plane rotation by ``angle_deg`` about z."""
    th = jnp.deg2rad(angle_deg)
    c = jnp.cos(th)
    s = jnp.sin(th)
    c2 = c * c
    s2 = s * s
    cs = c * s
    r2 = _SQRT2
    # Maps material-frame Kelvin vector to global-frame Kelvin vector: v_glob = R_k @ v_mat
    return jnp.array(
        [
            [c2, s2, 0.0, -r2 * cs, 0.0, 0.0],
            [s2, c2, 0.0, r2 * cs, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [r2 * cs, -r2 * cs, 0.0, c2 - s2, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, c, s],
            [0.0, 0.0, 0.0, 0.0, -s, c],
        ],
        dtype=jnp.float64,
    )


def _build_kelvin_stiffness_and_hill(params: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
    """Build global-frame 6x6 Kelvin elasticity matrix ``C`` and Hill operator ``P``."""
    E_x = params["E_x"]
    E_y = params["E_y"]
    E_z = params["E_z"]
    nu_xy = params["nu_xy"]
    nu_yz = params["nu_yz"]
    nu_xz = params["nu_xz"]
    G_xy = params["G_xy"]
    G_yz = params["G_yz"]
    G_xz = params["G_xz"]

    S_norm = jnp.array(
        [
            [1.0 / E_x, -nu_xy / E_x, -nu_xz / E_x],
            [-nu_xy / E_x, 1.0 / E_y, -nu_yz / E_y],
            [-nu_xz / E_x, -nu_yz / E_y, 1.0 / E_z],
        ],
        dtype=jnp.float64,
    )
    D_norm = jnp.linalg.inv(S_norm)

    C_mat = jnp.zeros((6, 6), dtype=jnp.float64)
    C_mat = C_mat.at[:3, :3].set(D_norm)
    C_mat = C_mat.at[3, 3].set(2.0 * G_xy)
    C_mat = C_mat.at[4, 4].set(2.0 * G_yz)
    C_mat = C_mat.at[5, 5].set(2.0 * G_xz)

    F_h = params["hill_F"]
    G_h = params["hill_G"]
    H_h = params["hill_H"]
    L_h = params["hill_L"]
    M_h = params["hill_M"]
    N_h = params["hill_N"]

    P_mat = jnp.array(
        [
            [G_h + H_h, -H_h, -G_h, 0.0, 0.0, 0.0],
            [-H_h, F_h + H_h, -F_h, 0.0, 0.0, 0.0],
            [-G_h, -F_h, F_h + G_h, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, N_h, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, L_h, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, M_h],
        ],
        dtype=jnp.float64,
    )

    R_k = _kelvin6_rotation_z(params["angle_deg"])
    C_glob = R_k @ C_mat @ R_k.T
    P_glob = R_k @ P_mat @ R_k.T
    # Symmetrize to machine precision.
    C_glob = 0.5 * (C_glob + C_glob.T)
    P_glob = 0.5 * (P_glob + P_glob.T)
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

        if all(_is_concrete(v) for v in params.values()):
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

    def init_state(self, n_elements: int, n_quad: int) -> dict[str, jax.Array]:
        return {
            "eps_p": jnp.zeros((n_elements, n_quad, 6), dtype=jnp.float64),
            "epbar": jnp.zeros((n_elements, n_quad), dtype=jnp.float64),
        }

    def _return_map(
        self,
        grad_u_q: jax.Array,
        state_old: Any,
        params: Any,
    ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
        """Execute spectral-diagonalized Hill return-mapping at all ``(E, Q)`` points.

        Returns ``(sigma6_new, state_new, hill_eq_stress)``.
        """
        p = self._default_params if params is None else params
        n_elem, n_quad = grad_u_q.shape[0], grad_u_q.shape[1]
        st = self.init_state(n_elem, n_quad) if state_old is None else state_old
        eps_p_old = st["eps_p"]  # (E, Q, 6)
        epbar_old = st["epbar"]  # (E, Q)

        C, P = _build_kelvin_stiffness_and_hill(p)
        # Symmetric eigendecomposition of C (6x6 SPD) -> C^{1/2} and C^{-1/2}.
        c_vals, c_vecs = jnp.linalg.eigh(C)
        c_sqrt = (c_vecs * jnp.sqrt(c_vals)[None, :]) @ c_vecs.T
        c_inv_sqrt = (c_vecs * (1.0 / jnp.sqrt(c_vals))[None, :]) @ c_vecs.T

        # Spectral diagonalization of A = C^{1/2} P C^{1/2} = Q diag(lam) Q^T.
        A = 0.5 * (c_sqrt @ P @ c_sqrt + (c_sqrt @ P @ c_sqrt).T)
        lam_raw, Q = jnp.linalg.eigh(A)
        lam = jnp.maximum(lam_raw, 0.0)  # (6,)

        eps6 = _strain_tensor_to_kelvin6(grad_u_q, self.dim)  # (E, Q, 6)
        sig_trial = jnp.einsum("ij,eqj->eqi", C, eps6 - eps_p_old)  # (E, Q, 6)

        # Transform trial stress to A-eigenbasis: z_trial = Q^T C^{-1/2} sig_trial.
        T_to_z = Q.T @ c_inv_sqrt  # (6, 6)
        T_from_z = c_sqrt @ Q  # (6, 6)
        z_trial = jnp.einsum("ij,eqj->eqi", T_to_z, sig_trial)  # (E, Q, 6)
        lz2 = lam[None, None, :] * (z_trial * z_trial)  # (E, Q, 6)

        hill_trial_sq = jnp.sum(lz2, axis=-1)
        hill_trial = jnp.sqrt(jnp.maximum(hill_trial_sq, 0.0) + 1e-30) - 1e-15
        hill_trial = jnp.maximum(hill_trial, 0.0)

        sy0 = p["sigma_y0"]
        H_iso = p["H_iso"]
        s_inf = p["sigma_inf"]
        d_voce = p["delta_voce"]

        sy_old, _ = _yield_stress_and_slope(epbar_old, sy0, H_iso, s_inf, d_voce)
        f_trial = hill_trial - sy_old
        plastic = f_trial > 0.0

        # Strictly monotone 1D Newton solve for beta = dgamma / sigma_bar >= 0.
        def _newton_body(_, beta_cur):
            denom = 1.0 + beta_cur[..., None] * lam[None, None, :]  # (E, Q, 6)
            denom2 = denom * denom
            denom3 = denom2 * denom
            sb_sq = jnp.sum(lz2 / denom2, axis=-1)
            safe_sb = jnp.sqrt(jnp.where(plastic, jnp.maximum(sb_sq, 1e-30), 1.0))
            dsb_dbeta = -jnp.sum((lam[None, None, :] * lz2) / denom3, axis=-1) / safe_sb
            dgam = beta_cur * safe_sb
            ddgam_dbeta = jnp.sum(lz2 / denom3, axis=-1) / safe_sb
            sy_cur, dsy_dep = _yield_stress_and_slope(
                epbar_old + dgam, sy0, H_iso, s_inf, d_voce
            )
            r_val = safe_sb - sy_cur
            dr_val = dsb_dbeta - dsy_dep * ddgam_dbeta
            safe_dr = jnp.where(plastic & (jnp.abs(dr_val) > 1e-30), dr_val, -1.0)
            step = jnp.where(plastic, -r_val / safe_dr, 0.0)
            return jnp.maximum(beta_cur + step, 0.0)

        beta_star = jax.lax.fori_loop(
            0, self._return_map_iters, _newton_body, jnp.zeros((n_elem, n_quad), dtype=jnp.float64)
        )
        beta_eff = jnp.where(plastic, beta_star, 0.0)

        denom_f = 1.0 + beta_eff[..., None] * lam[None, None, :]
        z_new = z_trial / denom_f
        sig6_new = jnp.einsum("ij,eqj->eqi", T_from_z, z_new)
        sig6_new = jnp.where(plastic[..., None], sig6_new, sig_trial)

        sb_new_sq = jnp.sum(lz2 / (denom_f * denom_f), axis=-1)
        hill_new = jnp.where(
            plastic,
            jnp.sqrt(jnp.maximum(sb_new_sq, 1e-30)),
            hill_trial,
        )
        d_epbar = jnp.where(plastic, beta_eff * hill_new, 0.0)
        d_eps_p = jnp.where(
            plastic[..., None],
            beta_eff[..., None] * jnp.einsum("ij,eqj->eqi", P, sig6_new),
            0.0,
        )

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

        def _stress_sf(u_q, grad_u_q, x_q, state, params):
            # When evaluated on converged state_new, stress = C (eps - eps_p_new).
            p = self._default_params if params is None else params
            C, _ = _build_kelvin_stiffness_and_hill(p)
            eps6 = _strain_tensor_to_kelvin6(grad_u_q, self.dim)
            if state is None:
                sig6, _, _ = self._return_map(grad_u_q, None, p)
            else:
                sig6 = jnp.einsum("ij,eqj->eqi", C, eps6 - state["eps_p"])
            return _kelvin6_to_tensor(sig6, self.dim)

        def _stress6_sf(u_q, grad_u_q, x_q, state, params):
            p = self._default_params if params is None else params
            C, _ = _build_kelvin_stiffness_and_hill(p)
            eps6 = _strain_tensor_to_kelvin6(grad_u_q, self.dim)
            if state is None:
                sig6, _, _ = self._return_map(grad_u_q, None, p)
                return sig6
            return jnp.einsum("ij,eqj->eqi", C, eps6 - state["eps_p"])

        def _von_mises_sf(u_q, grad_u_q, x_q, state, params):
            s6 = _stress6_sf(u_q, grad_u_q, x_q, state, params)
            s11, s22, s33 = s6[..., 0], s6[..., 1], s6[..., 2]
            s12 = _INV_SQRT2 * s6[..., 3]
            s23 = _INV_SQRT2 * s6[..., 4]
            s13 = _INV_SQRT2 * s6[..., 5]
            vm2 = 0.5 * ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2) + 3.0 * (
                s12**2 + s23**2 + s13**2
            )
            return jnp.sqrt(jnp.maximum(vm2, 0.0))

        def _hill_stress_sf(u_q, grad_u_q, x_q, state, params):
            p = self._default_params if params is None else params
            _, P = _build_kelvin_stiffness_and_hill(p)
            s6 = _stress6_sf(u_q, grad_u_q, x_q, state, params)
            hs2 = jnp.einsum("eqi,ij,eqj->eq", s6, P, s6)
            return jnp.sqrt(jnp.maximum(hs2, 0.0))

        def _plastic_strain_sf(u_q, grad_u_q, x_q, state, params):
            if state is None:
                return jnp.zeros_like(grad_u_q)
            return _kelvin6_to_tensor(state["eps_p"], self.dim)

        def _epbar_sf(u_q, grad_u_q, x_q, state, params):
            if state is None:
                return jnp.zeros(grad_u_q.shape[:2], dtype=jnp.float64)
            return state["epbar"]

        def _strain_energy_sf(u_q, grad_u_q, x_q, state, params):
            p = self._default_params if params is None else params
            C, _ = _build_kelvin_stiffness_and_hill(p)
            eps6 = _strain_tensor_to_kelvin6(grad_u_q, self.dim)
            eps_e = eps6 if state is None else (eps6 - state["eps_p"])
            sig6 = jnp.einsum("ij,eqj->eqi", C, eps_e)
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
