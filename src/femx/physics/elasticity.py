"""Linear elasticity (isotropic & orthotropic) and finite-strain hyperelasticity."""

from __future__ import annotations

from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from .base import DerivedQuantitySpec, PhysicsModel


def _is_concrete(x: Any) -> bool:
    return not isinstance(x, jax.core.Tracer)


def _sym_grad(grad_u: jax.Array) -> jax.Array:
    """Small-strain tensor eps = 0.5 * (grad_u + grad_u^T), shape (..., D, D)."""
    return 0.5 * (grad_u + jnp.swapaxes(grad_u, -1, -2))


def _isotropic_tensor(
    E: jax.Array,
    nu: jax.Array,
    dim: int,
    formulation: str,
) -> jax.Array:
    """Build exact 4th-order isotropic elasticity tensor C_{ijkl}."""
    if dim == 1:
        return E[..., None, None, None, None]

    mu = E / (2.0 * (1.0 + nu))
    if formulation == "plane_stress":
        lam = E * nu / (1.0 - nu * nu)
    else:
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    eye = jnp.eye(dim, dtype=jnp.float64)
    # I1_{ijkl} = delta_{ij} delta_{kl}
    I1 = jnp.einsum("ij,kl->ijkl", eye, eye)
    # I2_{ijkl} = delta_{ik} delta_{jl} + delta_{il} delta_{jk}
    I2 = jnp.einsum("ik,jl->ijkl", eye, eye) + jnp.einsum("il,jk->ijkl", eye, eye)
    return (
        lam[..., None, None, None, None] * I1
        + mu[..., None, None, None, None] * I2
    )


def _rotate_tensor4_z(C: jax.Array, angle_deg: jax.Array, dim: int) -> jax.Array:
    """Rotate 4th-order elasticity tensor ``C`` (shape ``(..., D, D, D, D)``) about z by ``angle_deg``."""
    th = jnp.deg2rad(angle_deg)
    c = jnp.cos(th)
    s = jnp.sin(th)
    if dim == 2:
        R = jnp.stack([jnp.stack([c, -s], axis=-1), jnp.stack([s, c], axis=-1)], axis=-2)
    else:
        z = jnp.zeros_like(c)
        o = jnp.ones_like(c)
        R = jnp.stack(
            [
                jnp.stack([c, -s, z], axis=-1),
                jnp.stack([s, c, z], axis=-1),
                jnp.stack([z, z, o], axis=-1),
            ],
            axis=-2,
        )
    if C.ndim == 4 and R.ndim == 2:
        return jnp.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, C)
    if C.ndim == 4:
        return jnp.einsum("...ia,...jb,...kc,...ld,abcd->...ijkl", R, R, R, R, C)
    if R.ndim == 2:
        return jnp.einsum("ia,jb,kc,ld,...abcd->...ijkl", R, R, R, R, C)
    return jnp.einsum("...ia,...jb,...kc,...ld,...abcd->...ijkl", R, R, R, R, C)


def _orthotropic_tensor_2d(params: dict[str, jax.Array], n_quad: int | None = None) -> jax.Array:
    """Exact 2D plane-stress orthotropic 4th-order tensor ``C_{ijkl}`` (uniform or per-cell)."""
    E_x = jnp.asarray(params["E_x"], dtype=jnp.float64)
    E_y = jnp.asarray(params["E_y"], dtype=jnp.float64)
    nu_xy = jnp.asarray(params["nu_xy"], dtype=jnp.float64)
    G_xy = jnp.asarray(params["G_xy"], dtype=jnp.float64)
    angle = jnp.asarray(params.get("angle_deg", 0.0), dtype=jnp.float64)

    has_spatial = any(a.ndim > 0 for a in (E_x, E_y, nu_xy, G_xy, angle))
    if not has_spatial:
        nu_yx = nu_xy * (E_y / E_x)
        denom = 1.0 - nu_xy * nu_yx
        d11 = E_x / denom
        d22 = E_y / denom
        d12 = nu_xy * E_y / denom

        C = jnp.zeros((2, 2, 2, 2), dtype=jnp.float64)
        C = C.at[0, 0, 0, 0].set(d11)
        C = C.at[1, 1, 1, 1].set(d22)
        C = C.at[0, 0, 1, 1].set(d12)
        C = C.at[1, 1, 0, 0].set(d12)
        C = C.at[0, 1, 0, 1].set(G_xy)
        C = C.at[0, 1, 1, 0].set(G_xy)
        C = C.at[1, 0, 0, 1].set(G_xy)
        C = C.at[1, 0, 1, 0].set(G_xy)
        if _is_concrete(angle) and float(angle) == 0.0:
            return C
        return _rotate_tensor4_z(C, angle, 2)

    E_x, E_y, nu_xy, G_xy, angle = jnp.broadcast_arrays(E_x, E_y, nu_xy, G_xy, angle)
    if E_x.ndim == 1 and n_quad is not None:
        E_x = jnp.broadcast_to(E_x[:, None], (E_x.shape[0], n_quad))
        E_y = jnp.broadcast_to(E_y[:, None], (E_y.shape[0], n_quad))
        nu_xy = jnp.broadcast_to(nu_xy[:, None], (nu_xy.shape[0], n_quad))
        G_xy = jnp.broadcast_to(G_xy[:, None], (G_xy.shape[0], n_quad))
        angle = jnp.broadcast_to(angle[:, None], (angle.shape[0], n_quad))

    nu_yx = nu_xy * (E_y / E_x)
    denom = 1.0 - nu_xy * nu_yx
    d11 = E_x / denom
    d22 = E_y / denom
    d12 = nu_xy * E_y / denom
    C = jnp.zeros(E_x.shape + (2, 2, 2, 2), dtype=jnp.float64)
    C = C.at[..., 0, 0, 0, 0].set(d11)
    C = C.at[..., 1, 1, 1, 1].set(d22)
    C = C.at[..., 0, 0, 1, 1].set(d12)
    C = C.at[..., 1, 1, 0, 0].set(d12)
    C = C.at[..., 0, 1, 0, 1].set(G_xy)
    C = C.at[..., 0, 1, 1, 0].set(G_xy)
    C = C.at[..., 1, 0, 0, 1].set(G_xy)
    C = C.at[..., 1, 0, 1, 0].set(G_xy)
    return _rotate_tensor4_z(C, angle, 2)


def _orthotropic_tensor_3d(params: dict[str, jax.Array], n_quad: int | None = None) -> jax.Array:
    """Exact 3D orthotropic 4th-order tensor ``C_{ijkl}`` from 9 engineering constants."""
    E_x = jnp.asarray(params["E_x"], dtype=jnp.float64)
    E_y = jnp.asarray(params["E_y"], dtype=jnp.float64)
    E_z = jnp.asarray(params["E_z"], dtype=jnp.float64)
    nu_xy = jnp.asarray(params["nu_xy"], dtype=jnp.float64)
    nu_yz = jnp.asarray(params["nu_yz"], dtype=jnp.float64)
    nu_xz = jnp.asarray(params["nu_xz"], dtype=jnp.float64)
    G_xy = jnp.asarray(params["G_xy"], dtype=jnp.float64)
    G_yz = jnp.asarray(params["G_yz"], dtype=jnp.float64)
    G_xz = jnp.asarray(params["G_xz"], dtype=jnp.float64)
    angle = jnp.asarray(params.get("angle_deg", 0.0), dtype=jnp.float64)

    all_p = (E_x, E_y, E_z, nu_xy, nu_yz, nu_xz, G_xy, G_yz, G_xz, angle)
    has_spatial = any(a.ndim > 0 for a in all_p)
    if has_spatial:
        all_p = jnp.broadcast_arrays(*all_p)
        E_x, E_y, E_z, nu_xy, nu_yz, nu_xz, G_xy, G_yz, G_xz, angle = all_p
        if E_x.ndim == 1 and n_quad is not None:
            E_x, E_y, E_z, nu_xy, nu_yz, nu_xz, G_xy, G_yz, G_xz, angle = (
                jnp.broadcast_to(a[:, None], (a.shape[0], n_quad))
                for a in (E_x, E_y, E_z, nu_xy, nu_yz, nu_xz, G_xy, G_yz, G_xz, angle)
            )

    row0 = jnp.stack([1.0 / E_x, -nu_xy / E_x, -nu_xz / E_x], axis=-1)
    row1 = jnp.stack([-nu_xy / E_x, 1.0 / E_y, -nu_yz / E_y], axis=-1)
    row2 = jnp.stack([-nu_xz / E_x, -nu_yz / E_y, 1.0 / E_z], axis=-1)
    S_norm = jnp.stack([row0, row1, row2], axis=-2)
    D_norm = jnp.linalg.inv(S_norm)

    C = jnp.zeros(E_x.shape + (3, 3, 3, 3), dtype=jnp.float64)
    for a in range(3):
        for b in range(3):
            C = C.at[..., a, a, b, b].set(D_norm[..., a, b])

    for (i, j, G) in ((0, 1, G_xy), (1, 2, G_yz), (0, 2, G_xz)):
        C = C.at[..., i, j, i, j].set(G)
        C = C.at[..., i, j, j, i].set(G)
        C = C.at[..., j, i, i, j].set(G)
        C = C.at[..., j, i, j, i].set(G)
    if not has_spatial and _is_concrete(angle) and float(angle) == 0.0:
        return C
    return _rotate_tensor4_z(C, angle, 3)


def _contract_C_eps(C: jax.Array, eps: jax.Array) -> jax.Array:
    """Contract 4th-order tangent C with strain tensor eps -> stress (E, Q, D, D)."""
    if C.ndim == 4:
        return jnp.einsum("ijkl,eqkl->eqij", C, eps)
    return jnp.einsum("eqijkl,eqkl->eqij", C, eps)


def _expand_spatial_pair(
    a: jax.Array, b: jax.Array, n_quad: int
) -> tuple[jax.Array, jax.Array]:
    """Broadcast scalar, per-cell (E,), or per-quad-point (E, Q) parameters."""
    if a.ndim == 0 and b.ndim == 0:
        return a, b
    if a.ndim == 1:
        a = jnp.broadcast_to(a[:, None], (a.shape[0], n_quad))
    if b.ndim == 1:
        b = jnp.broadcast_to(b[:, None], (b.shape[0], n_quad))
    return jnp.broadcast_arrays(a, b)


class LinearElasticity(PhysicsModel):
    """Small-strain linear elasticity (1D, 2D plane strain/stress, 3D; isotropic & orthotropic)."""

    is_linear: bool = True
    is_symmetric: bool = True

    def __init__(
        self,
        E: float | jax.Array,
        nu: float | jax.Array,
        dim: int = 2,
        formulation: Literal["plane_strain", "plane_stress", "3d", "1d"] | None = None,
        *,
        _orthotropic_params: dict[str, jax.Array] | None = None,
    ) -> None:
        if dim not in (1, 2, 3):
            raise ValueError(f"Elasticity dimension must be 1, 2, or 3; got {dim}.")
        if formulation is None:
            formulation = {1: "1d", 2: "plane_strain", 3: "3d"}[dim]

        valid_formulations = {
            1: ("1d",),
            2: ("plane_strain", "plane_stress"),
            3: ("3d",),
        }
        if formulation not in valid_formulations[dim]:
            raise ValueError(
                f"Invalid formulation '{formulation}' for dim={dim}; "
                f"expected one of {valid_formulations[dim]}."
            )

        self.dim = dim
        self.n_components = dim
        self.formulation = formulation
        self._is_orthotropic = _orthotropic_params is not None

        if _orthotropic_params is not None:
            self._default_params: dict[str, jax.Array] = _orthotropic_params
        else:
            E_arr = jnp.asarray(E, dtype=jnp.float64)
            nu_arr = jnp.asarray(nu, dtype=jnp.float64)
            if _is_concrete(E_arr) and bool(jnp.any(E_arr <= 0.0)):
                raise ValueError("Young's modulus E must be strictly positive.")
            if _is_concrete(nu_arr):
                nu_max = 1.0 if formulation == "plane_stress" else 0.5
                if bool(jnp.any((nu_arr <= -1.0) | (nu_arr >= nu_max))):
                    raise ValueError(
                        f"Poisson's ratio nu must satisfy -1 < nu < {nu_max} for "
                        f"formulation '{formulation}'."
                    )
            self._default_params = {"E": E_arr, "nu": nu_arr}

    @classmethod
    def orthotropic(
        cls,
        *,
        dim: int,
        E_x: float | jax.Array,
        E_y: float | jax.Array,
        nu_xy: float | jax.Array,
        G_xy: float | jax.Array,
        E_z: float | jax.Array | None = None,
        nu_yz: float | jax.Array | None = None,
        nu_xz: float | jax.Array | None = None,
        G_yz: float | jax.Array | None = None,
        G_xz: float | jax.Array | None = None,
        angle_deg: float | jax.Array = 0.0,
    ) -> LinearElasticity:
        """Construct an orthotropic linear elasticity model (2D plane stress or 3D).

        Parameters
        ----------
        dim : int
            2 (strictly plane stress; requires ``E_x, E_y, nu_xy, G_xy``) or
            3 (requires all 9 engineering constants).
        angle_deg : float or jax.Array, default 0.0
            Optional in-plane ply/fiber rotation angle (degrees about z-axis);
            may be scalar or per-cell ``(E,)``.
        """
        if dim == 2:
            params = {
                "E_x": jnp.asarray(E_x, dtype=jnp.float64),
                "E_y": jnp.asarray(E_y, dtype=jnp.float64),
                "nu_xy": jnp.asarray(nu_xy, dtype=jnp.float64),
                "G_xy": jnp.asarray(G_xy, dtype=jnp.float64),
                "angle_deg": jnp.asarray(angle_deg, dtype=jnp.float64),
            }
            if all(_is_concrete(v) and v.ndim == 0 for v in params.values()):
                ex, ey, nxy, gxy = (
                    float(params["E_x"]),
                    float(params["E_y"]),
                    float(params["nu_xy"]),
                    float(params["G_xy"]),
                )
                if ex <= 0.0 or ey <= 0.0 or gxy <= 0.0:
                    raise ValueError("Orthotropic moduli E_x, E_y, G_xy must be positive.")
                if 1.0 - nxy * nxy * (ey / ex) <= 0.0:
                    raise ValueError(
                        "2D orthotropic constants violate positive-definiteness "
                        "(1 - nu_xy * nu_yx <= 0)."
                    )
            return cls(
                E=1.0,
                nu=0.0,
                dim=2,
                formulation="plane_stress",
                _orthotropic_params=params,
            )

        if dim == 3:
            missing = [
                name
                for name, val in (
                    ("E_z", E_z),
                    ("nu_yz", nu_yz),
                    ("nu_xz", nu_xz),
                    ("G_yz", G_yz),
                    ("G_xz", G_xz),
                )
                if val is None
            ]
            if missing:
                raise ValueError(
                    f"3D orthotropic elasticity requires parameters: {', '.join(missing)}."
                )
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
                "angle_deg": jnp.asarray(angle_deg, dtype=jnp.float64),
            }
            if all(_is_concrete(v) and v.ndim == 0 for v in params.values()):
                for k in ("E_x", "E_y", "E_z", "G_xy", "G_yz", "G_xz"):
                    if float(params[k]) <= 0.0:
                        raise ValueError(f"Orthotropic modulus {k} must be positive.")
                ex, ey, ez = float(params["E_x"]), float(params["E_y"]), float(params["E_z"])
                nxy, nyz, nxz = (
                    float(params["nu_xy"]),
                    float(params["nu_yz"]),
                    float(params["nu_xz"]),
                )
                S_norm = np.array(
                    [
                        [1.0 / ex, -nxy / ex, -nxz / ex],
                        [-nxy / ex, 1.0 / ey, -nyz / ey],
                        [-nxz / ex, -nyz / ey, 1.0 / ez],
                    ],
                    dtype=np.float64,
                )
                eigvals = np.linalg.eigvalsh(S_norm)
                if float(np.min(eigvals)) <= 0.0:
                    raise ValueError(
                        "3D orthotropic compliance matrix is not positive definite."
                    )
            return cls(
                E=1.0,
                nu=0.0,
                dim=3,
                formulation="3d",
                _orthotropic_params=params,
            )

        raise ValueError(f"Orthotropic elasticity supports dim=2 or dim=3, got dim={dim}.")

    def default_params(self) -> dict[str, jax.Array]:
        return dict(self._default_params)

    def _resolve_params(self, params: Any) -> dict[str, jax.Array]:
        return self._default_params if params is None else params

    def material_tangent(self, x_q: jax.Array, params: Any) -> jax.Array:
        p = self._resolve_params(params)
        n_quad = x_q.shape[1]
        if self._is_orthotropic:
            if self.dim == 2:
                return _orthotropic_tensor_2d(p, n_quad=n_quad)
            return _orthotropic_tensor_3d(p, n_quad=n_quad)

        E_arr = jnp.asarray(p["E"], dtype=jnp.float64)
        nu_arr = jnp.asarray(p["nu"], dtype=jnp.float64)
        E_b, nu_b = _expand_spatial_pair(E_arr, nu_arr, n_quad)
        return _isotropic_tensor(E_b, nu_b, self.dim, self.formulation)

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[None, jax.Array]:
        eps = _sym_grad(grad_u_q)
        C = self.material_tangent(x_q, params)
        sigma = _contract_C_eps(C, eps)
        return None, sigma

    def _compute_strain(
        self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any
    ) -> jax.Array:
        return _sym_grad(grad_u_q)

    def _compute_stress(
        self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any
    ) -> jax.Array:
        eps = _sym_grad(grad_u_q)
        C = self.material_tangent(x_q, params)
        return _contract_C_eps(C, eps)

    def _compute_von_mises(
        self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any
    ) -> jax.Array:
        sigma = self._compute_stress(u_q, grad_u_q, x_q, params)
        if self.dim == 1:
            return jnp.abs(sigma[..., 0, 0])

        sxx = sigma[..., 0, 0]
        syy = sigma[..., 1, 1]
        sxy = sigma[..., 0, 1]
        if self.dim == 2:
            if self.formulation == "plane_stress":
                sq = sxx * sxx - sxx * syy + syy * syy + 3.0 * sxy * sxy
                return jnp.sqrt(jnp.maximum(sq, 0.0))
            # 2D isotropic plane strain: sigma_zz = nu * (sigma_xx + sigma_yy)
            p = self._resolve_params(params)
            nu_arr = jnp.asarray(p["nu"], dtype=jnp.float64)
            if nu_arr.ndim == 1:
                nu_arr = nu_arr[:, None]
            szz = nu_arr * (sxx + syy)
            sq = 0.5 * (
                (sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2
            ) + 3.0 * sxy * sxy
            return jnp.sqrt(jnp.maximum(sq, 0.0))

        szz = sigma[..., 2, 2]
        syz = sigma[..., 1, 2]
        sxz = sigma[..., 0, 2]
        sq = 0.5 * (
            (sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2
        ) + 3.0 * (sxy * sxy + syz * syz + sxz * sxz)
        return jnp.sqrt(jnp.maximum(sq, 0.0))

    def _compute_strain_energy_density(
        self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any
    ) -> jax.Array:
        eps = _sym_grad(grad_u_q)
        sigma = self._compute_stress(u_q, grad_u_q, x_q, params)
        return 0.5 * jnp.einsum("eqij,eqij->eq", sigma, eps)

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        return {
            "strain": DerivedQuantitySpec(
                name="strain",
                evaluator=self._compute_strain,
                description="Infinitesimal symmetric strain tensor eps = 0.5*(grad(u) + grad(u)^T).",
            ),
            "stress": DerivedQuantitySpec(
                name="stress",
                evaluator=self._compute_stress,
                description="Cauchy stress tensor sigma = C : eps.",
            ),
            "von_mises": DerivedQuantitySpec(
                name="von_mises",
                evaluator=self._compute_von_mises,
                description="Von Mises equivalent scalar stress.",
            ),
            "strain_energy_density": DerivedQuantitySpec(
                name="strain_energy_density",
                evaluator=self._compute_strain_energy_density,
                description="Elastic strain energy density 0.5 * sigma : eps.",
            ),
        }


def _det_and_inv_T(F: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Closed-form det(F) and F^{-T} for 2x2 or 3x3 deformation gradients.

    When det(F) <= 0, returns NaN in F^{-T} (safe under reverse-mode AD via
    double-where masking so Newton line search rejects inverted states).
    """
    dim = F.shape[-1]
    if dim == 2:
        a, b = F[..., 0, 0], F[..., 0, 1]
        c, d = F[..., 1, 0], F[..., 1, 1]
        det = a * d - b * c
        valid = det > 0.0
        safe_det = jnp.where(valid, det, 1.0)
        inv_det = 1.0 / safe_det
        # F^{-1} = [[d, -b], [-c, a]] / det -> F^{-T} = [[d, -c], [-b, a]] / det
        row0 = jnp.stack([d * inv_det, -c * inv_det], axis=-1)
        row1 = jnp.stack([-b * inv_det, a * inv_det], axis=-1)
        inv_T = jnp.stack([row0, row1], axis=-2)
    elif dim == 3:
        a00, a01, a02 = F[..., 0, 0], F[..., 0, 1], F[..., 0, 2]
        a10, a11, a12 = F[..., 1, 0], F[..., 1, 1], F[..., 1, 2]
        a20, a21, a22 = F[..., 2, 0], F[..., 2, 1], F[..., 2, 2]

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
        valid = det > 0.0
        safe_det = jnp.where(valid, det, 1.0)
        inv_det = 1.0 / safe_det
        # F^{-T} = cofactor(F) / det(F)
        row0 = jnp.stack([c00 * inv_det, c01 * inv_det, c02 * inv_det], axis=-1)
        row1 = jnp.stack([c10 * inv_det, c11 * inv_det, c12 * inv_det], axis=-1)
        row2 = jnp.stack([c20 * inv_det, c21 * inv_det, c22 * inv_det], axis=-1)
        inv_T = jnp.stack([row0, row1, row2], axis=-2)
    else:
        raise ValueError(f"Hyperelasticity supports dim=2 or dim=3, got dim={dim}.")

    inv_T = jnp.where(valid[..., None, None], inv_T, jnp.nan)
    return det, inv_T


class Hyperelasticity(PhysicsModel):
    """Finite-strain hyperelasticity (compressible Neo-Hookean and St. Venant-Kirchhoff)."""

    is_linear: bool = False
    is_symmetric: bool = True

    def __init__(
        self,
        E: float | jax.Array,
        nu: float | jax.Array,
        dim: int = 2,
        model: Literal["neo_hookean", "st_venant_kirchhoff"] = "neo_hookean",
        formulation: Literal["plane_strain", "3d"] | None = None,
    ) -> None:
        if dim not in (2, 3):
            raise ValueError(f"Hyperelasticity requires dim in (2, 3), got {dim}.")
        if formulation is None:
            formulation = "plane_strain" if dim == 2 else "3d"
        expected_form = "plane_strain" if dim == 2 else "3d"
        if formulation != expected_form:
            raise ValueError(
                f"Hyperelasticity for dim={dim} requires formulation='{expected_form}', "
                f"got '{formulation}'."
            )
        if model not in ("neo_hookean", "st_venant_kirchhoff"):
            raise ValueError(
                f"Unknown hyperelastic model '{model}'; expected 'neo_hookean' or "
                "'st_venant_kirchhoff'."
            )

        E_arr = jnp.asarray(E, dtype=jnp.float64)
        nu_arr = jnp.asarray(nu, dtype=jnp.float64)
        if _is_concrete(E_arr) and bool(jnp.any(E_arr <= 0.0)):
            raise ValueError("Young's modulus E must be strictly positive.")
        if _is_concrete(nu_arr) and bool(jnp.any((nu_arr <= -1.0) | (nu_arr >= 0.5))):
            raise ValueError("Poisson's ratio nu must satisfy -1 < nu < 0.5.")

        self.dim = dim
        self.n_components = dim
        self.model = model
        self.formulation = formulation
        self._default_params = {"E": E_arr, "nu": nu_arr}

    def default_params(self) -> dict[str, jax.Array]:
        return dict(self._default_params)

    def _lame(
        self, x_q: jax.Array, params: Any
    ) -> tuple[jax.Array, jax.Array]:
        p = self._default_params if params is None else params
        E_arr = jnp.asarray(p["E"], dtype=jnp.float64)
        nu_arr = jnp.asarray(p["nu"], dtype=jnp.float64)
        E_b, nu_b = _expand_spatial_pair(E_arr, nu_arr, x_q.shape[1])
        mu = E_b / (2.0 * (1.0 + nu_b))
        lam = E_b * nu_b / ((1.0 + nu_b) * (1.0 - 2.0 * nu_b))
        return lam, mu

    def _deformation_gradient(self, grad_u_q: jax.Array) -> jax.Array:
        eye = jnp.eye(self.dim, dtype=jnp.float64)
        return eye + grad_u_q

    def _first_piola(
        self, grad_u_q: jax.Array, x_q: jax.Array, params: Any
    ) -> jax.Array:
        F = self._deformation_gradient(grad_u_q)
        lam, mu = self._lame(x_q, params)
        lam_e = lam[..., None, None]
        mu_e = mu[..., None, None]

        if self.model == "neo_hookean":
            J, F_inv_T = _det_and_inv_T(F)
            valid = J > 0.0
            safe_J = jnp.where(valid, J, 1.0)
            log_J = jnp.where(valid, jnp.log(safe_J), jnp.nan)
            return mu_e * (F - F_inv_T) + (lam_e * log_J[..., None, None]) * F_inv_T

        # St. Venant-Kirchhoff
        eye = jnp.eye(self.dim, dtype=jnp.float64)
        E_gl = 0.5 * (jnp.einsum("eqki,eqkj->eqij", F, F) - eye)
        tr_E = jnp.trace(E_gl, axis1=-2, axis2=-1)
        S = lam_e * tr_E[..., None, None] * eye + 2.0 * mu_e * E_gl
        return jnp.einsum("eqik,eqkj->eqij", F, S)

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[None, jax.Array]:
        P = self._first_piola(grad_u_q, x_q, params)
        return None, P

    def _eval_F(
        self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any
    ) -> jax.Array:
        return self._deformation_gradient(grad_u_q)

    def _eval_E_gl(
        self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any
    ) -> jax.Array:
        F = self._deformation_gradient(grad_u_q)
        eye = jnp.eye(self.dim, dtype=jnp.float64)
        return 0.5 * (jnp.einsum("eqki,eqkj->eqij", F, F) - eye)

    def _eval_P(
        self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any
    ) -> jax.Array:
        return self._first_piola(grad_u_q, x_q, params)

    def _eval_cauchy(
        self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any
    ) -> jax.Array:
        F = self._deformation_gradient(grad_u_q)
        P = self._first_piola(grad_u_q, x_q, params)
        J, _ = _det_and_inv_T(F)
        valid = J > 0.0
        safe_J = jnp.where(valid, J, 1.0)
        sigma = jnp.einsum("eqik,eqjk->eqij", P, F) / safe_J[..., None, None]
        return jnp.where(valid[..., None, None], sigma, jnp.nan)

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        return {
            "deformation_gradient": DerivedQuantitySpec(
                name="deformation_gradient",
                evaluator=self._eval_F,
                description="Deformation gradient F = I + grad(u).",
            ),
            "green_lagrange_strain": DerivedQuantitySpec(
                name="green_lagrange_strain",
                evaluator=self._eval_E_gl,
                description="Green-Lagrange strain tensor E = 0.5*(F^T F - I).",
            ),
            "first_piola_kirchhoff_stress": DerivedQuantitySpec(
                name="first_piola_kirchhoff_stress",
                evaluator=self._eval_P,
                description="First Piola-Kirchhoff stress tensor P = dW/dF.",
            ),
            "cauchy_stress": DerivedQuantitySpec(
                name="cauchy_stress",
                evaluator=self._eval_cauchy,
                description="Cauchy stress tensor sigma = (1/J) * P * F^T.",
            ),
        }
