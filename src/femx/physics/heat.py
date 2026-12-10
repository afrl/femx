"""Steady-state linear (isotropic/anisotropic) and nonlinear heat diffusion."""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from .base import DerivedQuantitySpec, PhysicsModel


def _is_concrete(x: Any) -> bool:
    return not isinstance(x, jax.core.Tracer)


class HeatDiffusion(PhysicsModel):
    """Heat diffusion model governed by ``-div(k grad(T)) = Q`` with Fourier flux ``q = -k grad(T)``."""

    n_components: int = 1
    is_symmetric: bool = True

    def __init__(
        self,
        conductivity: float | np.ndarray | jax.Array | Callable[[jax.Array, Any], jax.Array],
        dim: int = 2,
        *,
        is_linear: bool | None = None,
        params: Any = None,
    ) -> None:
        if dim not in (1, 2, 3):
            raise ValueError(f"HeatDiffusion dimension must be 1, 2, or 3; got {dim}.")
        self.dim = dim
        self.n_components = 1

        if callable(conductivity):
            self._mode = "callable"
            self._conductivity_fn = conductivity
            self.is_linear = False if is_linear is None else bool(is_linear)
            # Temperature-dependent k(T) produces a non-symmetric Newton tangent
            # d/dT_b int k(T) grad(T).grad(phi_a) due to the k'(T) phi_b term.
            self.is_symmetric = self.is_linear
            self._default_params = params
            return

        self._conductivity_fn = None
        self.is_linear = True if is_linear is None else bool(is_linear)
        k_arr = jnp.asarray(conductivity, dtype=jnp.float64)

        if k_arr.ndim == 0:
            if _is_concrete(k_arr) and float(k_arr) <= 0.0:
                raise ValueError(f"Thermal conductivity must be positive, got {float(k_arr)}.")
            self._mode = "isotropic_scalar"
        elif k_arr.ndim == 2 and k_arr.shape == (dim, dim):
            if _is_concrete(k_arr):
                K_np = np.asarray(k_arr, dtype=np.float64)
                if not np.allclose(K_np, K_np.T, atol=1e-12, rtol=1e-12):
                    raise ValueError("Anisotropic conductivity tensor K must be symmetric.")
                if float(np.min(np.linalg.eigvalsh(K_np))) <= 0.0:
                    raise ValueError(
                        "Anisotropic conductivity tensor K must be strictly positive definite."
                    )
            self._mode = "anisotropic_tensor"
        elif k_arr.ndim in (1, 2):
            if _is_concrete(k_arr) and bool(jnp.any(k_arr <= 0.0)):
                raise ValueError("Spatially varying conductivity must be strictly positive.")
            self._mode = "spatial_scalar"
        elif k_arr.ndim in (3, 4) and k_arr.shape[-2:] == (dim, dim):
            if _is_concrete(k_arr) and k_arr.size > 0:
                K_np = np.asarray(k_arr, dtype=np.float64)
                K_T = np.swapaxes(K_np, -1, -2)
                max_norm = max(1.0, float(np.max(np.abs(K_np))))
                if float(np.max(np.abs(K_np - K_T))) > 1e-10 * max_norm:
                    raise ValueError(
                        "Spatially varying conductivity tensor K must be symmetric."
                    )
                if float(np.min(np.linalg.eigvalsh(K_np))) <= 0.0:
                    raise ValueError(
                        "Spatially varying conductivity tensor K must be strictly positive definite."
                    )
            self._mode = "spatial_tensor"
        else:
            raise ValueError(
                f"Invalid conductivity shape {k_arr.shape} for dim={dim}."
            )

        self._default_params = k_arr if params is None else params

    def default_params(self) -> Any:
        return self._default_params

    def param_element_axes(
        self,
        params: Any,
        n_elements: int,
        n_quad: int,
    ) -> Any:
        if self._mode in ("isotropic_scalar", "anisotropic_tensor"):
            return jax.tree_util.tree_map(lambda _: None, params)
        if self._mode in ("spatial_scalar", "spatial_tensor"):
            if (
                isinstance(params, (jax.Array, np.ndarray))
                and params.ndim >= 1
                and params.shape[0] == n_elements
            ):
                return 0
            return jax.tree_util.tree_map(lambda _: None, params)
        return super().param_element_axes(params, n_elements, n_quad)

    def _eval_conductivity_tensor(
        self,
        T_q: jax.Array | None,
        x_q: jax.Array,
        params: Any,
    ) -> jax.Array:
        """Return conductivity tensor of shape ``(D, D)`` or ``(E, Q, D, D)``."""
        p = self._default_params if params is None else params
        eye = jnp.eye(self.dim, dtype=jnp.float64)
        n_elem, n_quad = x_q.shape[0], x_q.shape[1]

        if self._mode == "callable":
            assert self._conductivity_fn is not None and T_q is not None
            k_val = jnp.asarray(self._conductivity_fn(T_q, p), dtype=jnp.float64)
            if k_val.ndim == 0:
                return k_val * eye
            if k_val.shape == (self.dim, self.dim):
                return k_val
            if k_val.shape == (n_elem, n_quad):
                return k_val[..., None, None] * eye
            if k_val.shape == (n_elem, n_quad, self.dim, self.dim):
                return k_val
            raise ValueError(
                f"Nonlinear conductivity callable returned unexpected shape {k_val.shape}."
            )

        k_arr = jnp.asarray(p, dtype=jnp.float64)
        if self._mode == "isotropic_scalar":
            return k_arr * eye
        if self._mode == "anisotropic_tensor":
            return k_arr
        if self._mode == "spatial_scalar":
            if k_arr.ndim == 1:
                k_eq = jnp.broadcast_to(k_arr[:, None], (n_elem, n_quad))
            else:
                k_eq = k_arr
            return k_eq[..., None, None] * eye
        if self._mode == "spatial_tensor":
            if k_arr.ndim == 3:
                return jnp.broadcast_to(
                    k_arr[:, None, :, :], (n_elem, n_quad, self.dim, self.dim)
                )
            return k_arr
        raise AssertionError(f"Unexpected conductivity mode: {self._mode}")

    def _compute_k_grad_T(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> jax.Array:
        grad_T = grad_u_q[..., 0, :]  # (E, Q, D)
        K = self._eval_conductivity_tensor(u_q[..., 0], x_q, params)
        if K.ndim == 2:
            return jnp.einsum("ij,eqj->eqi", K, grad_T)
        return jnp.einsum("eqij,eqj->eqi", K, grad_T)

    def material_tangent(self, x_q: jax.Array, params: Any) -> jax.Array | None:
        if not self.is_linear or self._mode == "callable":
            return None
        K = self._eval_conductivity_tensor(None, x_q, params)
        if K.ndim == 2:
            return K[None, :, None, :]  # (1, D, 1, D)
        return K[:, :, None, :, None, :]  # (E, Q, 1, D, 1, D)

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[None, jax.Array]:
        k_grad_T = self._compute_k_grad_T(u_q, grad_u_q, x_q, params)
        return None, k_grad_T[:, :, None, :]

    def _eval_grad_T(
        self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any
    ) -> jax.Array:
        return grad_u_q[..., 0, :]

    def _eval_heat_flux(
        self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any
    ) -> jax.Array:
        # Fourier's law: q = -k * grad(T)
        return -self._compute_k_grad_T(u_q, grad_u_q, x_q, params)

    def _eval_heat_flux_magnitude(
        self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any
    ) -> jax.Array:
        q = self._eval_heat_flux(u_q, grad_u_q, x_q, params)
        return jnp.linalg.norm(q, axis=-1)

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        return {
            "temperature_gradient": DerivedQuantitySpec(
                name="temperature_gradient",
                evaluator=self._eval_grad_T,
                description="Temperature gradient vector grad(T).",
            ),
            "heat_flux": DerivedQuantitySpec(
                name="heat_flux",
                evaluator=self._eval_heat_flux,
                description="Fourier heat flux vector q = -k * grad(T).",
            ),
            "heat_flux_magnitude": DerivedQuantitySpec(
                name="heat_flux_magnitude",
                evaluator=self._eval_heat_flux_magnitude,
                description="Euclidean magnitude ||q||_2 of the heat flux vector.",
            ),
        }
