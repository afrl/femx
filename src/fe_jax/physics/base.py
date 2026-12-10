"""General multi-physics constitutive protocol and derived-quantity specification."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable

import jax


@dataclass(frozen=True)
class DerivedQuantitySpec:
    """Metadata and quadrature-point evaluator for a physics derived quantity.

    The ``evaluator`` callable maps ``(u_q, grad_u_q, x_q, params)`` with shapes
    ``(E, Q, U)``, ``(E, Q, U, D)``, and ``(E, Q, D)`` to an array of shape
    ``(E, Q, *val_shape)``.
    """

    name: str
    evaluator: Callable[[jax.Array, jax.Array, jax.Array, Any], jax.Array]
    description: str = ""


class PhysicsModel(ABC):
    """Abstract base class for weak-form PDE physics models.

    Universal tensor index conventions:
    - Primary field at quadrature points: ``u_q`` of shape ``(E, Q, U)``.
    - Spatial gradient: ``grad_u_q`` of shape ``(E, Q, U, D)`` with
      ``grad_u_q[..., i, j] = d(u_i) / d(x_j)``.
    - Weak-form residual integrand:
      ``R_e[e, a, i] = sum_q (sum_j dphi_dx[e,q,a,j] * grad_flux[e,q,i,j]
                              + phi[q,a] * value_flux[e,q,i]) * JxW[e,q]``.
    - 4th-order material tangent (optional fast linear path):
      ``C[..., i, j, k, l] = d(grad_flux_{ij}) / d(grad_u_{kl})`` with shape
      ``(U, D, U, D)`` (spatially uniform) or ``(E, Q, U, D, U, D)``.
    """

    n_components: int
    dim: int
    is_linear: bool = False
    is_symmetric: bool = True

    @abstractmethod
    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[jax.Array | None, jax.Array]:
        """Return weak-form ``(value_flux, grad_flux)`` at quadrature points."""

    def material_tangent(
        self,
        x_q: jax.Array,
        params: Any,
    ) -> jax.Array | None:
        """Optional analytical tangent ``d(grad_flux) / d(grad_u)`` for linear assembly."""
        return None

    def reaction_tangent(
        self,
        x_q: jax.Array,
        params: Any,
    ) -> jax.Array | None:
        """Optional analytical tangent ``d(value_flux) / d(u)`` for linear assembly."""
        return None

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        """Return mapping of derived-quantity names to ``DerivedQuantitySpec``."""
        return {}

    def default_params(self) -> Any:
        """Return default JAX pytree/array of physical model parameters."""
        return None
