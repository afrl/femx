"""General multi-physics constitutive protocol and derived-quantity specification."""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from typing import Any, Callable

import jax
import numpy as np


@dataclass(frozen=True)
class DerivedQuantitySpec:
    """Metadata and quadrature-point evaluator for a physics derived quantity.

    - Stateless ``evaluator`` maps ``(u_q, grad_u_q, x_q, params)`` to ``(E, Q, *val_shape)``.
    - Optional ``stateful_evaluator`` maps ``(u_q, grad_u_q, x_q, state, params)`` to
      ``(E, Q, *val_shape)`` for history-dependent laws (e.g., plasticity, damage).
    """

    name: str
    evaluator: Callable[[jax.Array, jax.Array, jax.Array, Any], jax.Array]
    description: str = ""
    stateful_evaluator: Callable[[jax.Array, jax.Array, jax.Array, Any, Any], jax.Array] | None = None

    def evaluate(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
        state: Any = None,
    ) -> jax.Array:
        if self.stateful_evaluator is not None:
            return self.stateful_evaluator(u_q, grad_u_q, x_q, state, params)
        return self.evaluator(u_q, grad_u_q, x_q, params)


class PhysicsModel(ABC):
    """Abstract base class for weak-form PDE and structural element physics models.

    Universal tensor index conventions:
    - Primary field at quadrature points: ``u_q`` of shape ``(E, Q, U)``.
    - Spatial gradient: ``grad_u_q`` of shape ``(E, Q, U, D)`` with
      ``grad_u_q[..., i, j] = d(u_i) / d(x_j)``.
    - Weak-form residual integrand (when ``uses_element_kernel == False``):
      ``R_e[e, a, i] = sum_q (sum_j dphi_dx[e,q,a,j] * grad_flux[e,q,i,j]
                              + phi[q,a] * value_flux[e,q,i]) * JxW[e,q]``.
    - 4th-order material tangent (optional fast linear path):
      ``C[..., i, j, k, l] = d(grad_flux_{ij}) / d(grad_u_{kl})`` with shape
      ``(U, D, U, D)`` (spatially uniform) or ``(E, Q, U, D, U, D)``.
    - Element-kernel models (``uses_element_kernel == True``, e.g. beams and trusses)
      implement :meth:`element_residual` (and optionally :meth:`element_stiffness`
      and :meth:`evaluate_element_derived`).
    """

    n_components: int
    dim: int
    is_linear: bool = False
    is_symmetric: bool = True
    is_stateful: bool = False
    uses_element_kernel: bool = False

    def __new__(cls, *args: Any, **kwargs: Any) -> PhysicsModel:
        if cls is PhysicsModel:
            raise TypeError("Can't instantiate abstract class PhysicsModel directly.")
        if getattr(cls, "uses_element_kernel", False):
            if cls.element_residual is PhysicsModel.element_residual:
                raise TypeError(
                    f"Can't instantiate {cls.__name__} with uses_element_kernel=True "
                    f"without implementing element_residual."
                )
        else:
            if (
                cls.residual_integrand is PhysicsModel.residual_integrand
                and cls.constitutive_update is PhysicsModel.constitutive_update
            ):
                raise TypeError(
                    f"Can't instantiate abstract class {cls.__name__} without "
                    f"implementing residual_integrand."
                )
        return super().__new__(cls)

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[jax.Array | None, jax.Array]:
        """Return weak-form ``(value_flux, grad_flux)`` at quadrature points."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement quadrature residual_integrand."
        )

    def init_state(self, n_elements: int, n_quad: int) -> Any:
        """Initialize quadrature-point internal history state (``None`` for stateless models)."""
        return None

    def sanitize_projected_state(
        self,
        state: Any,
        params: Any = None,
    ) -> Any:
        """Enforce physical bounds and algebraic invariants on a projected quadrature state PyTree."""
        del params
        return state

    def constitutive_update(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        state_old: Any,
        params: Any,
    ) -> tuple[jax.Array | None, jax.Array, Any]:
        """Evaluate ``(value_flux, grad_flux, state_new)`` given previous quadrature state.

        Stateless models inherit this default implementation calling
        :meth:`residual_integrand` and returning ``state_old`` unchanged.
        """
        val_f, grad_f = self.residual_integrand(u_q, grad_u_q, x_q, params)
        return val_f, grad_f, state_old

    def element_residual(
        self,
        u_e: jax.Array,
        x_e: jax.Array,
        params: Any,
        state: Any = None,
    ) -> tuple[jax.Array, Any]:
        """Return ``(r_e, state_new)`` for element-kernel physics (``uses_element_kernel=True``).

        Parameters
        ----------
        u_e : jax.Array of shape ``(E, N, U)``
        x_e : jax.Array of shape ``(E, N, D)``
        params : Any
        state : Any, optional

        Returns
        -------
        r_e : jax.Array of shape ``(E, N, U)``
        state_new : Any
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement element_residual."
        )

    def element_stiffness(
        self,
        u_e: jax.Array | None,
        x_e: jax.Array,
        params: Any,
        state: Any = None,
    ) -> jax.Array | None:
        """Optional analytical element tangent ``(E, N*U, N*U)`` for element-kernel physics.

        Returning ``None`` falls back automatically to batched ``jax.vmap(jax.jacfwd(...))``.
        """
        return None

    def evaluate_element_derived(
        self,
        name: str,
        u_e: jax.Array,
        x_e: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_quad: int = 2,
    ) -> jax.Array:
        """Evaluate derived quantity ``name`` of shape ``(E, Q, *val_shape)`` for element-kernel physics."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement evaluate_element_derived."
        )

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

    def param_element_axes(
        self,
        params: Any,
        n_elements: int,
        n_quad: int,
    ) -> Any:
        """Return a pytree matching ``params`` with ``0`` for per-element leaves and ``None`` otherwise.

        Used by the automatic-differentiation element-stiffness assembly path to
        slice spatially varying ``(E, ...)`` or ``(E, Q, ...)`` parameter leaves
        per element without colliding with uniform ``(D, D)`` or ``(U, D, U, D)``
        constitutive tensors.
        """
        dim = self.dim
        u = self.n_components

        def _leaf_axis(leaf: Any) -> int | None:
            if not isinstance(leaf, (jax.Array, np.ndarray)):
                return None
            shape = leaf.shape
            ndim = leaf.ndim
            if ndim == 0 or shape[0] != n_elements:
                return None
            if ndim == 1:
                return 0
            if ndim == 2:
                if shape == (dim, dim) or shape == (u, u):
                    return None
                return 0
            if ndim == 4 and shape == (u, dim, u, dim):
                return None
            return 0

        return jax.tree_util.tree_map(_leaf_axis, params)
