"""1D/2D/3D nonlinear and linear 2-node structural truss elements."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from .base import DerivedQuantitySpec, PhysicsModel

TrussStrainMeasure = Literal["linear", "green_lagrange", "engineering", "logarithmic"]
_VALID_TRUSS_STRAINS: tuple[str, ...] = (
    "linear",
    "green_lagrange",
    "engineering",
    "logarithmic",
)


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
        f"Expected scalar or per-element ({n_elem},) truss parameter, got shape {arr.shape}."
    )


class TrussPhysics(PhysicsModel):
    """2-node axial truss element physics in 1D, 2D, or 3D.

    Formulated variationally from the element strain-energy functional

    .. math::
        \\Pi_e(\\mathbf{u}_e) = \\frac{1}{2} E_e A_e L_{0,e}
        \\bigl(\\varepsilon(\\mathbf{u}_e) + \\varepsilon_{\\text{pre}, e}\\bigr)^2,

    so the internal nodal force vector :math:`\\mathbf{r}_e = \\partial \\Pi_e / \\partial \\mathbf{u}_e`
    and analytical tangent stiffness :math:`\\mathbf{K}_e = \\partial^2 \\Pi_e / \\partial \\mathbf{u}_e^2`
    (including exact geometric stiffness :math:`\\frac{N}{L_{\\text{cur}}}(\\mathbf{I} - \\mathbf{e}_{\\text{cur}} \\otimes \\mathbf{e}_{\\text{cur}})`)
    are strictly symmetric and exact to machine precision for all supported strain measures.
    """

    uses_element_kernel: bool = True
    is_symmetric: bool = True
    is_stateful: bool = False

    def __init__(
        self,
        E: float | np.ndarray | jax.Array = 1.0,
        A: float | np.ndarray | jax.Array = 1.0,
        *,
        dim: int = 3,
        pre_strain: float | np.ndarray | jax.Array = 0.0,
        strain_measure: TrussStrainMeasure = "green_lagrange",
    ) -> None:
        if int(dim) not in (1, 2, 3):
            raise ValueError(f"TrussPhysics requires dim in (1, 2, 3), got {dim}.")
        if strain_measure not in _VALID_TRUSS_STRAINS:
            raise ValueError(
                f"Unsupported strain_measure={strain_measure!r}; expected one of {_VALID_TRUSS_STRAINS}."
            )

        self.dim = int(dim)
        self.n_components = int(dim)
        self.strain_measure: TrussStrainMeasure = strain_measure
        self.is_symmetric = True
        self.is_stateful = False
        self.is_linear = (strain_measure == "linear") and _is_concrete_zero(pre_strain)

        self._default_params: dict[str, jax.Array] = {
            "E": jnp.asarray(E, dtype=jnp.float64),
            "A": jnp.asarray(A, dtype=jnp.float64),
            "pre_strain": jnp.asarray(pre_strain, dtype=jnp.float64),
        }

    def default_params(self) -> dict[str, jax.Array]:
        return dict(self._default_params)

    def _unpack_params(
        self, params: Any, n_elem: int
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        if params is None:
            p_src: Any = self._default_params
        else:
            p_src = params

        if isinstance(p_src, Mapping):
            E_raw = p_src.get("E", self._default_params["E"])
            A_raw = p_src.get("A", self._default_params["A"])
            pre_raw = p_src.get("pre_strain", self._default_params["pre_strain"])
            return (
                _broadcast_elem_param(E_raw, n_elem),
                _broadcast_elem_param(A_raw, n_elem),
                _broadcast_elem_param(pre_raw, n_elem),
            )

        arr = jnp.asarray(p_src, dtype=jnp.float64)
        if arr.ndim == 1 and arr.shape[0] in (2, 3):
            E_v = _broadcast_elem_param(arr[0], n_elem)
            A_v = _broadcast_elem_param(arr[1], n_elem)
            pre_v = (
                _broadcast_elem_param(arr[2], n_elem)
                if arr.shape[0] == 3
                else _broadcast_elem_param(self._default_params["pre_strain"], n_elem)
            )
            return E_v, A_v, pre_v
        if arr.ndim == 2 and arr.shape[0] == n_elem and arr.shape[1] in (2, 3):
            E_v = arr[:, 0]
            A_v = arr[:, 1]
            pre_v = (
                arr[:, 2]
                if arr.shape[1] == 3
                else _broadcast_elem_param(self._default_params["pre_strain"], n_elem)
            )
            return E_v, A_v, pre_v
        raise TypeError(
            f"Unsupported TrussPhysics params of type {type(p_src).__name__}; expected Mapping or (E, 2|3) array."
        )

    def _kinematics_and_response(
        self,
        u_e: jax.Array,
        x_e: jax.Array,
        params: Any,
    ) -> tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ]:
        """Return ``(eps, stress, N_chord, dN_dL, energy_per_len, L0, L_cur, dir_vec)``."""
        if x_e.ndim != 3 or x_e.shape[1] != 2 or x_e.shape[2] != self.dim:
            raise ValueError(
                f"TrussPhysics expects 2-node x_e of shape (E, 2, {self.dim}), got {x_e.shape}."
            )
        n_elem = x_e.shape[0]
        E, A, eps_pre = self._unpack_params(params, n_elem)

        dx_ref = x_e[:, 1, :] - x_e[:, 0, :]  # (E, D)
        L0_sq = jnp.sum(dx_ref * dx_ref, axis=-1)
        L0 = jnp.sqrt(jnp.maximum(L0_sq, 1e-60))
        e0 = dx_ref / L0[:, None]

        du = u_e[:, 1, :] - u_e[:, 0, :]  # (E, D)

        if self.strain_measure == "linear":
            dl_lin = jnp.sum(e0 * du, axis=-1)
            eps = dl_lin / L0
            eps_tot = eps + eps_pre
            stress = E * eps_tot
            N_chord = A * stress
            dN_dL = (E * A) / L0
            energy_per_len = 0.5 * E * A * (eps_tot * eps_tot)
            return eps, stress, N_chord, dN_dL, energy_per_len, L0, L0 + dl_lin, e0

        dx_cur = dx_ref + du
        L_cur_sq = jnp.sum(dx_cur * dx_cur, axis=-1)
        L_cur = jnp.sqrt(jnp.maximum(L_cur_sq, 1e-60))
        e_cur = dx_cur / L_cur[:, None]

        if self.strain_measure == "engineering":
            eps = (L_cur - L0) / L0
            eps_tot = eps + eps_pre
            stress = E * eps_tot
            N_chord = A * stress
            dN_dL = (E * A) / L0
        elif self.strain_measure == "green_lagrange":
            eps = 0.5 * (L_cur_sq - L0_sq) / L0_sq
            eps_tot = eps + eps_pre
            stress = E * eps_tot  # 2nd Piola-Kirchhoff axial stress
            stretch = L_cur / L0
            N_chord = (A * stress) * stretch  # Spatial chord force d(Pi_e)/d(L_cur)
            dN_dL = (E * A / L0) * (stretch * stretch + eps_tot)
        elif self.strain_measure == "logarithmic":
            stretch = L_cur / L0
            eps = jnp.log(stretch)
            eps_tot = eps + eps_pre
            stress = E * eps_tot  # Kirchhoff / work-conjugate logarithmic stress
            inv_stretch = L0 / L_cur
            N_chord = (A * stress) * inv_stretch  # Spatial chord force d(Pi_e)/d(L_cur)
            dN_dL = (E * A * L0 / (L_cur * L_cur)) * (1.0 - eps_tot)
        else:  # pragma: no cover
            raise ValueError(f"Unsupported strain_measure={self.strain_measure!r}.")

        energy_per_len = 0.5 * E * A * (eps_tot * eps_tot)
        return eps, stress, N_chord, dN_dL, energy_per_len, L0, L_cur, e_cur

    def element_residual(
        self,
        u_e: jax.Array,
        x_e: jax.Array,
        params: Any,
        state: Any = None,
    ) -> tuple[jax.Array, Any]:
        """Compute 2-node internal force residual ``(E, 2, D)``."""
        _, _, N_chord, _, _, _, _, dir_vec = self._kinematics_and_response(u_e, x_e, params)
        f1 = N_chord[:, None] * dir_vec  # (E, D)
        r_e = jnp.stack([-f1, f1], axis=1)
        return r_e, state

    def element_stiffness(
        self,
        u_e: jax.Array | None,
        x_e: jax.Array,
        params: Any,
        state: Any = None,
    ) -> jax.Array:
        """Compute exact analytical element tangent stiffness ``(E, 2*D, 2*D)``."""
        n_elem = x_e.shape[0]
        d = self.dim
        u_eff = (
            jnp.zeros((n_elem, 2, d), dtype=jnp.float64)
            if u_e is None
            else jnp.asarray(u_e, dtype=jnp.float64)
        )
        _, _, N_chord, dN_dL, _, _, L_cur, dir_vec = self._kinematics_and_response(
            u_eff, x_e, params
        )

        eeT = dir_vec[:, :, None] * dir_vec[:, None, :]  # (E, D, D)
        if self.strain_measure == "linear":
            k_sub = dN_dL[:, None, None] * eeT
        else:
            eye = jnp.eye(d, dtype=jnp.float64)[None, :, :]
            proj_perp = eye - eeT
            k_geo = (N_chord / jnp.maximum(L_cur, 1e-30))[:, None, None] * proj_perp
            k_sub = dN_dL[:, None, None] * eeT + k_geo

        top = jnp.concatenate([k_sub, -k_sub], axis=2)
        bot = jnp.concatenate([-k_sub, k_sub], axis=2)
        return jnp.concatenate([top, bot], axis=1)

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
        """Evaluate truss derived quantity of shape ``(E, Q, *val_shape)``."""
        q_cnt = 2 if n_quad is None else int(n_quad)
        if q_cnt < 1:
            raise ValueError(f"n_quad must be >= 1, got {n_quad}.")
        eps, stress, N_chord, _, energy_per_len, _, _, _ = self._kinematics_and_response(
            u_e, x_e, params
        )
        if name == "axial_strain":
            val = eps
        elif name == "axial_force":
            val = N_chord
        elif name == "axial_stress":
            val = stress
        elif name == "strain_energy":
            val = energy_per_len
        else:
            raise KeyError(
                f"Unknown derived quantity {name!r} for TrussPhysics. "
                f"Available: {tuple(self.derived_quantities().keys())}."
            )
        return jnp.broadcast_to(
            val[:, None, ...], (val.shape[0], q_cnt, *val.shape[1:])
        )

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        def _unused(u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any) -> jax.Array:
            raise NotImplementedError("TrussPhysics dispatches derived quantities via evaluate_element_derived.")

        return {
            "axial_strain": DerivedQuantitySpec(
                name="axial_strain",
                evaluator=_unused,
                description="Element axial strain measure.",
            ),
            "axial_force": DerivedQuantitySpec(
                name="axial_force",
                evaluator=_unused,
                description="Spatial chord axial internal force N.",
            ),
            "axial_stress": DerivedQuantitySpec(
                name="axial_stress",
                evaluator=_unused,
                description="Work-conjugate axial stress E * (eps + pre_strain).",
            ),
            "strain_energy": DerivedQuantitySpec(
                name="strain_energy",
                evaluator=_unused,
                description="Axial strain energy per unit reference length 0.5 * E * A * (eps + pre_strain)^2.",
            ),
        }


__all__ = [
    "TrussPhysics",
    "TrussStrainMeasure",
]
