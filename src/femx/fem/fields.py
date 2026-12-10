"""Derived-quantity field container with cell averaging, nodal L2 projection, and L2 error."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Literal

import jax
import jax.numpy as jnp
from jetsci.jax_linear import JacobiPreconditioner, solve_cg

from .space import FunctionSpace


def _get_lumped_project_jit(space: FunctionSpace) -> Callable[[jax.Array, jax.Array], jax.Array]:
    cache = space._projection_cache
    fn = cache.get("lumped_l2")
    if fn is not None:
        return fn

    phi = space.geometry.phi
    cells = space.cells
    n_nodes = space.n_nodes
    m_lump = space.lumped_mass_diag

    @jax.jit
    def _project_lumped(q_flat: jax.Array, JxW: jax.Array) -> jax.Array:
        rhs_e = jnp.einsum("qn,eqk,eq->enk", phi, q_flat, JxW)
        rhs = jnp.zeros((n_nodes, q_flat.shape[2]), dtype=jnp.float64).at[cells].add(rhs_e)
        return rhs / m_lump[:, None]

    cache["lumped_l2"] = _project_lumped
    return _project_lumped


def _get_consistent_project_jit(space: FunctionSpace) -> Callable[[jax.Array, jax.Array], jax.Array]:
    cache = space._projection_cache
    fn = cache.get("consistent_l2")
    if fn is not None:
        return fn

    phi = space.geometry.phi
    space_JxW = space.geometry.JxW
    cells = space.cells
    n_nodes = space.n_nodes
    M_e = jnp.einsum("qn,qm,eq->enm", phi, phi, space_JxW)  # (E, N, N)
    prec = JacobiPreconditioner.from_diagonal(space.consistent_mass_diag)

    def _mass_matvec(v: jax.Array) -> jax.Array:
        y_e = jnp.einsum("enm,em->en", M_e, v[cells])
        return jnp.zeros((n_nodes,), dtype=v.dtype).at[cells].add(y_e)

    def _solve_one_comp(b_col: jax.Array) -> jax.Array:
        x_col, _ = solve_cg(
            _mass_matvec,
            b_col,
            M=prec,
            rtol=1e-14,
            atol=1e-16,
            max_iter=500,
            preconditioner_name="jacobi",
        )
        return x_col

    @jax.jit
    def _project_consistent(q_flat: jax.Array, JxW: jax.Array) -> jax.Array:
        rhs_e = jnp.einsum("qn,eqk,eq->enk", phi, q_flat, JxW)
        rhs = jnp.zeros((n_nodes, q_flat.shape[2]), dtype=jnp.float64).at[cells].add(rhs_e)
        return jax.vmap(_solve_one_comp, in_axes=1, out_axes=1)(rhs)

    cache["consistent_l2"] = _project_consistent
    return _project_consistent


@dataclass(frozen=True)
class FieldOutput:
    """Quadrature-point derived field supporting cell averages, nodal projection, and L2 errors.

    Attributes
    ----------
    name : str
        Derived quantity identifier (e.g. ``"stress"``, ``"strain"``, ``"heat_flux"``).
    quadrature_values : jax.Array of shape ``(E, Q, *val_shape)``, float64
        Values evaluated at physical quadrature points.
    quadrature_coords : jax.Array of shape ``(E, Q, D)``, float64
        Physical quadrature point coordinates.
    JxW : jax.Array of shape ``(E, Q)``, float64
        Quadrature integration weights.
    space : FunctionSpace
        Associated finite element function space.
    """

    name: str
    quadrature_values: jax.Array
    quadrature_coords: jax.Array
    JxW: jax.Array
    space: FunctionSpace

    @property
    def val_shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self.quadrature_values.shape[2:])

    @property
    def cell_values(self) -> jax.Array:
        """Volume-weighted element average of shape ``(E, *val_shape)``."""
        n_elem, n_quad = self.JxW.shape
        extra = (1,) * len(self.val_shape)
        w = self.JxW.reshape((n_elem, n_quad) + extra)
        num = jnp.sum(self.quadrature_values * w, axis=1)
        vol = self.space.geometry.element_volumes.reshape((n_elem,) + extra)
        return num / vol

    def nodal_values(
        self,
        method: Literal["lumped_l2", "consistent_l2"] = "lumped_l2",
    ) -> jax.Array:
        """Project quadrature-point field to mesh nodes of shape ``(V, *val_shape)``.

        Parameters
        ----------
        method : ``"lumped_l2"`` or ``"consistent_l2"``, default ``"lumped_l2"``
            - ``"lumped_l2"``: row-sum lumped mass $L^2$ projection ($O(EQ)$ on GPU).
              On element types whose row-sum lumped mass has zero or negative
              entries (such as P2 triangles and P2 tetrahedra), automatically
              delegates to ``"consistent_l2"`` for exact $L^2$ projection.
            - ``"consistent_l2"``: global consistent mass $L^2$ projection solved via
              matrix-free batched element mass matvec + consistent-mass-diagonal
              Jacobi-PCG on GPU.
        """
        if method not in ("lumped_l2", "consistent_l2"):
            raise ValueError(
                f"Unknown nodal projection method {method!r}; expected 'lumped_l2' or 'consistent_l2'."
            )

        n_elem, n_quad = self.JxW.shape
        n_nodes = self.space.n_nodes
        val_shape = self.val_shape
        k_comp = math.prod(val_shape) if val_shape else 1

        q_flat = self.quadrature_values.reshape(n_elem, n_quad, k_comp)

        if method == "lumped_l2" and self.space.has_positive_lumped_mass:
            project_lumped = _get_lumped_project_jit(self.space)
            nodal = project_lumped(q_flat, self.JxW)
            return nodal.reshape((n_nodes,) + val_shape)

        project_consistent = _get_consistent_project_jit(self.space)
        nodal = project_consistent(q_flat, self.JxW)
        return nodal.reshape((n_nodes,) + val_shape)

    def l2_error(self, exact_fn: Callable[[jax.Array], Any]) -> float:
        """Compute exact quadrature $L^2(\\Omega)$ error against ``exact_fn(x)`` (receiving ``(M, D)``)."""
        n_elem, n_quad, dim = self.quadrature_coords.shape
        x_flat = self.quadrature_coords.reshape(n_elem * n_quad, dim)
        exact = jnp.asarray(exact_fn(x_flat), dtype=jnp.float64)

        target_shape = self.quadrature_values.shape
        if self.val_shape == () and exact.shape == (n_elem * n_quad, 1):
            exact = exact[:, 0]
        elif self.val_shape == (1,) and exact.shape == (n_elem * n_quad,):
            exact = exact[:, None]
        exact = exact.reshape(target_shape)

        diff = self.quadrature_values - exact
        if diff.ndim == 2:
            sq = diff * diff
        else:
            sq = jnp.sum(diff * diff, axis=tuple(range(2, diff.ndim)))
        return float(jnp.sqrt(jnp.sum(sq * self.JxW)))

    def l2_norm(self) -> float:
        """Compute exact quadrature $L^2(\\Omega)$ norm of this field."""
        vals = self.quadrature_values
        if vals.ndim == 2:
            sq = vals * vals
        else:
            sq = jnp.sum(vals * vals, axis=tuple(range(2, vals.ndim)))
        return float(jnp.sqrt(jnp.sum(sq * self.JxW)))
