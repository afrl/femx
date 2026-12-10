"""100% physics-agnostic vectorized GPU assembly kernels for residuals, tangents, and operators."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jetsci.jax_linear import CSRMatrix

from ..physics.base import PhysicsModel
from .bcs import NeumannBC, integrate_neumann_bc
from .space import FunctionSpace
from .sparse import assemble_csr_data


def _eval_body_force(
    space: FunctionSpace,
    body_force: float | int | Sequence[float] | np.ndarray | jax.Array | Callable[[jax.Array], Any],
) -> jax.Array:
    """Evaluate body force at quadrature points, returning shape ``(E, Q, U)``."""
    geom = space.geometry
    n_elem, n_quad, dim = geom.x_q.shape
    u = space.n_components

    if callable(body_force):
        x_flat = geom.x_q.reshape(n_elem * n_quad, dim)
        raw = jnp.asarray(body_force(x_flat), dtype=jnp.float64)
        if u == 1:
            if raw.shape == (n_elem * n_quad,):
                return raw.reshape(n_elem, n_quad, 1)
            if raw.shape == (n_elem * n_quad, 1):
                return raw.reshape(n_elem, n_quad, 1)
            raise ValueError(
                f"Scalar body_force must return ({n_elem * n_quad},) or "
                f"({n_elem * n_quad}, 1), got {raw.shape}."
            )
        if raw.shape != (n_elem * n_quad, u):
            raise ValueError(
                f"Vector body_force must return ({n_elem * n_quad}, {u}), got {raw.shape}."
            )
        return raw.reshape(n_elem, n_quad, u)

    arr = jnp.asarray(body_force, dtype=jnp.float64)
    if arr.ndim == 0:
        return jnp.full((n_elem, n_quad, u), arr, dtype=jnp.float64)
    if arr.shape == (u,):
        return jnp.broadcast_to(arr[None, None, :], (n_elem, n_quad, u))
    if u == 1 and arr.shape == (n_elem, n_quad):
        return arr[:, :, None]
    if arr.shape == (n_elem, n_quad, u):
        return arr
    raise ValueError(f"Unsupported body_force shape {arr.shape} for U={u}.")


def assemble_external_load(
    space: FunctionSpace,
    body_force: Any = None,
    neumann_bcs: Sequence[NeumannBC] = (),
) -> jax.Array:
    """Assemble volumetric body forces and boundary/nodal Neumann loads into ``(n_dofs,)``."""
    f_nodes = jnp.zeros((space.n_nodes, space.n_components), dtype=jnp.float64)

    if body_force is not None:
        geom = space.geometry
        b_q = _eval_body_force(space, body_force)
        f_e = jnp.einsum("qn,equ,eq->enu", geom.phi, b_q, geom.JxW)
        f_nodes = f_nodes.at[space.cells].add(f_e)

    for nbc in neumann_bcs:
        f_nodes = f_nodes + integrate_neumann_bc(space, nbc)

    return f_nodes.ravel()


def assemble_internal_residual(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_flat: jax.Array,
    params: Any,
) -> jax.Array:
    """Assemble internal weak-form residual vector ``R_int(u, params)`` of shape ``(n_dofs,)``."""
    geom = space.geometry
    u_nodes = u_flat.reshape(space.n_nodes, space.n_components)
    u_e = u_nodes[space.cells]  # (E, N, U)

    u_q = jnp.einsum("qn,enu->equ", geom.phi, u_e)
    grad_u_q = jnp.einsum("eqnd,enu->equd", geom.dphi_dx, u_e)

    value_flux, grad_flux = physics.residual_integrand(u_q, grad_u_q, geom.x_q, params)
    r_e = jnp.einsum("eqnd,equd,eq->enu", geom.dphi_dx, grad_flux, geom.JxW)
    if value_flux is not None:
        r_e = r_e + jnp.einsum("qn,equ,eq->enu", geom.phi, value_flux, geom.JxW)

    return (
        jnp.zeros((space.n_nodes, space.n_components), dtype=jnp.float64)
        .at[space.cells]
        .add(r_e)
        .ravel()
    )


def assemble_residual(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_flat: jax.Array,
    params: Any,
    body_force: Any = None,
    neumann_load: jax.Array | Sequence[NeumannBC] | None = None,
    *,
    external_load: jax.Array | None = None,
) -> jax.Array:
    """Assemble full weak-form residual ``R(u) = R_int(u) - f_ext`` of shape ``(n_dofs,)``."""
    r = assemble_internal_residual(space, physics, u_flat, params)
    if external_load is not None:
        return r - external_load

    if body_force is not None:
        r = r - assemble_external_load(space, body_force=body_force)
    if neumann_load is not None:
        if isinstance(neumann_load, (jax.Array, np.ndarray)):
            r = r - jnp.asarray(neumann_load, dtype=jnp.float64)
        else:
            r = r - assemble_external_load(space, neumann_bcs=neumann_load)
    return r


def assemble_element_stiffness(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_flat: jax.Array | None,
    params: Any,
) -> jax.Array:
    """Assemble batched element tangent stiffness matrices of shape ``(E, N * U, N * U)``.

    Uses the fast analytical-tangent single-einsum path whenever
    ``physics.material_tangent(x_q, params)`` is implemented, and automatically
    falls back to batched ``vmap(jacfwd(...))`` on GPU for general nonlinear or
    custom ``PhysicsModel`` subclasses.
    """
    geom = space.geometry
    n_elem = space.n_elements
    n_loc = space.element.n_nodes
    u_comp = space.n_components
    n_edofs = n_loc * u_comp

    C = physics.material_tangent(geom.x_q, params)
    M = physics.reaction_tangent(geom.x_q, params)

    if C is not None:
        if C.ndim == 4:
            # Factor out quadrature contraction before multiplying by uniform C (U, D, U, D).
            G = jnp.einsum("eqaj,eqbl,eq->eajbl", geom.dphi_dx, geom.dphi_dx, geom.JxW)
            K_5d = jnp.einsum("eajbl,ijkl->eaibk", G, C)
        elif C.ndim == 6:
            w_dphi = geom.dphi_dx * geom.JxW[:, :, None, None]
            C_dphi = jnp.einsum("eqijkl,eqbl->eqijbk", C, geom.dphi_dx)
            K_5d = jnp.einsum("eqaj,eqijbk->eaibk", w_dphi, C_dphi)
        else:
            raise ValueError(
                f"material_tangent must have shape (U, D, U, D) or (E, Q, U, D, U, D), "
                f"got {C.shape}."
            )

        if M is not None:
            if M.ndim == 2:
                M_geom = jnp.einsum("qa,qb,eq->eab", geom.phi, geom.phi, geom.JxW)
                K_5d = K_5d + jnp.einsum("eab,ik->eaibk", M_geom, M)
            elif M.ndim == 4:
                K_5d = K_5d + jnp.einsum(
                    "qa,qb,eqik,eq->eaibk", geom.phi, geom.phi, M, geom.JxW
                )
            else:
                raise ValueError(
                    f"reaction_tangent must have shape (U, U) or (E, Q, U, U), got {M.shape}."
                )

        return K_5d.reshape(n_elem, n_edofs, n_edofs)

    # General AD tangent path via vmap(jacfwd), slicing per-element parameter
    # leaves along axis 0 while keeping uniform/scalar/tensor params broadcast.
    u_vec = space.zeros() if u_flat is None else u_flat
    u_e = u_vec.reshape(space.n_nodes, u_comp)[space.cells].reshape(n_elem, n_edofs)
    phi = geom.phi
    n_quad = geom.x_q.shape[1]

    p_eff = physics.default_params() if params is None else params
    param_axes = physics.param_element_axes(p_eff, n_elem, n_quad)

    def _single_elem_residual(
        u_el_flat: jax.Array,
        dphi_el: jax.Array,
        jxw_el: jax.Array,
        xq_el: jax.Array,
        p_el: Any,
    ) -> jax.Array:
        u_el = u_el_flat.reshape(n_loc, u_comp)
        u_q = jnp.einsum("qn,nu->qu", phi, u_el)[None, ...]
        grad_u_q = jnp.einsum("qnd,nu->qud", dphi_el, u_el)[None, ...]
        # Restore leading element axis of size 1 for sliced per-element leaves.
        p_batched = jax.tree_util.tree_map(
            lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
            p_el,
            param_axes,
            is_leaf=lambda x: x is None,
        )
        val_f, grad_f = physics.residual_integrand(
            u_q, grad_u_q, xq_el[None, ...], p_batched
        )
        r_el = jnp.einsum("qnd,qud,q->nu", dphi_el, grad_f[0], jxw_el)
        if val_f is not None:
            r_el = r_el + jnp.einsum("qn,qu,q->nu", phi, val_f[0], jxw_el)
        return r_el.ravel()

    return jax.vmap(
        jax.jacfwd(_single_elem_residual, argnums=0),
        in_axes=(0, 0, 0, 0, param_axes),
    )(u_e, geom.dphi_dx, geom.JxW, geom.x_q, p_eff)


def assemble_tangent_csr(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_flat: jax.Array | None,
    params: Any,
) -> CSRMatrix:
    """Assemble global tangent matrix into a GPU :class:`CSRMatrix`."""
    K_e = assemble_element_stiffness(space, physics, u_flat, params)
    return assemble_csr_data(K_e, space.sparsity_pattern)


def extract_nodal_diagonal_blocks(
    K_e: jax.Array,
    cells: jax.Array,
    n_nodes: int,
    n_components: int,
    constrained_mask: jax.Array | None = None,
) -> jax.Array:
    """Extract exact ``(V, U, U)`` nodal diagonal blocks from element matrices ``K_e``.

    When ``constrained_mask`` is provided, applies symmetric Dirichlet elimination
    inside each nodal ``U x U`` block (zeroing constrained local rows/columns and
    setting their diagonal entries to ``1.0``) for roller and mixed nodal BCs.
    """
    n_elem = K_e.shape[0]
    n_loc = cells.shape[1]
    u = int(n_components)
    K_5d = K_e.reshape(n_elem, n_loc, u, n_loc, u)
    # Extract node-diagonal blocks a == b -> shape (E, U, U, N) -> (E, N, U, U).
    diag_e = jnp.moveaxis(jnp.diagonal(K_5d, axis1=1, axis2=3), -1, 1)
    blocks = (
        jnp.zeros((n_nodes, u, u), dtype=K_e.dtype)
        .at[cells]
        .add(diag_e)
    )

    if constrained_mask is not None:
        mask_2d = jnp.asarray(constrained_mask, dtype=jnp.bool_).reshape(n_nodes, u)
        keep = ~(mask_2d[:, :, None] | mask_2d[:, None, :])
        blocks = jnp.where(keep, blocks, jnp.asarray(0.0, dtype=blocks.dtype))
        eye_bool = jnp.eye(u, dtype=jnp.bool_)[None, :, :]
        blocks = jnp.where(
            mask_2d[:, :, None] & eye_bool,
            jnp.asarray(1.0, dtype=blocks.dtype),
            blocks,
        )
    return blocks


def make_matrix_free_operator(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_flat: jax.Array | None,
    params: Any,
    constrained_mask: jax.Array | None = None,
) -> Callable[[jax.Array], jax.Array]:
    """Build a GPU matrix-free tangent operator ``v -> K_bc @ v`` reusing cached geometry."""
    geom = space.geometry
    cells = space.cells
    n_nodes = space.n_nodes
    u_comp = space.n_components
    mask = (
        None
        if constrained_mask is None
        else jnp.asarray(constrained_mask, dtype=jnp.bool_)
    )

    C = physics.material_tangent(geom.x_q, params) if physics.is_linear else None
    M = physics.reaction_tangent(geom.x_q, params) if physics.is_linear else None

    if C is not None:
        w_dphi = geom.dphi_dx * geom.JxW[:, :, None, None]

        def _linear_apply(v_free: jax.Array) -> jax.Array:
            v_e = v_free.reshape(n_nodes, u_comp)[cells]
            grad_v = jnp.einsum("eqnd,enu->equd", geom.dphi_dx, v_e)
            if C.ndim == 4:
                flux = jnp.einsum("ijkl,eqkl->eqij", C, grad_v)
            else:
                flux = jnp.einsum("eqijkl,eqkl->eqij", C, grad_v)
            y_e = jnp.einsum("eqnd,equd->enu", w_dphi, flux)
            if M is not None:
                v_q = jnp.einsum("qn,enu->equ", geom.phi, v_e)
                if M.ndim == 2:
                    r_q = jnp.einsum("ik,eqk->eqi", M, v_q)
                else:
                    r_q = jnp.einsum("eqik,eqk->eqi", M, v_q)
                y_e = y_e + jnp.einsum("qn,equ,eq->enu", geom.phi, r_q, geom.JxW)
            return (
                jnp.zeros((n_nodes, u_comp), dtype=v_free.dtype)
                .at[cells]
                .add(y_e)
                .ravel()
            )

        if mask is None:
            return _linear_apply

        def _linear_bc_matvec(v: jax.Array) -> jax.Array:
            v_free = jnp.where(mask, jnp.asarray(0.0, dtype=v.dtype), v)
            y = _linear_apply(v_free)
            return jnp.where(mask, v, y)

        return _linear_bc_matvec

    u_base = space.zeros() if u_flat is None else u_flat

    def _jvp_apply(v_free: jax.Array) -> jax.Array:
        _, y = jax.jvp(
            lambda u_: assemble_internal_residual(space, physics, u_, params),
            (u_base,),
            (v_free,),
        )
        return y

    if mask is None:
        return _jvp_apply

    def _jvp_bc_matvec(v: jax.Array) -> jax.Array:
        v_free = jnp.where(mask, jnp.asarray(0.0, dtype=v.dtype), v)
        y = _jvp_apply(v_free)
        return jnp.where(mask, v, y)

    return _jvp_bc_matvec
