"""100% physics-agnostic vectorized GPU assembly kernels for residuals, tangents, and operators.

Supports:
- Classical Bubnov-Galerkin Lagrange spaces (zero-overhead fast path)
- Multi-material :class:`RegionPhysics` block dispatch and stateful quadrature updates
- Structural element-kernel physics (``physics.uses_element_kernel == True``)
- Auxiliary interface/contact :class:`ElementContribution` coupling
- Petrov-Galerkin spaces with learned (a-priori or solution-dependent) trial bases,
  shifted nodal Partition-of-Unity enrichments, and local Schur static condensation
- Memory-lean nodal diagonal block assembly for large-mesh 3D matrix-free solves
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jetsci.jax_linear import CSRMatrix, solve_batched_direct

from ..physics.base import PhysicsModel
from ..physics.regions import RegionPhysics
from .bcs import NeumannBC, integrate_neumann_bc_dofs
from .space import FunctionSpace
from .sparse import SparsityPattern, assemble_csr_data, build_coupled_sparsity_pattern


class ElementContribution(ABC):
    """Physics-agnostic protocol for auxiliary element contributions (cohesive interfaces, contact, etc.)."""

    is_linear: bool = False
    is_symmetric: bool = True
    is_stateful: bool = False
    cache_token: int = 0

    @property
    @abstractmethod
    def elem_dofs_np(self) -> np.ndarray:
        """Host ``int32`` element DOF connectivity of shape ``(E_c, n_edofs_c)``."""

    @property
    def elem_dofs(self) -> jax.Array:
        """Device ``int32`` element DOF connectivity of shape ``(E_c, n_edofs_c)``."""
        return jnp.asarray(self.elem_dofs_np, dtype=jnp.int32)

    def default_params(self) -> Any:
        """Return default parameter pytree for this contribution."""
        return None

    def init_state(self) -> Any:
        """Allocate initial internal state for stateful contributions (or ``None``)."""
        return None

    @abstractmethod
    def assemble_residual(
        self,
        u_flat: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_dofs: int,
    ) -> jax.Array:
        """Assemble contribution internal force vector of shape ``(n_dofs,)``."""

    @abstractmethod
    def assemble_element_stiffness(
        self,
        u_flat: jax.Array | None,
        params: Any,
        state: Any = None,
    ) -> jax.Array:
        """Assemble contribution element tangent matrices of shape ``(E_c, n_edofs_c, n_edofs_c)``."""

    def update_state(
        self,
        u_flat: jax.Array,
        state_old: Any,
        params: Any,
    ) -> Any:
        """Commit end-of-step internal state at converged ``u_flat``."""
        return state_old


def _normalize_contrib_args(
    contributions: Sequence[ElementContribution],
    contrib_params: Sequence[Any],
    contrib_states: Sequence[Any],
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    n_c = len(contributions)
    if n_c == 0:
        return (), ()
    cp_tup = (
        tuple(c.default_params() for c in contributions)
        if len(contrib_params) == 0
        else tuple(
            c.default_params() if p is None else p
            for c, p in zip(contributions, contrib_params)
        )
    )
    cs_tup = (
        tuple(c.init_state() if c.is_stateful else None for c in contributions)
        if len(contrib_states) == 0
        else tuple(
            (c.init_state() if (c.is_stateful and s is None) else s)
            for c, s in zip(contributions, contrib_states)
        )
    )
    return cp_tup, cs_tup


def _eval_body_force(
    space: FunctionSpace,
    body_force: float | int | Sequence[float] | np.ndarray | jax.Array | Callable[[jax.Array], Any],
    *,
    geom: Any = None,
) -> jax.Array:
    """Evaluate body force at quadrature points, returning shape ``(E, Q, U)``."""
    geom = space.geometry if geom is None else geom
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


def _contract_phi_u(phi: jax.Array, u_e: jax.Array) -> jax.Array:
    """Evaluate ``u_q[e, q, u] = sum_n phi[..., q, n] * u_e[e, n, u]`` for 2D or 3D ``phi``."""
    if phi.ndim == 2:
        return jnp.einsum("qn,enu->equ", phi, u_e)
    return jnp.einsum("eqn,enu->equ", phi, u_e)


def _contract_test_value_flux(phi_te: jax.Array, val_flux: jax.Array, JxW: jax.Array) -> jax.Array:
    """Integrate ``sum_q phi_te[..., q, n] * val_flux[e, q, u] * JxW[e, q]``."""
    if phi_te.ndim == 2:
        return jnp.einsum("qn,equ,eq->enu", phi_te, val_flux, JxW)
    return jnp.einsum("eqn,equ,eq->enu", phi_te, val_flux, JxW)


def _contract_phi_phi_M(
    phi_a: jax.Array,
    phi_b: jax.Array,
    M: jax.Array,
    JxW_b: jax.Array,
) -> jax.Array:
    """Assemble reaction-tangent block ``K_5d[e, a, i, b, k]`` for 2D or 3D ``phi_a, phi_b``."""
    a_3d = phi_a.ndim == 3
    b_3d = phi_b.ndim == 3
    if M.ndim == 2:
        if not a_3d and not b_3d:
            M_geom = jnp.einsum("qa,qb,eq->eab", phi_a, phi_b, JxW_b)
        elif not a_3d and b_3d:
            M_geom = jnp.einsum("qa,eqb,eq->eab", phi_a, phi_b, JxW_b)
        elif a_3d and not b_3d:
            M_geom = jnp.einsum("eqa,qb,eq->eab", phi_a, phi_b, JxW_b)
        else:
            M_geom = jnp.einsum("eqa,eqb,eq->eab", phi_a, phi_b, JxW_b)
        return jnp.einsum("eab,ik->eaibk", M_geom, M)
    if M.ndim == 4:
        if not a_3d and not b_3d:
            return jnp.einsum("qa,qb,eqik,eq->eaibk", phi_a, phi_b, M, JxW_b)
        if not a_3d and b_3d:
            return jnp.einsum("qa,eqb,eqik,eq->eaibk", phi_a, phi_b, M, JxW_b)
        if a_3d and not b_3d:
            return jnp.einsum("eqa,qb,eqik,eq->eaibk", phi_a, phi_b, M, JxW_b)
        return jnp.einsum("eqa,eqb,eqik,eq->eaibk", phi_a, phi_b, M, JxW_b)
    raise ValueError(
        f"reaction_tangent must have shape (U, U) or (E, Q, U, U), got {M.shape}."
    )


def assemble_interior_body_load(
    space: FunctionSpace,
    body_force: Any = None,
    *,
    quad_params: Any = None,
) -> jax.Array:
    """Assemble element-local interior bubble external load ``f_b`` of shape ``(E, M_int * U)``."""
    n_b = space.n_interior_bubbles * space.n_components
    if body_force is None or n_b == 0:
        return jnp.zeros((space.n_elements, n_b), dtype=jnp.float64)
    geom, _, test_phi, _ = space.evaluate_geometry(quad_params=quad_params)
    b_q = _eval_body_force(space, body_force, geom=geom)  # (E, Q, U)
    n_nodal = space.n_local_nodal_shape_functions
    phi_te_b = test_phi[..., n_nodal:]  # (Q, M_int) or (E, Q, M_int)
    f_b = _contract_test_value_flux(phi_te_b, b_q, geom.JxW)  # (E, M_int, U)
    return f_b.reshape(space.n_elements, n_b)


def assemble_external_load(
    space: FunctionSpace,
    body_force: Any = None,
    neumann_bcs: Sequence[NeumannBC] = (),
    *,
    quad_params: Any = None,
) -> jax.Array:
    """Assemble volumetric body forces and boundary/nodal Neumann loads into ``(n_dofs,)``.

    For Petrov-Galerkin spaces, integrates against the fixed test space ``V_h``
    (nodal + uncondensed interior test functions when ``condense_interior=False``).
    """
    f_global = space.zeros()

    if body_force is not None:
        geom, _, test_phi, _ = space.evaluate_geometry(quad_params=quad_params)
        b_q = _eval_body_force(space, body_force, geom=geom)
        n_asm = space.n_assembled_local_shape_functions
        phi_te_asm = test_phi[..., :n_asm]
        f_e = _contract_test_value_flux(phi_te_asm, b_q, geom.JxW)  # (E, N_asm, U)
        f_global = f_global + space.scatter_element_vector(f_e)

    for nbc in neumann_bcs:
        f_global = f_global + integrate_neumann_bc_dofs(space, nbc)

    return f_global


# ---------------------------------------------------------------------------
# Element-kernel & homogeneous block helpers (Bubnov-Galerkin)
# ---------------------------------------------------------------------------

def _state_element_axes(state: Any, n_elem: int) -> Any:
    return jax.tree_util.tree_map(
        lambda leaf: 0
        if (leaf is not None and hasattr(leaf, "ndim") and leaf.ndim >= 1 and leaf.shape[0] == n_elem)
        else None,
        state,
        is_leaf=lambda x: x is None,
    )


def _block_element_residual(
    physics_b: PhysicsModel,
    phi: jax.Array,
    dphi_dx_b: jax.Array,
    JxW_b: jax.Array,
    x_q_b: jax.Array,
    u_e_b: jax.Array,
    params_b: Any,
    state_b: Any = None,
    x_e_b: jax.Array | None = None,
) -> jax.Array:
    """Compute element residual ``(E_b, N, U)`` on a single homogeneous element block."""
    if physics_b.uses_element_kernel:
        assert x_e_b is not None
        p_eff = physics_b.default_params() if params_b is None else params_b
        st_in = (
            physics_b.init_state(x_e_b.shape[0], x_q_b.shape[1])
            if (physics_b.is_stateful and state_b is None)
            else state_b
        )
        r_e_b, _ = physics_b.element_residual(u_e_b, x_e_b, p_eff, st_in)
        return r_e_b

    u_q = _contract_phi_u(phi, u_e_b)
    grad_u_q = jnp.einsum("eqnd,enu->equd", dphi_dx_b, u_e_b)

    if physics_b.is_stateful:
        st_in = (
            physics_b.init_state(x_q_b.shape[0], x_q_b.shape[1])
            if state_b is None
            else state_b
        )
        value_flux, grad_flux, _ = physics_b.constitutive_update(
            u_q, grad_u_q, x_q_b, st_in, params_b
        )
    else:
        value_flux, grad_flux = physics_b.residual_integrand(u_q, grad_u_q, x_q_b, params_b)

    r_e = jnp.einsum("eqnd,equd,eq->enu", dphi_dx_b, grad_flux, JxW_b)
    if value_flux is not None:
        r_e = r_e + _contract_test_value_flux(phi, value_flux, JxW_b)
    return r_e


def _assemble_block_stiffness(
    physics_b: PhysicsModel,
    phi: jax.Array,
    dphi_dx_b: jax.Array,
    JxW_b: jax.Array,
    x_q_b: jax.Array,
    u_e_b: jax.Array | None,
    params_b: Any,
    state_b: Any = None,
    x_e_b: jax.Array | None = None,
) -> jax.Array:
    """Assemble element tangent stiffness ``(E_b, N*U, N*U)`` for a homogeneous block."""
    n_elem_b = int(x_q_b.shape[0])
    n_quad = int(x_q_b.shape[1])
    n_loc = int(phi.shape[-1])
    u_comp = int(physics_b.n_components)
    n_edofs = n_loc * u_comp

    if physics_b.uses_element_kernel:
        assert x_e_b is not None
        p_eff = physics_b.default_params() if params_b is None else params_b
        st_eff = (
            physics_b.init_state(n_elem_b, n_quad)
            if (physics_b.is_stateful and state_b is None)
            else state_b
        )
        K_ana = physics_b.element_stiffness(u_e_b, x_e_b, p_eff, st_eff)
        if K_ana is not None:
            return K_ana

        u_eb_flat = (
            jnp.zeros((n_elem_b, n_edofs), dtype=jnp.float64)
            if u_e_b is None
            else u_e_b.reshape(n_elem_b, n_edofs)
        )
        param_axes = physics_b.param_element_axes(p_eff, n_elem_b, n_quad)
        if physics_b.is_stateful:
            state_axes = _state_element_axes(st_eff, n_elem_b)

            def _single_ek_stateful(
                u_el_flat: jax.Array,
                x_el: jax.Array,
                p_el: Any,
                st_el: Any,
            ) -> jax.Array:
                u_el = u_el_flat.reshape(1, n_loc, u_comp)
                p_bat = jax.tree_util.tree_map(
                    lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                    p_el,
                    param_axes,
                    is_leaf=lambda x: x is None,
                )
                st_bat = jax.tree_util.tree_map(
                    lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                    st_el,
                    state_axes,
                    is_leaf=lambda x: x is None,
                )
                r_el, _ = physics_b.element_residual(u_el, x_el[None, ...], p_bat, st_bat)
                return r_el[0].ravel()

            return jax.vmap(
                jax.jacfwd(_single_ek_stateful, argnums=0),
                in_axes=(0, 0, param_axes, state_axes),
            )(u_eb_flat, x_e_b, p_eff, st_eff)

        def _single_ek(
            u_el_flat: jax.Array,
            x_el: jax.Array,
            p_el: Any,
        ) -> jax.Array:
            u_el = u_el_flat.reshape(1, n_loc, u_comp)
            p_bat = jax.tree_util.tree_map(
                lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                p_el,
                param_axes,
                is_leaf=lambda x: x is None,
            )
            r_el, _ = physics_b.element_residual(u_el, x_el[None, ...], p_bat, None)
            return r_el[0].ravel()

        return jax.vmap(
            jax.jacfwd(_single_ek, argnums=0),
            in_axes=(0, 0, param_axes),
        )(u_eb_flat, x_e_b, p_eff)

    C = None if physics_b.is_stateful else physics_b.material_tangent(x_q_b, params_b)
    M = None if physics_b.is_stateful else physics_b.reaction_tangent(x_q_b, params_b)

    if C is not None:
        if C.ndim == 4:
            G = jnp.einsum("eqaj,eqbl,eq->eajbl", dphi_dx_b, dphi_dx_b, JxW_b)
            K_5d = jnp.einsum("eajbl,ijkl->eaibk", G, C)
        elif C.ndim == 6:
            w_dphi = dphi_dx_b * JxW_b[:, :, None, None]
            C_dphi = jnp.einsum("eqijkl,eqbl->eqijbk", C, dphi_dx_b)
            K_5d = jnp.einsum("eqaj,eqijbk->eaibk", w_dphi, C_dphi)
        else:
            raise ValueError(
                f"material_tangent must have shape (U, D, U, D) or (E, Q, U, D, U, D), "
                f"got {C.shape}."
            )

        if M is not None:
            K_5d = K_5d + _contract_phi_phi_M(phi, phi, M, JxW_b)

        return K_5d.reshape(n_elem_b, n_edofs, n_edofs)

    # General AD tangent path via vmap(jacfwd), slicing per-element parameter
    # leaves and (if stateful) frozen quadrature state leaves along axis 0.
    u_eb_flat = (
        jnp.zeros((n_elem_b, n_edofs), dtype=jnp.float64)
        if u_e_b is None
        else u_e_b.reshape(n_elem_b, n_edofs)
    )
    p_eff = physics_b.default_params() if params_b is None else params_b
    param_axes = physics_b.param_element_axes(p_eff, n_elem_b, n_quad)
    phi_axes = 0 if phi.ndim == 3 else None

    if physics_b.is_stateful:
        st_eff = physics_b.init_state(n_elem_b, n_quad) if state_b is None else state_b
        state_axes = _state_element_axes(st_eff, n_elem_b)

        def _single_elem_residual_stateful(
            u_el_flat: jax.Array,
            phi_el: jax.Array,
            dphi_el: jax.Array,
            jxw_el: jax.Array,
            xq_el: jax.Array,
            p_el: Any,
            st_el: Any,
        ) -> jax.Array:
            u_el = u_el_flat.reshape(n_loc, u_comp)
            u_q = jnp.einsum("qn,nu->qu", phi_el, u_el)[None, ...]
            grad_u_q = jnp.einsum("qnd,nu->qud", dphi_el, u_el)[None, ...]
            p_batched = jax.tree_util.tree_map(
                lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                p_el,
                param_axes,
                is_leaf=lambda x: x is None,
            )
            st_batched = jax.tree_util.tree_map(
                lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                st_el,
                state_axes,
                is_leaf=lambda x: x is None,
            )
            val_f, grad_f, _ = physics_b.constitutive_update(
                u_q, grad_u_q, xq_el[None, ...], st_batched, p_batched
            )
            r_el = jnp.einsum("qnd,qud,q->nu", dphi_el, grad_f[0], jxw_el)
            if val_f is not None:
                r_el = r_el + jnp.einsum("qn,qu,q->nu", phi_el, val_f[0], jxw_el)
            return r_el.ravel()

        return jax.vmap(
            jax.jacfwd(_single_elem_residual_stateful, argnums=0),
            in_axes=(0, phi_axes, 0, 0, 0, param_axes, state_axes),
        )(u_eb_flat, phi, dphi_dx_b, JxW_b, x_q_b, p_eff, st_eff)

    def _single_elem_residual(
        u_el_flat: jax.Array,
        phi_el: jax.Array,
        dphi_el: jax.Array,
        jxw_el: jax.Array,
        xq_el: jax.Array,
        p_el: Any,
    ) -> jax.Array:
        u_el = u_el_flat.reshape(n_loc, u_comp)
        u_q = jnp.einsum("qn,nu->qu", phi_el, u_el)[None, ...]
        grad_u_q = jnp.einsum("qnd,nu->qud", dphi_el, u_el)[None, ...]
        p_batched = jax.tree_util.tree_map(
            lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
            p_el,
            param_axes,
            is_leaf=lambda x: x is None,
        )
        val_f, grad_f = physics_b.residual_integrand(
            u_q, grad_u_q, xq_el[None, ...], p_batched
        )
        r_el = jnp.einsum("qnd,qud,q->nu", dphi_el, grad_f[0], jxw_el)
        if val_f is not None:
            r_el = r_el + jnp.einsum("qn,qu,q->nu", phi_el, val_f[0], jxw_el)
        return r_el.ravel()

    return jax.vmap(
        jax.jacfwd(_single_elem_residual, argnums=0),
        in_axes=(0, phi_axes, 0, 0, 0, param_axes),
    )(u_eb_flat, phi, dphi_dx_b, JxW_b, x_q_b, p_eff)


# ---------------------------------------------------------------------------
# Petrov-Galerkin element-level kernels (with RegionPhysics, state, & Schur condensation)
# ---------------------------------------------------------------------------

def _pg_block_element_stiffness(
    physics_b: PhysicsModel,
    phi_te: jax.Array,
    dphi_dx_te_b: jax.Array,
    phi_tr_b: jax.Array,
    dphi_dx_tr_b: jax.Array,
    JxW_b: jax.Array,
    x_q_b: jax.Array,
    u_e_full_b: jax.Array,
    params_b: Any,
    state_b: Any = None,
) -> jax.Array:
    """Assemble ``(E_b, N_loc*U, N_loc*U)`` frozen-basis Petrov-Galerkin tangent for one block."""
    n_elem_b = int(x_q_b.shape[0])
    n_quad = int(x_q_b.shape[1])
    n_loc = int(dphi_dx_tr_b.shape[2])
    u_comp = int(physics_b.n_components)
    n_edofs = n_loc * u_comp

    C = None if physics_b.is_stateful else physics_b.material_tangent(x_q_b, params_b)
    M = None if physics_b.is_stateful else physics_b.reaction_tangent(x_q_b, params_b)

    if C is not None:
        if C.ndim == 4:
            G = jnp.einsum("eqaj,eqbl,eq->eajbl", dphi_dx_te_b, dphi_dx_tr_b, JxW_b)
            K_5d = jnp.einsum("eajbl,ijkl->eaibk", G, C)
        elif C.ndim == 6:
            w_dphi_te = dphi_dx_te_b * JxW_b[:, :, None, None]
            C_dphi_tr = jnp.einsum("eqijkl,eqbl->eqijbk", C, dphi_dx_tr_b)
            K_5d = jnp.einsum("eqaj,eqijbk->eaibk", w_dphi_te, C_dphi_tr)
        else:
            raise ValueError(
                f"material_tangent must have shape (U, D, U, D) or (E, Q, U, D, U, D), "
                f"got {C.shape}."
            )

        if M is not None:
            K_5d = K_5d + _contract_phi_phi_M(phi_te, phi_tr_b, M, JxW_b)

        return K_5d.reshape(n_elem_b, n_edofs, n_edofs)

    p_eff = physics_b.default_params() if params_b is None else params_b
    param_axes = physics_b.param_element_axes(p_eff, n_elem_b, n_quad)
    phi_tr_axes = 0 if phi_tr_b.ndim == 3 else None
    phi_te_axes = 0 if phi_te.ndim == 3 else None

    if physics_b.is_stateful:
        st_eff = physics_b.init_state(n_elem_b, n_quad) if state_b is None else state_b
        state_axes = _state_element_axes(st_eff, n_elem_b)

        def _single_pg_stateful(
            u_el_flat: jax.Array,
            phi_tr_el: jax.Array,
            dphi_tr_el: jax.Array,
            phi_te_el: jax.Array,
            dphi_te_el: jax.Array,
            jxw_el: jax.Array,
            xq_el: jax.Array,
            p_el: Any,
            st_el: Any,
        ) -> jax.Array:
            u_el = u_el_flat.reshape(n_loc, u_comp)
            u_q = jnp.einsum("qn,nu->qu", phi_tr_el, u_el)[None, ...]
            grad_u_q = jnp.einsum("qnd,nu->qud", dphi_tr_el, u_el)[None, ...]
            p_batched = jax.tree_util.tree_map(
                lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                p_el,
                param_axes,
                is_leaf=lambda x: x is None,
            )
            st_batched = jax.tree_util.tree_map(
                lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                st_el,
                state_axes,
                is_leaf=lambda x: x is None,
            )
            val_f, grad_f, _ = physics_b.constitutive_update(
                u_q, grad_u_q, xq_el[None, ...], st_batched, p_batched
            )
            r_el = jnp.einsum("qnd,qud,q->nu", dphi_te_el, grad_f[0], jxw_el)
            if val_f is not None:
                r_el = r_el + jnp.einsum("qn,qu,q->nu", phi_te_el, val_f[0], jxw_el)
            return r_el.ravel()

        return jax.vmap(
            jax.jacfwd(_single_pg_stateful, argnums=0),
            in_axes=(0, phi_tr_axes, 0, phi_te_axes, 0, 0, 0, param_axes, state_axes),
        )(
            u_e_full_b.reshape(n_elem_b, n_edofs),
            phi_tr_b,
            dphi_dx_tr_b,
            phi_te,
            dphi_dx_te_b,
            JxW_b,
            x_q_b,
            p_eff,
            st_eff,
        )

    def _single_elem_res(
        u_el_flat: jax.Array,
        phi_tr_el: jax.Array,
        dphi_tr_el: jax.Array,
        phi_te_el: jax.Array,
        dphi_te_el: jax.Array,
        jxw_el: jax.Array,
        xq_el: jax.Array,
        p_el: Any,
    ) -> jax.Array:
        u_el = u_el_flat.reshape(n_loc, u_comp)
        u_q = jnp.einsum("qn,nu->qu", phi_tr_el, u_el)[None, ...]
        grad_u_q = jnp.einsum("qnd,nu->qud", dphi_tr_el, u_el)[None, ...]
        p_batched = jax.tree_util.tree_map(
            lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
            p_el,
            param_axes,
            is_leaf=lambda x: x is None,
        )
        val_f, grad_f = physics_b.residual_integrand(
            u_q, grad_u_q, xq_el[None, ...], p_batched
        )
        r_el = jnp.einsum("qnd,qud,q->nu", dphi_te_el, grad_f[0], jxw_el)
        if val_f is not None:
            r_el = r_el + jnp.einsum("qn,qu,q->nu", phi_te_el, val_f[0], jxw_el)
        return r_el.ravel()

    return jax.vmap(
        jax.jacfwd(_single_elem_res, argnums=0),
        in_axes=(0, phi_tr_axes, 0, phi_te_axes, 0, 0, 0, param_axes),
    )(
        u_e_full_b.reshape(n_elem_b, n_edofs),
        phi_tr_b,
        dphi_dx_tr_b,
        phi_te,
        dphi_dx_te_b,
        JxW_b,
        x_q_b,
        p_eff,
    )


def _pg_full_element_stiffness(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_e_full: jax.Array,
    params: Any,
    phi_tr: jax.Array,
    dphi_dx_tr: jax.Array,
    state: Any = None,
    *,
    geom: Any = None,
    test_phi: jax.Array | None = None,
    test_dphi_dx: jax.Array | None = None,
) -> jax.Array:
    """Assemble full ``(E, N_loc*U, N_loc*U)`` frozen-basis Petrov-Galerkin tangent."""
    geom = space.geometry if geom is None else geom
    t_phi = space.test_phi if test_phi is None else test_phi
    t_dphi = space.test_dphi_dx if test_dphi_dx is None else test_dphi_dx
    n_elem = space.n_elements
    n_loc = space.n_local_shape_functions
    u_comp = space.n_components
    n_edofs = n_loc * u_comp

    if isinstance(physics, RegionPhysics):
        p_map = physics._unpack_block_params(params)
        s_map = physics._unpack_block_state(state, geom.x_q.shape[1]) if physics.is_stateful else None
        K_e = jnp.zeros((n_elem, n_edofs, n_edofs), dtype=jnp.float64)
        for b in physics.blocks:
            idx = b.elem_idx_jax
            phi_tr_b = phi_tr[idx] if phi_tr.ndim == 3 else phi_tr
            phi_te_b = t_phi[idx] if t_phi.ndim == 3 else t_phi
            K_eb = _pg_block_element_stiffness(
                b.physics,
                phi_te_b,
                t_dphi[idx],
                phi_tr_b,
                dphi_dx_tr[idx],
                geom.JxW[idx],
                geom.x_q[idx],
                u_e_full[idx],
                p_map[b.key],
                state_b=None if s_map is None else s_map[b.key],
            )
            K_e = K_e.at[idx].set(K_eb)
        return K_e

    return _pg_block_element_stiffness(
        physics,
        t_phi,
        t_dphi,
        phi_tr,
        dphi_dx_tr,
        geom.JxW,
        geom.x_q,
        u_e_full,
        params,
        state_b=state,
    )


def _pg_full_element_residual(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_e_full: jax.Array,
    params: Any,
    phi_tr: jax.Array,
    dphi_dx_tr: jax.Array,
    state: Any = None,
    *,
    geom: Any = None,
    test_phi: jax.Array | None = None,
    test_dphi_dx: jax.Array | None = None,
) -> jax.Array:
    """Compute full Petrov-Galerkin element internal residual ``(E, N_loc, U)``."""
    geom = space.geometry if geom is None else geom
    t_phi = space.test_phi if test_phi is None else test_phi
    t_dphi = space.test_dphi_dx if test_dphi_dx is None else test_dphi_dx
    u_q = _contract_phi_u(phi_tr, u_e_full)
    grad_u_q = jnp.einsum("eqnd,enu->equd", dphi_dx_tr, u_e_full)

    if physics.is_stateful:
        st_in = (
            physics.init_state(space.n_elements, geom.x_q.shape[1])
            if state is None
            else state
        )
        value_flux, grad_flux, _ = physics.constitutive_update(
            u_q, grad_u_q, geom.x_q, st_in, params
        )
    else:
        value_flux, grad_flux = physics.residual_integrand(u_q, grad_u_q, geom.x_q, params)

    r_e = jnp.einsum("eqnd,equd,eq->enu", t_dphi, grad_flux, geom.JxW)
    if value_flux is not None:
        r_e = r_e + _contract_test_value_flux(t_phi, value_flux, geom.JxW)
    return r_e


def _solve_condensed_interior_dofs(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_e_nodal: jax.Array,
    params: Any,
    phi_tr: jax.Array,
    dphi_dx_tr: jax.Array,
    f_b_elem: jax.Array,
    state: Any = None,
    *,
    geom: Any = None,
    test_phi: jax.Array | None = None,
    test_dphi_dx: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Solve element-local interior bubble equilibrium ``r_b(u_n, u_b) = f_b`` via batched Schur solve."""
    n_elem = space.n_elements
    n_nodal = space.n_local_nodal_shape_functions
    m_int = space.n_interior_bubbles
    u_comp = space.n_components
    n_n = n_nodal * u_comp
    n_b = m_int * u_comp

    if physics.is_linear and not physics.is_stateful:
        u_zeros_full = jnp.zeros((n_elem, n_nodal + m_int, u_comp), dtype=jnp.float64)
        K_full = _pg_full_element_stiffness(
            space,
            physics,
            u_zeros_full,
            params,
            phi_tr,
            dphi_dx_tr,
            state=state,
            geom=geom,
            test_phi=test_phi,
            test_dphi_dx=test_dphi_dx,
        )
        K_nn = K_full[:, :n_n, :n_n]
        K_nb = K_full[:, :n_n, n_n:]
        K_bn = K_full[:, n_n:, :n_n]
        K_bb = K_full[:, n_n:, n_n:]

        u_n_flat = u_e_nodal.reshape(n_elem, n_n)
        rhs_b = f_b_elem - jnp.einsum("ebn,en->eb", K_bn, u_n_flat)
        u_b_flat = solve_batched_direct(K_bb, rhs_b)  # (E, n_b)
        K_bb_inv_K_bn = solve_batched_direct(K_bb, K_bn)  # (E, n_b, n_n)
        K_cond = K_nn - jnp.einsum("enb,ebm->enm", K_nb, K_bb_inv_K_bn)

        # Condensed internal residual = K_nn u_n + K_nb u_b (exact since K_bn u_n + K_bb u_b = f_b).
        r_n_flat = jnp.einsum("enm,em->en", K_nn, u_n_flat) + jnp.einsum(
            "enb,eb->en", K_nb, u_b_flat
        )
        return u_b_flat.reshape(n_elem, m_int, u_comp), r_n_flat.reshape(n_elem, n_nodal, u_comp), K_cond

    # Nonlinear/stateful physics: local batched Newton on interior DOFs per element.
    u_b_init = jnp.zeros((n_elem, m_int, u_comp), dtype=jnp.float64)

    def _local_newton_step(_, u_b_cur):
        u_full = jnp.concatenate([u_e_nodal, u_b_cur], axis=1)
        r_full = _pg_full_element_residual(
            space,
            physics,
            u_full,
            params,
            phi_tr,
            dphi_dx_tr,
            state=state,
            geom=geom,
            test_phi=test_phi,
            test_dphi_dx=test_dphi_dx,
        )
        r_b = r_full[:, n_nodal:, :].reshape(n_elem, n_b) - f_b_elem
        K_full = _pg_full_element_stiffness(
            space,
            physics,
            u_full,
            params,
            phi_tr,
            dphi_dx_tr,
            state=state,
            geom=geom,
            test_phi=test_phi,
            test_dphi_dx=test_dphi_dx,
        )
        K_bb = K_full[:, n_n:, n_n:]
        du_b = solve_batched_direct(K_bb, -r_b)
        return u_b_cur + du_b.reshape(n_elem, m_int, u_comp)

    u_b_star = jax.lax.fori_loop(0, 8, _local_newton_step, u_b_init)
    u_full_star = jnp.concatenate([u_e_nodal, u_b_star], axis=1)
    r_full_star = _pg_full_element_residual(
        space,
        physics,
        u_full_star,
        params,
        phi_tr,
        dphi_dx_tr,
        state=state,
        geom=geom,
        test_phi=test_phi,
        test_dphi_dx=test_dphi_dx,
    )
    K_full_star = _pg_full_element_stiffness(
        space,
        physics,
        u_full_star,
        params,
        phi_tr,
        dphi_dx_tr,
        state=state,
        geom=geom,
        test_phi=test_phi,
        test_dphi_dx=test_dphi_dx,
    )
    K_nn = K_full_star[:, :n_n, :n_n]
    K_nb = K_full_star[:, :n_n, n_n:]
    K_bn = K_full_star[:, n_n:, :n_n]
    K_bb = K_full_star[:, n_n:, n_n:]
    K_bb_inv_K_bn = solve_batched_direct(K_bb, K_bn)
    K_cond = K_nn - jnp.einsum("enb,ebm->enm", K_nb, K_bb_inv_K_bn)
    return u_b_star, r_full_star[:, :n_nodal, :], K_cond


def recover_condensed_interior_dofs(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_flat: jax.Array,
    params: Any,
    *,
    basis_params: Any = None,
    quad_params: Any = None,
    body_force: Any = None,
    interior_body_load: jax.Array | None = None,
    state: Any = None,
) -> jax.Array | None:
    """Recover converged local interior bubble DOFs ``(E, M_int, U)`` when ``condense_interior=True``."""
    if not space.has_condensed_interior:
        return None
    geom, q_pts, test_phi, test_dphi_dx = space.evaluate_geometry(quad_params=quad_params)
    phi_tr, dphi_dx_tr = space.evaluate_trial_basis(
        basis_params=basis_params, u_flat=u_flat, geom=geom, quad_points=q_pts
    )
    u_e_nodal = space.extract_nodal_element_dofs(u_flat)
    f_b = (
        assemble_interior_body_load(space, body_force, quad_params=quad_params)
        if interior_body_load is None
        else interior_body_load
    )
    u_e_b, _, _ = _solve_condensed_interior_dofs(
        space,
        physics,
        u_e_nodal,
        params,
        phi_tr,
        dphi_dx_tr,
        f_b,
        state=state,
        geom=geom,
        test_phi=test_phi,
        test_dphi_dx=test_dphi_dx,
    )
    return u_e_b


# ---------------------------------------------------------------------------
# Public Global Assembly Kernels
# ---------------------------------------------------------------------------

def _assemble_bulk_internal_residual(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_flat: jax.Array,
    params: Any,
    *,
    state: Any = None,
    basis_params: Any = None,
    quad_params: Any = None,
    interior_body_load: jax.Array | None = None,
) -> jax.Array:
    """Assemble bulk internal weak-form residual ``(n_dofs,)`` without auxiliary contributions."""
    geom, q_pts, test_phi, test_dphi_dx = space.evaluate_geometry(quad_params=quad_params)
    if not space.is_petrov_galerkin:
        u_nodes = u_flat.reshape(space.n_nodes, space.n_components)
        u_e = u_nodes[space.cells]  # (E, N, U)
        x_e = space.cell_coords if physics.uses_element_kernel else None

        if isinstance(physics, RegionPhysics):
            p_map = physics._unpack_block_params(params)
            s_map = (
                physics._unpack_block_state(state, geom.x_q.shape[1])
                if physics.is_stateful
                else None
            )
            r_e = jnp.zeros_like(u_e)
            for b in physics.blocks:
                idx = b.elem_idx_jax
                phi_b = geom.phi[idx] if geom.phi.ndim == 3 else geom.phi
                x_eb = space.cell_coords[idx] if b.physics.uses_element_kernel else None
                r_eb = _block_element_residual(
                    b.physics,
                    phi_b,
                    geom.dphi_dx[idx],
                    geom.JxW[idx],
                    geom.x_q[idx],
                    u_e[idx],
                    p_map[b.key],
                    state_b=None if s_map is None else s_map[b.key],
                    x_e_b=x_eb,
                )
                r_e = r_e.at[idx].set(r_eb)
        else:
            r_e = _block_element_residual(
                physics,
                geom.phi,
                geom.dphi_dx,
                geom.JxW,
                geom.x_q,
                u_e,
                params,
                state_b=state,
                x_e_b=x_e,
            )

        return (
            jnp.zeros((space.n_nodes, space.n_components), dtype=jnp.float64)
            .at[space.cells]
            .add(r_e)
            .ravel()
        )

    phi_tr, dphi_dx_tr = space.evaluate_trial_basis(
        basis_params=basis_params, u_flat=u_flat, geom=geom, quad_points=q_pts
    )
    if space.has_condensed_interior:
        u_e_nodal = space.extract_nodal_element_dofs(u_flat)
        f_b = (
            jnp.zeros((space.n_elements, space.n_interior_bubbles * space.n_components), dtype=jnp.float64)
            if interior_body_load is None
            else interior_body_load
        )
        _, r_e_n, _ = _solve_condensed_interior_dofs(
            space,
            physics,
            u_e_nodal,
            params,
            phi_tr,
            dphi_dx_tr,
            f_b,
            state=state,
            geom=geom,
            test_phi=test_phi,
            test_dphi_dx=test_dphi_dx,
        )
        return space.scatter_element_vector(r_e_n)

    u_e_full = space.extract_element_dofs(u_flat)
    r_e_full = _pg_full_element_residual(
        space,
        physics,
        u_e_full,
        params,
        phi_tr,
        dphi_dx_tr,
        state=state,
        geom=geom,
        test_phi=test_phi,
        test_dphi_dx=test_dphi_dx,
    )
    return space.scatter_element_vector(r_e_full)


def assemble_internal_residual(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_flat: jax.Array,
    params: Any,
    *,
    state: Any = None,
    basis_params: Any = None,
    quad_params: Any = None,
    interior_body_load: jax.Array | None = None,
    contributions: Sequence[ElementContribution] = (),
    contrib_params: Sequence[Any] = (),
    contrib_states: Sequence[Any] = (),
) -> jax.Array:
    """Assemble internal weak-form residual vector ``R_int(u, params, state)`` of shape ``(n_dofs,)``."""
    r = _assemble_bulk_internal_residual(
        space,
        physics,
        u_flat,
        params,
        state=state,
        basis_params=basis_params,
        quad_params=quad_params,
        interior_body_load=interior_body_load,
    )
    if contributions:
        cp_tup, cs_tup = _normalize_contrib_args(contributions, contrib_params, contrib_states)
        n_dofs = space.n_dofs
        for c, cp, cst in zip(contributions, cp_tup, cs_tup):
            r = r + c.assemble_residual(u_flat, cp, cst, n_dofs=n_dofs)
    return r


def update_quadrature_state(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_flat: jax.Array,
    state_old: Any,
    params: Any,
    *,
    basis_params: Any = None,
    quad_params: Any = None,
    interior_body_load: jax.Array | None = None,
) -> Any:
    """Advance quadrature-point internal state variables at converged displacement ``u_flat``."""
    if not physics.is_stateful:
        return None

    geom, q_pts, _, _ = space.evaluate_geometry(quad_params=quad_params)
    if not space.is_petrov_galerkin:
        u_nodes = u_flat.reshape(space.n_nodes, space.n_components)
        u_e = u_nodes[space.cells]  # (E, N, U)

        if physics.uses_element_kernel:
            p_eff = physics.default_params() if params is None else params
            st_in = (
                physics.init_state(space.n_elements, geom.x_q.shape[1])
                if state_old is None
                else state_old
            )
            _, st_new = physics.element_residual(u_e, space.cell_coords, p_eff, st_in)
            return st_new

        if isinstance(physics, RegionPhysics):
            p_map = physics._unpack_block_params(params)
            s_map = physics._unpack_block_state(state_old, geom.x_q.shape[1])
            new_state: dict[str | int, Any] = {}
            for b in physics.blocks:
                if not b.physics.is_stateful:
                    new_state[b.key] = None
                    continue
                idx = b.elem_idx_jax
                u_eb = u_e[idx]
                if b.physics.uses_element_kernel:
                    _, st_b = b.physics.element_residual(
                        u_eb, space.cell_coords[idx], p_map[b.key], s_map[b.key]
                    )
                else:
                    phi_b = geom.phi[idx] if geom.phi.ndim == 3 else geom.phi
                    u_qb = _contract_phi_u(phi_b, u_eb)
                    grad_u_qb = jnp.einsum("eqnd,enu->equd", geom.dphi_dx[idx], u_eb)
                    _, _, st_b = b.physics.constitutive_update(
                        u_qb, grad_u_qb, geom.x_q[idx], s_map[b.key], p_map[b.key]
                    )
                new_state[b.key] = st_b
            return new_state

        st_in = (
            physics.init_state(space.n_elements, geom.x_q.shape[1])
            if state_old is None
            else state_old
        )
        u_q = _contract_phi_u(geom.phi, u_e)
        grad_u_q = jnp.einsum("eqnd,enu->equd", geom.dphi_dx, u_e)
        _, _, st_new = physics.constitutive_update(u_q, grad_u_q, geom.x_q, st_in, params)
        return st_new

    # Petrov-Galerkin stateful update
    phi_tr, dphi_dx_tr = space.evaluate_trial_basis(
        basis_params=basis_params, u_flat=u_flat, geom=geom, quad_points=q_pts
    )
    if space.has_condensed_interior:
        u_int = recover_condensed_interior_dofs(
            space,
            physics,
            u_flat,
            params,
            basis_params=basis_params,
            quad_params=quad_params,
            interior_body_load=interior_body_load,
            state=state_old,
        )
        assert u_int is not None
        u_e_full = jnp.concatenate([space.extract_nodal_element_dofs(u_flat), u_int], axis=1)
    else:
        u_e_full = space.extract_element_dofs(u_flat)
    u_q = _contract_phi_u(phi_tr, u_e_full)
    grad_u_q = jnp.einsum("eqnd,enu->equd", dphi_dx_tr, u_e_full)
    st_in = (
        physics.init_state(space.n_elements, geom.x_q.shape[1])
        if state_old is None
        else state_old
    )
    _, _, st_new = physics.constitutive_update(u_q, grad_u_q, geom.x_q, st_in, params)
    return st_new


def assemble_residual(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_flat: jax.Array,
    params: Any,
    body_force: Any = None,
    neumann_load: jax.Array | Sequence[NeumannBC] | None = None,
    *,
    external_load: jax.Array | None = None,
    state: Any = None,
    basis_params: Any = None,
    quad_params: Any = None,
    interior_body_load: jax.Array | None = None,
    contributions: Sequence[ElementContribution] = (),
    contrib_params: Sequence[Any] = (),
    contrib_states: Sequence[Any] = (),
) -> jax.Array:
    """Assemble full weak-form residual ``R(u) = R_int(u) - f_ext`` of shape ``(n_dofs,)``."""
    f_b = (
        assemble_interior_body_load(space, body_force, quad_params=quad_params)
        if (interior_body_load is None and space.has_condensed_interior and body_force is not None)
        else interior_body_load
    )
    r = assemble_internal_residual(
        space,
        physics,
        u_flat,
        params,
        state=state,
        basis_params=basis_params,
        quad_params=quad_params,
        interior_body_load=f_b,
        contributions=contributions,
        contrib_params=contrib_params,
        contrib_states=contrib_states,
    )
    if external_load is not None:
        return r - external_load

    if body_force is not None:
        r = r - assemble_external_load(space, body_force=body_force, quad_params=quad_params)
    if neumann_load is not None:
        if isinstance(neumann_load, (jax.Array, np.ndarray)):
            r = r - jnp.asarray(neumann_load, dtype=jnp.float64)
        else:
            r = r - assemble_external_load(space, neumann_bcs=neumann_load, quad_params=quad_params)
    return r


def assemble_element_stiffness(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_flat: jax.Array | None,
    params: Any,
    *,
    state: Any = None,
    basis_params: Any = None,
    quad_params: Any = None,
    interior_body_load: jax.Array | None = None,
) -> jax.Array:
    """Assemble batched element tangent stiffness matrices of shape ``(E, N_asm * U, N_asm * U)``.

    - For Bubnov-Galerkin spaces: uses the fast analytical-tangent single-einsum path
      whenever ``physics.material_tangent`` (or ``physics.element_stiffness``) is
      implemented, else batched ``vmap(jacfwd)`` (with per-subdomain dispatch on
      :class:`RegionPhysics`).
    - For Petrov-Galerkin spaces: freezes the trial basis at ``u_flat`` (lagged-basis
      formulation for Picard iteration) and contracts fixed test ``V_h`` against frozen
      trial ``U_h``, applying local Schur static condensation when ``condense_interior=True``.
    """
    geom, q_pts, test_phi, test_dphi_dx = space.evaluate_geometry(quad_params=quad_params)
    if space.is_petrov_galerkin:
        u_vec = space.zeros() if u_flat is None else u_flat
        phi_tr, dphi_dx_tr = space.evaluate_trial_basis(
            basis_params=basis_params,
            u_flat=jax.lax.stop_gradient(u_vec) if space.has_solution_dependent_basis else u_vec,
            geom=geom,
            quad_points=q_pts,
        )
        if space.has_condensed_interior:
            u_e_nodal = space.extract_nodal_element_dofs(u_vec)
            f_b = (
                jnp.zeros((space.n_elements, space.n_interior_bubbles * space.n_components), dtype=jnp.float64)
                if interior_body_load is None
                else interior_body_load
            )
            _, _, K_cond = _solve_condensed_interior_dofs(
                space,
                physics,
                u_e_nodal,
                params,
                phi_tr,
                dphi_dx_tr,
                f_b,
                state=state,
                geom=geom,
                test_phi=test_phi,
                test_dphi_dx=test_dphi_dx,
            )
            return K_cond
        u_e_full = space.extract_element_dofs(u_vec)
        return _pg_full_element_stiffness(
            space,
            physics,
            u_e_full,
            params,
            phi_tr,
            dphi_dx_tr,
            state=state,
            geom=geom,
            test_phi=test_phi,
            test_dphi_dx=test_dphi_dx,
        )

    n_elem = space.n_elements
    n_loc = space.element.n_nodes
    u_comp = space.n_components
    n_edofs = n_loc * u_comp

    u_e = (
        None
        if u_flat is None
        else u_flat.reshape(space.n_nodes, u_comp)[space.cells]
    )

    if isinstance(physics, RegionPhysics):
        p_map = physics._unpack_block_params(params)
        s_map = physics._unpack_block_state(state, geom.x_q.shape[1]) if physics.is_stateful else None
        K_e = jnp.zeros((n_elem, n_edofs, n_edofs), dtype=jnp.float64)
        for b in physics.blocks:
            idx = b.elem_idx_jax
            phi_b = geom.phi[idx] if geom.phi.ndim == 3 else geom.phi
            x_eb = space.cell_coords[idx] if b.physics.uses_element_kernel else None
            K_eb = _assemble_block_stiffness(
                b.physics,
                phi_b,
                geom.dphi_dx[idx],
                geom.JxW[idx],
                geom.x_q[idx],
                None if u_e is None else u_e[idx],
                p_map[b.key],
                state_b=None if s_map is None else s_map[b.key],
                x_e_b=x_eb,
            )
            K_e = K_e.at[idx].set(K_eb)
        return K_e

    x_e = space.cell_coords if physics.uses_element_kernel else None
    return _assemble_block_stiffness(
        physics,
        geom.phi,
        geom.dphi_dx,
        geom.JxW,
        geom.x_q,
        u_e,
        params,
        state_b=state,
        x_e_b=x_e,
    )


def assemble_tangent_csr(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_flat: jax.Array | None,
    params: Any,
    *,
    state: Any = None,
    basis_params: Any = None,
    quad_params: Any = None,
    interior_body_load: jax.Array | None = None,
    contributions: Sequence[ElementContribution] = (),
    contrib_params: Sequence[Any] = (),
    contrib_states: Sequence[Any] = (),
    sparsity_pattern: SparsityPattern | None = None,
) -> CSRMatrix:
    """Assemble global tangent matrix (including optional contributions) into a GPU :class:`CSRMatrix`."""
    K_bulk = assemble_element_stiffness(
        space,
        physics,
        u_flat,
        params,
        state=state,
        basis_params=basis_params,
        quad_params=quad_params,
        interior_body_load=interior_body_load,
    )
    if not contributions:
        pat = space.sparsity_pattern if sparsity_pattern is None else sparsity_pattern
        return assemble_csr_data(K_bulk, pat)

    cp_tup, cs_tup = _normalize_contrib_args(contributions, contrib_params, contrib_states)
    contrib_Ks = [
        c.assemble_element_stiffness(u_flat, cp, cst)
        for c, cp, cst in zip(contributions, cp_tup, cs_tup)
    ]
    pat = (
        build_coupled_sparsity_pattern(
            [space._elem_dofs_np, *(c.elem_dofs_np for c in contributions)],
            space.n_dofs,
        )
        if sparsity_pattern is None
        else sparsity_pattern
    )
    all_vals = jnp.concatenate([K_bulk.ravel(), *(K_c.ravel() for K_c in contrib_Ks)])
    return assemble_csr_data(all_vals, pat)


def _apply_constrained_mask_to_nodal_blocks(
    blocks: jax.Array,
    constrained_mask: jax.Array | None,
    *,
    n_dofs_per_node: int = 1,
) -> jax.Array:
    if constrained_mask is None:
        return blocks
    n_nodes, u, _ = blocks.shape
    mask_flat = jnp.asarray(constrained_mask, dtype=jnp.bool_).ravel()
    if mask_flat.shape[0] == n_nodes * u:
        mask_2d = mask_flat.reshape(n_nodes, u)
    elif n_dofs_per_node > 1 and mask_flat.shape[0] >= n_nodes * n_dofs_per_node * u:
        mask_2d = mask_flat[: n_nodes * n_dofs_per_node * u].reshape(
            n_nodes, n_dofs_per_node, u
        )[:, 0, :]
    elif mask_flat.shape[0] > n_nodes * u:
        mask_2d = mask_flat[: n_nodes * u].reshape(n_nodes, u)
    else:
        raise ValueError(
            f"constrained_mask size {mask_flat.shape[0]} incompatible with (V={n_nodes}, U={u})."
        )
    keep = ~(mask_2d[:, :, None] | mask_2d[:, None, :])
    blocks = jnp.where(keep, blocks, jnp.asarray(0.0, dtype=blocks.dtype))
    eye_bool = jnp.eye(u, dtype=jnp.bool_)[None, :, :]
    return jnp.where(
        mask_2d[:, :, None] & eye_bool,
        jnp.asarray(1.0, dtype=blocks.dtype),
        blocks,
    )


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
    diag_e = jnp.moveaxis(jnp.diagonal(K_5d, axis1=1, axis2=3), -1, 1)
    blocks = (
        jnp.zeros((n_nodes, u, u), dtype=K_e.dtype)
        .at[cells]
        .add(diag_e)
    )
    return _apply_constrained_mask_to_nodal_blocks(blocks, constrained_mask)


def _block_material_tangent_nodal_diag(
    physics_b: PhysicsModel,
    phi: jax.Array,
    dphi_dx_b: jax.Array,
    JxW_b: jax.Array,
    x_q_b: jax.Array,
    params_b: Any,
) -> jax.Array | None:
    """Compute ``(E_b, N, U, U)`` node-diagonal blocks directly without allocating ``(E_b, N*U, N*U)``."""
    if physics_b.is_stateful or physics_b.uses_element_kernel:
        return None
    C = physics_b.material_tangent(x_q_b, params_b)
    if C is None:
        return None
    M = physics_b.reaction_tangent(x_q_b, params_b)
    n_loc = int(phi.shape[-1])

    if C.ndim == 4:
        G_diag = jnp.einsum("eqaj,eqal,eq->eajl", dphi_dx_b, dphi_dx_b, JxW_b)
        diag_e = jnp.einsum("eajl,ijkl->eaik", G_diag, C)
    elif C.ndim == 6:
        # Loop over local nodes (N <= 27) so peak temporary tensor is (E_b, Q, D, D)
        # (~144 MiB at 64^3 Hex8) instead of (E_b, N*U, N*U) + (E_b, Q, U, D, N, U) (~3.8 GiB).
        node_slices: list[jax.Array] = []
        for a in range(n_loc):
            da = dphi_dx_b[:, :, a, :]  # (E_b, Q, D)
            w_da_dl = (da[:, :, :, None] * da[:, :, None, :]) * JxW_b[:, :, None, None]
            node_slices.append(jnp.einsum("eqjl,eqijkl->eik", w_da_dl, C))
        diag_e = jnp.stack(node_slices, axis=1)  # (E_b, N, U, U)
    else:
        raise ValueError(
            f"material_tangent must have shape (U, D, U, D) or (E, Q, U, D, U, D), got {C.shape}."
        )

    if M is not None:
        phi_sq = phi * phi
        if M.ndim == 2:
            if phi.ndim == 2:
                m_diag = jnp.einsum("qa,eq->ea", phi_sq, JxW_b)
            else:
                m_diag = jnp.einsum("eqa,eq->ea", phi_sq, JxW_b)
            diag_e = diag_e + m_diag[:, :, None, None] * M[None, None, :, :]
        elif M.ndim == 4:
            if phi.ndim == 2:
                diag_e = diag_e + jnp.einsum("qa,eqik,eq->eaik", phi_sq, M, JxW_b)
            else:
                diag_e = diag_e + jnp.einsum("eqa,eqik,eq->eaik", phi_sq, M, JxW_b)
        else:
            raise ValueError(
                f"reaction_tangent must have shape (U, U) or (E, Q, U, U), got {M.shape}."
            )
    return diag_e


def _accumulate_contrib_nodal_blocks(
    blocks: jax.Array,
    contrib: ElementContribution,
    K_c: jax.Array,
    n_nodes: int,
    u_comp: int,
) -> jax.Array:
    """Accumulate same-node ``U x U`` blocks from ``K_c`` into ``blocks`` of shape ``(V, U, U)``."""
    edofs_np = np.asarray(contrib.elem_dofs_np, dtype=np.int64)
    n_ec, n_edofs_c = edofs_np.shape
    if n_ec == 0 or n_edofs_c == 0:
        return blocks

    max_nodal_dof = n_nodes * u_comp
    # Fast node-interleaved path when every element DOF group is a contiguous U-component node block.
    if n_edofs_c % u_comp == 0 and edofs_np.max() < max_nodal_dof and edofs_np.min() >= 0:
        n_loc_c = n_edofs_c // u_comp
        base_dofs = edofs_np[:, ::u_comp]
        expected = base_dofs[:, :, None] + np.arange(u_comp, dtype=np.int64)[None, None, :]
        if (base_dofs % u_comp == 0).all() and np.array_equal(
            edofs_np.reshape(n_ec, n_loc_c, u_comp), expected
        ):
            nodes_c = jnp.asarray(base_dofs // u_comp, dtype=jnp.int32)
            K_c_5d = K_c.reshape(n_ec, n_loc_c, u_comp, n_loc_c, u_comp)
            diag_c = jnp.moveaxis(jnp.diagonal(K_c_5d, axis1=1, axis2=3), -1, 1)
            return blocks.at[nodes_c].add(diag_c)

    # General fallback for arbitrary element DOF subsets (e.g. translational-only DOFs on 6-DOF beams).
    valid = (edofs_np >= 0) & (edofs_np < max_nodal_dof)
    node_ids = np.where(valid, edofs_np // u_comp, -1)
    comp_ids = np.where(valid, edofs_np % u_comp, 0)
    same_mask = (
        valid[:, :, None]
        & valid[:, None, :]
        & (node_ids[:, :, None] == node_ids[:, None, :])
    )
    e_idx, a_idx, b_idx = np.nonzero(same_mask)
    if e_idx.size == 0:
        return blocks
    tgt_nodes = jnp.asarray(node_ids[e_idx, a_idx], dtype=jnp.int32)
    tgt_r = jnp.asarray(comp_ids[e_idx, a_idx], dtype=jnp.int32)
    tgt_c = jnp.asarray(comp_ids[e_idx, b_idx], dtype=jnp.int32)
    vals = K_c[
        jnp.asarray(e_idx, dtype=jnp.int32),
        jnp.asarray(a_idx, dtype=jnp.int32),
        jnp.asarray(b_idx, dtype=jnp.int32),
    ]
    return blocks.at[tgt_nodes, tgt_r, tgt_c].add(vals)


def assemble_nodal_diagonal_blocks(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_flat: jax.Array | None,
    params: Any,
    *,
    constrained_mask: jax.Array | None = None,
    state: Any = None,
    basis_params: Any = None,
    quad_params: Any = None,
    interior_body_load: jax.Array | None = None,
    contributions: Sequence[ElementContribution] = (),
    contrib_params: Sequence[Any] = (),
    contrib_states: Sequence[Any] = (),
) -> jax.Array:
    """Assemble ``(V, U, U)`` nodal diagonal blocks without materializing ``(E, N*U, N*U)`` when linear/tangent."""
    n_nodes = space.n_nodes
    u_comp = space.n_components
    geom, _, _, _ = space.evaluate_geometry(quad_params=quad_params)

    if space.is_petrov_galerkin:
        K_e = assemble_element_stiffness(
            space,
            physics,
            u_flat,
            params,
            state=state,
            basis_params=basis_params,
            quad_params=quad_params,
            interior_body_load=interior_body_load,
        )
        n_elem = space.n_elements
        n_loc = space.element.n_nodes
        n_dpn = space.n_dofs_per_node
        n_nodal_edofs = n_loc * n_dpn * u_comp
        K_nodal = K_e[:, :n_nodal_edofs, :n_nodal_edofs].reshape(
            n_elem, n_loc, n_dpn, u_comp, n_loc, n_dpn, u_comp
        )
        K_prim = K_nodal[:, :, 0, :, :, 0, :]
        diag_e = jnp.moveaxis(jnp.diagonal(K_prim, axis1=1, axis2=3), -1, 1)
        blocks = (
            jnp.zeros((n_nodes, u_comp, u_comp), dtype=K_e.dtype)
            .at[space.cells]
            .add(diag_e)
        )
    elif isinstance(physics, RegionPhysics):
        p_map = physics._unpack_block_params(params)
        s_map = physics._unpack_block_state(state, geom.x_q.shape[1]) if physics.is_stateful else None
        u_e = None if u_flat is None else u_flat.reshape(n_nodes, u_comp)[space.cells]
        blocks = jnp.zeros((n_nodes, u_comp, u_comp), dtype=jnp.float64)
        for b in physics.blocks:
            idx = b.elem_idx_jax
            phi_b = geom.phi[idx] if geom.phi.ndim == 3 else geom.phi
            diag_eb = _block_material_tangent_nodal_diag(
                b.physics,
                phi_b,
                geom.dphi_dx[idx],
                geom.JxW[idx],
                geom.x_q[idx],
                p_map[b.key],
            )
            if diag_eb is None:
                x_eb = space.cell_coords[idx] if b.physics.uses_element_kernel else None
                K_eb = _assemble_block_stiffness(
                    b.physics,
                    phi_b,
                    geom.dphi_dx[idx],
                    geom.JxW[idx],
                    geom.x_q[idx],
                    None if u_e is None else u_e[idx],
                    p_map[b.key],
                    state_b=None if s_map is None else s_map[b.key],
                    x_e_b=x_eb,
                )
                n_loc = space.element.n_nodes
                K_5d = K_eb.reshape(b.n_elements, n_loc, u_comp, n_loc, u_comp)
                diag_eb = jnp.moveaxis(jnp.diagonal(K_5d, axis1=1, axis2=3), -1, 1)
            blocks = blocks.at[space.cells[idx]].add(diag_eb)
    else:
        diag_e = _block_material_tangent_nodal_diag(
            physics, geom.phi, geom.dphi_dx, geom.JxW, geom.x_q, params
        )
        if diag_e is not None:
            blocks = (
                jnp.zeros((n_nodes, u_comp, u_comp), dtype=diag_e.dtype)
                .at[space.cells]
                .add(diag_e)
            )
        else:
            K_e = assemble_element_stiffness(
                space, physics, u_flat, params, state=state, quad_params=quad_params
            )
            blocks = extract_nodal_diagonal_blocks(
                K_e, space.cells, n_nodes, u_comp, constrained_mask=None
            )

    if contributions:
        cp_tup, cs_tup = _normalize_contrib_args(contributions, contrib_params, contrib_states)
        for c, cp, cst in zip(contributions, cp_tup, cs_tup):
            K_c = c.assemble_element_stiffness(u_flat, cp, cst)
            blocks = _accumulate_contrib_nodal_blocks(blocks, c, K_c, n_nodes, u_comp)

    return _apply_constrained_mask_to_nodal_blocks(
        blocks, constrained_mask, n_dofs_per_node=space.n_dofs_per_node
    )


def make_matrix_free_operator(
    space: FunctionSpace,
    physics: PhysicsModel,
    u_flat: jax.Array | None,
    params: Any,
    constrained_mask: jax.Array | None = None,
    *,
    state: Any = None,
    basis_params: Any = None,
    quad_params: Any = None,
    interior_body_load: jax.Array | None = None,
    contributions: Sequence[ElementContribution] = (),
    contrib_params: Sequence[Any] = (),
    contrib_states: Sequence[Any] = (),
) -> Callable[[jax.Array], jax.Array]:
    """Build a GPU matrix-free tangent operator ``v -> K_bc @ v`` reusing cached geometry."""
    mask = (
        None
        if constrained_mask is None
        else jnp.asarray(constrained_mask, dtype=jnp.bool_)
    )
    cp_tup, cs_tup = _normalize_contrib_args(contributions, contrib_params, contrib_states)
    u_base = space.zeros() if u_flat is None else u_flat

    if space.is_petrov_galerkin:
        K_e = assemble_element_stiffness(
            space,
            physics,
            u_flat,
            params,
            state=state,
            basis_params=basis_params,
            quad_params=quad_params,
            interior_body_load=interior_body_load,
        )
        elem_dofs = space.elem_dofs

        def _bulk_apply(v_free: jax.Array) -> jax.Array:
            v_e = v_free[elem_dofs]  # (E, N_edofs)
            y_e = jnp.einsum("eij,ej->ei", K_e, v_e)
            return jnp.zeros((space.n_dofs,), dtype=v_free.dtype).at[elem_dofs].add(y_e)
    else:
        geom, _, _, _ = space.evaluate_geometry(quad_params=quad_params)
        cells = space.cells
        n_nodes = space.n_nodes
        u_comp = space.n_components

        is_fast_linear = (
            physics.is_linear
            and not physics.is_stateful
            and not physics.uses_element_kernel
            and not isinstance(physics, RegionPhysics)
        )
        C = physics.material_tangent(geom.x_q, params) if is_fast_linear else None
        M = physics.reaction_tangent(geom.x_q, params) if is_fast_linear else None

        if C is not None:
            w_dphi = geom.dphi_dx * geom.JxW[:, :, None, None]

            def _bulk_apply(v_free: jax.Array) -> jax.Array:
                v_e = v_free.reshape(n_nodes, u_comp)[cells]
                grad_v = jnp.einsum("eqnd,enu->equd", geom.dphi_dx, v_e)
                if C.ndim == 4:
                    flux = jnp.einsum("ijkl,eqkl->eqij", C, grad_v)
                else:
                    flux = jnp.einsum("eqijkl,eqkl->eqij", C, grad_v)
                y_e = jnp.einsum("eqnd,equd->enu", w_dphi, flux)
                if M is not None:
                    v_q = _contract_phi_u(geom.phi, v_e)
                    if M.ndim == 2:
                        r_q = jnp.einsum("ik,eqk->eqi", M, v_q)
                    else:
                        r_q = jnp.einsum("eqik,eqk->eqi", M, v_q)
                    y_e = y_e + _contract_test_value_flux(geom.phi, r_q, geom.JxW)
                return (
                    jnp.zeros((n_nodes, u_comp), dtype=v_free.dtype)
                    .at[cells]
                    .add(y_e)
                    .ravel()
                )
        else:
            def _bulk_apply(v_free: jax.Array) -> jax.Array:
                _, y = jax.jvp(
                    lambda u_: _assemble_bulk_internal_residual(
                        space, physics, u_, params, state=state, quad_params=quad_params
                    ),
                    (u_base,),
                    (v_free,),
                )
                return y

    if not contributions:
        raw_apply = _bulk_apply
    else:
        n_dofs = space.n_dofs

        def raw_apply(v_free: jax.Array) -> jax.Array:
            y = _bulk_apply(v_free)
            for c, cp, cst in zip(contributions, cp_tup, cs_tup):
                _, dy_c = jax.jvp(
                    lambda u_, _c=c, _cp=cp, _cst=cst: _c.assemble_residual(
                        u_, _cp, _cst, n_dofs=n_dofs
                    ),
                    (u_base,),
                    (v_free,),
                )
                y = y + dy_c
            return y

    if mask is None:
        return raw_apply

    def _bc_matvec(v: jax.Array) -> jax.Array:
        v_free = jnp.where(mask, jnp.asarray(0.0, dtype=v.dtype), v)
        y = raw_apply(v_free)
        return jnp.where(mask, v, y)

    return _bc_matvec
