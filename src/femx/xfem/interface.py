"""Unfitted bimaterial constitutive wrapper, Hansbo-weighted Nitsche interface contributions,
cut-boundary Dirichlet/Neumann compilation, and ``XFEMProblem``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jetsci.jax_linear import CSRMatrix, solve_direct

from ..fem.assembly import (
    ElementContribution,
    _resolve_neumann_overrides,
    assemble_external_load,
    assemble_interior_body_load,
    assemble_tangent_csr,
)
from ..fem.bcs import (
    CompiledDirichletBC,
    ConstraintSystem,
    DirichletBC,
    MultiPointConstraint,
    NeumannBC,
    PeriodicBC,
    SpatialValue,
    _evaluate_bc_values,
    _evaluate_bc_values_jax,
    _map_facets_to_parent_cells_batched,
    _resolve_neumann_facet_blocks,
    _split_multi_block_neumann_value,
    compile_dirichlet_bcs,
)
from ..fem.geometry import compute_facet_geometry_from_tabulated
from ..fem.sparse import apply_dirichlet_csr
from ..mesh.mesh import FacetBlock
from ..physics.base import DerivedQuantitySpec, PhysicsModel
from ..problem import (
    LoadStepSolutions,
    Problem,
    Solution,
    SolverConfig,
    _UNSET,
    _contains_callable,
    _scale_interior_load,
    _solve_csr_with_prec,
    _zero_reduced_linear_info,
)
from ..reference.elements import get_reference_element
from ..reference.quadrature import make_quadrature
from .cut_quadrature import build_cut_quadrature
from .levelset import CUT, TIP, LevelSetGeometry, classify_elements
from .space import XFEMBatch, XFEMSpace


# ---------------------------------------------------------------------------
# 1. Physics-Agnostic Bimaterial Wrapper
# ---------------------------------------------------------------------------

class BimaterialPhysics(PhysicsModel):
    """Physics-agnostic unfitted bimaterial wrapper dispatching across $\\phi(\\mathbf{x}) = 0$.

    Evaluates ``physics_neg`` where $\\phi(\\mathbf{x}_q) < 0$ and ``physics_pos``
    where $\\phi(\\mathbf{x}_q) \\ge 0$ in a single vectorized masked pass.
    """

    def __init__(
        self,
        physics_neg: PhysicsModel,
        physics_pos: PhysicsModel,
        level_set: LevelSetGeometry,
    ) -> None:
        if not isinstance(physics_neg, PhysicsModel) or not isinstance(physics_pos, PhysicsModel):
            raise TypeError("physics_neg and physics_pos must be PhysicsModel instances.")
        if physics_neg.dim != physics_pos.dim:
            raise ValueError(
                f"physics_neg.dim ({physics_neg.dim}) != physics_pos.dim ({physics_pos.dim})."
            )
        if physics_neg.n_components != physics_pos.n_components:
            raise ValueError(
                f"physics_neg.n_components ({physics_neg.n_components}) != "
                f"physics_pos.n_components ({physics_pos.n_components})."
            )
        if physics_neg.uses_element_kernel or physics_pos.uses_element_kernel:
            raise ValueError("BimaterialPhysics requires quadrature-based PhysicsModel instances.")

        self.physics_neg = physics_neg
        self.physics_pos = physics_pos
        self.level_set = level_set
        self.dim = int(physics_neg.dim)
        self.n_components = int(physics_neg.n_components)
        self.is_linear = bool(physics_neg.is_linear and physics_pos.is_linear)
        self.is_symmetric = bool(physics_neg.is_symmetric and physics_pos.is_symmetric)
        self.is_stateful = bool(physics_neg.is_stateful or physics_pos.is_stateful)

    def default_params(self) -> dict[str, Any]:
        return {
            "neg": self.physics_neg.default_params(),
            "pos": self.physics_pos.default_params(),
        }

    def _unpack_params(self, params: Any) -> tuple[Any, Any]:
        if params is None:
            return self.physics_neg.default_params(), self.physics_pos.default_params()
        if isinstance(params, Mapping) and ("neg" in params or "pos" in params):
            p_neg = params["neg"] if "neg" in params else self.physics_neg.default_params()
            p_pos = params["pos"] if "pos" in params else self.physics_pos.default_params()
            return p_neg, p_pos
        if isinstance(params, tuple) and len(params) == 2:
            return params[0], params[1]
        raise TypeError(
            "BimaterialPhysics params must be None, {'neg': ..., 'pos': ...}, or (p_neg, p_pos)."
        )

    def init_state(self, n_elements: int, n_quad: int) -> dict[str, Any] | None:
        if not self.is_stateful:
            return None
        return {
            "neg": self.physics_neg.init_state(n_elements, n_quad)
            if self.physics_neg.is_stateful
            else None,
            "pos": self.physics_pos.init_state(n_elements, n_quad)
            if self.physics_pos.is_stateful
            else None,
        }

    def _unpack_state(
        self, state: Any, n_elements: int, n_quad: int
    ) -> tuple[Any, Any]:
        if state is None:
            st_n = (
                self.physics_neg.init_state(n_elements, n_quad)
                if self.physics_neg.is_stateful
                else None
            )
            st_p = (
                self.physics_pos.init_state(n_elements, n_quad)
                if self.physics_pos.is_stateful
                else None
            )
            return st_n, st_p
        if isinstance(state, Mapping):
            return state.get("neg"), state.get("pos")
        raise TypeError("BimaterialPhysics state must be None or a mapping {'neg': ..., 'pos': ...}.")

    def sanitize_projected_state(
        self,
        state: Any,
        params: Any = None,
    ) -> Any:
        if state is None or not self.is_stateful:
            return None
        if isinstance(state, tuple):
            return tuple(self.sanitize_projected_state(s_b, params) for s_b in state)
        if isinstance(state, list):
            return [self.sanitize_projected_state(s_b, params) for s_b in state]
        if not isinstance(state, Mapping):
            raise TypeError(
                "BimaterialPhysics state must be None, a mapping {'neg': ..., 'pos': ...}, "
                "or a sequence of per-batch mappings."
            )
        p_neg, p_pos = self._unpack_params(params)
        st_neg = state.get("neg")
        st_pos = state.get("pos")
        fn_neg = getattr(self.physics_neg, "sanitize_projected_state", None)
        fn_pos = getattr(self.physics_pos, "sanitize_projected_state", None)
        clean_neg = (
            (fn_neg(st_neg, p_neg) if fn_neg is not None else st_neg)
            if (self.physics_neg.is_stateful and st_neg is not None)
            else None
        )
        clean_pos = (
            (fn_pos(st_pos, p_pos) if fn_pos is not None else st_pos)
            if (self.physics_pos.is_stateful and st_pos is not None)
            else None
        )
        return {"neg": clean_neg, "pos": clean_pos}

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[jax.Array | None, jax.Array]:
        p_neg, p_pos = self._unpack_params(params)
        vf_neg, gf_neg = self.physics_neg.residual_integrand(u_q, grad_u_q, x_q, p_neg)
        vf_pos, gf_pos = self.physics_pos.residual_integrand(u_q, grad_u_q, x_q, p_pos)

        is_neg = self.level_set.evaluate(x_q) < 0.0  # (E, Q)
        gf = jnp.where(is_neg[:, :, None, None], gf_neg, gf_pos)

        if vf_neg is None and vf_pos is None:
            vf = None
        else:
            z = jnp.zeros_like(u_q)
            vn = z if vf_neg is None else vf_neg
            vp = z if vf_pos is None else vf_pos
            vf = jnp.where(is_neg[:, :, None], vn, vp)
        return vf, gf

    def constitutive_update(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        state_old: Any,
        params: Any,
    ) -> tuple[jax.Array | None, jax.Array, Any]:
        if not self.is_stateful:
            vf, gf = self.residual_integrand(u_q, grad_u_q, x_q, params)
            return vf, gf, state_old

        p_neg, p_pos = self._unpack_params(params)
        n_elem, n_quad = u_q.shape[:2]
        st_neg_old, st_pos_old = self._unpack_state(state_old, n_elem, n_quad)
        vf_neg, gf_neg, st_neg_new = self.physics_neg.constitutive_update(
            u_q, grad_u_q, x_q, st_neg_old, p_neg
        )
        vf_pos, gf_pos, st_pos_new = self.physics_pos.constitutive_update(
            u_q, grad_u_q, x_q, st_pos_old, p_pos
        )
        is_neg = self.level_set.evaluate(x_q) < 0.0
        gf = jnp.where(is_neg[:, :, None, None], gf_neg, gf_pos)
        if vf_neg is None and vf_pos is None:
            vf = None
        else:
            z = jnp.zeros_like(u_q)
            vf = jnp.where(
                is_neg[:, :, None],
                z if vf_neg is None else vf_neg,
                z if vf_pos is None else vf_pos,
            )
        return vf, gf, {"neg": st_neg_new, "pos": st_pos_new}

    def material_tangent(self, x_q: jax.Array, params: Any) -> jax.Array | None:
        if self.is_stateful:
            return None
        p_neg, p_pos = self._unpack_params(params)
        c_neg = self.physics_neg.material_tangent(x_q, p_neg)
        c_pos = self.physics_pos.material_tangent(x_q, p_pos)
        if c_neg is None or c_pos is None:
            return None

        n_elem, n_quad = x_q.shape[:2]
        target_shape = (n_elem, n_quad, self.n_components, self.dim, self.n_components, self.dim)
        cn_6d = jnp.broadcast_to(c_neg[None, None] if c_neg.ndim == 4 else c_neg, target_shape)
        cp_6d = jnp.broadcast_to(c_pos[None, None] if c_pos.ndim == 4 else c_pos, target_shape)
        is_neg = self.level_set.evaluate(x_q) < 0.0
        return jnp.where(is_neg[:, :, None, None, None, None], cn_6d, cp_6d)

    def reaction_tangent(self, x_q: jax.Array, params: Any) -> jax.Array | None:
        if self.is_stateful:
            return None
        p_neg, p_pos = self._unpack_params(params)
        m_neg = self.physics_neg.reaction_tangent(x_q, p_neg)
        m_pos = self.physics_pos.reaction_tangent(x_q, p_pos)
        if m_neg is None and m_pos is None:
            return None
        n_elem, n_quad = x_q.shape[:2]
        target_shape = (n_elem, n_quad, self.n_components, self.n_components)
        z = jnp.zeros(target_shape, dtype=jnp.float64)
        mn_4d = (
            z
            if m_neg is None
            else jnp.broadcast_to(m_neg[None, None] if m_neg.ndim == 2 else m_neg, target_shape)
        )
        mp_4d = (
            z
            if m_pos is None
            else jnp.broadcast_to(m_pos[None, None] if m_pos.ndim == 2 else m_pos, target_shape)
        )
        is_neg = self.level_set.evaluate(x_q) < 0.0
        return jnp.where(is_neg[:, :, None, None], mn_4d, mp_4d)

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        specs_neg = self.physics_neg.derived_quantities()
        specs_pos = self.physics_pos.derived_quantities()
        shared_names = [k for k in specs_neg if k in specs_pos]
        out: dict[str, DerivedQuantitySpec] = {}

        for name in shared_names:
            sn = specs_neg[name]
            sp = specs_pos[name]

            def _make_stateless(spec_n: DerivedQuantitySpec, spec_p: DerivedQuantitySpec):
                def _eval(u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any):
                    pn, pp = self._unpack_params(params)
                    vn = spec_n.evaluate(u_q, grad_u_q, x_q, pn, None)
                    vp = spec_p.evaluate(u_q, grad_u_q, x_q, pp, None)
                    is_neg = self.level_set.evaluate(x_q) < 0.0
                    extra = (1,) * (vn.ndim - 2)
                    return jnp.where(is_neg.reshape(is_neg.shape + extra), vn, vp)

                return _eval

            def _make_stateful(spec_n: DerivedQuantitySpec, spec_p: DerivedQuantitySpec):
                def _eval_st(
                    u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, state: Any, params: Any
                ):
                    pn, pp = self._unpack_params(params)
                    stn, stp = self._unpack_state(state, u_q.shape[0], u_q.shape[1])
                    vn = spec_n.evaluate(u_q, grad_u_q, x_q, pn, stn)
                    vp = spec_p.evaluate(u_q, grad_u_q, x_q, pp, stp)
                    is_neg = self.level_set.evaluate(x_q) < 0.0
                    extra = (1,) * (vn.ndim - 2)
                    return jnp.where(is_neg.reshape(is_neg.shape + extra), vn, vp)

                return _eval_st

            out[name] = DerivedQuantitySpec(
                name=name,
                evaluator=_make_stateless(sn, sp),
                description=sn.description,
                stateful_evaluator=_make_stateful(sn, sp) if self.is_stateful else None,
            )
        return out


# ---------------------------------------------------------------------------
# 2. Shared Interface Helpers (Physics-Agnostic Flux & Hansbo Weights)
# ---------------------------------------------------------------------------

def _split_side_physics_and_params(
    physics: PhysicsModel,
    params: Any,
) -> tuple[PhysicsModel, PhysicsModel, Any, Any]:
    if isinstance(physics, BimaterialPhysics):
        p_neg, p_pos = physics._unpack_params(params)
        return physics.physics_neg, physics.physics_pos, p_neg, p_pos
    p_eff = physics.default_params() if params is None else params
    return physics, physics, p_eff, p_eff


def _normal_stiffness_scale(
    phys_s: PhysicsModel,
    p_s: Any,
    x_if: jax.Array,
    normals: jax.Array,
    valid_mask: jax.Array,
) -> jax.Array:
    """Compute per-element constitutive normal stiffness scale ``(E_c,)`` on $\\Gamma \\cap K_e$."""
    n_elem, n_q, dim = x_if.shape
    u_comp = phys_s.n_components
    C_s = None if phys_s.is_stateful else phys_s.material_tangent(x_if, p_s)
    if C_s is not None:
        if C_s.ndim == 4:
            A_diag = jnp.einsum("ijkl,eqj,eql->eqik", C_s, normals, normals)
        else:
            A_diag = jnp.einsum("eqijkl,eqj,eql->eqik", C_s, normals, normals)
        c_q = jnp.max(jnp.abs(jnp.diagonal(A_diag, axis1=-2, axis2=-1)), axis=-1)
    else:
        # Nonlinear fallback: tangent directional derivative along (e_0 x n) at zero state
        u0 = jnp.zeros((n_elem, n_q, u_comp), dtype=jnp.float64)
        g0 = jnp.zeros((n_elem, n_q, u_comp, dim), dtype=jnp.float64)
        cols: list[jax.Array] = []
        for i in range(u_comp):
            dg = g0.at[:, :, i, :].set(normals)
            _, d_gf = jax.jvp(
                lambda g_: phys_s.residual_integrand(u0, g_, x_if, p_s)[1],
                (g0,),
                (dg,),
            )
            cols.append(jnp.abs(jnp.einsum("eqid,eqd->eq", d_gf[:, :, i : i + 1, :], normals)))
        c_q = jnp.max(jnp.stack(cols, axis=-1), axis=-1)

    c_masked = jnp.where(valid_mask, c_q, 0.0)
    c_el = jnp.max(c_masked, axis=1)
    return jnp.maximum(c_el, 1.0)


def _evaluate_spatial_data_on_interface(
    val_spec: SpatialValue | None,
    x_if: jax.Array,
    n_components: int,
) -> jax.Array:
    """Evaluate interface spatial value ``(E_c, Q_if, U)`` purely in JAX."""
    n_elem, n_q, _ = x_if.shape
    if val_spec is None:
        return jnp.zeros((n_elem, n_q, n_components), dtype=jnp.float64)
    return _evaluate_bc_values_jax(val_spec, x_if, n_components, None)


# ---------------------------------------------------------------------------
# 3. Single-Batch & Multi-Batch Hansbo-Weighted Interface Contributions
# ---------------------------------------------------------------------------

class _SingleBatchInterfaceJumpContribution(ElementContribution):
    """Homogeneous single-batch Hansbo-weighted Nitsche / traction interface contribution."""

    is_stateful: bool = False

    def __init__(
        self,
        space: XFEMSpace,
        batch: XFEMBatch,
        physics: PhysicsModel,
        *,
        jump_value: SpatialValue | None = None,
        flux_jump: SpatialValue | None = None,
        penalty: float = 50.0,
        enforce_jump: bool = True,
        cohesive_fn: Callable[[jax.Array, jax.Array, jax.Array, Any], jax.Array] | None = None,
        physics_params: Any = None,
    ) -> None:
        assert batch.is_cut and batch.cut_quadrature is not None
        self.space = space
        self.batch = batch
        self.physics = physics
        self.jump_value = jump_value
        self.flux_jump = flux_jump
        self.penalty = float(penalty)
        self.enforce_jump = bool(enforce_jump) and (cohesive_fn is None)
        self.cohesive_fn = cohesive_fn
        self._fixed_physics_params = physics_params

        self.is_linear = bool(physics.is_linear and cohesive_fn is None)
        self.is_symmetric = bool(physics.is_symmetric and cohesive_fn is None)

        with jax.ensure_compile_time_eval():
            self._phi_neg, self._dphi_dx_neg = space.evaluate_batch_interface_basis(
                batch, "neg"
            )
            self._phi_pos, self._dphi_dx_pos = space.evaluate_batch_interface_basis(
                batch, "pos"
            )
            cq = batch.cut_quadrature
            self._vol_neg = cq.vol_neg
            self._vol_pos = cq.vol_pos
            vol_tot = jnp.maximum(self._vol_neg + self._vol_pos, 1e-30)
            self._vol_tot = vol_tot
            # Pure geometric Hansbo volume fractions:
            # kappa_geom_neg = |K^-| / |K|, kappa_geom_pos = |K^+| / |K|
            # (Note: complementary flux-load weights are 1 - kappa_geom_neg = |K^+|/|K|, etc.)
            self.hansbo_vol_frac_neg = self._vol_neg / vol_tot
            self.hansbo_vol_frac_pos = self._vol_pos / vol_tot

            area_if = jnp.sum(cq.interface.dsW, axis=1)
            dim_f = float(space.dim)
            p_order = max(1, batch.degree)
            inv_h_geom = jnp.power(vol_tot, -1.0 / dim_f)
            self._inv_h_eff = (p_order * p_order) * jnp.maximum(area_if / vol_tot, inv_h_geom)

    @property
    def elem_dofs_np(self) -> np.ndarray:
        return self.batch.elem_dofs_np

    @property
    def elem_dofs(self) -> jax.Array:
        return self.batch.elem_dofs

    def default_params(self) -> dict[str, Any]:
        p_phys = (
            self.physics.default_params()
            if self._fixed_physics_params is None
            else self._fixed_physics_params
        )
        return {
            "physics": p_phys,
            "penalty": jnp.asarray(self.penalty, dtype=jnp.float64),
        }

    def _unpack_contrib_params(self, params: Any) -> tuple[Any, jax.Array]:
        if params is None:
            d = self.default_params()
            return d["physics"], d["penalty"]
        if isinstance(params, Mapping):
            if "physics" in params:
                pen = jnp.asarray(params.get("penalty", self.penalty), dtype=jnp.float64)
                return params["physics"], pen
            if "penalty" in params:
                d = self.default_params()
                return d["physics"], jnp.asarray(params["penalty"], dtype=jnp.float64)
        return params, jnp.asarray(self.penalty, dtype=jnp.float64)

    def _element_residuals(self, u_e: jax.Array, params: Any) -> jax.Array:
        """Compute per-element interface residual ``(E_c, N_loc, U)``."""
        cq = self.batch.cut_quadrature
        assert cq is not None
        ifq = cq.interface
        x_if = ifq.x_q
        dsW = ifq.dsW
        normals = ifq.normals
        u_comp = self.space.n_components

        p_phys, pen_val = self._unpack_contrib_params(params)

        u_neg = jnp.einsum("eqn,enu->equ", self._phi_neg, u_e)
        u_pos = jnp.einsum("eqn,enu->equ", self._phi_pos, u_e)
        jump_u = u_pos - u_neg
        dphi_jump = self._phi_pos - self._phi_neg  # (E_c, Q_if, N_loc)

        if self.cohesive_fn is not None:
            t_coh = self.cohesive_fn(jump_u, normals, x_if, p_phys)
            return jnp.einsum("eqn,equ,eq->enu", dphi_jump, t_coh, dsW)

        if not self.enforce_jump:
            # Prescribed traction t_crack on both faces of an open crack: +int t_crack . [[v]] dGamma
            t_crack = _evaluate_spatial_data_on_interface(self.flux_jump, x_if, u_comp)
            return jnp.einsum("eqn,equ,eq->enu", dphi_jump, t_crack, dsW)

        phys_neg, phys_pos, p_neg, p_pos = _split_side_physics_and_params(self.physics, p_phys)
        c_neg = _normal_stiffness_scale(phys_neg, p_neg, x_if, normals, ifq.valid_mask)
        c_pos = _normal_stiffness_scale(phys_pos, p_pos, x_if, normals, ifq.valid_mask)

        # Annavarapu-Hansbo volume/stiffness weights: sliver-safe AND high-contrast-safe!
        w_neg = self._vol_neg / c_neg
        w_pos = self._vol_pos / c_pos
        w_sum = jnp.maximum(w_neg + w_pos, 1e-30)
        kap_neg = w_neg / w_sum  # (E_c,)
        kap_pos = w_pos / w_sum  # (E_c,)
        c_bar = self._vol_tot / w_sum  # (E_c,)

        grad_u_neg = jnp.einsum("eqnd,enu->equd", self._dphi_dx_neg, u_e)
        grad_u_pos = jnp.einsum("eqnd,enu->equd", self._dphi_dx_pos, u_e)

        _, gf_neg = phys_neg.residual_integrand(u_neg, grad_u_neg, x_if, p_neg)
        _, gf_pos = phys_pos.residual_integrand(u_pos, grad_u_pos, x_if, p_pos)

        tau_neg = jnp.einsum("equd,eqd->equ", gf_neg, normals)
        tau_pos = jnp.einsum("equd,eqd->equ", gf_pos, normals)
        avg_tau_u = kap_neg[:, None, None] * tau_neg + kap_pos[:, None, None] * tau_pos

        g_J = _evaluate_spatial_data_on_interface(self.jump_value, x_if, u_comp)
        u_mismatch = jump_u - g_J  # (E_c, Q_if, U)

        # 1. Consistency + Penalty: int [[v]] . (<sigma(u) n>_kappa + gamma * c_bar / h * ([[u]] - g_J)) dGamma
        gamma_h = (pen_val * c_bar * self._inv_h_eff)[:, None, None]
        cons_and_pen = avg_tau_u + gamma_h * u_mismatch
        r_e = jnp.einsum("eqn,equ,eq->enu", dphi_jump, cons_and_pen, dsW)

        # 2. Symmetry term: +int <sigma(v) n>_kappa . ([[u]] - g_J) dGamma
        C_neg = None if phys_neg.is_stateful else phys_neg.material_tangent(x_if, p_neg)
        C_pos = None if phys_pos.is_stateful else phys_pos.material_tangent(x_if, p_pos)

        if C_neg is not None and C_pos is not None:
            # tau(v_a,i)[e, q, a, i, k] = sum_{j, l} C[e, q, k, j, i, l] * n_j * dphi_dx[e, q, a, l]
            # Contract with u_mismatch[e, q, k]:
            if C_neg.ndim == 4:
                sym_neg = jnp.einsum(
                    "kjil,eqj,eqal,eqk,eq->eai",
                    C_neg,
                    normals,
                    self._dphi_dx_neg,
                    u_mismatch,
                    dsW * kap_neg[:, None],
                )
            else:
                sym_neg = jnp.einsum(
                    "eqkjil,eqj,eqal,eqk,eq->eai",
                    C_neg,
                    normals,
                    self._dphi_dx_neg,
                    u_mismatch,
                    dsW * kap_neg[:, None],
                )
            if C_pos.ndim == 4:
                sym_pos = jnp.einsum(
                    "kjil,eqj,eqal,eqk,eq->eai",
                    C_pos,
                    normals,
                    self._dphi_dx_pos,
                    u_mismatch,
                    dsW * kap_pos[:, None],
                )
            else:
                sym_pos = jnp.einsum(
                    "eqkjil,eqj,eqal,eqk,eq->eai",
                    C_pos,
                    normals,
                    self._dphi_dx_pos,
                    u_mismatch,
                    dsW * kap_pos[:, None],
                )
            r_e = r_e + sym_neg + sym_pos
        else:
            # General AD directional transpose (exact VJP of <sigma(u) n>_kappa at u_e)
            _, vjp_fn = jax.vjp(
                lambda ue_in: (
                    kap_neg[:, None, None]
                    * jnp.einsum(
                        "equd,eqd->equ",
                        phys_neg.residual_integrand(
                            jnp.einsum("eqn,enu->equ", self._phi_neg, ue_in),
                            jnp.einsum("eqnd,enu->equd", self._dphi_dx_neg, ue_in),
                            x_if,
                            p_neg,
                        )[1],
                        normals,
                    )
                    + kap_pos[:, None, None]
                    * jnp.einsum(
                        "equd,eqd->equ",
                        phys_pos.residual_integrand(
                            jnp.einsum("eqn,enu->equ", self._phi_pos, ue_in),
                            jnp.einsum("eqnd,enu->equd", self._dphi_dx_pos, ue_in),
                            x_if,
                            p_pos,
                        )[1],
                        normals,
                    )
                ),
                u_e,
            )
            (sym_vjp,) = vjp_fn(u_mismatch * dsW[:, :, None])
            r_e = r_e + sym_vjp

        # 3. Optional prescribed flux jump [[sigma n]] = t_Gamma: +int t_Gamma . <v>_{1-kappa} dGamma
        if self.flux_jump is not None:
            t_gam = _evaluate_spatial_data_on_interface(self.flux_jump, x_if, u_comp)
            phi_comp_avg = (
                kap_pos[:, None, None] * self._phi_neg
                + kap_neg[:, None, None] * self._phi_pos
            )
            r_e = r_e + jnp.einsum("eqn,equ,eq->enu", phi_comp_avg, t_gam, dsW)

        return r_e

    def assemble_residual(
        self,
        u_flat: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_dofs: int,
    ) -> jax.Array:
        del state
        if self.batch.n_elements == 0:
            return jnp.zeros((n_dofs,), dtype=jnp.float64)
        u_e = self.space.extract_batch_dofs(self.batch, u_flat)
        r_e = self._element_residuals(u_e, params)
        return (
            jnp.zeros((n_dofs,), dtype=r_e.dtype)
            .at[self.batch.elem_dofs]
            .add(r_e.reshape(self.batch.n_elements, -1))
        )

    def assemble_element_stiffness(
        self,
        u_flat: jax.Array | None,
        params: Any,
        state: Any = None,
    ) -> jax.Array:
        del state
        n_elem = self.batch.n_elements
        n_loc = self.batch.n_assembled_local_shape_functions
        u_comp = self.space.n_components
        n_edofs = n_loc * u_comp
        if n_elem == 0:
            return jnp.zeros((0, n_edofs, n_edofs), dtype=jnp.float64)

        if (not self.enforce_jump) and self.cohesive_fn is None:
            return jnp.zeros((n_elem, n_edofs, n_edofs), dtype=jnp.float64)

        u_e = (
            jnp.zeros((n_elem, n_loc, u_comp), dtype=jnp.float64)
            if u_flat is None
            else self.space.extract_batch_dofs(self.batch, u_flat)
        )

        # Vectorized per-element Jacobian (tiny interface quadrature on cut cells only!)
        p_phys, pen_val = self._unpack_contrib_params(params)
        cq = self.batch.cut_quadrature
        assert cq is not None
        ifq = cq.interface

        if self.is_linear and self.enforce_jump:
            phys_neg, phys_pos, p_neg, p_pos = _split_side_physics_and_params(
                self.physics, p_phys
            )
            C_neg = phys_neg.material_tangent(ifq.x_q, p_neg)
            C_pos = phys_pos.material_tangent(ifq.x_q, p_pos)
            M_neg = phys_neg.reaction_tangent(ifq.x_q, p_neg)
            M_pos = phys_pos.reaction_tangent(ifq.x_q, p_pos)
            if C_neg is not None and C_pos is not None and M_neg is None and M_pos is None:
                c_neg = _normal_stiffness_scale(
                    phys_neg, p_neg, ifq.x_q, ifq.normals, ifq.valid_mask
                )
                c_pos = _normal_stiffness_scale(
                    phys_pos, p_pos, ifq.x_q, ifq.normals, ifq.valid_mask
                )
                w_neg = self._vol_neg / c_neg
                w_pos = self._vol_pos / c_pos
                w_sum = jnp.maximum(w_neg + w_pos, 1e-30)
                kap_neg = w_neg / w_sum
                kap_pos = w_pos / w_sum
                c_bar = self._vol_tot / w_sum

                dphi_jump = self._phi_pos - self._phi_neg  # (E_c, Q, N)
                gamma_w = (pen_val * c_bar * self._inv_h_eff)[:, None] * ifq.dsW  # (E_c, Q)
                P_geom = jnp.einsum("eqa,eqb,eq->eab", dphi_jump, dphi_jump, gamma_w)
                eye_u = jnp.eye(u_comp, dtype=jnp.float64)
                K_pen = jnp.einsum("eab,ik->eaibk", P_geom, eye_u)

                # B_avg[e, q, i, b, k] = <sigma(Phi_b e_k) n>_{kappa, i}
                if C_neg.ndim == 4:
                    B_neg = jnp.einsum(
                        "ijml,eqj,eqbl->eqibm", C_neg, ifq.normals, self._dphi_dx_neg
                    )
                else:
                    B_neg = jnp.einsum(
                        "eqijml,eqj,eqbl->eqibm", C_neg, ifq.normals, self._dphi_dx_neg
                    )
                if C_pos.ndim == 4:
                    B_pos = jnp.einsum(
                        "ijml,eqj,eqbl->eqibm", C_pos, ifq.normals, self._dphi_dx_pos
                    )
                else:
                    B_pos = jnp.einsum(
                        "eqijml,eqj,eqbl->eqibm", C_pos, ifq.normals, self._dphi_dx_pos
                    )
                B_avg = (
                    kap_neg[:, None, None, None, None] * B_neg
                    + kap_pos[:, None, None, None, None] * B_pos
                )
                # Consistency: [[v_a,i]] * B_avg[e, q, i, b, k]
                K_cons = jnp.einsum("eqa,eqibk,eq->eaibk", dphi_jump, B_avg, ifq.dsW)
                K_sym = jnp.swapaxes(jnp.swapaxes(K_cons, 1, 3), 2, 4)
                return (K_pen + K_cons + K_sym).reshape(n_elem, n_edofs, n_edofs)

        # General batched jacfwd across cut elements
        def _single_res(
            ue_flat: jax.Array, idx_e: jax.Array
        ) -> jax.Array:
            # Evaluate via full batch JVP over basis columns? With n_edofs <= ~60, vmap over basis columns of JVP is 100% vectorized!
            del ue_flat, idx_e
            return jnp.zeros((n_edofs,), dtype=jnp.float64)

        del _single_res
        eye_cols = jnp.eye(n_edofs, dtype=jnp.float64)

        def _jvp_col(col_vec: jax.Array) -> jax.Array:
            tang_e = jnp.broadcast_to(col_vec.reshape(1, n_loc, u_comp), (n_elem, n_loc, u_comp))
            _, dr_e = jax.jvp(
                lambda ue_in: self._element_residuals(ue_in, params),
                (u_e,),
                (tang_e,),
            )
            return dr_e.reshape(n_elem, n_edofs)

        # (n_edofs, E_c, n_edofs) -> (E_c, n_edofs, n_edofs)
        K_cols = jax.vmap(_jvp_col)(eye_cols)
        return jnp.moveaxis(K_cols, 0, 2)


class InterfaceJumpContribution(ElementContribution):
    """Hansbo volume-fraction-weighted Nitsche / cohesive jump contribution across $\\Gamma$.

    Enforces:
    - Prescribed primary jump $[\\![u]\\!] = u^+ - u^- = \\mathbf{g}_J$ and flux jump
      $[\\![\\boldsymbol{\\sigma}\\mathbf{n}]\\!] = \\boldsymbol{\\sigma}^+\\mathbf{n} - \\boldsymbol{\\sigma}^-\\mathbf{n} = \\mathbf{t}_\\Gamma$
      (when ``enforce_jump=True``), with conditioning independent of sliver cut volume ratios!
    - Traction-free or prescribed crack-face tractions $\\boldsymbol{\\sigma}^\\pm\\mathbf{n} = \\mathbf{t}_{\\text{crack}}$
      when ``enforce_jump=False``, or nonlinear cohesive traction-separation ``cohesive_fn``.
    """

    is_stateful: bool = False

    def __init__(
        self,
        space: XFEMSpace,
        physics: PhysicsModel,
        *,
        jump_value: SpatialValue | None = None,
        flux_jump: SpatialValue | None = None,
        penalty: float = 50.0,
        enforce_jump: bool = True,
        cohesive_fn: Callable[[jax.Array, jax.Array, jax.Array, Any], jax.Array] | None = None,
        physics_params: Any = None,
    ) -> None:
        if not isinstance(space, XFEMSpace):
            raise TypeError(f"Expected an XFEMSpace, got {type(space).__name__}.")
        self.space = space
        self.physics = physics
        self.jump_value = jump_value
        self.flux_jump = flux_jump
        self.penalty = float(penalty)
        self.enforce_jump = bool(enforce_jump) and (cohesive_fn is None)
        self.cohesive_fn = cohesive_fn

        self._sub_contribs: tuple[_SingleBatchInterfaceJumpContribution, ...] = tuple(
            _SingleBatchInterfaceJumpContribution(
                space,
                b,
                physics,
                jump_value=jump_value,
                flux_jump=flux_jump,
                penalty=penalty,
                enforce_jump=enforce_jump,
                cohesive_fn=cohesive_fn,
                physics_params=physics_params,
            )
            for b in space.cut_batches
            if b.n_elements > 0
        )
        self.is_linear = all(c.is_linear for c in self._sub_contribs)
        self.is_symmetric = all(c.is_symmetric for c in self._sub_contribs)

    def to_batch_contributions(self) -> tuple[ElementContribution, ...]:
        """Expand into one homogeneous ``ElementContribution`` per cut batch."""
        return self._sub_contribs

    @property
    def elem_dofs_np(self) -> np.ndarray:
        if len(self._sub_contribs) == 0:
            return np.empty((0, 0), dtype=np.int32)
        if len(self._sub_contribs) == 1:
            return self._sub_contribs[0].elem_dofs_np
        raise ValueError(
            f"InterfaceJumpContribution spans {len(self._sub_contribs)} heterogeneous cut batches; "
            f"pass it to XFEMProblem or expand via .to_batch_contributions()."
        )

    def default_params(self) -> Any:
        if not self._sub_contribs:
            return None
        return self._sub_contribs[0].default_params()

    def assemble_residual(
        self,
        u_flat: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_dofs: int,
    ) -> jax.Array:
        out = jnp.zeros((n_dofs,), dtype=jnp.float64)
        for sc in self._sub_contribs:
            out = out + sc.assemble_residual(u_flat, params, state, n_dofs=n_dofs)
        return out

    def assemble_element_stiffness(
        self,
        u_flat: jax.Array | None,
        params: Any,
        state: Any = None,
    ) -> jax.Array:
        if len(self._sub_contribs) == 0:
            return jnp.zeros((0, 0, 0), dtype=jnp.float64)
        if len(self._sub_contribs) == 1:
            return self._sub_contribs[0].assemble_element_stiffness(u_flat, params, state)
        raise ValueError(
            "Use XFEMProblem or .to_batch_contributions() for multi-batch cut stiffness."
        )


class _SingleBatchNitscheInterfaceContribution(ElementContribution):
    """Homogeneous single-batch symmetric Nitsche Dirichlet interface BC $u = \\mathbf{g}_\\Gamma$ on $\\Gamma$."""

    is_stateful: bool = False

    def __init__(
        self,
        space: XFEMSpace,
        batch: XFEMBatch,
        physics: PhysicsModel,
        value: SpatialValue = 0.0,
        *,
        penalty: float = 50.0,
        side: Literal["both", "neg", "pos"] = "both",
        physics_params: Any = None,
    ) -> None:
        assert batch.is_cut and batch.cut_quadrature is not None
        if side not in ("both", "neg", "pos"):
            raise ValueError(f"side must be 'both', 'neg', or 'pos', got {side!r}.")
        self.space = space
        self.batch = batch
        self.physics = physics
        self.value = value
        self.penalty = float(penalty)
        self.side: Literal["both", "neg", "pos"] = side
        self._fixed_physics_params = physics_params

        self.is_linear = bool(physics.is_linear)
        self.is_symmetric = bool(physics.is_symmetric)

        with jax.ensure_compile_time_eval():
            self._phi_neg, self._dphi_dx_neg = space.evaluate_batch_interface_basis(
                batch, "neg"
            )
            self._phi_pos, self._dphi_dx_pos = space.evaluate_batch_interface_basis(
                batch, "pos"
            )
            cq = batch.cut_quadrature
            self._vol_neg = cq.vol_neg
            self._vol_pos = cq.vol_pos
            vol_tot = jnp.maximum(self._vol_neg + self._vol_pos, 1e-30)
            self._vol_tot = vol_tot
            area_if = jnp.sum(cq.interface.dsW, axis=1)
            dim_f = float(space.dim)
            p_order = max(1, batch.degree)
            inv_h_geom = jnp.power(vol_tot, -1.0 / dim_f)
            min_subvol = 1e-16 * vol_tot
            # Sub-volume stabilized inverse length per side (scales with true positive
            # sub-volume across 1D/2D/3D slivers while ignoring zero-volume dropped sides)
            self._active_neg = (self._vol_neg > 0.0).astype(jnp.float64)
            self._active_pos = (self._vol_pos > 0.0).astype(jnp.float64)
            self._inv_h_neg = (p_order * p_order) * jnp.maximum(
                jnp.where(
                    self._vol_neg > 0.0,
                    area_if / jnp.maximum(self._vol_neg, min_subvol),
                    0.0,
                ),
                inv_h_geom,
            )
            self._inv_h_pos = (p_order * p_order) * jnp.maximum(
                jnp.where(
                    self._vol_pos > 0.0,
                    area_if / jnp.maximum(self._vol_pos, min_subvol),
                    0.0,
                ),
                inv_h_geom,
            )
            self._kap_neg = self._vol_neg / vol_tot
            self._kap_pos = self._vol_pos / vol_tot

    @property
    def elem_dofs_np(self) -> np.ndarray:
        return self.batch.elem_dofs_np

    @property
    def elem_dofs(self) -> jax.Array:
        return self.batch.elem_dofs

    def default_params(self) -> dict[str, Any]:
        p_phys = (
            self.physics.default_params()
            if self._fixed_physics_params is None
            else self._fixed_physics_params
        )
        return {
            "physics": p_phys,
            "penalty": jnp.asarray(self.penalty, dtype=jnp.float64),
        }

    def _unpack_contrib_params(self, params: Any) -> tuple[Any, jax.Array]:
        if params is None:
            d = self.default_params()
            return d["physics"], d["penalty"]
        if isinstance(params, Mapping):
            if "physics" in params:
                pen = jnp.asarray(params.get("penalty", self.penalty), dtype=jnp.float64)
                return params["physics"], pen
            if "penalty" in params:
                d = self.default_params()
                return d["physics"], jnp.asarray(params["penalty"], dtype=jnp.float64)
        return params, jnp.asarray(self.penalty, dtype=jnp.float64)

    def _element_residuals(self, u_e: jax.Array, params: Any) -> jax.Array:
        cq = self.batch.cut_quadrature
        assert cq is not None
        ifq = cq.interface
        x_if = ifq.x_q
        dsW = ifq.dsW
        normals = ifq.normals
        u_comp = self.space.n_components

        p_phys, pen_val = self._unpack_contrib_params(params)
        phys_neg, phys_pos, p_neg, p_pos = _split_side_physics_and_params(self.physics, p_phys)
        g_val = _evaluate_spatial_data_on_interface(self.value, x_if, u_comp)

        r_e = jnp.zeros_like(u_e)

        if self.side in ("both", "neg"):
            # Outward normal of Omega^- is +n:
            # -int (sigma^- n) . v^- - int (sigma(v^-) n) . (u^- - g) + int (gamma c^- / h^-) (u^- - g) . v^-
            dsW_neg = dsW * self._active_neg[:, None]
            c_neg = _normal_stiffness_scale(phys_neg, p_neg, x_if, normals, ifq.valid_mask)
            u_neg = jnp.einsum("eqn,enu->equ", self._phi_neg, u_e)
            grad_u_neg = jnp.einsum("eqnd,enu->equd", self._dphi_dx_neg, u_e)
            _, gf_neg = phys_neg.residual_integrand(u_neg, grad_u_neg, x_if, p_neg)
            tau_neg = jnp.einsum("equd,eqd->equ", gf_neg, normals)
            err_neg = u_neg - g_val
            pen_neg = (pen_val * c_neg * self._inv_h_neg)[:, None, None]

            r_e = r_e + jnp.einsum(
                "eqn,equ,eq->enu", self._phi_neg, -tau_neg + pen_neg * err_neg, dsW_neg
            )
            C_neg = None if phys_neg.is_stateful else phys_neg.material_tangent(x_if, p_neg)
            if C_neg is not None:
                if C_neg.ndim == 4:
                    sym_n = jnp.einsum(
                        "kjil,eqj,eqal,eqk,eq->eai",
                        C_neg,
                        normals,
                        self._dphi_dx_neg,
                        err_neg,
                        dsW_neg,
                    )
                else:
                    sym_n = jnp.einsum(
                        "eqkjil,eqj,eqal,eqk,eq->eai",
                        C_neg,
                        normals,
                        self._dphi_dx_neg,
                        err_neg,
                        dsW_neg,
                    )
                r_e = r_e - sym_n
            else:
                _, vjp_n = jax.vjp(
                    lambda ue_in: jnp.einsum(
                        "equd,eqd->equ",
                        phys_neg.residual_integrand(
                            jnp.einsum("eqn,enu->equ", self._phi_neg, ue_in),
                            jnp.einsum("eqnd,enu->equd", self._dphi_dx_neg, ue_in),
                            x_if,
                            p_neg,
                        )[1],
                        normals,
                    ),
                    u_e,
                )
                r_e = r_e - vjp_n(err_neg * dsW_neg[:, :, None])[0]

        if self.side in ("both", "pos"):
            # Outward normal of Omega^+ is -n (i.e. sigma^+ n_out = -sigma^+ n):
            # +int (sigma^+ n) . v^+ + int (sigma(v^+) n) . (u^+ - g) + int (gamma c^+ / h^+) (u^+ - g) . v^+
            dsW_pos = dsW * self._active_pos[:, None]
            c_pos = _normal_stiffness_scale(phys_pos, p_pos, x_if, normals, ifq.valid_mask)
            u_pos = jnp.einsum("eqn,enu->equ", self._phi_pos, u_e)
            grad_u_pos = jnp.einsum("eqnd,enu->equd", self._dphi_dx_pos, u_e)
            _, gf_pos = phys_pos.residual_integrand(u_pos, grad_u_pos, x_if, p_pos)
            tau_pos = jnp.einsum("equd,eqd->equ", gf_pos, normals)
            err_pos = u_pos - g_val
            pen_pos = (pen_val * c_pos * self._inv_h_pos)[:, None, None]

            r_e = r_e + jnp.einsum(
                "eqn,equ,eq->enu", self._phi_pos, tau_pos + pen_pos * err_pos, dsW_pos
            )
            C_pos = None if phys_pos.is_stateful else phys_pos.material_tangent(x_if, p_pos)
            if C_pos is not None:
                if C_pos.ndim == 4:
                    sym_p = jnp.einsum(
                        "kjil,eqj,eqal,eqk,eq->eai",
                        C_pos,
                        normals,
                        self._dphi_dx_pos,
                        err_pos,
                        dsW_pos,
                    )
                else:
                    sym_p = jnp.einsum(
                        "eqkjil,eqj,eqal,eqk,eq->eai",
                        C_pos,
                        normals,
                        self._dphi_dx_pos,
                        err_pos,
                        dsW_pos,
                    )
                r_e = r_e + sym_p
            else:
                _, vjp_p = jax.vjp(
                    lambda ue_in: jnp.einsum(
                        "equd,eqd->equ",
                        phys_pos.residual_integrand(
                            jnp.einsum("eqn,enu->equ", self._phi_pos, ue_in),
                            jnp.einsum("eqnd,enu->equd", self._dphi_dx_pos, ue_in),
                            x_if,
                            p_pos,
                        )[1],
                        normals,
                    ),
                    u_e,
                )
                r_e = r_e + vjp_p(err_pos * dsW_pos[:, :, None])[0]

        return r_e

    def assemble_residual(
        self,
        u_flat: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_dofs: int,
    ) -> jax.Array:
        del state
        if self.batch.n_elements == 0:
            return jnp.zeros((n_dofs,), dtype=jnp.float64)
        u_e = self.space.extract_batch_dofs(self.batch, u_flat)
        r_e = self._element_residuals(u_e, params)
        return (
            jnp.zeros((n_dofs,), dtype=r_e.dtype)
            .at[self.batch.elem_dofs]
            .add(r_e.reshape(self.batch.n_elements, -1))
        )

    def assemble_element_stiffness(
        self,
        u_flat: jax.Array | None,
        params: Any,
        state: Any = None,
    ) -> jax.Array:
        del state
        n_elem = self.batch.n_elements
        n_loc = self.batch.n_assembled_local_shape_functions
        u_comp = self.space.n_components
        n_edofs = n_loc * u_comp
        if n_elem == 0:
            return jnp.zeros((0, n_edofs, n_edofs), dtype=jnp.float64)

        u_e = (
            jnp.zeros((n_elem, n_loc, u_comp), dtype=jnp.float64)
            if u_flat is None
            else self.space.extract_batch_dofs(self.batch, u_flat)
        )
        eye_cols = jnp.eye(n_edofs, dtype=jnp.float64)

        def _jvp_col(col_vec: jax.Array) -> jax.Array:
            tang_e = jnp.broadcast_to(col_vec.reshape(1, n_loc, u_comp), (n_elem, n_loc, u_comp))
            _, dr_e = jax.jvp(
                lambda ue_in: self._element_residuals(ue_in, params),
                (u_e,),
                (tang_e,),
            )
            return dr_e.reshape(n_elem, n_edofs)

        K_cols = jax.vmap(_jvp_col)(eye_cols)
        return jnp.moveaxis(K_cols, 0, 2)


class NitscheInterfaceContribution(ElementContribution):
    """Symmetric Nitsche weak enforcement of unfitted Dirichlet data $u = \\mathbf{g}_\\Gamma$ on $\\Gamma$."""

    is_stateful: bool = False

    def __init__(
        self,
        space: XFEMSpace,
        physics: PhysicsModel,
        value: SpatialValue = 0.0,
        *,
        penalty: float = 50.0,
        side: Literal["both", "neg", "pos"] = "both",
        physics_params: Any = None,
    ) -> None:
        if not isinstance(space, XFEMSpace):
            raise TypeError(f"Expected an XFEMSpace, got {type(space).__name__}.")
        self.space = space
        self.physics = physics
        self.value = value
        self.penalty = float(penalty)
        self.side: Literal["both", "neg", "pos"] = side

        self._sub_contribs: tuple[_SingleBatchNitscheInterfaceContribution, ...] = tuple(
            _SingleBatchNitscheInterfaceContribution(
                space,
                b,
                physics,
                value=value,
                penalty=penalty,
                side=side,
                physics_params=physics_params,
            )
            for b in space.cut_batches
            if b.n_elements > 0
        )
        self.is_linear = all(c.is_linear for c in self._sub_contribs)
        self.is_symmetric = all(c.is_symmetric for c in self._sub_contribs)

    def to_batch_contributions(self) -> tuple[ElementContribution, ...]:
        return self._sub_contribs

    @property
    def elem_dofs_np(self) -> np.ndarray:
        if len(self._sub_contribs) == 0:
            return np.empty((0, 0), dtype=np.int32)
        if len(self._sub_contribs) == 1:
            return self._sub_contribs[0].elem_dofs_np
        raise ValueError(
            f"NitscheInterfaceContribution spans {len(self._sub_contribs)} cut batches; "
            f"pass it to XFEMProblem or expand via .to_batch_contributions()."
        )

    def default_params(self) -> Any:
        if not self._sub_contribs:
            return None
        return self._sub_contribs[0].default_params()

    def assemble_residual(
        self,
        u_flat: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_dofs: int,
    ) -> jax.Array:
        out = jnp.zeros((n_dofs,), dtype=jnp.float64)
        for sc in self._sub_contribs:
            out = out + sc.assemble_residual(u_flat, params, state, n_dofs=n_dofs)
        return out

    def assemble_element_stiffness(
        self,
        u_flat: jax.Array | None,
        params: Any,
        state: Any = None,
    ) -> jax.Array:
        if len(self._sub_contribs) == 0:
            return jnp.zeros((0, 0, 0), dtype=jnp.float64)
        if len(self._sub_contribs) == 1:
            return self._sub_contribs[0].assemble_element_stiffness(u_flat, params, state)
        raise ValueError(
            "Use XFEMProblem or .to_batch_contributions() for multi-batch cut stiffness."
        )


# ---------------------------------------------------------------------------
# 4. Cut-Boundary Dirichlet Trace Projection & Enriched Neumann Integration
# ---------------------------------------------------------------------------

def _evaluate_xfem_on_boundary_facet(
    space: XFEMSpace,
    fb: FacetBlock,
    f_idx: int,
    batch_idx: int,
    row_e: int,
    local_facet_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(x_q, dsW, phi_std_q, phi_enr_q)`` for boundary facet ``f_idx`` in ``fb``."""
    batch = space.batches[batch_idx]
    verts_np = np.asarray(space.mesh.vertices, dtype=np.float64)
    assert fb.cell_type is not None

    f_conn = fb.facets[f_idx : f_idx + 1]  # (1, N_f)
    fref = get_reference_element(fb.cell_type, fb.degree)

    # Check if parent element is cut and this boundary facet itself is cut by any active level set
    is_facet_cut = False
    active_ls: LevelSetGeometry | None = None
    if batch.is_cut and space.level_sets:
        f_coords = verts_np[f_conn[0]]
        f_mid_pts = [f_coords.mean(axis=0, keepdims=True)]
        if f_coords.shape[0] >= 2:
            n_fc = f_coords.shape[0]
            edge_mids = 0.5 * (f_coords + np.roll(f_coords, -1, axis=0))
            f_mid_pts.append(edge_mids)
        sample_pts = np.vstack([f_coords, *f_mid_pts])
        for ls_cand in space.level_sets:
            s_phis = ls_cand.evaluate_host(sample_pts).ravel()
            if float(np.min(s_phis)) < -1e-13 and float(np.max(s_phis)) > 1e-13:
                is_facet_cut = True
                active_ls = ls_cand
                break

    # Fast skip: if facet is uncut and all batch enrichments vanish on uncut facets
    # (Heaviside on same-sign facet or Ridge(mode='moes')), phi_enr is identically zero!
    if not is_facet_cut and batch.is_enriched:
        from .enrichment import HeavisideEnrichment, RidgeEnrichment

        all_vanish_uncut = True
        for e_i, _, _ in batch.enrichment_column_specs:
            enr = space.enrichments[e_i]
            if isinstance(enr, RidgeEnrichment) and enr.mode == "moes":
                continue
            if isinstance(enr, HeavisideEnrichment) and enr.level_set is not None:
                f_phis_h = enr.level_set.evaluate_host(verts_np[f_conn[0]]).ravel()
                c_phis_h = enr.level_set.evaluate_host(verts_np[batch.cells_np[row_e]]).ravel()
                # Vanishes on uncut facet iff active enriched nodes on facet share facet sign
                if np.min(f_phis_h) >= 0.0 and np.all(f_phis_h >= 0.0):
                    # Check if any opposite-sign cell node has non-zero N_I on this facet:
                    # Nodes not on this facet have N_I == 0 on this facet!
                    del c_phis_h
                    continue
                if np.max(f_phis_h) < 0.0:
                    del c_phis_h
                    continue
            all_vanish_uncut = False
            break
        if all_vanish_uncut:
            return (
                np.zeros((0, verts_np.shape[1]), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                np.zeros((0, batch.n_std_shape_functions), dtype=np.float64),
                np.zeros((0, 0), dtype=np.float64),
            )

    qdeg_xfem = max(2 * (int(fb.degree) + 2), 6)
    if is_facet_cut and active_ls is not None:
        cq_f = build_cut_quadrature(
            verts_np,
            f_conn,
            fref,
            active_ls,
            quadrature_degree=qdeg_xfem,
            n_subrefinements=space.n_subrefinements,
        )
        eta_q = np.asarray(cq_f.xi_q[0], dtype=np.float64)  # (Q_f, P_f)
        x_q = np.asarray(cq_f.geometry.x_q[0], dtype=np.float64)  # (Q_f, D)
        dsW = np.asarray(cq_f.geometry.JxW[0], dtype=np.float64)  # (Q_f,)
        side_q: jax.Array | None = cq_f.side_sign[0:1]
        phi_f_np, _ = fref.tabulate(eta_q)
    else:
        fquad = make_quadrature(fb.cell_type, qdeg_xfem)
        phi_f_np, dphi_f_np = fref.tabulate(fquad.points)
        with jax.ensure_compile_time_eval():
            fg = compute_facet_geometry_from_tabulated(
                space.vertices,
                jnp.asarray(f_conn, dtype=jnp.int32),
                jnp.asarray(phi_f_np, dtype=jnp.float64),
                jnp.asarray(dphi_f_np, dtype=jnp.float64),
                jnp.asarray(fquad.weights, dtype=jnp.float64),
                int(fref.parametric_dim),
            )
        x_q = np.asarray(fg.x_q[0], dtype=np.float64)
        dsW = np.asarray(fg.dsW[0], dtype=np.float64)
        side_q = None

    # Map facet reference points to parent cell reference points xi_cell: (Q_f, P_cell)
    lnodes = list(batch.element.facet_local_nodes[local_facet_idx])
    cell_verts = batch.cells_np[row_e]
    cell_facet_global = [int(cell_verts[i]) for i in lnodes]
    perm = [cell_facet_global.index(int(v)) for v in f_conn[0]]
    ordered_ref = batch.element.reference_nodes[[lnodes[p] for p in perm]]
    xi_cell = phi_f_np @ ordered_ref  # (Q_f, P_cell)

    phi_std_np, dphi_dxi_np = batch.element.tabulate(xi_cell)
    n_q = xi_cell.shape[0]
    if not batch.is_enriched:
        return x_q, dsW, phi_std_np, np.zeros((n_q, 0), dtype=np.float64)

    cc_one = space.vertices[batch.cells[row_e : row_e + 1]]
    from .cut_quadrature import _compute_geometry_numpy

    dphi_dx_one, _, _, x_q_one, _, inv_J_one = _compute_geometry_numpy(
        verts_np,
        batch.cells_np[row_e : row_e + 1],
        phi_std_np[None, :, :],
        dphi_dxi_np[None, :, :, :],
        np.ones((1, n_q), dtype=np.float64),
        batch.element.parametric_dim,
    )
    phi_one_jax = jnp.asarray(phi_std_np[None, :, :], dtype=jnp.float64)
    dphi_dx_one_jax = jnp.asarray(dphi_dx_one, dtype=jnp.float64)
    x_q_one_jax = jnp.asarray(x_q_one, dtype=jnp.float64)
    inv_J_one_jax = jnp.asarray(inv_J_one, dtype=jnp.float64)

    enr_parts: list[np.ndarray] = []
    for e_i, slots_ei, modes_ei in batch.enrichment_column_specs:
        enr = space.enrichments[e_i]
        side_eff = (
            side_q
            if (side_q is not None and len(space.level_sets) == 1 and enr.level_set is space.level_sets[0])
            else None
        )
        p_ei, _ = enr.evaluate_on_element_batch(
            batch.cell_type,
            batch.degree,
            cc_one,
            jnp.asarray(xi_cell[None, :, :], dtype=jnp.float64),
            x_q_one_jax,
            inv_J_one_jax,
            phi_one_jax,
            dphi_dx_one_jax,
            slots_ei[row_e : row_e + 1],
            modes_ei[row_e : row_e + 1],
            side=side_eff,
            cell_vertex_ids=batch.cells_np[row_e : row_e + 1],
        )
        enr_parts.append(np.asarray(p_ei[0], dtype=np.float64))

    phi_enr_np = np.concatenate(enr_parts, axis=1)
    return x_q, dsW, phi_std_np, phi_enr_np


def _connected_components_symmetric(adj: np.ndarray) -> list[np.ndarray]:
    """Return connected index components of symmetric boolean adjacency ``adj``."""
    n = int(adj.shape[0])
    visited = np.zeros((n,), dtype=bool)
    comps: list[np.ndarray] = []
    for start in range(n):
        if visited[start]:
            continue
        visited[start] = True
        stack = [start]
        comp = [start]
        while stack:
            cur = stack.pop()
            nbrs = np.flatnonzero(adj[cur] & ~visited)
            if nbrs.size > 0:
                visited[nbrs] = True
                nbr_list = nbrs.tolist()
                stack.extend(nbr_list)
                comp.extend(nbr_list)
        comp.sort()
        comps.append(np.asarray(comp, dtype=np.int32))
    return comps


def _compile_xfem_dirichlet_bcs_and_mpcs(
    space: XFEMSpace,
    bcs: Sequence[DirichletBC],
    *,
    trace_tol: float = 1e-24,
    eig_rtol: float = 1e-11,
) -> tuple[CompiledDirichletBC, tuple[MultiPointConstraint, ...]]:
    """Compile Dirichlet BCs and rank-projected boundary trace MPCs on ``space``.

    Full-rank boundary trace blocks (and decoupled 1-DOF pivot rows) are written
    directly into ``CompiledDirichletBC``, while rank-deficient boundary trace
    blocks (such as $p \\ge 2$ ``RidgeEnrichment(mode='abs')`` blending facets whose
    nullspace modes are active in the element interior) emit exact observable
    ``MultiPointConstraint`` equations without corrupting interior-active nullspace DOFs.
    """
    base_compiled = compile_dirichlet_bcs(space, bcs)  # type: ignore[arg-type]
    if space.n_enr_dofs == 0 or space.mesh.topological_dim == 1 or len(bcs) == 0:
        return base_compiled, ()

    assigned = np.asarray(base_compiled.constrained_mask, dtype=bool).copy()
    val_buf = np.asarray(base_compiled.full_values, dtype=np.float64).copy()
    u_comp = space.n_components
    n_enr_recs = len(space.enrichment_records)

    # Track which BC (last wins) constrained each (node, comp) so we evaluate exact g_D(x) on facets
    node_comp_bc_idx = np.full((space.n_nodes, u_comp), -1, dtype=np.int32)
    for bc_i, bc in enumerate(bcs):
        if bc.nodes.size == 0:
            continue
        if bc.component is not None:
            node_comp_bc_idx[bc.nodes, int(bc.component)] = bc_i
        else:
            node_comp_bc_idx[bc.nodes, :] = bc_i

    fblocks = space.mesh.boundary_facet_blocks()
    if not fblocks:
        return base_compiled, ()

    # Cache scalar boundary facet evaluations across vector components 0..U-1
    facet_eval_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    trace_mpcs: list[MultiPointConstraint] = []

    for comp in range(u_comp):
        row_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        col_norm_sq = np.zeros((n_enr_recs,), dtype=np.float64)
        f_measure = np.zeros((n_enr_recs,), dtype=np.float64)

        for fb_idx, fb in enumerate(fblocks):
            if fb.n_facets == 0 or fb.cell_type is None:
                continue
            # Filter to facets where ALL nodes are Dirichlet-constrained on `comp`
            f_bc_ids = node_comp_bc_idx[fb.facets, comp]  # (F, N_f)
            full_dir_mask = np.all(f_bc_ids >= 0, axis=1)
            cand_f = np.flatnonzero(full_dir_mask)
            if cand_f.size == 0:
                continue

            sub_facets = fb.facets[cand_f]
            b_ids, p_cells, l_fidx = _map_facets_to_parent_cells_batched(
                space, sub_facets  # type: ignore[arg-type]
            )
            for pos, f_orig in enumerate(cand_f):
                b_i = int(b_ids[pos])
                row_e = int(p_cells[pos])
                batch = space.batches[b_i]
                if not batch.is_enriched:
                    continue

                # Pick dominant (last-applied) DirichletBC on this facet for exact g_D(x)
                dom_bc_idx = int(np.max(f_bc_ids[f_orig]))
                dom_bc = bcs[dom_bc_idx]

                cache_key = (fb_idx, int(f_orig))
                cached_fe = facet_eval_cache.get(cache_key)
                if cached_fe is None:
                    cached_fe = _evaluate_xfem_on_boundary_facet(
                        space, fb, int(f_orig), b_i, row_e, int(l_fidx[pos])
                    )
                    facet_eval_cache[cache_key] = cached_fe
                x_q, dsW, phi_std_q, phi_enr_q = cached_fe
                if phi_enr_q.shape[1] == 0:
                    continue
                pos_w = dsW > 0.0
                if not np.any(pos_w):
                    continue

                # Evaluate g_D(x_q) for component `comp`
                x_qp = x_q[pos_w]
                if dom_bc.component is not None:
                    g_q = _evaluate_bc_values(dom_bc.value, x_qp, u_comp, dom_bc.component)
                else:
                    g_q = _evaluate_bc_values(dom_bc.value, x_qp, u_comp, None)[:, comp]

                # Subtract standard nodal interpolation sum_a N_a(xi_q) u_std[cell_a, comp]
                cell_nodes = batch.cells_np[row_e]
                u_std_e = val_buf[cell_nodes * u_comp + comp]
                g_rem = g_q - (phi_std_q[pos_w] @ u_std_e)  # (Q_pos,)

                # Map local enrichment columns of (batch, row_e) to EnrichmentRecord indices
                n_std_dofs_e = batch.n_std_shape_functions * u_comp
                enr_dofs_comp = batch.elem_dofs_np[row_e, n_std_dofs_e + comp :: u_comp]
                rec_ids = ((enr_dofs_comp - space.n_std_dofs) // u_comp).astype(np.int32)

                sqrt_w = np.sqrt(dsW[pos_w])
                A_loc = phi_enr_q[pos_w] * sqrt_w[:, None]
                b_loc = g_rem * sqrt_w
                meas_f = float(np.sum(dsW[pos_w]))

                row_blocks.append((rec_ids, A_loc, b_loc))
                np.add.at(col_norm_sq, rec_ids, np.sum(A_loc * A_loc, axis=0))
                f_measure[rec_ids] += meas_f

        active_recs = np.flatnonzero(col_norm_sq > trace_tol * np.maximum(f_measure, 1e-30))
        if active_recs.size > 0:
            n_act = int(active_recs.shape[0])
            act_pos_map = np.full((n_enr_recs,), -1, dtype=np.int32)
            act_pos_map[active_recs] = np.arange(n_act, dtype=np.int32)

            adj = np.zeros((n_act, n_act), dtype=bool)
            np.fill_diagonal(adj, True)
            filtered_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for rec_ids, A_loc, b_loc in row_blocks:
                p_cols = act_pos_map[rec_ids]
                valid_c = p_cols >= 0
                if not np.any(valid_c):
                    continue
                cols_v = p_cols[valid_c]
                A_v = A_loc[:, valid_c]
                nz_c = np.sum(A_v * A_v, axis=0) > 0.0
                if not np.any(nz_c):
                    continue
                cols_nz = cols_v[nz_c]
                A_nz = A_v[:, nz_c]
                adj[np.ix_(cols_nz, cols_nz)] = True
                filtered_blocks.append((cols_nz, A_nz, b_loc))

            comps = _connected_components_symmetric(adj)
            svd_rtol = max(float(eig_rtol), 1e-10)

            for comp_loc in comps:
                m = int(comp_loc.shape[0])
                recs_c = active_recs[comp_loc]
                target_dofs = (space.n_std_dofs + recs_c * u_comp + comp).astype(np.int32)

                local_col_map = np.full((n_act,), -1, dtype=np.int32)
                local_col_map[comp_loc] = np.arange(m, dtype=np.int32)
                c_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                total_rows = 0
                for cols_nz, A_nz, b_loc in filtered_blocks:
                    lc = local_col_map[cols_nz]
                    hit = lc >= 0
                    if np.any(hit):
                        c_blocks.append((lc[hit], A_nz[:, hit], b_loc))
                        total_rows += int(b_loc.shape[0])
                if total_rows == 0:
                    continue

                A_c = np.zeros((total_rows, m), dtype=np.float64)
                b_c = np.zeros((total_rows,), dtype=np.float64)
                r_off = 0
                for lc_h, A_h, b_h in c_blocks:
                    nr = int(b_h.shape[0])
                    A_c[r_off : r_off + nr, lc_h] += A_h
                    b_c[r_off : r_off + nr] = b_h
                    r_off += nr

                d_c = np.sqrt(np.maximum(np.sum(A_c * A_c, axis=0), 1e-30))
                A_eq = A_c / d_c[None, :]
                U_s, s_vals, Vt_s = np.linalg.svd(A_eq, full_matrices=False)
                if s_vals.size == 0 or float(s_vals[0]) <= 1e-14:
                    continue
                keep = s_vals > svd_rtol * float(s_vals[0])
                rank = int(np.sum(keep))
                if rank <= 0:
                    continue

                c_r = (U_s[:, keep].T @ b_c) / s_vals[keep]  # (rank,)
                if rank == m:
                    y_sol = Vt_s[:m, :].T @ c_r
                    a_sol = y_sol / d_c
                    assigned[target_dofs] = True
                    val_buf[target_dofs] = a_sol
                    continue

                # Rank-deficient boundary trace (0 < rank < m): project directly onto
                # unsquared right-singular range Vt_s[keep] via complete-pivoting RREF,
                # leaving the (m - rank) boundary-nullspace DOFs free for the bulk PDE.
                A = Vt_s[keep, :].copy()  # (rank, m)
                rhs = c_r.copy()  # (rank,)
                perm = list(range(m))
                eff_rank = rank
                for r in range(rank):
                    sub = np.abs(A[r:, r:])
                    pr_off, pc_off = divmod(int(np.argmax(sub)), m - r)
                    pr = r + pr_off
                    pc = r + pc_off
                    piv = float(A[pr, pc])
                    if abs(piv) <= 1e-12:
                        eff_rank = r
                        break
                    if pr != r:
                        A[[r, pr]] = A[[pr, r]]
                        rhs[[r, pr]] = rhs[[pr, r]]
                    if pc != r:
                        A[:, [r, pc]] = A[:, [pc, r]]
                        perm[r], perm[pc] = perm[pc], perm[r]
                    A[r] /= piv
                    rhs[r] /= piv
                    for row in range(rank):
                        if row != r and abs(A[row, r]) > 0.0:
                            fac = A[row, r]
                            A[row] -= fac * A[r]
                            rhs[row] -= fac * rhs[r]

                for r in range(eff_rank):
                    piv_pos = perm[r]
                    dep_dof = int(target_dofs[piv_pos])
                    d_piv = float(d_c[piv_pos])
                    off_val = float(rhs[r]) / d_piv
                    ind_pairs: list[tuple[int, float]] = []
                    for j in range(eff_rank, m):
                        free_pos = perm[j]
                        w_j = -float(A[r, j]) * float(d_c[free_pos]) / d_piv
                        if abs(w_j) > 1e-13:
                            ind_pairs.append((int(target_dofs[free_pos]), w_j))
                    if not ind_pairs:
                        assigned[dep_dof] = True
                        val_buf[dep_dof] = off_val
                    else:
                        trace_mpcs.append(
                            MultiPointConstraint(
                                dependent_dof=dep_dof,
                                independent_dofs=tuple(d for d, _ in ind_pairs),
                                weights=tuple(w for _, w in ind_pairs),
                                offset=off_val,
                            )
                        )

    dep_dofs = np.flatnonzero(assigned).astype(np.int32)
    dep_vals = val_buf[dep_dofs]
    compiled = CompiledDirichletBC(
        dep_dofs=jnp.asarray(dep_dofs, dtype=jnp.int32),
        values=jnp.asarray(dep_vals, dtype=jnp.float64),
        constrained_mask=jnp.asarray(assigned, dtype=jnp.bool_),
        full_values=jnp.asarray(val_buf, dtype=jnp.float64),
    )
    return compiled, tuple(trace_mpcs)


def compile_xfem_dirichlet_bcs(
    space: XFEMSpace,
    bcs: Sequence[DirichletBC],
    *,
    trace_tol: float = 1e-24,
) -> CompiledDirichletBC:
    """Compile Dirichlet BCs on an :class:`XFEMSpace`, including $L^2(\\partial \\Omega_D)$
    trace projection for enriched DOFs on cut exterior boundary facets via ``jetsci``."""
    compiled, _ = _compile_xfem_dirichlet_bcs_and_mpcs(
        space, bcs, trace_tol=trace_tol
    )
    return compiled


def _evaluate_xfem_on_boundary_facet_jax(
    space: XFEMSpace,
    fb: FacetBlock,
    f_idx: int,
    batch_idx: int,
    row_e: int,
    local_facet_idx: int,
    verts_jax: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pure-JAX evaluation of ``(x_q, dsW, phi_enr_q)`` on dynamic ``verts_jax``."""
    batch = space.batches[batch_idx]
    verts_np_ref = np.asarray(space.mesh.vertices, dtype=np.float64)
    assert fb.cell_type is not None
    f_conn = fb.facets[f_idx : f_idx + 1]
    fref = get_reference_element(fb.cell_type, fb.degree)
    qdeg_xfem = max(2 * (int(fb.degree) + 2), 6)

    is_facet_cut = False
    active_ls: LevelSetGeometry | None = None
    if batch.is_cut and space.level_sets:
        f_coords = verts_np_ref[f_conn[0]]
        f_mid_pts = [f_coords.mean(axis=0, keepdims=True)]
        if f_coords.shape[0] >= 2:
            edge_mids = 0.5 * (f_coords + np.roll(f_coords, -1, axis=0))
            f_mid_pts.append(edge_mids)
        sample_pts = np.vstack([f_coords, *f_mid_pts])
        for ls_cand in space.level_sets:
            s_phis = ls_cand.evaluate_host(sample_pts).ravel()
            if float(np.min(s_phis)) < -1e-13 and float(np.max(s_phis)) > 1e-13:
                is_facet_cut = True
                active_ls = ls_cand
                break

    if not is_facet_cut and batch.is_enriched:
        from .enrichment import HeavisideEnrichment, RidgeEnrichment

        all_vanish_uncut = True
        for e_i, _, _ in batch.enrichment_column_specs:
            enr = space.enrichments[e_i]
            if isinstance(enr, RidgeEnrichment) and enr.mode == "moes":
                continue
            if isinstance(enr, HeavisideEnrichment) and enr.level_set is not None:
                f_phis_h = enr.level_set.evaluate_host(verts_np_ref[f_conn[0]]).ravel()
                if np.min(f_phis_h) >= 0.0 and np.all(f_phis_h >= 0.0):
                    continue
                if np.max(f_phis_h) < 0.0:
                    continue
            all_vanish_uncut = False
            break
        if all_vanish_uncut:
            return (
                jnp.zeros((0, verts_jax.shape[1]), dtype=jnp.float64),
                jnp.zeros((0,), dtype=jnp.float64),
                jnp.zeros((0, 0), dtype=jnp.float64),
            )

    if is_facet_cut and active_ls is not None:
        with jax.ensure_compile_time_eval():
            cq_f = build_cut_quadrature(
                verts_np_ref,
                f_conn,
                fref,
                active_ls,
                quadrature_degree=qdeg_xfem,
                n_subrefinements=space.n_subrefinements,
            )
            eta_q = np.asarray(cq_f.xi_q[0], dtype=np.float64)
            wts_ref = jnp.asarray(np.asarray(cq_f.weights_ref[0], dtype=np.float64), dtype=jnp.float64)
            side_q: jax.Array | None = cq_f.side_sign[0:1]
            phi_f_np, dphi_f_np = fref.tabulate(eta_q)
            phi_f_j = jnp.asarray(phi_f_np, dtype=jnp.float64)
            dphi_f_j = jnp.asarray(dphi_f_np, dtype=jnp.float64)
        fg = compute_facet_geometry_from_tabulated(
            verts_jax,
            jnp.asarray(f_conn, dtype=jnp.int32),
            phi_f_j,
            dphi_f_j,
            wts_ref,
            int(fref.parametric_dim),
        )
        x_q = fg.x_q[0]
        dsW = fg.dsW[0]
    else:
        with jax.ensure_compile_time_eval():
            fquad = make_quadrature(fb.cell_type, qdeg_xfem)
            phi_f_np, dphi_f_np = fref.tabulate(fquad.points)
            phi_f_j = jnp.asarray(phi_f_np, dtype=jnp.float64)
            dphi_f_j = jnp.asarray(dphi_f_np, dtype=jnp.float64)
            wts_j = jnp.asarray(fquad.weights, dtype=jnp.float64)
        fg = compute_facet_geometry_from_tabulated(
            verts_jax,
            jnp.asarray(f_conn, dtype=jnp.int32),
            phi_f_j,
            dphi_f_j,
            wts_j,
            int(fref.parametric_dim),
        )
        x_q = fg.x_q[0]
        dsW = fg.dsW[0]
        side_q = None

    lnodes = list(batch.element.facet_local_nodes[local_facet_idx])
    cell_verts = batch.cells_np[row_e]
    cell_facet_global = [int(cell_verts[i]) for i in lnodes]
    perm = [cell_facet_global.index(int(v)) for v in f_conn[0]]
    ordered_ref = batch.element.reference_nodes[[lnodes[p] for p in perm]]
    xi_cell = phi_f_np @ ordered_ref
    phi_std_np, dphi_dxi_np = batch.element.tabulate(xi_cell)
    n_q = xi_cell.shape[0]
    if not batch.is_enriched:
        return x_q, dsW, jnp.zeros((n_q, 0), dtype=jnp.float64)

    from ..fem.geometry import compute_element_geometry_from_tabulated

    cc_one = verts_jax[batch.cells[row_e : row_e + 1]]
    with jax.ensure_compile_time_eval():
        phi_one_jax = jnp.asarray(phi_std_np[None, :, :], dtype=jnp.float64)
        dphi_dxi_jax = jnp.asarray(dphi_dxi_np[None, :, :, :], dtype=jnp.float64)
        ones_w = jnp.ones((1, n_q), dtype=jnp.float64)
        xi_cell_jax = jnp.asarray(xi_cell[None, :, :], dtype=jnp.float64)
    geom_one = compute_element_geometry_from_tabulated(
        verts_jax,
        batch.cells[row_e : row_e + 1],
        phi_one_jax,
        dphi_dxi_jax,
        ones_w,
        batch.element.parametric_dim,
    )
    assert geom_one.inv_J is not None

    enr_parts_j: list[jax.Array] = []
    for e_i, slots_ei, modes_ei in batch.enrichment_column_specs:
        enr = space.enrichments[e_i]
        side_eff = (
            side_q
            if (side_q is not None and len(space.level_sets) == 1 and enr.level_set is space.level_sets[0])
            else None
        )
        p_ei, _ = enr.evaluate_on_element_batch(
            batch.cell_type,
            batch.degree,
            cc_one,
            xi_cell_jax,
            geom_one.x_q,
            geom_one.inv_J,
            phi_one_jax,
            geom_one.dphi_dx,
            slots_ei[row_e : row_e + 1],
            modes_ei[row_e : row_e + 1],
            side=side_eff,
            cell_vertex_ids=batch.cells_np[row_e : row_e + 1],
        )
        enr_parts_j.append(p_ei[0])

    return x_q, dsW, jnp.concatenate(enr_parts_j, axis=1)


def integrate_xfem_neumann_bcs(
    space: XFEMSpace,
    neumann_bcs: Sequence[NeumannBC],
    *,
    vertices: jax.Array | None = None,
    neumann_values: Any = None,
) -> jax.Array:
    """Integrate boundary and nodal ``NeumannBC``s onto both standard and enriched DOFs."""
    f_out = assemble_external_load(
        space,  # type: ignore[arg-type]
        neumann_bcs=neumann_bcs,
        vertices=vertices,
        neumann_values=neumann_values,
    )
    if (
        space.n_enr_dofs == 0
        or space.mesh.topological_dim == 1
        or (neumann_values is None and len(neumann_bcs) == 0)
    ):
        return f_out

    direct_load, per_bc_ov = _resolve_neumann_overrides(
        space,  # type: ignore[arg-type]
        neumann_bcs,
        neumann_values,
    )
    if direct_load is not None:
        return f_out

    u_comp = space.n_components
    verts_jax = (
        None if vertices is None else jnp.asarray(vertices, dtype=jnp.float64)
    )

    for bc, ov in zip(neumann_bcs, per_bc_ov):
        if bc.kind != "boundary":
            continue
        fblocks = _resolve_neumann_facet_blocks(space, bc)  # type: ignore[arg-type]
        if not fblocks:
            continue
        eff_val = bc.value if ov is None else ov
        per_block_vals = _split_multi_block_neumann_value(
            eff_val, len(fblocks), u_comp, bc.component
        )
        for fb, val_b in zip(fblocks, per_block_vals):
            if fb.n_facets == 0 or fb.cell_type is None:
                continue
            b_ids, p_cells, l_fidx = _map_facets_to_parent_cells_batched(
                space, fb.facets  # type: ignore[arg-type]
            )
            for f_i in range(fb.n_facets):
                b_idx = int(b_ids[f_i])
                row_e = int(p_cells[f_i])
                batch = space.batches[b_idx]
                if not batch.is_enriched:
                    continue
                if verts_jax is None:
                    x_q_np, dsW_np, _, phi_enr_np = _evaluate_xfem_on_boundary_facet(
                        space, fb, f_i, b_idx, row_e, int(l_fidx[f_i])
                    )
                    if phi_enr_np.shape[1] == 0:
                        continue
                    x_q_j = jnp.asarray(x_q_np, dtype=jnp.float64)
                    dsW_j = jnp.asarray(dsW_np, dtype=jnp.float64)
                    phi_enr_j = jnp.asarray(phi_enr_np, dtype=jnp.float64)
                else:
                    x_q_j, dsW_j, phi_enr_j = _evaluate_xfem_on_boundary_facet_jax(
                        space, fb, f_i, b_idx, row_e, int(l_fidx[f_i]), verts_jax
                    )
                    if phi_enr_j.shape[1] == 0:
                        continue

                if bc.component is not None:
                    vals_c = _evaluate_bc_values_jax(val_b, x_q_j, u_comp, bc.component)
                    t_q = jnp.zeros((x_q_j.shape[0], u_comp), dtype=jnp.float64)
                    t_q = t_q.at[:, int(bc.component)].set(vals_c)
                else:
                    t_q = _evaluate_bc_values_jax(val_b, x_q_j, u_comp, None)

                f_enr_loc = jnp.einsum("qk,qu,q->ku", phi_enr_j, t_q, dsW_j).ravel()
                n_std_edofs = batch.n_std_shape_functions * u_comp
                enr_dofs = jnp.asarray(
                    batch.elem_dofs_np[row_e, n_std_edofs:], dtype=jnp.int32
                )
                f_out = f_out.at[enr_dofs].add(f_enr_loc)

    return f_out


# ---------------------------------------------------------------------------
# 5. XFEMProblem (100% Solver Delegation to Problem / jetsci)
# ---------------------------------------------------------------------------

def _expand_xfem_contributions_with_counts(
    contributions: Sequence[ElementContribution],
) -> tuple[tuple[ElementContribution, ...], tuple[int, ...]]:
    out: list[ElementContribution] = []
    counts: list[int] = []
    for c in contributions:
        if hasattr(c, "to_batch_contributions"):
            subs = tuple(c.to_batch_contributions())  # type: ignore[attr-defined]
            out.extend(subs)
            counts.append(len(subs))
        else:
            out.append(c)
            counts.append(1)
    return tuple(out), tuple(counts)


def _expand_xfem_contributions(
    contributions: Sequence[ElementContribution],
) -> tuple[ElementContribution, ...]:
    expanded, _ = _expand_xfem_contributions_with_counts(contributions)
    return expanded


def _extract_enriched_dirichlet_mpcs(
    space: XFEMSpace,
    compiled_xfem_dir: CompiledDirichletBC,
    *,
    hang_dep_dofs: set[int] | None = None,
) -> tuple[MultiPointConstraint, ...]:
    dep = np.asarray(compiled_xfem_dir.dep_dofs, dtype=np.int32)
    vals = np.asarray(compiled_xfem_dir.values, dtype=np.float64)
    sel = dep >= space.n_std_dofs
    if not np.any(sel):
        return ()
    skip_set = hang_dep_dofs or set()
    return tuple(
        MultiPointConstraint(
            dependent_dof=int(d),
            independent_dofs=(),
            weights=(),
            offset=float(v),
        )
        for d, v in zip(dep[sel], vals[sel])
        if int(d) not in skip_set
    )


class XFEMProblem(Problem):
    """Extended Finite Element boundary-value problem in 1D, 2D, and 3D.

    Subclasses :class:`~femx.problem.Problem` directly so 100% of linear, nonlinear,
    continuation, matrix-free, AMG, and implicit-differentiation solves execute via
    ``jetsci`` while adding cut-boundary trace BCs and multi-batch interface coupling.
    """

    def __init__(
        self,
        space: XFEMSpace,
        physics: PhysicsModel,
        dirichlet_bcs: Sequence[DirichletBC] = (),
        neumann_bcs: Sequence[NeumannBC] = (),
        body_force: Any = None,
        constraints: Sequence[MultiPointConstraint | PeriodicBC] | None = None,
        *,
        contributions: Sequence[ElementContribution] = (),
        initializer: Any = None,
        enforce_hanging_constraints: bool = True,
    ) -> None:
        if not isinstance(space, XFEMSpace):
            raise TypeError(f"XFEMProblem requires an XFEMSpace, got {type(space).__name__}.")

        self._raw_contributions: tuple[ElementContribution, ...] = tuple(contributions)
        expanded_contribs, self._raw_contrib_counts = _expand_xfem_contributions_with_counts(
            self._raw_contributions
        )
        self._trace_mpcs: tuple[MultiPointConstraint, ...] = ()
        super().__init__(
            space=space,  # type: ignore[arg-type]
            physics=physics,
            dirichlet_bcs=dirichlet_bcs,
            neumann_bcs=neumann_bcs,
            body_force=body_force,
            constraints=constraints,
            contributions=expanded_contribs,
            initializer=initializer,
            enforce_hanging_constraints=enforce_hanging_constraints,
        )
        self._apply_xfem_bcs_and_loads(constraints)

    def _is_coupled_interface_contrib(self, c: ElementContribution) -> bool:
        return (
            isinstance(
                c,
                (
                    _SingleBatchInterfaceJumpContribution,
                    _SingleBatchNitscheInterfaceContribution,
                ),
            )
            and c._fixed_physics_params is None
            and c.physics is self.physics
        )

    def _bind_runtime_physics_to_contrib_params(
        self,
        p: Any,
        cp: tuple[Any, ...],
    ) -> tuple[Any, ...]:
        if not cp:
            return cp
        out: list[Any] = []
        changed = False
        for cp_i in cp:
            if isinstance(cp_i, Mapping) and "_inherit_problem_physics" in cp_i:
                out.append({"physics": p, "penalty": cp_i["penalty"]})
                changed = True
            else:
                out.append(cp_i)
        return tuple(out) if changed else cp

    def _resolve_contrib_params(
        self, contrib_params: Sequence[Any] | None
    ) -> tuple[Any, ...]:
        n_c = len(self.contributions)
        if n_c == 0:
            if contrib_params is not None and len(contrib_params) != 0:
                raise ValueError(
                    f"Problem has 0 contributions, but got {len(contrib_params)} contrib_params."
                )
            return ()

        if contrib_params is None:
            resolved_raw: list[Any] = [None] * n_c
        elif len(contrib_params) == n_c:
            resolved_raw = list(contrib_params)
        elif len(contrib_params) == len(self._raw_contributions):
            resolved_raw = []
            for p_raw, cnt in zip(contrib_params, self._raw_contrib_counts):
                resolved_raw.extend([p_raw] * cnt)
        else:
            raise ValueError(
                f"Expected {n_c} contrib_params entries, got {len(contrib_params)}."
            )

        out: list[Any] = []
        for c, p_i in zip(self.contributions, resolved_raw):
            if self._is_coupled_interface_contrib(c):
                assert isinstance(
                    c,
                    (
                        _SingleBatchInterfaceJumpContribution,
                        _SingleBatchNitscheInterfaceContribution,
                    ),
                )
                if p_i is None:
                    out.append(
                        {
                            "_inherit_problem_physics": None,
                            "penalty": jnp.asarray(c.penalty, dtype=jnp.float64),
                        }
                    )
                elif isinstance(p_i, Mapping) and "physics" not in p_i and "penalty" in p_i:
                    out.append(
                        {
                            "_inherit_problem_physics": None,
                            "penalty": jnp.asarray(p_i["penalty"], dtype=jnp.float64),
                        }
                    )
                else:
                    out.append(p_i)
            else:
                out.append(c.default_params() if p_i is None else p_i)
        return tuple(out)

    def _resolve_contrib_states(
        self, contrib_states: Sequence[Any] | None
    ) -> tuple[Any, ...]:
        n_c = len(self.contributions)
        n_raw = len(self._raw_contributions)
        if contrib_states is None:
            return self.init_contrib_states()

        if n_c == 0:
            if len(contrib_states) == 0:
                return ()
            if len(contrib_states) == n_raw and all(
                s_r is None or (isinstance(s_r, (tuple, list)) and len(s_r) == 0)
                for s_r in contrib_states
            ):
                return ()
            raise ValueError(
                f"Problem has 0 active contributions, but got {len(contrib_states)} contrib_states."
            )

        def _unpack_raw_sequence(seq: Sequence[Any]) -> list[Any]:
            flat: list[Any] = []
            for raw_c, cnt, s_raw in zip(
                self._raw_contributions, self._raw_contrib_counts, seq
            ):
                if cnt == 0:
                    if s_raw is not None and not (
                        isinstance(s_raw, (tuple, list)) and len(s_raw) == 0
                    ):
                        raise ValueError(
                            f"Expected None or empty tuple for 0-batch contribution "
                            f"{type(raw_c).__name__}, got {type(s_raw).__name__}."
                        )
                    continue
                if hasattr(raw_c, "to_batch_contributions"):
                    if s_raw is None:
                        flat.extend([None] * cnt)
                    elif isinstance(s_raw, (tuple, list)) and len(s_raw) == cnt:
                        flat.extend(s_raw)
                    else:
                        raise ValueError(
                            f"Expected None or {cnt}-tuple state for multi-batch "
                            f"{type(raw_c).__name__}, got {type(s_raw).__name__}."
                        )
                else:
                    flat.append(s_raw)
            return flat

        if len(contrib_states) == n_c and len(contrib_states) != n_raw:
            resolved_flat = list(contrib_states)
        elif len(contrib_states) == n_raw and len(contrib_states) != n_c:
            resolved_flat = _unpack_raw_sequence(contrib_states)
        elif len(contrib_states) == n_c:
            # n_c == n_raw (every raw contribution has count 1): distinguish a raw 1-tuple
            # wrapper (e.g. [(batch_state,)]) from an already-flat sequence ([batch_state]).
            resolved_flat = []
            for raw_c, sc, s_item in zip(
                self._raw_contributions, self.contributions, contrib_states
            ):
                if (
                    hasattr(raw_c, "to_batch_contributions")
                    and isinstance(s_item, (tuple, list))
                    and len(s_item) == 1
                ):
                    proto = sc.init_state() if sc.is_stateful else None
                    if not isinstance(proto, (tuple, list)) or isinstance(
                        s_item[0], (tuple, list)
                    ):
                        resolved_flat.append(s_item[0])
                        continue
                resolved_flat.append(s_item)
        else:
            raise ValueError(
                f"Expected {n_c} (expanded) or {n_raw} (raw) contrib_states entries, "
                f"got {len(contrib_states)}."
            )

        return tuple(
            (c.init_state() if (c.is_stateful and s is None) else s)
            for c, s in zip(self.contributions, resolved_flat)
        )

    def _eval_linear_contrib_zero_residual(
        self, cp: tuple[Any, ...]
    ) -> jax.Array:
        """Return ``sum_c r_c(u=0, cp_c)`` for inhomogeneous linear contributions."""
        if not self.contributions:
            return self.space.zeros()
        u_zero = self.space.zeros()
        r0 = self.space.zeros()
        n_dofs = self.space.n_dofs
        for c, cp_i in zip(self.contributions, cp):
            r0 = r0 + c.assemble_residual(u_zero, cp_i, None, n_dofs=n_dofs)
        return r0

    def _apply_xfem_bcs_and_loads(
        self,
        raw_user_constraints: Sequence[MultiPointConstraint | PeriodicBC] | None,
    ) -> None:
        assert isinstance(self.space, XFEMSpace)
        self._dirichlet, self._trace_mpcs = _compile_xfem_dirichlet_bcs_and_mpcs(
            self.space, self.dirichlet_bcs
        )
        self._has_nonzero_dirichlet = (
            self._dirichlet.n_constrained > 0
            and bool(jnp.any(self._dirichlet.values != 0.0))
        )

        # Include enriched Neumann boundary contributions on cut facets (without baking -r_c(0))
        self._neumann_load = integrate_xfem_neumann_bcs(self.space, self.neumann_bcs)
        body_only = (
            assemble_external_load(self.space, body_force=self.body_force)  # type: ignore[arg-type]
            if self.body_force is not None
            else self.space.zeros()
        )
        self._external_load = body_only + self._neumann_load

        if self.constraints or self._trace_mpcs:
            hang_mpcs = (
                tuple(self.space.hanging_constraints)
                if self.enforce_hanging_constraints
                else ()
            )
            hang_set = set(hang_mpcs)
            user_only = (
                ()
                if raw_user_constraints is None
                else tuple(
                    c
                    for c in raw_user_constraints
                    if not (isinstance(c, MultiPointConstraint) and c in hang_set)
                )
            )
            hang_dep_dofs = (
                set(
                    int(d)
                    for d in ConstraintSystem.from_bcs(
                        self.space,  # type: ignore[arg-type]
                        (),
                        (),
                        hanging_constraints=hang_mpcs,
                    ).dependent_dofs
                )
                if hang_mpcs
                else set()
            )
            enr_dir_mpcs = _extract_enriched_dirichlet_mpcs(
                self.space, self._dirichlet, hang_dep_dofs=hang_dep_dofs
            )
            self._constraint_system = ConstraintSystem.from_bcs(
                self.space,  # type: ignore[arg-type]
                self.dirichlet_bcs,
                (*enr_dir_mpcs, *self._trace_mpcs, *user_only),
                hanging_constraints=hang_mpcs,
            )
        else:
            self._constraint_system = None

    def _compute_loads(
        self,
        quad_params: Any,
        *,
        load_scale: float | jax.Array = 1.0,
        use_default_quad: bool = True,
        vertices: jax.Array | None = None,
        neumann_values: Any = None,
        base_external_load: jax.Array | None = None,
        base_interior_body_load: jax.Array | tuple[jax.Array, ...] | None = None,
        base_neumann_load: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array | tuple[jax.Array, ...]]:
        assert isinstance(self.space, XFEMSpace)
        if vertices is None and neumann_values is None:
            return super()._compute_loads(
                quad_params,
                load_scale=load_scale,
                use_default_quad=use_default_quad,
                vertices=None,
                neumann_values=None,
                base_external_load=base_external_load,
                base_interior_body_load=base_interior_body_load,
                base_neumann_load=base_neumann_load,
            )

        scale_arr = jnp.asarray(load_scale, dtype=jnp.float64)
        dyn_quad = (
            (not use_default_quad)
            and (quad_params is not None)
            and self.space.has_learned_quadrature
        )
        qp_eff = quad_params if dyn_quad else None
        body_part = (
            assemble_external_load(
                self.space,  # type: ignore[arg-type]
                body_force=self.body_force,
                quad_params=qp_eff,
                vertices=vertices,
            )
            if self.body_force is not None
            else self.space.zeros()
        )
        neu_part = integrate_xfem_neumann_bcs(
            self.space,
            self.neumann_bcs,
            vertices=vertices,
            neumann_values=neumann_values,
        )
        f_b = assemble_interior_body_load(
            self.space,  # type: ignore[arg-type]
            body_force=self.body_force,
            quad_params=qp_eff,
            vertices=vertices,
        )
        return (body_part + neu_part) * scale_arr, _scale_interior_load(f_b, scale_arr)

    def assemble_system(
        self,
        params: Any = None,
        u: jax.Array | None = None,
        *,
        state: Any = None,
        basis_params: Any = None,
        quad_params: Any = None,
        contrib_params: Sequence[Any] | None = None,
        contrib_states: Sequence[Any] | None = None,
        vertices: jax.Array | None = None,
        dirichlet_values: Any = None,
        neumann_values: Any = None,
    ) -> tuple[Any, jax.Array]:
        p = self.physics.default_params() if params is None else params
        cp_bound = self._bind_runtime_physics_to_contrib_params(
            p, self._resolve_contrib_params(contrib_params)
        )
        K, rhs = super().assemble_system(
            params=p,
            u=u,
            state=state,
            basis_params=basis_params,
            quad_params=quad_params,
            contrib_params=cp_bound,
            contrib_states=contrib_states,
            vertices=vertices,
            dirichlet_values=dirichlet_values,
            neumann_values=neumann_values,
        )
        if (
            self.effective_is_linear
            and not self.effective_is_stateful
            and self.contributions
            and not self.space.has_condensed_interior
        ):
            r0 = self._eval_linear_contrib_zero_residual(cp_bound)
            cs = self._constraint_system
            if cs is not None:
                rhs = rhs - cs.restrict_residual(r0)
            else:
                rhs = jnp.where(self._dirichlet.constrained_mask, rhs, rhs - r0)
        return K, rhs

    def _solve_core(
        self,
        cfg: SolverConfig,
        p: Any,
        bp: Any,
        qp: Any,
        cp: tuple[Any, ...],
        st_in: Any,
        cst_in: tuple[Any, ...],
        u0_in: jax.Array | None,
        scale_arr: jax.Array,
        vertices: jax.Array | None,
        dirichlet_values: Any,
        neumann_values: Any,
        *,
        use_default_quad: bool,
        reuse_operator: bool,
        traced_choice: bool,
        recover_interior: bool = True,
        base_external_load: jax.Array | None = None,
        base_interior_body_load: jax.Array | tuple[jax.Array, ...] | None = None,
        base_neumann_load: jax.Array | None = None,
        base_dirichlet_values: jax.Array | None = None,
        base_dirichlet_mask: jax.Array | None = None,
    ) -> Solution:
        cp_bound = self._bind_runtime_physics_to_contrib_params(p, cp)
        return super()._solve_core(
            cfg,
            p,
            bp,
            qp,
            cp_bound,
            st_in,
            cst_in,
            u0_in,
            scale_arr,
            vertices,
            dirichlet_values,
            neumann_values,
            use_default_quad=use_default_quad,
            reuse_operator=reuse_operator,
            traced_choice=traced_choice,
            recover_interior=recover_interior,
            base_external_load=base_external_load,
            base_interior_body_load=base_interior_body_load,
            base_neumann_load=base_neumann_load,
            base_dirichlet_values=base_dirichlet_values,
            base_dirichlet_mask=base_dirichlet_mask,
        )

    def _solve_load_steps_scan_core(
        self,
        cfg: SolverConfig,
        scales: jax.Array,
        p: Any,
        bp: Any,
        qp: Any,
        cp: tuple[Any, ...],
        *args: Any,
        **kwargs: Any,
    ) -> LoadStepSolutions:
        cp_bound = self._bind_runtime_physics_to_contrib_params(p, cp)
        return super()._solve_load_steps_scan_core(
            cfg, scales, p, bp, qp, cp_bound, *args, **kwargs
        )

    @staticmethod
    def _equilibrate_csr_jacobi(
        K_mat: CSRMatrix,
        b_vec: jax.Array,
        rows: jax.Array,
        diag_idx: jax.Array,
        x0_vec: jax.Array | None,
    ) -> tuple[CSRMatrix, jax.Array, jax.Array, jax.Array | None]:
        """Symmetric $D^{-1/2} K D^{-1/2}$ Jacobi equilibration preserving exact IFT derivatives."""
        diag_abs = jnp.abs(jax.lax.stop_gradient(K_mat.data[diag_idx]))
        inv_sqrt_d = jnp.reciprocal(jnp.sqrt(jnp.where(diag_abs > 1e-30, diag_abs, 1.0)))
        scaled_data = K_mat.data * inv_sqrt_d[rows] * inv_sqrt_d[K_mat.indices]
        ell_data = None
        if K_mat.ell_data is not None and K_mat.ell_indices is not None:
            safe_cols = jnp.maximum(K_mat.ell_indices, 0)
            ell_data = K_mat.ell_data * inv_sqrt_d[None, :] * inv_sqrt_d[safe_cols]
        K_eq = CSRMatrix(
            data=scaled_data,
            indices=K_mat.indices,
            indptr=K_mat.indptr,
            shape=K_mat.shape,
            ell_data=ell_data,
            ell_indices=K_mat.ell_indices,
        )
        b_eq = b_vec * inv_sqrt_d
        x0_eq = None if x0_vec is None else (x0_vec / inv_sqrt_d)
        return K_eq, b_eq, inv_sqrt_d, x0_eq

    def _solve_linear_standard_core(
        self,
        cfg: SolverConfig,
        p: Any,
        bp: Any,
        qp: Any,
        cp: tuple[Any, ...],
        ext_load: jax.Array,
        f_b: jax.Array | tuple[jax.Array, ...],
        g_full: jax.Array,
        mask: jax.Array,
        x0: jax.Array | None,
        vertices: jax.Array | None,
        *,
        reuse_operator: bool,
        traced_choice: bool,
        skip_dirichlet_lift: bool = False,
    ) -> tuple[jax.Array, Any]:
        cp_bound = self._bind_runtime_physics_to_contrib_params(p, cp)
        if self.contributions and not self.space.has_condensed_interior:
            if cfg.operator == "csr" or skip_dirichlet_lift:
                ext_load = ext_load - self._eval_linear_contrib_zero_residual(cp_bound)

        if cfg.operator == "csr" and not self.space.has_condensed_interior:
            from jetsci.jax_linear import build_jax_preconditioner, resolve_solver_choices

            lin_cfg = cfg.to_linear_config()
            block_size = self.space.node_block_size
            sym = self.effective_is_symmetric
            method, prec_name = resolve_solver_choices(
                n_dofs=self.space.n_dofs,
                config=lin_cfg,
                is_csr=True,
                symmetric=sym,
                block_size=block_size,
                has_diag=True,
                has_nodal_blocks=(block_size > 1 and not self.space.is_petrov_galerkin),
                reuse_operator=reuse_operator,
                traced=traced_choice,
            )
            if method != "direct" and prec_name == "jacobi":
                pattern = self.sparsity_pattern
                K_raw = assemble_tangent_csr(
                    self.space,
                    self.physics,
                    None,
                    p,
                    basis_params=bp,
                    quad_params=qp,
                    interior_body_load=f_b,
                    contributions=self.contributions,
                    contrib_params=cp_bound,
                    sparsity_pattern=pattern,
                    vertices=vertices,
                )
                K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
                rhs_free = ext_load if skip_dirichlet_lift else (ext_load - K_raw.matvec(g_full))
                b_lift = jnp.where(mask, 0.0, rhs_free)
                x0_lift = None if x0 is None else jnp.where(mask, 0.0, x0 - g_full)
                K_eq, b_eq, inv_sd, x0_eq = self._equilibrate_csr_jacobi(
                    K_bc, b_lift, pattern.rows, pattern.diag_idx, x0_lift
                )
                prec_eq = build_jax_preconditioner(
                    "jacobi",
                    K_eq,
                    block_size=block_size,
                    diag_idx=pattern.diag_idx,
                    rows=pattern.rows,
                    constrained_mask=mask,
                )
                y_eq, info = _solve_csr_with_prec(
                    K_eq, b_eq, prec_eq, method, "jacobi", lin_cfg, x0=x0_eq
                )
                du = y_eq * inv_sd
                return jnp.where(mask, g_full, du), info

        return super()._solve_linear_standard_core(
            cfg,
            p,
            bp,
            qp,
            cp_bound,
            ext_load,
            f_b,
            g_full,
            mask,
            x0,
            vertices,
            reuse_operator=reuse_operator,
            traced_choice=traced_choice,
            skip_dirichlet_lift=skip_dirichlet_lift,
        )

    def _solve_linear_constrained_core(
        self,
        cfg: SolverConfig,
        p: Any,
        bp: Any,
        qp: Any,
        cp: tuple[Any, ...],
        ext_load: jax.Array,
        f_b: jax.Array | tuple[jax.Array, ...],
        g_eff: jax.Array,
        x0: jax.Array | None,
        vertices: jax.Array | None,
        *,
        reuse_operator: bool,
        traced_choice: bool,
        skip_dirichlet_lift: bool = False,
    ) -> tuple[jax.Array, Any]:
        cp_bound = self._bind_runtime_physics_to_contrib_params(p, cp)
        if (
            self.contributions
            and cfg.operator == "csr"
            and not self.space.has_condensed_interior
        ):
            ext_load = ext_load - self._eval_linear_contrib_zero_residual(cp_bound)

        cs = self._constraint_system
        if (
            cs is not None
            and cs.n_reduced > 0
            and cfg.operator == "csr"
            and not self.space.has_condensed_interior
        ):
            from jetsci.jax_linear import build_jax_preconditioner, resolve_solver_choices

            lin_cfg = cfg.to_linear_config()
            sym = self.effective_is_symmetric
            method_r, prec_r = resolve_solver_choices(
                n_dofs=cs.n_reduced,
                config=lin_cfg,
                is_csr=True,
                symmetric=sym,
                block_size=1,
                has_diag=True,
                has_nodal_blocks=False,
                reuse_operator=reuse_operator,
                traced=traced_choice,
            )
            if method_r != "direct" and prec_r == "jacobi":
                pattern = self.sparsity_pattern
                plan = self._get_constraint_reduction_plan()
                K_raw = assemble_tangent_csr(
                    self.space,
                    self.physics,
                    None,
                    p,
                    basis_params=bp,
                    quad_params=qp,
                    interior_body_load=f_b,
                    contributions=self.contributions,
                    contrib_params=cp_bound,
                    sparsity_pattern=pattern,
                    vertices=vertices,
                )
                K_red = cs.reduce_matrix_csr_jax(K_raw, plan)
                b_red = cs.restrict_residual(ext_load - K_raw.matvec(g_eff))
                x0_red = None if x0 is None else cs.reduce_initial_guess(x0)
                K_eq, b_eq, inv_sd, x0_eq = self._equilibrate_csr_jacobi(
                    K_red, b_red, plan.red_pattern.rows, plan.red_pattern.diag_idx, x0_red
                )
                prec_eq = build_jax_preconditioner(
                    "jacobi",
                    K_eq,
                    block_size=1,
                    diag_idx=plan.red_pattern.diag_idx,
                    rows=plan.red_pattern.rows,
                )
                y_eq, info = _solve_csr_with_prec(
                    K_eq, b_eq, prec_eq, method_r, "jacobi", lin_cfg, x0=x0_eq
                )
                return cs.prolongate(y_eq * inv_sd, g=g_eff), info

        return super()._solve_linear_constrained_core(
            cfg,
            p,
            bp,
            qp,
            cp_bound,
            ext_load,
            f_b,
            g_eff,
            x0,
            vertices,
            reuse_operator=reuse_operator,
            traced_choice=traced_choice,
            skip_dirichlet_lift=skip_dirichlet_lift,
        )

    def _solve_linear_cached_operator_eager(
        self,
        cfg: SolverConfig,
        p: Any,
        bp: Any,
        qp: Any,
        cp: tuple[Any, ...],
        u0_eff: jax.Array | None,
        scale_arr: jax.Array,
        *,
        use_default_quad: bool,
    ) -> Solution:
        cp_bound = self._bind_runtime_physics_to_contrib_params(p, cp)
        if not self.contributions:
            return super()._solve_linear_cached_operator_eager(
                cfg,
                p,
                bp,
                qp,
                cp_bound,
                u0_eff,
                scale_arr,
                use_default_quad=use_default_quad,
            )

        from jetsci.jax_linear import build_jax_preconditioner, resolve_solver_choices

        lin_cfg = cfg.to_linear_config()
        sym = self.effective_is_symmetric
        ext_load, f_b = self._compute_loads(
            qp, load_scale=scale_arr, use_default_quad=use_default_quad
        )
        r0 = self._eval_linear_contrib_zero_residual(cp_bound)
        cs = self._constraint_system
        has_x0 = u0_eff is not None
        x0_arr = jnp.asarray(u0_eff, dtype=jnp.float64) if has_x0 else self._empty_x0

        if cs is not None:
            if cs.n_reduced == 0:
                u_sol, info = cs.g, _zero_reduced_linear_info()
            else:
                method_r, prec_r = resolve_solver_choices(
                    n_dofs=cs.n_reduced,
                    config=lin_cfg,
                    is_csr=True,
                    symmetric=sym,
                    block_size=1,
                    has_diag=True,
                    has_nodal_blocks=False,
                    reuse_operator=True,
                    traced=False,
                )
                op_key = ("constrained_csr", method_r, prec_r)
                cached = self._operator_cache.get(op_key)
                if cached is not None:
                    K_raw, K_red, prec = cached
                else:
                    pattern = self.sparsity_pattern
                    plan = self._get_constraint_reduction_plan()
                    K_raw = assemble_tangent_csr(
                        self.space,
                        self.physics,
                        None,
                        p,
                        basis_params=bp,
                        quad_params=qp,
                        interior_body_load=f_b,
                        contributions=self.contributions,
                        contrib_params=cp_bound,
                        sparsity_pattern=pattern,
                    )
                    K_red = cs.reduce_matrix_csr_jax(K_raw, plan)
                    if method_r == "direct":
                        prec = None
                    elif prec_r == "amg":
                        prec = self._get_amg_hierarchy(constrained=True).build_amg(K_red)
                    else:
                        prec = build_jax_preconditioner(
                            prec_r,
                            K_red,
                            block_size=1,
                            diag_idx=plan.red_pattern.diag_idx,
                            rows=plan.red_pattern.rows,
                        )
                    self._operator_cache[op_key] = (K_raw, K_red, prec)

                rhs_base = ext_load - r0 - K_raw.matvec(cs.g)
                b_red = cs.restrict_residual(rhs_base)
                x0_red = None if not has_x0 else cs.reduce_initial_guess(x0_arr)
                if method_r == "direct":
                    u_red, info = solve_direct(K_red, b_red, symmetric=sym)
                else:
                    u_red, info = _solve_csr_with_prec(
                        K_red, b_red, prec, method_r, prec_r, lin_cfg, x0=x0_red
                    )
                u_sol = cs.prolongate(u_red)
        else:
            mask = self._dirichlet.constrained_mask
            g_full = self._dirichlet.full_values
            block_size = self.space.node_block_size
            method, prec_name = resolve_solver_choices(
                n_dofs=self.space.n_dofs,
                config=lin_cfg,
                is_csr=True,
                symmetric=sym,
                block_size=block_size,
                has_diag=True,
                has_nodal_blocks=(block_size > 1 and not self.space.is_petrov_galerkin),
                reuse_operator=True,
                traced=False,
            )
            op_key = ("std_csr", method, prec_name)
            cached = self._operator_cache.get(op_key)
            if cached is not None:
                K_raw, K_bc, prec = cached
            else:
                pattern = self.sparsity_pattern
                K_raw = assemble_tangent_csr(
                    self.space,
                    self.physics,
                    None,
                    p,
                    basis_params=bp,
                    quad_params=qp,
                    interior_body_load=f_b,
                    contributions=self.contributions,
                    contrib_params=cp_bound,
                    sparsity_pattern=pattern,
                )
                K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
                if method == "direct":
                    prec = None
                elif prec_name == "amg":
                    prec = self._get_amg_hierarchy(constrained=False).build_amg(
                        K_bc, constrained_mask=mask
                    )
                else:
                    prec = build_jax_preconditioner(
                        prec_name,
                        K_bc,
                        block_size=block_size,
                        diag_idx=pattern.diag_idx,
                        rows=pattern.rows,
                        constrained_mask=mask,
                    )
                self._operator_cache[op_key] = (K_raw, K_bc, prec)

            rhs_free = (
                ext_load - r0 - K_raw.matvec(g_full)
                if self._dirichlet.n_constrained > 0
                else ext_load - r0
            )
            b_lift = jnp.where(mask, 0.0, rhs_free)
            x0_l = jnp.where(mask, 0.0, x0_arr - g_full) if has_x0 else None
            if method == "direct":
                du, info = solve_direct(K_bc, b_lift, symmetric=sym)
            else:
                du, info = _solve_csr_with_prec(
                    K_bc, b_lift, prec, method, prec_name, lin_cfg, x0=x0_l
                )
            u_sol = jnp.where(mask, g_full, du)

        return Solution(
            u_flat=u_sol,
            space=self.space,
            physics=self.physics,
            params=p,
            residual_norm=jnp.asarray(info.residual_norm, dtype=jnp.float64),
            solver_info=info,
            state=None,
            basis_params=bp,
            quad_params=qp,
            u_interior=None,
            contrib_params=cp_bound,
            contrib_states=tuple(None for _ in self.contributions),
            vertices=None,
        )

    def solve(
        self,
        solver: SolverConfig | None = None,
        *,
        params: Any = None,
        basis_params: Any = None,
        quad_params: Any = None,
        contrib_params: Sequence[Any] | None = None,
        u0: jax.Array | None = None,
        initializer: Any = None,
        reuse_operator: bool = False,
        load_scale: float | jax.Array = 1.0,
        state: Any = None,
        contrib_states: Sequence[Any] | None = None,
        validate_basis: bool = True,
        validate_quadrature: bool = True,
        vertices: jax.Array | None = None,
        dirichlet_values: Any = None,
        neumann_values: Any = None,
    ) -> Solution:
        assert isinstance(self.space, XFEMSpace)
        neu_eff = neumann_values
        if _contains_callable(neu_eff):
            verts_arg = None if vertices is None else jnp.asarray(vertices, dtype=jnp.float64)
            neu_eff = integrate_xfem_neumann_bcs(
                self.space,
                self.neumann_bcs,
                vertices=verts_arg,
                neumann_values=neu_eff,
            )
        return super().solve(
            solver,
            params=params,
            basis_params=basis_params,
            quad_params=quad_params,
            contrib_params=contrib_params,
            u0=u0,
            initializer=initializer,
            reuse_operator=reuse_operator,
            load_scale=load_scale,
            state=state,
            contrib_states=contrib_states,
            validate_basis=validate_basis,
            validate_quadrature=validate_quadrature,
            vertices=vertices,
            dirichlet_values=dirichlet_values,
            neumann_values=neu_eff,
        )

    def solve_load_steps(
        self,
        load_scales: Sequence[float] | np.ndarray | jax.Array,
        solver: SolverConfig | None = None,
        *,
        params: Any = None,
        basis_params: Any = None,
        quad_params: Any = None,
        contrib_params: Sequence[Any] | None = None,
        state: Any = None,
        contrib_states: Sequence[Any] | None = None,
        u0: jax.Array | None = None,
        initializer: Any = None,
        vertices: jax.Array | None = None,
        dirichlet_values: Any = None,
        neumann_values: Any = None,
    ) -> LoadStepSolutions:
        assert isinstance(self.space, XFEMSpace)
        neu_eff = neumann_values
        if _contains_callable(neu_eff):
            verts_arg = None if vertices is None else jnp.asarray(vertices, dtype=jnp.float64)
            neu_eff = integrate_xfem_neumann_bcs(
                self.space,
                self.neumann_bcs,
                vertices=verts_arg,
                neumann_values=neu_eff,
            )
        return super().solve_load_steps(
            load_scales,
            solver,
            params=params,
            basis_params=basis_params,
            quad_params=quad_params,
            contrib_params=contrib_params,
            state=state,
            contrib_states=contrib_states,
            u0=u0,
            initializer=initializer,
            vertices=vertices,
            dirichlet_values=dirichlet_values,
            neumann_values=neu_eff,
        )

    def update_bcs(
        self,
        dirichlet_bcs: Sequence[DirichletBC] | None = None,
        neumann_bcs: Sequence[NeumannBC] | None = None,
        *,
        body_force: Any = _UNSET,
        constraints: Sequence[MultiPointConstraint | PeriodicBC] | None = None,
    ) -> None:
        super().update_bcs(
            dirichlet_bcs=dirichlet_bcs,
            neumann_bcs=neumann_bcs,
            body_force=body_force,
            constraints=constraints,
        )
        self._apply_xfem_bcs_and_loads(
            self.constraints if constraints is None else constraints
        )
        self._constraint_reduction_plan = None
        self._amg_hierarchy_cache.clear()
        self._jit_cache.clear()
        self._operator_cache.clear()
