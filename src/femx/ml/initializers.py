"""Pure-JAX machine-learned solver initializers and linear-PDE / analytical mock wrappers.

Provides:
- :class:`SolverInitializer`: abstract base class producing kinematically admissible
  initial displacement/field guesses ``u0`` projected onto ``problem.compiled_dirichlet``
  or ``problem.constraint_system``.
- :class:`MLSolverInitializer`: coordinate-, BC-, and load-conditioned pure-JAX neural
  initializer with ``MLSolverInitializer.mlp(...)`` constructor and physics-informed /
  supervised ``train_step(...)`` differentiating ``predict_u0`` directly through
  potential-energy, initial-residual ``||R(u0)||_2^2``, or supervised ``||u0 - u_ref||_2^2``
  objectives wrt ``init_params``.
- :class:`MockMLSolverInitializer`:
  - ``from_linear_surrogate(linear_physics, solver=None)``: delegates 100% to
    ``Problem(problem.space, linear_physics, ...).solve(...)`` via ``jetsci``
  - ``from_analytical(fn, default_init_params=None)``: wraps an analytical field
    interpolated onto ``problem.space`` and projected onto BCs/constraints.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
import inspect
from typing import Any, Callable, Literal
import weakref

import jax
import jax.numpy as jnp
import numpy as np

from ..fem.assembly import assemble_residual
from ..fem.space import FunctionSpace
from ..physics.base import PhysicsModel
from ..physics.elasticity import Hyperelasticity, _det_and_inv_T
from ..physics.heterogeneous import HeterogeneousPhysics
from ..physics.regions import RegionPhysics
from ..problem import Problem, SolverConfig
from .constitutive import MLConstitutiveModel


def _callable_arity(fn: Callable[..., Any]) -> tuple[int, int, bool]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return (1, 3, True)
    min_pos = 0
    max_pos = 0
    has_varargs = False
    for p in sig.parameters.values():
        if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            max_pos += 1
            if p.default is inspect.Parameter.empty:
                min_pos += 1
        elif p.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True
    return min_pos, max_pos, has_varargs


def _has_tracers(pytree: Any) -> bool:
    return any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(pytree))


def _coerce_raw_prediction_to_dofs(space: FunctionSpace, raw: jax.Array) -> jax.Array:
    """Map raw predictor output ``(n_dofs,)``, ``(V, U)``, or ``(V,)`` onto ``(space.n_dofs,)``."""
    arr = jnp.asarray(raw, dtype=jnp.float64)
    if arr.shape == (space.n_dofs,):
        return arr

    n_nodes = space.n_nodes
    u_comp = space.n_components
    if u_comp == 1 and arr.shape == (n_nodes,):
        vals_2d = arr[:, None]
    elif arr.shape == (n_nodes, u_comp):
        vals_2d = arr
    else:
        raise ValueError(
            f"Initializer prediction has shape {arr.shape}; expected ({space.n_dofs},) "
            f"or nodal ({n_nodes}, {u_comp})."
        )

    if space.n_dofs == n_nodes * u_comp:
        return vals_2d.ravel()

    out = space.zeros()
    prim_dofs = jnp.asarray(
        space.dof_index(np.arange(n_nodes, dtype=np.int32), component=None, enrichment=0),
        dtype=jnp.int32,
    )
    return out.at[prim_dofs].set(vals_2d.ravel())


def _quadrature_fields_for_u(
    problem: Problem,
    u_flat: jax.Array,
) -> list[tuple[Any, jax.Array, jax.Array]]:
    """Evaluate ``(geom_b, u_q_b, grad_u_q_b)`` at quadrature points for each batch in ``space``."""
    space = problem.space
    results: list[tuple[Any, jax.Array, jax.Array]] = []
    if not space.is_petrov_galerkin:
        u_nodes = u_flat.reshape(space.n_nodes, space.n_components)
        for batch in space.batches:
            geom = batch.geometry
            u_e = u_nodes[batch.cells]
            u_q = (
                jnp.einsum("qn,enu->equ", geom.phi, u_e)
                if geom.phi.ndim == 2
                else jnp.einsum("eqn,enu->equ", geom.phi, u_e)
            )
            grad_u_q = jnp.einsum("eqnd,enu->equd", geom.dphi_dx, u_e)
            results.append((geom, u_q, grad_u_q))
        return results

    for batch in space.batches:
        geom = batch.geometry
        bp = (
            batch.trial_basis.default_params()
            if batch.trial_basis is not None
            else None
        )
        phi_tr, dphi_dx_tr = space.evaluate_batch_trial_basis(
            batch, basis_params=bp, u_flat=u_flat
        )
        if batch.has_condensed_interior:
            u_e_nodal = space.extract_batch_nodal_dofs(batch, u_flat)
            zeros_b = jnp.zeros(
                (batch.n_elements, batch.n_interior_bubbles, space.n_components),
                dtype=jnp.float64,
            )
            u_e_full = jnp.concatenate([u_e_nodal, zeros_b], axis=1)
        else:
            u_e_full = space.extract_batch_dofs(batch, u_flat)

        u_q = (
            jnp.einsum("qn,enu->equ", phi_tr, u_e_full)
            if phi_tr.ndim == 2
            else jnp.einsum("eqn,enu->equ", phi_tr, u_e_full)
        )
        grad_u_q = jnp.einsum("eqnd,enu->equd", dphi_dx_tr, u_e_full)
        results.append((geom, u_q, grad_u_q))
    return results


def _hyperelastic_energy_density(
    hyper_phys: Hyperelasticity,
    grad_u_q: jax.Array,
    x_q: jax.Array,
    params: Any,
) -> jax.Array:
    """Exact stored strain-energy density ``W(F)`` matching :class:`Hyperelasticity`."""
    lam, mu = hyper_phys._lame(x_q, params)
    eye = jnp.eye(hyper_phys.dim, dtype=jnp.float64)
    F = eye + grad_u_q
    if hyper_phys.model == "neo_hookean":
        J, _ = _det_and_inv_T(F)
        valid = J > 0.0
        safe_J = jnp.where(valid, J, 1.0)
        log_J = jnp.log(safe_J)
        I1 = jnp.sum(F * F, axis=(-2, -1))
        w = 0.5 * mu * (I1 - float(hyper_phys.dim)) - mu * log_J + 0.5 * lam * (log_J * log_J)
        return jnp.where(valid, w, jnp.nan)

    E_gl = 0.5 * (jnp.einsum("eqki,eqkj->eqij", F, F) - eye)
    tr_E = jnp.trace(E_gl, axis1=-2, axis2=-1)
    return 0.5 * lam * (tr_E * tr_E) + mu * jnp.sum(E_gl * E_gl, axis=(-2, -1))


def _evaluate_single_physics_energy_density(
    phys: PhysicsModel,
    u_q: jax.Array,
    grad_u_q: jax.Array,
    x_q: jax.Array,
    p: Any,
    st_b: Any,
) -> jax.Array:
    """Evaluate quadrature-point energy density ``psi(u, grad u)`` for a single physics model."""
    if isinstance(phys, MLConstitutiveModel) and phys._mode == "potential":
        return phys.evaluate_energy_density(grad_u_q, x_q, p)
    if isinstance(phys, Hyperelasticity):
        return _hyperelastic_energy_density(phys, grad_u_q, x_q, p)
    if isinstance(phys, HeterogeneousPhysics) and isinstance(
        phys.base_physics, Hyperelasticity
    ):
        base_p, _, _ = phys._resolve_base_params_and_spatial_flags(x_q, p)
        return _hyperelastic_energy_density(phys.base_physics, grad_u_q, x_q, base_p)
    if (
        phys.is_linear
        and phys.is_symmetric
        and not phys.is_stateful
        and not phys.uses_element_kernel
    ):
        val_f, grad_f = phys.residual_integrand(u_q, grad_u_q, x_q, p)
        psi_q = 0.5 * jnp.sum(grad_f * grad_u_q, axis=(-2, -1))
        if val_f is not None:
            psi_q = psi_q + 0.5 * jnp.sum(val_f * u_q, axis=-1)
        return psi_q
    if "strain_energy_density" in phys.derived_quantities() and not phys.is_stateful:
        return phys.derived_quantities()["strain_energy_density"].evaluate(
            u_q, grad_u_q, x_q, p, st_b
        )
    raise ValueError(
        f"Automatic potential-energy objective is not available for non-potential physics "
        f"{type(phys).__name__}; pass an explicit energy_fn or use objective='residual'."
    )


def _evaluate_potential_energy(
    problem: Problem,
    u_flat: jax.Array,
    params: Any,
    ext_load: jax.Array,
    state: Any = None,
) -> jax.Array:
    """Compute total potential energy ``Pi(u) = int_Omega psi(u, grad u) dOmega - f_ext . u``."""
    phys = problem.physics
    p = phys.default_params() if params is None else params
    batch_fields = _quadrature_fields_for_u(problem, u_flat)

    internal_energy = jnp.asarray(0.0, dtype=jnp.float64)
    if isinstance(phys, RegionPhysics):
        p_map = phys._unpack_block_params(p)
        for b_idx, (geom, u_q, grad_u_q) in enumerate(batch_fields):
            n_quad = int(geom.JxW.shape[1])
            for rb, loc_np, loc_jax in phys.blocks_for_batch(b_idx):
                st_rb = phys._unpack_batch_block_state(
                    state,
                    problem.space,
                    b_idx,
                    rb,
                    int(loc_np.shape[0]),
                    n_quad,
                )
                psi_rb = _evaluate_single_physics_energy_density(
                    rb.physics,
                    u_q[loc_jax],
                    grad_u_q[loc_jax],
                    geom.x_q[loc_jax],
                    p_map[rb.key],
                    st_rb,
                )
                internal_energy = internal_energy + jnp.sum(psi_rb * geom.JxW[loc_jax])
    else:
        for b_idx, (geom, u_q, grad_u_q) in enumerate(batch_fields):
            st_b = (
                state[b_idx]
                if (problem.space.is_mixed and isinstance(state, (tuple, list)))
                else state
            )
            psi_q = _evaluate_single_physics_energy_density(
                phys, u_q, grad_u_q, geom.x_q, p, st_b
            )
            internal_energy = internal_energy + jnp.sum(psi_q * geom.JxW)

    return internal_energy - jnp.dot(ext_load, u_flat)


class SolverInitializer(ABC):
    """Abstract base class for kinematically admissible solver initial-guess predictors."""

    @staticmethod
    def project_admissible(problem: Problem, u_raw: jax.Array) -> jax.Array:
        """Project ``u_raw`` onto ``problem.compiled_dirichlet`` or ``problem.constraint_system``."""
        u_arr = jnp.asarray(u_raw, dtype=jnp.float64)
        if problem.constraint_system is not None:
            cs = problem.constraint_system
            return cs.prolongate(cs.reduce_initial_guess(u_arr))
        cd = problem.compiled_dirichlet
        return jnp.where(cd.constrained_mask, cd.full_values, u_arr)

    def default_params(self) -> Any:
        """Return default trainable parameters for this initializer (or ``None``)."""
        return None

    @abstractmethod
    def predict_u0(
        self,
        problem: Problem,
        params: Any = None,
        *,
        load_scale: float = 1.0,
        state: Any = None,
        init_params: Any = None,
    ) -> jax.Array:
        """Predict a kinematically admissible initial guess ``u0`` of shape ``(problem.space.n_dofs,)``."""

    def __call__(
        self,
        problem: Problem,
        params: Any = None,
        load_scale: float = 1.0,
    ) -> jax.Array:
        return self.predict_u0(problem, params, load_scale=load_scale)


class MLSolverInitializer(SolverInitializer):
    """Pure-JAX machine-learned initial-guess predictor for nonlinear/iterative FEA solves.

    Parameters
    ----------
    predictor_fn : Callable[[dict[str, jax.Array], Any], jax.Array]
        Pure-JAX callable mapping ``features`` (containing ``vertices``,
        ``constrained_mask``, ``dirichlet_values``, ``external_load``, ``load_scale``)
        and ``init_params`` to raw nodal ``(V, U)`` or global ``(n_dofs,)`` predictions.
    default_init_params : Any, optional
        Default PyTree of trainable initializer weights.
    """

    def __init__(
        self,
        predictor_fn: Callable[[dict[str, jax.Array], Any], jax.Array],
        default_init_params: Any = None,
    ) -> None:
        if not callable(predictor_fn):
            raise TypeError("predictor_fn must be callable.")
        self.predictor_fn = predictor_fn
        self._default_init_params = default_init_params

    @property
    def init_params(self) -> Any:
        return self._default_init_params

    def default_params(self) -> Any:
        return self._default_init_params

    def with_params(self, new_init_params: Any) -> MLSolverInitializer:
        """Return a new :class:`MLSolverInitializer` sharing ``predictor_fn`` with updated weights."""
        return MLSolverInitializer(self.predictor_fn, default_init_params=new_init_params)

    @classmethod
    def mlp(
        cls,
        space: FunctionSpace,
        hidden_dims: Sequence[int] = (32, 32),
        seed: int = 0,
    ) -> MLSolverInitializer:
        """Construct a pure-JAX coordinate-, BC-, and load-conditioned MLP initializer."""
        if len(hidden_dims) == 0 or any(int(h) <= 0 for h in hidden_dims):
            raise ValueError(
                f"hidden_dims must be a non-empty sequence of positive integers, got {hidden_dims}."
            )

        dim = space.dim
        u_comp = space.n_components
        in_dim = dim + 3 * u_comp + 1
        h_dims = [int(h) for h in hidden_dims]

        key = jax.random.PRNGKey(int(seed))
        layers: list[dict[str, jax.Array]] = []
        d_prev = in_dim
        for h in h_dims:
            key, kw = jax.random.split(key)
            scale = np.sqrt(2.0 / float(d_prev + h))
            w = jax.random.normal(kw, (d_prev, h), dtype=jnp.float64) * scale
            b = jnp.zeros((h,), dtype=jnp.float64)
            layers.append({"W": w, "b": b})
            d_prev = h

        key, kw_out = jax.random.split(key)
        w_out = jax.random.normal(kw_out, (d_prev, u_comp), dtype=jnp.float64) * (
            0.05 / np.sqrt(float(d_prev + u_comp))
        )
        b_out = jnp.zeros((u_comp,), dtype=jnp.float64)
        default_weights = {"layers": layers, "W_out": w_out, "b_out": b_out}

        def _mlp_predictor(features: dict[str, jax.Array], weights: Any) -> jax.Array:
            verts = features["vertices"]  # (V, D)
            n_verts = verts.shape[0]
            vmin = jnp.min(verts, axis=0, keepdims=True)
            vmax = jnp.max(verts, axis=0, keepdims=True)
            span = jnp.maximum(vmax - vmin, 1e-12)
            x_norm = 2.0 * (verts - vmin) / span - 1.0

            ext_load = features["external_load"]
            dir_vals = features["dirichlet_values"]
            c_mask = features["constrained_mask"].astype(jnp.float64)

            # Extract primary nodal slices (first V * n_dpn * U block, slot 0).
            n_nodal_total = ext_load.shape[0]
            if n_nodal_total == n_verts * u_comp:
                f_n = ext_load.reshape(n_verts, u_comp)
                g_n = dir_vals.reshape(n_verts, u_comp)
                m_n = c_mask.reshape(n_verts, u_comp)
            else:
                f_n = space.primary_nodal_values(ext_load)
                g_n = space.primary_nodal_values(dir_vals)
                m_n = space.primary_nodal_values(c_mask)

            f_scale = jnp.maximum(jnp.max(jnp.abs(f_n)), 1.0)
            s_col = jnp.broadcast_to(
                jnp.asarray(features["load_scale"], dtype=jnp.float64), (n_verts, 1)
            )
            feat = jnp.concatenate([x_norm, f_n / f_scale, g_n, m_n, s_col], axis=-1)

            h = feat
            for lyr in weights["layers"]:
                h = jnp.tanh(h @ lyr["W"] + lyr["b"])
            return h @ weights["W_out"] + weights["b_out"]  # (V, U)

        return cls(_mlp_predictor, default_init_params=default_weights)

    def _build_features(
        self,
        problem: Problem,
        params: Any,
        load_scale: float | jax.Array,
        state: Any,
    ) -> dict[str, Any]:
        scale_arr = jnp.asarray(load_scale, dtype=jnp.float64)
        cd = problem.compiled_dirichlet
        return {
            "vertices": jnp.asarray(problem.space.mesh.vertices, dtype=jnp.float64),
            "constrained_mask": cd.constrained_mask,
            "dirichlet_values": cd.full_values,
            "external_load": problem.external_load * scale_arr,
            "load_scale": scale_arr,
            "physics_params": problem.physics.default_params() if params is None else params,
            "state": state,
        }

    def predict_u0(
        self,
        problem: Problem,
        params: Any = None,
        *,
        load_scale: float = 1.0,
        state: Any = None,
        init_params: Any = None,
    ) -> jax.Array:
        p_init = self._default_init_params if init_params is None else init_params
        features = self._build_features(problem, params, load_scale, state)
        raw = self.predictor_fn(features, p_init)
        u_raw = _coerce_raw_prediction_to_dofs(problem.space, raw)
        return self.project_admissible(problem, u_raw)

    # ------------------------------------------------------------------
    # Physics-informed & supervised training helpers
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        init_params: Any,
        problem: Problem,
        *,
        objective: Literal["residual", "energy", "supervised"] = "residual",
        loss_type: Literal["residual", "energy", "supervised"] | None = None,
        params: Any = None,
        load_scale: float = 1.0,
        state: Any = None,
        u_ref: jax.Array | None = None,
        energy_fn: Callable[[jax.Array], jax.Array] | None = None,
    ) -> jax.Array:
        """Evaluate ``residual``, ``energy``, or ``supervised`` loss on ``predict_u0``."""
        obj = objective if loss_type is None else loss_type
        p_phys = problem.physics.default_params() if params is None else params
        u0 = self.predict_u0(
            problem,
            p_phys,
            load_scale=load_scale,
            state=state,
            init_params=init_params,
        )

        if obj == "supervised":
            if u_ref is None:
                raise ValueError("objective='supervised' requires u_ref.")
            u_target = _coerce_raw_prediction_to_dofs(problem.space, u_ref)
            diff = u0 - u_target
            return jnp.sum(diff * diff)

        scale_arr = jnp.asarray(load_scale, dtype=jnp.float64)
        ext_load = problem.external_load * scale_arr

        if obj == "energy":
            if energy_fn is not None:
                return energy_fn(u0)
            return _evaluate_potential_energy(problem, u0, p_phys, ext_load, state=state)

        if obj == "residual":
            bp = problem._resolve_basis_params(None)
            cp = problem.default_contrib_params()
            cst = problem.init_contrib_states()
            f_b = jax.tree_util.tree_map(lambda x: x * scale_arr, problem._interior_body_load)
            st_eff = problem.init_state() if (problem.physics.is_stateful and state is None) else state

            r_full = assemble_residual(
                problem.space,
                problem.physics,
                u0,
                p_phys,
                external_load=ext_load,
                state=st_eff,
                basis_params=bp,
                interior_body_load=f_b,
                contributions=problem.contributions,
                contrib_params=cp,
                contrib_states=cst,
            )
            if problem.constraint_system is not None:
                r_free = problem.constraint_system.restrict_residual(r_full)
            else:
                r_free = jnp.where(problem.compiled_dirichlet.constrained_mask, 0.0, r_full)
            return jnp.sum(r_free * r_free)

        raise ValueError(
            f"Unknown objective={obj!r}; expected 'residual', 'energy', or 'supervised'."
        )

    def loss_and_grad(
        self,
        init_params: Any,
        problem: Problem,
        *,
        objective: Literal["residual", "energy", "supervised"] = "residual",
        loss_type: Literal["residual", "energy", "supervised"] | None = None,
        params: Any = None,
        load_scale: float = 1.0,
        state: Any = None,
        u_ref: jax.Array | None = None,
        energy_fn: Callable[[jax.Array], jax.Array] | None = None,
    ) -> tuple[jax.Array, Any]:
        """Compute ``(loss, grads)`` wrt ``init_params`` via exact reverse-mode AD."""
        return jax.value_and_grad(
            lambda w: self.compute_loss(
                w,
                problem,
                objective=objective,
                loss_type=loss_type,
                params=params,
                load_scale=load_scale,
                state=state,
                u_ref=u_ref,
                energy_fn=energy_fn,
            )
        )(init_params)

    def _resolve_train_step_args(
        self,
        first_arg: Any,
        second_arg: Any,
        kw_init_params: Any,
    ) -> tuple[Problem, Any]:
        if isinstance(first_arg, Problem):
            prob = first_arg
            if second_arg is not None:
                p_init = second_arg
            elif kw_init_params is not None:
                p_init = kw_init_params
            else:
                p_init = self._default_init_params
            return prob, p_init

        if isinstance(second_arg, Problem):
            p_init = self._default_init_params if first_arg is None else first_arg
            return second_arg, p_init

        raise TypeError(
            "train_step expects (init_params, problem, ...) or (problem[, init_params], ...)."
        )

    def train_step(
        self,
        init_params_or_problem: Any,
        problem_or_init_params: Any = None,
        *,
        init_params: Any = None,
        lr: float = 1e-2,
        objective: Literal["residual", "energy", "supervised"] = "residual",
        loss_type: Literal["residual", "energy", "supervised"] | None = None,
        params: Any = None,
        load_scale: float = 1.0,
        state: Any = None,
        u_ref: jax.Array | None = None,
        energy_fn: Callable[[jax.Array], jax.Array] | None = None,
        grad_clip: float | None = None,
        backtrack: bool = True,
        return_grads: bool = False,
    ) -> tuple[Any, jax.Array] | tuple[Any, jax.Array, Any]:
        """Execute one gradient-descent step on ``init_params`` directly through ``predict_u0``.

        Supports ``objective`` (or ``loss_type``) in ``{"residual", "energy", "supervised"}``.
        When ``backtrack=True`` (default), automatically halves any step that would
        overshoot or invert finite-strain elements (``NaN`` energy/residual), while
        ``return_grads=True`` always returns the exact unclipped reverse-mode AD gradients.
        """
        problem, p_init = self._resolve_train_step_args(
            init_params_or_problem, problem_or_init_params, init_params
        )
        if p_init is None:
            raise ValueError("Initializer has no trainable init_params to differentiate.")

        def _eval_loss(w_cand: Any) -> jax.Array:
            return self.compute_loss(
                w_cand,
                problem,
                objective=objective,
                loss_type=loss_type,
                params=params,
                load_scale=load_scale,
                state=state,
                u_ref=u_ref,
                energy_fn=energy_fn,
            )

        loss_val, grads = jax.value_and_grad(_eval_loss)(p_init)

        step_grads = grads
        if grad_clip is not None:
            sq_sum = sum(
                (jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads)),
                jnp.asarray(0.0, dtype=jnp.float64),
            )
            gnorm = jnp.sqrt(sq_sum)
            clip_f = jnp.asarray(grad_clip, dtype=jnp.float64)
            scale = jnp.where(gnorm > clip_f, clip_f / jnp.maximum(gnorm, 1e-30), 1.0)
            step_grads = jax.tree_util.tree_map(lambda g: g * scale, grads)

        lr_arr = jnp.asarray(lr, dtype=jnp.float64)
        candidate_params = jax.tree_util.tree_map(lambda w, g: w - lr_arr * g, p_init, step_grads)

        if backtrack:
            sq_sum_s = sum(
                (jnp.sum(g * g) for g in jax.tree_util.tree_leaves(step_grads)),
                jnp.asarray(0.0, dtype=jnp.float64),
            )
            gnorm_s = jnp.sqrt(sq_sum_s)
            cand_loss = _eval_loss(candidate_params)
            ok_first = jnp.isfinite(cand_loss) & (cand_loss <= loss_val)

            def _backtrack_step(_: None) -> Any:
                alpha0 = jnp.minimum(lr_arr * 0.5, 0.05 / jnp.maximum(gnorm_s, 1.0))
                p0 = jax.tree_util.tree_map(lambda w, g: w - alpha0 * g, p_init, step_grads)
                l0 = _eval_loss(p0)

                def _cond(carry: tuple[jax.Array, jax.Array, Any, jax.Array]) -> jax.Array:
                    k, _, _, l_try = carry
                    bad = (~jnp.isfinite(l_try)) | (l_try > loss_val)
                    return (k < 16) & bad & (gnorm_s > 0.0)

                def _body(
                    carry: tuple[jax.Array, jax.Array, Any, jax.Array]
                ) -> tuple[jax.Array, jax.Array, Any, jax.Array]:
                    k, alpha, _, _ = carry
                    alpha_next = alpha * 0.5
                    p_next = jax.tree_util.tree_map(
                        lambda w, g: w - alpha_next * g, p_init, step_grads
                    )
                    return (k + 1, alpha_next, p_next, _eval_loss(p_next))

                _, _, p_bt, _ = jax.lax.while_loop(
                    _cond, _body, (jnp.asarray(0, dtype=jnp.int32), alpha0, p0, l0)
                )
                return p_bt

            new_params = jax.lax.cond(
                ok_first,
                lambda _: candidate_params,
                _backtrack_step,
                operand=None,
            )
        else:
            new_params = candidate_params

        if not _has_tracers(new_params):
            self._default_init_params = new_params

        if return_grads:
            return new_params, loss_val, grads
        return new_params, loss_val


class MockMLSolverInitializer(MLSolverInitializer):
    """Mock machine-learned solver initializers backed by linear-PDE surrogates or analytical fields."""

    @classmethod
    def from_linear_surrogate(
        cls,
        linear_physics: PhysicsModel,
        solver: SolverConfig | None = None,
    ) -> MockMLSolverInitializer:
        """Wrap a linear-PDE surrogate solve (delegated 100% to ``Problem(...).solve(...)`` via ``jetsci``)."""
        surrogate_cache: weakref.WeakKeyDictionary[Problem, Problem] = weakref.WeakKeyDictionary()
        default_theta = {"scale": jnp.asarray(1.0, dtype=jnp.float64)}

        def _get_surrogate_problem(target_prob: Problem) -> Problem:
            cached = surrogate_cache.get(target_prob)
            if cached is not None:
                return cached
            with jax.ensure_compile_time_eval():
                surr = Problem(
                    target_prob.space,
                    linear_physics,
                    dirichlet_bcs=target_prob.dirichlet_bcs,
                    neumann_bcs=target_prob.neumann_bcs,
                    body_force=target_prob.body_force,
                    constraints=target_prob.constraints,
                )
            surrogate_cache[target_prob] = surr
            return surr

        inst = cls(
            predictor_fn=lambda features, w: features["dirichlet_values"],
            default_init_params=default_theta,
        )

        def _surrogate_predict_u0(
            problem: Problem,
            params: Any = None,
            *,
            load_scale: float | jax.Array = 1.0,
            state: Any = None,
            init_params: Any = None,
        ) -> jax.Array:
            del params, state
            p_init = inst._default_init_params if init_params is None else init_params
            surr_prob = _get_surrogate_problem(problem)
            sol_lin = surr_prob.solve(
                solver,
                load_scale=load_scale,
                reuse_operator=True,
            )
            scale = (
                jnp.asarray(p_init["scale"], dtype=jnp.float64)
                if (isinstance(p_init, dict) and "scale" in p_init)
                else jnp.asarray(1.0, dtype=jnp.float64)
            )
            return SolverInitializer.project_admissible(problem, scale * sol_lin.u_flat)

        inst.predict_u0 = _surrogate_predict_u0  # type: ignore[method-assign]
        return inst

    @classmethod
    def from_analytical(
        cls,
        fn: Callable[..., np.ndarray | jax.Array],
        default_init_params: Any = None,
    ) -> MockMLSolverInitializer:
        """Wrap an analytical displacement/field ``fn(x[, load_scale[, init_params]])``."""
        if not callable(fn):
            raise TypeError("fn must be callable.")
        min_pos, max_pos, has_varargs = _callable_arity(fn)

        def _analytical_predictor(features: dict[str, jax.Array], w: Any) -> jax.Array:
            x = features["vertices"]
            s = features["load_scale"]
            if max_pos >= 3 or has_varargs:
                if w is None and min_pos < 3:
                    raw = fn(x, s)
                else:
                    raw = fn(x, s, w)
            elif max_pos == 2:
                raw = fn(x, s)
            else:
                raw = fn(x)
            return jnp.asarray(raw, dtype=jnp.float64)

        return cls(_analytical_predictor, default_init_params=default_init_params)
