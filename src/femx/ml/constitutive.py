"""Pure-JAX machine-learned constitutive models and analytical/physics mock wrappers.

Provides:
- :func:`init_strain_energy_mlp`: pure-JAX Input-Convex Neural Network (ICNN) strain-energy
  density architecture formulated on shifted second-order strain invariants so
  ``W(I) = 0`` and ``P(I) = 0`` (exact zero stress at zero strain) for all weights.
- :class:`MLConstitutiveModel`: :class:`PhysicsModel` supporting three neural modes:
  1. ``from_strain_energy`` (hyperelastic / small-strain potential via ``jax.grad``, ``is_symmetric=True``)
  2. ``from_stress_map`` (direct neural stress mapping, default ``is_symmetric=False``)
  3. ``from_stateful_map`` (recurrent / internal-variable history mapping, ``is_stateful=True``,
     post-commit ``sol.state`` aware, default ``is_symmetric=False``)
- :class:`MockMLConstitutiveModel`: analytical and wrapped-physics mock learned models
  (``from_hyperelastic``, ``from_linear_elastic``, ``from_physics_model``) reproducing
  standard constitutive laws to machine precision through the ML pipeline.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import inspect
from typing import Any, Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np

from ..physics.base import DerivedQuantitySpec, PhysicsModel


def _is_concrete(x: Any) -> bool:
    return not isinstance(x, jax.core.Tracer)


def _callable_arity(fn: Callable[..., Any]) -> tuple[int, int, bool]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return (1, 4, True)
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


def _det_closed_form(F: jax.Array) -> jax.Array:
    """Exact closed-form determinant for ``(..., D, D)`` with ``D in (1, 2, 3)``."""
    dim = F.shape[-1]
    if dim == 1:
        return F[..., 0, 0]
    if dim == 2:
        return F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0]
    if dim == 3:
        a00, a01, a02 = F[..., 0, 0], F[..., 0, 1], F[..., 0, 2]
        a10, a11, a12 = F[..., 1, 0], F[..., 1, 1], F[..., 1, 2]
        a20, a21, a22 = F[..., 2, 0], F[..., 2, 1], F[..., 2, 2]
        return (
            a00 * (a11 * a22 - a12 * a21)
            - a01 * (a10 * a22 - a12 * a20)
            + a02 * (a10 * a21 - a11 * a20)
        )
    raise ValueError(f"Unsupported spatial dimension dim={dim}.")


def _cauchy_from_first_piola(F: jax.Array, P: jax.Array) -> jax.Array:
    """Convert First Piola-Kirchhoff stress ``P`` to Cauchy stress ``sigma = J^{-1} P F^T``."""
    J = _det_closed_form(F)
    valid = J > 0.0
    safe_J = jnp.where(valid, J, 1.0)
    sigma = jnp.einsum("...ik,...jk->...ij", P, F) / safe_J[..., None, None]
    return jnp.where(valid[..., None, None], sigma, jnp.nan)


def _von_mises_from_stress(
    sigma: jax.Array,
    dim: int,
    formulation: str | None = None,
    nu_plane_strain: jax.Array | None = None,
) -> jax.Array:
    """Compute scalar von Mises equivalent stress from ``(..., D, D)`` stress tensor."""
    s_sym = 0.5 * (sigma + jnp.swapaxes(sigma, -1, -2))
    if dim == 1:
        return jnp.abs(s_sym[..., 0, 0])
    sxx = s_sym[..., 0, 0]
    syy = s_sym[..., 1, 1]
    sxy = s_sym[..., 0, 1]
    if dim == 2:
        if formulation == "plane_strain" and nu_plane_strain is not None:
            szz = nu_plane_strain * (sxx + syy)
            sq = 0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (sxy**2)
            return jnp.sqrt(jnp.maximum(sq, 0.0))
        sq = sxx * sxx - sxx * syy + syy * syy + 3.0 * sxy * sxy
        return jnp.sqrt(jnp.maximum(sq, 0.0))
    szz = s_sym[..., 2, 2]
    syz = s_sym[..., 1, 2]
    sxz = s_sym[..., 0, 2]
    sq = 0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (
        sxy * sxy + syz * syz + sxz * sxz
    )
    return jnp.sqrt(jnp.maximum(sq, 0.0))


def _icnn_forward(z: jax.Array, net_params: dict[str, Any]) -> jax.Array:
    """Evaluate smooth Input-Convex Neural Network ``g_theta(z)`` on ``z`` of shape ``(K,)``."""
    layers = net_params["layers"]
    h = jax.nn.softplus(z @ jax.nn.softplus(layers[0]["W_x"]) + layers[0]["b"])
    for lyr in layers[1:]:
        w_z = jax.nn.softplus(lyr["W_z"])
        h = jax.nn.softplus(h @ w_z + z @ lyr["W_x"] + lyr["b"])
    w_out = jax.nn.softplus(net_params["w_out"])
    return jnp.dot(h, w_out)


def init_strain_energy_mlp(
    dim: int = 2,
    hidden_dims: Sequence[int] = (32, 32),
    finite_strain: bool = False,
    seed: int = 0,
) -> tuple[Callable[[jax.Array, jax.Array, Any], jax.Array], dict[str, Any]]:
    """Initialize a pure-JAX invariant-based ICNN strain-energy potential ``(potential_fn, params)``.

    Formulated on second-order shifted strain invariants ``z`` with reference-value
    subtraction ``g_theta(z) - g_theta(0)`` plus a trainable positive-definite
    elastic baseline, guaranteeing for ALL parameter values ``params``:
    - Exact reference normalization: ``psi(0) == 0`` (or ``W(I) == 0``)
    - Exact zero stress at zero strain: ``sigma(0) == 0`` (or ``P(I) == 0``)
    - Smooth coercive tangent stiffness at the reference state.
    """
    if dim not in (1, 2, 3):
        raise ValueError(f"init_strain_energy_mlp requires dim in (1, 2, 3), got {dim}.")
    if finite_strain and dim not in (2, 3):
        raise ValueError(f"Finite-strain MLP requires dim in (2, 3), got {dim}.")
    if len(hidden_dims) == 0 or any(int(h) <= 0 for h in hidden_dims):
        raise ValueError(f"hidden_dims must be a non-empty sequence of positive ints, got {hidden_dims}.")

    n_inv = 3
    key = jax.random.PRNGKey(int(seed))
    layers: list[dict[str, jax.Array]] = []

    h_dims = [int(h) for h in hidden_dims]
    key, k0 = jax.random.split(key)
    # Initialize raw pre-softplus weights so softplus(W) ~ O(1 / sqrt(fan)).
    w0 = jax.random.normal(k0, (n_inv, h_dims[0]), dtype=jnp.float64) * 0.35 - 1.0
    b0 = jnp.zeros((h_dims[0],), dtype=jnp.float64)
    layers.append({"W_x": w0, "b": b0})

    for idx in range(1, len(h_dims)):
        d_prev, d_cur = h_dims[idx - 1], h_dims[idx]
        key, kz, kx = jax.random.split(key, 3)
        wz = jax.random.normal(kz, (d_prev, d_cur), dtype=jnp.float64) * 0.25 - 1.5
        wx = jax.random.normal(kx, (n_inv, d_cur), dtype=jnp.float64) * (0.5 / np.sqrt(n_inv + d_cur))
        b = jnp.zeros((d_cur,), dtype=jnp.float64)
        layers.append({"W_z": wz, "W_x": wx, "b": b})

    key, k_out = jax.random.split(key)
    w_out = (
        jax.random.normal(k_out, (h_dims[-1],), dtype=jnp.float64) * 0.2
        - float(np.log(max(h_dims[-1], 2)))
    )

    init_params: dict[str, Any] = {
        "layers": layers,
        "w_out": w_out,
        # Trainable baseline Lame parameters via softplus (strictly positive).
        "raw_mu": jnp.asarray(0.5, dtype=jnp.float64),
        "raw_lam": jnp.asarray(0.5, dtype=jnp.float64),
    }

    z_zero = jnp.zeros((n_inv,), dtype=jnp.float64)

    if not finite_strain:
        def potential_fn(eps_in: jax.Array, x: jax.Array, model_params: Any) -> jax.Array:
            del x
            eps = 0.5 * (eps_in + jnp.swapaxes(eps_in, -1, -2))
            tr_e = jnp.trace(eps)
            j1 = tr_e * tr_e
            j2 = jnp.sum(eps * eps)
            j3 = eps[0, 0] * eps[0, 0]
            z = jnp.stack([j1, j2, j3])
            g_nn = _icnn_forward(z, model_params) - _icnn_forward(z_zero, model_params)
            mu_b = jax.nn.softplus(model_params["raw_mu"])
            lam_b = jax.nn.softplus(model_params["raw_lam"])
            return g_nn + 0.5 * lam_b * j1 + mu_b * j2

        return potential_fn, init_params

    eye_d = jnp.eye(dim, dtype=jnp.float64)
    dim_f = float(dim)

    def finite_potential_fn(F: jax.Array, x: jax.Array, model_params: Any) -> jax.Array:
        del x
        J = _det_closed_form(F)
        valid = J > 0.0
        safe_J = jnp.where(valid, J, 1.0)
        log_J = jnp.log(safe_J)

        C = F.T @ F
        I1 = jnp.trace(C)
        # Isochoric I1_bar - D vanishes to second order at F = I: value 0 and d/dF = 0.
        I1_bar_shift = safe_J ** (-2.0 / dim_f) * I1 - dim_f
        E_gl = 0.5 * (C - eye_d)
        z = jnp.stack([I1_bar_shift, (safe_J - 1.0) ** 2, jnp.sum(E_gl * E_gl)])

        g_nn = _icnn_forward(z, model_params) - _icnn_forward(z_zero, model_params)
        mu_b = jax.nn.softplus(model_params["raw_mu"])
        lam_b = jax.nn.softplus(model_params["raw_lam"])
        w_base = 0.5 * mu_b * (I1 - dim_f - 2.0 * log_J) + 0.5 * lam_b * (log_J * log_J)
        return jnp.where(valid, g_nn + w_base, jnp.nan)

    return finite_potential_fn, init_params


class MLConstitutiveModel(PhysicsModel):
    """Machine-learned continuum constitutive model compatible with ``Problem`` and JAX AD.

    Construct via :meth:`from_strain_energy`, :meth:`strain_energy_mlp`,
    :meth:`from_stress_map`, or :meth:`from_stateful_map`.
    """

    uses_element_kernel: bool = False

    def __init__(
        self,
        *,
        dim: int,
        mode: Literal["potential", "stress_map", "stateful_map", "wrapped_physics"],
        default_params: Any = None,
        is_symmetric: bool = True,
        is_stateful: bool = False,
        is_linear: bool = False,
        finite_strain: bool = False,
        formulation: str | None = None,
        potential_fn: Callable[..., jax.Array] | None = None,
        stress_fn: Callable[..., jax.Array] | None = None,
        update_fn: Callable[..., tuple[jax.Array, Any]] | None = None,
        init_state_fn: Callable[..., Any] | None = None,
        stress_from_committed_state_fn: Callable[..., jax.Array] | None = None,
        wrapped_physics: PhysicsModel | None = None,
        extra_derived: Mapping[str, DerivedQuantitySpec] | None = None,
    ) -> None:
        if dim not in (1, 2, 3):
            raise ValueError(f"MLConstitutiveModel requires dim in (1, 2, 3), got {dim}.")
        self.dim = int(dim)
        self.n_components = int(dim)
        self._mode = mode
        self._default_params = default_params
        self.is_symmetric = bool(is_symmetric)
        self.is_stateful = bool(is_stateful)
        self.is_linear = bool(is_linear)
        self.finite_strain = bool(finite_strain)
        self.formulation = formulation

        self._potential_fn = potential_fn
        self._stress_fn = stress_fn
        self._update_fn = update_fn
        self._init_state_fn = init_state_fn
        self._stress_from_committed_state_fn = stress_from_committed_state_fn
        self._wrapped_physics = wrapped_physics
        self._extra_derived = dict(extra_derived) if extra_derived is not None else {}
        self._jit_cache: dict[str, Callable[..., Any]] = {}

    @classmethod
    def from_strain_energy(
        cls,
        potential_fn: Callable[..., jax.Array] | tuple[Callable[..., jax.Array], Any],
        default_params: Any = None,
        *,
        dim: int = 2,
        finite_strain: bool = False,
        is_linear: bool = False,
        formulation: str | None = None,
    ) -> MLConstitutiveModel:
        """Build a hyperelastic or small-strain potential ML model (``is_symmetric=True``).

        - When ``finite_strain=False``: ``potential_fn(eps_sym, x, params) -> scalar``,
          computing Cauchy stress ``sigma = d(psi)/d(eps)`` via ``jax.grad``.
        - When ``finite_strain=True``: ``potential_fn(F, x, params) -> scalar``,
          computing First Piola-Kirchhoff stress ``P = dW/dF`` via ``jax.grad``.
        """
        if isinstance(potential_fn, tuple) and len(potential_fn) == 2 and callable(potential_fn[0]):
            pot_callable, tup_params = potential_fn
            if default_params is None:
                default_params = tup_params
        else:
            if not callable(potential_fn):
                raise TypeError("potential_fn must be a callable (or (potential_fn, params) tuple).")
            pot_callable = potential_fn

        return cls(
            dim=dim,
            mode="potential",
            default_params=default_params,
            is_symmetric=True,
            is_stateful=False,
            is_linear=is_linear,
            finite_strain=finite_strain,
            formulation=formulation,
            potential_fn=pot_callable,
        )

    @classmethod
    def strain_energy_mlp(
        cls,
        dim: int = 2,
        hidden_dims: Sequence[int] = (32, 32),
        finite_strain: bool = False,
        seed: int = 0,
    ) -> MLConstitutiveModel:
        """Convenience constructor wrapping :func:`init_strain_energy_mlp` in ``MLConstitutiveModel``."""
        pot_fn, params = init_strain_energy_mlp(
            dim=dim, hidden_dims=hidden_dims, finite_strain=finite_strain, seed=seed
        )
        return cls.from_strain_energy(
            pot_fn, params, dim=dim, finite_strain=finite_strain
        )

    @classmethod
    def from_stress_map(
        cls,
        stress_fn: Callable[..., jax.Array],
        default_params: Any = None,
        *,
        dim: int = 2,
        is_symmetric: bool = False,
        is_linear: bool = False,
        finite_strain: bool = False,
        formulation: str | None = None,
    ) -> MLConstitutiveModel:
        """Build a direct neural stress mapping ``stress_fn(grad_u, x, params) -> (D, D)``.

        Defaults to ``is_symmetric=False`` so non-symmetric neural Jacobians route
        automatically to GMRES and transpose Implicit Function Theorem AD.
        """
        if not callable(stress_fn):
            raise TypeError("stress_fn must be callable.")
        return cls(
            dim=dim,
            mode="stress_map",
            default_params=default_params,
            is_symmetric=is_symmetric,
            is_stateful=False,
            is_linear=is_linear,
            finite_strain=finite_strain,
            formulation=formulation,
            stress_fn=stress_fn,
        )

    @classmethod
    def from_stateful_map(
        cls,
        update_fn: Callable[..., tuple[jax.Array, Any]],
        init_state_fn: Callable[..., Any],
        default_params: Any = None,
        *,
        dim: int = 2,
        is_symmetric: bool = False,
        finite_strain: bool = False,
        stress_from_committed_state_fn: Callable[..., jax.Array] | None = None,
        extra_derived: Mapping[str, DerivedQuantitySpec] | None = None,
    ) -> MLConstitutiveModel:
        """Build a stateful / recurrent neural constitutive model (``is_stateful=True``).

        Parameters
        ----------
        update_fn : Callable
            Single-point map ``(grad_u, state_old, x, params) -> (stress_dd, state_new)``
            (3-argument ``(grad_u, state_old, params)`` is also accepted).
        init_state_fn : Callable
            Either ``init_state_fn(n_elements, n_quad) -> state_pytree`` with leading
            shape ``(E, Q, ...)`` or a 0-argument ``init_state_fn()`` returning a
            single-point state PyTree (automatically broadcast to ``(E, Q, ...)``).
        stress_from_committed_state_fn : Callable, optional
            Optional single-point evaluator ``(grad_u, state_new, x, params) -> stress_dd``
            used by post-solve ``sol.compute_derived("stress")`` so already-committed
            ``sol.state`` (``state_new``) is never advanced a second time.
        """
        if not callable(update_fn):
            raise TypeError("update_fn must be callable.")
        if not callable(init_state_fn):
            raise TypeError("init_state_fn must be callable.")
        return cls(
            dim=dim,
            mode="stateful_map",
            default_params=default_params,
            is_symmetric=is_symmetric,
            is_stateful=True,
            is_linear=False,
            finite_strain=finite_strain,
            update_fn=update_fn,
            init_state_fn=init_state_fn,
            stress_from_committed_state_fn=stress_from_committed_state_fn,
            extra_derived=extra_derived,
        )

    def default_params(self) -> Any:
        if self._wrapped_physics is not None and self._default_params is None:
            return self._wrapped_physics.default_params()
        return self._default_params

    def _resolve_params(self, params: Any) -> Any:
        return self.default_params() if params is None else params

    def init_state(self, n_elements: int, n_quad: int) -> Any:
        if not self.is_stateful:
            return None
        if self._wrapped_physics is not None:
            return self._wrapped_physics.init_state(n_elements, n_quad)
        assert self._init_state_fn is not None
        min_pos, max_pos, has_varargs = _callable_arity(self._init_state_fn)
        if max_pos >= 2 or has_varargs:
            return self._init_state_fn(n_elements, n_quad)
        if min_pos == 0:
            pt_state = self._init_state_fn()
            return jax.tree_util.tree_map(
                lambda leaf: jnp.broadcast_to(
                    jnp.asarray(leaf, dtype=jnp.float64)[None, None, ...],
                    (n_elements, n_quad, *jnp.asarray(leaf).shape),
                ),
                pt_state,
            )
        return self._init_state_fn(n_elements, n_quad)

    # ------------------------------------------------------------------
    # Point-wise & batched constitutive evaluation
    # ------------------------------------------------------------------

    def _call_potential_pt(self, kin: jax.Array, x_pt: jax.Array, p: Any) -> jax.Array:
        assert self._potential_fn is not None
        _, max_pos, has_varargs = _callable_arity(self._potential_fn)
        if max_pos >= 3 or has_varargs:
            return self._potential_fn(kin, x_pt, p)
        return self._potential_fn(kin, p)

    def _call_stress_pt(self, grad_u_pt: jax.Array, x_pt: jax.Array, p: Any) -> jax.Array:
        assert self._stress_fn is not None
        _, max_pos, has_varargs = _callable_arity(self._stress_fn)
        if max_pos >= 3 or has_varargs:
            return self._stress_fn(grad_u_pt, x_pt, p)
        return self._stress_fn(grad_u_pt, p)

    def _call_update_pt(
        self,
        grad_u_pt: jax.Array,
        st_pt: Any,
        x_pt: jax.Array,
        p: Any,
    ) -> tuple[jax.Array, Any]:
        assert self._update_fn is not None
        _, max_pos, has_varargs = _callable_arity(self._update_fn)
        if max_pos >= 4 or has_varargs:
            return self._update_fn(grad_u_pt, st_pt, x_pt, p)
        return self._update_fn(grad_u_pt, st_pt, p)

    def _call_committed_stress_pt(
        self,
        grad_u_pt: jax.Array,
        st_new_pt: Any,
        x_pt: jax.Array,
        p: Any,
    ) -> jax.Array:
        assert self._stress_from_committed_state_fn is not None
        _, max_pos, has_varargs = _callable_arity(self._stress_from_committed_state_fn)
        if max_pos >= 4 or has_varargs:
            return self._stress_from_committed_state_fn(grad_u_pt, st_new_pt, x_pt, p)
        return self._stress_from_committed_state_fn(grad_u_pt, st_new_pt, p)

    def _potential_from_grad_u_pt(
        self,
        grad_u_pt: jax.Array,
        x_pt: jax.Array,
        p: Any,
    ) -> jax.Array:
        if self.finite_strain:
            F = jnp.eye(self.dim, dtype=jnp.float64) + grad_u_pt
            return self._call_potential_pt(F, x_pt, p)
        eps_sym = 0.5 * (grad_u_pt + jnp.swapaxes(grad_u_pt, -1, -2))
        return self._call_potential_pt(eps_sym, x_pt, p)

    def _stress_pt_stateless(
        self,
        grad_u_pt: jax.Array,
        x_pt: jax.Array,
        p: Any,
    ) -> jax.Array:
        if self._mode == "potential":
            return jax.grad(self._potential_from_grad_u_pt, argnums=0)(grad_u_pt, x_pt, p)
        if self._mode == "stress_map":
            return self._call_stress_pt(grad_u_pt, x_pt, p)
        raise RuntimeError(f"Unexpected stateless mode {self._mode!r}.")

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[jax.Array | None, jax.Array]:
        p = self._resolve_params(params)
        if self._mode == "wrapped_physics":
            assert self._wrapped_physics is not None
            return self._wrapped_physics.residual_integrand(u_q, grad_u_q, x_q, p)

        if self.is_stateful:
            _, grad_flux, _ = self.constitutive_update(u_q, grad_u_q, x_q, None, p)
            return None, grad_flux

        n_elem, n_quad, dim = x_q.shape
        n_pts = n_elem * n_quad
        gu_flat = grad_u_q.reshape(n_pts, dim, dim)
        xq_flat = x_q.reshape(n_pts, dim)
        sig_flat = jax.vmap(lambda gu, x: self._stress_pt_stateless(gu, x, p))(gu_flat, xq_flat)
        return None, sig_flat.reshape(n_elem, n_quad, dim, dim)

    def constitutive_update(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        state_old: Any,
        params: Any,
    ) -> tuple[jax.Array | None, jax.Array, Any]:
        p = self._resolve_params(params)
        if self._mode == "wrapped_physics":
            assert self._wrapped_physics is not None
            n_elem, n_quad = x_q.shape[:2]
            st_in = (
                self._wrapped_physics.init_state(n_elem, n_quad)
                if (self.is_stateful and state_old is None)
                else state_old
            )
            return self._wrapped_physics.constitutive_update(u_q, grad_u_q, x_q, st_in, p)

        if not self.is_stateful:
            vf, gf = self.residual_integrand(u_q, grad_u_q, x_q, p)
            return vf, gf, state_old

        n_elem, n_quad, dim = x_q.shape
        n_pts = n_elem * n_quad
        st_in = self.init_state(n_elem, n_quad) if state_old is None else state_old

        gu_flat = grad_u_q.reshape(n_pts, dim, dim)
        xq_flat = x_q.reshape(n_pts, dim)
        st_flat = jax.tree_util.tree_map(
            lambda leaf: leaf.reshape((n_pts, *leaf.shape[2:])),
            st_in,
        )

        sig_flat, st_new_flat = jax.vmap(
            lambda gu, st_pt, x_pt: self._call_update_pt(gu, st_pt, x_pt, p)
        )(gu_flat, st_flat, xq_flat)

        st_new = jax.tree_util.tree_map(
            lambda leaf: leaf.reshape((n_elem, n_quad, *leaf.shape[1:])),
            st_new_flat,
        )
        return None, sig_flat.reshape(n_elem, n_quad, dim, dim), st_new

    def evaluate_energy_density(
        self,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any = None,
    ) -> jax.Array:
        """Evaluate scalar strain-energy density ``(E, Q)`` at quadrature points."""
        if self._mode != "potential":
            raise ValueError("evaluate_energy_density is only available for strain-energy models.")
        p = self._resolve_params(params)
        fn = self._jit_cache.get("energy_density")
        if fn is None:
            @jax.jit
            def fn(gu_in: jax.Array, xq_in: jax.Array, p_in: Any) -> jax.Array:
                n_elem, n_quad, dim = xq_in.shape
                n_pts = n_elem * n_quad
                gu_flat = gu_in.reshape(n_pts, dim, dim)
                xq_flat = xq_in.reshape(n_pts, dim)
                w_flat = jax.vmap(lambda gu, x: self._potential_from_grad_u_pt(gu, x, p_in))(
                    gu_flat, xq_flat
                )
                return w_flat.reshape(n_elem, n_quad)

            self._jit_cache["energy_density"] = fn
        return fn(grad_u_q, x_q, p)

    def evaluate_stress(
        self,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any = None,
        state: Any = None,
    ) -> jax.Array:
        """Evaluate stress flux ``(E, Q, D, D)`` (First Piola ``P`` if finite-strain, else ``sigma``)."""
        p = self._resolve_params(params)
        fn = self._jit_cache.get("stress")
        if fn is None:
            @jax.jit
            def fn(gu_in: jax.Array, xq_in: jax.Array, p_in: Any, st_in: Any) -> jax.Array:
                n_elem, n_quad, dim = xq_in.shape
                u_dummy = jnp.zeros((n_elem, n_quad, dim), dtype=jnp.float64)
                if self.is_stateful:
                    _, gf, _ = self.constitutive_update(u_dummy, gu_in, xq_in, st_in, p_in)
                    return gf
                _, gf = self.residual_integrand(u_dummy, gu_in, xq_in, p_in)
                return gf

            self._jit_cache["stress"] = fn
        return fn(grad_u_q, x_q, p, state)

    def evaluate_tangent(
        self,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any = None,
        state: Any = None,
    ) -> jax.Array:
        """Evaluate exact 4th-order constitutive tangent ``d(stress_{ij})/d(grad_u_{kl})`` of shape ``(E, Q, D, D, D, D)``."""
        p = self._resolve_params(params)
        fn = self._jit_cache.get("tangent")
        if fn is None:
            @jax.jit
            def fn(gu_in: jax.Array, xq_in: jax.Array, p_in: Any, st_in_opt: Any) -> jax.Array:
                n_elem, n_quad, dim = xq_in.shape
                n_pts = n_elem * n_quad
                gu_flat = gu_in.reshape(n_pts, dim, dim)
                xq_flat = xq_in.reshape(n_pts, dim)

                if self._mode == "wrapped_physics":
                    assert self._wrapped_physics is not None
                    wp = self._wrapped_physics
                    u_z = jnp.zeros((1, 1, dim), dtype=jnp.float64)
                    if wp.is_stateful:
                        st_in = wp.init_state(n_elem, n_quad) if st_in_opt is None else st_in_opt
                        st_flat = jax.tree_util.tree_map(
                            lambda leaf: leaf.reshape((n_pts, 1, 1, *leaf.shape[2:])),
                            st_in,
                        )

                        def _wp_sf_sig(gu: jax.Array, st_11: Any, x_pt: jax.Array) -> jax.Array:
                            _, gf, _ = wp.constitutive_update(
                                u_z, gu[None, None], x_pt[None, None], st_11, p_in
                            )
                            return gf[0, 0]

                        c_flat = jax.vmap(jax.jacfwd(_wp_sf_sig, argnums=0))(
                            gu_flat, st_flat, xq_flat
                        )
                        return c_flat.reshape(n_elem, n_quad, dim, dim, dim, dim)

                    def _wp_sig(gu: jax.Array, x_pt: jax.Array) -> jax.Array:
                        _, gf = wp.residual_integrand(u_z, gu[None, None], x_pt[None, None], p_in)
                        return gf[0, 0]

                    c_flat = jax.vmap(jax.jacfwd(_wp_sig, argnums=0))(gu_flat, xq_flat)
                    return c_flat.reshape(n_elem, n_quad, dim, dim, dim, dim)

                if self.is_stateful:
                    st_in = self.init_state(n_elem, n_quad) if st_in_opt is None else st_in_opt
                    st_flat = jax.tree_util.tree_map(
                        lambda leaf: leaf.reshape((n_pts, *leaf.shape[2:])),
                        st_in,
                    )

                    def _sf_sig(gu: jax.Array, st_pt: Any, x_pt: jax.Array) -> jax.Array:
                        sig, _ = self._call_update_pt(gu, st_pt, x_pt, p_in)
                        return sig

                    c_flat = jax.vmap(jax.jacfwd(_sf_sig, argnums=0))(gu_flat, st_flat, xq_flat)
                    return c_flat.reshape(n_elem, n_quad, dim, dim, dim, dim)

                c_flat = jax.vmap(
                    jax.jacfwd(
                        lambda gu, x_pt: self._stress_pt_stateless(gu, x_pt, p_in), argnums=0
                    )
                )(gu_flat, xq_flat)
                return c_flat.reshape(n_elem, n_quad, dim, dim, dim, dim)

            self._jit_cache["tangent"] = fn
        return fn(grad_u_q, x_q, p, state)

    # ------------------------------------------------------------------
    # Derived quantities (post-commit state_new safe)
    # ------------------------------------------------------------------

    def _post_commit_stress_stateful(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        state: Any,
        params: Any,
    ) -> jax.Array:
        """Evaluate stress at quadrature points treating non-``None`` ``state`` as committed ``state_new``."""
        p = self._resolve_params(params)
        if state is None:
            _, gf, _ = self.constitutive_update(u_q, grad_u_q, x_q, None, p)
            return gf

        n_elem, n_quad, dim = x_q.shape
        n_pts = n_elem * n_quad

        if self._stress_from_committed_state_fn is not None:
            gu_flat = grad_u_q.reshape(n_pts, dim, dim)
            xq_flat = x_q.reshape(n_pts, dim)
            st_flat = jax.tree_util.tree_map(
                lambda leaf: leaf.reshape((n_pts, *leaf.shape[2:])),
                state,
            )
            sig_flat = jax.vmap(
                lambda gu, st_pt, x_pt: self._call_committed_stress_pt(gu, st_pt, x_pt, p)
            )(gu_flat, st_flat, xq_flat)
            return sig_flat.reshape(n_elem, n_quad, dim, dim)

        # If the recurrent state dictionary already caches committed stress, read it directly
        # instead of advancing recurrent history a second time.
        if isinstance(state, Mapping):
            for key in ("stress", "committed_stress"):
                if key in state:
                    arr = jnp.asarray(state[key], dtype=jnp.float64)
                    if arr.shape == (n_elem, n_quad, dim, dim):
                        return arr

        _, gf, _ = self.constitutive_update(u_q, grad_u_q, x_q, state, p)
        return gf

    def _infer_plane_strain_nu(self, params: Any) -> jax.Array | None:
        if self.dim != 2 or self.formulation != "plane_strain":
            return None
        p = self._resolve_params(params)
        if isinstance(p, Mapping):
            if "nu" in p:
                return jnp.asarray(p["nu"], dtype=jnp.float64)
            if "log_mu" in p and ("log_lam" in p or "lam" in p):
                lam, mu = _extract_lame_from_mock_params(p, "plane_strain")
                return lam / (2.0 * (lam + mu))
        return None

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        if self._mode == "wrapped_physics":
            assert self._wrapped_physics is not None
            base_specs = dict(self._wrapped_physics.derived_quantities())
            wp = self._wrapped_physics

            def _wrap_spec(bs: DerivedQuantitySpec) -> DerivedQuantitySpec:
                if bs.stateful_evaluator is not None:
                    return DerivedQuantitySpec(
                        name=bs.name,
                        evaluator=lambda u, g, x, p, _b=bs: _b.evaluate(
                            u, g, x, self._resolve_params(p), None
                        ),
                        stateful_evaluator=lambda u, g, x, st, p, _b=bs: _b.evaluate(
                            u, g, x, self._resolve_params(p), st
                        ),
                        description=bs.description,
                    )
                return DerivedQuantitySpec(
                    name=bs.name,
                    evaluator=lambda u, g, x, p, _b=bs: _b.evaluate(
                        u, g, x, self._resolve_params(p), None
                    ),
                    description=bs.description,
                )

            wrapped = {k: _wrap_spec(v) for k, v in base_specs.items()}
            # Ensure standard ML names ("strain", "stress", "von_mises") are always present too.
            if "strain" not in wrapped and "green_lagrange_strain" in wrapped:
                wrapped["strain"] = wrapped["green_lagrange_strain"]
            if "stress" not in wrapped and "first_piola_kirchhoff_stress" in wrapped:
                wrapped["stress"] = wrapped["first_piola_kirchhoff_stress"]
            if "von_mises" not in wrapped and "cauchy_stress" in wrapped:
                cs_spec = wrapped["cauchy_stress"]
                wrapped["von_mises"] = DerivedQuantitySpec(
                    name="von_mises",
                    evaluator=lambda u, g, x, p, _cs=cs_spec: _von_mises_from_stress(
                        _cs.evaluate(u, g, x, p, None), wp.dim
                    ),
                    description="Von Mises equivalent Cauchy stress.",
                )
            wrapped.update(self._extra_derived)
            return wrapped

        def _strain_eval(u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any) -> jax.Array:
            del u_q, x_q, params
            if self.finite_strain:
                eye = jnp.eye(self.dim, dtype=jnp.float64)
                F = eye + grad_u_q
                return 0.5 * (jnp.einsum("eqki,eqkj->eqij", F, F) - eye)
            return 0.5 * (grad_u_q + jnp.swapaxes(grad_u_q, -1, -2))

        if self.is_stateful:
            def _stress_sf(u_q, grad_u_q, x_q, state, params):
                return self._post_commit_stress_stateful(u_q, grad_u_q, x_q, state, params)

            def _vm_sf(u_q, grad_u_q, x_q, state, params):
                sig = _stress_sf(u_q, grad_u_q, x_q, state, params)
                if self.finite_strain:
                    F = jnp.eye(self.dim, dtype=jnp.float64) + grad_u_q
                    sig = _cauchy_from_first_piola(F, sig)
                return _von_mises_from_stress(
                    sig, self.dim, self.formulation, self._infer_plane_strain_nu(params)
                )

            specs: dict[str, DerivedQuantitySpec] = {
                "strain": DerivedQuantitySpec(
                    name="strain",
                    evaluator=_strain_eval,
                    description="Strain tensor at quadrature points.",
                ),
                "stress": DerivedQuantitySpec(
                    name="stress",
                    evaluator=lambda u, g, x, p: _stress_sf(u, g, x, None, p),
                    stateful_evaluator=_stress_sf,
                    description="Constitutive stress tensor at quadrature points.",
                ),
                "von_mises": DerivedQuantitySpec(
                    name="von_mises",
                    evaluator=lambda u, g, x, p: _vm_sf(u, g, x, None, p),
                    stateful_evaluator=_vm_sf,
                    description="Von Mises equivalent scalar stress.",
                ),
            }
            specs.update(self._extra_derived)
            return specs

        def _stress_stateless(u_q, grad_u_q, x_q, params):
            _, gf = self.residual_integrand(u_q, grad_u_q, x_q, params)
            return gf

        def _vm_stateless(u_q, grad_u_q, x_q, params):
            sig = _stress_stateless(u_q, grad_u_q, x_q, params)
            if self.finite_strain:
                F = jnp.eye(self.dim, dtype=jnp.float64) + grad_u_q
                sig = _cauchy_from_first_piola(F, sig)
            return _von_mises_from_stress(
                sig, self.dim, self.formulation, self._infer_plane_strain_nu(params)
            )

        specs = {
            "strain": DerivedQuantitySpec(
                name="strain",
                evaluator=_strain_eval,
                description="Strain tensor at quadrature points.",
            ),
            "stress": DerivedQuantitySpec(
                name="stress",
                evaluator=_stress_stateless,
                description="Work-conjugate stress tensor (sigma or First Piola P).",
            ),
            "von_mises": DerivedQuantitySpec(
                name="von_mises",
                evaluator=_vm_stateless,
                description="Von Mises equivalent scalar stress.",
            ),
        }

        if self._mode == "potential":
            specs["strain_energy_density"] = DerivedQuantitySpec(
                name="strain_energy_density",
                evaluator=lambda u, g, x, p: self.evaluate_energy_density(g, x, p),
                description="Learned/analytical strain energy density.",
            )

        if self.finite_strain:
            specs["deformation_gradient"] = DerivedQuantitySpec(
                name="deformation_gradient",
                evaluator=lambda u, g, x, p: jnp.eye(self.dim, dtype=jnp.float64) + g,
                description="Deformation gradient F = I + grad(u).",
            )
            specs["green_lagrange_strain"] = DerivedQuantitySpec(
                name="green_lagrange_strain",
                evaluator=_strain_eval,
                description="Green-Lagrange strain tensor E = 0.5*(F^T F - I).",
            )
            specs["first_piola_kirchhoff_stress"] = DerivedQuantitySpec(
                name="first_piola_kirchhoff_stress",
                evaluator=_stress_stateless,
                description="First Piola-Kirchhoff stress tensor P = dW/dF.",
            )
            specs["cauchy_stress"] = DerivedQuantitySpec(
                name="cauchy_stress",
                evaluator=lambda u, g, x, p: _cauchy_from_first_piola(
                    jnp.eye(self.dim, dtype=jnp.float64) + g,
                    _stress_stateless(u, g, x, p),
                ),
                description="Cauchy stress tensor sigma = J^{-1} P F^T.",
            )

        specs.update(self._extra_derived)
        return specs


def _extract_lame_from_mock_params(
    model_params: Any,
    formulation: str,
) -> tuple[jax.Array, jax.Array]:
    """Extract ``(lam, mu)`` from mock learned weights ``{log_mu, log_lam}`` or ``{E, nu}``."""
    if isinstance(model_params, Mapping) and "E" in model_params and "nu" in model_params:
        E = jnp.asarray(model_params["E"], dtype=jnp.float64)
        nu = jnp.asarray(model_params["nu"], dtype=jnp.float64)
        mu = E / (2.0 * (1.0 + nu))
        if formulation == "plane_stress":
            lam = E * nu / (1.0 - nu * nu)
        else:
            lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return lam, mu

    mu = jnp.exp(jnp.asarray(model_params["log_mu"], dtype=jnp.float64))
    lam_sign = jnp.asarray(model_params.get("lam_sign", 1.0), dtype=jnp.float64)
    if "lam" in model_params:
        lam = jnp.asarray(model_params["lam"], dtype=jnp.float64)
    else:
        lam = lam_sign * jnp.exp(jnp.asarray(model_params["log_lam"], dtype=jnp.float64))
    return lam, mu


class MockMLConstitutiveModel(MLConstitutiveModel):
    """Mock machine-learned constitutive models wrapping analytical or standard physics laws."""

    @classmethod
    def from_hyperelastic(
        cls,
        E: float,
        nu: float,
        dim: int = 2,
        model: Literal["neo_hookean", "svk", "st_venant_kirchhoff"] = "neo_hookean",
    ) -> MockMLConstitutiveModel:
        """Wrap exact compressible Neo-Hookean or St. Venant-Kirchhoff energy ``W(F; theta)``."""
        if dim not in (2, 3):
            raise ValueError(f"MockMLConstitutiveModel.from_hyperelastic requires dim in (2, 3), got {dim}.")
        if model not in ("neo_hookean", "svk", "st_venant_kirchhoff"):
            raise ValueError(
                f"Unknown model={model!r}; expected 'neo_hookean', 'svk', or 'st_venant_kirchhoff'."
            )

        E_f = float(E)
        nu_f = float(nu)
        if E_f <= 0.0:
            raise ValueError(f"E must be positive, got {E_f}.")
        if not (-1.0 < nu_f < 0.5):
            raise ValueError(f"nu must satisfy -1 < nu < 0.5, got {nu_f}.")

        mu0 = E_f / (2.0 * (1.0 + nu_f))
        lam0 = E_f * nu_f / ((1.0 + nu_f) * (1.0 - 2.0 * nu_f))
        if abs(lam0) > 1e-30:
            default_theta: dict[str, jax.Array] = {
                "log_mu": jnp.asarray(np.log(mu0), dtype=jnp.float64),
                "log_lam": jnp.asarray(np.log(abs(lam0)), dtype=jnp.float64),
            }
            if lam0 < 0.0:
                default_theta["lam_sign"] = jnp.asarray(-1.0, dtype=jnp.float64)
        else:
            default_theta = {
                "log_mu": jnp.asarray(np.log(mu0), dtype=jnp.float64),
                "lam": jnp.asarray(0.0, dtype=jnp.float64),
            }

        dim_f = float(dim)
        eye = jnp.eye(dim, dtype=jnp.float64)
        is_nh = model == "neo_hookean"

        def potential_fn(F: jax.Array, x: jax.Array, theta: Any) -> jax.Array:
            del x
            lam, mu = _extract_lame_from_mock_params(theta, "3d")
            if is_nh:
                J = _det_closed_form(F)
                valid = J > 0.0
                safe_J = jnp.where(valid, J, 1.0)
                log_J = jnp.log(safe_J)
                I1 = jnp.sum(F * F)
                w = 0.5 * mu * (I1 - dim_f) - mu * log_J + 0.5 * lam * (log_J * log_J)
                return jnp.where(valid, w, jnp.nan)

            E_gl = 0.5 * (F.T @ F - eye)
            tr_E = jnp.trace(E_gl)
            return 0.5 * lam * (tr_E * tr_E) + mu * jnp.sum(E_gl * E_gl)

        return cls(
            dim=dim,
            mode="potential",
            default_params=default_theta,
            is_symmetric=True,
            is_stateful=False,
            is_linear=False,
            finite_strain=True,
            formulation="plane_strain" if dim == 2 else "3d",
            potential_fn=potential_fn,
        )

    @classmethod
    def from_linear_elastic(
        cls,
        E: float,
        nu: float,
        dim: int = 2,
        formulation: Literal["plane_strain", "plane_stress", "3d", "1d"] | None = None,
    ) -> MockMLConstitutiveModel:
        """Wrap exact quadratic linear-elastic strain energy ``psi(eps; theta)``."""
        if dim not in (1, 2, 3):
            raise ValueError(f"dim must be 1, 2, or 3; got {dim}.")
        if formulation is None:
            formulation = {1: "1d", 2: "plane_strain", 3: "3d"}[dim]

        valid_forms = {1: ("1d",), 2: ("plane_strain", "plane_stress"), 3: ("3d",)}
        if formulation not in valid_forms[dim]:
            raise ValueError(f"Invalid formulation={formulation!r} for dim={dim}.")

        E_f = float(E)
        nu_f = float(nu)
        if E_f <= 0.0:
            raise ValueError(f"E must be positive, got {E_f}.")
        nu_max = 1.0 if formulation == "plane_stress" else 0.5
        if dim > 1 and not (-1.0 < nu_f < nu_max):
            raise ValueError(f"nu must satisfy -1 < nu < {nu_max}, got {nu_f}.")

        if dim == 1:
            default_theta: dict[str, jax.Array] = {
                "log_E": jnp.asarray(np.log(E_f), dtype=jnp.float64),
            }

            def pot_1d(eps: jax.Array, x: jax.Array, theta: Any) -> jax.Array:
                del x
                e_mod = (
                    jnp.asarray(theta["E"], dtype=jnp.float64)
                    if (isinstance(theta, Mapping) and "E" in theta)
                    else jnp.exp(jnp.asarray(theta["log_E"], dtype=jnp.float64))
                )
                return 0.5 * e_mod * (eps[0, 0] * eps[0, 0])

            return cls(
                dim=1,
                mode="potential",
                default_params=default_theta,
                is_symmetric=True,
                is_stateful=False,
                is_linear=False,
                finite_strain=False,
                formulation="1d",
                potential_fn=pot_1d,
            )

        mu0 = E_f / (2.0 * (1.0 + nu_f))
        if formulation == "plane_stress":
            lam0 = E_f * nu_f / (1.0 - nu_f * nu_f)
        else:
            lam0 = E_f * nu_f / ((1.0 + nu_f) * (1.0 - 2.0 * nu_f))

        if abs(lam0) > 1e-30:
            default_theta = {
                "log_mu": jnp.asarray(np.log(mu0), dtype=jnp.float64),
                "log_lam": jnp.asarray(np.log(abs(lam0)), dtype=jnp.float64),
            }
            if lam0 < 0.0:
                default_theta["lam_sign"] = jnp.asarray(-1.0, dtype=jnp.float64)
        else:
            default_theta = {
                "log_mu": jnp.asarray(np.log(mu0), dtype=jnp.float64),
                "lam": jnp.asarray(0.0, dtype=jnp.float64),
            }

        form_str = formulation

        def pot_nd(eps: jax.Array, x: jax.Array, theta: Any) -> jax.Array:
            del x
            lam, mu = _extract_lame_from_mock_params(theta, form_str)
            tr_e = jnp.trace(eps)
            return 0.5 * lam * (tr_e * tr_e) + mu * jnp.sum(eps * eps)

        return cls(
            dim=dim,
            mode="potential",
            default_params=default_theta,
            is_symmetric=True,
            is_stateful=False,
            is_linear=False,
            finite_strain=False,
            formulation=formulation,
            potential_fn=pot_nd,
        )

    @classmethod
    def from_physics_model(
        cls,
        physics: PhysicsModel,
    ) -> MockMLConstitutiveModel:
        """Wrap any stateless or stateful continuum ``PhysicsModel`` as an ``MLConstitutiveModel``."""
        if physics.uses_element_kernel:
            raise ValueError(
                "MockMLConstitutiveModel.from_physics_model requires a continuum PhysicsModel "
                "(uses_element_kernel=False)."
            )
        if physics.n_components != physics.dim:
            raise ValueError(
                f"Constitutive wrapper expects n_components == dim ({physics.dim}), "
                f"got n_components={physics.n_components}."
            )
        return cls(
            dim=physics.dim,
            mode="wrapped_physics",
            default_params=physics.default_params(),
            is_symmetric=physics.is_symmetric,
            is_stateful=physics.is_stateful,
            is_linear=False,
            finite_strain="first_piola_kirchhoff_stress" in physics.derived_quantities(),
            formulation=getattr(physics, "formulation", None),
            wrapped_physics=physics,
        )
