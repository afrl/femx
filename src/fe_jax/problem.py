"""High-level multi-physics Problem, SolverConfig, and Solution abstractions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .fem.assembly import (
    assemble_element_stiffness,
    assemble_external_load,
    assemble_internal_residual,
    assemble_residual,
    assemble_tangent_csr,
    extract_nodal_diagonal_blocks,
    make_matrix_free_operator,
)
from .fem.bcs import (
    CompiledDirichletBC,
    ConstraintSystem,
    DirichletBC,
    MultiPointConstraint,
    NeumannBC,
    PeriodicBC,
    compile_dirichlet_bcs,
)
from .fem.fields import FieldOutput
from .fem.space import FunctionSpace
from .mesh.io import write_vtu
from .physics.base import PhysicsModel
from .solvers.linear import (
    LinearMethod,
    LinearSolveInfo,
    LinearSolverConfig,
    OperatorType,
    PreconditionerType,
    build_preconditioner,
    resolve_solver_choices,
    solve_cg,
    solve_direct,
    solve_gmres,
    solve_linear,
)
from .solvers.nonlinear import (
    NonlinearSolveInfo,
    NonlinearSolverConfig,
    newton_solve,
)
from .solvers.preconditioners import SmoothedAggregationAMG
from .solvers.sparse import CSRMatrix, apply_dirichlet_csr


@dataclass(frozen=True)
class SolverConfig:
    """Unified user-facing configuration for linear and nonlinear GPU solves."""

    method: LinearMethod = "auto"
    preconditioner: PreconditionerType = "auto"
    operator: OperatorType = "csr"
    rtol: float = 1e-10
    atol: float = 1e-12
    max_iter: int = 2000
    gmres_restart: int = 40
    nonlinear_max_iter: int = 25
    nonlinear_rtol: float = 1e-9
    nonlinear_atol: float = 1e-10
    line_search: bool = True
    line_search_c: float = 1e-4
    line_search_max_steps: int = 12

    def to_linear_config(self) -> LinearSolverConfig:
        return LinearSolverConfig(
            method=self.method,
            preconditioner=self.preconditioner,
            operator=self.operator,
            rtol=self.rtol,
            atol=self.atol,
            max_iter=self.max_iter,
            gmres_restart=self.gmres_restart,
        )

    def to_nonlinear_config(self) -> NonlinearSolverConfig:
        return NonlinearSolverConfig(
            max_iter=self.nonlinear_max_iter,
            rtol=self.nonlinear_rtol,
            atol=self.nonlinear_atol,
            line_search=self.line_search,
            line_search_c=self.line_search_c,
            line_search_max_steps=self.line_search_max_steps,
            linear=self.to_linear_config(),
        )


@dataclass(frozen=True)
class Solution:
    """Solved finite element primary field with derived-quantity evaluation and error norms."""

    u_flat: jax.Array
    space: FunctionSpace
    physics: PhysicsModel
    params: Any
    residual_norm: float
    solver_info: LinearSolveInfo | NonlinearSolveInfo

    @property
    def u(self) -> jax.Array:
        """Nodal primary field of shape ``(V, U)`` (consistent across scalar and vector physics)."""
        return self.u_flat.reshape(self.space.n_nodes, self.space.n_components)

    @property
    def available_derived(self) -> tuple[str, ...]:
        """Names of all derived quantities registered on ``self.physics``."""
        return tuple(self.physics.derived_quantities().keys())

    def _quadrature_primary_fields(self) -> tuple[jax.Array, jax.Array]:
        geom = self.space.geometry
        u_e = self.u[self.space.cells]  # (E, N, U)
        u_q = jnp.einsum("qn,enu->equ", geom.phi, u_e)
        grad_u_q = jnp.einsum("eqnd,enu->equd", geom.dphi_dx, u_e)
        return u_q, grad_u_q

    def compute_derived(self, name: str) -> FieldOutput:
        """Evaluate derived quantity ``name`` at quadrature points and return a :class:`FieldOutput`."""
        specs = self.physics.derived_quantities()
        if name not in specs:
            raise KeyError(
                f"Unknown derived quantity {name!r} for {type(self.physics).__name__}. "
                f"Available: {tuple(specs.keys())}."
            )
        u_q, grad_u_q = self._quadrature_primary_fields()
        geom = self.space.geometry
        vals = specs[name].evaluator(u_q, grad_u_q, geom.x_q, self.params)
        return FieldOutput(
            name=name,
            quadrature_values=vals,
            quadrature_coords=geom.x_q,
            JxW=geom.JxW,
            space=self.space,
        )

    def compute_all_derived(self) -> dict[str, FieldOutput]:
        """Evaluate every derived quantity registered on ``self.physics``."""
        specs = self.physics.derived_quantities()
        u_q, grad_u_q = self._quadrature_primary_fields()
        geom = self.space.geometry
        return {
            name: FieldOutput(
                name=name,
                quadrature_values=spec.evaluator(u_q, grad_u_q, geom.x_q, self.params),
                quadrature_coords=geom.x_q,
                JxW=geom.JxW,
                space=self.space,
            )
            for name, spec in specs.items()
        }

    def l2_error(self, exact_fn: Callable[[jax.Array], Any]) -> float:
        """Compute exact quadrature $L^2(\\Omega)$ error of primary field against ``exact_fn(x)``."""
        u_q, _ = self._quadrature_primary_fields()
        geom = self.space.geometry
        n_elem, n_quad, dim = geom.x_q.shape
        u_comp = self.space.n_components

        x_flat = geom.x_q.reshape(n_elem * n_quad, dim)
        exact = jnp.asarray(exact_fn(x_flat), dtype=jnp.float64)
        if u_comp == 1:
            if exact.shape == (n_elem * n_quad,):
                exact = exact.reshape(n_elem, n_quad, 1)
            elif exact.shape == (n_elem * n_quad, 1):
                exact = exact.reshape(n_elem, n_quad, 1)
            else:
                raise ValueError(
                    f"Scalar exact_fn must return ({n_elem * n_quad},) or "
                    f"({n_elem * n_quad}, 1), got {exact.shape}."
                )
        else:
            if exact.shape != (n_elem * n_quad, u_comp):
                raise ValueError(
                    f"Vector exact_fn must return ({n_elem * n_quad}, {u_comp}), got {exact.shape}."
                )
            exact = exact.reshape(n_elem, n_quad, u_comp)

        diff = u_q - exact
        sq = jnp.sum(diff * diff, axis=-1)
        return float(jnp.sqrt(jnp.sum(sq * geom.JxW)))

    def h1_seminorm_error(self, exact_grad_fn: Callable[[jax.Array], Any]) -> float:
        """Compute exact quadrature $H^1(\\Omega)$ seminorm error ``||grad(u_h - u)||_{L2}``."""
        _, grad_u_q = self._quadrature_primary_fields()
        geom = self.space.geometry
        n_elem, n_quad, dim = geom.x_q.shape
        u_comp = self.space.n_components

        x_flat = geom.x_q.reshape(n_elem * n_quad, dim)
        exact_g = jnp.asarray(exact_grad_fn(x_flat), dtype=jnp.float64)
        if u_comp == 1:
            if exact_g.shape == (n_elem * n_quad, dim):
                exact_g = exact_g.reshape(n_elem, n_quad, 1, dim)
            elif exact_g.shape == (n_elem * n_quad, 1, dim):
                exact_g = exact_g.reshape(n_elem, n_quad, 1, dim)
            elif dim == 1 and exact_g.shape == (n_elem * n_quad,):
                exact_g = exact_g.reshape(n_elem, n_quad, 1, 1)
            else:
                raise ValueError(
                    f"Scalar exact_grad_fn must return ({n_elem * n_quad}, {dim}) or "
                    f"({n_elem * n_quad}, 1, {dim}), got {exact_g.shape}."
                )
        else:
            if exact_g.shape != (n_elem * n_quad, u_comp, dim):
                raise ValueError(
                    f"Vector exact_grad_fn must return ({n_elem * n_quad}, {u_comp}, {dim}), "
                    f"got {exact_g.shape}."
                )
            exact_g = exact_g.reshape(n_elem, n_quad, u_comp, dim)

        diff = grad_u_q - exact_g
        sq = jnp.sum(diff * diff, axis=(-2, -1))
        return float(jnp.sqrt(jnp.sum(sq * geom.JxW)))

    def export_vtu(
        self,
        path: str | Path,
        derived: Sequence[str] = (),
        nodal_projection: Literal["lumped_l2", "consistent_l2"] = "lumped_l2",
    ) -> None:
        """Export primary field and selected derived quantities to a VTU file (optional ``meshio``)."""
        u_np = np.asarray(self.u, dtype=np.float64)
        point_data: dict[str, np.ndarray] = {
            "u": u_np[:, 0] if self.space.n_components == 1 else u_np
        }
        cell_data: dict[str, np.ndarray] = {}

        for name in derived:
            fo = self.compute_derived(name)
            nodal = np.asarray(fo.nodal_values(method=nodal_projection), dtype=np.float64)
            cell = np.asarray(fo.cell_values, dtype=np.float64)
            if nodal.ndim > 2:
                nodal = nodal.reshape(self.space.n_nodes, -1)
            if cell.ndim > 2:
                cell = cell.reshape(self.space.n_elements, -1)
            point_data[name] = nodal
            cell_data[f"{name}_cell"] = cell

        write_vtu(
            path,
            self.space.mesh,
            point_data=point_data,
            cell_data=cell_data or None,
        )


def _solve_csr_with_prec(
    K_bc: CSRMatrix,
    b_mod: jax.Array,
    prec: Any,
    method: str,
    prec_name: str,
    lin_cfg: LinearSolverConfig,
    x0: jax.Array | None = None,
) -> tuple[jax.Array, LinearSolveInfo]:
    if method == "cg":
        return solve_cg(
            K_bc.matvec,
            b_mod,
            x0=x0,
            M=prec,
            rtol=lin_cfg.rtol,
            atol=lin_cfg.atol,
            max_iter=lin_cfg.max_iter,
            preconditioner_name=prec_name,
        )
    if method == "gmres":
        return solve_gmres(
            K_bc.matvec,
            b_mod,
            x0=x0,
            M=prec,
            rtol=lin_cfg.rtol,
            atol=lin_cfg.atol,
            restart=lin_cfg.gmres_restart,
            max_iter=lin_cfg.max_iter,
            transpose_matvec=K_bc.rmatvec,
            preconditioner_name=prec_name,
        )
    raise ValueError(f"Unsupported iterative method: {method!r}")


class Problem:
    """Physics-agnostic finite element boundary value problem.

    Combines a :class:`FunctionSpace`, a :class:`PhysicsModel`, boundary
    conditions (:class:`DirichletBC`, :class:`NeumannBC`), optional volumetric
    ``body_force``, and optional linear constraints (:class:`PeriodicBC`,
    :class:`MultiPointConstraint`).
    """

    def __init__(
        self,
        space: FunctionSpace,
        physics: PhysicsModel,
        dirichlet_bcs: Sequence[DirichletBC] = (),
        neumann_bcs: Sequence[NeumannBC] = (),
        body_force: Any = None,
        constraints: Sequence[MultiPointConstraint | PeriodicBC] | None = None,
    ) -> None:
        if space.n_components != physics.n_components:
            raise ValueError(
                f"FunctionSpace n_components ({space.n_components}) does not match "
                f"physics n_components ({physics.n_components})."
            )
        if space.dim != physics.dim:
            raise ValueError(
                f"FunctionSpace dim ({space.dim}) does not match physics dim ({physics.dim})."
            )

        self.space = space
        self.physics = physics
        self.dirichlet_bcs = tuple(dirichlet_bcs)
        self.neumann_bcs = tuple(neumann_bcs)
        self.body_force = body_force
        self.constraints = () if constraints is None else tuple(constraints)

        self._dirichlet: CompiledDirichletBC = compile_dirichlet_bcs(
            space, self.dirichlet_bcs
        )
        self._constraint_system: ConstraintSystem | None = (
            ConstraintSystem.from_bcs(space, self.dirichlet_bcs, self.constraints)
            if self.constraints
            else None
        )
        self._external_load: jax.Array = assemble_external_load(
            space, body_force=body_force, neumann_bcs=self.neumann_bcs
        )

        # Caches for JIT-compiled GPU kernels and reused linear operators.
        self._jit_cache: dict[tuple[Any, ...], Callable[..., Any]] = {}
        self._operator_cache: dict[tuple[Any, ...], Any] = {}
        self._empty_x0: jax.Array = jnp.zeros((1,), dtype=jnp.float64)
        self._has_nonzero_dirichlet: bool = (
            self._dirichlet.n_constrained > 0
            and bool(jnp.any(self._dirichlet.values != 0.0))
        )

    @property
    def compiled_dirichlet(self) -> CompiledDirichletBC:
        return self._dirichlet

    @property
    def constraint_system(self) -> ConstraintSystem | None:
        return self._constraint_system

    @property
    def external_load(self) -> jax.Array:
        return self._external_load

    def assemble_system(
        self,
        params: Any = None,
        u: jax.Array | None = None,
    ) -> tuple[CSRMatrix, jax.Array]:
        """Assemble constrained global linear system ``(K, rhs)`` on GPU."""
        p = self.physics.default_params() if params is None else params
        cs = self._constraint_system

        if cs is not None:
            if self.physics.is_linear:
                K_raw = assemble_tangent_csr(self.space, self.physics, None, p)
                K_red = cs.reduce_matrix_csr(K_raw)
                b_red = cs.restrict_residual(self._external_load - K_raw.matvec(cs.g))
                return K_red, b_red
            u_vec = cs.g if u is None else jnp.asarray(u, dtype=jnp.float64)
            K_raw = assemble_tangent_csr(self.space, self.physics, u_vec, p)
            K_red = cs.reduce_matrix_csr(K_raw)
            r_full = assemble_residual(
                self.space, self.physics, u_vec, p, external_load=self._external_load
            )
            return K_red, -cs.restrict_residual(r_full)

        mask = self._dirichlet.constrained_mask
        g_full = self._dirichlet.full_values
        pattern = self.space.sparsity_pattern

        if self.physics.is_linear:
            K_raw = assemble_tangent_csr(self.space, self.physics, None, p)
            K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
            b_mod = jnp.where(
                mask, g_full, self._external_load - K_raw.matvec(g_full)
            )
            return K_bc, b_mod

        u_vec = (
            g_full
            if u is None
            else jnp.where(mask, g_full, jnp.asarray(u, dtype=jnp.float64))
        )
        K_raw = assemble_tangent_csr(self.space, self.physics, u_vec, p)
        K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
        r_raw = assemble_residual(
            self.space, self.physics, u_vec, p, external_load=self._external_load
        )
        r_bc = jnp.where(mask, u_vec - g_full, r_raw)
        return K_bc, -r_bc

    def _get_linear_csr_fused_jit(
        self,
        method: str,
        prec_name: str,
        lin_cfg: LinearSolverConfig,
        has_x0: bool,
    ) -> Callable[..., tuple[jax.Array, LinearSolveInfo]]:
        key = (
            "lin_csr_fused",
            method,
            prec_name,
            lin_cfg.rtol,
            lin_cfg.atol,
            lin_cfg.max_iter,
            lin_cfg.gmres_restart,
            has_x0,
        )
        fn = self._jit_cache.get(key)
        if fn is not None:
            return fn

        pattern = self.space.sparsity_pattern
        u_comp = self.space.n_components
        sym = self.physics.is_symmetric
        has_nz_dir = self._has_nonzero_dirichlet

        @jax.jit
        def _fused(p, ext_load, g_full, mask, x0):
            K_raw = assemble_tangent_csr(self.space, self.physics, None, p)
            K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
            rhs_free = ext_load - K_raw.matvec(g_full) if has_nz_dir else ext_load
            # Exact Dirichlet lifting: solve K_bc @ du = b_lift with b_lift[mask] = 0
            # so ||b_lift||_2 is strictly free-DOF scaled across all material scales E.
            b_lift = jnp.where(mask, 0.0, rhs_free)
            x0_lift = jnp.where(mask, 0.0, x0 - g_full) if has_x0 else None
            if method == "direct":
                du, info = solve_direct(K_bc, b_lift, symmetric=sym)
            else:
                prec = build_preconditioner(
                    prec_name,
                    K_bc,
                    block_size=u_comp,
                    diag_idx=pattern.diag_idx,
                    rows=pattern.rows,
                    constrained_mask=mask,
                )
                du, info = _solve_csr_with_prec(
                    K_bc, b_lift, prec, method, prec_name, lin_cfg, x0=x0_lift
                )
            return jnp.where(mask, g_full, du), info

        self._jit_cache[key] = _fused
        return _fused

    def _get_linear_csr_assemble_jit(self) -> Callable[..., tuple[CSRMatrix, CSRMatrix, jax.Array]]:
        key = ("lin_csr_assemble",)
        fn = self._jit_cache.get(key)
        if fn is not None:
            return fn

        pattern = self.space.sparsity_pattern
        has_nz_dir = self._has_nonzero_dirichlet

        @jax.jit
        def _assemble(p, ext_load, g_full, mask):
            K_raw = assemble_tangent_csr(self.space, self.physics, None, p)
            K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
            rhs_free = ext_load - K_raw.matvec(g_full) if has_nz_dir else ext_load
            b_lift = jnp.where(mask, 0.0, rhs_free)
            return K_raw, K_bc, b_lift

        self._jit_cache[key] = _assemble
        return _assemble

    def _get_csr_solve_only_jit(
        self,
        method: str,
        prec_name: str,
        lin_cfg: LinearSolverConfig,
        has_x0: bool,
    ) -> Callable[..., tuple[jax.Array, LinearSolveInfo]]:
        key = (
            "csr_solve_only",
            method,
            prec_name,
            lin_cfg.rtol,
            lin_cfg.atol,
            lin_cfg.max_iter,
            lin_cfg.gmres_restart,
            has_x0,
        )
        fn = self._jit_cache.get(key)
        if fn is not None:
            return fn

        sym = self.physics.is_symmetric

        @jax.jit
        def _solve_only(K_bc, b_lift, prec, g_full, mask, x0):
            x0_lift = jnp.where(mask, 0.0, x0 - g_full) if has_x0 else None
            if method == "direct":
                du, info = solve_direct(K_bc, b_lift, symmetric=sym)
            else:
                du, info = _solve_csr_with_prec(
                    K_bc, b_lift, prec, method, prec_name, lin_cfg, x0=x0_lift
                )
            return jnp.where(mask, g_full, du), info

        self._jit_cache[key] = _solve_only
        return _solve_only

    def _get_linear_mf_fused_jit(
        self,
        method: str,
        prec_name: str,
        lin_cfg: LinearSolverConfig,
        has_x0: bool,
    ) -> Callable[..., tuple[jax.Array, LinearSolveInfo]]:
        key = (
            "lin_mf_fused",
            method,
            prec_name,
            lin_cfg.rtol,
            lin_cfg.atol,
            lin_cfg.max_iter,
            lin_cfg.gmres_restart,
            has_x0,
        )
        fn = self._jit_cache.get(key)
        if fn is not None:
            return fn

        u_comp = self.space.n_components
        n_nodes = self.space.n_nodes
        cells = self.space.cells
        has_nz_dir = self._has_nonzero_dirichlet

        @jax.jit
        def _fused_mf(p, ext_load, g_full, mask, x0):
            matvec = make_matrix_free_operator(self.space, self.physics, None, p, mask)
            rhs_free = (
                ext_load - assemble_internal_residual(self.space, self.physics, g_full, p)
                if has_nz_dir
                else ext_load
            )
            b_lift = jnp.where(mask, 0.0, rhs_free)
            x0_lift = jnp.where(mask, 0.0, x0 - g_full) if has_x0 else None

            nodal_blocks = None
            diag = None
            if prec_name in ("jacobi", "block_jacobi", "chebyshev"):
                K_e = assemble_element_stiffness(self.space, self.physics, None, p)
                nodal_blocks = extract_nodal_diagonal_blocks(
                    K_e, cells, n_nodes, u_comp, constrained_mask=mask
                )
                diag = jnp.diagonal(nodal_blocks, axis1=1, axis2=2).ravel()

            prec = build_preconditioner(
                prec_name,
                matvec,
                block_size=u_comp,
                diag=diag,
                nodal_blocks=nodal_blocks,
                constrained_mask=mask,
            )
            if method == "cg":
                du, info = solve_cg(
                    matvec,
                    b_lift,
                    x0=x0_lift,
                    M=prec,
                    rtol=lin_cfg.rtol,
                    atol=lin_cfg.atol,
                    max_iter=lin_cfg.max_iter,
                    preconditioner_name=prec_name,
                )
            else:
                du, info = solve_gmres(
                    matvec,
                    b_lift,
                    x0=x0_lift,
                    M=prec,
                    rtol=lin_cfg.rtol,
                    atol=lin_cfg.atol,
                    restart=lin_cfg.gmres_restart,
                    max_iter=lin_cfg.max_iter,
                    preconditioner_name=prec_name,
                )
            return jnp.where(mask, g_full, du), info

        self._jit_cache[key] = _fused_mf
        return _fused_mf

    def _solve_linear_standard(
        self,
        cfg: SolverConfig,
        params: Any,
        u0: jax.Array | None,
        reuse_operator: bool,
        use_default_params: bool,
    ) -> tuple[jax.Array, LinearSolveInfo]:
        lin_cfg = cfg.to_linear_config()
        mask = self._dirichlet.constrained_mask
        g_full = self._dirichlet.full_values
        ext_load = self._external_load
        is_csr = cfg.operator == "csr"
        u_comp = self.space.n_components

        method, prec_name = resolve_solver_choices(
            n_dofs=self.space.n_dofs,
            config=lin_cfg,
            is_csr=is_csr,
            symmetric=self.physics.is_symmetric,
            block_size=u_comp,
            has_diag=True,
            has_nodal_blocks=(u_comp > 1),
            reuse_operator=reuse_operator,
            traced=False,
        )

        has_x0 = u0 is not None
        x0_arr = jnp.asarray(u0, dtype=jnp.float64) if has_x0 else self._empty_x0

        if not is_csr:
            fused_mf = self._get_linear_mf_fused_jit(method, prec_name, lin_cfg, has_x0)
            return fused_mf(params, ext_load, g_full, mask, x0_arr)

        if prec_name == "amg" or (reuse_operator and use_default_params):
            op_key = (method, prec_name)
            cached = self._operator_cache.get(op_key) if (reuse_operator and use_default_params) else None
            if cached is not None:
                K_raw, K_bc, b_lift, prec = cached
            else:
                assemble_fn = self._get_linear_csr_assemble_jit()
                K_raw, K_bc, b_lift = assemble_fn(params, ext_load, g_full, mask)
                if method == "direct":
                    prec = None
                elif prec_name == "amg":
                    prec = SmoothedAggregationAMG.from_csr(
                        K_bc,
                        block_size=u_comp,
                        constrained_mask=mask,
                    )
                else:
                    pattern = self.space.sparsity_pattern
                    prec = build_preconditioner(
                        prec_name,
                        K_bc,
                        block_size=u_comp,
                        diag_idx=pattern.diag_idx,
                        rows=pattern.rows,
                        constrained_mask=mask,
                    )
                if reuse_operator and use_default_params:
                    self._operator_cache[op_key] = (K_raw, K_bc, b_lift, prec)

            solve_only = self._get_csr_solve_only_jit(method, prec_name, lin_cfg, has_x0)
            return solve_only(K_bc, b_lift, prec, g_full, mask, x0_arr)

        fused = self._get_linear_csr_fused_jit(method, prec_name, lin_cfg, has_x0)
        return fused(params, ext_load, g_full, mask, x0_arr)

    def _solve_linear_constrained(
        self,
        cfg: SolverConfig,
        params: Any,
        u0: jax.Array | None,
        reuse_operator: bool,
        use_default_params: bool,
    ) -> tuple[jax.Array, LinearSolveInfo]:
        assert self._constraint_system is not None
        cs = self._constraint_system
        lin_cfg = cfg.to_linear_config()

        if cfg.operator == "csr":
            op_key = ("constrained_csr", cfg.method, cfg.preconditioner)
            cached = (
                self._operator_cache.get(op_key)
                if (reuse_operator and use_default_params)
                else None
            )
            if cached is not None:
                K_raw, K_red, prec = cached
            else:
                K_raw = assemble_tangent_csr(self.space, self.physics, None, params)
                K_red = cs.reduce_matrix_csr(K_raw)
                method_r, prec_r = resolve_solver_choices(
                    n_dofs=cs.n_reduced,
                    config=lin_cfg,
                    is_csr=True,
                    symmetric=self.physics.is_symmetric,
                    block_size=1,
                    has_diag=True,
                    has_nodal_blocks=False,
                    reuse_operator=reuse_operator,
                    traced=False,
                )
                prec = (
                    None
                    if method_r == "direct"
                    else build_preconditioner(prec_r, K_red, block_size=1)
                )
                if reuse_operator and use_default_params:
                    self._operator_cache[op_key] = (K_raw, K_red, prec)

            b_red = cs.restrict_residual(self._external_load - K_raw.matvec(cs.g))
            x0_red = None if u0 is None else cs.reduce_initial_guess(jnp.asarray(u0, dtype=jnp.float64))
            u_red, info = solve_linear(
                K_red,
                b_red,
                lin_cfg,
                x0=x0_red,
                preconditioner=prec,
                symmetric=self.physics.is_symmetric,
                block_size=1,
                reuse_operator=reuse_operator,
            )
            return cs.prolongate(u_red), info

        # Matrix-free constrained linear solve.
        full_mv = make_matrix_free_operator(self.space, self.physics, None, params, None)
        red_mv = cs.reduce_matvec(full_mv)
        r_g = assemble_internal_residual(self.space, self.physics, cs.g, params)
        b_red = cs.restrict_residual(self._external_load - r_g)
        x0_red = None if u0 is None else cs.reduce_initial_guess(jnp.asarray(u0, dtype=jnp.float64))
        u_red, info = solve_linear(
            red_mv,
            b_red,
            lin_cfg,
            x0=x0_red,
            symmetric=self.physics.is_symmetric,
            block_size=1,
        )
        return cs.prolongate(u_red), info

    def _solve_nonlinear_standard(
        self,
        cfg: SolverConfig,
        params: Any,
        u0: jax.Array | None,
        *,
        ad_safe: bool = False,
    ) -> tuple[jax.Array, NonlinearSolveInfo]:
        mask = self._dirichlet.constrained_mask
        g_full = self._dirichlet.full_values
        ext_load = self._external_load
        u_comp = self.space.n_components
        nl_cfg = cfg.to_nonlinear_config()
        lin_cfg = nl_cfg.linear
        pattern = self.space.sparsity_pattern if lin_cfg.operator == "csr" else None
        if ad_safe and lin_cfg.preconditioner == "amg":
            lin_cfg = LinearSolverConfig(
                method=lin_cfg.method,
                preconditioner="auto",
                operator=lin_cfg.operator,
                rtol=lin_cfg.rtol,
                atol=lin_cfg.atol,
                max_iter=lin_cfg.max_iter,
                gmres_restart=lin_cfg.gmres_restart,
            )

        u0_raw = self.space.zeros() if u0 is None else jnp.asarray(u0, dtype=jnp.float64)
        u0_proj = jnp.where(mask, g_full, u0_raw)

        # Using u_eff = where(mask, g_full, u) ensures the exact Jacobian of residual_bc
        # is identically the symmetric K_bc = apply_dirichlet_csr(K, pattern, mask)
        # even under non-homogeneous Dirichlet BCs (essential for symmetric IFT AD!).
        def residual_bc(u: jax.Array, p_in: Any) -> jax.Array:
            u_eff = jnp.where(mask, g_full, u)
            r_raw = assemble_residual(
                self.space, self.physics, u_eff, p_in, external_load=ext_load
            )
            return jnp.where(mask, u - g_full, r_raw)

        def tangent_solve_fn(
            u: jax.Array, p_in: Any, rhs: jax.Array, *, transpose: bool = False
        ) -> tuple[jax.Array, LinearSolveInfo]:
            u_eff = jnp.where(mask, g_full, u)
            if lin_cfg.operator == "csr":
                assert pattern is not None
                K_raw = assemble_tangent_csr(self.space, self.physics, u_eff, p_in)
                K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
                if transpose and not self.physics.is_symmetric:
                    if lin_cfg.method == "direct":
                        return solve_direct(K_bc.todense().T, rhs, symmetric=False)
                    return solve_linear(
                        K_bc.rmatvec,
                        rhs,
                        lin_cfg,
                        symmetric=False,
                        block_size=u_comp,
                        diag=K_bc.diagonal(diag_idx=pattern.diag_idx),
                        constrained_mask=mask,
                        transpose_matvec=K_bc.matvec,
                    )
                return solve_linear(
                    K_bc,
                    rhs,
                    lin_cfg,
                    symmetric=self.physics.is_symmetric,
                    block_size=u_comp,
                    diag_idx=pattern.diag_idx,
                    rows=pattern.rows,
                    constrained_mask=mask,
                    transpose_matvec=K_bc.rmatvec,
                )

            matvec = make_matrix_free_operator(self.space, self.physics, u_eff, p_in, mask)
            K_e = assemble_element_stiffness(self.space, self.physics, u_eff, p_in)
            nodal_blocks = extract_nodal_diagonal_blocks(
                K_e, self.space.cells, self.space.n_nodes, u_comp, constrained_mask=mask
            )
            diag = jnp.diagonal(nodal_blocks, axis1=1, axis2=2).ravel()
            op = matvec
            if transpose and not self.physics.is_symmetric:
                zero_v = jnp.zeros_like(rhs)
                op = lambda v: jax.linear_transpose(matvec, zero_v)(v)[0]
            return solve_linear(
                op,
                rhs,
                lin_cfg,
                symmetric=self.physics.is_symmetric,
                block_size=u_comp,
                diag=diag,
                nodal_blocks=nodal_blocks,
                constrained_mask=mask,
            )

        return newton_solve(
            residual_bc,
            tangent_solve_fn,
            u0_proj,
            params,
            nl_cfg,
            symmetric=self.physics.is_symmetric,
        )

    def _solve_nonlinear_constrained(
        self,
        cfg: SolverConfig,
        params: Any,
        u0: jax.Array | None,
        *,
        ad_safe: bool = False,
        T_dense: jax.Array | None = None,
    ) -> tuple[jax.Array, NonlinearSolveInfo]:
        assert self._constraint_system is not None
        cs = self._constraint_system
        nl_cfg = cfg.to_nonlinear_config()
        lin_cfg = nl_cfg.linear
        ext_load = self._external_load

        u0_full = self.space.zeros() if u0 is None else jnp.asarray(u0, dtype=jnp.float64)
        u0_red = cs.reduce_initial_guess(u0_full)

        def residual_red(u_red: jax.Array, p_in: Any) -> jax.Array:
            u_full = cs.prolongate(u_red)
            r_full = assemble_residual(
                self.space, self.physics, u_full, p_in, external_load=ext_load
            )
            return cs.restrict_residual(r_full)

        def tangent_solve_red(
            u_red: jax.Array, p_in: Any, rhs: jax.Array, *, transpose: bool = False
        ) -> tuple[jax.Array, LinearSolveInfo]:
            u_full = cs.prolongate(u_red)
            if lin_cfg.operator == "csr" and not ad_safe:
                K_raw = assemble_tangent_csr(self.space, self.physics, u_full, p_in)
                K_red = cs.reduce_matrix_csr(K_raw)
                if transpose and not self.physics.is_symmetric:
                    if lin_cfg.method == "direct":
                        return solve_direct(K_red.todense().T, rhs, symmetric=False)
                    return solve_linear(
                        K_red.rmatvec,
                        rhs,
                        lin_cfg,
                        symmetric=False,
                        block_size=1,
                        diag=K_red.diagonal(),
                        transpose_matvec=K_red.matvec,
                    )
                return solve_linear(
                    K_red,
                    rhs,
                    lin_cfg,
                    symmetric=self.physics.is_symmetric,
                    block_size=1,
                    transpose_matvec=K_red.rmatvec,
                )

            if ad_safe and lin_cfg.method == "direct" and lin_cfg.operator == "csr":
                K_raw = assemble_tangent_csr(self.space, self.physics, u_full, p_in)
                T_mat = cs.T.todense() if T_dense is None else T_dense
                K_red_dense = T_mat.T @ (K_raw.todense() @ T_mat)
                if transpose and not self.physics.is_symmetric:
                    K_red_dense = K_red_dense.T
                return solve_direct(
                    K_red_dense, rhs, symmetric=self.physics.is_symmetric
                )

            full_mv = make_matrix_free_operator(self.space, self.physics, u_full, p_in, None)
            red_mv = cs.reduce_matvec(full_mv)
            op = red_mv
            if transpose and not self.physics.is_symmetric:
                zero_v = jnp.zeros_like(rhs)
                op = lambda v: jax.linear_transpose(red_mv, zero_v)(v)[0]
            return solve_linear(
                op,
                rhs,
                lin_cfg,
                symmetric=self.physics.is_symmetric,
                block_size=1,
            )

        u_red_star, info = newton_solve(
            residual_red,
            tangent_solve_red,
            u0_red,
            params,
            nl_cfg,
            symmetric=self.physics.is_symmetric,
        )
        return cs.prolongate(u_red_star), info

    def solve(
        self,
        solver: SolverConfig | None = None,
        *,
        params: Any = None,
        u0: jax.Array | None = None,
        reuse_operator: bool = False,
    ) -> Solution:
        """Solve the boundary value problem on GPU and return a :class:`Solution`."""
        cfg = SolverConfig() if solver is None else solver
        use_default_params = params is None
        p = self.physics.default_params() if use_default_params else params

        if self.physics.is_linear:
            if self._constraint_system is not None:
                u_sol, info = self._solve_linear_constrained(
                    cfg, p, u0, reuse_operator, use_default_params
                )
            else:
                u_sol, info = self._solve_linear_standard(
                    cfg, p, u0, reuse_operator, use_default_params
                )
        else:
            if self._constraint_system is not None:
                u_sol, info = self._solve_nonlinear_constrained(cfg, p, u0, ad_safe=False)
            else:
                u_sol, info = self._solve_nonlinear_standard(cfg, p, u0, ad_safe=False)

        return Solution(
            u_flat=u_sol,
            space=self.space,
            physics=self.physics,
            params=p,
            residual_norm=float(info.residual_norm),
            solver_info=info,
        )

    def differentiable_solve(
        self,
        solver: SolverConfig | None = None,
    ) -> Callable[[Any], jax.Array]:
        """Return a pure ``params -> u_flat`` callable compatible with ``jax.jit``, ``jax.grad``, and ``jax.jacfwd``.

        Automatically enforces 100% JAX-traceable on-device preconditioners so
        forward and reverse automatic differentiation never hit host transfers.
        """
        cfg = SolverConfig() if solver is None else solver
        if cfg.preconditioner == "amg":
            cfg = SolverConfig(
                method=cfg.method,
                preconditioner="auto",
                operator=cfg.operator,
                rtol=cfg.rtol,
                atol=cfg.atol,
                max_iter=cfg.max_iter,
                gmres_restart=cfg.gmres_restart,
                nonlinear_max_iter=cfg.nonlinear_max_iter,
                nonlinear_rtol=cfg.nonlinear_rtol,
                nonlinear_atol=cfg.nonlinear_atol,
                line_search=cfg.line_search,
                line_search_c=cfg.line_search_c,
                line_search_max_steps=cfg.line_search_max_steps,
            )

        lin_cfg = cfg.to_linear_config()
        mask = self._dirichlet.constrained_mask
        g_full = self._dirichlet.full_values
        ext_load = self._external_load
        u_comp = self.space.n_components
        cs = self._constraint_system

        if self.physics.is_linear:
            if cs is not None:
                # Eagerly materialize lazy sparsity pattern outside @jax.jit to avoid tracer leaks.
                _ = self.space.sparsity_pattern
                use_direct_dense = lin_cfg.method == "direct" and lin_cfg.operator == "csr"
                T_dense = cs.T.todense() if use_direct_dense else None

                @jax.jit
                def _solve_lin_constrained(params: Any) -> jax.Array:
                    K_raw = assemble_tangent_csr(self.space, self.physics, None, params)
                    b_red = cs.restrict_residual(ext_load - K_raw.matvec(cs.g))
                    if use_direct_dense:
                        assert T_dense is not None
                        K_red_dense = T_dense.T @ (K_raw.todense() @ T_dense)
                        u_red, _ = solve_direct(
                            K_red_dense, b_red, symmetric=self.physics.is_symmetric
                        )
                        return cs.prolongate(u_red)
                    red_mv = cs.reduce_matvec(K_raw.matvec)
                    u_red, _ = solve_linear(
                        red_mv,
                        b_red,
                        lin_cfg,
                        symmetric=self.physics.is_symmetric,
                        block_size=1,
                    )
                    return cs.prolongate(u_red)

                return _solve_lin_constrained

            pattern = self.space.sparsity_pattern if lin_cfg.operator == "csr" else None
            has_nz_dir = self._has_nonzero_dirichlet

            @jax.jit
            def _solve_lin_standard(params: Any) -> jax.Array:
                if lin_cfg.operator == "csr":
                    assert pattern is not None
                    K_raw = assemble_tangent_csr(self.space, self.physics, None, params)
                    K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
                    rhs_free = ext_load - K_raw.matvec(g_full) if has_nz_dir else ext_load
                    b_lift = jnp.where(mask, 0.0, rhs_free)
                    du, _ = solve_linear(
                        K_bc,
                        b_lift,
                        lin_cfg,
                        symmetric=self.physics.is_symmetric,
                        block_size=u_comp,
                        diag_idx=pattern.diag_idx,
                        rows=pattern.rows,
                        constrained_mask=mask,
                        transpose_matvec=K_bc.rmatvec,
                    )
                    return jnp.where(mask, g_full, du)

                matvec = make_matrix_free_operator(self.space, self.physics, None, params, mask)
                rhs_free = (
                    ext_load - assemble_internal_residual(self.space, self.physics, g_full, params)
                    if has_nz_dir
                    else ext_load
                )
                b_lift = jnp.where(mask, 0.0, rhs_free)
                K_e = assemble_element_stiffness(self.space, self.physics, None, params)
                nodal_blocks = extract_nodal_diagonal_blocks(
                    K_e, self.space.cells, self.space.n_nodes, u_comp, constrained_mask=mask
                )
                diag = jnp.diagonal(nodal_blocks, axis1=1, axis2=2).ravel()
                du, _ = solve_linear(
                    matvec,
                    b_lift,
                    lin_cfg,
                    symmetric=self.physics.is_symmetric,
                    block_size=u_comp,
                    diag=diag,
                    nodal_blocks=nodal_blocks,
                    constrained_mask=mask,
                )
                return jnp.where(mask, g_full, du)

            return _solve_lin_standard

        # Eagerly materialize lazy sparsity pattern outside @jax.jit to avoid tracer leaks.
        if lin_cfg.operator == "csr" and (cs is None or lin_cfg.method == "direct"):
            _ = self.space.sparsity_pattern
        T_dense_nl = (
            cs.T.todense()
            if (cs is not None and lin_cfg.method == "direct" and lin_cfg.operator == "csr")
            else None
        )

        @jax.jit
        def _solve_nonlinear(params: Any) -> jax.Array:
            if cs is not None:
                u_sol, _ = self._solve_nonlinear_constrained(
                    cfg, params, None, ad_safe=True, T_dense=T_dense_nl
                )
                return u_sol
            u_sol, _ = self._solve_nonlinear_standard(cfg, params, None, ad_safe=True)
            return u_sol

        return _solve_nonlinear
