"""High-level multi-physics Problem, SolverConfig, and Solution abstractions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jetsci.jax_linear import (
    CSRMatrix,
    LinearMethod,
    LinearSolveInfo,
    LinearSolverConfig,
    OperatorType,
    PreconditionerName,
    SmoothedAggregationAMG,
    build_jax_preconditioner,
    resolve_solver_choices,
    solve_cg,
    solve_direct,
    solve_gmres,
    solve_linear,
)
from jetsci.jax_newton_raph import (
    NonlinearSolveInfo,
    NonlinearSolverConfig,
    newton_solve,
)

from .fem.assembly import (
    assemble_element_stiffness,
    assemble_external_load,
    assemble_internal_residual,
    assemble_residual,
    assemble_tangent_csr,
    extract_nodal_diagonal_blocks,
    make_matrix_free_operator,
    update_quadrature_state,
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
from .fem.sparse import apply_dirichlet_csr
from .mesh.io import write_vtu
from .mesh.mesh import Mesh
from .physics.base import PhysicsModel
from .physics.regions import RegionPhysics


@dataclass(frozen=True)
class SolverConfig:
    """Unified user-facing configuration for linear and nonlinear GPU solves."""

    method: LinearMethod = "auto"
    preconditioner: PreconditionerName = "auto"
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
    state: Any = None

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

    def compute_derived(
        self,
        name: str,
        *,
        region: str | int | None = None,
        fill_value: float = 0.0,
    ) -> FieldOutput:
        """Evaluate derived quantity ``name`` at quadrature points and return a :class:`FieldOutput`.

        Parameters
        ----------
        name : str
            Registered derived quantity name (e.g. ``"stress"``, ``"von_mises"``,
            ``"eq_plastic_strain"``).
        region : str or int, optional
            If provided, restricts evaluation to the specified mesh region (name
            or integer tag) and returns a :class:`FieldOutput` over only that
            region's elements.
        fill_value : float, default 0.0
            Value used on regions that do not define ``name`` when evaluating
            globally (``region=None``) on a :class:`RegionPhysics` model.
        """
        u_q, grad_u_q = self._quadrature_primary_fields()
        geom = self.space.geometry

        if isinstance(self.physics, RegionPhysics):
            if region is not None:
                block = self.physics.resolve_block(region)
                b_specs = block.physics.derived_quantities()
                if name not in b_specs:
                    raise KeyError(
                        f"Unknown derived quantity {name!r} for region {region!r} "
                        f"({type(block.physics).__name__}). Available: {tuple(b_specs.keys())}."
                    )
                p_map = self.physics._unpack_block_params(self.params)
                s_map = self.physics._unpack_block_state(self.state, geom.x_q.shape[1])
                idx = block.elem_idx_jax
                vals_b = b_specs[name].evaluate(
                    u_q[idx], grad_u_q[idx], geom.x_q[idx], p_map[block.key], s_map[block.key]
                )
                return FieldOutput(
                    name=name,
                    quadrature_values=vals_b,
                    quadrature_coords=geom.x_q[idx],
                    JxW=geom.JxW[idx],
                    space=self.space,
                    element_indices=block.elem_idx_np,
                )

            vals = self.physics.evaluate_derived_global(
                name,
                u_q,
                grad_u_q,
                geom.x_q,
                self.state,
                self.params,
                fill_value=fill_value,
            )
            return FieldOutput(
                name=name,
                quadrature_values=vals,
                quadrature_coords=geom.x_q,
                JxW=geom.JxW,
                space=self.space,
            )

        specs = self.physics.derived_quantities()
        if name not in specs:
            raise KeyError(
                f"Unknown derived quantity {name!r} for {type(self.physics).__name__}. "
                f"Available: {tuple(specs.keys())}."
            )
        vals = specs[name].evaluate(u_q, grad_u_q, geom.x_q, self.params, self.state)
        if region is not None:
            idx_np = self.space.mesh.cells_in_region(region)
            idx_jax = jnp.asarray(idx_np, dtype=jnp.int32)
            return FieldOutput(
                name=name,
                quadrature_values=vals[idx_jax],
                quadrature_coords=geom.x_q[idx_jax],
                JxW=geom.JxW[idx_jax],
                space=self.space,
                element_indices=idx_np,
            )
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
                quadrature_values=spec.evaluate(
                    u_q, grad_u_q, geom.x_q, self.params, self.state
                ),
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
        *,
        split_interfaces: bool = False,
    ) -> None:
        """Export primary field and selected derived quantities to a VTU file (optional ``meshio``).

        Parameters
        ----------
        split_interfaces : bool, default False
            When ``True`` on a multi-region mesh (``mesh.cell_tags is not None``),
            duplicates vertices along material interfaces once per adjacent region
            and writes subdomain-projected nodal fields (``by_region=True``) so
            ParaView renders exact discontinuities across material boundaries.
        """
        mesh = self.space.mesh
        u_np = np.asarray(self.u, dtype=np.float64)

        if split_interfaces and mesh.cell_tags is not None:
            tags_arr = np.asarray(mesh.cell_tags, dtype=np.int32)
            uniq_tags = [int(t) for t in np.unique(tags_arr)]
            tag_to_name: dict[int, str] = {}
            if mesh.region_names:
                for rname, rtag in mesh.region_names.items():
                    tag_to_name.setdefault(int(rtag), str(rname))

            cells_orig = np.asarray(mesh.cells, dtype=np.int32)
            verts_orig = np.asarray(mesh.vertices, dtype=np.float64)
            cells_split = np.empty_like(cells_orig)

            region_slices: list[tuple[str | int, np.ndarray, int, int]] = []
            vert_blocks: list[np.ndarray] = []
            u_blocks: list[np.ndarray] = []
            offset = 0
            for t_int in uniq_tags:
                idx_np = np.flatnonzero(tags_arr == t_int).astype(np.int32)
                uniq_v, inv = np.unique(cells_orig[idx_np].ravel(), return_inverse=True)
                n_v = int(uniq_v.shape[0])
                cells_split[idx_np] = inv.reshape(idx_np.shape[0], cells_orig.shape[1]) + offset
                vert_blocks.append(verts_orig[uniq_v])
                u_blocks.append(u_np[uniq_v])
                label: str | int = tag_to_name.get(t_int, t_int)
                region_slices.append((label, uniq_v, offset, offset + n_v))
                offset += n_v

            verts_split = np.concatenate(vert_blocks, axis=0)
            u_split = np.concatenate(u_blocks, axis=0)
            split_mesh = Mesh(
                vertices=verts_split,
                cells=cells_split,
                cell_type=mesh.cell_type,
                cell_tags=mesh.cell_tags,
                region_names=mesh.region_names,
            )

            point_data: dict[str, np.ndarray] = {
                "u": u_split[:, 0] if self.space.n_components == 1 else u_split
            }
            cell_data: dict[str, np.ndarray] = {}

            for name in derived:
                fo = self.compute_derived(name)
                by_reg = fo.nodal_values(method=nodal_projection, by_region=True)
                assert isinstance(by_reg, dict)
                d_blocks = []
                for label, uniq_v, _, _ in region_slices:
                    arr_r = np.asarray(by_reg[label], dtype=np.float64)[uniq_v]
                    if arr_r.ndim > 2:
                        arr_r = arr_r.reshape(uniq_v.shape[0], -1)
                    d_blocks.append(arr_r)
                point_data[name] = np.concatenate(d_blocks, axis=0)

                cell = np.asarray(fo.cell_values, dtype=np.float64)
                if cell.ndim > 2:
                    cell = cell.reshape(self.space.n_elements, -1)
                cell_data[f"{name}_cell"] = cell

            write_vtu(
                path,
                split_mesh,
                point_data=point_data,
                cell_data=cell_data or None,
            )
            return

        point_data = {
            "u": u_np[:, 0] if self.space.n_components == 1 else u_np
        }
        cell_data = {}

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
            mesh,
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

    def init_state(self) -> Any:
        """Allocate initial quadrature-point internal state for stateful physics (or ``None``)."""
        if not self.physics.is_stateful:
            return None
        return self.physics.init_state(
            self.space.n_elements, self.space.geometry.x_q.shape[1]
        )

    def _get_state_update_jit(self) -> Callable[..., Any]:
        key = ("state_update",)
        fn = self._jit_cache.get(key)
        if fn is not None:
            return fn

        @jax.jit
        def _update(u_flat, state_old, p_in):
            return update_quadrature_state(
                self.space, self.physics, u_flat, state_old, p_in
            )

        self._jit_cache[key] = _update
        return _update

    def assemble_system(
        self,
        params: Any = None,
        u: jax.Array | None = None,
        *,
        state: Any = None,
    ) -> tuple[CSRMatrix, jax.Array]:
        """Assemble constrained global linear system ``(K, rhs)`` on GPU."""
        p = self.physics.default_params() if params is None else params
        st = self.init_state() if (self.physics.is_stateful and state is None) else state
        cs = self._constraint_system

        if cs is not None:
            if self.physics.is_linear:
                K_raw = assemble_tangent_csr(self.space, self.physics, None, p, state=st)
                K_red = cs.reduce_matrix_csr(K_raw)
                b_red = cs.restrict_residual(self._external_load - K_raw.matvec(cs.g))
                return K_red, b_red
            u_vec = cs.g if u is None else jnp.asarray(u, dtype=jnp.float64)
            K_raw = assemble_tangent_csr(self.space, self.physics, u_vec, p, state=st)
            K_red = cs.reduce_matrix_csr(K_raw)
            r_full = assemble_residual(
                self.space,
                self.physics,
                u_vec,
                p,
                external_load=self._external_load,
                state=st,
            )
            return K_red, -cs.restrict_residual(r_full)

        mask = self._dirichlet.constrained_mask
        g_full = self._dirichlet.full_values
        pattern = self.space.sparsity_pattern

        if self.physics.is_linear:
            K_raw = assemble_tangent_csr(self.space, self.physics, None, p, state=st)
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
        K_raw = assemble_tangent_csr(self.space, self.physics, u_vec, p, state=st)
        K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
        r_raw = assemble_residual(
            self.space,
            self.physics,
            u_vec,
            p,
            external_load=self._external_load,
            state=st,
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
                prec = build_jax_preconditioner(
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

            prec = build_jax_preconditioner(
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
        ext_load: jax.Array,
        is_unit_load: bool = True,
    ) -> tuple[jax.Array, LinearSolveInfo]:
        lin_cfg = cfg.to_linear_config()
        mask = self._dirichlet.constrained_mask
        g_full = self._dirichlet.full_values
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
                K_raw, K_bc, b_lift_cached, prec = cached
                if is_unit_load:
                    b_lift = b_lift_cached
                else:
                    rhs_free = (
                        ext_load - K_raw.matvec(g_full)
                        if self._has_nonzero_dirichlet
                        else ext_load
                    )
                    b_lift = jnp.where(mask, 0.0, rhs_free)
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
                    prec = build_jax_preconditioner(
                        prec_name,
                        K_bc,
                        block_size=u_comp,
                        diag_idx=pattern.diag_idx,
                        rows=pattern.rows,
                        constrained_mask=mask,
                    )
                if reuse_operator and use_default_params and is_unit_load:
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
        ext_load: jax.Array,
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
                    else build_jax_preconditioner(prec_r, K_red, block_size=1)
                )
                if reuse_operator and use_default_params:
                    self._operator_cache[op_key] = (K_raw, K_red, prec)

            b_red = cs.restrict_residual(ext_load - K_raw.matvec(cs.g))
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
        b_red = cs.restrict_residual(ext_load - r_g)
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

    def _get_nonlinear_std_fused_jit(
        self,
        nl_cfg: NonlinearSolverConfig,
        method: str,
        prec_name: str,
    ) -> Callable[..., tuple[jax.Array, NonlinearSolveInfo]]:
        lin_cfg = nl_cfg.linear
        key = (
            "nl_std_fused",
            method,
            prec_name,
            lin_cfg.operator,
            lin_cfg.rtol,
            lin_cfg.atol,
            lin_cfg.max_iter,
            lin_cfg.gmres_restart,
            nl_cfg.max_iter,
            nl_cfg.rtol,
            nl_cfg.atol,
            nl_cfg.line_search,
            nl_cfg.line_search_c,
            nl_cfg.line_search_max_steps,
        )
        fn = self._jit_cache.get(key)
        if fn is not None:
            return fn

        pattern = self.space.sparsity_pattern if lin_cfg.operator == "csr" else None
        u_comp = self.space.n_components
        sym = self.physics.is_symmetric
        resolved_lin_cfg = LinearSolverConfig(
            method=method,  # type: ignore[arg-type]
            preconditioner=prec_name,  # type: ignore[arg-type]
            operator=lin_cfg.operator,
            rtol=lin_cfg.rtol,
            atol=lin_cfg.atol,
            max_iter=lin_cfg.max_iter,
            gmres_restart=lin_cfg.gmres_restart,
        )
        resolved_nl_cfg = NonlinearSolverConfig(
            max_iter=nl_cfg.max_iter,
            rtol=nl_cfg.rtol,
            atol=nl_cfg.atol,
            line_search=nl_cfg.line_search,
            line_search_c=nl_cfg.line_search_c,
            line_search_max_steps=nl_cfg.line_search_max_steps,
            linear=resolved_lin_cfg,
        )

        @jax.jit
        def _fused_nl(
            p_in: Any,
            u0_proj: jax.Array,
            ext_load_in: jax.Array,
            g_full: jax.Array,
            mask: jax.Array,
            st_old: Any,
        ) -> tuple[jax.Array, NonlinearSolveInfo, Any]:
            def residual_bc(u: jax.Array, p_arg: Any) -> jax.Array:
                u_eff = jnp.where(mask, g_full, u)
                r_raw = assemble_residual(
                    self.space,
                    self.physics,
                    u_eff,
                    p_arg,
                    external_load=ext_load_in,
                    state=st_old,
                )
                return jnp.where(mask, u - g_full, r_raw)

            def tangent_solve_fn(
                u: jax.Array, p_arg: Any, rhs: jax.Array, *, transpose: bool = False
            ) -> tuple[jax.Array, LinearSolveInfo]:
                u_eff = jnp.where(mask, g_full, u)
                if resolved_lin_cfg.operator == "csr":
                    assert pattern is not None
                    K_raw = assemble_tangent_csr(
                        self.space, self.physics, u_eff, p_arg, state=st_old
                    )
                    K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
                    if transpose and not sym:
                        if method == "direct":
                            return solve_direct(K_bc.todense().T, rhs, symmetric=False)
                        return solve_linear(
                            K_bc.rmatvec,
                            rhs,
                            resolved_lin_cfg,
                            symmetric=False,
                            block_size=u_comp,
                            diag=K_bc.diagonal(diag_idx=pattern.diag_idx),
                            constrained_mask=mask,
                            transpose_matvec=K_bc.matvec,
                        )
                    return solve_linear(
                        K_bc,
                        rhs,
                        resolved_lin_cfg,
                        symmetric=sym,
                        block_size=u_comp,
                        diag_idx=pattern.diag_idx,
                        rows=pattern.rows,
                        constrained_mask=mask,
                        transpose_matvec=K_bc.rmatvec,
                    )

                matvec = make_matrix_free_operator(
                    self.space, self.physics, u_eff, p_arg, mask, state=st_old
                )
                K_e = assemble_element_stiffness(
                    self.space, self.physics, u_eff, p_arg, state=st_old
                )
                nodal_blocks = extract_nodal_diagonal_blocks(
                    K_e, self.space.cells, self.space.n_nodes, u_comp, constrained_mask=mask
                )
                diag = jnp.diagonal(nodal_blocks, axis1=1, axis2=2).ravel()
                op = matvec
                if transpose and not sym:
                    zero_v = jnp.zeros_like(rhs)
                    op = lambda v: jax.linear_transpose(matvec, zero_v)(v)[0]
                return solve_linear(
                    op,
                    rhs,
                    resolved_lin_cfg,
                    symmetric=sym,
                    block_size=u_comp,
                    diag=diag,
                    nodal_blocks=nodal_blocks,
                    constrained_mask=mask,
                )

            u_sol, info = newton_solve(
                residual_bc,
                tangent_solve_fn,
                u0_proj,
                p_in,
                resolved_nl_cfg,
                symmetric=sym,
            )
            st_new = update_quadrature_state(
                self.space, self.physics, u_sol, st_old, p_in
            )
            return u_sol, info, st_new

        self._jit_cache[key] = _fused_nl
        return _fused_nl

    def _get_nl_amg_step_jits(
        self,
        method: str,
        lin_cfg: LinearSolverConfig,
    ) -> tuple[Callable[..., jax.Array], Callable[..., CSRMatrix], Callable[..., tuple[jax.Array, LinearSolveInfo]]]:
        res_key = ("nl_std_residual",)
        res_fn = self._jit_cache.get(res_key)
        if res_fn is None:
            @jax.jit
            def _res_jit(u, p_in, ext_load_in, g_full, mask, st_old):
                u_eff = jnp.where(mask, g_full, u)
                r_raw = assemble_residual(
                    self.space,
                    self.physics,
                    u_eff,
                    p_in,
                    external_load=ext_load_in,
                    state=st_old,
                )
                return jnp.where(mask, u - g_full, r_raw)

            self._jit_cache[res_key] = _res_jit
            res_fn = _res_jit

        asm_key = ("nl_std_assemble_csr",)
        asm_fn = self._jit_cache.get(asm_key)
        if asm_fn is None:
            pattern = self.space.sparsity_pattern

            @jax.jit
            def _asm_jit(u, p_in, g_full, mask, st_old):
                u_eff = jnp.where(mask, g_full, u)
                K_raw = assemble_tangent_csr(
                    self.space, self.physics, u_eff, p_in, state=st_old
                )
                return apply_dirichlet_csr(K_raw, pattern, mask)

            self._jit_cache[asm_key] = _asm_jit
            asm_fn = _asm_jit

        slv_key = (
            "nl_amg_solve_only",
            method,
            lin_cfg.rtol,
            lin_cfg.atol,
            lin_cfg.max_iter,
            lin_cfg.gmres_restart,
        )
        slv_fn = self._jit_cache.get(slv_key)
        if slv_fn is None:
            @jax.jit
            def _slv_jit(K_bc, rhs, prec):
                return _solve_csr_with_prec(K_bc, rhs, prec, method, "amg", lin_cfg, x0=None)

            self._jit_cache[slv_key] = _slv_jit
            slv_fn = _slv_jit

        return res_fn, asm_fn, slv_fn

    def _solve_nonlinear_standard(
        self,
        cfg: SolverConfig,
        params: Any,
        u0: jax.Array | None,
        *,
        ad_safe: bool = False,
        ext_load: jax.Array | None = None,
        state: Any = None,
    ) -> tuple[jax.Array, NonlinearSolveInfo, Any]:
        mask = self._dirichlet.constrained_mask
        g_full = self._dirichlet.full_values
        ext_load_arr = self._external_load if ext_load is None else ext_load
        st_old = self.init_state() if (self.physics.is_stateful and state is None) else state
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

        if not ad_safe:
            is_csr = lin_cfg.operator == "csr"
            method, prec_name = resolve_solver_choices(
                n_dofs=self.space.n_dofs,
                config=lin_cfg,
                is_csr=is_csr,
                symmetric=self.physics.is_symmetric,
                block_size=u_comp,
                has_diag=True,
                has_nodal_blocks=(u_comp > 1),
                reuse_operator=False,
                traced=False,
            )
            if not (is_csr and method != "direct" and prec_name == "amg"):
                fused_nl = self._get_nonlinear_std_fused_jit(nl_cfg, method, prec_name)
                return fused_nl(params, u0_proj, ext_load_arr, g_full, mask, st_old)

            # Host-setup AMG per Newton step, with JIT-compiled residual, assembly, and V-cycle solve.
            res_jit, asm_jit, slv_jit = self._get_nl_amg_step_jits(method, lin_cfg)

            def residual_bc_amg(u: jax.Array, p_in: Any) -> jax.Array:
                return res_jit(u, p_in, ext_load_arr, g_full, mask, st_old)

            def tangent_solve_amg(
                u: jax.Array, p_in: Any, rhs: jax.Array, *, transpose: bool = False
            ) -> tuple[jax.Array, LinearSolveInfo]:
                K_bc = asm_jit(u, p_in, g_full, mask, st_old)
                if transpose and not self.physics.is_symmetric:
                    assert pattern is not None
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
                prec = SmoothedAggregationAMG.from_csr(
                    K_bc,
                    block_size=u_comp,
                    constrained_mask=mask,
                )
                return slv_jit(K_bc, rhs, prec)

            u_sol, info = newton_solve(
                residual_bc_amg,
                tangent_solve_amg,
                u0_proj,
                params,
                nl_cfg,
                symmetric=self.physics.is_symmetric,
            )
            st_new = (
                self._get_state_update_jit()(u_sol, st_old, params)
                if self.physics.is_stateful
                else None
            )
            return u_sol, info, st_new

        # Using u_eff = where(mask, g_full, u) ensures the exact Jacobian of residual_bc
        # is identically the symmetric K_bc = apply_dirichlet_csr(K, pattern, mask)
        # even under non-homogeneous Dirichlet BCs (essential for symmetric IFT AD!).
        # Bundle (params, st_old, ext_load_arr) as the differentiable pytree passed
        # into newton_solve so custom_vjp never closes over traced state/load arrays
        # and computes exact multi-step adjoints through stateful plasticity!
        def residual_bc(u: jax.Array, bundle: Any) -> jax.Array:
            p_in, st_in, ext_in = bundle
            u_eff = jnp.where(mask, g_full, u)
            r_raw = assemble_residual(
                self.space,
                self.physics,
                u_eff,
                p_in,
                external_load=ext_in,
                state=st_in,
            )
            return jnp.where(mask, u - g_full, r_raw)

        def tangent_solve_fn(
            u: jax.Array, bundle: Any, rhs: jax.Array, *, transpose: bool = False
        ) -> tuple[jax.Array, LinearSolveInfo]:
            p_in, st_in, _ = bundle
            u_eff = jnp.where(mask, g_full, u)
            if lin_cfg.operator == "csr":
                assert pattern is not None
                K_raw = assemble_tangent_csr(
                    self.space, self.physics, u_eff, p_in, state=st_in
                )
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

            matvec = make_matrix_free_operator(
                self.space, self.physics, u_eff, p_in, mask, state=st_in
            )
            K_e = assemble_element_stiffness(
                self.space, self.physics, u_eff, p_in, state=st_in
            )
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

        u_sol, info = newton_solve(
            residual_bc,
            tangent_solve_fn,
            u0_proj,
            (params, st_old, ext_load_arr),
            nl_cfg,
            symmetric=self.physics.is_symmetric,
        )
        st_new = update_quadrature_state(self.space, self.physics, u_sol, st_old, params)
        return u_sol, info, st_new

    def _solve_nonlinear_constrained(
        self,
        cfg: SolverConfig,
        params: Any,
        u0: jax.Array | None,
        *,
        ad_safe: bool = False,
        T_dense: jax.Array | None = None,
        ext_load: jax.Array | None = None,
        state: Any = None,
    ) -> tuple[jax.Array, NonlinearSolveInfo, Any]:
        assert self._constraint_system is not None
        cs = self._constraint_system
        nl_cfg = cfg.to_nonlinear_config()
        lin_cfg = nl_cfg.linear
        ext_load_arr = self._external_load if ext_load is None else ext_load
        st_old = self.init_state() if (self.physics.is_stateful and state is None) else state

        u0_full = self.space.zeros() if u0 is None else jnp.asarray(u0, dtype=jnp.float64)
        u0_red = cs.reduce_initial_guess(u0_full)

        if not ad_safe and lin_cfg.operator == "csr":
            res_key = ("nl_constrained_res",)
            res_jit = self._jit_cache.get(res_key)
            if res_jit is None:
                @jax.jit
                def _res_c_jit(u_red_in, p_in, ext_in, st_in):
                    u_full = cs.prolongate(u_red_in)
                    r_full = assemble_residual(
                        self.space,
                        self.physics,
                        u_full,
                        p_in,
                        external_load=ext_in,
                        state=st_in,
                    )
                    return cs.restrict_residual(r_full)

                self._jit_cache[res_key] = _res_c_jit
                res_jit = _res_c_jit

            asm_key = ("nl_constrained_asm",)
            asm_jit = self._jit_cache.get(asm_key)
            if asm_jit is None:
                _ = self.space.sparsity_pattern

                @jax.jit
                def _asm_c_jit(u_red_in, p_in, st_in):
                    u_full = cs.prolongate(u_red_in)
                    return assemble_tangent_csr(
                        self.space, self.physics, u_full, p_in, state=st_in
                    )

                self._jit_cache[asm_key] = _asm_c_jit
                asm_jit = _asm_c_jit

            def residual_red(u_red: jax.Array, p_in: Any) -> jax.Array:
                return res_jit(u_red, p_in, ext_load_arr, st_old)

            def tangent_solve_red(
                u_red: jax.Array, p_in: Any, rhs: jax.Array, *, transpose: bool = False
            ) -> tuple[jax.Array, LinearSolveInfo]:
                K_raw = asm_jit(u_red, p_in, st_old)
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

            u_red_star, info = newton_solve(
                residual_red,
                tangent_solve_red,
                u0_red,
                params,
                nl_cfg,
                symmetric=self.physics.is_symmetric,
            )
            u_full_star = cs.prolongate(u_red_star)
            st_new = (
                self._get_state_update_jit()(u_full_star, st_old, params)
                if self.physics.is_stateful
                else None
            )
            return u_full_star, info, st_new

        def residual_red(u_red: jax.Array, bundle: Any) -> jax.Array:
            p_in, st_in, ext_in = bundle
            u_full = cs.prolongate(u_red)
            r_full = assemble_residual(
                self.space,
                self.physics,
                u_full,
                p_in,
                external_load=ext_in,
                state=st_in,
            )
            return cs.restrict_residual(r_full)

        def tangent_solve_red(
            u_red: jax.Array, bundle: Any, rhs: jax.Array, *, transpose: bool = False
        ) -> tuple[jax.Array, LinearSolveInfo]:
            p_in, st_in, _ = bundle
            u_full = cs.prolongate(u_red)
            if lin_cfg.operator == "csr" and not ad_safe:
                K_raw = assemble_tangent_csr(
                    self.space, self.physics, u_full, p_in, state=st_in
                )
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
                K_raw = assemble_tangent_csr(
                    self.space, self.physics, u_full, p_in, state=st_in
                )
                T_mat = cs.T.todense() if T_dense is None else T_dense
                K_red_dense = T_mat.T @ (K_raw.todense() @ T_mat)
                if transpose and not self.physics.is_symmetric:
                    K_red_dense = K_red_dense.T
                return solve_direct(
                    K_red_dense, rhs, symmetric=self.physics.is_symmetric
                )

            full_mv = make_matrix_free_operator(
                self.space, self.physics, u_full, p_in, None, state=st_in
            )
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
            (params, st_old, ext_load_arr),
            nl_cfg,
            symmetric=self.physics.is_symmetric,
        )
        u_full_star = cs.prolongate(u_red_star)
        st_new = update_quadrature_state(
            self.space, self.physics, u_full_star, st_old, params
        )
        return u_full_star, info, st_new

    def solve(
        self,
        solver: SolverConfig | None = None,
        *,
        params: Any = None,
        u0: jax.Array | None = None,
        reuse_operator: bool = False,
        load_scale: float = 1.0,
        state: Any = None,
    ) -> Solution:
        """Solve the boundary value problem on GPU and return a :class:`Solution`.

        Parameters
        ----------
        load_scale : float, default 1.0
            Scalar multiplier applied to the assembled external load vector
            (Neumann tractions + body force). Useful for incremental load
            stepping / continuation in nonlinear problems while reusing the
            same compiled GPU Newton kernel without recompilation.
        state : Any, optional
            Previous converged quadrature-point internal state (e.g.
            ``prev_sol.state`` for history-dependent elastoplasticity). When
            ``None`` and ``self.physics.is_stateful`` is True, initializes zero
            state automatically via :meth:`init_state`.
        """
        cfg = SolverConfig() if solver is None else solver
        use_default_params = params is None
        p = self.physics.default_params() if use_default_params else params
        scale_f = float(load_scale)
        is_unit_load = scale_f == 1.0
        ext_load = (
            self._external_load
            if is_unit_load
            else self._external_load * jnp.asarray(scale_f, dtype=jnp.float64)
        )

        st_new: Any = None
        if self.physics.is_linear and not self.physics.is_stateful:
            if self._constraint_system is not None:
                u_sol, info = self._solve_linear_constrained(
                    cfg, p, u0, reuse_operator, use_default_params, ext_load
                )
            else:
                u_sol, info = self._solve_linear_standard(
                    cfg,
                    p,
                    u0,
                    reuse_operator,
                    use_default_params,
                    ext_load,
                    is_unit_load=is_unit_load,
                )
        else:
            if self._constraint_system is not None:
                u_sol, info, st_new = self._solve_nonlinear_constrained(
                    cfg, p, u0, ad_safe=False, ext_load=ext_load, state=state
                )
            else:
                u_sol, info, st_new = self._solve_nonlinear_standard(
                    cfg, p, u0, ad_safe=False, ext_load=ext_load, state=state
                )

        return Solution(
            u_flat=u_sol,
            space=self.space,
            physics=self.physics,
            params=p,
            residual_norm=float(info.residual_norm),
            solver_info=info,
            state=st_new,
        )

    def differentiable_solve(
        self,
        solver: SolverConfig | None = None,
        *,
        state: Any = None,
        load_scale: float = 1.0,
    ) -> Callable[[Any], jax.Array]:
        """Return a pure ``params -> u_flat`` callable compatible with ``jax.jit``, ``jax.grad``, and ``jax.jacfwd``.

        Automatically enforces 100% JAX-traceable on-device preconditioners so
        forward and reverse automatic differentiation never hit host transfers.
        For stateful physics, ``state`` specifies the frozen previous-step
        quadrature state (defaults to :meth:`init_state`).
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
        scale_f = float(load_scale)
        ext_load = (
            self._external_load
            if scale_f == 1.0
            else self._external_load * jnp.asarray(scale_f, dtype=jnp.float64)
        )
        u_comp = self.space.n_components
        cs = self._constraint_system

        if self.physics.is_linear and not self.physics.is_stateful:
            if cs is not None:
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

        if lin_cfg.operator == "csr" and (cs is None or lin_cfg.method == "direct"):
            _ = self.space.sparsity_pattern
        T_dense_nl = (
            cs.T.todense()
            if (cs is not None and lin_cfg.method == "direct" and lin_cfg.operator == "csr")
            else None
        )
        st_init = self.init_state() if (self.physics.is_stateful and state is None) else state

        @jax.jit
        def _solve_nonlinear(params: Any) -> jax.Array:
            if cs is not None:
                u_sol, _, _ = self._solve_nonlinear_constrained(
                    cfg,
                    params,
                    None,
                    ad_safe=True,
                    T_dense=T_dense_nl,
                    ext_load=ext_load,
                    state=st_init,
                )
                return u_sol
            u_sol, _, _ = self._solve_nonlinear_standard(
                cfg,
                params,
                None,
                ad_safe=True,
                ext_load=ext_load,
                state=st_init,
            )
            return u_sol

        return _solve_nonlinear

    def differentiable_step(
        self,
        solver: SolverConfig | None = None,
    ) -> Callable[[Any, Any, jax.Array | float, jax.Array | None], tuple[jax.Array, Any]]:
        """Return a pure ``(params, state_old, load_scale, u0) -> (u_flat, state_new)`` step callable.

        Compatible with ``jax.jit``, ``jax.grad``, and ``jax.lax.scan`` for
        multi-step differentiable elastoplastic load histories.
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
        cs = self._constraint_system
        if lin_cfg.operator == "csr" and (cs is None or lin_cfg.method == "direct"):
            _ = self.space.sparsity_pattern
        T_dense_nl = (
            cs.T.todense()
            if (cs is not None and lin_cfg.method == "direct" and lin_cfg.operator == "csr")
            else None
        )

        @jax.jit
        def _step(
            params: Any,
            state_old: Any,
            load_scale: jax.Array | float = 1.0,
            u0: jax.Array | None = None,
        ) -> tuple[jax.Array, Any]:
            ext_load = self._external_load * jnp.asarray(load_scale, dtype=jnp.float64)
            if cs is not None:
                u_sol, _, st_new = self._solve_nonlinear_constrained(
                    cfg,
                    params,
                    u0,
                    ad_safe=True,
                    T_dense=T_dense_nl,
                    ext_load=ext_load,
                    state=state_old,
                )
                return u_sol, st_new
            u_sol, _, st_new = self._solve_nonlinear_standard(
                cfg,
                params,
                u0,
                ad_safe=True,
                ext_load=ext_load,
                state=state_old,
            )
            return u_sol, st_new

        return _step
