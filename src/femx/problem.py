"""High-level multi-physics Problem, SolverConfig, and Solution abstractions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import inspect
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jetsci.jax_linear import (
    BlockJacobiPreconditioner,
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
    PicardSolverConfig,
    newton_solve,
    picard_solve,
)

from .fem.assembly import (
    ElementContribution,
    assemble_element_stiffness,
    assemble_external_load,
    assemble_interior_body_load,
    assemble_internal_residual,
    assemble_nodal_diagonal_blocks,
    assemble_residual,
    assemble_tangent_csr,
    make_matrix_free_operator,
    recover_condensed_interior_dofs,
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
from .fem.sparse import SparsityPattern, apply_dirichlet_csr, build_coupled_sparsity_pattern
from .mesh.io import write_vtu
from .mesh.mesh import Mesh
from .physics.base import PhysicsModel
from .physics.regions import RegionPhysics
from .reference.basis import validate_learned_basis
from .reference.learned_quadrature import validate_learned_quadrature

_UNSET = object()


def _constraint_item_equal(
    c1: MultiPointConstraint | PeriodicBC,
    c2: MultiPointConstraint | PeriodicBC,
) -> bool:
    """Array-safe equality comparison between two linear constraint objects."""
    if c1 is c2:
        return True
    if type(c1) is not type(c2):
        return False
    if isinstance(c1, PeriodicBC) and isinstance(c2, PeriodicBC):
        return (
            c1.components == c2.components
            and bool(np.array_equal(c1.slave_nodes, c2.slave_nodes))
            and bool(np.array_equal(c1.master_nodes, c2.master_nodes))
            and bool(
                np.array_equal(
                    np.asarray(c1.offset, dtype=np.float64),
                    np.asarray(c2.offset, dtype=np.float64),
                )
            )
        )
    if isinstance(c1, MultiPointConstraint) and isinstance(c2, MultiPointConstraint):
        return (
            c1.dependent_dof == c2.dependent_dof
            and c1.independent_dofs == c2.independent_dofs
            and c1.weights == c2.weights
            and c1.offset == c2.offset
        )
    eq_res = c1 == c2
    if isinstance(eq_res, (np.ndarray, jax.Array)):
        return bool(np.all(np.asarray(eq_res)))
    return bool(eq_res)


def _constraints_equal(
    a: Sequence[MultiPointConstraint | PeriodicBC],
    b: Sequence[MultiPointConstraint | PeriodicBC],
) -> bool:
    """Compare two constraint sequences without numpy array truth-value ambiguity."""
    if len(a) != len(b):
        return False
    return all(_constraint_item_equal(x, y) for x, y in zip(a, b))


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
    nonlinear_method: Literal["auto", "newton", "picard"] = "auto"
    picard_relaxation: float = 1.0
    picard_backtracking: bool = True
    picard_backtracking_max_steps: int = 8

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

    def to_picard_config(self) -> PicardSolverConfig:
        return PicardSolverConfig(
            max_iter=self.nonlinear_max_iter,
            rtol=self.nonlinear_rtol,
            atol=self.nonlinear_atol,
            relaxation=self.picard_relaxation,
            backtracking=self.picard_backtracking,
            backtracking_max_steps=self.picard_backtracking_max_steps,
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
    basis_params: Any = None
    quad_params: Any = None
    u_interior: jax.Array | None = None
    contrib_params: tuple[Any, ...] = ()
    contrib_states: tuple[Any, ...] = ()

    @property
    def u(self) -> jax.Array:
        """Primary nodal field of shape ``(V, U)`` (consistent across scalar, vector, and enriched spaces)."""
        return self.space.primary_nodal_values(self.u_flat)

    @property
    def available_derived(self) -> tuple[str, ...]:
        """Names of all derived quantities registered on ``self.physics``."""
        return tuple(self.physics.derived_quantities().keys())

    def _active_geometry(self):
        geom, _, _, _ = self.space.evaluate_geometry(quad_params=self.quad_params)
        return geom

    def _quadrature_primary_fields(self) -> tuple[jax.Array, jax.Array]:
        geom, q_pts, _, _ = self.space.evaluate_geometry(quad_params=self.quad_params)
        if not self.space.is_petrov_galerkin:
            u_e = self.u[self.space.cells]  # (E, N, U)
            u_q = (
                jnp.einsum("qn,enu->equ", geom.phi, u_e)
                if geom.phi.ndim == 2
                else jnp.einsum("eqn,enu->equ", geom.phi, u_e)
            )
            grad_u_q = jnp.einsum("eqnd,enu->equd", geom.dphi_dx, u_e)
            return u_q, grad_u_q

        phi_tr, dphi_dx_tr = self.space.evaluate_trial_basis(
            basis_params=self.basis_params,
            u_flat=self.u_flat,
            geom=geom,
            quad_points=q_pts,
        )
        if self.space.has_condensed_interior:
            u_e_nodal = self.space.extract_nodal_element_dofs(self.u_flat)
            if self.u_interior is not None:
                u_e_full = jnp.concatenate([u_e_nodal, self.u_interior], axis=1)
            else:
                zeros_b = jnp.zeros(
                    (
                        self.space.n_elements,
                        self.space.n_interior_bubbles,
                        self.space.n_components,
                    ),
                    dtype=jnp.float64,
                )
                u_e_full = jnp.concatenate([u_e_nodal, zeros_b], axis=1)
        else:
            u_e_full = self.space.extract_element_dofs(self.u_flat)

        u_q = (
            jnp.einsum("qn,enu->equ", phi_tr, u_e_full)
            if phi_tr.ndim == 2
            else jnp.einsum("eqn,enu->equ", phi_tr, u_e_full)
        )
        grad_u_q = jnp.einsum("eqnd,enu->equd", dphi_dx_tr, u_e_full)
        return u_q, grad_u_q

    def _eval_element_kernel_derived(self, name: str) -> jax.Array:
        specs = self.physics.derived_quantities()
        geom = self._active_geometry()
        n_elem, n_quad = geom.JxW.shape
        has_elem_eval = (
            type(self.physics).evaluate_element_derived is not PhysicsModel.evaluate_element_derived
        )
        if not has_elem_eval:
            if name not in specs:
                raise KeyError(
                    f"Unknown derived quantity {name!r} for {type(self.physics).__name__}. "
                    f"Available: {tuple(specs.keys())}."
                )
            u_q, grad_u_q = self._quadrature_primary_fields()
            return specs[name].evaluate(u_q, grad_u_q, geom.x_q, self.params, self.state)

        if specs and name not in specs:
            raise KeyError(
                f"Unknown derived quantity {name!r} for {type(self.physics).__name__}. "
                f"Available: {tuple(specs.keys())}."
            )
        u_e = self.u[self.space.cells]
        x_e = self.space.cell_coords
        return _call_evaluate_element_derived(
            self.physics, name, u_e, x_e, self.params, self.state, int(n_quad)
        )

    def compute_derived(
        self,
        name: str,
        *,
        region: str | int | None = None,
        fill_value: float = 0.0,
    ) -> FieldOutput:
        """Evaluate derived quantity ``name`` at quadrature points and return a :class:`FieldOutput`."""
        geom = self.space.geometry

        if self.physics.uses_element_kernel:
            vals = self._eval_element_kernel_derived(name)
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

        u_q, grad_u_q = self._quadrature_primary_fields()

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
                if block.physics.uses_element_kernel and (
                    type(block.physics).evaluate_element_derived
                    is not PhysicsModel.evaluate_element_derived
                ):
                    u_eb = self.u[self.space.cells[idx]]
                    vals_b = _call_evaluate_element_derived(
                        block.physics,
                        name,
                        u_eb,
                        self.space.cell_coords[idx],
                        p_map[block.key],
                        s_map[block.key],
                        int(geom.JxW.shape[1]),
                    )
                else:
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
        if self.physics.uses_element_kernel:
            return {name: self.compute_derived(name) for name in specs}

        u_q, grad_u_q = self._quadrature_primary_fields()
        geom = self._active_geometry()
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
        geom = self._active_geometry()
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
        geom = self._active_geometry()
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
        """Export primary field and selected derived quantities to a VTU file (optional ``meshio``)."""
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


def _call_evaluate_element_derived(
    physics_obj: PhysicsModel,
    name: str,
    u_e: jax.Array,
    x_e: jax.Array,
    params: Any,
    state: Any,
    n_quad: int,
) -> jax.Array:
    sig = inspect.signature(physics_obj.evaluate_element_derived)
    accepts_nquad = "n_quad" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_nquad:
        vals = physics_obj.evaluate_element_derived(
            name, u_e, x_e, params, state, n_quad=int(n_quad)
        )
    else:
        vals = physics_obj.evaluate_element_derived(name, u_e, x_e, params, state)
    n_elem = int(u_e.shape[0])
    q = int(n_quad)
    if vals.ndim == 1 and vals.shape == (n_elem,):
        vals = jnp.broadcast_to(vals[:, None], (n_elem, q))
    elif vals.ndim >= 2 and vals.shape[0] == n_elem and vals.shape[1] != q and vals.shape[1] == 1:
        vals = jnp.broadcast_to(vals, (n_elem, q, *vals.shape[2:]))
    return vals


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
    ``body_force``, optional linear constraints (:class:`PeriodicBC`,
    :class:`MultiPointConstraint`), optional auxiliary :class:`ElementContribution`s,
    and an optional solver ``initializer``.
    """

    def __init__(
        self,
        space: FunctionSpace,
        physics: PhysicsModel,
        dirichlet_bcs: Sequence[DirichletBC] = (),
        neumann_bcs: Sequence[NeumannBC] = (),
        body_force: Any = None,
        constraints: Sequence[MultiPointConstraint | PeriodicBC] | None = None,
        *,
        contributions: Sequence[ElementContribution] = (),
        initializer: Any = None,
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
        self.contributions: tuple[ElementContribution, ...] = tuple(contributions)
        self.initializer: Any = initializer

        self._dirichlet: CompiledDirichletBC = compile_dirichlet_bcs(
            space, self.dirichlet_bcs
        )
        self._constraint_system: ConstraintSystem | None = (
            ConstraintSystem.from_bcs(space, self.dirichlet_bcs, self.constraints)
            if self.constraints
            else None
        )
        self._neumann_load: jax.Array = assemble_external_load(
            space, neumann_bcs=self.neumann_bcs
        )
        self._external_load: jax.Array = assemble_external_load(
            space, body_force=body_force, neumann_bcs=self.neumann_bcs
        )
        self._interior_body_load: jax.Array = assemble_interior_body_load(
            space, body_force=body_force
        )

        self._sparsity_pattern: SparsityPattern | None = None
        self._jit_cache: dict[tuple[Any, ...], Callable[..., Any]] = {}
        self._operator_cache: dict[tuple[Any, ...], Any] = {}
        self._contrib_cache_tokens: tuple[Any, ...] = tuple(
            getattr(c, "cache_token", 0) for c in self.contributions
        )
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

    @property
    def effective_is_linear(self) -> bool:
        return bool(
            self.physics.is_linear
            and (not self.space.has_solution_dependent_basis)
            and all(c.is_linear for c in self.contributions)
        )

    @property
    def effective_is_symmetric(self) -> bool:
        pg_sym = (
            not self.space.is_petrov_galerkin
            or (
                self.space.trial_basis == self.space.test_basis
                and not self.space.has_solution_dependent_basis
            )
        )
        return bool(
            self.physics.is_symmetric
            and pg_sym
            and all(c.is_symmetric for c in self.contributions)
        )

    @property
    def effective_is_stateful(self) -> bool:
        return bool(
            self.physics.is_stateful
            or any(c.is_stateful for c in self.contributions)
        )

    def _build_current_sparsity(self) -> SparsityPattern:
        if not self.contributions:
            return self.space.sparsity_pattern
        dof_blocks = [
            self.space._elem_dofs_np,
            *(c.elem_dofs_np for c in self.contributions),
        ]
        return build_coupled_sparsity_pattern(dof_blocks, self.space.n_dofs)

    @property
    def sparsity_pattern(self) -> SparsityPattern:
        """Lazily constructed coupled (or bulk) CSR sparsity pattern on GPU."""
        if self._sparsity_pattern is None:
            self._sparsity_pattern = self._build_current_sparsity()
        return self._sparsity_pattern

    def _current_contrib_cache_tokens(self) -> tuple[Any, ...]:
        return tuple(getattr(c, "cache_token", 0) for c in self.contributions)

    def _sync_contrib_cache(self) -> None:
        if self.contributions:
            cur_tokens = self._current_contrib_cache_tokens()
            if cur_tokens != self._contrib_cache_tokens:
                self.rebuild_sparsity()

    def rebuild_sparsity(self) -> SparsityPattern:
        """Recompute coupled CSR sparsity pattern and invalidate cached JIT/operators."""
        self._sparsity_pattern = self._build_current_sparsity()
        self._jit_cache.clear()
        self._operator_cache.clear()
        self._contrib_cache_tokens = self._current_contrib_cache_tokens()
        return self._sparsity_pattern

    def update_bcs(
        self,
        dirichlet_bcs: Sequence[DirichletBC] | None = None,
        neumann_bcs: Sequence[NeumannBC] | None = None,
        *,
        body_force: Any = _UNSET,
        constraints: Sequence[MultiPointConstraint | PeriodicBC] | None = None,
    ) -> None:
        """Update boundary conditions, body force, and optional constraints in-place.

        Preserves compiled nonlinear JIT kernels (e.g., ``nl_std_fused``) across
        pure Dirichlet/Neumann/body-force updates ($O(1)$ XLA compilation across
        multi-step BC schedules), clearing ``_operator_cache``, evicting ``"lin_*"``
        cached linear kernels only if ``_has_nonzero_dirichlet`` flips, and
        rebuilding ``_constraint_system`` / clearing ``_jit_cache`` only when
        linear ``constraints`` are active or changed.
        """
        dirichlet_updated = dirichlet_bcs is not None
        if dirichlet_updated:
            self.dirichlet_bcs = tuple(dirichlet_bcs)
            self._dirichlet = compile_dirichlet_bcs(self.space, self.dirichlet_bcs)

        neumann_updated = neumann_bcs is not None
        if neumann_updated:
            self.neumann_bcs = tuple(neumann_bcs)
            self._neumann_load = assemble_external_load(
                self.space, neumann_bcs=self.neumann_bcs
            )

        body_updated = body_force is not _UNSET
        if body_updated:
            self.body_force = body_force
            self._interior_body_load = assemble_interior_body_load(
                self.space, body_force=self.body_force
            )

        if neumann_updated or body_updated:
            self._external_load = assemble_external_load(
                self.space, body_force=self.body_force, neumann_bcs=self.neumann_bcs
            )

        self._operator_cache.clear()

        prev_nz_dir = self._has_nonzero_dirichlet
        if dirichlet_updated:
            self._has_nonzero_dirichlet = (
                self._dirichlet.n_constrained > 0
                and bool(jnp.any(self._dirichlet.values != 0.0))
            )

        constraints_changed = False
        if constraints is not None:
            new_constraints = tuple(constraints)
            if not _constraints_equal(new_constraints, self.constraints):
                self.constraints = new_constraints
                constraints_changed = True

        if constraints_changed or (self.constraints and dirichlet_updated):
            self._constraint_system = (
                ConstraintSystem.from_bcs(
                    self.space, self.dirichlet_bcs, self.constraints
                )
                if self.constraints
                else None
            )
            self._jit_cache.clear()
        elif self._has_nonzero_dirichlet != prev_nz_dir:
            for k in [
                key
                for key in self._jit_cache
                if isinstance(key, tuple) and len(key) > 0 and str(key[0]).startswith("lin_")
            ]:
                del self._jit_cache[k]

    def init_state(self) -> Any:
        """Allocate initial quadrature-point internal state for stateful physics (or ``None``)."""
        if not self.physics.is_stateful:
            return None
        return self.physics.init_state(
            self.space.n_elements, self.space.geometry.x_q.shape[1]
        )

    def default_contrib_params(self) -> tuple[Any, ...]:
        """Return default parameter pytrees for ``self.contributions``."""
        return tuple(c.default_params() for c in self.contributions)

    def init_contrib_states(self) -> tuple[Any, ...]:
        """Allocate initial internal states for ``self.contributions``."""
        return tuple(
            c.init_state() if c.is_stateful else None
            for c in self.contributions
        )

    def _resolve_basis_params(self, basis_params: Any) -> Any:
        if basis_params is not None:
            return basis_params
        if self.space.trial_basis is not None:
            return self.space.trial_basis.default_params()
        return None

    def _resolve_quad_params(self, quad_params: Any) -> Any:
        if quad_params is not None:
            return quad_params
        if self.space.learned_quadrature is not None:
            return self.space.learned_quadrature.default_params()
        return None

    def _compute_loads_for_quad(
        self,
        quad_params: Any,
        *,
        load_scale: float = 1.0,
        use_default_quad: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        scale_f = float(load_scale)
        if use_default_quad or quad_params is None or not self.space.has_learned_quadrature:
            if scale_f == 1.0:
                return self._external_load, self._interior_body_load
            s = jnp.asarray(scale_f, dtype=jnp.float64)
            return self._external_load * s, self._interior_body_load * s

        if self.body_force is not None:
            ext = self._neumann_load + assemble_external_load(
                self.space, body_force=self.body_force, quad_params=quad_params
            )
            f_b = assemble_interior_body_load(
                self.space, body_force=self.body_force, quad_params=quad_params
            )
        else:
            ext = self._neumann_load
            f_b = self._interior_body_load
        if scale_f == 1.0:
            return ext, f_b
        s = jnp.asarray(scale_f, dtype=jnp.float64)
        return ext * s, f_b * s

    def _resolve_contrib_params(self, contrib_params: Sequence[Any] | None) -> tuple[Any, ...]:
        n_c = len(self.contributions)
        if n_c == 0:
            if contrib_params is not None and len(contrib_params) != 0:
                raise ValueError(
                    f"Problem has 0 contributions, but got {len(contrib_params)} contrib_params."
                )
            return ()
        if contrib_params is None:
            return self.default_contrib_params()
        if len(contrib_params) != n_c:
            raise ValueError(
                f"Expected {n_c} contrib_params entries, got {len(contrib_params)}."
            )
        return tuple(
            c.default_params() if p is None else p
            for c, p in zip(self.contributions, contrib_params)
        )

    def _resolve_contrib_states(self, contrib_states: Sequence[Any] | None) -> tuple[Any, ...]:
        n_c = len(self.contributions)
        if n_c == 0:
            if contrib_states is not None and len(contrib_states) != 0:
                raise ValueError(
                    f"Problem has 0 contributions, but got {len(contrib_states)} contrib_states."
                )
            return ()
        if contrib_states is None:
            return self.init_contrib_states()
        if len(contrib_states) != n_c:
            raise ValueError(
                f"Expected {n_c} contrib_states entries, got {len(contrib_states)}."
            )
        return tuple(
            (c.init_state() if (c.is_stateful and s is None) else s)
            for c, s in zip(self.contributions, contrib_states)
        )

    def _update_contrib_states(
        self,
        u_flat: jax.Array,
        contrib_states_old: tuple[Any, ...],
        contrib_params: tuple[Any, ...],
    ) -> tuple[Any, ...]:
        if not self.contributions:
            return ()
        return tuple(
            c.update_state(u_flat, st_i, cp_i) if c.is_stateful else None
            for c, st_i, cp_i in zip(self.contributions, contrib_states_old, contrib_params)
        )

    def _get_state_update_jit(self) -> Callable[..., tuple[Any, tuple[Any, ...]]]:
        key = ("state_update",)
        fn = self._jit_cache.get(key)
        if fn is not None:
            return fn

        @jax.jit
        def _update(u_flat, state_old, p_in, bp_in, f_b_in, cst_old, cp_in):
            st_new = update_quadrature_state(
                self.space,
                self.physics,
                u_flat,
                state_old,
                p_in,
                basis_params=bp_in,
                interior_body_load=f_b_in,
            )
            cst_new = self._update_contrib_states(u_flat, cst_old, cp_in)
            return st_new, cst_new

        self._jit_cache[key] = _update
        return _update

    def _mf_preconditioner_diag_and_blocks(
        self,
        u_eff: jax.Array | None,
        p_in: Any,
        bp_in: Any,
        f_b_in: jax.Array,
        st_in: Any,
        cp_in: tuple[Any, ...],
        cst_in: tuple[Any, ...],
        mask: jax.Array,
        qp_in: Any = None,
    ) -> tuple[jax.Array, jax.Array | None]:
        """Compute matrix-free diagonal and optional ``(V, U, U)`` nodal blocks."""
        u_comp = self.space.n_components
        if not self.space.is_petrov_galerkin:
            nodal_blocks = assemble_nodal_diagonal_blocks(
                self.space,
                self.physics,
                u_eff,
                p_in,
                constrained_mask=mask,
                state=st_in,
                quad_params=qp_in,
                contributions=self.contributions,
                contrib_params=cp_in,
                contrib_states=cst_in,
            )
            diag = jnp.diagonal(nodal_blocks, axis1=1, axis2=2).ravel()
            return diag, nodal_blocks

        K_e = assemble_element_stiffness(
            self.space,
            self.physics,
            u_eff,
            p_in,
            state=st_in,
            basis_params=bp_in,
            quad_params=qp_in,
            interior_body_load=f_b_in,
        )
        diag_e = jnp.diagonal(K_e, axis1=1, axis2=2)
        diag = (
            jnp.zeros((self.space.n_dofs,), dtype=K_e.dtype)
            .at[self.space.elem_dofs]
            .add(diag_e)
        )
        for c, cp, cst in zip(self.contributions, cp_in, cst_in):
            K_c = c.assemble_element_stiffness(u_eff, cp, cst)
            diag = diag.at[c.elem_dofs].add(jnp.diagonal(K_c, axis1=1, axis2=2))
        diag = jnp.where(mask, 1.0, diag)
        return diag, None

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
    ) -> tuple[CSRMatrix, jax.Array]:
        """Assemble constrained global linear system ``(K, rhs)`` on GPU."""
        self._sync_contrib_cache()
        p = self.physics.default_params() if params is None else params
        bp = self._resolve_basis_params(basis_params)
        use_def_q = quad_params is None
        qp = None if use_def_q else quad_params
        cp = self._resolve_contrib_params(contrib_params)
        st = self.init_state() if (self.physics.is_stateful and state is None) else state
        cst = self._resolve_contrib_states(contrib_states)
        ext_load, f_b = self._compute_loads_for_quad(qp, use_default_quad=use_def_q)
        cs = self._constraint_system
        pattern = self.sparsity_pattern

        if cs is not None:
            if self.effective_is_linear and not self.effective_is_stateful:
                K_raw = assemble_tangent_csr(
                    self.space,
                    self.physics,
                    None,
                    p,
                    state=st,
                    basis_params=bp,
                    quad_params=qp,
                    interior_body_load=f_b,
                    contributions=self.contributions,
                    contrib_params=cp,
                    contrib_states=cst,
                    sparsity_pattern=pattern,
                )
                K_red = cs.reduce_matrix_csr(K_raw)
                rhs_base = (
                    ext_load
                    - assemble_internal_residual(
                        self.space,
                        self.physics,
                        cs.g,
                        p,
                        state=st,
                        basis_params=bp,
                        quad_params=qp,
                        interior_body_load=f_b,
                        contributions=self.contributions,
                        contrib_params=cp,
                        contrib_states=cst,
                    )
                    if self.space.has_condensed_interior
                    else ext_load - K_raw.matvec(cs.g)
                )
                b_red = cs.restrict_residual(rhs_base)
                return K_red, b_red
            u_vec = cs.g if u is None else jnp.asarray(u, dtype=jnp.float64)
            K_raw = assemble_tangent_csr(
                self.space,
                self.physics,
                u_vec,
                p,
                state=st,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                contributions=self.contributions,
                contrib_params=cp,
                contrib_states=cst,
                sparsity_pattern=pattern,
            )
            K_red = cs.reduce_matrix_csr(K_raw)
            r_full = assemble_residual(
                self.space,
                self.physics,
                u_vec,
                p,
                external_load=ext_load,
                state=st,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                contributions=self.contributions,
                contrib_params=cp,
                contrib_states=cst,
            )
            return K_red, -cs.restrict_residual(r_full)

        mask = self._dirichlet.constrained_mask
        g_full = self._dirichlet.full_values

        if self.effective_is_linear and not self.effective_is_stateful:
            K_raw = assemble_tangent_csr(
                self.space,
                self.physics,
                None,
                p,
                state=st,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                contributions=self.contributions,
                contrib_params=cp,
                contrib_states=cst,
                sparsity_pattern=pattern,
            )
            K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
            rhs_free = (
                ext_load
                - assemble_internal_residual(
                    self.space,
                    self.physics,
                    g_full,
                    p,
                    state=st,
                    basis_params=bp,
                    quad_params=qp,
                    interior_body_load=f_b,
                    contributions=self.contributions,
                    contrib_params=cp,
                    contrib_states=cst,
                )
                if self.space.has_condensed_interior
                else ext_load - K_raw.matvec(g_full)
            )
            b_mod = jnp.where(mask, g_full, rhs_free)
            return K_bc, b_mod

        u_vec = (
            g_full
            if u is None
            else jnp.where(mask, g_full, jnp.asarray(u, dtype=jnp.float64))
        )
        K_raw = assemble_tangent_csr(
            self.space,
            self.physics,
            u_vec,
            p,
            state=st,
            basis_params=bp,
            quad_params=qp,
            interior_body_load=f_b,
            contributions=self.contributions,
            contrib_params=cp,
            contrib_states=cst,
            sparsity_pattern=pattern,
        )
        K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
        r_raw = assemble_residual(
            self.space,
            self.physics,
            u_vec,
            p,
            external_load=ext_load,
            state=st,
            basis_params=bp,
            quad_params=qp,
            interior_body_load=f_b,
            contributions=self.contributions,
            contrib_params=cp,
            contrib_states=cst,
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

        pattern = self.sparsity_pattern
        block_size = self.space.node_block_size
        sym = self.effective_is_symmetric
        has_nz_dir = self._has_nonzero_dirichlet
        has_cond_int = self.space.has_condensed_interior

        @jax.jit
        def _fused(p, bp, qp, cp, ext_load, f_b, g_full, mask, x0):
            K_raw = assemble_tangent_csr(
                self.space,
                self.physics,
                None,
                p,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                contributions=self.contributions,
                contrib_params=cp,
                sparsity_pattern=pattern,
            )
            K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
            if has_cond_int:
                rhs_free = ext_load - assemble_internal_residual(
                    self.space,
                    self.physics,
                    g_full,
                    p,
                    basis_params=bp,
                    quad_params=qp,
                    interior_body_load=f_b,
                    contributions=self.contributions,
                    contrib_params=cp,
                )
            else:
                rhs_free = ext_load - K_raw.matvec(g_full) if has_nz_dir else ext_load
            b_lift = jnp.where(mask, 0.0, rhs_free)
            x0_lift = jnp.where(mask, 0.0, x0 - g_full) if has_x0 else None
            if method == "direct":
                du, info = solve_direct(K_bc, b_lift, symmetric=sym)
            else:
                prec = build_jax_preconditioner(
                    prec_name,
                    K_bc,
                    block_size=block_size,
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

        pattern = self.sparsity_pattern
        has_nz_dir = self._has_nonzero_dirichlet
        has_cond_int = self.space.has_condensed_interior

        @jax.jit
        def _assemble(p, bp, qp, cp, ext_load, f_b, g_full, mask):
            K_raw = assemble_tangent_csr(
                self.space,
                self.physics,
                None,
                p,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                contributions=self.contributions,
                contrib_params=cp,
                sparsity_pattern=pattern,
            )
            K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
            if has_cond_int:
                rhs_free = ext_load - assemble_internal_residual(
                    self.space,
                    self.physics,
                    g_full,
                    p,
                    basis_params=bp,
                    quad_params=qp,
                    interior_body_load=f_b,
                    contributions=self.contributions,
                    contrib_params=cp,
                )
            else:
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

        sym = self.effective_is_symmetric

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

        block_size = self.space.node_block_size
        has_nz_dir = self._has_nonzero_dirichlet
        has_cond_int = self.space.has_condensed_interior
        is_pg = self.space.is_petrov_galerkin
        empty_cst = tuple(None for _ in self.contributions)

        @jax.jit
        def _fused_mf(p, bp, qp, cp, ext_load, f_b, g_full, mask, x0):
            matvec = make_matrix_free_operator(
                self.space,
                self.physics,
                None,
                p,
                mask,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                contributions=self.contributions,
                contrib_params=cp,
                contrib_states=empty_cst,
            )
            rhs_free = (
                ext_load
                - assemble_internal_residual(
                    self.space,
                    self.physics,
                    g_full,
                    p,
                    basis_params=bp,
                    quad_params=qp,
                    interior_body_load=f_b,
                    contributions=self.contributions,
                    contrib_params=cp,
                    contrib_states=empty_cst,
                )
                if (has_nz_dir or has_cond_int)
                else ext_load
            )
            b_lift = jnp.where(mask, 0.0, rhs_free)
            x0_lift = jnp.where(mask, 0.0, x0 - g_full) if has_x0 else None

            nodal_blocks = None
            diag = None
            if prec_name in ("jacobi", "block_jacobi", "chebyshev"):
                diag, nodal_blocks = self._mf_preconditioner_diag_and_blocks(
                    None, p, bp, f_b, None, cp, empty_cst, mask, qp_in=qp
                )

            prec = build_jax_preconditioner(
                prec_name if (not is_pg or prec_name != "block_jacobi") else "jacobi",
                matvec,
                block_size=block_size if not is_pg else 1,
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
        basis_params: Any = None,
        use_default_basis_params: bool = True,
        quad_params: Any = None,
        use_default_quad_params: bool = True,
        contrib_params: tuple[Any, ...] = (),
        use_default_contrib_params: bool = True,
        interior_body_load: jax.Array | None = None,
    ) -> tuple[jax.Array, LinearSolveInfo]:
        lin_cfg = cfg.to_linear_config()
        mask = self._dirichlet.constrained_mask
        g_full = self._dirichlet.full_values
        f_b = self._interior_body_load if interior_body_load is None else interior_body_load
        qp = None if use_default_quad_params else quad_params
        is_csr = cfg.operator == "csr"
        block_size = self.space.node_block_size
        sym = self.effective_is_symmetric

        method, prec_name = resolve_solver_choices(
            n_dofs=self.space.n_dofs,
            config=lin_cfg,
            is_csr=is_csr,
            symmetric=sym,
            block_size=block_size,
            has_diag=True,
            has_nodal_blocks=(block_size > 1 and not self.space.is_petrov_galerkin),
            reuse_operator=reuse_operator,
            traced=False,
        )

        has_x0 = u0 is not None
        x0_arr = jnp.asarray(u0, dtype=jnp.float64) if has_x0 else self._empty_x0
        can_cache_op = (
            reuse_operator
            and use_default_params
            and use_default_basis_params
            and use_default_quad_params
            and use_default_contrib_params
        )

        if not is_csr:
            fused_mf = self._get_linear_mf_fused_jit(method, prec_name, lin_cfg, has_x0)
            return fused_mf(params, basis_params, qp, contrib_params, ext_load, f_b, g_full, mask, x0_arr)

        if prec_name == "amg" or can_cache_op:
            op_key = (method, prec_name)
            cached = self._operator_cache.get(op_key) if can_cache_op else None
            if cached is not None:
                K_raw, K_bc, b_lift_cached, prec = cached
                if is_unit_load:
                    b_lift = b_lift_cached
                else:
                    if self.space.has_condensed_interior:
                        rhs_free = ext_load - assemble_internal_residual(
                            self.space,
                            self.physics,
                            g_full,
                            params,
                            basis_params=basis_params,
                            quad_params=qp,
                            interior_body_load=f_b,
                            contributions=self.contributions,
                            contrib_params=contrib_params,
                        )
                    else:
                        rhs_free = (
                            ext_load - K_raw.matvec(g_full)
                            if self._has_nonzero_dirichlet
                            else ext_load
                        )
                    b_lift = jnp.where(mask, 0.0, rhs_free)
            else:
                assemble_fn = self._get_linear_csr_assemble_jit()
                K_raw, K_bc, b_lift = assemble_fn(
                    params, basis_params, qp, contrib_params, ext_load, f_b, g_full, mask
                )
                if method == "direct":
                    prec = None
                elif prec_name == "amg":
                    prec = SmoothedAggregationAMG.from_csr(
                        K_bc,
                        block_size=block_size,
                        constrained_mask=mask,
                    )
                else:
                    pattern = self.sparsity_pattern
                    prec = build_jax_preconditioner(
                        prec_name,
                        K_bc,
                        block_size=block_size,
                        diag_idx=pattern.diag_idx,
                        rows=pattern.rows,
                        constrained_mask=mask,
                    )
                if can_cache_op and is_unit_load:
                    self._operator_cache[op_key] = (K_raw, K_bc, b_lift, prec)

            solve_only = self._get_csr_solve_only_jit(method, prec_name, lin_cfg, has_x0)
            return solve_only(K_bc, b_lift, prec, g_full, mask, x0_arr)

        fused = self._get_linear_csr_fused_jit(method, prec_name, lin_cfg, has_x0)
        return fused(params, basis_params, qp, contrib_params, ext_load, f_b, g_full, mask, x0_arr)

    def _solve_linear_constrained(
        self,
        cfg: SolverConfig,
        params: Any,
        u0: jax.Array | None,
        reuse_operator: bool,
        use_default_params: bool,
        ext_load: jax.Array,
        basis_params: Any = None,
        use_default_basis_params: bool = True,
        quad_params: Any = None,
        use_default_quad_params: bool = True,
        contrib_params: tuple[Any, ...] = (),
        use_default_contrib_params: bool = True,
        interior_body_load: jax.Array | None = None,
    ) -> tuple[jax.Array, LinearSolveInfo]:
        assert self._constraint_system is not None
        cs = self._constraint_system
        lin_cfg = cfg.to_linear_config()
        sym = self.effective_is_symmetric
        f_b = self._interior_body_load if interior_body_load is None else interior_body_load
        qp = None if use_default_quad_params else quad_params
        can_cache_op = (
            reuse_operator
            and use_default_params
            and use_default_basis_params
            and use_default_quad_params
            and use_default_contrib_params
        )

        if cfg.operator == "csr":
            op_key = ("constrained_csr", cfg.method, cfg.preconditioner)
            cached = self._operator_cache.get(op_key) if can_cache_op else None
            if cached is not None:
                K_raw, K_red, prec = cached
            else:
                K_raw = assemble_tangent_csr(
                    self.space,
                    self.physics,
                    None,
                    params,
                    basis_params=basis_params,
                    quad_params=qp,
                    interior_body_load=f_b,
                    contributions=self.contributions,
                    contrib_params=contrib_params,
                    sparsity_pattern=self.sparsity_pattern,
                )
                K_red = cs.reduce_matrix_csr(K_raw)
                method_r, prec_r = resolve_solver_choices(
                    n_dofs=cs.n_reduced,
                    config=lin_cfg,
                    is_csr=True,
                    symmetric=sym,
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
                if can_cache_op:
                    self._operator_cache[op_key] = (K_raw, K_red, prec)

            rhs_base = (
                ext_load
                - assemble_internal_residual(
                    self.space,
                    self.physics,
                    cs.g,
                    params,
                    basis_params=basis_params,
                    quad_params=qp,
                    interior_body_load=f_b,
                    contributions=self.contributions,
                    contrib_params=contrib_params,
                )
                if self.space.has_condensed_interior
                else ext_load - K_raw.matvec(cs.g)
            )
            b_red = cs.restrict_residual(rhs_base)
            x0_red = (
                None
                if u0 is None
                else cs.reduce_initial_guess(jnp.asarray(u0, dtype=jnp.float64))
            )
            u_red, info = solve_linear(
                K_red,
                b_red,
                lin_cfg,
                x0=x0_red,
                preconditioner=prec,
                symmetric=sym,
                block_size=1,
                reuse_operator=reuse_operator,
                transpose_matvec=K_red.rmatvec,
            )
            return cs.prolongate(u_red), info

        full_mv = make_matrix_free_operator(
            self.space,
            self.physics,
            None,
            params,
            None,
            basis_params=basis_params,
            quad_params=qp,
            interior_body_load=f_b,
            contributions=self.contributions,
            contrib_params=contrib_params,
        )
        red_mv = cs.reduce_matvec(full_mv)
        r_g = assemble_internal_residual(
            self.space,
            self.physics,
            cs.g,
            params,
            basis_params=basis_params,
            quad_params=qp,
            interior_body_load=f_b,
            contributions=self.contributions,
            contrib_params=contrib_params,
        )
        b_red = cs.restrict_residual(ext_load - r_g)
        x0_red = (
            None
            if u0 is None
            else cs.reduce_initial_guess(jnp.asarray(u0, dtype=jnp.float64))
        )
        u_red, info = solve_linear(
            red_mv,
            b_red,
            lin_cfg,
            x0=x0_red,
            symmetric=sym,
            block_size=1,
        )
        return cs.prolongate(u_red), info

    def _get_nonlinear_std_fused_jit(
        self,
        nl_cfg: NonlinearSolverConfig,
        method: str,
        prec_name: str,
    ) -> Callable[..., tuple[jax.Array, NonlinearSolveInfo, Any, tuple[Any, ...]]]:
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

        pattern = self.sparsity_pattern if lin_cfg.operator == "csr" else None
        block_size = self.space.node_block_size
        is_pg = self.space.is_petrov_galerkin
        sym = self.effective_is_symmetric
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
            bp_in: Any,
            qp_in: Any,
            cp_in: tuple[Any, ...],
            u0_proj: jax.Array,
            ext_load_in: jax.Array,
            f_b_in: jax.Array,
            g_full: jax.Array,
            mask: jax.Array,
            st_old: Any,
            cst_old: tuple[Any, ...],
        ) -> tuple[jax.Array, NonlinearSolveInfo, Any, tuple[Any, ...]]:
            def residual_bc(u: jax.Array, arg_pack: Any) -> jax.Array:
                p_a, bp_a, qp_a, cp_a = arg_pack
                u_eff = jnp.where(mask, g_full, u)
                r_raw = assemble_residual(
                    self.space,
                    self.physics,
                    u_eff,
                    p_a,
                    external_load=ext_load_in,
                    state=st_old,
                    basis_params=bp_a,
                    quad_params=qp_a,
                    interior_body_load=f_b_in,
                    contributions=self.contributions,
                    contrib_params=cp_a,
                    contrib_states=cst_old,
                )
                return jnp.where(mask, u - g_full, r_raw)

            def tangent_solve_fn(
                u: jax.Array, arg_pack: Any, rhs: jax.Array, *, transpose: bool = False
            ) -> tuple[jax.Array, LinearSolveInfo]:
                p_a, bp_a, qp_a, cp_a = arg_pack
                u_eff = jnp.where(mask, g_full, u)
                if resolved_lin_cfg.operator == "csr":
                    assert pattern is not None
                    K_raw = assemble_tangent_csr(
                        self.space,
                        self.physics,
                        u_eff,
                        p_a,
                        state=st_old,
                        basis_params=bp_a,
                        quad_params=qp_a,
                        interior_body_load=f_b_in,
                        contributions=self.contributions,
                        contrib_params=cp_a,
                        contrib_states=cst_old,
                        sparsity_pattern=pattern,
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
                            block_size=block_size,
                            diag=K_bc.diagonal(diag_idx=pattern.diag_idx),
                            constrained_mask=mask,
                            transpose_matvec=K_bc.matvec,
                        )
                    return solve_linear(
                        K_bc,
                        rhs,
                        resolved_lin_cfg,
                        symmetric=sym,
                        block_size=block_size,
                        diag_idx=pattern.diag_idx,
                        rows=pattern.rows,
                        constrained_mask=mask,
                        transpose_matvec=K_bc.rmatvec,
                    )

                matvec = make_matrix_free_operator(
                    self.space,
                    self.physics,
                    u_eff,
                    p_a,
                    mask,
                    state=st_old,
                    basis_params=bp_a,
                    quad_params=qp_a,
                    interior_body_load=f_b_in,
                    contributions=self.contributions,
                    contrib_params=cp_a,
                    contrib_states=cst_old,
                )
                diag, nodal_blocks = self._mf_preconditioner_diag_and_blocks(
                    u_eff, p_a, bp_a, f_b_in, st_old, cp_a, cst_old, mask, qp_in=qp_a
                )
                op = matvec
                if transpose and not sym:
                    zero_v = jnp.zeros_like(rhs)
                    op = lambda v: jax.linear_transpose(matvec, zero_v)(v)[0]
                return solve_linear(
                    op,
                    rhs,
                    resolved_lin_cfg,
                    symmetric=sym,
                    block_size=block_size if not is_pg else 1,
                    diag=diag,
                    nodal_blocks=nodal_blocks,
                    constrained_mask=mask,
                )

            u_sol, info = newton_solve(
                residual_bc,
                tangent_solve_fn,
                u0_proj,
                (p_in, bp_in, qp_in, cp_in),
                resolved_nl_cfg,
                symmetric=sym,
            )
            st_new = update_quadrature_state(
                self.space,
                self.physics,
                u_sol,
                st_old,
                p_in,
                basis_params=bp_in,
                quad_params=qp_in,
                interior_body_load=f_b_in,
            )
            cst_new = self._update_contrib_states(u_sol, cst_old, cp_in)
            return u_sol, info, st_new, cst_new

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
            def _res_jit(u, p_in, bp_in, cp_in, ext_load_in, f_b_in, g_full, mask, st_old, cst_old):
                u_eff = jnp.where(mask, g_full, u)
                r_raw = assemble_residual(
                    self.space,
                    self.physics,
                    u_eff,
                    p_in,
                    external_load=ext_load_in,
                    state=st_old,
                    basis_params=bp_in,
                    interior_body_load=f_b_in,
                    contributions=self.contributions,
                    contrib_params=cp_in,
                    contrib_states=cst_old,
                )
                return jnp.where(mask, u - g_full, r_raw)

            self._jit_cache[res_key] = _res_jit
            res_fn = _res_jit

        asm_key = ("nl_std_assemble_csr",)
        asm_fn = self._jit_cache.get(asm_key)
        if asm_fn is None:
            pattern = self.sparsity_pattern

            @jax.jit
            def _asm_jit(u, p_in, bp_in, cp_in, f_b_in, g_full, mask, st_old, cst_old):
                u_eff = jnp.where(mask, g_full, u)
                K_raw = assemble_tangent_csr(
                    self.space,
                    self.physics,
                    u_eff,
                    p_in,
                    state=st_old,
                    basis_params=bp_in,
                    interior_body_load=f_b_in,
                    contributions=self.contributions,
                    contrib_params=cp_in,
                    contrib_states=cst_old,
                    sparsity_pattern=pattern,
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
        interior_body_load: jax.Array | None = None,
        state: Any = None,
        basis_params: Any = None,
        quad_params: Any = None,
        contrib_params: tuple[Any, ...] = (),
        contrib_states: tuple[Any, ...] | None = None,
    ) -> tuple[jax.Array, NonlinearSolveInfo, Any, tuple[Any, ...]]:
        mask = self._dirichlet.constrained_mask
        g_full = self._dirichlet.full_values
        ext_load_arr = self._external_load if ext_load is None else ext_load
        f_b_arr = self._interior_body_load if interior_body_load is None else interior_body_load
        bp = self._resolve_basis_params(basis_params)
        qp = quad_params
        st_old = self.init_state() if (self.physics.is_stateful and state is None) else state
        cst_old = self._resolve_contrib_states(contrib_states)
        block_size = self.space.node_block_size
        is_pg = self.space.is_petrov_galerkin
        sym = self.effective_is_symmetric

        nl_cfg = cfg.to_nonlinear_config()
        lin_cfg = nl_cfg.linear
        pattern = self.sparsity_pattern if lin_cfg.operator == "csr" else None
        if ad_safe and lin_cfg.preconditioner == "amg":
            lin_cfg = replace(lin_cfg, preconditioner="auto")
            nl_cfg = replace(nl_cfg, linear=lin_cfg)

        u0_raw = self.space.zeros() if u0 is None else jnp.asarray(u0, dtype=jnp.float64)
        u0_proj = jnp.where(mask, g_full, u0_raw)

        if not ad_safe:
            is_csr = lin_cfg.operator == "csr"
            method, prec_name = resolve_solver_choices(
                n_dofs=self.space.n_dofs,
                config=lin_cfg,
                is_csr=is_csr,
                symmetric=sym,
                block_size=block_size,
                has_diag=True,
                has_nodal_blocks=(block_size > 1 and not is_pg),
                reuse_operator=False,
                traced=False,
            )
            if not (is_csr and method != "direct" and prec_name == "amg"):
                fused_nl = self._get_nonlinear_std_fused_jit(nl_cfg, method, prec_name)
                return fused_nl(
                    params, bp, qp, contrib_params, u0_proj, ext_load_arr, f_b_arr, g_full, mask, st_old, cst_old
                )

            if qp is None:
                res_jit, asm_jit, slv_jit = self._get_nl_amg_step_jits(method, lin_cfg)

                def residual_bc_amg(u: jax.Array, arg_pack: Any) -> jax.Array:
                    p_a, bp_a, cp_a = arg_pack
                    return res_jit(u, p_a, bp_a, cp_a, ext_load_arr, f_b_arr, g_full, mask, st_old, cst_old)

                def tangent_solve_amg(
                    u: jax.Array, arg_pack: Any, rhs: jax.Array, *, transpose: bool = False
                ) -> tuple[jax.Array, LinearSolveInfo]:
                    p_a, bp_a, cp_a = arg_pack
                    K_bc = asm_jit(u, p_a, bp_a, cp_a, f_b_arr, g_full, mask, st_old, cst_old)
                    if transpose and not sym:
                        assert pattern is not None
                        return solve_linear(
                            K_bc.rmatvec,
                            rhs,
                            lin_cfg,
                            symmetric=False,
                            block_size=block_size,
                            diag=K_bc.diagonal(diag_idx=pattern.diag_idx),
                            constrained_mask=mask,
                            transpose_matvec=K_bc.matvec,
                        )
                    prec = SmoothedAggregationAMG.from_csr(
                        K_bc,
                        block_size=block_size,
                        constrained_mask=mask,
                    )
                    return slv_jit(K_bc, rhs, prec)

                u_sol, info = newton_solve(
                    residual_bc_amg,
                    tangent_solve_amg,
                    u0_proj,
                    (params, bp, contrib_params),
                    nl_cfg,
                    symmetric=sym,
                )
                if self.effective_is_stateful:
                    st_new, cst_new = self._get_state_update_jit()(
                        u_sol, st_old, params, bp, f_b_arr, cst_old, contrib_params
                    )
                else:
                    st_new, cst_new = None, tuple(None for _ in self.contributions)
                return u_sol, info, st_new, cst_new

        def residual_bc(u: jax.Array, bundle: Any) -> jax.Array:
            p_in, bp_in, qp_in, cp_in, st_in, cst_in, ext_in, fb_in = bundle
            u_eff = jnp.where(mask, g_full, u)
            r_raw = assemble_residual(
                self.space,
                self.physics,
                u_eff,
                p_in,
                external_load=ext_in,
                state=st_in,
                basis_params=bp_in,
                quad_params=qp_in,
                interior_body_load=fb_in,
                contributions=self.contributions,
                contrib_params=cp_in,
                contrib_states=cst_in,
            )
            return jnp.where(mask, u - g_full, r_raw)

        def tangent_solve_fn(
            u: jax.Array, bundle: Any, rhs: jax.Array, *, transpose: bool = False
        ) -> tuple[jax.Array, LinearSolveInfo]:
            p_in, bp_in, qp_in, cp_in, st_in, cst_in, _, fb_in = bundle
            u_eff = jnp.where(mask, g_full, u)
            if lin_cfg.operator == "csr":
                assert pattern is not None
                K_raw = assemble_tangent_csr(
                    self.space,
                    self.physics,
                    u_eff,
                    p_in,
                    state=st_in,
                    basis_params=bp_in,
                    quad_params=qp_in,
                    interior_body_load=fb_in,
                    contributions=self.contributions,
                    contrib_params=cp_in,
                    contrib_states=cst_in,
                    sparsity_pattern=pattern,
                )
                K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
                if transpose and not sym:
                    if lin_cfg.method == "direct":
                        return solve_direct(K_bc.todense().T, rhs, symmetric=False)
                    return solve_linear(
                        K_bc.rmatvec,
                        rhs,
                        lin_cfg,
                        symmetric=False,
                        block_size=block_size,
                        diag=K_bc.diagonal(diag_idx=pattern.diag_idx),
                        constrained_mask=mask,
                        transpose_matvec=K_bc.matvec,
                    )
                return solve_linear(
                    K_bc,
                    rhs,
                    lin_cfg,
                    symmetric=sym,
                    block_size=block_size,
                    diag_idx=pattern.diag_idx,
                    rows=pattern.rows,
                    constrained_mask=mask,
                    transpose_matvec=K_bc.rmatvec,
                )

            matvec = make_matrix_free_operator(
                self.space,
                self.physics,
                u_eff,
                p_in,
                mask,
                state=st_in,
                basis_params=bp_in,
                quad_params=qp_in,
                interior_body_load=fb_in,
                contributions=self.contributions,
                contrib_params=cp_in,
                contrib_states=cst_in,
            )
            diag, nodal_blocks = self._mf_preconditioner_diag_and_blocks(
                u_eff, p_in, bp_in, fb_in, st_in, cp_in, cst_in, mask, qp_in=qp_in
            )
            op = matvec
            if transpose and not sym:
                zero_v = jnp.zeros_like(rhs)
                op = lambda v: jax.linear_transpose(matvec, zero_v)(v)[0]
            return solve_linear(
                op,
                rhs,
                lin_cfg,
                symmetric=sym,
                block_size=block_size if not is_pg else 1,
                diag=diag,
                nodal_blocks=nodal_blocks,
                constrained_mask=mask,
            )

        u_sol, info = newton_solve(
            residual_bc,
            tangent_solve_fn,
            u0_proj,
            (params, bp, qp, contrib_params, st_old, cst_old, ext_load_arr, f_b_arr),
            nl_cfg,
            symmetric=sym,
        )
        st_new = update_quadrature_state(
            self.space,
            self.physics,
            u_sol,
            st_old,
            params,
            basis_params=bp,
            quad_params=qp,
            interior_body_load=f_b_arr,
        )
        cst_new = self._update_contrib_states(u_sol, cst_old, contrib_params)
        return u_sol, info, st_new, cst_new

    def _solve_nonlinear_constrained(
        self,
        cfg: SolverConfig,
        params: Any,
        u0: jax.Array | None,
        *,
        ad_safe: bool = False,
        T_dense: jax.Array | None = None,
        ext_load: jax.Array | None = None,
        interior_body_load: jax.Array | None = None,
        state: Any = None,
        basis_params: Any = None,
        quad_params: Any = None,
        contrib_params: tuple[Any, ...] = (),
        contrib_states: tuple[Any, ...] | None = None,
    ) -> tuple[jax.Array, NonlinearSolveInfo, Any, tuple[Any, ...]]:
        assert self._constraint_system is not None
        cs = self._constraint_system
        nl_cfg = cfg.to_nonlinear_config()
        lin_cfg = nl_cfg.linear
        if ad_safe and lin_cfg.preconditioner == "amg":
            lin_cfg = replace(lin_cfg, preconditioner="auto")
            nl_cfg = replace(nl_cfg, linear=lin_cfg)
        ext_load_arr = self._external_load if ext_load is None else ext_load
        f_b_arr = self._interior_body_load if interior_body_load is None else interior_body_load
        bp = self._resolve_basis_params(basis_params)
        qp = quad_params
        st_old = self.init_state() if (self.physics.is_stateful and state is None) else state
        cst_old = self._resolve_contrib_states(contrib_states)
        sym = self.effective_is_symmetric

        u0_full = self.space.zeros() if u0 is None else jnp.asarray(u0, dtype=jnp.float64)
        u0_red = cs.reduce_initial_guess(u0_full)

        if not ad_safe and lin_cfg.operator == "csr" and qp is None:
            res_key = ("nl_constrained_res",)
            res_jit = self._jit_cache.get(res_key)
            if res_jit is None:
                @jax.jit
                def _res_c_jit(u_red_in, p_in, bp_in, cp_in, ext_in, fb_in, st_in, cst_in):
                    u_full = cs.prolongate(u_red_in)
                    r_full = assemble_residual(
                        self.space,
                        self.physics,
                        u_full,
                        p_in,
                        external_load=ext_in,
                        state=st_in,
                        basis_params=bp_in,
                        interior_body_load=fb_in,
                        contributions=self.contributions,
                        contrib_params=cp_in,
                        contrib_states=cst_in,
                    )
                    return cs.restrict_residual(r_full)

                self._jit_cache[res_key] = _res_c_jit
                res_jit = _res_c_jit

            asm_key = ("nl_constrained_asm",)
            asm_jit = self._jit_cache.get(asm_key)
            if asm_jit is None:
                pattern = self.sparsity_pattern

                @jax.jit
                def _asm_c_jit(u_red_in, p_in, bp_in, cp_in, fb_in, st_in, cst_in):
                    u_full = cs.prolongate(u_red_in)
                    return assemble_tangent_csr(
                        self.space,
                        self.physics,
                        u_full,
                        p_in,
                        state=st_in,
                        basis_params=bp_in,
                        interior_body_load=fb_in,
                        contributions=self.contributions,
                        contrib_params=cp_in,
                        contrib_states=cst_in,
                        sparsity_pattern=pattern,
                    )

                self._jit_cache[asm_key] = _asm_c_jit
                asm_jit = _asm_c_jit

            def residual_red(u_red: jax.Array, arg_pack: Any) -> jax.Array:
                p_a, bp_a, cp_a = arg_pack
                return res_jit(u_red, p_a, bp_a, cp_a, ext_load_arr, f_b_arr, st_old, cst_old)

            def tangent_solve_red(
                u_red: jax.Array, arg_pack: Any, rhs: jax.Array, *, transpose: bool = False
            ) -> tuple[jax.Array, LinearSolveInfo]:
                p_a, bp_a, cp_a = arg_pack
                K_raw = asm_jit(u_red, p_a, bp_a, cp_a, f_b_arr, st_old, cst_old)
                K_red = cs.reduce_matrix_csr(K_raw)
                if transpose and not sym:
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
                    symmetric=sym,
                    block_size=1,
                    transpose_matvec=K_red.rmatvec,
                )

            u_red_star, info = newton_solve(
                residual_red,
                tangent_solve_red,
                u0_red,
                (params, bp, contrib_params),
                nl_cfg,
                symmetric=sym,
            )
            u_full_star = cs.prolongate(u_red_star)
            if self.effective_is_stateful:
                st_new, cst_new = self._get_state_update_jit()(
                    u_full_star, st_old, params, bp, f_b_arr, cst_old, contrib_params
                )
            else:
                st_new, cst_new = None, tuple(None for _ in self.contributions)
            return u_full_star, info, st_new, cst_new

        pattern = self.sparsity_pattern if lin_cfg.operator == "csr" else None

        def residual_red(u_red: jax.Array, bundle: Any) -> jax.Array:
            p_in, bp_in, qp_in, cp_in, st_in, cst_in, ext_in, fb_in = bundle
            u_full = cs.prolongate(u_red)
            r_full = assemble_residual(
                self.space,
                self.physics,
                u_full,
                p_in,
                external_load=ext_in,
                state=st_in,
                basis_params=bp_in,
                quad_params=qp_in,
                interior_body_load=fb_in,
                contributions=self.contributions,
                contrib_params=cp_in,
                contrib_states=cst_in,
            )
            return cs.restrict_residual(r_full)

        def tangent_solve_red(
            u_red: jax.Array, bundle: Any, rhs: jax.Array, *, transpose: bool = False
        ) -> tuple[jax.Array, LinearSolveInfo]:
            p_in, bp_in, qp_in, cp_in, st_in, cst_in, _, fb_in = bundle
            u_full = cs.prolongate(u_red)
            if ad_safe and lin_cfg.method == "direct" and lin_cfg.operator == "csr":
                K_raw = assemble_tangent_csr(
                    self.space,
                    self.physics,
                    u_full,
                    p_in,
                    state=st_in,
                    basis_params=bp_in,
                    quad_params=qp_in,
                    interior_body_load=fb_in,
                    contributions=self.contributions,
                    contrib_params=cp_in,
                    contrib_states=cst_in,
                    sparsity_pattern=pattern,
                )
                T_mat = cs.T.todense() if T_dense is None else T_dense
                K_red_dense = T_mat.T @ (K_raw.todense() @ T_mat)
                if transpose and not sym:
                    K_red_dense = K_red_dense.T
                return solve_direct(
                    K_red_dense, rhs, symmetric=(sym and not transpose)
                )

            full_mv = make_matrix_free_operator(
                self.space,
                self.physics,
                u_full,
                p_in,
                None,
                state=st_in,
                basis_params=bp_in,
                quad_params=qp_in,
                interior_body_load=fb_in,
                contributions=self.contributions,
                contrib_params=cp_in,
                contrib_states=cst_in,
            )
            red_mv = cs.reduce_matvec(full_mv)
            op = red_mv
            if transpose and not sym:
                zero_v = jnp.zeros_like(rhs)
                op = lambda v: jax.linear_transpose(red_mv, zero_v)(v)[0]
            return solve_linear(
                op,
                rhs,
                lin_cfg,
                symmetric=sym,
                block_size=1,
            )

        u_red_star, info = newton_solve(
            residual_red,
            tangent_solve_red,
            u0_red,
            (params, bp, qp, contrib_params, st_old, cst_old, ext_load_arr, f_b_arr),
            nl_cfg,
            symmetric=sym,
        )
        u_full_star = cs.prolongate(u_red_star)
        st_new = update_quadrature_state(
            self.space,
            self.physics,
            u_full_star,
            st_old,
            params,
            basis_params=bp,
            quad_params=qp,
            interior_body_load=f_b_arr,
        )
        cst_new = self._update_contrib_states(u_full_star, cst_old, contrib_params)
        return u_full_star, info, st_new, cst_new

    def _build_picard_callbacks(
        self,
        pic_cfg: PicardSolverConfig,
        method: str,
        prec_name: str,
        pattern: SparsityPattern | None,
        g_full: jax.Array,
        mask: jax.Array,
    ):
        block_size = self.space.node_block_size
        is_pg = self.space.is_petrov_galerkin
        sym = self.effective_is_symmetric
        resolved_lin = LinearSolverConfig(
            method=method,  # type: ignore[arg-type]
            preconditioner=prec_name,  # type: ignore[arg-type]
            operator=pic_cfg.linear.operator,
            rtol=pic_cfg.linear.rtol,
            atol=pic_cfg.linear.atol,
            max_iter=pic_cfg.linear.max_iter,
            gmres_restart=pic_cfg.linear.gmres_restart,
        )

        def residual_bc(u: jax.Array, bundle: Any) -> jax.Array:
            phys_p, bas_p, quad_p, cp_in, st_in, cst_in, ext_load_in, f_b_in = bundle
            u_eff = jnp.where(mask, g_full, u)
            r_raw = assemble_residual(
                self.space,
                self.physics,
                u_eff,
                phys_p,
                external_load=ext_load_in,
                state=st_in,
                basis_params=bas_p,
                quad_params=quad_p,
                interior_body_load=f_b_in,
                contributions=self.contributions,
                contrib_params=cp_in,
                contrib_states=cst_in,
            )
            return jnp.where(mask, u - g_full, r_raw)

        def lagged_solve_fn(
            u_lag: jax.Array, bundle: Any, rhs: jax.Array, *, transpose: bool = False
        ) -> tuple[jax.Array, LinearSolveInfo]:
            phys_p, bas_p, quad_p, cp_in, st_in, cst_in, _, f_b_in = bundle
            u_eff = jnp.where(mask, g_full, u_lag)
            if resolved_lin.operator == "csr":
                assert pattern is not None
                K_raw = assemble_tangent_csr(
                    self.space,
                    self.physics,
                    u_eff,
                    phys_p,
                    state=st_in,
                    basis_params=bas_p,
                    quad_params=quad_p,
                    interior_body_load=f_b_in,
                    contributions=self.contributions,
                    contrib_params=cp_in,
                    contrib_states=cst_in,
                    sparsity_pattern=pattern,
                )
                K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
                if transpose and not sym:
                    if method == "direct":
                        return solve_direct(K_bc.todense().T, rhs, symmetric=False)
                    return solve_linear(
                        K_bc.rmatvec,
                        rhs,
                        resolved_lin,
                        symmetric=False,
                        block_size=1,
                        diag=K_bc.diagonal(diag_idx=pattern.diag_idx),
                        constrained_mask=mask,
                        transpose_matvec=K_bc.matvec,
                    )
                return solve_linear(
                    K_bc,
                    rhs,
                    resolved_lin,
                    symmetric=sym,
                    block_size=block_size,
                    diag_idx=pattern.diag_idx,
                    rows=pattern.rows,
                    constrained_mask=mask,
                    transpose_matvec=K_bc.rmatvec,
                )

            matvec = make_matrix_free_operator(
                self.space,
                self.physics,
                u_eff,
                phys_p,
                mask,
                state=st_in,
                basis_params=bas_p,
                quad_params=quad_p,
                interior_body_load=f_b_in,
                contributions=self.contributions,
                contrib_params=cp_in,
                contrib_states=cst_in,
            )
            diag, nodal_blocks = self._mf_preconditioner_diag_and_blocks(
                u_eff, phys_p, bas_p, f_b_in, st_in, cp_in, cst_in, mask, qp_in=quad_p
            )
            op = matvec
            if transpose and not sym:
                zero_v = jnp.zeros_like(rhs)
                op = lambda v: jax.linear_transpose(matvec, zero_v)(v)[0]
            return solve_linear(
                op,
                rhs,
                resolved_lin,
                symmetric=sym,
                block_size=block_size if not is_pg else 1,
                diag=diag,
                nodal_blocks=nodal_blocks,
                constrained_mask=mask,
            )

        adjoint_prec_fn = None
        if method != "direct" and resolved_lin.operator == "csr":
            assert pattern is not None

            def adjoint_prec_fn(
                u_star: jax.Array, bundle: Any, *, transpose: bool = False
            ) -> Any:
                phys_p, bas_p, quad_p, cp_in, st_in, cst_in, _, f_b_in = bundle
                u_eff = jnp.where(mask, g_full, u_star)
                K_raw = assemble_tangent_csr(
                    self.space,
                    self.physics,
                    u_eff,
                    phys_p,
                    state=st_in,
                    basis_params=bas_p,
                    quad_params=quad_p,
                    interior_body_load=f_b_in,
                    contributions=self.contributions,
                    contrib_params=cp_in,
                    contrib_states=cst_in,
                    sparsity_pattern=pattern,
                )
                K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
                p_obj = build_jax_preconditioner(
                    prec_name,
                    K_bc,
                    block_size=block_size,
                    diag_idx=pattern.diag_idx,
                    rows=pattern.rows,
                    constrained_mask=mask,
                )
                if transpose and isinstance(p_obj, BlockJacobiPreconditioner):
                    return BlockJacobiPreconditioner(
                        inv_blocks=jnp.swapaxes(p_obj.inv_blocks, -1, -2)
                    )
                return p_obj

        return residual_bc, lagged_solve_fn, adjoint_prec_fn

    def _get_picard_std_fused_jit(
        self,
        pic_cfg: PicardSolverConfig,
        method: str,
        prec_name: str,
    ) -> Callable[..., tuple[jax.Array, NonlinearSolveInfo, Any, tuple[Any, ...]]]:
        lin_cfg = pic_cfg.linear
        key = (
            "picard_std_fused",
            method,
            prec_name,
            lin_cfg.operator,
            lin_cfg.rtol,
            lin_cfg.atol,
            lin_cfg.max_iter,
            lin_cfg.gmres_restart,
            pic_cfg.max_iter,
            pic_cfg.rtol,
            pic_cfg.atol,
            pic_cfg.relaxation,
            pic_cfg.backtracking,
            pic_cfg.backtracking_max_steps,
        )
        fn = self._jit_cache.get(key)
        if fn is not None:
            return fn

        pattern = self.sparsity_pattern if lin_cfg.operator == "csr" else None

        @jax.jit
        def _fused_picard(
            bundle: Any,
            u0_proj: jax.Array,
            g_full: jax.Array,
            mask: jax.Array,
        ) -> tuple[jax.Array, NonlinearSolveInfo, Any, tuple[Any, ...]]:
            phys_p, bas_p, quad_p, cp_in, st_in, cst_in, _, f_b_in = bundle
            residual_bc, lagged_solve_fn, adjoint_prec_fn = self._build_picard_callbacks(
                pic_cfg, method, prec_name, pattern, g_full, mask
            )
            u_sol, info = picard_solve(
                residual_bc,
                lagged_solve_fn,
                u0_proj,
                bundle,
                pic_cfg,
                adjoint_preconditioner_fn=adjoint_prec_fn,
            )
            st_new = update_quadrature_state(
                self.space,
                self.physics,
                u_sol,
                st_in,
                phys_p,
                basis_params=bas_p,
                quad_params=quad_p,
                interior_body_load=f_b_in,
            )
            cst_new = self._update_contrib_states(u_sol, cst_in, cp_in)
            return u_sol, info, st_new, cst_new

        self._jit_cache[key] = _fused_picard
        return _fused_picard

    def _solve_picard_standard(
        self,
        cfg: SolverConfig,
        params: Any,
        basis_params: Any,
        u0: jax.Array | None,
        *,
        ad_safe: bool = False,
        ext_load: jax.Array | None = None,
        interior_body_load: jax.Array | None = None,
        state: Any = None,
        quad_params: Any = None,
        contrib_params: tuple[Any, ...] = (),
        contrib_states: tuple[Any, ...] | None = None,
    ) -> tuple[jax.Array, NonlinearSolveInfo, Any, tuple[Any, ...]]:
        mask = self._dirichlet.constrained_mask
        g_full = self._dirichlet.full_values
        ext_load_arr = self._external_load if ext_load is None else ext_load
        f_b_arr = self._interior_body_load if interior_body_load is None else interior_body_load
        st_old = self.init_state() if (self.physics.is_stateful and state is None) else state
        cst_old = self._resolve_contrib_states(contrib_states)
        pic_cfg = cfg.to_picard_config()
        lin_cfg = pic_cfg.linear
        is_csr = lin_cfg.operator == "csr"
        block_size = self.space.node_block_size
        sym = self.effective_is_symmetric

        method, prec_name = resolve_solver_choices(
            n_dofs=self.space.n_dofs,
            config=lin_cfg,
            is_csr=is_csr,
            symmetric=sym,
            block_size=block_size,
            has_diag=True,
            has_nodal_blocks=(block_size > 1 and not self.space.is_petrov_galerkin),
            reuse_operator=False,
            traced=ad_safe,
        )
        if prec_name == "amg":
            prec_name = "block_jacobi" if (block_size > 1 and not self.space.is_petrov_galerkin) else "jacobi"

        u0_raw = self.space.zeros() if u0 is None else jnp.asarray(u0, dtype=jnp.float64)
        u0_proj = jnp.where(mask, g_full, u0_raw)
        bundle = (params, basis_params, quad_params, contrib_params, st_old, cst_old, ext_load_arr, f_b_arr)

        if not ad_safe:
            fused = self._get_picard_std_fused_jit(pic_cfg, method, prec_name)
            return fused(bundle, u0_proj, g_full, mask)

        pattern = self.sparsity_pattern if is_csr else None
        residual_bc, lagged_solve_fn, adjoint_prec_fn = self._build_picard_callbacks(
            pic_cfg, method, prec_name, pattern, g_full, mask
        )
        u_sol, info = picard_solve(
            residual_bc,
            lagged_solve_fn,
            u0_proj,
            bundle,
            pic_cfg,
            adjoint_preconditioner_fn=adjoint_prec_fn,
        )
        st_new = update_quadrature_state(
            self.space,
            self.physics,
            u_sol,
            st_old,
            params,
            basis_params=basis_params,
            quad_params=quad_params,
            interior_body_load=f_b_arr,
        )
        cst_new = self._update_contrib_states(u_sol, cst_old, contrib_params)
        return u_sol, info, st_new, cst_new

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
        load_scale: float = 1.0,
        state: Any = None,
        contrib_states: Sequence[Any] | None = None,
        validate_basis: bool = True,
        validate_quadrature: bool = True,
    ) -> Solution:
        """Solve the boundary value problem on GPU and return a :class:`Solution`."""
        self._sync_contrib_cache()
        cfg = SolverConfig() if solver is None else solver
        use_default_params = params is None
        use_default_basis = basis_params is None
        use_default_quad = quad_params is None
        use_default_contrib = contrib_params is None
        p = self.physics.default_params() if use_default_params else params
        bp = self._resolve_basis_params(basis_params)
        qp = None if use_default_quad else quad_params
        cp = self._resolve_contrib_params(contrib_params)

        if (
            validate_basis
            and self.space.has_learned_basis
            and not use_default_basis
            and self.space.trial_basis is not None
        ):
            z_sample = (
                self.space.cell_features[0]
                if self.space.cell_features is not None and self.space.n_elements > 0
                else None
            )
            validate_learned_basis(
                self.space.trial_basis,
                bp,
                cell_features_sample=z_sample,
                hessian_tol=self.space.hessian_tol,
            )

        if (
            validate_quadrature
            and self.space.has_learned_quadrature
            and not use_default_quad
            and self.space.learned_quadrature is not None
        ):
            z_sample = (
                self.space.cell_features[: min(4, self.space.n_elements)]
                if self.space.cell_features is not None and self.space.n_elements > 0
                else None
            )
            validate_learned_quadrature(
                self.space.learned_quadrature,
                qp,
                cell_features_sample=z_sample,
            )

        scale_f = float(load_scale)
        is_unit_load = scale_f == 1.0
        ext_load, f_b = self._compute_loads_for_quad(
            qp, load_scale=scale_f, use_default_quad=use_default_quad
        )

        # Resolve initial guess via explicit u0 or learned/surrogate initializer.
        u0_eff = u0
        init_obj = initializer if initializer is not None else self.initializer
        if u0_eff is None and init_obj is not None:
            if hasattr(init_obj, "predict_u0"):
                u0_eff = init_obj.predict_u0(self, p, load_scale=scale_f, state=state)
            else:
                u0_eff = init_obj(self, p, scale_f)

        st_new: Any = None
        cst_new: tuple[Any, ...] = tuple(None for _ in self.contributions)

        if self.effective_is_linear and not self.effective_is_stateful:
            if self._constraint_system is not None:
                u_sol, info = self._solve_linear_constrained(
                    cfg,
                    p,
                    u0_eff,
                    reuse_operator,
                    use_default_params,
                    ext_load,
                    basis_params=bp,
                    use_default_basis_params=use_default_basis,
                    quad_params=qp,
                    use_default_quad_params=use_default_quad,
                    contrib_params=cp,
                    use_default_contrib_params=use_default_contrib,
                    interior_body_load=f_b,
                )
            else:
                u_sol, info = self._solve_linear_standard(
                    cfg,
                    p,
                    u0_eff,
                    reuse_operator,
                    use_default_params,
                    ext_load,
                    is_unit_load=is_unit_load,
                    basis_params=bp,
                    use_default_basis_params=use_default_basis,
                    quad_params=qp,
                    use_default_quad_params=use_default_quad,
                    contrib_params=cp,
                    use_default_contrib_params=use_default_contrib,
                    interior_body_load=f_b,
                )
        else:
            use_picard = (cfg.nonlinear_method == "picard") or (
                cfg.nonlinear_method == "auto" and self.space.has_solution_dependent_basis
            )
            if use_picard:
                if self._constraint_system is not None:
                    raise NotImplementedError(
                        "Picard lagged-basis solves with PeriodicBC / MultiPointConstraint "
                        "are not yet supported; use standard Dirichlet/Neumann BCs."
                    )
                u_sol, info, st_new, cst_new = self._solve_picard_standard(
                    cfg,
                    p,
                    bp,
                    u0_eff,
                    ad_safe=False,
                    ext_load=ext_load,
                    interior_body_load=f_b,
                    state=state,
                    quad_params=qp,
                    contrib_params=cp,
                    contrib_states=contrib_states,
                )
            elif self._constraint_system is not None:
                u_sol, info, st_new, cst_new = self._solve_nonlinear_constrained(
                    cfg,
                    p,
                    u0_eff,
                    ad_safe=False,
                    ext_load=ext_load,
                    interior_body_load=f_b,
                    state=state,
                    basis_params=bp,
                    quad_params=qp,
                    contrib_params=cp,
                    contrib_states=contrib_states,
                )
            else:
                u_sol, info, st_new, cst_new = self._solve_nonlinear_standard(
                    cfg,
                    p,
                    u0_eff,
                    ad_safe=False,
                    ext_load=ext_load,
                    interior_body_load=f_b,
                    state=state,
                    basis_params=bp,
                    quad_params=qp,
                    contrib_params=cp,
                    contrib_states=contrib_states,
                )

        if self.space.has_condensed_interior:
            rec_key = ("recover_interior",)
            rec_jit = self._jit_cache.get(rec_key)
            if rec_jit is None:
                @jax.jit
                def rec_jit(u_in, p_in, bp_in, qp_in, fb_in, st_in):
                    return recover_condensed_interior_dofs(
                        self.space,
                        self.physics,
                        u_in,
                        p_in,
                        basis_params=bp_in,
                        quad_params=qp_in,
                        interior_body_load=fb_in,
                        state=st_in,
                    )

                self._jit_cache[rec_key] = rec_jit
            u_interior = rec_jit(u_sol, p, bp, qp, f_b, state)
        else:
            u_interior = None

        return Solution(
            u_flat=u_sol,
            space=self.space,
            physics=self.physics,
            params=p,
            residual_norm=float(info.residual_norm),
            solver_info=info,
            state=st_new,
            basis_params=bp,
            quad_params=qp,
            u_interior=u_interior,
            contrib_params=cp,
            contrib_states=cst_new,
        )

    def solve_load_steps(
        self,
        load_scales: Sequence[float] | np.ndarray,
        solver: SolverConfig | None = None,
        *,
        params: Any = None,
        basis_params: Any = None,
        contrib_params: Sequence[Any] | None = None,
        state: Any = None,
        contrib_states: Sequence[Any] | None = None,
        u0: jax.Array | None = None,
        initializer: Any = None,
    ) -> list[Solution]:
        """Execute sequential load-continuation steps, threading converged solution and states."""
        self._sync_contrib_cache()
        solutions: list[Solution] = []
        cur_u = u0
        cur_state = state
        cur_cst = contrib_states

        for step_idx, scale in enumerate(load_scales):
            if step_idx == 0:
                step_u0 = cur_u
                step_init = initializer
            elif initializer is not None:
                step_u0 = None
                step_init = initializer
            else:
                step_u0 = cur_u
                step_init = None

            sol = self.solve(
                solver,
                params=params,
                basis_params=basis_params,
                contrib_params=contrib_params,
                u0=step_u0,
                initializer=step_init,
                load_scale=float(scale),
                state=cur_state,
                contrib_states=cur_cst,
                validate_basis=(step_idx == 0),
            )
            solutions.append(sol)
            cur_u = sol.u_flat
            cur_state = sol.state
            cur_cst = sol.contrib_states

        return solutions

    def _unpack_diff_arg(
        self,
        wrt: str,
        arg: Any,
        fixed_phys: Any,
        fixed_basis: Any,
        fixed_quad: Any,
        fixed_contribs: tuple[Any, ...],
    ) -> tuple[Any, Any, Any, tuple[Any, ...]]:
        if wrt == "physics":
            return arg, fixed_basis, fixed_quad, fixed_contribs
        if wrt == "basis":
            return fixed_phys, arg, fixed_quad, fixed_contribs
        if wrt == "quadrature":
            return fixed_phys, fixed_basis, arg, fixed_contribs
        if wrt == "both":
            if isinstance(arg, Mapping):
                return (
                    arg.get("physics", fixed_phys),
                    arg.get("basis", fixed_basis),
                    fixed_quad,
                    fixed_contribs,
                )
            phys_a, bas_a = arg
            return phys_a, bas_a, fixed_quad, fixed_contribs
        if wrt == "contributions":
            return fixed_phys, fixed_basis, fixed_quad, self._resolve_contrib_params(arg)
        if wrt == "all":
            if not isinstance(arg, Mapping):
                raise TypeError(
                    "wrt='all' expects a Mapping with keys in "
                    "('physics', 'basis', 'quadrature', 'contributions'), "
                    f"got {type(arg).__name__}."
                )
            c_raw = arg.get("contributions", None)
            c_eff = fixed_contribs if c_raw is None else self._resolve_contrib_params(c_raw)
            return (
                arg.get("physics", fixed_phys),
                arg.get("basis", fixed_basis),
                arg.get("quadrature", fixed_quad),
                c_eff,
            )
        raise ValueError(
            f"wrt must be 'physics', 'basis', 'quadrature', 'both', 'contributions', or 'all', got {wrt!r}."
        )

    def differentiable_solve(
        self,
        solver: SolverConfig | None = None,
        *,
        wrt: Literal["physics", "basis", "quadrature", "both", "contributions", "all"] = "physics",
        params: Any = None,
        basis_params: Any = None,
        quad_params: Any = None,
        contrib_params: Sequence[Any] | None = None,
        state: Any = None,
        contrib_states: Sequence[Any] | None = None,
        load_scale: float = 1.0,
    ) -> Callable[[Any], jax.Array]:
        """Return a pure differentiable callable compatible with ``jax.jit``, ``jax.grad``, and ``jax.jacfwd``."""
        valid_wrt = ("physics", "basis", "quadrature", "both", "contributions", "all")
        if wrt not in valid_wrt:
            raise ValueError(f"wrt must be one of {valid_wrt}, got {wrt!r}.")
        if wrt == "quadrature" and not self.space.has_learned_quadrature:
            raise ValueError(
                "wrt='quadrature' requires a FunctionSpace constructed with a LearnedQuadrature."
            )
        self._sync_contrib_cache()

        cfg = SolverConfig() if solver is None else solver
        if cfg.preconditioner == "amg":
            cfg = replace(cfg, preconditioner="auto")

        fixed_phys = self.physics.default_params() if params is None else params
        fixed_basis = self._resolve_basis_params(basis_params)
        fixed_quad = quad_params
        fixed_contribs = self._resolve_contrib_params(contrib_params)
        dynamic_quad = (wrt in ("quadrature", "all")) or (quad_params is not None)

        def _unpack(arg: Any) -> tuple[Any, Any, Any, tuple[Any, ...]]:
            return self._unpack_diff_arg(
                wrt, arg, fixed_phys, fixed_basis, fixed_quad, fixed_contribs
            )

        lin_cfg = cfg.to_linear_config()
        mask = self._dirichlet.constrained_mask
        g_full = self._dirichlet.full_values
        scale_f = float(load_scale)

        def _loads(qp_in: Any) -> tuple[jax.Array, jax.Array]:
            return self._compute_loads_for_quad(
                qp_in,
                load_scale=scale_f,
                use_default_quad=(not dynamic_quad or qp_in is None),
            )

        block_size = self.space.node_block_size
        is_pg = self.space.is_petrov_galerkin
        sym = self.effective_is_symmetric
        has_cond_int = self.space.has_condensed_interior
        cs = self._constraint_system

        if self.effective_is_linear and not self.effective_is_stateful:
            if cs is not None:
                pattern_c = self.sparsity_pattern
                use_direct_dense = lin_cfg.method == "direct" and lin_cfg.operator == "csr"
                T_dense = cs.T.todense() if use_direct_dense else None

                @jax.jit
                def _solve_lin_constrained(arg: Any) -> jax.Array:
                    p_in, bp_in, qp_in, cp_in = _unpack(arg)
                    ext_l, f_b_l = _loads(qp_in)
                    K_raw = assemble_tangent_csr(
                        self.space,
                        self.physics,
                        None,
                        p_in,
                        basis_params=bp_in,
                        quad_params=qp_in,
                        interior_body_load=f_b_l,
                        contributions=self.contributions,
                        contrib_params=cp_in,
                        sparsity_pattern=pattern_c,
                    )
                    rhs_base = (
                        ext_l
                        - assemble_internal_residual(
                            self.space,
                            self.physics,
                            cs.g,
                            p_in,
                            basis_params=bp_in,
                            quad_params=qp_in,
                            interior_body_load=f_b_l,
                            contributions=self.contributions,
                            contrib_params=cp_in,
                        )
                        if has_cond_int
                        else ext_l - K_raw.matvec(cs.g)
                    )
                    b_red = cs.restrict_residual(rhs_base)
                    if use_direct_dense:
                        assert T_dense is not None
                        K_red_dense = T_dense.T @ (K_raw.todense() @ T_dense)
                        u_red, _ = solve_direct(K_red_dense, b_red, symmetric=sym)
                        return cs.prolongate(u_red)
                    red_mv = cs.reduce_matvec(K_raw.matvec)
                    u_red, _ = solve_linear(
                        red_mv, b_red, lin_cfg, symmetric=sym, block_size=1
                    )
                    return cs.prolongate(u_red)

                return _solve_lin_constrained

            pattern = self.sparsity_pattern if lin_cfg.operator == "csr" else None
            has_nz_dir = self._has_nonzero_dirichlet
            empty_cst = tuple(None for _ in self.contributions)

            @jax.jit
            def _solve_lin_standard(arg: Any) -> jax.Array:
                p_in, bp_in, qp_in, cp_in = _unpack(arg)
                ext_l, f_b_l = _loads(qp_in)
                if lin_cfg.operator == "csr":
                    assert pattern is not None
                    K_raw = assemble_tangent_csr(
                        self.space,
                        self.physics,
                        None,
                        p_in,
                        basis_params=bp_in,
                        quad_params=qp_in,
                        interior_body_load=f_b_l,
                        contributions=self.contributions,
                        contrib_params=cp_in,
                        sparsity_pattern=pattern,
                    )
                    K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
                    if has_cond_int:
                        rhs_free = ext_l - assemble_internal_residual(
                            self.space,
                            self.physics,
                            g_full,
                            p_in,
                            basis_params=bp_in,
                            quad_params=qp_in,
                            interior_body_load=f_b_l,
                            contributions=self.contributions,
                            contrib_params=cp_in,
                        )
                    else:
                        rhs_free = ext_l - K_raw.matvec(g_full) if has_nz_dir else ext_l
                    b_lift = jnp.where(mask, 0.0, rhs_free)
                    du, _ = solve_linear(
                        K_bc,
                        b_lift,
                        lin_cfg,
                        symmetric=sym,
                        block_size=block_size,
                        diag_idx=pattern.diag_idx,
                        rows=pattern.rows,
                        constrained_mask=mask,
                        transpose_matvec=K_bc.rmatvec,
                    )
                    return jnp.where(mask, g_full, du)

                matvec = make_matrix_free_operator(
                    self.space,
                    self.physics,
                    None,
                    p_in,
                    mask,
                    basis_params=bp_in,
                    quad_params=qp_in,
                    interior_body_load=f_b_l,
                    contributions=self.contributions,
                    contrib_params=cp_in,
                    contrib_states=empty_cst,
                )
                rhs_free = (
                    ext_l
                    - assemble_internal_residual(
                        self.space,
                        self.physics,
                        g_full,
                        p_in,
                        basis_params=bp_in,
                        quad_params=qp_in,
                        interior_body_load=f_b_l,
                        contributions=self.contributions,
                        contrib_params=cp_in,
                        contrib_states=empty_cst,
                    )
                    if (has_nz_dir or has_cond_int)
                    else ext_l
                )
                b_lift = jnp.where(mask, 0.0, rhs_free)
                diag, nodal_blocks = self._mf_preconditioner_diag_and_blocks(
                    None, p_in, bp_in, f_b_l, None, cp_in, empty_cst, mask, qp_in=qp_in
                )
                du, _ = solve_linear(
                    matvec,
                    b_lift,
                    lin_cfg,
                    symmetric=sym,
                    block_size=block_size if not is_pg else 1,
                    diag=diag,
                    nodal_blocks=nodal_blocks,
                    constrained_mask=mask,
                )
                return jnp.where(mask, g_full, du)

            return _solve_lin_standard

        use_picard = (cfg.nonlinear_method == "picard") or (
            cfg.nonlinear_method == "auto" and self.space.has_solution_dependent_basis
        )
        if use_picard and cs is not None:
            raise NotImplementedError(
                "Picard lagged-basis solves with PeriodicBC / MultiPointConstraint "
                "are not yet supported; use standard Dirichlet/Neumann BCs."
            )
        if lin_cfg.operator == "csr" and (cs is None or lin_cfg.method == "direct"):
            _ = self.sparsity_pattern
        T_dense_nl = (
            cs.T.todense()
            if (cs is not None and lin_cfg.method == "direct" and lin_cfg.operator == "csr")
            else None
        )
        st_init = self.init_state() if (self.physics.is_stateful and state is None) else state
        cst_init = self._resolve_contrib_states(contrib_states)

        @jax.jit
        def _solve_nonlinear(arg: Any) -> jax.Array:
            p_in, bp_in, qp_in, cp_in = _unpack(arg)
            ext_l, f_b_l = _loads(qp_in)
            if use_picard:
                u_sol, _, _, _ = self._solve_picard_standard(
                    cfg,
                    p_in,
                    bp_in,
                    None,
                    ad_safe=True,
                    ext_load=ext_l,
                    interior_body_load=f_b_l,
                    state=st_init,
                    quad_params=qp_in,
                    contrib_params=cp_in,
                    contrib_states=cst_init,
                )
                return u_sol
            if cs is not None:
                u_sol, _, _, _ = self._solve_nonlinear_constrained(
                    cfg,
                    p_in,
                    None,
                    ad_safe=True,
                    T_dense=T_dense_nl,
                    ext_load=ext_l,
                    interior_body_load=f_b_l,
                    state=st_init,
                    basis_params=bp_in,
                    quad_params=qp_in,
                    contrib_params=cp_in,
                    contrib_states=cst_init,
                )
                return u_sol
            u_sol, _, _, _ = self._solve_nonlinear_standard(
                cfg,
                p_in,
                None,
                ad_safe=True,
                ext_load=ext_l,
                interior_body_load=f_b_l,
                state=st_init,
                basis_params=bp_in,
                quad_params=qp_in,
                contrib_params=cp_in,
                contrib_states=cst_init,
            )
            return u_sol

        return _solve_nonlinear

    def differentiable_step(
        self,
        solver: SolverConfig | None = None,
        *,
        wrt: Literal["physics", "basis", "quadrature", "both", "contributions", "all"] | None = None,
        params: Any = None,
        basis_params: Any = None,
        quad_params: Any = None,
        contrib_params: Sequence[Any] | None = None,
    ) -> Callable[..., tuple[jax.Array, Any]]:
        """Return a pure step callable compatible with ``jax.jit``, ``jax.grad``, and ``jax.lax.scan``.

        - When ``self.contributions == ()`` (and ``wrt`` is ``None`` or ``"physics"``):
          preserves the exact 4-argument callable signature
          ``(params, state_old, load_scale=1.0, u0=None) -> (u_flat, state_new)``.
        - When ``self.contributions`` is non-empty: accepts ``(arg, coupled_state_old,
          load_scale=1.0, u0=None) -> (u_flat, (bulk_state_new, contrib_states_new))``
          where ``coupled_state_old`` is ``(bulk_state, contrib_states)`` (or ``None``),
          and ``arg`` follows ``wrt`` (auto-detecting ``{"physics": ..., "contributions": ...}``
          mappings when ``wrt`` is ``None``).
        """
        if wrt is not None and wrt not in ("physics", "basis", "quadrature", "both", "contributions", "all"):
            raise ValueError(f"Unsupported wrt={wrt!r}.")
        self._sync_contrib_cache()

        cfg = SolverConfig() if solver is None else solver
        if cfg.preconditioner == "amg":
            cfg = replace(cfg, preconditioner="auto")
        lin_cfg = cfg.to_linear_config()
        cs = self._constraint_system
        use_picard = (cfg.nonlinear_method == "picard") or (
            cfg.nonlinear_method == "auto" and self.space.has_solution_dependent_basis
        )
        if use_picard and cs is not None:
            raise NotImplementedError(
                "Picard lagged-basis solves with PeriodicBC / MultiPointConstraint "
                "are not yet supported; use standard Dirichlet/Neumann BCs."
            )
        if lin_cfg.operator == "csr" and (cs is None or lin_cfg.method == "direct"):
            _ = self.sparsity_pattern
        T_dense_nl = (
            cs.T.todense()
            if (cs is not None and lin_cfg.method == "direct" and lin_cfg.operator == "csr")
            else None
        )

        fixed_phys = self.physics.default_params() if params is None else params
        fixed_basis = self._resolve_basis_params(basis_params)
        fixed_quad = quad_params
        fixed_contribs = self._resolve_contrib_params(contrib_params)
        dynamic_quad = (wrt in ("quadrature", "all")) or (quad_params is not None)
        has_contribs = len(self.contributions) > 0
        region_keys = (
            set(self.physics.region_keys) if isinstance(self.physics, RegionPhysics) else set()
        )

        def _unpack_step_arg(arg: Any) -> tuple[Any, Any, Any, tuple[Any, ...]]:
            if wrt is not None:
                return self._unpack_diff_arg(
                    wrt, arg, fixed_phys, fixed_basis, fixed_quad, fixed_contribs
                )
            if (
                has_contribs
                and isinstance(arg, Mapping)
                and any(
                    k in arg and k not in region_keys
                    for k in ("physics", "basis", "quadrature", "contributions")
                )
            ):
                return self._unpack_diff_arg(
                    "all", arg, fixed_phys, fixed_basis, fixed_quad, fixed_contribs
                )
            return arg, fixed_basis, fixed_quad, fixed_contribs

        def _unpack_step_state(state_in: Any) -> tuple[Any, tuple[Any, ...]]:
            if not has_contribs:
                return state_in, ()
            if state_in is None:
                return self.init_state(), self.init_contrib_states()
            if isinstance(state_in, tuple) and len(state_in) == 2:
                st_b, cst_raw = state_in
                return st_b, self._resolve_contrib_states(cst_raw)
            return state_in, self.init_contrib_states()

        @jax.jit
        def _step(
            params_or_arg: Any,
            state_old: Any,
            load_scale: jax.Array | float = 1.0,
            u0: jax.Array | None = None,
        ) -> tuple[jax.Array, Any]:
            p_in, bp_in, qp_in, cp_in = _unpack_step_arg(params_or_arg)
            st_in, cst_in = _unpack_step_state(state_old)
            scale_arr = jnp.asarray(load_scale, dtype=jnp.float64)
            ext_base, fb_base = self._compute_loads_for_quad(
                qp_in, use_default_quad=(not dynamic_quad or qp_in is None)
            )
            ext_load = ext_base * scale_arr
            f_b = fb_base * scale_arr

            if use_picard:
                u_sol, _, st_new, cst_new = self._solve_picard_standard(
                    cfg,
                    p_in,
                    bp_in,
                    u0,
                    ad_safe=True,
                    ext_load=ext_load,
                    interior_body_load=f_b,
                    state=st_in,
                    quad_params=qp_in,
                    contrib_params=cp_in,
                    contrib_states=cst_in,
                )
            elif cs is not None:
                u_sol, _, st_new, cst_new = self._solve_nonlinear_constrained(
                    cfg,
                    p_in,
                    u0,
                    ad_safe=True,
                    T_dense=T_dense_nl,
                    ext_load=ext_load,
                    interior_body_load=f_b,
                    state=st_in,
                    basis_params=bp_in,
                    quad_params=qp_in,
                    contrib_params=cp_in,
                    contrib_states=cst_in,
                )
            else:
                u_sol, _, st_new, cst_new = self._solve_nonlinear_standard(
                    cfg,
                    p_in,
                    u0,
                    ad_safe=True,
                    ext_load=ext_load,
                    interior_body_load=f_b,
                    state=st_in,
                    basis_params=bp_in,
                    quad_params=qp_in,
                    contrib_params=cp_in,
                    contrib_states=cst_in,
                )

            if has_contribs:
                return u_sol, (st_new, cst_new)
            return u_sol, st_new

        return _step
