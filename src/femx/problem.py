"""High-level multi-physics Problem, SolverConfig, Solution, and LoadStepSolutions abstractions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence as ABCSequence
from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Sequence, overload

import jax
import jax.numpy as jnp
import numpy as np
from jetsci.jax_linear import (
    AMGSymbolicHierarchy,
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
    _region_slices_for_batch,
    _slice_region_block_params,
    _unpack_region_batch_state,
    assemble_element_stiffness_blocks,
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
    ConstraintReductionPlan,
    ConstraintSystem,
    DirichletBC,
    MultiPointConstraint,
    NeumannBC,
    PeriodicBC,
    compile_dirichlet_bcs,
    compile_dirichlet_values_jax,
)
from .fem.fields import FieldOutput, _batch_cells_in_region
from .fem.space import ElementBatch, FunctionSpace
from .fem.sparse import SparsityPattern, apply_dirichlet_csr, build_coupled_sparsity_pattern
from .mesh.io import write_vtu
from .mesh.mesh import CellBlock, Mesh
from .physics.base import PhysicsModel
from .physics.regions import RegionPhysics
from .reference.basis import validate_learned_basis
from .reference.learned_quadrature import validate_learned_quadrature

_UNSET = object()


def _in_jax_trace() -> bool:
    """Return ``True`` when executing inside any ambient JAX tracing context."""
    return isinstance(jnp.zeros((), dtype=jnp.float32), jax.core.Tracer)


def _is_traced(*objs: Any) -> bool:
    """Return ``True`` if ambiently tracing or any leaf in ``objs`` is a JAX Tracer."""
    if _in_jax_trace():
        return True
    for obj in objs:
        if obj is None:
            continue
        if isinstance(obj, jax.core.Tracer):
            return True
        if isinstance(obj, (jax.Array, np.ndarray, int, float, bool, str, bytes)):
            continue
        for leaf in jax.tree_util.tree_leaves(obj):
            if isinstance(leaf, jax.core.Tracer):
                return True
    return False


def _contains_callable(obj: Any) -> bool:
    """Return ``True`` if ``obj`` or any nested container item is a Python callable."""
    if obj is None:
        return False
    if callable(obj):
        return True
    if isinstance(obj, Mapping):
        return any(_contains_callable(v) for v in obj.values())
    if isinstance(obj, (tuple, list)):
        return any(_contains_callable(v) for v in obj)
    return False


def _resolve_batch_pytree(
    obj: Any,
    batch: ElementBatch,
    b_idx: int,
    n_batches: int,
    *,
    is_mixed: bool,
) -> Any:
    """Resolve optional per-batch pytree (``basis_params``, ``quad_params``, ``u_interior``)."""
    if obj is None or not is_mixed:
        return obj
    if isinstance(obj, Mapping):
        key_pair = (batch.cell_type, batch.degree)
        if key_pair in obj:
            return obj[key_pair]
        if batch.cell_type in obj:
            return obj[batch.cell_type]
        if b_idx in obj:
            return obj[b_idx]
        return obj
    if isinstance(obj, (tuple, list)) and len(obj) == n_batches:
        return obj[b_idx]
    return obj


def _resolve_batch_state(
    state: Any,
    b_idx: int,
    n_batches: int,
    *,
    is_mixed: bool,
) -> Any:
    """Resolve homogeneous quadrature state for batch ``b_idx``."""
    if state is None or not is_mixed:
        return state
    if isinstance(state, (tuple, list)) and len(state) == n_batches:
        return state[b_idx]
    raise ValueError(
        f"Mixed-space quadrature state must be a tuple/list of length {n_batches} "
        f"(one per ElementBatch), got {type(state).__name__}."
    )


def _scale_interior_load(f_b: jax.Array | tuple[jax.Array, ...], scale: jax.Array) -> jax.Array | tuple[jax.Array, ...]:
    if isinstance(f_b, tuple):
        return tuple(x * scale for x in f_b)
    return f_b * scale


def _slice_pytree(tree: Any, idx: int) -> Any:
    if tree is None:
        return None
    return jax.tree_util.tree_map(lambda x: x[idx], tree)


class _StaticRef:
    """Identity-hashed static PyTree aux_data wrapper for ``(space, physics)``."""

    __slots__ = ("space", "physics")

    def __init__(self, space: FunctionSpace, physics: PhysicsModel) -> None:
        self.space = space
        self.physics = physics

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _StaticRef)
            and self.space is other.space
            and self.physics is other.physics
        )

    def __hash__(self) -> int:
        return hash((id(self.space), id(self.physics)))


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


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Solution:
    """Solved finite element primary field with derived-quantity evaluation and error norms.

    Registered as a JAX PyTree so :meth:`Problem.solve` can be returned directly
    from ``jax.jit``, ``jax.vmap``, and ``jax.lax.scan``.
    """

    u_flat: jax.Array
    space: FunctionSpace
    physics: PhysicsModel
    params: Any
    residual_norm: jax.Array | float
    solver_info: LinearSolveInfo | NonlinearSolveInfo
    state: Any = None
    basis_params: Any = None
    quad_params: Any = None
    u_interior: jax.Array | tuple[jax.Array, ...] | None = None
    contrib_params: tuple[Any, ...] = ()
    contrib_states: tuple[Any, ...] = ()
    vertices: jax.Array | None = None

    def tree_flatten(self) -> tuple[tuple[Any, ...], _StaticRef]:
        children = (
            self.u_flat,
            self.params,
            self.residual_norm,
            self.solver_info,
            self.state,
            self.basis_params,
            self.quad_params,
            self.u_interior,
            self.contrib_params,
            self.contrib_states,
            self.vertices,
        )
        return children, _StaticRef(self.space, self.physics)

    @classmethod
    def tree_unflatten(cls, aux_data: _StaticRef, children: Sequence[Any]) -> Solution:
        (
            u_flat,
            params,
            residual_norm,
            solver_info,
            state,
            basis_params,
            quad_params,
            u_interior,
            contrib_params,
            contrib_states,
            vertices,
        ) = children
        return cls(
            u_flat=u_flat,
            space=aux_data.space,
            physics=aux_data.physics,
            params=params,
            residual_norm=residual_norm,
            solver_info=solver_info,
            state=state,
            basis_params=basis_params,
            quad_params=quad_params,
            u_interior=u_interior,
            contrib_params=contrib_params,
            contrib_states=contrib_states,
            vertices=vertices,
        )

    @property
    def u(self) -> jax.Array:
        """Primary nodal field of shape ``(V, U)`` (consistent across scalar, vector, and enriched spaces)."""
        return self.space.primary_nodal_values(self.u_flat)

    @property
    def available_derived(self) -> tuple[str, ...]:
        """Names of all derived quantities registered on ``self.physics``."""
        return tuple(self.physics.derived_quantities().keys())

    def _effective_vertices(self) -> jax.Array:
        if self.vertices is None:
            return self.space.vertices
        return jnp.asarray(self.vertices, dtype=jnp.float64)

    def _active_geometry(self):
        geom, _, _, _ = self.space.evaluate_geometry(
            quad_params=self.quad_params, vertices=self.vertices
        )
        return geom

    def _quadrature_primary_fields_batches(
        self,
    ) -> tuple[tuple[jax.Array, jax.Array, Any], ...]:
        """Return per-batch ``(u_q_b, grad_u_q_b, geom_b)`` across all ``space.batches``."""
        if hasattr(self.space, "quadrature_primary_fields_batches"):
            return self.space.quadrature_primary_fields_batches(
                self.u_flat,
                vertices=self.vertices,
                basis_params=self.basis_params,
                quad_params=self.quad_params,
            )
        batches = self.space.batches
        n_batches = len(batches)
        is_mixed = self.space.is_mixed
        u_nodal = self.u
        out: list[tuple[jax.Array, jax.Array, Any]] = []

        for b_idx, batch in enumerate(batches):
            qp_b = _resolve_batch_pytree(
                self.quad_params, batch, b_idx, n_batches, is_mixed=is_mixed
            )
            geom, q_pts, _, _ = self.space.evaluate_batch_geometry(
                batch, vertices=self.vertices, quad_params=qp_b
            )
            if not self.space.is_petrov_galerkin:
                u_e = u_nodal[batch.cells]
                u_q = (
                    jnp.einsum("qn,enu->equ", geom.phi, u_e)
                    if geom.phi.ndim == 2
                    else jnp.einsum("eqn,enu->equ", geom.phi, u_e)
                )
                grad_u_q = jnp.einsum("eqnd,enu->equd", geom.dphi_dx, u_e)
                out.append((u_q, grad_u_q, geom))
                continue

            bp_b = _resolve_batch_pytree(
                self.basis_params, batch, b_idx, n_batches, is_mixed=is_mixed
            )
            phi_tr, dphi_dx_tr = self.space.evaluate_batch_trial_basis(
                batch,
                basis_params=bp_b,
                u_flat=self.u_flat,
                geom=geom,
                quad_points=q_pts,
            )
            if batch.has_condensed_interior:
                u_e_nodal = self.space.extract_batch_nodal_dofs(batch, self.u_flat)
                u_int_b = _resolve_batch_pytree(
                    self.u_interior, batch, b_idx, n_batches, is_mixed=is_mixed
                )
                if u_int_b is not None:
                    u_e_full = jnp.concatenate([u_e_nodal, u_int_b], axis=1)
                else:
                    zeros_b = jnp.zeros(
                        (
                            batch.n_elements,
                            batch.n_interior_bubbles,
                            self.space.n_components,
                        ),
                        dtype=jnp.float64,
                    )
                    u_e_full = jnp.concatenate([u_e_nodal, zeros_b], axis=1)
            else:
                u_e_full = self.space.extract_batch_dofs(batch, self.u_flat)

            u_q = (
                jnp.einsum("qn,enu->equ", phi_tr, u_e_full)
                if phi_tr.ndim == 2
                else jnp.einsum("eqn,enu->equ", phi_tr, u_e_full)
            )
            grad_u_q = jnp.einsum("eqnd,enu->equd", dphi_dx_tr, u_e_full)
            out.append((u_q, grad_u_q, geom))

        return tuple(out)

    def _quadrature_primary_fields(self) -> tuple[jax.Array, jax.Array]:
        """Single-shape convenience returning ``(u_q, grad_u_q)`` for batch 0."""
        _ = self.space._single_batch("_quadrature_primary_fields")
        u_q, grad_u_q, _ = self._quadrature_primary_fields_batches()[0]
        return u_q, grad_u_q

    def _eval_batch_element_kernel_derived(
        self,
        name: str,
        batch: ElementBatch,
        b_idx: int,
        geom: Any,
        u_q: jax.Array,
        grad_u_q: jax.Array,
    ) -> jax.Array:
        specs = self.physics.derived_quantities()
        n_batches = len(self.space.batches)
        is_mixed = self.space.is_mixed
        st_b = _resolve_batch_state(self.state, b_idx, n_batches, is_mixed=is_mixed)
        n_quad = int(geom.JxW.shape[1])
        has_elem_eval = (
            type(self.physics).evaluate_element_derived
            is not PhysicsModel.evaluate_element_derived
        )
        if not has_elem_eval:
            if name not in specs:
                raise KeyError(
                    f"Unknown derived quantity {name!r} for {type(self.physics).__name__}. "
                    f"Available: {tuple(specs.keys())}."
                )
            return specs[name].evaluate(u_q, grad_u_q, geom.x_q, self.params, st_b)

        if specs and name not in specs:
            raise KeyError(
                f"Unknown derived quantity {name!r} for {type(self.physics).__name__}. "
                f"Available: {tuple(specs.keys())}."
            )
        verts_eff = self._effective_vertices()
        u_e = self.u[batch.cells]
        x_e = verts_eff[batch.cells]
        return _call_evaluate_element_derived(
            self.physics, name, u_e, x_e, self.params, st_b, n_quad
        )

    def _compute_derived_from_batches(
        self,
        name: str,
        batch_fields: tuple[tuple[jax.Array, jax.Array, Any], ...],
        *,
        region: str | int | None = None,
        fill_value: float = 0.0,
    ) -> FieldOutput:
        batches = self.space.batches
        n_batches = len(batches)
        is_mixed = self.space.is_mixed
        verts_eff = self._effective_vertices()

        if self.physics.uses_element_kernel:
            b_vals_full = [
                self._eval_batch_element_kernel_derived(name, batch, b_idx, geom, u_q, grad_u_q)
                for b_idx, (batch, (u_q, grad_u_q, geom)) in enumerate(zip(batches, batch_fields))
            ]
            if region is not None:
                reg_blocks = _batch_cells_in_region(self.space, region)
                b_vals_r: list[jax.Array] = []
                b_coords_r: list[jax.Array] = []
                b_jxw_r: list[jax.Array] = []
                for idx_np, vals_b, (_, _, geom) in zip(reg_blocks, b_vals_full, batch_fields):
                    idx_j = jnp.asarray(idx_np, dtype=jnp.int32)
                    b_vals_r.append(vals_b[idx_j])
                    b_coords_r.append(geom.x_q[idx_j])
                    b_jxw_r.append(geom.JxW[idx_j])
                return FieldOutput(
                    name=name,
                    space=self.space,
                    block_values=b_vals_r,
                    block_coords=b_coords_r,
                    block_JxW=b_jxw_r,
                    block_element_indices=reg_blocks,
                )
            return FieldOutput(
                name=name,
                space=self.space,
                block_values=b_vals_full,
                block_coords=[g.x_q for _, _, g in batch_fields],
                block_JxW=[g.JxW for _, _, g in batch_fields],
            )

        if isinstance(self.physics, RegionPhysics):
            p_map = self.physics._unpack_block_params(self.params)
            if region is not None:
                block = self.physics.resolve_block(region)
                b_specs = block.physics.derived_quantities()
                if name not in b_specs:
                    raise KeyError(
                        f"Unknown derived quantity {name!r} for region {region!r} "
                        f"({type(block.physics).__name__}). Available: {tuple(b_specs.keys())}."
                    )
                raw_vals: list[jax.Array | None] = [None] * n_batches
                b_coords_r = []
                b_jxw_r = []
                b_elem_idx: list[np.ndarray] = []
                val_shape: tuple[int, ...] | None = None
                val_dtype = jnp.float64
                use_ek = block.physics.uses_element_kernel and (
                    type(block.physics).evaluate_element_derived
                    is not PhysicsModel.evaluate_element_derived
                )
                for b_idx, (batch, (u_q, grad_u_q, geom)) in enumerate(zip(batches, batch_fields)):
                    matched = [
                        (loc_np, loc_jax, rb_pos_np)
                        for rb, loc_np, loc_jax, rb_pos_np in _region_slices_for_batch(
                            self.physics, self.space, b_idx, batch
                        )
                        if rb.tag == block.tag
                    ]
                    if not matched or matched[0][0].size == 0:
                        empty_np = np.empty((0,), dtype=np.int32)
                        empty_j = jnp.asarray(empty_np, dtype=jnp.int32)
                        b_elem_idx.append(empty_np)
                        b_coords_r.append(geom.x_q[empty_j])
                        b_jxw_r.append(geom.JxW[empty_j])
                        continue
                    loc_np, loc_jax, rb_pos_np = matched[0]
                    n_quad = int(geom.JxW.shape[1])
                    st_rb = _unpack_region_batch_state(
                        self.physics,
                        self.state,
                        self.space,
                        b_idx,
                        batch,
                        block,
                        int(loc_np.shape[0]),
                        n_quad,
                    )
                    p_rb = _slice_region_block_params(
                        block, p_map[block.key], rb_pos_np, n_quad
                    )
                    if use_ek:
                        u_eb = self.u[batch.cells[loc_jax]]
                        vals_b = _call_evaluate_element_derived(
                            block.physics,
                            name,
                            u_eb,
                            verts_eff[batch.cells[loc_jax]],
                            p_rb,
                            st_rb,
                            n_quad,
                        )
                    else:
                        vals_b = b_specs[name].evaluate(
                            u_q[loc_jax],
                            grad_u_q[loc_jax],
                            geom.x_q[loc_jax],
                            p_rb,
                            st_rb,
                        )
                    raw_vals[b_idx] = vals_b
                    val_shape = tuple(int(s) for s in vals_b.shape[2:])
                    val_dtype = vals_b.dtype
                    b_elem_idx.append(loc_np)
                    b_coords_r.append(geom.x_q[loc_jax])
                    b_jxw_r.append(geom.JxW[loc_jax])

                assert val_shape is not None
                b_vals_r = [
                    jnp.zeros((0, int(batch_fields[i][2].JxW.shape[1])) + val_shape, dtype=val_dtype)
                    if v is None
                    else v
                    for i, v in enumerate(raw_vals)
                ]
                return FieldOutput(
                    name=name,
                    space=self.space,
                    block_values=b_vals_r,
                    block_coords=b_coords_r,
                    block_JxW=b_jxw_r,
                    block_element_indices=b_elem_idx,
                )

            per_batch_entries: list[list[tuple[jax.Array, jax.Array]]] = [
                [] for _ in range(n_batches)
            ]
            val_shape = None
            val_dtype = jnp.float64
            for b_idx, (batch, (u_q, grad_u_q, geom)) in enumerate(zip(batches, batch_fields)):
                n_quad = int(geom.JxW.shape[1])
                for rb, loc_np, loc_jax, rb_pos_np in _region_slices_for_batch(
                    self.physics, self.space, b_idx, batch
                ):
                    rb_specs = rb.physics.derived_quantities()
                    if name not in rb_specs:
                        continue
                    st_rb = _unpack_region_batch_state(
                        self.physics,
                        self.state,
                        self.space,
                        b_idx,
                        batch,
                        rb,
                        int(loc_np.shape[0]),
                        n_quad,
                    )
                    p_rb = _slice_region_block_params(
                        rb, p_map[rb.key], rb_pos_np, n_quad
                    )
                    if rb.physics.uses_element_kernel and (
                        type(rb.physics).evaluate_element_derived
                        is not PhysicsModel.evaluate_element_derived
                    ):
                        vals_rb = _call_evaluate_element_derived(
                            rb.physics,
                            name,
                            self.u[batch.cells[loc_jax]],
                            verts_eff[batch.cells[loc_jax]],
                            p_rb,
                            st_rb,
                            n_quad,
                        )
                    else:
                        vals_rb = rb_specs[name].evaluate(
                            u_q[loc_jax],
                            grad_u_q[loc_jax],
                            geom.x_q[loc_jax],
                            p_rb,
                            st_rb,
                        )
                    b_val_shape = tuple(int(s) for s in vals_rb.shape[2:])
                    if val_shape is None:
                        val_shape = b_val_shape
                        val_dtype = vals_rb.dtype
                    elif b_val_shape != val_shape:
                        raise ValueError(
                            f"Derived quantity {name!r} has inconsistent value shapes across regions: "
                            f"{val_shape} vs {b_val_shape} (region {rb.key!r})."
                        )
                    per_batch_entries[b_idx].append((loc_jax, vals_rb))

            if val_shape is None:
                raise KeyError(
                    f"Unknown derived quantity {name!r} for RegionPhysics. "
                    f"Available by region: {self.physics.available_derived_by_region()}."
                )

            b_vals_out: list[jax.Array] = []
            for b_idx, (batch, (_, _, geom)) in enumerate(zip(batches, batch_fields)):
                n_quad = int(geom.JxW.shape[1])
                out_b = jnp.full(
                    (batch.n_elements, n_quad) + val_shape, fill_value, dtype=val_dtype
                )
                for loc_jax, vals_rb in per_batch_entries[b_idx]:
                    out_b = out_b.at[loc_jax].set(vals_rb)
                b_vals_out.append(out_b)
            return FieldOutput(
                name=name,
                space=self.space,
                block_values=b_vals_out,
                block_coords=[g.x_q for _, _, g in batch_fields],
                block_JxW=[g.JxW for _, _, g in batch_fields],
            )

        specs = self.physics.derived_quantities()
        if name not in specs:
            raise KeyError(
                f"Unknown derived quantity {name!r} for {type(self.physics).__name__}. "
                f"Available: {tuple(specs.keys())}."
            )
        spec = specs[name]
        b_vals_std = [
            spec.evaluate(
                u_q,
                grad_u_q,
                geom.x_q,
                self.params,
                _resolve_batch_state(self.state, b_idx, n_batches, is_mixed=is_mixed),
            )
            for b_idx, (u_q, grad_u_q, geom) in enumerate(batch_fields)
        ]
        if region is not None:
            reg_blocks = _batch_cells_in_region(self.space, region)
            b_vals_r = []
            b_coords_r = []
            b_jxw_r = []
            for idx_np, vals_b, (_, _, geom) in zip(reg_blocks, b_vals_std, batch_fields):
                idx_j = jnp.asarray(idx_np, dtype=jnp.int32)
                b_vals_r.append(vals_b[idx_j])
                b_coords_r.append(geom.x_q[idx_j])
                b_jxw_r.append(geom.JxW[idx_j])
            return FieldOutput(
                name=name,
                space=self.space,
                block_values=b_vals_r,
                block_coords=b_coords_r,
                block_JxW=b_jxw_r,
                block_element_indices=reg_blocks,
            )
        return FieldOutput(
            name=name,
            space=self.space,
            block_values=b_vals_std,
            block_coords=[g.x_q for _, _, g in batch_fields],
            block_JxW=[g.JxW for _, _, g in batch_fields],
        )

    def compute_derived(
        self,
        name: str,
        *,
        region: str | int | None = None,
        fill_value: float = 0.0,
    ) -> FieldOutput:
        """Evaluate derived quantity ``name`` at quadrature points and return a :class:`FieldOutput`."""
        batch_fields = self._quadrature_primary_fields_batches()
        return self._compute_derived_from_batches(
            name, batch_fields, region=region, fill_value=fill_value
        )

    def compute_all_derived(self) -> dict[str, FieldOutput]:
        """Evaluate every derived quantity registered on ``self.physics``."""
        specs = self.physics.derived_quantities()
        batch_fields = self._quadrature_primary_fields_batches()
        return {
            name: self._compute_derived_from_batches(name, batch_fields)
            for name in specs
        }

    def l2_error(self, exact_fn: Callable[[jax.Array], Any]) -> float:
        """Compute exact quadrature $L^2(\\Omega)$ error of primary field against ``exact_fn(x)``."""
        batch_fields = self._quadrature_primary_fields_batches()
        u_comp = self.space.n_components
        total_sq = jnp.asarray(0.0, dtype=jnp.float64)

        for u_q, _, geom in batch_fields:
            n_elem, n_quad, dim = geom.x_q.shape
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
            total_sq = total_sq + jnp.sum(sq * geom.JxW)

        return float(jnp.sqrt(total_sq))

    def h1_seminorm_error(self, exact_grad_fn: Callable[[jax.Array], Any]) -> float:
        """Compute exact quadrature $H^1(\\Omega)$ seminorm error ``||grad(u_h - u)||_{L2}``."""
        batch_fields = self._quadrature_primary_fields_batches()
        u_comp = self.space.n_components
        total_sq = jnp.asarray(0.0, dtype=jnp.float64)

        for _, grad_u_q, geom in batch_fields:
            n_elem, n_quad, dim = geom.x_q.shape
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
            total_sq = total_sq + jnp.sum(sq * geom.JxW)

        return float(jnp.sqrt(total_sq))

    def export_vtu(
        self,
        path: str | Path,
        derived: Sequence[str] = (),
        nodal_projection: Literal["lumped_l2", "consistent_l2"] = "lumped_l2",
        *,
        split_interfaces: bool = False,
    ) -> None:
        """Export primary field and selected derived quantities to a VTU file (optional ``meshio``)."""
        base_mesh = self.space.mesh
        if self.vertices is not None:
            mesh = Mesh.from_blocks(
                np.asarray(self.vertices, dtype=np.float64),
                base_mesh.cell_blocks,
                region_names=base_mesh.region_names,
                facet_blocks=base_mesh.facet_blocks,
                boundary_names=base_mesh.boundary_names,
            )
        else:
            mesh = base_mesh
        u_np = np.asarray(self.u, dtype=np.float64)

        if split_interfaces and mesh.cell_tags is not None:
            tags_arr = np.asarray(mesh.cell_tags, dtype=np.int32)
            uniq_tags = [int(t) for t in np.unique(tags_arr)]
            tag_to_name: dict[int, str] = {}
            if mesh.region_names:
                for rname, rtag in mesh.region_names.items():
                    tag_to_name.setdefault(int(rtag), str(rname))

            verts_orig = np.asarray(mesh.vertices, dtype=np.float64)
            region_slices: list[tuple[str | int, np.ndarray, int, int]] = []
            vert_blocks: list[np.ndarray] = []
            u_blocks: list[np.ndarray] = []
            split_cell_arrays = [
                np.empty_like(np.asarray(cb.cells, dtype=np.int32))
                for cb in mesh.cell_blocks
            ]
            offsets = mesh.block_offsets
            offset = 0

            for t_int in uniq_tags:
                per_block_idx = []
                node_parts = []
                for b_idx, cb in enumerate(mesh.cell_blocks):
                    b_tags = tags_arr[offsets[b_idx] : offsets[b_idx + 1]]
                    loc = np.flatnonzero(b_tags == t_int).astype(np.int32)
                    per_block_idx.append(loc)
                    if loc.size > 0:
                        node_parts.append(cb.cells[loc].ravel())
                uniq_v = np.unique(np.concatenate(node_parts)) if node_parts else np.empty((0,), dtype=np.int32)
                n_v = int(uniq_v.shape[0])
                for b_idx, (cb, loc) in enumerate(zip(mesh.cell_blocks, per_block_idx)):
                    if loc.size == 0:
                        continue
                    remapped = np.searchsorted(uniq_v, cb.cells[loc]).astype(np.int32) + offset
                    split_cell_arrays[b_idx][loc] = remapped
                vert_blocks.append(verts_orig[uniq_v])
                u_blocks.append(u_np[uniq_v])
                label: str | int = tag_to_name.get(t_int, t_int)
                region_slices.append((label, uniq_v, offset, offset + n_v))
                offset += n_v

            verts_split = np.concatenate(vert_blocks, axis=0)
            u_split = np.concatenate(u_blocks, axis=0)
            split_blocks = tuple(
                CellBlock(
                    cell_type=cb.cell_type,
                    degree=cb.degree,
                    cells=split_cell_arrays[b_idx],
                    cell_tags=cb.cell_tags,
                )
                for b_idx, cb in enumerate(mesh.cell_blocks)
            )
            split_mesh = Mesh.from_blocks(
                verts_split,
                split_blocks,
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


@jax.tree_util.register_pytree_node_class
class LoadStepSolutions(ABCSequence[Solution]):
    """Registered JAX PyTree container for sequential load-step :class:`Solution` results.

    Implements :class:`collections.abc.Sequence` of :class:`Solution` so indexing
    (``sols[i]``, ``sols[-1]``, ``sols[a:b]``), ``len(sols)``, and iteration work
    seamlessly while storing step-varying arrays stacked along leading axis ``0``
    and shared inputs unstacked.
    """

    def __init__(
        self,
        *,
        u_flats: jax.Array,
        space: FunctionSpace,
        physics: PhysicsModel,
        params: Any,
        residual_norms: jax.Array,
        solver_info: Any,
        states: Any = None,
        basis_params: Any = None,
        quad_params: Any = None,
        u_interiors: Any = None,
        contrib_params: tuple[Any, ...] = (),
        contrib_states: tuple[Any, ...] = (),
        vertices: jax.Array | None = None,
        n_steps: int | None = None,
    ) -> None:
        self.u_flats = u_flats
        self.space = space
        self.physics = physics
        self.params = params
        self.residual_norms = residual_norms
        self.solver_info = solver_info
        self.states = states
        self.basis_params = basis_params
        self.quad_params = quad_params
        self.u_interiors = u_interiors
        self.contrib_params = contrib_params
        self.contrib_states = contrib_states
        self.vertices = vertices
        self._n_steps = int(u_flats.shape[0]) if n_steps is None else int(n_steps)

    def tree_flatten(self) -> tuple[tuple[Any, ...], tuple[_StaticRef, int]]:
        children = (
            self.u_flats,
            self.residual_norms,
            self.solver_info,
            self.states,
            self.u_interiors,
            self.contrib_states,
            self.params,
            self.basis_params,
            self.quad_params,
            self.contrib_params,
            self.vertices,
        )
        return children, (_StaticRef(self.space, self.physics), self._n_steps)

    @classmethod
    def tree_unflatten(
        cls, aux_data: tuple[_StaticRef, int], children: Sequence[Any]
    ) -> LoadStepSolutions:
        static_ref, n_steps = aux_data
        (
            u_flats,
            residual_norms,
            solver_info,
            states,
            u_interiors,
            contrib_states,
            params,
            basis_params,
            quad_params,
            contrib_params,
            vertices,
        ) = children
        return cls(
            u_flats=u_flats,
            space=static_ref.space,
            physics=static_ref.physics,
            params=params,
            residual_norms=residual_norms,
            solver_info=solver_info,
            states=states,
            basis_params=basis_params,
            quad_params=quad_params,
            u_interiors=u_interiors,
            contrib_params=contrib_params,
            contrib_states=contrib_states,
            vertices=vertices,
            n_steps=n_steps,
        )

    @property
    def u(self) -> jax.Array:
        """Stacked primary nodal fields of shape ``(n_steps, V, U)``."""
        if self._n_steps == 0:
            return jnp.zeros(
                (0, self.space.n_nodes, self.space.n_components), dtype=jnp.float64
            )
        return jax.vmap(self.space.primary_nodal_values)(self.u_flats)

    def __len__(self) -> int:
        return self._n_steps

    @overload
    def __getitem__(self, index: int) -> Solution: ...

    @overload
    def __getitem__(self, index: slice) -> list[Solution]: ...

    def __getitem__(self, index: int | slice) -> Solution | list[Solution]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._n_steps))]
        if not isinstance(index, (int, np.integer)):
            raise TypeError(
                f"LoadStepSolutions indices must be integers or slices, not {type(index).__name__}"
            )
        idx = int(index)
        if idx < 0:
            idx += self._n_steps
        if idx < 0 or idx >= self._n_steps:
            raise IndexError(
                f"LoadStepSolutions index {index} out of range for {self._n_steps} steps."
            )
        return Solution(
            u_flat=self.u_flats[idx],
            space=self.space,
            physics=self.physics,
            params=self.params,
            residual_norm=self.residual_norms[idx],
            solver_info=_slice_pytree(self.solver_info, idx),
            state=_slice_pytree(self.states, idx),
            basis_params=self.basis_params,
            quad_params=self.quad_params,
            u_interior=_slice_pytree(self.u_interiors, idx),
            contrib_params=self.contrib_params,
            contrib_states=_slice_pytree(self.contrib_states, idx),
            vertices=self.vertices,
        )

    def __iter__(self) -> Iterator[Solution]:
        for i in range(self._n_steps):
            yield self[i]

    def __repr__(self) -> str:
        return (
            f"LoadStepSolutions(n_steps={self._n_steps}, "
            f"u_flats_shape={tuple(int(s) for s in self.u_flats.shape)})"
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


def _zero_reduced_linear_info() -> LinearSolveInfo:
    return LinearSolveInfo(
        iterations=jnp.asarray(0, dtype=jnp.int32),
        residual_norm=jnp.asarray(0.0, dtype=jnp.float64),
        relative_residual=jnp.asarray(0.0, dtype=jnp.float64),
        converged=jnp.asarray(True, dtype=jnp.bool_),
        method="direct",
        preconditioner="none",
    )


def _zero_reduced_nonlinear_info() -> NonlinearSolveInfo:
    return NonlinearSolveInfo(
        iterations=jnp.asarray(0, dtype=jnp.int32),
        residual_norm=jnp.asarray(0.0, dtype=jnp.float64),
        relative_residual=jnp.asarray(0.0, dtype=jnp.float64),
        converged=jnp.asarray(True, dtype=jnp.bool_),
        total_linear_iterations=jnp.asarray(0, dtype=jnp.int32),
    )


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
        enforce_hanging_constraints: bool = True,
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
        self.enforce_hanging_constraints: bool = bool(enforce_hanging_constraints)
        hang_mpcs: tuple[MultiPointConstraint, ...] = (
            tuple(getattr(space, "hanging_constraints", ()))
            if self.enforce_hanging_constraints
            else ()
        )
        raw_user_c = () if constraints is None else tuple(constraints)
        if hang_mpcs:
            hang_set = set(hang_mpcs)
            user_only = tuple(
                c
                for c in raw_user_c
                if not (isinstance(c, MultiPointConstraint) and c in hang_set)
            )
            self.constraints = (*hang_mpcs, *user_only)
        else:
            user_only = raw_user_c
            self.constraints = raw_user_c
        self.contributions: tuple[ElementContribution, ...] = tuple(contributions)
        self.initializer: Any = initializer

        self._dirichlet: CompiledDirichletBC = compile_dirichlet_bcs(
            space, self.dirichlet_bcs
        )
        self._constraint_system: ConstraintSystem | None = (
            ConstraintSystem.from_bcs(
                space,
                self.dirichlet_bcs,
                user_only,
                hanging_constraints=hang_mpcs,
            )
            if self.constraints
            else None
        )
        self._neumann_load: jax.Array = assemble_external_load(
            space, neumann_bcs=self.neumann_bcs
        )
        self._external_load: jax.Array = assemble_external_load(
            space, body_force=body_force, neumann_bcs=self.neumann_bcs
        )
        self._interior_body_load: jax.Array | tuple[jax.Array, ...] = assemble_interior_body_load(
            space, body_force=body_force
        )

        self._sparsity_pattern: SparsityPattern | None = None
        self._constraint_reduction_plan: ConstraintReductionPlan | None = None
        self._amg_hierarchy_cache: dict[bool, AMGSymbolicHierarchy] = {}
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
        pg_sym = all(
            (b.trial_basis is None and b.test_basis is None)
            or (
                b.trial_basis == b.test_basis
                and not (b.trial_basis is not None and b.trial_basis.is_solution_dependent)
            )
            for b in self.space.batches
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
        with jax.ensure_compile_time_eval():
            if not self.contributions:
                return self.space.sparsity_pattern
            dof_blocks = [
                *(b.elem_dofs_np for b in self.space.batches),
                *(c.elem_dofs_np for c in self.contributions),
            ]
            return build_coupled_sparsity_pattern(dof_blocks, self.space.n_dofs)

    @property
    def sparsity_pattern(self) -> SparsityPattern:
        """Lazily constructed coupled (or bulk) CSR sparsity pattern on GPU."""
        if self._sparsity_pattern is not None:
            return self._sparsity_pattern
        pat = self._build_current_sparsity()
        if not _in_jax_trace():
            self._sparsity_pattern = pat
        return pat

    def _get_constraint_reduction_plan(self) -> ConstraintReductionPlan:
        """Lazily construct symbolic sparse constraint reduction plan without tracing side effects."""
        assert self._constraint_system is not None
        if self._constraint_reduction_plan is not None:
            return self._constraint_reduction_plan
        with jax.ensure_compile_time_eval():
            pat = self.sparsity_pattern
            plan = self._constraint_system.build_reduction_plan(pat)
        if not _in_jax_trace():
            self._constraint_reduction_plan = plan
        return plan

    def _get_amg_hierarchy(self, *, constrained: bool) -> AMGSymbolicHierarchy:
        """Build (or retrieve cached) static symbolic AMG hierarchy safe inside ``jax.jit``."""
        cached = self._amg_hierarchy_cache.get(constrained)
        if cached is not None:
            return cached
        with jax.ensure_compile_time_eval():
            if constrained:
                plan = self._get_constraint_reduction_plan()
                pat = plan.red_pattern
                hier = AMGSymbolicHierarchy.from_sparsity(
                    pat.indptr,
                    pat.indices,
                    (pat.n_dofs, pat.n_dofs),
                    block_size=1,
                )
            else:
                pat = self.sparsity_pattern
                hier = AMGSymbolicHierarchy.from_sparsity(
                    pat.indptr,
                    pat.indices,
                    (pat.n_dofs, pat.n_dofs),
                    block_size=self.space.node_block_size,
                    constrained_mask=self._dirichlet.constrained_mask,
                )
        if not _in_jax_trace():
            self._amg_hierarchy_cache[constrained] = hier
        return hier

    def _current_contrib_cache_tokens(self) -> tuple[Any, ...]:
        return tuple(getattr(c, "cache_token", 0) for c in self.contributions)

    def _sync_contrib_cache(self) -> None:
        if _in_jax_trace():
            return
        if self.contributions:
            cur_tokens = self._current_contrib_cache_tokens()
            if cur_tokens != self._contrib_cache_tokens:
                self.rebuild_sparsity()

    def rebuild_sparsity(self) -> SparsityPattern:
        """Recompute coupled CSR sparsity pattern and invalidate cached JIT/operators."""
        self._sparsity_pattern = self._build_current_sparsity()
        self._constraint_reduction_plan = None
        self._amg_hierarchy_cache.clear()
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

        Preserves compiled nonlinear JIT kernels across pure Dirichlet-value /
        Neumann / body-force updates while invalidating cached AMG hierarchies,
        constraint reduction plans, and operators whenever topology/masks change.
        """
        dirichlet_updated = dirichlet_bcs is not None
        prev_mask = self._dirichlet.constrained_mask
        mask_changed = False
        if dirichlet_updated:
            self.dirichlet_bcs = tuple(dirichlet_bcs)
            self._dirichlet = compile_dirichlet_bcs(self.space, self.dirichlet_bcs)
            mask_changed = not bool(jnp.array_equal(prev_mask, self._dirichlet.constrained_mask))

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

        if dirichlet_updated:
            self._has_nonzero_dirichlet = (
                self._dirichlet.n_constrained > 0
                and bool(jnp.any(self._dirichlet.values != 0.0))
            )

        hang_mpcs = (
            tuple(getattr(self.space, "hanging_constraints", ()))
            if self.enforce_hanging_constraints
            else ()
        )
        constraints_changed = False
        if constraints is not None:
            raw_new = tuple(constraints)
            if hang_mpcs:
                hang_set = set(hang_mpcs)
                user_only = tuple(
                    c
                    for c in raw_new
                    if not (isinstance(c, MultiPointConstraint) and c in hang_set)
                )
                merged_new = (*hang_mpcs, *user_only)
            else:
                merged_new = raw_new
            if not _constraints_equal(merged_new, self.constraints):
                self.constraints = merged_new
                constraints_changed = True

        if constraints_changed or (self.constraints and dirichlet_updated):
            if self.constraints:
                if hang_mpcs:
                    hang_set = set(hang_mpcs)
                    cur_user = tuple(
                        c
                        for c in self.constraints
                        if not (isinstance(c, MultiPointConstraint) and c in hang_set)
                    )
                else:
                    cur_user = self.constraints
                self._constraint_system = ConstraintSystem.from_bcs(
                    self.space,
                    self.dirichlet_bcs,
                    cur_user,
                    hanging_constraints=hang_mpcs,
                )
            else:
                self._constraint_system = None
            self._constraint_reduction_plan = None
            self._amg_hierarchy_cache.clear()
            self._jit_cache.clear()
        elif mask_changed:
            self._amg_hierarchy_cache.clear()
            # Evict JIT kernels that may close over a static AMGSymbolicHierarchy
            # (which depends on constrained_mask), while preserving direct and
            # non-AMG kernels that accept dynamic (mask, g_full, ext_load, f_b).
            evict_keys = [
                k
                for k in self._jit_cache
                if isinstance(k, tuple)
                and len(k) >= 2
                and isinstance(k[1], SolverConfig)
                and k[1].method != "direct"
                and k[1].preconditioner in ("amg", "auto")
            ]
            for k in evict_keys:
                self._jit_cache.pop(k, None)
        if body_updated and self.space.has_learned_quadrature:
            self._jit_cache.clear()
        elif dirichlet_updated or neumann_updated or body_updated:
            # Dynamic-input JIT kernels (vertices / dirichlet_values / neumann_values)
            # close over self.dirichlet_bcs, self.neumann_bcs, and self.body_force;
            # evict them on BC/load updates while preserving standard (has_dyn_inputs=False)
            # compiled kernels that accept dynamic base load/Dirichlet arrays.
            dyn_evict_keys = [
                k
                for k in self._jit_cache
                if isinstance(k, tuple)
                and len(k) >= 5
                and k[0] in ("solve_core", "load_steps_scan")
                and bool(k[-1])
            ]
            for k in dyn_evict_keys:
                self._jit_cache.pop(k, None)

    def init_state(self) -> Any:
        """Allocate initial quadrature-point internal state for stateful physics (or ``None``)."""
        if not self.physics.is_stateful:
            return None
        if isinstance(self.physics, RegionPhysics):
            if any(hasattr(b, "global_cell_indices") for b in self.space.batches):
                out_st: dict[str | int, Any] = {}
                for rb in self.physics.blocks:
                    if not rb.physics.is_stateful:
                        out_st[rb.key] = None
                    else:
                        st_b_map: dict[int, Any] = {}
                        for b_idx, batch in enumerate(self.space.batches):
                            for rb_i, loc_np, _, _ in _region_slices_for_batch(
                                self.physics, self.space, b_idx, batch
                            ):
                                if rb_i.tag == rb.tag:
                                    st_b_map[b_idx] = rb.physics.init_state(
                                        int(loc_np.shape[0]), batch.n_quad_points
                                    )
                        out_st[rb.key] = st_b_map
                return out_st
            return self.physics.init_state_for_space(self.space)
        if not self.space.is_mixed:
            return self.physics.init_state(
                self.space.n_elements, self.space.batches[0].n_quad_points
            )
        return tuple(
            self.physics.init_state(b.n_elements, b.n_quad_points)
            for b in self.space.batches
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
        if not self.space.has_learned_basis:
            return None
        if not self.space.is_mixed:
            tb = self.space.batches[0].trial_basis
            return None if tb is None else tb.default_params()
        return tuple(
            None if b.trial_basis is None else b.trial_basis.default_params()
            for b in self.space.batches
        )

    def _resolve_quad_params(self, quad_params: Any) -> Any:
        if quad_params is not None:
            return quad_params
        if not self.space.has_learned_quadrature:
            return None
        if not self.space.is_mixed:
            lq = self.space.batches[0].learned_quadrature
            return None if lq is None else lq.default_params()
        return tuple(
            None if b.learned_quadrature is None else b.learned_quadrature.default_params()
            for b in self.space.batches
        )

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
        """Assemble (or reuse cached static) external & interior loads purely in JAX."""
        scale_arr = jnp.asarray(load_scale, dtype=jnp.float64)
        ext_base = self._external_load if base_external_load is None else base_external_load
        fb_base = (
            self._interior_body_load
            if base_interior_body_load is None
            else base_interior_body_load
        )
        neu_base = self._neumann_load if base_neumann_load is None else base_neumann_load
        dyn_quad = (
            (not use_default_quad)
            and (quad_params is not None)
            and self.space.has_learned_quadrature
        )
        if vertices is None and neumann_values is None and not dyn_quad:
            return (
                ext_base * scale_arr,
                _scale_interior_load(fb_base, scale_arr),
            )

        qp_eff = quad_params if dyn_quad else None
        if vertices is None and neumann_values is None:
            # Only learned quadrature changed; Neumann boundary load is unchanged.
            if self.body_force is not None:
                ext = neu_base + assemble_external_load(
                    self.space, body_force=self.body_force, quad_params=qp_eff
                )
                f_b = assemble_interior_body_load(
                    self.space, body_force=self.body_force, quad_params=qp_eff
                )
            else:
                ext = neu_base
                f_b = fb_base
        else:
            ext = assemble_external_load(
                self.space,
                body_force=self.body_force,
                neumann_bcs=self.neumann_bcs,
                quad_params=qp_eff,
                vertices=vertices,
                neumann_values=neumann_values,
            )
            f_b = assemble_interior_body_load(
                self.space,
                body_force=self.body_force,
                quad_params=qp_eff,
                vertices=vertices,
            )
        return ext * scale_arr, _scale_interior_load(f_b, scale_arr)

    def _compute_loads_for_quad(
        self,
        quad_params: Any,
        *,
        load_scale: float | jax.Array = 1.0,
        use_default_quad: bool = True,
    ) -> tuple[jax.Array, jax.Array | tuple[jax.Array, ...]]:
        """Backwards-compatible pure-JAX load helper."""
        return self._compute_loads(
            quad_params, load_scale=load_scale, use_default_quad=use_default_quad
        )

    def _compute_dirichlet_values(
        self,
        dirichlet_values: Any = None,
        vertices: jax.Array | None = None,
    ) -> jax.Array:
        """Compute full Dirichlet value vector ``(n_dofs,)`` purely in JAX."""
        if dirichlet_values is None and vertices is None:
            return self._dirichlet.full_values
        return compile_dirichlet_values_jax(
            self.space,
            self.dirichlet_bcs,
            self._dirichlet,
            dirichlet_values,
            vertices,
        )

    def _compute_constraint_offset(
        self,
        dirichlet_values: Any = None,
        vertices: jax.Array | None = None,
    ) -> jax.Array:
        """Compute full constraint offset ``g`` purely in JAX (supporting dynamic Dirichlet/vertices)."""
        assert self._constraint_system is not None
        cs = self._constraint_system
        if dirichlet_values is None and vertices is None:
            return cs.g
        dir_full = self._compute_dirichlet_values(dirichlet_values, vertices)
        return cs.offset_from_dirichlet_jax(dir_full)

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

    def _eval_initializer(
        self,
        init_obj: Any,
        params: Any,
        load_scale: jax.Array,
        state: Any,
    ) -> jax.Array:
        if hasattr(init_obj, "predict_u0"):
            return jnp.asarray(
                init_obj.predict_u0(self, params, load_scale=load_scale, state=state),
                dtype=jnp.float64,
            )
        return jnp.asarray(init_obj(self, params, load_scale), dtype=jnp.float64)

    def _validate_learned_inputs_eager(
        self,
        *,
        validate_basis: bool,
        validate_quadrature: bool,
        use_default_basis: bool,
        use_default_quad: bool,
        bp: Any,
        qp: Any,
    ) -> None:
        """Run host-side learned basis/quadrature validation (called only when NOT tracing)."""
        batches = self.space.batches
        n_batches = len(batches)
        is_mixed = self.space.is_mixed

        if validate_basis and self.space.has_learned_basis and not use_default_basis:
            for b_idx, batch in enumerate(batches):
                if batch.trial_basis is None:
                    continue
                bp_b = _resolve_batch_pytree(bp, batch, b_idx, n_batches, is_mixed=is_mixed)
                z_sample = (
                    batch.cell_features[0]
                    if batch.cell_features is not None and batch.n_elements > 0
                    else None
                )
                validate_learned_basis(
                    batch.trial_basis,
                    bp_b,
                    cell_features_sample=z_sample,
                    hessian_tol=self.space.hessian_tol,
                )

        if validate_quadrature and self.space.has_learned_quadrature and not use_default_quad:
            for b_idx, batch in enumerate(batches):
                if batch.learned_quadrature is None:
                    continue
                qp_b = _resolve_batch_pytree(qp, batch, b_idx, n_batches, is_mixed=is_mixed)
                z_sample = (
                    batch.cell_features[: min(4, batch.n_elements)]
                    if batch.cell_features is not None and batch.n_elements > 0
                    else None
                )
                validate_learned_quadrature(
                    batch.learned_quadrature,
                    qp_b,
                    cell_features_sample=z_sample,
                )

    def _mf_preconditioner_diag_and_blocks(
        self,
        u_eff: jax.Array | None,
        p_in: Any,
        bp_in: Any,
        f_b_in: jax.Array | tuple[jax.Array, ...],
        st_in: Any,
        cp_in: tuple[Any, ...],
        cst_in: tuple[Any, ...],
        mask: jax.Array | None,
        qp_in: Any = None,
        *,
        vertices: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array | None]:
        """Compute matrix-free diagonal and optional ``(V, U, U)`` nodal blocks across all batches."""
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
                vertices=vertices,
            )
            diag = jnp.diagonal(nodal_blocks, axis1=1, axis2=2).ravel()
            return diag, nodal_blocks

        K_blocks = assemble_element_stiffness_blocks(
            self.space,
            self.physics,
            u_eff,
            p_in,
            state=st_in,
            basis_params=bp_in,
            quad_params=qp_in,
            interior_body_load=f_b_in,
            vertices=vertices,
        )
        diag = jnp.zeros((self.space.n_dofs,), dtype=jnp.float64)
        for batch, K_e in zip(self.space.batches, K_blocks):
            diag_e = jnp.diagonal(K_e, axis1=1, axis2=2)
            diag = diag.at[batch.elem_dofs].add(diag_e)
        for c, cp, cst in zip(self.contributions, cp_in, cst_in):
            K_c = c.assemble_element_stiffness(u_eff, cp, cst)
            diag = diag.at[c.elem_dofs].add(jnp.diagonal(K_c, axis1=1, axis2=2))
        if mask is not None:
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
        vertices: jax.Array | None = None,
        dirichlet_values: Any = None,
        neumann_values: Any = None,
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
        ext_load, f_b = self._compute_loads(
            qp,
            use_default_quad=use_def_q,
            vertices=vertices,
            neumann_values=neumann_values,
        )
        cs = self._constraint_system
        pattern = self.sparsity_pattern

        if cs is not None:
            plan = self._get_constraint_reduction_plan()
            g_eff = self._compute_constraint_offset(dirichlet_values, vertices)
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
                    vertices=vertices,
                )
                K_red = cs.reduce_matrix_csr_jax(K_raw, plan)
                rhs_base = (
                    ext_load
                    - assemble_internal_residual(
                        self.space,
                        self.physics,
                        g_eff,
                        p,
                        state=st,
                        basis_params=bp,
                        quad_params=qp,
                        interior_body_load=f_b,
                        contributions=self.contributions,
                        contrib_params=cp,
                        contrib_states=cst,
                        vertices=vertices,
                    )
                    if self.space.has_condensed_interior
                    else ext_load - K_raw.matvec(g_eff)
                )
                b_red = cs.restrict_residual(rhs_base)
                return K_red, b_red
            u_vec = g_eff if u is None else jnp.asarray(u, dtype=jnp.float64)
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
                vertices=vertices,
            )
            K_red = cs.reduce_matrix_csr_jax(K_raw, plan)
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
                vertices=vertices,
            )
            return K_red, -cs.restrict_residual(r_full)

        mask = self._dirichlet.constrained_mask
        g_full = self._compute_dirichlet_values(dirichlet_values, vertices)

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
                vertices=vertices,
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
                    vertices=vertices,
                )
                if self.space.has_condensed_interior
                else (
                    ext_load - K_raw.matvec(g_full)
                    if self._dirichlet.n_constrained > 0
                    else ext_load
                )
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
            vertices=vertices,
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
            vertices=vertices,
        )
        r_bc = jnp.where(mask, u_vec - g_full, r_raw)
        return K_bc, -r_bc

    # ------------------------------------------------------------------
    # Pure-functional solver cores (zero cache/attribute mutation, 100% JIT & AD)
    # ------------------------------------------------------------------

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
    ) -> tuple[jax.Array, LinearSolveInfo]:
        lin_cfg = cfg.to_linear_config()
        is_csr = cfg.operator == "csr"
        block_size = self.space.node_block_size
        is_pg = self.space.is_petrov_galerkin
        sym = self.effective_is_symmetric
        has_cond_int = self.space.has_condensed_interior

        method, prec_name = resolve_solver_choices(
            n_dofs=self.space.n_dofs,
            config=lin_cfg,
            is_csr=is_csr,
            symmetric=sym,
            block_size=block_size,
            has_diag=True,
            has_nodal_blocks=(block_size > 1 and not is_pg),
            reuse_operator=reuse_operator,
            traced=traced_choice,
        )

        x0_lift = None if x0 is None else jnp.where(mask, 0.0, x0 - g_full)

        if is_csr:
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
                contrib_params=cp,
                sparsity_pattern=pattern,
                vertices=vertices,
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
                    vertices=vertices,
                )
            elif skip_dirichlet_lift:
                rhs_free = ext_load
            else:
                rhs_free = ext_load - K_raw.matvec(g_full)
            b_lift = jnp.where(mask, 0.0, rhs_free)

            if method == "direct":
                du, info = solve_direct(K_bc, b_lift, symmetric=sym)
            elif prec_name == "amg":
                amg_hier = self._get_amg_hierarchy(constrained=False)
                prec = amg_hier.build_amg(K_bc, constrained_mask=mask)
                du, info = _solve_csr_with_prec(
                    K_bc, b_lift, prec, method, "amg", lin_cfg, x0=x0_lift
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
                du, info = _solve_csr_with_prec(
                    K_bc, b_lift, prec, method, prec_name, lin_cfg, x0=x0_lift
                )
            return jnp.where(mask, g_full, du), info

        empty_cst = tuple(None for _ in self.contributions)
        if skip_dirichlet_lift and not has_cond_int:
            rhs_free = ext_load
        else:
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
                contrib_states=empty_cst,
                vertices=vertices,
            )
        b_lift = jnp.where(mask, 0.0, rhs_free)

        nodal_blocks = None
        diag = None
        if prec_name in ("jacobi", "block_jacobi", "chebyshev"):
            diag, nodal_blocks = self._mf_preconditioner_diag_and_blocks(
                None, p, bp, f_b, None, cp, empty_cst, mask, qp_in=qp, vertices=vertices
            )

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
            vertices=vertices,
        )

        eff_prec = prec_name if (not is_pg or prec_name != "block_jacobi") else "jacobi"
        prec = build_jax_preconditioner(
            eff_prec,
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
                preconditioner_name=eff_prec,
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
                preconditioner_name=eff_prec,
            )
        return jnp.where(mask, g_full, du), info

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
    ) -> tuple[jax.Array, LinearSolveInfo]:
        assert self._constraint_system is not None
        cs = self._constraint_system
        if cs.n_reduced == 0:
            return g_eff, _zero_reduced_linear_info()

        lin_cfg = cfg.to_linear_config()
        sym = self.effective_is_symmetric
        has_cond_int = self.space.has_condensed_interior
        x0_red = None if x0 is None else cs.reduce_initial_guess(x0)

        if cfg.operator == "csr":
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
                contrib_params=cp,
                sparsity_pattern=pattern,
                vertices=vertices,
            )
            K_red = cs.reduce_matrix_csr_jax(K_raw, plan)
            rhs_base = (
                ext_load
                - assemble_internal_residual(
                    self.space,
                    self.physics,
                    g_eff,
                    p,
                    basis_params=bp,
                    quad_params=qp,
                    interior_body_load=f_b,
                    contributions=self.contributions,
                    contrib_params=cp,
                    vertices=vertices,
                )
                if has_cond_int
                else ext_load - K_raw.matvec(g_eff)
            )
            b_red = cs.restrict_residual(rhs_base)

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
            if method_r == "direct":
                u_red, info = solve_direct(K_red, b_red, symmetric=sym)
            elif prec_r == "amg":
                amg_hier = self._get_amg_hierarchy(constrained=True)
                prec = amg_hier.build_amg(K_red)
                u_red, info = _solve_csr_with_prec(
                    K_red, b_red, prec, method_r, "amg", lin_cfg, x0=x0_red
                )
            else:
                prec = build_jax_preconditioner(
                    prec_r,
                    K_red,
                    block_size=1,
                    diag_idx=plan.red_pattern.diag_idx,
                    rows=plan.red_pattern.rows,
                )
                u_red, info = _solve_csr_with_prec(
                    K_red, b_red, prec, method_r, prec_r, lin_cfg, x0=x0_red
                )
            return cs.prolongate(u_red, g=g_eff), info

        empty_cst = tuple(None for _ in self.contributions)
        full_mv = make_matrix_free_operator(
            self.space,
            self.physics,
            None,
            p,
            None,
            basis_params=bp,
            quad_params=qp,
            interior_body_load=f_b,
            contributions=self.contributions,
            contrib_params=cp,
            contrib_states=empty_cst,
            vertices=vertices,
        )
        red_mv = cs.reduce_matvec(full_mv)
        r_g = assemble_internal_residual(
            self.space,
            self.physics,
            g_eff,
            p,
            basis_params=bp,
            quad_params=qp,
            interior_body_load=f_b,
            contributions=self.contributions,
            contrib_params=cp,
            contrib_states=empty_cst,
            vertices=vertices,
        )
        b_red = cs.restrict_residual(ext_load - r_g)

        method_r, prec_r = resolve_solver_choices(
            n_dofs=cs.n_reduced,
            config=lin_cfg,
            is_csr=False,
            symmetric=sym,
            block_size=1,
            has_diag=True,
            has_nodal_blocks=False,
            reuse_operator=reuse_operator,
            traced=traced_choice,
        )
        diag_red = None
        if prec_r in ("jacobi", "chebyshev"):
            diag_full, _ = self._mf_preconditioner_diag_and_blocks(
                None, p, bp, f_b, None, cp, empty_cst, None, qp_in=qp, vertices=vertices
            )
            diag_red = cs.reduce_diagonal_jax(diag_full)

        resolved_lin = LinearSolverConfig(
            method=method_r,  # type: ignore[arg-type]
            preconditioner=prec_r,  # type: ignore[arg-type]
            operator=lin_cfg.operator,
            rtol=lin_cfg.rtol,
            atol=lin_cfg.atol,
            max_iter=lin_cfg.max_iter,
            gmres_restart=lin_cfg.gmres_restart,
        )
        u_red, info = solve_linear(
            red_mv,
            b_red,
            resolved_lin,
            x0=x0_red,
            symmetric=sym,
            block_size=1,
            diag=diag_red,
        )
        return cs.prolongate(u_red, g=g_eff), info

    def _solve_nonlinear_standard_core(
        self,
        cfg: SolverConfig,
        p: Any,
        bp: Any,
        qp: Any,
        cp: tuple[Any, ...],
        u0: jax.Array | None,
        ext_load: jax.Array,
        f_b: jax.Array | tuple[jax.Array, ...],
        g_full: jax.Array,
        mask: jax.Array,
        st_old: Any,
        cst_old: tuple[Any, ...],
        vertices: jax.Array | None,
    ) -> tuple[jax.Array, NonlinearSolveInfo, Any, tuple[Any, ...]]:
        nl_cfg = cfg.to_nonlinear_config()
        lin_cfg = nl_cfg.linear
        is_csr = lin_cfg.operator == "csr"
        block_size = self.space.node_block_size
        is_pg = self.space.is_petrov_galerkin
        sym = self.effective_is_symmetric

        method, prec_name = resolve_solver_choices(
            n_dofs=self.space.n_dofs,
            config=lin_cfg,
            is_csr=is_csr,
            symmetric=sym,
            block_size=block_size,
            has_diag=True,
            has_nodal_blocks=(block_size > 1 and not is_pg),
            reuse_operator=False,
            traced=True,
        )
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

        pattern = self.sparsity_pattern if is_csr else None
        amg_hier = (
            self._get_amg_hierarchy(constrained=False)
            if (is_csr and method != "direct" and prec_name == "amg")
            else None
        )

        u0_raw = self.space.zeros() if u0 is None else jnp.asarray(u0, dtype=jnp.float64)
        u0_proj = jnp.where(mask, g_full, u0_raw)

        def residual_bc(u: jax.Array, bundle: Any) -> jax.Array:
            p_a, bp_a, qp_a, cp_a, st_a, cst_a, ext_a, fb_a, g_a, verts_a = bundle
            u_eff = jnp.where(mask, g_a, u)
            r_raw = assemble_residual(
                self.space,
                self.physics,
                u_eff,
                p_a,
                external_load=ext_a,
                state=st_a,
                basis_params=bp_a,
                quad_params=qp_a,
                interior_body_load=fb_a,
                contributions=self.contributions,
                contrib_params=cp_a,
                contrib_states=cst_a,
                vertices=verts_a,
            )
            return jnp.where(mask, u - g_a, r_raw)

        def tangent_solve_fn(
            u: jax.Array, bundle: Any, rhs: jax.Array, *, transpose: bool = False
        ) -> tuple[jax.Array, LinearSolveInfo]:
            p_a, bp_a, qp_a, cp_a, st_a, cst_a, _, fb_a, g_a, verts_a = bundle
            u_eff = jnp.where(mask, g_a, u)
            if is_csr:
                assert pattern is not None
                K_raw = assemble_tangent_csr(
                    self.space,
                    self.physics,
                    u_eff,
                    p_a,
                    state=st_a,
                    basis_params=bp_a,
                    quad_params=qp_a,
                    interior_body_load=fb_a,
                    contributions=self.contributions,
                    contrib_params=cp_a,
                    contrib_states=cst_a,
                    sparsity_pattern=pattern,
                    vertices=verts_a,
                )
                K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
                if transpose and not sym:
                    if method == "direct":
                        return solve_direct(K_bc.todense().T, rhs, symmetric=False)
                    prec = build_jax_preconditioner(
                        prec_name,
                        K_bc,
                        block_size=block_size,
                        diag_idx=pattern.diag_idx,
                        rows=pattern.rows,
                        constrained_mask=mask,
                        amg_hierarchy=amg_hier,
                    )
                    if isinstance(prec, BlockJacobiPreconditioner):
                        prec = BlockJacobiPreconditioner(
                            inv_blocks=jnp.swapaxes(prec.inv_blocks, -1, -2)
                        )
                    return solve_linear(
                        K_bc.rmatvec,
                        rhs,
                        resolved_lin_cfg,
                        preconditioner=prec,
                        symmetric=False,
                        block_size=block_size,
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
                    amg_hierarchy=amg_hier,
                )

            matvec = make_matrix_free_operator(
                self.space,
                self.physics,
                u_eff,
                p_a,
                mask,
                state=st_a,
                basis_params=bp_a,
                quad_params=qp_a,
                interior_body_load=fb_a,
                contributions=self.contributions,
                contrib_params=cp_a,
                contrib_states=cst_a,
                vertices=verts_a,
            )
            diag, nodal_blocks = self._mf_preconditioner_diag_and_blocks(
                u_eff, p_a, bp_a, fb_a, st_a, cp_a, cst_a, mask, qp_in=qp_a, vertices=verts_a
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

        bundle = (p, bp, qp, cp, st_old, cst_old, ext_load, f_b, g_full, vertices)
        u_sol, info = newton_solve(
            residual_bc,
            tangent_solve_fn,
            u0_proj,
            bundle,
            resolved_nl_cfg,
            symmetric=sym,
        )
        st_new = update_quadrature_state(
            self.space,
            self.physics,
            u_sol,
            st_old,
            p,
            basis_params=bp,
            quad_params=qp,
            interior_body_load=f_b,
            vertices=vertices,
        )
        cst_new = self._update_contrib_states(u_sol, cst_old, cp)
        return u_sol, info, st_new, cst_new

    def _solve_nonlinear_constrained_core(
        self,
        cfg: SolverConfig,
        p: Any,
        bp: Any,
        qp: Any,
        cp: tuple[Any, ...],
        u0: jax.Array | None,
        ext_load: jax.Array,
        f_b: jax.Array | tuple[jax.Array, ...],
        g_eff: jax.Array,
        st_old: Any,
        cst_old: tuple[Any, ...],
        vertices: jax.Array | None,
    ) -> tuple[jax.Array, NonlinearSolveInfo, Any, tuple[Any, ...]]:
        assert self._constraint_system is not None
        cs = self._constraint_system
        if cs.n_reduced == 0:
            st_new = update_quadrature_state(
                self.space,
                self.physics,
                g_eff,
                st_old,
                p,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                vertices=vertices,
            )
            cst_new = self._update_contrib_states(g_eff, cst_old, cp)
            return g_eff, _zero_reduced_nonlinear_info(), st_new, cst_new

        nl_cfg = cfg.to_nonlinear_config()
        lin_cfg = nl_cfg.linear
        is_csr = lin_cfg.operator == "csr"
        sym = self.effective_is_symmetric

        method, prec_name = resolve_solver_choices(
            n_dofs=cs.n_reduced,
            config=lin_cfg,
            is_csr=is_csr,
            symmetric=sym,
            block_size=1,
            has_diag=True,
            has_nodal_blocks=False,
            reuse_operator=False,
            traced=True,
        )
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

        pattern = self.sparsity_pattern if is_csr else None
        plan = self._get_constraint_reduction_plan() if is_csr else None
        amg_hier = (
            self._get_amg_hierarchy(constrained=True)
            if (is_csr and method != "direct" and prec_name == "amg")
            else None
        )

        u0_full = self.space.zeros() if u0 is None else jnp.asarray(u0, dtype=jnp.float64)
        u0_red = cs.reduce_initial_guess(u0_full)

        def residual_red(u_red: jax.Array, bundle: Any) -> jax.Array:
            p_a, bp_a, qp_a, cp_a, st_a, cst_a, ext_a, fb_a, g_a, verts_a = bundle
            u_full = cs.prolongate(u_red, g=g_a)
            r_full = assemble_residual(
                self.space,
                self.physics,
                u_full,
                p_a,
                external_load=ext_a,
                state=st_a,
                basis_params=bp_a,
                quad_params=qp_a,
                interior_body_load=fb_a,
                contributions=self.contributions,
                contrib_params=cp_a,
                contrib_states=cst_a,
                vertices=verts_a,
            )
            return cs.restrict_residual(r_full)

        def tangent_solve_red(
            u_red: jax.Array, bundle: Any, rhs: jax.Array, *, transpose: bool = False
        ) -> tuple[jax.Array, LinearSolveInfo]:
            p_a, bp_a, qp_a, cp_a, st_a, cst_a, _, fb_a, g_a, verts_a = bundle
            u_full = cs.prolongate(u_red, g=g_a)
            if is_csr:
                assert pattern is not None and plan is not None
                K_raw = assemble_tangent_csr(
                    self.space,
                    self.physics,
                    u_full,
                    p_a,
                    state=st_a,
                    basis_params=bp_a,
                    quad_params=qp_a,
                    interior_body_load=fb_a,
                    contributions=self.contributions,
                    contrib_params=cp_a,
                    contrib_states=cst_a,
                    sparsity_pattern=pattern,
                    vertices=verts_a,
                )
                K_red = cs.reduce_matrix_csr_jax(K_raw, plan)
                if transpose and not sym:
                    if method == "direct":
                        return solve_direct(K_red.todense().T, rhs, symmetric=False)
                    prec = build_jax_preconditioner(
                        prec_name,
                        K_red,
                        block_size=1,
                        diag_idx=plan.red_pattern.diag_idx,
                        rows=plan.red_pattern.rows,
                        amg_hierarchy=amg_hier,
                    )
                    return solve_linear(
                        K_red.rmatvec,
                        rhs,
                        resolved_lin_cfg,
                        preconditioner=prec,
                        symmetric=False,
                        block_size=1,
                        transpose_matvec=K_red.matvec,
                    )
                return solve_linear(
                    K_red,
                    rhs,
                    resolved_lin_cfg,
                    symmetric=sym,
                    block_size=1,
                    diag_idx=plan.red_pattern.diag_idx,
                    rows=plan.red_pattern.rows,
                    transpose_matvec=K_red.rmatvec,
                    amg_hierarchy=amg_hier,
                )

            full_mv = make_matrix_free_operator(
                self.space,
                self.physics,
                u_full,
                p_a,
                None,
                state=st_a,
                basis_params=bp_a,
                quad_params=qp_a,
                interior_body_load=fb_a,
                contributions=self.contributions,
                contrib_params=cp_a,
                contrib_states=cst_a,
                vertices=verts_a,
            )
            red_mv = cs.reduce_matvec(full_mv)
            diag_red = None
            if prec_name in ("jacobi", "chebyshev"):
                diag_full, _ = self._mf_preconditioner_diag_and_blocks(
                    u_full, p_a, bp_a, fb_a, st_a, cp_a, cst_a, None, qp_in=qp_a, vertices=verts_a
                )
                diag_red = cs.reduce_diagonal_jax(diag_full)
            op = red_mv
            if transpose and not sym:
                zero_v = jnp.zeros_like(rhs)
                op = lambda v: jax.linear_transpose(red_mv, zero_v)(v)[0]
            return solve_linear(
                op,
                rhs,
                resolved_lin_cfg,
                symmetric=sym,
                block_size=1,
                diag=diag_red,
            )

        bundle = (p, bp, qp, cp, st_old, cst_old, ext_load, f_b, g_eff, vertices)
        u_red_star, info = newton_solve(
            residual_red,
            tangent_solve_red,
            u0_red,
            bundle,
            resolved_nl_cfg,
            symmetric=sym,
        )
        u_full_star = cs.prolongate(u_red_star, g=g_eff)
        st_new = update_quadrature_state(
            self.space,
            self.physics,
            u_full_star,
            st_old,
            p,
            basis_params=bp,
            quad_params=qp,
            interior_body_load=f_b,
            vertices=vertices,
        )
        cst_new = self._update_contrib_states(u_full_star, cst_old, cp)
        return u_full_star, info, st_new, cst_new

    def _build_picard_callbacks(
        self,
        pic_cfg: PicardSolverConfig,
        method: str,
        prec_name: str,
        pattern: SparsityPattern | None,
        mask: jax.Array,
        *,
        amg_hier: AMGSymbolicHierarchy | None = None,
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
            phys_p, bas_p, quad_p, cp_in, st_in, cst_in, ext_load_in, f_b_in, g_in, verts_in = bundle
            u_eff = jnp.where(mask, g_in, u)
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
                vertices=verts_in,
            )
            return jnp.where(mask, u - g_in, r_raw)

        def lagged_solve_fn(
            u_lag: jax.Array, bundle: Any, rhs: jax.Array, *, transpose: bool = False
        ) -> tuple[jax.Array, LinearSolveInfo]:
            phys_p, bas_p, quad_p, cp_in, st_in, cst_in, _, f_b_in, g_in, verts_in = bundle
            u_eff = jnp.where(mask, g_in, u_lag)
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
                    vertices=verts_in,
                )
                K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
                if transpose and not sym:
                    if method == "direct":
                        return solve_direct(K_bc.todense().T, rhs, symmetric=False)
                    prec = build_jax_preconditioner(
                        prec_name,
                        K_bc,
                        block_size=block_size,
                        diag_idx=pattern.diag_idx,
                        rows=pattern.rows,
                        constrained_mask=mask,
                        amg_hierarchy=amg_hier,
                    )
                    if isinstance(prec, BlockJacobiPreconditioner):
                        prec = BlockJacobiPreconditioner(
                            inv_blocks=jnp.swapaxes(prec.inv_blocks, -1, -2)
                        )
                    return solve_linear(
                        K_bc.rmatvec,
                        rhs,
                        resolved_lin,
                        preconditioner=prec,
                        symmetric=False,
                        block_size=block_size,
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
                    amg_hierarchy=amg_hier,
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
                vertices=verts_in,
            )
            diag, nodal_blocks = self._mf_preconditioner_diag_and_blocks(
                u_eff, phys_p, bas_p, f_b_in, st_in, cp_in, cst_in, mask, qp_in=quad_p, vertices=verts_in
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
                phys_p, bas_p, quad_p, cp_in, st_in, cst_in, _, f_b_in, g_in, verts_in = bundle
                u_eff = jnp.where(mask, g_in, u_star)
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
                    vertices=verts_in,
                )
                K_bc = apply_dirichlet_csr(K_raw, pattern, mask)
                p_obj = build_jax_preconditioner(
                    prec_name,
                    K_bc,
                    block_size=block_size,
                    diag_idx=pattern.diag_idx,
                    rows=pattern.rows,
                    constrained_mask=mask,
                    amg_hierarchy=amg_hier,
                )
                if transpose and isinstance(p_obj, BlockJacobiPreconditioner):
                    return BlockJacobiPreconditioner(
                        inv_blocks=jnp.swapaxes(p_obj.inv_blocks, -1, -2)
                    )
                return p_obj

        return residual_bc, lagged_solve_fn, adjoint_prec_fn

    def _solve_picard_standard_core(
        self,
        cfg: SolverConfig,
        p: Any,
        bp: Any,
        qp: Any,
        cp: tuple[Any, ...],
        u0: jax.Array | None,
        ext_load: jax.Array,
        f_b: jax.Array | tuple[jax.Array, ...],
        g_full: jax.Array,
        mask: jax.Array,
        st_old: Any,
        cst_old: tuple[Any, ...],
        vertices: jax.Array | None,
    ) -> tuple[jax.Array, NonlinearSolveInfo, Any, tuple[Any, ...]]:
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
            traced=True,
        )
        pattern = self.sparsity_pattern if is_csr else None
        amg_hier = (
            self._get_amg_hierarchy(constrained=False)
            if (is_csr and method != "direct" and prec_name == "amg")
            else None
        )

        u0_raw = self.space.zeros() if u0 is None else jnp.asarray(u0, dtype=jnp.float64)
        u0_proj = jnp.where(mask, g_full, u0_raw)
        bundle = (p, bp, qp, cp, st_old, cst_old, ext_load, f_b, g_full, vertices)

        residual_bc, lagged_solve_fn, adjoint_prec_fn = self._build_picard_callbacks(
            pic_cfg, method, prec_name, pattern, mask, amg_hier=amg_hier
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
            p,
            basis_params=bp,
            quad_params=qp,
            interior_body_load=f_b,
            vertices=vertices,
        )
        cst_new = self._update_contrib_states(u_sol, cst_old, cp)
        return u_sol, info, st_new, cst_new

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
        """Pure-functional end-to-end solve kernel (zero side effects, directly JIT/AD/scan-able)."""
        ext_load, f_b = self._compute_loads(
            qp,
            load_scale=scale_arr,
            use_default_quad=use_default_quad,
            vertices=vertices,
            neumann_values=neumann_values,
            base_external_load=base_external_load,
            base_interior_body_load=base_interior_body_load,
            base_neumann_load=base_neumann_load,
        )
        verts_arr = None if vertices is None else jnp.asarray(vertices, dtype=jnp.float64)
        st_old = self.init_state() if (self.physics.is_stateful and st_in is None) else st_in
        cst_old = cst_in
        st_new: Any = None
        cst_new: tuple[Any, ...] = tuple(None for _ in self.contributions)
        cs = self._constraint_system
        mask_eff = (
            self._dirichlet.constrained_mask
            if base_dirichlet_mask is None
            else base_dirichlet_mask
        )

        def _resolve_g_full() -> jax.Array:
            if (
                dirichlet_values is None
                and base_dirichlet_values is not None
                and (verts_arr is None or not any(callable(bc.value) for bc in self.dirichlet_bcs))
            ):
                return base_dirichlet_values
            return self._compute_dirichlet_values(dirichlet_values, verts_arr)

        if self.effective_is_linear and not self.effective_is_stateful:
            if cs is not None:
                g_eff = self._compute_constraint_offset(dirichlet_values, verts_arr)
                u_sol, info = self._solve_linear_constrained_core(
                    cfg,
                    p,
                    bp,
                    qp,
                    cp,
                    ext_load,
                    f_b,
                    g_eff,
                    u0_in,
                    verts_arr,
                    reuse_operator=reuse_operator,
                    traced_choice=traced_choice,
                )
            else:
                g_full = _resolve_g_full()
                u_sol, info = self._solve_linear_standard_core(
                    cfg,
                    p,
                    bp,
                    qp,
                    cp,
                    ext_load,
                    f_b,
                    g_full,
                    mask_eff,
                    u0_in,
                    verts_arr,
                    reuse_operator=reuse_operator,
                    traced_choice=traced_choice,
                    skip_dirichlet_lift=(
                        dirichlet_values is None and not self._has_nonzero_dirichlet
                    ),
                )
        else:
            use_picard = (cfg.nonlinear_method == "picard") or (
                cfg.nonlinear_method == "auto" and self.space.has_solution_dependent_basis
            )
            if use_picard:
                if cs is not None:
                    raise NotImplementedError(
                        "Picard lagged-basis solves with PeriodicBC / MultiPointConstraint "
                        "are not yet supported; use standard Dirichlet/Neumann BCs."
                    )
                g_full = _resolve_g_full()
                u_sol, info, st_new, cst_new = self._solve_picard_standard_core(
                    cfg,
                    p,
                    bp,
                    qp,
                    cp,
                    u0_in,
                    ext_load,
                    f_b,
                    g_full,
                    mask_eff,
                    st_old,
                    cst_old,
                    verts_arr,
                )
            elif cs is not None:
                g_eff = self._compute_constraint_offset(dirichlet_values, verts_arr)
                u_sol, info, st_new, cst_new = self._solve_nonlinear_constrained_core(
                    cfg,
                    p,
                    bp,
                    qp,
                    cp,
                    u0_in,
                    ext_load,
                    f_b,
                    g_eff,
                    st_old,
                    cst_old,
                    verts_arr,
                )
            else:
                g_full = _resolve_g_full()
                u_sol, info, st_new, cst_new = self._solve_nonlinear_standard_core(
                    cfg,
                    p,
                    bp,
                    qp,
                    cp,
                    u0_in,
                    ext_load,
                    f_b,
                    g_full,
                    mask_eff,
                    st_old,
                    cst_old,
                    verts_arr,
                )

        if recover_interior and self.space.has_condensed_interior:
            u_interior: jax.Array | tuple[jax.Array, ...] | None = recover_condensed_interior_dofs(
                self.space,
                self.physics,
                u_sol,
                p,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                state=st_old,
                vertices=verts_arr,
            )
        else:
            u_interior = None

        return Solution(
            u_flat=u_sol,
            space=self.space,
            physics=self.physics,
            params=p,
            residual_norm=jnp.asarray(info.residual_norm, dtype=jnp.float64),
            solver_info=info,
            state=st_new,
            basis_params=bp,
            quad_params=qp,
            u_interior=u_interior,
            contrib_params=cp,
            contrib_states=cst_new,
            vertices=verts_arr,
        )

    # ------------------------------------------------------------------
    # Eager JIT wrapper caches (used ONLY when NOT inside a JAX trace)
    # ------------------------------------------------------------------

    def _get_solve_jit(
        self,
        cfg: SolverConfig,
        *,
        has_x0: bool,
        use_default_quad: bool,
        reuse_operator: bool,
        has_dyn_inputs: bool = False,
    ) -> Callable[..., Solution]:
        lin_zero_dir = bool(
            self.effective_is_linear
            and (not self._has_nonzero_dirichlet)
            and (not has_dyn_inputs)
        )
        key = (
            "solve_core",
            cfg,
            has_x0,
            use_default_quad,
            reuse_operator,
            lin_zero_dir,
            has_dyn_inputs,
        )
        fn = self._jit_cache.get(key)
        if fn is not None:
            return fn

        # Pre-populate static topology caches outside JIT so the compiled function
        # closes over concrete SparsityPattern / ConstraintReductionPlan / AMGSymbolicHierarchy.
        if cfg.operator == "csr":
            _ = self.sparsity_pattern
            cs = self._constraint_system
            if cs is not None:
                _ = self._get_constraint_reduction_plan()
            if (cs is None or cs.n_reduced > 0) and (
                cfg.preconditioner == "amg"
                or (cfg.preconditioner == "auto" and reuse_operator and self.effective_is_linear)
            ):
                _ = self._get_amg_hierarchy(constrained=(cs is not None))

        @jax.jit
        def _jitted(
            p,
            bp,
            qp,
            cp,
            st_in,
            cst_in,
            x0_arr,
            scale_arr,
            verts,
            dir_vals,
            neu_vals,
            base_ext,
            base_fb,
            base_neu,
            base_g,
            base_mask,
        ) -> Solution:
            u0_eff = x0_arr if has_x0 else None
            return self._solve_core(
                cfg,
                p,
                bp,
                qp,
                cp,
                st_in,
                cst_in,
                u0_eff,
                scale_arr,
                verts,
                dir_vals,
                neu_vals,
                use_default_quad=use_default_quad,
                reuse_operator=reuse_operator,
                traced_choice=False,
                recover_interior=True,
                base_external_load=base_ext,
                base_interior_body_load=base_fb,
                base_neumann_load=base_neu,
                base_dirichlet_values=base_g,
                base_dirichlet_mask=base_mask,
            )

        self._jit_cache[key] = _jitted
        return _jitted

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
        """Eager ``reuse_operator=True`` fast path caching assembled CSR & preconditioner."""
        lin_cfg = cfg.to_linear_config()
        sym = self.effective_is_symmetric
        ext_load, f_b = self._compute_loads(
            qp, load_scale=scale_arr, use_default_quad=use_default_quad
        )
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
                        contrib_params=cp,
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

                rhs_base = (
                    ext_load
                    - assemble_internal_residual(
                        self.space,
                        self.physics,
                        cs.g,
                        p,
                        basis_params=bp,
                        quad_params=qp,
                        interior_body_load=f_b,
                        contributions=self.contributions,
                        contrib_params=cp,
                    )
                    if self.space.has_condensed_interior
                    else ext_load - K_raw.matvec(cs.g)
                )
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
                    contrib_params=cp,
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

            if self.space.has_condensed_interior:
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
            elif self._dirichlet.n_constrained > 0:
                rhs_free = ext_load - K_raw.matvec(g_full)
            else:
                rhs_free = ext_load
            b_lift = jnp.where(mask, 0.0, rhs_free)

            solve_key = ("csr_solve_only", method, prec_name, lin_cfg, has_x0)
            solve_only = self._jit_cache.get(solve_key)
            if solve_only is None:
                @jax.jit
                def solve_only(K_in, b_in, prec_in, g_in, m_in, x0_in):
                    x0_l = jnp.where(m_in, 0.0, x0_in - g_in) if has_x0 else None
                    if method == "direct":
                        du, inf = solve_direct(K_in, b_in, symmetric=sym)
                    else:
                        du, inf = _solve_csr_with_prec(
                            K_in, b_in, prec_in, method, prec_name, lin_cfg, x0=x0_l
                        )
                    return jnp.where(m_in, g_in, du), inf

                self._jit_cache[solve_key] = solve_only
            u_sol, info = solve_only(K_bc, b_lift, prec, g_full, mask, x0_arr)

        if self.space.has_condensed_interior:
            u_interior: jax.Array | tuple[jax.Array, ...] | None = recover_condensed_interior_dofs(
                self.space,
                self.physics,
                u_sol,
                p,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                state=None,
            )
        else:
            u_interior = None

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
            u_interior=u_interior,
            contrib_params=cp,
            contrib_states=tuple(None for _ in self.contributions),
            vertices=None,
        )

    # ------------------------------------------------------------------
    # Public solve(), solve_load_steps(), differentiable_solve/step()
    # ------------------------------------------------------------------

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
        """Solve the boundary value problem on GPU and return a :class:`Solution` PyTree.

        Directly traceable under top-level ``jax.jit``, ``jax.grad``, ``jax.jacfwd``,
        ``jax.vmap``, and ``jax.lax.scan`` without host side effects or cache mutations.
        """
        cfg = SolverConfig() if solver is None else solver
        use_default_params = params is None
        use_default_basis = basis_params is None
        use_default_quad = quad_params is None
        use_default_contrib = contrib_params is None
        p = self.physics.default_params() if use_default_params else params
        bp = self._resolve_basis_params(basis_params)
        qp = None if use_default_quad else quad_params
        cp = self._resolve_contrib_params(contrib_params)
        cst_in = self._resolve_contrib_states(contrib_states)
        scale_arr = jnp.asarray(load_scale, dtype=jnp.float64)

        in_trace = _is_traced(
            p,
            bp,
            qp,
            cp,
            state,
            cst_in,
            u0,
            scale_arr,
            vertices,
            dirichlet_values,
            neumann_values,
        )

        if not in_trace:
            self._sync_contrib_cache()
            self._validate_learned_inputs_eager(
                validate_basis=validate_basis,
                validate_quadrature=validate_quadrature,
                use_default_basis=use_default_basis,
                use_default_quad=use_default_quad,
                bp=bp,
                qp=qp,
            )

        # Resolve initial guess via explicit u0 or learned/surrogate initializer.
        u0_eff = u0
        init_obj = initializer if initializer is not None else self.initializer
        if u0_eff is None and init_obj is not None:
            u0_eff = self._eval_initializer(init_obj, p, scale_arr, state)

        if in_trace:
            return self._solve_core(
                cfg,
                p,
                bp,
                qp,
                cp,
                state,
                cst_in,
                u0_eff,
                scale_arr,
                vertices,
                dirichlet_values,
                neumann_values,
                use_default_quad=use_default_quad,
                reuse_operator=reuse_operator,
                traced_choice=True,
                recover_interior=True,
            )

        can_cache_op = (
            reuse_operator
            and cfg.operator == "csr"
            and self.effective_is_linear
            and not self.effective_is_stateful
            and use_default_params
            and use_default_basis
            and use_default_quad
            and use_default_contrib
            and vertices is None
            and dirichlet_values is None
            and neumann_values is None
        )
        if can_cache_op:
            return self._solve_linear_cached_operator_eager(
                cfg,
                p,
                bp,
                qp,
                cp,
                u0_eff,
                scale_arr,
                use_default_quad=use_default_quad,
            )

        verts_arg = None if vertices is None else jnp.asarray(vertices, dtype=jnp.float64)
        dir_arg = dirichlet_values
        if _contains_callable(dir_arg):
            dir_arg = self._compute_dirichlet_values(dir_arg, verts_arg)
        neu_arg = neumann_values
        if _contains_callable(neu_arg):
            neu_arg = assemble_external_load(
                self.space,
                neumann_bcs=self.neumann_bcs,
                vertices=verts_arg,
                neumann_values=neu_arg,
            )

        has_x0 = u0_eff is not None
        has_dyn_inputs = (verts_arg is not None) or (dir_arg is not None) or (neu_arg is not None)
        x0_arr = jnp.asarray(u0_eff, dtype=jnp.float64) if has_x0 else self._empty_x0
        jitted = self._get_solve_jit(
            cfg,
            has_x0=has_x0,
            use_default_quad=use_default_quad,
            reuse_operator=reuse_operator,
            has_dyn_inputs=has_dyn_inputs,
        )
        return jitted(
            p,
            bp,
            qp,
            cp,
            state,
            cst_in,
            x0_arr,
            scale_arr,
            verts_arg,
            dir_arg,
            neu_arg,
            self._external_load,
            self._interior_body_load,
            self._neumann_load,
            self._dirichlet.full_values,
            self._dirichlet.constrained_mask,
        )

    def _solve_load_steps_scan_core(
        self,
        cfg: SolverConfig,
        scales: jax.Array,
        p: Any,
        bp: Any,
        qp: Any,
        cp: tuple[Any, ...],
        st_init: Any,
        cst_init: tuple[Any, ...],
        u0_arg: jax.Array | None,
        vertices: jax.Array | None,
        dirichlet_values: Any,
        neumann_values: Any,
        *,
        has_u0: bool,
        explicit_initializer: Any,
        use_default_quad: bool,
        traced_choice: bool,
        base_external_load: jax.Array | None = None,
        base_interior_body_load: jax.Array | tuple[jax.Array, ...] | None = None,
        base_neumann_load: jax.Array | None = None,
        base_dirichlet_values: jax.Array | None = None,
        base_dirichlet_mask: jax.Array | None = None,
    ) -> LoadStepSolutions:
        n_steps = int(scales.shape[0])
        verts_arr = None if vertices is None else jnp.asarray(vertices, dtype=jnp.float64)
        mask_eff = (
            self._dirichlet.constrained_mask
            if base_dirichlet_mask is None
            else base_dirichlet_mask
        )
        if n_steps == 0:
            return LoadStepSolutions(
                u_flats=jnp.zeros((0, self.space.n_dofs), dtype=jnp.float64),
                space=self.space,
                physics=self.physics,
                params=p,
                residual_norms=jnp.zeros((0,), dtype=jnp.float64),
                solver_info=None,
                states=None,
                basis_params=bp,
                quad_params=qp,
                u_interiors=None,
                contrib_params=cp,
                contrib_states=tuple(None for _ in self.contributions),
                vertices=verts_arr,
                n_steps=0,
            )

        # Preserve exact step-0 self.initializer semantics (evaluated once before scan).
        if has_u0:
            assert u0_arg is not None
            u0_step0 = jnp.asarray(u0_arg, dtype=jnp.float64)
        elif explicit_initializer is None and self.initializer is not None:
            u0_step0 = self._eval_initializer(self.initializer, p, scales[0], st_init)
        elif self._constraint_system is None:
            # Initialize constrained DOFs to g_full and free DOFs to 0 so lifted x0_lift == 0.
            g_init = (
                base_dirichlet_values
                if (
                    dirichlet_values is None
                    and base_dirichlet_values is not None
                    and (
                        verts_arr is None
                        or not any(callable(bc.value) for bc in self.dirichlet_bcs)
                    )
                )
                else self._compute_dirichlet_values(dirichlet_values, verts_arr)
            )
            u0_step0 = jnp.where(mask_eff, g_init, 0.0)
        else:
            u0_step0 = self.space.zeros()

        init_carry = (u0_step0, st_init, cst_init)

        def _step_body(carry: tuple[jax.Array, Any, tuple[Any, ...]], step_data: tuple[jax.Array, jax.Array]):
            cur_u, cur_st, cur_cst = carry
            step_idx, scale_k = step_data
            if explicit_initializer is not None:
                u0_pred = self._eval_initializer(explicit_initializer, p, scale_k, cur_st)
                if has_u0:
                    step_u0 = jax.lax.cond(
                        step_idx == 0,
                        lambda _: cur_u,
                        lambda _: u0_pred,
                        operand=None,
                    )
                else:
                    step_u0 = u0_pred
            else:
                step_u0 = cur_u

            sol_k = self._solve_core(
                cfg,
                p,
                bp,
                qp,
                cp,
                cur_st,
                cur_cst,
                step_u0,
                scale_k,
                verts_arr,
                dirichlet_values,
                neumann_values,
                use_default_quad=use_default_quad,
                reuse_operator=False,
                traced_choice=traced_choice,
                recover_interior=True,
                base_external_load=base_external_load,
                base_interior_body_load=base_interior_body_load,
                base_neumann_load=base_neumann_load,
                base_dirichlet_values=base_dirichlet_values,
                base_dirichlet_mask=base_dirichlet_mask,
            )
            next_carry = (sol_k.u_flat, sol_k.state, sol_k.contrib_states)
            step_out = (
                sol_k.u_flat,
                sol_k.residual_norm,
                sol_k.solver_info,
                sol_k.state,
                sol_k.u_interior,
                sol_k.contrib_states,
            )
            return next_carry, step_out

        step_indices = jnp.arange(n_steps, dtype=jnp.int32)
        _, stacked = jax.lax.scan(_step_body, init_carry, (step_indices, scales))
        u_flats, residual_norms, solver_info, states, u_interiors, contrib_states_s = stacked

        return LoadStepSolutions(
            u_flats=u_flats,
            space=self.space,
            physics=self.physics,
            params=p,
            residual_norms=residual_norms,
            solver_info=solver_info,
            states=states,
            basis_params=bp,
            quad_params=qp,
            u_interiors=u_interiors,
            contrib_params=cp,
            contrib_states=contrib_states_s,
            vertices=verts_arr,
            n_steps=n_steps,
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
        """Execute sequential load-continuation steps in a single JIT-compiled ``jax.lax.scan``."""
        cfg = SolverConfig() if solver is None else solver
        scales = jnp.asarray(load_scales, dtype=jnp.float64)
        if scales.ndim != 1:
            raise ValueError(
                f"load_scales must be a 1-D sequence/array, got shape {scales.shape}."
            )

        use_default_params = params is None
        use_default_basis = basis_params is None
        use_default_quad = quad_params is None
        p = self.physics.default_params() if use_default_params else params
        bp = self._resolve_basis_params(basis_params)
        qp = None if use_default_quad else quad_params
        cp = self._resolve_contrib_params(contrib_params)
        st_init = self.init_state() if (self.physics.is_stateful and state is None) else state
        cst_init = self._resolve_contrib_states(contrib_states)
        has_u0 = u0 is not None

        in_trace = _is_traced(
            scales,
            p,
            bp,
            qp,
            cp,
            st_init,
            cst_init,
            u0,
            vertices,
            dirichlet_values,
            neumann_values,
        )

        if not in_trace:
            self._sync_contrib_cache()
            self._validate_learned_inputs_eager(
                validate_basis=True,
                validate_quadrature=True,
                use_default_basis=use_default_basis,
                use_default_quad=use_default_quad,
                bp=bp,
                qp=qp,
            )

        if in_trace:
            return self._solve_load_steps_scan_core(
                cfg,
                scales,
                p,
                bp,
                qp,
                cp,
                st_init,
                cst_init,
                u0,
                vertices,
                dirichlet_values,
                neumann_values,
                has_u0=has_u0,
                explicit_initializer=initializer,
                use_default_quad=use_default_quad,
                traced_choice=True,
            )

        verts_arg = None if vertices is None else jnp.asarray(vertices, dtype=jnp.float64)
        dir_arg = dirichlet_values
        if _contains_callable(dir_arg):
            dir_arg = self._compute_dirichlet_values(dir_arg, verts_arg)
        neu_arg = neumann_values
        if _contains_callable(neu_arg):
            neu_arg = assemble_external_load(
                self.space,
                neumann_bcs=self.neumann_bcs,
                vertices=verts_arg,
                neumann_values=neu_arg,
            )
        u0_arr = jnp.asarray(u0, dtype=jnp.float64) if has_u0 else self._empty_x0

        # Pre-populate static topology outside JIT.
        if cfg.operator == "csr":
            _ = self.sparsity_pattern
            cs = self._constraint_system
            if cs is not None:
                _ = self._get_constraint_reduction_plan()
            if cfg.preconditioner == "amg" and (cs is None or cs.n_reduced > 0):
                _ = self._get_amg_hierarchy(constrained=(cs is not None))

        if initializer is None:
            has_dyn_inputs = (
                (verts_arg is not None) or (dir_arg is not None) or (neu_arg is not None)
            )
            scan_key = ("load_steps_scan", cfg, has_u0, use_default_quad, has_dyn_inputs)
            scan_jit = self._jit_cache.get(scan_key)
            if scan_jit is None:
                @jax.jit
                def scan_jit(
                    scales_in,
                    p_in,
                    bp_in,
                    qp_in,
                    cp_in,
                    st_in,
                    cst_in,
                    u0_in,
                    verts_in,
                    dir_in,
                    neu_in,
                    base_ext,
                    base_fb,
                    base_neu,
                    base_g,
                    base_mask,
                ) -> LoadStepSolutions:
                    return self._solve_load_steps_scan_core(
                        cfg,
                        scales_in,
                        p_in,
                        bp_in,
                        qp_in,
                        cp_in,
                        st_in,
                        cst_in,
                        u0_in if has_u0 else None,
                        verts_in,
                        dir_in,
                        neu_in,
                        has_u0=has_u0,
                        explicit_initializer=None,
                        use_default_quad=use_default_quad,
                        traced_choice=True,
                        base_external_load=base_ext,
                        base_interior_body_load=base_fb,
                        base_neumann_load=base_neu,
                        base_dirichlet_values=base_g,
                        base_dirichlet_mask=base_mask,
                    )

                self._jit_cache[scan_key] = scan_jit
            return scan_jit(
                scales,
                p,
                bp,
                qp,
                cp,
                st_init,
                cst_init,
                u0_arr,
                verts_arg,
                dir_arg,
                neu_arg,
                self._external_load,
                self._interior_body_load,
                self._neumann_load,
                self._dirichlet.full_values,
                self._dirichlet.constrained_mask,
            )

        @jax.jit
        def _scan_with_init(
            scales_in,
            p_in,
            bp_in,
            qp_in,
            cp_in,
            st_in,
            cst_in,
            u0_in,
            verts_in,
            dir_in,
            neu_in,
        ) -> LoadStepSolutions:
            return self._solve_load_steps_scan_core(
                cfg,
                scales_in,
                p_in,
                bp_in,
                qp_in,
                cp_in,
                st_in,
                cst_in,
                u0_in if has_u0 else None,
                verts_in,
                dir_in,
                neu_in,
                has_u0=has_u0,
                explicit_initializer=initializer,
                use_default_quad=use_default_quad,
                traced_choice=True,
            )

        return _scan_with_init(
            scales, p, bp, qp, cp, st_init, cst_init, u0_arr, verts_arg, dir_arg, neu_arg
        )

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
        load_scale: float | jax.Array = 1.0,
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
        cs = self._constraint_system
        use_picard = (cfg.nonlinear_method == "picard") or (
            cfg.nonlinear_method == "auto" and self.space.has_solution_dependent_basis
        )
        if not (self.effective_is_linear and not self.effective_is_stateful) and use_picard and cs is not None:
            raise NotImplementedError(
                "Picard lagged-basis solves with PeriodicBC / MultiPointConstraint "
                "are not yet supported; use standard Dirichlet/Neumann BCs."
            )

        if cfg.operator == "csr":
            _ = self.sparsity_pattern
            if cs is not None:
                _ = self._get_constraint_reduction_plan()
            if cfg.preconditioner == "amg" and (cs is None or cs.n_reduced > 0):
                _ = self._get_amg_hierarchy(constrained=(cs is not None))

        fixed_phys = self.physics.default_params() if params is None else params
        fixed_basis = self._resolve_basis_params(basis_params)
        fixed_quad = quad_params
        fixed_contribs = self._resolve_contrib_params(contrib_params)
        dynamic_quad = (wrt in ("quadrature", "all")) or (quad_params is not None)
        st_init = self.init_state() if (self.physics.is_stateful and state is None) else state
        cst_init = self._resolve_contrib_states(contrib_states)
        scale_arr = jnp.asarray(load_scale, dtype=jnp.float64)

        @jax.jit
        def _diff_solve(arg: Any) -> jax.Array:
            p_in, bp_in, qp_in, cp_in = self._unpack_diff_arg(
                wrt, arg, fixed_phys, fixed_basis, fixed_quad, fixed_contribs
            )
            sol = self._solve_core(
                cfg,
                p_in,
                bp_in,
                qp_in,
                cp_in,
                st_init,
                cst_init,
                None,
                scale_arr,
                None,
                None,
                None,
                use_default_quad=(not dynamic_quad or qp_in is None),
                reuse_operator=False,
                traced_choice=True,
                recover_interior=False,
            )
            return sol.u_flat

        return _diff_solve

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
        cs = self._constraint_system
        use_picard = (cfg.nonlinear_method == "picard") or (
            cfg.nonlinear_method == "auto" and self.space.has_solution_dependent_basis
        )
        if use_picard and cs is not None:
            raise NotImplementedError(
                "Picard lagged-basis solves with PeriodicBC / MultiPointConstraint "
                "are not yet supported; use standard Dirichlet/Neumann BCs."
            )
        if cfg.operator == "csr":
            _ = self.sparsity_pattern
            if cs is not None:
                _ = self._get_constraint_reduction_plan()
            if cfg.preconditioner == "amg" and (cs is None or cs.n_reduced > 0):
                _ = self._get_amg_hierarchy(constrained=(cs is not None))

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
            sol = self._solve_core(
                cfg,
                p_in,
                bp_in,
                qp_in,
                cp_in,
                st_in,
                cst_in,
                u0,
                scale_arr,
                None,
                None,
                None,
                use_default_quad=(not dynamic_quad or qp_in is None),
                reuse_operator=False,
                traced_choice=True,
                recover_interior=False,
            )
            if has_contribs:
                return sol.u_flat, (sol.state, sol.contrib_states)
            return sol.u_flat, sol.state

        return _step
