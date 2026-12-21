"""Distributed multi-physics Problem, solver configuration, solution PyTrees, and post-processing."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence as ABCSequence
import copy
from dataclasses import dataclass
import inspect
import math
from pathlib import Path
from typing import Any, Callable, Literal, Sequence, overload

import jax
import jax.numpy as jnp
import numpy as np
from jetsci.distributed import (
    Communicator,
    DistributedAssemblyPlan,
    DistributedCSRMatrix,
    DistributedLinearSolverConfig,
    DistributedPETScConfig,
    DistributedPartition,
    assemble_distributed_csr,
    build_distributed_jax_preconditioner,
    distributed_newton_solve,
    distributed_norm,
    distributed_picard_solve,
    gather_distributed_vector,
    halo_exchange_forward,
    halo_exchange_reverse_add,
    mark_replicated,
    mpi_allgather,
    mpi_allreduce,
    solve_distributed_cg,
    solve_distributed_linear,
    solve_distributed_petsc_linear,
    solve_distributed_petsc_snes,
)
from jetsci.jax_linear import LinearSolveInfo, LinearSolverConfig
from jetsci.jax_newton_raph import (
    NonlinearSolveInfo,
    NonlinearSolverConfig,
    PicardSolverConfig,
)

from ..fem.assembly import ElementContribution
from ..fem.bcs import DirichletBC, MultiPointConstraint, NeumannBC, PeriodicBC
from ..fem.space import ElementBatch, FunctionSpace
from ..mesh.io import write_vtu
from ..mesh.mesh import CellBlock, Mesh
from ..ml.initializers import MLSolverInitializer, MockMLSolverInitializer
from ..physics.base import DerivedQuantitySpec, PhysicsModel
from ..physics.heterogeneous import HeterogeneousPhysics
from ..physics.regions import RegionPhysics
from ..problem import (
    Problem,
    Solution,
    SolverConfig,
    _UNSET,
    _call_evaluate_element_derived,
    _constraints_equal,
    _contains_callable,
    _resolve_batch_pytree,
    _resolve_batch_state,
    _scale_interior_load,
    _slice_pytree,
)
from ..reference.basis import validate_learned_basis
from ..reference.elements import CellType
from ..reference.learned_quadrature import validate_learned_quadrature
from .assembly import (
    CompiledDistributedDirichletBC,
    CompiledDistributedNeumannBC,
    DistributedConstraintPlan,
    SubdomainElementKernelPhysics,
    SubdomainHeterogeneousPhysics,
    SubdomainRegionPhysics,
    _normalize_subdomain_contrib_args,
    adapt_contributions_for_subdomain,
    adapt_physics_for_subdomain,
    adapt_subdomain_params,
    assemble_distributed_diag_and_nodal_blocks,
    assemble_distributed_element_stiffness_blocks,
    assemble_distributed_external_load,
    assemble_distributed_interior_body_load,
    assemble_distributed_internal_residual,
    assemble_distributed_residual,
    assemble_distributed_tangent_csr,
    build_subdomain_csr_plan,
    collect_contribution_extra_halo_vertices,
    compile_distributed_dirichlet_bcs,
    compile_distributed_dirichlet_values_jax,
    compile_distributed_neumann_bcs,
    init_subdomain_physics_state,
    make_distributed_matrix_free_operator,
    recover_distributed_condensed_interior_dofs,
    resolve_subdomain_vertices,
    unwrap_subdomain_batch_pytree,
    update_subdomain_quadrature_state,
)
from .partition import (
    DomainDecomposition,
    PartitionMethod,
    SubdomainMesh,
    _allgather_pyobj,
    decompose_mesh,
    negotiate_subdomain_mesh,
)
from .space import DistributedFunctionSpace


def _in_jax_trace() -> bool:
    """Return ``True`` inside any active JAX transform trace (including un-JITted ``BatchTrace`` / ``JVPTrace``)."""
    if isinstance(jnp.zeros((), dtype=jnp.float32), jax.core.Tracer):
        return True
    jcore = getattr(jax, "_src", None)
    jcore = getattr(jcore, "core", None) if jcore is not None else None
    if jcore is not None:
        trace_ctx = getattr(jcore, "trace_ctx", None)
        if trace_ctx is not None and hasattr(trace_ctx, "is_top_level"):
            if not trace_ctx.is_top_level():
                return True
        tls = getattr(jcore, "thread_local_state", None)
        if tls is not None:
            ts = getattr(tls, "trace_state", None)
            tstack = getattr(ts, "trace_stack", None) if ts is not None else None
            if tstack is not None and hasattr(tstack, "is_top_level"):
                if not tstack.is_top_level():
                    return True
    return False


def _has_tracer_in_obj(obj: Any) -> bool:
    if obj is None or isinstance(obj, (jax.Array, np.ndarray, int, float, bool, str, bytes)):
        return isinstance(obj, jax.core.Tracer)
    if isinstance(obj, jax.core.Tracer):
        return True
    if isinstance(obj, Mapping):
        return any(_has_tracer_in_obj(v) for v in obj.values())
    if isinstance(obj, (tuple, list)):
        return any(_has_tracer_in_obj(v) for v in obj)
    for leaf in jax.tree_util.tree_leaves(obj):
        if isinstance(leaf, jax.core.Tracer):
            return True
    return False


def _is_traced(*objs: Any) -> bool:
    """Return ``True`` if ambiently tracing or any leaf in ``objs`` is a JAX ``Tracer``."""
    if _in_jax_trace():
        return True
    return any(_has_tracer_in_obj(obj) for obj in objs)


def _iter_leaves_unsorted(tree: Any) -> Iterator[Any]:
    """Yield PyTree leaves without requiring ``Mapping`` keys to implement ``__lt__``."""
    if tree is None:
        return
    if isinstance(tree, (jax.Array, jax.core.Tracer, np.ndarray, np.generic, int, float, bool, str, bytes)):
        yield tree
        return
    if isinstance(tree, Mapping):
        for v in tree.values():
            yield from _iter_leaves_unsorted(v)
        return
    if isinstance(tree, (tuple, list)) and type(tree) in (tuple, list):
        for v in tree:
            yield from _iter_leaves_unsorted(v)
        return
    for leaf in jax.tree_util.tree_leaves(tree):
        yield leaf


def _make_hlo_zero_fence(vec: jax.Array, dtype: Any) -> jax.Array:
    """Return runtime ``0.0`` with an XLA-unfoldable HLO data dependency on ``vec``."""
    v_sg = jax.lax.stop_gradient(jnp.asarray(vec))
    sq = jnp.sum(v_sg * v_sg)
    cond = sq != jnp.asarray(-1.0, dtype=sq.dtype)
    return jnp.where(cond, jnp.asarray(0.0, dtype=dtype), jnp.asarray(1.0, dtype=dtype))


@jax.custom_jvp
def _ad_zero_touch_scalar(x: jax.Array) -> jax.Array:
    """Return literal ``0.0`` in primal evaluation while propagating AD tangents/cotangents."""
    del x
    return jnp.zeros((), dtype=jnp.float64)


@_ad_zero_touch_scalar.defjvp
def _ad_zero_touch_scalar_jvp(
    primals: tuple[jax.Array], tangents: tuple[jax.Array]
) -> tuple[jax.Array, jax.Array]:
    del primals
    (x_dot,) = tangents
    z_p = jnp.zeros((), dtype=jnp.float64)
    z_t = jnp.asarray(0.0, dtype=jnp.float64) * jnp.sum(x_dot.astype(jnp.float64))
    return z_p, z_t


def _zero_inexact_tree_touch(tree: Any) -> jax.Array:
    """Return a runtime-zero ``float64`` scalar carrying AD tracers from all inexact leaves of ``tree``."""
    acc = jnp.zeros((), dtype=jnp.float64)
    for leaf in _iter_leaves_unsorted(tree):
        if isinstance(leaf, jax.core.Tracer) and jnp.issubdtype(
            leaf.dtype, jnp.inexact
        ):
            acc = acc + _ad_zero_touch_scalar(leaf)
    return acc


def _attach_zero_touch_to_leaf(lf: Any, z_touch: jax.Array) -> Any:
    if isinstance(lf, (jax.Array, jax.core.Tracer)):
        if jnp.issubdtype(lf.dtype, jnp.inexact):
            return lf + z_touch.astype(lf.dtype)
        return lf
    if isinstance(lf, (float, np.floating)):
        return jnp.asarray(lf, dtype=jnp.float64) + z_touch
    if isinstance(lf, np.ndarray) and np.issubdtype(lf.dtype, np.inexact):
        return jnp.asarray(lf) + z_touch.astype(lf.dtype)
    return lf


def _attach_zero_touch_to_tree(tree: Any, z_touch: jax.Array) -> Any:
    """Attach scalar ``z_touch`` (numerically ``0.0``) to all inexact array/float leaves of ``tree``."""
    if tree is None:
        return None
    if isinstance(tree, Mapping) and type(tree) is dict:
        return {k: _attach_zero_touch_to_tree(v, z_touch) for k, v in tree.items()}
    if type(tree) is tuple:
        return tuple(_attach_zero_touch_to_tree(v, z_touch) for v in tree)
    if type(tree) is list:
        return [_attach_zero_touch_to_tree(v, z_touch) for v in tree]
    return jax.tree_util.tree_map(
        lambda lf: _attach_zero_touch_to_leaf(lf, z_touch),
        tree,
    )


def _zero_dist_linear_info(method: str = "cg", prec: str = "none") -> LinearSolveInfo:
    return LinearSolveInfo(
        iterations=jnp.asarray(0, dtype=jnp.int32),
        residual_norm=jnp.asarray(0.0, dtype=jnp.float64),
        relative_residual=jnp.asarray(0.0, dtype=jnp.float64),
        converged=jnp.asarray(True, dtype=jnp.bool_),
        method=method,
        preconditioner=prec,
    )


def _zero_dist_nonlinear_info() -> NonlinearSolveInfo:
    return NonlinearSolveInfo(
        iterations=jnp.asarray(0, dtype=jnp.int32),
        residual_norm=jnp.asarray(0.0, dtype=jnp.float64),
        relative_residual=jnp.asarray(0.0, dtype=jnp.float64),
        converged=jnp.asarray(True, dtype=jnp.bool_),
        total_linear_iterations=jnp.asarray(0, dtype=jnp.int32),
    )


class _StaticDistRef:
    """Identity-hashed static PyTree metadata wrapper for distributed solution containers."""

    __slots__ = ("space", "physics", "orig_physics", "global_problem")

    def __init__(
        self,
        space: DistributedFunctionSpace,
        physics: PhysicsModel,
        orig_physics: PhysicsModel | None = None,
        global_problem: Problem | None = None,
    ) -> None:
        self.space = space
        self.physics = physics
        self.orig_physics = physics if orig_physics is None else orig_physics
        self.global_problem = global_problem

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _StaticDistRef)
            and self.space is other.space
            and self.physics is other.physics
            and self.orig_physics is other.orig_physics
            and self.global_problem is other.global_problem
        )

    def __hash__(self) -> int:
        return hash(
            (
                id(self.space),
                id(self.physics),
                id(self.orig_physics),
                id(self.global_problem),
            )
        )


def _infer_derived_shape_dtype(
    sub_physics: PhysicsModel,
    name: str,
    params: Any,
    *,
    n_nodes_per_cell: int = 2,
) -> tuple[tuple[int, ...], Any]:
    """Infer ``(val_shape, dtype)`` of derived quantity ``name`` via zero-FLOP ``jax.eval_shape``."""
    u_comp = int(sub_physics.n_components)
    dim = int(sub_physics.dim)
    p_eff = sub_physics.default_params() if params is None else params
    st_sd = (
        jax.eval_shape(lambda: sub_physics.init_state(1, 1))
        if sub_physics.is_stateful
        else None
    )

    if sub_physics.uses_element_kernel and (
        type(sub_physics).evaluate_element_derived
        is not PhysicsModel.evaluate_element_derived
    ):
        specs = sub_physics.derived_quantities()
        if specs and name not in specs:
            raise KeyError(
                f"Unknown derived quantity {name!r} for {type(sub_physics).__name__}. "
                f"Available: {tuple(specs.keys())}."
            )
        u_e_sd = jax.ShapeDtypeStruct((1, n_nodes_per_cell, u_comp), jnp.float64)
        x_e_sd = jax.ShapeDtypeStruct((1, n_nodes_per_cell, dim), jnp.float64)
        out_sd = jax.eval_shape(
            lambda ue, xe, p_, s_: _call_evaluate_element_derived(
                sub_physics, name, ue, xe, p_, s_, 1
            ),
            u_e_sd,
            x_e_sd,
            p_eff,
            st_sd,
        )
        return tuple(int(s) for s in out_sd.shape[2:]), out_sd.dtype

    specs = sub_physics.derived_quantities()
    if name not in specs:
        raise KeyError(
            f"Unknown derived quantity {name!r} for {type(sub_physics).__name__}. "
            f"Available: {tuple(specs.keys())}."
        )
    spec = specs[name]
    u_q_sd = jax.ShapeDtypeStruct((1, 1, u_comp), jnp.float64)
    gu_q_sd = jax.ShapeDtypeStruct((1, 1, u_comp, dim), jnp.float64)
    x_q_sd = jax.ShapeDtypeStruct((1, 1, dim), jnp.float64)
    out_sd = jax.eval_shape(
        lambda uq, guq, xq, p_, s_: spec.evaluate(uq, guq, xq, p_, s_),
        u_q_sd,
        gu_q_sd,
        x_q_sd,
        p_eff,
        st_sd,
    )
    return tuple(int(s) for s in out_sd.shape[2:]), out_sd.dtype


# ---------------------------------------------------------------------------
# 1. DistributedSolverConfig
# ---------------------------------------------------------------------------


_PETSC_PC_MAP: dict[str, str] = {
    "auto": "jacobi",
    "none": "none",
    "jacobi": "jacobi",
    "block_jacobi": "bjacobi",
    "subdomain_jacobi": "bjacobi",
    "additive_schwarz": "asm",
    "ras": "asm",
}


@dataclass(frozen=True)
class DistributedSolverConfig(SolverConfig):
    """Unified configuration for distributed GPU JAX and PETSc linear/nonlinear solves."""

    method: Any = "auto"
    preconditioner: Any = "auto"
    backend: Literal["jax", "petsc"] = "jax"
    dd_preconditioner: str | None = None
    petsc_ksp_type: str | None = None
    petsc_pc_type: str | None = None
    petsc_mat_type: str = "aijcusparse"
    petsc_module: Any = None

    def __post_init__(self) -> None:
        if self.backend not in ("jax", "petsc"):
            raise ValueError(
                f"DistributedSolverConfig.backend must be 'jax' or 'petsc', got {self.backend!r}."
            )
        m_low = str(self.method).strip().lower()
        if m_low in ("direct", "spsolve", "spsolve_cupy", "lu", "lu_cupy", "pypardiso"):
            raise NotImplementedError(
                f"Single-process direct linear solver method={self.method!r} is not supported "
                "in distributed mode; use 'auto', 'cg', 'gmres', or 'bicgstab'."
            )
        if self.backend == "jax" and m_low not in ("auto", "cg", "gmres", "bicgstab"):
            raise ValueError(
                f"Unsupported distributed JAX linear solver method={self.method!r}; "
                "expected 'auto', 'cg', 'gmres', or 'bicgstab'."
            )
        nl_low = str(self.nonlinear_method).strip().lower()
        if nl_low not in ("auto", "newton", "picard"):
            raise NotImplementedError(
                f"Nonlinear solver nonlinear_method={self.nonlinear_method!r} is not supported "
                "in distributed mode; expected 'auto', 'newton', or 'picard'."
            )
        if self.backend == "petsc" and nl_low == "picard":
            raise NotImplementedError(
                "DistributedSolverConfig(backend='petsc', nonlinear_method='picard') is not "
                "supported; use nonlinear_method='newton' or backend='jax'."
            )

    @property
    def effective_preconditioner(self) -> str:
        if self.dd_preconditioner is not None:
            return str(self.dd_preconditioner)
        return str(self.preconditioner)

    def to_distributed_linear_config(self) -> DistributedLinearSolverConfig:
        return DistributedLinearSolverConfig(
            method=self.method,
            preconditioner=self.effective_preconditioner,  # type: ignore[arg-type]
            rtol=self.rtol,
            atol=self.atol,
            max_iter=self.max_iter,
            gmres_restart=self.gmres_restart,
        )

    def _safe_inner_linear_config(self, *, symmetric: bool) -> LinearSolverConfig:
        m_low = str(self.method).strip().lower()
        safe_m = ("cg" if symmetric else "gmres") if m_low in ("auto", "bicgstab") else m_low
        if safe_m not in ("cg", "gmres", "direct", "auto"):
            safe_m = "cg" if symmetric else "gmres"
        return LinearSolverConfig(
            method=safe_m,  # type: ignore[arg-type]
            preconditioner="jacobi",
            operator=self.operator,
            rtol=self.rtol,
            atol=self.atol,
            max_iter=self.max_iter,
            gmres_restart=self.gmres_restart,
        )

    def to_distributed_nonlinear_config(self, *, symmetric: bool = True) -> NonlinearSolverConfig:
        return NonlinearSolverConfig(
            max_iter=self.nonlinear_max_iter,
            rtol=self.nonlinear_rtol,
            atol=self.nonlinear_atol,
            line_search=self.line_search,
            line_search_c=self.line_search_c,
            line_search_max_steps=self.line_search_max_steps,
            linear=self._safe_inner_linear_config(symmetric=symmetric),
        )

    def to_distributed_picard_config(self, *, symmetric: bool = False) -> PicardSolverConfig:
        return PicardSolverConfig(
            max_iter=self.nonlinear_max_iter,
            rtol=self.nonlinear_rtol,
            atol=self.nonlinear_atol,
            relaxation=self.picard_relaxation,
            backtracking=self.picard_backtracking,
            backtracking_max_steps=self.picard_backtracking_max_steps,
            linear=self._safe_inner_linear_config(symmetric=symmetric),
        )

    def to_petsc_config(self, *, symmetric: bool = True) -> DistributedPETScConfig:
        if self.petsc_ksp_type is not None:
            ksp_t = self.petsc_ksp_type
        else:
            m_low = str(self.method).strip().lower()
            if m_low == "auto":
                ksp_t = "cg" if symmetric else "gmres"
            elif m_low == "bicgstab":
                ksp_t = "bcgs"
            else:
                ksp_t = m_low

        if self.petsc_pc_type is not None:
            pc_t = self.petsc_pc_type
        else:
            p_raw = self.effective_preconditioner.strip().lower()
            pc_t = _PETSC_PC_MAP.get(p_raw, p_raw)

        return DistributedPETScConfig(
            ksp_type=ksp_t,
            pc_type=pc_t,
            mat_type=self.petsc_mat_type,
            rtol=self.rtol,
            atol=self.atol,
            max_iter=self.max_iter,
            nonlinear_max_iter=self.nonlinear_max_iter,
            nonlinear_rtol=self.nonlinear_rtol,
            nonlinear_atol=self.nonlinear_atol,
        )


def _coerce_distributed_solver_config(
    solver: SolverConfig | DistributedSolverConfig | None,
) -> DistributedSolverConfig:
    if solver is None:
        return DistributedSolverConfig()
    if isinstance(solver, DistributedSolverConfig):
        return solver
    if isinstance(solver, SolverConfig):
        return DistributedSolverConfig(
            method=solver.method,
            preconditioner=solver.preconditioner,
            operator=solver.operator,
            rtol=solver.rtol,
            atol=solver.atol,
            max_iter=solver.max_iter,
            gmres_restart=solver.gmres_restart,
            nonlinear_max_iter=solver.nonlinear_max_iter,
            nonlinear_rtol=solver.nonlinear_rtol,
            nonlinear_atol=solver.nonlinear_atol,
            line_search=solver.line_search,
            line_search_c=solver.line_search_c,
            line_search_max_steps=solver.line_search_max_steps,
            nonlinear_method=solver.nonlinear_method,
            picard_relaxation=solver.picard_relaxation,
            picard_backtracking=solver.picard_backtracking,
            picard_backtracking_max_steps=solver.picard_backtracking_max_steps,
        )
    raise TypeError(
        f"Expected DistributedSolverConfig or SolverConfig, got {type(solver).__name__}."
    )


# ---------------------------------------------------------------------------
# 2. DistributedFieldOutput
# ---------------------------------------------------------------------------


@jax.tree_util.register_pytree_node_class
class DistributedFieldOutput:
    """Distributed quadrature-point derived field with exact cross-rank nodal $L^2$ projection."""

    def __init__(
        self,
        name: str,
        space: DistributedFunctionSpace,
        block_values: Sequence[jax.Array],
        block_coords: Sequence[jax.Array],
        block_JxW: Sequence[jax.Array],
        *,
        val_shape: tuple[int, ...] | None = None,
        block_element_indices: Sequence[np.ndarray | None] | None = None,
    ) -> None:
        b_vals = tuple(block_values)
        b_coords = tuple(block_coords)
        b_jxw = tuple(block_JxW)
        n_batches = len(space.batches)
        if not (len(b_vals) == len(b_coords) == len(b_jxw) == n_batches):
            raise ValueError(
                f"Expected {n_batches} blocks matching space.batches, got "
                f"({len(b_vals)}, {len(b_coords)}, {len(b_jxw)})."
            )

        if val_shape is None:
            if not b_vals:
                raise ValueError(
                    "val_shape must be specified when DistributedFunctionSpace has 0 local batches."
                )
            val_shapes = {tuple(int(s) for s in bv.shape[2:]) for bv in b_vals}
            if len(val_shapes) != 1:
                raise ValueError(
                    f"Inconsistent block value shapes in DistributedFieldOutput: {val_shapes}."
                )
            v_shape = next(iter(val_shapes))
        else:
            v_shape = tuple(int(s) for s in val_shape)

        b_elem_idx: tuple[np.ndarray, ...] | None = None
        if block_element_indices is not None:
            b_elem_idx = tuple(
                np.empty((0,), dtype=np.int32)
                if arr is None
                else np.asarray(arr, dtype=np.int32).ravel()
                for arr in block_element_indices
            )

        self._name = str(name)
        self._space = space
        self._block_values = b_vals
        self._block_coords = b_coords
        self._block_JxW = b_jxw
        self._val_shape = v_shape
        self._block_element_indices = b_elem_idx

    def tree_flatten(self):
        children = (self._block_values, self._block_coords, self._block_JxW)
        aux = (self._name, self._space, self._val_shape, self._block_element_indices)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux_data, children) -> DistributedFieldOutput:
        name, space, v_shape, b_elem_idx = aux_data
        b_vals, b_coords, b_jxw = children
        return cls(
            name=name,
            space=space,
            block_values=b_vals,
            block_coords=b_coords,
            block_JxW=b_jxw,
            val_shape=v_shape,
            block_element_indices=b_elem_idx,
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def space(self) -> DistributedFunctionSpace:
        return self._space

    @property
    def val_shape(self) -> tuple[int, ...]:
        return self._val_shape

    @property
    def block_values(self) -> tuple[jax.Array, ...]:
        return self._block_values

    @property
    def block_coords(self) -> tuple[jax.Array, ...]:
        return self._block_coords

    @property
    def block_JxW(self) -> tuple[jax.Array, ...]:
        return self._block_JxW

    @property
    def block_element_indices(self) -> tuple[np.ndarray, ...] | None:
        return self._block_element_indices

    @property
    def cell_values(self) -> jax.Array:
        """Rank-local volume-weighted element average of shape ``(E_local, *val_shape)``."""
        if not self._block_values:
            return jnp.empty((0,) + self._val_shape, dtype=jnp.float64)
        extra = (1,) * len(self._val_shape)
        parts: list[jax.Array] = []
        for bv, bjxw in zip(self._block_values, self._block_JxW):
            n_elem, n_quad = bjxw.shape
            if n_elem == 0:
                parts.append(jnp.empty((0,) + self._val_shape, dtype=jnp.float64))
                continue
            w = bjxw.reshape((n_elem, n_quad) + extra)
            num = jnp.sum(bv * w, axis=1)
            vol = jnp.sum(bjxw, axis=1).reshape((n_elem,) + extra)
            parts.append(num / vol)
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)

    def _project_owned_and_local_flat(
        self,
        method: Literal["lumped_l2", "consistent_l2"] = "lumped_l2",
    ) -> tuple[jax.Array, jax.Array]:
        """Compute ``(owned_flat (V_own, K), local_flat (V_loc, K))`` across ``comm``."""
        if method not in ("lumped_l2", "consistent_l2"):
            raise ValueError(
                f"Unknown nodal projection method {method!r}; expected 'lumped_l2' or 'consistent_l2'."
            )
        ls = self._space.local_space
        vpart = self._space.vertex_partition
        comm = self._space.comm
        n_v_own = vpart.n_owned
        n_v_part = vpart.n_owned + vpart.n_halo
        n_v_loc = ls.n_nodes
        n_alg_v = n_v_part - n_v_loc
        k_comp = math.prod(self._val_shape) if self._val_shape else 1
        is_subset = self._block_element_indices is not None

        #Synchronize lumped-mass positivity across ranks (e.g. if a rank has 0 elements or mixed shapes)
        use_lumped = method == "lumped_l2" and all(
            bool(f) for f in _allgather_pyobj(comm, ls.has_positive_lumped_mass or ls.n_elements == 0)
        )

        rhs_loc = jnp.zeros((n_v_loc, k_comp), dtype=jnp.float64)
        m_loc = jnp.zeros((n_v_loc,), dtype=jnp.float64)
        M_e_specs: list[tuple[jax.Array, jax.Array]] = []

        for b_idx, (batch, bv, bjxw) in enumerate(
            zip(ls.batches, self._block_values, self._block_JxW)
        ):
            n_el_b = int(bjxw.shape[0])
            if n_el_b == 0:
                continue
            q_flat = bv.reshape(n_el_b, int(bjxw.shape[1]), k_comp)
            if is_subset:
                assert self._block_element_indices is not None
                loc_np = self._block_element_indices[b_idx]
                with jax.ensure_compile_time_eval():
                    loc_j = jnp.asarray(loc_np, dtype=jnp.int32)
                cells_b = batch.cells[loc_j]
                phi_b = (
                    batch.geometry.phi
                    if batch.geometry.phi.ndim == 2
                    else batch.geometry.phi[loc_j]
                )
            else:
                cells_b = batch.cells
                phi_b = batch.geometry.phi

            if phi_b.ndim == 2:
                rhs_e = jnp.einsum("qn,eqk,eq->enk", phi_b, q_flat, bjxw)
                m_e = jnp.einsum("qn,eq->en", phi_b, bjxw)
            else:
                rhs_e = jnp.einsum("eqn,eqk,eq->enk", phi_b, q_flat, bjxw)
                m_e = jnp.einsum("eqn,eq->en", phi_b, bjxw)

            rhs_loc = rhs_loc.at[cells_b].add(rhs_e)
            if use_lumped:
                m_loc = m_loc.at[cells_b].add(m_e)
            else:
                M_e_b = (
                    jnp.einsum("qn,qm,eq->enm", phi_b, phi_b, bjxw)
                    if phi_b.ndim == 2
                    else jnp.einsum("eqn,eqm,eq->enm", phi_b, phi_b, bjxw)
                )
                m_loc = m_loc.at[cells_b].add(jnp.diagonal(M_e_b, axis1=1, axis2=2))
                M_e_specs.append((M_e_b, cells_b))

        if n_alg_v > 0:
            rhs_part = jnp.concatenate(
                [rhs_loc, jnp.zeros((n_alg_v, k_comp), dtype=jnp.float64)], axis=0
            )
            m_part = jnp.concatenate(
                [m_loc, jnp.zeros((n_alg_v,), dtype=jnp.float64)], axis=0
            )
        else:
            rhs_part = rhs_loc
            m_part = m_loc

        m_own = m_part[:n_v_own] + halo_exchange_reverse_add(
            m_part[n_v_own:], vpart.halo_plan, comm
        )
        rhs_cols_own = [
            rhs_part[:n_v_own, j]
            + halo_exchange_reverse_add(rhs_part[n_v_own:, j], vpart.halo_plan, comm)
            for j in range(k_comp)
        ]
        rhs_own = jnp.stack(rhs_cols_own, axis=-1) if n_v_own > 0 else jnp.zeros((0, k_comp), dtype=jnp.float64)

        if use_lumped:
            active_own = m_own != 0.0
            m_safe = jnp.where(active_own, m_own, 1.0)
            vals_own = rhs_own / m_safe[:, None] if n_v_own > 0 else rhs_own
            if is_subset and n_v_own > 0:
                vals_own = jnp.where(active_own[:, None], vals_own, jnp.nan)
        else:
            unused_own = m_own <= 0.0
            unused_halo = halo_exchange_forward(
                unused_own.astype(jnp.int32), vpart.halo_plan, comm
            ).astype(jnp.bool_)
            unused_loc = jnp.concatenate([unused_own, unused_halo], axis=0)[:n_v_loc]
            diag_safe = jnp.where(unused_own, 1.0, m_own)
            prec = build_distributed_jax_preconditioner(
                "jacobi", None, vpart, comm, diag=jax.lax.stop_gradient(diag_safe)
            )

            def _mass_mv(v_own: jax.Array) -> jax.Array:
                v_halo = halo_exchange_forward(v_own, vpart.halo_plan, comm)
                v_loc = jnp.where(
                    unused_loc, 0.0, jnp.concatenate([v_own, v_halo], axis=0)[:n_v_loc]
                )
                y_loc = jnp.zeros((n_v_loc,), dtype=v_own.dtype)
                for M_e_b, cells_b in M_e_specs:
                    y_loc = y_loc.at[cells_b].add(
                        jnp.einsum("enm,em->en", M_e_b, v_loc[cells_b])
                    )
                y_part = (
                    jnp.concatenate([y_loc, jnp.zeros((n_alg_v,), dtype=v_own.dtype)], axis=0)
                    if n_alg_v > 0
                    else y_loc
                )
                y_own = y_part[:n_v_own] + halo_exchange_reverse_add(
                    y_part[n_v_own:], vpart.halo_plan, comm
                )
                return jnp.where(unused_own, v_own, y_own)

            solved_cols: list[jax.Array] = []
            for j in range(k_comp):
                b_col = jnp.where(unused_own, 0.0, rhs_own[:, j]) if n_v_own > 0 else jnp.zeros((0,), dtype=jnp.float64)
                x_col, _ = solve_distributed_cg(
                    _mass_mv,
                    b_col,
                    comm,
                    M=prec,
                    rtol=1e-13,
                    atol=1e-15,
                    max_iter=500,
                    preconditioner_name="jacobi",
                )
                if is_subset and n_v_own > 0:
                    x_col = jnp.where(unused_own, jnp.nan, x_col)
                solved_cols.append(x_col)
            vals_own = (
                jnp.stack(solved_cols, axis=-1)
                if n_v_own > 0
                else jnp.zeros((0, k_comp), dtype=jnp.float64)
            )

        halo_cols = [
            halo_exchange_forward(vals_own[:, j], vpart.halo_plan, comm)
            for j in range(k_comp)
        ]
        vals_halo = (
            jnp.stack(halo_cols, axis=-1)
            if vpart.n_halo > 0
            else jnp.zeros((0, k_comp), dtype=jnp.float64)
        )
        vals_loc = jnp.concatenate([vals_own, vals_halo], axis=0)[:n_v_loc]
        return vals_own, vals_loc

    def project_nodal_values(
        self,
        method: Literal["lumped_l2", "consistent_l2"] = "lumped_l2",
        *,
        include_halo: bool = False,
    ) -> jax.Array:
        """Compute globally consistent nodal projection on owned (or local+halo) vertices."""
        vals_own, vals_loc = self._project_owned_and_local_flat(method=method)
        if include_halo:
            return vals_loc.reshape((self._space.local_space.n_nodes,) + self._val_shape)
        return vals_own.reshape((self._space.subdomain.n_owned_vertices,) + self._val_shape)

    @property
    def nodal_values(self) -> jax.Array:
        """Owned-vertex nodal $L^2$ projection of shape ``(n_owned_vertices, *val_shape)``."""
        return self.project_nodal_values(method="lumped_l2", include_halo=False)

    @property
    def local_nodal_values(self) -> jax.Array:
        """Subdomain-local nodal $L^2$ projection of shape ``(V_local, *val_shape)``."""
        return self.project_nodal_values(method="lumped_l2", include_halo=True)

    def gather(
        self,
        method: Literal["lumped_l2", "consistent_l2"] = "lumped_l2",
    ) -> jax.Array:
        """Allgather nodal $L^2$ projection into canonical global vertex order ``(V_global, *val_shape)``."""
        vals_own, _ = self._project_owned_and_local_flat(method=method)
        vpart = self._space.vertex_partition
        comm = self._space.comm
        k_comp = vals_own.shape[1]
        cols_glob = [
            gather_distributed_vector(vals_own[:, j], vpart, comm)
            for j in range(k_comp)
        ]
        stacked = jnp.stack(cols_glob, axis=-1)
        return stacked.reshape((self._space.subdomain.n_global_vertices,) + self._val_shape)

    def l2_error(self, exact_fn: Callable[[jax.Array], Any]) -> float | jax.Array:
        """Compute exact collective quadrature $L^2(\\Omega)$ error against ``exact_fn(x)``."""
        loc_sq = jnp.asarray(0.0, dtype=jnp.float64)
        for bv, bc, bjxw in zip(self._block_values, self._block_coords, self._block_JxW):
            n_elem, n_quad, dim = bc.shape
            if n_elem == 0:
                continue
            x_flat = bc.reshape(n_elem * n_quad, dim)
            exact = jnp.asarray(exact_fn(x_flat), dtype=jnp.float64)
            if self._val_shape == () and exact.shape == (n_elem * n_quad, 1):
                exact = exact[:, 0]
            elif self._val_shape == (1,) and exact.shape == (n_elem * n_quad,):
                exact = exact[:, None]
            exact = exact.reshape(bv.shape)
            diff = bv - exact
            sq = (
                diff * diff
                if diff.ndim == 2
                else jnp.sum(diff * diff, axis=tuple(range(2, diff.ndim)))
            )
            loc_sq = loc_sq + jnp.sum(sq * bjxw)
        glob_sq = mpi_allreduce(loc_sq, self._space.comm, "sum")
        res = jnp.sqrt(jnp.maximum(glob_sq, 0.0))
        return res if _in_jax_trace() else float(res)

    def l2_norm(self) -> float | jax.Array:
        """Compute exact collective quadrature $L^2(\\Omega)$ norm."""
        loc_sq = jnp.asarray(0.0, dtype=jnp.float64)
        for bv, bjxw in zip(self._block_values, self._block_JxW):
            if bv.shape[0] == 0:
                continue
            sq = (
                bv * bv
                if bv.ndim == 2
                else jnp.sum(bv * bv, axis=tuple(range(2, bv.ndim)))
            )
            loc_sq = loc_sq + jnp.sum(sq * bjxw)
        glob_sq = mpi_allreduce(loc_sq, self._space.comm, "sum")
        res = jnp.sqrt(jnp.maximum(glob_sq, 0.0))
        return res if _in_jax_trace() else float(res)


# ---------------------------------------------------------------------------
# 3. DistributedSolution & DistributedLoadStepSolutions
# ---------------------------------------------------------------------------


def _reconstruct_global_mesh_and_space(
    space: DistributedFunctionSpace,
    local_vertices: jax.Array | None,
) -> tuple[Mesh, FunctionSpace, jax.Array | None]:
    """Reconstruct global :class:`Mesh` and :class:`FunctionSpace` across ``space.comm``."""
    sub = space.subdomain
    comm = space.comm
    ls = space.local_space
    dim = space.dim

    verts_loc = resolve_subdomain_vertices(local_vertices, space)
    verts_loc_np = (
        np.asarray(sub.mesh.vertices, dtype=np.float64)
        if verts_loc is None
        else np.asarray(verts_loc, dtype=np.float64)
    )
    owned_vids = sub.owned_global_vertex_ids
    owned_xyz = verts_loc_np[: sub.n_owned_vertices]

    local_block_packets: list[tuple[Any, ...]] = []
    for loc_i, (gb_idx, cb, batch, gb_cids) in enumerate(
        zip(
            sub.active_global_block_indices,
            sub.mesh.cell_blocks,
            space.base_batches,
            sub.global_block_cell_ids,
        )
    ):
        g_cells_b = sub.global_vertex_ids[cb.cells].astype(np.int32)
        tags_b = None if cb.cell_tags is None else np.asarray(cb.cell_tags, dtype=np.int32)
        q_spec = (
            batch.learned_quadrature
            if batch.learned_quadrature is not None
            else batch.quadrature
        )
        cf_b = (
            None
            if batch.cell_features is None
            else np.asarray(batch.cell_features, dtype=np.float64)
        )
        local_block_packets.append(
            (
                int(gb_idx),
                cb.cell_type,
                int(cb.degree),
                gb_cids.astype(np.int32),
                g_cells_b,
                tags_b,
                batch.element,
                q_spec,
                batch.trial_basis,
                batch.test_basis,
                bool(batch.condense_interior),
                cf_b,
            )
        )

    gathered = _allgather_pyobj(
        comm,
        (
            owned_vids,
            owned_xyz,
            local_block_packets,
            dict(sub.mesh.region_names),
        ),
    )

    g_verts_np = np.zeros((sub.n_global_vertices, dim), dtype=np.float64)
    merged_regions: dict[str, int] = {}
    per_gb_chunks: list[list[tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]]] = [
        [] for _ in range(sub.n_global_blocks)
    ]
    per_gb_meta: dict[int, tuple[Any, ...]] = {}

    for ov_r, ox_r, b_pkts_r, reg_r in gathered:
        if ov_r.size > 0:
            g_verts_np[ov_r] = ox_r
        merged_regions.update(reg_r)
        for (
            gb_idx,
            ct_b,
            deg_b,
            gb_cids_r,
            g_cells_r,
            tags_r,
            elem_b,
            q_b,
            tb_b,
            vb_b,
            cond_b,
            cf_r,
        ) in b_pkts_r:
            per_gb_chunks[gb_idx].append((gb_cids_r, g_cells_r, tags_r, cf_r))
            if gb_idx not in per_gb_meta or gb_cids_r.size > 0:
                per_gb_meta[gb_idx] = (ct_b, deg_b, elem_b, q_b, tb_b, vb_b, cond_b)

    g_cblocks: list[CellBlock] = []
    elem_map: dict[tuple[CellType, int], Any] = {}
    quad_map: dict[tuple[CellType, int], Any] = {}
    tb_map: dict[tuple[CellType, int], Any] = {}
    vb_map: dict[tuple[CellType, int], Any] = {}
    condense_any = False
    has_cf = False
    cf_blocks: list[np.ndarray] = []

    for gb_idx in range(sub.n_global_blocks):
        if gb_idx not in per_gb_meta:
            continue
        ct_b, deg_b, elem_b, q_b, tb_b, vb_b, cond_b = per_gb_meta[gb_idx]
        condense_any = condense_any or cond_b
        chunks = per_gb_chunks[gb_idx]
        n_b_tot = sum(int(c[0].shape[0]) for c in chunks)
        n_npc = int(elem_b.n_nodes)
        cells_glob = np.empty((n_b_tot, n_npc), dtype=np.int32)
        any_tags = any(c[2] is not None for c in chunks)
        tags_glob = np.zeros((n_b_tot,), dtype=np.int32) if any_tags else None
        any_cf_b = any(c[3] is not None for c in chunks)
        if any_cf_b:
            has_cf = True
            f_dim = next(int(c[3].shape[1]) for c in chunks if c[3] is not None)
            cf_glob_b = np.zeros((n_b_tot, f_dim), dtype=np.float64)
        else:
            cf_glob_b = np.zeros((n_b_tot, 0), dtype=np.float64)

        for gb_cids_r, g_cells_r, tags_r, cf_r in chunks:
            if gb_cids_r.size == 0:
                continue
            cells_glob[gb_cids_r] = g_cells_r
            if tags_glob is not None and tags_r is not None:
                tags_glob[gb_cids_r] = tags_r
            if any_cf_b and cf_r is not None:
                cf_glob_b[gb_cids_r] = cf_r

        g_cblocks.append(
            CellBlock(
                cell_type=ct_b,
                degree=deg_b,
                cells=cells_glob,
                cell_tags=tags_glob,
            )
        )
        cf_blocks.append(cf_glob_b)
        key_pair = (ct_b, deg_b)
        elem_map[key_pair] = elem_b
        quad_map[key_pair] = q_b
        if tb_b is not None:
            tb_map[key_pair] = tb_b
        if vb_b is not None:
            vb_map[key_pair] = vb_b

    g_mesh = Mesh.from_blocks(
        vertices=g_verts_np,
        cell_blocks=g_cblocks,
        region_names=merged_regions or None,
    )
    g_cf_arr = np.vstack(cf_blocks) if has_cf and cf_blocks else None

    if len(g_cblocks) == 1:
        only_key = (g_cblocks[0].cell_type, g_cblocks[0].degree)
        elem_arg: Any = elem_map[only_key]
        quad_arg: Any = quad_map[only_key]
        tb_arg: Any = tb_map.get(only_key)
        vb_arg: Any = vb_map.get(only_key)
    else:
        elem_arg = elem_map
        quad_arg = quad_map
        tb_arg = tb_map if tb_map else None
        vb_arg = vb_map if vb_map else None

    dyn_g_verts = (
        jnp.asarray(g_verts_np, dtype=jnp.float64)
        if local_vertices is not None
        else None
    )
    if space.is_xfem:
        g_xfem_cached = getattr(space, "_global_xfem_space", None)
        if g_xfem_cached is not None and local_vertices is None:
            return g_xfem_cached.mesh, g_xfem_cached, None  # type: ignore[return-value]
        from ..xfem.enrichment import CustomEnrichment, RidgeEnrichment
        from ..xfem.space import XFEMSpace

        g_enrs = []
        for e_i, enr_loc in enumerate(ls.enrichments):  # type: ignore[attr-defined]
            enr_g = copy.copy(enr_loc)
            enr_g._source_enrichment_id = getattr(
                enr_loc, "_source_enrichment_id", id(enr_loc)
            )
            if isinstance(enr_g, RidgeEnrichment):
                enr_g._cut_corner_mask = None
                enr_g._active_elem_mask = None
                enr_g._hex_split_map = {}
            elif isinstance(enr_g, CustomEnrichment):
                if enr_g.is_cell_local:
                    act_e = [
                        int(rec.element_id)
                        for rec in space.global_enrichment_records
                        if int(rec.enrichment_index) == e_i and int(rec.element_id) >= 0
                    ]
                    enr_g.elements = np.asarray(act_e, dtype=np.int32)
                elif enr_g.node_selector is not None and not callable(enr_g.node_selector):
                    act_v = [
                        int(rec.node_id)
                        for rec in space.global_enrichment_records
                        if int(rec.enrichment_index) == e_i and int(rec.node_id) >= 0
                    ]
                    enr_g.node_selector = np.asarray(act_v, dtype=np.int32)
                    enr_g.elements = None
                elif enr_g.elements is not None:
                    act_v = [
                        int(rec.node_id)
                        for rec in space.global_enrichment_records
                        if int(rec.enrichment_index) == e_i and int(rec.node_id) >= 0
                    ]
                    enr_g.node_selector = np.asarray(act_v, dtype=np.int32)
                    enr_g.elements = None
            g_enrs.append(enr_g)

        ls_list = ls.level_sets  # type: ignore[attr-defined]
        g_xfem = XFEMSpace(
            g_mesh,
            n_components=space.n_components,
            enrichments=g_enrs,
            level_set=ls_list[0] if len(ls_list) == 1 else (ls_list[0] if ls_list else None),
            n_subrefinements=ls.n_subrefinements,  # type: ignore[attr-defined]
            snap_tol=ls._snap_tol,  # type: ignore[attr-defined]
            enforce_hanging_constraints=space.enforce_hanging_constraints,
            hierarchy=space.hierarchy,
        )
        return g_mesh, g_xfem, dyn_g_verts  # type: ignore[return-value]

    g_space = FunctionSpace(
        g_mesh,
        n_components=space.n_components,
        element=elem_arg,
        quadrature=quad_arg,
        trial_basis=tb_arg,
        test_basis=vb_arg,
        condense_interior=condense_any if tb_arg is not None else True,
        cell_features=g_cf_arr,
        validate_basis=False,
        validate_quadrature=False,
        hessian_tol=ls.hessian_tol,
        enforce_hanging_constraints=space.enforce_hanging_constraints,
        hierarchy=space.hierarchy,
    )
    return g_mesh, g_space, dyn_g_verts


def _unwrap_global_physics_for_mesh(
    adapted_physics: PhysicsModel,
    orig_physics: PhysicsModel,
    g_mesh: Mesh,
    g_space: FunctionSpace,
) -> PhysicsModel:
    if type(adapted_physics).__name__ == "BimaterialPhysics":
        from ..xfem.interface import BimaterialPhysics

        orig_neg = getattr(orig_physics, "physics_neg", adapted_physics.physics_neg)  # type: ignore[attr-defined]
        orig_pos = getattr(orig_physics, "physics_pos", adapted_physics.physics_pos)  # type: ignore[attr-defined]
        return BimaterialPhysics(
            _unwrap_global_physics_for_mesh(
                adapted_physics.physics_neg, orig_neg, g_mesh, g_space  # type: ignore[attr-defined]
            ),
            _unwrap_global_physics_for_mesh(
                adapted_physics.physics_pos, orig_pos, g_mesh, g_space  # type: ignore[attr-defined]
            ),
            adapted_physics.level_set,  # type: ignore[attr-defined]
        )
    if isinstance(adapted_physics, SubdomainElementKernelPhysics):
        return adapted_physics.base_physics
    if isinstance(adapted_physics, SubdomainRegionPhysics):
        reg_dict: dict[str | int, PhysicsModel] = {}
        for rb in adapted_physics.blocks:
            sub_p = (
                rb.physics.base_physics
                if isinstance(rb.physics, SubdomainElementKernelPhysics)
                else rb.physics
            )
            reg_dict[rb.key] = sub_p
        return RegionPhysics(g_mesh, reg_dict)
    if isinstance(adapted_physics, SubdomainHeterogeneousPhysics):
        if isinstance(orig_physics, HeterogeneousPhysics) and (
            orig_physics.space is None
            or orig_physics.space.n_elements == g_space.n_elements
        ):
            return orig_physics
        return adapted_physics.base_physics
    return orig_physics


def _gather_cell_tree_by_ids(
    comm: Communicator,
    local_tree: Any,
    local_cids: np.ndarray,
    n_total_cells: int,
) -> Any:
    host_tree = jax.tree_util.tree_map(np.asarray, local_tree)
    packets = _allgather_pyobj(comm, (local_cids.astype(np.int32), host_tree))
    nonempty = [(cids, tr) for cids, tr in packets if cids.size > 0]
    if not nonempty:
        return local_tree
    _, sample_tree = nonempty[0]
    flat_sample, treedef = jax.tree_util.tree_flatten(sample_tree)
    all_flats = [jax.tree_util.tree_flatten(tr)[0] for _, tr in nonempty]
    out_leaves: list[jax.Array] = []
    for k, s_leaf in enumerate(flat_sample):
        out_np = np.zeros((n_total_cells, *s_leaf.shape[1:]), dtype=s_leaf.dtype)
        for r_idx, (cids_r, _) in enumerate(nonempty):
            out_np[cids_r] = all_flats[r_idx][k]
        out_leaves.append(jnp.asarray(out_np))
    return jax.tree_util.tree_unflatten(treedef, out_leaves)


def _reconstruct_global_state_and_interior(
    space: DistributedFunctionSpace,
    adapted_physics: PhysicsModel,
    g_space: FunctionSpace,
    g_physics: PhysicsModel,
    state: Any,
    u_interior: Any,
) -> tuple[Any, Any]:
    sub = space.subdomain
    comm = space.comm

    # Reconstruct u_interior
    if u_interior is None:
        g_u_int: Any = None
    elif not g_space.is_mixed:
        u_int_loc = (
            u_interior[0] if isinstance(u_interior, (tuple, list)) else u_interior
        )
        g_u_int = (
            None
            if u_int_loc is None
            else _gather_cell_tree_by_ids(
                comm, u_int_loc, sub.global_cell_ids, g_space.n_elements
            )
        )
    else:
        loc_map = {
            gb_idx: (
                u_interior[loc_i]
                if (space.local_space.is_mixed and isinstance(u_interior, (tuple, list)))
                else u_interior
            )
            for loc_i, gb_idx in enumerate(sub.active_global_block_indices)
        }
        loc_cids_map = {
            gb_idx: sub.global_block_cell_ids[loc_i]
            for loc_i, gb_idx in enumerate(sub.active_global_block_indices)
        }
        g_int_list: list[Any] = []
        for gb_idx, g_batch in enumerate(g_space.batches):
            if not g_batch.has_condensed_interior:
                g_int_list.append(None)
                continue
            my_arr = loc_map.get(gb_idx)
            my_cids = loc_cids_map.get(gb_idx, np.empty((0,), dtype=np.int32))
            if my_arr is None:
                my_arr = jnp.zeros(
                    (0, g_batch.n_interior_bubbles, g_space.n_components),
                    dtype=jnp.float64,
                )
            g_int_list.append(
                _gather_cell_tree_by_ids(comm, my_arr, my_cids, g_batch.n_elements)
            )
        g_u_int = tuple(g_int_list)

    # Reconstruct quadrature state
    if state is None or not adapted_physics.is_stateful:
        return None, g_u_int

    if space.is_xfem:
        def _scatter_xfem_batch_state(
            tmpl_tree: Any,
            target_gcids: np.ndarray,
            all_pkts: Sequence[Sequence[tuple[np.ndarray, Any]]],
        ) -> Any:
            tmpl_leaves, tmpl_def = jax.tree_util.tree_flatten(
                tmpl_tree, is_leaf=lambda x: x is None
            )
            bufs = [
                None if lf is None else np.zeros_like(np.asarray(lf))
                for lf in tmpl_leaves
            ]
            gc_to_pos = {
                int(gc): pos for pos, gc in enumerate(target_gcids.tolist())
            }
            for r_pkts in all_pkts:
                for cids_r, st_r in r_pkts:
                    hits = [
                        (src_i, gc_to_pos[int(gc)])
                        for src_i, gc in enumerate(cids_r.tolist())
                        if int(gc) in gc_to_pos
                    ]
                    if not hits:
                        continue
                    s_idx = np.array([h[0] for h in hits], dtype=np.int32)
                    d_idx = np.array([h[1] for h in hits], dtype=np.int32)
                    src_leaves, _ = jax.tree_util.tree_flatten(
                        st_r, is_leaf=lambda x: x is None
                    )
                    for k, dst_buf in enumerate(bufs):
                        if dst_buf is None or src_leaves[k] is None:
                            continue
                        s_arr = np.asarray(src_leaves[k])[s_idx]
                        if (
                            dst_buf.ndim >= 2
                            and s_arr.ndim == dst_buf.ndim
                            and s_arr.shape[1] != dst_buf.shape[1]
                        ):
                            q_min = min(int(s_arr.shape[1]), int(dst_buf.shape[1]))
                            dst_buf[d_idx, :q_min] = s_arr[:, :q_min]
                        else:
                            dst_buf[d_idx] = s_arr
            return jax.tree_util.tree_unflatten(
                tmpl_def, [None if b is None else jnp.asarray(b) for b in bufs]
            )

        ls_xfem = space.local_space
        if isinstance(adapted_physics, SubdomainRegionPhysics) and isinstance(
            g_physics, RegionPhysics
        ):
            g_state_reg_x: dict[str | int, Any] = {}
            tags_g = (
                np.asarray(g_space.mesh.cell_tags, dtype=np.int32)
                if g_space.mesh.cell_tags is not None
                else np.empty((0,), dtype=np.int32)
            )
            for rb_loc in adapted_physics.blocks:
                rb_glob = g_physics.resolve_block(rb_loc.key)
                if not rb_loc.physics.is_stateful:
                    g_state_reg_x[rb_loc.key] = None
                    continue
                st_sub = state[rb_loc.key] if isinstance(state, Mapping) else None
                my_r_pkts: list[tuple[np.ndarray, Any]] = []
                if st_sub is not None:
                    for b_i, loc_np, _ in rb_loc.batch_slices:
                        if loc_np.size == 0:
                            continue
                        my_st_b = (
                            (st_sub.get(b_i) if isinstance(st_sub, Mapping) else None)
                            if ls_xfem.is_mixed
                            else st_sub
                        )
                        if my_st_b is None:
                            continue
                        loc_b = ls_xfem.batches[b_i]
                        gc_b = sub.global_cell_ids[
                            np.asarray(loc_b.global_cell_indices, dtype=np.int32)[loc_np]
                        ].astype(np.int32)
                        host_st = jax.tree_util.tree_map(
                            lambda x: None if x is None else np.asarray(x),
                            my_st_b,
                            is_leaf=lambda x: x is None,
                        )
                        my_r_pkts.append((gc_b, host_st))
                all_r_pkts = _allgather_pyobj(comm, my_r_pkts)
                if not g_space.is_mixed:
                    q_g0 = g_space.batches[0].n_quad_points if g_space.batches else 1
                    tmpl_r = rb_glob.physics.init_state(rb_glob.n_elements, q_g0)
                    g_state_reg_x[rb_loc.key] = _scatter_xfem_batch_state(
                        tmpl_r, rb_glob.elem_idx_np, all_r_pkts
                    )
                else:
                    b_out_x: dict[int, Any] = {}
                    for gb_idx, g_batch in enumerate(g_space.batches):
                        gc_gb = np.asarray(g_batch.global_cell_indices, dtype=np.int32)
                        gloc_np = (
                            np.flatnonzero(tags_g[gc_gb] == rb_glob.tag).astype(np.int32)
                            if tags_g.size > 0
                            else np.empty((0,), dtype=np.int32)
                        )
                        tmpl_rb = rb_glob.physics.init_state(
                            int(gloc_np.shape[0]), g_batch.n_quad_points
                        )
                        b_out_x[gb_idx] = _scatter_xfem_batch_state(
                            tmpl_rb, gc_gb[gloc_np], all_r_pkts
                        )
                    g_state_reg_x[rb_loc.key] = b_out_x
            return g_state_reg_x, g_u_int

        my_xfem_pkts: list[tuple[np.ndarray, Any]] = []
        for b_i, loc_b in enumerate(ls_xfem.batches):
            if loc_b.n_elements == 0:
                continue
            st_b = (
                state[b_i]
                if (ls_xfem.is_mixed and isinstance(state, (tuple, list)))
                else state
            )
            if st_b is None:
                continue
            gc_b = sub.global_cell_ids[
                np.asarray(loc_b.global_cell_indices, dtype=np.int32)
            ].astype(np.int32)
            host_st = jax.tree_util.tree_map(
                lambda x: None if x is None else np.asarray(x),
                st_b,
                is_leaf=lambda x: x is None,
            )
            my_xfem_pkts.append((gc_b, host_st))
        all_xfem_pkts = _allgather_pyobj(comm, my_xfem_pkts)
        g_xfem_states = [
            _scatter_xfem_batch_state(
                g_physics.init_state(g_batch.n_elements, g_batch.n_quad_points),
                np.asarray(g_batch.global_cell_indices, dtype=np.int32),
                all_xfem_pkts,
            )
            for g_batch in g_space.batches
        ]
        return (
            (g_xfem_states[0] if not g_space.is_mixed else tuple(g_xfem_states)),
            g_u_int,
        )

    if isinstance(adapted_physics, SubdomainRegionPhysics) and isinstance(
        g_physics, RegionPhysics
    ):
        g_state_reg: dict[str | int, Any] = {}
        for rb_loc in adapted_physics.blocks:
            rb_glob = g_physics.resolve_block(rb_loc.key)
            if not rb_loc.physics.is_stateful:
                g_state_reg[rb_loc.key] = None
                continue
            st_sub = state[rb_loc.key] if isinstance(state, Mapping) else None
            if not g_space.is_mixed:
                g_elem_ids = sub.global_cell_ids[rb_loc.elem_idx_np]
                pos_in_glob_rb = np.searchsorted(rb_glob.elem_idx_np, g_elem_ids).astype(
                    np.int32
                )
                g_state_reg[rb_loc.key] = _gather_cell_tree_by_ids(
                    comm, st_sub, pos_in_glob_rb, rb_glob.n_elements
                )
            else:
                b_dict_out: dict[int, Any] = {}
                loc_slice_map = {
                    b_i: loc_np for b_i, loc_np, _ in rb_loc.batch_slices
                }
                act_inv = {
                    gb_idx: loc_i
                    for loc_i, gb_idx in enumerate(sub.active_global_block_indices)
                }
                for gb_idx, gloc_np, _ in rb_glob.batch_slices:
                    g_batch = g_space.batches[gb_idx]
                    if gb_idx in act_inv and st_sub is not None:
                        loc_b = act_inv[gb_idx]
                        if space.local_space.is_mixed:
                            my_st_b = (
                                st_sub.get(loc_b) if isinstance(st_sub, Mapping) else None
                            )
                        else:
                            my_st_b = st_sub
                        if my_st_b is None:
                            my_st_b = rb_loc.physics.init_state(0, g_batch.n_quad_points)
                        my_rloc = loc_slice_map.get(loc_b, np.empty((0,), dtype=np.int32))
                        my_gbcids = sub.global_block_cell_ids[loc_b][my_rloc]
                        pos_b = np.searchsorted(gloc_np, my_gbcids).astype(np.int32)
                    else:
                        my_st_b = rb_loc.physics.init_state(0, g_batch.n_quad_points)
                        pos_b = np.empty((0,), dtype=np.int32)
                    b_dict_out[gb_idx] = _gather_cell_tree_by_ids(
                        comm, my_st_b, pos_b, int(gloc_np.shape[0])
                    )
                g_state_reg[rb_loc.key] = b_dict_out
        return g_state_reg, g_u_int

    if not g_space.is_mixed:
        st_loc_s = (
            state[0]
            if (space.local_space.is_mixed and isinstance(state, (tuple, list)))
            else state
        )
        g_st = _gather_cell_tree_by_ids(
            comm, st_loc_s, sub.global_cell_ids, g_space.n_elements
        )
        return g_st, g_u_int

    act_inv = {
        gb_idx: loc_i
        for loc_i, gb_idx in enumerate(sub.active_global_block_indices)
    }
    st_list_out: list[Any] = []
    for gb_idx, g_batch in enumerate(g_space.batches):
        if gb_idx in act_inv:
            loc_i = act_inv[gb_idx]
            st_b_my = (
                state[loc_i]
                if (space.local_space.is_mixed and isinstance(state, (tuple, list)))
                else state
            )
            cids_my = sub.global_block_cell_ids[loc_i]
        else:
            st_b_my = adapted_physics.init_state(0, g_batch.n_quad_points)
            cids_my = np.empty((0,), dtype=np.int32)
        st_list_out.append(
            _gather_cell_tree_by_ids(comm, st_b_my, cids_my, g_batch.n_elements)
        )
    return tuple(st_list_out), g_u_int


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class DistributedSolution:
    """Solved distributed finite element primary field, registered as a JAX PyTree."""

    u_owned: jax.Array
    space: DistributedFunctionSpace
    physics: PhysicsModel
    params: Any
    residual_norm: jax.Array | float
    solver_info: LinearSolveInfo | NonlinearSolveInfo
    state: Any = None
    basis_params: Any = None
    quad_params: Any = None
    u_interior: Any = None
    contrib_params: tuple[Any, ...] = ()
    contrib_states: tuple[Any, ...] = ()
    vertices: jax.Array | None = None
    orig_physics: PhysicsModel | None = None
    global_problem: Problem | None = None

    def tree_flatten(self) -> tuple[tuple[Any, ...], _StaticDistRef]:
        children = (
            self.u_owned,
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
        aux = _StaticDistRef(
            self.space,
            self.physics,
            orig_physics=self.orig_physics,
            global_problem=self.global_problem,
        )
        return children, aux

    @classmethod
    def tree_unflatten(
        cls, aux_data: _StaticDistRef, children: Sequence[Any]
    ) -> DistributedSolution:
        (
            u_owned,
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
            u_owned=u_owned,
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
            orig_physics=aux_data.orig_physics,
            global_problem=aux_data.global_problem,
        )

    @property
    def u_local(self) -> jax.Array:
        """Primary + enriched local DOF vector on ``space.local_space`` ``(n_local_dofs,)``."""
        return self.space.owned_to_local_space(self.u_owned)

    @property
    def u_local_nodes(self) -> jax.Array:
        """Primary nodal field on rank-local + halo vertices ``(V_local, U)``."""
        return self.space.local_space.primary_nodal_values(self.u_local)

    @property
    def u_owned_nodes(self) -> jax.Array:
        """Primary nodal field on owned vertices ``(n_owned_vertices, U)``."""
        n_ov = self.space.subdomain.n_owned_vertices
        u_comp = self.space.n_components
        n_dpn = self.space.n_dofs_per_node
        n_on = self.space.n_owned_nodal_dofs
        if n_ov == 0:
            return jnp.zeros((0, u_comp), dtype=self.u_owned.dtype)
        return self.u_owned[:n_on].reshape(n_ov, n_dpn, u_comp)[:, 0, :]

    @property
    def u(self) -> jax.Array:
        """Alias for :attr:`u_owned_nodes` ``(n_owned_vertices, U)``."""
        return self.u_owned_nodes

    @property
    def available_derived(self) -> tuple[str, ...]:
        src_phys = self.orig_physics if self.orig_physics is not None else self.physics
        return tuple(src_phys.derived_quantities().keys())

    def gather_u_flat(self) -> jax.Array:
        """Allgather ``u_owned`` into canonical global ``FunctionSpace`` DOF order ``(n_dofs_global,)``."""
        return self.space.gather_to_global(self.u_owned)

    def to_global_solution(
        self, global_problem: Problem | None = None
    ) -> Solution:
        """Reconstruct a single-process :class:`~femx.problem.Solution` across ``space.comm``."""
        u_glob = self.gather_u_flat()
        if global_problem is not None:
            g_space = global_problem.space
            g_phys = global_problem.physics
            g_verts = None
            if self.vertices is not None:
                _, _, g_verts = _reconstruct_global_mesh_and_space(
                    self.space, self.vertices
                )
        else:
            g_mesh, g_space, g_verts = _reconstruct_global_mesh_and_space(
                self.space, self.vertices
            )
            g_phys = _unwrap_global_physics_for_mesh(
                self.physics,
                self.orig_physics if self.orig_physics is not None else self.physics,
                g_mesh,
                g_space,
            )

        g_state, g_u_int = _reconstruct_global_state_and_interior(
            self.space,
            self.physics,
            g_space,
            g_phys,
            self.state,
            self.u_interior,
        )
        return Solution(
            u_flat=u_glob,
            space=g_space,
            physics=g_phys,
            params=self.params,
            residual_norm=self.residual_norm,
            solver_info=self.solver_info,
            state=g_state,
            basis_params=self.basis_params,
            quad_params=self.quad_params,
            u_interior=g_u_int,
            contrib_params=self.contrib_params,
            contrib_states=self.contrib_states,
            vertices=g_verts,
        )

    def _effective_local_vertices(self) -> jax.Array:
        verts_loc = resolve_subdomain_vertices(self.vertices, self.space)
        return self.space.local_space.vertices if verts_loc is None else verts_loc

    def _quadrature_primary_fields_batches(
        self,
    ) -> tuple[jax.Array, tuple[tuple[jax.Array, jax.Array, Any], ...]]:
        ls = self.space.local_space
        batches = ls.batches
        n_batches = len(batches)
        is_mixed = ls.is_mixed
        u_ls = self.u_local
        u_nodal = ls.primary_nodal_values(u_ls)
        verts_loc = resolve_subdomain_vertices(self.vertices, self.space)
        bp_unwrapped = unwrap_subdomain_batch_pytree(self.basis_params, self.space)
        qp_unwrapped = unwrap_subdomain_batch_pytree(self.quad_params, self.space)
        if hasattr(ls, "quadrature_primary_fields_batches"):
            return u_nodal, ls.quadrature_primary_fields_batches(  # type: ignore[attr-defined]
                u_ls,
                vertices=verts_loc,
                basis_params=bp_unwrapped,
                quad_params=qp_unwrapped,
            )

        out: list[tuple[jax.Array, jax.Array, Any]] = []
        for b_idx, batch in enumerate(batches):
            qp_b = _resolve_batch_pytree(
                qp_unwrapped, batch, b_idx, n_batches, is_mixed=is_mixed
            )
            geom, q_pts, _, _ = ls.evaluate_batch_geometry(
                batch, vertices=verts_loc, quad_params=qp_b
            )
            if not ls.is_petrov_galerkin:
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
                bp_unwrapped, batch, b_idx, n_batches, is_mixed=is_mixed
            )
            phi_tr, dphi_dx_tr = ls.evaluate_batch_trial_basis(
                batch,
                basis_params=bp_b,
                u_flat=u_ls,
                geom=geom,
                quad_points=q_pts,
            )
            if batch.has_condensed_interior:
                u_e_nodal = ls.extract_batch_nodal_dofs(batch, u_ls)
                u_int_b = _resolve_batch_pytree(
                    self.u_interior, batch, b_idx, n_batches, is_mixed=is_mixed
                )
                if u_int_b is not None:
                    u_e_full = jnp.concatenate([u_e_nodal, u_int_b], axis=1)
                else:
                    zeros_b = jnp.zeros(
                        (batch.n_elements, batch.n_interior_bubbles, ls.n_components),
                        dtype=jnp.float64,
                    )
                    u_e_full = jnp.concatenate([u_e_nodal, zeros_b], axis=1)
            else:
                u_e_full = ls.extract_batch_dofs(batch, u_ls)

            u_q = (
                jnp.einsum("qn,enu->equ", phi_tr, u_e_full)
                if phi_tr.ndim == 2
                else jnp.einsum("eqn,enu->equ", phi_tr, u_e_full)
            )
            grad_u_q = jnp.einsum("eqnd,enu->equd", dphi_dx_tr, u_e_full)
            out.append((u_q, grad_u_q, geom))

        return u_nodal, tuple(out)

    def _compute_derived_from_batches(
        self,
        name: str,
        u_nodal: jax.Array,
        batch_fields: tuple[tuple[jax.Array, jax.Array, Any], ...],
        *,
        region: str | int | None = None,
        fill_value: float = 0.0,
    ) -> DistributedFieldOutput:
        ls = self.space.local_space
        batches = ls.batches
        n_batches = len(batches)
        is_mixed = ls.is_mixed
        verts_eff = self._effective_local_vertices()
        default_npc = batches[0].n_nodes_per_cell if n_batches > 0 else 2
        p_loc = adapt_subdomain_params(self.physics, self.params, self.space)

        if self.physics.uses_element_kernel:
            has_elem_eval = (
                type(self.physics).evaluate_element_derived
                is not PhysicsModel.evaluate_element_derived
            )
            specs = self.physics.derived_quantities()
            if specs and name not in specs:
                raise KeyError(
                    f"Unknown derived quantity {name!r} for {type(self.physics).__name__}. "
                    f"Available: {tuple(specs.keys())}."
                )
            val_shape, val_dtype = _infer_derived_shape_dtype(
                self.physics, name, p_loc, n_nodes_per_cell=default_npc
            )
            b_vals_full: list[jax.Array] = []
            for b_idx, (batch, (u_q, grad_u_q, geom)) in enumerate(
                zip(batches, batch_fields)
            ):
                n_q = int(geom.JxW.shape[1])
                if batch.n_elements == 0:
                    b_vals_full.append(jnp.zeros((0, n_q) + val_shape, dtype=val_dtype))
                    continue
                st_b = _resolve_batch_state(self.state, b_idx, n_batches, is_mixed=is_mixed)
                if has_elem_eval:
                    u_e = u_nodal[batch.cells]
                    x_e = verts_eff[batch.cells]
                    b_vals_full.append(
                        _call_evaluate_element_derived(
                            self.physics, name, u_e, x_e, p_loc, st_b, n_q
                        )
                    )
                else:
                    b_vals_full.append(
                        specs[name].evaluate(u_q, grad_u_q, geom.x_q, p_loc, st_b)
                    )

            if region is not None:
                reg_blocks = ls.mesh.block_cells_in_region(region)
                b_vals_r = []
                b_coords_r = []
                b_jxw_r = []
                for idx_np, vals_b, (_, _, geom) in zip(
                    reg_blocks, b_vals_full, batch_fields
                ):
                    idx_j = jnp.asarray(idx_np, dtype=jnp.int32)
                    b_vals_r.append(vals_b[idx_j])
                    b_coords_r.append(geom.x_q[idx_j])
                    b_jxw_r.append(geom.JxW[idx_j])
                return DistributedFieldOutput(
                    name=name,
                    space=self.space,
                    block_values=b_vals_r,
                    block_coords=b_coords_r,
                    block_JxW=b_jxw_r,
                    val_shape=val_shape,
                    block_element_indices=reg_blocks,
                )
            return DistributedFieldOutput(
                name=name,
                space=self.space,
                block_values=b_vals_full,
                block_coords=[g.x_q for _, _, g in batch_fields],
                block_JxW=[g.JxW for _, _, g in batch_fields],
                val_shape=val_shape,
            )

        if isinstance(self.physics, RegionPhysics):
            p_map = self.physics._unpack_block_params(p_loc)
            if region is not None:
                block = self.physics.resolve_block(region)
                b_specs = block.physics.derived_quantities()
                if name not in b_specs:
                    raise KeyError(
                        f"Unknown derived quantity {name!r} for region {region!r} "
                        f"({type(block.physics).__name__}). Available: {tuple(b_specs.keys())}."
                    )
                val_shape, val_dtype = _infer_derived_shape_dtype(
                    block.physics,
                    name,
                    p_map[block.key],
                    n_nodes_per_cell=default_npc,
                )
                slice_map = {
                    b_idx: (loc_np, loc_jax) for b_idx, loc_np, loc_jax in block.batch_slices
                }
                raw_vals: list[jax.Array] = []
                b_coords_r = []
                b_jxw_r = []
                b_elem_idx: list[np.ndarray] = []
                use_ek = block.physics.uses_element_kernel and (
                    type(block.physics).evaluate_element_derived
                    is not PhysicsModel.evaluate_element_derived
                )
                for b_idx, (batch, (u_q, grad_u_q, geom)) in enumerate(
                    zip(batches, batch_fields)
                ):
                    n_quad = int(geom.JxW.shape[1])
                    if b_idx not in slice_map or slice_map[b_idx][0].size == 0:
                        empty_np = np.empty((0,), dtype=np.int32)
                        empty_j = jnp.asarray(empty_np, dtype=jnp.int32)
                        b_elem_idx.append(empty_np)
                        b_coords_r.append(geom.x_q[empty_j])
                        b_jxw_r.append(geom.JxW[empty_j])
                        raw_vals.append(jnp.zeros((0, n_quad) + val_shape, dtype=val_dtype))
                        continue
                    loc_np, loc_jax = slice_map[b_idx]
                    st_rb = self.physics._unpack_batch_block_state(
                        self.state, ls, b_idx, block, int(loc_np.shape[0]), n_quad
                    )
                    if use_ek:
                        vals_b = _call_evaluate_element_derived(
                            block.physics,
                            name,
                            u_nodal[batch.cells[loc_jax]],
                            verts_eff[batch.cells[loc_jax]],
                            p_map[block.key],
                            st_rb,
                            n_quad,
                        )
                    else:
                        vals_b = b_specs[name].evaluate(
                            u_q[loc_jax],
                            grad_u_q[loc_jax],
                            geom.x_q[loc_jax],
                            p_map[block.key],
                            st_rb,
                        )
                    raw_vals.append(vals_b)
                    b_elem_idx.append(loc_np)
                    b_coords_r.append(geom.x_q[loc_jax])
                    b_jxw_r.append(geom.JxW[loc_jax])

                return DistributedFieldOutput(
                    name=name,
                    space=self.space,
                    block_values=raw_vals,
                    block_coords=b_coords_r,
                    block_JxW=b_jxw_r,
                    val_shape=val_shape,
                    block_element_indices=b_elem_idx,
                )

            # All-regions query: infer shape across all RegionBlocks defining `name` (even if 0 local cells)
            cand_shape: tuple[int, ...] | None = None
            cand_dtype: Any = jnp.float64
            for rb_chk in self.physics.blocks:
                if name in rb_chk.physics.derived_quantities():
                    sh_c, dt_c = _infer_derived_shape_dtype(
                        rb_chk.physics,
                        name,
                        p_map[rb_chk.key],
                        n_nodes_per_cell=default_npc,
                    )
                    if cand_shape is None:
                        cand_shape = sh_c
                        cand_dtype = dt_c
                    elif sh_c != cand_shape:
                        raise ValueError(
                            f"Derived quantity {name!r} has inconsistent value shapes across regions: "
                            f"{cand_shape} vs {sh_c} (region {rb_chk.key!r})."
                        )
            if cand_shape is None:
                raise KeyError(
                    f"Unknown derived quantity {name!r} for RegionPhysics. "
                    f"Available by region: {self.physics.available_derived_by_region()}."
                )

            b_vals_out: list[jax.Array] = []
            for b_idx, (batch, (u_q, grad_u_q, geom)) in enumerate(
                zip(batches, batch_fields)
            ):
                n_quad = int(geom.JxW.shape[1])
                out_b = jnp.full(
                    (batch.n_elements, n_quad) + cand_shape, fill_value, dtype=cand_dtype
                )
                for rb, loc_np, loc_jax in self.physics.blocks_for_batch(b_idx):
                    rb_specs = rb.physics.derived_quantities()
                    if name not in rb_specs or loc_np.size == 0:
                        continue
                    st_rb = self.physics._unpack_batch_block_state(
                        self.state, ls, b_idx, rb, int(loc_np.shape[0]), n_quad
                    )
                    if rb.physics.uses_element_kernel and (
                        type(rb.physics).evaluate_element_derived
                        is not PhysicsModel.evaluate_element_derived
                    ):
                        vals_rb = _call_evaluate_element_derived(
                            rb.physics,
                            name,
                            u_nodal[batch.cells[loc_jax]],
                            verts_eff[batch.cells[loc_jax]],
                            p_map[rb.key],
                            st_rb,
                            n_quad,
                        )
                    else:
                        vals_rb = rb_specs[name].evaluate(
                            u_q[loc_jax],
                            grad_u_q[loc_jax],
                            geom.x_q[loc_jax],
                            p_map[rb.key],
                            st_rb,
                        )
                    out_b = out_b.at[loc_jax].set(vals_rb)
                b_vals_out.append(out_b)

            return DistributedFieldOutput(
                name=name,
                space=self.space,
                block_values=b_vals_out,
                block_coords=[g.x_q for _, _, g in batch_fields],
                block_JxW=[g.JxW for _, _, g in batch_fields],
                val_shape=cand_shape,
            )

        specs = self.physics.derived_quantities()
        if name not in specs:
            raise KeyError(
                f"Unknown derived quantity {name!r} for {type(self.physics).__name__}. "
                f"Available: {tuple(specs.keys())}."
            )
        val_shape, val_dtype = _infer_derived_shape_dtype(
            self.physics, name, p_loc, n_nodes_per_cell=default_npc
        )
        spec = specs[name]
        b_vals_std = [
            (
                jnp.zeros((0, int(geom.JxW.shape[1])) + val_shape, dtype=val_dtype)
                if int(geom.JxW.shape[0]) == 0
                else spec.evaluate(
                    u_q,
                    grad_u_q,
                    geom.x_q,
                    p_loc,
                    _resolve_batch_state(self.state, b_idx, n_batches, is_mixed=is_mixed),
                )
            )
            for b_idx, (u_q, grad_u_q, geom) in enumerate(batch_fields)
        ]
        if region is not None:
            reg_blocks = ls.mesh.block_cells_in_region(region)
            b_vals_r = []
            b_coords_r = []
            b_jxw_r = []
            for idx_np, vals_b, (_, _, geom) in zip(
                reg_blocks, b_vals_std, batch_fields
            ):
                idx_j = jnp.asarray(idx_np, dtype=jnp.int32)
                b_vals_r.append(vals_b[idx_j])
                b_coords_r.append(geom.x_q[idx_j])
                b_jxw_r.append(geom.JxW[idx_j])
            return DistributedFieldOutput(
                name=name,
                space=self.space,
                block_values=b_vals_r,
                block_coords=b_coords_r,
                block_JxW=b_jxw_r,
                val_shape=val_shape,
                block_element_indices=reg_blocks,
            )

        return DistributedFieldOutput(
            name=name,
            space=self.space,
            block_values=b_vals_std,
            block_coords=[g.x_q for _, _, g in batch_fields],
            block_JxW=[g.JxW for _, _, g in batch_fields],
            val_shape=val_shape,
        )

    def compute_derived(
        self,
        name: str,
        *,
        region: str | int | None = None,
        fill_value: float = 0.0,
    ) -> DistributedFieldOutput:
        """Evaluate derived quantity ``name`` on subdomain quadrature points."""
        u_nodal, batch_fields = self._quadrature_primary_fields_batches()
        return self._compute_derived_from_batches(
            name, u_nodal, batch_fields, region=region, fill_value=fill_value
        )

    def compute_all_derived(self) -> dict[str, DistributedFieldOutput]:
        """Evaluate every derived quantity registered on ``self.physics``."""
        specs = self.physics.derived_quantities()
        u_nodal, batch_fields = self._quadrature_primary_fields_batches()
        return {
            name: self._compute_derived_from_batches(name, u_nodal, batch_fields)
            for name in specs
        }

    def l2_error(self, exact_fn: Callable[[jax.Array], Any]) -> float | jax.Array:
        """Compute exact collective quadrature $L^2(\\Omega)$ error of primary field."""
        _, batch_fields = self._quadrature_primary_fields_batches()
        u_comp = self.space.n_components
        loc_sq = jnp.asarray(0.0, dtype=jnp.float64)

        for u_q, _, geom in batch_fields:
            n_elem, n_quad, dim = geom.x_q.shape
            if n_elem == 0:
                continue
            x_flat = geom.x_q.reshape(n_elem * n_quad, dim)
            exact = jnp.asarray(exact_fn(x_flat), dtype=jnp.float64)
            if u_comp == 1:
                if exact.shape in ((n_elem * n_quad,), (n_elem * n_quad, 1)):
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
            loc_sq = loc_sq + jnp.sum(jnp.sum(diff * diff, axis=-1) * geom.JxW)

        glob_sq = mpi_allreduce(loc_sq, self.space.comm, "sum")
        res = jnp.sqrt(jnp.maximum(glob_sq, 0.0))
        return res if _in_jax_trace() else float(res)

    def h1_seminorm_error(
        self, exact_grad_fn: Callable[[jax.Array], Any]
    ) -> float | jax.Array:
        """Compute exact collective quadrature $H^1(\\Omega)$ seminorm error."""
        _, batch_fields = self._quadrature_primary_fields_batches()
        u_comp = self.space.n_components
        loc_sq = jnp.asarray(0.0, dtype=jnp.float64)

        for _, grad_u_q, geom in batch_fields:
            n_elem, n_quad, dim = geom.x_q.shape
            if n_elem == 0:
                continue
            x_flat = geom.x_q.reshape(n_elem * n_quad, dim)
            exact_g = jnp.asarray(exact_grad_fn(x_flat), dtype=jnp.float64)
            if u_comp == 1:
                if exact_g.shape in (
                    (n_elem * n_quad, dim),
                    (n_elem * n_quad, 1, dim),
                ) or (dim == 1 and exact_g.shape == (n_elem * n_quad,)):
                    exact_g = exact_g.reshape(n_elem, n_quad, 1, dim)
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
            loc_sq = loc_sq + jnp.sum(jnp.sum(diff * diff, axis=(-2, -1)) * geom.JxW)

        glob_sq = mpi_allreduce(loc_sq, self.space.comm, "sum")
        res = jnp.sqrt(jnp.maximum(glob_sq, 0.0))
        return res if _in_jax_trace() else float(res)

    def export_subdomain_vtu(
        self,
        path: str | Path,
        derived: Sequence[str] = (),
        nodal_projection: Literal["lumped_l2", "consistent_l2"] = "lumped_l2",
    ) -> None:
        """Export this rank's subdomain mesh, primary field, and derived fields to VTU."""
        sub = self.space.subdomain
        base_mesh = sub.mesh
        verts_loc = resolve_subdomain_vertices(self.vertices, self.space)
        if verts_loc is not None:
            mesh = Mesh.from_blocks(
                np.asarray(verts_loc, dtype=np.float64),
                base_mesh.cell_blocks,
                region_names=base_mesh.region_names,
                facet_blocks=base_mesh.facet_blocks,
                boundary_names=base_mesh.boundary_names,
            )
        else:
            mesh = base_mesh

        u_loc_np = np.asarray(self.u_local_nodes, dtype=np.float64)
        point_data: dict[str, np.ndarray] = {
            "u": u_loc_np[:, 0] if self.space.n_components == 1 else u_loc_np,
            "global_vertex_id": np.asarray(sub.global_vertex_ids, dtype=np.int32),
            "vertex_owner": np.asarray(
                sub.vertex_owner[sub.global_vertex_ids], dtype=np.int32
            ),
        }
        cell_data: dict[str, np.ndarray] = {}
        if mesh.n_cells > 0:
            cell_data["global_cell_id"] = np.asarray(sub.global_cell_ids, dtype=np.int32)

        for name in derived:
            fo = self.compute_derived(name)
            nodal = np.asarray(
                fo.project_nodal_values(method=nodal_projection, include_halo=True),
                dtype=np.float64,
            )
            if nodal.ndim > 2:
                nodal = nodal.reshape(mesh.n_vertices, -1)
            point_data[name] = nodal
            if mesh.n_cells > 0:
                cell = np.asarray(fo.cell_values, dtype=np.float64)
                if cell.ndim > 2:
                    cell = cell.reshape(mesh.n_cells, -1)
                cell_data[f"{name}_cell"] = cell

        lock = getattr(self.space.comm, "compile_lock", None)
        if lock is not None:
            with lock:
                write_vtu(path, mesh, point_data=point_data, cell_data=cell_data or None)
        else:
            write_vtu(path, mesh, point_data=point_data, cell_data=cell_data or None)

    def export_vtu(
        self,
        path: str | Path,
        derived: Sequence[str] = (),
        nodal_projection: Literal["lumped_l2", "consistent_l2"] = "lumped_l2",
        *,
        split_interfaces: bool = False,
    ) -> None:
        """Collectively reconstruct the global solution and write a single VTU file on rank 0."""
        gsol = self.to_global_solution()
        comm = self.space.comm
        if int(comm.rank) == 0:
            lock = getattr(comm, "compile_lock", None)
            if lock is not None:
                with lock:
                    gsol.export_vtu(
                        path,
                        derived=derived,
                        nodal_projection=nodal_projection,
                        split_interfaces=split_interfaces,
                    )
            else:
                gsol.export_vtu(
                    path,
                    derived=derived,
                    nodal_projection=nodal_projection,
                    split_interfaces=split_interfaces,
                )
        comm.barrier()


@jax.tree_util.register_pytree_node_class
class DistributedLoadStepSolutions(ABCSequence[DistributedSolution]):
    """Registered JAX PyTree sequence of sequential load-step :class:`DistributedSolution`s."""

    def __init__(
        self,
        *,
        u_owneds: jax.Array,
        space: DistributedFunctionSpace,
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
        orig_physics: PhysicsModel | None = None,
        global_problem: Problem | None = None,
        n_steps: int | None = None,
    ) -> None:
        self.u_owneds = u_owneds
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
        self.orig_physics = physics if orig_physics is None else orig_physics
        self.global_problem = global_problem
        self._n_steps = int(u_owneds.shape[0]) if n_steps is None else int(n_steps)

    def tree_flatten(self) -> tuple[tuple[Any, ...], tuple[_StaticDistRef, int]]:
        children = (
            self.u_owneds,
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
        aux = (
            _StaticDistRef(
                self.space,
                self.physics,
                orig_physics=self.orig_physics,
                global_problem=self.global_problem,
            ),
            self._n_steps,
        )
        return children, aux

    @classmethod
    def tree_unflatten(
        cls, aux_data: tuple[_StaticDistRef, int], children: Sequence[Any]
    ) -> DistributedLoadStepSolutions:
        static_ref, n_steps = aux_data
        (
            u_owneds,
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
            u_owneds=u_owneds,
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
            orig_physics=static_ref.orig_physics,
            global_problem=static_ref.global_problem,
            n_steps=n_steps,
        )

    @property
    def u_owned_nodes(self) -> jax.Array:
        """Stacked primary nodal fields on owned vertices ``(n_steps, n_owned_vertices, U)``."""
        n_ov = self.space.subdomain.n_owned_vertices
        u_comp = self.space.n_components
        if self._n_steps == 0 or n_ov == 0:
            return jnp.zeros((self._n_steps, n_ov, u_comp), dtype=jnp.float64)
        n_dpn = self.space.n_dofs_per_node
        n_on = self.space.n_owned_nodal_dofs
        return self.u_owneds[:, :n_on].reshape(self._n_steps, n_ov, n_dpn, u_comp)[
            :, :, 0, :
        ]

    @property
    def u(self) -> jax.Array:
        return self.u_owned_nodes

    def __len__(self) -> int:
        return self._n_steps

    @overload
    def __getitem__(self, index: int) -> DistributedSolution: ...

    @overload
    def __getitem__(self, index: slice) -> list[DistributedSolution]: ...

    def __getitem__(
        self, index: int | slice
    ) -> DistributedSolution | list[DistributedSolution]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._n_steps))]
        if not isinstance(index, (int, np.integer)):
            raise TypeError(
                f"DistributedLoadStepSolutions indices must be integers or slices, "
                f"not {type(index).__name__}"
            )
        idx = int(index)
        if idx < 0:
            idx += self._n_steps
        if idx < 0 or idx >= self._n_steps:
            raise IndexError(
                f"DistributedLoadStepSolutions index {index} out of range for {self._n_steps} steps."
            )
        return DistributedSolution(
            u_owned=self.u_owneds[idx],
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
            orig_physics=self.orig_physics,
            global_problem=self.global_problem,
        )

    def __iter__(self) -> Iterator[DistributedSolution]:
        for i in range(self._n_steps):
            yield self[i]

    def __repr__(self) -> str:
        return (
            f"DistributedLoadStepSolutions(n_steps={self._n_steps}, "
            f"u_owneds_shape={tuple(int(s) for s in self.u_owneds.shape)})"
        )


# ---------------------------------------------------------------------------
# 4. Initializer Introspection & Space Metadata Helpers
# ---------------------------------------------------------------------------


def _extract_linear_surrogate_spec(
    init_obj: Any,
) -> tuple[PhysicsModel, SolverConfig | None] | None:
    """Detect ``MockMLSolverInitializer.from_linear_surrogate`` and extract ``(linear_physics, solver)``."""
    if not isinstance(init_obj, MockMLSolverInitializer):
        return None
    inst_dict = getattr(init_obj, "__dict__", {})
    pred_fn = inst_dict.get("predict_u0")
    if pred_fn is None or not hasattr(pred_fn, "__code__") or pred_fn.__closure__ is None:
        return None
    outer_vars = dict(
        zip(
            pred_fn.__code__.co_freevars,
            (cell.cell_contents for cell in pred_fn.__closure__),
        )
    )
    get_surr = outer_vars.get("_get_surrogate_problem")
    surr_solver = outer_vars.get("solver")
    if (
        get_surr is None
        or not hasattr(get_surr, "__code__")
        or get_surr.__closure__ is None
    ):
        return None
    inner_vars = dict(
        zip(
            get_surr.__code__.co_freevars,
            (cell.cell_contents for cell in get_surr.__closure__),
        )
    )
    lin_phys = inner_vars.get("linear_physics")
    if isinstance(lin_phys, PhysicsModel):
        return lin_phys, surr_solver
    return None


def _adapt_surrogate_solver_config(
    surr_solver: SolverConfig | DistributedSolverConfig | None,
) -> DistributedSolverConfig:
    if surr_solver is None:
        return DistributedSolverConfig()
    if isinstance(surr_solver, DistributedSolverConfig):
        return surr_solver
    m_low = str(surr_solver.method).strip().lower()
    p_low = str(surr_solver.preconditioner).strip().lower()
    eff_m = (
        "auto"
        if m_low in ("direct", "spsolve", "spsolve_cupy", "lu", "lu_cupy", "pypardiso")
        else surr_solver.method
    )
    eff_p = (
        "auto"
        if p_low
        in ("amg", "chebyshev", "ilu", "ilu_cupy", "lu", "lu_cupy", "spsolve_cupy", "pypardiso")
        else surr_solver.preconditioner
    )
    return DistributedSolverConfig(
        method=eff_m,
        preconditioner=eff_p,
        operator=surr_solver.operator,
        rtol=surr_solver.rtol,
        atol=surr_solver.atol,
        max_iter=surr_solver.max_iter,
        gmres_restart=surr_solver.gmres_restart,
    )


def _extract_space_kwargs_from_global_space(g_space: FunctionSpace) -> dict[str, Any]:
    """Extract constructor kwargs reproducing ``g_space`` on a :class:`DistributedFunctionSpace`."""
    if getattr(g_space, "is_xfem", False) or hasattr(g_space, "enrichment_records"):
        base_kw = _extract_space_kwargs_from_global_space(g_space.base_space)  # type: ignore[attr-defined]
        ls_list = g_space.level_sets  # type: ignore[attr-defined]
        return {
            **base_kw,
            "enrichments": g_space.enrichments,  # type: ignore[attr-defined]
            "level_set": ls_list[0] if len(ls_list) == 1 else (ls_list[0] if ls_list else None),
            "n_subrefinements": g_space.n_subrefinements,  # type: ignore[attr-defined]
            "snap_tol": g_space._snap_tol,  # type: ignore[attr-defined]
            "enforce_hanging_constraints": getattr(
                g_space, "enforce_hanging_constraints", True
            ),
            "hierarchy": getattr(g_space, "hierarchy", None),
            "global_xfem_space": g_space,
        }

    batches = g_space.batches
    is_mixed = g_space.is_mixed
    if not is_mixed:
        b0 = batches[0]
        q0 = b0.learned_quadrature if b0.learned_quadrature is not None else b0.quadrature
        return {
            "element": b0.element,
            "quadrature": q0,
            "trial_basis": b0.trial_basis,
            "test_basis": b0.test_basis,
            "condense_interior": b0.condense_interior if b0.trial_basis is not None else True,
            "cell_features": b0.cell_features,
            "cell_features_are_global": True if b0.cell_features is not None else None,
            "validate_basis": False,
            "validate_quadrature": False,
            "hessian_tol": g_space.hessian_tol,
            "enforce_hanging_constraints": getattr(
                g_space, "enforce_hanging_constraints", True
            ),
            "hierarchy": getattr(g_space, "hierarchy", None),
        }

    elem_map: dict[tuple[CellType, int], Any] = {}
    quad_map: dict[tuple[CellType, int], Any] = {}
    tb_map: dict[tuple[CellType, int], Any] = {}
    vb_map: dict[tuple[CellType, int], Any] = {}
    cond_any = False
    cf_parts: list[jax.Array] = []
    has_cf = any(b.cell_features is not None for b in batches)

    for b in batches:
        key = (b.cell_type, b.degree)
        elem_map[key] = b.element
        quad_map[key] = b.learned_quadrature if b.learned_quadrature is not None else b.quadrature
        if b.trial_basis is not None:
            tb_map[key] = b.trial_basis
            cond_any = cond_any or b.condense_interior
        if b.test_basis is not None:
            vb_map[key] = b.test_basis
        if has_cf and b.cell_features is not None:
            cf_parts.append(b.cell_features)

    cf_glob = jnp.concatenate(cf_parts, axis=0) if has_cf and cf_parts else None
    return {
        "element": elem_map,
        "quadrature": quad_map,
        "trial_basis": tb_map if tb_map else None,
        "test_basis": vb_map if vb_map else None,
        "condense_interior": cond_any if tb_map else True,
        "cell_features": cf_glob,
        "cell_features_are_global": True if cf_glob is not None else None,
        "validate_basis": False,
        "validate_quadrature": False,
        "hessian_tol": g_space.hessian_tol,
        "enforce_hanging_constraints": getattr(
            g_space, "enforce_hanging_constraints", True
        ),
        "hierarchy": getattr(g_space, "hierarchy", None),
    }


def _infer_requested_n_dofs_per_node(space_kwargs: Mapping[str, Any] | None) -> int:
    if not space_kwargs:
        return 1
    tb = space_kwargs.get("trial_basis")
    if tb is None:
        return 1
    if isinstance(tb, Mapping):
        for v in tb.values():
            if v is not None:
                return 1 + int(v.n_nodal_enrichments)
        return 1
    return 1 + int(tb.n_nodal_enrichments)


# ---------------------------------------------------------------------------
# 5. DistributedProblem
# ---------------------------------------------------------------------------


class DistributedProblem:
    """Physics-agnostic SPMD distributed finite element boundary value problem."""

    def __init__(
        self,
        space: DistributedFunctionSpace,
        physics: PhysicsModel,
        dirichlet_bcs: Sequence[DirichletBC] = (),
        neumann_bcs: Sequence[NeumannBC] = (),
        body_force: Any = None,
        constraints: Sequence[MultiPointConstraint | PeriodicBC] | None = None,
        *,
        contributions: Sequence[ElementContribution] = (),
        initializer: Any = None,
        enforce_hanging_constraints: bool = True,
        bcs_are_global: bool = False,
        constraints_are_global: bool | None = None,
        contributions_are_global: bool | None = None,
        global_problem: Problem | None = None,
    ) -> None:
        if not isinstance(space, DistributedFunctionSpace):
            raise TypeError(
                f"DistributedProblem expected a DistributedFunctionSpace, got {type(space).__name__}."
            )
        if space.n_components != physics.n_components:
            raise ValueError(
                f"DistributedFunctionSpace n_components ({space.n_components}) does not match "
                f"physics n_components ({physics.n_components})."
            )
        if space.dim != physics.dim:
            raise ValueError(
                f"DistributedFunctionSpace dim ({space.dim}) does not match physics dim ({physics.dim})."
            )

        self._space: DistributedFunctionSpace = space
        self._comm: Communicator = space.comm
        self._orig_physics: PhysicsModel = physics
        self._adapted_physics: PhysicsModel = adapt_physics_for_subdomain(physics, space)
        self.dirichlet_bcs: tuple[DirichletBC, ...] = tuple(dirichlet_bcs)
        self.neumann_bcs: tuple[NeumannBC, ...] = tuple(neumann_bcs)
        self.body_force: Any = body_force
        self.enforce_hanging_constraints: bool = bool(enforce_hanging_constraints)
        hang_mpcs: tuple[MultiPointConstraint, ...] = (
            tuple(space.hanging_constraints)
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
            self.constraints: tuple[MultiPointConstraint | PeriodicBC, ...] = (
                *hang_mpcs,
                *user_only,
            )
        else:
            user_only = raw_user_c
            self.constraints = raw_user_c
        self._user_constraints: tuple[MultiPointConstraint | PeriodicBC, ...] = user_only
        self._orig_contributions: tuple[ElementContribution, ...] = tuple(contributions)
        self._adapted_contributions: tuple[ElementContribution, ...] = (
            adapt_contributions_for_subdomain(
                space,
                self._orig_contributions,
                contributions_are_global=contributions_are_global,
            )
        )
        self.initializer: Any = initializer
        self._bcs_are_global: bool = bool(bcs_are_global)
        self._constraints_are_global: bool | None = constraints_are_global
        self._contributions_are_global: bool | None = contributions_are_global
        self._global_problem: Problem | None = global_problem

        self._dirichlet: CompiledDistributedDirichletBC = compile_distributed_dirichlet_bcs(
            space, self.dirichlet_bcs, bcs_are_global=self._bcs_are_global
        )
        self._neumann: tuple[CompiledDistributedNeumannBC, ...] = compile_distributed_neumann_bcs(
            space, self.neumann_bcs, bcs_are_global=self._bcs_are_global
        )

        any_constraints = any(
            int(cnt) > 0
            for cnt in _allgather_pyobj(
                self._comm,
                len(self.constraints) + len(self._dirichlet.global_trace_mpcs),
            )
        )
        self._constraint_plan: DistributedConstraintPlan | None = (
            DistributedConstraintPlan.from_bcs(
                space,
                self._dirichlet,
                self._user_constraints,
                hanging_constraints=hang_mpcs,
                constraints_are_global=self._constraints_are_global,
                extra_part_dof_blocks=[c.elem_dofs_np for c in self._adapted_contributions],
            )
            if any_constraints
            else None
        )

        self._neumann_load_owned: jax.Array = assemble_distributed_external_load(
            space, body_force=None, compiled_neumann_bcs=self._neumann
        )
        self._external_load_owned: jax.Array = assemble_distributed_external_load(
            space, body_force=self.body_force, compiled_neumann_bcs=self._neumann
        )
        self._interior_body_load: jax.Array | tuple[jax.Array, ...] = (
            assemble_distributed_interior_body_load(space, body_force=self.body_force)
        )

        (
            self._global_block_keys,
            self._default_basis_params,
            self._default_quad_params,
        ) = self._build_global_block_defaults()

        self._effective_is_linear: bool = True
        self._effective_is_symmetric: bool = True
        self._effective_is_stateful: bool = False
        self._has_stateful_physics: bool = False
        self._has_stateful_contributions: bool = False
        self._has_contributions: bool = False
        self._has_body_force: bool = False
        self._has_solution_dependent_basis: bool = False
        self._has_nonzero_dirichlet: bool = False
        self._has_condensed_interior: bool = False
        self._global_is_petrov_galerkin: bool = False
        self._n_dofs_global: int = space.n_dofs_global
        self._n_reduced_global: int = space.n_dofs_global
        self._sync_collective_flags()

        self._csr_plan_overlap: DistributedAssemblyPlan | None = None
        self._csr_plan_no_overlap: DistributedAssemblyPlan | None = None
        self._rebuild_csr_plans()

        self._jit_cache: dict[tuple[Any, ...], Callable[..., Any]] = {}
        self._operator_cache: dict[tuple[Any, ...], Any] = {}
        self._surrogate_problem_cache: dict[int, DistributedProblem] = {}
        self._empty_x0: jax.Array = jnp.zeros((1,), dtype=jnp.float64)

        if self.initializer is not None:
            self._ensure_surrogate_problem_built(self.initializer)

    @classmethod
    def from_problem(
        cls,
        problem: Problem,
        *,
        comm: Communicator,
        partition_method: PartitionMethod = "graph",
        decomposition: DomainDecomposition | None = None,
    ) -> DistributedProblem:
        """Decompose a single-process :class:`~femx.problem.Problem` across ``comm``."""
        if not isinstance(problem, Problem):
            raise TypeError(
                f"DistributedProblem.from_problem expected a femx.Problem, got {type(problem).__name__}."
            )
        if decomposition is not None:
            subs_seq = (
                decomposition.subdomains
                if hasattr(decomposition, "subdomains")
                else tuple(decomposition)
            )
            if len(subs_seq) != int(comm.size):
                raise ValueError(
                    f"DomainDecomposition has {len(subs_seq)} parts, "
                    f"expected comm.size={comm.size}."
                )
            sub = subs_seq[int(comm.rank)]
        else:
            if int(comm.size) == 1:
                dd = decompose_mesh(
                    problem.space.mesh,
                    1,
                    method=partition_method,
                    contributions=problem.contributions,
                )
            else:
                dd_root = (
                    decompose_mesh(
                        problem.space.mesh,
                        int(comm.size),
                        method=partition_method,
                        contributions=problem.contributions,
                    )
                    if int(comm.rank) == 0
                    else None
                )
                dd = comm.bcast_pyobj(dd_root, root=0)
            sub = dd.subdomain(int(comm.rank))
        extra_v = collect_contribution_extra_halo_vertices(
            sub,
            problem.contributions,
            n_components=problem.space.n_components,
            n_dofs_per_node=problem.space.n_dofs_per_node,
            contributions_are_global=True,
        )
        if any(int(c) > 0 for c in _allgather_pyobj(comm, int(extra_v.shape[0]))):
            sub = negotiate_subdomain_mesh(
                sub, comm, extra_halo_global_vertices=extra_v
            )

        sp_kwargs = _extract_space_kwargs_from_global_space(problem.space)
        dspace = DistributedFunctionSpace(
            sub,
            comm,
            n_components=problem.space.n_components,
            **sp_kwargs,
        )
        orig_hang = set(getattr(problem.space, "hanging_constraints", ()))
        user_constraints = tuple(
            c
            for c in problem.constraints
            if not (isinstance(c, MultiPointConstraint) and c in orig_hang)
        )
        return cls(
            dspace,
            problem.physics,
            dirichlet_bcs=problem.dirichlet_bcs,
            neumann_bcs=problem.neumann_bcs,
            body_force=problem.body_force,
            constraints=user_constraints,
            contributions=problem.contributions,
            initializer=problem.initializer,
            enforce_hanging_constraints=getattr(
                problem, "enforce_hanging_constraints", True
            ),
            bcs_are_global=True,
            constraints_are_global=True,
            contributions_are_global=True,
            global_problem=problem,
        )

    @classmethod
    def from_subdomain(
        cls,
        subdomain: SubdomainMesh,
        physics: PhysicsModel,
        *,
        comm: Communicator,
        n_components: int | None = None,
        dirichlet_bcs: Sequence[DirichletBC] = (),
        neumann_bcs: Sequence[NeumannBC] = (),
        body_force: Any = None,
        constraints: Sequence[MultiPointConstraint | PeriodicBC] | None = None,
        contributions: Sequence[ElementContribution] = (),
        initializer: Any = None,
        enforce_hanging_constraints: bool = True,
        bcs_are_global: bool = False,
        constraints_are_global: bool | None = None,
        contributions_are_global: bool | None = None,
        space_kwargs: Mapping[str, Any] | None = None,
    ) -> DistributedProblem:
        """Construct a :class:`DistributedProblem` directly from a rank-local :class:`SubdomainMesh`."""
        u_comp = int(physics.n_components if n_components is None else n_components)
        sub = (
            subdomain
            if subdomain._negotiated
            else negotiate_subdomain_mesh(subdomain, comm)
        )
        any_contribs = any(
            bool(f) for f in _allgather_pyobj(comm, bool(contributions))
        )
        if any_contribs:
            n_dpn = _infer_requested_n_dofs_per_node(space_kwargs)
            stride_est = max(1, int(n_dpn) * int(u_comp))
            glob_contribs: list[ElementContribution] = []
            for c_item in contributions:
                if c_item is None:
                    continue
                if contributions_are_global is not None:
                    is_gc = bool(contributions_are_global)
                elif hasattr(c_item, "to_batch_contributions"):
                    c_sp = getattr(c_item, "space", None)
                    is_gc = bool(
                        c_sp is not None
                        and c_sp.mesh is not subdomain.mesh
                        and c_sp.mesh is not sub.mesh
                    )
                else:
                    c_mesh = getattr(c_item, "mesh", None)
                    if c_mesh is subdomain.mesh or c_mesh is sub.mesh:
                        is_gc = False
                    elif (
                        c_mesh is not None
                        and c_mesh.n_vertices == sub.n_global_vertices
                        and sub.n_global_vertices != sub.mesh.n_vertices
                    ):
                        is_gc = True
                    elif (
                        c_mesh is not None
                        and c_mesh.n_vertices == sub.mesh.n_vertices
                        and sub.n_global_vertices != sub.mesh.n_vertices
                    ):
                        is_gc = False
                    else:
                        ed_raw = np.asarray(c_item.elem_dofs_np, dtype=np.int64)
                        if ed_raw.size > 0 and int(ed_raw.max()) >= sub.mesh.n_vertices * stride_est:
                            is_gc = True
                        else:
                            is_gc = bool(bcs_are_global)
                if is_gc:
                    glob_contribs.append(c_item)
            extra_v = (
                collect_contribution_extra_halo_vertices(
                    sub,
                    glob_contribs,
                    n_components=u_comp,
                    n_dofs_per_node=n_dpn,
                    contributions_are_global=True,
                )
                if glob_contribs
                else np.empty((0,), dtype=np.int32)
            )
            if any(int(c) > 0 for c in _allgather_pyobj(comm, int(extra_v.shape[0]))):
                sub = negotiate_subdomain_mesh(
                    sub, comm, extra_halo_global_vertices=extra_v
                )

        kw = dict(space_kwargs) if space_kwargs is not None else {}
        kw.setdefault("enforce_hanging_constraints", enforce_hanging_constraints)
        dspace = DistributedFunctionSpace(sub, comm, n_components=u_comp, **kw)
        return cls(
            dspace,
            physics,
            dirichlet_bcs=dirichlet_bcs,
            neumann_bcs=neumann_bcs,
            body_force=body_force,
            constraints=constraints,
            contributions=contributions,
            initializer=initializer,
            enforce_hanging_constraints=enforce_hanging_constraints,
            bcs_are_global=bcs_are_global,
            constraints_are_global=constraints_are_global,
            contributions_are_global=contributions_are_global,
        )

    def _build_global_block_defaults(
        self,
    ) -> tuple[tuple[tuple[CellType, int] | None, ...], Any, Any]:
        sub = self._space.subdomain
        n_gb = int(sub.n_global_blocks)
        loc_entries = [
            (
                int(gb_idx),
                (b.cell_type, int(b.degree)),
                None if b.trial_basis is None else b.trial_basis.default_params(),
                None
                if b.learned_quadrature is None
                else b.learned_quadrature.default_params(),
            )
            for gb_idx, b in zip(
                sub.active_global_block_indices, self._space.base_batches
            )
        ]
        all_entries = _allgather_pyobj(self._comm, loc_entries)
        gb_keys: list[tuple[CellType, int] | None] = [None] * n_gb
        gb_bp: list[Any] = [None] * n_gb
        gb_qp: list[Any] = [None] * n_gb
        for r_list in all_entries:
            for gb_idx, key_pair, bp_b, qp_b in r_list:
                if gb_keys[gb_idx] is None:
                    gb_keys[gb_idx] = key_pair
                if gb_bp[gb_idx] is None and bp_b is not None:
                    gb_bp[gb_idx] = bp_b
                if gb_qp[gb_idx] is None and qp_b is not None:
                    gb_qp[gb_idx] = qp_b

        if not self._space.has_learned_basis or all(x is None for x in gb_bp):
            def_bp: Any = None
        elif n_gb == 1:
            def_bp = gb_bp[0]
        else:
            def_bp = tuple(gb_bp)

        if not self._space.has_learned_quadrature or all(x is None for x in gb_qp):
            def_qp: Any = None
        elif n_gb == 1:
            def_qp = gb_qp[0]
        else:
            def_qp = tuple(gb_qp)

        return tuple(gb_keys), def_bp, def_qp

    def _normalize_batch_param_pytree(
        self,
        arg: Any,
        default_val: Any = None,
    ) -> Any:
        """Normalize ``CellType`` / ``(CellType, int)`` batch mappings into JAX-sortable tuples."""
        if arg is None:
            return None
        n_gb = int(self._space.subdomain.n_global_blocks)
        if isinstance(arg, Mapping):
            is_batch_map = any(
                isinstance(k, CellType)
                or (
                    isinstance(k, tuple)
                    and len(k) == 2
                    and isinstance(k[0], CellType)
                )
                or (n_gb > 1 and isinstance(k, int) and not isinstance(k, bool))
                for k in arg.keys()
            )
            if is_batch_map:
                resolved: list[Any] = []
                for gb_idx, k_pair in enumerate(self._global_block_keys):
                    fallback = (
                        default_val[gb_idx]
                        if (isinstance(default_val, tuple) and len(default_val) == n_gb)
                        else (default_val if n_gb == 1 else None)
                    )
                    if k_pair is not None and k_pair in arg:
                        resolved.append(arg[k_pair])
                    elif k_pair is not None and k_pair[0] in arg:
                        resolved.append(arg[k_pair[0]])
                    elif gb_idx in arg:
                        resolved.append(arg[gb_idx])
                    else:
                        resolved.append(fallback)
                return resolved[0] if n_gb == 1 else tuple(resolved)
        if isinstance(arg, list) and n_gb > 1 and len(arg) == n_gb:
            return tuple(arg)
        return arg

    def _sync_collective_flags(self) -> None:
        """Synchronize dispatch & topology flags across ``comm`` for strict SPMD lockstep."""
        pg_sym_loc = all(
            (b.trial_basis is None and b.test_basis is None)
            or (
                b.trial_basis == b.test_basis
                and not (b.trial_basis is not None and b.trial_basis.is_solution_dependent)
            )
            for b in self._space.base_batches
        )
        loc_is_lin = bool(
            self._adapted_physics.is_linear
            and (not self._space.has_solution_dependent_basis)
            and all(c.is_linear for c in self._adapted_contributions)
        )
        loc_is_sym = bool(
            self._adapted_physics.is_symmetric
            and pg_sym_loc
            and all(c.is_symmetric for c in self._adapted_contributions)
        )
        loc_st_phys = bool(self._adapted_physics.is_stateful)
        loc_st_contribs = any(c.is_stateful for c in self._adapted_contributions)
        loc_has_contribs = len(self._adapted_contributions) > 0
        loc_has_bf = self.body_force is not None
        loc_is_st = bool(loc_st_phys or loc_st_contribs)
        loc_sol_dep = bool(self._space.has_solution_dependent_basis)
        loc_nz_dir = bool(self._dirichlet.has_nonzero_global)
        loc_cond_int = bool(self._space.has_condensed_interior)
        loc_is_pg = bool(self._space._base_local_space.is_petrov_galerkin)
        loc_n_glob = int(self._space.n_dofs_global)
        loc_n_red = (
            int(self._constraint_plan.n_reduced_global)
            if self._constraint_plan is not None
            else loc_n_glob
        )

        all_flags = _allgather_pyobj(
            self._comm,
            (
                loc_is_lin,
                loc_is_sym,
                loc_is_st,
                loc_sol_dep,
                loc_nz_dir,
                loc_cond_int,
                loc_is_pg,
                loc_n_glob,
                loc_n_red,
                loc_st_phys,
                loc_st_contribs,
                loc_has_contribs,
                loc_has_bf,
            ),
        )
        self._effective_is_linear = all(f[0] for f in all_flags)
        self._effective_is_symmetric = all(f[1] for f in all_flags)
        self._effective_is_stateful = any(f[2] for f in all_flags)
        self._has_solution_dependent_basis = any(f[3] for f in all_flags)
        self._has_nonzero_dirichlet = any(f[4] for f in all_flags)
        self._has_condensed_interior = any(f[5] for f in all_flags)
        self._global_is_petrov_galerkin = any(f[6] for f in all_flags)
        self._has_stateful_physics = any(f[9] for f in all_flags)
        self._has_stateful_contributions = any(f[10] for f in all_flags)
        self._has_contributions = any(f[11] for f in all_flags)
        self._has_body_force = any(f[12] for f in all_flags)

        n_globs = {f[7] for f in all_flags}
        n_reds = {f[8] for f in all_flags}
        if len(n_globs) != 1 or len(n_reds) != 1:
            raise RuntimeError(
                f"Inconsistent global DOF counts across ranks: n_dofs_global={n_globs}, n_reduced_global={n_reds}."
            )
        self._n_dofs_global = next(iter(n_globs))
        self._n_reduced_global = next(iter(n_reds))

    def _rebuild_csr_plans(self) -> None:
        """Build static CSR assembly & constraint reduction plans outside ``jax.jit`` / ``compile_lock``."""
        with jax.ensure_compile_time_eval():
            self._csr_plan_overlap = build_subdomain_csr_plan(
                self._space, self._adapted_contributions, include_overlap=True
            )
            self._csr_plan_no_overlap = build_subdomain_csr_plan(
                self._space, self._adapted_contributions, include_overlap=False
            )
            if self._constraint_plan is not None:
                from jetsci.distributed.operators import _make_csr_from_layout

                for p_base in (self._csr_plan_no_overlap, self._csr_plan_overlap):
                    d_zero = _make_csr_from_layout(
                        jnp.zeros((p_base.diag_layout.nnz,), dtype=jnp.float64),
                        p_base.diag_layout,
                    )
                    o_zero = _make_csr_from_layout(
                        jnp.zeros((p_base.offd_layout.nnz,), dtype=jnp.float64),
                        p_base.offd_layout,
                    )
                    dummy_k = DistributedCSRMatrix(
                        diag_csr=d_zero,
                        offd_csr=o_zero,
                        partition=self._space.dof_partition,
                        comm=self._comm,
                    )
                    self._constraint_plan._get_or_build_csr_reduction_plan(
                        dummy_k, include_overlap=True
                    )
                    self._constraint_plan._get_or_build_csr_reduction_plan(
                        dummy_k, include_overlap=False
                    )

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def space(self) -> DistributedFunctionSpace:
        return self._space

    @property
    def comm(self) -> Communicator:
        return self._comm

    @property
    def physics(self) -> PhysicsModel:
        return self._orig_physics

    @property
    def adapted_physics(self) -> PhysicsModel:
        return self._adapted_physics

    @property
    def contributions(self) -> tuple[ElementContribution, ...]:
        return self._orig_contributions

    @property
    def adapted_contributions(self) -> tuple[ElementContribution, ...]:
        return self._adapted_contributions

    @property
    def compiled_dirichlet(self) -> CompiledDistributedDirichletBC:
        return self._dirichlet

    @property
    def constraint_plan(self) -> DistributedConstraintPlan | None:
        return self._constraint_plan

    @property
    def external_load_owned(self) -> jax.Array:
        return self._external_load_owned

    @property
    def external_load(self) -> jax.Array:
        return self._external_load_owned

    @property
    def effective_is_linear(self) -> bool:
        return self._effective_is_linear

    @property
    def effective_is_symmetric(self) -> bool:
        return self._effective_is_symmetric

    @property
    def effective_is_stateful(self) -> bool:
        return self._effective_is_stateful

    @property
    def has_solution_dependent_basis(self) -> bool:
        return self._has_solution_dependent_basis

    @property
    def has_condensed_interior(self) -> bool:
        return self._has_condensed_interior

    @property
    def n_dofs_global(self) -> int:
        return self._n_dofs_global

    @property
    def n_reduced_global(self) -> int:
        return self._n_reduced_global

    def _effective_block_size(self) -> int:
        if self._global_is_petrov_galerkin or self._space.global_has_uncondensed_bubbles:
            return 1
        return self._space.node_block_size

    def _select_csr_plan(self, cfg: DistributedSolverConfig) -> DistributedAssemblyPlan:
        p_low = cfg.effective_preconditioner.strip().lower()
        need_ov = cfg.backend == "jax" and p_low in ("additive_schwarz", "ras")
        plan = self._csr_plan_overlap if need_ov else self._csr_plan_no_overlap
        assert plan is not None
        return plan

    # ------------------------------------------------------------------
    # State, Parameters, Admissible Projection, & Initializer Helpers
    # ------------------------------------------------------------------

    def init_state(self) -> Any:
        """Allocate initial rank-local quadrature state with cross-rank invariant PyTree structure."""
        return init_subdomain_physics_state(self._space, self._adapted_physics)

    def default_contrib_params(self) -> tuple[Any, ...]:
        """Return replicated default parameter PyTrees for ``self.adapted_contributions``."""
        return tuple(c.default_params() for c in self._adapted_contributions)

    def init_contrib_states(self) -> tuple[Any, ...]:
        """Allocate initial rank-local internal states for ``self.adapted_contributions``."""
        return tuple(
            c.init_state() if c.is_stateful else None
            for c in self._adapted_contributions
        )

    def _resolve_basis_params(self, basis_params: Any) -> Any:
        if basis_params is None:
            return self._default_basis_params
        return self._normalize_batch_param_pytree(
            basis_params, self._default_basis_params
        )

    def _resolve_quad_params(self, quad_params: Any) -> Any:
        if quad_params is None:
            return self._default_quad_params
        return self._normalize_batch_param_pytree(
            quad_params, self._default_quad_params
        )

    def _resolve_contrib_params(
        self, contrib_params: Sequence[Any] | None
    ) -> tuple[Any, ...]:
        n_c = len(self._adapted_contributions)
        if n_c == 0:
            if contrib_params is not None and len(contrib_params) != 0:
                raise ValueError(
                    f"DistributedProblem has 0 contributions, got {len(contrib_params)} contrib_params."
                )
            return ()
        if contrib_params is None:
            return self.default_contrib_params()
        if len(contrib_params) == len(self._orig_contributions) and len(
            self._orig_contributions
        ) != n_c:
            exp_p: list[Any] = []
            for c_orig, p_item in zip(self._orig_contributions, contrib_params):
                if hasattr(c_orig, "to_batch_contributions"):
                    sub_cs = c_orig.to_batch_contributions()  # type: ignore[attr-defined]
                    exp_p.extend(
                        [sc.default_params() if p_item is None else p_item for sc in sub_cs]
                    )
                else:
                    exp_p.append(c_orig.default_params() if p_item is None else p_item)
            while len(exp_p) < n_c:
                exp_p.append(self._adapted_contributions[len(exp_p)].default_params())
            if len(exp_p) == n_c:
                return tuple(exp_p)
        if len(contrib_params) != n_c:
            raise ValueError(
                f"Expected {n_c} contrib_params entries, got {len(contrib_params)}."
            )
        return tuple(
            c_ad.default_params() if p is None else p
            for c_ad, p in zip(self._adapted_contributions, contrib_params)
        )

    def _resolve_contrib_states(
        self, contrib_states: Sequence[Any] | None
    ) -> tuple[Any, ...]:
        n_c = len(self._adapted_contributions)
        if n_c == 0:
            if contrib_states is not None and len(contrib_states) != 0:
                raise ValueError(
                    f"DistributedProblem has 0 contributions, got {len(contrib_states)} contrib_states."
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
            for c, s in zip(self._adapted_contributions, contrib_states)
        )

    def _update_contrib_states(
        self,
        u_owned: jax.Array,
        contrib_states_old: tuple[Any, ...],
        contrib_params: tuple[Any, ...],
        *,
        u_part_local: jax.Array | None = None,
    ) -> tuple[Any, ...]:
        if not self._has_stateful_contributions:
            return tuple(None for _ in self._adapted_contributions)
        u_part = (
            self._space.owned_to_part_local(u_owned)
            if u_part_local is None
            else u_part_local
        )
        if not self._adapted_contributions:
            return ()
        return tuple(
            c.update_state(u_part, st_i, cp_i) if c.is_stateful else None
            for c, st_i, cp_i in zip(
                self._adapted_contributions, contrib_states_old, contrib_params
            )
        )

    def _normalize_u0_owned(self, u0: jax.Array | None) -> jax.Array | None:
        if u0 is None:
            return None
        arr = jnp.asarray(u0, dtype=jnp.float64)
        if arr.shape == (self._space.n_owned,):
            return arr
        if arr.shape == (self._n_dofs_global,) and self._n_dofs_global != self._space.n_owned:
            return self._space.scatter_from_global(arr)
        if arr.shape == (self._space.n_local_dofs,) and self._space.n_local_dofs != self._space.n_owned:
            return self._space.space_to_part_local_dofs(arr)[: self._space.n_owned]
        raise ValueError(
            f"u0 has shape {arr.shape}; expected owned ({self._space.n_owned},) "
            f"or global ({self._n_dofs_global},)."
        )

    def project_admissible_owned(
        self,
        u_raw_owned: jax.Array,
        *,
        dir_owned_values: jax.Array | None = None,
    ) -> jax.Array:
        """Project ``u_raw_owned`` onto distributed Dirichlet BCs or linear constraints."""
        u_arr = jnp.asarray(u_raw_owned, dtype=jnp.float64)
        if self._constraint_plan is not None:
            cp_plan = self._constraint_plan
            return cp_plan.prolongate(
                cp_plan.reduce_initial_guess(u_arr),
                dir_owned_values=dir_owned_values,
            )
        cd = self._dirichlet
        g_own = cd.owned_full_values if dir_owned_values is None else dir_owned_values
        return jnp.where(cd.owned_constrained_mask, g_own, u_arr)

    def _ensure_surrogate_problem_built(self, init_obj: Any) -> DistributedProblem | None:
        spec = _extract_linear_surrogate_spec(init_obj)
        if spec is None:
            return None
        cached = self._surrogate_problem_cache.get(id(init_obj))
        if cached is not None:
            return cached
        lin_phys, _ = spec
        with jax.ensure_compile_time_eval():
            surr = DistributedProblem(
                self._space,
                lin_phys,
                dirichlet_bcs=self.dirichlet_bcs,
                neumann_bcs=self.neumann_bcs,
                body_force=self.body_force,
                constraints=self.constraints,
                bcs_are_global=self._bcs_are_global,
                constraints_are_global=self._constraints_are_global,
            )
        if not _in_jax_trace():
            self._surrogate_problem_cache[id(init_obj)] = surr
        return surr

    def _coerce_raw_predictor_output_to_owned(self, raw: jax.Array) -> jax.Array:
        arr = jnp.asarray(raw, dtype=jnp.float64)
        n_own = self._space.n_owned
        if arr.shape == (n_own,):
            return arr
        if arr.shape == (self._n_dofs_global,) and self._n_dofs_global != n_own:
            return self._space.scatter_from_global(arr)

        n_ov = self._space.subdomain.n_owned_vertices
        u_comp = self._space.n_components
        n_dpn = self._space.n_dofs_per_node
        n_on = self._space.n_owned_nodal_dofs

        if u_comp == 1 and arr.shape == (n_ov,):
            vals_2d = arr[:, None]
        elif arr.shape == (n_ov, u_comp):
            vals_2d = arr
        else:
            raise ValueError(
                f"Distributed initializer prediction has shape {arr.shape}; expected "
                f"({n_own},) or owned nodal ({n_ov}, {u_comp})."
            )

        if n_own == n_ov * u_comp:
            return vals_2d.ravel()

        nodal_3d = jnp.zeros((n_ov, n_dpn, u_comp), dtype=jnp.float64).at[:, 0, :].set(
            vals_2d
        )
        nodal_flat = nodal_3d.ravel()
        if n_own == n_on:
            return nodal_flat
        return jnp.concatenate(
            [nodal_flat, jnp.zeros((n_own - n_on,), dtype=jnp.float64)], axis=0
        )

    def _eval_initializer(
        self,
        init_obj: Any,
        params: Any,
        load_scale: jax.Array,
        state: Any,
    ) -> jax.Array:
        scale_arr = jnp.asarray(load_scale, dtype=jnp.float64)

        # 1. MockMLSolverInitializer.from_linear_surrogate -> cached linear DistributedProblem
        surr_spec = _extract_linear_surrogate_spec(init_obj)
        if surr_spec is not None:
            _, surr_solver = surr_spec
            surr_dprob = self._ensure_surrogate_problem_built(init_obj)
            assert surr_dprob is not None
            dist_surr_cfg = _adapt_surrogate_solver_config(surr_solver)
            sol_lin = surr_dprob.solve(
                dist_surr_cfg, load_scale=scale_arr, reuse_operator=True
            )
            p_init = init_obj.default_params()
            scale = (
                jnp.asarray(p_init["scale"], dtype=jnp.float64)
                if (isinstance(p_init, Mapping) and "scale" in p_init)
                else jnp.asarray(1.0, dtype=jnp.float64)
            )
            return self.project_admissible_owned(scale * sol_lin.u_owned)

        # 2. MLSolverInitializer (MLP & MockMLSolverInitializer.from_analytical)
        if isinstance(init_obj, MLSolverInitializer) and "predict_u0" not in getattr(
            init_obj, "__dict__", {}
        ):
            n_ov = self._space.subdomain.n_owned_vertices
            u_comp = self._space.n_components
            n_dpn = self._space.n_dofs_per_node
            n_on = self._space.n_owned_nodal_dofs
            if n_ov == 0:
                u_raw = self._space.zeros_owned()
            else:
                cd = self._dirichlet
                verts_own = self._space.local_space.vertices[:n_ov]
                ext_prim = (
                    self._external_load_owned[:n_on]
                    .reshape(n_ov, n_dpn, u_comp)[:, 0, :]
                    .ravel()
                    * scale_arr
                )
                dir_prim = (
                    cd.owned_full_values[:n_on]
                    .reshape(n_ov, n_dpn, u_comp)[:, 0, :]
                    .ravel()
                )
                mask_prim = (
                    cd.owned_constrained_mask[:n_on]
                    .reshape(n_ov, n_dpn, u_comp)[:, 0, :]
                    .ravel()
                )
                features = {
                    "vertices": verts_own,
                    "constrained_mask": mask_prim,
                    "dirichlet_values": dir_prim,
                    "external_load": ext_prim,
                    "load_scale": scale_arr,
                    "physics_params": (
                        self._orig_physics.default_params() if params is None else params
                    ),
                    "state": state,
                }
                raw = init_obj.predictor_fn(features, init_obj.default_params())
                u_raw = self._coerce_raw_predictor_output_to_owned(raw)
            return self.project_admissible_owned(u_raw)

        # 3. Custom SolverInitializer or user callable
        if hasattr(init_obj, "predict_u0"):
            raw_u0 = init_obj.predict_u0(
                self, params, load_scale=scale_arr, state=state
            )
        else:
            raw_u0 = init_obj(self, params, scale_arr)
        return self.project_admissible_owned(
            self._coerce_raw_predictor_output_to_owned(raw_u0)
        )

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
        ls = self._space.local_space
        batches = ls.batches
        n_batches = len(batches)
        is_mixed = ls.is_mixed

        if validate_basis and self._space.has_learned_basis and not use_default_basis:
            bp_loc = unwrap_subdomain_batch_pytree(bp, self._space)
            for b_idx, batch in enumerate(batches):
                if batch.trial_basis is None:
                    continue
                bp_b = _resolve_batch_pytree(
                    bp_loc, batch, b_idx, n_batches, is_mixed=is_mixed
                )
                z_sample = (
                    batch.cell_features[0]
                    if batch.cell_features is not None and batch.n_elements > 0
                    else None
                )
                validate_learned_basis(
                    batch.trial_basis,
                    bp_b,
                    cell_features_sample=z_sample,
                    hessian_tol=ls.hessian_tol,
                )

        if (
            validate_quadrature
            and self._space.has_learned_quadrature
            and not use_default_quad
        ):
            qp_loc = unwrap_subdomain_batch_pytree(qp, self._space)
            for b_idx, batch in enumerate(batches):
                if batch.learned_quadrature is None:
                    continue
                qp_b = _resolve_batch_pytree(
                    qp_loc, batch, b_idx, n_batches, is_mixed=is_mixed
                )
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

    # ------------------------------------------------------------------
    # Dynamic Load / BC Evaluation, update_bcs, & assemble_system
    # ------------------------------------------------------------------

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
        scale_arr = jnp.asarray(load_scale, dtype=jnp.float64)
        ext_base = (
            self._external_load_owned
            if base_external_load is None
            else base_external_load
        )
        fb_base = (
            self._interior_body_load
            if base_interior_body_load is None
            else base_interior_body_load
        )
        neu_base = (
            self._neumann_load_owned
            if base_neumann_load is None
            else base_neumann_load
        )
        dyn_quad = (
            (not use_default_quad)
            and (quad_params is not None)
            and self._space.has_learned_quadrature
        )
        if vertices is None and neumann_values is None and not dyn_quad:
            return ext_base * scale_arr, _scale_interior_load(fb_base, scale_arr)

        qp_eff = quad_params if dyn_quad else None
        if vertices is None and neumann_values is None:
            if self._has_body_force:
                ext = neu_base + assemble_distributed_external_load(
                    self._space,
                    body_force=self.body_force,
                    compiled_neumann_bcs=(),
                    quad_params=qp_eff,
                )
                f_b = assemble_distributed_interior_body_load(
                    self._space, body_force=self.body_force, quad_params=qp_eff
                )
            else:
                ext = neu_base
                f_b = fb_base
        else:
            ext = assemble_distributed_external_load(
                self._space,
                body_force=self.body_force,
                compiled_neumann_bcs=self._neumann,
                quad_params=qp_eff,
                vertices=vertices,
                neumann_values=neumann_values,
            )
            f_b = assemble_distributed_interior_body_load(
                self._space,
                body_force=self.body_force,
                quad_params=qp_eff,
                vertices=vertices,
            )
        return ext * scale_arr, _scale_interior_load(f_b, scale_arr)

    def _compute_dirichlet_values_owned(
        self,
        dirichlet_values: Any = None,
        vertices: jax.Array | None = None,
    ) -> jax.Array:
        if dirichlet_values is None and vertices is None:
            return self._dirichlet.owned_full_values
        return compile_distributed_dirichlet_values_jax(
            self._space, self._dirichlet, dirichlet_values, vertices
        )

    def _compute_constraint_offset_owned(
        self,
        dirichlet_values: Any = None,
        vertices: jax.Array | None = None,
    ) -> jax.Array:
        assert self._constraint_plan is not None
        if dirichlet_values is None and vertices is None:
            return self._constraint_plan.g_owned
        dir_owned = self._compute_dirichlet_values_owned(dirichlet_values, vertices)
        return self._constraint_plan.compute_owned_offset(dir_owned_values=dir_owned)

    def update_bcs(
        self,
        dirichlet_bcs: Sequence[DirichletBC] | None = None,
        neumann_bcs: Sequence[NeumannBC] | None = None,
        *,
        body_force: Any = _UNSET,
        constraints: Sequence[MultiPointConstraint | PeriodicBC] | None = None,
        bcs_are_global: bool | None = None,
        constraints_are_global: bool | None = None,
    ) -> None:
        """Update boundary conditions, body force, and constraints collectively across ``comm``."""
        if bcs_are_global is not None:
            self._bcs_are_global = bool(bcs_are_global)
        if constraints_are_global is not None:
            self._constraints_are_global = constraints_are_global

        dir_updated = dirichlet_bcs is not None
        prev_mask = self._dirichlet.owned_constrained_mask
        mask_changed = False
        if dir_updated:
            self.dirichlet_bcs = tuple(dirichlet_bcs)
            self._dirichlet = compile_distributed_dirichlet_bcs(
                self._space, self.dirichlet_bcs, bcs_are_global=self._bcs_are_global
            )
            loc_mc = not bool(
                jnp.array_equal(prev_mask, self._dirichlet.owned_constrained_mask)
            )
            mask_changed = any(bool(f) for f in _allgather_pyobj(self._comm, loc_mc))

        neu_updated = neumann_bcs is not None
        if neu_updated:
            self.neumann_bcs = tuple(neumann_bcs)
            self._neumann = compile_distributed_neumann_bcs(
                self._space, self.neumann_bcs, bcs_are_global=self._bcs_are_global
            )
            self._neumann_load_owned = assemble_distributed_external_load(
                self._space, body_force=None, compiled_neumann_bcs=self._neumann
            )

        body_updated = body_force is not _UNSET
        if body_updated:
            self.body_force = body_force
            self._interior_body_load = assemble_distributed_interior_body_load(
                self._space, body_force=self.body_force
            )

        if neu_updated or body_updated:
            self._external_load_owned = assemble_distributed_external_load(
                self._space,
                body_force=self.body_force,
                compiled_neumann_bcs=self._neumann,
            )

        constraints_changed = False
        hang_mpcs_upd: tuple[MultiPointConstraint, ...] = (
            tuple(self._space.hanging_constraints)
            if self.enforce_hanging_constraints
            else ()
        )
        if constraints is not None:
            raw_new_c = tuple(constraints)
            if hang_mpcs_upd:
                hang_set_u = set(hang_mpcs_upd)
                new_user_c = tuple(
                    c
                    for c in raw_new_c
                    if not (isinstance(c, MultiPointConstraint) and c in hang_set_u)
                )
                new_c = (*hang_mpcs_upd, *new_user_c)
            else:
                new_user_c = raw_new_c
                new_c = raw_new_c
            loc_cc = not _constraints_equal(new_c, self.constraints)
            constraints_changed = any(
                bool(f) for f in _allgather_pyobj(self._comm, loc_cc)
            )
            if constraints_changed:
                self._user_constraints = new_user_c
                self.constraints = new_c

        any_constraints = any(
            int(cnt) > 0
            for cnt in _allgather_pyobj(
                self._comm,
                len(self.constraints) + len(self._dirichlet.global_trace_mpcs),
            )
        )
        had_constraints = self._constraint_plan is not None
        if constraints_changed or (any_constraints and dir_updated) or (had_constraints != any_constraints):
            prev_dof_part = self._space.dof_partition
            self._constraint_plan = (
                DistributedConstraintPlan.from_bcs(
                    self._space,
                    self._dirichlet,
                    self._user_constraints,
                    hanging_constraints=hang_mpcs_upd,
                    constraints_are_global=self._constraints_are_global,
                    extra_part_dof_blocks=[
                        c.elem_dofs_np for c in self._adapted_contributions
                    ],
                )
                if any_constraints
                else None
            )
            self._rebuild_csr_plans()
            if self._space.dof_partition is not prev_dof_part:
                # Re-accumulate loads if dof_partition halo expanded for off-rank M_dir
                self._neumann_load_owned = assemble_distributed_external_load(
                    self._space, body_force=None, compiled_neumann_bcs=self._neumann
                )
                self._external_load_owned = assemble_distributed_external_load(
                    self._space,
                    body_force=self.body_force,
                    compiled_neumann_bcs=self._neumann,
                )
            self._jit_cache.clear()
        elif mask_changed or dir_updated or neu_updated or body_updated:
            self._jit_cache.clear()

        self._operator_cache.clear()
        self._surrogate_problem_cache.clear()
        self._sync_collective_flags()
        if self.initializer is not None:
            self._ensure_surrogate_problem_built(self.initializer)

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
        include_overlap: bool = True,
    ) -> tuple[DistributedCSRMatrix, jax.Array]:
        """Assemble constrained distributed linear system ``(K, rhs_owned)`` on GPU."""
        p = self._orig_physics.default_params() if params is None else params
        bp = self._resolve_basis_params(basis_params)
        use_def_q = quad_params is None
        qp = (
            None
            if use_def_q
            else self._normalize_batch_param_pytree(
                quad_params, self._default_quad_params
            )
        )
        cp = self._resolve_contrib_params(contrib_params)
        st = self.init_state() if (self._effective_is_stateful and state is None) else state
        cst = self._resolve_contrib_states(contrib_states)
        ext_load, f_b = self._compute_loads(
            qp,
            use_default_quad=use_def_q,
            vertices=vertices,
            neumann_values=neumann_values,
        )
        u_own = self._normalize_u0_owned(u)
        csr_plan = (
            self._csr_plan_overlap if include_overlap else self._csr_plan_no_overlap
        )
        assert csr_plan is not None

        if self._constraint_plan is not None:
            cp_plan = self._constraint_plan
            assert self._csr_plan_no_overlap is not None
            g_own = self._compute_constraint_offset_owned(dirichlet_values, vertices)
            if self._effective_is_linear and not self._effective_is_stateful:
                K_raw = assemble_distributed_tangent_csr(
                    self._space,
                    self._adapted_physics,
                    None,
                    p,
                    self._csr_plan_no_overlap,
                    owned_constrained_mask=None,
                    state=st,
                    basis_params=bp,
                    quad_params=qp,
                    interior_body_load=f_b,
                    adapted_contributions=self._adapted_contributions,
                    contrib_params=cp,
                    contrib_states=cst,
                    vertices=vertices,
                )
                K_red = cp_plan.reduce_csr(K_raw, include_overlap=include_overlap)
                rhs_base = ext_load - assemble_distributed_internal_residual(
                    self._space,
                    self._adapted_physics,
                    g_own,
                    p,
                    state=st,
                    basis_params=bp,
                    quad_params=qp,
                    interior_body_load=f_b,
                    adapted_contributions=self._adapted_contributions,
                    contrib_params=cp,
                    contrib_states=cst,
                    vertices=vertices,
                )
                return K_red, cp_plan.restrict_residual(rhs_base)

            u_vec = g_own if u_own is None else u_own
            K_raw = assemble_distributed_tangent_csr(
                self._space,
                self._adapted_physics,
                u_vec,
                p,
                self._csr_plan_no_overlap,
                owned_constrained_mask=None,
                state=st,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                adapted_contributions=self._adapted_contributions,
                contrib_params=cp,
                contrib_states=cst,
                vertices=vertices,
            )
            K_red = cp_plan.reduce_csr(K_raw, include_overlap=include_overlap)
            r_full = assemble_distributed_residual(
                self._space,
                self._adapted_physics,
                u_vec,
                p,
                external_load_owned=ext_load,
                state=st,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                adapted_contributions=self._adapted_contributions,
                contrib_params=cp,
                contrib_states=cst,
                vertices=vertices,
            )
            return K_red, -cp_plan.restrict_residual(r_full)

        mask = self._dirichlet.owned_constrained_mask
        g_own = self._compute_dirichlet_values_owned(dirichlet_values, vertices)
        g_masked = jnp.where(mask, g_own, 0.0)

        if self._effective_is_linear and not self._effective_is_stateful:
            K_bc = assemble_distributed_tangent_csr(
                self._space,
                self._adapted_physics,
                None,
                p,
                csr_plan,
                owned_constrained_mask=mask,
                state=st,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                adapted_contributions=self._adapted_contributions,
                contrib_params=cp,
                contrib_states=cst,
                vertices=vertices,
            )
            if (
                not self._has_condensed_interior
                and not self._has_contributions
                and dirichlet_values is None
                and not self._has_nonzero_dirichlet
            ):
                rhs_free = ext_load
            else:
                rhs_free = ext_load - assemble_distributed_internal_residual(
                    self._space,
                    self._adapted_physics,
                    g_masked,
                    p,
                    state=st,
                    basis_params=bp,
                    quad_params=qp,
                    interior_body_load=f_b,
                    adapted_contributions=self._adapted_contributions,
                    contrib_params=cp,
                    contrib_states=cst,
                    vertices=vertices,
                )
            return K_bc, jnp.where(mask, g_masked, rhs_free)

        u_vec = g_masked if u_own is None else jnp.where(mask, g_masked, u_own)
        K_bc = assemble_distributed_tangent_csr(
            self._space,
            self._adapted_physics,
            u_vec,
            p,
            csr_plan,
            owned_constrained_mask=mask,
            state=st,
            basis_params=bp,
            quad_params=qp,
            interior_body_load=f_b,
            adapted_contributions=self._adapted_contributions,
            contrib_params=cp,
            contrib_states=cst,
            vertices=vertices,
        )
        r_raw = assemble_distributed_residual(
            self._space,
            self._adapted_physics,
            u_vec,
            p,
            external_load_owned=ext_load,
            state=st,
            basis_params=bp,
            quad_params=qp,
            interior_body_load=f_b,
            adapted_contributions=self._adapted_contributions,
            contrib_params=cp,
            contrib_states=cst,
            vertices=vertices,
        )
        r_bc = jnp.where(mask, u_vec - g_masked, r_raw)
        return K_bc, -r_bc


    # ------------------------------------------------------------------
    # Pure-Functional Distributed Solver Cores (100% JIT, AD, & scan safe)
    # ------------------------------------------------------------------

    def _assemble_tangent_csr_lockstep(
        self,
        u_owned: jax.Array | None,
        p: Any,
        csr_plan: DistributedAssemblyPlan,
        *,
        owned_constrained_mask: jax.Array | None = None,
        state: Any = None,
        basis_params: Any = None,
        quad_params: Any = None,
        interior_body_load: jax.Array | tuple[jax.Array, ...] | None = None,
        contrib_params: Sequence[Any] = (),
        contrib_states: Sequence[Any] = (),
        vertices: jax.Array | None = None,
        extra_fence: jax.Array | None = None,
    ) -> DistributedCSRMatrix:
        """Assemble distributed tangent CSR while keeping JVP/VJP collectives in SPMD lockstep."""
        z_t = _zero_inexact_tree_touch(
            (
                u_owned,
                p,
                state,
                basis_params,
                quad_params,
                interior_body_load,
                contrib_params,
                contrib_states,
                vertices,
            )
        )
        if extra_fence is not None:
            z_all = z_t + extra_fence.astype(jnp.float64)
            p_eff = _attach_zero_touch_to_tree(p, extra_fence.astype(jnp.float64))
        else:
            z_all = z_t
            p_eff = p
        u_eff = None if u_owned is None else (u_owned + z_all.astype(u_owned.dtype))
        elem_blocks = assemble_distributed_element_stiffness_blocks(
            self._space,
            self._adapted_physics,
            u_eff,
            p_eff,
            state=state,
            basis_params=basis_params,
            quad_params=quad_params,
            interior_body_load=interior_body_load,
            adapted_contributions=self._adapted_contributions,
            contrib_params=contrib_params,
            contrib_states=contrib_states,
            vertices=vertices,
        )
        elem_blocks = tuple(blk + z_all.astype(blk.dtype) for blk in elem_blocks)
        return assemble_distributed_csr(
            elem_blocks,
            csr_plan,
            self._comm,
            owned_constrained_mask=owned_constrained_mask,
        )

    def _assemble_internal_residual_lockstep(
        self,
        u_owned: jax.Array,
        p: Any,
        *,
        state: Any = None,
        basis_params: Any = None,
        quad_params: Any = None,
        interior_body_load: jax.Array | tuple[jax.Array, ...] | None = None,
        contrib_params: Sequence[Any] = (),
        contrib_states: Sequence[Any] = (),
        vertices: jax.Array | None = None,
    ) -> jax.Array:
        """Assemble distributed internal residual with guaranteed SPMD JVP/VJP halo lockstep."""
        z_t = _zero_inexact_tree_touch(
            (
                u_owned,
                p,
                state,
                basis_params,
                quad_params,
                interior_body_load,
                contrib_params,
                contrib_states,
                vertices,
            )
        )
        r_int = assemble_distributed_internal_residual(
            self._space,
            self._adapted_physics,
            u_owned + z_t.astype(u_owned.dtype),
            p,
            state=state,
            basis_params=basis_params,
            quad_params=quad_params,
            interior_body_load=interior_body_load,
            adapted_contributions=self._adapted_contributions,
            contrib_params=contrib_params,
            contrib_states=contrib_states,
            vertices=vertices,
        )
        r_sg = jax.lax.stop_gradient(r_int)
        r_cond = jnp.sum(r_sg * r_sg) != jnp.asarray(-1.0, dtype=r_int.dtype)
        r_fenced = jnp.where(r_cond, r_int, jnp.zeros_like(r_int))
        return r_fenced + z_t

    def _assemble_residual_lockstep(
        self,
        u_owned: jax.Array,
        p: Any,
        *,
        external_load_owned: jax.Array,
        state: Any = None,
        basis_params: Any = None,
        quad_params: Any = None,
        interior_body_load: jax.Array | tuple[jax.Array, ...] | None = None,
        contrib_params: Sequence[Any] = (),
        contrib_states: Sequence[Any] = (),
        vertices: jax.Array | None = None,
    ) -> jax.Array:
        r_int = self._assemble_internal_residual_lockstep(
            u_owned,
            p,
            state=state,
            basis_params=basis_params,
            quad_params=quad_params,
            interior_body_load=interior_body_load,
            contrib_params=contrib_params,
            contrib_states=contrib_states,
            vertices=vertices,
        )
        return r_int - external_load_owned

    def _update_states_lockstep(
        self,
        u_sol: jax.Array,
        st_old: Any,
        cst_old: tuple[Any, ...],
        p: Any,
        bp: Any,
        qp: Any,
        cp: tuple[Any, ...],
        f_b: jax.Array | tuple[jax.Array, ...],
        vertices: jax.Array | None,
    ) -> tuple[jax.Array, Any, tuple[Any, ...]]:
        """Update bulk and contribution internal states via a single lockstep halo exchange."""
        if not self._effective_is_stateful:
            return u_sol, None, tuple(None for _ in self._adapted_contributions)

        z_in = _zero_inexact_tree_touch(
            (u_sol, st_old, cst_old, p, bp, qp, cp, f_b, vertices)
        )
        u_work = u_sol + z_in.astype(u_sol.dtype)
        u_part = self._space.owned_to_part_local(u_work)
        z_upart = _make_hlo_zero_fence(u_part, jnp.float64) + _ad_zero_touch_scalar(
            u_part
        )
        u_work = u_work + z_upart.astype(u_work.dtype)

        if self._has_stateful_physics:
            u_ls_st = self._space.part_local_to_space_dofs(u_part)
            st_raw = update_subdomain_quadrature_state(
                self._space,
                self._adapted_physics,
                u_work,
                st_old,
                p,
                u_local_space=u_ls_st,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                vertices=vertices,
            )
            st_new: Any = _attach_zero_touch_to_tree(st_raw, z_upart + z_in)
        else:
            st_new = None

        if self._has_stateful_contributions:
            cst_raw = self._update_contrib_states(
                u_work, cst_old, cp, u_part_local=u_part
            )
            cst_new: tuple[Any, ...] = _attach_zero_touch_to_tree(
                cst_raw, z_upart + z_in
            )
        else:
            cst_new = tuple(None for _ in self._adapted_contributions)

        return u_work, st_new, cst_new

    def _mf_diag_and_blocks(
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
        """Compute owned diagonal and nodal blocks in strict SPMD lockstep across ranks."""
        if (
            not self._global_is_petrov_galerkin
            and not self._space.global_has_uncondensed_bubbles
        ):
            return assemble_distributed_diag_and_nodal_blocks(
                self._space,
                self._adapted_physics,
                u_eff,
                p_in,
                owned_constrained_mask=mask,
                state=st_in,
                basis_params=bp_in,
                quad_params=qp_in,
                interior_body_load=f_b_in,
                adapted_contributions=self._adapted_contributions,
                contrib_params=cp_in,
                contrib_states=cst_in,
                vertices=vertices,
            )

        K_blocks = assemble_distributed_element_stiffness_blocks(
            self._space,
            self._adapted_physics,
            u_eff,
            p_in,
            state=st_in,
            basis_params=bp_in,
            quad_params=qp_in,
            interior_body_load=f_b_in,
            adapted_contributions=self._adapted_contributions,
            contrib_params=cp_in,
            contrib_states=cst_in,
            vertices=vertices,
        )
        dof_blocks = [
            *self._space.partition_dof_blocks(),
            *(c.elem_dofs_np for c in self._adapted_contributions),
        ]
        n_part = self._space.n_owned + self._space.n_halo
        diag_part = jnp.zeros((n_part,), dtype=jnp.float64)
        for edofs_np, K_e in zip(dof_blocks, K_blocks):
            if edofs_np.size == 0:
                continue
            with jax.ensure_compile_time_eval():
                edofs_j = jnp.asarray(edofs_np, dtype=jnp.int32)
            diag_part = diag_part.at[edofs_j].add(jnp.diagonal(K_e, axis1=1, axis2=2))
        diag_owned = self._space.accumulate_part_local_to_owned(diag_part)
        if mask is not None:
            diag_owned = jnp.where(jnp.asarray(mask, dtype=jnp.bool_), 1.0, diag_owned)
        return diag_owned, None

    def _solve_linear_standard_core(
        self,
        cfg: DistributedSolverConfig,
        p: Any,
        bp: Any,
        qp: Any,
        cp: tuple[Any, ...],
        ext_load: jax.Array,
        f_b: jax.Array | tuple[jax.Array, ...],
        g_owned: jax.Array,
        mask: jax.Array,
        x0: jax.Array | None,
        vertices: jax.Array | None,
        *,
        skip_dirichlet_lift: bool = False,
    ) -> tuple[jax.Array, LinearSolveInfo]:
        sym = self._effective_is_symmetric
        blk_size = self._effective_block_size()
        g_masked = jnp.where(mask, g_owned, 0.0)
        x0_lift = None if x0 is None else jnp.where(mask, 0.0, x0 - g_masked)

        if skip_dirichlet_lift and not self._has_condensed_interior:
            rhs_free = ext_load
        else:
            rhs_free = ext_load - self._assemble_internal_residual_lockstep(
                g_masked,
                p,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                contrib_params=cp,
                vertices=vertices,
            )
        b_lift = jnp.where(mask, 0.0, rhs_free)

        if cfg.backend == "petsc":
            if cfg.operator != "csr":
                raise TypeError(
                    "Distributed PETSc linear solver requires operator='csr', "
                    f"got operator={cfg.operator!r}."
                )
            assert self._csr_plan_no_overlap is not None
            K_bc = self._assemble_tangent_csr_lockstep(
                None,
                p,
                self._csr_plan_no_overlap,
                owned_constrained_mask=mask,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                contrib_params=cp,
                vertices=vertices,
            )
            petsc_cfg = cfg.to_petsc_config(symmetric=sym)
            du, info = solve_distributed_petsc_linear(
                K_bc,
                b_lift,
                self._space.dof_partition,
                self._comm,
                petsc_cfg,
                x0=x0_lift,
                symmetric=sym,
                petsc_module=cfg.petsc_module,
            )
            return jnp.where(mask, g_masked, du), info

        dist_lin_cfg = cfg.to_distributed_linear_config()
        if cfg.operator == "csr":
            csr_plan = self._select_csr_plan(cfg)
            K_bc = self._assemble_tangent_csr_lockstep(
                None,
                p,
                csr_plan,
                owned_constrained_mask=mask,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                contrib_params=cp,
                vertices=vertices,
            )
            du, info = solve_distributed_linear(
                K_bc,
                b_lift,
                self._space.dof_partition,
                self._comm,
                dist_lin_cfg,
                x0=x0_lift,
                symmetric=sym,
                block_size=blk_size,
                constrained_mask=mask,
                transpose_matvec=K_bc.rmatvec,
            )
            return jnp.where(mask, g_masked, du), info

        empty_cst = tuple(None for _ in self._adapted_contributions)
        mf_op = make_distributed_matrix_free_operator(
            self._space,
            self._adapted_physics,
            None,
            p,
            owned_constrained_mask=mask,
            basis_params=bp,
            quad_params=qp,
            interior_body_load=f_b,
            adapted_contributions=self._adapted_contributions,
            contrib_params=cp,
            contrib_states=empty_cst,
            vertices=vertices,
        )
        p_name = dist_lin_cfg.preconditioner.strip().lower()
        diag, nodal_blocks = (
            self._mf_diag_and_blocks(
                None,
                p,
                bp,
                f_b,
                None,
                cp,
                empty_cst,
                mask,
                qp_in=qp,
                vertices=vertices,
            )
            if p_name in ("auto", "jacobi", "block_jacobi")
            else (None, None)
        )
        eff_cfg = (
            DistributedLinearSolverConfig(
                method=dist_lin_cfg.method,
                preconditioner="jacobi",
                rtol=dist_lin_cfg.rtol,
                atol=dist_lin_cfg.atol,
                max_iter=dist_lin_cfg.max_iter,
                gmres_restart=dist_lin_cfg.gmres_restart,
            )
            if (p_name == "block_jacobi" and nodal_blocks is None)
            else dist_lin_cfg
        )
        du, info = solve_distributed_linear(
            mf_op,
            b_lift,
            self._space.dof_partition,
            self._comm,
            eff_cfg,
            x0=x0_lift,
            symmetric=sym,
            block_size=blk_size if nodal_blocks is not None else 1,
            diag=diag,
            nodal_blocks=nodal_blocks,
            constrained_mask=mask,
        )
        return jnp.where(mask, g_masked, du), info

    def _solve_linear_constrained_core(
        self,
        cfg: DistributedSolverConfig,
        p: Any,
        bp: Any,
        qp: Any,
        cp: tuple[Any, ...],
        ext_load: jax.Array,
        f_b: jax.Array | tuple[jax.Array, ...],
        g_owned: jax.Array,
        x0: jax.Array | None,
        vertices: jax.Array | None,
    ) -> tuple[jax.Array, LinearSolveInfo]:
        assert self._constraint_plan is not None
        cp_plan = self._constraint_plan
        if self._n_reduced_global == 0:
            return g_owned, _zero_dist_linear_info()

        sym = self._effective_is_symmetric
        x0_red = None if x0 is None else cp_plan.reduce_initial_guess(x0)
        rhs_base = ext_load - self._assemble_internal_residual_lockstep(
            g_owned,
            p,
            basis_params=bp,
            quad_params=qp,
            interior_body_load=f_b,
            contrib_params=cp,
            vertices=vertices,
        )
        b_red = cp_plan.restrict_residual(rhs_base)

        if cfg.backend == "petsc":
            if cfg.operator != "csr":
                raise TypeError(
                    "Distributed PETSc linear solver requires operator='csr', "
                    f"got operator={cfg.operator!r}."
                )
            assert self._csr_plan_no_overlap is not None
            K_raw = self._assemble_tangent_csr_lockstep(
                None,
                p,
                self._csr_plan_no_overlap,
                owned_constrained_mask=None,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                contrib_params=cp,
                vertices=vertices,
            )
            K_red = cp_plan.reduce_csr(K_raw, include_overlap=False)
            petsc_cfg = cfg.to_petsc_config(symmetric=sym)
            u_red, info = solve_distributed_petsc_linear(
                K_red,
                b_red,
                cp_plan.reduced_partition,
                self._comm,
                petsc_cfg,
                x0=x0_red,
                symmetric=sym,
                petsc_module=cfg.petsc_module,
            )
            return cp_plan.prolongate(u_red, g_owned=g_owned), info

        dist_lin_cfg = cfg.to_distributed_linear_config()
        p_low = dist_lin_cfg.preconditioner.strip().lower()
        if cfg.operator == "csr":
            assert self._csr_plan_no_overlap is not None
            need_ov = p_low in ("additive_schwarz", "ras")
            K_raw = self._assemble_tangent_csr_lockstep(
                None,
                p,
                self._csr_plan_no_overlap,
                owned_constrained_mask=None,
                basis_params=bp,
                quad_params=qp,
                interior_body_load=f_b,
                contrib_params=cp,
                vertices=vertices,
            )
            K_red = cp_plan.reduce_csr(K_raw, include_overlap=need_ov)
            u_red, info = solve_distributed_linear(
                K_red,
                b_red,
                cp_plan.reduced_partition,
                self._comm,
                dist_lin_cfg,
                x0=x0_red,
                symmetric=sym,
                block_size=1,
                transpose_matvec=K_red.rmatvec,
            )
            return cp_plan.prolongate(u_red, g_owned=g_owned), info

        empty_cst = tuple(None for _ in self._adapted_contributions)
        mf_op = make_distributed_matrix_free_operator(
            self._space,
            self._adapted_physics,
            None,
            p,
            owned_constrained_mask=None,
            basis_params=bp,
            quad_params=qp,
            interior_body_load=f_b,
            adapted_contributions=self._adapted_contributions,
            contrib_params=cp,
            contrib_states=empty_cst,
            vertices=vertices,
        )
        red_mv = cp_plan.reduce_matvec(mf_op.matvec)
        diag_red = None
        if p_low in ("auto", "jacobi", "block_jacobi"):
            diag_full, _ = self._mf_diag_and_blocks(
                None,
                p,
                bp,
                f_b,
                None,
                cp,
                empty_cst,
                None,
                qp_in=qp,
                vertices=vertices,
            )
            diag_red = cp_plan.reduce_diagonal(diag_full)
        eff_cfg = (
            DistributedLinearSolverConfig(
                method=dist_lin_cfg.method,
                preconditioner="jacobi",
                rtol=dist_lin_cfg.rtol,
                atol=dist_lin_cfg.atol,
                max_iter=dist_lin_cfg.max_iter,
                gmres_restart=dist_lin_cfg.gmres_restart,
            )
            if p_low == "block_jacobi"
            else dist_lin_cfg
        )
        u_red, info = solve_distributed_linear(
            red_mv,
            b_red,
            cp_plan.reduced_partition,
            self._comm,
            eff_cfg,
            x0=x0_red,
            symmetric=sym,
            block_size=1,
            diag=diag_red,
        )
        return cp_plan.prolongate(u_red, g_owned=g_owned), info

    def _solve_nonlinear_standard_core(
        self,
        cfg: DistributedSolverConfig,
        p: Any,
        bp: Any,
        qp: Any,
        cp: tuple[Any, ...],
        u0: jax.Array | None,
        ext_load: jax.Array,
        f_b: jax.Array | tuple[jax.Array, ...],
        g_owned: jax.Array,
        mask: jax.Array,
        st_old: Any,
        cst_old: tuple[Any, ...],
        vertices: jax.Array | None,
        *,
        use_picard: bool = False,
    ) -> tuple[jax.Array, NonlinearSolveInfo, Any, tuple[Any, ...]]:
        sym = self._effective_is_symmetric
        blk_size = self._effective_block_size()
        g_masked = jnp.where(mask, g_owned, 0.0)
        u0_raw = self._space.zeros_owned() if u0 is None else u0
        u0_proj = jnp.where(mask, g_masked, u0_raw)

        def residual_bc(u_in: jax.Array, bundle: Any) -> jax.Array:
            p_a, bp_a, qp_a, cp_a, st_a, cst_a, ext_a, fb_a, g_a, mask_a, verts_a = (
                bundle
            )
            z_b = _zero_inexact_tree_touch(bundle)
            u_eff = jnp.where(mask_a, g_a, u_in) + z_b.astype(u_in.dtype)
            r_raw = self._assemble_residual_lockstep(
                u_eff,
                p_a,
                external_load_owned=ext_a,
                state=st_a,
                basis_params=bp_a,
                quad_params=qp_a,
                interior_body_load=fb_a,
                contrib_params=cp_a,
                contrib_states=cst_a,
                vertices=verts_a,
            )
            return jnp.where(mask_a, u_in - g_a, r_raw) + z_b.astype(u_in.dtype)

        bundle = (
            p,
            bp,
            qp,
            cp,
            st_old,
            cst_old,
            ext_load,
            f_b,
            g_masked,
            mask,
            vertices,
        )

        if cfg.backend == "petsc":
            if cfg.operator != "csr":
                raise TypeError(
                    "Distributed PETSc SNES solver requires operator='csr', "
                    f"got operator={cfg.operator!r}."
                )
            assert self._csr_plan_no_overlap is not None

            def jacobian_csr_fn(u_in: jax.Array, bnd: Any) -> DistributedCSRMatrix:
                (
                    p_a,
                    bp_a,
                    qp_a,
                    cp_a,
                    st_a,
                    cst_a,
                    _,
                    fb_a,
                    g_a,
                    mask_a,
                    verts_a,
                ) = bnd
                z_b = _zero_inexact_tree_touch(bnd)
                u_eff = jnp.where(mask_a, g_a, u_in) + z_b.astype(u_in.dtype)
                assert self._csr_plan_no_overlap is not None
                return self._assemble_tangent_csr_lockstep(
                    u_eff,
                    p_a,
                    self._csr_plan_no_overlap,
                    owned_constrained_mask=mask_a,
                    state=st_a,
                    basis_params=bp_a,
                    quad_params=qp_a,
                    interior_body_load=fb_a,
                    contrib_params=cp_a,
                    contrib_states=cst_a,
                    vertices=verts_a,
                )

            petsc_cfg = cfg.to_petsc_config(symmetric=sym)
            u_sol, info = solve_distributed_petsc_snes(
                residual_bc,
                jacobian_csr_fn,
                u0_proj,
                self._space.dof_partition,
                self._comm,
                params=bundle,
                config=petsc_cfg,
                symmetric=sym,
                replicated_params=False,
                petsc_module=cfg.petsc_module,
            )
        else:
            dist_lin_cfg = cfg.to_distributed_linear_config()
            is_csr = cfg.operator == "csr"
            csr_plan = self._select_csr_plan(cfg) if is_csr else None
            p_low = dist_lin_cfg.preconditioner.strip().lower()

            def linear_step_fn(
                u_in: jax.Array,
                bnd: Any,
                rhs: jax.Array,
                *,
                transpose: bool = False,
            ) -> tuple[jax.Array, LinearSolveInfo]:
                (
                    p_a,
                    bp_a,
                    qp_a,
                    cp_a,
                    st_a,
                    cst_a,
                    _,
                    fb_a,
                    g_a,
                    mask_a,
                    verts_a,
                ) = bnd
                rhs_fence = _make_hlo_zero_fence(rhs, u_in.dtype)
                u_eff = jnp.where(mask_a, g_a, u_in) + rhs_fence
                if is_csr:
                    assert csr_plan is not None
                    K_bc = self._assemble_tangent_csr_lockstep(
                        u_eff,
                        p_a,
                        csr_plan,
                        owned_constrained_mask=mask_a,
                        state=st_a,
                        basis_params=bp_a,
                        quad_params=qp_a,
                        interior_body_load=fb_a,
                        contrib_params=cp_a,
                        contrib_states=cst_a,
                        vertices=verts_a,
                        extra_fence=rhs_fence,
                    )
                    if transpose and not sym:
                        prec_obj = build_distributed_jax_preconditioner(
                            dist_lin_cfg.preconditioner,
                            K_bc,
                            self._space.dof_partition,
                            self._comm,
                            block_size=blk_size,
                            constrained_mask=mask_a,
                        )
                        return solve_distributed_linear(
                            K_bc.rmatvec,
                            rhs,
                            self._space.dof_partition,
                            self._comm,
                            dist_lin_cfg,
                            preconditioner=prec_obj.apply_transpose,
                            symmetric=False,
                            block_size=blk_size,
                            constrained_mask=mask_a,
                            transpose_matvec=K_bc.matvec,
                        )
                    return solve_distributed_linear(
                        K_bc,
                        rhs,
                        self._space.dof_partition,
                        self._comm,
                        dist_lin_cfg,
                        symmetric=sym,
                        block_size=blk_size,
                        constrained_mask=mask_a,
                        transpose_matvec=K_bc.rmatvec,
                    )

                mf_op = make_distributed_matrix_free_operator(
                    self._space,
                    self._adapted_physics,
                    u_eff,
                    p_a,
                    owned_constrained_mask=mask_a,
                    state=st_a,
                    basis_params=bp_a,
                    quad_params=qp_a,
                    interior_body_load=fb_a,
                    adapted_contributions=self._adapted_contributions,
                    contrib_params=cp_a,
                    contrib_states=cst_a,
                    vertices=verts_a,
                )
                diag, nodal_blocks = (
                    self._mf_diag_and_blocks(
                        u_eff,
                        p_a,
                        bp_a,
                        fb_a,
                        st_a,
                        cp_a,
                        cst_a,
                        mask_a,
                        qp_in=qp_a,
                        vertices=verts_a,
                    )
                    if p_low in ("auto", "jacobi", "block_jacobi")
                    else (None, None)
                )
                eff_cfg = (
                    DistributedLinearSolverConfig(
                        method=dist_lin_cfg.method,
                        preconditioner="jacobi",
                        rtol=dist_lin_cfg.rtol,
                        atol=dist_lin_cfg.atol,
                        max_iter=dist_lin_cfg.max_iter,
                        gmres_restart=dist_lin_cfg.gmres_restart,
                    )
                    if (p_low == "block_jacobi" and nodal_blocks is None)
                    else dist_lin_cfg
                )
                if transpose and not sym:
                    prec_mf = build_distributed_jax_preconditioner(
                        eff_cfg.preconditioner,
                        mf_op,
                        self._space.dof_partition,
                        self._comm,
                        block_size=blk_size if nodal_blocks is not None else 1,
                        diag=diag,
                        nodal_blocks=nodal_blocks,
                        constrained_mask=mask_a,
                    )
                    return solve_distributed_linear(
                        mf_op.rmatvec,
                        rhs,
                        self._space.dof_partition,
                        self._comm,
                        eff_cfg,
                        preconditioner=prec_mf.apply_transpose,
                        symmetric=False,
                        block_size=blk_size if nodal_blocks is not None else 1,
                        constrained_mask=mask_a,
                        transpose_matvec=mf_op.matvec,
                    )
                return solve_distributed_linear(
                    mf_op,
                    rhs,
                    self._space.dof_partition,
                    self._comm,
                    eff_cfg,
                    symmetric=sym,
                    block_size=blk_size if nodal_blocks is not None else 1,
                    diag=diag,
                    nodal_blocks=nodal_blocks,
                    constrained_mask=mask_a,
                )

            if use_picard:
                pic_cfg = cfg.to_distributed_picard_config(symmetric=sym)
                adj_prec_fn = None
                if is_csr:
                    assert csr_plan is not None

                    def adj_prec_fn(
                        u_star: jax.Array, bnd: Any, *, transpose: bool = False
                    ) -> Any:
                        (
                            p_a,
                            bp_a,
                            qp_a,
                            cp_a,
                            st_a,
                            cst_a,
                            _,
                            fb_a,
                            g_a,
                            mask_a,
                            verts_a,
                        ) = bnd
                        u_eff = jnp.where(mask_a, g_a, u_star)
                        assert csr_plan is not None
                        K_bc = self._assemble_tangent_csr_lockstep(
                            u_eff,
                            p_a,
                            csr_plan,
                            owned_constrained_mask=mask_a,
                            state=st_a,
                            basis_params=bp_a,
                            quad_params=qp_a,
                            interior_body_load=fb_a,
                            contrib_params=cp_a,
                            contrib_states=cst_a,
                            vertices=verts_a,
                        )
                        p_obj = build_distributed_jax_preconditioner(
                            dist_lin_cfg.preconditioner,
                            K_bc,
                            self._space.dof_partition,
                            self._comm,
                            block_size=blk_size,
                            constrained_mask=mask_a,
                        )
                        return p_obj.apply_transpose if transpose else p_obj.apply

                u_sol, info = distributed_picard_solve(
                    residual_bc,
                    linear_step_fn,
                    u0_proj,
                    self._comm,
                    params=bundle,
                    config=pic_cfg,
                    adjoint_preconditioner_fn=adj_prec_fn,
                    symmetric=sym,
                    replicated_params=False,
                )
            else:
                nl_cfg = cfg.to_distributed_nonlinear_config(symmetric=sym)
                u_sol, info = distributed_newton_solve(
                    residual_bc,
                    linear_step_fn,
                    u0_proj,
                    self._comm,
                    params=bundle,
                    config=nl_cfg,
                    symmetric=sym,
                    replicated_params=False,
                )

        u_sol, st_new, cst_new = self._update_states_lockstep(
            u_sol, st_old, cst_old, p, bp, qp, cp, f_b, vertices
        )
        return u_sol, info, st_new, cst_new

    def _solve_nonlinear_constrained_core(
        self,
        cfg: DistributedSolverConfig,
        p: Any,
        bp: Any,
        qp: Any,
        cp: tuple[Any, ...],
        u0: jax.Array | None,
        ext_load: jax.Array,
        f_b: jax.Array | tuple[jax.Array, ...],
        g_owned: jax.Array,
        st_old: Any,
        cst_old: tuple[Any, ...],
        vertices: jax.Array | None,
    ) -> tuple[jax.Array, NonlinearSolveInfo, Any, tuple[Any, ...]]:
        assert self._constraint_plan is not None
        cp_plan = self._constraint_plan
        if self._n_reduced_global == 0:
            u_g0, st_new0, cst_new0 = self._update_states_lockstep(
                g_owned, st_old, cst_old, p, bp, qp, cp, f_b, vertices
            )
            return u_g0, _zero_dist_nonlinear_info(), st_new0, cst_new0

        sym = self._effective_is_symmetric
        u0_full = self._space.zeros_owned() if u0 is None else u0
        u0_red = cp_plan.reduce_initial_guess(u0_full)

        def residual_red(u_r: jax.Array, bundle: Any) -> jax.Array:
            p_a, bp_a, qp_a, cp_a, st_a, cst_a, ext_a, fb_a, g_a, verts_a = bundle
            z_b = _zero_inexact_tree_touch(bundle)
            u_full = cp_plan.prolongate(u_r, g_owned=g_a) + z_b.astype(u_r.dtype)
            r_full = self._assemble_residual_lockstep(
                u_full,
                p_a,
                external_load_owned=ext_a,
                state=st_a,
                basis_params=bp_a,
                quad_params=qp_a,
                interior_body_load=fb_a,
                contrib_params=cp_a,
                contrib_states=cst_a,
                vertices=verts_a,
            )
            return cp_plan.restrict_residual(r_full) + z_b.astype(u_r.dtype)

        bundle = (p, bp, qp, cp, st_old, cst_old, ext_load, f_b, g_owned, vertices)

        if cfg.backend == "petsc":
            if cfg.operator != "csr":
                raise TypeError(
                    "Distributed PETSc SNES solver requires operator='csr', "
                    f"got operator={cfg.operator!r}."
                )
            assert self._csr_plan_no_overlap is not None

            def jacobian_red_fn(u_r: jax.Array, bnd: Any) -> DistributedCSRMatrix:
                p_a, bp_a, qp_a, cp_a, st_a, cst_a, _, fb_a, g_a, verts_a = bnd
                u_full = cp_plan.prolongate(u_r, g_owned=g_a)
                assert self._csr_plan_no_overlap is not None
                K_raw = self._assemble_tangent_csr_lockstep(
                    u_full,
                    p_a,
                    self._csr_plan_no_overlap,
                    owned_constrained_mask=None,
                    state=st_a,
                    basis_params=bp_a,
                    quad_params=qp_a,
                    interior_body_load=fb_a,
                    contrib_params=cp_a,
                    contrib_states=cst_a,
                    vertices=verts_a,
                )
                return cp_plan.reduce_csr(K_raw, include_overlap=False)

            petsc_cfg = cfg.to_petsc_config(symmetric=sym)
            u_red_star, info = solve_distributed_petsc_snes(
                residual_red,
                jacobian_red_fn,
                u0_red,
                cp_plan.reduced_partition,
                self._comm,
                params=bundle,
                config=petsc_cfg,
                symmetric=sym,
                replicated_params=False,
                petsc_module=cfg.petsc_module,
            )
        else:
            dist_lin_cfg = cfg.to_distributed_linear_config()
            p_low = dist_lin_cfg.preconditioner.strip().lower()
            is_csr = cfg.operator == "csr"
            need_ov = p_low in ("additive_schwarz", "ras")

            def tangent_solve_red(
                u_r: jax.Array,
                bnd: Any,
                rhs: jax.Array,
                *,
                transpose: bool = False,
            ) -> tuple[jax.Array, LinearSolveInfo]:
                p_a, bp_a, qp_a, cp_a, st_a, cst_a, _, fb_a, g_a, verts_a = bnd
                rhs_fence = _make_hlo_zero_fence(rhs, u_r.dtype)
                u_full = cp_plan.prolongate(u_r, g_owned=g_a) + rhs_fence
                if is_csr:
                    assert self._csr_plan_no_overlap is not None
                    K_raw = self._assemble_tangent_csr_lockstep(
                        u_full,
                        p_a,
                        self._csr_plan_no_overlap,
                        owned_constrained_mask=None,
                        state=st_a,
                        basis_params=bp_a,
                        quad_params=qp_a,
                        interior_body_load=fb_a,
                        contrib_params=cp_a,
                        contrib_states=cst_a,
                        vertices=verts_a,
                        extra_fence=rhs_fence,
                    )
                    K_red = cp_plan.reduce_csr(K_raw, include_overlap=need_ov)
                    if transpose and not sym:
                        prec_r = build_distributed_jax_preconditioner(
                            dist_lin_cfg.preconditioner,
                            K_red,
                            cp_plan.reduced_partition,
                            self._comm,
                            block_size=1,
                        )
                        return solve_distributed_linear(
                            K_red.rmatvec,
                            rhs,
                            cp_plan.reduced_partition,
                            self._comm,
                            dist_lin_cfg,
                            preconditioner=prec_r.apply_transpose,
                            symmetric=False,
                            block_size=1,
                            transpose_matvec=K_red.matvec,
                        )
                    return solve_distributed_linear(
                        K_red,
                        rhs,
                        cp_plan.reduced_partition,
                        self._comm,
                        dist_lin_cfg,
                        symmetric=sym,
                        block_size=1,
                        transpose_matvec=K_red.rmatvec,
                    )

                mf_op = make_distributed_matrix_free_operator(
                    self._space,
                    self._adapted_physics,
                    u_full,
                    p_a,
                    owned_constrained_mask=None,
                    state=st_a,
                    basis_params=bp_a,
                    quad_params=qp_a,
                    interior_body_load=fb_a,
                    adapted_contributions=self._adapted_contributions,
                    contrib_params=cp_a,
                    contrib_states=cst_a,
                    vertices=verts_a,
                )
                red_mv = cp_plan.reduce_matvec(mf_op.matvec)
                diag_red = None
                if p_low in ("auto", "jacobi", "block_jacobi"):
                    diag_full, _ = self._mf_diag_and_blocks(
                        u_full,
                        p_a,
                        bp_a,
                        fb_a,
                        st_a,
                        cp_a,
                        cst_a,
                        None,
                        qp_in=qp_a,
                        vertices=verts_a,
                    )
                    diag_red = cp_plan.reduce_diagonal(diag_full)
                eff_cfg = (
                    DistributedLinearSolverConfig(
                        method=dist_lin_cfg.method,
                        preconditioner="jacobi",
                        rtol=dist_lin_cfg.rtol,
                        atol=dist_lin_cfg.atol,
                        max_iter=dist_lin_cfg.max_iter,
                        gmres_restart=dist_lin_cfg.gmres_restart,
                    )
                    if p_low == "block_jacobi"
                    else dist_lin_cfg
                )
                if transpose and not sym:
                    red_rmv = cp_plan.reduce_matvec(mf_op.rmatvec)
                    prec_r_mf = build_distributed_jax_preconditioner(
                        eff_cfg.preconditioner,
                        red_mv,
                        cp_plan.reduced_partition,
                        self._comm,
                        block_size=1,
                        diag=diag_red,
                    )
                    return solve_distributed_linear(
                        red_rmv,
                        rhs,
                        cp_plan.reduced_partition,
                        self._comm,
                        eff_cfg,
                        preconditioner=prec_r_mf.apply_transpose,
                        symmetric=False,
                        block_size=1,
                        transpose_matvec=red_mv,
                    )
                return solve_distributed_linear(
                    red_mv,
                    rhs,
                    cp_plan.reduced_partition,
                    self._comm,
                    eff_cfg,
                    symmetric=sym,
                    block_size=1,
                    diag=diag_red,
                )

            nl_cfg = cfg.to_distributed_nonlinear_config(symmetric=sym)
            u_red_star, info = distributed_newton_solve(
                residual_red,
                tangent_solve_red,
                u0_red,
                self._comm,
                params=bundle,
                config=nl_cfg,
                symmetric=sym,
                replicated_params=False,
            )

        u_full_star = cp_plan.prolongate(u_red_star, g_owned=g_owned)
        u_full_star, st_new, cst_new = self._update_states_lockstep(
            u_full_star, st_old, cst_old, p, bp, qp, cp, f_b, vertices
        )
        return u_full_star, info, st_new, cst_new

    def _solve_core(
        self,
        cfg: DistributedSolverConfig,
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
        recover_interior: bool = True,
        base_external_load: jax.Array | None = None,
        base_interior_body_load: jax.Array | tuple[jax.Array, ...] | None = None,
        base_neumann_load: jax.Array | None = None,
        base_dirichlet_values: jax.Array | None = None,
        base_dirichlet_mask: jax.Array | None = None,
    ) -> DistributedSolution:
        """Pure-functional distributed solve kernel with single-reduction SPMD AD."""
        bp = self._normalize_batch_param_pytree(bp, self._default_basis_params)
        qp = (
            None
            if qp is None
            else self._normalize_batch_param_pytree(qp, self._default_quad_params)
        )
        # Wrap replicated inputs in mark_replicated ONCE across linear & nonlinear, JAX & PETSc!
        p, bp, qp, cp, scale_arr = mark_replicated(
            (p, bp, qp, cp, scale_arr), self._comm
        )
        # Couple all active AD tracers across (p, bp, qp, cp) — converting Python float and
        # inexact np.ndarray non-differentiated leaves to JAX arrays — so ranks with 0 local
        # elements in a differentiated region or contribution execute identical collectives.
        z_rep_touch = _zero_inexact_tree_touch(
            (
                p,
                bp,
                qp,
                cp,
                scale_arr,
                st_in,
                cst_in,
                u0_in,
                vertices,
                dirichlet_values,
                neumann_values,
            )
        )
        p = _attach_zero_touch_to_tree(p, z_rep_touch)
        bp = _attach_zero_touch_to_tree(bp, z_rep_touch)
        qp = _attach_zero_touch_to_tree(qp, z_rep_touch)
        cp = _attach_zero_touch_to_tree(cp, z_rep_touch)

        verts_arr = (
            None if vertices is None else jnp.asarray(vertices, dtype=jnp.float64)
        )
        if (
            verts_arr is not None
            and verts_arr.shape[0] == self._space.subdomain.n_global_vertices
            and self._space.subdomain.n_global_vertices != self._space.local_space.n_nodes
        ):
            verts_arr = mark_replicated(verts_arr, self._comm)

        ext_load, f_b = self._compute_loads(
            qp,
            load_scale=scale_arr,
            use_default_quad=use_default_quad,
            vertices=verts_arr,
            neumann_values=neumann_values,
            base_external_load=base_external_load,
            base_interior_body_load=base_interior_body_load,
            base_neumann_load=base_neumann_load,
        )
        ext_load = ext_load + z_rep_touch
        st_old = (
            self.init_state()
            if (self._effective_is_stateful and st_in is None)
            else st_in
        )
        cst_old = cst_in
        st_new: Any = None
        cst_new: tuple[Any, ...] = tuple(None for _ in self._adapted_contributions)
        u0_own = self._normalize_u0_owned(u0_in)
        mask_eff = (
            self._dirichlet.owned_constrained_mask
            if base_dirichlet_mask is None
            else base_dirichlet_mask
        )

        def _resolve_g_owned() -> jax.Array:
            if (
                dirichlet_values is None
                and base_dirichlet_values is not None
                and (verts_arr is None or not self._dirichlet.has_callable_bc)
            ):
                return base_dirichlet_values
            return self._compute_dirichlet_values_owned(dirichlet_values, verts_arr)

        if self._effective_is_linear and not self._effective_is_stateful:
            if self._constraint_plan is not None:
                g_own = self._compute_constraint_offset_owned(
                    dirichlet_values, verts_arr
                )
                u_sol, info = self._solve_linear_constrained_core(
                    cfg,
                    p,
                    bp,
                    qp,
                    cp,
                    ext_load,
                    f_b,
                    g_own,
                    u0_own,
                    verts_arr,
                )
            else:
                g_own = _resolve_g_owned()
                u_sol, info = self._solve_linear_standard_core(
                    cfg,
                    p,
                    bp,
                    qp,
                    cp,
                    ext_load,
                    f_b,
                    g_own,
                    mask_eff,
                    u0_own,
                    verts_arr,
                    skip_dirichlet_lift=(
                        dirichlet_values is None
                        and not self._has_nonzero_dirichlet
                        and not self._has_contributions
                    ),
                )
        else:
            use_picard = (cfg.nonlinear_method == "picard") or (
                cfg.nonlinear_method == "auto" and self._has_solution_dependent_basis
            )
            if use_picard and self._constraint_plan is not None:
                raise NotImplementedError(
                    "Picard lagged-basis solves with PeriodicBC / MultiPointConstraint "
                    "are not yet supported; use standard Dirichlet/Neumann BCs."
                )
            if self._constraint_plan is not None:
                g_own = self._compute_constraint_offset_owned(
                    dirichlet_values, verts_arr
                )
                u_sol, info, st_new, cst_new = self._solve_nonlinear_constrained_core(
                    cfg,
                    p,
                    bp,
                    qp,
                    cp,
                    u0_own,
                    ext_load,
                    f_b,
                    g_own,
                    st_old,
                    cst_old,
                    verts_arr,
                )
            else:
                g_own = _resolve_g_owned()
                u_sol, info, st_new, cst_new = self._solve_nonlinear_standard_core(
                    cfg,
                    p,
                    bp,
                    qp,
                    cp,
                    u0_own,
                    ext_load,
                    f_b,
                    g_own,
                    mask_eff,
                    st_old,
                    cst_old,
                    verts_arr,
                    use_picard=use_picard,
                )

        u_sol = u_sol + z_rep_touch.astype(u_sol.dtype)

        if recover_interior and self._has_condensed_interior:
            u_ls_rec = self._space.owned_to_local_space(u_sol)
            z_urec = _make_hlo_zero_fence(
                u_ls_rec, jnp.float64
            ) + _ad_zero_touch_scalar(u_ls_rec)
            u_sol = u_sol + z_urec.astype(u_sol.dtype)
            if self._space.local_space.has_condensed_interior:
                u_int_raw = recover_distributed_condensed_interior_dofs(
                    self._space,
                    self._adapted_physics,
                    u_sol,
                    p,
                    u_local_space=u_ls_rec,
                    basis_params=bp,
                    quad_params=qp,
                    body_force=self.body_force,
                    interior_body_load=f_b,
                    state=st_old,
                    vertices=verts_arr,
                )
                u_interior: Any = _attach_zero_touch_to_tree(u_int_raw, z_urec)
            else:
                u_interior = None
        else:
            u_interior = None

        return DistributedSolution(
            u_owned=u_sol,
            space=self._space,
            physics=self._adapted_physics,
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
            orig_physics=self._orig_physics,
            global_problem=self._global_problem,
        )

    def _solve_load_steps_scan_core(
        self,
        cfg: DistributedSolverConfig,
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
        base_external_load: jax.Array | None = None,
        base_interior_body_load: jax.Array | tuple[jax.Array, ...] | None = None,
        base_neumann_load: jax.Array | None = None,
        base_dirichlet_values: jax.Array | None = None,
        base_dirichlet_mask: jax.Array | None = None,
    ) -> DistributedLoadStepSolutions:
        n_steps = int(scales.shape[0])
        verts_arr = (
            None if vertices is None else jnp.asarray(vertices, dtype=jnp.float64)
        )
        mask_eff = (
            self._dirichlet.owned_constrained_mask
            if base_dirichlet_mask is None
            else base_dirichlet_mask
        )

        if n_steps == 0:
            return DistributedLoadStepSolutions(
                u_owneds=jnp.zeros((0, self._space.n_owned), dtype=jnp.float64),
                space=self._space,
                physics=self._adapted_physics,
                params=p,
                residual_norms=jnp.zeros((0,), dtype=jnp.float64),
                solver_info=None,
                states=None,
                basis_params=bp,
                quad_params=qp,
                u_interiors=None,
                contrib_params=cp,
                contrib_states=tuple(None for _ in self._adapted_contributions),
                vertices=verts_arr,
                orig_physics=self._orig_physics,
                global_problem=self._global_problem,
                n_steps=0,
            )

        if has_u0:
            u0_norm = self._normalize_u0_owned(u0_arg)
            assert u0_norm is not None
            u0_step0 = u0_norm
        elif explicit_initializer is None and self.initializer is not None:
            u0_step0 = self._eval_initializer(self.initializer, p, scales[0], st_init)
        elif self._constraint_plan is None:
            g_init = (
                base_dirichlet_values
                if (
                    dirichlet_values is None
                    and base_dirichlet_values is not None
                    and (verts_arr is None or not self._dirichlet.has_callable_bc)
                )
                else self._compute_dirichlet_values_owned(dirichlet_values, verts_arr)
            )
            u0_step0 = jnp.where(mask_eff, g_init, 0.0)
        else:
            u0_step0 = self._space.zeros_owned()

        init_carry = (
            u0_step0,
            st_init,
            cst_init,
            jnp.zeros((), dtype=jnp.float64),
        )

        def _step_body(
            carry: tuple[jax.Array, Any, tuple[Any, ...], jax.Array],
            step_data: tuple[jax.Array, jax.Array],
        ):
            cur_u, cur_st, cur_cst, cur_anchor = carry
            step_idx, scale_k = step_data
            if explicit_initializer is not None:
                u0_pred = self._eval_initializer(
                    explicit_initializer, p, scale_k, cur_st
                )
                step_u0 = (
                    jax.lax.cond(
                        step_idx == 0,
                        lambda _: cur_u,
                        lambda _: u0_pred,
                        operand=None,
                    )
                    if has_u0
                    else u0_pred
                )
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
                recover_interior=True,
                base_external_load=base_external_load,
                base_interior_body_load=base_interior_body_load,
                base_neumann_load=base_neumann_load,
                base_dirichlet_values=base_dirichlet_values,
                base_dirichlet_mask=base_dirichlet_mask,
            )
            next_anchor = cur_anchor + _ad_zero_touch_scalar(sol_k.u_owned)
            next_carry = (
                sol_k.u_owned,
                sol_k.state,
                sol_k.contrib_states,
                next_anchor,
            )
            step_out = (
                sol_k.u_owned,
                sol_k.residual_norm,
                sol_k.solver_info,
                sol_k.state,
                sol_k.u_interior,
                sol_k.contrib_states,
            )
            return next_carry, step_out

        step_indices = jnp.arange(n_steps, dtype=jnp.int32)
        (_, _, _, final_anchor), stacked = jax.lax.scan(
            _step_body, init_carry, (step_indices, scales)
        )
        (
            u_owneds,
            residual_norms,
            solver_info,
            states,
            u_interiors,
            contrib_states_s,
        ) = stacked
        u_owneds = u_owneds + final_anchor.astype(u_owneds.dtype)

        return DistributedLoadStepSolutions(
            u_owneds=u_owneds,
            space=self._space,
            physics=self._adapted_physics,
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
            orig_physics=self._orig_physics,
            global_problem=self._global_problem,
            n_steps=n_steps,
        )

    # ------------------------------------------------------------------
    # Eager Compilation Sync & Public Solve / AD Entry Points
    # ------------------------------------------------------------------

    def _compile_eager_cached(
        self,
        cache_key: tuple[Any, ...],
        raw_fn: Callable[..., Any],
        args: tuple[Any, ...],
    ) -> Callable[..., Any]:
        """Compile ``jax.jit(raw_fn)`` under ``comm.compile_lock`` + ``comm.barrier()`` once."""
        cached = self._jit_cache.get(cache_key)
        if cached is not None:
            return cached

        jitted = jax.jit(raw_fn)
        lowered = jitted.lower(*args)
        self._comm.barrier()
        lock = getattr(self._comm, "compile_lock", None)
        if lock is not None:
            with lock:
                compiled = lowered.compile()
        else:
            compiled = lowered.compile()
        self._comm.barrier()
        self._jit_cache[cache_key] = compiled
        return compiled

    def solve(
        self,
        solver: SolverConfig | DistributedSolverConfig | None = None,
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
    ) -> DistributedSolution:
        """Solve the distributed boundary value problem on GPU and return a :class:`DistributedSolution`."""
        del reuse_operator
        cfg = _coerce_distributed_solver_config(solver)
        use_default_params = params is None
        use_default_basis = basis_params is None
        use_default_quad = quad_params is None
        p = self._orig_physics.default_params() if use_default_params else params
        bp = self._resolve_basis_params(basis_params)
        qp = (
            None
            if use_default_quad
            else self._normalize_batch_param_pytree(
                quad_params, self._default_quad_params
            )
        )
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

        init_obj = initializer if initializer is not None else self.initializer
        if not in_trace:
            self._validate_learned_inputs_eager(
                validate_basis=validate_basis,
                validate_quadrature=validate_quadrature,
                use_default_basis=use_default_basis,
                use_default_quad=use_default_quad,
                bp=bp,
                qp=qp,
            )
            if u0 is None and init_obj is not None:
                self._ensure_surrogate_problem_built(init_obj)

        u0_eff = self._normalize_u0_owned(u0)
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
                recover_interior=True,
            )

        verts_arg = (
            None if vertices is None else jnp.asarray(vertices, dtype=jnp.float64)
        )
        dir_arg = dirichlet_values
        if _contains_callable(dir_arg):
            dir_arg = self._compute_dirichlet_values_owned(dir_arg, verts_arg)
        neu_arg = neumann_values
        if _contains_callable(neu_arg):
            neu_arg = assemble_distributed_external_load(
                self._space,
                body_force=None,
                compiled_neumann_bcs=self._neumann,
                vertices=verts_arg,
                neumann_values=neu_arg,
            )

        has_x0 = u0_eff is not None
        has_dyn_inputs = (
            (verts_arg is not None) or (dir_arg is not None) or (neu_arg is not None)
        )
        x0_arr = u0_eff if has_x0 else self._empty_x0

        def _raw_solve(
            p_in,
            bp_in,
            qp_in,
            cp_in,
            st_in,
            cst_a,
            x0_in,
            sc_in,
            v_in,
            d_in,
            n_in,
            base_ext,
            base_fb,
            base_neu,
            base_g,
            base_m,
        ) -> DistributedSolution:
            return self._solve_core(
                cfg,
                p_in,
                bp_in,
                qp_in,
                cp_in,
                st_in,
                cst_a,
                x0_in if has_x0 else None,
                sc_in,
                v_in,
                d_in,
                n_in,
                use_default_quad=use_default_quad,
                recover_interior=True,
                base_external_load=base_ext,
                base_interior_body_load=base_fb,
                base_neumann_load=base_neu,
                base_dirichlet_values=base_g,
                base_dirichlet_mask=base_m,
            )

        call_args = (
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
            self._external_load_owned,
            self._interior_body_load,
            self._neumann_load_owned,
            self._dirichlet.owned_full_values,
            self._dirichlet.owned_constrained_mask,
        )
        key = ("solve_core", cfg, has_x0, use_default_quad, has_dyn_inputs)
        compiled = self._compile_eager_cached(key, _raw_solve, call_args)
        return compiled(*call_args)

    def solve_load_steps(
        self,
        load_scales: Sequence[float] | np.ndarray | jax.Array,
        solver: SolverConfig | DistributedSolverConfig | None = None,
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
    ) -> DistributedLoadStepSolutions:
        """Execute sequential load-continuation steps in a single JIT-compiled ``jax.lax.scan``."""
        cfg = _coerce_distributed_solver_config(solver)
        scales = jnp.asarray(load_scales, dtype=jnp.float64)
        if scales.ndim != 1:
            raise ValueError(
                f"load_scales must be a 1-D sequence/array, got shape {scales.shape}."
            )

        use_default_params = params is None
        use_default_basis = basis_params is None
        use_default_quad = quad_params is None
        p = self._orig_physics.default_params() if use_default_params else params
        bp = self._resolve_basis_params(basis_params)
        qp = (
            None
            if use_default_quad
            else self._normalize_batch_param_pytree(
                quad_params, self._default_quad_params
            )
        )
        cp = self._resolve_contrib_params(contrib_params)
        st_init = (
            self.init_state()
            if (self._effective_is_stateful and state is None)
            else state
        )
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
            self._validate_learned_inputs_eager(
                validate_basis=True,
                validate_quadrature=True,
                use_default_basis=use_default_basis,
                use_default_quad=use_default_quad,
                bp=bp,
                qp=qp,
            )
            if initializer is not None:
                self._ensure_surrogate_problem_built(initializer)
            elif self.initializer is not None:
                self._ensure_surrogate_problem_built(self.initializer)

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
            )

        verts_arg = (
            None if vertices is None else jnp.asarray(vertices, dtype=jnp.float64)
        )
        dir_arg = dirichlet_values
        if _contains_callable(dir_arg):
            dir_arg = self._compute_dirichlet_values_owned(dir_arg, verts_arg)
        neu_arg = neumann_values
        if _contains_callable(neu_arg):
            neu_arg = assemble_distributed_external_load(
                self._space,
                body_force=None,
                compiled_neumann_bcs=self._neumann,
                vertices=verts_arg,
                neumann_values=neu_arg,
            )
        u0_norm = self._normalize_u0_owned(u0) if has_u0 else None
        u0_arr = u0_norm if u0_norm is not None else self._empty_x0

        def _raw_scan(
            scales_in,
            p_in,
            bp_in,
            qp_in,
            cp_in,
            st_in,
            cst_in,
            u0_in,
            v_in,
            d_in,
            n_in,
            base_ext,
            base_fb,
            base_neu,
            base_g,
            base_m,
        ) -> DistributedLoadStepSolutions:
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
                v_in,
                d_in,
                n_in,
                has_u0=has_u0,
                explicit_initializer=initializer,
                use_default_quad=use_default_quad,
                base_external_load=base_ext,
                base_interior_body_load=base_fb,
                base_neumann_load=base_neu,
                base_dirichlet_values=base_g,
                base_dirichlet_mask=base_m,
            )

        call_args = (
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
            self._external_load_owned,
            self._interior_body_load,
            self._neumann_load_owned,
            self._dirichlet.owned_full_values,
            self._dirichlet.owned_constrained_mask,
        )
        has_dyn_inputs = (
            (verts_arg is not None) or (dir_arg is not None) or (neu_arg is not None)
        )
        scan_key = (
            "load_steps_scan",
            cfg,
            int(scales.shape[0]),
            has_u0,
            use_default_quad,
            has_dyn_inputs,
            None if initializer is None else id(initializer),
        )
        compiled_scan = self._compile_eager_cached(scan_key, _raw_scan, call_args)
        return compiled_scan(*call_args)

    def _normalize_diff_input(self, wrt: str | None, arg: Any) -> Any:
        if wrt == "basis":
            return self._normalize_batch_param_pytree(arg, self._default_basis_params)
        if wrt == "quadrature":
            return self._normalize_batch_param_pytree(arg, self._default_quad_params)
        if wrt == "both":
            if isinstance(arg, Mapping):
                out_b = dict(arg)
                if "basis" in out_b:
                    out_b["basis"] = self._normalize_batch_param_pytree(
                        out_b["basis"], self._default_basis_params
                    )
                return out_b
            phys_a, bas_a = arg
            return (
                phys_a,
                self._normalize_batch_param_pytree(bas_a, self._default_basis_params),
            )
        if wrt == "all" or (wrt is None and isinstance(arg, Mapping)):
            if isinstance(arg, Mapping) and (
                "basis" in arg or "quadrature" in arg
            ):
                out_a = dict(arg)
                if "basis" in out_a:
                    out_a["basis"] = self._normalize_batch_param_pytree(
                        out_a["basis"], self._default_basis_params
                    )
                if "quadrature" in out_a:
                    out_a["quadrature"] = self._normalize_batch_param_pytree(
                        out_a["quadrature"], self._default_quad_params
                    )
                return out_a
        return arg

    def _unpack_diff_arg(
        self,
        wrt: str,
        arg: Any,
        fixed_phys: Any,
        fixed_basis: Any,
        fixed_quad: Any,
        fixed_contribs: tuple[Any, ...],
    ) -> tuple[Any, Any, Any, tuple[Any, ...]]:
        arg_n = self._normalize_diff_input(wrt, arg)
        if wrt == "physics":
            return arg_n, fixed_basis, fixed_quad, fixed_contribs
        if wrt == "basis":
            return fixed_phys, arg_n, fixed_quad, fixed_contribs
        if wrt == "quadrature":
            return fixed_phys, fixed_basis, arg_n, fixed_contribs
        if wrt == "both":
            if isinstance(arg_n, Mapping):
                return (
                    arg_n.get("physics", fixed_phys),
                    arg_n.get("basis", fixed_basis),
                    fixed_quad,
                    fixed_contribs,
                )
            phys_a, bas_a = arg_n
            return phys_a, bas_a, fixed_quad, fixed_contribs
        if wrt == "contributions":
            return (
                fixed_phys,
                fixed_basis,
                fixed_quad,
                self._resolve_contrib_params(arg_n),
            )
        if wrt == "all":
            if not isinstance(arg_n, Mapping):
                raise TypeError(
                    "wrt='all' expects a Mapping with keys in "
                    "('physics', 'basis', 'quadrature', 'contributions'), "
                    f"got {type(arg_n).__name__}."
                )
            c_raw = arg_n.get("contributions", None)
            c_eff = (
                fixed_contribs if c_raw is None else self._resolve_contrib_params(c_raw)
            )
            return (
                arg_n.get("physics", fixed_phys),
                arg_n.get("basis", fixed_basis),
                arg_n.get("quadrature", fixed_quad),
                c_eff,
            )
        raise ValueError(
            f"wrt must be 'physics', 'basis', 'quadrature', 'both', 'contributions', or 'all', got {wrt!r}."
        )

    def differentiable_solve(
        self,
        solver: SolverConfig | DistributedSolverConfig | None = None,
        *,
        wrt: Literal[
            "physics", "basis", "quadrature", "both", "contributions", "all"
        ] = "physics",
        params: Any = None,
        basis_params: Any = None,
        quad_params: Any = None,
        contrib_params: Sequence[Any] | None = None,
        state: Any = None,
        contrib_states: Sequence[Any] | None = None,
        load_scale: float | jax.Array = 1.0,
        gather: bool = False,
    ) -> Callable[[Any], jax.Array]:
        """Return a pure differentiable callable returning ``u_owned`` (or ``u_global`` if ``gather=True``)."""
        valid_wrt = ("physics", "basis", "quadrature", "both", "contributions", "all")
        if wrt not in valid_wrt:
            raise ValueError(f"wrt must be one of {valid_wrt}, got {wrt!r}.")
        if wrt == "quadrature" and not self._space.has_learned_quadrature:
            raise ValueError(
                "wrt='quadrature' requires a DistributedFunctionSpace constructed with a LearnedQuadrature."
            )

        cfg = _coerce_distributed_solver_config(solver)
        use_picard = (cfg.nonlinear_method == "picard") or (
            cfg.nonlinear_method == "auto" and self._has_solution_dependent_basis
        )
        if (
            not (self._effective_is_linear and not self._effective_is_stateful)
            and use_picard
            and self._constraint_plan is not None
        ):
            raise NotImplementedError(
                "Picard lagged-basis solves with PeriodicBC / MultiPointConstraint "
                "are not yet supported; use standard Dirichlet/Neumann BCs."
            )

        fixed_phys = self._orig_physics.default_params() if params is None else params
        fixed_basis = self._resolve_basis_params(basis_params)
        fixed_quad = (
            None
            if quad_params is None
            else self._normalize_batch_param_pytree(
                quad_params, self._default_quad_params
            )
        )
        fixed_contribs = self._resolve_contrib_params(contrib_params)
        dynamic_quad = (wrt in ("quadrature", "all")) or (quad_params is not None)
        st_init = (
            self.init_state()
            if (self._effective_is_stateful and state is None)
            else state
        )
        cst_init = self._resolve_contrib_states(contrib_states)
        scale_arr = jnp.asarray(load_scale, dtype=jnp.float64)
        do_gather = bool(gather)

        def _diff_solve_raw(arg: Any) -> jax.Array:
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
                recover_interior=False,
            )
            return sol.gather_u_flat() if do_gather else sol.u_owned

        def _diff_solve(arg: Any) -> jax.Array:
            arg_norm = self._normalize_diff_input(wrt, arg)
            if _is_traced(arg_norm):
                return _diff_solve_raw(arg_norm)
            key = ("diff_solve", cfg, wrt, do_gather, dynamic_quad, id(_diff_solve_raw))
            compiled = self._compile_eager_cached(key, _diff_solve_raw, (arg_norm,))
            return compiled(arg_norm)

        return _diff_solve

    def differentiable_step(
        self,
        solver: SolverConfig | DistributedSolverConfig | None = None,
        *,
        wrt: Literal[
            "physics", "basis", "quadrature", "both", "contributions", "all"
        ]
        | None = None,
        params: Any = None,
        basis_params: Any = None,
        quad_params: Any = None,
        contrib_params: Sequence[Any] | None = None,
        gather: bool = False,
    ) -> Callable[..., tuple[jax.Array, Any]]:
        """Return a pure differentiable step callable ``(arg, state_old, load_scale=1.0, u0=None) -> (u, state_new)``."""
        if wrt is not None and wrt not in (
            "physics",
            "basis",
            "quadrature",
            "both",
            "contributions",
            "all",
        ):
            raise ValueError(f"Unsupported wrt={wrt!r}.")

        cfg = _coerce_distributed_solver_config(solver)
        use_picard = (cfg.nonlinear_method == "picard") or (
            cfg.nonlinear_method == "auto" and self._has_solution_dependent_basis
        )
        if use_picard and self._constraint_plan is not None:
            raise NotImplementedError(
                "Picard lagged-basis solves with PeriodicBC / MultiPointConstraint "
                "are not yet supported; use standard Dirichlet/Neumann BCs."
            )

        fixed_phys = self._orig_physics.default_params() if params is None else params
        fixed_basis = self._resolve_basis_params(basis_params)
        fixed_quad = (
            None
            if quad_params is None
            else self._normalize_batch_param_pytree(
                quad_params, self._default_quad_params
            )
        )
        fixed_contribs = self._resolve_contrib_params(contrib_params)
        dynamic_quad = (wrt in ("quadrature", "all")) or (quad_params is not None)
        has_contribs = self._has_contributions
        do_gather = bool(gather)
        region_keys = (
            set(self._adapted_physics.region_keys)
            if isinstance(self._adapted_physics, RegionPhysics)
            else set()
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

        def _step_raw(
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
                recover_interior=False,
            )
            u_out = sol.gather_u_flat() if do_gather else sol.u_owned
            if has_contribs:
                return u_out, (sol.state, sol.contrib_states)
            return u_out, sol.state

        def _step(
            params_or_arg: Any,
            state_old: Any,
            load_scale: jax.Array | float = 1.0,
            u0: jax.Array | None = None,
        ) -> tuple[jax.Array, Any]:
            arg_norm = self._normalize_diff_input(wrt, params_or_arg)
            if _is_traced(arg_norm, state_old, load_scale, u0):
                return _step_raw(arg_norm, state_old, load_scale, u0)
            call_args = (
                arg_norm,
                state_old,
                jnp.asarray(load_scale, dtype=jnp.float64),
                u0,
            )
            key = (
                "diff_step",
                cfg,
                wrt,
                do_gather,
                dynamic_quad,
                u0 is not None,
                id(_step_raw),
            )
            compiled = self._compile_eager_cached(key, _step_raw, call_args)
            return compiled(*call_args)

        return _step


__all__ = [
    "DistributedSolverConfig",
    "DistributedFieldOutput",
    "DistributedSolution",
    "DistributedLoadStepSolutions",
    "DistributedProblem",
]
