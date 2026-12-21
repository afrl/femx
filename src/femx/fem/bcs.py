"""Dirichlet, Neumann, periodic, and linear multi-point boundary conditions (float64)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Sequence
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from jetsci.jax_linear import CSRMatrix, build_ell_map_numpy

from ..mesh.mesh import CellType, FacetBlock, Mesh, _infer_facet_type_and_degree
from ..reference.elements import get_reference_element
from ..reference.quadrature import make_quadrature
from .geometry import compute_facet_geometry_from_tabulated
from .space import FunctionSpace
from .sparse import SparsityPattern, _gather_ell_data

SpatialValue = (
    float
    | int
    | Sequence[float]
    | np.ndarray
    | jax.Array
    | Callable[[np.ndarray], Any]
    | tuple[Any, ...]
)

_MAX_CSR_PLAN_CACHE = 16


def _in_jax_trace() -> bool:
    """Return ``True`` when executing inside any ambient JAX tracing context."""
    return isinstance(jnp.zeros((), dtype=jnp.float32), jax.core.Tracer)


def _spatial_values_equal(a: SpatialValue, b: SpatialValue) -> bool:
    """Array-, tuple-, and callable-safe equality check for BC values and offsets."""
    if a is b:
        return True
    if callable(a) or callable(b):
        return False
    if isinstance(a, jax.core.Tracer) or isinstance(b, jax.core.Tracer):
        return False
    if isinstance(a, tuple) and isinstance(b, tuple):
        if len(a) != len(b):
            return False
        return all(_spatial_values_equal(x, y) for x, y in zip(a, b))
    try:
        arr_a = np.asarray(a, dtype=np.float64)
        arr_b = np.asarray(b, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return bool(np.array_equal(arr_a, arr_b))


def _optional_int_arrays_equal(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    if a is None or b is None:
        return (a is None) and (b is None)
    return bool(np.array_equal(a, b))


def _facet_blocks_equal(
    a: tuple[FacetBlock, ...] | None,
    b: tuple[FacetBlock, ...] | None,
) -> bool:
    if a is None or b is None:
        return (a is None) and (b is None)
    if len(a) != len(b):
        return False
    for fa, fb in zip(a, b):
        if (
            fa.cell_type != fb.cell_type
            or fa.degree != fb.degree
            or not np.array_equal(fa.facets, fb.facets)
            or not _optional_int_arrays_equal(fa.tags, fb.tags)
        ):
            return False
    return True


def _evaluate_bc_values_jax(
    value: SpatialValue,
    coords_jax: jax.Array,
    n_components: int,
    component: int | None,
) -> jax.Array:
    """Pure-JAX BC value evaluation on nodal ``(M, D)`` or facet ``(F, Q_f, D)`` coordinates.

    Zero host ``np.asarray`` / ``float()`` calls — 100% traceable under ``jax.jit`` and ``jax.grad``.

    Returns
    -------
    - For 2D ``coords_jax`` of shape ``(M, D)``:
      ``(M,)`` if ``component is not None`` else ``(M, n_components)``.
    - For 3D ``coords_jax`` of shape ``(F, Q_f, D)``:
      ``(F, Q_f)`` if ``component is not None`` else ``(F, Q_f, n_components)``.
    """
    u = int(n_components)

    if coords_jax.ndim == 2:
        m = int(coords_jax.shape[0])
        if component is not None:
            if m == 0:
                return jnp.zeros((0,), dtype=jnp.float64)
            raw = value(coords_jax) if callable(value) else value
            arr = jnp.asarray(raw, dtype=jnp.float64)
            if arr.ndim == 0:
                return jnp.broadcast_to(arr, (m,))
            if arr.shape == (m,):
                return arr
            if arr.shape == (m, 1):
                return arr[:, 0]
            if arr.shape == (1,):
                return jnp.broadcast_to(arr[0], (m,))
            raise ValueError(
                f"Expected scalar or shape ({m},) for single-component BC, got {arr.shape}."
            )

        if m == 0:
            return jnp.zeros((0, u), dtype=jnp.float64)
        raw = value(coords_jax) if callable(value) else value
        arr = jnp.asarray(raw, dtype=jnp.float64)
        if arr.ndim == 0:
            return jnp.broadcast_to(arr, (m, u))
        if u == 1:
            if arr.shape == (m,):
                return arr[:, None]
            if arr.shape == (m, 1):
                return arr
            if arr.shape == (1,):
                return jnp.broadcast_to(arr[0], (m, 1))
            raise ValueError(
                f"Expected scalar or shape ({m},) / ({m}, 1) for scalar BC, got {arr.shape}."
            )
        if arr.shape == (u,):
            return jnp.broadcast_to(arr[None, :], (m, u))
        if arr.shape == (m, u):
            return arr
        raise ValueError(
            f"Expected shape ({u},) or ({m}, {u}) for vector BC, got {arr.shape}."
        )

    if coords_jax.ndim == 3:
        n_facets, n_qf, dim = (
            int(coords_jax.shape[0]),
            int(coords_jax.shape[1]),
            int(coords_jax.shape[2]),
        )
        n_tot = n_facets * n_qf
        if component is not None:
            if n_facets == 0:
                return jnp.zeros((0, n_qf), dtype=jnp.float64)
            raw = value(coords_jax.reshape(n_tot, dim)) if callable(value) else value
            arr = jnp.asarray(raw, dtype=jnp.float64)
            if arr.ndim == 0:
                return jnp.broadcast_to(arr, (n_facets, n_qf))
            if arr.shape == (n_facets, n_qf):
                return arr
            if arr.shape == (n_facets, n_qf, 1):
                return arr[:, :, 0]
            if arr.shape == (n_tot,):
                return arr.reshape(n_facets, n_qf)
            if arr.shape == (n_tot, 1):
                return arr[:, 0].reshape(n_facets, n_qf)
            if arr.shape == (n_facets,):
                return jnp.broadcast_to(arr[:, None], (n_facets, n_qf))
            if arr.shape == (n_facets, 1):
                return jnp.broadcast_to(arr, (n_facets, n_qf))
            if arr.shape == (1,):
                return jnp.broadcast_to(arr[0], (n_facets, n_qf))
            raise ValueError(
                f"Expected scalar, ({n_facets},), ({n_facets}, {n_qf}), or ({n_tot},) "
                f"for single-component facet BC, got {arr.shape}."
            )

        if n_facets == 0:
            return jnp.zeros((0, n_qf, u), dtype=jnp.float64)
        raw = value(coords_jax.reshape(n_tot, dim)) if callable(value) else value
        arr = jnp.asarray(raw, dtype=jnp.float64)
        if arr.ndim == 0:
            return jnp.broadcast_to(arr, (n_facets, n_qf, u))
        if arr.shape == (n_facets, n_qf, u):
            return arr
        if u == 1 and arr.shape == (n_facets, n_qf):
            return arr[:, :, None]
        if arr.shape == (n_tot, u):
            return arr.reshape(n_facets, n_qf, u)
        if u == 1 and arr.shape == (n_tot,):
            return arr.reshape(n_facets, n_qf, 1)
        if arr.shape == (n_facets, u):
            return jnp.broadcast_to(arr[:, None, :], (n_facets, n_qf, u))
        if u == 1 and arr.shape == (n_facets,):
            return jnp.broadcast_to(arr[:, None, None], (n_facets, n_qf, 1))
        if arr.shape == (u,):
            return jnp.broadcast_to(arr[None, None, :], (n_facets, n_qf, u))
        raise ValueError(
            f"Expected scalar, ({u},), ({n_facets}, {u}), ({n_facets}, {n_qf}, {u}), "
            f"or ({n_tot}, {u}) for facet BC, got {arr.shape}."
        )

    raise ValueError(
        f"Expected 2D (M, D) or 3D (F, Q_f, D) coordinates, got shape {coords_jax.shape}."
    )


def _evaluate_bc_values(
    value: SpatialValue,
    coords: np.ndarray,
    n_components: int,
    component: int | None,
) -> np.ndarray:
    """Host NumPy wrapper around BC value evaluation on ``coords`` of shape ``(M, D)``."""
    m = int(coords.shape[0])
    if component is not None:
        if m == 0:
            return np.zeros((0,), dtype=np.float64)
        raw = value(coords) if callable(value) else value
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 0:
            return np.full((m,), float(arr), dtype=np.float64)
        if arr.shape == (m,):
            return arr
        if arr.shape == (m, 1):
            return arr[:, 0]
        if arr.shape == (1,):
            return np.full((m,), float(arr[0]), dtype=np.float64)
        raise ValueError(
            f"Expected scalar or shape ({m},) for single-component BC, got {arr.shape}."
        )

    if m == 0:
        return np.zeros((0, n_components), dtype=np.float64)
    raw = value(coords) if callable(value) else value
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 0:
        return np.full((m, n_components), float(arr), dtype=np.float64)
    if n_components == 1:
        if arr.shape == (m,):
            return arr[:, None]
        if arr.shape == (m, 1):
            return arr
        if arr.shape == (1,):
            return np.full((m, 1), float(arr[0]), dtype=np.float64)
        raise ValueError(
            f"Expected scalar or shape ({m},) / ({m}, 1) for scalar BC, got {arr.shape}."
        )
    if arr.shape == (n_components,):
        return np.broadcast_to(arr[None, :], (m, n_components)).copy()
    if arr.shape == (m, n_components):
        return arr
    raise ValueError(
        f"Expected shape ({n_components},) or ({m}, {n_components}) for vector BC, "
        f"got {arr.shape}."
    )


@dataclass(frozen=True)
class DirichletBC:
    """Essential (Dirichlet) boundary condition on a set of mesh nodes."""

    nodes: np.ndarray
    value: SpatialValue
    component: int | None = None

    def __post_init__(self) -> None:
        nodes = np.unique(np.atleast_1d(np.asarray(self.nodes, dtype=np.int32)).ravel())
        object.__setattr__(self, "nodes", nodes)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, DirichletBC):
            return NotImplemented
        return (
            self.component == other.component
            and bool(np.array_equal(self.nodes, other.nodes))
            and _spatial_values_equal(self.value, other.value)
        )

    @classmethod
    def from_predicate(
        cls,
        mesh: Mesh,
        predicate: Callable[[np.ndarray], np.ndarray],
        value: SpatialValue,
        component: int | None = None,
    ) -> DirichletBC:
        """Create a Dirichlet BC on all mesh vertices where ``predicate(vertices)`` is True."""
        nodes = mesh.locate_vertices(predicate)
        return cls(nodes=nodes, value=value, component=component)

    @classmethod
    def on_nodes(
        cls,
        nodes: int | Sequence[int] | np.ndarray,
        value: SpatialValue,
        component: int | None = None,
    ) -> DirichletBC:
        """Create a Dirichlet BC directly on explicit node indices."""
        return cls(
            nodes=np.atleast_1d(np.asarray(nodes, dtype=np.int32)),
            value=value,
            component=component,
        )

    @classmethod
    def on_boundary(
        cls,
        mesh: Mesh,
        value: SpatialValue,
        component: int | None = None,
    ) -> DirichletBC:
        """Create a Dirichlet BC on all exterior boundary nodes of ``mesh``."""
        return cls(nodes=mesh.boundary_vertices(), value=value, component=component)

    @classmethod
    def from_tag(
        cls,
        mesh: Mesh,
        tag: str | int,
        value: SpatialValue,
        component: int | None = None,
    ) -> DirichletBC:
        """Create a Dirichlet BC on all nodes belonging to tagged boundary ``tag``.

        Supports both single-shape and mixed-grid meshes whose tagged boundary spans
        multiple :class:`FacetBlock` shapes (e.g. triangles and quads in 3D).
        """
        fblocks = mesh.facets_with_tag_blocks(tag)
        if not fblocks:
            nodes = np.empty((0,), dtype=np.int32)
        else:
            all_nodes = [fb.facets.ravel() for fb in fblocks if fb.facets.size > 0]
            nodes = (
                np.unique(np.concatenate(all_nodes)).astype(np.int32)
                if all_nodes
                else np.empty((0,), dtype=np.int32)
            )
        return cls(nodes=nodes, value=value, component=component)


@dataclass(frozen=True)
class CompiledDirichletBC:
    """Deduplicated, GPU-resident Dirichlet constraint buffers (last BC wins)."""

    dep_dofs: jax.Array
    values: jax.Array
    constrained_mask: jax.Array
    full_values: jax.Array

    @property
    def n_constrained(self) -> int:
        return int(self.dep_dofs.shape[0])


def compile_dirichlet_bcs(
    space: FunctionSpace,
    bcs: Sequence[DirichletBC],
) -> CompiledDirichletBC:
    """Compile and deterministically deduplicate Dirichlet BCs (last BC wins)."""
    assigned = np.zeros((space.n_dofs,), dtype=bool)
    val_buf = np.zeros((space.n_dofs,), dtype=np.float64)

    for bc in bcs:
        if bc.nodes.size == 0:
            continue
        coords = space.mesh.vertices[bc.nodes]
        if bc.component is not None:
            dofs = space.dof_index(bc.nodes, component=bc.component, enrichment=0)
            vals = _evaluate_bc_values(bc.value, coords, space.n_components, bc.component)
        else:
            dofs = space.dof_index(bc.nodes, component=None, enrichment=0)
            vals = _evaluate_bc_values(bc.value, coords, space.n_components, None).ravel()
        assigned[dofs] = True
        val_buf[dofs] = vals

        # Vertex-shifted nodal PU enrichment DOFs vanish on Dirichlet boundaries.
        if space.n_nodal_enrichments > 0:
            enrich_dofs = space.enrichment_dof_index(bc.nodes, component=bc.component)
            if enrich_dofs.size > 0:
                assigned[enrich_dofs] = True
                val_buf[enrich_dofs] = 0.0

    dep_dofs = np.flatnonzero(assigned).astype(np.int32)
    dep_vals = val_buf[dep_dofs]
    return CompiledDirichletBC(
        dep_dofs=jnp.asarray(dep_dofs, dtype=jnp.int32),
        values=jnp.asarray(dep_vals, dtype=jnp.float64),
        constrained_mask=jnp.asarray(assigned, dtype=jnp.bool_),
        full_values=jnp.asarray(val_buf, dtype=jnp.float64),
    )


def _zero_dirichlet_enrichment_dofs_jax(
    space: FunctionSpace,
    bcs: Sequence[DirichletBC],
    full_vals: jax.Array,
) -> jax.Array:
    if space.n_nodal_enrichments == 0:
        return full_vals
    for bc in bcs:
        if bc.nodes.size == 0:
            continue
        enrich_dofs = space.enrichment_dof_index(bc.nodes, component=bc.component)
        if enrich_dofs.size > 0:
            full_vals = full_vals.at[jnp.asarray(enrich_dofs, dtype=jnp.int32)].set(0.0)
    return full_vals


def compile_dirichlet_values_jax(
    space: FunctionSpace,
    bcs: Sequence[DirichletBC],
    base_compiled: CompiledDirichletBC,
    overrides: Any = None,
    vertices: jax.Array | None = None,
) -> jax.Array:
    """Compile dynamic Dirichlet BC ``full_values`` ``(n_dofs,)`` purely in JAX.

    Preserves exact last-BC-wins deduplication semantics and zeroes vertex-shifted
    nodal PU enrichment DOFs.  When ``vertices`` is provided and ``overrides is None``,
    any callable ``bc.value`` is re-evaluated on the dynamic ``vertices``.

    Supported ``overrides`` formats:
    - ``None``: keep static BC values (re-evaluating callable BCs on dynamic ``vertices``).
    - ``tuple`` / ``list`` of length ``len(bcs)``: per-BC override (``None`` keeps static).
    - ``Mapping[int, Any]``: override specified BC indices ``0..len(bcs)-1``.
    - Single array: shape ``(n_dofs,)`` (masked to ``base_compiled.constrained_mask``),
      shape ``(n_constrained,)`` (scattered to ``base_compiled.dep_dofs``), or single-BC
      value when ``len(bcs) == 1``.
    """
    n_bcs = len(bcs)
    if overrides is None and vertices is None:
        return base_compiled.full_values

    verts_eff = (
        space.vertices
        if vertices is None
        else jnp.asarray(vertices, dtype=jnp.float64)
    )

    if overrides is None:
        # Fast path when vertices changed but no BC has a callable spatial value.
        if not any(callable(bc.value) for bc in bcs):
            return base_compiled.full_values
        per_bc_overrides: list[Any] = [None] * n_bcs
    elif isinstance(overrides, Mapping):
        per_bc_overrides = [None] * n_bcs
        for raw_k, v in overrides.items():
            idx = int(raw_k)
            if idx < 0 or idx >= n_bcs:
                raise IndexError(
                    f"dirichlet_values key {idx} out of range for {n_bcs} Dirichlet BCs."
                )
            per_bc_overrides[idx] = v
    elif isinstance(overrides, (tuple, list)):
        if len(overrides) == n_bcs:
            per_bc_overrides = list(overrides)
        elif n_bcs == 1:
            per_bc_overrides = [overrides]
        else:
            arr = jnp.asarray(overrides, dtype=jnp.float64)
            if arr.ndim == 1 and arr.shape[0] == space.n_dofs:
                out = jnp.where(
                    base_compiled.constrained_mask,
                    arr,
                    jnp.asarray(0.0, dtype=jnp.float64),
                )
                return _zero_dirichlet_enrichment_dofs_jax(space, bcs, out)
            if arr.ndim == 1 and arr.shape[0] == base_compiled.n_constrained:
                out = jnp.zeros((space.n_dofs,), dtype=jnp.float64).at[
                    base_compiled.dep_dofs
                ].set(arr)
                return _zero_dirichlet_enrichment_dofs_jax(space, bcs, out)
            raise ValueError(
                f"dirichlet_values sequence has length {len(overrides)}, expected {n_bcs} "
                f"(number of Dirichlet BCs), n_dofs={space.n_dofs}, or "
                f"n_constrained={base_compiled.n_constrained}."
            )
    elif callable(overrides):
        if n_bcs != 1:
            raise ValueError(
                f"A single callable dirichlet_values override requires len(dirichlet_bcs) == 1 "
                f"(got {n_bcs})."
            )
        per_bc_overrides = [overrides]
    else:
        arr = jnp.asarray(overrides, dtype=jnp.float64)
        if arr.ndim == 1 and arr.shape[0] == space.n_dofs:
            out = jnp.where(
                base_compiled.constrained_mask,
                arr,
                jnp.asarray(0.0, dtype=jnp.float64),
            )
            return _zero_dirichlet_enrichment_dofs_jax(space, bcs, out)
        if arr.ndim == 1 and arr.shape[0] == base_compiled.n_constrained:
            out = jnp.zeros((space.n_dofs,), dtype=jnp.float64).at[
                base_compiled.dep_dofs
            ].set(arr)
            return _zero_dirichlet_enrichment_dofs_jax(space, bcs, out)
        if n_bcs == 1:
            per_bc_overrides = [arr]
        else:
            raise ValueError(
                f"Single-array dirichlet_values of shape {arr.shape} is incompatible with "
                f"n_dofs={space.n_dofs}, n_constrained={base_compiled.n_constrained}, "
                f"and len(dirichlet_bcs)={n_bcs}."
            )

    val_buf = jnp.zeros((space.n_dofs,), dtype=jnp.float64)
    for bc, ov in zip(bcs, per_bc_overrides):
        if bc.nodes.size == 0:
            continue
        val_spec = bc.value if ov is None else ov
        if vertices is None and ov is None and callable(bc.value):
            with jax.ensure_compile_time_eval():
                coords_host = space.mesh.vertices[bc.nodes]
                vals = _evaluate_bc_values_jax(
                    bc.value, coords_host, space.n_components, bc.component
                )
                if bc.component is None:
                    vals = vals.ravel()
            dofs = jnp.asarray(
                space.dof_index(bc.nodes, component=bc.component, enrichment=0),
                dtype=jnp.int32,
            )
        else:
            nodes_jax = jnp.asarray(bc.nodes, dtype=jnp.int32)
            coords = verts_eff[nodes_jax]
            if bc.component is not None:
                dofs = jnp.asarray(
                    space.dof_index(bc.nodes, component=bc.component, enrichment=0),
                    dtype=jnp.int32,
                )
                vals = _evaluate_bc_values_jax(
                    val_spec, coords, space.n_components, bc.component
                )
            else:
                dofs = jnp.asarray(
                    space.dof_index(bc.nodes, component=None, enrichment=0),
                    dtype=jnp.int32,
                )
                vals = _evaluate_bc_values_jax(
                    val_spec, coords, space.n_components, None
                ).ravel()
        val_buf = val_buf.at[dofs].set(vals)

        if space.n_nodal_enrichments > 0:
            enrich_dofs = space.enrichment_dof_index(bc.nodes, component=bc.component)
            if enrich_dofs.size > 0:
                val_buf = val_buf.at[jnp.asarray(enrich_dofs, dtype=jnp.int32)].set(0.0)

    return val_buf


class NeumannBC:
    """Natural (Neumann) traction/flux boundary condition or concentrated nodal load.

    Supports both single-shape and mixed-grid boundary meshes via ``facet_blocks``
    while keeping ``.facets`` backwards-compatible for single-facet-shape BCs.
    """

    __slots__ = ("kind", "value", "component", "_facets", "nodes", "facet_blocks")

    def __init__(
        self,
        kind: str,
        value: SpatialValue,
        component: int | None = None,
        facets: np.ndarray | None = None,
        nodes: np.ndarray | None = None,
        facet_blocks: Sequence[FacetBlock] | None = None,
    ) -> None:
        if facets is not None and facet_blocks is not None:
            raise ValueError("Specify either facets or facet_blocks on NeumannBC, not both.")
        f_arr = None if facets is None else np.asarray(facets, dtype=np.int32)
        n_arr = None if nodes is None else np.atleast_1d(np.asarray(nodes, dtype=np.int32)).ravel()
        fb_tup: tuple[FacetBlock, ...] | None = None
        if facet_blocks is not None:
            fb_tup = tuple(facet_blocks)
            for fb in fb_tup:
                if not isinstance(fb, FacetBlock):
                    raise TypeError(
                        f"facet_blocks entries must be FacetBlock, got {type(fb).__name__}."
                    )
        object.__setattr__(self, "kind", str(kind))
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "component", component)
        object.__setattr__(self, "_facets", f_arr)
        object.__setattr__(self, "nodes", n_arr)
        object.__setattr__(self, "facet_blocks", fb_tup)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"NeumannBC is immutable; cannot set {name!r}.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"NeumannBC is immutable; cannot delete {name!r}.")

    @property
    def facets(self) -> np.ndarray | None:
        """Facet connectivity ``(F, N_f)`` for single-facet-shape boundary BCs."""
        if self._facets is not None:
            return self._facets
        if self.facet_blocks is not None:
            if len(self.facet_blocks) == 0:
                return np.empty((0, 0), dtype=np.int32)
            if len(self.facet_blocks) == 1:
                return self.facet_blocks[0].facets
            raise ValueError(
                "NeumannBC spans multiple facet shapes; use bc.facet_blocks instead of bc.facets."
            )
        return None

    def __repr__(self) -> str:
        return (
            f"NeumannBC(kind={self.kind!r}, value={self.value!r}, "
            f"component={self.component!r})"
        )

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, NeumannBC):
            return NotImplemented
        return (
            self.kind == other.kind
            and self.component == other.component
            and _optional_int_arrays_equal(self._facets, other._facets)
            and _facet_blocks_equal(self.facet_blocks, other.facet_blocks)
            and _optional_int_arrays_equal(self.nodes, other.nodes)
            and _spatial_values_equal(self.value, other.value)
        )

    @classmethod
    def on_boundary(
        cls,
        mesh: Mesh,
        predicate: Callable[[np.ndarray], np.ndarray],
        value: SpatialValue,
        component: int | None = None,
        *,
        on_midpoint: bool = True,
    ) -> NeumannBC:
        """Create a distributed boundary traction/flux BC on exterior facets satisfying ``predicate``."""
        fblocks = mesh.locate_boundary_facet_blocks(predicate, on_midpoint=on_midpoint)
        return cls(kind="boundary", value=value, component=component, facet_blocks=fblocks)

    @classmethod
    def on_facets(
        cls,
        facets: np.ndarray | FacetBlock | Sequence[FacetBlock],
        value: SpatialValue,
        component: int | None = None,
    ) -> NeumannBC:
        """Create a distributed boundary traction/flux BC on explicit facet connectivity or ``FacetBlock``s."""
        if isinstance(facets, FacetBlock):
            return cls(
                kind="boundary",
                value=value,
                component=component,
                facet_blocks=(facets,),
            )
        if (
            isinstance(facets, Sequence)
            and not isinstance(facets, (np.ndarray, jax.Array, str, bytes))
            and len(facets) > 0
            and isinstance(facets[0], FacetBlock)
        ):
            return cls(
                kind="boundary",
                value=value,
                component=component,
                facet_blocks=tuple(facets),
            )
        return cls(
            kind="boundary",
            value=value,
            component=component,
            facets=np.asarray(facets, dtype=np.int32),
        )

    @classmethod
    def from_tag(
        cls,
        mesh: Mesh,
        tag: str | int,
        value: SpatialValue,
        component: int | None = None,
    ) -> NeumannBC:
        """Create a distributed boundary traction/flux BC on tagged boundary ``tag``."""
        fblocks = mesh.facets_with_tag_blocks(tag)
        return cls(kind="boundary", value=value, component=component, facet_blocks=fblocks)

    @classmethod
    def nodal(
        cls,
        nodes: int | Sequence[int] | np.ndarray,
        value: SpatialValue,
        component: int | None = 0,
    ) -> NeumannBC:
        """Create a concentrated nodal point load/source."""
        node_arr = np.atleast_1d(np.asarray(nodes, dtype=np.int32)).ravel()
        return cls(kind="nodal", value=value, component=component, nodes=node_arr)


# Static reference facet quadrature tabulation cache (compile-time constant arrays).
_FACET_RULE_CACHE: dict[
    tuple[CellType | None, int, bool],
    tuple[jax.Array | None, jax.Array | None, jax.Array | None, int, np.ndarray | None],
] = {}


def _get_tabulated_facet_rule(
    fct: CellType | None,
    degree: int,
    *,
    enriched: bool = False,
) -> tuple[jax.Array | None, jax.Array | None, jax.Array | None, int, np.ndarray | None]:
    """Return cached ``(phi_f, dphi_f, weights_f, fp_dim, phi_f_np)`` under compile-time eval."""
    key = (fct, int(degree), bool(enriched))
    cached = _FACET_RULE_CACHE.get(key)
    if cached is not None:
        return cached
    if fct is None:
        res = (None, None, None, 0, None)
        _FACET_RULE_CACHE[key] = res
        return res
    fref = get_reference_element(fct, int(degree))
    qdeg = (
        max(fref.default_quadrature_degree() + 2, 4)
        if enriched
        else fref.default_quadrature_degree()
    )
    fquad = make_quadrature(fct, qdeg)
    phi_np, dphi_np = fref.tabulate(fquad.points)
    with jax.ensure_compile_time_eval():
        phi_jax = jnp.asarray(phi_np, dtype=jnp.float64)
        dphi_jax = jnp.asarray(dphi_np, dtype=jnp.float64)
        wts_jax = jnp.asarray(fquad.weights, dtype=jnp.float64)
    res = (phi_jax, dphi_jax, wts_jax, int(fref.parametric_dim), np.asarray(phi_np, dtype=np.float64))
    _FACET_RULE_CACHE[key] = res
    return res


def _resolve_neumann_facet_blocks(
    space: FunctionSpace,
    bc: NeumannBC,
) -> tuple[FacetBlock, ...]:
    """Resolve a boundary :class:`NeumannBC` to its tuple of :class:`FacetBlock`s."""
    if bc.facet_blocks is not None:
        raw_blocks: tuple[FacetBlock, ...] = bc.facet_blocks
    else:
        assert bc._facets is not None
        facets = bc._facets
        if facets.ndim == 1:
            facets = facets[:, None]
        if facets.shape[0] == 0:
            return ()
        allowed_ft = {
            b.cell_type.facet_cell_type
            for b in space.mesh.cell_blocks
            if b.cell_type.facet_cell_type is not None
        }
        default_deg = (
            space.mesh.cell_blocks[0].degree
            if len({b.degree for b in space.mesh.cell_blocks}) == 1
            else 1
        )
        fct, fdeg = _infer_facet_type_and_degree(
            space.mesh.topological_dim,
            int(facets.shape[1]),
            default_degree=default_deg,
            allowed_facet_types=allowed_ft or None,
        )
        raw_blocks = (FacetBlock(cell_type=fct, degree=fdeg, facets=facets),)

    has_deg1_fb = any(
        fb.cell_type is not None and fb.degree == 1 and fb.n_facets > 0
        for fb in raw_blocks
    )
    has_ho_cells = any(
        cb.degree > 1 and cb.n_cells > 0 for cb in space.mesh.cell_blocks
    )
    if not (has_deg1_fb and has_ho_cells):
        return raw_blocks

    # Promote corner-only (degree=1) facet rows to their owning cell's full degree-p
    # facet node tuple so Neumann integration matches higher-order boundary test functions.
    corner_lookup: dict[tuple[Any, ...], tuple[int, tuple[int, ...]]] = {}
    for cb in space.mesh.cell_blocks:
        if cb.degree <= 1 or cb.n_cells == 0:
            continue
        fct_c = cb.cell_type.facet_cell_type
        if fct_c is None:
            continue
        nc = fct_c.n_vertices
        floc = get_reference_element(cb.cell_type, cb.degree).facet_local_nodes
        for e_idx in range(cb.n_cells):
            row = cb.cells[e_idx]
            for lnodes in floc:
                full_f = tuple(int(row[k]) for k in lnodes)
                ckey: tuple[Any, ...] = (fct_c, *sorted(full_f[:nc]))
                prev = corner_lookup.get(ckey)
                if prev is None or cb.degree < prev[0]:
                    corner_lookup[ckey] = (cb.degree, full_f)

    promoted: list[FacetBlock] = []
    for fb in raw_blocks:
        if fb.cell_type is None or fb.degree > 1 or fb.n_facets == 0:
            promoted.append(fb)
            continue
        grouped_rows: dict[int, list[tuple[int, ...]]] = {}
        grouped_tags: dict[int, list[int]] = {}
        deg_order: list[int] = []
        has_tags = fb.tags is not None
        for r_i in range(fb.n_facets):
            c_row = tuple(int(v) for v in fb.facets[r_i])
            hit = corner_lookup.get((fb.cell_type, *sorted(c_row)))
            if hit is not None:
                deg_p, full_row = hit
            else:
                deg_p, full_row = 1, c_row
            if deg_p not in grouped_rows:
                deg_order.append(deg_p)
                grouped_rows[deg_p] = []
                if has_tags:
                    grouped_tags[deg_p] = []
            grouped_rows[deg_p].append(full_row)
            if has_tags:
                assert fb.tags is not None
                grouped_tags[deg_p].append(int(fb.tags[r_i]))
        for deg_p in deg_order:
            arr_p = np.asarray(grouped_rows[deg_p], dtype=np.int32)
            tags_p = (
                np.asarray(grouped_tags[deg_p], dtype=np.int32) if has_tags else None
            )
            promoted.append(
                FacetBlock(
                    cell_type=fb.cell_type,
                    degree=deg_p,
                    facets=arr_p,
                    tags=tags_p,
                )
            )
    return tuple(promoted)


def _split_multi_block_neumann_value(
    val_eff: Any,
    n_blocks: int,
    n_components: int,
    component: int | None,
) -> tuple[Any, ...]:
    """Split a per-``FacetBlock`` tuple override or broadcast a shared value across blocks."""
    if n_blocks <= 1:
        return (val_eff,) * n_blocks
    if isinstance(val_eff, tuple) and len(val_eff) == n_blocks:
        all_plain_scalars = all(
            isinstance(v, (int, float, np.number)) for v in val_eff
        )
        # If component is None and U > 1 and val_eff is a tuple of U plain scalars,
        # treat it as a constant vector traction (e.g. (0.0, -1.0)), NOT per-block.
        if not (all_plain_scalars and component is None and n_components == n_blocks and n_components > 1):
            return val_eff
    return (val_eff,) * n_blocks


def integrate_neumann_bc(
    space: FunctionSpace,
    bc: NeumannBC,
    *,
    vertices: jax.Array | None = None,
    value_override: Any = None,
) -> jax.Array:
    """Integrate a single :class:`NeumannBC` into a global nodal load vector ``(V, U)``.

    100% pure-JAX traceable under ``jax.jit`` and ``jax.grad`` with respect to both
    dynamic ``vertices`` and dynamic ``value_override``.
    """
    f_nodes = jnp.zeros((space.n_nodes, space.n_components), dtype=jnp.float64)
    val_eff = bc.value if value_override is None else value_override
    verts_eff = (
        space.vertices
        if vertices is None
        else jnp.asarray(vertices, dtype=jnp.float64)
    )

    if bc.kind == "nodal":
        assert bc.nodes is not None
        if bc.nodes.size == 0:
            return f_nodes
        nodes_jax = jnp.asarray(bc.nodes, dtype=jnp.int32)
        if vertices is None and value_override is None and callable(bc.value):
            with jax.ensure_compile_time_eval():
                vals = _evaluate_bc_values_jax(
                    bc.value,
                    space.mesh.vertices[bc.nodes],
                    space.n_components,
                    bc.component,
                )
        else:
            coords = verts_eff[nodes_jax]
            vals = _evaluate_bc_values_jax(val_eff, coords, space.n_components, bc.component)
        if bc.component is not None:
            comp = int(bc.component)
            if comp < 0 or comp >= space.n_components:
                raise ValueError(f"NeumannBC component {comp} out of range.")
            return f_nodes.at[nodes_jax, comp].add(vals)
        return f_nodes.at[nodes_jax].add(vals)

    if bc.kind == "boundary":
        fblocks = _resolve_neumann_facet_blocks(space, bc)
        if not fblocks:
            return f_nodes
        per_block_vals = _split_multi_block_neumann_value(
            val_eff, len(fblocks), space.n_components, bc.component
        )
        for fb, val_b in zip(fblocks, per_block_vals):
            if fb.n_facets == 0:
                continue
            phi_f, dphi_f, wts_f, fp_dim, _ = _get_tabulated_facet_rule(
                fb.cell_type, fb.degree, enriched=False
            )
            facets_jax = jnp.asarray(fb.facets, dtype=jnp.int32)
            if vertices is None and value_override is None and callable(val_b):
                with jax.ensure_compile_time_eval():
                    fg = compute_facet_geometry_from_tabulated(
                        space.vertices,
                        jnp.asarray(fb.facets, dtype=jnp.int32),
                        phi_f,
                        dphi_f,
                        wts_f,
                        fp_dim,
                    )
                    x_q_host = np.asarray(fg.x_q, dtype=np.float64)
                    vals = _evaluate_bc_values_jax(
                        val_b, x_q_host, space.n_components, bc.component
                    )
            else:
                fg = compute_facet_geometry_from_tabulated(
                    verts_eff, facets_jax, phi_f, dphi_f, wts_f, fp_dim
                )
                vals = _evaluate_bc_values_jax(val_b, fg.x_q, space.n_components, bc.component)
            n_facets, n_qf, _ = fg.x_q.shape
            if bc.component is not None:
                comp = int(bc.component)
                if comp < 0 or comp >= space.n_components:
                    raise ValueError(f"NeumannBC component {comp} out of range.")
                t_q = jnp.zeros((n_facets, n_qf, space.n_components), dtype=jnp.float64)
                t_q = t_q.at[:, :, comp].set(vals)
            else:
                t_q = vals
            f_facet = jnp.einsum("qn,fqu,fq->fnu", fg.phi, t_q, fg.dsW)
            f_nodes = f_nodes.at[facets_jax].add(f_facet)
        return f_nodes

    raise ValueError(f"Unknown NeumannBC kind: {bc.kind!r}")


def _map_facets_to_parent_cells_batched(
    space: FunctionSpace,
    facets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map each boundary facet to ``(batch_idx, local_cell_idx, local_facet_idx)``."""
    lookup: dict[tuple[int, ...], tuple[int, int, int]] = {}
    for b_idx, batch in enumerate(space.batches):
        cells = batch.cells_np
        local_facets = batch.element.facet_local_nodes
        for e in range(cells.shape[0]):
            cell = cells[e]
            for lf, lnodes in enumerate(local_facets):
                key = tuple(sorted(int(cell[i]) for i in lnodes))
                lookup[key] = (b_idx, e, lf)

    n_f = facets.shape[0]
    batch_ids = np.empty((n_f,), dtype=np.int32)
    parent_cells = np.empty((n_f,), dtype=np.int32)
    local_idx = np.empty((n_f,), dtype=np.int32)
    for f in range(n_f):
        key = tuple(sorted(int(v) for v in facets[f]))
        if key not in lookup:
            raise ValueError(f"Facet {facets[f].tolist()} not found in mesh cells.")
        batch_ids[f], parent_cells[f], local_idx[f] = lookup[key]
    return batch_ids, parent_cells, local_idx


def _map_facets_to_parent_cells(
    space: FunctionSpace,
    facets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-shape compatibility wrapper mapping facets to ``(parent_cell_idx, local_facet_idx)``."""
    _, parent_cells, local_idx = _map_facets_to_parent_cells_batched(space, facets)
    return parent_cells, local_idx


def integrate_neumann_bc_dofs(
    space: FunctionSpace,
    bc: NeumannBC,
    *,
    vertices: jax.Array | None = None,
    value_override: Any = None,
) -> jax.Array:
    """Integrate a :class:`NeumannBC` directly into a global DOF load vector ``(n_dofs,)``.

    Handles single-shape and mixed-grid spaces, dynamic ``vertices`` / ``value_override``,
    shifted nodal Partition-of-Unity test spaces (evaluating the exact facet trace of
    ``test_basis``), and spaces with interior bubbles (whose boundary traces vanish).
    """
    if space.n_nodal_enrichments == 0:
        f_nodes = integrate_neumann_bc(
            space, bc, vertices=vertices, value_override=value_override
        )
        if space.n_dofs == space.n_nodal_global_dofs:
            return f_nodes.ravel()
        out = space.zeros()
        return out.at[: space.n_nodal_global_dofs].set(f_nodes.ravel())

    # Enriched nodal PU space:
    u_comp = space.n_components
    out = space.zeros()
    val_eff = bc.value if value_override is None else value_override
    verts_eff = (
        space.vertices
        if vertices is None
        else jnp.asarray(vertices, dtype=jnp.float64)
    )

    if bc.kind == "nodal":
        assert bc.nodes is not None
        if bc.nodes.size == 0:
            return out
        if vertices is None and value_override is None and callable(bc.value):
            with jax.ensure_compile_time_eval():
                vals = _evaluate_bc_values_jax(
                    bc.value, space.mesh.vertices[bc.nodes], u_comp, bc.component
                )
        else:
            nodes_jax = jnp.asarray(bc.nodes, dtype=jnp.int32)
            coords = verts_eff[nodes_jax]
            vals = _evaluate_bc_values_jax(val_eff, coords, u_comp, bc.component)
        dofs = jnp.asarray(
            space.dof_index(bc.nodes, component=bc.component, enrichment=0),
            dtype=jnp.int32,
        )
        return out.at[dofs].add(vals.ravel())

    if bc.kind == "boundary":
        fblocks = _resolve_neumann_facet_blocks(space, bc)
        if not fblocks:
            return out
        per_block_vals = _split_multi_block_neumann_value(
            val_eff, len(fblocks), u_comp, bc.component
        )
        for fb, val_b in zip(fblocks, per_block_vals):
            if fb.n_facets == 0:
                continue
            if fb.cell_type is None:
                # 0D point facets: shifted PU modes vanish at mesh vertices.
                f_nodes = integrate_neumann_bc(
                    space,
                    NeumannBC(
                        kind="boundary",
                        value=val_b,
                        component=bc.component,
                        facet_blocks=(fb,),
                    ),
                    vertices=verts_eff,
                )
                prim_dofs = jnp.asarray(
                    space.dof_index(
                        np.arange(space.n_nodes, dtype=np.int32),
                        component=None,
                        enrichment=0,
                    ),
                    dtype=jnp.int32,
                )
                out = out.at[prim_dofs].add(f_nodes.ravel())
                continue

            phi_f, dphi_f, wts_f, fp_dim, phi_f_np = _get_tabulated_facet_rule(
                fb.cell_type, fb.degree, enriched=True
            )
            assert phi_f_np is not None
            facets_jax = jnp.asarray(fb.facets, dtype=jnp.int32)
            if vertices is None and value_override is None and callable(val_b):
                with jax.ensure_compile_time_eval():
                    fg = compute_facet_geometry_from_tabulated(
                        space.vertices,
                        jnp.asarray(fb.facets, dtype=jnp.int32),
                        phi_f,
                        dphi_f,
                        wts_f,
                        fp_dim,
                    )
                    x_q_host = np.asarray(fg.x_q, dtype=np.float64)
                    vals = _evaluate_bc_values_jax(val_b, x_q_host, u_comp, bc.component)
            else:
                fg = compute_facet_geometry_from_tabulated(
                    verts_eff, facets_jax, phi_f, dphi_f, wts_f, fp_dim
                )
                vals = _evaluate_bc_values_jax(val_b, fg.x_q, u_comp, bc.component)
            n_facets, n_qf, _ = fg.x_q.shape
            if bc.component is not None:
                comp = int(bc.component)
                if comp < 0 or comp >= u_comp:
                    raise ValueError(f"NeumannBC component {comp} out of range.")
                t_q = jnp.zeros((n_facets, n_qf, u_comp), dtype=jnp.float64)
                t_q = t_q.at[:, :, comp].set(vals)
            else:
                t_q = vals

            batch_ids, parent_cells, local_fidx = _map_facets_to_parent_cells_batched(
                space, fb.facets
            )
            for b_idx, batch in enumerate(space.batches):
                sel = np.flatnonzero(batch_ids == b_idx)
                if sel.size == 0:
                    continue
                ref_nodes = batch.element.reference_nodes
                p_dim = batch.element.parametric_dim
                local_facets = batch.element.facet_local_nodes
                xi_cells = np.zeros((sel.size, n_qf, p_dim), dtype=np.float64)
                for k, f in enumerate(sel):
                    lnodes = list(local_facets[int(local_fidx[f])])
                    cell_verts = batch.cells_np[int(parent_cells[f])]
                    cell_facet_global = [int(cell_verts[i]) for i in lnodes]
                    perm = [cell_facet_global.index(int(v)) for v in fb.facets[f]]
                    ordered_ref = ref_nodes[[lnodes[p] for p in perm]]
                    xi_cells[k] = phi_f_np @ ordered_ref

                assert batch.test_basis is not None
                n_nodal_loc = batch.n_local_nodal_shape_functions
                test_vals = jax.vmap(
                    jax.vmap(
                        lambda pt, _tb=batch.test_basis, _nl=n_nodal_loc: _tb.eval_point(pt)[:_nl]
                    )
                )(jnp.asarray(xi_cells, dtype=jnp.float64))
                sel_jax = jnp.asarray(sel, dtype=jnp.int32)
                f_local = jnp.einsum(
                    "fqn,fqu,fq->fnu",
                    test_vals,
                    t_q[sel_jax],
                    fg.dsW[sel_jax],
                ).reshape(sel.size, -1)
                facet_dofs = batch.nodal_elem_dofs[
                    jnp.asarray(parent_cells[sel], dtype=jnp.int32)
                ]
                out = out.at[facet_dofs].add(f_local)
        return out

    raise ValueError(f"Unknown NeumannBC kind: {bc.kind!r}")


@dataclass(frozen=True)
class MultiPointConstraint:
    """Linear multi-point constraint: ``u[dependent_dof] = sum(weights * u[indep]) + offset``."""

    dependent_dof: int
    independent_dofs: tuple[int, ...]
    weights: tuple[float, ...]
    offset: float = 0.0

    def __post_init__(self) -> None:
        ind = tuple(int(i) for i in self.independent_dofs)
        wts = tuple(float(w) for w in self.weights)
        if len(ind) != len(wts):
            raise ValueError("independent_dofs and weights must have the same length.")
        object.__setattr__(self, "dependent_dof", int(self.dependent_dof))
        object.__setattr__(self, "independent_dofs", ind)
        object.__setattr__(self, "weights", wts)
        object.__setattr__(self, "offset", float(self.offset))


@dataclass(frozen=True)
class PeriodicBC:
    """Periodic boundary condition tying ``u[slave] = u[master] + offset``."""

    slave_nodes: np.ndarray
    master_nodes: np.ndarray
    components: tuple[int, ...] | None = None
    offset: float | np.ndarray = 0.0

    def __post_init__(self) -> None:
        s = np.atleast_1d(np.asarray(self.slave_nodes, dtype=np.int32)).ravel()
        m = np.atleast_1d(np.asarray(self.master_nodes, dtype=np.int32)).ravel()
        if s.shape != m.shape:
            raise ValueError(
                f"slave_nodes {s.shape} and master_nodes {m.shape} must have equal length."
            )
        object.__setattr__(self, "slave_nodes", s)
        object.__setattr__(self, "master_nodes", m)
        if self.components is not None:
            object.__setattr__(
                self, "components", tuple(int(c) for c in self.components)
            )

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, PeriodicBC):
            return NotImplemented
        return (
            self.components == other.components
            and bool(np.array_equal(self.slave_nodes, other.slave_nodes))
            and bool(np.array_equal(self.master_nodes, other.master_nodes))
            and _spatial_values_equal(self.offset, other.offset)
        )

    @classmethod
    def from_matching_boundaries(
        cls,
        mesh: Mesh,
        master_predicate: Callable[[np.ndarray], np.ndarray],
        slave_predicate: Callable[[np.ndarray], np.ndarray],
        shift: Sequence[float] | np.ndarray,
        *,
        components: Sequence[int] | None = None,
        offset: float | np.ndarray = 0.0,
        tol: float = 1e-8,
    ) -> PeriodicBC:
        """Match nodes on slave boundary to nodes on master boundary translated by ``shift``."""
        master_nodes = mesh.locate_vertices(master_predicate)
        slave_nodes = mesh.locate_vertices(slave_predicate)
        if master_nodes.size == 0 or slave_nodes.size == 0:
            raise ValueError("Periodic boundary predicate matched zero nodes.")
        if master_nodes.size != slave_nodes.size:
            raise ValueError(
                f"Periodic boundaries have mismatched node counts: "
                f"master={master_nodes.size}, slave={slave_nodes.size}."
            )

        shift_vec = np.asarray(shift, dtype=np.float64).reshape(1, mesh.dim)
        master_shifted = mesh.vertices[master_nodes] + shift_vec
        slave_coords = mesh.vertices[slave_nodes]

        tree = cKDTree(master_shifted)
        dists, match_idx = tree.query(slave_coords, k=1)
        if float(np.max(dists)) > tol:
            raise ValueError(
                f"Failed to match periodic boundary nodes within tol={tol} "
                f"(max mismatch={float(np.max(dists)):.3e})."
            )
        if np.unique(match_idx).size != master_nodes.size:
            raise ValueError("Periodic boundary node matching is not one-to-one.")

        matched_masters = master_nodes[match_idx]
        return cls(
            slave_nodes=slave_nodes,
            master_nodes=matched_masters,
            components=None if components is None else tuple(int(c) for c in components),
            offset=offset,
        )

    def to_mpcs(self, space: FunctionSpace) -> list[MultiPointConstraint]:
        """Expand periodic node pairs into individual DOF :class:`MultiPointConstraint`s."""
        comps = (
            tuple(range(space.n_components))
            if self.components is None
            else self.components
        )
        off_arr = np.asarray(self.offset, dtype=np.float64)
        mpcs: list[MultiPointConstraint] = []
        for idx, (s_node, m_node) in enumerate(zip(self.slave_nodes, self.master_nodes)):
            if int(s_node) == int(m_node):
                continue
            for c_pos, comp in enumerate(comps):
                if off_arr.ndim == 0:
                    off_val = float(off_arr)
                elif off_arr.ndim == 1 and off_arr.shape[0] == len(comps):
                    off_val = float(off_arr[c_pos])
                elif off_arr.ndim == 1 and off_arr.shape[0] == space.n_components:
                    off_val = float(off_arr[comp])
                elif off_arr.ndim == 2:
                    off_val = float(off_arr[idx, c_pos])
                else:
                    raise ValueError(f"Unsupported PeriodicBC offset shape {off_arr.shape}.")
                for slot in range(space.n_dofs_per_node):
                    s_dof = int(
                        space.dof_index(int(s_node), component=int(comp), enrichment=slot)[0]
                    )
                    m_dof = int(
                        space.dof_index(int(m_node), component=int(comp), enrichment=slot)[0]
                    )
                    mpcs.append(
                        MultiPointConstraint(
                            dependent_dof=s_dof,
                            independent_dofs=(m_dof,),
                            weights=(1.0,),
                            offset=off_val if slot == 0 else 0.0,
                        )
                    )
        return mpcs


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ConstraintReductionPlan:
    """Precomputed symbolic scatter plan for pure-JAX sparse ``K_red = T.T @ K_full @ T``.

    Built once on host via fully vectorized NumPy under ``jax.ensure_compile_time_eval()``
    so every numeric reduction runs in $O(\\text{nnz})$ purely on GPU with zero SciPy
    calls and zero dense $O(N^2)$ materialization.
    """

    red_pattern: SparsityPattern
    src_k_idx: jax.Array
    dst_red_idx: jax.Array
    weight: jax.Array
    n_full: int
    n_reduced: int

    def tree_flatten(self):
        children = (
            self.red_pattern,
            self.src_k_idx,
            self.dst_red_idx,
            self.weight,
        )
        aux_data = (int(self.n_full), int(self.n_reduced))
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        n_full, n_reduced = aux_data
        red_pattern, src_k_idx, dst_red_idx, weight = children
        return cls(
            red_pattern=red_pattern,
            src_k_idx=src_k_idx,
            dst_red_idx=dst_red_idx,
            weight=weight,
            n_full=n_full,
            n_reduced=n_reduced,
        )


def _build_reduction_plan_from_rows_cols(
    T_scipy: sp.csr_matrix,
    rows_K: np.ndarray,
    cols_K: np.ndarray,
) -> ConstraintReductionPlan:
    """Fully vectorized NumPy symbolic construction of :class:`ConstraintReductionPlan`."""
    n_full, n_red = int(T_scipy.shape[0]), int(T_scipy.shape[1])

    with jax.ensure_compile_time_eval():
        if n_red == 0:
            empty_i32 = jnp.zeros((0,), dtype=jnp.int32)
            empty_f64 = jnp.zeros((0,), dtype=jnp.float64)
            red_pattern = SparsityPattern(
                n_dofs=0,
                nnz=0,
                indptr=jnp.zeros((1,), dtype=jnp.int32),
                indices=empty_i32,
                rows=empty_i32,
                diag_idx=empty_i32,
                elem_to_csr=empty_i32,
            )
            return ConstraintReductionPlan(
                red_pattern=red_pattern,
                src_k_idx=empty_i32,
                dst_red_idx=empty_i32,
                weight=empty_f64,
                n_full=n_full,
                n_reduced=0,
            )

        rows_k = np.asarray(rows_K, dtype=np.int64)
        cols_k = np.asarray(cols_K, dtype=np.int64)
        t_indptr = np.asarray(T_scipy.indptr, dtype=np.int64)
        t_indices = np.asarray(T_scipy.indices, dtype=np.int64)
        t_data = np.asarray(T_scipy.data, dtype=np.float64)
        row_nnz = np.diff(t_indptr)
        max_row_nnz = int(row_nnz.max()) if row_nnz.size > 0 else 0

        if max_row_nnz <= 1:
            # Fast O(nnz_K) path for PeriodicBC + DirichletBC (at most 1 nonzero per row of T).
            row_col = np.full(n_full, -1, dtype=np.int64)
            row_val = np.zeros(n_full, dtype=np.float64)
            active = np.flatnonzero(row_nnz == 1)
            if active.size > 0:
                starts = t_indptr[active]
                row_col[active] = t_indices[starts]
                row_val[active] = t_data[starts]
            p_all = row_col[rows_k]
            q_all = row_col[cols_k]
            valid = (p_all >= 0) & (q_all >= 0)
            src_k_np = np.flatnonzero(valid).astype(np.int32)
            p_out = p_all[valid]
            q_out = q_all[valid]
            w_out = row_val[rows_k[valid]] * row_val[cols_k[valid]]
        else:
            # General vectorized segmented np.repeat path for arbitrary MultiPointConstraints.
            di = row_nnz[rows_k]
            dj = row_nnz[cols_k]
            pairs_per_e = di * dj
            nz_e = np.flatnonzero(pairs_per_e > 0)
            if nz_e.size == 0:
                src_k_np = np.empty((0,), dtype=np.int32)
                p_out = np.empty((0,), dtype=np.int64)
                q_out = np.empty((0,), dtype=np.int64)
                w_out = np.empty((0,), dtype=np.float64)
            else:
                cnt = pairs_per_e[nz_e]
                dj_nz = dj[nz_e]
                n_pairs = int(cnt.sum())
                src_k_np = np.repeat(nz_e, cnt).astype(np.int32)
                offsets = np.cumsum(cnt) - cnt
                k_local = np.arange(n_pairs, dtype=np.int64) - np.repeat(offsets, cnt)
                dj_rep = np.repeat(dj_nz, cnt)
                local_a = k_local // dj_rep
                local_b = k_local % dj_rep
                ptr_i = np.repeat(t_indptr[rows_k[nz_e]], cnt) + local_a
                ptr_j = np.repeat(t_indptr[cols_k[nz_e]], cnt) + local_b
                p_out = t_indices[ptr_i]
                q_out = t_indices[ptr_j]
                w_out = t_data[ptr_i] * t_data[ptr_j]

        # Guarantee all reduced diagonal entries (r, r) are present in red_pattern.
        diag_r = np.arange(n_red, dtype=np.int64)
        stride = np.int64(n_red)
        keys_m = p_out * stride + q_out
        keys_d = diag_r * stride + diag_r
        all_keys = np.concatenate((keys_m, keys_d)) if keys_m.size > 0 else keys_d
        unique_keys, inv = np.unique(all_keys, return_inverse=True)

        n_m = int(keys_m.shape[0])
        dst_red_np = inv[:n_m].astype(np.int32)
        diag_idx_np = inv[n_m:].astype(np.int32)

        u_rows = (unique_keys // stride).astype(np.int32)
        u_cols = (unique_keys % stride).astype(np.int32)
        nnz_red = int(unique_keys.shape[0])

        indptr_red = np.zeros(n_red + 1, dtype=np.int32)
        counts = np.bincount(u_rows, minlength=n_red)
        np.cumsum(counts, out=indptr_red[1:])

        ell_maps = build_ell_map_numpy(indptr_red, u_cols, n_red)
        if ell_maps is not None:
            ell_csr_idx_np, ell_indices_np, ell_mask_np = ell_maps
            ell_csr_idx = jnp.asarray(ell_csr_idx_np, dtype=jnp.int32)
            ell_indices = jnp.asarray(ell_indices_np, dtype=jnp.int32)
            ell_mask = jnp.asarray(ell_mask_np, dtype=jnp.bool_)
        else:
            ell_csr_idx = None
            ell_indices = None
            ell_mask = None

        red_pattern = SparsityPattern(
            n_dofs=n_red,
            nnz=nnz_red,
            indptr=jnp.asarray(indptr_red, dtype=jnp.int32),
            indices=jnp.asarray(u_cols, dtype=jnp.int32),
            rows=jnp.asarray(u_rows, dtype=jnp.int32),
            diag_idx=jnp.asarray(diag_idx_np, dtype=jnp.int32),
            elem_to_csr=jnp.zeros((0,), dtype=jnp.int32),
            ell_csr_idx=ell_csr_idx,
            ell_indices=ell_indices,
            ell_mask=ell_mask,
        )
        return ConstraintReductionPlan(
            red_pattern=red_pattern,
            src_k_idx=jnp.asarray(src_k_np, dtype=jnp.int32),
            dst_red_idx=jnp.asarray(dst_red_np, dtype=jnp.int32),
            weight=jnp.asarray(w_out, dtype=jnp.float64),
            n_full=n_full,
            n_reduced=n_red,
        )


class ConstraintSystem:
    """Consolidated ``float64`` linear constraint reduction ``u = T @ u_red + g``.

    Handles arbitrary combinations of Dirichlet BCs, periodic boundaries
    (including 2D/3D corner chains), and general multi-point constraints via
    exact Gaussian-substitution elimination on host before uploading ``T``,
    ``T.T``, ``(T * T).T``, ``M_dir``, ``g_mpc``, and ``g`` to GPU in ``float64``.
    """

    def __init__(
        self,
        n_full: int,
        T_scipy: sp.csr_matrix,
        g: np.ndarray,
        independent_dofs: np.ndarray,
        dependent_dofs: np.ndarray,
        *,
        M_dir_scipy: sp.csr_matrix | None = None,
        g_mpc: np.ndarray | None = None,
    ) -> None:
        self.n_full = int(n_full)
        self.n_reduced = int(T_scipy.shape[1])
        self.T_scipy = T_scipy.tocsr().astype(np.float64)
        self.T_scipy.sum_duplicates()
        self.T_scipy.eliminate_zeros()
        self.T_scipy.sort_indices()
        self.T_T_scipy = self.T_scipy.T.tocsr()
        self.T_T_scipy.sort_indices()

        T_sq_T_scipy = self.T_scipy.multiply(self.T_scipy).T.tocsr()
        T_sq_T_scipy.sum_duplicates()
        T_sq_T_scipy.eliminate_zeros()
        T_sq_T_scipy.sort_indices()
        self.T_sq_T_scipy = T_sq_T_scipy

        if M_dir_scipy is None:
            M_dir_sc = sp.csr_matrix((self.n_full, self.n_full), dtype=np.float64)
        else:
            M_dir_sc = M_dir_scipy.tocsr().astype(np.float64)
            M_dir_sc.sum_duplicates()
            M_dir_sc.eliminate_zeros()
            M_dir_sc.sort_indices()
        self.M_dir_scipy = M_dir_sc

        g_arr = np.asarray(g, dtype=np.float64)
        g_mpc_arr = g_arr.copy() if g_mpc is None else np.asarray(g_mpc, dtype=np.float64)

        with jax.ensure_compile_time_eval():
            self.T = CSRMatrix.from_scipy(self.T_scipy, dtype=jnp.float64)
            self.T_transpose = CSRMatrix.from_scipy(self.T_T_scipy, dtype=jnp.float64)
            self.T_sq_transpose = CSRMatrix.from_scipy(self.T_sq_T_scipy, dtype=jnp.float64)
            self.M_dir = CSRMatrix.from_scipy(self.M_dir_scipy, dtype=jnp.float64)
            self.g = jnp.asarray(g_arr, dtype=jnp.float64)
            self.g_mpc = jnp.asarray(g_mpc_arr, dtype=jnp.float64)
            self.independent_dofs = np.asarray(independent_dofs, dtype=np.int32)
            self.dependent_dofs = np.asarray(dependent_dofs, dtype=np.int32)
            self._indep_jax = jnp.asarray(self.independent_dofs, dtype=jnp.int32)

        self._pattern_plan_cache: dict[
            int, tuple[weakref.ref[SparsityPattern], ConstraintReductionPlan]
        ] = {}
        self._plan_cache: dict[
            tuple[Any, ...],
            tuple[weakref.ref[Any], weakref.ref[Any], ConstraintReductionPlan],
        ] = {}

    @classmethod
    def from_bcs(
        cls,
        space: FunctionSpace,
        dirichlet_bcs: Sequence[DirichletBC] = (),
        constraints: Sequence[MultiPointConstraint | PeriodicBC] = (),
        *,
        hanging_constraints: Sequence[MultiPointConstraint] = (),
    ) -> ConstraintSystem:
        """Build a consolidated ``ConstraintSystem`` from Dirichlet BCs and MPC/Periodic BCs.

        Tracks linear propagation of Dirichlet values ``M_dir`` alongside constant MPC
        offsets ``g_mpc`` through Gaussian elimination so dynamic Dirichlet overrides
        satisfy ``g(dir_vals) = M_dir @ dir_vals + g_mpc`` inside ``jax.jit``.
        When a DOF is a dependent DOF of ``hanging_constraints`` AND also appears in
        ``dirichlet_bcs``, direct Dirichlet clamping is skipped on that hanging DOF so
        it inherits its boundary value continuously from its master DOFs.
        """
        n_full = space.n_dofs
        # Mapping: dep_dof -> (terms: dict[other_dof, coeff], mpc_off: float, dir_terms: dict[dir_dof, coeff])
        # representing u[dep_dof] = sum_k terms[k]*u[k] + mpc_off + sum_d dir_terms[d]*dir_full[d].
        rules: dict[int, tuple[dict[int, float], float, dict[int, float]]] = {}

        hang_list: list[MultiPointConstraint] = []
        for hm in hanging_constraints:
            if not isinstance(hm, MultiPointConstraint):
                raise TypeError(
                    f"hanging_constraints entries must be MultiPointConstraint, got {type(hm).__name__}."
                )
            hang_list.append(hm)

        if not hang_list:
            space_hang = getattr(space, "hanging_constraints", ())
            if space_hang:
                space_hang_set = set(space_hang)
                for item in constraints:
                    if isinstance(item, MultiPointConstraint) and item in space_hang_set:
                        hang_list.append(item)

        compiled_dir = compile_dirichlet_bcs(space, dirichlet_bcs)
        dir_full_np = np.asarray(compiled_dir.full_values, dtype=np.float64)

        def _expand(
            expr: dict[int, float],
            mpc_off: float,
            dir_terms: dict[int, float],
        ) -> tuple[dict[int, float], float, dict[int, float]]:
            """Substitute all currently known dependent DOFs out of (expr, mpc_off, dir_terms)."""
            cur = dict(expr)
            cur_mpc = float(mpc_off)
            cur_dir = dict(dir_terms)
            for _ in range(n_full + 1):
                dep_in_cur = [d for d in cur if d in rules]
                if not dep_in_cur:
                    break
                for d in dep_in_cur:
                    w = cur.pop(d)
                    if abs(w) <= 1e-15:
                        continue
                    r_terms, r_mpc, r_dir = rules[d]
                    cur_mpc += w * r_mpc
                    for dd, dc in r_dir.items():
                        nv_d = cur_dir.get(dd, 0.0) + w * dc
                        if abs(nv_d) <= 1e-15:
                            cur_dir.pop(dd, None)
                        else:
                            cur_dir[dd] = nv_d
                    for k, rk in r_terms.items():
                        new_v = cur.get(k, 0.0) + w * rk
                        if abs(new_v) <= 1e-15:
                            cur.pop(k, None)
                        else:
                            cur[k] = new_v
            else:
                raise ValueError("Cyclic dependency detected in linear constraints.")
            return cur, cur_mpc, cur_dir

        def _add_equation(
            lhs_dof: int, rhs_terms: dict[int, float], rhs_off: float
        ) -> None:
            # Equation: 1 * u[lhs_dof] - sum(rhs_terms) = rhs_off
            eq: dict[int, float] = {lhs_dof: 1.0}
            for k, w in rhs_terms.items():
                eq[k] = eq.get(k, 0.0) - float(w)
            eq, mpc_sub, dir_sub = _expand(eq, -float(rhs_off), {})
            # sum_k eq[k] u[k] + mpc_sub + sum_d dir_sub[d] d_val[d] = 0
            rhs_mpc = -mpc_sub
            rhs_dir = {dd: -dc for dd, dc in dir_sub.items() if abs(dc) > 1e-15}
            rhs_val = rhs_mpc + sum(dc * float(dir_full_np[dd]) for dd, dc in rhs_dir.items())
            eq = {k: v for k, v in eq.items() if abs(v) > 1e-13}
            if not eq:
                if abs(rhs_val) > 1e-10:
                    raise ValueError(
                        f"Inconsistent linear constraints (residual={rhs_val:.3e})."
                    )
                return

            # Prefer eliminating lhs_dof if still present with nonzero pivot, else highest DOF.
            if lhs_dof in eq and abs(eq[lhs_dof]) > 1e-13:
                pivot = lhs_dof
            else:
                pivot = max(eq.keys(), key=lambda k: (abs(eq[k]) > 1e-8, k))
            piv_val = eq.pop(pivot)
            new_terms = {k: -v / piv_val for k, v in eq.items()}
            new_mpc = rhs_mpc / piv_val
            new_dir = {dd: dc / piv_val for dd, dc in rhs_dir.items()}
            rules[pivot] = (new_terms, new_mpc, new_dir)

            # Back-substitute the new pivot into existing rules so rules stay fully reduced.
            for dep in list(rules.keys()):
                if dep == pivot:
                    continue
                t_map, t_mpc, t_dir = rules[dep]
                if pivot in t_map:
                    w = t_map.pop(pivot)
                    t_mpc += w * new_mpc
                    for dd, dc in new_dir.items():
                        nv_d = t_dir.get(dd, 0.0) + w * dc
                        if abs(nv_d) <= 1e-15:
                            t_dir.pop(dd, None)
                        else:
                            t_dir[dd] = nv_d
                    for k, rk in new_terms.items():
                        nv = t_map.get(k, 0.0) + w * rk
                        if abs(nv) <= 1e-15:
                            t_map.pop(k, None)
                        else:
                            t_map[k] = nv
                    rules[dep] = (t_map, t_mpc, t_dir)

        # 1. Eliminate hanging_constraints first so the exact dependent DOFs of the
        # C^0-conforming subspace (including multi-face/multi-level chains) are known
        # before clamping remaining free boundary DOFs via DirichletBC.
        for hm in hang_list:
            rhs_map: dict[int, float] = {}
            for ind_dof, w in zip(hm.independent_dofs, hm.weights):
                rhs_map[ind_dof] = rhs_map.get(ind_dof, 0.0) + w
            _add_equation(hm.dependent_dof, rhs_map, hm.offset)

        hang_reduced_deps = tuple(rules.keys())
        hang_reduced_set = set(hang_reduced_deps)

        # 2. Insert compiled Dirichlet BCs on non-hanging-dependent DOFs and back-substitute
        # into hanging rules so dynamic Dirichlet propagation (M_dir) stays exact in jax.jit.
        for dof in np.asarray(compiled_dir.dep_dofs, dtype=np.int32):
            d_int = int(dof)
            if d_int in hang_reduced_set:
                continue
            rules[d_int] = ({}, 0.0, {d_int: 1.0})
            for dep in hang_reduced_deps:
                t_map, t_mpc, t_dir = rules[dep]
                if d_int in t_map:
                    w = t_map.pop(d_int)
                    nv_d = t_dir.get(d_int, 0.0) + w
                    if abs(nv_d) <= 1e-15:
                        t_dir.pop(d_int, None)
                    else:
                        t_dir[d_int] = nv_d
                    rules[dep] = (t_map, t_mpc, t_dir)

        # 3. Expand user PeriodicBC and MultiPointConstraint items and eliminate.
        user_mpcs: list[MultiPointConstraint] = []
        hang_exact_set = set(hang_list)
        for item in constraints:
            if isinstance(item, PeriodicBC):
                user_mpcs.extend(item.to_mpcs(space))
            elif isinstance(item, MultiPointConstraint):
                if item not in hang_exact_set:
                    user_mpcs.append(item)
            else:
                raise TypeError(
                    f"Expected MultiPointConstraint or PeriodicBC, got {type(item).__name__}."
                )

        for mpc in user_mpcs:
            rhs_map = {}
            for ind_dof, w in zip(mpc.independent_dofs, mpc.weights):
                rhs_map[ind_dof] = rhs_map.get(ind_dof, 0.0) + w
            _add_equation(mpc.dependent_dof, rhs_map, mpc.offset)

        # 3. Assemble sparse T (n_full, n_reduced), M_dir (n_full, n_full), g_mpc, and g.
        is_dep = np.zeros(n_full, dtype=bool)
        if rules:
            is_dep[list(rules.keys())] = True
        indep_dofs = np.flatnonzero(~is_dep).astype(np.int32)
        dep_dofs = np.flatnonzero(is_dep).astype(np.int32)
        n_red = int(indep_dofs.shape[0])

        dof_to_red = np.full(n_full, -1, dtype=np.int32)
        dof_to_red[indep_dofs] = np.arange(n_red, dtype=np.int32)

        rows_list: list[int] = list(indep_dofs.tolist())
        cols_list: list[int] = list(range(n_red))
        vals_list: list[float] = [1.0] * n_red
        g_mpc = np.zeros(n_full, dtype=np.float64)

        mdir_rows: list[int] = []
        mdir_cols: list[int] = []
        mdir_vals: list[float] = []

        for dep, (terms, mpc_off, dir_terms) in rules.items():
            g_mpc[dep] = mpc_off
            for k, w in terms.items():
                col = int(dof_to_red[k])
                assert col >= 0
                rows_list.append(dep)
                cols_list.append(col)
                vals_list.append(w)
            for dd, dc in dir_terms.items():
                if abs(dc) > 1e-15:
                    mdir_rows.append(dep)
                    mdir_cols.append(dd)
                    mdir_vals.append(dc)

        T_scipy = sp.coo_matrix(
            (
                np.asarray(vals_list, dtype=np.float64),
                (
                    np.asarray(rows_list, dtype=np.int32),
                    np.asarray(cols_list, dtype=np.int32),
                ),
            ),
            shape=(n_full, n_red),
            dtype=np.float64,
        ).tocsr()

        M_dir_scipy = sp.coo_matrix(
            (
                np.asarray(mdir_vals, dtype=np.float64),
                (
                    np.asarray(mdir_rows, dtype=np.int32),
                    np.asarray(mdir_cols, dtype=np.int32),
                ),
            ),
            shape=(n_full, n_full),
            dtype=np.float64,
        ).tocsr()

        g = (M_dir_scipy @ dir_full_np) + g_mpc

        return cls(
            n_full=n_full,
            T_scipy=T_scipy,
            g=g,
            independent_dofs=indep_dofs,
            dependent_dofs=dep_dofs,
            M_dir_scipy=M_dir_scipy,
            g_mpc=g_mpc,
        )

    def build_reduction_plan(self, pattern: SparsityPattern) -> ConstraintReductionPlan:
        """Build (or retrieve cached) symbolic :class:`ConstraintReductionPlan` for ``pattern``."""
        pat_id = id(pattern)
        entry = self._pattern_plan_cache.get(pat_id)
        if entry is not None:
            pat_ref, cached_plan = entry
            if pat_ref() is pattern:
                return cached_plan
        with jax.ensure_compile_time_eval():
            rows_np = np.asarray(pattern.rows, dtype=np.int64)
            cols_np = np.asarray(pattern.indices, dtype=np.int64)
            plan = _build_reduction_plan_from_rows_cols(self.T_scipy, rows_np, cols_np)
        if not _in_jax_trace():
            self_ref = weakref.ref(self)

            def _evict_pattern(
                ref: weakref.ref[SparsityPattern], _key: int = pat_id
            ) -> None:
                inst = self_ref()
                if inst is not None:
                    cur = inst._pattern_plan_cache.get(_key)
                    if cur is not None and cur[0] is ref:
                        inst._pattern_plan_cache.pop(_key, None)

            self._pattern_plan_cache[pat_id] = (
                weakref.ref(pattern, _evict_pattern),
                plan,
            )
        return plan

    def offset_from_dirichlet_jax(self, dir_full_values: jax.Array) -> jax.Array:
        """Compute full constraint offset ``g = M_dir @ dir_full_values + g_mpc`` purely in JAX.

        Short-circuits immediately to ``self.g_mpc`` when ``self.M_dir.nnz == 0``.
        """
        if self.M_dir.nnz == 0:
            return self.g_mpc
        return self.M_dir.matvec(jnp.asarray(dir_full_values, dtype=jnp.float64)) + self.g_mpc

    def prolongate(self, u_red: jax.Array, g: jax.Array | None = None) -> jax.Array:
        """Reconstruct full DOF vector ``u = T @ u_red + g`` on GPU."""
        g_eff = self.g if g is None else jnp.asarray(g, dtype=self.g.dtype)
        if self.n_reduced == 0 or self.T.nnz == 0:
            return g_eff
        return self.T.matvec(u_red) + g_eff

    def restrict_residual(self, r_full: jax.Array) -> jax.Array:
        """Restrict full residual ``r_red = T.T @ r_full`` on GPU."""
        if self.n_reduced == 0:
            return jnp.zeros((0,), dtype=r_full.dtype)
        if self.T_transpose.nnz == 0:
            return jnp.zeros((self.n_reduced,), dtype=r_full.dtype)
        return self.T_transpose.matvec(r_full)

    def reduce_initial_guess(self, u0_full: jax.Array) -> jax.Array:
        """Extract reduced independent-DOF initial guess from a full vector."""
        if self.n_reduced == 0:
            return jnp.zeros((0,), dtype=u0_full.dtype)
        return u0_full[self._indep_jax]

    def reduce_diagonal_jax(self, diag_full: jax.Array) -> jax.Array:
        """Compute exact sparse diagonal approximation ``(T * T).T @ diag_full`` on GPU."""
        if self.n_reduced == 0:
            return jnp.zeros((0,), dtype=diag_full.dtype)
        if self.T_sq_transpose.nnz == 0:
            return jnp.zeros((self.n_reduced,), dtype=diag_full.dtype)
        return self.T_sq_transpose.matvec(diag_full)

    def reduce_matrix_csr_jax(
        self,
        K_full: CSRMatrix,
        plan: ConstraintReductionPlan,
    ) -> CSRMatrix:
        """Pure-JAX $O(\\text{nnz})$ sparse reduction ``K_red = T.T @ K_full @ T``."""
        if plan.n_reduced == 0:
            return CSRMatrix(
                data=jnp.zeros((0,), dtype=K_full.data.dtype),
                indices=plan.red_pattern.indices,
                indptr=plan.red_pattern.indptr,
                shape=(0, 0),
            )
        red_data = (
            jnp.zeros((plan.red_pattern.nnz,), dtype=K_full.data.dtype)
            .at[plan.dst_red_idx]
            .add(plan.weight * K_full.data[plan.src_k_idx])
        )
        ell_data, ell_indices = _gather_ell_data(red_data, plan.red_pattern)
        return CSRMatrix(
            data=red_data,
            indices=plan.red_pattern.indices,
            indptr=plan.red_pattern.indptr,
            shape=(self.n_reduced, self.n_reduced),
            ell_data=ell_data,
            ell_indices=ell_indices,
        )

    def reduce_matrix_csr(
        self,
        K_full: CSRMatrix,
        plan: ConstraintReductionPlan | None = None,
    ) -> CSRMatrix:
        """Compute reduced sparse operator ``K_red = T.T @ K_full @ T`` purely in JAX.

        Never invokes ``K_full.to_scipy_csr()`` or dense materialization.
        """
        if plan is not None:
            return self.reduce_matrix_csr_jax(K_full, plan)

        key = (
            "csr",
            K_full.shape,
            int(K_full.data.shape[0]),
            id(K_full.indptr),
            id(K_full.indices),
        )
        cached: ConstraintReductionPlan | None = None
        entry = self._plan_cache.get(key)
        if entry is not None:
            indptr_ref, indices_ref, cached_plan = entry
            if indptr_ref() is K_full.indptr and indices_ref() is K_full.indices:
                cached = cached_plan
        if cached is None:
            with jax.ensure_compile_time_eval():
                indptr_np = np.asarray(K_full.indptr, dtype=np.int64)
                cols_np = np.asarray(K_full.indices, dtype=np.int64)
                n_rows = int(K_full.shape[0])
                rows_np = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(indptr_np))
                cached = _build_reduction_plan_from_rows_cols(
                    self.T_scipy, rows_np, cols_np
                )
            if not _in_jax_trace():
                try:
                    self_ref = weakref.ref(self)

                    def _evict_csr(
                        ref: weakref.ref[Any], _key: tuple[Any, ...] = key
                    ) -> None:
                        inst = self_ref()
                        if inst is not None:
                            cur = inst._plan_cache.get(_key)
                            if cur is not None and (cur[0] is ref or cur[1] is ref):
                                inst._plan_cache.pop(_key, None)

                    ip_ref = weakref.ref(K_full.indptr, _evict_csr)
                    ix_ref = weakref.ref(K_full.indices, _evict_csr)
                except TypeError:
                    ip_ref = None
                    ix_ref = None

                if ip_ref is not None and ix_ref is not None:
                    while len(self._plan_cache) >= _MAX_CSR_PLAN_CACHE:
                        oldest_key = next(iter(self._plan_cache))
                        self._plan_cache.pop(oldest_key, None)
                    self._plan_cache[key] = (ip_ref, ix_ref, cached)
        return self.reduce_matrix_csr_jax(K_full, cached)

    def reduce_matvec(
        self,
        full_matvec: Callable[[jax.Array], jax.Array],
    ) -> Callable[[jax.Array], jax.Array]:
        """Pure-JAX matrix-free reduced operator ``v -> T.T @ full_matvec(T @ v)``."""
        if self.n_reduced == 0:
            def _empty_mv(v_red: jax.Array) -> jax.Array:
                return jnp.zeros((0,), dtype=v_red.dtype)
            return _empty_mv

        def _mv(v_red: jax.Array) -> jax.Array:
            return self.T_transpose.matvec(full_matvec(self.T.matvec(v_red)))

        return _mv
