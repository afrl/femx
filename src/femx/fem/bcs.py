"""Dirichlet, Neumann, periodic, and linear multi-point boundary conditions (float64)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from jetsci.jax_linear import CSRMatrix

from ..mesh.mesh import Mesh
from ..reference.elements import get_reference_element
from ..reference.quadrature import make_quadrature
from .geometry import compute_facet_geometry
from .space import FunctionSpace

SpatialValue = float | int | Sequence[float] | np.ndarray | jax.Array | Callable[[np.ndarray], Any]


def _spatial_values_equal(a: SpatialValue, b: SpatialValue) -> bool:
    """Array- and callable-safe equality check for BC values and offsets."""
    if a is b:
        return True
    if callable(a) or callable(b):
        return False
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


def _evaluate_bc_values(
    value: SpatialValue,
    coords: np.ndarray,
    n_components: int,
    component: int | None,
) -> np.ndarray:
    """Evaluate a scalar, vector, array, or spatial callable on ``coords`` of shape ``(M, D)``.

    Returns shape ``(M,)`` when ``component is not None`` and ``(M, n_components)``
    when ``component is None``.
    """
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
        return cls(nodes=np.atleast_1d(np.asarray(nodes, dtype=np.int32)), value=value, component=component)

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
        """Create a Dirichlet BC on all nodes belonging to tagged boundary ``tag``."""
        facets = mesh.facets_with_tag(tag)
        nodes = np.unique(facets.ravel()).astype(np.int32) if facets.size > 0 else np.empty((0,), dtype=np.int32)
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


@dataclass(frozen=True)
class NeumannBC:
    """Natural (Neumann) traction/flux boundary condition or concentrated nodal load."""

    kind: str
    value: SpatialValue
    component: int | None = None
    facets: np.ndarray | None = None
    nodes: np.ndarray | None = None

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, NeumannBC):
            return NotImplemented
        return (
            self.kind == other.kind
            and self.component == other.component
            and _optional_int_arrays_equal(self.facets, other.facets)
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
        facets = mesh.locate_boundary_facets(predicate, on_midpoint=on_midpoint)
        return cls(kind="boundary", value=value, component=component, facets=facets)

    @classmethod
    def on_facets(
        cls,
        facets: np.ndarray,
        value: SpatialValue,
        component: int | None = None,
    ) -> NeumannBC:
        """Create a distributed boundary traction/flux BC on explicit facet connectivity."""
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
        return cls.on_facets(mesh.facets_with_tag(tag), value=value, component=component)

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


def integrate_neumann_bc(space: FunctionSpace, bc: NeumannBC) -> jax.Array:
    """Integrate a single :class:`NeumannBC` into a global nodal load vector ``(V, U)``."""
    f_nodes = jnp.zeros((space.n_nodes, space.n_components), dtype=jnp.float64)

    if bc.kind == "nodal":
        assert bc.nodes is not None
        if bc.nodes.size == 0:
            return f_nodes
        coords = space.mesh.vertices[bc.nodes]
        vals = _evaluate_bc_values(bc.value, coords, space.n_components, bc.component)
        nodes_jax = jnp.asarray(bc.nodes, dtype=jnp.int32)
        if bc.component is not None:
            comp = int(bc.component)
            if comp < 0 or comp >= space.n_components:
                raise ValueError(f"NeumannBC component {comp} out of range.")
            return f_nodes.at[nodes_jax, comp].add(jnp.asarray(vals, dtype=jnp.float64))
        return f_nodes.at[nodes_jax].add(jnp.asarray(vals, dtype=jnp.float64))

    if bc.kind == "boundary":
        assert bc.facets is not None
        facets = bc.facets
        if facets.shape[0] == 0:
            return f_nodes

        fct = space.mesh.cell_type.facet_cell_type
        if fct is None:
            fg = compute_facet_geometry(space.mesh.vertices, facets)
        else:
            fref = get_reference_element(fct, space.mesh.degree)
            fquad = make_quadrature(fct, fref.default_quadrature_degree())
            fg = compute_facet_geometry(space.mesh.vertices, facets, fref, fquad)

        n_facets, n_qf, dim = fg.x_q.shape
        x_flat = np.asarray(fg.x_q, dtype=np.float64).reshape(n_facets * n_qf, dim)
        vals = _evaluate_bc_values(bc.value, x_flat, space.n_components, bc.component)
        if bc.component is not None:
            comp = int(bc.component)
            if comp < 0 or comp >= space.n_components:
                raise ValueError(f"NeumannBC component {comp} out of range.")
            t_q = jnp.zeros((n_facets, n_qf, space.n_components), dtype=jnp.float64)
            t_q = t_q.at[:, :, comp].set(
                jnp.asarray(vals, dtype=jnp.float64).reshape(n_facets, n_qf)
            )
        else:
            t_q = jnp.asarray(vals, dtype=jnp.float64).reshape(
                n_facets, n_qf, space.n_components
            )

        f_facet = jnp.einsum("qn,fqu,fq->fnu", fg.phi, t_q, fg.dsW)
        facets_jax = jnp.asarray(facets, dtype=jnp.int32)
        return f_nodes.at[facets_jax].add(f_facet)

    raise ValueError(f"Unknown NeumannBC kind: {bc.kind!r}")


def _map_facets_to_parent_cells(
    space: FunctionSpace,
    facets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map each boundary facet to ``(parent_cell_idx, local_facet_idx)``."""
    cells = space.mesh.cells
    local_facets = space.element.facet_local_nodes
    lookup: dict[tuple[int, ...], tuple[int, int]] = {}
    for e in range(cells.shape[0]):
        cell = cells[e]
        for lf, lnodes in enumerate(local_facets):
            key = tuple(sorted(int(cell[i]) for i in lnodes))
            lookup[key] = (e, lf)

    parent_cells = np.empty((facets.shape[0],), dtype=np.int32)
    local_idx = np.empty((facets.shape[0],), dtype=np.int32)
    for f in range(facets.shape[0]):
        key = tuple(sorted(int(v) for v in facets[f]))
        if key not in lookup:
            raise ValueError(f"Facet {facets[f].tolist()} not found in mesh cells.")
        parent_cells[f], local_idx[f] = lookup[key]
    return parent_cells, local_idx


def integrate_neumann_bc_dofs(space: FunctionSpace, bc: NeumannBC) -> jax.Array:
    """Integrate a :class:`NeumannBC` directly into a global DOF load vector ``(n_dofs,)``.

    Handles standard spaces, shifted nodal Partition-of-Unity test spaces (evaluating
    the exact facet trace of ``test_basis``), and spaces with interior bubbles (whose
    boundary traces vanish identically).
    """
    if space.n_nodal_enrichments == 0:
        f_nodes = integrate_neumann_bc(space, bc)  # (V, U)
        if space.n_dofs == space.n_nodal_global_dofs:
            return f_nodes.ravel()
        out = space.zeros()
        return out.at[: space.n_nodal_global_dofs].set(f_nodes.ravel())

    # Enriched nodal PU space:
    u_comp = space.n_components
    out = space.zeros()

    if bc.kind == "nodal":
        # Shifted nodal PU test functions vanish at every mesh vertex, so nodal
        # point loads act purely on primary vertex DOFs (slot 0).
        assert bc.nodes is not None
        if bc.nodes.size == 0:
            return out
        coords = space.mesh.vertices[bc.nodes]
        vals = _evaluate_bc_values(bc.value, coords, u_comp, bc.component)
        dofs = jnp.asarray(
            space.dof_index(bc.nodes, component=bc.component, enrichment=0),
            dtype=jnp.int32,
        )
        return out.at[dofs].add(jnp.asarray(vals, dtype=jnp.float64).ravel())

    if bc.kind == "boundary":
        assert bc.facets is not None
        facets = bc.facets
        if facets.shape[0] == 0:
            return out
        fct = space.mesh.cell_type.facet_cell_type
        if fct is None:
            # 0D point facets: shifted PU modes vanish at mesh vertices.
            f_nodes = integrate_neumann_bc(space, bc)
            prim_dofs = jnp.asarray(
                space.dof_index(
                    np.arange(space.n_nodes, dtype=np.int32), component=None, enrichment=0
                ),
                dtype=jnp.int32,
            )
            return out.at[prim_dofs].add(f_nodes.ravel())

        fref = get_reference_element(fct, space.mesh.degree)
        fquad = make_quadrature(fct, max(fref.default_quadrature_degree() + 2, 4))
        fg = compute_facet_geometry(space.mesh.vertices, facets, fref, fquad)

        n_facets, n_qf, dim = fg.x_q.shape
        x_flat = np.asarray(fg.x_q, dtype=np.float64).reshape(n_facets * n_qf, dim)
        vals = _evaluate_bc_values(bc.value, x_flat, u_comp, bc.component)
        if bc.component is not None:
            comp = int(bc.component)
            t_q = jnp.zeros((n_facets, n_qf, u_comp), dtype=jnp.float64)
            t_q = t_q.at[:, :, comp].set(
                jnp.asarray(vals, dtype=jnp.float64).reshape(n_facets, n_qf)
            )
        else:
            t_q = jnp.asarray(vals, dtype=jnp.float64).reshape(n_facets, n_qf, u_comp)

        # Map facet quadrature points into each owning cell's reference coordinates
        # and evaluate the exact test_basis trace.
        parent_cells, local_fidx = _map_facets_to_parent_cells(space, facets)
        ref_nodes = space.element.reference_nodes  # (N, P)
        p_dim = space.element.parametric_dim
        local_facets = space.element.facet_local_nodes
        phi_f = np.asarray(fg.phi, dtype=np.float64)  # (Q_f, N_f)

        xi_cells = np.zeros((n_facets, n_qf, p_dim), dtype=np.float64)
        for f in range(n_facets):
            lnodes = list(local_facets[int(local_fidx[f])])
            # Align facet node ordering with owning cell's local facet node ordering.
            cell_verts = space.mesh.cells[int(parent_cells[f])]
            cell_facet_global = [int(cell_verts[i]) for i in lnodes]
            perm = [cell_facet_global.index(int(v)) for v in facets[f]]
            ordered_ref = ref_nodes[[lnodes[p] for p in perm]]  # (N_f, P)
            xi_cells[f] = phi_f @ ordered_ref  # (Q_f, P)

        assert space.test_basis is not None
        n_nodal_loc = space.n_local_nodal_shape_functions
        test_vals = jax.vmap(
            jax.vmap(lambda pt: space.test_basis.eval_point(pt)[:n_nodal_loc])
        )(jnp.asarray(xi_cells, dtype=jnp.float64))  # (F, Q_f, N_nodal)

        f_local = jnp.einsum("fqn,fqu,fq->fnu", test_vals, t_q, fg.dsW).reshape(n_facets, -1)
        facet_dofs = space.nodal_elem_dofs[jnp.asarray(parent_cells, dtype=jnp.int32)]
        return out.at[facet_dofs].add(f_local)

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
                    s_dof = int(space.dof_index(int(s_node), component=int(comp), enrichment=slot)[0])
                    m_dof = int(space.dof_index(int(m_node), component=int(comp), enrichment=slot)[0])
                    mpcs.append(
                        MultiPointConstraint(
                            dependent_dof=s_dof,
                            independent_dofs=(m_dof,),
                            weights=(1.0,),
                            offset=off_val if slot == 0 else 0.0,
                        )
                    )
        return mpcs


class ConstraintSystem:
    """Consolidated ``float64`` linear constraint reduction ``u = T @ u_red + g``.

    Handles arbitrary combinations of Dirichlet BCs, periodic boundaries
    (including 2D/3D corner chains), and general multi-point constraints via
    exact Gaussian-substitution elimination on host before uploading ``T``,
    ``T.T``, and ``g`` to GPU in ``float64``.
    """

    def __init__(
        self,
        n_full: int,
        T_scipy: sp.csr_matrix,
        g: np.ndarray,
        independent_dofs: np.ndarray,
        dependent_dofs: np.ndarray,
    ) -> None:
        self.n_full = int(n_full)
        self.n_reduced = int(T_scipy.shape[1])
        self.T_scipy = T_scipy.tocsr().astype(np.float64)
        self.T_scipy.sum_duplicates()
        self.T_scipy.eliminate_zeros()
        self.T_scipy.sort_indices()
        self.T_T_scipy = self.T_scipy.T.tocsr()
        self.T_T_scipy.sort_indices()

        self.T = CSRMatrix.from_scipy(self.T_scipy, dtype=jnp.float64)
        self.T_transpose = CSRMatrix.from_scipy(self.T_T_scipy, dtype=jnp.float64)
        self.g = jnp.asarray(g, dtype=jnp.float64)
        self.independent_dofs = np.asarray(independent_dofs, dtype=np.int32)
        self.dependent_dofs = np.asarray(dependent_dofs, dtype=np.int32)
        self._indep_jax = jnp.asarray(self.independent_dofs, dtype=jnp.int32)

    @classmethod
    def from_bcs(
        cls,
        space: FunctionSpace,
        dirichlet_bcs: Sequence[DirichletBC] = (),
        constraints: Sequence[MultiPointConstraint | PeriodicBC] = (),
    ) -> ConstraintSystem:
        """Build a consolidated ``ConstraintSystem`` from Dirichlet BCs and MPC/Periodic BCs."""
        n_full = space.n_dofs
        # Mapping: dep_dof -> (dict[other_dof, coeff], offset) representing
        # u[dep_dof] = sum_k coeff * u[k] + offset.
        rules: dict[int, tuple[dict[int, float], float]] = {}

        def _expand(expr: dict[int, float], off: float) -> tuple[dict[int, float], float]:
            """Substitute all currently known dependent DOFs out of (expr, off)."""
            cur = dict(expr)
            cur_off = float(off)
            for _ in range(n_full + 1):
                dep_in_cur = [d for d in cur if d in rules]
                if not dep_in_cur:
                    break
                for d in dep_in_cur:
                    w = cur.pop(d)
                    if abs(w) <= 1e-15:
                        continue
                    r_terms, r_off = rules[d]
                    cur_off += w * r_off
                    for k, rk in r_terms.items():
                        new_v = cur.get(k, 0.0) + w * rk
                        if abs(new_v) <= 1e-15:
                            cur.pop(k, None)
                        else:
                            cur[k] = new_v
            else:
                raise ValueError("Cyclic dependency detected in linear constraints.")
            return cur, cur_off

        def _add_equation(lhs_dof: int, rhs_terms: dict[int, float], rhs_off: float) -> None:
            # Equation: 1 * u[lhs_dof] - sum(rhs_terms) = rhs_off
            # Rearranged to homogeneous-left: sum_k a_k u_k = rhs_off
            eq: dict[int, float] = {lhs_dof: 1.0}
            for k, w in rhs_terms.items():
                eq[k] = eq.get(k, 0.0) - float(w)
            eq, off_sub = _expand(eq, -float(rhs_off))
            # Now sum_k eq[k] u[k] + off_sub = 0  =>  sum_k eq[k] u[k] = -off_sub
            rhs_val = -off_sub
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
            new_off = rhs_val / piv_val
            rules[pivot] = (new_terms, new_off)

            # Back-substitute the new pivot into existing rules so rules stay fully reduced.
            for dep in list(rules.keys()):
                if dep == pivot:
                    continue
                t_map, t_off = rules[dep]
                if pivot in t_map:
                    w = t_map.pop(pivot)
                    t_off += w * new_off
                    for k, rk in new_terms.items():
                        nv = t_map.get(k, 0.0) + w * rk
                        if abs(nv) <= 1e-15:
                            t_map.pop(k, None)
                        else:
                            t_map[k] = nv
                    rules[dep] = (t_map, t_off)

        # 1. Insert compiled Dirichlet BCs first (last-wins deduplicated).
        compiled_dir = compile_dirichlet_bcs(space, dirichlet_bcs)
        for dof, val in zip(
            np.asarray(compiled_dir.dep_dofs, dtype=np.int32),
            np.asarray(compiled_dir.values, dtype=np.float64),
        ):
            rules[int(dof)] = ({}, float(val))

        # 2. Expand PeriodicBC and MultiPointConstraint items and eliminate.
        all_mpcs: list[MultiPointConstraint] = []
        for item in constraints:
            if isinstance(item, PeriodicBC):
                all_mpcs.extend(item.to_mpcs(space))
            elif isinstance(item, MultiPointConstraint):
                all_mpcs.append(item)
            else:
                raise TypeError(
                    f"Expected MultiPointConstraint or PeriodicBC, got {type(item).__name__}."
                )

        for mpc in all_mpcs:
            rhs_map: dict[int, float] = {}
            for ind_dof, w in zip(mpc.independent_dofs, mpc.weights):
                rhs_map[ind_dof] = rhs_map.get(ind_dof, 0.0) + w
            _add_equation(mpc.dependent_dof, rhs_map, mpc.offset)

        # 3. Assemble sparse transformation T (n_full, n_reduced) and offset g (n_full,).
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
        g = np.zeros(n_full, dtype=np.float64)

        for dep, (terms, off) in rules.items():
            g[dep] = off
            for k, w in terms.items():
                col = int(dof_to_red[k])
                assert col >= 0
                rows_list.append(dep)
                cols_list.append(col)
                vals_list.append(w)

        T_scipy = sp.coo_matrix(
            (
                np.asarray(vals_list, dtype=np.float64),
                (np.asarray(rows_list, dtype=np.int32), np.asarray(cols_list, dtype=np.int32)),
            ),
            shape=(n_full, n_red),
            dtype=np.float64,
        ).tocsr()

        return cls(
            n_full=n_full,
            T_scipy=T_scipy,
            g=g,
            independent_dofs=indep_dofs,
            dependent_dofs=dep_dofs,
        )

    def prolongate(self, u_red: jax.Array) -> jax.Array:
        """Reconstruct full DOF vector ``u = T @ u_red + g`` on GPU."""
        return self.T.matvec(u_red) + self.g

    def restrict_residual(self, r_full: jax.Array) -> jax.Array:
        """Restrict full residual ``r_red = T.T @ r_full`` on GPU."""
        return self.T_transpose.matvec(r_full)

    def reduce_initial_guess(self, u0_full: jax.Array) -> jax.Array:
        """Extract reduced independent-DOF initial guess from a full vector."""
        return u0_full[self._indep_jax]

    def reduce_matrix_csr(self, K_full: CSRMatrix) -> CSRMatrix:
        """Compute reduced sparse operator ``K_red = T.T @ K_full @ T`` as a GPU CSRMatrix."""
        K_sc = K_full.to_scipy_csr()
        K_red_sc = (self.T_T_scipy @ (K_sc @ self.T_scipy)).tocsr()
        K_red_sc.sum_duplicates()
        K_red_sc.eliminate_zeros()
        K_red_sc.sort_indices()
        return CSRMatrix.from_scipy(K_red_sc, dtype=jnp.float64)

    def reduce_matvec(
        self,
        full_matvec: Callable[[jax.Array], jax.Array],
    ) -> Callable[[jax.Array], jax.Array]:
        """Pure-JAX matrix-free reduced operator ``v -> T.T @ full_matvec(T @ v)``."""
        def _mv(v_red: jax.Array) -> jax.Array:
            return self.T_transpose.matvec(full_matvec(self.T.matvec(v_red)))
        return _mv
