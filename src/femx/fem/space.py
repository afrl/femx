"""Finite element function space managing mesh, basis, quadrature, geometry, and DOF maps."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ..mesh.mesh import Mesh
from ..reference.elements import ReferenceElement, get_reference_element
from ..reference.quadrature import QuadratureRule, make_quadrature
from .geometry import ElementGeometry, compute_element_geometry
from .sparse import SparsityPattern, build_sparsity_pattern


class FunctionSpace:
    """Lagrange finite element function space on a ``Mesh``.

    Uses node-interleaved global DOF numbering ``dof = node * n_components + comp``
    for optimal cache locality and nodal block-Jacobi / block-AMG alignment on GPU.
    """

    def __init__(
        self,
        mesh: Mesh,
        n_components: int = 1,
        element: ReferenceElement | None = None,
        quadrature: QuadratureRule | None = None,
        quadrature_degree: int | None = None,
    ) -> None:
        if int(n_components) < 1:
            raise ValueError(f"n_components must be >= 1, got {n_components}.")
        self._mesh = mesh
        self._n_components = int(n_components)

        if element is None:
            element = get_reference_element(mesh.cell_type, mesh.degree)
        if element.cell_type != mesh.cell_type:
            raise ValueError(
                f"Element cell_type ({element.cell_type}) does not match mesh "
                f"cell_type ({mesh.cell_type})."
            )
        if element.n_nodes != mesh.n_nodes_per_cell:
            raise ValueError(
                f"Element n_nodes ({element.n_nodes}) does not match mesh "
                f"n_nodes_per_cell ({mesh.n_nodes_per_cell})."
            )
        self._element = element

        if quadrature is None:
            qdeg = (
                element.default_quadrature_degree()
                if quadrature_degree is None
                else int(quadrature_degree)
            )
            quadrature = make_quadrature(mesh.cell_type, qdeg)
        if quadrature.cell_type != mesh.cell_type:
            raise ValueError(
                f"Quadrature cell_type ({quadrature.cell_type}) does not match mesh "
                f"cell_type ({mesh.cell_type})."
            )
        self._quadrature = quadrature

        self._geometry: ElementGeometry = compute_element_geometry(
            mesh.vertices, mesh.cells, element, quadrature
        )
        self._cells_jax: jax.Array = jnp.asarray(mesh.cells, dtype=jnp.int32)

        comps = np.arange(self._n_components, dtype=np.int32)
        elem_dofs_np = (
            mesh.cells[:, :, None] * self._n_components + comps[None, None, :]
        ).reshape(mesh.n_cells, element.n_nodes * self._n_components)
        self._elem_dofs_np: np.ndarray = elem_dofs_np.astype(np.int32)
        self._elem_dofs_jax: jax.Array = jnp.asarray(self._elem_dofs_np, dtype=jnp.int32)

        self._sparsity_pattern: SparsityPattern | None = None
        self._lumped_mass_diag: jax.Array | None = None
        self._consistent_mass_diag: jax.Array | None = None
        self._has_positive_lumped_mass: bool | None = None
        self._projection_cache: dict[str, Any] = {}

    @property
    def mesh(self) -> Mesh:
        return self._mesh

    @property
    def element(self) -> ReferenceElement:
        return self._element

    @property
    def quadrature(self) -> QuadratureRule:
        return self._quadrature

    @property
    def geometry(self) -> ElementGeometry:
        return self._geometry

    @property
    def cells(self) -> jax.Array:
        """Element node connectivity on device, shape ``(E, N)``, ``int32``."""
        return self._cells_jax

    @property
    def elem_dofs(self) -> jax.Array:
        """Node-interleaved element DOF map on device, shape ``(E, N * U)``, ``int32``."""
        return self._elem_dofs_jax

    @property
    def n_components(self) -> int:
        return self._n_components

    @property
    def n_nodes(self) -> int:
        return self._mesh.n_vertices

    @property
    def n_elements(self) -> int:
        return self._mesh.n_cells

    @property
    def n_dofs(self) -> int:
        return self._mesh.n_vertices * self._n_components

    @property
    def dim(self) -> int:
        return self._mesh.dim

    @property
    def sparsity_pattern(self) -> SparsityPattern:
        """Lazily constructed CSR sparsity pattern and element scatter map on GPU."""
        if self._sparsity_pattern is None:
            self._sparsity_pattern = build_sparsity_pattern(
                self._elem_dofs_np, self.n_dofs
            )
        return self._sparsity_pattern

    @property
    def lumped_mass_diag(self) -> jax.Array:
        """Lazily computed scalar nodal row-sum lumped mass vector of shape ``(V,)``, ``float64``.

        Note: On quadratic simplex elements (P2 triangles and P2 tetrahedra),
        corner shape functions have zero or negative integrals, so row-sum
        lumped mass is singular/indefinite; check :attr:`has_positive_lumped_mass`
        or use :attr:`consistent_mass_diag`.
        """
        if self._lumped_mass_diag is None:
            m_e = jnp.einsum("qn,eq->en", self._geometry.phi, self._geometry.JxW)
            self._lumped_mass_diag = (
                jnp.zeros((self.n_nodes,), dtype=jnp.float64)
                .at[self._cells_jax]
                .add(m_e)
            )
        return self._lumped_mass_diag

    @property
    def consistent_mass_diag(self) -> jax.Array:
        """Lazily computed strictly positive diagonal of the consistent scalar mass matrix ``(V,)``."""
        if self._consistent_mass_diag is None:
            m_e = jnp.einsum(
                "qn,qn,eq->en",
                self._geometry.phi,
                self._geometry.phi,
                self._geometry.JxW,
            )
            self._consistent_mass_diag = (
                jnp.zeros((self.n_nodes,), dtype=jnp.float64)
                .at[self._cells_jax]
                .add(m_e)
            )
        return self._consistent_mass_diag

    @property
    def has_positive_lumped_mass(self) -> bool:
        """True iff every entry of :attr:`lumped_mass_diag` is strictly positive."""
        if self._has_positive_lumped_mass is None:
            if self.n_nodes == 0:
                self._has_positive_lumped_mass = True
            else:
                m = self.lumped_mass_diag
                max_abs = float(jnp.max(jnp.abs(m)))
                min_val = float(jnp.min(m))
                self._has_positive_lumped_mass = bool(
                    max_abs > 0.0 and min_val > 1e-12 * max_abs
                )
        return self._has_positive_lumped_mass

    def dof_index(
        self,
        nodes: int | Sequence[int] | np.ndarray,
        component: int | None = None,
    ) -> np.ndarray:
        """Map mesh node indices to global DOF indices (``int32``)."""
        node_arr = np.atleast_1d(np.asarray(nodes, dtype=np.int32)).ravel()
        if node_arr.size > 0 and (node_arr.min() < 0 or node_arr.max() >= self.n_nodes):
            raise ValueError(
                f"Node indices out of range [0, {self.n_nodes})."
            )
        if component is None:
            comps = np.arange(self._n_components, dtype=np.int32)
            return (node_arr[:, None] * self._n_components + comps[None, :]).ravel()
        comp = int(component)
        if comp < 0 or comp >= self._n_components:
            raise ValueError(
                f"component={comp} out of range for n_components={self._n_components}."
            )
        return (node_arr * self._n_components + comp).astype(np.int32)

    def zeros(self) -> jax.Array:
        """Return a zero global DOF vector of shape ``(n_dofs,)``, ``float64``."""
        return jnp.zeros((self.n_dofs,), dtype=jnp.float64)

    def interpolate(
        self,
        fn: Callable[[np.ndarray], np.ndarray | jax.Array],
    ) -> jax.Array:
        """Interpolate a spatial callable ``fn(x)`` (receiving ``(V, D)`` coords) to nodal DOFs."""
        vals = jnp.asarray(fn(self._mesh.vertices), dtype=jnp.float64)
        u = self._n_components
        if u == 1:
            if vals.shape == (self.n_nodes, 1):
                vals = vals[:, 0]
            elif vals.shape != (self.n_nodes,):
                raise ValueError(
                    f"Expected shape ({self.n_nodes},) or ({self.n_nodes}, 1) "
                    f"for scalar interpolation, got {vals.shape}."
                )
            return vals
        if vals.shape != (self.n_nodes, u):
            raise ValueError(
                f"Expected shape ({self.n_nodes}, {u}) for vector interpolation, "
                f"got {vals.shape}."
            )
        return vals.ravel()
