"""Finite element function space managing mesh, basis, quadrature, geometry, and DOF maps.

Supports standard Bubnov-Galerkin Lagrange spaces as well as Petrov-Galerkin
spaces with learned (a-priori or solution-dependent) trial bases, vertex-shifted
nodal Partition-of-Unity enrichments, and element-interior bubble enrichments
with optional local Schur static condensation.
"""

from __future__ import annotations

from typing import Any, Callable, Literal, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ..mesh.mesh import Mesh
from ..reference.basis import (
    HierarchicalTestBasis,
    LagrangeBasis,
    TrialBasis,
    validate_learned_basis,
)
from ..reference.elements import ReferenceElement, get_reference_element
from ..reference.learned_quadrature import (
    LearnedQuadrature,
    validate_learned_quadrature,
)
from ..reference.quadrature import QuadratureRule, make_quadrature
from .geometry import (
    ElementGeometry,
    compute_element_geometry,
    compute_element_geometry_jax,
    evaluate_basis_physical,
)
from .sparse import SparsityPattern, build_sparsity_pattern


class FunctionSpace:
    """Lagrange or Petrov-Galerkin finite element function space on a ``Mesh``.

    Uses node-interleaved global DOF numbering:
    - Standard space (``M_node == 0``): ``dof = node * U + comp``.
    - Enriched nodal PU space (``M_node > 0``):
      ``dof = (node * (1 + M_node) + slot) * U + comp`` where ``slot = 0`` is the
      primary vertex DOF and ``slot = 1..M_node`` are vertex-shifted PU DOFs.
    - Uncondensed interior bubbles (``M_int > 0`` and ``condense_interior=False``):
      appends ``E * M_int * U`` cell-owned DOFs after the nodal DOF block.
    """

    def __init__(
        self,
        mesh: Mesh,
        n_components: int = 1,
        element: ReferenceElement | None = None,
        quadrature: QuadratureRule | LearnedQuadrature | None = None,
        quadrature_degree: int | None = None,
        *,
        trial_basis: TrialBasis | None = None,
        test_basis: TrialBasis | None = None,
        condense_interior: bool = True,
        cell_features: np.ndarray | jax.Array | None = None,
        validate_basis: bool = True,
        validate_quadrature: bool = True,
        hessian_tol: float = 1e-8,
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

        # Petrov-Galerkin trial/test basis setup (fully backwards-compatible when omitted).
        self._is_petrov_galerkin: bool = (trial_basis is not None) or (test_basis is not None)
        if self._is_petrov_galerkin:
            if trial_basis is None:
                trial_basis = LagrangeBasis(mesh.cell_type, mesh.degree)
            if test_basis is None:
                test_basis = HierarchicalTestBasis.matching(trial_basis)

            if trial_basis.cell_type != mesh.cell_type or trial_basis.degree != mesh.degree:
                raise ValueError(
                    f"trial_basis ({trial_basis.cell_type}, deg={trial_basis.degree}) does not "
                    f"match mesh ({mesh.cell_type}, deg={mesh.degree})."
                )
            if test_basis.cell_type != mesh.cell_type or test_basis.degree != mesh.degree:
                raise ValueError(
                    f"test_basis ({test_basis.cell_type}, deg={test_basis.degree}) does not "
                    f"match mesh ({mesh.cell_type}, deg={mesh.degree})."
                )
            if (
                trial_basis.n_nodal_enrichments != test_basis.n_nodal_enrichments
                or trial_basis.n_interior_bubbles != test_basis.n_interior_bubbles
            ):
                raise ValueError(
                    "Petrov-Galerkin test_basis must match trial_basis DOF layout "
                    f"(got trial M_node={trial_basis.n_nodal_enrichments}, M_int={trial_basis.n_interior_bubbles} "
                    f"vs test M_node={test_basis.n_nodal_enrichments}, M_int={test_basis.n_interior_bubbles})."
                )
            if test_basis.is_solution_dependent:
                raise ValueError(
                    "Petrov-Galerkin test_basis must be solution-independent (fixed test space V_h)."
                )
            if (
                trial_basis.is_solution_dependent
                and trial_basis.n_solution_components != self._n_components
            ):
                raise ValueError(
                    f"Solution-dependent trial_basis expects n_solution_components="
                    f"{trial_basis.n_solution_components}, but FunctionSpace has "
                    f"n_components={self._n_components}."
                )
            self._trial_basis: TrialBasis | None = trial_basis
            self._test_basis: TrialBasis | None = test_basis
        else:
            self._trial_basis = None
            self._test_basis = None

        self._n_nodal_enrichments: int = (
            self._trial_basis.n_nodal_enrichments if self._trial_basis is not None else 0
        )
        self._n_dofs_per_node: int = 1 + self._n_nodal_enrichments
        self._n_interior_bubbles: int = (
            self._trial_basis.n_interior_bubbles if self._trial_basis is not None else 0
        )
        self._condense_interior: bool = bool(condense_interior) and (self._n_interior_bubbles > 0)
        self._hessian_tol: float = float(hessian_tol)

        # Optional per-element features z_e conditioned into learned trial bases and/or learned quadrature.
        learned_quad: LearnedQuadrature | None = (
            quadrature if isinstance(quadrature, LearnedQuadrature) else None
        )
        if cell_features is not None:
            cf = jnp.asarray(cell_features, dtype=jnp.float64)
            if cf.ndim == 1:
                cf = cf[:, None]
            if cf.ndim != 2 or cf.shape[0] != mesh.n_cells:
                raise ValueError(
                    f"cell_features must have shape ({mesh.n_cells}, F), got {cf.shape}."
                )
            if (
                self._trial_basis is not None
                and self._trial_basis.n_cell_features > 0
                and cf.shape[1] != self._trial_basis.n_cell_features
            ):
                raise ValueError(
                    f"cell_features has F={cf.shape[1]}, but trial_basis expects "
                    f"n_cell_features={self._trial_basis.n_cell_features}."
                )
            if (
                learned_quad is not None
                and learned_quad.n_cell_features > 0
                and cf.shape[1] != learned_quad.n_cell_features
            ):
                raise ValueError(
                    f"cell_features has F={cf.shape[1]}, but learned quadrature expects "
                    f"n_cell_features={learned_quad.n_cell_features}."
                )
            self._cell_features: jax.Array | None = cf
        else:
            if self._trial_basis is not None and self._trial_basis.n_cell_features > 0:
                raise ValueError(
                    f"trial_basis requires cell_features of shape ({mesh.n_cells}, "
                    f"{self._trial_basis.n_cell_features}), got None."
                )
            if learned_quad is not None and learned_quad.is_per_element:
                if learned_quad.n_cell_features > 0:
                    raise ValueError(
                        f"Per-element learned quadrature requires cell_features of shape "
                        f"({mesh.n_cells}, {learned_quad.n_cell_features}), got None."
                    )
                self._cell_features = jnp.zeros((mesh.n_cells, 1), dtype=jnp.float64)
            else:
                self._cell_features = None

        self._learned_quadrature: LearnedQuadrature | None = learned_quad
        self._vertices_jax: jax.Array = jnp.asarray(mesh.vertices, dtype=jnp.float64)
        self._cells_jax: jax.Array = jnp.asarray(mesh.cells, dtype=jnp.int32)

        if learned_quad is not None:
            if learned_quad.cell_type != mesh.cell_type:
                raise ValueError(
                    f"Learned quadrature cell_type ({learned_quad.cell_type}) does not match "
                    f"mesh cell_type ({mesh.cell_type})."
                )
            if validate_quadrature:
                z_sample = (
                    self._cell_features[: min(4, mesh.n_cells)]
                    if self._cell_features is not None and mesh.n_cells > 0
                    else None
                )
                validate_learned_quadrature(
                    learned_quad,
                    learned_quad.default_params(),
                    cell_features_sample=z_sample,
                )
            q_pts, q_wts = learned_quad.evaluate_jax(
                learned_quad.default_params(),
                cell_features=self._cell_features,
            )
            self._quad_points_jax: jax.Array = q_pts
            self._quad_weights_jax: jax.Array = q_wts
            if learned_quad.is_per_element:
                pts_snap = np.asarray(q_pts[0] if mesh.n_cells > 0 else np.zeros((learned_quad.n_points, element.parametric_dim)), dtype=np.float64).copy()
                wts_snap = np.asarray(q_wts[0] if mesh.n_cells > 0 else np.zeros((learned_quad.n_points,)), dtype=np.float64).copy()
                pts_snap.setflags(write=False)
                wts_snap.setflags(write=False)
                self._quadrature: QuadratureRule = QuadratureRule(
                    points=pts_snap,
                    weights=wts_snap,
                    degree=learned_quad.degree,
                    cell_type=mesh.cell_type,
                )
            else:
                self._quadrature = learned_quad.to_quadrature_rule()
            self._geometry: ElementGeometry = compute_element_geometry_jax(
                self._vertices_jax, self._cells_jax, element, q_pts, q_wts
            )
        else:
            if quadrature is None:
                if quadrature_degree is not None:
                    qdeg = int(quadrature_degree)
                elif self._trial_basis is not None and self._test_basis is not None:
                    qdeg = max(
                        self._trial_basis.default_quadrature_degree(),
                        self._test_basis.default_quadrature_degree(),
                    )
                else:
                    qdeg = element.default_quadrature_degree()
                quadrature = make_quadrature(mesh.cell_type, qdeg)
            if quadrature.cell_type != mesh.cell_type:
                raise ValueError(
                    f"Quadrature cell_type ({quadrature.cell_type}) does not match mesh "
                    f"cell_type ({mesh.cell_type})."
                )
            self._quadrature = quadrature
            pts_arr = jnp.asarray(quadrature.points, dtype=jnp.float64)
            if pts_arr.ndim == 1 and element.parametric_dim == 1:
                pts_arr = pts_arr[:, None]
            self._quad_points_jax = pts_arr
            self._quad_weights_jax = jnp.asarray(quadrature.weights, dtype=jnp.float64)
            self._geometry = compute_element_geometry(
                mesh.vertices, mesh.cells, element, quadrature
            )

        self._cell_coords_jax: jax.Array | None = None

        # Precompute fixed test-space physical (phi, dphi_dx) for Petrov-Galerkin spaces.
        if self._test_basis is not None:
            t_phi, t_dphi_dx = evaluate_basis_physical(
                self._geometry, self._test_basis, self._quad_points_jax
            )
            self._test_phi: jax.Array = t_phi  # (Q, N_loc) or (E, Q, N_loc)
            self._test_dphi_dx: jax.Array = t_dphi_dx  # (E, Q, N_loc, D)
        else:
            self._test_phi = self._geometry.phi
            self._test_dphi_dx = self._geometry.dphi_dx

        # Validate learned basis C^2 curvature eagerly if requested.
        if (
            validate_basis
            and self._trial_basis is not None
            and self._trial_basis.is_learned
        ):
            z_sample = (
                self._cell_features[0]
                if self._cell_features is not None and mesh.n_cells > 0
                else None
            )
            validate_learned_basis(
                self._trial_basis,
                self._trial_basis.default_params(),
                cell_features_sample=z_sample,
                hessian_tol=self._hessian_tol,
            )

        # Build global DOF numbering & element-to-global DOF map.
        u = self._n_components
        n_dpn = self._n_dofs_per_node
        n_nodal_global = mesh.n_vertices * n_dpn * u
        self._n_nodal_global_dofs: int = n_nodal_global

        # Nodal element DOFs: node-interleaved (E, N, n_dpn, U) -> (E, N * n_dpn * U).
        slots = np.arange(n_dpn, dtype=np.int32)
        comps = np.arange(u, dtype=np.int32)
        nodal_dofs_np = (
            (mesh.cells[:, :, None, None] * n_dpn + slots[None, None, :, None]) * u
            + comps[None, None, None, :]
        ).reshape(mesh.n_cells, element.n_nodes * n_dpn * u)
        self._nodal_elem_dofs_np: np.ndarray = nodal_dofs_np.astype(np.int32)
        self._nodal_elem_dofs_jax: jax.Array = jnp.asarray(self._nodal_elem_dofs_np, dtype=jnp.int32)

        if self._n_interior_bubbles > 0 and not self._condense_interior:
            m_int = self._n_interior_bubbles
            n_int_global = mesh.n_cells * m_int * u
            int_dofs_np = (
                n_nodal_global
                + np.arange(mesh.n_cells, dtype=np.int32)[:, None] * (m_int * u)
                + np.arange(m_int * u, dtype=np.int32)[None, :]
            )
            elem_dofs_np = np.concatenate([nodal_dofs_np, int_dofs_np], axis=1).astype(np.int32)
            self._n_interior_global_dofs: int = n_int_global
        else:
            elem_dofs_np = nodal_dofs_np.astype(np.int32)
            self._n_interior_global_dofs = 0

        self._n_dofs: int = self._n_nodal_global_dofs + self._n_interior_global_dofs
        self._elem_dofs_np: np.ndarray = elem_dofs_np
        self._elem_dofs_jax: jax.Array = jnp.asarray(self._elem_dofs_np, dtype=jnp.int32)

        self._sparsity_pattern: SparsityPattern | None = None
        self._lumped_mass_diag: jax.Array | None = None
        self._consistent_mass_diag: jax.Array | None = None
        self._has_positive_lumped_mass: bool | None = None
        self._projection_cache: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Core properties
    # ------------------------------------------------------------------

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
    def learned_quadrature(self) -> LearnedQuadrature | None:
        return self._learned_quadrature

    @property
    def has_learned_quadrature(self) -> bool:
        return self._learned_quadrature is not None

    @property
    def has_per_element_quadrature(self) -> bool:
        return self._learned_quadrature is not None and self._learned_quadrature.is_per_element

    @property
    def geometry(self) -> ElementGeometry:
        return self._geometry

    @property
    def trial_basis(self) -> TrialBasis | None:
        return self._trial_basis

    @property
    def test_basis(self) -> TrialBasis | None:
        return self._test_basis

    @property
    def test_phi(self) -> jax.Array:
        """Fixed test-space values at quadrature points, shape ``(Q, N_loc)``."""
        return self._test_phi

    @property
    def test_dphi_dx(self) -> jax.Array:
        """Fixed test-space physical gradients, shape ``(E, Q, N_loc, D)``."""
        return self._test_dphi_dx

    @property
    def cell_features(self) -> jax.Array | None:
        return self._cell_features

    @property
    def is_petrov_galerkin(self) -> bool:
        return self._is_petrov_galerkin

    @property
    def has_learned_basis(self) -> bool:
        return self._trial_basis is not None and self._trial_basis.is_learned

    @property
    def has_solution_dependent_basis(self) -> bool:
        return self._trial_basis is not None and self._trial_basis.is_solution_dependent

    @property
    def n_nodal_enrichments(self) -> int:
        return self._n_nodal_enrichments

    @property
    def n_dofs_per_node(self) -> int:
        return self._n_dofs_per_node

    @property
    def n_interior_bubbles(self) -> int:
        return self._n_interior_bubbles

    @property
    def condense_interior(self) -> bool:
        return self._condense_interior

    @property
    def has_condensed_interior(self) -> bool:
        return self._condense_interior and self._n_interior_bubbles > 0

    @property
    def n_local_nodal_shape_functions(self) -> int:
        return self._element.n_nodes * self._n_dofs_per_node

    @property
    def n_local_shape_functions(self) -> int:
        return self.n_local_nodal_shape_functions + self._n_interior_bubbles

    @property
    def n_assembled_local_shape_functions(self) -> int:
        if self.has_condensed_interior:
            return self.n_local_nodal_shape_functions
        return self.n_local_shape_functions

    @property
    def hessian_tol(self) -> float:
        return self._hessian_tol

    @property
    def cells(self) -> jax.Array:
        """Element node connectivity on device, shape ``(E, N)``, ``int32``."""
        return self._cells_jax

    @property
    def cell_coords(self) -> jax.Array:
        """Lazily cached element nodal coordinates on device, shape ``(E, N, D)``, ``float64``."""
        if self._cell_coords_jax is None:
            coords_np = np.asarray(self._mesh.vertices, dtype=np.float64)[self._mesh.cells]
            with jax.ensure_compile_time_eval():
                arr = jnp.asarray(coords_np, dtype=jnp.float64)
            if not isinstance(arr, jax.core.Tracer):
                self._cell_coords_jax = arr
            return arr
        return self._cell_coords_jax

    @property
    def elem_dofs(self) -> jax.Array:
        """Global element DOF map on device, shape ``(E, N_asm * U)``, ``int32``."""
        return self._elem_dofs_jax

    @property
    def nodal_elem_dofs(self) -> jax.Array:
        """Nodal-block element DOF map on device, shape ``(E, N * n_dpn * U)``, ``int32``."""
        return self._nodal_elem_dofs_jax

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
        return self._n_dofs

    @property
    def n_nodal_global_dofs(self) -> int:
        return self._n_nodal_global_dofs

    @property
    def node_block_size(self) -> int:
        """Block size for nodal Block-Jacobi preconditioner (1 if cell DOFs are uncondensed)."""
        if self._n_interior_global_dofs > 0:
            return 1
        return self._n_dofs_per_node * self._n_components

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
        """Lazily computed scalar nodal row-sum lumped mass vector of shape ``(V,)``, ``float64``."""
        if self._lumped_mass_diag is None:
            if self._geometry.phi.ndim == 2:
                m_e = jnp.einsum("qn,eq->en", self._geometry.phi, self._geometry.JxW)
            else:
                m_e = jnp.einsum("eqn,eq->en", self._geometry.phi, self._geometry.JxW)
            val = (
                jnp.zeros((self.n_nodes,), dtype=jnp.float64)
                .at[self._cells_jax]
                .add(m_e)
            )
            if not isinstance(val, jax.core.Tracer):
                self._lumped_mass_diag = val
            return val
        return self._lumped_mass_diag

    @property
    def consistent_mass_diag(self) -> jax.Array:
        """Lazily computed strictly positive diagonal of the consistent scalar mass matrix ``(V,)``."""
        if self._consistent_mass_diag is None:
            if self._geometry.phi.ndim == 2:
                m_e = jnp.einsum(
                    "qn,qn,eq->en",
                    self._geometry.phi,
                    self._geometry.phi,
                    self._geometry.JxW,
                )
            else:
                m_e = jnp.einsum(
                    "eqn,eqn,eq->en",
                    self._geometry.phi,
                    self._geometry.phi,
                    self._geometry.JxW,
                )
            val = (
                jnp.zeros((self.n_nodes,), dtype=jnp.float64)
                .at[self._cells_jax]
                .add(m_e)
            )
            if not isinstance(val, jax.core.Tracer):
                self._consistent_mass_diag = val
            return val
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

    # ------------------------------------------------------------------
    # Trial-space evaluation & DOF gather/scatter helpers
    # ------------------------------------------------------------------

    def evaluate_geometry(
        self,
        quad_params: Any = None,
    ) -> tuple[ElementGeometry, jax.Array, jax.Array, jax.Array]:
        """Return ``(geom, quad_points, test_phi, test_dphi_dx)`` for static or dynamic quadrature.

        When ``quad_params is None`` (or the space does not use a :class:`LearnedQuadrature`),
        returns the precomputed cached geometry with zero runtime overhead.
        """
        if quad_params is None or self._learned_quadrature is None:
            return self._geometry, self._quad_points_jax, self._test_phi, self._test_dphi_dx

        pts, wts = self._learned_quadrature.evaluate_jax(
            quad_params, cell_features=self._cell_features
        )
        geom = compute_element_geometry_jax(
            self._vertices_jax, self._cells_jax, self._element, pts, wts
        )
        if self._test_basis is not None:
            t_phi, t_dphi_dx = evaluate_basis_physical(geom, self._test_basis, pts)
        else:
            t_phi = geom.phi
            t_dphi_dx = geom.dphi_dx
        return geom, pts, t_phi, t_dphi_dx

    def evaluate_trial_basis(
        self,
        basis_params: Any = None,
        u_flat: jax.Array | None = None,
        *,
        quad_params: Any = None,
        geom: ElementGeometry | None = None,
        quad_points: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Evaluate physical trial basis ``(phi, dphi_dx)`` at quadrature points."""
        if geom is None or quad_points is None:
            g_eff, pts_eff, _, _ = self.evaluate_geometry(quad_params=quad_params)
        else:
            g_eff, pts_eff = geom, quad_points

        if self._trial_basis is None:
            return g_eff.phi, g_eff.dphi_dx

        p = self._trial_basis.default_params() if basis_params is None else basis_params
        u_e_nodal: jax.Array | None = None
        if self._trial_basis.is_solution_dependent:
            u_vec = self.zeros() if u_flat is None else u_flat
            u_e_nodal = self.extract_nodal_element_dofs(u_vec)  # (E, N_nodal, U)
        return evaluate_basis_physical(
            g_eff,
            self._trial_basis,
            pts_eff,
            basis_params=p,
            u_e=u_e_nodal,
            cell_features=self._cell_features,
        )

    def extract_nodal_element_dofs(self, u_flat: jax.Array) -> jax.Array:
        """Gather nodal-block element DOFs of shape ``(E, N * n_dpn, U)``."""
        return u_flat[self._nodal_elem_dofs_jax].reshape(
            self.n_elements, self.n_local_nodal_shape_functions, self._n_components
        )

    def extract_element_dofs(self, u_flat: jax.Array) -> jax.Array:
        """Gather assembled element DOFs of shape ``(E, N_asm, U)``."""
        return u_flat[self._elem_dofs_jax].reshape(
            self.n_elements, self.n_assembled_local_shape_functions, self._n_components
        )

    def scatter_element_vector(self, r_e: jax.Array) -> jax.Array:
        """Scatter element residual/load ``(E, N_asm, U)`` or ``(E, N_asm*U)`` to ``(n_dofs,)``."""
        r_flat = r_e.reshape(self.n_elements, -1)
        return jnp.zeros((self.n_dofs,), dtype=r_flat.dtype).at[self._elem_dofs_jax].add(r_flat)

    def primary_nodal_values(self, u_flat: jax.Array) -> jax.Array:
        """Extract primary vertex field values of shape ``(V, U)``."""
        nodal = u_flat[: self._n_nodal_global_dofs].reshape(
            self.n_nodes, self._n_dofs_per_node, self._n_components
        )
        return nodal[:, 0, :]

    def dof_index(
        self,
        nodes: int | Sequence[int] | np.ndarray,
        component: int | None = None,
        *,
        enrichment: int | Literal["all"] = 0,
    ) -> np.ndarray:
        """Map mesh node indices to global DOF indices (``int32``).

        By default ``enrichment=0`` returns primary nodal DOFs; pass an integer
        ``1..M_node`` or ``"all"`` for nodal Partition-of-Unity enrichment DOFs.
        """
        node_arr = np.atleast_1d(np.asarray(nodes, dtype=np.int32)).ravel()
        if node_arr.size > 0 and (node_arr.min() < 0 or node_arr.max() >= self.n_nodes):
            raise ValueError(f"Node indices out of range [0, {self.n_nodes}).")

        n_dpn = self._n_dofs_per_node
        u = self._n_components

        if enrichment == "all":
            slots = np.arange(n_dpn, dtype=np.int32)
            if component is None:
                comps = np.arange(u, dtype=np.int32)
                return (
                    (node_arr[:, None, None] * n_dpn + slots[None, :, None]) * u
                    + comps[None, None, :]
                ).ravel().astype(np.int32)
            comp = int(component)
            if comp < 0 or comp >= u:
                raise ValueError(f"component={comp} out of range for n_components={u}.")
            return ((node_arr[:, None] * n_dpn + slots[None, :]) * u + comp).ravel().astype(np.int32)

        slot = int(enrichment)
        if slot < 0 or slot >= n_dpn:
            raise ValueError(f"enrichment={slot} out of range [0, {n_dpn}).")
        base = node_arr * n_dpn + slot
        if component is None:
            comps = np.arange(u, dtype=np.int32)
            return (base[:, None] * u + comps[None, :]).ravel().astype(np.int32)
        comp = int(component)
        if comp < 0 or comp >= u:
            raise ValueError(f"component={comp} out of range for n_components={u}.")
        return (base * u + comp).astype(np.int32)

    def enrichment_dof_index(
        self,
        nodes: int | Sequence[int] | np.ndarray,
        component: int | None = None,
    ) -> np.ndarray:
        """Return global DOF indices for all nodal PU enrichment slots ``1..M_node``."""
        if self._n_nodal_enrichments == 0:
            return np.zeros((0,), dtype=np.int32)
        node_arr = np.atleast_1d(np.asarray(nodes, dtype=np.int32)).ravel()
        if node_arr.size == 0:
            return np.zeros((0,), dtype=np.int32)
        slots = np.arange(1, self._n_dofs_per_node, dtype=np.int32)
        n_dpn = self._n_dofs_per_node
        u = self._n_components
        if component is None:
            comps = np.arange(u, dtype=np.int32)
            return (
                (node_arr[:, None, None] * n_dpn + slots[None, :, None]) * u
                + comps[None, None, :]
            ).ravel().astype(np.int32)
        comp = int(component)
        if comp < 0 or comp >= u:
            raise ValueError(f"component={comp} out of range for n_components={u}.")
        return ((node_arr[:, None] * n_dpn + slots[None, :]) * u + comp).ravel().astype(np.int32)

    def zeros(self) -> jax.Array:
        """Return a zero global DOF vector of shape ``(n_dofs,)``, ``float64``."""
        return jnp.zeros((self.n_dofs,), dtype=jnp.float64)

    def interpolate(
        self,
        fn: Callable[[np.ndarray], np.ndarray | jax.Array],
    ) -> jax.Array:
        """Interpolate a spatial callable ``fn(x)`` (receiving ``(V, D)`` coords) to global DOFs.

        Populates primary vertex DOFs with ``fn(vertices)`` and sets enrichment
        DOFs (which vanish at vertices / on element boundaries) to zero.
        """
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
            vals_2d = vals[:, None]
        else:
            if vals.shape != (self.n_nodes, u):
                raise ValueError(
                    f"Expected shape ({self.n_nodes}, {u}) for vector interpolation, "
                    f"got {vals.shape}."
                )
            vals_2d = vals

        if self._n_dofs_per_node == 1 and self._n_interior_global_dofs == 0:
            return vals_2d.ravel()

        out = self.zeros()
        prim_dofs = jnp.asarray(
            self.dof_index(np.arange(self.n_nodes, dtype=np.int32), component=None, enrichment=0),
            dtype=jnp.int32,
        )
        return out.at[prim_dofs].set(vals_2d.ravel())
