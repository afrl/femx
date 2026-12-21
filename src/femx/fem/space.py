"""Finite element function space managing mesh, same-shape element batches, basis, quadrature, geometry, and DOF maps.

Supports both single-shape and mixed-grid meshes (one :class:`ElementBatch` per
unique ``(cell_type, degree)`` block), standard Bubnov-Galerkin Lagrange spaces,
and Petrov-Galerkin spaces with learned trial bases, vertex-shifted nodal
Partition-of-Unity enrichments, and element-interior bubble enrichments with
optional local Schur static condensation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Sequence, TypeVar

import jax
import jax.numpy as jnp
import numpy as np

from ..mesh.mesh import CellBlock, Mesh
from ..reference.basis import (
    HierarchicalTestBasis,
    LagrangeBasis,
    TrialBasis,
    validate_learned_basis,
)
from ..reference.elements import CellType, ReferenceElement, get_reference_element
from ..reference.learned_quadrature import (
    LearnedQuadrature,
    validate_learned_quadrature,
)
from ..reference.quadrature import QuadratureRule, make_quadrature
from .geometry import (
    ElementGeometry,
    _tabulate_lagrange_jax,
    compute_element_geometry_from_tabulated,
    compute_element_geometry_jax,
    evaluate_basis_physical,
)
from .sparse import SparsityPattern, build_coupled_sparsity_pattern

_T = TypeVar("_T")
_BatchKey = CellType | tuple[CellType, int]


def _validate_batch_mapping(
    arg: Any,
    blocks: tuple[CellBlock, ...],
    name: str,
) -> None:
    if not isinstance(arg, Mapping):
        return
    valid_keys: set[Any] = set()
    for blk in blocks:
        valid_keys.add(blk.cell_type)
        valid_keys.add((blk.cell_type, blk.degree))
    for k in arg:
        if k not in valid_keys:
            raise ValueError(
                f"{name} mapping key {k!r} does not match any cell block in mesh "
                f"(available: {sorted({(b.cell_type.value, b.degree) for b in blocks})})."
            )


def _resolve_batch_arg(
    arg: _T | Mapping[_BatchKey, _T] | None,
    block: CellBlock,
    *,
    is_mixed: bool,
    name: str,
    allow_broadcast: bool = False,
) -> _T | None:
    if arg is None:
        return None
    if isinstance(arg, Mapping):
        key_pair = (block.cell_type, block.degree)
        if key_pair in arg:
            return arg[key_pair]
        if block.cell_type in arg:
            return arg[block.cell_type]
        return None
    if allow_broadcast or not is_mixed:
        return arg
    raise ValueError(
        f"{name} must be a Mapping keyed by CellType or (CellType, degree) on a mixed Mesh."
    )


@dataclass(frozen=True)
class ElementBatch:
    """Static topology, DOF maps, reference tabulations, and default geometry for one shape batch."""

    cell_type: CellType
    degree: int
    element: ReferenceElement
    quadrature: QuadratureRule
    cells_np: np.ndarray
    cells: jax.Array
    elem_dofs_np: np.ndarray
    elem_dofs: jax.Array
    nodal_elem_dofs_np: np.ndarray
    nodal_elem_dofs: jax.Array
    global_cell_offset: int
    geometry: ElementGeometry
    phi_ref: jax.Array
    dphi_dxi_ref: jax.Array
    quad_points: jax.Array
    quad_weights: jax.Array
    test_phi: jax.Array
    test_dphi_dx: jax.Array
    trial_basis: TrialBasis | None = None
    test_basis: TrialBasis | None = None
    learned_quadrature: LearnedQuadrature | None = None
    cell_features: jax.Array | None = None
    condense_interior: bool = False
    interior_dof_offset: int = 0

    @property
    def n_elements(self) -> int:
        return int(self.cells_np.shape[0])

    @property
    def n_nodes_per_cell(self) -> int:
        return int(self.element.n_nodes)

    @property
    def n_quad_points(self) -> int:
        return int(self.geometry.JxW.shape[1])

    @property
    def n_nodal_enrichments(self) -> int:
        return self.trial_basis.n_nodal_enrichments if self.trial_basis is not None else 0

    @property
    def n_dofs_per_node(self) -> int:
        return 1 + self.n_nodal_enrichments

    @property
    def n_interior_bubbles(self) -> int:
        return self.trial_basis.n_interior_bubbles if self.trial_basis is not None else 0

    @property
    def has_condensed_interior(self) -> bool:
        return self.condense_interior and self.n_interior_bubbles > 0

    @property
    def n_local_nodal_shape_functions(self) -> int:
        return self.element.n_nodes * self.n_dofs_per_node

    @property
    def n_local_shape_functions(self) -> int:
        return self.n_local_nodal_shape_functions + self.n_interior_bubbles

    @property
    def n_assembled_local_shape_functions(self) -> int:
        if self.has_condensed_interior:
            return self.n_local_nodal_shape_functions
        return self.n_local_shape_functions


class FunctionSpace:
    """Lagrange or Petrov-Galerkin finite element function space on a single-shape or mixed ``Mesh``.

    Uses node-interleaved global DOF numbering shared across all :attr:`batches`:
    - Standard space (``M_node == 0``): ``dof = node * U + comp``.
    - Enriched nodal PU space (``M_node > 0``):
      ``dof = (node * (1 + M_node) + slot) * U + comp`` where ``slot = 0`` is the
      primary vertex DOF and ``slot = 1..M_node`` are vertex-shifted PU DOFs.
    - Uncondensed interior bubbles (``M_int_b > 0`` and ``condense_interior=False``):
      appends ``E_b * M_int_b * U`` cell-owned DOFs contiguously per batch after
      the nodal DOF block.
    """

    def __init__(
        self,
        mesh: Mesh,
        n_components: int = 1,
        element: ReferenceElement | Mapping[_BatchKey, ReferenceElement] | None = None,
        quadrature: (
            QuadratureRule
            | LearnedQuadrature
            | Mapping[_BatchKey, QuadratureRule | LearnedQuadrature]
            | None
        ) = None,
        quadrature_degree: int | Mapping[_BatchKey, int] | None = None,
        *,
        trial_basis: TrialBasis | Mapping[_BatchKey, TrialBasis] | None = None,
        test_basis: TrialBasis | Mapping[_BatchKey, TrialBasis] | None = None,
        condense_interior: bool = True,
        cell_features: np.ndarray | jax.Array | None = None,
        validate_basis: bool = True,
        validate_quadrature: bool = True,
        hessian_tol: float = 1e-8,
        enforce_hanging_constraints: bool = True,
        hierarchy: Any = None,
    ) -> None:
        if int(n_components) < 1:
            raise ValueError(f"n_components must be >= 1, got {n_components}.")
        self._mesh = mesh
        self._n_components = int(n_components)
        self._hessian_tol: float = float(hessian_tol)
        self._enforce_hanging_constraints: bool = bool(enforce_hanging_constraints)
        self._hierarchy: Any = hierarchy
        self._vertices_jax: jax.Array = jnp.asarray(mesh.vertices, dtype=jnp.float64)

        blocks = mesh.cell_blocks
        is_mixed = mesh.is_mixed

        _validate_batch_mapping(element, blocks, "element")
        _validate_batch_mapping(quadrature, blocks, "quadrature")
        _validate_batch_mapping(quadrature_degree, blocks, "quadrature_degree")
        _validate_batch_mapping(trial_basis, blocks, "trial_basis")
        _validate_batch_mapping(test_basis, blocks, "test_basis")

        global_cf: jax.Array | None = None
        if cell_features is not None:
            cf = jnp.asarray(cell_features, dtype=jnp.float64)
            if cf.ndim == 1:
                cf = cf[:, None]
            if cf.ndim != 2 or cf.shape[0] != mesh.n_cells:
                raise ValueError(
                    f"cell_features must have shape ({mesh.n_cells}, F), got {cf.shape}."
                )
            global_cf = cf

        # First pass: resolve per-batch element, bases, quadrature, geometry, and validate
        # global nodal enrichment compatibility across all batches.
        u = self._n_components
        per_block_specs: list[dict[str, Any]] = []
        nodal_enrich_counts: set[int] = set()

        for b_idx, blk in enumerate(blocks):
            offset_start = mesh.block_offsets[b_idx]
            offset_end = mesh.block_offsets[b_idx + 1]

            elem_b = _resolve_batch_arg(
                element, blk, is_mixed=is_mixed, name="element"
            )
            if elem_b is None:
                elem_b = get_reference_element(blk.cell_type, blk.degree)
            if elem_b.cell_type != blk.cell_type:
                raise ValueError(
                    f"Element cell_type ({elem_b.cell_type}) does not match block "
                    f"cell_type ({blk.cell_type})."
                )
            if elem_b.n_nodes != blk.n_nodes_per_cell:
                raise ValueError(
                    f"Element n_nodes ({elem_b.n_nodes}) does not match block "
                    f"n_nodes_per_cell ({blk.n_nodes_per_cell})."
                )

            tb_b = _resolve_batch_arg(
                trial_basis, blk, is_mixed=is_mixed, name="trial_basis"
            )
            vb_b = _resolve_batch_arg(
                test_basis, blk, is_mixed=is_mixed, name="test_basis"
            )
            is_pg_b = (tb_b is not None) or (vb_b is not None)
            if is_pg_b:
                if tb_b is None:
                    tb_b = LagrangeBasis(blk.cell_type, blk.degree)
                if vb_b is None:
                    vb_b = HierarchicalTestBasis.matching(tb_b)
                if tb_b.cell_type != blk.cell_type or tb_b.degree != blk.degree:
                    raise ValueError(
                        f"trial_basis ({tb_b.cell_type}, deg={tb_b.degree}) does not "
                        f"match block ({blk.cell_type}, deg={blk.degree})."
                    )
                if vb_b.cell_type != blk.cell_type or vb_b.degree != blk.degree:
                    raise ValueError(
                        f"test_basis ({vb_b.cell_type}, deg={vb_b.degree}) does not "
                        f"match block ({blk.cell_type}, deg={blk.degree})."
                    )
                if (
                    tb_b.n_nodal_enrichments != vb_b.n_nodal_enrichments
                    or tb_b.n_interior_bubbles != vb_b.n_interior_bubbles
                ):
                    raise ValueError(
                        "Petrov-Galerkin test_basis must match trial_basis DOF layout "
                        f"(got trial M_node={tb_b.n_nodal_enrichments}, M_int={tb_b.n_interior_bubbles} "
                        f"vs test M_node={vb_b.n_nodal_enrichments}, M_int={vb_b.n_interior_bubbles})."
                    )
                if vb_b.is_solution_dependent:
                    raise ValueError(
                        "Petrov-Galerkin test_basis must be solution-independent (fixed test space V_h)."
                    )
                if (
                    tb_b.is_solution_dependent
                    and tb_b.n_solution_components != self._n_components
                ):
                    raise ValueError(
                        f"Solution-dependent trial_basis expects n_solution_components="
                        f"{tb_b.n_solution_components}, but FunctionSpace has "
                        f"n_components={self._n_components}."
                    )

            m_node_b = tb_b.n_nodal_enrichments if tb_b is not None else 0
            m_int_b = tb_b.n_interior_bubbles if tb_b is not None else 0
            nodal_enrich_counts.add(m_node_b)

            quad_arg_b = _resolve_batch_arg(
                quadrature, blk, is_mixed=is_mixed, name="quadrature"
            )
            qdeg_b = _resolve_batch_arg(
                quadrature_degree,
                blk,
                is_mixed=is_mixed,
                name="quadrature_degree",
                allow_broadcast=True,
            )
            learned_quad_b: LearnedQuadrature | None = (
                quad_arg_b if isinstance(quad_arg_b, LearnedQuadrature) else None
            )

            if global_cf is not None:
                cf_b: jax.Array | None = global_cf[offset_start:offset_end]
                if (
                    tb_b is not None
                    and tb_b.n_cell_features > 0
                    and cf_b.shape[1] != tb_b.n_cell_features
                ):
                    raise ValueError(
                        f"cell_features has F={cf_b.shape[1]}, but trial_basis expects "
                        f"n_cell_features={tb_b.n_cell_features}."
                    )
                if (
                    learned_quad_b is not None
                    and learned_quad_b.n_cell_features > 0
                    and cf_b.shape[1] != learned_quad_b.n_cell_features
                ):
                    raise ValueError(
                        f"cell_features has F={cf_b.shape[1]}, but learned quadrature expects "
                        f"n_cell_features={learned_quad_b.n_cell_features}."
                    )
            else:
                if tb_b is not None and tb_b.n_cell_features > 0:
                    raise ValueError(
                        f"trial_basis requires cell_features of shape ({mesh.n_cells}, "
                        f"{tb_b.n_cell_features}), got None."
                    )
                if learned_quad_b is not None and learned_quad_b.is_per_element:
                    if learned_quad_b.n_cell_features > 0:
                        raise ValueError(
                            f"Per-element learned quadrature requires cell_features of shape "
                            f"({mesh.n_cells}, {learned_quad_b.n_cell_features}), got None."
                        )
                    cf_b = jnp.zeros((blk.n_cells, 1), dtype=jnp.float64)
                else:
                    cf_b = None

            cells_jax_b = jnp.asarray(blk.cells, dtype=jnp.int32)

            if learned_quad_b is not None:
                if learned_quad_b.cell_type != blk.cell_type:
                    raise ValueError(
                        f"Learned quadrature cell_type ({learned_quad_b.cell_type}) does not match "
                        f"block cell_type ({blk.cell_type})."
                    )
                if validate_quadrature:
                    z_sample = (
                        cf_b[: min(4, blk.n_cells)]
                        if cf_b is not None and blk.n_cells > 0
                        else None
                    )
                    validate_learned_quadrature(
                        learned_quad_b,
                        learned_quad_b.default_params(),
                        cell_features_sample=z_sample,
                    )
                q_pts_b, q_wts_b = learned_quad_b.evaluate_jax(
                    learned_quad_b.default_params(),
                    cell_features=cf_b,
                )
                if learned_quad_b.is_per_element:
                    pts_snap = np.asarray(
                        q_pts_b[0]
                        if blk.n_cells > 0
                        else np.zeros(
                            (learned_quad_b.n_points, elem_b.parametric_dim)
                        ),
                        dtype=np.float64,
                    ).copy()
                    wts_snap = np.asarray(
                        q_wts_b[0]
                        if blk.n_cells > 0
                        else np.zeros((learned_quad_b.n_points,)),
                        dtype=np.float64,
                    ).copy()
                    pts_snap.setflags(write=False)
                    wts_snap.setflags(write=False)
                    quad_rule_b = QuadratureRule(
                        points=pts_snap,
                        weights=wts_snap,
                        degree=learned_quad_b.degree,
                        cell_type=blk.cell_type,
                    )
                else:
                    quad_rule_b = learned_quad_b.to_quadrature_rule()
                phi_ref_b, dphi_dxi_ref_b = _tabulate_lagrange_jax(
                    elem_b.cell_type, elem_b.degree, q_pts_b
                )
                geom_b = compute_element_geometry_from_tabulated(
                    self._vertices_jax,
                    cells_jax_b,
                    phi_ref_b,
                    dphi_dxi_ref_b,
                    q_wts_b,
                    elem_b.parametric_dim,
                )
            else:
                if quad_arg_b is None:
                    if qdeg_b is not None:
                        qdeg_eff = int(qdeg_b)
                    elif tb_b is not None and vb_b is not None:
                        qdeg_eff = max(
                            tb_b.default_quadrature_degree(),
                            vb_b.default_quadrature_degree(),
                        )
                    else:
                        qdeg_eff = elem_b.default_quadrature_degree()
                    quad_rule_b = make_quadrature(blk.cell_type, qdeg_eff)
                else:
                    quad_rule_b = quad_arg_b
                if quad_rule_b.cell_type != blk.cell_type:
                    raise ValueError(
                        f"Quadrature cell_type ({quad_rule_b.cell_type}) does not match block "
                        f"cell_type ({blk.cell_type})."
                    )
                pts_arr = jnp.asarray(quad_rule_b.points, dtype=jnp.float64)
                if pts_arr.ndim == 1 and elem_b.parametric_dim == 1:
                    pts_arr = pts_arr[:, None]
                q_pts_b = pts_arr
                q_wts_b = jnp.asarray(quad_rule_b.weights, dtype=jnp.float64)
                phi_np, dphi_dxi_np = elem_b.tabulate(quad_rule_b.points)
                phi_ref_b = jnp.asarray(phi_np, dtype=jnp.float64)
                dphi_dxi_ref_b = jnp.asarray(dphi_dxi_np, dtype=jnp.float64)
                geom_b = compute_element_geometry_from_tabulated(
                    self._vertices_jax,
                    cells_jax_b,
                    phi_ref_b,
                    dphi_dxi_ref_b,
                    q_wts_b,
                    elem_b.parametric_dim,
                )

            if vb_b is not None:
                t_phi_b, t_dphi_dx_b = evaluate_basis_physical(geom_b, vb_b, q_pts_b)
            else:
                t_phi_b = geom_b.phi
                t_dphi_dx_b = geom_b.dphi_dx

            if validate_basis and tb_b is not None and tb_b.is_learned:
                z_sample = (
                    cf_b[0] if cf_b is not None and blk.n_cells > 0 else None
                )
                validate_learned_basis(
                    tb_b,
                    tb_b.default_params(),
                    cell_features_sample=z_sample,
                    hessian_tol=self._hessian_tol,
                )

            per_block_specs.append(
                {
                    "block": blk,
                    "offset": offset_start,
                    "element": elem_b,
                    "quadrature": quad_rule_b,
                    "cells_jax": cells_jax_b,
                    "geometry": geom_b,
                    "phi_ref": phi_ref_b,
                    "dphi_dxi_ref": dphi_dxi_ref_b,
                    "quad_points": q_pts_b,
                    "quad_weights": q_wts_b,
                    "test_phi": t_phi_b,
                    "test_dphi_dx": t_dphi_dx_b,
                    "trial_basis": tb_b,
                    "test_basis": vb_b,
                    "learned_quadrature": learned_quad_b,
                    "cell_features": cf_b,
                    "m_int": m_int_b,
                    "condense": bool(condense_interior) and (m_int_b > 0),
                }
            )

        if len(nodal_enrich_counts) > 1:
            raise ValueError(
                f"All element batches in a mixed FunctionSpace must share identical "
                f"n_nodal_enrichments (got {sorted(nodal_enrich_counts)})."
            )

        self._n_nodal_enrichments: int = next(iter(nodal_enrich_counts))
        self._n_dofs_per_node: int = 1 + self._n_nodal_enrichments
        self._n_nodal_global_dofs: int = (
            mesh.n_vertices * self._n_dofs_per_node * u
        )

        # Second pass: build global DOF maps per batch.
        n_dpn = self._n_dofs_per_node
        slots = np.arange(n_dpn, dtype=np.int32)
        comps = np.arange(u, dtype=np.int32)
        int_cursor = self._n_nodal_global_dofs

        batches: list[ElementBatch] = []
        for spec in per_block_specs:
            blk = spec["block"]
            elem_b = spec["element"]
            m_int_b = spec["m_int"]
            condense_b = spec["condense"]

            nodal_dofs_np = (
                (blk.cells[:, :, None, None] * n_dpn + slots[None, None, :, None]) * u
                + comps[None, None, None, :]
            ).reshape(blk.n_cells, elem_b.n_nodes * n_dpn * u).astype(np.int32)
            nodal_dofs_jax = jnp.asarray(nodal_dofs_np, dtype=jnp.int32)

            if m_int_b > 0 and not condense_b:
                int_offset_b = int_cursor
                int_dofs_np = (
                    int_offset_b
                    + np.arange(blk.n_cells, dtype=np.int32)[:, None] * (m_int_b * u)
                    + np.arange(m_int_b * u, dtype=np.int32)[None, :]
                )
                elem_dofs_np = np.concatenate([nodal_dofs_np, int_dofs_np], axis=1).astype(
                    np.int32
                )
                int_cursor += blk.n_cells * m_int_b * u
            else:
                int_offset_b = 0
                elem_dofs_np = nodal_dofs_np

            elem_dofs_jax = jnp.asarray(elem_dofs_np, dtype=jnp.int32)
            batches.append(
                ElementBatch(
                    cell_type=blk.cell_type,
                    degree=blk.degree,
                    element=elem_b,
                    quadrature=spec["quadrature"],
                    cells_np=blk.cells,
                    cells=spec["cells_jax"],
                    elem_dofs_np=elem_dofs_np,
                    elem_dofs=elem_dofs_jax,
                    nodal_elem_dofs_np=nodal_dofs_np,
                    nodal_elem_dofs=nodal_dofs_jax,
                    global_cell_offset=spec["offset"],
                    geometry=spec["geometry"],
                    phi_ref=spec["phi_ref"],
                    dphi_dxi_ref=spec["dphi_dxi_ref"],
                    quad_points=spec["quad_points"],
                    quad_weights=spec["quad_weights"],
                    test_phi=spec["test_phi"],
                    test_dphi_dx=spec["test_dphi_dx"],
                    trial_basis=spec["trial_basis"],
                    test_basis=spec["test_basis"],
                    learned_quadrature=spec["learned_quadrature"],
                    cell_features=spec["cell_features"],
                    condense_interior=condense_b,
                    interior_dof_offset=int_offset_b,
                )
            )

        self._batches: tuple[ElementBatch, ...] = tuple(batches)
        self._n_interior_global_dofs: int = int_cursor - self._n_nodal_global_dofs
        self._n_dofs: int = int_cursor
        self._cell_features_global: jax.Array | None = global_cf
        self._cell_coords_jax: jax.Array | None = None

        self._sparsity_pattern: SparsityPattern | None = None
        self._lumped_mass_diag: jax.Array | None = None
        self._consistent_mass_diag: jax.Array | None = None
        self._has_positive_lumped_mass: bool | None = None
        self._projection_cache: dict[str, Any] = {}
        self._hanging_constraints: tuple[Any, ...] | None = (
            None if self._enforce_hanging_constraints else ()
        )

    @property
    def enforce_hanging_constraints(self) -> bool:
        return self._enforce_hanging_constraints

    @property
    def hierarchy(self) -> Any:
        return self._hierarchy

    @property
    def hanging_constraints(self) -> tuple[Any, ...]:
        """Lazily computed :class:`MultiPointConstraint`s for hanging and mixed-$p$ interfaces."""
        if self._hanging_constraints is None:
            from .hanging import build_hp_constraints

            with jax.ensure_compile_time_eval():
                hc = build_hp_constraints(self, hierarchy=self._hierarchy)
            self._hanging_constraints = hc
        return self._hanging_constraints

    def _single_batch(self, attr_name: str) -> ElementBatch:
        if len(self._batches) != 1:
            raise ValueError(
                f"FunctionSpace is mixed ({len(self._batches)} element batches); "
                f"use space.batches instead of space.{attr_name}."
            )
        return self._batches[0]

    # ------------------------------------------------------------------
    # Multi-batch properties (valid on all spaces)
    # ------------------------------------------------------------------

    @property
    def mesh(self) -> Mesh:
        return self._mesh

    @property
    def batches(self) -> tuple[ElementBatch, ...]:
        return self._batches

    @property
    def is_mixed(self) -> bool:
        return len(self._batches) > 1

    @property
    def vertices(self) -> jax.Array:
        """Default mesh vertex coordinates on device, shape ``(V, D)``, ``float64``."""
        return self._vertices_jax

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
    def is_petrov_galerkin(self) -> bool:
        return any(
            (b.trial_basis is not None) or (b.test_basis is not None)
            for b in self._batches
        )

    @property
    def has_learned_basis(self) -> bool:
        return any(
            b.trial_basis is not None and b.trial_basis.is_learned
            for b in self._batches
        )

    @property
    def has_solution_dependent_basis(self) -> bool:
        return any(
            b.trial_basis is not None and b.trial_basis.is_solution_dependent
            for b in self._batches
        )

    @property
    def has_learned_quadrature(self) -> bool:
        return any(b.learned_quadrature is not None for b in self._batches)

    @property
    def has_per_element_quadrature(self) -> bool:
        return any(
            b.learned_quadrature is not None and b.learned_quadrature.is_per_element
            for b in self._batches
        )

    @property
    def n_nodal_enrichments(self) -> int:
        return self._n_nodal_enrichments

    @property
    def n_dofs_per_node(self) -> int:
        return self._n_dofs_per_node

    @property
    def n_interior_bubbles(self) -> int:
        counts = {b.n_interior_bubbles for b in self._batches}
        if len(counts) == 1:
            return next(iter(counts))
        raise ValueError(
            "FunctionSpace has different n_interior_bubbles across batches; "
            "inspect batch.n_interior_bubbles instead."
        )

    @property
    def condense_interior(self) -> bool:
        return any(b.condense_interior for b in self._batches)

    @property
    def has_condensed_interior(self) -> bool:
        return any(b.has_condensed_interior for b in self._batches)

    @property
    def hessian_tol(self) -> float:
        return self._hessian_tol

    # ------------------------------------------------------------------
    # Single-shape compatibility properties
    # ------------------------------------------------------------------

    @property
    def element(self) -> ReferenceElement:
        return self._single_batch("element").element

    @property
    def quadrature(self) -> QuadratureRule:
        return self._single_batch("quadrature").quadrature

    @property
    def learned_quadrature(self) -> LearnedQuadrature | None:
        return self._single_batch("learned_quadrature").learned_quadrature

    @property
    def geometry(self) -> ElementGeometry:
        return self._single_batch("geometry").geometry

    @property
    def trial_basis(self) -> TrialBasis | None:
        return self._single_batch("trial_basis").trial_basis

    @property
    def test_basis(self) -> TrialBasis | None:
        return self._single_batch("test_basis").test_basis

    @property
    def test_phi(self) -> jax.Array:
        """Fixed test-space values at quadrature points, shape ``(Q, N_loc)``."""
        return self._single_batch("test_phi").test_phi

    @property
    def test_dphi_dx(self) -> jax.Array:
        """Fixed test-space physical gradients, shape ``(E, Q, N_loc, D)``."""
        return self._single_batch("test_dphi_dx").test_dphi_dx

    @property
    def cell_features(self) -> jax.Array | None:
        if not self.is_mixed:
            return self._batches[0].cell_features
        return self._cell_features_global

    @property
    def n_local_nodal_shape_functions(self) -> int:
        return self._single_batch(
            "n_local_nodal_shape_functions"
        ).n_local_nodal_shape_functions

    @property
    def n_local_shape_functions(self) -> int:
        return self._single_batch("n_local_shape_functions").n_local_shape_functions

    @property
    def n_assembled_local_shape_functions(self) -> int:
        return self._single_batch(
            "n_assembled_local_shape_functions"
        ).n_assembled_local_shape_functions

    @property
    def cells(self) -> jax.Array:
        """Element node connectivity on device, shape ``(E, N)``, ``int32``."""
        return self._single_batch("cells").cells

    @property
    def cell_coords(self) -> jax.Array:
        """Lazily cached element nodal coordinates on device, shape ``(E, N, D)``, ``float64``."""
        b0 = self._single_batch("cell_coords")
        if self._cell_coords_jax is None:
            coords_np = np.asarray(self._mesh.vertices, dtype=np.float64)[b0.cells_np]
            with jax.ensure_compile_time_eval():
                arr = jnp.asarray(coords_np, dtype=jnp.float64)
            if not isinstance(arr, jax.core.Tracer):
                self._cell_coords_jax = arr
            return arr
        return self._cell_coords_jax

    @property
    def elem_dofs(self) -> jax.Array:
        """Global element DOF map on device, shape ``(E, N_asm * U)``, ``int32``."""
        return self._single_batch("elem_dofs").elem_dofs

    @property
    def nodal_elem_dofs(self) -> jax.Array:
        """Nodal-block element DOF map on device, shape ``(E, N * n_dpn * U)``, ``int32``."""
        return self._single_batch("nodal_elem_dofs").nodal_elem_dofs

    # ------------------------------------------------------------------
    # Multi-batch cached sparsity & mass diagonals (tracer-safe!)
    # ------------------------------------------------------------------

    @property
    def sparsity_pattern(self) -> SparsityPattern:
        """Lazily constructed multi-block CSR sparsity pattern and scatter map on GPU."""
        if self._sparsity_pattern is None:
            with jax.ensure_compile_time_eval():
                pat = build_coupled_sparsity_pattern(
                    [b.elem_dofs_np for b in self._batches], self.n_dofs
                )
            self._sparsity_pattern = pat
        return self._sparsity_pattern

    @property
    def lumped_mass_diag(self) -> jax.Array:
        """Lazily computed scalar nodal row-sum lumped mass vector of shape ``(V,)``, ``float64``."""
        if self._lumped_mass_diag is None:
            with jax.ensure_compile_time_eval():
                val = jnp.zeros((self.n_nodes,), dtype=jnp.float64)
                for b in self._batches:
                    if b.geometry.phi.ndim == 2:
                        m_e = jnp.einsum("qn,eq->en", b.geometry.phi, b.geometry.JxW)
                    else:
                        m_e = jnp.einsum("eqn,eq->en", b.geometry.phi, b.geometry.JxW)
                    val = val.at[b.cells].add(m_e)
            if not isinstance(val, jax.core.Tracer):
                self._lumped_mass_diag = val
            return val
        return self._lumped_mass_diag

    @property
    def consistent_mass_diag(self) -> jax.Array:
        """Lazily computed strictly positive diagonal of the consistent scalar mass matrix ``(V,)``."""
        if self._consistent_mass_diag is None:
            with jax.ensure_compile_time_eval():
                val = jnp.zeros((self.n_nodes,), dtype=jnp.float64)
                for b in self._batches:
                    if b.geometry.phi.ndim == 2:
                        m_e = jnp.einsum(
                            "qn,qn,eq->en",
                            b.geometry.phi,
                            b.geometry.phi,
                            b.geometry.JxW,
                        )
                    else:
                        m_e = jnp.einsum(
                            "eqn,eqn,eq->en",
                            b.geometry.phi,
                            b.geometry.phi,
                            b.geometry.JxW,
                        )
                    val = val.at[b.cells].add(m_e)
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
                with jax.ensure_compile_time_eval():
                    m = self.lumped_mass_diag
                    max_abs = float(jnp.max(jnp.abs(m)))
                    min_val = float(jnp.min(m))
                self._has_positive_lumped_mass = bool(
                    max_abs > 0.0 and min_val > 1e-12 * max_abs
                )
        return self._has_positive_lumped_mass

    # ------------------------------------------------------------------
    # Dynamic geometry & trial-space evaluation (batched + single-shape)
    # ------------------------------------------------------------------

    def evaluate_batch_geometry(
        self,
        batch: ElementBatch,
        *,
        vertices: jax.Array | None = None,
        quad_params: Any = None,
    ) -> tuple[ElementGeometry, jax.Array, jax.Array, jax.Array]:
        """Return ``(geom, quad_points, test_phi, test_dphi_dx)`` for ``batch``.

        Fast path (``vertices is None`` and no active learned quadrature override)
        returns precomputed static geometry with zero overhead.
        Dynamic ``vertices`` uses pure-JAX :func:`compute_element_geometry_from_tabulated`
        without ``jacfwd`` or host checks, making it directly traceable under ``jax.jit``
        and ``jax.grad``.
        """
        use_dyn_quad = (quad_params is not None) and (
            batch.learned_quadrature is not None
        )
        if vertices is None and not use_dyn_quad:
            return (
                batch.geometry,
                batch.quad_points,
                batch.test_phi,
                batch.test_dphi_dx,
            )

        verts_eff = (
            self._vertices_jax
            if vertices is None
            else jnp.asarray(vertices, dtype=jnp.float64)
        )
        if use_dyn_quad:
            assert batch.learned_quadrature is not None
            pts, wts = batch.learned_quadrature.evaluate_jax(
                quad_params, cell_features=batch.cell_features
            )
            geom = compute_element_geometry_jax(
                verts_eff, batch.cells, batch.element, pts, wts
            )
        else:
            pts = batch.quad_points
            geom = compute_element_geometry_from_tabulated(
                verts_eff,
                batch.cells,
                batch.phi_ref,
                batch.dphi_dxi_ref,
                batch.quad_weights,
                batch.element.parametric_dim,
            )

        if batch.test_basis is not None:
            t_phi, t_dphi_dx = evaluate_basis_physical(geom, batch.test_basis, pts)
        else:
            t_phi = geom.phi
            t_dphi_dx = geom.dphi_dx
        return geom, pts, t_phi, t_dphi_dx

    def evaluate_geometry(
        self,
        quad_params: Any = None,
        *,
        vertices: jax.Array | None = None,
    ) -> tuple[ElementGeometry, jax.Array, jax.Array, jax.Array]:
        """Single-shape convenience wrapper around :meth:`evaluate_batch_geometry`."""
        b0 = self._single_batch("evaluate_geometry")
        return self.evaluate_batch_geometry(
            b0, vertices=vertices, quad_params=quad_params
        )

    def evaluate_batch_trial_basis(
        self,
        batch: ElementBatch,
        basis_params: Any = None,
        u_flat: jax.Array | None = None,
        *,
        vertices: jax.Array | None = None,
        quad_params: Any = None,
        geom: ElementGeometry | None = None,
        quad_points: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Evaluate physical trial basis ``(phi, dphi_dx)`` for ``batch``."""
        if geom is None or quad_points is None:
            g_eff, pts_eff, _, _ = self.evaluate_batch_geometry(
                batch, vertices=vertices, quad_params=quad_params
            )
        else:
            g_eff, pts_eff = geom, quad_points

        if batch.trial_basis is None:
            return g_eff.phi, g_eff.dphi_dx

        p = (
            batch.trial_basis.default_params()
            if basis_params is None
            else basis_params
        )
        u_e_nodal: jax.Array | None = None
        if batch.trial_basis.is_solution_dependent:
            u_vec = self.zeros() if u_flat is None else u_flat
            u_e_nodal = self.extract_batch_nodal_dofs(batch, u_vec)
        return evaluate_basis_physical(
            g_eff,
            batch.trial_basis,
            pts_eff,
            basis_params=p,
            u_e=u_e_nodal,
            cell_features=batch.cell_features,
        )

    def evaluate_trial_basis(
        self,
        basis_params: Any = None,
        u_flat: jax.Array | None = None,
        *,
        vertices: jax.Array | None = None,
        quad_params: Any = None,
        geom: ElementGeometry | None = None,
        quad_points: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Single-shape convenience wrapper around :meth:`evaluate_batch_trial_basis`."""
        b0 = self._single_batch("evaluate_trial_basis")
        return self.evaluate_batch_trial_basis(
            b0,
            basis_params=basis_params,
            u_flat=u_flat,
            vertices=vertices,
            quad_params=quad_params,
            geom=geom,
            quad_points=quad_points,
        )

    # ------------------------------------------------------------------
    # DOF gather/scatter helpers (batched + single-shape)
    # ------------------------------------------------------------------

    def extract_batch_nodal_dofs(
        self, batch: ElementBatch, u_flat: jax.Array
    ) -> jax.Array:
        """Gather nodal-block element DOFs for ``batch`` of shape ``(E_b, N_b * n_dpn, U)``."""
        return u_flat[batch.nodal_elem_dofs].reshape(
            batch.n_elements,
            batch.n_local_nodal_shape_functions,
            self._n_components,
        )

    def extract_batch_dofs(
        self, batch: ElementBatch, u_flat: jax.Array
    ) -> jax.Array:
        """Gather assembled element DOFs for ``batch`` of shape ``(E_b, N_asm_b, U)``."""
        return u_flat[batch.elem_dofs].reshape(
            batch.n_elements,
            batch.n_assembled_local_shape_functions,
            self._n_components,
        )

    def scatter_batch_vector(
        self, batch: ElementBatch, r_e: jax.Array
    ) -> jax.Array:
        """Scatter batch element vector ``(E_b, N_asm_b, U)`` or ``(E_b, N_asm_b*U)`` to ``(n_dofs,)``."""
        r_flat = r_e.reshape(batch.n_elements, -1)
        return (
            jnp.zeros((self.n_dofs,), dtype=r_flat.dtype)
            .at[batch.elem_dofs]
            .add(r_flat)
        )

    def extract_nodal_element_dofs(self, u_flat: jax.Array) -> jax.Array:
        """Gather nodal-block element DOFs of shape ``(E, N * n_dpn, U)`` (single-shape)."""
        b0 = self._single_batch("extract_nodal_element_dofs")
        return self.extract_batch_nodal_dofs(b0, u_flat)

    def extract_element_dofs(self, u_flat: jax.Array) -> jax.Array:
        """Gather assembled element DOFs of shape ``(E, N_asm, U)`` (single-shape)."""
        b0 = self._single_batch("extract_element_dofs")
        return self.extract_batch_dofs(b0, u_flat)

    def scatter_element_vector(self, r_e: jax.Array) -> jax.Array:
        """Scatter element residual/load ``(E, N_asm, U)`` or ``(E, N_asm*U)`` to ``(n_dofs,)``."""
        b0 = self._single_batch("scatter_element_vector")
        return self.scatter_batch_vector(b0, r_e)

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
            return (
                (node_arr[:, None] * n_dpn + slots[None, :]) * u + comp
            ).ravel().astype(np.int32)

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
        return (
            (node_arr[:, None] * n_dpn + slots[None, :]) * u + comp
        ).ravel().astype(np.int32)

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
            self.dof_index(
                np.arange(self.n_nodes, dtype=np.int32), component=None, enrichment=0
            ),
            dtype=jnp.int32,
        )
        return out.at[prim_dofs].set(vals_2d.ravel())
