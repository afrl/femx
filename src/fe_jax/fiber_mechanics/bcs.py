"""Boundary condition generators and schedule utilities for VTMSFabric and fiber structures."""

from typing import Any, Callable, Sequence
import numpy as np
from ..boundary_conditions import BCType, DirichletBC, NeumannBC
from .vtms_structs import VTMSFabric


def _resolve_target_fibers(
    fabric: VTMSFabric,
    fiber_ids: int | Sequence[int] | None = None,
    bundle_ids: int | Sequence[int] | None = None,
    material_ids: int | Sequence[int] | None = None,
) -> list[int]:
    """Resolves and deduplicates global fiber indices from fiber, bundle, or material selectors."""
    total_fibers = fabric.fiber_offsets.shape[0] - 1
    if fiber_ids is None and bundle_ids is None and material_ids is None:
        return list(range(total_fibers))

    selected = set()

    if fiber_ids is not None:
        f_list = [fiber_ids] if isinstance(fiber_ids, (int, np.integer)) else fiber_ids
        selected.update(int(f) for f in f_list)

    if bundle_ids is not None:
        b_list = [bundle_ids] if isinstance(bundle_ids, (int, np.integer)) else bundle_ids
        for b_id in b_list:
            start_f = fabric.bundle_offsets[b_id]
            end_f = fabric.bundle_offsets[b_id + 1]
            selected.update(range(start_f, end_f))

    if material_ids is not None:
        m_list = [material_ids] if isinstance(material_ids, (int, np.integer)) else material_ids
        for b_id in range(fabric.get_n_bundles()):
            if fabric.get_material_id(b_id) in m_list:
                start_f = fabric.bundle_offsets[b_id]
                end_f = fabric.bundle_offsets[b_id + 1]
                selected.update(range(start_f, end_f))

    return sorted(selected)


def pin_fiber_ends(
    fabric: VTMSFabric,
    fiber_ids: int | Sequence[int] | None = None,
    bundle_ids: int | Sequence[int] | None = None,
    material_ids: int | Sequence[int] | None = None,
    components: Sequence[int] | None = None,
    value: float = 0.0,
    ends: str = "both",
) -> list[DirichletBC]:
    """Pins start (x0), end (xN), or both nodes for target fibers, bundles, or materials."""
    target_fibers = _resolve_target_fibers(
        fabric, fiber_ids=fiber_ids, bundle_ids=bundle_ids, material_ids=material_ids
    )

    if components is None:
        dim = fabric.points.shape[1] if fabric.points.ndim > 1 else 1
        components = tuple(range(dim))

    bcs = []
    ends_lower = ends.lower()
    for f_id in target_fibers:
        start_idx = fabric.fiber_offsets[f_id]
        end_idx = fabric.fiber_offsets[f_id + 1] - 1

        target_nodes = []
        if ends_lower in ("both", "all"):
            target_nodes = [start_idx, end_idx]
        elif ends_lower in ("start", "x0", "0"):
            target_nodes = [start_idx]
        elif ends_lower in ("end", "xn", "n"):
            target_nodes = [end_idx]
        else:
            raise ValueError(f"Unknown ends option '{ends}'. Expected 'both', 'start', or 'end'.")

        for node_idx in target_nodes:
            for c in components:
                bcs.append(
                    DirichletBC(
                        index=int(node_idx),
                        component=int(c),
                        value=value,
                        bc_type=BCType.NODE,
                    )
                )
    return bcs


def apply_integrated_line_load(
    fabric: VTMSFabric,
    force_func: Callable[[float], float],
    fiber_ids: int | Sequence[int] | None = None,
    bundle_ids: int | Sequence[int] | None = None,
    material_ids: int | Sequence[int] | None = None,
    component: int = 1,
    axis_coord_index: int = 2,
) -> list[NeumannBC]:
    """Integrates a continuous line load along interior nodes of target fibers using Simpson's 1/3 rule."""
    target_fibers = _resolve_target_fibers(
        fabric, fiber_ids=fiber_ids, bundle_ids=bundle_ids, material_ids=material_ids
    )

    bcs = []
    for f_id in target_fibers:
        start = fabric.fiber_offsets[f_id]
        final = fabric.fiber_offsets[f_id + 1]
        for i in range(start + 1, final - 1):
            coords = fabric.points[i - 1 : i + 2, axis_coord_index]
            integrated_force = (coords[-1] - coords[0]) / 6.0 * (
                force_func(coords[0]) + 4.0 * force_func(coords[1]) + force_func(coords[2])
            )
            bcs.append(
                NeumannBC(
                    index=int(i),
                    component=component,
                    value=float(integrated_force),
                    bc_type=BCType.NODE,
                )
            )
    return bcs


def apply_point_load(
    fabric: VTMSFabric,
    value: float = 1.0,
    fiber_ids: int | Sequence[int] | None = None,
    bundle_ids: int | Sequence[int] | None = None,
    material_ids: int | Sequence[int] | None = None,
    node_fraction: float = 0.5,
    component: int = 0,
    span: int = 1,
) -> list[NeumannBC]:
    """Applies discrete point force at specified fractional node position along target fibers."""
    target_fibers = _resolve_target_fibers(
        fabric, fiber_ids=fiber_ids, bundle_ids=bundle_ids, material_ids=material_ids
    )

    bcs = []
    half_span = span // 2
    for f_id in target_fibers:
        start = fabric.fiber_offsets[f_id]
        n_nodes = fabric.fiber_offsets[f_id + 1] - start
        mid_rel = int(np.round((n_nodes - 1) * node_fraction))
        center_idx = start + mid_rel

        for offset in range(-half_span, half_span + 1):
            idx = center_idx + offset
            if start <= idx < fabric.fiber_offsets[f_id + 1]:
                bcs.append(
                    NeumannBC(
                        index=int(idx),
                        component=component,
                        value=float(value),
                        bc_type=BCType.NODE,
                    )
                )
    return bcs


def create_bc_schedule(
    bc_builder_fn: Callable[[Any], list[DirichletBC | NeumannBC]],
    parameter_steps: Sequence[Any],
    stages: Sequence[str] = ("LOAD",),
) -> tuple[list[list[DirichletBC | NeumannBC]], list[tuple[str, int]]]:
    """Constructs dynamic multi-stage boundary condition schedules across parameter steps."""
    dyn_bcs = []
    labels = []
    for k, param in enumerate(parameter_steps):
        for stage in stages:
            stage_upper = stage.upper()
            if stage_upper not in ("LOAD", "RELAX", "HOLD"):
                raise ValueError(f"Unknown schedule stage: '{stage}'")
            dyn_bcs.append(bc_builder_fn(param))
            labels.append((stage_upper, k))
    return dyn_bcs, labels
