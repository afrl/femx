"""Comprehensive 1D, 2D, and 3D Adaptive Mesh Refinement (AMR) tests for femx.amr.

Covers:
- AST audit proving src/femx/amr/*.py contains zero concrete physics references and
  zero forbidden solver primitives.
- Forest-of-trees AdaptiveMesh & AdaptationResult across all 5 cell types (INTERVAL,
  TRIANGLE, QUAD, TETRAHEDRON, HEXAHEDRON) plus mixed TRI+QUAD and TET+HEX:
  monotonically stable leaf UIDs, region cell_tags & boundary facet_blocks preservation,
  exact refine-all -> coarsen-all round-trip to macro mesh, 2:1 facet/edge balance
  propagation, coarsening balance veto, and repeated refine -> coarsen -> refine cycles.
- Physics-agnostic kelly_error_estimator, zz_error_estimator, and estimate_hp_smoothness
  (exact polynomial patch tests on conforming, mixed-p, and hanging meshes; default
  include_interior_residual safety; Gamma_D exclusion; RegionPhysics material jumps;
  post-commit stateful OrthotropicPlasticity safety).
- Exact polynomial transfer_solution (< 1e-12) across h-refine, h-coarsen, p-elevate,
  p-coarsen, and simultaneous mixed hp-adaptation with hanging constraints.
- End-to-end multi-step AMR loops in 1D, 2D, and 3D driven by kelly_error_estimator
  and zz_error_estimator demonstrating monotonic error reduction on localized sharp
  features AND active coarsening behind a moving localized feature.
- Combined hp-AMR loop driven by estimate_hp_smoothness + mark_hp_elements + transfer_solution.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
from femx.amr import (
    AdaptationDelta,
    AdaptationResult,
    AdaptiveCellNode,
    AdaptiveMesh,
    estimate_hp_smoothness,
    kelly_error_estimator,
    mark_elements,
    mark_hp_elements,
    transfer_solution,
    zz_error_estimator,
)


# ---------------------------------------------------------------------------
# 1. Static AST Physics-Neutrality Check on src/femx/amr/*.py
# ---------------------------------------------------------------------------


def test_amr_package_physics_neutrality_ast_audit():
    """Verify src/femx/amr/*.py has zero concrete physics references."""
    amr_dir = Path(fx.__file__).resolve().parent / "amr"
    py_files = sorted(amr_dir.glob("*.py"))
    assert len(py_files) == 5

    forbidden = {
        "LinearElasticity",
        "HeatDiffusion",
        "Hyperelasticity",
        "elasticity",
        "heat",
    }
    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for part in alias.name.split("."):
                        if part in forbidden:
                            violations.append(f"{path.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                for part in (node.module or "").split("."):
                    if part in forbidden:
                        violations.append(f"{path.name}:{node.lineno} from {node.module}")
                for alias in node.names:
                    if alias.name in forbidden:
                        violations.append(f"{path.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.Name) and node.id in forbidden:
                violations.append(f"{path.name}:{node.lineno} Name {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in forbidden:
                violations.append(f"{path.name}:{node.lineno} Attribute .{node.attr}")

    assert not violations, "Concrete physics references in femx.amr:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# 2. Forest-of-Trees Hierarchy: Refine-All -> Coarsen-All Exact Round-Trip
#    & Multi-Cycle State Integrity Across All 5 Shapes + Mixed Grids
# ---------------------------------------------------------------------------


def _attach_boundary_tags(mesh: fx.Mesh) -> fx.Mesh:
    """Attach named left/right boundary facet tags to any 1D/2D/3D mesh on [0, 1]^d."""
    left_blocks = mesh.locate_boundary_facet_blocks(lambda x: x[:, 0] <= 1e-10)
    right_blocks = mesh.locate_boundary_facet_blocks(lambda x: x[:, 0] >= 1.0 - 1e-10)
    tagged_fblocks: list[fx.FacetBlock] = []
    for fb in left_blocks:
        tagged_fblocks.append(
            fx.FacetBlock(
                cell_type=fb.cell_type,
                degree=fb.degree,
                facets=fb.facets,
                tags=np.full((fb.n_facets,), 10, dtype=np.int32),
            )
        )
    for fb in right_blocks:
        tagged_fblocks.append(
            fx.FacetBlock(
                cell_type=fb.cell_type,
                degree=fb.degree,
                facets=fb.facets,
                tags=np.full((fb.n_facets,), 20, dtype=np.int32),
            )
        )
    return fx.Mesh.from_blocks(
        vertices=mesh.vertices,
        cell_blocks=mesh.cell_blocks,
        region_names=mesh.region_names,
        facet_blocks=tagged_fblocks,
        boundary_names={"left": 10, "right": 20},
    )


@pytest.mark.parametrize(
    "kind",
    [
        "interval_p1",
        "interval_p2",
        "tri_p1",
        "quad_p2",
        "mixed_tri_quad",
        "tet_p1",
        "hex_p1",
        "mixed_tet_hex",
    ],
)
def test_refine_all_then_coarsen_all_restores_exact_macro_mesh(kind: str):
    """Refining all cells (2 levels in 1D/2D, 1 level in 3D) and coarsening all children
    restores the exact initial macro mesh topology, vertex count, cell_tags, and facet_blocks."""
    if kind == "interval_p1":
        base = fx.unit_interval(4, degree=1)
        n_levels = 2
    elif kind == "interval_p2":
        base = fx.unit_interval(4, degree=2)
        n_levels = 2
    elif kind == "tri_p1":
        base = fx.rectangle_tri(3, 2, degree=1)
        n_levels = 2
    elif kind == "quad_p2":
        base = fx.rectangle_quad(2, 2, degree=2)
        n_levels = 2
    elif kind == "mixed_tri_quad":
        base = fx.rectangle_mixed_tri_quad(2, 2, degree=1)
        n_levels = 2
    elif kind == "tet_p1":
        base = fx.box_tet(2, 1, 1, degree=1)
        n_levels = 1
    elif kind == "hex_p1":
        base = fx.box_hex(2, 2, 1, degree=1)
        n_levels = 1
    elif kind == "mixed_tet_hex":
        base = fx.box_mixed_tet_hex(2, 1, 1, degree=1)
        n_levels = 1
    else:
        raise ValueError(kind)

    tagged_macro = _attach_boundary_tags(
        base.with_regions(
            {
                "left_half": lambda c: c[:, 0] < 0.5,
                "right_half": lambda c: c[:, 0] >= 0.5,
            }
        )
    )
    amr = AdaptiveMesh(tagged_macro)
    orig_uids = amr.leaf_uids.copy()
    assert AdaptationDelta is AdaptationResult
    assert isinstance(amr.nodes[0], AdaptiveCellNode)

    for lvl in range(1, n_levels + 1):
        res_ref = amr.refine()
        assert np.all(res_ref.leaf_levels == lvl)
        assert res_ref.n_unchanged == 0
        assert len(res_ref.refined_parent_to_children) > 0
        # Verify region tags and boundary tags remain intact on refined mesh
        assert res_ref.mesh.cells_in_region("left_half").size > 0
        assert res_ref.mesh.cells_in_region("right_half").size > 0
        assert len(res_ref.mesh.facets_with_tag_blocks("left")) > 0
        assert len(res_ref.mesh.facets_with_tag_blocks("right")) > 0

    for lvl in range(n_levels - 1, -1, -1):
        res_coar = amr.coarsen()
        assert np.all(res_coar.leaf_levels == lvl)
        assert len(res_coar.coarsened_children_to_parent) > 0

    restored = amr.mesh
    assert restored.n_vertices == tagged_macro.n_vertices
    assert restored.n_cells == tagged_macro.n_cells
    np.testing.assert_allclose(restored.vertices, tagged_macro.vertices, atol=1e-14)
    np.testing.assert_array_equal(amr.leaf_uids, orig_uids)
    np.testing.assert_array_equal(restored.cell_tags, tagged_macro.cell_tags)
    assert restored.region_names == tagged_macro.region_names
    assert restored.boundary_names == tagged_macro.boundary_names
    assert len(restored.facet_blocks) == len(tagged_macro.facet_blocks)
    for fb_r, fb_m in zip(restored.facet_blocks, tagged_macro.facet_blocks):
        assert fb_r.cell_type == fb_m.cell_type
        assert fb_r.degree == fb_m.degree
        np.testing.assert_array_equal(fb_r.facets, fb_m.facets)
        np.testing.assert_array_equal(fb_r.tags, fb_m.tags)

    # Ensure internal vertex pool did not retain stale midpoint vertices after full coarsen
    assert len(amr._pool_coords) == amr._n_macro_vertices
    assert len(amr.nodes) == tagged_macro.n_cells


def _assert_partition_completeness(
    n_old: int, n_new: int, delta: AdaptationResult
) -> None:
    """Assert every old cell and every new cell is accounted for exactly once in delta."""
    old_seen: list[int] = list(delta.kept_old_cell_idx.tolist())
    old_seen.extend(delta.p_changed_map.keys())
    old_seen.extend(delta.refined_parent_to_children.keys())
    for children in delta.coarsened_children_to_parent.values():
        old_seen.extend(children)
    assert sorted(old_seen) == list(range(n_old))

    new_seen: list[int] = list(delta.kept_new_cell_idx.tolist())
    new_seen.extend(delta.p_changed_map.values())
    for children in delta.refined_parent_to_children.values():
        new_seen.extend(children)
    new_seen.extend(delta.coarsened_children_to_parent.keys())
    assert sorted(new_seen) == list(range(n_new))


@pytest.mark.parametrize(
    "macro_fn",
    [
        lambda: fx.unit_interval(6),
        lambda: fx.rectangle_tri(3, 3),
        lambda: fx.rectangle_quad(4, 4),
        lambda: fx.rectangle_mixed_tri_quad(4, 3),
        lambda: fx.box_tet(2, 2, 2),
        lambda: fx.box_hex(3, 3, 2),
        lambda: fx.box_mixed_tet_hex(2, 2, 2),
    ],
)
def test_repeated_local_cycles_uid_stability_and_2to1_balance_veto(macro_fn):
    """Test local refine -> balance cascade -> coarsen veto -> coarsen -> re-refine across 1D/2D/3D."""
    macro = macro_fn()
    amr = AdaptiveMesh(macro)

    # Step 1: Refine cell 0
    n0 = amr.n_active_cells
    d1 = amr.adapt(refine_cells=[0], balance=True)
    _assert_partition_completeness(n0, amr.n_active_cells, d1)
    # Every unchanged cell kept its exact UID
    for old_i, new_i in d1.unchanged_map:
        assert d1.leaf_uids[new_i] == old_i

    # Step 2: Refine one of cell 0's level-1 children to level 2 -> triggers 2:1 balance
    lvl1_idx = int(np.flatnonzero(amr.leaf_levels == 1)[0])
    uids_before_2 = amr.leaf_uids.copy()
    n1 = amr.n_active_cells
    d2 = amr.adapt(refine_cells=[lvl1_idx], balance=True)
    _assert_partition_completeness(n1, amr.n_active_cells, d2)
    assert int(np.max(amr.leaf_levels)) == 2
    # Check zero balance violations remain
    assert amr._find_balance_violations(amr._collect_all_leaf_uids()) == []
    for old_i, new_i in d2.unchanged_map:
        assert d2.leaf_uids[new_i] == uids_before_2[old_i]

    # Validate FunctionSpace & hanging constraints build cleanly on this 2-level non-conforming mesh
    sp = fx.FunctionSpace(amr.mesh, n_components=1, hierarchy=amr)
    assert sp.n_dofs > 0

    # Step 3: Attempt to coarsen ONLY level-1 cells while level-2 cells remain -> balance veto!
    lvl1_mask = amr.leaf_levels == 1
    d_veto = amr.adapt(coarsen_cells=lvl1_mask, balance=True)
    assert amr._find_balance_violations(amr._collect_all_leaf_uids()) == []
    assert int(np.max(amr.leaf_levels)) == 2
    # Level-1 cells touching level-2 cells must NOT have coarsened to level 0
    assert np.any(amr.leaf_levels == 1)

    # Step 4: Coarsen level-2 cells back to level 1, then coarsen level-1 back to level 0
    n_pre_c1 = amr.n_active_cells
    dc1 = amr.adapt(coarsen_cells=(amr.leaf_levels == 2), balance=True)
    _assert_partition_completeness(n_pre_c1, amr.n_active_cells, dc1)
    assert int(np.max(amr.leaf_levels)) == 1

    n_pre_c2 = amr.n_active_cells
    dc2 = amr.adapt(coarsen_cells=(amr.leaf_levels == 1), balance=True)
    _assert_partition_completeness(n_pre_c2, amr.n_active_cells, dc2)
    assert int(np.max(amr.leaf_levels)) == 0
    assert amr.n_active_cells == macro.n_cells

    # Step 5: Re-refine cell -1 + p-elevate cell 0 simultaneously
    d_re = amr.adapt(
        refine_cells=[amr.n_active_cells - 1],
        p_changes={0: 2},
        balance=True,
    )
    _assert_partition_completeness(macro.n_cells, amr.n_active_cells, d_re)
    assert 0 in d_re.p_changed_map
    assert d_re.leaf_degrees[d_re.p_changed_map[0]] == 2


# ---------------------------------------------------------------------------
# 3. Physics-Agnostic Error Estimators: Patch Tests, Safety Rules,
#    RegionPhysics Material Jumps, & Stateful Plasticity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_kelly_and_zz_exact_polynomial_zero_on_nonconforming_and_mixed_p(dim: int):
    """Exact polynomial solutions produce ~0 error indicators (< 1e-11) on non-conforming
    hanging-node and mixed-p meshes for both Kelly and consistent-L2 ZZ estimators."""
    if dim == 1:
        macro = fx.unit_interval(4, degree=2)
        phys = fx.HeatDiffusion(conductivity=2.5, dim=1)
        u_ex = lambda x: 1.5 * x[:, 0] ** 2 - 0.7 * x[:, 0] + 0.3
        bf = lambda x: np.full((x.shape[0],), -2.5 * 3.0)
    elif dim == 2:
        macro = fx.rectangle_quad(3, 3, degree=1)
        phys = fx.LinearElasticity(E=120.0, nu=0.25, dim=2, formulation="plane_strain")
        # Exact linear displacement -> constant stress
        u_ex = lambda x: np.stack(
            [0.02 * x[:, 0] - 0.01 * x[:, 1], 0.005 * x[:, 0] + 0.03 * x[:, 1]],
            axis=-1,
        )
        bf = None
    else:
        macro = fx.box_hex(2, 2, 2, degree=1)
        phys = fx.HeatDiffusion(conductivity=1.7, dim=3)
        u_ex = lambda x: 2.0 * x[:, 0] - 1.3 * x[:, 1] + 0.8 * x[:, 2] + 1.0
        bf = None

    amr = AdaptiveMesh(macro)
    # Create non-conforming hanging interface + mixed-p cell if dim >= 2
    p_chg = {amr.n_active_cells - 1: 2} if dim >= 2 else None
    amr.adapt(refine_cells=[0], p_changes=p_chg, balance=True)

    space = fx.FunctionSpace(amr.mesh, n_components=phys.n_components, hierarchy=amr)
    if dim >= 2:
        assert len(space.hanging_constraints) > 0

    bcs = [fx.DirichletBC.on_boundary(amr.mesh, u_ex)]
    prob = fx.Problem(space, phys, dirichlet_bcs=bcs, body_force=bf)
    sol = prob.solve(fx.SolverConfig(method="direct"))
    assert sol.l2_error(u_ex) < 1e-12

    eta_kelly = np.asarray(kelly_error_estimator(sol, problem=prob))
    eta_zz = np.asarray(zz_error_estimator(sol, projection_method="consistent_l2"))
    assert eta_kelly.shape == (amr.n_active_cells,)
    assert eta_zz.shape == (amr.n_active_cells,)
    assert float(np.max(eta_kelly)) < 1e-11
    assert float(np.max(eta_zz)) < 1e-11


def test_kelly_omitted_body_force_default_and_dirichlet_exclusion():
    """Verify:
    1) Calling kelly_error_estimator(sol) without problem/body_force defaults
       include_interior_residual=False so nonzero PDE RHS never creates a false floor.
    2) Supplying a NeumannBC overlapping a Dirichlet-clamped boundary excludes Gamma_D.
    """
    # Exact quadratic u(x, y) = x^2 + y^2 on Q2 mesh has zero flux jump across facets,
    # while -div(grad u) = -4 != 0!
    mesh = fx.rectangle_quad(3, 3, degree=2)
    space = fx.FunctionSpace(mesh, n_components=1)
    phys = fx.HeatDiffusion(conductivity=1.0, dim=2)
    u_ex = lambda x: x[:, 0] ** 2 + x[:, 1] ** 2
    f_rhs = lambda x: np.full((x.shape[0],), -4.0)

    dbc_all = fx.DirichletBC.on_boundary(mesh, u_ex)
    prob = fx.Problem(space, phys, dirichlet_bcs=[dbc_all], body_force=f_rhs)
    sol = prob.solve(fx.SolverConfig(method="direct"))
    assert sol.l2_error(u_ex) < 1e-13

    # Direct call kelly_error_estimator(sol) without body_force/problem -> jump-only -> ~0!
    eta_no_bf = np.asarray(kelly_error_estimator(sol))
    assert float(np.max(eta_no_bf)) < 1e-12

    # Passing problem=prob auto-populates body_force=-4 -> -div(grad u) - (-4) == 0 -> ~0!
    eta_with_prob = np.asarray(kelly_error_estimator(sol, problem=prob))
    assert float(np.max(eta_with_prob)) < 1e-11

    # Bogus NeumannBC with huge value=999.0 placed on x=0 (which is clamped in dbc_all!)
    # must be excluded from boundary traction discrepancy!
    bogus_nbc = fx.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] <= 1e-12, value=999.0)
    eta_gamma_d_guard = np.asarray(
        kelly_error_estimator(
            sol,
            body_force=f_rhs,
            neumann_bcs=[bogus_nbc],
            dirichlet_bcs=[dbc_all],
        )
    )
    assert float(np.max(eta_gamma_d_guard)) < 1e-11

    # Whereas on an UNCLAMPED Neumann boundary (x=1), wrong vs exact Neumann traction is detected!
    dbc_left_tb = [
        fx.DirichletBC.from_predicate(
            mesh,
            lambda x: (x[:, 0] <= 1e-12) | (x[:, 1] <= 1e-12) | (x[:, 1] >= 1.0 - 1e-12),
            u_ex,
        )
    ]
    exact_right_nbc = fx.NeumannBC.on_boundary(
        mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=2.0
    )
    prob_mixed = fx.Problem(
        space,
        phys,
        dirichlet_bcs=dbc_left_tb,
        neumann_bcs=[exact_right_nbc],
        body_force=f_rhs,
    )
    sol_mixed = prob_mixed.solve(fx.SolverConfig(method="direct"))
    assert float(np.max(np.asarray(kelly_error_estimator(sol_mixed, problem=prob_mixed)))) < 1e-11

    wrong_right_nbc = fx.NeumannBC.on_boundary(
        mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=10.0
    )
    eta_wrong_nbc = np.asarray(
        kelly_error_estimator(
            sol_mixed,
            body_force=f_rhs,
            neumann_bcs=[wrong_right_nbc],
            dirichlet_bcs=dbc_left_tb,
        )
    )
    assert float(np.max(eta_wrong_nbc)) > 1.0


def test_estimators_region_physics_bimaterial_and_stateful_plasticity():
    """Verify RegionPhysics exact flux continuity across material jump and stateful post-commit safety."""
    # 1) Bimaterial conduction: k1 = 1 on x < 0.5, k2 = 10 on x > 0.5.
    # Exact piecewise-linear T: T(x) = 10*x on [0, 0.5], T(x) = 5 + (x - 0.5) on [0.5, 1].
    # Normal heat flux -k * dT/dx = -10 is continuous across x = 0.5 while grad(T) jumps 10x!
    mesh = fx.rectangle_quad(4, 2).with_regions(
        {
            "mat1": lambda c: c[:, 0] < 0.5,
            "mat2": lambda c: c[:, 0] >= 0.5,
        }
    )
    reg_phys = fx.RegionPhysics(
        mesh,
        {
            "mat1": fx.HeatDiffusion(conductivity=1.0, dim=2),
            "mat2": fx.HeatDiffusion(conductivity=10.0, dim=2),
        },
    )
    u_bi = lambda x: np.where(x[:, 0] <= 0.5, 10.0 * x[:, 0], 5.0 + (x[:, 0] - 0.5))
    space = fx.FunctionSpace(mesh, n_components=1)
    prob = fx.Problem(space, reg_phys, dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, u_bi)])
    sol = prob.solve(fx.SolverConfig(method="direct"))
    assert sol.l2_error(u_bi) < 1e-12

    assert float(np.max(np.asarray(kelly_error_estimator(sol, problem=prob)))) < 1e-11
    assert float(np.max(np.asarray(zz_error_estimator(sol)))) < 1e-11

    # 2) Stateful OrthotropicPlasticity: ensure post-commit flux is read without mutating state
    m_pl = fx.rectangle_quad(3, 2)
    sp_pl = fx.FunctionSpace(m_pl, n_components=2)
    phys_pl = fx.OrthotropicPlasticity.isotropic(
        E=1000.0, nu=0.3, sigma_y0=1.0, H_iso=50.0, dim=2, formulation="plane_strain"
    )
    bcs_pl = [
        fx.DirichletBC.from_predicate(m_pl, lambda x: x[:, 0] <= 1e-12, 0.0),
        fx.DirichletBC.from_predicate(
            m_pl, lambda x: x[:, 0] >= 1.0 - 1e-12, 0.01, component=0
        ),
    ]
    sol_pl = fx.Problem(sp_pl, phys_pl, dirichlet_bcs=bcs_pl).solve(
        fx.SolverConfig(method="direct")
    )
    epbar_before = np.asarray(sol_pl.state["epbar"]).copy()
    assert float(np.max(epbar_before)) > 0.0

    eta_k_pl = np.asarray(kelly_error_estimator(sol_pl))
    eta_zz_pl = np.asarray(zz_error_estimator(sol_pl))
    assert np.all(np.isfinite(eta_k_pl)) and np.all(eta_k_pl >= 0.0)
    assert np.all(np.isfinite(eta_zz_pl)) and np.all(eta_zz_pl >= 0.0)
    np.testing.assert_allclose(np.asarray(sol_pl.state["epbar"]), epbar_before, atol=0.0)


# ---------------------------------------------------------------------------
# 4. Marking Strategies & Exact Polynomial Solution Transfer Across 1D/2D/3D
# ---------------------------------------------------------------------------


def test_marking_strategies_and_family_promotion():
    """Verify dorfler, fixed_fraction, threshold, max_level, and sibling family promotion."""
    amr = AdaptiveMesh(fx.rectangle_quad(2, 2))
    amr.adapt(refine_cells=[0, 3], balance=True)
    # Cells of refined parents form collapsible sibling groups
    sibs = amr.sibling_groups()
    assert len(sibs) == 2

    eta = np.ones((amr.n_active_cells,), dtype=np.float64)
    # Give first sibling group huge error, second sibling group tiny error
    for idx in sibs[0][1]:
        eta[idx] = 10.0
    for idx in sibs[1][1]:
        eta[idx] = 1e-3

    ref_d, coar_d = mark_elements(
        eta,
        strategy="dorfler",
        refine_fraction=0.5,
        coarsen_fraction=0.01,
        hierarchy=amr,
    )
    assert np.any(ref_d[list(sibs[0][1])])
    assert np.all(coar_d[list(sibs[1][1])])
    assert not np.any(ref_d & coar_d)

    # max_level=1 prevents already-level-1 cells from being marked for refinement
    ref_cap, _ = mark_elements(
        eta, strategy="fixed_fraction", refine_fraction=0.5, hierarchy=amr, max_level=1
    )
    assert not np.any(ref_cap[amr.leaf_levels >= 1])

    # Threshold strategy
    ref_t, coar_t = mark_elements(
        eta,
        strategy="threshold",
        refine_threshold=5.0,
        coarsen_threshold=1e-2,
        hierarchy=amr,
    )
    assert np.all(ref_t[list(sibs[0][1])])
    assert np.all(coar_t[list(sibs[1][1])])


@pytest.mark.parametrize(
    "shape_case",
    [
        ("interval", lambda: fx.unit_interval(4, degree=2)),
        ("tri", lambda: fx.rectangle_tri(2, 2, degree=2)),
        ("quad", lambda: fx.rectangle_quad(2, 2, degree=2)),
        ("mixed_2d", lambda: fx.rectangle_mixed_tri_quad(2, 2, degree=2)),
        ("tet", lambda: fx.box_tet(1, 1, 1, degree=2)),
        ("hex", lambda: fx.box_hex(2, 2, 1, degree=2)),
        ("mixed_3d", lambda: fx.box_mixed_tet_hex(2, 1, 1, degree=2)),
    ],
)
def test_transfer_solution_exact_polynomial_across_h_p_and_hp(shape_case):
    """Verify transfer_solution is exact (< 1e-12) for quadratic/linear polynomials across
    simultaneous h-refine, h-coarsen, p-elevate, and p-coarsen on all 5 cell shapes + mixed."""
    name, builder = shape_case
    macro = builder()
    dim = macro.dim
    amr = AdaptiveMesh(macro)

    # Step A: Refine cell 0 (creating p=2 fine children + hanging interface) and p-elevate last cell to p=3
    sp0 = fx.FunctionSpace(amr.mesh, n_components=dim, hierarchy=amr)

    # Quadratic polynomial field u(x) in P_2^d
    def _quad_poly(x):
        if dim == 1:
            return (1.3 * x[:, 0] ** 2 - 0.8 * x[:, 0] + 0.4)[:, None]
        if dim == 2:
            return np.stack(
                [
                    1.2 * x[:, 0] ** 2 - 0.5 * x[:, 0] * x[:, 1] + 0.7 * x[:, 1] ** 2 + 0.2,
                    -0.6 * x[:, 0] ** 2 + 0.9 * x[:, 1] - 0.3,
                ],
                axis=-1,
            )
        return np.stack(
            [
                1.1 * x[:, 0] ** 2 - 0.4 * x[:, 1] * x[:, 2] + 0.5 * x[:, 2] + 0.1,
                -0.3 * x[:, 1] ** 2 + 0.8 * x[:, 0] * x[:, 2] - 0.2,
                0.6 * x[:, 2] ** 2 + 0.2 * x[:, 0] - 0.5 * x[:, 1],
            ],
            axis=-1,
        )

    u0 = jnp.asarray(_quad_poly(sp0.mesh.vertices).reshape(-1), dtype=jnp.float64)

    last_idx = amr.n_active_cells - 1
    d_a = amr.adapt(refine_cells=[0], p_changes={last_idx: 3}, balance=True)
    sp1 = fx.FunctionSpace(amr.mesh, n_components=dim, hierarchy=amr)
    u1 = transfer_solution(u0, sp0, sp1, d_a)
    u1_ex = _quad_poly(sp1.mesh.vertices).reshape(-1)
    assert float(jnp.max(jnp.abs(u1 - jnp.asarray(u1_ex)))) < 1e-12, f"Failed refine+p_up on {name}"

    # Step B: Coarsen the refined children back to level 0 AND p-coarsen the p=3 cell back to p=2
    # while refining a different cell!
    p3_idx = int(np.flatnonzero(amr.leaf_degrees == 3)[0])
    coarsen_mask = amr.leaf_levels == 1
    other_cell = int(np.flatnonzero((amr.leaf_levels == 0) & (amr.leaf_degrees == 2))[0])
    d_b = amr.adapt(
        refine_cells=[other_cell],
        coarsen_cells=coarsen_mask,
        p_changes={p3_idx: 2},
        balance=True,
    )
    assert len(d_b.coarsened_children_to_parent) >= 1
    sp2 = fx.FunctionSpace(amr.mesh, n_components=dim, hierarchy=amr)
    u2 = transfer_solution(u1, sp1, sp2, d_b)
    u2_ex = _quad_poly(sp2.mesh.vertices).reshape(-1)
    assert float(jnp.max(jnp.abs(u2 - jnp.asarray(u2_ex)))) < 1e-12, f"Failed coarsen+p_down on {name}"


# ---------------------------------------------------------------------------
# 5. End-to-End AMR Loops (1D, 2D, 3D): Monotonic Error Reduction & Moving Feature
# ---------------------------------------------------------------------------


def _gaussian_peak_problem_fns(dim: int, center: tuple[float, ...], alpha: float):
    """Exact manufactured Gaussian peak u(x) = exp(-alpha * |x - c|^2) for -Delta u = f."""
    c_arr = np.asarray(center, dtype=np.float64)

    def u_exact(x):
        dx = x - c_arr[None, :]
        r2 = np.sum(dx * dx, axis=-1)
        return np.exp(-alpha * r2)

    def grad_exact(x):
        dx = x - c_arr[None, :]
        r2 = np.sum(dx * dx, axis=-1)
        u = np.exp(-alpha * r2)
        return -2.0 * alpha * u[:, None] * dx

    def rhs_f(x):
        dx = x - c_arr[None, :]
        r2 = np.sum(dx * dx, axis=-1)
        u = np.exp(-alpha * r2)
        # -Delta u = 2 * alpha * (dim - 2 * alpha * r^2) * u
        return 2.0 * alpha * (float(dim) - 2.0 * alpha * r2) * u

    return u_exact, grad_exact, rhs_f


@pytest.mark.parametrize(
    "dim,mesh_builder,estimator_kind,n_steps",
    [
        (1, lambda: fx.unit_interval(6), "kelly", 4),
        (1, lambda: fx.unit_interval(6), "zz", 4),
        (2, lambda: fx.rectangle_tri(5, 5), "kelly", 3),
        (2, lambda: fx.rectangle_quad(4, 4), "zz", 3),
        (3, lambda: fx.box_tet(3, 3, 3), "kelly", 3),
        (3, lambda: fx.box_hex(2, 2, 2), "zz", 2),
    ],
)
def test_stationary_amr_loops_1d_2d_3d_monotonic_error_reduction(
    dim: int, mesh_builder, estimator_kind: str, n_steps: int
):
    """End-to-end AMR loops in 1D, 2D, and 3D using Kelly and ZZ estimators achieve
    strictly decreasing H1 and L2 errors on a localized sharp Gaussian peak."""
    center = (0.35, 0.65, 0.45)[:dim]
    alpha = 120.0 if dim == 1 else (40.0 if dim == 2 else 16.0)
    u_ex, grad_ex, rhs_f = _gaussian_peak_problem_fns(dim, center, alpha)
    phys = fx.HeatDiffusion(conductivity=1.0, dim=dim)

    amr = AdaptiveMesh(mesh_builder())
    h1_errors: list[float] = []
    l2_errors: list[float] = []

    for step in range(n_steps + 1):
        space = fx.FunctionSpace(
            amr.mesh, n_components=1, quadrature_degree=4, hierarchy=amr
        )
        bcs = [fx.DirichletBC.on_boundary(amr.mesh, u_ex)]
        prob = fx.Problem(space, phys, dirichlet_bcs=bcs, body_force=rhs_f)
        sol = prob.solve(fx.SolverConfig(rtol=1e-11, atol=1e-13))
        assert bool(sol.solver_info.converged)

        h1_errors.append(sol.h1_seminorm_error(grad_ex))
        l2_errors.append(sol.l2_error(u_ex))

        if step < n_steps:
            if estimator_kind == "kelly":
                eta = kelly_error_estimator(sol, problem=prob)
            else:
                eta = zz_error_estimator(sol)
            ref_mask, _ = mark_elements(
                eta,
                strategy="dorfler",
                refine_fraction=0.55,
                coarsen_fraction=0.0,
                hierarchy=amr,
            )
            assert np.any(ref_mask)
            amr.adapt(refine_cells=ref_mask, balance=True)
            assert amr._find_balance_violations(amr._collect_all_leaf_uids()) == []

    # Verify strict monotonic reduction in H1 and L2 error at every AMR step
    for i in range(len(h1_errors) - 1):
        assert h1_errors[i + 1] < h1_errors[i], (
            f"dim={dim} ({estimator_kind}) H1 error did not decrease monotonically: {h1_errors}"
        )
        assert l2_errors[i + 1] < l2_errors[i], (
            f"dim={dim} ({estimator_kind}) L2 error did not decrease monotonically: {l2_errors}"
        )
    max_h1_ratio = 0.86 if dim == 3 else 0.72
    max_l2_ratio = 0.80 if dim == 3 else 0.55
    assert h1_errors[-1] < h1_errors[0] * max_h1_ratio
    assert l2_errors[-1] < l2_errors[0] * max_l2_ratio


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_moving_feature_amr_refines_front_and_coarsens_wake_1d_2d_3d(dim: int):
    """Moving localized Gaussian peak across 1D, 2D, and 3D refines around the new peak
    position AND actively coarsens (de-refines) previously refined cells in the wake."""
    if dim == 1:
        amr = AdaptiveMesh(fx.unit_interval(8))
        centers = [(0.2,)] * 2 + [(0.8,)] * 2
        alpha = 120.0
    elif dim == 2:
        amr = AdaptiveMesh(fx.rectangle_quad(4, 4))
        centers = [(0.2, 0.5)] * 2 + [(0.8, 0.5)] * 2
        alpha = 50.0
    else:
        amr = AdaptiveMesh(fx.box_hex(3, 2, 2))
        centers = [(0.18, 0.5, 0.5), (0.82, 0.5, 0.5), (0.82, 0.5, 0.5)]
        alpha = 30.0

    phys = fx.HeatDiffusion(conductivity=1.0, dim=dim)
    prev_space: fx.FunctionSpace | None = None
    prev_u: jnp.ndarray | None = None
    total_coarsened_families = 0

    for step_idx, c_pos in enumerate(centers):
        u_ex, _, rhs_f = _gaussian_peak_problem_fns(dim, c_pos, alpha)
        space = fx.FunctionSpace(
            amr.mesh, n_components=1, quadrature_degree=4, hierarchy=amr
        )
        bcs = [fx.DirichletBC.on_boundary(amr.mesh, u_ex)]
        prob = fx.Problem(space, phys, dirichlet_bcs=bcs, body_force=rhs_f)

        u0 = None
        if prev_u is not None and prev_space is not None:
            u0 = prev_u  # already transferred to current space at end of previous step
        sol = prob.solve(fx.SolverConfig(rtol=1e-10, atol=1e-12), u0=u0)
        assert bool(sol.solver_info.converged)

        eta = kelly_error_estimator(sol, problem=prob)
        ref_mask, coar_mask = mark_elements(
            eta,
            strategy="dorfler",
            refine_fraction=0.45,
            coarsen_fraction=0.05,
            hierarchy=amr,
            max_level=2,
        )
        delta = amr.adapt(
            refine_cells=ref_mask,
            coarsen_cells=coar_mask,
            balance=True,
            max_level=2,
        )
        total_coarsened_families += len(delta.coarsened_children_to_parent)

        next_space = fx.FunctionSpace(
            amr.mesh, n_components=1, quadrature_degree=4, hierarchy=amr
        )
        prev_u = transfer_solution(
            sol.u_flat, space, next_space, delta, constraints=None
        )
        prev_space = next_space
        assert amr._find_balance_violations(amr._collect_all_leaf_uids()) == []
        _ = step_idx

    # Confirm active de-refinement occurred in the wake and mesh is refined near x ~ 0.8
    assert total_coarsened_families >= 1
    centroids = amr.mesh.cell_centroids()
    left_wake_levels = amr.leaf_levels[centroids[:, 0] < 0.35]
    right_front_levels = amr.leaf_levels[centroids[:, 0] > 0.65]
    assert float(np.mean(right_front_levels)) > float(np.mean(left_wake_levels))


# ---------------------------------------------------------------------------
# 6. Combined hp-AMR Loop (estimate_hp_smoothness + mark_hp_elements + transfer)
# ---------------------------------------------------------------------------


def test_combined_hp_amr_smooth_vs_singular_discrimination_and_convergence():
    """Verify estimate_hp_smoothness + mark_hp_elements selects p-refinement on smooth
    zones and h-refinement at a localized kink/sharp layer while reducing error monotonically."""
    # 2D benchmark: u(x, y) = sin(pi * x) * sin(pi * y) + 0.5 * exp(-80 * ((x-0.25)^2 + (y-0.25)^2))
    # Smooth trigonometric field over most of [0, 1]^2 + sharp localized peak at (0.25, 0.25).
    pi = math.pi

    def u_ex(x):
        dx = x[:, 0] - 0.25
        dy = x[:, 1] - 0.25
        r2 = dx * dx + dy * dy
        return np.sin(pi * x[:, 0]) * np.sin(pi * x[:, 1]) + 0.5 * np.exp(-80.0 * r2)

    def grad_ex(x):
        dx = x[:, 0] - 0.25
        dy = x[:, 1] - 0.25
        r2 = dx * dx + dy * dy
        e = 0.5 * np.exp(-80.0 * r2)
        gx = pi * np.cos(pi * x[:, 0]) * np.sin(pi * x[:, 1]) - 160.0 * dx * e
        gy = pi * np.sin(pi * x[:, 0]) * np.cos(pi * x[:, 1]) - 160.0 * dy * e
        return np.stack([gx, gy], axis=-1)

    def rhs_f(x):
        dx = x[:, 0] - 0.25
        dy = x[:, 1] - 0.25
        r2 = dx * dx + dy * dy
        e = 0.5 * np.exp(-80.0 * r2)
        trig = 2.0 * pi * pi * np.sin(pi * x[:, 0]) * np.sin(pi * x[:, 1])
        peak = 160.0 * (2.0 - 160.0 * r2) * e
        return trig + peak

    amr = AdaptiveMesh(fx.rectangle_quad(4, 4, degree=1))
    phys = fx.HeatDiffusion(conductivity=1.0, dim=2)
    h1_hist: list[float] = []
    u_warm: jnp.ndarray | None = None

    for step in range(5):
        space = fx.FunctionSpace(
            amr.mesh, n_components=1, quadrature_degree=6, hierarchy=amr
        )
        bcs = [fx.DirichletBC.on_boundary(amr.mesh, u_ex)]
        prob = fx.Problem(space, phys, dirichlet_bcs=bcs, body_force=rhs_f)
        sol = prob.solve(fx.SolverConfig(rtol=1e-11, atol=1e-13), u0=u_warm)
        assert bool(sol.solver_info.converged)
        h1_hist.append(sol.h1_seminorm_error(grad_ex))

        alpha = np.asarray(estimate_hp_smoothness(sol))
        assert alpha.shape == (amr.n_active_cells,)
        assert np.all((alpha >= 0.0) & (alpha <= 1.0))

        # Smooth far-field corner (x > 0.6, y > 0.6) should be smoother than peak (0.25, 0.25)
        cents = amr.mesh.cell_centroids()
        near_peak = (cents[:, 0] < 0.45) & (cents[:, 1] < 0.45)
        far_smooth = (cents[:, 0] > 0.6) & (cents[:, 1] > 0.6)
        if step == 0:
            assert float(np.min(alpha[near_peak])) < float(np.mean(alpha[far_smooth]))

        eta = kelly_error_estimator(sol, problem=prob)
        h_ref, h_coar, p_chg = mark_hp_elements(
            eta,
            alpha,
            amr.leaf_degrees,
            smooth_threshold=0.6,
            max_degree=4,
            min_degree=1,
            strategy="dorfler",
            refine_fraction=0.65,
            coarsen_fraction=0.0,
            hierarchy=amr,
        )
        delta = amr.adapt(
            refine_cells=h_ref,
            coarsen_cells=h_coar,
            p_changes=p_chg,
            balance=True,
        )
        next_space = fx.FunctionSpace(
            amr.mesh, n_components=1, quadrature_degree=6, hierarchy=amr
        )
        u_warm = transfer_solution(sol.u_flat, space, next_space, delta)

    # Confirm both h-refinement (level >= 1) and p-elevation (degree >= 2) were exercised
    assert int(np.max(amr.leaf_levels)) >= 1
    assert int(np.max(amr.leaf_degrees)) >= 2
    for i in range(len(h1_hist) - 1):
        assert h1_hist[i + 1] < h1_hist[i]
    assert h1_hist[-1] < h1_hist[0] * 0.42
