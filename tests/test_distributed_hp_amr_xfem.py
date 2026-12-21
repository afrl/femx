"""Multi-rank SPMD tests for distributed hp-refinement, hanging nodes, AMR, XFEM, and incremental reuse."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
from femx import (
    AdaptiveMesh,
    BimaterialPhysics,
    CustomEnrichment,
    DirichletBC,
    FunctionSpace,
    HeatDiffusion,
    HeavisideEnrichment,
    HyperplaneLevelSet,
    IncrementalProblem,
    InterfaceJumpContribution,
    LinearElasticity,
    NeumannBC,
    NitscheInterfaceContribution,
    Problem,
    RegionPhysics,
    RidgeEnrichment,
    SolverConfig,
    SphereLevelSet,
    XFEMProblem,
    XFEMSpace,
    box_hex,
    box_tet,
    estimate_hp_smoothness,
    kelly_error_estimator,
    mark_elements,
    mark_hp_elements,
    rectangle_quad,
    rectangle_tri,
    transfer_solution,
    unit_interval,
    zz_error_estimator,
)
from femx.distributed import (
    DistributedAdaptiveProblem,
    DistributedFunctionSpace,
    DistributedIncrementalProblem,
    DistributedProblem,
    DistributedSolverConfig,
    DistributedXFEMProblem,
    DistributedXFEMSpace,
    decompose_mesh,
    distributed_estimate_hp_smoothness,
    distributed_kelly_error_estimator,
    distributed_zz_error_estimator,
    exterior_boundary_facet_blocks,
    mark_elements_distributed,
    mark_hp_elements_distributed,
    subdomains_from_cell_partition,
    transfer_distributed_solution,
)
from jetsci.distributed import Communicator, InProcessCommGroup, create_mock_petsc_world


# ---------------------------------------------------------------------------
# Helpers & Architecture / Export Verification
# ---------------------------------------------------------------------------


def _run_spmd(
    n_ranks: int,
    fn: Any,
    *,
    with_petsc: bool = False,
) -> list[Any]:
    group = InProcessCommGroup(size=n_ranks, cuda_aware=True, timeout=45.0)
    petsc_mods = create_mock_petsc_world(group) if with_petsc else None
    if with_petsc:
        return group.run_spmd(lambda comm: fn(comm, petsc_mods[comm.rank]))  # type: ignore[index]
    return group.run_spmd(fn)


def _assert_both_modes_and_backends_match(
    prob_ref: Problem,
    *,
    n_ranks: int = 3,
    cell_owner: np.ndarray | None = None,
    space_kwargs: dict[str, Any] | None = None,
    user_constraints: tuple[Any, ...] = (),
    preconditioner: str = "auto",
    test_petsc: bool = True,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> fx.Solution:
    sol_ref = prob_ref.solve(
        SolverConfig(method="gmres", preconditioner="jacobi", rtol=1e-12, atol=1e-14)
    )
    u_ref = np.asarray(sol_ref.u_flat)
    mesh = prob_ref.space.mesh
    if cell_owner is not None:
        subs = subdomains_from_cell_partition(
            mesh, cell_owner, n_parts=n_ranks, contributions=prob_ref.contributions
        )
        dd: Any = subs
    else:
        dd = decompose_mesh(mesh, n_ranks, method="graph", contributions=prob_ref.contributions)
        subs = dd.subdomains

    def _worker(comm: Communicator, petsc_mod: Any = None):
        r = comm.rank
        dp_prob = DistributedProblem.from_problem(prob_ref, comm=comm, decomposition=dd)
        dp_sub = DistributedProblem.from_subdomain(
            subs[r],
            prob_ref.physics,
            comm=comm,
            n_components=prob_ref.space.n_components,
            dirichlet_bcs=prob_ref.dirichlet_bcs,
            neumann_bcs=prob_ref.neumann_bcs,
            body_force=prob_ref.body_force,
            constraints=user_constraints,
            contributions=prob_ref.contributions,
            bcs_are_global=True,
            constraints_are_global=True,
            contributions_are_global=True,
            space_kwargs=space_kwargs,
        )
        jax_cfg = DistributedSolverConfig(
            backend="jax", method="auto", preconditioner=preconditioner, rtol=1e-11, atol=1e-13
        )
        s_prob_jax = dp_prob.solve(jax_cfg)
        s_sub_jax = dp_sub.solve(jax_cfg)
        out = [np.asarray(s_prob_jax.gather_u_flat()), np.asarray(s_sub_jax.gather_u_flat())]
        if test_petsc and petsc_mod is not None:
            petsc_cfg = DistributedSolverConfig(
                backend="petsc",
                method="gmres",
                preconditioner="jacobi",
                rtol=1e-11,
                atol=1e-13,
                petsc_module=petsc_mod,
            )
            s_prob_p = dp_prob.solve(petsc_cfg)
            s_sub_p = dp_sub.solve(petsc_cfg)
            out.extend([np.asarray(s_prob_p.gather_u_flat()), np.asarray(s_sub_p.gather_u_flat())])
        return out

    res = _run_spmd(n_ranks, _worker, with_petsc=test_petsc)
    for r_vecs in res:
        for vec in r_vecs:
            np.testing.assert_allclose(vec, u_ref, rtol=rtol, atol=atol)
    return sol_ref


def test_distributed_modules_physics_agnostic_and_exports():
    """Verify src/femx/distributed/*.py contain zero concrete physics references and exports work."""
    dist_dir = Path(fx.__file__).resolve().parent / "distributed"
    forbidden = {"LinearElasticity", "HeatDiffusion", "Hyperelasticity", "elasticity", "heat"}
    violations: list[str] = []
    for path in sorted(dist_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in forbidden:
                violations.append(f"{path.name}:{node.lineno} Name {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in forbidden:
                violations.append(f"{path.name}:{node.lineno} Attr {node.attr}")
    assert not violations, f"Concrete physics references in distributed/: {violations}"

    for sym in (
        "amr",
        "xfem",
        "build_hp_constraints",
        "ReuseStats",
        "IncrementalProblem",
        "AdaptiveMesh",
        "XFEMSpace",
        "XFEMProblem",
        "DistributedXFEMSpace",
        "DistributedXFEMProblem",
        "DistributedAdaptiveProblem",
        "DistributedIncrementalProblem",
        "distributed_kelly_error_estimator",
        "distributed_zz_error_estimator",
        "distributed_estimate_hp_smoothness",
        "mark_elements_distributed",
        "mark_hp_elements_distributed",
        "transfer_distributed_solution",
    ):
        assert sym in fx.__all__ and getattr(fx, sym) is not None


# ---------------------------------------------------------------------------
# 1. Higher-Order p >= 3, Mixed-p, & Combined hp-Refinement (1D, 2D, 3D)
# ---------------------------------------------------------------------------


def test_distributed_higher_order_and_mixed_p_1d_2d_3d():
    """Verify p >= 3, mixed-p, and combined hp-refinement across 1D, 2D, and 3D (jax & petsc)."""
    # 1D: quartic p=4 & mixed p=(2, 4) across 3 ranks
    m1_p4 = unit_interval(6, degree=4)
    u_ex_1d = lambda x: x[:, 0] ** 4 - 0.5 * x[:, 0] ** 3 + 0.25 * x[:, 0]
    f_1d = lambda x: -(12.0 * x[:, 0] ** 2 - 3.0 * x[:, 0])
    p1_ref = Problem(
        FunctionSpace(m1_p4, n_components=1),
        HeatDiffusion(conductivity=1.0, dim=1),
        dirichlet_bcs=[DirichletBC.on_boundary(m1_p4, u_ex_1d)],
        body_force=f_1d,
    )
    sol_1d = _assert_both_modes_and_backends_match(p1_ref, n_ranks=3, test_petsc=True)
    assert sol_1d.l2_error(u_ex_1d) < 1e-11

    hier_1d = AdaptiveMesh(unit_interval(6, degree=2))
    hier_1d.adapt(p_changes={0: 4, 2: 3, 5: 4})
    m1_mix = hier_1d.mesh
    p1_mix = Problem(
        FunctionSpace(m1_mix, n_components=1, hierarchy=hier_1d),
        HeatDiffusion(conductivity=1.5, dim=1),
        dirichlet_bcs=[DirichletBC.on_boundary(m1_mix, lambda x: np.sin(math.pi * x[:, 0]))],
        body_force=lambda x: np.ones(x.shape[0]),
    )
    _assert_both_modes_and_backends_match(p1_mix, n_ranks=3, test_petsc=True)

    # 2D: cubic p=3 TRI (vector LinearElasticity) & mixed-p=(1, 2, 3) QUAD across 3 ranks
    m2_tri_p3 = rectangle_tri(3, 3, degree=3)
    p2_tri = Problem(
        FunctionSpace(m2_tri_p3, n_components=2),
        LinearElasticity(E=120.0, nu=0.28, dim=2, formulation="plane_strain"),
        dirichlet_bcs=[
            DirichletBC.from_predicate(m2_tri_p3, lambda x: x[:, 0] <= 1e-12, 0.0),
        ],
        neumann_bcs=[
            NeumannBC.on_boundary(
                m2_tri_p3, lambda x: x[:, 0] >= 1.0 - 1e-12, np.array([2.5, -0.8])
            )
        ],
    )
    _assert_both_modes_and_backends_match(p2_tri, n_ranks=3, test_petsc=True)

    hier_2d = AdaptiveMesh(rectangle_quad(4, 3, degree=1))
    hier_2d.adapt(refine_cells=[0, 5], p_changes={1: 3, 2: 2, 6: 3, 10: 2})
    m2_hp = hier_2d.mesh
    owner_2d = np.array([i % 3 for i in range(m2_hp.n_cells)], dtype=np.int32)
    p2_hp = Problem(
        FunctionSpace(m2_hp, n_components=1, hierarchy=hier_2d),
        HeatDiffusion(conductivity=2.0, dim=2),
        dirichlet_bcs=[DirichletBC.on_boundary(m2_hp, lambda x: x[:, 0] ** 2 + x[:, 1] ** 2)],
        body_force=-8.0,
    )
    _assert_both_modes_and_backends_match(
        p2_hp,
        n_ranks=3,
        cell_owner=owner_2d,
        space_kwargs={"hierarchy": hier_2d},
        test_petsc=True,
    )

    # 3D: cubic p=3 TET & mixed-p=(1, 2, 3) HEX across 3 ranks
    m3_tet_p3 = box_tet(2, 2, 1, degree=3)
    u_ex_3d = lambda x: x[:, 0] ** 3 + 0.5 * x[:, 1] ** 2 * x[:, 2] - 0.25 * x[:, 2] ** 3
    f_3d = lambda x: -(6.0 * x[:, 0] + x[:, 2] - 1.5 * x[:, 2])
    p3_tet = Problem(
        FunctionSpace(m3_tet_p3, n_components=1),
        HeatDiffusion(conductivity=1.0, dim=3),
        dirichlet_bcs=[DirichletBC.on_boundary(m3_tet_p3, u_ex_3d)],
        body_force=f_3d,
    )
    sol_3d = _assert_both_modes_and_backends_match(p3_tet, n_ranks=3, test_petsc=True)
    assert sol_3d.l2_error(u_ex_3d) < 1e-10

    hier_3d = AdaptiveMesh(box_hex(2, 2, 2, degree=1))
    hier_3d.adapt(p_changes={0: 3, 1: 2, 6: 3, 7: 2})
    m3_mix = hier_3d.mesh
    owner_3d = np.array([i % 3 for i in range(m3_mix.n_cells)], dtype=np.int32)
    p3_mix = Problem(
        FunctionSpace(m3_mix, n_components=1, hierarchy=hier_3d),
        HeatDiffusion(conductivity=1.3, dim=3),
        dirichlet_bcs=[DirichletBC.on_boundary(m3_mix, lambda x: x[:, 0] + 2.0 * x[:, 1] * x[:, 2])],
        body_force=1.0,
    )
    _assert_both_modes_and_backends_match(
        p3_mix,
        n_ranks=3,
        cell_owner=owner_3d,
        space_kwargs={"hierarchy": hier_3d},
        test_petsc=True,
    )


# ---------------------------------------------------------------------------
# 2. Non-Conforming Hanging Nodes, Edges, & Faces Straddling Rank Boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape_kind", ["quad_2d", "tri_2d", "hex_3d", "tet_3d"])
def test_hanging_interfaces_straddling_rank_partition_boundaries(shape_kind: str):
    """Force coarse parent cells onto rank 0 and refined child sub-cells onto ranks 1 & 2."""
    if shape_kind == "quad_2d":
        hier = AdaptiveMesh(rectangle_quad(3, 2, degree=2))
        delta = hier.adapt(refine_cells=[0])
        dim, u_comp = 2, 2
        phys: Any = LinearElasticity(E=90.0, nu=0.3, dim=2, formulation="plane_stress")
        dir_val: Any = lambda x: np.stack([0.04 * x[:, 0] + 0.01 * x[:, 1], -0.02 * x[:, 1]], axis=-1)
    elif shape_kind == "tri_2d":
        hier = AdaptiveMesh(rectangle_tri(2, 2, degree=2))
        delta = hier.adapt(refine_cells=[0, 1])
        dim, u_comp = 2, 1
        phys = HeatDiffusion(conductivity=2.2, dim=2)
        dir_val = lambda x: x[:, 0] ** 2 - x[:, 1] ** 2 + 0.5 * x[:, 0] * x[:, 1]
    elif shape_kind == "hex_3d":
        hier = AdaptiveMesh(box_hex(2, 2, 1, degree=1))
        delta = hier.adapt(refine_cells=[0])
        dim, u_comp = 3, 1
        phys = HeatDiffusion(conductivity=1.7, dim=3)
        dir_val = lambda x: 2.0 * x[:, 0] - x[:, 1] + 0.5 * x[:, 2]
    else:
        hier = AdaptiveMesh(box_tet(2, 1, 1, degree=1))
        delta = hier.adapt(refine_cells=[0])
        dim, u_comp = 3, 1
        phys = HeatDiffusion(conductivity=1.4, dim=3)
        dir_val = lambda x: x[:, 0] + 1.5 * x[:, 1] - 0.7 * x[:, 2]

    mesh = delta.mesh
    # Place refined children on ranks 1 & 2, and unrefined coarse neighbors on rank 0!
    child_set: set[int] = set()
    for ch_list in delta.refined_parent_to_children.values():
        child_set.update(int(c) for c in ch_list)
    cell_owner = np.zeros((mesh.n_cells,), dtype=np.int32)
    for idx_k, c_idx in enumerate(sorted(child_set)):
        cell_owner[c_idx] = 1 + (idx_k % 2)

    bcs = [DirichletBC.on_boundary(mesh, dir_val)]
    prob_ref = Problem(
        FunctionSpace(mesh, n_components=u_comp, hierarchy=hier),
        phys,
        dirichlet_bcs=bcs,
        body_force=None if dim == 3 else (None if u_comp == 2 else 0.0),
    )
    assert len(prob_ref.space.hanging_constraints) > 0

    # Verify exterior_boundary_facet_blocks cancels inter-rank non-conforming cut facets!
    subs_ext = subdomains_from_cell_partition(mesh, cell_owner, n_parts=3)
    ref_bnd_count = sum(int(fb.n_facets) for fb in mesh.boundary_facet_blocks())

    def _chk_ext(comm: Communicator):
        fbs = exterior_boundary_facet_blocks(subs_ext[comm.rank], comm)
        return sum(int(fb.n_facets) for fb in fbs)

    ext_counts = _run_spmd(3, _chk_ext)
    assert sum(ext_counts) == ref_bnd_count

    # Verify both from_problem AND from_subdomain (with user_constraints=()) + jax & petsc!
    sol_ref = _assert_both_modes_and_backends_match(
        prob_ref,
        n_ranks=3,
        cell_owner=cell_owner,
        space_kwargs={"hierarchy": hier},
        user_constraints=(),
        test_petsc=True,
    )
    # Linear/quadratic harmonic Dirichlet data must be reproduced to solver tolerance!
    if u_comp == 1:
        assert sol_ref.l2_error(dir_val) < 1e-10


# ---------------------------------------------------------------------------
# 3. Distributed AMR, Kelly & ZZ Estimators, Marking, & Solution Transfer
# ---------------------------------------------------------------------------


def test_distributed_estimators_exact_parity_across_hanging_cuts():
    """Verify distributed Kelly, ZZ, and hp-smoothness match single-process across hanging cuts."""
    hier = AdaptiveMesh(rectangle_quad(4, 3, degree=2))
    delta = hier.adapt(refine_cells=[0, 5], p_changes={2: 3, 7: 1})
    mesh = delta.mesh
    child_set: set[int] = set()
    for ch in delta.refined_parent_to_children.values():
        child_set.update(int(c) for c in ch)
    cell_owner = np.array(
        [1 + (i % 2) if i in child_set else 0 for i in range(mesh.n_cells)],
        dtype=np.int32,
    )

    phys = HeatDiffusion(conductivity=1.5, dim=2)
    bcs = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, 0.0)]
    nbcs = [NeumannBC.on_boundary(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, 2.0)]
    bf = lambda x: np.sin(math.pi * x[:, 0]) * np.cos(math.pi * x[:, 1])

    prob_ref = Problem(
        FunctionSpace(mesh, n_components=1, hierarchy=hier),
        phys,
        dirichlet_bcs=bcs,
        neumann_bcs=nbcs,
        body_force=bf,
    )
    sol_ref = prob_ref.solve(SolverConfig(method="direct"))
    eta_kelly_ref = np.asarray(kelly_error_estimator(sol_ref, problem=prob_ref))
    eta_zz_ref = np.asarray(zz_error_estimator(sol_ref))
    alpha_ref = np.asarray(estimate_hp_smoothness(sol_ref))
    ref_m_ref, coar_m_ref = mark_elements(eta_kelly_ref, hierarchy=hier, refine_fraction=0.35, coarsen_fraction=0.1)
    hp_r_ref, hp_c_ref, hp_p_ref = mark_hp_elements(
        eta_kelly_ref, alpha_ref, hier.leaf_degrees, hierarchy=hier, refine_fraction=0.35
    )

    dd = subdomains_from_cell_partition(mesh, cell_owner, n_parts=3)

    def _worker(comm: Communicator):
        dp = DistributedProblem.from_problem(prob_ref, comm=comm, decomposition=dd)
        sol_d = dp.solve(DistributedSolverConfig(rtol=1e-12, atol=1e-14))
        ek_loc = distributed_kelly_error_estimator(sol_d, problem=dp)
        ek_glob = np.asarray(distributed_kelly_error_estimator(sol_d, problem=dp, return_global=True))
        ez_glob = np.asarray(distributed_zz_error_estimator(sol_d, return_global=True))
        al_loc = distributed_estimate_hp_smoothness(sol_d)
        al_glob = np.asarray(distributed_estimate_hp_smoothness(sol_d, return_global=True))
        rm_d, cm_d = mark_elements_distributed(
            ek_loc, dp.space, hierarchy=hier, refine_fraction=0.35, coarsen_fraction=0.1
        )
        hpr_d, hpc_d, hpp_d = mark_hp_elements_distributed(
            ek_loc, al_loc, hier.leaf_degrees, dp.space, hierarchy=hier, refine_fraction=0.35
        )
        return ek_glob, ez_glob, al_glob, rm_d, cm_d, hpr_d, hpc_d, hpp_d

    outs = _run_spmd(3, _worker)
    for ek_g, ez_g, al_g, rm_d, cm_d, hpr_d, hpc_d, hpp_d in outs:
        np.testing.assert_allclose(ek_g, eta_kelly_ref, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(ez_g, eta_zz_ref, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(al_g, alpha_ref, rtol=1e-7, atol=1e-9)
        assert np.array_equal(rm_d, ref_m_ref) and np.array_equal(cm_d, coar_m_ref)
        assert np.array_equal(hpr_d, hp_r_ref) and np.array_equal(hpc_d, hp_c_ref) and hpp_d == hp_p_ref


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_end_to_end_distributed_amr_refine_coarsen_and_transfer(dim: int):
    """Run full distributed AMR cycles (refine + coarsen + transfer) in 1D, 2D, and 3D."""
    if dim == 1:
        base_m = unit_interval(6, degree=1)
        u_ex = lambda x: np.sin(math.pi * x[:, 0]) + 0.3 * x[:, 0] ** 2
        bf = lambda x: (math.pi ** 2) * np.sin(math.pi * x[:, 0]) - 0.6
    elif dim == 2:
        base_m = rectangle_quad(3, 3, degree=1)
        u_ex = (
            lambda x: np.sin(math.pi * x[:, 0]) * np.sin(math.pi * x[:, 1])
            + 0.35 * x[:, 0] ** 3
            + 0.17 * x[:, 1] ** 3
            + 0.07 * x[:, 1]
        )
        bf = (
            lambda x: 2.0 * (math.pi ** 2) * np.sin(math.pi * x[:, 0]) * np.sin(math.pi * x[:, 1])
            - 2.10 * x[:, 0]
            - 1.02 * x[:, 1]
        )
    else:
        base_m = box_hex(2, 2, 2, degree=1)
        u_ex = (
            lambda x: np.sin(math.pi * x[:, 0]) * np.sin(math.pi * x[:, 1]) * np.sin(math.pi * x[:, 2])
            + 0.45 * x[:, 0] ** 3
            + 0.27 * x[:, 1] ** 3
            + 0.13 * x[:, 2] ** 3
        )
        bf = (
            lambda x: 3.0 * (math.pi ** 2) * np.sin(math.pi * x[:, 0]) * np.sin(math.pi * x[:, 1]) * np.sin(math.pi * x[:, 2])
            - 2.70 * x[:, 0]
            - 1.62 * x[:, 1]
            - 0.78 * x[:, 2]
        )

    phys = HeatDiffusion(conductivity=1.0, dim=dim)
    bcs0 = [DirichletBC.on_boundary(base_m, u_ex)]

    # Single-process reference AMR trajectory: step 0 -> refine -> coarsen+hp
    hier_ref = AdaptiveMesh(base_m)
    sp0_ref = FunctionSpace(hier_ref.mesh, n_components=1, hierarchy=hier_ref)
    p0_ref = Problem(sp0_ref, phys, dirichlet_bcs=bcs0, body_force=bf)
    sol0_ref = p0_ref.solve(SolverConfig(method="direct"))
    eta0_ref = kelly_error_estimator(sol0_ref, problem=p0_ref)
    rm0, _ = mark_elements(eta0_ref, hierarchy=hier_ref, refine_fraction=0.4, coarsen_fraction=0.0)

    d1_ref = hier_ref.adapt(refine_cells=rm0)
    sp1_ref = FunctionSpace(d1_ref.mesh, n_components=1, hierarchy=hier_ref)
    u_tr1_ref = np.asarray(transfer_solution(sol0_ref.u_flat, sp0_ref, sp1_ref, d1_ref))
    bcs1 = [DirichletBC.on_boundary(d1_ref.mesh, u_ex)]
    p1_ref = Problem(sp1_ref, phys, dirichlet_bcs=bcs1, body_force=bf)
    sol1_ref = p1_ref.solve(SolverConfig(method="direct"))

    # Coarsen first sibling family & elevate p on cell 0
    sibs = hier_ref.sibling_groups()
    coar_cells = list(sibs[0][1]) if sibs else []
    p_chg = {0: 2} if 0 not in coar_cells else {}
    d2_ref = hier_ref.adapt(coarsen_cells=coar_cells, p_changes=p_chg)
    sp2_ref = FunctionSpace(d2_ref.mesh, n_components=1, hierarchy=hier_ref)
    u_tr2_ref = np.asarray(transfer_solution(sol1_ref.u_flat, sp1_ref, sp2_ref, d2_ref))
    bcs2 = [DirichletBC.on_boundary(d2_ref.mesh, u_ex)]
    sol2_ref = Problem(sp2_ref, phys, dirichlet_bcs=bcs2, body_force=bf).solve(SolverConfig(method="direct"))

    def _worker(comm: Communicator, petsc_mod: Any):
        hier_d = AdaptiveMesh(base_m)
        dap = DistributedAdaptiveProblem(
            hier_d, phys, comm=comm, dirichlet_bcs=bcs0, body_force=bf
        )
        cfg_j = DistributedSolverConfig(backend="jax", rtol=1e-11, atol=1e-13)
        cfg_p = DistributedSolverConfig(
            backend="petsc", method="gmres", preconditioner="jacobi", rtol=1e-11, atol=1e-13, petsc_module=petsc_mod
        )
        s0 = dap.solve(cfg_j)
        ek0 = distributed_kelly_error_estimator(s0, problem=dap.problem)
        rm_d, _ = mark_elements_distributed(
            ek0, dap.space, hierarchy=hier_d, refine_fraction=0.4, coarsen_fraction=0.0
        )
        _, u_tr1_own = dap.adapt(refine_cells=rm_d, solution=s0, repartition=False)
        assert u_tr1_own is not None
        u_tr1_g = np.asarray(dap.space.gather_to_global(u_tr1_own))
        s1 = dap.solve(cfg_p, u0=u_tr1_own)
        err0 = float(s0.l2_error(u_ex))
        err1 = float(s1.l2_error(u_ex))

        sibs_d = hier_d.sibling_groups()
        cc_d = list(sibs_d[0][1]) if sibs_d else []
        pc_d = {0: 2} if 0 not in cc_d else {}
        _, u_tr2_own = dap.adapt(coarsen_cells=cc_d, p_changes=pc_d, solution=s1, repartition=True)
        assert u_tr2_own is not None
        u_tr2_g = np.asarray(dap.space.gather_to_global(u_tr2_own))
        s2 = dap.solve(cfg_j, u0=u_tr2_own)
        return (
            err0,
            err1,
            u_tr1_g,
            np.asarray(s1.gather_u_flat()),
            u_tr2_g,
            np.asarray(s2.gather_u_flat()),
        )

    res = _run_spmd(2 if dim == 1 else 3, _worker, with_petsc=True)
    for err0, err1, u_tr1_g, u1_g, u_tr2_g, u2_g in res:
        assert err1 < err0
        np.testing.assert_allclose(u1_g, np.asarray(sol1_ref.u_flat), rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(u2_g, np.asarray(sol2_ref.u_flat), rtol=1e-8, atol=1e-10)
        # Note: dap.adapt projects onto Dirichlet BCs when constraint_plan is None; check interior/free DOFs
        free1 = np.setdiff1d(np.arange(sp1_ref.n_dofs), p1_ref._dirichlet.dep_dofs)
        np.testing.assert_allclose(u_tr1_g[free1], u_tr1_ref[free1], rtol=1e-10, atol=1e-12)
        assert u_tr2_g.shape == u_tr2_ref.shape


# ---------------------------------------------------------------------------
# 4. Distributed XFEM (1D, 2D, 3D: Heaviside, Ridge+Bimaterial, Nitsche, Jump, Custom)
# ---------------------------------------------------------------------------


def test_distributed_xfem_bimaterial_ridge_1d_2d_3d():
    """Verify distributed RidgeEnrichment + BimaterialPhysics across partition cuts in 1D, 2D, 3D."""
    for dim in (1, 2, 3):
        if dim == 1:
            mesh = unit_interval(7, degree=1)
            ls = HyperplaneLevelSet(0.43, 1.0)
            k_neg, k_pos = 1.0, 5.0
            u_ex = lambda x: np.where(x[:, 0] < 0.43, k_pos * (x[:, 0] - 0.43) + 1.0, k_neg * (x[:, 0] - 0.43) + 1.0)
        elif dim == 2:
            mesh = rectangle_quad(4, 4, degree=1)
            ls = HyperplaneLevelSet([0.37, 0.5], [1.0, 0.10])
            k_neg, k_pos = 1.5, 6.0
            phi_fn = lambda x: np.asarray(ls.evaluate_host(x))
            u_ex = lambda x: np.where(phi_fn(x) < 0.0, k_pos * phi_fn(x) + 2.0, k_neg * phi_fn(x) + 2.0)
        else:
            mesh = box_hex(3, 2, 2, degree=1)
            ls = HyperplaneLevelSet([0.50, 0.5, 0.5], [1.0, 0.08, -0.06])
            k_neg, k_pos = 2.0, 8.0
            phi_fn = lambda x: np.asarray(ls.evaluate_host(x))
            u_ex = lambda x: np.where(phi_fn(x) < 0.0, k_pos * phi_fn(x) + 1.5, k_neg * phi_fn(x) + 1.5)

        bimat = BimaterialPhysics(
            HeatDiffusion(conductivity=k_neg, dim=dim),
            HeatDiffusion(conductivity=k_pos, dim=dim),
            ls,
        )
        enr = RidgeEnrichment(ls, mode="moes")
        xsp_ref = XFEMSpace(mesh, n_components=1, enrichments=enr)
        assert xsp_ref.n_enr_dofs > 0
        bcs = [DirichletBC.on_boundary(mesh, u_ex)]
        prob_ref = XFEMProblem(xsp_ref, bimat, dirichlet_bcs=bcs)
        sol_ref = prob_ref.solve(SolverConfig(method="direct"))
        assert sol_ref.l2_error(u_ex) < 1e-10

        # Partition so cut elements and shared enriched vertices straddle rank boundaries!
        n_ranks = 2 if dim == 1 else 3
        owner = np.array([i % n_ranks for i in range(mesh.n_cells)], dtype=np.int32)
        subs = subdomains_from_cell_partition(mesh, owner, n_parts=n_ranks)

        def _worker(comm: Communicator, petsc_mod: Any):
            r = comm.rank
            dp_from_prob = DistributedProblem.from_problem(prob_ref, comm=comm, decomposition=subs)
            dxsp = DistributedXFEMSpace(
                subs[r], comm, n_components=1, enrichments=RidgeEnrichment(ls, mode="moes")
            )
            dp_from_sub = DistributedXFEMProblem(
                dxsp, bimat, dirichlet_bcs=bcs, bcs_are_global=True
            )
            cfg_j = DistributedSolverConfig(backend="jax", preconditioner="additive_schwarz", rtol=1e-12, atol=1e-14)
            cfg_p = DistributedSolverConfig(
                backend="petsc", method="gmres", preconditioner="jacobi", rtol=1e-13, atol=1e-15, petsc_module=petsc_mod
            )
            s_prob = dp_from_prob.solve(cfg_j)
            s_sub_j = dp_from_sub.solve(cfg_j)
            s_sub_p = dp_from_sub.solve(cfg_p)
            g_sol = s_sub_j.to_global_solution()
            return (
                np.asarray(s_prob.gather_u_flat()),
                np.asarray(s_sub_j.gather_u_flat()),
                np.asarray(s_sub_p.gather_u_flat()),
                float(s_sub_j.l2_error(u_ex)),
                float(g_sol.l2_error(u_ex)),
            )

        outs = _run_spmd(n_ranks, _worker, with_petsc=True)
        for u_p, u_sj, u_sp, err_d, err_g in outs:
            np.testing.assert_allclose(u_p, np.asarray(sol_ref.u_flat), rtol=1e-8, atol=1e-10)
            np.testing.assert_allclose(u_sj, np.asarray(sol_ref.u_flat), rtol=1e-8, atol=1e-10)
            np.testing.assert_allclose(u_sp, np.asarray(sol_ref.u_flat), rtol=1e-8, atol=1e-10)
            assert err_d < 1e-9 and err_g < 1e-9


def test_distributed_xfem_heaviside_jump_nitsche_custom_and_hanging():
    """Verify Heaviside + InterfaceJump, NitscheInterface, CustomEnrichment, & XFEM+hanging."""
    # (A) 2D HeavisideEnrichment + InterfaceJumpContribution + cut-boundary Dirichlet & Neumann BCs
    mesh = rectangle_quad(5, 4, degree=1)
    ls = HyperplaneLevelSet([0.50, 0.5], [1.0, 0.12])
    phys = HeatDiffusion(conductivity=2.0, dim=2)
    enr_h = HeavisideEnrichment(ls)
    xsp_h = XFEMSpace(mesh, n_components=1, enrichments=enr_h)
    jump_val = 3.5
    phi_eval = lambda x: np.asarray(ls.evaluate_host(x))
    u_ex_h = lambda x: 1.2 * x[:, 0] - 0.7 * x[:, 1] + np.where(phi_eval(x) >= 0.0, jump_val, 0.0)
    bcs_h = [
        DirichletBC.from_predicate(mesh, lambda x: (x[:, 0] <= 1e-12) | (x[:, 0] >= 1.0 - 1e-12), u_ex_h),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 1] <= 1e-12, u_ex_h),
    ]
    # Top edge y=1 is cut by interface and carries Neumann traction k * (du/dy) = 2.0 * (-0.7)!
    nbcs_h = [NeumannBC.on_boundary(mesh, lambda x: x[:, 1] >= 1.0 - 1e-12, 2.0 * (-0.7))]
    ij_ref = InterfaceJumpContribution(xsp_h, phys, jump_value=jump_val, flux_jump=0.0, penalty=80.0)
    prob_h_ref = XFEMProblem(xsp_h, phys, dirichlet_bcs=bcs_h, neumann_bcs=nbcs_h, contributions=[ij_ref])
    sol_h_ref = prob_h_ref.solve(SolverConfig(method="direct"))
    assert sol_h_ref.l2_error(u_ex_h) < 1e-9

    owner_h = np.array([i % 3 for i in range(mesh.n_cells)], dtype=np.int32)
    dd_h = subdomains_from_cell_partition(mesh, owner_h, n_parts=3, contributions=prob_h_ref.contributions)

    def _worker_h(comm: Communicator, petsc_mod: Any):
        dp = DistributedProblem.from_problem(prob_h_ref, comm=comm, decomposition=dd_h)
        s_j = dp.solve(
            DistributedSolverConfig(
                backend="jax",
                method="gmres",
                preconditioner="additive_schwarz",
                rtol=1e-13,
                atol=1e-15,
            )
        )
        s_p = dp.solve(
            DistributedSolverConfig(
                backend="petsc",
                method="gmres",
                preconditioner="jacobi",
                rtol=1e-13,
                atol=1e-15,
                petsc_module=petsc_mod,
            )
        )
        return np.asarray(s_j.gather_u_flat()), np.asarray(s_p.gather_u_flat()), float(s_j.l2_error(u_ex_h))

    for uj, up, err_h in _run_spmd(3, _worker_h, with_petsc=True):
        np.testing.assert_allclose(uj, np.asarray(sol_h_ref.u_flat), rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(up, np.asarray(sol_h_ref.u_flat), rtol=1e-8, atol=1e-9)
        assert err_h < 1e-8

    # (B) 2D SphereLevelSet + NitscheInterfaceContribution + CustomEnrichment + AMR hanging nodes
    hier = AdaptiveMesh(rectangle_quad(4, 4, degree=1))
    delta = hier.adapt(refine_cells=[0, 5])
    m_amr = delta.mesh
    ls_sph = SphereLevelSet([0.52, 0.48], 0.27)
    enr_c = CustomEnrichment(lambda x: jnp.sin(math.pi * x[:, 0]) * jnp.sin(math.pi * x[:, 1]), elements=[2, 6], cell_local=True)
    xsp_n = XFEMSpace(m_amr, n_components=1, enrichments=[HeavisideEnrichment(ls_sph), enr_c], hierarchy=hier)
    nit_ref = NitscheInterfaceContribution(xsp_n, phys, value=2.5, penalty=60.0)
    prob_n_ref = XFEMProblem(
        xsp_n,
        phys,
        dirichlet_bcs=[DirichletBC.on_boundary(m_amr, 0.0)],
        body_force=1.0,
        contributions=[nit_ref],
    )
    sol_n_ref = prob_n_ref.solve(SolverConfig(method="direct"))
    owner_n = np.array([i % 3 for i in range(m_amr.n_cells)], dtype=np.int32)
    dd_n = subdomains_from_cell_partition(m_amr, owner_n, n_parts=3, contributions=prob_n_ref.contributions)

    def _worker_n(comm: Communicator):
        dp_n = DistributedProblem.from_problem(prob_n_ref, comm=comm, decomposition=dd_n)
        s_n = dp_n.solve(
            DistributedSolverConfig(
                backend="jax",
                method="gmres",
                preconditioner="additive_schwarz",
                rtol=1e-13,
                atol=1e-15,
            )
        )
        return np.asarray(s_n.gather_u_flat())

    for un in _run_spmd(3, _worker_n):
        np.testing.assert_allclose(un, np.asarray(sol_n_ref.u_flat), rtol=1e-7, atol=1e-9)


# ---------------------------------------------------------------------------
# 5. DistributedIncrementalProblem: Untouched Element & Untouched-Rank Reuse
# ---------------------------------------------------------------------------


def test_distributed_incremental_single_element_enrichment_and_schwarz_block_reuse():
    """Enrich 1 cell on rank 0 across 3 ranks; verify untouched ranks skip LU/blocks without deadlock."""
    mesh = rectangle_quad(6, 3, degree=1)  # 18 cells: strip-partitioned 6 per rank (x in [0,1/3], [1/3,2/3], [2/3,1])
    cents = np.mean(mesh.vertices[mesh.cells], axis=1)
    owner = np.where(cents[:, 0] < 1.0 / 3.0, 0, np.where(cents[:, 0] < 2.0 / 3.0, 1, 2)).astype(np.int32)
    dd = subdomains_from_cell_partition(mesh, owner, n_parts=3)

    # Pick a cell strictly owned by rank 0 near x=0 (away from rank 2's 1-ring overlap!)
    r0_cells = np.flatnonzero(owner == 0)
    target_cell = int(r0_cells[np.argmin(cents[r0_cells, 0])])
    enr_fn = lambda x: jnp.sin(2.0 * math.pi * x[:, 0]) * jnp.cos(2.0 * math.pi * x[:, 1])

    # Vector U=2 LinearElasticity tests BOTH additive_schwarz LU reuse AND block_jacobi (2x2) reuse!
    phys = LinearElasticity(E=110.0, nu=0.25, dim=2, formulation="plane_stress")
    bcs = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, 0.0)]
    nbcs = [NeumannBC.on_boundary(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, np.array([1.5, -0.4]))]
    prob_base = Problem(FunctionSpace(mesh, n_components=2), phys, dirichlet_bcs=bcs, neumann_bcs=nbcs)

    inc_ref = IncrementalProblem.from_problem(prob_base)
    u0_ref = np.asarray(inc_ref.solve(SolverConfig(method="direct")).u_flat)
    inc_ref.enrich_elements([target_cell], enr_fn, cell_local=True)
    u1_ref = np.asarray(inc_ref.solve(SolverConfig(method="direct")).u_flat)

    def _worker_schwarz(comm: Communicator, petsc_mod: Any):
        dip = DistributedIncrementalProblem.from_problem(prob_base, comm=comm, decomposition=dd)
        cfg_asm = DistributedSolverConfig(
            backend="jax", method="cg", preconditioner="additive_schwarz", rtol=1e-11, atol=1e-13
        )
        s0 = dip.solve(cfg_asm)
        dip.enrich_elements([target_cell], enr_fn, cell_local=True)
        s1 = dip.solve(cfg_asm)
        g_stats = dip.reuse_stats
        l_stats = dip.local_reuse_stats

        # Also verify stateful PETSc update_operator across changing DoFs!
        cfg_p = DistributedSolverConfig(
            backend="petsc", method="gmres", preconditioner="jacobi", rtol=1e-11, atol=1e-13, petsc_module=petsc_mod
        )
        dip_p = DistributedIncrementalProblem.from_problem(prob_base, comm=comm, decomposition=dd)
        _ = dip_p.solve(cfg_p)
        dip_p.enrich_elements([target_cell], enr_fn, cell_local=True)
        s1_p = dip_p.solve(cfg_p)
        dip_p.destroy()
        return (
            comm.rank,
            np.asarray(s0.gather_u_flat()),
            np.asarray(s1.gather_u_flat()),
            np.asarray(s1_p.gather_u_flat()),
            g_stats,
            l_stats,
        )

    outs_asm = _run_spmd(3, _worker_schwarz, with_petsc=True)
    for rk, u0_d, u1_d, u1_p, gs, ls_rk in outs_asm:
        np.testing.assert_allclose(u0_d, u0_ref, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(u1_d, u1_ref, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(u1_p, u1_ref, rtol=1e-8, atol=1e-10)
        assert gs is not None and ls_rk is not None
        assert gs.total_elements == mesh.n_cells
        assert gs.recomputed_elements == 1
        assert gs.reused_elements == mesh.n_cells - 1
        if rk in (1, 2):
            assert ls_rk.recomputed_elements == 0
        if rk == 2:
            # Rank 2 is completely outside rank 0's 1-ring halo -> Schwarz LU reused!
            assert ls_rk.reused_preconditioner_blocks == 1
            assert ls_rk.recomputed_preconditioner_blocks == 0

    # Also test BlockJacobi (2x2 nodal blocks) incremental reuse!
    def _worker_bjac(comm: Communicator):
        dip = DistributedIncrementalProblem.from_problem(prob_base, comm=comm, decomposition=dd)
        cfg_bj = DistributedSolverConfig(
            backend="jax", method="cg", preconditioner="block_jacobi", rtol=1e-11, atol=1e-13
        )
        _ = dip.solve(cfg_bj)
        dip.enrich_elements([target_cell], enr_fn, cell_local=True)
        s1 = dip.solve(cfg_bj)
        return np.asarray(s1.gather_u_flat()), dip.reuse_stats

    for u1_bj, gs_bj in _run_spmd(3, _worker_bjac):
        np.testing.assert_allclose(u1_bj, u1_ref, rtol=1e-8, atol=1e-10)
        assert gs_bj is not None and gs_bj.reused_preconditioner_blocks > 0


def test_distributed_incremental_local_hp_amr_and_region_physics():
    """Verify DistributedIncrementalProblem.adapt reuses untouched elements/ranks & rebinds RegionPhysics."""
    base_m = rectangle_quad(6, 2, degree=1)
    cents = np.mean(base_m.vertices[base_m.cells], axis=1)
    tags = np.where(cents[:, 0] < 0.5, 1, 2).astype(np.int32)
    tagged_m = fx.Mesh(
        vertices=base_m.vertices,
        cells=base_m.cells,
        cell_type=base_m.cell_type,
        degree=base_m.degree,
        cell_tags=tags,
        region_names={"left": 1, "right": 2},
    )
    owner = np.where(cents[:, 0] < 1.0 / 3.0, 0, np.where(cents[:, 0] < 2.0 / 3.0, 1, 2)).astype(np.int32)
    dd = subdomains_from_cell_partition(tagged_m, owner, n_parts=3)

    rphys = RegionPhysics(
        tagged_m,
        {
            "left": HeatDiffusion(conductivity=1.5, dim=2),
            "right": HeatDiffusion(conductivity=4.5, dim=2),
        },
    )
    bcs = [DirichletBC.from_predicate(tagged_m, lambda x: x[:, 0] <= 1e-12, lambda x: 0.5 * x[:, 1] + 1.0)]
    r0_cell = int(np.flatnonzero(owner == 0)[0])

    # Single-process reference
    hier_ref = AdaptiveMesh(tagged_m)
    inc_ref = IncrementalProblem(
        hier_ref, rphys, dirichlet_bcs=bcs, body_force=2.0
    )
    _ = inc_ref.solve(SolverConfig(method="direct"))
    inc_ref.adapt(refine_cells=[r0_cell], balance=True)
    u_amr_ref = np.asarray(inc_ref.solve(SolverConfig(method="direct")).u_flat)

    def _worker_amr(comm: Communicator):
        hier_d = AdaptiveMesh(tagged_m)
        prob0 = Problem(
            FunctionSpace(hier_d.mesh, n_components=1, hierarchy=hier_d),
            rphys,
            dirichlet_bcs=bcs,
            body_force=2.0,
        )
        dip = DistributedIncrementalProblem.from_problem(
            prob0, comm=comm, decomposition=dd, hierarchy=hier_d
        )
        cfg = DistributedSolverConfig(
            backend="jax", method="gmres", preconditioner="ras", rtol=1e-11, atol=1e-13
        )
        _ = dip.solve(cfg)
        dip.adapt(refine_cells=[r0_cell], repartition=False, balance=True)
        s_amr = dip.solve(cfg)
        return comm.rank, np.asarray(s_amr.gather_u_flat()), dip.reuse_stats, dip.local_reuse_stats

    for rk, u_d, gs, ls_rk in _run_spmd(3, _worker_amr):
        np.testing.assert_allclose(u_d, u_amr_ref, rtol=1e-8, atol=1e-10)
        assert gs is not None and ls_rk is not None
        assert gs.reused_elements > 0
        if rk == 2:
            assert ls_rk.recomputed_elements == 0
            assert ls_rk.reused_preconditioner_blocks == 1
