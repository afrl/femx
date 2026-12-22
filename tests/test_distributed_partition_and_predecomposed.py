"""Black-box acceptance tests for femx domain decomposition partitioners ('graph', 'inertial',
'rcb', 'greedy'), pre-decomposed subdomain negotiation, exterior cut-facet cancellation
(including 3D mixed quad-to-2-tri cuts), cross-rank periodic matching, and from_subdomain solves.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
from femx import (
    CellBlock,
    CellType,
    DirichletBC,
    FacetBlock,
    FunctionSpace,
    HeatDiffusion,
    LinearElasticity,
    Mesh,
    NeumannBC,
    PeriodicBC,
    Problem,
    SolverConfig,
    box_mixed_tet_hex,
    rectangle_mixed_tri_quad,
    rectangle_quad,
    unit_cube_hex,
    unit_interval,
)
from femx.cohesive import BilinearCohesiveLaw, CohesiveInterface, insert_cohesive_interface
import femx.distributed as fxd
from femx.distributed import (
    DistributedProblem,
    DistributedSolverConfig,
    DomainDecomposition,
    SubdomainMesh,
    decompose_mesh,
    exterior_boundary_facet_blocks,
    exterior_boundary_vertices,
    match_periodic_boundaries_distributed,
    negotiate_subdomain_mesh,
    partition_cells,
    subdomains_from_cell_partition,
)
from jetsci.distributed import Communicator, InProcessCommGroup


EXPECTED_FEMX_DISTRIBUTED_ALL = {
    "PartitionMethod",
    "SubdomainMesh",
    "DomainDecomposition",
    "partition_cells",
    "decompose_mesh",
    "subdomains_from_cell_partition",
    "negotiate_subdomain_mesh",
    "exterior_boundary_vertices",
    "exterior_boundary_facet_blocks",
    "match_periodic_boundaries_distributed",
    "DistributedFunctionSpace",
    "DistributedConstraintPlan",
    "DistributedSolverConfig",
    "DistributedFieldOutput",
    "DistributedSolution",
    "DistributedLoadStepSolutions",
    "DistributedProblem",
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
    "transfer_distributed_state",
    "transfer_distributed_xfem_cohesive_state",
    "SubdomainXFEMCohesiveContribution",
    "DistributedEvolvingCohesiveCrackProblem",
}


# ===========================================================================
# 1. Public API Re-Exports & Static AST / Dependency Invariants
# ===========================================================================


def test_femx_distributed_exports_and_architecture_invariants() -> None:
    """Verify femx.distributed.__all__ re-exports in femx.__all__ and zero forbidden imports/physics names."""
    assert set(fxd.__all__) == EXPECTED_FEMX_DISTRIBUTED_ALL
    for sym in EXPECTED_FEMX_DISTRIBUTED_ALL:
        obj = getattr(fxd, sym, None)
        assert obj is not None, f"femx.distributed.{sym} is None or missing"
        assert sym in fx.__all__, f"{sym} missing from top-level femx.__all__"
        assert getattr(fx, sym) is obj

    for forbidden_mod in ("petsc4py", "mpi4py", "flax", "basix", "fenics_basix", "igl", "libigl"):
        assert forbidden_mod not in sys.modules, f"Forbidden module {forbidden_mod} imported into sys.modules"

    dist_dir = Path(fxd.__file__).resolve().parent
    forbidden_physics_tokens = {"LinearElasticity", "HeatDiffusion", "Hyperelasticity", "elasticity", "heat"}
    for py_path in sorted(dist_dir.glob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in forbidden_physics_tokens:
                raise AssertionError(f"{py_path.name}:{node.lineno} references concrete physics name {node.id!r}")
            if isinstance(node, ast.Attribute) and node.attr in forbidden_physics_tokens:
                raise AssertionError(f"{py_path.name}:{node.lineno} references concrete physics attr {node.attr!r}")


# ===========================================================================
# 2. All 4 Partitioners, Intra-Cell Orientation Preservation, & Contributions
# ===========================================================================


@pytest.mark.parametrize("method", ["graph", "inertial", "rcb", "greedy"])
@pytest.mark.parametrize("n_parts", [2, 3, 4])
def test_all_partition_methods_preserve_orientation_and_ownership(
    method: str, n_parts: int
) -> None:
    """Verify partition_cells & decompose_mesh across all 4 methods on mixed 2D and 3D meshes."""
    for mesh in (
        rectangle_mixed_tri_quad(6, 4, degree=1),
        box_mixed_tet_hex(4, 2, 2, degree=1),
    ):
        cell_owner = partition_cells(mesh, n_parts, method=method)  # type: ignore[arg-type]
        assert cell_owner.dtype == np.int32 and cell_owner.shape == (mesh.n_cells,)
        assert np.all((cell_owner >= 0) & (cell_owner < n_parts))
        # Every rank receives at least 1 cell when mesh.n_cells >= n_parts
        assert len(np.unique(cell_owner)) == n_parts

        dd = decompose_mesh(mesh, n_parts, method=method)  # type: ignore[arg-type]
        assert isinstance(dd, DomainDecomposition)
        assert len(dd.subdomains) == n_parts

        subs_direct = subdomains_from_cell_partition(mesh, dd.cell_owner, n_parts=n_parts)
        assert len(subs_direct) == n_parts

        owned_verts_union: list[np.ndarray] = []
        cells_union: list[np.ndarray] = []
        for r in range(n_parts):
            sub = dd.subdomain(r)
            assert isinstance(sub, SubdomainMesh)
            assert sub.rank == r and sub.n_parts == n_parts
            assert sub.n_global_vertices == mesh.n_vertices
            assert sub.n_global_cells == mesh.n_cells
            # Owned vertices come first in global_vertex_ids
            owned_v = sub.global_vertex_ids[: sub.n_owned_vertices]
            assert np.all(sub.vertex_owner[owned_v] == r)
            owned_verts_union.append(owned_v)
            cells_union.append(sub.global_cell_ids)

            # Critical check: intra-cell local vertex order preserved -> strictly positive det_J everywhere!
            if sub.mesh.n_cells > 0:
                sp_loc = FunctionSpace(sub.mesh, n_components=1)
                for batch in sp_loc.batches:
                    assert float(jnp.min(batch.geometry.det_J)) > 0.0

        all_owned_v = np.sort(np.concatenate(owned_verts_union))
        all_cells = np.sort(np.concatenate(cells_union))
        np.testing.assert_array_equal(all_owned_v, np.arange(mesh.n_vertices, dtype=np.int32))
        np.testing.assert_array_equal(all_cells, np.arange(mesh.n_cells, dtype=np.int32))


def test_contribution_aware_partitioning_with_cohesive_interface() -> None:
    """Verify decompose_mesh(..., contributions=[iface]) augments halo with paired +/- cohesive vertices."""
    base = rectangle_quad(4, 4).with_regions(
        {"bot": lambda c: c[:, 1] < 0.5, "top": lambda c: c[:, 1] >= 0.5}
    )
    split_mesh, icells = insert_cohesive_interface(base, "bot", "top")
    iface = CohesiveInterface(split_mesh, icells, BilinearCohesiveLaw(dim=2))

    dd = decompose_mesh(split_mesh, 3, method="graph", contributions=[iface])
    # For every cohesive element assigned to owner(icells[e, 0]), ALL vertices of icells[e] must exist on that rank!
    for e_c in range(icells.shape[0]):
        owner_r = int(dd.vertex_owner[int(icells[e_c, 0])])
        sub_vset = set(dd.subdomain(owner_r).global_vertex_ids.tolist())
        assert set(icells[e_c].tolist()).issubset(sub_vset), (
            f"Cohesive element {e_c} vertices {icells[e_c]} missing from owner rank {owner_r} subdomain!"
        )


# ===========================================================================
# 3. Pre-Decomposed Subdomain Construction, Cut-Facet Cancellation, & Solves
# ===========================================================================


def _manual_predecompose_mesh(
    mesh: Mesh, cell_owner: np.ndarray, n_parts: int
) -> list[tuple[Mesh, np.ndarray, np.ndarray, tuple[int, ...]]]:
    """Slice a global Mesh into raw per-rank local meshes + global_vertex_ids (simulating offline pre-split files)."""
    raw_parts = []
    block_offsets = [0]
    for blk in mesh.cell_blocks:
        block_offsets.append(block_offsets[-1] + blk.n_cells)

    for r in range(n_parts):
        sub_blocks: list[CellBlock] = []
        active_b: list[int] = []
        g_cids_list: list[np.ndarray] = []
        touched_v_list: list[np.ndarray] = []

        for b_idx, blk in enumerate(mesh.cell_blocks):
            b_start, b_end = block_offsets[b_idx], block_offsets[b_idx + 1]
            b_owners = cell_owner[b_start:b_end]
            loc_sel = np.flatnonzero(b_owners == r).astype(np.int32)
            if loc_sel.size == 0:
                continue
            active_b.append(b_idx)
            g_cids_list.append(b_start + loc_sel)
            sel_cells = blk.cells[loc_sel]
            touched_v_list.append(sel_cells.ravel())
            sub_blocks.append((blk.cell_type, blk.degree, sel_cells, None if blk.cell_tags is None else blk.cell_tags[loc_sel]))

        g_verts = np.unique(np.concatenate(touched_v_list)).astype(np.int32)
        # Scramble local vertex order intentionally (NOT sorted, NOT [owned, halo]) to test negotiate_subdomain_mesh!
        rng = np.random.default_rng(500 + r)
        perm = rng.permutation(g_verts.size)
        g_verts = g_verts[perm]
        g_to_loc = {int(gv): idx for idx, gv in enumerate(g_verts)}

        remapped_blocks = [
            CellBlock(
                cell_type=ct,
                degree=deg,
                cells=np.vectorize(g_to_loc.__getitem__, otypes=[np.int32])(cells_g),
                cell_tags=tags,
            )
            for ct, deg, cells_g, tags in sub_blocks
        ]
        loc_mesh = Mesh.from_blocks(mesh.vertices[g_verts], remapped_blocks)
        g_cids = np.concatenate(g_cids_list).astype(np.int32)
        raw_parts.append((loc_mesh, g_verts, g_cids, tuple(active_b)))
    return raw_parts


@pytest.mark.parametrize("n_ranks", [2, 3, 4])
def test_predecomposed_negotiation_exterior_boundaries_3d_mixed_cut_and_solve(
    n_ranks: int,
) -> None:
    """Verify SubdomainMesh.from_predecomposed + negotiate_subdomain_mesh + 3D mixed cut cancellation + solve."""
    # Use 3D mixed HEX + TET mesh split across the HEX/TET x-interface so a HEX quad face meets two TET tri faces!
    mesh = box_mixed_tet_hex(4, 2, 2, degree=1, split_x=2)
    # Partition by x-slab so rank cut crosses the x=0.5 HEX/TET interface cleanly
    centroids = []
    for blk in mesh.cell_blocks:
        centroids.append(mesh.vertices[blk.cells].mean(axis=1))
    all_c = np.vstack(centroids)
    order = np.argsort(all_c[:, 0], kind="stable")
    cell_owner = np.empty(mesh.n_cells, dtype=np.int32)
    for idx_pos, cid in enumerate(order):
        cell_owner[cid] = (idx_pos * n_ranks) // mesh.n_cells

    raw_parts = _manual_predecompose_mesh(mesh, cell_owner, n_ranks)

    # Single-process reference solve on 3D mixed mesh with Dirichlet (x=0) + Neumann traction (x=1)
    phys = LinearElasticity(E=120.0, nu=0.28, dim=3)
    sp_ref = FunctionSpace(mesh, n_components=3)
    bcs_ref = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0)]
    nbcs_ref = [
        NeumannBC.on_boundary(
            mesh, lambda mid: mid[:, 0] >= 1.0 - 1e-12, value=[1.5, -0.4, 0.25]
        )
    ]
    prob_ref = Problem(sp_ref, phys, dirichlet_bcs=bcs_ref, neumann_bcs=nbcs_ref)
    sol_ref = prob_ref.solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14))

    # Count true global exterior boundary vertices & facets for comparison
    ref_ext_v_x0 = set(mesh.locate_vertices(lambda x: x[:, 0] <= 1e-12).tolist())
    ref_all_ext_f = sum(fb.n_facets for fb in mesh.locate_boundary_facet_blocks(lambda _m: np.ones(len(_m), dtype=bool)))

    group = InProcessCommGroup(size=n_ranks, cuda_aware=True, timeout=30.0)

    def worker(comm: Communicator) -> dict[str, Any]:
        r = comm.rank
        loc_mesh, g_verts, g_cids, active_b = raw_parts[r]
        # Construct from minimal pre-decomposed data (NO global mesh, NO vertex_owner)
        sub_raw = SubdomainMesh.from_predecomposed(
            loc_mesh,
            g_verts,
            rank=r,
            n_parts=n_ranks,
            global_cell_ids=g_cids,
            active_global_block_indices=active_b,
            n_global_blocks=len(mesh.cell_blocks),
        )
        sub = negotiate_subdomain_mesh(sub_raw, comm)

        # Discover true exterior boundary vertices & facet blocks via collective cancellation
        loc_x0_verts = exterior_boundary_vertices(sub, comm, lambda x: x[:, 0] <= 1e-12)
        loc_x1_fblocks = exterior_boundary_facet_blocks(sub, comm, lambda mid: mid[:, 0] >= 1.0 - 1e-12)
        loc_all_fblocks = exterior_boundary_facet_blocks(sub, comm)

        # Verify NO interior cut facet at x == 0.5 (including the HEX-quad vs 2-TET-tri interface!) survived!
        for fb in loc_all_fblocks:
            if fb.n_facets > 0:
                mids = sub.mesh.vertices[fb.facets].mean(axis=1)
                on_outer_box = (
                    (mids[:, 0] <= 1e-10)
                    | (mids[:, 0] >= 1.0 - 1e-10)
                    | (mids[:, 1] <= 1e-10)
                    | (mids[:, 1] >= 1.0 - 1e-10)
                    | (mids[:, 2] <= 1e-10)
                    | (mids[:, 2] >= 1.0 - 1e-10)
                )
                assert np.all(on_outer_box), f"Rank {r} leaked interior cut facet midpoints: {mids[~on_outer_box]}"

        d_bcs = [DirichletBC(nodes=loc_x0_verts, value=0.0)]
        n_bcs = [NeumannBC(kind="boundary", value=[1.5, -0.4, 0.25], facet_blocks=loc_x1_fblocks)]

        dprob = DistributedProblem.from_subdomain(
            sub,
            phys,
            comm=comm,
            n_components=3,
            dirichlet_bcs=d_bcs,
            neumann_bcs=n_bcs,
            bcs_are_global=False,
        )
        dsol = dprob.solve(
            DistributedSolverConfig(
                backend="jax", method="cg", preconditioner="block_jacobi", rtol=1e-11, atol=1e-13
            )
        )
        # Reconstruct global Solution WITHOUT passing global_problem!
        gsol_reconstructed = dsol.to_global_solution()

        return {
            "u_flat": np.asarray(dsol.gather_u_flat()),
            "u_global_sol": np.asarray(gsol_reconstructed.u_flat),
            "ext_x0_global": set(sub.global_vertex_ids[loc_x0_verts].tolist()),
            "all_ext_facets": [
                tuple(sorted(int(sub.global_vertex_ids[v]) for v in facet))
                for fb in loc_all_fblocks
                for facet in fb.facets
            ],
        }

    outs = group.run_spmd(worker)
    discovered_x0 = set().union(*(o["ext_x0_global"] for o in outs))
    discovered_facets = set().union(*(set(o["all_ext_facets"]) for o in outs))
    assert discovered_x0 == ref_ext_v_x0
    assert len(discovered_facets) == ref_all_ext_f

    for out in outs:
        np.testing.assert_allclose(out["u_flat"], np.asarray(sol_ref.u_flat), rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(out["u_global_sol"], np.asarray(sol_ref.u_flat), rtol=1e-9, atol=1e-11)


def test_predecomposed_cross_rank_periodic_boundary_matching_and_solve() -> None:
    """Verify match_periodic_boundaries_distributed across ranks matches PeriodicBC.from_matching_boundaries."""
    mesh = rectangle_quad(4, 4, degree=1)
    phys = HeatDiffusion(conductivity=1.5, dim=2)
    f_rhs = lambda x: jnp.sin(2.0 * np.pi * x[:, 0]) + 1.0

    # Reference single-process solve: periodic in x (x=0 <-> x=1 with offset=0.25), Dirichlet u=0 on y=0 and y=1
    pbc_ref = PeriodicBC.from_matching_boundaries(
        mesh,
        lambda x: (x[:, 0] <= 1e-12) & (x[:, 1] > 1e-8) & (x[:, 1] < 1.0 - 1e-8),
        lambda x: (x[:, 0] >= 1.0 - 1e-12) & (x[:, 1] > 1e-8) & (x[:, 1] < 1.0 - 1e-8),
        shift=[1.0, 0.0],
        offset=0.25,
    )
    bcs_ref = [
        DirichletBC.from_predicate(mesh, lambda x: (x[:, 1] <= 1e-12) | (x[:, 1] >= 1.0 - 1e-12), value=0.0)
    ]
    sol_ref = Problem(
        FunctionSpace(mesh, 1), phys, dirichlet_bcs=bcs_ref, body_force=f_rhs, constraints=[pbc_ref]
    ).solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14))

    # Split mesh so x=0 belongs to rank 0 and x=1 belongs to rank 2 (strictly cross-rank periodic pairs!)
    centroids = mesh.vertices[mesh.cells].mean(axis=1)
    cell_owner = np.clip((centroids[:, 0] * 3).astype(np.int32), 0, 2)
    raw_parts = _manual_predecompose_mesh(mesh, cell_owner, 3)
    group = InProcessCommGroup(size=3, cuda_aware=True, timeout=20.0)

    def worker(comm: Communicator) -> np.ndarray:
        r = comm.rank
        loc_mesh, g_verts, g_cids, active_b = raw_parts[r]
        sub = negotiate_subdomain_mesh(
            SubdomainMesh.from_predecomposed(
                loc_mesh, g_verts, rank=r, n_parts=3, global_cell_ids=g_cids, active_global_block_indices=active_b
            ),
            comm,
        )
        pbc_dist = match_periodic_boundaries_distributed(
            sub,
            comm,
            lambda x: (x[:, 0] <= 1e-12) & (x[:, 1] > 1e-8) & (x[:, 1] < 1.0 - 1e-8),
            lambda x: (x[:, 0] >= 1.0 - 1e-12) & (x[:, 1] > 1e-8) & (x[:, 1] < 1.0 - 1e-8),
            shift=[1.0, 0.0],
            offset=0.25,
        )
        loc_y_bnd = exterior_boundary_vertices(
            sub, comm, lambda x: (x[:, 1] <= 1e-12) | (x[:, 1] >= 1.0 - 1e-12)
        )
        dprob = DistributedProblem.from_subdomain(
            sub,
            phys,
            comm=comm,
            n_components=1,
            dirichlet_bcs=[DirichletBC(nodes=loc_y_bnd, value=0.0)],
            body_force=f_rhs,
            constraints=[pbc_dist],
            bcs_are_global=False,
            constraints_are_global=True,
        )
        dsol = dprob.solve(DistributedSolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13))
        return np.asarray(dsol.gather_u_flat())

    for u_got in group.run_spmd(worker):
        np.testing.assert_allclose(u_got, np.asarray(sol_ref.u_flat), rtol=1e-9, atol=1e-11)


def test_predecomposed_strips_empty_cell_block_and_zero_facet_rank_from_tag() -> None:
    """Verify (1) from_predecomposed strips empty CellBlocks while filtering global_block_cell_ids,
    and (2) 0-facet ranks support DirichletBC.from_tag / NeumannBC.from_tag cleanly.
    """
    # Part 1: Mixed 2D mesh where Rank 0 receives [QUAD(non-empty), TRIANGLE(empty)] and Rank 1 receives
    # [QUAD(empty), TRIANGLE(non-empty)] with explicit 2-block global_block_cell_ids!
    mesh_mix = rectangle_mixed_tri_quad(4, 2, degree=1, split_x=2)
    b0_quad = mesh_mix.cell_blocks[0]
    b1_tri = mesh_mix.cell_blocks[1]

    def _make_padded_sub_mesh(keep_quad: bool) -> tuple[Mesh, np.ndarray, list[np.ndarray]]:
        if keep_quad:
            used_v = np.unique(b0_quad.cells.ravel()).astype(np.int32)
            vmap = {int(gv): i for i, gv in enumerate(used_v)}
            q_loc = np.vectorize(vmap.__getitem__, otypes=[np.int32])(b0_quad.cells)
            cblocks = [
                CellBlock(CellType.QUAD, 1, q_loc),
                CellBlock(CellType.TRIANGLE, 1, np.empty((0, 3), dtype=np.int32)),
            ]
            gb_cids = [np.arange(b0_quad.n_cells, dtype=np.int32), np.empty((0,), dtype=np.int32)]
        else:
            used_v = np.unique(b1_tri.cells.ravel()).astype(np.int32)
            vmap = {int(gv): i for i, gv in enumerate(used_v)}
            t_loc = np.vectorize(vmap.__getitem__, otypes=[np.int32])(b1_tri.cells)
            cblocks = [
                CellBlock(CellType.QUAD, 1, np.empty((0, 4), dtype=np.int32)),
                CellBlock(CellType.TRIANGLE, 1, t_loc),
            ]
            gb_cids = [np.empty((0,), dtype=np.int32), np.arange(b1_tri.n_cells, dtype=np.int32)]
        return Mesh.from_blocks(mesh_mix.vertices[used_v], cblocks), used_v, gb_cids

    raw_r0 = _make_padded_sub_mesh(True)
    raw_r1 = _make_padded_sub_mesh(False)
    phys_h = HeatDiffusion(conductivity=1.0, dim=2)
    prob_mix_ref = Problem(
        FunctionSpace(mesh_mix, 1),
        phys_h,
        dirichlet_bcs=[DirichletBC.from_predicate(mesh_mix, lambda x: x[:, 0] <= 1e-12, value=1.0)],
        neumann_bcs=[NeumannBC.on_boundary(mesh_mix, lambda m: m[:, 0] >= 1.0 - 1e-12, value=2.5)],
    )
    sol_mix_ref = prob_mix_ref.solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14))

    g2 = InProcessCommGroup(size=2, cuda_aware=True, timeout=20.0)

    def strip_worker(comm: Communicator) -> tuple[int, tuple[int, ...], int, np.ndarray]:
        r = comm.rank
        loc_m, gv, gb_cids = raw_r0 if r == 0 else raw_r1
        sub0 = SubdomainMesh.from_predecomposed(
            loc_m,
            gv,
            rank=r,
            n_parts=2,
            active_global_block_indices=[0, 1],
            n_global_blocks=2,
            global_block_cell_ids=gb_cids,
        )
        sub = negotiate_subdomain_mesh(sub0, comm)
        loc_x0 = exterior_boundary_vertices(sub, comm, lambda x: x[:, 0] <= 1e-12)
        loc_x1_fb = exterior_boundary_facet_blocks(sub, comm, lambda m: m[:, 0] >= 1.0 - 1e-12)
        dp = DistributedProblem.from_subdomain(
            sub,
            phys_h,
            comm=comm,
            n_components=1,
            dirichlet_bcs=[DirichletBC(nodes=loc_x0, value=1.0)],
            neumann_bcs=[NeumannBC(kind="boundary", value=2.5, facet_blocks=loc_x1_fb)],
            bcs_are_global=False,
        )
        ds = dp.solve(DistributedSolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13))
        return (
            len(sub.mesh.cell_blocks),
            sub.active_global_block_indices,
            len(sub.global_block_cell_ids),
            np.asarray(ds.gather_u_flat()),
        )

    for r, (n_cb, act_idx, n_gb_cids, u_got) in enumerate(g2.run_spmd(strip_worker)):
        assert n_cb == 1, f"Rank {r}: expected empty CellBlock stripped, got {n_cb} blocks"
        assert act_idx == (r,)
        assert n_gb_cids == 1
        np.testing.assert_allclose(u_got, np.asarray(sol_mix_ref.u_flat), rtol=1e-9, atol=1e-11)

    # Part 2: 0-facet rank with DirichletBC.from_tag & NeumannBC.from_tag
    base_q = rectangle_quad(6, 2, degree=1)
    fb_all = base_q.boundary_facet_blocks()[0]
    mids = base_q.vertices[fb_all.facets].mean(axis=1)
    keep_lr = (mids[:, 0] <= 1e-12) | (mids[:, 0] >= 1.0 - 1e-12)
    lr_facets = fb_all.facets[keep_lr]
    lr_tags = np.where(mids[keep_lr, 0] <= 1e-12, 1, 2).astype(np.int32)
    tagged_q = Mesh.from_blocks(
        base_q.vertices,
        base_q.cell_blocks,
        facet_blocks=[FacetBlock(fb_all.cell_type, fb_all.degree, lr_facets, tags=lr_tags)],
        boundary_names={"left": 1, "right": 2},
    )
    # Partition into 3 x-slabs so Rank 1 (1/3 <= x <= 2/3) owns ZERO tagged facets!
    cx = tagged_q.vertices[tagged_q.cells].mean(axis=1)[:, 0]
    c_owner = np.where(cx < 1.0 / 3.0, 0, np.where(cx < 2.0 / 3.0, 1, 2)).astype(np.int32)
    subs_tag = subdomains_from_cell_partition(tagged_q, c_owner, n_parts=3)

    prob_tag_ref = Problem(
        FunctionSpace(tagged_q, 1),
        phys_h,
        dirichlet_bcs=[DirichletBC.from_tag(tagged_q, "left", 1.0)],
        neumann_bcs=[NeumannBC.from_tag(tagged_q, "right", 3.0)],
    )
    sol_tag_ref = prob_tag_ref.solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14))

    g3 = InProcessCommGroup(size=3, cuda_aware=True, timeout=20.0)

    def tag_worker(comm: Communicator) -> tuple[np.ndarray, np.ndarray]:
        r = comm.rank
        sub = subs_tag[r]
        # Local from_tag on sub.mesh (Rank 1 has 0 'left' and 0 'right' facets!)
        dbc_loc = DirichletBC.from_tag(sub.mesh, "left", 1.0)
        nbc_loc = NeumannBC.from_tag(sub.mesh, "right", 3.0)
        dp_loc = DistributedProblem.from_subdomain(
            sub,
            phys_h,
            comm=comm,
            n_components=1,
            dirichlet_bcs=[dbc_loc],
            neumann_bcs=[nbc_loc],
            bcs_are_global=False,
        )
        # Also global from_tag via bcs_are_global=True
        dp_glob = DistributedProblem.from_subdomain(
            sub,
            phys_h,
            comm=comm,
            n_components=1,
            dirichlet_bcs=prob_tag_ref.dirichlet_bcs,
            neumann_bcs=prob_tag_ref.neumann_bcs,
            bcs_are_global=True,
        )
        cfg = DistributedSolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13)
        return np.asarray(dp_loc.solve(cfg).gather_u_flat()), np.asarray(dp_glob.solve(cfg).gather_u_flat())

    for u_loc_tag, u_glob_tag in g3.run_spmd(tag_worker):
        np.testing.assert_allclose(u_loc_tag, np.asarray(sol_tag_ref.u_flat), rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(u_glob_tag, np.asarray(sol_tag_ref.u_flat), rtol=1e-9, atol=1e-11)

