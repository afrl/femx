"""Gate 2 Challenger C3 regression suite: Distributed Parity, Lockstep Collectives, & Cross-Rank Interfaces.

Covers:
1. Cross-rank non-conforming h-hanging and mixed-p (hp) interfaces in both `from_problem` and purely
   pre-decomposed `from_subdomain` (where neither rank holds the global `Mesh`), hanging boundary
   nodes with smooth non-polynomial Dirichlet data, and single corner simplex vs hanging-cut
   exterior facet cancellation.
2. 3-rank SPMD collective lockstep under asymmetric rank DoF changes (`DistributedIncrementalProblem`
   and `jetsci.distributed` preconditioner `update_incremental`), verifying zero deadlock, untouched-rank
   LU/nodal-block reuse (`overlap_changed == False`), and single-process parity across JAX & mock PETSc.
3. `distributed_kelly_error_estimator` & `distributed_zz_error_estimator` across conforming and
   non-conforming hanging inter-rank cuts (including stateful physics & Dirichlet facet exclusion),
   plus distributed XFEM (`HeavisideEnrichment` + `NitscheInterfaceContribution`, `RidgeEnrichment`
   `moes`/`abs` + `BimaterialPhysics`) with sliver cuts straddling rank partition boundaries.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

import femx as fx
import femx.distributed as fxd
from jetsci.distributed import (
    DistributedAdditiveSchwarzPreconditioner,
    DistributedBlockJacobiPreconditioner,
    DistributedCSRMatrix,
    DistributedPartition,
    InProcessCommGroup,
    create_mock_petsc_world,
)


def _merge_deg1_meshes(m_a: fx.Mesh, m_b: fx.Mesh, tol: float = 1e-11) -> fx.Mesh:
    verts_all = np.concatenate([m_a.vertices, m_b.vertices], axis=0)
    keys = np.round(verts_all / tol).astype(np.int64)
    _, unique_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(unique_idx)
    rank_of = np.empty_like(order)
    rank_of[order] = np.arange(len(order))
    remap = rank_of[inv]
    c_a = remap[: m_a.n_vertices][m_a.cells]
    c_b = remap[m_a.n_vertices :][m_b.cells]
    return fx.Mesh(
        verts_all[unique_idx[order]],
        np.concatenate([c_a, c_b], axis=0),
        m_a.cell_type,
        degree=1,
    )


class _StatefulNonlinearDiffusion(fx.PhysicsModel):
    """Lightweight physics-agnostic stateful model storing post-commit flux in `state`."""

    n_components: int = 1
    is_linear: bool = False
    is_symmetric: bool = True
    is_stateful: bool = True

    def __init__(self, k0: float = 1.4, k_hist: float = 0.3, dim: int = 2) -> None:
        self.dim = dim
        self._defs = {
            "k0": jnp.asarray(k0, dtype=jnp.float64),
            "kh": jnp.asarray(k_hist, dtype=jnp.float64),
        }

    def default_params(self) -> dict[str, jax.Array]:
        return dict(self._defs)

    def init_state(self, n_elements: int, n_quad: int) -> dict[str, jax.Array]:
        return {
            "kappa": jnp.zeros((n_elements, n_quad), dtype=jnp.float64),
            "grad_flux": jnp.zeros((n_elements, n_quad, 1, self.dim), dtype=jnp.float64),
        }

    def constitutive_update(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        state: Any,
        params: Any,
    ) -> tuple[jax.Array | None, jax.Array, dict[str, jax.Array]]:
        del u_q, x_q
        p = self._defs if params is None else params
        st = self.init_state(grad_u_q.shape[0], grad_u_q.shape[1]) if state is None else state
        gnorm = jnp.sqrt(jnp.sum(grad_u_q * grad_u_q, axis=(-2, -1)) + 1e-16)
        kappa_new = jnp.maximum(st["kappa"], gnorm)
        k_eff = p["k0"] + p["kh"] * kappa_new
        gf = k_eff[:, :, None, None] * grad_u_q
        return None, gf, {"kappa": kappa_new, "grad_flux": gf}

    def residual_integrand(
        self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any
    ) -> tuple[jax.Array | None, jax.Array]:
        vf, gf, _ = self.constitutive_update(u_q, grad_u_q, x_q, None, params)
        return vf, gf

    def derived_quantities(self) -> dict[str, fx.DerivedQuantitySpec]:
        def _flux_stateful(u_q, grad_u_q, x_q, state, params):
            if state is not None and "grad_flux" in state:
                return state["grad_flux"]
            _, gf, _ = self.constitutive_update(u_q, grad_u_q, x_q, state, params)
            return gf

        return {
            "flux": fx.DerivedQuantitySpec(
                name="flux",
                evaluator=lambda u, g, x, p: _flux_stateful(u, g, x, None, p),
                stateful_evaluator=_flux_stateful,
                description="Committed stateful diffusive flux.",
            )
        }


# ---------------------------------------------------------------------------
# 1. Cross-Rank Non-Conforming Hanging & Mixed-p Pre-Decomposed Interfaces
# ---------------------------------------------------------------------------


def test_c3_predecomposed_cross_rank_hp_hanging_without_global_mesh_or_block_ids() -> None:
    """Purely pre-decomposed cross-rank hp-hanging interface where Rank 0 holds only coarse
    QUAD(p=3) and Rank 1 holds only fine child QUAD(p=2), calling SubdomainMesh.from_predecomposed
    with default active_global_block_indices=None (neither rank holds the global Mesh).
    """
    left = fx.rectangle_quad(1, 1, bounds=((0.0, 1.0), (0.0, 1.0)), degree=1)
    right = fx.rectangle_quad(1, 1, bounds=((1.0, 2.0), (0.0, 1.0)), degree=1).refine(1)
    mesh = _merge_deg1_meshes(left, right).with_cell_degrees(
        [3] * left.n_cells + [2] * right.n_cells
    )

    b0, b1 = mesh.cell_blocks[0], mesh.cell_blocks[1]
    gv0 = np.unique(b0.cells.ravel()).astype(np.int32)
    gv1 = np.unique(b1.cells.ravel()).astype(np.int32)
    m0 = fx.Mesh(
        mesh.vertices[gv0],
        np.searchsorted(gv0, b0.cells).astype(np.int32),
        b0.cell_type,
        degree=b0.degree,
    )
    m1 = fx.Mesh(
        mesh.vertices[gv1],
        np.searchsorted(gv1, b1.cells).astype(np.int32),
        b1.cell_type,
        degree=b1.degree,
    )

    # Exact degree-p_eff (p_eff = min(3, 2) = 2) harmonic polynomial patch test:
    u_ex = lambda x: 0.3 + 0.4 * x[:, 0] + 0.25 * (x[:, 0] ** 2 - x[:, 1] ** 2)
    phys = fx.HeatDiffusion(conductivity=1.0, dim=2)
    prob_ref = fx.Problem(
        fx.FunctionSpace(mesh, 1),
        phys,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, u_ex)],
    )
    sol_ref = prob_ref.solve(fx.SolverConfig(method="direct"))
    assert float(sol_ref.l2_error(lambda x: u_ex(x)[..., None])) < 1e-12

    group = InProcessCommGroup(size=2, cuda_aware=True, timeout=20.0)

    def worker(comm):
        r = comm.rank
        lm = m0 if r == 0 else m1
        gv = gv0 if r == 0 else gv1
        sub_raw = fxd.SubdomainMesh.from_predecomposed(lm, gv, rank=r, n_parts=2)
        sub = fxd.negotiate_subdomain_mesh(sub_raw, comm)
        ext_v = fxd.exterior_boundary_vertices(sub, comm)
        cfg = fxd.DistributedSolverConfig(
            backend="jax", method="cg", preconditioner="additive_schwarz", rtol=1e-12, atol=1e-14
        )
        dp = fxd.DistributedProblem.from_subdomain(
            sub,
            phys,
            comm=comm,
            n_components=1,
            dirichlet_bcs=[fx.DirichletBC(nodes=ext_v, value=u_ex)],
            bcs_are_global=False,
        )
        dsol = dp.solve(cfg)
        gsol = dsol.to_global_solution()

        dip = fxd.DistributedIncrementalProblem.from_subdomain(
            sub,
            phys,
            comm=comm,
            n_components=1,
            dirichlet_bcs=[fx.DirichletBC(nodes=ext_v, value=u_ex)],
            bcs_are_global=False,
        )
        dsol_inc = dip.solve(cfg)
        return (
            np.asarray(dsol.gather_u_flat()),
            float(dsol.l2_error(lambda x: u_ex(x)[..., None])),
            float(gsol.l2_error(lambda x: u_ex(x)[..., None])),
            np.asarray(dsol_inc.gather_u_flat()),
        )

    u_ref = np.asarray(sol_ref.u_flat)
    for u_d, err_d, err_g, u_inc in group.run_spmd(worker):
        assert err_d < 1e-10 and err_g < 1e-10
        np.testing.assert_allclose(u_d, u_ref, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(u_inc, u_ref, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("dim", [2, 3])
def test_c3_cross_rank_hp_hanging_boundary_nonpoly_simplices(dim: int) -> None:
    """2D TRIANGLE and 3D TETRAHEDRON cross-rank hp-hanging cuts (p_c=3 on Rank 0, p_f=2 on Rank 1)
    with smooth non-polynomial Dirichlet data on exterior boundaries (including hanging nodes on
    dOmega_D), verifying hanging-constraint priority over redundant Dirichlet clamping in both
    `from_problem` and `from_subdomain` across JAX and mock PETSc.
    """
    if dim == 2:
        left = fx.rectangle_tri(1, 1, bounds=((0.0, 1.0), (0.0, 1.0)), degree=1)
        right = fx.rectangle_tri(1, 1, bounds=((1.0, 2.0), (0.0, 1.0)), degree=1).refine(1)
    else:
        left = fx.box_tet(1, 1, 1, bounds=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), degree=1)
        right = fx.box_tet(1, 1, 1, bounds=((1.0, 2.0), (0.0, 1.0), (0.0, 1.0)), degree=1).refine(1)
    mesh = _merge_deg1_meshes(left, right).with_cell_degrees(
        [3] * left.n_cells + [2] * right.n_cells
    )

    cell_owner = np.concatenate(
        [
            np.where(
                mesh.vertices[cb.cells[:, : cb.cell_type.n_vertices]].mean(axis=1)[:, 0] < 1.0,
                0,
                1,
            )
            for cb in mesh.cell_blocks
        ]
    ).astype(np.int32)
    subs = fxd.subdomains_from_cell_partition(mesh, cell_owner, n_parts=2)

    phys = fx.HeatDiffusion(conductivity=1.3, dim=dim)
    bc_nonpoly = lambda x: jnp.sin(0.7 * x[:, 0]) * jnp.cos(0.9 * x[:, 1]) + (
        0.3 * x[:, 2] ** 3 if dim == 3 else 0.0
    )
    prob_ref = fx.Problem(
        fx.FunctionSpace(mesh, 1),
        phys,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, bc_nonpoly)],
        body_force=1.5,
    )
    sol_ref = prob_ref.solve(fx.SolverConfig(method="direct"))

    group = InProcessCommGroup(size=2, cuda_aware=True, timeout=25.0)
    mock_petsc = create_mock_petsc_world(group)

    def worker(comm):
        r = comm.rank
        dp_prob = fxd.DistributedProblem.from_problem(prob_ref, comm=comm, decomposition=subs)
        s_prob = dp_prob.solve(
            fxd.DistributedSolverConfig(
                backend="jax", method="gmres", preconditioner="ras", rtol=1e-12, atol=1e-14
            )
        )

        sub = fxd.negotiate_subdomain_mesh(subs[r], comm)
        ext_v = fxd.exterior_boundary_vertices(sub, comm)
        dp_sub = fxd.DistributedProblem.from_subdomain(
            sub,
            phys,
            comm=comm,
            n_components=1,
            dirichlet_bcs=[fx.DirichletBC(nodes=ext_v, value=bc_nonpoly)],
            body_force=1.5,
            bcs_are_global=False,
        )
        assert len(dp_sub.space.hanging_constraints) == len(prob_ref.space.hanging_constraints) > 0
        s_jax = dp_sub.solve(
            fxd.DistributedSolverConfig(
                backend="jax", method="cg", preconditioner="additive_schwarz", rtol=1e-12, atol=1e-14
            )
        )
        s_petsc = dp_sub.solve(
            fxd.DistributedSolverConfig(
                backend="petsc",
                method="cg",
                preconditioner="jacobi",
                rtol=1e-12,
                atol=1e-14,
                max_iter=800,
                petsc_module=mock_petsc[r],
            )
        )
        return (
            np.asarray(s_prob.gather_u_flat()),
            np.asarray(s_jax.gather_u_flat()),
            np.asarray(s_petsc.gather_u_flat()),
        )

    u_ref = np.asarray(sol_ref.u_flat)
    for up, uj, upetsc in group.run_spmd(worker):
        np.testing.assert_allclose(up, u_ref, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(uj, u_ref, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(upetsc, u_ref, rtol=1e-9, atol=1e-10)


def test_c3_single_corner_simplex_vs_inter_rank_hanging_cut_2d_and_3d() -> None:
    """Verify `_true_exterior_facets_and_global_vertices`, `exterior_boundary_facet_blocks`,
    and `exterior_boundary_vertices` when Rank 0 owns a single corner simplex whose interior
    facet is non-conformingly refined on Rank 1.
    """
    # 2D: single corner triangle on Rank 0 vs 4 refined child triangles on Rank 1
    am2 = fx.AdaptiveMesh(fx.rectangle_tri(1, 1, degree=2))
    d2 = am2.adapt(refine_cells=[1], balance=False)
    m2 = d2.mesh
    ow2 = np.array(
        [0 if i not in d2.refined_parent_to_children[1] else 1 for i in range(m2.n_cells)],
        dtype=np.int32,
    )
    subs2 = fxd.subdomains_from_cell_partition(m2, ow2, n_parts=2)

    # 3D: single corner tetrahedron on Rank 0 vs 8 refined child tetrahedra on Rank 1
    verts3 = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    cells3 = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int32)
    am3 = fx.AdaptiveMesh(fx.Mesh(verts3, cells3, fx.CellType.TETRAHEDRON, degree=1).to_degree(2))
    d3 = am3.adapt(refine_cells=[1], balance=False)
    m3 = d3.mesh
    ow3 = np.array(
        [0 if i not in d3.refined_parent_to_children[1] else 1 for i in range(m3.n_cells)],
        dtype=np.int32,
    )
    subs3 = fxd.subdomains_from_cell_partition(m3, ow3, n_parts=2)

    group = InProcessCommGroup(size=2, cuda_aware=True, timeout=15.0)
    for exp_r0_facets, m_g, subs_g in [(2, m2, subs2), (3, m3, subs3)]:
        assert subs_g[0].mesh.n_cells == 1
        ref_f = sum(fb.n_facets for fb in m_g.boundary_facet_blocks())
        ref_v = set(
            np.unique(np.concatenate([fb.facets.ravel() for fb in m_g.boundary_facet_blocks()])).tolist()
        )

        def worker(comm):
            sub = fxd.negotiate_subdomain_mesh(subs_g[comm.rank], comm)
            fbs = fxd.exterior_boundary_facet_blocks(sub, comm)
            evs = fxd.exterior_boundary_vertices(sub, comm)
            return sum(fb.n_facets for fb in fbs), set(sub.global_vertex_ids[evs].tolist())

        outs = group.run_spmd(worker)
        assert outs[0][0] == exp_r0_facets
        assert sum(x[0] for x in outs) == ref_f
        assert (outs[0][1] | outs[1][1]) == ref_v


# ---------------------------------------------------------------------------
# 2. 3-Rank SPMD Collective Lockstep Under Asymmetric Rank DoF Changes
# ---------------------------------------------------------------------------


def test_c3_jetsci_lockstep_update_incremental_and_remainder_blocks() -> None:
    """3-rank SPMD lockstep test on `DistributedAdditiveSchwarzPreconditioner.update_incremental`
    (overlap=1 with constrained_mask and asymmetric overlap_changed=(True, None, False)) and
    `DistributedBlockJacobiPreconditioner.update_incremental` with remainder DOFs (n_owned % 2 != 0).
    """
    n = 13
    A0_sc = sp.diags([np.full(n - 1, -1.0), np.full(n, 4.0), np.full(n - 1, -1.0)], [-1, 0, 1], shape=(n, n), format="csr")
    A1_lil = A0_sc.copy().tolil()
    A1_lil[1, 1] = 7.5  # Strictly inside Rank 0; Rank 1 & Rank 2 overlaps are 100% unchanged!
    A1_sc = A1_lil.tocsr()

    splits = [
        np.array([0, 1, 2, 3], dtype=np.int32),
        np.array([4, 5, 6, 7], dtype=np.int32),
        np.array([8, 9, 10, 11, 12], dtype=np.int32),
    ]
    halos = [
        np.array([4], dtype=np.int32),
        np.array([3, 8], dtype=np.int32),
        np.array([7], dtype=np.int32),
    ]
    g_mask = np.zeros(n, dtype=bool)
    g_mask[[0, 12]] = True

    group = InProcessCommGroup(size=3, cuda_aware=True, timeout=15.0)

    def worker(comm):
        r = comm.rank
        part = DistributedPartition.from_global_ids(splits[r], halos[r], n, comm)
        m_own = jnp.asarray(g_mask[splits[r]], dtype=jnp.bool_)
        A0 = DistributedCSRMatrix.from_global_csr(A0_sc, part, comm, include_overlap=True)
        A1 = DistributedCSRMatrix.from_global_csr(A1_sc, part, comm, include_overlap=True)

        p0 = DistributedAdditiveSchwarzPreconditioner.from_distributed_csr(
            A0, overlap=1, restricted=False, constrained_mask=m_own
        )
        ov_flag = True if r == 0 else (None if r == 1 else False)
        p1, n_reu, n_rec = p0.update_incremental(A1, constrained_mask=m_own, overlap_changed=ov_flag)
        z = p1.apply(jnp.ones((part.n_owned,), dtype=jnp.float64))

        bj0 = DistributedBlockJacobiPreconditioner.from_csr(A0, block_size=2, constrained_mask=m_own)
        ko = np.arange(part.n_owned // 2, dtype=np.int32) if r > 0 else np.array([1], dtype=np.int32)
        dirty = np.empty((0,), dtype=np.int32) if r > 0 else np.array([0], dtype=np.int32)
        bj1, bj_reu, bj_rec = bj0.update_incremental(A1, ko, ko, dirty, constrained_mask=m_own)
        zbj = bj1.apply(jnp.ones((part.n_owned,), dtype=jnp.float64))
        zbj_ref = DistributedBlockJacobiPreconditioner.from_csr(
            A1, block_size=2, constrained_mask=m_own
        ).apply(jnp.ones((part.n_owned,), dtype=jnp.float64))
        return (
            n_reu,
            n_rec,
            (p0.lu_factors is p1.lu_factors),
            np.asarray(z),
            bj_reu,
            bj_rec,
            np.asarray(zbj),
            np.asarray(zbj_ref),
        )

    for r, (n_reu, n_rec, same_lu, z, bj_reu, bj_rec, zbj, zbj_ref) in enumerate(group.run_spmd(worker)):
        assert np.all(np.isfinite(z))
        np.testing.assert_allclose(zbj, zbj_ref, rtol=1e-13, atol=1e-14)
        if r in (1, 2):
            assert n_reu == 1 and n_rec == 0 and same_lu
            assert bj_rec == 0 and bj_reu == splits[r].size // 2
        else:
            assert n_reu == 0 and n_rec == 1 and not same_lu


@pytest.mark.parametrize("prec_mode", ["additive_schwarz", "block_jacobi", "petsc"])
def test_c3_three_rank_asymmetric_incremental_enrichment_and_amr_lockstep(
    prec_mode: str,
) -> None:
    """3-rank (`size=3`) asymmetric `DistributedIncrementalProblem` where ONLY Rank 0 enriches
    an interior element and refines/coarsens an interior element far from Rank 2 (exercising
    `was_red` False -> True -> True -> False back to macro mesh), verifying zero deadlock,
    genuine preconditioner reuse on untouched Rank 2, and parity with single-process `femx`.
    """
    mesh = fx.rectangle_quad(9, 3, degree=1)
    cents = mesh.cell_centroids()
    owner = np.where(
        cents[:, 0] < 1.0 / 3.0, 0, np.where(cents[:, 0] < 2.0 / 3.0, 1, 2)
    ).astype(np.int32)
    dd = fxd.subdomains_from_cell_partition(mesh, owner, n_parts=3)

    r0_cells = np.flatnonzero(owner == 0)
    c_origin = int(r0_cells[np.argmin(cents[r0_cells, 0] + cents[r0_cells, 1])])

    phys = fx.LinearElasticity(E=100.0, nu=0.3, dim=2, formulation="plane_strain")
    bcs_fn = lambda m: [
        fx.DirichletBC.from_predicate(m, lambda x: x[:, 0] <= 1e-12, value=0.0),
        fx.DirichletBC.from_predicate(
            m, lambda x: x[:, 0] >= 1.0 - 1e-12, value=np.array([0.02, -0.01])
        ),
    ]
    bf_fn = lambda x: jnp.stack([0.5 * x[:, 0], -0.25 * x[:, 1]], axis=-1)
    bump_fn = lambda x: jnp.exp(-40.0 * jnp.sum(x**2, axis=-1))

    inc_enr_ref = fx.IncrementalProblem(mesh, phys, dirichlet_bcs_fn=bcs_fn, body_force=bf_fn)
    u0_ref = np.asarray(inc_enr_ref.solve(fx.SolverConfig(method="direct")).u_flat)
    inc_enr_ref.enrich_elements([c_origin], bump_fn, cell_local=True, multiply_by_bubble=True)
    u_enr1_ref = np.asarray(inc_enr_ref.solve(fx.SolverConfig(method="direct")).u_flat)
    inc_enr_ref.update_enrichment(
        fx.CustomEnrichment(bump_fn, elements=[c_origin], cell_local=False, multiply_by_bubble=False)
    )
    u_enr2_ref = np.asarray(inc_enr_ref.solve(fx.SolverConfig(method="direct")).u_flat)

    inc_amr_ref = fx.IncrementalProblem(mesh, phys, dirichlet_bcs_fn=bcs_fn, body_force=bf_fn)
    _ = inc_amr_ref.solve(fx.SolverConfig(method="direct"))
    d1 = inc_amr_ref.adapt(refine_cells=[c_origin], balance=True)
    u_a1_ref = np.asarray(inc_amr_ref.solve(fx.SolverConfig(method="direct")).u_flat)
    ch1 = np.asarray(d1.refined_parent_to_children[c_origin], dtype=np.int32)
    ch0 = int(ch1[np.argmin(inc_amr_ref.mesh.cell_centroids()[ch1].sum(axis=1))])
    d2 = inc_amr_ref.adapt(refine_cells=[ch0], balance=True)
    u_a2_ref = np.asarray(inc_amr_ref.solve(fx.SolverConfig(method="direct")).u_flat)
    inc_amr_ref.adapt(coarsen_cells=list(d2.refined_parent_to_children[ch0]), balance=True)
    u_a3_ref = np.asarray(inc_amr_ref.solve(fx.SolverConfig(method="direct")).u_flat)
    all_sib_ids = [cid for _, cids in inc_amr_ref.hierarchy.sibling_groups() for cid in cids]
    inc_amr_ref.adapt(coarsen_cells=all_sib_ids, balance=True)
    u_a4_ref = np.asarray(inc_amr_ref.solve(fx.SolverConfig(method="direct")).u_flat)

    prob0 = fx.Problem(
        fx.FunctionSpace(mesh, 2), phys, dirichlet_bcs=bcs_fn(mesh), body_force=bf_fn
    )
    group = InProcessCommGroup(size=3, cuda_aware=True, timeout=25.0)
    mock_petsc = create_mock_petsc_world(group)

    def worker(comm):
        r = comm.rank
        cfg = (
            fxd.DistributedSolverConfig(
                backend="petsc",
                method="cg",
                preconditioner="jacobi",
                rtol=1e-11,
                atol=1e-13,
                max_iter=800,
                petsc_module=mock_petsc[r],
            )
            if prec_mode == "petsc"
            else fxd.DistributedSolverConfig(
                backend="jax",
                method="cg",
                preconditioner=prec_mode,
                rtol=1e-11,
                atol=1e-13,
                max_iter=600,
            )
        )

        dip = fxd.DistributedIncrementalProblem.from_problem(prob0, comm=comm, decomposition=dd)
        s0 = dip.solve(cfg)
        lu0_id = (
            id(dip._anchor.preconditioner.lu_factors)
            if (prec_mode == "additive_schwarz" and dip._anchor and dip._anchor.preconditioner)
            else None
        )
        dip.enrich_elements(
            [c_origin], bump_fn, cell_local=True, multiply_by_bubble=True, elements_are_global=True
        )
        s1 = dip.solve(cfg)
        st1 = dip.local_reuse_stats
        lu1_id = (
            id(dip._anchor.preconditioner.lu_factors)
            if (prec_mode == "additive_schwarz" and dip._anchor and dip._anchor.preconditioner)
            else None
        )
        dip.update_enrichment(
            fx.CustomEnrichment(
                bump_fn, elements=[c_origin], cell_local=False, multiply_by_bubble=False
            ),
            elements_are_global=True,
        )
        s2 = dip.solve(cfg)
        st2 = dip.local_reuse_stats
        dip.destroy()

        dip_a = fxd.DistributedIncrementalProblem.from_problem(
            prob0, comm=comm, decomposition=dd, hierarchy=fx.AdaptiveMesh(mesh)
        )
        _ = dip_a.solve(cfg)
        da1 = dip_a.adapt(refine_cells=[c_origin], balance=True)
        sa1 = dip_a.solve(cfg)
        lu_a1_id = (
            id(dip_a._anchor.preconditioner.lu_factors)
            if (prec_mode == "additive_schwarz" and dip_a._anchor and dip_a._anchor.preconditioner)
            else None
        )
        d_ch1 = np.asarray(da1.refined_parent_to_children[c_origin], dtype=np.int32)
        d_ch0 = int(d_ch1[np.argmin(da1.mesh.cell_centroids()[d_ch1].sum(axis=1))])
        da2 = dip_a.adapt(refine_cells=[d_ch0], balance=True)
        sa2 = dip_a.solve(cfg)
        st_a2 = dip_a.local_reuse_stats
        lu_a2_id = (
            id(dip_a._anchor.preconditioner.lu_factors)
            if (prec_mode == "additive_schwarz" and dip_a._anchor and dip_a._anchor.preconditioner)
            else None
        )
        dip_a.adapt(coarsen_cells=list(da2.refined_parent_to_children[d_ch0]), balance=True)
        sa3 = dip_a.solve(cfg)
        d_sibs = [cid for _, cids in dip_a.hierarchy.sibling_groups() for cid in cids]
        dip_a.adapt(coarsen_cells=d_sibs, balance=True)
        sa4 = dip_a.solve(cfg)
        dip_a.destroy()

        return (
            np.asarray(s0.gather_u_flat()),
            np.asarray(s1.gather_u_flat()),
            np.asarray(s2.gather_u_flat()),
            st1,
            st2,
            (lu0_id == lu1_id and lu0_id is not None),
            np.asarray(sa1.gather_u_flat()),
            np.asarray(sa2.gather_u_flat()),
            np.asarray(sa3.gather_u_flat()),
            np.asarray(sa4.gather_u_flat()),
            st_a2,
            (lu_a1_id == lu_a2_id and lu_a1_id is not None),
        )

    for r, (u0, ue1, ue2, st1, st2, lu_enr, ua1, ua2, ua3, ua4, sta2, lu_amr) in enumerate(
        group.run_spmd(worker)
    ):
        np.testing.assert_allclose(u0, u0_ref, rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(ue1, u_enr1_ref, rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(ue2, u_enr2_ref, rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(ua1, u_a1_ref, rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(ua2, u_a2_ref, rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(ua3, u_a3_ref, rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(ua4, u_a4_ref, rtol=1e-8, atol=1e-9)
        if r == 2:
            assert st1.recomputed_elements == 0 and st1.reused_elements == 9
            assert st2.recomputed_elements == 0 and st2.reused_elements == 9
            if prec_mode == "additive_schwarz":
                assert st1.reused_preconditioner_blocks == 1 and st1.recomputed_preconditioner_blocks == 0
                assert lu_enr and lu_amr
                assert sta2.reused_preconditioner_blocks == 1 and sta2.recomputed_preconditioner_blocks == 0
            elif prec_mode == "block_jacobi":
                assert st1.reused_preconditioner_blocks > 0 and st1.recomputed_preconditioner_blocks == 0


# ---------------------------------------------------------------------------
# 3. Distributed Kelly/ZZ Estimators & Distributed XFEM Straddling Rank Cuts
# ---------------------------------------------------------------------------


def test_c3_distributed_estimators_stateful_physics_and_region_parity() -> None:
    """Verify `distributed_kelly_error_estimator` and `distributed_zz_error_estimator` read
    post-commit stateful constitutive flux (`is_stateful=True` single model and `RegionPhysics`)
    without advancing history state or crashing, matching single-process estimators.
    """
    mesh = fx.rectangle_quad(3, 2, degree=1).with_regions(
        {"left": lambda c: c[:, 0] < 0.5, "right": lambda c: c[:, 0] >= 0.5}
    )
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=1.2),
    ]
    bf = lambda x: 0.8 + 0.4 * jnp.sin(2.0 * x[:, 1])

    # (a) Single stateful PhysicsModel:
    phys_sf = _StatefulNonlinearDiffusion(k0=1.4, k_hist=0.35, dim=2)
    prob_sf = fx.Problem(fx.FunctionSpace(mesh, 1), phys_sf, dirichlet_bcs=bcs, body_force=bf)
    sol_sf = prob_sf.solve(fx.SolverConfig(nonlinear_rtol=1e-11, nonlinear_atol=1e-13))
    ek_sf_ref = np.asarray(fx.kelly_error_estimator(sol_sf, problem=prob_sf))
    ez_sf_ref = np.asarray(fx.zz_error_estimator(sol_sf))

    # (b) Mixed stateful + linear RegionPhysics:
    phys_reg = fx.RegionPhysics(
        mesh,
        {
            "left": _StatefulNonlinearDiffusion(k0=1.2, k_hist=0.5, dim=2),
            "right": fx.HeatDiffusion(conductivity=3.0, dim=2),
        },
    )
    prob_reg = fx.Problem(fx.FunctionSpace(mesh, 1), phys_reg, dirichlet_bcs=bcs, body_force=bf)
    sol_reg = prob_reg.solve(fx.SolverConfig(nonlinear_rtol=1e-11, nonlinear_atol=1e-13))
    ek_reg_ref = np.asarray(fx.kelly_error_estimator(sol_reg, problem=prob_reg))
    ez_reg_ref = np.asarray(fx.zz_error_estimator(sol_reg))

    group = InProcessCommGroup(size=2, cuda_aware=True, timeout=20.0)

    def worker(comm):
        ncfg = fxd.DistributedSolverConfig(
            nonlinear_rtol=1e-11, nonlinear_atol=1e-13, rtol=1e-12, atol=1e-14
        )
        dp_sf = fxd.DistributedProblem.from_problem(prob_sf, comm=comm)
        dsol_sf = dp_sf.solve(ncfg)
        ek_sf = np.asarray(
            fxd.distributed_kelly_error_estimator(dsol_sf, problem=dp_sf, return_global=True)
        )
        ez_sf = np.asarray(fxd.distributed_zz_error_estimator(dsol_sf, return_global=True))

        dp_reg = fxd.DistributedProblem.from_problem(prob_reg, comm=comm)
        dsol_reg = dp_reg.solve(ncfg)
        ek_reg = np.asarray(
            fxd.distributed_kelly_error_estimator(dsol_reg, problem=dp_reg, return_global=True)
        )
        ez_reg = np.asarray(fxd.distributed_zz_error_estimator(dsol_reg, return_global=True))
        return ek_sf, ez_sf, ek_reg, ez_reg

    for ek_sf, ez_sf, ek_reg, ez_reg in group.run_spmd(worker):
        np.testing.assert_allclose(ek_sf, ek_sf_ref, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(ez_sf, ez_sf_ref, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(ek_reg, ek_reg_ref, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(ez_reg, ez_reg_ref, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize(
    "dim,kind",
    [
        (2, "tri"),
        (3, "hex"),
        (3, "tet"),
    ],
)
def test_c3_distributed_kelly_inter_rank_hanging_cuts_and_dirichlet_exclusion(
    dim: int, kind: str
) -> None:
    """Verify `distributed_kelly_error_estimator` matches single-process `kelly_error_estimator`
    to rtol <= 1e-10 across conforming and non-conforming hanging inter-rank cuts while strictly
    excluding clamped Dirichlet boundary facets even if passed in `neumann_bcs`.
    """
    if kind == "tri":
        am = fx.AdaptiveMesh(fx.rectangle_tri(3, 3, degree=2))
        delta = am.adapt(refine_cells=[0, 4], balance=True)
    elif kind == "hex":
        am = fx.AdaptiveMesh(fx.box_hex(2, 2, 1, degree=1))
        delta = am.adapt(refine_cells=[0], balance=True)
    else:
        am = fx.AdaptiveMesh(fx.box_tet(2, 1, 1, degree=1))
        delta = am.adapt(refine_cells=[0], balance=True)

    mesh = delta.mesh
    child_set = {int(c) for ch in delta.refined_parent_to_children.values() for c in ch}
    owner = np.array(
        [1 + (i % 2) if i in child_set else 0 for i in range(mesh.n_cells)], dtype=np.int32
    )
    subs = fxd.subdomains_from_cell_partition(mesh, owner, n_parts=3)

    phys = fx.HeatDiffusion(conductivity=1.7, dim=dim)
    bcs = [
        fx.DirichletBC.from_predicate(
            mesh, lambda x: x[:, 0] <= 1e-12, value=lambda x: 0.5 * x[:, 1]
        ),
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 1] <= 1e-12, value=0.0),
    ]
    nbcs = [
        fx.NeumannBC.on_boundary(mesh, lambda mid: mid[:, 0] >= 1.0 - 1e-12, value=1.25),
        # Deliberate NeumannBC on clamped x=0 Dirichlet boundary: must be excluded identically!
        fx.NeumannBC.on_boundary(mesh, lambda mid: mid[:, 0] <= 1e-12, value=999.0),
    ]
    bf = lambda x: jnp.sin(2.0 * x[:, 0]) + jnp.cos(1.5 * x[:, 1])

    prob_ref = fx.Problem(
        fx.FunctionSpace(mesh, 1, hierarchy=am),
        phys,
        dirichlet_bcs=bcs,
        neumann_bcs=nbcs,
        body_force=bf,
    )
    sol_ref = prob_ref.solve(fx.SolverConfig(method="direct"))
    eta_ref = np.asarray(fx.kelly_error_estimator(sol_ref, problem=prob_ref))

    group = InProcessCommGroup(size=3, cuda_aware=True, timeout=20.0)

    def worker(comm):
        dp = fxd.DistributedProblem.from_problem(prob_ref, comm=comm, decomposition=subs)
        dsol = dp.solve(
            fxd.DistributedSolverConfig(
                method="cg", preconditioner="additive_schwarz", rtol=1e-13, atol=1e-15
            )
        )
        return np.asarray(
            fxd.distributed_kelly_error_estimator(dsol, problem=dp, return_global=True)
        )

    for eta_d in group.run_spmd(worker):
        np.testing.assert_allclose(eta_d, eta_ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("dim", [2, 3])
def test_c3_distributed_xfem_sliver_cuts_nitsche_and_ridge_across_rank_cuts(
    dim: int,
) -> None:
    """Verify distributed XFEM (`HeavisideEnrichment` + `NitscheInterfaceContribution` and
    `RidgeEnrichment(mode='abs')` + `BimaterialPhysics`) when level-set Gamma intersects the
    inter-rank partition boundary AND passes within 1e-8*h of shared inter-rank vertices,
    matching single-process `XFEMProblem` across `from_problem` and `from_subdomain` (JAX & PETSc).
    """
    mesh = fx.rectangle_quad(4, 4, degree=1) if dim == 2 else fx.box_hex(2, 2, 2, degree=1)
    owner = np.where(mesh.cell_centroids()[:, 0] < 0.5, 0, 1).astype(np.int32)
    subs = fxd.subdomains_from_cell_partition(mesh, owner, n_parts=2)

    n_raw = np.array([0.42, 0.91, -0.27][:dim], dtype=np.float64)
    n_unit = n_raw / np.linalg.norm(n_raw)
    pt_sliver = np.array([0.5 + 1e-8, 0.5 - 0.3e-8, 0.5 + 0.2e-8][:dim], dtype=np.float64)
    ls_sliver = fx.HyperplaneLevelSet(point=pt_sliver, normal=n_unit)

    phys = fx.HeatDiffusion(conductivity=2.0, dim=dim)
    xsp_h = fx.XFEMSpace(
        mesh, n_components=1, enrichments=[fx.HeavisideEnrichment(ls_sliver)], level_set=ls_sliver
    )
    nit_ref = fx.NitscheInterfaceContribution(
        xsp_h, phys, value=lambda x: 1.5 + 0.4 * x[:, 0], penalty=100.0
    )
    bc_val_h = lambda x: jnp.where(
        ls_sliver.evaluate(x) < 0.0,
        0.2 * x[:, 0],
        1.5 + 0.4 * x[:, 0] + 0.3 * ls_sliver.evaluate(x),
    )
    xprob_h = fx.XFEMProblem(
        xsp_h,
        phys,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, bc_val_h)],
        body_force=1.0,
        contributions=[nit_ref],
    )
    sol_h_ref = xprob_h.solve(fx.SolverConfig(method="direct"))

    bimat = fx.BimaterialPhysics(
        fx.HeatDiffusion(1.2, dim=dim), fx.HeatDiffusion(6.5, dim=dim), ls_sliver
    )
    xsp_abs = fx.XFEMSpace(
        mesh,
        n_components=1,
        enrichments=[fx.RidgeEnrichment(ls_sliver, mode="abs")],
        level_set=ls_sliver,
    )
    bc_val_r = lambda x: jnp.where(
        ls_sliver.evaluate(x) < 0.0, ls_sliver.evaluate(x) / 1.2, ls_sliver.evaluate(x) / 6.5
    )
    xprob_abs = fx.XFEMProblem(
        xsp_abs, bimat, dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, bc_val_r)]
    )
    sol_abs_ref = xprob_abs.solve(fx.SolverConfig(method="direct"))

    group = InProcessCommGroup(size=2, cuda_aware=True, timeout=25.0)
    mock_petsc = create_mock_petsc_world(group)

    def worker(comm):
        r = comm.rank
        sub = fxd.negotiate_subdomain_mesh(subs[r], comm)
        ext_v = fxd.exterior_boundary_vertices(sub, comm)

        dp_h_prob = fxd.DistributedXFEMProblem.from_problem(xprob_h, comm=comm, decomposition=subs)
        sh_prob = dp_h_prob.solve(
            fxd.DistributedSolverConfig(
                backend="jax", method="gmres", preconditioner="ras", rtol=1e-12, atol=1e-14
            )
        )

        dxsp_h = fxd.DistributedXFEMSpace(
            sub, comm, n_components=1, enrichments=[fx.HeavisideEnrichment(ls_sliver)], level_set=ls_sliver
        )
        nit_loc = fx.NitscheInterfaceContribution(
            dxsp_h.local_space, phys, value=lambda x: 1.5 + 0.4 * x[:, 0], penalty=100.0
        )
        dp_h_sub = fxd.DistributedXFEMProblem(
            dxsp_h,
            phys,
            dirichlet_bcs=[fx.DirichletBC(nodes=ext_v, value=bc_val_h)],
            body_force=1.0,
            contributions=[nit_loc],
            bcs_are_global=False,
            contributions_are_global=False,
        )
        sh_sub_petsc = dp_h_sub.solve(
            fxd.DistributedSolverConfig(
                backend="petsc",
                method="gmres",
                preconditioner="jacobi",
                rtol=1e-12,
                atol=1e-14,
                max_iter=1000,
                petsc_module=mock_petsc[r],
            )
        )

        dxsp_abs = fxd.DistributedXFEMSpace(
            sub,
            comm,
            n_components=1,
            enrichments=[fx.RidgeEnrichment(ls_sliver, mode="abs")],
            level_set=ls_sliver,
        )
        dp_abs_sub = fxd.DistributedXFEMProblem(
            dxsp_abs,
            bimat,
            dirichlet_bcs=[fx.DirichletBC(nodes=ext_v, value=bc_val_r)],
            bcs_are_global=False,
        )
        s_abs = dp_abs_sub.solve(
            fxd.DistributedSolverConfig(
                backend="jax", method="cg", preconditioner="additive_schwarz", rtol=1e-12, atol=1e-14
            )
        )
        return (
            np.asarray(sh_prob.gather_u_flat()),
            np.asarray(sh_sub_petsc.gather_u_flat()),
            np.asarray(s_abs.gather_u_flat()),
        )

    for uh_p, uh_s, u_abs in group.run_spmd(worker):
        np.testing.assert_allclose(uh_p, np.asarray(sol_h_ref.u_flat), rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(uh_s, np.asarray(sol_h_ref.u_flat), rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(u_abs, np.asarray(sol_abs_ref.u_flat), rtol=1e-8, atol=1e-9)
