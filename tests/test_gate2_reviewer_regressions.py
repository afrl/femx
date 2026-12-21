"""Black-box regression tests for Stage 3 Gate 2 Reviewer findings (R3–R6).

Covers:
1. XFEMProblem inhomogeneous InterfaceJumpContribution & NitscheInterfaceContribution
   parity across operator='csr' vs operator='matrix_free' and runtime params/contrib_params (R3 #1).
2. FieldOutput.cell_values on XFEMSpace matching canonical mesh cell order 0..E_total-1 (R3 #3).
3. IncrementalProblem.adapt() with explicit partial-segment DirichletBC & NeumannBC (R4 #1).
4. IncrementalProblem.from_problem(xprob) without 2x interface double-registration and
   inc.assemble_system() before inc.solve() after inc.adapt() (R4 #2 & #3).
5. kelly_error_estimator vanishing on exact quadratic solutions when NeumannBC has reversed
   facet orientation [b, a] or degree-1 corner facets on a degree-2 FunctionSpace (R4 #4).
6. distributed_kelly_error_estimator on cut DistributedXFEMSpace, plus DistributedIncrementalProblem
   CustomEnrichment (level_sets == ()) across adapt(), enrich(..., append=True) reuse, and
   adapt() updating reuse_stats (R5 #2 & R6 #2, #3, #4, #6).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
import femx.distributed as fxd
from jetsci.distributed import InProcessCommGroup


# ---------------------------------------------------------------------------
# 1. R3 #1: XFEM CSR vs Matrix-Free & Runtime `params` / `contrib_params`
# ---------------------------------------------------------------------------


def test_r3_1_xfem_interface_jump_and_nitsche_csr_vs_matrix_free_and_runtime_params() -> None:
    mesh = fx.rectangle_quad(4, 4, degree=1)
    n_vec = np.array([1.0, 0.25], dtype=np.float64)
    n_vec /= np.linalg.norm(n_vec)
    p0 = np.array([0.47, 0.51], dtype=np.float64)
    ls = fx.HyperplaneLevelSet(point=p0, normal=n_vec)

    # (A) Inhomogeneous InterfaceJumpContribution (nonzero jump_value AND nonzero flux_jump):
    phys_a = fx.HeatDiffusion(conductivity=1.5, dim=2)
    xsp_a = fx.XFEMSpace(mesh, n_components=1, enrichments=[fx.HeavisideEnrichment(ls)], level_set=ls)
    jc = fx.InterfaceJumpContribution(
        xsp_a,
        phys_a,
        jump_value=lambda x: 1.35 + 0.4 * x[:, 1],
        flux_jump=lambda x: 0.65 - 0.2 * x[:, 0],
        penalty=90.0,
        enforce_jump=True,
    )
    bc_a = fx.DirichletBC.on_boundary(mesh, value=lambda x: 0.3 * x[:, 0] - 0.15 * x[:, 1])
    xprob_a = fx.XFEMProblem(xsp_a, phys_a, dirichlet_bcs=[bc_a], contributions=[jc])

    sol_a_dir = xprob_a.solve(fx.SolverConfig(method="direct"))
    sol_a_csr = xprob_a.solve(
        fx.SolverConfig(method="gmres", preconditioner="jacobi", operator="csr", rtol=1e-11, atol=1e-13, max_iter=600)
    )
    sol_a_mf = xprob_a.solve(
        fx.SolverConfig(method="gmres", preconditioner="none", operator="matrix_free", rtol=1e-11, atol=1e-13, max_iter=600)
    )
    np.testing.assert_allclose(sol_a_csr.u_flat, sol_a_dir.u_flat, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(sol_a_mf.u_flat, sol_a_dir.u_flat, rtol=1e-9, atol=1e-10)

    # Runtime `params` + `contrib_params` override must match a fresh XFEMProblem with k=3.2, penalty=140.0:
    k_override = jnp.asarray(3.2, dtype=jnp.float64)
    cp_override = tuple(
        {"physics": k_override, "penalty": jnp.asarray(140.0, dtype=jnp.float64)}
        for _ in xprob_a.contributions
    )
    sol_a_override_csr = xprob_a.solve(
        fx.SolverConfig(method="gmres", preconditioner="jacobi", operator="csr", rtol=1e-11, atol=1e-13, max_iter=600),
        params=k_override,
        contrib_params=cp_override,
    )
    sol_a_override_mf = xprob_a.solve(
        fx.SolverConfig(method="gmres", preconditioner="none", operator="matrix_free", rtol=1e-11, atol=1e-13, max_iter=600),
        params=k_override,
        contrib_params=cp_override,
    )
    phys_a2 = fx.HeatDiffusion(conductivity=3.2, dim=2)
    jc2 = fx.InterfaceJumpContribution(
        xsp_a,
        phys_a2,
        jump_value=lambda x: 1.35 + 0.4 * x[:, 1],
        flux_jump=lambda x: 0.65 - 0.2 * x[:, 0],
        penalty=140.0,
        enforce_jump=True,
    )
    sol_a_ref2 = fx.XFEMProblem(xsp_a, phys_a2, dirichlet_bcs=[bc_a], contributions=[jc2]).solve(
        fx.SolverConfig(method="direct")
    )
    np.testing.assert_allclose(sol_a_override_csr.u_flat, sol_a_ref2.u_flat, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(sol_a_override_mf.u_flat, sol_a_ref2.u_flat, rtol=1e-9, atol=1e-10)

    # (B) Inhomogeneous NitscheInterfaceContribution (u = g_Gamma on Gamma):
    g_nitsche = lambda x: 1.4 + 0.5 * x[:, 0] - 0.25 * x[:, 1]
    xsp_b = fx.XFEMSpace(mesh, n_components=1, enrichments=[fx.RidgeEnrichment(ls, mode="moes")], level_set=ls)
    nc = fx.NitscheInterfaceContribution(xsp_b, phys_a, value=g_nitsche, penalty=90.0, side="both")
    bc_b = fx.DirichletBC.on_boundary(mesh, value=g_nitsche)
    xprob_b = fx.XFEMProblem(xsp_b, phys_a, dirichlet_bcs=[bc_b], contributions=[nc])

    sol_b_dir = xprob_b.solve(fx.SolverConfig(method="direct"))
    sol_b_mf = xprob_b.solve(
        fx.SolverConfig(method="gmres", preconditioner="none", operator="matrix_free", rtol=1e-11, atol=1e-13, max_iter=600)
    )
    assert float(sol_b_dir.l2_error(lambda x: g_nitsche(x)[..., None])) < 1e-11
    np.testing.assert_allclose(sol_b_mf.u_flat, sol_b_dir.u_flat, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# 2. R3 #3: `FieldOutput.cell_values` on `XFEMSpace` Matches Mesh Cell Order
# ---------------------------------------------------------------------------


def test_r3_3_xfem_field_output_cell_values_matches_canonical_mesh_cell_order() -> None:
    mesh = fx.rectangle_quad(4, 3, degree=2)
    ls = fx.HyperplaneLevelSet(point=np.array([0.48, 0.52]), normal=np.array([1.0, -0.35]))
    k_cond = 2.0
    phys = fx.HeatDiffusion(conductivity=k_cond, dim=2)
    # Exact u(x, y) = x^2 + 0.5 y^2 => -div(k grad u) = -k*(2 + 1) = -3*k;
    # heat_flux q = -k grad(u) = (-2*k*x, -k*y) is linear, so cell average on rectangle K_e
    # equals exact (-2*k*centroid_x, -k*centroid_y) at every mesh cell index e = 0..E-1!
    u_ex = lambda x: x[:, 0] ** 2 + 0.5 * (x[:, 1] ** 2)
    xsp = fx.XFEMSpace(mesh, n_components=1, enrichments=[fx.RidgeEnrichment(ls, mode="moes")], level_set=ls)
    assert len(xsp.batches) >= 2, "Expected distinct uncut and cut XFEM batches"

    xprob = fx.XFEMProblem(
        xsp,
        phys,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, value=u_ex)],
        body_force=-3.0 * k_cond,
    )
    sol = xprob.solve(fx.SolverConfig(method="direct"))
    cv = np.asarray(sol.compute_derived("heat_flux").cell_values)
    assert cv.shape == (mesh.n_cells, 2)

    centroids = mesh.cell_centroids()
    expected_cv = np.stack([-2.0 * k_cond * centroids[:, 0], -k_cond * centroids[:, 1]], axis=-1)
    np.testing.assert_allclose(cv, expected_cv, rtol=1e-10, atol=1e-11)


# ---------------------------------------------------------------------------
# 3. R4 #1: `IncrementalProblem.adapt()` Partial-Segment Dirichlet & Neumann BCs
# ---------------------------------------------------------------------------


def test_r4_1_incremental_adapt_partial_segment_dirichlet_and_neumann_bcs() -> None:
    mesh = fx.rectangle_quad(4, 4, degree=1)
    phys = fx.HeatDiffusion(conductivity=1.4, dim=2)
    rhs_fn = lambda x: 1.0 + 0.4 * jnp.sin(jnp.pi * x[:, 0])

    def make_partial_bcs(m: fx.Mesh) -> tuple[fx.DirichletBC, fx.NeumannBC]:
        # Partial Dirichlet segment: strictly bottom half of left edge (x == 0, 0 <= y <= 0.5)
        d_nodes = m.locate_vertices(lambda x: (np.abs(x[:, 0]) < 1e-10) & (x[:, 1] <= 0.5 + 1e-10))
        dbc = fx.DirichletBC(nodes=d_nodes, value=lambda x: 0.4 + 0.8 * x[:, 1])
        # Partial Neumann segment: strictly top half of right edge (x == 1, 0.5 <= y <= 1.0)
        bf = m.boundary_facets()
        f_mid = m.vertices[bf].mean(axis=1)
        sel = (np.abs(f_mid[:, 0] - 1.0) < 1e-10) & (f_mid[:, 1] >= 0.5 - 1e-10)
        nbc = fx.NeumannBC("boundary", value=lambda x: 1.7 + 0.5 * x[:, 1], facets=bf[sel])
        return dbc, nbc

    dbc0, nbc0 = make_partial_bcs(mesh)
    # Deliberately omit `dirichlet_bcs_fn` and `neumann_bcs_fn` to test automatic partial-BC remapping!
    inc = fx.IncrementalProblem(mesh, phys, dirichlet_bcs=[dbc0], neumann_bcs=[nbc0], body_force=rhs_fn)
    _ = inc.solve(fx.SolverConfig(method="direct"))

    # Refine both bottom-left cell (splits partial Dirichlet segment) and top-right cell (splits partial Neumann segment):
    cc = mesh.cell_centroids()
    c_bl = int(np.argmin(cc[:, 0] + cc[:, 1]))
    c_tr = int(np.argmax(cc[:, 0] + cc[:, 1]))
    inc.adapt(refine_cells=[c_bl, c_tr], balance=True)
    sol_inc = inc.solve(fx.SolverConfig(method="direct"))

    dbc_ref, nbc_ref = make_partial_bcs(inc.mesh)
    sol_ref = fx.Problem(
        fx.FunctionSpace(inc.mesh, n_components=1, hierarchy=inc.hierarchy),
        phys,
        dirichlet_bcs=[dbc_ref],
        neumann_bcs=[nbc_ref],
        body_force=rhs_fn,
    ).solve(fx.SolverConfig(method="direct"))
    np.testing.assert_allclose(sol_inc.u_flat, sol_ref.u_flat, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# 4. R4 #2 & #3: `from_problem(xprob)` Interface Dedup & `assemble_system()` After `adapt()`
# ---------------------------------------------------------------------------


def test_r4_2_and_3_incremental_from_xfem_problem_no_double_jump_and_assemble_before_solve() -> None:
    # (A) R4 #2: `IncrementalProblem.from_problem(xprob)` must NOT double-register InterfaceJumpContribution
    mesh = fx.rectangle_quad(4, 4, degree=1)
    ls = fx.HyperplaneLevelSet(point=np.array([0.46, 0.5]), normal=np.array([1.0, 0.2]))
    phys = fx.HeatDiffusion(conductivity=1.6, dim=2)
    xsp = fx.XFEMSpace(mesh, n_components=1, enrichments=[fx.HeavisideEnrichment(ls)], level_set=ls)
    jc = fx.InterfaceJumpContribution(xsp, phys, jump_value=1.5, flux_jump=0.9, penalty=85.0, enforce_jump=True)
    xprob = fx.XFEMProblem(
        xsp,
        phys,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, value=lambda x: 0.25 * x[:, 0])],
        body_force=0.7,
        contributions=[jc],
    )
    sol_x_ref = xprob.solve(fx.SolverConfig(method="direct"))

    inc_x = fx.IncrementalProblem.from_problem(xprob)
    sol_x_inc = inc_x.solve(fx.SolverConfig(method="direct"))
    np.testing.assert_allclose(sol_x_inc.u_flat, sol_x_ref.u_flat, rtol=1e-10, atol=1e-11)

    # (B) R4 #3: Calling `inc.assemble_system()` BEFORE `inc.solve()` right after `inc.adapt(...)`
    bcs_fn = lambda m: [fx.DirichletBC.on_boundary(m, value=lambda x: 0.35 * x[:, 0] - 0.1 * x[:, 1])]
    inc = fx.IncrementalProblem(mesh, phys, dirichlet_bcs_fn=bcs_fn, body_force=1.2)
    _ = inc.solve(fx.SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13))
    inc.adapt(refine_cells=[0], balance=True)

    K_inc, rhs_inc = inc.assemble_system()
    sol_after = inc.solve(fx.SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13))

    prob_ref = fx.Problem(
        fx.FunctionSpace(inc.mesh, n_components=1, hierarchy=inc.hierarchy),
        phys,
        dirichlet_bcs=bcs_fn(inc.mesh),
        body_force=1.2,
    )
    K_ref, rhs_ref = prob_ref.assemble_system()
    sol_ref = prob_ref.solve(fx.SolverConfig(method="direct"))
    np.testing.assert_allclose(rhs_inc, rhs_ref, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(K_inc.todense(), K_ref.todense(), rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(sol_after.u_flat, sol_ref.u_flat, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# 5. R4 #4: `kelly_error_estimator` on Reversed & Degree-1 Neumann Facets on Degree-2 Space
# ---------------------------------------------------------------------------


def test_r4_4_kelly_estimator_vanishes_on_reversed_and_deg1_neumann_facets_deg2_space() -> None:
    mesh2 = fx.rectangle_quad(3, 3, degree=2)
    k_cond = 1.8
    phys = fx.HeatDiffusion(conductivity=k_cond, dim=2)
    # Exact harmonic quadratic u(x, y) = 0.6 x^2 - 0.6 y^2 + 0.25 x - 0.1 y + 1.0 (Laplacian == 0):
    u_ex = lambda x: 0.6 * (x[:, 0] ** 2) - 0.6 * (x[:, 1] ** 2) + 0.25 * x[:, 0] - 0.1 * x[:, 1] + 1.0
    # On right boundary x == 1 (outward normal n = (+1, 0)): k * du/dx(1, y) = k * (1.2 + 0.25) = 1.45 * k
    g_right = 1.45 * k_cond

    d_nodes = mesh2.locate_vertices(
        lambda x: (np.abs(x[:, 0]) < 1e-10) | (np.abs(x[:, 1]) < 1e-10) | (np.abs(x[:, 1] - 1.0) < 1e-10)
    )
    dbc = fx.DirichletBC(nodes=d_nodes, value=u_ex)
    bf2 = mesh2.boundary_facets()
    right_mask = np.all(np.abs(mesh2.vertices[bf2][:, :, 0] - 1.0) < 1e-10, axis=1)
    right_f_deg2 = bf2[right_mask]  # shape (3, 3): [c0, c1, mid]

    facet_variants = [
        right_f_deg2[:, [1, 0, 2]],  # reversed degree-2 facets [b, a, mid]
        right_f_deg2[:, :2],          # degree-1 corner-only facets [a, b] on degree-2 space
        right_f_deg2[:, [1, 0]],      # reversed degree-1 corner-only facets [b, a] on degree-2 space
    ]
    sp2 = fx.FunctionSpace(mesh2, n_components=1)
    for f_var in facet_variants:
        prob = fx.Problem(sp2, phys, dirichlet_bcs=[dbc], neumann_bcs=[fx.NeumannBC("boundary", value=g_right, facets=f_var)])
        sol = prob.solve(fx.SolverConfig(method="direct"))
        assert float(sol.l2_error(lambda x: u_ex(x)[..., None])) < 1e-12
        eta = np.asarray(fx.kelly_error_estimator(sol, problem=prob))
        assert eta.shape == (mesh2.n_cells,)
        assert float(np.max(np.abs(eta))) < 1e-11


# ---------------------------------------------------------------------------
# 6. R5 #2 & R6 #2, #3, #4, #6: Distributed Kelly on Cut XFEM & DistributedIncremental Fixes
# ---------------------------------------------------------------------------


def test_r5_2_distributed_kelly_estimator_on_cut_distributed_xfem_space() -> None:
    mesh = fx.rectangle_quad(4, 3, degree=1)
    n_vec = np.array([1.0, 0.3], dtype=np.float64)
    n_vec /= np.linalg.norm(n_vec)
    p0 = np.array([0.48, 0.49], dtype=np.float64)
    ls = fx.HyperplaneLevelSet(point=p0, normal=n_vec)
    p0_j, n_j = jnp.asarray(p0), jnp.asarray(n_vec)

    k_neg, k_pos = 1.0, 5.0
    u_bimat = lambda x: jnp.where(
        jnp.sum((x - p0_j) * n_j, axis=-1) < 0.0,
        jnp.sum((x - p0_j) * n_j, axis=-1) / k_neg,
        jnp.sum((x - p0_j) * n_j, axis=-1) / k_pos,
    )
    bimat = fx.BimaterialPhysics(fx.HeatDiffusion(k_neg, dim=2), fx.HeatDiffusion(k_pos, dim=2), ls)
    xsp = fx.XFEMSpace(mesh, n_components=1, enrichments=[fx.RidgeEnrichment(ls, mode="moes")], level_set=ls)
    xprob_patch = fx.XFEMProblem(
        xsp, bimat, dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, value=lambda x: u_bimat(jnp.asarray(x, dtype=jnp.float64)))]
    )
    xprob_curved = fx.XFEMProblem(
        xsp,
        bimat,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, value=0.0)],
        body_force=lambda x: 1.5 + jnp.sin(jnp.pi * x[:, 0]),
    )
    sol_curved_ref = xprob_curved.solve(fx.SolverConfig(method="direct"))
    eta_curved_ref = np.asarray(fx.kelly_error_estimator(sol_curved_ref, problem=xprob_curved))

    group = InProcessCommGroup(size=2, cuda_aware=True)
    dcfg = fxd.DistributedSolverConfig(backend="jax", method="gmres", preconditioner="ras", rtol=1e-11, atol=1e-13, max_iter=500)

    def worker(comm):
        dp_patch = fxd.DistributedXFEMProblem.from_problem(xprob_patch, comm=comm)
        dsol_patch = dp_patch.solve(dcfg)
        eta_patch = np.asarray(fxd.distributed_kelly_error_estimator(dsol_patch, problem=dp_patch, return_global=True))

        dp_curv = fxd.DistributedXFEMProblem.from_problem(xprob_curved, comm=comm)
        dsol_curv = dp_curv.solve(dcfg)
        eta_curv = np.asarray(fxd.distributed_kelly_error_estimator(dsol_curv, problem=dp_curv, return_global=True))
        eta_curv_loc = np.asarray(fxd.distributed_kelly_error_estimator(dsol_curv, problem=dp_curv, return_global=False))
        return eta_patch, eta_curv, eta_curv_loc.shape[0] == dp_curv.space.subdomain.mesh.n_cells

    for eta_patch, eta_curv, loc_ok in group.run_spmd(worker):
        assert loc_ok
        assert eta_patch.shape == (mesh.n_cells,) and np.all(np.isfinite(eta_patch))
        assert float(np.max(eta_patch)) < 1e-9
        np.testing.assert_allclose(eta_curv, eta_curved_ref, rtol=1e-6, atol=1e-8)


def test_r6_3_4_6_distributed_incremental_custom_enrichment_append_adapt_and_stats() -> None:
    mesh = fx.rectangle_quad(6, 3, degree=1)
    phys = fx.HeatDiffusion(conductivity=1.5, dim=2)
    bcs_fn = lambda m: [fx.DirichletBC.on_boundary(m, value=lambda x: 0.2 * x[:, 0] + 0.1 * x[:, 1])]
    rhs_fn = lambda x: 1.1 + 0.5 * jnp.cos(jnp.pi * x[:, 0])

    dd = fxd.decompose_mesh(mesh, 2, method="rcb")
    c0 = int(dd.subdomain(0).global_cell_ids[0])
    c1 = int(dd.subdomain(1).global_cell_ids[-1])
    c_adapt = int(dd.subdomain(0).global_cell_ids[1])

    fn0 = lambda x: jnp.exp(-25.0 * jnp.sum((x - jnp.array([0.1, 0.15])) ** 2, axis=-1))
    fn1 = lambda x: jnp.exp(-25.0 * jnp.sum((x - jnp.array([0.9, 0.85])) ** 2, axis=-1))

    # Single-process reference: solve -> enrich c0 -> append enrich c1 -> adapt c_adapt -> solve
    inc_ref = fx.IncrementalProblem(mesh, phys, dirichlet_bcs_fn=bcs_fn, body_force=rhs_fn)
    _ = inc_ref.solve(fx.SolverConfig(method="direct"))
    inc_ref.enrich_elements([c0], fn0, cell_local=True, multiply_by_bubble=True)
    _ = inc_ref.solve(fx.SolverConfig(method="direct"))
    inc_ref.enrich_elements([c1], fn1, cell_local=True, multiply_by_bubble=True, append=True)
    sol_append_ref = inc_ref.solve(fx.SolverConfig(method="direct"))
    inc_ref.adapt(refine_cells=[c_adapt], balance=True)
    sol_adapt_ref = inc_ref.solve(fx.SolverConfig(method="direct"))

    prob0 = fx.Problem(fx.FunctionSpace(mesh, n_components=1), phys, dirichlet_bcs=bcs_fn(mesh), body_force=rhs_fn)
    group = InProcessCommGroup(size=2, cuda_aware=True)
    dcfg = fxd.DistributedSolverConfig(backend="jax", method="gmres", preconditioner="ras", rtol=1e-11, atol=1e-13, max_iter=500)

    def worker(comm):
        dinc = fxd.DistributedIncrementalProblem.from_problem(
            prob0, comm=comm, decomposition=dd, hierarchy=fx.AdaptiveMesh(mesh)
        )
        _ = dinc.solve(dcfg)

        # First CustomEnrichment (`level_sets == ()`!):
        dinc.enrich_elements([c0], fn0, cell_local=True, multiply_by_bubble=True, elements_are_global=True)
        _ = dinc.solve(dcfg)

        # Second CustomEnrichment with `append=True` (must reuse c0 enrichment & untouched cells!):
        dinc.enrich_elements([c1], fn1, cell_local=True, multiply_by_bubble=True, elements_are_global=True, append=True)
        dsol_append = dinc.solve(dcfg)
        st_append = dinc.reuse_stats

        # `adapt()` with active CustomEnrichment (`level_sets == ()`) must immediately update `reuse_stats`:
        delta = dinc.adapt(refine_cells=[c_adapt], balance=True)
        st_after_adapt = dinc.reuse_stats
        assert st_after_adapt is not None
        assert st_after_adapt.total_elements == delta.mesh.n_cells
        assert st_after_adapt.reused_elements > 0

        dsol_adapt = dinc.solve(dcfg)
        return (
            np.asarray(dsol_append.gather_u_flat()),
            st_append.reused_elements,
            np.asarray(dsol_adapt.gather_u_flat()),
        )

    for u_app, n_reu_app, u_adp in group.run_spmd(worker):
        assert n_reu_app > 0
        np.testing.assert_allclose(u_app, np.asarray(sol_append_ref.u_flat), rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(u_adp, np.asarray(sol_adapt_ref.u_flat), rtol=1e-8, atol=1e-9)
