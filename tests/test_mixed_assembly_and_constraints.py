"""Tests for Milestone M3: JIT-pure sparse constraints, dynamic BCs, and batched mixed assembly."""

from __future__ import annotations

import gc

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jetsci.jax_linear import CSRMatrix

import femx as fx
from femx.fem import (
    ConstraintReductionPlan,
    ConstraintSystem,
    DirichletBC,
    FunctionSpace,
    MultiPointConstraint,
    NeumannBC,
    PeriodicBC,
    assemble_element_stiffness,
    assemble_element_stiffness_blocks,
    assemble_external_load,
    assemble_internal_residual,
    assemble_nodal_diagonal_blocks,
    assemble_residual,
    assemble_tangent_csr,
    compile_dirichlet_bcs,
    compile_dirichlet_values_jax,
    integrate_neumann_bc,
    integrate_neumann_bc_dofs,
    make_matrix_free_operator,
    update_quadrature_state,
)
from femx.mesh import (
    FacetBlock,
    Mesh,
    box_mixed_tet_hex,
    rectangle_mixed_tri_quad,
    rectangle_quad,
    unit_cube_hex,
    unit_interval,
)
from femx.fem.sparse import build_coupled_sparsity_pattern
from femx.ml.initializers import MLSolverInitializer, _evaluate_potential_energy
from femx.physics import (
    HeatDiffusion,
    HeterogeneousPhysics,
    Hyperelasticity,
    LinearElasticity,
    OrthotropicPlasticity,
    RegionPhysics,
)
from femx.reference.basis import PartitionOfUnityMLPBasis
from femx.reference.elements import CellType


# ---------------------------------------------------------------------------
# 1. Pure-JAX Sparse Constraint Reduction & Dynamic Dirichlet Propagation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_constraint_reduction_periodic_matches_scipy_and_never_calls_scipy_or_dense(
    dim: int, monkeypatch: pytest.MonkeyPatch
):
    if dim == 1:
        mesh = unit_interval(6)
        space = FunctionSpace(mesh, n_components=1)
        phys = HeatDiffusion(conductivity=1.0, dim=1)
        dbcs = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 1.25)]
        per = [
            PeriodicBC.from_matching_boundaries(
                mesh,
                lambda x: x[:, 0] < 1e-12,
                lambda x: x[:, 0] > 1.0 - 1e-12,
                shift=[1.0],
                offset=0.5,
            )
        ]
    elif dim == 2:
        mesh = rectangle_quad(4, 3, bounds=((0.0, 1.0), (0.0, 1.0)))
        space = FunctionSpace(mesh, n_components=2)
        phys = LinearElasticity(E=100.0, nu=0.3, dim=2)
        dbcs = [
            DirichletBC.from_predicate(
                mesh,
                lambda x: (x[:, 0] < 1e-12) & (x[:, 1] < 1e-12),
                [0.1, -0.2],
            )
        ]
        per = [
            PeriodicBC.from_matching_boundaries(
                mesh,
                lambda x: x[:, 0] < 1e-12,
                lambda x: x[:, 0] > 1.0 - 1e-12,
                shift=[1.0, 0.0],
                offset=[0.05, 0.0],
            ),
            PeriodicBC.from_matching_boundaries(
                mesh,
                lambda x: x[:, 1] < 1e-12,
                lambda x: x[:, 1] > 1.0 - 1e-12,
                shift=[0.0, 1.0],
                offset=[0.0, -0.03],
            ),
        ]
    else:
        mesh = unit_cube_hex(2, 2, 2)
        space = FunctionSpace(mesh, n_components=1)
        phys = HeatDiffusion(conductivity=1.0, dim=3)
        dbcs = [
            DirichletBC.from_predicate(
                mesh,
                lambda x: (x[:, 0] < 1e-12) & (x[:, 1] < 1e-12) & (x[:, 2] < 1e-12),
                2.0,
            )
        ]
        per = [
            PeriodicBC.from_matching_boundaries(
                mesh,
                lambda x: x[:, 0] < 1e-12,
                lambda x: x[:, 0] > 1.0 - 1e-12,
                shift=[1.0, 0.0, 0.0],
            ),
            PeriodicBC.from_matching_boundaries(
                mesh,
                lambda x: x[:, 1] < 1e-12,
                lambda x: x[:, 1] > 1.0 - 1e-12,
                shift=[0.0, 1.0, 0.0],
            ),
            PeriodicBC.from_matching_boundaries(
                mesh,
                lambda x: x[:, 2] < 1e-12,
                lambda x: x[:, 2] > 1.0 - 1e-12,
                shift=[0.0, 0.0, 1.0],
            ),
        ]

    cs = ConstraintSystem.from_bcs(space, dirichlet_bcs=dbcs, constraints=per)
    K_full = assemble_tangent_csr(space, phys, None, phys.default_params())
    K_ref = (cs.T_T_scipy @ (K_full.to_scipy_csr() @ cs.T_scipy)).toarray()

    plan = cs.build_reduction_plan(space.sparsity_pattern)
    assert isinstance(plan, ConstraintReductionPlan)

    # Assert to_scipy_csr and todense are NEVER called during traced or eager reduction.
    def _forbid(*args, **kwargs):
        raise AssertionError("SciPy round-trip or dense materialization is forbidden!")

    monkeypatch.setattr(CSRMatrix, "to_scipy_csr", _forbid)
    monkeypatch.setattr(CSRMatrix, "todense", _forbid)

    traces = [0]

    @jax.jit
    def _reduce_jit(scale: jax.Array, p: ConstraintReductionPlan) -> tuple[jax.Array, jax.Array]:
        traces[0] += 1
        K_scaled = CSRMatrix(
            data=K_full.data * scale,
            indices=K_full.indices,
            indptr=K_full.indptr,
            shape=K_full.shape,
        )
        K_red = cs.reduce_matrix_csr_jax(K_scaled, p)
        v = jnp.linspace(0.5, 1.5, cs.n_reduced, dtype=jnp.float64)
        return K_red.data, K_red.matvec(v)

    data1, mv1 = _reduce_jit(jnp.asarray(1.0, dtype=jnp.float64), plan)
    data2, mv2 = _reduce_jit(jnp.asarray(2.5, dtype=jnp.float64), plan)
    assert traces[0] == 1

    # Verify exact numerical match via matvec & sparse reconstruction (no todense needed).
    v_np = np.linspace(0.5, 1.5, cs.n_reduced, dtype=np.float64)
    scale_tol = max(1.0, float(np.linalg.norm(K_ref, np.inf))) * 1e-13
    np.testing.assert_allclose(np.asarray(mv1), K_ref @ v_np, rtol=1e-13, atol=scale_tol)
    np.testing.assert_allclose(np.asarray(mv2), (2.5 * K_ref) @ v_np, rtol=1e-13, atol=2.5 * scale_tol)

    # Check reduced pattern diagonal and sorted indices.
    rows_red = np.asarray(plan.red_pattern.rows)
    cols_red = np.asarray(plan.red_pattern.indices)
    K_red_mat = np.zeros((cs.n_reduced, cs.n_reduced), dtype=np.float64)
    K_red_mat[rows_red, cols_red] = np.asarray(data1)
    np.testing.assert_allclose(K_red_mat, K_ref, rtol=1e-13, atol=scale_tol)
    np.testing.assert_allclose(
        np.asarray(data1)[np.asarray(plan.red_pattern.diag_idx)],
        np.diag(K_ref),
        rtol=1e-13,
        atol=scale_tol,
    )

    # Also verify reduce_matrix_csr(K_full) without explicit plan does not call to_scipy_csr.
    K_red_auto = cs.reduce_matrix_csr(K_full)
    np.testing.assert_allclose(
        np.asarray(K_red_auto.matvec(jnp.asarray(v_np))),
        K_ref @ v_np,
        rtol=1e-13,
        atol=scale_tol,
    )


def test_constraint_reduction_general_weighted_mpc_and_ad(monkeypatch: pytest.MonkeyPatch):
    mesh = rectangle_mixed_tri_quad(4, 3, degree=1)
    space = FunctionSpace(mesh, n_components=1)
    phys = HeatDiffusion(conductivity=1.0, dim=2)

    left = mesh.locate_vertices(lambda x: x[:, 0] < 1e-12)
    right = mesh.locate_vertices(lambda x: x[:, 0] > 1.0 - 1e-12)
    interior = np.setdiff1d(np.arange(mesh.n_vertices, dtype=np.int32), np.union1d(left, right))

    dbcs = [DirichletBC.on_nodes(left[:2], np.array([1.0, 2.0]))]
    # Multi-DOF weighted MPCs (max row_nnz(T) > 1 -> exercises general segmented np.repeat path).
    mpcs = [
        MultiPointConstraint(
            dependent_dof=int(right[0]),
            independent_dofs=(int(interior[0]), int(interior[1]), int(left[0])),
            weights=(0.6, -0.25, 0.5),
            offset=0.3,
        ),
        MultiPointConstraint(
            dependent_dof=int(right[1]),
            independent_dofs=(int(right[0]), int(interior[2]), int(left[1])),
            weights=(0.4, 0.7, -0.2),
            offset=-0.1,
        ),
    ]

    cs = ConstraintSystem.from_bcs(space, dirichlet_bcs=dbcs, constraints=mpcs)
    assert int(np.diff(cs.T_scipy.indptr).max()) > 1

    K_full = assemble_tangent_csr(space, phys, None, phys.default_params())
    K_ref = (cs.T_T_scipy @ (K_full.to_scipy_csr() @ cs.T_scipy)).toarray()
    diag_full = K_full.diagonal()
    diag_red_ref = np.diag(cs.T_T_scipy.toarray() @ np.diag(np.asarray(diag_full)) @ cs.T_scipy.toarray())

    plan = cs.build_reduction_plan(space.sparsity_pattern)

    def _forbid(*args, **kwargs):
        raise AssertionError("SciPy/dense forbidden!")

    monkeypatch.setattr(CSRMatrix, "to_scipy_csr", _forbid)
    monkeypatch.setattr(CSRMatrix, "todense", _forbid)

    v = jnp.linspace(-1.0, 2.0, cs.n_reduced, dtype=jnp.float64)

    @jax.jit
    def _loss(k_val: jax.Array) -> jax.Array:
        K_k = assemble_tangent_csr(space, phys, None, k_val)
        K_red = cs.reduce_matrix_csr_jax(K_k, plan)
        return 0.5 * jnp.dot(v, K_red.matvec(v))

    k0 = jnp.asarray(2.3, dtype=jnp.float64)
    val = _loss(k0)
    grad_ad = jax.grad(_loss)(k0)
    ref_val = 0.5 * float(np.dot(np.asarray(v), (2.3 * K_ref) @ np.asarray(v)))
    np.testing.assert_allclose(float(val), ref_val, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(float(grad_ad), ref_val / 2.3, rtol=1e-12, atol=1e-12)

    # Verify reduce_diagonal_jax under jit and grad.
    diag_red = jax.jit(cs.reduce_diagonal_jax)(diag_full)
    np.testing.assert_allclose(np.asarray(diag_red), diag_red_ref, rtol=1e-13, atol=1e-13)
    d_grad = jax.grad(lambda d: jnp.sum(cs.reduce_diagonal_jax(d)))(diag_full)
    expected_d_grad = np.asarray((cs.T_scipy.multiply(cs.T_scipy)).sum(axis=1)).ravel()
    np.testing.assert_allclose(np.asarray(d_grad), expected_d_grad, rtol=1e-13, atol=1e-13)


def test_constraint_system_dynamic_dirichlet_propagation_and_empty_reduced():
    mesh = unit_interval(4)
    space = FunctionSpace(mesh, n_components=1)
    phys = HeatDiffusion(conductivity=1.0, dim=1)

    # 1. Dynamic Dirichlet propagation through MPC chain:
    # u[0] = d0, u[4] = u[0] + 0.5, u[2] = 0.5 * u[4] + 0.5 * u[1] - 0.2
    dbcs = [DirichletBC.on_nodes([0], 1.5)]
    mpcs = [
        MultiPointConstraint(dependent_dof=4, independent_dofs=(0,), weights=(1.0,), offset=0.5),
        MultiPointConstraint(
            dependent_dof=2, independent_dofs=(4, 1), weights=(0.5, 0.5), offset=-0.2
        ),
    ]
    cs = ConstraintSystem.from_bcs(space, dirichlet_bcs=dbcs, constraints=mpcs)
    cd = compile_dirichlet_bcs(space, dbcs)
    np.testing.assert_allclose(
        np.asarray(cs.offset_from_dirichlet_jax(cd.full_values)),
        np.asarray(cs.g),
        rtol=1e-14,
        atol=1e-14,
    )

    @jax.jit
    def _prolong_with_d0(d0: jax.Array, u_red: jax.Array) -> jax.Array:
        d_full = compile_dirichlet_values_jax(space, dbcs, cd, overrides=d0)
        g_dyn = cs.offset_from_dirichlet_jax(d_full)
        return cs.prolongate(u_red, g=g_dyn)

    u_red = jnp.array([3.0, 4.0], dtype=jnp.float64)  # indep DOFs are [1, 3]
    u_full = _prolong_with_d0(jnp.asarray(10.0, dtype=jnp.float64), u_red)
    assert float(u_full[0]) == pytest.approx(10.0)
    assert float(u_full[4]) == pytest.approx(10.5)
    assert float(u_full[2]) == pytest.approx(0.5 * 10.5 + 0.5 * 3.0 - 0.2)

    # Exact AD wrt d0: du/dd0 = [1, 0, 0.5, 0, 1]
    du_dd0 = jax.jacfwd(lambda d0: _prolong_with_d0(d0, u_red))(jnp.asarray(10.0))
    np.testing.assert_allclose(np.asarray(du_dd0), [1.0, 0.0, 0.5, 0.0, 1.0], atol=1e-14)

    # 2. Pure PeriodicBC with M_dir.nnz == 0 short-circuit:
    per_only = [
        PeriodicBC.from_matching_boundaries(
            mesh, lambda x: x[:, 0] < 1e-12, lambda x: x[:, 0] > 1.0 - 1e-12, shift=[1.0], offset=0.7
        )
    ]
    cs_no_dir = ConstraintSystem.from_bcs(space, dirichlet_bcs=(), constraints=per_only)
    assert cs_no_dir.M_dir.nnz == 0
    g_out = jax.jit(cs_no_dir.offset_from_dirichlet_jax)(jnp.ones(space.n_dofs, dtype=jnp.float64))
    np.testing.assert_allclose(np.asarray(g_out), np.asarray(cs_no_dir.g_mpc), atol=1e-14)

    # 3. Empty n_reduced == 0 edge case (all DOFs constrained):
    dbcs_all = [DirichletBC.on_nodes(np.arange(mesh.n_vertices), np.arange(mesh.n_vertices, dtype=float))]
    cs_empty = ConstraintSystem.from_bcs(space, dirichlet_bcs=dbcs_all)
    assert cs_empty.n_reduced == 0
    plan_empty = cs_empty.build_reduction_plan(space.sparsity_pattern)
    assert plan_empty.red_pattern.n_dofs == 0 and plan_empty.red_pattern.nnz == 0

    K_full = assemble_tangent_csr(space, phys, None, 1.0)

    @jax.jit
    def _empty_ops(K_data: jax.Array, r_full: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        K_m = CSRMatrix(data=K_data, indices=K_full.indices, indptr=K_full.indptr, shape=K_full.shape)
        K_red = cs_empty.reduce_matrix_csr_jax(K_m, plan_empty)
        u_p = cs_empty.prolongate(jnp.zeros((0,), dtype=jnp.float64))
        r_r = cs_empty.restrict_residual(r_full)
        d_r = cs_empty.reduce_diagonal_jax(K_m.diagonal())
        return K_red.data, u_p, r_r, d_r

    k_red_d, u_p, r_r, d_r = _empty_ops(K_full.data, jnp.ones(space.n_dofs, dtype=jnp.float64))
    assert k_red_d.shape == (0,)
    assert r_r.shape == (0,)
    assert d_r.shape == (0,)
    np.testing.assert_allclose(np.asarray(u_p), np.arange(mesh.n_vertices, dtype=float), atol=1e-14)


# ---------------------------------------------------------------------------
# 2. Pure-JAX Dynamic Dirichlet & Mixed-Grid Neumann BCs
# ---------------------------------------------------------------------------


def test_compile_dirichlet_values_jax_semantics_dynamic_vertices_and_enrichment():
    mesh = rectangle_mixed_tri_quad(3, 2, degree=1)
    space = FunctionSpace(mesh, n_components=2)

    bc0 = DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, lambda x: jnp.stack([x[:, 1], 2.0 * x[:, 1]], axis=-1))
    bc1 = DirichletBC.from_predicate(mesh, lambda x: x[:, 1] < 1e-12, [5.0, -3.0])
    bcs = [bc0, bc1]
    base = compile_dirichlet_bcs(space, bcs)

    # Exact match with static compilation when no overrides.
    vals_same = jax.jit(
        lambda v: compile_dirichlet_values_jax(space, bcs, base, overrides=None, vertices=v)
    )(space.vertices)
    np.testing.assert_allclose(np.asarray(vals_same), np.asarray(base.full_values), atol=1e-14)

    # Last-BC-wins on overlapping corner node (0, 0): bc1 overrides bc0.
    corner = int(mesh.locate_vertices(lambda x: (x[:, 0] < 1e-12) & (x[:, 1] < 1e-12))[0])
    vals_ov = jax.jit(
        lambda v0, v1: compile_dirichlet_values_jax(space, bcs, base, overrides=(v0, v1))
    )(jnp.array([1.0, 2.0]), jnp.array([7.0, -9.0]))
    c_dofs = space.dof_index(corner, component=None)
    np.testing.assert_allclose(np.asarray(vals_ov)[c_dofs], [7.0, -9.0], atol=1e-14)

    # Mapping override keeps bc0 static and overrides bc1.
    vals_map = jax.jit(
        lambda v1: compile_dirichlet_values_jax(space, bcs, base, overrides={1: v1})
    )(jnp.array([11.0, 12.0]))
    np.testing.assert_allclose(np.asarray(vals_map)[c_dofs], [11.0, 12.0], atol=1e-14)

    # Dynamic vertices re-evaluates callable bc0 and differentiates accurately wrt vertices.
    def _dir_sum(verts: jax.Array) -> jax.Array:
        g = compile_dirichlet_values_jax(space, bcs, base, overrides=None, vertices=verts)
        return jnp.sum(g)

    g_ad = jax.grad(_dir_sum)(space.vertices)
    eps = 1e-6
    # Pick a bc0 node that is NOT in bc1 (y > 0 on left edge)
    left_top = int(mesh.locate_vertices(lambda x: (x[:, 0] < 1e-12) & (x[:, 1] > 0.5))[0])
    vp = space.vertices.at[left_top, 1].add(eps)
    vm = space.vertices.at[left_top, 1].add(-eps)
    fd = float((_dir_sum(vp) - _dir_sum(vm)) / (2.0 * eps))
    assert float(g_ad[left_top, 1]) == pytest.approx(fd, rel=1e-7, abs=1e-7)
    assert float(g_ad[corner, 1]) == pytest.approx(0.0, abs=1e-14)  # overridden by constant bc1

    # Nodal PU enrichment DOFs are zeroed, and enriched Neumann integration traces cleanly.
    mesh_s = rectangle_quad(2, 2)
    pu_basis = PartitionOfUnityMLPBasis(
        CellType.QUAD, degree=1, n_nodal_enrichments=1, hidden_dims=(8,)
    )
    space_pu = FunctionSpace(mesh_s, n_components=1, trial_basis=pu_basis)
    bc_pu = [DirichletBC.from_predicate(mesh_s, lambda x: x[:, 0] < 1e-12, 3.0)]
    base_pu = compile_dirichlet_bcs(space_pu, bc_pu)
    g_pu = jax.jit(lambda val: compile_dirichlet_values_jax(space_pu, bc_pu, base_pu, overrides=val))(
        jnp.asarray(4.5)
    )
    enrich_dofs = space_pu.enrichment_dof_index(bc_pu[0].nodes)
    np.testing.assert_allclose(np.asarray(g_pu)[enrich_dofs], 0.0, atol=1e-15)

    nbc_pu = NeumannBC.on_boundary(mesh_s, lambda x: x[:, 0] > 1.0 - 1e-12, 2.0)
    f_pu_ref = integrate_neumann_bc_dofs(space_pu, nbc_pu)
    f_pu_jit = jax.jit(
        lambda v, val: integrate_neumann_bc_dofs(space_pu, nbc_pu, vertices=v, value_override=val)
    )(space_pu.vertices, jnp.asarray(2.0))
    np.testing.assert_allclose(np.asarray(f_pu_jit), np.asarray(f_pu_ref), rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("degree", [1, 2])
def test_mixed_3d_dirichlet_from_tag_and_multi_facetblock_neumann_jit_and_grad(degree: int):
    base_mesh = box_mixed_tet_hex(2, 2, 2, degree=degree)
    # Tag the y=1 face spanning BOTH QUAD (hex side) and TRIANGLE (tet side) facets!
    top_fblocks = base_mesh.locate_boundary_facet_blocks(lambda x: x[:, 1] > 1.0 - 1e-12)
    assert len(top_fblocks) == 2
    tagged_fblocks = tuple(
        FacetBlock(
            cell_type=fb.cell_type,
            degree=fb.degree,
            facets=fb.facets,
            tags=np.full((fb.n_facets,), 7, dtype=np.int32),
        )
        for fb in top_fblocks
    )
    mesh = Mesh.from_blocks(
        base_mesh.vertices,
        base_mesh.cell_blocks,
        facet_blocks=tagged_fblocks,
        boundary_names={"top": 7},
    )
    space = FunctionSpace(mesh, n_components=3)

    # DirichletBC.from_tag must union nodes from BOTH triangle and quad FacetBlocks.
    dbc_top = DirichletBC.from_tag(mesh, "top", [1.0, 2.0, 3.0])
    expected_nodes = mesh.locate_vertices(lambda x: x[:, 1] > 1.0 - 1e-12)
    np.testing.assert_array_equal(dbc_top.nodes, expected_nodes)

    # NeumannBC.from_tag & NeumannBC.on_boundary span 2 FacetBlocks; .facets raises ValueError.
    nbc_tag = NeumannBC.from_tag(mesh, "top", [0.0, 5.0, 0.0])
    nbc_bnd = NeumannBC.on_boundary(mesh, lambda x: x[:, 1] > 1.0 - 1e-12, [0.0, 5.0, 0.0])
    assert nbc_tag.facet_blocks is not None and len(nbc_tag.facet_blocks) == 2
    with pytest.raises(ValueError, match="multiple facet shapes"):
        _ = nbc_tag.facets

    f_tag = integrate_neumann_bc_dofs(space, nbc_tag)
    f_bnd = integrate_neumann_bc_dofs(space, nbc_bnd)
    np.testing.assert_allclose(np.asarray(f_tag), np.asarray(f_bnd), rtol=1e-13, atol=1e-13)
    # Total y-force on unit-area face y=1 with traction 5.0 must equal 5.0!
    f_nodes = f_tag.reshape(space.n_nodes, 3)
    assert float(jnp.sum(f_nodes[:, 1])) == pytest.approx(5.0, rel=1e-12, abs=1e-12)
    assert float(jnp.sum(jnp.abs(f_nodes[:, 0]))) == pytest.approx(0.0, abs=1e-13)

    # Per-FacetBlock tuple override and dynamic vertices scaling under jax.jit (traces == 1).
    traces = [0]

    @jax.jit
    def _dyn_neumann(scale_x: jax.Array, val_b0: jax.Array, val_b1: jax.Array) -> jax.Array:
        traces[0] += 1
        verts = space.vertices.at[:, 0].multiply(scale_x)
        return integrate_neumann_bc_dofs(
            space, nbc_tag, vertices=verts, value_override=(val_b0, val_b1)
        )

    f_a = _dyn_neumann(
        jnp.asarray(2.0),
        jnp.array([0.0, 4.0, 0.0]),
        jnp.array([0.0, 4.0, 0.0]),
    )
    f_b = _dyn_neumann(
        jnp.asarray(1.5),
        jnp.array([0.0, 3.0, 0.0]),
        jnp.array([0.0, 3.0, 0.0]),
    )
    assert traces[0] == 1
    # Stretching x by s scales y=1 face area by s -> total y-load = s * t_y.
    assert float(jnp.sum(f_a.reshape(-1, 3)[:, 1])) == pytest.approx(8.0, rel=1e-12)
    assert float(jnp.sum(f_b.reshape(-1, 3)[:, 1])) == pytest.approx(4.5, rel=1e-12)

    # Exact AD wrt scale_x matches analytical d/ds (s * 4.0) = 4.0.
    grad_s = jax.grad(
        lambda s: jnp.sum(_dyn_neumann(s, jnp.array([0.0, 4.0, 0.0]), jnp.array([0.0, 4.0, 0.0])))
    )(jnp.asarray(2.0))
    assert float(grad_s) == pytest.approx(4.0, rel=1e-11)

    # Explicit NeumannBC.on_facets with raw numpy array on mixed mesh infers (facet_cell_type, degree).
    fb0 = top_fblocks[0]
    nbc_raw = NeumannBC.on_facets(fb0.facets, [0.0, 2.0, 0.0])
    nbc_blk = NeumannBC.on_facets(fb0, [0.0, 2.0, 0.0])
    np.testing.assert_allclose(
        np.asarray(integrate_neumann_bc(space, nbc_raw)),
        np.asarray(integrate_neumann_bc(space, nbc_blk)),
        rtol=1e-13,
        atol=1e-13,
    )


def test_neumann_shape_dispatch_all_variants():
    mesh = rectangle_mixed_tri_quad(3, 2, degree=1)
    space_v = FunctionSpace(mesh, n_components=2)
    nbc = NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [0.0, 0.0])
    n_f = nbc.facets.shape[0]
    assert n_f == 2
    n_qf = 2  # deg-1 interval default quad degree 2 -> 2 points

    f_ref = integrate_neumann_bc(space_v, nbc, value_override=jnp.array([2.0, -3.0]))
    f_per_facet = integrate_neumann_bc(
        space_v, nbc, value_override=jnp.tile(jnp.array([[2.0, -3.0]]), (n_f, 1))
    )
    f_per_quad = integrate_neumann_bc(
        space_v, nbc, value_override=jnp.broadcast_to(jnp.array([2.0, -3.0]), (n_f, n_qf, 2))
    )
    f_flat = integrate_neumann_bc(
        space_v, nbc, value_override=jnp.broadcast_to(jnp.array([2.0, -3.0]), (n_f * n_qf, 2))
    )
    f_call = integrate_neumann_bc(
        space_v,
        nbc,
        value_override=lambda x: jnp.broadcast_to(jnp.array([2.0, -3.0]), (x.shape[0], 2)),
    )
    for arr in (f_per_facet, f_per_quad, f_flat, f_call):
        np.testing.assert_allclose(np.asarray(arr), np.asarray(f_ref), rtol=1e-13, atol=1e-13)

    # Single-component NeumannBC with per-facet (F,) and per-quad (F, Q_f) overrides:
    nbc_c1 = NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, 0.0, component=1)
    fc_ref = integrate_neumann_bc(space_v, nbc_c1, value_override=jnp.asarray(-3.0))
    fc_f = integrate_neumann_bc(space_v, nbc_c1, value_override=jnp.full((n_f,), -3.0))
    fc_fq = integrate_neumann_bc(space_v, nbc_c1, value_override=jnp.full((n_f, n_qf), -3.0))
    fc_flat = integrate_neumann_bc(space_v, nbc_c1, value_override=jnp.full((n_f * n_qf,), -3.0))
    for arr in (fc_f, fc_fq, fc_flat):
        np.testing.assert_allclose(np.asarray(arr), np.asarray(fc_ref), rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. Same-Shape Batched Assembly on Mixed 2D & 3D Meshes (Linear & Nonlinear)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mesh_fn,dim,degree",
    [
        (lambda d: rectangle_mixed_tri_quad(4, 3, degree=d), 2, 1),
        (lambda d: rectangle_mixed_tri_quad(2, 2, degree=d), 2, 2),
        (lambda d: box_mixed_tet_hex(2, 1, 1, degree=d), 3, 1),
        (lambda d: box_mixed_tet_hex(2, 1, 1, degree=d), 3, 2),
    ],
)
def test_batched_mixed_assembly_linear_nonlinear_and_trace_count(mesh_fn, dim: int, degree: int):
    mesh = mesh_fn(degree)
    space = FunctionSpace(mesh, n_components=dim)
    assert space.is_mixed and len(space.batches) == 2

    # 1. Linear elasticity: CSR vs matrix-free vs residual vs nodal diagonal blocks.
    lin_phys = LinearElasticity(E=100.0, nu=0.3, dim=dim)
    p_lin = lin_phys.default_params()
    rng = np.random.default_rng(100 + 10 * dim + degree)
    u_vec = jnp.asarray(rng.normal(scale=1e-2, size=space.n_dofs), dtype=jnp.float64)
    v_vec = jnp.asarray(rng.normal(size=space.n_dofs), dtype=jnp.float64)

    with pytest.raises(ValueError, match="assemble_element_stiffness_blocks"):
        assemble_element_stiffness(space, lin_phys, None, p_lin)

    blocks = assemble_element_stiffness_blocks(space, lin_phys, None, p_lin)
    assert len(blocks) == 2

    traces = [0]

    @jax.jit
    def _assemble_all(u_in: jax.Array, verts_in: jax.Array, scale_t: jax.Array):
        traces[0] += 1
        K = assemble_tangent_csr(space, lin_phys, None, p_lin, vertices=verts_in)
        mf = make_matrix_free_operator(space, lin_phys, None, p_lin, vertices=verts_in)
        r_int = assemble_internal_residual(space, lin_phys, u_in, p_lin, vertices=verts_in)
        nb = assemble_nodal_diagonal_blocks(space, lin_phys, None, p_lin, vertices=verts_in)
        nbc = NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, np.zeros(dim))
        f_ext = assemble_external_load(
            space,
            body_force=np.ones(dim),
            neumann_bcs=[nbc],
            vertices=verts_in,
            neumann_values=jnp.full((dim,), scale_t, dtype=jnp.float64),
        )
        return K.matvec(u_in), K.matvec(v_vec), mf(v_vec), r_int, K.diagonal(), nb, f_ext

    Ku, Kv, mf_v, r_int, K_diag, nodal_blks, f_ext = _assemble_all(
        u_vec, space.vertices, jnp.asarray(2.0)
    )
    # Second call with perturbed vertices and u -> zero retracing!
    verts_perturbed = space.vertices * jnp.asarray(1.05, dtype=jnp.float64)
    Ku2, Kv2, mf_v2, r_int2, K_diag2, nodal_blks2, f_ext2 = _assemble_all(
        u_vec * 0.5, verts_perturbed, jnp.asarray(3.0)
    )
    assert traces[0] == 1

    np.testing.assert_allclose(np.asarray(Ku), np.asarray(r_int), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(Kv), np.asarray(mf_v), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(Ku2), np.asarray(r_int2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(Kv2), np.asarray(mf_v2), rtol=1e-12, atol=1e-12)

    # Diagonal of nodal blocks equals CSR diagonal.
    nb_diag = jnp.diagonal(nodal_blks, axis1=1, axis2=2).ravel()
    np.testing.assert_allclose(np.asarray(nb_diag), np.asarray(K_diag), rtol=1e-12, atol=1e-12)
    nb_diag2 = jnp.diagonal(nodal_blks2, axis1=1, axis2=2).ravel()
    np.testing.assert_allclose(np.asarray(nb_diag2), np.asarray(K_diag2), rtol=1e-12, atol=1e-12)

    # Dynamic vertices AD accuracy against central FD on residual!
    def _res_obj(verts_in: jax.Array) -> jax.Array:
        r = assemble_residual(
            space, lin_phys, u_vec, p_lin, body_force=np.ones(dim), vertices=verts_in
        )
        return jnp.dot(v_vec, r)

    g_verts = jax.grad(_res_obj)(space.vertices)
    eps = 1e-6
    probe_node = mesh.n_vertices // 2
    vp = space.vertices.at[probe_node, 0].add(eps)
    vm = space.vertices.at[probe_node, 0].add(-eps)
    fd_v = float((_res_obj(vp) - _res_obj(vm)) / (2.0 * eps))
    assert float(g_verts[probe_node, 0]) == pytest.approx(fd_v, rel=1e-6, abs=1e-7)

    # 2. Nonlinear Hyperelasticity: tangent CSR matches exact jacfwd(residual) & matrix-free!
    if degree == 1:
        hyp = Hyperelasticity(E=100.0, nu=0.3, dim=dim)
        p_hyp = hyp.default_params()
        K_nl = assemble_tangent_csr(space, hyp, u_vec, p_hyp)
        mf_nl = make_matrix_free_operator(space, hyp, u_vec, p_hyp)
        J_exact = jax.jacfwd(
            lambda u_: assemble_internal_residual(space, hyp, u_, p_hyp)
        )(u_vec)
        np.testing.assert_allclose(
            np.asarray(K_nl.todense()), np.asarray(J_exact), rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            np.asarray(mf_nl(v_vec)), np.asarray(J_exact @ v_vec), rtol=1e-11, atol=1e-11
        )


# ---------------------------------------------------------------------------
# 4. RegionPhysics (Stateless & Stateful), HeterogeneousPhysics, & Initializers
# ---------------------------------------------------------------------------


def test_mixed_region_physics_stateless_and_stateful_jit():
    mesh_raw = rectangle_mixed_tri_quad(4, 2, degree=1)
    # Assign regions that cut across BOTH quad (x < 0.5) and triangle (x > 0.5) batches!
    mesh = mesh_raw.with_regions(
        {
            "bottom": lambda c: c[:, 1] < 0.5,
            "top": lambda c: c[:, 1] >= 0.5,
        }
    )
    space = FunctionSpace(mesh, n_components=2)

    elast = LinearElasticity(dim=2, E=200.0, nu=0.3)
    plast = OrthotropicPlasticity.isotropic(dim=2, E=100.0, nu=0.25, sigma_y0=1.0, H_iso=10.0)
    rphys = RegionPhysics(mesh, {"bottom": elast, "top": plast})

    # Verify batch_slices spans both batches for both regions.
    for rb in rphys.blocks:
        assert len(rb.batch_slices) == 2
        assert sum(int(loc_np.shape[0]) for _, loc_np, _ in rb.batch_slices) == rb.n_elements

    st0 = rphys.init_state_for_space(space)
    assert st0["bottom"] is None
    assert isinstance(st0["top"], dict) and set(st0["top"].keys()) == {0, 1}

    p = rphys.default_params()
    rng = np.random.default_rng(42)
    u = jnp.asarray(rng.normal(scale=0.02, size=space.n_dofs), dtype=jnp.float64)
    v = jnp.asarray(rng.normal(size=space.n_dofs), dtype=jnp.float64)

    @jax.jit
    def _step(u_in: jax.Array, st_in):
        r = assemble_internal_residual(space, rphys, u_in, p, state=st_in)
        K = assemble_tangent_csr(space, rphys, u_in, p, state=st_in)
        mf = make_matrix_free_operator(space, rphys, u_in, p, state=st_in)
        nb = assemble_nodal_diagonal_blocks(space, rphys, u_in, p, state=st_in)
        st_new = update_quadrature_state(space, rphys, u_in, st_in, p)
        return r, K.matvec(v), mf(v), K.diagonal(), nb, st_new

    r, Kv, mf_v, K_diag, nb, st1 = _step(u, st0)
    np.testing.assert_allclose(np.asarray(Kv), np.asarray(mf_v), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        np.asarray(jnp.diagonal(nb, axis1=1, axis2=2).ravel()),
        np.asarray(K_diag),
        rtol=1e-11,
        atol=1e-11,
    )
    assert st1["bottom"] is None
    assert set(st1["top"].keys()) == {0, 1}
    # Confirm plastic strain actually evolved on the yielded region.
    max_ep = max(float(jnp.max(st1["top"][b_idx]["epbar"])) for b_idx in (0, 1))
    assert max_ep > 0.0

    # Verify homogeneous stateful physics on mixed space returns per-batch tuple state.
    st_hom0 = tuple(
        plast.init_state(b.n_elements, b.n_quad_points) for b in space.batches
    )
    st_hom1 = jax.jit(lambda u_in, s: update_quadrature_state(space, plast, u_in, s, plast.default_params()))(
        u, st_hom0
    )
    assert isinstance(st_hom1, tuple) and len(st_hom1) == 2
    for b, st_b in zip(space.batches, st_hom1):
        assert st_b["epbar"].shape == (b.n_elements, b.n_quad_points)


def test_heterogeneous_physics_and_potential_energy_on_mixed_space():
    mesh = rectangle_mixed_tri_quad(4, 3, degree=1)
    space = FunctionSpace(mesh, n_components=2)
    base = LinearElasticity(dim=2, E=100.0, nu=0.3)

    # Ambiguous single-block cell array on mixed space must raise descriptive ValueError.
    with pytest.raises(ValueError, match="mixed FunctionSpace"):
        HeterogeneousPhysics(base, {"E": np.ones(mesh.n_cells), "nu": 0.3}, space=space)

    # Callable property_map works seamlessly with space=space AND space=None on mixed grids!
    for sp_arg in (space, None):
        het = HeterogeneousPhysics(
            base,
            lambda x_q, p: {"E": p["E0"] * (1.0 + 0.5 * x_q[..., 0]), "nu": 0.3},
            space=sp_arg,
            default_params={"E0": jnp.asarray(100.0)},
        )
        assert "E" in het._material_keys
        p = het.default_params()
        rng = np.random.default_rng(7)
        u = jnp.asarray(rng.normal(scale=1e-2, size=space.n_dofs), dtype=jnp.float64)
        K = jax.jit(lambda pp: assemble_tangent_csr(space, het, None, pp))(p)
        r = jax.jit(lambda u_in, pp: assemble_internal_residual(space, het, u_in, pp))(u, p)
        np.testing.assert_allclose(np.asarray(K.matvec(u)), np.asarray(r), rtol=1e-12, atol=1e-12)

    # Potential energy helper in initializers loops over mixed space.batches cleanly.
    class _MiniProb:
        def __init__(self, sp, ph):
            self.space = sp
            self.physics = ph

    hyp = Hyperelasticity(E=100.0, nu=0.3, dim=2)
    mini = _MiniProb(space, hyp)
    u = jnp.asarray(np.random.default_rng(9).normal(scale=1e-2, size=space.n_dofs), dtype=jnp.float64)
    f_ext = assemble_external_load(space, body_force=[1.0, -0.5])
    # Exact dPi/du == R_int(u) - f_ext!
    grad_pi = jax.grad(
        lambda u_: _evaluate_potential_energy(mini, u_, hyp.default_params(), f_ext)
    )(u)
    res = assemble_residual(space, hyp, u, hyp.default_params(), external_load=f_ext)
    np.testing.assert_allclose(np.asarray(grad_pi), np.asarray(res), rtol=1e-11, atol=1e-11)


def test_ml_initializer_compute_loss_residual_and_region_energy_on_mixed_problem():
    mesh_raw = rectangle_mixed_tri_quad(4, 2, degree=1)
    mesh = mesh_raw.with_regions(
        {
            "bottom": lambda c: c[:, 1] < 0.5,
            "top": lambda c: c[:, 1] >= 0.5,
        }
    )
    space = FunctionSpace(mesh, n_components=2)
    assert space.is_mixed and len(space.batches) == 2

    # 1. objective="residual" on a mixed tri+quad Problem (MAJOR-1 regression: tuple _interior_body_load).
    elast_hom = LinearElasticity(dim=2, E=120.0, nu=0.3)
    dbcs = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, [0.0, 0.0])]
    prob_hom = fx.Problem(
        space,
        elast_hom,
        dirichlet_bcs=dbcs,
        body_force=[1.5, -0.75],
    )
    assert isinstance(prob_hom._interior_body_load, tuple)

    init = MLSolverInitializer.mlp(space, hidden_dims=(8,), seed=3)
    scale = 0.75
    loss_res, grads_res = jax.jit(
        lambda w: init.loss_and_grad(w, prob_hom, objective="residual", load_scale=scale)
    )(init.init_params)

    u0 = init.predict_u0(prob_hom, load_scale=scale)
    r_ref = assemble_residual(
        space,
        elast_hom,
        u0,
        elast_hom.default_params(),
        external_load=prob_hom.external_load * scale,
        interior_body_load=tuple(fb * scale for fb in prob_hom._interior_body_load),
    )
    r_free = jnp.where(prob_hom.compiled_dirichlet.constrained_mask, 0.0, r_ref)
    np.testing.assert_allclose(
        float(loss_res), float(jnp.sum(r_free * r_free)), rtol=1e-12, atol=1e-12
    )
    grad_leaves = jax.tree_util.tree_leaves(grads_res)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad_leaves)
    assert any(float(jnp.linalg.norm(g)) > 0.0 for g in grad_leaves)

    # 2. objective="energy" on a mixed tri+quad RegionPhysics Problem (MAJOR-3 regression).
    # Both regions cut across BOTH quad and tri batches, with mixed linear + hyperelastic physics!
    elast_bot = LinearElasticity(dim=2, E=200.0, nu=0.3)
    hyp_top = Hyperelasticity(dim=2, E=80.0, nu=0.25)
    rphys = RegionPhysics(mesh, {"bottom": elast_bot, "top": hyp_top})
    for rb in rphys.blocks:
        assert len(rb.batch_slices) == 2

    prob_reg = fx.Problem(
        space,
        rphys,
        dirichlet_bcs=dbcs,
        body_force=[0.8, -0.4],
    )
    loss_en, grads_en = jax.jit(
        lambda w: init.loss_and_grad(w, prob_reg, objective="energy", load_scale=scale)
    )(init.init_params)

    u0_reg = init.predict_u0(prob_reg, load_scale=scale)
    ext_reg = prob_reg.external_load * scale
    p_reg = rphys.default_params()

    # Manually sum per-region analytical stored energy across both mixed batches.
    u_nodes = u0_reg.reshape(space.n_nodes, space.n_components)
    manual_int_energy = 0.0
    for b_idx, batch in enumerate(space.batches):
        geom = batch.geometry
        u_e = u_nodes[batch.cells]
        u_q = jnp.einsum("qn,enu->equ", geom.phi, u_e)
        grad_u_q = jnp.einsum("eqnd,enu->equd", geom.dphi_dx, u_e)
        for rb, _, loc_jax in rphys.blocks_for_batch(b_idx):
            u_r = u_q[loc_jax]
            gu_r = grad_u_q[loc_jax]
            xq_r = geom.x_q[loc_jax]
            jxw_r = geom.JxW[loc_jax]
            if rb.key == "bottom":
                _, gf = elast_bot.residual_integrand(u_r, gu_r, xq_r, p_reg["bottom"])
                psi_r = 0.5 * jnp.sum(gf * gu_r, axis=(-2, -1))
            else:
                # Independent analytical 2D neo-Hookean stored energy W(F).
                E_t, nu_t = 80.0, 0.25
                lam_t = E_t * nu_t / ((1.0 + nu_t) * (1.0 - 2.0 * nu_t))
                mu_t = E_t / (2.0 * (1.0 + nu_t))
                F_r = jnp.eye(2, dtype=jnp.float64) + gu_r
                J_r = F_r[..., 0, 0] * F_r[..., 1, 1] - F_r[..., 0, 1] * F_r[..., 1, 0]
                log_J = jnp.log(J_r)
                I1_r = jnp.sum(F_r * F_r, axis=(-2, -1))
                psi_r = 0.5 * mu_t * (I1_r - 2.0) - mu_t * log_J + 0.5 * lam_t * (log_J * log_J)
            manual_int_energy += float(jnp.sum(psi_r * jxw_r))
    manual_pi = manual_int_energy - float(jnp.dot(ext_reg, u0_reg))
    np.testing.assert_allclose(float(loss_en), manual_pi, rtol=1e-12, atol=1e-12)

    # Also verify exact dPi/du == assemble_residual on mixed RegionPhysics (both mixed linear+NL and linear+linear)!
    grad_pi_u = jax.grad(
        lambda u_: _evaluate_potential_energy(prob_reg, u_, p_reg, ext_reg)
    )(u0_reg)
    res_reg = assemble_residual(space, rphys, u0_reg, p_reg, external_load=ext_reg)
    np.testing.assert_allclose(np.asarray(grad_pi_u), np.asarray(res_reg), rtol=1e-11, atol=1e-11)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads_en))

    rphys_lin = RegionPhysics(
        mesh,
        {
            "bottom": LinearElasticity(dim=2, E=200.0, nu=0.3),
            "top": LinearElasticity(dim=2, E=50.0, nu=0.2),
        },
    )
    prob_reg_lin = fx.Problem(space, rphys_lin, dirichlet_bcs=dbcs, body_force=[0.5, -0.25])
    p_rlin = rphys_lin.default_params()
    grad_pi_lin = jax.grad(
        lambda u_: _evaluate_potential_energy(prob_reg_lin, u_, p_rlin, prob_reg_lin.external_load)
    )(u0_reg)
    res_rlin = assemble_residual(
        space, rphys_lin, u0_reg, p_rlin, external_load=prob_reg_lin.external_load
    )
    np.testing.assert_allclose(np.asarray(grad_pi_lin), np.asarray(res_rlin), rtol=1e-11, atol=1e-11)


def test_compile_dirichlet_values_jax_partial_override_with_numpy_sibling_callable():
    mesh = rectangle_mixed_tri_quad(3, 2, degree=1)
    space = FunctionSpace(mesh, n_components=1)

    bc0 = DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0)
    # NumPy-only callable on sibling BC 1 that would fail with TracerArrayConversionError if traced.
    bc1 = DirichletBC.from_predicate(
        mesh,
        lambda x: x[:, 0] > 1.0 - 1e-12,
        lambda x: np.asarray(x, dtype=np.float64)[:, 0] + 2.0 * np.asarray(x, dtype=np.float64)[:, 1],
    )
    bcs = [bc0, bc1]
    base = compile_dirichlet_bcs(space, bcs)

    @jax.jit
    def _eval(dyn_val: jax.Array) -> jax.Array:
        return compile_dirichlet_values_jax(space, bcs, base, overrides={0: dyn_val})

    out = _eval(jnp.asarray(3.5, dtype=jnp.float64))
    np.testing.assert_allclose(np.asarray(out)[bc0.nodes], 3.5, rtol=1e-14, atol=1e-14)
    expected_bc1 = mesh.vertices[bc1.nodes, 0] + 2.0 * mesh.vertices[bc1.nodes, 1]
    np.testing.assert_allclose(np.asarray(out)[bc1.nodes], expected_bc1, rtol=1e-14, atol=1e-14)

    # Differentiating wrt dynamic override on BC 0 works cleanly.
    g_dyn = jax.grad(lambda v: jnp.sum(_eval(v)))(jnp.asarray(3.5, dtype=jnp.float64))
    assert float(g_dyn) == pytest.approx(float(bc0.nodes.size), rel=1e-13, abs=1e-13)


def test_constraint_system_plan_cache_pure_under_jit_and_gc_evicted():
    mesh = unit_interval(6)
    space = FunctionSpace(mesh, n_components=1)
    phys = HeatDiffusion(conductivity=1.0, dim=1)
    dbcs = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0)]
    per = [
        PeriodicBC.from_matching_boundaries(
            mesh,
            lambda x: x[:, 0] < 1e-12,
            lambda x: x[:, 0] > 1.0 - 1e-12,
            shift=[1.0],
        )
    ]
    cs = ConstraintSystem.from_bcs(space, dirichlet_bcs=dbcs, constraints=per)
    assert len(cs._pattern_plan_cache) == 0
    assert len(cs._plan_cache) == 0

    fresh_pattern = build_coupled_sparsity_pattern(
        [b.elem_dofs_np for b in space.batches], space.n_dofs
    )
    K_full = assemble_tangent_csr(space, phys, None, phys.default_params())

    @jax.jit
    def _traced_plan_and_reduce(scale: jax.Array) -> tuple[jax.Array, jax.Array]:
        plan_t = cs.build_reduction_plan(fresh_pattern)
        K_s = CSRMatrix(
            data=K_full.data * scale,
            indices=K_full.indices,
            indptr=K_full.indptr,
            shape=K_full.shape,
        )
        K_r1 = cs.reduce_matrix_csr_jax(K_s, plan_t)
        K_r2 = cs.reduce_matrix_csr(K_s)
        return K_r1.data, K_r2.data

    d1, d2 = _traced_plan_and_reduce(jnp.asarray(2.0, dtype=jnp.float64))
    np.testing.assert_allclose(np.asarray(d1), np.asarray(d2), rtol=1e-14, atol=1e-14)
    # Tracing must NOT mutate either cache on ConstraintSystem!
    assert len(cs._pattern_plan_cache) == 0
    assert len(cs._plan_cache) == 0

    # Outside tracing, caching populates _pattern_plan_cache and auto-evicts on GC.
    plan_eager = cs.build_reduction_plan(fresh_pattern)
    assert cs.build_reduction_plan(fresh_pattern) is plan_eager
    assert len(cs._pattern_plan_cache) == 1
    del fresh_pattern
    gc.collect()
    assert len(cs._pattern_plan_cache) == 0
