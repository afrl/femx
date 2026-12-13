"""Unit tests for pure-JAX learned trial/test bases, MockLearnedBasis, C^2 validation, and manifold geometry."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
from femx.reference.basis import lagrange_phi_point_jax, reference_bubble_jax


@pytest.mark.parametrize(
    "cell_type,degree",
    [
        (fx.CellType.INTERVAL, 1),
        (fx.CellType.INTERVAL, 2),
        (fx.CellType.TRIANGLE, 1),
        (fx.CellType.TRIANGLE, 2),
        (fx.CellType.QUAD, 1),
        (fx.CellType.QUAD, 2),
        (fx.CellType.TETRAHEDRON, 1),
        (fx.CellType.TETRAHEDRON, 2),
        (fx.CellType.HEXAHEDRON, 1),
        (fx.CellType.HEXAHEDRON, 2),
    ],
)
def test_lagrange_basis_matches_reference_element_all_cells(cell_type, degree):
    ref = fx.get_reference_element(cell_type, degree)
    quad = fx.make_quadrature(cell_type, ref.default_quadrature_degree())
    phi_np, dphi_np = ref.tabulate(quad.points)

    basis = fx.LagrangeBasis(cell_type, degree)
    phi_jax, dphi_jax = basis.tabulate_jax(quad.points)

    np.testing.assert_allclose(np.asarray(phi_jax), phi_np, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(dphi_jax), dphi_np, rtol=1e-13, atol=1e-14)


def test_c2_hessian_validation_rejects_relu_affine_and_zero_weights():
    """Q1/Q2 and polynomial bubbles must NOT mask ReLU, affine, or zero-weight networks."""
    for bad_act, seed in [(jax.nn.relu, 0), (jax.nn.leaky_relu, 1), (lambda x: x, 2)]:
        bad = fx.BubbleMLPBasis(
            fx.CellType.QUAD, 1, hidden_dims=(10, 10), activation=bad_act, seed=seed, output_scale=0.1
        )
        with pytest.raises(ValueError, match="trivial second-order derivative"):
            fx.validate_learned_basis(bad)

    for act in (jax.nn.tanh, jax.nn.gelu, jax.nn.silu):
        basis_ok = fx.BubbleMLPBasis(
            fx.CellType.QUAD, 1, hidden_dims=(10, 10), activation=act, seed=0, output_scale=0.05
        )
        rep = fx.validate_learned_basis(basis_ok)
        assert rep.passed
        assert rep.raw_hessian_norm > 1e-8
        assert rep.basis_hessian_norm > 1e-8
        assert rep.partition_of_unity_error < 1e-13

        if act is jax.nn.tanh:
            zero_params = basis_ok.init_params(seed=3, output_scale=0.0)
            with pytest.raises(ValueError, match="trivial second-order derivative"):
                fx.validate_learned_basis(basis_ok, zero_params)

    # Also verify degree-2 quadratic simplex (P2 triangle) does not mask ReLU!
    p2_relu = fx.BubbleMLPBasis(
        fx.CellType.TRIANGLE, 2, hidden_dims=(10, 10), activation=jax.nn.relu, seed=0, output_scale=0.1
    )
    with pytest.raises(ValueError, match="trivial second-order derivative"):
        fx.validate_learned_basis(p2_relu)
    p2_ok = fx.BubbleMLPBasis(
        fx.CellType.TRIANGLE, 2, hidden_dims=(10, 10), activation=jax.nn.tanh, seed=0, output_scale=0.05
    )
    assert fx.validate_learned_basis(p2_ok).passed


@pytest.mark.parametrize(
    "cell_type,degree,enforce_lin",
    [
        (fx.CellType.INTERVAL, 1, False),
        (fx.CellType.QUAD, 1, True),
        (fx.CellType.TRIANGLE, 2, True),
        (fx.CellType.TETRAHEDRON, 1, False),
        (fx.CellType.HEXAHEDRON, 1, True),
    ],
)
def test_bubble_mlp_conformity_pu_and_linear_completeness(cell_type, degree, enforce_lin):
    basis = fx.BubbleMLPBasis(
        cell_type,
        degree,
        hidden_dims=(12, 12),
        activation=jax.nn.tanh,
        solution_dependent=True,
        n_interior_bubbles=1,
        enforce_linear_completeness=enforce_lin,
        seed=7,
    )
    rep = fx.validate_learned_basis(basis)
    assert rep.passed

    ref = basis.ref_element
    quad = fx.make_quadrature(cell_type, 4)
    pts = jnp.asarray(quad.points, dtype=jnp.float64)
    if pts.ndim == 1:
        pts = pts[:, None]
    ref_nodes = jnp.asarray(ref.reference_nodes, dtype=jnp.float64)
    f_mids = jnp.stack([jnp.mean(ref_nodes[jnp.asarray(fn)], axis=0) for fn in ref.facet_local_nodes])

    u_e = jnp.linspace(-0.4, 0.6, ref.n_nodes, dtype=jnp.float64)[:, None]
    all_pts = jnp.concatenate([pts, ref_nodes, f_mids], axis=0)
    all_vals_batched, _ = basis.tabulate_jax(all_pts, basis.default_params(), u_e=u_e[None, ...])
    all_vals = all_vals_batched[0]

    n_q = pts.shape[0]
    n_n = ref_nodes.shape[0]
    phi_q = all_vals[:n_q]
    at_nodes = all_vals[n_q : n_q + n_n]
    at_facets = all_vals[n_q + n_n :]

    phi_nodal = phi_q[:, : ref.n_nodes]
    np.testing.assert_allclose(np.asarray(jnp.sum(phi_nodal, axis=-1)), 1.0, atol=1e-13)

    if enforce_lin:
        reconstructed_xi = phi_nodal @ ref_nodes
        np.testing.assert_allclose(np.asarray(reconstructed_xi), np.asarray(pts), atol=1e-13)

    np.testing.assert_allclose(np.asarray(at_nodes[:, : ref.n_nodes]), np.eye(ref.n_nodes), atol=1e-14)
    bnd_nodes = sorted({idx for facet in ref.facet_local_nodes for idx in facet})
    np.testing.assert_allclose(np.asarray(at_nodes[jnp.asarray(bnd_nodes), ref.n_nodes :]), 0.0, atol=1e-14)

    b_facets, lag_facets = jax.jit(
        jax.vmap(lambda x: (reference_bubble_jax(cell_type, x), lagrange_phi_point_jax(cell_type, degree, x)))
    )(f_mids)
    np.testing.assert_allclose(np.asarray(b_facets), 0.0, atol=1e-14)
    np.testing.assert_allclose(np.asarray(at_facets[:, : ref.n_nodes]), np.asarray(lag_facets), atol=1e-14)
    np.testing.assert_allclose(np.asarray(at_facets[:, ref.n_nodes :]), 0.0, atol=1e-14)


def test_partition_of_unity_mlp_vertex_shift_and_c0_shared_edge():
    """Verify shifted PU modes vanish at vertices and match identically on a shared edge."""
    basis = fx.PartitionOfUnityMLPBasis(
        fx.CellType.QUAD,
        degree=1,
        n_nodal_enrichments=2,
        n_interior_bubbles=1,
        hidden_dims=(16, 16),
        activation=jax.nn.tanh,
        solution_dependent=True,
        n_solution_components=1,
        seed=4,
    )
    rep = fx.validate_learned_basis(basis)
    assert rep.passed
    assert rep.vertex_shift_error < 1e-14

    n_dpn = basis.n_dofs_per_node
    u_A = jnp.zeros((4 * n_dpn, 1), dtype=jnp.float64)
    u_A = u_A.at[0 * n_dpn, 0].set(1.5)
    u_A = u_A.at[1 * n_dpn, 0].set(0.3)
    u_A = u_A.at[2 * n_dpn, 0].set(-0.2)
    u_A = u_A.at[3 * n_dpn, 0].set(-2.1)

    u_A_pert = u_A.at[0 * n_dpn, 0].set(-9.0).at[3 * n_dpn, 0].set(8.0)
    for eta in (-0.7, 0.0, 0.5):
        pt = jnp.array([1.0, eta], dtype=jnp.float64)
        v1 = basis.eval_point(pt, basis.default_params(), u_A)
        v2 = basis.eval_point(pt, basis.default_params(), u_A_pert)
        np.testing.assert_allclose(np.asarray(v1[: 4 * n_dpn]), np.asarray(v2[: 4 * n_dpn]), atol=1e-14)
        np.testing.assert_allclose(np.asarray(v1[4 * n_dpn :]), 0.0, atol=1e-14)


def test_custom_trial_basis_framework_agnostic_and_validation():
    def smooth_net(xi, params, u_e, z_e):
        h = jnp.sin(xi @ params["W1"] + params["b1"])
        return h @ params["W2"]

    rng = np.random.default_rng(11)
    params = {
        "W1": jnp.asarray(rng.normal(0.0, 1.0, (2, 12)), dtype=jnp.float64),
        "b1": jnp.asarray(rng.normal(0.0, 0.3, (12,)), dtype=jnp.float64),
        "W2": jnp.asarray(rng.normal(0.0, 0.1, (12, 4)), dtype=jnp.float64),
    }
    custom = fx.CustomTrialBasis(
        fx.CellType.QUAD,
        1,
        smooth_net,
        default_params=params,
        ansatz="bubble",
        enforce_linear_completeness=True,
    )
    rep = fx.validate_learned_basis(custom)
    assert rep.passed

    def relu_net(xi, params, u_e, z_e):
        return jax.nn.relu(xi @ params["W1"] + params["b1"]) @ params["W2"]

    bad_custom = fx.CustomTrialBasis(
        fx.CellType.QUAD, 1, relu_net, default_params=params, ansatz="bubble"
    )
    with pytest.raises(ValueError, match="trivial second-order derivative"):
        fx.validate_learned_basis(bad_custom)


@pytest.mark.parametrize(
    "cell_type",
    [fx.CellType.INTERVAL, fx.CellType.QUAD, fx.CellType.TRIANGLE],
)
def test_mock_learned_basis_quadratic_bubble_and_from_analytical(cell_type):
    """Verify MockLearnedBasis exact polynomial/analytical values, derivatives, and C^2 guard."""
    scale = 1.75
    mock_q = fx.MockLearnedBasis.quadratic_bubble(cell_type, scale=scale)
    assert mock_q.is_learned is True
    rep = fx.validate_learned_basis(mock_q)
    assert rep.passed
    assert rep.raw_hessian_norm > 1.0
    assert rep.partition_of_unity_error < 1e-14

    # Zero scale must fail validate_learned_basis
    with pytest.raises(ValueError, match="trivial second-order derivative"):
        fx.validate_learned_basis(mock_q, {"theta": jnp.zeros((1,), dtype=jnp.float64)})

    # Verify eval_raw_network returns scale * b_ref(xi) directly AND eval_point does NOT double-multiply
    quad = fx.make_quadrature(cell_type, 4)
    pts = jnp.asarray(quad.points, dtype=jnp.float64)
    if pts.ndim == 1:
        pts = pts[:, None]
    phi_tab, dphi_tab = mock_q.tabulate_jax(pts)
    n_lag = mock_q.n_lagrange_nodes
    p_def = mock_q.default_params()

    b_exact, db_exact, raw_vals = jax.jit(
        jax.vmap(
            lambda x: (
                scale * reference_bubble_jax(cell_type, x),
                scale * jax.jacfwd(lambda z: reference_bubble_jax(cell_type, z))(x),
                mock_q.eval_raw_network(x, p_def),
            )
        )
    )(pts)
    np.testing.assert_allclose(np.asarray(raw_vals[:, 0]), np.asarray(b_exact), rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(np.asarray(phi_tab[:, n_lag]), np.asarray(b_exact), rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(np.asarray(dphi_tab[:, n_lag, :]), np.asarray(db_exact), rtol=1e-13, atol=1e-14)

    # Verify MockLearnedBasis.from_analytical (both pre-vanishing sine bubble & auto-bubbled cosine)
    if cell_type == fx.CellType.INTERVAL:
        sin_fn = lambda xi, p: p["amp"] * jnp.sin(0.5 * jnp.pi * (xi[0] + 1.0))
        mock_sin = fx.MockLearnedBasis.from_analytical(
            fx.CellType.INTERVAL, 1, sin_fn, {"amp": jnp.array(2.3, dtype=jnp.float64)}
        )
        assert fx.validate_learned_basis(mock_sin).passed
        pt0 = jnp.array([0.25], dtype=jnp.float64)
        np.testing.assert_allclose(
            float(mock_sin.eval_point(pt0)[2]),
            2.3 * np.sin(0.5 * np.pi * 1.25),
            rtol=1e-14,
            atol=1e-15,
        )

        # Non-vanishing cosine automatically multiplied once by b_ref(xi) on dK_hat
        cos_fn = lambda xi, p: p["amp"] * jnp.cos(0.7 * xi[0])
        mock_cos = fx.MockLearnedBasis.from_analytical(
            fx.CellType.INTERVAL, 1, cos_fn, {"amp": jnp.array(1.2, dtype=jnp.float64)}
        )
        assert fx.validate_learned_basis(mock_cos).passed
        for end in (-1.0, 1.0):
            np.testing.assert_allclose(
                float(mock_cos.eval_point(jnp.array([end]))[2]), 0.0, atol=1e-15
            )


def test_manifold_element_geometry_curves_and_surfaces():
    """Verify embedded 1D curves in 2D/3D and 2D surfaces in 3D via metric G = J @ J.T."""
    # 1. Straight 3D line of length L = 5 from (0,0,0) to (3,4,0) discretized into 2 INTERVAL cells
    verts_1d3d = np.array(
        [[0.0, 0.0, 0.0], [1.5, 2.0, 0.0], [3.0, 4.0, 0.0]], dtype=np.float64
    )
    cells_1d = np.array([[0, 1], [1, 2]], dtype=np.int32)
    m_curve = fx.Mesh(verts_1d3d, cells_1d, fx.CellType.INTERVAL, degree=1)
    sp_curve = fx.FunctionSpace(m_curve, n_components=3)
    np.testing.assert_allclose(np.asarray(sp_curve.geometry.element_volumes), [2.5, 2.5], rtol=1e-14)
    # Tangential gradient of linear coordinate s along unit vector e = [0.6, 0.8, 0.0]:
    # phi_1 = (1 + xi)/2 -> dphi_1 / dx = (1 / L_elem) * e = [0.24, 0.32, 0.0]
    np.testing.assert_allclose(
        np.asarray(sp_curve.geometry.dphi_dx[0, 0, 1, :]),
        np.array([0.6 / 2.5, 0.8 / 2.5, 0.0]),
        rtol=1e-14,
        atol=1e-15,
    )

    # Degenerate zero-length embedded 3D interval raises ValueError("Inverted or degenerate")
    verts_deg = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=np.float64)
    m_deg = fx.Mesh(verts_deg, np.array([[0, 1]], dtype=np.int32), fx.CellType.INTERVAL, degree=1)
    with pytest.raises(ValueError, match="Inverted or degenerate"):
        fx.FunctionSpace(m_deg, n_components=3)

    # 2. Tilted 2D rectangle of width 2 along [1,0,0] and height 3 along [0, 0.6, 0.8] -> area = 6.0
    verts_surf = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.8, 2.4],
            [0.0, 1.8, 2.4],
        ],
        dtype=np.float64,
    )
    m_quad3d = fx.Mesh(verts_surf, np.array([[0, 1, 2, 3]], dtype=np.int32), fx.CellType.QUAD, degree=1)
    sp_surf = fx.FunctionSpace(m_quad3d, n_components=1)
    np.testing.assert_allclose(np.asarray(sp_surf.geometry.element_volumes), [6.0], rtol=1e-14)

    # Collinear degenerate triangle in 3D raises ValueError("Inverted or degenerate")
    verts_col = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], dtype=np.float64)
    m_tri_deg = fx.Mesh(verts_col, np.array([[0, 1, 2]], dtype=np.int32), fx.CellType.TRIANGLE, degree=1)
    with pytest.raises(ValueError, match="Inverted or degenerate"):
        fx.FunctionSpace(m_tri_deg, n_components=1)


@pytest.mark.parametrize("cell_type", [fx.CellType.INTERVAL, fx.CellType.TRIANGLE, fx.CellType.QUAD])
def test_hierarchical_test_basis_nodal_pu_gram_full_rank(cell_type: fx.CellType):
    """Verify nodal PU test functions in HierarchicalTestBasis are linearly independent."""
    tbasis = fx.HierarchicalTestBasis(cell_type, degree=1, n_interior_bubbles=1, n_nodal_enrichments=2)
    quad = fx.make_quadrature(cell_type, tbasis.default_quadrature_degree())
    pts = jnp.asarray(quad.points, dtype=jnp.float64)
    if pts.ndim == 1:
        pts = pts[:, None]
    wts = jnp.asarray(quad.weights, dtype=jnp.float64)
    psi_q, _ = tbasis.tabulate_jax(pts)
    gram = np.asarray(jnp.einsum("qi,q,qj->ij", psi_q, wts, psi_q))
    assert np.linalg.matrix_rank(gram, tol=1e-12) == tbasis.n_local_shape_functions
