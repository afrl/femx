"""Unit, mock-up, and end-to-end AD tests for differentiable & ML-learned quadrature in femx."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx


@pytest.mark.parametrize(
    "cell_type,degree",
    [
        (fx.CellType.INTERVAL, 3),
        (fx.CellType.TRIANGLE, 3),
        (fx.CellType.QUAD, 3),
        (fx.CellType.TETRAHEDRON, 2),
        (fx.CellType.HEXAHEDRON, 2),
    ],
)
def test_domain_and_weight_maps_roundtrip_all_cells(cell_type, degree):
    base = fx.make_quadrature(cell_type, degree)
    raw_pts = fx.map_cell_to_unconstrained(cell_type, base.points)
    pts_rt = fx.map_unconstrained_to_cell(cell_type, raw_pts)
    raw_wts = fx.map_weights_to_unconstrained(cell_type, base.weights)
    wts_rt = fx.map_unconstrained_to_weights(cell_type, raw_wts)

    expected_pts = np.asarray(base.points, dtype=np.float64)
    if expected_pts.ndim == 1:
        expected_pts = expected_pts[:, None]
    np.testing.assert_allclose(np.asarray(pts_rt), expected_pts, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(np.asarray(wts_rt), base.weights, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(float(jnp.sum(wts_rt)), fx.reference_cell_volume(cell_type), rtol=1e-14)


def test_mock_learned_quadrature_matches_known_gauss_rule_exact_bvp():
    """Wrap known Gauss rules as MockLearnedQuadrature and verify bit-level agreement on 2D/3D BVPs."""
    # 1. 2D QUAD linear elasticity with body force
    mesh = fx.rectangle_quad(6, 4, bounds=((0.0, 2.0), (0.0, 1.0)))
    phys = fx.LinearElasticity(E=100.0, nu=0.3, dim=2, formulation="plane_stress")
    base_quad = fx.make_quadrature(fx.CellType.QUAD, 3)
    mock_quad = fx.MockLearnedQuadrature(base_quad)
    rep = fx.validate_learned_quadrature(mock_quad, require_linear_exactness=True)
    assert rep.passed
    assert rep.max_volume_error < 1e-14
    assert rep.max_centroid_error < 1e-13
    assert rep.min_weight > 0.0

    space_ref = fx.FunctionSpace(mesh, n_components=2, quadrature=base_quad)
    space_ml = fx.FunctionSpace(mesh, n_components=2, quadrature=mock_quad)
    assert space_ml.has_learned_quadrature
    assert not space_ml.has_per_element_quadrature

    def bforce(x):
        return jnp.stack([0.2 * jnp.sin(jnp.pi * x[:, 0]), -1.5 * (1.0 + x[:, 1])], axis=-1)

    left_nodes = np.where(np.isclose(mesh.vertices[:, 0], 0.0))[0]
    bcs = [fx.DirichletBC(left_nodes, (0.0, 0.0))]
    prob_ref = fx.Problem(space_ref, phys, dirichlet_bcs=bcs, body_force=bforce)
    prob_ml = fx.Problem(space_ml, phys, dirichlet_bcs=bcs, body_force=bforce)

    cfg = fx.SolverConfig(method="direct")
    sol_ref = prob_ref.solve(cfg)
    sol_ml = prob_ml.solve(cfg)
    np.testing.assert_allclose(np.asarray(sol_ml.u_flat), np.asarray(sol_ref.u_flat), rtol=1e-12, atol=1e-13)

    # 2. 3D HEXAHEDRON heat diffusion
    mesh3d = fx.unit_cube_hex(3, 3, 3)
    phys3d = fx.HeatDiffusion(1.0, dim=3)
    base_hex = fx.make_quadrature(fx.CellType.HEXAHEDRON, 2)
    mock_hex = fx.MockLearnedQuadrature(base_hex)
    assert fx.validate_learned_quadrature(mock_hex, require_linear_exactness=True).passed

    sp3_ref = fx.FunctionSpace(mesh3d, n_components=1, quadrature=base_hex)
    sp3_ml = fx.FunctionSpace(mesh3d, n_components=1, quadrature=mock_hex)
    bcs3 = [
        fx.DirichletBC(np.where(np.isclose(mesh3d.vertices[:, 0], 0.0))[0], 0.0),
        fx.DirichletBC(np.where(np.isclose(mesh3d.vertices[:, 0], 1.0))[0], 1.0),
    ]
    bf3 = lambda x: 2.0 * jnp.cos(jnp.pi * x[:, 0]) * jnp.sin(jnp.pi * x[:, 1])
    u3_ref = fx.Problem(sp3_ref, phys3d, dirichlet_bcs=bcs3, body_force=bf3).solve(cfg).u_flat
    u3_ml = fx.Problem(sp3_ml, phys3d, dirichlet_bcs=bcs3, body_force=bf3).solve(cfg).u_flat
    np.testing.assert_allclose(np.asarray(u3_ml), np.asarray(u3_ref), rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("operator", ["csr", "matrix_free"])
def test_differentiable_solve_wrt_quadrature_linear_and_nonlinear_vs_fd(operator: str):
    """Exact jax.grad & jax.jacfwd wrt quadrature parameters (including body_force!) vs finite diff."""
    mesh = fx.unit_square_quad(4, 4)
    # Use a spatially varying heat problem so changing quadrature points/weights visibly changes u_h
    phys = fx.HeterogeneousPhysics(
        fx.HeatDiffusion(1.0, dim=2),
        property_map=lambda x, p: p["k0"]
        * (1.0 + 2.5 * jnp.sin(2.0 * jnp.pi * x[..., 0]) ** 2 * jnp.cos(jnp.pi * x[..., 1]) ** 2),
        default_params={"k0": jnp.asarray(1.0, dtype=jnp.float64)},
    )
    mock_quad = fx.MockLearnedQuadrature(cell_type=fx.CellType.QUAD, degree=2)
    space = fx.FunctionSpace(mesh, n_components=1, quadrature=mock_quad)
    bcs = [
        fx.DirichletBC(np.where(np.isclose(mesh.vertices[:, 0], 0.0))[0], 0.0),
        fx.DirichletBC(np.where(np.isclose(mesh.vertices[:, 0], 1.0))[0], 1.0),
    ]
    body_fn = lambda x: 5.0 * jnp.exp(-4.0 * ((x[:, 0] - 0.5) ** 2 + (x[:, 1] - 0.5) ** 2))
    prob = fx.Problem(space, phys, dirichlet_bcs=bcs, body_force=body_fn)

    cfg = fx.SolverConfig(
        method="direct" if operator == "csr" else "cg",
        operator=operator,
        rtol=1e-12,
        atol=1e-14,
    )
    solve_q = prob.differentiable_solve(cfg, wrt="quadrature")

    qp0 = {
        "delta_points": jnp.array([[0.05, -0.04], [-0.03, 0.06], [0.02, 0.03], [-0.04, -0.02]], dtype=jnp.float64),
        "delta_weights": jnp.array([0.08, -0.05, 0.04, -0.07], dtype=jnp.float64),
    }
    w_obj = jnp.sin(jnp.linspace(0.2, 2.5, space.n_dofs, dtype=jnp.float64))

    def loss_fn(qp):
        u = solve_q(qp)
        return 0.5 * jnp.sum((u - w_obj) ** 2)

    grads_ad = jax.grad(loss_fn)(qp0)
    eps = 1e-6
    for key in ("delta_points", "delta_weights"):
        g_ad = np.asarray(grads_ad[key])
        g_fd = np.zeros_like(g_ad)
        flat_ref = np.asarray(qp0[key]).ravel()
        for idx in range(flat_ref.size):
            e_i = np.zeros_like(flat_ref)
            e_i[idx] = eps
            qp_p = {**qp0, key: qp0[key] + jnp.asarray(e_i.reshape(g_ad.shape))}
            qp_m = {**qp0, key: qp0[key] - jnp.asarray(e_i.reshape(g_ad.shape))}
            g_fd.ravel()[idx] = (float(loss_fn(qp_p)) - float(loss_fn(qp_m))) / (2.0 * eps)
        assert float(np.linalg.norm(g_fd)) > 1e-5, f"Expected non-trivial quadrature sensitivity for {key}"
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-7)

    # Also test nonlinear hyperelasticity wrt="quadrature" (CSR direct)
    if operator == "csr":
        mesh_nl = fx.rectangle_quad(3, 2, bounds=((0.0, 1.5), (0.0, 1.0)))
        phys_nl = fx.Hyperelasticity(E=10.0, nu=0.3, dim=2)
        sp_nl = fx.FunctionSpace(mesh_nl, n_components=2, quadrature=mock_quad)
        bcs_nl = [
            fx.DirichletBC(np.where(np.isclose(mesh_nl.vertices[:, 0], 0.0))[0], (0.0, 0.0)),
            fx.DirichletBC(np.where(np.isclose(mesh_nl.vertices[:, 0], 1.5))[0], (0.15, 0.05)),
        ]
        prob_nl = fx.Problem(sp_nl, phys_nl, dirichlet_bcs=bcs_nl, body_force=(0.0, -0.5))
        solve_nl_q = prob_nl.differentiable_solve(
            fx.SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-12),
            wrt="quadrature",
        )
        loss_nl = lambda qp: jnp.sum(solve_nl_q(qp) ** 2)
        g_nl_ad = jax.grad(loss_nl)(qp0)
        e0 = jnp.zeros_like(qp0["delta_weights"]).at[0].set(eps)
        fd_w0 = (
            float(loss_nl({**qp0, "delta_weights": qp0["delta_weights"] + e0}))
            - float(loss_nl({**qp0, "delta_weights": qp0["delta_weights"] - e0}))
        ) / (2.0 * eps)
        np.testing.assert_allclose(float(g_nl_ad["delta_weights"][0]), fd_w0, rtol=1e-6, atol=1e-7)


def test_parameterized_quadrature_training_improves_accuracy():
    """Train a 2x2 ParameterizedQuadrature end-to-end against a high-order Gauss reference solve."""
    mesh = fx.unit_square_quad(4, 4)
    phys = fx.HeterogeneousPhysics(
        fx.HeatDiffusion(1.0, dim=2),
        property_map=lambda x, p: p["k0"]
        * (1.0 + 4.0 * jnp.exp(-12.0 * ((x[..., 0] - 0.52) ** 2 + (x[..., 1] - 0.48) ** 2))),
        default_params={"k0": jnp.asarray(1.0, dtype=jnp.float64)},
    )
    bcs = [
        fx.DirichletBC(np.where(np.isclose(mesh.vertices[:, 0], 0.0))[0], 0.0),
        fx.DirichletBC(np.where(np.isclose(mesh.vertices[:, 0], 1.0))[0], 1.0),
    ]
    bf = lambda x: 6.0 * jnp.exp(-10.0 * ((x[:, 0] - 0.5) ** 2 + (x[:, 1] - 0.5) ** 2))

    # High-order reference solution on the same coarse mesh (degree 7 Gauss -> 16 pts/cell)
    sp_ref = fx.FunctionSpace(mesh, n_components=1, quadrature=fx.make_quadrature(fx.CellType.QUAD, 7))
    u_ref = fx.Problem(sp_ref, phys, dirichlet_bcs=bcs, body_force=bf).solve(fx.SolverConfig(method="direct")).u_flat

    # Start a 4-point ParameterizedQuadrature from a deliberately poor initial rule
    pquad = fx.ParameterizedQuadrature(fx.CellType.QUAD, n_points=4, seed=42)
    sp_ml = fx.FunctionSpace(mesh, n_components=1, quadrature=pquad)
    prob_ml = fx.Problem(sp_ml, phys, dirichlet_bcs=bcs, body_force=bf)
    solve_q = prob_ml.differentiable_solve(fx.SolverConfig(method="direct"), wrt="quadrature")

    def loss_fn(qp):
        diff = solve_q(qp) - u_ref
        return jnp.mean(diff * diff)

    qp = pquad.default_params()
    loss0 = float(loss_fn(qp))
    val_and_grad = jax.jit(jax.value_and_grad(loss_fn))

    # Simple Adam optimization in pure JAX
    m_st = jax.tree_util.tree_map(jnp.zeros_like, qp)
    v_st = jax.tree_util.tree_map(jnp.zeros_like, qp)
    lr = 0.08
    for step in range(1, 61):
        _, grads = val_and_grad(qp)
        m_st = jax.tree_util.tree_map(lambda m, g: 0.9 * m + 0.1 * g, m_st, grads)
        v_st = jax.tree_util.tree_map(lambda v, g: 0.999 * v + 0.001 * g * g, v_st, grads)
        m_hat = jax.tree_util.tree_map(lambda m: m / (1.0 - 0.9**step), m_st)
        v_hat = jax.tree_util.tree_map(lambda v: v / (1.0 - 0.999**step), v_st)
        qp = jax.tree_util.tree_map(
            lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + 1e-8), qp, m_hat, v_hat
        )

    loss_final = float(loss_fn(qp))
    assert loss_final < 0.05 * loss0, f"Expected >20x MSE reduction, got {loss0:.3e} -> {loss_final:.3e}"
    # Learned rule remains physically valid by construction
    rep = fx.validate_learned_quadrature(pquad, qp)
    assert rep.passed and rep.min_weight > 0.0 and rep.max_volume_error < 1e-13


def test_adaptive_mlp_quadrature_per_element_patch_test_pg_and_joint_ad():
    """Verify per-element AdaptiveMLPQuadrature on Bubnov-Galerkin & Petrov-Galerkin spaces,
    constant-strain patch test, and exact joint AD via wrt='all'.
    """
    mesh = fx.unit_square_quad(4, 3)
    # Per-element features: element centroid coordinates (E, 2)
    cell_centers = np.mean(mesh.vertices[mesh.cells], axis=1)

    aquad = fx.AdaptiveMLPQuadrature(
        fx.CellType.QUAD,
        n_cell_features=2,
        base_degree=2,
        hidden_dims=(8, 8),
        output_scale=0.15,
        seed=5,
    )
    rep = fx.validate_learned_quadrature(aquad, cell_features_sample=cell_centers[:3])
    assert rep.passed and rep.is_per_element
    assert rep.max_volume_error < 1e-14

    # 1. Constant-strain elasticity patch test must still pass to machine precision!
    phys_el = fx.LinearElasticity(E=100.0, nu=0.3, dim=2, formulation="plane_stress")
    sp_el = fx.FunctionSpace(
        mesh, n_components=2, quadrature=aquad, cell_features=cell_centers
    )
    assert sp_el.has_per_element_quadrature
    # Verify elements actually received distinct quadrature points & weights!
    pts_e, wts_e = aquad.evaluate_jax(cell_features=sp_el.cell_features)
    assert float(jnp.std(pts_e, axis=0).max()) > 1e-3
    assert float(jnp.std(wts_e, axis=0).max()) > 1e-3

    # Exact linear displacement field u(x, y) = [0.02*x + 0.01*y, -0.01*x + 0.015*y]
    u_lin = lambda x: jnp.stack([0.02 * x[:, 0] + 0.01 * x[:, 1], -0.01 * x[:, 0] + 0.015 * x[:, 1]], axis=-1)
    all_bndry = mesh.boundary_vertices()
    prob_patch = fx.Problem(
        sp_el,
        phys_el,
        dirichlet_bcs=[fx.DirichletBC(all_bndry, u_lin)],
    )
    sol_patch = prob_patch.solve(fx.SolverConfig(method="direct"))
    assert sol_patch.l2_error(u_lin) < 1e-13

    # 2. Composition with Petrov-Galerkin BubbleMLPBasis + condensed interior + joint wrt='all' AD
    trial_basis = fx.BubbleMLPBasis(
        fx.CellType.QUAD,
        1,
        hidden_dims=(8, 8),
        activation=jax.nn.tanh,
        n_interior_bubbles=1,
        n_cell_features=2,
        seed=3,
        output_scale=0.05,
    )
    sp_pg = fx.FunctionSpace(
        mesh,
        n_components=1,
        quadrature=aquad,
        trial_basis=trial_basis,
        condense_interior=True,
        cell_features=cell_centers,
    )
    phys_h = fx.HeterogeneousPhysics(
        fx.HeatDiffusion(1.0, dim=2),
        property_map=lambda x, p: p["k0"] * (1.0 + 1.5 * x[..., 0] * x[..., 1]),
        default_params={"k0": jnp.asarray(1.0, dtype=jnp.float64)},
    )
    bcs_h = [
        fx.DirichletBC(np.where(np.isclose(mesh.vertices[:, 0], 0.0))[0], 0.0),
        fx.DirichletBC(np.where(np.isclose(mesh.vertices[:, 0], 1.0))[0], 1.0),
    ]
    prob_pg = fx.Problem(sp_pg, phys_h, dirichlet_bcs=bcs_h, body_force=lambda x: 2.0 + x[:, 0])
    sol_pg = prob_pg.solve(fx.SolverConfig(method="direct"))
    assert sol_pg.residual_norm < 1e-11
    assert sol_pg.u_interior is not None

    solve_all = prob_pg.differentiable_solve(fx.SolverConfig(method="direct"), wrt="all")
    arg0 = {
        "physics": phys_h.default_params(),
        "basis": trial_basis.default_params(),
        "quadrature": aquad.default_params(),
    }
    loss_all = lambda a: 0.5 * jnp.sum(solve_all(a) ** 2)
    grads_all = jax.grad(loss_all)(arg0)

    # Check finite-difference agreement for physics k0 and quadrature base_delta_weights[0]
    eps = 1e-6
    fd_k0 = (
        float(loss_all({**arg0, "physics": {"k0": 1.0 + eps}}))
        - float(loss_all({**arg0, "physics": {"k0": 1.0 - eps}}))
    ) / (2.0 * eps)
    np.testing.assert_allclose(float(grads_all["physics"]["k0"]), fd_k0, rtol=1e-6, atol=1e-7)

    e0 = jnp.zeros_like(arg0["quadrature"]["base_delta_weights"]).at[0].set(eps)
    q_p = {**arg0["quadrature"], "base_delta_weights": arg0["quadrature"]["base_delta_weights"] + e0}
    q_m = {**arg0["quadrature"], "base_delta_weights": arg0["quadrature"]["base_delta_weights"] - e0}
    fd_qw0 = (
        float(loss_all({**arg0, "quadrature": q_p}))
        - float(loss_all({**arg0, "quadrature": q_m}))
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        float(grads_all["quadrature"]["base_delta_weights"][0]), fd_qw0, rtol=1e-6, atol=1e-7
    )


def test_custom_learned_quadrature_and_validation_rejects_invalid_rules():
    # Valid CustomLearnedQuadrature
    base = fx.make_quadrature(fx.CellType.TRIANGLE, 2)
    p_def = {
        "raw_p": fx.map_cell_to_unconstrained(fx.CellType.TRIANGLE, base.points),
        "raw_w": fx.map_weights_to_unconstrained(fx.CellType.TRIANGLE, base.weights),
    }
    custom_q = fx.CustomLearnedQuadrature(
        fx.CellType.TRIANGLE,
        base.n_points,
        lambda p, _z: (
            fx.map_unconstrained_to_cell(fx.CellType.TRIANGLE, p["raw_p"]),
            fx.map_unconstrained_to_weights(fx.CellType.TRIANGLE, p["raw_w"]),
        ),
        p_def,
        degree=2,
    )
    assert fx.validate_learned_quadrature(custom_q, require_linear_exactness=True).passed

    # 1. Negative weight rejected
    bad_neg = fx.CustomLearnedQuadrature(
        fx.CellType.INTERVAL,
        2,
        lambda p, _z: (jnp.array([[-0.5], [0.5]]), jnp.array([2.5, -0.5])),
        {},
    )
    with pytest.raises(ValueError, match="strictly positive"):
        fx.validate_learned_quadrature(bad_neg, check_grad=False)

    # 2. Wrong volume sum rejected
    bad_vol = fx.CustomLearnedQuadrature(
        fx.CellType.INTERVAL,
        2,
        lambda p, _z: (jnp.array([[-0.5], [0.5]]), jnp.array([0.8, 0.8])),
        {},
    )
    with pytest.raises(ValueError, match="reference cell volume"):
        fx.validate_learned_quadrature(bad_vol, check_grad=False)

    # 3. Point outside reference cell rejected
    bad_dom = fx.CustomLearnedQuadrature(
        fx.CellType.QUAD,
        2,
        lambda p, _z: (jnp.array([[1.2, 0.0], [0.0, 0.0]]), jnp.array([2.0, 2.0])),
        {},
    )
    with pytest.raises(ValueError, match="strictly inside"):
        fx.validate_learned_quadrature(bad_dom, check_grad=False)

    # 4. wrt='quadrature' on standard non-learned space rejected fail-fast
    mesh = fx.unit_square_quad(2, 2)
    sp_std = fx.FunctionSpace(mesh, n_components=1)
    prob_std = fx.Problem(sp_std, fx.HeatDiffusion(1.0, dim=2))
    with pytest.raises(ValueError, match="LearnedQuadrature"):
        prob_std.differentiable_solve(wrt="quadrature")
