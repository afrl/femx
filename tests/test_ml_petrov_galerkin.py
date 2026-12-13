"""End-to-end tests for Petrov-Galerkin learned bases, MockLearnedBasis, and Problem extension seams."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx


def test_mock_learned_basis_reproduces_exact_p2_on_coarse_mesh_and_2d():
    """Coarse P1 mesh with MockLearnedBasis.quadratic_bubble matches exact P2 FEA to <= 1e-11."""
    # Non-polynomial forcing f(x) = exp(x) * sin(2 pi x) + 3 x^2 so P2 FEA != P1 FEA,
    # testing exact algebraic equivalence of P1 + MockLearnedBasis(theta != 0) with P2 FEA!
    f_rhs = lambda x: jnp.exp(x[:, 0]) * jnp.sin(2.0 * jnp.pi * x[:, 0]) + 3.0 * (x[:, 0] ** 2)

    m_p1 = fx.unit_interval(5, degree=1)
    m_p2 = m_p1.to_quadratic()
    phys_1d = fx.HeatDiffusion(conductivity=1.7, dim=1)

    bc_p1 = [
        fx.DirichletBC.from_predicate(m_p1, lambda x: np.isclose(x[:, 0], 0.0), value=0.2),
        fx.DirichletBC.from_predicate(m_p1, lambda x: np.isclose(x[:, 0], 1.0), value=-0.4),
    ]
    bc_p2 = [
        fx.DirichletBC.from_predicate(m_p2, lambda x: np.isclose(x[:, 0], 0.0), value=0.2),
        fx.DirichletBC.from_predicate(m_p2, lambda x: np.isclose(x[:, 0], 1.0), value=-0.4),
    ]

    # Reference standard P2 (degree=2) FEA solution
    sp_p2 = fx.FunctionSpace(m_p2, 1, quadrature_degree=6)
    sol_p2 = fx.Problem(sp_p2, phys_1d, dirichlet_bcs=bc_p2, body_force=f_rhs).solve(
        fx.SolverConfig(method="direct", rtol=1e-13, atol=1e-15)
    )

    # Coarse P1 mesh + MockLearnedBasis.quadratic_bubble (non-unit scale=2.3)
    mock_b = fx.MockLearnedBasis.quadratic_bubble(fx.CellType.INTERVAL, scale=2.3)
    sp_cond = fx.FunctionSpace(m_p1, 1, trial_basis=mock_b, condense_interior=True, quadrature_degree=6)
    sp_full = fx.FunctionSpace(m_p1, 1, trial_basis=mock_b, condense_interior=False, quadrature_degree=6)

    cfg = fx.SolverConfig(method="direct", rtol=1e-13, atol=1e-15)
    sol_cond = fx.Problem(sp_cond, phys_1d, dirichlet_bcs=bc_p1, body_force=f_rhs).solve(cfg)
    sol_full = fx.Problem(sp_full, phys_1d, dirichlet_bcs=bc_p1, body_force=f_rhs).solve(cfg)

    # Compare vertex values, quadrature primary field u_q, and derived heat_flux against P2 FEA!
    np.testing.assert_allclose(np.asarray(sol_cond.u), np.asarray(sol_p2.u[: m_p1.n_vertices]), atol=1e-12)
    np.testing.assert_allclose(np.asarray(sol_full.u), np.asarray(sol_p2.u[: m_p1.n_vertices]), atol=1e-12)

    uq_p2, gq_p2 = sol_p2._quadrature_primary_fields()
    uq_cond, gq_cond = sol_cond._quadrature_primary_fields()
    uq_full, gq_full = sol_full._quadrature_primary_fields()
    np.testing.assert_allclose(np.asarray(uq_cond), np.asarray(uq_p2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(uq_full), np.asarray(uq_p2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(gq_cond), np.asarray(gq_p2), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.asarray(gq_full), np.asarray(gq_p2), rtol=1e-11, atol=1e-12)

    # Exact quadratic manufactured solution u(x) = 1.5 x (1 - x) + 0.3 x -> 0 error to <= 1e-13!
    u_quad_ex = lambda x: 1.5 * x[:, 0] * (1.0 - x[:, 0]) + 0.3 * x[:, 0]
    bc_q = [
        fx.DirichletBC.from_predicate(m_p1, lambda x: np.isclose(x[:, 0], 0.0), value=0.0),
        fx.DirichletBC.from_predicate(m_p1, lambda x: np.isclose(x[:, 0], 1.0), value=0.3),
    ]
    sol_q = fx.Problem(sp_cond, phys_1d, dirichlet_bcs=bc_q, body_force=3.0 * 1.7).solve(cfg)
    assert sol_q.l2_error(u_quad_ex) < 1e-13

    # 2D QUAD & TRIANGLE MockLearnedBasis end-to-end solve + differentiable_solve(wrt='both')
    for m2, ct in [
        (fx.unit_square_quad(3, 3), fx.CellType.QUAD),
        (fx.unit_square_tri(3, 3), fx.CellType.TRIANGLE),
    ]:
        mb2 = fx.MockLearnedBasis.quadratic_bubble(ct, scale=1.4)
        sp2 = fx.FunctionSpace(m2, 1, trial_basis=mb2, condense_interior=False, quadrature_degree=5)
        p2 = fx.HeatDiffusion(conductivity=2.0, dim=2)
        prob2 = fx.Problem(sp2, p2, dirichlet_bcs=[fx.DirichletBC.on_boundary(m2, 0.0)], body_force=4.0)
        s2 = prob2.solve(cfg)
        assert s2.residual_norm < 1e-12
        assert float(jnp.max(s2.u_flat)) > 0.0

        if ct == fx.CellType.QUAD:
            # Test differentiable_solve wrt="both" with 2-tuple (params, basis_params)
            diff_both = prob2.differentiable_solve(cfg, wrt="both")
            bp0 = mb2.default_params()
            k0 = p2.default_params()

            @jax.jit
            def loss_both(pair):
                return 0.5 * jnp.sum(diff_both(pair) ** 2)

            gk, gbp = jax.jit(jax.grad(loss_both))((k0, bp0))
            eps = 1e-6
            fd_k = float((loss_both((k0 + eps, bp0)) - loss_both((k0 - eps, bp0))) / (2.0 * eps))
            np.testing.assert_allclose(float(gk), fd_k, rtol=1e-6, atol=1e-8)
            assert np.all(np.isfinite(np.asarray(gbp["theta"])))


def test_petrov_galerkin_patch_tests_heat_and_elasticity():
    """Linearly complete a-priori BubbleMLPBasis reproduces linear fields and derived fluxes/stresses."""
    mesh = fx.unit_square_quad(4, 4, degree=1)
    basis = fx.BubbleMLPBasis(
        fx.CellType.QUAD,
        1,
        hidden_dims=(12, 12),
        activation=jax.nn.tanh,
        solution_dependent=False,
        enforce_linear_completeness=True,
        seed=0,
        output_scale=0.15,
    )
    cfg = fx.SolverConfig(method="direct", rtol=1e-12, atol=1e-14)

    k = 3.5
    space_h = fx.FunctionSpace(mesh, n_components=1, trial_basis=basis, quadrature_degree=5)
    assert space_h.is_petrov_galerkin and space_h.has_learned_basis
    phys_h = fx.HeatDiffusion(conductivity=k, dim=2)
    bc_h = fx.DirichletBC.on_boundary(mesh, lambda x: 2.0 * x[:, 0] - 3.0 * x[:, 1] + 5.0)
    prob_h = fx.Problem(space_h, phys_h, dirichlet_bcs=[bc_h])
    assert prob_h.effective_is_linear
    assert not prob_h.effective_is_symmetric

    sol_h = prob_h.solve(cfg)
    assert sol_h.l2_error(lambda x: 2.0 * x[:, 0] - 3.0 * x[:, 1] + 5.0) < 1e-10
    flux = sol_h.compute_derived("heat_flux")
    assert flux.l2_error(lambda x: np.tile([-2.0 * k, 3.0 * k], (x.shape[0], 1))) < 1e-10

    space_e = fx.FunctionSpace(mesh, n_components=2, trial_basis=basis, quadrature_degree=5)
    phys_e = fx.LinearElasticity(E=100.0, nu=0.3, dim=2, formulation="plane_stress")

    def u_exact(x):
        return np.column_stack([0.02 * x[:, 0] + 0.01 * x[:, 1], -0.01 * x[:, 0] + 0.03 * x[:, 1]])

    bc_e = fx.DirichletBC.on_boundary(mesh, u_exact)
    prob_e = fx.Problem(space_e, phys_e, dirichlet_bcs=[bc_e])
    sol_e = prob_e.solve(cfg)
    assert sol_e.l2_error(u_exact) < 1e-10
    strain = sol_e.compute_derived("strain")
    eps_exact = np.array([[0.02, 0.0], [0.0, 0.03]])
    assert strain.l2_error(lambda x: np.broadcast_to(eps_exact, (x.shape[0], 2, 2))) < 1e-10


def test_static_condensation_matches_uncondensed_bubbles_exactly():
    """condense_interior=True and condense_interior=False yield identical nodal & quadrature fields."""
    mesh = fx.unit_square_quad(4, 4, degree=1)
    basis = fx.BubbleMLPBasis(
        fx.CellType.QUAD,
        1,
        hidden_dims=(12, 12),
        activation=jax.nn.tanh,
        n_interior_bubbles=2,
        seed=5,
        output_scale=0.1,
    )
    phys = fx.HeatDiffusion(conductivity=2.0, dim=2)
    bc_left = fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 0.0), value=1.0)
    bc_right = fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=0.0)
    nbc_top = fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 1], 1.0), value=0.5)
    body_fn = lambda x: 10.0 * jnp.sin(jnp.pi * x[:, 0]) * jnp.sin(jnp.pi * x[:, 1])

    space_cond = fx.FunctionSpace(mesh, 1, trial_basis=basis, condense_interior=True, quadrature_degree=6)
    space_full = fx.FunctionSpace(mesh, 1, trial_basis=basis, condense_interior=False, quadrature_degree=6)
    assert space_cond.n_dofs == mesh.n_vertices
    assert space_full.n_dofs == mesh.n_vertices + 2 * mesh.n_cells

    prob_cond = fx.Problem(space_cond, phys, dirichlet_bcs=[bc_left, bc_right], neumann_bcs=[nbc_top], body_force=body_fn)
    prob_full = fx.Problem(space_full, phys, dirichlet_bcs=[bc_left, bc_right], neumann_bcs=[nbc_top], body_force=body_fn)

    cfg = fx.SolverConfig(method="direct", rtol=1e-12, atol=1e-14)
    sol_cond = prob_cond.solve(cfg)
    sol_full = prob_full.solve(cfg)

    np.testing.assert_allclose(np.asarray(sol_cond.u), np.asarray(sol_full.u), rtol=1e-10, atol=1e-11)
    u_int_full = np.asarray(sol_full.u_flat[mesh.n_vertices :]).reshape(mesh.n_cells, 2, 1)
    assert sol_cond.u_interior is not None
    np.testing.assert_allclose(np.asarray(sol_cond.u_interior), u_int_full, rtol=1e-10, atol=1e-11)

    q_cond = np.asarray(sol_cond.compute_derived("heat_flux").quadrature_values)
    q_full = np.asarray(sol_full.compute_derived("heat_flux").quadrature_values)
    np.testing.assert_allclose(q_cond, q_full, rtol=1e-10, atol=1e-11)


def test_shifted_nodal_pu_petrov_galerkin_and_dirichlet_zeroing():
    """Shifted nodal PU basis enforces primary Dirichlet values and zeros enrichment DOFs on Gamma_D."""
    mesh = fx.unit_square_quad(4, 4, degree=1)
    basis = fx.PartitionOfUnityMLPBasis(
        fx.CellType.QUAD,
        1,
        n_nodal_enrichments=1,
        hidden_dims=(12, 12),
        activation=jax.nn.tanh,
        solution_dependent=True,
        n_solution_components=1,
        seed=2,
        output_scale=0.05,
    )
    space = fx.FunctionSpace(mesh, 1, trial_basis=basis, quadrature_degree=5)
    phys = fx.HeatDiffusion(conductivity=1.5, dim=2)
    bc_left = fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 0.0), value=2.0)
    bc_right = fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=0.0)
    nbc_top = fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 1], 1.0), value=0.4)

    prob = fx.Problem(space, phys, dirichlet_bcs=[bc_left, bc_right], neumann_bcs=[nbc_top], body_force=3.0)
    assert not prob.effective_is_linear
    cfg = fx.SolverConfig(
        method="direct",
        nonlinear_method="picard",
        picard_relaxation=0.85,
        nonlinear_max_iter=40,
        nonlinear_rtol=1e-10,
        nonlinear_atol=1e-11,
        rtol=1e-12,
        atol=1e-14,
    )
    sol = prob.solve(cfg)
    assert bool(sol.solver_info.converged)
    assert sol.residual_norm < 1e-9

    left_nodes = bc_left.nodes
    np.testing.assert_allclose(np.asarray(sol.u[left_nodes, 0]), 2.0, atol=1e-13)
    left_enrich_dofs = space.enrichment_dof_index(left_nodes)
    np.testing.assert_allclose(np.asarray(sol.u_flat[left_enrich_dofs]), 0.0, atol=1e-13)


def test_solution_dependent_basis_picard_and_exact_ift_ad():
    """Picard lagged-basis solve + exact IFT jax.grad matches central FD."""
    mesh = fx.unit_square_quad(3, 3, degree=1)
    basis_h = fx.BubbleMLPBasis(
        fx.CellType.QUAD,
        1,
        hidden_dims=(10, 10),
        activation=jax.nn.tanh,
        solution_dependent=True,
        n_solution_components=1,
        seed=3,
        output_scale=0.12,
    )
    space_h = fx.FunctionSpace(mesh, 1, trial_basis=basis_h, quadrature_degree=5)
    phys_h = fx.HeatDiffusion(conductivity=2.0, dim=2)
    bcs_h = [fx.DirichletBC.on_boundary(mesh, lambda x: 0.0)]
    body_h = lambda x: 12.0 * jnp.sin(jnp.pi * x[:, 0]) * jnp.sin(jnp.pi * x[:, 1])
    prob_h = fx.Problem(space_h, phys_h, dirichlet_bcs=bcs_h, body_force=body_h)

    cfg = fx.SolverConfig(
        nonlinear_method="auto",
        picard_relaxation=0.85,
        nonlinear_max_iter=60,
        nonlinear_rtol=1e-11,
        nonlinear_atol=1e-12,
        method="gmres",
        gmres_restart=12,
        rtol=1e-12,
        atol=1e-14,
    )
    sol_h = prob_h.solve(cfg)
    assert bool(sol_h.solver_info.converged)
    assert sol_h.residual_norm < 1e-10

    solve_u = prob_h.differentiable_solve(cfg, wrt="basis")
    theta0 = basis_h.default_params()

    @jax.jit
    def loss_fn(bp):
        u = solve_u(bp)
        return 0.5 * jnp.sum(u * u)

    grad_ad = jax.jit(jax.grad(loss_fn))(theta0)
    eps = 1e-6
    for layer_idx, (i, j) in [(0, (0, 0)), (-1, (0, 0))]:
        W_orig = theta0["layers"][layer_idx]["W"]

        def _pert(delta):
            layers = [dict(l) for l in theta0["layers"]]
            layers[layer_idx]["W"] = W_orig.at[i, j].add(delta)
            return {"layers": layers}

        fd_val = float((loss_fn(_pert(eps)) - loss_fn(_pert(-eps))) / (2.0 * eps))
        ad_val = float(grad_ad["layers"][layer_idx]["W"][i, j])
        np.testing.assert_allclose(ad_val, fd_val, rtol=1e-5, atol=1e-7)


def test_end_to_end_ml_basis_training_improves_coarse_mesh_accuracy():
    """Train a coarse-mesh BubbleMLPBasis via differentiable_solve(wrt='basis') to beat standard P1."""
    def u_exact_fn(x):
        xv = x[:, 0]
        return jnp.sin(jnp.pi * xv) + 0.35 * jnp.sin(3.0 * jnp.pi * xv)

    def f_rhs_fn(x):
        xv = x[:, 0]
        return (jnp.pi**2) * jnp.sin(jnp.pi * xv) + 0.35 * ((3.0 * jnp.pi) ** 2) * jnp.sin(3.0 * jnp.pi * xv)

    coarse_mesh = fx.unit_interval(5, degree=1)
    phys = fx.HeatDiffusion(conductivity=1.0, dim=1)
    bcs = [fx.DirichletBC.on_boundary(coarse_mesh, 0.0)]

    space_std = fx.FunctionSpace(coarse_mesh, 1, quadrature_degree=6)
    sol_std = fx.Problem(space_std, phys, dirichlet_bcs=bcs, body_force=f_rhs_fn).solve(
        fx.SolverConfig(method="direct")
    )
    err_std = sol_std.l2_error(u_exact_fn)

    basis = fx.BubbleMLPBasis(
        fx.CellType.INTERVAL,
        1,
        hidden_dims=(16, 16),
        activation=jax.nn.tanh,
        solution_dependent=False,
        n_interior_bubbles=1,
        seed=0,
        output_scale=0.05,
    )
    space_ml = fx.FunctionSpace(coarse_mesh, 1, trial_basis=basis, condense_interior=True, quadrature_degree=6)
    prob_ml = fx.Problem(space_ml, phys, dirichlet_bcs=bcs, body_force=f_rhs_fn)
    cfg = fx.SolverConfig(method="direct", rtol=1e-12, atol=1e-14)

    solve_u = prob_ml.differentiable_solve(cfg, wrt="basis")
    geom = space_ml.geometry
    u_exact_q = u_exact_fn(geom.x_q.reshape(-1, 1)).reshape(geom.JxW.shape)
    f_b = prob_ml._interior_body_load

    @jax.jit
    def train_loss(bp):
        u_flat = solve_u(bp)
        u_int = fx.fem.recover_condensed_interior_dofs(
            space_ml, phys, u_flat, phys.default_params(), basis_params=bp, interior_body_load=f_b
        )
        phi_tr, _ = space_ml.evaluate_trial_basis(basis_params=bp, u_flat=u_flat)
        u_n = space_ml.extract_nodal_element_dofs(u_flat)
        u_full = jnp.concatenate([u_n, u_int], axis=1)
        u_q = jnp.einsum("qn,enu->equ", phi_tr, u_full)[..., 0]
        return jnp.sum(((u_q - u_exact_q) ** 2) * geom.JxW)

    theta = basis.default_params()
    init_loss = float(train_loss(theta))
    val_and_grad = jax.jit(jax.value_and_grad(train_loss))

    lr = 0.05
    for _ in range(25):
        _, g = val_and_grad(theta)
        theta = jax.tree_util.tree_map(lambda p, gp: p - lr * gp, theta, g)

    assert float(train_loss(theta)) < init_loss
    sol_ml = prob_ml.solve(cfg, basis_params=theta)
    assert sol_ml.l2_error(u_exact_fn) < 0.25 * err_std
    assert fx.validate_learned_basis(basis, theta).passed


# ---------------------------------------------------------------------------
# Wave-1 Cross-Milestone Seam Verification (ElementKernel, ElementContribution,
# lean nodal blocks, rebuild_sparsity, solve_load_steps, initializer, wrt='all')
# ---------------------------------------------------------------------------

class _BarElementKernelPhysics(fx.PhysicsModel):
    """Embedded 3D 2-node linear bar using uses_element_kernel = True."""

    uses_element_kernel = True
    is_linear = True
    is_symmetric = True

    def __init__(self, EA: float, dim: int = 3) -> None:
        self.dim = dim
        self.n_components = dim
        self._ea = jnp.asarray(EA, dtype=jnp.float64)

    def default_params(self) -> dict[str, jax.Array]:
        return {"EA": self._ea}

    def element_residual(
        self, u_e: jax.Array, x_e: jax.Array, params: Any, state: Any = None
    ) -> tuple[jax.Array, Any]:
        p = self.default_params() if params is None else params
        dx = x_e[:, 1, :] - x_e[:, 0, :]
        L = jnp.linalg.norm(dx, axis=-1, keepdims=True)
        e_dir = dx / L
        du = u_e[:, 1, :] - u_e[:, 0, :]
        eps = jnp.sum(du * e_dir, axis=-1, keepdims=True) / L
        N_force = p["EA"] * eps * e_dir  # (E, D)
        r_e = jnp.stack([-N_force, N_force], axis=1)
        return r_e, state

    def derived_quantities(self) -> dict[str, fx.DerivedQuantitySpec]:
        dummy = lambda u_q, grad_u_q, x_q, params: u_q[..., 0]
        return {"axial_force": fx.DerivedQuantitySpec("axial_force", dummy)}

    def evaluate_element_derived(
        self,
        name: str,
        u_e: jax.Array,
        x_e: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_quad: int = 2,
    ) -> jax.Array:
        if name != "axial_force":
            raise KeyError(name)
        p = self.default_params() if params is None else params
        dx = x_e[:, 1, :] - x_e[:, 0, :]
        L = jnp.linalg.norm(dx, axis=-1)
        e_dir = dx / L[:, None]
        eps = jnp.sum((u_e[:, 1, :] - u_e[:, 0, :]) * e_dir, axis=-1) / L
        N_val = p["EA"] * eps  # (E,)
        return jnp.broadcast_to(N_val[:, None], (N_val.shape[0], n_quad))


class _StatefulSpringContribution(fx.ElementContribution):
    """Two-DOF spring contribution with history latch for testing coupled Problem seams."""

    is_linear = False
    is_symmetric = False
    is_stateful = True

    def __init__(self, pairs: np.ndarray, k_stiff: float = 10.0) -> None:
        self._pairs = np.asarray(pairs, dtype=np.int32)
        self._k = jnp.asarray(k_stiff, dtype=jnp.float64)
        self.cache_token = 0

    def set_pairs(self, pairs: np.ndarray) -> None:
        self._pairs = np.asarray(pairs, dtype=np.int32)

    def refresh_pairs(self, pairs: np.ndarray) -> None:
        self._pairs = np.asarray(pairs, dtype=np.int32)
        self.cache_token += 1

    @property
    def elem_dofs_np(self) -> np.ndarray:
        return self._pairs

    def default_params(self) -> dict[str, jax.Array]:
        return {"k": self._k}

    def init_state(self) -> jax.Array:
        return jnp.zeros((self._pairs.shape[0],), dtype=jnp.float64)

    def _pair_force(self, du: jax.Array, p: Any, st: jax.Array) -> jax.Array:
        return p["k"] * du + 0.1 * p["k"] * (du**3) + 0.0 * st

    def assemble_residual(
        self, u_flat: jax.Array, params: Any, state: Any = None, *, n_dofs: int
    ) -> jax.Array:
        p = self.default_params() if params is None else params
        st = self.init_state() if state is None else state
        dofs = self.elem_dofs
        du = u_flat[dofs[:, 1]] - u_flat[dofs[:, 0]]
        f = self._pair_force(du, p, st)
        r_loc = jnp.stack([-f, f], axis=1)
        return jnp.zeros((n_dofs,), dtype=u_flat.dtype).at[dofs].add(r_loc)

    def assemble_element_stiffness(
        self, u_flat: jax.Array | None, params: Any, state: Any = None
    ) -> jax.Array:
        p = self.default_params() if params is None else params
        st = self.init_state() if state is None else state
        dofs = self.elem_dofs
        u_vec = jnp.zeros((int(jnp.max(dofs)) + 1,), dtype=jnp.float64) if u_flat is None else u_flat
        u_pair = u_vec[dofs]

        def _one(up, s_i):
            du = up[1] - up[0]
            f = self._pair_force(du, p, s_i)
            return jnp.stack([-f, f])

        return jax.vmap(jax.jacfwd(_one, argnums=0))(u_pair, st)

    def update_state(self, u_flat: jax.Array, state_old: Any, params: Any) -> jax.Array:
        st = self.init_state() if state_old is None else state_old
        dofs = self.elem_dofs
        du = jnp.abs(u_flat[dofs[:, 1]] - u_flat[dofs[:, 0]])
        return jnp.maximum(st, du)


def test_element_kernel_contributions_lean_nodal_blocks_and_problem_seams():
    """Verify uses_element_kernel, ElementContribution, lean nodal blocks, rebuild_sparsity, load steps & AD."""
    # 1. Embedded 3D bar with uses_element_kernel = True
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    cells = np.array([[0, 1], [1, 2]], dtype=np.int32)
    m_bar = fx.Mesh(verts, cells, fx.CellType.INTERVAL, degree=1)
    sp_bar = fx.FunctionSpace(m_bar, n_components=3)
    bar_phys = _BarElementKernelPhysics(EA=100.0, dim=3)
    bcs_bar = [
        fx.DirichletBC.on_nodes([0], [0.0, 0.0, 0.0]),
        fx.DirichletBC.on_nodes([1, 2], 0.0, component=1),
        fx.DirichletBC.on_nodes([1, 2], 0.0, component=2),
    ]
    nbcs_bar = [fx.NeumannBC.nodal([2], 15.0, component=0)]
    prob_bar = fx.Problem(sp_bar, bar_phys, bcs_bar, nbcs_bar)
    sol_bar = prob_bar.solve(fx.SolverConfig(method="direct"))
    # Exact elongation u_x(x) = (P / EA) * x = 0.15 * x -> u_x(2) = 0.30, axial_force = 15.0
    np.testing.assert_allclose(np.asarray(sol_bar.u[:, 0]), [0.0, 0.15, 0.30], rtol=1e-12, atol=1e-13)
    af = sol_bar.compute_derived("axial_force")
    np.testing.assert_allclose(np.asarray(af.cell_values), [15.0, 15.0], rtol=1e-12, atol=1e-13)
    assert "axial_force" in sol_bar.compute_all_derived()

    # 2. Memory-lean assemble_nodal_diagonal_blocks matches extract_nodal_diagonal_blocks(K_e)
    m_hex = fx.unit_cube_hex(2, 2, 2)
    sp_hex = fx.FunctionSpace(m_hex, n_components=3)
    e_var = jnp.linspace(80.0, 160.0, m_hex.n_cells, dtype=jnp.float64)
    phys_hex = fx.LinearElasticity(E=e_var, nu=0.3, dim=3)
    mask_hex = fx.fem.compile_dirichlet_bcs(
        sp_hex, [fx.DirichletBC.from_predicate(m_hex, lambda x: x[:, 0] < 1e-12, 0.0)]
    ).constrained_mask
    K_e_ref = fx.fem.assemble_element_stiffness(sp_hex, phys_hex, None, phys_hex.default_params())
    blocks_ref = fx.fem.extract_nodal_diagonal_blocks(
        K_e_ref, sp_hex.cells, sp_hex.n_nodes, 3, constrained_mask=mask_hex
    )
    blocks_lean = fx.fem.assemble_nodal_diagonal_blocks(
        sp_hex, phys_hex, None, phys_hex.default_params(), constrained_mask=mask_hex
    )
    np.testing.assert_allclose(np.asarray(blocks_lean), np.asarray(blocks_ref), rtol=1e-13, atol=1e-13)

    # 3. Coupled ElementContribution + initializer + solve_load_steps + rebuild_sparsity + wrt='all'
    spring = _StatefulSpringContribution(np.array([[0, 6]], dtype=np.int32), k_stiff=25.0)

    class _MockInit:
        def __init__(self) -> None:
            self.calls = 0

        def predict_u0(self, problem, params, *, load_scale=1.0, state=None):
            self.calls += 1
            return problem.space.zeros()

    init_obj = _MockInit()
    prob_c = fx.Problem(
        sp_bar,
        bar_phys,
        bcs_bar,
        nbcs_bar,
        contributions=[spring],
        initializer=init_obj,
    )
    assert not prob_c.effective_is_linear
    assert not prob_c.effective_is_symmetric
    assert prob_c.effective_is_stateful

    cfg_c = fx.SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-12)
    sols = prob_c.solve_load_steps([0.5, 1.0], cfg_c)
    assert init_obj.calls == 1
    assert len(sols) == 2
    assert sols[1].residual_norm < 1e-10
    # Tip displacement with parallel spring between node 0 (dof 0) and node 2 (dof 6) is smaller than 0.30!
    assert 0.0 < float(sols[1].u[2, 0]) < 0.28
    assert float(sols[1].contrib_states[0][0]) > float(sols[0].contrib_states[0][0]) > 0.0

    # Matrix-free solve with contribution matches CSR solve
    sol_mf = prob_c.solve(
        fx.SolverConfig(method="gmres", gmres_restart=10, operator="matrix_free", rtol=1e-11, atol=1e-13)
    )
    np.testing.assert_allclose(np.asarray(sol_mf.u_flat), np.asarray(sols[1].u_flat), rtol=1e-9, atol=1e-10)

    # Differentiable solve wrt="contributions" and wrt="all" vs central FD
    diff_all = prob_c.differentiable_solve(cfg_c, wrt="all")
    p0 = bar_phys.default_params()
    cp0 = prob_c.default_contrib_params()

    @jax.jit
    def obj_all(d):
        return 0.5 * jnp.sum(diff_all(d) ** 2)

    grads_all = jax.jit(jax.grad(obj_all))({"physics": p0, "contributions": cp0})
    eps = 1e-5
    fd_k = float(
        (
            obj_all({"physics": p0, "contributions": ({"k": cp0[0]["k"] + eps},)})
            - obj_all({"physics": p0, "contributions": ({"k": cp0[0]["k"] - eps},)})
        )
        / (2.0 * eps)
    )
    np.testing.assert_allclose(float(grads_all["contributions"][0]["k"]), fd_k, rtol=1e-5)

    # Differentiable step with coupled contributions (wrt="all")
    step_all = prob_c.differentiable_step(cfg_c, wrt="all")
    st_coupled0 = (prob_c.init_state(), prob_c.init_contrib_states())

    @jax.jit
    def two_step_coupled(d):
        u1, st1 = step_all(d, st_coupled0, 0.5, None)
        u2, st2 = step_all(d, st1, 1.0, u1)
        return 0.5 * jnp.sum(u2**2) + 0.1 * jnp.sum(st2[1][0] ** 2)

    g_step = jax.jit(jax.grad(two_step_coupled))({"physics": p0, "contributions": cp0})
    fd_step = float(
        (
            two_step_coupled({"physics": p0, "contributions": ({"k": cp0[0]["k"] + eps},)})
            - two_step_coupled({"physics": p0, "contributions": ({"k": cp0[0]["k"] - eps},)})
        )
        / (2.0 * eps)
    )
    np.testing.assert_allclose(float(g_step["contributions"][0]["k"]), fd_step, rtol=1e-5)

    # Dynamic candidate update + rebuild_sparsity()
    spring.set_pairs(np.array([[3, 6]], dtype=np.int32))
    pat_new = prob_c.rebuild_sparsity()
    assert isinstance(pat_new, fx.SparsityPattern)
    sol_rebuilt = prob_c.solve(cfg_c)
    assert sol_rebuilt.residual_norm < 1e-10

    # Automatic cache_token invalidation WITHOUT manual rebuild_sparsity()
    spring.refresh_pairs(np.array([[0, 3]], dtype=np.int32))
    sol_auto_csr = prob_c.solve(cfg_c)
    assert sol_auto_csr.residual_norm < 1e-10
    r_chk = fx.fem.assemble_residual(
        sp_bar,
        bar_phys,
        sol_auto_csr.u_flat,
        p0,
        neumann_load=nbcs_bar,
        state=sol_auto_csr.state,
        contributions=[spring],
        contrib_params=prob_c.default_contrib_params(),
        contrib_states=prob_c.init_contrib_states(),
    )
    free_mask_bar = ~fx.fem.compile_dirichlet_bcs(sp_bar, bcs_bar).constrained_mask
    assert float(jnp.linalg.norm(r_chk[free_mask_bar])) < 1e-10

    spring.refresh_pairs(np.array([[0, 6]], dtype=np.int32))
    sol_auto_mf = prob_c.solve(
        fx.SolverConfig(method="gmres", gmres_restart=10, operator="matrix_free", rtol=1e-11, atol=1e-13)
    )
    np.testing.assert_allclose(
        np.asarray(sol_auto_mf.u_flat), np.asarray(sols[1].u_flat), rtol=1e-9, atol=1e-10
    )


def test_stage3_pufem_rank_nodal_blocks_picard_constraints_and_nquad_derived():
    """Regression suite for PUFEM test-space rank, PG nodal blocks, Picard+MPC guard, and n_quad derived."""
    # 1. PUFEM HierarchicalTestBasis full-rank stiffness on clamped & PeriodicBC QUAD meshes
    m_quad = fx.unit_square_quad(2, 2)
    pu1 = fx.PartitionOfUnityMLPBasis(
        fx.CellType.QUAD, degree=1, n_nodal_enrichments=1, hidden_dims=(4,), seed=0
    )
    sp_pu1 = fx.FunctionSpace(m_quad, n_components=2, trial_basis=pu1)
    phys_el = fx.LinearElasticity(E=100.0, nu=0.3, dim=2)
    bcs_bot = [fx.DirichletBC.from_predicate(m_quad, lambda x: x[:, 1] < 1e-12, 0.0)]
    top_facets = m_quad.locate_boundary_facets(lambda mid: mid[:, 1] > 1.0 - 1e-12)
    nbcs_top = [fx.NeumannBC.on_facets(top_facets, [0.0, 1.0])]
    prob_pu1 = fx.Problem(sp_pu1, phys_el, bcs_bot, nbcs_top)
    K_bc1, _ = prob_pu1.assemble_system()
    assert np.linalg.matrix_rank(np.asarray(K_bc1.todense()), tol=1e-10) == sp_pu1.n_dofs
    sol_pu1 = prob_pu1.solve(fx.SolverConfig(method="direct"))
    assert sol_pu1.residual_norm < 1e-10
    assert bool(jnp.all(jnp.isfinite(sol_pu1.u_flat)))

    pu2 = fx.PartitionOfUnityMLPBasis(
        fx.CellType.QUAD, degree=1, n_nodal_enrichments=2, hidden_dims=(4,), seed=1
    )
    sp_pu2 = fx.FunctionSpace(m_quad, n_components=2, trial_basis=pu2)
    prob_pu2 = fx.Problem(
        sp_pu2,
        phys_el,
        [fx.DirichletBC.from_predicate(m_quad, lambda x: x[:, 0] < 1e-12, 0.0)],
    )
    K_bc2, _ = prob_pu2.assemble_system()
    assert np.linalg.matrix_rank(np.asarray(K_bc2.todense()), tol=1e-10) == sp_pu2.n_dofs

    # PeriodicBC + PartitionOfUnityMLPBasis differentiable_solve(wrt="basis")
    pu_scalar = fx.PartitionOfUnityMLPBasis(
        fx.CellType.QUAD, degree=1, n_nodal_enrichments=1, hidden_dims=(4,), seed=2
    )
    sp_pu_pbc = fx.FunctionSpace(m_quad, n_components=1, trial_basis=pu_scalar)
    pbc_x = fx.PeriodicBC.from_matching_boundaries(
        m_quad,
        lambda x: x[:, 0] < 1e-12,
        lambda x: x[:, 0] > 1.0 - 1e-12,
        [1.0, 0.0],
    )
    bcs_tb = [
        fx.DirichletBC.from_predicate(
            m_quad, lambda x: (x[:, 1] < 1e-12) | (x[:, 1] > 1.0 - 1e-12), 0.0
        )
    ]
    prob_pu_pbc = fx.Problem(
        sp_pu_pbc,
        fx.HeatDiffusion(conductivity=1.0, dim=2),
        bcs_tb,
        body_force=lambda x: jnp.sin(jnp.pi * x[:, 1]),
        constraints=[pbc_x],
    )
    diff_pu_pbc = prob_pu_pbc.differentiable_solve(fx.SolverConfig(method="direct"), wrt="basis")
    bp0 = pu_scalar.default_params()

    @jax.jit
    def loss_pu_pbc(bp):
        u_vec = diff_pu_pbc(bp)
        return 0.5 * jnp.sum(u_vec**2)

    g_pu = jax.jit(jax.grad(loss_pu_pbc))(bp0)
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(g_pu))
    eps = 1e-5
    bp_plus = {"pu": {"layers": [dict(lyr) for lyr in bp0["pu"]["layers"]]}}
    bp_minus = {"pu": {"layers": [dict(lyr) for lyr in bp0["pu"]["layers"]]}}
    bp_plus["pu"]["layers"][0]["b"] = bp0["pu"]["layers"][0]["b"].at[0].add(eps)
    bp_minus["pu"]["layers"][0]["b"] = bp0["pu"]["layers"][0]["b"].at[0].add(-eps)
    fd_b0 = float((loss_pu_pbc(bp_plus) - loss_pu_pbc(bp_minus)) / (2.0 * eps))
    np.testing.assert_allclose(float(g_pu["pu"]["layers"][0]["b"][0]), fd_b0, rtol=1e-4, atol=1e-7)

    # 2. Direct assemble_nodal_diagonal_blocks on nodal-PU and uncondensed-bubble PG spaces
    mask_pu1 = fx.fem.compile_dirichlet_bcs(sp_pu1, bcs_bot).constrained_mask
    assert mask_pu1.shape[0] != m_quad.n_vertices * 2
    blocks_pu1 = fx.fem.assemble_nodal_diagonal_blocks(
        sp_pu1, phys_el, None, phys_el.default_params(), constrained_mask=mask_pu1
    )
    assert blocks_pu1.shape == (m_quad.n_vertices, 2, 2)
    K_e_pu1 = fx.fem.assemble_element_stiffness(sp_pu1, phys_el, None, phys_el.default_params())
    # Primary slot-0 local DOFs for n_dpn=2, U=2 are indices [0,1, 4,5, 8,9, 12,13]
    prim_idx = np.array([4 * a + c for a in range(4) for c in range(2)], dtype=np.int32)
    K_e_pu1_prim = K_e_pu1[:, prim_idx[:, None], prim_idx[None, :]]
    mask_pu1_prim = mask_pu1.reshape(m_quad.n_vertices, 2, 2)[:, 0, :].reshape(-1)
    blocks_pu1_ref = fx.fem.extract_nodal_diagonal_blocks(
        K_e_pu1_prim, sp_pu1.cells, sp_pu1.n_nodes, 2, constrained_mask=mask_pu1_prim
    )
    np.testing.assert_allclose(np.asarray(blocks_pu1), np.asarray(blocks_pu1_ref), rtol=1e-13, atol=1e-13)

    bub_uncond = fx.MockLearnedBasis.quadratic_bubble(fx.CellType.QUAD)
    sp_uncond = fx.FunctionSpace(
        m_quad, n_components=2, trial_basis=bub_uncond, condense_interior=False
    )
    mask_uncond = fx.fem.compile_dirichlet_bcs(sp_uncond, bcs_bot).constrained_mask
    assert mask_uncond.shape[0] == sp_uncond.n_dofs > m_quad.n_vertices * 2
    blocks_uncond = fx.fem.assemble_nodal_diagonal_blocks(
        sp_uncond, phys_el, None, phys_el.default_params(), constrained_mask=mask_uncond
    )
    assert blocks_uncond.shape == (m_quad.n_vertices, 2, 2)
    K_e_uncond = fx.fem.assemble_element_stiffness(
        sp_uncond, phys_el, None, phys_el.default_params()
    )
    blocks_uncond_ref = fx.fem.extract_nodal_diagonal_blocks(
        K_e_uncond[:, :8, :8],
        sp_uncond.cells,
        sp_uncond.n_nodes,
        2,
        constrained_mask=mask_uncond[: m_quad.n_vertices * 2],
    )
    np.testing.assert_allclose(
        np.asarray(blocks_uncond), np.asarray(blocks_uncond_ref), rtol=1e-13, atol=1e-13
    )

    # 3. Eager NotImplementedError on differentiable_solve / differentiable_step with Picard + PeriodicBC
    m_1d = fx.unit_interval(3)
    sol_dep = fx.BubbleMLPBasis(
        fx.CellType.INTERVAL,
        degree=1,
        n_interior_bubbles=1,
        hidden_dims=(4,),
        solution_dependent=True,
        n_solution_components=1,
        seed=5,
    )
    sp_sd = fx.FunctionSpace(m_1d, n_components=1, trial_basis=sol_dep)
    prob_sd_pbc = fx.Problem(
        sp_sd,
        fx.HeatDiffusion(conductivity=1.0, dim=1),
        [fx.DirichletBC.on_nodes([1], 0.0)],
        body_force=1.0,
        constraints=[fx.PeriodicBC(slave_nodes=np.array([3]), master_nodes=np.array([0]))],
    )
    with pytest.raises(NotImplementedError, match="Picard"):
        prob_sd_pbc.differentiable_solve()
    with pytest.raises(NotImplementedError, match="Picard"):
        prob_sd_pbc.differentiable_step()

    # 4. evaluate_element_derived n_quad propagation for Q != 2 (plus legacy 5-arg fallback)
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    cells = np.array([[0, 1], [1, 2]], dtype=np.int32)
    m_bar = fx.Mesh(verts, cells, fx.CellType.INTERVAL, degree=1)
    bar_phys = _BarElementKernelPhysics(EA=100.0, dim=3)
    bcs_bar = [
        fx.DirichletBC.on_nodes([0], [0.0, 0.0, 0.0]),
        fx.DirichletBC.on_nodes([1, 2], 0.0, component=1),
        fx.DirichletBC.on_nodes([1, 2], 0.0, component=2),
    ]
    nbcs_bar = [fx.NeumannBC.nodal([2], 15.0, component=0)]
    for qdeg, expected_q in ((1, 1), (4, 3)):
        sp_q = fx.FunctionSpace(m_bar, n_components=3, quadrature_degree=qdeg)
        assert sp_q.quadrature.n_points == expected_q
        sol_q = fx.Problem(sp_q, bar_phys, bcs_bar, nbcs_bar).solve(fx.SolverConfig(method="direct"))
        af_q = sol_q.compute_derived("axial_force")
        assert af_q.quadrature_values.shape == (2, expected_q)
        np.testing.assert_allclose(np.asarray(af_q.cell_values), [15.0, 15.0], rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(
            np.asarray(af_q.nodal_values()), [15.0, 15.0, 15.0], rtol=1e-12, atol=1e-13
        )
