"""Gate 2 adversarial, boundary, scale, AD, multi-physics, and GPU resource regression tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fe_jax import (
    BlockJacobiPreconditioner,
    CellType,
    DirichletBC,
    FunctionSpace,
    HeatDiffusion,
    Hyperelasticity,
    LinearElasticity,
    Mesh,
    NeumannBC,
    PeriodicBC,
    PhysicsModel,
    Problem,
    SolverConfig,
    box_hex,
    box_tet,
    rectangle_quad,
    rectangle_tri,
    unit_interval,
)
from fe_jax.fem.assembly import assemble_element_stiffness
from fe_jax.solvers.linear import solve_cg, solve_gmres
from fe_jax.solvers.sparse import extract_nodal_blocks_csr


# ---------------------------------------------------------------------------
# 1. P2 Simplex Nodal Projections & High-Order Derived Quantities
# ---------------------------------------------------------------------------


def test_p2_triangle_nodal_projections_constant_flux_and_stress():
    """Both lumped_l2 and consistent_l2 recover exact constant fields on P2 triangles."""
    mesh = rectangle_tri(4, 4, degree=2)

    # HeatDiffusion constant flux patch test
    space_h = FunctionSpace(mesh, n_components=1)
    assert not space_h.has_positive_lumped_mass
    k = 3.5
    exact_T = lambda x: 2.0 * x[:, 0] - 5.0 * x[:, 1] + 7.0
    sol_h = Problem(
        space_h,
        HeatDiffusion(conductivity=k, dim=2),
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, exact_T)],
    ).solve()
    q_out = sol_h.compute_derived("heat_flux")
    expected_q = np.array([-k * 2.0, -k * (-5.0)], dtype=np.float64)
    for method in ("lumped_l2", "consistent_l2"):
        q_nodal = np.asarray(q_out.nodal_values(method=method))
        assert q_nodal.shape == (mesh.n_vertices, 2)
        assert np.max(np.abs(q_nodal - expected_q[None, :])) < 1e-12

    # LinearElasticity constant stress patch test
    space_e = FunctionSpace(mesh, n_components=2)
    E, nu = 100.0, 0.3
    exact_u = lambda x: np.stack(
        [0.01 * x[:, 0] + 0.02 * x[:, 1], -0.005 * x[:, 0] + 0.015 * x[:, 1]],
        axis=-1,
    )
    sol_e = Problem(
        space_e,
        LinearElasticity(E=E, nu=nu, dim=2, formulation="plane_strain"),
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, exact_u)],
    ).solve()
    eps_exact = np.array([[0.01, 0.0075], [0.0075, 0.015]], dtype=np.float64)
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    sig_exact = lam * np.trace(eps_exact) * np.eye(2) + 2.0 * mu * eps_exact
    s_out = sol_e.compute_derived("stress")
    for method in ("lumped_l2", "consistent_l2"):
        s_nodal = np.asarray(s_out.nodal_values(method=method))
        assert s_nodal.shape == (mesh.n_vertices, 2, 2)
        assert np.max(np.abs(s_nodal - sig_exact[None, :, :])) < 1e-12


def test_p2_tetrahedron_nodal_projections_constant_flux_and_stress():
    """Both lumped_l2 and consistent_l2 recover exact constant fields on P2 tetrahedra."""
    mesh = box_tet(2, 2, 2, degree=2)

    # HeatDiffusion constant flux patch test
    space_h = FunctionSpace(mesh, n_components=1)
    assert not space_h.has_positive_lumped_mass
    k = 2.25
    exact_T = lambda x: 1.5 * x[:, 0] - 2.0 * x[:, 1] + 4.0 * x[:, 2] - 3.0
    sol_h = Problem(
        space_h,
        HeatDiffusion(conductivity=k, dim=3),
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, exact_T)],
    ).solve()
    q_out = sol_h.compute_derived("heat_flux")
    expected_q = -k * np.array([1.5, -2.0, 4.0], dtype=np.float64)
    for method in ("lumped_l2", "consistent_l2"):
        q_nodal = np.asarray(q_out.nodal_values(method=method))
        assert np.max(np.abs(q_nodal - expected_q[None, :])) < 1e-12

    # LinearElasticity constant stress patch test
    space_e = FunctionSpace(mesh, n_components=3)
    E, nu = 210.0, 0.28
    A = np.array(
        [[0.01, 0.004, -0.002], [0.003, -0.006, 0.005], [-0.001, 0.002, 0.008]],
        dtype=np.float64,
    )
    exact_u = lambda x: x @ A.T
    sol_e = Problem(
        space_e,
        LinearElasticity(E=E, nu=nu, dim=3),
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, exact_u)],
    ).solve()
    eps = 0.5 * (A + A.T)
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    sig_exact = lam * np.trace(eps) * np.eye(3) + 2.0 * mu * eps
    s_out = sol_e.compute_derived("stress")
    for method in ("lumped_l2", "consistent_l2"):
        s_nodal = np.asarray(s_out.nodal_values(method=method))
        assert np.max(np.abs(s_nodal - sig_exact[None, :, :])) < 1e-12


def test_p2_simplex_zero_and_scalar_derived_projections():
    """Consistent/lumped projections handle zero fields and scalar derived quantities cleanly."""
    mesh = rectangle_tri(3, 3, degree=2)
    space = FunctionSpace(mesh, n_components=2)
    sol = Problem(
        space,
        LinearElasticity(100.0, 0.3, dim=2),
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, [0.0, 0.0])],
    ).solve()
    for name in ("stress", "von_mises", "strain_energy_density"):
        fo = sol.compute_derived(name)
        for method in ("lumped_l2", "consistent_l2"):
            vals = np.asarray(fo.nodal_values(method=method))
            assert np.all(np.isfinite(vals))
            assert np.max(np.abs(vals)) < 1e-14


# ---------------------------------------------------------------------------
# 2. Heterogeneous Material Parameters & E == D Ambiguity
# ---------------------------------------------------------------------------


def test_heterogeneous_hyperelasticity_tangent_and_ad_vs_fd():
    """Per-element Hyperelasticity tangent matches LinearElasticity at u=0 and grad matches FD."""
    mesh = rectangle_quad(3, 2)
    space = FunctionSpace(mesh, n_components=2)
    E_elem = jnp.linspace(50.0, 200.0, mesh.n_cells, dtype=jnp.float64)
    nu = 0.3

    phys_lin = LinearElasticity(E=E_elem, nu=nu, dim=2, formulation="plane_strain")
    phys_hyp = Hyperelasticity(E=E_elem, nu=nu, dim=2, model="neo_hookean")
    u0 = space.zeros()
    K_lin = assemble_element_stiffness(space, phys_lin, u0, phys_lin.default_params())
    K_hyp = assemble_element_stiffness(space, phys_hyp, u0, phys_hyp.default_params())
    assert float(jnp.max(jnp.abs(K_lin - K_hyp))) < 1e-12

    bc_left = DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, [0.0, 0.0])
    bc_right = DirichletBC.from_predicate(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [0.15, 0.0])
    prob = Problem(space, phys_hyp, dirichlet_bcs=[bc_left, bc_right])
    sol = prob.solve()
    assert bool(sol.solver_info.converged)

    solve_fn = prob.differentiable_solve(SolverConfig(method="direct"))

    def objective(E_vec):
        u = solve_fn({"E": E_vec, "nu": jnp.asarray(nu, dtype=jnp.float64)})
        return jnp.sum(u * u)

    grad_ad = np.asarray(jax.grad(objective)(E_elem))
    grad_fd = np.zeros_like(grad_ad)
    eps = 1e-5
    for i in range(mesh.n_cells):
        grad_fd[i] = float(
            (objective(E_elem.at[i].add(eps)) - objective(E_elem.at[i].add(-eps)))
            / (2.0 * eps)
        )
    rel_err = np.linalg.norm(grad_ad - grad_fd) / max(np.linalg.norm(grad_fd), 1e-12)
    assert rel_err < 1e-6


def test_heat_diffusion_E_equals_D_axis_classification():
    """No axis misclassification in AD assembly when n_elements == dim (2D & 3D)."""
    # 2D: 2-element triangle mesh with uniform (2, 2) anisotropic tensor
    mesh_2d = rectangle_tri(1, 1)
    assert mesh_2d.n_cells == 2
    space_2d = FunctionSpace(mesh_2d, n_components=1)
    K_aniso_2d = jnp.array([[3.0, 0.7], [0.7, 2.0]], dtype=jnp.float64)
    phys_lin = HeatDiffusion(conductivity=K_aniso_2d, dim=2, is_linear=True)
    phys_ad = HeatDiffusion(conductivity=K_aniso_2d, dim=2, is_linear=False)
    K1 = assemble_element_stiffness(space_2d, phys_lin, space_2d.zeros(), phys_lin.default_params())
    K2 = assemble_element_stiffness(space_2d, phys_ad, space_2d.zeros(), phys_ad.default_params())
    assert float(jnp.max(jnp.abs(K1 - K2))) < 1e-13

    # 2D: 2-element quad mesh with (E, Q) = (2, 4) scalar field
    mesh_2q = rectangle_quad(2, 1)
    assert mesh_2q.n_cells == 2
    space_2q = FunctionSpace(mesh_2q, n_components=1)
    k_eq_2d = jnp.array([[1.0, 1.5, 2.0, 2.5], [3.0, 3.5, 4.0, 4.5]], dtype=jnp.float64)
    p_eq_lin = HeatDiffusion(conductivity=k_eq_2d, dim=2, is_linear=True)
    p_eq_ad = HeatDiffusion(conductivity=k_eq_2d, dim=2, is_linear=False)
    K1q = assemble_element_stiffness(space_2q, p_eq_lin, space_2q.zeros(), p_eq_lin.default_params())
    K2q = assemble_element_stiffness(space_2q, p_eq_ad, space_2q.zeros(), p_eq_ad.default_params())
    assert float(jnp.max(jnp.abs(K1q - K2q))) < 1e-13

    # 3D: 3-element hex mesh with uniform (3, 3) anisotropic tensor AND (3, 8) scalar field
    mesh_3d = box_hex(3, 1, 1)
    assert mesh_3d.n_cells == 3
    space_3d = FunctionSpace(mesh_3d, n_components=1)
    K_aniso_3d = jnp.array(
        [[4.0, 0.5, -0.3], [0.5, 3.0, 0.4], [-0.3, 0.4, 2.5]], dtype=jnp.float64
    )
    p3_lin = HeatDiffusion(conductivity=K_aniso_3d, dim=3, is_linear=True)
    p3_ad = HeatDiffusion(conductivity=K_aniso_3d, dim=3, is_linear=False)
    K3a = assemble_element_stiffness(space_3d, p3_lin, space_3d.zeros(), p3_lin.default_params())
    K3b = assemble_element_stiffness(space_3d, p3_ad, space_3d.zeros(), p3_ad.default_params())
    assert float(jnp.max(jnp.abs(K3a - K3b))) < 1e-13

    k_eq_3d = jnp.linspace(1.0, 5.0, 3 * 8, dtype=jnp.float64).reshape(3, 8)
    p3e_lin = HeatDiffusion(conductivity=k_eq_3d, dim=3, is_linear=True)
    p3e_ad = HeatDiffusion(conductivity=k_eq_3d, dim=3, is_linear=False)
    K3ea = assemble_element_stiffness(space_3d, p3e_lin, space_3d.zeros(), p3e_lin.default_params())
    K3eb = assemble_element_stiffness(space_3d, p3e_ad, space_3d.zeros(), p3e_ad.default_params())
    assert float(jnp.max(jnp.abs(K3ea - K3eb))) < 1e-13


def test_heat_diffusion_callable_linear_and_spatial_tensor_validation():
    """Callable linear HeatDiffusion solves exactly; non-sym/non-SPD spatial tensors raise ValueError."""
    mesh = rectangle_quad(6, 6)
    space = FunctionSpace(mesh, n_components=1)
    exact_T = lambda x: 3.0 * x[:, 0] + 2.0 * x[:, 1] + 1.0

    for fn in (
        lambda T, p: p["k"],
        lambda T, p: jnp.full_like(T, p["k"]),
    ):
        phys = HeatDiffusion(
            conductivity=fn,
            dim=2,
            is_linear=True,
            params={"k": jnp.asarray(4.2, dtype=jnp.float64)},
        )
        sol = Problem(
            space, phys, dirichlet_bcs=[DirichletBC.on_boundary(mesh, exact_T)]
        ).solve()
        assert sol.l2_error(exact_T) < 1e-12

    non_sym = np.array([[[2.0, 1.0], [0.0, 2.0]], [[2.0, 0.0], [0.0, 2.0]]])
    with pytest.raises(ValueError, match="symmetric"):
        HeatDiffusion(conductivity=non_sym, dim=2)

    non_spd = np.array([[[1.0, 2.0], [2.0, 1.0]], [[2.0, 0.0], [0.0, 2.0]]])
    with pytest.raises(ValueError, match="positive definite"):
        HeatDiffusion(conductivity=non_spd, dim=2)


# ---------------------------------------------------------------------------
# 3. 3D Hyperelasticity & Extreme Material Scales
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cell_kind", ["box_hex", "box_tet"])
@pytest.mark.parametrize("model", ["neo_hookean", "st_venant_kirchhoff"])
def test_3d_hyperelasticity_homogeneous_stretch_and_shear(cell_kind: str, model: str):
    """3D Neo-Hookean & StVK reproduce exact F, P, and symmetric Cauchy stress sigma."""
    mesh = box_hex(2, 2, 2) if cell_kind == "box_hex" else box_tet(2, 2, 2)
    space = FunctionSpace(mesh, n_components=3)
    E, nu = 100.0, 0.3
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))

    F_exact = np.array(
        [[1.2, 0.15, 0.0], [0.0, 0.92, 0.05], [0.0, 0.0, 0.95]], dtype=np.float64
    )
    grad_u_exact = F_exact - np.eye(3)
    u_exact_fn = lambda x: x @ grad_u_exact.T

    phys = Hyperelasticity(E=E, nu=nu, dim=3, model=model)
    sol = Problem(
        space, phys, dirichlet_bcs=[DirichletBC.on_boundary(mesh, u_exact_fn)]
    ).solve(SolverConfig(nonlinear_rtol=1e-12, nonlinear_atol=1e-13))

    assert bool(sol.solver_info.converged)
    assert sol.l2_error(u_exact_fn) < 1e-12

    F_q = np.asarray(sol.compute_derived("deformation_gradient").quadrature_values)
    P_q = np.asarray(sol.compute_derived("first_piola_kirchhoff_stress").quadrature_values)
    sig_q = np.asarray(sol.compute_derived("cauchy_stress").quadrature_values)

    J_ex = np.linalg.det(F_exact)
    F_inv_T = np.linalg.inv(F_exact).T
    if model == "neo_hookean":
        P_ex = mu * (F_exact - F_inv_T) + lam * np.log(J_ex) * F_inv_T
    else:
        E_gl = 0.5 * (F_exact.T @ F_exact - np.eye(3))
        S_ex = lam * np.trace(E_gl) * np.eye(3) + 2.0 * mu * E_gl
        P_ex = F_exact @ S_ex
    sig_ex = (P_ex @ F_exact.T) / J_ex

    assert np.max(np.abs(F_q - F_exact[None, None, :, :])) < 1e-12
    assert np.max(np.abs(P_q - P_ex[None, None, :, :])) / np.max(np.abs(P_ex)) < 1e-12
    assert np.max(np.abs(sig_q - sig_ex[None, None, :, :])) / np.max(np.abs(sig_ex)) < 1e-12
    assert np.max(np.abs(sig_q - np.swapaxes(sig_q, -1, -2))) < 1e-12


def test_3d_hyperelasticity_ad_grad_jacfwd_fd():
    """3D Neo-Hookean jax.grad and jax.jacfwd match each other and central FD."""
    mesh = box_hex(2, 2, 2)
    space = FunctionSpace(mesh, n_components=3)
    nu = 0.3
    phys = Hyperelasticity(E=100.0, nu=nu, dim=3, model="neo_hookean")
    bc_l = DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, [0.0, 0.0, 0.0])
    nbc_r = NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [5.0, 1.0, 0.0])
    prob = Problem(space, phys, dirichlet_bcs=[bc_l], neumann_bcs=[nbc_r])
    solve_fn = prob.differentiable_solve(SolverConfig(method="direct"))

    def loss(E_val):
        u = solve_fn({"E": E_val, "nu": jnp.asarray(nu, dtype=jnp.float64)})
        return jnp.sum(u * u)

    E0 = jnp.asarray(100.0, dtype=jnp.float64)
    g_rev = float(jax.grad(loss)(E0))
    g_fwd = float(jax.jacfwd(loss)(E0))
    g_fd = float((loss(E0 + 1e-4) - loss(E0 - 1e-4)) / 2e-4)
    assert abs(g_rev - g_fwd) / max(abs(g_rev), 1e-12) < 1e-10
    assert abs(g_rev - g_fd) / max(abs(g_fd), 1e-12) < 1e-5


@pytest.mark.parametrize("E_scale", [1e11, 1e-8])
def test_extreme_material_stiffness_scaling_fp32_in_fp64_pcg(E_scale: float):
    """Scale-invariant FP32-in-FP64 Chebyshev and AMG PCG achieve < 1e-10 at E=1e11 & E=1e-8."""
    # 36x36 quad -> 2,738 DOFs > 2,048 threshold so mixed-precision FP32 work_dtype activates.
    mesh = rectangle_quad(36, 36)
    space = FunctionSpace(mesh, n_components=2)
    assert space.n_dofs > 2048

    phys = LinearElasticity(E=E_scale, nu=0.3, dim=2, formulation="plane_strain")
    bc_hom = DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, [0.0, 0.0])
    nbc_tr = NeumannBC.on_boundary(
        mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [0.01 * E_scale, 0.0]
    )
    prob = Problem(space, phys, dirichlet_bcs=[bc_hom], neumann_bcs=[nbc_tr])

    sol_ref = prob.solve(
        SolverConfig(
            method="cg",
            preconditioner="block_jacobi",
            rtol=1e-12,
            atol=1e-30,
            max_iter=5000,
        )
    )
    assert bool(sol_ref.solver_info.converged)

    for prec in ("chebyshev", "amg"):
        sol = prob.solve(
            SolverConfig(
                method="cg",
                preconditioner=prec,
                rtol=1e-11,
                atol=1e-30,
                max_iter=2000,
            )
        )
        assert bool(sol.solver_info.converged)
        rel_err = float(
            jnp.linalg.norm(sol.u_flat - sol_ref.u_flat) / jnp.linalg.norm(sol_ref.u_flat)
        )
        assert rel_err < 1e-10


# ---------------------------------------------------------------------------
# 4. Adversarial Geometry, BCs, Constraints & Solver Paths
# ---------------------------------------------------------------------------


def test_inverted_elements_raise_value_error():
    """Inverted 2D triangle and 3D tetrahedron meshes raise ValueError during setup."""
    verts_2d = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    mesh_inv_2d = Mesh(
        vertices=verts_2d,
        cells=np.array([[0, 2, 1]], dtype=np.int32),
        cell_type=CellType.TRIANGLE,
        degree=1,
    )
    with pytest.raises(ValueError, match="Inverted or degenerate"):
        FunctionSpace(mesh_inv_2d, n_components=1)

    verts_3d = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    mesh_inv_3d = Mesh(
        vertices=verts_3d,
        cells=np.array([[0, 2, 1, 3]], dtype=np.int32),
        cell_type=CellType.TETRAHEDRON,
        degree=1,
    )
    with pytest.raises(ValueError, match="Inverted or degenerate"):
        FunctionSpace(mesh_inv_3d, n_components=1)


@pytest.mark.parametrize("dim", [2, 3])
def test_near_incompressible_elasticity_gpu(dim: int):
    """Near-incompressible elasticity (nu=0.495) converges cleanly in 2D Q2 and 3D Hex8."""
    mesh = rectangle_quad(6, 6, degree=2) if dim == 2 else box_hex(3, 3, 3)
    space = FunctionSpace(mesh, n_components=dim)
    E, nu = 100.0, 0.495
    phys = LinearElasticity(E=E, nu=nu, dim=dim)

    if dim == 2:
        exact_u = lambda x: np.stack([0.01 * x[:, 0], -0.01 * x[:, 1]], axis=-1)
    else:
        exact_u = lambda x: np.stack(
            [0.01 * x[:, 0], -0.01 * x[:, 1], np.zeros_like(x[:, 0])], axis=-1
        )

    sol = Problem(
        space, phys, dirichlet_bcs=[DirichletBC.on_boundary(mesh, exact_u)]
    ).solve(
        SolverConfig(
            method="cg", preconditioner="chebyshev", rtol=1e-12, atol=1e-14, max_iter=3000
        )
    )
    assert bool(sol.solver_info.converged)
    assert sol.l2_error(exact_u) < 1e-11
    sig = sol.compute_derived("stress").quadrature_values
    eps = sol.compute_derived("strain").quadrature_values
    mu = E / (2.0 * (1.0 + nu))
    # Isochoric deformation (tr(eps) = 0) => exact stress sigma = 2 * mu * eps
    rel_sig_err = float(
        jnp.max(jnp.abs(sig - 2.0 * mu * eps)) / jnp.max(jnp.abs(2.0 * mu * eps))
    )
    assert rel_sig_err < 1e-7


def test_overlapping_dirichlet_last_wins_and_periodic_nonlinear_ad():
    """Overlapping DirichletBCs obey last-wins; PeriodicBC+Neumann+Dirichlet nonlinear AD works."""
    mesh = rectangle_quad(4, 4)
    space = FunctionSpace(mesh, n_components=1)

    # Overlapping DirichletBCs: last BC wins on corner (0, 0)
    bc1 = DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 10.0)
    bc2 = DirichletBC.from_predicate(mesh, lambda x: x[:, 1] < 1e-12, 25.0)
    sol_bc = Problem(space, HeatDiffusion(1.0, dim=2), dirichlet_bcs=[bc1, bc2]).solve()
    corner = mesh.locate_vertices(lambda x: (x[:, 0] < 1e-12) & (x[:, 1] < 1e-12))
    assert corner.size == 1
    assert abs(float(sol_bc.u[corner[0], 0]) - 25.0) < 1e-13

    # Combined PeriodicBC + NeumannBC + DirichletBC pin + nonlinear non-symmetric HeatDiffusion
    phys_nl = HeatDiffusion(
        conductivity=lambda T, p: p["k0"] * (1.0 + p["alpha"] * T),
        dim=2,
        is_linear=False,
        params={"k0": jnp.asarray(2.0), "alpha": jnp.asarray(0.25)},
    )
    assert not phys_nl.is_symmetric
    pbc = PeriodicBC.from_matching_boundaries(
        mesh,
        master_predicate=lambda x: x[:, 1] < 1e-12,
        slave_predicate=lambda x: x[:, 1] > 1.0 - 1e-12,
        shift=[0.0, 1.0],
    )
    bc_pin = DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 1.0)
    nbc_r = NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, 3.0)

    prob_per = Problem(
        space, phys_nl, dirichlet_bcs=[bc_pin], neumann_bcs=[nbc_r], constraints=[pbc]
    )
    sol_per = prob_per.solve(SolverConfig(method="direct"))
    assert bool(sol_per.solver_info.converged)
    u_per = np.asarray(sol_per.u[:, 0])
    assert np.max(np.abs(u_per[pbc.slave_nodes] - u_per[pbc.master_nodes])) < 1e-13

    p0 = {"k0": jnp.asarray(2.0), "alpha": jnp.asarray(0.25)}

    # Unconstrained nonlinear non-symmetric direct AD: jax.grad == jax.jacfwd
    prob_unc = Problem(space, phys_nl, dirichlet_bcs=[bc_pin], neumann_bcs=[nbc_r])
    solve_unc_dir = prob_unc.differentiable_solve(SolverConfig(method="direct"))
    g_rev_u = jax.grad(lambda p: jnp.sum(solve_unc_dir(p) ** 2))(p0)
    g_fwd_u = jax.jacfwd(lambda p: jnp.sum(solve_unc_dir(p) ** 2))(p0)
    for key in ("k0", "alpha"):
        assert abs(float(g_rev_u[key]) - float(g_fwd_u[key])) < 1e-9

    # Constrained periodic nonlinear non-symmetric AD (auto/GMRES): jax.grad == jax.jacfwd
    solve_per_auto = prob_per.differentiable_solve(SolverConfig(method="auto"))
    g_rev_p = jax.grad(lambda p: jnp.sum(solve_per_auto(p) ** 2))(p0)
    g_fwd_p = jax.jacfwd(lambda p: jnp.sum(solve_per_auto(p) ** 2))(p0)
    for key in ("k0", "alpha"):
        assert abs(float(g_rev_p[key]) - float(g_fwd_p[key])) < 1e-8
        # By y-symmetry of the problem, periodic and zero-flux top/bottom solutions match
        assert abs(float(g_rev_p[key]) - float(g_rev_u[key])) < 1e-8


def test_matrix_free_matches_csr_and_differentiable_solve():
    """Matrix-free matches CSR (< 1e-10) and differentiable_solve works for heat & elasticity."""
    mesh = rectangle_quad(8, 8)
    cases = [
        (
            FunctionSpace(mesh, n_components=1),
            HeatDiffusion(conductivity=2.7, dim=2),
            [
                DirichletBC.from_predicate(
                    mesh, lambda x: x[:, 0] < 1e-12, lambda x: 1.0 + 0.5 * x[:, 1]
                )
            ],
            [NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, 4.0)],
        ),
        (
            FunctionSpace(mesh, n_components=2),
            LinearElasticity(E=120.0, nu=0.28, dim=2, formulation="plane_stress"),
            [
                DirichletBC.from_predicate(
                    mesh,
                    lambda x: x[:, 0] < 1e-12,
                    lambda x: np.stack(
                        [0.01 * x[:, 1], np.zeros_like(x[:, 1])], axis=-1
                    ),
                )
            ],
            [NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [5.0, -2.0])],
        ),
    ]

    for space, phys, bcs, nbcs in cases:
        prob = Problem(space, phys, dirichlet_bcs=bcs, neumann_bcs=nbcs)
        sol_csr = prob.solve(
            SolverConfig(
                operator="csr", method="cg", preconditioner="chebyshev", rtol=1e-12, atol=1e-14
            )
        )
        sol_mf = prob.solve(
            SolverConfig(
                operator="matrix_free", method="cg", preconditioner="auto", rtol=1e-12, atol=1e-14
            )
        )
        rel = float(
            jnp.linalg.norm(sol_csr.u_flat - sol_mf.u_flat) / jnp.linalg.norm(sol_csr.u_flat)
        )
        assert rel < 1e-10

        fn_csr = prob.differentiable_solve(
            SolverConfig(operator="csr", method="cg", rtol=1e-12, atol=1e-14)
        )
        fn_mf = prob.differentiable_solve(
            SolverConfig(operator="matrix_free", method="cg", rtol=1e-12, atol=1e-14)
        )
        p_def = phys.default_params()
        g_csr = jax.grad(lambda p: jnp.sum(fn_csr(p) ** 2))(p_def)
        g_mf_rev = jax.grad(lambda p: jnp.sum(fn_mf(p) ** 2))(p_def)
        g_mf_fwd = jax.jacfwd(lambda p: jnp.sum(fn_mf(p) ** 2))(p_def)
        for lc, lr, lf in zip(
            jax.tree_util.tree_leaves(g_csr),
            jax.tree_util.tree_leaves(g_mf_rev),
            jax.tree_util.tree_leaves(g_mf_fwd),
        ):
            scale = jnp.maximum(jnp.max(jnp.abs(lc)), 1e-12)
            assert float(jnp.max(jnp.abs(lc - lr)) / scale) < 1e-8
            assert float(jnp.max(jnp.abs(lc - lf)) / scale) < 1e-8


def test_hex27_non_ellpack_bcsr_fallback_chebyshev_amg_and_ad():
    """3D Q2 Hex27 (max_k=375 > 96 ELLPACK cap) works via BCSR with Chebyshev, AMG, and AD."""
    # Small Hex27: verify patch test, cantilever, rmatvec, and AD
    mesh = box_hex(2, 2, 2, degree=2)
    space = FunctionSpace(mesh, n_components=3)
    pat = space.sparsity_pattern
    max_k = int(np.max(np.diff(np.asarray(pat.indptr))))
    assert max_k > 96
    assert pat.ell_csr_idx is None

    phys = LinearElasticity(E=200.0, nu=0.3, dim=3)
    bc_l = DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, [0.0, 0.0, 0.0])
    nbc_r = NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [1.0, -0.5, 0.2])
    prob = Problem(space, phys, dirichlet_bcs=[bc_l], neumann_bcs=[nbc_r])
    sol_direct = prob.solve(SolverConfig(method="direct"))

    for prec in ("chebyshev", "amg"):
        sol = prob.solve(
            SolverConfig(method="cg", preconditioner=prec, rtol=1e-11, atol=1e-13)
        )
        assert bool(sol.solver_info.converged)
        rel = float(
            jnp.linalg.norm(sol.u_flat - sol_direct.u_flat)
            / jnp.linalg.norm(sol_direct.u_flat)
        )
        assert rel < 1e-10

    K_bc, _ = prob.assemble_system()
    assert K_bc.ell_data is None
    v = jnp.linspace(0.1, 1.0, space.n_dofs, dtype=jnp.float64)
    y_mv = K_bc.matvec(v)
    y_rmv = K_bc.rmatvec(v)
    assert float(jnp.max(jnp.abs(y_mv - y_rmv)) / jnp.max(jnp.abs(y_mv))) < 1e-13

    solve_ad = prob.differentiable_solve(
        SolverConfig(method="cg", preconditioner="chebyshev", rtol=1e-11, atol=1e-13)
    )
    g = jax.grad(lambda p: jnp.sum(solve_ad(p) ** 2))(phys.default_params())
    assert np.isfinite(float(g["E"])) and np.isfinite(float(g["nu"]))

    # Larger Hex27 (n_dofs=2187 > 2048): exercises FP32-in-FP64 Chebyshev & AMG + BCSR fallback
    mesh_lg = box_hex(4, 4, 4, degree=2)
    space_lg = FunctionSpace(mesh_lg, n_components=3)
    assert space_lg.n_dofs > 2048 and space_lg.sparsity_pattern.ell_csr_idx is None
    bc_lg = DirichletBC.from_predicate(mesh_lg, lambda x: x[:, 0] < 1e-12, [0.0, 0.0, 0.0])
    nbc_lg = NeumannBC.on_boundary(
        mesh_lg, lambda x: x[:, 0] > 1.0 - 1e-12, [1.0, -0.5, 0.2]
    )
    prob_lg = Problem(space_lg, phys, dirichlet_bcs=[bc_lg], neumann_bcs=[nbc_lg])
    sol_ref = prob_lg.solve(
        SolverConfig(method="cg", preconditioner="block_jacobi", rtol=1e-12, atol=1e-14)
    )
    for prec in ("chebyshev", "amg"):
        sol_lg = prob_lg.solve(
            SolverConfig(method="cg", preconditioner=prec, rtol=1e-11, atol=1e-13)
        )
        assert bool(sol_lg.solver_info.converged)
        rel_lg = float(
            jnp.linalg.norm(sol_lg.u_flat - sol_ref.u_flat)
            / jnp.linalg.norm(sol_ref.u_flat)
        )
        assert rel_lg < 1e-10


def test_boundary_edge_cases_all_constrained_zero_dirichlet_reuse_and_x0_ad():
    """All-constrained mesh, pure-Neumann reaction-diffusion, reuse_operator, and x0 AD."""
    # All DOFs constrained (1x1 quad)
    mesh1 = rectangle_quad(1, 1)
    space1 = FunctionSpace(mesh1, n_components=2)
    exact1 = lambda x: np.stack([0.01 * x[:, 0], -0.02 * x[:, 1]], axis=-1)
    prob1 = Problem(
        space1,
        LinearElasticity(100.0, 0.3, dim=2),
        dirichlet_bcs=[DirichletBC.on_boundary(mesh1, exact1)],
    )
    for cfg in (
        SolverConfig(method="direct"),
        SolverConfig(method="cg", preconditioner="chebyshev"),
        SolverConfig(method="cg", preconditioner="amg"),
        SolverConfig(operator="matrix_free", method="cg"),
    ):
        sol1 = prob1.solve(cfg)
        assert bool(sol1.solver_info.converged) and sol1.l2_error(exact1) < 1e-13

    # Zero Dirichlet BCs (pure Neumann screened Poisson)
    class ScreenedPoisson(PhysicsModel):
        n_components = 1
        dim = 2
        is_linear = True
        is_symmetric = True

        def default_params(self):
            return {"k": jnp.asarray(1.0), "c": jnp.asarray(2.0)}

        def residual_integrand(self, u_q, grad_u_q, x_q, params):
            return params["c"] * u_q, params["k"] * grad_u_q

        def material_tangent(self, x_q, params):
            return params["k"] * jnp.eye(2, dtype=jnp.float64)[None, :, None, :]

        def reaction_tangent(self, x_q, params):
            return jnp.array([[params["c"]]], dtype=jnp.float64)

    mesh_n = rectangle_quad(12, 12)
    space_n = FunctionSpace(mesh_n, n_components=1)
    exact_n = lambda x: np.cos(np.pi * x[:, 0]) * np.cos(np.pi * x[:, 1])
    rhs_n = lambda x: (2.0 * np.pi**2 + 2.0) * np.cos(np.pi * x[:, 0]) * np.cos(
        np.pi * x[:, 1]
    )
    prob_n = Problem(space_n, ScreenedPoisson(), dirichlet_bcs=[], body_force=rhs_n)
    sol_n = prob_n.solve(
        SolverConfig(method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13)
    )
    assert bool(sol_n.solver_info.converged) and sol_n.l2_error(exact_n) < 5e-3

    # Non-zero x0 AD for solve_cg and solve_gmres
    A_spd = jnp.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
    A_ns = jnp.array([[4.0, 1.5, 0.0], [0.5, 3.0, 1.2], [0.0, 0.8, 2.5]])
    b = jnp.array([1.0, 2.0, 3.0])
    x0 = jnp.array([0.2, 0.5, 1.1])
    s0 = jnp.asarray(2.5)

    for fn in (
        lambda s: jnp.sum(solve_cg(lambda v: (s * A_spd) @ v, b, x0=x0, rtol=1e-12, atol=1e-14)[0] ** 2),
        lambda s: jnp.sum(solve_gmres(lambda v: (s * A_ns) @ v, b, x0=x0, rtol=1e-12, atol=1e-14)[0] ** 2),
    ):
        g_rev = float(jax.grad(fn)(s0))
        g_fwd = float(jax.jacfwd(fn)(s0))
        g_fd = float((fn(s0 + 1e-6) - fn(s0 - 1e-6)) / 2e-6)
        assert abs(g_rev - g_fwd) < 1e-9
        assert abs(g_rev - g_fd) / abs(g_fd) < 1e-6


# ---------------------------------------------------------------------------
# 5. GPU Resource & Repeated-Solve Determinism
# ---------------------------------------------------------------------------


def test_gpu_repeated_solve_determinism_and_vram_budget():
    """Repeated GPU solves are deterministic (< 1e-12) and peak JAX VRAM stays < 1,500 MiB."""
    assert jax.default_backend() == "gpu"

    mesh2 = rectangle_quad(64, 64)
    space2 = FunctionSpace(mesh2, n_components=2)
    prob2 = Problem(
        space2,
        LinearElasticity(E=100.0, nu=0.3, dim=2),
        dirichlet_bcs=[
            DirichletBC.from_predicate(mesh2, lambda x: x[:, 0] < 1e-12, [0.0, 0.0])
        ],
        neumann_bcs=[
            NeumannBC.on_boundary(mesh2, lambda x: x[:, 0] > 1.0 - 1e-12, [2.0, -1.0])
        ],
    )
    cfg_amg = SolverConfig(method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13)
    sols2 = [prob2.solve(cfg_amg) for _ in range(3)]
    for s in sols2[1:]:
        assert float(jnp.max(jnp.abs(s.u_flat - sols2[0].u_flat))) < 1e-12

    mesh3 = box_hex(12, 12, 12)
    space3 = FunctionSpace(mesh3, n_components=1)
    prob3 = Problem(
        space3,
        HeatDiffusion(conductivity=1.5, dim=3),
        dirichlet_bcs=[
            DirichletBC.from_predicate(mesh3, lambda x: x[:, 0] < 1e-12, 0.0),
            DirichletBC.from_predicate(mesh3, lambda x: x[:, 0] > 1.0 - 1e-12, 100.0),
        ],
    )
    cfg_cheb = SolverConfig(method="cg", preconditioner="chebyshev", rtol=1e-11, atol=1e-13)
    sols3 = [prob3.solve(cfg_cheb) for _ in range(3)]
    for s in sols3[1:]:
        assert float(jnp.max(jnp.abs(s.u_flat - sols3[0].u_flat))) < 1e-12

    dev = jax.devices("gpu")[0]
    stats = dev.memory_stats()
    peak_mib = stats.get("peak_bytes_in_use", 0) / (1024**2)
    assert peak_mib < 1500.0, f"Peak JAX GPU memory {peak_mib:.1f} MiB exceeded 1,500 MiB cap"


# ---------------------------------------------------------------------------
# 6. Post-Fix Regressions for Gate 2 Bugs #1, #2, and #3
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("E_scale", [1e11, 1e-8, 1e-11])
def test_nonhomogeneous_dirichlet_lifting_extreme_scales(E_scale: float):
    """Bug #1 regression: non-homogeneous Dirichlet patch test stays < 1e-10 across E scales."""
    mesh = rectangle_quad(36, 36)  # 2,738 DOFs > 2,048 -> activates FP32-in-FP64 work_dtype
    space = FunctionSpace(mesh, n_components=2)
    assert space.n_dofs > 2048

    phys = LinearElasticity(E=E_scale, nu=0.3, dim=2, formulation="plane_strain")
    exact_lin = lambda x: np.stack(
        [0.02 * x[:, 0] + 0.01 * x[:, 1], -0.005 * x[:, 0] + 0.01 * x[:, 1]],
        axis=-1,
    )
    prob = Problem(space, phys, dirichlet_bcs=[DirichletBC.on_boundary(mesh, exact_lin)])
    u_exact = space.interpolate(exact_lin)
    dep = np.asarray(prob.compiled_dirichlet.dep_dofs)
    g_vals = np.asarray(prob.compiled_dirichlet.values)

    for prec in ("chebyshev", "amg"):
        sol = prob.solve(
            SolverConfig(
                method="cg",
                preconditioner=prec,
                rtol=1e-11,
                atol=1e-30,
                max_iter=2000,
            )
        )
        assert bool(sol.solver_info.converged)
        rel_err = float(
            jnp.linalg.norm(sol.u_flat - u_exact) / jnp.linalg.norm(u_exact)
        )
        assert rel_err < 1e-10
        assert float(np.max(np.abs(np.asarray(sol.u_flat)[dep] - g_vals))) < 1e-14

    # Verify non-zero u0 warm-start with Dirichlet lifting also preserves exactness
    sol_u0 = prob.solve(
        SolverConfig(
            method="cg", preconditioner="chebyshev", rtol=1e-11, atol=1e-30, max_iter=2000
        ),
        u0=0.5 * u_exact,
    )
    assert bool(sol_u0.solver_info.converged)
    rel_u0 = float(jnp.linalg.norm(sol_u0.u_flat - u_exact) / jnp.linalg.norm(u_exact))
    assert rel_u0 < 1e-10


def test_constrained_periodic_direct_differentiable_solve_linear_and_nonlinear():
    """Bug #2 regression: PeriodicBC differentiable_solve(method='direct') works for linear & nonlinear."""
    mesh = rectangle_quad(4, 4)
    space = FunctionSpace(mesh, n_components=1)
    pbc = PeriodicBC.from_matching_boundaries(
        mesh,
        master_predicate=lambda x: x[:, 1] < 1e-12,
        slave_predicate=lambda x: x[:, 1] > 1.0 - 1e-12,
        shift=[0.0, 1.0],
    )
    bc_pin = DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 1.0)
    nbc_r = NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, 3.0)

    # Linear constrained direct AD
    prob_lin = Problem(
        space,
        HeatDiffusion(conductivity=2.0, dim=2),
        dirichlet_bcs=[bc_pin],
        neumann_bcs=[nbc_r],
        constraints=[pbc],
    )
    solve_lin_dir = prob_lin.differentiable_solve(SolverConfig(method="direct"))
    k0 = jnp.asarray(2.0, dtype=jnp.float64)
    loss_lin = lambda k: jnp.sum(solve_lin_dir(k) ** 2)
    g_lin_rev = float(jax.grad(loss_lin)(k0))
    g_lin_fwd = float(jax.jacfwd(loss_lin)(k0))
    g_lin_fd = float((loss_lin(k0 + 1e-6) - loss_lin(k0 - 1e-6)) / 2e-6)
    assert abs(g_lin_rev - g_lin_fwd) < 1e-10
    assert abs(g_lin_rev - g_lin_fd) / max(abs(g_lin_fd), 1e-12) < 1e-6

    # Nonlinear non-symmetric constrained direct AD
    phys_nl = HeatDiffusion(
        conductivity=lambda T, p: p["k0"] * (1.0 + p["alpha"] * T),
        dim=2,
        is_linear=False,
        params={"k0": jnp.asarray(2.0), "alpha": jnp.asarray(0.25)},
    )
    assert not phys_nl.is_symmetric
    prob_nl = Problem(
        space,
        phys_nl,
        dirichlet_bcs=[bc_pin],
        neumann_bcs=[nbc_r],
        constraints=[pbc],
    )
    solve_nl_dir = prob_nl.differentiable_solve(SolverConfig(method="direct"))
    p0 = {"k0": jnp.asarray(2.0), "alpha": jnp.asarray(0.25)}
    loss_nl = lambda p: jnp.sum(solve_nl_dir(p) ** 2)
    g_nl_rev = jax.grad(loss_nl)(p0)
    g_nl_fwd = jax.jacfwd(loss_nl)(p0)
    for key in ("k0", "alpha"):
        assert abs(float(g_nl_rev[key]) - float(g_nl_fwd[key])) < 1e-9
        eps = 1e-6
        p_plus = dict(p0)
        p_minus = dict(p0)
        p_plus[key] = p0[key] + eps
        p_minus[key] = p0[key] - eps
        fd = float((loss_nl(p_plus) - loss_nl(p_minus)) / (2.0 * eps))
        assert abs(float(g_nl_rev[key]) - fd) / max(abs(fd), 1e-12) < 1e-5


@pytest.mark.parametrize("E_scale", [1e-11, 1e20])
def test_block_jacobi_scale_invariance_3d_and_2d(E_scale: float):
    """Bug #3 regression: BlockJacobiPreconditioner inverts exact 2x2 & 3x3 blocks across scales."""
    # 3D Hex8
    mesh3 = box_hex(3, 3, 3)
    space3 = FunctionSpace(mesh3, n_components=3)
    prob3 = Problem(
        space3,
        LinearElasticity(E=E_scale, nu=0.3, dim=3),
        dirichlet_bcs=[
            DirichletBC.from_predicate(mesh3, lambda x: x[:, 0] < 1e-12, [0.0, 0.0, 0.0])
        ],
    )
    K3, _ = prob3.assemble_system()
    mask3 = prob3.compiled_dirichlet.constrained_mask
    bj3 = BlockJacobiPreconditioner.from_csr(K3, block_size=3, constrained_mask=mask3)
    blocks3 = extract_nodal_blocks_csr(K3, 3)
    prod3 = jnp.einsum("nij,njk->nik", bj3.inv_blocks, blocks3)
    assert float(jnp.max(jnp.abs(prod3 - jnp.eye(3)[None, :, :]))) < 1e-12

    # 2D Quad4 (test even smaller E = 1e-20 in 2D)
    E2 = 1e-20 if E_scale < 1.0 else E_scale
    mesh2 = rectangle_quad(4, 4)
    space2 = FunctionSpace(mesh2, n_components=2)
    prob2 = Problem(
        space2,
        LinearElasticity(E=E2, nu=0.3, dim=2),
        dirichlet_bcs=[
            DirichletBC.from_predicate(mesh2, lambda x: x[:, 0] < 1e-12, [0.0, 0.0])
        ],
    )
    K2, _ = prob2.assemble_system()
    mask2 = prob2.compiled_dirichlet.constrained_mask
    bj2 = BlockJacobiPreconditioner.from_csr(K2, block_size=2, constrained_mask=mask2)
    blocks2 = extract_nodal_blocks_csr(K2, 2)
    prod2 = jnp.einsum("nij,njk->nik", bj2.inv_blocks, blocks2)
    assert float(jnp.max(jnp.abs(prod2 - jnp.eye(2)[None, :, :]))) < 1e-12
