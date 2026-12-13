"""Comprehensive tests for M2: Heterogeneous Materials, ML Constitutive Models, & ML Initializers.

Covers:
1. ``evaluate_spatial_field`` (scalar, cell, quadrature, nodal Lagrange, callable + AD),
   ``simp_penalized_modulus``, and ``halpin_tsai_orthotropic`` (2D & 3D limits, PD, AD).
2. ``HeterogeneousPhysics`` wrapping ``LinearElasticity`` (CSR & matrix-free, SIMP & Halpin-Tsai),
   ``Hyperelasticity``, ``HeatDiffusion(1.0)`` (0D-leaf point-wise ``vmap``), and stateful
   ``OrthotropicPlasticity`` (0D-leaf point-wise ``vmap``), including ``differentiable_solve`` /
   ``differentiable_step`` sensitivities and ``"material_<key>"`` derived quantities + VTU export.
3. ``MLConstitutiveModel`` (``init_strain_energy_mlp`` zero-energy & zero-stress at reference,
   ``from_strain_energy``, ``from_stress_map`` non-symmetric GMRES + transpose IFT AD,
   ``from_stateful_map`` post-commit ``sol.state`` & ``differentiable_step``) and
   ``MockMLConstitutiveModel`` (``from_hyperelastic`` Neo-Hookean & SVK, ``from_linear_elastic``
   plane strain / plane stress / 3D, ``from_physics_model`` stateless & stateful plasticity)
   reproducing underlying analytical/standard models to <= 1e-10.
4. ``SolverInitializer``, ``MLSolverInitializer`` (``mlp`` + ``train_step`` exact AD vs FD and
   monotone loss decrease across ``energy``, ``residual``, and ``supervised`` objectives, plus
   ``PeriodicBC`` / ``ConstraintSystem`` projection), and ``MockMLSolverInitializer``
   (``from_linear_surrogate`` & ``from_analytical`` exact match <= 1e-10, identical nonlinear
   equilibrium <= 1e-9, and strict Newton iteration reduction vs zero initialization).
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
from femx.ml import (
    MLConstitutiveModel,
    MLSolverInitializer,
    MockMLConstitutiveModel,
    MockMLSolverInitializer,
    SolverInitializer,
    init_strain_energy_mlp,
)
from femx.physics.heterogeneous import (
    HeterogeneousPhysics,
    evaluate_spatial_field,
    halpin_tsai_orthotropic,
    simp_penalized_modulus,
)


# ---------------------------------------------------------------------------
# 1. Spatial Fields, SIMP, and Halpin-Tsai Micromechanics
# ---------------------------------------------------------------------------


def test_evaluate_spatial_field_all_representations_and_ad():
    mesh = fx.rectangle_quad(4, 3)  # E = 12, V = 20 (distinct E != V)
    space = fx.FunctionSpace(mesh, n_components=2)
    n_elem, n_quad, _ = space.geometry.x_q.shape
    n_verts = space.n_nodes
    x_q = np.asarray(space.geometry.x_q)

    # 1. Scalar
    f_scalar = evaluate_spatial_field(space, 42.5)
    assert f_scalar.shape == (n_elem, n_quad)
    assert f_scalar.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(f_scalar), 42.5, rtol=0.0, atol=1e-15)

    # 2. Cell-wise scalar and tensor
    cell_vals = jnp.arange(n_elem, dtype=jnp.float64) + 1.0
    f_cell = evaluate_spatial_field(space, cell_vals)
    assert f_cell.shape == (n_elem, n_quad)
    np.testing.assert_allclose(
        np.asarray(f_cell),
        np.broadcast_to(np.asarray(cell_vals)[:, None], (n_elem, n_quad)),
        atol=1e-15,
    )

    cell_vec = jnp.stack([cell_vals, 2.0 * cell_vals], axis=-1)
    f_cell_vec = evaluate_spatial_field(space, cell_vec)
    assert f_cell_vec.shape == (n_elem, n_quad, 2)

    # 3. Quadrature-wise
    quad_vals = jnp.asarray(10.0 + 3.0 * x_q[..., 0] - 2.0 * x_q[..., 1])
    f_quad = evaluate_spatial_field(space, quad_vals)
    assert f_quad.shape == (n_elem, n_quad)
    np.testing.assert_allclose(np.asarray(f_quad), np.asarray(quad_vals), atol=1e-15)

    # 4. Vertex / nodal interpolation via primary Lagrange basis + AD wrt nodal values
    verts = jnp.asarray(mesh.vertices, dtype=jnp.float64)
    # Q1 basis reproduces bilinear a + b*x + c*y + d*x*y to machine precision!
    nodal_vals = 5.0 + 2.5 * verts[:, 0] - 1.5 * verts[:, 1] + 0.8 * verts[:, 0] * verts[:, 1]
    f_nodal = evaluate_spatial_field(space, nodal_vals)
    exact_quad = 5.0 + 2.5 * x_q[..., 0] - 1.5 * x_q[..., 1] + 0.8 * x_q[..., 0] * x_q[..., 1]
    np.testing.assert_allclose(np.asarray(f_nodal), exact_quad, rtol=1e-14, atol=1e-14)

    loss_nodal = lambda nv: jnp.sum(evaluate_spatial_field(space, nv) ** 2 * space.geometry.JxW)
    g_nodal = np.asarray(jax.grad(loss_nodal)(nodal_vals))
    eps = 1e-6
    e3 = jnp.zeros((n_verts,), dtype=jnp.float64).at[3].set(1.0)
    fd_3 = float(loss_nodal(nodal_vals + eps * e3) - loss_nodal(nodal_vals - eps * e3)) / (2.0 * eps)
    assert abs(g_nodal[3] - fd_3) / max(abs(fd_3), 1.0) < 1e-8

    # 5. Callable fn(x_q) and fn(x_q, params) + AD wrt params
    f_fn1 = evaluate_spatial_field(space, lambda xq: 1.0 + xq[..., 0] ** 2)
    np.testing.assert_allclose(np.asarray(f_fn1), 1.0 + x_q[..., 0] ** 2, atol=1e-15)

    p0 = {"a": jnp.asarray(2.0, dtype=jnp.float64), "b": jnp.asarray(3.0, dtype=jnp.float64)}
    fn_param = lambda xq, p: p["a"] * jnp.cos(xq[..., 0]) + p["b"] * xq[..., 1]
    loss_p = lambda p: jnp.sum(evaluate_spatial_field(space, fn_param, p) * space.geometry.JxW)
    g_p = jax.grad(loss_p)(p0)
    fd_a = float(
        loss_p({"a": p0["a"] + eps, "b": p0["b"]}) - loss_p({"a": p0["a"] - eps, "b": p0["b"]})
    ) / (2.0 * eps)
    assert abs(float(g_p["a"]) - fd_a) < 1e-9


def test_simp_and_halpin_tsai_micromechanics():
    # SIMP interpolation & derivative
    rho = jnp.array([0.0, 0.5, 1.0], dtype=jnp.float64)
    E_simp = simp_penalized_modulus(rho, E0=200.0, Emin=1e-4, penal=3.0)
    np.testing.assert_allclose(
        np.asarray(E_simp),
        np.array([1e-4, 1e-4 + 0.125 * (200.0 - 1e-4), 200.0]),
        rtol=1e-14,
        atol=1e-14,
    )
    dE_drho = jax.grad(lambda r: simp_penalized_modulus(r, 200.0, 1e-4, 3.0))(
        jnp.asarray(0.4, dtype=jnp.float64)
    )
    np.testing.assert_allclose(float(dE_drho), 3.0 * (0.4**2) * (200.0 - 1e-4), rtol=1e-13)

    # Halpin-Tsai 2D & 3D exact matrix (v_f=0) and fiber (v_f=1) limits + monotone grading
    E_f, nu_f = 230.0e3, 0.22
    E_m, nu_m = 3.5e3, 0.35
    G_f = E_f / (2.0 * (1.0 + nu_f))
    G_m = E_m / (2.0 * (1.0 + nu_m))

    ht2_0 = halpin_tsai_orthotropic(0.0, E_f=E_f, nu_f=nu_f, E_m=E_m, nu_m=nu_m, dim=2)
    assert set(ht2_0.keys()) == {"E_x", "E_y", "nu_xy", "G_xy", "angle_deg"}
    np.testing.assert_allclose(float(ht2_0["E_x"]), E_m, rtol=1e-13)
    np.testing.assert_allclose(float(ht2_0["E_y"]), E_m, rtol=1e-13)
    np.testing.assert_allclose(float(ht2_0["nu_xy"]), nu_m, rtol=1e-13)
    np.testing.assert_allclose(float(ht2_0["G_xy"]), G_m, rtol=1e-13)

    ht2_1 = halpin_tsai_orthotropic(1.0, E_f=E_f, nu_f=nu_f, E_m=E_m, nu_m=nu_m, dim=2, angle_deg=30.0)
    np.testing.assert_allclose(float(ht2_1["E_x"]), E_f, rtol=1e-13)
    np.testing.assert_allclose(float(ht2_1["E_y"]), E_f, rtol=1e-13)
    np.testing.assert_allclose(float(ht2_1["nu_xy"]), nu_f, rtol=1e-13)
    np.testing.assert_allclose(float(ht2_1["G_xy"]), G_f, rtol=1e-13)
    np.testing.assert_allclose(float(ht2_1["angle_deg"]), 30.0, rtol=1e-13)

    # 3D spatially varying v_f and angle_deg + compliance positive definiteness
    vf_grid = jnp.linspace(0.0, 1.0, 5, dtype=jnp.float64)
    ang_grid = jnp.linspace(-45.0, 45.0, 5, dtype=jnp.float64)
    ht3 = halpin_tsai_orthotropic(
        vf_grid, E_f=E_f, nu_f=nu_f, E_m=E_m, nu_m=nu_m, dim=3, angle_deg=ang_grid
    )
    assert set(ht3.keys()) == {
        "E_x", "E_y", "E_z", "nu_xy", "nu_yz", "nu_xz", "G_xy", "G_yz", "G_xz", "angle_deg"
    }
    assert np.all(np.diff(np.asarray(ht3["E_x"])) > 0.0)
    assert np.all(np.diff(np.asarray(ht3["E_y"])) > 0.0)
    # Construct 3D orthotropic LinearElasticity at each v_f to confirm SPD compliance
    for idx in range(5):
        scalar_props = {k: float(v[idx]) for k, v in ht3.items()}
        le3 = fx.LinearElasticity.orthotropic(dim=3, **scalar_props)
        assert le3.dim == 3


# ---------------------------------------------------------------------------
# 2. HeterogeneousPhysics Wrapping Linear, Hyperelastic, Heat, & Plasticity
# ---------------------------------------------------------------------------


def test_heterogeneous_linear_elasticity_simp_halpin_tsai_and_vtu(tmp_path: Path):
    mesh = fx.rectangle_quad(3, 3)
    space = fx.FunctionSpace(mesh, n_components=2)
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
    ]
    nbc = [
        fx.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.0, -5.0]),
    ]

    # A. SIMP topology-optimization sensitivity wrt nodal densities (CSR vs matrix-free + AD vs FD)
    base_iso = fx.LinearElasticity(E=100.0, nu=0.3, dim=2, formulation="plane_stress")
    rho_nodal0 = jnp.linspace(0.4, 0.95, space.n_nodes, dtype=jnp.float64)

    def simp_map(x_q: jax.Array, rho_v: jax.Array) -> dict[str, jax.Array]:
        del x_q
        rho_q = evaluate_spatial_field(space, rho_v, layout="nodal")
        return {"E": simp_penalized_modulus(rho_q, E0=120.0, Emin=1e-3, penal=3.0), "nu": 0.3}

    het_simp = HeterogeneousPhysics(base_iso, simp_map, space=space, default_params=rho_nodal0)
    assert het_simp.is_linear and het_simp.is_symmetric and not het_simp.is_stateful
    assert het_simp.material_tangent(space.geometry.x_q, rho_nodal0).shape == (
        space.n_elements, space.geometry.x_q.shape[1], 2, 2, 2, 2
    )

    prob_simp = fx.Problem(space, het_simp, dirichlet_bcs=bcs, neumann_bcs=nbc)
    sol_csr = prob_simp.solve(fx.SolverConfig(method="cg", operator="csr", rtol=1e-12, atol=1e-14))
    sol_mf = prob_simp.solve(
        fx.SolverConfig(method="cg", operator="matrix_free", rtol=1e-12, atol=1e-14)
    )
    np.testing.assert_allclose(np.asarray(sol_mf.u_flat), np.asarray(sol_csr.u_flat), rtol=1e-10, atol=1e-11)

    # Derived material_<key> inspection & VTU export
    assert "material_E" in sol_csr.available_derived
    assert "material_nu" in sol_csr.available_derived
    fo_E = sol_csr.compute_derived("material_E")
    np.testing.assert_allclose(
        np.asarray(fo_E.quadrature_values),
        np.asarray(simp_map(space.geometry.x_q, rho_nodal0)["E"]),
        rtol=1e-13,
    )
    pre_meshio = {k for k in sys.modules if k == "meshio" or k.startswith("meshio.")}
    try:
        vtu_file = tmp_path / "het_simp.vtu"
        sol_csr.export_vtu(vtu_file, derived=("von_mises", "material_E"))
        assert vtu_file.exists()
    finally:
        if not pre_meshio:
            for mod_name in [k for k in sys.modules if k == "meshio" or k.startswith("meshio.")]:
                sys.modules.pop(mod_name, None)

    # Differentiable compliance sensitivity wrt nodal densities vs central finite differences
    diff_solve = prob_simp.differentiable_solve(fx.SolverConfig(method="direct"))
    compliance_fn = lambda r: jnp.dot(prob_simp.external_load, diff_solve(r))
    g_ad = np.asarray(jax.grad(compliance_fn)(rho_nodal0))
    eps = 1e-6
    for idx in (0, 7, 15):
        pert = jnp.zeros_like(rho_nodal0).at[idx].set(1.0)
        fd = float(compliance_fn(rho_nodal0 + eps * pert) - compliance_fn(rho_nodal0 - eps * pert)) / (
            2.0 * eps
        )
        assert abs(g_ad[idx] - fd) / max(abs(fd), 1e-12) < 1e-6
    # Increasing density increases stiffness -> decreases compliance (negative gradient)
    assert np.all(g_ad <= 1e-12) and np.min(g_ad) < -1e-4

    # B. Functionally graded Halpin-Tsai orthotropic composite plate
    base_ortho = fx.LinearElasticity.orthotropic(
        dim=2, E_x=100.0, E_y=10.0, nu_xy=0.3, G_xy=5.0, angle_deg=0.0
    )
    ht_map = lambda x_q, theta_scale: halpin_tsai_orthotropic(
        0.2 + 0.5 * x_q[..., 0],
        E_f=220.0,
        nu_f=0.2,
        E_m=4.0,
        nu_m=0.35,
        dim=2,
        angle_deg=theta_scale * 45.0 * x_q[..., 1],
    )
    het_ht = HeterogeneousPhysics(
        base_ortho, ht_map, space=space, default_params=jnp.asarray(1.0, dtype=jnp.float64)
    )
    sol_ht = fx.Problem(space, het_ht, dirichlet_bcs=bcs, neumann_bcs=nbc).solve()
    assert bool(sol_ht.solver_info.converged)
    assert "material_E_x" in sol_ht.available_derived
    assert "material_angle_deg" in sol_ht.available_derived
    np.testing.assert_allclose(
        np.asarray(sol_ht.compute_derived("material_angle_deg").quadrature_values),
        np.asarray(45.0 * space.geometry.x_q[..., 1]),
        atol=1e-13,
    )


def test_heterogeneous_hyperelasticity_and_heat_diffusion_0d_leaf_vmap():
    mesh = fx.rectangle_quad(3, 3)

    # 1. HeatDiffusion(1.0) expects 0D scalar conductivity in isotropic_scalar mode;
    #    verify HeterogeneousPhysics point-wise vmap works without ValueError and matches exact quad HeatDiffusion.
    sp_heat = fx.FunctionSpace(mesh, n_components=1)
    p_heat0 = jnp.array([2.0, 1.5], dtype=jnp.float64)
    k_callable = lambda x_q, p: 1.0 + p[0] * x_q[..., 0] + p[1] * x_q[..., 1]

    het_heat = HeterogeneousPhysics(
        fx.HeatDiffusion(1.0, dim=2),
        k_callable,
        space=sp_heat,
        default_params=p_heat0,
    )
    bcs_h = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=10.0),
    ]
    prob_hh = fx.Problem(sp_heat, het_heat, dirichlet_bcs=bcs_h, body_force=5.0)
    sol_hh = prob_hh.solve()

    k_quad_exact = k_callable(sp_heat.geometry.x_q, p_heat0)
    prob_href = fx.Problem(
        sp_heat, fx.HeatDiffusion(k_quad_exact, dim=2), dirichlet_bcs=bcs_h, body_force=5.0
    )
    sol_href = prob_href.solve()

    np.testing.assert_allclose(np.asarray(sol_hh.u_flat), np.asarray(sol_href.u_flat), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(sol_hh.compute_derived("heat_flux").quadrature_values),
        np.asarray(sol_href.compute_derived("heat_flux").quadrature_values),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(sol_hh.compute_derived("material_conductivity").quadrature_values),
        np.asarray(k_quad_exact),
        rtol=1e-13,
    )

    # Differentiable sensitivity on 0D-leaf HeatDiffusion wrapper
    diff_hh = prob_hh.differentiable_solve(fx.SolverConfig(method="direct"))
    loss_hh = lambda p: jnp.sum(diff_hh(p) ** 2)
    g_hh = np.asarray(jax.grad(loss_hh)(p_heat0))
    eps = 1e-6
    fd_0 = float(
        loss_hh(p_heat0 + jnp.array([eps, 0.0])) - loss_hh(p_heat0 - jnp.array([eps, 0.0]))
    ) / (2.0 * eps)
    assert abs(g_hh[0] - fd_0) / abs(fd_0) < 1e-6

    # 2. Hyperelasticity wrapper: uniform reproduction + graded Neo-Hookean AD sensitivity
    sp_vec = fx.FunctionSpace(mesh, n_components=2)
    bcs_v = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.18, 0.06]),
    ]
    base_nh = fx.Hyperelasticity(E=100.0, nu=0.3, dim=2, model="neo_hookean")
    het_nh_uni = HeterogeneousPhysics(
        base_nh, {"E": 100.0, "nu": 0.3}, space=sp_vec
    )
    sol_nh_ref = fx.Problem(sp_vec, base_nh, dirichlet_bcs=bcs_v).solve()
    sol_nh_uni = fx.Problem(sp_vec, het_nh_uni, dirichlet_bcs=bcs_v).solve()
    np.testing.assert_allclose(
        np.asarray(sol_nh_uni.u_flat), np.asarray(sol_nh_ref.u_flat), rtol=1e-11, atol=1e-12
    )

    alpha0 = jnp.asarray(0.8, dtype=jnp.float64)
    het_nh_grad = HeterogeneousPhysics(
        base_nh,
        lambda x_q, a: {"E": 80.0 * (1.0 + a * x_q[..., 0]), "nu": 0.3},
        space=sp_vec,
        default_params=alpha0,
    )
    prob_nh_grad = fx.Problem(sp_vec, het_nh_grad, dirichlet_bcs=bcs_v)
    diff_nh = prob_nh_grad.differentiable_solve(fx.SolverConfig(method="direct"))
    loss_nh = lambda a: jnp.sum(diff_nh(a) ** 2)
    g_nh = float(jax.grad(loss_nh)(alpha0))
    fd_nh = float(loss_nh(alpha0 + eps) - loss_nh(alpha0 - eps)) / (2.0 * eps)
    assert abs(g_nh - fd_nh) / max(abs(fd_nh), 1e-12) < 1e-6


def test_heterogeneous_orthotropic_plasticity_pointwise_vmap_and_ad():
    mesh = fx.rectangle_quad(2, 1)
    space = fx.FunctionSpace(mesh, n_components=2)
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0, component=0),
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 1] <= 1e-12, value=0.0, component=1),
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=0.03, component=0),
    ]
    base_plast = fx.OrthotropicPlasticity.isotropic(
        E=100.0, nu=0.3, sigma_y0=1.2, H_iso=8.0, dim=2
    )

    # A. Spatially constant field with (E, Q) shape reproduces OrthotropicPlasticity exactly
    sy_const_eq = jnp.full(space.geometry.JxW.shape, 1.2, dtype=jnp.float64)
    het_const = HeterogeneousPhysics(
        base_plast, {"sigma_y0": sy_const_eq}, space=space
    )
    assert het_const.is_stateful and het_const.is_symmetric and not het_const.is_linear

    cfg_dir = fx.SolverConfig(method="direct")
    sol_ref = fx.Problem(space, base_plast, dirichlet_bcs=bcs).solve(cfg_dir)
    sol_het_c = fx.Problem(space, het_const, dirichlet_bcs=bcs).solve(cfg_dir)
    np.testing.assert_allclose(
        np.asarray(sol_het_c.u_flat), np.asarray(sol_ref.u_flat), rtol=1e-11, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(sol_het_c.state["epbar"]), np.asarray(sol_ref.state["epbar"]), rtol=1e-11, atol=1e-12
    )
    # Verify post-commit sol.state derived stress matches without re-running return map
    np.testing.assert_allclose(
        np.asarray(sol_het_c.compute_derived("stress").quadrature_values),
        np.asarray(sol_ref.compute_derived("stress").quadrature_values),
        rtol=1e-11,
        atol=1e-12,
    )

    # B. Spatially graded yield strength + Halpin-Tsai moduli + differentiable_step AD check
    sy_scale0 = jnp.asarray(1.0, dtype=jnp.float64)

    def graded_plast_map(x_q: jax.Array, sy_scale: jax.Array) -> dict[str, jax.Array]:
        ht = halpin_tsai_orthotropic(
            0.25 + 0.3 * x_q[..., 0],
            E_f=180.0,
            nu_f=0.25,
            E_m=60.0,
            nu_m=0.35,
            dim=3,
            angle_deg=15.0 * x_q[..., 1],
        )
        ht["sigma_y0"] = sy_scale * (0.9 + 1.4 * x_q[..., 0])
        return ht

    het_grad_plast = HeterogeneousPhysics(
        base_plast, graded_plast_map, space=space, default_params=sy_scale0
    )
    bcs_neumann = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0, component=0),
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 1] <= 1e-12, value=0.0, component=1),
    ]
    nbc_pull = [
        fx.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=2.4, component=0),
    ]
    prob_gp = fx.Problem(space, het_grad_plast, dirichlet_bcs=bcs_neumann, neumann_bcs=nbc_pull)
    steps = prob_gp.solve_load_steps([0.5, 1.0], solver=cfg_dir)
    sol_final = steps[-1]
    assert bool(sol_final.solver_info.converged)

    epbar_q = np.asarray(sol_final.compute_derived("equivalent_plastic_strain").quadrature_values)
    xq_x = np.asarray(space.geometry.x_q[..., 0])
    # Left element (lower yield stress) yields strictly more than right element (higher yield stress)
    assert float(np.mean(epbar_q[xq_x < 0.5])) > float(np.mean(epbar_q[xq_x > 0.5]))
    assert "material_sigma_y0" in sol_final.available_derived

    step_fn = prob_gp.differentiable_step(cfg_dir)
    st0 = prob_gp.init_state()

    @jax.jit
    def one_step_loss(s_param: jax.Array) -> jax.Array:
        u1, _ = step_fn(s_param, st0, 1.0)
        return jnp.sum(u1 * u1)

    g_ad = float(jax.grad(one_step_loss)(sy_scale0))
    eps = 1e-6
    fd = float(one_step_loss(sy_scale0 + eps) - one_step_loss(sy_scale0 - eps)) / (2.0 * eps)
    assert abs(g_ad - fd) / max(abs(fd), 1e-12) < 1e-5


# ---------------------------------------------------------------------------
# 3. MLConstitutiveModel & MockMLConstitutiveModel
# ---------------------------------------------------------------------------


def test_strain_energy_mlp_zero_stress_at_zero_strain_and_bvp():
    for dim in (2, 3):
        for finite_strain in (False, True):
            pot_fn, mlp_params = init_strain_energy_mlp(
                dim=dim, hidden_dims=(12, 12), finite_strain=finite_strain, seed=7 + dim
            )
            ml_phys = MLConstitutiveModel.from_strain_energy(
                pot_fn, mlp_params, dim=dim, finite_strain=finite_strain
            )
            assert ml_phys.is_symmetric and not ml_phys.is_stateful

            gu_zero = jnp.zeros((1, 1, dim, dim), dtype=jnp.float64)
            xq_dummy = jnp.zeros((1, 1, dim), dtype=jnp.float64)
            w0 = ml_phys.evaluate_energy_density(gu_zero, xq_dummy)
            s0 = ml_phys.evaluate_stress(gu_zero, xq_dummy)
            c0 = ml_phys.evaluate_tangent(gu_zero, xq_dummy)

            assert float(jnp.max(jnp.abs(w0))) <= 1e-15
            assert float(jnp.max(jnp.abs(s0))) <= 1e-14
            # Major symmetry of strain-energy 4th-order tangent: C_{ijkl} == C_{klij}
            c0_np = np.asarray(c0[0, 0]).reshape(dim * dim, dim * dim)
            np.testing.assert_allclose(c0_np, c0_np.T, rtol=1e-12, atol=1e-13)
            if not finite_strain:
                gu_test = 0.02 * jnp.eye(dim, dtype=jnp.float64)[None, None]
                assert float(ml_phys.evaluate_energy_density(gu_test, xq_dummy)[0, 0]) > 0.0

    # End-to-end solve + differentiable_solve wrt neural weights
    mesh = fx.rectangle_quad(2, 1)
    space = fx.FunctionSpace(mesh, n_components=2)
    ml_nh = MLConstitutiveModel.strain_energy_mlp(
        dim=2, hidden_dims=(12, 12), finite_strain=True, seed=3
    )
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.1, 0.03]),
    ]
    cfg_dir = fx.SolverConfig(method="direct")
    prob = fx.Problem(space, ml_nh, dirichlet_bcs=bcs)
    sol = prob.solve(cfg_dir)
    assert bool(sol.solver_info.converged)
    assert "strain_energy_density" in sol.available_derived
    assert float(jnp.min(sol.compute_derived("strain_energy_density").quadrature_values)) >= -1e-15

    diff_fn = prob.differentiable_solve(cfg_dir)
    grads = jax.grad(lambda w: jnp.sum(diff_fn(w) ** 2))(ml_nh.default_params())
    assert float(jnp.linalg.norm(grads["w_out"])) > 0.0


def test_ml_constitutive_stress_map_and_stateful_map():
    mesh = fx.rectangle_quad(2, 2)
    space = fx.FunctionSpace(mesh, n_components=2)
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
    ]
    nbc = [
        fx.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[4.0, 1.5]),
    ]

    # 1. Direct non-symmetric stress map -> GMRES + transpose IFT AD
    p_ns = {"mu": jnp.asarray(35.0, dtype=jnp.float64), "skew": jnp.asarray(6.0, dtype=jnp.float64)}

    def nonsym_stress_fn(grad_u: jax.Array, x: jax.Array, p: Any) -> jax.Array:
        del x
        eps = 0.5 * (grad_u + grad_u.T)
        # Non-potential coupling term: trace(eps) + skew * eps[0, 1] added only to [0, 0]
        base = 2.0 * p["mu"] * eps + p["mu"] * jnp.trace(eps) * jnp.eye(2, dtype=jnp.float64)
        return base.at[0, 0].add(p["skew"] * eps[0, 1] + 5.0 * (eps[0, 0] ** 3))

    ml_stress = MLConstitutiveModel.from_stress_map(nonsym_stress_fn, p_ns, dim=2)
    assert not ml_stress.is_symmetric and not ml_stress.is_stateful

    prob_ns = fx.Problem(space, ml_stress, dirichlet_bcs=bcs, neumann_bcs=nbc)
    # Force iterative GMRES path via method="gmres" to verify non-symmetric solver + transpose AD
    cfg_gmres = fx.SolverConfig(method="gmres", rtol=1e-12, atol=1e-14)
    sol_ns = prob_ns.solve(cfg_gmres)
    assert bool(sol_ns.solver_info.converged)

    diff_ns = prob_ns.differentiable_solve(cfg_gmres)
    loss_ns = lambda p: jnp.sum(diff_ns(p) ** 2)
    g_ns = jax.grad(loss_ns)(p_ns)
    eps = 1e-6
    fd_skew = float(
        loss_ns({**p_ns, "skew": p_ns["skew"] + eps})
        - loss_ns({**p_ns, "skew": p_ns["skew"] - eps})
    ) / (2.0 * eps)
    assert abs(float(g_ns["skew"]) - fd_skew) / max(abs(fd_skew), 1e-12) < 1e-6

    # 2. Stateful / recurrent neural constitutive map (verifying post-commit sol.state invariant!)
    p_sf = {
        "E": jnp.asarray(80.0, dtype=jnp.float64),
        "decay": jnp.asarray(0.6, dtype=jnp.float64),
        "gain": jnp.asarray(12.0, dtype=jnp.float64),
    }

    def init_sf_state(n_elem: int, n_quad: int) -> dict[str, jax.Array]:
        return {"h": jnp.zeros((n_elem, n_quad, 2, 2), dtype=jnp.float64)}

    def committed_stress_pt(grad_u: jax.Array, st_new: Any, x: jax.Array, p: Any) -> jax.Array:
        del x
        eps = 0.5 * (grad_u + grad_u.T)
        return p["E"] * eps - st_new["h"]

    def update_sf_pt(grad_u: jax.Array, st_old: Any, x: jax.Array, p: Any):
        eps = 0.5 * (grad_u + grad_u.T)
        h_new = p["decay"] * st_old["h"] + p["gain"] * jnp.tanh(eps)
        st_new = {"h": h_new}
        sig = committed_stress_pt(grad_u, st_new, x, p)
        return sig, st_new

    ml_sf = MLConstitutiveModel.from_stateful_map(
        update_sf_pt,
        init_sf_state,
        p_sf,
        dim=2,
        stress_from_committed_state_fn=committed_stress_pt,
    )
    assert ml_sf.is_stateful and not ml_sf.is_symmetric

    prob_sf = fx.Problem(space, ml_sf, dirichlet_bcs=bcs, neumann_bcs=nbc)
    sols_sf = prob_sf.solve_load_steps([0.5, 1.0])
    sol1, sol2 = sols_sf[0], sols_sf[1]
    assert bool(sol1.solver_info.converged) and bool(sol2.solver_info.converged)

    # Verify sol2.compute_derived("stress") uses committed sol2.state directly (matching
    # constitutive_update(u2, sol1.state), NOT advancing sol2.state a third time!)
    u2_e = sol2.u[space.cells]
    gu2_q = jnp.einsum("eqnd,enu->equd", space.geometry.dphi_dx, u2_e)
    u2_q = jnp.einsum("qn,enu->equ", space.geometry.phi, u2_e)
    _, sig_expected, _ = ml_sf.constitutive_update(
        u2_q, gu2_q, space.geometry.x_q, sol1.state, p_sf
    )
    sig_derived = sol2.compute_derived("stress").quadrature_values
    np.testing.assert_allclose(
        np.asarray(sig_derived), np.asarray(sig_expected), rtol=1e-12, atol=1e-13
    )

    # Verify differentiable_step AD wrt stateful parameters
    step_sf = prob_sf.differentiable_step(fx.SolverConfig(method="direct"))
    st_init = prob_sf.init_state()

    def sf_rollout_loss(p: Any) -> jax.Array:
        u_a, st_a = step_sf(p, st_init, 0.5)
        u_b, _ = step_sf(p, st_a, 1.0, u_a)
        return jnp.sum(u_b * u_b)

    g_sf = jax.grad(sf_rollout_loss)(p_sf)
    fd_gain = float(
        sf_rollout_loss({**p_sf, "gain": p_sf["gain"] + eps})
        - sf_rollout_loss({**p_sf, "gain": p_sf["gain"] - eps})
    ) / (2.0 * eps)
    assert abs(float(g_sf["gain"]) - fd_gain) / max(abs(fd_gain), 1e-12) < 1e-6


def test_mock_ml_constitutive_exact_reproduction_all_models():
    mesh2 = fx.rectangle_quad(2, 2)
    sp2 = fx.FunctionSpace(mesh2, n_components=2)
    bcs2 = [
        fx.DirichletBC.from_predicate(mesh2, lambda x: x[:, 0] <= 1e-12, value=0.0),
        fx.DirichletBC.from_predicate(mesh2, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.16, -0.05]),
    ]
    E_val, nu_val = 120.0, 0.32
    cfg_dir = fx.SolverConfig(method="direct")

    # 1. MockMLConstitutiveModel.from_hyperelastic: Neo-Hookean & SVK vs Hyperelasticity
    for m_mock, m_ref in (("neo_hookean", "neo_hookean"), ("svk", "st_venant_kirchhoff")):
        ref_hy = fx.Hyperelasticity(E=E_val, nu=nu_val, dim=2, model=m_ref)
        mock_hy = MockMLConstitutiveModel.from_hyperelastic(E=E_val, nu=nu_val, dim=2, model=m_mock)

        prob_ref = fx.Problem(sp2, ref_hy, dirichlet_bcs=bcs2)
        prob_mock = fx.Problem(sp2, mock_hy, dirichlet_bcs=bcs2)
        sol_ref = prob_ref.solve(cfg_dir)
        sol_mock = prob_mock.solve(cfg_dir)

        assert float(jnp.max(jnp.abs(sol_mock.u_flat - sol_ref.u_flat))) <= 1e-10
        np.testing.assert_allclose(
            np.asarray(sol_mock.compute_derived("first_piola_kirchhoff_stress").quadrature_values),
            np.asarray(sol_ref.compute_derived("first_piola_kirchhoff_stress").quadrature_values),
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            np.asarray(sol_mock.compute_derived("cauchy_stress").quadrature_values),
            np.asarray(sol_ref.compute_derived("cauchy_stress").quadrature_values),
            rtol=1e-11,
            atol=1e-11,
        )

        # Differentiable solve sensitivity agreement via learned theta = {log_mu, log_lam}:
        # E * dL/dE == mu * dL/d(mu) + lam * dL/d(lam) == dL/d(log_mu) + dL/d(log_lam)
        p_en = {"E": jnp.asarray(E_val, dtype=jnp.float64), "nu": jnp.asarray(nu_val, dtype=jnp.float64)}
        g_ref = jax.grad(lambda p: jnp.sum(prob_ref.differentiable_solve(cfg_dir)(p) ** 2))(p_en)
        g_theta = jax.grad(lambda th: jnp.sum(prob_mock.differentiable_solve(cfg_dir)(th) ** 2))(
            mock_hy.default_params()
        )
        np.testing.assert_allclose(
            float(g_theta["log_mu"] + g_theta["log_lam"]),
            float(E_val * g_ref["E"]),
            rtol=1e-9,
            atol=1e-10,
        )

    # 2. MockMLConstitutiveModel.from_linear_elastic: plane_strain, plane_stress, and 3d
    for form in ("plane_strain", "plane_stress"):
        ref_le = fx.LinearElasticity(E=E_val, nu=nu_val, dim=2, formulation=form)
        mock_le = MockMLConstitutiveModel.from_linear_elastic(
            E=E_val, nu=nu_val, dim=2, formulation=form
        )
        # Verify constitutive 4th-order tangent matches analytical LinearElasticity.material_tangent
        c_ana = ref_le.material_tangent(sp2.geometry.x_q[:1, :1], None)
        c_ml = mock_le.evaluate_tangent(
            jnp.zeros((1, 1, 2, 2), dtype=jnp.float64), sp2.geometry.x_q[:1, :1]
        )[0, 0]
        np.testing.assert_allclose(np.asarray(c_ml), np.asarray(c_ana), rtol=1e-12, atol=1e-12)

        sol_le_ref = fx.Problem(sp2, ref_le, dirichlet_bcs=bcs2).solve(cfg_dir)
        sol_le_mock = fx.Problem(sp2, mock_le, dirichlet_bcs=bcs2).solve(cfg_dir)

        assert float(jnp.max(jnp.abs(sol_le_mock.u_flat - sol_le_ref.u_flat))) <= 1e-10
        np.testing.assert_allclose(
            np.asarray(sol_le_mock.compute_derived("stress").quadrature_values),
            np.asarray(sol_le_ref.compute_derived("stress").quadrature_values),
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            np.asarray(sol_le_mock.compute_derived("von_mises").quadrature_values),
            np.asarray(sol_le_ref.compute_derived("von_mises").quadrature_values),
            rtol=1e-11,
            atol=1e-11,
        )

    mesh3 = fx.box_hex(1, 1, 1)
    sp3 = fx.FunctionSpace(mesh3, n_components=3)
    bcs3 = [
        fx.DirichletBC.from_predicate(mesh3, lambda x: x[:, 0] <= 1e-12, value=0.0),
        fx.DirichletBC.from_predicate(mesh3, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.04, 0.01, -0.01]),
    ]
    sol_3d_ref = fx.Problem(sp3, fx.LinearElasticity(E_val, nu_val, dim=3), dirichlet_bcs=bcs3).solve(cfg_dir)
    sol_3d_mock = fx.Problem(
        sp3,
        MockMLConstitutiveModel.from_linear_elastic(E_val, nu_val, dim=3, formulation="3d"),
        dirichlet_bcs=bcs3,
    ).solve(cfg_dir)
    assert float(jnp.max(jnp.abs(sol_3d_mock.u_flat - sol_3d_ref.u_flat))) <= 1e-10

    # 3. MockMLConstitutiveModel.from_physics_model: stateful OrthotropicPlasticity
    plast = fx.OrthotropicPlasticity.isotropic(E=100.0, nu=0.3, sigma_y0=1.5, H_iso=6.0, dim=2)
    mock_plast = MockMLConstitutiveModel.from_physics_model(plast)
    assert mock_plast.is_stateful and mock_plast.is_symmetric

    bcs_p = [
        fx.DirichletBC.from_predicate(mesh2, lambda x: x[:, 0] <= 1e-12, value=0.0, component=0),
        fx.DirichletBC.from_predicate(mesh2, lambda x: x[:, 1] <= 1e-12, value=0.0, component=1),
    ]
    nbc_p = [
        fx.NeumannBC.on_boundary(mesh2, lambda x: x[:, 0] >= 1.0 - 1e-12, value=2.5, component=0),
    ]
    prob_p_ref = fx.Problem(sp2, plast, dirichlet_bcs=bcs_p, neumann_bcs=nbc_p)
    prob_p_mock = fx.Problem(sp2, mock_plast, dirichlet_bcs=bcs_p, neumann_bcs=nbc_p)

    steps_ref = prob_p_ref.solve_load_steps([0.6, 1.0], solver=cfg_dir)
    steps_mock = prob_p_mock.solve_load_steps([0.6, 1.0], solver=cfg_dir)
    assert float(jnp.max(jnp.abs(steps_mock[-1].u_flat - steps_ref[-1].u_flat))) <= 1e-10
    np.testing.assert_allclose(
        np.asarray(steps_mock[-1].compute_derived("stress").quadrature_values),
        np.asarray(steps_ref[-1].compute_derived("stress").quadrature_values),
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(steps_mock[-1].compute_derived("equivalent_plastic_strain").quadrature_values),
        np.asarray(steps_ref[-1].compute_derived("equivalent_plastic_strain").quadrature_values),
        rtol=1e-11,
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# 4. SolverInitializer, MLSolverInitializer, & MockMLSolverInitializer
# ---------------------------------------------------------------------------


def test_ml_solver_initializer_admissibility_and_train_step_objectives():
    mesh = fx.rectangle_quad(3, 3)
    space = fx.FunctionSpace(mesh, n_components=2)
    phys = fx.Hyperelasticity(E=80.0, nu=0.3, dim=2, model="neo_hookean")
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=[0.0, 0.0]),
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.12, 0.0]),
    ]
    nbc = [
        fx.NeumannBC.on_boundary(mesh, lambda x: x[:, 1] >= 1.0 - 1e-12, value=[0.0, -3.0]),
    ]
    prob = fx.Problem(space, phys, dirichlet_bcs=bcs, neumann_bcs=nbc)
    sol_ref = prob.solve()

    # Verify PeriodicBC / ConstraintSystem projection admissibility as well
    pbc = fx.PeriodicBC.from_matching_boundaries(
        mesh,
        master_predicate=lambda x: x[:, 1] <= 1e-12,
        slave_predicate=lambda x: x[:, 1] >= 1.0 - 1e-12,
        shift=[0.0, 1.0],
        offset=0.0,
    )
    prob_per = fx.Problem(space, phys, dirichlet_bcs=bcs, constraints=[pbc])
    mlp_init = MLSolverInitializer.mlp(space, hidden_dims=(16, 16), seed=11)
    assert isinstance(mlp_init, SolverInitializer)

    u0_per = mlp_init.predict_u0(prob_per)
    cs = prob_per.constraint_system
    assert cs is not None
    np.testing.assert_allclose(
        np.asarray(u0_per),
        np.asarray(cs.prolongate(cs.reduce_initial_guess(u0_per))),
        atol=1e-14,
    )

    # Verify exact AD gradients of train_step against central FD across all 3 objectives
    w0 = mlp_init.default_params()
    eps = 1e-6
    pert_b = jnp.array([1.0, 0.0], dtype=jnp.float64)

    for obj, lr_val in (("supervised", 2e-2), ("energy", 2e-3), ("residual", 1e-4)):
        kw = {"u_ref": sol_ref.u_flat} if obj == "supervised" else {}
        _, loss0, grads0 = mlp_init.train_step(
            w0, prob, lr=lr_val, objective=obj, return_grads=True, **kw
        )
        w_plus = {**w0, "b_out": w0["b_out"] + eps * pert_b}
        w_minus = {**w0, "b_out": w0["b_out"] - eps * pert_b}
        fd_b0 = float(
            mlp_init.compute_loss(w_plus, prob, objective=obj, **kw)
            - mlp_init.compute_loss(w_minus, prob, objective=obj, **kw)
        ) / (2.0 * eps)
        ad_b0 = float(grads0["b_out"][0])
        assert abs(ad_b0 - fd_b0) / max(abs(fd_b0), 1e-12) < 1e-6

        # Multi-step training strictly decreases the objective
        step_jit = jax.jit(
            lambda w_in, _o=obj, _lr=lr_val, _kw=kw: mlp_init.train_step(
                w_in, prob, lr=_lr, objective=_o, **_kw
            )
        )
        w_cur = w0
        for _ in range(6):
            w_cur, _ = step_jit(w_cur)
        loss_after = float(mlp_init.compute_loss(w_cur, prob, objective=obj, **kw))
        assert np.isfinite(loss_after) and loss_after < float(loss0)


def test_mock_ml_solver_initializers_exact_match_and_newton_speedup():
    # Finite-strain Neo-Hookean block under combined ~22% tensile + shear traction
    mesh = fx.rectangle_quad(4, 3)
    space = fx.FunctionSpace(mesh, n_components=2)
    E_val, nu_val = 200.0, 0.3
    phys_nl = fx.Hyperelasticity(E=E_val, nu=nu_val, dim=2, model="neo_hookean")
    lin_phys = fx.LinearElasticity(E=E_val, nu=nu_val, dim=2, formulation="plane_strain")

    tx, ty = 45.0, 15.0
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=[0.0, 0.0]),
    ]
    nbc = [
        fx.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[tx, ty]),
    ]
    # Use consistent absolute residual stopping tolerance so better initial guesses
    # (which already lower ||R(u0)|| by >10x) are evaluated at the identical residual threshold.
    cfg = fx.SolverConfig(
        method="direct",
        nonlinear_rtol=1e-15,
        nonlinear_atol=1e-10,
        nonlinear_max_iter=25,
    )

    prob_zero = fx.Problem(space, phys_nl, dirichlet_bcs=bcs, neumann_bcs=nbc)
    sol_zero = prob_zero.solve(cfg)
    assert bool(sol_zero.solver_info.converged)
    iters_zero = int(sol_zero.solver_info.iterations)
    assert iters_zero >= 5

    # 1. MockMLSolverInitializer.from_linear_surrogate
    surr_init = MockMLSolverInitializer.from_linear_surrogate(lin_phys)
    sol_lin_direct = fx.Problem(space, lin_phys, dirichlet_bcs=bcs, neumann_bcs=nbc).solve()
    u0_surr = surr_init.predict_u0(prob_zero)
    assert float(jnp.max(jnp.abs(u0_surr - sol_lin_direct.u_flat))) <= 1e-10

    prob_surr = fx.Problem(
        space, phys_nl, dirichlet_bcs=bcs, neumann_bcs=nbc, initializer=surr_init
    )
    sol_surr = prob_surr.solve(cfg)
    assert bool(sol_surr.solver_info.converged)
    assert float(jnp.max(jnp.abs(sol_surr.u_flat - sol_zero.u_flat))) <= 1e-9
    assert int(sol_surr.solver_info.iterations) < iters_zero

    # 2. MockMLSolverInitializer.from_analytical (plane-strain axial + shear analytical field)
    mu = E_val / (2.0 * (1.0 + nu_val))
    E_ps = E_val / (1.0 - nu_val * nu_val)
    nu_ps = nu_val / (1.0 - nu_val)

    def analytical_tension_shear_guess(x: jax.Array, load_scale: jax.Array, theta: Any) -> jax.Array:
        s = theta["amp"] * load_scale
        eps_xx = (tx * s) / E_ps
        eps_yy = -nu_ps * eps_xx
        gam_xy = (ty * s) / mu
        u_x = eps_xx * x[:, 0]
        u_y = gam_xy * x[:, 0] + eps_yy * (x[:, 1] - 0.5) * x[:, 0]
        return jnp.stack([u_x, u_y], axis=-1)

    ana_params = {"amp": jnp.asarray(1.0, dtype=jnp.float64)}
    ana_init = MockMLSolverInitializer.from_analytical(
        analytical_tension_shear_guess, default_init_params=ana_params
    )

    verts_jax = jnp.asarray(mesh.vertices, dtype=jnp.float64)
    expected_ana = SolverInitializer.project_admissible(
        prob_zero, analytical_tension_shear_guess(verts_jax, jnp.asarray(1.0), ana_params).ravel()
    )
    u0_ana = ana_init.predict_u0(prob_zero)
    assert float(jnp.max(jnp.abs(u0_ana - expected_ana))) <= 1e-10

    sol_ana = prob_zero.solve(cfg, initializer=ana_init)
    assert bool(sol_ana.solver_info.converged)
    assert float(jnp.max(jnp.abs(sol_ana.u_flat - sol_zero.u_flat))) <= 1e-9
    assert int(sol_ana.solver_info.iterations) < iters_zero


# ---------------------------------------------------------------------------
# 5. Stage 3 Regressions: space=None Slicing, RegionPhysics, Layouts, & Auxetic nu
# ---------------------------------------------------------------------------


def test_stage3_heterogeneous_slicing_region_and_auxetic_regressions():
    mesh = fx.unit_square_quad(2, 2)  # E = 4, V = 9
    space = fx.FunctionSpace(mesh, n_components=2)
    cfg_dir = fx.SolverConfig(method="direct")
    bc_left = fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 0.0), 0.0)
    nbc_right = fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 0], 1.0), [8.0, 45.0])

    # (a) HeterogeneousPhysics(SunChenCompositePlasticity(...), {"E_x": cell_E_x}) with space=None
    cell_E_x = jnp.linspace(8.0e4, 1.4e5, mesh.n_cells, dtype=jnp.float64)
    het_sc_no_space = HeterogeneousPhysics(
        fx.SunChenCompositePlasticity(
            E_x=1.0e5, E_y=1.0e4, nu_xy=0.3, G_xy=4.0e3, sigma_y0=30.0, H_iso=2000.0, dim=2
        ),
        {"E_x": cell_E_x},  # space=None
    )
    sol_sc = fx.Problem(
        space, het_sc_no_space, dirichlet_bcs=[bc_left], neumann_bcs=[nbc_right]
    ).solve(cfg_dir)
    assert bool(sol_sc.solver_info.converged)
    np.testing.assert_allclose(
        np.asarray(sol_sc.compute_derived("material_E_x").cell_values),
        np.asarray(cell_E_x),
        rtol=1e-12,
    )

    # (b) RegionPhysics wrapping HeterogeneousPhysics(..., {"E": nodal_E}, space=sp)
    m_reg = fx.Mesh(
        vertices=mesh.vertices,
        cells=mesh.cells,
        cell_type=mesh.cell_type,
        cell_tags=np.array([1, 1, 2, 2], dtype=np.int32),
        region_names={"graded": 1, "uniform": 2},
    )
    sp_reg = fx.FunctionSpace(m_reg, n_components=2)
    nodal_E = jnp.linspace(50.0, 200.0, m_reg.n_vertices, dtype=jnp.float64)
    h_sub = HeterogeneousPhysics(
        fx.LinearElasticity(E=100.0, nu=0.3, dim=2),
        {"E": nodal_E, "nu": 0.3},
        space=sp_reg,
    )
    rphys = fx.RegionPhysics(
        m_reg,
        {
            "graded": h_sub,
            "uniform": fx.LinearElasticity(E=150.0, nu=0.3, dim=2),
        },
    )
    bc_r = fx.DirichletBC.from_predicate(m_reg, lambda x: np.isclose(x[:, 0], 0.0), 0.0)
    nbc_r = fx.NeumannBC.on_boundary(m_reg, lambda x: np.isclose(x[:, 0], 1.0), [5.0, 0.0])
    sol_reg = fx.Problem(sp_reg, rphys, dirichlet_bcs=[bc_r], neumann_bcs=[nbc_r]).solve(cfg_dir)
    assert bool(sol_reg.solver_info.converged)

    expected_E_full = np.asarray(evaluate_spatial_field(sp_reg, nodal_E, layout="nodal"))
    fo_reg_sub = sol_reg.compute_derived("material_E", region="graded")
    np.testing.assert_allclose(
        np.asarray(fo_reg_sub.quadrature_values), expected_E_full[:2], rtol=1e-13
    )
    fo_reg_all = sol_reg.compute_derived("material_E", fill_value=-1.0)
    np.testing.assert_allclose(
        np.asarray(fo_reg_all.quadrature_values[:2]), expected_E_full[:2], rtol=1e-13
    )

    # (c) evaluate_spatial_field(..., layout="cell" | "quad" | "nodal") inside nonlinear HeterogeneousPhysics
    base_nh = fx.Hyperelasticity(E=100.0, nu=0.3, dim=2, model="neo_hookean")
    nbc_nl = fx.NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 0], 1.0), [12.0, -4.0])

    p_cell = jnp.linspace(80.0, 140.0, space.n_elements, dtype=jnp.float64)
    het_cell = HeterogeneousPhysics(
        base_nh,
        lambda x_q, e_c: {"E": evaluate_spatial_field(space, e_c, layout="cell"), "nu": 0.3},
        space=space,
        default_params=p_cell,
    )
    prob_cell = fx.Problem(space, het_cell, dirichlet_bcs=[bc_left], neumann_bcs=[nbc_nl])
    sol_cell = prob_cell.solve(cfg_dir)
    assert bool(sol_cell.solver_info.converged)

    p_quad = jnp.broadcast_to(p_cell[:, None], space.geometry.JxW.shape)
    het_quad = HeterogeneousPhysics(
        base_nh,
        lambda x_q, e_q: {"E": evaluate_spatial_field(space, e_q, layout="quad"), "nu": 0.3},
        space=space,
        default_params=p_quad,
    )
    sol_quad = fx.Problem(space, het_quad, dirichlet_bcs=[bc_left], neumann_bcs=[nbc_nl]).solve(cfg_dir)
    np.testing.assert_allclose(
        np.asarray(sol_quad.u_flat), np.asarray(sol_cell.u_flat), rtol=1e-12, atol=1e-12
    )

    # Also verify nodal callable inside nonlinear vmap(jacfwd) has zero O(E^2) intermediates
    # Use E = 6 (distinct from Q = 4 and 4-neighbor binary-search window) so (E, E) = (6, 6) is unique.
    mesh6 = fx.rectangle_quad(3, 2)  # E = 6, V = 12, Q = 4
    space6 = fx.FunctionSpace(mesh6, n_components=2)
    nodal_E6 = jnp.linspace(50.0, 200.0, space6.n_nodes, dtype=jnp.float64)
    het_nodal_nl = HeterogeneousPhysics(
        base_nh,
        lambda x_q, e_n: {"E": evaluate_spatial_field(space6, e_n, layout="nodal"), "nu": 0.3},
        space=space6,
        default_params=nodal_E6,
    )
    jaxpr_stiff = jax.make_jaxpr(
        lambda u_in, p_in: fx.fem.assemble_element_stiffness(space6, het_nodal_nl, u_in, p_in)
    )(space6.zeros(), nodal_E6)
    n_e6 = space6.n_elements
    for eqn in jaxpr_stiff.jaxpr.eqns:
        for v in eqn.outvars:
            sh = getattr(v.aval, "shape", ())
            assert sh[:2] != (n_e6, n_e6), f"Found O(E^2) intermediate tensor shape {sh} in stiffness jaxpr!"

    # (d) Auxetic nu = -0.2 plane-strain MockMLConstitutiveModel.from_linear_elastic von_mises
    ref_aux = fx.LinearElasticity(E=120.0, nu=-0.2, dim=2, formulation="plane_strain")
    mock_aux = MockMLConstitutiveModel.from_linear_elastic(
        E=120.0, nu=-0.2, dim=2, formulation="plane_strain"
    )
    bcs_aux = [
        bc_left,
        fx.DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), [0.05, -0.02]),
    ]
    sol_aux_ref = fx.Problem(space, ref_aux, dirichlet_bcs=bcs_aux).solve(cfg_dir)
    sol_aux_mock = fx.Problem(space, mock_aux, dirichlet_bcs=bcs_aux).solve(cfg_dir)
    np.testing.assert_allclose(
        np.asarray(sol_aux_mock.u_flat), np.asarray(sol_aux_ref.u_flat), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(sol_aux_mock.compute_derived("von_mises").quadrature_values),
        np.asarray(sol_aux_ref.compute_derived("von_mises").quadrature_values),
        rtol=1e-12,
        atol=1e-12,
    )

    # (e) Cold-start differentiable_step / differentiable_solve without any prior eager solve()
    # 1. space=None + default_params != None mixed static/callable property_map
    sc_base = fx.SunChenCompositePlasticity(
        E_x=1.0e5, E_y=1.0e4, nu_xy=0.3, G_xy=4.0e3, sigma_y0=30.0, H_iso=2000.0, dim=2
    )
    sy0_val = jnp.asarray(30.0, dtype=jnp.float64)
    h_mixed = HeterogeneousPhysics(
        sc_base,
        {
            "E_x": cell_E_x,
            "sigma_y0": lambda x_q, sy_scale: sy_scale * (1.0 + 0.1 * x_q[..., 0]),
        },
        default_params=sy0_val,  # space=None, default_params != None
    )
    prob_mixed = fx.Problem(space, h_mixed, dirichlet_bcs=[bc_left], neumann_bcs=[nbc_right])
    dstep_mixed = prob_mixed.differentiable_step(cfg_dir)
    st_mixed0 = prob_mixed.init_state()
    loss_mixed = lambda sy: jnp.sum(dstep_mixed(sy, st_mixed0, 1.0, None)[0] ** 2)
    g_sy = float(jax.grad(loss_mixed)(sy0_val))
    eps_fd = 1e-5
    fd_sy = float(loss_mixed(sy0_val + eps_fd) - loss_mixed(sy0_val - eps_fd)) / (2.0 * eps_fd)
    assert np.isfinite(g_sy) and abs(g_sy - fd_sy) / max(abs(fd_sy), 1e-12) < 1e-7

    # 2. Fresh FunctionSpace (unpopulated _het_anchor_index) entering differentiable_solve cold
    sp_cold = fx.FunctionSpace(mesh, n_components=2)
    assert not hasattr(sp_cold, "_het_anchor_index")
    het_cold = HeterogeneousPhysics(
        base_nh,
        lambda x_q, e_n: {"E": evaluate_spatial_field(sp_cold, e_n, layout="nodal"), "nu": 0.3},
        default_params=nodal_E,  # space=None so _get_space_anchor_index runs cold inside jax.grad!
    )
    prob_cold = fx.Problem(sp_cold, het_cold, dirichlet_bcs=[bc_left], neumann_bcs=[nbc_nl])
    dsolve_cold = prob_cold.differentiable_solve(cfg_dir)
    g_cold = np.asarray(jax.grad(lambda e_n: jnp.sum(dsolve_cold(e_n) ** 2))(nodal_E))
    assert np.all(np.isfinite(g_cold)) and float(np.linalg.norm(g_cold)) > 0.0
