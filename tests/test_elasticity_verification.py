"""Analytical physics verification for LinearElasticity and Hyperelasticity.

Covers:
- Patch tests (1D bar w/ Dirichlet+traction; 2D plane stress & plane strain on
  tri, quad, and distorted quad meshes; 3D tet & hex; 2D & 3D orthotropic).
- Mesh-refinement convergence studies (>= 3 levels) for P1/Q1 and P2/Q2 on
  smooth manufactured solutions for primary u (L2, H1) and derived strain/stress (L2).
- Physical consistency checks (strain/stress symmetry, constitutive law,
  non-negative strain energy density, von Mises uniaxial/plane-strain/3D formulas,
  lumped_l2 and consistent_l2 nodal projections).
- Nonlinear Hyperelasticity (Neo-Hookean & St. Venant-Kirchhoff): homogeneous
  deformation verification, Cauchy stress symmetry, zero-displacement tangent
  linearization match vs LinearElasticity, and AD (jax.grad & jax.jacfwd vs FD).
- LinearElasticity AD (jax.grad & jax.jacfwd w.r.t. E, nu vs central FD).
"""

from __future__ import annotations

import math
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import fe_jax as fj


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _distorted_quad_mesh(nx: int = 4, ny: int = 4, amp: float = 0.18) -> fj.Mesh:
    """Create a 2D quad mesh with smoothly distorted interior vertices (det J > 0)."""
    base = fj.rectangle_quad(nx, ny)
    verts = base.vertices.copy()
    x = verts[:, 0]
    y = verts[:, 1]
    hx = 1.0 / nx
    hy = 1.0 / ny
    interior = (x > 1e-12) & (x < 1.0 - 1e-12) & (y > 1e-12) & (y < 1.0 - 1e-12)
    verts[interior, 0] += amp * hx * np.sin(2.0 * np.pi * x[interior]) * np.sin(np.pi * y[interior])
    verts[interior, 1] += amp * hy * np.sin(np.pi * x[interior]) * np.cos(2.0 * np.pi * y[interior])
    return fj.Mesh(vertices=verts, cells=base.cells, cell_type=base.cell_type, degree=base.degree)


def _convergence_rates(hs: list[float], errs: list[float]) -> list[float]:
    return [
        math.log(errs[i] / errs[i + 1]) / math.log(hs[i] / hs[i + 1])
        for i in range(len(hs) - 1)
    ]


def _lame_effective(E: float, nu: float, formulation: str) -> tuple[float, float]:
    mu = E / (2.0 * (1.0 + nu))
    if formulation == "plane_stress":
        lam = E * nu / (1.0 - nu * nu)
    else:
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return lam, mu


def _manufactured_2d_elasticity(E: float, nu: float, formulation: str):
    """Smooth manufactured 2D displacement field vanishing on boundary of [0, 1]^2."""
    lam, mu = _lame_effective(E, nu, formulation)
    pi = math.pi

    def u_exact(x: np.ndarray) -> np.ndarray:
        x0, x1 = x[:, 0], x[:, 1]
        ux = np.sin(pi * x0) * np.sin(pi * x1)
        uy = 0.5 * np.sin(pi * x0) * np.sin(2.0 * pi * x1)
        return np.stack([ux, uy], axis=-1)

    def grad_u_exact(x: np.ndarray) -> np.ndarray:
        x0, x1 = x[:, 0], x[:, 1]
        dux_dx = pi * np.cos(pi * x0) * np.sin(pi * x1)
        dux_dy = pi * np.sin(pi * x0) * np.cos(pi * x1)
        duy_dx = 0.5 * pi * np.cos(pi * x0) * np.sin(2.0 * pi * x1)
        duy_dy = pi * np.sin(pi * x0) * np.cos(2.0 * pi * x1)
        g = np.empty((x.shape[0], 2, 2), dtype=np.float64)
        g[:, 0, 0] = dux_dx
        g[:, 0, 1] = dux_dy
        g[:, 1, 0] = duy_dx
        g[:, 1, 1] = duy_dy
        return g

    def strain_exact(x: np.ndarray) -> np.ndarray:
        g = grad_u_exact(x)
        return 0.5 * (g + np.swapaxes(g, -1, -2))

    def stress_exact(x: np.ndarray) -> np.ndarray:
        eps = strain_exact(x)
        tr = eps[:, 0, 0] + eps[:, 1, 1]
        sig = 2.0 * mu * eps
        sig[:, 0, 0] += lam * tr
        sig[:, 1, 1] += lam * tr
        return sig

    def body_force(x: np.ndarray) -> np.ndarray:
        x0, x1 = x[:, 0], x[:, 1]
        dux_dxx = -(pi**2) * np.sin(pi * x0) * np.sin(pi * x1)
        dux_dyy = -(pi**2) * np.sin(pi * x0) * np.sin(pi * x1)
        dux_dxy = (pi**2) * np.cos(pi * x0) * np.cos(pi * x1)

        duy_dxx = -0.5 * (pi**2) * np.sin(pi * x0) * np.sin(2.0 * pi * x1)
        duy_dyy = -2.0 * (pi**2) * np.sin(pi * x0) * np.sin(2.0 * pi * x1)
        duy_dxy = (pi**2) * np.cos(pi * x0) * np.cos(2.0 * pi * x1)

        bx = -((lam + 2.0 * mu) * dux_dxx + (lam + mu) * duy_dxy + mu * dux_dyy)
        by = -((lam + 2.0 * mu) * duy_dyy + (lam + mu) * dux_dxy + mu * duy_dxx)
        return np.stack([bx, by], axis=-1)

    return u_exact, grad_u_exact, strain_exact, stress_exact, body_force


# ---------------------------------------------------------------------------
# 1. Patch Tests (exact linear solutions, rel error < 1e-10)
# ---------------------------------------------------------------------------

def test_patch_1d_bar_dirichlet_and_traction():
    """1D elastic bar with fixed left end and axial traction at right end."""
    E = 210.0
    L = 2.5
    traction = 42.0
    mesh = fj.unit_interval(12, x0=0.0, x1=L, degree=1)
    space = fj.FunctionSpace(mesh, n_components=1)
    physics = fj.LinearElasticity(E=E, nu=0.0, dim=1)

    bc_left = fj.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0)
    bc_right = fj.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] >= L - 1e-12, value=traction)

    prob = fj.Problem(space, physics, dirichlet_bcs=[bc_left], neumann_bcs=[bc_right])
    sol = prob.solve(fj.SolverConfig(method="direct"))

    u_exact = lambda x: (traction / E) * x[:, 0]
    eps_exact = lambda x: np.full((x.shape[0], 1, 1), traction / E)
    sig_exact = lambda x: np.full((x.shape[0], 1, 1), traction)

    u_norm = math.sqrt((traction / E) ** 2 * (L**3) / 3.0)
    assert sol.l2_error(u_exact) / u_norm < 1e-12

    strain = sol.compute_derived("strain")
    stress = sol.compute_derived("stress")
    assert strain.l2_error(eps_exact) / strain.l2_norm() < 1e-12
    assert stress.l2_error(sig_exact) / stress.l2_norm() < 1e-12


@pytest.mark.parametrize("formulation", ["plane_stress", "plane_strain"])
@pytest.mark.parametrize("mesh_kind", ["tri", "quad", "distorted_quad"])
def test_patch_2d_isotropic(formulation: str, mesh_kind: str):
    """2D linear elasticity patch tests on tri, quad, and distorted quad meshes."""
    E, nu = 100.0, 0.3
    if mesh_kind == "tri":
        mesh = fj.rectangle_tri(4, 4)
    elif mesh_kind == "quad":
        mesh = fj.rectangle_quad(4, 4)
    else:
        mesh = _distorted_quad_mesh(4, 4)

    space = fj.FunctionSpace(mesh, n_components=2)
    physics = fj.LinearElasticity(E=E, nu=nu, dim=2, formulation=formulation)

    # General affine displacement field u = A x + b with normal + shear strain
    A = np.array([[0.012, -0.007], [0.015, 0.009]], dtype=np.float64)
    b = np.array([0.002, -0.003], dtype=np.float64)
    u_fn = lambda x: x @ A.T + b

    bc = fj.DirichletBC.on_boundary(mesh, u_fn)
    prob = fj.Problem(space, physics, dirichlet_bcs=[bc])
    sol = prob.solve(fj.SolverConfig(rtol=1e-13, atol=1e-14))

    eps_const = 0.5 * (A + A.T)
    C = np.asarray(physics.material_tangent(space.geometry.x_q, None))
    sig_const = np.einsum("ijkl,kl->ij", C, eps_const)

    u_ref_norm = float(np.linalg.norm(u_fn(mesh.vertices)))
    assert float(np.linalg.norm(np.asarray(sol.u) - u_fn(mesh.vertices))) / u_ref_norm < 1e-11
    assert sol.l2_error(u_fn) / (u_ref_norm + 1e-15) < 1e-11

    strain = sol.compute_derived("strain")
    stress = sol.compute_derived("stress")
    assert strain.l2_error(lambda x: np.broadcast_to(eps_const, (x.shape[0], 2, 2))) / strain.l2_norm() < 1e-11
    assert stress.l2_error(lambda x: np.broadcast_to(sig_const, (x.shape[0], 2, 2))) / stress.l2_norm() < 1e-11


@pytest.mark.parametrize("mesh_kind", ["tet", "hex"])
def test_patch_3d_isotropic(mesh_kind: str):
    """3D linear elasticity patch tests on tetrahedral and hexahedral meshes."""
    E, nu = 150.0, 0.28
    mesh = fj.box_tet(3, 3, 3) if mesh_kind == "tet" else fj.box_hex(3, 3, 3)
    space = fj.FunctionSpace(mesh, n_components=3)
    physics = fj.LinearElasticity(E=E, nu=nu, dim=3)

    A = np.array(
        [[0.010, 0.004, -0.003], [-0.002, 0.014, 0.006], [0.005, -0.004, 0.008]],
        dtype=np.float64,
    )
    b = np.array([0.001, -0.002, 0.003], dtype=np.float64)
    u_fn = lambda x: x @ A.T + b

    bc = fj.DirichletBC.on_boundary(mesh, u_fn)
    prob = fj.Problem(space, physics, dirichlet_bcs=[bc])
    sol = prob.solve(fj.SolverConfig(rtol=1e-13, atol=1e-14))

    eps_const = 0.5 * (A + A.T)
    C = np.asarray(physics.material_tangent(space.geometry.x_q, None))
    sig_const = np.einsum("ijkl,kl->ij", C, eps_const)

    u_ref = u_fn(mesh.vertices)
    assert float(np.linalg.norm(np.asarray(sol.u) - u_ref)) / float(np.linalg.norm(u_ref)) < 1e-11

    strain = sol.compute_derived("strain")
    stress = sol.compute_derived("stress")
    assert strain.l2_error(lambda x: np.broadcast_to(eps_const, (x.shape[0], 3, 3))) / strain.l2_norm() < 1e-11
    assert stress.l2_error(lambda x: np.broadcast_to(sig_const, (x.shape[0], 3, 3))) / stress.l2_norm() < 1e-11


def test_patch_2d_and_3d_orthotropic():
    """Patch tests for 2D plane-stress orthotropic and 3D 9-parameter orthotropic elasticity."""
    # 2D orthotropic on distorted quad
    mesh2 = _distorted_quad_mesh(4, 4)
    space2 = fj.FunctionSpace(mesh2, n_components=2)
    phys2 = fj.LinearElasticity.orthotropic(
        dim=2, E_x=180.0, E_y=20.0, nu_xy=0.25, G_xy=12.0
    )
    A2 = np.array([[0.01, 0.006], [-0.004, 0.02]], dtype=np.float64)
    u_fn2 = lambda x: x @ A2.T
    sol2 = fj.Problem(space2, phys2, dirichlet_bcs=[fj.DirichletBC.on_boundary(mesh2, u_fn2)]).solve(
        fj.SolverConfig(rtol=1e-13, atol=1e-14)
    )
    eps2 = 0.5 * (A2 + A2.T)
    # Independent analytical 2D plane-stress orthotropic constitutive law
    Ex, Ey, nxy, Gxy = 180.0, 20.0, 0.25, 12.0
    nyx = nxy * Ey / Ex
    denom = 1.0 - nxy * nyx
    sig2_exact = np.array(
        [
            [(Ex / denom) * eps2[0, 0] + (nxy * Ey / denom) * eps2[1, 1], 2.0 * Gxy * eps2[0, 1]],
            [2.0 * Gxy * eps2[0, 1], (nxy * Ey / denom) * eps2[0, 0] + (Ey / denom) * eps2[1, 1]],
        ],
        dtype=np.float64,
    )
    assert sol2.l2_error(u_fn2) / float(np.linalg.norm(u_fn2(mesh2.vertices))) < 1e-11
    s2 = sol2.compute_derived("stress")
    e2 = sol2.compute_derived("strain")
    assert e2.l2_error(lambda x: np.broadcast_to(eps2, (x.shape[0], 2, 2))) / e2.l2_norm() < 1e-11
    assert s2.l2_error(lambda x: np.broadcast_to(sig2_exact, (x.shape[0], 2, 2))) / s2.l2_norm() < 1e-11

    # 3D orthotropic on hex mesh
    mesh3 = fj.box_hex(3, 3, 3)
    space3 = fj.FunctionSpace(mesh3, n_components=3)
    phys3 = fj.LinearElasticity.orthotropic(
        dim=3,
        E_x=160.0,
        E_y=40.0,
        E_z=25.0,
        nu_xy=0.25,
        nu_yz=0.30,
        nu_xz=0.20,
        G_xy=15.0,
        G_yz=10.0,
        G_xz=12.0,
    )
    A3 = np.array(
        [[0.011, 0.005, -0.002], [0.003, 0.017, 0.004], [-0.001, 0.002, 0.009]],
        dtype=np.float64,
    )
    u_fn3 = lambda x: x @ A3.T
    sol3 = fj.Problem(space3, phys3, dirichlet_bcs=[fj.DirichletBC.on_boundary(mesh3, u_fn3)]).solve(
        fj.SolverConfig(rtol=1e-13, atol=1e-14)
    )
    eps3 = 0.5 * (A3 + A3.T)
    S_norm = np.array(
        [
            [1.0 / 160.0, -0.25 / 160.0, -0.20 / 160.0],
            [-0.25 / 160.0, 1.0 / 40.0, -0.30 / 40.0],
            [-0.20 / 160.0, -0.30 / 40.0, 1.0 / 25.0],
        ],
        dtype=np.float64,
    )
    sig_diag = np.linalg.solve(S_norm, np.diag(eps3))
    sig3_exact = np.array(
        [
            [sig_diag[0], 2.0 * 15.0 * eps3[0, 1], 2.0 * 12.0 * eps3[0, 2]],
            [2.0 * 15.0 * eps3[0, 1], sig_diag[1], 2.0 * 10.0 * eps3[1, 2]],
            [2.0 * 12.0 * eps3[0, 2], 2.0 * 10.0 * eps3[1, 2], sig_diag[2]],
        ],
        dtype=np.float64,
    )
    assert sol3.l2_error(u_fn3) / float(np.linalg.norm(u_fn3(mesh3.vertices))) < 1e-11
    s3 = sol3.compute_derived("stress")
    e3 = sol3.compute_derived("strain")
    assert e3.l2_error(lambda x: np.broadcast_to(eps3, (x.shape[0], 3, 3))) / e3.l2_norm() < 1e-11
    assert s3.l2_error(lambda x: np.broadcast_to(sig3_exact, (x.shape[0], 3, 3))) / s3.l2_norm() < 1e-11


# ---------------------------------------------------------------------------
# 2. Mesh-Refinement Convergence Studies (P1, Q1, P2, Q2)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "cell_kind,degree,ns,l2_bounds,grad_bounds",
    [
        ("tri", 1, [8, 16, 32], (1.85, 2.15), (0.90, 1.15)),
        ("quad", 1, [8, 16, 32], (1.85, 2.15), (0.90, 1.15)),
        ("tri", 2, [4, 8, 16], (2.85, 3.15), (1.85, 2.15)),
        ("quad", 2, [4, 8, 16], (2.85, 3.15), (1.85, 2.15)),
    ],
)
def test_elasticity_mesh_refinement_convergence(
    cell_kind: str,
    degree: int,
    ns: list[int],
    l2_bounds: tuple[float, float],
    grad_bounds: tuple[float, float],
):
    """Verify optimal FE convergence rates for u (L2, H1) and derived strain/stress (L2)."""
    E, nu = 100.0, 0.3
    formulation = "plane_strain" if cell_kind == "tri" else "plane_stress"
    u_ex, grad_ex, eps_ex, sig_ex, b_fn = _manufactured_2d_elasticity(E, nu, formulation)

    hs: list[float] = []
    u_l2_errs: list[float] = []
    u_h1_errs: list[float] = []
    eps_l2_errs: list[float] = []
    sig_l2_errs: list[float] = []

    physics = fj.LinearElasticity(E=E, nu=nu, dim=2, formulation=formulation)

    for n in ns:
        mesh = (
            fj.rectangle_tri(n, n, degree=degree)
            if cell_kind == "tri"
            else fj.rectangle_quad(n, n, degree=degree)
        )
        # Use higher quadrature degree for smooth manufactured source & error norm accuracy
        qdeg = 2 * degree + 2
        space = fj.FunctionSpace(mesh, n_components=2, quadrature_degree=qdeg)
        bc = fj.DirichletBC.on_boundary(mesh, u_ex)
        prob = fj.Problem(space, physics, dirichlet_bcs=[bc], body_force=b_fn)
        sol = prob.solve(fj.SolverConfig(rtol=1e-12, atol=1e-14))

        hs.append(1.0 / n)
        u_l2_errs.append(sol.l2_error(u_ex))
        u_h1_errs.append(sol.h1_seminorm_error(grad_ex))
        eps_l2_errs.append(sol.compute_derived("strain").l2_error(eps_ex))
        sig_l2_errs.append(sol.compute_derived("stress").l2_error(sig_ex))

    r_l2 = _convergence_rates(hs, u_l2_errs)[-1]
    r_h1 = _convergence_rates(hs, u_h1_errs)[-1]
    r_eps = _convergence_rates(hs, eps_l2_errs)[-1]
    r_sig = _convergence_rates(hs, sig_l2_errs)[-1]

    assert l2_bounds[0] <= r_l2 <= l2_bounds[1], f"u L2 rate {r_l2:.3f} not in {l2_bounds}"
    assert grad_bounds[0] <= r_h1 <= grad_bounds[1], f"u H1 rate {r_h1:.3f} not in {grad_bounds}"
    assert grad_bounds[0] <= r_eps <= grad_bounds[1], f"strain L2 rate {r_eps:.3f} not in {grad_bounds}"
    assert grad_bounds[0] <= r_sig <= grad_bounds[1], f"stress L2 rate {r_sig:.3f} not in {grad_bounds}"


# ---------------------------------------------------------------------------
# 3. Physical Consistency & Nodal Projection Checks
# ---------------------------------------------------------------------------

def test_elasticity_physical_consistency_and_von_mises():
    """Verify symmetry, constitutive law, energy >= 0, and von Mises in 1D/2D/3D."""
    E, nu = 120.0, 0.3
    u_ex, _, _, _, b_fn = _manufactured_2d_elasticity(E, nu, "plane_strain")
    mesh = fj.rectangle_quad(10, 10)
    space = fj.FunctionSpace(mesh, n_components=2)
    physics = fj.LinearElasticity(E=E, nu=nu, dim=2, formulation="plane_strain")
    sol = fj.Problem(
        space, physics, dirichlet_bcs=[fj.DirichletBC.on_boundary(mesh, u_ex)], body_force=b_fn
    ).solve(fj.SolverConfig(rtol=1e-12, atol=1e-14))

    eps = np.asarray(sol.compute_derived("strain").quadrature_values)
    sig = np.asarray(sol.compute_derived("stress").quadrature_values)
    psi = np.asarray(sol.compute_derived("strain_energy_density").quadrature_values)
    C = np.asarray(physics.material_tangent(space.geometry.x_q, None))

    # Tensor symmetry
    assert float(np.max(np.abs(eps - np.swapaxes(eps, -1, -2)))) < 1e-13
    assert float(np.max(np.abs(sig - np.swapaxes(sig, -1, -2)))) < 1e-13

    # Constitutive consistency sigma == C : eps
    sig_check = np.einsum("ijkl,eqkl->eqij", C, eps)
    assert float(np.max(np.abs(sig - sig_check)) / np.max(np.abs(sig))) < 1e-12

    # Strain energy density psi = 0.5 * sigma : eps >= 0
    psi_check = 0.5 * np.einsum("eqij,eqij->eq", sig, eps)
    assert float(np.min(psi)) >= -1e-15
    assert float(np.max(np.abs(psi - psi_check))) < 1e-12

    # --- Uniaxial von Mises verification ---
    sigma0 = 25.0

    # (a) 2D plane stress uniaxial tension (sigma_xx = sigma0, sigma_yy = sigma_xy = sigma_zz = 0)
    mesh2 = fj.rectangle_quad(4, 4)
    space2 = fj.FunctionSpace(mesh2, n_components=2)
    p_ps = fj.LinearElasticity(E=E, nu=nu, dim=2, formulation="plane_stress")
    u_ps = lambda x: np.stack([(sigma0 / E) * x[:, 0], -(nu * sigma0 / E) * x[:, 1]], axis=-1)
    sol_ps = fj.Problem(space2, p_ps, dirichlet_bcs=[fj.DirichletBC.on_boundary(mesh2, u_ps)]).solve(
        fj.SolverConfig(rtol=1e-13, atol=1e-14)
    )
    vm_ps = np.asarray(sol_ps.compute_derived("von_mises").quadrature_values)
    assert float(np.max(np.abs(vm_ps - abs(sigma0)))) < 1e-12

    # (b) 2D plane strain:
    #   (i) With sigma_xx = sigma0, sigma_yy = 0 => sigma_zz = nu * sigma0,
    #       exact plane-strain von Mises = sqrt(1 - nu + nu^2) * |sigma0|.
    p_pe = fj.LinearElasticity(E=E, nu=nu, dim=2, formulation="plane_strain")
    eps_xx_pe = sigma0 * (1.0 - nu**2) / E
    eps_yy_pe = -nu * (1.0 + nu) * sigma0 / E
    u_pe = lambda x: np.stack([eps_xx_pe * x[:, 0], eps_yy_pe * x[:, 1]], axis=-1)
    sol_pe = fj.Problem(space2, p_pe, dirichlet_bcs=[fj.DirichletBC.on_boundary(mesh2, u_pe)]).solve(
        fj.SolverConfig(rtol=1e-13, atol=1e-14)
    )
    vm_pe = np.asarray(sol_pe.compute_derived("von_mises").quadrature_values)
    expected_vm_pe = math.sqrt(1.0 - nu + nu * nu) * abs(sigma0)
    assert float(np.max(np.abs(vm_pe - expected_vm_pe))) < 1e-12

    #   (ii) Plane strain with nu=0 gives exact uniaxial sigma_zz = 0 => vm == |sigma_xx|.
    p_pe0 = fj.LinearElasticity(E=E, nu=0.0, dim=2, formulation="plane_strain")
    u_pe0 = lambda x: np.stack([(sigma0 / E) * x[:, 0], np.zeros(x.shape[0])], axis=-1)
    sol_pe0 = fj.Problem(space2, p_pe0, dirichlet_bcs=[fj.DirichletBC.on_boundary(mesh2, u_pe0)]).solve(
        fj.SolverConfig(rtol=1e-13, atol=1e-14)
    )
    vm_pe0 = np.asarray(sol_pe0.compute_derived("von_mises").quadrature_values)
    assert float(np.max(np.abs(vm_pe0 - abs(sigma0)))) < 1e-12

    # (c) 3D uniaxial tension (sigma_xx = sigma0, all other components 0) => vm == |sigma_xx|.
    mesh3 = fj.box_hex(2, 2, 2)
    space3 = fj.FunctionSpace(mesh3, n_components=3)
    p_3d = fj.LinearElasticity(E=E, nu=nu, dim=3)
    u_3d = lambda x: np.stack(
        [(sigma0 / E) * x[:, 0], -(nu * sigma0 / E) * x[:, 1], -(nu * sigma0 / E) * x[:, 2]],
        axis=-1,
    )
    sol_3d = fj.Problem(space3, p_3d, dirichlet_bcs=[fj.DirichletBC.on_boundary(mesh3, u_3d)]).solve(
        fj.SolverConfig(rtol=1e-13, atol=1e-14)
    )
    vm_3d = np.asarray(sol_3d.compute_derived("von_mises").quadrature_values)
    assert float(np.max(np.abs(vm_3d - abs(sigma0)))) < 1e-12


def test_elasticity_nodal_projections_exact_and_converging():
    """Verify both lumped_l2 and consistent_l2 projections on constant and smooth fields."""
    E, nu = 100.0, 0.25
    physics = fj.LinearElasticity(E=E, nu=nu, dim=2, formulation="plane_stress")

    # 1. Constant strain/stress patch: both projections must be exact at all nodes.
    mesh_c = _distorted_quad_mesh(4, 4)
    space_c = fj.FunctionSpace(mesh_c, n_components=2)
    A = np.array([[0.01, 0.005], [-0.003, 0.02]], dtype=np.float64)
    sol_c = fj.Problem(
        space_c, physics, dirichlet_bcs=[fj.DirichletBC.on_boundary(mesh_c, lambda x: x @ A.T)]
    ).solve(fj.SolverConfig(rtol=1e-13, atol=1e-14))
    eps_const = 0.5 * (A + A.T)
    C = np.asarray(physics.material_tangent(space_c.geometry.x_q, None))
    sig_const = np.einsum("ijkl,kl->ij", C, eps_const)

    for method in ("lumped_l2", "consistent_l2"):
        eps_n = np.asarray(sol_c.compute_derived("strain").nodal_values(method=method))
        sig_n = np.asarray(sol_c.compute_derived("stress").nodal_values(method=method))
        assert float(np.max(np.abs(eps_n - eps_const))) < 1e-12
        assert float(np.max(np.abs(sig_n - sig_const))) < 1e-11

    # 2. Smooth field: nodal projections must converge under mesh refinement.
    u_ex, _, eps_ex, sig_ex, b_fn = _manufactured_2d_elasticity(E, nu, "plane_stress")
    errs: dict[str, list[float]] = {
        "strain_lumped": [],
        "strain_consistent": [],
        "stress_lumped": [],
        "stress_consistent": [],
    }
    for n in (6, 12, 24):
        mesh = fj.rectangle_quad(n, n)
        space = fj.FunctionSpace(mesh, n_components=2)
        sol = fj.Problem(
            space, physics, dirichlet_bcs=[fj.DirichletBC.on_boundary(mesh, u_ex)], body_force=b_fn
        ).solve(fj.SolverConfig(rtol=1e-12, atol=1e-14))
        eps_ref = eps_ex(mesh.vertices)
        sig_ref = sig_ex(mesh.vertices)
        for name, fo, ref in (
            ("strain", sol.compute_derived("strain"), eps_ref),
            ("stress", sol.compute_derived("stress"), sig_ref),
        ):
            for tag, method in (("lumped", "lumped_l2"), ("consistent", "consistent_l2")):
                proj = np.asarray(fo.nodal_values(method=method))
                errs[f"{name}_{tag}"].append(float(np.linalg.norm(proj - ref) / np.linalg.norm(ref)))

    for key, seq in errs.items():
        assert seq[0] > seq[1] > seq[2], f"{key} nodal projection did not monotonically converge: {seq}"
        assert seq[2] < 0.05, f"{key} nodal projection error too large at n=24: {seq[2]}"


# ---------------------------------------------------------------------------
# 4. Nonlinear Hyperelasticity Verification & AD
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model", ["neo_hookean", "st_venant_kirchhoff"])
def test_hyperelasticity_homogeneous_deformation_and_symmetry(model: str):
    """Verify finite-strain uniaxial + shear homogeneous deformation and Cauchy symmetry."""
    E, nu = 100.0, 0.3
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    mesh = fj.rectangle_quad(4, 4)
    space = fj.FunctionSpace(mesh, n_components=2)
    physics = fj.Hyperelasticity(E=E, nu=nu, dim=2, model=model)

    # Finite homogeneous deformation: stretch + shear (F = I + H)
    H = np.array([[0.18, 0.12], [0.05, -0.07]], dtype=np.float64)
    F_exact = np.eye(2) + H
    u_fn = lambda x: x @ H.T

    prob = fj.Problem(space, physics, dirichlet_bcs=[fj.DirichletBC.on_boundary(mesh, u_fn)])
    sol = prob.solve(fj.SolverConfig(rtol=1e-13, atol=1e-14, nonlinear_rtol=1e-12, nonlinear_atol=1e-14))
    assert bool(sol.solver_info.converged)

    # Exact displacement on interior nodes (homogeneous F satisfies div P = 0 identically)
    assert sol.l2_error(u_fn) < 1e-11

    E_gl_exact = 0.5 * (F_exact.T @ F_exact - np.eye(2))
    J_exact = float(np.linalg.det(F_exact))
    if model == "neo_hookean":
        F_inv_T = np.linalg.inv(F_exact).T
        P_exact = mu * (F_exact - F_inv_T) + lam * math.log(J_exact) * F_inv_T
    else:
        S_exact = lam * np.trace(E_gl_exact) * np.eye(2) + 2.0 * mu * E_gl_exact
        P_exact = F_exact @ S_exact
    sigma_exact = (P_exact @ F_exact.T) / J_exact

    F_q = np.asarray(sol.compute_derived("deformation_gradient").quadrature_values)
    E_q = np.asarray(sol.compute_derived("green_lagrange_strain").quadrature_values)
    P_q = np.asarray(sol.compute_derived("first_piola_kirchhoff_stress").quadrature_values)
    sig_q = np.asarray(sol.compute_derived("cauchy_stress").quadrature_values)

    assert float(np.max(np.abs(F_q - F_exact)) / np.max(np.abs(F_exact))) < 1e-11
    assert float(np.max(np.abs(E_q - E_gl_exact)) / np.max(np.abs(E_gl_exact))) < 1e-11
    assert float(np.max(np.abs(P_q - P_exact)) / np.max(np.abs(P_exact))) < 1e-10
    assert float(np.max(np.abs(sig_q - sigma_exact)) / np.max(np.abs(sigma_exact))) < 1e-10
    # Cauchy stress symmetry ||sigma - sigma^T||_inf < 1e-13
    assert float(np.max(np.abs(sig_q - np.swapaxes(sig_q, -1, -2)))) < 1e-13


@pytest.mark.parametrize("model", ["neo_hookean", "st_venant_kirchhoff"])
def test_hyperelasticity_zero_displacement_linearization_matches_linear_elasticity(model: str):
    """Tangent stiffness at u=0 and infinitesimal-load response match LinearElasticity."""
    E, nu = 80.0, 0.28
    mesh = fj.rectangle_quad(4, 4)
    space = fj.FunctionSpace(mesh, n_components=2)

    bc_left = fj.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0)
    bc_right = fj.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[1e-6, 0.5e-6])

    prob_lin = fj.Problem(
        space,
        fj.LinearElasticity(E=E, nu=nu, dim=2, formulation="plane_strain"),
        dirichlet_bcs=[bc_left],
        neumann_bcs=[bc_right],
    )
    prob_hyp = fj.Problem(
        space,
        fj.Hyperelasticity(E=E, nu=nu, dim=2, model=model),
        dirichlet_bcs=[bc_left],
        neumann_bcs=[bc_right],
    )

    K_lin, _ = prob_lin.assemble_system()
    K_hyp0, _ = prob_hyp.assemble_system(u=space.zeros())
    rel_K = float(
        np.linalg.norm(np.asarray(K_hyp0.todense()) - np.asarray(K_lin.todense()))
        / np.linalg.norm(np.asarray(K_lin.todense()))
    )
    assert rel_K < 1e-12

    sol_lin = prob_lin.solve(fj.SolverConfig(method="direct"))
    sol_hyp = prob_hyp.solve(fj.SolverConfig(method="direct", nonlinear_rtol=1e-12, nonlinear_atol=1e-14))
    rel_u = float(
        np.linalg.norm(np.asarray(sol_hyp.u_flat) - np.asarray(sol_lin.u_flat))
        / np.linalg.norm(np.asarray(sol_lin.u_flat))
    )
    assert rel_u < 1e-5


@pytest.mark.parametrize("model", ["neo_hookean", "st_venant_kirchhoff"])
def test_hyperelasticity_ad_grad_and_jacfwd_vs_fd(model: str):
    """Verify jax.grad and jax.jacfwd of Hyperelasticity.differentiable_solve vs central FD."""
    mesh = fj.rectangle_quad(3, 3)
    space = fj.FunctionSpace(mesh, n_components=2)
    physics = fj.Hyperelasticity(E=100.0, nu=0.25, dim=2, model=model)

    bc_left = fj.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0)
    bc_right = fj.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[8.0, 2.0])
    prob = fj.Problem(space, physics, dirichlet_bcs=[bc_left], neumann_bcs=[bc_right])

    solve_fn = prob.differentiable_solve(
        fj.SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-12)
    )

    def params_from_vec(theta: jax.Array) -> dict[str, jax.Array]:
        return {"E": theta[0], "nu": theta[1]}

    def u_of_theta(theta: jax.Array) -> jax.Array:
        return solve_fn(params_from_vec(theta))

    def loss(theta: jax.Array) -> jax.Array:
        u = u_of_theta(theta)
        return 0.5 * jnp.dot(u, u)

    theta0 = jnp.array([100.0, 0.25], dtype=jnp.float64)
    grad_ad = np.asarray(jax.grad(loss)(theta0))
    jac_ad = np.asarray(jax.jacfwd(u_of_theta)(theta0))

    eps_fd = np.array([1e-4, 1e-5], dtype=np.float64)
    grad_fd = np.zeros(2, dtype=np.float64)
    jac_fd = np.zeros_like(jac_ad)
    for k in range(2):
        dp = np.zeros(2, dtype=np.float64)
        dp[k] = eps_fd[k]
        u_p = np.asarray(u_of_theta(theta0 + dp))
        u_m = np.asarray(u_of_theta(theta0 - dp))
        jac_fd[:, k] = (u_p - u_m) / (2.0 * eps_fd[k])
        l_p = 0.5 * float(np.dot(u_p, u_p))
        l_m = 0.5 * float(np.dot(u_m, u_m))
        grad_fd[k] = (l_p - l_m) / (2.0 * eps_fd[k])

    np.testing.assert_allclose(grad_ad, grad_fd, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(jac_ad, jac_fd, rtol=1e-4, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. LinearElasticity AD (jax.grad & jax.jacfwd vs central FD)
# ---------------------------------------------------------------------------

def test_linear_elasticity_ad_grad_and_jacfwd_vs_fd():
    """Verify jax.grad and jax.jacfwd w.r.t. (E, nu) for LinearElasticity."""
    mesh = fj.rectangle_quad(6, 6)
    space = fj.FunctionSpace(mesh, n_components=2)
    physics = fj.LinearElasticity(E=100.0, nu=0.28, dim=2, formulation="plane_stress")

    bc_left = fj.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0)
    bc_right = fj.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[5.0, -3.0])
    prob = fj.Problem(space, physics, dirichlet_bcs=[bc_left], neumann_bcs=[bc_right])

    # Exercise iterative CG AD path (custom_linear_solve)
    solve_fn = prob.differentiable_solve(
        fj.SolverConfig(method="cg", preconditioner="block_jacobi", rtol=1e-12, atol=1e-14)
    )

    def u_of_theta(theta: jax.Array) -> jax.Array:
        return solve_fn({"E": theta[0], "nu": theta[1]})

    def loss(theta: jax.Array) -> jax.Array:
        u = u_of_theta(theta)
        return 0.5 * jnp.dot(u, u)

    theta0 = jnp.array([100.0, 0.28], dtype=jnp.float64)
    grad_ad = np.asarray(jax.grad(loss)(theta0))
    jac_ad = np.asarray(jax.jacfwd(u_of_theta)(theta0))

    eps_fd = np.array([1e-4, 1e-5], dtype=np.float64)
    grad_fd = np.zeros(2, dtype=np.float64)
    jac_fd = np.zeros_like(jac_ad)
    for k in range(2):
        dp = np.zeros(2, dtype=np.float64)
        dp[k] = eps_fd[k]
        u_p = np.asarray(u_of_theta(theta0 + dp))
        u_m = np.asarray(u_of_theta(theta0 - dp))
        jac_fd[:, k] = (u_p - u_m) / (2.0 * eps_fd[k])
        grad_fd[k] = (0.5 * float(np.dot(u_p, u_p)) - 0.5 * float(np.dot(u_m, u_m))) / (
            2.0 * eps_fd[k]
        )

    np.testing.assert_allclose(grad_ad, grad_fd, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(jac_ad, jac_fd, rtol=1e-4, atol=1e-6)
