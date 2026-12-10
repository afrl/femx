"""Analytical physics verification for linear and nonlinear HeatDiffusion.

Covers:
- Patch tests (1D, 2D tri/quad/distorted quad, 3D tet/hex; isotropic & anisotropic SPD K).
- Mixed Dirichlet + Neumann boundary condition analytical verification (inward flux h = -q . n).
- Mesh-refinement convergence studies (>= 3 levels) for P1/Q1 and P2/Q2 on smooth
  manufactured solutions for T (L2, H1) and derived temperature_gradient / heat_flux (L2).
- Physical consistency checks (Fourier's law q = -k grad(T), ||q|| = ||q||_2,
  discrete energy conservation converging under refinement, lumped_l2 & consistent_l2
  nodal projections).
- Nonlinear temperature-dependent k(T) = k0 * (1 + alpha * T): exact 1D/2D Kirchhoff-
  transformed analytical solution and AD (jax.grad & jax.jacfwd vs central FD).
- Linear HeatDiffusion AD (jax.grad & jax.jacfwd w.r.t. conductivity vs central FD).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import fe_jax as fj


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _distorted_quad_mesh(nx: int = 4, ny: int = 4, amp: float = 0.18) -> fj.Mesh:
    base = fj.rectangle_quad(nx, ny)
    verts = base.vertices.copy()
    x, y = verts[:, 0], verts[:, 1]
    hx, hy = 1.0 / nx, 1.0 / ny
    interior = (x > 1e-12) & (x < 1.0 - 1e-12) & (y > 1e-12) & (y < 1.0 - 1e-12)
    verts[interior, 0] += amp * hx * np.sin(2.0 * np.pi * x[interior]) * np.sin(np.pi * y[interior])
    verts[interior, 1] += amp * hy * np.sin(np.pi * x[interior]) * np.cos(2.0 * np.pi * y[interior])
    return fj.Mesh(vertices=verts, cells=base.cells, cell_type=base.cell_type, degree=base.degree)


def _convergence_rates(hs: list[float], errs: list[float]) -> list[float]:
    return [
        math.log(errs[i] / errs[i + 1]) / math.log(hs[i] / hs[i + 1])
        for i in range(len(hs) - 1)
    ]


def _manufactured_2d_heat(k: float):
    """Smooth manufactured 2D temperature field T(x, y) on [0, 1]^2."""
    pi = math.pi

    def T_exact(x: np.ndarray) -> np.ndarray:
        x0, x1 = x[:, 0], x[:, 1]
        return np.sin(pi * x0) * np.sin(pi * x1) + 0.4 * x0**2 - 0.3 * x1**2 + 1.0

    def grad_T_exact(x: np.ndarray) -> np.ndarray:
        x0, x1 = x[:, 0], x[:, 1]
        gx = pi * np.cos(pi * x0) * np.sin(pi * x1) + 0.8 * x0
        gy = pi * np.sin(pi * x0) * np.cos(pi * x1) - 0.6 * x1
        return np.stack([gx, gy], axis=-1)

    def flux_exact(x: np.ndarray) -> np.ndarray:
        return -k * grad_T_exact(x)

    def source_Q(x: np.ndarray) -> np.ndarray:
        x0, x1 = x[:, 0], x[:, 1]
        lap_T = -2.0 * (pi**2) * np.sin(pi * x0) * np.sin(pi * x1) + 0.8 - 0.6
        return -k * lap_T

    return T_exact, grad_T_exact, flux_exact, source_Q


def _boundary_heat_flux_integral_2d(sol: fj.Solution) -> float:
    """Compute boundary integral int_{dOmega} q_h . n dGamma via exact element traces on [0,1]^2."""
    mesh = sol.space.mesh
    assert mesh.dim == 2
    facets = mesh.boundary_facets()
    verts = mesh.vertices
    # Map each boundary facet (by its corner pair) to its unique parent cell
    cells = mesh.cells
    ref = sol.space.element
    facet_to_cell: dict[tuple[int, int], tuple[int, int]] = {}
    for c_idx in range(mesh.n_cells):
        c_nodes = cells[c_idx]
        for lf_idx, lf_nodes in enumerate(ref.facet_local_nodes):
            key = tuple(sorted((int(c_nodes[lf_nodes[0]]), int(c_nodes[lf_nodes[1]]))))
            facet_to_cell[key] = (c_idx, lf_idx)

    # 1D Gauss quadrature on [-1, 1] mapped onto each reference facet
    q_pts_1d, q_wts_1d = np.polynomial.legendre.leggauss(max(2, mesh.degree + 1))
    u_nodes = np.asarray(sol.u[:, 0], dtype=np.float64)
    k_val = float(sol.params)

    total_outward_flux = 0.0
    for f in facets:
        key = tuple(sorted((int(f[0]), int(f[1]))))
        c_idx, lf_idx = facet_to_cell[key]
        c_nodes = cells[c_idx]
        x_e = verts[c_nodes]
        u_e = u_nodes[c_nodes]

        # Segment endpoints in physical and reference space
        lf_local = ref.facet_local_nodes[lf_idx]
        p0, p1 = verts[int(f[0])], verts[int(f[1])]
        edge = p1 - p0
        length = float(np.linalg.norm(edge))
        # Outward unit normal on [0, 1]^2 (verified against domain centroid (0.5, 0.5))
        n_vec = np.array([edge[1], -edge[0]], dtype=np.float64) / length
        mid = 0.5 * (p0 + p1)
        if np.dot(n_vec, mid - np.array([0.5, 0.5])) < 0.0:
            n_vec = -n_vec

        # Reference coordinates of endpoints of this local facet
        xi0 = ref.reference_nodes[lf_local[0]]
        xi1 = ref.reference_nodes[lf_local[1]]
        # Map 1D Gauss points s in [-1, 1] -> t in [0, 1] -> xi(t)
        t = 0.5 * (q_pts_1d + 1.0)
        xi_q = (1.0 - t[:, None]) * xi0[None, :] + t[:, None] * xi1[None, :]
        _, dphi_dxi = ref.tabulate(xi_q)  # (Q, N, 2)

        for q in range(len(q_pts_1d)):
            J = np.einsum("nd,np->pd", x_e, dphi_dxi[q])  # (2, 2)
            dphi_dx = np.linalg.solve(J, dphi_dxi[q].T).T  # (N, 2)
            grad_T = np.einsum("nd,n->d", dphi_dx, u_e)
            q_vec = -k_val * grad_T
            ds = 0.5 * length * float(q_wts_1d[q])
            total_outward_flux += float(np.dot(q_vec, n_vec)) * ds

    return total_outward_flux


# ---------------------------------------------------------------------------
# 1. Patch Tests (1D, 2D tri/quad/distorted, 3D tet/hex; isotropic & anisotropic)
# ---------------------------------------------------------------------------

def test_patch_1d_heat():
    """1D linear temperature patch test."""
    k = 4.5
    mesh = fj.unit_interval(10, x0=0.0, x1=2.0)
    space = fj.FunctionSpace(mesh, n_components=1)
    physics = fj.HeatDiffusion(conductivity=k, dim=1)

    T_fn = lambda x: 3.5 * x[:, 0] + 10.0
    grad_const = np.array([3.5], dtype=np.float64)
    q_const = -k * grad_const

    sol = fj.Problem(space, physics, dirichlet_bcs=[fj.DirichletBC.on_boundary(mesh, T_fn)]).solve(
        fj.SolverConfig(method="direct")
    )
    T_norm = float(np.linalg.norm(T_fn(mesh.vertices)))
    assert sol.l2_error(T_fn) / T_norm < 1e-12
    g = sol.compute_derived("temperature_gradient")
    q = sol.compute_derived("heat_flux")
    assert g.l2_error(lambda x: np.broadcast_to(grad_const, (x.shape[0], 1))) / g.l2_norm() < 1e-12
    assert q.l2_error(lambda x: np.broadcast_to(q_const, (x.shape[0], 1))) / q.l2_norm() < 1e-12


@pytest.mark.parametrize("mesh_kind", ["tri", "quad", "distorted_quad"])
@pytest.mark.parametrize("anisotropic", [False, True])
def test_patch_2d_heat(mesh_kind: str, anisotropic: bool):
    """2D heat diffusion patch tests on tri, quad, distorted quad; isotropic & anisotropic K."""
    if mesh_kind == "tri":
        mesh = fj.rectangle_tri(4, 4)
    elif mesh_kind == "quad":
        mesh = fj.rectangle_quad(4, 4)
    else:
        mesh = _distorted_quad_mesh(4, 4)

    K = np.array([[3.2, 0.9], [0.9, 1.7]], dtype=np.float64) if anisotropic else 2.5
    space = fj.FunctionSpace(mesh, n_components=1)
    physics = fj.HeatDiffusion(conductivity=K, dim=2)

    grad_const = np.array([2.5, -4.0], dtype=np.float64)
    T_fn = lambda x: x @ grad_const + 1.2
    q_const = -(K @ grad_const) if anisotropic else -K * grad_const

    sol = fj.Problem(space, physics, dirichlet_bcs=[fj.DirichletBC.on_boundary(mesh, T_fn)]).solve(
        fj.SolverConfig(rtol=1e-13, atol=1e-14)
    )
    T_ref = T_fn(mesh.vertices)
    assert float(np.linalg.norm(np.asarray(sol.u[:, 0]) - T_ref)) / float(np.linalg.norm(T_ref)) < 1e-11
    g = sol.compute_derived("temperature_gradient")
    q = sol.compute_derived("heat_flux")
    assert g.l2_error(lambda x: np.broadcast_to(grad_const, (x.shape[0], 2))) / g.l2_norm() < 1e-11
    assert q.l2_error(lambda x: np.broadcast_to(q_const, (x.shape[0], 2))) / q.l2_norm() < 1e-11


@pytest.mark.parametrize("mesh_kind", ["tet", "hex"])
@pytest.mark.parametrize("anisotropic", [False, True])
def test_patch_3d_heat(mesh_kind: str, anisotropic: bool):
    """3D heat diffusion patch tests on tet and hex; isotropic & anisotropic SPD K."""
    mesh = fj.box_tet(3, 3, 3) if mesh_kind == "tet" else fj.box_hex(3, 3, 3)
    K = (
        np.array([[4.0, 0.7, -0.3], [0.7, 2.5, 0.5], [-0.3, 0.5, 1.8]], dtype=np.float64)
        if anisotropic
        else 3.0
    )
    space = fj.FunctionSpace(mesh, n_components=1)
    physics = fj.HeatDiffusion(conductivity=K, dim=3)

    grad_const = np.array([1.5, -2.0, 3.2], dtype=np.float64)
    T_fn = lambda x: x @ grad_const + 5.0
    q_const = -(K @ grad_const) if anisotropic else -K * grad_const

    sol = fj.Problem(space, physics, dirichlet_bcs=[fj.DirichletBC.on_boundary(mesh, T_fn)]).solve(
        fj.SolverConfig(rtol=1e-13, atol=1e-14)
    )
    T_ref = T_fn(mesh.vertices)
    assert float(np.linalg.norm(np.asarray(sol.u[:, 0]) - T_ref)) / float(np.linalg.norm(T_ref)) < 1e-11
    g = sol.compute_derived("temperature_gradient")
    q = sol.compute_derived("heat_flux")
    assert g.l2_error(lambda x: np.broadcast_to(grad_const, (x.shape[0], 3))) / g.l2_norm() < 1e-11
    assert q.l2_error(lambda x: np.broadcast_to(q_const, (x.shape[0], 3))) / q.l2_norm() < 1e-11


# ---------------------------------------------------------------------------
# 2. Mixed Dirichlet + Neumann BC Test
# ---------------------------------------------------------------------------

def test_mixed_dirichlet_neumann_inward_heat_flux():
    """Verify exact analytical inward heat flux h = -q . n = (K grad T) . n in 1D and 2D."""
    # 1D quadratic exact solution with Dirichlet at x=0, source Q, and Neumann inward flux h_L at x=L
    k = 3.0
    L = 2.0
    T0 = 15.0
    Q = 6.0
    h_L = 4.5  # inward heat flux at x=L => k * T'(L) = h_L

    mesh1 = fj.unit_interval(8, x0=0.0, x1=L, degree=2)
    space1 = fj.FunctionSpace(mesh1, n_components=1)
    phys1 = fj.HeatDiffusion(conductivity=k, dim=1)
    bc_d1 = fj.DirichletBC.from_predicate(mesh1, lambda x: x[:, 0] <= 1e-12, value=T0)
    bc_n1 = fj.NeumannBC.on_boundary(mesh1, lambda x: x[:, 0] >= L - 1e-12, value=h_L)
    sol1 = fj.Problem(
        space1, phys1, dirichlet_bcs=[bc_d1], neumann_bcs=[bc_n1], body_force=lambda x: np.full(x.shape[0], Q)
    ).solve(fj.SolverConfig(method="direct"))

    T_ex1 = lambda x: T0 + ((h_L + Q * L) / k) * x[:, 0] - (Q / (2.0 * k)) * (x[:, 0] ** 2)
    q_ex1 = lambda x: -k * (((h_L + Q * L) / k) - (Q / k) * x[:, 0])[:, None]
    assert sol1.l2_error(T_ex1) < 1e-12
    assert sol1.compute_derived("heat_flux").l2_error(q_ex1) < 1e-11

    # 2D anisotropic mixed Dirichlet (x=0, y=0) + Neumann (x=1, y=1)
    K = np.array([[2.5, 0.6], [0.6, 1.8]], dtype=np.float64)
    grad_const = np.array([3.0, -2.0], dtype=np.float64)
    k_grad = K @ grad_const  # outward (K grad T) = -q
    T_ex2 = lambda x: x @ grad_const + 4.0

    mesh2 = fj.rectangle_quad(6, 6)
    space2 = fj.FunctionSpace(mesh2, n_components=1)
    phys2 = fj.HeatDiffusion(conductivity=K, dim=2)
    bcs_d = [
        fj.DirichletBC.from_predicate(mesh2, lambda x: (x[:, 0] <= 1e-12) | (x[:, 1] <= 1e-12), value=T_ex2)
    ]
    bcs_n = [
        fj.NeumannBC.on_boundary(mesh2, lambda x: x[:, 0] >= 1.0 - 1e-12, value=float(k_grad[0])),
        fj.NeumannBC.on_boundary(mesh2, lambda x: x[:, 1] >= 1.0 - 1e-12, value=float(k_grad[1])),
    ]
    sol2 = fj.Problem(space2, phys2, dirichlet_bcs=bcs_d, neumann_bcs=bcs_n).solve(
        fj.SolverConfig(rtol=1e-13, atol=1e-14)
    )
    assert sol2.l2_error(T_ex2) < 1e-11
    q2 = sol2.compute_derived("heat_flux")
    assert q2.l2_error(lambda x: np.broadcast_to(-k_grad, (x.shape[0], 2))) / q2.l2_norm() < 1e-11


# ---------------------------------------------------------------------------
# 3. Mesh-Refinement Convergence Studies (P1, Q1, P2, Q2)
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
def test_heat_mesh_refinement_convergence(
    cell_kind: str,
    degree: int,
    ns: list[int],
    l2_bounds: tuple[float, float],
    grad_bounds: tuple[float, float],
):
    """Verify optimal FE convergence rates for T (L2, H1) and derived grad T & q (L2)."""
    k = 2.25
    T_ex, g_ex, q_ex, Q_fn = _manufactured_2d_heat(k)
    physics = fj.HeatDiffusion(conductivity=k, dim=2)

    hs: list[float] = []
    T_l2_errs: list[float] = []
    T_h1_errs: list[float] = []
    g_l2_errs: list[float] = []
    q_l2_errs: list[float] = []

    for n in ns:
        mesh = (
            fj.rectangle_tri(n, n, degree=degree)
            if cell_kind == "tri"
            else fj.rectangle_quad(n, n, degree=degree)
        )
        qdeg = 2 * degree + 2
        space = fj.FunctionSpace(mesh, n_components=1, quadrature_degree=qdeg)
        bc = fj.DirichletBC.on_boundary(mesh, T_ex)
        sol = fj.Problem(space, physics, dirichlet_bcs=[bc], body_force=Q_fn).solve(
            fj.SolverConfig(rtol=1e-12, atol=1e-14)
        )

        hs.append(1.0 / n)
        T_l2_errs.append(sol.l2_error(T_ex))
        T_h1_errs.append(sol.h1_seminorm_error(g_ex))
        g_l2_errs.append(sol.compute_derived("temperature_gradient").l2_error(g_ex))
        q_l2_errs.append(sol.compute_derived("heat_flux").l2_error(q_ex))

    r_l2 = _convergence_rates(hs, T_l2_errs)[-1]
    r_h1 = _convergence_rates(hs, T_h1_errs)[-1]
    r_g = _convergence_rates(hs, g_l2_errs)[-1]
    r_q = _convergence_rates(hs, q_l2_errs)[-1]

    assert l2_bounds[0] <= r_l2 <= l2_bounds[1], f"T L2 rate {r_l2:.3f} not in {l2_bounds}"
    assert grad_bounds[0] <= r_h1 <= grad_bounds[1], f"T H1 rate {r_h1:.3f} not in {grad_bounds}"
    assert grad_bounds[0] <= r_g <= grad_bounds[1], f"grad(T) L2 rate {r_g:.3f} not in {grad_bounds}"
    assert grad_bounds[0] <= r_q <= grad_bounds[1], f"heat_flux L2 rate {r_q:.3f} not in {grad_bounds}"


# ---------------------------------------------------------------------------
# 4. Physical Consistency, Energy Conservation & Nodal Projections
# ---------------------------------------------------------------------------

def test_heat_physical_consistency_fourier_and_energy_conservation():
    """Verify Fourier's law, flux magnitude, and discrete energy conservation under refinement."""
    # Fourier's law & flux magnitude on anisotropic 2D problem
    K = np.array([[3.0, 0.75], [0.75, 1.4]], dtype=np.float64)
    mesh = fj.rectangle_quad(10, 10)
    space = fj.FunctionSpace(mesh, n_components=1)
    phys_aniso = fj.HeatDiffusion(conductivity=K, dim=2)
    sol_aniso = fj.Problem(
        space,
        phys_aniso,
        dirichlet_bcs=[fj.DirichletBC.on_boundary(mesh, lambda x: np.sin(np.pi * x[:, 0]) + 0.5 * x[:, 1])],
        body_force=lambda x: np.full(x.shape[0], 5.0),
    ).solve(fj.SolverConfig(rtol=1e-12, atol=1e-14))

    grad_T = np.asarray(sol_aniso.compute_derived("temperature_gradient").quadrature_values)
    q = np.asarray(sol_aniso.compute_derived("heat_flux").quadrature_values)
    q_mag = np.asarray(sol_aniso.compute_derived("heat_flux_magnitude").quadrature_values)

    k_grad = np.einsum("ij,eqj->eqi", K, grad_T)
    fourier_err = float(np.max(np.abs(q + k_grad)) / max(float(np.max(np.abs(q))), 1.0))
    assert fourier_err < 1e-12
    assert float(np.max(np.abs(q_mag - np.linalg.norm(q, axis=-1)))) < 1e-12

    # Discrete energy conservation: |int Q dOmega - int_{dOmega} q . n dGamma| / |int Q dOmega|
    k = 2.0
    phys_iso = fj.HeatDiffusion(conductivity=k, dim=2)

    # (a) Smooth source on Q1 mesh (n = 8, 16, 32): converges O(h^2) to 0
    Q_smooth = lambda x: 10.0 * np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1])
    rel_q1: list[float] = []
    for n in (8, 16, 32):
        m = fj.rectangle_quad(n, n)
        sp = fj.FunctionSpace(m, n_components=1, quadrature_degree=4)
        sol = fj.Problem(
            sp,
            phys_iso,
            dirichlet_bcs=[fj.DirichletBC.on_boundary(m, 0.0)],
            body_force=Q_smooth,
        ).solve(fj.SolverConfig(rtol=1e-12, atol=1e-14))
        x_q = np.asarray(sp.geometry.x_q).reshape(-1, 2)
        JxW = np.asarray(sp.geometry.JxW).reshape(-1)
        int_Q = float(np.sum(Q_smooth(x_q) * JxW))
        int_qn = _boundary_heat_flux_integral_2d(sol)
        rel_q1.append(abs(int_Q - int_qn) / abs(int_Q))

    assert rel_q1[0] > rel_q1[1] > rel_q1[2], f"Q1 energy balance did not decrease: {rel_q1}"
    assert rel_q1[-1] < 1e-2, f"Q1 energy balance too large: {rel_q1[-1]}"

    # (b) General nonzero-boundary source on Q2 mesh (n = 4, 8, 16): converges < 1e-2
    Q_gen = lambda x: 10.0 + 4.0 * np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1])
    rel_q2: list[float] = []
    for n in (4, 8, 16):
        m = fj.rectangle_quad(n, n, degree=2)
        sp = fj.FunctionSpace(m, n_components=1, quadrature_degree=6)
        sol = fj.Problem(
            sp,
            phys_iso,
            dirichlet_bcs=[fj.DirichletBC.on_boundary(m, 0.0)],
            body_force=Q_gen,
        ).solve(fj.SolverConfig(rtol=1e-12, atol=1e-14))
        x_q = np.asarray(sp.geometry.x_q).reshape(-1, 2)
        JxW = np.asarray(sp.geometry.JxW).reshape(-1)
        int_Q = float(np.sum(Q_gen(x_q) * JxW))
        int_qn = _boundary_heat_flux_integral_2d(sol)
        rel_q2.append(abs(int_Q - int_qn) / abs(int_Q))

    assert rel_q2[0] > rel_q2[1] > rel_q2[2], f"Q2 energy balance did not decrease: {rel_q2}"
    assert rel_q2[-1] < 1e-2, f"Q2 energy balance too large: {rel_q2[-1]}"


def test_heat_nodal_projections_exact_and_converging():
    """Verify lumped_l2 and consistent_l2 projections for heat_flux and temperature_gradient."""
    k = 2.5
    physics = fj.HeatDiffusion(conductivity=k, dim=2)

    # Constant gradient/flux patch
    mesh_c = _distorted_quad_mesh(4, 4)
    space_c = fj.FunctionSpace(mesh_c, n_components=1)
    g_const = np.array([1.7, -2.3], dtype=np.float64)
    q_const = -k * g_const
    sol_c = fj.Problem(
        space_c, physics, dirichlet_bcs=[fj.DirichletBC.on_boundary(mesh_c, lambda x: x @ g_const + 2.0)]
    ).solve(fj.SolverConfig(rtol=1e-13, atol=1e-14))

    for method in ("lumped_l2", "consistent_l2"):
        gn = np.asarray(sol_c.compute_derived("temperature_gradient").nodal_values(method=method))
        qn = np.asarray(sol_c.compute_derived("heat_flux").nodal_values(method=method))
        assert float(np.max(np.abs(gn - g_const))) < 1e-12
        assert float(np.max(np.abs(qn - q_const))) < 1e-12

    # Smooth field convergence under refinement
    T_ex, g_ex, q_ex, Q_fn = _manufactured_2d_heat(k)
    errs: dict[str, list[float]] = {
        "g_lumped": [],
        "g_consistent": [],
        "q_lumped": [],
        "q_consistent": [],
    }
    for n in (6, 12, 24):
        m = fj.rectangle_quad(n, n)
        sp = fj.FunctionSpace(m, n_components=1)
        sol = fj.Problem(
            sp, physics, dirichlet_bcs=[fj.DirichletBC.on_boundary(m, T_ex)], body_force=Q_fn
        ).solve(fj.SolverConfig(rtol=1e-12, atol=1e-14))
        g_ref = g_ex(m.vertices)
        q_ref = q_ex(m.vertices)
        for tag, method in (("lumped", "lumped_l2"), ("consistent", "consistent_l2")):
            gp = np.asarray(sol.compute_derived("temperature_gradient").nodal_values(method=method))
            qp = np.asarray(sol.compute_derived("heat_flux").nodal_values(method=method))
            errs[f"g_{tag}"].append(float(np.linalg.norm(gp - g_ref) / np.linalg.norm(g_ref)))
            errs[f"q_{tag}"].append(float(np.linalg.norm(qp - q_ref) / np.linalg.norm(q_ref)))

    for key, seq in errs.items():
        assert seq[0] > seq[1] > seq[2], f"{key} did not monotonically converge: {seq}"
        assert seq[2] < 0.05


# ---------------------------------------------------------------------------
# 5. Nonlinear Temperature-Dependent HeatDiffusion (Kirchhoff Transform & AD)
# ---------------------------------------------------------------------------

def test_nonlinear_heat_kirchhoff_analytical_solution():
    """Verify nonlinear k(T) = k0*(1 + alpha*T) against exact Kirchhoff-transformed solution."""
    k0 = 2.0
    alpha = 0.35
    T0, T1 = 1.0, 4.0

    phi0 = k0 * (T0 + 0.5 * alpha * T0**2)
    phi1 = k0 * (T1 + 0.5 * alpha * T1**2)

    def T_exact(x: np.ndarray) -> np.ndarray:
        phi = phi0 + (phi1 - phi0) * x[:, 0]
        return (-1.0 + np.sqrt(1.0 + 2.0 * alpha * phi / k0)) / alpha

    q_const_x = -(phi1 - phi0)

    def k_nl(T_q: jax.Array, params: dict[str, jax.Array]) -> jax.Array:
        return params["k0"] * (1.0 + params["alpha"] * T_q)

    # 1D P2 verification across 3 refinement levels (exact non-polynomial sqrt solution => O(h^3))
    phys1 = fj.HeatDiffusion(
        conductivity=k_nl,
        dim=1,
        is_linear=False,
        params={"k0": jnp.asarray(k0), "alpha": jnp.asarray(alpha)},
    )
    hs1: list[float] = []
    errs1: list[float] = []
    q_errs1: list[float] = []
    for nx in (8, 16, 32):
        mesh1 = fj.unit_interval(nx, x0=0.0, x1=1.0, degree=2)
        space1 = fj.FunctionSpace(mesh1, n_components=1, quadrature_degree=6)
        bcs1 = [
            fj.DirichletBC.from_predicate(mesh1, lambda x: x[:, 0] <= 1e-12, value=T0),
            fj.DirichletBC.from_predicate(mesh1, lambda x: x[:, 0] >= 1.0 - 1e-12, value=T1),
        ]
        sol1 = fj.Problem(space1, phys1, dirichlet_bcs=bcs1).solve(
            fj.SolverConfig(method="direct", nonlinear_rtol=1e-12, nonlinear_atol=1e-13)
        )
        assert bool(sol1.solver_info.converged)
        hs1.append(1.0 / nx)
        errs1.append(sol1.l2_error(T_exact))
        q1 = sol1.compute_derived("heat_flux")
        q_errs1.append(q1.l2_error(lambda x: np.full((x.shape[0], 1), q_const_x)) / q1.l2_norm())

    assert errs1[-1] < 1.5e-6
    assert q_errs1[-1] < 1e-4
    r1 = _convergence_rates(hs1, errs1)[-1]
    rq1 = _convergence_rates(hs1, q_errs1)[-1]
    assert 2.85 <= r1 <= 3.15, f"1D nonlinear Kirchhoff P2 L2 rate {r1:.3f} not ~3.0"
    assert 1.85 <= rq1 <= 2.15, f"1D nonlinear Kirchhoff P2 flux L2 rate {rq1:.3f} not ~2.0"

    # 2D slab (insulated top/bottom, Dirichlet left/right)
    mesh2 = fj.rectangle_quad(12, 4, degree=2)
    space2 = fj.FunctionSpace(mesh2, n_components=1, quadrature_degree=6)
    phys2 = fj.HeatDiffusion(
        conductivity=k_nl,
        dim=2,
        is_linear=False,
        params={"k0": jnp.asarray(k0), "alpha": jnp.asarray(alpha)},
    )
    bcs2 = [
        fj.DirichletBC.from_predicate(mesh2, lambda x: x[:, 0] <= 1e-12, value=T0),
        fj.DirichletBC.from_predicate(mesh2, lambda x: x[:, 0] >= 1.0 - 1e-12, value=T1),
    ]
    sol2 = fj.Problem(space2, phys2, dirichlet_bcs=bcs2).solve(
        fj.SolverConfig(method="direct", nonlinear_rtol=1e-12, nonlinear_atol=1e-13)
    )
    assert bool(sol2.solver_info.converged)
    assert sol2.l2_error(T_exact) < 2e-5
    q2 = sol2.compute_derived("heat_flux")
    q2_exact = lambda x: np.broadcast_to(np.array([q_const_x, 0.0]), (x.shape[0], 2))
    assert q2.l2_error(q2_exact) / q2.l2_norm() < 5e-4


def test_nonlinear_heat_ad_grad_and_jacfwd_vs_fd():
    """Verify jax.grad and jax.jacfwd for nonlinear HeatDiffusion (non-symmetric tangent IFT)."""
    def k_nl(T_q: jax.Array, params: dict[str, jax.Array]) -> jax.Array:
        return params["k0"] * (1.0 + params["alpha"] * T_q)

    mesh = fj.rectangle_quad(4, 4)
    space = fj.FunctionSpace(mesh, n_components=1)
    physics = fj.HeatDiffusion(
        conductivity=k_nl,
        dim=2,
        is_linear=False,
        params={"k0": jnp.asarray(2.0), "alpha": jnp.asarray(0.3)},
    )
    bcs = [
        fj.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=1.0),
        fj.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=3.0),
    ]
    prob = fj.Problem(
        space, physics, dirichlet_bcs=bcs, body_force=lambda x: 5.0 * np.ones(x.shape[0])
    )

    solve_fn = prob.differentiable_solve(
        fj.SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-12)
    )

    def u_of_theta(theta: jax.Array) -> jax.Array:
        return solve_fn({"k0": theta[0], "alpha": theta[1]})

    def loss(theta: jax.Array) -> jax.Array:
        T = u_of_theta(theta)
        return 0.5 * jnp.dot(T, T)

    theta0 = jnp.array([2.0, 0.3], dtype=jnp.float64)
    grad_ad = np.asarray(jax.grad(loss)(theta0))
    jac_ad = np.asarray(jax.jacfwd(u_of_theta)(theta0))

    eps_fd = np.array([1e-5, 1e-5], dtype=np.float64)
    grad_fd = np.zeros(2, dtype=np.float64)
    jac_fd = np.zeros_like(jac_ad)
    for idx in range(2):
        dp = np.zeros(2, dtype=np.float64)
        dp[idx] = eps_fd[idx]
        u_p = np.asarray(u_of_theta(theta0 + dp))
        u_m = np.asarray(u_of_theta(theta0 - dp))
        jac_fd[:, idx] = (u_p - u_m) / (2.0 * eps_fd[idx])
        grad_fd[idx] = (0.5 * float(np.dot(u_p, u_p)) - 0.5 * float(np.dot(u_m, u_m))) / (
            2.0 * eps_fd[idx]
        )

    np.testing.assert_allclose(grad_ad, grad_fd, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(jac_ad, jac_fd, rtol=1e-4, atol=1e-6)


# ---------------------------------------------------------------------------
# 6. Linear HeatDiffusion AD (jax.grad & jax.jacfwd vs central FD)
# ---------------------------------------------------------------------------

def test_linear_heat_ad_grad_and_jacfwd_vs_fd():
    """Verify jax.grad and jax.jacfwd w.r.t. conductivity for linear HeatDiffusion."""
    mesh = fj.rectangle_quad(6, 6)
    space = fj.FunctionSpace(mesh, n_components=1)
    physics = fj.HeatDiffusion(conductivity=3.0, dim=2)
    bcs = [
        fj.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        fj.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=10.0),
    ]
    prob = fj.Problem(
        space, physics, dirichlet_bcs=bcs, body_force=lambda x: 12.0 * np.sin(np.pi * x[:, 1])
    )

    solve_fn = prob.differentiable_solve(
        fj.SolverConfig(method="cg", preconditioner="chebyshev", rtol=1e-12, atol=1e-14)
    )

    def loss(k_val: jax.Array) -> jax.Array:
        T = solve_fn(k_val)
        return 0.5 * jnp.dot(T, T)

    k0 = jnp.asarray(3.0, dtype=jnp.float64)
    grad_ad = float(jax.grad(loss)(k0))
    jac_ad = np.asarray(jax.jacfwd(solve_fn)(k0))

    eps = 1e-5
    u_p = np.asarray(solve_fn(k0 + eps))
    u_m = np.asarray(solve_fn(k0 - eps))
    jac_fd = (u_p - u_m) / (2.0 * eps)
    grad_fd = (0.5 * float(np.dot(u_p, u_p)) - 0.5 * float(np.dot(u_m, u_m))) / (2.0 * eps)

    np.testing.assert_allclose(grad_ad, grad_fd, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(jac_ad, jac_fd, rtol=1e-4, atol=1e-6)
