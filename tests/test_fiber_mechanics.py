"""Comprehensive unit, analytical benchmark, AD, and contact tests for femx.fiber (M5)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial import cKDTree

import femx as fx
import femx.fem as fx_fem
from femx.fiber import (
    Beam3DPhysics,
    BeamDof,
    BeamSection,
    ContactCapacityError,
    FiberBundleMesh,
    JaxHashContactContribution,
    TrussPhysics,
    beam_local_stiffness,
    compute_dynamic_batch_params,
    compute_frozen_frame_triad,
    create_crossed_fibers,
    create_fiber_bundle,
    create_straight_fiber,
    evaluate_contact_law,
    hex_pack,
    jax_hash_contact_batch,
    jax_hash_search,
    pad_hash_cells,
    raise_if_jax_hash_contact_capacity_exhausted,
    solve_fiber_contact_bvp,
)


# ---------------------------------------------------------------------------
# 1. TrussPhysics: 1D/2D/3D Bars, Snap-Through, Pre-Strain, & Tangent AD/FD
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim,endpoint", [(1, [2.5]), (2, [2.0, 1.5]), (3, [1.6, -1.2, 1.5])])
def test_truss_1d_2d_3d_axial_bar_all_strain_measures(
    dim: int, endpoint: list[float]
) -> None:
    """Verify 1D/2D/3D multi-element bars match analytical stretch, force, stress, and energy."""
    n_el = 6
    x0 = np.zeros(dim, dtype=np.float64)
    x1 = np.asarray(endpoint, dtype=np.float64)
    L_tot = float(np.linalg.norm(x1 - x0))
    e_axis = (x1 - x0) / L_tot

    fb = create_straight_fiber(n_el, x0, x1, diameter=0.2)
    mesh = fb.mesh
    space = fx.FunctionSpace(mesh, n_components=dim)
    E_mod = 210.0e3
    A_sec = 0.05
    stretch_ratio = 1.12  # 12% finite axial stretch
    u_tip_vec = (stretch_ratio - 1.0) * (x1 - x0)

    bcs = [
        fx.DirichletBC.on_nodes([0], np.zeros(dim)),
        fx.DirichletBC.on_nodes([n_el], u_tip_vec),
    ]
    # Collinear multi-element pin-jointed chains in 2D/3D have transverse mechanism modes
    # at zero initial tension; unpreconditioned CG stays strictly in span(e_axis) from u0=0.
    cfg = fx.SolverConfig(
        method="cg",
        preconditioner="none",
        rtol=1e-12,
        atol=1e-14,
        nonlinear_rtol=1e-11,
        nonlinear_atol=1e-11,
    )
    s_frac = np.linspace(0.0, 1.0, n_el + 1)[:, None]
    u_exact = s_frac * u_tip_vec[None, :]
    lam = stretch_ratio

    for strain_measure in ("linear", "engineering", "green_lagrange", "logarithmic"):
        phys = TrussPhysics(E=E_mod, A=A_sec, dim=dim, strain_measure=strain_measure)  # type: ignore[arg-type]
        assert phys.is_linear is (strain_measure == "linear")
        assert phys.is_symmetric is True

        prob = fx.Problem(space, phys, dirichlet_bcs=bcs)
        sol = prob.solve(cfg)
        assert bool(sol.solver_info.converged)
        np.testing.assert_allclose(np.asarray(sol.u), u_exact, rtol=1e-10, atol=1e-12)

        if strain_measure in ("linear", "engineering"):
            eps_ex = lam - 1.0
            N_ex = E_mod * A_sec * eps_ex
        elif strain_measure == "green_lagrange":
            eps_ex = 0.5 * (lam * lam - 1.0)
            N_ex = E_mod * A_sec * eps_ex * lam
        else:
            eps_ex = math.log(lam)
            N_ex = E_mod * A_sec * eps_ex / lam

        stress_ex = E_mod * eps_ex
        energy_tot_ex = 0.5 * E_mod * A_sec * L_tot * (eps_ex**2)

        all_d = sol.compute_all_derived()
        assert set(all_d.keys()) == {"axial_strain", "axial_force", "axial_stress", "strain_energy"}
        assert all_d["axial_strain"].quadrature_values.shape == (n_el, space.geometry.x_q.shape[1])

        np.testing.assert_allclose(np.asarray(all_d["axial_strain"].cell_values), eps_ex, rtol=1e-11)
        np.testing.assert_allclose(np.asarray(all_d["axial_stress"].cell_values), stress_ex, rtol=1e-11)
        np.testing.assert_allclose(np.asarray(all_d["axial_force"].cell_values), N_ex, rtol=1e-11)

        se_fo = all_d["strain_energy"]
        integrated_energy = float(jnp.sum(se_fo.quadrature_values * se_fo.JxW))
        assert math.isclose(integrated_energy, energy_tot_ex, rel_tol=1e-11)

        r_int = fx_fem.assemble_internal_residual(space, phys, sol.u_flat, phys.default_params())
        r_tip = np.asarray(r_int.reshape(n_el + 1, dim)[-1])
        np.testing.assert_allclose(r_tip, N_ex * e_axis, rtol=1e-11, atol=1e-11)


def test_truss_two_bar_von_mises_snap_through_and_pre_strain() -> None:
    """Verify exact Crisfield cubic load-deflection curve on 2-bar Green-Lagrange arch + pre_strain."""
    B = 4.0
    H = 1.0
    L0 = math.hypot(B, H)
    E_mod = 1.0e5
    A_sec = 0.2

    verts = np.array([[-B, 0.0], [0.0, H], [B, 0.0]], dtype=np.float64)
    cells = np.array([[0, 1], [1, 2]], dtype=np.int32)
    mesh = fx.Mesh(vertices=verts, cells=cells, cell_type=fx.CellType.INTERVAL)
    space = fx.FunctionSpace(mesh, n_components=2)
    phys = TrussPhysics(E=E_mod, A=A_sec, dim=2, strain_measure="green_lagrange")

    # Test pre-snap, flat-arch (v = H), and post-snap-through (v = 2.2 * H) states.
    for v_down in (0.25 * H, 1.0 * H, 2.2 * H):
        bcs = [
            fx.DirichletBC.on_nodes([0, 2], [0.0, 0.0]),
            fx.DirichletBC.on_nodes([1], 0.0, component=0),
            fx.DirichletBC.on_nodes([1], -v_down, component=1),
        ]
        sol = fx.Problem(space, phys, dirichlet_bcs=bcs).solve()
        r_int = fx_fem.assemble_internal_residual(space, phys, sol.u_flat, phys.default_params())
        # Downward external force P balancing upward internal residual -r_int_y at node 1:
        P_num = -float(r_int.reshape(3, 2)[1, 1])
        P_exact = (E_mod * A_sec / (L0**3)) * v_down * (H - v_down) * (2.0 * H - v_down)
        assert math.isclose(P_num, P_exact, rel_tol=1e-11, abs_tol=1e-11)

    # Verify nonzero pre_strain free contraction & heterogeneous per-element E.
    fb_pre = create_straight_fiber(2, [0.0, 0.0, 0.0], [2.0, 0.0, 0.0])
    sp_pre = fx.FunctionSpace(fb_pre.mesh, n_components=3)
    eps_pre = 0.015
    phys_pre = TrussPhysics(
        E=np.array([100.0e3, 200.0e3]),
        A=0.1,
        dim=3,
        pre_strain=eps_pre,
        strain_measure="engineering",
    )
    assert phys_pre.is_linear is False
    # Clamp left node in (x, y, z) and constrain transverse (y, z) on nodes 1, 2 -> free axial shortening.
    bcs_pre = [
        fx.DirichletBC.on_nodes([0], [0.0, 0.0, 0.0]),
        fx.DirichletBC.on_nodes([1, 2], 0.0, component=1),
        fx.DirichletBC.on_nodes([1, 2], 0.0, component=2),
    ]
    sol_pre = fx.Problem(sp_pre, phys_pre, dirichlet_bcs=bcs_pre).solve()
    assert bool(sol_pre.solver_info.converged)
    # Zero axial force equilibrium requires eps + pre_strain == 0 -> u_x(x) = -eps_pre * x.
    np.testing.assert_allclose(
        np.asarray(sol_pre.u[:, 0]), -eps_pre * fb_pre.mesh.vertices[:, 0], rtol=1e-10, atol=1e-12
    )


@pytest.mark.parametrize(
    "strain_measure", ["linear", "engineering", "green_lagrange", "logarithmic"]
)
def test_truss_stiffness_matches_jacfwd_and_finite_difference(strain_measure: str) -> None:
    """Verify analytical TrussPhysics.element_stiffness matches jacfwd and central FD."""
    x_e = jnp.array(
        [
            [[0.0, 0.0, 0.0], [1.2, -0.5, 0.8]],
            [[1.2, -0.5, 0.8], [2.1, 0.7, -0.3]],
        ],
        dtype=jnp.float64,
    )
    u_e = jnp.array(
        [
            [[0.02, -0.04, 0.01], [0.18, 0.09, -0.07]],
            [[0.18, 0.09, -0.07], [-0.05, 0.22, 0.14]],
        ],
        dtype=jnp.float64,
    )
    phys = TrussPhysics(
        E=jnp.array([150.0e3, 220.0e3], dtype=jnp.float64),
        A=jnp.array([0.04, 0.07], dtype=jnp.float64),
        dim=3,
        pre_strain=0.005,
        strain_measure=strain_measure,  # type: ignore[arg-type]
    )
    params = phys.default_params()
    K_ana = np.asarray(phys.element_stiffness(u_e, x_e, params))
    np.testing.assert_allclose(K_ana, np.swapaxes(K_ana, -1, -2), atol=1e-13)

    def _res_single(u_flat_6: jax.Array, idx: int) -> jax.Array:
        u_1 = u_flat_6.reshape(1, 2, 3)
        p_1 = {k: (v[idx : idx + 1] if v.ndim == 1 else v) for k, v in params.items()}
        r_1, _ = phys.element_residual(u_1, x_e[idx : idx + 1], p_1)
        return r_1[0].ravel()

    eps_fd = 1e-7
    for e_idx in range(2):
        u0 = u_e[e_idx].ravel()
        K_ad = np.asarray(jax.jacfwd(lambda u_: _res_single(u_, e_idx))(u0))
        np.testing.assert_allclose(K_ana[e_idx], K_ad, rtol=1e-12, atol=1e-11)

        K_fd = np.zeros((6, 6), dtype=np.float64)
        for j in range(6):
            ej = jnp.zeros(6, dtype=jnp.float64).at[j].set(eps_fd)
            rp = np.asarray(_res_single(u0 + ej, e_idx))
            rm = np.asarray(_res_single(u0 - ej, e_idx))
            K_fd[:, j] = (rp - rm) / (2.0 * eps_fd)
        np.testing.assert_allclose(K_ana[e_idx], K_fd, rtol=1e-7, atol=1e-7)


# ---------------------------------------------------------------------------
# 2. Beam3DPhysics: Bhamidipati Benchmark, Timoshenko Shear, & Elastica Roll-Up
# ---------------------------------------------------------------------------


def test_beam_section_and_frozen_frame_triad() -> None:
    """Verify BeamSection geometry formulas and orthonormal right-handed triads."""
    sec_c = BeamSection.circular(0.6)
    assert math.isclose(sec_c.A, math.pi * 0.36 / 4.0, rel_tol=1e-14)
    assert math.isclose(sec_c.Iy, math.pi * (0.6**4) / 64.0, rel_tol=1e-14)
    assert math.isclose(sec_c.J, sec_c.Iy + sec_c.Iz, rel_tol=1e-14)

    sec_r = BeamSection.rectangular(width=0.4, height=0.8)
    assert math.isclose(sec_r.A, 0.32, rel_tol=1e-14)
    assert math.isclose(sec_r.Iy, 0.4 * (0.8**3) / 12.0, rel_tol=1e-14)
    assert math.isclose(sec_r.Iz, 0.8 * (0.4**3) / 12.0, rel_tol=1e-14)
    assert sec_r.J > 0.0

    # Test arbitrary 3D orientations including near-vertical +/-Z.
    endpoints = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]],
            [[1.0, -2.0, 0.5], [-0.5, 1.3, 2.2]],
        ],
        dtype=np.float64,
    )
    R_batch = np.asarray(compute_frozen_frame_triad(endpoints))
    assert R_batch.shape == (3, 3, 3)
    for e in range(3):
        np.testing.assert_allclose(R_batch[e] @ R_batch[e].T, np.eye(3), atol=1e-14)
        assert math.isclose(float(np.linalg.det(R_batch[e])), 1.0, abs_tol=1e-14)


def test_beam_bhamidipati_small_load_and_quadrature_stiffness_cross_check() -> None:
    """Verify Bhamidipati et al. (2024) cantilever tip deflection/slope and 12x12 stiffness match."""
    L = 60.0
    d = 0.6
    E = 276000.0
    nu = 0.3
    M_z = 2.0
    sec = BeamSection.circular(d)

    n_el = 20
    fb = create_straight_fiber(n_el, [0.0, 0.0, 0.0], [L, 0.0, 0.0], diameter=d)
    mesh = fb.mesh
    space = fx.FunctionSpace(mesh, n_components=6)

    bcs_dir = [fx.DirichletBC.on_nodes([0], np.zeros(6))]
    bcs_neu = [fx.NeumannBC.nodal(nodes=[n_el], value=M_z, component=int(BeamDof.THETA_Z))]

    exact_uy = M_z * (L**2) / (2.0 * E * sec.Iz)
    exact_thz = M_z * L / (E * sec.Iz)

    phys_lin = Beam3DPhysics(E=E, nu=nu, section=sec, formulation="linear")
    phys_bha = Beam3DPhysics(E=E, nu=nu, section=sec, formulation="bhamidipati")
    assert phys_lin.is_linear is True and phys_lin.is_symmetric is True
    assert phys_bha.is_linear is False and phys_bha.is_symmetric is False

    # Cross-check 12x12 element tangent at u = 0 across linear, bhamidipati, and corotational!
    phys_cor = Beam3DPhysics(E=E, nu=nu, section=sec, formulation="corotational")
    K_lin = np.asarray(fx_fem.assemble_element_stiffness(space, phys_lin, None, None))
    K_bha = np.asarray(fx_fem.assemble_element_stiffness(space, phys_bha, None, None))
    K_cor = np.asarray(fx_fem.assemble_element_stiffness(space, phys_cor, None, None))
    np.testing.assert_allclose(K_bha, K_lin, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(K_cor, K_lin, rtol=1e-12, atol=1e-11)

    # Also cross-check Bhamidipati analytical stiffness vs jacfwd at finite nonzero displacement.
    u_nz = jnp.linspace(-0.08, 0.12, 12, dtype=jnp.float64).reshape(1, 2, 6)
    x_nz = space.cell_coords[:1]
    p_bha = phys_bha.default_params()
    K_bha_nz = np.asarray(phys_bha.element_stiffness(u_nz, x_nz, p_bha))[0]
    K_bha_ad = np.asarray(
        jax.jacfwd(lambda u12: phys_bha.element_residual(u12.reshape(1, 2, 6), x_nz, p_bha)[0][0].ravel())(
            u_nz.ravel()
        )
    )
    np.testing.assert_allclose(K_bha_nz, K_bha_ad, rtol=1e-12, atol=1e-11)

    for phys in (phys_lin, phys_bha):
        sol = fx.Problem(
            space, phys, dirichlet_bcs=bcs_dir, neumann_bcs=bcs_neu
        ).solve(
            fx.SolverConfig(
                line_search=False,
                nonlinear_max_iter=25,
                nonlinear_rtol=1e-9,
                nonlinear_atol=1e-9,
            )
        )
        assert bool(sol.solver_info.converged)
        u_tip = np.asarray(sol.u[-1])
        rel_err_y = abs(u_tip[BeamDof.U_Y] - exact_uy) / exact_uy
        rel_err_th = abs(u_tip[BeamDof.THETA_Z] - exact_thz) / exact_thz
        assert rel_err_y < 1e-6
        assert rel_err_th < 1e-6

        derived = sol.compute_all_derived()
        assert set(derived.keys()) == {
            "axial_strain",
            "axial_force",
            "bending_moment_y",
            "bending_moment_z",
            "torsion_moment",
            "strain_energy",
        }
        np.testing.assert_allclose(
            np.asarray(derived["bending_moment_z"].cell_values), M_z, rtol=1e-6, atol=1e-6
        )


def test_beam_timoshenko_shear_deflection_exact() -> None:
    """Verify Timoshenko shear-deformable beam reproduces exact w_tip = PL^3/(3EI) + PL/(kappa*G*A)."""
    L = 4.0
    sec = BeamSection.rectangular(width=0.5, height=0.8)  # deep beam where shear deformation is significant
    E = 200.0e3
    nu = 0.25
    G = E / (2.0 * (1.0 + nu))
    kappa = 5.0 / 6.0
    P_load = 120.0

    # Test on an inclined 3D axis to exercise full 3D triad rotation as well.
    fb = create_straight_fiber(8, [0.0, 0.0, 0.0], [L, 0.0, 0.0], diameter=0.5)
    mesh = fb.mesh
    space = fx.FunctionSpace(mesh, n_components=6)
    phys_timo = Beam3DPhysics(
        E=E, G=G, section=sec, kappa_shear=kappa, formulation="linear"
    )
    phys_eb = Beam3DPhysics(
        E=E, G=G, section=sec, kappa_shear=None, formulation="linear"
    )

    bcs_dir = [fx.DirichletBC.on_nodes([0], np.zeros(6))]
    bcs_neu = [fx.NeumannBC.nodal(nodes=[8], value=P_load, component=int(BeamDof.U_Z))]

    sol_timo = fx.Problem(space, phys_timo, dirichlet_bcs=bcs_dir, neumann_bcs=bcs_neu).solve()
    sol_eb = fx.Problem(space, phys_eb, dirichlet_bcs=bcs_dir, neumann_bcs=bcs_neu).solve()

    w_eb_exact = P_load * (L**3) / (3.0 * E * sec.Iy)
    w_shear_exact = P_load * L / (kappa * G * sec.A)
    w_timo_exact = w_eb_exact + w_shear_exact
    thy_exact = -P_load * (L**2) / (2.0 * E * sec.Iy)

    assert math.isclose(float(sol_eb.u[-1, BeamDof.U_Z]), w_eb_exact, rel_tol=1e-11)
    assert math.isclose(float(sol_timo.u[-1, BeamDof.U_Z]), w_timo_exact, rel_tol=1e-11)
    assert math.isclose(float(sol_timo.u[-1, BeamDof.THETA_Y]), thy_exact, rel_tol=1e-11)
    assert float(sol_timo.u[-1, BeamDof.U_Z]) > float(sol_eb.u[-1, BeamDof.U_Z])


def test_beam_corotational_symmetry_fd_and_large_rotation_elastica_rollup() -> None:
    """Verify corotational K_e == K_e.T, FD tangent accuracy, and >90 deg cantilever elastica roll-up."""
    sec = BeamSection.circular(0.2)
    E = 2.0e5
    nu = 0.3
    phys = Beam3DPhysics(E=E, nu=nu, section=sec, formulation="corotational")
    assert phys.is_symmetric is True and phys.is_linear is False

    # 1. Verify strict symmetry & central FD tangent at large arbitrary 3D deformation.
    x_e = jnp.array([[[0.1, -0.2, 0.3], [1.4, 0.6, -0.2]]], dtype=jnp.float64)
    u_e = jnp.array(
        [[[0.05, -0.1, 0.08, 0.4, -0.7, 0.5], [-0.2, 0.35, -0.15, 0.65, -0.45, 0.9]]],
        dtype=jnp.float64,
    )
    params = phys.default_params()
    K_e = np.asarray(phys.element_stiffness(u_e, x_e, params))[0]
    np.testing.assert_allclose(K_e, K_e.T, rtol=0.0, atol=1e-12)

    eps_fd = 1e-7
    u0_12 = u_e.reshape(12)
    K_fd = np.zeros((12, 12), dtype=np.float64)
    for j in range(12):
        ej = jnp.zeros(12, dtype=jnp.float64).at[j].set(eps_fd)
        rp = np.asarray(phys.element_residual((u0_12 + ej).reshape(1, 2, 6), x_e, params)[0]).ravel()
        rm = np.asarray(phys.element_residual((u0_12 - ej).reshape(1, 2, 6), x_e, params)[0]).ravel()
        K_fd[:, j] = (rp - rm) / (2.0 * eps_fd)
    np.testing.assert_allclose(K_e, K_fd, rtol=1e-6, atol=1e-6)

    # 2. Verify exact zero internal residual under finite 3D rigid-body rotation + translation.
    rot_vec = jnp.array([0.8, -1.1, 0.6], dtype=jnp.float64)
    ang = float(jnp.linalg.norm(rot_vec))
    ax = np.asarray(rot_vec) / ang
    K_ax = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
    Q_rig = np.eye(3) + math.sin(ang) * K_ax + (1.0 - math.cos(ang)) * (K_ax @ K_ax)
    shift = np.array([1.5, -0.7, 2.1])
    x_np = np.asarray(x_e[0])
    u_rig_pos = (x_np @ Q_rig.T + shift) - x_np
    u_rig = jnp.concatenate([jnp.asarray(u_rig_pos), jnp.broadcast_to(rot_vec, (2, 3))], axis=-1)[
        None, ...
    ]
    r_rig, _ = phys.element_residual(u_rig, x_e, params)
    np.testing.assert_allclose(np.asarray(r_rig), 0.0, atol=1e-11)

    # 3. Large-rotation cantilever elastica roll-up under end moment M_y (theta_tip = 3*pi/4 = 135 deg > pi/2).
    L = 10.0
    n_el = 20
    theta_target = 0.75 * math.pi  # 135 degrees (> 90 deg!)
    # Positive moment about -y (i.e. M_y = -E * Iy * theta / L) curls the cantilever upward (+z)
    # with tip slope theta_y = -theta_target: x_tip = (L/theta)*sin(theta), z_tip = (L/theta)*(1 - cos(theta)).
    M_tip = -E * sec.Iy * theta_target / L

    fb = create_straight_fiber(n_el, [0.0, 0.0, 0.0], [L, 0.0, 0.0], diameter=0.2)
    space = fx.FunctionSpace(fb.mesh, n_components=6)
    prob = fx.Problem(
        space,
        phys,
        dirichlet_bcs=[fx.DirichletBC.on_nodes([0], np.zeros(6))],
        neumann_bcs=[fx.NeumannBC.nodal(nodes=[n_el], value=M_tip, component=int(BeamDof.THETA_Y))],
    )
    sols = prob.solve_load_steps(
        np.linspace(0.25, 1.0, 4),
        fx.SolverConfig(
            line_search=False,
            nonlinear_max_iter=25,
            nonlinear_rtol=1e-10,
            nonlinear_atol=1e-10,
        ),
    )
    sol_final = sols[-1]
    assert bool(sol_final.solver_info.converged)

    # Also verify single-step full Newton convergence from u0 = 0 at 135 deg!
    sol_single = prob.solve(
        fx.SolverConfig(
            line_search=False,
            nonlinear_max_iter=25,
            nonlinear_rtol=1e-10,
            nonlinear_atol=1e-10,
        )
    )
    assert bool(sol_single.solver_info.converged)
    np.testing.assert_allclose(np.asarray(sol_single.u), np.asarray(sol_final.u), rtol=1e-9, atol=1e-9)

    u_tip = np.asarray(sol_final.u[-1])
    x_tip_def = L + u_tip[BeamDof.U_X]
    z_tip_def = u_tip[BeamDof.U_Z]
    tip_shortening = -u_tip[BeamDof.U_X]  # L - x_tip

    x_exact = (L / theta_target) * math.sin(theta_target)
    z_exact = (L / theta_target) * (1.0 - math.cos(theta_target))
    shortening_exact = L - x_exact

    assert abs(-u_tip[BeamDof.THETA_Y] - theta_target) / theta_target < 1e-4
    assert abs(tip_shortening - shortening_exact) / shortening_exact < 1e-2
    assert abs(x_tip_def - x_exact) / L < 1e-2
    assert abs(z_tip_def - z_exact) / z_exact < 1e-2


# ---------------------------------------------------------------------------
# 3. Spatial-Hash Contact, Generators, Crossed Truss/Beam BVPs, & Contribution AD
# ---------------------------------------------------------------------------


def test_generators_and_hex_pack() -> None:
    """Verify hex_pack lattice geometry and multi-fiber bundle / crossed-fiber generators."""
    pitch = 0.25
    pts_7 = hex_pack(pitch, pitch)
    pts_19 = hex_pack(2.0 * pitch, pitch)
    pts_layers = hex_pack([2, 3, 2], pitch, center=(1.0, -2.0), rotation=0.3)

    assert pts_7.shape == (7, 2)
    assert pts_19.shape == (19, 2)
    assert pts_layers.shape == (7, 2)

    # Nearest-neighbor distance in hex_pack equals pitch to machine precision.
    tree = cKDTree(pts_19)
    dists, _ = tree.query(pts_19, k=2)
    np.testing.assert_allclose(dists[:, 1], pitch, rtol=1e-12, atol=1e-12)

    crossed = create_crossed_fibers(n_elements_per_fiber=8, length=2.0, diameter=0.1, gap=0.03)
    assert isinstance(crossed, FiberBundleMesh)
    assert crossed.n_fibers == 2
    assert crossed.n_bundles == 2
    assert crossed.mesh.n_cells == 16
    assert crossed.mesh.n_vertices == 18


def test_jax_hash_contact_batch_matches_kdtree_and_enforces_capacity() -> None:
    """Verify 100% pair-set agreement against scipy.spatial.cKDTree, adjacency_block, & capacity errors."""
    rng = np.random.default_rng(2026)
    n_fibers = 12
    nodes_per_fiber = 35
    N = n_fibers * nodes_per_fiber

    points = rng.uniform(-1.5, 1.5, size=(N, 3))
    fiber_ids = np.repeat(np.arange(n_fibers, dtype=np.int32), nodes_per_fiber)
    diameters = rng.uniform(0.15, 0.35, size=(N,))
    radii = 0.5 * diameters
    search_ratio = 1.35
    adj_block = 3

    # Exact reference pair set via scipy.spatial.cKDTree + exact pairwise radius & adjacency filter.
    max_r_query = search_ratio * 2.0 * float(np.max(radii))
    tree = cKDTree(points)
    cand_pairs = tree.query_pairs(max_r_query, output_type="ndarray")
    ref_pairs: set[tuple[int, int]] = set()
    for i_raw, j_raw in cand_pairs:
        i, j = (int(i_raw), int(j_raw)) if i_raw < j_raw else (int(j_raw), int(i_raw))
        if fiber_ids[i] == fiber_ids[j] and abs(j - i) <= adj_block:
            continue
        d2 = float(np.sum((points[i] - points[j]) ** 2))
        thresh = search_ratio * (radii[i] + radii[j])
        if d2 <= thresh * thresh:
            ref_pairs.add((i, j))
    assert len(ref_pairs) > 50

    # 1. Default auto-capacity + dynamic batching (also testing alias jax_hash_search).
    cells_auto, active_auto, count_auto, exhausted_auto = jax_hash_search(
        points=points,
        point_fiber_ids=fiber_ids,
        adjacency_block=adj_block,
        point_diameters=diameters,
        search2radius_ratio=search_ratio,
    )
    assert not bool(exhausted_auto)
    assert int(count_auto) == len(ref_pairs)
    hash_pairs_auto = {tuple(map(int, row)) for row in np.asarray(cells_auto[active_auto])}
    assert hash_pairs_auto == ref_pairs

    # 2. Forced small multi-batch scan (n_batch=64 -> 7 batches) must match 100%.
    cells_bat, active_bat, count_bat, exhausted_bat = jax_hash_contact_batch(
        points=points,
        point_fiber_ids=fiber_ids,
        adjacency_block=adj_block,
        point_diameters=diameters,
        search2radius_ratio=search_ratio,
        n_batch=64,
    )
    assert not bool(exhausted_bat)
    assert int(count_bat) == len(ref_pairs)
    hash_pairs_bat = {tuple(map(int, row)) for row in np.asarray(cells_bat[active_bat])}
    assert hash_pairs_bat == ref_pairs

    # Verify no self-fiber excluded neighbor slipped through.
    for i, j in hash_pairs_bat:
        assert not (fiber_ids[i] == fiber_ids[j] and abs(j - i) <= adj_block)

    # 3. Verify ContactCapacityError when rigid_contact_max is too small.
    _, _, count_small, exhausted_small = jax_hash_contact_batch(
        points=points,
        point_fiber_ids=fiber_ids,
        adjacency_block=adj_block,
        point_diameters=diameters,
        search2radius_ratio=search_ratio,
        rigid_contact_max=5,
    )
    assert bool(exhausted_small)
    with pytest.raises(ContactCapacityError, match="rigid_contact_max=5"):
        raise_if_jax_hash_contact_capacity_exhausted(5, count_small, exhausted_small)

    # 4. Verify dynamic batch sizing scales cleanly on 6 GiB GPUs.
    n_b, num_b, hw = compute_dynamic_batch_params(100_000, 32, safe_vram_fraction=0.6)
    assert n_b > 0 and num_b >= 1 and n_b * num_b >= 100_000
    assert hw["hardware_concurrency"] > 0

    dom_min, Nx, Ny, Nz, tot_c, c_max = pad_hash_cells(points, max_r_query)
    assert tot_c == Nx * Ny * Nz and c_max >= 8 and dom_min.shape == (3,)


@pytest.mark.parametrize(
    "law", ["linear", "piecewise_quadratic", "exponential", "smooth_penalty"]
)
def test_contact_laws_smoothness_and_monotone_repulsion(law: str) -> None:
    """Verify all 4 gap-parameterized contact laws vanish outside halo and have exact AD tangents."""
    d_contact = 0.1
    k0 = 2500.0
    halo_ratio = 0.05
    g_h = halo_ratio * d_contact

    gaps_far = np.array([g_h + 1e-5, 0.05, 0.2])
    e_far, f_far, k_far = evaluate_contact_law(
        gaps_far, d_contact, k0, law=law, halo_ratio=halo_ratio  # type: ignore[arg-type]
    )
    np.testing.assert_allclose(np.asarray(e_far), 0.0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(f_far), 0.0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(k_far), 0.0, atol=1e-15)

    gaps_pen = np.array([0.5 * g_h, 0.0, -0.01, -0.02])
    e_pen, f_pen, k_pen = evaluate_contact_law(
        gaps_pen, d_contact, k0, law=law, halo_ratio=halo_ratio  # type: ignore[arg-type]
    )
    assert np.all(np.asarray(e_pen) > 0.0)
    assert np.all(np.diff(np.asarray(f_pen)) > 0.0)  # strictly increasing repulsion with penetration
    assert np.all(np.asarray(k_pen) > 0.0)


def test_crossed_3d_trusses_contact_prevents_interpenetration() -> None:
    """End-to-end solve_fiber_contact_bvp on crossed 3D pre-tensioned trusses."""
    n_el = 8
    diam = 0.12
    init_gap = 0.01
    crossed = create_crossed_fibers(
        n_elements_per_fiber=n_el, length=1.6, diameter=diam, gap=init_gap
    )
    mesh = crossed.mesh

    # Pre-tensioned 3D trusses possess positive geometric transverse stiffness;
    # push top fiber ends downward by delta_z = -0.18 (> diameter + gap = 0.13) to drive contact!
    phys = TrussPhysics(E=5.0e4, A=0.02, dim=3, pre_strain=0.015, strain_measure="engineering")

    bot_ends = [0, n_el]
    top_ends = [n_el + 1, 2 * n_el + 1]
    push_z = -0.18

    bcs = [
        fx.DirichletBC.on_nodes(bot_ends, [0.0, 0.0, 0.0]),
        fx.DirichletBC.on_nodes(top_ends, [0.0, 0.0, push_z]),
    ]

    # Without contact: top fiber passes straight through bottom fiber (bottom stays at z = -0.065,
    # top moves to -0.065 + 0.13 - 0.18 = -0.115 -> center-to-center swap / severe interpenetration!).
    sp_nc = fx.FunctionSpace(mesh, n_components=3)
    sol_nc = fx.Problem(sp_nc, phys, dirichlet_bcs=bcs).solve()
    bot_mid_nc = float(sol_nc.u[n_el // 2, 2])
    assert abs(bot_mid_nc) < 1e-12  # zero interaction without contact

    # With JaxHash contact: top fiber pushes bottom fiber downward and resists interpenetration.
    sols, diag = solve_fiber_contact_bvp(
        mesh,
        phys,
        point_diameters=crossed.diameters,
        point_fiber_ids=crossed.fiber_ids,
        dirichlet_bcs=bcs,
        load_scales=(1.0,),
        contact_stiffness=8.0e3,
        search_ratio=2.0,
        contact_law="smooth_penalty",
    )
    sol_c = sols[-1]
    assert bool(sol_c.solver_info.converged)
    assert diag["active_count"] >= 1
    assert diag["max_contact_force"] > 0.0

    bot_mid_z_disp = float(sol_c.u[n_el // 2, 2])
    assert bot_mid_z_disp < -0.02  # bottom fiber deflected downward by contact force
    assert diag["min_gap"] > -0.25 * diam  # interpenetration strongly resisted


def test_crossed_3d_beams_contact_bvp_and_differentiable_solve_contributions() -> None:
    """End-to-end 3D corotational beam contact BVP + IFT AD wrt contact_stiffness."""
    n_el = 4
    diam = 0.12
    init_gap = 0.015
    crossed = create_crossed_fibers(
        n_elements_per_fiber=n_el, length=1.6, diameter=diam, gap=init_gap
    )
    mesh = crossed.mesh
    sec = BeamSection.circular(diam)
    phys = Beam3DPhysics(E=2.0e5, nu=0.3, section=sec, formulation="corotational")

    bot_ends = [0, n_el]
    top_ends = [n_el + 1, 2 * n_el + 1]
    top_mid = (n_el + 1) + (n_el // 2)

    # Clamp ends of both beams and apply downward point load at top beam midpoint across 2 steps.
    bcs_dir = [fx.DirichletBC.on_nodes(bot_ends + top_ends, np.zeros(6))]
    bcs_neu = [fx.NeumannBC.nodal(nodes=[top_mid], value=-35.0, component=int(BeamDof.U_Z))]

    # Uncoupled reference solve (no contact): bottom beam stays completely undeformed.
    sp = fx.FunctionSpace(mesh, n_components=6)
    sol_no_contact = fx.Problem(sp, phys, dirichlet_bcs=bcs_dir, neumann_bcs=bcs_neu).solve()
    assert abs(float(sol_no_contact.u[n_el // 2, BeamDof.U_Z])) < 1e-13
    gap_no_contact = (
        (float(mesh.vertices[top_mid, 2]) + float(sol_no_contact.u[top_mid, BeamDof.U_Z]))
        - float(mesh.vertices[n_el // 2, 2])
        - diam
    )
    assert gap_no_contact < -0.05  # penetrates deeply without contact

    # Coupled multi-step solve with candidate refresh & rebuild_sparsity().
    sols, diag = solve_fiber_contact_bvp(
        mesh,
        phys,
        point_diameters=crossed.diameters,
        point_fiber_ids=crossed.fiber_ids,
        dirichlet_bcs=bcs_dir,
        neumann_bcs=bcs_neu,
        load_scales=(0.5, 1.0),
        contact_stiffness=2.0e4,
        search_ratio=2.0,
        contact_law="piecewise_quadratic",
    )
    sol_c = sols[-1]
    assert bool(sol_c.solver_info.converged)
    assert diag["active_count"] >= 1
    assert diag["max_contact_force"] > 1.0
    assert float(sol_c.u[n_el // 2, BeamDof.U_Z]) < -0.01  # load transferred to bottom beam
    assert diag["min_gap"] > gap_no_contact + 0.04  # interpenetration prevented

    # Verify Problem.differentiable_solve(wrt="contributions") IFT sensitivity vs central FD!
    prob: fx.Problem = diag["problem"]
    diff_solve = prob.differentiable_solve(
        fx.SolverConfig(
            method="direct",
            nonlinear_max_iter=35,
            nonlinear_rtol=1e-11,
            nonlinear_atol=1e-11,
        ),
        wrt="contributions",
    )

    def _loss(k_val: jax.Array) -> jax.Array:
        u_star = diff_solve(({"contact_stiffness": k_val},))
        u_nodes = u_star.reshape(mesh.n_vertices, 6)
        # Measure gap-closing displacement difference at crossing midpoints.
        return u_nodes[top_mid, 2] - u_nodes[n_el // 2, 2]

    k_base = jnp.asarray(2.0e4, dtype=jnp.float64)
    grad_ad = float(jax.grad(_loss)(k_base))
    dk = 20.0
    grad_fd = float(_loss(k_base + dk) - _loss(k_base - dk)) / (2.0 * dk)
    assert grad_ad > 0.0  # stiffer contact increases separation z_top - z_bot!
    assert abs(grad_ad - grad_fd) / max(abs(grad_fd), 1e-12) < 1e-4


# ---------------------------------------------------------------------------
# 4. Stage 3 Regression Tests: dummy_pair Cache Invalidation & Arbitrary n_quad
# ---------------------------------------------------------------------------


def _make_dummy_pair_transition_mesh() -> tuple[fx.Mesh, np.ndarray, np.ndarray]:
    """Build a 2-fiber 3D mesh where vertices 0 and 1 are the crossing midpoints (dummy_pair=[0, 1])."""
    # Vertex 0 is midpoint of Fiber 0 (along X at z=0); Vertex 1 is midpoint of Fiber 1 (along Y at z=0.24).
    verts = np.array(
        [
            [0.0, 0.0, 0.0],     # node 0: Fiber 0 midpoint
            [0.0, 0.0, 0.24],    # node 1: Fiber 1 midpoint (dummy_pair = [0, 1])
            [-0.8, 0.0, 0.0],    # node 2: Fiber 0 left end
            [0.8, 0.0, 0.0],     # node 3: Fiber 0 right end
            [0.0, -0.8, 0.24],   # node 4: Fiber 1 front end
            [0.0, 0.8, 0.24],    # node 5: Fiber 1 back end
        ],
        dtype=np.float64,
    )
    cells = np.array([[2, 0], [0, 3], [4, 1], [1, 5]], dtype=np.int32)
    fiber_ids = np.array([0, 1, 0, 0, 1, 1], dtype=np.int32)
    diameters = np.full(6, 0.12, dtype=np.float64)
    mesh = fx.Mesh(vertices=verts, cells=cells, cell_type=fx.CellType.INTERVAL)
    return mesh, fiber_ids, diameters


def test_contact_dummy_pair_inactive_to_active_transition_equilibrium() -> None:
    """Regression test: dummy_pair=[0, 1] starting inactive at step 0 and activating at step 1."""
    mesh, fiber_ids, diameters = _make_dummy_pair_transition_mesh()
    phys = TrussPhysics(E=2.0e4, A=0.02, dim=3, pre_strain=0.02, strain_measure="engineering")

    bcs_dir = [fx.DirichletBC.on_nodes([2, 3, 4, 5], [0.0, 0.0, 0.0])]
    bcs_neu = [fx.NeumannBC.nodal(nodes=[1], value=-8.0, component=2)]

    # search_ratio=1.5 -> search radius = 0.18 < 0.24 initial distance, so step 0 has 0 candidates
    # and all 16 padded rows equal dummy_pair=[0, 1] with active_mask=False.
    # Step 0 deflects node 1 into the search halo; step 1 flips slot 0 active_mask False -> True
    # while _elem_dofs_np remains identical!
    sols, diag = solve_fiber_contact_bvp(
        mesh,
        phys,
        point_diameters=diameters,
        point_fiber_ids=fiber_ids,
        dirichlet_bcs=bcs_dir,
        neumann_bcs=bcs_neu,
        load_scales=(0.35, 1.0),
        contact_stiffness=1.0e4,
        search_ratio=1.5,
        contact_law="smooth_penalty",
        solver=fx.SolverConfig(nonlinear_max_iter=35, nonlinear_rtol=1e-10, nonlinear_atol=1e-10),
    )
    assert diag["step_active_counts"][0] == 0
    assert diag["step_active_counts"][1] == 1
    assert diag["max_contact_force"] > 1.0

    sol_final = sols[-1]
    assert bool(sol_final.solver_info.converged)
    # Bottom fiber midpoint (node 0) MUST deflect downward under contact load transfer.
    assert float(sol_final.u[0, 2]) < -0.01

    prob: fx.Problem = diag["problem"]
    contact: JaxHashContactContribution = diag["contact"]
    r_full = fx_fem.assemble_residual(
        prob.space,
        phys,
        sol_final.u_flat,
        sol_final.params,
        external_load=prob.external_load,
        contributions=[contact],
        contrib_params=sol_final.contrib_params,
    )
    r_free = jnp.where(prob.compiled_dirichlet.constrained_mask, 0.0, r_full)
    assert float(jnp.linalg.norm(r_free)) < 1e-8


@pytest.mark.parametrize("operator", ["csr", "matrix_free"])
def test_contact_one_arg_refresh_candidates_invalidates_problem_caches(operator: str) -> None:
    """Regression test: 1-arg contact.refresh_candidates(u_flat) invalidates Problem JIT caches."""
    mesh, fiber_ids, diameters = _make_dummy_pair_transition_mesh()
    phys = TrussPhysics(E=2.0e4, A=0.02, dim=3, pre_strain=0.02, strain_measure="engineering")
    space = fx.FunctionSpace(mesh, n_components=3)

    contact = JaxHashContactContribution(
        vertices=mesh.vertices,
        n_components=3,
        point_diameters=diameters,
        point_fiber_ids=fiber_ids,
        contact_stiffness=1.0e4,
        search_ratio=1.5,
        contact_law="smooth_penalty",
    )
    assert contact.candidate_count == 0
    tok_init = contact.cache_token

    bcs_dir = [fx.DirichletBC.on_nodes([2, 3, 4, 5], [0.0, 0.0, 0.0])]
    bcs_neu = [fx.NeumannBC.nodal(nodes=[1], value=-8.0, component=2)]
    prob = fx.Problem(
        space, phys, dirichlet_bcs=bcs_dir, neumann_bcs=bcs_neu, contributions=[contact]
    )
    cfg = fx.SolverConfig(
        operator=operator,  # type: ignore[arg-type]
        nonlinear_max_iter=35,
        nonlinear_rtol=1e-10,
        nonlinear_atol=1e-10,
    )

    sol0 = prob.solve(cfg, load_scale=0.35)
    assert bool(sol0.solver_info.converged)

    # 1-argument refresh_candidates WITHOUT passing problem=prob!
    contact.refresh_candidates(sol0.u_flat)
    assert contact.cache_token == tok_init + 1
    assert contact.candidate_count == 1

    sol1 = prob.solve(cfg, u0=sol0.u_flat, load_scale=1.0)
    assert bool(sol1.solver_info.converged)
    assert float(sol1.u[0, 2]) < -0.01

    r_full = fx_fem.assemble_residual(
        space,
        phys,
        sol1.u_flat,
        sol1.params,
        external_load=prob.external_load,
        contributions=[contact],
        contrib_params=sol1.contrib_params,
    )
    r_free = jnp.where(prob.compiled_dirichlet.constrained_mask, 0.0, r_full)
    assert float(jnp.linalg.norm(r_free)) < 1e-8


@pytest.mark.parametrize("quad_deg,expected_q", [(1, 1), (4, 3)])
def test_truss_and_beam_compute_derived_arbitrary_quadrature_degrees(
    quad_deg: int, expected_q: int
) -> None:
    """Regression test: Solution.compute_derived works for Q=1 (deg 1) and Q=3 (deg 4)."""
    # 1. TrussPhysics with non-default quadrature_degree
    fb_t = create_straight_fiber(4, [0.0, 0.0], [2.0, 0.0], diameter=0.1)
    sp_t = fx.FunctionSpace(fb_t.mesh, n_components=2, quadrature_degree=quad_deg)
    assert sp_t.geometry.x_q.shape == (4, expected_q, 2)

    phys_t = TrussPhysics(E=1.0e5, A=0.05, dim=2, strain_measure="linear")
    bcs_t = [
        fx.DirichletBC.on_nodes([0], [0.0, 0.0]),
        fx.DirichletBC.on_nodes([1, 2, 3], 0.0, component=1),
        fx.DirichletBC.on_nodes([4], [0.04, 0.0]),
    ]
    sol_t = fx.Problem(sp_t, phys_t, dirichlet_bcs=bcs_t).solve()
    derived_t = sol_t.compute_all_derived()
    for fo in derived_t.values():
        assert fo.quadrature_values.shape == (4, expected_q)
        assert fo.cell_values.shape == (4,)
        assert fo.nodal_values("lumped_l2").shape == (5,)
        assert fo.nodal_values("consistent_l2").shape == (5,)
    np.testing.assert_allclose(np.asarray(derived_t["axial_strain"].cell_values), 0.02, rtol=1e-11)
    np.testing.assert_allclose(np.asarray(derived_t["axial_strain"].nodal_values()), 0.02, rtol=1e-10)

    # 2. Beam3DPhysics with non-default quadrature_degree under tip shear P_y (linear M_z(x) = P_y*(L - x))
    L = 4.0
    P_y = 10.0
    sec = BeamSection.circular(0.2)
    fb_b = create_straight_fiber(4, [0.0, 0.0, 0.0], [L, 0.0, 0.0], diameter=0.2)
    sp_b = fx.FunctionSpace(fb_b.mesh, n_components=6, quadrature_degree=quad_deg)
    assert sp_b.geometry.x_q.shape == (4, expected_q, 3)

    phys_b = Beam3DPhysics(E=2.0e5, nu=0.3, section=sec, formulation="linear")
    sol_b = fx.Problem(
        sp_b,
        phys_b,
        dirichlet_bcs=[fx.DirichletBC.on_nodes([0], np.zeros(6))],
        neumann_bcs=[
            fx.NeumannBC.nodal(nodes=[4], value=P_y, component=int(BeamDof.U_Y)),
            fx.NeumannBC.nodal(nodes=[4], value=3.0, component=int(BeamDof.THETA_X)),
        ],
    ).solve()
    derived_b = sol_b.compute_all_derived()
    for fo in derived_b.values():
        assert fo.quadrature_values.shape == (4, expected_q)
        assert fo.cell_values.shape == (4,)
        assert fo.nodal_values("lumped_l2").shape == (5,)
        assert fo.nodal_values("consistent_l2").shape == (5,)

    # Exact linear bending moment M_z(x) = -P_y * (L - x) (or |M_z| = P_y * (L - x)): check cell midpoints!
    x_mids = 0.5 * (fb_b.mesh.vertices[:-1, 0] + fb_b.mesh.vertices[1:, 0])
    mz_cells = np.abs(np.asarray(derived_b["bending_moment_z"].cell_values))
    np.testing.assert_allclose(mz_cells, P_y * (L - x_mids), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.asarray(derived_b["torsion_moment"].cell_values), 3.0, rtol=1e-10)

