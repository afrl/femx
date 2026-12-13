"""Comprehensive unit, analytical benchmark, AD, and Problem.update_bcs tests for 1D structural physics."""

from __future__ import annotations

import ast
import importlib
import math
from pathlib import Path
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
import femx.fem as fx_fem
from femx.physics import (
    Beam3DPhysics,
    BeamDof,
    BeamFormulation,
    BeamSection,
    TrussPhysics,
    TrussStrainMeasure,
    beam_local_stiffness,
    compute_frozen_frame_triad,
)


def _line_mesh(
    n_elements: int,
    x0: Sequence[float] | np.ndarray,
    x1: Sequence[float] | np.ndarray,
) -> fx.Mesh:
    """Construct a straight 1D/2D/3D interval Mesh from x0 to x1 with n_elements cells."""
    p0 = np.asarray(x0, dtype=np.float64)
    p1 = np.asarray(x1, dtype=np.float64)
    s = np.linspace(0.0, 1.0, int(n_elements) + 1, dtype=np.float64)[:, None]
    vertices = (1.0 - s) * p0[None, :] + s * p1[None, :]
    idx = np.arange(int(n_elements), dtype=np.int32)
    cells = np.column_stack([idx, idx + 1])
    return fx.Mesh(vertices=vertices, cells=cells, cell_type=fx.CellType.INTERVAL, degree=1)


# ---------------------------------------------------------------------------
# 0. Breakout Boundary & Core FEA Physics-Neutrality Invariants
# ---------------------------------------------------------------------------


def test_structural_physics_exports_and_fiber_subpackage_removed() -> None:
    """Verify removed fiber subpackage is absent and general 1D structural symbols live in femx.physics & femx."""
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(".".join(("femx", "fiber")))

    for sym in (
        "TrussPhysics",
        "TrussStrainMeasure",
        "Beam3DPhysics",
        "BeamDof",
        "BeamFormulation",
        "BeamSection",
        "beam_local_stiffness",
        "compute_frozen_frame_triad",
    ):
        assert sym in fx.__all__
        assert hasattr(fx.physics, sym)
        assert getattr(fx, sym) is getattr(fx.physics, sym)

    # Confirm beam_local_stiffness is directly callable on scalar and batched inputs
    K_s = beam_local_stiffness(200e3, 80e3, 0.1, 1e-3, 1e-3, 2e-3, 1.5)
    assert K_s.shape == (12, 12)
    assert TrussStrainMeasure is not None and BeamFormulation is not None

    # Verify core FEA (src/femx/fem/*.py and src/femx/problem.py) has zero truss/beam references
    pkg_root = Path(fx.__file__).resolve().parent
    core_files = sorted((pkg_root / "fem").glob("*.py")) + [pkg_root / "problem.py"]
    forbidden = {"truss", "beam", "TrussPhysics", "Beam3DPhysics", "BeamSection", "BeamDof"}
    violations: list[str] = []
    for path in core_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(part in forbidden for part in alias.name.split(".")):
                        violations.append(f"{path.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if any(part in forbidden for part in (node.module or "").split(".")):
                    violations.append(f"{path.name}:{node.lineno} from {node.module}")
                for alias in node.names:
                    if alias.name in forbidden:
                        violations.append(f"{path.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.Name) and node.id in forbidden:
                violations.append(f"{path.name}:{node.lineno} Name {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in forbidden:
                violations.append(f"{path.name}:{node.lineno} Attribute .{node.attr}")
    assert not violations, "Core FEA references truss/beam:\n" + "\n".join(violations)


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

    mesh = _line_mesh(n_el, x0, x1)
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
    m_pre = _line_mesh(2, [0.0, 0.0, 0.0], [2.0, 0.0, 0.0])
    sp_pre = fx.FunctionSpace(m_pre, n_components=3)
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
        np.asarray(sol_pre.u[:, 0]), -eps_pre * m_pre.vertices[:, 0], rtol=1e-10, atol=1e-12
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
    mesh = _line_mesh(n_el, [0.0, 0.0, 0.0], [L, 0.0, 0.0])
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

    mesh = _line_mesh(8, [0.0, 0.0, 0.0], [L, 0.0, 0.0])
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
    M_tip = -E * sec.Iy * theta_target / L

    mesh = _line_mesh(n_el, [0.0, 0.0, 0.0], [L, 0.0, 0.0])
    space = fx.FunctionSpace(mesh, n_components=6)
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


@pytest.mark.parametrize("quad_deg,expected_q", [(1, 1), (4, 3)])
def test_truss_and_beam_compute_derived_arbitrary_quadrature_degrees(
    quad_deg: int, expected_q: int
) -> None:
    """Regression test: Solution.compute_derived works for Q=1 (deg 1) and Q=3 (deg 4)."""
    # 1. TrussPhysics with non-default quadrature_degree
    m_t = _line_mesh(4, [0.0, 0.0], [2.0, 0.0])
    sp_t = fx.FunctionSpace(m_t, n_components=2, quadrature_degree=quad_deg)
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
    m_b = _line_mesh(4, [0.0, 0.0, 0.0], [L, 0.0, 0.0])
    sp_b = fx.FunctionSpace(m_b, n_components=6, quadrature_degree=quad_deg)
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

    x_mids = 0.5 * (m_b.vertices[:-1, 0] + m_b.vertices[1:, 0])
    mz_cells = np.abs(np.asarray(derived_b["bending_moment_z"].cell_values))
    np.testing.assert_allclose(mz_cells, P_y * (L - x_mids), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.asarray(derived_b["torsion_moment"].cell_values), 3.0, rtol=1e-10)


# ---------------------------------------------------------------------------
# 3. Problem.update_bcs: Nonlinear JIT Cache Reuse, Linear Eviction, & Constraints
# ---------------------------------------------------------------------------


def test_problem_update_bcs_nonlinear_retains_fused_jit_and_matches_fresh_problem() -> None:
    """Verify Problem.update_bcs matches fresh Problem solves across nonlinear BC schedules with O(1) XLA compilation."""
    L = 5.0
    n_el = 8
    mesh = _line_mesh(n_el, [0.0, 0.0, 0.0], [L, 0.0, 0.0])
    space = fx.FunctionSpace(mesh, n_components=6)
    sec = BeamSection.circular(0.2)
    phys = Beam3DPhysics(E=1.5e5, nu=0.3, section=sec, formulation="corotational")
    cfg = fx.SolverConfig(
        method="direct",
        nonlinear_max_iter=30,
        nonlinear_rtol=1e-12,
        nonlinear_atol=1e-13,
    )

    # Step 0: homogeneous clamp at node 0 + tip shear load
    dir_0 = [fx.DirichletBC.on_nodes([0], np.zeros(6))]
    neu_0 = [fx.NeumannBC.nodal(nodes=[n_el], value=12.0, component=int(BeamDof.U_Y))]
    prob = fx.Problem(space, phys, dirichlet_bcs=dir_0, neumann_bcs=neu_0)
    sol_0 = prob.solve(cfg)

    nl_keys = [k for k in prob._jit_cache if isinstance(k, tuple) and k and k[0] == "nl_std_fused"]
    assert len(nl_keys) == 1
    fused_fn_0 = prob._jit_cache[nl_keys[0]]

    # Step 1: inhomogeneous Dirichlet rotation + updated Neumann load + explicit empty constraints=()
    dir_1 = [
        fx.DirichletBC.on_nodes([0], np.zeros(6)),
        fx.DirichletBC.on_nodes([n_el], 0.35, component=int(BeamDof.THETA_Z)),
    ]
    neu_1 = [fx.NeumannBC.nodal(nodes=[n_el], value=24.0, component=int(BeamDof.U_Y))]
    prob.update_bcs(dirichlet_bcs=dir_1, neumann_bcs=neu_1, constraints=())
    assert prob._jit_cache[nl_keys[0]] is fused_fn_0  # _fused_nl preserved without recompilation!

    sol_1 = prob.solve(cfg, u0=sol_0.u_flat)
    sol_1_ref = fx.Problem(space, phys, dirichlet_bcs=dir_1, neumann_bcs=neu_1).solve(
        cfg, u0=sol_0.u_flat
    )
    np.testing.assert_allclose(np.asarray(sol_1.u_flat), np.asarray(sol_1_ref.u_flat), rtol=1e-11, atol=1e-12)

    # Step 2: RELAX-style step removing Neumann loads (neumann_bcs=()) and adding body_force
    dir_2 = [
        fx.DirichletBC.on_nodes([0], np.zeros(6)),
        fx.DirichletBC.on_nodes([n_el], [0.0, 0.25, -0.10, 0.0, 0.0, 0.20]),
    ]
    bf_2 = np.array([0.0, -0.5, 0.2, 0.0, 0.0, 0.0], dtype=np.float64)
    prob.update_bcs(dirichlet_bcs=dir_2, neumann_bcs=(), body_force=bf_2)
    assert prob._jit_cache[nl_keys[0]] is fused_fn_0

    sol_2 = prob.solve(cfg, u0=sol_1.u_flat)
    sol_2_ref = fx.Problem(space, phys, dirichlet_bcs=dir_2, neumann_bcs=(), body_force=bf_2).solve(
        cfg, u0=sol_1.u_flat
    )
    np.testing.assert_allclose(np.asarray(sol_2.u_flat), np.asarray(sol_2_ref.u_flat), rtol=1e-11, atol=1e-12)


def test_problem_update_bcs_linear_operator_cache_learned_quad_and_constraints() -> None:
    """Verify Problem.update_bcs handles linear zero<->nonzero Dirichlet flips, learned quadrature, and constraints."""
    mesh = fx.unit_square_quad(3, 3)
    lq = fx.MockLearnedQuadrature(cell_type=fx.CellType.QUAD, degree=2)
    space = fx.FunctionSpace(mesh, n_components=1, quadrature=lq)
    phys = fx.HeatDiffusion(conductivity=2.0, dim=2)
    cfg = fx.SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14)

    # 1. Start with purely homogeneous Dirichlet BCs (_has_nonzero_dirichlet == False) + reuse_operator=True
    bcs_hom = [fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0)]
    nbc_a = [fx.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=5.0)]
    prob = fx.Problem(space, phys, dirichlet_bcs=bcs_hom, neumann_bcs=nbc_a, body_force=1.5)
    assert prob._has_nonzero_dirichlet is False

    sol_a = prob.solve(cfg, reuse_operator=True)
    assert len(prob._operator_cache) == 1

    # 2. Flip to inhomogeneous Dirichlet BCs (_has_nonzero_dirichlet False -> True) and update Neumann/body_force
    bcs_inhom = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=3.0),
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=11.0),
    ]
    nbc_b = [fx.NeumannBC.on_boundary(mesh, lambda x: x[:, 1] >= 1.0 - 1e-12, value=2.5)]
    prob.update_bcs(dirichlet_bcs=bcs_inhom, neumann_bcs=nbc_b, body_force=4.0)
    assert prob._has_nonzero_dirichlet is True
    assert len(prob._operator_cache) == 0
    assert not any(isinstance(k, tuple) and k and str(k[0]).startswith("lin_") for k in prob._jit_cache)

    qp = lq.default_params()
    sol_b = prob.solve(cfg, reuse_operator=True, quad_params=qp)
    sol_b_ref = fx.Problem(
        space, phys, dirichlet_bcs=bcs_inhom, neumann_bcs=nbc_b, body_force=4.0
    ).solve(cfg, quad_params=qp)
    np.testing.assert_allclose(np.asarray(sol_b.u_flat), np.asarray(sol_b_ref.u_flat), rtol=1e-11, atol=1e-12)

    # 3. Activate PeriodicBC via constraints=[pbc], then clear constraints=()
    pbc = fx.PeriodicBC.from_matching_boundaries(
        mesh,
        master_predicate=lambda x: x[:, 1] <= 1e-12,
        slave_predicate=lambda x: x[:, 1] >= 1.0 - 1e-12,
        shift=[0.0, 1.0],
        offset=0.0,
    )
    prob.update_bcs(neumann_bcs=(), body_force=None, constraints=[pbc])
    assert prob.constraint_system is not None
    sol_pbc = prob.solve(fx.SolverConfig(method="direct"))
    assert sol_pbc.l2_error(lambda x: 3.0 + 8.0 * x[:, 0]) < 1e-11

    prob.update_bcs(constraints=())
    assert prob.constraint_system is None
    sol_unconstrained = prob.solve(fx.SolverConfig(method="direct"))
    assert sol_unconstrained.l2_error(lambda x: 3.0 + 8.0 * x[:, 0]) < 1e-11


def test_periodic_bc_array_equality_and_update_bcs_linear_and_nonlinear() -> None:
    """Regression test: multi-node & array-offset PeriodicBC equality and Problem.update_bcs on linear & nonlinear BVPs."""
    # 1. Direct == / != array-safe equality checks across PeriodicBC, DirichletBC, NeumannBC, MultiPointConstraint
    pbc_s1 = fx.PeriodicBC(
        slave_nodes=np.array([4, 9, 14], dtype=np.int32),
        master_nodes=np.array([0, 5, 10], dtype=np.int32),
        components=(0,),
        offset=0.01,
    )
    pbc_s1_dup = fx.PeriodicBC(
        slave_nodes=np.array([4, 9, 14], dtype=np.int32),
        master_nodes=np.array([0, 5, 10], dtype=np.int32),
        components=(0,),
        offset=np.asarray(0.01),
    )
    pbc_s2 = fx.PeriodicBC(
        slave_nodes=np.array([4, 9, 14], dtype=np.int32),
        master_nodes=np.array([0, 5, 10], dtype=np.int32),
        components=(0,),
        offset=0.02,
    )
    pbc_v1 = fx.PeriodicBC(
        slave_nodes=np.array([4, 9, 14], dtype=np.int32),
        master_nodes=np.array([0, 5, 10], dtype=np.int32),
        components=(0, 1, 2),
        offset=np.array([0.02, -0.01, 0.005], dtype=np.float64),
    )
    pbc_v1_list = fx.PeriodicBC(
        slave_nodes=np.array([4, 9, 14], dtype=np.int32),
        master_nodes=np.array([0, 5, 10], dtype=np.int32),
        components=(0, 1, 2),
        offset=[0.02, -0.01, 0.005],  # type: ignore[arg-type]
    )
    pbc_v2 = fx.PeriodicBC(
        slave_nodes=np.array([4, 9, 14], dtype=np.int32),
        master_nodes=np.array([0, 5, 10], dtype=np.int32),
        components=(0, 1, 2),
        offset=np.array([0.03, -0.01, 0.005], dtype=np.float64),
    )
    assert pbc_s1 == pbc_s1_dup
    assert not (pbc_s1 != pbc_s1_dup)
    assert pbc_s1 != pbc_s2
    assert pbc_v1 == pbc_v1_list
    assert pbc_v1 != pbc_v2
    assert pbc_s1 != pbc_v1

    dbc1 = fx.DirichletBC.on_nodes([0, 2, 4], np.array([0.1, -0.2]))
    dbc2 = fx.DirichletBC.on_nodes([0, 2, 4], [0.1, -0.2])
    dbc3 = fx.DirichletBC.on_nodes([0, 2, 4], [0.1, 0.2])
    assert dbc1 == dbc2 and dbc1 != dbc3

    nbc1 = fx.NeumannBC.nodal([1, 3], np.array([2.0, 4.0]), component=0)
    nbc2 = fx.NeumannBC.nodal([1, 3], [2.0, 4.0], component=0)
    nbc3 = fx.NeumannBC.nodal([1, 3], [2.0, 5.0], component=0)
    assert nbc1 == nbc2 and nbc1 != nbc3

    mpc1 = fx.MultiPointConstraint(3, np.array([0, 1]), np.array([0.5, 0.5]), offset=0.01)  # type: ignore[arg-type]
    mpc2 = fx.MultiPointConstraint(3, (0, 1), (0.5, 0.5), offset=0.01)
    assert mpc1 == mpc2 and pbc_s1 != mpc1

    # 2. Linear 2D Problem.update_bcs with multi-node PeriodicBC (scalar & 2D vector array offsets)
    mesh2 = fx.unit_square_quad(3, 3)
    space2 = fx.FunctionSpace(mesh2, n_components=2)
    phys2 = fx.LinearElasticity(E=1.0e4, nu=0.3, dim=2)
    pin_origin = fx.DirichletBC.on_nodes([0], 0.0)
    pin_bottom_y = fx.DirichletBC.on_nodes(
        mesh2.locate_vertices(lambda x: np.isclose(x[:, 1], 0.0)), 0.0, component=1
    )

    def make_pbc_scalar(dx: float) -> fx.PeriodicBC:
        return fx.PeriodicBC.from_matching_boundaries(
            mesh2,
            master_predicate=lambda x: np.isclose(x[:, 0], 0.0),
            slave_predicate=lambda x: np.isclose(x[:, 0], 1.0),
            shift=[1.0, 0.0],
            components=(0,),
            offset=dx,
        )

    def make_pbc_vec(off_2d: Sequence[float] | np.ndarray) -> fx.PeriodicBC:
        return fx.PeriodicBC.from_matching_boundaries(
            mesh2,
            master_predicate=lambda x: np.isclose(x[:, 0], 0.0),
            slave_predicate=lambda x: np.isclose(x[:, 0], 1.0),
            shift=[1.0, 0.0],
            components=(0, 1),
            offset=np.asarray(off_2d, dtype=np.float64),
        )

    cfg_lin = fx.SolverConfig(method="direct")
    prob_lin = fx.Problem(
        space2,
        phys2,
        dirichlet_bcs=[pin_origin, pin_bottom_y],
        constraints=[make_pbc_scalar(0.01)],
    )
    sol_l0 = prob_lin.solve(cfg_lin)
    cs_0 = prob_lin.constraint_system
    prob_lin._jit_cache[("sentinel_lin",)] = lambda: None

    # Identical multi-node PeriodicBC: no ValueError, constraint_system & _jit_cache retained!
    prob_lin.update_bcs(constraints=[make_pbc_scalar(0.01)])
    assert prob_lin.constraint_system is cs_0
    assert ("sentinel_lin",) in prob_lin._jit_cache

    # Updated scalar offset 0.01 -> 0.02: matches fresh Problem
    prob_lin.update_bcs(constraints=[make_pbc_scalar(0.02)])
    assert prob_lin.constraint_system is not cs_0
    assert ("sentinel_lin",) not in prob_lin._jit_cache
    sol_l1 = prob_lin.solve(cfg_lin)
    sol_l1_ref = fx.Problem(
        space2,
        phys2,
        dirichlet_bcs=[pin_origin, pin_bottom_y],
        constraints=[make_pbc_scalar(0.02)],
    ).solve(cfg_lin)
    assert not np.allclose(np.asarray(sol_l1.u_flat), np.asarray(sol_l0.u_flat))
    np.testing.assert_allclose(np.asarray(sol_l1.u_flat), np.asarray(sol_l1_ref.u_flat), rtol=1e-12, atol=1e-13)

    # Vector 2D array offset on non-pinned right-edge nodes (master left -> slave right, excluding y=0 corner)
    prob_vec = fx.Problem(
        space2,
        phys2,
        dirichlet_bcs=[fx.DirichletBC.from_predicate(mesh2, lambda x: np.isclose(x[:, 0], 0.0), 0.0)],
        constraints=[make_pbc_vec([0.015, 0.004])],
    )
    _ = prob_vec.solve(cfg_lin)
    cs_v0 = prob_vec.constraint_system
    prob_vec._jit_cache[("sentinel_vec",)] = lambda: None
    prob_vec.update_bcs(constraints=[make_pbc_vec([0.015, 0.004])])
    assert prob_vec.constraint_system is cs_v0
    assert ("sentinel_vec",) in prob_vec._jit_cache

    prob_vec.update_bcs(constraints=[make_pbc_vec([0.030, -0.008])])
    sol_lv = prob_vec.solve(cfg_lin)
    sol_lv_ref = fx.Problem(
        space2,
        phys2,
        dirichlet_bcs=[fx.DirichletBC.from_predicate(mesh2, lambda x: np.isclose(x[:, 0], 0.0), 0.0)],
        constraints=[make_pbc_vec([0.030, -0.008])],
    ).solve(cfg_lin)
    np.testing.assert_allclose(np.asarray(sol_lv.u_flat), np.asarray(sol_lv_ref.u_flat), rtol=1e-12, atol=1e-13)

    # 3. Nonlinear 3D TrussPhysics Problem.update_bcs with multi-node 3D vector-offset PeriodicBC
    #    Build two parallel 4-element 3D bars: bar 0 on nodes 0..4, bar 1 on nodes 5..9.
    m_f0 = _line_mesh(4, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    m_f1 = _line_mesh(4, [0.0, 0.3, 0.0], [1.0, 0.3, 0.0])
    verts_2f = np.vstack([m_f0.vertices, m_f1.vertices])
    cells_2f = np.vstack([m_f0.cells, m_f1.cells + 5])
    mesh_2f = fx.Mesh(vertices=verts_2f, cells=cells_2f, cell_type=fx.CellType.INTERVAL, degree=1)
    space_2f = fx.FunctionSpace(mesh_2f, n_components=3)
    phys_2f = TrussPhysics(E=1.0e5, A=0.01, dim=3, pre_strain=0.005, strain_measure="green_lagrange")

    # Clamp starts [0, 5] and constrain transverse (y, z) on interior nodes [1..3, 6..8]
    dir_2f = [
        fx.DirichletBC.on_nodes([0, 5], [0.0, 0.0, 0.0]),
        fx.DirichletBC.on_nodes([1, 2, 3, 6, 7, 8], 0.0, component=1),
        fx.DirichletBC.on_nodes([1, 2, 3, 6, 7, 8], 0.0, component=2),
    ]

    def make_pbc_3d(off_3d: Sequence[float] | np.ndarray) -> fx.PeriodicBC:
        return fx.PeriodicBC(
            slave_nodes=np.array([4, 9], dtype=np.int32),
            master_nodes=np.array([0, 5], dtype=np.int32),
            components=(0, 1, 2),
            offset=np.asarray(off_3d, dtype=np.float64),
        )

    cfg_nl = fx.SolverConfig(method="direct", nonlinear_rtol=1e-12, nonlinear_atol=1e-13)
    prob_nl = fx.Problem(
        space_2f,
        phys_2f,
        dirichlet_bcs=dir_2f,
        constraints=[make_pbc_3d([0.04, 0.0, 0.0])],
    )
    sol_nl0 = prob_nl.solve(cfg_nl)
    assert ("nl_constrained_res",) in prob_nl._jit_cache
    assert ("nl_constrained_asm",) in prob_nl._jit_cache
    res_jit_0 = prob_nl._jit_cache[("nl_constrained_res",)]
    asm_jit_0 = prob_nl._jit_cache[("nl_constrained_asm",)]

    # Pass freshly constructed identical PeriodicBC + updated axial midpoint Neumann load:
    # _jit_cache MUST stay intact with zero recompilation and zero ValueError!
    neu_mid = [fx.NeumannBC.nodal([2, 7], [5.0, 8.0], component=0)]
    prob_nl.update_bcs(neumann_bcs=neu_mid, constraints=[make_pbc_3d([0.04, 0.0, 0.0])])
    assert prob_nl._jit_cache[("nl_constrained_res",)] is res_jit_0
    assert prob_nl._jit_cache[("nl_constrained_asm",)] is asm_jit_0

    sol_nl1 = prob_nl.solve(cfg_nl, u0=sol_nl0.u_flat)
    sol_nl1_ref = fx.Problem(
        space_2f,
        phys_2f,
        dirichlet_bcs=dir_2f,
        neumann_bcs=neu_mid,
        constraints=[make_pbc_3d([0.04, 0.0, 0.0])],
    ).solve(cfg_nl, u0=sol_nl0.u_flat)
    np.testing.assert_allclose(np.asarray(sol_nl1.u_flat), np.asarray(sol_nl1_ref.u_flat), rtol=1e-11, atol=1e-12)

    # Now update PeriodicBC 3D vector offset -> rebuilds constraint_system and matches fresh Problem!
    prob_nl.update_bcs(neumann_bcs=neu_mid, constraints=[make_pbc_3d([0.09, 0.02, -0.01])])
    sol_nl2 = prob_nl.solve(cfg_nl, u0=sol_nl1.u_flat)
    sol_nl2_ref = fx.Problem(
        space_2f,
        phys_2f,
        dirichlet_bcs=dir_2f,
        neumann_bcs=neu_mid,
        constraints=[make_pbc_3d([0.09, 0.02, -0.01])],
    ).solve(cfg_nl, u0=sol_nl1.u_flat)
    np.testing.assert_allclose(np.asarray(sol_nl2.u_flat), np.asarray(sol_nl2_ref.u_flat), rtol=1e-11, atol=1e-12)

