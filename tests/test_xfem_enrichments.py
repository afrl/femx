"""Comprehensive 1D, 2D, and 3D XFEM enrichment, cut quadrature, and unfitted interface tests."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
import femx.xfem as xfem


# ---------------------------------------------------------------------------
# 1. Static Architecture & Physics-Neutrality Invariants on femx.xfem
# ---------------------------------------------------------------------------

def test_xfem_module_physics_neutrality_and_solver_delegation():
    """Verify src/femx/xfem/*.py has zero concrete physics names and zero forbidden solver calls."""
    xfem_dir = Path(xfem.__file__).resolve().parent
    py_files = sorted(xfem_dir.glob("*.py"))
    assert len(py_files) == 7

    forbidden_physics = {
        "LinearElasticity",
        "HeatDiffusion",
        "Hyperelasticity",
        "elasticity",
        "heat",
    }
    forbidden_calls = (".linalg.solve", "cho_factor", "cho_solve", "spsolve", "splu", "spilu")

    violations: list[str] = []
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in forbidden_physics:
                violations.append(f"{path.name}:{node.lineno} Name {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_physics:
                violations.append(f"{path.name}:{node.lineno} Attr .{node.attr}")
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                for part in mod.split("."):
                    if part in forbidden_physics:
                        violations.append(f"{path.name}:{node.lineno} from {mod}")
                for alias in node.names:
                    for part in alias.name.split("."):
                        if part in forbidden_physics:
                            violations.append(f"{path.name}:{node.lineno} import {alias.name}")
        for fc in forbidden_calls:
            if fc in src:
                violations.append(f"{path.name} contains forbidden token {fc!r}")

    assert not violations, "XFEM architecture violations:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# 2. Cut Quadrature Volume & Embedded Interface Area Conservation (All 5 CellTypes)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "mesh_fn,ls,expected_vol_neg,expected_vol_tot,expected_if_measure",
    [
        # 1D INTERVAL: [0, 1] cut at x = 0.37 -> |Omega^-| = 0.37, |Gamma| = 1.0
        (
            lambda: fx.unit_interval(7),
            xfem.HyperplaneLevelSet([0.37], [1.0]),
            0.37,
            1.0,
            1.0,
        ),
        # 2D TRIANGLE: [0, 1]^2 cut by x = 0.41 -> |Omega^-| = 0.41, |Gamma| = 1.0
        (
            lambda: fx.unit_square_tri(5, 5),
            xfem.HyperplaneLevelSet([0.41, 0.0], [1.0, 0.0]),
            0.41,
            1.0,
            1.0,
        ),
        # 2D QUAD: [0, 1]^2 cut by x + y = 1.0 (normal (1,1)/sqrt(2)) -> |Omega^-| = 0.5, |Gamma| = sqrt(2)
        (
            lambda: fx.unit_square_quad(5, 6),
            xfem.HyperplaneLevelSet([0.5, 0.5], [1.0, 1.0]),
            0.5,
            1.0,
            math.sqrt(2.0),
        ),
        # 3D TETRAHEDRON: [0, 1]^3 cut by z = 0.33 -> |Omega^-| = 0.33, |Gamma| = 1.0
        (
            lambda: fx.unit_cube_tet(3, 3, 3),
            xfem.HyperplaneLevelSet([0.0, 0.0, 0.33], [0.0, 0.0, 1.0]),
            0.33,
            1.0,
            1.0,
        ),
        # 3D HEXAHEDRON (24-sub-tet centroid decomposition): [0, 1]^3 cut by x + y = 1.0 -> |Omega^-| = 0.5, |Gamma| = sqrt(2)
        (
            lambda: fx.unit_cube_hex(3, 3, 3),
            xfem.HyperplaneLevelSet([0.5, 0.5, 0.5], [1.0, 1.0, 0.0]),
            0.5,
            1.0,
            math.sqrt(2.0),
        ),
    ],
)
def test_planar_cut_quadrature_volume_and_interface_conservation_all_shapes(
    mesh_fn, ls, expected_vol_neg, expected_vol_tot, expected_if_measure
):
    """Verify exact per-cell volume conservation and interface measure across all 5 CellTypes."""
    mesh = mesh_fn()
    cls_res = xfem.classify_elements(mesh, ls)
    assert cls_res.cut_indices.size > 0

    base_space = fx.FunctionSpace(mesh, n_components=1)
    b0 = base_space.batches[0]
    std_vols = np.asarray(b0.geometry.element_volumes, dtype=np.float64)

    cut_idx = cls_res.cut_indices
    cq = xfem.build_cut_quadrature(
        mesh.vertices,
        b0.cells_np[cut_idx],
        b0.element,
        ls,
    )

    # Exact per-cut-element partition of volume: sum_q JxW_cut == vol(K_e)
    cut_tot_vols = np.asarray(cq.vol_neg + cq.vol_pos, dtype=np.float64)
    np.testing.assert_allclose(cut_tot_vols, std_vols[cut_idx], rtol=1e-13, atol=1e-14)

    # Global sub-domain volumes
    vol_neg_total = float(np.sum(std_vols[cls_res.uncut_neg_indices])) + float(jnp.sum(cq.vol_neg))
    vol_pos_total = float(np.sum(std_vols[cls_res.uncut_pos_indices])) + float(jnp.sum(cq.vol_pos))
    assert abs((vol_neg_total + vol_pos_total) - expected_vol_tot) < 1e-13
    assert abs(vol_neg_total - expected_vol_neg) < 1e-12

    # Embedded (d-1)-dimensional interface measure
    if_meas = float(jnp.sum(cq.interface.dsW))
    assert abs(if_meas - expected_if_measure) < 1e-12

    # Unit normals on active interface points match hyperplane unit normal
    active = np.asarray(cq.interface.valid_mask)
    normals_act = np.asarray(cq.interface.normals)[active]
    np.testing.assert_allclose(
        normals_act,
        np.broadcast_to(ls.normal_np, normals_act.shape),
        rtol=1e-12,
        atol=1e-12,
    )


def test_curved_sphere_and_analytical_levelset_subrefinement_accuracy():
    """Verify curved SphereLevelSet and AnalyticalLevelSet volume/surface convergence in 2D and 3D."""
    # 2D circle of radius R = 0.31 centered at (0.5, 0.5) on QUAD mesh
    r_2d = 0.31
    ls_circle = xfem.SphereLevelSet([0.5, 0.5], r_2d)
    mesh_2d = fx.unit_square_quad(12, 12)
    cls_2d = xfem.classify_elements(mesh_2d, ls_circle)
    b_2d = fx.FunctionSpace(mesh_2d).batches[0]
    std_v2 = np.asarray(b_2d.geometry.element_volumes)

    cq_coarse = xfem.build_cut_quadrature(
        mesh_2d.vertices, b_2d.cells_np[cls_2d.cut_indices], b_2d.element, ls_circle, n_subrefinements=0
    )
    cq_fine = xfem.build_cut_quadrature(
        mesh_2d.vertices, b_2d.cells_np[cls_2d.cut_indices], b_2d.element, ls_circle, n_subrefinements=2
    )
    # Partition of volume holds to machine precision regardless of n_subrefinements!
    np.testing.assert_allclose(
        np.asarray(cq_coarse.vol_neg + cq_coarse.vol_pos),
        std_v2[cls_2d.cut_indices],
        rtol=1e-13,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        np.asarray(cq_fine.vol_neg + cq_fine.vol_pos),
        std_v2[cls_2d.cut_indices],
        rtol=1e-13,
        atol=1e-14,
    )

    area_exact = math.pi * r_2d**2
    perim_exact = 2.0 * math.pi * r_2d
    area_fine = float(np.sum(std_v2[cls_2d.uncut_neg_indices])) + float(jnp.sum(cq_fine.vol_neg))
    perim_fine = float(jnp.sum(cq_fine.interface.dsW))
    area_coarse = float(np.sum(std_v2[cls_2d.uncut_neg_indices])) + float(np.sum(cq_coarse.vol_neg))
    assert abs(area_fine - area_exact) < 5e-4
    assert abs(area_fine - area_exact) < 0.20 * abs(area_coarse - area_exact)
    assert abs(perim_fine - perim_exact) < 1e-3

    # AnalyticalLevelSet with automatic JAX gradient
    ls_ana = xfem.AnalyticalLevelSet(lambda x: (x[:, 0] - 0.5) ** 2 + (x[:, 1] - 0.5) ** 2 - r_2d**2)
    cq_ana = xfem.build_cut_quadrature(
        mesh_2d.vertices, b_2d.cells_np[cls_2d.cut_indices], b_2d.element, ls_ana, n_subrefinements=2
    )
    area_ana = float(np.sum(std_v2[cls_2d.uncut_neg_indices])) + float(jnp.sum(cq_ana.vol_neg))
    assert abs(area_ana - area_exact) < 5e-4

    # 3D sphere of radius R = 0.32 on HEXAHEDRON mesh
    r_3d = 0.32
    ls_sphere = xfem.SphereLevelSet([0.5, 0.5, 0.5], r_3d)
    mesh_3d = fx.unit_cube_hex(6, 6, 6)
    cls_3d = xfem.classify_elements(mesh_3d, ls_sphere)
    b_3d = fx.FunctionSpace(mesh_3d).batches[0]
    std_v3 = np.asarray(b_3d.geometry.element_volumes)
    cq_3d = xfem.build_cut_quadrature(
        mesh_3d.vertices, b_3d.cells_np[cls_3d.cut_indices], b_3d.element, ls_sphere, n_subrefinements=1
    )
    np.testing.assert_allclose(
        np.asarray(cq_3d.vol_neg + cq_3d.vol_pos),
        std_v3[cls_3d.cut_indices],
        rtol=1e-13,
        atol=1e-14,
    )
    vol_sphere_ex = (4.0 / 3.0) * math.pi * r_3d**3
    vol_sphere_num = float(np.sum(std_v3[cls_3d.uncut_neg_indices])) + float(jnp.sum(cq_3d.vol_neg))
    assert abs(vol_sphere_num - vol_sphere_ex) / vol_sphere_ex < 1.5e-2


# ---------------------------------------------------------------------------
# 3. Weak Discontinuities (RidgeEnrichment + BimaterialPhysics) in 1D, 2D, 3D
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "dim,mesh_fn,normal,point",
    [
        (1, lambda: fx.unit_interval(7), [1.0], [0.37]),
        (2, lambda: fx.unit_square_tri(6, 6), [1.0, 0.4], [0.43, 0.51]),
        (2, lambda: fx.unit_square_quad(6, 6), [0.8, 0.6], [0.47, 0.49]),
        (2, lambda: fx.unit_square_quad(4, 4).to_degree(2), [0.8, 0.6], [0.47, 0.49]),
        (3, lambda: fx.unit_cube_tet(4, 4, 4), [1.0, 0.3, -0.2], [0.45, 0.5, 0.5]),
        (3, lambda: fx.unit_cube_hex(3, 3, 3), [1.0, 0.25, 0.4], [0.41, 0.5, 0.5]),
    ],
)
def test_bimaterial_planar_weak_discontinuity_exact_patch_tests(dim, mesh_fn, normal, point):
    """Piecewise-linear bimaterial diffusion patch tests across 1D/2D/3D and p=1,2.

    Verifies:
    - RidgeEnrichment(mode='moes') produces zero blending elements (even for degree=2!),
    - Valid dense 2D elem_dofs blocks without -1/dummy-0 padding,
    - Machine-precision exact reproduction (< 1e-11), vastly beating standard FEM.
    """
    mesh = mesh_fn()
    ls = xfem.HyperplaneLevelSet(point, normal)
    n_hat = ls.normal_np
    x0 = ls.point_np

    k_neg = 2.0
    k_pos = 50.0  # 25x contrast -> strong gradient kink across Gamma!
    # Exact solution: phi(x) = (x - x0) . n_hat; u(x) = phi(x)/k_neg for phi < 0 else phi(x)/k_pos
    # Flux -k grad(u) . n_hat = -1 on both sides -> [[ -k grad u . n ]] = 0, -div(k grad u) = 0!
    def u_exact(x):
        arr = np.asarray(x, dtype=np.float64)
        phi = (arr - x0) @ n_hat
        return np.where(phi < 0.0, phi / k_neg, phi / k_pos)

    def grad_exact(x):
        arr = jnp.asarray(x, dtype=jnp.float64)
        phi = jnp.sum((arr - jnp.asarray(x0)) * jnp.asarray(n_hat), axis=-1, keepdims=True)
        inv_k = jnp.where(phi < 0.0, 1.0 / k_neg, 1.0 / k_pos)
        return inv_k * jnp.asarray(n_hat)[None, :]

    enr = xfem.RidgeEnrichment(ls, mode="moes", support_tol=1e-12)
    xspace = xfem.XFEMSpace(mesh, n_components=1, enrichments=enr)

    # Verify Moes ridge has zero blending elements and exact disjoint element partition
    assert xspace.blending_element_indices.size == 0
    assert (
        xspace.uncut_std_indices.size + xspace.cut_element_indices.size == mesh.n_cells
    )
    for b in xspace.batches:
        assert b.elem_dofs_np.ndim == 2
        assert b.elem_dofs_np.min() >= 0 and b.elem_dofs_np.max() < xspace.n_dofs

    phys = xfem.BimaterialPhysics(
        fx.HeatDiffusion(conductivity=k_neg, dim=dim),
        fx.HeatDiffusion(conductivity=k_pos, dim=dim),
        ls,
    )
    bcs = [fx.DirichletBC.on_boundary(mesh, u_exact)]
    prob = xfem.XFEMProblem(xspace, phys, dirichlet_bcs=bcs)
    sol = prob.solve(fx.SolverConfig(method="direct"))

    l2_xfem = sol.l2_error(u_exact)
    h1_xfem = sol.h1_seminorm_error(grad_exact)
    assert l2_xfem < 1e-11, f"Expected exact L2 patch reproduction, got {l2_xfem:.3e}"
    assert h1_xfem < 1e-10, f"Expected exact H1 patch reproduction, got {h1_xfem:.3e}"

    # Verify derived quantity evaluation works seamlessly on BimaterialPhysics + XFEMSpace
    flux_fo = sol.compute_derived("heat_flux")
    assert flux_fo.l2_error(lambda x: np.broadcast_to(-n_hat, (x.shape[0], dim))) < 5e-9

    # Compare against standard unenriched FEM on the same unfitted mesh
    std_space = fx.FunctionSpace(mesh, n_components=1)
    std_sol = fx.Problem(std_space, phys, dirichlet_bcs=bcs).solve(fx.SolverConfig(method="direct"))
    assert std_sol.h1_seminorm_error(grad_exact) > 1e-2


def test_bimaterial_vector_elasticity_and_curved_inclusions_2d_3d():
    """Verify bimaterial vector elasticity patch test and 2D/3D curved circular/spherical inclusions."""
    # 1. 2D Vector Bimaterial Elasticity with oblique planar interface x = 0.43 (uniaxial strain)
    mesh_el = fx.unit_square_quad(6, 6)
    ls_el = xfem.HyperplaneLevelSet([0.43, 0.0], [1.0, 0.0])
    e_neg, nu_neg = 100.0, 0.25
    e_pos, nu_pos = 1000.0, 0.25
    # Under plane strain with u_y = 0 and u_x = eps_x(x), sigma_xx = M * du_x/dx is constant across x = 0.43
    # when M_neg * a_neg == M_pos * a_pos => a_pos / a_neg = E_neg / E_pos (since nu_neg == nu_pos)!
    a_neg = 0.02
    a_pos = a_neg * (e_neg / e_pos)
    x_if = 0.43

    def u_vec_ex(x):
        arr = np.asarray(x, dtype=np.float64)
        dx = arr[:, 0] - x_if
        ux = np.where(dx < 0.0, a_neg * dx, a_pos * dx)
        return np.stack([ux, np.zeros_like(ux)], axis=-1)

    for ridge_mode in ("moes", "abs"):
        xsp_el = xfem.XFEMSpace(
            mesh_el,
            n_components=2,
            enrichments=xfem.RidgeEnrichment(ls_el, mode=ridge_mode, support_tol=1e-12),
        )
        if ridge_mode == "abs":
            assert xsp_el.blending_element_indices.size > 0
        else:
            assert xsp_el.blending_element_indices.size == 0
        phys_el = xfem.BimaterialPhysics(
            fx.LinearElasticity(E=e_neg, nu=nu_neg, dim=2, formulation="plane_strain"),
            fx.LinearElasticity(E=e_pos, nu=nu_pos, dim=2, formulation="plane_strain"),
            ls_el,
        )
        sol_el = xfem.XFEMProblem(
            xsp_el, phys_el, dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh_el, u_vec_ex)]
        ).solve(fx.SolverConfig(method="direct"))
        assert sol_el.l2_error(u_vec_ex) < 1e-12

    # 2. 2D Circular Bimaterial Inclusion (-div(k grad u) = 4, stiff core k_in=100, matrix k_out=1):
    # Exact radial solution around c = (0.5, 0.5), radius R = 0.31:
    # u(x) = (R^2 - |x - c|^2) / k_in for r < R, and (R^2 - |x - c|^2) / k_out for r >= R.
    # Continuous u = 0 and continuous radial flux -k du/dr = 2 R across r = R, with 100x slope jump!
    c2 = np.array([0.5, 0.5])
    R2 = 0.31
    k_in, k_out = 100.0, 1.0
    ls_circ = xfem.SphereLevelSet(c2, R2)

    def u_circ_pt(pt):
        diff = pt - jnp.asarray(c2, dtype=jnp.float64)
        r2 = jnp.sum(diff * diff)
        k_val = jnp.where(r2 < R2**2, k_in, k_out)
        return (R2**2 - r2) / k_val

    u_circ = lambda x: jax.vmap(u_circ_pt)(jnp.asarray(x, dtype=jnp.float64))
    grad_circ = lambda x: jax.vmap(jax.grad(u_circ_pt))(jnp.asarray(x, dtype=jnp.float64))

    mesh_c = fx.unit_square_quad(14, 14)
    phys_c = xfem.BimaterialPhysics(
        fx.HeatDiffusion(conductivity=k_in, dim=2),
        fx.HeatDiffusion(conductivity=k_out, dim=2),
        ls_circ,
    )
    bcs_c = [fx.DirichletBC.on_boundary(mesh_c, u_circ)]

    xsp_c = xfem.XFEMSpace(
        mesh_c,
        n_components=1,
        enrichments=xfem.RidgeEnrichment(ls_circ, mode="abs"),
        n_subrefinements=2,
    )
    assert xsp_c.blending_element_indices.size > 0
    sol_xfem_c = xfem.XFEMProblem(
        xsp_c, phys_c, dirichlet_bcs=bcs_c, body_force=4.0
    ).solve(fx.SolverConfig(method="direct"))
    sol_std_c = fx.Problem(
        fx.FunctionSpace(mesh_c, n_components=1, quadrature_degree=4),
        phys_c,
        dirichlet_bcs=bcs_c,
        body_force=4.0,
    ).solve(fx.SolverConfig(method="direct"))

    err_l2_xfem = sol_xfem_c.l2_error(u_circ)
    err_l2_std = sol_std_c.l2_error(u_circ)
    err_h1_xfem = sol_xfem_c.h1_seminorm_error(grad_circ)
    err_h1_std = sol_std_c.h1_seminorm_error(grad_circ)
    assert err_l2_xfem < 0.20 * err_l2_std
    assert err_h1_xfem < 0.30 * err_h1_std

    # 3. 3D Spherical Bimaterial Inclusion (-div(k grad u) = 6, stiff core k_in=100, matrix k_out=1):
    # u(x) = (R^2 - |x - c|^2) / k_in for r < R, and (R^2 - |x - c|^2) / k_out for r >= R.
    c3 = np.array([0.5, 0.5, 0.5])
    R3 = 0.31
    ls_sph = xfem.SphereLevelSet(c3, R3)

    def u_sph(x):
        arr = jnp.asarray(x, dtype=jnp.float64)
        diff = arr - jnp.asarray(c3, dtype=jnp.float64)
        r2 = jnp.sum(diff * diff, axis=-1)
        k_val = jnp.where(r2 < R3**2, k_in, k_out)
        return (R3**2 - r2) / k_val

    mesh_s = fx.unit_cube_tet(4, 4, 4).to_degree(2)
    phys_s = xfem.BimaterialPhysics(
        fx.HeatDiffusion(conductivity=k_in, dim=3),
        fx.HeatDiffusion(conductivity=k_out, dim=3),
        ls_sph,
    )
    bcs_s = [fx.DirichletBC.on_boundary(mesh_s, u_sph)]
    xsp_s = xfem.XFEMSpace(
        mesh_s,
        n_components=1,
        enrichments=xfem.RidgeEnrichment(ls_sph, mode="abs"),
        n_subrefinements=1,
    )
    assert xsp_s.blending_element_indices.size > 0
    sol_xfem_s = xfem.XFEMProblem(
        xsp_s, phys_s, dirichlet_bcs=bcs_s, body_force=6.0
    ).solve(fx.SolverConfig(method="direct"))
    sol_std_s = fx.Problem(
        fx.FunctionSpace(mesh_s, n_components=1),
        phys_s,
        dirichlet_bcs=bcs_s,
        body_force=6.0,
    ).solve(fx.SolverConfig(method="direct"))
    assert sol_xfem_s.l2_error(u_sph) < 0.30 * sol_std_s.l2_error(u_sph)


# ---------------------------------------------------------------------------
# 4. Strong Discontinuities (Heaviside + InterfaceJump & NitscheInterface) 1D/2D/3D
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "dim,mesh_fn,normal,point",
    [
        (1, lambda: fx.unit_interval(8), [1.0], [0.42]),
        (2, lambda: fx.unit_square_tri(6, 6), [1.0, 0.35], [0.44, 0.51]),
        (2, lambda: fx.unit_square_quad(6, 6), [0.6, 0.8], [0.48, 0.46]),
        (3, lambda: fx.unit_cube_tet(4, 4, 4), [1.0, -0.25, 0.4], [0.46, 0.5, 0.5]),
        (3, lambda: fx.unit_cube_hex(3, 3, 3), [0.8, 0.4, -0.3], [0.47, 0.5, 0.5]),
    ],
)
def test_heaviside_strong_jump_and_flux_jump_patch_tests_1d_2d_3d(dim, mesh_fn, normal, point):
    """Strong discontinuity patch tests across 1D, 2D, and 3D with non-zero jump & flux jump."""
    mesh = mesh_fn()
    ls = xfem.HyperplaneLevelSet(point, normal)
    n_hat = ls.normal_np
    x0 = ls.point_np

    k_neg, k_pos = 3.0, 7.0
    # Exact discontinuous linear solution:
    # u^-(x) = 1.5 * phi(x) + 2.0  (sigma^- n = k_neg * 1.5 = 4.5)
    # u^+(x) = 0.8 * phi(x) + 5.5  (sigma^+ n = k_pos * 0.8 = 5.6)
    # Jump at phi = 0: [[u]] = u^+ - u^- = 3.5; flux jump [[sigma n]] = 5.6 - 4.5 = 1.1!
    jump_u_val = 3.5
    flux_jump_val = k_pos * 0.8 - k_neg * 1.5

    def u_ex(x):
        arr = np.asarray(x, dtype=np.float64)
        phi = (arr - x0) @ n_hat
        return np.where(phi < 0.0, 1.5 * phi + 2.0, 0.8 * phi + 5.5)

    def grad_ex(x):
        arr = jnp.asarray(x, dtype=jnp.float64)
        phi = jnp.sum((arr - jnp.asarray(x0)) * jnp.asarray(n_hat), axis=-1, keepdims=True)
        slope = jnp.where(phi < 0.0, 1.5, 0.8)
        return slope * jnp.asarray(n_hat)[None, :]

    enr = xfem.HeavisideEnrichment(ls, support_tol=1e-12)
    xspace = xfem.XFEMSpace(mesh, n_components=1, enrichments=enr)
    assert xspace.blending_element_indices.size == 0

    phys = xfem.BimaterialPhysics(
        fx.HeatDiffusion(conductivity=k_neg, dim=dim),
        fx.HeatDiffusion(conductivity=k_pos, dim=dim),
        ls,
    )
    jump_contrib = xfem.InterfaceJumpContribution(
        xspace,
        phys,
        jump_value=jump_u_val,
        flux_jump=flux_jump_val,
        penalty=80.0,
    )
    bcs = [fx.DirichletBC.on_boundary(mesh, u_ex)]
    prob = xfem.XFEMProblem(
        xspace, phys, dirichlet_bcs=bcs, contributions=[jump_contrib]
    )
    sol = prob.solve(fx.SolverConfig(method="direct"))

    assert sol.l2_error(u_ex) < 1e-11
    assert sol.h1_seminorm_error(grad_ex) < 1e-10


@pytest.mark.parametrize(
    "dim,mesh_fn,point,normal",
    [
        (1, lambda: fx.unit_interval(9), [0.43], [1.0]),
        (2, lambda: fx.unit_square_quad(6, 6), [0.43, 0.5], [1.0, 0.25]),
        (3, lambda: fx.unit_cube_tet(4, 4, 4), [0.44, 0.5, 0.5], [1.0, 0.2, -0.1]),
    ],
)
def test_nitsche_embedded_dirichlet_interface_bc_1d_2d_3d(dim, mesh_fn, point, normal):
    """Verify NitscheInterfaceContribution enforces unfitted u = g_Gamma on Gamma to machine precision."""
    mesh = mesh_fn()
    ls = xfem.HyperplaneLevelSet(point, normal)
    n_hat = ls.normal_np
    x0 = ls.point_np

    # Exact piecewise-linear solution clamped to u = 3.0 on Gamma (with slope jump):
    # u^-(x) = 3.0 - 2.0 * phi(x), u^+(x) = 3.0 + 4.0 * phi(x)
    def u_ex(x):
        arr = np.asarray(x, dtype=np.float64)
        phi = (arr - x0) @ n_hat
        return np.where(phi < 0.0, 3.0 - 2.0 * phi, 3.0 + 4.0 * phi)

    xspace = xfem.XFEMSpace(
        mesh, n_components=1, enrichments=xfem.RidgeEnrichment(ls, mode="moes")
    )
    phys = fx.HeatDiffusion(conductivity=2.5, dim=dim)
    nitsche_dir = xfem.NitscheInterfaceContribution(xspace, phys, value=3.0, penalty=80.0)
    prob = xfem.XFEMProblem(
        xspace,
        phys,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, u_ex)],
        contributions=[nitsche_dir],
    )
    sol = prob.solve(fx.SolverConfig(method="direct"))
    assert sol.l2_error(u_ex) < 1e-11


# ---------------------------------------------------------------------------
# 5. 2D & 3D CrackTipBranchEnrichment + Open Crack Fracture Benchmarks
# ---------------------------------------------------------------------------

def test_crack_level_set_and_branch_analytical_gradients_2d_3d():
    """Verify CrackLevelSet polar coordinates and analytical 4-mode branch gradients against JAX AD."""
    for dim, pt, nrm, tang in (
        (2, [0.5, 0.5], [-0.3, 0.95], [0.95, 0.3]),
        (3, [0.4, 0.5, 0.5], [0.0, 1.0, 0.2], [1.0, 0.0, -0.1]),
    ):
        cls = xfem.CrackLevelSet(pt, nrm, tang)
        e1, e2, e3 = cls.local_triad(np.asarray(pt)[None, :])
        assert abs(float(jnp.sum(e1 * e2))) < 1e-14
        if dim == 3:
            assert abs(float(jnp.linalg.norm(e3)) - 1.0) < 1e-14

        rng = np.random.default_rng(42 + dim)
        pts = jnp.asarray(0.1 + 0.8 * rng.random((12, dim)), dtype=jnp.float64)
        from femx.xfem.enrichment import _eval_crack_branch_modes_and_grads

        F_val, dF_ana = _eval_crack_branch_modes_and_grads(cls, pts)
        dF_ad = jax.vmap(
            jax.jacfwd(lambda x_one: _eval_crack_branch_modes_and_grads(cls, x_one[None, :])[0][0])
        )(pts)
        assert F_val.shape == (12, 4)
        np.testing.assert_allclose(np.asarray(dF_ana), np.asarray(dF_ad), rtol=1e-11, atol=1e-11)


def _williams_mode1_displacement(
    x: np.ndarray,
    *,
    E: float,
    nu: float,
    K1: float = 1.0,
    plane_strain: bool = True,
) -> np.ndarray:
    """Exact Mode-I LEFM Williams asymptotic displacement field around crack tip (0, 0)."""
    arr = np.asarray(x, dtype=np.float64)
    x1 = arr[:, 0]
    x2 = arr[:, 1]
    r = np.sqrt(x1 * x1 + x2 * x2)
    theta = np.arctan2(x2, x1)
    mu = E / (2.0 * (1.0 + nu))
    kappa = (3.0 - 4.0 * nu) if plane_strain else ((3.0 - nu) / (1.0 + nu))
    fac = (K1 / (2.0 * mu)) * np.sqrt(r / (2.0 * math.pi))
    ux = fac * np.cos(0.5 * theta) * (kappa - 1.0 + 2.0 * np.sin(0.5 * theta) ** 2)
    uy = fac * np.sin(0.5 * theta) * (kappa + 1.0 - 2.0 * np.cos(0.5 * theta) ** 2)
    if arr.shape[1] == 2:
        return np.stack([ux, uy], axis=-1)
    return np.stack([ux, uy, np.zeros_like(ux)], axis=-1)


def test_mode1_crack_tip_branch_and_heaviside_2d_and_3d():
    """Verify 2D & 3D Mode-I crack problems with Heaviside + CrackTipBranchEnrichment."""
    E, nu = 100.0, 0.3
    # 2D crack on [-1, 1]^2 along y = 0.031 (unfitted!), x <= 0.02 (tip inside element!)
    mesh_2d = fx.rectangle_quad(9, 9, bounds=((-1.0, 1.0), (-1.0, 1.0)))
    tip_2d = np.array([0.02, 0.031])
    crack_2d = xfem.CrackLevelSet(point=tip_2d, normal=[0.0, 1.0], tangent=[1.0, 0.0])

    u_m1_2d = lambda x: _williams_mode1_displacement(
        np.asarray(x) - tip_2d[None, :], E=E, nu=nu, K1=1.0, plane_strain=True
    )

    heav_2d = xfem.HeavisideEnrichment(crack_2d, support_tol=1e-8)
    branch_2d = xfem.CrackTipBranchEnrichment(crack_2d, cutoff_radius=0.45, support_tol=1e-10)
    xsp_2d = xfem.XFEMSpace(
        mesh_2d, n_components=2, enrichments=[heav_2d, branch_2d], n_subrefinements=1
    )

    # Verify automatic tip-node exclusion from HeavisideEnrichment
    heav_nodes = {
        r.node_id for r in xsp_2d.enrichment_records if r.enrichment_index == 0
    }
    branch_nodes = {
        r.node_id for r in xsp_2d.enrichment_records if r.enrichment_index == 1
    }
    assert len(branch_nodes) > 0 and len(heav_nodes) > 0
    assert heav_nodes.isdisjoint(branch_nodes)

    phys_2d = fx.LinearElasticity(E=E, nu=nu, dim=2, formulation="plane_strain")
    bcs_2d = [fx.DirichletBC.on_boundary(mesh_2d, u_m1_2d)]
    sol_xfem_2d = xfem.XFEMProblem(xsp_2d, phys_2d, dirichlet_bcs=bcs_2d).solve(
        fx.SolverConfig(method="direct")
    )
    sol_std_2d = fx.Problem(
        fx.FunctionSpace(mesh_2d, n_components=2), phys_2d, dirichlet_bcs=bcs_2d
    ).solve(fx.SolverConfig(method="direct"))

    l2_xfem_2d = sol_xfem_2d.l2_error(u_m1_2d)
    l2_std_2d = sol_std_2d.l2_error(u_m1_2d)
    assert l2_xfem_2d < 2e-3, f"Expected accurate Mode-I L2 error, got {l2_xfem_2d:.3e}"
    assert l2_xfem_2d < 0.10 * l2_std_2d

    # 3D through-thickness crack on [-1, 1]^2 x [0, 0.5]
    mesh_3d = fx.box_hex(
        5, 5, 2, bounds=((-1.0, 1.0), (-1.0, 1.0), (0.0, 0.5))
    )
    tip_3d = np.array([0.02, 0.04, 0.25])
    crack_3d = xfem.CrackLevelSet(point=tip_3d, normal=[0.0, 1.0, 0.0], tangent=[1.0, 0.0, 0.0])

    def u_m1_3d(x):
        arr = np.asarray(x, dtype=np.float64)
        shifted = np.stack([arr[:, 0] - tip_3d[0], arr[:, 1] - tip_3d[1], arr[:, 2]], axis=-1)
        return _williams_mode1_displacement(shifted, E=E, nu=nu, K1=1.0, plane_strain=True)

    xsp_3d = xfem.XFEMSpace(
        mesh_3d,
        n_components=3,
        enrichments=[
            xfem.HeavisideEnrichment(crack_3d, support_tol=1e-8),
            xfem.CrackTipBranchEnrichment(crack_3d, cutoff_radius=0.55, support_tol=1e-10),
        ],
        n_subrefinements=0,
    )
    phys_3d = fx.LinearElasticity(E=E, nu=nu, dim=3)
    bcs_3d = [fx.DirichletBC.on_boundary(mesh_3d, u_m1_3d)]
    sol_xfem_3d = xfem.XFEMProblem(xsp_3d, phys_3d, dirichlet_bcs=bcs_3d).solve(
        fx.SolverConfig(method="direct")
    )
    sol_std_3d = fx.Problem(
        fx.FunctionSpace(mesh_3d, n_components=3), phys_3d, dirichlet_bcs=bcs_3d
    ).solve(fx.SolverConfig(method="direct"))

    assert sol_xfem_3d.l2_error(u_m1_3d) < 0.08 * sol_std_3d.l2_error(u_m1_3d)


# ---------------------------------------------------------------------------
# 6. CustomEnrichment (Single-Element & Vertex-Star) & Sliver Conditioning Guard
# ---------------------------------------------------------------------------

def test_custom_enrichment_single_element_and_localized_gaussian_1d_2d_3d():
    """Verify cell-local single-element CustomEnrichment and vertex-star localized spike capture."""
    # 1. Single-element cell-local CustomEnrichment in 1D, 2D, and 3D:
    for dim, mesh in (
        (1, fx.unit_interval(6)),
        (2, fx.unit_square_quad(4, 4)),
        (3, fx.unit_cube_hex(3, 3, 3)),
    ):
        target_elem = mesh.n_cells // 2
        custom_cell = xfem.CustomEnrichment(
            fn=lambda x: jnp.ones((x.shape[0],), dtype=jnp.float64),
            elements=[target_elem],
            cell_local=True,
        )
        xsp = xfem.XFEMSpace(mesh, n_components=1, enrichments=custom_cell)
        assert len(xsp.enrichment_records) == 1
        assert xsp.enrichment_records[0].element_id == target_elem
        assert xsp.enrichment_records[0].node_id == -1
        assert np.array_equal(xsp.modified_element_indices, np.array([target_elem], dtype=np.int32))
        assert xsp.uncut_std_indices.size == mesh.n_cells - 1

    # 2. Localized sharp Gaussian peak on coarse 2D mesh via vertex-star CustomEnrichment:
    # u(x, y) = x + 0.5 y + exp(-alpha * ((x - 0.5)^2 + (y - 0.5)^2))
    alpha = 120.0
    c_pt = jnp.array([0.5, 0.5], dtype=jnp.float64)
    gauss_fn = lambda x: jnp.exp(-alpha * jnp.sum((x - c_pt) ** 2, axis=-1))

    def u_spike_jax(x_pt):
        r2 = jnp.sum((x_pt - c_pt) ** 2)
        return x_pt[0] + 0.5 * x_pt[1] + jnp.exp(-alpha * r2)

    u_spike = lambda x: jax.vmap(u_spike_jax)(jnp.asarray(x, dtype=jnp.float64))
    grad_spike = lambda x: jax.vmap(jax.grad(u_spike_jax))(jnp.asarray(x, dtype=jnp.float64))
    # Exact Poisson RHS f = -Laplacian(u_spike) = -4 alpha (alpha r^2 - 1) exp(-alpha r^2)
    f_spike = lambda x: (
        4.0
        * alpha
        * (1.0 - alpha * jnp.sum((jnp.asarray(x, dtype=jnp.float64) - c_pt) ** 2, axis=-1))
        * gauss_fn(jnp.asarray(x, dtype=jnp.float64))
    )

    mesh_2d = fx.unit_square_quad(8, 8)
    enr_gauss = xfem.CustomEnrichment(
        gauss_fn,
        node_selector=lambda v: np.sum((v - np.array([[0.5, 0.5]])) ** 2, axis=1) <= 0.35**2,
        support_tol=1e-10,
    )
    xsp_g = xfem.XFEMSpace(
        mesh_2d, n_components=1, enrichments=enr_gauss, quadrature_degree=8
    )
    phys_2d = fx.HeatDiffusion(conductivity=1.0, dim=2)
    bcs_g = [fx.DirichletBC.on_boundary(mesh_2d, u_spike)]

    sol_xfem = xfem.XFEMProblem(
        xsp_g, phys_2d, dirichlet_bcs=bcs_g, body_force=f_spike
    ).solve(fx.SolverConfig(method="direct"))
    sol_std = fx.Problem(
        fx.FunctionSpace(mesh_2d, n_components=1, quadrature_degree=8),
        phys_2d,
        dirichlet_bcs=bcs_g,
        body_force=f_spike,
    ).solve(fx.SolverConfig(method="direct"))

    assert sol_xfem.l2_error(u_spike) < 0.05 * sol_std.l2_error(u_spike)
    assert sol_xfem.h1_seminorm_error(grad_spike) < 0.10 * sol_std.h1_seminorm_error(grad_spike)


@pytest.mark.parametrize("offset_factor", [1e-9, -1e-9, 1e-11, 0.0])
def test_sliver_cut_conditioning_guard_1e9_h_and_iterative_solvers(offset_factor):
    """Verify support_tol keeps stiffness matrices well-conditioned when Gamma grazes vertices by 1e-9*h."""
    n = 6
    h = 1.0 / n
    x_cut = 0.5 + offset_factor * h  # Directly grazing / hitting mesh grid line x = 0.5!

    # 1. 2D Heaviside + InterfaceJumpContribution with iterative CG + AMG
    mesh_2d = fx.unit_square_quad(n, n)
    ls_2d = xfem.HyperplaneLevelSet([x_cut, 0.5], [1.0, 0.0])

    def u_step(x):
        dx = np.asarray(x, dtype=np.float64)[:, 0] - x_cut
        return np.where(dx < 0.0, 2.0 * dx + 1.0, 2.0 * dx + 4.0)

    xsp_h = xfem.XFEMSpace(
        mesh_2d, n_components=1, enrichments=xfem.HeavisideEnrichment(ls_2d, support_tol=1e-5)
    )
    phys_2d = fx.HeatDiffusion(conductivity=1.0, dim=2)
    jc = xfem.InterfaceJumpContribution(xsp_h, phys_2d, jump_value=3.0, penalty=60.0)
    prob_h = xfem.XFEMProblem(
        xsp_h,
        phys_2d,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh_2d, u_step)],
        contributions=[jc],
    )
    K_bc, _ = prob_h.assemble_system()
    cond_h = float(np.linalg.cond(np.asarray(K_bc.todense())))
    assert np.isfinite(cond_h) and cond_h < 1e7, f"Ill-conditioned sliver matrix: cond={cond_h:.3e}"

    sol_cg = prob_h.solve(
        fx.SolverConfig(method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13)
    )
    assert bool(sol_cg.solver_info.converged)
    # When offset_factor != 0 and |offset_factor| > snap_tol (1e-12), cells straddle Gamma and reproduce jump!
    if abs(offset_factor) > 1e-12:
        assert sol_cg.l2_error(u_step) < 1e-7

    # 2. 2D RidgeEnrichment + BimaterialPhysics grazing mesh line x = 0.5 by 1e-9 * h
    k_n, k_p = 1.0, 25.0

    def u_kink(x):
        dx = np.asarray(x, dtype=np.float64)[:, 0] - x_cut
        return np.where(dx < 0.0, dx / k_n, dx / k_p)

    xsp_r = xfem.XFEMSpace(
        mesh_2d, n_components=1, enrichments=xfem.RidgeEnrichment(ls_2d, mode="moes", support_tol=1e-5)
    )
    phys_bi = xfem.BimaterialPhysics(
        fx.HeatDiffusion(conductivity=k_n, dim=2),
        fx.HeatDiffusion(conductivity=k_p, dim=2),
        ls_2d,
    )
    prob_r = xfem.XFEMProblem(
        xsp_r, phys_bi, dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh_2d, u_kink)]
    )
    K_r, _ = prob_r.assemble_system()
    cond_r = float(np.linalg.cond(np.asarray(K_r.todense())))
    assert np.isfinite(cond_r) and cond_r < 1e7
    sol_r = prob_r.solve(
        fx.SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13)
    )
    assert bool(sol_r.solver_info.converged)
    assert sol_r.l2_error(u_kink) < 1e-7


def test_nonlinear_hyperelastic_bimaterial_xfem_solve():
    """Verify nonlinear Hyperelasticity + BimaterialPhysics solves via jetsci Newton-Raphson."""
    mesh = fx.unit_square_quad(5, 5)
    ls = xfem.HyperplaneLevelSet([0.46, 0.5], [1.0, 0.15])
    xsp = xfem.XFEMSpace(
        mesh, n_components=2, enrichments=xfem.RidgeEnrichment(ls, mode="moes")
    )
    phys = xfem.BimaterialPhysics(
        fx.Hyperelasticity(E=80.0, nu=0.3, dim=2, model="neo_hookean"),
        fx.Hyperelasticity(E=400.0, nu=0.3, dim=2, model="neo_hookean"),
        ls,
    )
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, [0.0, 0.0]),
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, [0.04, 0.0]),
    ]
    prob = xfem.XFEMProblem(xsp, phys, dirichlet_bcs=bcs)
    sol = prob.solve(fx.SolverConfig(nonlinear_rtol=1e-9, nonlinear_atol=1e-10))
    assert bool(sol.solver_info.converged)
    assert float(sol.residual_norm) < 1e-9
