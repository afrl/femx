"""Independent black-box acceptance & challenger tests for R3: Enrichments (XFEM)
across 1D, 2D, and 3D (cut quadrature, weak bimaterial discontinuities, strong Heaviside jumps
& cracks, Nitsche interfaces, 2D/3D crack-tip branch enrichments, CustomEnrichment, and sliver conditioning).
"""

from __future__ import annotations

import math
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
from femx import (
    CellType,
    DirichletBC,
    FunctionSpace,
    HeatDiffusion,
    LinearElasticity,
    Mesh,
    NeumannBC,
    Problem,
    SolverConfig,
    box_hex,
    box_mixed_tet_hex,
    box_tet,
    get_reference_element,
    rectangle_mixed_tri_quad,
    rectangle_quad,
    rectangle_tri,
    unit_interval,
)
from femx.amr import AdaptiveMesh
from femx.xfem import (
    AnalyticalLevelSet,
    BimaterialPhysics,
    CrackLevelSet,
    CrackTipBranchEnrichment,
    CustomEnrichment,
    HeavisideEnrichment,
    HyperplaneLevelSet,
    InterfaceJumpContribution,
    NitscheInterfaceContribution,
    RidgeEnrichment,
    SphereLevelSet,
    XFEMProblem,
    XFEMSpace,
    build_cut_quadrature,
)


# ---------------------------------------------------------------------------
# 1. Sub-Cell Cut Quadrature: Exact Volume, Interface Measure, & Curved Convergence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "builder",
    [
        lambda: unit_interval(5, degree=1),
        lambda: rectangle_tri(3, 3, degree=1),
        lambda: rectangle_quad(3, 3, degree=1),
        lambda: box_tet(2, 2, 2, degree=1),
        lambda: box_hex(2, 2, 2, degree=1),
    ],
)
def test_r3_cut_quadrature_exact_volume_partition_and_interface_measure_all_5_cell_types(
    builder: Callable[[], Mesh]
) -> None:
    mesh = builder()
    d = mesh.dim
    # Axis-normal plane x_0 = 0.3719 cuts strictly inside elements on [0, 1]^d:
    # Exact vol(Omega^-) = 0.3719, vol(Omega^+) = 0.6281, and measure(Gamma) = 1.0!
    x_cut = 0.3719
    pt = [x_cut] + [0.0] * (d - 1)
    nrm = [1.0] + [0.0] * (d - 1)
    ls = HyperplaneLevelSet(point=pt, normal=nrm)

    ref = get_reference_element(mesh.cell_type, mesh.degree)
    cq = build_cut_quadrature(mesh.vertices, mesh.cells, ref, ls)

    # Standard element volumes for cell-by-cell comparison:
    std_space = FunctionSpace(mesh, n_components=1)
    cell_vols_std = np.asarray(jnp.sum(std_space.batches[0].geometry.JxW, axis=1))
    cell_vols_cut = np.asarray(cq.vol_neg + cq.vol_pos)
    np.testing.assert_allclose(cell_vols_cut, cell_vols_std, rtol=1e-13, atol=1e-13)

    np.testing.assert_allclose(float(jnp.sum(cq.vol_neg)), x_cut, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(float(jnp.sum(cq.vol_pos)), 1.0 - x_cut, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(float(jnp.sum(cq.interface.dsW)), 1.0, rtol=1e-12, atol=1e-12)


def test_r3_curved_sphere_cut_quadrature_convergence_and_rotated_hex_watertightness() -> None:
    # 2D circle of radius R = 0.31 centered at (0.5, 0.5): exact area = pi * R^2, perimeter = 2 * pi * R.
    R = 0.31
    ls2 = SphereLevelSet(center=[0.5, 0.5], radius=R)
    m2 = rectangle_quad(4, 4, degree=1)
    ref_q = get_reference_element(CellType.QUAD, 1)
    cq_coarse = build_cut_quadrature(m2.vertices, m2.cells, ref_q, ls2, n_subrefinements=0)
    cq_fine = build_cut_quadrature(m2.vertices, m2.cells, ref_q, ls2, n_subrefinements=2)

    # Partition of unity of total domain volume [0, 1]^2 == 1.0 at BOTH subrefinement levels:
    np.testing.assert_allclose(float(jnp.sum(cq_coarse.vol_neg + cq_coarse.vol_pos)), 1.0, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(float(jnp.sum(cq_fine.vol_neg + cq_fine.vol_pos)), 1.0, rtol=1e-13, atol=1e-13)

    area_ex = math.pi * (R**2)
    perim_ex = 2.0 * math.pi * R
    err_area_0 = abs(float(jnp.sum(cq_coarse.vol_neg)) - area_ex)
    err_area_2 = abs(float(jnp.sum(cq_fine.vol_neg)) - area_ex)
    assert err_area_2 < err_area_0 * 0.2 and err_area_2 < 2e-3
    assert abs(float(jnp.sum(cq_fine.interface.dsW)) - perim_ex) < 5e-3

    # 3D rotated HEXAHEDRON shared-face orientation invariance under curved SphereLevelSet:
    m3 = box_hex(2, 1, 1, degree=1)
    cells_rot = m3.cells.copy()
    cells_rot[1] = cells_rot[1, [1, 5, 6, 2, 0, 4, 7, 3]]  # +90 deg rotation around y-axis
    ls3 = SphereLevelSet(center=[0.5, 0.45, 0.52], radius=0.33)
    ref_h = get_reference_element(CellType.HEXAHEDRON, 1)
    cq_std = build_cut_quadrature(m3.vertices, m3.cells, ref_h, ls3, n_subrefinements=1)
    cq_rot = build_cut_quadrature(m3.vertices, cells_rot, ref_h, ls3, n_subrefinements=1)
    np.testing.assert_allclose(np.asarray(cq_rot.vol_neg), np.asarray(cq_std.vol_neg), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        float(jnp.sum(cq_rot.interface.dsW)), float(jnp.sum(cq_std.interface.dsW)), rtol=1e-13, atol=1e-13
    )


# ---------------------------------------------------------------------------
# 2. Weak Discontinuities: Unfitted Bimaterial RidgeEnrichment (1D, 2D, 3D + Mixed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "builder,mode",
    [
        (lambda: unit_interval(5, degree=1), "moes"),
        (lambda: unit_interval(4, degree=2), "moes"),
        (lambda: rectangle_tri(3, 3, degree=1), "moes"),
        (lambda: rectangle_quad(3, 3, degree=1), "abs"),
        (lambda: rectangle_quad(3, 3, degree=2), "moes"),
        (lambda: rectangle_mixed_tri_quad(4, 3, degree=1), "moes"),
        (lambda: box_tet(2, 2, 2, degree=1), "moes"),
        (lambda: box_hex(2, 2, 2, degree=1), "moes"),
        (lambda: box_mixed_tet_hex(2, 2, 2, degree=1), "moes"),
    ],
)
def test_r3_weak_discontinuity_bimaterial_patch_exactness_vs_unenriched_fem(
    builder: Callable[[], Mesh], mode: str
) -> None:
    mesh = builder()
    d = mesh.dim
    k_neg, k_pos = 1.0, 10.0
    # Oblique hyperplane in 1D/2D/single-shape 3D; on 3D mixed tet+hex, test y-normal plane cutting across
    # the x=0.5 mixed interface here, while the oblique-cut 3D mixed diagonal-face case has a dedicated challenger below.
    if mesh.is_mixed and d == 3:
        n_unit = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        p0 = np.array([0.0, 0.431, 0.0], dtype=np.float64)
    else:
        n_raw = np.array([1.0, 0.31, -0.23][:d], dtype=np.float64)
        n_unit = n_raw / np.linalg.norm(n_raw)
        p0 = np.array([0.431] + [0.473] * (d - 1), dtype=np.float64)
    ls = HyperplaneLevelSet(point=p0, normal=n_unit)

    # Exact piecewise-linear u(x) = phi(x) / k_side: continuous u=0 on Gamma, continuous normal flux k*grad(u).n = 1!
    p0_j = jnp.asarray(p0, dtype=jnp.float64)
    n_j = jnp.asarray(n_unit, dtype=jnp.float64)

    def u_exact_scalar(x: jax.Array) -> jax.Array:
        phi = jnp.sum((x - p0_j) * n_j, axis=-1)
        return jnp.where(phi < 0.0, phi / k_neg, phi / k_pos)

    def grad_exact(x: jax.Array) -> jax.Array:
        phi = jnp.sum((x - p0_j) * n_j, axis=-1, keepdims=True)
        k_side = jnp.where(phi < 0.0, k_neg, k_pos)
        return (n_j[None, :] / k_side)[:, None, :]

    bimat = BimaterialPhysics(
        HeatDiffusion(conductivity=k_neg, dim=d),
        HeatDiffusion(conductivity=k_pos, dim=d),
        ls,
    )
    enr = RidgeEnrichment(ls, mode=mode)
    xspace = XFEMSpace(mesh, n_components=1, enrichments=[enr], level_set=ls)
    assert xspace.n_dofs > mesh.n_vertices

    # For mode="moes" (even at degree=2!), all uncut cells must stay in `uncut_std_indices` (zero parasitic blending)!
    if mode == "moes":
        assert len(xspace.uncut_std_indices) + len(xspace.cut_element_indices) == mesh.n_cells

    bc = DirichletBC.on_boundary(mesh, value=lambda x: u_exact_scalar(jnp.asarray(x, dtype=jnp.float64)))
    xsol = XFEMProblem(xspace, bimat, dirichlet_bcs=[bc]).solve(SolverConfig(method="direct"))

    err_l2_xfem = float(xsol.l2_error(lambda x: u_exact_scalar(x)[..., None]))
    err_h1_xfem = float(xsol.h1_seminorm_error(grad_exact))
    assert err_l2_xfem < 1e-11, f"XFEM bimaterial L2 patch error {err_l2_xfem:.3e} on d={d}, mode={mode}"
    assert err_h1_xfem < 1e-10, f"XFEM bimaterial H1 patch error {err_h1_xfem:.3e} on d={d}, mode={mode}"

    # Contrast against unenriched standard FEM on the SAME unfitted mesh (only check on fast 1D/2D cases):
    if d <= 2 and mesh.degree == 1:
        std_sol = Problem(FunctionSpace(mesh, n_components=1), bimat, dirichlet_bcs=[bc]).solve(
            SolverConfig(method="direct")
        )
        err_l2_std = float(std_sol.l2_error(lambda x: u_exact_scalar(x)[..., None]))
        assert err_l2_std > 1e-3 and err_l2_xfem < 1e-8 * err_l2_std


@pytest.mark.parametrize("dim", [2, 3])
def test_r3_curved_elastic_inclusion_2d_and_3d_outperforms_unenriched_fem(dim: int) -> None:
    """Exact Lamé circular (2D) / spherical (3D) stiff inclusion under radial expansion:
    div(sigma) = 0 in both phases, continuous u and radial traction across r = R = 0.31!
    """
    R = 0.31
    center = [0.5] * dim
    ls = SphereLevelSet(center=center, radius=R)

    E_in, nu_in = 200.0, 0.25
    E_out, nu_out = 20.0, 0.25
    lam_in = E_in * nu_in / ((1.0 + nu_in) * (1.0 - 2.0 * nu_in))
    mu_in = E_in / (2.0 * (1.0 + nu_in))
    lam_out = E_out * nu_out / ((1.0 + nu_out) * (1.0 - 2.0 * nu_out))
    mu_out = E_out / (2.0 * (1.0 + nu_out))

    # Inside r < R: u(r) = a_in * r_vec => sigma_rr = (d * lam_in + 2 * mu_in) * a_in
    # Outside r >= R: u(r) = a_out * r_vec + b_out * (R / r)^d * r_vec
    #   => du_r/dr = a_out - (d - 1) * b_out * (R/r)^d, u_theta/r = a_out + b_out * (R/r)^d
    #   => tr(eps) = d * a_out (harmonic/divergence-free!), sigma_rr(R+) = (d * lam_out + 2 * mu_out) * a_out - 2 * (d - 1) * mu_out * b_out
    # Continuity at r = R: a_in = a_out + b_out, and K_in * a_in = K_out * a_out - 2*(d - 1)*mu_out * b_out!
    K_in = dim * lam_in + 2.0 * mu_in
    K_out = dim * lam_out + 2.0 * mu_out
    b_out = 1.0
    a_out = b_out * (K_in + 2.0 * (dim - 1.0) * mu_out) / (K_out - K_in)
    a_in = a_out + b_out
    c_j = jnp.asarray(center, dtype=jnp.float64)

    def u_exact(x: jax.Array) -> jax.Array:
        rv = x - c_j
        r = jnp.maximum(jnp.linalg.norm(rv, axis=-1, keepdims=True), 1e-14)
        u_in = a_in * rv
        u_out = (a_out + b_out * ((R / r) ** dim)) * rv
        return jnp.where(r < R, u_in, u_out)

    form = "plane_strain" if dim == 2 else "3d"
    bimat_el = BimaterialPhysics(
        LinearElasticity(E_in, nu_in, dim=dim, formulation=form),
        LinearElasticity(E_out, nu_out, dim=dim, formulation=form),
        ls,
    )
    mesh = rectangle_quad(8, 8, degree=1) if dim == 2 else box_tet(3, 3, 3, degree=1)
    bc = DirichletBC.on_boundary(mesh, value=lambda x: u_exact(jnp.asarray(x, dtype=jnp.float64)))

    # On curved level sets with sub-refined cut quadrature, `mode="abs"` places the C^0 kink along the
    # true curved zero-level set phi(x) == 0 matching BimaterialPhysics!
    xspace = XFEMSpace(
        mesh,
        n_components=dim,
        enrichments=[RidgeEnrichment(ls, mode="abs")],
        level_set=ls,
        n_subrefinements=1,
    )
    cfg = SolverConfig(method="direct")
    sol_xfem = XFEMProblem(xspace, bimat_el, dirichlet_bcs=[bc]).solve(cfg)
    sol_std = Problem(FunctionSpace(mesh, n_components=dim), bimat_el, dirichlet_bcs=[bc]).solve(cfg)

    err_xfem = float(sol_xfem.l2_error(u_exact))
    err_std = float(sol_std.l2_error(u_exact))
    assert err_xfem < (0.25 * err_std if dim == 2 else 0.68 * err_std), (
        f"{dim}D curved inclusion XFEM ({err_xfem:.4e}) did not beat std FEM ({err_std:.4e})"
    )


# ---------------------------------------------------------------------------
# 3. Strong Discontinuities: Heaviside Jumps, Nitsche Interfaces, & Traction-Free Cracks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "builder",
    [
        lambda: unit_interval(5, degree=1),
        lambda: rectangle_tri(3, 3, degree=1),
        lambda: rectangle_quad(3, 3, degree=1),
        lambda: rectangle_mixed_tri_quad(4, 3, degree=1),
        lambda: box_tet(2, 2, 2, degree=1),
        lambda: box_hex(2, 2, 2, degree=1),
        lambda: box_mixed_tet_hex(2, 2, 2, degree=1),
    ],
)
def test_r3_strong_discontinuity_heaviside_jump_patch_across_all_7_topologies(
    builder: Callable[[], Mesh]
) -> None:
    mesh = builder()
    d = mesh.dim
    # Test oblique hyperplane across 1D, 2D (all shapes), and 3D TETRAHEDRON; axis-normal cut on 3D HEX / mixed
    # here, with dedicated challenger tests below for obliquely cut 3D QUAD boundary facets & mixed diagonal faces.
    if d == 3 and any(cb.cell_type == CellType.HEXAHEDRON for cb in mesh.cell_blocks):
        n_unit = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        p0 = np.array([0.0, 0.463, 0.0], dtype=np.float64)
    else:
        n_raw = np.array([1.0, -0.27, 0.19][:d], dtype=np.float64)
        n_unit = n_raw / np.linalg.norm(n_raw)
        p0 = np.array([0.463] + [0.517] * (d - 1), dtype=np.float64)
    ls = HyperplaneLevelSet(point=p0, normal=n_unit)

    jump_val = 2.5
    p0_j = jnp.asarray(p0, dtype=jnp.float64)
    n_j = jnp.asarray(n_unit, dtype=jnp.float64)

    # Exact piecewise-linear u(x) = 0.6 * x_0 + (0 if phi < 0 else jump_val):
    # continuous flux (grad(u) = [0.6, 0, ...] on both sides -> [[sigma.n]] = 0, Lap(u) = 0) and [[u]] = +2.5!
    def u_exact_scalar(x: jax.Array) -> jax.Array:
        phi = jnp.sum((x - p0_j) * n_j, axis=-1)
        return 0.6 * x[:, 0] + jnp.where(phi < 0.0, 0.0, jump_val)

    phys = HeatDiffusion(conductivity=1.8, dim=d)
    xspace = XFEMSpace(mesh, n_components=1, enrichments=[HeavisideEnrichment(ls)], level_set=ls)
    jump_contrib = InterfaceJumpContribution(
        xspace, phys, jump_value=jump_val, flux_jump=0.0, penalty=80.0, enforce_jump=True
    )
    bc = DirichletBC.on_boundary(mesh, value=lambda x: u_exact_scalar(jnp.asarray(x, dtype=jnp.float64)))

    sol = XFEMProblem(xspace, phys, dirichlet_bcs=[bc], contributions=[jump_contrib]).solve(
        SolverConfig(method="direct")
    )
    err_l2 = float(sol.l2_error(lambda x: u_exact_scalar(x)[..., None]))
    assert err_l2 < 1e-11, f"Heaviside strong jump L2 error {err_l2:.3e} on d={d} ({mesh.cell_blocks})"

    # Verify derived quantity evaluation (`heat_flux = -1.8 * [0.6, 0, ...]`) works on XFEM Solution!
    flux = sol.compute_derived("heat_flux")
    expected_q0 = -1.8 * 0.6
    np.testing.assert_allclose(np.asarray(flux.cell_values[:, 0]), expected_q0, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_r3_nitsche_embedded_dirichlet_interface_1d_2d_3d(dim: int) -> None:
    """Symmetric Nitsche enforcement of u = g_Gamma on an unfitted interior hyperplane Gamma."""
    mesh = (
        unit_interval(6, degree=1)
        if dim == 1
        else (rectangle_quad(4, 4, degree=1) if dim == 2 else box_hex(3, 2, 2, degree=1))
    )
    x_gamma = 0.437
    ls = HyperplaneLevelSet(point=[x_gamma] + [0.0] * (dim - 1), normal=[1.0] + [0.0] * (dim - 1))
    # Exact piecewise-linear V-shape pinned to u = 1.0 at x = x_gamma, u = 0 at x = 0, u = 0 at x = 1:
    u_ex = lambda x: jnp.where(x[:, 0] < x_gamma, x[:, 0] / x_gamma, (1.0 - x[:, 0]) / (1.0 - x_gamma))

    phys = HeatDiffusion(conductivity=1.0, dim=dim)
    xspace = XFEMSpace(mesh, n_components=1, enrichments=[RidgeEnrichment(ls, mode="moes")], level_set=ls)
    nitsche = NitscheInterfaceContribution(xspace, phys, value=1.0, penalty=100.0)
    bcs = [
        DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 0.0) | np.isclose(x[:, 0], 1.0), value=0.0),
    ]
    # On lateral faces in 2D/3D, natural homogeneous Neumann du/dn = 0 is satisfied identically by u_ex(x_0)!
    sol = XFEMProblem(xspace, phys, dirichlet_bcs=bcs, contributions=[nitsche]).solve(SolverConfig(method="direct"))
    assert float(sol.l2_error(lambda x: u_ex(x)[..., None])) < 1e-11


@pytest.mark.parametrize("dim", [2, 3])
def test_r3_traction_free_through_crack_splits_elastic_specimen_cleanly(dim: int) -> None:
    """A traction-free through-crack at y = 0.513 (`HeavisideEnrichment` + natural zero crack traction)
    decouples bottom half (clamped u = 0) from top half (displaced u_y = 0.1, u_other = 0):
    exact displacement is rigid-body translation on top half with ZERO strain/stress everywhere!
    """
    mesh = rectangle_quad(3, 3, degree=1) if dim == 2 else box_hex(2, 3, 2, degree=1)
    y_crack = 0.513
    pt = [0.0, y_crack] + ([0.0] if dim == 3 else [])
    nrm = [0.0, 1.0] + ([0.0] if dim == 3 else [])
    ls = HyperplaneLevelSet(point=pt, normal=nrm)

    form = "plane_strain" if dim == 2 else "3d"
    phys = LinearElasticity(E=100.0, nu=0.25, dim=dim, formulation=form)
    xspace = XFEMSpace(mesh, n_components=dim, enrichments=[HeavisideEnrichment(ls)], level_set=ls)
    crack_free = InterfaceJumpContribution(xspace, phys, enforce_jump=False)

    top_disp = [0.0, 0.1] + ([0.0] if dim == 3 else [])
    bcs = [
        DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 1], 0.0), value=[0.0] * dim),
        DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 1], 1.0), value=top_disp),
        # Also prevent rigid x (and z) drift of the severed top half on one top corner node:
    ]

    def u_exact(x: jax.Array) -> jax.Array:
        top = jnp.asarray(top_disp, dtype=jnp.float64)[None, :]
        return jnp.where((x[:, 1:2] >= y_crack), jnp.broadcast_to(top, x.shape), jnp.zeros_like(x))

    sol = XFEMProblem(xspace, phys, dirichlet_bcs=bcs, contributions=[crack_free]).solve(
        SolverConfig(method="direct")
    )
    assert float(sol.l2_error(u_exact)) < 1e-11
    vm = sol.compute_derived("von_mises")
    np.testing.assert_allclose(np.asarray(vm.cell_values), 0.0, atol=1e-10)


# ---------------------------------------------------------------------------
# 4. 2D & 3D CrackTipBranchEnrichment (Mode-I Singularity) & 1D/2D/3D CustomEnrichment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
def test_r3_crack_tip_branch_enrichment_captures_sqrt_r_singularity_2d_and_3d(dim: int) -> None:
    """Harmonic Mode-III / antiplane fracture benchmark u(r, theta) = sqrt(r) * sin(theta / 2) on [0, 1]^d
    with horizontal crack along y = 0.513, x <= 0.517 (tip strictly inside central element!):
    Laplacian(u) == 0 everywhere, traction-free du/dn == 0 on crack faces theta = +-pi, jump [[u]] = 2*sqrt(r)!
    """
    x_tip, y_tip = 0.517, 0.513
    pt = [x_tip, y_tip] + ([0.0] if dim == 3 else [])
    nrm = [0.0, 1.0] + ([0.0] if dim == 3 else [])
    tan = [1.0, 0.0] + ([0.0] if dim == 3 else [])
    crack_ls = CrackLevelSet(point=pt, normal=nrm, tangent=tan)

    def u_mode_scalar(x: jax.Array) -> jax.Array:
        dx = x[:, 0] - x_tip
        dy = x[:, 1] - y_tip
        r = jnp.sqrt(dx**2 + dy**2)
        theta = jnp.arctan2(dy, dx)
        return jnp.sqrt(r) * jnp.sin(0.5 * theta)

    mesh = rectangle_quad(5, 5, degree=1) if dim == 2 else box_hex(3, 3, 1, degree=1)
    phys = HeatDiffusion(conductivity=1.0, dim=dim)
    bc = DirichletBC.on_boundary(mesh, value=lambda x: u_mode_scalar(jnp.asarray(x, dtype=jnp.float64)))

    xspace = XFEMSpace(
        mesh,
        n_components=1,
        enrichments=[
            HeavisideEnrichment(crack_ls),
            CrackTipBranchEnrichment(crack_ls, cutoff_radius=0.35),
        ],
        level_set=crack_ls,
    )
    cfg = SolverConfig(method="direct")
    sol_xfem = XFEMProblem(xspace, phys, dirichlet_bcs=[bc]).solve(cfg)
    sol_std = Problem(FunctionSpace(mesh, n_components=1), phys, dirichlet_bcs=[bc]).solve(cfg)

    err_xfem = float(sol_xfem.l2_error(lambda x: u_mode_scalar(x)[..., None]))
    err_std = float(sol_std.l2_error(lambda x: u_mode_scalar(x)[..., None]))
    assert err_xfem < 0.35 * err_std, (
        f"{dim}D CrackTipBranchEnrichment ({err_xfem:.4e}) did not strongly beat unenriched FEM ({err_std:.4e})"
    )


@pytest.mark.parametrize(
    "dim,builder",
    [
        (1, lambda: unit_interval(4, degree=1)),
        (2, lambda: rectangle_quad(3, 3, degree=1)),
        (3, lambda: box_hex(2, 2, 2, degree=1)),
    ],
)
def test_r3_custom_enrichment_localized_subelement_feature_1d_2d_3d(
    dim: int, builder: Callable[[], Mesh]
) -> None:
    """Localized Gaussian bump enrichment on a coarse mesh captures sub-element peak far more accurately
    than unenriched FEM across 1D, 2D, and 3D (also exercising single-element enrichment!).
    """
    mesh = builder()
    center = jnp.asarray([0.5] * dim, dtype=jnp.float64)
    bump_fn = lambda x: jnp.exp(-35.0 * jnp.sum((x - center) ** 2, axis=-1))

    def u_pt(pt: jax.Array) -> jax.Array:
        return 0.25 * pt[0] + jnp.exp(-35.0 * jnp.sum((pt - center) ** 2))

    hess = jax.hessian(u_pt)
    u_vec = jax.vmap(u_pt)
    rhs_vec = jax.vmap(lambda pt: -jnp.trace(hess(pt)))

    # Enrich all nodes via partition-of-unity CustomEnrichment(multiply_by_bubble=False):
    # Note sum_I N_I(x) * (psi(x) - psi(x_I)) + sum_I N_I(x) * psi(x_I) == psi(x) EXACTLY!
    enr = CustomEnrichment(
        bump_fn,
        node_selector=np.arange(mesh.n_vertices, dtype=np.int32),
        multiply_by_bubble=False,
    )
    xspace = XFEMSpace(mesh, n_components=1, enrichments=[enr], quadrature_degree=6)
    phys = HeatDiffusion(conductivity=1.0, dim=dim)
    bc = DirichletBC.on_boundary(mesh, value=lambda x: u_vec(jnp.asarray(x, dtype=jnp.float64)))

    sol_xfem = XFEMProblem(xspace, phys, dirichlet_bcs=[bc], body_force=rhs_vec).solve(SolverConfig(method="direct"))
    sol_std = Problem(
        FunctionSpace(mesh, n_components=1, quadrature_degree=6), phys, dirichlet_bcs=[bc], body_force=rhs_vec
    ).solve(SolverConfig(method="direct"))

    err_xfem = float(sol_xfem.l2_error(lambda x: u_vec(x)[..., None]))
    err_std = float(sol_std.l2_error(lambda x: u_vec(x)[..., None]))
    assert err_xfem < (0.30 * err_std if dim == 3 else 0.05 * err_std)

    # Also verify single-element cell-local CustomEnrichment (`elements=[0]`) leaves all other cells in `uncut_std_indices`!
    enr_single = CustomEnrichment(bump_fn, elements=[0], cell_local=True, multiply_by_bubble=True)
    xsp_single = XFEMSpace(mesh, n_components=1, enrichments=[enr_single])
    assert len(xsp_single.uncut_std_indices) == mesh.n_cells - 1
    sol_single = XFEMProblem(xsp_single, phys, dirichlet_bcs=[bc], body_force=rhs_vec).solve(
        SolverConfig(method="direct")
    )
    assert jnp.all(jnp.isfinite(sol_single.u_flat))


# ---------------------------------------------------------------------------
# 5. Sliver-Cut Conditioning (`support_tol`) & Combined Non-Conforming AMR + XFEM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("eps_offset", [1e-9, 1e-7, 1e-4])
def test_r3_sliver_cut_near_vertex_conditioning_and_iterative_jetsci_solvers(eps_offset: float) -> None:
    """When an interface passes within 1e-9 .. 1e-4 of mesh vertices (sliver cuts), `support_tol`
    prevents rank-deficient / ill-conditioned enrichment modes so CG+AMG and CG+BlockJacobi converge cleanly!
    """
    mesh = rectangle_quad(4, 4, degree=1)  # grid lines at 0.0, 0.25, 0.5, 0.75, 1.0
    x_sliver = 0.5 + eps_offset
    ls = HyperplaneLevelSet(point=[x_sliver, 0.0], normal=[1.0, 0.0])

    # 1. Scalar bimaterial with CG + AMG:
    bimat = BimaterialPhysics(HeatDiffusion(1.0, dim=2), HeatDiffusion(8.0, dim=2), ls)
    xsp_ridge = XFEMSpace(mesh, n_components=1, enrichments=[RidgeEnrichment(ls, support_tol=1e-4)], level_set=ls)
    bcs_s = [
        DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 0.0), value=0.0),
        DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=1.0),
    ]
    sol_s = XFEMProblem(xsp_ridge, bimat, dirichlet_bcs=bcs_s).solve(
        SolverConfig(method="cg", preconditioner="amg", rtol=1e-10, atol=1e-12, max_iter=300)
    )
    assert jnp.all(jnp.isfinite(sol_s.u_flat)) and float(sol_s.residual_norm) < 1e-9

    # 2. Vector Heaviside jump elasticity with CG + BlockJacobi:
    phys_el = LinearElasticity(E=100.0, nu=0.25, dim=2, formulation="plane_strain")
    xsp_heav = XFEMSpace(mesh, n_components=2, enrichments=[HeavisideEnrichment(ls, support_tol=1e-4)], level_set=ls)
    jc = InterfaceJumpContribution(xsp_heav, phys_el, jump_value=[0.05, 0.0], penalty=80.0, enforce_jump=True)
    bcs_el = [
        DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 0.0), value=[0.0, 0.0]),
        DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.1, 0.0]),
    ]
    sol_el = XFEMProblem(xsp_heav, phys_el, dirichlet_bcs=bcs_el, contributions=[jc]).solve(
        SolverConfig(method="cg", preconditioner="block_jacobi", rtol=1e-10, atol=1e-12, max_iter=500)
    )
    assert jnp.all(jnp.isfinite(sol_el.u_flat)) and float(sol_el.residual_norm) < 1e-8


def test_r3_xfem_on_nonconforming_amr_mesh_with_hanging_nodes_patch_exactness() -> None:
    """XFEM bimaterial enrichment on a locally adapted non-conforming `AdaptiveMesh` with hanging nodes
    enforces both hanging-node continuity AND unfitted interface kink to machine precision!
    """
    am = AdaptiveMesh(rectangle_quad(3, 3, degree=1))
    nc_mesh = am.adapt(refine_cells=[0, 4], balance=True).mesh
    ls = HyperplaneLevelSet(point=[0.613, 0.0], normal=[1.0, 0.0])
    k_neg, k_pos = 1.0, 5.0
    u_ex = lambda x: jnp.where(x[:, 0] < 0.613, (x[:, 0] - 0.613) / k_neg, (x[:, 0] - 0.613) / k_pos)

    xspace = XFEMSpace(
        nc_mesh,
        n_components=1,
        enrichments=[RidgeEnrichment(ls, mode="moes")],
        level_set=ls,
        hierarchy=am,
    )
    assert len(xspace.hanging_constraints) > 0
    bimat = BimaterialPhysics(HeatDiffusion(k_neg, dim=2), HeatDiffusion(k_pos, dim=2), ls)
    bc = DirichletBC.on_boundary(nc_mesh, value=lambda x: u_ex(jnp.asarray(x, dtype=jnp.float64)))
    sol = XFEMProblem(xspace, bimat, dirichlet_bcs=[bc]).solve(SolverConfig(method="direct"))
    assert float(sol.l2_error(lambda x: u_ex(x)[..., None])) < 1e-11


def test_r3_challenger_3d_hex_oblique_boundary_cut_heaviside_patch() -> None:
    """3D HEXAHEDRON with an oblique Heaviside jump plane cutting QUAD boundary facets into uneven sub-polygons
    must project discontinuous boundary Dirichlet traces via cut-facet quadrature to machine precision.
    """
    mesh = box_hex(2, 2, 2, degree=1)
    n_raw = np.array([1.0, -0.27, 0.19], dtype=np.float64)
    n_unit = n_raw / np.linalg.norm(n_raw)
    p0 = np.array([0.463, 0.517, 0.517], dtype=np.float64)
    ls = HyperplaneLevelSet(point=p0, normal=n_unit)
    p0_j, n_j = jnp.asarray(p0), jnp.asarray(n_unit)
    u_ex = lambda x: 0.6 * x[:, 0] + jnp.where(jnp.sum((x - p0_j) * n_j, axis=-1) < 0.0, 0.0, 2.5)

    phys = HeatDiffusion(conductivity=1.8, dim=3)
    xspace = XFEMSpace(mesh, n_components=1, enrichments=[HeavisideEnrichment(ls)], level_set=ls)
    jc = InterfaceJumpContribution(xspace, phys, jump_value=2.5, flux_jump=0.0, penalty=80.0, enforce_jump=True)
    bc = DirichletBC.on_boundary(mesh, value=lambda x: u_ex(jnp.asarray(x, dtype=jnp.float64)))
    sol = XFEMProblem(xspace, phys, dirichlet_bcs=[bc], contributions=[jc]).solve(SolverConfig(method="direct"))
    assert float(sol.l2_error(lambda x: u_ex(x)[..., None])) < 1e-11


def test_r3_challenger_3d_mixed_tet_hex_oblique_interface_cut_patch() -> None:
    """3D mixed TET+HEX mesh cut obliquely across the shared HEX-quad / 2-TET-triangle interface
    must enforce C^0 conformity of the RidgeEnrichment trace on the split quad face.
    """
    mesh = box_mixed_tet_hex(2, 2, 2, degree=1)
    n_raw = np.array([1.0, 0.31, -0.23], dtype=np.float64)
    n_unit = n_raw / np.linalg.norm(n_raw)
    p0 = np.array([0.431, 0.473, 0.473], dtype=np.float64)
    ls = HyperplaneLevelSet(point=p0, normal=n_unit)
    p0_j, n_j = jnp.asarray(p0), jnp.asarray(n_unit)
    u_ex = lambda x: jnp.where(
        jnp.sum((x - p0_j) * n_j, axis=-1) < 0.0,
        jnp.sum((x - p0_j) * n_j, axis=-1) / 1.0,
        jnp.sum((x - p0_j) * n_j, axis=-1) / 10.0,
    )
    bimat = BimaterialPhysics(HeatDiffusion(1.0, dim=3), HeatDiffusion(10.0, dim=3), ls)
    xspace = XFEMSpace(mesh, n_components=1, enrichments=[RidgeEnrichment(ls, mode="moes")], level_set=ls)
    bc = DirichletBC.on_boundary(mesh, value=lambda x: u_ex(jnp.asarray(x, dtype=jnp.float64)))
    sol = XFEMProblem(xspace, bimat, dirichlet_bcs=[bc]).solve(SolverConfig(method="direct"))
    assert float(sol.l2_error(lambda x: u_ex(x)[..., None])) < 1e-11
