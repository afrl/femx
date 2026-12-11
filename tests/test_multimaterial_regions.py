"""Verification suite for heterogeneous multi-material regions, Hill plasticity, and discontinuous post-processing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
from femx.physics.base import PhysicsModel


# ---------------------------------------------------------------------------
# 1. Mesh region & boundary tags, Gmsh multi-block I/O, refine / to_quadratic
# ---------------------------------------------------------------------------


def test_gmsh_multiblock_io_and_tag_bcs(tmp_path: Path) -> None:
    """Write a multi-block Gmsh .msh with physical volumes & boundaries, read back, and solve via from_tag."""
    import meshio

    base = fx.unit_square_quad(6, 4)
    verts3 = np.column_stack([base.vertices, np.zeros((base.n_vertices, 1), dtype=np.float64)])
    centroids = base.cell_centroids()
    left_cells = base.cells[centroids[:, 0] < 0.5]
    right_cells = base.cells[centroids[:, 0] >= 0.5]

    # Build 1D boundary line segments for left (x=0) and right (x=1) edges.
    facets = base.boundary_facets()
    f_mid = np.mean(base.vertices[facets], axis=1)
    left_lines = facets[f_mid[:, 0] < 1e-12]
    right_lines = facets[f_mid[:, 0] > 1.0 - 1e-12]
    bottom_lines = facets[f_mid[:, 1] < 1e-12]

    mio = meshio.Mesh(
        points=verts3,
        cells=[
            ("quad", left_cells),
            ("quad", right_cells),
            ("line", left_lines),
            ("line", right_lines),
            ("line", bottom_lines),
        ],
        cell_data={
            "gmsh:physical": [
                np.full(len(left_cells), 10, dtype=np.int32),
                np.full(len(right_cells), 20, dtype=np.int32),
                np.full(len(left_lines), 101, dtype=np.int32),
                np.full(len(right_lines), 102, dtype=np.int32),
                np.full(len(bottom_lines), 103, dtype=np.int32),
            ],
            "gmsh:geometrical": [
                np.full(len(left_cells), 10, dtype=np.int32),
                np.full(len(right_cells), 20, dtype=np.int32),
                np.full(len(left_lines), 101, dtype=np.int32),
                np.full(len(right_lines), 102, dtype=np.int32),
                np.full(len(bottom_lines), 103, dtype=np.int32),
            ],
        },
        field_data={
            "matrix": np.array([10, 2]),
            "inclusion": np.array([20, 2]),
            "left_edge": np.array([101, 1]),
            "right_edge": np.array([102, 1]),
            "bottom_edge": np.array([103, 1]),
        },
    )
    msh_path = tmp_path / "composite.msh"
    meshio.write(msh_path, mio, file_format="gmsh22")

    mesh = fx.read_mesh(msh_path)
    assert mesh.dim == 2
    assert mesh.n_cells == base.n_cells
    assert mesh.region_names == {"matrix": 10, "inclusion": 20}
    assert mesh.boundary_names == {"left_edge": 101, "right_edge": 102, "bottom_edge": 103}
    assert mesh.cells_in_region("matrix").size == len(left_cells)
    assert mesh.cells_in_region("inclusion").size == len(right_cells)
    assert mesh.cells_in_region(10).size == len(left_cells)

    # Solve using string region names & boundary tag BCs.
    space = fx.FunctionSpace(mesh, n_components=2)
    phys = fx.RegionPhysics(
        mesh,
        {
            "matrix": fx.LinearElasticity(dim=2, E=100.0, nu=0.25),
            "inclusion": fx.LinearElasticity(dim=2, E=200.0, nu=0.25),
        },
    )
    bcs = [
        fx.DirichletBC.from_tag(mesh, "left_edge", 0.0, component=0),
        fx.DirichletBC.from_tag(mesh, "bottom_edge", 0.0, component=1),
    ]
    nbcs = [fx.NeumannBC.from_tag(mesh, "right_edge", [10.0, 0.0])]
    sol = fx.Problem(space, phys, bcs, nbcs).solve(fx.SolverConfig(method="direct"))
    assert sol.residual_norm < 1e-12
    assert float(jnp.max(sol.u[:, 0])) > 0.0

    # Verify tag propagation through to_quadratic() and refine().
    q_mesh = mesh.to_quadratic()
    assert q_mesh.region_names == mesh.region_names
    assert q_mesh.boundary_names == mesh.boundary_names
    assert q_mesh.cells_in_region("matrix").size == len(left_cells)
    assert q_mesh.facets_with_tag("right_edge").shape == (len(right_lines), 3)

    r_mesh = mesh.refine(1)
    assert r_mesh.region_names == mesh.region_names
    assert r_mesh.boundary_names == mesh.boundary_names
    assert r_mesh.cells_in_region("matrix").size == 4 * len(left_cells)
    assert r_mesh.cells_in_region("inclusion").size == 4 * len(right_cells)
    assert r_mesh.facets_with_tag("right_edge").shape[0] == 2 * len(right_lines)


# ---------------------------------------------------------------------------
# 2. Analytical bi-material laminate & interface-discontinuous post-processing
# ---------------------------------------------------------------------------


def test_bimaterial_laminate_exact_stress_jump_and_discontinuous_projection() -> None:
    """Plane-strain bi-material laminate with exact 6x jump in sigma_yy across x=0.5."""
    mesh = fx.unit_square_quad(10, 4).with_regions(
        {"left": lambda c: c[:, 0] < 0.5, "right": lambda c: c[:, 0] >= 0.5}
    )
    space = fx.FunctionSpace(mesh, n_components=2)
    E1, nu1 = 100.0, 0.1
    E2, nu2 = 150.0, 0.4
    sig0 = 12.0

    phys = fx.RegionPhysics(
        mesh,
        {
            "left": fx.LinearElasticity(dim=2, E=E1, nu=nu1),
            "right": fx.LinearElasticity(dim=2, E=E2, nu=nu2),
        },
    )
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: (x[:, 1] < 1e-12) | (x[:, 1] > 1.0 - 1e-12), 0.0, component=1
        ),
    ]
    nbcs = [fx.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [sig0, 0.0])]
    sol = fx.Problem(space, phys, bcs, nbcs).solve(fx.SolverConfig(method="direct"))

    # Exact plane-strain 1D uniaxial stress with eps_yy = eps_zz = 0:
    # C_11 = E(1-nu)/((1+nu)(1-2nu)), eps_xx = sig0 / C_11, sig_yy = (nu/(1-nu)) * sig0.
    C11_1 = E1 * (1.0 - nu1) / ((1.0 + nu1) * (1.0 - 2.0 * nu1))
    C11_2 = E2 * (1.0 - nu2) / ((1.0 + nu2) * (1.0 - 2.0 * nu2))
    eps_1 = sig0 / C11_1
    eps_2 = sig0 / C11_2
    x_v = mesh.vertices[:, 0]
    u_x_exact = np.where(x_v <= 0.5, eps_1 * x_v, 0.5 * eps_1 + eps_2 * (x_v - 0.5))
    u_np = np.asarray(sol.u)
    assert np.max(np.abs(u_np[:, 0] - u_x_exact)) < 1e-12
    assert np.max(np.abs(u_np[:, 1])) < 1e-12

    sig_yy_left = (nu1 / (1.0 - nu1)) * sig0
    sig_yy_right = (nu2 / (1.0 - nu2)) * sig0
    assert np.isclose(sig_yy_right / sig_yy_left, 6.0)

    stress = sol.compute_derived("stress")
    iface_nodes = np.flatnonzero(np.abs(mesh.vertices[:, 0] - 0.5) < 1e-12)

    # Global nodal projection smears interface value between left and right limits.
    s_glob = np.asarray(stress.nodal_values("consistent_l2"))
    assert np.all(s_glob[iface_nodes, 1, 1] > sig_yy_left + 1.0)
    assert np.all(s_glob[iface_nodes, 1, 1] < sig_yy_right - 1.0)

    # Subdomain-wise nodal projection recovers exact one-sided limits on x=0.5.
    s_by_reg = stress.nodal_values("consistent_l2", by_region=True)
    assert isinstance(s_by_reg, dict)
    assert set(s_by_reg.keys()) == {"left", "right"}
    s_l = np.asarray(s_by_reg["left"])
    s_r = np.asarray(s_by_reg["right"])
    assert np.allclose(s_l[iface_nodes, 1, 1], sig_yy_left, atol=1e-11)
    assert np.allclose(s_r[iface_nodes, 1, 1], sig_yy_right, atol=1e-11)
    assert np.allclose(s_l[iface_nodes, 0, 0], sig0, atol=1e-11)
    assert np.allclose(s_r[iface_nodes, 0, 0], sig0, atol=1e-11)
    # Vertices strictly outside a region are NaN.
    right_only = np.flatnonzero(mesh.vertices[:, 0] > 0.5 + 1e-12)
    assert np.all(np.isnan(s_l[right_only]))

    # Discontinuous element_nodal_values recovers exact limits per element.
    s_el = np.asarray(stress.element_nodal_values("consistent_l2"))
    left_cells = mesh.cells_in_region("left")
    right_cells = mesh.cells_in_region("right")
    assert np.allclose(s_el[left_cells, :, 1, 1], sig_yy_left, atol=1e-11)
    assert np.allclose(s_el[right_cells, :, 1, 1], sig_yy_right, atol=1e-11)

    # Single-region compute_derived slice matches left region exactly.
    stress_left = sol.compute_derived("stress", region="left")
    assert stress_left.quadrature_values.shape[0] == left_cells.size
    assert np.allclose(np.asarray(stress_left.cell_values)[:, 1, 1], sig_yy_left, atol=1e-11)


# ---------------------------------------------------------------------------
# 3. OrthotropicPlasticity (Hill 1948) & rotated orthotropic elasticity
# ---------------------------------------------------------------------------


def test_orthotropic_plasticity_hill_yield_and_loading_unloading() -> None:
    """Verify Hill directional yield ratios, J2 radial return, and quadratic Newton convergence."""
    # A) Exact J2 pure shear return-mapping
    E, nu, sy, H = 200e3, 0.3, 250.0, 10e3
    j2 = fx.OrthotropicPlasticity.isotropic(dim=2, E=E, nu=nu, sigma_y0=sy, H_iso=H)
    p_j2 = j2.default_params()
    st0 = j2.init_state(1, 1)
    grad_u = jnp.array([[[[0.0, 0.01], [0.0, 0.0]]]])
    _, P, st1 = j2.constitutive_update(
        jnp.zeros((1, 1, 2)), grad_u, jnp.zeros((1, 1, 2)), st0, p_j2
    )
    G = E / (2.0 * (1.0 + nu))
    d_ep_exact = (np.sqrt(3.0) * G * 0.01 - sy) / (3.0 * G + H)
    tau_exact = G * 0.01 - np.sqrt(3.0) * G * d_ep_exact
    assert np.isclose(float(st1["epbar"][0, 0]), d_ep_exact, rtol=1e-12, atol=1e-12)
    assert np.isclose(float(P[0, 0, 0, 1]), tau_exact, rtol=1e-11, atol=1e-10)

    # B) Hill 1948 orthotropic directional yield ratios (R11=1.0, R22=0.6, R12=0.75)
    # Load two identical 3D unit cubes along x vs y and confirm y yields at 0.6x the stress of x!
    mesh3 = fx.unit_cube_hex(1, 1, 1)
    space3 = fx.FunctionSpace(mesh3, n_components=3)
    hill = fx.OrthotropicPlasticity.from_yield_ratios(
        dim=3,
        E_x=100e3,
        E_y=100e3,
        E_z=100e3,
        nu_xy=0.3,
        nu_yz=0.3,
        nu_xz=0.3,
        G_xy=100e3 / 2.6,
        G_yz=100e3 / 2.6,
        G_xz=100e3 / 2.6,
        sigma_y0=200.0,
        R11=1.0,
        R22=0.6,
        R33=1.0,
        R12=0.75,
        H_iso=5e3,
    )
    cfg = fx.SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-11)

    # Uniaxial tension along x at sigma=150 (below R11*200=200 -> elastic!)
    bcs_x = [
        fx.DirichletBC.from_predicate(mesh3, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
        fx.DirichletBC.from_predicate(mesh3, lambda x: x[:, 1] < 1e-12, 0.0, component=1),
        fx.DirichletBC.from_predicate(mesh3, lambda x: x[:, 2] < 1e-12, 0.0, component=2),
    ]
    prob_x = fx.Problem(
        space3,
        hill,
        bcs_x,
        [fx.NeumannBC.on_boundary(mesh3, lambda x: x[:, 0] > 1.0 - 1e-12, [150.0, 0.0, 0.0])],
    )
    sol_x = prob_x.solve(cfg)
    assert float(jnp.max(sol_x.state["epbar"])) == 0.0

    # Same traction 150 along y (above R22*200=120 -> yields!)
    prob_y = fx.Problem(
        space3,
        hill,
        bcs_x,
        [fx.NeumannBC.on_boundary(mesh3, lambda x: x[:, 1] > 1.0 - 1e-12, [0.0, 150.0, 0.0])],
    )
    sol_y = prob_y.solve(cfg)
    assert sol_y.solver_info.iterations <= 6
    assert sol_y.residual_norm < 1e-10
    # Uniaxial y plastic strain: sigma_y_eff = 120, H_eff = R22 * H_iso?
    # For Hill associative flow with sigma_eq = sigma_yy / R22 = 150 / 0.6 = 250 > 200:
    # sigma_eq(epbar) = 200 + 5000 * epbar = 250 -> epbar = 50 / 5000 = 0.01!
    assert np.allclose(np.asarray(sol_y.state["epbar"]), 0.01, rtol=1e-8)

    # C) Unloading to zero load retains exact plastic strain & zero residual norm.
    sol_unload = prob_y.solve(cfg, load_scale=0.0, u0=sol_y.u_flat, state=sol_y.state)
    assert sol_unload.solver_info.iterations <= 4
    assert sol_unload.residual_norm < 1e-10
    assert np.allclose(np.asarray(sol_unload.state["epbar"]), 0.01, rtol=1e-8)
    # Permanent y-elongation = eps_p_yy = (d sigma_eq / d sigma_yy) * epbar = (1/R22) * epbar
    assert np.isclose(float(jnp.max(sol_unload.u[:, 1])), 0.01 / 0.6, rtol=1e-8)


def test_rotated_orthotropic_elasticity() -> None:
    """90-degree rotation of orthotropic LinearElasticity swaps E_x and E_y response."""
    mesh = fx.unit_square_quad(4, 4)
    space = fx.FunctionSpace(mesh, n_components=2)
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 1] < 1e-12, 0.0, component=1),
    ]
    nbcs = [fx.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [10.0, 0.0])]
    m0 = fx.LinearElasticity.orthotropic(
        dim=2, E_x=200.0, E_y=50.0, nu_xy=0.25, G_xy=30.0, angle_deg=0.0
    )
    m90 = fx.LinearElasticity.orthotropic(
        dim=2, E_x=50.0, E_y=200.0, nu_xy=0.25 * 50.0 / 200.0, G_xy=30.0, angle_deg=90.0
    )
    s0 = fx.Problem(space, m0, bcs, nbcs).solve(fx.SolverConfig(method="direct"))
    s90 = fx.Problem(space, m90, bcs, nbcs).solve(fx.SolverConfig(method="direct"))
    assert np.allclose(np.asarray(s0.u), np.asarray(s90.u), rtol=1e-11, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. RegionPhysics block dispatch spy test, integer tags, validation & AD
# ---------------------------------------------------------------------------


class _SpyPlasticity(fx.OrthotropicPlasticity):
    """Subclass recording the element batch size passed into constitutive_update."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.observed_batch_sizes: list[int] = []

    def constitutive_update(self, u_q, grad_u_q, x_q, state, params):
        self.observed_batch_sizes.append(int(grad_u_q.shape[0]))
        return super().constitutive_update(u_q, grad_u_q, x_q, state, params)


def test_region_physics_block_dispatch_and_ad() -> None:
    """Verify plastic model only executes on its own E_fiber cells and AD matches FD across regions."""
    mesh = fx.unit_square_quad(8, 4).with_regions(
        {"matrix": lambda c: c[:, 0] < 0.75, "fiber": lambda c: c[:, 0] >= 0.75}
    )
    n_fiber = mesh.cells_in_region("fiber").size
    assert n_fiber == 8 and mesh.n_cells == 32

    spy_fiber = _SpyPlasticity(
        dim=2,
        E_x=20e3,
        E_y=15e3,
        E_z=15e3,
        nu_xy=0.3,
        nu_yz=0.3,
        nu_xz=0.3,
        G_xy=7e3,
        G_yz=6e3,
        G_xz=6e3,
        sigma_y0=100.0,
        hill_F=0.5,
        hill_G=0.5,
        hill_H=0.5,
        hill_L=1.5,
        hill_M=1.5,
        hill_N=1.5,
        H_iso=2e3,
    )
    phys = fx.RegionPhysics(
        mesh,
        {
            "matrix": fx.LinearElasticity(dim=2, E=10e3, nu=0.3),
            "fiber": spy_fiber,
        },
    )
    space = fx.FunctionSpace(mesh, n_components=2)
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: (x[:, 0] < 1e-12) & (x[:, 1] < 1e-12), 0.0, component=1
        ),
    ]
    nbcs = [fx.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [150.0, 0.0])]
    prob = fx.Problem(space, phys, bcs, nbcs)
    cfg = fx.SolverConfig(method="direct", nonlinear_rtol=1e-12, nonlinear_atol=1e-12)

    sol = prob.solve(cfg)
    assert sol.residual_norm < 1e-9
    # Every batch seen by spy_fiber is either n_fiber (residual/state) or 1 (vmap(jacfwd) over n_fiber).
    # It must NEVER see mesh.n_cells (32)!
    assert spy_fiber.observed_batch_sizes
    assert all(b in (1, n_fiber) for b in spy_fiber.observed_batch_sizes)
    assert mesh.n_cells not in spy_fiber.observed_batch_sizes

    # Derived quantity only on fiber fills matrix with fill_value=0.0
    ep_global = sol.compute_derived("equivalent_plastic_strain", fill_value=0.0)
    matrix_cells = mesh.cells_in_region("matrix")
    fiber_cells = mesh.cells_in_region("fiber")
    assert np.all(np.asarray(ep_global.cell_values)[matrix_cells] == 0.0)
    assert float(jnp.max(ep_global.cell_values[fiber_cells])) > 0.0

    # AD check w.r.t. matrix E and fiber sigma_y0 via differentiable_solve
    solve_fn = prob.differentiable_solve(cfg)
    p0 = phys.default_params()

    def obj(p):
        u = solve_fn(p)
        return 0.5 * jnp.sum(u * u)

    g_ad = jax.grad(obj)(p0)
    eps = 1e-5

    p_p = {**p0, "matrix": {**p0["matrix"], "E": p0["matrix"]["E"] + eps}}
    p_m = {**p0, "matrix": {**p0["matrix"], "E": p0["matrix"]["E"] - eps}}
    fd_E = float((obj(p_p) - obj(p_m)) / (2.0 * eps))
    assert np.isclose(float(g_ad["matrix"]["E"]), fd_E, rtol=1e-6)

    p_p2 = {**p0, "fiber": {**p0["fiber"], "sigma_y0": p0["fiber"]["sigma_y0"] + eps}}
    p_m2 = {**p0, "fiber": {**p0["fiber"], "sigma_y0": p0["fiber"]["sigma_y0"] - eps}}
    fd_sy = float((obj(p_p2) - obj(p_m2)) / (2.0 * eps))
    assert np.isclose(float(g_ad["fiber"]["sigma_y0"]), fd_sy, rtol=1e-6)

    # Multi-step AD check via differentiable_step (2 steps: load to 0.8 then 1.0)
    step_fn = prob.differentiable_step(cfg)
    st0 = prob.init_state()

    def two_step_obj(p):
        u1, st1 = step_fn(p, st0, 0.8, None)
        u2, _ = step_fn(p, st1, 1.0, u1)
        return 0.5 * jnp.sum(u2 * u2)

    g2_ad = jax.grad(two_step_obj)(p0)
    fd2_sy = float((two_step_obj(p_p2) - two_step_obj(p_m2)) / (2.0 * eps))
    assert np.isclose(float(g2_ad["fiber"]["sigma_y0"]), fd2_sy, rtol=1e-6)


def test_region_physics_validation_and_integer_keys() -> None:
    """Validate incomplete coverage errors and integer cell_tag keys."""
    mesh = fx.unit_square_quad(4, 4).with_regions(
        {"a": lambda c: c[:, 0] < 0.5, "b": lambda c: c[:, 0] >= 0.5}
    )
    e1 = fx.LinearElasticity(dim=2, E=10.0, nu=0.2)
    e2 = fx.LinearElasticity(dim=2, E=20.0, nu=0.3)

    # Missing region raises ValueError
    with pytest.raises(ValueError, match="does not cover all mesh cells"):
        fx.RegionPhysics(mesh, {"a": e1})

    # Duplicate resolved tag raises ValueError (with_regions assigns 1-based tags: a=1, b=2)
    with pytest.raises(ValueError, match="Duplicate mesh region tag"):
        fx.RegionPhysics(mesh, {"a": e1, 1: e2})

    # Integer keys work seamlessly
    rp = fx.RegionPhysics(mesh, {1: e1, 2: e2})
    assert rp.is_linear and rp.is_symmetric and not rp.is_stateful


# ---------------------------------------------------------------------------
# 5. Split-interface VTU export
# ---------------------------------------------------------------------------


def test_export_vtu_split_interfaces(tmp_path: Path) -> None:
    """export_vtu(..., split_interfaces=True) duplicates interface vertices with exact jumps."""
    import meshio

    mesh = fx.unit_square_quad(6, 4).with_regions(
        {"left": lambda c: c[:, 0] < 0.5, "right": lambda c: c[:, 0] >= 0.5}
    )
    space = fx.FunctionSpace(mesh, n_components=2)
    phys = fx.RegionPhysics(
        mesh,
        {
            "left": fx.LinearElasticity(dim=2, E=100.0, nu=0.1),
            "right": fx.LinearElasticity(dim=2, E=100.0, nu=0.4),
        },
    )
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: (x[:, 1] < 1e-12) | (x[:, 1] > 1.0 - 1e-12), 0.0, component=1
        ),
    ]
    nbcs = [fx.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [10.0, 0.0])]
    sol = fx.Problem(space, phys, bcs, nbcs).solve(fx.SolverConfig(method="direct"))

    vtu_path = tmp_path / "laminate_split.vtu"
    sol.export_vtu(
        vtu_path,
        derived=["stress", "von_mises"],
        nodal_projection="consistent_l2",
        split_interfaces=True,
    )
    m = meshio.read(vtu_path)
    iface_nodes = np.flatnonzero(np.abs(mesh.vertices[:, 0] - 0.5) < 1e-12)
    assert m.points.shape[0] == mesh.n_vertices + iface_nodes.size

    # Find duplicated vertices at x=0.5 in split mesh: half have sig_yy=10/9, half have 20/3.
    split_iface = np.flatnonzero(np.abs(m.points[:, 0] - 0.5) < 1e-12)
    assert split_iface.size == 2 * iface_nodes.size
    sig_yy_vals = np.sort(m.point_data["stress"][split_iface, 3])  # flattened (2,2) -> index 3 is (1,1)
    assert np.allclose(sig_yy_vals[: iface_nodes.size], 10.0 / 9.0, atol=1e-10)
    assert np.allclose(sig_yy_vals[iface_nodes.size :], 20.0 / 3.0, atol=1e-10)
