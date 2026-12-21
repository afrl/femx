"""Independent black-box acceptance & challenger tests for R1 (h-p refinement & hanging nodes)
and R4 (jetsci changing-DoF & incremental operator/preconditioner workflows).
"""

from __future__ import annotations

from pathlib import Path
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
    read_mesh,
    rectangle_mixed_tri_quad,
    rectangle_quad,
    rectangle_tri,
    unit_interval,
    write_vtu,
)
from femx.fem import (
    assemble_element_stiffness_blocks,
    assemble_tangent_csr,
    build_hp_constraints,
    compute_element_geometry,
)
from femx.reference.basis import lagrange_phi_point_jax

import jetsci
from jetsci.distributed import (
    DistributedAdditiveSchwarzPreconditioner,
    DistributedBlockJacobiPreconditioner,
    DistributedLinearSolverConfig,
    DistributedPETScConfig,
    DistributedPETScLinearSolver,
    DistributedPartition,
    InProcessCommGroup,
    assemble_distributed_csr,
    assemble_distributed_incremental_csr,
    build_distributed_assembly_plan,
    build_distributed_incremental_csr_plan,
    create_mock_petsc_world,
    scatter_global_vector,
    solve_distributed_linear,
)
from jetsci.jax_linear import (
    AMGSymbolicHierarchy,
    BlockJacobiPreconditioner,
    IncrementalCSRPlan,
    JacobiPreconditioner,
    SmoothedAggregationAMG,
    assemble_incremental_csr,
    build_incremental_csr_plan,
)
from jetsci.options import LinearSolverOptions, LinearSolverType, PreconditionerType


# ---------------------------------------------------------------------------
# Shared Black-Box Helpers
# ---------------------------------------------------------------------------


def _merge_degree1_meshes(m_a: Mesh, m_b: Mesh, tol: float = 1e-11) -> Mesh:
    """Concatenate two same-shape degree-1 meshes, welding coincident vertices."""
    assert m_a.cell_type == m_b.cell_type and m_a.degree == 1 and m_b.degree == 1
    verts_all = np.concatenate([m_a.vertices, m_b.vertices], axis=0)
    scale = 1.0 / tol
    keys = np.round(verts_all * scale).astype(np.int64)
    _, unique_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(unique_idx)
    rank_of_group = np.empty_like(order)
    rank_of_group[order] = np.arange(len(order))
    remap = rank_of_group[inv]
    verts_merged = verts_all[unique_idx[order]]
    cells_a = remap[: m_a.n_vertices][m_a.cells]
    cells_b = remap[m_a.n_vertices :][m_b.cells]
    return Mesh(verts_merged, np.concatenate([cells_a, cells_b], axis=0), m_a.cell_type, degree=1)


def _poly_scalar_and_rhs(degree: int, dim: int, kappa: float = 1.7):
    """Exact total-degree `degree` scalar polynomial u(x) and f(x) = -kappa * Laplacian(u)."""

    def u_point(x: jax.Array) -> jax.Array:
        val = jnp.asarray(0.35, dtype=jnp.float64)
        if dim == 1:
            for k in range(1, degree + 1):
                val = val + (0.4 / k) * (x[0] ** k)
        elif dim == 2:
            for i in range(degree + 1):
                for j in range(degree + 1 - i):
                    if i + j > 0:
                        val = val + (0.15 * ((-1.0) ** j) / (i + j + 1.0)) * (x[0] ** i) * (x[1] ** j)
        else:
            for i in range(degree + 1):
                for j in range(degree + 1 - i):
                    for k in range(degree + 1 - i - j):
                        if i + j + k > 0:
                            c = 0.11 * ((-1.0) ** (j + k)) / (i + j + k + 1.0)
                            val = val + c * (x[0] ** i) * (x[1] ** j) * (x[2] ** k)
        return val

    hess_fn = jax.hessian(u_point)
    u_vec = jax.vmap(u_point)
    f_vec = jax.vmap(lambda pt: -kappa * jnp.trace(hess_fn(pt)))
    return u_vec, f_vec


def _poly_tensor_and_rhs(degree: int, dim: int, kappa: float = 1.7):
    """Exact per-axis degree `degree` polynomial in Q_p (contains x^p y^p [z^p] cross terms)."""

    def u_point(x: jax.Array) -> jax.Array:
        p0 = sum((0.25 / (k + 1)) * (x[0] ** k) for k in range(degree + 1))
        if dim == 1:
            return p0
        p1 = sum(((-0.2) ** (k % 2 + 1) / (k + 1)) * (x[1] ** k) for k in range(degree + 1))
        if dim == 2:
            return p0 * p1 + 0.1 * x[0]
        p2 = sum((0.18 / (k + 1)) * (x[2] ** k) for k in range(degree + 1))
        return p0 * p1 * p2 + 0.1 * x[0] - 0.05 * x[2]

    hess_fn = jax.hessian(u_point)
    return jax.vmap(u_point), jax.vmap(lambda pt: -kappa * jnp.trace(hess_fn(pt)))


def _poly_elasticity_and_rhs(degree: int, dim: int, E: float = 110.0, nu: float = 0.28):
    """Exact total-degree `degree` displacement field u(x) and body force -div(sigma(u))."""
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))

    def u_point(x: jax.Array) -> jax.Array:
        comps = []
        for c in range(dim):
            acc = jnp.asarray(0.05 * (c + 1), dtype=jnp.float64)
            for m in range(1, degree + 1):
                acc = acc + (0.08 * ((-1.0) ** (c + m)) / (m + 1.0)) * (x[m % dim] ** m)
                if dim >= 2 and m >= 2:
                    acc = acc + 0.04 * (x[0] ** (m - 1)) * x[1]
                if dim == 3 and m >= 2:
                    acc = acc - 0.03 * x[1] * (x[2] ** (m - 1))
            comps.append(acc)
        return jnp.stack(comps)

    def sigma_point(x: jax.Array) -> jax.Array:
        grad_u = jax.jacfwd(u_point)(x)
        eps = 0.5 * (grad_u + grad_u.T)
        return lam * jnp.trace(eps) * jnp.eye(dim, dtype=jnp.float64) + 2.0 * mu * eps

    def body_point(x: jax.Array) -> jax.Array:
        # d sigma_{ij} / d x_j
        dsigma = jax.jacfwd(sigma_point)(x)  # (i, j, j_deriv)
        return -jnp.einsum("ijj->i", dsigma)

    return jax.vmap(u_point), jax.vmap(body_point)


def _solve_heat_patch(mesh: Mesh, poly_deg: int, *, tensor_product: bool = False, kappa: float = 1.7) -> fx.Solution:
    u_ex, f_ex = (
        _poly_tensor_and_rhs(poly_deg, mesh.dim, kappa=kappa)
        if tensor_product
        else _poly_scalar_and_rhs(poly_deg, mesh.dim, kappa=kappa)
    )
    space = FunctionSpace(mesh, n_components=1)
    physics = HeatDiffusion(conductivity=kappa, dim=mesh.dim)
    bc = DirichletBC.on_boundary(mesh, value=lambda x: u_ex(jnp.asarray(x, dtype=jnp.float64)))
    prob = Problem(space, physics, dirichlet_bcs=[bc], body_force=f_ex)
    sol = prob.solve(SolverConfig(method="direct"))
    err_l2 = float(sol.l2_error(lambda x: u_ex(x)[..., None]))
    err_h1 = float(sol.h1_seminorm_error(jax.vmap(jax.jacfwd(lambda pt: u_ex(pt[None])[0, None]))))
    assert err_l2 < 1e-11, f"Scalar patch L2 error {err_l2:.3e} on {mesh.cell_blocks} (poly_deg={poly_deg})"
    assert err_h1 < 1e-10, f"Scalar patch H1 error {err_h1:.3e} on {mesh.cell_blocks} (poly_deg={poly_deg})"
    return sol


# ---------------------------------------------------------------------------
# 1. Higher-Order Reference Elements (p >= 3), Apex AD, Orientation, & I/O
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cell_type,degree",
    [
        (CellType.INTERVAL, 3),
        (CellType.INTERVAL, 4),
        (CellType.INTERVAL, 5),
        (CellType.TRIANGLE, 3),
        (CellType.TRIANGLE, 4),
        (CellType.TRIANGLE, 5),
        (CellType.QUAD, 3),
        (CellType.QUAD, 4),
        (CellType.TETRAHEDRON, 3),
        (CellType.TETRAHEDRON, 4),
        (CellType.HEXAHEDRON, 3),
        (CellType.HEXAHEDRON, 4),
    ],
)
def test_r1_high_order_reference_kronecker_partition_and_apex_ad(
    cell_type: CellType, degree: int
) -> None:
    ref = get_reference_element(cell_type, degree)
    nodes = ref.reference_nodes
    phi_n, dphi_n = ref.tabulate(nodes)
    np.testing.assert_allclose(phi_n, np.eye(ref.n_nodes), atol=1e-12)

    rng = np.random.default_rng(100 + degree)
    d = cell_type.topological_dim
    if cell_type in (CellType.INTERVAL, CellType.QUAD, CellType.HEXAHEDRON):
        pts = rng.uniform(-0.95, 0.95, size=(12, d))
    else:
        bary = rng.dirichlet(np.ones(d + 1), size=12)
        pts = bary[:, 1:]
    phi, dphi = ref.tabulate(pts)
    np.testing.assert_allclose(phi.sum(axis=1), 1.0, atol=1e-13)
    np.testing.assert_allclose(dphi.sum(axis=1), 0.0, atol=1e-12)

    # Pure-JAX point evaluator + exact jacfwd at simplex apexes (must never NaN or zero out).
    probe_pts = list(pts[:3])
    if cell_type == CellType.TRIANGLE:
        probe_pts.extend([np.array([0.0, 1.0]), np.array([1.0, 0.0]), np.array([0.0, 0.0])])
    elif cell_type == CellType.TETRAHEDRON:
        probe_pts.extend([np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0])])
    probe_arr = np.asarray(probe_pts, dtype=np.float64)
    phi_tab, dphi_tab = ref.tabulate(probe_arr)
    phi_jax = jax.vmap(lambda xi: lagrange_phi_point_jax(cell_type, degree, xi))(jnp.asarray(probe_arr))
    dphi_jax = jax.vmap(jax.jacfwd(lambda xi: lagrange_phi_point_jax(cell_type, degree, xi)))(
        jnp.asarray(probe_arr)
    )
    assert jnp.all(jnp.isfinite(phi_jax)) and jnp.all(jnp.isfinite(dphi_jax))
    np.testing.assert_allclose(np.asarray(phi_jax), phi_tab, atol=1e-12)
    np.testing.assert_allclose(np.asarray(dphi_jax), dphi_tab, atol=1e-11)


@pytest.mark.parametrize("degree", [3, 4])
def test_r1_2d_and_3d_scrambled_cell_orientations_preserve_c0_patch_exactness(degree: int) -> None:
    # 2D TRIANGLE: apply distinct cyclic corner shifts per cell to flip shared edge directions.
    m_tri = rectangle_tri(2, 2, degree=1)
    tri_perms = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    tri_cells = np.array(
        [[row[p] for p in tri_perms[idx % 3]] for idx, row in enumerate(m_tri.cells)], dtype=np.int32
    )
    _solve_heat_patch(Mesh(m_tri.vertices, tri_cells, CellType.TRIANGLE, degree=1).to_degree(degree), degree)

    # 2D QUAD: apply cyclic corner rotations per cell.
    m_quad = rectangle_quad(2, 2, degree=1)
    quad_perms = [(0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2)]
    quad_cells = np.array(
        [[row[p] for p in quad_perms[idx % 4]] for idx, row in enumerate(m_quad.cells)], dtype=np.int32
    )
    _solve_heat_patch(
        Mesh(m_quad.vertices, quad_cells, CellType.QUAD, degree=1).to_degree(degree),
        degree,
        tensor_product=True,
    )

    # 3D TETRAHEDRON: apply distinct even permutations in A_4 per cell to permute shared faces/edges.
    m_tet = box_tet(1, 1, 1, degree=1)
    tet_even_perms = [(0, 1, 2, 3), (1, 2, 0, 3), (0, 2, 3, 1), (1, 0, 3, 2)]
    tet_cells = np.array(
        [[row[p] for p in tet_even_perms[idx % 4]] for idx, row in enumerate(m_tet.cells)], dtype=np.int32
    )
    _solve_heat_patch(Mesh(m_tet.vertices, tet_cells, CellType.TETRAHEDRON, degree=1).to_degree(degree), degree)

    # 3D HEXAHEDRON: rotate second hex by +90 deg around y-axis so shared x=0.5 quad face is rotated!
    m_hex = box_hex(2, 1, 1, degree=1)
    hex_cells = m_hex.cells.copy()
    hex_cells[1] = hex_cells[1, [1, 5, 6, 2, 0, 4, 7, 3]]
    _solve_heat_patch(
        Mesh(m_hex.vertices, hex_cells, CellType.HEXAHEDRON, degree=1).to_degree(degree),
        degree,
        tensor_product=True,
    )


@pytest.mark.parametrize(
    "builder",
    [
        lambda: unit_interval(3, degree=3),
        lambda: rectangle_tri(2, 2, degree=3),
        lambda: rectangle_quad(2, 2, degree=3),
        lambda: box_tet(1, 1, 1, degree=3),
        lambda: box_hex(1, 1, 1, degree=3),
    ],
)
def test_r1_high_order_vtu_round_trip(tmp_path: Path, builder: Callable[[], Mesh]) -> None:
    mesh = builder()
    vtu_path = tmp_path / f"ho_{mesh.cell_type.value}_p3.vtu"
    write_vtu(vtu_path, mesh, point_data={"u": np.linspace(0.0, 1.0, mesh.n_vertices)})
    loaded = read_mesh(vtu_path)
    assert loaded.cell_type == mesh.cell_type
    assert loaded.degree == 3
    assert loaded.n_cells == mesh.n_cells
    assert loaded.n_vertices == mesh.n_vertices
    _solve_heat_patch(loaded, 3)


# ---------------------------------------------------------------------------
# 2. Uniform h- & p-Refinement Patch Tests & Convergence (1D, 2D, 3D + Mixed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "builder,deg",
    [
        (lambda d: unit_interval(4, degree=d), 4),
        (lambda d: rectangle_tri(2, 2, degree=d), 3),
        (lambda d: rectangle_quad(2, 2, degree=d), 4),
        (lambda d: rectangle_mixed_tri_quad(2, 2, degree=d), 3),
        (lambda d: box_tet(1, 1, 1, degree=d), 3),
        (lambda d: box_hex(1, 1, 1, degree=d), 3),
        (lambda d: box_mixed_tet_hex(2, 1, 1, degree=d), 3),
    ],
)
def test_r1_high_order_scalar_and_vector_patch_tests_all_shapes_and_mixed(builder, deg: int) -> None:
    mesh = builder(deg)
    _solve_heat_patch(mesh, deg)

    if mesh.dim >= 2:
        u_el, f_el = _poly_elasticity_and_rhs(deg, mesh.dim)
        space_el = FunctionSpace(mesh, n_components=mesh.dim)
        form = "plane_strain" if mesh.dim == 2 else "3d"
        phys_el = LinearElasticity(E=110.0, nu=0.28, dim=mesh.dim, formulation=form)
        bc_el = DirichletBC.on_boundary(mesh, value=lambda x: u_el(jnp.asarray(x, dtype=jnp.float64)))
        sol_el = Problem(space_el, phys_el, dirichlet_bcs=[bc_el], body_force=f_el).solve(
            SolverConfig(method="direct")
        )
        assert float(sol_el.l2_error(u_el)) < 1e-11


def test_r1_p3_h_convergence_and_exponential_p_convergence_1d_2d_3d() -> None:
    # Smooth manufactured u(x) = prod_i sin(pi * x_i) with homogeneous Dirichlet BCs on [0, 1]^d.
    def run_h_pair(m_coarse: Mesh) -> tuple[float, float, float, float]:
        d = m_coarse.dim

        def u_pt(pt: jax.Array) -> jax.Array:
            return jnp.prod(jnp.sin(jnp.pi * pt))

        u_fn = lambda x: jax.vmap(u_pt)(x)[..., None]
        grad_fn = jax.vmap(lambda pt: jax.grad(u_pt)(pt)[None, :])
        rhs_fn = lambda x: (d * (jnp.pi**2)) * jax.vmap(u_pt)(x)

        errs = []
        for m in (m_coarse, m_coarse.refine(1)):
            sp = FunctionSpace(m, n_components=1)
            bc = DirichletBC.on_boundary(m, value=0.0)
            sol = Problem(sp, HeatDiffusion(conductivity=1.0, dim=d), dirichlet_bcs=[bc], body_force=rhs_fn).solve(
                SolverConfig(method="direct")
            )
            errs.append((float(sol.l2_error(u_fn)), float(sol.h1_seminorm_error(grad_fn))))
        (l2_c, h1_c), (l2_f, h1_f) = errs
        rate_l2 = float(np.log2(l2_c / l2_f))
        rate_h1 = float(np.log2(h1_c / h1_f))
        return rate_l2, rate_h1, l2_f, h1_f

    # p=3 optimal asymptotic rates: L2 ~ O(h^4), H1 ~ O(h^3) across 1D, 2D (tri & quad), and 3D (tet & hex)!
    for base_mesh in (
        unit_interval(4, degree=3),
        rectangle_tri(3, 3, degree=3),
        rectangle_quad(3, 3, degree=3),
        box_tet(2, 2, 2, degree=3),
        box_hex(2, 2, 2, degree=3),
    ):
        rate_l2, rate_h1, _, _ = run_h_pair(base_mesh)
        assert rate_l2 > 3.55, f"Expected p=3 L2 rate ~4.0 on {base_mesh.cell_type}, got {rate_l2:.2f}"
        assert rate_h1 > 2.65, f"Expected p=3 H1 rate ~3.0 on {base_mesh.cell_type}, got {rate_h1:.2f}"

    # Pure p-refinement (p = 1 -> 2 -> 3 -> 4) on fixed coarse meshes in 1D, 2D, and 3D: rapid error decay.
    for fixed_base in (unit_interval(3, degree=1), rectangle_tri(2, 2, degree=1), box_tet(2, 2, 2, degree=1)):
        d = fixed_base.dim
        u_pt = lambda pt: jnp.prod(jnp.sin(jnp.pi * pt))
        u_fn = lambda x: jax.vmap(u_pt)(x)[..., None]
        rhs_fn = lambda x: (d * (jnp.pi**2)) * jax.vmap(u_pt)(x)
        prev_err = np.inf
        for deg in (1, 2, 3, 4):
            m_p = fixed_base.to_degree(deg)
            sol = Problem(
                FunctionSpace(m_p, n_components=1),
                HeatDiffusion(conductivity=1.0, dim=d),
                dirichlet_bcs=[DirichletBC.on_boundary(m_p, value=0.0)],
                body_force=rhs_fn,
            ).solve(SolverConfig(method="direct"))
            err = float(sol.l2_error(u_fn))
            assert err < prev_err * 0.45, f"p-refinement stalled at p={deg} on {fixed_base.cell_type}: {err} vs {prev_err}"
            prev_err = err


# ---------------------------------------------------------------------------
# 3. Conforming Mixed-p Meshes & Tagged Facet Elevation (1D, 2D, 3D + Mixed)
# ---------------------------------------------------------------------------


def test_r1_mixed_p_across_elements_1d_2d_3d_and_tagged_facets() -> None:
    # 1D mixed degrees [2, 4, 3, 2]: exact for quadratic everywhere, and higher-p improves localized feature.
    m1d = unit_interval(4, degree=1).with_cell_degrees([2, 4, 3, 2])
    _solve_heat_patch(m1d, 2)

    # 2D TRIANGLE, QUAD, and mixed TRI+QUAD with variable polynomial degrees p in {2, 3, 4}:
    m_tri_base = rectangle_tri(2, 2, degree=1)
    tri_degs = [2 + (i % 3) for i in range(m_tri_base.n_cells)]  # {2, 3, 4}
    _solve_heat_patch(m_tri_base.with_cell_degrees(tri_degs), 2)

    # Verify tagged boundary FacetBlocks elevate accurately on mixed-p meshes (DirichletBC.from_tag & NeumannBC.from_tag).
    q_base = rectangle_quad(2, 2, degree=1)
    left_fb = fx.FacetBlock(
        cell_type=CellType.INTERVAL,
        degree=1,
        facets=np.array([[0, 3], [3, 6]], dtype=np.int32),
        tags=np.array([1, 1], dtype=np.int32),
    )
    right_fb = fx.FacetBlock(
        cell_type=CellType.INTERVAL,
        degree=1,
        facets=np.array([[2, 5], [5, 8]], dtype=np.int32),
        tags=np.array([2, 2], dtype=np.int32),
    )
    q_tagged = Mesh.from_blocks(
        q_base.vertices,
        q_base.cell_blocks,
        facet_blocks=[left_fb, right_fb],
        boundary_names={"left": 1, "right": 2},
    )
    q_mp = q_tagged.with_cell_degrees([2, 3, 4, 2])
    # Exact u(x, y) = 1.0 + 2.0*x + 0.5*x^2 => du/dx = 2.0 + x => right flux k*du/dn at x=1 is 3*kappa, -k*Lap(u) = -kappa.
    kappa = 2.0
    sp_q = FunctionSpace(q_mp, n_components=1)
    prob_tag = Problem(
        sp_q,
        HeatDiffusion(conductivity=kappa, dim=2),
        dirichlet_bcs=[DirichletBC.from_tag(q_mp, "left", value=1.0)],
        neumann_bcs=[NeumannBC.from_tag(q_mp, "right", value=3.0 * kappa)],
        body_force=lambda x: jnp.full(x.shape[0], -kappa, dtype=jnp.float64),
    )
    sol_tag = prob_tag.solve(SolverConfig(method="direct"))
    err_tag = float(sol_tag.l2_error(lambda x: (1.0 + 2.0 * x[:, 0] + 0.5 * x[:, 0] ** 2)[:, None]))
    assert err_tag < 1e-11

    # 2D mixed TRI+QUAD with mixed degrees {2, 3}:
    m_mix2 = rectangle_mixed_tri_quad(2, 2, degree=1)
    mix2_degs = [2 if i % 2 == 0 else 3 for i in range(m_mix2.n_cells)]
    _solve_heat_patch(m_mix2.with_cell_degrees(mix2_degs), 2)

    # 3D TETRAHEDRON, HEXAHEDRON, and mixed TET+HEX with variable degrees {2, 3}:
    m_tet = box_tet(1, 1, 1, degree=1)
    _solve_heat_patch(m_tet.with_cell_degrees([2 if i % 2 == 0 else 3 for i in range(m_tet.n_cells)]), 2)

    m_hex = box_hex(2, 1, 1, degree=1).with_cell_degrees([2, 3])
    _solve_heat_patch(m_hex, 2)


def test_r1_3d_mixed_tet_hex_p2_and_variable_degrees_patch_test() -> None:
    """3D mixed TET+HEX mesh with degree=2 or variable degrees {2, 3} across the quad-to-2-tri interface
    must pass the exact quadratic (P_2) polynomial patch test to floating-point tolerance.
    """
    _solve_heat_patch(box_mixed_tet_hex(2, 1, 1, degree=2), 2)
    m_mix3 = box_mixed_tet_hex(2, 1, 1, degree=1)
    degs = [2 if i % 2 == 0 else 3 for i in range(m_mix3.n_cells)]
    _solve_heat_patch(m_mix3.with_cell_degrees(degs), 2)


# ---------------------------------------------------------------------------
# 4. Non-Conforming Hanging Nodes, Edges, & Faces (2D & 3D, h- and hp-Interfaces)
# ---------------------------------------------------------------------------


def _build_nonconforming_2d_quad(fine_levels: int = 1, two_level_chain: bool = False) -> tuple[Mesh, int]:
    """Coarse [0, 1]x[0, 1] quad adjacent to refined [1, 2]x[0, 1] quads across x = 1.0."""
    left = rectangle_quad(1, 1, bounds=((0.0, 1.0), (0.0, 1.0)), degree=1)
    right = rectangle_quad(1, 1, bounds=((1.0, 2.0), (0.0, 1.0)), degree=1).refine(fine_levels)
    if two_level_chain:
        # Subdivide only the bottom-left fine cell [1.0, 1.5] x [0.0, 0.5] one more time -> 2-irregular x=1 edge!
        c_centers = right.vertices[right.cells].mean(axis=1)
        idx_sub = int(np.argmin((c_centers[:, 0] - 1.25) ** 2 + (c_centers[:, 1] - 0.25) ** 2))
        keep_mask = np.ones(right.n_cells, dtype=bool)
        keep_mask[idx_sub] = False
        kept_mesh = Mesh(right.vertices, right.cells[keep_mask], CellType.QUAD, degree=1)
        sub_mesh = Mesh(right.vertices, right.cells[[idx_sub]], CellType.QUAD, degree=1).refine(1)
        right = _merge_degree1_meshes(kept_mesh, sub_mesh)
    return _merge_degree1_meshes(left, right), left.n_cells


def _build_nonconforming_2d_tri() -> tuple[Mesh, int]:
    left = rectangle_tri(1, 1, bounds=((0.0, 1.0), (0.0, 1.0)), degree=1)
    right = rectangle_tri(1, 1, bounds=((1.0, 2.0), (0.0, 1.0)), degree=1).refine(1)
    return _merge_degree1_meshes(left, right), left.n_cells


def _build_nonconforming_3d_hex() -> tuple[Mesh, int]:
    left = box_hex(1, 1, 1, bounds=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), degree=1)
    right = box_hex(1, 1, 1, bounds=((1.0, 2.0), (0.0, 1.0), (0.0, 1.0)), degree=1).refine(1)
    return _merge_degree1_meshes(left, right), left.n_cells


def _build_nonconforming_3d_tet() -> tuple[Mesh, int]:
    left = box_tet(1, 1, 1, bounds=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), degree=1)
    right = box_tet(1, 1, 1, bounds=((1.0, 2.0), (0.0, 1.0), (0.0, 1.0)), degree=1).refine(1)
    return _merge_degree1_meshes(left, right), left.n_cells


@pytest.mark.parametrize(
    "nc_builder,p_coarse,p_fine",
    [
        # 2D QUAD: h-refinement (p=1, p=3), 2-level chained hanging node, and hp (p_c < p_f, p_c > p_f)
        (lambda: _build_nonconforming_2d_quad(1), 1, 1),
        (lambda: _build_nonconforming_2d_quad(1), 3, 3),
        (lambda: _build_nonconforming_2d_quad(1, two_level_chain=True), 2, 2),
        (lambda: _build_nonconforming_2d_quad(1), 2, 3),
        (lambda: _build_nonconforming_2d_quad(1), 3, 2),
        # 2D TRIANGLE: h and hp (including p_c > p_f)
        (_build_nonconforming_2d_tri, 2, 2),
        (_build_nonconforming_2d_tri, 2, 3),
        (_build_nonconforming_2d_tri, 3, 2),
        # 3D HEXAHEDRON: h and hp across hanging face + 4 hanging edges (including Q_3 -> Q_2 restriction!)
        (_build_nonconforming_3d_hex, 1, 1),
        (_build_nonconforming_3d_hex, 2, 2),
        (_build_nonconforming_3d_hex, 2, 3),
        (_build_nonconforming_3d_hex, 3, 2),
        # 3D TETRAHEDRON: h and hp across hanging triangular faces + edges (including P_3 -> P_2 restriction!)
        (_build_nonconforming_3d_tet, 1, 1),
        (_build_nonconforming_3d_tet, 2, 2),
        (_build_nonconforming_3d_tet, 2, 3),
        (_build_nonconforming_3d_tet, 3, 2),
    ],
)
def test_r1_nonconforming_hanging_and_hp_interfaces_patch_and_continuity(
    nc_builder, p_coarse: int, p_fine: int
) -> None:
    base_nc, n_coarse = nc_builder()
    degrees = [p_coarse] * n_coarse + [p_fine] * (base_nc.n_cells - n_coarse)
    mesh = base_nc.to_degree(p_coarse) if p_coarse == p_fine else base_nc.with_cell_degrees(degrees)
    p_eff = min(p_coarse, p_fine)

    # 1. Exterior boundary facet cancellation check: NO boundary facet may lie on interior cut x == 1.0!
    for fb in mesh.boundary_facet_blocks():
        f_coords = mesh.vertices[fb.facets]
        on_cut = np.all(np.isclose(f_coords[..., 0], 1.0, atol=1e-8), axis=1)
        assert not np.any(on_cut), f"Interior non-conforming facet at x=1 leaked into boundary_facet_blocks: {fb}"

    # 2. Exact degree-p_eff polynomial patch test (both total-degree P_{p_eff} and Q_{p_eff} on tensor meshes).
    is_tensor = base_nc.cell_type in (CellType.QUAD, CellType.HEXAHEDRON)
    sol = _solve_heat_patch(mesh, p_eff, tensor_product=is_tensor)
    assert len(sol.space.hanging_constraints) > 0

    # 3. Verify continuity across the x = 1.0 non-conforming interface: all interface nodes match u_exact!
    u_nodal = np.asarray(sol.u_flat[: mesh.n_vertices])
    iface_mask = np.isclose(mesh.vertices[:, 0], 1.0, atol=1e-9)
    assert int(iface_mask.sum()) > (2 if mesh.dim == 2 else 4)
    u_ex_fn, _ = (
        _poly_tensor_and_rhs(p_eff, mesh.dim) if is_tensor else _poly_scalar_and_rhs(p_eff, mesh.dim)
    )
    u_iface_ex = np.asarray(u_ex_fn(jnp.asarray(mesh.vertices[iface_mask], dtype=jnp.float64)))
    np.testing.assert_allclose(u_nodal[iface_mask], u_iface_ex, atol=1e-11)


def test_r1_nonconforming_smooth_dirichlet_on_hanging_boundary_and_convergence() -> None:
    """Hanging nodes lying directly on Dirichlet boundary must NOT raise inconsistent constraints,
    and uniform refinement of a non-conforming mesh must converge at O(h^{p+1}) in L2 and O(h^p) in H1.
    """
    # Non-conforming 2D quad mesh on [0, 2] x [0, 1] has hanging boundary nodes at (1.0, 0.0)? No, x=1 edge
    # touches y=0 and y=1 at corners, while refining [1, 2]x[0, 1] puts fine boundary nodes on y=0, y=1; AND if we also
    # have a hanging edge on an exterior boundary? Wait: exterior edges have only 1 cell so no hanging master, whereas
    # an interior non-conforming edge whose endpoint lies on partial/all boundary + a 3D hanging edge ON the exterior
    # boundary! In 3D _build_nonconforming_3d_hex(), the 4 edges of face x=1 lie ON the exterior boundaries y=0, y=1, z=0, z=1!
    # So the 4 hanging edge midpoints at (1, 0.5, 0), (1, 0.5, 1), (1, 0, 0.5), (1, 1, 0.5) ARE simultaneously
    # hanging slave nodes AND exterior Dirichlet boundary vertices!
    m3d_nc, _ = _build_nonconforming_3d_hex()
    m3d_p2 = m3d_nc.to_degree(2)
    u_smooth_3d = lambda pt: jnp.sin(0.7 * jnp.pi * pt[0]) * jnp.cos(0.6 * jnp.pi * pt[1]) * jnp.sin(0.5 * jnp.pi * pt[2] + 0.2)
    rhs_3d = lambda x: ((0.49 + 0.36 + 0.25) * (jnp.pi**2)) * jax.vmap(u_smooth_3d)(x)
    bc_3d = DirichletBC.on_boundary(m3d_p2, value=lambda x: jax.vmap(u_smooth_3d)(jnp.asarray(x, dtype=jnp.float64)))
    sol_3d = Problem(
        FunctionSpace(m3d_p2, n_components=1),
        HeatDiffusion(conductivity=1.0, dim=3),
        dirichlet_bcs=[bc_3d],
        body_force=rhs_3d,
    ).solve(SolverConfig(method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13))
    assert float(sol_3d.residual_norm) < 1e-10
    assert float(sol_3d.l2_error(lambda x: jax.vmap(u_smooth_3d)(x)[..., None])) < 2.5e-2

    # Convergence rate on non-conforming 2D P2 quad mesh family across h -> h/2 -> h/4:
    u_pt = lambda pt: jnp.sin(0.5 * jnp.pi * pt[0]) * jnp.sin(jnp.pi * pt[1])
    u_fn = lambda x: jax.vmap(u_pt)(x)[..., None]
    grad_fn = jax.vmap(lambda pt: jax.grad(u_pt)(pt)[None, :])
    rhs_2d = lambda x: (1.25 * (jnp.pi**2)) * jax.vmap(u_pt)(x)

    l2_errs, h1_errs = [], []
    for ref_lvl in (0, 1, 2):
        n_c = 2**ref_lvl
        m_left = rectangle_quad(n_c, n_c, bounds=((0.0, 1.0), (0.0, 1.0)), degree=1)
        m_right = rectangle_quad(n_c, n_c, bounds=((1.0, 2.0), (0.0, 1.0)), degree=1).refine(1)
        m_lvl = _merge_degree1_meshes(m_left, m_right).to_degree(2)
        sp_lvl = FunctionSpace(m_lvl, n_components=1)
        assert len(sp_lvl.hanging_constraints) > 0
        sol_lvl = Problem(
            sp_lvl,
            HeatDiffusion(conductivity=1.0, dim=2),
            dirichlet_bcs=[DirichletBC.on_boundary(m_lvl, value=0.0)],
            body_force=rhs_2d,
        ).solve(SolverConfig(method="direct"))
        l2_errs.append(float(sol_lvl.l2_error(u_fn)))
        h1_errs.append(float(sol_lvl.h1_seminorm_error(grad_fn)))

    assert np.log2(l2_errs[1] / l2_errs[2]) > 2.8, f"Expected P2 non-conforming L2 rate ~3, got {l2_errs}"
    assert np.log2(h1_errs[1] / h1_errs[2]) > 1.85, f"Expected P2 non-conforming H1 rate ~2, got {h1_errs}"


def test_r1_vector_elasticity_hanging_nodes_remainder_amg_and_block_jacobi() -> None:
    """Vector elasticity on non-conforming meshes with odd/remainder reduced DOFs must solve accurately
    with both BlockJacobi and SmoothedAggregationAMG via jetsci.
    """
    m2_nc, _ = _build_nonconforming_2d_quad(1)
    m2_p2 = m2_nc.to_degree(2)
    # Add 1 scalar roller BC on a single component at (2.0, 0.0) + hanging nodes so n_reduced % 2 == 1!
    u_el, f_el = _poly_elasticity_and_rhs(2, 2)
    sp = FunctionSpace(m2_p2, n_components=2)
    left_bc = DirichletBC.from_predicate(
        m2_p2,
        lambda x: np.isclose(x[:, 0], 0.0),
        value=lambda x: u_el(jnp.asarray(x, dtype=jnp.float64)),
    )
    corner_node = np.where(np.isclose(m2_p2.vertices[:, 0], 2.0) & np.isclose(m2_p2.vertices[:, 1], 0.0))[0]
    roller_bc = DirichletBC(
        nodes=corner_node,
        component=1,
        value=float(u_el(jnp.asarray(m2_p2.vertices[corner_node], dtype=jnp.float64))[0, 1]),
    )
    prob = Problem(
        sp,
        LinearElasticity(E=110.0, nu=0.28, dim=2, formulation="plane_strain"),
        dirichlet_bcs=[left_bc, roller_bc],
        body_force=f_el,
    )
    assert prob._constraint_system is not None
    assert prob._constraint_system.n_reduced % 2 == 1, "Expected odd reduced DOF count to test remainder-safe block_size=2"

    sol_direct = prob.solve(SolverConfig(method="direct"))
    for prec in ("block_jacobi", "amg"):
        sol_iter = prob.solve(SolverConfig(method="cg", preconditioner=prec, rtol=1e-11, atol=1e-13, max_iter=400))
        assert float(sol_iter.residual_norm) < 1e-8, f"CG+{prec} failed on remainder-DOF hanging elasticity"
        np.testing.assert_allclose(np.asarray(sol_iter.u_flat), np.asarray(sol_direct.u_flat), rtol=1e-8, atol=1e-10)


# ---------------------------------------------------------------------------
# 5. R4 Changing-DoF & Incremental Reuse Integration (`jetsci` + `femx`)
# ---------------------------------------------------------------------------


def test_r4_single_process_changing_dofs_incremental_csr_preconditioners_and_solver_reuse() -> None:
    """Changing-DoF transition (elevating 1 element from Q1 to Q2 in a 2D elasticity mesh) reuses
    unchanged CSR entries, BlockJacobi/Jacobi blocks, and stateful JAXLinearSolver cleanly.
    """
    m_old = rectangle_quad(3, 2, degree=1)
    degs_new = [1] * m_old.n_cells
    degs_new[0] = 2  # Locally elevate ONLY element 0 -> adds DOFs and creates hanging constraints!
    m_new = m_old.with_cell_degrees(degs_new)

    phys = LinearElasticity(E=100.0, nu=0.3, dim=2, formulation="plane_strain")
    sp_old = FunctionSpace(m_old, n_components=2)
    sp_new = FunctionSpace(m_new, n_components=2, enforce_hanging_constraints=False)
    assert sp_new.n_dofs > sp_old.n_dofs

    # Map kept corner vertices from m_old -> m_new by physical coordinates.
    scale = 1e11
    old_map = {tuple(np.round(v * scale).astype(np.int64)): idx for idx, v in enumerate(m_old.vertices)}
    kept_old_nodes, kept_new_nodes = [], []
    for new_idx, v in enumerate(m_new.vertices):
        key = tuple(np.round(v * scale).astype(np.int64))
        if key in old_map:
            kept_old_nodes.append(old_map[key])
            kept_new_nodes.append(new_idx)
    kept_old_nodes_arr = np.asarray(kept_old_nodes, dtype=np.int32)
    kept_new_nodes_arr = np.asarray(kept_new_nodes, dtype=np.int32)
    kept_old_dofs = np.stack([2 * kept_old_nodes_arr, 2 * kept_old_nodes_arr + 1], axis=1).ravel()
    kept_new_dofs = np.stack([2 * kept_new_nodes_arr, 2 * kept_new_nodes_arr + 1], axis=1).ravel()

    # Full assembly on old and new spaces:
    params = phys.default_params()
    K_old = assemble_tangent_csr(sp_old, phys, jnp.zeros(sp_old.n_dofs, dtype=jnp.float64), params)
    K_new_ref = assemble_tangent_csr(sp_new, phys, jnp.zeros(sp_new.n_dofs, dtype=jnp.float64), params)

    # Incremental CSR assembly: subtract ONLY old element 0 and add ONLY new elevated element 0!
    old_b0 = sp_old.batches[0]
    K_old_all_blocks = assemble_element_stiffness_blocks(
        sp_old, phys, jnp.zeros(sp_old.n_dofs, dtype=jnp.float64), params
    )
    K_rem_e0 = K_old_all_blocks[0][:1]
    # Find the single degree-2 batch in sp_new:
    elev_batch_idx = [idx for idx, b in enumerate(sp_new.batches) if b.degree == 2][0]
    new_b_elev = sp_new.batches[elev_batch_idx]
    assert new_b_elev.cells_np.shape[0] == 1
    K_new_all_blocks = assemble_element_stiffness_blocks(
        sp_new, phys, jnp.zeros(sp_new.n_dofs, dtype=jnp.float64), params
    )
    K_add_e0 = K_new_all_blocks[elev_batch_idx]

    inc_plan = build_incremental_csr_plan(
        sp_old.sparsity_pattern,
        sp_new.sparsity_pattern,
        kept_old_dofs,
        kept_new_dofs,
        removed_elem_dofs=[old_b0.elem_dofs_np[:1]],
        added_elem_dofs=[new_b_elev.elem_dofs_np],
    )
    assert isinstance(inc_plan, IncrementalCSRPlan)
    K_new_inc = assemble_incremental_csr(K_old, K_rem_e0.ravel(), K_add_e0.ravel(), inc_plan)
    np.testing.assert_allclose(np.asarray(K_new_inc.todense()), np.asarray(K_new_ref.todense()), rtol=1e-13, atol=1e-12)

    # Regularize into SPD operators to test preconditioner & solver updates:
    A_old_spd = fx.CSRMatrix(
        data=K_old.data + jnp.where(K_old.indices == jnp.repeat(jnp.arange(K_old.shape[0], dtype=jnp.int32), jnp.diff(K_old.indptr)), 5.0, 0.0),
        indices=K_old.indices,
        indptr=K_old.indptr,
        shape=K_old.shape,
    )
    A_new_spd = fx.CSRMatrix(
        data=K_new_inc.data
        + jnp.where(
            K_new_inc.indices == jnp.repeat(jnp.arange(K_new_inc.shape[0], dtype=jnp.int32), jnp.diff(K_new_inc.indptr)),
            5.0,
            0.0,
        ),
        indices=K_new_inc.indices,
        indptr=K_new_inc.indptr,
        shape=K_new_inc.shape,
    )

    dirty_new_nodes = np.unique(new_b_elev.cells_np.ravel())
    dirty_new_dofs = np.unique(new_b_elev.elem_dofs_np.ravel())

    jac_old = JacobiPreconditioner.from_csr(A_old_spd)
    jac_inc, n_jac_reused, n_jac_recomp = jac_old.update_incremental(
        A_new_spd, kept_old_dofs, kept_new_dofs, dirty_new_dofs
    )
    jac_ref = JacobiPreconditioner.from_csr(A_new_spd)
    assert n_jac_reused > 0 and n_jac_recomp == len(dirty_new_dofs)
    probe = jnp.linspace(0.2, 1.5, A_new_spd.shape[0], dtype=jnp.float64)
    np.testing.assert_allclose(np.asarray(jac_inc.apply(probe)), np.asarray(jac_ref.apply(probe)), rtol=1e-13, atol=1e-13)

    bj_old = BlockJacobiPreconditioner.from_csr(A_old_spd, block_size=2)
    bj_inc, n_bj_reused, n_bj_recomp = bj_old.update_incremental(
        A_new_spd, kept_old_nodes_arr, kept_new_nodes_arr, dirty_new_nodes
    )
    bj_ref = BlockJacobiPreconditioner.from_csr(A_new_spd, block_size=2)
    assert n_bj_reused > 0 and n_bj_recomp == len(dirty_new_nodes)
    np.testing.assert_allclose(np.asarray(bj_inc.apply(probe)), np.asarray(bj_ref.apply(probe)), rtol=1e-13, atol=1e-13)

    # Stateful JAXLinearSolver.update_operator across changing CSRMatrix sizes:
    opts = LinearSolverOptions(
        linear_solver_type=LinearSolverType.JAX_CG_SCIPY,
        linear_preconditioner_type=PreconditionerType.JAX_JACOBI,
        linear_relative_tol=1e-12,
        linear_absolute_tol=1e-14,
    )
    reusable_solver, _ = jetsci.build_linear_solver_with_reuse(opts, A_old_spd)
    x_old = reusable_solver.solve(jnp.ones(A_old_spd.shape[0], dtype=jnp.float64))
    assert x_old.shape == (A_old_spd.shape[0],)
    with pytest.warns(UserWarning):
        reusable_solver.update_operator(A_new_spd, warn_on_rebuild=True)
    x_new = reusable_solver.solve(probe)
    np.testing.assert_allclose(np.asarray(A_new_spd.matvec(x_new)), np.asarray(probe), rtol=1e-10, atol=1e-11)


def test_r4_distributed_changing_dofs_incremental_csr_schwarz_lockstep_and_petsc_mock() -> None:
    """Multi-rank SPMD changing-DoF solve where Rank 0 refines an element (growing global DOFs) while
    Rank 1's overlap is completely unchanged: verifies lockstep collectives, Schwarz LU reuse on Rank 1,
    and DistributedPETScLinearSolver partition rebuild.
    """
    # Initial 1D chain of 6 cells (7 DOFs: 0..6); Rank 0 owns [0,1,2,3] (cells 0..2), Rank 1 owns [4,5,6] (cells 3..5).
    # Refine cell 0 on Rank 0 into 2 cells inserting new midpoint DOF 7 on Rank 0 -> Rank 1's overlap [3,4,5,6] is untouched!
    group = InProcessCommGroup(size=2, cuda_aware=True)
    mock_petsc = create_mock_petsc_world(group)

    old_edofs = [
        np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32),  # rank 0 owned cells (halo = [4] if needed, here interface is 3)
        np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32),  # rank 1 local indices for global [3, 4, 5, 6] -> halo=[3], owned=[4,5,6] -> local=[4,5,6,3]
    ]
    # Note: DistributedPartition local ordering is strictly [owned..., halo...]!
    # Rank 0 old: owned=[0, 1, 2, 3], halo=[4] -> local=[0, 1, 2, 3, 4], cells (0,1), (1,2), (2,3)
    # Rank 1 old: owned=[4, 5, 6], halo=[3] -> local=[4, 5, 6, 3] -> global cells (3,4)->(3,0), (4,5)->(0,1), (5,6)->(1,2)
    old_owned = [np.array([0, 1, 2, 3], dtype=np.int64), np.array([4, 5, 6], dtype=np.int64)]
    old_halo = [np.array([4], dtype=np.int64), np.array([3], dtype=np.int64)]
    old_loc_edofs = [
        np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32),
        np.array([[3, 0], [0, 1], [1, 2]], dtype=np.int32),
    ]

    # New system (8 global DOFs: 0..7, inserting DOF 7 between 0 and 1 on Rank 0):
    # Rank 0 new: owned=[0, 1, 2, 3, 7], halo=[4] -> local=[0, 1, 2, 3, 7, 4], cells (0,4), (4,1), (1,2), (2,3)
    # Rank 1 new: owned=[4, 5, 6], halo=[3] -> local=[4, 5, 6, 3] -> identical local overlap!
    new_owned = [np.array([0, 1, 2, 3, 7], dtype=np.int64), np.array([4, 5, 6], dtype=np.int64)]
    new_halo = [np.array([4], dtype=np.int64), np.array([3], dtype=np.int64)]
    new_loc_edofs = [
        np.array([[0, 4], [4, 1], [1, 2], [2, 3]], dtype=np.int32),
        np.array([[3, 0], [0, 1], [1, 2]], dtype=np.int32),
    ]

    ke_std = jnp.array([[2.5, -1.0], [-1.0, 2.5]], dtype=jnp.float64)
    ke_fine = jnp.array([[4.5, -2.0], [-2.0, 4.5]], dtype=jnp.float64)

    def spmd_worker(comm):
        r = comm.rank
        part_old = DistributedPartition.from_global_ids(old_owned[r], old_halo[r], 7, comm)
        plan_old = build_distributed_assembly_plan(old_loc_edofs[r], part_old, comm, include_overlap=True)
        K_old_elems = jnp.broadcast_to(ke_std, (3, 2, 2))
        A_old = assemble_distributed_csr(K_old_elems, plan_old, comm)

        part_new = DistributedPartition.from_global_ids(new_owned[r], new_halo[r], 8, comm)
        plan_new = build_distributed_assembly_plan(new_loc_edofs[r], part_new, comm, include_overlap=True)
        K_new_elems = (
            jnp.stack([ke_fine, ke_fine, ke_std, ke_std], axis=0)
            if r == 0
            else jnp.broadcast_to(ke_std, (3, 2, 2))
        )
        A_new_ref = assemble_distributed_csr(K_new_elems, plan_new, comm)

        # Build & execute distributed incremental CSR plan:
        if r == 0:
            kept_old = np.array([0, 1, 2, 3, 4], dtype=np.int32)
            kept_new = np.array([0, 1, 2, 3, 5], dtype=np.int32)
            rem_edofs = np.array([[0, 1]], dtype=np.int32)
            add_edofs = np.array([[0, 4], [4, 1]], dtype=np.int32)
            K_rem = ke_std.ravel()
            K_add = jnp.stack([ke_fine, ke_fine], axis=0).ravel()
        else:
            kept_old = np.array([0, 1, 2, 3], dtype=np.int32)
            kept_new = np.array([0, 1, 2, 3], dtype=np.int32)
            rem_edofs = np.zeros((0, 2), dtype=np.int32)
            add_edofs = np.zeros((0, 2), dtype=np.int32)
            K_rem = jnp.zeros((0,), dtype=jnp.float64)
            K_add = jnp.zeros((0,), dtype=jnp.float64)

        d_inc_plan = build_distributed_incremental_csr_plan(
            plan_old, plan_new, kept_old, kept_new, rem_edofs, add_edofs, comm
        )
        A_new_inc = assemble_distributed_incremental_csr(A_old, K_rem, K_add, d_inc_plan, comm)

        # Lockstep Schwarz preconditioner update: Rank 0 recomputes (overlap_changed=True), Rank 1 reuses LU!
        schwarz_old = DistributedAdditiveSchwarzPreconditioner.from_distributed_csr(A_old)
        schwarz_inc, n_s_reused, n_s_recomp = schwarz_old.update_incremental(
            A_new_inc, overlap_changed=(r == 0)
        )

        # Solve new system with JAX CG+RAS and with reusable DistributedPETScLinearSolver across partition change:
        b_new = jnp.ones(part_new.n_owned, dtype=jnp.float64)
        u_jax, info_jax = solve_distributed_linear(
            A_new_inc,
            b_new,
            part_new,
            comm,
            config=DistributedLinearSolverConfig(method="cg", preconditioner="ras", rtol=1e-12, atol=1e-14),
            symmetric=True,
        )
        u_ref, _ = solve_distributed_linear(
            A_new_ref,
            b_new,
            part_new,
            comm,
            config=DistributedLinearSolverConfig(method="cg", preconditioner="ras", rtol=1e-12, atol=1e-14),
            symmetric=True,
        )

        petsc_solver = DistributedPETScLinearSolver(
            part_old,
            comm,
            config=DistributedPETScConfig(ksp_type="cg", pc_type="bjacobi", rtol=1e-12, atol=1e-14),
            A=A_old,
            petsc_module=mock_petsc[r],
        )
        _, _ = petsc_solver.solve(jnp.ones(part_old.n_owned, dtype=jnp.float64))
        petsc_solver.update_operator(A_new_inc, partition=part_new, warn_on_rebuild=False)
        u_petsc, _ = petsc_solver.solve(b_new)

        return (
            np.asarray(u_jax),
            np.asarray(u_ref),
            np.asarray(u_petsc),
            n_s_reused,
            n_s_recomp,
            bool(info_jax.converged),
            schwarz_inc.lu_factors is schwarz_old.lu_factors,
        )

    results = group.run_spmd(spmd_worker)
    for r in range(2):
        u_jax, u_ref, u_petsc, n_reused, n_recomp, conv, reused_lu_buf = results[r]
        assert conv
        np.testing.assert_allclose(u_jax, u_ref, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(u_petsc, u_ref, rtol=1e-9, atol=1e-11)
        if r == 1:
            assert n_reused > 0 and n_recomp == 0
            assert reused_lu_buf, "Expected untouched Rank 1 to reuse its exact Schwarz LU factor buffer"
        else:
            assert n_recomp > 0
