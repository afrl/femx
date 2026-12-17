"""Empirical Gate 2 Challenger regression tests: mixed grids, mesh I/O, dynamic geometry/BCs, and top-level JIT."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def _isolate_meshio_sys_modules():
    """Keep optional ``meshio`` out of ``sys.modules`` after tests so later lazy-import tests pass."""
    had_meshio = "meshio" in sys.modules
    try:
        yield
    finally:
        if not had_meshio:
            for mod_name in [k for k in sys.modules if k == "meshio" or k.startswith("meshio.")]:
                sys.modules.pop(mod_name, None)

from femx import (
    CellBlock,
    CellType,
    DirichletBC,
    FacetBlock,
    FunctionSpace,
    HeatDiffusion,
    HeterogeneousPhysics,
    Hyperelasticity,
    IsotropicContinuumDamage,
    LinearElasticity,
    LoadStepSolutions,
    Mesh,
    MockMLSolverInitializer,
    MultiPointConstraint,
    NeumannBC,
    OrthotropicPlasticity,
    PeriodicBC,
    Problem,
    RegionPhysics,
    Solution,
    SolverConfig,
    box_mixed_tet_hex,
    read_mesh,
    rectangle_mixed_tri_quad,
    rectangle_quad,
    rectangle_tri,
    unit_interval,
    write_vtu,
)


def _central_fd(fn, x: jax.Array, eps: float = 1e-6) -> np.ndarray:
    """Central finite-difference gradient of scalar ``fn`` with respect to ``x``."""
    x_np = np.asarray(x, dtype=np.float64)
    flat = x_np.ravel()
    grad = np.zeros_like(flat)
    for i in range(flat.size):
        xp = flat.copy()
        xm = flat.copy()
        xp[i] += eps
        xm[i] -= eps
        grad[i] = (
            float(fn(jnp.asarray(xp.reshape(x_np.shape))))
            - float(fn(jnp.asarray(xm.reshape(x_np.shape))))
        ) / (2.0 * eps)
    return grad.reshape(x_np.shape)


def _make_plasticity_2d() -> OrthotropicPlasticity:
    return OrthotropicPlasticity(
        E_x=100.0,
        E_y=100.0,
        E_z=100.0,
        nu_xy=0.3,
        nu_yz=0.3,
        nu_xz=0.3,
        G_xy=38.46,
        G_yz=38.46,
        G_xz=38.46,
        sigma_y0=1.0,
        H_iso=10.0,
        dim=2,
    )


def _assert_no_tracers(obj, label: str) -> None:
    if obj is None:
        return
    for leaf in jax.tree_util.tree_leaves(obj):
        assert not isinstance(leaf, jax.core.Tracer), f"Leaked Tracer in {label}: {leaf}"


# ---------------------------------------------------------------------------
# 1. Mixed-grid topology & I/O boundaries
# ---------------------------------------------------------------------------


def test_coalescing_duplicate_cell_and_facet_blocks_with_partial_tags() -> None:
    """Coalescing duplicate (cell_type, degree) blocks preserves order, partial tags, and global tag mapping."""
    verts = np.array(
        [
            [0.0, 0.0], [1.0, 0.0], [2.0, 0.0],
            [0.0, 1.0], [1.0, 1.0], [2.0, 1.0],
            [0.0, 2.0], [1.0, 2.0], [2.0, 2.0],
        ],
        dtype=np.float64,
    )
    q_bot = np.array([[0, 1, 4, 3]], dtype=np.int32)
    q_top = np.array([[3, 4, 7, 6]], dtype=np.int32)
    t_bot = np.array([[1, 2, 5], [1, 5, 4]], dtype=np.int32)
    t_top = np.array([[4, 5, 8], [4, 8, 7]], dtype=np.int32)

    blocks = [
        CellBlock(CellType.QUAD, 1, q_bot, cell_tags=np.array([10], dtype=np.int32)),
        CellBlock(CellType.TRIANGLE, 1, t_bot, cell_tags=None),
        CellBlock(CellType.QUAD, 1, q_top, cell_tags=None),
        CellBlock(CellType.TRIANGLE, 1, t_top, cell_tags=np.array([20, 20], dtype=np.int32)),
    ]
    mesh = Mesh.from_blocks(
        verts,
        blocks,
        region_names={"quad_tagged": 10, "tri_tagged": 20},
    )
    assert len(mesh.cell_blocks) == 2
    assert mesh.cell_blocks[0].cell_type == CellType.QUAD
    assert mesh.cell_blocks[1].cell_type == CellType.TRIANGLE
    assert mesh.block_offsets == (0, 2, 6)
    assert np.array_equal(mesh.cell_blocks[0].cell_tags, np.array([10, -1], dtype=np.int32))
    assert np.array_equal(mesh.cell_blocks[1].cell_tags, np.array([-1, -1, 20, 20], dtype=np.int32))
    assert np.array_equal(mesh.cell_tags, np.array([10, -1, -1, -1, 20, 20], dtype=np.int32))
    assert np.array_equal(mesh.cells_in_region("quad_tagged"), np.array([0], dtype=np.int32))
    assert np.array_equal(mesh.cells_in_region("tri_tagged"), np.array([4, 5], dtype=np.int32))
    assert np.array_equal(mesh.cells_in_region(-1), np.array([1, 2, 3], dtype=np.int32))

    b_q = mesh.block_cells_in_region("quad_tagged")
    b_t = mesh.block_cells_in_region("tri_tagged")
    assert np.array_equal(b_q[0], np.array([0], dtype=np.int32)) and b_q[1].size == 0
    assert b_t[0].size == 0 and np.array_equal(b_t[1], np.array([2, 3], dtype=np.int32))

    # Global cell_tags passed alongside interleaved duplicate blocks must follow coalesced order.
    raw_untagged = [
        CellBlock(CellType.QUAD, 1, q_bot),
        CellBlock(CellType.TRIANGLE, 1, t_bot),
        CellBlock(CellType.QUAD, 1, q_top),
        CellBlock(CellType.TRIANGLE, 1, t_top),
    ]
    mesh_global = Mesh(
        verts,
        cell_blocks=raw_untagged,
        cell_tags=np.array([1, 2, 3, 4, 5, 6], dtype=np.int32),
    )
    assert np.array_equal(mesh_global.cell_tags, np.array([1, 4, 2, 3, 5, 6], dtype=np.int32))

    # Duplicate FacetBlocks with partial tags also coalesce cleanly.
    fb1 = FacetBlock(
        CellType.INTERVAL,
        1,
        np.array([[0, 1], [1, 2]], dtype=np.int32),
        tags=np.array([1, 1], dtype=np.int32),
    )
    fb2 = FacetBlock(CellType.INTERVAL, 1, np.array([[6, 7]], dtype=np.int32), tags=None)
    mesh_fb = Mesh.from_blocks(
        verts, blocks, facet_blocks=[fb1, fb2], boundary_names={"bottom": 1}
    )
    assert len(mesh_fb.facet_blocks) == 1
    assert np.array_equal(mesh_fb.facet_blocks[0].tags, np.array([1, 1, -1], dtype=np.int32))
    assert mesh_fb.facets_with_tag("bottom").shape == (2, 2)


def test_mixed_degree_2d_tri_quad_disjoint_mpc_neumann_and_vtu_roundtrip(tmp_path: Path) -> None:
    """2D mixed-degree (deg-2 QUAD + deg-1 TRIANGLE): MPC coupling, multi-degree Neumann, and VTU round-trip."""
    m_q2 = rectangle_quad(2, 2, bounds=((0.0, 1.0), (0.0, 1.0)), degree=2)
    m_t1 = rectangle_tri(2, 2, bounds=((1.0, 2.0), (0.0, 1.0)), degree=1)
    n_vq = m_q2.n_vertices
    verts = np.vstack([m_q2.vertices, m_t1.vertices])
    t1_cells = m_t1.cells + n_vq

    mesh = Mesh.from_blocks(
        verts,
        [
            CellBlock(CellType.QUAD, 2, m_q2.cells, cell_tags=np.full(m_q2.n_cells, 1, dtype=np.int32)),
            CellBlock(CellType.TRIANGLE, 1, t1_cells, cell_tags=np.full(m_t1.n_cells, 2, dtype=np.int32)),
        ],
        region_names={"q2": 1, "t1": 2},
    )
    with pytest.raises(ValueError, match="mixed polynomial degrees"):
        _ = mesh.degree
    with pytest.raises(ValueError, match="boundary_facet_blocks"):
        _ = mesh.boundary_facets()
    with pytest.raises(ValueError):
        _ = mesh.to_quadratic()
    with pytest.raises(ValueError):
        _ = mesh.refine()

    bfbs = mesh.boundary_facet_blocks()
    assert {(fb.cell_type, fb.degree) for fb in bfbs} == {
        (CellType.INTERVAL, 2),
        (CellType.INTERVAL, 1),
    }

    # Build exact linear MPC tie along x = 1 between Q2 interface nodes and P1 interface nodes.
    q_if_nodes = np.flatnonzero(np.abs(m_q2.vertices[:, 0] - 1.0) < 1e-12)
    t_if_nodes = np.flatnonzero(np.abs(m_t1.vertices[:, 0] - 1.0) < 1e-12) + n_vq
    t_by_y = {round(float(verts[n, 1]), 6): int(n) for n in t_if_nodes}
    ys_sorted = sorted(t_by_y.keys())
    mpcs: list[MultiPointConstraint] = []
    for qn in q_if_nodes:
        y = round(float(verts[qn, 1]), 6)
        if y in t_by_y:
            mpcs.append(MultiPointConstraint(int(qn), (t_by_y[y],), (1.0,)))
        else:
            lo = max(yv for yv in ys_sorted if yv < y)
            hi = min(yv for yv in ys_sorted if yv > y)
            mpcs.append(MultiPointConstraint(int(qn), (t_by_y[lo], t_by_y[hi]), (0.5, 0.5)))

    space = FunctionSpace(mesh, n_components=1)
    cfg = SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14)

    # 1) All-outer-boundary Dirichlet linear patch test across MPC-coupled Q2+P1 interface.
    exact = lambda x: 2.0 * x[:, 0] + 3.0 * x[:, 1] + 1.0
    exact_grad = lambda x: jnp.broadcast_to(jnp.array([2.0, 3.0]), (x.shape[0], 2))
    bc_outer = DirichletBC.from_predicate(
        mesh,
        lambda v: (np.abs(v[:, 0]) < 1e-12)
        | (np.abs(v[:, 0] - 2.0) < 1e-12)
        | (np.abs(v[:, 1]) < 1e-12)
        | (np.abs(v[:, 1] - 1.0) < 1e-12),
        exact,
    )
    prob_mpc = Problem(space, HeatDiffusion(dim=2, conductivity=1.0), dirichlet_bcs=[bc_outer], constraints=mpcs)
    sol_mpc = jax.jit(lambda: prob_mpc.solve(cfg))()
    assert sol_mpc.l2_error(exact) < 1e-12
    assert sol_mpc.h1_seminorm_error(exact_grad) < 1e-12

    # 2) Multi-degree NeumannBC spanning BOTH deg-2 and deg-1 INTERVAL FacetBlocks on y = 1.
    exact_y = lambda x: 3.0 * x[:, 1] + 1.0
    bc_bot = DirichletBC.from_predicate(mesh, lambda v: np.abs(v[:, 1]) < 1e-12, exact_y)
    nbc_top = NeumannBC.on_boundary(mesh, lambda mid: np.abs(mid[:, 1] - 1.0) < 1e-12, value=3.0)
    assert nbc_top.facet_blocks is not None and len(nbc_top.facet_blocks) == 2
    prob_n = Problem(
        space,
        HeatDiffusion(dim=2, conductivity=1.0),
        dirichlet_bcs=[bc_bot],
        neumann_bcs=[nbc_top],
        constraints=mpcs,
    )
    sol_n = jax.jit(lambda: prob_n.solve(cfg))()
    assert sol_n.l2_error(exact_y) < 1e-12

    # 3) VTU round-trip and solution export on mixed-degree mesh.
    p_vtu = tmp_path / "mixed_deg.vtu"
    write_vtu(p_vtu, mesh)
    rt = read_mesh(p_vtu)
    assert {(b.cell_type, b.degree) for b in rt.cell_blocks} == {
        (CellType.QUAD, 2),
        (CellType.TRIANGLE, 1),
    }
    assert np.array_equal(rt.cell_tags, mesh.cell_tags)

    p_sol = tmp_path / "mixed_deg_sol.vtu"
    sol_mpc.export_vtu(p_sol, derived=["heat_flux"])
    assert p_sol.exists()


@pytest.mark.parametrize("degree", [1, 2])
def test_mixed_2d_refine_solve_convergence_and_tagged_facets(degree: int) -> None:
    """Mesh.refine() on 2D tri+quad (deg 1 & 2) yields optimal L2/H1 convergence and preserves tagged facets."""
    exact = lambda x: jnp.sin(jnp.pi * x[:, 0]) * jnp.sin(jnp.pi * x[:, 1])
    exact_grad = lambda x: jnp.stack(
        [
            jnp.pi * jnp.cos(jnp.pi * x[:, 0]) * jnp.sin(jnp.pi * x[:, 1]),
            jnp.pi * jnp.sin(jnp.pi * x[:, 0]) * jnp.cos(jnp.pi * x[:, 1]),
        ],
        axis=-1,
    )
    body = lambda x: 2.0 * (jnp.pi ** 2) * jnp.sin(jnp.pi * x[:, 0]) * jnp.sin(jnp.pi * x[:, 1])

    m0 = rectangle_mixed_tri_quad(4, 4, degree=degree).with_regions(
        {"left": lambda c: c[:, 0] < 0.5, "right": lambda c: c[:, 0] >= 0.5}
    )
    # Attach tagged left/right boundary FacetBlock before refining.
    fb0 = m0.boundary_facet_blocks()[0]
    mids = m0.vertices[fb0.facets[:, :2]].mean(axis=1)
    ftags = np.full((fb0.n_facets,), 99, dtype=np.int32)
    ftags[np.abs(mids[:, 0] - 0.0) < 1e-12] = 1
    ftags[np.abs(mids[:, 0] - 1.0) < 1e-12] = 2
    m0 = Mesh.from_blocks(
        m0.vertices,
        m0.cell_blocks,
        region_names=m0.region_names,
        facet_blocks=[FacetBlock(fb0.cell_type, fb0.degree, fb0.facets, tags=ftags)],
        boundary_names={"left": 1, "right": 2, "other": 99},
    )

    m1 = m0.refine(1)
    m2 = m0.refine(2)
    assert m1.n_cells == 4 * m0.n_cells
    assert m2.n_cells == 16 * m0.n_cells
    assert m1.facets_with_tag("left").shape == (8, degree + 1)
    assert m1.facets_with_tag("right").shape == (8, degree + 1)

    errs_l2, errs_h1 = [], []
    cfg = SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14)
    for m in (m0, m1, m2):
        sp = FunctionSpace(m, n_components=1)
        prob = Problem(sp, HeatDiffusion(dim=2, conductivity=1.0), dirichlet_bcs=[DirichletBC.on_boundary(m, 0.0)], body_force=body)
        sol = jax.jit(lambda: prob.solve(cfg))()
        errs_l2.append(sol.l2_error(exact))
        errs_h1.append(sol.h1_seminorm_error(exact_grad))

    rate_l2 = float(np.log2(errs_l2[1] / errs_l2[2]))
    rate_h1 = float(np.log2(errs_h1[1] / errs_h1[2]))
    assert rate_l2 > (2.0 if degree == 1 else 3.0) - 0.15
    assert rate_h1 > (1.0 if degree == 1 else 2.0) - 0.15

    # Verify refined tagged facets work directly with from_tag BCs.
    sp1 = FunctionSpace(m1, n_components=1)
    prob_tag = Problem(
        sp1,
        HeatDiffusion(dim=2, conductivity=1.0),
        dirichlet_bcs=[DirichletBC.from_tag(m1, "left", 1.0)],
        neumann_bcs=[NeumannBC.from_tag(m1, "right", 3.0)],
    )
    sol_tag = jax.jit(lambda: prob_tag.solve(cfg))()
    assert sol_tag.l2_error(lambda x: 3.0 * x[:, 0] + 1.0) < 1e-12


@pytest.mark.parametrize("degree", [1, 2])
def test_3d_tet_hex_tagged_boundary_io_roundtrip_and_from_tag_solve(tmp_path: Path, degree: int) -> None:
    """3D tet+hex with tagged exterior spanning TRIANGLE+QUAD FacetBlocks -> VTU + Gmsh .msh -> from_tag solve."""
    meshio = pytest.importorskip("meshio")
    from femx.mesh.io import _FE_TO_MESHIO

    base = box_mixed_tet_hex(2, 2, 2, degree=degree).with_regions(
        {"hex_slab": lambda c: c[:, 0] < 0.5, "tet_slab": lambda c: c[:, 0] >= 0.5}
    )
    bfbs = base.boundary_facet_blocks()
    assert len(bfbs) == 2

    tagged_fblocks = []
    for fb in bfbs:
        mids = base.vertices[fb.facets[:, : fb.cell_type.n_vertices]].mean(axis=1)
        tags = np.full((fb.n_facets,), 99, dtype=np.int32)
        tags[np.abs(mids[:, 1] - 0.0) < 1e-12] = 1
        tags[np.abs(mids[:, 1] - 1.0) < 1e-12] = 2
        tagged_fblocks.append(FacetBlock(fb.cell_type, fb.degree, fb.facets, tags=tags))

    mesh_tagged = Mesh.from_blocks(
        base.vertices,
        base.cell_blocks,
        region_names=base.region_names,
        facet_blocks=tagged_fblocks,
        boundary_names={"bottom": 1, "top": 2, "other": 99},
    )

    # VTU round-trip preserves all cell blocks and tags.
    p_vtu = tmp_path / f"box_deg{degree}.vtu"
    write_vtu(p_vtu, mesh_tagged)
    rt_vtu = read_mesh(p_vtu)
    assert len(rt_vtu.cell_blocks) == 2
    assert rt_vtu.n_cells == mesh_tagged.n_cells
    assert np.array_equal(rt_vtu.cell_tags, mesh_tagged.cell_tags)

    # Gmsh .msh round-trip preserves all cell blocks, region tags, TRIANGLE+QUAD facet blocks, and boundary names.
    mio_cells = [(_FE_TO_MESHIO[(cb.cell_type, cb.degree)], cb.cells) for cb in mesh_tagged.cell_blocks]
    phys_tags = [cb.cell_tags for cb in mesh_tagged.cell_blocks]
    for fb in mesh_tagged.facet_blocks:
        mio_cells.append((_FE_TO_MESHIO[(fb.cell_type, fb.degree)], fb.facets))
        phys_tags.append(fb.tags)
    field_data = {
        **{n: np.array([t, 3], dtype=np.int32) for n, t in mesh_tagged.region_names.items()},
        **{n: np.array([t, 2], dtype=np.int32) for n, t in mesh_tagged.boundary_names.items()},
    }
    p_msh = tmp_path / f"box_deg{degree}.msh"
    meshio.write(
        str(p_msh),
        meshio.Mesh(
            points=mesh_tagged.vertices,
            cells=mio_cells,
            cell_data={"gmsh:physical": phys_tags},
            field_data=field_data,
        ),
        file_format="gmsh22",
    )
    rt_msh = read_mesh(p_msh)
    assert len(rt_msh.cell_blocks) == 2
    assert len(rt_msh.facet_blocks) == 2
    assert rt_msh.region_names == mesh_tagged.region_names
    assert rt_msh.boundary_names == mesh_tagged.boundary_names
    assert len(rt_msh.facets_with_tag_blocks("bottom")) == 2
    assert len(rt_msh.facets_with_tag_blocks("top")) == 2

    dbc = DirichletBC.from_tag(rt_msh, "bottom", 2.0)
    nbc = NeumannBC.from_tag(rt_msh, "top", 4.0)
    sp = FunctionSpace(rt_msh, n_components=1)
    prob = Problem(sp, HeatDiffusion(dim=3, conductivity=1.0), dirichlet_bcs=[dbc], neumann_bcs=[nbc])
    cfg = SolverConfig(method="cg", preconditioner="amg", rtol=1e-12, atol=1e-14)
    sol = jax.jit(lambda: prob.solve(cfg))()
    assert sol.solver_info.preconditioner == "amg"
    assert sol.l2_error(lambda x: 4.0 * x[:, 1] + 2.0) < 1e-12

    if degree == 1:
        # Also probe vmap(jit) + grad over per-FacetBlock (quad, tri) Neumann overrides on 3D tet+hex!
        v0 = jnp.asarray(rt_msh.vertices, dtype=jnp.float64)
        v_batch = jnp.stack([v0, v0 * jnp.array([1.2, 0.9, 1.1]), v0 * jnp.array([0.85, 1.15, 0.95])])
        d_batch = jnp.array([1.0, 2.0, -0.5], dtype=jnp.float64)
        nq_batch = jnp.array([2.0, 3.0, 1.5], dtype=jnp.float64)
        nt_batch = jnp.array([2.0, 1.0, 2.5], dtype=jnp.float64)
        traces = [0]

        @jax.jit
        def solve_3d(v, d, nq, nt):
            traces[0] += 1
            return prob.solve(cfg, vertices=v, dirichlet_values=d, neumann_values=((nq, nt),))

        sols = jax.vmap(solve_3d)(v_batch, d_batch, nq_batch, nt_batch)
        assert traces[0] == 1
        assert float(jnp.max(jnp.abs(sols.u_flat[0] - (2.0 * v0[:, 1] + 1.0)))) < 1e-11
        for i in (1, 2):
            ref_i = prob.solve(
                cfg,
                vertices=v_batch[i],
                dirichlet_values=d_batch[i],
                neumann_values=((nq_batch[i], nt_batch[i]),),
            )
            assert float(jnp.max(jnp.abs(sols.u_flat[i] - ref_i.u_flat))) < 1e-10

        def loss_n(ntup):
            s = prob.solve(cfg, vertices=v_batch[1], dirichlet_values=d_batch[1], neumann_values=((ntup[0], ntup[1]),))
            return 0.5 * jnp.sum(s.u_flat ** 2)

        ntup0 = jnp.array([3.0, 1.0], dtype=jnp.float64)
        g_ad = np.asarray(jax.jit(jax.grad(loss_n))(ntup0), dtype=np.float64)
        g_fd = _central_fd(loss_n, ntup0, eps=1e-6)
        assert float(np.linalg.norm(g_ad - g_fd) / np.linalg.norm(g_fd)) < 1e-7


def test_read_mesh_multiblock_unsupported_skip_1d_facets_and_lazy_meshio(tmp_path: Path) -> None:
    """Verify read_mesh preserves all blocks, skips unsupported shapes, handles 1D facets, and keeps meshio lazy."""
    # Isolated subprocess check guarantees meshio is never eagerly imported by femx.
    code = (
        "import sys; import femx; "
        "from femx import rectangle_mixed_tri_quad, box_mixed_tet_hex, FunctionSpace, Problem, HeatDiffusion; "
        "m = rectangle_mixed_tri_quad(2, 2); sp = FunctionSpace(m); "
        "assert 'meshio' not in sys.modules, 'meshio was eagerly imported'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Lazy meshio check failed:\n{res.stderr}"

    meshio = pytest.importorskip("meshio")

    # 1) Unsupported pyramid alongside hexahedron + tetrahedron in VTU.
    m3 = box_mixed_tet_hex(2, 2, 2, degree=1)
    h, t = m3.cell_blocks[0].cells, m3.cell_blocks[1].cells
    pyr = np.array([[0, 1, 4, 3, 9]], dtype=np.int32)
    p_pyr = tmp_path / "with_pyr.vtu"
    meshio.write(str(p_pyr), meshio.Mesh(points=m3.vertices, cells=[("hexahedron", h), ("pyramid", pyr), ("tetra", t)]))
    rt_pyr = read_mesh(p_pyr)
    assert len(rt_pyr.cell_blocks) == 2 and rt_pyr.n_cells == m3.n_cells

    # 2) Duplicate blocks without explicit tag key receive distinct 1-based Exodus-style block IDs.
    p_dup = tmp_path / "dup_notags.vtu"
    meshio.write(
        str(p_dup),
        meshio.Mesh(
            points=m3.vertices,
            cells=[("hexahedron", h[:2]), ("tetra", t[:6]), ("hexahedron", h[2:]), ("tetra", t[6:])],
        ),
    )
    rt_dup = read_mesh(p_dup)
    assert len(rt_dup.cell_blocks) == 2
    assert np.array_equal(rt_dup.cell_blocks[0].cell_tags, np.array([1, 1, 3, 3], dtype=np.int32))
    assert np.array_equal(np.unique(rt_dup.cell_blocks[1].cell_tags), np.array([2, 4], dtype=np.int32))

    # 3) 1D quadratic interval mesh with tagged vertex facets via Gmsh.
    m1 = unit_interval(4, degree=2)
    pts1 = np.hstack([m1.vertices, np.zeros((m1.n_vertices, 2))])
    p_1d = tmp_path / "bar_1d.msh"
    meshio.write(
        str(p_1d),
        meshio.Mesh(
            points=pts1,
            cells=[("line3", m1.cells), ("vertex", np.array([[0], [4]], dtype=np.int32))],
            cell_data={"gmsh:physical": [np.ones((m1.n_cells,), dtype=np.int32), np.array([10, 20], dtype=np.int32)]},
            field_data={
                "bar": np.array([1, 1], dtype=np.int32),
                "left": np.array([10, 0], dtype=np.int32),
                "right": np.array([20, 0], dtype=np.int32),
            },
        ),
        file_format="gmsh22",
    )
    rt1 = read_mesh(p_1d)
    assert rt1.dim == 1 and rt1.degree == 2 and len(rt1.facet_blocks) == 1
    assert np.array_equal(rt1.facets_with_tag("left"), np.array([[0]], dtype=np.int32))
    assert np.array_equal(rt1.facets_with_tag("right"), np.array([[4]], dtype=np.int32))


# ---------------------------------------------------------------------------
# 2. Top-level JIT solve(), vmap, solve_load_steps(), stateful, & PyTrees
# ---------------------------------------------------------------------------


def test_vmap_of_jit_solve_mixed_geometries_bcs_linear_nonlinear_and_periodic() -> None:
    """jax.vmap(jax.jit(prob.solve)) across batched geometries & BCs matches individual solves with 1 trace."""
    mesh = rectangle_mixed_tri_quad(4, 2, degree=1)
    space = FunctionSpace(mesh, n_components=1)
    bcs = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0)]
    nbcs = [NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, 1.0)]
    prob = Problem(space, HeatDiffusion(dim=2, conductivity=2.0), dirichlet_bcs=bcs, neumann_bcs=nbcs)

    base_v = jnp.asarray(mesh.vertices, dtype=jnp.float64)
    v_batch = jax.vmap(
        lambda sx, sy, sh: jnp.stack([base_v[:, 0] * sx + sh * base_v[:, 1], base_v[:, 1] * sy], axis=-1)
    )(
        jnp.array([1.0, 1.2, 0.85, 1.5]),
        jnp.array([1.0, 0.9, 1.15, 0.8]),
        jnp.array([0.0, 0.05, -0.04, 0.08]),
    )
    d_batch = jnp.array([0.5, -1.2, 2.3, 0.0], dtype=jnp.float64)
    n_batch = jnp.array([1.0, 2.5, -0.7, 3.1], dtype=jnp.float64)

    for cfg in (
        SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14),
        SolverConfig(method="cg", preconditioner="amg", rtol=1e-12, atol=1e-14),
        SolverConfig(method="direct"),
        SolverConfig(operator="matrix_free", method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14),
    ):
        traces = [0]

        @jax.jit
        def single_solve(v, d, n):
            traces[0] += 1
            return prob.solve(cfg, vertices=v, dirichlet_values=d, neumann_values=n)

        vmapped = jax.vmap(single_solve)
        sols = vmapped(v_batch, d_batch, n_batch)
        _ = vmapped(v_batch * 1.01, d_batch + 0.1, n_batch * 0.9)
        assert traces[0] == 1
        for i in range(4):
            ref = prob.solve(cfg, vertices=v_batch[i], dirichlet_values=d_batch[i], neumann_values=n_batch[i])
            assert float(jnp.max(jnp.abs(sols.u_flat[i] - ref.u_flat))) < 1e-10

    # Nonlinear Hyperelasticity under vmap(jit).
    space_v = FunctionSpace(mesh, n_components=2)
    prob_nl = Problem(
        space_v,
        Hyperelasticity(E=100.0, nu=0.3, dim=2),
        dirichlet_bcs=[DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, [0.0, 0.0])],
        neumann_bcs=[NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [1.0, 0.0])],
    )
    cfg_nl = SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12)
    d_nl = jnp.array([[0.0, 0.0], [0.01, 0.0], [-0.01, 0.005], [0.0, -0.01]], dtype=jnp.float64)
    n_nl = jnp.array([[1.0, 0.0], [2.0, 0.2], [0.5, -0.3], [1.5, 0.5]], dtype=jnp.float64)
    traces_nl = [0]

    @jax.jit
    def single_nl(v, d, n):
        traces_nl[0] += 1
        return prob_nl.solve(cfg_nl, vertices=v, dirichlet_values=d, neumann_values=n)

    sols_nl = jax.vmap(single_nl)(v_batch, d_nl, n_nl)
    _ = jax.vmap(single_nl)(v_batch * 1.02, d_nl, n_nl * 0.8)
    assert traces_nl[0] == 1
    for i in range(4):
        ref = prob_nl.solve(cfg_nl, vertices=v_batch[i], dirichlet_values=d_nl[i], neumann_values=n_nl[i])
        assert float(jnp.max(jnp.abs(sols_nl.u_flat[i] - ref.u_flat))) < 1e-10

    # PeriodicBC constrained solve under vmap(jit).
    pbc = PeriodicBC.from_matching_boundaries(
        mesh, lambda x: x[:, 1] < 1e-12, lambda x: x[:, 1] > 1.0 - 1e-12, shift=[0.0, 1.0]
    )
    prob_per = Problem(space, HeatDiffusion(dim=2, conductivity=2.0), dirichlet_bcs=bcs, neumann_bcs=nbcs, constraints=[pbc])
    cfg_per = SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14)
    traces_per = [0]

    @jax.jit
    def single_per(v, d, n):
        traces_per[0] += 1
        return prob_per.solve(cfg_per, vertices=v, dirichlet_values=d, neumann_values=n)

    sols_per = jax.vmap(single_per)(v_batch, d_batch, n_batch)
    assert traces_per[0] == 1
    for i in range(4):
        ref = prob_per.solve(cfg_per, vertices=v_batch[i], dirichlet_values=d_batch[i], neumann_values=n_batch[i])
        assert float(jnp.max(jnp.abs(sols_per.u_flat[i] - ref.u_flat))) < 1e-10


def test_solve_load_steps_n1_n0_dynamic_inputs_explicit_init_and_ad() -> None:
    """solve_load_steps(n_steps=1, 0), dynamic inputs under JIT, explicit initializer+u0, and AD vs central FD."""
    mesh = rectangle_mixed_tri_quad(2, 2, degree=1)
    space = FunctionSpace(mesh, n_components=2)
    phys = Hyperelasticity(E=100.0, nu=0.3, dim=2)
    bcs = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, [0.0, 0.0])]
    nbcs = [NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [1.0, 0.0])]
    prob = Problem(space, phys, dirichlet_bcs=bcs, neumann_bcs=nbcs)
    cfg = SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14, nonlinear_rtol=1e-11, nonlinear_atol=1e-13)

    # n_steps = 1 & n_steps = 0 (eager and jitted).
    s1_jit = jax.jit(lambda sc: prob.solve_load_steps(sc, cfg))(jnp.array([0.75]))
    s1_ref = prob.solve(cfg, load_scale=0.75)
    assert len(s1_jit) == 1
    assert float(jnp.max(jnp.abs(s1_jit[0].u_flat - s1_ref.u_flat))) < 1e-12

    s0_jit = jax.jit(lambda sc: prob.solve_load_steps(sc, cfg))(jnp.zeros((0,), dtype=jnp.float64))
    assert len(s0_jit) == 0 and s0_jit.u.shape == (0, mesh.n_vertices, 2)

    # Explicit initializer + u0 under JIT.
    def lin_guess(p_obj, _params, sc):
        return jnp.stack([0.01 * sc * p_obj.space.vertices[:, 0], jnp.zeros(p_obj.space.n_nodes)], axis=-1).ravel()

    scales = jnp.array([0.5, 1.0], dtype=jnp.float64)
    sols_init = jax.jit(lambda sc, u: prob.solve_load_steps(sc, cfg, u0=u, initializer=lin_guess))(scales, space.zeros())
    sols_plain = prob.solve_load_steps(scales, cfg)
    assert float(jnp.max(jnp.abs(sols_init.u_flats - sols_plain.u_flats))) < 1e-11

    # Dynamic vertices + dirichlet_values + neumann_values inside jax.jit(solve_load_steps).
    v_def = jnp.asarray(mesh.vertices, dtype=jnp.float64).at[:, 0].multiply(1.15)
    d_val = jnp.array([0.02, -0.01], dtype=jnp.float64)
    n_val = jnp.array([2.5, 0.4], dtype=jnp.float64)
    p_val = phys.default_params()
    traces = [0]

    @jax.jit
    def run_dyn(sc, p, v, d, n):
        traces[0] += 1
        return prob.solve_load_steps(sc, cfg, params=p, vertices=v, dirichlet_values=d, neumann_values=n)

    sols = run_dyn(scales, p_val, v_def, d_val, n_val)
    _ = run_dyn(scales * 0.9, p_val, v_def * 1.02, d_val * 0.5, n_val * 1.1)
    assert traces[0] == 1

    u_prev = None
    for k, sc in enumerate(scales):
        ref_k = prob.solve(cfg, params=p_val, vertices=v_def, dirichlet_values=d_val, neumann_values=n_val, load_scale=float(sc), u0=u_prev)
        u_prev = ref_k.u_flat
        assert float(jnp.max(jnp.abs(sols[k].u_flat - ref_k.u_flat))) < 1e-11

    # jax.grad through solve_load_steps wrt params, vertices, dirichlet_values, neumann_values vs central FD.
    def loss_params(E_s):
        return 0.5 * jnp.sum(
            prob.solve_load_steps(scales, cfg, params={"E": E_s, "nu": jnp.asarray(0.3)}, vertices=v_def, dirichlet_values=d_val, neumann_values=n_val).u_flats ** 2
        )

    def loss_verts(v):
        return 0.5 * jnp.sum(
            prob.solve_load_steps(scales, cfg, params=p_val, vertices=v, dirichlet_values=d_val, neumann_values=n_val).u_flats ** 2
        )

    def loss_dir(d):
        return 0.5 * jnp.sum(
            prob.solve_load_steps(scales, cfg, params=p_val, vertices=v_def, dirichlet_values=d, neumann_values=n_val).u_flats ** 2
        )

    def loss_neu(n):
        return 0.5 * jnp.sum(
            prob.solve_load_steps(scales, cfg, params=p_val, vertices=v_def, dirichlet_values=d_val, neumann_values=n).u_flats ** 2
        )

    for fn, arg in (
        (loss_params, jnp.asarray(100.0, dtype=jnp.float64)),
        (loss_verts, v_def),
        (loss_dir, d_val),
        (loss_neu, n_val),
    ):
        g_ad = np.asarray(jax.jit(jax.grad(fn))(arg), dtype=np.float64)
        g_fd = _central_fd(fn, arg, eps=1e-6)
        assert float(np.linalg.norm(g_ad - g_fd) / max(1e-12, np.linalg.norm(g_fd))) < 1e-5

    # Dict / partial-tuple BC overrides + PeriodicBC + AMG AD through solve_load_steps.
    sp_s = FunctionSpace(mesh, n_components=1)
    pbc = PeriodicBC.from_matching_boundaries(
        mesh, lambda x: x[:, 1] < 1e-12, lambda x: x[:, 1] > 1.0 - 1e-12, shift=[0.0, 1.0]
    )
    prob_p = Problem(
        sp_s,
        HeatDiffusion(dim=2, conductivity=2.0),
        dirichlet_bcs=[
            DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.5),
            DirichletBC.from_predicate(mesh, lambda x: (x[:, 0] > 1.0 - 1e-12) & (x[:, 1] < 1e-12), 1.0),
        ],
        neumann_bcs=[
            NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, 2.0),
            NeumannBC.nodal(mesh.locate_vertices(lambda x: (x[:, 0] > 0.4) & (x[:, 0] < 0.6) & (x[:, 1] > 0.4) & (x[:, 1] < 0.6)), 0.5, component=0),
        ],
        constraints=[pbc],
    )
    cfg_amg = SolverConfig(method="cg", preconditioner="amg", rtol=1e-12, atol=1e-14)

    def loss_p_dict(d1):
        return 0.5 * jnp.sum(prob_p.solve_load_steps(scales, cfg_amg, dirichlet_values={1: d1}).u_flats ** 2)

    def loss_p_tup(n0):
        return 0.5 * jnp.sum(prob_p.solve_load_steps(scales, cfg_amg, neumann_values=(n0, None)).u_flats ** 2)

    for fn, arg in (
        (loss_p_dict, jnp.asarray(1.5, dtype=jnp.float64)),
        (loss_p_tup, jnp.asarray(2.5, dtype=jnp.float64)),
    ):
        g_ad = np.asarray(jax.jit(jax.grad(fn))(arg), dtype=np.float64)
        g_fd = _central_fd(fn, arg, eps=1e-6)
        assert float(np.linalg.norm(g_ad - g_fd) / max(1e-12, np.linalg.norm(g_fd))) < 1e-6


def test_stateful_mixed_2d_plasticity_region_and_nonsymmetric_damage_amg_jit_load_steps() -> None:
    """Stateful plasticity, RegionPhysics (Elastic+Plastic), and non-symmetric damage (GMRES+AMG+AD) on 2D mixed."""
    mesh = rectangle_mixed_tri_quad(4, 2, degree=1).with_regions(
        {"left": lambda c: c[:, 0] < 0.5, "right": lambda c: c[:, 0] >= 0.5}
    )
    space = FunctionSpace(mesh, n_components=2)
    bcs = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
        DirichletBC.from_predicate(mesh, lambda x: (x[:, 0] < 1e-12) & (x[:, 1] < 1e-12), 0.0, component=1),
    ]
    nbcs = [NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [1.5, 0.0])]
    scales = jnp.array([0.25, 0.5, 0.75, 1.0], dtype=jnp.float64)
    cfg = SolverConfig(method="cg", preconditioner="chebyshev", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12)

    # 1) Homogeneous plasticity on mixed 2D matches step-by-step eager reference with 1 trace.
    prob_pl = Problem(space, _make_plasticity_2d(), dirichlet_bcs=bcs, neumann_bcs=nbcs)
    traces_pl = [0]

    @jax.jit
    def run_pl(sc):
        traces_pl[0] += 1
        return prob_pl.solve_load_steps(sc, cfg)

    sols_pl = run_pl(scales)
    _ = run_pl(scales * 0.95)
    assert traces_pl[0] == 1
    assert all(bool(s.solver_info.converged) for s in sols_pl)
    cur_u, cur_st = None, prob_pl.init_state()
    for k, sc in enumerate(scales):
        ref_k = prob_pl.solve(cfg, load_scale=float(sc), u0=cur_u, state=cur_st)
        cur_u, cur_st = ref_k.u_flat, ref_k.state
        assert float(jnp.max(jnp.abs(sols_pl[k].u_flat - ref_k.u_flat))) < 1e-10

    # 2) RegionPhysics (Elastic on quad region + Plastic on tri region) through jax.jit(solve_load_steps).
    rphys = RegionPhysics(
        mesh, {"left": LinearElasticity(E=100.0, nu=0.3, dim=2), "right": _make_plasticity_2d()}
    )
    prob_reg = Problem(space, rphys, dirichlet_bcs=bcs, neumann_bcs=nbcs)
    traces_reg = [0]

    @jax.jit
    def run_reg(sc):
        traces_reg[0] += 1
        return prob_reg.solve_load_steps(sc, cfg)

    sols_reg = run_reg(scales)
    _ = run_reg(scales * 0.9)
    assert traces_reg[0] == 1
    cur_u, cur_st = None, prob_reg.init_state()
    for k, sc in enumerate(scales):
        ref_k = prob_reg.solve(cfg, load_scale=float(sc), u0=cur_u, state=cur_st)
        cur_u, cur_st = ref_k.u_flat, ref_k.state
        assert float(jnp.max(jnp.abs(sols_reg[k].u_flat - ref_k.u_flat))) < 1e-10

    # 3) Non-symmetric stateful IsotropicContinuumDamage with GMRES + AMG + jax.grad through solve_load_steps.
    phys_dmg = IsotropicContinuumDamage(
        E=100.0, nu=0.3, kappa_0=0.05, softening="exponential", B_soft=0.2, A_soft=0.95, eta_visc=0.1, dt=0.1, dim=2
    )
    prob_dmg = Problem(
        space,
        phys_dmg,
        dirichlet_bcs=bcs,
        neumann_bcs=[NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [1.2, 0.0])],
    )
    cfg_dmg = SolverConfig(method="gmres", preconditioner="amg", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12)
    dmg_scales = jnp.array([0.4, 1.0], dtype=jnp.float64)
    traces_dmg = [0]

    @jax.jit
    def run_dmg(sc):
        traces_dmg[0] += 1
        return prob_dmg.solve_load_steps(sc, cfg_dmg)

    sols_dmg = run_dmg(dmg_scales)
    _ = run_dmg(dmg_scales * 0.98)
    assert traces_dmg[0] == 1
    assert all(bool(s.solver_info.converged) for s in sols_dmg)
    assert max(float(jnp.max(st["kappa"])) for st in sols_dmg[-1].state) > 0.05

    def loss_dmg_neu(tx):
        return 0.5 * jnp.sum(prob_dmg.solve_load_steps(dmg_scales, cfg_dmg, neumann_values=jnp.array([tx, 0.0])).u_flats ** 2)

    tx0 = jnp.asarray(1.2, dtype=jnp.float64)
    g_ad = float(jax.jit(jax.grad(loss_dmg_neu))(tx0))
    g_fd = float(_central_fd(loss_dmg_neu, tx0, eps=1e-6))
    assert abs(g_ad - g_fd) / max(1e-12, abs(g_fd)) < 1e-5


def test_solution_and_load_step_solutions_pytree_indexing_and_dynamic_warped_postprocessing(
    tmp_path: Path,
) -> None:
    """PyTree round-trips, indexing/slicing, l2/h1 errors, and export_vtu on mixed meshes with dynamic vertices."""
    meshio = pytest.importorskip("meshio")

    mesh = rectangle_mixed_tri_quad(4, 4, degree=2).with_regions(
        {"left": lambda c: c[:, 0] < 0.5, "right": lambda c: c[:, 0] >= 0.5}
    )
    space = FunctionSpace(mesh, n_components=1)
    exact = lambda x: 1.5 * x[:, 0] ** 2 - 0.5 * x[:, 1] ** 2 + 2.0 * x[:, 0] * x[:, 1] + 1.0
    exact_grad = lambda x: jnp.stack([3.0 * x[:, 0] + 2.0 * x[:, 1], -x[:, 1] + 2.0 * x[:, 0]], axis=-1)
    prob = Problem(
        space,
        HeatDiffusion(dim=2, conductivity=1.0),
        dirichlet_bcs=[DirichletBC.on_boundary(mesh, exact)],
        body_force=-2.0,
    )
    cfg = SolverConfig(method="cg", preconditioner="amg", rtol=1e-12, atol=1e-14)
    v_dyn = jnp.asarray(mesh.vertices, dtype=jnp.float64) * jnp.array([1.5, 0.8])

    sol = jax.jit(lambda v: prob.solve(cfg, vertices=v))(v_dyn)
    leaves, td = jax.tree_util.tree_flatten(sol)
    sol_rt = jax.tree_util.tree_unflatten(td, leaves)
    assert isinstance(sol_rt, Solution)
    assert sol_rt.space is sol.space and sol_rt.physics is sol.physics
    assert sol_rt.l2_error(exact) < 1e-11
    assert sol_rt.h1_seminorm_error(exact_grad) < 1e-10

    sols = jax.jit(lambda sc, v: prob.solve_load_steps(sc, cfg, vertices=v))(
        jnp.array([0.25, 0.5, 0.75, 1.0]), v_dyn
    )
    leaves_s, td_s = jax.tree_util.tree_flatten(sols)
    sols_rt = jax.tree_util.tree_unflatten(td_s, leaves_s)
    assert isinstance(sols_rt, LoadStepSolutions)
    assert len(sols_rt) == 4 and sols_rt.u.shape == (4, mesh.n_vertices, 1)
    assert float(jnp.max(jnp.abs(sols_rt[-1].u - sols_rt[3].u))) == 0.0
    assert float(jnp.max(jnp.abs(sols_rt[-4].u - sols_rt[0].u))) == 0.0
    assert len(sols_rt[1:3]) == 2
    assert float(jnp.max(jnp.abs(sols_rt[::-1][0].u - sols_rt[-1].u))) == 0.0
    assert sols_rt[-1].l2_error(exact) < 1e-11
    with pytest.raises(IndexError):
        _ = sols_rt[4]
    with pytest.raises(IndexError):
        _ = sols_rt[-5]
    with pytest.raises(TypeError):
        _ = sols_rt["bad"]  # type: ignore[index]

    for proj in ("lumped_l2", "consistent_l2"):
        for split_if in (False, True):
            p_out = tmp_path / f"sol_{proj}_{split_if}.vtu"
            sol_rt.export_vtu(p_out, derived=["heat_flux"], nodal_projection=proj, split_interfaces=split_if)
            mio = meshio.read(str(p_out))
            assert abs(float(np.max(mio.points[:, 0])) - 1.5) < 1e-12
            assert abs(float(np.max(mio.points[:, 1])) - 0.8) < 1e-12
            pts2 = mio.points[:, :2]
            expected_q = -np.column_stack([3.0 * pts2[:, 0] + 2.0 * pts2[:, 1], -pts2[:, 1] + 2.0 * pts2[:, 0]])
            if proj == "consistent_l2":
                assert float(np.max(np.abs(mio.point_data["heat_flux"] - expected_q))) < 1e-9

    # Non-affine smooth warp on mixed deg-2 mesh: exact linear patch test + derived nodal projection.
    v0 = jnp.asarray(mesh.vertices, dtype=jnp.float64)
    v_warp = jnp.stack(
        [
            v0[:, 0] + 0.12 * v0[:, 1] * (1.0 - v0[:, 1]) * v0[:, 0],
            v0[:, 1] + 0.10 * v0[:, 0] * (1.0 - v0[:, 0]) * v0[:, 1],
        ],
        axis=-1,
    )
    exact_lin = lambda x: 2.0 * x[:, 0] - 3.0 * x[:, 1] + 5.0
    exact_lin_g = lambda x: jnp.broadcast_to(jnp.array([2.0, -3.0]), (x.shape[0], 2))
    prob_w = Problem(space, HeatDiffusion(dim=2, conductivity=1.0), dirichlet_bcs=[DirichletBC.on_boundary(mesh, exact_lin)])
    sol_w = jax.jit(lambda v: prob_w.solve(cfg, vertices=v))(v_warp)
    assert sol_w.l2_error(exact_lin) < 1e-12
    assert sol_w.h1_seminorm_error(exact_lin_g) < 1e-11
    q_w = sol_w.compute_derived("heat_flux").nodal_values(method="consistent_l2")
    assert float(jnp.max(jnp.abs(q_w - jnp.array([-2.0, 3.0])))) < 1e-10


# ---------------------------------------------------------------------------
# 3. Trace purity & cache hygiene on fresh Problems / FunctionSpaces
# ---------------------------------------------------------------------------


def test_fresh_problem_and_space_trace_purity_and_cache_hygiene() -> None:
    """Calling jax.jit(prob.solve) on brand-new Problems before any eager call never leaks tracers or mutates caches."""

    def make_lin_mixed():
        m = rectangle_mixed_tri_quad(4, 2, degree=1)
        sp = FunctionSpace(m, n_components=1)
        return Problem(
            sp,
            HeatDiffusion(dim=2, conductivity=1.5),
            dirichlet_bcs=[DirichletBC.from_predicate(m, lambda x: x[:, 0] < 1e-12, 0.0)],
            neumann_bcs=[NeumannBC.on_boundary(m, lambda x: x[:, 0] > 1.0 - 1e-12, 2.0)],
        )

    def make_nl_mixed():
        m = rectangle_mixed_tri_quad(4, 2, degree=1)
        sp = FunctionSpace(m, n_components=2)
        return Problem(
            sp,
            Hyperelasticity(E=100.0, nu=0.3, dim=2),
            dirichlet_bcs=[DirichletBC.from_predicate(m, lambda x: x[:, 0] < 1e-12, [0.0, 0.0])],
            neumann_bcs=[NeumannBC.on_boundary(m, lambda x: x[:, 0] > 1.0 - 1e-12, [1.0, 0.0])],
        )

    def make_per_mixed():
        m = rectangle_mixed_tri_quad(4, 2, degree=1)
        sp = FunctionSpace(m, n_components=1)
        pbc = PeriodicBC.from_matching_boundaries(
            m, lambda x: x[:, 1] < 1e-12, lambda x: x[:, 1] > 1.0 - 1e-12, shift=[0.0, 1.0]
        )
        return Problem(
            sp,
            HeatDiffusion(dim=2, conductivity=1.0),
            dirichlet_bcs=[DirichletBC.from_predicate(m, lambda x: x[:, 0] < 1e-12, 0.0)],
            neumann_bcs=[NeumannBC.on_boundary(m, lambda x: x[:, 0] > 1.0 - 1e-12, 1.0)],
            constraints=[pbc],
        )

    cases = [
        (make_lin_mixed, SolverConfig(method="direct")),
        (make_lin_mixed, SolverConfig(method="cg", preconditioner="amg", rtol=1e-12, atol=1e-14)),
        (make_lin_mixed, SolverConfig(operator="matrix_free", method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14)),
        (make_nl_mixed, SolverConfig(method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12)),
        (make_nl_mixed, SolverConfig(operator="matrix_free", method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12)),
        (make_per_mixed, SolverConfig(method="cg", preconditioner="amg", rtol=1e-12, atol=1e-14)),
        (make_per_mixed, SolverConfig(operator="matrix_free", method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14)),
    ]

    for make_prob, cfg in cases:
        prob = make_prob()
        assert prob.space._sparsity_pattern is None
        assert len(prob._jit_cache) == 0 and len(prob._operator_cache) == 0

        # First call is purely inside jax.jit before any eager call.
        sol1 = jax.jit(lambda sc: prob.solve(cfg, load_scale=sc))(jnp.asarray(1.0))
        assert len(prob._jit_cache) == 0 and len(prob._operator_cache) == 0
        _assert_no_tracers(prob.space._sparsity_pattern, "sparsity_pattern")
        _assert_no_tracers(prob._amg_hierarchy_cache, "_amg_hierarchy_cache")
        _assert_no_tracers(prob._constraint_reduction_plan, "_constraint_reduction_plan")

        # Independent second jax.jit + subsequent eager solve catch any leaked tracer.
        sol2 = jax.jit(lambda sc: prob.solve(cfg, load_scale=sc))(jnp.asarray(1.0))
        sol_e = prob.solve(cfg, load_scale=1.0)
        assert float(jnp.max(jnp.abs(sol1.u_flat - sol2.u_flat))) < 1e-12
        assert float(jnp.max(jnp.abs(sol1.u_flat - sol_e.u_flat))) < 1e-10

    # Fresh Problem with MockMLSolverInitializer.from_linear_surrogate under jax.jit(solve_load_steps).
    m_ml = rectangle_mixed_tri_quad(4, 2, degree=1)
    sp_ml = FunctionSpace(m_ml, n_components=2)
    init = MockMLSolverInitializer.from_linear_surrogate(
        LinearElasticity(E=100.0, nu=0.3, dim=2),
        solver=SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-10, atol=1e-12),
    )
    prob_ml = Problem(
        sp_ml,
        Hyperelasticity(E=100.0, nu=0.3, dim=2),
        dirichlet_bcs=[DirichletBC.from_predicate(m_ml, lambda x: x[:, 0] < 1e-12, [0.0, 0.0])],
        neumann_bcs=[NeumannBC.on_boundary(m_ml, lambda x: x[:, 0] > 1.0 - 1e-12, [1.5, 0.0])],
        initializer=init,
    )
    cfg_ml = SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12)
    sc_ml = jnp.array([0.5, 1.0], dtype=jnp.float64)
    s_ml_1 = jax.jit(lambda sc: prob_ml.solve_load_steps(sc, cfg_ml))(sc_ml)
    s_ml_2 = jax.jit(lambda sc: prob_ml.solve_load_steps(sc, cfg_ml))(sc_ml)
    s_ml_e = prob_ml.solve_load_steps(sc_ml, cfg_ml)
    assert float(jnp.max(jnp.abs(s_ml_1.u_flats - s_ml_2.u_flats))) < 1e-12
    assert float(jnp.max(jnp.abs(s_ml_1.u_flats - s_ml_e.u_flats))) < 1e-12

    # Fresh FunctionSpace projection & mass caches + reuse_operator=True dynamic vertex bypass.
    prob_ro = make_lin_mixed()
    cfg_amg = SolverConfig(method="cg", preconditioner="amg", rtol=1e-12, atol=1e-14)
    s_ro_j, q_ro_j = jax.jit(
        lambda v: (
            prob_ro.solve(cfg_amg, reuse_operator=True, vertices=v),
            prob_ro.solve(cfg_amg, vertices=v).compute_derived("heat_flux").nodal_values(method="consistent_l2"),
        )
    )(jnp.asarray(prob_ro.space.mesh.vertices, dtype=jnp.float64))
    assert len(prob_ro._operator_cache) == 0
    assert len(prob_ro.space._projection_cache) == 0
    _ = prob_ro.solve(cfg_amg, reuse_operator=True)  # populates eager _operator_cache
    assert len(prob_ro._operator_cache) >= 1
    v_2x = jnp.asarray(prob_ro.space.mesh.vertices, dtype=jnp.float64) * jnp.array([2.0, 1.0])
    s_2x = prob_ro.solve(cfg_amg, reuse_operator=True, vertices=v_2x)
    # Exact u(x,y) = (2.0 / 1.5) * x on [0, 2] x [0, 1].
    assert s_2x.l2_error(lambda x: (2.0 / 1.5) * x[:, 0]) < 1e-12

    # HeterogeneousPhysics on mixed 2D with dynamic vertices AD.
    m_het = rectangle_mixed_tri_quad(4, 2, degree=1)
    sp_het = FunctionSpace(m_het, n_components=1)
    het_phys = HeterogeneousPhysics(
        HeatDiffusion(dim=2, conductivity=1.0),
        property_map=lambda x, p: {"conductivity": p["k0"] * (1.0 + p["alpha"] * x[..., 0])},
        default_params={"k0": jnp.asarray(2.0), "alpha": jnp.asarray(0.5)},
    )
    prob_het = Problem(
        sp_het,
        het_phys,
        dirichlet_bcs=[DirichletBC.from_predicate(m_het, lambda x: x[:, 0] < 1e-12, 0.0)],
        neumann_bcs=[NeumannBC.on_boundary(m_het, lambda x: x[:, 0] > 1.0 - 1e-12, 1.0)],
    )
    v0_het = jnp.asarray(m_het.vertices, dtype=jnp.float64)
    loss_het = lambda v: 0.5 * jnp.sum(prob_het.solve(cfg_amg, vertices=v).u_flat ** 2)
    g_ad = np.asarray(jax.jit(jax.grad(loss_het))(v0_het), dtype=np.float64)
    g_fd = _central_fd(loss_het, v0_het, eps=1e-6)
    assert float(np.linalg.norm(g_ad - g_fd) / np.linalg.norm(g_fd)) < 1e-6
