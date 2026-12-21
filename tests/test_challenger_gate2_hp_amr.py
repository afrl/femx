r"""Gate 2 Challenger C1 adversarial regression suite for R1 (hp & hanging) and R2 (AMR).

Covers:
1. Simplex apex & collapsed-edge forward-mode AD (`jax.jacfwd` & Hessian) exactness on
   `lagrange_phi_point_jax` for `TRIANGLE` and `TETRAHEDRON` ($p = 3, 4$), plus all
   positive-Jacobian 3D shared face orientations ($S_3$ on `TETRAHEDRON`, $D_4$ / 24
   chiral rotations on `HEXAHEDRON`) for $p = 3, 4$.
2. Coarse-higher-than-fine $hp$-hanging interfaces ($p_c = 3, 4 > p_f = 2$, preserving
   $\mathcal{Q}_2$ `y^2 z^2` tensor modes on `HEXAHEDRON`, and enforcing sub-entity
   degree dominance $p_{\text{eff}}(e) \le p_{\min}(F)$ on `TETRAHEDRON`), 2-irregular
   (`balance=False`) standalone multi-level hanging chains with non-polynomial smooth
   `DirichletBC.on_boundary`, single-element `boundary_facet_blocks()`, and 3D mixed
   `TETRAHEDRON + HEXAHEDRON` non-conforming interfaces in both refinement directions.
3. Multi-cycle AMR (`refine -> partial coarsen -> 2:1 balance veto -> simultaneous hp
   adapt -> coarsen-all`) with `RegionPhysics` and tagged `facet_blocks`, exact vector
   `transfer_solution`, and machine-precision vanishing of `kelly_error_estimator` and
   `zz_error_estimator` on non-conforming / mixed-$p$ / bimaterial exact solutions.
"""

from __future__ import annotations

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
from femx.amr import (
    AdaptiveMesh,
    estimate_hp_smoothness,
    kelly_error_estimator,
    transfer_solution,
    zz_error_estimator,
)
from femx.amr.estimators import _extract_interior_facet_pairs, _map_conforming_xi_f2
from femx.fem.hanging import _invert_edge_xi, _invert_face_xi
from femx.reference.basis import lagrange_phi_point_jax


def _max_interior_c0_jump(sol: fx.Solution) -> float:
    """Evaluate maximum $|u_h^+ - u_h^-|$ across all interior conforming & hanging facets."""
    space = sol.space
    verts_np = np.asarray(space.mesh.vertices, dtype=np.float64)
    u_np = np.asarray(sol.u, dtype=np.float64)
    pairs = _extract_interior_facet_pairs(space, verts_np)
    td = space.mesh.topological_dim
    max_jump = 0.0
    for r1, r2, is_conf in pairs:
        b1 = space.batches[r1.b_idx]
        b2 = space.batches[r2.b_idx]
        ref_c1 = b1.element
        ref_c2 = b2.element
        if r1.fct is None:
            ln1 = ref_c1.facet_local_nodes[r1.lf][0]
            ln2 = ref_c2.facet_local_nodes[r2.lf][0]
            u1 = u_np[b1.cells_np[r1.loc_e, ln1]]
            u2 = u_np[b2.cells_np[r2.loc_e, ln2]]
            max_jump = max(max_jump, float(np.max(np.abs(u1 - u2))))
            continue
        fquad = fx.make_quadrature(r1.fct, 2 * max(r1.deg, r2.deg))
        fref1 = fx.get_reference_element(r1.fct, r1.deg)
        fref2 = fx.get_reference_element(r2.fct, r2.deg)
        phi_f1, _ = fref1.tabulate(fquad.points)
        xq = phi_f1 @ verts_np[r1.fnodes]
        if is_conf and r1.fct == r2.fct:
            xi_f2 = _map_conforming_xi_f2(r1.fct, fquad.points, r1.corners, r2.corners)
        elif td == 2:
            xi_f2 = _invert_edge_xi(verts_np[r2.fnodes], r2.deg, xq)
        else:
            xi_f2 = _invert_face_xi(r2.fct, verts_np[r2.fnodes], r2.deg, xq)
        phi_f2, _ = fref2.tabulate(xi_f2)
        xi1 = phi_f1 @ ref_c1.reference_nodes[list(ref_c1.facet_local_nodes[r1.lf])]
        xi2 = phi_f2 @ ref_c2.reference_nodes[list(ref_c2.facet_local_nodes[r2.lf])]
        phi_c1, _ = ref_c1.tabulate(xi1)
        phi_c2, _ = ref_c2.tabulate(xi2)
        u1 = phi_c1 @ u_np[b1.cells_np[r1.loc_e]]
        u2 = phi_c2 @ u_np[b2.cells_np[r2.loc_e]]
        max_jump = max(max_jump, float(np.max(np.abs(u1 - u2))))
    return max_jump


# ---------------------------------------------------------------------------
# 1. Simplex Apex jacfwd & 3D Shared Face Orientations (S_3 & D_4, p = 3, 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [3, 4])
def test_simplex_apex_and_collapsed_edge_jacfwd_exactness(degree: int):
    """Verify division-free PKD evaluation gives finite, exact jacfwd & Hessian at simplex apexes."""
    ref_tri = fx.get_reference_element(fx.CellType.TRIANGLE, degree)
    for pt in ([0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [0.25, 0.75]):
        xi_j = jnp.array(pt, dtype=jnp.float64)
        fn_tri = lambda x, d=degree: lagrange_phi_point_jax(fx.CellType.TRIANGLE, d, x)
        val_j = fn_tri(xi_j)
        jac_j = jax.jacfwd(fn_tri)(xi_j)
        hess_j = jax.jacfwd(jax.jacfwd(fn_tri))(xi_j)
        val_np, jac_np = ref_tri.tabulate(np.array([pt], dtype=np.float64))
        assert bool(jnp.all(jnp.isfinite(jac_j))) and bool(jnp.all(jnp.isfinite(hess_j)))
        np.testing.assert_allclose(np.asarray(val_j), val_np[0], rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(np.asarray(jac_j), jac_np[0], rtol=0.0, atol=1e-12)

    ref_tet = fx.get_reference_element(fx.CellType.TETRAHEDRON, degree)
    # Include apex (0,0,1) and collapsed edge points where 1 - s - t == 0
    for pt in ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.4, 0.6], [0.0, 0.0, 0.0]):
        xi_j = jnp.array(pt, dtype=jnp.float64)
        fn_tet = lambda x, d=degree: lagrange_phi_point_jax(fx.CellType.TETRAHEDRON, d, x)
        val_j = fn_tet(xi_j)
        jac_j = jax.jacfwd(fn_tet)(xi_j)
        hess_j = jax.jacfwd(jax.jacfwd(fn_tet))(xi_j)
        val_np, jac_np = ref_tet.tabulate(np.array([pt], dtype=np.float64))
        assert bool(jnp.all(jnp.isfinite(jac_j))) and bool(jnp.all(jnp.isfinite(hess_j)))
        np.testing.assert_allclose(np.asarray(val_j), val_np[0], rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(np.asarray(jac_j), jac_np[0], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("degree", [3, 4])
def test_3d_tet_all_s3_face_orientations_c0_and_patch(degree: int):
    """Verify C^0 node coincidence across all 12 A_4 / S_3 orientations and exact degree-p patch."""
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.1, 0.1, -0.05],
            [0.2, 0.95, 0.1],
            [-0.1, 0.2, -0.9],
            [0.3, 0.25, 1.05],
        ],
        dtype=np.float64,
    )

    def _det(c):
        p = verts[list(c)]
        return np.linalg.det(np.stack([p[1] - p[0], p[2] - p[0], p[3] - p[0]], axis=0))

    pos_t0 = [list(p) for p in itertools.permutations([0, 1, 2, 3]) if _det(p) > 0]
    pos_t1 = [list(p) for p in itertools.permutations([0, 1, 2, 4]) if _det(p) > 0]
    assert len(pos_t0) == 12 and len(pos_t1) == 12

    n_tet_p = (degree + 1) * (degree + 2) * (degree + 3) // 6
    n_tri_p = (degree + 1) * (degree + 2) // 2
    expected_verts = 2 * n_tet_p - n_tri_p

    # Fast exact node deduplication & boundary cancellation check across all 12 orientations
    for t1 in pos_t1:
        mp = fx.Mesh(verts, np.array([pos_t0[0], t1], dtype=np.int32), fx.CellType.TETRAHEDRON, degree=1).to_degree(degree)
        assert mp.n_vertices == expected_verts
        assert mp.boundary_facets().shape[0] == 6

    if degree == 3:
        u_ex = lambda x: 0.4 + 0.8 * x[:, 0] ** 3 - 0.6 * x[:, 0] * x[:, 1] ** 2 + 0.5 * x[:, 1] * x[:, 2] ** 2 - 0.3 * x[:, 2] ** 3 + 0.7 * x[:, 0] * x[:, 1] * x[:, 2]
        f_rhs = lambda x: -(3.6 * x[:, 0] + 1.0 * x[:, 1] - 1.8 * x[:, 2])
    else:
        u_ex = lambda x: 0.2 + 0.5 * x[:, 0] ** 4 - 0.4 * x[:, 0] ** 2 * x[:, 1] ** 2 + 0.6 * x[:, 1] * x[:, 2] ** 3 - 0.3 * x[:, 2] ** 4
        f_rhs = lambda x: -(6.0 * x[:, 0] ** 2 - 0.8 * x[:, 1] ** 2 - 0.8 * x[:, 0] ** 2 + 3.6 * x[:, 1] * x[:, 2] - 3.6 * x[:, 2] ** 2)

    # Solve degree-p PDE patch test across representative S_3 orientations
    for t0, t1 in ((pos_t0[0], pos_t1[0]), (pos_t0[0], pos_t1[5]), (pos_t0[3], pos_t1[9])):
        mp = fx.Mesh(verts, np.array([t0, t1], dtype=np.int32), fx.CellType.TETRAHEDRON, degree=1).to_degree(degree)
        sp = fx.FunctionSpace(mp, n_components=1)
        assert len(sp.hanging_constraints) == 0
        sol = fx.Problem(
            sp,
            fx.HeatDiffusion(conductivity=1.0, dim=3),
            dirichlet_bcs=[fx.DirichletBC.on_boundary(mp, u_ex)],
            body_force=f_rhs,
        ).solve(fx.SolverConfig(method="direct"))
        assert sol.l2_error(u_ex) <= 1e-11
        assert _max_interior_c0_jump(sol) <= 1e-13


@pytest.mark.parametrize("degree", [3, 4])
def test_3d_hex_all_d4_face_orientations_c0_and_patch(degree: int):
    """Verify 2-element HEX p=3,4 node coincidence across all 24 chiral cube rotations & D_4 patch."""
    base_hex = fx.box_hex(2, 1, 1, degree=1)
    v_hex = base_hex.vertices.copy()
    h0 = base_hex.cells[0].tolist()
    h1_id = base_hex.cells[1].tolist()

    ref_c = np.array(
        [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
        dtype=np.int32,
    )
    rot_perms_24: list[list[int]] = []
    for perm_axes in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            R = np.zeros((3, 3), dtype=np.int32)
            for r_i, (ax, sg) in enumerate(zip(perm_axes, signs)):
                R[r_i, ax] = sg
            if round(np.linalg.det(R)) != 1:
                continue
            mapped = ref_c @ R.T
            rot_perms_24.append([int(np.where(np.all(ref_c == pt, axis=1))[0][0]) for pt in mapped])
    assert len(rot_perms_24) == 24

    expected_verts = 2 * (degree + 1) ** 3 - (degree + 1) ** 2
    for rp in rot_perms_24:
        m_h = fx.Mesh(v_hex, np.array([h0, [h1_id[i] for i in rp]], dtype=np.int32), fx.CellType.HEXAHEDRON, degree=1).to_degree(degree)
        assert m_h.n_vertices == expected_verts
        assert m_h.boundary_facets().shape[0] == 10

    if degree == 3:
        u_ex = lambda x: 0.3 + 0.9 * x[:, 0] ** 3 - 0.5 * x[:, 0] ** 2 * x[:, 1] + 0.7 * x[:, 1] ** 2 * x[:, 2] - 0.4 * x[:, 2] ** 3 + 0.6 * x[:, 0] * x[:, 1] * x[:, 2]
        f_rhs = lambda x: -(5.4 * x[:, 0] - 1.0 * x[:, 1] - 1.0 * x[:, 2])
    else:
        u_ex = lambda x: 0.1 + 0.4 * x[:, 0] ** 4 - 0.5 * x[:, 0] * x[:, 1] ** 3 + 0.6 * x[:, 1] ** 2 * x[:, 2] ** 2 - 0.3 * x[:, 2] ** 4
        f_rhs = lambda x: -(4.8 * x[:, 0] ** 2 - 3.0 * x[:, 0] * x[:, 1] + 1.2 * x[:, 2] ** 2 + 1.2 * x[:, 1] ** 2 - 3.6 * x[:, 2] ** 2)

    for rp_idx in (5, 19):
        h0_use = h0 if rp_idx % 2 == 0 else [h0[i] for i in rot_perms_24[7]]
        h1_use = [h1_id[i] for i in rot_perms_24[rp_idx]]
        m_h = fx.Mesh(v_hex, np.array([h0_use, h1_use], dtype=np.int32), fx.CellType.HEXAHEDRON, degree=1).to_degree(degree)
        sp = fx.FunctionSpace(m_h, n_components=1)
        assert len(sp.hanging_constraints) == 0
        sol = fx.Problem(
            sp,
            fx.HeatDiffusion(conductivity=1.0, dim=3),
            dirichlet_bcs=[fx.DirichletBC.on_boundary(m_h, u_ex)],
            body_force=f_rhs,
        ).solve(fx.SolverConfig(method="direct"))
        assert sol.l2_error(u_ex) <= 1e-11
        assert _max_interior_c0_jump(sol) <= 1e-13


# ---------------------------------------------------------------------------
# 2. Adversarial hp-Hanging Interfaces, Boundary Clamping, & 1-Element Meshes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_single_element_boundary_facet_blocks_no_false_cancellation(degree: int):
    """Verify geometric midpoint check prevents false cancellation on 1-element simplex/tensor meshes."""
    m_int = fx.unit_interval(1, degree=degree)
    m_tri = fx.Mesh(
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
        np.array([[0, 1, 2]], dtype=np.int32),
        fx.CellType.TRIANGLE,
        degree=1,
    ).to_degree(degree)
    m_quad = fx.rectangle_quad(1, 1, degree=degree)
    m_tet = fx.Mesh(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        np.array([[0, 1, 2, 3]], dtype=np.int32),
        fx.CellType.TETRAHEDRON,
        degree=1,
    ).to_degree(degree)
    m_hex = fx.box_hex(1, 1, 1, degree=degree)

    assert m_int.boundary_facets().shape[0] == 2
    assert m_tri.boundary_facets().shape[0] == 3
    assert m_quad.boundary_facets().shape[0] == 4
    assert m_tet.boundary_facets().shape[0] == 4
    assert m_hex.boundary_facets().shape[0] == 6


@pytest.mark.parametrize("p_coarse", [3, 4])
def test_3d_hex_coarse_higher_than_fine_preserves_q2_tensor_modes(p_coarse: int):
    """Verify HEX hp-hanging (p_c > p_f = 2) restricts max(i,j) > p_f, preserving y^2*z^2 in Q_2."""
    am = AdaptiveMesh(fx.box_hex(2, 1, 1, degree=p_coarse))
    r1 = am.adapt(refine_cells=[1], balance=True)
    r2 = am.adapt(p_changes=np.where(r1.leaf_levels > 0, 2, p_coarse))
    m_hp = r2.mesh
    sp = fx.FunctionSpace(m_hp, n_components=1)
    assert len(sp.hanging_constraints) > 0

    u_q2 = (
        lambda x: 0.5
        + 1.3 * (x[:, 1] ** 2) * (x[:, 2] ** 2)
        - 0.7 * (x[:, 0] ** 2) * (x[:, 1] ** 2) * (x[:, 2] ** 2)
        + 0.4 * x[:, 0] * (x[:, 1] ** 2) * x[:, 2]
    )
    f_q2 = lambda x: -(
        (-1.4 * (x[:, 1] ** 2) * (x[:, 2] ** 2))
        + (2.6 * (x[:, 2] ** 2) - 1.4 * (x[:, 0] ** 2) * (x[:, 2] ** 2) + 0.8 * x[:, 0] * x[:, 2])
        + (2.6 * (x[:, 1] ** 2) - 1.4 * (x[:, 0] ** 2) * (x[:, 1] ** 2))
    )
    sol = fx.Problem(
        sp,
        fx.HeatDiffusion(conductivity=1.0, dim=3),
        dirichlet_bcs=[fx.DirichletBC.on_boundary(m_hp, u_q2)],
        body_force=f_q2,
    ).solve(fx.SolverConfig(method="direct"))
    assert sol.l2_error(u_q2) <= 1e-11
    jmp = _max_interior_c0_jump(sol)
    assert jmp <= 1e-12, f"Expected C^0 interface jump <= 1e-12, got {jmp:.3e}"


def test_3d_tet_subentity_degree_dominance_and_smooth_dirichlet():
    """Verify p_eff(e) <= p_min(F) when only the interior red sub-face of a TET face has p=1."""
    am = AdaptiveMesh(fx.box_tet(2, 1, 1, degree=3))
    c_cents = np.array([am.mesh.vertices[am.mesh.cells[e, :4]].mean(axis=0) for e in range(am.n_active_cells)])
    r_tet = am.adapt(refine_cells=np.flatnonzero(c_cents[:, 0] > 0.5), balance=False)

    skel = r_tet.mesh._to_linear_skeleton()
    p_assign = np.full((skel.n_cells,), 3, dtype=np.int32)
    for e_i in range(skel.n_cells):
        if r_tet.leaf_levels[e_i] > 0:
            p_assign[e_i] = 2
            pts = skel.vertices[skel.cells[e_i]]
            on_mid = np.abs(pts[:, 0] - 0.5) < 1e-10
            if np.sum(on_mid) == 3:
                yz = pts[on_mid][:, 1:]
                is_corner = np.all((np.abs(yz) < 1e-10) | (np.abs(yz - 1.0) < 1e-10), axis=1)
                if not np.any(is_corner):
                    p_assign[e_i] = 1

    r_dom = am.adapt(p_changes=p_assign, balance=False)
    sp = fx.FunctionSpace(r_dom.mesh, n_components=1)
    u_lin = lambda x: 1.5 - 0.8 * x[:, 0] + 0.6 * x[:, 1] - 0.4 * x[:, 2]
    sol_lin = fx.Problem(
        sp, fx.HeatDiffusion(conductivity=1.0, dim=3), dirichlet_bcs=[fx.DirichletBC.on_boundary(r_dom.mesh, u_lin)]
    ).solve(fx.SolverConfig(method="direct"))
    assert sol_lin.l2_error(u_lin) <= 1e-12

    g_smooth = lambda x: jnp.sin(math.pi * x[:, 0]) * jnp.cos(0.7 * math.pi * x[:, 1]) + 0.3 * x[:, 2] ** 3
    sol_sm = fx.Problem(
        sp,
        fx.HeatDiffusion(conductivity=1.0, dim=3),
        dirichlet_bcs=[fx.DirichletBC.on_boundary(r_dom.mesh, g_smooth)],
        body_force=1.0,
    ).solve(fx.SolverConfig(method="direct"))
    assert _max_interior_c0_jump(sol_sm) <= 1e-12


@pytest.mark.parametrize("shape", ["2d_quad", "2d_tri", "3d_hex", "3d_tet"])
def test_two_irregular_multilevel_standalone_hanging_and_smooth_dirichlet(shape: str):
    """Verify 2-irregular standalone meshes with hanging nodes on dOmega_D under smooth BCs."""
    macro = {
        "2d_quad": fx.rectangle_quad(2, 2, degree=2),
        "2d_tri": fx.rectangle_tri(2, 2, degree=3),
        "3d_hex": fx.box_hex(2, 1, 1, degree=2),
        "3d_tet": fx.box_tet(2, 1, 1, degree=2),
    }[shape]
    am = AdaptiveMesh(macro)
    am.adapt(refine_cells=[0], balance=False)
    lvl1 = np.flatnonzero(am.leaf_levels == 1)
    am.adapt(refine_cells=[int(lvl1[0])], balance=False)

    standalone = fx.Mesh.from_blocks(vertices=am.mesh.vertices.copy(), cell_blocks=am.mesh.cell_blocks)
    sp = fx.FunctionSpace(standalone, n_components=1, hierarchy=None)
    assert len(sp.hanging_constraints) > 0
    if standalone.dim == 2:
        g_fn = lambda x: jnp.sin(math.pi * x[:, 0]) * jnp.cos(math.pi * x[:, 1]) + jnp.exp(0.3 * x[:, 0])
    else:
        g_fn = lambda x: jnp.sin(math.pi * x[:, 0]) * jnp.cos(math.pi * x[:, 1]) * jnp.exp(0.2 * x[:, 2])
    sol = fx.Problem(
        sp,
        fx.HeatDiffusion(conductivity=1.4, dim=standalone.dim),
        dirichlet_bcs=[fx.DirichletBC.on_boundary(standalone, g_fn)],
        body_force=lambda x: jnp.sin(2.0 * x[:, 0]),
    ).solve(fx.SolverConfig(method="direct"))
    jmp = _max_interior_c0_jump(sol)
    assert jmp <= 1e-12, f"Expected C^0 interface jump <= 1e-12, got {jmp:.3e}"


# ---------------------------------------------------------------------------
# 3. Multi-Cycle AMR, Estimators, Transfer, & Mixed TET+HEX Non-Conforming Bugs
# ---------------------------------------------------------------------------


def _attach_lr_tags(mesh: fx.Mesh) -> fx.Mesh:
    left_fb = mesh.locate_boundary_facet_blocks(lambda x: x[:, 0] <= 1e-10)
    right_fb = mesh.locate_boundary_facet_blocks(lambda x: x[:, 0] >= 1.0 - 1e-10)
    fblocks = [
        fx.FacetBlock(fb.cell_type, fb.degree, fb.facets, np.full((fb.n_facets,), 1, dtype=np.int32))
        for fb in left_fb
    ] + [
        fx.FacetBlock(fb.cell_type, fb.degree, fb.facets, np.full((fb.n_facets,), 2, dtype=np.int32))
        for fb in right_fb
    ]
    return fx.Mesh.from_blocks(
        vertices=mesh.vertices,
        cell_blocks=mesh.cell_blocks,
        region_names=mesh.region_names,
        facet_blocks=fblocks,
        boundary_names={"left": 1, "right": 2},
    )


def test_amr_multicycle_mixed_grids_balance_veto_and_simultaneous_hp_transfer():
    """Verify multi-cycle AMR, 2:1 balance veto, vector hp transfer, RegionPhysics, & coarsen-all."""
    base = _attach_lr_tags(
        fx.rectangle_mixed_tri_quad(2, 2, degree=2).with_regions(
            {"bottom": lambda c: c[:, 1] < 0.5, "top": lambda c: c[:, 1] >= 0.5}
        )
    )
    am = AdaptiveMesh(base)
    r1 = am.adapt(refine_cells=[0], balance=True)
    r2 = am.adapt(refine_cells=[int(np.flatnonzero(r1.leaf_levels == 1)[0])], balance=True)
    assert int(np.max(r2.leaf_levels)) == 2

    # 2:1 balance veto: level==1 neighbors of level==2 leaves cannot coarsen back to level 0
    r_veto = am.adapt(coarsen_cells=(r2.leaf_levels == 1), balance=True)
    assert len(am._find_balance_violations(am._collect_all_leaf_uids())) == 0
    assert int(np.max(r_veto.leaf_levels)) == 2

    # Simultaneous h-coarsen + h-refine + p-elevate/coarsen + exact P_2 vector transfer
    sp_prev = fx.FunctionSpace(am.mesh, n_components=2)
    u_vec = lambda x: np.stack(
        [
            0.5 + 1.2 * x[:, 0] ** 2 - 0.7 * x[:, 0] * x[:, 1] + 0.4 * x[:, 1] ** 2,
            -0.3 + 0.6 * x[:, 0] - 0.9 * x[:, 1] ** 2 + 0.5 * x[:, 0] ** 2,
        ],
        axis=-1,
    )
    u_prev = jnp.asarray(u_vec(am.mesh.vertices).reshape(-1), dtype=jnp.float64)
    lvl0 = np.flatnonzero(am.leaf_levels == 0)
    p_new = np.where(np.arange(am.n_active_cells) % 2 == 0, 3, 2)
    delta = am.adapt(
        refine_cells=[int(lvl0[0])] if lvl0.size > 0 else [],
        coarsen_cells=(am.leaf_levels == 2),
        p_changes=p_new,
        balance=True,
    )
    sp_next = fx.FunctionSpace(delta.mesh, n_components=2)
    u_trans = transfer_solution(u_prev, sp_prev, sp_next, delta)
    u_ex_next = u_vec(delta.mesh.vertices).reshape(-1)
    np.testing.assert_allclose(np.asarray(u_trans), u_ex_next, rtol=0.0, atol=1e-12)

    reg_phys = fx.RegionPhysics(
        delta.mesh,
        {
            "bottom": fx.LinearElasticity(E=100.0, nu=0.25, dim=2),
            "top": fx.LinearElasticity(E=250.0, nu=0.3, dim=2),
        },
    )
    prob = fx.Problem(
        sp_next,
        reg_phys,
        dirichlet_bcs=[fx.DirichletBC.from_tag(delta.mesh, "left", 0.0)],
        neumann_bcs=[fx.NeumannBC.from_tag(delta.mesh, "right", (1.0, -0.5))],
    )
    sol = prob.solve(fx.SolverConfig(method="direct"))
    assert bool(jnp.all(jnp.isfinite(kelly_error_estimator(sol, problem=prob))))
    assert bool(jnp.all(jnp.isfinite(zz_error_estimator(sol))))

    while np.any(am.leaf_levels > 0):
        am.coarsen(balance=True)
    am.adapt(p_changes=np.full((am.n_active_cells,), 2, dtype=np.int32))
    assert am.mesh.n_cells == base.n_cells and am.mesh.n_vertices == base.n_vertices
    assert np.array_equal(am.mesh.cell_tags, base.cell_tags)


def test_kelly_and_zz_estimators_exactness_on_nonconforming_and_bimaterial_meshes():
    """Verify Kelly & ZZ vanish (<= 1e-11) on exact polynomial solutions with hanging/Neumann/bimaterial."""
    # 1. 2D mixed-p + hanging + nonzero body_force + nonzero NeumannBC
    am_kn = AdaptiveMesh(_attach_lr_tags(fx.rectangle_quad(2, 2, degree=2)))
    am_kn.adapt(refine_cells=[0], p_changes=[3, 2, 2, 3], balance=True)
    m_kn = am_kn.mesh
    sp_kn = fx.FunctionSpace(m_kn, n_components=1)
    k_c = 2.5
    u_q = lambda x: 0.4 + 1.1 * x[:, 0] ** 2 - 0.6 * x[:, 0] * x[:, 1] + 0.8 * x[:, 1] ** 2
    prob_kn = fx.Problem(
        sp_kn,
        fx.HeatDiffusion(conductivity=k_c, dim=2),
        dirichlet_bcs=[
            fx.DirichletBC.from_predicate(
                m_kn, lambda x: (x[:, 0] <= 1e-10) | (x[:, 1] <= 1e-10) | (x[:, 1] >= 1.0 - 1e-10), u_q
            )
        ],
        neumann_bcs=[fx.NeumannBC.from_tag(m_kn, "right", lambda x: k_c * (2.2 * x[:, 0] - 0.6 * x[:, 1]))],
        body_force=lambda x: jnp.full((x.shape[0],), -k_c * 3.8, dtype=jnp.float64),
    )
    sol_kn = prob_kn.solve(fx.SolverConfig(method="direct"))
    assert float(jnp.max(kelly_error_estimator(sol_kn, problem=prob_kn))) <= 1e-11
    assert float(jnp.max(zz_error_estimator(sol_kn))) <= 1e-11
    assert float(jnp.min(estimate_hp_smoothness(sol_kn))) > 0.85

    # 2. Bimaterial RegionPhysics + hanging nodes on interface with exact piecewise-quadratic u
    m_rz_base = fx.rectangle_quad(2, 2, degree=2).with_regions(
        {"left": lambda c: c[:, 0] < 0.5, "right": lambda c: c[:, 0] > 0.5}
    )
    am_rz = AdaptiveMesh(m_rz_base)
    am_rz.adapt(refine_cells=[0], balance=True)
    m_rz = am_rz.mesh
    u_pw = lambda x: np.where(
        x[:, 0] <= 0.5,
        (x[:, 0] - 0.5) ** 2 + 0.5 * x[:, 0] + 0.3 * x[:, 1] ** 2,
        0.5 * (x[:, 0] - 0.5) ** 2 + 0.25 * (x[:, 0] - 0.5) + 0.25 + 0.3 * x[:, 1] ** 2,
    )
    prob_rz = fx.Problem(
        fx.FunctionSpace(m_rz, n_components=1),
        fx.RegionPhysics(
            m_rz,
            {"left": fx.HeatDiffusion(conductivity=2.0, dim=2), "right": fx.HeatDiffusion(conductivity=4.0, dim=2)},
        ),
        dirichlet_bcs=[fx.DirichletBC.on_boundary(m_rz, u_pw)],
        body_force=lambda x: jnp.where(x[:, 0] < 0.5, -5.2, -6.4),
    )
    sol_rz = prob_rz.solve(fx.SolverConfig(method="direct"))
    assert sol_rz.l2_error(u_pw) <= 1e-12
    assert float(jnp.max(kelly_error_estimator(sol_rz, problem=prob_rz))) <= 1e-11
    assert float(jnp.max(zz_error_estimator(sol_rz))) <= 1e-11


@pytest.mark.parametrize("degree", [1, 2])
def test_3d_mixed_tet_hex_hex_refined_boundary_patch_and_kelly(degree: int):
    """3D mixed TET+HEX with HEX refined (level=1) adjacent to coarse TETs (level=0) must:
    (1) cancel the 4 fine QUAD sub-faces against the 2 coarse TRIANGLE faces in boundary_facet_blocks(),
    (2) enforce C^0 hanging constraints across the cross-shape interface (passing linear patch <= 1e-11),
    (3) produce vanishing Kelly error indicator (<= 1e-11) on an exact linear solution.
    """
    am = AdaptiveMesh(fx.box_mixed_tet_hex(2, 1, 1, degree=degree))
    hex_idx: list[int] = []
    cur = 0
    for blk in am.mesh.cell_blocks:
        if blk.cell_type == fx.CellType.HEXAHEDRON:
            hex_idx.extend(range(cur, cur + blk.n_cells))
        cur += blk.n_cells
    m_nc = am.adapt(refine_cells=hex_idx, balance=True).mesh

    true_ext = lambda x: (
        (np.abs(x[:, 0]) < 1e-10)
        | (np.abs(x[:, 0] - 1.0) < 1e-10)
        | (np.abs(x[:, 1]) < 1e-10)
        | (np.abs(x[:, 1] - 1.0) < 1e-10)
        | (np.abs(x[:, 2]) < 1e-10)
        | (np.abs(x[:, 2] - 1.0) < 1e-10)
    )
    bv = m_nc.boundary_vertices()
    assert bool(np.all(true_ext(m_nc.vertices[bv]))), (
        f"Interior vertices falsely classified as exterior boundary: {m_nc.vertices[bv[~true_ext(m_nc.vertices[bv])]]}"
    )

    sp = fx.FunctionSpace(m_nc, n_components=1)
    u_lin = lambda x: 1.0 + 2.0 * x[:, 0] - 1.5 * x[:, 1] + 0.7 * x[:, 2]
    prob = fx.Problem(
        sp,
        fx.HeatDiffusion(conductivity=1.0, dim=3),
        dirichlet_bcs=[fx.DirichletBC.from_predicate(m_nc, true_ext, u_lin)],
    )
    sol = prob.solve(fx.SolverConfig(method="direct"))
    assert sol.l2_error(u_lin) <= 1e-11
    assert float(jnp.max(kelly_error_estimator(sol, problem=prob))) <= 1e-11


@pytest.mark.parametrize("degree", [2, 3])
def test_3d_mixed_tet_hex_tet_refined_c0_conformity(degree: int):
    """3D mixed TET+HEX with TETs refined (level=1) adjacent to coarse HEX (level=0, p >= 2)
    must restrict the coarse QUAD(p_c) face to total polynomial degree <= p_eff so fine
    TRIANGLE(p_f) sub-faces match the coarse HEX face with exact C^0 continuity (<= 1e-12).
    """
    am = AdaptiveMesh(fx.box_mixed_tet_hex(2, 1, 1, degree=degree))
    tet_idx: list[int] = []
    cur = 0
    for blk in am.mesh.cell_blocks:
        if blk.cell_type == fx.CellType.TETRAHEDRON:
            tet_idx.extend(range(cur, cur + blk.n_cells))
        cur += blk.n_cells
    m_nc = am.adapt(refine_cells=tet_idx, balance=True).mesh
    sp = fx.FunctionSpace(m_nc, n_components=1)
    sol = fx.Problem(
        sp,
        fx.HeatDiffusion(conductivity=1.0, dim=3),
        dirichlet_bcs=[fx.DirichletBC.on_boundary(m_nc, 0.0)],
        body_force=1.0,
    ).solve(fx.SolverConfig(method="direct"))
    jmp = _max_interior_c0_jump(sol)
    assert jmp <= 1e-12, f"Expected C^0 interface jump <= 1e-12, got {jmp:.3e}"
