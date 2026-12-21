"""Exact polynomial-preserving solution transfer across h-, p-, and hp-adaptation steps."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..fem.bcs import ConstraintSystem
from ..fem.space import FunctionSpace
from ..reference.elements import CellType, _accurate_inv, get_reference_element
from ..reference.quadrature import make_quadrature
from .hierarchy import AdaptationResult

_P_TRANSFER_CACHE: dict[tuple[CellType, int, int], np.ndarray] = {}
_REF_PROJ_CACHE: dict[tuple[CellType, int, int], np.ndarray] = {}


def _get_p_transfer_matrix(
    cell_type: CellType, p_old: int, p_new: int
) -> np.ndarray:
    """Return cached ``(N_new, N_old)`` reference transfer matrix for pure $p$-change."""
    key = (cell_type, int(p_old), int(p_new))
    cached = _P_TRANSFER_CACHE.get(key)
    if cached is not None:
        return cached

    ref_old = get_reference_element(cell_type, p_old)
    ref_new = get_reference_element(cell_type, p_new)
    if p_new >= p_old:
        T, _ = ref_old.tabulate(ref_new.reference_nodes)
        T = T.copy()
    else:
        qrule = make_quadrature(cell_type, p_old + p_new)
        phi_old, _ = ref_old.tabulate(qrule.points)
        phi_new, _ = ref_new.tabulate(qrule.points)
        w = qrule.weights
        M_new = phi_new.T @ (w[:, None] * phi_new)
        R = phi_new.T @ (w[:, None] * phi_old)
        T = _accurate_inv(M_new) @ R
    T.setflags(write=False)
    _P_TRANSFER_CACHE[key] = T
    return T


def _get_ref_quad_projector(
    cell_type: CellType, degree: int, quad_degree: int
) -> np.ndarray:
    key = (cell_type, int(degree), int(quad_degree))
    cached = _REF_PROJ_CACHE.get(key)
    if cached is not None:
        return cached
    ref = get_reference_element(cell_type, degree)
    qrule = make_quadrature(cell_type, quad_degree)
    phi, _ = ref.tabulate(qrule.points)
    w = qrule.weights
    M = phi.T @ (w[:, None] * phi)
    P = _accurate_inv(M) @ (phi.T * w[None, :])
    P.setflags(write=False)
    _REF_PROJ_CACHE[key] = P
    return P


def _solve_small_spd_np(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Closed-form batched ``(M, P, P)`` solve for ``P in {1, 2, 3}`` (zero ``.linalg.solve``)."""
    p = A.shape[-1]
    if p == 1:
        denom = np.where(np.abs(A[:, 0, 0]) > 1e-30, A[:, 0, 0], 1.0)
        return np.where(np.abs(A[:, 0, 0]) > 1e-30, b[:, 0] / denom, 0.0)[:, None]

    if p == 2:
        a00, a01 = A[:, 0, 0], A[:, 0, 1]
        a10, a11 = A[:, 1, 0], A[:, 1, 1]
        det = a00 * a11 - a01 * a10
        ok = np.abs(det) > 1e-30
        safe_det = np.where(ok, det, 1.0)
        x0 = np.where(ok, (a11 * b[:, 0] - a01 * b[:, 1]) / safe_det, 0.0)
        x1 = np.where(ok, (-a10 * b[:, 0] + a00 * b[:, 1]) / safe_det, 0.0)
        return np.column_stack([x0, x1])

    a00, a01, a02 = A[:, 0, 0], A[:, 0, 1], A[:, 0, 2]
    a10, a11, a12 = A[:, 1, 0], A[:, 1, 1], A[:, 1, 2]
    a20, a21, a22 = A[:, 2, 0], A[:, 2, 1], A[:, 2, 2]

    c00 = a11 * a22 - a12 * a21
    c01 = -(a10 * a22 - a12 * a20)
    c02 = a10 * a21 - a11 * a20
    c10 = -(a01 * a22 - a02 * a21)
    c11 = a00 * a22 - a02 * a20
    c12 = -(a00 * a21 - a01 * a20)
    c20 = a01 * a12 - a02 * a11
    c21 = -(a00 * a12 - a02 * a10)
    c22 = a00 * a11 - a01 * a10

    det = a00 * c00 + a01 * c01 + a02 * c02
    ok = np.abs(det) > 1e-30
    inv_d = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    x0 = (c00 * b[:, 0] + c10 * b[:, 1] + c20 * b[:, 2]) * inv_d
    x1 = (c01 * b[:, 0] + c11 * b[:, 1] + c21 * b[:, 2]) * inv_d
    x2 = (c02 * b[:, 0] + c12 * b[:, 1] + c22 * b[:, 2]) * inv_d
    return np.column_stack([x0, x1, x2])


def _det_jacobian_np(J: np.ndarray) -> np.ndarray:
    """Compute positive Jacobian measure ``|det(J)|`` or ``sqrt(det(J @ J.T))`` for ``(Q, P, D)``."""
    p_dim = J.shape[1]
    dim = J.shape[2]
    if p_dim == dim:
        if p_dim == 1:
            return np.abs(J[:, 0, 0])
        if p_dim == 2:
            return np.abs(J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0])
        c00 = J[:, 1, 1] * J[:, 2, 2] - J[:, 1, 2] * J[:, 2, 1]
        c01 = -(J[:, 1, 0] * J[:, 2, 2] - J[:, 1, 2] * J[:, 2, 0])
        c02 = J[:, 1, 0] * J[:, 2, 1] - J[:, 1, 1] * J[:, 2, 0]
        return np.abs(J[:, 0, 0] * c00 + J[:, 0, 1] * c01 + J[:, 0, 2] * c02)

    G = np.einsum("qpd,qrd->qpr", J, J)
    if p_dim == 1:
        return np.sqrt(np.maximum(G[:, 0, 0], 0.0))
    det_g = G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1] * G[:, 1, 0]
    return np.sqrt(np.maximum(det_g, 0.0))


def _invert_cell_xi(
    cell_type: CellType,
    degree: int,
    cell_coords: np.ndarray,
    query_pts: np.ndarray,
) -> np.ndarray:
    """Invert physical coordinates ``query_pts`` ``(M, D)`` to reference ``xi`` ``(M, P)``."""
    m = int(query_pts.shape[0])
    ref = get_reference_element(cell_type, degree)
    p_dim = ref.parametric_dim
    if m == 0:
        return np.empty((0, p_dim), dtype=np.float64)

    # Exact closed-form affine initial guess from corner vertices.
    if cell_type == CellType.INTERVAL:
        x0 = cell_coords[0]
        u = cell_coords[1] - x0
        u_sq = float(np.dot(u, u))
        xi = (
            (2.0 * ((query_pts - x0[None, :]) @ u) / u_sq - 1.0)[:, None]
            if u_sq > 1e-30
            else np.zeros((m, 1), dtype=np.float64)
        )
    elif cell_type == CellType.TRIANGLE:
        x0 = cell_coords[0]
        E = np.stack([cell_coords[1] - x0, cell_coords[2] - x0], axis=0)  # (2, D)
        G = np.broadcast_to(E @ E.T, (m, 2, 2))
        rhs = (query_pts - x0[None, :]) @ E.T
        xi = _solve_small_spd_np(G, rhs)
    elif cell_type == CellType.TETRAHEDRON:
        x0 = cell_coords[0]
        E = np.stack(
            [cell_coords[1] - x0, cell_coords[2] - x0, cell_coords[3] - x0], axis=0
        )  # (3, D)
        G = np.broadcast_to(E @ E.T, (m, 3, 3))
        rhs = (query_pts - x0[None, :]) @ E.T
        xi = _solve_small_spd_np(G, rhs)
    else:
        xi = np.zeros((m, p_dim), dtype=np.float64)

    # Gauss-Newton polish (converges in 0 steps for straight simplices, 3-4 for quads/hexes).
    for _ in range(8):
        phi, dphi = ref.tabulate(xi)
        res = (phi @ cell_coords) - query_pts  # (M, D)
        if float(np.max(np.abs(res))) <= 1e-14:
            break
        J = np.einsum("nd,mnp->mpd", cell_coords, dphi)  # (M, P, D)
        JTJ = np.einsum("mpd,mrd->mpr", J, J)  # (M, P, P)
        JTr = np.einsum("mpd,md->mp", J, res)  # (M, P)
        step = _solve_small_spd_np(JTJ, JTr)
        xi = xi - step
        if cell_type in (CellType.INTERVAL, CellType.QUAD, CellType.HEXAHEDRON):
            xi = np.clip(xi, -1.0 - 1e-11, 1.0 + 1e-11)
        if float(np.max(np.abs(step))) <= 1e-14:
            break

    return xi


def _build_cell_batch_index(space: FunctionSpace) -> tuple[np.ndarray, np.ndarray]:
    """Map global cell index ``0 .. E_total - 1`` to ``(batch_idx, local_elem_idx)``."""
    n_cells = space.n_elements
    b_idx = np.empty((n_cells,), dtype=np.int32)
    loc_idx = np.empty((n_cells,), dtype=np.int32)
    for bi, batch in enumerate(space.batches):
        s = batch.global_cell_offset
        e = s + batch.n_elements
        b_idx[s:e] = bi
        loc_idx[s:e] = np.arange(batch.n_elements, dtype=np.int32)
    return b_idx, loc_idx


def transfer_solution(
    u_old: jax.Array,
    old_space: FunctionSpace,
    new_space: FunctionSpace,
    delta: AdaptationResult,
    *,
    constraints: ConstraintSystem | None = None,
) -> jax.Array:
    """Transfer primary field ``u_old`` from ``old_space`` to ``new_space`` across ``delta``.

    Performs exact Lagrange interpolation on unchanged, $h$-refined, and $p$-elevated
    elements, exact element-local $L^2$ projection on $h$-coarsened and $p$-coarsened
    elements (averaged across shared nodes), and enforces ``constraints`` (or
    ``new_space.hanging_constraints`` when ``constraints is None``) so the transferred
    vector is $C^0$-conforming and exact to machine precision for all polynomials
    $u \\in \\mathcal{P}_{\\min(p_{\\text{old}}, p_{\\text{new}})}$.
    """
    if old_space.n_components != new_space.n_components:
        raise ValueError(
            f"old_space.n_components ({old_space.n_components}) does not match "
            f"new_space.n_components ({new_space.n_components})."
        )
    if new_space.n_elements != int(delta.leaf_uids.shape[0]):
        raise ValueError(
            f"new_space.n_elements ({new_space.n_elements}) does not match "
            f"delta active cell count ({delta.leaf_uids.shape[0]})."
        )

    u_comp = new_space.n_components
    v_new = new_space.n_nodes
    u_old_nodes = np.asarray(
        old_space.primary_nodal_values(jnp.asarray(u_old, dtype=jnp.float64)),
        dtype=np.float64,
    )
    old_verts = np.asarray(old_space.mesh.vertices, dtype=np.float64)
    new_verts = np.asarray(new_space.mesh.vertices, dtype=np.float64)

    old_b_of, old_loc_of = _build_cell_batch_index(old_space)
    new_b_of, new_loc_of = _build_cell_batch_index(new_space)

    u_accum = np.zeros((v_new, u_comp), dtype=np.float64)
    u_count = np.zeros((v_new,), dtype=np.float64)

    def _scatter_elem(new_nodes: np.ndarray, vals: np.ndarray) -> None:
        np.add.at(u_accum, new_nodes, vals)
        np.add.at(u_count, new_nodes, 1.0)

    # 1. Unchanged elements (fast vectorized copy per batch pair)
    if delta.kept_old_cell_idx.size > 0:
        for old_g_raw, new_g_raw in zip(
            delta.kept_old_cell_idx.tolist(), delta.kept_new_cell_idx.tolist()
        ):
            old_g = int(old_g_raw)
            new_g = int(new_g_raw)
            ob = old_space.batches[int(old_b_of[old_g])]
            nb = new_space.batches[int(new_b_of[new_g])]
            o_nodes = ob.cells_np[int(old_loc_of[old_g])]
            n_nodes = nb.cells_np[int(new_loc_of[new_g])]
            if (
                o_nodes.shape == n_nodes.shape
                and float(np.max(np.abs(old_verts[o_nodes] - new_verts[n_nodes])))
                <= 1e-11
            ):
                _scatter_elem(n_nodes, u_old_nodes[o_nodes])
            else:
                xi_in_old = _invert_cell_xi(
                    ob.cell_type, ob.degree, old_verts[o_nodes], new_verts[n_nodes]
                )
                phi_o, _ = ob.element.tabulate(xi_in_old)
                _scatter_elem(n_nodes, phi_o @ u_old_nodes[o_nodes])

    # 2. Pure p-changed elements (exact elevation or local L2 p-coarsening)
    for old_g, new_g in delta.p_changed_map.items():
        ob = old_space.batches[int(old_b_of[old_g])]
        nb = new_space.batches[int(new_b_of[new_g])]
        o_nodes = ob.cells_np[int(old_loc_of[old_g])]
        n_nodes = nb.cells_np[int(new_loc_of[new_g])]
        n_cv = ob.cell_type.n_vertices
        if (
            float(
                np.max(
                    np.abs(old_verts[o_nodes[:n_cv]] - new_verts[n_nodes[:n_cv]])
                )
            )
            <= 1e-11
        ):
            T_mat = _get_p_transfer_matrix(ob.cell_type, ob.degree, nb.degree)
            _scatter_elem(n_nodes, T_mat @ u_old_nodes[o_nodes])
        else:
            xi_in_old = _invert_cell_xi(
                ob.cell_type, ob.degree, old_verts[o_nodes], new_verts[n_nodes]
            )
            phi_o, _ = ob.element.tabulate(xi_in_old)
            _scatter_elem(n_nodes, phi_o @ u_old_nodes[o_nodes])

    # 3. h-refined elements (parent -> active child descendants)
    for old_g, child_new_list in delta.refined_parent_to_children.items():
        ob = old_space.batches[int(old_b_of[old_g])]
        o_nodes = ob.cells_np[int(old_loc_of[old_g])]
        x_parent = old_verts[o_nodes]
        u_parent = u_old_nodes[o_nodes]

        for c_new in child_new_list:
            nb = new_space.batches[int(new_b_of[c_new])]
            n_nodes = nb.cells_np[int(new_loc_of[c_new])]
            x_child = new_verts[n_nodes]

            if nb.degree >= ob.degree:
                xi_in_p = _invert_cell_xi(
                    ob.cell_type, ob.degree, x_parent, x_child
                )
                phi_p, _ = ob.element.tabulate(xi_in_p)
                _scatter_elem(n_nodes, phi_p @ u_parent)
            else:
                qdeg = ob.degree + nb.degree
                qrule = make_quadrature(nb.cell_type, qdeg)
                phi_cq, _ = nb.element.tabulate(qrule.points)
                xq_child = phi_cq @ x_child
                xi_q_p = _invert_cell_xi(
                    ob.cell_type, ob.degree, x_parent, xq_child
                )
                phi_pq, _ = ob.element.tabulate(xi_q_p)
                uq_vals = phi_pq @ u_parent
                P_proj = _get_ref_quad_projector(nb.cell_type, nb.degree, qdeg)
                _scatter_elem(n_nodes, P_proj @ uq_vals)

    # 4. h-coarsened elements (old sibling children -> restored parent via physical L2 projection)
    for new_parent_g, old_children in delta.coarsened_children_to_parent.items():
        nb = new_space.batches[int(new_b_of[new_parent_g])]
        n_nodes = nb.cells_np[int(new_loc_of[new_parent_g])]
        x_parent = new_verts[n_nodes]
        n_loc_new = nb.element.n_nodes

        M_par = np.zeros((n_loc_new, n_loc_new), dtype=np.float64)
        B_par = np.zeros((n_loc_new, u_comp), dtype=np.float64)

        for old_c in old_children:
            ob = old_space.batches[int(old_b_of[old_c])]
            o_nodes = ob.cells_np[int(old_loc_of[old_c])]
            x_child = old_verts[o_nodes]
            u_child = u_old_nodes[o_nodes]

            qdeg = ob.degree + nb.degree
            qrule = make_quadrature(ob.cell_type, qdeg)
            phi_c, dphi_c = ob.element.tabulate(qrule.points)
            xq = phi_c @ x_child
            uq = phi_c @ u_child

            J_c = np.einsum("nd,qnp->qpd", x_child, dphi_c)
            jxw = _det_jacobian_np(J_c) * qrule.weights

            xi_par = _invert_cell_xi(nb.cell_type, nb.degree, x_parent, xq)
            phi_par, _ = nb.element.tabulate(xi_par)

            M_par += phi_par.T @ (jxw[:, None] * phi_par)
            B_par += phi_par.T @ (jxw[:, None] * uq)

        u_parent_proj = _accurate_inv(M_par) @ B_par
        _scatter_elem(n_nodes, u_parent_proj)

    u_nodal_new = u_accum / np.maximum(u_count[:, None], 1.0)

    if new_space.n_nodal_enrichments == 0 and new_space.n_dofs == v_new * u_comp:
        u_flat_new = jnp.asarray(u_nodal_new.reshape(-1), dtype=jnp.float64)
    else:
        prim_dofs = new_space.dof_index(
            np.arange(v_new, dtype=np.int32), component=None, enrichment=0
        )
        u_flat_new = (
            jnp.zeros((new_space.n_dofs,), dtype=jnp.float64)
            .at[jnp.asarray(prim_dofs, dtype=jnp.int32)]
            .set(jnp.asarray(u_nodal_new.reshape(-1), dtype=jnp.float64))
        )

    if constraints is not None:
        return constraints.prolongate(constraints.reduce_initial_guess(u_flat_new))

    if len(new_space.hanging_constraints) > 0:
        hc_sys = ConstraintSystem.from_bcs(
            new_space, hanging_constraints=new_space.hanging_constraints
        )
        return hc_sys.prolongate(hc_sys.reduce_initial_guess(u_flat_new))

    return u_flat_new
