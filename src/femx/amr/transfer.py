"""Exact polynomial-preserving solution and bound-preserving internal-state transfer across AMR and XFEM."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from ..fem.bcs import ConstraintSystem
from ..fem.space import FunctionSpace
from ..physics.base import PhysicsModel
from ..physics.regions import (
    RegionPhysics,
    _is_batch_state_mapping,
    _sanitize_sub_physics_state,
)
from ..reference.elements import CellType, _accurate_inv, get_reference_element
from ..reference.quadrature import make_quadrature
from .hierarchy import AdaptationResult

if TYPE_CHECKING:
    from ..xfem.space import XFEMSpace

_P_TRANSFER_CACHE: dict[tuple[CellType, int, int], np.ndarray] = {}
_REF_PROJ_CACHE: dict[tuple[CellType, int, int], np.ndarray] = {}
_REF_SAFE_PROJ_CACHE: dict[tuple[CellType, int, int], np.ndarray | None] = {}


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
    P = np.linalg.pinv(M, rcond=1e-12) @ (phi.T * w[None, :])
    P.setflags(write=False)
    _REF_PROJ_CACHE[key] = P
    return P


def _get_ref_quad_projector_safe(
    cell_type: CellType, degree: int, quad_degree: int
) -> np.ndarray | None:
    """Return cached weighted reference $L^2(\\hat{K})$ projector if well-conditioned, else ``None``."""
    key = (cell_type, int(degree), int(quad_degree))
    if key in _REF_SAFE_PROJ_CACHE:
        return _REF_SAFE_PROJ_CACHE[key]
    ref = get_reference_element(cell_type, degree)
    qrule = make_quadrature(cell_type, quad_degree)
    if qrule.n_points < ref.n_nodes:
        _REF_SAFE_PROJ_CACHE[key] = None
        return None
    w_sum = float(np.sum(qrule.weights))
    if w_sum <= 0.0:
        _REF_SAFE_PROJ_CACHE[key] = None
        return None
    w_norm = qrule.weights / w_sum
    phi, _ = ref.tabulate(qrule.points)
    G = phi.T @ (w_norm[:, None] * phi)
    svals = np.linalg.svd(G, compute_uv=False)
    if svals.size == 0 or svals[0] <= 0.0 or (svals[-1] / svals[0]) < 1e-10:
        _REF_SAFE_PROJ_CACHE[key] = None
        return None
    P = np.linalg.pinv(G, rcond=1e-12) @ (phi.T * w_norm[None, :])
    P.setflags(write=False)
    _REF_SAFE_PROJ_CACHE[key] = P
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


# ---------------------------------------------------------------------------
# Internal State / Constitutive History Projection (AMR & XFEM, 1D / 2D / 3D)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _StatePyTreeSpec:
    """Flattened scalar layout for arbitrary ``(E, Q, *var_shape)`` quadrature state PyTrees."""

    treedef: Any
    var_shapes: tuple[tuple[int, ...], ...]
    leaf_sizes: tuple[int, ...]
    leaf_dtypes: tuple[Any, ...]
    total_components: int

    @classmethod
    def from_physics(cls, sub_physics: PhysicsModel) -> _StatePyTreeSpec:
        tmpl = sub_physics.init_state(1, 1)
        leaves, treedef = jax.tree_util.tree_flatten(tmpl)
        var_shapes: list[tuple[int, ...]] = []
        leaf_sizes: list[int] = []
        leaf_dtypes: list[Any] = []
        for lf in leaves:
            arr = np.asarray(lf)
            vs = tuple(int(s) for s in arr.shape[2:])
            var_shapes.append(vs)
            leaf_sizes.append(int(np.prod(vs)) if vs else 1)
            leaf_dtypes.append(lf.dtype if hasattr(lf, "dtype") else jnp.float64)
        return cls(
            treedef=treedef,
            var_shapes=tuple(var_shapes),
            leaf_sizes=tuple(leaf_sizes),
            leaf_dtypes=tuple(leaf_dtypes),
            total_components=int(sum(leaf_sizes)),
        )


def _pack_batch_state_np(
    st_b: Any,
    n_elem: int,
    n_quad: int,
    sub_physics: PhysicsModel,
    spec: _StatePyTreeSpec,
) -> np.ndarray:
    """Pack a single-batch constitutive state PyTree into ``(E, Q, M)`` float64 NumPy array."""
    eff_st = sub_physics.init_state(n_elem, n_quad) if st_b is None else st_b
    if spec.total_components == 0:
        return np.zeros((n_elem, n_quad, 0), dtype=np.float64)
    leaves, _ = jax.tree_util.tree_flatten(eff_st)
    parts = [
        np.asarray(lf, dtype=np.float64).reshape((n_elem, n_quad, m_k))
        for lf, m_k in zip(leaves, spec.leaf_sizes)
    ]
    return np.concatenate(parts, axis=-1)


def _unpack_batch_state_jax(
    S_np: np.ndarray,
    spec: _StatePyTreeSpec,
) -> Any:
    """Unpack ``(E, Q, M)`` NumPy array back into the original JAX quadrature state PyTree."""
    n_elem, n_quad = int(S_np.shape[0]), int(S_np.shape[1])
    leaves_out: list[jax.Array] = []
    offset = 0
    for vs, m_k, dt in zip(spec.var_shapes, spec.leaf_sizes, spec.leaf_dtypes):
        part = S_np[:, :, offset : offset + m_k].reshape((n_elem, n_quad, *vs))
        leaves_out.append(jnp.asarray(part, dtype=dt))
        offset += m_k
    return jax.tree_util.tree_unflatten(spec.treedef, leaves_out)


@dataclass(frozen=True)
class SourceCellStatePacket:
    """Compact host packet carrying one source element's quadrature geometry and flattened state.

    Shared between single-process :func:`transfer_state` / :func:`transfer_xfem_state`
    and distributed ``transfer_distributed_state`` (SPMD ``allgather_pyobj`` exchange).
    """

    g_cell: int
    cell_type: CellType
    degree: int
    quad_degree: int
    is_cut: bool
    is_affine_std_quad: bool
    cell_coords: np.ndarray
    x_q: np.ndarray
    xi_q: np.ndarray
    JxW: np.ndarray
    valid_mask: np.ndarray
    side_sign: np.ndarray | None
    flat_state: np.ndarray


@dataclass(frozen=True)
class TargetCellDescriptor:
    """Host descriptor of a target element's quadrature geometry and cut-side metadata."""

    g_cell: int
    cell_type: CellType
    degree: int
    quad_degree: int
    is_cut: bool
    cell_coords: np.ndarray
    x_q: np.ndarray
    xi_q: np.ndarray
    JxW: np.ndarray
    valid_mask: np.ndarray
    side_sign: np.ndarray | None


def _batch_local_mesh_cells(batch: Any) -> np.ndarray:
    if hasattr(batch, "global_cell_indices"):
        return np.asarray(batch.global_cell_indices, dtype=np.int64)
    return np.arange(
        int(batch.global_cell_offset),
        int(batch.global_cell_offset) + int(batch.n_elements),
        dtype=np.int64,
    )


def _cell_diameter(coords: np.ndarray, n_corners: int) -> float:
    c_pts = coords[:n_corners]
    span = np.max(c_pts, axis=0) - np.min(c_pts, axis=0)
    return max(float(np.linalg.norm(span)), 1e-14)


def _primary_space_level_set(space: Any) -> Any:
    ls_seq = getattr(space, "level_sets", ())
    if ls_seq and len(ls_seq) >= 1:
        return ls_seq[0]
    return None


def extract_target_cell_descriptors(
    space: FunctionSpace | XFEMSpace,
    *,
    global_cell_ids: np.ndarray | None = None,
    cell_filter_tag: int | None = None,
    side_level_set: Any = None,
    owner_only_global_cells: set[int] | None = None,
) -> dict[int, TargetCellDescriptor]:
    """Extract target cell quadrature descriptors keyed by global cell index."""
    verts_np = np.asarray(space.mesh.vertices, dtype=np.float64)
    tags_np = (
        np.asarray(space.mesh.cell_tags, dtype=np.int32)
        if cell_filter_tag is not None
        else None
    )
    g_map = (
        None
        if global_cell_ids is None
        else np.asarray(global_cell_ids, dtype=np.int64)
    )
    eff_ls = (
        side_level_set
        if side_level_set is not None
        else _primary_space_level_set(space)
    )

    out: dict[int, TargetCellDescriptor] = {}
    for batch in space.batches:
        if batch.n_elements == 0:
            continue
        loc_mesh_cells = _batch_local_mesh_cells(batch)
        if cell_filter_tag is not None:
            assert tags_np is not None
            sel = np.flatnonzero(tags_np[loc_mesh_cells] == int(cell_filter_tag))
            if sel.size == 0:
                continue
        else:
            sel = np.arange(batch.n_elements, dtype=np.int64)

        g_cells = loc_mesh_cells if g_map is None else g_map[loc_mesh_cells]
        is_cut = bool(
            getattr(batch, "is_cut", False)
            and getattr(batch, "cut_quadrature", None) is not None
        )
        xq_b = np.asarray(batch.geometry.x_q, dtype=np.float64)
        jxw_b = np.asarray(batch.geometry.JxW, dtype=np.float64)
        qdeg = int(batch.quadrature.degree)

        if is_cut:
            cq = batch.cut_quadrature
            assert cq is not None
            xi_b = np.asarray(cq.xi_q, dtype=np.float64)
            valid_b = np.asarray(cq.valid_mask, dtype=bool) & (jxw_b > 0.0)
            if side_level_set is not None:
                phi_b = np.asarray(
                    side_level_set.evaluate_host(xq_b[sel]), dtype=np.float64
                )
                side_sel = np.where(phi_b < 0.0, -1.0, 1.0)
            else:
                side_b = np.asarray(cq.side_sign, dtype=np.float64)
                side_sel = side_b[sel]
            for pos_i, loc_e_raw in enumerate(sel.tolist()):
                loc_e = int(loc_e_raw)
                g_c = int(g_cells[loc_e])
                if owner_only_global_cells is not None and g_c not in owner_only_global_cells:
                    continue
                out[g_c] = TargetCellDescriptor(
                    g_cell=g_c,
                    cell_type=batch.cell_type,
                    degree=int(batch.degree),
                    quad_degree=qdeg,
                    is_cut=True,
                    cell_coords=verts_np[batch.cells_np[loc_e]].copy(),
                    x_q=xq_b[loc_e].copy(),
                    xi_q=xi_b[loc_e].copy(),
                    JxW=jxw_b[loc_e].copy(),
                    valid_mask=valid_b[loc_e].copy(),
                    side_sign=side_sel[pos_i].copy(),
                )
        else:
            xi_ref = np.asarray(batch.quadrature.points, dtype=np.float64)
            valid_b = jxw_b > 0.0
            side_sel_uncut: np.ndarray | None = None
            if eff_ls is not None:
                phi_b = np.asarray(
                    eff_ls.evaluate_host(xq_b[sel]), dtype=np.float64
                )
                side_sel_uncut = np.where(phi_b < 0.0, -1.0, 1.0)
            for pos_i, loc_e_raw in enumerate(sel.tolist()):
                loc_e = int(loc_e_raw)
                g_c = int(g_cells[loc_e])
                if owner_only_global_cells is not None and g_c not in owner_only_global_cells:
                    continue
                out[g_c] = TargetCellDescriptor(
                    g_cell=g_c,
                    cell_type=batch.cell_type,
                    degree=int(batch.degree),
                    quad_degree=qdeg,
                    is_cut=False,
                    cell_coords=verts_np[batch.cells_np[loc_e]].copy(),
                    x_q=xq_b[loc_e].copy(),
                    xi_q=xi_ref,
                    JxW=jxw_b[loc_e].copy(),
                    valid_mask=valid_b[loc_e].copy(),
                    side_sign=(
                        None
                        if side_sel_uncut is None
                        else side_sel_uncut[pos_i].copy()
                    ),
                )
    return out


def extract_source_state_packets(
    state_old: Any,
    old_space: FunctionSpace | XFEMSpace,
    sub_physics: PhysicsModel,
    *,
    global_cell_ids: np.ndarray | None = None,
    cell_filter_tag: int | None = None,
    side_level_set: Any = None,
    active_side: Literal["neg", "pos"] | None = None,
    owner_only_global_cells: set[int] | None = None,
) -> dict[int, SourceCellStatePacket]:
    """Pack active quadrature geometry and flattened state per global source cell.

    Parameters
    ----------
    state_old : Any
        Single-batch constitutive PyTree (when ``not old_space.is_mixed`` and not a
        batch-dict) or ``tuple`` / ``dict[int, Any]`` of per-batch states.
    old_space : FunctionSpace or XFEMSpace
    sub_physics : PhysicsModel
        Leaf constitutive model (not ``RegionPhysics`` or ``BimaterialPhysics``).
    global_cell_ids : np.ndarray, optional
        Subdomain-to-global cell mapping for ``femx.distributed``.
    cell_filter_tag : int, optional
        When set (for ``RegionPhysics``), extract only cells with ``cell_tags == cell_filter_tag``
        and index ``state_old`` using region-sliced element positions.
    side_level_set : LevelSetGeometry, optional
        Explicit interface level set for ``BimaterialPhysics``.
    active_side : {"neg", "pos"}, optional
        Restrict ``valid_mask`` to ``side_sign < 0`` (``"neg"``) or ``side_sign >= 0`` (``"pos"``).
    owner_only_global_cells : set[int], optional
        When set in ``femx.distributed``, emit packets only for owned global cells.
    """
    spec = _StatePyTreeSpec.from_physics(sub_physics)
    verts_np = np.asarray(old_space.mesh.vertices, dtype=np.float64)
    tags_np = (
        np.asarray(old_space.mesh.cell_tags, dtype=np.int32)
        if cell_filter_tag is not None
        else None
    )
    g_map = (
        None
        if global_cell_ids is None
        else np.asarray(global_cell_ids, dtype=np.int64)
    )
    eff_ls = (
        side_level_set
        if side_level_set is not None
        else _primary_space_level_set(old_space)
    )

    n_batches = len(old_space.batches)
    is_batch_dict = _is_batch_state_mapping(state_old, sub_physics)

    out: dict[int, SourceCellStatePacket] = {}
    for b_idx, batch in enumerate(old_space.batches):
        if batch.n_elements == 0:
            continue
        loc_mesh_cells = _batch_local_mesh_cells(batch)
        if cell_filter_tag is not None:
            assert tags_np is not None
            sel = np.flatnonzero(tags_np[loc_mesh_cells] == int(cell_filter_tag))
            if sel.size == 0:
                continue
        else:
            sel = np.arange(batch.n_elements, dtype=np.int64)

        n_sel = int(sel.shape[0])
        n_q = int(batch.n_quad_points)

        if state_old is None:
            st_b = None
        elif is_batch_dict:
            st_b = state_old.get(b_idx)
        elif old_space.is_mixed or (
            isinstance(state_old, (tuple, list))
            and len(state_old) == n_batches
            and jax.tree_util.tree_structure(state_old) != spec.treedef
        ):
            st_b = state_old[b_idx]
        else:
            st_b = state_old

        S_sel = _pack_batch_state_np(st_b, n_sel, n_q, sub_physics, spec)
        g_cells = loc_mesh_cells if g_map is None else g_map[loc_mesh_cells]
        is_cut = bool(
            getattr(batch, "is_cut", False)
            and getattr(batch, "cut_quadrature", None) is not None
        )
        xq_b = np.asarray(batch.geometry.x_q, dtype=np.float64)
        jxw_b = np.asarray(batch.geometry.JxW, dtype=np.float64)
        qdeg = int(batch.quadrature.degree)

        if is_cut:
            cq = batch.cut_quadrature
            assert cq is not None
            xi_b = np.asarray(cq.xi_q, dtype=np.float64)
            valid_b = np.asarray(cq.valid_mask, dtype=bool) & (jxw_b > 0.0)
            if side_level_set is not None:
                phi_b = np.asarray(
                    side_level_set.evaluate_host(xq_b[sel]), dtype=np.float64
                )
                side_sel = np.where(phi_b < 0.0, -1.0, 1.0)
            else:
                side_b = np.asarray(cq.side_sign, dtype=np.float64)
                side_sel = side_b[sel]
            for pos_i, loc_e_raw in enumerate(sel.tolist()):
                loc_e = int(loc_e_raw)
                g_c = int(g_cells[loc_e])
                if owner_only_global_cells is not None and g_c not in owner_only_global_cells:
                    continue
                s_sgn = side_sel[pos_i].copy()
                v_msk = valid_b[loc_e].copy()
                if active_side == "neg":
                    v_msk = v_msk & (s_sgn < 0.0)
                elif active_side == "pos":
                    v_msk = v_msk & (s_sgn >= 0.0)
                out[g_c] = SourceCellStatePacket(
                    g_cell=g_c,
                    cell_type=batch.cell_type,
                    degree=int(batch.degree),
                    quad_degree=qdeg,
                    is_cut=True,
                    is_affine_std_quad=False,
                    cell_coords=verts_np[batch.cells_np[loc_e]].copy(),
                    x_q=xq_b[loc_e].copy(),
                    xi_q=xi_b[loc_e].copy(),
                    JxW=jxw_b[loc_e].copy(),
                    valid_mask=v_msk,
                    side_sign=s_sgn,
                    flat_state=S_sel[pos_i].copy(),
                )
        else:
            xi_ref = np.asarray(batch.quadrature.points, dtype=np.float64)
            w_ref = np.asarray(batch.quadrature.weights, dtype=np.float64)
            w_ref_safe = np.maximum(w_ref, 1e-30)
            side_sel_uncut: np.ndarray | None = None
            if eff_ls is not None:
                phi_b = np.asarray(
                    eff_ls.evaluate_host(xq_b[sel]), dtype=np.float64
                )
                side_sel_uncut = np.where(phi_b < 0.0, -1.0, 1.0)
            for pos_i, loc_e_raw in enumerate(sel.tolist()):
                loc_e = int(loc_e_raw)
                g_c = int(g_cells[loc_e])
                if owner_only_global_cells is not None and g_c not in owner_only_global_cells:
                    continue
                jxw_e = jxw_b[loc_e].copy()
                v_msk = jxw_e > 0.0
                s_sgn_u = (
                    None
                    if side_sel_uncut is None
                    else side_sel_uncut[pos_i].copy()
                )
                if active_side == "neg" and s_sgn_u is not None:
                    v_msk = v_msk & (s_sgn_u < 0.0)
                elif active_side == "pos" and s_sgn_u is not None:
                    v_msk = v_msk & (s_sgn_u >= 0.0)
                j_det = jxw_e / w_ref_safe
                is_aff = bool(
                    np.all(v_msk)
                    and j_det.size > 0
                    and float(np.max(np.abs(j_det - j_det[0])))
                    <= 1e-12 * max(abs(float(j_det[0])), 1.0)
                )
                out[g_c] = SourceCellStatePacket(
                    g_cell=g_c,
                    cell_type=batch.cell_type,
                    degree=int(batch.degree),
                    quad_degree=qdeg,
                    is_cut=False,
                    is_affine_std_quad=is_aff,
                    cell_coords=verts_np[batch.cells_np[loc_e]].copy(),
                    x_q=xq_b[loc_e].copy(),
                    xi_q=xi_ref,
                    JxW=jxw_e,
                    valid_mask=v_msk,
                    side_sign=s_sgn_u,
                    flat_state=S_sel[pos_i].copy(),
                )
    return out


def _project_points_ref_space(
    cell_type: CellType,
    p_max: int,
    xi_src: np.ndarray,
    w_src: np.ndarray,
    S_src: np.ndarray,
    xi_dst: np.ndarray,
    *,
    bound_preserving: bool = True,
    bounds_override: tuple[np.ndarray, np.ndarray] | None = None,
    src_quad_degree: int | None = None,
    src_is_affine_std_quad: bool = False,
) -> np.ndarray:
    """Weighted reference $L^2(\\hat{K})$ polynomial reconstruction + convex bound limiter."""
    n_dst = int(xi_dst.shape[0])
    n_comp = int(S_src.shape[1])
    if n_dst == 0 or n_comp == 0:
        return np.zeros((n_dst, n_comp), dtype=np.float64)

    w_sum = float(np.sum(w_src))
    n_src = int(xi_src.shape[0])
    if n_src == 0 or w_sum <= 0.0:
        return np.zeros((n_dst, n_comp), dtype=np.float64)

    w_norm = w_src / w_sum
    s_mean = w_norm @ S_src  # (M,)
    s_local_min = np.min(S_src, axis=0)
    s_local_max = np.max(S_src, axis=0)

    # Fast constant-state shortcut (exact for virgin/uniform states and Q_src == 1):
    # note delta_s == 0 on locally constant cells so neighbor spikes never leak!
    if (
        p_max <= 0
        or n_src == 1
        or float(np.max(s_local_max - s_local_min))
        <= 1e-15 * (float(np.max(np.abs(S_src))) + 1.0)
    ):
        return np.broadcast_to(s_mean[None, :], (n_dst, n_comp)).copy()

    if bounds_override is not None:
        s_min = np.minimum(s_local_min, bounds_override[0])
        s_max = np.maximum(s_local_max, bounds_override[1])
    else:
        s_min = s_local_min
        s_max = s_local_max

    S_poly: np.ndarray | None = None
    for p_cand in range(int(p_max), 0, -1):
        if src_is_affine_std_quad and src_quad_degree is not None:
            P_ref = _get_ref_quad_projector_safe(
                cell_type, p_cand, src_quad_degree
            )
            if P_ref is not None and P_ref.shape[1] == n_src:
                ref_el = get_reference_element(cell_type, p_cand)
                phi_dst, _ = ref_el.tabulate(xi_dst)
                S_poly = phi_dst @ (P_ref @ S_src)
                break

        ref_el = get_reference_element(cell_type, p_cand)
        if n_src < ref_el.n_nodes:
            continue
        phi_src, _ = ref_el.tabulate(xi_src)
        G = phi_src.T @ (w_norm[:, None] * phi_src)
        svals = np.linalg.svd(G, compute_uv=False)
        if svals.size > 0 and svals[0] > 0.0 and (svals[-1] / svals[0]) >= 1e-10:
            G_pinv = np.linalg.pinv(G, rcond=1e-12)
            S_hat = G_pinv @ (phi_src.T @ (w_norm[:, None] * S_src))
            phi_dst, _ = ref_el.tabulate(xi_dst)
            S_poly = phi_dst @ S_hat
            break

    if S_poly is None:
        S_poly = np.broadcast_to(s_mean[None, :], (n_dst, n_comp)).copy()

    if not bound_preserving:
        return S_poly

    delta_s = S_poly - s_mean[None, :]
    tol_hi = 1e-15 * (np.abs(s_max) + 1.0)[None, :]
    tol_lo = 1e-15 * (np.abs(s_min) + 1.0)[None, :]
    hi_mask = delta_s > tol_hi
    lo_mask = delta_s < -tol_lo
    safe_pos = np.where(hi_mask, delta_s, 1.0)
    safe_neg = np.where(lo_mask, delta_s, -1.0)

    theta_q = np.ones_like(delta_s)
    theta_q = np.where(
        hi_mask,
        np.minimum(
            1.0, np.maximum(s_max[None, :] - s_mean[None, :], 0.0) / safe_pos
        ),
        theta_q,
    )
    theta_q = np.where(
        lo_mask,
        np.minimum(
            1.0, np.minimum(s_min[None, :] - s_mean[None, :], 0.0) / safe_neg
        ),
        theta_q,
    )
    theta = np.min(theta_q, axis=0)
    return np.clip(
        s_mean[None, :] + theta[None, :] * delta_s,
        s_min[None, :],
        s_max[None, :],
    )


@dataclass(frozen=True)
class _CellPatchBounds:
    """Barth-Jespersen 1-ring neighborhood min/max bounds for a source cell."""

    all_bounds: tuple[np.ndarray, np.ndarray] | None
    neg_bounds: tuple[np.ndarray, np.ndarray] | None
    pos_bounds: tuple[np.ndarray, np.ndarray] | None


def _build_source_patch_bounds(
    packets: dict[int, SourceCellStatePacket],
) -> dict[int, _CellPatchBounds]:
    """Compute 1-ring vertex/edge-touching neighborhood bounds per source cell from ``packets``."""
    if not packets:
        return {}
    g_ids = sorted(packets.keys())
    n_cells = len(g_ids)
    first_pkt = packets[g_ids[0]]
    n_comp = int(first_pkt.flat_state.shape[1])
    if n_comp == 0:
        return {}

    bmins = np.empty((n_cells, first_pkt.cell_coords.shape[1]), dtype=np.float64)
    bmaxs = np.empty_like(bmins)
    cents = np.empty_like(bmins)
    radii = np.empty((n_cells,), dtype=np.float64)

    cell_all_mm: list[tuple[np.ndarray, np.ndarray] | None] = [None] * n_cells
    cell_neg_mm: list[tuple[np.ndarray, np.ndarray] | None] = [None] * n_cells
    cell_pos_mm: list[tuple[np.ndarray, np.ndarray] | None] = [None] * n_cells

    for idx, g_id in enumerate(g_ids):
        pkt = packets[g_id]
        coords = pkt.cell_coords
        bmn = np.min(coords, axis=0)
        bmx = np.max(coords, axis=0)
        bmins[idx] = bmn
        bmaxs[idx] = bmx
        cents[idx] = 0.5 * (bmn + bmx)
        radii[idx] = max(0.5 * float(np.linalg.norm(bmx - bmn)), 1e-14)

        vm = pkt.valid_mask
        if np.any(vm):
            s_v = pkt.flat_state[vm]
            cell_all_mm[idx] = (np.min(s_v, axis=0), np.max(s_v, axis=0))
            if pkt.side_sign is not None:
                sgn_v = pkt.side_sign[vm]
                neg_m = sgn_v < 0.0
                pos_m = ~neg_m
                if np.any(neg_m):
                    s_vn = s_v[neg_m]
                    cell_neg_mm[idx] = (np.min(s_vn, axis=0), np.max(s_vn, axis=0))
                if np.any(pos_m):
                    s_vp = s_v[pos_m]
                    cell_pos_mm[idx] = (np.min(s_vp, axis=0), np.max(s_vp, axis=0))

    tree = cKDTree(cents)
    max_rad = float(np.max(radii))
    out: dict[int, _CellPatchBounds] = {}

    for idx, g_id in enumerate(g_ids):
        tol_i = 1e-8 * radii[idx]
        cand_list = tree.query_ball_point(cents[idx], r=radii[idx] + max_rad + tol_i)
        bmn_i = bmins[idx] - tol_i
        bmx_i = bmaxs[idx] + tol_i

        all_mins: list[np.ndarray] = []
        all_maxs: list[np.ndarray] = []
        neg_mins: list[np.ndarray] = []
        neg_maxs: list[np.ndarray] = []
        pos_mins: list[np.ndarray] = []
        pos_maxs: list[np.ndarray] = []

        for nb_idx in cand_list:
            if np.any(bmn_i > bmaxs[nb_idx]) or np.any(bmins[nb_idx] > bmx_i):
                continue
            mm_a = cell_all_mm[nb_idx]
            if mm_a is not None:
                all_mins.append(mm_a[0])
                all_maxs.append(mm_a[1])
            mm_n = cell_neg_mm[nb_idx]
            if mm_n is not None:
                neg_mins.append(mm_n[0])
                neg_maxs.append(mm_n[1])
            mm_p = cell_pos_mm[nb_idx]
            if mm_p is not None:
                pos_mins.append(mm_p[0])
                pos_maxs.append(mm_p[1])

        out[g_id] = _CellPatchBounds(
            all_bounds=(
                (np.min(all_mins, axis=0), np.max(all_maxs, axis=0))
                if all_mins
                else None
            ),
            neg_bounds=(
                (np.min(neg_mins, axis=0), np.max(neg_maxs, axis=0))
                if neg_mins
                else None
            ),
            pos_bounds=(
                (np.min(pos_mins, axis=0), np.max(pos_maxs, axis=0))
                if pos_mins
                else None
            ),
        )
    return out


def _project_active_with_optional_side_split(
    cell_type: CellType,
    p_max: int,
    xi_src: np.ndarray,
    w_src: np.ndarray,
    S_src: np.ndarray,
    side_src: np.ndarray | None,
    xi_dst: np.ndarray,
    side_dst: np.ndarray | None,
    *,
    use_side_split: bool,
    bound_preserving: bool,
    patch_bounds: _CellPatchBounds | None = None,
    src_quad_degree: int | None = None,
    src_is_affine_std_quad: bool = False,
) -> np.ndarray:
    """Project active source cloud onto active target points, respecting interface sides."""
    n_dst = int(xi_dst.shape[0])
    n_comp = int(S_src.shape[1])
    if n_dst == 0 or n_comp == 0 or xi_src.shape[0] == 0:
        return np.zeros((n_dst, n_comp), dtype=np.float64)

    if not use_side_split or side_src is None or side_dst is None:
        return _project_points_ref_space(
            cell_type,
            p_max,
            xi_src,
            w_src,
            S_src,
            xi_dst,
            bound_preserving=bound_preserving,
            bounds_override=(
                None if patch_bounds is None else patch_bounds.all_bounds
            ),
            src_quad_degree=src_quad_degree,
            src_is_affine_std_quad=src_is_affine_std_quad,
        )

    out = np.empty((n_dst, n_comp), dtype=np.float64)
    dst_neg = side_dst < 0.0
    dst_pos = ~dst_neg
    src_neg = side_src < 0.0
    src_pos = ~src_neg

    if np.any(dst_neg):
        if np.any(src_neg):
            out[dst_neg] = _project_points_ref_space(
                cell_type,
                p_max,
                xi_src[src_neg],
                w_src[src_neg],
                S_src[src_neg],
                xi_dst[dst_neg],
                bound_preserving=bound_preserving,
                bounds_override=(
                    None if patch_bounds is None else patch_bounds.neg_bounds
                ),
            )
        else:
            out[dst_neg] = _project_points_ref_space(
                cell_type,
                p_max,
                xi_src,
                w_src,
                S_src,
                xi_dst[dst_neg],
                bound_preserving=bound_preserving,
                bounds_override=(
                    None if patch_bounds is None else patch_bounds.all_bounds
                ),
            )

    if np.any(dst_pos):
        if np.any(src_pos):
            out[dst_pos] = _project_points_ref_space(
                cell_type,
                p_max,
                xi_src[src_pos],
                w_src[src_pos],
                S_src[src_pos],
                xi_dst[dst_pos],
                bound_preserving=bound_preserving,
                bounds_override=(
                    None if patch_bounds is None else patch_bounds.pos_bounds
                ),
            )
        else:
            out[dst_pos] = _project_points_ref_space(
                cell_type,
                p_max,
                xi_src,
                w_src,
                S_src,
                xi_dst[dst_pos],
                bound_preserving=bound_preserving,
                bounds_override=(
                    None if patch_bounds is None else patch_bounds.all_bounds
                ),
            )
    return out


def _reconstruct_single_pair(
    pkt_old: SourceCellStatePacket,
    dst: TargetCellDescriptor,
    *,
    p_rec: int,
    active_side: Literal["neg", "pos"] | None,
    bound_preserving: bool,
    allow_exact_copy: bool,
    patch_bounds: _CellPatchBounds | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(dst_write_mask, S_dst_active)`` for a 1-to-1 ``old_cell -> new_cell`` pair."""
    dst_mask = dst.valid_mask.copy()
    if active_side == "neg" and dst.side_sign is not None:
        dst_mask = dst_mask & (dst.side_sign < 0.0)
    elif active_side == "pos" and dst.side_sign is not None:
        dst_mask = dst_mask & (dst.side_sign >= 0.0)

    n_dst_act = int(np.count_nonzero(dst_mask))
    n_comp = int(pkt_old.flat_state.shape[1])
    if n_dst_act == 0 or n_comp == 0:
        return dst_mask, np.zeros((0, n_comp), dtype=np.float64)

    src_mask = pkt_old.valid_mask
    n_src_act = int(np.count_nonzero(src_mask))
    if n_src_act == 0:
        # Zero active source points on this material side -> preserve init_state baseline!
        empty_m = np.zeros_like(dst_mask)
        return empty_m, np.zeros((0, n_comp), dtype=np.float64)

    n_cv = pkt_old.cell_type.n_vertices
    h_cell = _cell_diameter(pkt_old.cell_coords, n_cv)

    # Exact zero-diffusion copy when active quadrature coordinates & side status match.
    if allow_exact_copy and n_src_act == n_dst_act:
        same_cut = pkt_old.is_cut == dst.is_cut
        sides_ok = True
        if (pkt_old.is_cut and dst.is_cut) or active_side is not None:
            if pkt_old.side_sign is not None and dst.side_sign is not None:
                sides_ok = bool(
                    np.array_equal(
                        pkt_old.side_sign[src_mask] < 0.0,
                        dst.side_sign[dst_mask] < 0.0,
                    )
                )
        if same_cut and sides_ok:
            dx_max = float(
                np.max(np.abs(pkt_old.x_q[src_mask] - dst.x_q[dst_mask]))
            )
            if dx_max <= 1e-12 * h_cell:
                return dst_mask, pkt_old.flat_state[src_mask].copy()

    # Map dst active points into pkt_old reference coordinates.
    same_corners = (
        pkt_old.cell_type == dst.cell_type
        and float(
            np.max(np.abs(pkt_old.cell_coords[:n_cv] - dst.cell_coords[:n_cv]))
        )
        <= 1e-11 * h_cell
    )
    if same_corners:
        xi_dst_act = dst.xi_q[dst_mask]
    else:
        xi_dst_act = _invert_cell_xi(
            pkt_old.cell_type,
            pkt_old.degree,
            pkt_old.cell_coords,
            dst.x_q[dst_mask],
        )

    use_side_split = (
        active_side is None
        and pkt_old.is_cut
        and dst.is_cut
        and pkt_old.side_sign is not None
        and dst.side_sign is not None
    )
    S_act = _project_active_with_optional_side_split(
        pkt_old.cell_type,
        p_rec,
        pkt_old.xi_q[src_mask],
        pkt_old.JxW[src_mask],
        pkt_old.flat_state[src_mask],
        None if pkt_old.side_sign is None else pkt_old.side_sign[src_mask],
        xi_dst_act,
        None if dst.side_sign is None else dst.side_sign[dst_mask],
        use_side_split=use_side_split,
        bound_preserving=bound_preserving,
        patch_bounds=patch_bounds,
        src_quad_degree=pkt_old.quad_degree,
        src_is_affine_std_quad=(pkt_old.is_affine_std_quad and np.all(src_mask)),
    )
    return dst_mask, S_act


def _slice_params_for_batch(
    sub_physics: PhysicsModel,
    params: Any,
    n_space_elements: int,
    batch_mesh_cells: np.ndarray,
    n_quad: int,
) -> Any:
    """Slice ``(E_total, ...)`` parameter leaves down to ``batch_mesh_cells`` when needed."""
    if params is None or int(batch_mesh_cells.shape[0]) == int(n_space_elements):
        return params
    if hasattr(sub_physics, "_resolve_base_params_and_spatial_flags"):
        return params
    axes = sub_physics.param_element_axes(params, int(n_space_elements), int(n_quad))
    has_elem = any(
        ax == 0
        for ax in jax.tree_util.tree_leaves(axes, is_leaf=lambda x: x is None)
    )
    if not has_elem:
        return params
    with jax.ensure_compile_time_eval():
        idx_j = jnp.asarray(batch_mesh_cells, dtype=jnp.int32)
    return jax.tree_util.tree_map(
        lambda lf, ax: jnp.asarray(lf)[idx_j] if ax == 0 else lf,
        params,
        axes,
        is_leaf=lambda x: x is None,
    )


def _sanitize_batch_constitutive_state(
    sub_physics: PhysicsModel,
    st_b: Any,
    params_b: Any,
    batch: Any,
    init_st_b: Any,
) -> Any:
    """Sanitize projected batch state and restore exact ``init_state`` on invalid cut slots."""
    if st_b is None or not sub_physics.is_stateful:
        return None

    p_eff = params_b
    if (
        type(sub_physics).sanitize_projected_state
        is PhysicsModel.sanitize_projected_state
        and hasattr(sub_physics, "base_physics")
        and hasattr(sub_physics, "_resolve_base_params_and_spatial_flags")
        and batch.n_elements > 0
    ):
        p_eff, _, _ = sub_physics._resolve_base_params_and_spatial_flags(
            batch.geometry.x_q, params_b
        )

    st_san = _sanitize_sub_physics_state(sub_physics, st_b, p_eff)

    if (
        getattr(batch, "is_cut", False)
        and getattr(batch, "cut_quadrature", None) is not None
        and batch.n_elements > 0
    ):
        cq = batch.cut_quadrature
        valid_j = jnp.asarray(cq.valid_mask, dtype=jnp.bool_) & (
            jnp.asarray(batch.geometry.JxW) > 0.0
        )

        def _mask_leaf(s_cur: jax.Array, s_0: jax.Array) -> jax.Array:
            extra = s_cur.ndim - 2
            m_b = jnp.reshape(valid_j, valid_j.shape + (1,) * extra)
            return jnp.where(m_b, s_cur, s_0)

        st_san = jax.tree_util.tree_map(_mask_leaf, st_san, init_st_b)

    return st_san


def _build_geometric_fallback_plan(
    packets: dict[int, SourceCellStatePacket],
    target_descs: dict[int, TargetCellDescriptor],
) -> tuple[
    dict[int, int],
    dict[int, tuple[int, ...]],
    dict[int, tuple[int, ...]],
]:
    """Spatial fallback mapping when ``delta is None`` across distinct meshes."""
    if not packets or not target_descs:
        return {}, {}, {}

    old_ids = sorted(packets.keys())
    old_cents = np.array(
        [
            np.mean(packets[g].cell_coords[: packets[g].cell_type.n_vertices], axis=0)
            for g in old_ids
        ],
        dtype=np.float64,
    )
    old_radii = np.array(
        [
            0.5
            * _cell_diameter(
                packets[g].cell_coords, packets[g].cell_type.n_vertices
            )
            for g in old_ids
        ],
        dtype=np.float64,
    )
    tree_old = cKDTree(old_cents)

    new_ids = sorted(target_descs.keys())
    new_cents = np.array(
        [
            np.mean(
                target_descs[g].cell_coords[
                    : target_descs[g].cell_type.n_vertices
                ],
                axis=0,
            )
            for g in new_ids
        ],
        dtype=np.float64,
    )
    new_radii = np.array(
        [
            0.5
            * _cell_diameter(
                target_descs[g].cell_coords,
                target_descs[g].cell_type.n_vertices,
            )
            for g in new_ids
        ],
        dtype=np.float64,
    )

    same_or_p: dict[int, int] = {}
    parent_to_children_lists: dict[int, list[int]] = {}
    coarsened_lists: dict[int, list[int]] = {}

    # Match each target cell to nearest old cell; decide 1-1, refined, or coarsened by scale.
    dists, nn_idx = tree_old.query(new_cents)
    tree_new = cKDTree(new_cents)

    assigned_new: set[int] = set()
    for ni, g_new in enumerate(new_ids):
        oi = int(nn_idx[ni])
        g_old = old_ids[oi]
        r_new = new_radii[ni]
        r_old = old_radii[oi]
        if float(dists[ni]) <= 1e-10 * max(r_old, 1.0) and abs(r_new - r_old) <= 0.15 * max(r_old, 1e-14):
            same_or_p[g_old] = g_new
            assigned_new.add(g_new)
        elif r_new < 0.85 * r_old:
            parent_to_children_lists.setdefault(g_old, []).append(g_new)
            assigned_new.add(g_new)

    for ni, g_new in enumerate(new_ids):
        if g_new in assigned_new:
            continue
        r_new = new_radii[ni]
        cand_ois = tree_old.query_ball_point(new_cents[ni], r=1.05 * r_new)
        child_olds = [
            old_ids[i]
            for i in cand_ois
            if old_radii[i] < 0.85 * r_new
        ]
        if child_olds:
            coarsened_lists[g_new] = sorted(child_olds)
        else:
            oi = int(nn_idx[ni])
            parent_to_children_lists.setdefault(old_ids[oi], []).append(g_new)

    del tree_new
    refined_map = {k: tuple(v) for k, v in parent_to_children_lists.items()}
    coarsened_map = {k: tuple(v) for k, v in coarsened_lists.items()}
    return same_or_p, refined_map, coarsened_map


def reconstruct_constitutive_batches_from_packets(
    packets: dict[int, SourceCellStatePacket],
    new_space: FunctionSpace | XFEMSpace,
    sub_physics: PhysicsModel,
    *,
    delta: AdaptationResult | None = None,
    params: Any = None,
    bound_preserving: bool = True,
    global_cell_ids_new: np.ndarray | None = None,
    cell_filter_tag: int | None = None,
    side_level_set: Any = None,
    active_side: Literal["neg", "pos"] | None = None,
    all_target_descriptors: dict[int, TargetCellDescriptor] | None = None,
) -> dict[int, Any]:
    """Reconstruct sanitized per-batch states ``{b_idx: st_b}`` on ``new_space`` from source packets.

    Shared numerical kernel used by single-process :func:`transfer_state`,
    :func:`transfer_xfem_state`, and distributed ``transfer_distributed_state``.
    """
    spec = _StatePyTreeSpec.from_physics(sub_physics)
    local_descs = extract_target_cell_descriptors(
        new_space,
        global_cell_ids=global_cell_ids_new,
        cell_filter_tag=cell_filter_tag,
        side_level_set=side_level_set,
    )
    global_descs = (
        local_descs
        if all_target_descriptors is None
        else {**all_target_descriptors, **local_descs}
    )

    tags_new = (
        np.asarray(new_space.mesh.cell_tags, dtype=np.int32)
        if cell_filter_tag is not None
        else None
    )
    g_map_new = (
        None
        if global_cell_ids_new is None
        else np.asarray(global_cell_ids_new, dtype=np.int64)
    )

    # Allocate baseline init_state arrays per batch and build g_new -> (b_idx, pos_in_batch).
    batch_init_st: dict[int, Any] = {}
    batch_S_np: dict[int, np.ndarray] = {}
    batch_sel_mesh_cells: dict[int, np.ndarray] = {}
    g_new_to_slot: dict[int, tuple[int, int]] = {}

    for b_idx, batch in enumerate(new_space.batches):
        loc_mesh_cells = _batch_local_mesh_cells(batch)
        if cell_filter_tag is not None:
            if batch.n_elements == 0:
                sel = np.empty((0,), dtype=np.int64)
            else:
                assert tags_new is not None
                sel = np.flatnonzero(tags_new[loc_mesh_cells] == int(cell_filter_tag))
        else:
            sel = np.arange(batch.n_elements, dtype=np.int64)

        n_sel = int(sel.shape[0])
        n_q = int(batch.n_quad_points)
        sel_mesh = loc_mesh_cells[sel] if n_sel > 0 else np.empty((0,), dtype=np.int64)
        batch_sel_mesh_cells[b_idx] = sel_mesh

        init_b = sub_physics.init_state(n_sel, n_q)
        batch_init_st[b_idx] = init_b
        batch_S_np[b_idx] = _pack_batch_state_np(
            init_b, n_sel, n_q, sub_physics, spec
        )

        g_cells_sel = sel_mesh if g_map_new is None else g_map_new[sel_mesh]
        for pos_i, g_raw in enumerate(g_cells_sel.tolist()):
            g_new_to_slot[int(g_raw)] = (b_idx, pos_i)

    if spec.total_components == 0 or not g_new_to_slot:
        out_empty: dict[int, Any] = {}
        for b_idx, batch in enumerate(new_space.batches):
            st_b = _unpack_batch_state_jax(batch_S_np[b_idx], spec)
            p_b = _slice_params_for_batch(
                sub_physics,
                params,
                new_space.n_elements,
                batch_sel_mesh_cells[b_idx],
                batch.n_quad_points,
            )
            out_empty[b_idx] = _sanitize_batch_constitutive_state(
                sub_physics, st_b, p_b, batch, batch_init_st[b_idx]
            )
        return out_empty

    def _write_target_cell(
        g_new: int, write_mask: np.ndarray, S_vals: np.ndarray
    ) -> None:
        slot = g_new_to_slot.get(g_new)
        if slot is None or S_vals.shape[0] == 0:
            return
        bi, pos_i = slot
        batch_S_np[bi][pos_i, write_mask] = S_vals

    # Resolve transfer plan across the 4 adaptation regimes (or same-mesh XFEM when delta is None).
    if delta is not None:
        unchanged_pairs = list(delta.unchanged_map)
        p_changed_items = list(delta.p_changed_map.items())
        refined_items = list(delta.refined_parent_to_children.items())
        coarsened_items = list(delta.coarsened_children_to_parent.items())
    else:
        # Same-mesh XFEM / p-elevation when every local g_new exists in packets at matching location.
        direct_ok = True
        for g_new, dst_d in local_descs.items():
            pkt_o = packets.get(g_new)
            if pkt_o is None:
                direct_ok = False
                break
            n_c_o = pkt_o.cell_type.n_vertices
            n_c_n = dst_d.cell_type.n_vertices
            c_o = np.mean(pkt_o.cell_coords[:n_c_o], axis=0)
            c_n = np.mean(dst_d.cell_coords[:n_c_n], axis=0)
            h_o = _cell_diameter(pkt_o.cell_coords, n_c_o)
            if float(np.linalg.norm(c_o - c_n)) > 1e-8 * h_o:
                direct_ok = False
                break

        if direct_ok:
            unchanged_pairs = []
            p_changed_items = []
            for g_new, dst_d in local_descs.items():
                pkt_o = packets[g_new]
                if pkt_o.degree == dst_d.degree:
                    unchanged_pairs.append((g_new, g_new))
                else:
                    p_changed_items.append((g_new, g_new))
            refined_items = []
            coarsened_items = []
        else:
            same_p, ref_m, coar_m = _build_geometric_fallback_plan(
                packets, global_descs
            )
            unchanged_pairs = [
                (go, gn)
                for go, gn in same_p.items()
                if packets[go].degree == global_descs[gn].degree
            ]
            p_changed_items = [
                (go, gn)
                for go, gn in same_p.items()
                if packets[go].degree != global_descs[gn].degree
            ]
            refined_items = list(ref_m.items())
            coarsened_items = list(coar_m.items())

    patch_bounds_map: dict[int, _CellPatchBounds] | None = None

    def _get_patch_bounds(g_src: int) -> _CellPatchBounds | None:
        nonlocal patch_bounds_map
        if not bound_preserving:
            return None
        if patch_bounds_map is None:
            patch_bounds_map = _build_source_patch_bounds(packets)
        return patch_bounds_map.get(g_src)

    # 1. Unchanged cells (exact copy when geometry/quadrature/cut match; reference projection if cut changed).
    for old_g_raw, new_g_raw in unchanged_pairs:
        old_g, new_g = int(old_g_raw), int(new_g_raw)
        if new_g not in g_new_to_slot:
            continue
        pkt_o = packets.get(old_g)
        dst_d = local_descs.get(new_g)
        if pkt_o is None or dst_d is None:
            continue
        need_pb = bound_preserving and (
            pkt_o.is_cut != dst_d.is_cut
            or pkt_o.flat_state.shape[0] != dst_d.x_q.shape[0]
        )
        w_mask, S_act = _reconstruct_single_pair(
            pkt_o,
            dst_d,
            p_rec=min(pkt_o.degree, dst_d.degree),
            active_side=active_side,
            bound_preserving=bound_preserving,
            allow_exact_copy=True,
            patch_bounds=(_get_patch_bounds(old_g) if need_pb else None),
        )
        _write_target_cell(new_g, w_mask, S_act)

    # 2. Pure p-changed cells (old_cell -> new_cell with p_rec = min(p_old, p_new)).
    for old_g_raw, new_g_raw in p_changed_items:
        old_g, new_g = int(old_g_raw), int(new_g_raw)
        if new_g not in g_new_to_slot:
            continue
        pkt_o = packets.get(old_g)
        dst_d = local_descs.get(new_g)
        if pkt_o is None or dst_d is None:
            continue
        w_mask, S_act = _reconstruct_single_pair(
            pkt_o,
            dst_d,
            p_rec=min(pkt_o.degree, dst_d.degree),
            active_side=active_side,
            bound_preserving=bound_preserving,
            allow_exact_copy=False,
            patch_bounds=_get_patch_bounds(old_g),
        )
        _write_target_cell(new_g, w_mask, S_act)

    # 3. h-refined parent -> children (simultaneous reconstruction + bound limiter over all children).
    for old_parent_raw, child_tuple in refined_items:
        old_p = int(old_parent_raw)
        if not any(int(c) in g_new_to_slot for c in child_tuple):
            continue
        pkt_p = packets.get(old_p)
        if pkt_p is None:
            continue
        src_mask = pkt_p.valid_mask
        if not np.any(src_mask):
            continue

        child_descs: list[TargetCellDescriptor] = []
        child_masks: list[np.ndarray] = []
        child_counts: list[int] = []
        xi_children_parts: list[np.ndarray] = []
        side_children_parts: list[np.ndarray] = []
        all_have_sides = True

        for c_raw in child_tuple:
            c_g = int(c_raw)
            dst_c = global_descs.get(c_g)
            if dst_c is None:
                continue
            c_mask = dst_c.valid_mask.copy()
            if active_side == "neg" and dst_c.side_sign is not None:
                c_mask = c_mask & (dst_c.side_sign < 0.0)
            elif active_side == "pos" and dst_c.side_sign is not None:
                c_mask = c_mask & (dst_c.side_sign >= 0.0)

            cnt_c = int(np.count_nonzero(c_mask))
            child_descs.append(dst_c)
            child_masks.append(c_mask)
            child_counts.append(cnt_c)
            if cnt_c > 0:
                xi_in_p = _invert_cell_xi(
                    pkt_p.cell_type,
                    pkt_p.degree,
                    pkt_p.cell_coords,
                    dst_c.x_q[c_mask],
                )
                xi_children_parts.append(xi_in_p)
                if dst_c.side_sign is not None:
                    side_children_parts.append(dst_c.side_sign[c_mask])
                else:
                    all_have_sides = False

        if not xi_children_parts:
            continue

        xi_dst_all = np.vstack(xi_children_parts)
        side_dst_all = (
            np.concatenate(side_children_parts)
            if (all_have_sides and side_children_parts)
            else None
        )
        min_child_deg = min(d.degree for d in child_descs)
        p_rec_h = min(pkt_p.degree, min_child_deg)
        use_side_split = (
            active_side is None
            and pkt_p.is_cut
            and pkt_p.side_sign is not None
            and side_dst_all is not None
        )
        S_all_children = _project_active_with_optional_side_split(
            pkt_p.cell_type,
            p_rec_h,
            pkt_p.xi_q[src_mask],
            pkt_p.JxW[src_mask],
            pkt_p.flat_state[src_mask],
            None if pkt_p.side_sign is None else pkt_p.side_sign[src_mask],
            xi_dst_all,
            side_dst_all,
            use_side_split=use_side_split,
            bound_preserving=bound_preserving,
            patch_bounds=_get_patch_bounds(old_p),
            src_quad_degree=pkt_p.quad_degree,
            src_is_affine_std_quad=(pkt_p.is_affine_std_quad and np.all(src_mask)),
        )

        off = 0
        for dst_c, c_mask, cnt_c in zip(child_descs, child_masks, child_counts):
            if cnt_c > 0:
                _write_target_cell(
                    dst_c.g_cell, c_mask, S_all_children[off : off + cnt_c]
                )
                off += cnt_c

    # 4. h-coarsened sibling children -> parent (physical JxW-weighted L2 + bound limiter).
    for new_parent_raw, old_children_tuple in coarsened_items:
        new_p = int(new_parent_raw)
        if new_p not in g_new_to_slot:
            continue
        dst_p = local_descs.get(new_p)
        if dst_p is None:
            continue

        dst_mask = dst_p.valid_mask.copy()
        if active_side == "neg" and dst_p.side_sign is not None:
            dst_mask = dst_mask & (dst_p.side_sign < 0.0)
        elif active_side == "pos" and dst_p.side_sign is not None:
            dst_mask = dst_mask & (dst_p.side_sign >= 0.0)
        if not np.any(dst_mask):
            continue

        xi_src_parts: list[np.ndarray] = []
        w_src_parts: list[np.ndarray] = []
        S_src_parts: list[np.ndarray] = []
        side_src_parts: list[np.ndarray] = []
        any_child_cut = False
        all_children_have_sides = True
        min_child_qcap = dst_p.degree

        for oc_raw in old_children_tuple:
            pkt_c = packets.get(int(oc_raw))
            if pkt_c is None:
                continue
            if pkt_c.is_cut:
                any_child_cut = True
            min_child_qcap = min(min_child_qcap, max(1, 2 * pkt_c.degree))
            cm = pkt_c.valid_mask
            if not np.any(cm):
                continue
            xi_in_par = _invert_cell_xi(
                dst_p.cell_type,
                dst_p.degree,
                dst_p.cell_coords,
                pkt_c.x_q[cm],
            )
            xi_src_parts.append(xi_in_par)
            w_src_parts.append(pkt_c.JxW[cm])
            S_src_parts.append(pkt_c.flat_state[cm])
            if pkt_c.side_sign is not None:
                side_src_parts.append(pkt_c.side_sign[cm])
            else:
                all_children_have_sides = False

        if not xi_src_parts:
            continue

        xi_src_all = np.vstack(xi_src_parts)
        w_src_all = np.concatenate(w_src_parts)
        S_src_all = np.vstack(S_src_parts)
        side_src_all = (
            np.concatenate(side_src_parts)
            if (all_children_have_sides and side_src_parts)
            else None
        )
        p_rec_c = min(dst_p.degree, min_child_qcap)
        use_side_split = (
            active_side is None
            and any_child_cut
            and dst_p.is_cut
            and side_src_all is not None
            and dst_p.side_sign is not None
        )
        S_par = _project_active_with_optional_side_split(
            dst_p.cell_type,
            p_rec_c,
            xi_src_all,
            w_src_all,
            S_src_all,
            side_src_all,
            dst_p.xi_q[dst_mask],
            None if dst_p.side_sign is None else dst_p.side_sign[dst_mask],
            use_side_split=use_side_split,
            bound_preserving=bound_preserving,
        )
        _write_target_cell(new_p, dst_mask, S_par)

    # Unpack JAX PyTrees and apply constitutive invariant sanitization per batch.
    out_batches: dict[int, Any] = {}
    for b_idx, batch in enumerate(new_space.batches):
        st_b = _unpack_batch_state_jax(batch_S_np[b_idx], spec)
        p_b = _slice_params_for_batch(
            sub_physics,
            params,
            new_space.n_elements,
            batch_sel_mesh_cells[b_idx],
            batch.n_quad_points,
        )
        out_batches[b_idx] = _sanitize_batch_constitutive_state(
            sub_physics, st_b, p_b, batch, batch_init_st[b_idx]
        )
    return out_batches


def _is_bimaterial_physics(physics: PhysicsModel) -> bool:
    return hasattr(physics, "physics_neg") and hasattr(physics, "physics_pos")


def _unpack_bimaterial_batch_states(
    state_old: Any,
    old_space: FunctionSpace | XFEMSpace,
) -> tuple[Any, Any]:
    """Split ``BimaterialPhysics`` single- or multi-batch state into ``(state_neg, state_pos)``."""
    if state_old is None:
        return None, None
    n_b = len(old_space.batches)
    if old_space.is_mixed or (
        isinstance(state_old, (tuple, list)) and len(state_old) == n_b
    ):
        neg_tup = tuple(
            (None if s_b is None else s_b.get("neg")) for s_b in state_old
        )
        pos_tup = tuple(
            (None if s_b is None else s_b.get("pos")) for s_b in state_old
        )
        return neg_tup, pos_tup
    if isinstance(state_old, Mapping):
        return state_old.get("neg"), state_old.get("pos")
    raise TypeError(
        "BimaterialPhysics state must be None, {'neg': ..., 'pos': ...}, or a per-batch tuple."
    )


def reconstruct_bimaterial_batches_from_packets(
    packets_neg: dict[int, SourceCellStatePacket] | None,
    packets_pos: dict[int, SourceCellStatePacket] | None,
    new_space: FunctionSpace | XFEMSpace,
    physics: PhysicsModel,
    *,
    delta: AdaptationResult | None = None,
    params: Any = None,
    bound_preserving: bool = True,
    global_cell_ids_new: np.ndarray | None = None,
    cell_filter_tag: int | None = None,
    all_target_descriptors: dict[int, TargetCellDescriptor] | None = None,
) -> dict[int, dict[str, Any]]:
    """Reconstruct ``{b_idx: {"neg": st_neg_b, "pos": st_pos_b}}`` for ``BimaterialPhysics``."""
    p_neg, p_pos = physics._unpack_params(params)  # type: ignore[attr-defined]
    phys_neg: PhysicsModel = physics.physics_neg  # type: ignore[attr-defined]
    phys_pos: PhysicsModel = physics.physics_pos  # type: ignore[attr-defined]
    ls = physics.level_set  # type: ignore[attr-defined]

    if phys_neg.is_stateful and packets_neg is not None:
        neg_batches = reconstruct_constitutive_batches_from_packets(
            packets_neg,
            new_space,
            phys_neg,
            delta=delta,
            params=p_neg,
            bound_preserving=bound_preserving,
            global_cell_ids_new=global_cell_ids_new,
            cell_filter_tag=cell_filter_tag,
            side_level_set=ls,
            active_side="neg",
            all_target_descriptors=all_target_descriptors,
        )
    else:
        neg_batches = {b_idx: None for b_idx in range(len(new_space.batches))}

    if phys_pos.is_stateful and packets_pos is not None:
        pos_batches = reconstruct_constitutive_batches_from_packets(
            packets_pos,
            new_space,
            phys_pos,
            delta=delta,
            params=p_pos,
            bound_preserving=bound_preserving,
            global_cell_ids_new=global_cell_ids_new,
            cell_filter_tag=cell_filter_tag,
            side_level_set=ls,
            active_side="pos",
            all_target_descriptors=all_target_descriptors,
        )
    else:
        pos_batches = {b_idx: None for b_idx in range(len(new_space.batches))}

    out: dict[int, dict[str, Any]] = {}
    has_custom_bimat_sanitize = (
        type(physics).sanitize_projected_state is not PhysicsModel.sanitize_projected_state
    )
    for b_idx, batch in enumerate(new_space.batches):
        comb = {"neg": neg_batches[b_idx], "pos": pos_batches[b_idx]}
        if has_custom_bimat_sanitize:
            loc_mesh = _batch_local_mesh_cells(batch)
            pn_b = _slice_params_for_batch(
                phys_neg, p_neg, new_space.n_elements, loc_mesh, batch.n_quad_points
            )
            pp_b = _slice_params_for_batch(
                phys_pos, p_pos, new_space.n_elements, loc_mesh, batch.n_quad_points
            )
            comb = physics.sanitize_projected_state(comb, {"neg": pn_b, "pos": pp_b})
        out[b_idx] = comb
    return out


def reconstruct_region_state_from_packets(
    region_packets: Mapping[str | int, Any],
    new_space: FunctionSpace | XFEMSpace,
    physics: RegionPhysics,
    *,
    delta: AdaptationResult | None = None,
    params: Any = None,
    bound_preserving: bool = True,
    global_cell_ids_new: np.ndarray | None = None,
    all_target_descriptors_by_region: Mapping[str | int, dict[int, TargetCellDescriptor]] | None = None,
    include_empty_region_batches: bool = False,
    unwrap_single_batch_xfem_region: bool = False,
) -> dict[str | int, Any]:
    """Reconstruct ``RegionPhysics`` state across single-batch, mixed, XFEM, and distributed spaces."""
    p_map = physics._unpack_block_params(params)
    has_g_idx = any(hasattr(b, "global_cell_indices") for b in new_space.batches)
    emit_batch_dict = bool(
        new_space.is_mixed or (has_g_idx and not unwrap_single_batch_xfem_region)
    )
    tags_new = (
        np.asarray(new_space.mesh.cell_tags, dtype=np.int32)
        if new_space.n_elements > 0
        else np.empty((0,), dtype=np.int32)
    )

    out_state: dict[str | int, Any] = {}
    for rb in physics.blocks:
        if not rb.physics.is_stateful:
            out_state[rb.key] = None
            continue

        p_rb = p_map.get(rb.key)
        all_descs_rb = (
            None
            if all_target_descriptors_by_region is None
            else all_target_descriptors_by_region.get(rb.key)
        )
        pkt_entry = region_packets.get(rb.key)

        if _is_bimaterial_physics(rb.physics):
            pkts_n, pkts_p = (
                pkt_entry if isinstance(pkt_entry, tuple) else (None, None)
            )
            b_map = reconstruct_bimaterial_batches_from_packets(
                pkts_n,
                pkts_p,
                new_space,
                rb.physics,
                delta=delta,
                params=p_rb,
                bound_preserving=bound_preserving,
                global_cell_ids_new=global_cell_ids_new,
                cell_filter_tag=rb.tag,
                all_target_descriptors=all_descs_rb,
            )
        else:
            pkts_rb = {} if pkt_entry is None else pkt_entry
            b_map = reconstruct_constitutive_batches_from_packets(
                pkts_rb,
                new_space,
                rb.physics,
                delta=delta,
                params=p_rb,
                bound_preserving=bound_preserving,
                global_cell_ids_new=global_cell_ids_new,
                cell_filter_tag=rb.tag,
                all_target_descriptors=all_descs_rb,
            )

        if not emit_batch_dict:
            if len(new_space.batches) == 0:
                out_state[rb.key] = rb.physics.init_state(0, 1)
            else:
                out_state[rb.key] = b_map[0]
        else:
            if include_empty_region_batches:
                out_state[rb.key] = dict(b_map)
            else:
                filtered_b: dict[int, Any] = {}
                for b_idx, batch in enumerate(new_space.batches):
                    if batch.n_elements == 0:
                        continue
                    loc_mc = _batch_local_mesh_cells(batch)
                    if int(np.count_nonzero(tags_new[loc_mc] == rb.tag)) > 0:
                        filtered_b[b_idx] = b_map[b_idx]
                out_state[rb.key] = filtered_b

    return physics.sanitize_projected_state(out_state, params)  # type: ignore[return-value]


def transfer_state(
    state_old: Any,
    old_space: FunctionSpace | XFEMSpace,
    new_space: FunctionSpace | XFEMSpace,
    physics: PhysicsModel,
    delta: AdaptationResult | None = None,
    *,
    params: Any = None,
    bound_preserving: bool = True,
) -> Any:
    """Project quadrature-point internal state from ``old_space`` to ``new_space``.

    Supports 1D, 2D (``TRIANGLE``, ``QUAD``), and 3D (``TETRAHEDRON``, ``HEXAHEDRON``)
    across unchanged cells, $p$-refinement/$p$-coarsening, $h$-refinement, $h$-coarsening,
    and XFEM cut-quadrature / enrichment updates for homogeneous constitutive laws,
    :class:`~femx.physics.regions.RegionPhysics`,
    :class:`~femx.xfem.interface.BimaterialPhysics`, and arbitrary PyTree stateful
    models (e.g. :class:`~femx.ml.constitutive.MLConstitutiveModel`).
    """
    if state_old is None or not physics.is_stateful:
        return None

    if isinstance(physics, RegionPhysics):
        if not isinstance(state_old, Mapping):
            raise TypeError(
                f"RegionPhysics state_old must be a mapping keyed by region {physics.region_keys}, "
                f"got {type(state_old).__name__}."
            )
        reg_packets: dict[str | int, Any] = {}
        for rb in physics.blocks:
            if not rb.physics.is_stateful:
                continue
            reg_st_old = state_old.get(rb.key)
            if _is_bimaterial_physics(rb.physics):
                st_n, st_p = _unpack_bimaterial_batch_states(reg_st_old, old_space)
                ls_rb = rb.physics.level_set  # type: ignore[attr-defined]
                pkts_n = (
                    extract_source_state_packets(
                        st_n,
                        old_space,
                        rb.physics.physics_neg,  # type: ignore[attr-defined]
                        cell_filter_tag=rb.tag,
                        side_level_set=ls_rb,
                        active_side="neg",
                    )
                    if rb.physics.physics_neg.is_stateful  # type: ignore[attr-defined]
                    else None
                )
                pkts_p = (
                    extract_source_state_packets(
                        st_p,
                        old_space,
                        rb.physics.physics_pos,  # type: ignore[attr-defined]
                        cell_filter_tag=rb.tag,
                        side_level_set=ls_rb,
                        active_side="pos",
                    )
                    if rb.physics.physics_pos.is_stateful  # type: ignore[attr-defined]
                    else None
                )
                reg_packets[rb.key] = (pkts_n, pkts_p)
            else:
                reg_packets[rb.key] = extract_source_state_packets(
                    reg_st_old,
                    old_space,
                    rb.physics,
                    cell_filter_tag=rb.tag,
                )
        return reconstruct_region_state_from_packets(
            reg_packets,
            new_space,
            physics,
            delta=delta,
            params=params,
            bound_preserving=bound_preserving,
        )

    if _is_bimaterial_physics(physics):
        st_n_old, st_p_old = _unpack_bimaterial_batch_states(state_old, old_space)
        ls = physics.level_set  # type: ignore[attr-defined]
        pkts_n = (
            extract_source_state_packets(
                st_n_old,
                old_space,
                physics.physics_neg,  # type: ignore[attr-defined]
                side_level_set=ls,
                active_side="neg",
            )
            if physics.physics_neg.is_stateful  # type: ignore[attr-defined]
            else None
        )
        pkts_p = (
            extract_source_state_packets(
                st_p_old,
                old_space,
                physics.physics_pos,  # type: ignore[attr-defined]
                side_level_set=ls,
                active_side="pos",
            )
            if physics.physics_pos.is_stateful  # type: ignore[attr-defined]
            else None
        )
        b_map_bm = reconstruct_bimaterial_batches_from_packets(
            pkts_n,
            pkts_p,
            new_space,
            physics,
            delta=delta,
            params=params,
            bound_preserving=bound_preserving,
        )
        if not new_space.is_mixed:
            return b_map_bm[0]
        return tuple(b_map_bm[i] for i in range(len(new_space.batches)))

    pkts = extract_source_state_packets(state_old, old_space, physics)
    b_map = reconstruct_constitutive_batches_from_packets(
        pkts,
        new_space,
        physics,
        delta=delta,
        params=params,
        bound_preserving=bound_preserving,
    )
    if not new_space.is_mixed:
        return b_map[0]
    return tuple(b_map[i] for i in range(len(new_space.batches)))


def transfer_xfem_state(
    state_old: Any,
    old_space: FunctionSpace | XFEMSpace,
    new_space: FunctionSpace | XFEMSpace,
    physics: PhysicsModel,
    *,
    delta: AdaptationResult | None = None,
    params: Any = None,
    bound_preserving: bool = True,
) -> Any:
    """Project quadrature-point internal state across XFEM enrichment and cut-quadrature updates."""
    return transfer_state(
        state_old,
        old_space,
        new_space,
        physics,
        delta=delta,
        params=params,
        bound_preserving=bound_preserving,
    )
