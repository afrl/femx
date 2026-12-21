"""Automatic hp-refinement and non-conforming hanging node/edge/face constraints (float64).

Implements the minimum-degree rule with sub-entity degree dominance, hierarchical
bubble restriction when a coarse entity has higher polynomial degree than a fine
neighbor ($p_c > p_{\\text{eff}}$), and exact isoparametric Lagrange master-to-slave
interpolation across 2D and 3D single-shape and mixed-shape meshes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from ..mesh.mesh import (
    _CELL_EDGE_PAIRS,
    _canonical_quad_corners,
)
from ..reference.elements import (
    CellType,
    _accurate_inv,
    _eval_homogenized_jacobi_np,
    _eval_orthonormal_legendre_1d_np,
    _eval_pkd_triangle_np,
    get_reference_element,
)
from .bcs import MultiPointConstraint

if TYPE_CHECKING:
    from .space import FunctionSpace


@dataclass
class _EdgeEntity:
    corners: tuple[int, int]
    min_cell_degree: int
    reps_by_degree: dict[int, list[tuple[int, ...]]] = field(default_factory=dict)

    def add_rep(self, degree: int, nodes: tuple[int, ...], cell_degree: int) -> None:
        if cell_degree < self.min_cell_degree:
            self.min_cell_degree = cell_degree
        lst = self.reps_by_degree.setdefault(degree, [])
        if nodes not in lst:
            lst.append(nodes)


@dataclass
class _FaceEntity:
    fkey: tuple[Any, ...]
    cell_type: CellType
    corners: tuple[int, ...]
    bounding_edges: tuple[tuple[int, int], ...]
    min_cell_degree: int
    reps_by_degree: dict[int, list[tuple[int, ...]]] = field(default_factory=dict)

    def add_rep(self, degree: int, nodes: tuple[int, ...], cell_degree: int) -> None:
        if cell_degree < self.min_cell_degree:
            self.min_cell_degree = cell_degree
        lst = self.reps_by_degree.setdefault(degree, [])
        if nodes not in lst:
            lst.append(nodes)


def _orient_tri_face_to_canonical(
    fnodes: np.ndarray | tuple[int, ...], degree: int
) -> tuple[tuple[int, int, int], tuple[int, ...]]:
    """Permute a ``TRIANGLE(p)`` facet node tuple into canonical ``u0 < u1 < u2`` order."""
    p = int(degree)
    c0, c1, c2 = int(fnodes[0]), int(fnodes[1]), int(fnodes[2])
    u0, u1, u2 = sorted((c0, c1, c2))
    u = (u0, u1, u2)
    if (c0, c1, c2) == u:
        return u, tuple(int(v) for v in fnodes)

    out: list[int] = [u0, u1, u2]
    if p >= 2:
        m = p - 1
        e0 = tuple(int(v) for v in fnodes[3 : 3 + m])
        e1 = tuple(int(v) for v in fnodes[3 + m : 3 + 2 * m])
        e2 = tuple(int(v) for v in fnodes[3 + 2 * m : 3 + 3 * m])
        edge_lu = {
            (c0, c1): e0,
            (c1, c0): e0[::-1],
            (c1, c2): e1,
            (c2, c1): e1[::-1],
            (c2, c0): e2,
            (c0, c2): e2[::-1],
        }
        out.extend(edge_lu[(u0, u1)])
        out.extend(edge_lu[(u1, u2)])
        out.extend(edge_lu[(u2, u0)])

    if p >= 3:
        int_start = 3 * p
        c_tup = (c0, c1, c2)
        pos0 = c_tup.index(u0)
        pos1 = c_tup.index(u1)
        pos2 = c_tup.index(u2)
        local_map: dict[tuple[int, int, int], int] = {}
        cursor = int_start
        for j1 in range(1, p - 1):
            for j2 in range(1, p - j1):
                j0 = p - j1 - j2
                local_map[(j0, j1, j2)] = int(fnodes[cursor])
                cursor += 1
        for I1 in range(1, p - 1):
            for I2 in range(1, p - I1):
                I0 = p - I1 - I2
                I_canon = (I0, I1, I2)
                # Weight on local corner c_r is I_canon[u.index(c_r)]
                j_trip = (
                    I_canon[u.index(c0)],
                    I_canon[u.index(c1)],
                    I_canon[u.index(c2)],
                )
                _ = (pos0, pos1, pos2)
                out.append(local_map[j_trip])

    return u, tuple(out)


def _orient_quad_face_to_canonical(
    fnodes: np.ndarray | tuple[int, ...], degree: int
) -> tuple[tuple[int, int, int, int], tuple[int, ...]]:
    """Permute a ``QUAD(p)`` facet node tuple into dihedral-canonical ``(q0, q1, q2, q3)`` order."""
    p = int(degree)
    c0, c1, c2, c3 = int(fnodes[0]), int(fnodes[1]), int(fnodes[2]), int(fnodes[3])
    q = _canonical_quad_corners(c0, c1, c2, c3)
    if (c0, c1, c2, c3) == q:
        return q, tuple(int(v) for v in fnodes)

    q0, q1, q2, q3 = q
    out: list[int] = [q0, q1, q2, q3]
    if p >= 2:
        m = p - 1
        e0 = tuple(int(v) for v in fnodes[4 : 4 + m])
        e1 = tuple(int(v) for v in fnodes[4 + m : 4 + 2 * m])
        e2 = tuple(int(v) for v in fnodes[4 + 2 * m : 4 + 3 * m])
        e3 = tuple(int(v) for v in fnodes[4 + 3 * m : 4 + 4 * m])
        edge_lu = {
            (c0, c1): e0,
            (c1, c0): e0[::-1],
            (c1, c2): e1,
            (c2, c1): e1[::-1],
            (c2, c3): e2,
            (c3, c2): e2[::-1],
            (c3, c0): e3,
            (c0, c3): e3[::-1],
        }
        out.extend(edge_lu[(q0, q1)])
        out.extend(edge_lu[(q1, q2)])
        out.extend(edge_lu[(q2, q3)])
        out.extend(edge_lu[(q3, q0)])

        int_start = 4 * p
        local_int = fnodes[int_start:]
        if m == 1:
            out.append(int(local_int[0]))
        else:
            uv_map = {q0: (0, 0), q1: (1, 0), q2: (1, 1), q3: (0, 1)}
            u0, v0 = uv_map[c0]
            u1, v1 = uv_map[c1]
            u3, v3 = uv_map[c3]
            n = m - 1
            canon_grid = np.empty((m, m), dtype=np.int32)
            idx = 0
            for i in range(m):
                for j in range(m):
                    a = u0 * n + i * (u1 - u0) + j * (u3 - u0)
                    b = v0 * n + i * (v1 - v0) + j * (v3 - v0)
                    canon_grid[a, b] = int(local_int[idx])
                    idx += 1
            out.extend(int(v) for v in canon_grid.ravel())

    return q, tuple(out)


# ---------------------------------------------------------------------------
# Cached Hierarchical Bubble Restriction Matrices (Step 3: p_c > p_eff)
# ---------------------------------------------------------------------------

_MODAL_RESTRICT_CACHE: dict[
    tuple[CellType, int, int],
    tuple[tuple[int, ...], tuple[int, ...], np.ndarray],
] = {}


def _rref_eliminate_interior(
    H_int: np.ndarray,
    H_bnd: np.ndarray,
    int_local: tuple[int, ...],
    bnd_local: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], np.ndarray]:
    """Eliminate ``m`` dependent interior indices from ``H_int @ u_I + H_bnd @ u_B = 0``.

    Uses complete pivoting in ``float64`` (zero ``.linalg.solve`` calls) and returns
    ``(dep_local_indices, indep_local_indices, weights_matrix)`` such that
    ``u[dep_local] = weights_matrix @ u[indep_local]``.
    """
    m, n_i = H_int.shape
    A = H_int.astype(np.float64).copy()
    C = H_bnd.astype(np.float64).copy()
    perm_i = list(int_local)

    for r in range(m):
        sub = np.abs(A[r:, r:])
        flat_idx = int(np.argmax(sub))
        pr_off, pc_off = divmod(flat_idx, n_i - r)
        pr = r + pr_off
        pc = r + pc_off
        piv = float(A[pr, pc])
        if abs(piv) <= 1e-12:
            raise ValueError(
                f"Rank-deficient modal bubble restriction matrix (pivot={piv:.3e})."
            )
        if pr != r:
            A[[r, pr]] = A[[pr, r]]
            C[[r, pr]] = C[[pr, r]]
        if pc != r:
            A[:, [r, pc]] = A[:, [pc, r]]
            perm_i[r], perm_i[pc] = perm_i[pc], perm_i[r]

        A[r] /= piv
        C[r] /= piv
        for row in range(m):
            if row != r and abs(A[row, r]) > 0.0:
                factor = A[row, r]
                A[row] -= factor * A[r]
                C[row] -= factor * C[r]

    dep_loc = tuple(perm_i[:m])
    rem_int = tuple(perm_i[m:])
    indep_loc = rem_int + bnd_local
    if rem_int:
        W = -np.hstack([A[:, m:], C])
    else:
        W = -C
    W.setflags(write=False)
    return dep_loc, indep_loc, W


def _get_modal_restriction_rule(
    cell_type: CellType, p_c: int, p_eff: int
) -> tuple[tuple[int, ...], tuple[int, ...], np.ndarray] | None:
    """Return ``(dep_local, indep_local, W)`` restricting interior bubbles above ``p_eff``."""
    if p_c <= p_eff:
        return None

    key = (cell_type, int(p_c), int(p_eff))
    cached = _MODAL_RESTRICT_CACHE.get(key)
    if cached is not None:
        return cached

    ref = get_reference_element(cell_type, p_c)
    xi = ref.reference_nodes
    n = ref.n_nodes

    if cell_type == CellType.INTERVAL:
        # B = (0, 1), I = (2 .. p_c); kill (1 - s^2) * P_{k-2}(s) for p_eff < k <= p_c.
        bnd_loc = (0, 1)
        int_loc = tuple(range(2, p_c + 1))
        s = xi[:, 0]
        M = np.empty((n, n), dtype=np.float64)
        M[:, 0] = 0.5 * (1.0 - s)
        M[:, 1] = 0.5 * (1.0 + s)
        leg, _ = _eval_orthonormal_legendre_1d_np(s, p_c - 2)
        bub = 1.0 - s * s
        for k in range(2, p_c + 1):
            M[:, k] = bub * leg[:, k - 2]
        Minv = _accurate_inv(M)
        kill_rows = list(range(max(2, p_eff + 1), p_c + 1))
        if not kill_rows:
            return None
        H = Minv[kill_rows, :]

    elif cell_type == CellType.TRIANGLE:
        # Strict face-interior bubbles only (lambda_0*lambda_1*lambda_2*psi_{i,j} with i+j+3 > p_eff).
        if p_c <= 2:
            return None
        n_kill = (p_c - 1) * (p_c - 2) // 2 - (
            (p_eff - 1) * (p_eff - 2) // 2 if p_eff >= 3 else 0
        )
        if n_kill <= 0:
            return None
        bnd_loc = tuple(range(3 * p_c))
        int_loc = tuple(range(3 * p_c, n))
        r, s = xi[:, 0], xi[:, 1]
        l0 = 1.0 - r - s
        l1 = r
        l2 = s
        L = (l0, l1, l2)

        cols_bnd: list[np.ndarray] = [l0, l1, l2]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            P_edge, _, _ = _eval_homogenized_jacobi_np(
                L[b] - L[a], L[a] + L[b], p_c - 2, 0, 0
            )
            prod_ab = L[a] * L[b]
            for d in range(2, p_c + 1):
                cols_bnd.append(prod_ab * P_edge[:, d - 2])

        pkd_int, _ = _eval_pkd_triangle_np(xi, p_c - 3)
        bub3 = l0 * l1 * l2
        cols_keep: list[np.ndarray] = []
        cols_kill: list[np.ndarray] = []
        c_idx = 0
        for i in range(p_c - 2):
            for j in range(p_c - 2 - i):
                mode = bub3 * pkd_int[:, c_idx]
                c_idx += 1
                if i + j + 3 <= p_eff:
                    cols_keep.append(mode)
                else:
                    cols_kill.append(mode)

        M = np.column_stack(cols_bnd + cols_keep + cols_kill)
        Minv = _accurate_inv(M)
        start_kill = len(cols_bnd) + len(cols_keep)
        H = Minv[start_kill:, :]

    elif cell_type == CellType.QUAD:
        # Tensor-product bubbles (1-xi^2)(1-eta^2) L_{i-2}(xi) L_{j-2}(eta) with max(i, j) > p_eff.
        n_kill = (p_c - 1) ** 2 - (p_eff - 1) ** 2
        if n_kill <= 0:
            return None
        bnd_loc = tuple(range(4 * p_c))
        int_loc = tuple(range(4 * p_c, n))

        def _hier_1d(t_arr: np.ndarray) -> np.ndarray:
            out = np.empty((t_arr.shape[0], p_c + 1), dtype=np.float64)
            out[:, 0] = 0.5 * (1.0 - t_arr)
            out[:, 1] = 0.5 * (1.0 + t_arr)
            if p_c >= 2:
                leg_t, _ = _eval_orthonormal_legendre_1d_np(t_arr, p_c - 2)
                bt = 1.0 - t_arr * t_arr
                for k in range(2, p_c + 1):
                    out[:, k] = bt * leg_t[:, k - 2]
            return out

        hx = _hier_1d(xi[:, 0])
        hy = _hier_1d(xi[:, 1])
        cols_bnd = []
        cols_keep = []
        cols_kill = []
        for i in range(p_c + 1):
            for j in range(p_c + 1):
                mode = hx[:, i] * hy[:, j]
                if i <= 1 or j <= 1:
                    cols_bnd.append(mode)
                elif max(i, j) <= p_eff:
                    cols_keep.append(mode)
                else:
                    cols_kill.append(mode)

        M = np.column_stack(cols_bnd + cols_keep + cols_kill)
        Minv = _accurate_inv(M)
        start_kill = len(cols_bnd) + len(cols_keep)
        H = Minv[start_kill:, :]
    else:
        raise ValueError(f"Unsupported entity cell_type={cell_type} for modal restriction.")

    rule = _rref_eliminate_interior(
        H[:, list(int_loc)], H[:, list(bnd_loc)], int_loc, bnd_loc
    )
    _MODAL_RESTRICT_CACHE[key] = rule
    return rule


_QUAD_TOTAL_DEG_CACHE: dict[
    tuple[int, int], tuple[tuple[int, ...], tuple[int, ...], np.ndarray]
] = {}


def _get_quad_total_degree_restriction_rule(
    p_q: int, p_total_eff: int
) -> tuple[tuple[int, ...], tuple[int, ...], np.ndarray] | None:
    """Restrict a ``QUAD(p_q)`` face to total polynomial degree ``<= p_total_eff``
    (pivoting on interior + edge-interior nodes, never corners) for 3D mixed
    ``HEXAHEDRON + TETRAHEDRON`` split-diagonal faces with ``p >= 3`` or mixed ``p``.
    """
    key = (int(p_q), int(p_total_eff))
    cached = _QUAD_TOTAL_DEG_CACHE.get(key)
    if cached is not None:
        return cached
    ref = get_reference_element(CellType.QUAD, p_q)
    xi = ref.reference_nodes
    x, y = xi[:, 0], xi[:, 1]

    cols_keep: list[np.ndarray] = []
    cols_kill: list[np.ndarray] = []
    lx, _ = _eval_orthonormal_legendre_1d_np(x, p_q)
    ly, _ = _eval_orthonormal_legendre_1d_np(y, p_q)
    for i in range(p_q + 1):
        for j in range(p_q + 1):
            mode = lx[:, i] * ly[:, j]
            if (i <= 1 and j <= 1) or (i + j <= p_total_eff):
                cols_keep.append(mode)
            else:
                cols_kill.append(mode)
    if not cols_kill:
        return None

    M = np.column_stack(cols_keep + cols_kill)
    Minv = _accurate_inv(M)
    H = Minv[len(cols_keep) :, :]
    # Corners 0..3 stay independent; pivot on interior + edge-interior nodes 4..N-1
    # (preferring face-interior nodes first by placing them ahead of edge nodes!).
    face_int = list(range(4 * p_q, ref.n_nodes))
    edge_int = list(range(4, 4 * p_q))
    piv_candidates = tuple(face_int + edge_int)
    corners_loc = (0, 1, 2, 3)
    rule = _rref_eliminate_interior(
        H[:, list(piv_candidates)], H[:, list(corners_loc)], piv_candidates, corners_loc
    )
    _QUAD_TOTAL_DEG_CACHE[key] = rule
    return rule


# ---------------------------------------------------------------------------
# Inverse Reference Coordinate Mapping on Master Entities (1D Edge & 2D Face)
# ---------------------------------------------------------------------------


def _invert_edge_xi(
    master_coords: np.ndarray,
    master_degree: int,
    query_pts: np.ndarray,
) -> np.ndarray:
    """Invert 1D isoparametric map ``x(xi)`` on ``[-1, 1]`` for ``query_pts`` ``(M, D)``."""
    x0 = master_coords[0]
    u = master_coords[1] - x0
    u_sq = float(np.dot(u, u))
    if u_sq <= 0.0:
        return np.zeros((query_pts.shape[0], 1), dtype=np.float64)
    xi = 2.0 * ((query_pts - x0[None, :]) @ u) / u_sq - 1.0
    xi = np.clip(xi, -1.0, 1.0)
    if master_degree >= 2:
        ref = get_reference_element(CellType.INTERVAL, master_degree)
        for _ in range(4):
            phi, dphi = ref.tabulate(xi[:, None])
            x_est = phi @ master_coords  # (M, D)
            dx_dxi = dphi[:, :, 0] @ master_coords  # (M, D)
            res = x_est - query_pts
            denom = np.sum(dx_dxi * dx_dxi, axis=1)
            step = np.where(denom > 1e-30, np.sum(res * dx_dxi, axis=1) / denom, 0.0)
            xi = np.clip(xi - step, -1.0, 1.0)
            if float(np.max(np.abs(step))) <= 1e-14:
                break
    return xi[:, None]


def _invert_face_xi(
    cell_type: CellType,
    master_coords: np.ndarray,
    master_degree: int,
    query_pts: np.ndarray,
) -> np.ndarray:
    """Invert 2D surface isoparametric map ``x(xi, eta)`` in 3D via closed-form 2x2 Gauss-Newton."""
    m = query_pts.shape[0]
    if m == 0:
        return np.empty((0, 2), dtype=np.float64)

    ref = get_reference_element(cell_type, master_degree)
    if cell_type == CellType.TRIANGLE:
        x0 = master_coords[0]
        e1 = master_coords[1] - x0
        e2 = master_coords[2] - x0
        g00 = float(np.dot(e1, e1))
        g01 = float(np.dot(e1, e2))
        g11 = float(np.dot(e2, e2))
        det = g00 * g11 - g01 * g01
        d = query_pts - x0[None, :]
        rhs0 = d @ e1
        rhs1 = d @ e2
        if abs(det) > 1e-30:
            inv_det = 1.0 / det
            r = (g11 * rhs0 - g01 * rhs1) * inv_det
            s = (-g01 * rhs0 + g00 * rhs1) * inv_det
        else:
            r = np.zeros((m,), dtype=np.float64)
            s = np.zeros((m,), dtype=np.float64)
        xi = np.column_stack([r, s])
    else:
        xi = np.zeros((m, 2), dtype=np.float64)

    for _ in range(6):
        phi, dphi = ref.tabulate(xi)
        x_est = phi @ master_coords  # (M, D)
        res = x_est - query_pts  # (M, D)
        j0 = dphi[:, :, 0] @ master_coords  # (M, D)
        j1 = dphi[:, :, 1] @ master_coords  # (M, D)
        a00 = np.sum(j0 * j0, axis=1)
        a01 = np.sum(j0 * j1, axis=1)
        a11 = np.sum(j1 * j1, axis=1)
        b0 = np.sum(j0 * res, axis=1)
        b1 = np.sum(j1 * res, axis=1)
        det = a00 * a11 - a01 * a01
        safe = np.where(np.abs(det) > 1e-30, det, 1.0)
        dr = np.where(np.abs(det) > 1e-30, (a11 * b0 - a01 * b1) / safe, 0.0)
        ds = np.where(np.abs(det) > 1e-30, (-a01 * b0 + a00 * b1) / safe, 0.0)
        xi[:, 0] -= dr
        xi[:, 1] -= ds
        if cell_type == CellType.QUAD:
            xi = np.clip(xi, -1.0 - 1e-12, 1.0 + 1e-12)
        if float(np.max(np.abs(dr) + np.abs(ds))) <= 1e-14:
            break
    return xi


# ---------------------------------------------------------------------------
# Non-Conforming Parent-Child Discovery Helpers
# ---------------------------------------------------------------------------


def _discover_edge_hierarchy(
    vertices: np.ndarray,
    edge_map: dict[tuple[int, int], _EdgeEntity],
    tol: float,
) -> tuple[dict[tuple[int, int], list[tuple[int, int]]], dict[tuple[int, int], tuple[int, int]]]:
    """Discover all coarse-to-fine edge subdivisions ``(edge_descendants, edge_root)``."""
    ekeys = list(edge_map.keys())
    if len(ekeys) < 3:
        return {}, {}

    adj: dict[int, list[tuple[int, tuple[int, int]]]] = {}
    lengths: dict[tuple[int, int], float] = {}
    for ek in ekeys:
        u0, u1 = ek
        d = vertices[u1] - vertices[u0]
        lengths[ek] = float(np.linalg.norm(d))
        adj.setdefault(u0, []).append((u1, ek))
        adj.setdefault(u1, []).append((u0, ek))

    sorted_ekeys = sorted(ekeys, key=lambda k: -lengths[k])
    edge_descendants: dict[tuple[int, int], list[tuple[int, int]]] = {}
    edge_root: dict[tuple[int, int], tuple[int, int]] = {}

    for ec in sorted_ekeys:
        if ec in edge_root:
            continue
        hc = lengths[ec]
        if hc <= 0.0:
            continue
        u0, u1 = ec
        x0 = vertices[u0]
        vec = vertices[u1] - x0
        hc_sq = hc * hc
        perp_tol_sq = (tol * hc) ** 2

        # Quick exit: u0 must have at least one shorter collinear edge heading toward u1
        has_seed = False
        for nb_v, nb_ek in adj.get(u0, ()):
            if nb_ek == ec or lengths[nb_ek] >= hc * (1.0 - tol):
                continue
            dv = vertices[nb_v] - x0
            sv = float(np.dot(dv, vec)) / hc_sq
            if tol < sv < 1.0 - tol:
                perp = dv - sv * vec
                if float(np.dot(perp, perp)) <= perp_tol_sq:
                    has_seed = True
                    break
        if not has_seed:
            continue

        # Collect all shorter collinear active edges reachable along segment [u0, u1]
        visited_v: set[int] = {u0}
        queue_v: list[int] = [u0]
        sub_edges: set[tuple[int, int]] = set()
        s_of: dict[int, float] = {u0: 0.0}
        reached_u1 = False

        while queue_v:
            cur_v = queue_v.pop()
            s_cur = s_of[cur_v]
            for nb_v, nb_ek in adj.get(cur_v, ()):
                if nb_ek == ec or lengths[nb_ek] >= hc * (1.0 - tol):
                    continue
                if nb_v == u1:
                    if s_cur < 1.0 - tol:
                        sub_edges.add(nb_ek)
                        reached_u1 = True
                    continue
                dv = vertices[nb_v] - x0
                sv = float(np.dot(dv, vec)) / hc_sq
                if -tol <= sv <= 1.0 + tol:
                    perp = dv - sv * vec
                    if float(np.dot(perp, perp)) <= perp_tol_sq:
                        sub_edges.add(nb_ek)
                        if nb_v not in visited_v:
                            visited_v.add(nb_v)
                            s_of[nb_v] = sv
                            queue_v.append(nb_v)

        if reached_u1 and len(sub_edges) >= 2:
            desc_list = sorted(sub_edges)
            edge_descendants[ec] = desc_list
            for se in desc_list:
                edge_root[se] = ec

    return edge_descendants, edge_root


def _discover_face_hierarchy_3d(
    vertices: np.ndarray,
    face_map: dict[tuple[Any, ...], _FaceEntity],
    edge_map: dict[tuple[int, int], _EdgeEntity],
    edge_root: dict[tuple[int, int], tuple[int, int]],
    tol: float,
    *,
    skip_fkeys: set[tuple[Any, ...]] | None = None,
) -> tuple[
    dict[tuple[Any, ...], list[tuple[Any, ...]]],
    dict[tuple[Any, ...], tuple[Any, ...]],
    dict[tuple[Any, ...], list[tuple[int, int]]],
]:
    """Discover 3D coarse-to-fine face subdivisions and fine interior cross-edges."""
    skipped = skip_fkeys or set()
    fkeys = [fk for fk in face_map.keys() if fk not in skipped]
    if len(fkeys) < 3:
        return {}, {}, {}

    normals: dict[tuple[Any, ...], np.ndarray] = {}
    areas: dict[tuple[Any, ...], float] = {}
    diams: dict[tuple[Any, ...], float] = {}
    centroids: dict[tuple[Any, ...], np.ndarray] = {}
    vert_to_faces: dict[int, list[tuple[Any, ...]]] = {}

    for fk in fkeys:
        fe = face_map[fk]
        c_tup = fe.corners
        pts = vertices[list(c_tup)]
        for v in c_tup:
            vert_to_faces.setdefault(v, []).append(fk)
        if fe.cell_type == CellType.TRIANGLE:
            e1 = pts[1] - pts[0]
            e2 = pts[2] - pts[0]
            w = np.cross(e1, e2)
            area = 0.5 * float(np.linalg.norm(w))
            diam = float(
                max(
                    np.linalg.norm(e1),
                    np.linalg.norm(e2),
                    np.linalg.norm(pts[2] - pts[1]),
                )
            )
        else:
            e01 = pts[1] - pts[0]
            e02 = pts[2] - pts[0]
            e03 = pts[3] - pts[0]
            w1 = np.cross(e01, e02)
            w2 = np.cross(e02, e03)
            w = w1 + w2
            area = 0.5 * (float(np.linalg.norm(w1)) + float(np.linalg.norm(w2)))
            diam = float(max(np.linalg.norm(e02), np.linalg.norm(pts[3] - pts[1])))
        wn = float(np.linalg.norm(w))
        normals[fk] = w / wn if wn > 0.0 else np.zeros((3,), dtype=np.float64)
        areas[fk] = area
        diams[fk] = diam
        centroids[fk] = pts.mean(axis=0)

    sorted_fkeys = sorted(fkeys, key=lambda k: -areas[k])
    face_descendants: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
    face_root: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    face_cross_edges: dict[tuple[Any, ...], list[tuple[int, int]]] = {}

    f_tol = max(tol * 10.0, 1e-8)

    for fc in sorted_fkeys:
        if fc in face_root:
            continue
        area_c = areas[fc]
        hc = diams[fc]
        if area_c <= 0.0 or hc <= 0.0:
            continue
        fe_c = face_map[fc]
        c_corners = fe_c.corners
        n_c = normals[fc]

        seeds = [
            f
            for f in vert_to_faces.get(c_corners[0], ())
            if f != fc
            and f not in face_root
            and areas[f] < area_c * (1.0 - 1e-6)
            and abs(float(np.dot(normals[f], n_c))) >= 1.0 - 1e-5
        ]
        if not seeds:
            continue

        nc_len = len(c_corners)
        pts_c = vertices[list(c_corners)]
        x0_c = pts_c[0]
        # Ensure orientation of n_orient matches cyclic order of pts_c for half-plane tests
        cyc_cross = np.cross(pts_c[1] - pts_c[0], pts_c[2] - pts_c[0])
        n_orient = n_c if float(np.dot(cyc_cross, n_c)) >= 0.0 else -n_c
        inward_planes: list[tuple[np.ndarray, np.ndarray, float]] = []
        for m in range(nc_len):
            p_m = pts_c[m]
            e_m = pts_c[(m + 1) % nc_len] - p_m
            em_len = float(np.linalg.norm(e_m))
            inward_planes.append((p_m, np.cross(n_orient, e_m), em_len))

        def _inside_fc(fk_cand: tuple[Any, ...]) -> bool:
            cent = centroids[fk_cand]
            if abs(float(np.dot(cent - x0_c, n_orient))) > f_tol * hc:
                return False
            for p_m, in_n, em_len in inward_planes:
                if float(np.dot(cent - p_m, in_n)) <= 1e-7 * hc * em_len:
                    return False
            for vf in face_map[fk_cand].corners:
                pv = vertices[vf]
                if abs(float(np.dot(pv - x0_c, n_orient))) > f_tol * hc:
                    return False
                for p_m, in_n, em_len in inward_planes:
                    if float(np.dot(pv - p_m, in_n)) < -f_tol * hc * em_len:
                        return False
            return True

        valid_seeds = [f for f in seeds if _inside_fc(f)]
        if not valid_seeds:
            continue

        comp: list[tuple[Any, ...]] = []
        visited: set[tuple[Any, ...]] = set(valid_seeds)
        queue: list[tuple[Any, ...]] = list(valid_seeds)
        while queue:
            cur_f = queue.pop()
            comp.append(cur_f)
            for vf in face_map[cur_f].corners:
                for nb_f in vert_to_faces.get(vf, ()):
                    if (
                        nb_f == fc
                        or nb_f in visited
                        or nb_f in face_root
                        or areas[nb_f] >= area_c * (1.0 - 1e-6)
                        or abs(float(np.dot(normals[nb_f], n_c))) < 1.0 - 1e-5
                    ):
                        continue
                    visited.add(nb_f)
                    if _inside_fc(nb_f):
                        queue.append(nb_f)

        if len(comp) >= 2:
            cov_verts = {v for f in comp for v in face_map[f].corners}
            if all(cv in cov_verts for cv in c_corners):
                area_sum = sum(areas[f] for f in comp)
                if abs(area_sum - area_c) <= 1e-5 * area_c:
                    comp_sorted = sorted(comp)
                    face_descendants[fc] = comp_sorted
                    for f in comp_sorted:
                        face_root[f] = fc

                    bnd_roots = {edge_root.get(be, be) for be in fe_c.bounding_edges}
                    cross_set: set[tuple[int, int]] = set()
                    for f in comp_sorted:
                        for fe_edge in face_map[f].bounding_edges:
                            r_edge = edge_root.get(fe_edge, fe_edge)
                            if r_edge not in bnd_roots and fe_edge in edge_map:
                                cross_set.add(fe_edge)
                    face_cross_edges[fc] = sorted(cross_set)

    return face_descendants, face_root, face_cross_edges


def _discover_macro_quad_hierarchy_3d(
    vertices: np.ndarray,
    face_map: dict[tuple[Any, ...], _FaceEntity],
    edge_map: dict[tuple[int, int], _EdgeEntity],
    edge_root: dict[tuple[int, int], tuple[int, int]],
    face_descendants: dict[tuple[Any, ...], list[tuple[Any, ...]]],
    face_root: dict[tuple[Any, ...], tuple[Any, ...]],
    tol: float,
    *,
    skip_fkeys: set[tuple[Any, ...]] | None = None,
) -> list[
    tuple[
        tuple[Any, ...],
        tuple[Any, ...],
        tuple[int, int],
        tuple[int, int, int, int],
        tuple[tuple[int, int], ...],
        list[tuple[Any, ...]],
        list[tuple[int, int]],
    ]
]:
    """Discover pairs of coplanar coarse ``TRIANGLE`` faces tiled by fine sub-faces."""
    skipped = skip_fkeys or set()
    cand_tris = [
        fk
        for fk, fe in face_map.items()
        if fe.cell_type == CellType.TRIANGLE
        and fk not in skipped
        and fk not in face_root
        and fk not in face_descendants
    ]
    if len(cand_tris) < 2 or len(face_map) < 4:
        return []

    normals: dict[tuple[Any, ...], np.ndarray] = {}
    areas: dict[tuple[Any, ...], float] = {}
    centroids: dict[tuple[Any, ...], np.ndarray] = {}
    vert_to_faces: dict[int, list[tuple[Any, ...]]] = {}

    for fk, fe in face_map.items():
        if fk in skipped:
            continue
        c_tup = fe.corners
        pts = vertices[list(c_tup)]
        for v in c_tup:
            vert_to_faces.setdefault(v, []).append(fk)
        if fe.cell_type == CellType.TRIANGLE:
            w = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            area = 0.5 * float(np.linalg.norm(w))
        else:
            w1 = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            w2 = np.cross(pts[2] - pts[0], pts[3] - pts[0])
            w = w1 + w2
            area = 0.5 * (float(np.linalg.norm(w1)) + float(np.linalg.norm(w2)))
        wn = float(np.linalg.norm(w))
        normals[fk] = w / wn if wn > 0.0 else np.zeros((3,), dtype=np.float64)
        areas[fk] = area
        centroids[fk] = pts.mean(axis=0)

    edge_to_tris: dict[tuple[int, int], list[tuple[Any, ...]]] = {}
    for fk in cand_tris:
        for be in face_map[fk].bounding_edges:
            edge_to_tris.setdefault(be, []).append(fk)

    f_tol = max(tol * 10.0, 1e-8)
    candidates: list[
        tuple[
            float,
            tuple[Any, ...],
            tuple[Any, ...],
            tuple[int, int],
            tuple[int, int, int, int],
            np.ndarray,
            float,
        ]
    ] = []
    for diag_ek, t_list in edge_to_tris.items():
        if len(t_list) < 2:
            continue
        d0, d1 = diag_ek
        p_d0, p_d1 = vertices[d0], vertices[d1]
        for i in range(len(t_list)):
            ft1 = t_list[i]
            w1 = next(c for c in face_map[ft1].corners if c not in diag_ek)
            n1 = np.cross(p_d1 - p_d0, vertices[w1] - p_d0)
            n1_norm = float(np.linalg.norm(n1))
            if n1_norm <= 0.0:
                continue
            u1 = n1 / n1_norm
            for j in range(i + 1, len(t_list)):
                ft2 = t_list[j]
                w2 = next(c for c in face_map[ft2].corners if c not in diag_ek)
                if w2 == w1:
                    continue
                n2 = np.cross(vertices[w2] - p_d0, p_d1 - p_d0)
                n2_norm = float(np.linalg.norm(n2))
                if n2_norm <= 0.0:
                    continue
                u2 = n2 / n2_norm
                if float(np.dot(u1, u2)) < 1.0 - 1e-5:
                    continue
                q_corners = (d0, w1, d1, w2)
                n_orient = -u1
                pts_q = vertices[list(q_corners)]
                hq = float(
                    max(
                        np.linalg.norm(pts_q[2] - pts_q[0]),
                        np.linalg.norm(pts_q[3] - pts_q[1]),
                    )
                )
                area_m = 0.5 * (n1_norm + n2_norm)
                if hq <= 0.0 or area_m <= 0.0:
                    continue
                if abs(float(np.dot(pts_q[3] - pts_q[0], n_orient))) > f_tol * hq:
                    continue
                is_convex = True
                for m in range(4):
                    e_prev = pts_q[m] - pts_q[(m - 1) % 4]
                    e_next = pts_q[(m + 1) % 4] - pts_q[m]
                    if float(np.dot(np.cross(e_prev, e_next), n_orient)) <= 1e-6 * area_m:
                        is_convex = False
                        break
                if is_convex:
                    candidates.append(
                        (area_m, ft1, ft2, diag_ek, q_corners, n_orient, hq)
                    )

    candidates.sort(key=lambda item: -item[0])
    used_coarse: set[tuple[Any, ...]] = set()
    results: list[
        tuple[
            tuple[Any, ...],
            tuple[Any, ...],
            tuple[int, int],
            tuple[int, int, int, int],
            tuple[tuple[int, int], ...],
            list[tuple[Any, ...]],
            list[tuple[int, int]],
        ]
    ] = []

    for area_m, ft1, ft2, diag_ek, q_corners, n_orient, hq in candidates:
        if ft1 in used_coarse or ft2 in used_coarse or ft1 in face_root or ft2 in face_root:
            continue
        pts_q = vertices[list(q_corners)]
        x0_q = pts_q[0]
        inward_planes: list[tuple[np.ndarray, np.ndarray, float]] = []
        for m in range(4):
            p_m = pts_q[m]
            e_m = pts_q[(m + 1) % 4] - p_m
            em_len = float(np.linalg.norm(e_m))
            inward_planes.append((p_m, np.cross(n_orient, e_m), em_len))

        def _inside_mq(fk_cand: tuple[Any, ...]) -> bool:
            cent = centroids[fk_cand]
            if abs(float(np.dot(cent - x0_q, n_orient))) > f_tol * hq:
                return False
            for p_m, in_n, em_len in inward_planes:
                if float(np.dot(cent - p_m, in_n)) <= 1e-7 * hq * em_len:
                    return False
            for vf in face_map[fk_cand].corners:
                pv = vertices[vf]
                if abs(float(np.dot(pv - x0_q, n_orient))) > f_tol * hq:
                    return False
                for p_m, in_n, em_len in inward_planes:
                    if float(np.dot(pv - p_m, in_n)) < -f_tol * hq * em_len:
                        return False
            return True

        seeds = [
            f
            for f in vert_to_faces.get(q_corners[0], ())
            if f not in (ft1, ft2)
            and f not in face_root
            and f not in used_coarse
            and areas[f] < area_m * (1.0 - 1e-6)
            and abs(float(np.dot(normals[f], n_orient))) >= 1.0 - 1e-5
            and _inside_mq(f)
        ]
        if not seeds:
            continue

        comp: list[tuple[Any, ...]] = []
        visited: set[tuple[Any, ...]] = set(seeds)
        queue: list[tuple[Any, ...]] = list(seeds)
        while queue:
            cur_f = queue.pop()
            comp.append(cur_f)
            for vf in face_map[cur_f].corners:
                for nb_f in vert_to_faces.get(vf, ()):
                    if (
                        nb_f in (ft1, ft2)
                        or nb_f in visited
                        or nb_f in face_root
                        or nb_f in used_coarse
                        or areas[nb_f] >= area_m * (1.0 - 1e-6)
                        or abs(float(np.dot(normals[nb_f], n_orient))) < 1.0 - 1e-5
                    ):
                        continue
                    visited.add(nb_f)
                    if _inside_mq(nb_f):
                        queue.append(nb_f)

        if len(comp) >= 2:
            cov_verts = {v for f in comp for v in face_map[f].corners}
            if all(cv in cov_verts for cv in q_corners):
                area_sum = sum(areas[f] for f in comp)
                if abs(area_sum - area_m) <= 1e-5 * area_m:
                    comp_sorted = sorted(comp)
                    m_root: tuple[Any, ...] = ("macro_quad", *q_corners)
                    used_coarse.add(ft1)
                    used_coarse.add(ft2)
                    for f in comp_sorted:
                        face_root[f] = m_root
                    q0, q1, q2, q3 = q_corners
                    outer_edges: tuple[tuple[int, int], ...] = (
                        (min(q0, q1), max(q0, q1)),
                        (min(q1, q2), max(q1, q2)),
                        (min(q2, q3), max(q2, q3)),
                        (min(q3, q0), max(q3, q0)),
                    )
                    bnd_roots = {edge_root.get(be, be) for be in outer_edges}
                    bnd_roots.add(edge_root.get(diag_ek, diag_ek))
                    cross_set: set[tuple[int, int]] = set()
                    for f in comp_sorted:
                        for fe_edge in face_map[f].bounding_edges:
                            r_edge = edge_root.get(fe_edge, fe_edge)
                            if r_edge not in bnd_roots and fe_edge in edge_map:
                                cross_set.add(fe_edge)
                    results.append(
                        (
                            ft1,
                            ft2,
                            diag_ek,
                            q_corners,
                            outer_edges,
                            comp_sorted,
                            sorted(cross_set),
                        )
                    )

    return results


def _restrict_macro_quad_coarse_tris(
    vertices: np.ndarray,
    q_corners: tuple[int, int, int, int],
    ft1_master: tuple[int, ...],
    p1: int,
    ft2_master: tuple[int, ...],
    p2: int,
    p_eff: int,
    assigned_nodes: set[int],
) -> tuple[list[int], list[int], np.ndarray] | None:
    """Restrict coarse ``TRIANGLE(p1) U TRIANGLE(p2)`` master nodes on ``q_corners``
    to a single conforming polynomial of total degree ``<= p_eff`` (keeping all 4
    macro corners independent).
    """
    if p1 == 1 and p2 == 1:
        return None

    corners_list = list(q_corners)
    corners_set = set(corners_list)

    def _split_tri_nodes(
        t_master: tuple[int, ...], p_t: int
    ) -> tuple[list[int], list[int], list[int]]:
        if p_t == 1:
            return [], [], []
        c0, c1, c2 = t_master[0], t_master[1], t_master[2]
        m = p_t - 1
        e_pairs = (
            ((min(c0, c1), max(c0, c1)), t_master[3 : 3 + m]),
            ((min(c1, c2), max(c1, c2)), t_master[3 + m : 3 + 2 * m]),
            ((min(c0, c2), max(c0, c2)), t_master[3 + 2 * m : 3 + 3 * m]),
        )
        diag_ek = (min(q_corners[0], q_corners[2]), max(q_corners[0], q_corners[2]))
        outer_n: list[int] = []
        diag_n: list[int] = []
        for ek, enodes in e_pairs:
            if ek == diag_ek:
                diag_n.extend(int(v) for v in enodes)
            else:
                outer_n.extend(int(v) for v in enodes)
        f_int = [int(v) for v in t_master[3 * p_t :]]
        return outer_n, diag_n, f_int

    o1, d1_n, f1_n = _split_tri_nodes(ft1_master, p1)
    o2, d2_n, f2_n = _split_tri_nodes(ft2_master, p2)
    outer_all = list(dict.fromkeys(o1 + o2))
    outer_unassigned = [n for n in outer_all if n not in assigned_nodes]
    outer_assigned = [n for n in outer_all if n in assigned_nodes]
    diag_int = [n for n in dict.fromkeys(d1_n + d2_n) if n not in corners_set]
    face_int = list(dict.fromkeys(f1_n + f2_n))

    all_nodes = (
        corners_list + outer_unassigned + outer_assigned + diag_int + face_int
    )
    n_c = len(all_nodes)
    if n_c <= 4:
        return None

    coords = vertices[all_nodes]
    if p_eff == 1:
        # Piecewise-linear interpolation on ft1(1) U ft2(1) from the 4 macro corners
        q0, q1, q2, q3 = q_corners
        t1_c = vertices[[q0, q1, q2]]
        t2_c = vertices[[q0, q2, q3]]
        xi1 = _invert_face_xi(CellType.TRIANGLE, t1_c, 1, coords[4:])
        xi2 = _invert_face_xi(CellType.TRIANGLE, t2_c, 1, coords[4:])
        W = np.zeros((n_c - 4, 4), dtype=np.float64)
        for i in range(n_c - 4):
            r1, s1 = float(xi1[i, 0]), float(xi1[i, 1])
            if r1 >= -1e-7 and s1 >= -1e-7 and (1.0 - r1 - s1) >= -1e-7:
                W[i, 0] = 1.0 - r1 - s1
                W[i, 1] = r1
                W[i, 2] = s1
            else:
                r2, s2 = float(xi2[i, 0]), float(xi2[i, 1])
                W[i, 0] = 1.0 - r2 - s2
                W[i, 2] = r2
                W[i, 3] = s2
        return all_nodes[4:], corners_list, W

    pts_q = vertices[corners_list]
    origin = pts_q.mean(axis=0)
    v_s = pts_q[1] - pts_q[0]
    e_s = v_s / float(np.linalg.norm(v_s))
    n_p = np.cross(pts_q[1] - pts_q[0], pts_q[2] - pts_q[0])
    n_p = n_p / float(np.linalg.norm(n_p))
    e_t = np.cross(n_p, e_s)
    hq = float(
        max(
            np.linalg.norm(pts_q[2] - pts_q[0]),
            np.linalg.norm(pts_q[3] - pts_q[1]),
        )
    )
    scale = 2.0 / hq
    rel = coords - origin[None, :]
    s_coord = (rel @ e_s) * scale
    t_coord = (rel @ e_t) * scale

    ls, _ = _eval_orthonormal_legendre_1d_np(s_coord, p_eff)
    lt, _ = _eval_orthonormal_legendre_1d_np(t_coord, p_eff)
    cols = [
        ls[:, i] * lt[:, j]
        for i in range(p_eff + 1)
        for j in range(p_eff + 1 - i)
    ]
    B = np.column_stack(cols)
    r_dim = B.shape[1]
    if n_c <= r_dim:
        return None

    # Select r_dim linearly independent rows starting with the 4 macro corners 0..3
    indep_pos: list[int] = []
    dep_pos: list[int] = []
    q_basis: list[np.ndarray] = []
    for row_i in range(n_c):
        v = B[row_i].copy()
        v_norm = float(np.linalg.norm(v))
        for qb in q_basis:
            v -= float(np.dot(v, qb)) * qb
        res_norm = float(np.linalg.norm(v))
        if len(indep_pos) < r_dim and res_norm > 1e-7 * max(v_norm, 1.0):
            indep_pos.append(row_i)
            q_basis.append(v / res_norm)
        else:
            dep_pos.append(row_i)

    if not dep_pos:
        return None
    B_inv = _accurate_inv(B[indep_pos, :])
    W = B[dep_pos, :] @ B_inv
    return (
        [all_nodes[i] for i in dep_pos],
        [all_nodes[i] for i in indep_pos],
        W,
    )


# ---------------------------------------------------------------------------
# Public Entry Point: build_hp_constraints
# ---------------------------------------------------------------------------


def build_hp_constraints(
    space: FunctionSpace,
    *,
    hierarchy: Any = None,
    tol: float = 1e-10,
) -> tuple[MultiPointConstraint, ...]:
    """Construct exact :class:`MultiPointConstraint`s for mixed-$p$ and hanging interfaces.

    Supports 2D and 3D single-shape and mixed-shape meshes with:
    - Conforming mixed-$p$ edges and 3D faces,
    - Non-conforming $h$-refined hanging vertices, edges, and 3D faces (1-level & multi-level),
    - Combined $hp$-interfaces ($p_c < p_f$, $p_c = p_f$, and $p_c > p_f$) under the
      minimum rule with sub-entity degree dominance $p_{\\text{eff}}(e) \\le p_{\\min}(F)$.
    """
    _ = hierarchy
    mesh = space.mesh
    td = mesh.topological_dim
    if td <= 1 or mesh.n_cells == 0:
        return ()

    vertices = mesh.vertices
    n_comp = space.n_components
    n_dpn = space.n_dofs_per_node

    # 1. Extract all active edges (2D/3D) and active faces (3D).
    edge_map: dict[tuple[int, int], _EdgeEntity] = {}
    face_map: dict[tuple[Any, ...], _FaceEntity] = {}

    for blk in mesh.cell_blocks:
        if blk.n_cells == 0:
            continue
        ct = blk.cell_type
        deg = blk.degree
        ref = get_reference_element(ct, deg)
        epairs = _CELL_EDGE_PAIRS[ct]
        eloc = ref.edge_local_nodes
        cells = blk.cells

        for e_idx in range(blk.n_cells):
            row = cells[e_idx]
            for ep_i, (a_i, b_i) in enumerate(epairs):
                v0, v1 = int(row[a_i]), int(row[b_i])
                int_loc = eloc[ep_i]
                if v0 < v1:
                    ekey = (v0, v1)
                    enodes = (v0, v1, *(int(row[k]) for k in int_loc))
                else:
                    ekey = (v1, v0)
                    enodes = (v1, v0, *(int(row[k]) for k in reversed(int_loc)))
                ent = edge_map.get(ekey)
                if ent is None:
                    ent = _EdgeEntity(corners=ekey, min_cell_degree=deg)
                    edge_map[ekey] = ent
                ent.add_rep(deg, enodes, deg)

            if td == 3:
                fct = ct.facet_cell_type
                assert fct is not None
                for lf_nodes in ref.facet_local_nodes:
                    raw_f = [int(row[k]) for k in lf_nodes]
                    if fct == CellType.TRIANGLE:
                        canon_c, canon_nodes = _orient_tri_face_to_canonical(raw_f, deg)
                        u0, u1, u2 = canon_c
                        fkey: tuple[Any, ...] = ("tri", u0, u1, u2)
                        f_edges: tuple[tuple[int, int], ...] = (
                            (u0, u1),
                            (u1, u2),
                            (u0, u2),
                        )
                    else:
                        canon_q, canon_nodes = _orient_quad_face_to_canonical(raw_f, deg)
                        q0, q1, q2, q3 = canon_q
                        fkey = ("quad", q0, q1, q2, q3)
                        f_edges = (
                            (min(q0, q1), max(q0, q1)),
                            (min(q1, q2), max(q1, q2)),
                            (min(q2, q3), max(q2, q3)),
                            (min(q3, q0), max(q3, q0)),
                        )
                        canon_c = canon_q  # type: ignore[assignment]

                    fent = face_map.get(fkey)
                    if fent is None:
                        fent = _FaceEntity(
                            fkey=fkey,
                            cell_type=fct,
                            corners=canon_c,
                            bounding_edges=f_edges,
                            min_cell_degree=deg,
                        )
                        face_map[fkey] = fent
                    fent.add_rep(deg, canon_nodes, deg)

    edge_descendants, edge_root = _discover_edge_hierarchy(vertices, edge_map, tol)

    # Detect 3D conforming QUAD-to-2-TRIANGLE split-diagonal interfaces BEFORE 3D face hierarchy
    # so 1-quad-to-2-tri conforming interfaces are not misclassified as non-conforming h-refinement!
    quad_two_tri_splits: list[
        tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...], tuple[int, int]]
    ] = []
    split_tri_fkeys: set[tuple[Any, ...]] = set()
    stitched_skip_fkeys: set[tuple[Any, ...]] = set()
    if td == 3:
        for fk, fent in face_map.items():
            if fent.cell_type != CellType.QUAD:
                continue
            q0, q1, q2, q3 = fent.corners
            t_a1 = ("tri", *sorted((q0, q1, q2)))
            t_a2 = ("tri", *sorted((q0, q2, q3)))
            t_b1 = ("tri", *sorted((q0, q1, q3)))
            t_b2 = ("tri", *sorted((q1, q2, q3)))
            pair: tuple[tuple[Any, ...], tuple[Any, ...], tuple[int, int]] | None = None
            if t_a1 in face_map and t_a2 in face_map:
                pair = (t_a1, t_a2, (min(q0, q2), max(q0, q2)))
            elif t_b1 in face_map and t_b2 in face_map:
                pair = (t_b1, t_b2, (min(q1, q3), max(q1, q3)))
            if pair is None:
                continue
            ft1, ft2, diag_ek = pair
            stitched_skip_fkeys.update((fk, ft1, ft2))
            q_degs = set(fent.reps_by_degree.keys())
            t1_degs = set(face_map[ft1].reps_by_degree.keys())
            t2_degs = set(face_map[ft2].reps_by_degree.keys())
            all_d = q_degs | t1_degs | t2_degs
            if all_d == {1}:
                continue
            quad_two_tri_splits.append((fk, ft1, ft2, diag_ek))
            split_tri_fkeys.add(ft1)
            split_tri_fkeys.add(ft2)

    if td == 3:
        face_descendants, face_root, face_cross_edges = _discover_face_hierarchy_3d(
            vertices,
            face_map,
            edge_map,
            edge_root,
            tol,
            skip_fkeys=stitched_skip_fkeys,
        )
        macro_quad_splits = _discover_macro_quad_hierarchy_3d(
            vertices,
            face_map,
            edge_map,
            edge_root,
            face_descendants,
            face_root,
            tol,
            skip_fkeys=stitched_skip_fkeys,
        )
        for ft1_m, ft2_m, _, _, _, _, _ in macro_quad_splits:
            split_tri_fkeys.add(ft1_m)
            split_tri_fkeys.add(ft2_m)
    else:
        face_descendants, face_root, face_cross_edges = {}, {}, {}
        macro_quad_splits = []

    has_mixed_edge_reps = any(
        len(ent.reps_by_degree) > 1 or any(len(v) > 1 for v in ent.reps_by_degree.values())
        for ent in edge_map.values()
    )
    has_mixed_face_reps = any(
        len(fent.reps_by_degree) > 1 or any(len(v) > 1 for v in fent.reps_by_degree.values())
        for fent in face_map.values()
    )
    if (
        not edge_descendants
        and not face_descendants
        and not macro_quad_splits
        and not quad_two_tri_splits
        and not has_mixed_edge_reps
        and not has_mixed_face_reps
    ):
        return ()

    # 2. Compute p_eff via Minimum Rule + Sub-Entity Degree Dominance.
    face_p_eff: dict[tuple[Any, ...], int] = {}
    split_quad_p_eff: dict[tuple[Any, ...], int] = {}
    macro_quad_p_eff: list[int] = []

    if td == 3:
        for fk, fent in face_map.items():
            if fk in face_root or fk in split_tri_fkeys:
                continue
            p_m = fent.min_cell_degree
            for df in face_descendants.get(fk, ()):
                p_m = min(p_m, face_map[df].min_cell_degree)
            for ce in face_cross_edges.get(fk, ()):
                p_m = min(p_m, edge_map[ce].min_cell_degree)
            face_p_eff[fk] = p_m

        for fq, ft1, ft2, diag_ek in quad_two_tri_splits:
            p_m = min(
                face_map[fq].min_cell_degree,
                face_map[ft1].min_cell_degree,
                face_map[ft2].min_cell_degree,
            )
            if diag_ek in edge_map:
                p_m = min(p_m, edge_map[diag_ek].min_cell_degree)
            split_quad_p_eff[fq] = p_m
            face_p_eff[fq] = p_m

        for ft1_m, ft2_m, diag_ek, _, _, comp_m, cross_m in macro_quad_splits:
            p_m = min(
                face_map[ft1_m].min_cell_degree,
                face_map[ft2_m].min_cell_degree,
            )
            if diag_ek in edge_map:
                p_m = min(p_m, edge_map[diag_ek].min_cell_degree)
            for df in comp_m:
                p_m = min(p_m, face_map[df].min_cell_degree)
            for ce in cross_m:
                p_m = min(p_m, edge_map[ce].min_cell_degree)
            macro_quad_p_eff.append(p_m)

    edge_p_eff: dict[tuple[int, int], int] = {}
    for ek, ent in edge_map.items():
        if ek in edge_root:
            continue
        p_m = ent.min_cell_degree
        for de in edge_descendants.get(ek, ()):
            p_m = min(p_m, edge_map[de].min_cell_degree)
        edge_p_eff[ek] = p_m

    split_diag_min_p: dict[tuple[int, int], int] = {}
    if td == 3:
        for fk, p_f in face_p_eff.items():
            for be in face_map[fk].bounding_edges:
                r_be = edge_root.get(be, be)
                if r_be in edge_p_eff and p_f < edge_p_eff[r_be]:
                    edge_p_eff[r_be] = p_f
        for fq, _, _, diag_ek in quad_two_tri_splits:
            p_f = split_quad_p_eff[fq]
            r_diag = edge_root.get(diag_ek, diag_ek)
            if r_diag in edge_p_eff and p_f < edge_p_eff[r_diag]:
                edge_p_eff[r_diag] = p_f
            prev_p = split_diag_min_p.get(diag_ek)
            if prev_p is None or p_f < prev_p:
                split_diag_min_p[diag_ek] = p_f
        for (_, _, diag_ek, _, outer_edges, _, _), p_f in zip(
            macro_quad_splits, macro_quad_p_eff
        ):
            for be in outer_edges:
                r_be = edge_root.get(be, be)
                if r_be in edge_p_eff and p_f < edge_p_eff[r_be]:
                    edge_p_eff[r_be] = p_f
            r_diag = edge_root.get(diag_ek, diag_ek)
            if r_diag in edge_p_eff and p_f < edge_p_eff[r_diag]:
                edge_p_eff[r_diag] = p_f

    # Helper to emit nodal MPCs across all primary (& nodal PU if present) DOF slots.
    mpcs: list[MultiPointConstraint] = []
    assigned_nodes: set[int] = set()

    def _emit_node_mpc(
        dep_node: int,
        indep_nodes: Sequence[int],
        weights: Sequence[float],
        *,
        allow_shared_pivot: bool = False,
    ) -> None:
        if (not allow_shared_pivot) and dep_node in assigned_nodes:
            return
        nz_pairs = [
            (int(in_n), float(w))
            for in_n, w in zip(indep_nodes, weights)
            if abs(float(w)) > 1e-14
        ]
        # Combine any duplicate independent node IDs cleanly
        merged: dict[int, float] = {}
        for in_n, w in nz_pairs:
            merged[in_n] = merged.get(in_n, 0.0) + w
        ind_clean = tuple(k for k, v in merged.items() if abs(v) > 1e-14)
        wts_clean = tuple(merged[k] for k in ind_clean)
        if len(ind_clean) == 1 and ind_clean[0] == dep_node and abs(wts_clean[0] - 1.0) <= 1e-13:
            return
        assigned_nodes.add(dep_node)
        for slot in range(n_dpn):
            for comp in range(n_comp):
                d_dof = int(space.dof_index(dep_node, component=comp, enrichment=slot)[0])
                if slot == 0:
                    i_dofs = tuple(
                        int(space.dof_index(in_n, component=comp, enrichment=0)[0])
                        for in_n in ind_clean
                    )
                    mpcs.append(
                        MultiPointConstraint(
                            dependent_dof=d_dof,
                            independent_dofs=i_dofs,
                            weights=wts_clean,
                            offset=0.0,
                        )
                    )
                else:
                    # Vertex-shifted PU enrichment modes vanish on non-conforming/hp slave nodes
                    mpcs.append(
                        MultiPointConstraint(
                            dependent_dof=d_dof,
                            independent_dofs=(),
                            weights=(),
                            offset=0.0,
                        )
                    )

    # 3. Process all root 1D edges (Step 3 coarse bubble restriction + Step 4 slave interpolation).
    for ek in sorted(edge_p_eff.keys()):
        ent = edge_map[ek]
        p_eff = edge_p_eff[ek]
        # Select master representation on the root coarse edge: lowest active degree p_c on ent.
        p_c = min(ent.reps_by_degree.keys())
        if ek in split_diag_min_p and p_c > split_diag_min_p[ek]:
            # Diagonal cross-edge only has higher-degree reps than the split quad's p_eff;
            # Step 4 interpolates all interior nodes of diag_ek directly from q_master.
            continue
        master_nodes = ent.reps_by_degree[p_c][0]
        master_set = set(master_nodes)

        # Step 3: If p_c > p_eff, restrict excess interior bubble modes on master_nodes!
        if p_c > p_eff:
            rule = _get_modal_restriction_rule(CellType.INTERVAL, p_c, p_eff)
            if rule is not None:
                dep_loc, indep_loc, W = rule
                indep_global = [master_nodes[i] for i in indep_loc]
                for r_i, dl in enumerate(dep_loc):
                    _emit_node_mpc(master_nodes[dl], indep_global, W[r_i])

        # Collect all slave nodes on (a) higher-degree conforming reps of ek, and
        # (b) all reps of all fine descendant sub-edges of ek.
        slave_candidates: list[int] = []
        for deg_r, rep_list in sorted(ent.reps_by_degree.items()):
            start_idx = 1 if deg_r == p_c else 0
            for rep in rep_list[start_idx:]:
                for nid in rep:
                    if nid not in master_set and nid not in assigned_nodes:
                        slave_candidates.append(nid)

        for de in edge_descendants.get(ek, ()):
            dent = edge_map[de]
            for _, rep_list in sorted(dent.reps_by_degree.items()):
                for rep in rep_list:
                    for nid in rep:
                        if nid not in master_set and nid not in assigned_nodes:
                            slave_candidates.append(nid)

        if slave_candidates:
            # Deduplicate preserving order
            uniq_slaves = list(dict.fromkeys(slave_candidates))
            master_coords = vertices[list(master_nodes)]
            slave_coords = vertices[uniq_slaves]
            xi_s = _invert_edge_xi(master_coords, p_c, slave_coords)
            ref_m = get_reference_element(CellType.INTERVAL, p_c)
            phi_s, _ = ref_m.tabulate(xi_s)
            for s_i, snid in enumerate(uniq_slaves):
                _emit_node_mpc(snid, master_nodes, phi_s[s_i])

    # 4. Process 3D conforming QUAD-to-2-TRIANGLE split-diagonal interfaces (p >= 3 or mixed-p).
    split_quad_fkeys = {fq for fq, _, _, _ in quad_two_tri_splits}
    if td == 3 and quad_two_tri_splits:
        for fq, ft1, ft2, diag_ek in quad_two_tri_splits:
            qent = face_map[fq]
            p_eff = split_quad_p_eff[fq]
            p_q = min(qent.reps_by_degree.keys())
            q_master = qent.reps_by_degree[p_q][0]
            q_master_set = set(q_master)

            q_rule = _get_quad_total_degree_restriction_rule(p_q, p_eff)
            if q_rule is not None:
                dep_loc, indep_loc, W = q_rule
                indep_global = [q_master[i] for i in indep_loc]
                for r_i, dl in enumerate(dep_loc):
                    _emit_node_mpc(
                        q_master[dl],
                        indep_global,
                        W[r_i],
                        allow_shared_pivot=True,
                    )

            slave_cands: list[int] = []
            for deg_r, rep_list in sorted(qent.reps_by_degree.items()):
                s_idx = 1 if deg_r == p_q else 0
                for rep in rep_list[s_idx:]:
                    for nid in rep:
                        if nid not in q_master_set and nid not in assigned_nodes:
                            slave_cands.append(nid)
            if diag_ek in edge_map:
                for _, rep_list in sorted(edge_map[diag_ek].reps_by_degree.items()):
                    for rep in rep_list:
                        for nid in rep:
                            if nid not in q_master_set and nid not in assigned_nodes:
                                slave_cands.append(nid)
            for ft in (ft1, ft2):
                for _, rep_list in sorted(face_map[ft].reps_by_degree.items()):
                    for rep in rep_list:
                        for nid in rep:
                            if nid not in q_master_set and nid not in assigned_nodes:
                                slave_cands.append(nid)

            if slave_cands:
                uniq_slaves = list(dict.fromkeys(slave_cands))
                m_coords = vertices[list(q_master)]
                xi_s = _invert_face_xi(CellType.QUAD, m_coords, p_q, vertices[uniq_slaves])
                phi_s, _ = get_reference_element(CellType.QUAD, p_q).tabulate(xi_s)
                for s_i, snid in enumerate(uniq_slaves):
                    _emit_node_mpc(snid, q_master, phi_s[s_i])

    # 4b. Process 3D non-conforming coarse 2-TRIANGLE macro-quads tiled by fine sub-faces.
    if td == 3 and macro_quad_splits:
        for (
            ft1_m,
            ft2_m,
            diag_ek,
            q_corners,
            _,
            comp_m,
            cross_m,
        ), p_eff in zip(macro_quad_splits, macro_quad_p_eff):
            f1_ent = face_map[ft1_m]
            f2_ent = face_map[ft2_m]
            p1 = min(f1_ent.reps_by_degree.keys())
            p2 = min(f2_ent.reps_by_degree.keys())
            if p2 < p1:
                f1_ent, f2_ent = f2_ent, f1_ent
                p1, p2 = p2, p1
            ft1_master = f1_ent.reps_by_degree[p1][0]
            ft2_master = f2_ent.reps_by_degree[p2][0]
            coarse_master_set = set(ft1_master) | set(ft2_master)

            mq_rule = _restrict_macro_quad_coarse_tris(
                vertices,
                q_corners,
                ft1_master,
                p1,
                ft2_master,
                p2,
                p_eff,
                assigned_nodes,
            )
            if mq_rule is not None:
                dep_nodes_m, indep_nodes_m, W_m = mq_rule
                for r_i, d_nid in enumerate(dep_nodes_m):
                    _emit_node_mpc(
                        d_nid,
                        indep_nodes_m,
                        W_m[r_i],
                        allow_shared_pivot=True,
                    )

            slave_m: list[int] = []
            for fent_t, p_t in ((f1_ent, p1), (f2_ent, p2)):
                for deg_r, rep_list in sorted(fent_t.reps_by_degree.items()):
                    s_idx = 1 if deg_r == p_t else 0
                    for rep in rep_list[s_idx:]:
                        for nid in rep:
                            if nid not in coarse_master_set and nid not in assigned_nodes:
                                slave_m.append(nid)
            if diag_ek in edge_map:
                for _, rep_list in sorted(edge_map[diag_ek].reps_by_degree.items()):
                    for rep in rep_list:
                        for nid in rep:
                            if nid not in coarse_master_set and nid not in assigned_nodes:
                                slave_m.append(nid)
                for de in edge_descendants.get(diag_ek, ()):
                    for _, rep_list in sorted(edge_map[de].reps_by_degree.items()):
                        for rep in rep_list:
                            for nid in rep:
                                if nid not in coarse_master_set and nid not in assigned_nodes:
                                    slave_m.append(nid)
            for ce in cross_m:
                for _, rep_list in sorted(edge_map[ce].reps_by_degree.items()):
                    for rep in rep_list:
                        for nid in rep:
                            if nid not in coarse_master_set and nid not in assigned_nodes:
                                slave_m.append(nid)
            for df in comp_m:
                for _, rep_list in sorted(face_map[df].reps_by_degree.items()):
                    for rep in rep_list:
                        for nid in rep:
                            if nid not in coarse_master_set and nid not in assigned_nodes:
                                slave_m.append(nid)

            if slave_m:
                uniq_slaves_m = list(dict.fromkeys(slave_m))
                s_pts = vertices[uniq_slaves_m]
                c1_coords = vertices[list(ft1_master)]
                c2_coords = vertices[list(ft2_master)]
                xi1 = _invert_face_xi(CellType.TRIANGLE, c1_coords, p1, s_pts)
                in_t1 = (
                    (xi1[:, 0] >= -1e-7)
                    & (xi1[:, 1] >= -1e-7)
                    & ((1.0 - xi1[:, 0] - xi1[:, 1]) >= -1e-7)
                )
                idx1 = np.flatnonzero(in_t1)
                idx2 = np.flatnonzero(~in_t1)
                if idx1.size > 0:
                    phi1, _ = get_reference_element(CellType.TRIANGLE, p1).tabulate(
                        xi1[idx1]
                    )
                    for k_i, pos in enumerate(idx1):
                        _emit_node_mpc(uniq_slaves_m[int(pos)], ft1_master, phi1[k_i])
                if idx2.size > 0:
                    xi2 = _invert_face_xi(
                        CellType.TRIANGLE, c2_coords, p2, s_pts[idx2]
                    )
                    phi2, _ = get_reference_element(CellType.TRIANGLE, p2).tabulate(xi2)
                    for k_i, pos in enumerate(idx2):
                        _emit_node_mpc(uniq_slaves_m[int(pos)], ft2_master, phi2[k_i])

    # 5. Process all root 3D faces (Step 3 strictly interior face bubble restriction + Step 4 slave interpolation).
    if td == 3:
        for fk in sorted(face_p_eff.keys()):
            if fk in split_quad_fkeys:
                continue
            fent = face_map[fk]
            p_eff = face_p_eff[fk]
            p_c = min(fent.reps_by_degree.keys())
            master_nodes = fent.reps_by_degree[p_c][0]
            master_set = set(master_nodes)

            has_tri_desc = fent.cell_type == CellType.QUAD and any(
                face_map[df].cell_type == CellType.TRIANGLE
                for df in face_descendants.get(fk, ())
            )
            if has_tri_desc:
                q_rule = _get_quad_total_degree_restriction_rule(p_c, p_eff)
                if q_rule is not None:
                    dep_loc, indep_loc, W = q_rule
                    indep_global = [master_nodes[i] for i in indep_loc]
                    for r_i, dl in enumerate(dep_loc):
                        _emit_node_mpc(
                            master_nodes[dl],
                            indep_global,
                            W[r_i],
                            allow_shared_pivot=True,
                        )
            elif p_c > p_eff:
                rule = _get_modal_restriction_rule(fent.cell_type, p_c, p_eff)
                if rule is not None:
                    dep_loc, indep_loc, W = rule
                    indep_global = [master_nodes[i] for i in indep_loc]
                    for r_i, dl in enumerate(dep_loc):
                        _emit_node_mpc(master_nodes[dl], indep_global, W[r_i])

            slave_candidates = []
            for deg_r, rep_list in sorted(fent.reps_by_degree.items()):
                s_idx = 1 if deg_r == p_c else 0
                for rep in rep_list[s_idx:]:
                    for nid in rep:
                        if nid not in master_set and nid not in assigned_nodes:
                            slave_candidates.append(nid)

            for ce in face_cross_edges.get(fk, ()):
                cent = edge_map[ce]
                for _, rep_list in sorted(cent.reps_by_degree.items()):
                    for rep in rep_list:
                        for nid in rep:
                            if nid not in master_set and nid not in assigned_nodes:
                                slave_candidates.append(nid)

            for df in face_descendants.get(fk, ()):
                dfent = face_map[df]
                for _, rep_list in sorted(dfent.reps_by_degree.items()):
                    for rep in rep_list:
                        for nid in rep:
                            if nid not in master_set and nid not in assigned_nodes:
                                slave_candidates.append(nid)

            if slave_candidates:
                uniq_slaves = list(dict.fromkeys(slave_candidates))
                master_coords = vertices[list(master_nodes)]
                xi_s = _invert_face_xi(
                    fent.cell_type, master_coords, p_c, vertices[uniq_slaves]
                )
                ref_m = get_reference_element(fent.cell_type, p_c)
                phi_s, _ = ref_m.tabulate(xi_s)
                for s_i, snid in enumerate(uniq_slaves):
                    _emit_node_mpc(snid, master_nodes, phi_s[s_i])

    return tuple(mpcs)
