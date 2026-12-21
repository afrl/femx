"""Sub-cell simplicial cut quadrature and embedded interface surface quadrature in 1D, 2D, and 3D.

Supports all 5 ``femx`` reference cell topologies (``INTERVAL``, ``TRIANGLE``, ``QUAD``,
``TETRAHEDRON``, and symmetric 24-sub-tetrahedra centroid decomposition on ``HEXAHEDRON``),
with exact partition-of-volume conservation and fixed-width zero-padded GPU batching.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..fem.geometry import ElementGeometry, compute_element_geometry_from_tabulated
from ..reference.elements import CellType, ReferenceElement, _HEX_OUTWARD_FACES
from ..reference.quadrature import make_quadrature
from .levelset import CrackLevelSet, LevelSetGeometry


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class InterfaceQuadrature:
    """Padded $(d - 1)$-dimensional embedded interface quadrature on $\\Gamma \\cap K_e$.

    Attributes
    ----------
    xi_q : jax.Array of shape ``(E_cut, Q_gamma_max, P)``, float64
        Parent reference coordinates of interface quadrature points.
    x_q : jax.Array of shape ``(E_cut, Q_gamma_max, D)``, float64
        Physical coordinates on $\\Gamma \\cap K_e$.
    dsW : jax.Array of shape ``(E_cut, Q_gamma_max)``, float64
        Physical $(d - 1)$-dimensional surface measure times weight (``0.0`` on padded slots).
    normals : jax.Array of shape ``(E_cut, Q_gamma_max, D)``, float64
        Unit normal vectors pointing from $\\Omega^-$ ($\\phi < 0$) to $\\Omega^+$ ($\\phi > 0$).
    phi_ref : jax.Array of shape ``(E_cut, Q_gamma_max, N)``, float64
        Parent Lagrange shape functions at ``xi_q``.
    dphi_dx : jax.Array of shape ``(E_cut, Q_gamma_max, N, D)``, float64
        Parent Lagrange physical gradients at ``xi_q``.
    valid_mask : jax.Array of shape ``(E_cut, Q_gamma_max)``, bool
        True on active (non-padded) interface quadrature points.
    """

    xi_q: jax.Array
    x_q: jax.Array
    dsW: jax.Array
    normals: jax.Array
    phi_ref: jax.Array
    dphi_dx: jax.Array
    valid_mask: jax.Array

    def tree_flatten(self):
        return (
            self.xi_q,
            self.x_q,
            self.dsW,
            self.normals,
            self.phi_ref,
            self.dphi_dx,
            self.valid_mask,
        ), None

    @classmethod
    def tree_unflatten(cls, aux_data: Any, children):
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CutElementQuadrature:
    """Vectorized fixed-width padded sub-cell quadrature for a batch of cut elements.

    Attributes
    ----------
    geometry : ElementGeometry
        Volumetric element geometry over ``(E_cut, Q_cut_max, ...)`` with ``JxW == 0.0``
        at padded quadrature slots.
    xi_q : jax.Array of shape ``(E_cut, Q_cut_max, P)``, float64
        Reference coordinates in $\\hat{K}$.
    weights_ref : jax.Array of shape ``(E_cut, Q_cut_max)``, float64
        Reference-space weights (``0.0`` on padded slots).
    side_sign : jax.Array of shape ``(E_cut, Q_cut_max)``, float64
        Sub-domain sign ``-1.0`` ($\\Omega^-$) or ``+1.0`` ($\\Omega^+$) per quadrature point.
    valid_mask : jax.Array of shape ``(E_cut, Q_cut_max)``, bool
        True on active (non-padded) volumetric quadrature slots.
    vol_neg : jax.Array of shape ``(E_cut,)``, float64
        Integrated sub-volume $|K_e^-|$ per cut element.
    vol_pos : jax.Array of shape ``(E_cut,)``, float64
        Integrated sub-volume $|K_e^+|$ per cut element.
    interface : InterfaceQuadrature
        Embedded $(d - 1)$-dimensional interface quadrature on $\\Gamma \\cap K_e$.
    """

    geometry: ElementGeometry
    xi_q: jax.Array
    weights_ref: jax.Array
    side_sign: jax.Array
    valid_mask: jax.Array
    vol_neg: jax.Array
    vol_pos: jax.Array
    interface: InterfaceQuadrature

    @property
    def n_elements(self) -> int:
        return int(self.xi_q.shape[0])

    @property
    def n_quad_points(self) -> int:
        return int(self.xi_q.shape[1])

    def tree_flatten(self):
        return (
            self.geometry,
            self.xi_q,
            self.weights_ref,
            self.side_sign,
            self.valid_mask,
            self.vol_neg,
            self.vol_pos,
            self.interface,
        ), None

    @classmethod
    def tree_unflatten(cls, aux_data: Any, children):
        return cls(*children)


# ---------------------------------------------------------------------------
# Reference-cell simplicial templates & uniform simplex pre-refinement
# ---------------------------------------------------------------------------

_TEMPLATE_CACHE: dict[tuple[CellType, int], tuple[np.ndarray, np.ndarray]] = {}


def _orient_simplices_positive(verts: np.ndarray, simplices: np.ndarray) -> np.ndarray:
    """Ensure every d-simplex has strictly positive signed volume in reference space."""
    out = simplices.copy()
    dim = verts.shape[1]
    for i in range(out.shape[0]):
        pts = verts[out[i]]
        if dim == 1:
            det = pts[1, 0] - pts[0, 0]
            if det < 0.0:
                out[i, 0], out[i, 1] = out[i, 1], out[i, 0]
        elif dim == 2:
            e1 = pts[1] - pts[0]
            e2 = pts[2] - pts[0]
            det = e1[0] * e2[1] - e1[1] * e2[0]
            if det < 0.0:
                out[i, 1], out[i, 2] = out[i, 2], out[i, 1]
        elif dim == 3:
            mat = np.stack([pts[1] - pts[0], pts[2] - pts[0], pts[3] - pts[0]], axis=0)
            if np.linalg.det(mat) < 0.0:
                out[i, 1], out[i, 2] = out[i, 2], out[i, 1]
    return out


def _base_reference_simplices(cell_type: CellType) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(ref_verts, simplices)`` partitioning $\\hat{K}$ into positively-oriented simplices."""
    if cell_type == CellType.INTERVAL:
        verts = np.array([[-1.0], [1.0]], dtype=np.float64)
        simplices = np.array([[0, 1]], dtype=np.int32)
        return verts, simplices

    if cell_type == CellType.TRIANGLE:
        verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        simplices = np.array([[0, 1, 2]], dtype=np.int32)
        return verts, simplices

    if cell_type == CellType.QUAD:
        # Symmetric 4-triangle centroid split around (0, 0)
        verts = np.array(
            [
                [-1.0, -1.0],
                [1.0, -1.0],
                [1.0, 1.0],
                [-1.0, 1.0],
                [0.0, 0.0],
            ],
            dtype=np.float64,
        )
        simplices = np.array(
            [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
            dtype=np.int32,
        )
        return verts, _orient_simplices_positive(verts, simplices)

    if cell_type == CellType.TETRAHEDRON:
        verts = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        simplices = np.array([[0, 1, 2, 3]], dtype=np.int32)
        return verts, simplices

    if cell_type == CellType.HEXAHEDRON:
        # Orientation-invariant symmetric 24-sub-tetrahedra face/cell-centroid decomposition:
        # 0..7 corners, 8..13 face centers, 14 cell center (0, 0, 0).
        corners = np.array(
            [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
        face_centers = np.array(
            [corners[list(fq)].mean(axis=0) for fq in _HEX_OUTWARD_FACES],
            dtype=np.float64,
        )
        cell_center = np.zeros((1, 3), dtype=np.float64)
        verts = np.vstack([corners, face_centers, cell_center])
        cc_idx = 14
        tets: list[list[int]] = []
        for f_i, (c0, c1, c2, c3) in enumerate(_HEX_OUTWARD_FACES):
            fc_idx = 8 + f_i
            tets.append([c0, c1, fc_idx, cc_idx])
            tets.append([c1, c2, fc_idx, cc_idx])
            tets.append([c2, c3, fc_idx, cc_idx])
            tets.append([c3, c0, fc_idx, cc_idx])
        simplices = _orient_simplices_positive(verts, np.asarray(tets, dtype=np.int32))
        return verts, simplices

    raise ValueError(f"Unsupported CellType {cell_type!r}.")


def _refine_simplices_once(
    verts: np.ndarray, simplices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly subdivide a reference simplicial complex once (1->2, 1->4, or 1->8)."""
    dim = verts.shape[1]
    vert_list = list(verts)
    edge_mid: dict[tuple[int, int], int] = {}

    def _mid(u: int, v: int) -> int:
        key = (u, v) if u < v else (v, u)
        idx = edge_mid.get(key)
        if idx is None:
            idx = len(vert_list)
            vert_list.append(0.5 * (verts[u] + verts[v]))
            edge_mid[key] = idx
        return idx

    new_s: list[list[int]] = []
    if dim == 1:
        for s in simplices:
            v0, v1 = int(s[0]), int(s[1])
            m = _mid(v0, v1)
            new_s.append([v0, m])
            new_s.append([m, v1])
    elif dim == 2:
        for s in simplices:
            v0, v1, v2 = int(s[0]), int(s[1]), int(s[2])
            m01 = _mid(v0, v1)
            m12 = _mid(v1, v2)
            m20 = _mid(v2, v0)
            new_s.append([v0, m01, m20])
            new_s.append([m01, v1, m12])
            new_s.append([m20, m12, v2])
            new_s.append([m01, m12, m20])
    elif dim == 3:
        for s in simplices:
            v0, v1, v2, v3 = int(s[0]), int(s[1]), int(s[2]), int(s[3])
            m01 = _mid(v0, v1)
            m12 = _mid(v1, v2)
            m20 = _mid(v2, v0)
            m03 = _mid(v0, v3)
            m13 = _mid(v1, v3)
            m23 = _mid(v2, v3)
            # Corner sub-tets
            new_s.append([v0, m01, m20, m03])
            new_s.append([m01, v1, m12, m13])
            new_s.append([m20, m12, v2, m23])
            new_s.append([m03, m13, m23, v3])
            # Shortest octahedron diagonal
            pts = vert_list
            d_12_03 = float(np.sum((pts[m12] - pts[m03]) ** 2))
            d_01_23 = float(np.sum((pts[m01] - pts[m23]) ** 2))
            d_20_13 = float(np.sum((pts[m20] - pts[m13]) ** 2))
            if d_12_03 <= d_01_23 and d_12_03 <= d_20_13:
                new_s.extend(
                    [
                        [m12, m03, m01, m13],
                        [m12, m03, m13, m23],
                        [m12, m03, m23, m20],
                        [m12, m03, m20, m01],
                    ]
                )
            elif d_01_23 <= d_20_13:
                new_s.extend(
                    [
                        [m01, m23, m20, m03],
                        [m01, m23, m03, m13],
                        [m01, m23, m13, m12],
                        [m01, m23, m12, m20],
                    ]
                )
            else:
                new_s.extend(
                    [
                        [m20, m13, m01, m12],
                        [m20, m13, m12, m23],
                        [m20, m13, m23, m03],
                        [m20, m13, m03, m01],
                    ]
                )

    verts_out = np.asarray(vert_list, dtype=np.float64)
    simp_out = _orient_simplices_positive(verts_out, np.asarray(new_s, dtype=np.int32))
    return verts_out, simp_out


def get_reference_simplex_decomposition(
    cell_type: CellType,
    n_subrefinements: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached ``(ref_verts, simplices)`` on $\\hat{K}$ with ``n_subrefinements``."""
    n_sub = int(n_subrefinements)
    if n_sub < 0:
        raise ValueError(f"n_subrefinements must be >= 0, got {n_subrefinements}.")
    key = (cell_type, n_sub)
    cached = _TEMPLATE_CACHE.get(key)
    if cached is not None:
        return cached
    verts, simplices = _base_reference_simplices(cell_type)
    for _ in range(n_sub):
        verts, simplices = _refine_simplices_once(verts, simplices)
    verts.setflags(write=False)
    simplices.setflags(write=False)
    _TEMPLATE_CACHE[key] = (verts, simplices)
    return verts, simplices


# ---------------------------------------------------------------------------
# Exact 1D/2D/3D simplex clipping against a scalar field phi
# ---------------------------------------------------------------------------

def _simplex_abs_det(pts: np.ndarray) -> float:
    dim = pts.shape[1]
    if dim == 1:
        return abs(float(pts[1, 0] - pts[0, 0]))
    if dim == 2:
        e1 = pts[1] - pts[0]
        e2 = pts[2] - pts[0]
        return abs(float(e1[0] * e2[1] - e1[1] * e2[0]))
    mat = np.stack([pts[1] - pts[0], pts[2] - pts[0], pts[3] - pts[0]], axis=0)
    return abs(float(np.linalg.det(mat)))


def _orient_single_simplex(pts: np.ndarray) -> np.ndarray:
    dim = pts.shape[1]
    if dim == 1:
        if pts[1, 0] < pts[0, 0]:
            return pts[[1, 0]]
        return pts
    if dim == 2:
        e1 = pts[1] - pts[0]
        e2 = pts[2] - pts[0]
        if e1[0] * e2[1] - e1[1] * e2[0] < 0.0:
            return pts[[0, 2, 1]]
        return pts
    mat = np.stack([pts[1] - pts[0], pts[2] - pts[0], pts[3] - pts[0]], axis=0)
    if np.linalg.det(mat) < 0.0:
        return pts[[0, 2, 1, 3]]
    return pts


def _edge_root_point(
    xi_a: np.ndarray,
    xi_b: np.ndarray,
    phi_a: float,
    phi_b: float,
    eval_phi_xi: Any = None,
) -> np.ndarray:
    """Compute root along segment ``[xi_a, xi_b]`` where ``phi_a`` and ``phi_b`` have opposite signs."""
    if eval_phi_xi is not None:
        pre = eval_phi_xi(xi_a, xi_b)
        if pre is not None:
            return pre
    denom = phi_b - phi_a
    t = 0.5 if abs(denom) <= 1e-30 else float(np.clip(-phi_a / denom, 0.0, 1.0))
    return (1.0 - t) * xi_a + t * xi_b


def _clip_simplex_1d(
    pts: np.ndarray,
    phis: np.ndarray,
    eval_phi_xi: Any = None,
    vol_tol: float = 1e-14,
) -> tuple[list[tuple[np.ndarray, float]], list[np.ndarray]]:
    """Clip 1D reference segment ``(2, 1)`` into signed sub-segments and 0D interface point."""
    neg0 = phis[0] < 0.0
    neg1 = phis[1] < 0.0
    if neg0 == neg1:
        sgn = -1.0 if neg0 else 1.0
        if _simplex_abs_det(pts) > vol_tol:
            return [(_orient_single_simplex(pts), sgn)], []
        return [], []

    q = _edge_root_point(pts[0], pts[1], float(phis[0]), float(phis[1]), eval_phi_xi)
    s0 = np.stack([pts[0], q], axis=0)
    s1 = np.stack([q, pts[1]], axis=0)
    sgn0 = -1.0 if neg0 else 1.0
    out_vol: list[tuple[np.ndarray, float]] = []
    if _simplex_abs_det(s0) > vol_tol:
        out_vol.append((_orient_single_simplex(s0), sgn0))
    if _simplex_abs_det(s1) > vol_tol:
        out_vol.append((_orient_single_simplex(s1), -sgn0))
    return out_vol, [q[None, :]]


def _clip_simplex_2d(
    pts: np.ndarray,
    phis: np.ndarray,
    eval_phi_xi: Any = None,
    vol_tol: float = 1e-14,
) -> tuple[list[tuple[np.ndarray, float]], list[np.ndarray]]:
    """Clip 2D reference triangle ``(3, 2)`` into positively-oriented sub-triangles and 1D segment."""
    neg = phis < 0.0
    n_neg = int(np.sum(neg))
    if n_neg == 0:
        return ([(_orient_single_simplex(pts), 1.0)] if _simplex_abs_det(pts) > vol_tol else []), []
    if n_neg == 3:
        return ([(_orient_single_simplex(pts), -1.0)] if _simplex_abs_det(pts) > vol_tol else []), []

    # Identify isolated vertex (either 1 neg vs 2 pos, or 1 pos vs 2 neg)
    if n_neg == 1:
        iso_idx = int(np.flatnonzero(neg)[0])
        iso_sgn = -1.0
    else:
        iso_idx = int(np.flatnonzero(~neg)[0])
        iso_sgn = 1.0

    i0 = iso_idx
    i1 = (iso_idx + 1) % 3
    i2 = (iso_idx + 2) % 3

    q01 = _edge_root_point(pts[i0], pts[i1], float(phis[i0]), float(phis[i1]), eval_phi_xi)
    q02 = _edge_root_point(pts[i0], pts[i2], float(phis[i0]), float(phis[i2]), eval_phi_xi)

    t_iso = np.stack([pts[i0], q01, q02], axis=0)
    # Split quad (q01, pts[i1], pts[i2], q02) symmetrically choosing shorter diagonal
    d1 = float(np.sum((q01 - pts[i2]) ** 2))
    d2 = float(np.sum((q02 - pts[i1]) ** 2))
    if d1 <= d2:
        t_rem1 = np.stack([q01, pts[i1], pts[i2]], axis=0)
        t_rem2 = np.stack([q01, pts[i2], q02], axis=0)
    else:
        t_rem1 = np.stack([q01, pts[i1], q02], axis=0)
        t_rem2 = np.stack([pts[i1], pts[i2], q02], axis=0)

    out_vol: list[tuple[np.ndarray, float]] = []
    if _simplex_abs_det(t_iso) > vol_tol:
        out_vol.append((_orient_single_simplex(t_iso), iso_sgn))
    for tr in (t_rem1, t_rem2):
        if _simplex_abs_det(tr) > vol_tol:
            out_vol.append((_orient_single_simplex(tr), -iso_sgn))

    seg = np.stack([q01, q02], axis=0)
    out_if: list[np.ndarray] = []
    if float(np.linalg.norm(q02 - q01)) > vol_tol:
        out_if.append(seg)
    return out_vol, out_if


def _clip_simplex_3d(
    pts: np.ndarray,
    phis: np.ndarray,
    eval_phi_xi: Any = None,
    vol_tol: float = 1e-14,
) -> tuple[list[tuple[np.ndarray, float]], list[np.ndarray]]:
    """Clip 3D reference tetrahedron ``(4, 3)`` into sub-tetrahedra and 2D interface triangles."""
    neg = phis < 0.0
    n_neg = int(np.sum(neg))
    if n_neg == 0:
        return ([(_orient_single_simplex(pts), 1.0)] if _simplex_abs_det(pts) > vol_tol else []), []
    if n_neg == 4:
        return ([(_orient_single_simplex(pts), -1.0)] if _simplex_abs_det(pts) > vol_tol else []), []

    out_vol: list[tuple[np.ndarray, float]] = []
    out_if: list[np.ndarray] = []

    if n_neg == 1 or n_neg == 3:
        if n_neg == 1:
            iso = int(np.flatnonzero(neg)[0])
            iso_sgn = -1.0
            others = [i for i in range(4) if i != iso]
        else:
            iso = int(np.flatnonzero(~neg)[0])
            iso_sgn = 1.0
            others = [i for i in range(4) if i != iso]

        a0 = pts[iso]
        pa0 = float(phis[iso])
        b0, b1, b2 = pts[others[0]], pts[others[1]], pts[others[2]]
        pb0, pb1, pb2 = float(phis[others[0]]), float(phis[others[1]]), float(phis[others[2]])

        q0 = _edge_root_point(a0, b0, pa0, pb0, eval_phi_xi)
        q1 = _edge_root_point(a0, b1, pa0, pb1, eval_phi_xi)
        q2 = _edge_root_point(a0, b2, pa0, pb2, eval_phi_xi)

        t_tip = np.stack([a0, q0, q1, q2], axis=0)
        if _simplex_abs_det(t_tip) > vol_tol:
            out_vol.append((_orient_single_simplex(t_tip), iso_sgn))

        # Exact gap-free prism decomposition (q0, q1, q2) -> (b0, b1, b2)
        prism_tets = (
            np.stack([q0, b0, b1, b2], axis=0),
            np.stack([q0, b1, q1, b2], axis=0),
            np.stack([q0, q1, q2, b2], axis=0),
        )
        for ptet in prism_tets:
            if _simplex_abs_det(ptet) > vol_tol:
                out_vol.append((_orient_single_simplex(ptet), -iso_sgn))

        tri_if = np.stack([q0, q1, q2], axis=0)
        if float(np.linalg.norm(np.cross(q1 - q0, q2 - q0))) > vol_tol:
            out_if.append(tri_if)
        return out_vol, out_if

    # (2 vs 2) split:
    neg_idx = np.flatnonzero(neg)
    pos_idx = np.flatnonzero(~neg)
    a0, a1 = pts[neg_idx[0]], pts[neg_idx[1]]
    pa0, pa1 = float(phis[neg_idx[0]]), float(phis[neg_idx[1]])
    b0, b1 = pts[pos_idx[0]], pts[pos_idx[1]]
    pb0, pb1 = float(phis[pos_idx[0]]), float(phis[pos_idx[1]])

    q00 = _edge_root_point(a0, b0, pa0, pb0, eval_phi_xi)
    q01 = _edge_root_point(a0, b1, pa0, pb1, eval_phi_xi)
    q10 = _edge_root_point(a1, b0, pa1, pb0, eval_phi_xi)
    q11 = _edge_root_point(a1, b1, pa1, pb1, eval_phi_xi)

    # Matching diagonal (q00, q11) on both wedges guarantees exact partition of volume!
    neg_tets = (
        np.stack([a0, a1, q10, q11], axis=0),
        np.stack([a0, q10, q00, q11], axis=0),
        np.stack([a0, q00, q01, q11], axis=0),
    )
    pos_tets = (
        np.stack([b0, b1, q01, q11], axis=0),
        np.stack([b0, q01, q00, q11], axis=0),
        np.stack([b0, q00, q10, q11], axis=0),
    )
    for nt in neg_tets:
        if _simplex_abs_det(nt) > vol_tol:
            out_vol.append((_orient_single_simplex(nt), -1.0))
    for pt in pos_tets:
        if _simplex_abs_det(pt) > vol_tol:
            out_vol.append((_orient_single_simplex(pt), 1.0))

    for tri in (
        np.stack([q00, q10, q11], axis=0),
        np.stack([q00, q11, q01], axis=0),
    ):
        if float(np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))) > vol_tol:
            out_if.append(tri)

    return out_vol, out_if


def _clip_interface_simplex_against_psi(
    if_pts: np.ndarray,
    psi_vals: np.ndarray,
    eval_psi_xi: Any = None,
    tol: float = 1e-14,
) -> list[np.ndarray]:
    """Keep portion of interface (d-1)-simplex where ``psi <= 0`` (open crack faces)."""
    m_verts, p_dim = if_pts.shape
    if m_verts == 1:
        # 0D point
        return [if_pts] if float(psi_vals[0]) <= tol else []
    if m_verts == 2:
        # 1D segment in 2D reference cell
        in0 = psi_vals[0] <= 0.0
        in1 = psi_vals[1] <= 0.0
        if in0 and in1:
            return [if_pts]
        if (not in0) and (not in1):
            return []
        q = _edge_root_point(if_pts[0], if_pts[1], float(psi_vals[0]), float(psi_vals[1]), eval_psi_xi)
        seg = np.stack([if_pts[0], q], axis=0) if in0 else np.stack([q, if_pts[1]], axis=0)
        return [seg] if float(np.linalg.norm(seg[1] - seg[0])) > tol else []
    if m_verts == 3:
        # 2D triangle in 3D reference cell: keep psi <= 0
        inside = psi_vals <= 0.0
        n_in = int(np.sum(inside))
        if n_in == 3:
            return [if_pts]
        if n_in == 0:
            return []
        if n_in == 1:
            i0 = int(np.flatnonzero(inside)[0])
            i1, i2 = (i0 + 1) % 3, (i0 + 2) % 3
            q01 = _edge_root_point(
                if_pts[i0], if_pts[i1], float(psi_vals[i0]), float(psi_vals[i1]), eval_psi_xi
            )
            q02 = _edge_root_point(
                if_pts[i0], if_pts[i2], float(psi_vals[i0]), float(psi_vals[i2]), eval_psi_xi
            )
            tri = np.stack([if_pts[i0], q01, q02], axis=0)
            return [tri] if float(np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))) > tol else []
        # n_in == 2
        i_out = int(np.flatnonzero(~inside)[0])
        i1, i2 = (i_out + 1) % 3, (i_out + 2) % 3
        q1 = _edge_root_point(
            if_pts[i_out], if_pts[i1], float(psi_vals[i_out]), float(psi_vals[i1]), eval_psi_xi
        )
        q2 = _edge_root_point(
            if_pts[i_out], if_pts[i2], float(psi_vals[i_out]), float(psi_vals[i2]), eval_psi_xi
        )
        out_tris: list[np.ndarray] = []
        for tri in (
            np.stack([q1, if_pts[i1], if_pts[i2]], axis=0),
            np.stack([q1, if_pts[i2], q2], axis=0),
        ):
            if float(np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))) > tol:
                out_tris.append(tri)
        return out_tris
    raise ValueError(f"Unsupported interface simplex shape {if_pts.shape} (p_dim={p_dim}).")


# ---------------------------------------------------------------------------
# Sub-simplex quadrature mapping to reference cell
# ---------------------------------------------------------------------------

def _simplex_cell_type(dim: int) -> CellType:
    if dim == 1:
        return CellType.INTERVAL
    if dim == 2:
        return CellType.TRIANGLE
    if dim == 3:
        return CellType.TETRAHEDRON
    raise ValueError(f"Unsupported topological dim={dim}.")


def _map_simplex_quadrature_to_ref(
    sub_verts: np.ndarray,
    simplex_pts: np.ndarray,
    simplex_wts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map reference-simplex quadrature ``(Q_s, D)`` onto sub-simplex ``sub_verts`` ``(D+1, D)``."""
    dim = sub_verts.shape[1]
    if dim == 1:
        # simplex_pts in [-1, 1], ref length = 2
        xi = 0.5 * (1.0 - simplex_pts[:, 0:1]) * sub_verts[0:1, :] + 0.5 * (
            1.0 + simplex_pts[:, 0:1]
        ) * sub_verts[1:2, :]
        jac = 0.5 * abs(float(sub_verts[1, 0] - sub_verts[0, 0]))
        return xi, simplex_wts * jac

    if dim == 2:
        # simplex_pts in ref triangle {(r, s)}, ref area = 0.5, sum(wts) = 0.5 -> jac = |det([v1-v0, v2-v0])|
        r = simplex_pts[:, 0:1]
        s = simplex_pts[:, 1:2]
        l0 = 1.0 - r - s
        xi = l0 * sub_verts[0:1, :] + r * sub_verts[1:2, :] + s * sub_verts[2:3, :]
        e1 = sub_verts[1] - sub_verts[0]
        e2 = sub_verts[2] - sub_verts[0]
        jac = abs(float(e1[0] * e2[1] - e1[1] * e2[0]))
        return xi, simplex_wts * jac

    # dim == 3: ref tet vol = 1/6, sum(wts) = 1/6 -> jac = |det([v1-v0, v2-v0, v3-v0])|
    r = simplex_pts[:, 0:1]
    s = simplex_pts[:, 1:2]
    t = simplex_pts[:, 2:3]
    l0 = 1.0 - r - s - t
    xi = (
        l0 * sub_verts[0:1, :]
        + r * sub_verts[1:2, :]
        + s * sub_verts[2:3, :]
        + t * sub_verts[3:4, :]
    )
    mat = np.stack(
        [sub_verts[1] - sub_verts[0], sub_verts[2] - sub_verts[0], sub_verts[3] - sub_verts[0]],
        axis=0,
    )
    jac = abs(float(np.linalg.det(mat)))
    return xi, simplex_wts * jac


# ---------------------------------------------------------------------------
# Main cut-element quadrature builder
# ---------------------------------------------------------------------------

def _tet_symmetric_deg5_rule() -> tuple[np.ndarray, np.ndarray]:
    """Symmetric 15-point degree-5 positive-weight quadrature on the reference tetrahedron."""
    s15 = math.sqrt(15.0)
    b1 = (7.0 - s15) / 34.0
    a1 = 1.0 - 3.0 * b1
    w1 = (2665.0 + 14.0 * s15) / 226800.0
    b2 = (7.0 + s15) / 34.0
    a2 = 1.0 - 3.0 * b2
    w2 = (2665.0 - 14.0 * s15) / 226800.0
    c = (5.0 - s15) / 20.0
    d = 0.5 - c
    w3 = 20.0 / 2268.0
    w0 = 16.0 / 810.0

    pts: list[list[float]] = [[0.25, 0.25, 0.25]]
    wts: list[float] = [w0]
    for b, a, w in ((b1, a1, w1), (b2, a2, w2)):
        for bar in ([a, b, b, b], [b, a, b, b], [b, b, a, b], [b, b, b, a]):
            pts.append(bar[1:])
            wts.append(w)
    for bar in (
        [c, c, d, d],
        [c, d, c, d],
        [c, d, d, c],
        [d, c, c, d],
        [d, c, d, c],
        [d, d, c, c],
    ):
        pts.append(bar[1:])
        wts.append(w3)
    return np.asarray(pts, dtype=np.float64), np.asarray(wts, dtype=np.float64)


def _tet_symmetric_deg2_rule() -> tuple[np.ndarray, np.ndarray]:
    """Symmetric S4-invariant 4-point degree-2 positive-weight rule on the reference tetrahedron."""
    s5 = math.sqrt(5.0)
    b = (5.0 - s5) / 20.0
    a = 1.0 - 3.0 * b
    pts = np.array(
        [[b, b, b], [a, b, b], [b, a, b], [b, b, a]],
        dtype=np.float64,
    )
    wts = np.full((4,), 1.0 / 24.0, dtype=np.float64)
    return pts, wts


def _volumetric_simplex_rule(p_dim: int, qdeg: int) -> tuple[np.ndarray, np.ndarray]:
    if p_dim == 3:
        if qdeg == 2:
            return _tet_symmetric_deg2_rule()
        if 4 <= qdeg <= 5:
            return _tet_symmetric_deg5_rule()
    rule = make_quadrature(_simplex_cell_type(p_dim), qdeg)
    return (
        np.asarray(rule.points, dtype=np.float64),
        np.asarray(rule.weights, dtype=np.float64),
    )


_SPLIT_HEX_24TET_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def build_split_hex_24tet_quadrature(degree: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Return cached ``(xi_q, w_q)`` on ``[-1, 1]^3`` aligned with all 6 face diagonals."""
    deg = int(degree)
    cached = _SPLIT_HEX_24TET_CACHE.get(deg)
    if cached is not None:
        return cached
    s_pts, s_wts = _volumetric_simplex_rule(3, 3 * deg + 1)
    b_verts, b_simps = get_reference_simplex_decomposition(CellType.HEXAHEDRON, 0)
    xi_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    for s_conn in b_simps:
        q_xi, q_w = _map_simplex_quadrature_to_ref(b_verts[s_conn], s_pts, s_wts)
        xi_list.append(q_xi)
        w_list.append(q_w)
    xi_all = np.vstack(xi_list)
    w_all = np.concatenate(w_list)
    xi_all.setflags(write=False)
    w_all.setflags(write=False)
    _SPLIT_HEX_24TET_CACHE[deg] = (xi_all, w_all)
    return xi_all, w_all

def _compute_geometry_numpy(
    verts_np: np.ndarray,
    cells_np: np.ndarray,
    phi_np: np.ndarray,
    dphi_dxi_np: np.ndarray,
    weights_np: np.ndarray,
    p_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast host float64 geometry kernel returning ``(dphi_dx, JxW, det_J, x_q, vols, inv_J)``."""
    cell_coords = verts_np[cells_np]  # (E, N, D)
    dim = verts_np.shape[1]
    J = np.einsum("end,eqnp->eqpd", cell_coords, dphi_dxi_np)  # (E, Q, P, D)

    if p_dim == dim:
        if dim == 1:
            det_J = J[..., 0, 0]
            inv_J = (1.0 / det_J)[..., None, None]
        elif dim == 2:
            a, b = J[..., 0, 0], J[..., 0, 1]
            c, d = J[..., 1, 0], J[..., 1, 1]
            det_J = a * d - b * c
            inv_d = 1.0 / det_J
            inv_J = np.stack(
                [
                    np.stack([d * inv_d, -b * inv_d], axis=-1),
                    np.stack([-c * inv_d, a * inv_d], axis=-1),
                ],
                axis=-2,
            )
        else:
            det_J = np.linalg.det(J)
            inv_J = np.linalg.inv(J)
    else:
        G = np.einsum("eqpd,eqrd->eqpr", J, J)  # (E, Q, P, P)
        if p_dim == 1:
            det_G = G[..., 0, 0]
            inv_G = (1.0 / np.where(det_G > 1e-30, det_G, 1.0))[..., None, None]
        else:
            a, b = G[..., 0, 0], G[..., 0, 1]
            c, d = G[..., 1, 0], G[..., 1, 1]
            det_G = a * d - b * c
            inv_d = 1.0 / np.where(det_G > 1e-30, det_G, 1.0)
            inv_G = np.stack(
                [
                    np.stack([d * inv_d, -b * inv_d], axis=-1),
                    np.stack([-c * inv_d, a * inv_d], axis=-1),
                ],
                axis=-2,
            )
        det_J = np.sqrt(np.maximum(det_G, 0.0))
        inv_J = np.einsum("eqpd,eqpr->eqdr", J, inv_G)

    dphi_dx = np.einsum("eqnp,eqdp->eqnd", dphi_dxi_np, inv_J)
    JxW = det_J * weights_np
    x_q = np.einsum("eqn,end->eqd", phi_np, cell_coords)
    vols = np.sum(JxW, axis=1)
    return dphi_dx, JxW, det_J, x_q, vols, inv_J


def build_cut_quadrature(
    vertices: np.ndarray | jax.Array,
    cells: np.ndarray | jax.Array,
    ref_element: ReferenceElement,
    level_set: LevelSetGeometry,
    *,
    quadrature_degree: int | None = None,
    n_subrefinements: int = 0,
    snap_tol: float = 1e-12,
    is_tip_mask: np.ndarray | None = None,
) -> CutElementQuadrature:
    """Build padded sub-cell volumetric and embedded interface quadrature for cut elements.

    Guarantees:
    - Exact partition of volume $\\sum_q \\text{JxW}_{e,q}^{\\text{cut}} = \\operatorname{vol}(K_e)$
      to machine precision across all 5 cell types.
    - Padded slots carry ``weights_ref = 0.0``, ``JxW = 0.0``, and ``dsW = 0.0`` while using a
      valid interior reference point (centroid) so ``det_J > 0`` everywhere on device.
    """
    verts_np = np.asarray(vertices, dtype=np.float64)
    cells_np = np.asarray(cells, dtype=np.int32)
    n_cut = int(cells_np.shape[0])
    p_dim = ref_element.parametric_dim
    dim = verts_np.shape[1]
    n_nodes = ref_element.n_nodes

    if quadrature_degree is None:
        if ref_element.cell_type == CellType.HEXAHEDRON:
            qdeg = (
                2 * ref_element.degree
                if n_subrefinements >= 1
                else 3 * ref_element.degree + 2
            )
        elif ref_element.cell_type == CellType.QUAD:
            qdeg = 4 * ref_element.degree + 2
        else:
            qdeg = max(ref_element.default_quadrature_degree(), 2)
    else:
        qdeg = int(quadrature_degree)

    if n_cut == 0:
        empty_xi = jnp.zeros((0, 1, p_dim), dtype=jnp.float64)
        empty_xq = jnp.zeros((0, 1, dim), dtype=jnp.float64)
        empty_w = jnp.zeros((0, 1), dtype=jnp.float64)
        empty_b = jnp.zeros((0, 1), dtype=jnp.bool_)
        empty_phi = jnp.zeros((0, 1, n_nodes), dtype=jnp.float64)
        empty_dphi = jnp.zeros((0, 1, n_nodes, dim), dtype=jnp.float64)
        empty_invj = jnp.zeros((0, 1, dim, p_dim), dtype=jnp.float64)
        empty_v = jnp.zeros((0,), dtype=jnp.float64)
        geom_empty = ElementGeometry(
            phi=empty_phi,
            dphi_dx=empty_dphi,
            JxW=empty_w,
            det_J=empty_w,
            x_q=empty_xq,
            element_volumes=empty_v,
            inv_J=empty_invj,
        )
        if_empty = InterfaceQuadrature(
            xi_q=empty_xi,
            x_q=empty_xq,
            dsW=empty_w,
            normals=empty_xq,
            phi_ref=empty_phi,
            dphi_dx=empty_dphi,
            valid_mask=empty_b,
        )
        return CutElementQuadrature(
            geometry=geom_empty,
            xi_q=empty_xi,
            weights_ref=empty_w,
            side_sign=empty_w,
            valid_mask=empty_b,
            vol_neg=empty_v,
            vol_pos=empty_v,
            interface=if_empty,
        )

    s_pts, s_wts = _volumetric_simplex_rule(p_dim, qdeg)

    if p_dim == 1:
        if_pts_ref = np.zeros((1, 0), dtype=np.float64)
        if_wts_ref = np.ones((1,), dtype=np.float64)
    elif p_dim == 2:
        if_rule = make_quadrature(CellType.INTERVAL, qdeg)
        if_pts_ref = np.asarray(if_rule.points, dtype=np.float64)
        if_wts_ref = np.asarray(if_rule.weights, dtype=np.float64)
    else:
        if_rule = make_quadrature(CellType.TRIANGLE, qdeg)
        if_pts_ref = np.asarray(if_rule.points, dtype=np.float64)
        if_wts_ref = np.asarray(if_rule.weights, dtype=np.float64)

    tmpl_verts, tmpl_simplices = get_reference_simplex_decomposition(
        ref_element.cell_type, n_subrefinements=n_subrefinements
    )
    base_verts, base_simplices = (
        get_reference_simplex_decomposition(ref_element.cell_type, n_subrefinements=0)
        if n_subrefinements > 0
        else (tmpl_verts, tmpl_simplices)
    )
    children_per_base = int(tmpl_simplices.shape[0] // base_simplices.shape[0])
    tmpl_phi, _ = ref_element.tabulate(tmpl_verts)  # (V_t, N)

    cell_coords_all = verts_np[cells_np]  # (E_cut, N, D)
    # Physical positions of template vertices across all cut elements: (E_cut, V_t, D)
    x_tmpl_all = np.einsum("vn,end->evd", tmpl_phi, cell_coords_all)
    phi_tmpl_all = level_set.evaluate_host(x_tmpl_all.reshape(-1, dim)).reshape(
        n_cut, tmpl_verts.shape[0]
    )

    is_crack = isinstance(level_set, CrackLevelSet)
    psi_tmpl_all: np.ndarray | None = None
    if is_crack:
        assert isinstance(level_set, CrackLevelSet)
        psi_tmpl_all = level_set.evaluate_front_host(x_tmpl_all.reshape(-1, dim)).reshape(
            n_cut, tmpl_verts.shape[0]
        )

    # Element length scale for vertex snapping
    n_corners = ref_element.cell_type.n_vertices
    spans = np.max(cell_coords_all[:, :n_corners, :], axis=1) - np.min(
        cell_coords_all[:, :n_corners, :], axis=1
    )
    h_elems = np.linalg.norm(spans, axis=-1)
    snap_thresh = float(snap_tol) * h_elems[:, None]
    phi_tmpl_all = np.where(np.abs(phi_tmpl_all) <= snap_thresh, 0.0, phi_tmpl_all)
    if psi_tmpl_all is not None:
        psi_tmpl_all = np.where(np.abs(psi_tmpl_all) <= snap_thresh, 0.0, psi_tmpl_all)

    use_nonlinear_root = bool(level_set.is_curved or ref_element.degree > 1)
    clip_fn = (
        _clip_simplex_1d
        if p_dim == 1
        else (_clip_simplex_2d if p_dim == 2 else _clip_simplex_3d)
    )

    # Vectorized batched secant-bisection across ALL cut template edges of ALL cut elements!
    precomputed_edge_roots: list[dict[tuple[int, int], np.ndarray]] = [
        {} for _ in range(n_cut)
    ]
    if use_nonlinear_root:
        # Collect unique edges of tmpl_simplices
        n_sv = tmpl_simplices.shape[1]
        raw_edges: list[tuple[int, int]] = []
        seen_e: set[tuple[int, int]] = set()
        for s_conn in tmpl_simplices:
            for a_i in range(n_sv):
                for b_i in range(a_i + 1, n_sv):
                    u_v, v_v = int(s_conn[a_i]), int(s_conn[b_i])
                    key_e = (u_v, v_v) if u_v < v_v else (v_v, u_v)
                    if key_e not in seen_e:
                        seen_e.add(key_e)
                        raw_edges.append(key_e)
        if raw_edges:
            edge_pairs = np.asarray(raw_edges, dtype=np.int32)  # (M_e, 2)
            pa_mat = phi_tmpl_all[:, edge_pairs[:, 0]]  # (E_cut, M_e)
            pb_mat = phi_tmpl_all[:, edge_pairs[:, 1]]  # (E_cut, M_e)
            cut_mask_em = (pa_mat < 0.0) != (pb_mat < 0.0)
            ce_idx, me_idx = np.nonzero(cut_mask_em)
            if ce_idx.size > 0:
                u_ids = edge_pairs[me_idx, 0]
                v_ids = edge_pairs[me_idx, 1]
                xi_u = tmpl_verts[u_ids]  # (K_tot, P)
                xi_v = tmpl_verts[v_ids]  # (K_tot, P)
                f_lo = pa_mat[ce_idx, me_idx].copy()
                f_hi = pb_mat[ce_idx, me_idx].copy()
                lo = np.zeros_like(f_lo)
                hi = np.ones_like(f_lo)
                df0 = f_hi - f_lo
                t_vec = np.where(
                    np.abs(df0) > 1e-30,
                    np.clip(-f_lo / np.where(np.abs(df0) > 1e-30, df0, 1.0), 0.0, 1.0),
                    0.5,
                )
                interior = (t_vec > 1e-14) & (t_vec < 1.0 - 1e-14)
                if np.any(interior):
                    sub_ce = ce_idx[interior]
                    xi_u_i = xi_u[interior]
                    xi_v_i = xi_v[interior]
                    lo_i = lo[interior]
                    hi_i = hi[interior]
                    flo_i = f_lo[interior]
                    fhi_i = f_hi[interior]
                    t_i = t_vec[interior]
                    xe_sub = cell_coords_all[sub_ce]  # (K_int, N, D)
                    f_scale = np.maximum(np.maximum(np.abs(flo_i), np.abs(fhi_i)), 1e-30)

                    for _ in range(14):
                        xi_m = (1.0 - t_i[:, None]) * xi_u_i + t_i[:, None] * xi_v_i
                        phi_m_tab, _ = ref_element.tabulate(xi_m)  # (K_int, N)
                        x_m = np.einsum("kn,knd->kd", phi_m_tab, xe_sub)
                        fm = level_set.evaluate_host(x_m).ravel()
                        conv = (np.abs(fm) <= 1e-14 * f_scale) | ((hi_i - lo_i) <= 1e-14)
                        if np.all(conv):
                            break
                        same_lo = (flo_i < 0.0) == (fm < 0.0)
                        # Illinois bracket update: halve stagnant opposite endpoint value
                        # so both lo_i and hi_i bracket tightly to machine precision!
                        lo_new = np.where(same_lo, t_i, lo_i)
                        flo_new = np.where(same_lo, fm, 0.5 * flo_i)
                        hi_new = np.where(same_lo, hi_i, t_i)
                        fhi_new = np.where(same_lo, 0.5 * fhi_i, fm)
                        lo_i = np.where(conv, lo_i, lo_new)
                        flo_i = np.where(conv, flo_i, flo_new)
                        hi_i = np.where(conv, hi_i, hi_new)
                        fhi_i = np.where(conv, fhi_i, fhi_new)
                        df_i = fhi_i - flo_i
                        span_i = hi_i - lo_i
                        t_sec = lo_i - flo_i * span_i / np.where(
                            np.abs(df_i) > 1e-30, df_i, 1.0
                        )
                        valid_sec = (
                            (np.abs(df_i) > 1e-30)
                            & (t_sec > lo_i + 1e-14 * span_i)
                            & (t_sec < hi_i - 1e-14 * span_i)
                        )
                        t_next = np.where(valid_sec, t_sec, 0.5 * (lo_i + hi_i))
                        t_i = np.where(conv, t_i, t_next)
                    t_vec[interior] = t_i

                roots_all = (1.0 - t_vec[:, None]) * xi_u + t_vec[:, None] * xi_v
                for idx_k in range(ce_idx.size):
                    e_row = int(ce_idx[idx_k])
                    u_id = int(u_ids[idx_k])
                    v_id = int(v_ids[idx_k])
                    precomputed_edge_roots[e_row][(u_id, v_id)] = roots_all[idx_k]
                    precomputed_edge_roots[e_row][(v_id, u_id)] = roots_all[idx_k]

    elem_vol_xi: list[np.ndarray] = []
    elem_vol_w: list[np.ndarray] = []
    elem_vol_sgn: list[np.ndarray] = []

    elem_if_xi: list[np.ndarray] = []
    elem_if_dxi: list[np.ndarray] = []  # (Q_if_e, p_dim, p_dim - 1) tangent vectors d(xi)/d(eta)
    elem_if_w: list[np.ndarray] = []

    safe_pad_xi = tmpl_verts.mean(axis=0)

    for e in range(n_cut):
        x_e = cell_coords_all[e]
        phi_t = phi_tmpl_all[e]
        is_tip_e = bool(is_tip_mask[e]) if is_tip_mask is not None else False
        edge_map_e = precomputed_edge_roots[e]

        eval_psi_xi = None
        if is_crack:
            assert isinstance(level_set, CrackLevelSet)

            def _eval_psi_at_xi(xi_pt: np.ndarray, _xe: np.ndarray = x_e) -> float:
                p_val, _ = ref_element.tabulate(xi_pt[None, :])
                x_pt = p_val[0] @ _xe
                return float(level_set.evaluate_front_host(x_pt[None, :]).ravel()[0])

            eval_psi_xi = _eval_psi_at_xi

        v_xi_parts: list[np.ndarray] = []
        v_w_parts: list[np.ndarray] = []
        v_s_parts: list[np.ndarray] = []

        if_xi_parts: list[np.ndarray] = []
        if_dxi_parts: list[np.ndarray] = []
        if_w_parts: list[np.ndarray] = []

        # Coalesce uncut parent base simplices when n_subrefinements > 0 to keep Q_cut_max compact!
        active_tmpl_simplices: list[np.ndarray] = []
        if n_subrefinements > 0 and not is_crack and children_per_base > 1:
            for b_i in range(base_simplices.shape[0]):
                c_start = b_i * children_per_base
                c_block = tmpl_simplices[c_start : c_start + children_per_base]
                c_phis = phi_t[c_block]
                if np.all(c_phis < 0.0):
                    q_xi, q_w = _map_simplex_quadrature_to_ref(
                        base_verts[base_simplices[b_i]], s_pts, s_wts
                    )
                    v_xi_parts.append(q_xi)
                    v_w_parts.append(q_w)
                    v_s_parts.append(np.full((q_w.shape[0],), -1.0, dtype=np.float64))
                elif np.all(c_phis > 0.0):
                    q_xi, q_w = _map_simplex_quadrature_to_ref(
                        base_verts[base_simplices[b_i]], s_pts, s_wts
                    )
                    v_xi_parts.append(q_xi)
                    v_w_parts.append(q_w)
                    v_s_parts.append(np.full((q_w.shape[0],), 1.0, dtype=np.float64))
                else:
                    active_tmpl_simplices.extend(c_block)
        else:
            active_tmpl_simplices = list(tmpl_simplices)

        for s_conn in active_tmpl_simplices:
            s_pts_ref = tmpl_verts[s_conn]
            s_phis = phi_t[s_conn]

            # Ahead of crack front on a non-tip or tip sub-simplex: check if entire sub-simplex has psi > 0
            if is_crack and psi_tmpl_all is not None:
                s_psis = psi_tmpl_all[e, s_conn]
                if np.all(s_psis > 0.0):
                    # Ahead of crack front: uncut sub-simplex (still clip geometrically or keep whole)
                    sgn_ahead = -1.0 if float(np.mean(s_phis)) < 0.0 else 1.0
                    q_xi, q_w = _map_simplex_quadrature_to_ref(s_pts_ref, s_pts, s_wts)
                    v_xi_parts.append(q_xi)
                    v_w_parts.append(q_w)
                    v_s_parts.append(np.full((q_w.shape[0],), sgn_ahead, dtype=np.float64))
                    continue

            if edge_map_e:
                # Use exact precomputed batched roots via linear interpolation adjusted to match root!
                # Even cleaner: pass a O(1) lookup closure by matching endpoint coordinates in s_pts_ref
                conn_tup = tuple(int(v) for v in s_conn)

                def _lookup_root(
                    xi_a: np.ndarray,
                    xi_b: np.ndarray,
                    _ct: tuple[int, ...] = conn_tup,
                    _pts: np.ndarray = s_pts_ref,
                    _emap: dict[tuple[int, int], np.ndarray] = edge_map_e,
                ) -> np.ndarray | None:
                    ia = -1
                    ib = -1
                    for k_i in range(len(_ct)):
                        if _pts[k_i] is xi_a or np.array_equal(_pts[k_i], xi_a):
                            ia = _ct[k_i]
                        if _pts[k_i] is xi_b or np.array_equal(_pts[k_i], xi_b):
                            ib = _ct[k_i]
                    if ia >= 0 and ib >= 0:
                        return _emap.get((ia, ib))
                    return None

                sub_vols, sub_ifs = clip_fn(s_pts_ref, s_phis, _lookup_root)
            else:
                sub_vols, sub_ifs = clip_fn(s_pts_ref, s_phis, None)

            if is_tip_e and is_crack and eval_psi_xi is not None:
                # Further subdivide volumetric sub-simplices along psi = 0 so quadrature aligns with r = 0!
                refined_vols: list[tuple[np.ndarray, float]] = []
                for sv_pts, sv_sgn in sub_vols:
                    sv_phi_n, _ = ref_element.tabulate(sv_pts)
                    sv_x = sv_phi_n @ x_e
                    sv_psis = level_set.evaluate_front_host(sv_x).ravel()
                    sv_psis = np.where(np.abs(sv_psis) <= float(snap_tol) * h_elems[e], 0.0, sv_psis)
                    sub2, _ = clip_fn(sv_pts, sv_psis, None)
                    for sv2_pts, _ in sub2:
                        refined_vols.append((sv2_pts, sv_sgn))
                sub_vols = refined_vols

            for sv_pts, sv_sgn in sub_vols:
                q_xi, q_w = _map_simplex_quadrature_to_ref(sv_pts, s_pts, s_wts)
                v_xi_parts.append(q_xi)
                v_w_parts.append(q_w)
                v_s_parts.append(np.full((q_w.shape[0],), sv_sgn, dtype=np.float64))

            for sif_pts in sub_ifs:
                active_ifs = [sif_pts]
                if is_crack:
                    assert isinstance(level_set, CrackLevelSet)
                    sif_phi_n, _ = ref_element.tabulate(sif_pts)
                    sif_x = sif_phi_n @ x_e
                    sif_psis = level_set.evaluate_front_host(sif_x).ravel()
                    active_ifs = _clip_interface_simplex_against_psi(
                        sif_pts, sif_psis, None
                    )

                for aif in active_ifs:
                    if p_dim == 1:
                        if_xi_parts.append(aif)  # (1, 1)
                        if_dxi_parts.append(np.zeros((1, 1, 0), dtype=np.float64))
                        if_w_parts.append(if_wts_ref.copy())
                    elif p_dim == 2:
                        # aif: (2, 2); s in [-1, 1] -> xi(s) = 0.5*(1-s)*p0 + 0.5*(1+s)*p1
                        s_col = if_pts_ref[:, 0:1]
                        q_if_xi = 0.5 * (1.0 - s_col) * aif[0:1, :] + 0.5 * (
                            1.0 + s_col
                        ) * aif[1:2, :]
                        dxi_ds = np.broadcast_to(
                            (0.5 * (aif[1] - aif[0]))[None, :, None],
                            (q_if_xi.shape[0], 2, 1),
                        ).copy()
                        if_xi_parts.append(q_if_xi)
                        if_dxi_parts.append(dxi_ds)
                        if_w_parts.append(if_wts_ref.copy())
                    else:
                        # aif: (3, 3); (r, s) on ref triangle
                        r_col = if_pts_ref[:, 0:1]
                        s_col = if_pts_ref[:, 1:2]
                        l0_col = 1.0 - r_col - s_col
                        q_if_xi = (
                            l0_col * aif[0:1, :]
                            + r_col * aif[1:2, :]
                            + s_col * aif[2:3, :]
                        )
                        tang = np.stack([aif[1] - aif[0], aif[2] - aif[0]], axis=-1)  # (3, 2)
                        dxi_drs = np.broadcast_to(
                            tang[None, :, :], (q_if_xi.shape[0], 3, 2)
                        ).copy()
                        if_xi_parts.append(q_if_xi)
                        if_dxi_parts.append(dxi_drs)
                        if_w_parts.append(if_wts_ref.copy())

        if v_xi_parts:
            elem_vol_xi.append(np.vstack(v_xi_parts))
            elem_vol_w.append(np.concatenate(v_w_parts))
            elem_vol_sgn.append(np.concatenate(v_s_parts))
        else:
            elem_vol_xi.append(safe_pad_xi[None, :].copy())
            elem_vol_w.append(np.zeros((1,), dtype=np.float64))
            elem_vol_sgn.append(np.ones((1,), dtype=np.float64))

        if if_xi_parts:
            elem_if_xi.append(np.vstack(if_xi_parts))
            elem_if_dxi.append(np.vstack(if_dxi_parts))
            elem_if_w.append(np.concatenate(if_w_parts))
        else:
            elem_if_xi.append(safe_pad_xi[None, :].copy())
            elem_if_dxi.append(np.zeros((1, p_dim, max(0, p_dim - 1)), dtype=np.float64))
            elem_if_w.append(np.zeros((1,), dtype=np.float64))

    q_vol_max = max(arr.shape[0] for arr in elem_vol_xi)
    q_if_max = max(arr.shape[0] for arr in elem_if_xi)

    xi_vol_pad = np.broadcast_to(safe_pad_xi[None, None, :], (n_cut, q_vol_max, p_dim)).copy()
    w_vol_pad = np.zeros((n_cut, q_vol_max), dtype=np.float64)
    sgn_vol_pad = np.ones((n_cut, q_vol_max), dtype=np.float64)
    mask_vol_pad = np.zeros((n_cut, q_vol_max), dtype=bool)

    for e in range(n_cut):
        m = elem_vol_xi[e].shape[0]
        xi_vol_pad[e, :m, :] = elem_vol_xi[e]
        w_vol_pad[e, :m] = elem_vol_w[e]
        sgn_vol_pad[e, :m] = elem_vol_sgn[e]
        mask_vol_pad[e, :m] = elem_vol_w[e] > 0.0

    phi_vol_np, dphi_vol_np = ref_element.tabulate(xi_vol_pad.reshape(-1, p_dim))
    phi_vol_np = phi_vol_np.reshape(n_cut, q_vol_max, n_nodes)
    dphi_vol_np = dphi_vol_np.reshape(n_cut, q_vol_max, n_nodes, p_dim)

    dphi_dx_v, JxW_v, det_J_v, x_q_v, vols_v, inv_J_v = _compute_geometry_numpy(
        verts_np, cells_np, phi_vol_np, dphi_vol_np, w_vol_pad, p_dim
    )
    vol_neg_np = np.sum(np.where(sgn_vol_pad < 0.0, JxW_v, 0.0), axis=1)
    vol_pos_np = np.sum(np.where(sgn_vol_pad > 0.0, JxW_v, 0.0), axis=1)

    # Embedded interface geometry in fast host float64 NumPy
    xi_if_pad = np.broadcast_to(safe_pad_xi[None, None, :], (n_cut, q_if_max, p_dim)).copy()
    dxi_if_pad = np.zeros((n_cut, q_if_max, p_dim, max(0, p_dim - 1)), dtype=np.float64)
    w_if_pad = np.zeros((n_cut, q_if_max), dtype=np.float64)
    mask_if_pad = np.zeros((n_cut, q_if_max), dtype=bool)
    for e in range(n_cut):
        m = elem_if_xi[e].shape[0]
        xi_if_pad[e, :m, :] = elem_if_xi[e]
        dxi_if_pad[e, :m] = elem_if_dxi[e]
        w_if_pad[e, :m] = elem_if_w[e]
        mask_if_pad[e, :m] = elem_if_w[e] > 0.0

    phi_if_np, dphi_if_np = ref_element.tabulate(xi_if_pad.reshape(-1, p_dim))
    phi_if_np = phi_if_np.reshape(n_cut, q_if_max, n_nodes)
    dphi_if_np = dphi_if_np.reshape(n_cut, q_if_max, n_nodes, p_dim)

    dphi_dx_if, _, _, x_if_np, _, _ = _compute_geometry_numpy(
        verts_np, cells_np, phi_if_np, dphi_if_np, np.ones((n_cut, q_if_max), dtype=np.float64), p_dim
    )
    J_if_np = np.einsum("end,eqnp->eqpd", cell_coords_all, dphi_if_np)

    with jax.ensure_compile_time_eval():
        x_if_jax = jnp.asarray(x_if_np, dtype=jnp.float64)
        grad_phi_if_np = np.asarray(level_set.unit_normal(x_if_jax), dtype=np.float64)

        if p_dim == 1:
            dsW_if_np = w_if_pad
            normals_if_np = grad_phi_if_np
        elif p_dim == 2:
            dxi_s = dxi_if_pad[:, :, :, 0]
            tang = np.einsum("eqp,eqpd->eqd", dxi_s, J_if_np)
            ds = np.linalg.norm(tang, axis=-1)
            dsW_if_np = ds * w_if_pad
            if dim == 2:
                n_raw = np.stack([tang[..., 1], -tang[..., 0]], axis=-1)
                safe_ds = np.where(ds > 1e-30, ds, 1.0)[..., None]
                n_unit = np.where(ds[..., None] > 1e-30, n_raw / safe_ds, grad_phi_if_np)
                flip = np.where(
                    np.sum(n_unit * grad_phi_if_np, axis=-1, keepdims=True) < 0.0, -1.0, 1.0
                )
                normals_if_np = n_unit * flip
            else:
                normals_if_np = grad_phi_if_np
        else:
            dxi_r = dxi_if_pad[:, :, :, 0]
            dxi_s = dxi_if_pad[:, :, :, 1]
            t_r = np.einsum("eqp,eqpd->eqd", dxi_r, J_if_np)
            t_s = np.einsum("eqp,eqpd->eqd", dxi_s, J_if_np)
            n_raw = np.cross(t_r, t_s)
            ds = np.linalg.norm(n_raw, axis=-1)
            dsW_if_np = ds * w_if_pad
            safe_ds = np.where(ds > 1e-30, ds, 1.0)[..., None]
            n_unit = np.where(ds[..., None] > 1e-30, n_raw / safe_ds, grad_phi_if_np)
            flip = np.where(
                np.sum(n_unit * grad_phi_if_np, axis=-1, keepdims=True) < 0.0, -1.0, 1.0
            )
            normals_if_np = n_unit * flip

        geom_vol = ElementGeometry(
            phi=jnp.asarray(phi_vol_np, dtype=jnp.float64),
            dphi_dx=jnp.asarray(dphi_dx_v, dtype=jnp.float64),
            JxW=jnp.asarray(JxW_v, dtype=jnp.float64),
            det_J=jnp.asarray(det_J_v, dtype=jnp.float64),
            x_q=jnp.asarray(x_q_v, dtype=jnp.float64),
            element_volumes=jnp.asarray(vols_v, dtype=jnp.float64),
            inv_J=jnp.asarray(inv_J_v, dtype=jnp.float64),
        )
        if_quad = InterfaceQuadrature(
            xi_q=jnp.asarray(xi_if_pad, dtype=jnp.float64),
            x_q=x_if_jax,
            dsW=jnp.asarray(dsW_if_np, dtype=jnp.float64),
            normals=jnp.asarray(normals_if_np, dtype=jnp.float64),
            phi_ref=jnp.asarray(phi_if_np, dtype=jnp.float64),
            dphi_dx=jnp.asarray(dphi_dx_if, dtype=jnp.float64),
            valid_mask=jnp.asarray(mask_if_pad, dtype=jnp.bool_),
        )

        return CutElementQuadrature(
            geometry=geom_vol,
            xi_q=jnp.asarray(xi_vol_pad, dtype=jnp.float64),
            weights_ref=jnp.asarray(w_vol_pad, dtype=jnp.float64),
            side_sign=jnp.asarray(sgn_vol_pad, dtype=jnp.float64),
            valid_mask=jnp.asarray(mask_vol_pad, dtype=jnp.bool_),
            vol_neg=jnp.asarray(vol_neg_np, dtype=jnp.float64),
            vol_pos=jnp.asarray(vol_pos_np, dtype=jnp.float64),
            interface=if_quad,
        )
