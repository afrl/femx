"""First-principles Lagrange reference elements (arbitrary degree p >= 1) in 1D, 2D, and 3D."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Callable

import numpy as np
from scipy.special import roots_jacobi


class CellType(Enum):
    """Supported finite element cell topologies."""

    INTERVAL = "interval"
    TRIANGLE = "triangle"
    QUAD = "quad"
    TETRAHEDRON = "tetrahedron"
    HEXAHEDRON = "hexahedron"

    @property
    def topological_dim(self) -> int:
        return {
            CellType.INTERVAL: 1,
            CellType.TRIANGLE: 2,
            CellType.QUAD: 2,
            CellType.TETRAHEDRON: 3,
            CellType.HEXAHEDRON: 3,
        }[self]

    @property
    def facet_cell_type(self) -> CellType | None:
        return {
            CellType.INTERVAL: None,
            CellType.TRIANGLE: CellType.INTERVAL,
            CellType.QUAD: CellType.INTERVAL,
            CellType.TETRAHEDRON: CellType.TRIANGLE,
            CellType.HEXAHEDRON: CellType.QUAD,
        }[self]

    @property
    def n_vertices(self) -> int:
        return {
            CellType.INTERVAL: 2,
            CellType.TRIANGLE: 3,
            CellType.QUAD: 4,
            CellType.TETRAHEDRON: 4,
            CellType.HEXAHEDRON: 8,
        }[self]


_TabulatorFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class ReferenceElement:
    """Isoparametric Lagrange reference finite element.

    Node orderings follow standard VTK/Gmsh counter-clockwise conventions.
    Each tuple in ``facet_local_nodes`` lists local node indices on that facet
    oriented outward in exact ``get_reference_element(facet_cell_type, degree)``
    node order.
    """

    cell_type: CellType
    degree: int
    n_nodes: int
    parametric_dim: int
    reference_nodes: np.ndarray
    facet_local_nodes: tuple[tuple[int, ...], ...]
    _tabulator: _TabulatorFn
    edge_local_nodes: tuple[tuple[int, ...], ...] = ()
    face_interior_local_nodes: tuple[tuple[int, ...], ...] = ()
    cell_interior_local_nodes: tuple[int, ...] = ()

    def tabulate(self, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate shape functions and parametric derivatives at ``xi``.

        Parameters
        ----------
        xi : array-like of shape (Q, P)
            Reference coordinates (1D ``(Q,)`` is accepted for ``INTERVAL``).

        Returns
        -------
        phi : np.ndarray of shape (Q, N), dtype float64
            Basis function values at each point.
        dphi_dxi : np.ndarray of shape (Q, N, P), dtype float64
            Parametric derivatives ``d(phi_a) / d(xi_p)``.
        """
        pts = np.asarray(xi, dtype=np.float64)
        if pts.ndim == 1 and self.parametric_dim == 1:
            pts = pts[:, None]
        if pts.ndim != 2 or pts.shape[1] != self.parametric_dim:
            raise ValueError(
                f"Expected xi with shape (Q, {self.parametric_dim}) for "
                f"{self.cell_type.value}, got {pts.shape}."
            )
        return self._tabulator(pts)

    def default_quadrature_degree(self) -> int:
        """Return polynomial degree for exact mass and stiffness integration."""
        return max(1, 2 * self.degree)


# ---------------------------------------------------------------------------
# 1D helper basis functions on [-1, 1]
# ---------------------------------------------------------------------------


def _lagrange_1d_p1(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1D P1 basis at nodes [-1, +1]; returns shapes (Q, 2), (Q, 2)."""
    phi = np.stack([0.5 * (1.0 - t), 0.5 * (1.0 + t)], axis=-1)
    dphi = np.broadcast_to(np.array([-0.5, 0.5], dtype=np.float64), phi.shape).copy()
    return phi, dphi


def _lagrange_1d_p2(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1D P2 basis at VTK nodes [-1, +1, 0]; returns shapes (Q, 3), (Q, 3)."""
    phi = np.stack([0.5 * t * (t - 1.0), 0.5 * t * (t + 1.0), 1.0 - t * t], axis=-1)
    dphi = np.stack([t - 0.5, t + 0.5, -2.0 * t], axis=-1)
    return phi, dphi


# ---------------------------------------------------------------------------
# Element tabulators
# ---------------------------------------------------------------------------


def _tabulate_interval_p1(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    phi, dphi = _lagrange_1d_p1(xi[:, 0])
    return phi, dphi[:, :, None]


def _tabulate_interval_p2(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    phi, dphi = _lagrange_1d_p2(xi[:, 0])
    return phi, dphi[:, :, None]


def _tabulate_triangle_p1(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r, s = xi[:, 0], xi[:, 1]
    l0 = 1.0 - r - s
    phi = np.stack([l0, r, s], axis=-1)
    dphi_single = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    dphi = np.broadcast_to(dphi_single, (xi.shape[0], 3, 2)).copy()
    return phi, dphi


def _tabulate_triangle_p2(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r, s = xi[:, 0], xi[:, 1]
    l0, l1, l2 = 1.0 - r - s, r, s
    g0 = np.array([-1.0, -1.0], dtype=np.float64)
    g1 = np.array([1.0, 0.0], dtype=np.float64)
    g2 = np.array([0.0, 1.0], dtype=np.float64)

    phi = np.stack(
        [
            l0 * (2.0 * l0 - 1.0),
            l1 * (2.0 * l1 - 1.0),
            l2 * (2.0 * l2 - 1.0),
            4.0 * l0 * l1,
            4.0 * l1 * l2,
            4.0 * l2 * l0,
        ],
        axis=-1,
    )
    dphi = np.stack(
        [
            (4.0 * l0 - 1.0)[:, None] * g0,
            (4.0 * l1 - 1.0)[:, None] * g1,
            (4.0 * l2 - 1.0)[:, None] * g2,
            4.0 * (l1[:, None] * g0 + l0[:, None] * g1),
            4.0 * (l2[:, None] * g1 + l1[:, None] * g2),
            4.0 * (l0[:, None] * g2 + l2[:, None] * g0),
        ],
        axis=1,
    )
    return phi, dphi


# VTK QUAD Q1 node index mapping into 1D P1 indices (0=-1, 1=+1)
_QUAD_P1_IX = np.array([0, 1, 1, 0], dtype=np.intp)
_QUAD_P1_IY = np.array([0, 0, 1, 1], dtype=np.intp)

# VTK QUAD Q2 node index mapping into 1D P2 indices (0=-1, 1=+1, 2=0)
_QUAD_P2_IX = np.array([0, 1, 1, 0, 2, 1, 2, 0, 2], dtype=np.intp)
_QUAD_P2_IY = np.array([0, 0, 1, 1, 0, 2, 1, 2, 2], dtype=np.intp)


def _tabulate_quad_p1(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    px, dpx = _lagrange_1d_p1(xi[:, 0])
    py, dpy = _lagrange_1d_p1(xi[:, 1])
    phi = px[:, _QUAD_P1_IX] * py[:, _QUAD_P1_IY]
    dphi_dx = dpx[:, _QUAD_P1_IX] * py[:, _QUAD_P1_IY]
    dphi_dy = px[:, _QUAD_P1_IX] * dpy[:, _QUAD_P1_IY]
    return phi, np.stack([dphi_dx, dphi_dy], axis=-1)


def _tabulate_quad_p2(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    px, dpx = _lagrange_1d_p2(xi[:, 0])
    py, dpy = _lagrange_1d_p2(xi[:, 1])
    phi = px[:, _QUAD_P2_IX] * py[:, _QUAD_P2_IY]
    dphi_dx = dpx[:, _QUAD_P2_IX] * py[:, _QUAD_P2_IY]
    dphi_dy = px[:, _QUAD_P2_IX] * dpy[:, _QUAD_P2_IY]
    return phi, np.stack([dphi_dx, dphi_dy], axis=-1)


def _tabulate_tet_p1(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r, s, t = xi[:, 0], xi[:, 1], xi[:, 2]
    l0 = 1.0 - r - s - t
    phi = np.stack([l0, r, s, t], axis=-1)
    dphi_single = np.array(
        [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dphi = np.broadcast_to(dphi_single, (xi.shape[0], 4, 3)).copy()
    return phi, dphi


# VTK_QUADRATIC_TETRA edge midpoint pairs (nodes 4..9)
_TET_P2_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))


def _tabulate_tet_p2(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r, s, t = xi[:, 0], xi[:, 1], xi[:, 2]
    L = [1.0 - r - s - t, r, s, t]
    G = [
        np.array([-1.0, -1.0, -1.0], dtype=np.float64),
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    ]

    phi_list = [li * (2.0 * li - 1.0) for li in L]
    dphi_list = [(4.0 * li - 1.0)[:, None] * gi for li, gi in zip(L, G)]

    for a, b in _TET_P2_EDGES:
        phi_list.append(4.0 * L[a] * L[b])
        dphi_list.append(4.0 * (L[b][:, None] * G[a] + L[a][:, None] * G[b]))

    return np.stack(phi_list, axis=-1), np.stack(dphi_list, axis=1)


# VTK_HEXAHEDRON Q1 node index mapping into 1D P1 indices (0=-1, 1=+1)
_HEX_P1_IX = np.array([0, 1, 1, 0, 0, 1, 1, 0], dtype=np.intp)
_HEX_P1_IY = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.intp)
_HEX_P1_IZ = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.intp)

# VTK_TRIQUADRATIC_HEXAHEDRON Q2 node index mapping into 1D P2 indices (0=-1, 1=+1, 2=0)
# 0..7: corners
# 8..11: bottom edges (0-1, 1-2, 2-3, 3-0)
# 12..15: top edges (4-5, 5-6, 6-7, 7-4)
# 16..19: vertical edges (0-4, 1-5, 2-6, 3-7)
# 20..25: face centers (-x, +x, -y, +y, -z, +z)
# 26: cell center
_HEX_P2_IX = np.array(
    [
        0, 1, 1, 0, 0, 1, 1, 0,
        2, 1, 2, 0,
        2, 1, 2, 0,
        0, 1, 1, 0,
        0, 1, 2, 2, 2, 2,
        2,
    ],
    dtype=np.intp,
)
_HEX_P2_IY = np.array(
    [
        0, 0, 1, 1, 0, 0, 1, 1,
        0, 2, 1, 2,
        0, 2, 1, 2,
        0, 0, 1, 1,
        2, 2, 0, 1, 2, 2,
        2,
    ],
    dtype=np.intp,
)
_HEX_P2_IZ = np.array(
    [
        0, 0, 0, 0, 1, 1, 1, 1,
        0, 0, 0, 0,
        1, 1, 1, 1,
        2, 2, 2, 2,
        2, 2, 2, 2, 0, 1,
        2,
    ],
    dtype=np.intp,
)


def _tabulate_hex_p1(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    px, dpx = _lagrange_1d_p1(xi[:, 0])
    py, dpy = _lagrange_1d_p1(xi[:, 1])
    pz, dpz = _lagrange_1d_p1(xi[:, 2])
    phi = px[:, _HEX_P1_IX] * py[:, _HEX_P1_IY] * pz[:, _HEX_P1_IZ]
    dphi_dx = dpx[:, _HEX_P1_IX] * py[:, _HEX_P1_IY] * pz[:, _HEX_P1_IZ]
    dphi_dy = px[:, _HEX_P1_IX] * dpy[:, _HEX_P1_IY] * pz[:, _HEX_P1_IZ]
    dphi_dz = px[:, _HEX_P1_IX] * py[:, _HEX_P1_IY] * dpz[:, _HEX_P1_IZ]
    return phi, np.stack([dphi_dx, dphi_dy, dphi_dz], axis=-1)


def _tabulate_hex_p2(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    px, dpx = _lagrange_1d_p2(xi[:, 0])
    py, dpy = _lagrange_1d_p2(xi[:, 1])
    pz, dpz = _lagrange_1d_p2(xi[:, 2])
    phi = px[:, _HEX_P2_IX] * py[:, _HEX_P2_IY] * pz[:, _HEX_P2_IZ]
    dphi_dx = dpx[:, _HEX_P2_IX] * py[:, _HEX_P2_IY] * pz[:, _HEX_P2_IZ]
    dphi_dy = px[:, _HEX_P2_IX] * dpy[:, _HEX_P2_IY] * pz[:, _HEX_P2_IZ]
    dphi_dz = px[:, _HEX_P2_IX] * py[:, _HEX_P2_IY] * dpz[:, _HEX_P2_IZ]
    return phi, np.stack([dphi_dx, dphi_dy, dphi_dz], axis=-1)


# ---------------------------------------------------------------------------
# Arbitrary-order (p >= 1) GLL & Homogenized Jacobi PKD Polynomial Machinery
# ---------------------------------------------------------------------------

_NODES_1D_P1 = np.array([-1.0, 1.0], dtype=np.float64)
_NODES_1D_P2 = np.array([-1.0, 1.0, 0.0], dtype=np.float64)

_HEX_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
_HEX_FACE_QUADS: tuple[tuple[int, int, int, int], ...] = (
    (3, 0, 4, 7),
    (1, 2, 6, 5),
    (0, 1, 5, 4),
    (2, 3, 7, 6),
    (0, 3, 2, 1),
    (4, 5, 6, 7),
)
_HEX_OUTWARD_FACES: tuple[tuple[int, int, int, int], ...] = (
    (0, 3, 2, 1),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)
_TET_OUTWARD_FACES: tuple[tuple[int, int, int], ...] = (
    (0, 2, 1),
    (0, 1, 3),
    (1, 2, 3),
    (0, 3, 2),
)


def _readonly(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    a.setflags(write=False)
    return a


_GLL_1D_CACHE: dict[int, np.ndarray] = {
    1: _readonly(_NODES_1D_P1),
    2: _readonly(_NODES_1D_P2),
}


def _gll_nodes_1d(degree: int) -> np.ndarray:
    """Return 1D GLL master nodes ``[-1, +1, tau_1, ..., tau_{p-1}]`` in ``float64``."""
    p = int(degree)
    if p < 1:
        raise ValueError(f"Polynomial degree must be >= 1, got {degree}.")
    cached = _GLL_1D_CACHE.get(p)
    if cached is not None:
        return cached
    pts_int, _ = roots_jacobi(p - 1, 1.0, 1.0)
    pts_int = np.asarray(pts_int, dtype=np.float64)
    pts_int = 0.5 * (pts_int - pts_int[::-1])
    if (p - 1) % 2 == 1:
        pts_int[(p - 1) // 2] = 0.0
    out = _readonly(np.concatenate(([-1.0, 1.0], pts_int)))
    _GLL_1D_CACHE[p] = out
    return out


def _eval_orthonormal_legendre_1d_np(
    t: np.ndarray, degree: int
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate normalized 1D Legendre polynomials and derivatives up to ``degree``."""
    p = int(degree)
    q = t.shape[0]
    P = np.empty((q, p + 1), dtype=np.float64)
    dP = np.empty((q, p + 1), dtype=np.float64)
    P[:, 0] = 1.0
    dP[:, 0] = 0.0
    if p >= 1:
        P[:, 1] = t
        dP[:, 1] = 1.0
    for k in range(2, p + 1):
        c1 = (2.0 * k - 1.0) / k
        c2 = (k - 1.0) / k
        P[:, k] = c1 * t * P[:, k - 1] - c2 * P[:, k - 2]
        dP[:, k] = c1 * (P[:, k - 1] + t * dP[:, k - 1]) - c2 * dP[:, k - 2]
    scales = np.sqrt((2.0 * np.arange(p + 1, dtype=np.float64) + 1.0) * 0.5)
    return P * scales[None, :], dP * scales[None, :]


def _accurate_inv(V: np.ndarray) -> np.ndarray:
    """Compute refined matrix inverse ``V^{-1}`` via ``np.linalg.inv`` + Newton-Schulz."""
    C = np.linalg.inv(V)
    eye = np.eye(V.shape[0], dtype=np.float64)
    C = C + C @ (eye - V @ C)
    return _readonly(C)


_VINV_1D_CACHE: dict[int, np.ndarray] = {}


def _get_1d_vandermonde_inv(degree: int) -> np.ndarray:
    p = int(degree)
    cached = _VINV_1D_CACHE.get(p)
    if cached is not None:
        return cached
    nodes = _gll_nodes_1d(p)
    V, _ = _eval_orthonormal_legendre_1d_np(nodes, p)
    C = _accurate_inv(V)
    _VINV_1D_CACHE[p] = C
    return C


def _lagrange_1d_general_np(t: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    if degree == 1:
        return _lagrange_1d_p1(t)
    if degree == 2:
        return _lagrange_1d_p2(t)
    C = _get_1d_vandermonde_inv(degree)
    V, dV = _eval_orthonormal_legendre_1d_np(t, degree)
    return V @ C, dV @ C


def _interp_1d_slot(c0: int, c1: int, step_k: int, p: int) -> int:
    if c0 == c1:
        return c0
    if c0 == 0 and c1 == 1:
        return 1 + step_k
    return 1 + (p - step_k)


_QUAD_IDX_CACHE: dict[
    int,
    tuple[
        np.ndarray,
        np.ndarray,
        tuple[tuple[int, ...], ...],
        tuple[tuple[int, ...], ...],
        tuple[int, ...],
    ],
] = {}


def _get_quad_node_indices(
    degree: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
]:
    p = int(degree)
    cached = _QUAD_IDX_CACHE.get(p)
    if cached is not None:
        return cached
    ix: list[int] = [0, 1, 1, 0]
    iy: list[int] = [0, 0, 1, 1]
    corner_ij = ((0, 0), (1, 0), (1, 1), (0, 1))
    edges = ((0, 1), (1, 2), (2, 3), (3, 0))
    edge_local: list[tuple[int, ...]] = []
    for c0, c1 in edges:
        start = len(ix)
        for k in range(1, p):
            ix.append(_interp_1d_slot(corner_ij[c0][0], corner_ij[c1][0], k, p))
            iy.append(_interp_1d_slot(corner_ij[c0][1], corner_ij[c1][1], k, p))
        edge_local.append(tuple(range(start, len(ix))))
    int_start = len(ix)
    for i in range(1, p):
        for j in range(1, p):
            ix.append(1 + i)
            iy.append(1 + j)
    cell_int = tuple(range(int_start, len(ix)))
    facet_local = tuple(
        (f, (f + 1) % 4, *edge_local[f]) for f in range(4)
    )
    res = (
        np.asarray(ix, dtype=np.intp),
        np.asarray(iy, dtype=np.intp),
        tuple(edge_local),
        facet_local,
        cell_int,
    )
    _QUAD_IDX_CACHE[p] = res
    return res


_HEX_IDX_CACHE: dict[
    int,
    tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        tuple[tuple[int, ...], ...],
        tuple[tuple[int, ...], ...],
        tuple[tuple[int, ...], ...],
        tuple[int, ...],
    ],
] = {}


def _get_hex_node_indices(
    degree: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
]:
    p = int(degree)
    cached = _HEX_IDX_CACHE.get(p)
    if cached is not None:
        return cached
    corner_ijk = (
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    )
    ix: list[int] = [c[0] for c in corner_ijk]
    iy: list[int] = [c[1] for c in corner_ijk]
    iz: list[int] = [c[2] for c in corner_ijk]

    edge_local: list[tuple[int, ...]] = []
    edge_lookup: dict[tuple[int, int], tuple[int, ...]] = {}
    for c0, c1 in _HEX_EDGES:
        start = len(ix)
        for k in range(1, p):
            ix.append(_interp_1d_slot(corner_ijk[c0][0], corner_ijk[c1][0], k, p))
            iy.append(_interp_1d_slot(corner_ijk[c0][1], corner_ijk[c1][1], k, p))
            iz.append(_interp_1d_slot(corner_ijk[c0][2], corner_ijk[c1][2], k, p))
        enodes = tuple(range(start, len(ix)))
        edge_local.append(enodes)
        edge_lookup[(c0, c1)] = enodes
        edge_lookup[(c1, c0)] = enodes[::-1]

    fq_interior: dict[tuple[int, int, int, int], tuple[int, ...]] = {}
    for fq in _HEX_FACE_QUADS:
        c0, c1, _, c3 = fq
        start = len(ix)
        for a in range(1, p):
            for b in range(1, p):
                coords_3: list[int] = []
                for d in range(3):
                    if corner_ijk[c1][d] != corner_ijk[c0][d]:
                        coords_3.append(_interp_1d_slot(corner_ijk[c0][d], corner_ijk[c1][d], a, p))
                    elif corner_ijk[c3][d] != corner_ijk[c0][d]:
                        coords_3.append(_interp_1d_slot(corner_ijk[c0][d], corner_ijk[c3][d], b, p))
                    else:
                        coords_3.append(corner_ijk[c0][d])
                ix.append(coords_3[0])
                iy.append(coords_3[1])
                iz.append(coords_3[2])
        fq_interior[fq] = tuple(range(start, len(ix)))

    int_start = len(ix)
    for i in range(1, p):
        for j in range(1, p):
            for k in range(1, p):
                ix.append(1 + i)
                iy.append(1 + j)
                iz.append(1 + k)
    cell_int = tuple(range(int_start, len(ix)))

    facet_local: list[tuple[int, ...]] = []
    face_int_outward: list[tuple[int, ...]] = []
    for fq in _HEX_OUTWARD_FACES:
        c0, c1, c2, c3 = fq
        f_int = fq_interior[fq]
        face_int_outward.append(f_int)
        facet_local.append(
            (
                c0, c1, c2, c3,
                *edge_lookup[(c0, c1)],
                *edge_lookup[(c1, c2)],
                *edge_lookup[(c2, c3)],
                *edge_lookup[(c3, c0)],
                *f_int,
            )
        )

    res = (
        np.asarray(ix, dtype=np.intp),
        np.asarray(iy, dtype=np.intp),
        np.asarray(iz, dtype=np.intp),
        tuple(edge_local),
        tuple(facet_local),
        tuple(face_int_outward),
        cell_int,
    )
    _HEX_IDX_CACHE[p] = res
    return res


def _homogenized_jacobi_coeffs(
    max_deg: int, alpha: int, beta: int = 0
) -> tuple[tuple[float, float, float], ...]:
    """Return recurrence coefficients ``(ka_n, kb_n, kc_n)`` for ``n = 1 .. max_deg - 1``
    computing ``P_hat_{n+1}(a, b) = (ka_n*a + kb_n*b)*P_hat_n - kc_n*b^2*P_hat_{n-1}``
    where ``P_hat_n(a, b) = b^n P_n^{(alpha, beta)}(a / b)``.
    """
    al = float(alpha)
    be = float(beta)
    coeffs: list[tuple[float, float, float]] = []
    for n in range(1, int(max_deg)):
        nf = float(n)
        s = 2.0 * nf + al + be
        denom = 2.0 * (nf + 1.0) * (nf + al + be + 1.0) * s
        ka = s * (s + 1.0) * (s + 2.0) / denom
        kb = (s + 1.0) * (al * al - be * be) / denom
        kc = 2.0 * (nf + al) * (nf + be) * (s + 2.0) / denom
        coeffs.append((ka, kb, kc))
    return tuple(coeffs)


def _eval_homogenized_jacobi_np(
    a: np.ndarray, b: np.ndarray, max_deg: int, alpha: int, beta: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate ``P_hat_n^{(alpha, beta)}(a, b)`` and partials ``(dP/da, dP/db)`` for ``0..max_deg``."""
    m = int(max_deg)
    q = a.shape[0]
    P = np.empty((q, m + 1), dtype=np.float64)
    dPa = np.empty((q, m + 1), dtype=np.float64)
    dPb = np.empty((q, m + 1), dtype=np.float64)
    P[:, 0] = 1.0
    dPa[:, 0] = 0.0
    dPb[:, 0] = 0.0
    if m >= 1:
        c_a = 0.5 * (alpha + beta + 2.0)
        c_b = 0.5 * (alpha - beta)
        P[:, 1] = c_a * a + c_b * b
        dPa[:, 1] = c_a
        dPb[:, 1] = c_b
    b2 = b * b
    for idx, (ka, kb, kc) in enumerate(_homogenized_jacobi_coeffs(m, alpha, beta), start=1):
        lin = ka * a + kb * b
        P[:, idx + 1] = lin * P[:, idx] - kc * b2 * P[:, idx - 1]
        dPa[:, idx + 1] = ka * P[:, idx] + lin * dPa[:, idx] - kc * b2 * dPa[:, idx - 1]
        dPb[:, idx + 1] = (
            kb * P[:, idx]
            + lin * dPb[:, idx]
            - 2.0 * kc * b * P[:, idx - 1]
            - kc * b2 * dPb[:, idx - 1]
        )
    return P, dPa, dPb


def _eval_pkd_triangle_np(xi: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Division-free orthonormal PKD basis & gradients on reference triangle."""
    p = int(degree)
    r = xi[:, 0]
    s = xi[:, 1]
    q = r.shape[0]
    n_modes = (p + 1) * (p + 2) // 2

    a1 = 2.0 * r + s - 1.0
    b1 = 1.0 - s
    a2 = 2.0 * s - 1.0
    ones = np.ones_like(s)

    P1, dP1_da, dP1_db = _eval_homogenized_jacobi_np(a1, b1, p, 0, 0)
    # Chain rule for f(r, s) = P1(2r + s - 1, 1 - s):
    dP1_dr = 2.0 * dP1_da
    dP1_ds = dP1_da - dP1_db

    V = np.empty((q, n_modes), dtype=np.float64)
    dV = np.empty((q, n_modes, 2), dtype=np.float64)
    col = 0
    for i in range(p + 1):
        max_j = p - i
        P2, dP2_da, _ = _eval_homogenized_jacobi_np(a2, ones, max_j, 2 * i + 1, 0)
        dP2_ds = 2.0 * dP2_da
        p1_i = P1[:, i]
        dp1_r = dP1_dr[:, i]
        dp1_s = dP1_ds[:, i]
        for j in range(max_j + 1):
            norm = math.sqrt(2.0 * (2 * i + 1) * (i + j + 1))
            p2_j = P2[:, j]
            V[:, col] = norm * p1_i * p2_j
            dV[:, col, 0] = norm * dp1_r * p2_j
            dV[:, col, 1] = norm * (dp1_s * p2_j + p1_i * dP2_ds[:, j])
            col += 1
    return V, dV


def _eval_pkd_tet_np(xi: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Division-free orthonormal PKD basis & gradients on reference tetrahedron."""
    p = int(degree)
    r = xi[:, 0]
    s = xi[:, 1]
    t = xi[:, 2]
    q = r.shape[0]
    n_modes = (p + 1) * (p + 2) * (p + 3) // 6

    a1 = 2.0 * r + s + t - 1.0
    b1 = 1.0 - s - t
    a2 = 2.0 * s + t - 1.0
    b2 = 1.0 - t
    a3 = 2.0 * t - 1.0
    ones = np.ones_like(t)

    P1, dP1_da, dP1_db = _eval_homogenized_jacobi_np(a1, b1, p, 0, 0)
    dP1_dr = 2.0 * dP1_da
    dP1_ds = dP1_da - dP1_db
    dP1_dt = dP1_da - dP1_db

    V = np.empty((q, n_modes), dtype=np.float64)
    dV = np.empty((q, n_modes, 3), dtype=np.float64)
    col = 0
    for i in range(p + 1):
        max_jk = p - i
        P2, dP2_da, dP2_db = _eval_homogenized_jacobi_np(a2, b2, max_jk, 2 * i + 1, 0)
        dP2_ds = 2.0 * dP2_da
        dP2_dt = dP2_da - dP2_db

        p1_i = P1[:, i]
        dp1_r = dP1_dr[:, i]
        dp1_s = dP1_ds[:, i]
        dp1_t = dP1_dt[:, i]

        for j in range(max_jk + 1):
            max_k = max_jk - j
            P3, dP3_da, _ = _eval_homogenized_jacobi_np(a3, ones, max_k, 2 * i + 2 * j + 2, 0)
            dP3_dt = 2.0 * dP3_da

            p2_j = P2[:, j]
            dp2_s = dP2_ds[:, j]
            dp2_t = dP2_dt[:, j]
            p12 = p1_i * p2_j

            for k in range(max_k + 1):
                norm = math.sqrt(2.0 * (2 * i + 1) * (i + j + 1) * (2 * i + 2 * j + 2 * k + 3))
                p3_k = P3[:, k]
                dp3_t = dP3_dt[:, k]
                V[:, col] = norm * p12 * p3_k
                dV[:, col, 0] = norm * dp1_r * p2_j * p3_k
                dV[:, col, 1] = norm * (dp1_s * p2_j + p1_i * dp2_s) * p3_k
                dV[:, col, 2] = norm * (
                    (dp1_t * p2_j + p1_i * dp2_t) * p3_k + p12 * dp3_t
                )
                col += 1
    return V, dV


def _gll_weights_01(degree: int) -> np.ndarray:
    """Return ``g_0 .. g_p`` in ``[0, 1]`` where ``g_m = (1 + tau_m) / 2``."""
    s = _gll_nodes_1d(degree)
    # s = [-1, +1, tau_1, ..., tau_{p-1}]
    tau_sorted = np.concatenate(([s[0]], s[2:], [s[1]]))
    g = 0.5 * (1.0 + tau_sorted)
    g[0] = 0.0
    g[-1] = 1.0
    return g


def _build_triangle_nodes_and_topology(
    degree: int,
) -> tuple[
    np.ndarray,
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
]:
    p = int(degree)
    g = _gll_weights_01(p)
    multi_indices: list[tuple[int, int, int]] = [
        (p, 0, 0),
        (0, p, 0),
        (0, 0, p),
    ]
    edges = ((0, 1), (1, 2), (2, 0))
    edge_local: list[tuple[int, ...]] = []
    for c0, c1 in edges:
        start = len(multi_indices)
        for k in range(1, p):
            mi = [0, 0, 0]
            mi[c0] = p - k
            mi[c1] = k
            multi_indices.append((mi[0], mi[1], mi[2]))
        edge_local.append(tuple(range(start, len(multi_indices))))

    int_start = len(multi_indices)
    for i1 in range(1, p - 1):
        for i2 in range(1, p - i1):
            i0 = p - i1 - i2
            multi_indices.append((i0, i1, i2))
    cell_int = tuple(range(int_start, len(multi_indices)))

    coords = np.empty((len(multi_indices), 2), dtype=np.float64)
    for idx, (i0, i1, i2) in enumerate(multi_indices):
        w0, w1, w2 = g[i0], g[i1], g[i2]
        denom = w0 + w1 + w2
        coords[idx, 0] = w1 / denom
        coords[idx, 1] = w2 / denom

    facet_local = tuple(
        (c0, c1, *edge_local[f]) for f, (c0, c1) in enumerate(edges)
    )
    return _readonly(coords), tuple(edge_local), facet_local, cell_int


def _build_tet_nodes_and_topology(
    degree: int,
) -> tuple[
    np.ndarray,
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
]:
    p = int(degree)
    g = _gll_weights_01(p)
    multi_indices: list[tuple[int, int, int, int]] = [
        (p, 0, 0, 0),
        (0, p, 0, 0),
        (0, 0, p, 0),
        (0, 0, 0, p),
    ]
    edge_local: list[tuple[int, ...]] = []
    edge_lookup: dict[tuple[int, int], tuple[int, ...]] = {}
    for c0, c1 in _TET_P2_EDGES:
        start = len(multi_indices)
        for k in range(1, p):
            mi = [0, 0, 0, 0]
            mi[c0] = p - k
            mi[c1] = k
            multi_indices.append((mi[0], mi[1], mi[2], mi[3]))
        enodes = tuple(range(start, len(multi_indices)))
        edge_local.append(enodes)
        edge_lookup[(c0, c1)] = enodes
        edge_lookup[(c1, c0)] = enodes[::-1]

    face_int_local: list[tuple[int, ...]] = []
    for c0, c1, c2 in _TET_OUTWARD_FACES:
        start = len(multi_indices)
        for j1 in range(1, p - 1):
            for j2 in range(1, p - j1):
                j0 = p - j1 - j2
                mi = [0, 0, 0, 0]
                mi[c0] = j0
                mi[c1] = j1
                mi[c2] = j2
                multi_indices.append((mi[0], mi[1], mi[2], mi[3]))
        face_int_local.append(tuple(range(start, len(multi_indices))))

    int_start = len(multi_indices)
    for i1 in range(1, p - 2):
        for i2 in range(1, p - 1 - i1):
            for i3 in range(1, p - i1 - i2):
                i0 = p - i1 - i2 - i3
                multi_indices.append((i0, i1, i2, i3))
    cell_int = tuple(range(int_start, len(multi_indices)))

    coords = np.empty((len(multi_indices), 3), dtype=np.float64)
    for idx, (i0, i1, i2, i3) in enumerate(multi_indices):
        w0, w1, w2, w3 = g[i0], g[i1], g[i2], g[i3]
        denom = w0 + w1 + w2 + w3
        coords[idx, 0] = w1 / denom
        coords[idx, 1] = w2 / denom
        coords[idx, 2] = w3 / denom

    facet_local = tuple(
        (
            c0, c1, c2,
            *edge_lookup[(c0, c1)],
            *edge_lookup[(c1, c2)],
            *edge_lookup[(c2, c0)],
            *face_int_local[f],
        )
        for f, (c0, c1, c2) in enumerate(_TET_OUTWARD_FACES)
    )
    return (
        _readonly(coords),
        tuple(edge_local),
        facet_local,
        tuple(face_int_local),
        cell_int,
    )


_SIMPLEX_VINV_CACHE: dict[tuple[CellType, int], np.ndarray] = {}


def _get_simplex_vandermonde_inv(cell_type: CellType, degree: int) -> np.ndarray:
    p = int(degree)
    key = (cell_type, p)
    cached = _SIMPLEX_VINV_CACHE.get(key)
    if cached is not None:
        return cached
    if cell_type == CellType.TRIANGLE:
        nodes, _, _, _ = _build_triangle_nodes_and_topology(p)
        V, _ = _eval_pkd_triangle_np(nodes, p)
    elif cell_type == CellType.TETRAHEDRON:
        nodes, _, _, _, _ = _build_tet_nodes_and_topology(p)
        V, _ = _eval_pkd_tet_np(nodes, p)
    else:
        raise ValueError(f"Expected simplex cell_type, got {cell_type}.")
    C = _accurate_inv(V)
    _SIMPLEX_VINV_CACHE[key] = C
    return C


# ---------------------------------------------------------------------------
# Reference element registry (p = 1, 2 pre-populated; p >= 3 cached on demand)
# ---------------------------------------------------------------------------

_REFERENCE_ELEMENTS: dict[tuple[CellType, int], ReferenceElement] = {
    (CellType.INTERVAL, 1): ReferenceElement(
        cell_type=CellType.INTERVAL,
        degree=1,
        n_nodes=2,
        parametric_dim=1,
        reference_nodes=_readonly(_NODES_1D_P1[:, None]),
        facet_local_nodes=((0,), (1,)),
        _tabulator=_tabulate_interval_p1,
        edge_local_nodes=((),),
        face_interior_local_nodes=(),
        cell_interior_local_nodes=(),
    ),
    (CellType.INTERVAL, 2): ReferenceElement(
        cell_type=CellType.INTERVAL,
        degree=2,
        n_nodes=3,
        parametric_dim=1,
        reference_nodes=_readonly(_NODES_1D_P2[:, None]),
        facet_local_nodes=((0,), (1,)),
        _tabulator=_tabulate_interval_p2,
        edge_local_nodes=((2,),),
        face_interior_local_nodes=(),
        cell_interior_local_nodes=(2,),
    ),
    (CellType.TRIANGLE, 1): ReferenceElement(
        cell_type=CellType.TRIANGLE,
        degree=1,
        n_nodes=3,
        parametric_dim=2,
        reference_nodes=_readonly([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        facet_local_nodes=((0, 1), (1, 2), (2, 0)),
        _tabulator=_tabulate_triangle_p1,
        edge_local_nodes=((), (), ()),
        face_interior_local_nodes=(),
        cell_interior_local_nodes=(),
    ),
    (CellType.TRIANGLE, 2): ReferenceElement(
        cell_type=CellType.TRIANGLE,
        degree=2,
        n_nodes=6,
        parametric_dim=2,
        reference_nodes=_readonly(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.5, 0.0],
                [0.5, 0.5],
                [0.0, 0.5],
            ]
        ),
        facet_local_nodes=((0, 1, 3), (1, 2, 4), (2, 0, 5)),
        _tabulator=_tabulate_triangle_p2,
        edge_local_nodes=((3,), (4,), (5,)),
        face_interior_local_nodes=(),
        cell_interior_local_nodes=(),
    ),
    (CellType.QUAD, 1): ReferenceElement(
        cell_type=CellType.QUAD,
        degree=1,
        n_nodes=4,
        parametric_dim=2,
        reference_nodes=_readonly(
            np.stack([_NODES_1D_P1[_QUAD_P1_IX], _NODES_1D_P1[_QUAD_P1_IY]], axis=-1)
        ),
        facet_local_nodes=((0, 1), (1, 2), (2, 3), (3, 0)),
        _tabulator=_tabulate_quad_p1,
        edge_local_nodes=((), (), (), ()),
        face_interior_local_nodes=(),
        cell_interior_local_nodes=(),
    ),
    (CellType.QUAD, 2): ReferenceElement(
        cell_type=CellType.QUAD,
        degree=2,
        n_nodes=9,
        parametric_dim=2,
        reference_nodes=_readonly(
            np.stack([_NODES_1D_P2[_QUAD_P2_IX], _NODES_1D_P2[_QUAD_P2_IY]], axis=-1)
        ),
        facet_local_nodes=((0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7)),
        _tabulator=_tabulate_quad_p2,
        edge_local_nodes=((4,), (5,), (6,), (7,)),
        face_interior_local_nodes=(),
        cell_interior_local_nodes=(8,),
    ),
    (CellType.TETRAHEDRON, 1): ReferenceElement(
        cell_type=CellType.TETRAHEDRON,
        degree=1,
        n_nodes=4,
        parametric_dim=3,
        reference_nodes=_readonly(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ),
        facet_local_nodes=((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)),
        _tabulator=_tabulate_tet_p1,
        edge_local_nodes=((), (), (), (), (), ()),
        face_interior_local_nodes=((), (), (), ()),
        cell_interior_local_nodes=(),
    ),
    (CellType.TETRAHEDRON, 2): ReferenceElement(
        cell_type=CellType.TETRAHEDRON,
        degree=2,
        n_nodes=10,
        parametric_dim=3,
        reference_nodes=_readonly(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.5, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.0, 0.5, 0.0],
                [0.0, 0.0, 0.5],
                [0.5, 0.0, 0.5],
                [0.0, 0.5, 0.5],
            ]
        ),
        facet_local_nodes=(
            (0, 2, 1, 6, 5, 4),
            (0, 1, 3, 4, 8, 7),
            (1, 2, 3, 5, 9, 8),
            (0, 3, 2, 7, 9, 6),
        ),
        _tabulator=_tabulate_tet_p2,
        edge_local_nodes=((4,), (5,), (6,), (7,), (8,), (9,)),
        face_interior_local_nodes=((), (), (), ()),
        cell_interior_local_nodes=(),
    ),
    (CellType.HEXAHEDRON, 1): ReferenceElement(
        cell_type=CellType.HEXAHEDRON,
        degree=1,
        n_nodes=8,
        parametric_dim=3,
        reference_nodes=_readonly(
            np.stack(
                [
                    _NODES_1D_P1[_HEX_P1_IX],
                    _NODES_1D_P1[_HEX_P1_IY],
                    _NODES_1D_P1[_HEX_P1_IZ],
                ],
                axis=-1,
            )
        ),
        facet_local_nodes=(
            (0, 3, 2, 1),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        ),
        _tabulator=_tabulate_hex_p1,
        edge_local_nodes=((),) * 12,
        face_interior_local_nodes=((),) * 6,
        cell_interior_local_nodes=(),
    ),
    (CellType.HEXAHEDRON, 2): ReferenceElement(
        cell_type=CellType.HEXAHEDRON,
        degree=2,
        n_nodes=27,
        parametric_dim=3,
        reference_nodes=_readonly(
            np.stack(
                [
                    _NODES_1D_P2[_HEX_P2_IX],
                    _NODES_1D_P2[_HEX_P2_IY],
                    _NODES_1D_P2[_HEX_P2_IZ],
                ],
                axis=-1,
            )
        ),
        facet_local_nodes=(
            (0, 3, 2, 1, 11, 10, 9, 8, 24),
            (4, 5, 6, 7, 12, 13, 14, 15, 25),
            (0, 1, 5, 4, 8, 17, 12, 16, 22),
            (1, 2, 6, 5, 9, 18, 13, 17, 21),
            (2, 3, 7, 6, 10, 19, 14, 18, 23),
            (3, 0, 4, 7, 11, 16, 15, 19, 20),
        ),
        _tabulator=_tabulate_hex_p2,
        edge_local_nodes=tuple((i,) for i in range(8, 20)),
        face_interior_local_nodes=((24,), (25,), (22,), (21,), (23,), (20,)),
        cell_interior_local_nodes=(26,),
    ),
}


def _construct_higher_order_element(cell_type: CellType, degree: int) -> ReferenceElement:
    p = int(degree)
    if cell_type == CellType.INTERVAL:
        nodes_1d = _gll_nodes_1d(p)
        int_tuple = tuple(range(2, p + 1))

        def _tab_int(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            phi, dphi = _lagrange_1d_general_np(xi[:, 0], p)
            return phi, dphi[:, :, None]

        return ReferenceElement(
            cell_type=CellType.INTERVAL,
            degree=p,
            n_nodes=p + 1,
            parametric_dim=1,
            reference_nodes=_readonly(nodes_1d[:, None]),
            facet_local_nodes=((0,), (1,)),
            _tabulator=_tab_int,
            edge_local_nodes=(int_tuple,),
            face_interior_local_nodes=(),
            cell_interior_local_nodes=int_tuple,
        )

    if cell_type == CellType.QUAD:
        nodes_1d = _gll_nodes_1d(p)
        ix, iy, edge_loc, facet_loc, cell_int = _get_quad_node_indices(p)

        def _tab_quad(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            px, dpx = _lagrange_1d_general_np(xi[:, 0], p)
            py, dpy = _lagrange_1d_general_np(xi[:, 1], p)
            phi = px[:, ix] * py[:, iy]
            dphi_dx = dpx[:, ix] * py[:, iy]
            dphi_dy = px[:, ix] * dpy[:, iy]
            return phi, np.stack([dphi_dx, dphi_dy], axis=-1)

        return ReferenceElement(
            cell_type=CellType.QUAD,
            degree=p,
            n_nodes=(p + 1) ** 2,
            parametric_dim=2,
            reference_nodes=_readonly(np.stack([nodes_1d[ix], nodes_1d[iy]], axis=-1)),
            facet_local_nodes=facet_loc,
            _tabulator=_tab_quad,
            edge_local_nodes=edge_loc,
            face_interior_local_nodes=(),
            cell_interior_local_nodes=cell_int,
        )

    if cell_type == CellType.HEXAHEDRON:
        nodes_1d = _gll_nodes_1d(p)
        ix, iy, iz, edge_loc, facet_loc, face_int, cell_int = _get_hex_node_indices(p)

        def _tab_hex(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            px, dpx = _lagrange_1d_general_np(xi[:, 0], p)
            py, dpy = _lagrange_1d_general_np(xi[:, 1], p)
            pz, dpz = _lagrange_1d_general_np(xi[:, 2], p)
            phi = px[:, ix] * py[:, iy] * pz[:, iz]
            dphi_dx = dpx[:, ix] * py[:, iy] * pz[:, iz]
            dphi_dy = px[:, ix] * dpy[:, iy] * pz[:, iz]
            dphi_dz = px[:, ix] * py[:, iy] * dpz[:, iz]
            return phi, np.stack([dphi_dx, dphi_dy, dphi_dz], axis=-1)

        return ReferenceElement(
            cell_type=CellType.HEXAHEDRON,
            degree=p,
            n_nodes=(p + 1) ** 3,
            parametric_dim=3,
            reference_nodes=_readonly(
                np.stack([nodes_1d[ix], nodes_1d[iy], nodes_1d[iz]], axis=-1)
            ),
            facet_local_nodes=facet_loc,
            _tabulator=_tab_hex,
            edge_local_nodes=edge_loc,
            face_interior_local_nodes=face_int,
            cell_interior_local_nodes=cell_int,
        )

    if cell_type == CellType.TRIANGLE:
        coords, edge_loc, facet_loc, cell_int = _build_triangle_nodes_and_topology(p)
        C = _get_simplex_vandermonde_inv(CellType.TRIANGLE, p)

        def _tab_tri(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            V, dV = _eval_pkd_triangle_np(xi, p)
            phi = V @ C
            dphi = np.einsum("qmp,mn->qnp", dV, C)
            return phi, dphi

        return ReferenceElement(
            cell_type=CellType.TRIANGLE,
            degree=p,
            n_nodes=(p + 1) * (p + 2) // 2,
            parametric_dim=2,
            reference_nodes=coords,
            facet_local_nodes=facet_loc,
            _tabulator=_tab_tri,
            edge_local_nodes=edge_loc,
            face_interior_local_nodes=(),
            cell_interior_local_nodes=cell_int,
        )

    if cell_type == CellType.TETRAHEDRON:
        coords, edge_loc, facet_loc, face_int, cell_int = _build_tet_nodes_and_topology(p)
        C = _get_simplex_vandermonde_inv(CellType.TETRAHEDRON, p)

        def _tab_tet(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            V, dV = _eval_pkd_tet_np(xi, p)
            phi = V @ C
            dphi = np.einsum("qmp,mn->qnp", dV, C)
            return phi, dphi

        return ReferenceElement(
            cell_type=CellType.TETRAHEDRON,
            degree=p,
            n_nodes=(p + 1) * (p + 2) * (p + 3) // 6,
            parametric_dim=3,
            reference_nodes=coords,
            facet_local_nodes=facet_loc,
            _tabulator=_tab_tet,
            edge_local_nodes=edge_loc,
            face_interior_local_nodes=face_int,
            cell_interior_local_nodes=cell_int,
        )

    raise ValueError(f"Unsupported cell_type: {cell_type}.")


def get_reference_element(cell_type: CellType, degree: int = 1) -> ReferenceElement:
    """Return the Lagrange ``ReferenceElement`` for ``(cell_type, degree)`` (``degree >= 1``)."""
    if not isinstance(cell_type, CellType):
        raise ValueError(f"Unsupported cell_type: {cell_type!r}.")
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or int(degree) < 1:
        raise ValueError(
            f"Unsupported reference element ({cell_type}, degree={degree}). "
            f"Expected integer degree >= 1."
        )
    deg = int(degree)
    key = (cell_type, deg)
    elem = _REFERENCE_ELEMENTS.get(key)
    if elem is None:
        elem = _construct_higher_order_element(cell_type, deg)
        _REFERENCE_ELEMENTS[key] = elem
    return elem
