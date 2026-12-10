"""First-principles Lagrange reference elements (degrees 1 and 2) in 1D, 2D, and 3D."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

import numpy as np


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
# Reference element registry
# ---------------------------------------------------------------------------

_NODES_1D_P1 = np.array([-1.0, 1.0], dtype=np.float64)
_NODES_1D_P2 = np.array([-1.0, 1.0, 0.0], dtype=np.float64)


def _readonly(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    a.setflags(write=False)
    return a


_REFERENCE_ELEMENTS: dict[tuple[CellType, int], ReferenceElement] = {
    (CellType.INTERVAL, 1): ReferenceElement(
        cell_type=CellType.INTERVAL,
        degree=1,
        n_nodes=2,
        parametric_dim=1,
        reference_nodes=_readonly(_NODES_1D_P1[:, None]),
        facet_local_nodes=((0,), (1,)),
        _tabulator=_tabulate_interval_p1,
    ),
    (CellType.INTERVAL, 2): ReferenceElement(
        cell_type=CellType.INTERVAL,
        degree=2,
        n_nodes=3,
        parametric_dim=1,
        reference_nodes=_readonly(_NODES_1D_P2[:, None]),
        facet_local_nodes=((0,), (1,)),
        _tabulator=_tabulate_interval_p2,
    ),
    (CellType.TRIANGLE, 1): ReferenceElement(
        cell_type=CellType.TRIANGLE,
        degree=1,
        n_nodes=3,
        parametric_dim=2,
        reference_nodes=_readonly([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        facet_local_nodes=((0, 1), (1, 2), (2, 0)),
        _tabulator=_tabulate_triangle_p1,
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
    ),
}


def get_reference_element(cell_type: CellType, degree: int = 1) -> ReferenceElement:
    """Return the Lagrange ``ReferenceElement`` for ``(cell_type, degree)``."""
    key = (cell_type, degree)
    if key not in _REFERENCE_ELEMENTS:
        supported = sorted({d for ct, d in _REFERENCE_ELEMENTS if ct == cell_type})
        raise ValueError(
            f"Unsupported reference element ({cell_type}, degree={degree}). "
            f"Supported degrees for {cell_type}: {supported}."
        )
    return _REFERENCE_ELEMENTS[key]
