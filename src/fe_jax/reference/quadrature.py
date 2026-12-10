"""First-principles positive-weight numerical quadrature rules for reference cells."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.special import roots_jacobi

from .elements import CellType


@dataclass(frozen=True)
class QuadratureRule:
    """Numerical quadrature rule on a reference finite element cell."""

    points: np.ndarray
    weights: np.ndarray
    degree: int
    cell_type: CellType

    @property
    def n_points(self) -> int:
        return int(self.weights.shape[0])


def _readonly(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    a.setflags(write=False)
    return a


def _gauss_legendre_1d(degree: int) -> tuple[np.ndarray, np.ndarray]:
    n = max(1, (degree + 2) // 2)
    x, w = np.polynomial.legendre.leggauss(n)
    return x.astype(np.float64), w.astype(np.float64)


def _triangle_quadrature(degree: int) -> tuple[np.ndarray, np.ndarray]:
    if degree <= 1:
        pts = np.array([[1.0 / 3.0, 1.0 / 3.0]], dtype=np.float64)
        wts = np.array([0.5], dtype=np.float64)
        return pts, wts
    if degree == 2:
        pts = np.array(
            [[1.0 / 6.0, 1.0 / 6.0], [2.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 2.0 / 3.0]],
            dtype=np.float64,
        )
        wts = np.full(3, 1.0 / 6.0, dtype=np.float64)
        return pts, wts

    # Exact Duffy-mapped Gauss-Jacobi (1, 0) x Gauss-Legendre (0, 0) rule.
    # xi = (1 + u) / 2, eta = (1 - u)(1 + v) / 4, dxi deta = ((1 - u) / 8) du dv.
    n = max(1, (degree + 2) // 2)
    u, wu = roots_jacobi(n, 1, 0)
    v, wv = np.polynomial.legendre.leggauss(n)

    uu, vv = np.meshgrid(u, v, indexing="ij")
    xi = 0.5 * (1.0 + uu)
    eta = 0.25 * (1.0 - uu) * (1.0 + vv)
    wts = (0.125 * wu[:, None] * wv[None, :]).ravel()
    pts = np.stack([xi.ravel(), eta.ravel()], axis=-1)
    return pts, wts


def _tetrahedron_quadrature(degree: int) -> tuple[np.ndarray, np.ndarray]:
    if degree <= 1:
        pts = np.array([[0.25, 0.25, 0.25]], dtype=np.float64)
        wts = np.array([1.0 / 6.0], dtype=np.float64)
        return pts, wts
    if degree == 2:
        s5 = math.sqrt(5.0)
        a = (5.0 + 3.0 * s5) / 20.0
        b = (5.0 - s5) / 20.0
        pts = np.array(
            [
                [a, b, b],
                [b, a, b],
                [b, b, a],
                [b, b, b],
            ],
            dtype=np.float64,
        )
        wts = np.full(4, 1.0 / 24.0, dtype=np.float64)
        return pts, wts

    # Exact 3D Duffy-mapped Gauss-Jacobi (2, 0) x (1, 0) x (0, 0) rule.
    # xi = (1 + u)/2, eta = (1 - u)(1 + v)/4, zeta = (1 - u)(1 - v)(1 + t)/8,
    # dxi deta dzeta = (1/64) (1 - u)^2 (1 - v) du dv dt.
    n = max(1, (degree + 2) // 2)
    u, wu = roots_jacobi(n, 2, 0)
    v, wv = roots_jacobi(n, 1, 0)
    t, wt = np.polynomial.legendre.leggauss(n)

    uu, vv, tt = np.meshgrid(u, v, t, indexing="ij")
    xi = 0.5 * (1.0 + uu)
    eta = 0.25 * (1.0 - uu) * (1.0 + vv)
    zeta = 0.125 * (1.0 - uu) * (1.0 - vv) * (1.0 + tt)
    wts = ((1.0 / 64.0) * wu[:, None, None] * wv[None, :, None] * wt[None, None, :]).ravel()
    pts = np.stack([xi.ravel(), eta.ravel(), zeta.ravel()], axis=-1)
    return pts, wts


def make_quadrature(cell_type: CellType, degree: int) -> QuadratureRule:
    """Construct a positive-weight quadrature rule exact for polynomials up to ``degree``."""
    if degree < 0:
        raise ValueError(f"Quadrature degree must be non-negative, got {degree}.")

    if cell_type == CellType.INTERVAL:
        x, w = _gauss_legendre_1d(degree)
        pts, wts = x[:, None], w
    elif cell_type == CellType.QUAD:
        x, w = _gauss_legendre_1d(degree)
        xx, yy = np.meshgrid(x, x, indexing="ij")
        pts = np.stack([xx.ravel(), yy.ravel()], axis=-1)
        wts = (w[:, None] * w[None, :]).ravel()
    elif cell_type == CellType.HEXAHEDRON:
        x, w = _gauss_legendre_1d(degree)
        xx, yy, zz = np.meshgrid(x, x, x, indexing="ij")
        pts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
        wts = (w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel()
    elif cell_type == CellType.TRIANGLE:
        pts, wts = _triangle_quadrature(degree)
    elif cell_type == CellType.TETRAHEDRON:
        pts, wts = _tetrahedron_quadrature(degree)
    else:
        raise ValueError(f"Unsupported cell type: {cell_type}.")

    return QuadratureRule(
        points=_readonly(pts),
        weights=_readonly(wts),
        degree=degree,
        cell_type=cell_type,
    )
