"""Tests for first-principles reference elements and numerical quadrature rules."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from femx.reference import (
    CellType,
    QuadratureRule,
    ReferenceElement,
    get_reference_element,
    make_quadrature,
)


ALL_CELL_TYPES = list(CellType)
ALL_ELEMENT_KEYS = [(ct, deg) for ct in ALL_CELL_TYPES for deg in (1, 2)]

EXACT_MEASURES = {
    CellType.INTERVAL: 2.0,
    CellType.TRIANGLE: 0.5,
    CellType.QUAD: 4.0,
    CellType.TETRAHEDRON: 1.0 / 6.0,
    CellType.HEXAHEDRON: 8.0,
}


def _interior_sample_points(cell_type: CellType) -> np.ndarray:
    """Deterministic interior points in the reference cell for testing."""
    rng = np.random.default_rng(42)
    if cell_type == CellType.INTERVAL:
        return rng.uniform(-0.85, 0.85, size=(12, 1))
    if cell_type == CellType.QUAD:
        return rng.uniform(-0.85, 0.85, size=(16, 2))
    if cell_type == CellType.HEXAHEDRON:
        return rng.uniform(-0.85, 0.85, size=(16, 3))
    if cell_type == CellType.TRIANGLE:
        # Barycentric Dirichlet samples strictly inside the triangle.
        b = rng.uniform(0.1, 1.0, size=(16, 3))
        b /= b.sum(axis=1, keepdims=True)
        return b[:, 1:3]
    if cell_type == CellType.TETRAHEDRON:
        b = rng.uniform(0.1, 1.0, size=(16, 4))
        b /= b.sum(axis=1, keepdims=True)
        return b[:, 1:4]
    raise AssertionError(cell_type)


def _exact_monomial_integral(cell_type: CellType, powers: tuple[int, ...]) -> float:
    """Analytical integral of prod_i xi_i^{powers[i]} over the reference cell."""
    if cell_type in (CellType.INTERVAL, CellType.QUAD, CellType.HEXAHEDRON):
        val = 1.0
        for a in powers:
            val *= 0.0 if (a % 2 == 1) else 2.0 / (a + 1)
        return val
    if cell_type == CellType.TRIANGLE:
        a, b = powers
        return math.factorial(a) * math.factorial(b) / math.factorial(a + b + 2)
    if cell_type == CellType.TETRAHEDRON:
        a, b, c = powers
        return (
            math.factorial(a)
            * math.factorial(b)
            * math.factorial(c)
            / math.factorial(a + b + c + 3)
        )
    raise AssertionError(cell_type)


def _monomial_exponents(dim: int, max_degree: int) -> list[tuple[int, ...]]:
    """All multi-indices alpha with sum(alpha) <= max_degree."""
    if dim == 1:
        return [(a,) for a in range(max_degree + 1)]
    out: list[tuple[int, ...]] = []
    for a in range(max_degree + 1):
        for rest in _monomial_exponents(dim - 1, max_degree - a):
            out.append((a, *rest))
    return out


def test_cell_type_properties() -> None:
    expected = {
        CellType.INTERVAL: (1, None, 2),
        CellType.TRIANGLE: (2, CellType.INTERVAL, 3),
        CellType.QUAD: (2, CellType.INTERVAL, 4),
        CellType.TETRAHEDRON: (3, CellType.TRIANGLE, 4),
        CellType.HEXAHEDRON: (3, CellType.QUAD, 8),
    }
    for ct, (tdim, fct, nv) in expected.items():
        assert ct.topological_dim == tdim
        assert ct.facet_cell_type == fct
        assert ct.n_vertices == nv


@pytest.mark.parametrize("cell_type,degree", ALL_ELEMENT_KEYS)
def test_kronecker_delta_and_shapes(cell_type: CellType, degree: int) -> None:
    ref = get_reference_element(cell_type, degree)
    assert isinstance(ref, ReferenceElement)
    assert ref.parametric_dim == cell_type.topological_dim
    assert ref.reference_nodes.shape == (ref.n_nodes, ref.parametric_dim)

    phi, dphi = ref.tabulate(ref.reference_nodes)
    assert phi.dtype == np.float64
    assert dphi.dtype == np.float64
    assert phi.shape == (ref.n_nodes, ref.n_nodes)
    assert dphi.shape == (ref.n_nodes, ref.n_nodes, ref.parametric_dim)
    np.testing.assert_allclose(phi, np.eye(ref.n_nodes), atol=1e-14)


@pytest.mark.parametrize("cell_type,degree", ALL_ELEMENT_KEYS)
def test_partition_of_unity(cell_type: CellType, degree: int) -> None:
    ref = get_reference_element(cell_type, degree)
    pts = _interior_sample_points(cell_type)
    phi, dphi = ref.tabulate(pts)

    np.testing.assert_allclose(phi.sum(axis=1), np.ones(pts.shape[0]), atol=1e-14)
    np.testing.assert_allclose(
        dphi.sum(axis=1), np.zeros((pts.shape[0], ref.parametric_dim)), atol=1e-14
    )


@pytest.mark.parametrize("cell_type,degree", ALL_ELEMENT_KEYS)
def test_finite_difference_derivatives(cell_type: CellType, degree: int) -> None:
    ref = get_reference_element(cell_type, degree)
    pts = _interior_sample_points(cell_type)
    _, dphi = ref.tabulate(pts)

    # All degree <= 2 Lagrange bases are at most quadratic in each coordinate,
    # so central differences have zero truncation error; eps=1e-4 minimizes roundoff.
    eps = 1e-4
    dphi_fd = np.zeros_like(dphi)
    for d in range(ref.parametric_dim):
        step = np.zeros(ref.parametric_dim, dtype=np.float64)
        step[d] = eps
        phi_plus, _ = ref.tabulate(pts + step)
        phi_minus, _ = ref.tabulate(pts - step)
        dphi_fd[:, :, d] = (phi_plus - phi_minus) / (2.0 * eps)

    np.testing.assert_allclose(dphi, dphi_fd, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("cell_type,degree", ALL_ELEMENT_KEYS)
def test_polynomial_reproduction(cell_type: CellType, degree: int) -> None:
    """Verify exact reproduction of all polynomials of total degree <= degree."""
    ref = get_reference_element(cell_type, degree)
    pts = _interior_sample_points(cell_type)
    phi, dphi = ref.tabulate(pts)
    nodes = ref.reference_nodes

    for powers in _monomial_exponents(ref.parametric_dim, degree):
        nodal_vals = np.prod(nodes ** powers, axis=1)
        exact_vals = np.prod(pts ** powers, axis=1)
        np.testing.assert_allclose(phi @ nodal_vals, exact_vals, atol=1e-13)

        for d in range(ref.parametric_dim):
            if powers[d] == 0:
                exact_deriv = np.zeros(pts.shape[0])
            else:
                reduced = list(powers)
                reduced[d] -= 1
                exact_deriv = powers[d] * np.prod(pts ** reduced, axis=1)
            np.testing.assert_allclose(dphi[:, :, d] @ nodal_vals, exact_deriv, atol=1e-13)


@pytest.mark.parametrize("cell_type,degree", ALL_ELEMENT_KEYS)
def test_facet_restriction_and_outward_orientation(
    cell_type: CellType, degree: int
) -> None:
    ref = get_reference_element(cell_type, degree)
    fct = cell_type.facet_cell_type
    if fct is None:
        assert ref.facet_local_nodes == ((0,), (1,))
        return

    facet_ref = get_reference_element(fct, degree)
    facet_quad = make_quadrature(fct, max(2, 2 * degree))
    phi_facet_q, _ = facet_ref.tabulate(facet_quad.points)
    centroid = ref.reference_nodes[: cell_type.n_vertices].mean(axis=0)

    for facet_nodes in ref.facet_local_nodes:
        assert len(facet_nodes) == facet_ref.n_nodes
        facet_coords = ref.reference_nodes[list(facet_nodes)]

        # Map facet reference nodes and quadrature points into parent cell via facet basis.
        mapped_q = phi_facet_q @ facet_coords
        phi_cell_q, _ = ref.tabulate(mapped_q)

        # Restriction to facet local nodes must equal facet basis identically.
        np.testing.assert_allclose(
            phi_cell_q[:, list(facet_nodes)], phi_facet_q, atol=1e-14
        )
        # All other basis functions must vanish on this facet.
        other_nodes = [i for i in range(ref.n_nodes) if i not in facet_nodes]
        np.testing.assert_allclose(
            phi_cell_q[:, other_nodes],
            np.zeros((facet_quad.n_points, len(other_nodes))),
            atol=1e-14,
        )

        # Verify outward normal orientation on the reference cell.
        corners = ref.reference_nodes[list(facet_nodes[: fct.n_vertices])]
        face_mid = corners.mean(axis=0)
        if cell_type.topological_dim == 2:
            tangent = corners[1] - corners[0]
            normal = np.array([tangent[1], -tangent[0]])
        else:
            normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        assert float(np.dot(normal, face_mid - centroid)) > 0.0


@pytest.mark.parametrize("cell_type", ALL_CELL_TYPES)
@pytest.mark.parametrize("degree", [0, 1, 2, 3, 4, 5, 6])
def test_quadrature_exactness_and_positivity(cell_type: CellType, degree: int) -> None:
    qrule = make_quadrature(cell_type, degree)
    assert isinstance(qrule, QuadratureRule)
    assert qrule.cell_type == cell_type
    assert qrule.degree == degree
    assert qrule.points.shape == (qrule.n_points, cell_type.topological_dim)
    assert qrule.weights.shape == (qrule.n_points,)
    assert np.all(qrule.weights > 0.0)

    # Check points lie inside the reference domain.
    pts = qrule.points
    if cell_type in (CellType.INTERVAL, CellType.QUAD, CellType.HEXAHEDRON):
        assert np.all(pts >= -1.0) and np.all(pts <= 1.0)
    else:
        assert np.all(pts >= 0.0) and np.all(pts.sum(axis=1) <= 1.0 + 1e-15)

    # Check exact reference measure.
    np.testing.assert_allclose(
        qrule.weights.sum(), EXACT_MEASURES[cell_type], atol=1e-14, rtol=1e-14
    )

    # Check exact integration of all monomials up to `degree`.
    for powers in _monomial_exponents(cell_type.topological_dim, degree):
        vals = np.prod(pts ** powers, axis=1)
        approx = float(np.dot(qrule.weights, vals))
        exact = _exact_monomial_integral(cell_type, powers)
        assert abs(approx - exact) < 1e-13, (
            f"Monomial {powers} failed on {cell_type.value} deg={degree}: "
            f"approx={approx}, exact={exact}"
        )


def test_reference_validation_and_integrity() -> None:
    assert get_reference_element(CellType.TRIANGLE, degree=3).n_nodes == 10
    with pytest.raises(ValueError):
        get_reference_element(CellType.TRIANGLE, degree=0)
    with pytest.raises(ValueError):
        make_quadrature(CellType.QUAD, degree=-1)
    with pytest.raises(ValueError):
        get_reference_element(CellType.QUAD, 1).tabulate(np.zeros((4, 3)))

    # 1D interval accepts (Q,) convenience shape.
    phi_1d, dphi_1d = get_reference_element(CellType.INTERVAL, 1).tabulate(
        np.array([-1.0, 0.0, 1.0])
    )
    assert phi_1d.shape == (3, 2)
    assert dphi_1d.shape == (3, 2, 1)

    forbidden = {"basix", "fenics_basix", "igl", "libigl", "petsc4py"}
    assert not (forbidden & set(sys.modules))
