"""Batched element and facet isoparametric geometry kernels (100% JAX, float64)."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..reference.basis import TrialBasis, lagrange_phi_point_jax
from ..reference.elements import CellType, ReferenceElement
from ..reference.quadrature import QuadratureRule


def _is_concrete(x: jax.Array) -> bool:
    return not isinstance(x, jax.core.Tracer)


@jax.tree_util.register_pytree_node_class
class ElementGeometry:
    """Precomputed batched volumetric or manifold quadrature geometry on GPU/CPU.

    Attributes
    ----------
    phi : jax.Array of shape (Q, N), float64
        Reference shape functions evaluated at quadrature points.
    dphi_dx : jax.Array of shape (E, Q, N, D), float64
        Physical (or manifold-tangential when ``P < D``) shape function gradients
        ``d(phi_a) / d(x_d)``.
    JxW : jax.Array of shape (E, Q), float64
        Physical quadrature integration weights ``det(J) * W_q``.
    det_J : jax.Array of shape (E, Q), float64
        Jacobian determinants (or Riemannian measure ``sqrt(det(J @ J.T))`` when ``P < D``)
        at quadrature points.
    x_q : jax.Array of shape (E, Q, D), float64
        Physical coordinates of quadrature points.
    element_volumes : jax.Array of shape (E,), float64
        Integrated volume (or arc-length / surface area) of each element.
    inv_J : jax.Array of shape (E, Q, D, P), optional
        Inverse Jacobian (when ``P == D``) or right pseudoinverse ``J.T @ inv(J @ J.T)``
        (when ``P < D``) mapping parametric derivatives to physical gradients.
    """

    def __init__(
        self,
        phi: jax.Array,
        dphi_dx: jax.Array,
        JxW: jax.Array,
        det_J: jax.Array,
        x_q: jax.Array,
        element_volumes: jax.Array,
        inv_J: jax.Array | None = None,
    ) -> None:
        self.phi = phi
        self.dphi_dx = dphi_dx
        self.JxW = JxW
        self.det_J = det_J
        self.x_q = x_q
        self.element_volumes = element_volumes
        self.inv_J = inv_J

    def tree_flatten(self) -> tuple[tuple[jax.Array | None, ...], None]:
        return (
            self.phi,
            self.dphi_dx,
            self.JxW,
            self.det_J,
            self.x_q,
            self.element_volumes,
            self.inv_J,
        ), None

    @classmethod
    def tree_unflatten(
        cls, aux_data: Any, children: tuple[jax.Array | None, ...]
    ) -> ElementGeometry:
        return cls(*children)


@jax.tree_util.register_pytree_node_class
class FacetGeometry:
    """Precomputed batched boundary-facet quadrature geometry on GPU/CPU.

    Attributes
    ----------
    phi : jax.Array of shape (Q_f, N_f), float64
        Facet reference shape functions at facet quadrature points.
    x_q : jax.Array of shape (F, Q_f, D), float64
        Physical coordinates of facet quadrature points.
    dsW : jax.Array of shape (F, Q_f), float64
        Surface/edge measure times quadrature weight ``ds * W_q`` (1.0 for 0D point facets).
    normals : jax.Array of shape (F, Q_f, D), float64
        Outward unit normal vectors at facet quadrature points.
    """

    def __init__(
        self,
        phi: jax.Array,
        x_q: jax.Array,
        dsW: jax.Array,
        normals: jax.Array,
    ) -> None:
        self.phi = phi
        self.x_q = x_q
        self.dsW = dsW
        self.normals = normals

    def tree_flatten(self) -> tuple[tuple[jax.Array, ...], None]:
        return (self.phi, self.x_q, self.dsW, self.normals), None

    @classmethod
    def tree_unflatten(
        cls, aux_data: Any, children: tuple[jax.Array, ...]
    ) -> FacetGeometry:
        return cls(*children)


def _closed_form_det_and_inv(J: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Closed-form determinant and inverse for batched ``(..., D, D)`` matrices, D in {1, 2, 3}."""
    dim = J.shape[-1]
    if dim == 1:
        det = J[..., 0, 0]
        inv = (1.0 / det)[..., None, None]
        return det, inv

    if dim == 2:
        a = J[..., 0, 0]
        b = J[..., 0, 1]
        c = J[..., 1, 0]
        d = J[..., 1, 1]
        det = a * d - b * c
        inv_det = 1.0 / det
        row0 = jnp.stack([d * inv_det, -b * inv_det], axis=-1)
        row1 = jnp.stack([-c * inv_det, a * inv_det], axis=-1)
        inv = jnp.stack([row0, row1], axis=-2)
        return det, inv

    if dim == 3:
        a00, a01, a02 = J[..., 0, 0], J[..., 0, 1], J[..., 0, 2]
        a10, a11, a12 = J[..., 1, 0], J[..., 1, 1], J[..., 1, 2]
        a20, a21, a22 = J[..., 2, 0], J[..., 2, 1], J[..., 2, 2]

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
        inv_det = 1.0 / det

        # Adjugate = transpose of cofactor matrix.
        row0 = jnp.stack([c00 * inv_det, c10 * inv_det, c20 * inv_det], axis=-1)
        row1 = jnp.stack([c01 * inv_det, c11 * inv_det, c21 * inv_det], axis=-1)
        row2 = jnp.stack([c02 * inv_det, c12 * inv_det, c22 * inv_det], axis=-1)
        inv = jnp.stack([row0, row1, row2], axis=-2)
        return det, inv

    raise ValueError(f"Unsupported spatial dimension D={dim}; expected 1, 2, or 3.")


def _tabulate_lagrange_jax(
    cell_type: CellType,
    degree: int,
    points: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX Lagrange shape functions & parametric gradients for ``(Q, P)`` or ``(E, Q, P)``."""
    pts = jnp.asarray(points, dtype=jnp.float64)
    p_dim = cell_type.topological_dim
    if pts.ndim == 1 and p_dim == 1:
        pts = pts[:, None]

    def _one_pt(pt: jax.Array) -> tuple[jax.Array, jax.Array]:
        val = lagrange_phi_point_jax(cell_type, degree, pt)
        grad = jax.jacfwd(lambda x: lagrange_phi_point_jax(cell_type, degree, x))(pt)
        return val, grad

    if pts.ndim == 2:
        return jax.vmap(_one_pt)(pts)
    if pts.ndim == 3:
        return jax.vmap(jax.vmap(_one_pt))(pts)
    raise ValueError(f"Expected quadrature points of shape (Q, P) or (E, Q, P), got {pts.shape}.")


def compute_element_geometry_from_tabulated(
    vertices: np.ndarray | jax.Array,
    cells: np.ndarray | jax.Array,
    phi_ref: np.ndarray | jax.Array,
    dphi_dxi_ref: np.ndarray | jax.Array,
    weights: np.ndarray | jax.Array,
    parametric_dim: int,
) -> ElementGeometry:
    """Pure-JAX element geometry computed directly from pre-tabulated reference basis arrays.

    Avoids ``jacfwd`` and reference-element host tabulation on every call, making
    dynamic traced ``vertices`` inside ``jax.jit`` and ``jax.grad`` zero-overhead.
    Supports both shared quadrature ``(Q, N)`` / ``(Q, N, P)`` / ``(Q,)`` and
    per-element quadrature ``(E, Q, N)`` / ``(E, Q, N, P)`` / ``(E, Q)``.
    """
    verts = jnp.asarray(vertices, dtype=jnp.float64)
    cell_idx = jnp.asarray(cells, dtype=jnp.int32)
    phi = jnp.asarray(phi_ref, dtype=jnp.float64)
    dphi_dxi = jnp.asarray(dphi_dxi_ref, dtype=jnp.float64)
    wts = jnp.asarray(weights, dtype=jnp.float64)
    p_dim = int(parametric_dim)

    if verts.ndim != 2:
        raise ValueError(f"Expected vertices of shape (V, D), got {verts.shape}.")
    dim = verts.shape[1]
    if dim < p_dim or dim > 3:
        raise ValueError(
            f"Spatial dimension D={dim} is incompatible with reference element "
            f"parametric dimension P={p_dim} (expected {p_dim} <= D <= 3)."
        )
    if cell_idx.ndim != 2:
        raise ValueError(f"Expected cells of shape (E, N), got {cell_idx.shape}.")
    n_nodes = int(phi.shape[-1])
    if cell_idx.shape[1] != n_nodes:
        raise ValueError(
            f"Expected cells of shape (E, {n_nodes}), got {cell_idx.shape}."
        )
    if dphi_dxi.shape[-1] != p_dim:
        raise ValueError(
            f"Expected dphi_dxi_ref trailing dim P={p_dim}, got shape {dphi_dxi.shape}."
        )

    cell_coords = verts[cell_idx]  # (E, N, D)

    if phi.ndim == 2 and dphi_dxi.ndim == 3:
        # Shared reference quadrature: phi (Q, N), dphi_dxi (Q, N, P)
        J = jnp.einsum("end,qnp->eqpd", cell_coords, dphi_dxi)
        shared_quad = True
    elif phi.ndim == 3 and dphi_dxi.ndim == 4:
        # Per-element quadrature: phi (E, Q, N), dphi_dxi (E, Q, N, P)
        if phi.shape[0] != cell_idx.shape[0] or dphi_dxi.shape[0] != cell_idx.shape[0]:
            raise ValueError(
                f"Per-element tabulated arrays have E={phi.shape[0]}, expected E={cell_idx.shape[0]}."
            )
        J = jnp.einsum("end,eqnp->eqpd", cell_coords, dphi_dxi)
        shared_quad = False
    else:
        raise ValueError(
            f"Incompatible tabulated shapes phi_ref={phi.shape}, dphi_dxi_ref={dphi_dxi.shape}."
        )

    if p_dim == dim:
        det_J, inv_J = _closed_form_det_and_inv(J)
    else:
        # Embedded manifold (P < D): metric G = J @ J.T of shape (E, Q, P, P).
        G = jnp.einsum("eqpd,eqrd->eqpr", J, J)
        det_G, inv_G = _closed_form_det_and_inv(G)
        det_J = jnp.where(
            jnp.isfinite(det_G),
            jnp.sqrt(jnp.maximum(det_G, 0.0)),
            jnp.nan,
        )
        inv_J = jnp.einsum("eqpd,eqpr->eqdr", J, inv_G)  # (E, Q, D, P)

    if cell_idx.shape[0] > 0 and _is_concrete(det_J):
        min_det = float(jnp.min(det_J))
        if not np.isfinite(min_det) or min_det <= 0.0:
            raise ValueError(
                f"Inverted or degenerate element detected during geometry setup "
                f"(min det(J) = {min_det:.6e})."
            )

    if shared_quad:
        if wts.ndim == 1:
            wts_eff = wts[None, :]
        elif wts.ndim == 2 and wts.shape == (cell_idx.shape[0], phi.shape[0]):
            wts_eff = wts
        else:
            raise ValueError(
                f"Quadrature weights must have shape ({phi.shape[0]},) or "
                f"{(cell_idx.shape[0], phi.shape[0])}, got {wts.shape}."
            )
        dphi_dx = jnp.einsum("qnp,eqdp->eqnd", dphi_dxi, inv_J)
        JxW = det_J * wts_eff
        x_q = jnp.einsum("qn,end->eqd", phi, cell_coords)
    else:
        if wts.ndim == 1:
            wts_eff = wts[None, :]
        elif wts.ndim == 2 and wts.shape == (cell_idx.shape[0], phi.shape[1]):
            wts_eff = wts
        else:
            raise ValueError(
                f"Per-element quadrature weights must have shape {(cell_idx.shape[0], phi.shape[1])}, "
                f"got {wts.shape}."
            )
        dphi_dx = jnp.einsum("eqnp,eqdp->eqnd", dphi_dxi, inv_J)
        JxW = det_J * wts_eff
        x_q = jnp.einsum("eqn,end->eqd", phi, cell_coords)

    element_volumes = jnp.sum(JxW, axis=1)
    return ElementGeometry(
        phi=phi,
        dphi_dx=dphi_dx,
        JxW=JxW,
        det_J=det_J,
        x_q=x_q,
        element_volumes=element_volumes,
        inv_J=inv_J,
    )


def compute_element_geometry_jax(
    vertices: np.ndarray | jax.Array,
    cells: np.ndarray | jax.Array,
    ref_element: ReferenceElement,
    points: np.ndarray | jax.Array,
    weights: np.ndarray | jax.Array,
) -> ElementGeometry:
    """100% pure-JAX differentiable element geometry for shared or per-element quadrature.

    Supports both:
    - Shared reference quadrature: ``points`` of shape ``(Q, P)`` and ``weights`` of shape ``(Q,)``
    - Per-element adaptive quadrature: ``points`` of shape ``(E, Q, P)`` and ``weights`` of shape ``(E, Q)``
    """
    p_dim = ref_element.parametric_dim
    pts = jnp.asarray(points, dtype=jnp.float64)
    if pts.ndim == 1 and p_dim == 1:
        pts = pts[:, None]
    if pts.ndim not in (2, 3):
        raise ValueError(f"Expected points of ndim 2 or 3, got shape {pts.shape}.")

    phi, dphi_dxi = _tabulate_lagrange_jax(ref_element.cell_type, ref_element.degree, pts)
    return compute_element_geometry_from_tabulated(
        vertices=vertices,
        cells=cells,
        phi_ref=phi,
        dphi_dxi_ref=dphi_dxi,
        weights=weights,
        parametric_dim=p_dim,
    )


def compute_element_geometry(
    vertices: np.ndarray | jax.Array,
    cells: np.ndarray | jax.Array,
    ref_element: ReferenceElement,
    quadrature: QuadratureRule,
) -> ElementGeometry:
    """Compute batched physical element geometry at all quadrature points for ``P <= D``.

    Supports volumetric cells (``P == D``, validating signed ``det(J) > 0``) as
    well as embedded 1D curves in 2D/3D and 2D surfaces in 3D (``P < D``, using
    metric ``G = J @ J.T``, ``det_J = sqrt(max(det(G), 0))``, and pseudoinverse
    ``inv_J = J.T @ inv(G)``).
    """
    phi_np, dphi_dxi_np = ref_element.tabulate(quadrature.points)
    return compute_element_geometry_from_tabulated(
        vertices=vertices,
        cells=cells,
        phi_ref=phi_np,
        dphi_dxi_ref=dphi_dxi_np,
        weights=quadrature.weights,
        parametric_dim=ref_element.parametric_dim,
    )


def evaluate_basis_physical(
    geom: ElementGeometry,
    basis: TrialBasis,
    quadrature: QuadratureRule | jax.Array | np.ndarray,
    basis_params: Any = None,
    u_e: jax.Array | None = None,
    cell_features: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate a pure-JAX ``TrialBasis`` in physical coordinates using ``geom.inv_J``.

    ``quadrature`` may be a :class:`QuadratureRule` or a JAX/NumPy points array
    of shape ``(Q, P)`` (shared) or ``(E, Q, P)`` (per-element).

    Returns
    -------
    phi : jax.Array of shape ``(Q, N_loc)`` or ``(E, Q, N_loc)``
        Basis function values at quadrature points.
    dphi_dx : jax.Array of shape ``(E, Q, N_loc, D)``
        Physical basis function gradients ``d(Phi_A) / d(x_d)``.
    """
    if geom.inv_J is None:
        raise ValueError("ElementGeometry.inv_J is required to map trial/test basis gradients.")
    pts = quadrature.points if isinstance(quadrature, QuadratureRule) else quadrature
    phi, dphi_dxi = basis.tabulate_jax(
        pts,
        basis_params=basis_params,
        u_e=u_e,
        cell_features=cell_features,
    )
    if dphi_dxi.ndim == 3:
        dphi_dx = jnp.einsum("qnp,eqdp->eqnd", dphi_dxi, geom.inv_J)
    elif dphi_dxi.ndim == 4:
        dphi_dx = jnp.einsum("eqnp,eqdp->eqnd", dphi_dxi, geom.inv_J)
    else:
        raise ValueError(f"Expected dphi_dxi with ndim 3 or 4, got shape {dphi_dxi.shape}.")
    return phi, dphi_dx


def compute_facet_geometry_from_tabulated(
    vertices: np.ndarray | jax.Array,
    facets: np.ndarray | jax.Array,
    phi_f: np.ndarray | jax.Array | None,
    dphi_f: np.ndarray | jax.Array | None,
    weights_f: np.ndarray | jax.Array | None,
    facet_parametric_dim: int,
) -> FacetGeometry:
    """Pure-JAX boundary-facet geometry computed directly from pre-tabulated facet basis arrays.

    Zero host tabulation overhead when called with dynamic traced ``vertices`` inside ``jax.jit``.
    For 0D point facets (``facet_parametric_dim == 0``), ``phi_f``, ``dphi_f``, and ``weights_f``
    may be ``None``.
    """
    verts = jnp.asarray(vertices, dtype=jnp.float64)
    facet_idx = jnp.asarray(facets, dtype=jnp.int32)
    if verts.ndim != 2:
        raise ValueError(f"Expected vertices of shape (V, D), got {verts.shape}.")
    if facet_idx.ndim != 2:
        raise ValueError(f"Expected facets of shape (F, N_f), got {facet_idx.shape}.")
    dim = verts.shape[1]
    n_facets = facet_idx.shape[0]
    fp_dim = int(facet_parametric_dim)

    if fp_dim == 0:
        if facet_idx.shape[1] != 1:
            raise ValueError(
                f"Expected 1 node per 0D point facet, got {facet_idx.shape[1]}."
            )
        phi = jnp.ones((1, 1), dtype=jnp.float64)
        x_q = verts[facet_idx]  # (F, 1, D)
        dsW = jnp.ones((n_facets, 1), dtype=jnp.float64)
        if dim == 1 and verts.shape[0] > 0:
            mid = 0.5 * (jnp.min(verts[:, 0]) + jnp.max(verts[:, 0]))
            normals = jnp.where(x_q >= mid, 1.0, -1.0)
        else:
            normals = jnp.zeros((n_facets, 1, dim), dtype=jnp.float64).at[..., 0].set(1.0)
        return FacetGeometry(phi=phi, x_q=x_q, dsW=dsW, normals=normals)

    if phi_f is None or dphi_f is None or weights_f is None:
        raise ValueError(
            f"phi_f, dphi_f, and weights_f are required for facet_parametric_dim={fp_dim}."
        )
    if fp_dim < 1 or fp_dim > dim - 1:
        raise ValueError(
            f"Facet parametric_dim={fp_dim} incompatible with spatial dimension D={dim}."
        )

    phi = jnp.asarray(phi_f, dtype=jnp.float64)  # (Q_f, N_f)
    dphi = jnp.asarray(dphi_f, dtype=jnp.float64)  # (Q_f, N_f, P_f)
    weights = jnp.asarray(weights_f, dtype=jnp.float64)  # (Q_f,)

    if facet_idx.shape[1] != phi.shape[1]:
        raise ValueError(
            f"Expected {phi.shape[1]} nodes per facet, got {facet_idx.shape[1]}."
        )

    fcoords = verts[facet_idx]  # (F, N_f, D)
    x_q = jnp.einsum("qn,fnd->fqd", phi, fcoords)  # (F, Q_f, D)

    if fp_dim == 1 and dim == 2:
        # Tangent vector t = dx/dxi along oriented boundary curve.
        t = jnp.einsum("fnd,qn->fqd", fcoords, dphi[:, :, 0])  # (F, Q_f, 2)
        ds = jnp.linalg.norm(t, axis=-1)  # (F, Q_f)
        n_raw = jnp.stack([t[..., 1], -t[..., 0]], axis=-1)
    elif fp_dim == 1 and dim == 3:
        # 1D boundary curve of an embedded 2D surface in 3D: arc-length ds = ||dx/dxi||.
        t = jnp.einsum("fnd,qn->fqd", fcoords, dphi[:, :, 0])  # (F, Q_f, 3)
        ds = jnp.linalg.norm(t, axis=-1)  # (F, Q_f)
        n_raw = t
    elif fp_dim == 2 and dim == 3:
        t0 = jnp.einsum("fnd,qn->fqd", fcoords, dphi[:, :, 0])  # (F, Q_f, 3)
        t1 = jnp.einsum("fnd,qn->fqd", fcoords, dphi[:, :, 1])  # (F, Q_f, 3)
        n_raw = jnp.cross(t0, t1)  # (F, Q_f, 3)
        ds = jnp.linalg.norm(n_raw, axis=-1)  # (F, Q_f) = sqrt(det(J_f^T J_f))
    else:
        raise ValueError(f"Unsupported spatial dimension D={dim}; expected 1, 2, or 3.")

    if n_facets > 0 and _is_concrete(ds):
        min_ds = float(jnp.min(ds))
        if not np.isfinite(min_ds) or min_ds <= 0.0:
            raise ValueError(
                f"Degenerate boundary facet detected (min ds = {min_ds:.6e})."
            )

    safe_ds = jnp.where(ds > 0.0, ds, 1.0)
    normals = n_raw / safe_ds[..., None]
    dsW = ds * weights[None, :]
    return FacetGeometry(phi=phi, x_q=x_q, dsW=dsW, normals=normals)


def compute_facet_geometry(
    vertices: np.ndarray | jax.Array,
    facets: np.ndarray | jax.Array,
    facet_ref_element: ReferenceElement | None = None,
    facet_quadrature: QuadratureRule | None = None,
) -> FacetGeometry:
    """Compute batched boundary-facet quadrature geometry for 1D, 2D, and 3D meshes.

    For 0D point facets (1D domains ``D == 1`` or 1D curves embedded in 2D/3D),
    ``facet_ref_element`` and ``facet_quadrature`` may be ``None``.
    """
    verts = jnp.asarray(vertices, dtype=jnp.float64)
    facet_idx = jnp.asarray(facets, dtype=jnp.int32)
    if verts.ndim != 2:
        raise ValueError(f"Expected vertices of shape (V, D), got {verts.shape}.")
    if facet_idx.ndim != 2:
        raise ValueError(f"Expected facets of shape (F, N_f), got {facet_idx.shape}.")
    dim = verts.shape[1]

    if dim == 1 or (
        facet_ref_element is None and facet_quadrature is None and facet_idx.shape[1] == 1
    ):
        return compute_facet_geometry_from_tabulated(
            vertices=verts,
            facets=facet_idx,
            phi_f=None,
            dphi_f=None,
            weights_f=None,
            facet_parametric_dim=0,
        )

    if facet_ref_element is None or facet_quadrature is None:
        raise ValueError(
            f"facet_ref_element and facet_quadrature are required for D={dim}."
        )
    fp_dim = facet_ref_element.parametric_dim
    if fp_dim < 1 or fp_dim > dim - 1:
        raise ValueError(
            f"Facet reference parametric_dim={fp_dim} "
            f"incompatible with spatial dimension D={dim}."
        )
    if facet_idx.shape[1] != facet_ref_element.n_nodes:
        raise ValueError(
            f"Expected {facet_ref_element.n_nodes} nodes per facet, got {facet_idx.shape[1]}."
        )

    phi_np, dphi_np = facet_ref_element.tabulate(facet_quadrature.points)
    return compute_facet_geometry_from_tabulated(
        vertices=verts,
        facets=facet_idx,
        phi_f=phi_np,
        dphi_f=dphi_np,
        weights_f=facet_quadrature.weights,
        facet_parametric_dim=fp_dim,
    )
