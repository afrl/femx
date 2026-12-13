"""Zero-thickness 2D/3D cohesive interface elements and mesh-splitting utilities."""

from __future__ import annotations

from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from ..fem.assembly import ElementContribution
from ..fem.space import FunctionSpace
from ..mesh.mesh import Mesh
from ..reference.elements import CellType, ReferenceElement, get_reference_element
from ..reference.quadrature import QuadratureRule, make_quadrature
from .laws import TractionSeparationLaw


def _gauss_lobatto_1d(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Construct an ``n_points`` Gauss-Lobatto quadrature rule on ``[-1, 1]``."""
    n = int(n_points)
    if n < 2:
        raise ValueError(f"Gauss-Lobatto rule requires at least 2 points, got {n}.")
    if n == 2:
        return (
            np.array([-1.0, 1.0], dtype=np.float64),
            np.array([1.0, 1.0], dtype=np.float64),
        )
    if n == 3:
        return (
            np.array([-1.0, 0.0, 1.0], dtype=np.float64),
            np.array([1.0 / 3.0, 4.0 / 3.0, 1.0 / 3.0], dtype=np.float64),
        )

    # Interior Lobatto nodes are roots of P'_{n-1}(x)
    coeff = np.zeros(n, dtype=np.float64)
    coeff[-1] = 1.0
    dcoeff = np.polynomial.legendre.legder(coeff)
    interior = np.sort(np.real(np.polynomial.legendre.legroots(dcoeff)))
    x = np.concatenate([[-1.0], interior, [1.0]]).astype(np.float64)
    p_val = np.polynomial.legendre.legval(x, coeff)
    w = (2.0 / (n * (n - 1) * (p_val * p_val))).astype(np.float64)
    return x, w


def _make_interface_quadrature(
    face_ref: ReferenceElement,
    scheme: Literal["lobatto", "gauss"],
    quadrature_degree: int | None = None,
) -> QuadratureRule:
    """Build Gauss-Lobatto / Newton-Cotes or Gauss-Legendre quadrature on ``face_ref``."""
    ct = face_ref.cell_type
    deg = face_ref.degree

    if scheme == "gauss":
        qdeg = max(2, 2 * deg) if quadrature_degree is None else int(quadrature_degree)
        return make_quadrature(ct, qdeg)

    if scheme != "lobatto":
        raise ValueError(
            f"Unsupported quadrature_scheme {scheme!r}; expected 'lobatto' or 'gauss'."
        )

    if ct == CellType.INTERVAL:
        n_pts = (
            max(2, deg + 1)
            if quadrature_degree is None
            else max(2, (int(quadrature_degree) + 3) // 2)
        )
        x, w = _gauss_lobatto_1d(n_pts)
        qdeg_eff = 2 * n_pts - 3
        return QuadratureRule(
            points=x[:, None],
            weights=w,
            degree=qdeg_eff,
            cell_type=ct,
        )

    if ct == CellType.QUAD:
        n_pts = (
            max(2, deg + 1)
            if quadrature_degree is None
            else max(2, (int(quadrature_degree) + 3) // 2)
        )
        x, w = _gauss_lobatto_1d(n_pts)
        xx, yy = np.meshgrid(x, x, indexing="ij")
        pts = np.stack([xx.ravel(), yy.ravel()], axis=-1)
        wts = (w[:, None] * w[None, :]).ravel()
        return QuadratureRule(
            points=pts,
            weights=wts,
            degree=2 * n_pts - 3,
            cell_type=ct,
        )

    if ct == CellType.TRIANGLE:
        if deg == 1 and (quadrature_degree is None or quadrature_degree <= 1):
            pts = np.array(
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64
            )
            wts = np.full(3, 1.0 / 6.0, dtype=np.float64)
            return QuadratureRule(points=pts, weights=wts, degree=1, cell_type=ct)
        qdeg = max(2 * deg, 2) if quadrature_degree is None else int(quadrature_degree)
        return make_quadrature(ct, qdeg)

    raise ValueError(f"Unsupported interface facet cell type: {ct}.")


def _resolve_face_reference_element(dim: int, n_coh_nodes: int) -> ReferenceElement:
    """Resolve the single-side facet :class:`ReferenceElement` from ``(dim, 2 * N_f)``."""
    if n_coh_nodes < 4 or n_coh_nodes % 2 != 0:
        raise ValueError(
            f"Cohesive interface cells must have an even node count >= 4, got {n_coh_nodes}."
        )
    n_f = n_coh_nodes // 2
    if dim == 2:
        if n_f == 2:
            return get_reference_element(CellType.INTERVAL, 1)
        if n_f == 3:
            return get_reference_element(CellType.INTERVAL, 2)
        raise ValueError(
            f"Unsupported 2D cohesive interface with {n_coh_nodes} nodes "
            f"(expected 4 for Line2 or 6 for Line3)."
        )
    if dim == 3:
        if n_f == 3:
            return get_reference_element(CellType.TRIANGLE, 1)
        if n_f == 4:
            return get_reference_element(CellType.QUAD, 1)
        if n_f == 6:
            return get_reference_element(CellType.TRIANGLE, 2)
        if n_f == 9:
            return get_reference_element(CellType.QUAD, 2)
        raise ValueError(
            f"Unsupported 3D cohesive interface with {n_coh_nodes} nodes "
            f"(expected 6 for Tri3, 8 for Quad4, 12 for Tri6, or 18 for Quad9)."
        )
    raise ValueError(f"CohesiveInterface requires spatial dimension D in {{2, 3}}, got D={dim}.")


def _infer_orientation_signs(
    mesh: Mesh | None,
    verts_np: np.ndarray,
    cells_np: np.ndarray,
    n_f: int,
) -> np.ndarray:
    """Infer ``+1/-1`` normal signs so ``n`` always points outward from minus face ``b`` to plus face ``t``."""
    n_elem = cells_np.shape[0]
    signs = np.ones((n_elem,), dtype=np.float64)
    if mesh is None or n_elem == 0:
        return signs
    dim = verts_np.shape[1]
    if mesh.cell_type.topological_dim != dim:
        return signs

    bulk_ref = get_reference_element(mesh.cell_type, mesh.degree)
    floc = np.asarray(bulk_ref.facet_local_nodes, dtype=np.intp)
    if floc.shape[1] != n_f:
        return signs

    # Map sorted facet node tuple -> list of outward-oriented bulk facet node rows
    facet_lookup: dict[tuple[int, ...], list[np.ndarray]] = {}
    all_bulk_facets = mesh.cells[:, floc].reshape(-1, n_f)
    for f_row in all_bulk_facets:
        key = tuple(sorted(int(v) for v in f_row))
        facet_lookup.setdefault(key, []).append(f_row)

    for e in range(n_elem):
        b_row = cells_np[e, :n_f]
        t_row = cells_np[e, n_f:]
        b_key = tuple(sorted(int(v) for v in b_row))
        t_key = tuple(sorted(int(v) for v in t_row))
        if b_key == t_key:
            continue
        matches = facet_lookup.get(b_key)
        if matches is None or len(matches) != 1:
            continue
        f_out = matches[0]
        if dim == 2:
            if int(b_row[0]) == int(f_out[1]) and int(b_row[1]) == int(f_out[0]):
                signs[e] = -1.0
        elif dim == 3:
            v_b1 = verts_np[b_row[1]] - verts_np[b_row[0]]
            v_b2 = verts_np[b_row[2]] - verts_np[b_row[0]]
            n_b = np.cross(v_b1, v_b2)
            v_o1 = verts_np[f_out[1]] - verts_np[f_out[0]]
            v_o2 = verts_np[f_out[2]] - verts_np[f_out[0]]
            n_o = np.cross(v_o1, v_o2)
            if float(np.dot(n_b, n_o)) < 0.0:
                signs[e] = -1.0

    return signs


def _compute_midsurface_frame(
    coords_mid: jax.Array,
    phi: jax.Array,
    dphi_dxi: jax.Array,
    weights: jax.Array,
    orient_signs: jax.Array,
    thickness: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute orthonormal frame ``R in SO(D)`` (``(E_c, Q_c, D, D)``), ``x_q``, and ``dsW``.

    Row 0 of ``R[e, q]`` is the unit normal ``n`` from minus face ``b`` to plus face ``t``;
    rows ``1..D-1`` are mutually orthogonal unit tangents with ``det(R[e, q]) == +1``.
    """
    dim = coords_mid.shape[-1]
    x_q = jnp.einsum("qn,end->eqd", phi, coords_mid)  # (E_c, Q_c, D)
    s_eq = orient_signs[:, None]  # (E_c, 1)

    if dim == 2:
        a1 = jnp.einsum("end,qn->eqd", coords_mid, dphi_dxi[:, :, 0])  # (E_c, Q_c, 2)
        ds_sq = jnp.sum(a1 * a1, axis=-1)
        ds_safe = jnp.sqrt(jnp.where(ds_sq > 1.0e-30, ds_sq, 1.0))
        ds = jnp.where(ds_sq > 1.0e-30, ds_safe, 0.0)
        n_raw = s_eq[..., None] * jnp.stack([a1[..., 1], -a1[..., 0]], axis=-1)
        n_vec = n_raw / ds_safe[..., None]
        # t1 = [-n_y, n_x] guarantees R @ R.T == I_2 and det(R) == +1 in SO(2)
        t1_vec = jnp.stack([-n_vec[..., 1], n_vec[..., 0]], axis=-1)
        R = jnp.stack([n_vec, t1_vec], axis=-2)  # (E_c, Q_c, 2, 2)
        dsW = float(thickness) * ds * weights[None, :]
        return R, x_q, dsW

    if dim == 3:
        a1 = jnp.einsum("end,qn->eqd", coords_mid, dphi_dxi[:, :, 0])  # (E_c, Q_c, 3)
        a2 = jnp.einsum("end,qn->eqd", coords_mid, dphi_dxi[:, :, 1])  # (E_c, Q_c, 3)
        n_raw = s_eq[..., None] * jnp.cross(a1, a2)
        ja_sq = jnp.sum(n_raw * n_raw, axis=-1)
        ja_safe = jnp.sqrt(jnp.where(ja_sq > 1.0e-30, ja_sq, 1.0))
        ja = jnp.where(ja_sq > 1.0e-30, ja_safe, 0.0)
        n_vec = n_raw / ja_safe[..., None]

        # Project first parametric tangent orthogonal to n_vec and normalize
        a1_proj = a1 - jnp.sum(a1 * n_vec, axis=-1, keepdims=True) * n_vec
        t1_sq = jnp.sum(a1_proj * a1_proj, axis=-1)
        t1_norm = jnp.sqrt(jnp.where(t1_sq > 1.0e-30, t1_sq, 1.0))
        t1_vec = a1_proj / t1_norm[..., None]
        # t2 = n x t1 completes right-handed frame in SO(3) (det(R) == +1)
        t2_vec = jnp.cross(n_vec, t1_vec)
        R = jnp.stack([n_vec, t1_vec, t2_vec], axis=-2)  # (E_c, Q_c, 3, 3)
        dsW = ja * weights[None, :]
        return R, x_q, dsW

    raise ValueError(f"Unsupported spatial dimension D={dim}.")


def _param_elem_axes(params: Any, n_elem: int) -> Any:
    return jax.tree_util.tree_map(
        lambda leaf: 0
        if (
            leaf is not None
            and hasattr(leaf, "ndim")
            and leaf.ndim >= 1
            and n_elem > 0
            and leaf.shape[0] == n_elem
        )
        else None,
        params,
        is_leaf=lambda x: x is None,
    )


def _state_elem_axes(state: Any, n_elem: int) -> Any:
    return jax.tree_util.tree_map(
        lambda leaf: 0
        if (
            leaf is not None
            and hasattr(leaf, "ndim")
            and leaf.ndim >= 1
            and n_elem > 0
            and leaf.shape[0] == n_elem
        )
        else None,
        state,
        is_leaf=lambda x: x is None,
    )


class CohesiveInterface(ElementContribution):
    """Zero-thickness 2D/3D cohesive zone element contribution for :class:`Problem`.

    Supports:
    - 2D interfaces: ``Line2`` (4-node ``[b0, b1, t0, t1]``) and ``Line3``
      (6-node ``[b0, b1, b2, t0, t1, t2]``).
    - 3D surface interfaces: ``Tri3`` (6-node) and ``Quad4`` (8-node), plus
      quadratic ``Tri6`` (12-node) and ``Quad9`` (18-node).
    - Gauss-Lobatto / Newton-Cotes (``quadrature_scheme="lobatto"``) and
      Gauss-Legendre (``quadrature_scheme="gauss"``) integration.
    - Reference or corotational (``corotational=True``) mid-surface frames ``R in SO(D)``.
    """

    def __init__(
        self,
        mesh_or_vertices: Mesh | FunctionSpace | np.ndarray | jax.Array,
        interface_cells: np.ndarray | jax.Array,
        law: TractionSeparationLaw,
        *,
        quadrature_scheme: Literal["lobatto", "gauss"] = "lobatto",
        quadrature_degree: int | None = None,
        corotational: bool = False,
        thickness: float = 1.0,
        orient_normals: bool = True,
    ) -> None:
        if isinstance(mesh_or_vertices, FunctionSpace):
            mesh: Mesh | None = mesh_or_vertices.mesh
            verts_np = np.asarray(mesh.vertices, dtype=np.float64)
        elif isinstance(mesh_or_vertices, Mesh):
            mesh = mesh_or_vertices
            verts_np = np.asarray(mesh.vertices, dtype=np.float64)
        else:
            mesh = None
            verts_np = np.asarray(mesh_or_vertices, dtype=np.float64)

        if verts_np.ndim != 2 or verts_np.shape[1] not in (2, 3):
            raise ValueError(
                f"Expected vertices of shape (V, D) with D in {{2, 3}}, got {verts_np.shape}."
            )
        dim = int(verts_np.shape[1])

        if not isinstance(law, TractionSeparationLaw):
            raise TypeError(
                f"Expected TractionSeparationLaw instance, got {type(law).__name__}."
            )
        if law.dim != dim:
            raise ValueError(
                f"Cohesive law dim ({law.dim}) does not match mesh spatial dim ({dim})."
            )
        if float(thickness) <= 0.0:
            raise ValueError(f"Interface thickness must be positive, got {thickness}.")

        cells_np = np.asarray(interface_cells, dtype=np.int32)
        if cells_np.ndim != 2:
            raise ValueError(
                f"interface_cells must be 2D (E_c, 2 * N_f), got shape {cells_np.shape}."
            )
        if cells_np.size > 0 and (
            cells_np.min() < 0 or cells_np.max() >= verts_np.shape[0]
        ):
            raise ValueError("interface_cells contains out-of-range vertex indices.")

        face_ref = _resolve_face_reference_element(dim, int(cells_np.shape[1]))
        quad_rule = _make_interface_quadrature(
            face_ref, quadrature_scheme, quadrature_degree
        )
        phi_np, dphi_np = face_ref.tabulate(quad_rule.points)

        n_elem = int(cells_np.shape[0])
        n_f = int(face_ref.n_nodes)
        n_coh_nodes = 2 * n_f
        n_edofs = n_coh_nodes * dim

        orient_np = (
            _infer_orientation_signs(mesh, verts_np, cells_np, n_f)
            if orient_normals
            else np.ones((n_elem,), dtype=np.float64)
        )

        # Build node-interleaved global DOF table (E_c, 2 * N_f * D)
        edofs_np = (
            cells_np[:, :, None] * dim + np.arange(dim, dtype=np.int32)[None, None, :]
        ).reshape(n_elem, n_edofs).astype(np.int32)

        self.mesh = mesh
        self.dim = dim
        self.law = law
        self.face_element = face_ref
        self.quadrature = quad_rule
        self.quadrature_scheme = quadrature_scheme
        self.corotational = bool(corotational)
        self.thickness = float(thickness)
        self.n_elements = n_elem
        self.n_face_nodes = n_f
        self.n_quad = int(quad_rule.n_points)
        self.n_edofs = n_edofs

        self.is_linear = False
        self.is_stateful = bool(law.is_stateful)
        self.is_symmetric = bool(law.is_symmetric) and not self.corotational

        self._interface_cells_np = cells_np
        self._elem_dofs_np = edofs_np
        self._elem_dofs_jax = jnp.asarray(edofs_np, dtype=jnp.int32)
        self._cells_minus = jnp.asarray(cells_np[:, :n_f], dtype=jnp.int32)
        self._cells_plus = jnp.asarray(cells_np[:, n_f:], dtype=jnp.int32)

        verts_jax = jnp.asarray(verts_np, dtype=jnp.float64)
        self._X_minus = verts_jax[self._cells_minus]  # (E_c, N_f, D)
        self._X_plus = verts_jax[self._cells_plus]  # (E_c, N_f, D)
        self._phi = jnp.asarray(phi_np, dtype=jnp.float64)  # (Q_c, N_f)
        self._dphi_dxi = jnp.asarray(dphi_np, dtype=jnp.float64)  # (Q_c, N_f, P_f)
        self._weights = jnp.asarray(quad_rule.weights, dtype=jnp.float64)  # (Q_c,)
        self._orient_signs = jnp.asarray(orient_np, dtype=jnp.float64)  # (E_c,)

        # Precompute reference mid-surface frame and validate non-degeneracy
        X_mid_ref = 0.5 * (self._X_minus + self._X_plus)
        R_ref, x_q_ref, dsW_ref = _compute_midsurface_frame(
            X_mid_ref,
            self._phi,
            self._dphi_dxi,
            self._weights,
            self._orient_signs,
            self.thickness,
        )
        if n_elem > 0:
            min_dsw = float(jnp.min(dsW_ref))
            if not np.isfinite(min_dsw) or min_dsw <= 0.0:
                raise ValueError(
                    f"Degenerate cohesive interface element detected (min dsW = {min_dsw:.6e})."
                )
        self._R_ref = R_ref
        self._x_q_ref = x_q_ref
        self._dsW_ref = dsW_ref

    @property
    def interface_cells(self) -> np.ndarray:
        """Interface connectivity of shape ``(E_c, 2 * N_f)`` (``int32``)."""
        return self._interface_cells_np

    @property
    def elem_dofs_np(self) -> np.ndarray:
        return self._elem_dofs_np

    @property
    def elem_dofs(self) -> jax.Array:
        return self._elem_dofs_jax

    def default_params(self) -> Any:
        return self.law.default_params()

    def init_state(self) -> Any:
        if not self.is_stateful:
            return None
        return self.law.init_state(self.n_elements, self.n_quad)

    def _extract_face_displacements(
        self, u_flat: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        u_e = jnp.asarray(u_flat, dtype=jnp.float64)[self._elem_dofs_jax]
        u_e_3d = u_e.reshape(self.n_elements, 2 * self.n_face_nodes, self.dim)
        return u_e_3d[:, : self.n_face_nodes, :], u_e_3d[:, self.n_face_nodes :, :]

    def frame_at(
        self, u_flat: jax.Array | None = None
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return ``(R, x_q, dsW)`` at reference (or deformed mid-surface if ``corotational=True``)."""
        if not self.corotational or u_flat is None:
            return self._R_ref, self._x_q_ref, self._dsW_ref
        u_minus, u_plus = self._extract_face_displacements(u_flat)
        x_mid = 0.5 * ((self._X_minus + u_minus) + (self._X_plus + u_plus))
        return _compute_midsurface_frame(
            x_mid,
            self._phi,
            self._dphi_dxi,
            self._weights,
            self._orient_signs,
            self.thickness,
        )

    def _element_forces_and_state(
        self,
        u_minus: jax.Array,
        u_plus: jax.Array,
        params: Any,
        state_old: Any,
    ) -> tuple[jax.Array, Any]:
        """Compute cohesive element internal forces ``(E_c, 2 * N_f, D)`` and updated state."""
        p_eff = self.default_params() if params is None else params
        st_in = self.init_state() if (self.is_stateful and state_old is None) else state_old

        if self.corotational:
            x_mid = 0.5 * ((self._X_minus + u_minus) + (self._X_plus + u_plus))
            R, _, dsW = _compute_midsurface_frame(
                x_mid,
                self._phi,
                self._dphi_dxi,
                self._weights,
                self._orient_signs,
                self.thickness,
            )
        else:
            R = self._R_ref
            dsW = self._dsW_ref

        u_jump_nodal = u_plus - u_minus  # (E_c, N_f, D)
        u_jump_q = jnp.einsum("qn,end->eqd", self._phi, u_jump_nodal)  # (E_c, Q_c, D)
        delta_loc = jnp.einsum("eqij,eqj->eqi", R, u_jump_q)  # (E_c, Q_c, D)

        traction_loc, state_new = self.law.evaluate(delta_loc, st_in, p_eff)
        traction_glob = jnp.einsum("eqji,eqj->eqi", R, traction_loc)  # R^T @ t_loc

        # Virtual work: int t_glob . (delta u^+ - delta u^-) dGamma
        f_plus = jnp.einsum("qn,eqd,eq->end", self._phi, traction_glob, dsW)
        r_elem = jnp.concatenate([-f_plus, f_plus], axis=1)  # (E_c, 2 * N_f, D)
        return r_elem, state_new

    def assemble_residual(
        self,
        u_flat: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_dofs: int,
    ) -> jax.Array:
        if self.n_elements == 0:
            return jnp.zeros((n_dofs,), dtype=jnp.float64)
        u_minus, u_plus = self._extract_face_displacements(u_flat)
        r_elem, _ = self._element_forces_and_state(u_minus, u_plus, params, state)
        r_flat_e = r_elem.reshape(self.n_elements, self.n_edofs)
        return (
            jnp.zeros((n_dofs,), dtype=jnp.float64)
            .at[self._elem_dofs_jax]
            .add(r_flat_e)
        )

    def assemble_element_stiffness(
        self,
        u_flat: jax.Array | None,
        params: Any,
        state: Any = None,
    ) -> jax.Array:
        if self.n_elements == 0:
            return jnp.zeros((0, self.n_edofs, self.n_edofs), dtype=jnp.float64)

        u_e_flat = (
            jnp.zeros((self.n_elements, self.n_edofs), dtype=jnp.float64)
            if u_flat is None
            else jnp.asarray(u_flat, dtype=jnp.float64)[self._elem_dofs_jax]
        )
        p_eff = self.default_params() if params is None else params
        p_axes = self.law.param_element_axes(p_eff, self.n_elements)
        n_f = self.n_face_nodes
        dim = self.dim

        if self.is_stateful:
            st_eff = self.init_state() if state is None else state
            st_axes = _state_elem_axes(st_eff, self.n_elements)

            if self.corotational:
                def _single_corot_stateful(
                    u_el_flat: jax.Array,
                    xm_el: jax.Array,
                    xp_el: jax.Array,
                    s_el: jax.Array,
                    p_el: Any,
                    st_el: Any,
                ) -> jax.Array:
                    u_3d = u_el_flat.reshape(2 * n_f, dim)
                    um = u_3d[:n_f][None, ...]
                    up = u_3d[n_f:][None, ...]
                    x_mid = 0.5 * ((xm_el[None, ...] + um) + (xp_el[None, ...] + up))
                    R_e, _, dsW_e = _compute_midsurface_frame(
                        x_mid,
                        self._phi,
                        self._dphi_dxi,
                        self._weights,
                        s_el[None],
                        self.thickness,
                    )
                    jump_q = jnp.einsum("qn,end->eqd", self._phi, up - um)
                    d_loc = jnp.einsum("eqij,eqj->eqi", R_e, jump_q)
                    p_b = jax.tree_util.tree_map(
                        lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                        p_el,
                        p_axes,
                        is_leaf=lambda x: x is None,
                    )
                    st_b = jax.tree_util.tree_map(
                        lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                        st_el,
                        st_axes,
                        is_leaf=lambda x: x is None,
                    )
                    t_loc, _ = self.law.evaluate(d_loc, st_b, p_b)
                    t_glob = jnp.einsum("eqji,eqj->eqi", R_e, t_loc)
                    fp = jnp.einsum("qn,eqd,eq->end", self._phi, t_glob, dsW_e)
                    return jnp.concatenate([-fp[0], fp[0]], axis=0).ravel()

                return jax.vmap(
                    jax.jacfwd(_single_corot_stateful, argnums=0),
                    in_axes=(0, 0, 0, 0, p_axes, st_axes),
                )(
                    u_e_flat,
                    self._X_minus,
                    self._X_plus,
                    self._orient_signs,
                    p_eff,
                    st_eff,
                )

            def _single_ref_stateful(
                u_el_flat: jax.Array,
                R_el: jax.Array,
                dsW_el: jax.Array,
                p_el: Any,
                st_el: Any,
            ) -> jax.Array:
                u_3d = u_el_flat.reshape(2 * n_f, dim)
                jump_nodal = (u_3d[n_f:] - u_3d[:n_f])[None, ...]
                jump_q = jnp.einsum("qn,end->eqd", self._phi, jump_nodal)
                d_loc = jnp.einsum("qij,eqj->eqi", R_el, jump_q)
                p_b = jax.tree_util.tree_map(
                    lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                    p_el,
                    p_axes,
                    is_leaf=lambda x: x is None,
                )
                st_b = jax.tree_util.tree_map(
                    lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                    st_el,
                    st_axes,
                    is_leaf=lambda x: x is None,
                )
                t_loc, _ = self.law.evaluate(d_loc, st_b, p_b)
                t_glob = jnp.einsum("qji,qj->qi", R_el, t_loc[0])
                fp = jnp.einsum("qn,qd,q->nd", self._phi, t_glob, dsW_el)
                return jnp.concatenate([-fp, fp], axis=0).ravel()

            return jax.vmap(
                jax.jacfwd(_single_ref_stateful, argnums=0),
                in_axes=(0, 0, 0, p_axes, st_axes),
            )(u_e_flat, self._R_ref, self._dsW_ref, p_eff, st_eff)

        if self.corotational:
            def _single_corot(
                u_el_flat: jax.Array,
                xm_el: jax.Array,
                xp_el: jax.Array,
                s_el: jax.Array,
                p_el: Any,
            ) -> jax.Array:
                u_3d = u_el_flat.reshape(2 * n_f, dim)
                um = u_3d[:n_f][None, ...]
                up = u_3d[n_f:][None, ...]
                x_mid = 0.5 * ((xm_el[None, ...] + um) + (xp_el[None, ...] + up))
                R_e, _, dsW_e = _compute_midsurface_frame(
                    x_mid,
                    self._phi,
                    self._dphi_dxi,
                    self._weights,
                    s_el[None],
                    self.thickness,
                )
                jump_q = jnp.einsum("qn,end->eqd", self._phi, up - um)
                d_loc = jnp.einsum("eqij,eqj->eqi", R_e, jump_q)
                p_b = jax.tree_util.tree_map(
                    lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                    p_el,
                    p_axes,
                    is_leaf=lambda x: x is None,
                )
                t_loc, _ = self.law.evaluate(d_loc, None, p_b)
                t_glob = jnp.einsum("eqji,eqj->eqi", R_e, t_loc)
                fp = jnp.einsum("qn,eqd,eq->end", self._phi, t_glob, dsW_e)
                return jnp.concatenate([-fp[0], fp[0]], axis=0).ravel()

            return jax.vmap(
                jax.jacfwd(_single_corot, argnums=0),
                in_axes=(0, 0, 0, 0, p_axes),
            )(u_e_flat, self._X_minus, self._X_plus, self._orient_signs, p_eff)

        def _single_ref(
            u_el_flat: jax.Array,
            R_el: jax.Array,
            dsW_el: jax.Array,
            p_el: Any,
        ) -> jax.Array:
            u_3d = u_el_flat.reshape(2 * n_f, dim)
            jump_nodal = (u_3d[n_f:] - u_3d[:n_f])[None, ...]
            jump_q = jnp.einsum("qn,end->eqd", self._phi, jump_nodal)
            d_loc = jnp.einsum("qij,eqj->eqi", R_el, jump_q)
            p_b = jax.tree_util.tree_map(
                lambda leaf, ax: leaf[None, ...] if ax == 0 else leaf,
                p_el,
                p_axes,
                is_leaf=lambda x: x is None,
            )
            t_loc, _ = self.law.evaluate(d_loc, None, p_b)
            t_glob = jnp.einsum("qji,qj->qi", R_el, t_loc[0])
            fp = jnp.einsum("qn,qd,q->nd", self._phi, t_glob, dsW_el)
            return jnp.concatenate([-fp, fp], axis=0).ravel()

        return jax.vmap(
            jax.jacfwd(_single_ref, argnums=0),
            in_axes=(0, 0, 0, p_axes),
        )(u_e_flat, self._R_ref, self._dsW_ref, p_eff)

    def update_state(
        self,
        u_flat: jax.Array,
        state_old: Any,
        params: Any,
    ) -> Any:
        if not self.is_stateful or self.n_elements == 0:
            return state_old
        u_minus, u_plus = self._extract_face_displacements(u_flat)
        _, state_new = self._element_forces_and_state(u_minus, u_plus, params, state_old)
        return state_new

    def evaluate_fields(
        self,
        u_flat: jax.Array,
        state: Any = None,
        params: Any = None,
    ) -> dict[str, jax.Array | Any]:
        """Evaluate post-step cohesive kinematics and tractions at quadrature points.

        When ``state`` is not ``None`` (e.g. ``sol.contrib_states[i]``), it is treated
        as the already-committed post-step ``state_new`` so viscous or history variables
        are never advanced a second time.
        """
        p_eff = self.default_params() if params is None else params
        if self.n_elements == 0:
            empty_v = jnp.zeros((0, self.n_quad, self.dim), dtype=jnp.float64)
            empty_s = jnp.zeros((0, self.n_quad), dtype=jnp.float64)
            return {
                "delta_local": empty_v,
                "traction_local": empty_v,
                "traction_global": empty_v,
                "quadrature_coords": empty_v,
                "dsW": empty_s,
                "state": state,
            }

        u_minus, u_plus = self._extract_face_displacements(u_flat)
        R, x_q, dsW = self.frame_at(u_flat)
        u_jump_q = jnp.einsum("qn,end->eqd", self._phi, u_plus - u_minus)
        delta_loc = jnp.einsum("eqij,eqj->eqi", R, u_jump_q)

        if state is not None:
            traction_loc = self.law.evaluate_committed(delta_loc, state, p_eff)
            state_out = state
        else:
            st0 = self.init_state() if self.is_stateful else None
            traction_loc, state_out = self.law.evaluate(delta_loc, st0, p_eff)

        traction_glob = jnp.einsum("eqji,eqj->eqi", R, traction_loc)
        return {
            "delta_local": delta_loc,
            "traction_local": traction_loc,
            "traction_global": traction_glob,
            "quadrature_coords": x_q,
            "dsW": dsW,
            "state": state_out,
        }


def insert_cohesive_interface(
    mesh: Mesh,
    region_a: str | int,
    region_b: str | int,
) -> tuple[Mesh, np.ndarray]:
    """Split ``mesh`` along the interior interface between ``region_a`` (``-``) and ``region_b`` (``+``).

    Enforces:
    - Outward facet orientation from ``region_a`` into ``region_b`` on ``[b_0, ..., b_{N_f-1}]``.
    - Exact point-wise spatial correspondence ``split_mesh.vertices[t_k] == split_mesh.vertices[b_k]``
      for every ``k = 0 .. N_f - 1`` (guaranteeing exact zero jump under rigid-body motion).
    - Remapping of ``facet_tags`` on ``region_b`` boundary facets touching duplicated interface vertices.
    """
    if mesh.dim not in (2, 3):
        raise ValueError(
            f"insert_cohesive_interface requires a 2D or 3D mesh, got dim={mesh.dim}."
        )
    if mesh.cell_tags is None:
        raise ValueError(
            "Mesh has no cell_tags; assign regions via mesh.with_regions(...) before splitting."
        )

    tag_a = mesh.resolve_region_tag(region_a)
    tag_b = mesh.resolve_region_tag(region_b)
    if tag_a == tag_b:
        raise ValueError(
            f"region_a ({region_a!r}) and region_b ({region_b!r}) must resolve to distinct tags."
        )

    cells_a_idx = mesh.cells_in_region(tag_a)
    cells_b_idx = mesh.cells_in_region(tag_b)
    if cells_a_idx.size == 0 or cells_b_idx.size == 0:
        raise ValueError(
            f"Regions {region_a!r} ({cells_a_idx.size} cells) and {region_b!r} "
            f"({cells_b_idx.size} cells) must both be non-empty."
        )

    ref = get_reference_element(mesh.cell_type, mesh.degree)
    facet_local = np.asarray(ref.facet_local_nodes, dtype=np.intp)
    n_facets_per_cell, n_f = facet_local.shape

    # Collect unordered facet keys for all cells in region_b
    b_facets_all = mesh.cells[cells_b_idx][:, facet_local].reshape(-1, n_f)
    b_facet_keys: set[tuple[int, ...]] = {
        tuple(sorted(int(v) for v in row)) for row in b_facets_all
    }

    # Find shared facets on region_a in region_a's exact outward facet node order
    shared_facets_a_list: list[np.ndarray] = []
    shared_keys: set[tuple[int, ...]] = set()
    a_facets_3d = mesh.cells[cells_a_idx][:, facet_local]
    for e_loc in range(cells_a_idx.shape[0]):
        for lf in range(n_facets_per_cell):
            f_row = a_facets_3d[e_loc, lf]
            key = tuple(sorted(int(v) for v in f_row))
            if key in b_facet_keys:
                shared_facets_a_list.append(f_row)
                shared_keys.add(key)

    if not shared_facets_a_list:
        raise ValueError(
            f"No shared interior facets found between regions {region_a!r} and {region_b!r}."
        )

    shared_facets_a = np.asarray(shared_facets_a_list, dtype=np.int32)  # (E_coh, N_f)

    # Duplicate unique interface vertices for region_b (+)
    iface_verts = np.unique(shared_facets_a.ravel()).astype(np.int32)
    n_orig_verts = mesh.n_vertices
    n_dup = int(iface_verts.shape[0])

    dup_map = np.arange(n_orig_verts, dtype=np.int32)
    dup_map[iface_verts] = np.arange(
        n_orig_verts, n_orig_verts + n_dup, dtype=np.int32
    )

    new_vertices = np.vstack([mesh.vertices, mesh.vertices[iface_verts]])
    new_cells = mesh.cells.copy()
    new_cells[cells_b_idx] = dup_map[mesh.cells[cells_b_idx]]

    # Point-wise paired cohesive connectivity: [b_0..b_{N_f-1}, t_0..t_{N_f-1}]
    paired_plus = dup_map[shared_facets_a]
    interface_cells = np.hstack([shared_facets_a, paired_plus]).astype(np.int32)

    # Remap facet_tags on region_b exterior/non-interface facets touching duplicated vertices
    new_facet_tags: tuple[np.ndarray, np.ndarray] | None = None
    if mesh.facet_tags is not None:
        old_f_conn, old_f_ids = mesh.facet_tags
        b_non_shared_keys = b_facet_keys - shared_keys
        remapped_conn = old_f_conn.copy()
        for f_idx in range(old_f_conn.shape[0]):
            fkey = tuple(sorted(int(v) for v in old_f_conn[f_idx]))
            if fkey in b_non_shared_keys:
                remapped_conn[f_idx] = dup_map[old_f_conn[f_idx]]
        new_facet_tags = (remapped_conn.astype(np.int32), old_f_ids.copy())

    split_mesh = Mesh(
        vertices=new_vertices,
        cells=new_cells,
        cell_type=mesh.cell_type,
        degree=mesh.degree,
        cell_tags=mesh.cell_tags.copy(),
        region_names=dict(mesh.region_names),
        facet_tags=new_facet_tags,
        boundary_names=dict(mesh.boundary_names),
    )
    return split_mesh, interface_cells
