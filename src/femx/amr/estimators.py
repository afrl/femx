"""Physics-agnostic a posteriori error estimators and hp-smoothness indicators.

Provides:
- :func:`kelly_error_estimator`: residual + normal constitutive flux jump estimator
  across 1D, 2D, and 3D (conforming, mixed-$p$, and non-conforming hanging interfaces).
- :func:`zz_error_estimator`: Zienkiewicz-Zhu continuous recovered-flux estimator
  (defaulting to ``consistent_l2`` with hanging-node continuity enforcement).
- :func:`estimate_hp_smoothness`: modal/inter-element smoothness indicator $\\alpha_K \\in [0, 1]$
  for automatic $h$- vs $p$-refinement selection.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jetsci.jax_linear import JacobiPreconditioner, solve_batched_direct, solve_cg

from ..fem.assembly import _eval_body_force
from ..fem.bcs import (
    ConstraintSystem,
    DirichletBC,
    MultiPointConstraint,
    NeumannBC,
    _evaluate_bc_values_jax,
    _resolve_neumann_facet_blocks,
    _split_multi_block_neumann_value,
)
from ..fem.fields import FieldOutput
from ..fem.geometry import (
    _closed_form_det_and_inv,
    compute_facet_geometry_from_tabulated,
)
from ..fem.hanging import _invert_edge_xi, _invert_face_xi
from ..fem.space import ElementBatch, FunctionSpace
from ..mesh.mesh import _infer_facet_type_and_degree
from ..physics.base import PhysicsModel
from ..physics.regions import RegionPhysics
from ..problem import Problem, Solution
from ..reference.elements import (
    CellType,
    _accurate_inv,
    _eval_orthonormal_legendre_1d_np,
    _eval_pkd_tet_np,
    _eval_pkd_triangle_np,
    get_reference_element,
)
from ..reference.quadrature import make_quadrature

# Canonical derived-quantity keys holding post-commit constitutive flux on stateful models.
_STATEFUL_FLUX_KEYS: tuple[str, ...] = (
    "grad_flux",
    "stress",
    "flux",
    "cauchy_stress",
    "first_piola_kirchhoff_stress",
)


# ---------------------------------------------------------------------------
# Reference-Element Projection & Modal Caches
# ---------------------------------------------------------------------------

_REF_L2_PROJ_CACHE: dict[tuple[CellType, int, int], np.ndarray] = {}
_REF_NODE_DPHI_CACHE: dict[tuple[CellType, int], np.ndarray] = {}
_MODAL_BASIS_CACHE: dict[tuple[CellType, int], tuple[np.ndarray, np.ndarray]] = {}


def _get_ref_node_dphi(cell_type: CellType, degree: int) -> np.ndarray:
    """Return cached ``(N_b, N_b, P)`` parametric derivatives at reference Lagrange nodes."""
    key = (cell_type, int(degree))
    cached = _REF_NODE_DPHI_CACHE.get(key)
    if cached is not None:
        return cached
    ref = get_reference_element(cell_type, degree)
    _, dphi = ref.tabulate(ref.reference_nodes)
    dphi = dphi.copy()
    dphi.setflags(write=False)
    _REF_NODE_DPHI_CACHE[key] = dphi
    return dphi


def _get_ref_quad_to_nodal_projector(
    cell_type: CellType, degree: int, quad_degree: int
) -> np.ndarray:
    """Return cached ``(N_b, Q_b)`` local $L^2(\\hat{K})$ projector from quad points to nodes."""
    key = (cell_type, int(degree), int(quad_degree))
    cached = _REF_L2_PROJ_CACHE.get(key)
    if cached is not None:
        return cached
    ref = get_reference_element(cell_type, degree)
    qrule = make_quadrature(cell_type, quad_degree)
    phi, _ = ref.tabulate(qrule.points)
    w = qrule.weights
    M = phi.T @ (w[:, None] * phi)
    P = _accurate_inv(M) @ (phi.T * w[None, :])
    P.setflags(write=False)
    _REF_L2_PROJ_CACHE[key] = P
    return P


def _get_modal_transform(
    cell_type: CellType, degree: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(C_modal, mode_degrees)`` mapping element nodal values to orthonormal modes."""
    p = int(degree)
    key = (cell_type, p)
    cached = _MODAL_BASIS_CACHE.get(key)
    if cached is not None:
        return cached

    ref = get_reference_element(cell_type, p)
    xi = ref.reference_nodes

    if cell_type == CellType.INTERVAL:
        V, _ = _eval_orthonormal_legendre_1d_np(xi[:, 0], p)
        degs = np.arange(p + 1, dtype=np.int32)
    elif cell_type == CellType.QUAD:
        lx, _ = _eval_orthonormal_legendre_1d_np(xi[:, 0], p)
        ly, _ = _eval_orthonormal_legendre_1d_np(xi[:, 1], p)
        cols: list[np.ndarray] = []
        deg_list: list[int] = []
        for i in range(p + 1):
            for j in range(p + 1):
                cols.append(lx[:, i] * ly[:, j])
                deg_list.append(max(i, j))
        V = np.column_stack(cols)
        degs = np.asarray(deg_list, dtype=np.int32)
    elif cell_type == CellType.HEXAHEDRON:
        lx, _ = _eval_orthonormal_legendre_1d_np(xi[:, 0], p)
        ly, _ = _eval_orthonormal_legendre_1d_np(xi[:, 1], p)
        lz, _ = _eval_orthonormal_legendre_1d_np(xi[:, 2], p)
        cols = []
        deg_list = []
        for i in range(p + 1):
            for j in range(p + 1):
                for k in range(p + 1):
                    cols.append(lx[:, i] * ly[:, j] * lz[:, k])
                    deg_list.append(max(i, j, k))
        V = np.column_stack(cols)
        degs = np.asarray(deg_list, dtype=np.int32)
    elif cell_type == CellType.TRIANGLE:
        V, _ = _eval_pkd_triangle_np(xi, p)
        deg_list = [i + j for i in range(p + 1) for j in range(p - i + 1)]
        degs = np.asarray(deg_list, dtype=np.int32)
    elif cell_type == CellType.TETRAHEDRON:
        V, _ = _eval_pkd_tet_np(xi, p)
        deg_list = [
            i + j + k
            for i in range(p + 1)
            for j in range(p - i + 1)
            for k in range(p - i - j + 1)
        ]
        degs = np.asarray(deg_list, dtype=np.int32)
    else:
        raise ValueError(f"Unsupported CellType {cell_type} for modal smoothness.")

    C_modal = _accurate_inv(V)
    degs.setflags(write=False)
    res = (C_modal, degs)
    _MODAL_BASIS_CACHE[key] = res
    return res


# ---------------------------------------------------------------------------
# Physics-Agnostic Constitutive Flux & Divergence Helpers
# ---------------------------------------------------------------------------


def _resolve_batch_state(state: Any, b_idx: int, n_batches: int, is_mixed: bool) -> Any:
    if state is None or not is_mixed:
        return state
    if isinstance(state, (tuple, list)) and len(state) == n_batches:
        return state[b_idx]
    return state


def _eval_single_model_flux_no_advance(
    model: PhysicsModel,
    u_q: jax.Array,
    grad_u_q: jax.Array,
    x_q: jax.Array,
    params: Any,
    state: Any,
) -> tuple[jax.Array | None, jax.Array]:
    """Evaluate ``(value_flux, grad_flux)`` without double-advancing stateful history."""
    p_eff = model.default_params() if params is None else params
    n_elem, n_quad, u_comp, dim = grad_u_q.shape

    if not model.is_stateful:
        return model.residual_integrand(u_q, grad_u_q, x_q, p_eff)

    if state is None:
        st_init = model.init_state(n_elem, n_quad)
        vf, gf, _ = model.constitutive_update(u_q, grad_u_q, x_q, st_init, p_eff)
        return vf, gf

    specs = model.derived_quantities()
    gf_found: jax.Array | None = None
    for key in _STATEFUL_FLUX_KEYS:
        spec = specs.get(key)
        if spec is not None and spec.stateful_evaluator is not None:
            cand = spec.evaluate(u_q, grad_u_q, x_q, p_eff, state)
            if cand.shape == (n_elem, n_quad, u_comp, dim):
                gf_found = cand
                break
            if u_comp == 1 and cand.shape == (n_elem, n_quad, dim):
                gf_found = cand[:, :, None, :]
                break

    if gf_found is None and isinstance(state, Mapping):
        for skey in ("grad_flux", "stress_curr"):
            if skey in state:
                cand = jnp.asarray(state[skey], dtype=jnp.float64)
                if cand.shape == (n_elem, n_quad, u_comp, dim):
                    gf_found = cand
                    break

    if gf_found is not None:
        vf_found: jax.Array | None = None
        vf_spec = specs.get("value_flux")
        if vf_spec is not None and vf_spec.stateful_evaluator is not None:
            vf_cand = vf_spec.evaluate(u_q, grad_u_q, x_q, p_eff, state)
            if vf_cand.shape == (n_elem, n_quad, u_comp):
                vf_found = vf_cand
        elif isinstance(state, Mapping) and "value_flux" in state:
            vf_cand = jnp.asarray(state["value_flux"], dtype=jnp.float64)
            if vf_cand.shape == (n_elem, n_quad, u_comp):
                vf_found = vf_cand
        return vf_found, gf_found

    vf, gf, _ = model.constitutive_update(u_q, grad_u_q, x_q, state, p_eff)
    return vf, gf


def _evaluate_solution_batch_fluxes(
    sol: Solution,
    batch_fields: tuple[tuple[jax.Array, jax.Array, Any], ...],
) -> tuple[list[jax.Array | None], list[jax.Array]]:
    """Evaluate volumetric ``(val_flux_list, grad_flux_list)`` across all ``sol.space.batches``."""
    space = sol.space
    physics = sol.physics
    batches = space.batches
    n_batches = len(batches)
    is_mixed = space.is_mixed
    u_comp = space.n_components
    dim = space.dim

    val_fluxes: list[jax.Array | None] = []
    grad_fluxes: list[jax.Array] = []

    if isinstance(physics, RegionPhysics):
        p_map = physics._unpack_block_params(sol.params)
        for b_idx, (batch, (u_q, grad_u_q, geom)) in enumerate(
            zip(batches, batch_fields)
        ):
            n_elem = batch.n_elements
            n_quad = int(geom.JxW.shape[1])
            gf_b = jnp.zeros((n_elem, n_quad, u_comp, dim), dtype=jnp.float64)
            vf_b: jax.Array | None = None
            for rb, loc_np, loc_jax in physics.blocks_for_batch(b_idx):
                st_rb = physics._unpack_batch_block_state(
                    sol.state, space, b_idx, rb, int(loc_np.shape[0]), n_quad
                )
                vf_sub, gf_sub = _eval_single_model_flux_no_advance(
                    rb.physics,
                    u_q[loc_jax],
                    grad_u_q[loc_jax],
                    geom.x_q[loc_jax],
                    p_map[rb.key],
                    st_rb,
                )
                gf_b = gf_b.at[loc_jax].set(gf_sub)
                if vf_sub is not None:
                    if vf_b is None:
                        vf_b = jnp.zeros((n_elem, n_quad, u_comp), dtype=jnp.float64)
                    vf_b = vf_b.at[loc_jax].set(vf_sub)
            val_fluxes.append(vf_b)
            grad_fluxes.append(gf_b)
        return val_fluxes, grad_fluxes

    for b_idx, (u_q, grad_u_q, geom) in enumerate(batch_fields):
        st_b = _resolve_batch_state(sol.state, b_idx, n_batches, is_mixed)
        vf_b, gf_b = _eval_single_model_flux_no_advance(
            physics, u_q, grad_u_q, geom.x_q, sol.params, st_b
        )
        val_fluxes.append(vf_b)
        grad_fluxes.append(gf_b)
    return val_fluxes, grad_fluxes


def _has_quad_point_array_params(
    model: PhysicsModel, params: Any, n_elem: int, n_quad: int
) -> bool:
    """Return True if any parameter leaf has per-quadrature-point shape ``(E, Q, ...)``."""
    if params is None or n_elem == 0:
        return False
    u = model.n_components
    d = model.dim
    for leaf in jax.tree_util.tree_leaves(params):
        if isinstance(leaf, (jax.Array, np.ndarray)) and leaf.ndim >= 2:
            if leaf.shape[0] == n_elem and leaf.shape[1] == n_quad:
                if leaf.ndim == 2 and (
                    leaf.shape == (d, d) or leaf.shape == (u, u)
                ):
                    continue
                if leaf.ndim == 4 and leaf.shape == (u, d, u, d):
                    continue
                return True
    return False


def _slice_params_for_elements(
    model: PhysicsModel,
    params: Any,
    n_total_elem: int,
    n_quad: int,
    elem_idx: jax.Array,
) -> Any:
    p_eff = model.default_params() if params is None else params
    axes = model.param_element_axes(p_eff, n_total_elem, n_quad)
    return jax.tree_util.tree_map(
        lambda leaf, ax: leaf[elem_idx] if ax == 0 else leaf,
        p_eff,
        axes,
        is_leaf=lambda x: x is None,
    )


def _batch_cell_indices_np(batch: Any) -> np.ndarray:
    """Return canonical mesh cell indices ``(E_b,)`` for ``batch``."""
    g_idx = getattr(batch, "global_cell_indices", None)
    if g_idx is not None:
        return np.asarray(g_idx, dtype=np.int32)
    return np.arange(
        int(batch.global_cell_offset),
        int(batch.global_cell_offset) + int(batch.n_elements),
        dtype=np.int32,
    )


def _project_vol_flux_to_std_nodes_jax(
    batch: Any,
    geom: Any,
    grad_flux_sub: jax.Array,
    elem_idx_jax: jax.Array | None = None,
) -> jax.Array:
    """Project ``(M, Q_vol, U, D)`` onto standard Lagrange nodes ``(M, N_std, U, D)``."""
    m = int(grad_flux_sub.shape[0])
    n_q = int(grad_flux_sub.shape[1])
    u_comp = int(grad_flux_sub.shape[2])
    dim = int(grad_flux_sub.shape[3])
    n_std = int(batch.element.n_nodes)
    if m == 0:
        return jnp.zeros((0, n_std, u_comp, dim), dtype=jnp.float64)

    if (
        not getattr(batch, "is_cut", False)
        and getattr(batch, "learned_quadrature", None) is None
    ):
        P_np = _get_ref_quad_to_nodal_projector(
            batch.cell_type, int(batch.degree), int(batch.quadrature.degree)
        )
        if int(P_np.shape[1]) == n_q:
            P_jax = jnp.asarray(P_np, dtype=jnp.float64)
            return jnp.einsum("nq,equd->enud", P_jax, grad_flux_sub)

    phi_raw = batch.phi_std if hasattr(batch, "phi_std") else geom.phi
    if phi_raw.ndim == 2:
        phi_e = jnp.broadcast_to(phi_raw[None, :, :n_std], (m, n_q, n_std))
    else:
        phi_sub = phi_raw if elem_idx_jax is None else phi_raw[elem_idx_jax]
        phi_e = phi_sub[:, :, :n_std]

    jxw_sub = geom.JxW if elem_idx_jax is None else geom.JxW[elem_idx_jax]
    w_e = jnp.maximum(jxw_sub, 0.0)
    G_raw = jnp.einsum("eqn,eq,eqk->enk", phi_e, w_e, phi_e)
    tr_scale = jnp.maximum(
        jnp.trace(G_raw, axis1=1, axis2=2) / float(max(n_std, 1)),
        1e-30,
    )
    reg = (
        (1e-12 * tr_scale)[:, None, None]
        * jnp.eye(n_std, dtype=jnp.float64)[None, :, :]
    )
    G_reg = G_raw + reg
    gf_flat = grad_flux_sub.reshape(m, n_q, u_comp * dim)
    rhs = jnp.einsum("eqn,eq,eqc->enc", phi_e, w_e, gf_flat)
    sol_flat = solve_batched_direct(G_reg, rhs)
    return sol_flat.reshape(m, n_std, u_comp, dim)


def _compute_subblock_div_sigma(
    model: PhysicsModel,
    batch: Any,
    verts_eff: jax.Array,
    u_nodal: jax.Array,
    geom: Any,
    grad_flux_sub: jax.Array,
    params_sub: Any,
    elem_idx_jax: jax.Array | None,
    is_petrov_galerkin: bool,
) -> jax.Array:
    """Compute physical divergence ``(div grad_flux)[e, q, i] = sum_j d(sigma_{ij})/dx_j``."""
    n_sub = int(grad_flux_sub.shape[0])
    n_quad = int(grad_flux_sub.shape[1])
    u_comp = model.n_components
    if n_sub == 0:
        return jnp.zeros((0, n_quad, u_comp), dtype=jnp.float64)

    n_std = int(batch.element.n_nodes)
    dphi_dx_full = geom.dphi_dx if elem_idx_jax is None else geom.dphi_dx[elem_idx_jax]
    dphi_dx_std = dphi_dx_full[:, :, :n_std, :]

    # Fallback to standard-node projection for stateful, PG, cut/enriched, or quad-array params.
    use_proj = (
        model.is_stateful
        or model.uses_element_kernel
        or is_petrov_galerkin
        or getattr(batch, "is_cut", False)
        or getattr(batch, "is_enriched", False)
        or getattr(batch, "learned_quadrature", None) is not None
        or geom.inv_J is None
        or _has_quad_point_array_params(model, params_sub, n_sub, n_quad)
    )
    if use_proj:
        sigma_nodal = _project_vol_flux_to_std_nodes_jax(
            batch, geom, grad_flux_sub, elem_idx_jax
        )
        return jnp.einsum("eqnd,enud->equ", dphi_dx_std, sigma_nodal)

    cells_sub = batch.cells if elem_idx_jax is None else batch.cells[elem_idx_jax]
    x_e_sub = verts_eff[cells_sub]  # (E_s, N, D)
    u_e_sub = u_nodal[cells_sub]  # (E_s, N, U)
    p_eff = model.default_params() if params_sub is None else params_sub

    ct = batch.cell_type
    deg = batch.degree
    p_dim = batch.element.parametric_dim
    dim = int(verts_eff.shape[1])

    dphi_nodes_jax = jnp.asarray(_get_ref_node_dphi(ct, deg), dtype=jnp.float64)
    J_nodes = jnp.einsum("end,mnp->empd", x_e_sub, dphi_nodes_jax)
    if p_dim == dim:
        _, inv_J_nodes = _closed_form_det_and_inv(J_nodes)
    else:
        G_nodes = jnp.einsum("empd,emrd->empr", J_nodes, J_nodes)
        _, inv_G_nodes = _closed_form_det_and_inv(G_nodes)
        inv_J_nodes = jnp.einsum("empd,empr->emdr", J_nodes, inv_G_nodes)

    grad_u_nodes = jnp.einsum("mnp,enu,emdp->emud", dphi_nodes_jax, u_e_sub, inv_J_nodes)
    _, sigma_nodal = model.residual_integrand(u_e_sub, grad_u_nodes, x_e_sub, p_eff)
    return jnp.einsum("eqnd,enud->equ", dphi_dx_std, sigma_nodal)


def _inv_jacobian_np(J: np.ndarray, p_dim: int, dim: int) -> np.ndarray:
    """Closed-form batched Jacobian (pseudo)inverse ``(..., D, P)`` in NumPy ``float64``."""
    if p_dim == dim:
        if dim == 1:
            return (1.0 / J[..., 0, 0])[..., None, None]
        if dim == 2:
            a, b = J[..., 0, 0], J[..., 0, 1]
            c, d = J[..., 1, 0], J[..., 1, 1]
            inv_det = 1.0 / (a * d - b * c)
            r0 = np.stack([d * inv_det, -b * inv_det], axis=-1)
            r1 = np.stack([-c * inv_det, a * inv_det], axis=-1)
            return np.stack([r0, r1], axis=-2)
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
        inv_det = 1.0 / (a00 * c00 + a01 * c01 + a02 * c02)
        r0 = np.stack([c00 * inv_det, c10 * inv_det, c20 * inv_det], axis=-1)
        r1 = np.stack([c01 * inv_det, c11 * inv_det, c21 * inv_det], axis=-1)
        r2 = np.stack([c02 * inv_det, c12 * inv_det, c22 * inv_det], axis=-1)
        return np.stack([r0, r1, r2], axis=-2)

    G = np.einsum("...pd,...rd->...pr", J, J)
    inv_G = _inv_jacobian_np(G, p_dim, p_dim)
    return np.einsum("...pd,...pr->...dr", J, inv_G)


def _facet_geometry_np(
    verts_np: np.ndarray,
    facets_np: np.ndarray,
    phi_f: np.ndarray,
    dphi_f: np.ndarray,
    weights_f: np.ndarray,
    fp_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast host ``float64`` computation of ``(x_q, dsW, normals)`` with zero XLA compiles."""
    dim = verts_np.shape[1]
    fcoords = verts_np[facets_np]  # (F, N_f, D)
    x_q = np.einsum("qn,fnd->fqd", phi_f, fcoords)
    if fp_dim == 1 and dim == 2:
        t = np.einsum("fnd,qn->fqd", fcoords, dphi_f[:, :, 0])
        ds = np.linalg.norm(t, axis=-1)
        n_raw = np.stack([t[..., 1], -t[..., 0]], axis=-1)
    elif fp_dim == 1 and dim == 3:
        t = np.einsum("fnd,qn->fqd", fcoords, dphi_f[:, :, 0])
        ds = np.linalg.norm(t, axis=-1)
        n_raw = t
    else:
        t0 = np.einsum("fnd,qn->fqd", fcoords, dphi_f[:, :, 0])
        t1 = np.einsum("fnd,qn->fqd", fcoords, dphi_f[:, :, 1])
        n_raw = np.cross(t0, t1)
        ds = np.linalg.norm(n_raw, axis=-1)
    safe_ds = np.where(ds > 0.0, ds, 1.0)
    normals = n_raw / safe_ds[..., None]
    dsW = ds * weights_f[None, :]
    return x_q, dsW, normals


def _eval_batch_flux_at_xi(
    sol: Solution,
    b_idx: int,
    batch: ElementBatch,
    verts_np: np.ndarray,
    u_nodal_np: np.ndarray,
    grad_flux_vol_b: jax.Array,
    elem_indices_np: np.ndarray,
    xi_cells_np: np.ndarray,
) -> jax.Array:
    """Evaluate constitutive ``grad_flux`` ``(M, Q_f, U, D)`` on ``elem_indices_np`` at ``xi_cells_np``."""
    m = int(elem_indices_np.shape[0])
    q_f = int(xi_cells_np.shape[1])
    u_comp = sol.space.n_components
    dim = sol.space.dim
    if m == 0:
        return jnp.zeros((0, q_f, u_comp, dim), dtype=jnp.float64)

    ct = batch.cell_type
    deg = batch.degree
    p_dim = batch.element.parametric_dim

    # Evaluate phi & dphi_dxi on host in vectorized NumPy for all M * Q_f points.
    xi_flat = xi_cells_np.reshape(m * q_f, p_dim)
    phi_flat_np, dphi_flat_np = batch.element.tabulate(xi_flat)
    phi_m_np = phi_flat_np.reshape(m, q_f, batch.element.n_nodes)
    dphi_m_np = dphi_flat_np.reshape(m, q_f, batch.element.n_nodes, p_dim)

    physics = sol.physics

    def _proj_sel_to_nodes_np(sel_np: np.ndarray) -> np.ndarray:
        sel_jax = jnp.asarray(sel_np, dtype=jnp.int32)
        gf_sub = jnp.asarray(grad_flux_vol_b, dtype=jnp.float64)[sel_jax]
        return np.asarray(
            _project_vol_flux_to_std_nodes_jax(batch, batch.geometry, gf_sub, sel_jax),
            dtype=np.float64,
        )

    # Project from volume Gauss points when stateful, PG, element-kernel, or XFEM cut/enriched.
    if (
        physics.is_stateful
        or physics.uses_element_kernel
        or getattr(sol.space, "is_petrov_galerkin", False)
        or getattr(batch, "learned_quadrature", None) is not None
        or getattr(batch, "is_enriched", False)
        or getattr(batch, "is_cut", False)
    ):
        sigma_nodal_np = _proj_sel_to_nodes_np(elem_indices_np)
        return jnp.asarray(
            np.einsum("mqn,mnud->mqud", phi_m_np, sigma_nodal_np), dtype=jnp.float64
        )

    cells_sel = batch.cells_np[elem_indices_np]  # (M, N)
    x_e = verts_np[cells_sel]  # (M, N, D)
    u_e = u_nodal_np[cells_sel]  # (M, N, U)
    x_f_np = np.einsum("mqn,mnd->mqd", phi_m_np, x_e)
    u_f_np = np.einsum("mqn,mnu->mqu", phi_m_np, u_e)
    J_f_np = np.einsum("mnd,mqnp->mqpd", x_e, dphi_m_np)
    inv_J_f_np = _inv_jacobian_np(J_f_np, p_dim, dim)
    grad_u_f_np = np.einsum("mqnp,mnu,mqdp->mqud", dphi_m_np, u_e, inv_J_f_np)

    n_quad_vol = int(grad_flux_vol_b.shape[1])
    g_cells_np = _batch_cell_indices_np(batch)[elem_indices_np]
    if isinstance(physics, RegionPhysics):
        p_map = physics._unpack_block_params(sol.params)
        tags_np = np.asarray(sol.space.mesh.cell_tags, dtype=np.int32)
        facet_tags = tags_np[g_cells_np]
        out_np = np.zeros((m, q_f, u_comp, dim), dtype=np.float64)
        for rb in physics.blocks:
            hit_pos = np.flatnonzero(facet_tags == rb.tag)
            if hit_pos.size == 0:
                continue
            rb_params = p_map[rb.key]
            if _has_quad_point_array_params(
                rb.physics, rb_params, rb.n_elements, n_quad_vol
            ):
                sig_nod = _proj_sel_to_nodes_np(elem_indices_np[hit_pos])
                out_np[hit_pos] = np.einsum("mqn,mnud->mqud", phi_m_np[hit_pos], sig_nod)
            else:
                rb_pos = np.searchsorted(rb.elem_idx_np, g_cells_np[hit_pos])
                p_sub = _slice_params_for_elements(
                    rb.physics,
                    rb_params,
                    rb.n_elements,
                    n_quad_vol,
                    jnp.asarray(rb_pos, dtype=jnp.int32),
                )
                _, gf_hit = rb.physics.residual_integrand(
                    jnp.asarray(u_f_np[hit_pos], dtype=jnp.float64),
                    jnp.asarray(grad_u_f_np[hit_pos], dtype=jnp.float64),
                    jnp.asarray(x_f_np[hit_pos], dtype=jnp.float64),
                    p_sub,
                )
                out_np[hit_pos] = np.asarray(gf_hit, dtype=jnp.float64)
        return jnp.asarray(out_np, dtype=jnp.float64)

    # Single stateless PhysicsModel
    n_total = sol.space.n_elements
    if _has_quad_point_array_params(physics, sol.params, n_total, n_quad_vol):
        sig_nod = _proj_sel_to_nodes_np(elem_indices_np)
        return jnp.asarray(
            np.einsum("mqn,mnud->mqud", phi_m_np, sig_nod), dtype=jnp.float64
        )

    g_idx_jax = jnp.asarray(g_cells_np, dtype=jnp.int32)
    p_sub = _slice_params_for_elements(
        physics, sol.params, n_total, n_quad_vol, g_idx_jax
    )
    _, gf_out = physics.residual_integrand(
        jnp.asarray(u_f_np, dtype=jnp.float64),
        jnp.asarray(grad_u_f_np, dtype=jnp.float64),
        jnp.asarray(x_f_np, dtype=jnp.float64),
        p_sub,
    )
    return gf_out


# ---------------------------------------------------------------------------
# Element Diameter & Conforming / Non-Conforming Interior Facet Extraction
# ---------------------------------------------------------------------------


def _compute_element_diameters(space: FunctionSpace, verts_np: np.ndarray) -> np.ndarray:
    """Compute element diameters $h_K$ of shape ``(E_total,)`` from corner distances."""
    h_all = np.zeros((space.n_elements,), dtype=np.float64)
    for batch in space.batches:
        if batch.n_elements == 0:
            continue
        n_v = batch.cell_type.n_vertices
        c_coords = verts_np[batch.cells_np[:, :n_v]]  # (E_b, n_v, D)
        diffs = c_coords[:, :, None, :] - c_coords[:, None, :, :]
        dists = np.sqrt(np.max(np.sum(diffs * diffs, axis=-1), axis=(1, 2)))
        h_all[_batch_cell_indices_np(batch)] = dists
    return h_all


@dataclass(frozen=True)
class _CellFacetRec:
    g_cell: int
    b_idx: int
    loc_e: int
    lf: int
    fct: CellType | None
    deg: int
    fnodes: np.ndarray
    corners: tuple[int, ...]
    sub_tri_corners: tuple[int, int, int] | None = None


def _extract_interior_facet_pairs(
    space: FunctionSpace, verts_np: np.ndarray
) -> list[tuple[_CellFacetRec, _CellFacetRec, bool]]:
    """Return ``(rec_fine_or_1, rec_coarse_or_2, is_conforming_same_shape)`` interior pairs."""
    td = space.mesh.topological_dim
    buckets: dict[int, list[_CellFacetRec]] = {}

    for b_idx, batch in enumerate(space.batches):
        if batch.n_elements == 0:
            continue
        fct = batch.cell_type.facet_cell_type
        n_fc = 1 if fct is None else fct.n_vertices
        floc = batch.element.facet_local_nodes
        cells = batch.cells_np
        deg = batch.degree
        c_ids = _batch_cell_indices_np(batch)
        bucket_list = buckets.setdefault(n_fc, [])
        for e in range(batch.n_elements):
            row_e = cells[e]
            g_cell = int(c_ids[e])
            for lf, ln in enumerate(floc):
                fnodes = row_e[list(ln)].astype(np.int32)
                corners = tuple(int(fnodes[i]) for i in range(n_fc))
                bucket_list.append(
                    _CellFacetRec(
                        g_cell=g_cell,
                        b_idx=b_idx,
                        loc_e=e,
                        lf=lf,
                        fct=fct,
                        deg=deg,
                        fnodes=fnodes,
                        corners=corners,
                    )
                )

    pairs: list[tuple[_CellFacetRec, _CellFacetRec, bool]] = []
    unmatched: dict[int, list[_CellFacetRec]] = {}

    for n_fc, recs in buckets.items():
        by_sorted: dict[tuple[int, ...], list[_CellFacetRec]] = {}
        for r in recs:
            skey = tuple(sorted(r.corners))
            by_sorted.setdefault(skey, []).append(r)
        rem: list[_CellFacetRec] = []
        for grp in by_sorted.values():
            if len(grp) == 2:
                pairs.append((grp[0], grp[1], True))
            elif len(grp) == 1:
                rem.append(grp[0])
        if rem:
            unmatched[n_fc] = rem

    # 3D quad-to-2-triangle stitched conforming interfaces
    if td == 3 and 3 in unmatched and 4 in unmatched:
        tri_rem = unmatched[3]
        quad_rem = unmatched[4]
        tri_map: dict[tuple[int, int, int], int] = {}
        tri_keep = np.ones((len(tri_rem),), dtype=bool)
        for ti, tr in enumerate(tri_rem):
            s3 = tuple(sorted(tr.corners))
            tri_map[(s3[0], s3[1], s3[2])] = ti

        quad_keep = np.ones((len(quad_rem),), dtype=bool)
        for qi, qr in enumerate(quad_rem):
            c0, c1, c2, c3 = qr.corners
            k1 = tuple(sorted((c0, c1, c2)))
            k2 = tuple(sorted((c0, c2, c3)))
            i1 = tri_map.get((k1[0], k1[1], k1[2]))
            i2 = tri_map.get((k2[0], k2[1], k2[2]))
            if i1 is not None and i2 is not None and tri_keep[i1] and tri_keep[i2]:
                quad_keep[qi] = False
                tri_keep[i1] = False
                tri_keep[i2] = False
                pairs.append((tri_rem[i1], qr, False))
                pairs.append((tri_rem[i2], qr, False))
                continue
            k3 = tuple(sorted((c0, c1, c3)))
            k4 = tuple(sorted((c1, c2, c3)))
            i3 = tri_map.get((k3[0], k3[1], k3[2]))
            i4 = tri_map.get((k4[0], k4[1], k4[2]))
            if i3 is not None and i4 is not None and tri_keep[i3] and tri_keep[i4]:
                quad_keep[qi] = False
                tri_keep[i3] = False
                tri_keep[i4] = False
                pairs.append((tri_rem[i3], qr, False))
                pairs.append((tri_rem[i4], qr, False))

        unmatched[3] = [r for r, k in zip(tri_rem, tri_keep) if k]
        unmatched[4] = [r for r, k in zip(quad_rem, quad_keep) if k]

    # 2D non-conforming parent-child collinear edges
    if td == 2 and len(unmatched.get(2, ())) >= 3:
        rem2 = unmatched[2]
        n_r = len(rem2)
        keep2 = np.ones((n_r,), dtype=bool)
        edges_c = np.asarray([r.corners for r in rem2], dtype=np.int32)
        adj_from: dict[int, list[int]] = {}
        for idx_r in range(n_r):
            adj_from.setdefault(int(edges_c[idx_r, 0]), []).append(idx_r)

        vecs = verts_np[edges_c[:, 1]] - verts_np[edges_c[:, 0]]
        lens_sq = np.sum(vecs * vecs, axis=1)
        order = np.argsort(-lens_sq)
        tol = 1e-9

        for rc_raw in order:
            rc = int(rc_raw)
            if not keep2[rc] or lens_sq[rc] <= 0.0:
                continue
            a = int(edges_c[rc, 0])
            b = int(edges_c[rc, 1])
            if b not in adj_from:
                continue
            xa = verts_np[a]
            u = vecs[rc]
            h_sq = float(lens_sq[rc])
            dist_tol_sq = (tol * math.sqrt(h_sq)) ** 2

            cur = b
            s_cur = 1.0
            path: list[int] = []
            visited_v: set[int] = {b}
            found = False
            while True:
                nxt_edge = -1
                nxt_v = -1
                nxt_s = 0.0
                for er in adj_from.get(cur, ()):
                    if er == rc or not keep2[er]:
                        continue
                    cand_v = int(edges_c[er, 1])
                    if cand_v in visited_v:
                        continue
                    d = verts_np[cand_v] - xa
                    s = float(np.dot(d, u)) / h_sq
                    if s < -tol or s >= s_cur - tol:
                        continue
                    perp = d - s * u
                    if float(np.dot(perp, perp)) <= dist_tol_sq:
                        nxt_edge = er
                        nxt_v = cand_v
                        nxt_s = s
                        break
                if nxt_edge < 0:
                    break
                path.append(nxt_edge)
                if nxt_v == a and abs(nxt_s) <= tol and len(path) >= 2:
                    found = True
                    break
                visited_v.add(nxt_v)
                cur = nxt_v
                s_cur = nxt_s

            if found:
                keep2[rc] = False
                for er in path:
                    keep2[er] = False
                    pairs.append((rem2[er], rem2[rc], False))

    # 3D non-conforming parent-child coplanar faces
    elif td == 3:
        rem3d = unmatched.get(3, []) + unmatched.get(4, [])
        n_f = len(rem3d)
        if n_f >= 3:
            keep3 = np.ones((n_f,), dtype=bool)
            normals = np.zeros((n_f, 3), dtype=np.float64)
            areas = np.zeros((n_f,), dtype=np.float64)
            diams = np.zeros((n_f,), dtype=np.float64)
            centroids = np.zeros((n_f, 3), dtype=np.float64)
            vert_to_faces: dict[int, list[int]] = {}

            for fid, rec in enumerate(rem3d):
                c_tup = rec.corners
                for v in c_tup:
                    vert_to_faces.setdefault(v, []).append(fid)
                pts = verts_np[list(c_tup)]
                if len(c_tup) == 3:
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
                if wn > 0.0:
                    normals[fid] = w / wn
                areas[fid] = area
                diams[fid] = diam
                centroids[fid] = pts.mean(axis=0)

            tol3 = 1e-8
            for fc_raw in np.argsort(-areas):
                fc = int(fc_raw)
                if not keep3[fc] or areas[fc] <= 0.0 or diams[fc] <= 0.0:
                    continue
                area_c = float(areas[fc])
                hc = float(diams[fc])
                c_corners = rem3d[fc].corners
                n_c = normals[fc]

                seeds = [
                    f
                    for f in vert_to_faces.get(c_corners[0], ())
                    if f != fc
                    and keep3[f]
                    and areas[f] < area_c * (1.0 - 1e-6)
                    and float(np.dot(normals[f], n_c)) <= -1.0 + 1e-5
                ]
                if not seeds:
                    continue

                nc_len = len(c_corners)
                pts_c = verts_np[list(c_corners)]
                x0_c = pts_c[0]
                inward: list[tuple[np.ndarray, np.ndarray, float]] = []
                for m_i in range(nc_len):
                    p_m = pts_c[m_i]
                    e_m = pts_c[(m_i + 1) % nc_len] - p_m
                    inward.append((p_m, np.cross(n_c, e_m), float(np.linalg.norm(e_m))))

                def _inside(fid_cand: int) -> bool:
                    if abs(float(np.dot(centroids[fid_cand] - x0_c, n_c))) > tol3 * hc:
                        return False
                    cf = centroids[fid_cand]
                    for pm, in_n, eml in inward:
                        if float(np.dot(cf - pm, in_n)) <= 1e-7 * hc * eml:
                            return False
                    for vf in rem3d[fid_cand].corners:
                        pv = verts_np[vf]
                        if abs(float(np.dot(pv - x0_c, n_c))) > tol3 * hc:
                            return False
                        for pm, in_n, eml in inward:
                            if float(np.dot(pv - pm, in_n)) < -tol3 * hc * eml:
                                return False
                    return True

                valid_seeds = [f for f in seeds if _inside(f)]
                if not valid_seeds:
                    continue

                comp: list[int] = []
                visited: set[int] = set(valid_seeds)
                queue = list(valid_seeds)
                while queue:
                    cur_f = queue.pop()
                    comp.append(cur_f)
                    for vf in rem3d[cur_f].corners:
                        for nb_f in vert_to_faces.get(vf, ()):
                            if (
                                nb_f == fc
                                or nb_f in visited
                                or not keep3[nb_f]
                                or areas[nb_f] >= area_c * (1.0 - 1e-6)
                                or float(np.dot(normals[nb_f], n_c)) > -1.0 + 1e-5
                            ):
                                continue
                            visited.add(nb_f)
                            if _inside(nb_f):
                                queue.append(nb_f)

                if len(comp) >= 2:
                    cov = {v for f in comp for v in rem3d[f].corners}
                    if all(cv in cov for cv in c_corners):
                        if abs(float(np.sum(areas[comp])) - area_c) <= 1e-5 * area_c:
                            keep3[fc] = False
                            for f in comp:
                                keep3[f] = False
                                pairs.append((rem3d[f], rem3d[fc], False))

            # Second pass: 3D mixed TRIANGLE/QUAD non-conforming interfaces where
            # fine QUAD sub-faces straddle the diagonal of coarse TRIANGLE faces.
            _quad_diag_splits: tuple[
                tuple[tuple[int, int, int], tuple[int, int, int]], ...
            ] = (
                ((0, 1, 2), (0, 2, 3)),
                ((0, 1, 3), (1, 2, 3)),
            )
            rem_quad_half: dict[int, tuple[int, int, int]] = {}
            for fc_raw in np.argsort(-areas):
                fc = int(fc_raw)
                if (
                    not keep3[fc]
                    or fc in rem_quad_half
                    or len(rem3d[fc].corners) != 3
                    or areas[fc] <= 0.0
                    or diams[fc] <= 0.0
                ):
                    continue
                area_c = float(areas[fc])
                hc = float(diams[fc])
                c_corners = rem3d[fc].corners
                n_c = normals[fc]
                pts_c = verts_np[list(c_corners)]
                x0_c = pts_c[0]
                inward_tc: list[tuple[np.ndarray, np.ndarray, float]] = []
                for m_i in range(3):
                    p_m = pts_c[m_i]
                    e_m = pts_c[(m_i + 1) % 3] - p_m
                    inward_tc.append(
                        (p_m, np.cross(n_c, e_m), float(np.linalg.norm(e_m)))
                    )

                def _pt_on_or_inside_tc(pv: np.ndarray) -> bool:
                    if abs(float(np.dot(pv - x0_c, n_c))) > tol3 * hc:
                        return False
                    for pm, in_n, eml in inward_tc:
                        if float(np.dot(pv - pm, in_n)) < -tol3 * hc * eml:
                            return False
                    return True

                def _pt_strictly_inside_tc(pc: np.ndarray) -> bool:
                    if abs(float(np.dot(pc - x0_c, n_c))) > tol3 * hc:
                        return False
                    for pm, in_n, eml in inward_tc:
                        if float(np.dot(pc - pm, in_n)) <= 1e-7 * hc * eml:
                            return False
                    return True

                def _classify_cand(
                    fid_cand: int,
                ) -> (
                    tuple[
                        tuple[int, int, int] | None,
                        tuple[int, int, int] | None,
                        float,
                    ]
                    | None
                ):
                    if (
                        fid_cand == fc
                        or not keep3[fid_cand]
                        or float(np.dot(normals[fid_cand], n_c)) > -1.0 + 1e-5
                    ):
                        return None
                    f_corners = rem3d[fid_cand].corners
                    if fid_cand not in rem_quad_half:
                        if (
                            areas[fid_cand] < area_c * (1.0 - 1e-6)
                            and _pt_strictly_inside_tc(centroids[fid_cand])
                            and all(
                                _pt_on_or_inside_tc(verts_np[vf]) for vf in f_corners
                            )
                        ):
                            return (None, None, float(areas[fid_cand]))
                    if len(f_corners) != 4:
                        return None
                    if fid_cand in rem_quad_half:
                        sub_t = rem_quad_half[fid_cand]
                        tri_pts = verts_np[[f_corners[i] for i in sub_t]]
                        a_sub = 0.5 * float(
                            np.linalg.norm(
                                np.cross(
                                    tri_pts[1] - tri_pts[0],
                                    tri_pts[2] - tri_pts[0],
                                )
                            )
                        )
                        if (
                            a_sub <= area_c * (1.0 + 1e-5)
                            and _pt_strictly_inside_tc(tri_pts.mean(axis=0))
                            and all(_pt_on_or_inside_tc(tri_pts[i]) for i in range(3))
                        ):
                            return (sub_t, None, a_sub)
                        return None
                    for sub_a, sub_b in _quad_diag_splits:
                        pts_a = verts_np[[f_corners[i] for i in sub_a]]
                        pts_b = verts_np[[f_corners[i] for i in sub_b]]
                        in_a = _pt_strictly_inside_tc(pts_a.mean(axis=0)) and all(
                            _pt_on_or_inside_tc(pts_a[i]) for i in range(3)
                        )
                        in_b = _pt_strictly_inside_tc(pts_b.mean(axis=0)) and all(
                            _pt_on_or_inside_tc(pts_b[i]) for i in range(3)
                        )
                        if in_a and not in_b:
                            a_sub = 0.5 * float(
                                np.linalg.norm(
                                    np.cross(
                                        pts_a[1] - pts_a[0], pts_a[2] - pts_a[0]
                                    )
                                )
                            )
                            if a_sub <= area_c * (1.0 + 1e-5):
                                return (sub_a, sub_b, a_sub)
                        if in_b and not in_a:
                            b_sub = 0.5 * float(
                                np.linalg.norm(
                                    np.cross(
                                        pts_b[1] - pts_b[0], pts_b[2] - pts_b[0]
                                    )
                                )
                            )
                            if b_sub <= area_c * (1.0 + 1e-5):
                                return (sub_b, sub_a, b_sub)
                    return None

                visited_tc: set[int] = set()
                queue_tc: list[
                    tuple[
                        int,
                        tuple[int, int, int] | None,
                        tuple[int, int, int] | None,
                        float,
                    ]
                ] = []
                for v_seed in c_corners:
                    for f_seed in vert_to_faces.get(v_seed, ()):
                        if f_seed in visited_tc:
                            continue
                        visited_tc.add(f_seed)
                        cls_seed = _classify_cand(f_seed)
                        if cls_seed is not None:
                            queue_tc.append((f_seed, *cls_seed))
                if not queue_tc:
                    continue

                matched_tc: list[
                    tuple[
                        int,
                        tuple[int, int, int] | None,
                        tuple[int, int, int] | None,
                        float,
                    ]
                ] = []
                while queue_tc:
                    cur_f, sub_used, sub_rem, a_val = queue_tc.pop()
                    matched_tc.append((cur_f, sub_used, sub_rem, a_val))
                    f_c_cur = rem3d[cur_f].corners
                    active_vs = (
                        f_c_cur
                        if sub_used is None
                        else tuple(f_c_cur[i] for i in sub_used)
                    )
                    for vf in active_vs:
                        for nb_f in vert_to_faces.get(vf, ()):
                            if nb_f in visited_tc:
                                continue
                            visited_tc.add(nb_f)
                            cls_nb = _classify_cand(nb_f)
                            if cls_nb is not None:
                                queue_tc.append((nb_f, *cls_nb))

                cov_tc: set[int] = set()
                sum_a_tc = 0.0
                for cur_f, sub_used, _, a_val in matched_tc:
                    sum_a_tc += a_val
                    f_c_cur = rem3d[cur_f].corners
                    if sub_used is None:
                        cov_tc.update(f_c_cur)
                    else:
                        cov_tc.update(f_c_cur[i] for i in sub_used)

                if all(cv in cov_tc for cv in c_corners) and (
                    abs(sum_a_tc - area_c) <= 1e-5 * area_c
                ):
                    keep3[fc] = False
                    for cur_f, sub_used, sub_rem, _ in matched_tc:
                        if sub_used is None:
                            keep3[cur_f] = False
                            pairs.append((rem3d[cur_f], rem3d[fc], False))
                        else:
                            rf = rem3d[cur_f]
                            rec_half = _CellFacetRec(
                                g_cell=rf.g_cell,
                                b_idx=rf.b_idx,
                                loc_e=rf.loc_e,
                                lf=rf.lf,
                                fct=rf.fct,
                                deg=rf.deg,
                                fnodes=rf.fnodes,
                                corners=rf.corners,
                                sub_tri_corners=sub_used,
                            )
                            pairs.append((rec_half, rem3d[fc], False))
                            if sub_rem is not None:
                                rem_quad_half[cur_f] = sub_rem
                            else:
                                rem_quad_half.pop(cur_f, None)
                                keep3[cur_f] = False

    return pairs


def _map_conforming_xi_f2(
    fct: CellType,
    xi_f1: np.ndarray,
    corners_1: tuple[int, ...],
    corners_2: tuple[int, ...],
) -> np.ndarray:
    """Fast closed-form mapping of ``xi_f1`` on ``corners_1`` to ``corners_2``."""
    if fct == CellType.INTERVAL:
        if corners_1 == corners_2:
            return xi_f1.copy()
        return -xi_f1

    if fct == CellType.TRIANGLE:
        r, s = xi_f1[:, 0], xi_f1[:, 1]
        l_1 = (1.0 - r - s, r, s)
        l_map = {corners_1[i]: l_1[i] for i in range(3)}
        return np.column_stack([l_map[corners_2[1]], l_map[corners_2[2]]])

    if fct == CellType.QUAD:
        u, v = xi_f1[:, 0], xi_f1[:, 1]
        w_1 = (
            0.25 * (1.0 - u) * (1.0 - v),
            0.25 * (1.0 + u) * (1.0 - v),
            0.25 * (1.0 + u) * (1.0 + v),
            0.25 * (1.0 - u) * (1.0 + v),
        )
        ref2_corners = np.array(
            [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=np.float64
        )
        pos2 = {corners_2[i]: ref2_corners[i] for i in range(4)}
        out = np.zeros_like(xi_f1)
        for i in range(4):
            out += w_1[i][:, None] * pos2[corners_1[i]][None, :]
        return out

    raise ValueError(f"Unsupported facet cell type {fct}.")


# ---------------------------------------------------------------------------
# 1. Kelly Error Estimator
# ---------------------------------------------------------------------------


def kelly_error_estimator(
    sol: Solution,
    *,
    problem: Problem | None = None,
    body_force: Any = None,
    neumann_bcs: Sequence[NeumannBC] = (),
    dirichlet_bcs: Sequence[DirichletBC] = (),
    include_interior_residual: bool | None = None,
) -> jax.Array:
    """Compute physics-agnostic Kelly error indicators ``eta`` of shape ``(E_total,)``.

    Supports 1D, 2D, and 3D single-shape, mixed-shape, mixed-$p$, and non-conforming
    meshes with hanging interfaces, multi-region :class:`RegionPhysics`, and stateful
    constitutive laws (reading post-commit ``sol.state`` flux without double updates).
    """
    raw_bf = body_force
    has_prob = problem is not None
    if problem is not None:
        if body_force is None:
            body_force = problem.body_force
        if len(neumann_bcs) == 0:
            neumann_bcs = problem.neumann_bcs
        if len(dirichlet_bcs) == 0:
            dirichlet_bcs = problem.dirichlet_bcs

    if include_interior_residual is None:
        include_interior_residual = (raw_bf is not None) or has_prob

    space = sol.space
    n_elem_total = space.n_elements
    if n_elem_total == 0:
        return jnp.zeros((0,), dtype=jnp.float64)

    verts_eff = sol._effective_vertices()
    verts_np = np.asarray(verts_eff, dtype=np.float64)
    u_nodal = sol.u
    u_nodal_np = np.asarray(u_nodal, dtype=np.float64)
    u_comp = space.n_components
    td = space.mesh.topological_dim

    batch_fields = sol._quadrature_primary_fields_batches()
    val_flux_list, grad_flux_list = _evaluate_solution_batch_fluxes(sol, batch_fields)
    h_elems = _compute_element_diameters(space, verts_np)

    eta_sq = jnp.zeros((n_elem_total,), dtype=jnp.float64)

    # ------------------------------------------------------------------
    # Part A: Element-Interior Strong Residual (when enabled)
    # ------------------------------------------------------------------
    if include_interior_residual:
        batches = space.batches
        n_batches = len(batches)
        is_mixed = space.is_mixed
        physics = sol.physics

        for b_idx, (batch, (_, _, geom)) in enumerate(zip(batches, batch_fields)):
            if batch.n_elements == 0:
                continue
            gf_b = grad_flux_list[b_idx]
            vf_b = val_flux_list[b_idx]
            n_q = int(geom.JxW.shape[1])

            if body_force is None:
                b_q = jnp.zeros((batch.n_elements, n_q, u_comp), dtype=jnp.float64)
            else:
                bf_b = (
                    body_force[b_idx]
                    if (
                        is_mixed
                        and not callable(body_force)
                        and isinstance(body_force, tuple)
                        and len(body_force) == n_batches
                        and any(isinstance(x, (jax.Array, np.ndarray)) for x in body_force)
                    )
                    else body_force
                )
                b_q = (
                    jnp.zeros((batch.n_elements, n_q, u_comp), dtype=jnp.float64)
                    if bf_b is None
                    else _eval_body_force(space, bf_b, geom=geom)
                )

            c_ids_np = _batch_cell_indices_np(batch)
            is_pg_or_enr = bool(
                getattr(space, "is_petrov_galerkin", False)
                or getattr(batch, "is_enriched", False)
                or getattr(batch, "is_cut", False)
            )
            if isinstance(physics, RegionPhysics):
                p_map = physics._unpack_block_params(sol.params)
                div_sig = jnp.zeros((batch.n_elements, n_q, u_comp), dtype=jnp.float64)
                for rb, loc_np, loc_jax in physics.blocks_for_batch(b_idx):
                    rb_params = p_map[rb.key]
                    if (
                        space.is_mixed
                        and rb_params is not None
                        and rb.n_elements != int(loc_np.shape[0])
                    ):
                        # Slice global region params to this batch's region elements
                        g_loc = c_ids_np[loc_np]
                        rb_pos = jnp.asarray(
                            np.searchsorted(rb.elem_idx_np, g_loc), dtype=jnp.int32
                        )
                        rb_params_b = _slice_params_for_elements(
                            rb.physics, rb_params, rb.n_elements, n_q, rb_pos
                        )
                    else:
                        rb_params_b = rb_params
                    div_sub = _compute_subblock_div_sigma(
                        rb.physics,
                        batch,
                        verts_eff,
                        u_nodal,
                        geom,
                        gf_b[loc_jax],
                        rb_params_b,
                        loc_jax,
                        is_pg_or_enr,
                    )
                    div_sig = div_sig.at[loc_jax].set(div_sub)
            else:
                if space.is_mixed and sol.params is not None:
                    g_range = jnp.asarray(c_ids_np, dtype=jnp.int32)
                    params_b = _slice_params_for_elements(
                        physics, sol.params, n_elem_total, n_q, g_range
                    )
                else:
                    params_b = sol.params
                div_sig = _compute_subblock_div_sigma(
                    physics,
                    batch,
                    verts_eff,
                    u_nodal,
                    geom,
                    gf_b,
                    params_b,
                    None,
                    is_pg_or_enr,
                )

            res_q = -div_sig - b_q
            if vf_b is not None:
                res_q = res_q + vf_b
            res_sq_e = jnp.sum(jnp.sum(res_q * res_q, axis=-1) * geom.JxW, axis=-1)

            h_b = jnp.asarray(h_elems[c_ids_np], dtype=jnp.float64)
            scale_int = (h_b / float(max(1, batch.degree))) ** 2
            eta_sq = eta_sq.at[jnp.asarray(c_ids_np, dtype=jnp.int32)].add(
                scale_int * res_sq_e
            )

    # ------------------------------------------------------------------
    # Part B: Interior Normal Flux Jumps (1D, 2D, 3D; Conforming & Hanging)
    # ------------------------------------------------------------------
    interior_pairs = _extract_interior_facet_pairs(space, verts_np)
    if interior_pairs:
        # Group pairs by (b_idx_1, b_idx_2, fct_1, sub_tri_1, qdeg_f) for vectorized GPU evaluation
        pair_groups: dict[
            tuple[int, int, CellType | None, tuple[int, int, int] | None, int],
            list[tuple[_CellFacetRec, _CellFacetRec, bool]],
        ] = {}
        for r1, r2, is_conf in interior_pairs:
            qdeg_f = 2 * max(r1.deg, r2.deg)
            gkey = (r1.b_idx, r2.b_idx, r1.fct, r1.sub_tri_corners, qdeg_f)
            pair_groups.setdefault(gkey, []).append((r1, r2, is_conf))

        for (b1, b2, fct1, sub_tri1, qdeg_f), grp in pair_groups.items():
            m = len(grp)
            batch1 = space.batches[b1]
            batch2 = space.batches[b2]
            ref_c1 = batch1.element
            ref_c2 = batch2.element

            g_cells_1 = np.empty((m,), dtype=np.int32)
            g_cells_2 = np.empty((m,), dtype=np.int32)
            loc_e_1 = np.empty((m,), dtype=np.int32)
            loc_e_2 = np.empty((m,), dtype=np.int32)
            p_eff_f = np.empty((m,), dtype=np.float64)

            if fct1 is None:
                # 1D interior vertices
                xi_1 = np.empty((m, 1, 1), dtype=np.float64)
                xi_2 = np.empty((m, 1, 1), dtype=np.float64)
                normals_1 = np.empty((m, 1, verts_np.shape[1]), dtype=np.float64)
                dsW = np.ones((m, 1), dtype=np.float64)
                h_f = np.empty((m,), dtype=np.float64)

                for k, (r1, r2, _) in enumerate(grp):
                    g_cells_1[k] = r1.g_cell
                    g_cells_2[k] = r2.g_cell
                    loc_e_1[k] = r1.loc_e
                    loc_e_2[k] = r2.loc_e
                    p_eff_f[k] = float(max(1, min(r1.deg, r2.deg)))
                    h_f[k] = 0.5 * (h_elems[r1.g_cell] + h_elems[r2.g_cell])

                    ln1 = ref_c1.facet_local_nodes[r1.lf][0]
                    ln2 = ref_c2.facet_local_nodes[r2.lf][0]
                    xi_1[k, 0, :] = ref_c1.reference_nodes[ln1]
                    xi_2[k, 0, :] = ref_c2.reference_nodes[ln2]

                    c1_verts = batch1.cells_np[r1.loc_e, :2]
                    x_mid = 0.5 * (verts_np[c1_verts[0]] + verts_np[c1_verts[1]])
                    v_dir = verts_np[r1.corners[0]] - x_mid
                    v_norm = float(np.linalg.norm(v_dir))
                    normals_1[k, 0, :] = (
                        v_dir / v_norm if v_norm > 0.0 else np.ones_like(v_dir)
                    )
            else:
                if sub_tri1 is not None:
                    fquad_tri = make_quadrature(CellType.TRIANGLE, qdeg_f)
                    r_t, s_t = fquad_tri.points[:, 0], fquad_tri.points[:, 1]
                    ref_q = np.array(
                        [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
                        dtype=np.float64,
                    )
                    v0_q = ref_q[sub_tri1[0]]
                    v1_q = ref_q[sub_tri1[1]]
                    v2_q = ref_q[sub_tri1[2]]
                    q_pts_1 = (
                        (1.0 - r_t - s_t)[:, None] * v0_q[None, :]
                        + r_t[:, None] * v1_q[None, :]
                        + s_t[:, None] * v2_q[None, :]
                    )
                    q_wts_1 = 4.0 * fquad_tri.weights
                else:
                    fquad = make_quadrature(fct1, qdeg_f)
                    q_pts_1 = fquad.points
                    q_wts_1 = fquad.weights
                n_qf = int(q_wts_1.shape[0])
                xi_1 = np.empty((m, n_qf, ref_c1.parametric_dim), dtype=np.float64)
                xi_2 = np.empty((m, n_qf, ref_c2.parametric_dim), dtype=np.float64)

                # Group r1 by degree to compute FacetGeometry cleanly
                dsW = np.empty((m, n_qf), dtype=np.float64)
                normals_1 = np.empty((m, n_qf, verts_np.shape[1]), dtype=np.float64)
                h_f = np.empty((m,), dtype=np.float64)

                by_deg1: dict[int, list[int]] = {}
                for k, (r1, r2, is_conf) in enumerate(grp):
                    g_cells_1[k] = r1.g_cell
                    g_cells_2[k] = r2.g_cell
                    loc_e_1[k] = r1.loc_e
                    loc_e_2[k] = r2.loc_e
                    p_eff_f[k] = float(max(1, min(r1.deg, r2.deg)))
                    by_deg1.setdefault(r1.deg, []).append(k)

                for deg1, k_list in by_deg1.items():
                    fref1 = get_reference_element(fct1, deg1)
                    phi_f1, dphi_f1 = fref1.tabulate(q_pts_1)
                    f_arr = np.stack([grp[k][0].fnodes for k in k_list], axis=0)
                    xq_sub, dsW_sub, nrm_sub = _facet_geometry_np(
                        verts_np,
                        f_arr,
                        phi_f1,
                        dphi_f1,
                        q_wts_1,
                        fref1.parametric_dim,
                    )

                    for sub_i, k in enumerate(k_list):
                        r1, r2, is_conf = grp[k]
                        dsW[k] = dsW_sub[sub_i]
                        normals_1[k] = nrm_sub[sub_i]
                        if td == 2:
                            h_f[k] = float(np.sum(dsW_sub[sub_i]))
                        else:
                            pts_fc = verts_np[list(r1.corners)]
                            df_c = pts_fc[:, None, :] - pts_fc[None, :, :]
                            h_f[k] = float(
                                np.sqrt(np.max(np.sum(df_c * df_c, axis=-1)))
                            )

                        floc1 = list(ref_c1.facet_local_nodes[r1.lf])
                        xi_1[k] = phi_f1 @ ref_c1.reference_nodes[floc1]

                        assert r2.fct is not None
                        fref2 = get_reference_element(r2.fct, r2.deg)
                        if is_conf and sub_tri1 is None and r2.fct == fct1:
                            xi_f2 = _map_conforming_xi_f2(
                                fct1, q_pts_1, r1.corners, r2.corners
                            )
                        elif td == 2:
                            xi_f2 = _invert_edge_xi(
                                verts_np[r2.fnodes], r2.deg, xq_sub[sub_i]
                            )
                        else:
                            xi_f2 = _invert_face_xi(
                                r2.fct, verts_np[r2.fnodes], r2.deg, xq_sub[sub_i]
                            )
                        phi_f2, _ = fref2.tabulate(xi_f2)
                        floc2 = list(ref_c2.facet_local_nodes[r2.lf])
                        xi_2[k] = phi_f2 @ ref_c2.reference_nodes[floc2]

            sig_1 = _eval_batch_flux_at_xi(
                sol,
                b1,
                batch1,
                verts_np,
                u_nodal_np,
                grad_flux_list[b1],
                loc_e_1,
                xi_1,
            )
            sig_2 = _eval_batch_flux_at_xi(
                sol,
                b2,
                batch2,
                verts_np,
                u_nodal_np,
                grad_flux_list[b2],
                loc_e_2,
                xi_2,
            )
            sig_1_np = np.asarray(sig_1, dtype=np.float64)
            sig_2_np = np.asarray(sig_2, dtype=np.float64)
            jump_vec_np = np.einsum("mqud,mqd->mqu", sig_1_np - sig_2_np, normals_1)
            jump_int_np = np.sum(np.sum(jump_vec_np * jump_vec_np, axis=-1) * dsW, axis=-1)
            # Factor h_F / (2 * p_F) split 1/2 to each adjacent cell => 0.25 * (h_F / p_F)
            half_contrib_np = (0.25 * h_f / p_eff_f) * jump_int_np
            add_cells = np.zeros((n_elem_total,), dtype=np.float64)
            np.add.at(add_cells, g_cells_1, half_contrib_np)
            np.add.at(add_cells, g_cells_2, half_contrib_np)
            eta_sq = eta_sq + jnp.asarray(add_cells, dtype=jnp.float64)

    # ------------------------------------------------------------------
    # Part C: Neumann Boundary Traction Discrepancy (Excluding Gamma_D)
    # ------------------------------------------------------------------
    boundary_nbcs = [bc for bc in neumann_bcs if bc.kind == "boundary"]
    if boundary_nbcs:
        # Build node-component Dirichlet mask (V, U) so Gamma_D facets/components are excluded.
        dir_node_comp = np.zeros((space.n_nodes, u_comp), dtype=bool)
        for dbc in dirichlet_bcs:
            if dbc.nodes.size == 0:
                continue
            if dbc.component is None:
                dir_node_comp[dbc.nodes, :] = True
            else:
                dir_node_comp[dbc.nodes, int(dbc.component)] = True

        # Map all cell facets by sorted corner tuple -> _CellFacetRec
        b_facet_lookup: dict[tuple[CellType | None, tuple[int, ...]], _CellFacetRec] = {}
        for b_idx, batch in enumerate(space.batches):
            fct = batch.cell_type.facet_cell_type
            n_fc = 1 if fct is None else fct.n_vertices
            floc = batch.element.facet_local_nodes
            c_ids_b = _batch_cell_indices_np(batch)
            for e in range(batch.n_elements):
                row_e = batch.cells_np[e]
                for lf, ln in enumerate(floc):
                    fnodes = row_e[list(ln)].astype(np.int32)
                    corners = tuple(int(fnodes[i]) for i in range(n_fc))
                    b_facet_lookup[(fct, tuple(sorted(corners)))] = _CellFacetRec(
                        g_cell=int(c_ids_b[e]),
                        b_idx=b_idx,
                        loc_e=e,
                        lf=lf,
                        fct=fct,
                        deg=batch.degree,
                        fnodes=fnodes,
                        corners=corners,
                    )

        # Accumulate prescribed Neumann tractions per unique boundary facet so multi-component
        # NeumannBCs on the same facet combine cleanly before computing ||sigma*n - t_N||^2.
        accum_facets: dict[
            tuple[CellType | None, tuple[int, ...]],
            tuple[
                _CellFacetRec,
                jax.Array,
                np.ndarray,
                jax.Array,
                jax.Array,
                float,
                np.ndarray,
            ],
        ] = {}

        for nbc in boundary_nbcs:
            fblocks = _resolve_neumann_facet_blocks(space, nbc)
            if not fblocks:
                continue
            per_blk_vals = _split_multi_block_neumann_value(
                nbc.value, len(fblocks), u_comp, nbc.component
            )
            for fb, val_b in zip(fblocks, per_blk_vals):
                if fb.n_facets == 0:
                    continue
                fct = fb.cell_type
                fb_deg = int(fb.degree)
                if (
                    fct is not None
                    and get_reference_element(fct, fb_deg).n_nodes
                    != int(fb.facets.shape[1])
                ):
                    fct, fb_deg = _infer_facet_type_and_degree(
                        td,
                        int(fb.facets.shape[1]),
                        default_degree=fb_deg,
                        allowed_facet_types={fct},
                    )
                n_fc = 1 if fct is None else fct.n_vertices

                recs_fb: list[_CellFacetRec | None] = []
                max_rec_deg = fb_deg
                for r_i in range(fb.n_facets):
                    f_row = fb.facets[r_i]
                    fkey = (fct, tuple(sorted(int(v) for v in f_row[:n_fc])))
                    rec = b_facet_lookup.get(fkey)
                    recs_fb.append(rec)
                    if rec is not None and rec.deg > max_rec_deg:
                        max_rec_deg = rec.deg

                if fct is None:
                    phi_f, dphi_f, wts_f, fp_dim = None, None, None, 0
                    n_qf = 1
                else:
                    fref = get_reference_element(fct, fb_deg)
                    fquad_def = make_quadrature(fct, 2 * fb_deg)
                    n_qf_def = int(fquad_def.weights.shape[0])
                    use_high_q = max_rec_deg > fb_deg and (
                        callable(val_b)
                        or not isinstance(val_b, (np.ndarray, jax.Array))
                        or np.ndim(val_b) == 0
                        or (
                            np.ndim(val_b) == 1
                            and int(np.shape(val_b)[0]) != fb.n_facets * n_qf_def
                            and (fb.n_facets != 1 or int(np.shape(val_b)[0]) != n_qf_def)
                        )
                        or (
                            np.ndim(val_b) == 2
                            and int(np.shape(val_b)[1]) != n_qf_def
                            and int(np.shape(val_b)[0]) != fb.n_facets * n_qf_def
                        )
                    )
                    fquad = (
                        make_quadrature(fct, 2 * max_rec_deg)
                        if use_high_q
                        else fquad_def
                    )
                    phi_f, dphi_f = fref.tabulate(fquad.points)
                    wts_f = fquad.weights
                    fp_dim = fref.parametric_dim
                    n_qf = int(wts_f.shape[0])

                fg = compute_facet_geometry_from_tabulated(
                    verts_eff,
                    jnp.asarray(fb.facets, dtype=jnp.int32),
                    phi_f,
                    dphi_f,
                    wts_f,
                    fp_dim,
                )
                vals_eval = _evaluate_bc_values_jax(
                    val_b, fg.x_q, u_comp, nbc.component
                )
                xq_fb_np = np.asarray(fg.x_q, dtype=np.float64)
                nrm_fb_np = np.asarray(fg.normals, dtype=np.float64)

                for r_i in range(fb.n_facets):
                    rec = recs_fb[r_i]
                    if rec is None:
                        continue
                    f_row = fb.facets[r_i]
                    fkey = (fct, tuple(sorted(int(v) for v in f_row[:n_fc])))

                    # Determine free (non-Dirichlet) components on the owning cell's facet
                    clamped_c = np.all(dir_node_comp[rec.fnodes], axis=0)  # (U,)
                    if nbc.component is not None:
                        c_idx = int(nbc.component)
                        if clamped_c[c_idx]:
                            continue
                        comp_active = np.zeros((u_comp,), dtype=bool)
                        comp_active[c_idx] = True
                        t_add = jnp.zeros((n_qf, u_comp), dtype=jnp.float64).at[
                            :, c_idx
                        ].set(vals_eval[r_i])
                    else:
                        comp_active = ~clamped_c
                        if not np.any(comp_active):
                            continue
                        t_add = jnp.where(
                            jnp.asarray(comp_active, dtype=jnp.bool_)[None, :],
                            vals_eval[r_i],
                            0.0,
                        )

                    xq_i_np = xq_fb_np[r_i]
                    if fkey in accum_facets:
                        (
                            prev_rec,
                            prev_t,
                            prev_mask,
                            prev_dsw,
                            prev_nrm,
                            prev_hf,
                            prev_xq_np,
                        ) = accum_facets[fkey]
                        if prev_t.shape[0] == n_qf:
                            if float(np.max(np.abs(xq_i_np - prev_xq_np))) > 1e-11:
                                dmat = np.linalg.norm(
                                    prev_xq_np[:, None, :] - xq_i_np[None, :, :],
                                    axis=-1,
                                )
                                perm = np.argmin(dmat, axis=1)
                                t_add = t_add[jnp.asarray(perm, dtype=jnp.int32)]
                        else:
                            v_re = _evaluate_bc_values_jax(
                                val_b,
                                jnp.asarray(prev_xq_np[None, :, :], dtype=jnp.float64),
                                u_comp,
                                nbc.component,
                            )[0]
                            if nbc.component is not None:
                                t_add = (
                                    jnp.zeros_like(prev_t)
                                    .at[:, int(nbc.component)]
                                    .set(v_re)
                                )
                            else:
                                t_add = jnp.where(
                                    jnp.asarray(comp_active, dtype=jnp.bool_)[None, :],
                                    v_re,
                                    0.0,
                                )
                        accum_facets[fkey] = (
                            prev_rec,
                            prev_t + t_add,
                            prev_mask | comp_active,
                            prev_dsw,
                            prev_nrm,
                            prev_hf,
                            prev_xq_np,
                        )
                    else:
                        batch_rec = space.batches[rec.b_idx]
                        n_cv = batch_rec.cell_type.n_vertices
                        c_cent = np.mean(
                            verts_np[batch_rec.cells_np[rec.loc_e, :n_cv]], axis=0
                        )
                        nrm_i = fg.normals[r_i]
                        if float(np.dot(nrm_fb_np[r_i, 0], xq_i_np[0] - c_cent)) < 0.0:
                            nrm_i = -nrm_i

                        if fct is None:
                            hf_val = float(h_elems[rec.g_cell])
                        elif td == 2:
                            hf_val = float(jnp.sum(fg.dsW[r_i]))
                        else:
                            pts_fc = verts_np[list(rec.corners)]
                            df_c = pts_fc[:, None, :] - pts_fc[None, :, :]
                            hf_val = float(
                                np.sqrt(np.max(np.sum(df_c * df_c, axis=-1)))
                            )
                        accum_facets[fkey] = (
                            rec,
                            t_add,
                            comp_active.copy(),
                            fg.dsW[r_i],
                            nrm_i,
                            hf_val,
                            xq_i_np,
                        )

        if accum_facets:
            # Group accumulated Neumann facets by (b_idx, fct, n_qf)
            nb_groups: dict[
                tuple[int, CellType | None, int],
                list[
                    tuple[
                        _CellFacetRec,
                        jax.Array,
                        np.ndarray,
                        jax.Array,
                        jax.Array,
                        float,
                        np.ndarray,
                    ]
                ],
            ] = {}
            for entry in accum_facets.values():
                rec = entry[0]
                n_qf_e = int(entry[1].shape[0])
                nb_groups.setdefault((rec.b_idx, rec.fct, n_qf_e), []).append(entry)

            for (b_i, fct_n, n_qf_n), ngrp in nb_groups.items():
                m_n = len(ngrp)
                batch_n = space.batches[b_i]
                ref_cn = batch_n.element
                loc_en = np.asarray([e[0].loc_e for e in ngrp], dtype=np.int32)
                g_cn = np.asarray([e[0].g_cell for e in ngrp], dtype=np.int32)
                hf_arr = np.asarray([e[5] for e in ngrp], dtype=np.float64)
                deg_arr = np.asarray(
                    [float(max(1, e[0].deg)) for e in ngrp], dtype=np.float64
                )
                mask_arr = jnp.asarray(
                    np.stack([e[2] for e in ngrp], axis=0), dtype=jnp.bool_
                )  # (M_n, U)
                t_presc = jnp.stack([e[1] for e in ngrp], axis=0)  # (M_n, Q_f, U)
                dsw_n = jnp.stack([e[3] for e in ngrp], axis=0)  # (M_n, Q_f)
                nrm_n = jnp.stack([e[4] for e in ngrp], axis=0)  # (M_n, Q_f, D)

                if fct_n is None:
                    xi_n = np.empty((m_n, 1, 1), dtype=np.float64)
                    for k, e in enumerate(ngrp):
                        ln = ref_cn.facet_local_nodes[e[0].lf][0]
                        xi_n[k, 0, :] = ref_cn.reference_nodes[ln]
                else:
                    xi_n = np.empty(
                        (m_n, n_qf_n, ref_cn.parametric_dim), dtype=np.float64
                    )
                    for k, e in enumerate(ngrp):
                        rec_k = e[0]
                        xq_k = e[6]
                        fref_k = get_reference_element(fct_n, rec_k.deg)
                        if td == 2:
                            xi_fk = _invert_edge_xi(
                                verts_np[rec_k.fnodes], rec_k.deg, xq_k
                            )
                        else:
                            xi_fk = _invert_face_xi(
                                fct_n, verts_np[rec_k.fnodes], rec_k.deg, xq_k
                            )
                        phi_fk, _ = fref_k.tabulate(xi_fk)
                        floc_n = list(ref_cn.facet_local_nodes[rec_k.lf])
                        xi_n[k] = phi_fk @ ref_cn.reference_nodes[floc_n]

                sig_n = _eval_batch_flux_at_xi(
                    sol,
                    b_i,
                    batch_n,
                    verts_np,
                    u_nodal_np,
                    grad_flux_list[b_i],
                    loc_en,
                    xi_n,
                )
                t_num = jnp.einsum("mqud,mqd->mqu", sig_n, nrm_n)
                diff_n = jnp.where(mask_arr[:, None, :], t_num - t_presc, 0.0)
                disc_int = jnp.sum(
                    jnp.sum(diff_n * diff_n, axis=-1) * dsw_n, axis=-1
                )
                scale_n = jnp.asarray(hf_arr / deg_arr, dtype=jnp.float64)
                eta_sq = eta_sq.at[jnp.asarray(g_cn, dtype=jnp.int32)].add(
                    scale_n * disc_int
                )

    return jnp.sqrt(jnp.maximum(eta_sq, 0.0))


# ---------------------------------------------------------------------------
# 2. Zienkiewicz-Zhu (ZZ) Flux Recovery Estimator
# ---------------------------------------------------------------------------


def _extract_scalar_node_mpcs(
    space: FunctionSpace,
) -> list[MultiPointConstraint]:
    """Extract primary node-level scalar MPCs ``0 .. n_nodes - 1`` from ``space.hanging_constraints``."""
    hang = space.hanging_constraints
    if not hang:
        return []
    stride = space.n_dofs_per_node * space.n_components
    out: list[MultiPointConstraint] = []
    for mpc in hang:
        if mpc.dependent_dof % stride != 0:
            continue
        dep_node = mpc.dependent_dof // stride
        ind_nodes = tuple(d // stride for d in mpc.independent_dofs)
        out.append(
            MultiPointConstraint(
                dependent_dof=dep_node,
                independent_dofs=ind_nodes,
                weights=mpc.weights,
                offset=0.0,
            )
        )
    return out


def _build_node_constraint_system(
    n_local: int,
    mpcs: Sequence[MultiPointConstraint],
) -> ConstraintSystem:
    """Build a pure node-level ``ConstraintSystem`` via exact Gaussian elimination."""
    rules: dict[int, dict[int, float]] = {}

    def _expand(expr: dict[int, float]) -> dict[int, float]:
        cur = dict(expr)
        for _ in range(n_local + 1):
            deps = [d for d in cur if d in rules]
            if not deps:
                break
            for d in deps:
                w = cur.pop(d)
                if abs(w) <= 1e-15:
                    continue
                for k, rk in rules[d].items():
                    nv = cur.get(k, 0.0) + w * rk
                    if abs(nv) <= 1e-15:
                        cur.pop(k, None)
                    else:
                        cur[k] = nv
        return cur

    for mpc in mpcs:
        eq: dict[int, float] = {mpc.dependent_dof: 1.0}
        for ind_n, w in zip(mpc.independent_dofs, mpc.weights):
            eq[ind_n] = eq.get(ind_n, 0.0) - float(w)
        eq = {k: v for k, v in _expand(eq).items() if abs(v) > 1e-13}
        if not eq:
            continue
        pivot = (
            mpc.dependent_dof
            if (mpc.dependent_dof in eq and abs(eq[mpc.dependent_dof]) > 1e-13)
            else max(eq.keys(), key=lambda k: (abs(eq[k]) > 1e-8, k))
        )
        piv_val = eq.pop(pivot)
        new_terms = {k: -v / piv_val for k, v in eq.items()}
        rules[pivot] = new_terms
        for dep_o in list(rules.keys()):
            if dep_o == pivot:
                continue
            t_map = rules[dep_o]
            if pivot in t_map:
                w = t_map.pop(pivot)
                for k, rk in new_terms.items():
                    nv = t_map.get(k, 0.0) + w * rk
                    if abs(nv) <= 1e-15:
                        t_map.pop(k, None)
                    else:
                        t_map[k] = nv

    is_dep = np.zeros((n_local,), dtype=bool)
    if rules:
        is_dep[list(rules.keys())] = True
    indep = np.flatnonzero(~is_dep).astype(np.int32)
    dep = np.flatnonzero(is_dep).astype(np.int32)
    n_red = int(indep.shape[0])
    node_to_red = np.full((n_local,), -1, dtype=np.int32)
    node_to_red[indep] = np.arange(n_red, dtype=np.int32)

    rows = list(indep.tolist())
    cols = list(range(n_red))
    vals = [1.0] * n_red
    for d_node, terms in rules.items():
        for k, w in terms.items():
            rows.append(d_node)
            cols.append(int(node_to_red[k]))
            vals.append(w)

    T_scipy = sp.coo_matrix(
        (
            np.asarray(vals, dtype=np.float64),
            (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
        ),
        shape=(n_local, n_red),
        dtype=np.float64,
    ).tocsr()
    return ConstraintSystem(
        n_full=n_local,
        T_scipy=T_scipy,
        g=np.zeros((n_local,), dtype=np.float64),
        independent_dofs=indep,
        dependent_dofs=dep,
    )


def _project_constrained_subset(
    space: FunctionSpace,
    q_flats: tuple[jax.Array, ...],
    JxWs: tuple[jax.Array, ...],
    block_local_indices: tuple[np.ndarray, ...] | None,
    node_mpcs: Sequence[MultiPointConstraint],
    method: Literal["lumped_l2", "consistent_l2"],
) -> jax.Array:
    """Project ``q_flats`` ``(E_b, Q_b, K)`` onto nodes enforcing ``node_mpcs`` continuity."""
    k_comp = int(q_flats[0].shape[2])
    n_nodes = space.n_nodes

    if block_local_indices is None:
        uniq_nodes_np = np.arange(n_nodes, dtype=np.int32)
        n_local = n_nodes
        active_specs = [
            (b_idx, batch.cells, batch.geometry.phi)
            for b_idx, batch in enumerate(space.batches)
            if batch.n_elements > 0
        ]
        local_mpcs = list(node_mpcs)
    else:
        node_parts = [
            batch.cells_np[loc_idx].ravel()
            for batch, loc_idx in zip(space.batches, block_local_indices)
            if loc_idx.size > 0
        ]
        if not node_parts:
            return jnp.full((n_nodes, k_comp), jnp.nan, dtype=jnp.float64)
        uniq_nodes_np = np.unique(np.concatenate(node_parts)).astype(np.int32)
        n_local = int(uniq_nodes_np.shape[0])
        g2l = np.full((n_nodes,), -1, dtype=np.int32)
        g2l[uniq_nodes_np] = np.arange(n_local, dtype=np.int32)

        active_specs = []
        for b_idx, (batch, loc_idx) in enumerate(
            zip(space.batches, block_local_indices)
        ):
            if loc_idx.size == 0:
                continue
            loc_cells = jnp.asarray(g2l[batch.cells_np[loc_idx]], dtype=jnp.int32)
            phi_r = (
                batch.geometry.phi
                if batch.geometry.phi.ndim == 2
                else batch.geometry.phi[jnp.asarray(loc_idx, dtype=jnp.int32)]
            )
            active_specs.append((b_idx, loc_cells, phi_r))

        local_mpcs = []
        for mpc in node_mpcs:
            ld = int(g2l[mpc.dependent_dof])
            if ld < 0:
                continue
            li = [int(g2l[ind]) for ind in mpc.independent_dofs]
            if any(x < 0 for x in li):
                continue
            local_mpcs.append(
                MultiPointConstraint(
                    dependent_dof=ld,
                    independent_dofs=tuple(li),
                    weights=mpc.weights,
                    offset=0.0,
                )
            )

    cs = _build_node_constraint_system(n_local, local_mpcs)
    use_lumped = method == "lumped_l2" and space.has_positive_lumped_mass

    if use_lumped:
        rhs = jnp.zeros((n_local, k_comp), dtype=jnp.float64)
        m_lump = jnp.zeros((n_local,), dtype=jnp.float64)
        for b_idx, loc_cells, phi_r in active_specs:
            qb = q_flats[b_idx]
            wb = JxWs[b_idx]
            if phi_r.ndim == 2:
                rhs_e = jnp.einsum("qn,eqk,eq->enk", phi_r, qb, wb)
                m_e = jnp.einsum("qn,eq->en", phi_r, wb)
            else:
                rhs_e = jnp.einsum("eqn,eqk,eq->enk", phi_r, qb, wb)
                m_e = jnp.einsum("eqn,eq->en", phi_r, wb)
            rhs = rhs.at[loc_cells].add(rhs_e)
            m_lump = m_lump.at[loc_cells].add(m_e)

        m_red = cs.restrict_residual(m_lump)
        m_red_safe = jnp.where(m_red != 0.0, m_red, 1.0)
        rhs_red = jax.vmap(cs.restrict_residual, in_axes=1, out_axes=1)(rhs)
        u_red = rhs_red / m_red_safe[:, None]
        vals_local = jax.vmap(cs.prolongate, in_axes=1, out_axes=1)(u_red)
    else:
        rhs = jnp.zeros((n_local, k_comp), dtype=jnp.float64)
        diag = jnp.zeros((n_local,), dtype=jnp.float64)
        M_e_specs: list[tuple[jax.Array, jax.Array]] = []
        for b_idx, loc_cells, phi_r in active_specs:
            qb = q_flats[b_idx]
            wb = JxWs[b_idx]
            if phi_r.ndim == 2:
                rhs_e = jnp.einsum("qn,eqk,eq->enk", phi_r, qb, wb)
                M_e = jnp.einsum("qn,qm,eq->enm", phi_r, phi_r, wb)
            else:
                rhs_e = jnp.einsum("eqn,eqk,eq->enk", phi_r, qb, wb)
                M_e = jnp.einsum("eqn,eqm,eq->enm", phi_r, phi_r, wb)
            rhs = rhs.at[loc_cells].add(rhs_e)
            diag = diag.at[loc_cells].add(jnp.diagonal(M_e, axis1=1, axis2=2))
            M_e_specs.append((M_e, loc_cells))

        diag_red = cs.reduce_diagonal_jax(diag)
        unused_red = diag_red <= 0.0
        diag_red_safe = jnp.where(unused_red, 1.0, diag_red)
        prec_red = JacobiPreconditioner.from_diagonal(
            jax.lax.stop_gradient(diag_red_safe)
        )

        def _full_mass_mv(v_full: jax.Array) -> jax.Array:
            y = jnp.zeros((n_local,), dtype=v_full.dtype)
            for M_e, loc_cells in M_e_specs:
                y_e = jnp.einsum("enm,em->en", M_e, v_full[loc_cells])
                y = y.at[loc_cells].add(y_e)
            return y

        red_mv_raw = cs.reduce_matvec(_full_mass_mv)

        def _red_mass_mv(v_red: jax.Array) -> jax.Array:
            y_r = red_mv_raw(v_red)
            return jnp.where(unused_red, v_red, y_r)

        def _solve_comp(b_col: jax.Array) -> jax.Array:
            b_red = cs.restrict_residual(b_col)
            x_red, _ = solve_cg(
                _red_mass_mv,
                b_red,
                M=prec_red,
                rtol=1e-14,
                atol=1e-16,
                max_iter=500,
                preconditioner_name="jacobi",
            )
            return cs.prolongate(x_red)

        solve_fn = jax.vmap(_solve_comp, in_axes=1, out_axes=1)
        if not isinstance(jnp.zeros((), dtype=jnp.float32), jax.core.Tracer):
            solve_fn = jax.jit(solve_fn)
        vals_local = solve_fn(rhs)

    if block_local_indices is None:
        return vals_local
    out = jnp.full((n_nodes, k_comp), jnp.nan, dtype=jnp.float64)
    return out.at[jnp.asarray(uniq_nodes_np, dtype=jnp.int32)].set(vals_local)


def _recover_element_nodal_field(
    space: FunctionSpace,
    block_values: Sequence[jax.Array],
    block_coords: Sequence[jax.Array],
    block_JxW: Sequence[jax.Array],
    *,
    projection_method: Literal["lumped_l2", "consistent_l2"],
    by_region: bool,
) -> tuple[jax.Array, ...]:
    """Recover continuous per-batch element-nodal tensor ``(E_b, N_b, *val_shape)``."""
    node_mpcs = _extract_scalar_node_mpcs(space)
    val_shape = tuple(int(s) for s in block_values[0].shape[2:])
    k_comp = math.prod(val_shape) if val_shape else 1

    if not node_mpcs:
        fo = FieldOutput(
            name="_recovered_flux",
            space=space,
            block_values=block_values,
            block_coords=block_coords,
            block_JxW=block_JxW,
        )
        if by_region:
            return fo.block_element_nodal_values(method=projection_method)
        nodal = fo.nodal_values(method=projection_method, by_region=False)
        assert isinstance(nodal, jax.Array)
        return tuple(nodal[b.cells] for b in space.batches)

    q_flats = tuple(
        bv.reshape(bjxw.shape[0], bjxw.shape[1], k_comp)
        for bv, bjxw in zip(block_values, block_JxW)
    )

    if not by_region:
        nodal_flat = _project_constrained_subset(
            space, q_flats, tuple(block_JxW), None, node_mpcs, projection_method
        )
        nodal = nodal_flat.reshape((space.n_nodes,) + val_shape)
        return tuple(nodal[b.cells] for b in space.batches)

    mesh = space.mesh
    assert mesh.cell_tags is not None
    tags_arr = np.asarray(mesh.cell_tags, dtype=np.int32)
    outs: list[jax.Array] = [
        jnp.zeros((b.n_elements, b.n_nodes_per_cell) + val_shape, dtype=jnp.float64)
        for b in space.batches
    ]
    for tag_val in np.unique(tags_arr):
        t_int = int(tag_val)
        block_loc = mesh.block_cells_in_region(t_int)
        q_sub = tuple(
            qf[jnp.asarray(loc, dtype=jnp.int32)]
            for qf, loc in zip(q_flats, block_loc)
        )
        w_sub = tuple(
            w[jnp.asarray(loc, dtype=jnp.int32)]
            for w, loc in zip(block_JxW, block_loc)
        )
        nodal_r_flat = _project_constrained_subset(
            space, q_sub, w_sub, block_loc, node_mpcs, projection_method
        )
        nodal_r = nodal_r_flat.reshape((space.n_nodes,) + val_shape)
        for b_idx, (b, loc) in enumerate(zip(space.batches, block_loc)):
            if loc.size == 0:
                continue
            loc_jax = jnp.asarray(loc, dtype=jnp.int32)
            outs[b_idx] = outs[b_idx].at[loc_jax].set(nodal_r[b.cells[loc_jax]])
    return tuple(outs)


def zz_error_estimator(
    sol: Solution,
    *,
    projection_method: Literal["lumped_l2", "consistent_l2"] = "consistent_l2",
) -> jax.Array:
    """Zienkiewicz-Zhu recovered constitutive flux error estimator ``(E_total,)``.

    Defaults to ``projection_method="consistent_l2"`` (eliminating mass-lumping bias
    at non-conforming hanging nodes while enforcing ``sol.space.hanging_constraints``),
    and projects per material subdomain when ``isinstance(sol.physics, RegionPhysics)``
    with ``cell_tags`` populated.
    """
    if projection_method not in ("lumped_l2", "consistent_l2"):
        raise ValueError(
            f"Unknown projection_method {projection_method!r}; "
            f"expected 'consistent_l2' or 'lumped_l2'."
        )

    space = sol.space
    if space.n_elements == 0:
        return jnp.zeros((0,), dtype=jnp.float64)

    batch_fields = sol._quadrature_primary_fields_batches()
    _, grad_flux_list = _evaluate_solution_batch_fluxes(sol, batch_fields)
    b_coords = [geom.x_q for _, _, geom in batch_fields]
    b_jxw = [geom.JxW for _, _, geom in batch_fields]

    use_by_region = (
        space.mesh.cell_tags is not None and isinstance(sol.physics, RegionPhysics)
    )
    elem_nodal_sig = _recover_element_nodal_field(
        space,
        grad_flux_list,
        b_coords,
        b_jxw,
        projection_method=projection_method,
        by_region=use_by_region,
    )

    eta_parts: list[jax.Array] = []
    for batch, sig_h_b, sig_nod_b, (_, _, geom) in zip(
        space.batches, grad_flux_list, elem_nodal_sig, batch_fields
    ):
        if batch.n_elements == 0:
            eta_parts.append(jnp.zeros((0,), dtype=jnp.float64))
            continue
        phi = geom.phi
        sig_star_b = (
            jnp.einsum("qn,enud->equd", phi, sig_nod_b)
            if phi.ndim == 2
            else jnp.einsum("eqn,enud->equd", phi, sig_nod_b)
        )
        diff = sig_star_b - sig_h_b
        frob_sq = jnp.sum(diff * diff, axis=(-2, -1))
        eta_b = jnp.sqrt(jnp.maximum(jnp.sum(frob_sq * geom.JxW, axis=-1), 0.0))
        eta_parts.append(eta_b)

    if len(eta_parts) == 1:
        return eta_parts[0]
    return jnp.concatenate(eta_parts, axis=0)


# ---------------------------------------------------------------------------
# 3. Element hp-Smoothness Indicator
# ---------------------------------------------------------------------------


def estimate_hp_smoothness(sol: Solution) -> jax.Array:
    """Estimate per-element smoothness $\\alpha_K \\in [0, 1]$ for $hp$-AMR decisions.

    Combines normalized continuous-vs-element gradient discrepancy across element
    boundaries (active for all $p_K \\ge 1$) with highest-degree orthonormal
    Legendre/PKD modal energy decay on $p_K \\ge 2$ elements. Smooth elements produce
    $\\alpha_K \\to 1$ ($p$-refinement), whereas singular/kinked/unresolved sharp
    features produce $\\alpha_K < 0.6$ ($h$-refinement).
    """
    space = sol.space
    n_total = space.n_elements
    if n_total == 0:
        return jnp.zeros((0,), dtype=jnp.float64)

    batch_fields = sol._quadrature_primary_fields_batches()
    grad_list = [grad_u_q for _, grad_u_q, _ in batch_fields]
    b_coords = [geom.x_q for _, _, geom in batch_fields]
    b_jxw = [geom.JxW for _, _, geom in batch_fields]

    elem_nodal_grad = _recover_element_nodal_field(
        space,
        grad_list,
        b_coords,
        b_jxw,
        projection_method="consistent_l2",
        by_region=False,
    )

    u_nodal = sol.u
    # Compute vertex-patch gradient energy average so smooth extrema aren't misclassified.
    node_grad_energy = jnp.zeros((space.n_nodes,), dtype=jnp.float64)
    node_counts = jnp.zeros((space.n_nodes,), dtype=jnp.float64)
    per_batch_gh_norm: list[jax.Array] = []
    per_batch_gstar_norm: list[jax.Array] = []
    per_batch_diff_norm: list[jax.Array] = []

    for batch, g_h, g_nod, (_, _, geom) in zip(
        space.batches, grad_list, elem_nodal_grad, batch_fields
    ):
        if batch.n_elements == 0:
            z = jnp.zeros((0,), dtype=jnp.float64)
            per_batch_gh_norm.append(z)
            per_batch_gstar_norm.append(z)
            per_batch_diff_norm.append(z)
            continue
        phi = geom.phi
        g_star = (
            jnp.einsum("qn,enud->equd", phi, g_nod)
            if phi.ndim == 2
            else jnp.einsum("eqn,enud->equd", phi, g_nod)
        )
        gh_sq = jnp.sum(jnp.sum(g_h * g_h, axis=(-2, -1)) * geom.JxW, axis=-1)
        gs_sq = jnp.sum(jnp.sum(g_star * g_star, axis=(-2, -1)) * geom.JxW, axis=-1)
        df = g_star - g_h
        df_sq = jnp.sum(jnp.sum(df * df, axis=(-2, -1)) * geom.JxW, axis=-1)

        per_batch_gh_norm.append(jnp.sqrt(jnp.maximum(gh_sq, 0.0)))
        per_batch_gstar_norm.append(jnp.sqrt(jnp.maximum(gs_sq, 0.0)))
        per_batch_diff_norm.append(jnp.sqrt(jnp.maximum(df_sq, 0.0)))

        n_v = batch.cell_type.n_vertices
        c_corners = batch.cells[:, :n_v]
        node_grad_energy = node_grad_energy.at[c_corners].add(gh_sq[:, None])
        node_counts = node_counts.at[c_corners].add(1.0)

    node_avg_gh_sq = node_grad_energy / jnp.maximum(node_counts, 1.0)

    alpha_parts: list[jax.Array] = []
    for batch, gh_n, gs_n, df_n in zip(
        space.batches, per_batch_gh_norm, per_batch_gstar_norm, per_batch_diff_norm
    ):
        if batch.n_elements == 0:
            alpha_parts.append(jnp.zeros((0,), dtype=jnp.float64))
            continue

        n_v = batch.cell_type.n_vertices
        c_corners = batch.cells[:, :n_v]
        patch_gh_n = jnp.sqrt(
            jnp.maximum(jnp.mean(node_avg_gh_sq[c_corners], axis=-1), 0.0)
        )
        denom_jump = jnp.maximum(gh_n + gs_n, patch_gh_n) + 1e-15
        rho_jump = jnp.where(
            gh_n + gs_n <= 1e-14,
            0.0,
            df_n / denom_jump,
        )

        if batch.degree >= 2:
            C_np, mode_degs = _get_modal_transform(batch.cell_type, batch.degree)
            C_jax = jnp.asarray(C_np, dtype=jnp.float64)
            u_e = u_nodal[batch.cells]  # (E_b, N_b, U)
            modes = jnp.einsum("mn,enu->emu", C_jax, u_e)
            mode_sq = jnp.sum(modes * modes, axis=-1)  # (E_b, N_b)

            nonconst_mask = jnp.asarray(mode_degs >= 1, dtype=jnp.float64)[None, :]
            high_mask = jnp.asarray(mode_degs == batch.degree, dtype=jnp.float64)[
                None, :
            ]
            e_tot = jnp.sum(mode_sq * nonconst_mask, axis=-1)
            e_high = jnp.sum(mode_sq * high_mask, axis=-1)

            # Patch average of non-constant modal energy across corner-sharing neighbors
            node_me = (
                jnp.zeros((space.n_nodes,), dtype=jnp.float64)
                .at[c_corners]
                .add(e_tot[:, None])
            )
            node_mc = (
                jnp.zeros((space.n_nodes,), dtype=jnp.float64)
                .at[c_corners]
                .add(1.0)
            )
            patch_e_tot = jnp.mean(
                (node_me / jnp.maximum(node_mc, 1.0))[c_corners], axis=-1
            )

            raw_modal = jnp.where(
                e_tot <= 1e-24,
                0.0,
                jnp.sqrt(
                    jnp.maximum(e_high / (e_tot + patch_e_tot + 1e-30), 0.0)
                ),
            )
            rho = jnp.maximum(rho_jump, 0.55 * raw_modal)
        else:
            rho = rho_jump

        alpha_b = jnp.clip(1.0 / (1.0 + (3.0 * rho) ** 2), 0.0, 1.0)
        alpha_parts.append(alpha_b)

    if len(alpha_parts) == 1:
        return alpha_parts[0]
    return jnp.concatenate(alpha_parts, axis=0)
