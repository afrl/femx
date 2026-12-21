"""Shifted XFEM enrichment definitions and support-volume/energy conditioning guards."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ..mesh.mesh import Mesh
from ..reference.elements import CellType, get_reference_element
from .levelset import (
    CUT,
    TIP,
    CrackLevelSet,
    ElementClassification,
    LevelSetGeometry,
    classify_elements,
)


@dataclass(frozen=True)
class EnrichmentRecord:
    """Metadata for one active scalar enrichment basis function (owns ``U`` global DOFs).

    Exposes ownership metadata required by single-process incremental updates (M5)
    and distributed DOF partitioning (M6):
    - Node-owned PU enrichment: ``node_id >= 0``, ``element_id == -1``.
    - Cell-local bubble enrichment: ``node_id == -1``, ``element_id >= 0``.
    """

    record_id: int
    enrichment_index: int
    mode_index: int
    node_id: int
    element_id: int
    dof_offset: int


class XFEMEnrichment(ABC):
    """Abstract base class for shifted Partition-of-Unity and cell-local XFEM enrichments."""

    n_modes: int = 1
    support_tol: float = 1e-9
    is_cell_local: bool = False

    @property
    def level_set(self) -> LevelSetGeometry | None:
        return None

    @abstractmethod
    def select_candidate_entities(
        self,
        mesh: Mesh,
        classification: ElementClassification | None,
        *,
        excluded_nodes: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return candidate node indices (or global cell indices when ``is_cell_local``)."""

    @abstractmethod
    def evaluate_on_element_batch(
        self,
        cell_type: CellType,
        degree: int,
        cell_coords: jax.Array,
        xi_q: jax.Array,
        x_q: jax.Array,
        inv_J: jax.Array,
        phi_std: jax.Array,
        dphi_dx_std: jax.Array,
        active_local_slots: np.ndarray,
        mode_indices: np.ndarray,
        *,
        side: jax.Array | float | None = None,
        cell_vertex_ids: np.ndarray | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Evaluate enriched basis values and physical gradients for ``(E_b, Q_b, ...)``.

        Parameters
        ----------
        cell_type : CellType
        degree : int
        cell_coords : jax.Array of shape ``(E_b, N_std, D)``
        xi_q : jax.Array of shape ``(Q_b, P)`` or ``(E_b, Q_b, P)``
        x_q : jax.Array of shape ``(E_b, Q_b, D)``
        inv_J : jax.Array of shape ``(E_b, Q_b, D, P)``
        phi_std : jax.Array of shape ``(Q_b, N_std)`` or ``(E_b, Q_b, N_std)``
        dphi_dx_std : jax.Array of shape ``(E_b, Q_b, N_std, D)``
        active_local_slots : np.ndarray of shape ``(E_b, K)``
            Local node index ``0..N_std-1`` in each cell for each enrichment column ``k``,
            or ``-1`` if column ``k`` is not active on that element (used only during
            conditioning/selective evaluation; homogeneous batches pass all ``>= 0``).
            When ``is_cell_local=True``, ``0`` if active on element ``e`` else ``-1``.
        mode_indices : np.ndarray of shape ``(E_b, K)``
            Mode index ``0..n_modes-1`` for each enrichment column.
        side : jax.Array or float, optional
            Explicit interface side ``-1.0`` or ``+1.0`` at quadrature points.

        Returns
        -------
        phi_enr : jax.Array of shape ``(E_b, Q_b, K)``
        dphi_dx_enr : jax.Array of shape ``(E_b, Q_b, K, D)``
        """


def _broadcast_phi_std(phi_std: jax.Array, n_elem: int) -> jax.Array:
    if phi_std.ndim == 2:
        return jnp.broadcast_to(phi_std[None, :, :], (n_elem, phi_std.shape[0], phi_std.shape[1]))
    return phi_std


def _broadcast_xi_q(xi_q: jax.Array, n_elem: int) -> jax.Array:
    if xi_q.ndim == 2:
        return jnp.broadcast_to(xi_q[None, :, :], (n_elem, xi_q.shape[0], xi_q.shape[1]))
    return xi_q


def _generalized_sign_jax(vals: jax.Array) -> jax.Array:
    """Generalized Heaviside sign: ``+1.0`` for ``vals >= 0``, ``-1.0`` for ``vals < 0``."""
    return jnp.where(vals < 0.0, -1.0, 1.0)


HEX_FACE_SPECS: tuple[tuple[int, int, int, int, int, int, int, int], ...] = (
    # (c0, c1, c2, c3, axis_u, axis_v, axis_n, sign_n)
    (0, 1, 2, 3, 0, 1, 2, -1),  # z = -1
    (4, 5, 6, 7, 0, 1, 2, 1),   # z = +1
    (0, 1, 5, 4, 0, 2, 1, -1),  # y = -1
    (3, 2, 6, 7, 0, 2, 1, 1),   # y = +1
    (0, 3, 7, 4, 1, 2, 0, -1),  # x = -1
    (1, 2, 6, 5, 1, 2, 0, 1),   # x = +1
)


def detect_hex_split_face_diagonals(
    mesh: Mesh,
) -> dict[tuple[int, ...], tuple[int, int, int, int, int, int]]:
    """Detect 3D HEXAHEDRON faces shared with 2 TETRAHEDRON triangle faces along a diagonal."""
    if mesh.topological_dim != 3 or not mesh.is_mixed:
        return {}
    has_hex = any(cb.cell_type == CellType.HEXAHEDRON and cb.n_cells > 0 for cb in mesh.cell_blocks)
    has_tet = any(cb.cell_type == CellType.TETRAHEDRON and cb.n_cells > 0 for cb in mesh.cell_blocks)
    if not (has_hex and has_tet):
        return {}

    tri_faces: set[tuple[int, int, int]] = set()
    tet_local_faces = ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3))
    for cb in mesh.cell_blocks:
        if cb.cell_type != CellType.TETRAHEDRON or cb.n_cells == 0:
            continue
        for row in cb.cells[:, :4]:
            r0, r1, r2, r3 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            pts = (r0, r1, r2, r3)
            for fa, fb, fc in tet_local_faces:
                u0, u1, u2 = sorted((pts[fa], pts[fb], pts[fc]))
                tri_faces.add((u0, u1, u2))

    if not tri_faces:
        return {}

    split_map: dict[tuple[int, ...], tuple[int, int, int, int, int, int]] = {}
    for cb in mesh.cell_blocks:
        if cb.cell_type != CellType.HEXAHEDRON or cb.n_cells == 0:
            continue
        for row in cb.cells[:, :8]:
            key8 = tuple(int(v) for v in row)
            codes: list[int] = []
            any_split = False
            for c0, c1, c2, c3, _, _, _, _ in HEX_FACE_SPECS:
                g0, g1, g2, g3 = key8[c0], key8[c1], key8[c2], key8[c3]
                ta1 = tuple(sorted((g0, g1, g2)))
                ta2 = tuple(sorted((g0, g2, g3)))
                tb1 = tuple(sorted((g0, g1, g3)))
                tb2 = tuple(sorted((g1, g2, g3)))
                if ta1 in tri_faces and ta2 in tri_faces:
                    codes.append(1)
                    any_split = True
                elif tb1 in tri_faces and tb2 in tri_faces:
                    codes.append(-1)
                    any_split = True
                else:
                    codes.append(0)
            if any_split:
                split_map[key8] = (codes[0], codes[1], codes[2], codes[3], codes[4], codes[5])
    return split_map


def lookup_hex_diag_codes(
    cell_vertex_ids: np.ndarray,
    split_map: dict[tuple[int, ...], tuple[int, int, int, int, int, int]],
) -> np.ndarray:
    """Return ``(E_b, 6)`` int32 diagonal split codes in ``{-1, 0, +1}`` for a HEX batch."""
    n_e = int(cell_vertex_ids.shape[0])
    out = np.zeros((n_e, 6), dtype=np.int32)
    if not split_map or n_e == 0:
        return out
    for e_i in range(n_e):
        key8 = tuple(int(v) for v in cell_vertex_ids[e_i, :8])
        c6 = split_map.get(key8)
        if c6 is not None:
            out[e_i] = c6
    return out


def apply_hex_split_face_correction_jax(
    xi_3d: jax.Array,
    phi_q1: jax.Array,
    dphi_dxi_q1: jax.Array,
    diag_codes_batch: np.ndarray,
) -> tuple[jax.Array, jax.Array]:
    """Modify trilinear HEX basis ``(phi_q1, dphi_dxi_q1)`` to match ``2xTRI`` split faces."""
    if not np.any(diag_codes_batch != 0):
        return phi_q1, dphi_dxi_q1

    phi_out = phi_q1
    dphi_out = dphi_dxi_q1
    for f_i, (c0, c1, c2, c3, ax_u, ax_v, ax_n, s_n) in enumerate(HEX_FACE_SPECS):
        col = diag_codes_batch[:, f_i]
        if not np.any(col != 0):
            continue
        u = xi_3d[..., ax_u]  # (E_b, Q_b)
        v = xi_3d[..., ax_v]
        xn = xi_3d[..., ax_n]
        zeta = 0.5 * (1.0 + float(s_n) * xn)
        dzeta_dxn = 0.5 * float(s_n)

        # Positive diagonal (c0, c2): u == v
        diff_uv = u - v
        sgn_minus = _generalized_sign_jax(diff_uv)
        w_pos = 0.25 * (1.0 - u * v - jnp.abs(diff_uv))
        dwp_du = 0.25 * (-v - sgn_minus)
        dwp_dv = 0.25 * (-u + sgn_minus)

        # Negative diagonal (c1, c3): u == -v
        sum_uv = u + v
        sgn_plus = _generalized_sign_jax(sum_uv)
        w_neg = 0.25 * (1.0 + u * v - jnp.abs(sum_uv))
        dwn_du = 0.25 * (v - sgn_plus)
        dwn_dv = 0.25 * (u - sgn_plus)

        mask_pos = jnp.asarray((col == 1).astype(np.float64), dtype=jnp.float64)[:, None]
        mask_neg = jnp.asarray((col == -1).astype(np.float64), dtype=jnp.float64)[:, None]

        # Signed correction amplitude on (c0, c2) is +mask_pos*w_pos - mask_neg*w_neg
        w_eff = mask_pos * w_pos - mask_neg * w_neg
        dw_du = mask_pos * dwp_du - mask_neg * dwn_du
        dw_dv = mask_pos * dwp_dv - mask_neg * dwn_dv

        val_corr = zeta * w_eff  # (E_b, Q_b)
        d_u = zeta * dw_du
        d_v = zeta * dw_dv
        d_n = dzeta_dxn * w_eff

        grad_corr = jnp.zeros_like(dphi_out[:, :, 0, :])
        grad_corr = grad_corr.at[..., ax_u].add(d_u)
        grad_corr = grad_corr.at[..., ax_v].add(d_v)
        grad_corr = grad_corr.at[..., ax_n].add(d_n)

        for corner_idx, c_sgn in ((c0, 1.0), (c1, -1.0), (c2, 1.0), (c3, -1.0)):
            phi_out = phi_out.at[:, :, corner_idx].add(c_sgn * val_corr)
            dphi_out = dphi_out.at[:, :, corner_idx, :].add(c_sgn * grad_corr)

    return phi_out, dphi_out


class HeavisideEnrichment(XFEMEnrichment):
    r"""Shifted generalized Heaviside step enrichment $\frac{1}{2}(H(\phi(x)) - H(\phi(x_I)))$.

    The factor $\frac{1}{2}$ normalizes the jump $[\![\Psi_I]\!]_\Gamma = +1$ so the
    enriched DOF directly represents the primary field jump amplitude at node $I$.
    """

    n_modes: int = 1
    is_cell_local: bool = False

    def __init__(
        self,
        level_set: LevelSetGeometry,
        *,
        support_tol: float = 1e-9,
        snap_tol: float = 1e-12,
    ) -> None:
        self._level_set = level_set
        self.support_tol = float(support_tol)
        self.snap_tol = float(snap_tol)

    @property
    def level_set(self) -> LevelSetGeometry:
        return self._level_set

    def select_candidate_entities(
        self,
        mesh: Mesh,
        classification: ElementClassification | None,
        *,
        excluded_nodes: np.ndarray | None = None,
    ) -> np.ndarray:
        cls_res = (
            classify_elements(mesh, self._level_set, snap_tol=self.snap_tol)
            if classification is None
            else classification
        )
        # Active on strictly CUT elements (not TIP elements, whose crack terminates inside K)
        node_parts: list[np.ndarray] = []
        for b_idx, blk in enumerate(mesh.cell_blocks):
            s_off = mesh.block_offsets[b_idx]
            e_off = mesh.block_offsets[b_idx + 1]
            st_b = cls_res.cell_status[s_off:e_off]
            cut_loc = np.flatnonzero(st_b == CUT)
            if cut_loc.size > 0:
                node_parts.append(blk.cells[cut_loc].ravel())

        if not node_parts:
            return np.empty((0,), dtype=np.int32)
        cands = np.unique(np.concatenate(node_parts)).astype(np.int32)
        if excluded_nodes is not None and excluded_nodes.size > 0:
            cands = np.setdiff1d(cands, np.asarray(excluded_nodes, dtype=np.int32), assume_unique=True)
        return cands.astype(np.int32)

    def evaluate_on_element_batch(
        self,
        cell_type: CellType,
        degree: int,
        cell_coords: jax.Array,
        xi_q: jax.Array,
        x_q: jax.Array,
        inv_J: jax.Array,
        phi_std: jax.Array,
        dphi_dx_std: jax.Array,
        active_local_slots: np.ndarray,
        mode_indices: np.ndarray,
        *,
        side: jax.Array | float | None = None,
        cell_vertex_ids: np.ndarray | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        del cell_type, degree, xi_q, inv_J, mode_indices, cell_vertex_ids
        n_elem, n_quad, dim = x_q.shape
        n_k = active_local_slots.shape[1]
        if n_elem == 0 or n_k == 0:
            return (
                jnp.zeros((n_elem, n_quad, n_k), dtype=jnp.float64),
                jnp.zeros((n_elem, n_quad, n_k, dim), dtype=jnp.float64),
            )

        phi_std_3d = _broadcast_phi_std(phi_std, n_elem)
        slots_jax = jnp.asarray(np.maximum(active_local_slots, 0), dtype=jnp.int32)
        valid_k = jnp.asarray(active_local_slots >= 0, dtype=jnp.float64)  # (E_b, K)

        # Evaluate H(phi(x_q))
        if side is not None and (
            isinstance(side, (int, float)) or not self._level_set.is_curved
        ):
            h_xq = jnp.broadcast_to(jnp.asarray(side, dtype=jnp.float64), (n_elem, n_quad))
        else:
            phi_xq = self._level_set.evaluate(x_q)
            h_xq = _generalized_sign_jax(phi_xq)
        if isinstance(self._level_set, CrackLevelSet):
            # Ahead of crack tip (psi > 0) there is no jump across phi = 0 if uncut,
            # while on cut crack faces H(phi) jumps across phi = 0.
            pass

        # Nodal values phi(x_I) with near-vertex snapping consistent with classify_elements
        n_corners = cell_coords.shape[1]
        spans = jnp.max(cell_coords[:, :n_corners, :], axis=1) - jnp.min(
            cell_coords[:, :n_corners, :], axis=1
        )
        h_elem = jnp.linalg.norm(spans, axis=-1, keepdims=True)  # (E_b, 1)
        phi_nodes = self._level_set.evaluate(cell_coords)  # (E_b, N_std)
        phi_nodes = jnp.where(jnp.abs(phi_nodes) <= self.snap_tol * h_elem, 0.0, phi_nodes)
        h_nodes = _generalized_sign_jax(phi_nodes)  # (E_b, N_std)

        e_idx = jnp.arange(n_elem, dtype=jnp.int32)[:, None]
        h_node_k = h_nodes[e_idx, slots_jax]  # (E_b, K)
        psi_shift = 0.5 * (h_xq[:, :, None] - h_node_k[:, None, :]) * valid_k[:, None, :]

        n_k_vals = phi_std_3d[e_idx[:, :, None], jnp.arange(n_quad)[None, :, None], slots_jax[:, None, :]]
        dn_k_vals = dphi_dx_std[e_idx[:, :, None], jnp.arange(n_quad)[None, :, None], slots_jax[:, None, :], :]

        phi_enr = n_k_vals * psi_shift
        dphi_dx_enr = dn_k_vals * psi_shift[:, :, :, None]
        return phi_enr, dphi_dx_enr


class RidgeEnrichment(XFEMEnrichment):
    """Weak-discontinuity ridge enrichment for unfitted bimaterial interfaces.

    Modes:
    - ``"moes"`` (default): Moës modified abs-enrichment built from degree-1 corner
      Lagrange functions $\\varphi_a^{(1)}(\\boldsymbol{\\xi}) \\ge 0$:
      $$\\chi_e(\\boldsymbol{\\xi}) = \\sum_{a=0}^{N_V - 1} |\\phi_{e,a}| \\varphi_a^{(1)}(\\boldsymbol{\\xi})
        - \\left|\\sum_{a=0}^{N_V - 1} \\phi_{e,a} \\varphi_a^{(1)}(\\boldsymbol{\\xi})\\right|,$$
      shifted at higher-order nodes by $-\\chi_e(\\boldsymbol{\\xi}_I)$. Vanishes
      identically on all uncut elements for arbitrary polynomial degree $p \\ge 1$!
    - ``"abs"``: Shifted signed-distance ridge $|\\phi(\\mathbf{x})| - |\\phi(\\mathbf{x}_I)|$
      (places the kink directly on curved $\\phi(\\mathbf{x}) = 0$ contours, with
      adjacent uncut blending elements included in enriched batches).
    """

    n_modes: int = 1
    is_cell_local: bool = False

    def __init__(
        self,
        level_set: LevelSetGeometry,
        *,
        mode: Literal["moes", "abs"] = "moes",
        support_tol: float = 1e-9,
        snap_tol: float = 1e-12,
    ) -> None:
        if mode not in ("moes", "abs"):
            raise ValueError(f"RidgeEnrichment mode must be 'moes' or 'abs', got {mode!r}.")
        self._level_set = level_set
        self.mode: Literal["moes", "abs"] = mode
        self.support_tol = float(support_tol)
        self.snap_tol = float(snap_tol)
        self._cut_corner_mask: np.ndarray | None = None
        self._active_elem_mask: np.ndarray | None = None
        self._hex_split_map: dict[tuple[int, ...], tuple[int, int, int, int, int, int]] = {}

    @property
    def level_set(self) -> LevelSetGeometry:
        return self._level_set

    def is_element_active(self, global_elem_id: int) -> bool:
        """Return True if element carries non-zero ridge basis functions."""
        if self._active_elem_mask is None:
            return True
        return bool(self._active_elem_mask[int(global_elem_id)])

    def select_candidate_entities(
        self,
        mesh: Mesh,
        classification: ElementClassification | None,
        *,
        excluded_nodes: np.ndarray | None = None,
    ) -> np.ndarray:
        cls_res = (
            classify_elements(mesh, self._level_set, snap_tol=self.snap_tol)
            if classification is None
            else classification
        )
        cut_corner_mask = np.zeros((mesh.n_vertices,), dtype=bool)
        active_elem_mask = np.zeros((mesh.n_cells,), dtype=bool)
        for b_idx, blk in enumerate(mesh.cell_blocks):
            s_off = mesh.block_offsets[b_idx]
            e_off = mesh.block_offsets[b_idx + 1]
            st_b = cls_res.cell_status[s_off:e_off]
            cut_loc = np.flatnonzero((st_b == CUT) | (st_b == TIP))
            if cut_loc.size > 0:
                n_corners = blk.cell_type.n_vertices
                cut_corner_mask[blk.cells[cut_loc, :n_corners].ravel()] = True
                if self.mode == "moes":
                    active_elem_mask[s_off + cut_loc] = True

        node_parts: list[np.ndarray] = []
        if self.mode == "moes":
            for b_idx, blk in enumerate(mesh.cell_blocks):
                s_off = mesh.block_offsets[b_idx]
                e_off = mesh.block_offsets[b_idx + 1]
                act_loc = np.flatnonzero(active_elem_mask[s_off:e_off])
                if act_loc.size > 0:
                    n_corners = blk.cell_type.n_vertices
                    node_parts.append(blk.cells[act_loc, :n_corners].ravel())
        else:
            # Fries (2008) corrected abs-enrichment: enrich all nodes of cut + 1-ring blending
            # cells (cells with >= 1 corner in cut_corner_mask) so Partition of Unity holds
            # everywhere on the ramp support while R(x) == 0 on all outer uncut cells!
            for b_idx, blk in enumerate(mesh.cell_blocks):
                s_off = mesh.block_offsets[b_idx]
                n_corners = blk.cell_type.n_vertices
                has_cut_corner = np.any(cut_corner_mask[blk.cells[:, :n_corners]], axis=1)
                act_loc = np.flatnonzero(has_cut_corner)
                if act_loc.size > 0:
                    active_elem_mask[s_off + act_loc] = True
                    node_parts.append(blk.cells[act_loc].ravel())

        self._cut_corner_mask = cut_corner_mask
        self._active_elem_mask = active_elem_mask
        self._hex_split_map = (
            detect_hex_split_face_diagonals(mesh) if self.mode == "moes" else {}
        )

        if not node_parts:
            return np.empty((0,), dtype=np.int32)
        cands = np.unique(np.concatenate(node_parts)).astype(np.int32)
        if excluded_nodes is not None and excluded_nodes.size > 0:
            cands = np.setdiff1d(cands, np.asarray(excluded_nodes, dtype=np.int32), assume_unique=True)
        return cands.astype(np.int32)

    def evaluate_on_element_batch(
        self,
        cell_type: CellType,
        degree: int,
        cell_coords: jax.Array,
        xi_q: jax.Array,
        x_q: jax.Array,
        inv_J: jax.Array,
        phi_std: jax.Array,
        dphi_dx_std: jax.Array,
        active_local_slots: np.ndarray,
        mode_indices: np.ndarray,
        *,
        side: jax.Array | float | None = None,
        cell_vertex_ids: np.ndarray | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        del mode_indices
        n_elem, n_quad, dim = x_q.shape
        n_k = active_local_slots.shape[1]
        if n_elem == 0 or n_k == 0:
            return (
                jnp.zeros((n_elem, n_quad, n_k), dtype=jnp.float64),
                jnp.zeros((n_elem, n_quad, n_k, dim), dtype=jnp.float64),
            )

        phi_std_3d = _broadcast_phi_std(phi_std, n_elem)
        slots_jax = jnp.asarray(np.maximum(active_local_slots, 0), dtype=jnp.int32)
        valid_k = jnp.asarray(active_local_slots >= 0, dtype=jnp.float64)
        e_idx = jnp.arange(n_elem, dtype=jnp.int32)[:, None]
        q_idx = jnp.arange(n_quad, dtype=jnp.int32)[None, :, None]

        n_k_vals = phi_std_3d[e_idx[:, :, None], q_idx, slots_jax[:, None, :]]
        dn_k_vals = dphi_dx_std[e_idx[:, :, None], q_idx, slots_jax[:, None, :], :]

        ref_p1 = get_reference_element(cell_type, 1)
        n_corners = cell_type.n_vertices
        p_dim = ref_p1.parametric_dim
        xi_3d = _broadcast_xi_q(xi_q, n_elem)  # (E_b, Q_b, P)
        if not isinstance(xi_3d, jax.core.Tracer):
            xi_np_flat = np.asarray(xi_3d, dtype=np.float64).reshape(-1, p_dim)
            p1_np, dp1_np = ref_p1.tabulate(xi_np_flat)
            phi1_q = jnp.asarray(
                p1_np.reshape(n_elem, n_quad, n_corners), dtype=jnp.float64
            )
            dphi1_dxi_q = jnp.asarray(
                dp1_np.reshape(n_elem, n_quad, n_corners, p_dim), dtype=jnp.float64
            )
        else:
            from ..fem.geometry import _tabulate_lagrange_jax

            phi1_q, dphi1_dxi_q = _tabulate_lagrange_jax(cell_type, 1, xi_3d)
        dphi1_dx_q = jnp.einsum("eqap,eqdp->eqad", dphi1_dxi_q, inv_J)  # (E_b, Q_b, N_V, D)

        if self.mode == "abs":
            phi_xq = self._level_set.evaluate(x_q)  # (E_b, Q_b)
            grad_phi_xq = self._level_set.gradient(x_q)  # (E_b, Q_b, D)
            if side is not None and (
                isinstance(side, (int, float)) or not self._level_set.is_curved
            ):
                sgn_q = jnp.broadcast_to(jnp.asarray(side, dtype=jnp.float64), (n_elem, n_quad))
            else:
                sgn_q = _generalized_sign_jax(phi_xq)
            abs_phi_q = jnp.abs(phi_xq)
            grad_abs_q = sgn_q[:, :, None] * grad_phi_xq  # (E_b, Q_b, D)

            abs_phi_nodes = jnp.abs(self._level_set.evaluate(cell_coords))  # (E_b, N_std)
            abs_node_k = abs_phi_nodes[e_idx, slots_jax]  # (E_b, K)

            # Fries (2008) cutoff ramp R_e(xi) = sum_{a in N_cut} varphi_a^(1)(xi):
            # Identically 1 on cut cells, linear 1->0 ramp on blending cells, 0 outside!
            if cell_vertex_ids is not None and self._cut_corner_mask is not None:
                m_ea = jnp.asarray(
                    self._cut_corner_mask[np.asarray(cell_vertex_ids, dtype=np.int32)[:, :n_corners]],
                    dtype=jnp.float64,
                )
                ramp_q = jnp.einsum("ea,eqa->eq", m_ea, phi1_q)
                grad_ramp_q = jnp.einsum("ea,eqad->eqd", m_ea, dphi1_dx_q)
            else:
                ramp_q = jnp.ones((n_elem, n_quad), dtype=jnp.float64)
                grad_ramp_q = jnp.zeros((n_elem, n_quad, dim), dtype=jnp.float64)

            diff_abs = abs_phi_q[:, :, None] - abs_node_k[:, None, :]  # (E_b, Q_b, K)
            psi = ramp_q[:, :, None] * diff_abs * valid_k[:, None, :]
            dpsi_dx = (
                grad_ramp_q[:, :, None, :] * diff_abs[:, :, :, None]
                + ramp_q[:, :, None, None] * grad_abs_q[:, :, None, :]
            ) * valid_k[:, None, :, None]

            phi_enr = n_k_vals * psi
            dphi_dx_enr = dn_k_vals * psi[:, :, :, None] + n_k_vals[:, :, :, None] * dpsi_dx
            return phi_enr, dphi_dx_enr

        # mode == "moes": degree-1 corner Lagrange shape functions varphi_a^(1)(xi) >= 0
        hex_diag_codes: np.ndarray | None = None
        if (
            cell_type == CellType.HEXAHEDRON
            and cell_vertex_ids is not None
            and self._hex_split_map
        ):
            cand_codes = lookup_hex_diag_codes(
                np.asarray(cell_vertex_ids, dtype=np.int32), self._hex_split_map
            )
            if np.any(cand_codes != 0):
                hex_diag_codes = cand_codes
                phi1_q, dphi1_dxi_q = apply_hex_split_face_correction_jax(
                    xi_3d, phi1_q, dphi1_dxi_q, hex_diag_codes
                )
                dphi1_dx_q = jnp.einsum("eqap,eqdp->eqad", dphi1_dxi_q, inv_J)

        ref_p = get_reference_element(cell_type, degree)
        # Tabulate degree-1 basis on degree-p reference_nodes
        with jax.ensure_compile_time_eval():
            phi1_nodes_np, dphi1_nodes_np = ref_p1.tabulate(ref_p.reference_nodes)
            phi1_nodes_jax = jnp.asarray(phi1_nodes_np, dtype=jnp.float64)  # (N_std, N_V)
            dphi1_nodes_jax = jnp.asarray(dphi1_nodes_np, dtype=jnp.float64)

        corner_coords = cell_coords[:, :n_corners, :]  # (E_b, N_V, D)
        spans = jnp.max(corner_coords, axis=1) - jnp.min(corner_coords, axis=1)
        h_elem = jnp.linalg.norm(spans, axis=-1, keepdims=True)
        phi_corners = self._level_set.evaluate(corner_coords)  # (E_b, N_V)
        phi_corners = jnp.where(
            jnp.abs(phi_corners) <= self.snap_tol * h_elem, 0.0, phi_corners
        )
        abs_phi_corners = jnp.abs(phi_corners)

        # Uncut elements: if all phi_corners >= 0 or all phi_corners <= 0, chi_e is identically 0!
        is_cut_elem = (jnp.min(phi_corners, axis=1) < 0.0) & (
            jnp.max(phi_corners, axis=1) > 0.0
        )
        cut_elem_mask = is_cut_elem.astype(jnp.float64)  # (E_b, Q_b / E_b)

        sum_abs_q = jnp.einsum("ea,eqa->eq", abs_phi_corners, phi1_q)
        phi_lin_q = jnp.einsum("ea,eqa->eq", phi_corners, phi1_q)
        chi_q = (sum_abs_q - jnp.abs(phi_lin_q)) * cut_elem_mask[:, None]  # (E_b, Q_b)

        if side is not None and not self._level_set.is_curved:
            sgn_lin = jnp.broadcast_to(jnp.asarray(side, dtype=jnp.float64), (n_elem, n_quad))
        else:
            sgn_lin = _generalized_sign_jax(phi_lin_q)

        grad_sum_abs = jnp.einsum("ea,eqad->eqd", abs_phi_corners, dphi1_dx_q)
        grad_phi_lin = jnp.einsum("ea,eqad->eqd", phi_corners, dphi1_dx_q)
        grad_chi_q = (
            grad_sum_abs - sgn_lin[:, :, None] * grad_phi_lin
        ) * cut_elem_mask[:, None, None]

        # Corner Partition-of-Unity varphi_c^(1)(xi) * chi_e(xi), shifted by its degree-p
        # Lagrange nodal interpolant (identically 0 for p == 1, Kronecker-0 at all nodes for p >= 2!)
        slots_corner = jnp.minimum(slots_jax, n_corners - 1)
        p1_k_vals = phi1_q[e_idx[:, :, None], q_idx, slots_corner[:, None, :]]  # (E_b, Q_b, K)
        dp1_k_vals = dphi1_dx_q[e_idx[:, :, None], q_idx, slots_corner[:, None, :], :]  # (E_b, Q_b, K, D)

        raw_enr = p1_k_vals * chi_q[:, :, None]
        draw_enr = (
            dp1_k_vals * chi_q[:, :, None, None]
            + p1_k_vals[:, :, :, None] * grad_chi_q[:, :, None, :]
        )

        if degree > 1:
            if hex_diag_codes is not None:
                xi_nodes_b = jnp.broadcast_to(
                    jnp.asarray(ref_p.reference_nodes, dtype=jnp.float64)[None, :, :],
                    (n_elem, ref_p.n_nodes, p_dim),
                )
                phi1_n_3d = jnp.broadcast_to(
                    phi1_nodes_jax[None, :, :], (n_elem, ref_p.n_nodes, n_corners)
                )
                dphi1_n_3d = jnp.broadcast_to(
                    dphi1_nodes_jax[None, :, :, :],
                    (n_elem, ref_p.n_nodes, n_corners, p_dim),
                )
                phi1_n_corr, _ = apply_hex_split_face_correction_jax(
                    xi_nodes_b, phi1_n_3d, dphi1_n_3d, hex_diag_codes
                )
                sum_abs_nodes = jnp.einsum("ea,ena->en", abs_phi_corners, phi1_n_corr)
                phi_lin_nodes = jnp.einsum("ea,ena->en", phi_corners, phi1_n_corr)
                chi_nodes = (sum_abs_nodes - jnp.abs(phi_lin_nodes)) * cut_elem_mask[:, None]
                p1_at_nodes_k = phi1_n_corr[e_idx[:, :, None], jnp.arange(ref_p.n_nodes)[None, :, None], slots_corner[:, None, :]]
            else:
                sum_abs_nodes = jnp.einsum("ea,na->en", abs_phi_corners, phi1_nodes_jax)
                phi_lin_nodes = jnp.einsum("ea,na->en", phi_corners, phi1_nodes_jax)
                chi_nodes = (sum_abs_nodes - jnp.abs(phi_lin_nodes)) * cut_elem_mask[:, None]  # (E_b, N_std)
                # nodal values of varphi_c^(1)(xi_I) * chi_e(xi_I) at all N_std nodes: (E_b, N_std, K)
                p1_at_nodes_k = phi1_nodes_jax[:, slots_corner]  # (N_std, E_b, K)
                p1_at_nodes_k = jnp.moveaxis(p1_at_nodes_k, 0, 1)  # (E_b, N_std, K)
            nodal_vals_k = p1_at_nodes_k * chi_nodes[:, :, None]  # (E_b, N_std, K)
            interp_q = jnp.einsum("eqn,enk->eqk", phi_std_3d, nodal_vals_k)
            dinterp_q = jnp.einsum("eqnd,enk->eqkd", dphi_dx_std, nodal_vals_k)
            raw_enr = raw_enr - interp_q
            draw_enr = draw_enr - dinterp_q

        phi_enr = raw_enr * valid_k[:, None, :]
        dphi_dx_enr = draw_enr * valid_k[:, None, :, None]
        return phi_enr, dphi_dx_enr


def _eval_crack_branch_modes_and_grads(
    crack_ls: CrackLevelSet,
    x: jax.Array,
    *,
    side: jax.Array | float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate 4 LEFM crack-tip branch functions and spatial gradients at ``x`` ``(..., D)``.

    Returns
    -------
    F : jax.Array of shape ``(..., 4)``
    dF_dx : jax.Array of shape ``(..., 4, D)``
    """
    phi = crack_ls.evaluate(x)
    psi = crack_ls.evaluate_front(x)
    grad_phi = crack_ls.gradient(x)
    grad_psi = crack_ls.gradient_front(x)

    r = jnp.sqrt(psi * psi + phi * phi)
    theta = jnp.arctan2(phi, psi)
    if side is not None:
        side_arr = jnp.broadcast_to(jnp.asarray(side, dtype=jnp.float64), phi.shape)
        on_crack_face = (psi < 0.0) & (jnp.abs(phi) <= 1e-12 * jnp.maximum(r, 1.0))
        theta = jnp.where(on_crack_face, side_arr * jnp.pi, theta)

    sqrt_r = jnp.sqrt(r)
    half_t = 0.5 * theta
    three_half_t = 1.5 * theta
    s_half = jnp.sin(half_t)
    c_half = jnp.cos(half_t)
    s_t = jnp.sin(theta)
    c_t = jnp.cos(theta)
    s_3half = jnp.sin(three_half_t)
    c_3half = jnp.cos(three_half_t)

    f0 = sqrt_r * s_half
    f1 = sqrt_r * c_half
    f2 = sqrt_r * s_half * s_t
    f3 = sqrt_r * c_half * s_t
    F = jnp.stack([f0, f1, f2, f3], axis=-1)

    inv_2sqrt_r = jnp.where(r > 1e-28, 0.5 / jnp.sqrt(jnp.maximum(r, 1e-28)), 0.0)

    df0_d1 = -inv_2sqrt_r * s_half
    df0_d2 = inv_2sqrt_r * c_half

    df1_d1 = inv_2sqrt_r * c_half
    df1_d2 = inv_2sqrt_r * s_half

    df2_d1 = -inv_2sqrt_r * s_t * s_3half
    df2_d2 = inv_2sqrt_r * (s_half + c_t * s_3half)

    df3_d1 = -inv_2sqrt_r * s_t * c_3half
    df3_d2 = inv_2sqrt_r * (c_half + c_t * c_3half)

    dF_d1 = jnp.stack([df0_d1, df1_d1, df2_d1, df3_d1], axis=-1)
    dF_d2 = jnp.stack([df0_d2, df1_d2, df2_d2, df3_d2], axis=-1)

    dF_dx = (
        dF_d1[..., :, None] * grad_psi[..., None, :]
        + dF_d2[..., :, None] * grad_phi[..., None, :]
    )
    return F, dF_dx


class CrackTipBranchEnrichment(XFEMEnrichment):
    """4-mode LEFM asymptotic crack-tip/front branch enrichment in 2D and 3D:

    $$\\{ \\sqrt{r}\\sin(\\theta/2),\\; \\sqrt{r}\\cos(\\theta/2),\\;
          \\sqrt{r}\\sin(\\theta/2)\\sin\\theta,\\; \\sqrt{r}\\cos(\\theta/2)\\sin\\theta \\}.$$
    """

    n_modes: int = 4
    is_cell_local: bool = False

    def __init__(
        self,
        crack_level_set: CrackLevelSet,
        *,
        cutoff_radius: float | None = None,
        support_tol: float = 1e-9,
        snap_tol: float = 1e-12,
    ) -> None:
        if not isinstance(crack_level_set, CrackLevelSet):
            raise TypeError(
                f"CrackTipBranchEnrichment requires a CrackLevelSet, got {type(crack_level_set).__name__}."
            )
        self._crack_ls = crack_level_set
        self.cutoff_radius = None if cutoff_radius is None else float(cutoff_radius)
        self.support_tol = float(support_tol)
        self.snap_tol = float(snap_tol)

    @property
    def level_set(self) -> CrackLevelSet:
        return self._crack_ls

    def select_candidate_entities(
        self,
        mesh: Mesh,
        classification: ElementClassification | None,
        *,
        excluded_nodes: np.ndarray | None = None,
    ) -> np.ndarray:
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        if self.cutoff_radius is not None:
            r_v, _ = self._crack_ls.polar_coordinates(verts)
            cands = np.flatnonzero(np.asarray(r_v) <= self.cutoff_radius + 1e-14).astype(np.int32)
        else:
            cls_res = (
                classify_elements(mesh, self._crack_ls, snap_tol=self.snap_tol)
                if classification is None
                else classification
            )
            node_parts: list[np.ndarray] = []
            for b_idx, blk in enumerate(mesh.cell_blocks):
                s_off = mesh.block_offsets[b_idx]
                e_off = mesh.block_offsets[b_idx + 1]
                st_b = cls_res.cell_status[s_off:e_off]
                tip_loc = np.flatnonzero(st_b == TIP)
                if tip_loc.size > 0:
                    node_parts.append(blk.cells[tip_loc].ravel())
            if not node_parts:
                # Fallback if tip lies right on a vertex/edge between elements without strict TIP cell:
                r_v, _ = self._crack_ls.polar_coordinates(verts)
                min_h = float(np.min(cls_res.vertex_h)) if cls_res.vertex_h.size > 0 else 1.0
                cands = np.flatnonzero(np.asarray(r_v) <= 0.75 * min_h).astype(np.int32)
            else:
                cands = np.unique(np.concatenate(node_parts)).astype(np.int32)

        if excluded_nodes is not None and excluded_nodes.size > 0:
            cands = np.setdiff1d(cands, np.asarray(excluded_nodes, dtype=np.int32), assume_unique=True)
        return cands.astype(np.int32)

    def evaluate_on_element_batch(
        self,
        cell_type: CellType,
        degree: int,
        cell_coords: jax.Array,
        xi_q: jax.Array,
        x_q: jax.Array,
        inv_J: jax.Array,
        phi_std: jax.Array,
        dphi_dx_std: jax.Array,
        active_local_slots: np.ndarray,
        mode_indices: np.ndarray,
        *,
        side: jax.Array | float | None = None,
        cell_vertex_ids: np.ndarray | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        del cell_type, degree, xi_q, inv_J, cell_vertex_ids
        n_elem, n_quad, dim = x_q.shape
        n_k = active_local_slots.shape[1]
        if n_elem == 0 or n_k == 0:
            return (
                jnp.zeros((n_elem, n_quad, n_k), dtype=jnp.float64),
                jnp.zeros((n_elem, n_quad, n_k, dim), dtype=jnp.float64),
            )

        phi_std_3d = _broadcast_phi_std(phi_std, n_elem)
        slots_jax = jnp.asarray(np.maximum(active_local_slots, 0), dtype=jnp.int32)
        modes_jax = jnp.asarray(np.clip(mode_indices, 0, 3), dtype=jnp.int32)
        valid_k = jnp.asarray(active_local_slots >= 0, dtype=jnp.float64)

        F_q, dF_dx_q = _eval_crack_branch_modes_and_grads(
            self._crack_ls, x_q, side=side
        )  # (E_b, Q_b, 4), (E_b, Q_b, 4, D)
        F_nodes, _ = _eval_crack_branch_modes_and_grads(
            self._crack_ls, cell_coords, side=None
        )  # (E_b, N_std, 4)

        e_idx = jnp.arange(n_elem, dtype=jnp.int32)[:, None]
        q_idx = jnp.arange(n_quad, dtype=jnp.int32)[None, :, None]

        F_q_k = F_q[e_idx[:, :, None], q_idx, modes_jax[:, None, :]]  # (E_b, Q_b, K)
        dF_q_k = dF_dx_q[e_idx[:, :, None], q_idx, modes_jax[:, None, :], :]  # (E_b, Q_b, K, D)
        F_node_k = F_nodes[e_idx, slots_jax, modes_jax]  # (E_b, K)

        psi = (F_q_k - F_node_k[:, None, :]) * valid_k[:, None, :]
        dpsi_dx = dF_q_k * valid_k[:, None, :, None]

        n_k_vals = phi_std_3d[e_idx[:, :, None], q_idx, slots_jax[:, None, :]]
        dn_k_vals = dphi_dx_std[e_idx[:, :, None], q_idx, slots_jax[:, None, :], :]

        phi_enr = n_k_vals * psi
        dphi_dx_enr = dn_k_vals * psi[:, :, :, None] + n_k_vals[:, :, :, None] * dpsi_dx
        return phi_enr, dphi_dx_enr


def _eval_element_bubble_jax(cell_type: CellType, xi_3d: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Evaluate strictly positive reference bubble $B(\\boldsymbol{\\xi})$ vanishing on $\\partial \\hat{K}$.

    Returns ``(B, dB_dxi)`` of shapes ``(E_b, Q_b)`` and ``(E_b, Q_b, P)``.
    """
    if cell_type == CellType.INTERVAL:
        t = xi_3d[..., 0]
        b = 1.0 - t * t
        db = (-2.0 * t)[..., None]
        return b, db

    if cell_type == CellType.TRIANGLE:
        r = xi_3d[..., 0]
        s = xi_3d[..., 1]
        l0 = 1.0 - r - s
        b = 27.0 * l0 * r * s
        db_dr = 27.0 * s * (l0 - r)
        db_ds = 27.0 * r * (l0 - s)
        return b, jnp.stack([db_dr, db_ds], axis=-1)

    if cell_type == CellType.QUAD:
        x0 = xi_3d[..., 0]
        x1 = xi_3d[..., 1]
        b0 = 1.0 - x0 * x0
        b1 = 1.0 - x1 * x1
        b = b0 * b1
        db = jnp.stack([-2.0 * x0 * b1, -2.0 * x1 * b0], axis=-1)
        return b, db

    if cell_type == CellType.TETRAHEDRON:
        r = xi_3d[..., 0]
        s = xi_3d[..., 1]
        t = xi_3d[..., 2]
        l0 = 1.0 - r - s - t
        b = 256.0 * l0 * r * s * t
        db_dr = 256.0 * s * t * (l0 - r)
        db_ds = 256.0 * r * t * (l0 - s)
        db_dt = 256.0 * r * s * (l0 - t)
        return b, jnp.stack([db_dr, db_ds, db_dt], axis=-1)

    if cell_type == CellType.HEXAHEDRON:
        x0 = xi_3d[..., 0]
        x1 = xi_3d[..., 1]
        x2 = xi_3d[..., 2]
        b0 = 1.0 - x0 * x0
        b1 = 1.0 - x1 * x1
        b2 = 1.0 - x2 * x2
        b = b0 * b1 * b2
        db = jnp.stack(
            [-2.0 * x0 * b1 * b2, -2.0 * x1 * b0 * b2, -2.0 * x2 * b0 * b1],
            axis=-1,
        )
        return b, db

    raise ValueError(f"Unsupported CellType {cell_type!r}.")


class CustomEnrichment(XFEMEnrichment):
    """User-defined localized or singular XFEM enrichment in 1D, 2D, and 3D.

    Supports two modes:
    1. **Shifted nodal PU (`cell_local=False`)**:
       $\\Phi_I^{\\text{enr}}(\\mathbf{x}) = N_I(\\mathbf{x})(f(\\mathbf{x}) - f(\\mathbf{x}_I))$
       active on nodes selected by ``node_selector`` (or incident to ``elements``).
    2. **Cell-local $C^0$ bubble enrichment (`cell_local=True`)**:
       $\\Phi_e^{\\text{enr}}(\\boldsymbol{\\xi}) = B_e(\\boldsymbol{\\xi}) f(\\mathbf{x}(\\boldsymbol{\\xi}))$
       (or raw $f(\\mathbf{x})$ when ``multiply_by_bubble=False``) strictly supported on
       the specified ``elements`` so neighboring elements incur zero recomputation!
    """

    n_modes: int = 1

    def __init__(
        self,
        fn: Callable[[jax.Array], jax.Array],
        *,
        grad_fn: Callable[[jax.Array], jax.Array] | None = None,
        node_selector: Callable[[np.ndarray], np.ndarray] | Sequence[int] | np.ndarray | None = None,
        elements: Sequence[int] | np.ndarray | None = None,
        cell_local: bool | None = None,
        multiply_by_bubble: bool = True,
        level_set: LevelSetGeometry | None = None,
        support_tol: float = 0.0,
    ) -> None:
        self.fn = fn
        self.grad_fn = grad_fn
        self.node_selector = node_selector
        self.elements = (
            None
            if elements is None
            else np.unique(np.atleast_1d(np.asarray(elements, dtype=np.int32)).ravel())
        )
        if cell_local is None:
            self.is_cell_local = bool(self.elements is not None and node_selector is None)
        else:
            self.is_cell_local = bool(cell_local)
        self.multiply_by_bubble = bool(multiply_by_bubble)
        self._level_set = level_set
        self.support_tol = float(support_tol)

    @property
    def level_set(self) -> LevelSetGeometry | None:
        return self._level_set

    def _eval_fn(self, x: jax.Array) -> jax.Array:
        lead = x.shape[:-1]
        dim = x.shape[-1]
        flat = x.reshape(-1, dim)
        raw = jnp.asarray(self.fn(flat), dtype=jnp.float64)
        if raw.ndim == 2 and raw.shape[1] == 1:
            raw = raw[:, 0]
        return raw.reshape(lead)

    def _eval_grad_fn(self, x: jax.Array) -> jax.Array:
        lead = x.shape[:-1]
        dim = x.shape[-1]
        flat = x.reshape(-1, dim)
        if self.grad_fn is not None:
            g = jnp.asarray(self.grad_fn(flat), dtype=jnp.float64)
        else:
            jitted_g = getattr(self, "_cached_grad_vmap_jit", None)
            if jitted_g is None:
                fn_ref = self.fn
                jitted_g = jax.jit(
                    jax.vmap(
                        jax.grad(
                            lambda pt: jnp.squeeze(
                                jnp.asarray(fn_ref(pt[None, :]), dtype=jnp.float64)
                            )
                        )
                    )
                )
                object.__setattr__(self, "_cached_grad_vmap_jit", jitted_g)
            g = jitted_g(flat)
        return g.reshape((*lead, dim))

    def select_candidate_entities(
        self,
        mesh: Mesh,
        classification: ElementClassification | None,
        *,
        excluded_nodes: np.ndarray | None = None,
    ) -> np.ndarray:
        del classification
        if self.is_cell_local:
            if self.elements is not None:
                valid = self.elements[(self.elements >= 0) & (self.elements < mesh.n_cells)]
                return valid.astype(np.int32)
            return np.arange(mesh.n_cells, dtype=np.int32)

        if self.node_selector is not None:
            if callable(self.node_selector):
                mask = np.asarray(self.node_selector(mesh.vertices), dtype=bool).ravel()
                cands = np.flatnonzero(mask).astype(np.int32)
            else:
                cands = np.unique(
                    np.atleast_1d(np.asarray(self.node_selector, dtype=np.int32)).ravel()
                )
        elif self.elements is not None:
            node_parts: list[np.ndarray] = []
            for b_idx, blk in enumerate(mesh.cell_blocks):
                s_off = mesh.block_offsets[b_idx]
                e_off = mesh.block_offsets[b_idx + 1]
                loc = self.elements[(self.elements >= s_off) & (self.elements < e_off)] - s_off
                if loc.size > 0:
                    node_parts.append(blk.cells[loc].ravel())
            cands = (
                np.unique(np.concatenate(node_parts)).astype(np.int32)
                if node_parts
                else np.empty((0,), dtype=np.int32)
            )
        else:
            cands = np.arange(mesh.n_vertices, dtype=np.int32)

        if excluded_nodes is not None and excluded_nodes.size > 0:
            cands = np.setdiff1d(cands, np.asarray(excluded_nodes, dtype=np.int32), assume_unique=True)
        return cands.astype(np.int32)

    def evaluate_on_element_batch(
        self,
        cell_type: CellType,
        degree: int,
        cell_coords: jax.Array,
        xi_q: jax.Array,
        x_q: jax.Array,
        inv_J: jax.Array,
        phi_std: jax.Array,
        dphi_dx_std: jax.Array,
        active_local_slots: np.ndarray,
        mode_indices: np.ndarray,
        *,
        side: jax.Array | float | None = None,
        cell_vertex_ids: np.ndarray | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        del degree, mode_indices, side, cell_vertex_ids
        n_elem, n_quad, dim = x_q.shape
        n_k = active_local_slots.shape[1]
        if n_elem == 0 or n_k == 0:
            return (
                jnp.zeros((n_elem, n_quad, n_k), dtype=jnp.float64),
                jnp.zeros((n_elem, n_quad, n_k, dim), dtype=jnp.float64),
            )

        f_q = self._eval_fn(x_q)  # (E_b, Q_b)
        df_dx_q = self._eval_grad_fn(x_q)  # (E_b, Q_b, D)
        valid_k = jnp.asarray(active_local_slots >= 0, dtype=jnp.float64)  # (E_b, K)

        if self.is_cell_local:
            if self.multiply_by_bubble:
                xi_3d = _broadcast_xi_q(xi_q, n_elem)
                b_q, db_dxi = _eval_element_bubble_jax(cell_type, xi_3d)
                db_dx = jnp.einsum("eqp,eqdp->eqd", db_dxi, inv_J)
                val = b_q * f_q
                grad_val = db_dx * f_q[:, :, None] + b_q[:, :, None] * df_dx_q
            else:
                val = f_q
                grad_val = df_dx_q
            phi_enr = val[:, :, None] * valid_k[:, None, :]
            dphi_dx_enr = grad_val[:, :, None, :] * valid_k[:, None, :, None]
            return phi_enr, dphi_dx_enr

        phi_std_3d = _broadcast_phi_std(phi_std, n_elem)
        slots_jax = jnp.asarray(np.maximum(active_local_slots, 0), dtype=jnp.int32)
        e_idx = jnp.arange(n_elem, dtype=jnp.int32)[:, None]
        q_idx = jnp.arange(n_quad, dtype=jnp.int32)[None, :, None]

        f_nodes = self._eval_fn(cell_coords)  # (E_b, N_std)
        f_node_k = f_nodes[e_idx, slots_jax]  # (E_b, K)

        psi = (f_q[:, :, None] - f_node_k[:, None, :]) * valid_k[:, None, :]
        dpsi_dx = df_dx_q[:, :, None, :] * valid_k[:, None, :, None]

        n_k_vals = phi_std_3d[e_idx[:, :, None], q_idx, slots_jax[:, None, :]]
        dn_k_vals = dphi_dx_std[e_idx[:, :, None], q_idx, slots_jax[:, None, :], :]

        phi_enr = n_k_vals * psi
        dphi_dx_enr = dn_k_vals * psi[:, :, :, None] + n_k_vals[:, :, :, None] * dpsi_dx
        return phi_enr, dphi_dx_enr
