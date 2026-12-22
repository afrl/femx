"""Evolving 2D/3D cohesive XFEM crack level sets, front-closing enrichment,
stateful embedded cohesive contributions, interface state projection, and
multi-step cohesive crack propagation orchestrator.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from ..cohesive.laws import TractionSeparationLaw
from ..fem.assembly import ElementContribution, _region_slices_for_batch
from ..fem.bcs import DirichletBC, MultiPointConstraint, NeumannBC, PeriodicBC
from ..fem.space import FunctionSpace
from ..mesh.mesh import Mesh
from ..physics.base import PhysicsModel
from ..physics.regions import RegionPhysics
from ..problem import Solution, SolverConfig
from ..reference.elements import CellType
from .enrichment import HeavisideEnrichment, XFEMEnrichment
from .interface import BimaterialPhysics, XFEMProblem
from .levelset import CUT, TIP, CrackLevelSet, ElementClassification, LevelSetGeometry, classify_elements
from .space import XFEMBatch, XFEMSpace


def transfer_xfem_state(
    state_old: Any,
    old_space: FunctionSpace | XFEMSpace,
    new_space: FunctionSpace | XFEMSpace,
    physics: PhysicsModel,
    *,
    delta: Any = None,
    params: Any = None,
    bound_preserving: bool = True,
) -> Any:
    """Project quadrature history state across XFEM enrichment and cut-quadrature updates."""
    from ..amr.transfer import transfer_xfem_state as _fn

    return _fn(
        state_old,
        old_space,
        new_space,
        physics,
        delta=delta,
        params=params,
        bound_preserving=bound_preserving,
    )


# ---------------------------------------------------------------------------
# 1. Evolving 2D & 3D Crack Level-Set Geometries
# ---------------------------------------------------------------------------


class EvolvingCrack2D(CrackLevelSet):
    """Piecewise-linear 2D evolving crack level set $\\phi(\\mathbf{x}), \\psi(\\mathbf{x})$."""

    def __init__(
        self,
        vertices: Sequence[Sequence[float]] | np.ndarray | jax.Array,
        *,
        is_open_start: bool = True,
    ) -> None:
        verts = np.asarray(vertices, dtype=np.float64)
        if verts.ndim != 2 or verts.shape[1] != 2 or verts.shape[0] < 2:
            raise ValueError(
                f"EvolvingCrack2D requires vertices of shape (M+1, 2) with M >= 1, got {verts.shape}."
            )
        diffs = verts[1:] - verts[:-1]
        seg_lens = np.linalg.norm(diffs, axis=-1)
        if np.any(seg_lens <= 1.0e-15):
            raise ValueError("EvolvingCrack2D segments must have strictly positive length.")

        tangents = diffs / seg_lens[:, None]
        normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=-1)
        arc_offsets = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total_len = float(arc_offsets[-1])

        # Unit angle-bisector normals and tangents at all M+1 polyline vertices
        n_verts = verts.shape[0]
        v_normals = np.empty((n_verts, 2), dtype=np.float64)
        v_tangents = np.empty((n_verts, 2), dtype=np.float64)
        v_normals[0] = normals[0]
        v_normals[-1] = normals[-1]
        v_tangents[0] = tangents[0]
        v_tangents[-1] = tangents[-1]
        for j in range(1, n_verts - 1):
            nsum = normals[j - 1] + normals[j]
            nnrm = float(np.linalg.norm(nsum))
            v_normals[j] = nsum / nnrm if nnrm > 1.0e-14 else normals[j]
            tsum = tangents[j - 1] + tangents[j]
            tnrm = float(np.linalg.norm(tsum))
            v_tangents[j] = tsum / tnrm if tnrm > 1.0e-14 else tangents[j]

        super().__init__(point=verts[-1], normal=normals[-1], tangent=tangents[-1])
        self.is_curved = bool(n_verts > 2)
        self.is_open_start = bool(is_open_start)

        self._vertices_np = verts.copy()
        self._seg_lens_np = seg_lens.copy()
        self._tangents_np = tangents.copy()
        self._normals_np = normals.copy()
        self._arc_offsets_np = arc_offsets[:-1].copy()
        self._total_length = total_len
        self._vertex_normals_np = v_normals
        self._vertex_tangents_np = v_tangents

        self._vertices_jax = jnp.asarray(self._vertices_np, dtype=jnp.float64)
        self._seg_lens_jax = jnp.asarray(self._seg_lens_np, dtype=jnp.float64)
        self._tangents_jax = jnp.asarray(self._tangents_np, dtype=jnp.float64)
        self._normals_jax = jnp.asarray(self._normals_np, dtype=jnp.float64)
        self._arc_offsets_jax = jnp.asarray(self._arc_offsets_np, dtype=jnp.float64)
        self._vertex_normals_jax = jnp.asarray(self._vertex_normals_np, dtype=jnp.float64)
        self._vertex_tangents_jax = jnp.asarray(self._vertex_tangents_np, dtype=jnp.float64)

    @classmethod
    def from_segment(
        cls,
        start: Sequence[float] | np.ndarray,
        end: Sequence[float] | np.ndarray,
        *,
        is_open_start: bool = True,
    ) -> EvolvingCrack2D:
        return cls([start, end], is_open_start=is_open_start)

    @property
    def vertices(self) -> np.ndarray:
        return self._vertices_np.copy()

    @property
    def length(self) -> float:
        return self._total_length

    @property
    def tip(self) -> np.ndarray:
        return self._vertices_np[-1].copy()

    @property
    def tip_tangent(self) -> np.ndarray:
        return self._tangents_np[-1].copy()

    @property
    def tip_normal(self) -> np.ndarray:
        return self._normals_np[-1].copy()

    @property
    def start_tip(self) -> np.ndarray:
        return self._vertices_np[0].copy()

    @property
    def start_tangent(self) -> np.ndarray:
        return (-self._tangents_np[0]).copy()

    def _project_host(
        self, flat: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(phi, psi, grad_phi, grad_psi)`` for ``(N, 2)`` host array."""
        n_segs = self._seg_lens_np.shape[0]
        if n_segs == 1:
            dx = flat - self._vertices_np[0]
            s = dx @ self._tangents_np[0]
            phi = dx @ self._normals_np[0]
            g_phi = np.broadcast_to(self._normals_np[0], flat.shape).copy()
            if self.is_open_start:
                psi = s - self._total_length
                g_psi = np.broadcast_to(self._tangents_np[0], flat.shape).copy()
            else:
                psi = np.maximum(-s, s - self._total_length)
                use_start = (-s) > (s - self._total_length)
                g_psi = np.where(use_start[:, None], -self._tangents_np[0], self._tangents_np[0])
            return phi, psi, g_phi, g_psi

        # Vectorized projection onto M extended segments: (N, M, 2)
        rel = flat[:, None, :] - self._vertices_np[:-1][None, :, :]
        raw_tau = np.sum(rel * self._tangents_np[None, :, :], axis=-1)  # (N, M)
        lo = np.zeros((n_segs,), dtype=np.float64)
        hi = self._seg_lens_np.copy()
        lo[0] = -np.inf
        hi[-1] = np.inf
        tau = np.clip(raw_tau, lo[None, :], hi[None, :])  # (N, M)

        p_seg = self._vertices_np[:-1][None, :, :] + tau[:, :, None] * self._tangents_np[None, :, :]
        diff = flat[:, None, :] - p_seg  # (N, M, 2)
        dist_sq = np.sum(diff * diff, axis=-1)
        k_best = np.argmin(dist_sq, axis=-1)  # (N,)
        rows = np.arange(flat.shape[0])

        tau_best = tau[rows, k_best]
        len_best = self._seg_lens_np[k_best]
        d_vec = diff[rows, k_best]
        dist = np.sqrt(np.maximum(dist_sq[rows, k_best], 0.0))

        at_left_kink = (k_best > 0) & (tau_best <= 1.0e-13 * len_best)
        at_right_kink = (k_best < n_segs - 1) & (tau_best >= (1.0 - 1.0e-13) * len_best)
        kink_v_idx = np.where(at_left_kink, k_best, k_best + 1)
        is_kink = at_left_kink | at_right_kink

        n_eff = np.where(
            is_kink[:, None],
            self._vertex_normals_np[kink_v_idx],
            self._normals_np[k_best],
        )
        t_eff = np.where(
            is_kink[:, None],
            self._vertex_tangents_np[kink_v_idx],
            self._tangents_np[k_best],
        )

        dot_n = np.sum(d_vec * n_eff, axis=-1)
        sgn = np.where(dot_n < 0.0, -1.0, 1.0)
        phi = np.where(is_kink, sgn * dist, dot_n)
        radial_grad = sgn[:, None] * d_vec / np.maximum(dist[:, None], 1.0e-30)
        g_phi = np.where((is_kink & (dist > 1.0e-13))[:, None], radial_grad, n_eff)

        s_arc = self._arc_offsets_np[k_best] + tau_best
        if self.is_open_start:
            psi = s_arc - self._total_length
            g_psi = t_eff
        else:
            psi = np.maximum(-s_arc, s_arc - self._total_length)
            use_start = (-s_arc) > (s_arc - self._total_length)
            g_psi = np.where(use_start[:, None], -t_eff, t_eff)
        return phi, psi, g_phi, g_psi

    def _project_arc_length_host(self, x: np.ndarray) -> np.ndarray:
        """Return signed arc-length coordinate ``s`` (``0`` at ``start_tip``, ``L`` at ``tip``)."""
        arr = np.asarray(x, dtype=np.float64)
        lead = arr.shape[:-1]
        flat = arr.reshape(-1, 2)
        n_segs = self._seg_lens_np.shape[0]
        if n_segs == 1:
            s = (flat - self._vertices_np[0]) @ self._tangents_np[0]
            return s.reshape(lead)
        rel = flat[:, None, :] - self._vertices_np[:-1][None, :, :]
        raw_tau = np.sum(rel * self._tangents_np[None, :, :], axis=-1)
        lo = np.zeros((n_segs,), dtype=np.float64)
        hi = self._seg_lens_np.copy()
        lo[0] = -np.inf
        hi[-1] = np.inf
        tau = np.clip(raw_tau, lo[None, :], hi[None, :])
        p_seg = self._vertices_np[:-1][None, :, :] + tau[:, :, None] * self._tangents_np[None, :, :]
        diff = flat[:, None, :] - p_seg
        dist_sq = np.sum(diff * diff, axis=-1)
        k_best = np.argmin(dist_sq, axis=-1)
        rows = np.arange(flat.shape[0])
        s_arc = self._arc_offsets_np[k_best] + tau[rows, k_best]
        return s_arc.reshape(lead)

    def _project_jax(
        self, flat: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return ``(phi, psi, grad_phi, grad_psi)`` for ``(N, 2)`` JAX array."""
        n_segs = int(self._seg_lens_np.shape[0])
        if n_segs == 1:
            dx = flat - self._vertices_jax[0]
            s = jnp.sum(dx * self._tangents_jax[0], axis=-1)
            phi = jnp.sum(dx * self._normals_jax[0], axis=-1)
            g_phi = jnp.broadcast_to(self._normals_jax[0], flat.shape)
            if self.is_open_start:
                psi = s - self._total_length
                g_psi = jnp.broadcast_to(self._tangents_jax[0], flat.shape)
            else:
                psi = jnp.maximum(-s, s - self._total_length)
                use_start = (-s) > (s - self._total_length)
                g_psi = jnp.where(use_start[:, None], -self._tangents_jax[0], self._tangents_jax[0])
            return phi, psi, g_phi, g_psi

        rel = flat[:, None, :] - self._vertices_jax[:-1][None, :, :]
        raw_tau = jnp.sum(rel * self._tangents_jax[None, :, :], axis=-1)
        lo_np = np.zeros((n_segs,), dtype=np.float64)
        hi_np = self._seg_lens_np.copy()
        lo_np[0] = -np.inf
        hi_np[-1] = np.inf
        lo_j = jnp.asarray(lo_np, dtype=jnp.float64)
        hi_j = jnp.asarray(hi_np, dtype=jnp.float64)
        tau = jnp.clip(raw_tau, lo_j[None, :], hi_j[None, :])

        p_seg = self._vertices_jax[:-1][None, :, :] + tau[:, :, None] * self._tangents_jax[None, :, :]
        diff = flat[:, None, :] - p_seg
        dist_sq = jnp.sum(diff * diff, axis=-1)
        k_best = jnp.argmin(dist_sq, axis=-1)
        rows = jnp.arange(flat.shape[0], dtype=jnp.int32)

        tau_best = tau[rows, k_best]
        len_best = self._seg_lens_jax[k_best]
        d_vec = diff[rows, k_best]
        dsq_best = dist_sq[rows, k_best]
        dist = jnp.where(dsq_best > 0.0, jnp.sqrt(jnp.where(dsq_best > 0.0, dsq_best, 1.0)), 0.0)

        at_left_kink = (k_best > 0) & (tau_best <= 1.0e-13 * len_best)
        at_right_kink = (k_best < n_segs - 1) & (tau_best >= (1.0 - 1.0e-13) * len_best)
        kink_v_idx = jnp.where(at_left_kink, k_best, k_best + 1)
        is_kink = at_left_kink | at_right_kink

        n_eff = jnp.where(
            is_kink[:, None],
            self._vertex_normals_jax[kink_v_idx],
            self._normals_jax[k_best],
        )
        t_eff = jnp.where(
            is_kink[:, None],
            self._vertex_tangents_jax[kink_v_idx],
            self._tangents_jax[k_best],
        )

        dot_n = jnp.sum(d_vec * n_eff, axis=-1)
        sgn = jnp.where(dot_n < 0.0, -1.0, 1.0)
        phi = jnp.where(is_kink, sgn * dist, dot_n)
        radial_grad = sgn[:, None] * d_vec / jnp.where(dist[:, None] > 1.0e-13, dist[:, None], 1.0)
        g_phi = jnp.where((is_kink & (dist > 1.0e-13))[:, None], radial_grad, n_eff)

        s_arc = self._arc_offsets_jax[k_best] + tau_best
        if self.is_open_start:
            psi = s_arc - self._total_length
            g_psi = t_eff
        else:
            psi = jnp.maximum(-s_arc, s_arc - self._total_length)
            use_start = (-s_arc) > (s_arc - self._total_length)
            g_psi = jnp.where(use_start[:, None], -t_eff, t_eff)
        return phi, psi, g_phi, g_psi

    def evaluate(self, x: np.ndarray | jax.Array) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.float64)
        lead = arr.shape[:-1]
        phi, _, _, _ = self._project_jax(arr.reshape(-1, 2))
        return phi.reshape(lead)

    def evaluate_host(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        lead = arr.shape[:-1]
        phi, _, _, _ = self._project_host(arr.reshape(-1, 2))
        return phi.reshape(lead)

    def gradient(self, x: np.ndarray | jax.Array) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.float64)
        orig_shape = arr.shape
        _, _, g_phi, _ = self._project_jax(arr.reshape(-1, 2))
        return g_phi.reshape(orig_shape)

    def evaluate_front(self, x: np.ndarray | jax.Array) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.float64)
        lead = arr.shape[:-1]
        _, psi, _, _ = self._project_jax(arr.reshape(-1, 2))
        return psi.reshape(lead)

    def evaluate_front_host(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        lead = arr.shape[:-1]
        _, psi, _, _ = self._project_host(arr.reshape(-1, 2))
        return psi.reshape(lead)

    def gradient_front(self, x: np.ndarray | jax.Array) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.float64)
        orig_shape = arr.shape
        _, _, _, g_psi = self._project_jax(arr.reshape(-1, 2))
        return g_psi.reshape(orig_shape)

    def polar_coordinates(
        self, x: np.ndarray | jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        phi = self.evaluate(x)
        psi = self.evaluate_front(x)
        r = jnp.sqrt(psi * psi + phi * phi)
        theta = jnp.arctan2(phi, psi)
        return r, theta

    def advance(
        self,
        delta_a: float,
        direction: Sequence[float] | np.ndarray | None = None,
        *,
        delta_a_start: float = 0.0,
        direction_start: Sequence[float] | np.ndarray | None = None,
    ) -> EvolvingCrack2D:
        """Return a new :class:`EvolvingCrack2D` advanced by ``delta_a`` (stationary if ``<= 0``)."""
        da = float(delta_a)
        da0 = float(delta_a_start)
        if da <= 0.0 and da0 <= 0.0:
            return self

        verts = self._vertices_np.copy()
        if da > 0.0:
            if direction is None:
                d_unit = self._tangents_np[-1]
            else:
                d_raw = np.asarray(direction, dtype=np.float64).ravel()
                if d_raw.shape != (2,):
                    raise ValueError(f"2D propagation direction must have shape (2,), got {d_raw.shape}.")
                dn = float(np.linalg.norm(d_raw))
                if dn <= 1.0e-14:
                    raise ValueError("Propagation direction vector must be non-zero.")
                d_unit = d_raw / dn
            v_next = verts[-1] + da * d_unit
            if 1.0 - float(np.dot(d_unit, self._tangents_np[-1])) <= 1.0e-10:
                verts[-1] = v_next
            else:
                verts = np.vstack([verts, v_next[None, :]])

        if da0 > 0.0:
            t_start_out = -self._tangents_np[0]
            if direction_start is None:
                d0_unit = t_start_out
            else:
                d0_raw = np.asarray(direction_start, dtype=np.float64).ravel()
                if d0_raw.shape != (2,):
                    raise ValueError(f"2D start direction must have shape (2,), got {d0_raw.shape}.")
                d0n = float(np.linalg.norm(d0_raw))
                if d0n <= 1.0e-14:
                    raise ValueError("Start propagation direction vector must be non-zero.")
                d0_unit = d0_raw / d0n
            v0_next = verts[0] + da0 * d0_unit
            if 1.0 - float(np.dot(d0_unit, t_start_out)) <= 1.0e-10:
                verts[0] = v0_next
            else:
                verts = np.vstack([v0_next[None, :], verts])

        return EvolvingCrack2D(verts, is_open_start=self.is_open_start)


class EvolvingCrack3D(CrackLevelSet):
    """Planar 3D evolving crack level set with ``'polyline'`` or ``'closed_polygon'`` 3D front."""

    is_curved: bool = False

    def __init__(
        self,
        origin: Sequence[float] | np.ndarray | jax.Array,
        normal: Sequence[float] | np.ndarray | jax.Array,
        front_vertices: Sequence[Sequence[float]] | np.ndarray | jax.Array,
        *,
        e1: Sequence[float] | np.ndarray | jax.Array | None = None,
        e2: Sequence[float] | np.ndarray | jax.Array | None = None,
        front_mode: Literal["polyline", "closed_polygon"] = "polyline",
    ) -> None:
        orig = np.asarray(origin, dtype=np.float64).ravel()
        nrm = np.asarray(normal, dtype=np.float64).ravel()
        if orig.shape != (3,) or nrm.shape != (3,):
            raise ValueError(
                f"EvolvingCrack3D requires 3D origin and normal, got {orig.shape} and {nrm.shape}."
            )
        n_len = float(np.linalg.norm(nrm))
        if n_len <= 1.0e-15:
            raise ValueError("EvolvingCrack3D normal must be non-zero.")
        n_hat = nrm / n_len

        if e1 is None:
            ref_ax = np.array([0.0, 1.0, 0.0]) if abs(float(n_hat[0])) > 0.9 else np.array([1.0, 0.0, 0.0])
            t1_proj = ref_ax - float(np.dot(ref_ax, n_hat)) * n_hat
            plane_e1 = t1_proj / float(np.linalg.norm(t1_proj))
        else:
            t1_raw = np.asarray(e1, dtype=np.float64).ravel()
            if t1_raw.shape != (3,):
                raise ValueError(f"e1 must have shape (3,), got {t1_raw.shape}.")
            t1_proj = t1_raw - float(np.dot(t1_raw, n_hat)) * n_hat
            t1_len = float(np.linalg.norm(t1_proj))
            if t1_len <= 1.0e-14:
                raise ValueError("EvolvingCrack3D e1 must not be parallel to normal.")
            plane_e1 = t1_proj / t1_len

        if e2 is None:
            plane_e2 = np.cross(n_hat, plane_e1)
            plane_e2 = plane_e2 / float(np.linalg.norm(plane_e2))
        else:
            t2_raw = np.asarray(e2, dtype=np.float64).ravel()
            if t2_raw.shape != (3,):
                raise ValueError(f"e2 must have shape (3,), got {t2_raw.shape}.")
            t2_proj = (
                t2_raw
                - float(np.dot(t2_raw, n_hat)) * n_hat
                - float(np.dot(t2_raw, plane_e1)) * plane_e1
            )
            t2_len = float(np.linalg.norm(t2_proj))
            if t2_len <= 1.0e-14:
                raise ValueError("EvolvingCrack3D e2 must be linearly independent of (normal, e1).")
            plane_e2 = t2_proj / t2_len

        if front_mode not in ("polyline", "closed_polygon"):
            raise ValueError(
                f"front_mode must be 'polyline' or 'closed_polygon', got {front_mode!r}."
            )

        fv = np.asarray(front_vertices, dtype=np.float64)
        if fv.ndim != 2 or fv.shape[1] not in (2, 3):
            raise ValueError(
                f"front_vertices must have shape (K, 2) or (K, 3), got {fv.shape}."
            )
        if fv.shape[1] == 3:
            rel3 = fv - orig[None, :]
            uv = np.column_stack([rel3 @ plane_e1, rel3 @ plane_e2])
        else:
            uv = fv.copy()

        if front_mode == "polyline":
            if uv.shape[0] < 2:
                raise ValueError("EvolvingCrack3D(front_mode='polyline') requires >= 2 stations.")
            if uv[0, 1] > uv[-1, 1]:
                uv = uv[::-1].copy()
            dv = np.diff(uv[:, 1])
            if np.any(dv <= 1.0e-14):
                raise ValueError(
                    "EvolvingCrack3D(front_mode='polyline') requires strictly monotonic span coordinates v."
                )
        else:
            if uv.shape[0] < 3:
                raise ValueError("EvolvingCrack3D(front_mode='closed_polygon') requires >= 3 vertices.")
            # Ensure counter-clockwise orientation in (u, v) plane
            x_u, y_v = uv[:, 0], uv[:, 1]
            area2 = float(np.sum(x_u * np.roll(y_v, -1) - np.roll(x_u, -1) * y_v))
            if abs(area2) <= 1.0e-20:
                raise ValueError("Closed polygon crack front must have non-zero area.")
            if area2 < 0.0:
                uv = uv[::-1].copy()

        super().__init__(point=orig, normal=n_hat, tangent=plane_e1)
        self.is_curved = False
        self.front_mode: Literal["polyline", "closed_polygon"] = front_mode
        self.origin_np = orig.copy()
        self.normal_np = n_hat.copy()
        self.plane_e1_np = plane_e1.copy()
        self.plane_e2_np = plane_e2.copy()
        self.front_uv_np = uv.copy()

        self._origin_jax = jnp.asarray(self.origin_np, dtype=jnp.float64)
        self._normal_jax = jnp.asarray(self.normal_np, dtype=jnp.float64)
        self._plane_e1_jax = jnp.asarray(self.plane_e1_np, dtype=jnp.float64)
        self._plane_e2_jax = jnp.asarray(self.plane_e2_np, dtype=jnp.float64)
        self._front_uv_jax = jnp.asarray(self.front_uv_np, dtype=jnp.float64)

        if front_mode == "polyline":
            du_dv = np.diff(uv[:, 0]) / np.diff(uv[:, 1])
            self._poly_slopes_np = du_dv
            self._poly_slopes_jax = jnp.asarray(du_dv, dtype=jnp.float64)
            self._vertex_outward_uv_np = np.column_stack(
                [np.ones((uv.shape[0],), dtype=np.float64), np.zeros((uv.shape[0],), dtype=np.float64)]
            )
        else:
            p_next = np.roll(uv, -1, axis=0)
            edges = p_next - uv
            e_len_sq = np.sum(edges * edges, axis=-1)
            if np.any(e_len_sq <= 1.0e-28):
                raise ValueError("Closed polygon front has zero-length edge.")
            e_len = np.sqrt(e_len_sq)
            # Outward edge normal for CCW polygon: (e_v, -e_u) / ||e||
            e_out = np.column_stack([edges[:, 1] / e_len, -edges[:, 0] / e_len])
            v_out_raw = np.roll(e_out, 1, axis=0) + e_out
            v_out_nrm = np.linalg.norm(v_out_raw, axis=-1, keepdims=True)
            v_out = np.where(v_out_nrm > 1.0e-14, v_out_raw / np.maximum(v_out_nrm, 1.0e-30), e_out)
            self._closed_edges_np = edges
            self._closed_elen_sq_np = e_len_sq
            self._closed_edge_out_np = e_out
            self._closed_edges_jax = jnp.asarray(edges, dtype=jnp.float64)
            self._closed_elen_sq_jax = jnp.asarray(e_len_sq, dtype=jnp.float64)
            self._closed_edge_out_jax = jnp.asarray(e_out, dtype=jnp.float64)
            self._vertex_outward_uv_np = v_out

    @classmethod
    def penny_shaped(
        cls,
        center: Sequence[float] | np.ndarray | jax.Array,
        normal: Sequence[float] | np.ndarray | jax.Array,
        radius: float,
        n_front_vertices: int = 24,
        *,
        e1: Sequence[float] | np.ndarray | jax.Array | None = None,
    ) -> EvolvingCrack3D:
        """Construct an embedded circular penny-shaped 3D crack."""
        r = float(radius)
        n_v = int(n_front_vertices)
        if r <= 0.0:
            raise ValueError(f"penny_shaped radius must be > 0, got {radius}.")
        if n_v < 6:
            raise ValueError(f"n_front_vertices must be >= 6, got {n_front_vertices}.")
        angles = np.linspace(0.0, 2.0 * math.pi, n_v, endpoint=False)
        uv = np.column_stack([r * np.cos(angles), r * np.sin(angles)])
        return cls(origin=center, normal=normal, front_vertices=uv, e1=e1, front_mode="closed_polygon")

    @classmethod
    def through_thickness(
        cls,
        origin: Sequence[float] | np.ndarray | jax.Array,
        normal: Sequence[float] | np.ndarray | jax.Array,
        e1: Sequence[float] | np.ndarray | jax.Array,
        *,
        depth: float,
        v_bounds: tuple[float, float] = (0.0, 1.0),
        n_stations: int = 5,
    ) -> EvolvingCrack3D:
        vs = np.linspace(float(v_bounds[0]), float(v_bounds[1]), max(2, int(n_stations)))
        uv = np.column_stack([np.full_like(vs, float(depth)), vs])
        return cls(origin=origin, normal=normal, front_vertices=uv, e1=e1, front_mode="polyline")

    @property
    def n_front_vertices(self) -> int:
        return int(self.front_uv_np.shape[0])

    @property
    def front_vertices_uv(self) -> np.ndarray:
        return self.front_uv_np.copy()

    @property
    def front_vertices_3d(self) -> np.ndarray:
        return (
            self.origin_np[None, :]
            + self.front_uv_np[:, 0:1] * self.plane_e1_np[None, :]
            + self.front_uv_np[:, 1:2] * self.plane_e2_np[None, :]
        )

    @property
    def front_outward_directions_3d(self) -> np.ndarray:
        return (
            self._vertex_outward_uv_np[:, 0:1] * self.plane_e1_np[None, :]
            + self._vertex_outward_uv_np[:, 1:2] * self.plane_e2_np[None, :]
        )

    def evaluate(self, x: np.ndarray | jax.Array) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.float64)
        return jnp.sum((arr - self._origin_jax) * self._normal_jax, axis=-1)

    def evaluate_host(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        return np.sum((arr - self.origin_np) * self.normal_np, axis=-1)

    def gradient(self, x: np.ndarray | jax.Array) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.float64)
        return jnp.broadcast_to(self._normal_jax, arr.shape)

    def _front_host(self, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rel = flat - self.origin_np[None, :]
        u = rel @ self.plane_e1_np
        v = rel @ self.plane_e2_np
        if self.front_mode == "polyline":
            v_pts = self.front_uv_np[:, 1]
            u_pts = self.front_uv_np[:, 0]
            u_front = np.interp(v, v_pts, u_pts)
            psi = u - u_front
            idx = np.clip(np.searchsorted(v_pts, v, side="right") - 1, 0, v_pts.shape[0] - 2)
            in_span = (v > v_pts[0]) & (v < v_pts[-1])
            slope = np.where(in_span, self._poly_slopes_np[idx], 0.0)
            g_psi = self.plane_e1_np[None, :] - slope[:, None] * self.plane_e2_np[None, :]
            return psi, g_psi

        q = np.column_stack([u, v])  # (N, 2)
        p = self.front_uv_np
        rel_q = q[:, None, :] - p[None, :, :]
        tau = np.clip(
            np.sum(rel_q * self._closed_edges_np[None, :, :], axis=-1)
            / self._closed_elen_sq_np[None, :],
            0.0,
            1.0,
        )
        c_pts = p[None, :, :] + tau[:, :, None] * self._closed_edges_np[None, :, :]
        diff = q[:, None, :] - c_pts
        dsq = np.sum(diff * diff, axis=-1)
        k_best = np.argmin(dsq, axis=-1)
        rows = np.arange(flat.shape[0])
        d_vec = diff[rows, k_best]
        dist = np.sqrt(np.maximum(dsq[rows, k_best], 0.0))

        pv = p[:, 1]
        pu = p[:, 0]
        pv_next = np.roll(pv, -1)
        pu_next = np.roll(pu, -1)
        cond = (pv[None, :] > v[:, None]) != (pv_next[None, :] > v[:, None])
        dv_edge = pv_next - pv
        safe_dv = np.where(np.abs(dv_edge) > 1.0e-30, dv_edge, 1.0)
        u_cross = pu[None, :] + (v[:, None] - pv[None, :]) * ((pu_next - pu) / safe_dv)[None, :]
        inside = (np.sum(cond & (u[:, None] < u_cross), axis=-1) % 2) == 1
        sgn = np.where(inside, -1.0, 1.0)
        psi = sgn * dist

        g_uv_rad = sgn[:, None] * d_vec / np.maximum(dist[:, None], 1.0e-30)
        g_uv = np.where((dist > 1.0e-13)[:, None], g_uv_rad, self._closed_edge_out_np[k_best])
        g_psi = g_uv[:, 0:1] * self.plane_e1_np[None, :] + g_uv[:, 1:2] * self.plane_e2_np[None, :]
        return psi, g_psi

    def _front_jax(self, flat: jax.Array) -> tuple[jax.Array, jax.Array]:
        rel = flat - self._origin_jax[None, :]
        u = jnp.sum(rel * self._plane_e1_jax[None, :], axis=-1)
        v = jnp.sum(rel * self._plane_e2_jax[None, :], axis=-1)
        if self.front_mode == "polyline":
            v_pts = self._front_uv_jax[:, 1]
            u_pts = self._front_uv_jax[:, 0]
            u_front = jnp.interp(v, v_pts, u_pts)
            psi = u - u_front
            idx = jnp.clip(
                jnp.searchsorted(v_pts, v, side="right") - 1, 0, int(self.front_uv_np.shape[0]) - 2
            )
            in_span = (v > v_pts[0]) & (v < v_pts[-1])
            slope = jnp.where(in_span, self._poly_slopes_jax[idx], 0.0)
            g_psi = self._plane_e1_jax[None, :] - slope[:, None] * self._plane_e2_jax[None, :]
            return psi, g_psi

        q = jnp.stack([u, v], axis=-1)
        p = self._front_uv_jax
        rel_q = q[:, None, :] - p[None, :, :]
        tau = jnp.clip(
            jnp.sum(rel_q * self._closed_edges_jax[None, :, :], axis=-1)
            / self._closed_elen_sq_jax[None, :],
            0.0,
            1.0,
        )
        c_pts = p[None, :, :] + tau[:, :, None] * self._closed_edges_jax[None, :, :]
        diff = q[:, None, :] - c_pts
        dsq = jnp.sum(diff * diff, axis=-1)
        k_best = jnp.argmin(dsq, axis=-1)
        rows = jnp.arange(flat.shape[0], dtype=jnp.int32)
        d_vec = diff[rows, k_best]
        dsq_best = dsq[rows, k_best]
        dist = jnp.where(dsq_best > 0.0, jnp.sqrt(jnp.where(dsq_best > 0.0, dsq_best, 1.0)), 0.0)

        pv = p[:, 1]
        pu = p[:, 0]
        pv_next = jnp.roll(pv, -1)
        pu_next = jnp.roll(pu, -1)
        cond = (pv[None, :] > v[:, None]) != (pv_next[None, :] > v[:, None])
        dv_edge = pv_next - pv
        safe_dv = jnp.where(jnp.abs(dv_edge) > 1.0e-30, dv_edge, 1.0)
        u_cross = pu[None, :] + (v[:, None] - pv[None, :]) * ((pu_next - pu) / safe_dv)[None, :]
        inside = (jnp.sum(cond & (u[:, None] < u_cross), axis=-1) % 2) == 1
        sgn = jnp.where(inside, -1.0, 1.0)
        psi = sgn * dist

        g_uv_rad = sgn[:, None] * d_vec / jnp.where(dist[:, None] > 1.0e-13, dist[:, None], 1.0)
        g_uv = jnp.where((dist > 1.0e-13)[:, None], g_uv_rad, self._closed_edge_out_jax[k_best])
        g_psi = g_uv[:, 0:1] * self._plane_e1_jax[None, :] + g_uv[:, 1:2] * self._plane_e2_jax[None, :]
        return psi, g_psi

    def evaluate_front(self, x: np.ndarray | jax.Array) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.float64)
        lead = arr.shape[:-1]
        psi, _ = self._front_jax(arr.reshape(-1, 3))
        return psi.reshape(lead)

    def evaluate_front_host(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        lead = arr.shape[:-1]
        psi, _ = self._front_host(arr.reshape(-1, 3))
        return psi.reshape(lead)

    def gradient_front(self, x: np.ndarray | jax.Array) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.float64)
        orig_shape = arr.shape
        _, g_psi = self._front_jax(arr.reshape(-1, 3))
        return g_psi.reshape(orig_shape)

    def polar_coordinates(
        self, x: np.ndarray | jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        phi = self.evaluate(x)
        psi = self.evaluate_front(x)
        r = jnp.sqrt(psi * psi + phi * phi)
        theta = jnp.arctan2(phi, psi)
        return r, theta

    def advance(
        self,
        delta_a: float | Sequence[float] | np.ndarray,
    ) -> EvolvingCrack3D:
        """Advance each 3D front station outward by ``delta_a`` (stationary if ``max <= 0``)."""
        k_stations = self.front_uv_np.shape[0]
        da_arr = np.asarray(delta_a, dtype=np.float64)
        if da_arr.ndim == 0:
            da_vec = np.full((k_stations,), float(da_arr), dtype=np.float64)
        else:
            da_vec = da_arr.ravel()
            if da_vec.shape != (k_stations,):
                raise ValueError(
                    f"3D front advance expects scalar or length-{k_stations} sequence, got {da_arr.shape}."
                )
        if float(np.max(da_vec)) <= 0.0:
            return self
        da_pos = np.maximum(da_vec, 0.0)
        uv_new = self.front_uv_np + da_pos[:, None] * self._vertex_outward_uv_np
        return EvolvingCrack3D(
            origin=self.origin_np,
            normal=self.normal_np,
            front_vertices=uv_new,
            e1=self.plane_e1_np,
            e2=self.plane_e2_np,
            front_mode=self.front_mode,
        )


# ---------------------------------------------------------------------------
# 2. Moës–Belytschko Cohesive Crack-Front Enrichment
# ---------------------------------------------------------------------------


class CohesiveHeavisideEnrichment(HeavisideEnrichment):
    """Shifted Heaviside enrichment with Moës–Belytschko cohesive crack-front closure.

    Selects nodes $I$ belonging to ``CUT`` or ``TIP`` elements whose front coordinate
    satisfies $\\psi(\\mathbf{x}_I) < -\\text{snap\\_tol} \\cdot h_I$, leaving nodes on or ahead
    of the crack front unenriched so $[\\![\\mathbf{u}]\\!] \\to \\mathbf{0}$ smoothly at $\\psi = 0$.
    """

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
        node_parts: list[np.ndarray] = []
        for b_idx, blk in enumerate(mesh.cell_blocks):
            s_off = mesh.block_offsets[b_idx]
            e_off = mesh.block_offsets[b_idx + 1]
            st_b = cls_res.cell_status[s_off:e_off]
            cut_or_tip = np.flatnonzero((st_b == CUT) | (st_b == TIP))
            if cut_or_tip.size > 0:
                node_parts.append(blk.cells[cut_or_tip].ravel())

        if not node_parts:
            return np.empty((0,), dtype=np.int32)
        cands = np.unique(np.concatenate(node_parts)).astype(np.int32)

        if isinstance(self._level_set, CrackLevelSet):
            verts = np.asarray(mesh.vertices, dtype=np.float64)
            psi_cands = self._level_set.evaluate_front_host(verts[cands]).ravel()
            h_cands = cls_res.vertex_h[cands]
            cands = cands[psi_cands < -float(self.snap_tol) * h_cands]

        if excluded_nodes is not None and excluded_nodes.size > 0 and cands.size > 0:
            cands = np.setdiff1d(
                cands, np.asarray(excluded_nodes, dtype=np.int32), assume_unique=True
            )
        return cands.astype(np.int32)


# ---------------------------------------------------------------------------
# 3. Embedded XFEM Cohesive Contributions & Interface State Projection
# ---------------------------------------------------------------------------


def _build_local_interface_frame(normals: jax.Array) -> jax.Array:
    """Construct orthonormal crack frame ``R in SO(D)`` of shape ``(E_c, Q_if, D, D)``."""
    dim = int(normals.shape[-1])
    if dim == 1:
        sgn = jnp.where(normals[..., 0] < 0.0, -1.0, 1.0)
        return sgn[..., None, None]

    n_sq = jnp.sum(normals * normals, axis=-1, keepdims=True)
    fallback_n = jnp.zeros_like(normals).at[..., 0].set(1.0)
    n_unit = jnp.where(
        n_sq > 1.0e-30,
        normals / jnp.sqrt(jnp.where(n_sq > 1.0e-30, n_sq, 1.0)),
        fallback_n,
    )

    if dim == 2:
        t_vec = jnp.stack([-n_unit[..., 1], n_unit[..., 0]], axis=-1)
        return jnp.stack([n_unit, t_vec], axis=-2)

    if dim == 3:
        use_y = jnp.abs(n_unit[..., 0:1]) > 0.9
        a_ref = jnp.where(
            use_y,
            jnp.array([0.0, 1.0, 0.0], dtype=jnp.float64),
            jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64),
        )
        t1_raw = a_ref - jnp.sum(a_ref * n_unit, axis=-1, keepdims=True) * n_unit
        t1_nrm = jnp.sqrt(jnp.maximum(jnp.sum(t1_raw * t1_raw, axis=-1, keepdims=True), 1.0e-30))
        t1 = t1_raw / t1_nrm
        t2 = jnp.cross(n_unit, t1)
        return jnp.stack([n_unit, t1, t2], axis=-2)

    raise ValueError(f"Unsupported spatial dimension D={dim}.")


class _SingleBatchXFEMCohesiveContribution(ElementContribution):
    """Single-batch embedded XFEM cohesive contribution on one ``XFEMBatch``."""

    is_linear: bool = False
    is_symmetric: bool = False

    def __init__(
        self,
        space: XFEMSpace,
        batch: XFEMBatch,
        law: TractionSeparationLaw,
        *,
        crack_level_set: LevelSetGeometry | None = None,
        parent: XFEMCohesiveContribution | None = None,
        _precomputed: dict[str, Any] | None = None,
    ) -> None:
        self.space = space
        self.batch = batch
        self.law = law
        self.crack_level_set = crack_level_set
        self._parent_xfem_cohesive = parent
        self.is_linear = False
        self.is_symmetric = False
        self.is_stateful = bool(law.is_stateful)

        if _precomputed is not None:
            self._elem_dofs_np = _precomputed["elem_dofs_np"]
            self._elem_dofs_jax = _precomputed["elem_dofs_jax"]
            self._dphi_jump = _precomputed["dphi_jump"]
            self._R_loc = _precomputed["R_loc"]
            self._dsW = _precomputed["dsW"]
            self._valid_mask = _precomputed["valid_mask"]
            self._x_if = _precomputed["x_if"]
            self._global_cell_indices = _precomputed["global_cell_indices"]
            self._u_comp = int(_precomputed["u_comp"])
            self._n_elements = int(self._elem_dofs_np.shape[0])
            self._n_edofs = int(self._elem_dofs_np.shape[1]) if self._elem_dofs_np.ndim == 2 else 0
            self._n_loc = self._n_edofs // max(self._u_comp, 1)
            self._n_quad = int(self._dsW.shape[1]) if self._dsW.ndim == 2 else 1
            return

        assert batch.is_cut and batch.cut_quadrature is not None
        self._elem_dofs_np = np.asarray(batch.elem_dofs_np, dtype=np.int32)
        self._global_cell_indices = np.asarray(batch.global_cell_indices, dtype=np.int32)
        self._u_comp = int(space.n_components)
        self._n_elements = int(batch.n_elements)
        self._n_loc = int(batch.n_assembled_local_shape_functions)
        self._n_edofs = self._n_loc * self._u_comp

        with jax.ensure_compile_time_eval():
            self._elem_dofs_jax = batch.elem_dofs
            phi_neg, _ = space.evaluate_batch_interface_basis(batch, "neg")
            phi_pos, _ = space.evaluate_batch_interface_basis(batch, "pos")
            self._dphi_jump = phi_pos - phi_neg
            ifq = batch.cut_quadrature.interface
            self._R_loc = _build_local_interface_frame(ifq.normals)
            self._dsW = ifq.dsW
            self._valid_mask = ifq.valid_mask & (ifq.dsW > 0.0)
            self._x_if = ifq.x_q
            self._n_quad = int(ifq.dsW.shape[1])

    def slice_elements(
        self,
        idx_np: np.ndarray,
        elem_dofs_np: np.ndarray | None = None,
    ) -> _SingleBatchXFEMCohesiveContribution:
        """Return a sliced single-batch contribution over local element rows ``idx_np``."""
        idx_arr = np.asarray(idx_np, dtype=np.int32).ravel()
        edofs_np = (
            self._elem_dofs_np[idx_arr]
            if elem_dofs_np is None
            else np.asarray(elem_dofs_np, dtype=np.int32)
        )
        with jax.ensure_compile_time_eval():
            ij = jnp.asarray(idx_arr, dtype=jnp.int32)
            pre = {
                "elem_dofs_np": edofs_np,
                "elem_dofs_jax": jnp.asarray(edofs_np, dtype=jnp.int32),
                "dphi_jump": self._dphi_jump[ij],
                "R_loc": self._R_loc[ij],
                "dsW": self._dsW[ij],
                "valid_mask": self._valid_mask[ij],
                "x_if": self._x_if[ij],
                "global_cell_indices": self._global_cell_indices[idx_arr],
                "u_comp": self._u_comp,
            }
        return _SingleBatchXFEMCohesiveContribution(
            self.space,
            self.batch,
            self.law,
            crack_level_set=self.crack_level_set,
            parent=self._parent_xfem_cohesive,
            _precomputed=pre,
        )

    def rebind_xfem_space(
        self,
        xfem_space: XFEMSpace,
        *,
        crack_level_set: LevelSetGeometry | None = None,
    ) -> XFEMCohesiveContribution:
        if self._parent_xfem_cohesive is not None:
            return self._parent_xfem_cohesive.rebind_xfem_space(
                xfem_space, crack_level_set=crack_level_set
            )
        eff_ls = crack_level_set
        if eff_ls is None:
            eff_ls = xfem_space.level_sets[0] if len(xfem_space.level_sets) == 1 else self.crack_level_set
        return XFEMCohesiveContribution(xfem_space, self.law, crack_level_set=eff_ls)

    @property
    def elem_dofs_np(self) -> np.ndarray:
        return self._elem_dofs_np

    @property
    def elem_dofs(self) -> jax.Array:
        return self._elem_dofs_jax

    @property
    def global_cell_indices(self) -> np.ndarray:
        return self._global_cell_indices

    def default_params(self) -> Any:
        return self.law.default_params()

    def init_state(self) -> Any:
        if not self.is_stateful:
            return None
        return self.law.init_state(self._n_elements, self._n_quad)

    def _mask_state_to_baseline(self, st_raw: Any) -> Any:
        if not self.is_stateful or st_raw is None:
            return None
        st_zero = self.init_state()
        vm = self._valid_mask

        def _mask_leaf(s_new: Any, s_0: Any) -> Any:
            if s_new is None or s_0 is None:
                return s_new
            bmask = vm.reshape(vm.shape + (1,) * (s_new.ndim - 2))
            return jnp.where(bmask, s_new, s_0)

        return jax.tree_util.tree_map(_mask_leaf, st_raw, st_zero, is_leaf=lambda x: x is None)

    def _evaluate_elements(
        self,
        u_e: jax.Array,
        params: Any,
        state: Any,
    ) -> tuple[jax.Array, Any, jax.Array]:
        jump_u = jnp.einsum("eqa,ead->eqd", self._dphi_jump, u_e)
        delta_raw = jnp.einsum("eqij,eqj->eqi", self._R_loc, jump_u)
        vm = self._valid_mask
        delta_masked = jnp.where(vm[:, :, None], delta_raw, 0.0)

        p_eff = self.law.default_params() if params is None else params
        st_in = (self.init_state() if state is None else state) if self.is_stateful else None
        t_loc_raw, st_raw = self.law.evaluate(delta_masked, st_in, p_eff)

        t_loc = jnp.where(vm[:, :, None], t_loc_raw, 0.0)
        st_new = self._mask_state_to_baseline(st_raw)
        t_glob = jnp.einsum("eqji,eqj->eqi", self._R_loc, t_loc)
        r_e = jnp.einsum("eqa,eqi,eq->eai", self._dphi_jump, t_glob, self._dsW)
        return r_e, st_new, delta_masked

    def assemble_residual(
        self,
        u_flat: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_dofs: int,
    ) -> jax.Array:
        if self._n_elements == 0:
            z = jnp.asarray(0.0, dtype=jnp.float64) * jnp.sum(jnp.asarray(u_flat, dtype=jnp.float64))
            return jnp.zeros((n_dofs,), dtype=jnp.float64) + z
        u_e = jnp.asarray(u_flat, dtype=jnp.float64)[self._elem_dofs_jax].reshape(
            self._n_elements, self._n_loc, self._u_comp
        )
        r_e, _, _ = self._evaluate_elements(u_e, params, state)
        return (
            jnp.zeros((n_dofs,), dtype=r_e.dtype)
            .at[self._elem_dofs_jax]
            .add(r_e.reshape(self._n_elements, self._n_edofs))
        )

    def assemble_element_stiffness(
        self,
        u_flat: jax.Array | None,
        params: Any,
        state: Any = None,
    ) -> jax.Array:
        if self._n_elements == 0:
            z = (
                jnp.asarray(0.0, dtype=jnp.float64)
                if u_flat is None
                else jnp.asarray(0.0, dtype=jnp.float64) * jnp.sum(jnp.asarray(u_flat, dtype=jnp.float64))
            )
            return jnp.zeros((0, self._n_edofs, self._n_edofs), dtype=jnp.float64) + z

        u_e = (
            jnp.zeros((self._n_elements, self._n_loc, self._u_comp), dtype=jnp.float64)
            if u_flat is None
            else jnp.asarray(u_flat, dtype=jnp.float64)[self._elem_dofs_jax].reshape(
                self._n_elements, self._n_loc, self._u_comp
            )
        )
        jump_u = jnp.einsum("eqa,ead->eqd", self._dphi_jump, u_e)
        delta_raw = jnp.einsum("eqij,eqj->eqi", self._R_loc, jump_u)
        vm = self._valid_mask
        delta_masked = jnp.where(vm[:, :, None], delta_raw, 0.0)

        p_eff = self.law.default_params() if params is None else params
        st_in = (self.init_state() if state is None else state) if self.is_stateful else None
        D_loc_raw = self.law.tangent(delta_masked, st_in, p_eff)
        D_loc = jnp.where(vm[:, :, None, None], D_loc_raw, 0.0)
        D_glob = jnp.einsum("eqji,eqjm,eqmk->eqik", self._R_loc, D_loc, self._R_loc)
        K_5d = jnp.einsum(
            "eqa,eqik,eqb,eq->eaibk",
            self._dphi_jump,
            D_glob,
            self._dphi_jump,
            self._dsW,
        )
        return K_5d.reshape(self._n_elements, self._n_edofs, self._n_edofs)

    def update_state(
        self,
        u_flat: jax.Array,
        state_old: Any,
        params: Any,
    ) -> Any:
        if not self.is_stateful:
            return None
        if self._n_elements == 0:
            return self.init_state() if state_old is None else state_old
        u_e = jnp.asarray(u_flat, dtype=jnp.float64)[self._elem_dofs_jax].reshape(
            self._n_elements, self._n_loc, self._u_comp
        )
        _, st_new, _ = self._evaluate_elements(u_e, params, state_old)
        z_u = jnp.asarray(0.0, dtype=u_e.dtype) * jnp.sum(u_e)
        return jax.tree_util.tree_map(
            lambda leaf: (leaf + z_u)
            if (leaf is not None and hasattr(leaf, "size") and leaf.size > 0)
            else leaf,
            st_new,
            is_leaf=lambda x: x is None,
        )


class XFEMCohesiveContribution(ElementContribution):
    """Multi-batch stateful embedded cohesive traction-separation contribution on :class:`XFEMSpace`."""

    is_linear: bool = False
    is_symmetric: bool = False

    def __init__(
        self,
        space: XFEMSpace,
        law: TractionSeparationLaw,
        *,
        crack_level_set: LevelSetGeometry | None = None,
    ) -> None:
        if not isinstance(space, XFEMSpace):
            raise TypeError(f"XFEMCohesiveContribution requires an XFEMSpace, got {type(space).__name__}.")
        if not isinstance(law, TractionSeparationLaw):
            raise TypeError(
                f"XFEMCohesiveContribution requires a TractionSeparationLaw, got {type(law).__name__}."
            )
        if space.n_components != space.dim:
            raise ValueError(
                f"XFEMCohesiveContribution requires vector displacement n_components == dim "
                f"({space.dim}), got {space.n_components}."
            )
        if law.dim != space.dim:
            raise ValueError(
                f"TractionSeparationLaw.dim ({law.dim}) must match space.dim ({space.dim})."
            )

        self.space = space
        self.law = law
        if crack_level_set is None and len(space.level_sets) == 1:
            self.crack_level_set: LevelSetGeometry | None = space.level_sets[0]
        else:
            self.crack_level_set = crack_level_set

        self._sub_contribs: tuple[_SingleBatchXFEMCohesiveContribution, ...] = tuple(
            _SingleBatchXFEMCohesiveContribution(
                space,
                b,
                law,
                crack_level_set=self.crack_level_set,
                parent=self,
            )
            for b in space.cut_batches
            if b.n_elements > 0
        )
        self.is_linear = False
        self.is_symmetric = False
        self.is_stateful = bool(law.is_stateful)

    def to_batch_contributions(self) -> tuple[_SingleBatchXFEMCohesiveContribution, ...]:
        return self._sub_contribs

    @property
    def n_active_quadrature_points(self) -> int:
        return sum(int(np.count_nonzero(np.asarray(sc._valid_mask))) for sc in self._sub_contribs)

    @property
    def elem_dofs_np(self) -> np.ndarray:
        if len(self._sub_contribs) == 0:
            return np.empty((0, 0), dtype=np.int32)
        if len(self._sub_contribs) == 1:
            return self._sub_contribs[0].elem_dofs_np
        raise ValueError(
            f"XFEMCohesiveContribution spans {len(self._sub_contribs)} cut batches; "
            "pass it to XFEMProblem or expand via .to_batch_contributions()."
        )

    def default_params(self) -> Any:
        return self.law.default_params()

    def init_state(self) -> tuple[Any, ...]:
        return tuple(sc.init_state() for sc in self._sub_contribs)

    def _unpack_sub_states(self, state: Any) -> tuple[Any, ...]:
        k = len(self._sub_contribs)
        if k == 0:
            return ()
        if state is None:
            return self.init_state()
        if isinstance(state, (tuple, list)) and len(state) == k:
            return tuple(state)
        if k == 1:
            return (state,)
        raise ValueError(f"Expected {k}-tuple cohesive state, got {type(state).__name__}.")

    def rebind_xfem_space(
        self,
        xfem_space: XFEMSpace,
        *,
        crack_level_set: LevelSetGeometry | None = None,
    ) -> XFEMCohesiveContribution:
        eff_ls = crack_level_set
        if eff_ls is None:
            eff_ls = xfem_space.level_sets[0] if len(xfem_space.level_sets) == 1 else self.crack_level_set
        return XFEMCohesiveContribution(xfem_space, self.law, crack_level_set=eff_ls)

    def project_state_from(
        self,
        old_contrib: Any,
        old_state: Any,
        *,
        delta: Any = None,
        params: Any = None,
        bound_preserving: bool = True,
    ) -> tuple[Any, ...]:
        return transfer_xfem_cohesive_state(
            old_state,
            old_contrib,
            self,
            delta=delta,
            params=params,
            bound_preserving=bound_preserving,
        )

    def assemble_residual(
        self,
        u_flat: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_dofs: int,
    ) -> jax.Array:
        out = jnp.zeros((n_dofs,), dtype=jnp.float64)
        for sc, st_i in zip(self._sub_contribs, self._unpack_sub_states(state)):
            out = out + sc.assemble_residual(u_flat, params, st_i, n_dofs=n_dofs)
        return out

    def assemble_element_stiffness(
        self,
        u_flat: jax.Array | None,
        params: Any,
        state: Any = None,
    ) -> jax.Array:
        if len(self._sub_contribs) == 0:
            return jnp.zeros((0, 0, 0), dtype=jnp.float64)
        if len(self._sub_contribs) == 1:
            st_tup = self._unpack_sub_states(state)
            return self._sub_contribs[0].assemble_element_stiffness(u_flat, params, st_tup[0])
        raise ValueError(
            "Use XFEMProblem or .to_batch_contributions() for multi-batch cohesive stiffness."
        )

    def update_state(
        self,
        u_flat: jax.Array,
        state_old: Any,
        params: Any,
    ) -> tuple[Any, ...]:
        if not self.is_stateful:
            return tuple(None for _ in self._sub_contribs)
        return tuple(
            sc.update_state(u_flat, st_i, params)
            for sc, st_i in zip(self._sub_contribs, self._unpack_sub_states(state_old))
        )


@dataclass(frozen=True)
class CohesiveCellStatePacket:
    """Compact MPI-serializable active cohesive quadrature history packet for one cell."""

    global_cell_id: int
    x_q: np.ndarray
    dsW: np.ndarray
    flat_state: np.ndarray


def _effective_cell_spacings_for_mesh(mesh: Mesh) -> np.ndarray:
    """Compute effective cell width $h_e$ for every global cell in ``mesh``."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    n_tot = mesh.n_cells
    h_cells = np.empty((n_tot,), dtype=np.float64)
    for b_idx, blk in enumerate(mesh.cell_blocks):
        s_off = mesh.block_offsets[b_idx]
        e_off = mesh.block_offsets[b_idx + 1]
        if blk.n_cells == 0:
            continue
        n_c = blk.cell_type.n_vertices
        cc = verts[blk.cells[:, :n_c]]
        if blk.cell_type == CellType.INTERVAL:
            h_b = np.linalg.norm(cc[:, 1] - cc[:, 0], axis=-1)
        elif blk.cell_type == CellType.TRIANGLE:
            e1 = cc[:, 1] - cc[:, 0]
            e2 = cc[:, 2] - cc[:, 0]
            if cc.shape[-1] == 2:
                area2 = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
            else:
                area2 = np.linalg.norm(np.cross(e1, e2), axis=-1)
            h_b = np.sqrt(np.maximum(area2, 1.0e-30))
        elif blk.cell_type == CellType.QUAD:
            e1 = cc[:, 1] - cc[:, 0]
            e2 = cc[:, 3] - cc[:, 0]
            f1 = cc[:, 2] - cc[:, 1]
            f2 = cc[:, 2] - cc[:, 3]
            if cc.shape[-1] == 2:
                area = 0.5 * (
                    np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
                    + np.abs(f1[:, 0] * f2[:, 1] - f1[:, 1] * f2[:, 0])
                )
            else:
                area = 0.5 * (
                    np.linalg.norm(np.cross(e1, e2), axis=-1)
                    + np.linalg.norm(np.cross(f1, f2), axis=-1)
                )
            h_b = np.sqrt(np.maximum(area, 1.0e-30))
        elif blk.cell_type == CellType.TETRAHEDRON:
            mat = np.stack([cc[:, 1] - cc[:, 0], cc[:, 2] - cc[:, 0], cc[:, 3] - cc[:, 0]], axis=-2)
            vol6 = np.abs(np.linalg.det(mat))
            h_b = np.cbrt(np.maximum(vol6, 1.0e-30))
        else:
            spans = np.max(cc, axis=1) - np.min(cc, axis=1)
            h_b = np.cbrt(np.maximum(np.prod(spans, axis=-1), 1.0e-30))
        h_cells[s_off:e_off] = h_b
    return h_cells


def _flatten_cohesive_batch_state_np(
    st_batch: Any,
    n_elem: int,
    n_quad: int,
    treedef: Any,
    var_shapes: Sequence[tuple[int, ...]],
) -> np.ndarray:
    leaves = jax.tree_util.tree_leaves(st_batch, is_leaf=lambda x: x is None)
    del treedef
    parts: list[np.ndarray] = []
    for leaf, vshape in zip(leaves, var_shapes):
        comp_sz = max(1, int(math.prod(vshape))) if vshape else 1
        arr = np.asarray(leaf, dtype=np.float64).reshape(n_elem, n_quad, comp_sz)
        parts.append(arr)
    if not parts:
        return np.zeros((n_elem, n_quad, 0), dtype=np.float64)
    return np.concatenate(parts, axis=-1)


def _unflatten_cohesive_batch_state_jax(
    flat_np: np.ndarray,
    treedef: Any,
    var_shapes: Sequence[tuple[int, ...]],
) -> Any:
    n_elem, n_quad, _ = flat_np.shape
    leaves_out: list[jax.Array] = []
    col = 0
    for vshape in var_shapes:
        comp_sz = max(1, int(math.prod(vshape))) if vshape else 1
        sl = flat_np[:, :, col : col + comp_sz].reshape((n_elem, n_quad, *vshape))
        leaves_out.append(jnp.asarray(sl, dtype=jnp.float64))
        col += comp_sz
    return jax.tree_util.tree_unflatten(treedef, leaves_out)


def _reconstruct_interface_patch_state_np(
    x_src: np.ndarray,
    w_src: np.ndarray,
    s_src: np.ndarray,
    x_dst: np.ndarray,
    h_cell: float,
    *,
    bound_preserving: bool = True,
) -> np.ndarray:
    """Weighted $L^2(\\Gamma_e)$ polynomial reconstruction + Barth–Jespersen convex bound limiter."""
    q_src, m_comp = s_src.shape
    q_dst = x_dst.shape[0]
    if q_dst == 0 or m_comp == 0:
        return np.zeros((q_dst, m_comp), dtype=np.float64)

    w_pos = np.maximum(w_src, 0.0)
    w_tot = float(np.sum(w_pos))
    if w_tot <= 0.0:
        w_pos = np.ones((q_src,), dtype=np.float64)
        w_tot = float(q_src)

    s_mean = (w_pos[:, None] * s_src).sum(axis=0) / w_tot  # (M,)
    s_min = np.min(s_src, axis=0)
    s_max = np.max(s_src, axis=0)

    if q_src == 1 or np.max(s_max - s_min) <= 1.0e-15 * (np.max(np.abs(s_mean)) + 1.0):
        return np.broadcast_to(s_mean[None, :], (q_dst, m_comp)).copy()

    h_scale = max(float(h_cell), 1.0e-30)
    x_bar = (w_pos[:, None] * x_src).sum(axis=0) / w_tot
    dx_src = (x_src - x_bar[None, :]) / h_scale
    _, sv_x, vt_x = np.linalg.svd(dx_src, full_matrices=False)
    max_if_dim = max(0, x_src.shape[1] - 1)
    r_dim = int(np.sum(sv_x > 1.0e-8 * max(float(sv_x[0]) if sv_x.size > 0 else 0.0, 1.0e-30)))
    r_dim = min(r_dim, max_if_dim)

    s_poly: np.ndarray | None = None
    if r_dim >= 1 and q_src >= 1 + r_dim:
        basis_axes = vt_x[:r_dim]  # (r_dim, D)
        eta_src = dx_src @ basis_axes.T
        phi_src = np.column_stack([np.ones((q_src,), dtype=np.float64), eta_src])
        sqrt_w = np.sqrt(w_pos / w_tot)
        A_w = sqrt_w[:, None] * phi_src
        _, sv_a, _ = np.linalg.svd(A_w, full_matrices=False)
        if sv_a.size == 1 + r_dim and float(sv_a[-1]) >= 1.0e-5 * max(float(sv_a[0]), 1.0e-30):
            coeffs = np.linalg.pinv(A_w, rcond=1.0e-12) @ (sqrt_w[:, None] * s_src)
            eta_dst = ((x_dst - x_bar[None, :]) / h_scale) @ basis_axes.T
            phi_dst = np.column_stack([np.ones((q_dst,), dtype=np.float64), eta_dst])
            s_poly = phi_dst @ coeffs

    if s_poly is None:
        return np.broadcast_to(s_mean[None, :], (q_dst, m_comp)).copy()

    if not bound_preserving:
        return s_poly

    dev = s_poly - s_mean[None, :]  # (Q_dst, M)
    tol_hi = 1.0e-15 * (np.abs(s_max) + 1.0)[None, :]
    tol_lo = 1.0e-15 * (np.abs(s_min) + 1.0)[None, :]
    safe_dev = np.where(np.abs(dev) > 1.0e-30, dev, 1.0)
    theta_q = np.where(
        dev > tol_hi,
        np.minimum(1.0, np.maximum(0.0, s_max[None, :] - s_mean[None, :]) / safe_dev),
        np.where(
            dev < -tol_lo,
            np.minimum(1.0, np.minimum(0.0, s_min[None, :] - s_mean[None, :]) / safe_dev),
            1.0,
        ),
    )
    theta_m = np.min(theta_q, axis=0)  # (M,)
    return np.clip(s_mean[None, :] + theta_m[None, :] * dev, s_min[None, :], s_max[None, :])


def extract_cohesive_cell_packets(
    sub_contribs: Sequence[_SingleBatchXFEMCohesiveContribution],
    sub_states: Sequence[Any],
    law: TractionSeparationLaw,
    *,
    local_to_global_cells: np.ndarray | None = None,
    owned_global_cells: set[int] | None = None,
) -> dict[int, CohesiveCellStatePacket]:
    """Extract active cohesive quadrature history packets keyed by ``global_cell_id``."""
    if not law.is_stateful or not sub_contribs:
        return {}

    proto = law.init_state(0, 1)
    proto_leaves, treedef = jax.tree_util.tree_flatten(proto, is_leaf=lambda x: x is None)
    var_shapes = [tuple(int(s) for s in lf.shape[2:]) for lf in proto_leaves]

    packets: dict[int, CohesiveCellStatePacket] = {}
    for sc, st_b in zip(sub_contribs, sub_states):
        if sc._n_elements == 0 or st_b is None:
            continue
        flat_b = _flatten_cohesive_batch_state_np(
            st_b, sc._n_elements, sc._n_quad, treedef, var_shapes
        )
        vm_np = np.asarray(sc._valid_mask, dtype=bool)
        x_np = np.asarray(sc._x_if, dtype=np.float64)
        w_np = np.asarray(sc._dsW, dtype=np.float64)
        g_ids = sc.global_cell_indices
        for e in range(sc._n_elements):
            loc_c = int(g_ids[e])
            g_cell = int(local_to_global_cells[loc_c]) if local_to_global_cells is not None else loc_c
            if owned_global_cells is not None and g_cell not in owned_global_cells:
                continue
            act = vm_np[e] & (w_np[e] > 0.0)
            if not np.any(act):
                continue
            packets[g_cell] = CohesiveCellStatePacket(
                global_cell_id=g_cell,
                x_q=x_np[e, act].copy(),
                dsW=w_np[e, act].copy(),
                flat_state=flat_b[e, act].copy(),
            )
    return packets


def _resolve_source_packets_for_target_cell(
    g_new: int,
    packets: Mapping[int, CohesiveCellStatePacket],
    delta: Any,
    target_to_sources_cache: dict[int, tuple[int, ...]] | None,
) -> list[CohesiveCellStatePacket]:
    if delta is None or target_to_sources_cache is None:
        pkt = packets.get(g_new)
        return [pkt] if pkt is not None else []
    src_ids = target_to_sources_cache.get(g_new, ())
    return [packets[sid] for sid in src_ids if sid in packets]


def _build_delta_target_to_sources_map(delta: Any) -> dict[int, tuple[int, ...]] | None:
    if delta is None:
        return None
    mapping: dict[int, tuple[int, ...]] = {}
    for g_old, g_new in getattr(delta, "unchanged_map", ()):
        mapping[int(g_new)] = (int(g_old),)
    for g_old, g_new in getattr(delta, "p_changed_map", {}).items():
        mapping[int(g_new)] = (int(g_old),)
    for g_old, children in getattr(delta, "refined_parent_to_children", {}).items():
        for gc in children:
            mapping[int(gc)] = (int(g_old),)
    for g_new, old_children in getattr(delta, "coarsened_children_to_parent", {}).items():
        mapping[int(g_new)] = tuple(int(gc) for gc in old_children)
    return mapping


def reconstruct_cohesive_state_from_packets(
    packets: Mapping[int, CohesiveCellStatePacket],
    target_sub_contribs: Sequence[_SingleBatchXFEMCohesiveContribution],
    law: TractionSeparationLaw,
    target_mesh: Mesh,
    *,
    old_crack: LevelSetGeometry | None = None,
    delta: Any = None,
    params: Any = None,
    bound_preserving: bool = True,
    local_to_global_cells: np.ndarray | None = None,
) -> tuple[Any, ...]:
    """Reconstruct canonical $K$-tuple cohesive state onto ``target_sub_contribs`` from ``packets``."""
    if not law.is_stateful:
        return tuple(None for _ in target_sub_contribs)
    if not target_sub_contribs:
        return ()

    proto0 = law.init_state(0, 1)
    proto_leaves, treedef = jax.tree_util.tree_flatten(proto0, is_leaf=lambda x: x is None)
    var_shapes = [tuple(int(s) for s in lf.shape[2:]) for lf in proto_leaves]

    proto1 = law.init_state(1, 1)
    virgin_row = _flatten_cohesive_batch_state_np(proto1, 1, 1, treedef, var_shapes)[0, 0]
    m_comp = int(virgin_row.shape[0])

    h_local_cells = _effective_cell_spacings_for_mesh(target_mesh)
    tgt_map = _build_delta_target_to_sources_map(delta)
    check_old_front = isinstance(old_crack, CrackLevelSet)

    out_states: list[Any] = []
    for sc in target_sub_contribs:
        n_el = sc._n_elements
        n_q = sc._n_quad
        if n_el == 0:
            out_states.append(sc.init_state())
            continue

        flat_dst = np.broadcast_to(virgin_row[None, None, :], (n_el, n_q, m_comp)).copy()
        exact_copy_el = np.zeros((n_el,), dtype=bool)
        vm_np = np.asarray(sc._valid_mask, dtype=bool)
        x_np = np.asarray(sc._x_if, dtype=np.float64)
        w_np = np.asarray(sc._dsW, dtype=np.float64)
        g_ids = sc.global_cell_indices

        for e in range(n_el):
            act = vm_np[e] & (w_np[e] > 0.0)
            if not np.any(act):
                continue
            loc_c = int(g_ids[e])
            g_new = int(local_to_global_cells[loc_c]) if local_to_global_cells is not None else loc_c
            src_pkts = _resolve_source_packets_for_target_cell(g_new, packets, delta, tgt_map)
            if not src_pkts:
                continue

            h_cell = float(h_local_cells[loc_c]) if loc_c < h_local_cells.shape[0] else 1.0
            x_dst = x_np[e, act]
            if len(src_pkts) == 1:
                x_src = src_pkts[0].x_q
                w_src = src_pkts[0].dsW
                s_src = src_pkts[0].flat_state
            else:
                x_src = np.vstack([p.x_q for p in src_pkts])
                w_src = np.concatenate([p.dsW for p in src_pkts])
                s_src = np.vstack([p.flat_state for p in src_pkts])

            # Fast bit-exact copy on unchanged wake crack elements
            if (
                len(src_pkts) == 1
                and x_dst.shape == x_src.shape
                and float(np.max(np.linalg.norm(x_dst - x_src, axis=-1))) <= 1.0e-12 * max(h_cell, 1.0e-30)
            ):
                if check_old_front:
                    assert isinstance(old_crack, CrackLevelSet)
                    psi_old_q = old_crack.evaluate_front_host(x_dst).ravel()
                    if np.all(psi_old_q <= 1.0e-12 * max(h_cell, 1.0)):
                        flat_dst[e, act] = s_src
                        exact_copy_el[e] = True
                        continue
                else:
                    flat_dst[e, act] = s_src
                    exact_copy_el[e] = True
                    continue

            if check_old_front:
                assert isinstance(old_crack, CrackLevelSet)
                psi_old_dst = old_crack.evaluate_front_host(x_dst).ravel()
                pre_mask = psi_old_dst <= 1.0e-12 * max(h_cell, 1.0e-30)
            else:
                pre_mask = np.ones((x_dst.shape[0],), dtype=bool)

            if np.any(pre_mask):
                s_pre = _reconstruct_interface_patch_state_np(
                    x_src,
                    w_src,
                    s_src,
                    x_dst[pre_mask],
                    h_cell,
                    bound_preserving=bound_preserving,
                )
                act_idx = np.flatnonzero(act)
                flat_dst[e, act_idx[pre_mask]] = s_pre

        st_raw_b = _unflatten_cohesive_batch_state_jax(flat_dst, treedef, var_shapes)
        if np.all(exact_copy_el):
            out_states.append(sc._mask_state_to_baseline(st_raw_b))
        else:
            st_san_b = law.sanitize_projected_state(st_raw_b, params)
            if np.any(exact_copy_el):
                ec_j = jnp.asarray(exact_copy_el, dtype=jnp.bool_)
                st_san_b = jax.tree_util.tree_map(
                    lambda raw_l, san_l: jnp.where(
                        ec_j.reshape((n_el,) + (1,) * (raw_l.ndim - 1)), raw_l, san_l
                    )
                    if (raw_l is not None and san_l is not None)
                    else san_l,
                    st_raw_b,
                    st_san_b,
                    is_leaf=lambda x: x is None,
                )
            out_states.append(sc._mask_state_to_baseline(st_san_b))

    return tuple(out_states)


def transfer_xfem_cohesive_state(
    state_old: Any,
    old_contrib: XFEMCohesiveContribution | _SingleBatchXFEMCohesiveContribution,
    new_contrib: XFEMCohesiveContribution | _SingleBatchXFEMCohesiveContribution,
    *,
    delta: Any = None,
    params: Any = None,
    bound_preserving: bool = True,
) -> tuple[Any, ...]:
    """Project cohesive interface history across crack extension and/or AMR updates.

    - Retains exact history on unchanged pre-existing crack segments.
    - Projects pre-existing ($\\psi_{\\text{old}} \\le 0$) segments when a ``TIP`` element
      becomes fully ``CUT`` with convex bound limiting + ``law.sanitize_projected_state``.
    - Initializes newly created ($\\psi_{\\text{old}} > 0$) segments and newly cut cells
      (or vertex/edge-grazed ``TIP`` cells with ``n_old_active == 0``) to virgin undamaged
      state ``law.init_state``.
    """
    new_subs = (
        new_contrib.to_batch_contributions()
        if isinstance(new_contrib, XFEMCohesiveContribution)
        else (new_contrib,)
    )
    law = new_contrib.law
    if not law.is_stateful:
        return tuple(None for _ in new_subs)
    if state_old is None:
        return tuple(sc.init_state() for sc in new_subs)

    old_subs = (
        old_contrib.to_batch_contributions()
        if isinstance(old_contrib, XFEMCohesiveContribution)
        else (old_contrib,)
    )
    if len(old_subs) == 0:
        return tuple(sc.init_state() for sc in new_subs)

    if isinstance(old_contrib, XFEMCohesiveContribution):
        old_sub_states = old_contrib._unpack_sub_states(state_old)
    else:
        old_sub_states = (
            state_old[0]
            if (isinstance(state_old, (tuple, list)) and len(state_old) == 1)
            else state_old,
        )

    packets = extract_cohesive_cell_packets(old_subs, old_sub_states, law)
    return reconstruct_cohesive_state_from_packets(
        packets,
        new_subs,
        law,
        new_contrib.space.mesh,
        old_crack=old_contrib.crack_level_set,
        delta=delta,
        params=params,
        bound_preserving=bound_preserving,
    )


# ---------------------------------------------------------------------------
# 4. Crack-Front Metrics, Propagation Config, & Orchestrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrackPropagationConfig:
    """Configuration for cohesive-zone-driven XFEM crack propagation."""

    opening_threshold: float | None = None
    threshold_rel: float = 1.0
    extension_length: float | None = None
    step_factor: float = 1.0
    front_zone_factor: float = 1.5
    criterion_reduction: Literal["max", "weighted_mean"] = "max"
    direction_mode: Literal["coplanar", "max_hoop_stress"] = "coplanar"
    max_kink_angle_deg: float = 60.0
    max_extensions_per_step: int = 1
    front_smoothing: float = 0.15
    uniform_front_advance: bool = False
    max_step_multiplier: float = 1.0
    stop_at_boundary: bool = True

    def __post_init__(self) -> None:
        if self.opening_threshold is not None and float(self.opening_threshold) <= 0.0:
            raise ValueError(f"opening_threshold must be > 0, got {self.opening_threshold}.")
        if float(self.threshold_rel) <= 0.0:
            raise ValueError(f"threshold_rel must be > 0, got {self.threshold_rel}.")
        if self.extension_length is not None and float(self.extension_length) <= 0.0:
            raise ValueError(f"extension_length must be > 0, got {self.extension_length}.")
        if float(self.step_factor) <= 0.0:
            raise ValueError(f"step_factor must be > 0, got {self.step_factor}.")
        if float(self.front_zone_factor) <= 0.0:
            raise ValueError(f"front_zone_factor must be > 0, got {self.front_zone_factor}.")
        if self.criterion_reduction not in ("max", "weighted_mean"):
            raise ValueError(
                f"criterion_reduction must be 'max' or 'weighted_mean', got {self.criterion_reduction!r}."
            )
        if self.direction_mode not in ("coplanar", "max_hoop_stress"):
            raise ValueError(
                f"direction_mode must be 'coplanar' or 'max_hoop_stress', got {self.direction_mode!r}."
            )
        if not (0.0 <= float(self.max_kink_angle_deg) < 180.0):
            raise ValueError(
                f"max_kink_angle_deg must lie in [0, 180), got {self.max_kink_angle_deg}."
            )
        if int(self.max_extensions_per_step) < 1:
            raise ValueError(
                f"max_extensions_per_step must be >= 1, got {self.max_extensions_per_step}."
            )
        if not (0.0 <= float(self.front_smoothing) <= 0.5):
            raise ValueError(
                f"front_smoothing must lie in [0.0, 0.5], got {self.front_smoothing}."
            )
        if float(self.max_step_multiplier) < 1.0:
            raise ValueError(
                f"max_step_multiplier must be >= 1.0, got {self.max_step_multiplier}."
            )


@dataclass(frozen=True)
class CrackFrontMetrics:
    """Evaluated cohesive crack-front opening diagnostics and propagation decision."""

    front_opening: float
    max_front_opening: float
    mean_front_opening: float
    max_global_opening: float
    max_damage: float
    opening_threshold: float
    opening_ratio: float
    characteristic_element_size: float
    front_zone_length: float
    should_propagate: bool
    propagation_direction: np.ndarray | None = None
    station_openings: np.ndarray | None = None
    proposed_advance: float | np.ndarray = 0.0
    max_opening_start: float = 0.0
    effective_opening_start: float = 0.0
    opening_ratio_start: float = 0.0
    proposed_advance_start: float = 0.0
    propagation_direction_start: np.ndarray | None = None

    @property
    def max_opening(self) -> float:
        return self.max_front_opening

    @property
    def effective_opening(self) -> float:
        return self.front_opening

    @property
    def h_front(self) -> float:
        return self.characteristic_element_size

    @property
    def delta_crit(self) -> float:
        return self.opening_threshold


@dataclass(frozen=True)
class CrackStepResult:
    """Result of one load step of :class:`EvolvingCohesiveCrackProblem`."""

    load_scale: float
    solution: Solution
    crack: EvolvingCrack2D | EvolvingCrack3D
    metrics: CrackFrontMetrics
    n_extensions: int
    crack_extended: bool
    initial_metrics: CrackFrontMetrics | None = None


@dataclass(frozen=True)
class CohesiveInterfaceSamples:
    """Canonical ``(g_cell, q_idx)``-sorted active cohesive quadrature samples."""

    g_cells: np.ndarray
    q_indices: np.ndarray
    x_q: np.ndarray
    dsW: np.ndarray
    psi_q: np.ndarray
    delta_m: np.ndarray
    damage: np.ndarray
    cell_h: np.ndarray
    domain_bbox: np.ndarray


@dataclass(frozen=True)
class BulkStressSamples:
    """Canonical ``(g_cell, q_idx)``-sorted ahead-of-tip bulk Cauchy stress samples."""

    g_cells: np.ndarray
    q_indices: np.ndarray
    x_q: np.ndarray
    JxW: np.ndarray
    sigma: np.ndarray


def _infer_law_beta(law: TractionSeparationLaw, cohesive_params: Any = None) -> float:
    if isinstance(cohesive_params, Mapping) and "beta" in cohesive_params:
        return float(jnp.mean(jnp.asarray(cohesive_params["beta"], dtype=jnp.float64)))
    if hasattr(law, "beta"):
        return float(getattr(law, "beta"))
    dp = law.default_params()
    if isinstance(dp, Mapping) and "beta" in dp:
        return float(jnp.mean(jnp.asarray(dp["beta"], dtype=jnp.float64)))
    return 1.0


def _resolve_opening_threshold(
    law: TractionSeparationLaw,
    propagation: CrackPropagationConfig,
    cohesive_params: Any = None,
) -> float:
    if propagation.opening_threshold is not None:
        return float(propagation.opening_threshold)
    return float(propagation.threshold_rel) * float(law.initiation_opening(cohesive_params))


def extract_cohesive_interface_samples(
    space: XFEMSpace,
    sub_contribs: Sequence[_SingleBatchXFEMCohesiveContribution],
    law: TractionSeparationLaw,
    u_flat: jax.Array,
    cohesive_sub_states: Sequence[Any] | None = None,
    cohesive_params: Any = None,
    *,
    crack: CrackLevelSet | None = None,
    local_to_global_cells: np.ndarray | None = None,
    owned_global_cells: set[int] | None = None,
    domain_bbox: np.ndarray | None = None,
) -> CohesiveInterfaceSamples:
    """Extract canonically ordered active cohesive quadrature samples for metric evaluation."""
    dim = int(space.dim)
    verts_np = np.asarray(space.mesh.vertices, dtype=np.float64)
    bbox = (
        np.vstack([np.min(verts_np, axis=0), np.max(verts_np, axis=0)])
        if domain_bbox is None
        else np.asarray(domain_bbox, dtype=np.float64)
    )
    if not sub_contribs:
        return CohesiveInterfaceSamples(
            g_cells=np.empty((0,), dtype=np.int32),
            q_indices=np.empty((0,), dtype=np.int32),
            x_q=np.empty((0, dim), dtype=np.float64),
            dsW=np.empty((0,), dtype=np.float64),
            psi_q=np.empty((0,), dtype=np.float64),
            delta_m=np.empty((0,), dtype=np.float64),
            damage=np.empty((0,), dtype=np.float64),
            cell_h=np.empty((0,), dtype=np.float64),
            domain_bbox=bbox,
        )

    beta = _infer_law_beta(law, cohesive_params)
    h_local = _effective_cell_spacings_for_mesh(space.mesh)
    u_arr = jnp.asarray(u_flat, dtype=jnp.float64)
    st_seq = (
        tuple(None for _ in sub_contribs)
        if cohesive_sub_states is None
        else tuple(cohesive_sub_states)
    )

    gc_list: list[np.ndarray] = []
    qi_list: list[np.ndarray] = []
    xq_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    dm_list: list[np.ndarray] = []
    dmg_list: list[np.ndarray] = []
    ch_list: list[np.ndarray] = []

    for sc, st_b in zip(sub_contribs, st_seq):
        if sc._n_elements == 0:
            continue
        u_e = u_arr[sc._elem_dofs_jax].reshape(sc._n_elements, sc._n_loc, sc._u_comp)
        jump_u = jnp.einsum("eqa,ead->eqd", sc._dphi_jump, u_e)
        delta_loc = np.asarray(jnp.einsum("eqij,eqj->eqi", sc._R_loc, jump_u), dtype=np.float64)
        dn_pos = np.maximum(delta_loc[..., 0], 0.0)
        dt_sq = np.sum(delta_loc[..., 1:] ** 2, axis=-1) if dim > 1 else np.zeros_like(dn_pos)
        dm_eq = np.sqrt(dn_pos * dn_pos + (beta * beta) * dt_sq)

        if isinstance(st_b, Mapping) and "damage" in st_b:
            dmg_eq = np.asarray(st_b["damage"], dtype=np.float64)
        elif isinstance(st_b, Mapping) and "kappa" in st_b:
            dmg_eq = np.asarray(st_b["kappa"], dtype=np.float64)
        else:
            dmg_eq = np.zeros_like(dm_eq)

        vm_np = np.asarray(sc._valid_mask, dtype=bool)
        w_np = np.asarray(sc._dsW, dtype=np.float64)
        x_np = np.asarray(sc._x_if, dtype=np.float64)
        g_ids = sc.global_cell_indices

        for e in range(sc._n_elements):
            loc_c = int(g_ids[e])
            g_cell = int(local_to_global_cells[loc_c]) if local_to_global_cells is not None else loc_c
            if owned_global_cells is not None and g_cell not in owned_global_cells:
                continue
            act_q = np.flatnonzero(vm_np[e] & (w_np[e] > 0.0)).astype(np.int32)
            if act_q.size == 0:
                continue
            m = act_q.shape[0]
            h_e = float(h_local[loc_c]) if loc_c < h_local.shape[0] else 1.0
            gc_list.append(np.full((m,), g_cell, dtype=np.int32))
            qi_list.append(act_q)
            xq_list.append(x_np[e, act_q])
            w_list.append(w_np[e, act_q])
            dm_list.append(dm_eq[e, act_q])
            dmg_list.append(dmg_eq[e, act_q])
            ch_list.append(np.full((m,), h_e, dtype=np.float64))

    if not gc_list:
        return CohesiveInterfaceSamples(
            g_cells=np.empty((0,), dtype=np.int32),
            q_indices=np.empty((0,), dtype=np.int32),
            x_q=np.empty((0, dim), dtype=np.float64),
            dsW=np.empty((0,), dtype=np.float64),
            psi_q=np.empty((0,), dtype=np.float64),
            delta_m=np.empty((0,), dtype=np.float64),
            damage=np.empty((0,), dtype=np.float64),
            cell_h=np.empty((0,), dtype=np.float64),
            domain_bbox=bbox,
        )

    gc_all = np.concatenate(gc_list)
    qi_all = np.concatenate(qi_list)
    xq_all = np.vstack(xq_list)
    w_all = np.concatenate(w_list)
    dm_all = np.concatenate(dm_list)
    dmg_all = np.concatenate(dmg_list)
    ch_all = np.concatenate(ch_list)

    order = np.lexsort((qi_all, gc_all))
    xq_sorted = xq_all[order]
    psi_sorted = (
        crack.evaluate_front_host(xq_sorted).ravel()
        if isinstance(crack, CrackLevelSet)
        else np.zeros((xq_sorted.shape[0],), dtype=np.float64)
    )
    return CohesiveInterfaceSamples(
        g_cells=gc_all[order],
        q_indices=qi_all[order],
        x_q=xq_sorted,
        dsW=w_all[order],
        psi_q=psi_sorted,
        delta_m=dm_all[order],
        damage=dmg_all[order],
        cell_h=ch_all[order],
        domain_bbox=bbox,
    )


def _slice_pytree_rows(tree: Any, idx_jax: jax.Array) -> Any:
    if tree is None:
        return None
    return jax.tree_util.tree_map(
        lambda leaf: leaf[idx_jax]
        if (leaf is not None and hasattr(leaf, "ndim") and leaf.ndim >= 2)
        else leaf,
        tree,
        is_leaf=lambda x: x is None,
    )


def _eval_model_cauchy_stress_postcommit(
    model: PhysicsModel,
    u_q: jax.Array,
    grad_u_q: jax.Array,
    x_q: jax.Array,
    p_eff: Any,
    st_sub: Any,
    dim: int,
) -> jax.Array:
    """Evaluate post-commit Cauchy stress ``(E_sub, Q_b, D, D)`` without double-stepping state."""
    dqs = model.derived_quantities()
    if "cauchy_stress" in dqs:
        return dqs["cauchy_stress"].evaluate(u_q, grad_u_q, x_q, p_eff, st_sub)
    is_fs = bool(
        getattr(model, "finite_strain", False)
        or getattr(getattr(model, "physics_neg", None), "finite_strain", False)
        or getattr(getattr(model, "physics_pos", None), "finite_strain", False)
        or getattr(getattr(model, "orig_physics", None), "finite_strain", False)
    )
    if not is_fs and "stress" in dqs:
        sig_cand = dqs["stress"].evaluate(u_q, grad_u_q, x_q, p_eff, st_sub)
        if sig_cand.ndim >= 2 and sig_cand.shape[-2:] == (dim, dim):
            return sig_cand
    _, sig, _ = model.constitutive_update(u_q, grad_u_q, x_q, st_sub, p_eff)
    return sig


def _eval_cauchy_stress_on_batch_subset(
    physics: PhysicsModel,
    space: XFEMSpace,
    b_idx: int,
    batch: XFEMBatch,
    loc_np: np.ndarray,
    u_q: jax.Array,
    grad_u_q: jax.Array,
    x_q: jax.Array,
    state: Any,
    params: Any,
) -> np.ndarray:
    """Evaluate 2nd-order Cauchy stress tensor ``(E_sub, Q_b, D, D)`` on ``loc_np``."""
    n_sub, n_quad, dim = x_q.shape
    p_eff = physics.default_params() if params is None else params
    loc_jax = jnp.asarray(loc_np, dtype=jnp.int32)

    if isinstance(physics, RegionPhysics):
        out = np.zeros((n_sub, n_quad, dim, dim), dtype=np.float64)
        p_map = physics._unpack_block_params(p_eff)
        tags_all = np.asarray(space.mesh.cell_tags, dtype=np.int32)
        g_sub = batch.global_cell_indices[loc_np]
        sub_tags = tags_all[g_sub]
        for rb in physics.blocks:
            hit_sub = np.flatnonzero(sub_tags == rb.tag).astype(np.int32)
            if hit_sub.size == 0:
                continue
            hit_jax = jnp.asarray(hit_sub, dtype=jnp.int32)
            p_rb = p_map[rb.key]
            st_rb_sub = None
            if rb.physics.is_stateful and isinstance(state, Mapping):
                reg_st = state.get(rb.key)
                st_b_full = reg_st.get(b_idx) if isinstance(reg_st, Mapping) else reg_st
                if st_b_full is not None:
                    # Find positions of `loc_np[hit_sub]` inside batch's full region rows
                    b_reg_rows = np.flatnonzero(tags_all[batch.global_cell_indices] == rb.tag)
                    pos_in_rb = np.searchsorted(b_reg_rows, loc_np[hit_sub]).astype(np.int32)
                    st_rb_sub = _slice_pytree_rows(st_b_full, jnp.asarray(pos_in_rb, dtype=jnp.int32))
            sig_rb = _eval_model_cauchy_stress_postcommit(
                rb.physics, u_q[hit_jax], grad_u_q[hit_jax], x_q[hit_jax], p_rb, st_rb_sub, dim
            )
            out[hit_sub] = np.asarray(sig_rb, dtype=np.float64)
        return out

    st_b = state[b_idx] if (state is not None and space.is_mixed and isinstance(state, (tuple, list))) else state
    st_sub = _slice_pytree_rows(st_b, loc_jax) if physics.is_stateful else None
    sig = _eval_model_cauchy_stress_postcommit(physics, u_q, grad_u_q, x_q, p_eff, st_sub, dim)
    return np.asarray(sig, dtype=np.float64)


def extract_tip_bulk_stress_samples(
    space: XFEMSpace,
    physics: PhysicsModel,
    u_flat: jax.Array,
    state: Any = None,
    params: Any = None,
    *,
    crack: EvolvingCrack2D,
    h_front: float,
    r_factor: float = 2.5,
    local_to_global_cells: np.ndarray | None = None,
    owned_global_cells: set[int] | None = None,
) -> BulkStressSamples:
    """Extract canonically ordered bulk Cauchy stress samples near a 2D crack tip."""
    dim = int(space.dim)
    tip = crack.tip
    r_search = max(float(r_factor) * float(h_front) + 2.5 * float(h_front), 4.0 * float(h_front))
    verts_np = np.asarray(space.mesh.vertices, dtype=np.float64)
    u_arr = jnp.asarray(u_flat, dtype=jnp.float64)

    gc_list: list[np.ndarray] = []
    qi_list: list[np.ndarray] = []
    xq_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    sig_list: list[np.ndarray] = []

    for b_idx, batch in enumerate(space.batches):
        if batch.n_elements == 0:
            continue
        n_c = batch.cell_type.n_vertices
        centroids = np.mean(verts_np[batch.cells_np[:, :n_c]], axis=1)
        dists = np.linalg.norm(centroids - tip[None, :], axis=-1)
        if not crack.is_open_start:
            dists = np.minimum(
                dists,
                np.linalg.norm(centroids - crack.start_tip[None, :], axis=-1),
            )
        cand_rows = np.flatnonzero(dists <= r_search).astype(np.int32)
        if owned_global_cells is not None and cand_rows.size > 0:
            keep = [
                r
                for r in cand_rows
                if (
                    int(local_to_global_cells[int(batch.global_cell_indices[r])])
                    if local_to_global_cells is not None
                    else int(batch.global_cell_indices[r])
                )
                in owned_global_cells
            ]
            cand_rows = np.asarray(keep, dtype=np.int32)
        if cand_rows.size == 0:
            continue

        loc_j = jnp.asarray(cand_rows, dtype=jnp.int32)
        u_e = u_arr[batch.elem_dofs[loc_j]].reshape(
            cand_rows.shape[0], batch.n_assembled_local_shape_functions, space.n_components
        )
        phi_tr = batch.trial_phi if batch.trial_phi.ndim == 2 else batch.trial_phi[loc_j]
        dphi_tr = batch.trial_dphi_dx[loc_j]
        x_sub = batch.geometry.x_q[loc_j]
        jxw_sub = np.asarray(batch.geometry.JxW[loc_j], dtype=np.float64)

        u_q = (
            jnp.einsum("qn,enu->equ", phi_tr, u_e)
            if phi_tr.ndim == 2
            else jnp.einsum("eqn,enu->equ", phi_tr, u_e)
        )
        grad_u_q = jnp.einsum("eqnd,enu->equd", dphi_tr, u_e)
        sig_np = _eval_cauchy_stress_on_batch_subset(
            physics, space, b_idx, batch, cand_rows, u_q, grad_u_q, x_sub, state, params
        )
        x_np = np.asarray(x_sub, dtype=np.float64)

        for i_sub, row_e in enumerate(cand_rows):
            loc_c = int(batch.global_cell_indices[row_e])
            g_cell = int(local_to_global_cells[loc_c]) if local_to_global_cells is not None else loc_c
            act_q = np.flatnonzero(jxw_sub[i_sub] > 0.0).astype(np.int32)
            if act_q.size == 0:
                continue
            gc_list.append(np.full((act_q.shape[0],), g_cell, dtype=np.int32))
            qi_list.append(act_q)
            xq_list.append(x_np[i_sub, act_q])
            w_list.append(jxw_sub[i_sub, act_q])
            sig_list.append(sig_np[i_sub, act_q])

    if not gc_list:
        return BulkStressSamples(
            g_cells=np.empty((0,), dtype=np.int32),
            q_indices=np.empty((0,), dtype=np.int32),
            x_q=np.empty((0, dim), dtype=np.float64),
            JxW=np.empty((0,), dtype=np.float64),
            sigma=np.empty((0, dim, dim), dtype=np.float64),
        )

    gc_all = np.concatenate(gc_list)
    qi_all = np.concatenate(qi_list)
    order = np.lexsort((qi_all, gc_all))
    return BulkStressSamples(
        g_cells=gc_all[order],
        q_indices=qi_all[order],
        x_q=np.vstack(xq_list)[order],
        JxW=np.concatenate(w_list)[order],
        sigma=np.concatenate(sig_list, axis=0)[order],
    )


def _clip_ray_to_bbox(
    pt: np.ndarray,
    direction: np.ndarray,
    bbox: np.ndarray,
    da: float,
    h_front: float,
) -> float:
    t_max = float(da)
    for ax in range(pt.shape[0]):
        d_i = float(direction[ax])
        if d_i > 1.0e-14:
            rem = max(0.0, float(bbox[1, ax] - pt[ax]) / d_i)
            t_max = min(t_max, rem)
        elif d_i < -1.0e-14:
            rem = max(0.0, float(pt[ax] - bbox[0, ax]) / (-d_i))
            t_max = min(t_max, rem)
    if t_max <= 1.0e-12 * max(float(h_front), 1.0e-30):
        return 0.0
    return t_max


def _compute_2d_hoop_stress_direction(
    crack: EvolvingCrack2D,
    stress_samples: BulkStressSamples | None,
    h_front: float,
    max_kink_angle_deg: float,
    *,
    at_start: bool = False,
) -> np.ndarray:
    t_cur = crack.start_tangent if at_start else crack.tip_tangent
    if stress_samples is None or stress_samples.x_q.shape[0] == 0:
        return t_cur

    tip = crack.start_tip if at_start else crack.tip
    s_q = crack._project_arc_length_host(stress_samples.x_q).ravel()
    L_c = crack.length
    tol_mid = 1.0e-13 * max(L_c, 1.0)
    if at_start:
        psi_tip = -s_q
        ahead_mask = (psi_tip >= -0.25 * float(h_front)) & (s_q <= 0.5 * L_c + tol_mid)
    elif not crack.is_open_start:
        psi_tip = s_q - L_c
        ahead_mask = (psi_tip >= -0.25 * float(h_front)) & (s_q >= 0.5 * L_c - tol_mid)
    else:
        psi_tip = s_q - L_c
        ahead_mask = psi_tip >= -0.25 * float(h_front)
    if not np.any(ahead_mask):
        return t_cur

    x_a = stress_samples.x_q[ahead_mask]
    w_a = stress_samples.JxW[ahead_mask]
    sig_a = stress_samples.sigma[ahead_mask]
    r_a = np.linalg.norm(x_a - tip[None, :], axis=-1)

    r_avg = 2.5 * float(h_front)
    in_ball = r_a <= r_avg
    if np.count_nonzero(in_ball) < 4 and r_a.shape[0] >= 4:
        r_avg = max(r_avg, float(np.partition(r_a, min(3, r_a.shape[0] - 1))[min(3, r_a.shape[0] - 1)]))
        in_ball = r_a <= r_avg * (1.0 + 1.0e-12)
    elif not np.any(in_ball):
        in_ball = np.ones_like(r_a, dtype=bool)
        r_avg = max(float(np.max(r_a)), 1.0e-12)

    r_sub = r_a[in_ball]
    sig_half = 0.5 * r_avg
    omega_g = np.exp(-0.5 * (r_sub / max(sig_half, 1.0e-30)) ** 2) * w_a[in_ball]
    w_sum = float(np.sum(omega_g))
    if w_sum <= 1.0e-30:
        return t_cur

    sig_sub = 0.5 * (sig_a[in_ball] + np.swapaxes(sig_a[in_ball], -1, -2))
    sig_bar = np.einsum("q,qij->ij", omega_g, sig_sub) / w_sum
    sig_bar = 0.5 * (sig_bar + sig_bar.T)

    eigvals, eigvecs = np.linalg.eigh(sig_bar)
    sig_2, sig_1 = float(eigvals[0]), float(eigvals[1])
    if sig_1 <= 0.0 or (sig_1 - sig_2) <= 1.0e-12 * (abs(sig_1) + abs(sig_2) + 1.0):
        return t_cur

    n_max = eigvecs[:, 1]
    d_plus = np.array([n_max[1], -n_max[0]], dtype=np.float64)
    d_cand = d_plus if float(np.dot(d_plus, t_cur)) >= 0.0 else -d_plus

    cross_z = float(t_cur[0] * d_cand[1] - t_cur[1] * d_cand[0])
    dot_t = float(np.dot(t_cur, d_cand))
    kink_rad = math.atan2(cross_z, dot_t)
    max_rad = math.radians(float(max_kink_angle_deg))
    clamped_rad = max(-max_rad, min(max_rad, kink_rad))
    c_a, s_a = math.cos(clamped_rad), math.sin(clamped_rad)
    d_out = np.array(
        [c_a * t_cur[0] - s_a * t_cur[1], s_a * t_cur[0] + c_a * t_cur[1]],
        dtype=np.float64,
    )
    return d_out / float(np.linalg.norm(d_out))


def evaluate_crack_front_metrics_from_samples(
    crack: EvolvingCrack2D | EvolvingCrack3D,
    law: TractionSeparationLaw,
    if_samples: CohesiveInterfaceSamples,
    propagation: CrackPropagationConfig = CrackPropagationConfig(),
    *,
    stress_samples: BulkStressSamples | None = None,
    cohesive_params: Any = None,
    fallback_h_front: float = 0.1,
) -> CrackFrontMetrics:
    """Compute deterministic :class:`CrackFrontMetrics` from canonical quadrature samples."""
    delta_crit = _resolve_opening_threshold(law, propagation, cohesive_params)

    if if_samples.x_q.shape[0] == 0:
        h0 = float(fallback_h_front)
        l0 = float(propagation.front_zone_factor) * h0
        is_double_2d = isinstance(crack, EvolvingCrack2D) and not crack.is_open_start
        return CrackFrontMetrics(
            front_opening=0.0,
            max_front_opening=0.0,
            mean_front_opening=0.0,
            max_global_opening=0.0,
            max_damage=0.0,
            opening_threshold=delta_crit,
            opening_ratio=0.0,
            characteristic_element_size=h0,
            front_zone_length=l0,
            should_propagate=False,
            propagation_direction=crack.tip_tangent if isinstance(crack, EvolvingCrack2D) else None,
            station_openings=(
                np.zeros((crack.n_front_vertices,), dtype=np.float64)
                if isinstance(crack, EvolvingCrack3D)
                else np.zeros((2 if is_double_2d else 1,), dtype=np.float64)
            ),
            proposed_advance=(
                np.zeros((crack.n_front_vertices,), dtype=np.float64)
                if isinstance(crack, EvolvingCrack3D)
                else 0.0
            ),
            max_opening_start=0.0,
            effective_opening_start=0.0,
            opening_ratio_start=0.0,
            proposed_advance_start=0.0,
            propagation_direction_start=crack.start_tangent if is_double_2d else None,
        )

    # Characteristic front element size from cells closest to psi == 0
    uniq_cells, inv_idx = np.unique(if_samples.g_cells, return_inverse=True)
    cell_max_psi = np.full((uniq_cells.shape[0],), -np.inf, dtype=np.float64)
    np.maximum.at(cell_max_psi, inv_idx, if_samples.psi_q)
    cell_hs = np.zeros((uniq_cells.shape[0],), dtype=np.float64)
    first_pos = np.unique(if_samples.g_cells, return_index=True)[1]
    cell_hs[:] = if_samples.cell_h[first_pos]
    med_h = float(np.median(cell_hs))
    front_cell_mask = cell_max_psi >= (float(np.max(cell_max_psi)) - 0.75 * med_h)
    h_front = float(np.mean(cell_hs[front_cell_mask])) if np.any(front_cell_mask) else med_h
    l_front = float(propagation.front_zone_factor) * h_front

    max_glob = float(np.max(if_samples.delta_m))
    max_dmg = float(np.max(if_samples.damage))
    da_base = (
        float(propagation.extension_length)
        if propagation.extension_length is not None
        else float(propagation.step_factor) * h_front
    )

    if isinstance(crack, EvolvingCrack2D):
        if crack.is_open_start:
            band = (if_samples.psi_q >= -l_front) & (if_samples.psi_q <= 1.0e-10 * max(h_front, 1.0))
            if not np.any(band):
                lead_cell = uniq_cells[int(np.argmax(cell_max_psi))]
                band = if_samples.g_cells == lead_cell

            dm_f = if_samples.delta_m[band]
            psi_f = if_samples.psi_q[band]
            w_f = if_samples.dsW[band]
            w_tip = np.exp(psi_f / max(l_front, 1.0e-30)) * w_f
            w_tip_sum = float(np.sum(w_tip))

            max_f = float(np.max(dm_f))
            mean_f = float(np.sum(w_tip * dm_f) / w_tip_sum) if w_tip_sum > 0.0 else max_f
            eff_f = max_f if propagation.criterion_reduction == "max" else mean_f
            should_prop = bool(eff_f >= delta_crit)

            if propagation.direction_mode == "max_hoop_stress":
                prop_dir = _compute_2d_hoop_stress_direction(
                    crack, stress_samples, h_front, propagation.max_kink_angle_deg
                )
            else:
                prop_dir = crack.tip_tangent

            if should_prop:
                da_eff = (
                    _clip_ray_to_bbox(crack.tip, prop_dir, if_samples.domain_bbox, da_base, h_front)
                    if propagation.stop_at_boundary
                    else da_base
                )
                if da_eff <= 0.0:
                    should_prop = False
            else:
                da_eff = 0.0

            return CrackFrontMetrics(
                front_opening=eff_f,
                max_front_opening=max_f,
                mean_front_opening=mean_f,
                max_global_opening=max_glob,
                max_damage=max_dmg,
                opening_threshold=delta_crit,
                opening_ratio=eff_f / delta_crit,
                characteristic_element_size=h_front,
                front_zone_length=l_front,
                should_propagate=should_prop,
                propagation_direction=prop_dir,
                station_openings=np.array([eff_f], dtype=np.float64),
                proposed_advance=da_eff,
            )

        # Double-tip interior 2D crack (`is_open_start == False`): evaluate both tips independently
        # Cap per-tip front zone to `0.25 * L_c` so neither tip samples the central crack belly.
        s_q = crack._project_arc_length_host(if_samples.x_q).ravel()
        L_c = crack.length
        l_tip = min(l_front, 0.25 * L_c)
        tol_mid = 1.0e-13 * max(L_c, 1.0)
        psi_tol = 1.0e-10 * max(h_front, 1.0)

        psi_end = s_q - L_c
        band_end = (s_q >= 0.5 * L_c - tol_mid) & (psi_end >= -l_tip) & (psi_end <= psi_tol)
        if not np.any(band_end):
            d_end = np.linalg.norm(if_samples.x_q - crack.tip[None, :], axis=-1)
            idx_end = int(np.argmin(d_end))
            band_end = (if_samples.g_cells == if_samples.g_cells[idx_end]) & (
                s_q >= 0.5 * L_c - tol_mid
            )
            if not np.any(band_end):
                band_end = np.zeros_like(s_q, dtype=bool)
                band_end[idx_end] = True

        psi_start = -s_q
        band_start = (s_q <= 0.5 * L_c + tol_mid) & (psi_start >= -l_tip) & (psi_start <= psi_tol)
        if not np.any(band_start):
            d_st = np.linalg.norm(if_samples.x_q - crack.start_tip[None, :], axis=-1)
            idx_st = int(np.argmin(d_st))
            band_start = (if_samples.g_cells == if_samples.g_cells[idx_st]) & (
                s_q <= 0.5 * L_c + tol_mid
            )
            if not np.any(band_start):
                band_start = np.zeros_like(s_q, dtype=bool)
                band_start[idx_st] = True

        dm_end = if_samples.delta_m[band_end]
        w_tip_end = np.exp(psi_end[band_end] / max(l_tip, 1.0e-30)) * if_samples.dsW[band_end]
        w_sum_end = float(np.sum(w_tip_end))
        max_end = float(np.max(dm_end))
        mean_end = float(np.sum(w_tip_end * dm_end) / w_sum_end) if w_sum_end > 0.0 else max_end
        eff_end = max_end if propagation.criterion_reduction == "max" else mean_end

        dm_st = if_samples.delta_m[band_start]
        w_tip_st = np.exp(psi_start[band_start] / max(l_tip, 1.0e-30)) * if_samples.dsW[band_start]
        w_sum_st = float(np.sum(w_tip_st))
        max_st = float(np.max(dm_st))
        mean_st = float(np.sum(w_tip_st * dm_st) / w_sum_st) if w_sum_st > 0.0 else max_st
        eff_st = max_st if propagation.criterion_reduction == "max" else mean_st

        if propagation.direction_mode == "max_hoop_stress":
            dir_end = _compute_2d_hoop_stress_direction(
                crack, stress_samples, h_front, propagation.max_kink_angle_deg, at_start=False
            )
            dir_st = _compute_2d_hoop_stress_direction(
                crack, stress_samples, h_front, propagation.max_kink_angle_deg, at_start=True
            )
        else:
            dir_end = crack.tip_tangent
            dir_st = crack.start_tangent

        if eff_end >= delta_crit:
            da_end = (
                _clip_ray_to_bbox(crack.tip, dir_end, if_samples.domain_bbox, da_base, h_front)
                if propagation.stop_at_boundary
                else da_base
            )
        else:
            da_end = 0.0

        if eff_st >= delta_crit:
            da_st = (
                _clip_ray_to_bbox(crack.start_tip, dir_st, if_samples.domain_bbox, da_base, h_front)
                if propagation.stop_at_boundary
                else da_base
            )
        else:
            da_st = 0.0

        should_prop_any = bool((da_end > 0.0) or (da_st > 0.0))
        return CrackFrontMetrics(
            front_opening=eff_end,
            max_front_opening=max_end,
            mean_front_opening=mean_end,
            max_global_opening=max_glob,
            max_damage=max_dmg,
            opening_threshold=delta_crit,
            opening_ratio=eff_end / delta_crit,
            characteristic_element_size=h_front,
            front_zone_length=l_front,
            should_propagate=should_prop_any,
            propagation_direction=dir_end,
            station_openings=np.array([eff_st, eff_end], dtype=np.float64),
            proposed_advance=da_end,
            max_opening_start=max_st,
            effective_opening_start=eff_st,
            opening_ratio_start=eff_st / delta_crit,
            proposed_advance_start=da_st,
            propagation_direction_start=dir_st,
        )

    # 3D station-by-station cohesive front evaluation
    rel3 = if_samples.x_q - crack.origin_np[None, :]
    uq = rel3 @ crack.plane_e1_np
    vq = rel3 @ crack.plane_e2_np
    f_uv = crack.front_uv_np
    k_st = f_uv.shape[0]

    st_spacings = np.empty((k_st,), dtype=np.float64)
    if crack.front_mode == "closed_polygon":
        d_prev = np.linalg.norm(f_uv - np.roll(f_uv, 1, axis=0), axis=-1)
        d_next = np.linalg.norm(np.roll(f_uv, -1, axis=0) - f_uv, axis=-1)
        st_spacings[:] = 0.5 * (d_prev + d_next)
    else:
        seg_d = np.linalg.norm(np.diff(f_uv, axis=0), axis=-1)
        st_spacings[0] = seg_d[0]
        st_spacings[-1] = seg_d[-1]
        if k_st > 2:
            st_spacings[1:-1] = 0.5 * (seg_d[:-1] + seg_d[1:])

    raw_st = np.zeros((k_st,), dtype=np.float64)
    raw_mean_st = np.zeros((k_st,), dtype=np.float64)
    for k in range(k_st):
        rk = max(l_front, float(st_spacings[k]))
        dk = np.hypot(uq - f_uv[k, 0], vq - f_uv[k, 1])
        sel = dk <= rk
        if not np.any(sel):
            nearest = int(np.argmin(dk))
            sel = np.zeros_like(dk, dtype=bool)
            sel[nearest] = True
        dm_k = if_samples.delta_m[sel]
        wk = np.exp(-dk[sel] / max(rk, 1.0e-30)) * if_samples.dsW[sel]
        wk_sum = float(np.sum(wk))
        mk_max = float(np.max(dm_k))
        mk_mean = float(np.sum(wk * dm_k) / wk_sum) if wk_sum > 0.0 else mk_max
        raw_mean_st[k] = mk_mean
        raw_st[k] = mk_max if propagation.criterion_reduction == "max" else mk_mean

    alpha = float(propagation.front_smoothing)
    if alpha > 0.0 and k_st >= 3:
        if crack.front_mode == "closed_polygon":
            smooth_st = (1.0 - 2.0 * alpha) * raw_st + alpha * (
                np.roll(raw_st, 1) + np.roll(raw_st, -1)
            )
        else:
            smooth_st = raw_st.copy()
            smooth_st[0] = (1.0 - alpha) * raw_st[0] + alpha * raw_st[1]
            smooth_st[-1] = (1.0 - alpha) * raw_st[-1] + alpha * raw_st[-2]
            smooth_st[1:-1] = (1.0 - 2.0 * alpha) * raw_st[1:-1] + alpha * (
                raw_st[:-2] + raw_st[2:]
            )
    else:
        smooth_st = raw_st

    eff_front = float(np.max(smooth_st))
    max_front_3d = float(np.max(raw_st))
    mean_front_3d = float(np.mean(raw_mean_st))
    should_prop_3d = bool(eff_front >= delta_crit)

    if should_prop_3d:
        if propagation.uniform_front_advance:
            da_vec = np.full((k_st,), da_base, dtype=np.float64)
        else:
            mult = np.clip(smooth_st / delta_crit, 1.0, float(propagation.max_step_multiplier))
            da_vec = np.where(smooth_st >= delta_crit, da_base * mult, 0.0)
        if propagation.stop_at_boundary:
            pts3 = crack.front_vertices_3d
            dirs3 = crack.front_outward_directions_3d
            for k in range(k_st):
                if da_vec[k] > 0.0:
                    da_vec[k] = _clip_ray_to_bbox(
                        pts3[k], dirs3[k], if_samples.domain_bbox, float(da_vec[k]), h_front
                    )
        if float(np.max(da_vec)) <= 0.0:
            should_prop_3d = False
    else:
        da_vec = np.zeros((k_st,), dtype=np.float64)

    return CrackFrontMetrics(
        front_opening=eff_front,
        max_front_opening=max_front_3d,
        mean_front_opening=mean_front_3d,
        max_global_opening=max_glob,
        max_damage=max_dmg,
        opening_threshold=delta_crit,
        opening_ratio=eff_front / delta_crit,
        characteristic_element_size=h_front,
        front_zone_length=l_front,
        should_propagate=should_prop_3d,
        propagation_direction=None,
        station_openings=smooth_st,
        proposed_advance=da_vec,
    )


def evaluate_crack_front_metrics(
    space: XFEMSpace,
    physics: PhysicsModel,
    crack: EvolvingCrack2D | EvolvingCrack3D,
    cohesive_contrib: XFEMCohesiveContribution,
    u_flat: jax.Array,
    *,
    bulk_state: Any = None,
    cohesive_state: Any = None,
    propagation: CrackPropagationConfig = CrackPropagationConfig(),
    params: Any = None,
    cohesive_params: Any = None,
) -> CrackFrontMetrics:
    """Evaluate crack-front cohesive opening and propagation decision on ``space``."""
    sub_states = cohesive_contrib._unpack_sub_states(cohesive_state)
    if_samples = extract_cohesive_interface_samples(
        space,
        cohesive_contrib.to_batch_contributions(),
        cohesive_contrib.law,
        u_flat,
        sub_states,
        cohesive_params,
        crack=crack,
    )
    h_est = (
        float(np.median(if_samples.cell_h))
        if if_samples.cell_h.size > 0
        else float(np.median(_effective_cell_spacings_for_mesh(space.mesh)))
    )
    stress_samples = None
    if isinstance(crack, EvolvingCrack2D) and propagation.direction_mode == "max_hoop_stress":
        stress_samples = extract_tip_bulk_stress_samples(
            space,
            physics,
            u_flat,
            bulk_state,
            params,
            crack=crack,
            h_front=h_est,
        )
    return evaluate_crack_front_metrics_from_samples(
        crack,
        cohesive_contrib.law,
        if_samples,
        propagation,
        stress_samples=stress_samples,
        cohesive_params=cohesive_params,
        fallback_h_front=h_est,
    )


def transfer_xfem_displacement(
    u_old: jax.Array | np.ndarray,
    old_space: XFEMSpace,
    new_space: XFEMSpace,
) -> jax.Array:
    """Map warm-start DOFs from ``old_space`` to ``new_space`` on the same mesh.

    Copies all standard Lagrange DOFs and all persistent XFEM enrichment records
    matched by ``(enrichment_index, node_id, element_id, mode_index)``, initializing
    newly activated crack-front jump DOFs to ``0.0``.
    """
    u_old_np = np.asarray(u_old, dtype=np.float64)
    u_new_np = np.zeros((new_space.n_dofs,), dtype=np.float64)
    n_std = min(old_space.n_std_dofs, new_space.n_std_dofs)
    u_new_np[:n_std] = u_old_np[:n_std]

    u_comp = new_space.n_components
    old_rec_map: dict[tuple[int, int, int, int], int] = {
        (r.enrichment_index, r.node_id, r.element_id, r.mode_index): r.dof_offset
        for r in old_space.enrichment_records
    }
    for r_new in new_space.enrichment_records:
        key = (r_new.enrichment_index, r_new.node_id, r_new.element_id, r_new.mode_index)
        old_off = old_rec_map.get(key)
        if old_off is not None:
            u_new_np[r_new.dof_offset : r_new.dof_offset + u_comp] = u_old_np[
                old_off : old_off + u_comp
            ]
    return jnp.asarray(u_new_np, dtype=jnp.float64)


class EvolvingCohesiveCrackProblem:
    """Single-process orchestrator for 2D & 3D evolving XFEM cracks with cohesive elements."""

    def __init__(
        self,
        base_space_or_mesh: Mesh | FunctionSpace,
        physics: PhysicsModel,
        crack: EvolvingCrack2D | EvolvingCrack3D,
        cohesive_law: TractionSeparationLaw,
        propagation: CrackPropagationConfig = CrackPropagationConfig(),
        *,
        dirichlet_bcs: Sequence[DirichletBC] = (),
        neumann_bcs: Sequence[NeumannBC] = (),
        body_force: Any = None,
        constraints: Sequence[MultiPointConstraint | PeriodicBC] = (),
        n_subrefinements: int | None = 0,
        enrichment: XFEMEnrichment | Sequence[XFEMEnrichment] | None = None,
        extra_contributions: Sequence[ElementContribution] = (),
        quadrature_degree: int | Mapping[Any, int] | None = None,
        snap_tol: float = 1.0e-12,
        enforce_hanging_constraints: bool = True,
    ) -> None:
        if isinstance(base_space_or_mesh, FunctionSpace):
            mesh = base_space_or_mesh.mesh
        elif isinstance(base_space_or_mesh, Mesh):
            mesh = base_space_or_mesh
        else:
            raise TypeError(
                f"Expected Mesh or FunctionSpace, got {type(base_space_or_mesh).__name__}."
            )
        if not isinstance(crack, (EvolvingCrack2D, EvolvingCrack3D)):
            raise TypeError(
                f"Expected EvolvingCrack2D or EvolvingCrack3D, got {type(crack).__name__}."
            )
        if crack.dim != mesh.dim or physics.dim != mesh.dim or cohesive_law.dim != mesh.dim:
            raise ValueError(
                f"Dimension mismatch: mesh.dim={mesh.dim}, physics.dim={physics.dim}, "
                f"crack.dim={crack.dim}, cohesive_law.dim={cohesive_law.dim}."
            )

        self._mesh = mesh
        self.physics = physics
        self._initial_crack = crack
        self._crack: EvolvingCrack2D | EvolvingCrack3D = crack
        self.cohesive_law = cohesive_law
        self.propagation = propagation

        self._dirichlet_bcs = tuple(dirichlet_bcs)
        self._neumann_bcs = tuple(neumann_bcs)
        self._body_force = body_force
        self._constraints = tuple(constraints)
        self._n_subrefinements = n_subrefinements
        self._enrichment_template = enrichment
        self._raw_extra_contributions = tuple(extra_contributions)
        self._quadrature_degree = quadrature_degree
        self._snap_tol = float(snap_tol)
        self._enforce_hanging = bool(enforce_hanging_constraints)

        self._space, self._cohesive_contrib, self._extra_contributions, self._problem = (
            self._build_crack_state_objects(crack)
        )
        if self._cohesive_contrib.n_active_quadrature_points < 1 or self._space.n_enr_dofs < 1:
            raise ValueError(
                "Initial crack does not resolve active cohesive jump DOFs on the mesh "
                f"(active_interface_points={self._cohesive_contrib.n_active_quadrature_points}, "
                f"n_enr_dofs={self._space.n_enr_dofs}). Ensure the initial crack cuts through "
                "at least one element interior and extends past at least one vertex behind the front."
            )

        self.bulk_state: Any = self._problem.init_state()
        self.cohesive_state: tuple[Any, ...] = self._cohesive_contrib.init_state()
        self._extra_contrib_states: tuple[Any, ...] = self._init_extra_contrib_states()
        self.u_flat: jax.Array = self._space.zeros()
        self.step_history: list[CrackStepResult] = []

    def _build_enrichments_for_crack(
        self, crack: EvolvingCrack2D | EvolvingCrack3D
    ) -> tuple[XFEMEnrichment, ...]:
        if self._enrichment_template is None:
            return (CohesiveHeavisideEnrichment(crack, snap_tol=self._snap_tol),)
        items = (
            (self._enrichment_template,)
            if isinstance(self._enrichment_template, XFEMEnrichment)
            else tuple(self._enrichment_template)
        )
        out: list[XFEMEnrichment] = []
        for enr in items:
            if isinstance(enr, CohesiveHeavisideEnrichment):
                out.append(
                    CohesiveHeavisideEnrichment(
                        crack, support_tol=enr.support_tol, snap_tol=enr.snap_tol
                    )
                )
            elif isinstance(enr, HeavisideEnrichment):
                out.append(
                    HeavisideEnrichment(
                        crack, support_tol=enr.support_tol, snap_tol=enr.snap_tol
                    )
                )
            else:
                out.append(enr)
        return tuple(out)

    def _build_crack_state_objects(
        self, crack: EvolvingCrack2D | EvolvingCrack3D
    ) -> tuple[XFEMSpace, XFEMCohesiveContribution, tuple[ElementContribution, ...], XFEMProblem]:
        enrs = self._build_enrichments_for_crack(crack)
        phys_eff = (
            BimaterialPhysics(self.physics.physics_neg, self.physics.physics_pos, crack)
            if isinstance(self.physics, BimaterialPhysics) and self.physics.level_set is self._crack
            else self.physics
        )
        self.physics = phys_eff
        space = XFEMSpace(
            self._mesh,
            n_components=self.physics.n_components,
            enrichments=enrs,
            level_set=crack,
            quadrature_degree=self._quadrature_degree,
            n_subrefinements=self._n_subrefinements,
            snap_tol=self._snap_tol,
            enforce_hanging_constraints=self._enforce_hanging,
        )
        coh = XFEMCohesiveContribution(space, self.cohesive_law, crack_level_set=crack)
        extras = tuple(
            c.rebind_xfem_space(space, crack_level_set=crack)  # type: ignore[attr-defined]
            if hasattr(c, "rebind_xfem_space")
            else c
            for c in self._raw_extra_contributions
        )
        prob = XFEMProblem(
            space,
            self.physics,
            dirichlet_bcs=self._dirichlet_bcs,
            neumann_bcs=self._neumann_bcs,
            body_force=self._body_force,
            constraints=self._constraints,
            contributions=(coh, *extras),
            enforce_hanging_constraints=self._enforce_hanging,
        )
        return space, coh, extras, prob

    def _init_extra_contrib_states(self) -> tuple[Any, ...]:
        coh_k = len(self._cohesive_contrib.to_batch_contributions())
        return tuple(self._problem.init_contrib_states()[coh_k:])

    @property
    def mesh(self) -> Mesh:
        return self._mesh

    @property
    def crack(self) -> EvolvingCrack2D | EvolvingCrack3D:
        return self._crack

    @property
    def space(self) -> XFEMSpace:
        return self._space

    @property
    def cohesive_contribution(self) -> XFEMCohesiveContribution:
        return self._cohesive_contrib

    @property
    def problem(self) -> XFEMProblem:
        return self._problem

    @property
    def state(self) -> Any:
        return self.bulk_state

    def reset_state(self) -> None:
        """Reset crack geometry, XFEM space, displacement, and constitutive states to initial."""
        self._crack = self._initial_crack
        self._space, self._cohesive_contrib, self._extra_contributions, self._problem = (
            self._build_crack_state_objects(self._initial_crack)
        )
        self.bulk_state = self._problem.init_state()
        self.cohesive_state = self._cohesive_contrib.init_state()
        self._extra_contrib_states = self._init_extra_contrib_states()
        self.u_flat = self._space.zeros()
        self.step_history.clear()

    @staticmethod
    def _default_solver_config() -> SolverConfig:
        return SolverConfig(
            line_search=True,
            line_search_max_steps=14,
            nonlinear_max_iter=40,
            nonlinear_rtol=1.0e-8,
            nonlinear_atol=1.0e-10,
        )

    def _pack_contrib_args(
        self,
        cohesive_params: Any,
        coh_state: tuple[Any, ...],
        extra_states: tuple[Any, ...],
    ) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        coh_k = len(self._cohesive_contrib.to_batch_contributions())
        cp = (*([cohesive_params] * coh_k), *(None for _ in extra_states))
        cst = (*coh_state, *extra_states)
        return cp, cst

    def step(
        self,
        load_scale: float,
        solver: SolverConfig | None = None,
        *,
        params: Any = None,
        cohesive_params: Any = None,
        dirichlet_values: Any = None,
        neumann_values: Any = None,
    ) -> CrackStepResult:
        """Equilibrate at ``load_scale`` and advance cohesive crack surface if warranted."""
        cfg = self._default_solver_config() if solver is None else solver
        step_start_space = self._space
        step_start_bulk_state = self.bulk_state

        cp_in, cst_in = self._pack_contrib_args(
            cohesive_params, self.cohesive_state, self._extra_contrib_states
        )
        sol_eq = self._problem.solve(
            cfg,
            params=params,
            contrib_params=cp_in,
            u0=self.u_flat,
            load_scale=load_scale,
            state=step_start_bulk_state,
            contrib_states=cst_in,
            dirichlet_values=dirichlet_values,
            neumann_values=neumann_values,
        )
        coh_k = len(self._cohesive_contrib.to_batch_contributions())
        coh_state_trial = tuple(sol_eq.contrib_states[:coh_k])
        extra_states_trial = tuple(sol_eq.contrib_states[coh_k:])

        metrics = evaluate_crack_front_metrics(
            self._space,
            self.physics,
            self._crack,
            self._cohesive_contrib,
            sol_eq.u_flat,
            bulk_state=sol_eq.state,
            cohesive_state=coh_state_trial,
            propagation=self.propagation,
            params=params,
            cohesive_params=cohesive_params,
        )
        initial_metrics = metrics
        n_ext = 0

        while metrics.should_propagate and n_ext < self.propagation.max_extensions_per_step:
            if isinstance(self._crack, EvolvingCrack2D):
                crack_next: EvolvingCrack2D | EvolvingCrack3D = self._crack.advance(
                    float(metrics.proposed_advance),
                    direction=metrics.propagation_direction,
                    delta_a_start=float(metrics.proposed_advance_start),
                    direction_start=metrics.propagation_direction_start,
                )
            else:
                crack_next = self._crack.advance(metrics.proposed_advance)

            if crack_next is self._crack:
                break

            old_space = self._space
            old_coh = self._cohesive_contrib
            old_extras = self._extra_contributions
            new_space, new_coh, new_extras, new_prob = self._build_crack_state_objects(crack_next)
            if new_coh.n_active_quadrature_points < 1 or new_space.n_enr_dofs < 1:
                break

            # Project pre-step committed bulk history onto new_space and equilibrium cohesive
            # history onto new_coh (preserving wake damage, virgin 0.0 on newly extended crack).
            if self.physics.is_stateful and step_start_bulk_state is not None:
                proj_bulk_state = transfer_xfem_state(
                    step_start_bulk_state,
                    step_start_space,
                    new_space,
                    self.physics,
                    params=params,
                    bound_preserving=True,
                )
            else:
                proj_bulk_state = None

            proj_coh_state = transfer_xfem_cohesive_state(
                coh_state_trial,
                old_coh,
                new_coh,
                params=cohesive_params,
                bound_preserving=True,
            )

            # Project any extra stateful contributions if present
            new_extra_states_list: list[Any] = []
            if old_extras and extra_states_trial:
                off_e = 0
                for old_ec, new_ec in zip(old_extras, new_extras):
                    cnt_old = (
                        len(old_ec.to_batch_contributions())  # type: ignore[attr-defined]
                        if hasattr(old_ec, "to_batch_contributions")
                        else 1
                    )
                    cnt_new = (
                        len(new_ec.to_batch_contributions())  # type: ignore[attr-defined]
                        if hasattr(new_ec, "to_batch_contributions")
                        else 1
                    )
                    sub_old_st = extra_states_trial[off_e : off_e + cnt_old]
                    off_e += cnt_old
                    if hasattr(new_ec, "project_state_from"):
                        proj_ec = new_ec.project_state_from(old_ec, sub_old_st)  # type: ignore[attr-defined]
                        new_extra_states_list.extend(proj_ec)
                    elif hasattr(new_ec, "to_batch_contributions"):
                        for sc_ec in new_ec.to_batch_contributions():  # type: ignore[attr-defined]
                            new_extra_states_list.append(
                                sc_ec.init_state() if sc_ec.is_stateful else None
                            )
                    else:
                        new_extra_states_list.append(
                            sub_old_st[0]
                            if len(sub_old_st) == 1
                            else (new_ec.init_state() if new_ec.is_stateful else None)
                        )
                    del cnt_new
            proj_extra_states = tuple(new_extra_states_list)

            u0_new = transfer_xfem_displacement(sol_eq.u_flat, old_space, new_space)

            self._crack = crack_next
            self._space = new_space
            self._cohesive_contrib = new_coh
            self._extra_contributions = new_extras
            self._problem = new_prob

            cp_ext, cst_ext = self._pack_contrib_args(
                cohesive_params, proj_coh_state, proj_extra_states
            )
            sol_eq = self._problem.solve(
                cfg,
                params=params,
                contrib_params=cp_ext,
                u0=u0_new,
                load_scale=load_scale,
                state=proj_bulk_state,
                contrib_states=cst_ext,
                dirichlet_values=dirichlet_values,
                neumann_values=neumann_values,
            )
            if not bool(sol_eq.solver_info.converged):
                fallback_cfg = SolverConfig(
                    method=cfg.method,
                    preconditioner=cfg.preconditioner,
                    operator=cfg.operator,
                    rtol=cfg.rtol,
                    atol=cfg.atol,
                    max_iter=cfg.max_iter,
                    gmres_restart=cfg.gmres_restart,
                    nonlinear_method=cfg.nonlinear_method,
                    nonlinear_max_iter=max(int(cfg.nonlinear_max_iter), 60),
                    nonlinear_rtol=cfg.nonlinear_rtol,
                    nonlinear_atol=cfg.nonlinear_atol,
                    line_search=True,
                    line_search_c=cfg.line_search_c,
                    line_search_max_steps=max(int(cfg.line_search_max_steps), 20),
                )
                u0_std_only = u0_new.at[self._space.n_std_dofs :].set(0.0)
                sol_retry = self._problem.solve(
                    fallback_cfg,
                    params=params,
                    contrib_params=cp_ext,
                    u0=u0_std_only,
                    load_scale=load_scale,
                    state=proj_bulk_state,
                    contrib_states=cst_ext,
                    dirichlet_values=dirichlet_values,
                    neumann_values=neumann_values,
                )
                if bool(sol_retry.solver_info.converged) or float(sol_retry.residual_norm) < float(
                    sol_eq.residual_norm
                ):
                    sol_eq = sol_retry

            coh_k_new = len(self._cohesive_contrib.to_batch_contributions())
            coh_state_trial = tuple(sol_eq.contrib_states[:coh_k_new])
            extra_states_trial = tuple(sol_eq.contrib_states[coh_k_new:])
            n_ext += 1

            metrics = evaluate_crack_front_metrics(
                self._space,
                self.physics,
                self._crack,
                self._cohesive_contrib,
                sol_eq.u_flat,
                bulk_state=sol_eq.state,
                cohesive_state=coh_state_trial,
                propagation=self.propagation,
                params=params,
                cohesive_params=cohesive_params,
            )

        self.bulk_state = sol_eq.state
        self.cohesive_state = coh_state_trial
        self._extra_contrib_states = extra_states_trial
        self.u_flat = sol_eq.u_flat

        result = CrackStepResult(
            load_scale=float(load_scale),
            solution=sol_eq,
            crack=self._crack,
            metrics=metrics,
            n_extensions=n_ext,
            crack_extended=(n_ext > 0),
            initial_metrics=initial_metrics,
        )
        self.step_history.append(result)
        return result

    def solve_load_steps(
        self,
        load_scales: Sequence[float] | np.ndarray,
        solver: SolverConfig | None = None,
        **kwargs: Any,
    ) -> list[CrackStepResult]:
        """Execute a sequence of load steps, advancing the cohesive crack when triggered."""
        return [self.step(float(s), solver=solver, **kwargs) for s in load_scales]
