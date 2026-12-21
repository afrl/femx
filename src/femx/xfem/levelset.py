"""Level-set geometry primitives and unfitted element classification in 1D, 2D, and 3D."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum
from typing import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ..mesh.mesh import Mesh


class ElementCutStatus(IntEnum):
    """Classification of mesh cells with respect to a level-set interface."""

    UNCUT_NEG = -1
    CUT = 0
    UNCUT_POS = 1
    TIP = 2


UNCUT_NEG = int(ElementCutStatus.UNCUT_NEG)
CUT = int(ElementCutStatus.CUT)
UNCUT_POS = int(ElementCutStatus.UNCUT_POS)
TIP = int(ElementCutStatus.TIP)


def _as_points_jax(x: np.ndarray | jax.Array) -> tuple[jax.Array, bool]:
    arr = jnp.asarray(x, dtype=jnp.float64)
    if arr.ndim == 1:
        return arr[None, :], True
    return arr, False


class LevelSetGeometry(ABC):
    """Abstract signed-distance / level-set geometry $\\phi(\\mathbf{x})$ in 1D, 2D, or 3D."""

    is_curved: bool = False

    @abstractmethod
    def evaluate(self, x: np.ndarray | jax.Array) -> jax.Array:
        """Evaluate level-set scalar $\\phi(\\mathbf{x})$ at coordinates ``(..., D)``."""

    @abstractmethod
    def gradient(self, x: np.ndarray | jax.Array) -> jax.Array:
        """Evaluate spatial gradient $\\nabla \\phi(\\mathbf{x})$ of shape ``(..., D)``."""

    def evaluate_host(self, x: np.ndarray) -> np.ndarray:
        """Fast vectorized host NumPy evaluation of $\\phi(\\mathbf{x})$."""
        arr = np.asarray(x, dtype=np.float64)
        jitted = getattr(self, "_cached_host_eval_jit", None)
        if jitted is None:
            jitted = jax.jit(self.evaluate)
            object.__setattr__(self, "_cached_host_eval_jit", jitted)
        return np.asarray(jitted(jnp.asarray(arr, dtype=jnp.float64)), dtype=np.float64)

    def unit_normal(self, x: np.ndarray | jax.Array, eps: float = 1e-15) -> jax.Array:
        """Evaluate unit normal $\\nabla \\phi / \\|\\nabla \\phi\\|_2$ pointing from $\\Omega^-$ to $\\Omega^+$."""
        g = self.gradient(x)
        nrm = jnp.linalg.norm(g, axis=-1, keepdims=True)
        safe = jnp.where(nrm > eps, nrm, 1.0)
        return g / safe


class HyperplaneLevelSet(LevelSetGeometry):
    """Planar interface $\\phi(\\mathbf{x}) = (\\mathbf{x} - \\mathbf{x}_0) \\cdot \\hat{\\mathbf{n}}$ in 1D, 2D, or 3D."""

    is_curved: bool = False

    def __init__(
        self,
        point: float | Sequence[float] | np.ndarray | jax.Array,
        normal: float | Sequence[float] | np.ndarray | jax.Array,
    ) -> None:
        p = np.atleast_1d(np.asarray(point, dtype=np.float64)).ravel()
        n = np.atleast_1d(np.asarray(normal, dtype=np.float64)).ravel()
        if p.shape != n.shape or p.size not in (1, 2, 3):
            raise ValueError(
                f"point {p.shape} and normal {n.shape} must share dimension D in {{1, 2, 3}}."
            )
        n_norm = float(np.linalg.norm(n))
        if n_norm <= 0.0:
            raise ValueError("HyperplaneLevelSet normal vector must be non-zero.")
        self.dim: int = int(p.size)
        self.point_np: np.ndarray = p.copy()
        self.normal_np: np.ndarray = (n / n_norm).copy()
        self._point_jax: jax.Array = jnp.asarray(self.point_np, dtype=jnp.float64)
        self._normal_jax: jax.Array = jnp.asarray(self.normal_np, dtype=jnp.float64)

    def evaluate(self, x: np.ndarray | jax.Array) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.float64)
        if arr.ndim == 1 and arr.shape[0] != self.dim and self.dim == 1:
            arr = arr[:, None]
        diff = arr - self._point_jax
        return jnp.sum(diff * self._normal_jax, axis=-1)

    def evaluate_host(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1 and arr.shape[0] != self.dim and self.dim == 1:
            arr = arr[:, None]
        return np.sum((arr - self.point_np) * self.normal_np, axis=-1)

    def gradient(self, x: np.ndarray | jax.Array) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.float64)
        if arr.ndim == 1 and arr.shape[0] != self.dim and self.dim == 1:
            arr = arr[:, None]
        lead = arr.shape[:-1]
        return jnp.broadcast_to(self._normal_jax, (*lead, self.dim))


class SphereLevelSet(LevelSetGeometry):
    """Spherical / circular / interval inclusion $\\phi(\\mathbf{x}) = \\|\\mathbf{x} - \\mathbf{c}\\|_2 - R$."""

    is_curved: bool = True

    def __init__(
        self,
        center: float | Sequence[float] | np.ndarray | jax.Array,
        radius: float,
    ) -> None:
        c = np.atleast_1d(np.asarray(center, dtype=np.float64)).ravel()
        r = float(radius)
        if c.size not in (1, 2, 3):
            raise ValueError(f"center must have dimension D in {{1, 2, 3}}, got {c.shape}.")
        if r <= 0.0:
            raise ValueError(f"SphereLevelSet radius must be > 0, got {radius}.")
        self.dim: int = int(c.size)
        self.center_np: np.ndarray = c.copy()
        self.radius: float = r
        self._center_jax: jax.Array = jnp.asarray(self.center_np, dtype=jnp.float64)
        self._radius_jax: jax.Array = jnp.asarray(r, dtype=jnp.float64)

    def evaluate(self, x: np.ndarray | jax.Array) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.float64)
        if arr.ndim == 1 and arr.shape[0] != self.dim and self.dim == 1:
            arr = arr[:, None]
        diff = arr - self._center_jax
        dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1))
        return dist - self._radius_jax

    def evaluate_host(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1 and arr.shape[0] != self.dim and self.dim == 1:
            arr = arr[:, None]
        diff = arr - self.center_np
        return np.sqrt(np.sum(diff * diff, axis=-1)) - self.radius

    def gradient(self, x: np.ndarray | jax.Array) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.float64)
        if arr.ndim == 1 and arr.shape[0] != self.dim and self.dim == 1:
            arr = arr[:, None]
        diff = arr - self._center_jax
        dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1, keepdims=True))
        fallback = jnp.zeros_like(diff).at[..., 0].set(1.0)
        return jnp.where(dist > 1e-15, diff / jnp.where(dist > 1e-15, dist, 1.0), fallback)


class CrackLevelSet(LevelSetGeometry):
    """Open crack geometry defined by normal signed distance $\\phi$ and front coordinate $\\psi$.

    Convention:
    - $\\phi(\\mathbf{x}) = (\\mathbf{x} - \\mathbf{x}_{\\text{tip}}) \\cdot \\hat{\\mathbf{e}}_2$: signed distance normal to crack plane.
    - $\\psi(\\mathbf{x}) = (\\mathbf{x} - \\mathbf{x}_{\\text{tip}}) \\cdot \\hat{\\mathbf{e}}_1$ (or ``tip_or_front_fn(x)``):
      signed distance in the crack propagation direction ($\\psi < 0$ behind the tip on the crack
      faces, $\\psi > 0$ ahead of the crack tip/front).
    - Orthonormal triad $(\\hat{\\mathbf{e}}_1, \\hat{\\mathbf{e}}_2, \\hat{\\mathbf{e}}_3)$ with
      $\\hat{\\mathbf{e}}_1$ = propagation tangent, $\\hat{\\mathbf{e}}_2$ = crack-plane unit normal,
      and $\\hat{\\mathbf{e}}_3 = \\hat{\\mathbf{e}}_1 \\times \\hat{\\mathbf{e}}_2$ in 3D.
    """

    is_curved: bool = False

    def __init__(
        self,
        point: Sequence[float] | np.ndarray | jax.Array,
        normal: Sequence[float] | np.ndarray | jax.Array,
        tangent: Sequence[float] | np.ndarray | jax.Array,
        *,
        tip_or_front_fn: Callable[[jax.Array], jax.Array] | None = None,
    ) -> None:
        p = np.atleast_1d(np.asarray(point, dtype=np.float64)).ravel()
        n = np.atleast_1d(np.asarray(normal, dtype=np.float64)).ravel()
        t = np.atleast_1d(np.asarray(tangent, dtype=np.float64)).ravel()
        if p.shape != n.shape or p.shape != t.shape or p.size not in (2, 3):
            raise ValueError(
                "CrackLevelSet requires point, normal, and tangent with matching dim in {2, 3}."
            )
        n_norm = float(np.linalg.norm(n))
        if n_norm <= 0.0:
            raise ValueError("CrackLevelSet normal must be non-zero.")
        e2 = n / n_norm
        t_proj = t - float(np.dot(t, e2)) * e2
        t_norm = float(np.linalg.norm(t_proj))
        if t_norm <= 1e-14:
            raise ValueError("CrackLevelSet tangent must not be parallel to normal.")
        e1 = t_proj / t_norm

        self.dim: int = int(p.size)
        self.point_np: np.ndarray = p.copy()
        self.e1_np: np.ndarray = e1.copy()
        self.e2_np: np.ndarray = e2.copy()
        if self.dim == 3:
            self.e3_np: np.ndarray = np.cross(e1, e2)
        else:
            self.e3_np = np.zeros((2,), dtype=np.float64)

        self._point_jax = jnp.asarray(self.point_np, dtype=jnp.float64)
        self._e1_jax = jnp.asarray(self.e1_np, dtype=jnp.float64)
        self._e2_jax = jnp.asarray(self.e2_np, dtype=jnp.float64)
        self._e3_jax = jnp.asarray(self.e3_np, dtype=jnp.float64)
        self.tip_or_front_fn = tip_or_front_fn
        if tip_or_front_fn is not None:
            self.is_curved = True

    def evaluate(self, x: np.ndarray | jax.Array) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.float64)
        return jnp.sum((arr - self._point_jax) * self._e2_jax, axis=-1)

    def evaluate_host(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        return np.sum((arr - self.point_np) * self.e2_np, axis=-1)

    def evaluate_front_host(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if self.tip_or_front_fn is None:
            return np.sum((arr - self.point_np) * self.e1_np, axis=-1)
        return np.asarray(self.evaluate_front(arr), dtype=np.float64)

    def gradient(self, x: np.ndarray | jax.Array) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.float64)
        return jnp.broadcast_to(self._e2_jax, arr.shape)

    def evaluate_front(self, x: np.ndarray | jax.Array) -> jax.Array:
        """Evaluate front signed coordinate $\\psi(\\mathbf{x})$ ($\\psi \\le 0$ on open crack)."""
        arr = jnp.asarray(x, dtype=jnp.float64)
        if self.tip_or_front_fn is not None:
            orig_shape = arr.shape[:-1]
            flat = arr.reshape(-1, self.dim)
            vals = jnp.asarray(self.tip_or_front_fn(flat), dtype=jnp.float64)
            return vals.reshape(orig_shape)
        return jnp.sum((arr - self._point_jax) * self._e1_jax, axis=-1)

    def gradient_front(self, x: np.ndarray | jax.Array) -> jax.Array:
        """Evaluate spatial gradient $\\nabla \\psi(\\mathbf{x})$ of shape ``(..., D)``."""
        arr = jnp.asarray(x, dtype=jnp.float64)
        if self.tip_or_front_fn is not None:
            orig_shape = arr.shape
            flat = arr.reshape(-1, self.dim)
            fn = self.tip_or_front_fn
            g_flat = jax.vmap(jax.grad(lambda pt: jnp.squeeze(jnp.asarray(fn(pt[None, :])))))(flat)
            return g_flat.reshape(orig_shape)
        return jnp.broadcast_to(self._e1_jax, arr.shape)

    def local_triad(
        self, x: np.ndarray | jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return orthonormal crack-front basis ``(e1, e2, e3)`` at ``x``."""
        arr = jnp.asarray(x, dtype=jnp.float64)
        e2 = self.unit_normal(arr)
        g_psi = self.gradient_front(arr)
        t_proj = g_psi - jnp.sum(g_psi * e2, axis=-1, keepdims=True) * e2
        t_nrm = jnp.linalg.norm(t_proj, axis=-1, keepdims=True)
        e1 = jnp.where(
            t_nrm > 1e-14,
            t_proj / jnp.where(t_nrm > 1e-14, t_nrm, 1.0),
            jnp.broadcast_to(self._e1_jax, arr.shape),
        )
        if self.dim == 3:
            e3 = jnp.cross(e1, e2)
        else:
            e3 = jnp.zeros_like(e1)
        return e1, e2, e3

    def polar_coordinates(
        self, x: np.ndarray | jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Return crack-tip polar coordinates ``(r, theta)`` in ``[0, inf) x [-pi, pi]``."""
        phi = self.evaluate(x)
        psi = self.evaluate_front(x)
        r = jnp.sqrt(psi * psi + phi * phi)
        theta = jnp.arctan2(phi, psi)
        return r, theta


class AnalyticalLevelSet(LevelSetGeometry):
    """User-defined level-set $\\phi(\\mathbf{x})$ with optional analytical or JAX AD gradient."""

    is_curved: bool = True

    def __init__(
        self,
        fn: Callable[[jax.Array], jax.Array],
        grad_fn: Callable[[jax.Array], jax.Array] | None = None,
        *,
        is_curved: bool = True,
    ) -> None:
        self.fn = fn
        self.grad_fn = grad_fn
        self.is_curved = bool(is_curved)

    def _eval_single(self, pt: jax.Array) -> jax.Array:
        val = jnp.asarray(self.fn(pt[None, :]), dtype=jnp.float64)
        return jnp.squeeze(val)

    def evaluate(self, x: np.ndarray | jax.Array) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.float64)
        if arr.ndim == 1:
            val = jnp.asarray(self.fn(arr[None, :]), dtype=jnp.float64)
            return jnp.squeeze(val, axis=0) if val.shape[:1] == (1,) else val
        lead = arr.shape[:-1]
        dim = arr.shape[-1]
        flat = arr.reshape(-1, dim)
        raw = jnp.asarray(self.fn(flat), dtype=jnp.float64)
        if raw.ndim == 2 and raw.shape[1] == 1:
            raw = raw[:, 0]
        return raw.reshape(lead)

    def gradient(self, x: np.ndarray | jax.Array) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.float64)
        single = arr.ndim == 1
        pts = arr[None, :] if single else arr
        lead = pts.shape[:-1]
        dim = pts.shape[-1]
        flat = pts.reshape(-1, dim)
        if self.grad_fn is not None:
            g = jnp.asarray(self.grad_fn(flat), dtype=jnp.float64)
        else:
            jitted_g = getattr(self, "_cached_grad_vmap_jit", None)
            if jitted_g is None:
                jitted_g = jax.jit(jax.vmap(jax.grad(self._eval_single)))
                object.__setattr__(self, "_cached_grad_vmap_jit", jitted_g)
            g = jitted_g(flat)
        g = g.reshape((*lead, dim))
        return g[0] if single else g


@dataclass(frozen=True)
class ElementClassification:
    """Result of classifying mesh cells against a :class:`LevelSetGeometry`."""

    cell_status: np.ndarray
    nodal_phi: np.ndarray
    nodal_psi: np.ndarray | None
    vertex_h: np.ndarray

    @property
    def cut_indices(self) -> np.ndarray:
        return np.flatnonzero((self.cell_status == CUT) | (self.cell_status == TIP)).astype(
            np.int32
        )

    @property
    def tip_indices(self) -> np.ndarray:
        return np.flatnonzero(self.cell_status == TIP).astype(np.int32)

    @property
    def uncut_neg_indices(self) -> np.ndarray:
        return np.flatnonzero(self.cell_status == UNCUT_NEG).astype(np.int32)

    @property
    def uncut_pos_indices(self) -> np.ndarray:
        return np.flatnonzero(self.cell_status == UNCUT_POS).astype(np.int32)


def compute_vertex_length_scales(mesh: Mesh) -> np.ndarray:
    """Compute characteristic incident element diameter ``h_I`` for each mesh node."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    n_verts = verts.shape[0]
    h_vert = np.zeros((n_verts,), dtype=np.float64)
    counts = np.zeros((n_verts,), dtype=np.int32)

    for blk in mesh.cell_blocks:
        if blk.n_cells == 0:
            continue
        n_corners = blk.cell_type.n_vertices
        c_coords = verts[blk.cells[:, :n_corners]]  # (E_b, N_c, D)
        bbox_span = np.max(c_coords, axis=1) - np.min(c_coords, axis=1)
        h_cell = np.linalg.norm(bbox_span, axis=-1)  # (E_b,)
        for a in range(blk.n_nodes_per_cell):
            np.add.at(h_vert, blk.cells[:, a], h_cell)
            np.add.at(counts, blk.cells[:, a], 1)

    positive = counts > 0
    if np.any(positive):
        h_vert[positive] /= counts[positive]
        fallback = float(np.median(h_vert[positive]))
        h_vert[~positive] = fallback if fallback > 0.0 else 1.0
    else:
        h_vert[:] = 1.0
    return h_vert


def classify_elements(
    mesh: Mesh,
    level_set: LevelSetGeometry,
    snap_tol: float = 1e-12,
) -> ElementClassification:
    """Classify mesh elements into ``UNCUT_NEG (-1)``, ``CUT (0)``, ``UNCUT_POS (+1)``, or ``TIP (2)``.

    Snaps nodal level-set values satisfying ``|phi_I| <= snap_tol * h_I`` to ``+0.0``
    (treated consistently as the non-negative side ``phi >= 0`` unless paired with
    strictly negative corners) so grazing intersections never create inverted or
    zero-volume sub-simplices.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    h_vert = compute_vertex_length_scales(mesh)

    phi_raw = level_set.evaluate_host(verts).ravel()
    snap_mask = np.abs(phi_raw) <= float(snap_tol) * h_vert
    nodal_phi = np.where(snap_mask, 0.0, phi_raw)

    is_crack = isinstance(level_set, CrackLevelSet)
    nodal_psi: np.ndarray | None = None
    if is_crack:
        assert isinstance(level_set, CrackLevelSet)
        psi_raw = level_set.evaluate_front_host(verts).ravel()
        psi_snap = np.abs(psi_raw) <= float(snap_tol) * h_vert
        nodal_psi = np.where(psi_snap, 0.0, psi_raw)

    n_total = mesh.n_cells
    status = np.empty((n_total,), dtype=np.int32)

    for b_idx, blk in enumerate(mesh.cell_blocks):
        s_off = mesh.block_offsets[b_idx]
        e_off = mesh.block_offsets[b_idx + 1]
        if blk.n_cells == 0:
            continue
        phi_e = nodal_phi[blk.cells]
        # Also sample cell centroid for curved level sets that may bulge into a cell
        n_corners = blk.cell_type.n_vertices
        centroids = np.mean(verts[blk.cells[:, :n_corners]], axis=1)
        phi_c = level_set.evaluate_host(centroids).ravel()
        h_c = np.mean(h_vert[blk.cells[:, :n_corners]], axis=1)
        phi_c = np.where(np.abs(phi_c) <= float(snap_tol) * h_c, 0.0, phi_c)

        phi_min = np.minimum(np.min(phi_e, axis=1), phi_c)
        phi_max = np.maximum(np.max(phi_e, axis=1), phi_c)

        has_neg = phi_min < 0.0
        has_pos = phi_max > 0.0
        # An element is cut iff it strictly straddles phi = 0 (both < 0 and > 0 values).
        # If min == 0 and max > 0 (interface grazes a vertex/edge/face from positive side),
        # it is UNCUT_POS; if max == 0 and min < 0, it is UNCUT_NEG.
        st_b = np.where(
            has_neg & has_pos,
            CUT,
            np.where(has_neg, UNCUT_NEG, UNCUT_POS),
        ).astype(np.int32)

        if is_crack and nodal_psi is not None:
            psi_e = nodal_psi[blk.cells]
            psi_c = level_set.evaluate_front_host(centroids).ravel()
            psi_c = np.where(np.abs(psi_c) <= float(snap_tol) * h_c, 0.0, psi_c)
            psi_min = np.minimum(np.min(psi_e, axis=1), psi_c)
            psi_max = np.maximum(np.max(psi_e, axis=1), psi_c)

            # Ahead of crack front (psi_min >= 0): crack does not cut the element!
            ahead_only = psi_min >= 0.0
            # Crack tip/front intersects element when phi straddles 0 AND psi straddles 0.
            straddles_front = (psi_min <= 0.0) & (psi_max >= 0.0) & (has_neg & has_pos)
            # Behind crack front (psi_max <= 0) and phi straddles 0 -> standard CUT.
            uncut_fallback = np.where(phi_c < 0.0, UNCUT_NEG, UNCUT_POS)
            st_b = np.where(
                straddles_front,
                TIP,
                np.where(ahead_only & (st_b == CUT), uncut_fallback, st_b),
            ).astype(np.int32)

        status[s_off:e_off] = st_b

    return ElementClassification(
        cell_status=status,
        nodal_phi=nodal_phi,
        nodal_psi=nodal_psi,
        vertex_h=h_vert,
    )
