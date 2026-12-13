"""Fiber, tow, hexagonal close-packed bundle, and crossed-fiber mesh generators."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from ..mesh.mesh import Mesh
from ..reference.elements import CellType


@dataclass(frozen=True)
class FiberBundleMesh:
    """Container pairing an interval ``Mesh`` with per-vertex fiber metadata for contact & BCs.

    Attributes
    ----------
    mesh : Mesh
        ``CellType.INTERVAL`` (``degree=1``) mesh in 1D, 2D, or 3D.
    fiber_ids : np.ndarray of shape ``(V,)``, int32
        Unique fiber index for each vertex (used by ``adjacency_block`` self-contact exclusion).
    diameters : np.ndarray of shape ``(V,)``, float64
        Cross-sectional fiber diameter at each vertex.
    bundle_ids : np.ndarray of shape ``(V,)``, int32
        Tow/bundle group index for each vertex.
    """

    mesh: Mesh
    fiber_ids: np.ndarray
    diameters: np.ndarray
    bundle_ids: np.ndarray

    def __post_init__(self) -> None:
        n_v = self.mesh.n_vertices
        fids = np.asarray(self.fiber_ids, dtype=np.int32)
        diams = np.asarray(self.diameters, dtype=np.float64)
        bids = np.asarray(self.bundle_ids, dtype=np.int32)
        if fids.shape != (n_v,):
            raise ValueError(f"fiber_ids must have shape ({n_v},), got {fids.shape}.")
        if diams.shape != (n_v,):
            raise ValueError(f"diameters must have shape ({n_v},), got {diams.shape}.")
        if bids.shape != (n_v,):
            raise ValueError(f"bundle_ids must have shape ({n_v},), got {bids.shape}.")
        if np.any(diams <= 0.0):
            raise ValueError("All vertex fiber diameters must be strictly positive.")
        object.__setattr__(self, "fiber_ids", fids)
        object.__setattr__(self, "diameters", diams)
        object.__setattr__(self, "bundle_ids", bids)

    @property
    def n_fibers(self) -> int:
        return int(np.unique(self.fiber_ids).size)

    @property
    def n_bundles(self) -> int:
        return int(np.unique(self.bundle_ids).size)

    @property
    def cell_fiber_ids(self) -> np.ndarray:
        return self.fiber_ids[self.mesh.cells[:, 0]]

    @property
    def cell_bundle_ids(self) -> np.ndarray:
        return self.bundle_ids[self.mesh.cells[:, 0]]


def hex_pack(
    radius_or_layers: float | Sequence[int],
    pitch: float,
    *,
    center: Sequence[float] = (0.0, 0.0),
    rotation: float = 0.0,
) -> np.ndarray:
    """Generate 2D hexagonal close-packed cross-section coordinates of shape ``(N_fibers, 2)``.

    Parameters
    ----------
    radius_or_layers : float or Sequence[int]
        Either a circular envelope radius ``R >= 0`` (including all hexagonal lattice
        sites within distance ``R`` of the center, e.g. ``R = pitch`` yields 7 fibers
        and ``R = 2 * pitch`` yields 19 fibers) or an explicit list of row counts
        (e.g. ``[2, 3, 2]`` or ``[3, 4, 5, 4, 3]``).
    pitch : float
        Center-to-center nearest-neighbor spacing ``d > 0``.
    center : (2,) sequence of float, default ``(0.0, 0.0)``
        2D translation applied to the packed cross-section centers.
    rotation : float, default ``0.0``
        In-plane counter-clockwise rotation angle in radians.
    """
    d = float(pitch)
    if d <= 0.0:
        raise ValueError(f"hex_pack pitch must be positive, got {pitch}.")
    ctr = np.asarray(center, dtype=np.float64)
    if ctr.shape != (2,):
        raise ValueError(f"center must have shape (2,), got {ctr.shape}.")

    dy = 0.5 * math.sqrt(3.0) * d

    if isinstance(radius_or_layers, (list, tuple, np.ndarray)):
        layers = [int(n) for n in radius_or_layers]
        if not layers or any(n <= 0 for n in layers):
            raise ValueError("Layer counts in hex_pack must be non-empty positive integers.")
        rows: list[list[float]] = []
        y0 = -0.5 * (len(layers) - 1) * dy
        for row_idx, n_in_row in enumerate(layers):
            y = y0 + row_idx * dy
            x0 = -0.5 * (n_in_row - 1) * d
            for k in range(n_in_row):
                rows.append([x0 + k * d, y])
        coords = np.asarray(rows, dtype=np.float64)
        coords = coords - np.mean(coords, axis=0, keepdims=True)
    else:
        R = float(radius_or_layers)
        if R < 0.0:
            raise ValueError(f"hex_pack radius must be >= 0, got {R}.")
        j_max = int(math.floor((R + 1e-12) / dy))
        r2_tol = (R + 1e-12) ** 2
        pts: list[list[float]] = []
        for j in range(-j_max, j_max + 1):
            y = j * dy
            x_offset = 0.5 * d if (j % 2 != 0) else 0.0
            k_max = int(math.floor((R + 1e-12) / d)) + 1
            for k in range(-k_max, k_max + 1):
                x = k * d + x_offset
                if x * x + y * y <= r2_tol:
                    pts.append([x, y])
        coords = np.asarray(pts, dtype=np.float64)

    if rotation != 0.0:
        c = math.cos(float(rotation))
        s = math.sin(float(rotation))
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        coords = coords @ rot.T

    return coords + ctr[None, :]


def _build_single_fiber_arrays(
    n_elements: int,
    x0: Sequence[float] | np.ndarray,
    x1: Sequence[float] | np.ndarray,
    *,
    vertex_offset: int = 0,
    x_shift: np.ndarray | None = None,
    y_shift: np.ndarray | None = None,
    z_shift: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n_el = int(n_elements)
    if n_el < 1:
        raise ValueError(f"n_elements must be >= 1, got {n_elements}.")
    p0 = np.asarray(x0, dtype=np.float64).reshape(-1)
    p1 = np.asarray(x1, dtype=np.float64).reshape(-1)
    if p0.shape != p1.shape or p0.shape[0] not in (1, 2, 3):
        raise ValueError(
            f"Fiber endpoints x0 {p0.shape} and x1 {p1.shape} must have matching dimension in (1, 2, 3)."
        )
    dim = p0.shape[0]
    t = np.linspace(0.0, 1.0, n_el + 1, dtype=np.float64)[:, None]
    verts = (1.0 - t) * p0[None, :] + t * p1[None, :]

    shifts = (x_shift, y_shift, z_shift)
    for d_idx in range(dim):
        sh = shifts[d_idx]
        if sh is not None:
            sh_arr = np.asarray(sh, dtype=np.float64).reshape(-1)
            if sh_arr.shape != (n_el + 1,):
                raise ValueError(
                    f"Shift along axis {d_idx} must have shape ({n_el + 1},), got {sh_arr.shape}."
                )
            verts[:, d_idx] = verts[:, d_idx] + sh_arr

    idx = np.arange(n_el, dtype=np.int32) + int(vertex_offset)
    cells = np.stack([idx, idx + 1], axis=1)
    return verts, cells


def create_straight_fiber(
    n_elements: int,
    x0: Sequence[float] | np.ndarray,
    x1: Sequence[float] | np.ndarray,
    *,
    diameter: float = 0.1,
    fiber_id: int = 0,
    bundle_id: int = 0,
    x_shift: np.ndarray | None = None,
    y_shift: np.ndarray | None = None,
    z_shift: np.ndarray | None = None,
) -> FiberBundleMesh:
    """Create a single straight (or transversely shifted) fiber ``FiberBundleMesh``."""
    verts, cells = _build_single_fiber_arrays(
        n_elements,
        x0,
        x1,
        vertex_offset=0,
        x_shift=x_shift,
        y_shift=y_shift,
        z_shift=z_shift,
    )
    n_v = verts.shape[0]
    n_c = cells.shape[0]
    fid = int(fiber_id)
    bid = int(bundle_id)
    mesh = Mesh(
        vertices=verts,
        cells=cells,
        cell_type=CellType.INTERVAL,
        degree=1,
        cell_tags=np.full(n_c, fid, dtype=np.int32),
    )
    return FiberBundleMesh(
        mesh=mesh,
        fiber_ids=np.full(n_v, fid, dtype=np.int32),
        diameters=np.full(n_v, float(diameter), dtype=np.float64),
        bundle_ids=np.full(n_v, bid, dtype=np.int32),
    )


def _extract_fiber_shift(shifts: Any, fiber_idx: int) -> np.ndarray | None:
    if shifts is None:
        return None
    if isinstance(shifts, np.ndarray) and shifts.ndim == 1:
        return shifts
    return np.asarray(shifts[fiber_idx], dtype=np.float64)


def create_fiber_bundle(
    n_elements: int | Sequence[int] | np.ndarray,
    x0_list: Sequence[Sequence[float]] | np.ndarray,
    x1_list: Sequence[Sequence[float]] | np.ndarray,
    *,
    diameters: float | Sequence[float] | np.ndarray = 0.1,
    bundle_ids: int | Sequence[int] | np.ndarray = 0,
    x_shifts: Any = None,
    y_shifts: Any = None,
    z_shifts: Any = None,
) -> FiberBundleMesh:
    """Construct a multi-fiber ``FiberBundleMesh`` from per-fiber start/end points."""
    X0 = np.asarray(x0_list, dtype=np.float64)
    X1 = np.asarray(x1_list, dtype=np.float64)
    if X0.ndim != 2 or X0.shape != X1.shape or X0.shape[0] < 1:
        raise ValueError(
            f"x0_list and x1_list must have matching (N_fibers, D) shape with N_fibers >= 1, "
            f"got {X0.shape} vs {X1.shape}."
        )
    n_fibers = X0.shape[0]

    if isinstance(n_elements, (int, np.integer)):
        n_el_list = [int(n_elements)] * n_fibers
    else:
        n_el_list = [int(n) for n in n_elements]
        if len(n_el_list) != n_fibers:
            raise ValueError(
                f"Expected {n_fibers} n_elements entries, got {len(n_el_list)}."
            )

    if isinstance(diameters, (int, float, np.number)):
        diam_per_fiber = [float(diameters)] * n_fibers
    else:
        diam_arr = np.asarray(diameters, dtype=np.float64).reshape(-1)
        if diam_arr.size == 1:
            diam_per_fiber = [float(diam_arr[0])] * n_fibers
        elif diam_arr.size == n_fibers:
            diam_per_fiber = [float(v) for v in diam_arr]
        else:
            raise ValueError(
                f"diameters must be scalar or length {n_fibers}, got shape {diam_arr.shape}."
            )

    if isinstance(bundle_ids, (int, np.integer)):
        bid_per_fiber = [int(bundle_ids)] * n_fibers
    else:
        bid_arr = np.asarray(bundle_ids, dtype=np.int32).reshape(-1)
        if bid_arr.size == 1:
            bid_per_fiber = [int(bid_arr[0])] * n_fibers
        elif bid_arr.size == n_fibers:
            bid_per_fiber = [int(v) for v in bid_arr]
        else:
            raise ValueError(
                f"bundle_ids must be scalar or length {n_fibers}, got shape {bid_arr.shape}."
            )

    vert_blocks: list[np.ndarray] = []
    cell_blocks: list[np.ndarray] = []
    fid_blocks: list[np.ndarray] = []
    diam_blocks: list[np.ndarray] = []
    bid_blocks: list[np.ndarray] = []
    ctag_blocks: list[np.ndarray] = []

    offset = 0
    for f_idx in range(n_fibers):
        v_i, c_i = _build_single_fiber_arrays(
            n_el_list[f_idx],
            X0[f_idx],
            X1[f_idx],
            vertex_offset=offset,
            x_shift=_extract_fiber_shift(x_shifts, f_idx),
            y_shift=_extract_fiber_shift(y_shifts, f_idx),
            z_shift=_extract_fiber_shift(z_shifts, f_idx),
        )
        nv_i = v_i.shape[0]
        nc_i = c_i.shape[0]
        vert_blocks.append(v_i)
        cell_blocks.append(c_i)
        fid_blocks.append(np.full(nv_i, f_idx, dtype=np.int32))
        diam_blocks.append(np.full(nv_i, diam_per_fiber[f_idx], dtype=np.float64))
        bid_blocks.append(np.full(nv_i, bid_per_fiber[f_idx], dtype=np.int32))
        ctag_blocks.append(np.full(nc_i, f_idx, dtype=np.int32))
        offset += nv_i

    mesh = Mesh(
        vertices=np.concatenate(vert_blocks, axis=0),
        cells=np.concatenate(cell_blocks, axis=0),
        cell_type=CellType.INTERVAL,
        degree=1,
        cell_tags=np.concatenate(ctag_blocks, axis=0),
    )
    return FiberBundleMesh(
        mesh=mesh,
        fiber_ids=np.concatenate(fid_blocks, axis=0),
        diameters=np.concatenate(diam_blocks, axis=0),
        bundle_ids=np.concatenate(bid_blocks, axis=0),
    )


def create_crossed_fibers(
    n_elements_per_fiber: int = 16,
    *,
    length: float = 2.0,
    diameter: float = 0.1,
    gap: float = 0.02,
    angle_deg: float = 90.0,
    n_per_tow: int = 1,
    tow_pitch: float | None = None,
) -> FiberBundleMesh:
    """Create two crossed 3D fibers (or parallel-ribbon tows) separated vertically by ``diameter + gap``.

    - Bottom tow (``bundle_id = 0``): oriented along ``+x`` at ``z = -0.5 * (diameter + gap)``.
    - Top tow (``bundle_id = 1``): rotated in-plane by ``angle_deg`` at ``z = +0.5 * (diameter + gap)``.
    """
    L = float(length)
    d = float(diameter)
    if L <= 0.0 or d <= 0.0:
        raise ValueError(f"length and diameter must be positive, got ({length}, {diameter}).")
    n_tow = int(n_per_tow)
    if n_tow < 1:
        raise ValueError(f"n_per_tow must be >= 1, got {n_per_tow}.")

    pitch = 1.15 * d if tow_pitch is None else float(tow_pitch)
    half_L = 0.5 * L
    z_off = 0.5 * (d + float(gap))

    ang = math.radians(float(angle_deg))
    dir_top = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
    lat_top = np.array([-math.sin(ang), math.cos(ang), 0.0], dtype=np.float64)

    lateral_offsets = (np.arange(n_tow, dtype=np.float64) - 0.5 * (n_tow - 1)) * pitch

    x0_list: list[np.ndarray] = []
    x1_list: list[np.ndarray] = []
    bids: list[int] = []

    # Bottom tow along +x
    for s in lateral_offsets:
        x0_list.append(np.array([-half_L, s, -z_off], dtype=np.float64))
        x1_list.append(np.array([half_L, s, -z_off], dtype=np.float64))
        bids.append(0)

    # Top tow rotated by angle_deg
    for s in lateral_offsets:
        ctr = s * lat_top + np.array([0.0, 0.0, z_off], dtype=np.float64)
        x0_list.append(ctr - half_L * dir_top)
        x1_list.append(ctr + half_L * dir_top)
        bids.append(1)

    return create_fiber_bundle(
        n_elements=int(n_elements_per_fiber),
        x0_list=x0_list,
        x1_list=x1_list,
        diameters=d,
        bundle_ids=bids,
    )
