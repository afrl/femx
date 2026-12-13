"""Pure-JAX 3D/2D spatial-hash contact search, smooth gap penalty laws, and Problem coupling."""

from __future__ import annotations

from collections.abc import Mapping
import ctypes
from functools import partial
import math
from typing import Any, Literal, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ..fem.assembly import ElementContribution
from ..fem.bcs import DirichletBC, NeumannBC
from ..fem.space import FunctionSpace
from ..mesh.mesh import Mesh
from ..physics.base import PhysicsModel
from ..problem import Problem, Solution, SolverConfig

ContactLawKind = Literal["linear", "piecewise_quadratic", "exponential", "smooth_penalty"]
_VALID_CONTACT_LAWS: tuple[str, ...] = (
    "linear",
    "piecewise_quadratic",
    "exponential",
    "smooth_penalty",
)

FORWARD_CELLS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    (1, 0, 0),
    (-1, 1, 0),
    (0, 1, 0),
    (1, 1, 0),
    (-1, -1, 1),
    (0, -1, 1),
    (1, -1, 1),
    (-1, 0, 1),
    (0, 0, 1),
    (1, 0, 1),
    (-1, 1, 1),
    (0, 1, 1),
    (1, 1, 1),
)


class ContactCapacityError(RuntimeError):
    """Raised when fixed-capacity spatial-hash cell or contact-pair buffers overflow."""


def get_cuda_hardware_info() -> dict[str, Any]:
    """Query CUDA device attributes via ``libcuda.so`` with safe fallback on CPU / non-CUDA hosts."""
    try:
        devices = jax.devices()
        if devices and str(devices[0].platform).lower() == "cpu":
            raise RuntimeError("JAX active platform is CPU")

        cuda = ctypes.CDLL("libcuda.so")
        if cuda.cuInit(0) != 0:
            raise RuntimeError("cuInit failed")
        dev = ctypes.c_int()
        if cuda.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            raise RuntimeError("cuDeviceGet failed")

        sm_count = ctypes.c_int()
        cuda.cuDeviceGetAttribute(ctypes.byref(sm_count), 16, dev)

        threads_per_sm = ctypes.c_int()
        cuda.cuDeviceGetAttribute(ctypes.byref(threads_per_sm), 39, dev)

        threads_per_block = ctypes.c_int()
        cuda.cuDeviceGetAttribute(ctypes.byref(threads_per_block), 1, dev)

        sms = max(1, int(sm_count.value))
        t_sm = max(256, int(threads_per_sm.value))
        concurrency = sms * t_sm
        cuda_cores_per_sm = 64
        return {
            "sm_count": sms,
            "max_threads_per_sm": t_sm,
            "max_threads_per_block": max(256, int(threads_per_block.value)),
            "hardware_concurrency": concurrency,
            "cuda_cores": sms * cuda_cores_per_sm,
            "source": "libcuda.so",
        }
    except Exception:
        devices = jax.devices()
        dev_kind = str(devices[0].device_kind).lower() if devices else "cpu"
        platform = str(devices[0].platform).lower() if devices else "cpu"
        if platform == "cpu":
            sms, t_sm, cores_per_sm = 8, 512, 64
        elif "a3000" in dev_kind or "rtx" in dev_kind:
            sms, t_sm, cores_per_sm = 32, 1536, 128
        elif "a100" in dev_kind:
            sms, t_sm, cores_per_sm = 108, 2048, 64
        elif "h100" in dev_kind:
            sms, t_sm, cores_per_sm = 132, 2048, 128
        else:
            sms, t_sm, cores_per_sm = 40, 1536, 64
        concurrency = sms * t_sm
        return {
            "sm_count": sms,
            "max_threads_per_sm": t_sm,
            "max_threads_per_block": 1024,
            "hardware_concurrency": concurrency,
            "cuda_cores": sms * cores_per_sm,
            "source": f"fallback_lookup ({dev_kind})",
        }


def compute_dynamic_batch_params(
    N: int,
    C_max: int,
    safe_vram_fraction: float = 0.6,
) -> tuple[int, int, dict[str, Any]]:
    """Compute node batch size ``n_batch`` and ``num_batches`` scaling cleanly with ``bytes_limit``.

    Scales proportionally on 6 GiB GPUs (including 45% VRAM test caps) without hardcoded
    multi-GiB subtractions, and handles CPU ``memory_stats() -> None`` cleanly.
    """
    hw_info = get_cuda_hardware_info()
    n_total = int(N)
    if n_total <= 0:
        return 1, 0, hw_info

    min_batch_size = max(1024, int(hw_info["hardware_concurrency"]))

    candidates_per_node = 14 * max(1, int(C_max))
    bytes_per_candidate = 32  # int32 + float64 transient candidate evaluation buffers
    bytes_per_node = max(1, candidates_per_node * bytes_per_candidate)

    devices = jax.devices()
    raw_stats = (
        devices[0].memory_stats()
        if (devices and hasattr(devices[0], "memory_stats"))
        else None
    )
    stats = raw_stats if isinstance(raw_stats, dict) else {}

    bytes_limit = int(stats.get("bytes_limit", 4 * 1024**3))
    bytes_in_use = int(stats.get("bytes_in_use", 0))
    free_bytes = max(128 * 1024**2, bytes_limit - bytes_in_use)

    frac = float(np.clip(safe_vram_fraction, 0.05, 0.95))
    avail_vram = max(64 * 1024**2, int(free_bytes * frac))
    # Proportional 25% reserve for hash grid & output compaction (never a fixed 2 GiB subtraction).
    vram_for_candidate_batches = max(48 * 1024**2, int(avail_vram * 0.75))

    max_batch_nodes = max(min_batch_size, int(vram_for_candidate_batches // bytes_per_node))
    n_batch = int(((max_batch_nodes + min_batch_size - 1) // min_batch_size) * min_batch_size)

    if n_batch >= n_total:
        return n_total, 1, hw_info
    num_batches = int((n_total + n_batch - 1) // n_batch)
    return n_batch, num_batches, hw_info


def raise_if_jax_hash_contact_capacity_exhausted(
    capacity: int,
    count: jax.Array | int,
    capacity_exhausted: jax.Array | bool,
) -> None:
    """Raise :class:`ContactCapacityError` if spatial-hash cell or contact buffers overflowed."""
    if bool(capacity_exhausted):
        raise ContactCapacityError(
            f"jax_hash contact search reached rigid_contact_max={int(capacity)} "
            f"with count={int(count)} (or cell capacity C_max overflowed). "
            f"Increase rigid_contact_max or cell_capacity_buffer."
        )


def _find_nonzero_length_dummy_contact_pair(points: np.ndarray | jax.Array) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    if n < 2:
        raise ValueError("Contact search requires at least 2 points.")
    dists_0 = np.linalg.norm(pts[1:] - pts[0], axis=-1)
    nz = np.flatnonzero(dists_0 > 0.0)
    if nz.size > 0:
        return np.array([0, int(nz[0]) + 1], dtype=np.int32)
    for i in range(1, n):
        dists_i = np.linalg.norm(pts[i + 1 :] - pts[i], axis=-1)
        nz_i = np.flatnonzero(dists_i > 0.0)
        if nz_i.size > 0:
            return np.array([i, i + 1 + int(nz_i[0])], dtype=np.int32)
    raise ValueError("Fixed-capacity contact requires at least one nonzero-length node pair.")


def pad_hash_cells(
    points: jax.Array | np.ndarray,
    query_radius: float,
    pad_size: int = 2,
    cell_capacity_buffer: float = 1.5,
) -> tuple[np.ndarray, int, int, int, int, int]:
    """Compute padded 3D spatial-hash grid bounds and per-cell particle capacity ``C_max``."""
    q_rad = float(query_radius)
    if q_rad <= 0.0:
        raise ValueError(f"query_radius must be positive, got {query_radius}.")

    points_np = np.asarray(points, dtype=np.float64)
    if points_np.ndim == 2 and points_np.shape[1] == 2:
        points_np = np.pad(points_np, ((0, 0), (0, 1)), mode="constant")
    if points_np.ndim != 2 or points_np.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 2) or (N, 3), got {points_np.shape}.")

    domain_min = points_np.min(axis=0) - q_rad * int(pad_size)
    domain_max = points_np.max(axis=0) + q_rad * int(pad_size)

    span = domain_max - domain_min
    n_xyz = (np.floor(span / q_rad) + 1).astype(np.int64)
    Nx, Ny, Nz = max(1, int(n_xyz[0])), max(1, int(n_xyz[1])), max(1, int(n_xyz[2]))
    total_cells = int(Nx * Ny * Nz)

    floored = np.floor((points_np - domain_min) / q_rad).astype(np.int64)
    floored = np.clip(floored, 0, np.array([Nx - 1, Ny - 1, Nz - 1], dtype=np.int64))
    hashes = floored[:, 0] + Nx * floored[:, 1] + (Nx * Ny) * floored[:, 2]
    _, counts = np.unique(hashes, return_counts=True)
    initial_max_per_cell = int(counts.max()) if counts.size > 0 else 0

    c_max = int(np.ceil(initial_max_per_cell * float(cell_capacity_buffer)))
    c_max = max(8, int(((c_max + 7) // 8) * 8))
    return domain_min, Nx, Ny, Nz, total_cells, c_max


@partial(
    jax.jit,
    static_argnames=(
        "Nx",
        "Ny",
        "Nz",
        "total_cells",
        "C_max",
        "adjacency_block",
        "n_batch",
        "num_batches",
    ),
)
def _jax_hash_contact_count_scanned_kernel(
    points: jax.Array,
    point_fiber_ids: jax.Array,
    point_radii: jax.Array,
    domain_min: jax.Array,
    search2radius_ratio: float,
    Nx: int,
    Ny: int,
    Nz: int,
    total_cells: int,
    C_max: int,
    adjacency_block: int,
    n_batch: int,
    num_batches: int,
) -> jax.Array:
    N = points.shape[0]
    forward_xyz = jnp.asarray(FORWARD_CELLS, dtype=jnp.int32)  # (14, 3)
    grid_dims = jnp.asarray([Nx, Ny, Nz], dtype=jnp.int32)

    query_radius = search2radius_ratio * 2.0 * jnp.max(point_radii)
    floored_points = jnp.floor((points - domain_min) / query_radius).astype(jnp.int32)
    floored_points = jnp.clip(floored_points, 0, grid_dims[None, :] - 1)
    hashed = (
        floored_points[:, 0]
        + Nx * floored_points[:, 1]
        + (Nx * Ny) * floored_points[:, 2]
    )

    sort_idx = jnp.argsort(hashed).astype(jnp.int32)
    sorted_hashed = hashed[sort_idx]

    all_cells = jnp.arange(total_cells, dtype=jnp.int32)
    cell_starts = jnp.searchsorted(sorted_hashed, all_cells, side="left")
    cell_ends = jnp.searchsorted(sorted_hashed, all_cells, side="right")

    sort_idx_padded = jnp.pad(sort_idx, (0, C_max), constant_values=-1)
    slot_idx = jnp.arange(C_max, dtype=jnp.int32)

    def get_particles_for_cell(c: jax.Array) -> jax.Array:
        start = cell_starts[c]
        cnt = cell_ends[c] - start
        slc = jax.lax.dynamic_slice(sort_idx_padded, (start,), (C_max,))
        return jnp.where(slot_idx < cnt, slc, -1)

    cell_particles = jax.vmap(get_particles_for_cell)(all_cells)  # (total_cells, C_max)
    is_own_cell = jnp.repeat(
        jnp.array([True] + [False] * 13, dtype=jnp.bool_), C_max
    )

    def scan_step(total_count_acc: jax.Array, batch_i: jax.Array) -> tuple[jax.Array, None]:
        batch_start = batch_i * n_batch
        node_indices = batch_start + jnp.arange(n_batch, dtype=jnp.int32)
        valid_query_mask = node_indices < N
        safe_node_indices = jnp.where(valid_query_mask, node_indices, 0)

        def check_contacts_for_node(i: jax.Array) -> jax.Array:
            nbr_xyz = floored_points[i][None, :] + forward_xyz  # (14, 3)
            in_bounds = jnp.all((nbr_xyz >= 0) & (nbr_xyz < grid_dims[None, :]), axis=-1)
            safe_xyz = jnp.clip(nbr_xyz, 0, grid_dims[None, :] - 1)
            target_cells = (
                safe_xyz[:, 0] + Nx * safe_xyz[:, 1] + (Nx * Ny) * safe_xyz[:, 2]
            )
            candidates = cell_particles[target_cells].reshape(-1)
            cell_ok = jnp.repeat(in_bounds, C_max)

            safe_cand = jnp.maximum(candidates, 0)
            symmetry_ok = jnp.where(is_own_cell, candidates > i, candidates != i)

            diff = points[i] - points[safe_cand]
            dist_sq = jnp.sum(diff * diff, axis=-1)
            thresholds = search2radius_ratio * (point_radii[i] + point_radii[safe_cand])

            return (
                cell_ok
                & (candidates >= 0)
                & symmetry_ok
                & (dist_sq <= thresholds * thresholds)
                & (
                    (point_fiber_ids[i] != point_fiber_ids[safe_cand])
                    | (jnp.abs(safe_cand - i) > adjacency_block)
                )
            )

        is_valid_batch = jax.vmap(check_contacts_for_node)(safe_node_indices)
        valid_flat = is_valid_batch.reshape(-1) & jnp.repeat(valid_query_mask, 14 * C_max)
        batch_count = jnp.sum(valid_flat, dtype=jnp.int32)
        return total_count_acc + batch_count, None

    final_count, _ = jax.lax.scan(
        scan_step, jnp.int32(0), jnp.arange(num_batches, dtype=jnp.int32)
    )
    return final_count


@partial(
    jax.jit,
    static_argnames=(
        "Nx",
        "Ny",
        "Nz",
        "total_cells",
        "C_max",
        "rigid_contact_max",
        "adjacency_block",
        "n_batch",
        "num_batches",
    ),
)
def _jax_hash_contact_scanned_kernel(
    points: jax.Array,
    point_fiber_ids: jax.Array,
    point_radii: jax.Array,
    domain_min: jax.Array,
    dummy_pair: jax.Array,
    search2radius_ratio: float,
    Nx: int,
    Ny: int,
    Nz: int,
    total_cells: int,
    C_max: int,
    rigid_contact_max: int,
    adjacency_block: int,
    n_batch: int,
    num_batches: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    N = points.shape[0]
    forward_xyz = jnp.asarray(FORWARD_CELLS, dtype=jnp.int32)
    grid_dims = jnp.asarray([Nx, Ny, Nz], dtype=jnp.int32)

    query_radius = search2radius_ratio * 2.0 * jnp.max(point_radii)
    floored_points = jnp.floor((points - domain_min) / query_radius).astype(jnp.int32)
    floored_points = jnp.clip(floored_points, 0, grid_dims[None, :] - 1)
    hashed = (
        floored_points[:, 0]
        + Nx * floored_points[:, 1]
        + (Nx * Ny) * floored_points[:, 2]
    )

    sort_idx = jnp.argsort(hashed).astype(jnp.int32)
    sorted_hashed = hashed[sort_idx]

    all_cells = jnp.arange(total_cells, dtype=jnp.int32)
    cell_starts = jnp.searchsorted(sorted_hashed, all_cells, side="left")
    cell_ends = jnp.searchsorted(sorted_hashed, all_cells, side="right")
    grid_capacity_exhausted = jnp.max(cell_ends - cell_starts) > C_max

    sort_idx_padded = jnp.pad(sort_idx, (0, C_max), constant_values=-1)
    slot_idx = jnp.arange(C_max, dtype=jnp.int32)

    def get_particles_for_cell(c: jax.Array) -> jax.Array:
        start = cell_starts[c]
        cnt = cell_ends[c] - start
        slc = jax.lax.dynamic_slice(sort_idx_padded, (start,), (C_max,))
        return jnp.where(slot_idx < cnt, slc, -1)

    cell_particles = jax.vmap(get_particles_for_cell)(all_cells)
    is_own_cell = jnp.repeat(
        jnp.array([True] + [False] * 13, dtype=jnp.bool_), C_max
    )

    dummy_pair_jnp = jnp.asarray(dummy_pair, dtype=jnp.int32)
    node0_buf = jnp.full(rigid_contact_max + 1, dummy_pair_jnp[0], dtype=jnp.int32)
    node1_buf = jnp.full(rigid_contact_max + 1, dummy_pair_jnp[1], dtype=jnp.int32)

    def scan_step(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array], batch_i: jax.Array
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array], None]:
        node0_acc, node1_acc, count_acc, overflow_acc = carry

        batch_start = batch_i * n_batch
        node_indices = batch_start + jnp.arange(n_batch, dtype=jnp.int32)
        valid_query_mask = node_indices < N
        safe_node_indices = jnp.where(valid_query_mask, node_indices, 0)

        def check_contacts_for_node(i: jax.Array) -> tuple[jax.Array, jax.Array]:
            nbr_xyz = floored_points[i][None, :] + forward_xyz
            in_bounds = jnp.all((nbr_xyz >= 0) & (nbr_xyz < grid_dims[None, :]), axis=-1)
            safe_xyz = jnp.clip(nbr_xyz, 0, grid_dims[None, :] - 1)
            target_cells = (
                safe_xyz[:, 0] + Nx * safe_xyz[:, 1] + (Nx * Ny) * safe_xyz[:, 2]
            )
            candidates = cell_particles[target_cells].reshape(-1)
            cell_ok = jnp.repeat(in_bounds, C_max)

            safe_cand = jnp.maximum(candidates, 0)
            symmetry_ok = jnp.where(is_own_cell, candidates > i, candidates != i)

            diff = points[i] - points[safe_cand]
            dist_sq = jnp.sum(diff * diff, axis=-1)
            thresholds = search2radius_ratio * (point_radii[i] + point_radii[safe_cand])

            is_valid = (
                cell_ok
                & (candidates >= 0)
                & symmetry_ok
                & (dist_sq <= thresholds * thresholds)
                & (
                    (point_fiber_ids[i] != point_fiber_ids[safe_cand])
                    | (jnp.abs(safe_cand - i) > adjacency_block)
                )
            )
            return safe_cand, is_valid

        candidates_batch, is_valid_batch = jax.vmap(check_contacts_for_node)(safe_node_indices)

        K = 14 * C_max
        u_flat = jnp.repeat(safe_node_indices, K)
        v_flat = candidates_batch.reshape(-1)
        query_valid = jnp.repeat(valid_query_mask, K)
        valid_flat = is_valid_batch.reshape(-1) & query_valid

        n0 = jnp.minimum(u_flat, v_flat).astype(jnp.int32)
        n1 = jnp.maximum(u_flat, v_flat).astype(jnp.int32)

        batch_count = jnp.sum(valid_flat, dtype=jnp.int32)
        dest_idx = count_acc + (jnp.cumsum(valid_flat) - 1).astype(jnp.int32)

        keep = valid_flat & (dest_idx < rigid_contact_max)
        safe_dest = jnp.where(keep, dest_idx, rigid_contact_max)

        node0_acc = node0_acc.at[safe_dest].set(n0)
        node1_acc = node1_acc.at[safe_dest].set(n1)

        new_count = count_acc + batch_count
        new_overflow = overflow_acc | (new_count >= rigid_contact_max)
        return (node0_acc, node1_acc, new_count, new_overflow), None

    init_carry = (node0_buf, node1_buf, jnp.int32(0), grid_capacity_exhausted)
    (final_node0, final_node1, total_count, capacity_exhausted), _ = jax.lax.scan(
        scan_step, init_carry, jnp.arange(num_batches, dtype=jnp.int32)
    )

    node0 = final_node0[:rigid_contact_max]
    node1 = final_node1[:rigid_contact_max]

    active = jnp.arange(rigid_contact_max, dtype=jnp.int32) < total_count
    capacity_exhausted = capacity_exhausted | (total_count >= rigid_contact_max)

    contact_cells = jnp.stack([node0, node1], axis=1)
    contact_cells = jnp.where(active[:, None], contact_cells, dummy_pair_jnp[None, :])
    return contact_cells, active, total_count, capacity_exhausted


def jax_hash_contact_batch(
    points: jax.Array | np.ndarray,
    point_fiber_ids: jax.Array | np.ndarray | None = None,
    adjacency_block: int = 2,
    point_diameters: jax.Array | np.ndarray | float = 0.1,
    search2radius_ratio: float = 1.5,
    rigid_contact_max: int | None = None,
    rigid_contact_factor: float = 1.5,
    domain_min: jax.Array | np.ndarray | None = None,
    Nx: int | None = None,
    Ny: int | None = None,
    Nz: int | None = None,
    total_cells: int | None = None,
    C_max: int | None = None,
    dummy_pair: jax.Array | np.ndarray | None = None,
    pad_size: int = 2,
    cell_capacity_buffer: float = 1.5,
    n_batch: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fixed-capacity GPU/CPU pure-JAX 3D spatial-hash broad+narrow phase contact search.

    Returns ``(contact_cells, active_mask, count, capacity_exhausted)`` where ``contact_cells``
    has shape ``(rigid_contact_max, 2)`` (sorted ``node0 < node1`` per active row, padded with
    ``dummy_pair`` on inactive rows).
    """
    pts = jnp.asarray(points, dtype=jnp.float64)
    if pts.ndim == 2 and pts.shape[1] == 2:
        pts = jnp.pad(pts, ((0, 0), (0, 1)), mode="constant")
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 2) or (N, 3), got {points.shape}.")
    N = int(pts.shape[0])

    if dummy_pair is None:
        dummy_pair_arr = jnp.asarray(_find_nonzero_length_dummy_contact_pair(pts), dtype=jnp.int32)
    else:
        dummy_pair_arr = jnp.asarray(dummy_pair, dtype=jnp.int32)

    if point_fiber_ids is None:
        fids = jnp.arange(N, dtype=jnp.int32)
    else:
        fids = jnp.asarray(point_fiber_ids, dtype=jnp.int32).reshape(N)

    diams = jnp.broadcast_to(jnp.asarray(point_diameters, dtype=jnp.float64), (N,))
    radii = 0.5 * diams

    if any(p is None for p in (domain_min, Nx, Ny, Nz, total_cells, C_max)):
        query_radius = float(search2radius_ratio) * float(2.0 * jnp.max(radii))
        domain_min, Nx, Ny, Nz, total_cells, C_max = pad_hash_cells(
            points=pts,
            query_radius=query_radius,
            pad_size=pad_size,
            cell_capacity_buffer=cell_capacity_buffer,
        )

    dom_min = jnp.asarray(domain_min, dtype=jnp.float64)
    if dom_min.ndim == 1 and dom_min.shape[0] == 2:
        dom_min = jnp.pad(dom_min, (0, 1), mode="constant")

    if n_batch is None:
        n_batch_eff, num_batches, _ = compute_dynamic_batch_params(N, int(C_max))
    else:
        n_batch_eff = max(1, int(n_batch))
        num_batches = int((N + n_batch_eff - 1) // n_batch_eff)

    if rigid_contact_max is None:
        prelim_count = int(
            _jax_hash_contact_count_scanned_kernel(
                points=pts,
                point_fiber_ids=fids,
                point_radii=radii,
                domain_min=dom_min,
                search2radius_ratio=float(search2radius_ratio),
                Nx=int(Nx),
                Ny=int(Ny),
                Nz=int(Nz),
                total_cells=int(total_cells),
                C_max=int(C_max),
                adjacency_block=int(adjacency_block),
                n_batch=int(n_batch_eff),
                num_batches=int(num_batches),
            )
        )
        rigid_contact_max = max(
            16, int(np.ceil(prelim_count * float(rigid_contact_factor))) + 1
        )
    else:
        rigid_contact_max = int(rigid_contact_max)
        if rigid_contact_max < 1:
            raise ValueError(f"rigid_contact_max must be >= 1, got {rigid_contact_max}.")

    return _jax_hash_contact_scanned_kernel(
        points=pts,
        point_fiber_ids=fids,
        point_radii=radii,
        domain_min=dom_min,
        dummy_pair=dummy_pair_arr,
        search2radius_ratio=float(search2radius_ratio),
        Nx=int(Nx),
        Ny=int(Ny),
        Nz=int(Nz),
        total_cells=int(total_cells),
        C_max=int(C_max),
        rigid_contact_max=rigid_contact_max,
        adjacency_block=int(adjacency_block),
        n_batch=int(n_batch_eff),
        num_batches=int(num_batches),
    )


jax_hash_search = jax_hash_contact_batch


# ---------------------------------------------------------------------------
# Gap-Parameterized Smooth Penalty Contact Laws (ADR-0001 / ADR-0002)
# ---------------------------------------------------------------------------


def evaluate_contact_law(
    gap: jax.Array | np.ndarray | float,
    d_contact: jax.Array | np.ndarray | float,
    stiffness: jax.Array | np.ndarray | float,
    *,
    law: ContactLawKind = "piecewise_quadratic",
    halo_ratio: float = 0.05,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate ``(energy, repulsive_force, normal_tangent_stiffness)`` at surface clearance ``gap``.

    Here ``repulsive_force = -d(energy)/d(gap) >= 0`` and ``normal_tangent_stiffness = d^2(energy)/d(gap)^2 >= 0``.
    """
    if law not in _VALID_CONTACT_LAWS:
        raise ValueError(
            f"Unsupported contact law {law!r}; expected one of {_VALID_CONTACT_LAWS}."
        )
    g = jnp.asarray(gap, dtype=jnp.float64)
    d_eff = jnp.maximum(jnp.broadcast_to(jnp.asarray(d_contact, dtype=jnp.float64), g.shape), 1e-12)
    k0 = jnp.broadcast_to(jnp.asarray(stiffness, dtype=jnp.float64), g.shape)

    h_ratio = max(float(halo_ratio), 1e-6)
    g_h = h_ratio * d_eff
    delta = jnp.maximum(g_h - g, 0.0)
    active = delta > 0.0

    if law == "linear":
        w = 2.0 * g_h
        in_f = delta <= w
        e_val = jnp.where(
            in_f,
            k0 * (delta * delta * delta) / (6.0 * w),
            k0 * (0.5 * g * g + (g_h * g_h) / 6.0),
        )
        f_val = jnp.where(in_f, k0 * (delta * delta) / (2.0 * w), -k0 * g)
        t_val = jnp.where(in_f, k0 * (delta / w), k0)
    elif law == "piecewise_quadratic":
        w = 2.0 * g_h
        in_r = delta <= w
        over = delta - w
        ratio = delta / w
        e_val = jnp.where(
            in_r,
            k0 * (delta**4) / (12.0 * w * w),
            k0 * ((w * w) / 12.0 + (w / 3.0) * over + 0.5 * over * over),
        )
        f_val = jnp.where(
            in_r,
            k0 * (delta * delta * delta) / (3.0 * w * w),
            k0 * (w / 3.0 + over),
        )
        t_val = jnp.where(in_r, k0 * (ratio * ratio), k0)
    elif law == "exponential":
        beta = 1.0 / g_h
        xi = beta * delta
        xi_cap = 4.0
        xi_c = jnp.minimum(xi, xi_cap)
        exp_c = jnp.exp(xi_c)
        u_exp = exp_c - 1.0 - xi_c - 0.5 * (xi_c * xi_c)
        du_exp = exp_c - 1.0 - xi_c
        d2u_exp = exp_c - 1.0

        exp_m = math.exp(xi_cap)
        u_m = exp_m - 1.0 - xi_cap - 0.5 * xi_cap * xi_cap
        du_m = exp_m - 1.0 - xi_cap
        d2u_m = exp_m - 1.0
        over = xi - xi_cap

        in_c = xi <= xi_cap
        u_v = jnp.where(in_c, u_exp, u_m + du_m * over + 0.5 * d2u_m * (over * over))
        du_v = jnp.where(in_c, du_exp, du_m + d2u_m * over)
        d2u_v = jnp.where(in_c, d2u_exp, d2u_m)

        inv_em1 = 1.0 / (math.e - 1.0)
        e_val = (k0 * inv_em1 / (beta * beta)) * u_v
        f_val = (k0 * inv_em1 / beta) * du_v
        t_val = (k0 * inv_em1) * d2u_v
    else:  # smooth_penalty
        w = 2.0 * g_h
        in_s = delta <= w
        t = jnp.clip(delta / w, 0.0, 1.0)
        t2 = t * t
        t3 = t2 * t
        t4 = t2 * t2
        e_val = jnp.where(
            in_s,
            (w * w) * k0 * (0.25 * t4 - 0.1 * t4 * t),
            k0 * (0.5 * g * g + 0.1 * g_h * g_h),
        )
        f_val = jnp.where(in_s, w * k0 * (t3 - 0.5 * t4), -k0 * g)
        t_val = jnp.where(in_s, k0 * (3.0 * t2 - 2.0 * t3), k0)

    z = jnp.zeros_like(g)
    return jnp.where(active, e_val, z), jnp.where(active, f_val, z), jnp.where(active, t_val, z)


# ---------------------------------------------------------------------------
# Problem Integration: JaxHashContactContribution & solve_fiber_contact_bvp
# ---------------------------------------------------------------------------


def _infer_point_fiber_ids(mesh: Mesh) -> np.ndarray:
    """Infer connected-component fiber IDs ``(V,)`` from 1D ``INTERVAL`` cell connectivity."""
    n_v = mesh.n_vertices
    parent = np.arange(n_v, dtype=np.int32)

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    cells = np.asarray(mesh.cells, dtype=np.int32)
    for n0, n1 in cells:
        r0 = _find(int(n0))
        r1 = _find(int(n1))
        if r0 != r1:
            if r0 < r1:
                parent[r1] = r0
            else:
                parent[r0] = r1

    roots = np.array([_find(i) for i in range(n_v)], dtype=np.int32)
    _, fiber_ids = np.unique(roots, return_inverse=True)
    return fiber_ids.astype(np.int32)


class JaxHashContactContribution(ElementContribution):
    """Node-to-node spatial-hash penalty contact contribution for 2D/3D trusses and 3D beams.

    - ``n_components in (2, 3)``: acts on translational DOFs ``0..dim-1`` of each node.
    - ``n_components == 6`` (3D beam): acts on translational DOFs ``0..2`` of each 6-DOF node.
    - Formulated from a smooth scalar pair potential so element tangent matrices are strictly
      symmetric (``is_symmetric = True``) and compatible with ``Problem.differentiable_solve``.
    """

    is_linear: bool = False
    is_symmetric: bool = True
    is_stateful: bool = False

    def __init__(
        self,
        vertices: np.ndarray | jax.Array,
        n_components: int,
        point_diameters: float | np.ndarray | jax.Array,
        *,
        point_fiber_ids: np.ndarray | jax.Array | None = None,
        contact_stiffness: float = 1e3,
        search_ratio: float = 1.5,
        adjacency_block: int = 2,
        contact_law: ContactLawKind = "piecewise_quadratic",
        halo_ratio: float = 0.05,
        rigid_contact_max: int | None = None,
        rigid_contact_factor: float = 1.5,
        contact_cells: np.ndarray | jax.Array | None = None,
        active_mask: np.ndarray | jax.Array | None = None,
    ) -> None:
        verts_np = np.asarray(vertices, dtype=np.float64)
        if verts_np.ndim != 2 or verts_np.shape[1] not in (2, 3):
            raise ValueError(
                f"JaxHashContactContribution expects vertices of shape (V, 2) or (V, 3), got {verts_np.shape}."
            )
        n_comp = int(n_components)
        dim = verts_np.shape[1]
        if n_comp not in (dim, 6) or (n_comp == 6 and dim != 3):
            raise ValueError(
                f"Incompatible n_components={n_comp} for spatial dim={dim}; expected {dim} (truss) or 6 (3D beam)."
            )
        if contact_law not in _VALID_CONTACT_LAWS:
            raise ValueError(
                f"Unsupported contact_law={contact_law!r}; expected one of {_VALID_CONTACT_LAWS}."
            )

        n_v = verts_np.shape[0]
        self._vertices_np = verts_np
        self._vertices_jax = jnp.asarray(verts_np, dtype=jnp.float64)
        self._n_nodes = n_v
        self._dim = dim
        self._n_components = n_comp

        diams_np = np.broadcast_to(
            np.asarray(point_diameters, dtype=np.float64), (n_v,)
        ).copy()
        if np.any(diams_np <= 0.0):
            raise ValueError("point_diameters must be strictly positive.")
        self._diameters_np = diams_np
        self._radii_jax = jnp.asarray(0.5 * diams_np, dtype=jnp.float64)

        if point_fiber_ids is None:
            self._fiber_ids_np = np.arange(n_v, dtype=np.int32)
        else:
            self._fiber_ids_np = np.asarray(point_fiber_ids, dtype=np.int32).reshape(n_v)

        self._contact_stiffness = float(contact_stiffness)
        self._search_ratio = float(search_ratio)
        self._adjacency_block = int(adjacency_block)
        self._contact_law: ContactLawKind = contact_law
        self._halo_ratio = float(halo_ratio)
        self._rigid_contact_max = rigid_contact_max
        self._rigid_contact_factor = float(rigid_contact_factor)
        self._cache_token: int = 0

        if contact_cells is not None:
            cells_arr = jnp.asarray(contact_cells, dtype=jnp.int32)
            if cells_arr.ndim != 2 or cells_arr.shape[1] != 2:
                raise ValueError(
                    f"contact_cells must have shape (C, 2), got {cells_arr.shape}."
                )
            act_arr = (
                jnp.ones((cells_arr.shape[0],), dtype=jnp.bool_)
                if active_mask is None
                else jnp.asarray(active_mask, dtype=jnp.bool_).reshape(cells_arr.shape[0])
            )
            self._set_candidates(cells_arr, act_arr, int(jnp.sum(act_arr)))
        else:
            self.refresh_candidates(None)

    @property
    def contact_cells(self) -> jax.Array:
        return self._contact_cells

    @property
    def active_mask(self) -> jax.Array:
        return self._active_mask

    @property
    def candidate_count(self) -> int:
        return self._candidate_count

    @property
    def cache_token(self) -> int:
        """Monotonically increasing token incremented whenever candidate buffers change."""
        return self._cache_token

    @property
    def elem_dofs_np(self) -> np.ndarray:
        return self._elem_dofs_np

    @property
    def elem_dofs(self) -> jax.Array:
        return self._elem_dofs_jax

    def _set_candidates(
        self,
        cells_jax: jax.Array,
        active_jax: jax.Array,
        count: int,
    ) -> None:
        cells_np = np.asarray(cells_jax, dtype=np.int32)
        active_np = np.asarray(active_jax, dtype=bool).reshape(cells_np.shape[0]).copy()
        comp_offsets = np.arange(self._dim, dtype=np.int32)[None, :]
        dofs_0 = cells_np[:, 0:1] * self._n_components + comp_offsets
        dofs_1 = cells_np[:, 1:2] * self._n_components + comp_offsets
        edofs_np = np.concatenate([dofs_0, dofs_1], axis=1).astype(np.int32)

        self._contact_cells = jnp.asarray(cells_np, dtype=jnp.int32)
        self._active_mask_np = active_np
        self._active_mask = jnp.asarray(active_np, dtype=jnp.bool_)
        self._active_float = self._active_mask.astype(jnp.float64)
        self._candidate_count = int(count)
        self._elem_dofs_np = edofs_np
        self._elem_dofs_jax = jnp.asarray(edofs_np, dtype=jnp.int32)

        self._x_pair = self._vertices_jax[self._contact_cells]  # (C, 2, D)
        r0 = self._radii_jax[self._contact_cells[:, 0]]
        r1 = self._radii_jax[self._contact_cells[:, 1]]
        self._r_sum = r0 + r1
        self._d_contact = 2.0 * jnp.minimum(r0, r1)
        self._cache_token = int(getattr(self, "_cache_token", 0)) + 1

    def refresh_candidates(
        self,
        u_flat: jax.Array | np.ndarray | None = None,
        problem: Problem | None = None,
        *,
        rigid_contact_max: int | None = None,
    ) -> tuple[jax.Array, jax.Array, int]:
        """Run ``jax_hash_contact_batch`` on deformed coordinates and optionally rebuild ``problem`` sparsity."""
        if u_flat is None:
            pts_def = self._vertices_jax
        else:
            u_arr = jnp.asarray(u_flat, dtype=jnp.float64).reshape(
                self._n_nodes, self._n_components
            )
            pts_def = self._vertices_jax + u_arr[:, : self._dim]

        cap_req = self._rigid_contact_max if rigid_contact_max is None else rigid_contact_max
        cells, active, count, exhausted = jax_hash_contact_batch(
            points=pts_def,
            point_fiber_ids=self._fiber_ids_np,
            adjacency_block=self._adjacency_block,
            point_diameters=self._diameters_np,
            search2radius_ratio=self._search_ratio,
            rigid_contact_max=cap_req,
            rigid_contact_factor=self._rigid_contact_factor,
        )
        raise_if_jax_hash_contact_capacity_exhausted(cells.shape[0], count, exhausted)

        prev_edofs = (
            self._elem_dofs_np.copy() if hasattr(self, "_elem_dofs_np") else None
        )
        prev_active = (
            self._active_mask_np.copy() if hasattr(self, "_active_mask_np") else None
        )
        self._set_candidates(cells, active, int(count))

        if problem is not None:
            if (
                prev_edofs is None
                or prev_active is None
                or prev_edofs.shape != self._elem_dofs_np.shape
                or prev_active.shape != self._active_mask_np.shape
                or not np.array_equal(prev_edofs, self._elem_dofs_np)
                or not np.array_equal(prev_active, self._active_mask_np)
            ):
                problem.rebuild_sparsity()
        return self._contact_cells, self._active_mask, self._candidate_count

    def default_params(self) -> dict[str, jax.Array]:
        return {
            "contact_stiffness": jnp.asarray(self._contact_stiffness, dtype=jnp.float64),
        }

    def _unpack_stiffness(self, params: Any) -> jax.Array:
        if params is None:
            return jnp.asarray(self._contact_stiffness, dtype=jnp.float64)
        if isinstance(params, Mapping):
            return jnp.asarray(
                params.get("contact_stiffness", self._contact_stiffness),
                dtype=jnp.float64,
            )
        return jnp.asarray(params, dtype=jnp.float64)

    def _pair_kinematics_and_law(
        self,
        u_pairs: jax.Array,
        stiffness: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return ``(L_cur, e_cur, f_c, k_c)`` masked by ``self._active_float``."""
        d = self._dim
        u0 = u_pairs[:, :d]
        u1 = u_pairs[:, d:]
        dx = (self._x_pair[:, 1, :] + u1) - (self._x_pair[:, 0, :] + u0)  # (C, D)
        L_cur = jnp.sqrt(jnp.maximum(jnp.sum(dx * dx, axis=-1), 1e-60))
        e_cur = dx / L_cur[:, None]
        gaps = L_cur - self._r_sum
        _, f_raw, k_raw = evaluate_contact_law(
            gaps,
            self._d_contact,
            stiffness,
            law=self._contact_law,
            halo_ratio=self._halo_ratio,
        )
        return L_cur, e_cur, self._active_float * f_raw, self._active_float * k_raw

    def assemble_residual(
        self,
        u_flat: jax.Array,
        params: Any,
        state: Any = None,
        *,
        n_dofs: int,
    ) -> jax.Array:
        """Assemble contact repulsive internal residual of shape ``(n_dofs,)``."""
        k_stiff = self._unpack_stiffness(params)
        u_pairs = jnp.asarray(u_flat, dtype=jnp.float64)[self._elem_dofs_jax]  # (C, 2*D)
        _, e_cur, f_c, _ = self._pair_kinematics_and_law(u_pairs, k_stiff)
        f_vec = f_c[:, None] * e_cur  # (C, D)
        r_pairs = jnp.concatenate([f_vec, -f_vec], axis=1)  # (C, 2*D)
        return (
            jnp.zeros((int(n_dofs),), dtype=jnp.float64)
            .at[self._elem_dofs_jax]
            .add(r_pairs)
        )

    def assemble_element_stiffness(
        self,
        u_flat: jax.Array | None,
        params: Any,
        state: Any = None,
    ) -> jax.Array:
        """Assemble exact symmetric pair tangent matrices ``(C_cap, 2*D, 2*D)``."""
        k_stiff = self._unpack_stiffness(params)
        n_c, n_ed = self._elem_dofs_np.shape
        u_pairs = (
            jnp.zeros((n_c, n_ed), dtype=jnp.float64)
            if u_flat is None
            else jnp.asarray(u_flat, dtype=jnp.float64)[self._elem_dofs_jax]
        )
        L_cur, e_cur, f_c, k_c = self._pair_kinematics_and_law(u_pairs, k_stiff)
        eeT = e_cur[:, :, None] * e_cur[:, None, :]  # (C, D, D)
        eye = jnp.eye(self._dim, dtype=jnp.float64)[None, :, :]
        k_sub = (
            k_c[:, None, None] * eeT
            - (f_c / jnp.maximum(L_cur, 1e-30))[:, None, None] * (eye - eeT)
        )
        top = jnp.concatenate([k_sub, -k_sub], axis=2)
        bot = jnp.concatenate([-k_sub, k_sub], axis=2)
        return jnp.concatenate([top, bot], axis=1)

    def evaluate_contacts(
        self,
        u_flat: jax.Array | np.ndarray,
        params: Any = None,
    ) -> dict[str, Any]:
        """Compute active contact counts, surface gaps, and contact force magnitudes at ``u_flat``."""
        k_stiff = self._unpack_stiffness(params)
        u_arr = jnp.asarray(u_flat, dtype=jnp.float64).reshape(
            self._n_nodes, self._n_components
        )
        pts_def = self._vertices_jax + u_arr[:, : self._dim]

        p_coords = pts_def[self._contact_cells]  # (C, 2, D)
        dx = p_coords[:, 1, :] - p_coords[:, 0, :]
        L_cur = jnp.sqrt(jnp.maximum(jnp.sum(dx * dx, axis=-1), 1e-60))
        gaps_all = L_cur - self._r_sum
        _, forces_all, _ = evaluate_contact_law(
            gaps_all,
            self._d_contact,
            k_stiff,
            law=self._contact_law,
            halo_ratio=self._halo_ratio,
        )
        forces_masked = jnp.where(self._active_mask, forces_all, 0.0)

        act_np = np.asarray(self._active_mask, dtype=bool)
        forces_np = np.asarray(forces_masked, dtype=np.float64)
        gaps_np = np.asarray(gaps_all, dtype=np.float64)
        phys_active = act_np & (forces_np > 1e-14)

        min_gap = float(np.min(gaps_np[act_np])) if np.any(act_np) else float("inf")
        max_force = float(np.max(forces_np)) if forces_np.size > 0 else 0.0
        return {
            "active_count": int(np.sum(phys_active)),
            "candidate_count": int(np.sum(act_np)),
            "min_gap": min_gap,
            "max_penetration": max(0.0, -min_gap) if math.isfinite(min_gap) else 0.0,
            "max_contact_force": max_force,
            "gaps": gaps_np[act_np],
            "forces": forces_np[act_np],
            "pairs": np.asarray(self._contact_cells, dtype=np.int32)[act_np],
        }


def solve_fiber_contact_bvp(
    mesh: Mesh,
    physics: PhysicsModel,
    *,
    point_diameters: float | np.ndarray | jax.Array,
    point_fiber_ids: np.ndarray | jax.Array | None = None,
    dirichlet_bcs: Sequence[DirichletBC] = (),
    neumann_bcs: Sequence[NeumannBC] = (),
    body_force: Any = None,
    constraints: Sequence[Any] | None = None,
    load_scales: Sequence[float] | np.ndarray = (1.0,),
    contact_stiffness: float = 1e3,
    search_ratio: float = 1.5,
    adjacency_block: int = 2,
    contact_law: ContactLawKind = "piecewise_quadratic",
    halo_ratio: float = 0.05,
    rigid_contact_max: int | None = None,
    solver: SolverConfig | None = None,
    params: Any = None,
) -> tuple[list[Solution], dict[str, Any]]:
    """Multi-step fiber mechanics + spatial-hash penalty contact BVP driver.

    Executes ``jax_hash_contact_batch`` candidate refresh before each load step (calling
    ``prob.rebuild_sparsity()`` whenever candidate connectivity changes) and solves each
    step via :class:`Problem`.
    """
    fids = (
        _infer_point_fiber_ids(mesh)
        if point_fiber_ids is None
        else np.asarray(point_fiber_ids, dtype=np.int32)
    )
    space = FunctionSpace(mesh, n_components=physics.n_components)
    contact = JaxHashContactContribution(
        vertices=mesh.vertices,
        n_components=physics.n_components,
        point_diameters=point_diameters,
        point_fiber_ids=fids,
        contact_stiffness=contact_stiffness,
        search_ratio=search_ratio,
        adjacency_block=adjacency_block,
        contact_law=contact_law,
        halo_ratio=halo_ratio,
        rigid_contact_max=rigid_contact_max,
    )
    prob = Problem(
        space,
        physics,
        dirichlet_bcs=dirichlet_bcs,
        neumann_bcs=neumann_bcs,
        body_force=body_force,
        constraints=constraints,
        contributions=[contact],
    )

    cfg = (
        SolverConfig(nonlinear_max_iter=35, nonlinear_rtol=1e-7, nonlinear_atol=1e-8)
        if solver is None
        else solver
    )

    solutions: list[Solution] = []
    step_active_counts: list[int] = []
    step_min_gaps: list[float] = []
    step_max_forces: list[float] = []

    u_cur: jax.Array | None = None
    st_cur: Any = None
    cst_cur: tuple[Any, ...] | None = None

    for step_idx, scale in enumerate(load_scales):
        if step_idx > 0:
            contact.refresh_candidates(u_cur, problem=prob)
        sol = prob.solve(
            cfg,
            params=params,
            u0=u_cur,
            load_scale=float(scale),
            state=st_cur,
            contrib_states=cst_cur,
        )
        solutions.append(sol)
        u_cur = sol.u_flat
        st_cur = sol.state
        cst_cur = sol.contrib_states

        diag_step = contact.evaluate_contacts(sol.u_flat, sol.contrib_params[0])
        step_active_counts.append(diag_step["active_count"])
        step_min_gaps.append(diag_step["min_gap"])
        step_max_forces.append(diag_step["max_contact_force"])

    final_diag = (
        contact.evaluate_contacts(solutions[-1].u_flat, solutions[-1].contrib_params[0])
        if solutions
        else {
            "active_count": 0,
            "candidate_count": contact.candidate_count,
            "min_gap": float("inf"),
            "max_penetration": 0.0,
            "max_contact_force": 0.0,
        }
    )
    diagnostics: dict[str, Any] = {
        **final_diag,
        "step_active_counts": step_active_counts,
        "step_min_gaps": step_min_gaps,
        "step_max_forces": step_max_forces,
        "contact": contact,
        "problem": prob,
    }
    return solutions, diagnostics
