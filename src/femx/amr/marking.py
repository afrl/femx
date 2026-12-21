"""AMR element marking strategies (Dörfler bulk criterion, fixed-fraction, threshold, and hp)."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any, Literal

import jax
import numpy as np

from .hierarchy import AdaptiveMesh

MarkingStrategy = Literal["dorfler", "fixed_fraction", "threshold"]


def _mark_elements_core(
    indicators: np.ndarray | jax.Array | Sequence[float],
    *,
    strategy: MarkingStrategy = "dorfler",
    refine_fraction: float = 0.3,
    coarsen_fraction: float = 0.05,
    refine_threshold: float | None = None,
    coarsen_threshold: float | None = None,
    hierarchy: AdaptiveMesh | None = None,
    max_level: int | None = None,
    p_coarsenable_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if strategy not in ("dorfler", "fixed_fraction", "threshold"):
        raise ValueError(
            f"Unknown marking strategy {strategy!r}; "
            f"expected 'dorfler', 'fixed_fraction', or 'threshold'."
        )
    if not (0.0 <= float(refine_fraction) <= 1.0):
        raise ValueError(
            f"refine_fraction must lie in [0, 1], got {refine_fraction}."
        )
    if not (0.0 <= float(coarsen_fraction) <= 1.0):
        raise ValueError(
            f"coarsen_fraction must lie in [0, 1], got {coarsen_fraction}."
        )

    eta_raw = np.asarray(indicators, dtype=np.float64)
    if eta_raw.ndim != 1:
        eta_raw = eta_raw.ravel()
    n_elem = int(eta_raw.shape[0])
    if hierarchy is not None and n_elem != hierarchy.n_active_cells:
        raise ValueError(
            f"indicators length ({n_elem}) does not match "
            f"hierarchy.n_active_cells ({hierarchy.n_active_cells})."
        )
    if n_elem == 0:
        empty = np.zeros((0,), dtype=bool)
        return empty, empty.copy()

    if not np.all(np.isfinite(eta_raw)):
        raise ValueError("indicators must contain only finite values.")
    eta = np.maximum(eta_raw, 0.0)
    eta_sq = eta * eta
    max_eta = float(np.max(eta))
    total_sq = float(np.sum(eta_sq))

    refine_mask = np.zeros((n_elem,), dtype=bool)
    coarsen_mask = np.zeros((n_elem,), dtype=bool)

    if hierarchy is not None and max_level is not None:
        eligible_refine = hierarchy.leaf_levels < int(max_level)
    else:
        eligible_refine = np.ones((n_elem,), dtype=bool)

    elig_idx = np.flatnonzero(eligible_refine)

    # ------------------------------------------------------------------
    # 1. Refinement Marking
    # ------------------------------------------------------------------
    if elig_idx.size > 0:
        if refine_threshold is not None:
            tau_r = float(refine_threshold)
            refine_mask[elig_idx[eta[elig_idx] >= tau_r]] = True
        elif strategy == "dorfler":
            if refine_fraction > 0.0 and total_sq > 0.0:
                elig_sq = eta_sq[elig_idx]
                elig_total = float(np.sum(elig_sq))
                if elig_total > 0.0:
                    order_desc = np.argsort(-elig_sq, kind="mergesort")
                    csum = np.cumsum(elig_sq[order_desc])
                    target = float(refine_fraction) * elig_total
                    # Find minimal prefix reaching target
                    k_cut = int(np.searchsorted(csum, target * (1.0 - 1e-14), side="left"))
                    k_cut = min(k_cut + 1, int(elig_idx.shape[0]))
                    chosen = elig_idx[order_desc[:k_cut]]
                    refine_mask[chosen] = True
        elif strategy == "fixed_fraction":
            if refine_fraction > 0.0 and max_eta > 0.0:
                n_ref = max(1, int(math.ceil(float(refine_fraction) * elig_idx.shape[0])))
                order_desc = np.argsort(-eta[elig_idx], kind="mergesort")
                chosen = elig_idx[order_desc[:n_ref]]
                chosen = chosen[eta[chosen] > 0.0]
                refine_mask[chosen] = True
        elif strategy == "threshold":
            if refine_fraction > 0.0 and max_eta > 0.0:
                tau_r = (1.0 - float(refine_fraction)) * max_eta
                refine_mask[elig_idx[eta[elig_idx] >= tau_r]] = True

    # ------------------------------------------------------------------
    # 2. Coarsening Marking (with Family Promotion when hierarchy is given)
    # ------------------------------------------------------------------
    want_coarsen = (coarsen_threshold is not None) or (coarsen_fraction > 0.0)
    if not want_coarsen:
        return refine_mask, coarsen_mask

    if hierarchy is None:
        cand_idx = np.flatnonzero(~refine_mask)
        if cand_idx.size == 0:
            return refine_mask, coarsen_mask

        if coarsen_threshold is not None:
            coarsen_mask[cand_idx[eta[cand_idx] <= float(coarsen_threshold)]] = True
        elif strategy == "dorfler":
            if total_sq > 0.0:
                order_asc = np.argsort(eta_sq[cand_idx], kind="mergesort")
                csum = np.cumsum(eta_sq[cand_idx[order_asc]])
                budget = float(coarsen_fraction) * total_sq
                n_take = int(np.searchsorted(csum, budget * (1.0 + 1e-14), side="right"))
                if n_take > 0:
                    coarsen_mask[cand_idx[order_asc[:n_take]]] = True
        elif strategy == "fixed_fraction":
            n_coar = int(round(float(coarsen_fraction) * n_elem))
            if n_coar == 0 and coarsen_fraction > 0.0 and n_elem >= 2:
                n_coar = 1
            n_coar = min(n_coar, int(cand_idx.shape[0]))
            if n_coar > 0:
                order_asc = np.argsort(eta[cand_idx], kind="mergesort")
                coarsen_mask[cand_idx[order_asc[:n_coar]]] = True
        elif strategy == "threshold":
            if max_eta > 0.0:
                tau_c = float(coarsen_fraction) * max_eta
                coarsen_mask[cand_idx[eta[cand_idx] <= tau_c]] = True

        coarsen_mask &= ~refine_mask
        return refine_mask, coarsen_mask

    # Hierarchy-aware coarsening: group collapsible sibling families into atomic units
    # (plus optional singleton units for p-coarsenable non-family cells in hp-AMR).
    units: list[tuple[int, ...]] = []
    in_family = np.zeros((n_elem,), dtype=bool)
    for _, sib_indices in hierarchy.sibling_groups():
        if any(refine_mask[s] for s in sib_indices):
            continue
        units.append(sib_indices)
        for s in sib_indices:
            in_family[s] = True

    if p_coarsenable_mask is not None:
        for e_i in range(n_elem):
            if not in_family[e_i] and not refine_mask[e_i] and bool(p_coarsenable_mask[e_i]):
                units.append((e_i,))

    if not units:
        return refine_mask, coarsen_mask

    unit_energy = np.asarray(
        [float(np.sum(eta_sq[list(u)])) for u in units], dtype=np.float64
    )
    unit_rms = np.asarray(
        [
            math.sqrt(float(np.mean(eta_sq[list(u)])))
            for u in units
        ],
        dtype=np.float64,
    )
    unit_max = np.asarray(
        [float(np.max(eta[list(u)])) for u in units], dtype=np.float64
    )

    if coarsen_threshold is not None:
        tau_c = float(coarsen_threshold)
        for u_grp, u_rms in zip(units, unit_rms):
            if u_rms <= tau_c:
                coarsen_mask[list(u_grp)] = True
    elif strategy == "dorfler":
        if total_sq > 0.0:
            order_u = np.lexsort((unit_max, unit_rms))
            budget = float(coarsen_fraction) * total_sq
            acc = 0.0
            for ui in order_u:
                e_u = float(unit_energy[int(ui)])
                if acc + e_u <= budget * (1.0 + 1e-14):
                    acc += e_u
                    coarsen_mask[list(units[int(ui)])] = True
    elif strategy == "fixed_fraction":
        target_cells = float(coarsen_fraction) * n_elem
        order_u = np.lexsort((unit_max, unit_rms))
        marked_count = 0
        for rank_i, ui in enumerate(order_u):
            grp = units[int(ui)]
            if marked_count + len(grp) <= max(round(target_cells), 0) or (
                rank_i == 0 and target_cells >= 0.5 * len(grp)
            ):
                coarsen_mask[list(grp)] = True
                marked_count += len(grp)
            if marked_count >= target_cells:
                break
    elif strategy == "threshold":
        if max_eta > 0.0:
            tau_c = float(coarsen_fraction) * max_eta
            for u_grp, u_rms in zip(units, unit_rms):
                if u_rms <= tau_c:
                    coarsen_mask[list(u_grp)] = True

    coarsen_mask &= ~refine_mask
    return refine_mask, coarsen_mask


def mark_elements(
    indicators: np.ndarray | jax.Array | Sequence[float],
    *,
    strategy: MarkingStrategy = "dorfler",
    refine_fraction: float = 0.3,
    coarsen_fraction: float = 0.05,
    refine_threshold: float | None = None,
    coarsen_threshold: float | None = None,
    hierarchy: AdaptiveMesh | None = None,
    max_level: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Mark elements for $h$-refinement and $h$-coarsening.

    Returns
    -------
    refine_mask : np.ndarray of shape ``(E_total,)``, ``bool``
    coarsen_mask : np.ndarray of shape ``(E_total,)``, ``bool``
    """
    return _mark_elements_core(
        indicators,
        strategy=strategy,
        refine_fraction=refine_fraction,
        coarsen_fraction=coarsen_fraction,
        refine_threshold=refine_threshold,
        coarsen_threshold=coarsen_threshold,
        hierarchy=hierarchy,
        max_level=max_level,
        p_coarsenable_mask=None,
    )


def mark_hp_elements(
    indicators: np.ndarray | jax.Array | Sequence[float],
    smoothness: np.ndarray | jax.Array | Sequence[float],
    current_degrees: np.ndarray | jax.Array | Sequence[int] | int,
    *,
    smooth_threshold: float = 0.6,
    max_degree: int = 6,
    min_degree: int = 1,
    **mark_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Split marked elements into $h$-refinement, $h$-coarsening, and $p$-adaptation.

    Smooth elements ($\\alpha_K \\ge$ ``smooth_threshold``) with $p_K <$ ``max_degree``
    receive $p$-elevation ($p_K + 1$), while non-smooth or degree-capped elements
    receive $h$-refinement. Over-resolved elements coarsen in $p$ or $h$ while
    respecting sibling-group consistency when ``hierarchy`` is passed in ``mark_kwargs``.
    """
    if min_degree < 1:
        raise ValueError(f"min_degree must be >= 1, got {min_degree}.")
    if max_degree < min_degree:
        raise ValueError(
            f"max_degree ({max_degree}) must be >= min_degree ({min_degree})."
        )

    eta_arr = np.asarray(indicators, dtype=np.float64).ravel()
    n_elem = int(eta_arr.shape[0])
    alpha = np.asarray(smoothness, dtype=np.float64).ravel()
    if alpha.shape != (n_elem,):
        raise ValueError(
            f"smoothness shape {alpha.shape} does not match indicators length ({n_elem},)."
        )

    if isinstance(current_degrees, (int, np.integer)) and not isinstance(
        current_degrees, bool
    ):
        degs = np.full((n_elem,), int(current_degrees), dtype=np.int32)
    else:
        degs = np.asarray(current_degrees, dtype=np.int32).ravel()
        if degs.shape != (n_elem,):
            raise ValueError(
                f"current_degrees shape {degs.shape} does not match ({n_elem},)."
            )

    hierarchy: AdaptiveMesh | None = mark_kwargs.get("hierarchy", None)
    p_coarsenable = degs > int(min_degree)

    raw_ref, raw_coar = _mark_elements_core(
        eta_arr,
        p_coarsenable_mask=p_coarsenable,
        **mark_kwargs,
    )

    h_refine = np.zeros((n_elem,), dtype=bool)
    h_coarsen = np.zeros((n_elem,), dtype=bool)
    p_changes: dict[int, int] = {}

    for e in np.flatnonzero(raw_ref):
        ei = int(e)
        if float(alpha[ei]) >= float(smooth_threshold) and int(degs[ei]) < int(max_degree):
            p_changes[ei] = int(degs[ei]) + 1
        else:
            h_refine[ei] = True

    if np.any(raw_coar):
        levels = (
            hierarchy.leaf_levels
            if hierarchy is not None
            else np.ones((n_elem,), dtype=np.int32)
        )
        for e in np.flatnonzero(raw_coar):
            ei = int(e)
            if h_refine[ei] or ei in p_changes:
                continue
            can_h = int(levels[ei]) > 0
            can_p = int(degs[ei]) > int(min_degree)
            if can_h and (not can_p or float(alpha[ei]) >= float(smooth_threshold)):
                h_coarsen[ei] = True
            elif can_p:
                p_changes[ei] = int(degs[ei]) - 1
            elif can_h:
                h_coarsen[ei] = True

        # If hierarchy is present under default 'all_siblings', demote incomplete h_coarsen
        # sibling groups to p-coarsening when degs > min_degree.
        if hierarchy is not None:
            sib_map: dict[int, tuple[int, ...]] = {}
            for _, grp in hierarchy.sibling_groups():
                for s in grp:
                    sib_map[s] = grp
            for e in list(np.flatnonzero(h_coarsen)):
                ei = int(e)
                grp = sib_map.get(ei)
                if grp is None or not all(h_coarsen[s] for s in grp):
                    h_coarsen[ei] = False
                    if int(degs[ei]) > int(min_degree):
                        p_changes[ei] = int(degs[ei]) - 1

    return h_refine, h_coarsen, p_changes
