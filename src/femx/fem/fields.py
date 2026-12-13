"""Derived-quantity field container with cell averaging, nodal L2 projection, and L2 error."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jetsci.jax_linear import JacobiPreconditioner, solve_cg

from .space import FunctionSpace


def _get_lumped_project_jit(space: FunctionSpace) -> Callable[[jax.Array, jax.Array], jax.Array]:
    cache = space._projection_cache
    fn = cache.get("lumped_l2")
    if fn is not None:
        return fn

    phi = space.geometry.phi
    cells = space.cells
    n_nodes = space.n_nodes
    m_lump = space.lumped_mass_diag
    m_safe = jnp.where(m_lump != 0.0, m_lump, 1.0)

    @jax.jit
    def _project_lumped(q_flat: jax.Array, JxW: jax.Array) -> jax.Array:
        rhs_e = jnp.einsum("qn,eqk,eq->enk", phi, q_flat, JxW)
        rhs = jnp.zeros((n_nodes, q_flat.shape[2]), dtype=jnp.float64).at[cells].add(rhs_e)
        return rhs / m_safe[:, None]

    cache["lumped_l2"] = _project_lumped
    return _project_lumped


def _get_consistent_project_jit(space: FunctionSpace) -> Callable[[jax.Array, jax.Array], jax.Array]:
    cache = space._projection_cache
    fn = cache.get("consistent_l2")
    if fn is not None:
        return fn

    phi = space.geometry.phi
    space_JxW = space.geometry.JxW
    cells = space.cells
    n_nodes = space.n_nodes
    M_e = jnp.einsum("qn,qm,eq->enm", phi, phi, space_JxW)  # (E, N, N)
    diag = space.consistent_mass_diag
    unused_mask = diag <= 0.0
    diag_safe = jnp.where(unused_mask, 1.0, diag)
    prec = JacobiPreconditioner.from_diagonal(diag_safe)

    def _mass_matvec(v: jax.Array) -> jax.Array:
        y_e = jnp.einsum("enm,em->en", M_e, v[cells])
        y = jnp.zeros((n_nodes,), dtype=v.dtype).at[cells].add(y_e)
        return jnp.where(unused_mask, v, y)

    def _solve_one_comp(b_col: jax.Array) -> jax.Array:
        x_col, _ = solve_cg(
            _mass_matvec,
            b_col,
            M=prec,
            rtol=1e-14,
            atol=1e-16,
            max_iter=500,
            preconditioner_name="jacobi",
        )
        return x_col

    @jax.jit
    def _project_consistent(q_flat: jax.Array, JxW: jax.Array) -> jax.Array:
        rhs_e = jnp.einsum("qn,eqk,eq->enk", phi, q_flat, JxW)
        rhs = jnp.zeros((n_nodes, q_flat.shape[2]), dtype=jnp.float64).at[cells].add(rhs_e)
        return jax.vmap(_solve_one_comp, in_axes=1, out_axes=1)(rhs)

    cache["consistent_l2"] = _project_consistent
    return _project_consistent


def _get_subset_project_jit(
    space: FunctionSpace,
    elem_idx_np: np.ndarray,
    method: Literal["lumped_l2", "consistent_l2"],
    cache_key: Any = None,
) -> Callable[[jax.Array, jax.Array], jax.Array]:
    """Build (and optionally cache) a JIT-compiled L2 projector restricted to ``elem_idx_np``."""
    use_lumped = method == "lumped_l2" and space.has_positive_lumped_mass
    eff_method = "lumped_l2" if use_lumped else "consistent_l2"
    full_key = ("subset", eff_method, cache_key) if cache_key is not None else None
    if full_key is not None and full_key in space._projection_cache:
        return space._projection_cache[full_key]

    cells_np = np.asarray(space.mesh.cells, dtype=np.int32)[elem_idx_np]  # (E_r, N)
    uniq_nodes_np, inv = np.unique(cells_np.ravel(), return_inverse=True)
    local_cells = jnp.asarray(inv.reshape(cells_np.shape), dtype=jnp.int32)
    uniq_nodes = jnp.asarray(uniq_nodes_np, dtype=jnp.int32)
    n_local = int(uniq_nodes_np.shape[0])
    n_nodes = space.n_nodes

    phi = space.geometry.phi
    elem_idx_jax = jnp.asarray(elem_idx_np, dtype=jnp.int32)
    space_JxW_r = space.geometry.JxW[elem_idx_jax]  # (E_r, Q)

    if use_lumped:
        m_e = jnp.einsum("qn,eq->en", phi, space_JxW_r)
        m_lump_r = jnp.zeros((n_local,), dtype=jnp.float64).at[local_cells].add(m_e)
        m_lump_safe = jnp.where(m_lump_r != 0.0, m_lump_r, 1.0)

        @jax.jit
        def _project_sub_lumped(q_flat_r: jax.Array, JxW_r: jax.Array) -> jax.Array:
            rhs_e = jnp.einsum("qn,eqk,eq->enk", phi, q_flat_r, JxW_r)
            rhs_r = jnp.zeros((n_local, q_flat_r.shape[2]), dtype=jnp.float64).at[local_cells].add(rhs_e)
            vals_r = rhs_r / m_lump_safe[:, None]
            out = jnp.full((n_nodes, q_flat_r.shape[2]), jnp.nan, dtype=jnp.float64)
            return out.at[uniq_nodes].set(vals_r)

        if full_key is not None:
            space._projection_cache[full_key] = _project_sub_lumped
        return _project_sub_lumped

    M_e_r = jnp.einsum("qn,qm,eq->enm", phi, phi, space_JxW_r)  # (E_r, N, N)
    diag_e_r = jnp.diagonal(M_e_r, axis1=1, axis2=2)  # (E_r, N)
    diag_r = jnp.zeros((n_local,), dtype=jnp.float64).at[local_cells].add(diag_e_r)
    prec_r = JacobiPreconditioner.from_diagonal(jnp.where(diag_r > 0.0, diag_r, 1.0))

    def _mass_matvec_r(v: jax.Array) -> jax.Array:
        y_e = jnp.einsum("enm,em->en", M_e_r, v[local_cells])
        return jnp.zeros((n_local,), dtype=v.dtype).at[local_cells].add(y_e)

    def _solve_one_comp_r(b_col: jax.Array) -> jax.Array:
        x_col, _ = solve_cg(
            _mass_matvec_r,
            b_col,
            M=prec_r,
            rtol=1e-14,
            atol=1e-16,
            max_iter=500,
            preconditioner_name="jacobi",
        )
        return x_col

    @jax.jit
    def _project_sub_consistent(q_flat_r: jax.Array, JxW_r: jax.Array) -> jax.Array:
        rhs_e = jnp.einsum("qn,eqk,eq->enk", phi, q_flat_r, JxW_r)
        rhs_r = jnp.zeros((n_local, q_flat_r.shape[2]), dtype=jnp.float64).at[local_cells].add(rhs_e)
        vals_r = jax.vmap(_solve_one_comp_r, in_axes=1, out_axes=1)(rhs_r)
        out = jnp.full((n_nodes, q_flat_r.shape[2]), jnp.nan, dtype=jnp.float64)
        return out.at[uniq_nodes].set(vals_r)

    if full_key is not None:
        space._projection_cache[full_key] = _project_sub_consistent
    return _project_sub_consistent


@dataclass(frozen=True)
class FieldOutput:
    """Quadrature-point derived field supporting cell averages, nodal projection, and L2 errors.

    Attributes
    ----------
    name : str
        Derived quantity identifier (e.g. ``"stress"``, ``"strain"``, ``"flux"``).
    quadrature_values : jax.Array of shape ``(E, Q, *val_shape)``, float64
        Values evaluated at physical quadrature points.
    quadrature_coords : jax.Array of shape ``(E, Q, D)``, float64
        Physical quadrature point coordinates.
    JxW : jax.Array of shape ``(E, Q)``, float64
        Quadrature integration weights.
    space : FunctionSpace
        Associated finite element function space.
    element_indices : np.ndarray of shape ``(E_sub,)``, optional
        When this field is restricted to a single mesh region (e.g. via
        ``sol.compute_derived(name, region=...)``), holds the corresponding
        global element indices. ``None`` denotes all elements of ``space``.
    """

    name: str
    quadrature_values: jax.Array
    quadrature_coords: jax.Array
    JxW: jax.Array
    space: FunctionSpace
    element_indices: np.ndarray | None = None

    @property
    def val_shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self.quadrature_values.shape[2:])

    @property
    def cell_values(self) -> jax.Array:
        """Volume-weighted element average of shape ``(E, *val_shape)``."""
        n_elem, n_quad = self.JxW.shape
        extra = (1,) * len(self.val_shape)
        w = self.JxW.reshape((n_elem, n_quad) + extra)
        num = jnp.sum(self.quadrature_values * w, axis=1)
        vols = self.space.geometry.element_volumes
        if self.element_indices is not None:
            vols = vols[jnp.asarray(self.element_indices, dtype=jnp.int32)]
        vol = vols.reshape((n_elem,) + extra)
        return num / vol

    def nodal_values(
        self,
        method: Literal["lumped_l2", "consistent_l2"] = "lumped_l2",
        *,
        by_region: bool = False,
    ) -> jax.Array | dict[str | int, jax.Array]:
        """Project quadrature-point field to mesh nodes of shape ``(V, *val_shape)``.

        Parameters
        ----------
        method : ``"lumped_l2"`` or ``"consistent_l2"``, default ``"lumped_l2"``
            - ``"lumped_l2"``: row-sum lumped mass $L^2$ projection ($O(EQ)$ on GPU).
              On element types whose row-sum lumped mass has zero or negative
              entries (such as P2 triangles and P2 tetrahedra), automatically
              delegates to ``"consistent_l2"`` for exact $L^2$ projection.
            - ``"consistent_l2"``: global consistent mass $L^2$ projection solved via
              matrix-free batched element mass matvec + consistent-mass-diagonal
              Jacobi-PCG on GPU.
        by_region : bool, default False
            When ``True``, performs independent subdomain $L^2$ projections on
            each tagged material region in ``space.mesh.cell_tags``, avoiding
            cross-interface smearing of discontinuous fields (such as tangential
            stress or plastic strain). Returns ``dict[str | int, jax.Array]``
            keyed by region name (from ``mesh.region_names``) or integer tag,
            where each array has shape ``(V, *val_shape)`` with ``NaN`` on
            vertices outside that region.
        """
        if method not in ("lumped_l2", "consistent_l2"):
            raise ValueError(
                f"Unknown nodal projection method {method!r}; expected 'lumped_l2' or 'consistent_l2'."
            )

        n_elem, n_quad = self.JxW.shape
        n_nodes = self.space.n_nodes
        val_shape = self.val_shape
        k_comp = math.prod(val_shape) if val_shape else 1
        q_flat = self.quadrature_values.reshape(n_elem, n_quad, k_comp)

        if self.element_indices is not None:
            if by_region:
                raise ValueError(
                    "by_region=True cannot be used on a FieldOutput already restricted to a single region."
                )
            proj = _get_subset_project_jit(self.space, self.element_indices, method)
            nodal = proj(q_flat, self.JxW)
            return nodal.reshape((n_nodes,) + val_shape)

        if by_region:
            mesh = self.space.mesh
            if mesh.cell_tags is None:
                raise ValueError(
                    "by_region=True requires mesh.cell_tags to be populated."
                )
            tags_arr = np.asarray(mesh.cell_tags, dtype=np.int32)
            tag_to_name: dict[int, str] = {}
            if mesh.region_names:
                for rname, rtag in mesh.region_names.items():
                    tag_to_name.setdefault(int(rtag), str(rname))

            result: dict[str | int, jax.Array] = {}
            for tag_val in np.unique(tags_arr):
                t_int = int(tag_val)
                label: str | int = tag_to_name.get(t_int, t_int)
                idx_np = np.flatnonzero(tags_arr == t_int).astype(np.int32)
                idx_jax = jnp.asarray(idx_np, dtype=jnp.int32)
                proj = _get_subset_project_jit(
                    self.space, idx_np, method, cache_key=("tag", t_int)
                )
                nodal_r = proj(q_flat[idx_jax], self.JxW[idx_jax])
                result[label] = nodal_r.reshape((n_nodes,) + val_shape)
            return result

        if method == "lumped_l2" and self.space.has_positive_lumped_mass:
            project_lumped = _get_lumped_project_jit(self.space)
            nodal = project_lumped(q_flat, self.JxW)
            return nodal.reshape((n_nodes,) + val_shape)

        project_consistent = _get_consistent_project_jit(self.space)
        nodal = project_consistent(q_flat, self.JxW)
        return nodal.reshape((n_nodes,) + val_shape)

    def element_nodal_values(
        self,
        method: Literal["lumped_l2", "consistent_l2"] = "consistent_l2",
    ) -> jax.Array:
        """Return discontinuous element-nodal values of shape ``(E, N, *val_shape)``.

        On multi-region meshes (with ``mesh.cell_tags``), projects each region
        independently and gathers each element's local vertex values from its
        own region, preserving exact jumps across material interfaces.
        """
        val_shape = self.val_shape
        cells = self.space.cells

        if self.element_indices is not None:
            nodal = self.nodal_values(method=method, by_region=False)
            assert isinstance(nodal, jax.Array)
            idx_jax = jnp.asarray(self.element_indices, dtype=jnp.int32)
            return nodal[cells[idx_jax]]

        mesh = self.space.mesh
        if mesh.cell_tags is None:
            nodal = self.nodal_values(method=method, by_region=False)
            assert isinstance(nodal, jax.Array)
            return nodal[cells]

        by_reg = self.nodal_values(method=method, by_region=True)
        assert isinstance(by_reg, dict)
        tags_arr = np.asarray(mesh.cell_tags, dtype=np.int32)
        tag_to_name: dict[int, str] = {}
        if mesh.region_names:
            for rname, rtag in mesh.region_names.items():
                tag_to_name.setdefault(int(rtag), str(rname))

        n_elem = self.space.n_elements
        n_loc = self.space.element.n_nodes
        out = jnp.zeros((n_elem, n_loc) + val_shape, dtype=jnp.float64)
        for tag_val in np.unique(tags_arr):
            t_int = int(tag_val)
            label: str | int = tag_to_name.get(t_int, t_int)
            idx_np = np.flatnonzero(tags_arr == t_int).astype(np.int32)
            idx_jax = jnp.asarray(idx_np, dtype=jnp.int32)
            nodal_r = by_reg[label]
            out = out.at[idx_jax].set(nodal_r[cells[idx_jax]])
        return out

    def l2_error(self, exact_fn: Callable[[jax.Array], Any]) -> float:
        """Compute exact quadrature $L^2(\\Omega)$ error against ``exact_fn(x)`` (receiving ``(M, D)``)."""
        n_elem, n_quad, dim = self.quadrature_coords.shape
        x_flat = self.quadrature_coords.reshape(n_elem * n_quad, dim)
        exact = jnp.asarray(exact_fn(x_flat), dtype=jnp.float64)

        target_shape = self.quadrature_values.shape
        if self.val_shape == () and exact.shape == (n_elem * n_quad, 1):
            exact = exact[:, 0]
        elif self.val_shape == (1,) and exact.shape == (n_elem * n_quad,):
            exact = exact[:, None]
        exact = exact.reshape(target_shape)

        diff = self.quadrature_values - exact
        if diff.ndim == 2:
            sq = diff * diff
        else:
            sq = jnp.sum(diff * diff, axis=tuple(range(2, diff.ndim)))
        return float(jnp.sqrt(jnp.sum(sq * self.JxW)))

    def l2_norm(self) -> float:
        """Compute exact quadrature $L^2(\\Omega)$ norm of this field."""
        vals = self.quadrature_values
        if vals.ndim == 2:
            sq = vals * vals
        else:
            sq = jnp.sum(vals * vals, axis=tuple(range(2, vals.ndim)))
        return float(jnp.sqrt(jnp.sum(sq * self.JxW)))
