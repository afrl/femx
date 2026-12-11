"""Compositional multi-region physics dispatch over tagged mesh subdomains."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from ..mesh.mesh import Mesh
from .base import DerivedQuantitySpec, PhysicsModel


@dataclass(frozen=True)
class RegionBlock:
    """Static subdomain element partition binding a mesh region to a :class:`PhysicsModel`."""

    key: str | int
    tag: int
    physics: PhysicsModel
    elem_idx_np: np.ndarray
    elem_idx_jax: jax.Array

    @property
    def n_elements(self) -> int:
        return int(self.elem_idx_np.shape[0])


class RegionPhysics(PhysicsModel):
    """Compositional multi-material physics assigning distinct models to mesh regions.

    Each entry in ``regions`` maps either a named physical region from
    ``mesh.region_names`` (e.g. Gmsh ``gmsh:physical`` names) or an integer tag
    in ``mesh.cell_tags`` to an independent :class:`PhysicsModel`.

    Assembly dispatches each subdomain statically onto its own element block
    ``(E_r, Q, ...)`` without branching or evaluating incompatible constitutive
    laws on other regions.  Linear elastic blocks use the fast analytical
    single-einsum stiffness path while nonlinear or elastoplastic blocks run
    batched ``vmap(jacfwd)`` only on their own elements.
    """

    def __init__(
        self,
        mesh: Mesh,
        regions: Mapping[str | int, PhysicsModel],
    ) -> None:
        if not regions:
            raise ValueError("RegionPhysics requires at least one region mapping.")
        if mesh.cell_tags is None:
            raise ValueError(
                "Mesh has no cell_tags. Assign tags via mesh.with_regions(...) "
                "or read a tagged mesh with read_mesh(...)."
            )

        tags_arr = np.asarray(mesh.cell_tags, dtype=np.int32)
        n_cells = int(mesh.n_cells)
        covered = np.zeros(n_cells, dtype=np.int32)

        blocks: list[RegionBlock] = []
        seen_tags: set[int] = set()
        ref_dim: int | None = None
        ref_n_comp: int | None = None

        for key, model in regions.items():
            if isinstance(model, RegionPhysics):
                raise TypeError("Nested RegionPhysics is not supported.")
            if not isinstance(model, PhysicsModel):
                raise TypeError(
                    f"Region {key!r} value must be a PhysicsModel, got {type(model).__name__}."
                )

            tag = mesh.resolve_region_tag(key)
            if tag in seen_tags:
                raise ValueError(
                    f"Duplicate mesh region tag {tag} (from key {key!r}) in RegionPhysics."
                )
            seen_tags.add(tag)

            if ref_dim is None:
                ref_dim = model.dim
                ref_n_comp = model.n_components
            else:
                if model.dim != ref_dim:
                    raise ValueError(
                        f"Region {key!r} model has dim={model.dim}, expected {ref_dim}."
                    )
                if model.n_components != ref_n_comp:
                    raise ValueError(
                        f"Region {key!r} model has n_components={model.n_components}, "
                        f"expected {ref_n_comp}."
                    )

            idx_np = np.flatnonzero(tags_arr == tag).astype(np.int32)
            if idx_np.size == 0:
                raise ValueError(
                    f"Region {key!r} (tag={tag}) matches 0 cells in mesh."
                )
            covered[idx_np] += 1
            blocks.append(
                RegionBlock(
                    key=key,
                    tag=tag,
                    physics=model,
                    elem_idx_np=idx_np,
                    elem_idx_jax=jnp.asarray(idx_np, dtype=jnp.int32),
                )
            )

        uncovered = np.flatnonzero(covered == 0)
        if uncovered.size > 0:
            missing_tags = sorted(int(t) for t in np.unique(tags_arr[uncovered]))
            raise ValueError(
                f"RegionPhysics does not cover all mesh cells: {uncovered.size} cells "
                f"with tags {missing_tags} have no assigned PhysicsModel."
            )

        assert ref_dim is not None and ref_n_comp is not None
        if ref_dim != mesh.dim:
            raise ValueError(
                f"RegionPhysics model dim ({ref_dim}) does not match mesh.dim ({mesh.dim})."
            )

        self.mesh = mesh
        self.blocks: tuple[RegionBlock, ...] = tuple(blocks)
        self.regions: dict[str | int, PhysicsModel] = {b.key: b.physics for b in self.blocks}
        self._dim = int(ref_dim)
        self._n_components = int(ref_n_comp)
        self._block_by_key: dict[str | int, RegionBlock] = {b.key: b for b in self.blocks}
        self._block_by_tag: dict[int, RegionBlock] = {b.tag: b for b in self.blocks}

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def n_components(self) -> int:
        return self._n_components

    @property
    def is_linear(self) -> bool:
        return all(b.physics.is_linear for b in self.blocks)

    @property
    def is_symmetric(self) -> bool:
        return all(b.physics.is_symmetric for b in self.blocks)

    @property
    def is_stateful(self) -> bool:
        return any(b.physics.is_stateful for b in self.blocks)

    @property
    def region_keys(self) -> tuple[str | int, ...]:
        return tuple(b.key for b in self.blocks)

    def resolve_block(self, region: str | int) -> RegionBlock:
        """Resolve a user region key, physical name, or integer tag to its :class:`RegionBlock`."""
        if region in self._block_by_key:
            return self._block_by_key[region]
        tag = self.mesh.resolve_region_tag(region)
        if tag in self._block_by_tag:
            return self._block_by_tag[tag]
        raise KeyError(
            f"Unknown region {region!r}; available region keys: {self.region_keys}."
        )

    def default_params(self) -> dict[str | int, Any]:
        return {b.key: b.physics.default_params() for b in self.blocks}

    def init_state(self, n_elem: int, n_quad: int) -> dict[str | int, Any]:
        """Allocate per-region quadrature state dicts sized to each block's ``n_elements``."""
        return {
            b.key: b.physics.init_state(b.n_elements, n_quad)
            for b in self.blocks
        }

    def _unpack_block_params(self, params: Any) -> dict[str | int, Any]:
        if params is None:
            return self.default_params()
        if not isinstance(params, Mapping):
            raise TypeError(
                f"RegionPhysics params must be a mapping keyed by region {self.region_keys}, "
                f"got {type(params).__name__}."
            )
        return params  # type: ignore[return-value]

    def _unpack_block_state(self, state: Any, n_quad: int) -> dict[str | int, Any]:
        if state is None:
            return self.init_state(self.mesh.n_cells, n_quad)
        if not isinstance(state, Mapping):
            raise TypeError(
                f"RegionPhysics state must be a mapping keyed by region {self.region_keys}, "
                f"got {type(state).__name__}."
            )
        return state  # type: ignore[return-value]

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[jax.Array | None, jax.Array]:
        p_map = self._unpack_block_params(params)
        n_elem, n_quad, u_comp, dim = grad_u_q.shape
        grad_flux = jnp.zeros((n_elem, n_quad, u_comp, dim), dtype=grad_u_q.dtype)
        val_flux: jax.Array | None = None

        for b in self.blocks:
            idx = b.elem_idx_jax
            vf_b, gf_b = b.physics.residual_integrand(
                u_q[idx], grad_u_q[idx], x_q[idx], p_map[b.key]
            )
            grad_flux = grad_flux.at[idx].set(gf_b)
            if vf_b is not None:
                if val_flux is None:
                    val_flux = jnp.zeros((n_elem, n_quad, u_comp), dtype=u_q.dtype)
                val_flux = val_flux.at[idx].set(vf_b)

        return val_flux, grad_flux

    def constitutive_update(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        state: Any,
        params: Any,
    ) -> tuple[jax.Array | None, jax.Array, dict[str | int, Any]]:
        p_map = self._unpack_block_params(params)
        n_elem, n_quad, u_comp, dim = grad_u_q.shape
        s_map = self._unpack_block_state(state, n_quad)

        grad_flux = jnp.zeros((n_elem, n_quad, u_comp, dim), dtype=grad_u_q.dtype)
        val_flux: jax.Array | None = None
        new_state: dict[str | int, Any] = {}

        for b in self.blocks:
            idx = b.elem_idx_jax
            vf_b, gf_b, st_b = b.physics.constitutive_update(
                u_q[idx], grad_u_q[idx], x_q[idx], s_map[b.key], p_map[b.key]
            )
            grad_flux = grad_flux.at[idx].set(gf_b)
            if vf_b is not None:
                if val_flux is None:
                    val_flux = jnp.zeros((n_elem, n_quad, u_comp), dtype=u_q.dtype)
                val_flux = val_flux.at[idx].set(vf_b)
            new_state[b.key] = st_b

        return val_flux, grad_flux, new_state

    def available_derived_by_region(self) -> dict[str | int, tuple[str, ...]]:
        """Map each region key to the tuple of derived quantities supported on that region."""
        return {b.key: tuple(b.physics.derived_quantities().keys()) for b in self.blocks}

    def evaluate_derived_global(
        self,
        name: str,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        state: Any,
        params: Any,
        *,
        fill_value: float = 0.0,
    ) -> jax.Array:
        """Evaluate derived quantity ``name`` over all elements, filling unsupported regions with ``fill_value``."""
        p_map = self._unpack_block_params(params)
        n_elem, n_quad = u_q.shape[:2]
        s_map = self._unpack_block_state(state, n_quad)

        block_results: list[tuple[RegionBlock, jax.Array]] = []
        val_shape: tuple[int, ...] | None = None
        dtype = jnp.float64

        for b in self.blocks:
            specs = b.physics.derived_quantities()
            if name not in specs:
                continue
            idx = b.elem_idx_jax
            vals_b = specs[name].evaluate(
                u_q[idx], grad_u_q[idx], x_q[idx], s_map[b.key], p_map[b.key]
            )
            b_val_shape = tuple(int(s) for s in vals_b.shape[2:])
            if val_shape is None:
                val_shape = b_val_shape
                dtype = vals_b.dtype
            elif b_val_shape != val_shape:
                raise ValueError(
                    f"Derived quantity {name!r} has inconsistent value shapes across regions: "
                    f"{val_shape} vs {b_val_shape} (region {b.key!r})."
                )
            block_results.append((b, vals_b))

        if val_shape is None:
            raise KeyError(
                f"Unknown derived quantity {name!r} for RegionPhysics. "
                f"Available by region: {self.available_derived_by_region()}."
            )

        out = jnp.full((n_elem, n_quad) + val_shape, fill_value, dtype=dtype)
        for b, vals_b in block_results:
            out = out.at[b.elem_idx_jax].set(vals_b)
        return out

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        union_meta: dict[str, DerivedQuantitySpec] = {}
        for b in self.blocks:
            for name, spec in b.physics.derived_quantities().items():
                if name not in union_meta:
                    union_meta[name] = spec

        specs_out: dict[str, DerivedQuantitySpec] = {}
        for name, meta in union_meta.items():
            def _make_stateful(q_name: str):
                def _eval(u_q, grad_u_q, x_q, state, params):
                    return self.evaluate_derived_global(
                        q_name, u_q, grad_u_q, x_q, state, params, fill_value=0.0
                    )
                return _eval

            def _make_stateless(q_name: str):
                def _eval(u_q, grad_u_q, x_q, params):
                    return self.evaluate_derived_global(
                        q_name, u_q, grad_u_q, x_q, None, params, fill_value=0.0
                    )
                return _eval

            specs_out[name] = DerivedQuantitySpec(
                name=meta.name,
                shape=meta.shape,
                evaluator=_make_stateless(name),
                description=meta.description,
                units=meta.units,
                stateful_evaluator=_make_stateful(name),
            )
        return specs_out
