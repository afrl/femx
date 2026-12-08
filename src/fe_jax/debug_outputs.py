from enum import Enum, auto
from functools import partial
import os
from pathlib import Path
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
import h5py

from .paths import get_debug_output

class DebugOutputQuantities(Enum):
    NODE_RESIDUAL = auto()
    NODE_SOLUTION = auto()
    GLOBAL_JACOBIAN_COO = auto()
    ELEMENT_JACOBIAN = auto()
    ELEMENT_RESIDUAL = auto()
    QUAD_ISVS = auto()
    RESIDUAL_NORM = auto()
    MAX_DISPLACEMENT = auto()
    LINE_SEARCH_ALPHA = auto()

class DebugOutputStage(Enum):
    TIME_STEP = auto()
    NONLINEAR_SOLVE = auto()
    LINEAR_SOLVE = auto()

type DebugFlags = Sequence[tuple[DebugOutputQuantities, DebugOutputStage]]

_active_groups: dict[DebugOutputQuantities, h5py.Group] = {}
_active_stage: DebugOutputStage | None = None

def _stage_group_name(
    time_step: int,
    nonlinear_solve: int,
    linear_solve: int,
    current_stage: DebugOutputStage,
) -> str:
    match current_stage:
        case DebugOutputStage.TIME_STEP:
            return f"ts_{time_step}"
        case DebugOutputStage.NONLINEAR_SOLVE:
            return  f"ts_{time_step}/nl_{nonlinear_solve}"
        case DebugOutputStage.LINEAR_SOLVE:
            # raise NotImplementedError("LINEAR_SOLVE debug staging is not implement yet.")
            return f"ts_{time_step}/nl_{nonlinear_solve}/linear_{linear_solve}"
        case _:
            raise ValueError(f"Unknown debug output stage: {current_stage!r}")

def _begin_stage(
    flags: DebugFlags,
    file: h5py.File,
    time_step: int,
    nonlinear_solve: int,
    linear_solve: int,
    current_stage: int,
):
    global _active_stage
    _active_groups.clear()
    _active_stage = DebugOutputStage(int(current_stage))

    if not any(stage == _active_stage for _, stage in flags):
        return

    group = file.require_group(_stage_group_name(time_step, nonlinear_solve, linear_solve, _active_stage))
    for quantity, stage in flags:
        if stage == _active_stage:
            _active_groups[quantity] = group

def _quantity_group(
    quantity: DebugOutputQuantities,
    stage_group: h5py.Group
) -> h5py.Group:
    return stage_group.require_group(quantity.name)

def _write_dataset(
    quantity: DebugOutputQuantities,
    stage_group: h5py.Group,
    name: str,
    value: jnp.ndarray,
):
    qgroup = _quantity_group(quantity, stage_group)
    qgroup.create_dataset(name, data=value)
    return None

def _output(
    quantity: DebugOutputQuantities,
    name: str,
    arr: jnp.ndarray,
):
    if _active_stage is None:
        return None
    if quantity not in _active_groups:
        return None
        # raise RuntimeError(
        #     f"Debug out quantity {quantity.name} was not activated for the current stage. "
        #     "Did you call begin_stage(), and is this quantity enabled in flags?"
        #     f"\nActive groups: {_active_groups}"
        # )
    return _write_dataset(
        quantity,
        _active_groups[quantity],
        name,
        arr,
    )

@struct.dataclass
class NullDebugInfo:
    def contains(self, quantity: DebugOutputQuantities) -> bool:
        return False

    def stage_enabled(self, current_stage: DebugOutputStage) -> bool:
        return False

    def begin_stage(self, *args, **kwargs):
        return None

    def output(self, *args, **kwargs):
        return None

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


NULL_DEBUG_INFO = NullDebugInfo()


@struct.dataclass
class DebugInfo:
    flags: DebugFlags = struct.field(pytree_node=False)
    file: h5py.File = struct.field(pytree_node=False)

    def __post_init__(self):
        if not isinstance(self.flags, tuple):
            object.__setattr__(self, "flags", tuple(self.flags))

    def contains(self, quantity: DebugOutputQuantities) -> bool:
        return any(q == quantity for q, _ in self.flags)

    def stage_enabled(self, current_stage: DebugOutputStage) -> bool:
        return any(stage == current_stage for _, stage in self.flags)

    @partial(jax.jit, static_argnames=("current_stage",))
    def begin_stage(
        self,
        time_step: int,
        nonlinear_solve: int,
        linear_solve: int,
        current_stage: DebugOutputStage,
    ):
        jax.experimental.io_callback(
            lambda t, n, l, stage: _begin_stage(self.flags, self.file, t, n, l, stage),
            (),
            time_step,
            nonlinear_solve,
            linear_solve,
            jnp.asarray(current_stage.value, dtype=jnp.int32),
            ordered=True,
        )

    # @partial(jax.jit, static_argnames=("quantity","name"))
    def output(self, quantity: DebugOutputQuantities, name: str, arr: jnp.ndarray):
        jax.experimental.io_callback(
            lambda value: _output(quantity, name, value),
            (),
            arr,
            ordered=True,
        )

    def close(self):
        if self.file is not None and hasattr(self.file, "close"):
            try:
                self.file.flush()
            except Exception:
                pass
            self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def create_debug_info(
    file_or_path: str | Path | h5py.File | None = None,
    flags: DebugFlags | Sequence[tuple[DebugOutputQuantities, DebugOutputStage]] = (),
    mode: str = "w",
) -> DebugInfo | NullDebugInfo:
    """
    Factory and context manager for DebugInfo / NullDebugInfo.
    If file_or_path is None, returns NULL_DEBUG_INFO.
    """
    if file_or_path is None:
        return NULL_DEBUG_INFO
    if isinstance(file_or_path, h5py.File):
        return DebugInfo(flags=tuple(flags), file=file_or_path)

    filepath = Path(file_or_path)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    h5_file = h5py.File(filepath, mode)
    return DebugInfo(flags=tuple(flags), file=h5_file)


def make_debug_info(
    flags: DebugFlags,
    filename: str,
) -> DebugInfo:
    return create_debug_info(get_debug_output(filename), flags=flags)


def populate_debug_attributes(
    debug_info: DebugInfo | NullDebugInfo,
    fabric: Any | None = None,
    solver_options: Any | None = None,
    contact_options: Any | None = None,
    contact_name: str | None = None,
    strain_measure: Any | None = None,
    extra_attrs: dict[str, Any] | None = None,
    save_mesh: bool = True,
) -> None:
    """
    Populate HDF5 root attributes and mesh datasets on the debug_info file.
    No-ops safely if debug_info is NullDebugInfo or file is not available.
    """
    if debug_info is None or isinstance(debug_info, NullDebugInfo):
        return

    file = getattr(debug_info, "file", None)
    if file is None or not hasattr(file, "attrs"):
        return

    # 1. Contact options
    if contact_options is not None:
        if contact_name is not None:
            file.attrs["contact_stiffness_model"] = contact_name
        elif hasattr(contact_options, "contact_constitutive_model"):
            model = contact_options.contact_constitutive_model
            name = "custom"
            if hasattr(model, "args") and len(model.args) > 0:
                arg0 = model.args[0]
                if hasattr(arg0, "func"):
                    name = arg0.func.__name__.lstrip("_").replace("contact_stiffness_", "")
                elif hasattr(arg0, "__name__"):
                    name = arg0.__name__.lstrip("_").replace("contact_stiffness_", "")
            elif hasattr(model, "__name__"):
                name = model.__name__.lstrip("_")
            file.attrs["contact_stiffness_model"] = name

        for field_name in [
            "D_stiffness_to_E_ratio",
            "M_to_D_ratio",
            "M_stiffness_to_E_ratio",
            "C_to_D_ratio",
            "contact_search_alpha",
            "self_adjacency_block",
            "rigid_contact_max",
            "knn_k",
            "hash_pad_size",
            "cell_capacity_buffer",
        ]:
            if hasattr(contact_options, field_name):
                val = getattr(contact_options, field_name)
                if val is not None:
                    file.attrs[f"contact_{field_name}"] = val

        if hasattr(contact_options, "contact_backend") and contact_options.contact_backend is not None:
            backend = contact_options.contact_backend
            file.attrs["contact_backend"] = backend.name if hasattr(backend, "name") else str(backend)

    # 2. Solver options
    if solver_options is not None:
        for field_name in [
            "linear_precond_type",
            "linear_solve_type",
            "linear_max_iter",
            "linear_relative_tol",
            "linear_absolute_tol",
            "nonlinear_max_iter",
            "nonlinear_relative_tol",
            "nonlinear_absolute_tol",
            "max_linear_displacement",
            "max_backtracks",
            "line_search_fallback_alpha",
            "line_search_residual_growth_scale",
            "damp_Newton_diag",
        ]:
            if hasattr(solver_options, field_name):
                val = getattr(solver_options, field_name)
                if val is not None:
                    if hasattr(val, "name"):
                        file.attrs[f"solver_{field_name}"] = val.name
                    else:
                        file.attrs[f"solver_{field_name}"] = val

    # 3. Strain measure
    if strain_measure is not None:
        strain_name = strain_measure.name.lower() if hasattr(strain_measure, "name") else str(strain_measure).lower()
        file.attrs["strain_measure"] = strain_name

    # 4. Extra attributes
    if extra_attrs:
        for k, v in extra_attrs.items():
            if v is None:
                continue
            if isinstance(v, (int, float, str, bool, np.number)):
                file.attrs[k] = v
            elif (
                isinstance(v, (tuple, list))
                and len(v) <= 10
                and all(isinstance(x, (int, float, str, bool, np.number)) for x in v)
            ):
                file.attrs[k] = v
            elif isinstance(v, (np.ndarray, jnp.ndarray)):
                arr = np.asarray(v)
                if arr.size <= 10:
                    file.attrs[k] = arr
                else:
                    if k in file:
                        del file[k]
                    file.create_dataset(k, data=arr)
            elif hasattr(v, "name"):
                file.attrs[k] = v.name
            else:
                file.attrs[k] = str(v)

    # 5. Mesh Datasets (under /mesh/ group if save_mesh is True)
    if save_mesh and fabric is not None:
        mesh_grp = file.require_group("mesh")
        if hasattr(fabric, "points") and fabric.points is not None:
            if "points" not in mesh_grp:
                mesh_grp.create_dataset("points", data=np.asarray(fabric.points))
        if hasattr(fabric, "fiber_offsets") and fabric.fiber_offsets is not None:
            if "fiber_offsets" not in mesh_grp:
                mesh_grp.create_dataset("fiber_offsets", data=np.asarray(fabric.fiber_offsets))
        if hasattr(fabric, "diameters") and fabric.diameters is not None:
            if "diameters" not in mesh_grp:
                mesh_grp.create_dataset("diameters", data=np.asarray(fabric.diameters))

